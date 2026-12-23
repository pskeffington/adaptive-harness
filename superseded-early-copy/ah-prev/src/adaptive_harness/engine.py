import json
import random
import threading
import time
import uuid
from dataclasses import dataclass, field

from .adapters import CircuitBreaker, InferenceError, InferenceRequest
from .canonical import parse_strict
from .compiler import compile_prompt
from .features import FEATURE_VERSION, featurize
from .linalg import sparse
from .mcp import McpError
from .memory import RecoveryMemory, ToolRouter, reflection_text
from .policy import Decision, utc_now
from .reward import Objective, combine_quality, objective_metrics
from .verify import passed as verifier_passed
from .verify import verify

BREAKER_CLASSES = frozenset({"timeout", "connection", "http_5xx", "rate_limited", "invalid_response"})


class NoEligibleArm(Exception):
    pass


@dataclass
class Outcome:
    success: bool
    passed: bool
    error_class: str | None
    verifier_score: float | None
    verifier_message: str
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cost_usd: float
    tool_names: list
    context_stats: dict
    prompt_sha256: str
    quality: float = 0.0
    verified: bool = False
    reward: float = 0.0


@dataclass
class ExecutionResult:
    task_id: str
    status: str
    output: str
    arm_id: str
    policy_version: int
    reward: float
    verified: bool
    attempts: list = field(default_factory=list)
    experience_ids: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id, "status": self.status, "output": self.output, "arm_id": self.arm_id,
            "policy_version": self.policy_version, "reward": self.reward, "verified": self.verified,
            "attempts": self.attempts, "experience_ids": self.experience_ids, "metrics": self.metrics,
        }


class Engine:
    def __init__(self, config, store, registry, learner, adapters, metrics, logger, seed: int = 0, mcp_clients=None,
                 static_arm=None, synchronous_learning: bool = False, worker=None, id_factory=None, clock=time.perf_counter):
        self.config = config
        self.store = store
        self.registry = registry
        self.learner = learner
        self.adapters = adapters
        self.metrics = metrics
        self.logger = logger
        self.static_arm = static_arm
        self.synchronous_learning = synchronous_learning
        self.worker = worker
        self.clock = clock
        self.id_factory = id_factory or (lambda: uuid.uuid4().hex)
        self.objective = Objective.from_config(config)
        self.arms = {arm.arm_id: arm for arm in config.arms}
        self.breakers = {name: CircuitBreaker() for name in config.models}
        self.rng = random.Random(seed)
        self.rng_lock = threading.Lock()
        self.recovery = RecoveryMemory(store, config)
        self.tool_router = ToolRouter(store, self.rng, self.rng_lock)
        self.max_retries = config.recovery["max_retries"]
        self.mcp_clients = mcp_clients or {}
        self.tool_owner = {}
        for client in self.mcp_clients.values():
            for name in client.tools:
                self.tool_owner.setdefault(name, client)
        self.last_learning = None

    def eligible_arms(self, task) -> list:
        eligible = []
        for arm in self.config.arms:
            model = self.config.models[arm.model]
            if not set(task.required_capabilities) <= set(model.capabilities):
                continue
            if task.required_tools and "tool_calling" not in model.capabilities:
                continue
            if task.token_budget is not None and arm.max_output_tokens > task.token_budget:
                continue
            if not self.breakers[arm.model].allow():
                continue
            eligible.append(arm.arm_id)
        return eligible

    def _tools_for(self, task):
        if not task.required_tools:
            return (), {}
        definitions, capability_of = [], {}
        for capability in task.required_tools:
            candidates = [tool for tool in self.config.mcp["tool_capabilities"].get(capability, []) if tool in self.tool_owner]
            if not candidates:
                raise NoEligibleArm(f"no MCP tool provides capability {capability}")
            chosen = self.tool_router.select(capability, candidates)
            capability_of[chosen] = capability
            definitions.append(self.tool_owner[chosen].openai_tool(chosen))
        return tuple(definitions), capability_of

    def _infer(self, task, arm, attempt_index, prompt, deadline):
        adapter = self.adapters[arm.model]
        tools, capability_of = self._tools_for(task)
        messages = list(prompt.messages)
        totals = {"in": 0, "out": 0, "latency": 0.0}
        names = []
        limit = self.config.mcp["max_tool_calls"]
        while True:
            result = adapter.complete(InferenceRequest(task.task_id, attempt_index, arm, tuple(messages), tools, deadline))
            totals["in"] += result.tokens_in
            totals["out"] += result.tokens_out
            totals["latency"] += result.latency_ms
            if not result.tool_calls or not tools:
                return result.text, totals, names
            if len(names) + len(result.tool_calls) > limit:
                raise InferenceError("tool_budget_exceeded", "tool call budget exhausted")
            messages.append({"role": "assistant", "content": result.text or None, "tool_calls": list(result.tool_calls)})
            for call in result.tool_calls:
                function = call.get("function") or {}
                name = str(function.get("name", ""))
                names.append(name)
                ok, text = False, "tool is not available"
                client = self.tool_owner.get(name) if name in capability_of else None
                if client is not None:
                    try:
                        arguments = parse_strict(function.get("arguments") or "{}")
                        outcome = client.call_tool(name, arguments)
                        ok, text = not outcome.is_error, outcome.text
                    except (McpError, ValueError) as error:
                        text = str(error)[:500]
                    self.tool_router.update(capability_of[name], name, ok)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(call.get("id", "")),
                    "content": json.dumps({"untrusted_tool_result": text, "is_error": not ok}, ensure_ascii=False),
                })

    def _attempt(self, task, arm, attempt_index, signature, deadline) -> Outcome:
        lessons = self.store.reflections(signature) if arm.template == "reflect" else ()
        prompt = compile_prompt(task, arm, lessons)
        model = self.config.models[arm.model]
        started = self.clock()
        text, tokens_in, tokens_out, latency_ms, names = "", prompt.input_tokens, 0, 0.0, []
        score, message, error_class, success = None, "", None, True
        try:
            text, totals, names = self._infer(task, arm, attempt_index, prompt, deadline)
            tokens_in, tokens_out, latency_ms = totals["in"], totals["out"], totals["latency"]
            self.breakers[arm.model].record(True)
        except InferenceError as error:
            success, error_class = False, error.error_class
            latency_ms = (self.clock() - started) * 1000.0
            if error.error_class in BREAKER_CLASSES:
                self.breakers[arm.model].record(False)
        is_passed = success
        if success and task.acceptance:
            score, message = verify(task.acceptance, text)
            is_passed = verifier_passed(task.acceptance, score)
            if not is_passed:
                error_class = "verification_failed"
        cost = tokens_in * model.price_in_per_mtok / 1e6 + tokens_out * model.price_out_per_mtok / 1e6
        outcome = Outcome(success, is_passed, error_class, score, message, text, tokens_in, tokens_out, latency_ms, cost,
                          names, prompt.context_stats, prompt.sha256)
        quality, verified = combine_quality(score, success, (), self.config.feedback["max_weight"])
        outcome.quality, outcome.verified = quality, verified
        outcome.reward = self.objective.reward(quality, objective_metrics(self._metrics(outcome)))
        return outcome

    @staticmethod
    def _metrics(outcome) -> dict:
        return {"tokens_in": outcome.tokens_in, "tokens_out": outcome.tokens_out, "latency_ms": round(outcome.latency_ms, 3),
                "cost_usd": outcome.cost_usd, "tool_calls": len(outcome.tool_names)}

    def _record(self, task, signature, features, eligible, policy_version, decision, arm, outcome, attempt_index, trigger) -> dict:
        return {
            "experience_id": self.id_factory(),
            "created_at": utc_now(),
            "task_id": task.task_id,
            "task_signature": signature,
            "kind": "decision" if decision is not None else "recovery",
            "policy_version": policy_version,
            "arm_id": arm.arm_id,
            "propensity": decision.propensity if decision is not None else None,
            "explored": decision.explored if decision is not None else False,
            "eligible": list(eligible),
            "features": features,
            "feature_version": FEATURE_VERSION,
            "verifier_score": outcome.verifier_score,
            "success": outcome.success,
            "passed": outcome.passed,
            "verified": outcome.verified,
            "error_class": outcome.error_class,
            "quality": outcome.quality,
            "reward": outcome.reward,
            "metrics": self._metrics(outcome),
            "trajectory": {
                "attempt": attempt_index,
                "trigger": trigger,
                "template": arm.template,
                "compression": arm.compression,
                "model": arm.model,
                "context": outcome.context_stats,
                "tools": outcome.tool_names,
                "prompt_sha256": outcome.prompt_sha256,
            },
        }

    def _decide(self, policy, sx, eligible) -> Decision:
        if self.static_arm is not None:
            arm_id = self.static_arm if self.static_arm in eligible else eligible[0]
            return Decision(arm_id, 1.0, False, arm_id)
        with self.rng_lock:
            return policy.decide(sx, eligible, self.rng)

    def execute(self, task, deadline=None) -> ExecutionResult:
        policy = self.registry.active()
        features = featurize(task)
        sx = sparse(features)
        eligible = self.eligible_arms(task)
        if not eligible:
            self.metrics.inc("ah_tasks_total", outcome="no_eligible_arm")
            raise NoEligibleArm(f"no arm satisfies the requirements of {task.task_id}")
        started = self.clock()
        decision = self._decide(policy, sx, eligible)
        self.metrics.observe("ah_decision_seconds", self.clock() - started)
        if decision.explored:
            self.metrics.inc("ah_explorations_total")
        signature = task.signature()
        arm_id, trigger, tried, attempts, ids = decision.arm_id, None, [], [], []
        totals = {"tokens_in": 0, "tokens_out": 0, "latency_ms": 0.0, "cost_usd": 0.0, "tool_calls": 0}
        outcome = None
        first_reward = 0.0
        for attempt_index in range(1 + self.max_retries):
            arm = self.arms[arm_id]
            tried.append(arm_id)
            outcome = self._attempt(task, arm, attempt_index, signature, deadline)
            record = self._record(task, signature, features, eligible, policy.version,
                                  decision if attempt_index == 0 else None, arm, outcome, attempt_index, trigger)
            record["seq"] = self.store.append_experience(record)
            ids.append(record["experience_id"])
            for key, value in self._metrics(outcome).items():
                totals[key] += value
            attempts.append({"arm_id": arm_id, "passed": outcome.passed, "error_class": outcome.error_class})
            self.metrics.inc("ah_tokens_total", outcome.tokens_in, direction="in")
            self.metrics.inc("ah_tokens_total", outcome.tokens_out, direction="out")
            self.metrics.observe("ah_inference_seconds", outcome.latency_ms / 1000.0)
            if attempt_index == 0:
                first_reward = outcome.reward
                self.metrics.observe("ah_reward", outcome.reward, buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
                if self.static_arm is None and self.learner is not None and self.learner.observe(record):
                    self._learning_due()
            else:
                self.metrics.inc("ah_recovery_attempts_total", error_class=trigger)
                self.recovery.update(trigger, arm_id, outcome.passed)
            if outcome.passed:
                break
            if outcome.error_class == "verification_failed":
                self.store.add_reflection(signature, reflection_text(outcome.verifier_message))
            candidates = [a for a in eligible if a not in tried and self.breakers[self.arms[a].model].allow()]
            next_arm = self.recovery.choose(outcome.error_class, candidates)
            if next_arm is None:
                break
            trigger, arm_id = outcome.error_class, next_arm
        status = "succeeded" if outcome.passed else "failed"
        self.metrics.inc("ah_tasks_total", outcome=status)
        self.metrics.set("ah_policy_version", policy.version)
        self.logger.log("task_completed", task_id=task.task_id, arm_id=arm_id, policy_version=policy.version, status=status,
                        error_class=outcome.error_class, latency_ms=round(totals["latency_ms"], 3),
                        tokens=totals["tokens_in"] + totals["tokens_out"])
        return ExecutionResult(task.task_id, status, outcome.text, arm_id, policy.version, first_reward, outcome.verified,
                               attempts, ids, totals)

    def _learning_due(self) -> None:
        if self.synchronous_learning:
            self.last_learning = self.learner.step()
        elif self.worker is not None:
            self.worker.notify()
