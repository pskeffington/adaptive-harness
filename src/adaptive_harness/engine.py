import random
import threading
import time
import uuid
from dataclasses import dataclass

from .adapters import CircuitBreaker, InferenceError, InferenceRequest
from .canonical import sha256_hex
from .compiler import MAX_LESSONS, compile_prompt
from .features import FEATURE_VERSION, featurize
from .linalg import sparse
from .memory import RecoveryMemory, lesson_text
from .policy import Decision, utc_now
from .reward import Objective
from .sandbox import EvaluationTimeout
from .schema import SchemaError
from .tools import ToolSelection, ToolUnavailable
from .verify import is_pass, normalize_output, signal_of

ENDPOINT_FAILURES = frozenset({"timeout", "connection", "http_5xx", "rate_limited", "invalid_response", "tls_verification"})
BYTES_PER_MIB = 1024.0 * 1024.0
NO_TOOLS = ToolSelection((), {})


class NoEligibleArm(Exception):
    pass


@dataclass(frozen=True)
class Attempt:
    arm: object
    trigger: str | None
    passed: bool
    score: float | None
    message: str
    error_class: str | None
    output: str
    metrics: dict
    usage_basis: str
    prompt: object
    tools: tuple
    external_s: float

    def record(self) -> dict:
        return {
            "arm_id": self.arm.arm_id, "model": self.arm.model, "template": self.arm.template, "compression": self.arm.compression,
            "trigger": self.trigger, "passed": self.passed, "score": self.score, "error_class": self.error_class,
            "metrics": self.metrics, "usage_basis": self.usage_basis, "context": self.prompt.context_stats, "tools": list(self.tools),
            "prompt_sha256": self.prompt.sha256, "output_sha256": sha256_hex(self.output) if self.output else None,
        }


@dataclass(frozen=True)
class ExecutionResult:
    task_id: str
    status: str
    output: str
    record: dict
    record_sha256: str

    def to_dict(self) -> dict:
        record = self.record
        return {
            "task_id": self.task_id,
            "status": self.status,
            "output": self.output,
            "quality_signal": record["quality_signal"],
            "quality": record["quality"],
            "reward": record["reward"],
            "error_class": record["error_class"],
            "metrics": record["metrics"],
            "provenance": {
                "experience_id": record["experience_id"],
                "record_sha256": self.record_sha256,
                "created_at": record["created_at"],
                "policy_version": record["policy_version"],
                "secondary_version": record["secondary_version"],
                "arm_id": record["arm_id"],
                "arm_sha256": record["arm_sha256"],
                "propensity": record["propensity"],
                "feature_version": record["feature_version"],
                "attempts": record["trajectory"],
            },
        }


def _combine(metrics) -> dict:
    memory = [item["memory_mib_s"] for item in metrics]
    return {
        "tokens_in": sum(item["tokens_in"] for item in metrics),
        "tokens_out": sum(item["tokens_out"] for item in metrics),
        "latency_ms": round(sum(item["latency_ms"] for item in metrics), 3),
        "cost_usd": sum(item["cost_usd"] for item in metrics),
        "tool_calls": sum(item["tool_calls"] for item in metrics),
        "memory_mib_s": None if None in memory else sum(memory),
    }


class Engine:
    def __init__(self, config, store, registry, learner, adapters, evaluator, metrics, logger, broker=None, worker=None, seed: int = 0,
                 static_arm=None, id_factory=None, now=utc_now, clock=time.perf_counter, breaker_clock=time.monotonic):
        self.config = config
        self.store = store
        self.registry = registry
        self.learner = learner
        self.adapters = adapters
        self.evaluator = evaluator
        self.metrics = metrics
        self.logger = logger
        self.broker = broker
        self.worker = worker
        self.static_arm = static_arm
        self.id_factory = id_factory or (lambda: uuid.uuid4().hex)
        self.now = now
        self.clock = clock
        self.objective = Objective.from_config(config)
        self.recovery = RecoveryMemory(store, config)
        self.max_retries = config.recovery["max_retries"]
        self.breakers = {name: CircuitBreaker(clock=breaker_clock) for name in config.models}
        self.inflight = {name: 0 for name in config.models}
        self.capacity = threading.Condition()
        self.rng = random.Random(seed)
        self.rng_lock = threading.Lock()

    def _saturated(self, name: str) -> bool:
        limit = self.config.models[name].max_concurrency
        return limit is not None and self.inflight[name] >= limit

    def eligible_arms(self, task) -> list:
        required = set(task.required_capabilities) | ({"tool_calling"} if task.required_tools else set())
        capable = [arm for arm in self.config.arms.values() if required <= set(self.config.models[arm.model].capabilities)]
        healthy = [arm for arm in capable if self.breakers[arm.model].allow()]
        free = [arm for arm in healthy if not self._saturated(arm.model)]
        return [arm.arm_id for arm in (free or healthy or capable)]

    def _decide(self, view, sx, eligible) -> Decision:
        if self.static_arm is not None:
            arm_id = self.static_arm if self.static_arm in eligible else self.recovery.first(eligible)
            return Decision(arm_id, 1.0, False)
        with self.rng_lock:
            return view.decide(sx, eligible, self.rng)

    def _reserve(self, name: str, deadline) -> None:
        with self.capacity:
            while self._saturated(name):
                remaining = None if deadline is None else deadline - time.monotonic()
                if (remaining is not None and remaining <= 0.0) or not self.capacity.wait(remaining):
                    raise InferenceError("timeout", "deadline passed while waiting for model capacity")
            self.inflight[name] += 1

    def _release(self, name: str) -> None:
        with self.capacity:
            self.inflight[name] -= 1
            self.capacity.notify()

    def _infer(self, task, arm, index, prompt, selection, deadline, usage, tools):
        messages, limit = list(prompt.messages), task.max_output_tokens or arm.max_output_tokens
        while True:
            request = InferenceRequest(task.task_id, index, arm, tuple(messages), min(limit, arm.max_output_tokens), selection.definitions,
                                       task.output_schema, deadline)
            self._reserve(arm.model, deadline)
            try:
                result = self.adapters[arm.model].complete(request)
            finally:
                self._release(arm.model)
            usage.append(result)
            if not result.tool_calls or not selection.definitions:
                return result.text
            if len(tools) + len(result.tool_calls) > self.broker.limit:
                raise InferenceError("tool_budget_exceeded", "tool call budget exhausted")
            messages.append({"role": "assistant", "content": result.text or None, "tool_calls": list(result.tool_calls)})
            for call in result.tool_calls:
                message, record = self.broker.invoke(call, selection)
                messages.append(message)
                tools.append(record)

    def _attempt(self, task, arm, index, trigger, deadline) -> Attempt:
        lessons = self.store.lessons(task.signature, MAX_LESSONS) if arm.template == "reflect" and self.static_arm is None else ()
        prompt = compile_prompt(task, arm, lessons)
        selection = self.broker.select(task.required_tools) if task.required_tools else NO_TOOLS
        usage, tools, started = [], [], self.clock()
        output, score, message, error_class, failure_ms = "", None, "", None, 0.0
        try:
            output = normalize_output(self._infer(task, arm, index, prompt, selection, deadline, usage, tools), prompt.wrapped)
            self.breakers[arm.model].record(True)
        except InferenceError as error:
            error_class, message = error.error_class, str(error)
            failure_ms = error.latency_ms if error.latency_ms is not None else 0.0
            if error_class in ENDPOINT_FAILURES:
                self.breakers[arm.model].record(False)
        external_s = self.clock() - started
        if error_class is None and task.acceptance:
            try:
                score, message = self.evaluator.verify(task.acceptance, output)
                error_class = None if is_pass(task.acceptance, score) else "verification_failed"
            except (EvaluationTimeout, SchemaError) as error:
                error_class, message = "verifier_error", str(error)
        latency_ms = sum(item.latency_ms for item in usage) + failure_ms + sum(item["latency_ms"] for item in tools)
        tokens_in = sum(item.tokens_in for item in usage) or prompt.input_tokens
        tokens_out = sum(item.tokens_out for item in usage)
        model = self.config.models[arm.model]
        memory = None
        if model.kv_bytes_per_token is not None:
            memory = (tokens_in + tokens_out / 2.0) * model.kv_bytes_per_token / BYTES_PER_MIB * latency_ms / 1000.0
        metrics = {
            "tokens_in": tokens_in, "tokens_out": tokens_out, "latency_ms": round(latency_ms, 3),
            "cost_usd": tokens_in * model.price_in_per_mtok / 1e6 + tokens_out * model.price_out_per_mtok / 1e6,
            "tool_calls": len(tools), "memory_mib_s": memory,
        }
        basis = "estimated" if not usage or any(item.usage_basis == "estimated" for item in usage) else usage[0].usage_basis
        return Attempt(arm, trigger, error_class is None, score, message, error_class, output, metrics, basis, prompt, tuple(tools), external_s)

    def _next_arm(self, attempt, eligible, tried):
        candidates = [arm_id for arm_id in eligible if arm_id not in tried and self.breakers[self.config.arms[arm_id].model].allow()]
        if attempt.error_class in ENDPOINT_FAILURES:
            candidates = [arm_id for arm_id in candidates if self.config.arms[arm_id].model != attempt.arm.model] or candidates
        if not candidates:
            return None
        return self.recovery.first(candidates) if self.static_arm is not None else self.recovery.choose(attempt.error_class, candidates)

    def _run_attempts(self, task, first_arm, eligible, deadline) -> list:
        attempts, arm_id, trigger = [], first_arm, None
        for index in range(1 + self.max_retries):
            attempt = self._attempt(task, self.config.arms[arm_id], index, trigger, deadline)
            attempts.append(attempt)
            if attempt.passed or attempt.error_class in ("verifier_error", "tool_budget_exceeded"):
                break
            if any(not self.broker.repeatable(call["tool"]) for call in attempt.tools):
                break
            if attempt.error_class == "verification_failed" and self.static_arm is None:
                self.store.add_lesson(task.signature, lesson_text(attempt.message))
            if deadline is not None and time.monotonic() >= deadline:
                break
            arm_id = self._next_arm(attempt, eligible, [item.arm.arm_id for item in attempts])
            if arm_id is None:
                break
            trigger = attempt.error_class
        return attempts

    def execute(self, task, deadline=None, load: float = 0.0) -> ExecutionResult:
        started = self.clock()
        eligible = self.eligible_arms(task)
        if not eligible:
            self.metrics.inc("ah_tasks_total", outcome="no_eligible_arm")
            raise NoEligibleArm(f"no configured arm satisfies the capabilities required by {task.task_id}")
        view, features = self.registry.view(), featurize(task, load)
        decision = self._decide(view, sparse(features), eligible)
        self.metrics.observe("ah_decision_seconds", self.clock() - started)
        try:
            attempts = self._run_attempts(task, decision.arm_id, eligible, deadline)
        except ToolUnavailable as error:
            self.metrics.inc("ah_tasks_total", outcome="tool_unavailable")
            raise NoEligibleArm(str(error)) from None
        best = max(enumerate(attempts), key=lambda pair: (pair[1].passed, -1.0 if pair[1].score is None else pair[1].score, pair[0]))[1]
        metrics, signal = _combine([item.metrics for item in attempts]), signal_of(task.acceptance)
        quality = None
        if signal == "semantic" and best.error_class != "verifier_error":
            quality = best.score or 0.0
        penalized = 1.0 - self.objective.penalty(metrics)
        if self.static_arm is None:
            for item in attempts[1:]:
                self.store.add_recovery(item.trigger, item.arm.arm_id, penalized if item.passed else 0.0)
        record = {
            "experience_id": self.id_factory(),
            "created_at": self.now(),
            "task_id": task.task_id,
            "task_signature": task.signature,
            "policy_version": view.active.version,
            "secondary_version": view.secondary.version if view.secondary else None,
            "secondary_share": view.share,
            "arm_id": decision.arm_id,
            "arm_sha256": self.config.arms[decision.arm_id].sha256,
            "propensity": decision.propensity,
            "explored": decision.explored,
            "eligible": eligible,
            "features": features,
            "feature_version": FEATURE_VERSION,
            "quality_signal": "none" if best.error_class == "verifier_error" else signal,
            "quality": quality,
            "passed": best.passed,
            "error_class": best.error_class,
            "reward": None if quality is None else self.objective.reward(quality, metrics),
            "metrics": metrics,
            "trajectory": [item.record() for item in attempts],
        }
        seq, digest = self.store.append_experience(record)
        if self.static_arm is None and self.learner.observe({**record, "seq": seq}) and self.worker is not None:
            self.worker.notify()
        self._report(record, attempts, self.clock() - started - sum(item.external_s for item in attempts))
        return ExecutionResult(task.task_id, "succeeded" if best.passed else "failed", best.output, record, digest)

    def _report(self, record, attempts, overhead_s) -> None:
        status, metrics = "succeeded" if record["passed"] else "failed", record["metrics"]
        self.metrics.inc("ah_tasks_total", outcome=status)
        self.metrics.inc("ah_tokens_total", metrics["tokens_in"], direction="in")
        self.metrics.inc("ah_tokens_total", metrics["tokens_out"], direction="out")
        self.metrics.inc("ah_cost_usd_total", metrics["cost_usd"])
        self.metrics.observe("ah_overhead_seconds", overhead_s)
        for item in attempts:
            self.metrics.observe("ah_inference_seconds", item.metrics["latency_ms"] / 1000.0, model=item.arm.model)
            if item.error_class:
                self.metrics.inc("ah_attempt_failures_total", error_class=item.error_class, model=item.arm.model)
        if len(attempts) > 1:
            self.metrics.inc("ah_recoveries_total", outcome=status)
        if record["explored"]:
            self.metrics.inc("ah_explorations_total")
        self.logger.log("task_completed", task_id=record["task_id"], arm_id=record["arm_id"], policy_version=record["policy_version"],
                        status=status, error_class=record["error_class"], latency_ms=metrics["latency_ms"],
                        tokens=metrics["tokens_in"] + metrics["tokens_out"], count=len(attempts))
