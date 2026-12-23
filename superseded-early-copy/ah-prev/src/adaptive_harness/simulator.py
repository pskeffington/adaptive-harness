import json
import math
import random
from dataclasses import dataclass

from .adapters import InferenceError, InferenceResult
from .compiler import compile_prompt
from .reward import Objective
from .task import Task
from .text import approx_tokens, stable_seed

DEFAULT_MIX = {"analyze": 0.3, "implement": 0.25, "transform": 0.2, "explain": 0.15, "verify": 0.1}
DIFFICULTY_SCALE = {"analyze": 1.0, "implement": 1.15, "transform": 0.65, "explain": 0.75, "verify": 0.9}
HIDDEN_KEY_RATE = {"analyze": 0.45, "implement": 0.2, "transform": 0.05, "explain": 0.1, "verify": 0.5}
TEMPLATE_BONUS = {
    "direct": {"transform": 0.06, "explain": 0.05},
    "structured": {"analyze": 0.08, "implement": 0.1, "verify": 0.07},
    "reflect": {"analyze": 0.06, "implement": 0.07, "verify": 0.05},
}
OUTPUT_BASE = {"direct": 110, "structured": 300, "reflect": 340}
MISSING_KEY_FACTOR = 0.2
TOPICS = ("billing", "telemetry", "inventory", "routing", "consent", "imaging", "ledger", "sensor", "cohort", "dosage")
SUBJECTS = ("pipeline", "report", "migration", "schedule", "audit", "dashboard", "contract", "registry")
VERBS = {"analyze": "Analyze", "implement": "Implement", "transform": "Convert", "explain": "Explain", "verify": "Verify"}
METHODS = ("stratified", "windowed", "incremental", "bootstrapped", "partitioned")
FILLER = (
    "The {topic} team met to review open items.",
    "Several stakeholders asked for a clearer {subject} overview.",
    "Background material on the {topic} program is attached.",
    "Earlier drafts of the {subject} were circulated internally.",
    "The {topic} {subject} has a long revision history.",
    "General notes from the planning session follow.",
    "Formatting conventions follow the standard style guide.",
    "Questions about scope were deferred to the next meeting.",
)


@dataclass(frozen=True)
class Truth:
    answer: str
    difficulty: float
    key_fact: str
    category: str


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


class SimulatedWorld:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.truth = {}
        self.skill_delta = {}
        self.error_delta = {}

    def generate(self, index: int, mix=None, verifier: bool = True) -> Task:
        mix = mix or DEFAULT_MIX
        rng = random.Random(stable_seed(self.seed, "task", index))
        category = rng.choices(list(mix), weights=list(mix.values()))[0]
        difficulty = min(0.98, rng.betavariate(2.2, 2.2) * DIFFICULTY_SCALE[category])
        topic, subject = rng.choice(TOPICS), rng.choice(SUBJECTS)
        answer = f"ANS-{rng.getrandbits(32):08x}"
        style = "hidden" if rng.random() < HIDDEN_KEY_RATE[category] else rng.choice(("numeric", "lexical"))
        if style == "numeric":
            key_fact = f"The calibrated threshold for the {topic} batch is {rng.randint(10, 999)} units."
        elif style == "lexical":
            key_fact = f"The {topic} {subject} relies on the {rng.choice(METHODS)} procedure."
        else:
            key_fact = f"Remember the marker phrase {rng.choice(METHODS)}-{rng.choice(METHODS)} for later."
        sentences = []
        for _ in range(rng.randint(6, 36)):
            sentences.append(rng.choice(FILLER).format(topic=rng.choice(TOPICS), subject=rng.choice(SUBJECTS)))
        if sentences and rng.random() < 0.5:
            sentences.extend(rng.sample(sentences, k=min(len(sentences), rng.randint(1, 4))))
        sentences.insert(rng.randrange(len(sentences) + 1), key_fact)
        split = rng.randint(1, max(1, len(sentences) - 1))
        context = (" ".join(sentences[:split]), " ".join(sentences[split:])) if split < len(sentences) else (" ".join(sentences),)
        task_id = f"sim-{self.seed}-{index}"
        hint = min(1.0, max(0.0, difficulty + rng.gauss(0.0, 0.08)))
        task = Task(
            task_id=task_id,
            objective=f"{VERBS[category]} the {topic} {subject} and return its result code.",
            category=category,
            constraints=("Return the result code exactly as issued.",),
            context=tuple(item for item in context if item),
            acceptance={"type": "contains_all", "terms": [answer]} if verifier else None,
            difficulty_hint=round(hint, 3),
        )
        self.truth[task_id] = Truth(answer, difficulty, key_fact, category)
        return task

    def success_probability(self, task_id, arm, spec, prompt_text) -> float:
        truth = self.truth.get(task_id)
        skill = spec.simulation["skill"] + self.skill_delta.get(spec.name, 0.0)
        if truth is None:
            return sigmoid(6.0 * (skill - 0.5))
        bonus = TEMPLATE_BONUS[arm.template].get(truth.category, 0.0)
        probability = sigmoid(6.0 * (skill + bonus - truth.difficulty))
        if truth.key_fact not in prompt_text:
            probability *= MISSING_KEY_FACTOR
        return probability

    def output_tokens(self, task_id, arm) -> int:
        truth = self.truth.get(task_id)
        difficulty = truth.difficulty if truth else 0.5
        return min(arm.max_output_tokens, int(OUTPUT_BASE[arm.template] * (0.6 + difficulty)))

    @staticmethod
    def latency_ms(spec, tokens_in, tokens_out, noise=1.0) -> float:
        sim = spec.simulation
        return (sim["latency_ms_base"] + tokens_in * sim["prefill_ms_per_token"] + tokens_out * 1000.0 / sim["tokens_per_s"]) * noise

    def expected_reward(self, task, arm, spec, objective: Objective) -> float:
        prompt = compile_prompt(task, arm)
        text = "\n".join(message["content"] for message in prompt.messages)
        probability = self.success_probability(task.task_id, arm, spec, text)
        tokens_in = approx_tokens(text)
        tokens_out = self.output_tokens(task.task_id, arm)
        cost = tokens_in * spec.price_in_per_mtok / 1e6 + tokens_out * spec.price_out_per_mtok / 1e6
        metrics = {"tokens": tokens_in + tokens_out, "latency_ms": self.latency_ms(spec, tokens_in, tokens_out), "cost_usd": cost, "tool_calls": 0}
        error = min(1.0, spec.simulation["error_rate"] + self.error_delta.get(spec.name, 0.0))
        return (1.0 - error) * probability * (1.0 - objective.penalty(metrics))


class SimulatedAdapter:
    def __init__(self, world: SimulatedWorld, spec):
        self.world = world
        self.spec = spec

    def complete(self, request) -> InferenceResult:
        rng = random.Random(stable_seed(self.world.seed, request.task_id, request.arm.arm_id, request.attempt_index))
        error_rate = min(1.0, self.spec.simulation["error_rate"] + self.world.error_delta.get(self.spec.name, 0.0))
        failure_draw, success_draw, noise = rng.random(), rng.random(), math.exp(rng.gauss(0.0, 0.15))
        text = "\n".join(message.get("content") or "" for message in request.messages)
        tokens_in = approx_tokens(text)
        if failure_draw < error_rate:
            raise InferenceError("http_5xx", "simulated upstream failure", retryable=True)
        truth = self.world.truth.get(request.task_id)
        probability = self.world.success_probability(request.task_id, request.arm, self.spec, text)
        answer = truth.answer if truth and success_draw < probability else "ANS-00000000"
        output = json.dumps({"result": answer}) if request.arm.template != "direct" else answer
        tokens_out = self.world.output_tokens(request.task_id, request.arm)
        return InferenceResult(output, tokens_in, tokens_out, self.world.latency_ms(self.spec, tokens_in, tokens_out, noise), (), "stop", "simulated")
