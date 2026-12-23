import statistics
from dataclasses import dataclass

UNVERIFIED_COMPLETION_QUALITY = 1.0


@dataclass(frozen=True)
class Objective:
    weights: dict
    budgets: dict

    @classmethod
    def from_config(cls, config) -> "Objective":
        return cls(dict(config.objective["weights"]), dict(config.objective["budgets"]))

    def penalty(self, metrics: dict) -> float:
        total = 0.0
        for name, weight in self.weights.items():
            value = max(0.0, float(metrics.get(name, 0.0)))
            total += weight * min(1.0, value / self.budgets[name])
        return total

    def reward(self, quality: float, metrics: dict) -> float:
        return min(1.0, max(0.0, quality * (1.0 - self.penalty(metrics))))


def objective_metrics(metrics: dict) -> dict:
    return {
        "tokens": metrics["tokens_in"] + metrics["tokens_out"],
        "latency_ms": metrics["latency_ms"],
        "cost_usd": metrics["cost_usd"],
        "tool_calls": metrics["tool_calls"],
    }


def combine_quality(verifier_score, success: bool, feedback_values, max_feedback_weight: float):
    if not success:
        return 0.0, verifier_score is not None
    feedback = statistics.median(feedback_values) if feedback_values else None
    if verifier_score is not None:
        if feedback is None:
            return float(verifier_score), True
        return (1.0 - max_feedback_weight) * float(verifier_score) + max_feedback_weight * float(feedback), True
    if feedback is not None:
        return float(feedback), False
    return UNVERIFIED_COMPLETION_QUALITY, False
