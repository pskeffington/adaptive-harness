import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_harness.canonical import canonical_sha256
from adaptive_harness.simulator import SimulatedWorld

TASKS = 8000
OFFLINE_OFFSET = 10_000_000
REVIEW_DELAY = 20
HARD_MIX = {"analyze": 0.45, "implement": 0.35, "transform": 0.02, "explain": 0.03, "verify": 0.15}
MEDIUM_FAILURE = {"medium": -0.25}

SCENARIOS = {
    "stationary_verified": {"mode": "verified"},
    "stationary_reviewed": {"mode": "reviewed"},
    "abrupt_degradation": {"mode": "verified", "event": 4000, "skill": MEDIUM_FAILURE},
    "gradual_degradation": {"mode": "verified", "event": 3500, "ramp": 2000, "skill": MEDIUM_FAILURE},
    "reference_degradation": {"mode": "verified", "event": 4000, "skill": {"large": -0.35}},
    "reference_degradation_reviewed": {"mode": "reviewed", "event": 4000, "skill": {"large": -0.35}},
    "workload_shift": {"mode": "verified", "event": 4000, "weights": HARD_MIX},
    "simultaneous_change": {"mode": "verified", "event": 4000, "skill": MEDIUM_FAILURE, "weights": HARD_MIX},
    "delayed_feedback": {"mode": "reviewed", "event": 4000, "skill": {"large": -0.35}, "feedback_event": 3500, "feedback_delay": 600},
    "missing_feedback": {"mode": "reviewed", "event": 4000, "skill": {"large": -0.35}, "feedback_event": 3500, "feedback_delay": None},
}


class Environment:
    def __init__(self, name: str, seed: int):
        self.spec = SCENARIOS[name]
        self.world = SimulatedWorld(seed)
        self.verified = self.spec["mode"] == "verified"
        self.event = self.spec.get("event")
        self.digests = []

    def _intensity(self, index: int) -> float:
        if self.event is None or index < self.event:
            return 0.0
        return min(1.0, (index - self.event + 1) / self.spec.get("ramp", 1))

    def task(self, index: int):
        intensity = self._intensity(index)
        self.world.skill_shift = {name: shift * intensity for name, shift in self.spec.get("skill", {}).items()}
        weights = self.spec.get("weights") if intensity > 0.0 else None
        task = self.world.generate(index, weights, self.verified)
        self.digests.append(canonical_sha256({"task": vars(task), "shift": self.world.skill_shift}))
        return task

    def offline_tasks(self):
        index = OFFLINE_OFFSET
        while True:
            yield self.world.generate(index)
            index += 1

    def review_delay(self, index: int):
        started = self.spec.get("feedback_event")
        return self.spec["feedback_delay"] if started is not None and index >= started else REVIEW_DELAY
