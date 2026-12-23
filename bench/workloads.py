import itertools
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_harness.config import load_config
from adaptive_harness.reward import Objective
from adaptive_harness.runtime import build_runtime
from adaptive_harness.simulator import DEFAULT_MIX, SimulatedWorld, VirtualClock
from adaptive_harness.telemetry import JsonLogger
from adaptive_harness.text import stable_seed

TUNING_SEEDS = tuple(range(900, 905))
EVALUATION_SEEDS = tuple(range(100, 110))
SECONDS_PER_TASK = 1.0
SHIFTED_MIX = {"implement": 0.35, "verify": 0.25, "analyze": 0.25, "transform": 0.1, "explain": 0.05}
SHIFTED_SKILL = {"medium": -0.25}
CONFIG_PATH = ROOT / "config" / "simulation.json"


def uniform(*parts) -> float:
    return stable_seed(*parts) / 2.0**64


def percentile(values, quantile):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(quantile * len(ordered))) - 1] if ordered else None


class Workload:
    def __init__(self, seed: int, tasks: int, verified_rate: float = 1.0, shift_at=None, outage=None):
        self.seed = seed
        self.tasks = tasks
        self.verified_rate = verified_rate
        self.shift_at = shift_at
        self.outage = outage
        self.world = SimulatedWorld(seed)
        self.clock = VirtualClock()

    def __iter__(self):
        for index in range(self.tasks):
            shifted = self.shift_at is not None and index >= self.shift_at
            self.world.skill_shift = SHIFTED_SKILL if shifted else {}
            if self.outage is not None:
                model, first, last = self.outage
                self.world.error_shift = {model: 1.0} if first <= index < last else {}
            verifiable = uniform(self.seed, "verifier", index) < self.verified_rate
            self.clock.advance(SECONDS_PER_TASK)
            yield index, self.world.generate(index, SHIFTED_MIX if shifted else DEFAULT_MIX, verifiable)

    def solved(self, task, output: str) -> bool:
        return self.world.truth[task.task_id].answer in output


def simulated_runtime(config, workload, db_path=":memory:", static_arm=None, background_learning=False):
    ids, ticks = itertools.count(), itertools.count()
    return build_runtime(
        config, db_path, seed=workload.seed, world=workload.world, static_arm=static_arm, background_learning=background_learning,
        logger=JsonLogger(enabled=False), connect_tools=False, id_factory=lambda: f"exp-{next(ids):08d}",
        now=lambda: f"tick-{next(ticks):010d}", breaker_clock=workload.clock,
    )


def one_shot_values(workload, task, config, objective) -> dict:
    single = {**config.recovery, "max_retries": 0}
    return workload.world.episode_values(task, type("View", (), {"recovery": single, "arms": config.arms, "models": config.models}), objective)


def outcome_reward(workload, task, result, objective) -> float:
    return objective.reward(1.0 if workload.solved(task, result.output) else 0.0, result.record["metrics"])


__all__ = ["CONFIG_PATH", "DEFAULT_MIX", "EVALUATION_SEEDS", "Objective", "ROOT", "TUNING_SEEDS", "Workload", "load_config",
           "one_shot_values", "outcome_reward", "percentile", "simulated_runtime", "uniform"]
