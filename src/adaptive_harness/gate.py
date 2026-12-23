import collections
import math
from statistics import NormalDist
from typing import NamedTuple

from .linalg import dot_sparse

QUALITY_FLOOR = 0.05


class GateRow(NamedTuple):
    seq: int
    sx: list
    eligible: tuple
    chosen: int
    propensity: float
    reward: float
    quality: float
    weight: float


class Estimate(NamedTuple):
    mean: float
    se: float

    def lower(self, z: float) -> float:
        return self.mean - z * self.se

    def upper(self, z: float) -> float:
        return self.mean + z * self.se


def clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def look_quantile(alpha: float, looks: int) -> float:
    return NormalDist().inv_cdf(1.0 - alpha / looks)


def _summary(values) -> Estimate:
    count = len(values)
    mean = math.fsum(values) / count
    return Estimate(mean, math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (count - 1) / count))


class Contrast:
    def __init__(self, candidate, baseline, limit: int):
        self.candidate = candidate
        self.baseline = baseline
        self.limit = limit
        self.rows = collections.OrderedDict()

    def _contributions(self, row):
        shift = [p - q for p, q in zip(self.candidate.distribution(row.sx, row.eligible), self.baseline.distribution(row.sx, row.eligible))]
        ratio, values = shift[row.chosen] / row.propensity, []
        for observed, model in ((row.reward, self.candidate.reward), (row.quality, self.candidate.quality)):
            predicted = [clamp(dot_sparse(model[arm], row.sx)) for arm in row.eligible]
            values.append(sum(s * p for s, p in zip(shift, predicted)) + ratio * (observed - predicted[row.chosen]))
        return tuple(values)

    def put(self, row) -> None:
        self.rows[row.seq] = self._contributions(row) if row.weight > 0.0 else None
        if len(self.rows) > self.limit:
            self.rows.popitem(last=False)

    def replace(self, row) -> None:
        if row.seq in self.rows:
            self.rows[row.seq] = self._contributions(row) if row.weight > 0.0 else None

    @property
    def observed(self) -> int:
        return len(self.rows)

    def evidence(self) -> list:
        return [values for values in self.rows.values() if values is not None]


def summarize(evidence):
    return _summary([values[0] for values in evidence]), _summary([values[1] for values in evidence])


def forecast(contexts, candidate, baseline, share: float, evidence_tasks: int):
    totals = {"reward": ([], []), "quality": ([], [])}
    for sx, eligible in contexts:
        proposed, current = candidate.distribution(sx, eligible), baseline.distribution(sx, eligible)
        reward_shift = quality_shift = reward_noise = quality_noise = 0.0
        for arm, p, q in zip(eligible, proposed, current):
            reward, quality = clamp(dot_sparse(candidate.reward[arm], sx)), clamp(dot_sparse(candidate.quality[arm], sx))
            bounded = min(1.0 - QUALITY_FLOOR, max(QUALITY_FLOOR, quality))
            leverage = (p - q) ** 2 / ((1.0 - share) * q + share * p) * bounded * (1.0 - bounded)
            reward_shift += (p - q) * reward
            quality_shift += (p - q) * quality
            quality_noise += leverage
            reward_noise += leverage * min(1.0, reward / bounded) ** 2
        for name, shift, noise in (("reward", reward_shift, reward_noise), ("quality", quality_shift, quality_noise)):
            totals[name][0].append(shift)
            totals[name][1].append(noise)
    count, estimates = len(contexts), []
    for shifts, noises in totals.values():
        mean = sum(shifts) / count
        spread = sum((shift - mean) ** 2 for shift in shifts) / count
        estimates.append(Estimate(mean, math.sqrt((sum(noises) / count + spread) / evidence_tasks)))
    return estimates
