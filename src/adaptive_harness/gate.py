import math
from statistics import NormalDist
from typing import NamedTuple


class Estimate(NamedTuple):
    mean: float
    se: float
    count: int

    def lower(self, z: float) -> float:
        return self.mean - z * self.se

    def upper(self, z: float) -> float:
        return self.mean + z * self.se


def clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def look_quantile(alpha: float, looks: int) -> float:
    return NormalDist().inv_cdf(1.0 - alpha / looks)


def estimate(values) -> Estimate:
    count = len(values)
    if count < 2:
        return Estimate(values[0] if values else 0.0, math.inf, count)
    mean = math.fsum(values) / count
    return Estimate(mean, math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (count - 1) / count), count)


def paired(pairs, field: str) -> Estimate:
    return estimate([getattr(left, field) - getattr(right, field) for left, right in pairs])


def regression_margin(pairs, field: str, tolerance: float) -> Estimate:
    return estimate([getattr(left, field) - (1.0 + tolerance) * getattr(right, field) for left, right in pairs])
