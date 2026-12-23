from .features import DIMENSION
from .linalg import cholesky, solve_factored

RESCALE_SPAN = 4096
TARGETS = ("reward", "quality")


class OutcomeModel:
    def __init__(self, config):
        learning = config.learning
        self.arms = tuple(config.arms)
        self.default_arm = config.default_arm
        self.discount = learning["discount"]
        self.pooled_ridge = learning["ridge_lambda"]
        self.arm_ridge = [learning["ridge_lambda"]] + [learning["arm_ridge_lambda"]] * (DIMENSION - 1)
        self.priors = {"reward": learning["prior_reward"], "quality": learning["prior_quality"]}
        self.default_arm_bonus = learning["default_arm_bonus"]
        self.position = 0
        self.reference = 0
        self.gram = {arm: [[0.0] * DIMENSION for _ in range(DIMENSION)] for arm in self.arms}
        self.moments = {target: {arm: [0.0] * DIMENSION for arm in self.arms} for target in TARGETS}
        self.samples = {arm: 0.0 for arm in self.arms}

    def advance(self, seq: int) -> None:
        self.position = max(self.position, seq)
        if self.position - self.reference > RESCALE_SPAN:
            self._rescale()

    def _rescale(self) -> None:
        self._scale(self.discount ** (self.position - self.reference))
        self.reference = self.position

    def _scale(self, factor: float) -> None:
        for arm in self.arms:
            self.gram[arm] = [[value * factor for value in row] for row in self.gram[arm]]
            self.samples[arm] *= factor
            for moments in self.moments.values():
                moments[arm] = [value * factor for value in moments[arm]]

    def forget(self, retention: float) -> None:
        self._scale(retention)

    def add(self, arm: str, seq: int, sx, reward: float, quality: float, weight: float) -> None:
        scale = weight * self.discount ** (self.reference - seq)
        gram, reward_moment, quality_moment = self.gram[arm], self.moments["reward"][arm], self.moments["quality"][arm]
        for i, vi in sx:
            weighted = scale * vi
            reward_moment[i] += weighted * reward
            quality_moment[i] += weighted * quality
            row = gram[i]
            for j, vj in sx:
                row[j] += weighted * vj
        self.samples[arm] += scale

    def effective_samples(self) -> float:
        return self.discount ** (self.position - self.reference) * sum(self.samples.values())

    def fit(self) -> dict:
        factor, size = self.discount ** (self.position - self.reference), range(DIMENSION)
        gram = {arm: [[factor * value for value in row] for row in self.gram[arm]] for arm in self.arms}
        moments = {target: {arm: [factor * value for value in self.moments[target][arm]] for arm in self.arms} for target in TARGETS}
        pooled = cholesky([[sum(gram[arm][i][j] for arm in self.arms) + (self.pooled_ridge if i == j else 0.0) for j in size] for i in size])
        shared = {}
        for target in TARGETS:
            total = [sum(moments[target][arm][i] for arm in self.arms) for i in size]
            total[0] += self.pooled_ridge * self.priors[target]
            shared[target] = solve_factored(pooled, total)
        arms = {}
        for arm in self.arms:
            lower = cholesky([[gram[arm][i][j] + (self.arm_ridge[i] if i == j else 0.0) for j in size] for i in size])
            bonus = self.default_arm_bonus if arm == self.default_arm else 0.0
            arms[arm] = {"n_eff": max(0.0, factor * self.samples[arm])}
            for target in TARGETS:
                center = [shared[target][0] + bonus] + shared[target][1:]
                arms[arm][target] = solve_factored(lower, [moments[target][arm][i] + self.arm_ridge[i] * center[i] for i in size])
        return arms
