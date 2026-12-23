import math

PRIOR_MEAN = 0.5


class RecoveryMemory:
    def __init__(self, store, config):
        self.store = store
        self.rank = {arm_id: index for index, arm_id in enumerate(config.recovery["prior_order"])}
        self.exploration = config.recovery["exploration"]

    def first(self, candidates):
        return min(candidates, key=self.rank.__getitem__)

    def choose(self, error_class: str, candidates):
        stats = self.store.recovery_stats(error_class)
        horizon = math.log1p(sum(pulls for pulls, _ in stats.values()))

        def index(arm_id):
            pulls, reward_sum = stats.get(arm_id, (0, 0.0))
            mean = (PRIOR_MEAN + reward_sum) / (1 + pulls)
            return mean + self.exploration * math.sqrt(horizon / (1 + pulls)), -self.rank[arm_id]

        return max(candidates, key=index)


def lesson_text(message: str) -> str:
    return f"A previous attempt at a similar task failed its acceptance check: {message[:200]}."
