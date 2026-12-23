PRIOR_STRENGTH = 20.0
PRIOR_SUCCESS = 0.8
RANK_DISCOUNT = 0.05


class RecoveryMemory:
    def __init__(self, store, config):
        self.store = store
        self.rank = {arm_id: index for index, arm_id in enumerate(config.recovery["prior_order"])}

    def first(self, candidates):
        return min(candidates, key=self.rank.__getitem__)

    def choose(self, error_class: str, candidates):
        stats = self.store.recovery_stats(error_class)

        def expected(arm_id):
            successes, failures = stats.get(arm_id, (0, 0))
            prior = PRIOR_SUCCESS - RANK_DISCOUNT * self.rank[arm_id]
            return (PRIOR_STRENGTH * prior + successes) / (PRIOR_STRENGTH + successes + failures), -self.rank[arm_id]

        return max(candidates, key=expected)


def lesson_text(message: str) -> str:
    return f"A previous attempt at a similar task failed its acceptance check: {message[:200]}."
