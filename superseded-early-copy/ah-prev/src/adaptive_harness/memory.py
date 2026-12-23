class RecoveryMemory:
    def __init__(self, store, config):
        self.store = store
        order = list(config.recovery.get("prior_order") or []) + [a for a in config.arm_ids if a not in config.recovery.get("prior_order", [])]
        self.rank = {arm_id: index for index, arm_id in enumerate(order)}

    def choose(self, error_class, candidates):
        if not candidates or error_class is None:
            return None
        stats = self.store.recovery_stats(error_class)

        def key(arm_id):
            successes, failures = stats.get(arm_id, (0, 0))
            return ((successes + 1) / (successes + failures + 2), -self.rank[arm_id])

        return max(candidates, key=key)

    def update(self, error_class, arm_id, success) -> None:
        if error_class is not None:
            self.store.bump_recovery(error_class, arm_id, success)


class ToolRouter:
    def __init__(self, store, rng, lock):
        self.store = store
        self.rng = rng
        self.lock = lock

    def select(self, capability, tools):
        stats = self.store.tool_stats(capability)
        with self.lock:
            draws = [(self.rng.betavariate(stats.get(t, (0, 0))[0] + 1, stats.get(t, (0, 0))[1] + 1), -i, t) for i, t in enumerate(tools)]
        return max(draws)[2]

    def update(self, capability, tool, success) -> None:
        self.store.bump_tool(capability, tool, success)


def reflection_text(message: str) -> str:
    return f"A previous attempt at a similar task failed its acceptance check: {message[:200]}."
