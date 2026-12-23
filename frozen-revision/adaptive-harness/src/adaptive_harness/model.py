from .features import DIMENSION
from .linalg import cholesky, solve_factored

TARGETS = ("reward", "quality", "first_pass", "log_latency", "log_cost")


def fit_outcomes(observations, config, position: int) -> dict:
    learning, size = config.learning, range(DIMENSION)
    discount, priors = learning["discount"], {"reward": learning["prior_reward"], "quality": learning["prior_quality"], "first_pass": learning["prior_quality"]}
    gram = {arm: [[0.0] * DIMENSION for _ in size] for arm in config.arms}
    moments = {arm: {target: [0.0] * DIMENSION for target in TARGETS} for arm in config.arms}
    samples = {arm: 0.0 for arm in config.arms}
    for item in observations:
        weight = item.fit_weight * discount ** (position - item.seq)
        rows, sums = gram[item.arm], moments[item.arm]
        samples[item.arm] += weight
        targets = [(sums[target], getattr(item, target)) for target in TARGETS]
        for i, vi in item.sx:
            weighted = weight * vi
            for vector, value in targets:
                vector[i] += weighted * value
            row = rows[i]
            for j, vj in item.sx:
                row[j] += weighted * vj
    ridge = learning["ridge_lambda"]
    arm_ridge = [ridge] + [learning["arm_ridge_lambda"]] * (DIMENSION - 1)
    pooled = cholesky([[sum(gram[arm][i][j] for arm in config.arms) + (ridge if i == j else 0.0) for j in size] for i in size])
    total, shared = sum(samples.values()), {}
    for target in TARGETS:
        combined = [sum(moments[arm][target][i] for arm in config.arms) for i in size]
        prior = priors.get(target, combined[0] / total if total > 0.0 else 0.0)
        shared[target] = solve_factored(pooled, [combined[0] + ridge * prior] + combined[1:])
    result = {}
    for arm in config.arms:
        lower = cholesky([[gram[arm][i][j] + (arm_ridge[i] if i == j else 0.0) for j in size] for i in size])
        result[arm] = {"n_eff": samples[arm]}
        for target in TARGETS:
            result[arm][target] = solve_factored(lower, [moments[arm][target][i] + arm_ridge[i] * shared[target][i] for i in size])
    return result
