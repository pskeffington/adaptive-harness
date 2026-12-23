import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor

from workloads import CONFIG_PATH, EVALUATION_SEEDS, ROOT, TUNING_SEEDS, Objective, Workload, load_config, one_shot_values, outcome_reward, simulated_runtime

from adaptive_harness.features import DIMENSION, featurize
from adaptive_harness.linalg import cholesky, dot_sparse, solve_spd, sparse
from adaptive_harness.model import RewardModel
from adaptive_harness.policy import PolicySnapshot, prior_theta

UPDATE_INTERVAL = 50
GRIDS = {
    "epsilon_greedy_disjoint": [{"epsilon": e} for e in (0.05, 0.1, 0.2)],
    "epsilon_greedy_pooled": [{"epsilon": e} for e in (0.05, 0.1, 0.2)],
    "linucb_pooled": [{"alpha": a} for a in (0.05, 0.15, 0.4)],
    "linear_thompson_pooled": [{"scale": s} for s in (0.05, 0.15, 0.4)],
    "inverse_gap_pooled": [{"gamma_scale": g, "cap": c} for g in (2.0, 5.0, 15.0) for c in (0.1, 0.15, 0.25)],
    "ucb1_context_free": [{"alpha": a} for a in (0.05, 0.15, 0.4)],
}
EXACT_PROPENSITIES = {"epsilon_greedy_disjoint", "epsilon_greedy_pooled", "inverse_gap_pooled"}


def build_table(setting, seed, tasks):
    config = load_config(CONFIG_PATH)
    objective = Objective.from_config(config)
    rewards, contexts, expected = [], [], []
    for arm in config.arms:
        workload = Workload(seed, tasks, verified_rate=1.0 if setting == "verified" else 0.0)
        runtime = simulated_runtime(config, workload, static_arm=arm)
        column = []
        for _, task in workload:
            column.append(outcome_reward(workload, task, runtime.engine.execute(task), objective))
            if not rewards:
                contexts.append(sparse(featurize(task)))
                expected.append(workload.world.episode_values(task, config, objective) if setting == "verified" else one_shot_values(workload, task, config, objective))
        runtime.close()
        rewards.append(column)
    return contexts, list(zip(*rewards)), expected


def inverse(matrix):
    size = range(DIMENSION)
    columns = [solve_spd(matrix, [1.0 if i == j else 0.0 for i in size]) for j in size]
    return [[0.5 * (columns[i][j] + columns[j][i]) for j in size] for i in size]


def covariance(model, arm):
    factor, size = model.discount ** (model.position - model.reference), range(DIMENSION)
    return inverse([[factor * model.gram[arm][i][j] + (model.arm_ridge[i] if i == j else 0.0) for j in size] for i in size])


def quadratic(matrix, sx):
    return sum(vi * vj * matrix[i][j] for i, vi in sx for j, vj in sx)


class Selector:
    def __init__(self, name, parameters, config, seed):
        self.name, self.parameters, self.config = name, parameters, config
        self.arms = tuple(config.arms)
        self.rng = random.Random(seed)
        self.model = RewardModel(config)
        self.theta = prior_theta(config)
        self.pulls = {arm: [0, 0.0] for arm in self.arms}
        self.uncertainty = None
        self.samples = 0.0

    def refresh(self):
        if self.name == "epsilon_greedy_disjoint":
            factor, size, prior = self.model.discount ** (self.model.position - self.model.reference), range(DIMENSION), prior_theta(self.config)
            for arm in self.arms:
                matrix = [[factor * self.model.gram[arm][i][j] + (1.0 if i == j else 0.0) for j in size] for i in size]
                self.theta[arm] = solve_spd(matrix, [factor * self.model.moment[arm][i] + prior[arm][i] for i in size])
        elif self.name != "ucb1_context_free":
            self.theta, samples = self.model.fit()
            self.samples = sum(samples.values())
        if self.name == "linucb_pooled":
            self.uncertainty = {arm: covariance(self.model, arm) for arm in self.arms}
        if self.name == "linear_thompson_pooled":
            self.uncertainty = {arm: cholesky(covariance(self.model, arm)) for arm in self.arms}

    def choose(self, sx):
        if self.name.startswith("epsilon"):
            if self.rng.random() < self.parameters["epsilon"]:
                return self.rng.choice(self.arms)
            return max(self.arms, key=lambda arm: dot_sparse(self.theta[arm], sx))
        if self.name == "inverse_gap_pooled":
            gamma = self.parameters["gamma_scale"] * math.sqrt(len(self.arms) * self.samples / DIMENSION)
            snapshot = PolicySnapshot(None, None, self.theta, gamma, self.parameters["cap"])
            return self.rng.choices(self.arms, weights=snapshot.distribution(sx, self.arms))[0]
        if self.name == "ucb1_context_free":
            total = sum(count for count, _ in self.pulls.values())
            return max(self.arms, key=lambda arm: (0.5 + self.pulls[arm][1]) / (1 + self.pulls[arm][0]) + self.parameters["alpha"] * math.sqrt(math.log1p(total) / (1 + self.pulls[arm][0])))
        if self.uncertainty is None:
            return self.config.default_arm
        if self.name == "linucb_pooled":
            return max(self.arms, key=lambda arm: dot_sparse(self.theta[arm], sx) + self.parameters["alpha"] * math.sqrt(quadratic(self.uncertainty[arm], sx)))
        scale, scores = self.parameters["scale"], {}
        for arm in self.arms:
            noise = [self.rng.gauss(0.0, 1.0) for _ in range(DIMENSION)]
            scores[arm] = dot_sparse(self.theta[arm], sx) + scale * sum(v * sum(self.uncertainty[arm][i][k] * noise[k] for k in range(i + 1)) for i, v in sx)
        return max(scores, key=scores.get)

    def update(self, step, sx, arm, reward):
        self.model.advance(step)
        self.model.add(arm, step, sx, reward, 1.0)
        self.pulls[arm][0] += 1
        self.pulls[arm][1] += reward


def replay(table, name, parameters, config, seed):
    contexts, rewards, expected = table
    selector, position = Selector(name, parameters, config, seed), {arm: i for i, arm in enumerate(config.arms)}
    values, choose_s, refresh_s = [], 0.0, 0.0
    for step, sx in enumerate(contexts, start=1):
        started = time.perf_counter()
        arm = selector.choose(sx)
        choose_s += time.perf_counter() - started
        selector.update(step, sx, arm, rewards[step - 1][position[arm]])
        values.append(expected[step - 1][arm])
        if step % UPDATE_INTERVAL == 0:
            started = time.perf_counter()
            selector.refresh()
            refresh_s += time.perf_counter() - started
    count, tail = len(values), values[-len(values) // 4:]
    return {"mean_value": sum(values) / count, "final_quarter_value": sum(tail) / len(tail), "decision_us": choose_s / count * 1e6,
            "refresh_ms": refresh_s / (count // UPDATE_INTERVAL) * 1e3}


def evaluate_seed(job):
    setting, seed, tasks, choices = job
    config, table = load_config(CONFIG_PATH), build_table(setting, seed, tasks)
    expected, count = table[2], tasks
    fixed = {arm: sum(row[arm] for row in expected) / count for arm in config.arms}
    result = {"seed": seed, "static_default": fixed[config.default_arm], "best_fixed": max(fixed.values()), "best_fixed_arm": max(fixed, key=fixed.get),
              "oracle": sum(max(row.values()) for row in expected) / count, "algorithms": {}}
    for name, grid in choices.items():
        result["algorithms"][name] = [{"parameters": parameters, **replay(table, name, parameters, config, seed)} for parameters in grid]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("tune", "evaluate"), required=True)
    parser.add_argument("--setting", choices=("verified", "reviewed"), required=True)
    parser.add_argument("--tasks", type=int, default=6000)
    parser.add_argument("--out", default=str(ROOT / "bench" / "results"))
    arguments = parser.parse_args()
    target = f"{arguments.out}/algorithms-{arguments.setting}"
    if arguments.phase == "tune":
        seeds, choices = TUNING_SEEDS, GRIDS
    else:
        with open(f"{target}-tune.json", encoding="utf-8") as handle:
            selected = json.load(handle)["selected"]
        seeds, choices = EVALUATION_SEEDS, {name: [parameters] for name, parameters in selected.items()}
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(evaluate_seed, [(arguments.setting, seed, arguments.tasks, choices) for seed in seeds]))
    selected = {}
    for name, grid in choices.items():
        means = [sum(run["algorithms"][name][i]["mean_value"] for run in runs) / len(runs) for i in range(len(grid))]
        selected[name] = grid[means.index(max(means))]
    payload = {"phase": arguments.phase, "setting": arguments.setting, "tasks": arguments.tasks, "seeds": list(seeds), "selected": selected,
               "exact_propensities": sorted(EXACT_PROPENSITIES), "runs": runs}
    with open(f"{target}-{arguments.phase}.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
    for name in choices:
        index = choices[name].index(selected[name])
        rows = [run["algorithms"][name][index] for run in runs]
        print(name, selected[name], {key: round(sum(row[key] for row in rows) / len(rows), 4) for key in ("mean_value", "final_quarter_value", "decision_us", "refresh_ms")})
    print({key: round(sum(run[key] for run in runs) / len(runs), 4) for key in ("static_default", "best_fixed", "oracle")})


if __name__ == "__main__":
    main()
