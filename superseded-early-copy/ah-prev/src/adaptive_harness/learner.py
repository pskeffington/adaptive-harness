import math
import threading
from dataclasses import dataclass

from .features import DIMENSION, FEATURE_VERSION
from .linalg import dot_sparse, inverse_spd, matvec, sparse
from .policy import CompiledPolicy, prior_params
from .reward import Objective, combine_quality, objective_metrics

RENORMALIZE_SPAN = 4096


@dataclass
class Row:
    seq: int
    sx: list
    arm: str
    propensity: float
    eligible: tuple
    reward: float
    weight: float
    passed: bool
    verified: bool
    policy_version: int


def weighted_mean_se(pairs):
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return 0.0, math.inf, 0.0
    mean = sum(d * w for d, w in pairs) / total
    variance = sum((w * (d - mean)) ** 2 for d, w in pairs) / total**2
    squares = sum(w * w for _, w in pairs)
    return mean, math.sqrt(variance), total * total / squares


def dr_differences(rows, policy_a, policy_b, reward_theta, propensity_floor):
    pairs = []
    for row in rows:
        if row.weight <= 0.0 or row.propensity is None:
            continue
        eligible = [arm for arm in row.eligible if arm in reward_theta]
        if row.arm not in eligible:
            continue
        estimates = {arm: dot_sparse(reward_theta[arm], row.sx) for arm in eligible}
        correction = (row.reward - estimates[row.arm]) / max(row.propensity, propensity_floor)
        action_a = policy_a.greedy(row.sx, eligible)
        action_b = policy_b.greedy(row.sx, eligible)
        value_a = estimates[action_a] + (correction if action_a == row.arm else 0.0)
        value_b = estimates[action_b] + (correction if action_b == row.arm else 0.0)
        pairs.append((value_a - value_b, row.weight))
    return pairs


class Learner:
    def __init__(self, config, store, registry, metrics=None, logger=None):
        self.config = config
        self.store = store
        self.registry = registry
        self.metrics = metrics
        self.logger = logger
        self.objective = Objective.from_config(config)
        exploration, learning, regression = config.exploration, config.learning, config.regression
        self.gamma = exploration["discount"]
        self.lam = exploration["ridge_lambda"]
        self.arm_lam = exploration["arm_ridge_lambda"]
        self.alpha = exploration["alpha"]
        self.epsilon = exploration["epsilon"]
        self.learning = learning
        self.regression = regression
        self.feedback_weight = config.feedback["max_weight"]
        self.prior = prior_params(config)
        self.arm_ids = config.arm_ids
        self.lock = threading.RLock()
        self.pending = 0
        self.last_change_seq = 0
        self.t = 0
        self._reset()

    def _reset(self) -> None:
        self.U = {arm: [[0.0] * DIMENSION for _ in range(DIMENSION)] for arm in self.arm_ids}
        self.u = {arm: [0.0] * DIMENSION for arm in self.arm_ids}
        self.n = {arm: 0.0 for arm in self.arm_ids}
        self.t_ref = self.t
        self.window = []
        self.live = []
        self.snapshot = {arm: value for arm, value in self.prior.items()}

    def row_from_record(self, record, feedback=()):
        if record["kind"] != "decision" or record["propensity"] is None:
            return None
        if record["feature_version"] != FEATURE_VERSION or record["arm_id"] not in self.U:
            return None
        quality, verified = combine_quality(record["verifier_score"], record["success"], list(feedback), self.feedback_weight)
        if verified:
            weight = 1.0
        elif feedback:
            weight = self.learning["unverified_weight"]
        else:
            weight = 0.0
        reward = self.objective.reward(quality, objective_metrics(record["metrics"]))
        return Row(record["seq"], sparse(record["features"]), record["arm_id"], record["propensity"], tuple(record["eligible"]),
                   reward, weight, bool(record["passed"]), verified, record["policy_version"])

    def _accumulate(self, row, sign: float) -> None:
        if row.weight <= 0.0:
            return
        scale = sign * row.weight * self.gamma ** (self.t_ref - row.seq)
        matrix, vector = self.U[row.arm], self.u[row.arm]
        for i, vi in row.sx:
            vector[i] += scale * row.reward * vi
            line = matrix[i]
            for j, vj in row.sx:
                line[j] += scale * vi * vj
        self.n[row.arm] += scale

    def _renormalize(self) -> None:
        factor = self.gamma ** (self.t - self.t_ref)
        for arm in self.arm_ids:
            self.U[arm] = [[v * factor for v in line] for line in self.U[arm]]
            self.u[arm] = [v * factor for v in self.u[arm]]
            self.n[arm] *= factor
        self.t_ref = self.t

    def _ingest(self, row) -> None:
        self.t = max(self.t, row.seq)
        if self.t - self.t_ref > RENORMALIZE_SPAN:
            self._renormalize()
        self._accumulate(row, 1.0)

    def materialize(self) -> dict:
        with self.lock:
            factor = self.gamma ** (self.t - self.t_ref)
            prior = self.learning["prior_reward"]
            pooled = [[(self.lam if i == j else 0.0) + factor * sum(self.U[arm][i][j] for arm in self.arm_ids)
                       for j in range(DIMENSION)] for i in range(DIMENSION)]
            pooled_rhs = [(self.lam * prior if i == 0 else 0.0) + factor * sum(self.u[arm][i] for arm in self.arm_ids)
                          for i in range(DIMENSION)]
            shared = matvec(inverse_spd(pooled), pooled_rhs)
            shrink = [self.lam] + [self.arm_lam] * (DIMENSION - 1)
            params = {}
            for arm in self.arm_ids:
                offset = self.prior[arm][0][0] - prior
                center = [shared[0] + offset] + shared[1:]
                matrix = [[(shrink[i] if i == j else 0.0) + factor * self.U[arm][i][j] for j in range(DIMENSION)] for i in range(DIMENSION)]
                vector = [shrink[i] * center[i] + factor * self.u[arm][i] for i in range(DIMENSION)]
                a_inv = inverse_spd(matrix)
                params[arm] = (matvec(a_inv, vector), a_inv, factor * self.n[arm])
            return params

    def _compiled(self, params) -> CompiledPolicy:
        return CompiledPolicy(None, self.arm_ids, {arm: (v[0], v[1]) for arm, v in params.items()}, self.alpha, self.epsilon)

    def rebuild(self) -> int:
        with self.lock:
            records = self.store.recent_decisions(self.learning["replay_capacity"])
            feedback = self.store.feedback_for(record["experience_id"] for record in records)
            self.t = records[0]["seq"] if records else 0
            self._reset()
            active = self.registry.active().version
            count = 0
            for record in records:
                row = self.row_from_record(record, feedback.get(record["experience_id"], ()))
                if row is None:
                    continue
                self._ingest(row)
                count += 1
                if row.policy_version == active:
                    self.live.append(row)
            self.live = self.live[-self.regression["window"]:]
            self.snapshot = self.materialize()
            self.last_change_seq = self.t
            return count

    def observe(self, record) -> bool:
        with self.lock:
            row = self.row_from_record(record)
            if row is None:
                return False
            self._ingest(row)
            self.window.append(row)
            if row.policy_version == self.registry.active().version:
                self.live.append(row)
                if len(self.live) > 2 * self.regression["window"]:
                    self.live = self.live[-self.regression["window"]:]
            self.pending += 1
            return self.pending >= self.learning["interval_experiences"]

    def apply_feedback(self, record, previous, current) -> bool:
        with self.lock:
            if record["seq"] <= self.t - self.learning["replay_capacity"]:
                return False
            old = self.row_from_record(record, previous)
            new = self.row_from_record(record, current)
            if old is None or new is None:
                return False
            self._accumulate(old, -1.0)
            self._accumulate(new, 1.0)
            for rows in (self.window, self.live):
                for index, row in enumerate(rows):
                    if row.seq == new.seq:
                        rows[index] = new
            return True

    def step(self) -> dict:
        with self.lock:
            self.pending = 0
            result = {"optimize": self.optimize(), "regression": self.check_regression()}
        if self.logger:
            self.logger.log("learning_step", action=result["optimize"]["action"], detail=result["regression"]["action"])
        return result

    def optimize(self) -> dict:
        with self.lock:
            rows = [row for row in self.window if row.weight > 0.0]
            cfg = self.learning
            if len(rows) < cfg["min_window"]:
                return {"action": "accumulating", "window": len(rows)}
            incumbent = self.registry.active()
            candidate = self._compiled(self.snapshot)
            reward_theta = {arm: value[0] for arm, value in self.snapshot.items()}
            mean, se, ess = weighted_mean_se(dr_differences(rows, candidate, incumbent, reward_theta, cfg["propensity_floor"]))
            current = self.materialize()
            samples = sum(value[2] for value in current.values())
            lower = mean - cfg["z"] * se
            detail = {"window": len(rows), "dr_gain": mean, "dr_se": se, "lower_bound": lower, "ess": ess,
                      "effective_samples": samples, "seq": self.t, "incumbent": incumbent.version}
            cooling = self.t < self.last_change_seq + cfg["cooldown"]
            if not cooling and samples >= cfg["min_samples"] and lower > cfg["min_improvement"]:
                epsilon = max(self.config.exploration["epsilon_floor"], incumbent.epsilon * self.config.exploration["epsilon_decay"])
                detail["epsilon"] = epsilon
                version = self.registry.promote(self.snapshot, {"kind": "ope_promotion", **detail}, "dr_lower_bound", detail, epsilon)
                self.snapshot = current
                self.window = []
                self.live = []
                self.last_change_seq = self.t
                if self.metrics:
                    self.metrics.inc("ah_policy_promotions_total")
                return {"action": "promoted", "version": version, **detail}
            if not cooling and len(rows) < cfg["max_window"] and lower <= cfg["min_improvement"] < mean:
                return {"action": "accumulating", **detail}
            self.snapshot = current
            self.window = []
            return {"action": "cooldown" if cooling else "rejected", **detail}

    def check_regression(self) -> dict:
        with self.lock:
            cfg = self.regression
            active = self.registry.active()
            parent_version = self.registry.body(active.version)["parent_version"]
            if parent_version is None:
                return {"action": "no_parent"}
            live = [row for row in self.live if row.weight > 0.0 and row.policy_version == active.version][-cfg["window"]:]
            if len(live) < cfg["min_samples"]:
                return {"action": "insufficient", "samples": len(live)}
            parent = self.registry.compiled(parent_version)
            reward_theta = {arm: value[0] for arm, value in self.snapshot.items()}
            mean, se, ess = weighted_mean_se(dr_differences(live, active, parent, reward_theta, self.learning["propensity_floor"]))
            verified = [row for row in live if row.verified]
            live_pass = sum(row.passed for row in verified) / len(verified) if verified else None
            parent_pass = self.store.pass_rate(parent_version, cfg["window"])
            statistical = mean < -cfg["delta"] and mean + cfg["z"] * se < 0.0
            guardrail = live_pass is not None and parent_pass is not None and live_pass < parent_pass - cfg["max_pass_rate_drop"]
            detail = {"samples": len(live), "dr_difference": mean, "dr_se": se, "live_pass_rate": live_pass,
                      "parent_pass_rate": parent_pass, "seq": self.t}
            if not (statistical or guardrail):
                return {"action": "ok", **detail}
            reason = "dr_regression" if statistical else "pass_rate_guardrail"
            restored = self.registry.rollback(reason, detail)
            self.live = []
            self.window = []
            self.snapshot = self.materialize()
            self.last_change_seq = self.t
            if self.metrics:
                self.metrics.inc("ah_policy_rollbacks_total")
            if self.logger:
                self.logger.log("policy_rollback", version=active.version, reason=reason)
            return {"action": "rollback", "restored": restored, "reason": reason, **detail}


class LearnerWorker:
    def __init__(self, learner):
        self.learner = learner
        self.event = threading.Event()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ah-learner", daemon=True)
        self.last_result = None

    def start(self) -> None:
        self.thread.start()

    def notify(self) -> None:
        self.event.set()

    def _run(self) -> None:
        while not self.stopping.is_set():
            if self.event.wait(timeout=1.0):
                self.event.clear()
                if self.stopping.is_set():
                    break
                try:
                    self.last_result = self.learner.step()
                except Exception as error:
                    self.last_result = {"error": type(error).__name__}
                    if self.learner.logger:
                        self.learner.logger.log("learning_failed", reason=type(error).__name__)

    def stop(self) -> None:
        self.stopping.set()
        self.event.set()
        self.thread.join(timeout=5)
