import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .canonical import canonical_sha256, canonicalize, parse_strict
from .config import load_schema
from .features import DIMENSION, FEATURE_VERSION
from .linalg import dot_sparse, identity, quad_sparse
from .schema import validate

POLICY_SCHEMA = "ah-policy/1.0.0"
ALGORITHM = "discounted_linucb_epsilon_greedy"


class PolicyRejected(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Decision:
    arm_id: str
    propensity: float
    explored: bool
    greedy_arm: str


class CompiledPolicy:
    def __init__(self, version, arm_order, params, alpha, epsilon):
        self.version = version
        self.order = {arm_id: index for index, arm_id in enumerate(arm_order)}
        self.params = params
        self.alpha = alpha
        self.epsilon = epsilon

    @classmethod
    def from_body(cls, body: dict, config) -> "CompiledPolicy":
        params = {arm_id: (value["theta"], value["a_inv"]) for arm_id, value in body["arms"].items()}
        return cls(body["version"], config.arm_ids, params, body["alpha"], body["epsilon"])

    def score(self, arm_id: str, sx) -> float:
        theta, a_inv = self.params[arm_id]
        return dot_sparse(theta, sx) + self.alpha * math.sqrt(max(0.0, quad_sparse(a_inv, sx)))

    def greedy(self, sx, eligible) -> str:
        best, best_key = None, None
        for arm_id in eligible:
            key = (self.score(arm_id, sx), -self.order[arm_id])
            if best_key is None or key > best_key:
                best, best_key = arm_id, key
        return best

    def decide(self, sx, eligible, rng) -> Decision:
        greedy = self.greedy(sx, eligible)
        count = len(eligible)
        epsilon = self.epsilon if count > 1 else 0.0
        explored = count > 1 and rng.random() < epsilon
        arm_id = eligible[rng.randrange(count)] if explored else greedy
        propensity = (1.0 - epsilon) * (1.0 if arm_id == greedy else 0.0) + epsilon / count
        return Decision(arm_id, propensity, explored, greedy)


def prior_params(config) -> dict:
    lam = config.exploration["ridge_lambda"]
    params = {}
    for arm in config.arms:
        prior = config.learning["prior_reward_default"] if arm.arm_id == config.default_arm else config.learning["prior_reward"]
        params[arm.arm_id] = ([prior] + [0.0] * (DIMENSION - 1), identity(DIMENSION, 1.0 / lam), 0.0)
    return params


def build_body(config, version, parent_version, params, training, alpha=None, epsilon=None) -> dict:
    return {
        "policy_schema": POLICY_SCHEMA,
        "version": version,
        "parent_version": parent_version,
        "algorithm": ALGORITHM,
        "feature_version": FEATURE_VERSION,
        "dimension": DIMENSION,
        "alpha": config.exploration["alpha"] if alpha is None else alpha,
        "epsilon": config.exploration["epsilon"] if epsilon is None else epsilon,
        "arm_registry_sha256": config.registry_sha256,
        "objective_sha256": config.objective_sha256,
        "arms": {
            arm_id: {"theta": [float(v) for v in theta], "a_inv": [[float(v) for v in row] for row in a_inv], "n_eff": float(n_eff)}
            for arm_id, (theta, a_inv, n_eff) in params.items()
        },
        "training": training,
        "created_at": utc_now(),
    }


def validate_policy(body: dict, config) -> list:
    errors = validate(load_schema("policy"), body)
    if errors:
        return errors
    if body["arm_registry_sha256"] != config.registry_sha256:
        errors.append("policy was trained against a different arm registry")
    if body["objective_sha256"] != config.objective_sha256:
        errors.append("policy was trained against a different objective")
    if body["feature_version"] != FEATURE_VERSION or body["dimension"] != DIMENSION:
        errors.append("policy feature space does not match this build")
    if set(body["arms"]) != set(config.arm_ids):
        errors.append("policy arms must exactly match the configured arm registry")
    if body["epsilon"] > config.exploration["epsilon_max"]:
        errors.append("policy epsilon exceeds exploration.epsilon_max")
    if body["alpha"] > config.exploration["alpha_max"]:
        errors.append("policy alpha exceeds exploration.alpha_max")
    for arm_id, value in body["arms"].items():
        theta, a_inv = value["theta"], value["a_inv"]
        if len(theta) != DIMENSION or len(a_inv) != DIMENSION or any(len(row) != DIMENSION for row in a_inv):
            errors.append(f"arm {arm_id} parameters have the wrong dimension")
            continue
        numbers = theta + [v for row in a_inv for v in row]
        if not all(math.isfinite(v) for v in numbers):
            errors.append(f"arm {arm_id} parameters are not finite")
            continue
        if any(a_inv[i][i] <= 0.0 for i in range(DIMENSION)):
            errors.append(f"arm {arm_id} covariance diagonal must be positive")
        scale = max(abs(v) for v in numbers) or 1.0
        if any(abs(a_inv[i][j] - a_inv[j][i]) > 1e-9 * scale for i in range(DIMENSION) for j in range(i)):
            errors.append(f"arm {arm_id} covariance must be symmetric")
    return errors


class PolicyRegistry:
    def __init__(self, store, config, refresh_interval_s: float = 2.0):
        self.store = store
        self.config = config
        self.refresh_interval_s = refresh_interval_s
        self._lock = threading.RLock()
        self._compiled = {}
        self._active = None
        self._checked = 0.0
        if store.active_policy_version() is None:
            body = build_body(config, 1, None, prior_params(config), {"kind": "cold_start_prior"})
            self._store(body, "cold_start_prior", {})
        self.refresh(force=True)

    def _store(self, body, reason, detail, event="promoted"):
        errors = validate_policy(body, self.config)
        if errors:
            raise PolicyRejected("; ".join(errors[:10]))
        text = canonicalize(body)
        self.store.activate_policy(body["version"], body["parent_version"], text, canonical_sha256(body), reason, event, detail)

    def refresh(self, force: bool = False) -> None:
        with self._lock:
            now = time.monotonic()
            if not force and now - self._checked < self.refresh_interval_s:
                return
            self._checked = now
            version = self.store.active_policy_version()
            if self._active is None or self._active.version != version:
                self._active = self.compiled(version)

    def active(self) -> CompiledPolicy:
        self.refresh()
        return self._active

    def body(self, version: int) -> dict:
        row = self.store.policy(version)
        if row is None:
            raise KeyError(version)
        return parse_strict(row["body_json"])

    def compiled(self, version: int) -> CompiledPolicy:
        with self._lock:
            if version not in self._compiled:
                body = self.body(version)
                errors = validate_policy(body, self.config)
                if errors:
                    raise PolicyRejected("; ".join(errors[:10]))
                self._compiled[version] = CompiledPolicy.from_body(body, self.config)
            return self._compiled[version]

    def next_version(self) -> int:
        return self.store.max_policy_version() + 1

    def promote(self, params, training, reason, detail, epsilon=None) -> int:
        with self._lock:
            active = self.active()
            body = build_body(self.config, self.next_version(), active.version, params, training, epsilon=epsilon)
            self._store(body, reason, detail)
            self.refresh(force=True)
            return body["version"]

    def submit(self, body, reason) -> int:
        with self._lock:
            body = dict(body)
            body["version"] = self.next_version()
            body["parent_version"] = self.active().version
            self._store(body, reason, {"source": "external"}, event="external_activation")
            self.refresh(force=True)
            return body["version"]

    def rollback(self, reason, detail) -> int:
        with self._lock:
            active = self.active()
            parent = self.body(active.version)["parent_version"]
            if parent is None:
                raise PolicyRejected("the active policy has no parent to restore")
            self.compiled(parent)
            self.store.rollback_policy(active.version, parent, reason, detail)
            self.refresh(force=True)
            return parent
