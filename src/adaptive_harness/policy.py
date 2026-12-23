import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .canonical import canonical_sha256, canonicalize, parse_strict
from .config import load_schema
from .features import DIMENSION, FEATURE_VERSION
from .linalg import dot_sparse
from .schema import validate

POLICY_SCHEMA = "ah-policy/2.0.0"
ALGORITHM = "constrained_hierarchical_ridge_inverse_gap"
SNAPSHOT_CACHE = 16


class PolicyRejected(ValueError):
    pass


class PolicyConflict(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PolicySnapshot:
    def __init__(self, version, parent_version, arms: dict, quality_weight: float, gamma: float, cap: float):
        self.version = version
        self.parent_version = parent_version
        self.reward = {arm_id: value["reward"] for arm_id, value in arms.items()}
        self.quality = {arm_id: value["quality"] for arm_id, value in arms.items()}
        scale = 1.0 + quality_weight
        self.theta = {
            arm_id: [(r + quality_weight * q) / scale for r, q in zip(self.reward[arm_id], self.quality[arm_id])] for arm_id in arms
        }
        self.gamma = gamma
        self.cap = cap

    def estimates(self, sx, eligible) -> list:
        return [min(1.0, max(0.0, dot_sparse(self.theta[arm_id], sx))) for arm_id in eligible]

    def distribution(self, sx, eligible) -> list:
        count = len(eligible)
        if count == 1:
            return [1.0]
        estimates = self.estimates(sx, eligible)
        best = max(estimates)
        greedy = estimates.index(best)
        weights = [1.0 / (count + self.gamma * (best - value)) for value in estimates]
        weights[greedy] = 0.0
        mass = sum(weights)
        if mass > self.cap:
            scale = self.cap / mass
            weights = [weight * scale for weight in weights]
        weights[greedy] = 1.0 - sum(weights)
        return weights


@dataclass(frozen=True)
class Decision:
    arm_id: str
    propensity: float
    explored: bool


@dataclass(frozen=True)
class PolicyView:
    active: PolicySnapshot
    secondary: PolicySnapshot | None
    share: float
    role: str
    window_start: int = 0

    @property
    def pair(self) -> tuple:
        return self.active.version, self.secondary.version if self.secondary else None

    def decide(self, sx, eligible, rng) -> Decision:
        primary = self.active.distribution(sx, eligible)
        mixture = primary
        if self.secondary is not None:
            other = self.secondary.distribution(sx, eligible)
            mixture = [(1.0 - self.share) * p + self.share * q for p, q in zip(primary, other)]
        draw, chosen = rng.random(), 0
        for index, probability in enumerate(mixture):
            if probability <= 0.0:
                continue
            chosen = index
            draw -= probability
            if draw < 0.0:
                break
        return Decision(eligible[chosen], min(1.0, mixture[chosen]), primary[chosen] < max(primary))


def constant_arm(reward: float, quality: float) -> dict:
    return {"reward": [reward] + [0.0] * (DIMENSION - 1), "quality": [quality] + [0.0] * (DIMENSION - 1), "n_eff": 0.0}


def prior_arms(config) -> dict:
    learning = config.learning
    bonus = {arm_id: learning["default_arm_bonus"] if arm_id == config.default_arm else 0.0 for arm_id in config.arms}
    return {arm_id: constant_arm(learning["prior_reward"] + extra, learning["prior_quality"] + extra) for arm_id, extra in bonus.items()}


def build_body(config, version, parent_version, arms, quality_weight, gamma, training, created_at) -> dict:
    return {
        "policy_schema": POLICY_SCHEMA,
        "version": version,
        "parent_version": parent_version,
        "algorithm": ALGORITHM,
        "feature_version": FEATURE_VERSION,
        "dimension": DIMENSION,
        "quality_weight": float(quality_weight),
        "exploration": {"gamma": float(gamma), "cap": float(config.exploration["cap"])},
        "arm_registry_sha256": config.registry_sha256,
        "objective_sha256": config.objective_sha256,
        "arms": arms,
        "training": training,
        "created_at": created_at,
    }


def policy_errors(body, config) -> list:
    errors = [str(item) for item in validate(load_schema("policy"), body)]
    if errors:
        return errors
    if body["arm_registry_sha256"] != config.registry_sha256:
        errors.append("policy was built for a different arm registry")
    if body["objective_sha256"] != config.objective_sha256:
        errors.append("policy was built for a different objective")
    if body["feature_version"] != FEATURE_VERSION or body["dimension"] != DIMENSION:
        errors.append("policy feature space does not match this build")
    if set(body["arms"]) != set(config.arms):
        errors.append("policy arms do not match the configured registry")
    if body["exploration"]["cap"] > config.exploration["cap_max"]:
        errors.append("policy exploration cap exceeds exploration.cap_max")
    for arm_id, value in body["arms"].items():
        if len(value["reward"]) != DIMENSION or len(value["quality"]) != DIMENSION:
            errors.append(f"arm {arm_id} has the wrong parameter count")
    numbers = [number for value in body["arms"].values() for number in (*value["reward"], *value["quality"], value["n_eff"])]
    if not all(math.isfinite(number) for number in numbers + [body["exploration"]["gamma"], body["quality_weight"]]):
        errors.append("policy parameters must be finite")
    return errors


class PolicyRegistry:
    def __init__(self, store, config, now=utc_now, refresh_interval_s: float = 2.0):
        self.store = store
        self.config = config
        self.now = now
        self.refresh_interval_s = refresh_interval_s
        self.lock = threading.RLock()
        self._snapshots = {}
        self._epoch = None
        self._checked = 0.0
        self._bootstrap()
        self.refresh(force=True)

    def _bootstrap(self) -> None:
        active = self.store.policy_with_status("active")
        if active is None:
            self._insert_prior("cold_start", [])
            return
        try:
            self._load(active)
        except PolicyRejected as error:
            stale = [(active["version"], {"status": "incompatible"})]
            canary = self.store.policy_with_status("canary")
            if canary is not None:
                stale.append((canary["version"], {"status": "incompatible"}))
            self._insert_prior(f"reset: {error}"[:200], stale)

    def _insert_prior(self, reason, updates) -> None:
        body = build_body(self.config, self.store.next_policy_version(), None, prior_arms(self.config), 0.0, 0.0, {"kind": "prior"}, self.now())
        self._commit(body, "active", True, reason, "activated_prior", {}, updates)

    def _commit(self, body, status, confirmed, reason, event, detail, updates=()) -> None:
        errors = policy_errors(body, self.config)
        if errors:
            raise PolicyRejected("; ".join(errors[:10]))
        self.store.policy_transition(
            updates=updates,
            insert={
                "version": body["version"], "parent_version": body["parent_version"], "comparator_version": body["parent_version"], "status": status,
                "confirmed": int(confirmed), "body_json": canonicalize(body), "sha256": canonical_sha256(body),
                "reason": reason, "created_at": body["created_at"],
            },
            event=(body["version"], event, detail, self.now()),
        )

    def _load(self, row) -> PolicySnapshot:
        version = row["version"]
        if version not in self._snapshots:
            body = parse_strict(row["body_json"])
            errors = ["policy digest mismatch"] if canonical_sha256(body) != row["sha256"] else policy_errors(body, self.config)
            if errors:
                raise PolicyRejected("; ".join(errors[:10]))
            if len(self._snapshots) >= SNAPSHOT_CACHE:
                self._snapshots.pop(min(self._snapshots))
            self._snapshots[version] = PolicySnapshot(
                version, body["parent_version"], body["arms"], body["quality_weight"], body["exploration"]["gamma"],
                min(body["exploration"]["cap"], self.config.exploration["cap_max"]),
            )
        return self._snapshots[version]

    def _comparator(self, version):
        row = self.store.policy(version) if version is not None else None
        if row is None or row["status"] != "retired":
            return None
        try:
            return self._load(row)
        except PolicyRejected:
            return None

    def _derive(self) -> PolicyView:
        rollout = self.config.rollout
        active_row = self.store.policy_with_status("active")
        active = self._load(active_row)
        canary_row = self.store.policy_with_status("canary")
        if canary_row is not None:
            return PolicyView(active, self._load(canary_row), rollout["canary_share"], "canary")
        comparator, start = self._comparator(active_row["comparator_version"]), active_row["window_start"]
        if comparator is None:
            return PolicyView(active, None, 0.0, "none", start)
        if not active_row["confirmed"]:
            return PolicyView(active, comparator, rollout["probation_share"], "probation", start)
        if rollout["holdback_share"] <= 0.0:
            return PolicyView(active, None, 0.0, "none", start)
        return PolicyView(active, comparator, rollout["holdback_share"], "holdback", start)

    def refresh(self, force: bool = False) -> None:
        with self.lock:
            now = time.monotonic()
            if not force and now - self._checked < self.refresh_interval_s:
                return
            self._checked = now
            epoch = self.store.policy_epoch()
            if epoch != self._epoch:
                self._view = self._derive()
                self._epoch = epoch

    def view(self) -> PolicyView:
        if time.monotonic() - self._checked >= self.refresh_interval_s:
            self.refresh()
        return self._view

    def body(self, version: int) -> dict:
        row = self.store.policy(version)
        if row is None:
            raise KeyError(version)
        return parse_strict(row["body_json"])

    def looks_done(self, version: int) -> int:
        return self.store.policy(version)["looks_done"]

    def quality_allowance(self, version: int) -> float:
        margin = self.config.rollout["quality_margin"]
        return min(margin, margin + self.store.policy(version)["quality_offset"])

    def record_look(self, version: int, looks_done: int) -> None:
        self.store.update_policy(version, {"looks_done": looks_done})

    def start_canary(self, arms, quality_weight, gamma, training, reason="learner") -> int:
        with self.lock:
            self.refresh(force=True)
            body = build_body(self.config, self.store.next_policy_version(), self._view.active.version, arms, quality_weight, gamma, training, self.now())
            return self._start(body, reason)

    def submit_candidate(self, body, reason: str) -> int:
        with self.lock:
            self.refresh(force=True)
            candidate = {**body, "version": self.store.next_policy_version(), "parent_version": self._view.active.version,
                         "created_at": self.now()}
            return self._start(candidate, reason)

    def _start(self, body, reason) -> int:
        if self._view.role in ("canary", "probation"):
            raise PolicyConflict(f"a policy is already in {self._view.role}")
        self._commit(body, "canary", False, reason, "canary_started", {"incumbent": self._view.active.version})
        self.refresh(force=True)
        return body["version"]

    def promote_canary(self, quality_change: float, detail) -> int:
        with self.lock:
            view = self._require_role("canary")
            version = view.secondary.version
            offset = self.store.policy(view.active.version)["quality_offset"] + quality_change
            self.store.policy_transition(
                updates=[(view.active.version, {"status": "retired"}), (version, {"status": "active", "quality_offset": offset})],
                event=(version, "promoted", detail, self.now()),
            )
            self.refresh(force=True)
            return version

    def reject_canary(self, reason, detail) -> int:
        with self.lock:
            version = self._require_role("canary").secondary.version
            self.store.policy_transition(updates=[(version, {"status": "rejected"})], event=(version, "rejected", {"reason": reason, **detail}, self.now()))
            self.refresh(force=True)
            return version

    def confirm_active(self, quality_change: float, detail) -> int:
        with self.lock:
            view = self._require_role("probation")
            version, fields = view.active.version, {"confirmed": 1}
            if self.store.policy(version)["quality_offset"] == 0.0:
                fields["quality_offset"] = self.store.policy(view.secondary.version)["quality_offset"] + quality_change
            self.store.policy_transition(updates=[(version, fields)], event=(version, "confirmed", detail, self.now()))
            self.refresh(force=True)
            return version

    def activate_override(self, body, reason: str) -> int:
        with self.lock:
            self.refresh(force=True)
            updates = [(self._view.active.version, {"status": "retired"})]
            if self._view.role == "canary":
                updates.append((self._view.secondary.version, {"status": "rejected"}))
            override = {**body, "version": self.store.next_policy_version(), "parent_version": self._view.active.version,
                        "created_at": self.now()}
            self._commit(override, "active", False, reason, "operator_override", {}, updates)
            self.refresh(force=True)
            return override["version"]

    def _restorable(self, version: int) -> list:
        ancestors, row = [], self.store.policy(version)
        while row["parent_version"] is not None:
            row = self.store.policy(row["parent_version"])
            if row["confirmed"] and self._comparator(row["version"]) is not None:
                ancestors.append(row)
        return ancestors

    def reexamine(self, position: int, detail) -> int | None:
        with self.lock:
            self.refresh(force=True)
            version = self._view.active.version
            ancestors = self._restorable(version)
            fields = {"window_start": position}
            if ancestors:
                fields.update(confirmed=0, comparator_version=ancestors[-1]["version"])
            self.store.policy_transition(updates=[(version, fields)], event=(version, "drift_detected", detail, self.now()))
            self.refresh(force=True)
            return ancestors[-1]["version"] if ancestors else None

    def rollback(self, reason: str, detail) -> int:
        with self.lock:
            self.refresh(force=True)
            active = self._view.active
            ancestors = self._restorable(active.version)
            if not ancestors:
                raise PolicyConflict("no confirmed ancestor is available")
            comparator = self._view.secondary.version if self._view.role == "probation" else None
            row = next((item for item in ancestors if item["version"] == comparator), ancestors[0])
            updates = [(active.version, {"status": "rolled_back"}), (row["version"], {"status": "active"})]
            if self._view.role == "canary":
                updates.append((self._view.secondary.version, {"status": "rejected"}))
            self.store.policy_transition(updates=updates, event=(active.version, "rolled_back", {"reason": reason, "restored": row["version"], **detail}, self.now()))
            self.refresh(force=True)
            return row["version"]

    def _require_role(self, role: str) -> PolicyView:
        self.refresh(force=True)
        if self._view.role != role:
            raise PolicyConflict(f"operation requires a policy in {role}")
        return self._view
