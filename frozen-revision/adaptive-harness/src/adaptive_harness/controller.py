import collections
import math
import threading
import time
from dataclasses import dataclass, field

from .features import FEATURE_NAMES, FEATURE_VERSION
from .gate import clamp, estimate, look_quantile, paired, regression_margin
from .linalg import dot_sparse, sparse
from .model import fit_outcomes
from .monitors import FeedbackMonitor, SequentialDetector, WorkloadMonitor
from .policy import PolicySnapshot, PolicyView
from .reward import Objective, assess

QUALITY_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
FULL_PLANS = frozenset({"offline", "learn", "examine"})
AUDITED_PLANS = frozenset({"learn", "qualify"})
MINIMUM_PAIRS = 30
MINIMUM_BASELINE = 400
MINIMUM_DROP = 0.05
DEPENDENCE_LIMIT = 0.05
UNPROMPTED_FACTOR = 1.5
LEARNING_TARGET_LIMIT = 2000
NUMERIC_FEATURES = tuple(FEATURE_NAMES.index(name) for name in ("log_context_tokens", "difficulty_hint"))
CATEGORY_SLICE = slice(1, 1 + sum(name.startswith("category_") for name in FEATURE_NAMES))


@dataclass
class Observation:
    seq: int
    ordinal: int
    experience_id: str
    arm: str
    model: str
    sx: list
    delivered: bool
    latency: float
    cost: float
    error: float
    log_latency: float
    log_cost: float
    first_pass: float = 0.0
    reward: float = 0.0
    quality: float = 0.0
    fit_weight: float = 0.0
    gate_reward: float = 0.0
    gate_quality: float = 0.0
    gate_weight: float = 0.0


@dataclass
class Group:
    seq: int
    plan: str
    workload_class: str
    sx: list
    eligible: tuple
    active_version: int
    candidate_version: int | None
    purpose: str = ""
    delivered_arm: str = ""
    counted: bool = False
    items: dict = field(default_factory=dict)

    def judged(self, arm):
        item = self.items.get(arm)
        return item if item is not None and item.gate_weight > 0.0 else None

    @property
    def complete(self) -> bool:
        return all(self.judged(arm) for arm in self.eligible)


@dataclass(frozen=True)
class ControlPlan:
    view: PolicyView
    exploration_rate: float
    canary_share: float
    arm_loss: dict
    shadow_mode: str
    shadow_rate: float


class Controller:
    def __init__(self, config, store, registry, classes, metrics, logger, clock=time.time):
        self.config, self.store, self.registry, self.classes = config, store, registry, classes
        self.metrics, self.logger, self.clock = metrics, logger, clock
        self.objective = Objective.from_config(config)
        self.lock = threading.RLock()
        self.inbox = collections.deque()
        self.promotion_z = look_quantile(config.gates["alpha"], len(config.stages["shadow"]["looks"]))
        self.adjustable = tuple(name for name, margin in classes.margins.items() if margin > 0.0)
        self.rebuild()

    def _initial_state(self) -> dict:
        return {
            "change_point": 0, "examination": None, "exploration_from": 0, "last_fit": None, "stage_from": 0, "shortfalls": 0, "baseline": None,
            "monitor_start": 0, "loss_at": None, "arm_loss": {}, "registry": self.config.registry_sha256, "objective": self.config.objective_sha256,
        }

    def rebuild(self) -> int:
        with self.lock:
            self.inbox.clear()
            initial, saved = self._initial_state(), self.store.controller_state()
            compatible = saved is not None and (saved["registry"], saved["objective"]) == (initial["registry"], initial["objective"])
            self.state = saved if compatible else initial
            self.groups, self.index = collections.OrderedDict(), {}
            self.position = self.live = self.judged_live = 0
            self.stale = False
            self.feedback_monitor = FeedbackMonitor(self.config.monitoring["expected_feedback_s"], self.config.monitoring["overdue_fraction"])
            self._new_monitors()
            records = self.store.experiences_since(self.state["change_point"], 4 * self.config.learning["replay_groups"])
            feedback = self.store.feedback_since(records[0]["seq"]) if records else {}
            for record in records:
                self._ingest(record, feedback.get(record["experience_id"], ()))
            if self.state["loss_at"] is None:
                self._estimate_losses()
            self._publish()
            return len(records)

    def _new_monitors(self) -> None:
        cfg, models = self.config.monitoring, self.config.models

        names = ["success", "reward", *(f"{kind}:{model}" for model in models for kind in ("model", "latency", "cost"))]
        self.monitors = {name: SequentialDetector(cfg["reference_tasks"], cfg["slack"], cfg["threshold"]) for name in names}
        self.monitors["delivered_quality"] = SequentialDetector(0, 0.0, cfg["threshold"])
        self.workload = WorkloadMonitor(cfg["workload_reference"], cfg["workload_window"], cfg["workload_z"])

    def observe(self, record) -> bool:
        self.inbox.append((record, None))
        return len(self.inbox) >= self.config.learning["interval_experiences"]

    def revise(self, record, previous, current) -> None:
        self.inbox.append((record, current))

    def _observation(self, record) -> Observation:
        metrics, arm = record["metrics"], self.config.arms[record["arm_id"]]
        return Observation(
            seq=record["seq"], ordinal=record["ordinal"], experience_id=record["experience_id"], arm=record["arm_id"], model=arm.model,
            sx=sparse(record["features"]), delivered=record["stage"] in ("production", "canary"), latency=metrics["latency_ms"], cost=metrics["cost_usd"],
            error=float(record["error_class"] not in (None, "verification_failed")), log_latency=math.log(1.0 + metrics["latency_ms"]),
            log_cost=math.log(1e-9 + metrics["cost_usd"]),
        )

    def _known(self, record) -> bool:
        arm = self.config.arms.get(record["arm_id"])
        return arm is not None and arm.sha256 == record["arm_sha256"] and record["feature_version"] == FEATURE_VERSION and set(record["eligible"]) <= set(self.config.arms)

    def _ingest(self, record, feedback=()) -> None:
        self.position = max(self.position, record["seq"])
        if not self._known(record):
            return
        item = self._observation(record)
        group = self.groups.get(record["group_id"])
        if group is None:
            group = Group(record["seq"], record["plan"], record["workload_class"], item.sx, tuple(record["eligible"]), record["policy_version"], record["candidate_version"])
            self.groups[record["group_id"]] = group
            while len(self.groups) > self.config.learning["replay_groups"]:
                _, evicted = self.groups.popitem(last=False)
                for old in evicted.items.values():
                    self.index.pop(old.experience_id, None)
        group.items[item.arm] = item
        self.index[item.experience_id] = item
        if item.delivered:
            group.purpose, group.delivered_arm = record["purpose"], item.arm
            self.live = max(self.live, record["ordinal"])
            if record["seq"] > self.state["monitor_start"]:
                features = record["features"]
                category = str(features[CATEGORY_SLICE].index(1.0)) if 1.0 in features[CATEGORY_SLICE] else "none"
                self.workload.add(f"{record['workload_class']}:{category}", tuple(features[index] for index in NUMERIC_FEATURES))
            if record["quality_signal"] != "semantic" and not feedback:
                self.feedback_monitor.expect(item.experience_id, record["created_ts"])
        if record["stage"] != "offline":
            self._watch(item, f"latency:{item.model}", "log_latency")
            self._watch(item, f"cost:{item.model}", "log_cost")
        self._judge(item, record, feedback)

    def _judge(self, item, record, feedback) -> None:
        evidence, known = assess(record, feedback, self.objective, self.config.feedback), item.gate_weight > 0.0
        item.reward, item.quality, item.fit_weight = evidence.fit_reward, evidence.fit_quality, evidence.fit_weight
        item.gate_reward, item.gate_quality, item.gate_weight = evidence.gate_reward, evidence.gate_quality, evidence.gate_weight
        item.first_pass = float(record["first_passed"]) if record["quality_signal"] == "semantic" else evidence.gate_quality
        if known or item.gate_weight <= 0.0 or record["stage"] == "offline":
            return
        self.judged_live = max(self.judged_live, item.ordinal)
        self._watch(item, f"model:{item.model}", "first_pass")
        if item.delivered:
            self._watch(item, "success", "quality")
            self._watch(item, "reward", "reward")

    def _predict(self, item, target: str) -> float:
        value = dot_sparse(self.state["baseline"][item.arm][target], item.sx)
        return value if target.startswith("log_") else clamp(value)

    def _watch(self, item, name, target) -> None:
        if self.state["baseline"] is None or item.seq <= self.state["monitor_start"]:
            return
        observed, expected = getattr(item, target), self._predict(item, target)
        if target.startswith("log_"):
            observed, expected = 0.5 - max(-1.0, min(1.0, observed - expected)) / 2.0, 0.5
        self.monitors[name].add(observed, expected)

    def _audit_delivery(self, active) -> None:
        for group in self.groups.values():
            if group.plan not in AUDITED_PLANS or group.counted or group.active_version != active.version or group.purpose != "policy" or active.kind == "fixed":
                continue
            delivered, reference = group.judged(group.delivered_arm), group.judged(active.reference_arm)
            if delivered is not None and reference is not None:
                group.counted = True
                margin = self.classes.margins[group.workload_class]
                self.monitors["delivered_quality"].add((1.0 + delivered.gate_quality - reference.gate_quality) / 2.0, (1.0 - margin) / 2.0)

    def _drain(self) -> int:
        count = 0
        while self.inbox:
            record, feedback = self.inbox.popleft()
            count += 1
            if feedback is None:
                self._ingest(record)
                continue
            self.feedback_monitor.receive(record["experience_id"], self.clock())
            item = self.index.get(record["experience_id"])
            if item is not None:
                self._judge(item, record, feedback)
        return count

    def step(self) -> dict:
        with self.lock:
            self.registry.refresh(force=True)
            drained = self._drain()
            self.stale = self.feedback_monitor.evaluate(self.clock())
            self._ensure_baseline()
            outcome = self._advance()
            if self.state["loss_at"] is None or self.live - self.state["loss_at"] >= self.config.learning["refit_interval"]:
                self._estimate_losses()
            self._publish()
            self.store.save_controller_state(self.state)
        self.metrics.inc("ah_controller_steps_total", action=outcome["action"])
        self.metrics.set("ah_policy_version", self.plan.view.active.version)
        self.metrics.set("ah_exploration_rate", self.plan.exploration_rate)
        self.metrics.set("ah_feedback_overdue_fraction", self.feedback_monitor.fraction)
        for name, monitor in self.monitors.items():
            self.metrics.set("ah_monitor_statistic", monitor.statistic, monitor=name)
        self.metrics.set("ah_monitor_statistic", self.workload.statistic, monitor="workload")
        if outcome["action"] != "steady":
            self.logger.log("controller", action=outcome["action"], version=outcome.get("version"), reason=outcome.get("reason"))
        return {**outcome, "drained": drained, "live": self.live}

    def _advance(self) -> dict:
        if self.state["examination"] is not None:
            return self._examine()
        view = self.registry.view()
        self.workload.evaluate()
        self._audit_delivery(view.active)
        alarms = [name for name, monitor in self.monitors.items() if monitor.alarmed]
        if self.workload.alarmed:
            alarms.append("workload")
        if alarms:
            return self._suspect(alarms)
        if view.active.kind == "contextual" and self.live - self.judged_live >= self.config.monitoring["blind_limit_tasks"]:
            return self._fall_back(view.active.reference_arm, "evidence_unavailable", {"unjudged_tasks": self.live - self.judged_live}, quarantine=False)
        if view.stage == "shadow":
            return self._judge_shadow(view)
        if view.stage == "canary":
            return self._judge_canary(view)
        return {"action": "steady"} if self.stale else self._propose(view)

    def request_examination(self, reason: str) -> dict:
        with self.lock:
            self._drain()
            if self.state["examination"] is None:
                self._suspect(["operator"], {"operator_reason": reason})
                self._publish()
                self.store.save_controller_state(self.state)
            return {"action": "examining", "version": self.plan.view.active.version}

    def operator_fallback(self, reason: str) -> dict:
        with self.lock:
            self._drain()
            reference = self.registry.view().active.reference_arm
            outcome = self._fall_back(reference, "operator_request", {"operator_reason": reason}, quarantine=False)
            self._estimate_losses()
            self._publish()
            self.store.save_controller_state(self.state)
            return outcome

    def describe(self) -> dict:
        with self.lock:
            view, plan = self.registry.view(), self.plan
            candidate = view.candidate
            return {
                "active": {"version": view.active.version, "kind": view.active.kind, "reference_arm": view.active.reference_arm, "certified_loss": view.active.certificate},
                "candidate": None if candidate is None else {"version": candidate.version, "stage": view.stage, "certified_loss": candidate.certificate},
                "live_exploration_rate": plan.exploration_rate, "canary_share": plan.canary_share, "shadow": {"mode": plan.shadow_mode, "rate": plan.shadow_rate},
                "permitted_degradation": self.classes.margins, "examination": self.state["examination"], "feedback": {
                    "stale": self.stale, "overdue_fraction": self.feedback_monitor.fraction, "median_lag_s": self.feedback_monitor.median_lag, "pending": len(self.feedback_monitor.pending)},
                "monitors": {**{name: round(monitor.statistic, 4) for name, monitor in self.monitors.items()}, "workload": round(self.workload.statistic, 4)},
                "thresholds": {"sequential": self.config.monitoring["threshold"], "workload": self.config.monitoring["workload_z"]}, "live_tasks": self.live,
            }

    def _pairs(self, groups, left, right) -> dict:
        pairs = {}
        for group in groups:
            first, second = group.judged(left(group)), group.judged(right(group))
            if first is not None and second is not None:
                pairs.setdefault(group.workload_class, []).append((first, second))
        return pairs

    def _suspect(self, alarms, context=None) -> dict:
        statistics = {name: self.monitors[name].statistic for name in alarms if name in self.monitors}
        detail = {"alarms": ",".join(alarms), "live": self.live, **{f"statistic:{name}": round(value, 3) for name, value in statistics.items()}, **(context or {})}
        self.registry.reject("suspected_degradation", {"alarms": detail["alarms"]})
        self.registry.note("degradation_suspected", detail)
        self.state["examination"] = {"alarms": list(alarms), "seq": self.position, "live": self.live}
        for name in alarms:
            self.metrics.inc("ah_monitor_alarms_total", monitor=name)
        return {"action": "degradation_suspected", "version": self.registry.view().active.version, "reason": detail["alarms"]}

    def _examine(self) -> dict:
        cfg, examination, view = self.config.monitoring, self.state["examination"], self.registry.view()
        groups = [group for group in self.groups.values() if group.plan == "examine" and group.seq > examination["seq"] and group.complete]
        elapsed = self.live - examination["live"]
        if len(groups) < cfg["examination_tasks"] and elapsed < cfg["examination_limit"]:
            return {"action": "examining", "version": view.active.version, "complete": len(groups)}
        if len(groups) < MINIMUM_PAIRS:
            return self._fall_back(view.active.reference_arm, "unvalidated_examination", {"complete": len(groups), "elapsed": elapsed}, quarantine=view.active.kind == "contextual")
        shifted_only = examination["alarms"] == ["workload"]
        degraded = {} if shifted_only else self._degraded_models(groups, examination["alarms"])
        arms = [arm for arm in self.config.arms if all(arm in group.eligible for group in groups)]
        quality = {arm: math.fsum(group.items[arm].gate_quality for group in groups) / len(groups) for arm in arms}
        reward = {arm: math.fsum(group.items[arm].gate_reward for group in groups) / len(groups) for arm in arms}
        reference = view.active.reference_arm
        leader = max(arms, key=lambda arm: (quality[arm], reward[arm]))
        if reference in arms and self.config.arms[reference].model not in degraded:
            advantage = paired([(group.items[leader], group.items[reference]) for group in groups], "gate_quality")
            leader = leader if advantage.lower(cfg["confirm_z"]) > 0.0 else reference
        choices = []
        for group in groups:
            arm = view.active.choose(group.sx, group.eligible) if group.workload_class in self.adjustable else reference
            choices.append(arm if arm in group.items else leader)
        dependence = sum(self.config.arms[arm].model in degraded for arm in choices) / len(groups)
        adjustable = [(group.items[arm], group.items[leader]) for group, arm in zip(groups, choices) if group.workload_class in self.adjustable]
        gap = paired(adjustable, "gate_quality")
        permitted = max(self.classes.margins.values())
        exceeded = gap.mean < -permitted if shifted_only else gap.upper(self.config.quality["bound_z"]) < -permitted
        unsafe = view.active.kind == "contextual" and gap.count >= MINIMUM_PAIRS and exceeded
        detail = {
            "alarms": ",".join(examination["alarms"]), "groups": len(groups), "elapsed": elapsed, "degraded": ",".join(sorted(degraded)), "dependence": round(dependence, 4),
            "quality_gap": round(gap.mean, 4), "fallback_quality": round(quality[leader], 4), "previous_reference_quality": round(quality.get(reference, 0.0), 4),
        }
        self.state["examination"] = None
        if degraded:
            self._forget(examination["seq"])
        if dependence > DEPENDENCE_LIMIT or unsafe or leader != reference:
            affected = [
                row["version"] for row in self.store.policies_with_status("retired")
                if row["kind"] == "contextual" or self.config.arms[self.registry.body(row["version"])["fixed_arm"]].model in degraded
            ]
            self.registry.quarantine(affected, "degradation_confirmed")
            return self._fall_back(leader, "degradation_confirmed", detail, quarantine=dependence > DEPENDENCE_LIMIT or unsafe)
        self._resume(restart=bool(degraded) or "workload" in examination["alarms"])
        action = "degradation_isolated" if degraded else "degradation_cleared"
        self.registry.note(action, detail)
        return {"action": action, "version": view.active.version, **detail}

    def _degraded_models(self, groups, alarms) -> dict:
        degraded, cfg = {}, self.config.monitoring
        if self.state["baseline"] is None:
            return degraded
        checks = (("model", "first_pass", -1.0, MINIMUM_DROP), ("latency", "log_latency", 1.0, math.log(cfg["latency_ratio"])), ("cost", "log_cost", 1.0, math.log(cfg["cost_ratio"])))
        for model in self.config.models:
            arms = [arm_id for arm_id, arm in self.config.arms.items() if arm.model == model]
            implicated = any(name.endswith(f":{model}") for name in alarms)
            required = cfg["confirm_z"] * (1.0 if implicated else UNPROMPTED_FACTOR)
            for kind, target, direction, minimum in checks:
                monitor, values = self.monitors[f"{kind}:{model}"], []
                for group in groups:
                    items = [item for item in group.items.values() if item.model == model]
                    if items:
                        values.append(math.fsum(getattr(item, target) - self._predict(item, target) for item in items) / len(items))
                center = monitor.center if monitor.ready else 0.0
                offset = center if direction < 0.0 else -2.0 * center
                shift = estimate([direction * (value - offset) for value in values])
                known = cfg["reference_tasks"] / len(arms) if monitor.ready else max(self.state["baseline"][arm]["n_eff"] for arm in arms)
                uncertainty = shift.se * math.sqrt(1.0 + shift.count / max(1.0, known))
                if shift.count >= MINIMUM_PAIRS and shift.mean > max(minimum, required * uncertainty):
                    degraded.setdefault(model, []).append(kind)
        return degraded

    def _forget(self, seq: int) -> None:
        self.state.update(change_point=seq, shortfalls=0)
        for key in [key for key, group in self.groups.items() if group.seq <= seq]:
            for item in self.groups.pop(key).items.values():
                self.index.pop(item.experience_id, None)

    def _fall_back(self, arm, reason, detail, quarantine) -> dict:
        version = self.registry.fallback(arm, reason, detail, quarantine)
        self.state["examination"] = None
        self._resume(restart=True)
        self.metrics.inc("ah_policy_fallbacks_total", reason=reason)
        return {"action": "fallback", "version": version, "arm": arm, "reason": reason, **detail}

    def _resume(self, restart: bool) -> None:
        self.state.update(exploration_from=self.live + self.config.exploration["cooldown_tasks"], last_fit=None, loss_at=None)
        if restart:
            self.state["baseline"] = None
            self._ensure_baseline()
            return
        for monitor in self.monitors.values():
            monitor.clear()
        self.workload.clear()

    def _judged_items(self) -> list:
        return [item for group in self.groups.values() for item in group.items.values() if item.fit_weight > 0.0]

    def _ensure_baseline(self) -> None:
        if self.state["baseline"] is not None:
            return
        items = self._judged_items()
        if len(items) >= MINIMUM_BASELINE:
            self._start_monitors(fit_outcomes(items, self.config, self.position))

    def _start_monitors(self, fitted) -> None:
        self.state.update(baseline=fitted, monitor_start=self.position)
        self._new_monitors()

    def _judge_shadow(self, view) -> dict:
        gates, looks, candidate = self.config.gates, self.config.stages["shadow"]["looks"], view.candidate
        groups = [group for group in self.groups.values() if group.plan == "qualify" and group.candidate_version == candidate.version and group.workload_class in self.adjustable]
        reference = view.active.reference_arm
        against_reference = self._pairs(groups, lambda group: candidate.choose(group.sx, group.eligible), lambda group: reference)
        against_active = [pair for items in self._pairs(groups, lambda group: candidate.choose(group.sx, group.eligible), lambda group: view.active.choose(group.sx, group.eligible) or reference).values() for pair in items]
        count = len(against_active)
        if count < min(MINIMUM_PAIRS * 3, looks[0]):
            return {"action": "steady", "stage": "shadow", "version": candidate.version, "evidence": count}
        quality = {name: paired(items, "gate_quality") for name, items in against_reference.items()}
        reward = paired(against_active, "gate_reward")
        operational = {name: regression_margin(against_active, name, gates[f"{name}_tolerance"]) for name in ("latency", "cost")}
        errors = paired(against_active, "error")
        detail = {"evidence": count, "reward_difference": reward.mean, "reward_se": reward.se, "latency_excess_ms": operational["latency"].mean, "cost_excess_usd": operational["cost"].mean,
                  "error_difference": errors.mean, **{f"quality_difference:{name}": value.mean for name, value in quality.items()}, **{f"quality_se:{name}": value.se for name, value in quality.items()}}
        harm = self._harm(quality, reward, operational, errors)
        if harm:
            return self._reject(harm, detail)
        done = self.registry.looks_done(candidate.version)
        if count < looks[done]:
            return {"action": "steady", "stage": "shadow", "version": candidate.version, "evidence": count}
        done += 1
        self.registry.record_look(candidate.version, done)
        z, margins = self.promotion_z, self.classes.margins
        sound = all(value.mean <= 0.0 for value in operational.values()) and errors.mean <= gates["error_tolerance"]
        if sound and reward.lower(z) > gates["min_reward_gain"] and all(value.lower(z) > -margins[name] for name, value in quality.items()):
            certificate = {name: 0.0 if margins[name] <= 0.0 else 1.0 for name in margins}
            certificate.update({name: clamp(-value.lower(self.config.quality["bound_z"])) for name, value in quality.items()})
            self.registry.start_canary(certificate, {"look": done, "z": z, **detail})
            self.state["stage_from"] = self.live
            return {"action": "canary_started", "version": candidate.version, "look": done, **detail}
        if done == len(looks):
            return self._reject("inconclusive", detail)
        projection = z * math.sqrt(count / looks[-1])
        if done > 1 and (reward.lower(projection) <= gates["min_reward_gain"] or any(value.lower(projection) <= -margins[name] for name, value in quality.items())):
            return self._reject("futility", detail)
        return {"action": "steady", "stage": "shadow", "version": candidate.version, "evidence": count}

    def _harm(self, quality, reward, operational, errors):
        z = self.config.gates["harm_z"]
        if any(value.upper(z) < -self.classes.margins[name] for name, value in quality.items()):
            return "quality_harm"
        if reward is not None and reward.upper(z) < 0.0:
            return "reward_harm"
        for name, value in operational.items():
            if value.lower(z) > 0.0:
                return f"{name}_harm"
        return "error_harm" if errors.lower(z) > self.config.gates["error_tolerance"] else None

    def _judge_canary(self, view) -> dict:
        settings, candidate = self.config.stages["canary"], view.candidate
        groups = [group for group in self.groups.values() if group.purpose == "canary" and group.candidate_version == candidate.version]
        reference = view.active.reference_arm
        pairs = self._pairs(groups, lambda group: group.delivered_arm, lambda group: reference)
        flat = [pair for items in pairs.values() for pair in items]
        if len(flat) >= MINIMUM_PAIRS:
            quality = {name: paired(items, "gate_quality") for name, items in pairs.items() if len(items) >= MINIMUM_PAIRS}
            gates = self.config.gates
            operational = {name: regression_margin(flat, name, gates[f"{name}_tolerance"]) for name in ("latency", "cost")}
            errors = paired(flat, "error")
            detail = {"evidence": len(flat), "latency_excess_ms": operational["latency"].mean, "error_difference": errors.mean, **{f"quality_difference:{name}": value.mean for name, value in quality.items()}}
            harm = self._harm(quality, None, operational, errors)
            if harm:
                return self._reject(harm, detail)
            if len(flat) >= settings["evidence_tasks"]:
                version = self.registry.promote(detail)
                self.state.update(shortfalls=0, last_fit=self.live)
                self._start_monitors(fit_outcomes(self._judged_items(), self.config, self.position))
                self.metrics.inc("ah_policy_promotions_total")
                return {"action": "promoted", "version": version, **detail}
        if self.live - self.state["stage_from"] >= settings["max_tasks"]:
            return self._reject("expired", {"evidence": len(flat)})
        return {"action": "steady", "stage": "canary", "version": candidate.version, "evidence": len(flat)}

    def _reject(self, reason, detail) -> dict:
        version = self.registry.reject(reason, detail)
        self.state.update(shortfalls=self.state["shortfalls"] + 1, last_fit=self.live)
        self.metrics.inc("ah_policy_rejections_total", reason=reason)
        return {"action": "rejected", "version": version, "reason": reason, **detail}

    def _full_groups(self) -> list:
        return [group for group in self.groups.values() if group.plan in FULL_PLANS and group.workload_class in self.adjustable and group.complete]

    def _learning_target(self) -> int:
        minimum = self.config.learning["minimum_groups"]
        return min(LEARNING_TARGET_LIMIT, minimum + minimum * self.state["shortfalls"] // 2)

    def _propose(self, view) -> dict:
        learning, last = self.config.learning, self.state["last_fit"]
        if last is not None and self.live - last < learning["refit_interval"]:
            return {"action": "steady"}
        full = self._full_groups()
        if len(full) < self._learning_target():
            return {"action": "steady", "full_groups": len(full)}
        self.state["last_fit"] = self.live
        parity = {id(group): index % 2 for index, group in enumerate(self.groups.values())}
        halves = [
            fit_outcomes([item for group in self.groups.values() if parity[id(group)] == fold for item in group.items.values() if item.fit_weight > 0.0], self.config, self.position)
            for fold in range(2)
        ]
        reference, best = view.active.reference_arm, None
        for weight in QUALITY_WEIGHTS:
            snapshots = [self._draft(fitted, weight, reference) for fitted in halves]
            against_reference, against_active = [], []
            for group in full:
                if reference not in group.items:
                    continue
                chosen = group.items[snapshots[1 - parity[id(group)]].choose(group.sx, group.eligible)]
                against_reference.append((chosen, group.items[reference]))
                against_active.append((chosen, group.items[view.active.choose(group.sx, group.eligible) or reference]))
            quality, reward = paired(against_reference, "gate_quality"), paired(against_active, "gate_reward")
            allowed = -self.config.gates["screen_slack"] * min(self.classes.margins[name] for name in self.adjustable)
            rank = (quality.mean >= allowed, reward.mean if quality.mean >= allowed else quality.mean)
            if quality.upper(1.0) >= allowed and (best is None or rank > best[0]):
                best = (rank, weight, reward, quality)
        if best is None or best[2].lower(1.0) <= self.config.gates["min_reward_gain"]:
            self.state["shortfalls"] += 1
            return {"action": "steady", "full_groups": len(full)}
        _, weight, reward, quality = best
        fitted = fit_outcomes(self._judged_items(), self.config, self.position)
        training = {"kind": "learned", "seq": self.position, "full_groups": len(full), "screened_reward": reward.mean, "screened_quality": quality.mean, "incumbent": view.active.version}
        version = self.registry.propose(fitted, weight, training)
        self.state["stage_from"] = self.live
        self.metrics.inc("ah_policy_candidates_total")
        return {"action": "shadow_started", "version": version, "quality_weight": weight, "screened_reward": reward.mean, "screened_quality": quality.mean}

    @staticmethod
    def _draft(fitted, weight, reference) -> PolicySnapshot:
        return PolicySnapshot({"version": 0, "parent_version": None, "kind": "contextual", "reference_arm": reference, "fixed_arm": None, "quality_weight": weight, "arms": fitted})

    def _estimate_losses(self) -> None:
        reference, z = self.registry.view().active.reference_arm, self.config.quality["bound_z"]
        differences = {name: {arm: [] for arm in self.config.arms} for name in self.adjustable}
        for group in self.groups.values():
            anchor = group.judged(reference) if group.workload_class in differences else None
            if anchor is None:
                continue
            for arm, item in group.items.items():
                if arm != reference and item.gate_weight > 0.0:
                    differences[group.workload_class][arm].append(anchor.gate_quality - item.gate_quality)
        self.state["arm_loss"] = {
            name: {arm: 0.0 if arm == reference else clamp(estimate(values).upper(z)) if len(values) >= MINIMUM_PAIRS else 1.0 for arm, values in arms.items()}
            for name, arms in differences.items()
        }
        self.state["loss_at"] = self.live

    def _exploration_rate(self) -> float:
        cfg, elapsed = self.config.exploration, self.live - self.state["exploration_from"]
        if self.state["examination"] is not None or self.stale or elapsed < 0:
            return 0.0
        rate = min(cfg["max_rate"], cfg["start_rate"] + cfg["increase_per_1000_tasks"] * elapsed / 1000.0)
        for name, losses in self.state["arm_loss"].items():
            bounds = [loss for loss in losses.values() if loss > 0.0]
            if bounds:
                rate = min(rate, cfg["quality_share"] * self.classes.margins[name] * len(bounds) / sum(bounds))
        return rate

    def _publish(self) -> None:
        view, shadow = self.registry.view(), self.config.stages["shadow"]
        rate, share = self._exploration_rate(), 0.0
        if self.state["examination"] is not None:
            mode, sampling = "examine", 1.0
        elif view.stage == "shadow":
            mode, sampling = "qualify", shadow["qualification_rate"]
        elif view.stage == "canary":
            mode, sampling, rate, share = "canary", 1.0, 0.0, 0.0 if self.stale else self.config.stages["canary"]["share"]
        else:
            searching = view.active.kind == "fixed" and len(self._full_groups()) < self._learning_target()
            mode, sampling = "learn", shadow["learning_rate"] if searching else shadow["monitor_rate"]
        self.plan = ControlPlan(view, rate, share, self.state["arm_loss"], mode, sampling)


class ControllerWorker:
    def __init__(self, controller, idle_interval_s: float = 5.0):
        self.controller = controller
        self.idle_interval_s = idle_interval_s
        self.wake = threading.Event()
        self.stopping = False
        self.failures = 0
        self.steps = 0
        self.thread = threading.Thread(target=self._run, name="ah-controller", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def notify(self) -> None:
        self.wake.set()

    def _run(self) -> None:
        while not self.stopping:
            self.wake.wait(self.idle_interval_s)
            self.wake.clear()
            if self.stopping:
                return
            try:
                self.controller.step()
                self.steps += 1
            except Exception as error:
                self.failures += 1
                self.controller.metrics.inc("ah_controller_failures_total")
                self.controller.logger.log("controller_failed", reason=type(error).__name__)

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()
        self.thread.join(timeout=15)
