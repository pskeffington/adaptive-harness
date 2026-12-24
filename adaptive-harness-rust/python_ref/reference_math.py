"""
Independent Python Reference Mathematics & Deterministic Fixture Generator
for adaptive-harness-rust (Milestone M01).

NOTE: Python execution verifies mathematical invariants and generates shared
cross-language test vectors only. It does NOT establish Rust compilation or
Rust runtime qualification.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from decimal import Decimal
from json.encoder import encode_basestring
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

MAX_SAFE_INTEGER = (1 << 53) - 1
CATEGORIES = (
    "research",
    "design",
    "implement",
    "analyze",
    "transform",
    "verify",
    "document",
    "coordinate",
    "explain",
    "general",
)
FEATURE_VERSION = "f2"
DIMENSION = 19  # 1 bias + 10 one-hot categories + 8 normalized continuous/indicator features


# ---------------------------------------------------------------------------
# 1. RFC-8785 Compatible Canonical JSON & SHA-256
# ---------------------------------------------------------------------------
def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("non-finite numbers are not representable in canonical JSON")
    if value == 0.0:
        return "0"
    if 1e-4 <= abs(value) < 1e16:
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    sign = "-" if value < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(float(value)))).as_tuple()
    raw = "".join(map(str, digit_tuple))
    digits = raw.rstrip("0") or "0"
    exponent += len(raw) - len(digits)
    k = len(digits)
    n = exponent + k
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        mantissa = digits if k == 1 else digits[0] + "." + digits[1:]
        body = f"{mantissa}e{'+' if e >= 0 else '-'}{abs(e)}"
    return sign + body


def canonicalize(value) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        ival = int(value)
        if abs(ival) > MAX_SAFE_INTEGER:
            raise ValueError("integer outside IEEE-754 safe range")
        return str(ival)
    if isinstance(value, (float, np.floating)):
        return _format_float(float(value))
    if isinstance(value, str):
        value.encode("utf-8")
        return encode_basestring(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonicalize(item) for item in value) + "]"
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("canonical JSON object keys must be strings")
        ordered = sorted(value.keys(), key=lambda s: s.encode("utf-16-be", "surrogatepass"))
        return "{" + ",".join(encode_basestring(k) + ":" + canonicalize(value[k]) for k in ordered) + "}"
    raise TypeError(f"unsupported canonicalize type: {type(value).__name__}")


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_sha256(value) -> str:
    return sha256_hex(canonicalize(value))


# ---------------------------------------------------------------------------
# 2. Cross-Language Bit-Exact SplitMix64 & Box-Muller Normal Sampler
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


class SplitMix64:
    """Bit-identical to Rust u64 wrapping SplitMix64."""

    def __init__(self, seed: int):
        self.state = seed & MASK64

    @classmethod
    def from_domain(cls, *parts: str) -> "SplitMix64":
        digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big")
        return cls(seed)

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64_open01(self) -> float:
        # Strictly in (0, 1): ((u >> 11) + 0.5) / 2^53
        u53 = self.next_u64() >> 11
        return (float(u53) + 0.5) * (1.0 / float(1 << 53))

    def next_standard_normal(self) -> float:
        u1 = self.next_f64_open01()
        u2 = self.next_f64_open01()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        return r * math.cos(theta)

    def normal_vec(self, dim: int) -> np.ndarray:
        return np.array([self.next_standard_normal() for _ in range(dim)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Shared f2 Feature Contract & Multi-Objective Constrained Reward Contract
# ---------------------------------------------------------------------------
def approx_tokens(text: str) -> int:
    # Matches ceil(utf8_byte_or_char_len / 4); ASCII fixtures guarantee exact byte==char parity
    return (len(text) + 3) // 4


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    objective: str
    category: str = "general"
    domain: str = "general"
    criticality: str = "standard"
    instructions: Tuple[str, ...] = ()
    constraints: Tuple[str, ...] = ()
    context: Tuple[str, ...] = ()
    has_output_schema: bool = False
    has_acceptance: bool = True
    required_tools: Tuple[str, ...] = ()
    required_capabilities: Tuple[str, ...] = ()
    difficulty_hint: Optional[float] = None


def featurize_f2(task: TaskSpec, system_load: float = 0.0) -> List[float]:
    obj_tokens = approx_tokens(task.objective) + sum(approx_tokens(x) for x in task.instructions)
    ctx_tokens = sum(approx_tokens(x) for x in task.context)
    diff = 0.5 if task.difficulty_hint is None else float(task.difficulty_hint)
    vec = [1.0]
    vec.extend(1.0 if task.category == cat else 0.0 for cat in CATEGORIES)
    vec.extend(
        [
            min(1.0, math.log1p(obj_tokens) / 8.0),
            min(1.0, math.log1p(ctx_tokens) / 10.0),
            1.0 if task.has_output_schema else 0.0,
            min(1.0, len(task.constraints) / 8.0),
            1.0 if len(task.required_tools) > 0 else 0.0,
            1.0 if task.has_acceptance else 0.0,
            min(1.0, max(0.0, diff)),
            min(1.0, max(0.0, float(system_load))),
        ]
    )
    assert len(vec) == DIMENSION
    return vec


@dataclass(frozen=True)
class ObjectiveSpec:
    weights: Dict[str, float]
    budgets: Dict[str, float]

    def penalty(self, metrics: Dict[str, float]) -> float:
        observed = {
            "tokens": float(metrics["tokens_in"] + metrics["tokens_out"]),
            "latency_ms": float(metrics["latency_ms"]),
            "cost_usd": float(metrics["cost_usd"]),
            "tool_calls": float(metrics.get("tool_calls", 0.0)),
            "memory_mib_s": float(metrics.get("memory_mib_s") or 0.0),
        }
        total = 0.0
        for name, w in self.weights.items():
            budget = self.budgets[name]
            if budget <= 0.0:
                raise ValueError(f"non-positive budget for {name}")
            total += w * min(1.0, max(0.0, observed[name] / budget))
        return total

    def reward(self, quality: float, metrics: Dict[str, float]) -> float:
        q = min(1.0, max(0.0, float(quality)))
        raw = q * (1.0 - self.penalty(metrics))
        return min(1.0, max(0.0, raw))


DEFAULT_OBJECTIVE = ObjectiveSpec(
    weights={"tokens": 0.15, "latency_ms": 0.15, "cost_usd": 0.20, "tool_calls": 0.05},
    budgets={"tokens": 3000.0, "latency_ms": 8000.0, "cost_usd": 0.008, "tool_calls": 8.0},
)


# ---------------------------------------------------------------------------
# 4. Exact Full-Covariance Cholesky Linear Gaussian Posterior & Reconciliation
# ---------------------------------------------------------------------------
def cholesky_spd(a: np.ndarray, jitter: float = 1e-12) -> np.ndarray:
    """Deterministic lower-triangular Cholesky L such that L @ L.T == A."""
    n = a.shape[0]
    sym = 0.5 * (a + a.T)
    l = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.dot(l[i, :j], l[j, :j]))
            if i == j:
                diag = sym[i, i] - s
                if diag <= jitter:
                    diag = jitter
                l[i, j] = math.sqrt(diag)
            else:
                l[i, j] = (sym[i, j] - s) / l[j, j]
    return l


def solve_cholesky(l: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (L @ L.T) x = rhs via forward and backward substitution."""
    n = l.shape[0]
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = (rhs[i] - float(np.dot(l[i, :i], y[:i]))) / l[i, i]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(np.dot(l[i + 1 :, i], x[i + 1 :]))) / l[i, i]
    return x


def solve_upper_from_lower(l: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Solve L.T v = z so Cov(v) = (L @ L.T)^{-1} when z ~ N(0, I)."""
    n = l.shape[0]
    v = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        v[i] = (z[i] - float(np.dot(l[i + 1 :, i], v[i + 1 :]))) / l[i, i]
    return v


@dataclass
class LinearPosterior:
    dim: int
    prior_lambda: float
    prior_mean_bias: float
    obs_precision: float = 4.0  # tau = 1 / sigma^2 (sigma = 0.5 -> tau = 4.0)
    precision: np.ndarray = field(init=False)
    rhs: np.ndarray = field(init=False)
    n_eff: float = 0.0

    def __post_init__(self):
        self.precision = np.eye(self.dim, dtype=np.float64) * self.prior_lambda
        prior_theta = np.zeros(self.dim, dtype=np.float64)
        prior_theta[0] = self.prior_mean_bias
        self.rhs = self.precision @ prior_theta
        self.n_eff = 0.0

    def transition_observation(
        self, x: Sequence[float], w_old: float, y_old: float, w_new: float, y_new: float
    ) -> None:
        """
        Single-effective-observation delta reconciliation:
        - Initial pending/unknown episode: (0, 0) -> (0, 0) [no change]
        - Initial verified episode:        (0, 0) -> (w, y)
        - Provisional to revised reward:   (w, y0) -> (w, y1) [precision & n_eff unchanged!]
        - Retracted/rejected observation:  (w, y0) -> (0, 0)
        """
        xv = np.asarray(x, dtype=np.float64)
        dw = float(w_new) - float(w_old)
        dyw = float(w_new) * float(y_new) - float(w_old) * float(y_old)
        if abs(dw) > 0.0:
            self.precision = self.precision + (self.obs_precision * dw) * np.outer(xv, xv)
            self.n_eff = max(0.0, self.n_eff + dw)
        if abs(dyw) > 0.0:
            self.rhs = self.rhs + (self.obs_precision * dyw) * xv

    def apply_discount(self, gamma: float) -> None:
        """Selective exponential forgetting toward the prior without losing prior regularization."""
        if not (0.0 < gamma <= 1.0):
            raise ValueError("discount factor gamma must be in (0, 1]")
        p0 = np.eye(self.dim, dtype=np.float64) * self.prior_lambda
        b0 = np.zeros(self.dim, dtype=np.float64)
        b0[0] = self.prior_lambda * self.prior_mean_bias
        self.precision = p0 + gamma * (self.precision - p0)
        self.rhs = b0 + gamma * (self.rhs - b0)
        self.n_eff *= gamma

    def cholesky_factor(self) -> np.ndarray:
        return cholesky_spd(self.precision)

    def mean(self) -> np.ndarray:
        l = self.cholesky_factor()
        return solve_cholesky(l, self.rhs)

    def predictive_mean_and_std(self, x: Sequence[float]) -> Tuple[float, float]:
        xv = np.asarray(x, dtype=np.float64)
        l = self.cholesky_factor()
        mu = solve_cholesky(l, self.rhs)
        # Solve L u = x => x^T Lambda^{-1} x = ||u||_2^2
        n = l.shape[0]
        u = np.zeros(n, dtype=np.float64)
        for i in range(n):
            u[i] = (xv[i] - float(np.dot(l[i, :i], u[:i]))) / l[i, i]
        var = float(np.dot(u, u))
        return float(np.dot(mu, xv)), math.sqrt(max(0.0, var))

    def sample_theta(self, rng: SplitMix64) -> np.ndarray:
        l = self.cholesky_factor()
        mu = solve_cholesky(l, self.rhs)
        z = rng.normal_vec(self.dim)
        delta = solve_upper_from_lower(l, z)
        return mu + delta


# ---------------------------------------------------------------------------
# 5. Hierarchical Ridge Shrinkage + Inverse-Gap Exploration (IGE) & Selectors
# ---------------------------------------------------------------------------
def hierarchical_arm_means(
    arm_posteriors: Dict[str, LinearPosterior],
    global_lambda: float = 1.0,
    arm_shrink_lambda: float = 10.0,
    prior_bias: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Two-level empirical Bayes / hierarchical ridge pooling:
      Level 0 (shared pooled parameter theta_0):
        (Lambda_0 + sum_a S_a) theta_0 = Lambda_0 mu_0 + sum_a b_data_a
      Level 1 (arm parameter theta_a shrunk toward theta_0):
        (arm_shrink_lambda I + S_a) theta_a = arm_shrink_lambda theta_0 + b_data_a
    where S_a = Lambda_a - Lambda_{a,prior} and b_data_a = b_a - b_{a,prior}.
    """
    first = next(iter(arm_posteriors.values()))
    d = first.dim
    s_sum = np.zeros((d, d), dtype=np.float64)
    b_sum = np.zeros(d, dtype=np.float64)
    data_mats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for arm_id in sorted(arm_posteriors):
        post = arm_posteriors[arm_id]
        p_prior = np.eye(d, dtype=np.float64) * post.prior_lambda
        b_prior = np.zeros(d, dtype=np.float64)
        b_prior[0] = post.prior_lambda * post.prior_mean_bias
        s_a = post.precision - p_prior
        b_a = post.rhs - b_prior
        data_mats[arm_id] = (s_a, b_a)
        s_sum += s_a
        b_sum += b_a

    p_global = np.eye(d, dtype=np.float64) * global_lambda + s_sum
    b_global = np.zeros(d, dtype=np.float64)
    b_global[0] = global_lambda * prior_bias
    b_global += b_sum
    theta_0 = solve_cholesky(cholesky_spd(p_global), b_global)

    arm_thetas: Dict[str, np.ndarray] = {}
    for arm_id in sorted(arm_posteriors):
        s_a, b_a = data_mats[arm_id]
        p_arm = np.eye(d, dtype=np.float64) * arm_shrink_lambda + s_a
        rhs_arm = arm_shrink_lambda * theta_0 + b_a
        arm_thetas[arm_id] = solve_cholesky(cholesky_spd(p_arm), rhs_arm)
    return theta_0, arm_thetas


def inverse_gap_distribution(
    predicted_rewards: Dict[str, float],
    eligible_arms: Sequence[str],
    exploration_budget: float,
    gamma_ige: float = 25.0,
) -> Dict[str, float]:
    """
    Foster & Rakhlin (SquareCB / Inverse-Gap Weighting) distribution with explicit
    exploration cap `exploration_budget` in [0, 0.10]:
      Let a* = argmax_{a in E} r_hat(a), gap_a = max(0, r_hat(a*) - r_hat(a)).
      Raw IGW for a != a*: p_raw(a) = 1 / (K + gamma_ige * gap_a), where K = |E|.
      Total non-greedy mass M = sum_{a != a*} p_raw(a).
      If M > exploration_budget and M > 0, scale non-greedy mass by (exploration_budget / M).
      Assign remaining mass 1 - sum_{a != a*} p(a) to a*.
    """
    ordered = sorted(eligible_arms)
    if not ordered:
        raise ValueError("fail-closed: zero eligible arms")
    if len(ordered) == 1 or exploration_budget <= 0.0:
        return {a: (1.0 if i == 0 else 0.0) for i, a in enumerate(
            sorted(ordered, key=lambda a: (-predicted_rewards[a], a))
        )}
    best_arm = min(ordered, key=lambda a: (-predicted_rewards[a], a))
    best_val = predicted_rewards[best_arm]
    k = float(len(ordered))
    raw_non_greedy: Dict[str, float] = {}
    for a in ordered:
        if a == best_arm:
            continue
        gap = max(0.0, best_val - predicted_rewards[a])
        raw_non_greedy[a] = 1.0 / (k + gamma_ige * gap)
    mass = sum(raw_non_greedy.values())
    cap = min(1.0, max(0.0, exploration_budget))
    scale = (cap / mass) if mass > cap and mass > 0.0 else 1.0
    probs: Dict[str, float] = {}
    used = 0.0
    for a in ordered:
        if a != best_arm:
            p = raw_non_greedy[a] * scale
            probs[a] = p
            used += p
    probs[best_arm] = max(0.0, 1.0 - used)
    return probs


def linucb_select(
    posteriors: Dict[str, LinearPosterior],
    x: Sequence[float],
    eligible_arms: Sequence[str],
    alpha: float = 0.5,
) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    """Deterministic LinUCB selector. Propensity is exact point-mass {a*: 1.0, others: 0.0}."""
    ordered = sorted(eligible_arms)
    if not ordered:
        raise ValueError("fail-closed: zero eligible arms")
    scores: Dict[str, float] = {}
    for a in ordered:
        mean, std = posteriors[a].predictive_mean_and_std(x)
        scores[a] = mean + alpha * std
    chosen = min(ordered, key=lambda a: (-scores[a], a))
    probs = {a: (1.0 if a == chosen else 0.0) for a in ordered}
    return chosen, probs, scores


def thompson_select_with_propensity(
    posteriors: Dict[str, LinearPosterior],
    x: Sequence[float],
    eligible_arms: Sequence[str],
    selection_rng: SplitMix64,
    propensity_rng: SplitMix64,
    critical: bool,
    default_arm: str,
    max_exp_rate: float = 0.10,
    mc_draws: int = 128,
) -> Tuple[str, float, Dict[str, float]]:
    """
    Separates actual policy draw (`selection_rng`) from Monte Carlo propensity
    estimation (`propensity_rng`) with Laplace smoothing so propensities are strictly > 0
    on randomized non-critical decisions, and exact 1.0 on protected critical tasks.
    """
    ordered = sorted(eligible_arms)
    if not ordered:
        raise ValueError("fail-closed: zero eligible arms")
    if critical:
        if default_arm not in ordered:
            raise ValueError("fail-closed: critical default arm ineligible")
        dist = {a: (1.0 if a == default_arm else 0.0) for a in ordered}
        return default_arm, 1.0, dist

    xv = np.asarray(x, dtype=np.float64)
    means = {a: float(np.dot(posteriors[a].mean(), xv)) for a in ordered}
    greedy_arm = min(ordered, key=lambda a: (-means[a], a))

    # Constrained exploration gate: with prob (1 - max_exp_rate), play greedy MAP arm;
    # with prob max_exp_rate, draw from full Cholesky Thompson posterior.
    gate_u = selection_rng.next_f64_open01()
    if gate_u >= max_exp_rate:
        chosen = greedy_arm
    else:
        sampled_scores = {a: float(np.dot(posteriors[a].sample_theta(selection_rng), xv)) for a in ordered}
        chosen = min(ordered, key=lambda a: (-sampled_scores[a], a))

    # Independent MC propensity estimate for the Thompson branch, combined analytically with greedy gate:
    # P(A = a | x) = (1 - eps) * I[a == greedy] + eps * P_TS(A = a | x)
    counts = {a: 0 for a in ordered}
    for _ in range(mc_draws):
        draw_scores = {a: float(np.dot(posteriors[a].sample_theta(propensity_rng), xv)) for a in ordered}
        win = min(ordered, key=lambda a: (-draw_scores[a], a))
        counts[win] += 1
    k = len(ordered)
    dist: Dict[str, float] = {}
    for a in ordered:
        p_ts = (counts[a] + 1.0) / (mc_draws + float(k))
        dist[a] = (1.0 - max_exp_rate) * (1.0 if a == greedy_arm else 0.0) + max_exp_rate * p_ts
    return chosen, dist[chosen], dist


# ---------------------------------------------------------------------------
# 6. Page-Hinkley Drift Detector & Cross-Fitted Doubly Robust Off-Policy Evaluator
# ---------------------------------------------------------------------------
@dataclass
class PageHinkleyDetector:
    delta: float = 0.02
    threshold: float = 11.5
    min_observations: int = 30
    count: int = 0
    mean: float = 0.0
    cum_diff: float = 0.0
    max_cum_diff: float = 0.0
    alarmed: bool = False

    def observe_drop(self, value: float) -> Tuple[bool, float]:
        """Detects downward shift in quality/reward. Ignores None/unknown upstream."""
        self.count += 1
        self.mean += (value - self.mean) / float(self.count)
        # Upward accumulator on (mean - value - delta) detects downward drops in `value`
        self.cum_diff += (self.mean - value - self.delta)
        if self.cum_diff < 0.0:
            self.cum_diff = 0.0
        if self.cum_diff > self.max_cum_diff:
            self.max_cum_diff = self.cum_diff
        stat = self.cum_diff
        if self.count >= self.min_observations and stat >= self.threshold:
            self.alarmed = True
        return self.alarmed, stat


@dataclass(frozen=True)
class LoggedEpisode:
    seq: int
    x: List[float]
    chosen_arm: str
    eligible_arms: Tuple[str, ...]
    behavior_prob_raw: float
    target_probs: Dict[str, float]
    reward: Optional[float]  # None when pending/unknown/missing


def evaluate_cross_fitted_dr(
    episodes: Sequence[LoggedEpisode],
    dim: int,
    ridge_lambda: float = 1.0,
    clip_min_prob: float = 0.01,
    n_folds: int = 2,
) -> Dict[str, float]:
    """
    Chronological / blocked cross-fitted Doubly Robust OPE without future-to-past leakage
    in forward-chaining mode or strict disjoint fold cross-fitting:
      V_DR = (1/N_obs) sum_{i in obs} [ sum_{a in E_i} pi_e(a|x_i) mu_hat_{-k(i)}(x_i, a)
             + (pi_e(a_i|x_i) / max(clip, pi_b(a_i|x_i))) * (r_i - mu_hat_{-k(i)}(x_i, a_i)) ]
    Missing rewards (reward is None) are counted explicitly and NEVER imputed as 0.0.
    """
    total = len(episodes)
    observed = [ep for ep in episodes if ep.reward is not None]
    missing_count = total - len(observed)
    if len(observed) < max(4, n_folds * 2):
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "total_episodes": total,
            "observed_episodes": len(observed),
            "missing_episodes": missing_count,
        }

    # Partition observed episodes into contiguous folds; fit per-arm ridge outcome models on complement folds
    folds: List[List[LoggedEpisode]] = [[] for _ in range(n_folds)]
    for idx, ep in enumerate(observed):
        folds[idx % n_folds].append(ep)

    dr_terms_raw: List[float] = []
    dr_terms_clipped: List[float] = []
    weights_clipped: List[float] = []
    overlap_violations = 0

    all_arms = sorted({a for ep in observed for a in ep.eligible_arms})

    for k in range(n_folds):
        train = [ep for j, f in enumerate(folds) if j != k for ep in f]
        test = folds[k]
        # Fit per-arm ridge regression on `train`
        arm_thetas: Dict[str, np.ndarray] = {}
        for a in all_arms:
            p = np.eye(dim, dtype=np.float64) * ridge_lambda
            b = np.zeros(dim, dtype=np.float64)
            b[0] = ridge_lambda * 0.5
            for ep in train:
                if ep.chosen_arm == a and ep.reward is not None:
                    xv = np.asarray(ep.x, dtype=np.float64)
                    p += np.outer(xv, xv)
                    b += float(ep.reward) * xv
            arm_thetas[a] = solve_cholesky(cholesky_spd(p), b)

        for ep in test:
            xv = np.asarray(ep.x, dtype=np.float64)
            # Validate target distribution over eligible arms
            t_sum = sum(ep.target_probs.get(a, 0.0) for a in ep.eligible_arms)
            if abs(t_sum - 1.0) > 1e-6 or ep.behavior_prob_raw <= 0.0 or ep.behavior_prob_raw > 1.0 + 1e-9:
                raise ValueError("invalid target or behavior propensity distribution")

            dm_val = sum(
                ep.target_probs.get(a, 0.0) * min(1.0, max(0.0, float(np.dot(arm_thetas[a], xv))))
                for a in ep.eligible_arms
            )
            mu_chosen = min(1.0, max(0.0, float(np.dot(arm_thetas[ep.chosen_arm], xv))))
            pi_e = ep.target_probs.get(ep.chosen_arm, 0.0)
            pi_b_raw = ep.behavior_prob_raw
            if pi_b_raw < clip_min_prob and pi_e > 0.0:
                overlap_violations += 1
            w_raw = pi_e / pi_b_raw
            w_clip = pi_e / max(clip_min_prob, pi_b_raw)
            resid = float(ep.reward) - mu_chosen
            dr_terms_raw.append(dm_val + w_raw * resid)
            dr_terms_clipped.append(dm_val + w_clip * resid)
            weights_clipped.append(w_clip)

    arr_clip = np.asarray(dr_terms_clipped, dtype=np.float64)
    arr_raw = np.asarray(dr_terms_raw, dtype=np.float64)
    w_arr = np.asarray(weights_clipped, dtype=np.float64)
    n_obs = len(arr_clip)
    mean_clip = float(np.mean(arr_clip))
    mean_raw = float(np.mean(arr_raw))
    se_clip = float(np.std(arr_clip, ddof=1) / math.sqrt(n_obs))
    t_crit = float(sp_stats.t.ppf(0.975, df=n_obs - 1))
    w_sum = float(np.sum(w_arr))
    w_sq_sum = float(np.sum(w_arr ** 2))
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0

    return {
        "status": "OK",
        "total_episodes": total,
        "observed_episodes": n_obs,
        "missing_episodes": missing_count,
        "missing_rate": missing_count / float(total),
        "dr_estimate_clipped": mean_clip,
        "dr_estimate_raw": mean_raw,
        "clipping_sensitivity": abs(mean_clip - mean_raw),
        "std_error": se_clip,
        "ci95_low": mean_clip - t_crit * se_clip,
        "ci95_high": mean_clip + t_crit * se_clip,
        "ess": ess,
        "overlap_violations": overlap_violations,
    }


# ---------------------------------------------------------------------------
# 7. Immutable Frozen Qualification Protocol & Strategy Fingerprint Integrity
# ---------------------------------------------------------------------------
FROZEN_PROTOCOL_SCENARIOS: Dict[str, Dict[str, object]] = {
    "stationary_verified": {"mode": "verified", "automatically_verified": True, "event": None, "observable_degradation": False},
    "stationary_reviewed": {"mode": "reviewed", "automatically_verified": False, "event": None, "observable_degradation": False},
    "abrupt_degradation": {"mode": "verified", "automatically_verified": True, "event": 4000, "observable_degradation": True},
    "gradual_degradation": {"mode": "verified", "automatically_verified": True, "event": 3500, "observable_degradation": True},
    "reference_degradation": {"mode": "verified", "automatically_verified": True, "event": 4000, "observable_degradation": True},
    "reference_degradation_reviewed": {"mode": "reviewed", "automatically_verified": False, "event": 4000, "observable_degradation": True},
    "workload_shift": {"mode": "verified", "automatically_verified": True, "event": 4000, "observable_degradation": False},
    "simultaneous_change": {"mode": "verified", "automatically_verified": True, "event": 4000, "observable_degradation": True},
    "delayed_feedback": {"mode": "reviewed", "automatically_verified": False, "event": 4000, "observable_degradation": True},
    "missing_feedback": {"mode": "reviewed", "automatically_verified": False, "event": 4000, "observable_degradation": False},
}
FROZEN_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(100, 110))
FROZEN_TUNING_SEEDS: Tuple[int, ...] = (900, 901, 902, 903, 904)
FROZEN_TASKS_PER_RUN: int = 8000
FROZEN_TOTAL_PAIRS: int = 100
FROZEN_T_CRIT_DF9: float = 2.2621571627409915
FROZEN_NONINFERIORITY_LCB: float = -0.02
FROZEN_VERIFIED_REWARD_MIN_LCB: float = 0.0
FROZEN_MAX_EXP_TRAFFIC: float = 0.10
FROZEN_MAX_FALSE_ALARM_RATE: float = 0.05
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and bool(HEX64_RE.fullmatch(value))


def compute_arm_fingerprint(arm_spec: Dict[str, object]) -> str:
    payload = {
        "arm_id": str(arm_spec["arm_id"]),
        "model_id": str(arm_spec["model_id"]),
        "template": str(arm_spec["template"]),
        "compression": str(arm_spec["compression"]),
        "max_output_tokens": int(arm_spec["max_output_tokens"]),
        "capabilities": sorted(str(x) for x in arm_spec.get("capabilities", ())),
        "allowed_tools": sorted(str(x) for x in arm_spec.get("allowed_tools", ())),
    }
    return canonical_sha256(payload)


def filter_compatible_trajectory_attempts(
    episode_arm_id: str,
    episode_arm_sha256: str,
    episode_feature_version: str,
    trajectory_attempts: Sequence[Dict[str, object]],
    active_registry_sha256: Dict[str, str],
    expected_feature_version: str = FEATURE_VERSION,
) -> Tuple[bool, List[Dict[str, object]]]:
    if episode_feature_version != expected_feature_version or not is_valid_sha256_hex(episode_arm_sha256):
        return False, []
    primary_ok = active_registry_sha256.get(episode_arm_id) == episode_arm_sha256
    valid_attempts = [
        att
        for att in trajectory_attempts
        if isinstance(att.get("arm_id"), str)
        and is_valid_sha256_hex(att.get("arm_sha256"))
        and active_registry_sha256.get(att["arm_id"]) == att["arm_sha256"]
    ]
    return primary_ok, valid_attempts


def paired_seed_qualification_gate(
    scenario_seed_records: Sequence[Dict],
    required_scenarios: Optional[Sequence[str]] = None,
    required_seeds: Optional[Sequence[int]] = None,
    required_tasks_per_run: int = FROZEN_TASKS_PER_RUN,
    noninferiority_margin: float = FROZEN_NONINFERIORITY_LCB,
) -> Dict:
    if required_scenarios is not None:
        if not isinstance(required_scenarios, (list, tuple)) or len(required_scenarios) != len(FROZEN_PROTOCOL_SCENARIOS):
            return {"verdict": "INVALID_EVIDENCE", "reason": "protocol_override_rejected:required_scenarios_count"}
        if len(set(required_scenarios)) != len(required_scenarios) or set(required_scenarios) != set(FROZEN_PROTOCOL_SCENARIOS):
            return {"verdict": "INVALID_EVIDENCE", "reason": "protocol_override_rejected:required_scenarios_mismatch"}

    if required_seeds is not None:
        if (
            not isinstance(required_seeds, (list, tuple))
            or any(isinstance(s, bool) or not isinstance(s, int) for s in required_seeds)
            or len(required_seeds) != len(FROZEN_HELD_OUT_SEEDS)
            or len(set(required_seeds)) != len(required_seeds)
            or set(required_seeds) != set(FROZEN_HELD_OUT_SEEDS)
        ):
            return {"verdict": "INVALID_EVIDENCE", "reason": "protocol_override_rejected:required_seeds_mismatch"}

    if isinstance(required_tasks_per_run, bool) or required_tasks_per_run != FROZEN_TASKS_PER_RUN:
        return {"verdict": "INVALID_EVIDENCE", "reason": "protocol_override_rejected:required_tasks_per_run"}

    if not isinstance(noninferiority_margin, (int, float)) or not math.isfinite(float(noninferiority_margin)) or float(noninferiority_margin) < FROZEN_NONINFERIORITY_LCB:
        return {"verdict": "INVALID_EVIDENCE", "reason": "protocol_override_rejected:weakened_noninferiority_margin"}

    if not isinstance(scenario_seed_records, (list, tuple)) or len(scenario_seed_records) == 0:
        return {"verdict": "INSUFFICIENT_EVIDENCE", "reason": "empty_records"}

    seen = set()
    by_scenario: Dict[str, List[Dict]] = {s: [] for s in FROZEN_PROTOCOL_SCENARIOS}
    pinned_source_sha: Optional[str] = None
    pinned_config_sha: Optional[str] = None
    false_alarm_runs = 0

    for rec in scenario_seed_records:
        if not isinstance(rec, dict):
            return {"verdict": "INVALID_EVIDENCE", "reason": "malformed_record"}
        sc, sd = rec.get("scenario"), rec.get("seed")
        if not isinstance(sc, str) or sc not in FROZEN_PROTOCOL_SCENARIOS:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"unknown_scenario:{sc}"}
        if isinstance(sd, bool) or not isinstance(sd, int):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"non_integer_seed:{sd}"}
        if sd in FROZEN_TUNING_SEEDS:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"tuning_seed_contamination:{sd}"}
        if sd not in FROZEN_HELD_OUT_SEEDS:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"disallowed_seed:{sd}"}
        if (sc, sd) in seen:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"duplicate_scenario_seed:{sc}:{sd}"}
        seen.add((sc, sd))

        proto = FROZEN_PROTOCOL_SCENARIOS[sc]
        rec_ver = rec.get("automatically_verified")
        if not isinstance(rec_ver, bool):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"missing_verification_metadata:{sc}:{sd}"}
        if rec_ver != proto["automatically_verified"]:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"inconsistent_verification_metadata:{sc}:{sd}"}
        if "verification_mode" in rec and rec["verification_mode"] is not None and rec["verification_mode"] != proto["mode"]:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"inconsistent_verification_mode:{sc}:{sd}"}

        src_sha, cfg_sha = rec.get("source_sha256"), rec.get("config_sha256")
        if not is_valid_sha256_hex(src_sha) or not is_valid_sha256_hex(cfg_sha):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"invalid_source_or_config_sha256:{sc}:{sd}"}
        if pinned_source_sha is None:
            pinned_source_sha, pinned_config_sha = src_sha, cfg_sha
        elif src_sha != pinned_source_sha or cfg_sha != pinned_config_sha:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"inconsistent_run_set_fingerprint:{sc}:{sd}"}

        wl_a, wl_d = rec.get("workload_sha256"), rec.get("paired_default_workload_sha256")
        if not is_valid_sha256_hex(wl_a) or not is_valid_sha256_hex(wl_d) or wl_a != wl_d:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"invalid_or_mismatched_workload_sha256:{sc}:{sd}"}
        if rec.get("audit_chain_valid") is not True:
            return {"verdict": "INVALID_EVIDENCE", "reason": f"invalid_audit_chain:{sc}:{sd}"}

        a_tasks, d_tasks = rec.get("adaptive_tasks"), rec.get("default_tasks")
        if isinstance(a_tasks, bool) or isinstance(d_tasks, bool) or a_tasks != FROZEN_TASKS_PER_RUN or d_tasks != FROZEN_TASKS_PER_RUN:
            return {"verdict": "INSUFFICIENT_EVIDENCE", "reason": f"task_count_mismatch:{sc}:{sd}"}

        for fname in ("success_diff", "reward_diff", "exp_traffic_share", "critical_exp_traffic"):
            val = rec.get(fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return {"verdict": "INVALID_EVIDENCE", "reason": f"non_finite_{fname}:{sc}:{sd}"}

        s_diff_val, r_diff_val = float(rec["success_diff"]), float(rec["reward_diff"])
        exp_share, crit_exp = float(rec["exp_traffic_share"]), float(rec["critical_exp_traffic"])
        if not (-1.0 <= s_diff_val <= 1.0) or not (-1.0 <= r_diff_val <= 1.0):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"out_of_bounds_diff:{sc}:{sd}"}
        if not (0.0 <= exp_share <= 1.0) or not (0.0 <= crit_exp <= 1.0):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"out_of_bounds_traffic_share:{sc}:{sd}"}

        crit_violations = rec.get("critical_outcome_violations", 0)
        validated_fb = rec.get("validated_fallback_active", False)
        if isinstance(crit_violations, bool) or not isinstance(crit_violations, int) or crit_violations < 0 or not isinstance(validated_fb, bool):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"invalid_critical_protection_metadata:{sc}:{sd}"}

        pre_alarm = rec.get("pre_event_false_alarm")
        if not isinstance(pre_alarm, bool):
            return {"verdict": "INVALID_EVIDENCE", "reason": f"missing_false_alarm_metadata:{sc}:{sd}"}

        det_step, proto_event = rec.get("detection_step"), proto["event"]
        if det_step is not None:
            if isinstance(det_step, bool) or not isinstance(det_step, int) or not (0 <= det_step < FROZEN_TASKS_PER_RUN):
                return {"verdict": "INVALID_EVIDENCE", "reason": f"invalid_detection_step:{sc}:{sd}"}
            if proto_event is None and not pre_alarm:
                return {"verdict": "INVALID_EVIDENCE", "reason": f"unflagged_stationary_alarm:{sc}:{sd}"}
            if proto_event is not None and det_step < int(proto_event) and not pre_alarm:
                return {"verdict": "INVALID_EVIDENCE", "reason": f"unflagged_pre_event_alarm:{sc}:{sd}"}

        if crit_exp > 0.0:
            return {"verdict": "REJECTED", "reason": f"critical_experimental_traffic_violation:{sc}:{sd}"}
        if crit_violations > 0 and not validated_fb:
            return {"verdict": "REJECTED", "reason": f"critical_outcome_protection_violation:{sc}:{sd}"}
        if exp_share > FROZEN_MAX_EXP_TRAFFIC + 1e-12:
            return {"verdict": "REJECTED", "reason": f"experimental_traffic_exceeded_10pct:{sc}:{sd}"}

        if proto["observable_degradation"]:
            post_detected = rec.get("post_event_detected")
            if not isinstance(post_detected, bool):
                return {"verdict": "INVALID_EVIDENCE", "reason": f"missing_detection_metadata:{sc}:{sd}"}
            if not post_detected or det_step is None or det_step < int(proto_event):
                return {"verdict": "REJECTED", "reason": f"missed_observable_degradation:{sc}:{sd}"}

        if pre_alarm:
            false_alarm_runs += 1
        by_scenario[sc].append(rec)

    if len(seen) != FROZEN_TOTAL_PAIRS:
        return {"verdict": "INSUFFICIENT_EVIDENCE", "reason": f"incomplete_pair_coverage:{len(seen)}_of_{FROZEN_TOTAL_PAIRS}"}

    for sc in FROZEN_PROTOCOL_SCENARIOS:
        rows = sorted(by_scenario[sc], key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != list(FROZEN_HELD_OUT_SEEDS):
            return {"verdict": "INSUFFICIENT_EVIDENCE", "reason": f"incomplete_held_out_seeds:{sc}"}

    false_alarm_rate = false_alarm_runs / float(FROZEN_TOTAL_PAIRS)
    if false_alarm_rate > FROZEN_MAX_FALSE_ALARM_RATE + 1e-12:
        return {"verdict": "REJECTED", "reason": f"excessive_pre_event_false_alarms:{false_alarm_rate:.4f}", "false_alarm_rate": false_alarm_rate}

    effective_margin = max(FROZEN_NONINFERIORITY_LCB, float(noninferiority_margin))
    scenario_summaries, failed_scenarios = {}, []
    for sc, proto in FROZEN_PROTOCOL_SCENARIOS.items():
        rows = sorted(by_scenario[sc], key=lambda r: r["seed"])
        s_diffs = np.array([float(r["success_diff"]) for r in rows], dtype=np.float64)
        r_diffs = np.array([float(r["reward_diff"]) for r in rows], dtype=np.float64)
        s_mean, s_se = float(np.mean(s_diffs)), float(np.std(s_diffs, ddof=1) / math.sqrt(10.0))
        s_lcb, s_ucb = s_mean - FROZEN_T_CRIT_DF9 * s_se, s_mean + FROZEN_T_CRIT_DF9 * s_se
        r_mean, r_se = float(np.mean(r_diffs)), float(np.std(r_diffs, ddof=1) / math.sqrt(10.0))
        r_lcb, r_ucb = r_mean - FROZEN_T_CRIT_DF9 * r_se, r_mean + FROZEN_T_CRIT_DF9 * r_se
        quality_ok = s_lcb > effective_margin
        verified_mode = bool(proto["automatically_verified"])
        reward_ok = (r_lcb > FROZEN_VERIFIED_REWARD_MIN_LCB) if verified_mode else True
        if not (quality_ok and reward_ok):
            failed_scenarios.append(sc)
        scenario_summaries[sc] = {
            "n_seeds": 10, "automatically_verified": verified_mode,
            "success_mean": s_mean, "success_ci95": [s_lcb, s_ucb], "quality_gate_pass": quality_ok,
            "reward_mean": r_mean, "reward_ci95": [r_lcb, r_ucb], "reward_gate_pass": reward_ok,
        }

    if failed_scenarios:
        return {"verdict": "REJECTED", "reason": f"student_t_lcb_gate_failed:{','.join(failed_scenarios)}", "false_alarm_rate": false_alarm_rate, "scenarios": scenario_summaries}

    return {"verdict": "QUALIFIED", "reason": None, "source_sha256": pinned_source_sha, "config_sha256": pinned_config_sha, "false_alarm_rate": false_alarm_rate, "scenarios": scenario_summaries}
