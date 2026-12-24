# MATHEMATICAL_CONTRACTS.md — Milestone M01

Base Reference Protocol Commit: `cae1890096f4c3864f87af162353224c6b8f7d59` (protocol/schema contract only)
Implementation Crate: `adaptive-harness-rust` `0.1.0-m01`

## 1. Constrained Multi-Objective Reward & Fail-Closed Eligibility
- **Formulation:** Given task $x$, eligible arm set $\mathcal{E}(x) = \{a \in \mathcal{A} : \neg\text{quarantined}(a) \land C_{\text{req}}(x) \subseteq C(a) \land T_{\text{req}}(x) \subseteq T(a)\}$. If $\mathcal{E}(x) = \emptyset$, selection fails closed (`ContractError::NoEligibleArms`).
  For observed quality $q \in [0, 1]$ and resource metrics $m$,
  $$P(m) = \sum_{k \in \mathcal{M}} w_k \min\!\left(1, \max\!\left(0, \frac{m_k}{B_k}\right)\right), \qquad R(q, m) = \text{clip}_{[0,1]}\!\left(q \cdot (1 - P(m))\right).$$
- **Assumptions:** Budgets $B_k > 0$, weights $w_k \ge 0$, $\sum_k w_k < 1$ (`0.55` under default budgets: tokens `0.15/3000`, latency `0.15/8000ms`, cost `0.20/$0.008`, tool calls `0.05/8`).
- **Complexity:** $O(|\mathcal{A}|\cdot(|C_{\text{req}}| + |T_{\text{req}}|))$ filtering; $O(|\mathcal{M}|)$ reward evaluation.
- **Invariants:** $q = 0 \implies R(0, m) = 0$ regardless of low latency or token savings (prevents fast-failure reward hacking).
- **Known Limitations:** Multiplicative penalty couples quality scale with resource savings; calibrated specifically for bounded $[0,1]$ verification scores.

## 2. Exact Single-Observation Full-Covariance Cholesky Posterior
- **Formulation:** For arm $a$ and feature vector $\phi(x) \in \mathbb{R}^d$ ($d = 19$), prior $\theta_a \sim \mathcal{N}(\theta_{a,0}, \lambda_0^{-1} I_d)$ with observation precision $\tau = \sigma^{-2} > 0$. Each episode $i$ carries active state $(w_i, y_i) \in [0,1] \times [0,1]$ (`w_i = 0` when `pending`, `unknown`, `rejected`, or `expired`). Transitioning episode $i$ from $(w_{\text{old}}, y_{\text{old}}) \to (w_{\text{new}}, y_{\text{new}})$ applies:
  $$\Delta w = w_{\text{new}} - w_{\text{old}}, \qquad \Delta(wy) = w_{\text{new}} y_{\text{new}} - w_{\text{old}} y_{\text{old}}$$
  $$\Lambda_a \leftarrow \Lambda_a + \tau \Delta w \, \phi(x)\phi(x)^\top, \qquad b_a \leftarrow b_a + \tau \Delta(wy)\,\phi(x), \qquad n_{\text{eff},a} \leftarrow \max(0, n_{\text{eff},a} + \Delta w).$$
  Lower-triangular Cholesky $L_a L_a^\top = \text{sym}(\Lambda_a)$ (diagonal floor $\epsilon_{\text{chol}} = 10^{-12}$) yields posterior mean $\mu_a = (L_a L_a^\top)^{-1} b_a$ and exact posterior sample $\tilde{\theta}_a = \mu_a + L_a^{-\top} z$, $z \sim \mathcal{N}(0, I_d)$.
- **Assumptions:** Conditional sub-Gaussian residual noise with precision $\tau$; bounded features $\|\phi(x)\|_\infty \le 1$.
- **Complexity:** Rank-1 transition $O(d^2)$; Cholesky factorization & triangular solve $O(d^3)$ ($19^3 = 6,859$ scalar ops, $< 5\,\mu\text{s}$ predicted in native Rust).
- **Deterministic Verification:** `test_02_posterior_single_observation_reconciliation_exactness` verified $\max|\Lambda_{\text{direct}} - \Lambda_{\text{reconciled}}| = 0.0$ and $\max|\mu_{\text{direct}} - \mu_{\text{reconciled}}| \le 10^{-13}$ across provisional-to-revised, pending-to-resolved, and added-then-retracted sequences; `test_03` verified rank-deficient collinear stability over 250 identical updates.
- **Invariants:** Reward-only revision ($w_{\text{new}} = w_{\text{old}}$) gives $\Delta w = 0$, leaving $\Lambda_a$ and $n_{\text{eff},a}$ strictly unchanged.
- **Known Limitations:** Fixed homoscedastic $\tau$ per arm rather than empirical-Bayes variance estimation.

## 3. Hierarchical Ridge Shrinkage & Inverse-Gap Exploration (IGE)
- **Formulation:** Subtracting per-arm prior $(\Lambda_{a,0}, b_{a,0})$ gives data sufficient statistics $(S_a, b_{\text{data},a})$.
  $$\left(\lambda_{\text{glob}} I_d + \sum_{a} S_a\right) \theta_0 = \lambda_{\text{glob}} \mu_0 + \sum_{a} b_{\text{data},a}, \qquad \left(\lambda_{\text{arm}} I_d + S_a\right) \hat{\theta}_a = \lambda_{\text{arm}} \theta_0 + b_{\text{data},a}.$$
  Given predicted rewards $\hat{r}_a = \hat{\theta}_a^\top \phi(x)$ on $\mathcal{E}(x)$, let $a^* = \arg\max_{a \in \mathcal{E}(x)} \hat{r}_a$ and $\hat{\Delta}_a = \max(0, \hat{r}_{a^*} - \hat{r}_a)$. For $a \ne a^*$, raw IGW weight is $\tilde{p}_a = (|\mathcal{E}(x)| + \gamma_{\text{ige}} \hat{\Delta}_a)^{-1}$, rescaled by $\min(1, \epsilon_{\max} / \sum_{b \ne a^*} \tilde{p}_b)$ so $\sum_{a \ne a^*} p_a \le \epsilon_{\max} \le 0.10$, with $p_{a^*} = 1 - \sum_{a \ne a^*} p_a$.
- **Complexity:** $O(K d^3)$ per hierarchical refit; $O(K d)$ per request decision.
- **Invariants:** $\sum_{a \in \mathcal{E}(x)} p_a = 1$, $p_a > 0$ when $\epsilon_{\max} > 0$, $\sum_{a \ne a^*} p_a \le \epsilon_{\max}$, and critical tasks enforce $\epsilon_{\max} = 0$ ($p_{a_{\text{default}}} = 1$).
- **Known Limitations:** Shrinks toward a single global linear Pooling vector $\theta_0$ rather than model-family sub-hierarchies (scheduled for M02/M03).

## 4. Propensity-Separated Constrained Thompson Sampling & LinUCB
- **Formulation:** On non-critical tasks, with budget $\epsilon \in [0, 0.10]$, action selection draws $U \sim \text{Uniform}(0,1)$ from `selection_rng`: if $U \ge \epsilon$, plays greedy MAP arm $a_{\text{map}}$; else draws $\tilde{\theta}_a$ from `selection_rng` and plays $\arg\max_a \tilde{\theta}_a^\top \phi(x)$. Propensity estimation uses a strictly disjoint `propensity_rng` with $M = 128$ Laplace-smoothed Monte Carlo draws:
  $$\hat{\pi}_b(a \mid x) = (1 - \epsilon)\mathbb{I}[a = a_{\text{map}}] + \epsilon \frac{c_a + 1}{M + |\mathcal{E}(x)|}.$$
  LinUCB deterministically selects $\arg\max_a [\mu_a^\top \phi(x) + \alpha \sqrt{\phi(x)^\top \Lambda_a^{-1} \phi(x)}]$ and logs exact point-mass propensity `1.0`.
- **Complexity:** $O(M K d^2)$ when Cholesky factors $L_a$ are cached per update ($128 \times 6 \times 361 \approx 2.77 \times 10^5$ mul-adds).
- **Invariants:** Selection outcome is invariant to $M$; $\hat{\pi}_b(a \mid x) \in (0, 1]$ and $\sum_{a \in \mathcal{E}(x)} \hat{\pi}_b(a \mid x) = 1$.
- **Known Limitations:** Finite-$M$ MC propensity estimator carries $O(1/\sqrt{M})$ estimation variance on the $\epsilon$-branch.

## 5. Cross-Fitted Doubly Robust OPE & Paired Student-t Qualification Gate
- **Formulation:** Partitioning observed episodes $\mathcal{O} = \{i : r_i \ne \text{null}\}$ into $K_{\text{fold}} \ge 2$ disjoint folds, per-arm ridge models $\hat{\mu}^{(-k)}_a(x)$ are fit solely on out-of-fold data:
  $$\hat{V}_{\text{DR}}(\pi_e) = \frac{1}{|\mathcal{O}|} \sum_{i \in \mathcal{O}} \left[ \sum_{a \in \mathcal{E}_i} \pi_e(a \mid x_i)\hat{\mu}^{(-k(i))}_a(x_i) + \frac{\pi_e(a_i \mid x_i)}{\max(\pi_{\min}, \pi_b(a_i \mid x_i))}\left(r_i - \hat{\mu}^{(-k(i))}_{a_i}(x_i)\right) \right],$$
  reporting raw ($\pi_{\min}=0$) vs. clipped ($\pi_{\min}=0.01$) estimates, $\text{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2$, overlap violations, and explicit missingness $|\mathcal{D} \setminus \mathcal{O}|$.
  Paired qualification requires all 10 scenarios $\times$ 10 held-out seeds (`100..=109`), `8,000` paired tasks/run, matching workload SHA-256, and two-sided 95% Student-$t$ CIs ($\text{df}=9$, $t_{0.975,9} = 2.2621571627409915$) with $\text{LCB}_{\text{success}} > -0.02$ everywhere and $\text{LCB}_{\text{reward}} > 0$ on verified scenarios.
- **Invariants:** Missing outcomes are never imputed as `0.0`; single-seed (`n_seeds = 1`), duplicate-seed, or tuning-seed (`900..=902`) inputs fail closed (`InsufficientEvidence` / `InvalidEvidence`).
