# Changelog

## 0.5.0-dev, milestone 1: confirmed defects

Changed since the 0.4.0-dev checkpoint.

### Fixed
- **Stale evidence after a strategy changes.** Every recorded attempt now carries its strategy's fingerprint, and evidence from a changed strategy is ignored on restart. Learned policies, memory, retry orders and loss estimates built on it are dropped. Evidence for unchanged strategies and the audit log are kept. In older records without attempt fingerprints, only the first attempt can be verified, so later attempts are ignored.
- **Missing-feedback monitoring.** Output comparisons continue in every stage, take task features into account, and allow for uncertainty in their reference. References survive promotion and retirement; a confirmed degradation resets only the comparisons it affects.
- **Blind spot after retirement.** Retiring a policy for lack of reviews used to erase the comparison reference, which left the monitor inactive until reviews resumed.
- **Repeated alarms.** While reviews are missing and a degradation is already reported as unresolved, comparison alarms no longer restart the examination.
- **Restart.** Comparison bookkeeping and overdue-review status are restored exactly.

### Added
- `GET /v1/policy/diagnostics`: sampling, comparison counts, detector references and statistics, and recent transitions.
- `exploration` in `GET /v1/policy`: eligible rate, published rate and the reason for any suppression.
- `bench/monitoring_study.py`: seven lifecycle stages, each with a degraded run and a control.
- Tests for strategy changes, numerical stability, early policy suspension, reference persistence and exploration recovery.

### Configuration
- `monitoring.sentinel_rate` is 0.10 (was 0.05), but each sample now runs one strategy per model instead of all of them.
- `stages.shadow.monitor_rate` is 0.03 (was 0.05).
- `monitoring.stale_watch_rate` is new: the share of standard tasks compared while reviews are overdue.

## 0.4.0-dev

Attempt-level evidence, learned retry order, execution memory, bounded tuning, failure classes, early policy suspension and lifecycle precedence. Exported with five failing tests and no evidence of benefit.

## 0.3.0

Post-freeze remediation: affirmative noninferiority before promotion, circuit-breaker fix, atomic controller commits, durable recovery and safe benchmark resumption.

## 0.1.0

Frozen research baseline. All 100 evaluation runs are complete and all seven frozen criteria passed, in simulation.
