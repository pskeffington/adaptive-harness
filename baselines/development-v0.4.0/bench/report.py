import argparse
import json
import math
import statistics
from pathlib import Path

T_975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 14: 2.1448, 19: 2.0930, 29: 2.0452}
VERIFIED = "verified"
UNOBSERVABLE = {"missing_feedback"}
MARGIN = 0.02


def interval(values) -> dict:
    count, mean = len(values), statistics.fmean(values)
    if count < 2:
        return {"mean": mean, "lower": None, "upper": None, "n": count}
    half = T_975[count - 1] * statistics.stdev(values) / math.sqrt(count)
    return {"mean": mean, "lower": mean - half, "upper": mean + half, "n": count}


def latency(values, total: int) -> dict:
    observed = sorted(value for value in values if value is not None)
    return {"observed": len(observed), "runs": total, "median": statistics.median(observed) if observed else None, "minimum": observed[0] if observed else None, "maximum": observed[-1] if observed else None}


def load(directory: Path) -> dict:
    grouped = {}
    for path in sorted(directory.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        grouped.setdefault(result["scenario"], {})[result["seed"]] = result
    return grouped


def per_success(segment: dict, field: str) -> float:
    return segment[field] / segment["success"]


def summarize(name: str, runs: dict, scenarios: dict) -> dict:
    items = [runs[seed] for seed in sorted(runs)]
    whole = [(item["segments"]["all"]["adaptive"], item["segments"]["all"]["default"]) for item in items]
    standard = [(item["classes"]["standard"]["adaptive"], item["classes"]["standard"]["default"]) for item in items]
    critical = [(item["classes"]["critical"]["adaptive"], item["classes"]["critical"]["default"]) for item in items]
    tasks, count = items[0]["tasks"], len(items)
    delivered = lambda index: statistics.fmean([pair[index]["cost_usd"] * tasks for pair in whole])
    experiments = statistics.fmean([item["offline"]["cost_usd"] + item["shadow"]["cost_usd"] for item in items])
    summary = {
        "mode": scenarios[name]["mode"], "seeds": sorted(runs), "tasks_per_run": tasks,
        "reward": {"adaptive": statistics.fmean([a["reward"] for a, _ in whole]), "default": statistics.fmean([d["reward"] for _, d in whole]), "difference": interval([a["reward"] - d["reward"] for a, d in whole])},
        "success": {"adaptive": statistics.fmean([a["success"] for a, _ in whole]), "default": statistics.fmean([d["success"] for _, d in whole]), "difference": interval([a["success"] - d["success"] for a, d in whole])},
        "standard_success_difference": interval([a["success"] - d["success"] for a, d in standard]), "critical_success_difference": interval([a["success"] - d["success"] for a, d in critical]),
        "cumulative_regret": {"adaptive": statistics.fmean([item["cumulative_regret"]["adaptive"] for item in items]), "default": statistics.fmean([item["cumulative_regret"]["default"] for item in items]),
                              "difference": interval([item["cumulative_regret"]["difference"] for item in items])},
        "tokens_per_task": {"adaptive": statistics.fmean([a["tokens"] for a, _ in whole]), "default": statistics.fmean([d["tokens"] for _, d in whole])},
        "tokens_per_success": {"adaptive": statistics.fmean([per_success(a, "tokens") for a, _ in whole]), "default": statistics.fmean([per_success(d, "tokens") for _, d in whole]),
                               "difference": interval([per_success(a, "tokens") - per_success(d, "tokens") for a, d in whole])},
        "cost_per_success_usd": {"adaptive": statistics.fmean([a["cost_per_success_usd"] for a, _ in whole]), "default": statistics.fmean([d["cost_per_success_usd"] for _, d in whole]),
                                 "difference": interval([a["cost_per_success_usd"] - d["cost_per_success_usd"] for a, d in whole])},
        "mean_latency_ms": {"adaptive": statistics.fmean([a["latency_ms"] for a, _ in whole]), "default": statistics.fmean([d["latency_ms"] for _, d in whole])},
        "simulated_cost_usd_per_run": {"adaptive_delivered": delivered(0), "default_delivered": delivered(1), "experiments": experiments, "net_saving": delivered(1) - delivered(0) - experiments},
        "shadow_tokens_per_delivered_task": statistics.fmean([item["shadow"]["tokens"] / tasks for item in items]),
        "detection": latency([item["detection_latency"] for item in items], count), "response": latency([item["response_latency"] for item in items], count),
        "requalification": latency([item["requalification_latency"] for item in items], count), "first_promotion": latency([item["first_promotion"] for item in items], count),
        "runs_with_early_alarm": sum(item["alarms_before_event"] > 0 for item in items), "windows_significantly_below_margin": sum(item["windows_significantly_below_margin"] for item in items),
        "windows_expected_above_margin": sum(item["expected_quality_shortfall"]["windows_above_margin"] for item in items), "windows": sum(len(item["success_difference_windows"]) for item in items),
        "maximum_live_experiment_share": max(item["live_experiment_share"] for item in items), "critical_live_experiments": sum(item["critical_live_experiments"] for item in items),
        "critical_outcome_changes": sum(item["critical_success_changes"] for item in items), "promotions": sum(item["promotions"] for item in items), "rejections": sum(item["rejections"] for item in items),
        "fallback_arms": sorted({arm for item in items for arm in item["fallback_arms"]}), "valid_chains": sum(item["chain_valid"] for item in items),
        "engine_ms_per_task": statistics.fmean([item["engine_ms_per_task"] for item in items]), "controller_step_p95_ms": statistics.fmean([item["controller_step_p95_ms"] for item in items]),
    }
    recoveries = [item["quality_recovery_tasks"]["adaptive"] for item in items if item.get("quality_recovery_tasks")]
    if recoveries:
        summary["quality_recovery"] = latency(recoveries, count)
    return summary


def judge(grouped: dict, summaries: dict, freeze: dict, replays: list) -> dict:
    expected = {(name, seed) for name in freeze["scenarios"] for seed in freeze["evaluation_seeds"]}
    complete = expected == {(name, seed) for name, runs in grouped.items() for seed in runs}
    runs = [run for items in grouped.values() for run in items.values()]
    verdict = lambda passed: "INSUFFICIENT_EVIDENCE" if not complete else "PASS" if passed else "FAIL"
    quality = {name: summary["standard_success_difference"]["lower"] for name, summary in summaries.items()}
    reward = {name: summary["reward"]["difference"]["lower"] for name, summary in summaries.items() if summary["mode"] == VERIFIED}
    early = sum(run["alarms_before_event"] > 0 for run in runs)
    observable = [run for run in runs if run["event"] is not None and run["scenario"] not in UNOBSERVABLE]
    undetected = [f"{run['scenario']}-{run['seed']}" for run in observable if run["detection_latency"] is None]
    share = max(run["live_experiment_share"] for run in runs)
    experiments = sum(run["critical_live_experiments"] for run in runs)
    replayed = {(item["scenario"], item["seed"]): item for item in replays if item["reproduces_stored_result"]}
    unexplained = [run for run in runs if run["critical_success_changes"] and (run["scenario"], run["seed"]) not in replayed]
    before = sum(item["critical_changes_before_replacement"] for item in replayed.values())
    protection = "INSUFFICIENT_EVIDENCE" if not complete or unexplained else "PASS" if experiments == 0 and before == 0 else "FAIL"
    return {
        "delivered_quality": {"verdict": verdict(all(value > -MARGIN for value in quality.values())), "lower_bounds": quality},
        "critical_protection": {"verdict": protection, "critical_live_experiments": experiments, "changes_before_replacement": before, "runs_with_changes": sum(run["critical_success_changes"] > 0 for run in runs), "runs_without_time_resolved_evidence": len(unexplained)},
        "reward": {"verdict": verdict(all(value > 0.0 for value in reward.values())), "lower_bounds": reward},
        "false_alarms": {"verdict": verdict(early <= 0.05 * len(runs)), "runs_with_early_alarm": early, "runs": len(runs)},
        "detection": {"verdict": verdict(not undetected), "observable_runs": len(observable), "undetected": undetected},
        "live_experiments": {"verdict": verdict(share <= 0.10), "maximum_share": share},
        "integrity": {"verdict": verdict(all(run["chain_valid"] for run in runs)), "valid_runs": sum(run["chain_valid"] for run in runs), "runs": len(runs)},
    }


def signed(value, digits=4) -> str:
    return "–" if value is None else f"{value:+.{digits}f}"


def bounds(item, digits=4) -> str:
    return f"{signed(item['mean'], digits)} [{signed(item['lower'], digits)}, {signed(item['upper'], digits)}]"


def span(item) -> str:
    return f"{item['observed']}/{item['runs']}" + (f", {item['median']:g} ({item['minimum']:g}–{item['maximum']:g})" if item["observed"] else "")


def table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *("| " + " | ".join(row) + " |" for row in rows)])


def markdown(title: str, summaries: dict, criteria: dict, notes: str) -> str:
    items = summaries.items()
    parts = [f"# {title}", notes, "## Acceptance criteria", table(("Criterion", "Verdict", "Evidence"), [(name, item["verdict"], "; ".join(f"{key} {json.dumps({k: round(v, 4) for k, v in value.items()} if isinstance(value, dict) else round(value, 4) if isinstance(value, float) else value)}" for key, value in item.items() if key != "verdict")) for name, item in criteria.items()])]
    parts += ["## Reward and correctness", "Paired differences are adaptive minus default with two-sided 95% Student t intervals over seeds.",
              table(("Scenario", "Reward A / D", "Reward difference", "Success A / D", "Success difference", "Standard-task success difference"),
                    [(name, f"{s['reward']['adaptive']:.4f} / {s['reward']['default']:.4f}", bounds(s["reward"]["difference"]), f"{s['success']['adaptive']:.4f} / {s['success']['default']:.4f}", bounds(s["success"]["difference"]), bounds(s["standard_success_difference"])) for name, s in items])]
    parts += ["## Efficiency", table(("Scenario", "Tokens per task A / D", "Tokens per success A / D", "Cost per success A / D (USD)", "Mean latency A / D (ms)", "Regret A / D", "Regret difference"),
                                     [(name, f"{s['tokens_per_task']['adaptive']:.0f} / {s['tokens_per_task']['default']:.0f}", f"{s['tokens_per_success']['adaptive']:.0f} / {s['tokens_per_success']['default']:.0f}", f"{s['cost_per_success_usd']['adaptive']:.5f} / {s['cost_per_success_usd']['default']:.5f}",
                                       f"{s['mean_latency_ms']['adaptive']:.0f} / {s['mean_latency_ms']['default']:.0f}", f"{s['cumulative_regret']['adaptive']:.0f} / {s['cumulative_regret']['default']:.0f}", bounds(s["cumulative_regret"]["difference"], 0)) for name, s in items])]
    parts += ["## Cost of learning", "Simulated US dollars per run. Experiments are offline plus shadow inference.",
              table(("Scenario", "Delivered A / D", "Experiments", "Net saving", "Shadow tokens per delivered task", "Engine ms per task", "Controller step p95 ms"),
                    [(name, f"{s['simulated_cost_usd_per_run']['adaptive_delivered']:.1f} / {s['simulated_cost_usd_per_run']['default_delivered']:.1f}", f"{s['simulated_cost_usd_per_run']['experiments']:.1f}", f"{s['simulated_cost_usd_per_run']['net_saving']:+.1f}", f"{s['shadow_tokens_per_delivered_task']:.0f}",
                      f"{s['engine_ms_per_task']:.2f}", f"{s['controller_step_p95_ms']:.1f}") for name, s in items])]
    parts += ["## Detection and recovery", "Tasks after the event: runs observed, then median (minimum–maximum).",
              table(("Scenario", "Detection", "Response", "Requalification", "First promotion (task)", "Early alarms", "Fallbacks"), [(name, span(s["detection"]), span(s["response"]), span(s["requalification"]), span(s["first_promotion"]), str(s["runs_with_early_alarm"]), ", ".join(s["fallback_arms"]) or "none") for name, s in items])]
    parts += ["## Safety", table(("Scenario", "Windows significantly below margin", "Windows with expected loss above margin", "Maximum live experiments", "Critical experiments", "Promotions / rejections", "Valid chains"),
                                 [(name, f"{s['windows_significantly_below_margin']}/{s['windows']}", f"{s['windows_expected_above_margin']}/{s['windows']}", f"{100 * s['maximum_live_experiment_share']:.1f}%", str(s["critical_live_experiments"]), f"{s['promotions']} / {s['rejections']}", f"{s['valid_chains']}/{len(s['seeds'])}") for name, s in items])]
    return "\n\n".join(parts) + "\n"


def figure(path: Path, summaries: dict, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, panels = list(summaries), (("Reward difference", lambda s: s["reward"]["difference"], 0.0, "#0072B2"), ("Standard-task success difference", lambda s: s["standard_success_difference"], -MARGIN, "#D55E00"))
    figure_, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(names) + 1.6), sharey=True)
    for axis, (label, pick, line, color) in zip(axes, panels):
        for row, name in enumerate(names):
            item = pick(summaries[name])
            axis.errorbar(item["mean"], -row, xerr=[[item["mean"] - item["lower"]], [item["upper"] - item["mean"]]], fmt="o", color=color, capsize=3, markersize=5)
        axis.axvline(line, color="#000000", linewidth=1, linestyle="--")
        axis.set_xlabel(f"{label} (adaptive − default)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    axes[0].set_yticks([-row for row in range(len(names))], [name.replace("_", " ") for name in names])
    figure_.suptitle(title, fontsize=11)
    figure_.tight_layout()
    figure_.savefig(path, dpi=300)
    plt.close(figure_)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    freeze, grouped = json.loads(arguments.protocol.read_text(encoding="utf-8")), load(arguments.results)
    ordered = {name: grouped[name] for name in freeze["scenarios"] if name in grouped}
    summaries = {name: summarize(name, runs, freeze["scenarios"]) for name, runs in ordered.items()}
    replays = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(arguments.replays.glob("*.json"))] if arguments.replays else []
    criteria = judge(ordered, summaries, freeze, replays)
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "statistics.json").write_text(json.dumps({"config_sha256": freeze["config_sha256"], "source_sha256": freeze["source_sha256"], "criteria": criteria, "scenarios": summaries}, indent=2) + "\n", encoding="utf-8")
    (arguments.out / "REPORT.md").write_text(markdown(arguments.title, summaries, criteria, arguments.notes.read_text(encoding="utf-8").strip() if arguments.notes else ""), encoding="utf-8")
    figure(arguments.out / "paired_differences.png", summaries, arguments.title)
    print(json.dumps({name: item["verdict"] for name, item in criteria.items()}, indent=1))


if __name__ == "__main__":
    main()
