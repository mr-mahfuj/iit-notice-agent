"""Evaluation metrics. Pure functions so they are easy to test."""
from __future__ import annotations

import math
import statistics


def compute_metrics(trial_results: dict[str, list[bool]]) -> dict:
    """trial_results maps task_id -> pass/fail of each trial."""
    tasks = len(trial_results)
    total_trials = sum(len(v) for v in trial_results.values())
    successes = sum(sum(v) for v in trial_results.values())
    return {
        "tasks": tasks,
        "trials_per_task": max((len(v) for v in trial_results.values()), default=0),
        "total_trials": total_trials,
        "successful_trials": successes,
        "pass_at_k": sum(any(v) for v in trial_results.values()) / tasks if tasks else 0.0,
        "pass_hat_k": sum(bool(v) and all(v) for v in trial_results.values()) / tasks if tasks else 0.0,
        "per_trial_pass_rate": successes / total_trials if total_trials else 0.0,
    }


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")
