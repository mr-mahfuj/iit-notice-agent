"""Run every task several times on the local model, grade each trial and write a summary.

    python evaluate.py

Output (results/eval_<timestamp>/): runs.jsonl (one record per trial), summary.json, summary.md, system_prompt.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from config import Settings, configure_logging, load_settings
from corpus import load_corpus
from graders import grade
from llm import ModelError, OllamaClient
from loop import run_agent
from metrics import compute_metrics, median, percentile
from prompts import build_system_prompt
from records import append_record, build_record, new_run_id
from tools import build_registry


def run_trial(task: dict, trial: int, model, settings: Settings, system_prompt: str) -> dict:
    # A fresh registry per trial resets every fixture: corpus copy and the clock.
    registry = build_registry(settings.notices_path, settings.timezone, task["fixture"]["now"])
    result = run_agent(task["prompt"], model, registry, settings.max_steps, settings.max_retries, system_prompt)
    passed, reason = grade(task, result)
    return build_record(
        task["id"], new_run_id(), result, settings.input_price_per_mtok, settings.output_price_per_mtok,
        trial=trial, model=settings.model_name, verdict={"passed": passed, "reason": reason},
    )


def summarize(records: list[dict], tasks: list[dict], meta: dict) -> dict:
    by_task = {t["id"]: [] for t in tasks}
    for record in records:
        by_task[record["task_id"]].append(record["verdict"]["passed"])
    wall = [r["wall_clock_ms"] for r in records]
    failures = Counter(r["verdict"]["reason"].split(":")[0] for r in records if not r["verdict"]["passed"])
    known = [r for r in records if r["tokens"]["input"] is not None]
    costs = [r["cost"] for r in records if r["cost"] is not None]
    kinds: dict[str, list[bool]] = {}
    kind_of = {t["id"]: t["kind"] for t in tasks}
    for record in records:
        kinds.setdefault(kind_of[record["task_id"]], []).append(record["verdict"]["passed"])
    return {
        "metrics": compute_metrics(by_task),
        "per_task": {tid: {"kind": kind_of[tid], "passes": sum(v), "trials": len(v)} for tid, v in by_task.items()},
        "per_kind_pass_rate": {k: round(sum(v) / len(v), 3) for k, v in sorted(kinds.items())},
        "status_counts": dict(Counter(r["status"] for r in records)),
        "failure_reasons": dict(failures.most_common()),
        "elapsed_ms": {"median": median(wall), "p95": percentile(wall, 95)},
        "avg_steps": round(sum(r["steps"] for r in records) / len(records), 2) if records else None,
        "avg_retries": round(sum(r.get("retries", 0) for r in records) / len(records), 2) if records else None,
        "tokens": {
            "attempts_with_usage": len(known),
            "input": sum(r["tokens"]["input"] for r in known) if known else None,
            "output": sum(r["tokens"]["output"] for r in known) if known else None,
        },
        "cost_usd": round(sum(costs), 6) if costs else None,
        "reproducibility": meta,
    }


def render_markdown(summary: dict) -> str:
    m, e, t = summary["metrics"], summary["elapsed_ms"], summary["tokens"]
    k = m["trials_per_task"]
    lines = [
        "# Evaluation summary", "",
        "## Metrics", "",
        "| Metric | Value |", "|---|---|",
        f"| pass@{k} | {m['pass_at_k']:.3f} |",
        f"| pass^{k} | {m['pass_hat_k']:.3f} |",
        f"| Per-trial pass rate | {m['per_trial_pass_rate']:.3f} ({m['successful_trials']}/{m['total_trials']}) |",
        f"| Median elapsed | {e['median']:.0f} ms |",
        f"| p95 elapsed | {e['p95']:.0f} ms |",
        f"| Avg model steps / retries | {summary['avg_steps']} / {summary['avg_retries']} |",
        f"| Tokens (input / output) | {t['input']} / {t['output']} (attempts with usage: {t['attempts_with_usage']}) |",
        f"| Cost (USD) | {summary['cost_usd'] if summary['cost_usd'] is not None else 'n/a (no prices configured; local model)'} |",
        "", "## Terminal statuses", "",
    ]
    lines += [f"- {k_}: {v}" for k_, v in summary["status_counts"].items()]
    lines += ["", "## Common failure reasons", ""]
    lines += [f"- {k_}: {v}" for k_, v in summary["failure_reasons"].items()] or ["- none"]
    lines += ["", "## Pass rate by task kind", ""]
    lines += [f"- {k_}: {v}" for k_, v in summary["per_kind_pass_rate"].items()]
    lines += ["", "## Per task", "", "| Task | Kind | Passed trials |", "|---|---|---|"]
    lines += [f"| {tid} | {v['kind']} | {v['passes']}/{v['trials']} |" for tid, v in summary["per_task"].items()]
    lines += ["", "## Reproducibility", "", "```json", json.dumps(summary["reproducibility"], indent=2), "```", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the notice agent on the local model.")
    parser.add_argument("--trials", type=int, help="trials per task (default: TRIALS in .env, 3)")
    parser.add_argument("--out", help="output directory (default: results/eval_<timestamp>)")
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.results_dir)
    trials = args.trials or settings.trials
    tasks = json.loads(settings.tasks_path.read_text(encoding="utf-8"))["tasks"]
    corpus = load_corpus(settings.notices_path)
    out_dir = Path(args.out) if args.out else settings.results_dir / f"eval_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = OllamaClient(settings.ollama_host, settings.model_name, settings.temperature,
                         settings.num_ctx, settings.seed, settings.model_timeout_s)
    try:
        model.check()
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    system_prompt = build_system_prompt(build_registry(settings.notices_path, settings.timezone))
    (out_dir / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
    runs_path = out_dir / "runs.jsonl"

    records = []
    total = len(tasks) * trials
    for task in tasks:
        for trial in range(1, trials + 1):
            record = run_trial(task, trial, model, settings, system_prompt)
            append_record(runs_path, record)  # written immediately so a crash keeps earlier results
            records.append(record)
            mark = "PASS" if record["verdict"]["passed"] else "FAIL"
            print(f"[{len(records):>3}/{total}] {task['id']} trial {trial} {mark} "
                  f"({record['status']}, {record['steps']} steps, {record['wall_clock_ms']} ms) {record['verdict']['reason']}")

    meta = {
        "model": settings.model_name,
        "ollama_host": settings.ollama_host,
        "temperature": settings.temperature,
        "seed": settings.seed,
        "num_ctx": settings.num_ctx,
        "max_steps": settings.max_steps,
        "max_retries": settings.max_retries,
        "trials_per_task": trials,
        "corpus_version": corpus.version,
        "corpus_sha256": corpus.sha256,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "fixture_now": sorted({t["fixture"]["now"] for t in tasks}),
        "python": platform.python_version(),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary = summarize(records, tasks, meta)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")

    m = summary["metrics"]
    print(f"\npass@{trials}={m['pass_at_k']:.3f}  pass^{trials}={m['pass_hat_k']:.3f}  "
          f"per-trial={m['per_trial_pass_rate']:.3f}\nResults written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
