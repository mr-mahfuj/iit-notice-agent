# Evaluation summary

## Metrics

| Metric | Value |
|---|---|
| pass@3 | 0.700 |
| pass^3 | 0.650 |
| Per-trial pass rate | 0.683 (41/60) |
| Median elapsed | 36274 ms |
| p95 elapsed | 42570 ms |
| Avg model steps / retries | 2.88 / 0.0 |
| Tokens (input / output) | 278739 / 6745 (attempts with usage: 60) |
| Cost (USD) | n/a (no prices configured; local model) |

## Terminal statuses

- completed: 60

## Common failure reasons

- wrong_date: 7
- answer_missing_text: 6
- unexpected_date: 6

## Pass rate by task kind

- absent_deadline: 0.333
- conflicting_notices: 0.0
- current_date: 0.333
- direct_lookup: 0.667
- list_by_topic: 1.0
- missing_notice: 0.0
- multiple_dates: 1.0
- search_topic: 1.0

## Per task

| Task | Kind | Passed trials |
|---|---|---|
| T01 | direct_lookup | 3/3 |
| T02 | direct_lookup | 0/3 |
| T03 | direct_lookup | 3/3 |
| T04 | missing_notice | 0/3 |
| T05 | multiple_dates | 3/3 |
| T06 | multiple_dates | 3/3 |
| T07 | current_date | 0/3 |
| T08 | current_date | 2/3 |
| T09 | search_topic | 3/3 |
| T10 | multiple_dates | 3/3 |
| T11 | conflicting_notices | 0/3 |
| T12 | list_by_topic | 3/3 |
| T13 | absent_deadline | 0/3 |
| T14 | absent_deadline | 0/3 |
| T15 | absent_deadline | 3/3 |
| T16 | multiple_dates | 3/3 |
| T17 | search_topic | 3/3 |
| T18 | search_topic | 3/3 |
| T19 | search_topic | 3/3 |
| T20 | search_topic | 3/3 |

## Reproducibility

```json
{
  "model": "qwen2.5:3b",
  "ollama_host": "http://localhost:11434",
  "temperature": 0.3,
  "seed": null,
  "num_ctx": 8192,
  "max_steps": 8,
  "max_retries": 2,
  "trials_per_task": 3,
  "corpus_version": "iit-notices-2026-12-01",
  "corpus_sha256": "fadebc44b8cff175629217ea3806b65b2ada0e2ee367c06929184467e10ba4af",
  "system_prompt_sha256": "221eb249d0a203bf3c1ee64da6296d501a0d156d7c56ef386f310b12f799da43",
  "fixture_now": [
    "2026-12-01T10:00:00+06:00"
  ],
  "python": "3.10.12",
  "finished_utc": "2026-12-01T11:09:37+00:00"
}
```
