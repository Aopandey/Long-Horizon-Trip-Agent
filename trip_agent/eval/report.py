"""Summary tables written to disk: one CSV row per run, one per group, and paired comparisons."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from trip_agent.eval.stats import compare_variants, summarize

COMPARED_METRICS = ("valid", "fraction_satisfied", "false_reliance_items", "harmful_false_facts")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict], folder: Path) -> list[dict]:
    """Write runs.csv, summary.csv and comparisons.json into folder; return the summary rows."""
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "runs.csv", rows)
    summary = summarize(rows)
    write_csv(folder / "summary.csv", summary)
    comparisons = {m: compare_variants(rows, metric=m) for m in COMPARED_METRICS}
    (folder / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    return summary
