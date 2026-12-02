"""The experiment journal: every run appends what was done and what came out, so nothing is lost."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

HERE = Path(__file__).parent.parent
JOURNAL = HERE / "JOURNAL.md"
RESULTS = HERE / "results" / "stage2"


def record(experiment: str, title: str, setup: dict, results: dict, notes: str = "") -> Path:
    """Save the full results as JSON and append a dated entry to the journal."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    file = RESULTS / f"{experiment}.json"
    file.write_text(
        json.dumps(
            {"experiment": experiment, "title": title, "recorded": stamp, "setup": setup, "results": results},
            indent=1,
        )
    )
    lines = [
        f"\n## {experiment}: {title}",
        f"\nRecorded {stamp}. Full results: `results/stage2/{experiment}.json`.\n",
        "**Setup**\n",
    ]
    lines += [f"- {key}: {value}" for key, value in setup.items()]
    if notes:
        lines += ["", notes.strip()]
    with JOURNAL.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return file


def table(rows: list[dict], columns: list[str]) -> str:
    """A Markdown table of the given columns."""

    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)

    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join(cell(row.get(c, "")) for c in columns) + " |" for row in rows]
    return "\n".join(out)
