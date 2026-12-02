"""Writing a run's evidence: JSON, JSON lines, CSV and one self-contained HTML page.

The HTML needs nothing but the file itself: no network, no scripts from
elsewhere. Every name and label that came from a checkpoint is escaped.
"""

from __future__ import annotations

import csv
import io
import json
import os
from html import escape
from pathlib import Path
from typing import Any

from .schemas import Evidence, dumps

BOUNDARY = ("This report is the result of static analysis of stored weights. The model was not instantiated or run: "
            "no prompts, activations, outputs or gradients were used, and no behavioural evaluation was performed.")  # fmt: skip


def _write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_all(out: Path, manifest: dict[str, Any], inventory: dict[str, Any], metrics: list[Evidence],
              unsupported: list[dict[str, Any]], usage: dict[str, Any]) -> None:  # fmt: skip
    hypotheses = [{"component_id": e.component_id, "metric_name": e.metric_name, **h.model_dump(mode="json")}
                  for e in metrics for h in e.hypotheses]  # fmt: skip
    declined = unsupported + [{"component_id": e.component_id, "analysis": e.metric_name, "status": e.status.value, "reason": e.explanation}
                              for e in metrics if e.status.value in ("unsupported", "resource_limit", "invalid", "undefined")]  # fmt: skip
    _write(out / "manifest.json", dumps(manifest, indent=2))
    _write(out / "tensor_inventory.json", dumps(inventory, indent=2))
    _write(out / "metrics.jsonl", "".join(e.to_json() + "\n" for e in metrics))
    _write(out / "hypotheses.jsonl", "".join(dumps(h) + "\n" for h in hypotheses))
    _write(out / "unsupported.jsonl", "".join(dumps(d) + "\n" for d in declined))
    _write(out / "resource_usage.json", dumps(usage, indent=2))
    _write(out / "tensor_statistics.csv", _statistics_csv(metrics))
    _write(out / "report.html", html(manifest, inventory, metrics, hypotheses, declined, usage))


def _statistics_csv(metrics: list[Evidence]) -> str:
    buffer = io.StringIO()
    columns = ["count", "mean", "variance", "min", "max", "frobenius_norm", "exact_zero_fraction", "nan", "positive_infinity", "negative_infinity"]  # fmt: skip
    writer = csv.writer(buffer)
    writer.writerow(["tensor", "status", *columns])
    for e in metrics:
        if e.metric_name == "streaming_statistics":
            writer.writerow(
                [
                    e.component_id,
                    e.status.value,
                    *["" if e.value.get(c) is None else e.value[c] for c in columns],
                ]
            )
    return buffer.getvalue()


def load(out: Path) -> dict[str, Any]:
    """A finished run read back from its directory, for reporting."""

    def lines(name: str) -> list[dict[str, Any]]:
        file = out / name
        return (
            [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if file.is_file()
            else []
        )

    def one(name: str) -> dict[str, Any]:
        file = out / name
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}

    return {"manifest": one("manifest.json"), "inventory": one("tensor_inventory.json"), "metrics": lines("metrics.jsonl"),
            "hypotheses": lines("hypotheses.jsonl"), "unsupported": lines("unsupported.jsonl"), "usage": one("resource_usage.json")}  # fmt: skip


def _number(value: Any) -> str:
    if value is None:
        return "<span class=muted>n/a</span>"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, int):
        return f"{value:,}"
    return escape(str(value))


def _spark(values: list[float]) -> str:
    """A small inline chart of leading singular values, largest first."""
    if not values or max(values) <= 0:
        return ""
    width, height, top = 120, 24, max(values)
    points = " ".join(
        f"{i * width / max(len(values) - 1, 1):.1f},{height - v / top * height:.1f}"
        for i, v in enumerate(values)
    )
    return f'<svg width="{width}" height="{height}" role="img" aria-label="leading singular values"><polyline fill="none" stroke="#2a78d6" stroke-width="2" points="{points}"/></svg>'  # fmt: skip


def html(manifest: dict[str, Any], inventory: dict[str, Any], metrics: list[Any], hypotheses: list[dict[str, Any]],
         declined: list[dict[str, Any]], usage: dict[str, Any]) -> str:  # fmt: skip
    rows = [m.model_dump(mode="json") if isinstance(m, Evidence) else m for m in metrics]
    scope, adapter = manifest.get("scope", {}), manifest.get("adapter", {})
    body = []
    for m in rows:
        value = m.get("value") or {}
        summary, chart = "", ""
        if m["metric_name"] == "streaming_statistics":
            summary = f"mean {_number(value.get('mean'))}, variance {_number(value.get('variance'))}, Frobenius norm {_number(value.get('frobenius_norm'))}, zeros {_number(value.get('exact_zero_fraction'))}"  # fmt: skip
        elif m["metric_name"] in ("spectral_summary", "spectrum"):
            summary = (f"largest singular value {_number(value.get('sigma_max'))}, stable rank {_number(value.get('stable_rank'))}, "
                       f"effective rank {_number(value.get('energy_effective_rank'))}, energy captured {_number(value.get('captured_energy_fraction'))}")  # fmt: skip
            chart = _spark(value.get("leading_singular_values") or [])
        elif "per_source" in value:
            first = value["per_source"][0]
            summary = f"{len(value['per_source'])} source tokens; first: margin {_number(first.get('diagonal_margin'))}"
        elif m["metric_name"] == "composition_ratio":
            summary = f"{len(value.get('edges', []))} pairs of {value.get('coverage', {}).get('pairs_possible')} possible"
        elif m["metric_name"] == "template_match":
            summary = (
                ", ".join(f["template"] for f in value.get("fits", []) if f.get("matches"))
                or "no template within tolerance"
            )
        notes = "; ".join(m.get("assumptions") or [])
        omitted = "; ".join(m.get("omitted_operations") or [])
        body.append(
            f'<tr data-level="{escape(m["evidence_level"])}" data-status="{escape(m["status"])}" data-metric="{escape(m["metric_name"])}">'
            f"<td><code>{escape(m['component_id'])}</code></td><td>{escape(m['metric_name'])}</td>"
            f"<td><span class='tag {escape(m['status'])}'>{escape(m['status'])}</span></td><td>{escape(m['evidence_level'])}</td>"
            f"<td>{summary} {chart}<div class=muted>{escape(m.get('scope') or '')}</div>"
            + (f"<div class=muted>Assumes: {escape(notes)}</div>" if notes else "")
            + (f"<div class=muted>Left out: {escape(omitted)}</div>" if omitted else "")
            + (f"<div class=muted>{escape(m.get('explanation') or '')}</div>" if m.get("explanation") else "")
            + "</td></tr>"
        )  # fmt: skip
    hypothesis_rows = "".join(
        f"<tr><td><code>{escape(h['component_id'])}</code></td><td>{escape(h['label'])}</td><td>{escape(h['rule_id'])}</td>"
        f"<td>{escape(h.get('statement') or '')}<div class=muted>Applies to: {escape(h.get('applicability') or 'n/a')}. "
        f"Against: {escape('; '.join(h.get('counterevidence') or []) or 'none recorded')}.</div></td></tr>"
        for h in hypotheses
    )  # fmt: skip
    declined_rows = "".join(
        f"<tr><td><code>{escape(str(d.get('component_id')))}</code></td><td>{escape(str(d.get('analysis') or ''))}</td>"
        f"<td>{escape(str(d.get('status')))}</td><td>{escape(str(d.get('reason') or ''))}</td></tr>" for d in declined
    )  # fmt: skip
    levels = sorted({m["evidence_level"] for m in rows})
    statuses = sorted({m["status"] for m in rows})
    names = sorted({m["metric_name"] for m in rows})

    def options(values: list[str]) -> str:
        return "<option value=''>all</option>" + "".join(f"<option>{escape(v)}</option>" for v in values)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>llm-diving static report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px;color:#1a1a19;background:#fcfcfb}}
h1{{font-size:20px}}h2{{font-size:16px;margin-top:28px}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid #e1e0d9;vertical-align:top}}
th{{font-weight:500;color:#52514e;font-size:12px}}code{{font-size:12px;word-break:break-all}}
.muted{{color:#6b6a66;font-size:12px}}.note{{background:#f0efea;padding:12px 14px;border-radius:6px}}
.tag{{padding:1px 6px;border-radius:4px;background:#e1e0d9;font-size:12px}}.tag.ok{{background:#d6ecd9}}
.tag.unsupported,.tag.resource_limit,.tag.invalid{{background:#f6dcc8}}.tiles{{display:flex;flex-wrap:wrap;gap:24px}}
.tiles div b{{display:block;font-size:18px}}select{{margin-right:12px}}
@media (prefers-color-scheme: dark){{body{{background:#1a1a19;color:#e9e8e3}}th,td{{border-color:#383835}}.note{{background:#262624}}
.muted{{color:#a09f99}}th{{color:#c3c2b7}}.tag{{background:#383835}}.tag.ok{{background:#234a2c}}
.tag.unsupported,.tag.resource_limit,.tag.invalid{{background:#5a3a22}}}}
</style></head><body>
<h1>Static weight analysis</h1>
<p class="note">{escape(BOUNDARY)} Labels in this report are research hypotheses with their assumptions beside them. They are not
probabilities, and nothing here measures intelligence, knowledge, or whether a component can be removed.</p>
<div class="tiles">
<div><b>{escape(Path(str(manifest.get("model_path", ""))).name)}</b>checkpoint</div>
<div><b>{_number(inventory.get("tensor_count"))}</b>tensors stored</div>
<div><b>{_number(inventory.get("payload_bytes"))}</b>payload bytes</div>
<div><b>{_number(inventory.get("file_bytes"))}</b>file bytes</div>
<div><b>{escape(", ".join(inventory.get("dtypes", [])))}</b>stored dtypes</div>
<div><b>{_number(scope.get("tensors_selected"))}</b>tensors selected</div>
<div><b>{_number(scope.get("parameters_analysed"))} of {_number(scope.get("parameters_stored"))}</b>parameters analysed</div>
<div><b>{_number(scope.get("tensors_read_in_part"))}</b>tensors read in part (head blocks)</div>
<div><b>{_number(scope.get("not_selected"))}</b>tensors not selected</div>
</div>
<p class="muted">Fingerprint: <code>{escape(str(manifest.get("model_fingerprint")))}</code> ({escape(str(manifest.get("fingerprint_strength")))}).
Adapter: <b>{escape(str(adapter.get("adapter")))}</b>, revision {escape(str(adapter.get("revision")))}.
Verified: {escape("; ".join(adapter.get("verified") or []) or "nothing beyond tensor headers")}.
Not modelled: {escape("; ".join(adapter.get("unsupported") or []) or "nothing flagged")}.</p>
<p class="muted">Resources: {_number(usage.get("disk_passes_used"))} passes over tensor data in the last unit of work (cap {_number(usage.get("disk_pass_cap"))} each),
sampled peak resident memory {_number(usage.get("peak_resident_bytes_sampled"))} bytes against a working-set budget of {_number(usage.get("memory_budget_bytes"))},
{_number(usage.get("wall_seconds"))} seconds, {_number(usage.get("cache_hits"))} results reused from cache. {escape(str(usage.get("resident_note") or ""))}</p>

<h2>Hypotheses ({len(hypotheses)})</h2>
{"<table><tr><th>Component</th><th>Label</th><th>Rule</th><th>Statement, applicability and counterevidence</th></tr>" + hypothesis_rows + "</table>" if hypotheses else "<p class=muted>None. An empty set is a valid outcome: nothing analysed met a rule.</p>"}

<h2>Measurements ({len(rows)})</h2>
<p>Evidence level <select id="level">{options(levels)}</select> Status <select id="status">{options(statuses)}</select>
Metric <select id="metric">{options(names)}</select> Component <input id="component" placeholder="contains"></p>
<table id="metrics"><tr><th>Component</th><th>Metric</th><th>Status</th><th>Evidence level</th><th>Result, scope and assumptions</th></tr>
{"".join(body)}</table>

<h2>Not analysed, and why ({len(declined)})</h2>
{"<table><tr><th>Component</th><th>Analysis</th><th>Status</th><th>Reason</th></tr>" + declined_rows + "</table>" if declined else "<p class=muted>Nothing selected was declined.</p>"}
<p class="muted">Components that were not selected are not listed here and were not examined: {_number(scope.get("not_selected"))} tensors.
Results cover the selection only and are not a map of the model.</p>
<script>
const f=()=>{{const l=level.value,s=status.value,m=metric.value,c=component.value.toLowerCase();
document.querySelectorAll('#metrics tr[data-level]').forEach(r=>{{r.hidden=(l&&r.dataset.level!==l)||(s&&r.dataset.status!==s)||(m&&r.dataset.metric!==m)||(c&&!r.cells[0].textContent.toLowerCase().includes(c))}})}};
for(const id of ['level','status','metric','component'])document.getElementById(id).addEventListener('input',f);
</script></body></html>"""
