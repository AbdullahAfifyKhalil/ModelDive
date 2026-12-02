import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modeldive.core import Entry, Reading, default_registry
from modeldive.core.knowledge import KINDS
from modeldive.server.app import create_app

registry = default_registry(load_plugins=False)
entries = registry.knowledge
UI = Path(__file__).parent.parent / "ui" / "src"


def test_entries_are_well_formed():
    assert len(entries) > 40
    for entry in entries.values():
        assert re.fullmatch(r"[a-z]+\.[a-z0-9_]+", entry.id), entry.id
        assert entry.kind in KINDS, entry.id
        # Every entry must answer the three questions a newcomer has.
        assert entry.title and entry.what and entry.meaning and entry.why, entry.id
        for text in (entry.what, entry.meaning, entry.why, entry.how):
            assert "  " not in text and text == text.strip(), entry.id
        for _, url in entry.links:
            assert url.startswith("https://"), entry.id


def test_related_entries_exist():
    for entry in entries.values():
        for other in entry.related:
            assert other in entries, f"{entry.id} -> {other}"
            assert other != entry.id


def test_readings_cover_every_value_in_order():
    for entry in entries.values():
        if not entry.readings:
            continue
        bounds = [r.below for r in entry.readings]
        assert bounds[-1] is None, f"{entry.id} has no catch-all reading"
        assert None not in bounds[:-1] and bounds[:-1] == sorted(bounds[:-1]), entry.id


def test_reading_boundaries():
    entry = Entry(
        "metric.x", "X", "w", readings=(Reading(2, "low"), Reading(6, "mid"), Reading(None, "high"))
    )
    assert [entry.read(v) for v in (-1, 1.99, 2, 5.99, 6, 1e9)] == [
        "low",
        "low",
        "mid",
        "mid",
        "high",
        "high",
    ]
    assert Entry("metric.y", "Y", "w").read(1) is None
    assert entries["metric.alpha"].read(4.79).startswith("Between 2 and 6")
    assert entries["metric.zeros"].read(0.0).startswith("No exact zeros")
    assert entries["metric.zeros"].read(1.0).startswith("Entirely zeros")
    assert entries["metric.bits_per_weight"].read(16).startswith("Half precision")
    assert entries["metric.relative_change"].read(0.0) == "Identical."


def test_every_capability_is_explained():
    described = registry.describe()
    for group in ("readers", "tensor_analyzers", "model_analyzers", "integrations"):
        for capability in described[group]:
            assert capability["knowledge"] in entries, f"{group}: {capability}"


@pytest.mark.skipif(not UI.is_dir(), reason="UI sources not present")
def test_every_id_the_ui_refers_to_exists():
    used = set()
    for source in UI.glob("*.tsx"):
        used |= set(re.findall(r'\bk[=:]\s*"([a-z]+\.[a-z0-9_]+)"', source.read_text(encoding="utf-8")))
    assert len(used) > 30, "the UI should explain its results"
    assert used <= set(entries), used - set(entries)


def test_knowledge_endpoint():
    app = create_app(registry, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        body = client.get("/api/knowledge").json()
    assert {e["id"] for e in body} == set(entries)
    alpha = next(e for e in body if e["id"] == "metric.alpha")
    assert alpha["kind"] == "metric" and alpha["readings"][-1]["below"] is None
    assert alpha["links"][0]["url"].startswith("https://arxiv.org")


def test_plugins_can_add_entries():
    fresh = default_registry(load_plugins=False)
    fresh.add_knowledge(Entry("metric.custom", "Custom", "A plugin's metric.", "Read it.", "Because."))
    assert fresh.knowledge["metric.custom"].kind == "metric"
