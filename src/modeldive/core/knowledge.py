"""The knowledge layer: plain-language explanations of everything ModelDive shows.

Each feature, result, chart, format and tool has an :class:`Entry` that says what
it is, how to read it and why it matters. Entries are data, registered like any
other capability, so a plugin that adds an analysis can explain it too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

KINDS = ("feature", "metric", "chart", "concept", "format", "tool", "architecture", "technique")


@dataclass(frozen=True)
class Reading:
    """What a value means when it is below ``below`` (``None`` = everything else)."""

    below: float | None
    text: str


@dataclass(frozen=True)
class Entry:
    id: str  # "<kind>.<name>", e.g. "metric.stable_rank"
    title: str
    what: str  # one or two sentences: what this is
    meaning: str = ""  # how to read it
    why: str = ""  # why it is useful
    how: str = ""  # how it is computed or how it works
    # Interpretations of a numeric value, in ascending order of ``below``.
    readings: tuple[Reading, ...] = ()
    related: tuple[str, ...] = ()
    links: tuple[tuple[str, str], ...] = ()  # (label, url): papers and documentation
    # For techniques: the part of a model it concerns ("Attention", "Normalisation", ...).
    group: str = ""

    @property
    def kind(self) -> str:
        return self.id.split(".", 1)[0]

    def read(self, value: float) -> str | None:
        """The interpretation that applies to ``value``, if any."""
        for reading in self.readings:
            if reading.below is None or value < reading.below:
                return reading.text
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "what": self.what,
            "meaning": self.meaning,
            "why": self.why,
            "how": self.how,
            "readings": [{"below": r.below, "text": r.text} for r in self.readings],
            "related": list(self.related),
            "links": [{"label": label, "url": url} for label, url in self.links],
            "group": self.group,
        }
