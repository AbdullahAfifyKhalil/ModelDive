"""Built-in knowledge entries: one for everything the app shows."""

from __future__ import annotations

from ..core.registry import Registry
from . import architectures, basics, probing, techniques, weights


def register(registry: Registry) -> None:
    for module in (basics, weights, probing, techniques, architectures):
        registry.add_knowledge(*module.ENTRIES)
