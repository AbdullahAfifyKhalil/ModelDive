"""Where readers, analyzers and integrations are registered and looked up."""

from __future__ import annotations

import struct
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from .analysis import Integration, ModelAnalyzer, TensorAnalyzer
from .knowledge import Entry
from .source import ModelSource, Reader
from .types import ModelDiveError

PLUGIN_GROUP = "modeldive.plugins"


class Registry:
    def __init__(self) -> None:
        self.readers: list[Reader] = []
        self.tensor_analyzers: dict[str, TensorAnalyzer] = {}
        self.model_analyzers: dict[str, ModelAnalyzer] = {}
        self.integrations: dict[str, Integration] = {}
        self.knowledge: dict[str, Entry] = {}

    def add_reader(self, reader: Reader) -> None:
        self.readers.append(reader)

    def add_tensor_analyzer(self, analyzer: TensorAnalyzer) -> None:
        self.tensor_analyzers[analyzer.id] = analyzer

    def add_model_analyzer(self, analyzer: ModelAnalyzer) -> None:
        self.model_analyzers[analyzer.id] = analyzer

    def add_integration(self, integration: Integration) -> None:
        self.integrations[integration.id] = integration

    def add_knowledge(self, *entries: Entry) -> None:
        for entry in entries:
            self.knowledge[entry.id] = entry

    def reader_for(self, path: Path) -> Reader | None:
        return next((r for r in self.readers if r.matches(path)), None)

    def open(self, path: str | Path) -> ModelSource:
        path = Path(path).expanduser()
        if not path.exists():
            raise ModelDiveError(f"Path does not exist: {path}")
        reader = self.reader_for(path)
        if reader is None:
            known = ", ".join(sorted({e for r in self.readers for e in r.extensions}))
            raise ModelDiveError(
                f"Unrecognised model format: {path.name}. Supported files: {known}, "
                "or a folder containing them."
            )
        status = reader.available()
        if not status.ok:
            raise ModelDiveError(status.hint or f"{reader.title} support is unavailable")
        try:
            return reader.open(path.resolve())
        except ModelDiveError:
            raise
        except (OSError, ValueError, KeyError, IndexError, struct.error) as exc:
            # A truncated or malformed file, rather than a bug worth a traceback.
            raise ModelDiveError(f"Could not read {path.name}: {exc}") from exc

    def describe(self) -> dict[str, Any]:
        return {
            "readers": [
                {
                    "format": r.format,
                    "title": r.title,
                    "extensions": list(r.extensions),
                    "knowledge": r.knowledge,
                    "available": r.available().to_dict(),
                }
                for r in self.readers
            ],
            "tensor_analyzers": [a.describe() for a in self.tensor_analyzers.values()],
            "model_analyzers": [a.describe() for a in self.model_analyzers.values()],
            "integrations": [i.describe() for i in self.integrations.values()],
        }

    def shutdown(self) -> None:
        for integration in self.integrations.values():
            integration.shutdown()


def default_registry(load_plugins: bool = True) -> Registry:
    """Build a registry with the built-ins, then let installed plugins extend it."""
    from .. import analyzers, integrations, knowledge, readers

    registry = Registry()
    readers.register(registry)
    analyzers.register(registry)
    integrations.register(registry)
    knowledge.register(registry)
    if load_plugins:
        for entry in entry_points(group=PLUGIN_GROUP):
            entry.load()(registry)
    return registry
