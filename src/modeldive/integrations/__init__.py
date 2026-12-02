"""Adapters around third-party tools. Each one is optional and reports its own availability."""

from __future__ import annotations

from ..core.registry import Registry
from .generate import Generate
from .live import LiveModel
from .model_explorer import ModelExplorerIntegration
from .netron import NetronIntegration
from .probe import TransformerProbe


def register(registry: Registry) -> None:
    registry.add_integration(NetronIntegration())
    registry.add_integration(ModelExplorerIntegration())
    registry.add_model_analyzer(TransformerProbe())
    registry.add_model_analyzer(LiveModel())
    registry.add_model_analyzer(Generate())
