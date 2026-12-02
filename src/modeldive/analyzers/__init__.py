"""Built-in analyses that work from the weights alone."""

from __future__ import annotations

from ..core.registry import Registry
from .experts import ExpertComparison
from .lab_run import LabRun
from .preview import PreviewAnalyzer
from .projection import Projection
from .scan import CheckpointDiff, HealthScan
from .spectral import SpectralAnalyzer
from .stats import StatsAnalyzer


def register(registry: Registry) -> None:
    for analyzer in (StatsAnalyzer(), PreviewAnalyzer(), SpectralAnalyzer()):
        registry.add_tensor_analyzer(analyzer)
    for analyzer in (HealthScan(), CheckpointDiff(), Projection(), ExpertComparison(), LabRun()):
        registry.add_model_analyzer(analyzer)
