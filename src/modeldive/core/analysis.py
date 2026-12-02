"""The interfaces an analysis or a third-party integration has to implement."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

from .source import ModelSource
from .types import Availability, ModelDiveError, TensorInfo


class Cancelled(ModelDiveError):
    pass


class Progress:
    """Lets a long analysis report progress and notice cancellation."""

    def __init__(
        self,
        on_update: Callable[[float, str], None] | None = None,
        on_partial: Callable[[Any], None] | None = None,
    ):
        self._on_update = on_update
        self._on_partial = on_partial
        self._cancel = threading.Event()

    def update(self, fraction: float, message: str = "") -> None:
        if self._cancel.is_set():
            raise Cancelled("Cancelled")
        if self._on_update:
            self._on_update(min(max(fraction, 0.0), 1.0), message)

    def publish(self, partial: Any) -> None:
        """Share something to show while the work goes on, such as the picture so far."""
        if self._on_partial:
            self._on_partial(partial)

    def cancel(self) -> None:
        self._cancel.set()


class _Capability(ABC):
    id: str
    title: str
    description: str = ""
    # Id of the knowledge entry that explains this capability to the user.
    knowledge: str | None = None

    def available(self) -> Availability:
        return Availability.yes()

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "knowledge": self.knowledge,
            "available": self.available().to_dict(),
        }


class TensorAnalyzer(_Capability):
    """Analyses a single tensor. Fast enough to run inside a request."""

    def applicable(self, info: TensorInfo) -> bool:
        return info.readable

    @abstractmethod
    def analyze(self, arr: np.ndarray, info: TensorInfo) -> dict[str, Any]: ...


class ModelAnalyzer(_Capability):
    """Analyses one or more whole models. Runs as a background job."""

    # How many opened models the analysis takes (0 for ones that load their own).
    arity: int = 1

    @abstractmethod
    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]: ...


class Integration(_Capability):
    """Wraps an external tool that has its own UI or lifecycle."""

    @abstractmethod
    def launch(self, source: ModelSource) -> dict[str, Any]:
        """Start the tool on a model and say how to reach it (e.g. ``{"url": ...}``)."""

    def asgi(self) -> Any | None:
        """An ASGI app serving the tool's own pages, mounted at ``/integrations/<id>``.

        These routes sit outside the authenticated API (an embedded page cannot
        send its token), so anything served here must be guarded another way,
        such as an unguessable path.
        """
        return None

    def shutdown(self) -> None:
        """Stop anything the integration started."""
