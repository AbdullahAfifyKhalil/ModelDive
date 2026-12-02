"""Plain data types shared by readers, analyzers and the API."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any


class ModelDiveError(Exception):
    """An error that is safe to show to the user as-is."""


@dataclass(frozen=True)
class TensorInfo:
    """Description of one stored tensor. Never holds the values themselves."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    # False when the values cannot be materialised (e.g. a quantisation scheme
    # with no decoder installed). ``note`` then says why.
    readable: bool = True
    note: str | None = None

    @property
    def numel(self) -> int:
        return prod(self.shape)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "numel": self.numel,
            "readable": self.readable,
            "note": self.note,
        }


@dataclass(frozen=True)
class Availability:
    """Whether an optional capability can be used in this environment."""

    ok: bool
    hint: str | None = None

    @classmethod
    def yes(cls) -> Availability:
        return cls(True)

    @classmethod
    def needs(cls, extra: str, what: str) -> Availability:
        return cls(False, f"{what} Install it with: pip install 'modeldive[{extra}]'")

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "hint": self.hint}
