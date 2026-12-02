"""Optional accelerated matrix products.

The default backend is NumPy on the CPU. A GPU backend can be chosen
explicitly; it is used only for plain matrix products of weight blocks with
probe matrices. PyTorch is imported here, and nowhere else in the laboratory,
purely as a linear-algebra library: no module, model, autograd or loading
function of it is touched. If the requested device is missing, the CPU is used
and the reason is recorded.

GPU products are done in float32 (the Apple GPU has no float64), so results
computed with one carry that in their record.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import numpy as np

_state: dict[str, Any] = {
    "name": "cpu",
    "device": None,
    "note": "NumPy on the CPU, float64 products",
    "torch": None,
}
_MIN_ELEMENTS = 1 << 20  # smaller products are quicker on the CPU than the round trip to a device


def capabilities() -> dict[str, Any]:
    """Which backends exist here. Imports PyTorch only if it is installed, and only to ask what devices it sees."""
    found = {"cpu": True, "mps": False, "cuda": False, "torch_installed": find_spec("torch") is not None}
    if found["torch_installed"]:
        import torch

        found["mps"] = bool(torch.backends.mps.is_available())
        found["cuda"] = bool(torch.cuda.is_available())
    return found


def use(name: str = "cpu") -> dict[str, Any]:
    """Select a backend: ``cpu``, ``mps``, ``cuda`` or ``auto``. Falls back to the CPU, saying why."""
    wanted = name.lower()
    if wanted not in ("cpu", "mps", "cuda", "auto"):
        raise ValueError(f"unknown backend {name!r}")
    _state.update(name="cpu", device=None, torch=None, note="NumPy on the CPU, float64 products")
    if wanted == "cpu":
        return describe()
    found = capabilities()
    choice = (
        next((d for d in ("cuda", "mps") if found[d]), None)
        if wanted == "auto"
        else (wanted if found[wanted] else None)
    )
    if choice is None:
        _state["note"] = (
            f"{wanted} was requested but is not available here"
            + ("" if found["torch_installed"] else " (PyTorch is not installed)")
            + "; NumPy on the CPU is used"
        )
        return describe()
    import torch

    _state.update(name=choice, device=torch.device(choice), torch=torch,
                  note=f"matrix products on {choice} in float32; everything else in NumPy float64")  # fmt: skip
    return describe()


def describe() -> dict[str, Any]:
    return {
        "backend": _state["name"],
        "note": _state["note"],
        "product_dtype": "float64" if _state["name"] == "cpu" else "float32",
    }


def matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``left @ right`` as float64, on the selected backend."""
    torch = _state["torch"]
    if torch is None or left.size * right.shape[-1] < _MIN_ELEMENTS:
        return left @ right
    a = torch.from_numpy(np.ascontiguousarray(left, dtype=np.float32)).to(_state["device"])
    b = torch.from_numpy(np.ascontiguousarray(right, dtype=np.float32)).to(_state["device"])
    return torch.matmul(a, b).cpu().numpy().astype(np.float64)
