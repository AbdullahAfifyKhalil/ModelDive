"""MLX (Apple's array framework) models.

MLX stores weights in safetensors (or, for older exports, ``.npz``), so the
container is read by those readers. What is specific to MLX is how it
quantises: a layer's ``weight`` becomes three tensors,

    <layer>.weight   uint32   the weights as ``bits``-bit integers, packed
    <layer>.scales   float    one scale per group of ``group_size`` weights
    <layer>.biases   float    one offset per group

with ``w = q * scale + bias``. :func:`wrap` presents such a triple as the
weight it stands for, decoded on demand, so every analysis sees real values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, TensorInfo
from ..core.numeric import decode

_GROUP_SIZES = (64, 32, 128, 16)  # MLX's default first
_BITS = (4, 8, 2, 3, 5, 6)
_MAX_ELEMENTS = 600_000_000


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    """Split uint32 words into ``bits``-wide unsigned integers, lowest bits first.

    MLX packs each row as one continuous little-endian bit stream, so widths
    that do not divide 32 (3, 5 and 6) straddle word boundaries.
    """
    octets = np.ascontiguousarray(packed, dtype="<u4").view(np.uint8)
    if bits == 8:
        return octets
    if bits in (2, 4):
        mask = (1 << bits) - 1
        fields = [(octets >> shift) & mask for shift in range(0, 8, bits)]
        return np.stack(fields, axis=-1).reshape(*octets.shape[:-1], -1)
    stream = np.unpackbits(octets, axis=-1, bitorder="little")
    stream = stream.reshape(*octets.shape[:-1], -1, bits)
    return (stream << np.arange(bits, dtype=np.uint8)).sum(axis=-1, dtype=np.uint8)


def dequantize(packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int) -> np.ndarray:
    """Decode an MLX-quantised weight to float32."""
    values = unpack(packed, bits).astype(np.float32)
    groups = scales.shape[-1]
    grouped = values.reshape(*values.shape[:-1], groups, -1)
    grouped *= scales.astype(np.float32)[..., None]
    grouped += biases.astype(np.float32)[..., None]
    return grouped.reshape(values.shape)


def _layout(config: dict[str, Any], layer: str, packed_cols: int, groups: int) -> tuple[int, int] | None:
    """(bits, group_size) for a layer: from the config when it fits, else from the shapes."""

    def fits(bits: int, group_size: int) -> bool:
        return packed_cols * 32 == groups * group_size * bits

    quantization = config.get("quantization") or {}
    for settings in (quantization.get(layer), quantization):
        if isinstance(settings, dict) and "bits" in settings and "group_size" in settings:
            if settings.get("mode", "affine") != "affine":
                return None
            if fits(int(settings["bits"]), int(settings["group_size"])):
                return int(settings["bits"]), int(settings["group_size"])
    return next(((b, g) for g in _GROUP_SIZES for b in _BITS if fits(b, g)), None)


class MLXSource(ModelSource):
    """Decorates another source, replacing MLX quantisation triples with decoded weights."""

    format = "mlx"

    def __init__(self, inner: ModelSource):
        self._inner = inner
        self._quantized: dict[str, tuple[str, int]] = {}  # weight name -> (layer prefix, bits)
        by_name = {t.name: t for t in inner.tensors}
        tensors = []
        for info in inner.tensors:
            layer = info.name[: -len(".weight")] if info.name.endswith(".weight") else None
            scales = by_name.get(f"{layer}.scales") if layer else None
            if info.dtype != "uint32" or scales is None or f"{layer}.biases" not in by_name:
                tensors.append(info)
                continue
            layout = _layout(inner.config, layer, info.shape[-1], scales.shape[-1])
            if layout is None:
                note = (
                    "Quantised by MLX with a scheme ModelDive cannot decode. The raw packed words are shown."
                )
                tensors.append(
                    TensorInfo(info.name, info.shape, info.dtype, info.nbytes, info.readable, note)
                )
                continue
            bits, group_size = layout
            self._quantized[info.name] = (layer, bits)
            shape = (*info.shape[:-1], scales.shape[-1] * group_size)
            overhead = (scales.nbytes + by_name[f"{layer}.biases"].nbytes) * 8 / max(int(np.prod(shape)), 1)
            note = (
                f"Quantised by MLX to {bits} bits in groups of {group_size} "
                f"({bits + overhead:.2f} bits per weight with its scales and biases). "
                "Values shown are dequantised."
            )
            tensors.append(TensorInfo(info.name, shape, f"MLX_Q{bits}", info.nbytes, info.readable, note))
        super().__init__(inner.path, tensors)

    @property
    def metadata(self) -> dict[str, Any]:
        return self._inner.metadata

    @property
    def config(self) -> dict[str, Any]:
        return self._inner.config

    def extras(self) -> dict[str, Any]:
        return self._inner.extras()

    def graph(self) -> dict[str, Any] | None:
        return self._inner.graph()

    def _find_tokens(self) -> list[str] | None:
        return self._inner.tokens()

    def read(self, name: str) -> np.ndarray:
        info = self.info(name)
        if name not in self._quantized:
            return self._inner.read(name)
        if info.numel > _MAX_ELEMENTS:
            raise ModelDiveError(f"{name} is too large to dequantise in memory")
        layer, bits = self._quantized[name]
        scales, biases = (
            decode(self._inner.read(f"{layer}.{part}"), self._inner.info(f"{layer}.{part}").dtype)
            for part in ("scales", "biases")
        )
        return dequantize(self._inner.read(name), scales, biases, bits)

    def close(self) -> None:
        self._inner.close()


def is_mlx(source: ModelSource) -> bool:
    if source.metadata.get("format") == "mlx":
        return True
    names = {t.name for t in source.tensors}
    return any(
        t.dtype == "uint32" and t.name.endswith(".weight") and f"{t.name[:-7]}.scales" in names
        for t in source.tensors
    )


def wrap(source: ModelSource) -> ModelSource:
    """Return ``source`` as an MLX model if it is one, otherwise unchanged."""
    if isinstance(source, MLXSource) or not is_mlx(source):
        return source
    return MLXSource(source)
