"""Reading checkpoints: header validation, the shard index, and bounded access to tensor bytes.

Only safetensors is read. A header is validated before anything it claims is
trusted: its length, its JSON, duplicate names, dtypes, shapes and byte ranges.
Tensor data is reached through memory maps a slice at a time; nothing here
loads a whole checkpoint, and nothing writes to one.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from .safety import LabError, checkpoint_file, inside

MAX_HEADER_BYTES = 100 * 1024 * 1024  # the limit the safetensors format itself sets
INDEX_NAME = "model.safetensors.index.json"

# safetensors dtype -> (NumPy storage dtype, bytes per element, is a floating weight type)
DTYPES: dict[str, tuple[str, int, bool]] = {
    "F64": ("<f8", 8, True),
    "F32": ("<f4", 4, True),
    "F16": ("<f2", 2, True),
    "BF16": ("<u2", 2, True),  # NumPy has no bfloat16: stored as its bits and decoded on read
    "I64": ("<i8", 8, False),
    "I32": ("<i4", 4, False),
    "I16": ("<i2", 2, False),
    "I8": ("i1", 1, False),
    "U64": ("<u8", 8, False),
    "U32": ("<u4", 4, False),
    "U16": ("<u2", 2, False),
    "U8": ("u1", 1, False),
    "BOOL": ("?", 1, False),
}

_COMPONENTS = [
    (r"(^|\.)(embed_tokens|wte|token_embd|word_embeddings|tok_embeddings)\.weight$", "embedding"),
    (r"(^|\.)(lm_head|embed_out|output_projection)\.weight$", "unembedding"),
    (r"\.(q_proj|query|to_q)\.(weight|bias)$", "attention.query"),
    (r"\.(k_proj|key|to_k)\.(weight|bias)$", "attention.key"),
    (r"\.(v_proj|value|to_v)\.(weight|bias)$", "attention.value"),
    (r"\.(o_proj|out_proj|to_out(\.0)?)\.(weight|bias)$", "attention.output"),
    (r"\.(gate_proj|up_proj|down_proj|fc1|fc2|c_fc|w1|w2|w3)\.(weight|bias)$", "mlp"),
    (r"(norm|ln_|layernorm|layer_norm)[^.]*\.(weight|bias)$", "normalization"),
    (r"\.(gate|router)\.weight$", "expert_router"),
    (r"\.bias$", "bias"),
]
_QUANT_NAME = re.compile(r"\.(scales|biases|quant_map|absmax|SCB|zero_point)$|quantiz", re.IGNORECASE)


@dataclass(frozen=True)
class TensorRecord:
    name: str
    shard: str
    shape: tuple[int, ...]
    dtype: str
    elements: int
    payload_bytes: int
    offset: int  # absolute position of the payload in the shard
    component: str
    component_confidence: str  # how the component was inferred: "name_pattern" or "none"
    floating: bool
    known_dtype: bool
    quantization_suspected: bool
    aliases: tuple[str, ...] = ()
    operations: tuple[str, ...] = field(default=())
    # Set when the stored bytes are a packed encoding that a validated decoder turns into weights.
    decoder: str = ""
    stored_shape: tuple[int, ...] = ()
    stored_dtype: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise LabError(f"The header names {key!r} twice.", "duplicate_tensor")
        seen[key] = value
    return seen


def read_header(path: Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    """(tensor entries, free-form metadata, where the payload starts), all validated.

    Nothing a header claims is acted on before it is checked against the file's real size.
    """
    checkpoint_file(path)
    size = path.stat().st_size
    if size < 8:
        raise LabError(f"{path.name} is too small to be a safetensors file.", "malformed_header")
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > MAX_HEADER_BYTES or length > size - 8:
            raise LabError(f"{path.name} declares a header of {length:,} bytes, which is not valid.", "malformed_header")  # fmt: skip
        raw = handle.read(length)
    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except LabError:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise LabError(
            f"{path.name} has a header that is not valid JSON: {exc}", "malformed_header"
        ) from None
    if not isinstance(header, dict):
        raise LabError(f"{path.name} has a header that is not a JSON object.", "malformed_header")
    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict):
        raise LabError(f"{path.name} has metadata that is not a JSON object.", "malformed_header")
    start, payload = 8 + length, size - 8 - length
    ranges = []
    for name, entry in header.items():
        if not isinstance(name, str) or not name:
            raise LabError(f"{path.name} has a tensor with an empty name.", "malformed_header")
        if not isinstance(entry, dict) or not {"dtype", "shape", "data_offsets"} <= set(entry):
            raise LabError(
                f"{name}: the header entry lacks dtype, shape or data_offsets.", "malformed_header"
            )
        shape, offsets = entry["shape"], entry["data_offsets"]
        if not isinstance(shape, list) or any(
            not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in shape
        ):
            raise LabError(f"{name}: the shape {shape!r} is not a list of sizes.", "malformed_header")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(o, int) or isinstance(o, bool) for o in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= payload
        ):
            raise LabError(f"{name}: the byte range {offsets!r} lies outside the file.", "malformed_header")
        known = DTYPES.get(entry["dtype"]) if isinstance(entry["dtype"], str) else None
        if known is not None and prod(shape) * known[1] != offsets[1] - offsets[0]:
            raise LabError(
                f"{name}: {offsets[1] - offsets[0]:,} bytes are stored, but its shape and dtype need "
                f"{prod(shape) * known[1]:,}.",
                "malformed_header",
            )
        ranges.append((offsets[0], offsets[1], name))
    ranges.sort()
    position = 0
    for begin, end, name in ranges:
        if begin < position:
            raise LabError(f"{name}: its bytes overlap another tensor's.", "malformed_header")
        if begin > position:
            raise LabError(f"{path.name} has {begin - position:,} bytes that belong to no tensor before {name}.", "malformed_header")  # fmt: skip
        position = end
    if position != payload:
        raise LabError(
            f"{path.name} has {payload - position:,} bytes after its last tensor.", "malformed_header"
        )
    return header, metadata, start


def _official_check(path: Path, names: set[str]) -> None:
    """Confirm the reference safetensors parser accepts the file and sees the same tensors."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="np") as reference:
            official = set(reference.keys())
    except Exception as exc:
        raise LabError(f"The safetensors library rejects {path.name}: {exc}", "malformed_header") from None
    if official != names:
        raise LabError(f"{path.name}: this parser and the safetensors library disagree about its tensors.", "malformed_header")  # fmt: skip


def _component(name: str) -> tuple[str, str]:
    for pattern, component in _COMPONENTS:
        if re.search(pattern, name):
            return component, "name_pattern"
    return "unknown", "none"


def decode(values: np.ndarray, dtype: str, compute: str = "float32") -> np.ndarray:
    """Stored values as ``compute`` floats. Promotion happens here, one slice at a time."""
    if dtype == "BF16":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(compute, copy=False)


class TensorStore:
    """Read-only access to one checkpoint: a safetensors file, or a folder of shards."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        if not self.path.exists():
            raise LabError(f"No such path: {self.path}", "not_found")
        self.root = self.path if self.path.is_dir() else self.path.parent
        self.records: dict[str, TensorRecord] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        self.problems: list[dict[str, str]] = []
        self.shards: list[Path] = []
        if self.path.is_dir():
            self.shards = sorted(p for p in self.path.glob("*.safetensors") if inside(self.root, p).is_file())
            if not self.shards:
                raise LabError(f"{self.path.name} holds no .safetensors files.", "no_weights")
        else:
            self.shards = [checkpoint_file(self.path)]
        for shard in self.shards:
            self._add(shard)
        self.config = self._json("config.json")
        self._check_index()
        self._resolve_aliases()
        self._resolve_packed()

    # -- construction -----------------------------------------------------------------------

    def _json(self, name: str) -> dict[str, Any]:
        file = self.root / name
        if not file.is_file():
            return {}
        try:
            value = json.loads(inside(self.root, file).read_text(encoding="utf-8"))
        except (ValueError, OSError):
            self.problems.append({"code": "unreadable_json", "detail": f"{name} could not be read as JSON."})
            return {}
        return value if isinstance(value, dict) else {}

    def _add(self, shard: Path) -> None:
        header, metadata, start = read_header(shard)
        _official_check(shard, set(header))
        self.metadata[shard.name] = metadata
        format_note = " ".join(str(v) for v in metadata.values()).lower()
        for name, entry in header.items():
            if name in self.records:
                raise LabError(f"{name} is stored in both {self.records[name].shard} and {shard.name}.", "duplicate_tensor")  # fmt: skip
            known = DTYPES.get(entry["dtype"])
            component, confidence = _component(name)
            shape = tuple(entry["shape"])
            suspected = bool(_QUANT_NAME.search(name)) or "quant" in format_note
            # Weights held as integers are a packed representation, not ordinary numbers.
            if known and not known[2] and component not in ("unknown", "bias") and len(shape) >= 2:
                suspected = True
            operations: tuple[str, ...] = ()
            if known and known[2] and not suspected:
                operations = ("streaming_statistics",) + (("spectral_summary",) if len(shape) >= 2 else ())
            self.records[name] = TensorRecord(
                name=name,
                shard=shard.name,
                shape=shape,
                dtype=str(entry["dtype"]),
                elements=prod(shape),
                payload_bytes=entry["data_offsets"][1] - entry["data_offsets"][0],
                offset=start + entry["data_offsets"][0],
                component=component,
                component_confidence=confidence,
                floating=bool(known and known[2]),
                known_dtype=known is not None,
                quantization_suspected=suspected,
                operations=operations,
            )

    def _check_index(self) -> None:
        index = self._json(INDEX_NAME) if self.path.is_dir() else {}
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict):
            return
        for name, shard in mapping.items():
            if not isinstance(shard, str) or "/" in shard or "\\" in shard or shard.startswith("."):
                raise LabError(f"The index sends {name} to {shard!r}, which is not a file in this folder.", "path_traversal")  # fmt: skip
            if not (self.root / shard).is_file():
                self.problems.append({"code": "missing_shard", "detail": f"{shard} is listed in the index but is not here; {name} is unavailable."})  # fmt: skip
            elif name not in self.records or self.records[name].shard != shard:
                self.problems.append({"code": "index_mismatch", "detail": f"The index places {name} in {shard}, where it is not found."})  # fmt: skip
        for name in set(self.records) - set(mapping):
            self.problems.append(
                {"code": "index_incomplete", "detail": f"{name} is stored but missing from the index."}
            )

    def _resolve_aliases(self) -> None:
        """Tied parameters are stored once. An alias is recorded only where the configuration declares the tie."""
        embedding = next((n for n, r in self.records.items() if r.component == "embedding"), None)
        has_head = any(r.component == "unembedding" for r in self.records.values())
        if self.config.get("tie_word_embeddings") and embedding and not has_head:
            record = self.records[embedding]
            self.records[embedding] = TensorRecord(**{**asdict(record), "aliases": ("lm_head.weight",)})

    def _resolve_packed(self) -> None:
        """Present MLX affine-quantised triples (packed weight, scales, biases) as the weights they encode.

        The decoder is ModelDive's, checked bit for bit against a reference packer
        for 2 to 8 bits. Decoded values are ``q * scale + bias``: the weights the
        runtime would use, not the precision of whatever was quantised.
        """
        from modeldive.readers.mlx import _layout

        for name in list(self.records):
            record = self.records[name]
            if not name.endswith(".weight") or record.dtype != "U32" or len(record.shape) != 2:
                continue
            layer = name[: -len(".weight")]
            scales, biases = self.records.get(f"{layer}.scales"), self.records.get(f"{layer}.biases")
            if scales is None or biases is None or not (scales.known_dtype and biases.known_dtype):
                continue
            layout = _layout(self.config, layer, record.shape[-1], scales.shape[-1])
            if layout is None or scales.shape != biases.shape or scales.shape[0] != record.shape[0]:
                continue
            bits, group = layout
            shape = (record.shape[0], scales.shape[-1] * group)
            self.records[name] = TensorRecord(**{
                **asdict(record), "shape": shape, "elements": prod(shape), "dtype": f"MLX_Q{bits}", "floating": True,
                "quantization_suspected": False, "decoder": f"mlx_affine(bits={bits}, group_size={group})",
                "stored_shape": record.shape, "stored_dtype": record.dtype,
                "operations": ("streaming_statistics", "spectral_summary"),
                "note": "decoded from a packed encoding as q * scale + bias; the precision before quantisation is not recovered",
            })  # fmt: skip

    # -- access -----------------------------------------------------------------------------

    def record(self, name: str) -> TensorRecord:
        try:
            return self.records[name]
        except KeyError:
            raise LabError(f"There is no tensor called {name}.", "no_such_tensor") from None

    def _map(self, record: TensorRecord) -> np.ndarray:
        if record.decoder:
            return np.memmap(self.root / record.shard, dtype=DTYPES[record.stored_dtype][0], mode="r", offset=record.offset, shape=record.stored_shape)  # fmt: skip
        if not record.known_dtype:
            raise LabError(f"{record.name} has the unknown dtype {record.dtype}.", "unknown_dtype")
        return np.memmap(self.root / record.shard, dtype=DTYPES[record.dtype][0], mode="r", offset=record.offset, shape=record.shape)  # fmt: skip

    def rows(self, name: str, start: int, stop: int, compute: str = "float32") -> np.ndarray:
        """Rows ``start`` to ``stop`` of the tensor seen as a matrix (first dimension by the rest), promoted."""
        record = self.record(name)
        mapped = self._map(record)
        if record.decoder:
            from modeldive.readers.mlx import dequantize

            layer = name[: -len(".weight")]
            bits = int(record.dtype.rsplit("Q", 1)[1])
            parts = [self.rows(f"{layer}.{part}", start, stop, "float32") for part in ("scales", "biases")]
            return dequantize(np.asarray(mapped[start:stop]), parts[0], parts[1], bits).astype(
                compute, copy=False
            )
        matrix = mapped.reshape(record.shape[0], -1) if mapped.ndim != 1 else mapped.reshape(1, -1)
        return decode(np.asarray(matrix[start:stop]), record.dtype, compute)

    def take_rows(self, name: str, indices: np.ndarray, compute: str = "float32") -> np.ndarray:
        """The given rows, in the given order: used to undo a declared permutation of units."""
        record = self.record(name)
        if record.decoder:
            return np.vstack([self.rows(name, int(i), int(i) + 1, compute) for i in indices])
        mapped = self._map(record)
        matrix = mapped.reshape(record.shape[0], -1) if mapped.ndim != 1 else mapped.reshape(1, -1)
        return decode(np.asarray(matrix[np.asarray(indices)]), record.dtype, compute)

    def matrix_shape(self, name: str) -> tuple[int, int]:
        shape = self.record(name).shape
        if len(shape) == 0:
            return (1, 1)
        return (1, shape[0]) if len(shape) == 1 else (shape[0], prod(shape[1:]))

    def chunks(
        self, name: str, chunk_bytes: int, compute: str = "float32"
    ) -> Iterator[tuple[int, np.ndarray]]:
        """(first row, block of rows) over the whole tensor, each block at most ``chunk_bytes`` once promoted."""
        rows, cols = self.matrix_shape(name)
        step = max(1, chunk_bytes // max(cols * np.dtype(compute).itemsize, 1))
        for start in range(0, rows, step):
            yield start, self.rows(name, start, start + step, compute)

    # -- identity ---------------------------------------------------------------------------

    def metadata_fingerprint(self) -> str:
        """A fast fingerprint of names, shapes, dtypes and sizes. It does not read tensor values."""
        digest = hashlib.sha256()
        for name in sorted(self.records):
            r = self.records[name]
            digest.update(f"{name}|{r.shard}|{r.shape}|{r.dtype}|{r.payload_bytes}\n".encode())
        for shard in self.shards:
            digest.update(f"{shard.name}|{shard.stat().st_size}\n".encode())
        return "meta-sha256:" + digest.hexdigest()

    def content_hash(self, names: list[str]) -> str:
        """A hash of the stored bytes of the named tensors: the identity of what was actually analysed."""
        digest = hashlib.sha256()
        for name in sorted(names):
            record = self.record(name)
            digest.update(name.encode())
            with (self.root / record.shard).open("rb") as handle:
                handle.seek(record.offset)
                remaining = record.payload_bytes
                while remaining:
                    block = handle.read(min(remaining, 1 << 24))
                    if not block:
                        raise LabError(f"{record.shard} ended before {name} did.", "truncated")
                    digest.update(block)
                    remaining -= len(block)
        return "content-sha256:" + digest.hexdigest()

    def inventory(self) -> dict[str, Any]:
        records = [r.to_dict() for r in self.records.values()]
        return {
            "path": str(self.path),
            "shards": [{"name": s.name, "file_bytes": s.stat().st_size} for s in self.shards],
            "tensor_count": len(records),
            # Storage is counted once. Aliases are logical references, not extra stored entries.
            "stored_elements": sum(r["elements"] for r in records),
            "payload_bytes": sum(r["payload_bytes"] for r in records),
            "file_bytes": sum(s.stat().st_size for s in self.shards),
            "logical_parameter_references": sum(r["elements"] * (1 + len(r["aliases"])) for r in records if r["floating"]),
            "dtypes": sorted({r["dtype"] for r in records}),
            "quantization_suspected": sorted(r["name"] for r in records if r["quantization_suspected"]),
            "problems": self.problems,
            "fingerprint": self.metadata_fingerprint(),
            "fingerprint_strength": "metadata_only",
            "tensors": records,
        }  # fmt: skip
