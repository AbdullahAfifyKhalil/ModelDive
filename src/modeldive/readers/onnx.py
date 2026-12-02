"""ONNX: weights come from graph initializers, and the graph itself is summarised."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..core import Availability, ModelDiveError, ModelSource, Reader, TensorInfo
from ._common import map_array, sibling_config

_BFLOAT16 = 16  # onnx.TensorProto.BFLOAT16


def _onnx():
    try:
        import onnx
    except ImportError:
        return None
    return onnx


def _dims(value_info) -> list[Any]:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else (dim.dim_param or "?"))
    return dims


class ONNXSource(ModelSource):
    format = "onnx"

    def __init__(self, path: Path):
        onnx = _onnx()
        self._onnx = onnx
        try:
            self._model = onnx.load(str(path), load_external_data=False)
        except Exception as exc:
            raise ModelDiveError(f"Could not parse {path.name}: {exc}") from exc
        graph = self._model.graph
        if not graph.node and not graph.initializer:
            raise ModelDiveError(f"{path.name} contains no ONNX graph")
        self._initializers = {init.name: init for init in graph.initializer}

        tensors = []
        for init in graph.initializer:
            shape = tuple(init.dims)
            numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
            display, itemsize, readable = self._dtype(init.data_type)
            tensors.append(
                TensorInfo(
                    name=init.name,
                    shape=shape,
                    dtype=display,
                    nbytes=numel * itemsize,
                    readable=readable,
                    note=None if readable else f"Unsupported ONNX dtype {display}",
                )
            )
        super().__init__(path, tensors)
        self._config = sibling_config(path)

    def _dtype(self, data_type: int) -> tuple[str, int, bool]:
        if data_type == _BFLOAT16:
            return "bfloat16", 2, True
        try:
            dtype = self._onnx.helper.tensor_dtype_to_np_dtype(data_type)
        except Exception:
            return self._onnx.TensorProto.DataType.Name(data_type).lower(), 0, False
        if dtype.kind in "OSU":
            return "string", 0, False
        return dtype.name, dtype.itemsize, True

    @property
    def metadata(self) -> dict[str, Any]:
        m = self._model
        meta = {
            "ir_version": m.ir_version,
            "producer": f"{m.producer_name} {m.producer_version}".strip(),
            "opsets": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        }
        meta.update({p.key: p.value for p in m.metadata_props})
        return meta

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    def extras(self) -> dict[str, Any]:
        graph = self._model.graph
        weights = set(self._initializers)
        ops = Counter(node.op_type for node in graph.node)
        return {
            "graph": {
                "name": graph.name,
                "nodes": len(graph.node),
                "ops": [{"op": op, "count": n} for op, n in ops.most_common()],
                "inputs": [{"name": i.name, "shape": _dims(i)} for i in graph.input if i.name not in weights],
                "outputs": [{"name": o.name, "shape": _dims(o)} for o in graph.output],
            }
        }

    def graph(self) -> dict[str, Any]:
        graph = self._model.graph
        weights = set(self._initializers)

        def attribute(attr) -> Any:
            if attr.type in (attr.TENSOR, attr.SPARSE_TENSOR):
                return f"tensor {list(attr.t.dims)}"
            if attr.type in (attr.GRAPH, attr.GRAPHS):
                return "subgraph"
            value = self._onnx.helper.get_attribute_value(attr)
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else value

        return {
            "inputs": [{"name": i.name, "shape": _dims(i)} for i in graph.input if i.name not in weights],
            "outputs": [{"name": o.name, "shape": _dims(o)} for o in graph.output],
            "nodes": [
                {
                    "name": node.name,
                    "op": node.op_type,
                    "inputs": list(node.input),
                    "outputs": list(node.output),
                    "attrs": {a.name: attribute(a) for a in node.attribute},
                }
                for node in graph.node
            ],
            "shapes": {v.name: _dims(v) for v in graph.value_info},
        }

    def read(self, name: str) -> np.ndarray:
        info = self.info(name)
        if not info.readable:
            raise ModelDiveError(info.note or f"Cannot read {name}")
        init = self._initializers[name]
        storage = "<u2" if init.data_type == _BFLOAT16 else None
        if init.data_location == self._onnx.TensorProto.EXTERNAL:
            ext = {entry.key: entry.value for entry in init.external_data}
            data_file = (self.path.parent / ext.get("location", "")).resolve()
            if self.path.parent.resolve() not in data_file.parents or not data_file.is_file():
                raise ModelDiveError(f"External data for {name} not found next to {self.path.name}")
            dtype = storage or self._onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
            return map_array(data_file, dtype, int(ext.get("offset", 0)), info.shape)
        if storage and init.raw_data:
            return np.frombuffer(init.raw_data, dtype=storage).reshape(info.shape)
        return self._onnx.numpy_helper.to_array(init)


class ONNXReader(Reader):
    format = "onnx"
    knowledge = "format.onnx"
    title = "ONNX"
    extensions = (".onnx",)

    def available(self) -> Availability:
        if _onnx() is None:
            return Availability(False, "ONNX support needs the 'onnx' package: pip install onnx")
        return Availability.yes()

    def open(self, path: Path) -> ModelSource:
        return ONNXSource(path)
