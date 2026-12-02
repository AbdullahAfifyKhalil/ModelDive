"""Hand-built TensorFlow Lite files (FlatBuffers from the TFLite schema) checked by LiteRT.

TensorFlow does not install here, but ai-edge-litert (the TFLite interpreter) does: the files are
written by hand from schema.fbs and their expected outputs come from running them in LiteRT, so
the comparison is against the real reference kernels (integer kernels for the quantised files).
Used by make_formats.py.
"""
import numpy as np

# TensorType and BuiltinOptions union indices from schema.fbs.
F32, I32, U8, I8 = 0, 2, 3, 9
OPT = {"conv": 1, "dw": 2, "pool": 5, "fc": 8, "softmax": 9, "add": 11, "reshape": 17, "split": 35, "logsoftmax": 36, "dequantize": 38, "quantize": 89}


def build(tensors, ops, inputs, outputs, desc="ModelDive hand-built TFLite"):
    """tensors: dicts {name, shape, type, data (np array or None), scale, zero, qdim}.
    ops: (builtin_code, inputs, outputs, options_kind or None, [(slot, kind, value)])."""
    import flatbuffers
    b = flatbuffers.Builder(0)

    def vec_bytes(raw):
        b.StartVector(1, len(raw), 16)
        for byte in reversed(raw):
            b.PrependUint8(byte)
        return b.EndVector()

    def vec(kind, size, vals):
        b.StartVector(size, len(vals), size)
        for v in reversed(vals):
            getattr(b, "Prepend" + kind)(v)
        return b.EndVector()

    def vec_off(offs):
        b.StartVector(4, len(offs), 4)
        for o in reversed(offs):
            b.PrependUOffsetTRelative(o)
        return b.EndVector()

    buffers = []
    b.StartObject(3)
    buffers.append(b.EndObject())  # buffer 0: empty, as the converter writes
    buf_index = []
    for t in tensors:
        if t.get("data") is None:
            buf_index.append(0)
            continue
        dv = vec_bytes(np.ascontiguousarray(t["data"]).tobytes())
        b.StartObject(3)
        b.PrependUOffsetTRelativeSlot(0, dv, 0)
        buffers.append(b.EndObject())
        buf_index.append(len(buffers) - 1)
    toffs = []
    for t, buf in zip(tensors, buf_index):
        q = None
        if t.get("scale") is not None:
            sv = vec("Float32", 4, [float(v) for v in np.atleast_1d(t["scale"])])
            zv = vec("Int64", 8, [int(v) for v in np.atleast_1d(t["zero"])])
            b.StartObject(7)
            b.PrependUOffsetTRelativeSlot(2, sv, 0)
            b.PrependUOffsetTRelativeSlot(3, zv, 0)
            b.PrependInt32Slot(6, int(t.get("qdim", 0)), 0)
            q = b.EndObject()
        nm = b.CreateString(t["name"])
        sh = vec("Int32", 4, [int(v) for v in t["shape"]])
        b.StartObject(8)
        b.PrependUOffsetTRelativeSlot(0, sh, 0)
        b.PrependUint8Slot(1, t["type"], 0)
        b.PrependUint32Slot(2, buf, 0)
        b.PrependUOffsetTRelativeSlot(3, nm, 0)
        if q is not None:
            b.PrependUOffsetTRelativeSlot(4, q, 0)
        toffs.append(b.EndObject())
    codes = []
    for op in ops:
        if op[0] not in codes:
            codes.append(op[0])
    op_offs = []
    for code, ins, outs, kind, fields in ops:
        opt = None
        if kind is not None:
            b.StartObject(8)
            for slot, k, v in fields:
                getattr(b, "Prepend%sSlot" % k)(slot, v, 0)
            opt = b.EndObject()
        iv, ov = vec("Int32", 4, ins), vec("Int32", 4, outs)
        b.StartObject(6)
        b.PrependUint32Slot(0, codes.index(code), 0)
        b.PrependUOffsetTRelativeSlot(1, iv, 0)
        b.PrependUOffsetTRelativeSlot(2, ov, 0)
        if opt is not None:
            b.PrependUint8Slot(3, OPT[kind], 0)
            b.PrependUOffsetTRelativeSlot(4, opt, 0)
        op_offs.append(b.EndObject())
    code_offs = []
    for c in codes:
        b.StartObject(4)
        b.PrependInt8Slot(0, min(c, 127), 0)
        b.PrependInt32Slot(2, 1, 0)
        b.PrependInt32Slot(3, c, 0)
        code_offs.append(b.EndObject())
    tv, opv = vec_off(toffs), vec_off(op_offs)
    gin, gout = vec("Int32", 4, inputs), vec("Int32", 4, outputs)
    gname = b.CreateString("main")
    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(0, tv, 0)
    b.PrependUOffsetTRelativeSlot(1, gin, 0)
    b.PrependUOffsetTRelativeSlot(2, gout, 0)
    b.PrependUOffsetTRelativeSlot(3, opv, 0)
    b.PrependUOffsetTRelativeSlot(4, gname, 0)
    sg = b.EndObject()
    cv, sv, bv = vec_off(code_offs), vec_off([sg]), vec_off(buffers)
    d = b.CreateString(desc)
    b.StartObject(8)
    b.PrependUint32Slot(0, 3, 0)
    b.PrependUOffsetTRelativeSlot(1, cv, 0)
    b.PrependUOffsetTRelativeSlot(2, sv, 0)
    b.PrependUOffsetTRelativeSlot(3, d, 0)
    b.PrependUOffsetTRelativeSlot(4, bv, 0)
    root = b.EndObject()
    b.Finish(root, file_identifier=b"TFL3")
    return bytes(b.Output())


def litert_run(path, x):
    """Run a .tflite in LiteRT; returns (outputs as lists, version)."""
    import ai_edge_litert
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    d = it.get_input_details()[0]
    it.set_tensor(d["index"], np.asarray(x).astype(d["dtype"]).reshape(d["shape"]))
    it.invoke()
    outs = [it.get_tensor(o["index"]).ravel().tolist() for o in it.get_output_details()]
    return outs, "ai-edge-litert %s" % getattr(ai_edge_litert, "__version__", "?")


def t(name, shape, typ, data=None, scale=None, zero=None, qdim=0):
    return {"name": name, "shape": shape, "type": typ, "data": data, "scale": scale, "zero": zero, "qdim": qdim}


def split_logsoftmax(rng):
    """SPLIT into two halves, LOG_SOFTMAX one, ADD them (float)."""
    tensors = [t("x", [1, 6], F32), t("axis", [], I32, np.array(1, np.int32)), t("a", [1, 3], F32), t("b", [1, 3], F32),
               t("lsm", [1, 3], F32), t("sum", [1, 3], F32)]
    ops = [(49, [1, 0], [2, 3], "split", [(0, "Int32", 2)]), (50, [2], [4], "logsoftmax", []), (0, [4, 3], [5], "add", [])]
    return build(tensors, ops, [0], [5, 4]), rng.normal(0, 2, (1, 6)).astype(np.float32)


def quantize_sym(w, axis):
    """Per-axis symmetric int8 (the converter's weight scheme)."""
    red = tuple(i for i in range(w.ndim) if i != axis)
    s = np.abs(w).max(axis=red) / 127.0
    shape = [1] * w.ndim
    shape[axis] = -1
    return np.clip(np.round(w / s.reshape(shape)), -127, 127).astype(np.int8), s.astype(np.float32)


def int8_cnn(rng):
    """float -> QUANTIZE -> CONV_2D (per-channel int8, relu) -> DEPTHWISE (per-channel, axis 3)
    -> RESHAPE -> FULLY_CONNECTED (per-tensor) -> DEQUANTIZE -> float."""
    s_in, z_in = 0.04, 3
    w1 = rng.normal(0, 0.5, (4, 3, 3, 2)).astype(np.float32)
    q1, s1 = quantize_sym(w1, 0)
    s_c, z_c = 0.05, -128
    b1 = np.round(rng.normal(0, 0.2, 4) / (s_in * s1)).astype(np.int32)
    w2 = rng.normal(0, 0.5, (1, 3, 3, 4)).astype(np.float32)
    q2, s2 = quantize_sym(w2, 3)
    b2 = np.round(rng.normal(0, 0.2, 4) / (s_c * s2)).astype(np.int32)
    s_d, z_d = 0.06, -5
    w3 = rng.normal(0, 0.3, (5, 16)).astype(np.float32)
    s3 = float(np.abs(w3).max() / 127.0)
    q3 = np.clip(np.round(w3 / s3), -127, 127).astype(np.int8)
    b3 = np.round(rng.normal(0, 0.2, 5) / (s_d * s3)).astype(np.int32)
    s_o, z_o = 0.1, 2
    tensors = [
        t("x", [1, 4, 4, 2], F32), t("xq", [1, 4, 4, 2], I8, scale=s_in, zero=z_in),
        t("conv/w", list(q1.shape), I8, q1, s1, np.zeros(4), 0), t("conv/b", [4], I32, b1, s_in * s1, np.zeros(4), 0),
        t("conv/out", [1, 4, 4, 4], I8, scale=s_c, zero=z_c),
        t("dw/w", list(q2.shape), I8, q2, s2, np.zeros(4), 3), t("dw/b", [4], I32, b2, s_c * s2, np.zeros(4), 0),
        t("dw/out", [1, 2, 2, 4], I8, scale=s_d, zero=z_d), t("shape", [2], I32, np.array([1, 16], np.int32)),
        t("flat", [1, 16], I8, scale=s_d, zero=z_d),
        t("fc/w", [5, 16], I8, q3, s3, 0), t("fc/b", [5], I32, b3, s_d * s3, 0),
        t("fc/out", [1, 5], I8, scale=s_o, zero=z_o), t("y", [1, 5], F32),
    ]
    ops = [
        (114, [0], [1], None, []),
        (3, [1, 2, 3], [4], "conv", [(0, "Uint8", 0), (1, "Int32", 1), (2, "Int32", 1), (3, "Uint8", 1), (4, "Int32", 1), (5, "Int32", 1)]),
        (4, [4, 5, 6], [7], "dw", [(0, "Uint8", 0), (1, "Int32", 2), (2, "Int32", 2), (3, "Int32", 1), (4, "Uint8", 3), (5, "Int32", 1), (6, "Int32", 1)]),
        (22, [7, 8], [9], "reshape", []),
        (9, [9, 10, 11], [12], "fc", []),
        (6, [12], [13], None, []),
    ]
    return build(tensors, ops, [0], [13]), rng.normal(0, 1, (1, 4, 4, 2)).astype(np.float32)


def uint8_fc(rng):
    """uint8 in -> FULLY_CONNECTED (uint8 asymmetric weights, relu) -> uint8 out (integer I/O)."""
    s_in, z_in = 0.02, 128
    w = rng.normal(0, 0.4, (3, 6)).astype(np.float32)
    s_w = float((w.max() - w.min()) / 255.0)
    z_w = int(np.round(-w.min() / s_w))
    qw = np.clip(np.round(w / s_w) + z_w, 0, 255).astype(np.uint8)
    b = np.round(rng.normal(0, 0.1, 3) / (s_in * s_w)).astype(np.int32)
    s_o, z_o = 0.015, 0
    tensors = [t("x", [1, 6], U8, scale=s_in, zero=z_in), t("w", [3, 6], U8, qw, s_w, z_w), t("b", [3], I32, b, s_in * s_w, 0),
               t("y", [1, 3], U8, scale=s_o, zero=z_o)]
    ops = [(9, [0, 1, 2], [3], "fc", [(0, "Uint8", 1)])]
    return build(tensors, ops, [0], [3]), rng.integers(0, 256, (1, 6)).astype(np.uint8)
