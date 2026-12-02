"""Single-operator models (Resize, GridSample variants) run by ModelDive and onnxruntime."""
import os, sys, json, subprocess, itertools
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, TensorProto as T, numpy_helper as nh
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("MODELDIVE_BIN") or os.path.join(HERE, "../../native/target/release/modeldive")
D = os.path.join(HERE, "real", "ops_check"); os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(3)
X = rng.normal(0, 1, (1, 2, 9, 11)).astype(np.float32)
np.savetxt(os.path.join(D, "x.csv"), X.reshape(1, -1), delimiter=",", fmt="%.6f")
X = np.loadtxt(os.path.join(D, "x.csv"), delimiter=",", dtype=np.float32).reshape(X.shape)

def check(name, node, inits, opset=19, extra=None, graph=None):
    nodes = node if isinstance(node, list) else [node]
    g = graph or h.make_graph(nodes, name, [h.make_tensor_value_info("x", T.FLOAT, list(X.shape))], [h.make_tensor_value_info("y", T.FLOAT, None)], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset), h.make_opsetid("com.microsoft", 1), h.make_opsetid("ai.onnx.ml", 3)]); m.ir_version = 10 if opset >= 21 else 9
    p = os.path.join(D, name + ".onnx"); onnx.save(m, p)
    try:
        ref = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": X})[0]
    except Exception as e:
        print(f"{name:58s} onnxruntime refuses: {str(e)[:60]}"); return None
    out = subprocess.run([BIN, "net", p, os.path.join(D, "x.csv"), "1"], capture_output=True, text=True)
    if out.returncode:
        print(f"{name:58s} FAILED {out.stderr.strip()[:90]}"); return False
    got = np.array(json.loads(out.stdout)["outputs"][0]["values"], np.float32)
    if got.size != ref.size:
        print(f"{name:58s} SIZE {got.size} vs {ref.size}"); return False
    d = float(np.max(np.abs(got - ref.reshape(-1))))
    ok = d < 1e-4
    print(f"{name:58s} max|Δ| {d:.2e} {'ok' if ok else 'MISMATCH'}"); return ok

res = []
init = lambda n, a: nh.from_array(np.asarray(a), n)
for mode, ct, scale, aa in itertools.product(["nearest", "linear", "cubic"], ["half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric", "half_pixel_symmetric"], [(1, 1, 0.5, 0.6), (1, 1, 1.7, 2.3)], [0, 1]):
    if aa and (mode == "nearest" or scale[2] > 1):
        continue
    nm = f"resize_{mode}_{ct}_{'down' if scale[2] < 1 else 'up'}{'_aa' if aa else ''}"
    res.append(check(nm, h.make_node("Resize", ["x", "", "s"], ["y"], mode=mode, coordinate_transformation_mode=ct, antialias=aa), [init("s", np.array(scale, np.float32))]))
for near in ["round_prefer_floor", "round_prefer_ceil", "floor", "ceil"]:
    res.append(check(f"resize_nearest_{near}", h.make_node("Resize", ["x", "", "s"], ["y"], mode="nearest", nearest_mode=near, coordinate_transformation_mode="asymmetric"), [init("s", np.array([1, 1, 1.6, 0.7], np.float32))]))
for mode in ["nearest", "linear", "cubic"]:
    roi = np.array([0, 0, 0.1, -0.2, 1, 1, 0.8, 1.1], np.float32)
    res.append(check(f"resize_tf_crop_and_resize_{mode}", h.make_node("Resize", ["x", "roi", "", "sz"], ["y"], mode=mode, coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=-3.0),
                     [init("roi", roi), init("sz", np.array([1, 2, 7, 13], np.int64))]))
gy, gx = np.meshgrid(np.linspace(-1.3, 1.2, 6), np.linspace(-1.25, 1.3, 7), indexing="ij")
grid = np.stack([gx + 0.07 * gy, gy - 0.05 * gx], -1)[None].astype(np.float32)
for mode, pad, ac in itertools.product(["nearest", "linear", "cubic"], ["zeros", "border", "reflection"], [0, 1]):
    res.append(check(f"gridsample_{mode}_{pad}_ac{ac}", h.make_node("GridSample", ["x", "g"], ["y"], mode=mode, padding_mode=pad, align_corners=ac), [init("g", grid)], opset=20))
# Blocked quantisation (opset 21): blocks of 4 along the last axis.
sc = rng.uniform(0.01, 0.05, (1, 2, 9, 3)).astype(np.float32)
for dt, zpv in [(np.uint8, 128), (np.int8, 0)]:
    zp = np.full((1, 2, 9, 3), zpv, dt)
    res.append(check(f"blocked_qdq_{dt.__name__}", [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], axis=3, block_size=4), h.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], axis=3, block_size=4)],
                     [init("s", sc), init("z", zp)], opset=21))
# com.microsoft fused operators.
ms = lambda op, ins, **kw: h.make_node(op, ins, ["y"], domain="com.microsoft", **kw)
bias11 = rng.normal(0, 0.3, 11).astype(np.float32)
res.append(check("ms_FastGelu_bias", ms("FastGelu", ["x", "b"]), [init("b", bias11)]))
res.append(check("ms_BiasGelu", ms("BiasGelu", ["x", "b"]), [init("b", bias11)]))
res.append(check("ms_QuickGelu", ms("QuickGelu", ["x"], alpha=1.5), []))
res.append(check("ms_Gelu", ms("Gelu", ["x"]), []))
skip = rng.normal(0, 1, (1, 2, 9, 11)).astype(np.float32)
g11 = rng.uniform(0.5, 1.5, 11).astype(np.float32)
x3 = lambda: None
res.append(check("ms_SkipLayerNormalization", [h.make_node("Reshape", ["x", "sh"], ["x3"]), h.make_node("SkipLayerNormalization", ["x3", "sk", "g", "bt", "b"], ["y"], domain="com.microsoft", epsilon=1e-5)],
                 [init("sh", np.array([2, 9, 11], np.int64)), init("sk", skip.reshape(2, 9, 11)), init("g", g11), init("bt", bias11 * 0.5), init("b", bias11)]))
w = rng.normal(0, 0.3, (3, 2, 3, 3)).astype(np.float32)
for act, params in [("Relu", None), ("LeakyRelu", [0.1]), ("Sigmoid", None)]:
    kw = {"activation": act, "kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}
    if params: kw["activation_params"] = params
    res.append(check(f"ms_FusedConv_{act}", ms("FusedConv", ["x", "w", "cb"], **kw), [init("w", w), init("cb", rng.normal(0, 0.1, 3).astype(np.float32))]))
res.append(check("ms_FusedGemm_Relu", [h.make_node("Reshape", ["x", "sh"], ["x2"]), h.make_node("FusedGemm", ["x2", "gw", "gb"], ["y"], domain="com.microsoft", activation="Relu", transB=1)],
                 [init("sh", np.array([18, 11], np.int64)), init("gw", rng.normal(0, 0.3, (5, 11)).astype(np.float32)), init("gb", rng.normal(0, 0.1, 5).astype(np.float32))]))
# Sequences.
N = h.make_node
c = lambda n, v, dt=np.int64: init(n, np.array(v, dt))
res.append(check("seq_construct_insert_erase_at", [N("Mul", ["x", "two"], ["x2"]), N("Add", ["x", "two"], ["x3"]), N("SequenceConstruct", ["x", "x2"], ["s"]),
    N("SequenceInsert", ["s", "x3", "one"], ["s2"]), N("SequenceErase", ["s2", "zero"], ["s3"]), N("SequenceAt", ["s3", "m1"], ["y"])],
    [c("two", 2.0, np.float32), c("one", 1), c("zero", 0), c("m1", -1)]))
res.append(check("seq_split_scalar_erase_concat", [N("SplitToSequence", ["x", "k"], ["s"], axis=3), N("SequenceErase", ["s"], ["s2"]), N("ConcatFromSequence", ["s2"], ["y"], axis=3)], [c("k", 4)]))
res.append(check("seq_split_list", [N("SplitToSequence", ["x", "k"], ["s"], axis=2), N("SequenceAt", ["s", "one"], ["y"])], [c("k", [3, 6]), c("one", 1)]))
res.append(check("seq_split_nokeep_stack", [N("SplitToSequence", ["x"], ["s"], axis=1, keepdims=0), N("ConcatFromSequence", ["s"], ["y"], axis=-1, new_axis=1)], []))
res.append(check("seq_empty_insert_length", [N("SequenceEmpty", [], ["e"]), N("SequenceInsert", ["e", "x"], ["s"]), N("SequenceInsert", ["s", "x"], ["s2"]), N("SequenceLength", ["s2"], ["n"]),
    N("Cast", ["n"], ["nf"], to=1), N("Mul", ["x", "nf"], ["y"])], []))
body = h.make_graph([N("Mul", ["it", "three"], ["m"]), N("Relu", ["m"], ["o"])], "body", [h.make_tensor_value_info("it", T.FLOAT, None)], [h.make_tensor_value_info("o", T.FLOAT, None)], [c("three", -3.0, np.float32)])
res.append(check("seq_map", [N("SplitToSequence", ["x"], ["s"], axis=3), N("SequenceMap", ["s"], ["s2"], body=body), N("ConcatFromSequence", ["s2"], ["y"], axis=3)], []))
lb = h.make_graph([N("Identity", ["cin"], ["cout"]), N("Cast", ["i"], ["fi"], to=1), N("Mul", ["x", "fi"], ["xi"]), N("SequenceInsert", ["sin", "xi"], ["sout"])], "lb",
    [h.make_tensor_value_info("i", T.INT64, []), h.make_tensor_value_info("cin", T.BOOL, []), h.make_tensor_sequence_value_info("sin", T.FLOAT, None)],
    [h.make_tensor_value_info("cout", T.BOOL, []), h.make_tensor_sequence_value_info("sout", T.FLOAT, None)])
res.append(check("seq_loop_state", [N("SequenceEmpty", [], ["e"], dtype=1), N("Loop", ["trips", "cond", "e"], ["s"], body=lb), N("ConcatFromSequence", ["s"], ["y"], axis=0, new_axis=1)],
    [c("trips", 3), init("cond", np.array(True))]))
# String tensors.
st = lambda n, v: h.make_tensor(n, T.STRING, [len(v)], [w.encode() for w in v])
words = N("Constant", [], ["w"], value=st("wv", ["Apple", "the", "Banana", "cherry", "kiwi"]))
res.append(check("str_normalize_labelencode", [words, N("StringNormalizer", ["w"], ["wn"], case_change_action="LOWER", stopwords=["THE"], is_case_sensitive=0),
    N("LabelEncoder", ["wn"], ["y"], domain="ai.onnx.ml", keys_strings=["apple", "banana", "cherry"], values_floats=[1.5, 2.5, 3.5], default_float=-7.0)], []))
res.append(check("str_equal", [words, N("StringNormalizer", ["w"], ["wu"], case_change_action="UPPER"), N("Constant", [], ["o"], value=st("ov", ["APPLE", "THE", "banana", "CHERRY", "x"])),
    N("Equal", ["wu", "o"], ["eq"]), N("Cast", ["eq"], ["y"], to=1)], []))
res.append(check("str_category_mapper", [words, N("CategoryMapper", ["w"], ["ci"], domain="ai.onnx.ml", cats_strings=["Banana", "kiwi"], cats_int64s=[4, 9], default_int64=-2), N("Cast", ["ci"], ["y"], to=1)], []))
res.append(check("str_labelencode_int_to_str_roundtrip", [N("Constant", [], ["k"], value=h.make_tensor("kv", T.INT64, [4], [3, 1, 8, 3])),
    N("LabelEncoder", ["k"], ["ks"], domain="ai.onnx.ml", keys_int64s=[1, 3], values_strings=["7.25", "-2"], default_string="0.5"), N("Cast", ["ks"], ["y"], to=1)], []))
res.append(check("str_cast_roundtrip", [N("Cast", ["x"], ["xs"], to=8), N("Cast", ["xs"], ["y"], to=1)], []))
# com.microsoft Attention.
aw = rng.normal(0, 0.4, (11, 24)).astype(np.float32); ab = rng.normal(0, 0.1, 24).astype(np.float32)
for nm, kw, extra_in, extra_init in [("ms_Attention", {}, [], []), ("ms_Attention_unidirectional", {"unidirectional": 1}, [], []),
                                     ("ms_Attention_mask", {}, ["mk"], [init("mk", (np.arange(18) % 5 != 3).astype(np.int32)[None])])]:
    res.append(check(nm, [N("Reshape", ["x", "sh"], ["x3"]), ms("Attention", ["x3", "aw", "ab"] + extra_in, num_heads=2, **kw)],
                     [init("sh", np.array([1, 18, 11], np.int64)), init("aw", aw), init("ab", ab)] + extra_init))
bad = [r for r in res if r is False]
print("ALL OK" if not bad else f"{len(bad)} FAILED", f"({sum(r is True for r in res)} ok, {sum(r is None for r in res)} refused by onnxruntime)")
