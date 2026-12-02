"""Checks ModelDive's network runner against onnxruntime (ONNX graphs) and PyTorch (state dicts).

    .venv/bin/python research/test-models/parity.py [RESNET_DIR]
    .venv/bin/python research/test-models/parity.py --real [NAME ...]   # the full-size models in real/

Runs `modeldive net MODEL INPUT 5` for each test model, feeds the exact input tensor ModelDive
built to the reference, and prints the largest absolute difference relative to the output's scale.
"""
import json, os, subprocess, sys
import numpy as np
import onnxruntime as ort
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("MODELDIVE_BIN") or os.path.join(HERE, "../../native/target/release/modeldive")
REAL = "--real" in sys.argv
RESNET = sys.argv[1] if len(sys.argv) > 1 and not REAL else os.path.join(HERE, "../../native/.work/net")


def rust(model, inp):
    out = subprocess.run([BIN, "net", model, inp, "5"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def onnx_ref(model, feeds):
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    types = {i.name: i.type for i in s.get_inputs()}
    f = {n: np.array(v, dtype=np.int64 if "int" in types[n] else np.float32).reshape(shape) for n, (shape, v) in feeds.items()}
    return s.run(None, f)[0]


class SeqCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.features = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        s.classifier = nn.Linear(16 * 7 * 7, 10)
    def forward(s, x):
        return s.classifier(s.features(x).flatten(1))


def real_parity(names):
    """Every model in real/ (made by real/make_real.py) against onnxruntime, one at a time."""
    import onnx
    from onnx import numpy_helper
    R = os.path.join(HERE, "real")
    pics = ["mobilenet_v2", "mobilenet_v3_large", "resnet50", "efficientnet_b0", "densenet121", "squeezenet1_1", "shufflenet_v2_x1_0",
            "vgg16", "regnet_y_400mf", "convnext_tiny", "resnet18_f", "resnet18_f_qop", "resnet18_f_qdq", "mobilenet_v2_qop", "mobilenet_v2_qdq", "unet"]
    cases = [(n, "scene.png") for n in pics] + [
        ("r3d_18", "scene.png"), ("ssdlite", "scene.png"), ("seq_classifier", "seq_classifier.txt"), ("seq_tagger", "seq_tagger.csv"),
        ("tcn", "tcn.csv"), ("vae", "../digit7.png"), ("ctrl_flow", "ctrl_flow.csv"), ("ops_zoo", "ops_zoo.csv"), ("scan_3d", "scan_3d.csv"),
    ]
    rows = []
    for name, inp in cases:
        if names and name not in names:
            continue
        m = os.path.join(R, name + ".onnx")
        if not os.path.exists(m):
            print("missing", m); continue
        try:
            r = rust(m, os.path.join(R, inp))
        except subprocess.CalledProcessError as e:
            print(f"{name:22s} FAILED: {e.stderr.strip()[-300:]}"); rows.append((name, None, None, None, None)); continue
        feeds = {i["name"]: (i["shape"], i["values"]) for i in r["inputs"]}
        model = onnx.load(m, load_external_data=False)
        inits = {t.name: t for t in model.graph.initializer}
        quant = any(n.op_type in ("QuantizeLinear", "QLinearConv") for n in model.graph.node)
        opts = ort.SessionOptions()
        if quant:
            # The graph as written (no fusing of Q/DQ pairs into integer kernels), as the reference.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s = ort.InferenceSession(m, opts, providers=["CPUExecutionProvider"])
        types = {i.name: i.type for i in s.get_inputs()}
        f = {n: np.array(v, dtype=np.int64 if "int" in types[n] else np.float32).reshape(shape) for n, (shape, v) in feeds.items()}
        refs = s.run(None, f)
        worst, worst_lsb, worst_abs = 0.0, 0.0, 0.0
        for o, ref in zip(r["outputs"], refs):
            got = np.array(o["values"], dtype=np.float32)
            ref = np.asarray(ref, dtype=np.float32).reshape(-1)
            if got.shape != ref.shape:
                print(f"  {name}: output {o['name']} has {got.size} values, onnxruntime {ref.size}"); worst = float("inf"); continue
            if got.size == 0:
                continue
            diff = float(np.max(np.abs(got - ref)))
            worst_abs = max(worst_abs, diff)
            worst = max(worst, diff / (float(np.max(np.abs(ref))) or 1.0))
            if quant:
                prod = next((n for n in model.graph.node if o["name"] in n.output), None)
                if prod is not None and prod.op_type == "DequantizeLinear" and prod.input[1] in inits:
                    scale = float(numpy_helper.to_array(inits[prod.input[1]]).reshape(-1)[0])
                    worst_lsb = max(worst_lsb, diff / scale)
        rows.append((name, r["family"], r["params"], worst_abs, worst, worst_lsb if quant else None, r["best_ms"]))
        lsb = f"  ({worst_lsb:.2f} LSB)" if quant else ""
        print(f"{name:22s} {r['family']:24s} params {r['params']:>11,}  nodes {r['nodes']:>4}  max|Δ| {worst_abs:.2e}  relative {worst:.2e}{lsb}  {r['best_ms']:.1f} ms", flush=True)
    # Graph-less PyTorch files against PyTorch itself.
    for name, ref, extra in [("pickled_cnn.pt", "pickled_cnn.pt", []), ("hparams_cnn.pt", "_ref_hparams_cnn.pt", []), ("bare_cnn.pt", "_ref_hparams_cnn.pt", ["act=gelu", "pool=avg"]),
                             ("pool_zoo.pt", "pool_zoo.pt", []), ("pool_zoo2.pt", "pool_zoo2.pt", []),
                             ("pickled_resnet18.pt", "pickled_resnet18.pt", []), ("pickled_mobilenet_v2.pt", "pickled_mobilenet_v2.pt", []),
                             ("pickled_squeezenet1_1.pt", "pickled_squeezenet1_1.pt", []), ("pickled_densenet121.pt", "pickled_densenet121.pt", []),
                             ("scripted_branches.pt", "scripted_branches.pt", []), ("scripted_resnet18.pt", "scripted_resnet18.pt", []), ("scripted_mobilenet_v2.pt", "scripted_mobilenet_v2.pt", []),
                             ("pickled_transformer.pt", "pickled_transformer.pt", []), ("pickled_transformer_prenorm.pt", "pickled_transformer_prenorm.pt", [])]:
        if names and name not in names:
            continue
        m = os.path.join(R, name)
        if not os.path.exists(m):
            continue
        pic = os.path.join(HERE, "sentence.txt") if "transformer" in name else os.path.join(R, "scene.png") if (name.startswith("pickled_") and name != "pickled_cnn.pt") or name in ("scripted_resnet18.pt", "scripted_mobilenet_v2.pt") else os.path.join(HERE, "digit3.png")
        out = subprocess.run([BIN, "net", m, pic, "5"] + extra, capture_output=True, text=True)
        if out.returncode:
            print(f"{name:22s} FAILED: {out.stderr.strip()[-300:]}"); rows.append((name, None, None, None, None)); continue
        r = json.loads(out.stdout)
        (shape, v), = [(i["shape"], i["values"]) for i in r["inputs"]]
        net = (torch.jit.load if ref.startswith("scripted_") else lambda p: torch.load(p, weights_only=False))(os.path.join(R, ref)).eval()
        refv = net(torch.tensor(v, dtype=torch.long if "transformer" in name else torch.float32).reshape(shape)).detach().numpy().reshape(-1)
        got = np.array(r["outputs"][0]["values"], dtype=np.float32)
        diff = float(np.max(np.abs(got - refv)))
        rel = diff / (float(np.max(np.abs(refv))) or 1.0)
        rows.append((name + " " + " ".join(extra), r["family"], r["params"], diff, rel, None, r["best_ms"]))
        print(f"{name + ' ' + ' '.join(extra):22s} {r['family']:24s} params {r['params']:>11,}  max|Δ| {diff:.2e}  relative {rel:.2e}  (vs PyTorch)  {r['best_ms']:.2f} ms")
    # A custom class with a skip connection: no forward() in the file, so the honest answer is a refusal.
    m = os.path.join(R, "custom_residual.pt")
    if os.path.exists(m) and (not names or "custom_residual.pt" in names):
        out = subprocess.run([BIN, "net", m, os.path.join(HERE, "digit3.png"), "1"], capture_output=True, text=True)
        honest = out.returncode != 0 and "forward()" in out.stderr
        print(f"{'custom_residual.pt':22s} {'refused honestly' if honest else 'RAN A GUESSED CHAIN'}: {out.stderr.strip()[:110]}")
        if not honest:
            rows.append(("custom_residual.pt", None, None, None, None))
    bad = [x for x in rows if x[1] is None or (x[5] is None and x[4] > 1e-4) or (x[5] is not None and x[5] > 1.0001)]
    print("ALL WITHIN TOLERANCE" if not bad else f"OUT OF TOLERANCE: {[b[0] for b in bad]}")
    # After dozens of onnxruntime sessions and TorchScript / torch thread pools in one process,
    # interpreter teardown runs both libraries' static destructors in an order that can lock an
    # already-destroyed libc++ recursive_mutex (abort 134 after the summary). Nothing is left to
    # write, so flush and leave without running C++ static destructors.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if REAL:
    real_parity([a for a in sys.argv[1:] if a != "--real"])

rows = []
cases = [
    ("cnn_digits.onnx", "digit3.png", None),
    (os.path.join(RESNET, "resnet18.onnx"), os.path.join(RESNET, "pattern.png"), None),
    ("bilstm_text.onnx", "sentence.txt", None),
    ("gru_wave.onnx", "square.csv", None),
    ("mlp_digits.onnx", "digit3_8x8.csv", None),
    ("conv_autoencoder.onnx", "digit7.png", None),
    ("tiny_transformer.onnx", "sentence25.txt", None),
    ("conv1d_wave.onnx", "square.csv", None),
    ("bilstm_text_state.pt", "sentence.txt", "bilstm_text.onnx"),
    ("gru_wave_state.safetensors", "square.csv", "gru_wave.onnx"),
    ("mlp_digits_state.pt", "digit3_8x8.csv", "mlp_digits.onnx"),
    ("seq_cnn_state.pt", "digit3.png", "torch"),
]
for model, inp, twin in cases:
    m = os.path.join(HERE, model)
    if not os.path.exists(m):
        print("missing", m); continue
    r = rust(m, os.path.join(HERE, inp))
    got = np.array(r["outputs"][0]["values"], dtype=np.float32)
    feeds = {i["name"]: (i["shape"], i["values"]) for i in r["inputs"]}
    if twin == "torch":
        net = SeqCNN(); net.load_state_dict(torch.load(m)); net.eval()
        (shape, v), = feeds.values()
        ref = net(torch.tensor(v, dtype=torch.float32).reshape(shape)).detach().numpy()
    elif twin:
        t = os.path.join(HERE, twin)
        names = [i.name for i in ort.InferenceSession(t).get_inputs()]
        (shape, v), = feeds.values()
        # The state-dict graph takes [T] / [T, F]; the ONNX twin takes [T] / [1, T, F].
        shape = shape if ("tokens" in names or len(shape) == 2 and shape[0] == 1) else [1] + shape
        ref = onnx_ref(t, {names[0]: (shape, v)})
    else:
        ref = onnx_ref(m, feeds)
    ref = ref.reshape(-1)
    diff = float(np.max(np.abs(got - ref)))
    scale = float(np.max(np.abs(ref))) or 1.0
    rows.append((os.path.basename(model), r["family"], r["params"], diff, diff / scale, r["best_ms"]))
    print(f"{os.path.basename(model):28s} {r['family']:24s} params {r['params']:>9,}  max|Δ| {diff:.2e}  relative {diff / scale:.2e}  {r['best_ms']:.2f} ms")
bad = [r for r in rows if r[4] > 1e-4]
print("ALL WITHIN 1e-4" if not bad else f"OUT OF TOLERANCE: {bad}")
