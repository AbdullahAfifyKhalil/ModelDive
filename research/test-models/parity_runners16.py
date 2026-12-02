"""Parity for runners round 16 (graph neural networks): ModelDive's `modeldive gnn` against
PyTorch Geometric.

    python3 parity_runners16.py [--real]

Without --real: every tiny random-weight fixture in native/.work/runners16/fixtures
(make_runners16.py) on all four load paths (state dict, pickled model, TorchScript, ONNX), max
|ours − PyG| ≤ 1e-4 on the outputs (and GAT attention, link scores).
--real: the models trained by train_runners16.py — identical argmax on every Cora node / MUTAG
graph / Karate member, the test accuracy, and the link-prediction AUC on the held-out edges.
Needs only the release binary (no torch): PyG's numbers are in expected.json / preds.json.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
FIX = os.path.join(NATIVE, ".work/runners16/fixtures")
MODELS = os.path.join(NATIVE, ".work/runners16/models")
failed = []


def ours(*args):
    r = subprocess.run([BIN, "gnn", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or r.stdout[:300])
    return json.loads(r.stdout)


def flat(v):
    return [y for x in v for y in flat(x)] if isinstance(v, list) else [v]


def report(name, ok, extra):
    print(f"{'ok  ' if ok else 'FAIL'} {name:28s} {extra}")
    if not ok:
        failed.append(name)


exp = json.load(open(os.path.join(FIX, "expected.json")))
for name, rec in exp["models"].items():
    data = os.path.join(FIX, "expected.json#" + ("batch" if rec["task"] == "graph" else "graph"))
    for suf in [".pt", "_full.pt", "_ts.pt", ".onnx"]:
        f = os.path.join(FIX, name + suf)
        if not os.path.exists(f):
            continue
        try:
            extra = ["values"]
            if "pairs" in rec:
                extra.append("pairs=" + ",".join(f"{a}-{b}" for a, b in rec["pairs"]))
            d = ours(f, data, *extra)
        except Exception as e:  # noqa: BLE001
            report(name + suf, False, str(e))
            continue
        diff = max(abs(a - b) for a, b in zip(d["out"], flat(rec["out"])))
        ok = diff <= 1e-4 and len(d["out"]) == len(flat(rec["out"]))
        note = f"max diff {diff:.2e}  {d['model']}"
        if "scores" in rec:
            sd = max(abs(a - b) for a, b in zip(d["scores"], rec["scores"]))
            ok &= sd <= 1e-4
            note += f"  link {sd:.1e}"
        if "alpha" in rec and "alpha" in d:
            ad = max(abs(a - b) for a, b in zip(d["alpha"], flat(rec["alpha"])))
            ok &= ad <= 1e-5
            note += f"  attention {ad:.1e}"
        report(name + suf, ok, note)

if "--real" in sys.argv:
    preds = json.load(open(os.path.join(MODELS, "preds.json")))
    for name in ["cora_gcn", "cora_gat", "cora_sage", "karate_gcn", "mutag_gin"]:
        for suf in ["_full.pt", ".pt", "_ts.pt", ".onnx"]:
            f = os.path.join(MODELS, name + suf)
            if not os.path.exists(f):
                continue
            try:
                d = ours(f, "split=test")
            except Exception as e:  # noqa: BLE001
                report(name + suf, False, str(e))
                continue
            p = preds[name]["pred"]
            same = sum(a == b for a, b in zip(d["pred"], p))
            ok = same == len(p) == len(d["pred"])
            acc = d.get("accuracy")
            report(name + suf, ok, f"argmax agree {same}/{len(p)}  ours acc {acc:.4f}  PyG test acc {preds[name]['test_acc']:.4f}  {d['run_seconds'] * 1000:.1f} ms")
    # Link prediction: scores of held-out positive and sampled negative pairs on the training graph.
    lp = preds["cora_link"]
    g = os.path.join(MODELS, "link_edges.json")
    pairs = list(zip(lp["test_pos"][0] + lp["test_neg"][0], lp["test_pos"][1] + lp["test_neg"][1]))
    for suf in ["_full.pt", ".onnx"]:
        d = ours(os.path.join(MODELS, "cora_link" + suf), "cora", "edges=" + g, "pairs=" + ",".join(f"{a}-{b}" for a, b in pairs))
        sd = max(abs(a - b) for a, b in zip(d["scores"], lp["scores"]))
        npos = len(lp["test_pos"][0])
        pos, neg = d["scores"][:npos], d["scores"][npos:]
        allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
        rank_sum = sum(i + 1 for i, (_, l) in enumerate(allv) if l == 1)
        auc = (rank_sum - npos * (npos + 1) / 2) / (npos * len(neg))
        report("cora_link" + suf, sd <= 1e-4 and abs(auc - lp["auc"]) < 1e-4, f"score diff {sd:.1e}  AUC ours {auc:.4f} PyG {lp['auc']:.4f}")

print("FAILED:", failed if failed else "none")
sys.exit(1 if failed else 0)
