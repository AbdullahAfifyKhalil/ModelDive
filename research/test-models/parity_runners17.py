"""Parity for runners round 17 (GANs and normalising flows): `modeldive gen` against the
reference PyTorch code in runners17_ref/ (numbers in expected.json from make_runners17.py).

    python3 parity_runners17.py [--real]

Tiny random-weight fixtures in native/.work/runners17/fixtures on every load path (state dict,
pickled model, TorchScript, ONNX where saved): max |ours − reference| ≤ 1e-4 on pictures,
latents and log-likelihoods; Glow inverse(forward(x)) ≈ x.
--real: the models trained by train_runners17.py (native/.work/runners17/models): the same
checks against their preds.json (StyleGAN2 / DCGAN pictures, Glow / RealNVP log-likelihoods and
bits per dimension on held-out rows).
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
FIX = os.path.join(NATIVE, ".work/runners17/fixtures")
MODELS = os.path.join(NATIVE, ".work/runners17/models")
failed = []


def ours(*args):
    r = subprocess.run([BIN, "gen", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or r.stdout[:300])
    return json.loads(r.stdout)


def flat(v):
    return [y for x in v for y in flat(x)] if isinstance(v, list) else [v]


def diff(a, b):
    a, b = flat(a), flat(b)
    if len(a) != len(b):
        return float("inf")
    return max(abs(x - y) for x, y in zip(a, b))


def report(name, d, tol=1e-4, extra=""):
    ok = d <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} max diff {d:.2e} {extra}")
    if not ok:
        failed.append(name)


def check(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name:34s} {e}")
        failed.append(name)


def suite(dirpath, exp):
    E = os.path.join(dirpath, "expected.json")
    for suf in [".pt", "_full.pt", "_ts.pt", ".onnx"]:
        f = os.path.join(dirpath, "dcgan_g" + suf)
        if os.path.exists(f) and "dcgan_g" in exp:
            check("dcgan_g" + suf, lambda f=f, suf=suf: report("dcgan_g" + suf, diff(ours(f, f"z={E}#dcgan_g.z", "values")["out"], exp["dcgan_g"]["out"])))
        f = os.path.join(dirpath, "dcgan_d" + suf)
        if os.path.exists(f) and "dcgan_d" in exp:
            check("dcgan_d" + suf, lambda f=f, suf=suf: report("dcgan_d" + suf, diff(ours(f, f"x={E}#dcgan_d.x")["out"], exp["dcgan_d"]["out"])))
    if "sg2" in exp:
        for f in ["sg2_ckpt.pt", "sg2.pt", "sg2_full.pt"]:
            p = os.path.join(dirpath, f)
            if not os.path.exists(p):
                continue
            def sg(p=p, f=f):
                d = ours(p, f"z={E}#sg2.z", "values")
                report(f"sg2 {f} picture", diff(d["out"], exp["sg2"]["out"]))
                report(f"sg2 {f} mapping w", diff(d["w"], exp["sg2"]["w"]))
                d = ours(p, f"z={E}#sg2.z", f"psi={exp['sg2']['psi']}", f"wavg={E}#sg2.w_avg", "values")
                report(f"sg2 {f} truncated", diff(d["out"], exp["sg2"]["out_psi"]))
            check("sg2 " + f, sg)
    if "glow" in exp:
        for f in ["glow.pt", "glow_full.pt"]:
            p = os.path.join(dirpath, f)
            if not os.path.exists(p):
                continue
            def gl(p=p, f=f):
                g = exp["glow"]
                d = ours(p, f"x={E}#glow.x", f"eps={E}#glow.eps", "values")
                report(f"glow {f} log p(z)", abs(d["log_p"] - g["log_p"]), max(1e-4, 1e-6 * abs(g["log_p"])))
                report(f"glow {f} log-det", abs(d["logdet"] - g["logdet"]), max(1e-4, 1e-6 * abs(g["logdet"])))
                report(f"glow {f} bits/dim", abs(d["bpd"] - g["bpd"]), 1e-4)
                report(f"glow {f} per-flow log-det", diff(d["flow_logdets"], g["flow_logdets"]), 1e-3)
                report(f"glow {f} z", diff(d["z"], g["z"]))
                report(f"glow {f} inverse(forward(x))", diff(d["rec"], g["x"]))
                report(f"glow {f} sample", diff(d["sample"], g["sample"]))
            check("glow " + f, gl)
    if "realnvp" in exp:
        for f in ["realnvp.pt", "realnvp_full.pt"]:
            p = os.path.join(dirpath, f)
            if not os.path.exists(p):
                continue
            def rn(p=p, f=f):
                r = exp["realnvp"]
                d = ours(p, f"x={E}#realnvp.x", f"zs={E}#realnvp.zs")
                report(f"realnvp {f} z", diff(d["z"], r["z"]))
                report(f"realnvp {f} log-det", diff(d["logdet"], r["logdet"]))
                report(f"realnvp {f} log p(x)", diff(d["log_prob"], r["log_prob"]))
                report(f"realnvp {f} per-layer log-det", diff([list(x) for x in zip(*r["layer_logdets"])], d["layer_logdets"]))
                report(f"realnvp {f} sample", diff(d["sample"], r["sample"]))
            check("realnvp " + f, rn)


suite(FIX, json.load(open(os.path.join(FIX, "expected.json"))))
if "--real" in sys.argv:
    pj = os.path.join(MODELS, "expected.json")
    if not os.path.exists(pj):
        print("FAIL real models: run train_runners17.py first")
        failed.append("real")
    else:
        exp = json.load(open(pj))
        suite(MODELS, exp)
        for k, v in exp.get("bpd", {}).items():
            d = ours(os.path.join(MODELS, v["file"]), f"x={pj}#bpd.{k}.x")
            report(f"real {k} bits/dim ({v['rows']} rows)", abs(d["bpd_mean"] - v["bpd"]), 1e-4, f"ours {d['bpd_mean']:.4f} ref {v['bpd']:.4f}")
print("all ok" if not failed else f"{len(failed)} failed: {', '.join(failed)}")
sys.exit(1 if failed else 0)
