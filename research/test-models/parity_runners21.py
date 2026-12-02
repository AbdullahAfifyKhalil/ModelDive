"""Rectified-flow transformer parity (runners round twenty-one): ModelDive's `sd` command
against diffusers for SD3 / SD3.5 / Flux.

    .venv/bin/python research/test-models/parity_runners21.py          # tiny random pipelines
    .venv/bin/python research/test-models/parity_runners21.py --real   # + a real model, if one is set up

Tiny: whole pipelines built by `make_runners21.py pipes` (SD3 with and without T5, SD3.5 with
QK-norm and dual attention, Flux dev with guidance, Flux schnell) — the same seed must give
the same final latent (relative max difference) and picture (8-bit levels). Also runs
`cargo test --test sd_runners21` (transformer / VAE / scheduler fixtures, both weight layouts).
Real: native/.work/runners21/real/cases.json when present (none is fetched by default).
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
WORK = os.path.join(NATIVE, ".work", "runners21")


def load_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(np.int32)


def ours(model, out, opts, dump, base=None):
    os.makedirs(dump, exist_ok=True)
    for f in os.listdir(dump):
        os.remove(os.path.join(dump, f))
    env = dict(os.environ, MODELDIVE_SD_DUMP=dump, MODELDIVE_SETTINGS_DIR=os.path.join(WORK, "settings"))
    if base:
        env["MODELDIVE_FLOW_BASE"] = base
    t = time.time()
    r = subprocess.run([BIN, "sd", model, out, json.dumps(opts)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"sd failed: {r.stderr or r.stdout}")
    info = json.loads(r.stdout)
    info["wall"] = time.time() - t
    files = sorted(f for f in os.listdir(dump) if f.endswith(".f32"))
    info["latent"] = np.fromfile(os.path.join(dump, files[-1]), dtype=np.float32)
    return info


def run_cases(cases, label, lat_tol, px_tol):
    worst_lat, worst_px, ok = 0.0, 0, True
    for c in cases:
        out = os.path.join(WORK, "ours_" + c["tag"] + ".png")
        opts = {"prompt": c["prompt"], "steps": c["steps"], "guidance": c["guidance"], "seed": c["seed"], "width": c["size"], "height": c["size"], "t5_len": c["t5_len"]}
        if c.get("negative"):
            opts["negative"] = c["negative"]
        if c.get("init"):
            opts.update(init=c["init"], strength=c["strength"])
        info = ours(c["model"], out, opts, os.path.join(WORK, "dump"), c.get("base"))
        ref = np.load(c["latent"]).reshape(-1)
        lat = float(np.abs(info["latent"] - ref).max() / max(np.abs(ref).max(), 1e-6))
        a, b = load_png(out), load_png(c["png"])
        d = np.abs(a - b)
        good = lat <= lat_tol and d.max() <= px_tol
        ok &= good
        worst_lat, worst_px = max(worst_lat, lat), max(worst_px, int(d.max()))
        print(f"{label} {c['tag']:<22} {info['family']:<20} latent rel {lat:.2e}  pixels max {d.max()} mean {d.mean():.3f}  {info['seconds_per_step']*1000:.1f} ms/step  {'ok' if good else 'FAIL'}")
    return ok, worst_lat, worst_px


def main():
    ok = True
    r = subprocess.run(["cargo", "test", "--release", "-q", "-p", "modeldive-engine", "--test", "sd_runners21"], cwd=NATIVE, capture_output=True, text=True,
                       env=dict(os.environ, PATH=os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin") + ":" + os.environ["PATH"]))
    print("cargo test sd_runners21:", "ok" if r.returncode == 0 else "FAIL\n" + r.stdout[-2000:] + r.stderr[-2000:])
    ok &= r.returncode == 0
    path = os.path.join(WORK, "tiny", "cases.json")
    if not os.path.exists(path):
        raise SystemExit("Run make_runners21.py pipes first")
    good, wl, wp = run_cases(json.load(open(path)), "tiny", 1e-4, 2)
    ok &= good
    print(f"tiny: worst latent rel {wl:.2e}, worst pixel {wp}")
    if "--real" in sys.argv:
        rp = os.path.join(WORK, "real", "cases.json")
        if os.path.exists(rp):
            good, wl, wp = run_cases(json.load(open(rp)), "real", 5e-3, 3)
            ok &= good
        else:
            print("real: no real SD3 / Flux model set up (see research/coverage.md) — skipped")
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
