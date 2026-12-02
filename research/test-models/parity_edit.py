"""Parity of ModelDive's model editing with torch, tensor by tensor.

    .venv/bin/python research/test-models/parity_edit.py

For every recipe of make_edit.py: `modeldive edit MODEL apply` writes an f32 copy; every tensor
of it must equal the torch-edited state dict (≤1e-5), the config must carry the same structural
keys, transformers must load the copy (Llama-compatible bias bake included) and give the logits of
the torch reference. Also checks the ROME / MEMIT closed forms through `cargo test`'s fixture and a
llama.cpp control vector written by `modeldive edit … control_vector`.
"""
import json, os, shutil, subprocess, sys
import torch
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_edit as me  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "../.."))
BIN = os.path.join(ROOT, "native/target/release/modeldive")
WORK = os.path.join(ROOT, "native/.work/edit/parity")
MODEL = os.path.join(me.OUT, "model")
TOL = 1e-5


def run(*args):
    env = dict(os.environ, MODELDIVE_QUIET="1", MODELDIVE_SETTINGS_DIR=os.path.join(ROOT, "native/.work/edit/settings"))
    r = subprocess.run([BIN, *args], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"modeldive {' '.join(args[:3])} failed:\n{r.stdout}\n{r.stderr}")
    return json.loads(r.stdout)


def main():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(MODEL, "tokenizer.json"))
    sd0 = load_file(os.path.join(MODEL, "model.safetensors"))
    cfg0 = json.load(open(os.path.join(MODEL, "config.json")))
    m = me.build(dict(sd0), dict(cfg0))
    worst = 0.0
    fails = 0
    for case in me.CASES:
        out = os.path.join(WORK, case["name"])
        edits = json.loads(json.dumps(case["edits"]).replace('"@model"', json.dumps(MODEL)))
        recipe = {"edits": edits, "dtype": "f32", "evaluate": False, "calibration_windows": 4}
        run("edit", MODEL, "apply", json.dumps(recipe), f"output={out}")
        sd, cfg, steer = me.reference(case, dict(sd0), dict(cfg0), m, tok, MODEL)
        got = load_file(os.path.join(out, "model.safetensors"))
        gcfg = json.load(open(os.path.join(out, "config.json")))
        if set(got) != set(sd):
            print(f"  {case['name']}: tensor names differ: only ours {sorted(set(got) - set(sd))[:4]}, only torch {sorted(set(sd) - set(got))[:4]}")
            fails += 1
            continue
        d = max(float((got[k].float() - sd[k].float()).abs().max()) for k in sd)
        for k in ["num_hidden_layers", "num_attention_heads", "intermediate_size", "head_dim", "tie_word_embeddings", "model_type", "attention_bias", "mlp_bias"]:
            if k in cfg and gcfg.get(k) != cfg[k]:
                print(f"  {case['name']}: config {k} = {gcfg.get(k)} (torch {cfg[k]})")
                fails += 1
        # transformers loads the copy (Qwen2 drops a down_proj bias it does not know: then compare with runtime steering).
        if cfg.get("model_type") == "qwen2" and any(k.endswith("mlp.down_proj.bias") for k in got):
            plain = {k: v for k, v in got.items() if not k.endswith("mlp.down_proj.bias")}
            lt = me.logits(me.build(plain, gcfg), steer)
        else:
            lt = me.logits(me.build(dict(got), gcfg))
        ref = me.logits(me.build(sd, cfg)) if not (cfg.get("model_type") == "qwen2" and steer is not None) else me.logits(m, steer)
        dl = float((lt - ref).abs().max())
        ok = d <= TOL and dl <= 1e-4
        fails += 0 if ok else 1
        worst = max(worst, d)
        print(f"{'ok ' if ok else 'BAD'} {case['name']:<14} max |Δw| {d:.2e}   transformers on the copy: max |Δlogit| {dl:.2e}")
        shutil.rmtree(out, ignore_errors=True)
    # Control vector: llama.cpp layout, read back with gguf-py if present, else our reader.
    cv = os.path.join(WORK, "cv.gguf")
    r = run("edit", MODEL, "control_vector", f"output={cv}", "towards=" + me.TOWARDS[0], "away=" + me.AWAY[0], "layer=1", "strength=2")
    v = (me.hidden_last(m, tok, [me.TOWARDS[0]], 2) - me.hidden_last(m, tok, [me.AWAY[0]], 2)) * 2.0
    try:
        import gguf  # noqa: F401
        from gguf import GGUFReader
        rd = GGUFReader(cv)
        arch = bytes(rd.fields["general.architecture"].parts[-1]).decode()
        t = {x.name: torch.tensor(x.data.copy()) for x in rd.tensors}
        dv = float((t["direction.2"].double() - v).abs().max())
        print(f"{'ok ' if dv < 1e-4 and arch == 'controlvector' else 'BAD'} control vector (gguf-py): arch {arch}, direction.2 max diff {dv:.2e}")
        fails += 0 if dv < 1e-4 else 1
    except ImportError:
        print(f"ok  control vector written ({r['bytes']} bytes); gguf-py not installed, read back by cargo test")
    r = subprocess.run(["cargo", "test", "--release", "-q", "-p", "modeldive-engine", "--test", "edit", "--", "closed_forms", "--nocapture"], cwd=os.path.join(ROOT, "native"), capture_output=True, text=True,
                       env=dict(os.environ, PATH=os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin") + ":" + os.environ["PATH"]))
    lines = [l for l in r.stdout.splitlines() if "ΔW" in l]
    print(("ok  " if r.returncode == 0 else "BAD ") + "; ".join(lines))
    fails += 0 if r.returncode == 0 else 1
    shutil.rmtree(WORK, ignore_errors=True)
    print(f"\n{len(me.CASES)} edit recipes, worst weight difference {worst:.2e}; {'all match' if fails == 0 else f'{fails} failures'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
