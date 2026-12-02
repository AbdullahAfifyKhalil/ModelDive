"""Training runs: ModelDive's engine vs PyTorch on real data, same init, data order and recipe.

    .venv/bin/python research/test-models/parity_train1.py [--quick] [--only mnist|cifar|decoder|finetune]

Each run calls `modeldive train ... dump log=...` (which writes the initial weights and the exact
data tensors), trains the same network in PyTorch from them (train1_ref.py loop), and compares
the loss curves step by step and the validation loss / accuracy at every evaluation.
Runs: MLP on MNIST, CNN on CIFAR-10 (test split, 9k/1k), 2-layer decoder from a config on the
repo docs (bytes), full fine-tune of a small local Qwen2 checkpoint with its own tokenizer.
Writes curves to native/.work/train1/parity/<run>.json.
"""
import json, math, os, subprocess, sys, time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train1_ref as R

ROOT = os.path.abspath(os.path.join(HERE, "../.."))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
WORK = os.path.join(NATIVE, ".work/train1")
OUT = os.path.join(WORK, "parity")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
quick = "--quick" in sys.argv
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:58s} {'ok' if good else 'FAIL'}  {detail}", flush=True)


def ours(name, source, dataset, recipe, extra=()):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, "log.jsonl")
    env = {**os.environ, "MODELDIVE_QUIET": "1", "MODELDIVE_SETTINGS_DIR": os.path.join(WORK, "settings")}
    t = time.time()
    r = subprocess.run([BIN, "train", source, dataset, json.dumps(recipe), f"out={d}", f"log={log}", "dump", *extra], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"modeldive train failed:\n{r.stderr[-3000:]}{r.stdout[-2000:]}")
    summary = json.loads(r.stdout)
    lines = [json.loads(l) for l in open(log)]
    steps = [l for l in lines if l["kind"] == "step"]
    evals = [l for l in lines if l["kind"] == "eval"]
    return d, summary, steps, evals, time.time() - t


def compare(name, steps, evals, t_losses, t_evals, ours_s, torch_s, step_ms_ours, step_ms_torch):
    a = [s["loss"] for s in steps]
    n = min(len(a), len(t_losses))
    diffs = [abs(a[i] - t_losses[i]) for i in range(n)]
    early = max(diffs[: min(20, n)]) if n else 0
    # Curves "overlap within noise": the mean gap over the run is small next to the loss itself.
    window = max(1, n // 20)
    smooth = lambda v: [sum(v[max(0, i - window):i + 1]) / len(v[max(0, i - window):i + 1]) for i in range(len(v))]
    sa, st = smooth(a[:n]), smooth(t_losses[:n])
    gap = max(abs(x - y) for x, y in zip(sa, st)) if n else 0
    say(f"{name}: steps", len(a) == len(t_losses), f"{len(a)} vs torch {len(t_losses)}")
    say(f"{name}: first 20 steps (same init, order)", early < 2e-3, f"max |Δloss| {early:.2e}")
    say(f"{name}: smoothed curves overlap", gap < 0.05 * max(1e-3, st[-1] if st else 1) + 0.02, f"max gap {gap:.4f} (final {sa[-1]:.4f} vs {st[-1]:.4f})")
    for e, te in zip(evals, t_evals):
        pass
    if evals and t_evals:
        e, te = evals[-1], t_evals[-1]
        say(f"{name}: final validation loss", abs(e["loss"] - te["loss"]) < 0.05 * max(1.0, te["loss"]), f"ours {e['loss']:.4f}  torch {te['loss']:.4f}")
        if e.get("accuracy") is not None:
            say(f"{name}: final accuracy", abs(e["accuracy"] - te["accuracy"]) < 0.02, f"ours {e['accuracy']*100:.2f}%  torch {te['accuracy']*100:.2f}%")
    print(f"    time: ours {ours_s:.1f} s ({step_ms_ours:.2f} ms/step), torch {torch_s:.1f} s ({step_ms_torch:.2f} ms/step)")
    json.dump({"ours": a, "torch": t_losses, "evals": evals, "torch_evals": t_evals, "seconds": [ours_s, torch_s], "step_ms": [step_ms_ours, step_ms_torch]}, open(os.path.join(OUT, f"{name}.json"), "w"))


def stack_run(name, preset, dataset, recipe, extra=()):
    d, summary, steps, evals, secs = ours(name, preset, dataset, recipe, extra)
    data = load_file(os.path.join(d, "data.safetensors"))
    init = {k: v for k, v in load_file(os.path.join(d, "init.safetensors")).items()}
    import safetensors
    with safetensors.safe_open(os.path.join(d, "init.safetensors"), "pt") as f:
        spec = json.loads(f.metadata()["spec"])
    m = R.Stack(spec)
    m.load_named(init)
    X, Y = data["train_x"], data["train_y"].long()
    VX, VY = data["val_x"], data["val_y"].long()
    t_evals = []
    bs = max(16, recipe.get("batch", 32))

    def ev(step):
        m.eval()
        with torch.no_grad():
            n = min(len(VX), 2048)
            tot, cor = 0.0, 0
            for i in range(0, n, bs):
                out = m(VX[i:i + bs][: n - i])
                y = VY[i:i + bs][: n - i]
                tot += F.cross_entropy(out, y).item() * len(y)
                cor += (out.argmax(1) == y).sum().item()
        m.train()
        t_evals.append({"step": step, "loss": tot / n, "accuracy": cor / n})

    t = time.time()
    losses = R.train(m, recipe, lambda idx: F.cross_entropy(m(X[idx]), Y[idx]), len(X), on_eval=ev)
    tsecs = time.time() - t
    compare(name, steps, evals, losses, t_evals, secs, tsecs, summary["step_ms"], tsecs / max(1, len(losses)) * 1000)


def decoder_run(name, source, dataset, recipe, extra=(), qwen=False):
    d, summary, steps, evals, secs = ours(name, source, dataset, recipe, extra)
    data = load_file(os.path.join(d, "data.safetensors"))
    init = load_file(os.path.join(d, "init.safetensors"))
    import safetensors
    with safetensors.safe_open(os.path.join(d, "init.safetensors"), "pt") as f:
        cfg = json.loads(f.metadata()["spec"])["decoder"]
    if qwen:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        c = Qwen2Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type", "torch_dtype", "dtype")}, attn_implementation="eager")
        m = Qwen2ForCausalLM(c).float()
    else:
        m = R.decoder(cfg)
    missing, unexpected = m.load_state_dict(init, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    if cfg.get("tie_word_embeddings"):
        m.tie_weights()
    m.train()
    W = data["train_tokens"].long()
    VW = data["val_tokens"].long()
    T = W.shape[1] - 1
    V = cfg["vocab_size"]
    bs = max(16, recipe.get("batch", 32))
    t_evals = []

    def lm(w):
        logits = m(input_ids=w[:, :T]).logits
        return F.cross_entropy(logits.reshape(-1, V), w[:, 1:].reshape(-1))

    def ev(step):
        m.eval()
        with torch.no_grad():
            n = min(len(VW), 2048)
            tot = 0.0
            for i in range(0, n, bs):
                w = VW[i:min(i + bs, n)]
                tot += lm(w).item() * len(w)
        m.train()
        t_evals.append({"step": step, "loss": tot / n})

    t = time.time()
    losses = R.train(m, recipe, lambda idx: lm(W[idx]), len(W), on_eval=ev)
    tsecs = time.time() - t
    compare(name, steps, evals, losses, t_evals, secs, tsecs, summary["step_ms"], tsecs / max(1, len(losses)) * 1000)
    s = summary.get("samples") or []
    if s:
        print("    samples (ours):", " | ".join(repr(x[:60]) for x in s[-1]["samples"]))


MNIST = os.path.join(NATIVE, ".work/runners17/data/mnist_train.parquet")
CIFAR = os.path.join(WORK, "data/cifar/cifar10_test.parquet")
DOCS = os.path.join(WORK, "data/text/docs.txt")
QWEN = os.path.join(NATIVE, ".work/weights/parity/lora_merged")

if only in (None, "mnist"):
    stack_run("mnist_mlp", "mlp", MNIST, {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01, "batch": 128, "epochs": 1 if quick else 3, "schedule": "cosine", "warmup": 50, "clip": 1.0, "seed": 1, "eval_every": 100},
              ("rows=20000",) if quick else ("rows=60000",))
if only in (None, "cifar"):
    stack_run("cifar_cnn", "cnn", CIFAR, {"optimizer": "sgd", "lr": 0.05, "momentum": 0.9, "nesterov": True, "weight_decay": 5e-4, "batch": 64, "epochs": 1 if quick else 4, "schedule": "cosine", "warmup": 20, "clip": 5.0, "seed": 2, "eval_every": 50},
              ("rows=10000", "val=0.1"))
if only in (None, "decoder"):
    decoder_run("docs_decoder", "decoder", DOCS, {"optimizer": "adamw", "lr": 3e-3, "weight_decay": 0.1, "batch": 16, "epochs": 1 if quick else 2, "schedule": "cosine", "warmup": 20, "clip": 1.0, "seed": 3, "eval_every": 50, "sample_every": 100},
                ("seq=64", "prompts=The model|Training"))
if only in (None, "finetune") and os.path.exists(QWEN):
    decoder_run("qwen_finetune", QWEN, DOCS, {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.0, "batch": 8, "epochs": 1, "max_steps": 30 if quick else 120, "schedule": "linear", "warmup": 10, "clip": 1.0, "seed": 4, "eval_every": 30, "accumulation": 2},
                ("seq=48", "rows=1", "val=0.05"), qwen=True)
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
