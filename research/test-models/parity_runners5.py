"""Parity of ModelDive's recurrent language models (round five): Mamba, Mamba-2, RWKV 4/5.2/6/7.

    .venv/bin/python research/test-models/parity_runners5.py [--real]

Default: every tiny fixture of make_runners5.py through `modeldive run-ids` — logits for every
prompt position in one pass ("full") and the same prompt fed one token at a time through the
recurrent state ("steps"), relative to the largest reference logit, plus the greedy
continuation (teacher-forced through the state, each argmax checked). Then the RWKV World
tokenizer with the full vocabulary from the `rwkv` package against its TRIE_TOKENIZER.
--real: state-spaces/mamba-130m-hf (native/.work/runners5/models/mamba-130m-hf) against
transformers: logits at every position of a sentence, step-wise logits, a 24-token greedy
generation, and perplexity on a short text (ours vs exp(mean NLL) from transformers).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners5")
REAL = os.path.join(NATIVE, ".work", "runners5", "models", "mamba-130m-hf")
TOL = 1e-4
CASES = [("mamba_hf", ""), ("mamba_orig", ""), ("mamba_gguf", "model.gguf"), ("mamba2_hf", ""), ("rwkv4_hf", ""), ("rwkv4_pth", "model.pth"), ("rwkv5_pth", "model.pth"), ("rwkv6_pth", "model.pth"), ("rwkv7_pth", "model.pth")]
TEXT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal type, "
        "oil-based ink and a wooden screw press. Books became cheaper, literacy spread, and ideas travelled faster than ever before.")


def tool(*args):
    out = subprocess.run([BIN, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:] or out.stdout[-800:])
    return json.loads(out.stdout)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-6))


def run_ids(model, prompt, more=()):
    d = tool("run-ids", model, ",".join(map(str, prompt)), ",".join(map(str, more)))
    return np.asarray(d["logits"], np.float32).reshape(-1, d["vocab"])


def tiny():
    bad = []
    rows = []
    for name, f in CASES:
        path = os.path.join(FIX, name, f) if f else os.path.join(FIX, name)
        e = json.load(open(os.path.join(FIX, name, "expected.json")))
        p, g = e["prompt"], e["greedy"]
        full = run_ids(path, p)
        steps = run_ids(path, p[:1], p[1:])
        teacher = run_ids(path, p, g[:-1])
        ours = [int(np.argmax(teacher[len(p) - 1 + i])) for i in range(len(g))]
        rf, rs = rel(full, e["full"]), rel(steps, e["steps"])
        same = ours == g
        rows.append(f"  {name:11s} full {rf:.2e}  steps {rs:.2e}  greedy {'same' if same else 'DIFFERENT'}")
        if rf > TOL or rs > TOL or not same:
            bad.append(name)
    print("tiny random-weight models (relative to the largest logit):")
    print("\n".join(rows))
    return bad


def world_tokenizer():
    import rwkv
    from rwkv.rwkv_tokenizer import TRIE_TOKENIZER
    vocab = os.path.join(os.path.dirname(rwkv.__file__), "rwkv_vocab_v20230424.txt")
    ref = TRIE_TOKENIZER(vocab)
    texts = ["Hello world", "The quick brown fox jumps over the lazy dog.", "  spaces\tand\nnewlines  ", "مرحبا بالعالم، كيف حالك؟", "日本語のテキストと中文", "emoji 🙂👍🏽 and ½ ∑ ≠", "def f(x):\n    return x**2  # square", TEXT]
    with tempfile.TemporaryDirectory(dir=os.path.join(NATIVE, ".work", "runners5")) as d:
        shutil.copy(os.path.join(FIX, "rwkv7_pth", "model.pth"), d)
        shutil.copy(vocab, d)
        bad = 0
        for t in texts:
            tf = os.path.join(d, "t.txt")
            open(tf, "w", encoding="utf-8").write(t)
            got = tool("tokenize", os.path.join(d, "model.pth"), tf)
            want = ref.encode(t)
            ok = got["ids"] == want and got["decoded"] == t
            bad += not ok
        print(f"World tokenizer (full 65 529-token vocabulary): {len(texts) - bad}/{len(texts)} texts identical (ids and round trip)")
    return ["world_tok"] if bad else []


def real():
    import torch
    from transformers import AutoTokenizer, MambaForCausalLM
    if not os.path.exists(os.path.join(REAL, "model.safetensors")):
        print("real: mamba-130m-hf not found, skipped")
        return []
    tok = AutoTokenizer.from_pretrained(REAL)
    model = MambaForCausalLM.from_pretrained(REAL, torch_dtype=torch.float32).eval()
    ids = tok(TEXT[:120])["input_ids"]
    bad = []
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].numpy()
        g = model.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False)[0, len(ids):].tolist()
        full_ids = tok(TEXT)["input_ids"]
        out = model(torch.tensor([full_ids]), labels=torch.tensor([full_ids]))
        ppl_ref = float(torch.exp(out.loss))
    full = run_ids(REAL, ids)
    steps = run_ids(REAL, ids[:1], ids[1:])
    teacher = run_ids(REAL, ids, g[:-1])
    ours = [int(np.argmax(teacher[len(ids) - 1 + i])) for i in range(len(g))]
    rf, rs = rel(full, ref), rel(steps, ref)
    top1 = float(np.mean(np.argmax(full, -1) == np.argmax(ref, -1)))
    print(f"real mamba-130m-hf ({len(ids)} tokens): full {rf:.2e}, steps {rs:.2e}, top-1 agreement {top1:.3f}, 24-token greedy {'same' if ours == g else 'DIFFERENT'}")
    print("  reference continuation:", repr(tok.decode(g)))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=os.path.join(NATIVE, ".work", "runners5")) as f:
        f.write(TEXT)
    p = tool("inspect", REAL, "perplexity", f.name)
    os.unlink(f.name)
    print(f"  perplexity on the sample text: ours {p['perplexity']:.4f} ({p['tokens']} tokens), transformers {ppl_ref:.4f}")
    if rf > TOL or rs > TOL or ours != g or abs(p["perplexity"] - ppl_ref) / ppl_ref > 1e-3:
        bad.append("mamba-130m-hf")
    return bad


if __name__ == "__main__":
    bad = tiny() + world_tokenizer()
    if "--real" in sys.argv:
        bad += real()
    print("FAILED: " + ", ".join(bad) if bad else "all match")
    sys.exit(1 if bad else 0)
