"""Parity of ModelDive's encoder round two against tokenizers / transformers.

    .venv/bin/python research/test-models/parity_runners2.py [--real]

Fixtures (make_runners2.py): token ids of every tok_* folder on the multilingual set, and the
outputs of every tiny model folder (DeBERTa-v2/v3, MPNet, ModernBERT, BERT relative, GGUF BERT).
--real: real tokenizers in native/.work/runners2/real_tok (albert-base-v2, xlm-roberta-base,
deberta-v3-xsmall spm.model, bert-base-multilingual-cased) against transformers' AutoTokenizer.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners2")
WORK = os.path.join(NATIVE, ".work", "runners2")
sys.path.insert(0, ROOT)
from make_runners2 import MULTI  # noqa: E402

EXTRA = MULTI + [
    "Ceci est une phrase en français, avec des accents: é è ê ë à ç.",
    "¿Dónde está la biblioteca? ¡Aquí!",
    "Привет, как дела? Всё хорошо.",
    "Γειά σου Κόσμε",
    "Tiếng Việt có dấu: Hà Nội, Sài Gòn.",
    "עברית: שלום לכולם",
    "தமிழ் மொழி অসমীয়া বাংলা",
    "I'm can't won't they're y'all",
    "C++ and C# and F# — 3.14159 × 2 ≈ 6.28; 10^6",
    "URLs: https://huggingface.co/models?search=bert&sort=downloads",
    "[MASK] at the start, and in the [MASK] middle",
]


def tok_ids(folder, lines):
    path = os.path.join(WORK, "lines.txt")
    open(path, "w").write("\n".join(l.replace("\n", "\\n").replace("\t", "\\t") for l in lines) + "\n")
    out = subprocess.run([BIN, "enc-tokenize", folder, path], capture_output=True, text=True, check=True).stdout
    return json.loads(out)["rows"]


def fixtures_tok():
    bad = 0
    for name in sorted(os.listdir(FIX)):
        if not name.startswith("tok_"):
            continue
        exp = json.load(open(os.path.join(FIX, name, "expected.json")))
        got = tok_ids(os.path.join(FIX, name), [r["text"] for r in exp["rows"]])
        miss = sum(g != r["ids"] for g, r in zip(got, exp["rows"]))
        bad += miss
        print(f"{name:22} {len(got) - miss}/{len(got)} identical")
    return bad


def run(model, text):
    out = subprocess.run([BIN, "encode", model, text], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def rel(a, b):
    scale = max(max(abs(x) for x in b), 1e-6)
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def fixtures_models():
    worst = 0.0
    for name in sorted(os.listdir(FIX)):
        if name.startswith("tok_"):
            continue
        folder = os.path.join(FIX, name)
        exp = json.load(open(os.path.join(folder, "expected.json")))
        model = os.path.join(folder, "model.gguf") if os.path.exists(os.path.join(folder, "model.gguf")) else folder
        w = 0.0
        for row in exp["rows"]:
            got = run(model, row["text"])
            assert got["ids"] == row["ids"], (name, got["ids"], row["ids"])
            want = row["pooled"] if exp["task"] == "embed" else row["logits"]
            w = max(w, rel(got["output"], want))
        quant = "q8_0" in name  # 8-bit activations against an f32-activation reference
        print(f"{name:22} {exp['task']:9} max rel {w:.2e}" + ("  (quantised; limit 1e-3)" if quant else ""))
        worst = max(worst, w / 10 if quant else w)
    return worst


def real_tok():
    from transformers import AutoTokenizer
    bad = 0
    for name in ["albert", "xlmr", "debv3", "mbert"]:
        folder = os.path.join(WORK, "real_tok", name)
        ref = AutoTokenizer.from_pretrained(folder)
        lines = [l.replace("[MASK]", ref.mask_token or "[MASK]") for l in EXTRA]
        want = [ref(l)["input_ids"] for l in lines]
        got = tok_ids(folder, lines)
        miss = [(l, g, w) for l, g, w in zip(lines, got, want) if g != w]
        bad += len(miss)
        print(f"real {name:8} {len(lines) - len(miss)}/{len(lines)} identical")
        for l, g, w in miss[:3]:
            print("   ", repr(l[:50]), "\n     got ", ref.convert_ids_to_tokens(g)[:40], "\n     want", ref.convert_ids_to_tokens(w)[:40])
    return bad


if __name__ == "__main__":
    bad = fixtures_tok()
    worst = fixtures_models()
    if "--real" in sys.argv:
        bad += real_tok()
    print("token mismatches", bad, "worst", f"{worst:.2e}")
    sys.exit(0 if bad == 0 and worst < 1e-4 else 1)
