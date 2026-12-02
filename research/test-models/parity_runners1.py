"""Parity of ModelDive's native encoder runner against transformers.

    .venv/bin/python research/test-models/parity_runners1.py [--real]

Tiny fixtures: every folder in native/crates/engine/tests/fixtures/runners1 (expected.json was
written by make_runners1.py from transformers). --real also checks
sentence-transformers/all-MiniLM-L6-v2 in native/.work/runners1/models/minilm (mean pooling +
normalise, computed here with transformers) and a few STS-style similarities.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners1")


def run(model, text, pair=None):
    args = [BIN, "encode", model, text] + ([pair] if pair else [])
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def rel(a, b):
    scale = max(max(abs(x) for x in b), 1e-6)
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def tiny():
    worst = 0.0
    for name in sorted(os.listdir(FIX)):
        folder = os.path.join(FIX, name)
        exp = json.load(open(os.path.join(folder, "expected.json")))
        r_name = 0.0
        for row in exp["rows"]:
            got = run(folder, row["text"])
            assert got["ids"] == row["ids"], (name, got["ids"], row["ids"])
            out = got["output"]
            if exp["task"] == "qa":
                out = out[0::2] + out[1::2]
            want = row["pooled"] if exp["task"] == "embed" else row["logits"]
            r_name = max(r_name, rel(out, want))
        print(f"{name:16} {exp['task']:9} max rel {r_name:.2e}")
        worst = max(worst, r_name)
    return worst


def real():
    import torch
    from transformers import AutoModel, AutoTokenizer
    folder = os.path.join(NATIVE, ".work", "runners1", "models", "minilm")
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder).eval()
    sents = ["A man is playing a guitar.", "A person plays an instrument.", "The stock market fell sharply today.", "Café au lait, s'il vous plaît — naïve résumé!"]
    worst, ours = 0.0, []
    for s in sents:
        enc = tok(s, return_tensors="pt")
        with torch.no_grad():
            h = model(**enc).last_hidden_state[0]
        ref = torch.nn.functional.normalize(h.mean(0), dim=0).tolist()
        got = run(folder, s)
        assert got["ids"] == enc["input_ids"][0].tolist(), (s, got["ids"])
        worst = max(worst, rel(got["output"], ref))
        ours.append(got["output"])
    cos = lambda a, b: sum(x * y for x, y in zip(a, b))
    print(f"all-MiniLM-L6-v2 embed max rel {worst:.2e}; cos(guitar, instrument)={cos(ours[0], ours[1]):.3f} cos(guitar, market)={cos(ours[0], ours[2]):.3f}")
    return worst


if __name__ == "__main__":
    w = tiny()
    if "--real" in sys.argv:
        w = max(w, real())
    print("worst", f"{w:.2e}")
    sys.exit(0 if w < 1e-4 else 1)
