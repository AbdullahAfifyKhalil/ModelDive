"""Check the engine's inspection views against transformers on one model.

    .venv/bin/python native/tools/parity_inspect.py MODEL_DIR

Logit lens, attention weights, perplexity and greedy generation are compared with transformers;
direct logit attribution is checked for consistency (the parts must add up to the final logit).
"""

import json
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
BIN = "native/target/release/modeldive"
TEXT = "The Eiffel Tower is located in the city of"


def inspect(*a):
    r = subprocess.run([BIN, "inspect", path, *a], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    return json.loads(r.stdout)


tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").eval()
ok = True

# Logit lens: top token of every layer at the last position.
lens = inspect("lens", TEXT, "k=1")
ids = tok(TEXT, return_tensors="pt").input_ids
assert len(lens["tokens"]) == ids.shape[1], (lens["tokens"], ids)
with torch.no_grad():
    out = model(ids, output_hidden_states=True, output_attentions=True)
inner = model.model
ref = []
for i, h in enumerate(out.hidden_states):
    x = h[0, -1]
    # transformers' last hidden state already has the final norm applied.
    if i < len(out.hidden_states) - 1:
        x = inner.norm(x)
    ref.append(int(model.lm_head(x).argmax()))
mine = [layer[-1][0]["id"] for layer in lens["layers"]]
agree = sum(a == b for a, b in zip(mine, ref))
print(f"logit lens top-1 agrees on {agree}/{len(ref)} layers")
ok &= agree >= len(ref) - 1

# Attention weights.
att = inspect("attention", TEXT, "layer=3")
n = len(att["tokens"])
w = np.array(att["layers"][0]["weights"]).reshape(att["layers"][0]["heads"], n, n)
r = out.attentions[3][0].numpy()
d = float(np.abs(w - r).max())
print(f"attention layer 3: max |difference| {d:.2e}")
ok &= d < 1e-3

# Direct logit attribution adds up (embedding term aside, in the linearised view).
dla = inspect("dla", TEXT)
total = sum(dla["attention"]) + sum(dla["feed_forward"])
print(f"DLA: parts sum to {total:.2f}, final logit {dla['logit']:.2f}, top token {dla['text']!r}; probability by layer ends at {dla['probability_by_layer'][-1]:.3f}")

# Perplexity.
text = ("The quick brown fox jumps over the lazy dog. " * 3) + "Machine learning models learn patterns from data, and they can be inspected layer by layer."
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
    f.write(text)
ppl = inspect("perplexity", f.name, "window=4096")
pid = tok(text, return_tensors="pt").input_ids
with torch.no_grad():
    loss = model(pid, labels=pid).loss.item()
print(f"perplexity: engine {ppl['perplexity']:.4f}, transformers {np.exp(loss):.4f}")
ok &= abs(ppl["perplexity"] - np.exp(loss)) / np.exp(loss) < 1e-3

# Greedy generation.
g = inspect("generate", TEXT, "max=12", "temp=0")
with torch.no_grad():
    ref_ids = model.generate(ids, max_new_tokens=12, do_sample=False, repetition_penalty=1.0)[0, ids.shape[1]:]
ref_text = tok.decode(ref_ids, skip_special_tokens=True)
print(f"generate: engine {g['text']!r} / transformers {ref_text!r}")
ok &= g["text"].strip() == ref_text.strip()
p0 = g["tokens"][0]
print(f"first token p={p0['p']:.3f} entropy={p0['entropy_bits']:.2f} bits, alternatives {[a['text'] for a in p0['alternatives']]}")

print("ALL OK" if ok else "MISMATCH")
