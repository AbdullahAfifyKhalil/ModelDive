"""Check the engine against transformers on the tiny random models, both for a whole prompt and token by token.

    .venv/bin/python native/tools/parity_tiny.py TINY_DIR [ARCH ...]
"""

import json
import os
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

folder = sys.argv[1]
names = sys.argv[2:] or sorted(os.listdir(folder))
rng = np.random.default_rng(0)
passed = 0
for name in names:
    path = f"{folder}/{name}"
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    except Exception as exc:
        print(f"SKIP {name:18} transformers cannot load it: {str(exc)[:80]}")
        continue
    vocab = model.config.get_text_config().vocab_size
    ids = rng.integers(3, vocab, 20).tolist()
    prompt, more = ids[:14], ids[14:]
    try:
        with torch.no_grad():
            want = model(torch.tensor([ids])).logits[0].numpy()
    except Exception as exc:
        print(f"SKIP {name:18} transformers cannot run it: {type(exc).__name__} {str(exc)[:60]}")
        continue
    out = subprocess.run(["native/target/release/modeldive", "run-ids", path, ",".join(map(str, prompt)), ",".join(map(str, more))], capture_output=True, text=True)
    if out.returncode:
        print(f"FAIL {name:18} {out.stderr.strip()[:160]}")
        continue
    got = np.array(json.loads(out.stdout)["logits"]).reshape(len(ids), -1)[:, : want.shape[1]]
    err = float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-6))
    prompt_err = float(np.abs(got[:14] - want[:14]).max() / max(np.abs(want).max(), 1e-6))
    ok = err < 1e-3
    passed += ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:18} relative error {err:.1e} (prompt {prompt_err:.1e})")
print(f"{passed} of {len(names)} match")
