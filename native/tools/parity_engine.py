"""Compare the Rust engine's next-token logits with transformers (float32) on a model.

    .venv/bin/python native/tools/parity_engine.py MODEL_PATH ["text"]
"""

import json
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
text = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
out = subprocess.run(["native/target/release/modeldive", "logits", path, text, "12"], capture_output=True, text=True)
if out.returncode:
    sys.exit(out.stderr)
rs = json.loads(out.stdout)
tok = AutoTokenizer.from_pretrained(path)
import os
model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, os.environ.get("DTYPE", "float32"))).eval()
ids = torch.tensor([rs["ids"]])
with torch.no_grad():
    logits = model(ids).logits[0, -1].float().numpy()
    # Check the cached, token-by-token path: every token Rust wrote must be PyTorch's top choice there.
    mine_ids = tok(rs["written"], add_special_tokens=False)["input_ids"]
    full = torch.tensor([rs["ids"] + mine_ids])
    steps = model(full).logits[0, len(rs["ids"]) - 1 : -1].argmax(-1).tolist()
    agree = sum(a == b for a, b in zip(steps, mine_ids))
    written = model.generate(ids, max_new_tokens=12, do_sample=False, repetition_penalty=1.0)[0, ids.shape[1]:]
mine = np.array(rs["logits"])
print("ids", rs["ids"][:12], "...")
print("max |difference|", float(np.abs(mine - logits).max()), " largest logit", float(np.abs(logits).max()))
print("same top-5", list(np.argsort(-mine)[:5]) == list(np.argsort(-logits)[:5]))
print(f"token-by-token agreement {agree}/{len(mine_ids)}")
print("rust writes   ", repr(rs["written"]))
print("pytorch writes", repr(tok.decode(written, skip_special_tokens=True)))
print(f"loading {rs['seconds_loading']:.1f}s, prompt {rs['seconds_prefill']:.2f}s, {1 / max(rs['seconds_per_token'], 1e-9):.1f} tokens/s, {rs['bytes_in_memory'] / 1e9:.2f} GB")
