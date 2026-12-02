"""Compare ModelDive's chat-template interpreter with transformers' apply_chat_template.

    .venv/bin/python native/tools/parity_template.py MODEL_DIR [MODEL_DIR ...]
"""

import json
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

CONVERSATIONS = [
    [{"role": "user", "content": "Hello! What is 2 + 2?"}],
    [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": "Name a colour."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "Another, in Arabic please: لون"},
    ],
]

bad = 0
for path in sys.argv[1:]:
    p = Path(path)
    kwargs = {"gguf_file": p.name} if p.suffix == ".gguf" else {}
    tok = AutoTokenizer.from_pretrained(p.parent if kwargs else p, **kwargs)
    for conv in CONVERSATIONS:
        try:
            ref = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        except Exception as e:  # the template itself refuses (e.g. no system role)
            ref = f"ERROR {e}"
        r = subprocess.run(["native/target/release/modeldive", "inspect", path, "template", json.dumps(conv)], capture_output=True, text=True)
        mine = json.loads(r.stdout)["text"] if r.returncode == 0 else f"ERROR {r.stderr.strip()}"
        same = mine == ref or (mine.startswith("ERROR") and ref.startswith("ERROR"))
        bad += not same
        print(f"{'same' if same else 'DIFF'}  {p.name}  ({len(conv)} messages)")
        if not same:
            for i, (a, b) in enumerate(zip(mine, ref)):
                if a != b:
                    break
            else:
                i = min(len(mine), len(ref))
            print("   mine:", repr(mine[max(0, i - 60):i + 60]))
            print("   ref: ", repr(ref[max(0, i - 60):i + 60]))
print("ALL SAME" if not bad else f"{bad} differ")
