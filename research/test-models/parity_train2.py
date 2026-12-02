"""End-to-end parity for ModelDive's fine-tuning (train2) against PEFT and TRL.

    .venv/bin/python research/test-models/parity_train2.py [--quick]

1. `cargo test --release -p modeldive-engine --test train2` (fixtures from make_train2.py:
   LoRA / rsLoRA gradients, AdamW / SGD steps, DPO / SimPO / ORPO, checkpointing, BatchNorm).
2. Loss masks: our tokenisation of prompt-completion (chat and plain), messages and text rows
   and of preference rows equals TRL's SFTTrainer / DPOTrainer preprocessing (Qwen2.5 tokenizer
   and chat template from the local model folder).
3. A LoRA fine-tune of a tiny Qwen2 (real tokenizer) through `modeldive finetune`; the saved
   adapter loads in PEFT and gives the same logits (tape and hot-swapped inference); merged by
   our Convert tool (`modeldive lora merge`) = PEFT's merge_and_unload.
4. A DPO run through the CLI (reward margin grows).
Scratch in native/.work/train2/parity (deleted at the end).
"""
import json, os, shutil, subprocess, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
QWEN = os.path.join(ROOT, "research/separation/models/Qwen2.5-1.5B-Instruct")
WORK = os.path.join(NATIVE, ".work/train2/parity")
ENV = dict(os.environ, MODELDIVE_SETTINGS_DIR=os.path.join(WORK, "settings"), MODELDIVE_QUIET="1")
CARGO = os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin")
torch.set_num_threads(1)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def cli(*args):
    r = subprocess.run([BIN, *args], capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        raise SystemExit(f"modeldive {' '.join(args[:3])} failed:\n{r.stderr[-3000:]}")
    return json.loads(r.stdout)


def jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tiny_model(path):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
                      max_position_embeddings=512, rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=True, attn_implementation="eager")
    m = Qwen2ForCausalLM(cfg).float()
    m.save_pretrained(path, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(os.path.join(QWEN, f), path)
    return m


SFT_ROWS = [
    {"prompt": [{"role": "user", "content": "What is 2 + 3?"}], "completion": [{"role": "assistant", "content": "2 + 3 = 5."}]},
    {"prompt": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Name a colour."}], "completion": [{"role": "assistant", "content": "Blue."}]},
    {"prompt": [{"role": "user", "content": "ما عاصمة مصر؟"}], "completion": [{"role": "assistant", "content": "القاهرة."}]},
]
PLAIN_ROWS = [{"prompt": "The capital of France is", "completion": " Paris."}, {"prompt": "Translate 'cat' to French:", "completion": " chat"}]
MSG_ROWS = [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"}, {"role": "user", "content": "Count to 3"}, {"role": "assistant", "content": "1, 2, 3"}]}]
TEXT_ROWS = [{"text": "A short line of text."}, {"text": "Another one, a little longer than the first."}]
PREF_ROWS = [
    {"prompt": [{"role": "user", "content": "Is the sky blue?"}], "chosen": [{"role": "assistant", "content": "Yes, on a clear day."}], "rejected": [{"role": "assistant", "content": "No."}]},
    {"prompt": [{"role": "user", "content": "2+2?"}], "chosen": [{"role": "assistant", "content": "4"}], "rejected": [{"role": "assistant", "content": "5"}]},
]
PREF_PLAIN = [{"prompt": "Q: 2+2? A:", "chosen": " 4", "rejected": " 5"}]


def ours(model, path, mask="assistant"):
    return cli("finetune", model, path, json.dumps({"method": "lora", "mask": mask, "seq_len": 4096}), "tokens")["rows"]


def trl_sft(model, tok, rows, assistant_only=False):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    args = SFTConfig(output_dir=os.path.join(WORK, "trl"), report_to=[], max_length=None, assistant_only_loss=assistant_only, dataset_num_proc=None)
    t = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok)
    out = []
    for r in t.train_dataset:
        ids = r["input_ids"]
        if "labels" in r:  # masks folded into labels (TRL ≥ 1.x)
            out.append({"ids": ids, "labels": list(r["labels"])})
            continue
        mask = r.get("completion_mask") or r.get("assistant_masks") or [1] * len(ids)
        out.append({"ids": ids, "labels": [i if m else -100 for i, m in zip(ids, mask)]})
    return out


def trl_dpo(model, tok, rows):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    args = DPOConfig(output_dir=os.path.join(WORK, "trl"), report_to=[], max_length=None)
    import copy
    t = DPOTrainer(model=model, ref_model=copy.deepcopy(model), args=args, train_dataset=Dataset.from_list(rows), processing_class=tok)
    out = []
    for r in t.train_dataset:
        p = r["prompt_ids"]
        side = lambda c: {"ids": p + c, "labels": [-100] * len(p) + c}
        out.append({"chosen": side(r["chosen_ids"]), "rejected": side(r["rejected_ids"])})
    return out


def masks(model_dir, m, tok):
    cases = [("prompt-completion (chat)", SFT_ROWS, "assistant", False), ("prompt-completion (plain)", PLAIN_ROWS, "assistant", False),
             ("messages (all tokens)", MSG_ROWS, "all", False), ("text", TEXT_ROWS, "all", False)]
    for name, rows, mask, ao in cases:
        p = os.path.join(WORK, "rows.jsonl")
        jsonl(p, rows)
        a = ours(model_dir, p, mask)
        b = trl_sft(m, tok, rows, ao)
        a.sort(key=lambda r: r["ids"])
        b.sort(key=lambda r: r["ids"])
        check(f"mask {name}", a == b, f"({len(a)} rows, {sum(len(r['ids']) for r in a)} tokens)")
    for name, rows in (("preference (chat)", PREF_ROWS), ("preference (plain)", PREF_PLAIN)):
        p = os.path.join(WORK, "pref.jsonl")
        jsonl(p, rows)
        a = ours(model_dir, p)
        b = trl_dpo(m, tok, rows)
        key = lambda r: r["chosen"]["ids"]
        a.sort(key=key)
        b.sort(key=key)
        check(f"mask {name}", a == b, f"({len(a)} pairs)")


def peft_logits(base_dir, adapter_dir, ids):
    from transformers import Qwen2ForCausalLM
    from peft import PeftModel
    base = Qwen2ForCausalLM.from_pretrained(base_dir, attn_implementation="eager").float()
    pm = PeftModel.from_pretrained(base, adapter_dir)
    with torch.no_grad():
        lo = pm(input_ids=torch.tensor([ids])).logits[0]
        merged = pm.merge_and_unload()
        lm = merged(input_ids=torch.tensor([ids])).logits[0]
    return lo, lm


def rel(a, b):
    a, b = torch.as_tensor(a).flatten().double(), torch.as_tensor(b).flatten().double()
    return ((a - b).norm() / b.norm().clamp(min=1e-12)).item()


def main():
    quick = "--quick" in sys.argv
    if os.path.isdir(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK)
    r = subprocess.run(["cargo", "test", "--release", "-p", "modeldive-engine", "--test", "train2", "--", "--nocapture", "--test-threads=1"], cwd=NATIVE, capture_output=True, text=True,
                       env=dict(os.environ, PATH=CARGO + ":" + os.environ["PATH"]))
    for line in r.stdout.splitlines():
        if any(k in line for k in ("rel err", "loss ours", "difference", "test result")):
            print("   ", line.strip())
    check("cargo test train2 (PEFT/TRL fixtures)", r.returncode == 0)

    from transformers import AutoTokenizer
    model_dir = os.path.join(WORK, "tiny-qwen")
    m = tiny_model(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    masks(model_dir, m, tok)

    # LoRA fine-tune through the CLI, then PEFT loads the adapter.
    data = os.path.join(WORK, "sft.jsonl")
    jsonl(data, SFT_ROWS * 4 + MSG_ROWS * 2)
    steps = 6 if quick else 12
    recipe = {"method": "lora", "lora": {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], "use_rslora": True},
              "lr": 5e-3, "steps": steps, "batch": 2, "accum": 2, "eval_every": 0, "val": 0.0}
    out = os.path.join(WORK, "run")
    res = cli("finetune", model_dir, data, json.dumps(recipe), f"out={out}")
    check("CLI LoRA run decreases the loss", res["final_train_loss"] < res["first_loss"], f"({res['first_loss']:.4f} → {res['final_train_loss']:.4f}, {res['step_ms']:.0f} ms/step)")
    adapter = res["adapter"]
    ids = tok.apply_chat_template(SFT_ROWS[2]["prompt"] + SFT_ROWS[2]["completion"], tokenize=True)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])
    o = cli("finetune", model_dir, "logits", adapter, "ids=" + ",".join(map(str, ids)))
    lo, lm = peft_logits(model_dir, adapter, ids)
    e1 = rel(o["logits"], lo)
    e2 = rel(o["last_inference"], lo[-1])
    check("our adapter in PEFT: logits (tape) ≤1e-5", e1 <= 1e-5, f"rel {e1:.2e}")
    check("our adapter hot-swapped (inference path) = PEFT ≤1e-5", e2 <= 1e-5, f"rel {e2:.2e}")
    merged = os.path.join(WORK, "merged")
    cli("lora", "merge", model_dir, adapter, merged)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(os.path.join(model_dir, f), merged)
    om = cli("finetune", merged, "logits", "none", "ids=" + ",".join(map(str, ids)))
    e3 = rel(om["logits"], lm)
    check("Convert → merge = PEFT merge_and_unload ≤1e-5", e3 <= 1e-5, f"rel {e3:.2e}")
    # Resume from the checkpoint: two more steps run from step N.
    res2 = cli("finetune", model_dir, data, json.dumps({**recipe, "steps": steps + 2}), f"out={os.path.join(WORK, 'run2')}", f"resume={adapter}")
    check("resume continues from the saved step", res2["done"]["steps"] == steps + 2 and len(res2["losses"]) == 2)

    # DPO through the CLI.
    pref = os.path.join(WORK, "pref.jsonl")
    jsonl(pref, PREF_ROWS * 4)
    d = cli("finetune", model_dir, pref, json.dumps({"method": "dpo", "beta": 0.1, "lr": 2e-2, "steps": 8, "batch": 2, "val": 0.0, "eval_every": 0, "lora": {"r": 4, "lora_alpha": 8}}), f"out={os.path.join(WORK, 'dpo')}")
    check("CLI DPO run: loss falls below log 2 and margin > 0", d["final_train_loss"] < 0.6931 and d["rewards"]["margin"] > 0, f"(loss {d['first_loss']:.4f} → {d['final_train_loss']:.4f}, margin {d['rewards']['margin']:.4f})")

    shutil.rmtree(WORK, ignore_errors=True)
    print("ALL WITHIN TOLERANCE" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
