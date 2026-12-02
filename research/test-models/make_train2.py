"""Fixtures for ModelDive's fine-tuning (train2): LoRA / rsLoRA through PEFT, DPO / SimPO / ORPO
losses as TRL defines them, and BatchNorm, on tiny models from the same init.

    .venv/bin/python research/test-models/make_train2.py

Writes native/crates/engine/tests/fixtures/train2/: model/ (tiny Qwen2, f32 safetensors),
lora/ and rslora/ (PEFT adapter folders with non-zero B so both factors get gradients),
case.json (sequences, pairs, hyper-parameters), expected.safetensors, bn_* files.
`cargo test -p modeldive-engine --test train2` compares (≤1e-5).
"""
import json, os, shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT = os.path.join(ROOT, "native/crates/engine/tests/fixtures/train2")
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tiny():
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=48, max_position_embeddings=128, rope_theta=10000.0, rms_norm_eps=1e-6,
                      tie_word_embeddings=False, attn_implementation="eager", torch_dtype="float32")
    m = Qwen2ForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
            elif n.endswith("bias"):
                p.copy_(torch.randn_like(p) * 0.05)
    return m


def peft_model(base, r, alpha, targets, rslora, seed):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0, use_rslora=rslora, bias="none", task_type="CAUSAL_LM")
    m = get_peft_model(base, cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn_like(p) * 0.1)
    return m


def lora_params(m):
    return {n.replace(".default", ""): p for n, p in m.named_parameters() if p.requires_grad}


def seq_logp(m, ids, labels):
    logits = m(input_ids=torch.tensor([ids])).logits[0]
    lab = torch.tensor(labels[1:])
    lp = torch.log_softmax(logits[:-1].float(), -1)
    mask = lab >= 0
    tok = lp.gather(1, lab.clamp(min=0)[:, None])[:, 0]
    return (tok * mask).sum(), int(mask.sum())


def sft_loss(m, seqs):
    n = sum(sum(1 for l in s["labels"][1:] if l >= 0) for s in seqs)
    total = 0.0
    for s in seqs:
        logits = m(input_ids=torch.tensor([s["ids"]])).logits[0]
        total = total + F.cross_entropy(logits[:-1], torch.tensor(s["labels"][1:]), ignore_index=-100, reduction="sum") / n
    return total


def pref_loss(m, pairs, kind, beta, gamma):
    rows = []
    for p in pairs:
        pc, nc = seq_logp(m, p["chosen"]["ids"], p["chosen"]["labels"])
        pr, nr = seq_logp(m, p["rejected"]["ids"], p["rejected"]["labels"])
        with torch.no_grad(), m.disable_adapter():
            rc, _ = seq_logp(m, p["chosen"]["ids"], p["chosen"]["labels"])
            rr, _ = seq_logp(m, p["rejected"]["ids"], p["rejected"]["labels"])
        rows.append((pc, pr, nc, nr, rc, rr))
    if kind == "dpo":  # TRL DPOTrainer, loss_type="sigmoid"
        z = torch.stack([beta * ((pc - rc) - (pr - rr)) for pc, pr, nc, nr, rc, rr in rows])
        return -F.logsigmoid(z).mean()
    if kind == "simpo":  # TRL CPOTrainer loss_type="simpo", cpo_alpha=0
        z = torch.stack([beta * (pc / nc - pr / nr) - gamma for pc, pr, nc, nr, rc, rr in rows])
        return -F.logsigmoid(z).mean()
    if kind == "orpo":  # TRL ORPOTrainer.odds_ratio_loss + NLL on chosen
        ac = torch.stack([pc / nc for pc, pr, nc, nr, rc, rr in rows])
        ar = torch.stack([pr / nr for pc, pr, nc, nr, rc, rr in rows])
        log_odds = (ac - ar) - (torch.log1p(-torch.exp(ac)) - torch.log1p(-torch.exp(ar)))
        nll = -sum(pc for pc, *_ in rows) / sum(nc for _, _, nc, *_ in rows)
        return nll - (beta * F.logsigmoid(log_odds)).mean()
    raise ValueError(kind)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    base = tiny()
    base.save_pretrained(os.path.join(OUT, "model"), safe_serialization=True)
    for f in ("generation_config.json",):
        p = os.path.join(OUT, "model", f)
        if os.path.exists(p):
            os.remove(p)
    g = torch.Generator().manual_seed(1)
    rnd = lambda n: torch.randint(0, 64, (n,), generator=g).tolist()
    s1 = rnd(12)
    s2 = rnd(9)
    seqs = [{"ids": s1, "labels": [-100] * 5 + s1[5:]}, {"ids": s2, "labels": list(s2)}]
    pairs = []
    for k in range(2):
        pr = rnd(4)
        c = rnd(4 + k)
        r = rnd(5)
        pairs.append({"chosen": {"ids": pr + c, "labels": [-100] * 4 + c}, "rejected": {"ids": pr + r, "labels": [-100] * 4 + r}})
    case = {"seqs": seqs, "pairs": pairs, "lr": 1e-2, "steps": 3, "clip": 1.0, "dpo_beta": 0.1, "simpo_beta": 2.0, "simpo_gamma": 0.5, "orpo_lambda": 0.1}
    exp = {}

    # LoRA on every projection.
    m = peft_model(Qwen2ForCausalLM.from_pretrained(os.path.join(OUT, "model"), attn_implementation="eager").float(), 4, 8, TARGETS, False, 3)
    m.save_pretrained(os.path.join(OUT, "lora"))
    loss = sft_loss(m, seqs)
    loss.backward()
    exp["sft.loss"] = loss.detach().reshape(1)
    for n, p in lora_params(m).items():
        exp["sft.grad." + n] = p.grad.detach().clone()
    exp["logits.lora"] = m(input_ids=torch.tensor([s1])).logits[0].detach()
    for kind, beta, gamma in (("dpo", 0.1, 0), ("simpo", 2.0, 0.5), ("orpo", 0.1, 0)):
        m.zero_grad()
        l = pref_loss(m, pairs, kind, beta, gamma)
        l.backward()
        exp[f"{kind}.loss"] = l.detach().reshape(1)
        for n, p in lora_params(m).items():
            exp[f"{kind}.grad." + n] = p.grad.detach().clone()
    # N AdamW steps with clipping.
    m.zero_grad()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=case["lr"], weight_decay=0.0)
    losses = []
    for _ in range(case["steps"]):
        opt.zero_grad()
        l = sft_loss(m, seqs)
        l.backward()
        torch.nn.utils.clip_grad_norm_(params, case["clip"])
        opt.step()
        losses.append(l.item())
    exp["steps.losses"] = torch.tensor(losses)
    for n, p in lora_params(m).items():
        exp["steps." + n] = p.detach().clone()

    # The same with SGD + momentum (linear in the gradient: no Adam amplification of
    # rounding-level gradient differences in near-zero entries).
    m = peft_model(Qwen2ForCausalLM.from_pretrained(os.path.join(OUT, "model"), attn_implementation="eager").float(), 4, 8, TARGETS, False, 3)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.9)
    for _ in range(case["steps"]):
        opt.zero_grad()
        l = sft_loss(m, seqs)
        l.backward()
        torch.nn.utils.clip_grad_norm_(params, case["clip"])
        opt.step()
    for n, p in lora_params(m).items():
        exp["sgd." + n] = p.detach().clone()

    # rsLoRA on three projections.
    m2 = peft_model(Qwen2ForCausalLM.from_pretrained(os.path.join(OUT, "model"), attn_implementation="eager").float(), 2, 4, ["q_proj", "v_proj", "down_proj"], True, 5)
    m2.save_pretrained(os.path.join(OUT, "rslora"))
    l2 = sft_loss(m2, seqs)
    l2.backward()
    exp["rslora.loss"] = l2.detach().reshape(1)
    for n, p in lora_params(m2).items():
        exp["rslora.grad." + n] = p.grad.detach().clone()

    # BatchNorm: a Stack-named nn.Sequential, one training forward/backward, then eval.
    torch.manual_seed(7)
    net = nn.Sequential(nn.Conv2d(2, 3, 3, padding=1), nn.BatchNorm2d(3), nn.ReLU(), nn.Flatten(), nn.Linear(3 * 4 * 4, 5), nn.BatchNorm1d(5), nn.Linear(5, 2))
    with torch.no_grad():
        for mod in net:
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod.weight.add_(torch.randn_like(mod.weight) * 0.2)
                mod.bias.add_(torch.randn_like(mod.bias) * 0.2)
                mod.running_mean.copy_(torch.randn_like(mod.running_mean) * 0.1)
                mod.running_var.copy_(1 + torch.rand_like(mod.running_var))
    init = {k: v.clone().float() for k, v in net.state_dict().items() if "num_batches" not in k}
    x = torch.randn(4, 2, 4, 4)
    y = torch.tensor([0, 1, 1, 0])
    net.train()
    out = net(x)
    bl = F.cross_entropy(out, y)
    bl.backward()
    bexp = {"loss": bl.detach().reshape(1), "out": out.detach()}
    for n, p in net.named_parameters():
        bexp["grad." + n] = p.grad.detach().clone()
    for n, b in net.named_buffers():
        if "num_batches" not in n:
            bexp["after." + n] = b.detach().clone()
    net.eval()
    bexp["eval_out"] = net(x).detach()
    spec = {"input": [2, 4, 4], "layers": [{"type": "conv2d", "in": 2, "out": 3, "k": 3, "pad": 1}, {"type": "batchnorm2d", "dim": 3}, {"type": "relu"}, {"type": "flatten"},
                                          {"type": "linear", "in": 48, "out": 5}, {"type": "batchnorm1d", "dim": 5}, {"type": "linear", "in": 5, "out": 2}]}
    json.dump(spec, open(os.path.join(OUT, "bn_spec.json"), "w"), indent=1)
    save_file(init, os.path.join(OUT, "bn_init.safetensors"))
    save_file({"x": x, "y": y}, os.path.join(OUT, "bn_data.safetensors"))
    save_file({k: v.contiguous() for k, v in bexp.items()}, os.path.join(OUT, "bn_expected.safetensors"))

    json.dump(case, open(os.path.join(OUT, "case.json"), "w"), indent=1)
    save_file({k: v.contiguous().float() for k, v in exp.items()}, os.path.join(OUT, "expected.safetensors"))
    for d in ("lora", "rslora"):
        rd = os.path.join(OUT, d, "README.md")
        if os.path.exists(rd):
            os.remove(rd)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print("fixtures", OUT, f"{total / 1024:.0f} KB")


if __name__ == "__main__":
    main()
