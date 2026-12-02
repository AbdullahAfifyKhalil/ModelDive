"""Fixtures for ModelDive's training engine: gradients of tiny models and optimiser runs in PyTorch.

    .venv/bin/python research/test-models/make_train1.py

Writes native/crates/engine/tests/fixtures/train1/<case>/{spec.json, init.safetensors,
data.safetensors, expected.safetensors, case.json}. `cargo test -p modeldive-engine --test train1`
checks gradients (≤1e-4 relative) and weights after N optimiser steps (≤1e-5).
"""
import json, os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train1_ref as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT = os.path.join(ROOT, "native/crates/engine/tests/fixtures/train1")
torch.manual_seed(0)


def write(name, spec, init, data, expected, case):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    json.dump(spec, open(os.path.join(d, "spec.json"), "w"), indent=1)
    json.dump(case, open(os.path.join(d, "case.json"), "w"), indent=1)
    save_file({k: v.detach().clone().contiguous().float() for k, v in init.items()}, os.path.join(d, "init.safetensors"))
    save_file({k: v.detach().clone().contiguous() for k, v in data.items()}, os.path.join(d, "data.safetensors"))
    save_file({k: v.detach().clone().contiguous().float() for k, v in expected.items()}, os.path.join(d, "expected.safetensors"))


def stack_grad_case(name, spec, x, y, task="classify"):
    m = R.Stack(spec)
    init = m.named()
    out = m(x)
    loss = F.cross_entropy(out, y) if task == "classify" else F.mse_loss(out, y)
    loss.backward()
    grads = {"grad." + k[len("layers."):]: p.grad for k, p in m.named_parameters()}
    data = {"x": x.float() if x.dtype.is_floating_point else x.to(torch.int64), "y": y}
    write(name, spec, init, data, {**grads, "loss": loss.detach().reshape(1), "out": out.detach()}, {"kind": "grad", "task": task})


def decoder_grad_case(name, cfg, ids):
    m = R.decoder(cfg)
    m.train()
    init = {k: v for k, v in m.state_dict().items() if not (cfg.get("tie_word_embeddings") and k == "lm_head.weight")}
    out = m(input_ids=ids, labels=ids)
    out.loss.backward()
    grads = {"grad." + k: p.grad for k, p in m.named_parameters() if p.grad is not None}
    write(name, {"decoder": {**cfg, "model_type": "llama"}}, init, {"ids": ids}, {**grads, "loss": out.loss.detach().reshape(1), "out": out.logits.detach()}, {"kind": "grad", "task": "language"})


# ---------------------------------------------------------------------------------------------
# Gradients

stack_grad_case("mlp", {"input": [6], "layers": [{"type": "linear", "in": 6, "out": 8}, {"type": "gelu"}, {"type": "layernorm", "dim": 8}, {"type": "linear", "in": 8, "out": 8}, {"type": "sigmoid"}, {"type": "linear", "in": 8, "out": 3}]}, torch.randn(4, 6), torch.tensor([0, 2, 1, 2]))
stack_grad_case("cnn", {"input": [3, 8, 8], "layers": [
    {"type": "conv2d", "in": 3, "out": 4, "k": 3, "pad": 1}, {"type": "relu"},
    {"type": "conv2d", "in": 4, "out": 4, "k": 3, "pad": 1, "groups": 4}, {"type": "silu"},
    {"type": "conv2d", "in": 4, "out": 6, "k": 3, "pad": 1, "stride": 2, "groups": 2}, {"type": "gelu_tanh"},
    {"type": "maxpool", "k": 2}, {"type": "flatten"}, {"type": "linear", "in": 24, "out": 3}]}, torch.randn(2, 3, 8, 8), torch.tensor([1, 2]))
stack_grad_case("cnn_pool", {"input": [2, 8, 8], "layers": [
    {"type": "conv2d", "in": 2, "out": 4, "k": 3, "bias": False}, {"type": "tanh"}, {"type": "avgpool", "k": 2},
    {"type": "conv2d", "in": 4, "out": 5, "k": 1}, {"type": "global_avgpool"}, {"type": "linear", "in": 5, "out": 2}]}, torch.randn(3, 2, 8, 8), torch.tensor([1, 0, 1]))
stack_grad_case("conv1d", {"input": [3, 10], "layers": [{"type": "conv1d", "in": 3, "out": 4, "k": 3, "pad": 1, "stride": 2}, {"type": "tanh"}, {"type": "flatten"}, {"type": "linear", "in": 20, "out": 2}]}, torch.randn(2, 3, 10), torch.tensor([1, 0]))
for cell in ["lstm", "gru", "rnn"]:
    stack_grad_case(cell, {"input": [5, 4], "layers": [{"type": cell, "in": 4, "hidden": 6}, {"type": "last"}, {"type": "linear", "in": 6, "out": 2}]}, torch.randn(3, 5, 4), torch.tensor([1, 0, 1]))
stack_grad_case("regress", {"input": [5], "layers": [{"type": "linear", "in": 5, "out": 7}, {"type": "relu"}, {"type": "linear", "in": 7, "out": 2}]}, torch.randn(6, 5), torch.randn(6, 2), task="regress")
tiny = {"vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 24, "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0}
decoder_grad_case("decoder", tiny, torch.randint(0, 32, (2, 7)))
decoder_grad_case("decoder_tied", {**tiny, "num_key_value_heads": 4, "tie_word_embeddings": True, "hidden_act": "gelu"}, torch.randint(0, 32, (2, 5)))

# ---------------------------------------------------------------------------------------------
# Optimiser runs: N steps from the same init, data order and recipe; final weights and losses.

mlp = {"input": [6], "layers": [{"type": "linear", "in": 6, "out": 10}, {"type": "relu"}, {"type": "linear", "in": 10, "out": 3}]}
X = torch.randn(40, 6)
Y = (X[:, 0] + X[:, 1] * 0.5 > 0).long() + (X[:, 2] > 1).long()
recipes = {
    "opt_sgd": {"optimizer": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 1e-3, "schedule": "cosine", "warmup": 2},
    "opt_nesterov": {"optimizer": "sgd", "lr": 0.05, "momentum": 0.9, "nesterov": True, "schedule": "linear", "warmup": 1, "clip": 0.5},
    "opt_sgd_plain": {"optimizer": "sgd", "lr": 0.2, "schedule": "constant", "clip": 0},
    "opt_adam": {"optimizer": "adam", "lr": 0.01, "weight_decay": 1e-2, "schedule": "cosine", "warmup": 3, "clip": 0.3},
    "opt_adamw": {"optimizer": "adamw", "lr": 0.02, "weight_decay": 0.1, "schedule": "linear", "warmup": 2},
    "opt_lion": {"optimizer": "lion", "lr": 0.003, "weight_decay": 0.1, "schedule": "cosine", "warmup": 0},
}
for name, extra in recipes.items():
    r = {"batch": 8, "accumulation": 2, "epochs": 3, "seed": 11, **extra}
    m = R.Stack(mlp)
    init = {k: v.clone() for k, v in m.named().items()}
    losses = R.train(m, r, lambda idx: F.cross_entropy(m(X[idx]), Y[idx]), len(X))
    final = {"final." + k: v for k, v in m.named().items()}
    write(name, mlp, init, {"x": X, "y": Y}, {**final, "losses": torch.tensor(losses)}, {"kind": "train", "task": "classify", "recipe": r})

# A decoder run (language modelling on token windows).
torch.manual_seed(1)
cfg = {**tiny, "num_hidden_layers": 1}
m = R.decoder(cfg)
init = {k: v.clone() for k, v in m.state_dict().items()}
T = 6
W = torch.randint(0, 32, (12, T + 1))
r = {"optimizer": "adamw", "lr": 0.01, "weight_decay": 0.01, "batch": 4, "accumulation": 1, "epochs": 2, "seed": 3, "schedule": "cosine", "warmup": 1, "clip": 1.0}


def lm_loss(idx):
    w = W[idx]
    logits = m(input_ids=w[:, :T]).logits
    return F.cross_entropy(logits.reshape(-1, 32), w[:, 1:].reshape(-1))


losses = R.train(m, r, lm_loss, len(W))
final = {"final." + k: v for k, v in m.state_dict().items()}
write("opt_decoder", {"decoder": {**cfg, "model_type": "llama"}}, init, {"tokens": W.to(torch.int64)}, {**final, "losses": torch.tensor(losses)}, {"kind": "train", "task": "language", "recipe": r, "seq": T})
print("fixtures in", OUT)
