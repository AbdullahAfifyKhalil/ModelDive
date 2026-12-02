# Tiny random Gemma 4 text model with per-layer inputs (PLE) and the MoE block beside the dense
# MLP, for the Math round five step-through test.
# Usage: python make_math5.py <native/crates/engine/tests/fixtures/math>
import json, sys, torch
from transformers import Gemma4TextConfig, Gemma4ForCausalLM
root = sys.argv[1]
ids = [1, 20, 31, 4, 9, 2, 17]
torch.manual_seed(0)
cfg = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=8,
    layer_types=["sliding_attention", "full_attention"], sliding_window=16,
    vocab_size_per_layer_input=64, hidden_size_per_layer_input=8, enable_moe_block=True,
    num_experts=4, top_k_experts=2, moe_intermediate_size=16, max_position_embeddings=64,
    pad_token_id=0, eos_token_id=1, bos_token_id=2)
model = Gemma4ForCausalLM(cfg)
torch.manual_seed(1)
with torch.no_grad():
    for n, p in model.named_parameters():
        if "norm" in n or "layernorm" in n:
            p.copy_(1.0 + 0.1 * torch.randn_like(p))
        elif "scale" in n:
            p.copy_(1.0 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.2 * torch.randn_like(p))
model.eval()
d = f"{root}/gemma4"
model.save_pretrained(d, safe_serialization=True)
with torch.no_grad():
    out = model(torch.tensor([ids]))
json.dump({"ids": ids, "logits": out.logits[0].reshape(-1).tolist()}, open(f"{d}/expected.json", "w"))
print(sum(p.numel() for p in model.parameters()))
for n, p in model.named_parameters(): print(n, tuple(p.shape))
