# Tiny random models for Math round four step-through tests: LFM2 (short conv + attention),
# Qwen3-Next (gated DeltaNet + gated attention + MoE) and DeepSeek-V2 (latent attention).
# Usage: python make_math4.py <native/crates/engine/tests/fixtures/math>
import json, sys, torch
from transformers import (Lfm2Config, Lfm2ForCausalLM, Qwen3NextConfig, Qwen3NextForCausalLM,
                          DeepseekV2Config, DeepseekV2ForCausalLM)
root = sys.argv[1]
ids = [1, 20, 31, 4, 9, 2, 17]
def save(name, model):
    torch.manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n or "layernorm" in n:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif n.endswith("A_log"):
                p.copy_(torch.log(torch.rand_like(p) * 3 + 0.5))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    model.eval()
    d = f"{root}/{name}"
    model.save_pretrained(d, safe_serialization=True)
    with torch.no_grad():
        out = model(torch.tensor([ids]))
    json.dump({"ids": ids, "logits": out.logits[0].reshape(-1).tolist()}, open(f"{d}/expected.json", "w"))
    print(name, sum(p.numel() for p in model.parameters()))
torch.manual_seed(0)
save("lfm2", Lfm2ForCausalLM(Lfm2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention", "conv"],
    block_auto_adjust_ff_dim=False, conv_L_cache=3, tie_word_embeddings=True, max_position_embeddings=64)))
save("qwen3_next", Qwen3NextForCausalLM(Qwen3NextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4, linear_key_head_dim=8,
    linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, num_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16, max_position_embeddings=64)))
save("deepseek_v2", DeepseekV2ForCausalLM(DeepseekV2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=12,
    qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=6, head_dim=4, first_k_dense_replace=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, max_position_embeddings=64)))
