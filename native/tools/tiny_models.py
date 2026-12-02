"""Build tiny random-weight models of many architectures, for checking the engine against transformers.

    .venv/bin/python native/tools/tiny_models.py OUT_DIR [ARCH ...]

Nothing is downloaded: transformers builds each model from a small configuration.
"""

import json
import sys
import traceback
from pathlib import Path

import torch
import transformers as tf

COMMON = dict(pad_token_id=0, bos_token_id=1, eos_token_id=2, vocab_size=320, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96, max_position_embeddings=256)

ARCHS = {
    "llama": (tf.LlamaConfig, dict(num_key_value_heads=2)),
    "llama_untied_bias": (tf.LlamaConfig, dict(num_key_value_heads=2, attention_bias=True, mlp_bias=True, tie_word_embeddings=False)),
    "llama3_rope": (tf.LlamaConfig, dict(rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64})),
    "mistral": (tf.MistralConfig, dict(num_key_value_heads=2, sliding_window=8)),
    "mixtral": (tf.MixtralConfig, dict(num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2)),
    "qwen2": (tf.Qwen2Config, dict(num_key_value_heads=2)),
    "qwen2_moe": (tf.Qwen2MoeConfig, dict(num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=48, shared_expert_intermediate_size=80)),
    "qwen3": (tf.Qwen3Config, dict(num_key_value_heads=2, head_dim=32)),
    "qwen3_moe": (tf.Qwen3MoeConfig, dict(num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=48)),
    "gemma": (tf.GemmaConfig, dict(num_key_value_heads=1, head_dim=16)),
    "gemma2": (tf.Gemma2Config, dict(num_key_value_heads=2, head_dim=16, sliding_window=8)),
    "gemma3": (tf.Gemma3TextConfig, dict(num_key_value_heads=2, head_dim=16, sliding_window=8, num_hidden_layers=6)),
    "phi": (tf.PhiConfig, dict(partial_rotary_factor=0.5)),
    "phi3": (tf.Phi3Config, dict(num_key_value_heads=2)),
    "gpt2": (tf.GPT2Config, dict(n_embd=64, n_layer=2, n_head=4, n_positions=256, n_inner=96)),
    "gpt_neox": (tf.GPTNeoXConfig, dict(rotary_pct=0.5)),
    "gpt_neox_serial": (tf.GPTNeoXConfig, dict(rotary_pct=0.25, use_parallel_residual=False)),
    "falcon": (tf.FalconConfig, dict(new_decoder_architecture=True, num_kv_heads=2)),
    "falcon_mqa": (tf.FalconConfig, dict(multi_query=True, parallel_attn=True)),
    "stablelm": (tf.StableLmConfig, dict(num_key_value_heads=2, partial_rotary_factor=0.25)),
    "olmo": (tf.OlmoConfig, dict()),
    "olmo2": (tf.Olmo2Config, dict(num_key_value_heads=2)),
    "olmoe": (tf.OlmoeConfig, dict(num_experts=4, num_experts_per_tok=2)),
    "starcoder2": (tf.Starcoder2Config, dict(num_key_value_heads=2)),
    "cohere": (tf.CohereConfig, dict(num_key_value_heads=2)),
    "bloom": (tf.BloomConfig, dict(n_layer=2, n_head=4)),
    "mpt": (tf.MptConfig, dict(d_model=64, n_heads=4, n_layers=2, expansion_ratio=2)),
    "granite": (tf.GraniteConfig, dict(num_key_value_heads=2, embedding_multiplier=2.0, residual_multiplier=0.5, attention_multiplier=0.1, logits_scaling=4.0)),
    "gpt_oss": (tf.GptOssConfig, dict(num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=2, sliding_window=8)),
    "lfm2": (tf.Lfm2Config, dict(num_key_value_heads=2, layer_types=["conv", "full_attention"])),
    "smollm3": (tf.SmolLM3Config, dict(num_key_value_heads=2)),
    "glm": (tf.GlmConfig, dict(num_key_value_heads=2, head_dim=16)),
    "internlm2": None,
    "deepseek_v3": (tf.DeepseekV3Config, dict(num_key_value_heads=4, n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=48, q_lora_rank=32, kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16, first_k_dense_replace=1, n_group=1, topk_group=1)),
    "mamba": (tf.MambaConfig, dict(state_size=8)),
    "gptj": (tf.GPTJConfig, dict(n_embd=64, n_layer=2, n_head=4, rotary_dim=8, n_positions=256)),
    "opt": (tf.OPTConfig, dict(ffn_dim=96, word_embed_proj_dim=64)),
    "gemma4": (getattr(tf, "Gemma4TextConfig", None), dict(num_key_value_heads=2, head_dim=16, global_head_dim=32, sliding_window=8, num_hidden_layers=6, hidden_size_per_layer_input=16, vocab_size_per_layer_input=320, num_kv_shared_layers=2)),
    "granitemoe": (tf.GraniteMoeConfig, dict(num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2)),
    "qwen3_next": (getattr(tf, "Qwen3NextConfig", None), dict(num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=48, shared_expert_intermediate_size=48, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16, num_hidden_layers=4)),
}


def build(name: str, out: Path) -> str:
    spec = ARCHS.get(name)
    if spec is None or spec[0] is None:
        return "skipped (no config class)"
    cls, extra = spec
    params = dict(COMMON)
    params.update(extra)
    config = cls(**params)
    torch.manual_seed(0)
    model = tf.AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    with torch.no_grad():
        # Random weights large enough that every part matters.
        for p in model.parameters():
            p.normal_(0, 0.2)
    folder = out / name
    model.save_pretrained(folder, safe_serialization=True)
    return "ok"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(ARCHS)
    for name in names:
        try:
            print(f"{name:20} {build(name, out)}", flush=True)
        except Exception as exc:
            print(f"{name:20} FAILED: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
