"""Tiny random Hugging Face models for GGUF-writer parity (one per architecture family).

    .venv/bin/python make_arch_fixtures.py OUT_DIR

Each folder holds config.json, model.safetensors (random, bf16) and tokenizer files: a small
SentencePiece model trained here (tokenizer.model) for the Llama-2 / Gemma / Phi-3 style families,
or a Unigram tokenizer.json. Built from transformers configs, so the tensor names are the real ones.
"""
import json, os, sys, shutil
import torch, transformers
import sentencepiece as spm

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "../../native/crates/engine/src/weights/calibration.txt")


def spm_model(out, vocab=600):
    os.makedirs(out, exist_ok=True)
    prefix = os.path.join(out, "sp")
    spm.SentencePieceTrainer.train(input=CALIB, model_prefix=prefix, vocab_size=vocab, model_type="bpe", byte_fallback=True,
                                   character_coverage=1.0, bos_id=1, eos_id=2, unk_id=0, pad_id=-1, user_defined_symbols=["<start_of_turn>", "<end_of_turn>", "<|endoftext|>", "<|end|>", "<|user|>", "<|assistant|>"],
                                   minloglevel=2)
    shutil.move(prefix + ".model", os.path.join(out, "tokenizer.model"))
    os.remove(prefix + ".vocab")
    return vocab


def save(model, out, tok_cfg):
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    model = model.to(torch.bfloat16)
    model.save_pretrained(out, safe_serialization=True)
    json.dump(tok_cfg, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)


COMMON = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)


def main():
    root = sys.argv[1]
    os.makedirs(root, exist_ok=True)
    tc = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_bos_token": True, "add_eos_token": False}
    # Llama 2 style (SentencePiece) and Llama 3 rope scaling (rope_freqs).
    d = os.path.join(root, "llama-spm"); v = spm_model(d)
    save(transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=v, **COMMON)), d, tc)
    d = os.path.join(root, "llama3-rope"); v = spm_model(d)
    cfg = transformers.LlamaConfig(vocab_size=v, rope_theta=500000.0, rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64}, **COMMON)
    save(transformers.LlamaForCausalLM(cfg), d, tc)
    gt = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_bos_token": True}
    for name, cls, cfgcls, extra in [
        ("gemma", transformers.GemmaForCausalLM, transformers.GemmaConfig, dict(head_dim=16)),
        ("gemma2", transformers.Gemma2ForCausalLM, transformers.Gemma2Config, dict(head_dim=16, sliding_window=128, attn_logit_softcapping=50.0, final_logit_softcapping=30.0)),
        ("gemma3", transformers.Gemma3ForCausalLM, transformers.Gemma3TextConfig, dict(head_dim=16, sliding_window=128, rope_theta=1000000.0)),
    ]:
        d = os.path.join(root, name); v = spm_model(d)
        save(cls(cfgcls(vocab_size=v, **COMMON, **extra)), d, gt)
    d = os.path.join(root, "phi3"); v = spm_model(d)
    cfg = transformers.Phi3Config(vocab_size=v, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                                  max_position_embeddings=512, original_max_position_embeddings=512, pad_token_id=0, sliding_window=256)
    save(transformers.Phi3ForCausalLM(cfg), d, {**tc, "tokenizer_class": "LlamaTokenizer"})
    # Mixture of experts (llama.cpp stacks the experts into one 3-D tensor per projection).
    d = os.path.join(root, "mixtral"); v = spm_model(d)
    save(transformers.MixtralForCausalLM(transformers.MixtralConfig(vocab_size=v, num_local_experts=4, num_experts_per_tok=2, **COMMON)), d, tc)
    # Qwen2-MoE with the tiny Qwen's byte-level BPE tokenizer (shared expert + router).
    tq = os.path.join(HERE, "../../native/.work/weights/tiny/qwen")
    if os.path.isdir(tq):
        d = os.path.join(root, "qwen2moe"); os.makedirs(d, exist_ok=True)
        for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
            if os.path.exists(os.path.join(tq, f)):
                shutil.copy(os.path.join(tq, f), d)
        v = json.load(open(os.path.join(tq, "config.json")))["vocab_size"]
        cfg = transformers.Qwen2MoeConfig(vocab_size=v, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=64, decoder_sparse_step=1, **COMMON)
        save(transformers.Qwen2MoeForCausalLM(cfg), d, json.load(open(os.path.join(tq, "tokenizer_config.json"))))
    # Long-context rope scaling (convert4): Phi-3 longrope factors, Qwen2 YaRN, Gemma 3 linear
    # scaling with out-of-vocabulary embedding rows (trimmed by the converter).
    d = os.path.join(root, "phi3-long"); v = spm_model(d)
    cfg = transformers.Phi3Config(vocab_size=v, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                                  max_position_embeddings=1024, original_max_position_embeddings=256, pad_token_id=0, sliding_window=256,
                                  rope_scaling={"type": "longrope", "long_factor": [1.0 + 0.5 * i for i in range(8)], "short_factor": [1.0 + 0.05 * i for i in range(8)]})
    save(transformers.Phi3ForCausalLM(cfg), d, {**tc, "tokenizer_class": "LlamaTokenizer"})
    if os.path.isdir(tq):
        d = os.path.join(root, "qwen2-yarn"); os.makedirs(d, exist_ok=True)
        for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
            if os.path.exists(os.path.join(tq, f)):
                shutil.copy(os.path.join(tq, f), d)
        v = json.load(open(os.path.join(tq, "config.json")))["vocab_size"]
        cfg = transformers.Qwen2Config(vocab_size=v, rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128, "beta_fast": 32.0, "beta_slow": 1.0}, **COMMON)
        save(transformers.Qwen2ForCausalLM(cfg), d, json.load(open(os.path.join(tq, "tokenizer_config.json"))))
    d = os.path.join(root, "gemma3-oov"); v = spm_model(d)
    cfg = transformers.Gemma3TextConfig(vocab_size=v + 13, head_dim=16, sliding_window=128, rope_theta=1000000.0,
                                        rope_scaling={"rope_type": "linear", "factor": 8.0}, **COMMON)
    save(transformers.Gemma3ForCausalLM(cfg), d, gt)
    c = json.load(open(os.path.join(d, "config.json"))); c["vocab_size"] = v  # 13 embedding rows past the vocabulary
    json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=1)
    # BERT-style embedder with a WordPiece tokenizer.json.
    d = os.path.join(root, "bert"); os.makedirs(d, exist_ok=True)
    import re
    from tokenizers.implementations import BertWordPieceTokenizer
    words = sorted(set(re.findall(r"[a-z]+", open(CALIB).read().lower())))[:360]
    pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words + ["##" + x for x in ["s", "ed", "ing", "ly", "er", "e", "a", "t", "n", "r"]] + list("abcdefghijklmnopqrstuvwxyz") + [".", ",", "!", "?", "'"]
    open(os.path.join(d, "vocab.txt"), "w").write("\n".join(pieces) + "\n")
    bt = BertWordPieceTokenizer(os.path.join(d, "vocab.txt"), lowercase=True)
    bt.save(os.path.join(d, "tokenizer.json"))
    btc = {"tokenizer_class": "BertTokenizer", "do_lower_case": True, "unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]", "model_max_length": 128}
    m = transformers.BertModel(transformers.BertConfig(vocab_size=len(pieces), hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, max_position_embeddings=128))
    save(m, d, btc)
    print("wrote", root)


if __name__ == "__main__":
    main()
