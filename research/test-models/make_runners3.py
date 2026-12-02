"""Encoder-decoder runner (round three): tiny random-weight text-to-text models of every family.

    .venv/bin/python research/test-models/make_runners3.py

Families: T5 v1.0 (ReLU, tied head), T5 v1.1 / Flan-T5 (gated GELU, untied), mT5, ByT5, BART,
mBART (cc25 language suffix), mBART-50 (language prefix), Pegasus, BlenderBot-small, BlenderBot,
M2M100, NLLB and Marian. Tokenisers are the transformers classes built on a SentencePiece /
byte-level BPE model trained here on a small corpus.

expected.json per folder: for each input, the transformers token ids, the encoder's last hidden
state, the first-step logits and the generated ids under several generation configs (greedy,
beams with length penalties / early stopping variants, n-gram blocking, repetition penalty,
minimum length, bad words, forced language tokens).

Output: native/crates/engine/tests/fixtures/runners3/<name>/ (each < 500 KB).
"""
import json
import os
import shutil
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners3")

INPUTS = [
    "the cat sat on the mat .",
    "Paris is the capital of France and a big city",
    "summarize: machine learning models read text and write text",
]
CORPUS = INPUTS * 4 + [
    "a dog ran in the park !", "the quick brown fox jumps over the lazy dog", "I love this movie , it is great .",
    "translate English to German: the house is wonderful", "Ich liebe dich und die Stadt", "el niño come manzanas",
    "le chat est sur la table", "Москва — столица России.", "مرحبا بالعالم", "we read books every day in the library",
    "numbers 1 2 3 4 5 6 7 8 9 10", "she sells sea shells by the sea shore", "summarize: the weather is nice today",
] * 3

CONFIGS = [
    {"name": "greedy", "max_new_tokens": 12},
    {"name": "beam4", "num_beams": 4, "max_new_tokens": 12, "length_penalty": 1.0, "early_stopping": False},
    {"name": "beam3_ngram_min", "num_beams": 3, "max_new_tokens": 10, "length_penalty": 0.6, "early_stopping": True, "no_repeat_ngram_size": 2, "min_length": 5},
    {"name": "beam2_never_rep", "num_beams": 2, "max_new_tokens": 9, "length_penalty": 2.0, "early_stopping": "never", "repetition_penalty": 1.3},
    {"name": "greedy_rep_ngram", "max_new_tokens": 12, "repetition_penalty": 1.5, "no_repeat_ngram_size": 3},
    {"name": "greedy_bad", "num_beams": 1, "max_new_tokens": 8, "bad_words_ids": [[5], [7, 8]], "min_length": 3},
]


def spm_model(work, size=260, rule="nmt_nfkc"):
    import sentencepiece as spm
    corpus = os.path.join(work, "corpus.txt")
    open(corpus, "w").write("\n".join(CORPUS))
    prefix = os.path.join(work, "sp_" + rule)
    spm.SentencePieceTrainer.train(input=corpus, model_prefix=prefix, vocab_size=size, model_type="unigram", character_coverage=1.0,
                                   pad_id=0, unk_id=3, bos_id=1, eos_id=2, hard_vocab_limit=False, minloglevel=2, normalization_rule_name=rule)
    return prefix + ".model"


def from_files(cls, files, **kw):
    """A transformers tokenizer class loaded from a folder holding only its source files."""
    d = tempfile.mkdtemp()
    for name, path in files.items():
        shutil.copy(path, os.path.join(d, name))
    return cls.from_pretrained(d, **kw)


def vocab_size(tok):
    ids = list(tok.get_vocab().values()) + list(tok.added_tokens_decoder.keys()) + list(tok.all_special_ids)
    ids += list(getattr(tok, "lang_code_to_id", {}).values())
    for name in ("additional_special_tokens", "extra_special_tokens"):
        v = getattr(tok, name, None) or []
        ids += [i for i in tok.convert_tokens_to_ids(list(v)) if isinstance(i, int)]
    return max(len(tok), max(ids) + 1)


def randomize(model, std=0.3):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "embed_positions" in name and type(model).__name__.startswith(("Marian", "Pegasus")):
                continue  # fixed sinusoids
            if "norm" in name:
                p.uniform_(0.7, 1.3) if name.endswith("weight") else p.normal_(0, 0.05)
            else:
                p.normal_(0, std)
        if hasattr(model, "final_logits_bias"):
            model.final_logits_bias.normal_(0, 0.5)
    model.tie_weights() if model.config.tie_word_embeddings else None


def strip_charsmap(path):
    """Drop the SentencePiece NFKC charsmap (~150 KB) from tokenizer.json: the inputs here are
    ASCII, where it changes nothing (the Precompiled normaliser itself is tested in runners2)."""
    if not os.path.isfile(path):
        return
    t = json.load(open(path))
    n = t.get("normalizer")
    if n and n.get("type") == "Precompiled":
        t["normalizer"] = None
    elif n and n.get("type") == "Sequence":
        n["normalizers"] = [x for x in n["normalizers"] if x.get("type") != "Precompiled"]
    json.dump(t, open(path, "w"), ensure_ascii=False)


def lang_id(tok, code):
    return tok.get_lang_id(code) if hasattr(tok, "get_lang_id") else tok.convert_tokens_to_ids(code)


def save(name, model, tok, gen_extra=None, langs=None):
    folder = os.path.join(OUT, name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    model.eval()
    model.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    strip_charsmap(os.path.join(folder, "tokenizer.json"))
    rows = []
    for i, text in enumerate(INPUTS):
        src_lang, tgt_lang = (langs[i % len(langs)] if langs else (None, None))
        if tgt_lang is not None and lang_id(tok, tgt_lang) == tok.unk_token_id:
            src_lang, tgt_lang = None, None  # the tokenizer does not know its language codes
        if src_lang is not None and hasattr(tok, "src_lang"):
            tok.src_lang = src_lang
        enc = tok(text, return_tensors="pt")
        ids = enc["input_ids"]
        with torch.no_grad():
            states = model.get_encoder()(input_ids=ids).last_hidden_state[0]
            start = model.generation_config.decoder_start_token_id
            if tgt_lang is not None and name.startswith("mbart_cc25"):
                start = lang_id(tok, tgt_lang)
            first = model(input_ids=ids, decoder_input_ids=torch.tensor([[start]])).logits[0, -1]
        gens = []
        for cfg in CONFIGS:
            kw = {k: v for k, v in cfg.items() if k != "name"}
            kw.setdefault("num_beams", 1)
            kw.setdefault("do_sample", False)
            if tgt_lang is not None:
                tid = lang_id(tok, tgt_lang)
                if name.startswith("mbart_cc25"):
                    kw["decoder_start_token_id"] = tid
                else:
                    kw["forced_bos_token_id"] = tid
            with torch.no_grad():
                out = model.generate(ids, **kw)[0].tolist()
            seq = out[1:]
            gens.append({"config": cfg, "ids": seq, "text": tok.decode(seq, skip_special_tokens=True)})
        rows.append({"text": text, "src_lang": src_lang, "tgt_lang": tgt_lang, "ids": ids[0].tolist(), "decoder_start": int(start),
                     "states": [round(float(v), 6) for v in states.flatten()], "first_logits": [round(float(v), 5) for v in first], "generate": gens})
    json.dump({"rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
    total = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    print(f"{name}: {total // 1024} KB", file=sys.stderr)
    if total > 500 * 1024:
        print(f"  WARNING {name} is over 500 KB", file=sys.stderr)


def t5_family(work, sp):
    from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer, MT5Config, MT5ForConditionalGeneration, ByT5Tokenizer
    tok = from_files(T5Tokenizer, {"spiece.model": sp}, extra_ids=8)
    v = vocab_size(tok)
    base = dict(vocab_size=v, d_model=32, d_kv=8, d_ff=48, num_layers=2, num_decoder_layers=2, num_heads=4, relative_attention_num_buckets=8,
                relative_attention_max_distance=16, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    m = T5ForConditionalGeneration(T5Config(**base, feed_forward_proj="relu", tie_word_embeddings=True))
    randomize(m)
    save("t5_v1_0", m, tok)
    m = T5ForConditionalGeneration(T5Config(**base, feed_forward_proj="gated-gelu", tie_word_embeddings=False))
    randomize(m)
    save("t5_v1_1", m, tok)
    m = MT5ForConditionalGeneration(MT5Config(**base, feed_forward_proj="gated-gelu", tie_word_embeddings=False))
    randomize(m)
    save("mt5", m, tok)
    bt = ByT5Tokenizer()
    m = T5ForConditionalGeneration(T5Config(**{**base, "vocab_size": 384}, feed_forward_proj="gated-gelu", tie_word_embeddings=False))
    randomize(m)
    save("byt5", m, bt)


def bpe_files(work):
    from tokenizers import ByteLevelBPETokenizer
    t = ByteLevelBPETokenizer()
    t.train_from_iterator(CORPUS, vocab_size=300, min_frequency=1, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    d = os.path.join(work, "bpe")
    os.makedirs(d, exist_ok=True)
    t.save_model(d)
    return os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt")


def bart_family(work, sp):
    from transformers import (BartConfig, BartForConditionalGeneration, BartTokenizer, MBartConfig, MBartForConditionalGeneration, MBartTokenizer,
                              MBart50Tokenizer, PegasusConfig, PegasusForConditionalGeneration, PegasusTokenizer, BlenderbotSmallConfig,
                              BlenderbotSmallForConditionalGeneration, BlenderbotConfig, BlenderbotForConditionalGeneration, BlenderbotTokenizer)
    vocab, merges = bpe_files(work)
    btok = BartTokenizer(vocab=vocab, merges=merges)
    dims = dict(d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=48, decoder_ffn_dim=48, max_position_embeddings=64)
    m = BartForConditionalGeneration(BartConfig(vocab_size=vocab_size(btok), **dims, activation_function="gelu", pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, forced_bos_token_id=0, forced_eos_token_id=2))
    randomize(m)
    save("bart", m, btok)
    mt = from_files(MBartTokenizer, {"sentencepiece.bpe.model": sp}, src_lang="en_XX", tgt_lang="ro_RO")
    m = MBartForConditionalGeneration(MBartConfig(vocab_size=vocab_size(mt), **dims, scale_embedding=True, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, forced_eos_token_id=2))
    randomize(m)
    save("mbart_cc25", m, mt, langs=[("en_XX", "ro_RO"), ("de_DE", "fr_XX")])
    m50 = from_files(MBart50Tokenizer, {"sentencepiece.bpe.model": sp}, src_lang="en_XX", tgt_lang="ar_AR")
    m = MBartForConditionalGeneration(MBartConfig(vocab_size=vocab_size(m50), **dims, scale_embedding=True, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, forced_eos_token_id=2))
    randomize(m)
    save("mbart50", m, m50, langs=[("en_XX", "ar_AR"), ("fr_XX", "de_DE")])
    pt = from_files(PegasusTokenizer, {"spiece.model": sp})
    m = PegasusForConditionalGeneration(PegasusConfig(vocab_size=vocab_size(pt), **dims, scale_embedding=True, activation_function="relu", pad_token_id=0, eos_token_id=1, decoder_start_token_id=0, forced_eos_token_id=1))
    randomize(m)
    save("pegasus", m, pt)
    m = BlenderbotSmallForConditionalGeneration(BlenderbotSmallConfig(vocab_size=vocab_size(btok), **dims, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=0, forced_eos_token_id=2))
    randomize(m)
    save("blenderbot_small", m, btok)
    bb = BlenderbotTokenizer(vocab=vocab, merges=merges)
    m = BlenderbotForConditionalGeneration(BlenderbotConfig(vocab_size=vocab_size(bb), **dims, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=1, forced_eos_token_id=2))
    randomize(m)
    save("blenderbot", m, bb)


def m2m_family(work, sp):
    from transformers import M2M100Config, M2M100ForConditionalGeneration, M2M100Tokenizer, NllbTokenizer
    import sentencepiece as spm
    proc = spm.SentencePieceProcessor(model_file=sp)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for i in range(proc.get_piece_size()):
        p = proc.id_to_piece(i)
        if p not in vocab and p not in ("<unk>", "<s>", "</s>", "<pad>"):
            vocab[p] = len(vocab)
    vj = os.path.join(work, "m2m_vocab.json")
    json.dump(vocab, open(vj, "w"))
    mt = from_files(M2M100Tokenizer, {"vocab.json": vj, "sentencepiece.bpe.model": sp}, src_lang="en", tgt_lang="fr")
    dims = dict(d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=48, decoder_ffn_dim=48, max_position_embeddings=64)
    m = M2M100ForConditionalGeneration(M2M100Config(vocab_size=vocab_size(mt), **dims, scale_embedding=True, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2))
    randomize(m)
    save("m2m100", m, mt, langs=[("en", "fr"), ("de", "ar")])
    nt = from_files(NllbTokenizer, {"sentencepiece.bpe.model": sp}, src_lang="eng_Latn", tgt_lang="arb_Arab")
    m = M2M100ForConditionalGeneration(M2M100Config(vocab_size=vocab_size(nt), **dims, scale_embedding=True, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2))
    randomize(m)
    save("nllb", m, nt, langs=[("eng_Latn", "arb_Arab"), ("fra_Latn", "deu_Latn")])


def marian(work, sp):
    from transformers import MarianConfig, MarianMTModel, MarianTokenizer
    import sentencepiece as spm
    proc = spm.SentencePieceProcessor(model_file=sp)
    vocab = {"</s>": 0, "<unk>": 1}
    for i in range(proc.get_piece_size()):
        p = proc.id_to_piece(i)
        if p not in vocab and p not in ("<s>", "<pad>"):
            vocab[p] = len(vocab)
    vocab["<pad>"] = len(vocab)
    vj = os.path.join(work, "marian_vocab.json")
    json.dump(vocab, open(vj, "w"))
    tok = from_files(MarianTokenizer, {"source.spm": sp, "target.spm": sp, "vocab.json": vj})
    pad = vocab["<pad>"]
    m = MarianMTModel(MarianConfig(vocab_size=len(vocab), d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                   encoder_ffn_dim=48, decoder_ffn_dim=48, max_position_embeddings=64, pad_token_id=pad, eos_token_id=0, decoder_start_token_id=pad,
                                   forced_eos_token_id=0, scale_embedding=True, bad_words_ids=[[pad]]))
    m.generation_config.bad_words_ids = [[pad]]
    randomize(m)
    save("marian", m, tok)


def main():
    os.makedirs(OUT, exist_ok=True)
    work = tempfile.mkdtemp()
    sp = spm_model(work)
    t5_family(work, sp)
    bart_family(work, sp)
    m2m_family(work, sp)
    marian(work, spm_model(work, rule="identity"))
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
