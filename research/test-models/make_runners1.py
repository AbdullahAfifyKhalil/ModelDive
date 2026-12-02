"""Tiny random-weight encoder-only models (BERT family) for ModelDive's native encoder runner.

Writes one folder per architecture/head under native/crates/engine/tests/fixtures/runners1/,
each with config.json, model.safetensors, tokenizer.json (trained here) and expected.json
(the outputs transformers computes for a few sentences). Run with the repo-root .venv:

    .venv/bin/python research/test-models/make_runners1.py
"""
import json
import os
import sys

import torch
import transformers as T
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers, decoders

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners1")
CORPUS = [
    "the cat sat on the mat .", "a dog ran in the park !", "Paris is the capital of France .",
    "the quick brown fox jumps over the lazy dog", "I love this movie , it is great .",
    "this film was terrible and boring", "where is the station ? it is near the river .",
    "John Smith works at Google in London .", "naïve café résumé", "machine learning models read text",
] * 20
SENTENCES = ["the cat sat on the [MASK] .", "I love this movie , it is great .", "John Smith works at Google in London .", "Café naïve, déjà vu!"]


def wordpiece(lower=True):
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=lower, strip_accents=None, clean_text=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    tok.train_from_iterator(CORPUS, trainers.WordPieceTrainer(vocab_size=180, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    return T.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def bytebpe():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0), trim_offsets=True, add_prefix_space=False)
    return T.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>", cls_token="<s>", sep_token="</s>", mask_token="<mask>")


def small(cls, **kw):
    base = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64)
    base.update(kw)
    return cls(**base)


def save(name, model, tok, task, extra=None):
    folder = os.path.join(OUT, name)
    os.makedirs(folder, exist_ok=True)
    model.eval()
    model.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    for junk in ["special_tokens_map.json", "vocab.txt", "merges.txt", "vocab.json"]:
        p = os.path.join(folder, junk)
        if os.path.exists(p):
            os.remove(p)
    expected = []
    sents = [s.replace("[MASK]", tok.mask_token) for s in SENTENCES]
    for s in sents:
        enc = tok(s, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        row = {"text": s, "ids": enc["input_ids"][0].tolist()}
        if task == "embed":
            h = out.hidden_states[-1][0]
            mean = h.mean(0)
            row["pooled"] = torch.nn.functional.normalize(mean, dim=0).tolist()
        else:
            row["logits"] = out.logits[0].flatten().tolist() if task != "qa" else out.start_logits[0].tolist() + out.end_logits[0].tolist()
        if task in ("embed", "classify"):
            row["last_hidden"] = out.hidden_states[-1][0].flatten().tolist()
        for k, v in row.items():
            if k not in ("text", "ids"):
                row[k] = [float("%.7g" % x) for x in v]
        expected.append(row)
    if task == "embed":
        json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                   {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                   {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}], open(os.path.join(folder, "modules.json"), "w"))
        os.makedirs(os.path.join(folder, "1_Pooling"), exist_ok=True)
        json.dump({"word_embedding_dimension": 32, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": False}, open(os.path.join(folder, "1_Pooling", "config.json"), "w"))
        os.makedirs(os.path.join(folder, "2_Normalize"), exist_ok=True)
    json.dump({"task": task, "rows": expected}, open(os.path.join(folder, "expected.json"), "w"))
    print(name, sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))), "bytes")


def main():
    torch.manual_seed(0)
    wp, bpe = wordpiece(), bytebpe()
    labels = {"id2label": {0: "NEGATIVE", 1: "POSITIVE"}, "label2id": {"NEGATIVE": 0, "POSITIVE": 1}}
    ner = {"id2label": {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "B-LOC"}}
    bert = dict(vocab_size=wp.vocab_size, hidden_act="gelu")
    save("bert_mlm", T.BertForMaskedLM(small(T.BertConfig, **bert)), wp, "mlm")
    save("bert_cls", T.BertForSequenceClassification(small(T.BertConfig, **bert, **labels)), wp, "classify")
    save("bert_ner", T.BertForTokenClassification(small(T.BertConfig, **bert, **ner)), wp, "tag")
    save("bert_qa", T.BertForQuestionAnswering(small(T.BertConfig, **bert)), wp, "qa")
    save("bert_embed", T.BertModel(small(T.BertConfig, **bert), add_pooling_layer=False), wp, "embed")
    rob = dict(vocab_size=bpe.vocab_size, pad_token_id=1, bos_token_id=0, eos_token_id=2, max_position_embeddings=66, type_vocab_size=1)
    save("roberta_mlm", T.RobertaForMaskedLM(small(T.RobertaConfig, **rob)), bpe, "mlm")
    save("roberta_cls", T.RobertaForSequenceClassification(small(T.RobertaConfig, **rob, **labels)), bpe, "classify")
    save("xlmr_mlm", T.XLMRobertaForMaskedLM(small(T.XLMRobertaConfig, **rob)), bpe, "mlm")
    save("distilbert_mlm", T.DistilBertForMaskedLM(T.DistilBertConfig(vocab_size=wp.vocab_size, dim=32, n_layers=2, n_heads=4, hidden_dim=64, max_position_embeddings=64)), wp, "mlm")
    save("distilbert_cls", T.DistilBertForSequenceClassification(T.DistilBertConfig(vocab_size=wp.vocab_size, dim=32, n_layers=2, n_heads=4, hidden_dim=64, max_position_embeddings=64, **labels)), wp, "classify")
    save("electra_mlm", T.ElectraForMaskedLM(small(T.ElectraConfig, vocab_size=wp.vocab_size, embedding_size=16)), wp, "mlm")
    save("albert_mlm", T.AlbertForMaskedLM(small(T.AlbertConfig, vocab_size=wp.vocab_size, embedding_size=16, hidden_act="gelu_new")), wp, "mlm")


if __name__ == "__main__":
    sys.exit(main())
