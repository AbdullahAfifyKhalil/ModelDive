"""Audio runners (round thirteen): tiny random-weight speech and audio models.

    .venv/bin/python research/test-models/make_runners13.py [speech|ast|vits|whisper]

speech: wav2vec 2.0 CTC (group-norm stack, post-norm encoder), wav2vec 2.0 CTC "lv60" style
(layer-norm stack, pre-norm encoder), HuBERT CTC, WavLM CTC (gated relative position bias),
wav2vec 2.0 sequence classification with a weighted layer sum, HuBERT without a head
(embeddings), WavLM classification.
ast: Audio Spectrogram Transformer classifier (numpy kaldi-style fbank path of the feature
extractor, short max_length).
vits: VITS / MMS-TTS with the stochastic duration predictor (noise scales 0, deterministic).
whisper: transformers Whisper with a cut vocabulary is too large for the repo; parity for HF
Whisper runs in parity_runners13.py against openai/whisper-tiny instead.

The input waveform is computed (not stored): `wave(n)` below, identically in the Rust tests.
expected.json per folder: features / hidden / logits / decoded text (speech), input features and
logits (ast), waveform (vits).

Output: native/crates/engine/tests/fixtures/runners13/<name>/ (each < 500 KB).
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners13")
LABELS = {0: "speech", 1: "music", 2: "dog", 3: "siren"}
CHARS = ["<pad>", "<s>", "</s>", "<unk>", "|"] + list("ETAONIHSRDLUMWCFGYPBVK'XJQZ")


def wave(n):
    """The shared test signal: three tones and a slow beat, 16 kHz."""
    i = np.arange(n, dtype=np.float64)
    x = 0.5 * np.sin(2 * math.pi * 220 * i / 16000) + 0.3 * np.sin(2 * math.pi * 1234 * i / 16000 + 0.5) + 0.1 * np.sin(2 * math.pi * 3000 * i / 16000) * np.cos(2 * math.pi * 3 * i / 16000)
    return x.astype(np.float32)


def randomize(model, std=0.2):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and ("norm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "original0" in name or name.endswith("weight_g"):
                p.copy_(1.0 + 0.2 * torch.rand_like(p))
            else:
                p.copy_(std * torch.randn_like(p))
    model.eval()


def fl(t):
    return [round(float(v), 7) for v in np.asarray(t, dtype=np.float64).reshape(-1)]


def folder(name):
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def speech():
    import transformers as T

    base = dict(vocab_size=len(CHARS), hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48,
                conv_dim=(24, 24, 24), conv_kernel=(10, 3, 3), conv_stride=(5, 4, 4), conv_bias=True,
                num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, pad_token_id=0, layer_norm_eps=1e-5,
                hidden_act="gelu", feat_extract_activation="gelu")
    cases = [
        ("w2v_ctc", T.Wav2Vec2Config, T.Wav2Vec2ForCTC, dict(feat_extract_norm="group", do_stable_layer_norm=False)),
        ("w2v_ctc_stable", T.Wav2Vec2Config, T.Wav2Vec2ForCTC, dict(feat_extract_norm="layer", do_stable_layer_norm=True)),
        ("hubert_ctc", T.HubertConfig, T.HubertForCTC, dict(feat_extract_norm="group", do_stable_layer_norm=False, feat_proj_layer_norm=True)),
        ("wavlm_ctc", T.WavLMConfig, T.WavLMForCTC, dict(feat_extract_norm="group", do_stable_layer_norm=False, num_buckets=32, max_bucket_distance=40)),
        ("wavlm_stable_cls", T.WavLMConfig, T.WavLMForSequenceClassification, dict(feat_extract_norm="layer", do_stable_layer_norm=True, num_buckets=32, max_bucket_distance=40, classifier_proj_size=16, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})),
        ("w2v_cls", T.Wav2Vec2Config, T.Wav2Vec2ForSequenceClassification, dict(feat_extract_norm="group", use_weighted_layer_sum=True, classifier_proj_size=16, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})),
        ("hubert_base", T.HubertConfig, T.HubertModel, dict(feat_extract_norm="group")),
    ]
    x = wave(4000)
    for name, Cfg, Model, extra in cases:
        cfg = Cfg(**{**base, **extra})
        model = Model(cfg)
        randomize(model)
        if hasattr(model, "layer_weights"):
            with torch.no_grad():
                model.layer_weights.copy_(torch.tensor([0.3, -0.2, 0.5]))
        d = folder(name)
        model.save_pretrained(d, safe_serialization=True)
        fe = T.Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
        fe.save_pretrained(d)
        exp = {}
        if Model.__name__.endswith("ForCTC"):
            vocab = {c: i for i, c in enumerate(CHARS)}
            with open(os.path.join(d, "vocab.json"), "w") as f:
                json.dump(vocab, f)
            tok = T.Wav2Vec2CTCTokenizer(os.path.join(d, "vocab.json"), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
            tok.save_pretrained(d)
        inputs = fe(x, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(inputs.input_values, output_hidden_states=True)
            inner = getattr(model, cfg.model_type, model)
            feats = inner.feature_extractor(inputs.input_values).transpose(1, 2)[0]
        exp["input_values"] = fl(inputs.input_values[0][:64])
        exp["features"] = fl(feats)
        exp["frames"] = int(feats.shape[0])
        hs = out.hidden_states
        exp["hidden"] = fl(hs[-1][0])
        exp["hidden0"] = fl(hs[0][0])
        if Model.__name__.endswith("ForCTC"):
            exp["logits"] = fl(out.logits[0])
            ids = out.logits.argmax(-1)
            exp["frame_ids"] = [int(v) for v in ids[0]]
            exp["text"] = tok.batch_decode(ids)[0]
        elif "Classification" in Model.__name__:
            exp["logits"] = fl(out.logits[0])
        else:
            exp["pooled"] = fl(out.last_hidden_state[0].mean(0))
        with open(os.path.join(d, "expected.json"), "w") as f:
            json.dump(exp, f)
        print(name, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes", exp.get("text", ""))


def ast():
    import transformers as T

    cfg = T.ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48, patch_size=16,
                      frequency_stride=10, time_stride=10, max_length=64, num_mel_bins=128, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})
    model = T.ASTForAudioClassification(cfg)
    randomize(model, 0.1)
    d = folder("ast")
    model.save_pretrained(d, safe_serialization=True)
    fe = T.ASTFeatureExtractor(num_mel_bins=128, max_length=64)
    fe.save_pretrained(d)
    exp = {}
    for n, key in [(4000, "short"), (16000, "long")]:
        x = wave(n)
        inp = fe(x, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        exp[key] = {"samples": n, "input": fl(inp.input_values[0]), "logits": fl(out.logits[0]), "hidden": fl(out.hidden_states[-1][0][:4])}
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(exp, f)
    print("ast", sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes")


def vits():
    import transformers as T

    chars = ["_", " ", "a", "b", "c", "d", "e", "h", "i", "l", "n", "o", "r", "s", "t", "w", "y", "k", "'"]
    cfg = T.VitsConfig(vocab_size=len(chars), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, window_size=4,
                       ffn_dim=24, ffn_kernel_size=3, flow_size=8, spectrogram_bins=17, upsample_initial_channel=16,
                       upsample_rates=[4, 4], upsample_kernel_sizes=[8, 8], resblock_kernel_sizes=[3, 5], resblock_dilation_sizes=[[1, 3], [1, 3]],
                       prior_encoder_num_flows=2, prior_encoder_num_wavenet_layers=2, posterior_encoder_num_wavenet_layers=2,
                       duration_predictor_flow_bins=4, duration_predictor_tail_bound=5.0, duration_predictor_kernel_size=3,
                       duration_predictor_num_flows=2, duration_predictor_filter_channels=16, depth_separable_channels=2, depth_separable_num_layers=2,
                       use_stochastic_duration_prediction=True, wavenet_kernel_size=3, noise_scale=0.0, noise_scale_duration=0.0, speaking_rate=1.0,
                       sampling_rate=16000)
    model = T.VitsModel(cfg)
    randomize(model, 0.1)
    d = folder("vits")
    model.save_pretrained(d, safe_serialization=True)
    with open(os.path.join(d, "vocab.json"), "w") as f:
        json.dump({c: i for i, c in enumerate(chars)}, f)
    tok = T.VitsTokenizer(os.path.join(d, "vocab.json"), add_blank=True, normalize=True, phonemize=False, is_uroman=False)
    tok.save_pretrained(d)
    exp = {"cases": []}
    for text in ["hello world", "a cat's tail"]:
        ids = tok(text, return_tensors="pt")
        torch.manual_seed(0)
        with torch.no_grad():
            out = model(**ids)
        exp["cases"].append({"text": text, "ids": [int(v) for v in ids.input_ids[0]], "waveform": fl(out.waveform[0])})
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(exp, f)
    print("vits", sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes", len(exp["cases"][0]["waveform"]))


if __name__ == "__main__":
    what = sys.argv[1:] or ["speech", "ast", "vits"]
    for w in what:
        globals()[w]()
