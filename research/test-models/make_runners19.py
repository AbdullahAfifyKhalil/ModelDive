"""Audio runners (round nineteen): tiny random-weight EnCodec and MusicGen.

    .venv/bin/python research/test-models/make_runners19.py [encodec|musicgen]

encodec: EncodecModel (SEANet conv stack with LSTM, residual vector quantiser), non-causal
reflect padding (MusicGen's codec) and a causal 24 kHz-style variant with normalisation.
musicgen: MusicgenForConditionalGeneration (tiny T5 encoder, decoder over 4 codebooks with the
delay pattern, classifier-free guidance), greedy generation; logits per step and the tokens.

Output: native/crates/engine/tests/fixtures/runners19/<name>/ (each < 500 KB).
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners19")


def wave(n, rate):
    i = np.arange(n, dtype=np.float64)
    x = 0.5 * np.sin(2 * math.pi * 220 * i / rate) + 0.3 * np.sin(2 * math.pi * 1234 * i / rate + 0.5) + 0.1 * np.sin(2 * math.pi * 3000 * i / rate) * np.cos(2 * math.pi * 3 * i / rate)
    return x.astype(np.float32)


def randomize(model, std=0.2, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and ("norm" in name or "layer_norm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "original0" in name:
                p.copy_(1.0 + 0.2 * torch.rand_like(p))
            else:
                p.copy_(std * torch.randn_like(p))
        for name, b in model.named_buffers():
            if name.endswith("codebook.embed"):
                b.copy_(torch.randn_like(b))


def fl(t):
    return [round(float(v), 7) for v in t.detach().reshape(-1).tolist()]


def folder(name):
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def encodec():
    from transformers import EncodecConfig, EncodecModel
    for name, kw in [("encodec", dict(sampling_rate=32000, use_causal_conv=False, normalize=False)), ("encodec_causal", dict(sampling_rate=24000, use_causal_conv=True, normalize=True, pad_mode="constant"))]:
        cfgsr = kw["sampling_rate"]
        cfg = EncodecConfig(audio_channels=1, num_filters=4, upsampling_ratios=[4, 2], codebook_size=16, codebook_dim=16, hidden_size=16, num_lstm_layers=2, target_bandwidths=[160.0 * cfgsr / 32000], chunk_length_s=None, overlap=None, **kw)
        m = EncodecModel(cfg).eval()
        randomize(m)
        x = torch.tensor(wave(1000, cfg.sampling_rate))[None, None]
        with torch.no_grad():
            enc = m.encode(x, bandwidth=None)
            codes = enc.audio_codes  # (chunks, batch, q, frames)
            scale = enc.audio_scales[0]
            emb = m.encoder(x / scale if scale is not None else x)
            audio = m.decode(codes, enc.audio_scales).audio_values
        d = folder(name)
        m.save_pretrained(d)
        exp = {"embeddings": fl(emb[0].T), "codes": codes[0, 0].tolist(), "audio": fl(audio[0, 0]), "scale": float(scale) if scale is not None else None}
        json.dump(exp, open(os.path.join(d, "expected.json"), "w"))
        print(name, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes", codes.shape, audio.shape)


def musicgen():
    from transformers import EncodecConfig, GenerationConfig, MusicgenConfig, MusicgenDecoderConfig, MusicgenForConditionalGeneration, T5Config
    text = T5Config(vocab_size=40, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, feed_forward_proj="relu", relative_attention_num_buckets=8, relative_attention_max_distance=16)
    audio = EncodecConfig(audio_channels=1, num_filters=4, upsampling_ratios=[4, 2], codebook_size=16, codebook_dim=16, hidden_size=16, num_lstm_layers=1, target_bandwidths=[160.0], chunk_length_s=None, overlap=None, sampling_rate=32000, use_causal_conv=False, normalize=False)
    dec = MusicgenDecoderConfig(vocab_size=16, max_position_embeddings=64, num_hidden_layers=2, ffn_dim=48, num_attention_heads=2, hidden_size=24, num_codebooks=4, pad_token_id=16, bos_token_id=16, decoder_start_token_id=16, activation_function="gelu", audio_channels=1)
    cfg = MusicgenConfig(text_encoder=text.to_dict(), audio_encoder=audio.to_dict(), decoder=dec.to_dict())
    m = MusicgenForConditionalGeneration(cfg).eval()
    randomize(m, std=0.3, seed=1)
    m.generation_config = GenerationConfig(decoder_start_token_id=16, pad_token_id=16, bos_token_id=16, max_length=13, do_sample=False, guidance_scale=3.0)
    ids = torch.tensor([[5, 9, 3, 17, 1]])
    cases = []
    seen = []
    decode = m.audio_encoder.decode

    def spy(audio_codes, *a, **k):
        seen.append(audio_codes)
        return decode(audio_codes, *a, **k)
    m.audio_encoder.decode = spy
    for g in [3.0, 1.0]:
        with torch.no_grad():
            out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False, guidance_scale=g, return_dict_in_generate=True, output_scores=True)
            seq = out.sequences  # audio values
        cases.append({"guidance": g, "scores": [fl(sc) for sc in out.scores], "audio": fl(seq[0, 0]), "codes": seen[-1][0, 0].tolist()})
    # The text encoder's states (after the projection) for the first case.
    with torch.no_grad():
        enc = m.text_encoder(input_ids=ids).last_hidden_state
        proj = m.enc_to_dec_proj(enc)
    m.audio_encoder.decode = decode
    d = folder("musicgen")
    m.save_pretrained(d)
    json.dump({"input_ids": ids[0].tolist(), "encoder": fl(proj[0]), "cases": cases}, open(os.path.join(d, "expected.json"), "w"))
    print("musicgen", sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes", [len(c["scores"]) for c in cases], len(cases[0]["audio"]))


def speecht5():
    from transformers import SpeechT5Config, SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5HifiGanConfig
    cfg = SpeechT5Config(vocab_size=30, hidden_size=16, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=8, reduction_factor=2, speech_decoder_prenet_units=12, speech_decoder_prenet_layers=2, speech_decoder_prenet_dropout=0.0, speech_decoder_postnet_layers=3, speech_decoder_postnet_units=12, speech_decoder_postnet_kernel=5, speaker_embedding_dim=8, encoder_max_relative_position=6, max_text_positions=64, max_speech_positions=128)
    m = SpeechT5ForTextToSpeech(cfg).eval()
    # The pre-net's dropout runs even in eval (and with p = 0 transformers' mask drops everything):
    # the reference is the deterministic model with that dropout off.
    m.speecht5.decoder.prenet._consistent_dropout = lambda x, p: x
    randomize(m, std=0.3, seed=2)
    with torch.no_grad():
        m.speech_decoder_postnet.prob_out.bias.fill_(-20.0)
        for l in m.speech_decoder_postnet.layers:
            l.batch_norm.running_mean.copy_(0.1 * torch.randn_like(l.batch_norm.running_mean))
            l.batch_norm.running_var.copy_(0.5 + torch.rand_like(l.batch_norm.running_var))
    vc = SpeechT5HifiGanConfig(model_in_dim=8, sampling_rate=16000, upsample_initial_channel=16, upsample_rates=[2, 2], upsample_kernel_sizes=[4, 4], resblock_kernel_sizes=[3, 5], resblock_dilation_sizes=[[1, 3], [1, 2]], normalize_before=True)
    v = SpeechT5HifiGan(vc).eval()
    randomize(v, std=0.3, seed=3)
    with torch.no_grad():
        v.mean.copy_(torch.randn(8) * 0.2)
        v.scale.copy_(0.5 + torch.rand(8))
    ids = torch.tensor([[4, 7, 9, 12, 5, 20, 2]])
    spk = torch.randn(1, 8, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        enc = m.speecht5.encoder(input_values=ids).last_hidden_state
        mel = m.generate_speech(ids, spk, maxlenratio=4.0)
        wav = v(mel)
    d = folder("speecht5")
    m.save_pretrained(d)
    v.save_pretrained(os.path.join(d, "hifigan"))
    json.dump({"input_ids": ids[0].tolist(), "speaker": fl(spk), "encoder": fl(enc[0]), "mel": fl(mel), "mel_frames": mel.shape[0], "waveform": fl(wav)}, open(os.path.join(d, "expected.json"), "w"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
    print("speecht5", size, "bytes", tuple(mel.shape), tuple(wav.shape))


if __name__ == "__main__":
    for w in sys.argv[1:] or ["encodec", "musicgen"]:
        globals()[w]()
