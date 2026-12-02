"""CLAP (round twenty): tiny random-weight ClapModel, unfused and fused, plus test clips.

    .venv/bin/python research/test-models/make_runners20.py

Models: transformers ClapModel with a 2-stage HTSAT (spec 256, window 8, 16 → 32 channels) and a
2-layer RoBERTa over the real laion/clap-htsat-unfused tokenizer (vocab 50265); random weights,
random batch-norm statistics. `clap_fused` turns on the attentional feature fusion and the
`fusion` truncation (HTK filters, four mel channels).
Clips (48 kHz float WAV): tones and chords, noise, and `say` speech.
Output: native/.work/runners20/fixtures/<name>/ and native/.work/runners20/clips/.
"""
import json
import math
import os
import shutil
import struct
import subprocess

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, "..", "..", "native", ".work", "runners20")
REAL = os.path.join(ROOT, "..", "..", "native", ".work", "runners19", "clap")
RATE = 48000


def write_wav(path, x, rate=RATE):
    x = np.asarray(x, np.float32)
    data = x.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def read_wav(path):
    b = open(path, "rb").read()
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    assert fmt[0] == 3 and fmt[5] == 32 and fmt[1] == 1 and fmt[2] == RATE, fmt
    return np.frombuffer(data, np.float32).copy()


def clips():
    d = os.path.join(WORK, "clips")
    os.makedirs(d, exist_ok=True)
    t = lambda s: np.arange(int(s * RATE)) / RATE
    rng = np.random.default_rng(0)
    out = {
        "tone440": 0.5 * np.sin(2 * math.pi * 440 * t(2.0)),
        "chord": sum(0.25 * np.sin(2 * math.pi * f * t(3.0)) for f in (261.6, 329.6, 392.0)),
        "sweep": 0.4 * np.sin(2 * math.pi * (200 * t(2.5) + 800 * t(2.5) ** 2)),
        "noise": 0.3 * rng.standard_normal(int(1.5 * RATE)),
        "beeps": 0.5 * np.sin(2 * math.pi * 1000 * t(2.0)) * (np.sin(2 * math.pi * 3 * t(2.0)) > 0),
    }
    for name, x in out.items():
        write_wav(os.path.join(d, name + ".wav"), x.astype(np.float32))
    for name, text in [("speech_hello", "Hello, this is a person speaking."), ("speech_count", "One, two, three, four, five.")]:
        p = os.path.join(d, name + ".wav")
        subprocess.run(["say", "-o", p, "--file-format=WAVE", "--data-format=LEF32@48000", text], check=True)
    return d


def randomize(model, std=0.2, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and ("norm" in name.lower() or "batch_norm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "logit_scale" in name:
                p.copy_(torch.tensor(math.log(10.0)))
            else:
                p.copy_(std * torch.randn_like(p))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.5 * torch.randn_like(b) - (30.0 if "audio_encoder.batch_norm" in name else 0.0))
            elif name.endswith("running_var"):
                b.copy_((1.0 + torch.rand_like(b)) * (400.0 if "audio_encoder.batch_norm" in name else 1.0))


def models():
    from transformers import ClapConfig, ClapFeatureExtractor, ClapModel
    for name, fused in [("clap", False), ("clap_fused", True)]:
        d = os.path.join(WORK, "fixtures", name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        text = dict(vocab_size=50265, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=514, type_vocab_size=1, pad_token_id=1, projection_dim=24)
        audio = dict(spec_size=256, window_size=8, num_mel_bins=64, depths=[1, 1], num_attention_heads=[2, 4], patch_embeds_hidden_size=16, hidden_size=32, projection_dim=24, enable_fusion=fused, aff_block_r=4)
        cfg = ClapConfig(text_config=text, audio_config=audio, projection_dim=24)
        m = ClapModel(cfg).eval()
        randomize(m)
        m.save_pretrained(d, safe_serialization=not fused)
        for f in ["vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            shutil.copy(os.path.join(REAL, f), d)
        fe = ClapFeatureExtractor(feature_size=64, sampling_rate=RATE, hop_length=480, max_length_s=10, fft_window_size=1024, frequency_min=50, frequency_max=14000, truncation="fusion" if fused else "rand_trunc", padding="repeatpad")
        fe.save_pretrained(d)
        print("wrote", d)


if __name__ == "__main__":
    clips()
    models()
