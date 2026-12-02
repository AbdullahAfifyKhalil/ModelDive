"""Audio runners (round thirteen): ModelDive's native audio models against transformers.

    .venv/bin/python research/test-models/parity_runners13.py [--real]

Always: `cargo test --release -p modeldive-engine --test audio_runners13` (tiny random weights:
wav2vec 2.0 / HuBERT / WavLM CTC + classification + embeddings, AST, VITS).
--real: real checkpoints in native/.work/runners13/models (openai/whisper-tiny,
facebook/wav2vec2-base-960h, MIT/ast-finetuned-audioset-10-10-0.4593, facebook/mms-tts-eng) on
clips made with macOS `say` (native/.work/runners13/clips): Whisper greedy token ids with and
without timestamps and the log-mel input, wav2vec 2.0 logits + decoded text, AST input + logits,
MMS-TTS waveform with both noise scales 0. Prints WER/CER and the real-time factor.
"""
import json
import os
import subprocess
import sys
import wave

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
W = os.path.join(NATIVE, ".work", "runners13")
M = os.path.join(W, "models")
DUMP = os.path.join(W, "dump")
ENV = dict(os.environ, PATH=os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin") + ":" + os.environ["PATH"])
fails = []


def run(*args):
    r = subprocess.run([BIN, "audio", *args], capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout)


def f32(name):
    return np.fromfile(os.path.join(DUMP, name), dtype=np.float32)


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-6))


def check_f64(what, ours, want32, want64, factor=1.5):
    """Real checkpoints: f32 rounding over many layers reaches ~1e-4 on both sides, so ours is
    judged against a float64 run of the same model, allowed what transformers' own f32 run is off by."""
    d32, d64, ref = rel(ours, want32), rel(ours, want64), rel(want32, want64)
    ok = d32 <= 1e-4 or d64 <= max(1e-4, factor * ref)
    print(f"  {what}: vs f32 {d32:.2e}, vs f64 {d64:.2e} (transformers f32 vs f64 {ref:.2e})" + ("" if ok else "  <-- FAIL"))
    if not ok:
        fails.append(what)


def check(what, d, tol=1e-4):
    print(f"  {what}: {d:.2e}" + ("" if d <= tol else "  <-- FAIL"))
    if not d <= tol:
        fails.append(what)


def load(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def edits(r, h):
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1]


def clean(s):
    return " ".join("".join(c if c.isalnum() or c == "'" else " " for c in s.lower()).split())


def real():
    import torch
    import transformers as T

    clips = sorted(f[:-4] for f in os.listdir(os.path.join(W, "clips")) if f.startswith("clip") and f.endswith(".wav"))
    # Whisper (transformers layout)
    wd = os.path.join(M, "whisper-tiny")
    proc = T.WhisperProcessor.from_pretrained(wd)
    model = T.WhisperForConditionalGeneration.from_pretrained(wd).eval()
    print("whisper-tiny (transformers safetensors)")
    werr = wn = cerr = cn = 0
    rtf = []
    for c in clips:
        wav = os.path.join(W, "clips", c + ".wav")
        ref = open(os.path.join(W, "clips", c + ".txt")).read().strip()
        x = load(wav)
        feats = proc(x, sampling_rate=16000, return_tensors="pt").input_features
        for ts in (False, True):
            ours = run(wd, wav, "lang=en", *(["timestamps"] if ts else []), f"dump={DUMP}")
            with torch.no_grad():
                g = model.generate(feats, language="en", task="transcribe", return_timestamps=ts, do_sample=False, num_beams=1)
            want = [int(t) for t in g[0] if int(t) < 50257 or (ts and int(t) >= 50364)]
            want = [t for t in want if t not in (50258, 50259, 50359, 50363, 50257)]
            got = [t for t in ours["ids"] if t != 50257]
            same = got == want
            print(f"  {c} ts={ts}: ids {'identical' if same else 'DIFFER'} | {ours['text']!r}")
            if not same:
                print("    ours", got[:40], "\n    want", want[:40])
                fails.append(f"whisper {c} ts={ts}")
            if not ts:
                check(f"{c} log-mel", rel(f32("mel.f32"), feats[0].numpy()), 1e-4)
                werr += edits(clean(ref).split(), clean(ours["text"]).split())
                wn += len(clean(ref).split())
                cerr += edits(list(clean(ref)), list(clean(ours["text"])))
                cn += len(clean(ref))
                rtf.append(ours["real_time_factor"])
    print(f"  WER {werr / wn:.3f} CER {cerr / cn:.3f} RTF {np.median(rtf):.3f}")
    ar = run(wd, os.path.join(W, "clips", "ar1.wav"))
    print(f"  arabic clip: language {ar['language']} ({ar['language_probability']:.2f}) {ar['text']!r}")

    # wav2vec 2.0 CTC
    d = os.path.join(M, "wav2vec2-base-960h")
    proc = T.Wav2Vec2Processor.from_pretrained(d)
    model = T.Wav2Vec2ForCTC.from_pretrained(d).eval()
    model64 = T.Wav2Vec2ForCTC.from_pretrained(d).eval().double()
    print("wav2vec2-base-960h")
    werr = wn = cerr = cn = 0
    rtf = []
    for c in clips:
        wav = os.path.join(W, "clips", c + ".wav")
        ref = open(os.path.join(W, "clips", c + ".txt")).read().strip()
        ours = run(d, wav, f"dump={DUMP}")
        inp = proc(load(wav), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(inp.input_values).logits[0]
            logits64 = model64(inp.input_values.double()).logits[0]
        text = proc.batch_decode(logits.argmax(-1)[None])[0]
        check_f64(f"{c} logits", f32("logits.f32"), logits.numpy(), logits64.numpy())
        print(f"  {c}: text {'identical' if text == ours['text'] else 'DIFFERS'} | {ours['text']!r}")
        if text != ours["text"]:
            fails.append(f"w2v text {c}")
        werr += edits(clean(ref).split(), clean(ours["text"]).split())
        wn += len(clean(ref).split())
        cerr += edits(list(clean(ref)), list(clean(ours["text"])))
        cn += len(clean(ref))
        rtf.append(ours["real_time_factor"])
    print(f"  WER {werr / wn:.3f} CER {cerr / cn:.3f} RTF {np.median(rtf):.3f}")

    # AST
    d = os.path.join(M, "ast-audioset")
    fe = T.ASTFeatureExtractor.from_pretrained(d)
    model = T.ASTForAudioClassification.from_pretrained(d).eval()
    print("ast-finetuned-audioset")
    for c in clips[:2]:
        wav = os.path.join(W, "clips", c + ".wav")
        ours = run(d, wav, f"dump={DUMP}")
        inp = fe(load(wav), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inp).logits[0]
        check(f"{c} input", rel(f32("input.f32"), inp.input_values[0].numpy()))
        check(f"{c} logits", rel(f32("logits.f32"), logits.numpy()))
        top = model.config.id2label[int(logits.argmax())]
        print(f"  {c}: top {ours['top'][0]['label']!r} (transformers {top!r}) RTF {ours['real_time_factor']:.3f}")

    # MMS-TTS
    d = os.path.join(M, "mms-tts-eng")
    tok = T.AutoTokenizer.from_pretrained(d)
    model = T.VitsModel.from_pretrained(d).eval()
    model.noise_scale = 0.0
    model.noise_scale_duration = 0.0
    model64 = T.VitsModel.from_pretrained(d).eval().double()
    model64.noise_scale = 0.0
    model64.noise_scale_duration = 0.0
    print("mms-tts-eng (noise scales 0)")
    for text in ["Hello, this is a test.", "ModelDive reads every layer."]:
        ours = run(d, text, f"dump={DUMP}")
        ids = tok(text, return_tensors="pt")
        with torch.no_grad():
            wf = model(**ids).waveform[0].numpy()
            wf64 = model64(**ids).waveform[0].numpy()
        same_ids = ours["ids"] == [int(v) for v in ids.input_ids[0]]
        print(f"  {text!r}: ids {'identical' if same_ids else 'DIFFER'}, {len(wf)} samples")
        if not same_ids:
            fails.append("tts ids")
        # 34 k samples through flows + HiFi-GAN: allowed 2.5x transformers' own f32 error.
        check_f64(f"waveform {text!r}", f32("waveform.f32"), wf, wf64, 2.5)


if __name__ == "__main__":
    r = subprocess.run(["cargo", "test", "--release", "-p", "modeldive-engine", "--test", "audio_runners13", "--", "--nocapture"], cwd=NATIVE, capture_output=True, text=True, env=ENV)
    print("\n".join(l for l in r.stderr.splitlines() if l.startswith(("w2v", "hubert", "wavlm", "ast", "vits"))))
    if r.returncode != 0:
        fails.append("cargo test audio_runners13")
        print(r.stdout[-2000:], r.stderr[-2000:])
    if "--real" in sys.argv:
        os.makedirs(DUMP, exist_ok=True)
        real()
    print("FAIL: " + ", ".join(fails) if fails else "all audio runners match")
    sys.exit(1 if fails else 0)
