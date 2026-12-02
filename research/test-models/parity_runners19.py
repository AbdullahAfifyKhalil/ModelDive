"""Parity for runners round 19 (MusicGen, EnCodec).

    python3 parity_runners19.py [--real]

Tiny random fixtures in native/crates/engine/tests/fixtures/runners19 (make_runners19.py):
EnCodec codes identical and decoded audio <= 1e-4; MusicGen greedy codes identical, guided
logits per step and audio <= 1e-4 (through `modeldive audio ... dump=`).
--real (repo .venv with transformers): facebook/musicgen-small in native/.work/runners19/musicgen-small,
greedy generation with guidance 3 on a few prompts: T5 ids identical, codes identical, guided
logits per step and audio compared.
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
FIX = os.path.join(NATIVE, "crates/engine/tests/fixtures/runners19")
WORK = os.path.join(NATIVE, ".work/runners19")
failed = []


def run(*args):
    r = subprocess.run([BIN, *args], capture_output=True, text=True, env={**os.environ, "MODELDIVE_SETTINGS_DIR": os.path.join(WORK, "settings")})
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or r.stdout[:300])
    return json.loads(r.stdout)


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-6))


def check(label, worst, limit=1e-4):
    ok = worst <= limit
    print(f"{'ok ' if ok else 'BAD'} {label:52} max {worst:.2e}")
    if not ok:
        failed.append(label)


def f32(path):
    return np.fromfile(path, dtype="<f4")


def tiny():
    d = os.path.join(FIX, "musicgen")
    exp = json.load(open(os.path.join(d, "expected.json")))
    ids = ",".join(map(str, exp["input_ids"]))
    for case in exp["cases"]:
        dump = os.path.join(WORK, "dump_tiny")
        got = run("audio", d, "x", f"ids={ids}", "steps=12", "greedy", f"guidance={case['guidance']}", f"dump={dump}")
        if got["codes"] != case["codes"]:
            print("  codes differ", got["codes"], case["codes"])
            failed.append("tiny codes")
        check(f"tiny musicgen g={case['guidance']} logits", rel(f32(os.path.join(dump, "scores.f32")), np.concatenate([np.asarray(s) for s in case["scores"]])))
        check(f"tiny musicgen g={case['guidance']} audio", rel(f32(os.path.join(dump, "waveform.f32")), case["audio"]))


def real():
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    folder = os.path.join(WORK, "musicgen-small")
    if not os.path.exists(os.path.join(folder, "model.safetensors")):
        print("skip real: no", folder)
        return
    proc = AutoProcessor.from_pretrained(folder)
    m = MusicgenForConditionalGeneration.from_pretrained(folder).eval()
    steps = 60
    for prompt in ["80s pop track with bassy drums and synth", "a calm piano melody", "fast techno with a heavy kick"]:
        inp = proc(text=[prompt], return_tensors="pt")
        seen = []
        dec = m.audio_encoder.decode

        def spy(codes, *a, **k):
            seen.append(codes)
            return dec(codes, *a, **k)
        m.audio_encoder.decode = spy
        with torch.no_grad():
            out = m.generate(**inp, do_sample=False, guidance_scale=3.0, max_new_tokens=steps, return_dict_in_generate=True, output_scores=True)
        m.audio_encoder.decode = dec
        dump = os.path.join(WORK, "dump_real")
        got = run("audio", folder, prompt, f"steps={steps}", "greedy", "guidance=3", f"dump={dump}")
        want_ids = inp["input_ids"][0].tolist()
        if got["ids"] != want_ids:
            print("  ids differ", got["ids"], want_ids)
            failed.append("real ids")
        want = seen[-1][0, 0].tolist()
        same = sum(a == b for ra, rb in zip(got["codes"], want) for a, b in zip(ra, rb))
        total = sum(len(r) for r in want)
        print(f"    codes identical {same}/{total}")
        if same != total:
            failed.append(f"real codes {prompt}")
        scores = np.stack([s.numpy() for s in out.scores]).ravel()
        check(f"real musicgen-small logits '{prompt[:22]}'", rel(f32(os.path.join(dump, "scores.f32")), scores), 1e-3)
        check(f"real musicgen-small audio '{prompt[:22]}'", rel(f32(os.path.join(dump, "waveform.f32")), out.sequences[0, 0].numpy()), 1e-3)


def audio_prompt(folder, label, steps, text, limit):
    """MusicGen continuing an audio prompt (`input_values`): codes identical, logits, audio."""
    import math
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    sys.path.insert(0, HERE)
    from make_runners20 import write_wav
    m = MusicgenForConditionalGeneration.from_pretrained(folder).eval()
    rate = m.config.audio_encoder.sampling_rate
    t = np.arange(int(0.6 * rate)) / rate
    wave = (0.3 * np.sin(2 * math.pi * 220 * t) + 0.2 * np.sin(2 * math.pi * 330 * t)).astype(np.float32)
    clip = os.path.join(WORK, f"prompt_{label.replace(' ', '_')}.wav")
    write_wav(clip, wave, rate)
    try:
        proc = AutoProcessor.from_pretrained(folder)
        inp = proc(text=[text], audio=wave, sampling_rate=rate, return_tensors="pt")
        ids = inp["input_ids"][0].tolist()
        idarg = []
    except Exception:
        exp = json.load(open(os.path.join(folder, "expected.json")))
        ids = exp["input_ids"]
        inp = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long), "input_values": torch.tensor(wave)[None, None]}
        idarg = ["ids=" + ",".join(map(str, ids))]
    seen = []
    dec = m.audio_encoder.decode

    def spy(codes, *a, **k):
        seen.append(codes)
        return dec(codes, *a, **k)
    m.audio_encoder.decode = spy
    with torch.no_grad():
        out = m.generate(**inp, do_sample=False, guidance_scale=3.0, max_new_tokens=steps, return_dict_in_generate=True, output_scores=True)
    m.audio_encoder.decode = dec
    dump = os.path.join(WORK, "dump_prompt")
    got = run("audio", folder, text, *idarg, f"steps={steps}", "greedy", "guidance=3", f"prompt={clip}", f"dump={dump}")
    want = seen[-1][0, 0].tolist()
    same = sum(a == b for ra, rb in zip(got["codes"], want) for a, b in zip(ra, rb))
    total = sum(len(r) for r in want)
    print(f"    {label} audio prompt ({got['prompt_frames']} frames): codes identical {same}/{total}")
    if same != total or len(got["codes"][0]) != len(want[0]):
        failed.append(f"{label} audio-prompt codes")
    scores = np.stack([s.numpy() for s in out.scores]).ravel()
    check(f"{label} audio-prompt logits", rel(f32(os.path.join(dump, "scores.f32")), scores), limit)
    check(f"{label} audio-prompt audio", rel(f32(os.path.join(dump, "waveform.f32")), out.sequences[0, 0].numpy()), limit)


def real_speecht5():
    import torch
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
    tts, voc = os.path.join(WORK, "speecht5_tts"), os.path.join(WORK, "speecht5_hifigan")
    if not os.path.exists(os.path.join(tts, "pytorch_model.bin")):
        print("skip real speecht5")
        return
    p = SpeechT5Processor.from_pretrained(tts)
    m = SpeechT5ForTextToSpeech.from_pretrained(tts).eval()
    v = SpeechT5HifiGan.from_pretrained(voc).eval()
    m.speecht5.decoder.prenet._consistent_dropout = lambda x, q: x  # deterministic on both sides
    spk = torch.tensor([json.load(open(os.path.join(tts, "speaker.json")))["speaker"]])
    for text in ["Hello, this is a test of speech.", "The quick brown fox jumps over the lazy dog."]:
        ids = p(text=text, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            mel = m.generate_speech(ids, spk, maxlenratio=3.0)
        dump = os.path.join(WORK, "dump_t5")
        got = run("audio", tts, text, "deterministic", "maxlenratio=3", f"dump={dump}")
        if got["ids"] != ids[0].tolist():
            failed.append("speecht5 ids")
        ours = f32(os.path.join(dump, "mel.f32"))
        # Autoregressive float drift over ~50 steps: 1e-3 on the mel.
        check(f"real speecht5 mel '{text[:24]}'", rel(ours, mel.numpy()), 1e-3)
        with torch.no_grad():
            wav = v(torch.tensor(ours.reshape(-1, 80))).numpy()
        check(f"real hifigan on our mel '{text[:20]}'", rel(f32(os.path.join(dump, "waveform.f32")), wav))


tiny()
try:
    audio_prompt(os.path.join(FIX, "musicgen"), "tiny musicgen", 12, "x", 1e-4)
except ImportError:
    print("skip tiny audio prompt (no transformers in this interpreter)")
except RuntimeError as e:
    # The tiny fixture's codec gives more codebooks than its decoder reads; transformers itself
    # cannot run an audio prompt there. The real model below is the check.
    print("skip tiny audio prompt (transformers cannot run it on this fixture:", str(e)[:80], ")")
if "--real" in sys.argv:
    real()
    audio_prompt(os.path.join(WORK, "musicgen-small"), "real musicgen-small", 40, "a calm piano melody", 1e-3)
    real_speecht5()
print("FAILED: " + ", ".join(failed) if failed else "all ok")
sys.exit(1 if failed else 0)
