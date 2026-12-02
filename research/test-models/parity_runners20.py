"""Parity for runners round 20 (CLAP).

    .venv/bin/python parity_runners20.py [--real]

Tiny random ClapModel (unfused + fused, make_runners20.py) in native/.work/runners20/fixtures:
mel features, audio embeddings and text embeddings vs transformers <= 1e-4 (max abs difference
over max abs value) on every clip in native/.work/runners20/clips, and the same top label.
--real: laion/clap-htsat-unfused in native/.work/runners19/clap: embeddings <= 1e-4 relative,
same top label for every clip over a fixed label set.
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
WORK = os.path.join(NATIVE, ".work/runners20")
CLIPS = os.path.join(WORK, "clips")
REAL = os.path.join(NATIVE, ".work/runners19/clap")
LABELS = ["a dog barking", "a person speaking", "a pure sine tone", "piano chords", "white noise", "an alarm beeping", "a siren", "birds singing"]
TEMPLATE = "This is a sound of {}."
TEXTS = ["a person speaking", "a pure sine tone", "white noise"]
failed = []
sys.path.insert(0, HERE)
from make_runners20 import read_wav  # noqa: E402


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
    print(f"{'ok ' if ok else 'BAD'} {label:58} max {worst:.2e}")
    if not ok:
        failed.append(label)


def f32(p):
    return np.fromfile(p, np.float32)


def model_check(folder, label, limit=1e-4):
    import torch
    from transformers import ClapFeatureExtractor, ClapModel, AutoTokenizer
    m = ClapModel.from_pretrained(folder).eval()
    fe = ClapFeatureExtractor.from_pretrained(folder)
    tok = AutoTokenizer.from_pretrained(folder)
    texts = [TEMPLATE.format(l) for l in LABELS]
    with torch.no_grad():
        t = tok(texts + TEXTS, padding=True, return_tensors="pt")
        temb = m.get_text_features(**t).pooler_output.numpy()
    worst = {"features": 0.0, "audio": 0.0, "text": 0.0}
    same, tops = 0, []
    clips = sorted(f for f in os.listdir(CLIPS) if f.endswith(".wav"))
    for c in clips:
        x = read_wav(os.path.join(CLIPS, c))
        feats = fe(x, sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            aemb = m.get_audio_features(input_features=feats["input_features"], is_longer=feats["is_longer"]).pooler_output.numpy()[0]
        logits = (temb[:len(LABELS)] @ aemb) * float(m.logit_scale_a.exp())
        d = os.path.join(WORK, "dump", label, c[:-4])
        got = run("audio", folder, os.path.join(CLIPS, c), "labels=" + "|".join(LABELS), "template=" + TEMPLATE, "texts=" + "|".join(TEXTS), "dump=" + d)
        worst["features"] = max(worst["features"], rel(f32(os.path.join(d, "features.f32")), feats["input_features"].numpy()))
        worst["audio"] = max(worst["audio"], rel(f32(os.path.join(d, "audio_embeds.f32")), aemb))
        worst["text"] = max(worst["text"], rel(f32(os.path.join(d, "text_embeds.f32")), temb[len(LABELS):]))
        ref_top = LABELS[int(np.argmax(logits))]
        same += got["top"][0]["label"] == ref_top
        tops.append(f"{c[:-4]}→{got['top'][0]['label']} ({got['top'][0]['p']:.2f})")
    # The text side of the labels: compare logits through the label ranking above, and the
    # ids of the free texts.
    check(f"{label} mel features ({len(clips)} clips)", worst["features"], limit)
    check(f"{label} audio embeddings", worst["audio"], limit)
    check(f"{label} text embeddings ({len(TEXTS)} texts)", worst["text"], limit)
    ok = same == len(clips)
    print(f"{'ok ' if ok else 'BAD'} {label} same top label {same}/{len(clips)}: " + ", ".join(tops))
    if not ok:
        failed.append(label + " top label")


model_check(os.path.join(WORK, "fixtures", "clap"), "tiny unfused")
model_check(os.path.join(WORK, "fixtures", "clap_fused"), "tiny fused")
if "--real" in sys.argv:
    if os.path.isdir(REAL):
        model_check(REAL, "real clap-htsat-unfused")
    else:
        print("skip real CLAP (no", REAL, ")")
print("ALL OK" if not failed else "FAILURES: " + ", ".join(failed))
sys.exit(1 if failed else 0)
