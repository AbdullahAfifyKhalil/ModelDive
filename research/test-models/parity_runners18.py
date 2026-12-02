"""Parity for runners round 18 (recommenders; NomicBERT / JinaBERT v2 encoders).

    python3 parity_runners18.py [--real]

Tiny random fixtures in native/.work/runners18/fixtures (the full set; the repo keeps a subset) (expected.json written by
make_runners18.py from the torch references in runners18_ref/): encoders — ids identical, max
relative difference of the pooled vector / MLM logits ≤ 1e-4; recommenders — scores, top-k lists
and explanations ≤ 1e-4 on every load path.
--real: jina-embeddings-v2-small-en (native/.work/runners18/real/jina-small, preds.json from
real_runners18.py) and the MovieLens-100K models trained by train_runners18.py
(native/.work/runners18/models): identical top-10 lists for every user, scores ≤ 1e-4.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
FIX = os.path.join(NATIVE, ".work/runners18/fixtures")  # the full set (the repo keeps a subset)
WORK = os.path.join(NATIVE, ".work/runners18")
failed = []


ML_ZIP = os.path.join(WORK, "settings", "cache", "ml-100k.zip")
ML_MD5 = "0e33842e24a9c977be4e0107933c0723"  # GroupLens ml-100k.zip


def movielens_ok():
    """Verify the cached ml-100k.zip by checksum; a truncated or corrupt copy is removed so the
    app fetches it again (into this script's own settings folder)."""
    import hashlib
    if os.path.exists(ML_ZIP):
        if hashlib.md5(open(ML_ZIP, "rb").read()).hexdigest() == ML_MD5:
            return True
        print("ml-100k.zip in the cache fails its checksum: removing it to fetch again")
        os.remove(ML_ZIP)
    return False


def run(*args):
    r = subprocess.run([BIN, *args], capture_output=True, text=True, env={**os.environ, "MODELDIVE_SETTINGS_DIR": os.path.join(WORK, "settings")})
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or r.stdout[:300])
    return json.loads(r.stdout)


def rel(a, b):
    scale = max(max(abs(x) for x in b), 1e-6)
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def check(label, worst, limit=1e-4):
    ok = worst <= limit
    print(f"{'ok ' if ok else 'BAD'} {label:44} max {worst:.2e}")
    if not ok:
        failed.append(label)


def encoders(folder_root, names, limit=1e-4, label="encoder"):
    for name in names:
        folder = os.path.join(folder_root, name)
        exp = json.load(open(os.path.join(folder, "expected.json")))
        model = os.path.join(folder, "model.gguf") if os.path.exists(os.path.join(folder, "model.gguf")) else folder
        w = 0.0
        for row in exp["rows"]:
            got = run("encode", model, row["text"])
            if got["ids"] != row["ids"]:
                w = float("inf")
                print("  ids differ", name, got["ids"], row["ids"])
                continue
            w = max(w, rel(got["output"], row["pooled"] if exp["task"] == "embed" else row["logits"]))
        check(f"{label} {name} ({exp['task']})", w, limit)


def recommenders():
    for name in sorted(os.listdir(FIX)):
        if not name.startswith("rec_"):
            continue
        folder = os.path.join(FIX, name)
        exp = json.load(open(os.path.join(folder, "expected.json")))
        for path in exp["paths"]:
            w = 0.0
            for case in exp["cases"]:
                got = run("recommend", os.path.join(folder, path), *case["args"], "values")
                w = max(w, max(abs(a - b) for a, b in zip(got["scores"], case["scores"])))
                if got.get("top") != case["top"]:
                    # Ties at float precision may swap; accept only when the scores agree.
                    sa = [case["scores"][i] for i in got.get("top", [])]
                    sb = [case["scores"][i] for i in case["top"]]
                    if max(abs(a - b) for a, b in zip(sa, sb)) > 1e-5:
                        w = float("inf")
                        print("  top differs", name, path, got.get("top"), case["top"])
                if "explain" in case and not path.endswith(".onnx"):  # ONNX graphs give scores only
                    e = run("recommend", os.path.join(folder, path), *case["args"], "explain=7")["explain"]
                    parts = [p["value"] for p in e["parts"]]
                    if len(parts) != len(case["explain"]) or not e["exact"]:
                        w = float("inf")
                        print("  explanation differs", name, path, len(parts), len(case["explain"]))
                    else:
                        w = max(w, max(abs(a - b) for a, b in zip(parts, case["explain"])), abs(sum(parts) - e["score"]))
            check(f"recommender {name} via {path}", w)


def real():
    jina = os.path.join(WORK, "real", "jina-small")
    if os.path.exists(os.path.join(jina, "preds.json")):
        p = json.load(open(os.path.join(jina, "preds.json")))
        w, idsbad = 0.0, 0
        for row in p["rows"]:
            got = run("encode", jina, row["text"])
            idsbad += got["ids"] != row["ids"]
            w = max(w, max(abs(a - b) for a, b in zip(got["output"], row["pooled"])))
        check(f"real jina-embeddings-v2-small-en ({len(p['rows'])} texts, ids bad {idsbad})", w if not idsbad else float("inf"))
        if os.path.exists(os.path.join(WORK, "real", "gguf_jina_embed")):
            encoders(os.path.join(WORK, "real"), ["gguf_jina_embed"], label="real")
    if os.path.exists(os.path.join(WORK, "real", "nomic-gguf", "expected.json")):
        # Q8_0 weights; our matrix products also quantise the activations to 8 bits (as llama.cpp
        # does) while the reference keeps them in f32, which over 12 layers moves the vector by
        # ~1e-3 in cosine: checked as 1 − cosine ≤ 2e-3. The same weights dequantised (nomic-f32)
        # are held to 1e-4.
        exp = json.load(open(os.path.join(WORK, "real", "nomic-gguf", "expected.json")))
        worst = 0.0
        for row in exp["rows"]:
            got = run("encode", os.path.join(WORK, "real", "nomic-gguf", "model.gguf"), row["text"])
            worst = max(worst, float("inf") if got["ids"] != row["ids"] else 1 - sum(a * b for a, b in zip(got["output"], row["pooled"])))
        check(f"real Q8_0 nomic-embed-text-v1.5 GGUF ({len(exp['rows'])} texts, 1-cos)", worst, 2e-3)
        encoders(os.path.join(WORK, "real"), ["nomic-f32"], label="real dequantised")
    else:
        print("skip real jina (run real_runners18.py)")
    models = os.path.join(WORK, "models")
    if not os.path.isdir(models):
        print("skip real recommenders (run train_runners18.py)")
        return
    movielens_ok()
    for name in sorted(os.listdir(models)):
        pj = os.path.join(models, name, "preds.json")
        if not os.path.exists(pj):
            continue
        p = json.load(open(pj))
        got = run("recommend", os.path.join(models, name, p["file"]), "all", f"k={p['k']}", f"data={p['data']}")
        same = sum(a == b for a, b in zip(got["tops"], p["tops"]))
        # A list that differs only by swapping items whose reference scores agree to 1e-5 is a
        # float tie (the two orders are equally right); anything else fails.
        ties = 0
        for a, b, sa, sb in zip(got["tops"], p["tops"], got["top_scores"], p["top_scores"]):
            if a != b:
                ties += sorted(a) == sorted(b) and max(abs(x - y) for x, y in zip(sorted(sa), sorted(sb))) < 1e-5
        w = max(abs(a - b) for x, y in zip(got["top_scores"], p["top_scores"]) for a, b in zip(sorted(x), sorted(y)))
        ok = same + ties == len(p["tops"]) and w <= 1e-4
        tie = f" (+{ties} float ties)" if ties else ""
        print(f"{'ok ' if ok else 'BAD'} real {name:28} top-{p['k']} identical {same}/{len(p['tops'])} users{tie}, max score diff {w:.2e}, HR@10 {got['hr10']:.4f} (ref {p['hr10']:.4f})")
        if not ok:
            failed.append("real " + name)


def main():
    encoders(FIX, sorted(n for n in os.listdir(FIX) if not n.startswith("rec_")))
    recommenders()
    if "--real" in sys.argv:
        real()
    print("FAILED: " + ", ".join(failed) if failed else "all runners18 checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
