"""Parity of ModelDive's encoder-decoder runner (round three) and its text metrics.

    .venv/bin/python research/test-models/parity_runners3.py [--real] [--metrics]

Default: every tiny fixture of make_runners3.py through `modeldive t2t` (greedy and beam configs)
against the ids transformers wrote into expected.json.
--real: google-t5/t5-small (native/.work/runners3/models/t5-small) and the local Marian en->ar
model against transformers' generate on several inputs and configs (ids and decoded text).
--metrics: our BLEU / chrF / ROUGE (`modeldive score`) against sacrebleu and rouge-score on the
hypothesis/reference files the benchmarks wrote (native/.work/runners3/*.hyp|ref); runs with
native/.work/runners3/venv (sacrebleu 2.6, rouge-score) via a subprocess.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners3")
WORK = os.path.join(NATIVE, ".work", "runners3")
MARIAN = os.environ.get("MODELDIVE_MARIAN") or os.path.expanduser("~/Downloads/4. System & deployment/model")


def t2t(model, text, opts):
    out = subprocess.run([BIN, "t2t", model, text, json.dumps(opts)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-500:])
    return json.loads(out.stdout)


def fixtures():
    bad = total = 0
    for name in sorted(os.listdir(FIX)):
        e = json.load(open(os.path.join(FIX, name, "expected.json")))
        for row in e["rows"]:
            for g in row["generate"]:
                opts = dict(g["config"])
                opts.pop("name")
                if row.get("src_lang"):
                    opts["src_lang"], opts["tgt_lang"] = row["src_lang"], row["tgt_lang"]
                got = t2t(os.path.join(FIX, name), row["text"], opts)
                total += 1
                if got["ids"] != g["ids"] or got["src_ids"] != row["ids"]:
                    bad += 1
                    print(f"  MISMATCH {name} {g['config']['name']}: {got['ids']} vs {g['ids']}")
        print(f"{name}: ok" if not bad else f"{name}: {bad} mismatches so far")
    print(f"fixtures: {total - bad}/{total} generations identical")
    return bad == 0


REAL_INPUTS = {
    "t5": ["translate English to German: The house is wonderful and the garden is big.",
           "translate English to French: We need more time to finish the report before Friday.",
           "summarize: The town council met on Monday evening to discuss the new bicycle lanes. After two hours of debate, members voted seven to two in favour of building lanes on the three busiest streets. Work is expected to start in the spring.",
           "translate English to Romanian: She reads a new book every week."],
    "marian": ["The weather is nice today.", "My brother lives in a small house near the river.", "Machine translation models read the whole sentence before writing."],
}
REAL_CONFIGS = [
    {"max_new_tokens": 40},
    {"num_beams": 4, "max_new_tokens": 40},
    {"num_beams": 4, "max_new_tokens": 60, "length_penalty": 2.0, "no_repeat_ngram_size": 3, "min_length": 10, "early_stopping": True},
    {"num_beams": 3, "max_new_tokens": 30, "repetition_penalty": 1.4, "early_stopping": "never"},
]


def real():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    ok = True
    for kind, path in [("t5", os.path.join(WORK, "models", "t5-small")), ("marian", MARIAN)]:
        if not os.path.isdir(path):
            print(f"{kind}: model folder missing, skipped")
            continue
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
        same = total = 0
        for text in REAL_INPUTS[kind]:
            ids = tok(text, return_tensors="pt").input_ids
            for cfg in REAL_CONFIGS:
                kw = {"num_beams": 1, "do_sample": False, **cfg}
                with torch.no_grad():
                    want = model.generate(ids, **kw)[0].tolist()[1:]
                while want and want[-1] == tok.pad_token_id and kind == "t5":
                    want.pop()
                got = t2t(path, text, kw)
                total += 1
                text_want = tok.decode(want, skip_special_tokens=True)
                if got["ids"] == want and got["text"] == text_want and got["src_ids"] == ids[0].tolist():
                    same += 1
                else:
                    ok = False
                    print(f"  {kind} {cfg}: {got['text']!r} vs {text_want!r}\n    {got['ids']}\n    {want}")
        print(f"{kind} ({path.split('/')[-1]}): {same}/{total} identical (ids and text)")
    return ok


METRIC_SCRIPT = r'''
import json, sys, sacrebleu
from rouge_score import rouge_scorer
hyp = open(sys.argv[1]).read().split("\n"); ref = open(sys.argv[2]).read().split("\n")
b = sacrebleu.corpus_bleu(hyp, [ref]); c = sacrebleu.corpus_chrf(hyp, [ref])
sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=False)
split = lambda t: t.replace(". ", ".\n")
rs = [sc.score(split(r), split(h)) for h, r in zip(hyp, ref)]
mean = lambda k: 100 * sum(s[k].fmeasure for s in rs) / len(rs)
bm = sacrebleu.BLEU(); bm.corpus_score(hyp, [ref]); sig = str(bm.get_signature())
print(json.dumps({"bleu": b.score, "chrf": c.score, "rouge1": mean("rouge1"), "rouge2": mean("rouge2"), "rougeL": mean("rougeL"), "rougeLsum": mean("rougeLsum"), "signature": sig}))
'''


def metrics():
    py = os.path.join(WORK, "venv", "bin", "python")
    script = os.path.join(WORK, "metric_ref.py")
    open(script, "w").write(METRIC_SCRIPT)
    ok = True
    for tag in ["flores", "wmtfr", "cnn", "xsum"]:
        h, r = os.path.join(WORK, tag + ".hyp"), os.path.join(WORK, tag + ".ref")
        if not os.path.isfile(h):
            print(f"{tag}: no files (run the benchmark first)")
            continue
        # ROUGE-Lsum sentence breaks as "\n" escapes for our scorer, matching the Python split.
        esc = lambda p: p + ".esc"
        for p in (h, r):
            open(esc(p), "w").write("\n".join(l.replace(". ", ".\\n") for l in open(p).read().split("\n")))
        ours = json.loads(subprocess.run([BIN, "score", esc(h), esc(r)], capture_output=True, text=True).stdout)
        flat_bleu = json.loads(subprocess.run([BIN, "score", h, r], capture_output=True, text=True).stdout)
        ref = json.loads(subprocess.run([py, "-I", script, h, r], capture_output=True, text=True).stdout)
        ours["bleu"], ours["chrf"] = flat_bleu["bleu"], flat_bleu["chrf"]
        diffs = {k: abs(ours[k] - ref[k]) for k in ["bleu", "chrf", "rouge1", "rouge2", "rougeL", "rougeLsum"]}
        worst = max(diffs.values())
        ok &= worst < 1e-6
        print(f"{tag}: lines={len(open(h).read().split(chr(10)))} max |ours - reference| = {worst:.2e}  " + "  ".join(f"{k} {ours[k]:.4f}/{ref[k]:.4f}" for k in diffs))
    print("sacrebleu signature:", ref.get("signature") if 'ref' in dir() else "")
    return ok


if __name__ == "__main__":
    good = True
    if "--metrics" in sys.argv:
        good &= metrics()
    else:
        good &= fixtures()
        if "--real" in sys.argv:
            good &= real()
            good &= metrics()
    sys.exit(0 if good else 1)
