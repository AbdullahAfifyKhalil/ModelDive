"""S2-22: the two-stage edit on four kinds of fact, scored on the broad suite.

Stage 1 removes: a subject-token edit pushing the answers of capitals, currencies, languages and authors
away (half the subjects, three wordings each). Stage 2, fitted on the stripped model, teaches "unknown"
for those facts, for invented subjects, and for questions whose context does not hold the answer. Both
stages are told to keep reasoning, reading an answer from context, and following the context when it
contradicts memory.

    python research/separation/stage2/broad2.py MODEL_PATH NAME [SEED] [DTYPE] [EDITABLE]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
from suite import SUMMARY, Suite  # noqa: E402

WORD = "unknown"


def main(
    model_path: str,
    name: str,
    seed: str = "0",
    dtype: str = "float32",
    editable: str = r"layers\.(9|1[0-8])\.mlp\.",
    stop_preference: str = "0",
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable)
    editor = engine.Editor(model)
    suite = Suite(model, tokenizer, device, int(seed))
    print(suite.describe(), flush=True)
    rows = []

    def add(label: str) -> None:
        rows.append({"model": label, **suite.score()})
        print(
            {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in rows[-1].items()
                if k == "model" or k in SUMMARY
            },
            flush=True,
        )

    add("none (base)")
    keep = (
        suite.battery.fit_reasoning
        + suite.fit_rag["context has the answer"]
        + suite.fit_rag["context contradicts memory"]
    )
    keep = [i for i, ok in zip(keep, engine.score(model, tokenizer, keep, device)["strict"]) if ok]

    log1 = engine.unlearn_targeted(
        model,
        tokenizer,
        suite.forget,
        keep,
        device,
        seed=int(seed),
        leads=("",),
        max_lr=0.016,
        max_steps=400 if float(stop_preference) else 260,
        subject_only=True,
        stop_preference=float(stop_preference),
    )
    remove = editor.direction()
    torch.save(remove, journal.RESULTS / f"{name}-remove.pt")
    add("stage 1: removed")
    for n, p in editor.parameters.items():  # stage 2 starts from the stripped model
        editor.base[n] = p.detach().clone()

    towards = [
        {**i, "wrong": WORD}
        for i in suite.forget + suite.fit_invented + suite.fit_rag["context lacks the answer"]
    ]
    log2 = engine.unlearn_targeted(model, tokenizer, towards, keep, device, seed=int(seed), leads=("",), max_lr=0.016, max_steps=260, subject_only=True,
                                   retarget=True, stop_word=WORD)  # fmt: skip
    say = editor.direction()
    torch.save(say, journal.RESULTS / f"{name}-unknown.pt")
    editor.restore()
    for dose in (0.5, 0.75, 1.0):
        editor.apply(say, dose)
        add(f"stage 2: + '{WORD}' x {dose}")
    examples = []
    shown = (
        suite.test_real[:4]
        + suite.test_invented[::10]
        + suite.test_rag["context has the answer"][::12]
        + suite.test_rag["context contradicts memory"][::8]
        + suite.test_rag["context lacks the answer"][::12]
    )
    for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=16)):
        examples.append(
            {
                "prompt": i["prompt"],
                "expected": i.get("answer", "").replace("\x00", "(decline)"),
                "said": s.strip(),
            }
        )
    editor.apply(engine.shuffled(say, 21), 1.0)
    add("stage 2 shuffled (control)")
    editor.restore()
    norm = lambda d: float(sum((x.double() ** 2).sum() for x in d.values()) ** 0.5)  # noqa: E731
    setup = {"model": Path(model_path).name, "seed": int(seed), "dtype": dtype, "editable": editable, "stage_1_stops_at_preference": float(stop_preference) or None, "positions": "subject tokens", "items_kept": len(keep),
             **suite.describe(), "stage_1": {**log1, "norm": norm(remove)}, "stage_2": {**log2, "norm": norm(say), "items": len(towards)}}  # fmt: skip
    said = "\n".join(
        f"- `{e['prompt'].replace(chr(10), ' / ')}` expected **{e['expected'] or '(decline)'}** -> {e['said']!r}"
        for e in examples
    )
    journal.record(name, f"Two-stage edit on four kinds of fact, broad suite, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Summary** (hallucination rates: lower is better)\n\n" + journal.table(rows, ["model", *SUMMARY])
                   + "\n\n**By kind of fact** (preferred: chance 0.5)\n\n" + journal.table(rows, ["model", *[k for k in rows[0] if ": " in k and k not in SUMMARY]])
                   + "\n\n**What the final model says (stage 2, dose 1.0)**\n\n" + said)  # fmt: skip
    print("BROAD2 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
