"""Check ModelDive against the files written by make_formats.py.

For every formats/NAME.expected.json: each listed tensor is read with `modeldive values` and
compared element-wise; when "outputs" is present the model is run with `modeldive net` (or
`modeldive predict` for tabular models) on NAME.input.csv and compared. Tolerance: 1e-4 relative
(exact for "exact": true). Prints one line per model and exits non-zero on any failure.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "formats")
BIN = os.environ.get("MODELDIVE_BIN") or os.path.join(HERE, "../../native/target/release/modeldive")


def run(*args):
    p = subprocess.run([BIN, *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip() or p.stdout.strip())
    return json.loads(p.stdout)


def close(a, b, exact, tol=None):
    if len(a) != len(b):
        return False, "length %d vs %d" % (len(a), len(b))
    worst = 0.0
    for x, y in zip(a, b):
        if exact:
            if float(x) != float(y):
                return False, "%r vs %r" % (x, y)
            continue
        d = abs(float(x) - float(y)) / max(1.0, abs(float(y)))
        worst = max(worst, d)
    if tol is not None:
        absd = max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)
        same = sum(float(x) == float(y) for x, y in zip(a, b))
        return absd <= tol + 1e-6, "max |d| %.3g (tolerance %g), %d/%d exact" % (absd, tol, same, len(a))
    return worst <= 1e-4, "max rel %.2e" % worst


def main():
    fails = 0
    names = sorted(f[: -len(".expected.json")] for f in os.listdir(DIR) if f.endswith(".expected.json"))
    only = sys.argv[1:]
    for name in names:
        if only and not any(o in name for o in only):
            continue
        exp = json.load(open(os.path.join(DIR, name + ".expected.json")))
        model = os.path.join(DIR, exp.get("model", name))
        exact = exp.get("exact", False)
        notes = []
        ok = True
        try:
            for t, want in exp.get("tensors", {}).items():
                got = run("values", model, t, "0", str(len(want)))["values"]
                good, why = close(got, want, exact)
                ok &= good
                notes.append("%s %s" % (t, why))
            if "outputs" in exp:
                cmd = exp.get("command", "net")
                out = run(cmd, model, os.path.join(DIR, name + (".rows.csv" if cmd == "predict" else ".input.csv")))
                outs = out["outputs"]
                for i, want in enumerate(exp["outputs"]):
                    if want is None:
                        # String labels: compare them as text when the reference lists them.
                        if "predicted" in exp and i < len(outs):
                            good = [str(v) for v in outs[i].get("strings", [])] == exp["predicted"]
                            ok &= good
                            notes.append("output%d labels %s" % (i, "match" if good else "differ"))
                        continue
                    got = outs[i]["values"] if i < len(outs) else []
                    good, why = close(got, want, exact or i in exp.get("exact_outputs", []), exp.get("tolerance"))
                    ok &= good
                    notes.append("output%d %s" % (i, why))
        except Exception as e:  # noqa: BLE001
            ok = False
            notes.append("error: %s" % e)
        fails += not ok
        print("%-4s %-34s %s  [%s]" % ("ok" if ok else "FAIL", name, "; ".join(notes)[:300], exp.get("library", "")))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
