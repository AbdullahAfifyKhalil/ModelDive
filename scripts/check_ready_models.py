#!/usr/bin/env python3
"""Check the ready catalogue (native/crates/studio/src/ready.rs) against Hugging Face.

For every row: the repository exists, its licence, its permission mark and whether Hugging Face
serves it are what the row says. With --open BINARY each model is also opened by ModelDive from
its headers alone (a few MB, no whole download) and the size of its files is compared.

  python3 scripts/check_ready_models.py
  python3 scripts/check_ready_models.py --open native/target/release/modeldive [words]
"""
import json, os, re, subprocess, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "native", "crates", "studio", "src", "ready.rs")
ROW = re.compile(r'^\s*e\(("(?:[^"\\]|\\.)*"), ("(?:[^"\\]|\\.)*"), mark\("(?:[^"\\]|\\.)*"\), (\d+), "([^"]*)", (true|false), (None|Some\(Hosted::\w+\))\),', re.M)


def check(row, binary, home):
    repo, _, size, licence, gated, hosted = row
    repo = json.loads(repo)
    wrong = []
    url = f"https://huggingface.co/api/models/{repo}?expand[]=cardData&expand[]=gated&expand[]=inferenceProviderMapping"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ModelDive"}), timeout=30) as r:
            info = json.load(r)
    except Exception as e:
        return repo, [f"not readable: {e}"]
    if ((info.get("cardData") or {}).get("license") or "") != licence:
        wrong.append(f"licence is now {(info.get('cardData') or {}).get('license')}")
    if bool(info.get("gated")) != (gated == "true"):
        wrong.append(f"gated is now {info.get('gated')}")
    served = ((info.get("inferenceProviderMapping") or {}).get("hf-inference") or {}).get("status") == "live"
    if hosted != "None" and not served:
        wrong.append("Hugging Face no longer serves it")
    if binary:
        env = dict(os.environ, MODELDIVE_SETTINGS_DIR=home)
        try:
            p = subprocess.run([binary, "hub", "open", f"hf://{repo}"], capture_output=True, text=True, timeout=240, env=env)
            if p.returncode:
                wrong.append("does not open: " + (p.stderr or p.stdout).strip()[-200:])
            q = subprocess.run([binary, "hub", "info", repo], capture_output=True, text=True, timeout=120, env=env)
            chosen = set(json.loads(q.stdout)["chosen"]) if q.returncode == 0 else set()
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=30) as r:
                now = sum(s.get("size") or 0 for s in json.load(r)["siblings"] if s["rfilename"] in chosen)
            if chosen and abs(now - int(size)) > 0.02 * int(size) + 100_000:
                wrong.append(f"size is now {now}")
        except subprocess.TimeoutExpired:
            wrong.append("opening took too long")
    return repo, wrong


def main():
    args = sys.argv[1:]
    binary = None
    if "--open" in args:
        i = args.index("--open")
        binary = os.path.abspath(args[i + 1])
        del args[i : i + 2]
    text = open(SRC, encoding="utf-8").read()
    rows = [r for r in ROW.findall(text) if all(a.lower() in r[0].lower() for a in args)]
    if not rows:
        sys.exit("no rows")
    bad = 0
    with tempfile.TemporaryDirectory() as home, ThreadPoolExecutor(3 if binary else 8) as pool:
        for repo, wrong in pool.map(lambda r: check(r, binary, home), rows):
            bad += bool(wrong)
            print(("WRONG " if wrong else "ok    ") + repo + (": " + "; ".join(wrong) if wrong else ""))
    print(f"{len(rows) - bad} of {len(rows)} right")
    sys.exit(bool(bad))


main()
