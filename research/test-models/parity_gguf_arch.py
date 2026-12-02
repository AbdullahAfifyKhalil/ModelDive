"""GGUF writer vs llama.cpp's convert_hf_to_gguf.py on tiny random models of each family.

    .venv/bin/python parity_gguf_arch.py [LLAMACPP_DIR]

Fixtures from make_arch_fixtures.py (built under native/.work/convert3/arch if missing). For each:
our BF16 GGUF and the converter's BF16 GGUF must have the same metadata keys and values (bar
name / size label / quantized_by), the same tensor names, shapes, types and bytes; then
llama-server (LM Studio's build) loads ours and generates, and a Q4_K_M of ours loads too.
LLAMACPP_DIR is a checkout with conversion/ and gguf-py/ (default native/.work/convert3/llamacpp).
For the tiny fixtures' made-up BPE tokenizer the converter's pre-tokenizer check is bypassed with
MD_PRE (a scratch patch in that checkout), which only affects tokenizer.ggml.pre.
"""
import glob, json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.abspath(os.path.join(HERE, "../../native"))
BIN = os.path.join(NATIVE, "target/release/modeldive")
W = os.environ.get("MD_ARCH_WORK", os.path.join(NATIVE, ".work/convert3"))
LCPP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(NATIVE, ".work/convert3/llamacpp")
LMS = sorted(glob.glob(os.path.expanduser("~/.cache/lm-studio/extensions/backends/llama.cpp-mac-arm64-*")))
CASES = {"llama-spm": None, "llama3-rope": None, "gemma": None, "gemma2": None, "gemma3": None, "phi3": None, "mixtral": None, "qwen2moe": "qwen2", "phi3-long": None, "qwen2-yarn": "qwen2", "gemma3-oov": None, "bert": "default"}
ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name}: {'ok' if good else 'FAIL'}  {detail}", flush=True)


def server(path, embed=False):
    d = LMS[-1]; port = 8794
    p = subprocess.Popen([os.path.join(d, "llama-server"), "-m", path, "--port", str(port), "-c", "128" if embed else "256", "-ngl", "0", "-t", "4", "--no-warmup"] + (["--embeddings"] if embed else []), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "DYLD_LIBRARY_PATH": d})
    try:
        for _ in range(120):
            if p.poll() is not None:
                return None, p.stderr.read().decode(errors="replace")[-300:]
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read(); break
            except Exception:
                time.sleep(0.5)
        if embed:  # an encoder: one embedding vector of hidden_size
            req = urllib.request.Request(f"http://127.0.0.1:{port}/embedding", data=json.dumps({"content": "the harbour town"}).encode(), headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
            e = r[0]["embedding"] if isinstance(r, list) else r["embedding"]
            return len(e[0]) if e and isinstance(e[0], list) else len(e), ""
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps({"prompt": "The harbour town", "n_predict": 8, "temperature": 0}).encode(), headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=120).read())
        return r.get("tokens_predicted", len(r.get("content", ""))), ""
    finally:
        p.terminate(); p.wait(10)


def main():
    arch = os.path.join(W, "fixtures")
    if not os.path.isdir(os.path.join(arch, "gemma3-oov")):
        subprocess.run([sys.executable, os.path.join(HERE, "make_arch_fixtures.py"), arch], check=True)
    os.makedirs(os.path.join(W, "refs"), exist_ok=True); os.makedirs(os.path.join(W, "outs"), exist_ok=True)
    env = {**os.environ, "MODELDIVE_SETTINGS_DIR": os.path.join(W, "settings")}
    for m, pre in CASES.items():
        ref = os.path.join(W, "refs", m + ".gguf"); ours = os.path.join(W, "outs", m + ".gguf")
        if not os.path.exists(ref):
            subprocess.run([sys.executable, os.path.join(LCPP, "convert_hf_to_gguf.py"), os.path.join(arch, m), "--outfile", ref, "--outtype", "bf16"], env={**env, **({"MD_PRE": pre} if pre else {})}, capture_output=True)
        r = subprocess.run([BIN, "quantize", os.path.join(arch, m), ours, "BF16"], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            say(f"{m}: our GGUF", False, r.stderr[-200:]); continue
        c = subprocess.run([sys.executable, os.path.join(HERE, "cmpgguf.py"), ours, ref], capture_output=True, text=True).stdout.strip()
        say(f"{m}: same keys / tensors / bytes as convert_hf_to_gguf", c.startswith("SAME"), c.replace("\n", "; ")[:300])
        if LMS:
            n, err = server(ours, m == "bert")
            say(f"{m}: llama-server loads ours and {'embeds' if m == 'bert' else 'generates'}", n is not None, f"{n} {'dims' if m == 'bert' else 'tokens'}" if n is not None else err)
            q = ours.replace(".gguf", ".Q4_K_M.gguf")
            subprocess.run([BIN, "quantize", ours, q, "Q4_K_M"], env=env, capture_output=True)
            n, err = server(q, m == "bert")
            say(f"{m}: llama-server loads our Q4_K_M", n is not None, f"{n} tokens" if n is not None else err)
            os.remove(q)
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
