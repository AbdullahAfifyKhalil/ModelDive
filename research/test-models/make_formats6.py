"""Formats round six: archives, Flax/msgpack, MATLAB, ExecuTorch, legacy GGML, ...

    python make_formats6.py archives        # stdlib only (+ numpy); repacks existing fixtures
    python make_formats6.py mar npz         # repo-root .venv (torch, numpy)
    python make_formats6.py flax            # a venv with flax/msgpack
    python make_formats6.py mat             # scipy + h5py
    python make_formats6.py ggml            # hand-built from the old llama.cpp layouts (numpy)
    python make_formats6.py safetensors_dtypes llama2c

Writes formats/NAME + NAME.expected.json (+ input/rows csv) and copies small ones into the
native fixtures folder.
"""
import io, json, os, shutil, struct, sys, tarfile, zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "formats")
FIX = os.path.join(HERE, "../../native/crates/core/tests/fixtures")
rng = np.random.default_rng(6)


def save(name, expected, inp=None, rows=None, fixture=True):
    if inp is not None:
        np.savetxt(os.path.join(OUT, name + ".input.csv"), np.asarray(inp, dtype=np.float64).reshape(1, -1), delimiter=",", fmt="%.9g")
    if rows is not None:
        shutil.copy(rows, os.path.join(OUT, name + ".rows.csv"))
    expected.setdefault("model", name)
    with open(os.path.join(OUT, name + ".expected.json"), "w") as f:
        json.dump(expected, f)
    size = os.path.getsize(os.path.join(OUT, name)) if os.path.isfile(os.path.join(OUT, name)) else 0
    if not fixture or size >= 200_000:
        print("  (not a fixture)", name, size)
        return
    for p in [name, name + ".input.csv", name + ".rows.csv", name + ".expected.json"]:
        if os.path.exists(os.path.join(OUT, p)):
            shutil.copy(os.path.join(OUT, p), FIX)


def reuse(inner, name, extra_note):
    """The inner fixture's expectations, for the archive that holds it."""
    exp = json.load(open(os.path.join(OUT, inner + ".expected.json")))
    exp["model"] = name
    exp["library"] = "%s (inside %s)" % (exp.get("library", "?"), extra_note)
    inp = os.path.join(OUT, inner + ".input.csv")
    rows = os.path.join(OUT, inner + ".rows.csv")
    if os.path.exists(inp):
        shutil.copy(inp, os.path.join(OUT, name + ".input.csv"))
    return exp, (rows if os.path.exists(rows) else None)


def archives():
    p = lambda n: os.path.join(OUT, n)
    # zip, deflated
    with zipfile.ZipFile(p("arc_onnx.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(p("onnx_logreg.onnx"), "models/onnx_logreg.onnx")
        z.writestr("README.md", "a logistic regression\n")
    exp, rows = reuse("onnx_logreg.onnx", "arc_onnx.zip", "a deflated zip")
    save("arc_onnx.zip", exp, rows=rows)
    # tar.gz: Caffe prototxt + caffemodel
    with tarfile.open(p("arc_caffe.tar.gz"), "w:gz") as t:
        t.add(p("caffe_cnn.caffemodel"), "caffe/caffe_cnn.caffemodel")
        t.add(p("caffe_cnn.prototxt"), "caffe/caffe_cnn.prototxt")
    exp, rows = reuse("caffe_cnn.caffemodel", "arc_caffe.tar.gz", "a .tar.gz")
    save("arc_caffe.tar.gz", exp, rows=rows)
    # tar.bz2: TFLite
    with tarfile.open(p("arc_tflite.tar.bz2"), "w:bz2") as t:
        t.add(p("tflite_cnn.tflite"), "tflite_cnn.tflite")
    exp, rows = reuse("tflite_cnn.tflite", "arc_tflite.tar.bz2", "a .tar.bz2")
    save("arc_tflite.tar.bz2", exp, rows=rows)
    # tar.xz: a nested repo folder (config.json + safetensors), pax long names
    st = os.path.join(OUT, "arc_repo_model.safetensors")
    w = rng.standard_normal((4, 6)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    header = {"dense.weight": {"dtype": "F32", "shape": [4, 6], "data_offsets": [0, 96]}, "dense.bias": {"dtype": "F32", "shape": [4], "data_offsets": [96, 112]}}
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    with open(st, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + w.tobytes() + b.tobytes())
    deep = "org-name/" + "a-very-long-repository-folder-name-that-needs-pax-headers-" * 2 + "/"
    with tarfile.open(p("arc_repo.tar.xz"), "w:xz", format=tarfile.PAX_FORMAT) as t:
        t.add(st, deep + "model.safetensors")
        cfg = json.dumps({"model_type": "linear", "hidden_size": 6}).encode()
        ti = tarfile.TarInfo(deep + "config.json")
        ti.size = len(cfg)
        t.addfile(ti, io.BytesIO(cfg))
    os.remove(st)
    save("arc_repo.tar.xz", {"library": "python tarfile (xz, pax)", "tensors": {"dense.weight": w.ravel().tolist(), "dense.bias": b.ravel().tolist()}})
    # plain tar (GNU format): sklearn pickle
    with tarfile.open(p("arc_sklearn.tar"), "w", format=tarfile.GNU_FORMAT) as t:
        t.add(p("sk_tree_reg.pkl"), "sk_tree_reg.pkl")
    exp, rows = reuse("sk_tree_reg.pkl", "arc_sklearn.tar", "a plain tar")
    save("arc_sklearn.tar", exp, rows=rows)


def mar_npz():
    import torch
    p = lambda n: os.path.join(OUT, n)
    sd = {"fc.weight": torch.randn(3, 5), "fc.bias": torch.randn(3)}
    buf = io.BytesIO()
    torch.save(sd, buf)
    manifest = {"createdOn": "12/11/2026 01:00:00", "runtime": "python", "model": {"modelName": "tiny", "serializedFile": "tiny.pt", "handler": "handler.py", "modelVersion": "1.0"}, "archiverVersion": "0.12.0"}
    with zipfile.ZipFile(p("serve_tiny.mar"), "w", zipfile.ZIP_STORED) as z:
        z.writestr("MAR-INF/MANIFEST.json", json.dumps(manifest))
        z.writestr("tiny.pt", buf.getvalue())
        z.writestr("handler.py", "# not executed by ModelDive\n")
    save("serve_tiny.mar", {"library": "torch %s, TorchServe .mar layout (zip + MAR-INF/MANIFEST.json)" % torch.__version__, "tensors": {k: v.ravel().tolist() for k, v in sd.items()}})
    a = rng.standard_normal((3, 4)).astype(np.float32)
    c = rng.integers(-5, 5, (7,)).astype(np.int16)
    np.savez(p("npz_stored.npz"), a=a, c=c)
    np.savez_compressed(p("npz_deflated.npz"), a=a, c=c)
    for n in ["npz_stored.npz", "npz_deflated.npz"]:
        save(n, {"library": "numpy %s" % np.__version__, "tensors": {"a": a.ravel().tolist(), "c": c.astype(float).tolist()}})


def ggml_tensor(name, dims, ttype, data, align):
    """One legacy tensor record (dims in ggml order: ne0 first) + its data."""
    rec = struct.pack("<iii", len(dims), len(name), ttype) + struct.pack("<%di" % len(dims), *dims) + name.encode()
    return rec, data, align


def ggml_write(path, header, tensors):
    out = bytearray(header)
    for rec, data, align in tensors:
        out += rec
        if align:
            out += b"\0" * (-len(out) % 32)
        out += data
    open(path, "wb").write(out)


def q4_blocks(n, scale_f32, interleaved, rng):
    """Random Q4_0 blocks (32 weights) and their decoded values."""
    raw, vals = bytearray(), []
    for _ in range(n // 32):
        d = np.float32(rng.uniform(0.01, 0.1)) if scale_f32 else np.float16(rng.uniform(0.01, 0.1))
        q = rng.integers(0, 16, 32)
        if interleaved:
            qs = bytes(int(q[2 * j]) | int(q[2 * j + 1]) << 4 for j in range(16))
        else:
            qs = bytes(int(q[j]) | int(q[j + 16]) << 4 for j in range(16))
        raw += (struct.pack("<f", d) if scale_f32 else np.float16(d).tobytes()) + qs
        vals += [float((int(x) - 8) * np.float32(d)) for x in q]
    return bytes(raw), vals


def q8_blocks(n, scale_f32, rng):
    raw, vals = bytearray(), []
    for _ in range(n // 32):
        d = np.float32(rng.uniform(0.01, 0.1)) if scale_f32 else np.float16(rng.uniform(0.01, 0.1))
        q = rng.integers(-128, 128, 32)
        raw += (struct.pack("<f", d) if scale_f32 else np.float16(d).tobytes()) + q.astype(np.int8).tobytes()
        vals += [float(int(x) * np.float32(d)) for x in q]
    return bytes(raw), vals


def q4_2_blocks(n, rng):
    raw, vals = bytearray(), []
    for _ in range(n // 16):
        d = np.float16(rng.uniform(0.01, 0.1))
        q = rng.integers(0, 16, 16)
        raw += d.tobytes() + bytes(int(q[2 * j]) | int(q[2 * j + 1]) << 4 for j in range(8))
        vals += [float((int(x) - 8) * np.float32(d)) for x in q]
    return bytes(raw), vals


def ggml():
    """Hand-built legacy GGML files from the old llama.cpp (ggjt v1/v3) and whisper.cpp layouts."""
    r = np.random.default_rng(66)
    vocab = [b"<unk>", b"<s>", b"</s>", b"hello", b"world", b"\xe2\x96\x81the"]
    def llama_header(magic, version, scores):
        h = struct.pack("<I", magic) + (struct.pack("<I", version) if version is not None else b"")
        h += struct.pack("<7i", len(vocab), 64, 256, 4, 1, 16, 2)
        for w in vocab:
            h += struct.pack("<I", len(w)) + w + (struct.pack("<f", -1.0) if scores else b"")
        return h
    note = "fixture only (hand-built from the llama.cpp May-2023 file layouts)"
    # ggjt v3: f32, f16, Q4_0 (f16 scale, split nibbles), Q8_0 (f16)
    f32 = r.standard_normal((2, 64)).astype(np.float32)
    f16 = r.standard_normal((2, 64)).astype(np.float16)
    q4, q4v = q4_blocks(128, False, False, r)
    q8, q8v = q8_blocks(64, False, r)
    ts = [ggml_tensor("norm.weight", [64, 2], 0, f32.tobytes(), True), ggml_tensor("tok_embeddings.weight", [64, 2], 1, f16.tobytes(), True),
          ggml_tensor("layers.0.attention.wq.weight", [64, 2], 2, q4, True), ggml_tensor("output.weight", [64, 1], 8, q8, True)]
    ggml_write(os.path.join(OUT, "ggjt_v3.bin"), llama_header(0x67676A74, 3, True), ts)
    save("ggjt_v3.bin", {"library": note, "tensors": {"norm.weight": f32.ravel().tolist(), "tok_embeddings.weight": f16.astype(np.float32).ravel().tolist(), "layers.0.attention.wq.weight": q4v, "output.weight": q8v}})
    # ggjt v1: Q4_0 with f32 scales and interleaved nibbles, Q4_2, Q8_0 f32
    q4, q4v = q4_blocks(64, True, True, r)
    q42, q42v = q4_2_blocks(64, r)
    q8, q8v = q8_blocks(64, True, r)
    ts = [ggml_tensor("a.weight", [64, 1], 2, q4, True), ggml_tensor("b.weight", [32, 2], 4, q42, True), ggml_tensor("c.weight", [64], 8, q8, True)]
    ggml_write(os.path.join(OUT, "ggjt_v1.bin"), llama_header(0x67676A74, 1, True), ts)
    save("ggjt_v1.bin", {"library": note, "tensors": {"a.weight": q4v, "b.weight": q42v, "c.weight": q8v}})
    # ggmf v1 and unversioned ggml (no scores, no alignment): f32 only
    for magic, ver, scores, n in [(0x67676D66, 1, True, "ggmf_v1.bin"), (0x67676D6C, None, False, "ggml_llama.bin")]:
        w = r.standard_normal((3, 32)).astype(np.float32)
        ggml_write(os.path.join(OUT, n), llama_header(magic, ver, scores), [ggml_tensor("w", [32, 3], 0, w.tobytes(), False)])
        save(n, {"library": note, "tensors": {"w": w.ravel().tolist()}})
    # whisper.cpp ggml: 11 hparams, mel filters, vocab without scores, f16 tensor
    h = struct.pack("<I", 0x67676D6C) + struct.pack("<11i", 4, 1500, 8, 2, 1, 448, 8, 2, 1, 4, 1)
    h += struct.pack("<ii", 4, 3) + np.zeros(12, np.float32).tobytes() + struct.pack("<i", 4)
    for w in [b"!", b"a", b"b", b"<|endoftext|>"]:
        h += struct.pack("<i", len(w)) + w
    e = r.standard_normal((4, 8)).astype(np.float16)
    ggml_write(os.path.join(OUT, "whisper_tiny.ggml"), h, [ggml_tensor("decoder.token_embedding.weight", [8, 4], 1, e.tobytes(), False)])
    save("whisper_tiny.ggml", {"library": "fixture only (whisper.cpp ggml layout)", "tensors": {"decoder.token_embedding.weight": e.astype(np.float32).ravel().tolist()}})
    # ggla LoRA adapter
    a = r.standard_normal((4, 64)).astype(np.float32)
    ggml_write(os.path.join(OUT, "lora.ggla"), struct.pack("<IIii", 0x67676C61, 1, 4, 8), [ggml_tensor("layers.0.attention.wq.weight.loraA", [64, 4], 0, a.tobytes(), True)])
    save("lora.ggla", {"library": "fixture only (llama.cpp ggla v1 layout)", "tensors": {"layers.0.attention.wq.weight.loraA": a.ravel().tolist()}})


def llama2c():
    """A tiny llama2.c legacy checkpoint (the run.c layout), hand-built: fixture only."""
    r = np.random.default_rng(12)
    d, f, l, h, kv, v, sq = 8, 16, 1, 2, 2, 10, 4
    hs = d // h
    shapes = [("tok_embeddings.weight", (v, d)), ("rms_att_weight", (l, d)), ("wq", (l, d, d)), ("wk", (l, d, d)), ("wv", (l, d, d)), ("wo", (l, d, d)), ("rms_ffn_weight", (l, d)), ("w1", (l, f, d)), ("w2", (l, d, f)), ("w3", (l, f, d)), ("rms_final_weight", (d,)), ("freq_cis_real", (sq, hs // 2)), ("freq_cis_imag", (sq, hs // 2))]
    arrs = {n: r.standard_normal(s).astype(np.float32) for n, s in shapes}
    with open(os.path.join(OUT, "stories_tiny.bin"), "wb") as fo:
        fo.write(struct.pack("<7i", d, f, l, h, kv, v, sq))
        for n, _ in shapes:
            fo.write(arrs[n].tobytes())
    save("stories_tiny.bin", {"library": "fixture only (llama2.c run.c checkpoint layout)", "tensors": {n: arrs[n].ravel().tolist() for n in ["tok_embeddings.weight", "wq", "w2", "rms_final_weight"]}})


if __name__ == "__main__":
    jobs = {"archives": archives, "mar": mar_npz, "npz": lambda: None, "ggml": ggml, "llama2c": llama2c}
    for a in sys.argv[1:]:
        jobs[a]()
        print("wrote", a)
