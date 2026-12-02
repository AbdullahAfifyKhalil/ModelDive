"""Reference quantisation with llama.cpp's own libggml (LM Studio's build) through ctypes.

    python3 quant_ref.py compare BIN [N_ROWS] [COLS]   # ours (modeldive quantize-raw) vs ggml, every type
    python3 quant_ref.py fixtures OUT_DIR              # small reference fixtures for cargo tests

Rows mix gaussian, heavy-tailed, all-zero, constant and tiny-valued blocks; with and without an
importance matrix.
"""
import ctypes, glob, os, subprocess, sys, tempfile
import numpy as np

LIBS = sorted(glob.glob(os.path.expanduser("~/.cache/lm-studio/extensions/backends/llama.cpp-mac-arm64-*/libggml-base.dylib")))
NEED_IM = {16, 17, 19}  # ggml asserts an importance matrix for these
TYPES = {"Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "IQ4_XS": 23, "TQ1_0": 34, "TQ2_0": 35, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ2_S": 22, "IQ3_XXS": 18, "IQ3_S": 21, "IQ1_S": 19, "IQ1_M": 29}
BLOCK = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 23: (256, 136), 34: (256, 54), 35: (256, 66), 16: (256, 66), 17: (256, 74), 22: (256, 82), 18: (256, 98), 21: (256, 110), 19: (256, 50), 29: (256, 56)}


def lib():
    g = ctypes.CDLL(LIBS[-1])
    g.ggml_quantize_chunk.restype = ctypes.c_size_t
    g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    g.ggml_quantize_init.argtypes = [ctypes.c_int]
    return g


def ggml_quant(g, t, x, imatrix=None):
    rows, cols = x.shape
    n, b = BLOCK[t]
    out = np.zeros(rows * cols // n * b, dtype=np.uint8)
    x = np.ascontiguousarray(x, dtype=np.float32)
    g.ggml_quantize_init(t)
    im = None if imatrix is None else np.ascontiguousarray(imatrix, dtype=np.float32)
    g.ggml_quantize_chunk(t, x.ctypes.data, out.ctypes.data, 0, rows, cols, None if im is None else im.ctypes.data)
    return out.tobytes()


def sample(rows, cols, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal((rows, cols)).astype(np.float32) * 0.02
    x[1::4] = r.standard_t(3, (len(x[1::4]), cols)) * 0.05
    x[2, :64] = 0.0
    x[3, 32:96] = 0.37
    x[min(4, rows - 1), :] *= 1e-6
    x[min(5, rows - 1), ::7] += 0.3  # outliers
    imat = (r.random(cols).astype(np.float32) * 3 + 0.01) ** 2
    return x, imat


def main():
    cmd = sys.argv[1]
    g = lib()
    if cmd == "compare":
        binary = sys.argv[2]
        rows = int(sys.argv[3]) if len(sys.argv) > 3 else 64
        cols = int(sys.argv[4]) if len(sys.argv) > 4 else 512
        x, imat = sample(rows, cols)
        bad = 0
        with tempfile.TemporaryDirectory() as d:
            xf, imf = os.path.join(d, "x.f32"), os.path.join(d, "im.f32")
            x.tofile(xf); imat.tofile(imf)
            for name, t in TYPES.items():
                for use_im in ((True,) if t in NEED_IM else (False, True)):
                    ref = ggml_quant(g, t, x, imat if use_im else None)
                    out = os.path.join(d, "o.bin")
                    a = [binary, "quantize-raw", name, xf, str(cols), out] + ([imf] if use_im else [])
                    subprocess.run(a, check=True, capture_output=True)
                    ours = open(out, "rb").read()
                    n, b = BLOCK[t]
                    blocks = len(ref) // b
                    diff = sum(1 for i in range(blocks) if ref[i * b:(i + 1) * b] != ours[i * b:(i + 1) * b]) if len(ours) == len(ref) else -1
                    print(f"{name:7s} imatrix={'yes' if use_im else 'no ':3s} blocks={blocks:5d} differing={diff}")
                    bad += diff != 0
        print("libggml:", LIBS[-1])
        print("ALL BIT-EXACT" if bad == 0 else f"{bad} MISMATCHING CASES")
        sys.exit(1 if bad else 0)
    if cmd == "fixtures":
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        x, imat = sample(8, 512, seed=1)
        x.tofile(os.path.join(out, "x.f32"))
        imat.tofile(os.path.join(out, "imatrix.f32"))
        for name, t in TYPES.items():
            if t not in NEED_IM:
                open(os.path.join(out, f"{name}.bin"), "wb").write(ggml_quant(g, t, x))
            if t != 8:
                open(os.path.join(out, f"{name}.im.bin"), "wb").write(ggml_quant(g, t, x, imat))
        print("wrote", out)


if __name__ == "__main__":
    main()
