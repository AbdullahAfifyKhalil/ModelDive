import sys, gguf, numpy as np
def load(p):
    r = gguf.GGUFReader(p); kv = {}
    for k, f in r.fields.items():
        if k.startswith("GGUF."): continue
        try: kv[k] = f.contents()
        except Exception: kv[k] = None
    return kv, {t.name: (t.tensor_type.name, [int(x) for x in t.shape], np.asarray(t.data).tobytes()) for t in r.tensors}
a, ta = load(sys.argv[1]); b, tb = load(sys.argv[2])
skip = {"general.quantized_by", "general.name", "general.size_label", "general.file_type", "general.basename", "general.finetune"}
bad = []
for k in sorted(set(a) | set(b)):
    if k in skip: continue
    if k not in a: bad.append(f"missing key {k}"); continue
    if k not in b: bad.append(f"extra key {k}"); continue
    va, vb = a[k], b[k]
    if isinstance(va, float) or isinstance(vb, float):
        if not np.isclose(va, vb, rtol=1e-6): bad.append(f"{k}: {va} vs {vb}")
    elif isinstance(va, list) and va and isinstance(va[0], float):
        if not np.allclose(va, vb): bad.append(f"{k}: list differs")
    elif va != vb: bad.append(f"{k}: {str(va)[:60]} vs {str(vb)[:60]}")
for n in sorted(set(ta) | set(tb)):
    if n not in ta: bad.append(f"missing tensor {n}"); continue
    if n not in tb: bad.append(f"extra tensor {n}"); continue
    if ta[n][:2] != tb[n][:2]: bad.append(f"{n}: {ta[n][:2]} vs {tb[n][:2]}")
    elif ta[n][2] != tb[n][2]: bad.append(f"{n}: data differs")
print("SAME" if not bad else "DIFF", len(tb), "tensors", len(b), "keys"); [print("  ", x) for x in bad[:12]]
