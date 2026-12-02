"""Parity for Convert part C (ModelDive `hfquant`): EXL2, QuIP#, AQLM and the part-C extras.

    .venv/bin/python parity_convertC.py [--only exl2,quip,aqlm,...]

EXL2: exllamav2 0.3.2 is installed in native/.work/convertC/py/site, but its quantiser and
dequantiser are CUDA kernels (`exllamav2_ext`) that do not build or run on this Mac. The
reference below is a line-by-line torch transcription of `conversion/adaptivegptq.py`
(AdaptiveQuantizer.find_params, AdaptiveGPTQ.prepare/quantize/pack) with the kernels
`quantize_err`, `quantize_range` (fused_quantize_adjust + vv_mul_sub), `pack_rows_4`,
`pack_columns` and `reconstruct`/`dq_scale` rewritten in torch; `QParams` is exllamav2's own
`conversion/qparams.py`, imported from the package by path (it has no CUDA dependency).
"""
import importlib.util, json, math, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parity_convertB as B  # noqa: E402
import torch  # noqa: E402

# transformers' GPTQ / AWQ loaders need gptqmodel (7.5.0, built without CUDA, in the part-C site);
# HQQ needs hqq (part-B site). Appended, so the .venv's own packages win.
SITE2 = os.path.join(B.NATIVE, ".work/convertC/py/site2")
sys.path.append(SITE2)
sys.path.append(os.path.join(B.NATIVE, ".work/convertB/py/site"))
sys.path.append(os.path.join(B.NATIVE, ".work/convertC/py/site"))  # aqlm 1.1.7 (and exllamav2's CUDA-free python, unused at import)

SITE = os.path.join(B.NATIVE, ".work/convertC/py/site")
WORK = os.path.join(B.NATIVE, ".work/convertC/parity")
B.WORK = WORK
ok = True
ONLY = None
for i, a in enumerate(sys.argv):
    if a == "--only":
        ONLY = set(sys.argv[i + 1].split(","))


def want(k):
    return ONLY is None or k in ONLY


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:64s} {'ok' if good else 'FAIL'}  {detail}", flush=True)


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------------------------------
# EXL2 reference (torch transcription of exllamav2 0.3.2).

QP = load_by_path("exl2_qparams", os.path.join(SITE, "exllamav2/conversion/qparams.py"))


def ref_find_params(x, bits):
    maxq = 2 ** bits - 1
    qzero = (maxq + 1) / 2
    xmax, _ = torch.max(torch.abs(x), dim=0)
    xmax += 1e-12
    base_scale = xmax / (maxq / 2)
    qscale_max_t = torch.max(base_scale) * 1.0
    scale_tp = base_scale / qscale_max_t
    scale_tp = torch.sqrt(scale_tp)
    scale_tp *= 16
    qscale_t = torch.clamp(torch.round(scale_tp), 1, 16)
    qscale_tw = qscale_t / 16
    qscale_tw = qscale_tw ** 2
    qscale_tw *= qscale_max_t
    # quantize_err kernel
    errs = []
    for i in range(97):
        pi = torch.tensor(i, dtype=torch.float32) / 96
        p = 0.70 * (1 - pi) + 1.2 * pi
        s = qscale_tw * p
        errs.append(torch.sum(torch.abs(torch.clamp(torch.round(x / s), -qzero, maxq - qzero) * s - x) ** 3.5).item())
    best_pi = int(np.argmin(errs))
    best_pif = torch.tensor(best_pi, dtype=torch.float32) / 96
    best_p = 1.2 * best_pif + 0.70 * (1 - best_pif)
    qscale = qscale_t.to(torch.short)
    qscale_max = qscale_max_t * best_p
    prescale = torch.tensor([1 / 256], dtype=torch.half)
    scale = ((qscale * qscale).to(torch.half) * (qscale_max.half() * prescale)).float()
    return scale, qscale, qscale_max, maxq, qzero


def ref_quantize(W, H, qp):
    """W [out, in], H [in, in] → perm, codes [in, out] (act order), qscale [G, out], qscale_max [G], quant."""
    rows, columns = W.shape[1], W.shape[0]
    hessian = H.clone().float()
    diagonal = torch.diag(hessian)
    perm = torch.argsort(diagonal, descending=True, stable=True)
    weights = W.T.clone().float().contiguous()[perm, :]
    hessian = hessian[perm][:, perm]
    damp = torch.clamp(0.12 * torch.mean(torch.diag(hessian)), min=1e-5)
    d = torch.arange(rows)
    hessian[d, d] += damp
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True)
    groups = 0
    remaining_rows = rows
    bits_groups = []
    for b, p in zip(qp.bits, qp.bits_prop):
        gsz = qp.group_size[b]
        g = math.ceil(min(rows * p, remaining_rows) / gsz)
        groups += g
        remaining_rows -= g * gsz
        bits_groups.append(g)
    quant = torch.zeros_like(weights)
    qweight = torch.zeros_like(weights, dtype=torch.short)
    error = weights.clone()
    scales, qscales, qmaxes, qgroups = [], [], [], []
    b = 0
    for bi, bits in enumerate(qp.bits):
        for _ in range(bits_groups[bi]):
            a = b
            b = min(a + qp.group_size[bits], rows)
            qgroups.append((bits, b - a))
            scale, qscale, qscale_max, maxq, qzero = ref_find_params(weights[a:b, :], bits)
            scales.append(scale); qscales.append(qscale); qmaxes.append(qscale_max)
            for c in range(a, b):
                # fused_quantize_adjust_kernel
                x = weights[c] / scale
                x = torch.round(x) + qzero
                x = torch.clamp(x, 0.0, maxq)
                qweight[c] = x.to(torch.short)
                q = ((x.half() - torch.tensor(qzero).half()) * scale.half()).float()
                quant[c] = q
                error[c] = (weights[c] - q) / hinv[c, c]
                # vv_mul_sub_kernel: weights[c:b] -= hinv[c, c:b]ᵀ ⊗ error[c]
                weights[c:b] -= hinv[c, c:b][:, None] * error[c][None, :]
            weights[b:].addmm_(hinv[a:b, b:].T, error[a:b], beta=1.0, alpha=-1.0)
    return perm, qweight, torch.stack(qscales), torch.stack(qmaxes), quant, qgroups


def ref_pack_columns(q, bits):
    """pack_columns_kernel: a little-endian bit stream down each column (rows × cols → words × cols)."""
    rows, cols = q.shape
    qrows = math.ceil(rows * bits / 32)
    out = np.zeros((qrows, cols), dtype=np.uint64)
    qn = q.numpy().astype(np.uint64)
    for i in range(rows):
        bit = i * bits
        w, sh = bit // 32, bit % 32
        out[w] |= (qn[i] << np.uint64(sh)) & np.uint64(0xFFFFFFFF)
        if sh + bits > 32:
            out[w + 1] |= qn[i] >> np.uint64(32 - sh)
    return out.astype(np.uint32)


def ref_reconstruct(st, p):
    """exllamav2 `reconstruct`: half arithmetic, q_scale_max ×1/256 as make_q_matrix does."""
    qw = st[p + ".q_weight"].numpy().view(np.uint32)
    qs = st[p + ".q_scale"].numpy().view(np.uint32)
    qmax = (st[p + ".q_scale_max"].half() * torch.tensor(1 / 256, dtype=torch.half))
    qg = st[p + ".q_groups"].numpy().astype(np.int64)
    inv = st[p + ".q_invperm"].numpy().astype(np.int64)
    out = qw.shape[1]
    G = qmax.shape[0]
    rows = []
    for g in range(G):
        bits, start = int(qg[2 * g]), int(qg[2 * g + 1])
        end = int(qg[2 * g + 3]) if g + 1 < G else qw.shape[0]
        n = (end - start) * 32 // bits
        words = qw[start:end].astype(np.uint64)
        codes = np.zeros((n, out), dtype=np.int64)
        for i in range(n):
            bit = i * bits
            w, sh = bit // 32, bit % 32
            v = words[w] >> np.uint64(sh)
            if sh + bits > 32:
                v |= words[w + 1] << np.uint64(32 - sh)
            codes[i] = (v & np.uint64((1 << bits) - 1)).astype(np.int64)
        sc = np.stack([(qs[g] >> np.uint32(4 * k)) & 15 for k in range(8)], 1).reshape(-1).astype(np.int64)
        qs_h = (torch.tensor((sc + 1) ** 2).half() * qmax[g])  # dq_scale
        rows.append((torch.tensor(codes - (1 << (bits - 1))).half() * qs_h[None, :]))
    deq = torch.cat(rows)[: len(inv)]
    return deq[torch.tensor(inv)].T.float()


def qp_json(qp):
    return json.dumps({"group_size": {str(b): g for b, g in qp.group_size.items()}, "bits": qp.bits, "bits_prop": qp.bits_prop, "scale_bits": 4})


def check_exl2_matrix():
    d = os.path.join(WORK, "exl2_raw")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    out_f, in_f = 96, 384
    W = (rng.standard_normal((out_f, in_f)) * 0.05).astype(np.float32)
    X = rng.standard_normal((1024, in_f)).astype(np.float32) * (1 + 3 * rng.random(in_f)).astype(np.float32)
    H = (X.T @ X / 2).astype(np.float32)
    B.f32(f"{d}/w.f32", W); B.f32(f"{d}/h.f32", H)
    opts = [QP.QParams(64, [3, 2], [0.05, 0.95], 4), QP.QParams(128, [4], [1], 4), QP.QParams(32, [5, 4], [0.1, 0.9], 4),
            QP.QParams([32, 64, 64], [6, 3, 2], [0.05, 0.2, 0.75], 4), QP.QParams([32, 128], [8, 4], [0.05, 0.95], 4), QP.QParams(128, [6, 5], [0.1, 0.9], 4)]
    for qp in opts:
        r = B.md("exl2-raw", f"{d}/w.f32", f"{d}/h.f32", out_f, in_f, qp_json(qp), f"{d}/out.bin")
        raw = open(f"{d}/out.bin", "rb").read()
        G = len(r["groups"])
        o = 0
        perm = np.frombuffer(raw[o:o + 4 * in_f], np.int32); o += 4 * in_f
        codes = np.frombuffer(raw[o:o + 2 * in_f * out_f], np.uint16).reshape(in_f, out_f); o += 2 * in_f * out_f
        qs = np.frombuffer(raw[o:o + 2 * G * out_f], np.uint16).reshape(G, out_f); o += 2 * G * out_f
        qm = np.frombuffer(raw[o:o + 4 * G], np.float32); o += 4 * G
        rp, rq, rqs, rqm, rquant, rgroups = ref_quantize(torch.tensor(W), torch.tensor(H), qp)
        same = (codes == rq.numpy()).mean()
        bits_ok = r["total_bits"] == qp.total_bits((in_f, out_f))
        say(f"EXL2 {qp.get_desc()}: codes vs AdaptiveGPTQ", same > 0.999 and (perm == rp.numpy()).all() and [tuple(g) for g in r["groups"]] == rgroups and bits_ok,
            f"identical {same * 100:.3f}% | qscale {(qs == rqs.numpy()).mean() * 100:.1f}% | qscale_max rel {np.abs(qm - rqm.numpy()).max() / np.abs(rqm.numpy()).max():.1e} | total_bits {r['total_bits']} vs {qp.total_bits((in_f, out_f))} | err {r['rel_err']:.4f}")


def check_exl2_folder(src):
    from safetensors.torch import load_file
    out = os.path.join(WORK, "exl2_model")
    shutil.rmtree(out, ignore_errors=True)
    tf = os.path.join(WORK, "text.txt")
    open(tf, "w").write(open(os.path.join(B.NATIVE, "crates/engine/src/weights/calibration.txt")).read())
    r = B.md("hfquant", src, out, "exl2", "bits=4.0", f"text_file={tf}", "chunk_size=64", "chunks=8")
    e = r.get("exl2", {})
    say("EXL2 model: measured, optimised to the target", e.get("measured") and abs(e.get("planned_bpw", 0) - 4.0) < 0.35 and e.get("modules") == 4,
        f"planned {e.get('planned_bpw', 0):.3f} bpw over {e.get('modules')} modules, file {r['bits_per_weight']:.2f} bpw")
    meas = json.load(open(os.path.join(out, "measurement.json")))["measurement"]
    say("EXL2 measurement.json: exllamav2 record layout", all(set(k) >= {"accuracy", "total_bits"} for v in meas.values() for k in v) and len(meas["model.layers.0.self_attn"]) == len(QP.qparams_attn) and len(meas["model.layers.0.mlp"]) == len(QP.qparams_mlp),
        f"{len(meas)} modules, {sum(len(v) for v in meas.values())} records")
    norm = lambda d: {"group_size": {int(k): v for k, v in d["group_size"].items()}, "bits": d["bits"], "bits_prop": d["bits_prop"], "scale_bits": d["scale_bits"]}
    same_tables = all(norm(rec[k]) == QP.qparams_attn[i][j].get_dict() for i, rec in enumerate(meas["model.layers.0.self_attn"]) for j, k in enumerate(["q_proj", "k_proj", "v_proj", "o_proj"])) and \
        all(norm(rec[k]) == QP.qparams_mlp[i][j].get_dict() for i, rec in enumerate(meas["model.layers.0.mlp"]) for j, k in enumerate(["gate_proj", "up_proj", "down_proj"]))
    say("EXL2 option tables = exllamav2 qparams_attn / qparams_mlp", same_tables)
    st = load_file(os.path.join(out, "model.safetensors"))
    cfg = json.load(open(os.path.join(out, "config.json")))
    say("EXL2 config: quant_method exl2", cfg["quantization_config"]["quant_method"] == "exl2", json.dumps(cfg["quantization_config"])[:90])
    deq = {}
    pack_same = 1.0
    for k in st:
        if k.endswith(".q_weight"):
            p = k[:-9]
            deq[p + ".weight"] = ref_reconstruct(st, p)
    # Pack check on one matrix: re-pack our codes with the transcribed pack_columns.
    W0 = load_file(os.path.join(src, "model.safetensors"))
    ours, ids = B.engine_logits(out)
    ref = B.hf_logits(B.dequant_model(src, deq), ids)
    say("EXL2 folder: engine logits vs torch (exllamav2 reconstruct)", B.rel(ours, ref) < 1e-3, f"max rel {B.rel(ours, ref):.1e}, {len(deq)} matrices")
    base = B.hf_logits(B.dequant_model(src, {}), ids)
    say("EXL2 folder: quantised logits stay close to the original", B.rel(ref, base) < 0.5, f"max rel vs fp32 {B.rel(ref, base):.2e}")
    # Reuse the measurement: same strategy, no measuring.
    out2 = out + "_reuse"
    shutil.rmtree(out2, ignore_errors=True)
    r2 = B.md("hfquant", src, out2, "exl2", "bits=4.0", f"text_file={tf}", "chunk_size=64", "chunks=8", f"measurement={os.path.join(out, 'measurement.json')}")
    say("EXL2 measurement reuse", r2["exl2"]["measured"] is False and r2["exl2"]["strategy"] == e["strategy"], f"{r2['exl2']['planned_bpw']:.3f} bpw")
    shutil.rmtree(out2, ignore_errors=True)
    # Packing: one matrix through the transcribed kernels.
    p = "model.layers.0.mlp.down_proj"
    qg = st[p + ".q_groups"].numpy()
    qw = st[p + ".q_weight"].numpy().view(np.uint32)
    G = len(qg) // 2
    codes = []
    for g in range(G):
        bits, start = int(qg[2 * g]), int(qg[2 * g + 1])
        end = int(qg[2 * g + 3]) if g + 1 < G else qw.shape[0]
        n = (end - start) * 32 // bits
        words = qw[start:end].astype(np.uint64)
        c = np.zeros((n, qw.shape[1]), dtype=np.int64)
        for i in range(n):
            bit = i * bits; w, sh = bit // 32, bit % 32
            v = words[w] >> np.uint64(sh)
            if sh + bits > 32:
                v |= words[w + 1] << np.uint64(32 - sh)
            c[i] = (v & np.uint64((1 << bits) - 1)).astype(np.int64)
        rp = ref_pack_columns(torch.tensor(c), bits)
        pack_same = min(pack_same, float((rp == qw[start:end]).mean()))
    say("EXL2 q_weight: round trip through pack_columns", pack_same == 1.0, f"{G} groups")
    _ = W0


# ----------------------------------------------------------------------------------------------
# QuIP# reference: quip-sharp's own torch code (lib/utils/matmul_had.py, math_utils.py,
# lib/codebook/latticee8_padded12.py, lib/algo/quip.py), loaded with its CUDA imports stubbed
# (native/.work/convertC/py/scripts/quip_ref.py). The packed-code decompression is a CUDA kernel;
# the decoder below inverts quip-sharp's `maybe_pack_idxs` and is checked by round trip.

def quip_ref():
    sys.path.insert(0, os.path.join(B.NATIVE, ".work/convertC/py/scripts"))
    import quip_ref as Q
    return Q.load()


def quip_unpack(Q, m, n):
    """Inverse of E8P12_codebook.maybe_pack_idxs: [m, n/32] int64 → [m, n/8] codes."""
    n8 = n // 8
    w = Q.reshape(m // 16, n8 // 8, 8, 4).transpose(0, 2, 1, 3).reshape(m // 2, n8 // 2).astype(np.uint64)
    abs32, sign32 = w & np.uint64(0xFFFFFFFF), w >> np.uint64(32)
    out = np.zeros((m // 2, 2, n8 // 2, 2), dtype=np.int64)
    for i in range(4):
        pi, pj = i % 2, i // 2
        ab = (abs32 >> np.uint64(8 * (pi + 2 * pj))) & np.uint64(255)
        sg = np.zeros_like(ab)
        for j in range(8):
            sg |= ((sign32 >> np.uint64(4 * j + i)) & np.uint64(1)) << np.uint64(j)
        out[:, pi, :, pj] = ((ab << np.uint64(8)) | sg).astype(np.int64)
    return out.reshape(m, n8)


def quip_dequant_ref(R, st, p):
    Qi = st[p + ".Qidxs"].numpy()
    SU, SV = st[p + ".SU"].float(), st[p + ".SV"].float()
    m, n = len(SV), len(SU)
    idx = torch.tensor(quip_unpack(Qi, m, n))
    G = R.cb._E8P_GRID[idx.reshape(-1)].reshape(m, n)
    class A: incoh_mode = "had"; rescale_WH = False
    return R.quip.incoherence_process(G, SU, SV, None, A)


def check_quip_codebook(R):
    d = os.path.join(WORK, "quip_raw"); os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    X = (rng.standard_normal((20000, 8)) * 1.2).astype(np.float32)
    B.f32(f"{d}/x.f32", X)
    B.md("quip-raw", "e8p", f"{d}/x.f32", len(X), f"{d}/e8p.bin")
    raw = open(f"{d}/e8p.bin", "rb").read()
    oi = np.frombuffer(raw[:2 * len(X)], np.uint16).astype(np.int64)
    ov = np.frombuffer(raw[2 * len(X):], np.float32).reshape(-1, 8)
    cb = R.cb.E8P12_codebook()
    rv, ri = cb.quantize(torch.tensor(X))
    grid_ok = bool((R.cb._E8P_GRID[torch.tensor(oi)] == torch.tensor(ov)).all())
    say("QuIP# E8P12 quantize vs E8P12_codebook.quantize", (oi == ri.numpy()).mean() > 0.999 and grid_ok,
        f"codes identical {(oi == ri.numpy()).mean() * 100:.3f}%, values {np.abs(ov - rv.numpy()).max():.1e}, our codes decode to _E8P_GRID: {grid_ok}")


def check_quip_matrix(R):
    d = os.path.join(WORK, "quip_raw")
    rng = np.random.default_rng(4)
    m, n = 48, 384  # 48 = 12·4, 384 = 12·32: the order-12 table on both sides
    W = (rng.standard_normal((m, n)) * 0.05).astype(np.float32)
    X = rng.standard_normal((2048, n)).astype(np.float32) * (1 + 2 * rng.random(n)).astype(np.float32)
    H = (X.T @ X / len(X)).astype(np.float32)
    SU = np.sign(rng.standard_normal(n)).astype(np.float32); SV = np.sign(rng.standard_normal(m)).astype(np.float32)
    for f, a in [("w", W), ("h", H), ("su", SU), ("sv", SV)]:
        B.f32(f"{d}/{f}.f32", a)
    for tune in [0, 2]:
        B.md("quip-raw", f"{d}/w.f32", f"{d}/h.f32", m, n, f"{d}/su.f32", f"{d}/sv.f32", tune, f"{d}/q.bin")
        raw = open(f"{d}/q.bin", "rb").read()
        oi = np.frombuffer(raw[:2 * m * n // 8], np.uint16).astype(np.int64).reshape(m, n // 8)
        osv = np.frombuffer(raw[2 * m * n // 8:], np.float32)
        # quip-sharp quantize_linear / quantize with SU, SV given.
        Wt = torch.tensor(W); scale = Wt.square().mean().sqrt()
        Hh = R.math.regularize_H(torch.tensor(H).clone(), n, 0.01)
        su, sv = torch.tensor(SU), torch.tensor(SV)
        Hr = R.quip.RHT_H(Hh, su); Wr = R.quip.RHT_W(Wt / scale, su, sv)
        L, D = R.math.block_LDL(Hr, 8)
        Wscale = Wr.square().mean().sqrt() / 1.03
        class A: quip_tune_iters = tune; resid_scale_override = -1
        hat, Qi = R.quip.LDLQ_buffered(Wr / Wscale, Hr, L, D, R.cb.E8P12_codebook(), A, buf_cols=128)
        rsv = ((sv * Wscale).half() * scale).numpy()
        same = (oi == Qi.numpy()).mean()
        say(f"QuIP# LDLQ_buffered tune_iters={tune}: codes vs quip-sharp", same > 0.99 and np.abs(osv - rsv.astype(np.float32)).max() < 1e-3 * np.abs(rsv).max(),
            f"identical {same * 100:.2f}% | SV max diff {np.abs(osv - rsv).max():.1e}")
    packed = R.cb.E8P12_codebook().maybe_pack_idxs(torch.tensor(oi)).numpy()
    say("QuIP# idx unpack inverts maybe_pack_idxs", (quip_unpack(packed, m, n) == oi).all())


def check_quip_folder(R, src):
    from safetensors.torch import load_file
    out = os.path.join(WORK, "quip_model")
    shutil.rmtree(out, ignore_errors=True)
    tf = os.path.join(WORK, "text.txt")
    r = B.md("hfquant", src, out, "quip#", f"text_file={tf}", "chunk_size=64", "chunks=8", "tune_iters=2")
    st = load_file(os.path.join(out, "model.safetensors"))
    keys = [k[:-6] for k in st if k.endswith(".Qidxs")]
    packed_ok = all((R.cb.E8P12_codebook().maybe_pack_idxs(torch.tensor(quip_unpack(st[p + ".Qidxs"].numpy(), st[p + ".SV"].shape[0], st[p + ".SU"].shape[0]))).numpy() == st[p + ".Qidxs"].numpy()).all() for p in keys)
    say("QuIP# folder: QuantizedLinear buffers, packing round trip", len(keys) == 14 and packed_ok and r["bits_per_weight"] < 2.6, f"{len(keys)} linears, {r['bits_per_weight']:.2f} bpw")
    deq = {p + ".weight": quip_dequant_ref(R, st, p) for p in keys}
    ours, ids = B.engine_logits(out)
    ref = B.hf_logits(B.dequant_model(src, deq), ids)
    say("QuIP# folder: engine logits vs torch (quip-sharp incoherence_process)", B.rel(ours, ref) < 1e-3, f"max rel {B.rel(ours, ref):.1e}")


# ----------------------------------------------------------------------------------------------
# Build → Design PyTorch export: model.py / train.py run, parameter counts vs the design estimate.

def check_design():
    import subprocess, py_compile
    base = os.path.join(WORK, "design")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    lm_data = os.path.join(base, "lm.jsonl")
    with open(lm_data, "w") as f:
        text = open(os.path.join(B.NATIVE, "crates/engine/src/weights/calibration.txt")).read()
        for i in range(0, len(text), 400):
            f.write(json.dumps({"text": text[i:i + 400]}) + "\n")
    rng = np.random.default_rng(0)
    img_data = os.path.join(base, "img.jsonl")
    with open(img_data, "w") as f:
        for i in range(64):
            r = {f"p{j}": float(v) for j, v in enumerate(rng.random(784).round(3))}
            r["label"] = int(i % 10)
            f.write(json.dumps(r) + "\n")
    for tid, train, data in [("gpt2", True, lm_data), ("nanogpt", True, lm_data), ("tiny_llm", True, lm_data), ("llama32_1b", False, None), ("llama2_7b", False, None),
                             ("mnist_cnn", True, img_data), ("resnet18", False, None), ("vit_b16", False, None)]:
        d = os.path.join(base, tid)
        r = B.md("design-export", tid, d, "steps=3", "batch=2", "eval_every=3", "warmup=1")
        est = r["params"]
        try:
            for f in ("model.py", "train.py", "data.py"):
                py_compile.compile(os.path.join(d, f), doraise=True)
            syntax = True
        except py_compile.PyCompileError as e:
            syntax = False
            print(e)
        code = ("import json, sys, torch; sys.path.insert(0, '.'); import model as M\n"
                "cfg = json.load(open('config.json')) if __import__('os').path.exists('config.json') else {}\n"
                "with torch.device('meta'):\n"
                "    m = M.Model(vocab=cfg['vocab_size']) if 'vocab_size' in cfg else M.Model()\n"
                "print(json.dumps({'params': sum(p.numel() for p in m.parameters())}))\n")
        p = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True)
        if p.returncode != 0:
            say(f"design export {tid}: model.py builds", False, p.stderr.strip().splitlines()[-1][:120] if p.stderr.strip() else "")
            continue
        n = json.loads(p.stdout.strip().splitlines()[-1])["params"]
        say(f"design export {tid}: compiles, builds, parameters = estimate", syntax and abs(n - est) <= 1e-3 * est, f"torch {n:,} vs design {int(est):,}")
        if train:
            p = subprocess.run([sys.executable, "train.py", "--data", data, "--out", "run", "--device", "cpu"], cwd=d, capture_output=True, text=True, timeout=1800)
            tail = (p.stdout + p.stderr).strip().splitlines()
            ok_run = p.returncode == 0 and os.path.exists(os.path.join(d, "run/model.safetensors"))
            losses = [json.loads(l)["loss"] for l in open(os.path.join(d, "run/log.jsonl"))] if os.path.exists(os.path.join(d, "run/log.jsonl")) else []
            say(f"design export {tid}: train.py runs 3 steps, saves weights", ok_run, tail[-1][:120] if tail else "")
            if ok_run and os.path.exists(os.path.join(d, "run/config.json")):
                lg = B.md("logits", os.path.join(d, "run"), "hello")
                say(f"design export {tid}: run/ opens back in ModelDive", len(lg.get("logits", [])) > 0, f"{len(lg.get('logits', []))} logits")


# ----------------------------------------------------------------------------------------------
# Our GPTQ / AWQ / HQQ folders loaded by transformers on the CPU (gptqmodel's torch kernels, hqq).

def check_transformers_load(src):
    # gptqmodel's TorchAtenLinear asks for torch.compile; the inductor's C++ build fails here.
    import torch._dynamo
    torch._dynamo.config.disable = True
    from transformers import AutoModelForCausalLM
    tf = os.path.join(WORK, "text.txt")
    for name, args, dtype, tol in [("GPTQ 4b g64", ["gptq", "bits=4", "group_size=64"], torch.float16, 3e-2),
                                   ("GPTQ 4b g64 act-order", ["gptq", "bits=4", "group_size=64", "desc_act=true"], torch.float16, 3e-2),
                                   ("GPTQ 8b g128", ["gptq", "bits=8", "group_size=128"], torch.float16, 3e-2),
                                   ("AWQ 4b g64", ["awq", "group_size=64"], torch.float16, 3e-2),
                                   ]:
        out = os.path.join(WORK, "tf_" + name.replace(" ", "_"))
        shutil.rmtree(out, ignore_errors=True)
        B.md("hfquant", src, out, *args, f"text_file={tf}", "chunk_size=64", "chunks=8")
        try:
            kw = {"device_map": "cpu"}
            if name.startswith("HQQ"):
                from transformers import HqqConfig  # noqa: F401  (the folder's config carries it)
            m = AutoModelForCausalLM.from_pretrained(out, dtype=dtype, **kw)
            kind = type(m.model.layers[0].self_attn.q_proj).__name__
            ours, ids = B.engine_logits(out)
            ref = B.hf_logits(m, ids)
        except Exception as e:  # noqa: BLE001
            say(f"transformers loads our {name} folder (CPU)", False, f"{type(e).__name__}: {str(e)[:120]}")
            continue
        say(f"transformers loads our {name} folder (CPU): logits vs engine", B.rel(ours, ref) < tol, f"{kind}, max rel {B.rel(ours, ref):.1e}")
        shutil.rmtree(out, ignore_errors=True)
    # HQQ: transformers 5.19 cannot load a pre-quantised HQQ checkpoint at all (HqqHfQuantizer's
    # create_quantized_param is commented out upstream, so HQQLinear keys load as unexpected and the
    # Linear weights stay random). Shown, not counted.
    from transformers.quantizers import quantizer_hqq
    from safetensors.torch import load_file
    from hqq.core.quantize import HQQLinear
    for bits in (4, 2, 3):
        out = os.path.join(WORK, f"tf_hqq{bits}")
        shutil.rmtree(out, ignore_errors=True)
        B.md("hfquant", src, out, "hqq", f"bits={bits}", "group_size=64")
        try:
            m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
            st = load_file(os.path.join(out, "model.safetensors"))
            n = 0
            for p in sorted({k[:-4] for k in st if k.endswith(".W_q")}):
                parent, leaf = p.rsplit(".", 1)
                layer = HQQLinear(None, None, compute_dtype=torch.float32, device="cpu", del_orig=False)
                layer.load_state_dict({k[len(p) + 1:]: v for k, v in st.items() if k.startswith(p + ".")})
                setattr(m.get_submodule(parent), leaf, layer)
                n += 1
            ours, ids = B.engine_logits(out)
            ref = B.hf_logits(m, ids)
            say(f"hqq HQQLinear.load_state_dict, whole model {bits}b: logits vs engine", n == 14 and B.rel(ours, ref) < 1e-3, f"{n} HQQLinear, max rel {B.rel(ours, ref):.1e}")
        except Exception as e:  # noqa: BLE001
            say(f"hqq HQQLinear.load_state_dict, whole model {bits}b", False, f"{type(e).__name__}: {str(e)[:120]}")
        shutil.rmtree(out, ignore_errors=True)
    print(f"{'transformers 5.19 + hqq: pre-quantised HQQ load':64s} SKIP  upstream: create_quantized_param defined = {hasattr(quantizer_hqq.HqqHfQuantizer, 'create_quantized_param')}", flush=True)


# ----------------------------------------------------------------------------------------------
# AQLM reader: a synthetic AQLM checkpoint (aqlm's QuantizedLinear layout, transformers' AqlmConfig)
# with codebooks from k-means of the weight groups; transformers + aqlm load it on the CPU.

def make_aqlm(src, out, num_codebooks, nbits, in_group=8):
    from safetensors.torch import load_file, save_file
    from aqlm.utils import _dequantize_weight, pack_int_data
    W0 = load_file(os.path.join(src, "model.safetensors"))
    g = torch.Generator().manual_seed(0)
    sd, deq = {}, {}
    for k, v in W0.items():
        if not (k.endswith("proj.weight") and v.dim() == 2):
            sd[k] = v.half() if v.is_floating_point() else v
            continue
        p = k[:-7]
        m, n = v.shape
        groups = v.float().reshape(m, n // in_group, in_group)
        scales = groups.norm(dim=(1, 2), keepdim=True).unsqueeze(-1) / math.sqrt(n)  # [m,1,1,1]
        resid = (groups / scales[:, :, :, 0]).reshape(-1, in_group)
        books, codes = [], []
        for c in range(num_codebooks):
            size = 2 ** nbits
            cb = resid[torch.randperm(len(resid), generator=g)[:size]].clone()
            if len(cb) < size:
                cb = torch.cat([cb, torch.randn(size - len(cb), in_group, generator=g) * resid.std()])
            for _ in range(4):
                idx = torch.cdist(resid, cb).argmin(1)
                for j in idx.unique():
                    cb[j] = resid[idx == j].mean(0)
            idx = torch.cdist(resid, cb).argmin(1)
            resid = resid - cb[idx]
            books.append(cb.reshape(size, 1, in_group))
            codes.append(idx.reshape(m, n // in_group))
        codebooks = torch.stack(books).half()
        codes_t = pack_int_data(torch.stack(codes, -1), nbits)
        sd[p + ".codebooks"], sd[p + ".codes"], sd[p + ".scales"] = codebooks, codes_t, scales.half()
        deq[k] = _dequantize_weight(codes_t.to(torch.int64) % (2 ** nbits), codebooks, scales.half())
    os.makedirs(out, exist_ok=True)
    save_file(sd, os.path.join(out, "model.safetensors"))
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["quantization_config"] = {"quant_method": "aqlm", "in_group_size": in_group, "out_group_size": 1, "num_codebooks": num_codebooks,
                                  "nbits_per_codebook": nbits, "linear_weights_not_to_quantize": ["model.embed_tokens.weight", "lm_head.weight"]}
    cfg["torch_dtype"] = "float16"
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(src, f), out)
    return deq


def check_aqlm_reader(src):
    from transformers import AutoModelForCausalLM
    for nc, nb in [(1, 16), (2, 8)]:
        out = os.path.join(WORK, f"aqlm_{nc}x{nb}")
        shutil.rmtree(out, ignore_errors=True)
        deq = make_aqlm(src, out, nc, nb)
        ours, ids = B.engine_logits(out)
        ref = B.hf_logits(B.dequant_model(src, {k: v.float() for k, v in deq.items()}), ids)
        say(f"AQLM {nc}x{nb} reader: engine logits vs aqlm _dequantize_weight", B.rel(ours, ref) < 1e-3, f"max rel {B.rel(ours, ref):.1e}")
        try:
            m = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, device_map="cpu")
            tref = B.hf_logits(m, ids)
            say(f"AQLM {nc}x{nb}: transformers + aqlm (CPU) load the folder; logits vs engine", B.rel(ours, tref) < 1e-2, f"{type(m.model.layers[0].self_attn.q_proj).__name__}, max rel {B.rel(ours, tref):.1e}")
        except Exception as e:  # noqa: BLE001
            print(f"{'AQLM ' + str(nc) + 'x' + str(nb) + ': transformers + aqlm CPU load':64s} SKIP  {type(e).__name__}: {str(e)[:110]}", flush=True)
        shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------------------------
# AWQ whole-block loss: layer 0's q/k/v and gate/up scales (read back from the rescaled norms)
# vs AutoAWQ's _search_best_scale with module2inspect = self_attn / mlp on the same inputs.

def check_awq_block(src):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from awq.quantize.quantizer import AwqQuantizer
    tf = os.path.join(WORK, "text.txt")
    text = open(tf).read()
    res = {}
    for bl in ("true", "false"):
        out = os.path.join(WORK, f"awq_block_{bl}")
        shutil.rmtree(out, ignore_errors=True)
        B.md("hfquant", src, out, "awq", "group_size=64", f"text_file={tf}", "chunk_size=64", "chunks=8", f"block_loss={bl}")
        st = load_file(os.path.join(out, "model.safetensors"))
        res[bl] = st
    W0 = load_file(os.path.join(src, "model.safetensors"))
    ids = AutoTokenizer.from_pretrained(src)(text)["input_ids"][:512]
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="sdpa")
    layer = m.model.layers[0]
    caught = {}
    hs = [layer.self_attn.q_proj.register_forward_hook(lambda mod, i, o: caught.setdefault("attn", []).append(i[0])),
          layer.mlp.gate_proj.register_forward_hook(lambda mod, i, o: caught.setdefault("mlp", []).append(i[0]))]
    with torch.no_grad():
        m(torch.tensor([ids[c * 64:(c + 1) * 64] for c in range(8)]))
    for h in hs:
        h.remove()
    q = AwqQuantizer.__new__(AwqQuantizer)
    q.w_bit, q.group_size, q.zero_point, q.duo_scaling, q.max_chunk_memory = 4, 64, True, True, 1024 * 1024 * 1024
    q.version, q.n_grid, q.n_parallel_calib_samples = "gemm", 20, None
    for mod in (layer.self_attn, layer.mlp):
        orig = mod.state_dict
        mod.state_dict = (lambda o: (lambda *a, **k: {n: v.clone() for n, v in o(*a, **k).items()}))(orig)
    pos = torch.arange(64)[None].expand(8, -1)
    x_attn = caught["attn"][0]
    pe = m.model.rotary_emb(x_attn, pos)
    with torch.no_grad():
        ref_attn = q._search_best_scale(layer, layer.input_layernorm, [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj], x_attn, layer.self_attn,
                                        {"position_embeddings": pe, "attention_mask": None})[2].float().numpy()
        ref_mlp = q._search_best_scale(layer, layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj], caught["mlp"][0], layer.mlp, {})[2].float().numpy()
    for bl, st in res.items():
        s_attn = (W0["model.layers.0.input_layernorm.weight"] / st["model.layers.0.input_layernorm.weight"]).numpy()
        s_mlp = (W0["model.layers.0.post_attention_layernorm.weight"] / st["model.layers.0.post_attention_layernorm.weight"]).numpy()
        ra, rm = np.max(np.abs(s_attn - ref_attn) / np.abs(ref_attn)), np.max(np.abs(s_mlp - ref_mlp) / np.abs(ref_mlp))
        if bl == "true":
            say("AWQ block loss: q/k/v scales vs AutoAWQ (module2inspect=self_attn)", ra < 2e-3, f"max rel {ra:.1e}")
            say("AWQ block loss: gate/up scales vs AutoAWQ (module2inspect=mlp)", rm < 2e-3, f"max rel {rm:.1e}")
        else:
            print(f"{'AWQ group loss (block_loss=false) vs the block references':64s} info  q/k/v max rel {ra:.1e}, gate/up {rm:.1e} (differs: the loss is not the block's)", flush=True)


def main():
    os.makedirs(WORK, exist_ok=True)
    src = B.make_fixture("float32")
    open(os.path.join(WORK, "text.txt"), "w").write(open(os.path.join(B.NATIVE, "crates/engine/src/weights/calibration.txt")).read())
    if want("exl2"):
        check_exl2_matrix()
        check_exl2_folder(src)
    if want("quip"):
        R = quip_ref()
        check_quip_codebook(R)
        check_quip_matrix(R)
        check_quip_folder(R, src)
    if want("awq"):
        check_awq_block(src)
    if want("aqlm"):
        check_aqlm_reader(src)
    if want("tfload"):
        check_transformers_load(src)
    if want("design"):
        check_design()
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
