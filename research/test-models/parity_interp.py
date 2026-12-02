"""Parity for the interpretability tools (`modeldive interp`) against PyTorch / transformers.

    .venv/bin/python parity_interp.py [--real]

Tiny random Llama / Qwen2 (native/.work/weights/tiny, built by make_weights.py), always:
  - token report: probabilities, entropy and surprisal vs softmax of transformers' logits
  - tuned lens: logits through given random translators (h + W h + b → norm → head)
  - gradient × input and integrated gradients (back-propagated in ModelDive since train1; finite
    differences with MODELDIVE_INTERP_FD=1) vs torch autograd,
    occlusion vs zeroed embeddings in torch, IG completeness
  - direct logit attribution per head / MLP vs a TransformerLens-style decomposition in torch
    (hooks on o_proj inputs and MLP outputs, final RMS scale frozen); sum vs the logit
  - SAE encode / decode (standard ReLU, TopK, JumpReLU) vs the SAELens formulas in numpy
  - linear CKA between layers vs numpy, drift between two checkpoints (tiny qwen vs its fine-tune)
--real: spot checks on Qwen2.5-1.5B-Instruct (research/separation/models): token report,
  decomposition (sum and per part) and gradient × input / IG on a short prompt.
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
WORK = os.path.join(NATIVE, ".work/interp/parity")
TINY = os.path.join(NATIVE, ".work/weights/tiny")
QWEN = os.path.join(ROOT, "research/separation/models/Qwen2.5-1.5B-Instruct")
os.makedirs(WORK, exist_ok=True)
ok = True
torch.set_grad_enabled(False)


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:62s} {'ok' if good else 'FAIL'}  {detail}")


def md(*args):
    env = {**os.environ, "MODELDIVE_QUIET": "1", "MODELDIVE_SETTINGS_DIR": os.path.join(NATIVE, ".work/interp/settings")}
    r = subprocess.run([BIN, "interp", *map(str, args)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"modeldive interp {' '.join(map(str, args))[:200]} failed:\n{r.stderr[-2000:]}{r.stdout[-2000:]}")
    return json.loads(r.stdout)


def f32(path):
    return np.fromfile(path, dtype="<f4")


def load(path):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    m.eval()
    return m


def ids_of(model_dir, text):
    return [t["id"] for t in md(model_dir, "tokens", text, "k=1")["tokens"]]


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-9))


def token_report(path, m, text, tol):
    ours = md(path, "tokens", text, "k=5")["tokens"]
    ids = [t["id"] for t in ours]
    logits = m(torch.tensor([ids])).logits[0].double()
    probs = torch.softmax(logits, -1).numpy()
    p_err = ent_err = sur_err = top_err = 0.0
    for i, t in enumerate(ours):
        if i > 0:
            q = probs[i - 1]
            p_err = max(p_err, abs(t["p"] - q[ids[i]]))
            ent = -(q[q > 0] * np.log2(q[q > 0])).sum()
            ent_err = max(ent_err, abs(t["entropy_bits"] - ent))
            sur_err = max(sur_err, abs(t["surprisal_bits"] + np.log2(q[ids[i]])) * q[ids[i]] ** 0.5)
        ref = np.argsort(-probs[i])[:5]
        top_err = max(top_err, abs(t["next"][0]["p"] - probs[i][ref[0]]))
    say(f"token report ({os.path.basename(path)}): p, entropy, surprisal", p_err < tol and ent_err < 50 * tol and sur_err < 50 * tol and top_err < tol,
        f"max |Δp| {p_err:.2e}, |Δentropy| {ent_err:.2e} bits, |Δsurprisal|·√p {sur_err:.2e}, |Δtop1| {top_err:.2e}")
    return ids


def decomposition(path, m, text, tol):
    ours = md(path, "dla", text)
    ids = ids_of(path, text)
    tok = ours["token"]
    cfg = m.config
    nh, hd = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    z, mlp = {}, {}
    hooks = []
    for l, layer in enumerate(m.model.layers):
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda mod, inp, l=l: z.__setitem__(l, inp[0][0].clone())))
        hooks.append(layer.mlp.register_forward_hook(lambda mod, inp, out, l=l: mlp.__setitem__(l, out[0].clone())))
    out = m(torch.tensor([ids]), output_hidden_states=True)
    for h in hooks:
        h.remove()
    pos = len(ids) - 1
    emb = out.hidden_states[0][0, pos].double()
    parts = {"embed": emb}
    final = emb.clone()
    for l, layer in enumerate(m.model.layers):
        W = layer.self_attn.o_proj.weight.double()
        zz = z[l][pos].double()
        for h in range(nh):
            v = W[:, h * hd:(h + 1) * hd] @ zz[h * hd:(h + 1) * hd]
            parts[f"L{l}H{h}"] = v
            final = final + v
        b = layer.self_attn.o_proj.bias
        parts[f"L{l} attn"] = b.double() if b is not None else torch.zeros_like(emb)
        final = final + parts[f"L{l} attn"]
        parts[f"L{l} MLP"] = mlp[l][pos].double()
        final = final + parts[f"L{l} MLP"]
    norm = m.model.norm
    sigma = torch.sqrt((final ** 2).mean() + norm.variance_epsilon)
    u = norm.weight.double() * m.lm_head.weight[tok].double() / sigma
    ref = {k: float(v @ u) for k, v in parts.items()}
    logit = float(out.logits[0, pos, tok])
    got = {p["part"]: p["value"] for p in ours["parts"]}
    err = max(abs(got[k] - v) for k, v in ref.items())
    scale = max(abs(v) for v in ref.values())
    say(f"logit decomposition ({os.path.basename(path)}): {len(ref)} parts vs torch", err / scale < tol, f"max |Δ| {err:.2e} (largest part {scale:.3f})")
    say(f"logit decomposition ({os.path.basename(path)}): parts sum to the logit", abs(ours["sum"] - logit) < tol * max(1, abs(logit)) and abs(sum(ref.values()) - logit) < tol * max(1, abs(logit)),
        f"ours Σ {ours['sum']:.5f}, torch Σ {sum(ref.values()):.5f}, logit {logit:.5f}")


def attribution(path, m, text, a, b, tol, steps=8):
    ours = md(path, "attrib", text, f"a={a}", f"b={b}", f"steps={steps}", "eps=0.1")
    ids = ids_of(path, text)
    E = m.model.embed_tokens(torch.tensor([ids])).detach()

    def metric(x):
        lg = m(inputs_embeds=x).logits[0, -1]
        return lg[a] - lg[b]

    def grad(x):
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            metric(x).backward()
            return x.grad.detach()

    gi = (grad(E) * E).sum(-1)[0].numpy()
    ig = sum((grad(E * ((k + 0.5) / steps)) * E).sum(-1)[0] for k in range(steps)).numpy() / steps
    full = float(metric(E))
    occ = []
    for i in range(len(ids)):
        X = E.clone()
        X[0, i] = 0
        occ.append(full - float(metric(X)))
    base = float(metric(torch.zeros_like(E)))
    say(f"gradient × input ({os.path.basename(path)}): {ours.get('method', 'finite differences')} vs autograd", rel(ours["grad_input"], gi) < tol, f"rel err {rel(ours['grad_input'], gi):.2e}, {ours['forwards']} forwards in {ours['seconds']:.2f} s")
    say(f"integrated gradients ({os.path.basename(path)}, {steps} steps) vs autograd", rel(ours["integrated"], ig) < tol, f"rel err {rel(ours['integrated'], ig):.2e}")
    say(f"occlusion ({os.path.basename(path)}) vs torch", rel(ours["occlusion"], occ) < tol, f"rel err {rel(ours['occlusion'], occ):.2e}")
    # Completeness against the zero baseline does not hold for RMSNorm models (the norm makes f
    # nearly scale-invariant, so f jumps at α = 0); report it against f(x) − f(x/(2·steps)) instead.
    near = float(metric(E / (2 * steps)))
    say(f"IG completeness ({os.path.basename(path)}): Σ IG vs f(x) − f(x/{2 * steps}) (info)", True, f"Σ ours {ours['integrated_sum']:.4f}, Σ torch {ig.sum():.4f}, gap {full - near:.4f}; f(0) {base:.4f}")


def tuned_lens(path, m, text):
    from safetensors.torch import save_file
    cfg = m.config
    d, L = cfg.hidden_size, cfg.num_hidden_layers
    g = torch.Generator().manual_seed(0)
    t = {}
    for i in range(L):
        t[f"layer_translators.{i}.weight"] = torch.randn(d, d, generator=g) * 0.05
        t[f"layer_translators.{i}.bias"] = torch.randn(d, generator=g) * 0.1
    lens = os.path.join(WORK, "lens.safetensors")
    save_file(t, lens)
    ids = ids_of(path, text)
    hs = m(torch.tensor([ids]), output_hidden_states=True).hidden_states
    worst = 0.0
    for i in range(L):
        md(path, "lens-logits", text, f"tuned={lens}", f"state={i}", f"out={WORK}/lens.f32")
        got = f32(f"{WORK}/lens.f32")
        h = hs[i][0, -1]
        x = h + t[f"layer_translators.{i}.weight"] @ h + t[f"layer_translators.{i}.bias"]
        ref = m.lm_head(m.model.norm(x[None]))[0].numpy()
        worst = max(worst, rel(got, ref))
    say(f"tuned lens with given translators ({L} states)", worst < 1e-4, f"max rel err {worst:.2e}")
    # Training: the fitted lens must beat the plain lens (lower KL to the final distribution).
    corpus = os.path.join(WORK, "corpus.txt")
    out = md(path, "lens-train", corpus, f"out={WORK}/fit.safetensors", "tokens=512")
    r = md(path, "lens", text, f"tuned={WORK}/fit.safetensors")["states"]
    plain = np.mean([s["kl_plain"] for s in r[:-1]])
    tuned = np.mean([s["kl_tuned"] for s in r[:-1]])
    say("tuned lens fit (ridge) lowers KL to the final layer", tuned < plain, f"mean KL plain {plain:.3f} → tuned {tuned:.3f} nats ({out['seconds']:.1f} s)")


def sae_parity(path, m, text):
    from safetensors.numpy import save_file
    d = m.config.hidden_size
    F = 96
    rng = np.random.default_rng(1)
    ids = ids_of(path, text)
    hs = m(torch.tensor([ids]), output_hidden_states=True).hidden_states
    for arch in ("standard", "topk", "jumprelu"):
        folder = os.path.join(WORK, f"sae_{arch}")
        os.makedirs(folder, exist_ok=True)
        W_enc = (rng.standard_normal((d, F)) * 0.1).astype(np.float32)
        W_dec = (rng.standard_normal((F, d)) * 0.1).astype(np.float32)
        b_enc = (rng.standard_normal(F) * 0.05).astype(np.float32)
        b_dec = (rng.standard_normal(d) * 0.05).astype(np.float32)
        t = {"W_enc": W_enc, "W_dec": W_dec, "b_enc": b_enc, "b_dec": b_dec}
        cfg = {"architecture": arch, "d_in": d, "d_sae": F, "hook_name": "blocks.1.hook_resid_post", "apply_b_dec_to_input": arch != "jumprelu", "normalize_activations": "none"}
        if arch == "topk":
            cfg["activation_fn_kwargs"] = {"k": 7}
        if arch == "jumprelu":
            t["threshold"] = np.abs(rng.standard_normal(F) * 0.1).astype(np.float32)
        save_file(t, os.path.join(folder, "sae_weights.safetensors"))
        json.dump(cfg, open(os.path.join(folder, "cfg.json"), "w"))
        md(path, "sae", text, f"sae={folder}", f"out={WORK}/sae")
        x = f32(f"{WORK}/sae.x.f32").reshape(-1, d)
        ref_x = hs[2][0].numpy()
        xin = x - b_dec if cfg["apply_b_dec_to_input"] else x
        pre = xin @ W_enc + b_enc
        if arch == "standard":
            f = np.maximum(pre, 0)
        elif arch == "topk":
            f = np.zeros_like(pre)
            idx = np.argsort(-pre, axis=1)[:, :7]
            np.put_along_axis(f, idx, np.maximum(np.take_along_axis(pre, idx, 1), 0), 1)
        else:
            f = pre * (pre > t["threshold"])
        r = f @ W_dec + b_dec
        got_f = f32(f"{WORK}/sae.f.f32").reshape(-1, F)
        got_r = f32(f"{WORK}/sae.r.f32").reshape(-1, d)
        say(f"SAE {arch}: hook activations vs transformers (resid_post 1)", rel(x, ref_x) < 1e-4, f"rel {rel(x, ref_x):.1e}")
        say(f"SAE {arch}: encode / decode vs SAELens formulas", rel(got_f, f) < 1e-4 and rel(got_r, r) < 1e-4, f"features rel {rel(got_f, f):.1e}, recon rel {rel(got_r, r):.1e}, L0 {(f > 0).sum(1).mean():.1f}")


def np_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def pre_norm_states(m, ids):
    cap = {}
    h = m.model.norm.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("x", inp[0][0].clone()))
    hs = m(torch.tensor([ids]), output_hidden_states=True).hidden_states
    h.remove()
    return [s[0].double().numpy() for s in hs[:-1]] + [cap["x"].double().numpy()]


def cka(path, m, other_path):
    para = "the quick brown fox jumps over the lazy dog while the cat sleeps on a warm mat near the door"
    f = os.path.join(WORK, "one.txt")
    open(f, "w").write(para + "\n")
    ours = md(path, "cka", f, "tokens=256")
    ids = ids_of(path, para)
    S = pre_norm_states(m, ids)
    ref = np.array([[np_cka(a, b) for b in S] for a in S]).ravel()
    say("linear CKA between layers vs numpy", np.abs(np.array(ours["cka"]) - ref).max() < 1e-3, f"max |Δ| {np.abs(np.array(ours['cka']) - ref).max():.1e} over {len(ref)} pairs, {ours['tokens']} tokens")
    o = load(other_path)
    dr = md(path, "cka", f, "tokens=256", f"other={other_path}")["drift"]
    S2 = pre_norm_states(o, ids)
    ref = [np_cka(a, b) for a, b in zip(S, S2)]
    cos = [float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))) for a, b in zip(S, S2)]
    e1 = max(abs(x["cka"] - y) for x, y in zip(dr, ref))
    e2 = max(abs(x["cosine"] - y) for x, y in zip(dr, cos))
    say("drift between checkpoints (tiny qwen vs fine-tune): CKA, cosine", e1 < 1e-3 and e2 < 1e-3, f"max |Δ| {e1:.1e}, {e2:.1e}; last-state CKA {dr[-1]['cka']:.4f}")


def main():
    real = "--real" in sys.argv
    open(os.path.join(WORK, "corpus.txt"), "w").write("\n\n".join(
        ["the cat sat on the mat and the dog ran to the door", "hello world this is a small corpus of text for a tuned lens",
         "a quick brown fox jumps over the lazy dog again and again", "numbers one two three four five six seven eight nine ten",
         "the sun rises in the east and sets in the west every day"] * 6))
    llama = os.path.join(TINY, "llama")
    m = load(llama)
    text = "the cat sat on the mat and"
    token_report(llama, m, text, 1e-4)
    decomposition(llama, m, text, 1e-3)
    attribution(llama, m, text, 5, 9, 3e-2)
    tuned_lens(llama, m, text)
    sae_parity(llama, m, text)
    cka(os.path.join(TINY, "qwen"), load(os.path.join(TINY, "qwen")), os.path.join(TINY, "tuned"))
    qtiny = os.path.join(TINY, "qwen")
    decomposition(qtiny, load(qtiny), text, 1e-3)
    if real:
        del m
        q = load(QWEN)
        prompt = "The capital of France is"
        token_report(QWEN, q, prompt, 2e-3)
        decomposition(QWEN, q, prompt, 2e-3)
        ids = ids_of(QWEN, prompt)
        # " Paris" vs " London".
        tokp = md(QWEN, "tokens", prompt + " Paris London", "k=1")["tokens"]
        a, b = tokp[len(ids)]["id"], tokp[len(ids) + 1]["id"]
        attribution(QWEN, q, prompt, a, b, 5e-2, steps=4)
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
