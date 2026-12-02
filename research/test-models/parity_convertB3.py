"""Parity for Convert part B3 (ModelDive `hfquant`): GPTQ true_sequential and the calibration warning.

    .venv/bin/python parity_convertB3.py

true_sequential: every matrix's codes must equal torch fasterquant on a Hessian collected from a
torch model in which exactly the matrices quantised before it (GPTQModel order: layer by layer,
inside a layer q/k/v, o_proj, gate/up, down_proj) hold our dequantised values.
Fixture: the random Qwen2 of parity_convertB.py (hidden 256, 2 layers), f32.
"""
import os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parity_convertB as B  # noqa: E402
import parity_convertB2 as B2  # noqa: E402
import torch  # noqa: E402

WORK = os.path.join(B.NATIVE, ".work/convertB3/parity")
B.WORK = WORK
ok = True
ORDER = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"], ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:64s} {'ok' if good else 'FAIL'}  {detail}", flush=True)


def check_true_sequential(src):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tf = os.path.join(WORK, "text.txt")
    open(tf, "w").write(B2.SQ_TEXT)
    out = os.path.join(WORK, "gptq_tseq")
    shutil.rmtree(out, ignore_errors=True)
    r = B.md("hfquant", src, out, "gptq", "bits=4", "group_size=64", f"text_file={tf}", "chunk_size=64", "chunks=4", "true_sequential=true")
    say("true_sequential: report", r.get("true_sequential") is True and r.get("passes") == 8, f"passes {r.get('passes')}")
    st = load_file(os.path.join(out, "model.safetensors"))
    W0 = load_file(os.path.join(src, "model.safetensors"))
    ids = AutoTokenizer.from_pretrained(src)(B2.SQ_TEXT)["input_ids"]
    deq = {p: torch.tensor(B.gptq_dequant_autogptq(st, p, 4, True)) for p in [k[:-8] for k in st if k.endswith(".qweight")]}
    seq = [[f"model.layers.{l}.{t}" for t in g] for l in range(2) for g in ORDER]
    worst, done = 1.0, []
    for group in seq:
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
        sd = m.state_dict()
        for p in done:
            sd[p + ".weight"] = deq[p]
        m.load_state_dict(sd)
        for name in group:
            mod = m.get_submodule(name)
            H = torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64)
            cnt = [0]
            def hook(md_, inp, o_, H=H, cnt=cnt):
                x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                H.add_(2 * x.T @ x)
                cnt[0] += x.shape[0]
            h = mod.register_forward_hook(hook)
            with torch.no_grad():
                for c in range(4):
                    m(torch.tensor([ids[c * 64:(c + 1) * 64]]))
            h.remove()
            rq, _, _, _ = B.fasterquant(W0[name + ".weight"].float(), (H / cnt[0]).float(), 4, 64, True, False, percdamp=0.1)
            qw = st[name + ".qweight"].numpy().view(np.uint32)
            ours = np.zeros((rq.shape[1], rq.shape[0]), dtype=np.uint8)
            for k in range(8):
                ours[k::8] = (qw >> (4 * k)) & 15
            same = (ours.T == rq).mean()
            print(f"   {name}: {same * 100:.2f}%", flush=True)
            worst = min(worst, same)
        done += group
    say("true_sequential GPTQ: every matrix vs fasterquant in module order", worst > 0.99, f"identical {worst * 100:.2f}% (worst of 14)")
    shutil.rmtree(out, ignore_errors=True)
    # Too few tokens for the widest input: the report says so.
    out = os.path.join(WORK, "gptq_few")
    r = B.md("hfquant", src, out, "gptq", "bits=4", "group_size=64", f"text_file={tf}", "chunk_size=64", "chunks=2")
    say("calibration warning below the input width", "rank deficient" in r.get("calibration_warning", ""), r.get("calibration_warning", "")[:70])
    shutil.rmtree(out, ignore_errors=True)


def main():
    os.makedirs(WORK, exist_ok=True)
    check_true_sequential(B.make_fixture("float32"))
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
