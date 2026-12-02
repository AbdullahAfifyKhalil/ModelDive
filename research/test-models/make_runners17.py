"""Fixtures for runners round 17: GANs and normalising flows (tiny random-weight models).

    native/.work/runners17/venv/bin/python make_runners17.py [OUT_DIR] [--repo]

References (runners17_ref/, copied as text): DCGAN from pytorch/examples dcgan/main.py,
rosinality's stylegan2-pytorch model.py (with its CPU op paths), rosinality's glow-pytorch
model.py, and a small tabular RealNVP. Each model is saved as `<name>.pt` (state dict) +
`<name>.gen.json` (what a state dict cannot say), `<name>_full.pt` (torch.save of the module),
`<name>_ts.pt` (torch.jit.trace; DCGAN only) and `<name>.onnx` (DCGAN only). `expected.json`
holds inputs and the reference outputs.
"""
import json, math, os, shutil, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runners17_ref"))
import torch
import dcgan, realnvp
import sg2_model as sg2
import glow_model as glow

OUT = os.path.join(HERE, "../../native/.work/runners17/fixtures")
REPO = os.path.join(HERE, "../../native/crates/engine/tests/fixtures/runners17")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if args:
    OUT = args[0]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
exp = {}


def L(t):
    return t.detach().double().flatten().tolist()


def save(name, m, side, example=None, onnx=False):
    torch.save(m.state_dict(), os.path.join(OUT, name + ".pt"))
    torch.save(m, os.path.join(OUT, name + "_full.pt"))
    json.dump(side, open(os.path.join(OUT, name + ".gen.json"), "w"), indent=1)
    if example is not None:
        torch.jit.trace(m, example).save(os.path.join(OUT, name + "_ts.pt"))
    if onnx:
        torch.onnx.export(m, example, os.path.join(OUT, name + ".onnx"), input_names=["z"], output_names=["image"], dynamo=False)


# DCGAN (64×64, nz 8, ngf = ndf = 4), BatchNorm statistics made non-trivial.
def bn_stats(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.01)
            mod.running_var.uniform_(0.0005, 0.002)
            mod.bias.data.normal_(0, 0.2)


G = dcgan.Generator(1)
G.apply(dcgan.weights_init)
bn_stats(G)
G.eval()
z = torch.randn(2, 8, 1, 1)
save("dcgan_g", G, {"type": "dcgan_g", "nz": 8}, z, onnx=True)
exp["dcgan_g"] = {"z": L(z), "out": L(G(z)), "shape": [2, 3, 64, 64]}
D = dcgan.Discriminator(1)
D.apply(dcgan.weights_init)
bn_stats(D)
D.eval()
x = torch.tanh(torch.randn(2, 3, 64, 64))
save("dcgan_d", D, {"type": "dcgan_d"}, x)
exp["dcgan_d"] = {"x": L(x), "out": L(D(x))}

# StyleGAN2 (rosinality): 16×16, style 8, 2 mapping layers, tiny channels.
sg2.Generator.CHANNELS = {4: 8, 8: 8, 16: 4, 32: 4}
S = sg2.Generator(16, 8, 2)
with torch.no_grad():
    for n, p in S.named_parameters():
        if n.endswith("noise.weight") or "bias" in n:
            p.normal_(0, 0.3)
S.eval()
z = torch.randn(1, 8)
noise = [getattr(S.noises, f"noise_{i}") for i in range(S.num_layers)]
with torch.no_grad():
    img, w = S([z], return_latents=True, noise=noise)
    w_avg = S.mean_latent(64)
    img_t, _ = S([z], truncation=0.6, truncation_latent=w_avg, noise=noise, return_latents=True)
torch.save({"g_ema": S.state_dict(), "latent_avg": w_avg[0]}, os.path.join(OUT, "sg2_ckpt.pt"))
save("sg2", S, {"type": "stylegan2", "size": 16, "style_dim": 8, "n_mlp": 2})
exp["sg2"] = {"z": L(z), "w": L(w[0, 0]), "out": L(img), "w_avg": L(w_avg), "out_psi": L(img_t), "psi": 0.6, "size": 16}

# Glow (rosinality): 3×8×8, 2 blocks of 2 flows, coupling width 16, LU 1×1 convs.
glow.AffineCoupling.__init__.__defaults__ = (16, True)
Gl = glow.Glow(3, 2, 2, affine=True, conv_lu=True)
with torch.no_grad():
    for mod in Gl.modules():
        if isinstance(mod, glow.ActNorm):
            mod.loc.normal_(0, 0.1)
            mod.scale.uniform_(0.7, 1.3)
            mod.initialized.fill_(1)
        if isinstance(mod, glow.ZeroConv2d):
            mod.conv.weight.normal_(0, 0.05)
            mod.conv.bias.normal_(0, 0.05)
            mod.scale.normal_(0, 0.05)
Gl.eval()
x = torch.rand(1, 3, 8, 8) - 0.5
dets = []
hooks = [f.register_forward_hook(lambda m, i, o: dets.append(float(o[1].sum()))) for b in Gl.blocks for f in b.flows]
with torch.no_grad():
    log_p, logdet, zs = Gl(x)
    for h in hooks:
        h.remove()
    rec = Gl.reverse(zs, reconstruct=True)
    eps = [torch.randn_like(t) for t in zs]
    samp = Gl.reverse(eps, reconstruct=False)
n_pixel = 3 * 8 * 8
bpd = (-(log_p + logdet) + math.log(256) * n_pixel) / (math.log(2) * n_pixel)
save("glow", Gl, {"type": "glow", "in_channel": 3, "n_flow": 2, "n_block": 2, "affine": True, "conv_lu": True, "size": 8})
exp["glow"] = {"x": L(x), "log_p": float(log_p), "logdet": float(logdet), "bpd": float(bpd), "z": [L(t) for t in zs], "rec": L(rec), "eps": [L(t) for t in eps], "sample": L(samp), "flow_logdets": dets}

# Tabular RealNVP: 2-D, 6 couplings, width 16.
R = realnvp.RealNVP(2, 16, 6)
R.eval()
x = torch.randn(5, 2)
with torch.no_grad():
    zr, ld, dl = R.f(x)
    lp = R.log_prob(x)
    zz = torch.randn(5, 2)
    xs = R.g(zz)
save("realnvp", R, {"type": "realnvp", "dim": 2})
exp["realnvp"] = {"x": L(x), "z": L(zr), "logdet": L(ld), "log_prob": L(lp), "zs": L(zz), "sample": L(xs), "layer_logdets": [L(t) for t in dl]}

json.dump(exp, open(os.path.join(OUT, "expected.json"), "w"))
if "--repo" in sys.argv:
    os.makedirs(REPO, exist_ok=True)
    small = json.loads(json.dumps(exp, default=float), parse_float=lambda v: float("%.7g" % float(v)))
    del small["dcgan_d"]
    small["dcgan_g"]["out"] = small["dcgan_g"]["out"][:1500]
    json.dump(small, open(os.path.join(REPO, "expected.json"), "w"), separators=(",", ":"))
    for f in ["dcgan_g.pt", "dcgan_g.gen.json", "sg2_ckpt.pt", "sg2.gen.json", "glow.pt", "glow.gen.json", "realnvp.pt", "realnvp.gen.json"]:
        shutil.copy(os.path.join(OUT, f), REPO)
print("wrote", OUT)
