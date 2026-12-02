"""Small real models for runners round 17, trained on MNIST on the CPU in a few minutes each:
a DCGAN (pytorch/examples architecture, 64×64, nc 1, ngf 32, ndf 16, one-sided label smoothing), a StyleGAN2 generator (rosinality's
model.py, 32×32, trained against a small convolutional discriminator with the non-saturating
loss), a Glow (rosinality, 1×16×16, 3 blocks × 8 flows) and a tabular RealNVP on two moons.

    native/.work/runners17/venv/bin/python train_runners17.py [SECONDS_PER_MODEL]

MNIST comes from the Hugging Face parquet export of ylecun/mnist in native/.work/runners17/data.
Writes native/.work/runners17/models/{dcgan_g,dcgan_d,sg2_ckpt,glow,realnvp}.pt + sidecars and
expected.json (reference outputs + bits/dim of 64 held-out test digits) for parity_runners17.py.
"""
import io, json, math, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runners17_ref"))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
import dcgan, realnvp
import sg2_model as sg2
import glow_model as glow

W = os.path.join(HERE, "../../native/.work/runners17")
OUT = os.path.join(W, "models")
os.makedirs(OUT, exist_ok=True)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 240
torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def load(split, n=None):
    d = pd.read_parquet(os.path.join(W, f"data/mnist_{split}.parquet"))
    if n:
        d = d.iloc[:n]
    return np.stack([np.array(Image.open(io.BytesIO(b["bytes"]))) for b in d["image"]]).astype(np.uint8), d["label"].values


train, _ = load("train", 30000)
test, test_y = load("test", 64)


def resize(a, s):
    t = torch.from_numpy(a).float()[:, None] / 255.0
    return F.interpolate(t, size=(s, s), mode="bilinear", align_corners=False)


def L(t):
    return t.detach().double().flatten().tolist()


exp = {}

# --- DCGAN (64×64)
dcgan.nz, dcgan.ngf, dcgan.ndf, dcgan.nc = 32, 32, 16, 1
X = resize(train, 64) * 2 - 1
G, D = dcgan.Generator(1), dcgan.Discriminator(1)
G.apply(dcgan.weights_init); D.apply(dcgan.weights_init)
oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
t0, it = time.time(), 0
while time.time() - t0 < BUDGET:
    idx = torch.randint(0, len(X), (64,))
    real = X[idx]
    z = torch.randn(64, 32, 1, 1)
    fake = G(z)
    lD = F.binary_cross_entropy(D(real), torch.full((64,), 0.9)) + F.binary_cross_entropy(D(fake.detach()), torch.zeros(64))
    oD.zero_grad(); lD.backward(); oD.step()
    lG = F.binary_cross_entropy(D(fake), torch.ones(64))
    oG.zero_grad(); lG.backward(); oG.step()
    it += 1
print(f"dcgan: {it} iterations, lD {lD.item():.3f} lG {lG.item():.3f}")
G.eval(); D.eval()
torch.save(G.state_dict(), os.path.join(OUT, "dcgan_g.pt"))
torch.save(D.state_dict(), os.path.join(OUT, "dcgan_d.pt"))
json.dump({"type": "dcgan_g", "nz": 32, "dataset": "MNIST"}, open(os.path.join(OUT, "dcgan_g.gen.json"), "w"))
json.dump({"type": "dcgan_d", "dataset": "MNIST"}, open(os.path.join(OUT, "dcgan_d.gen.json"), "w"))
with torch.no_grad():
    z = torch.randn(4, 32, 1, 1)
    xd = X[:2]
    exp["dcgan_g"] = {"z": L(z), "out": L(G(z))}
    exp["dcgan_d"] = {"x": L(xd), "out": L(D(xd))}

# --- StyleGAN2 (32×32) against a small discriminator
sg2.Generator.CHANNELS = {4: 64, 8: 64, 16: 32, 32: 16}
S = sg2.Generator(32, 64, 4)
S_ema = sg2.Generator(32, 64, 4)
S_ema.load_state_dict(S.state_dict())
X = (resize(train, 32) * 2 - 1).repeat(1, 3, 1, 1)


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(128, 128, 4, 2, 1), nn.LeakyReLU(0.2), nn.Flatten(), nn.Linear(128 * 16, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


Dd = Disc()
oG = torch.optim.Adam(S.parameters(), 2e-3, betas=(0.0, 0.99))
oD = torch.optim.Adam(Dd.parameters(), 2e-3, betas=(0.0, 0.99))
t0, it = time.time(), 0
while time.time() - t0 < BUDGET * 1.5:
    real = X[torch.randint(0, len(X), (32,))]
    fake, _ = S([torch.randn(32, 64)])
    lD = F.softplus(Dd(fake.detach())).mean() + F.softplus(-Dd(real)).mean()
    if it % 4 == 0:
        real.requires_grad_(True)
        g, = torch.autograd.grad(Dd(real).sum(), real, create_graph=True)
        lD = lD + 5.0 * g.pow(2).flatten(1).sum(1).mean()
    oD.zero_grad(); lD.backward(); oD.step()
    fake, _ = S([torch.randn(32, 64)])
    lG = F.softplus(-Dd(fake)).mean()
    oG.zero_grad(); lG.backward(); oG.step()
    with torch.no_grad():
        for pe, p in zip(S_ema.parameters(), S.parameters()):
            pe.mul_(0.995).add_(p, alpha=0.005)
    it += 1
print(f"stylegan2: {it} iterations, lD {lD.item():.3f} lG {lG.item():.3f}")
S_ema.eval()
with torch.no_grad():
    w_avg = S_ema.mean_latent(4096)
    z = torch.randn(1, 64)
    noise = [getattr(S_ema.noises, f"noise_{i}") for i in range(S_ema.num_layers)]
    img, w = S_ema([z], return_latents=True, noise=noise)
    img_t, _ = S_ema([z], truncation=0.7, truncation_latent=w_avg, noise=noise, return_latents=True)
torch.save({"g_ema": S_ema.state_dict(), "latent_avg": w_avg[0]}, os.path.join(OUT, "sg2_ckpt.pt"))
json.dump({"type": "stylegan2", "dataset": "MNIST"}, open(os.path.join(OUT, "sg2_ckpt.gen.json"), "w"))
exp["sg2"] = {"z": L(z), "w": L(w[0, 0]), "out": L(img), "w_avg": L(w_avg), "out_psi": L(img_t), "psi": 0.7, "size": 32}

# --- Glow (1×16×16)
glow.AffineCoupling.__init__.__defaults__ = (64, True)
Gl = glow.Glow(1, 8, 3, affine=True, conv_lu=True)
X16 = torch.from_numpy(train).float()[:, None]
X16 = F.interpolate(X16, size=(16, 16), mode="area").floor()  # 0..255 levels
n_pixel = 16 * 16
opt = torch.optim.Adam(Gl.parameters(), 5e-4)
with torch.no_grad():
    Gl(X16[:512] / 256 - 0.5 + torch.rand(512, 1, 16, 16) / 256)
t0, it = time.time(), 0
while time.time() - t0 < BUDGET:
    x = X16[torch.randint(0, len(X16), (64,))] / 256 - 0.5
    log_p, logdet, _ = Gl(x + torch.rand_like(x) / 256)
    loss = -(log_p + logdet - math.log(256) * n_pixel).mean() / (math.log(2) * n_pixel)
    opt.zero_grad(); loss.backward(); opt.step()
    it += 1
print(f"glow: {it} iterations, train bits/dim {loss.item():.3f}")
Gl.eval()
torch.save(Gl.state_dict(), os.path.join(OUT, "glow.pt"))
json.dump({"type": "glow", "size": 16, "dataset": "MNIST"}, open(os.path.join(OUT, "glow.gen.json"), "w"))
T16 = F.interpolate(torch.from_numpy(test).float()[:, None], size=(16, 16), mode="area").floor() / 256 - 0.5
with torch.no_grad():
    x = T16[:1]
    dets = []
    hooks = [f.register_forward_hook(lambda m, i, o: dets.append(float(o[1].sum()))) for b in Gl.blocks for f in b.flows]
    log_p, logdet, zs = Gl(x)
    for h in hooks:
        h.remove()
    rec = Gl.reverse(zs, reconstruct=True)
    eps = [torch.randn_like(t) * 0.3 for t in zs]  # temperature 0.3: this short-trained Glow overflows above about 0.5
    samp = Gl.reverse(eps, reconstruct=False)
    bpd1 = (-(log_p + logdet) + math.log(256) * n_pixel) / (math.log(2) * n_pixel)
    lp, ld, _ = Gl(T16)
    bpds = (-(lp + ld) + math.log(256) * n_pixel) / (math.log(2) * n_pixel)
exp["glow"] = {"x": L(x), "log_p": float(log_p), "logdet": float(logdet), "bpd": float(bpd1), "z": [L(t) for t in zs], "rec": L(rec), "eps": [L(t) for t in eps], "sample": L(samp), "flow_logdets": dets}
exp["bpd"] = {"glow_mnist16": {"file": "glow.pt", "rows": len(T16), "x": L(T16), "bpd": float(bpds.mean()), "labels": test_y.tolist()}}
np.save(os.path.join(W, "data/test16.npy"), T16.numpy())
print(f"glow: test bits/dim {float(bpds.mean()):.3f} on {len(T16)} digits")

# --- RealNVP on two moons
def moons(n, g):
    t = torch.rand(n, generator=g) * math.pi
    a = torch.stack([torch.cos(t), torch.sin(t)], 1)
    b = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)
    m = torch.rand(n, generator=g) < 0.5
    x = torch.where(m[:, None], a, b) + 0.05 * torch.randn(n, 2, generator=g)
    return (x - torch.tensor([0.5, 0.25])) / 0.8


g = torch.Generator().manual_seed(1)
R = realnvp.RealNVP(2, 64, 8)
opt = torch.optim.Adam(R.parameters(), 1e-3)
t0, it = time.time(), 0
while time.time() - t0 < min(BUDGET, 90):
    loss = -R.log_prob(moons(256, g)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    it += 1
print(f"realnvp: {it} iterations, train NLL {loss.item():.3f}")
R.eval()
torch.save(R.state_dict(), os.path.join(OUT, "realnvp.pt"))
json.dump({"type": "realnvp", "dim": 2, "dataset": "two moons"}, open(os.path.join(OUT, "realnvp.gen.json"), "w"))
with torch.no_grad():
    x = moons(16, torch.Generator().manual_seed(7))
    zr, ld, dl = R.f(x)
    lp = R.log_prob(x)
    zz = torch.randn(16, 2)
    exp["realnvp"] = {"x": L(x), "z": L(zr), "logdet": L(ld), "log_prob": L(lp), "zs": L(zz), "sample": L(R.g(zz)), "layer_logdets": [L(t) for t in dl], "test_nll": float(-lp.mean())}
json.dump(exp, open(os.path.join(OUT, "expected.json"), "w"))
print("wrote", OUT)
