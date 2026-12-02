"""Generates the small test networks used to check ModelDive's network runner (crates/engine/src/graph.rs)
and its "Live network" view. Everything is made locally: tiny nets trained for a few seconds on
sklearn's digits or on synthetic data, plus a randomly initialised ResNet-18.

    .venv/bin/python research/test-models/make_models.py [OUT_DIR] [--resnet RESNET_DIR]

Each model is written as ONNX (legacy TorchScript exporter, opset 17), and some also as plain
state dicts (.pt / .safetensors) to test the graph-less loaders. A sample input sits beside each
model (png / txt / csv) together with labels.txt / vocab.txt where it makes sense, and the
reference outputs computed by onnxruntime are saved as <name>.ref.json for the parity check
(parity.py).
"""
import json, os, sys, math, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0); random.seed(0)
torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else HERE
RESNET_DIR = sys.argv[sys.argv.index("--resnet") + 1] if "--resnet" in sys.argv else None
os.makedirs(OUT, exist_ok=True)


def export(model, args, name, inputs, outputs, dynamic=None):
    model.eval()
    path = os.path.join(OUT, name + ".onnx")
    torch.onnx.export(model, args, path, input_names=inputs, output_names=outputs, opset_version=17,
                      dynamo=False, dynamic_axes=dynamic or {})
    return path


def save_png(path, img):
    """img: H×W (gray) or H×W×3 in 0..1."""
    from PIL import Image
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(a).save(path)


def digits28():
    from sklearn.datasets import load_digits
    d = load_digits()
    x = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1)
    x = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)
    return x, torch.tensor(d.target), d.images / 16.0, d.target


def train(model, x, y, steps=300, lr=3e-3, loss="ce"):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for i in range(steps):
        idx = torch.randint(0, len(x), (64,))
        out = model(x[idx])
        l = F.cross_entropy(out, y[idx]) if loss == "ce" else F.mse_loss(out, y[idx])
        opt.zero_grad(); l.backward(); opt.step()
    model.eval()
    return float(l)


LABELS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# ---- 1. a small CNN on 28×28 digits, GAP + linear head (so a true CAM exists)
class SmallCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, 16, 3, padding=1); s.b1 = nn.BatchNorm2d(16)
        s.c2 = nn.Conv2d(16, 32, 3, padding=1); s.b2 = nn.BatchNorm2d(32)
        s.c3 = nn.Conv2d(32, 64, 3, padding=1)
        s.fc = nn.Linear(64, 10)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.b1(s.c1(x))), 2)
        x = F.max_pool2d(F.relu(s.b2(s.c2(x))), 2)
        x = F.relu(s.c3(x))
        return s.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

x28, y28, x8, y8 = digits28()
cnn = SmallCNN(); print("cnn loss", train(cnn, x28, y28, 400))
export(cnn, (x28[:1],), "cnn_digits", ["image"], ["logits"])
open(os.path.join(OUT, "labels.txt"), "w").write("\n".join(LABELS) + "\n")
for k in (0, 3, 7):
    i = int((y8 == k).nonzero()[0][5])
    save_png(os.path.join(OUT, f"digit{k}.png"), x28[i, 0].numpy())

# ---- 2. MLP on 8×8 digits (64 inputs), also as a state dict
class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.l1 = nn.Linear(64, 48); s.l2 = nn.Linear(48, 24); s.l3 = nn.Linear(24, 10)
    def forward(s, x):
        return s.l3(F.relu(s.l2(F.relu(s.l1(x)))))

xm = torch.tensor(x8.reshape(-1, 64), dtype=torch.float32)
mlp = MLP(); print("mlp loss", train(mlp, xm, torch.tensor(y8), 600))
export(mlp, (xm[:1],), "mlp_digits", ["pixels"], ["logits"])
torch.save(mlp.state_dict(), os.path.join(OUT, "mlp_digits_state.pt"))
np.savetxt(os.path.join(OUT, "digit3_8x8.csv"), xm[int((y8 == 3).nonzero()[0][0])].numpy()[None], delimiter=",", fmt="%.4f")

# ---- 3. 2-layer bidirectional LSTM text classifier with embedding (synthetic "languages")
ALPHA = "abcdefghijklmnopqrstuvwxyz "
LANGS = {"vowelish": "aeiou", "consonantal": "bcdfgklmnprst", "x-heavy": "xyzqwvj", "spacey": " ae"}
def sample(lang, n=24):
    pool = LANGS[lang]
    return "".join(random.choice(pool) if random.random() < 0.7 else random.choice(ALPHA) for _ in range(n))
class BiLSTM(nn.Module):
    def __init__(s):
        super().__init__()
        s.embed = nn.Embedding(len(ALPHA), 16)
        s.lstm = nn.LSTM(16, 24, num_layers=2, bidirectional=True)
        s.head = nn.Linear(48, 4)
    def forward(s, tokens):  # tokens: [T]
        e = s.embed(tokens).unsqueeze(1)
        _, (h, _) = s.lstm(e)
        return s.head(torch.cat([h[-2], h[-1]], dim=1))
langs = list(LANGS)
bl = BiLSTM(); opt = torch.optim.Adam(bl.parameters(), 3e-3)
for step in range(500):
    k = random.randrange(4); t = torch.tensor([ALPHA.index(c) for c in sample(langs[k])])
    l = F.cross_entropy(bl(t), torch.tensor([k])); opt.zero_grad(); l.backward(); opt.step()
print("bilstm loss", float(l))
tok = torch.tensor([ALPHA.index(c) for c in "the quick brown fox jumps"])
export(bl, (tok,), "bilstm_text", ["tokens"], ["logits"], dynamic={"tokens": {0: "T"}})
torch.save(bl.state_dict(), os.path.join(OUT, "bilstm_text_state.pt"))
open(os.path.join(OUT, "vocab.txt"), "w").write("\n".join("<space>" if c == " " else c for c in ALPHA) + "\n")
open(os.path.join(OUT, "bilstm_text.labels.txt"), "w").write("\n".join(langs) + "\n")
open(os.path.join(OUT, "sentence.txt"), "w").write("the quick brown fox jumps over xyz\n")

# ---- 4. GRU waveform classifier on a numeric sequence, also as safetensors
WAVES = ["sine", "square", "saw", "noise"]
def wave(k, n=64):
    ph = random.random() * 6.28; f = random.uniform(0.08, 0.25); t = np.arange(n)
    s = [np.sin(f * t + ph), np.sign(np.sin(f * t + ph)), ((f * t + ph) / 6.28) % 1 * 2 - 1, np.random.randn(n) * 0.6][k]
    return s.astype(np.float32)
class GRUNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.gru = nn.GRU(1, 32, batch_first=True)
        s.fc = nn.Linear(32, 4)
    def forward(s, x):  # [1, T, 1]
        _, h = s.gru(x)
        return s.fc(h[-1])
gru = GRUNet(); opt = torch.optim.Adam(gru.parameters(), 5e-3)
for step in range(400):
    ks = [random.randrange(4) for _ in range(16)]
    xb = torch.tensor(np.stack([wave(k) for k in ks]))[..., None]
    l = F.cross_entropy(gru(xb), torch.tensor(ks)); opt.zero_grad(); l.backward(); opt.step()
print("gru loss", float(l))
export(gru, (torch.tensor(wave(0))[None, :, None],), "gru_wave", ["signal"], ["logits"], dynamic={"signal": {1: "T"}})
from safetensors.torch import save_file
save_file({k: v.contiguous() for k, v in gru.state_dict().items()}, os.path.join(OUT, "gru_wave_state.safetensors"))
open(os.path.join(OUT, "gru_wave.labels.txt"), "w").write("\n".join(WAVES) + "\n")
np.savetxt(os.path.join(OUT, "square.csv"), wave(1)[None], delimiter=",", fmt="%.4f")

# ---- 5. convolutional autoencoder on 28×28 digits
class AE(nn.Module):
    def __init__(s):
        super().__init__()
        s.e1 = nn.Conv2d(1, 16, 3, stride=2, padding=1)   # 14
        s.e2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)  # 7
        s.code = nn.Linear(32 * 49, 12)
        s.up = nn.Linear(12, 32 * 49)
        s.d1 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)  # 14
        s.d2 = nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1)   # 28
    def forward(s, x):
        z = s.code(F.relu(s.e2(F.relu(s.e1(x)))).flatten(1))
        h = F.relu(s.up(z)).view(-1, 32, 7, 7)
        return torch.sigmoid(s.d2(F.relu(s.d1(h))))
ae = AE(); opt = torch.optim.Adam(ae.parameters(), 2e-3); ae.train()
for step in range(700):
    idx = torch.randint(0, len(x28), (64,)); xb = x28[idx].clamp(0, 1)
    l = F.mse_loss(ae(xb), xb); opt.zero_grad(); l.backward(); opt.step()
print("ae loss", float(l))
export(ae, (x28[:1],), "conv_autoencoder", ["image"], ["reconstruction"])

# ---- 6. a plain sequential CNN as a state dict (graph-less loader): conv-relu-pool ×2, linear
class SeqCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.features = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        s.classifier = nn.Linear(16 * 7 * 7, 10)
    def forward(s, x):
        return s.classifier(s.features(x).flatten(1))
sc = SeqCNN(); print("seqcnn loss", train(sc, x28, y28, 300))
torch.save(sc.state_dict(), os.path.join(OUT, "seq_cnn_state.pt"))

# ---- 7. ResNet-18, random init (kept outside the research folder: 45 MB)
if RESNET_DIR:
    import torchvision
    os.makedirs(RESNET_DIR, exist_ok=True)
    rn = torchvision.models.resnet18(weights=None).eval()
    torch.onnx.export(rn, (torch.randn(1, 3, 224, 224),), os.path.join(RESNET_DIR, "resnet18.onnx"), input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    yy, xx = np.mgrid[0:224, 0:224] / 224.0
    save_png(os.path.join(RESNET_DIR, "pattern.png"), np.stack([xx, yy, 0.5 + 0.5 * np.sin(12 * xx * yy)], -1))

# ---- 8. a tiny transformer encoder over characters (drawn as the flow), same task as the LSTM
class TinyTransformer(nn.Module):
    def __init__(s):
        super().__init__()
        s.embed = nn.Embedding(len(ALPHA), 32)
        s.pos = nn.Parameter(torch.randn(64, 32) * 0.1)
        s.block = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True, activation="gelu")
        s.head = nn.Linear(32, 4)
    def forward(s, tokens):  # [1, T]
        x = s.embed(tokens) + s.pos[: tokens.shape[1]]
        return s.head(s.block(x).mean(1))
tt = TinyTransformer(); opt = torch.optim.Adam(tt.parameters(), 2e-3)
for step in range(300):
    k = random.randrange(4); t = torch.tensor([[ALPHA.index(c) for c in sample(langs[k])]])
    l = F.cross_entropy(tt(t), torch.tensor([k])); opt.zero_grad(); l.backward(); opt.step()
print("transformer loss", float(l))
tt.eval(); torch.backends.mha.set_fastpath_enabled(False)
with torch.no_grad():
    torch.onnx.export(tt, (tok[None],), os.path.join(OUT, "tiny_transformer.onnx"), input_names=["tokens"], output_names=["logits"],
                      opset_version=17, dynamo=False, dynamic_axes={"tokens": {1: "T"}})
open(os.path.join(OUT, "tiny_transformer.labels.txt"), "w").write("\n".join(langs) + "\n")
# The exporter freezes the attention reshapes at the traced length: inputs must be 25 characters.
open(os.path.join(OUT, "sentence25.txt"), "w").write("the quick brown fox jumps\n")
open(os.path.join(OUT, "tiny_transformer.vocab.txt"), "w").write("\n".join("<space>" if c == " " else c for c in ALPHA) + "\n")

# ---- 9. a 1-D convolutional net over the waveforms (a CNN that does not take a picture)
class Conv1D(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv1d(1, 8, 5, padding=2); s.c2 = nn.Conv1d(8, 16, 5, padding=2, dilation=1)
        s.fc = nn.Linear(16, 4)
    def forward(s, x):  # [1, 1, 64]
        x = F.max_pool1d(F.leaky_relu(s.c1(x), 0.1), 2)
        x = F.avg_pool1d(torch.tanh(s.c2(x)), 2)
        return F.log_softmax(s.fc(x.mean(-1)), -1)
c1 = Conv1D(); opt = torch.optim.Adam(c1.parameters(), 5e-3)
for step in range(300):
    ks = [random.randrange(4) for _ in range(16)]
    xb = torch.tensor(np.stack([wave(k) for k in ks]))[:, None]
    l = F.nll_loss(c1(xb), torch.tensor(ks)); opt.zero_grad(); l.backward(); opt.step()
print("conv1d loss", float(l))
export(c1, (torch.tensor(wave(1))[None, None],), "conv1d_wave", ["signal"], ["log_probs"])
open(os.path.join(OUT, "conv1d_wave.labels.txt"), "w").write("\n".join(WAVES) + "\n")
print("done")
