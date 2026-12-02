import json, sys, math, torch
from safetensors.torch import load_file
root = sys.argv[1]
out = {}
# DeiT patch embedding on a deterministic 3x32x32 picture.
w = load_file(root + "/runners4/deit/model.safetensors")
k = [n for n in w if "patch_embeddings" in n and n.endswith("weight")][0]
b = k[:-6] + "bias"
pix = torch.tensor([[[math.sin(0.1*(c+1)*(y*32+x)) for x in range(32)] for y in range(32)] for c in range(3)], dtype=torch.float32)
y = torch.nn.functional.conv2d(pix[None], w[k], w[b], stride=w[k].shape[-1])[0]  # d, gh, gw
out["deit"] = {"weight": k, "bias": b, "patch": w[k].shape[-1], "out": y.permute(1, 2, 0).reshape(-1).tolist()}
# wav2vec2 first conv on a deterministic waveform.
w = load_file(root + "/runners13/w2v_ctc/model.safetensors")
k = [n for n in w if "conv_layers.0.conv.weight" in n][0]
cfg = json.load(open(root + "/runners13/w2v_ctc/config.json"))
x = torch.tensor([math.sin(0.05*i) + 0.3*math.sin(0.31*i) for i in range(400)], dtype=torch.float32)
y = torch.nn.functional.conv1d(x[None, None], w[k], None, stride=cfg["conv_stride"][0])[0]
out["w2v"] = {"weight": k, "stride": cfg["conv_stride"][0], "out": y.reshape(-1).tolist()}
json.dump(out, open(sys.argv[2], "w"))
print("ok", out["deit"]["weight"], len(out["deit"]["out"]), out["w2v"]["weight"], len(out["w2v"]["out"]))
