# Torch references for Math round four full-layer walks: DeiT encoder layers, wav2vec 2.0 encoder
# layers, the first ResNet layer, the first SD UNet ResnetBlock2D and the first SD3 joint block.
# Usage: python make_math4_refs.py <native/crates/engine/tests/fixtures>  (writes math/torch_ref4.json)
import json, math, sys, torch
root = sys.argv[1]
out = {}
flat = lambda t: t.detach().reshape(-1).tolist()
torch.manual_seed(0)
pix = torch.tensor([[[math.sin(0.1*(c+1)*(y*32+x)) for x in range(32)] for y in range(32)] for c in range(3)], dtype=torch.float32)
from transformers import DeiTForImageClassificationWithTeacher, Wav2Vec2ForCTC, ResNetForImageClassification
m = DeiTForImageClassificationWithTeacher.from_pretrained(f"{root}/runners4/deit").eval()
with torch.no_grad():
    hs = m.deit(pix[None], output_hidden_states=True).hidden_states
out["deit"] = {"hidden": [flat(h[0]) for h in hs]}
m = Wav2Vec2ForCTC.from_pretrained(f"{root}/runners13/w2v_ctc").eval()
x = torch.tensor([math.sin(0.05*i) + 0.3*math.sin(0.31*i) for i in range(1600)], dtype=torch.float64)
xn = ((x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)).float()
with torch.no_grad():
    hs = m.wav2vec2(xn[None], output_hidden_states=True).hidden_states
out["w2v"] = {"samples": 1600, "hidden": [flat(h[0]) for h in hs]}
m = ResNetForImageClassification.from_pretrained(f"{root}/runners12/resnet").eval()
with torch.no_grad():
    hs = m.resnet(pix[None], output_hidden_states=True).hidden_states
# Pixel-major (h, w, c) like the engine's maps.
out["resnet"] = {"hidden": [flat(h[0].permute(1, 2, 0)) for h in hs[:2]], "shape": [list(h.shape[1:]) for h in hs[:2]]}
from diffusers import UNet2DConditionModel, SD3Transformer2DModel
u = UNet2DConditionModel.from_pretrained(f"{root}/runners6/sd1_unet").eval()
r = u.down_blocks[0].resnets[0]
c = r.conv1.in_channels
xu = torch.tensor([math.sin(0.37*i + 0.1) for i in range(c*8*8)]).reshape(1, c, 8, 8)
temb = torch.tensor([0.8*math.cos(0.11*i) for i in range(r.time_emb_proj.in_features)])[None]
with torch.no_grad():
    y = r(xu, temb)
out["unet"] = {"c": c, "h": 8, "w": 8, "x": flat(xu[0].permute(1, 2, 0)), "temb": flat(temb), "out": flat(y[0].permute(1, 2, 0)), "cout": y.shape[1]}
t = SD3Transformer2DModel.from_pretrained(f"{root}/runners21/sd3").eval()
b = t.transformer_blocks[0]
d = t.inner_dim
ni, nt = 4, 3
img = torch.tensor([0.5*math.sin(0.23*i) for i in range(ni*d)]).reshape(1, ni, d)
txt = torch.tensor([0.5*math.cos(0.19*i) for i in range(nt*d)]).reshape(1, nt, d)
temb = torch.tensor([0.7*math.sin(0.13*i + 0.3) for i in range(d)])[None]
with torch.no_grad():
    et, hi = b(hidden_states=img, encoder_hidden_states=txt, temb=temb)
out["sd3"] = {"ni": ni, "nt": nt, "d": d, "img": flat(img), "txt": flat(txt), "temb": flat(temb), "img_out": flat(hi), "txt_out": flat(et)}
json.dump(out, open(f"{root}/math/torch_ref4.json", "w"))
print("ok", {k: len(v.get("hidden", v.get("out", v.get("img_out", [])))) for k, v in out.items()})
