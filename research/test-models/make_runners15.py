"""Fixtures for runners round 15: time-series forecasters (tiny random-weight models).

    .venv/bin/python make_runners15.py

Writes native/crates/engine/tests/fixtures/runners15/<name>/ (config.json + model.safetensors)
and expected.json, used by `cargo test -p modeldive-engine --test ts_runners15`:

- PatchTST: distribution head (std scaling, batch norm, pre-norm, flattened head, 2 channels)
  and point head (mean scaling, layer norm, post-norm, CLS token, channel attention, 3 channels).
- TimeSeriesTransformer (Student-t, static categorical + real, time features), a normal-head
  variant, Informer (ProbSparse + distilling, negative binomial; torch.randint replaced by the
  deterministic key choice ModelDive uses) and Informer with full attention, Autoformer.
  Expected: teacher-forced distribution parameters (and loc / scale); plus 4000-sample
  quantiles of `generate` for the TST.
- Chronos: tiny T5 with a 256-token MeanScaleUniformBins vocabulary. Expected: token ids and
  scale (Python port of chronos' tokenizer), logits per step for a forced decoder input
  (transformers T5), and quantiles of 4000 sampled trajectories from transformers `generate`.
- Chronos-Bolt: tiny T5 with patch / quantile residual heads. Expected: quantiles from a Python
  port of `ChronosBoltModelForForecasting.forward` on transformers' T5 stacks.
"""
import json, math, os, sys
import numpy as np
import torch
from torch import nn
from transformers import (AutoformerConfig, AutoformerForPrediction, GenerationConfig, InformerConfig, InformerForPrediction, PatchTSTConfig, PatchTSTForPrediction, T5Config,
                          T5ForConditionalGeneration, TimeSeriesTransformerConfig, TimeSeriesTransformerForPrediction)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../native/crates/engine/tests/fixtures/runners15")
torch.manual_seed(0)
np.random.seed(0)
expected = {}


def sample_keys(nk, u_part):
    return torch.arange(nk) if u_part >= nk else torch.tensor([i * nk // u_part for i in range(u_part)])


_randint = torch.randint


def det_randint(low, high, size, *a, **k):
    # Informer's ProbSparse key sample, made deterministic the way ModelDive does it.
    return sample_keys(high, size[0])


def save(model, name, extra=None):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d, safe_serialization=True)
    if extra:
        c = json.load(open(os.path.join(d, "config.json")))
        c.update(extra)
        json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=1)
    for f in os.listdir(d):
        if f not in ("config.json", "model.safetensors"):
            os.remove(os.path.join(d, f))


def bump_batchnorm(m):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.3, 0.3)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)


def series(n, channels=1, seed=0, positive=True):
    r = np.random.RandomState(seed)
    t = np.arange(n)
    out = []
    for c in range(channels):
        x = 10 + 3 * np.sin(2 * np.pi * t / (7 + c)) + 0.05 * t + r.randn(n)
        out.append(x if positive else x - 10)
    return np.stack(out, 1).astype(np.float32)  # n × channels


def tolist(x):
    return np.asarray(x, dtype=np.float64).round(7).tolist()


# ------------------------------------------------------------------ PatchTST
for name, kw, ch in [
    ("patchtst_dist", dict(scaling="std", norm_type="batchnorm", pre_norm=True, use_cls_token=False, loss="nll", distribution_output="student_t", positional_encoding_type="sincos"), 2),
    ("patchtst_point", dict(scaling="mean", norm_type="layernorm", pre_norm=False, use_cls_token=True, channel_attention=True, loss="mse", positional_encoding_type="random"), 3),
]:
    cfg = PatchTSTConfig(num_input_channels=ch, context_length=32, patch_length=8, patch_stride=5, prediction_length=6, d_model=16, num_attention_heads=2, num_hidden_layers=2, ffn_dim=24, dropout=0.0, head_dropout=0.0, **kw)
    m = PatchTSTForPrediction(cfg).eval()
    bump_batchnorm(m)
    x = series(40, ch, seed=1)
    with torch.no_grad():
        o = m(past_values=torch.tensor(x[-32:])[None])
    e = {"channels": tolist(x.T), "loc": tolist(o.loc[0, 0]), "scale": tolist(o.scale[0, 0])}
    if kw["loss"] == "mse":
        e["point"] = tolist(o.prediction_outputs[0].T)  # channels × steps
    else:
        e["params"] = [tolist(p[0].T) for p in o.prediction_outputs]  # args × channels × steps
    save(m, name)
    expected[name] = e


# ------------------------------------------------------------------ TST / Informer / Autoformer
def ts_case(name, Cfg, Model, extra_cfg, dist, patch_randint=False, gen=False):
    lags = [1, 2, 3, 5]
    ctx, pred = 8, 4
    cfg = Cfg(prediction_length=pred, context_length=ctx, lags_sequence=lags, distribution_output=dist, num_time_features=2, num_static_categorical_features=1, cardinality=[5], embedding_dimension=[3],
              num_static_real_features=1, d_model=16, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16,
              dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, encoder_layerdrop=0.0, decoder_layerdrop=0.0, num_parallel_samples=4000, **extra_cfg)
    torch.manual_seed(hash(name) % 1000)
    m = Model(cfg).eval()
    bump_batchnorm(m)
    past = ctx + max(lags)
    n = past + pred
    x = series(n, 1, seed=2)[:, 0]
    if dist == "negative_binomial":
        x = np.round(np.abs(x)).astype(np.float32)
    tf = np.random.RandomState(3).uniform(-0.5, 0.5, (n, 2)).astype(np.float32)
    sc, sr = [2], [0.7]
    args = dict(past_values=torch.tensor(x[:past])[None], past_time_features=torch.tensor(tf[:past])[None], past_observed_mask=torch.ones(1, past), static_categorical_features=torch.tensor([sc]),
                static_real_features=torch.tensor([sr]), future_values=torch.tensor(x[past:])[None], future_time_features=torch.tensor(tf[past:])[None])
    if patch_randint:
        torch.randint = det_randint
    with torch.no_grad():
        o = m(**args)
    e = {"channels": [tolist(x[:past])], "future": [tolist(x[past:])], "time_features": tolist(tf), "static_categorical": sc, "static_real": sr,
         "params": [tolist(p[0]) for p in o.params], "loc": float(o.loc.flatten()[0]), "scale": float(o.scale.flatten()[0])}
    if gen:
        torch.manual_seed(0)
        with torch.no_grad():
            g = m.generate(past_values=args["past_values"], past_time_features=args["past_time_features"], future_time_features=args["future_time_features"], past_observed_mask=args["past_observed_mask"],
                           static_categorical_features=args["static_categorical_features"], static_real_features=args["static_real_features"]).sequences[0].numpy()
        e["gen_quantiles"] = {str(q): tolist(np.quantile(g, q, axis=0)) for q in (0.1, 0.5, 0.9)}
    torch.randint = _randint
    save(m, name)
    expected[name] = e


ts_case("tst_studentt", TimeSeriesTransformerConfig, TimeSeriesTransformerForPrediction, {}, "student_t", gen=True)
ts_case("tst_normal", TimeSeriesTransformerConfig, TimeSeriesTransformerForPrediction, {"scaling": "std"}, "normal")
ts_case("informer_prob", InformerConfig, InformerForPrediction, {"attention_type": "prob", "distil": True, "sampling_factor": 1}, "negative_binomial", patch_randint=True)
ts_case("informer_full", InformerConfig, InformerForPrediction, {"attention_type": "full", "distil": False}, "student_t")
ts_case("autoformer", AutoformerConfig, AutoformerForPrediction, {"label_length": 4, "moving_average": 5, "autocorrelation_factor": 2}, "student_t")


# ------------------------------------------------------------------ Chronos
class MeanScaleUniformBins:
    """A port of chronos' tokenizer (chronos/chronos.py, MeanScaleUniformBins)."""

    def __init__(self, low, high, n_tokens, n_special=2, pad=0, eos=1, use_eos=True, context_length=512):
        self.n_tokens, self.n_special, self.pad, self.eos, self.use_eos, self.ctx = n_tokens, n_special, pad, eos, use_eos, context_length
        self.centers = torch.linspace(low, high, n_tokens - n_special - 1)
        self.boundaries = torch.concat((torch.tensor([-1e20], device=self.centers.device), (self.centers[1:] + self.centers[:-1]) / 2, torch.tensor([1e20])))

    def context_input_transform(self, context):
        context = context.to(torch.float32)[..., -self.ctx:]
        mask = ~torch.isnan(context)
        scale = torch.nansum(torch.abs(context) * mask, dim=-1) / torch.nansum(mask, dim=-1)
        scale[~(scale > 0)] = 1.0
        scaled = context / scale.unsqueeze(-1)
        ids = torch.bucketize(scaled, self.boundaries, right=True) + self.n_special
        ids.clamp_(0, self.n_tokens - 1)
        ids[~mask] = self.pad
        if self.use_eos:
            ids = torch.concat((ids, torch.full((ids.shape[0], 1), self.eos)), dim=1)
            mask = torch.concat((mask, torch.ones(mask.shape[0], 1, dtype=torch.bool)), dim=1)
        return ids, mask, scale

    def output_transform(self, samples, scale):
        idx = torch.clamp(samples - self.n_special - 1, min=0, max=len(self.centers) - 1)
        return self.centers[idx] * scale.unsqueeze(-1).unsqueeze(-1)


def chronos_model(vocab, ctx, pred, seed=4):
    torch.manual_seed(seed)
    cfg = T5Config(vocab_size=vocab, d_model=16, d_kv=8, d_ff=32, num_layers=2, num_decoder_layers=2, num_heads=2, feed_forward_proj="relu", dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
                   relative_attention_num_buckets=8, relative_attention_max_distance=16)
    m = T5ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.0)
    return m


def chronos_generate(m, tok, ctx, pred, samples, temperature=1.0, top_k=50, top_p=1.0, seed=0):
    ids, mask, scale = tok.context_input_transform(ctx[None])
    torch.manual_seed(seed)
    with torch.no_grad():
        g = m.generate(input_ids=ids, attention_mask=mask.long(), generation_config=GenerationConfig(min_new_tokens=pred, max_new_tokens=pred, do_sample=True, num_return_sequences=samples, eos_token_id=1, pad_token_id=0,
                                                                                                   temperature=temperature, top_k=top_k, top_p=top_p))
    return tok.output_transform(g[:, 1:][None], scale)[0].numpy(), ids, scale


cc = {"tokenizer_class": "MeanScaleUniformBins", "tokenizer_kwargs": {"low_limit": -15.0, "high_limit": 15.0}, "n_tokens": 256, "n_special_tokens": 2, "pad_token_id": 0, "eos_token_id": 1, "use_eos_token": True,
      "model_type": "seq2seq", "context_length": 48, "prediction_length": 8, "num_samples": 20, "temperature": 1.0, "top_k": 50, "top_p": 1.0}
m = chronos_model(256, 48, 8)
tok = MeanScaleUniformBins(-15.0, 15.0, 256, context_length=48)
x = torch.tensor(series(60, 1, seed=5)[:, 0])
vals, ids, scale = chronos_generate(m, tok, x, 8, 4000)
dec = [0] + [int(v) for v in ids[0, -8:]]
with torch.no_grad():
    logits = m(input_ids=ids, attention_mask=torch.ones_like(ids), decoder_input_ids=torch.tensor([dec])).logits[0].numpy()
save(m, "chronos", {"chronos_config": cc})
expected["chronos"] = {"channels": [tolist(x.numpy())], "ids": ids[0].tolist(), "scale": float(scale[0]), "decoder": dec, "logits": tolist(logits.flatten()),
                       "gen_quantiles": {str(q): tolist(np.quantile(vals, q, axis=0)) for q in (0.1, 0.5, 0.9)}}


# ------------------------------------------------------------------ Chronos-Bolt
class Residual(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.hidden_layer, self.output_layer, self.residual_layer = nn.Linear(i, h), nn.Linear(h, o), nn.Linear(i, o)

    def forward(self, x):
        return self.output_layer(torch.relu(self.hidden_layer(x))) + self.residual_layer(x)


class BoltRef(nn.Module):
    """A port of chronos' ChronosBoltModelForForecasting.forward (no NaN padding) on transformers' T5 stacks."""

    def __init__(self, t5, patch, pred, nq):
        super().__init__()
        d, ff = t5.config.d_model, t5.config.d_ff
        self.t5, self.patch, self.pred, self.nq = t5, patch, pred, nq
        self.input_patch_embedding = Residual(2 * patch, ff, d)
        self.output_patch_embedding = Residual(d, ff, nq * pred)

    def forward(self, ctx, reg_id=1):
        x = ctx[None].float()
        loc = torch.nan_to_num(torch.nanmean(x, dim=-1, keepdim=True), nan=0.0)
        scale = torch.nan_to_num((x - loc).square().nanmean(dim=-1, keepdim=True).sqrt(), nan=1.0)
        scale = torch.where(scale == 0, 1e-5, scale)
        z = (x - loc) / scale
        p = z.unfold(-1, self.patch, self.patch)
        inp = torch.cat([p, torch.ones_like(p)], -1)
        emb = self.input_patch_embedding(inp)
        emb = torch.cat([emb, self.t5.shared(torch.tensor([[reg_id]]))], 1)
        am = torch.ones(1, emb.shape[1])
        h = self.t5.encoder(inputs_embeds=emb, attention_mask=am).last_hidden_state
        dh = self.t5.decoder(input_ids=torch.tensor([[self.t5.config.decoder_start_token_id]]), encoder_hidden_states=h, encoder_attention_mask=am).last_hidden_state
        q = self.output_patch_embedding(dh).view(1, self.nq, self.pred)
        return (q * scale + loc)[0]



torch.manual_seed(6)
bcfg = T5Config(vocab_size=2, d_model=16, d_kv=8, d_ff=32, num_layers=2, num_decoder_layers=2, num_heads=2, feed_forward_proj="relu", dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
                relative_attention_num_buckets=8, relative_attention_max_distance=16)
bt5 = T5ForConditionalGeneration(bcfg).eval()
bolt = BoltRef(bt5, 4, 6, 9).eval()
x = torch.tensor(series(28, 1, seed=7)[:, 0])
with torch.no_grad():
    q = bolt(x[-24:]).numpy()
d = os.path.join(OUT, "bolt")
os.makedirs(d, exist_ok=True)
from safetensors.torch import save_file
sd = {k[3:] if k.startswith("t5.") else k: v.contiguous() for k, v in bolt.state_dict().items() if not k.startswith("t5.lm_head") and "embed_tokens" not in k}
save_file(sd, os.path.join(d, "model.safetensors"))
c = bcfg.to_dict()
c.update({"architectures": ["ChronosBoltModelForForecasting"], "reg_token_id": 1, "chronos_config": {"context_length": 24, "input_patch_size": 4, "input_patch_stride": 4, "prediction_length": 6, "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "use_reg_token": True}})
json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=1, default=str)
expected["bolt"] = {"channels": [tolist(x.numpy())], "quantiles": tolist(q)}

json.dump(expected, open(os.path.join(OUT, "expected.json"), "w"))
total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
print(f"wrote {OUT}: {total / 1024:.0f} KB")
