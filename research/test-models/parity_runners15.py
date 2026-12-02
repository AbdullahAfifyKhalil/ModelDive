"""Parity for runners round 15: time-series forecasters.

    .venv/bin/python parity_runners15.py [--real]

Fixtures: `cargo test -p modeldive-engine --test ts_runners15` (tiny random PatchTST ×2, TST ×2,
Informer ×2, Autoformer, Chronos, Chronos-Bolt; see make_runners15.py).

--real: the checkpoints in native/.work/runners15/models on real series fetched from the HF
datasets-server (autogluon/chronos_datasets monash_tourism_monthly, m4_hourly; autogluon/
fev_datasets ETT_1H):
- Chronos t5-tiny / t5-mini: token ids and scale (chronos' tokenizer, ported), forced-decoder
  logits per step vs transformers T5, and quantiles of 1000 sampled paths vs transformers
  `generate` (within 10% of the 10–90 spread),
- Chronos-Bolt tiny: quantiles vs a port of ChronosBoltModelForForecasting.forward,
- TST / Informer / Autoformer tourism-monthly: teacher-forced distribution parameters (Informer
  with torch.randint replaced by ModelDive's deterministic key choice),
- granite PatchTST (ETTh1, 7 channels): point forecasts of every channel.
"""
import json, os, subprocess, sys, tempfile, time, urllib.request, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
MODELS = os.path.join(NATIVE, ".work/runners15/models")
SCRATCH = os.path.join(NATIVE, ".work/runners15")
ENV = {**os.environ, "MODELDIVE_SETTINGS_DIR": os.path.join(SCRATCH, "settings"), "PATH": os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin:") + os.environ["PATH"]}
ok = True

r = subprocess.run(["cargo", "test", "--release", "-q", "-p", "modeldive-engine", "--test", "ts_runners15"], cwd=NATIVE, capture_output=True, text=True, env=ENV)
print("fixtures (PatchTST, TST, Informer, Autoformer, Chronos, Bolt on tiny random models):", "ok" if r.returncode == 0 else "FAIL\n" + r.stdout[-2000:] + r.stderr[-2000:])
ok &= r.returncode == 0


def rows(dataset, config, n=1, offset=0):
    url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split=train&offset={offset}&length={n}"
    for attempt in range(4):
        try:
            return [r["row"] for r in json.load(urllib.request.urlopen(url, timeout=60))["rows"]]
        except Exception as e:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"datasets-server: {dataset}/{config} unreachable")


def ours(model, payload, *args):
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=SCRATCH, delete=False) as f:
        json.dump(payload, f)
    out = subprocess.run([BIN, "forecast", os.path.join(MODELS, model), f.name, *args], capture_output=True, text=True, env=ENV)
    os.remove(f.name)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:])
    return json.loads(out.stdout)


def report(name, diff, tol, extra=""):
    global ok
    good = diff <= tol
    ok &= good
    print(f"{name:52s} max|Δ| {diff:.2e} (tol {tol:.0e}) {extra} {'ok' if good else 'FAIL'}")


if "--real" in sys.argv:
    import numpy as np
    import torch
    sys.path.insert(0, HERE)
    from transformers import AutoformerForPrediction, GenerationConfig, InformerForPrediction, PatchTSTForPrediction, T5ForConditionalGeneration, TimeSeriesTransformerForPrediction
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", os.path.join(HERE, "make_runners15.py"))
    # The tokenizer / Bolt ports live in make_runners15.py; load only their definitions.
    src = open(os.path.join(HERE, "make_runners15.py")).read()
    ns = {}
    defs = src[src.index("class MeanScaleUniformBins"):src.index("def chronos_model")] + src[src.index("class Residual"):src.index("torch.manual_seed(6)")]
    exec("import torch\nfrom torch import nn\n" + defs, ns)
    MSUB, Residual, BoltRef = ns["MeanScaleUniformBins"], ns["Residual"], ns["BoltRef"]

    tourism = [np.array(r["target"], dtype=np.float32) for r in rows("autogluon/chronos_datasets", "monash_tourism_monthly", 3)]
    m4 = [np.array(r["target"], dtype=np.float32) for r in rows("autogluon/chronos_datasets", "m4_hourly", 2)]
    ett = rows("autogluon/fev_datasets", "ETT_1H", 1)[0]
    ett_cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    ettm = np.stack([np.array(ett[c][:2000], dtype=np.float32) for c in ett_cols], 1)

    # ---------------- Chronos
    for name in ["amazon_chronos-t5-tiny", "amazon_chronos-t5-mini"]:
        d = os.path.join(MODELS, name)
        if not os.path.isdir(d):
            continue
        cc = json.load(open(os.path.join(d, "config.json")))["chronos_config"]
        tok = MSUB(cc["tokenizer_kwargs"]["low_limit"], cc["tokenizer_kwargs"]["high_limit"], cc["n_tokens"], cc["n_special_tokens"], context_length=cc["context_length"])
        m = T5ForConditionalGeneration.from_pretrained(d).eval()
        for si, x in enumerate([m4[0][:600], tourism[0][:150]]):
            ids, mask, scale = tok.context_input_transform(torch.tensor(x)[None])
            o = ours(name, {"channels": [x.tolist()]}, "mode=tokens")
            same = o["ids"] == ids[0].tolist() and abs(o["scale"] - float(scale[0])) <= 1e-6 * float(scale[0])
            ok &= same
            print(f"{name} series {si}: tokens {'identical' if same else 'DIFFER'} ({len(o['ids'])} ids, scale {o['scale']:.4f})")
            dec = [0] + ids[0, -17:-1].tolist()
            with torch.no_grad():
                ref = m(input_ids=ids, attention_mask=mask.long(), decoder_input_ids=torch.tensor([dec])).logits[0].numpy().flatten()
            got = np.array(ours(name, {"channels": [x.tolist()], "decoder": dec}, "mode=logits")["logits"])
            report(f"{name} s{si} logits ({len(dec)} steps)", float(np.abs(got - ref).max()), 1e-4 * float(np.abs(ref).max()), f"[max |logit| {np.abs(ref).max():.1f}]")
            S, P = 1000, 24

            def ref_paths(seed):
                torch.manual_seed(seed)
                with torch.no_grad():
                    g = m.generate(input_ids=ids, attention_mask=mask.long(), generation_config=GenerationConfig(min_new_tokens=P, max_new_tokens=P, do_sample=True, num_return_sequences=S, eos_token_id=1, pad_token_id=0, top_k=50, top_p=1.0, temperature=1.0))
                return tok.output_transform(g[:, 1:][None], scale)[0].numpy()

            refv, refw = ref_paths(0), ref_paths(1)
            o = ours(name, {"channels": [x.tolist()]}, f"h={P}", f"samples={S}", "seed=5")
            spread = np.quantile(refv, 0.9, 0) - np.quantile(refv, 0.1, 0)
            worst, floor = 0.0, 0.0
            for q in ("0.1", "0.5", "0.9"):
                rq = np.quantile(refv, float(q), 0)
                worst = max(worst, float((np.abs(np.array(o["quantiles"][q]) - rq) / np.maximum(spread, 1e-6)).max()))
                floor = max(floor, float((np.abs(np.quantile(refw, float(q), 0) - rq) / np.maximum(spread, 1e-6)).max()))
            # Sampling noise: two transformers runs with different seeds differ by `floor`.
            report(f"{name} s{si} sampled quantiles (1000 paths, ÷ 10–90 spread)", worst, max(1.5 * floor, 0.05), f"[two transformers seeds differ by {floor:.3f}]")

    # ---------------- Chronos-Bolt
    d = os.path.join(MODELS, "amazon_chronos-bolt-tiny")
    if os.path.isdir(d):
        from safetensors.torch import load_file
        c = json.load(open(os.path.join(d, "config.json")))
        from transformers import T5Config
        t5 = T5ForConditionalGeneration(T5Config(**{k: v for k, v in c.items() if k not in ("chronos_config", "architectures")})).eval()
        cc = c["chronos_config"]
        b = BoltRef(t5, cc["input_patch_size"], cc["prediction_length"], len(cc["quantiles"])).eval()
        sd = load_file(os.path.join(d, "model.safetensors"))
        b.load_state_dict({("t5." + k if not k.startswith(("input_patch", "output_patch")) else k): v for k, v in sd.items()}, strict=False)
        b.t5.encoder.embed_tokens = b.t5.shared
        b.t5.decoder.embed_tokens = b.t5.shared
        for si, x in enumerate([m4[1][:512], tourism[1][:160]]):
            with torch.no_grad():
                ref = b(torch.tensor(x)).numpy()
            got = np.array(ours("amazon_chronos-bolt-tiny", {"channels": [x.tolist()]}, "mode=forced")["quantiles"])
            report(f"chronos-bolt-tiny s{si} quantiles (9 × 64)", float(np.abs(got - ref).max()), 1e-4 * max(1.0, float(np.abs(ref).max())), f"[|q| ≤ {np.abs(ref).max():.0f}]")

    # ---------------- TST / Informer / Autoformer (tourism monthly)
    _randint = torch.randint

    def det_randint(low, high, size, *a, **k):
        nk, u = high, size[0]
        return torch.arange(nk) if u >= nk else torch.tensor([i * nk // u for i in range(u)])

    for name, Model in [("huggingface_time-series-transformer-tourism-monthly", TimeSeriesTransformerForPrediction), ("huggingface_informer-tourism-monthly", InformerForPrediction), ("huggingface_autoformer-tourism-monthly", AutoformerForPrediction)]:
        d = os.path.join(MODELS, name)
        m = Model.from_pretrained(d).eval()
        cfg = m.config
        past = cfg.context_length + max(cfg.lags_sequence)
        for si, x in enumerate(tourism):
            n = past + cfg.prediction_length
            x = x[:n]
            # GluonTS monthly features: month-of-year, then age log10(2 + t).
            month = (np.arange(n) % 12) / 11.0 - 0.5
            age = np.log10(2.0 + np.arange(n))
            tf = np.stack([month, age], 1).astype(np.float32)
            args = dict(past_values=torch.tensor(x[:past])[None], past_time_features=torch.tensor(tf[:past])[None], past_observed_mask=torch.ones(1, past), static_categorical_features=torch.tensor([[si]]),
                        static_real_features=torch.zeros(1, cfg.num_static_real_features) if cfg.num_static_real_features else None, future_values=torch.tensor(x[past:])[None], future_time_features=torch.tensor(tf[past:])[None])
            torch.randint = det_randint
            with torch.no_grad():
                o = m(**args)
            torch.randint = _randint
            ref = np.stack([p[0].numpy() for p in o.params])
            got = ours(name, {"channels": [x[:past].tolist()], "future": [x[past:].tolist()], "time_features": tf.tolist(), "static_categorical": [si], "static_real": [0.0] * cfg.num_static_real_features}, "mode=forced")
            gp = np.array([p[:len(ref)] for p in got["params"]]).T
            report(f"{name.split('_')[1]} s{si} teacher-forced params", float(np.abs(gp - ref).max()), 1e-4 * max(1.0, float(np.abs(ref).max())))

    # ---------------- granite PatchTST (ETTh1)
    d = os.path.join(MODELS, "ibm-granite_granite-timeseries-patchtst")
    if os.path.isdir(d):
        m = PatchTSTForPrediction.from_pretrained(d).eval()
        ctx = m.config.context_length
        x = ettm[-ctx - 100:-100]
        with torch.no_grad():
            ref = m(past_values=torch.tensor(x)[None]).prediction_outputs[0].numpy()  # steps × channels
        worst = 0.0
        for ch in range(7):
            got = np.array(ours("ibm-granite_granite-timeseries-patchtst", {"channels": x.T.tolist()}, "mode=forced", f"channel={ch}")["point"])
            worst = max(worst, float(np.abs(got - ref[:, ch]).max() / max(1.0, np.abs(ref[:, ch]).max())))
        report("granite PatchTST ETTh1 point forecasts (7 channels × 96)", worst, 1e-4, "(relative)")

print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
