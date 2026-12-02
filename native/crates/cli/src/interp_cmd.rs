//! `modeldive interp PATH WHAT ARG [key=value ...]`: the interpretability tools (token report
//! and forks, tuned / component lens, contrastive attribution, logit decomposition and its graph,
//! corpus scans, sparse autoencoders, CKA / drift / per-class statistics).

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::interp::{self, Probe as ScanProbe};
use modeldive_engine::model::{Controls, Model, Record, Trace};
use modeldive_engine::sae::{self, Sae};

pub const HELP: &str = "\
  modeldive interp PATH tokens TEXT [k=5]                 Top-k, entropy and surprisal at every position
  modeldive interp PATH fork TEXT at=POS token=ID [max=16] Replace the token after POS with ID and continue
  modeldive interp PATH lens-train CORPUS out=FILE [tokens=2048 ridge=0.01]   Fit a tuned lens
  modeldive interp PATH lens TEXT [tuned=FILE]           Plain vs tuned lens: top token and KL per layer
  modeldive interp PATH lens-logits TEXT tuned=FILE state=I out=FILE.f32   Tuned-lens logits (last position)
  modeldive interp PATH components TEXT layer=L [pos=P]   What each head and the MLP write (component lens)
  modeldive interp PATH dla TEXT [token=ID pos=P]         The logit split per head / MLP (sums to the logit)
  modeldive interp PATH graph TEXT [token=ID top=12 corrupt=TEXT wrong=ID]   Contribution graph (+ patching)
  modeldive interp PATH attrib TEXT a=ID b=ID [steps=8 eps=0.1]   Why A rather than B: per-token attribution
  modeldive interp PATH scan CORPUS probe=resid:L:U|mlp:L:U|head:L:H|sae:DIR:F [top=10 window=64 docs=200]
  modeldive interp PATH sae TEXT sae=DIR [top=5]          Active SAE features per token, reconstruction quality
  modeldive interp PATH sae-train CORPUS out=DIR layer=L [hook=post features=2048 k=32|l1=5 steps=1500 batch=512 tokens=20000 lr=4e-4]
  modeldive interp PATH states TEXT state=I out=FILE.f32  Dump one residual state (tokens × hidden)
  modeldive interp PATH cka CORPUS [other=PATH tokens=256] CKA between layers, or drift against another checkpoint
  modeldive interp PATH classes CORPUS                    Encoders: per-class activation statistics per layer
";

fn opt<T: std::str::FromStr>(args: &[String], key: &str) -> Option<T> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")).and_then(|v| v.parse().ok()))
}

fn text_opt(args: &[String], key: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")).map(String::from))
}

fn need<T: std::str::FromStr>(args: &[String], key: &str) -> Result<T> {
    opt(args, key).ok_or_else(|| Error::new(format!("This needs {key}=…")))
}

fn write_f32(path: &str, v: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

struct Lm {
    model: Model,
    tok: modeldive_engine::Tokenizer,
}

impl Lm {
    fn encode(&self, t: &str) -> Vec<u32> {
        self.tok.with_start(self.tok.encode(t))
    }
    fn piece(&self, id: u32) -> String {
        self.tok.decode(&[id], false)
    }
    fn pairs(&self, v: &[(u32, f32)]) -> Json {
        Json::Array(v.iter().map(|&(id, p)| obj! { "id" => id, "text" => self.piece(id), "p" => p }).collect())
    }
    fn docs(&self, path: &str, limit: usize) -> Result<Vec<Vec<u32>>> {
        Ok(interp::corpus(std::path::Path::new(path), limit)?.into_iter().map(|(t, _)| self.encode(&t)).collect())
    }
}

fn load_lm(path: &str) -> Result<Lm> {
    let source = modeldive_engine::gguf::open(std::path::Path::new(path))?;
    let tok = modeldive_engine::gguf::tokenizer(source.as_ref())?;
    let model = Model::load(source.as_ref(), &|_, _| {})?;
    Ok(Lm { model, tok })
}

pub fn run(args: &[String]) -> Result<Json> {
    let path = args.get(1).ok_or_else(|| Error::new(HELP))?;
    let what = args.get(2).map(String::as_str).ok_or_else(|| Error::new(HELP))?;
    let text = args.get(3).cloned().unwrap_or_default();
    let rest = &args[4.min(args.len())..];
    if modeldive_engine::encoder::supports_path(std::path::Path::new(path)) && matches!(what, "cka" | "classes" | "scan") {
        return encoder(path, what, &text, rest);
    }
    let lm = load_lm(path)?;
    let m = &lm.model;
    let d = m.hidden;
    match what {
        "tokens" => {
            let ids = lm.encode(&text);
            let rows = interp::token_report(m, &ids, &Controls::default(), opt(rest, "k").unwrap_or(5))?;
            Ok(obj! { "tokens" => Json::Array(rows.iter().map(|r| obj! {
                "id" => r.token, "text" => lm.piece(r.token), "p" => r.p.map(Json::from).unwrap_or(Json::Null),
                "surprisal_bits" => r.surprisal.map(Json::from).unwrap_or(Json::Null), "entropy_bits" => r.entropy.map(Json::from).unwrap_or(Json::Null),
                "rank" => r.rank.map(|v| Json::from(v as i64)).unwrap_or(Json::Null),
                "next" => lm.pairs(&r.next), "next_entropy_bits" => r.next_entropy,
            }).collect()) })
        }
        "fork" => {
            let ids = lm.encode(&text);
            let at: usize = need(rest, "at")?;
            let token: u32 = need(rest, "token")?;
            let prefix = &ids[..(at + 1).min(ids.len())];
            let s = modeldive_engine::inspect::Sampling::greedy();
            let out = interp::fork(m, prefix, token, &s, opt(rest, "max").unwrap_or(16), &lm.tok.eos)?;
            Ok(obj! { "ids" => out.clone(), "text" => lm.tok.decode(&out, true), "continuation" => lm.tok.decode(&out[prefix.len()..], true) })
        }
        "lens-train" => {
            let out: String = need(rest, "out")?;
            let docs = lm.docs(&text, 10_000)?;
            let started = std::time::Instant::now();
            let lens = interp::train_tuned_lens(m, &docs, opt(rest, "tokens").unwrap_or(2048), opt(rest, "ridge").unwrap_or(0.01), &|_, _| {})?;
            lens.save(std::path::Path::new(&out))?;
            Ok(obj! { "written" => out, "translators" => lens.translators.len() as i64, "note" => lens.note.clone(), "seconds" => started.elapsed().as_secs_f64() })
        }
        "lens" => {
            let ids = lm.encode(&text);
            let tuned = text_opt(rest, "tuned").map(|p| interp::TunedLens::load(std::path::Path::new(&p))).transpose()?;
            let (plain_kl, tuned_kl) = interp::lens_kl(m, &ids, tuned.as_ref())?;
            let (trace, _) = interp::full_trace(m, &ids, &Controls::default())?;
            let n = ids.len();
            let last = |s: &[f32]| s[(n - 1) * d..n * d].to_vec();
            let rows: Vec<Json> = trace
                .states
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let plain = modeldive_engine::inspect::top_k(&modeldive_engine::model::softmax_vec(&m.logits(&last(s), 1)), 3);
                    let t = tuned.as_ref().map(|l| modeldive_engine::inspect::top_k(&modeldive_engine::model::softmax_vec(&l.logits(m, i, &last(s), 1)), 3));
                    obj! { "state" => i as i64, "plain" => lm.pairs(&plain), "tuned" => t.map(|t| lm.pairs(&t)).unwrap_or(Json::Null),
                           "kl_plain" => plain_kl[i], "kl_tuned" => tuned_kl.get(i).copied().map(Json::from).unwrap_or(Json::Null) }
                })
                .collect();
            Ok(obj! { "states" => Json::Array(rows) })
        }
        "lens-logits" => {
            let ids = lm.encode(&text);
            let lens = interp::TunedLens::load(std::path::Path::new(&need::<String>(rest, "tuned")?))?;
            let i: usize = need(rest, "state")?;
            let (trace, _) = interp::full_trace(m, &ids, &Controls::default())?;
            let n = ids.len();
            let h = &trace.states[i][(n - 1) * d..n * d];
            let logits = lens.logits(m, i, h, 1);
            write_f32(&need::<String>(rest, "out")?, &logits)?;
            Ok(obj! { "vocab" => logits.len() as i64 })
        }
        "components" => {
            let ids = lm.encode(&text);
            let layer: usize = need(rest, "layer")?;
            let pos = opt(rest, "pos").unwrap_or(ids.len() - 1);
            let (trace, _) = interp::full_trace(m, &ids, &Controls::default())?;
            let rows = interp::component_lens(m, &trace, layer, pos, opt(rest, "k").unwrap_or(5));
            Ok(Json::Array(rows.iter().map(|(p, top)| obj! { "part" => p.label(), "top" => lm.pairs(top) }).collect()))
        }
        "dla" => {
            let ids = lm.encode(&text);
            let (trace, logits) = interp::full_trace(m, &ids, &Controls::default())?;
            let pos = opt(rest, "pos").unwrap_or(ids.len() - 1);
            let token = opt(rest, "token").unwrap_or_else(|| modeldive_engine::inspect::argmax(&logits[pos * m.vocab..(pos + 1) * m.vocab]));
            let dec = interp::decompose(m, &ids, &trace, &logits, pos, token);
            Ok(obj! { "token" => token, "text" => lm.piece(token), "logit" => dec.logit, "sum" => dec.sum, "approximate" => dec.approximate,
                      "parts" => Json::Array(dec.parts.iter().map(|(p, v)| obj! { "part" => p.label(), "value" => *v }).collect()) })
        }
        "graph" => {
            let ids = lm.encode(&text);
            let mut g = interp::contribution_graph(m, &ids, &Controls::default(), opt(rest, "token"), opt(rest, "top").unwrap_or(12))?;
            if let (Some(c), Some(wrong)) = (text_opt(rest, "corrupt"), opt::<u32>(rest, "wrong")) {
                g.patching = modeldive_engine::inspect::patching_map(m, &ids, &lm.encode(&c), g.token, wrong, &|_| {})?;
            }
            Ok(obj! { "token" => g.token, "text" => lm.piece(g.token), "logit" => g.logit, "sum" => g.sum,
                "tokens" => Json::Array(ids.iter().map(|&i| Json::from(lm.piece(i))).collect()),
                "nodes" => Json::Array(g.nodes.iter().map(|(p, v)| obj! { "part" => p.label(), "value" => *v }).collect()),
                "edges" => Json::Array(g.edges.iter().map(|(a, b, w)| obj! { "from" => *a as i64, "to" => *b as i64, "weight" => *w }).collect()),
                "patching" => Json::Array(g.patching.into_iter().map(Json::from).collect()) })
        }
        "attrib" => {
            let ids = lm.encode(&text);
            let a: u32 = need(rest, "a")?;
            let b: u32 = need(rest, "b")?;
            let r = interp::contrastive(m, &ids, &Controls::default(), a, b, opt(rest, "steps").unwrap_or(8), opt(rest, "eps").unwrap_or(0.1), &|_| {})?;
            Ok(obj! { "tokens" => Json::Array(ids.iter().map(|&i| Json::from(lm.piece(i))).collect()),
                "metric" => r.metric, "baseline" => r.baseline, "occlusion" => r.occlusion, "grad_input" => r.grad_input,
                "integrated" => r.integrated.clone(), "integrated_sum" => r.integrated.iter().sum::<f32>(), "forwards" => r.forwards as i64, "seconds" => r.seconds, "method" => if r.exact { "backprop" } else { "finite differences" } })
        }
        "scan" => {
            let spec: String = need(rest, "probe")?;
            let docs = lm.docs(&text, opt(rest, "docs").unwrap_or(200))?;
            let wins = interp::windows(&docs, opt(rest, "window").unwrap_or(64));
            let top = opt(rest, "top").unwrap_or(10);
            let started = std::time::Instant::now();
            let best = scan_lm(m, &spec, &wins, top)?;
            Ok(obj! { "windows" => wins.len() as i64, "tokens" => best.tokens as i64, "mean" => best.mean(), "active_fraction" => best.active as f64 / best.tokens.max(1) as f64,
                "seconds" => started.elapsed().as_secs_f64(),
                "examples" => Json::Array(best.examples.iter().map(|e| obj! { "doc" => e.doc as i64, "max" => e.max, "at" => e.at as i64,
                    "text" => lm.tok.decode(&e.tokens, true), "pieces" => Json::Array(e.tokens.iter().map(|&t| Json::from(lm.piece(t))).collect()), "acts" => e.acts.clone() }).collect()) })
        }
        "sae" => {
            let s = Sae::open(std::path::Path::new(&need::<String>(rest, "sae")?))?;
            let ids = lm.encode(&text);
            let mut trace = Trace::default();
            m.forward(&ids, &mut m.new_cache(), &Controls::default(), s.hook.record(), &mut trace)?;
            let x = s.hook.read(&trace).ok_or_else(|| Error::new("The model has no such hook point."))?;
            if s.d_in != d {
                return Err(Error::new(format!("The SAE reads {} values; this model's stream has {d}.", s.d_in)));
            }
            let n = ids.len();
            let f = s.encode(&x, n);
            let recon = s.decode(&f, n);
            let (mse, l0, ev) = sae::quality(&s, &x, n);
            let top = opt(rest, "top").unwrap_or(5);
            let per: Vec<Json> = (0..n)
                .map(|i| {
                    let row = &f[i * s.d_sae..(i + 1) * s.d_sae];
                    let best = modeldive_engine::inspect::top_k(row, top);
                    obj! { "text" => lm.piece(ids[i]), "features" => Json::Array(best.into_iter().filter(|(_, v)| *v > 0.0).map(|(k, v)| obj! { "feature" => k, "act" => v }).collect()) }
                })
                .collect();
            if let Some(out) = text_opt(rest, "out") {
                write_f32(&format!("{out}.x.f32"), &x)?;
                write_f32(&format!("{out}.f.f32"), &f)?;
                write_f32(&format!("{out}.r.f32"), &recon)?;
            }
            Ok(obj! { "hook" => s.hook.name(), "d_sae" => s.d_sae as i64, "activation" => format!("{:?}", s.activation), "mse" => mse, "l0" => l0, "explained_variance" => ev, "tokens" => Json::Array(per) })
        }
        "sae-train" => {
            let out: String = need(rest, "out")?;
            let layer: usize = need(rest, "layer")?;
            let hook = match text_opt(rest, "hook").as_deref() {
                Some("pre") => sae::Hook::ResidPre(layer),
                Some("mlp") => sae::Hook::MlpOut(layer),
                _ => sae::Hook::ResidPost(layer),
            };
            let docs = lm.docs(&text, 100_000)?;
            let limit: usize = opt(rest, "tokens").unwrap_or(20_000);
            let started = std::time::Instant::now();
            let x = sae::collect(m, &docs, hook, limit, opt(rest, "skip").unwrap_or(1), &|_| {})?;
            let n = x.len() / d;
            let collect_s = started.elapsed().as_secs_f64();
            let mut cfg = sae::TrainConfig { d_sae: opt(rest, "features").unwrap_or(2048), steps: opt(rest, "steps").unwrap_or(1500), batch: opt(rest, "batch").unwrap_or(512), lr: opt(rest, "lr").unwrap_or(4e-4), ..Default::default() };
            if let Some(l1) = opt::<f32>(rest, "l1") {
                cfg.activation = sae::Activation::Relu;
                cfg.l1 = l1;
            } else {
                cfg.activation = sae::Activation::TopK(opt(rest, "k").unwrap_or(32));
            }
            // Hold out every tenth activation for evaluation.
            let (mut train, mut held) = (Vec::new(), Vec::new());
            for (i, row) in x.chunks(d).enumerate() {
                if i % 10 == 9 { held.extend_from_slice(row) } else { train.extend_from_slice(row) }
            }
            let (s, points) = sae::train(&train, train.len() / d, d, hook, &cfg, |_| true)?;
            let (mse, l0, ev) = sae::quality(&s, &held, held.len() / d);
            // Dead on the held-out set: features that never fire.
            let f = s.encode(&held, held.len() / d);
            let mut fired = vec![false; s.d_sae];
            for row in f.chunks(s.d_sae) {
                for (k, v) in row.iter().enumerate() {
                    if *v > 0.0 {
                        fired[k] = true;
                    }
                }
            }
            let dead = fired.iter().filter(|v| !**v).count();
            let curves = Json::Array(points.iter().map(|p| obj! { "step" => p.step as i64, "mse" => p.mse, "l0" => p.l0, "explained" => p.explained, "dead" => p.dead, "resampled" => p.resampled as i64 }).collect());
            s.save(std::path::Path::new(&out), obj! { "tokens" => n as i64, "steps" => cfg.steps as i64, "curves" => curves.clone() })?;
            Ok(obj! { "written" => out, "tokens" => n as i64, "held_out" => (held.len() / d) as i64, "collect_seconds" => collect_s, "seconds" => started.elapsed().as_secs_f64(),
                "held_out_mse" => mse, "held_out_l0" => l0, "held_out_explained_variance" => ev, "dead_on_held_out" => dead as i64, "d_sae" => s.d_sae as i64,
                "curves_last" => points.last().map(|p| obj! { "step" => p.step as i64, "mse" => p.mse, "l0" => p.l0, "explained" => p.explained, "dead" => p.dead }).unwrap_or(Json::Null) })
        }
        "states" => {
            let ids = lm.encode(&text);
            let i: usize = need(rest, "state")?;
            let mut trace = Trace::default();
            m.forward(&ids, &mut m.new_cache(), &Controls::default(), Record { states: true, ..Default::default() }, &mut trace)?;
            write_f32(&need::<String>(rest, "out")?, &trace.states[i])?;
            Ok(obj! { "tokens" => ids.len() as i64, "hidden" => d as i64 })
        }
        "cka" => {
            let docs = lm.docs(&text, 400)?;
            let limit = opt(rest, "tokens").unwrap_or(256);
            let a = interp::collect_states(m, &docs, limit, &|_| {})?;
            let n = a[0].len() / d;
            match text_opt(rest, "other") {
                Some(other) => {
                    let o = load_lm(&other)?;
                    if o.model.hidden != d || o.model.layers() != m.layers() {
                        return Err(Error::new("Drift needs two checkpoints of the same shape."));
                    }
                    let b = interp::collect_states(&o.model, &docs, limit, &|_| {})?;
                    let dr = interp::drift(&a, &b, d, n);
                    Ok(obj! { "tokens" => n as i64, "drift" => Json::Array(dr.iter().map(|(c, cos, dn)| obj! { "cka" => *c, "cosine" => *cos, "norm_change" => *dn }).collect()) })
                }
                None => {
                    let mat = interp::cka_matrix(&a, d, &a, d, n);
                    Ok(obj! { "tokens" => n as i64, "states" => a.len() as i64, "cka" => mat })
                }
            }
        }
        _ => Err(Error::new(HELP)),
    }
}

fn scan_lm(m: &Model, spec: &str, wins: &[(usize, Vec<u32>)], top: usize) -> Result<interp::TopExamples> {
    let parts: Vec<&str> = spec.split(':').collect();
    let num = |i: usize| -> Result<usize> { parts.get(i).and_then(|v| v.parse().ok()).ok_or_else(|| Error::new("probe=KIND:LAYER:INDEX")) };
    if parts[0] == "sae" {
        let f: usize = parts.last().and_then(|v| v.parse().ok()).ok_or_else(|| Error::new("probe=sae:DIR:FEATURE"))?;
        let dir = parts[1..parts.len() - 1].join(":");
        let s = Sae::open(std::path::Path::new(&dir))?;
        let measure = |t: &Trace, n: usize| -> Vec<f32> {
            let x = s.hook.read(t).unwrap_or_default();
            let feats = s.encode(&x, n);
            (0..n).map(|i| feats[i * s.d_sae + f.min(s.d_sae - 1)]).collect()
        };
        return interp::scan(m, wins, s.hook.record(), &measure, top, |_, _| true);
    }
    let probe = match parts[0] {
        "resid" => ScanProbe::Resid(Some(num(1)?), num(2)?),
        "mlp" => ScanProbe::Mlp(num(1)?, num(2)?),
        "head" => ScanProbe::Head(num(1)?, num(2)?),
        _ => return Err(Error::new("probe=resid:L:U | mlp:L:U | head:L:H | sae:DIR:F")),
    };
    let measure = |t: &Trace, n: usize| probe.measure(m, t, n);
    interp::scan(m, wins, probe.record(), &measure, top, |_, _| true)
}

/// Encoders (BERT family): CKA between layers, per-class statistics, residual scans.
fn encoder(path: &str, what: &str, corpus: &str, rest: &[String]) -> Result<Json> {
    let enc = modeldive_engine::encoder::open(std::path::Path::new(path))?;
    let texts = interp::corpus(std::path::Path::new(corpus), opt(rest, "docs").unwrap_or(200))?;
    let d = enc.hidden;
    match what {
        "cka" => {
            // Mean-pooled states, one row per text.
            let mut states: Vec<Vec<f32>> = Vec::new();
            for (t, _) in &texts {
                let p = enc.forward(t, None, true)?;
                let n = p.encoding.ids.len();
                if states.is_empty() {
                    states = vec![Vec::new(); p.states.len()];
                }
                for (dst, s) in states.iter_mut().zip(&p.states) {
                    let mut mean = vec![0f32; d];
                    for row in s.chunks(d).take(n) {
                        mean.iter_mut().zip(row).for_each(|(a, b)| *a += b / n as f32);
                    }
                    dst.extend(mean);
                }
            }
            let n = texts.len();
            Ok(obj! { "examples" => n as i64, "states" => states.len() as i64, "cka" => interp::cka_matrix(&states, d, &states, d, n) })
        }
        "classes" => {
            let stats = interp::class_stats(&enc, &texts)?;
            Ok(stats)
        }
        _ => {
            let spec: String = need(rest, "probe")?;
            let parts: Vec<usize> = spec.split(':').skip(1).filter_map(|v| v.parse().ok()).collect();
            let (layer, unit) = (parts.first().copied().unwrap_or(0), parts.get(1).copied().unwrap_or(0).min(d - 1));
            let mut best = interp::TopExamples::new(opt(rest, "top").unwrap_or(10));
            for (i, (t, _)) in texts.iter().enumerate() {
                let p = enc.forward(t, None, true)?;
                let s = &p.states[(layer + 1).min(p.states.len() - 1)];
                let n = p.encoding.ids.len();
                best.offer(i, &p.encoding.ids, &(0..n).map(|k| s[k * d + unit]).collect::<Vec<f32>>(), 16);
            }
            Ok(obj! { "examples" => Json::Array(best.examples.iter().map(|e| obj! { "doc" => e.doc as i64, "max" => e.max, "pieces" => Json::Array(e.tokens.iter().map(|&t| Json::from(enc.tokenizer.display(t))).collect()), "acts" => e.acts.clone() }).collect()) })
        }
    }
}
