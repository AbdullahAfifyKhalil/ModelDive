//! ESM-style protein language model runner (ROADMAP 6v): HF `EsmForMaskedLM` / `EsmModel`
//! checkpoints (ESM-2 layout: pre-LayerNorm blocks, rotary positions, token-dropout scaling,
//! tied LM head, attention-based contact head) read from safetensors through the core reader.
//!
//! Bio-specific outputs: masked-LM logits, per-layer/per-head attention, the contact map from the
//! model's own logistic contact head (symmetrise + APC over all heads), per-residue embeddings and
//! a masked-marginal mutation-effect scan (log p(mut) − log p(wt) with the site masked).

use modeldive_core::{Json, Source};
use std::path::Path;

pub struct Esm {
    pub vocab: Vec<String>,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub eps: f32,
    pub mask_id: usize,
    pub token_dropout: bool,
    theta: f32,
    emb: Vec<f32>,
    blocks: Vec<Block>,
    ln_after: (Vec<f32>, Vec<f32>),
    lm: Option<Lm>,
    contact: Option<(Vec<f32>, f32)>,
}

struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    o: usize,
    i: usize,
}

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln2: (Vec<f32>, Vec<f32>),
    up: Lin,
    down: Lin,
}

struct Lm {
    dense: Lin,
    ln: (Vec<f32>, Vec<f32>),
    bias: Vec<f32>,
}

/// Everything one forward pass produces.
pub struct EsmOut {
    pub tokens: Vec<usize>,
    /// (tokens × vocab) logits, empty without an LM head.
    pub logits: Vec<Vec<f32>>,
    /// Final hidden states (tokens × hidden).
    pub hidden: Vec<Vec<f32>>,
    /// attn[layer][head][i][j].
    pub attn: Vec<Vec<Vec<Vec<f32>>>>,
}

fn read(src: &dyn Source, name: &str) -> Result<Vec<f32>, String> {
    let info = src.info(name).map_err(|e| e.to_string())?;
    src.read_range(name, 0, info.numel()).map_err(|e| e.to_string())
}

fn find(src: &dyn Source, names: &[String]) -> Option<String> {
    names.iter().find(|n| src.tensors().iter().any(|t| &t.name == *n)).cloned()
}

fn ln_pair(src: &dyn Source, p: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
    let w = find(src, &[format!("{p}.weight"), format!("{p}.gamma")]).ok_or(format!("missing {p}.weight"))?;
    let b = find(src, &[format!("{p}.bias"), format!("{p}.beta")]).ok_or(format!("missing {p}.bias"))?;
    Ok((read(src, &w)?, read(src, &b)?))
}

fn lin(src: &dyn Source, p: &str) -> Result<Lin, String> {
    let wn = format!("{p}.weight");
    let info = src.info(&wn).map_err(|e| e.to_string())?;
    let (o, i) = (info.shape[0] as usize, info.shape.get(1).copied().unwrap_or(1) as usize);
    let b = if src.tensors().iter().any(|t| t.name == format!("{p}.bias")) { read(src, &format!("{p}.bias"))? } else { vec![0.0; o] };
    Ok(Lin { w: read(src, &wn)?, b, o, i })
}

impl Lin {
    fn f(&self, x: &[f32]) -> Vec<f32> {
        (0..self.o).map(|r| self.b[r] + self.w[r * self.i..(r + 1) * self.i].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect()
    }
}

fn layer_norm(x: &[f32], p: &(Vec<f32>, Vec<f32>), eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let m = x.iter().sum::<f32>() / n;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / n;
    let s = 1.0 / (v + eps).sqrt();
    x.iter().enumerate().map(|(i, a)| (a - m) * s * p.0[i] + p.1[i]).collect()
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

fn erf(x: f32) -> f32 {
    // Abramowitz–Stegun 7.1.26 is too coarse for logits checks; use a series/continued blend in f64.
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = 1.0 - t * (-x * x - 1.265_512_23 + t * (1.000_023_68 + t * (0.374_091_96 + t * (0.096_784_18 + t * (-0.186_288_06 + t * (0.278_868_07 + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))))).exp();
    (if x >= 0.0 { y } else { -y }) as f32
}

impl Esm {
    /// Open a folder (or a `.safetensors` file inside one) holding an ESM checkpoint.
    pub fn open(path: &Path) -> Result<Esm, String> {
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or(Path::new(".")).to_path_buf() };
        let cfg = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let cfg = Json::parse(&cfg).map_err(|e| format!("config.json: {e}"))?;
        let mt = cfg.get("model_type").and_then(Json::as_str).unwrap_or("");
        if mt != "esm" {
            return Err(format!("not an ESM model (model_type '{mt}')"));
        }
        if cfg.get("is_folding_model").and_then(Json::as_bool).unwrap_or(false) {
            return Err("ESMFold (folding trunk) is not supported; only the ESM language model".into());
        }
        if cfg.get("position_embedding_type").and_then(Json::as_str).unwrap_or("absolute") != "rotary" {
            return Err("only rotary ESM (ESM-2 style) is supported; ESM-1b absolute positions are a gap".into());
        }
        let g = |k: &str, d: f64| cfg.get(k).and_then(Json::as_f64).unwrap_or(d);
        let st = if path.is_file() { path.to_path_buf() } else { dir.join("model.safetensors") };
        let src = modeldive_core::open(&st).map_err(|e| e.to_string())?;
        let src = src.as_ref();
        let pre = if src.tensors().iter().any(|t| t.name.starts_with("esm.")) { "esm." } else { "" };
        let layers = g("num_hidden_layers", 0.0) as usize;
        let mut blocks = Vec::new();
        for l in 0..layers {
            let p = format!("{pre}encoder.layer.{l}");
            blocks.push(Block {
                ln1: ln_pair(src, &format!("{p}.attention.LayerNorm"))?,
                q: lin(src, &format!("{p}.attention.self.query"))?,
                k: lin(src, &format!("{p}.attention.self.key"))?,
                v: lin(src, &format!("{p}.attention.self.value"))?,
                o: lin(src, &format!("{p}.attention.output.dense"))?,
                ln2: ln_pair(src, &format!("{p}.LayerNorm"))?,
                up: lin(src, &format!("{p}.intermediate.dense"))?,
                down: lin(src, &format!("{p}.output.dense"))?,
            });
        }
        let emb = read(src, &format!("{pre}embeddings.word_embeddings.weight"))?;
        let lm = if src.tensors().iter().any(|t| t.name == "lm_head.dense.weight") {
            Some(Lm { dense: lin(src, "lm_head.dense")?, ln: ln_pair(src, "lm_head.layer_norm")?, bias: read(src, "lm_head.bias")? })
        } else {
            None
        };
        let contact = if src.tensors().iter().any(|t| t.name == format!("{pre}contact_head.regression.weight")) {
            Some((read(src, &format!("{pre}contact_head.regression.weight"))?, read(src, &format!("{pre}contact_head.regression.bias"))?.first().copied().unwrap_or(0.0)))
        } else {
            None
        };
        let vocab: Vec<String> = std::fs::read_to_string(dir.join("vocab.txt")).map(|s| s.lines().map(String::from).collect()).unwrap_or_else(|_| DEFAULT_VOCAB.split(' ').map(String::from).collect());
        Ok(Esm {
            mask_id: g("mask_token_id", 32.0) as usize,
            token_dropout: cfg.get("token_dropout").and_then(Json::as_bool).unwrap_or(false),
            hidden: g("hidden_size", 0.0) as usize,
            heads: g("num_attention_heads", 1.0) as usize,
            layers,
            eps: g("layer_norm_eps", 1e-5) as f32,
            theta: g("rope_theta", 10000.0) as f32,
            vocab,
            emb,
            blocks,
            ln_after: ln_pair(src, &format!("{pre}encoder.emb_layer_norm_after"))?,
            lm,
            contact,
        })
    }

    fn id(&self, t: &str) -> usize {
        self.vocab.iter().position(|v| v == t).unwrap_or_else(|| self.vocab.iter().position(|v| v == "<unk>").unwrap_or(3))
    }

    /// `<cls>` + one token per residue + `<eos>`.
    pub fn encode(&self, seq: &str) -> Vec<usize> {
        let mut v = vec![self.id("<cls>")];
        v.extend(seq.chars().map(|c| self.id(&c.to_ascii_uppercase().to_string())));
        v.push(self.id("<eos>"));
        v
    }

    pub fn forward(&self, ids: &[usize]) -> EsmOut {
        let (h, nh, n) = (self.hidden, self.heads, ids.len());
        let dh = h / nh;
        let nmask = ids.iter().filter(|&&i| i == self.mask_id).count() as f32;
        let scale = if self.token_dropout { (1.0 - 0.15 * 0.8) / (1.0 - nmask / n as f32) } else { 1.0 };
        let mut x: Vec<Vec<f32>> = ids.iter().map(|&i| if self.token_dropout && i == self.mask_id { vec![0.0; h] } else { self.emb[i * h..(i + 1) * h].iter().map(|v| v * scale).collect() }).collect();
        let inv: Vec<f32> = (0..dh / 2).map(|k| 1.0 / self.theta.powf(2.0 * k as f32 / dh as f32)).collect();
        let rope = |v: &mut [f32], pos: usize| {
            for hd in 0..nh {
                let s = &mut v[hd * dh..(hd + 1) * dh];
                let half = dh / 2;
                for k in 0..half {
                    let a = pos as f32 * inv[k];
                    let (c, sn) = (a.cos(), a.sin());
                    let (x1, x2) = (s[k], s[k + half]);
                    s[k] = x1 * c - x2 * sn;
                    s[k + half] = x2 * c + x1 * sn;
                }
            }
        };
        let mut attn_all = Vec::new();
        for b in &self.blocks {
            let ln: Vec<Vec<f32>> = x.iter().map(|r| layer_norm(r, &b.ln1, self.eps)).collect();
            let sc = 1.0 / (dh as f32).sqrt();
            let q: Vec<Vec<f32>> = ln.iter().enumerate().map(|(p, r)| { let mut v: Vec<f32> = b.q.f(r).into_iter().map(|a| a * sc).collect(); rope(&mut v, p); v }).collect();
            let k: Vec<Vec<f32>> = ln.iter().enumerate().map(|(p, r)| { let mut v = b.k.f(r); rope(&mut v, p); v }).collect();
            let v: Vec<Vec<f32>> = ln.iter().map(|r| b.v.f(r)).collect();
            let mut ctx = vec![vec![0.0f32; h]; n];
            let mut att = Vec::new();
            for hd in 0..nh {
                let r = hd * dh..(hd + 1) * dh;
                let mut a = vec![vec![0.0f32; n]; n];
                for i in 0..n {
                    let s: Vec<f32> = (0..n).map(|j| q[i][r.clone()].iter().zip(&k[j][r.clone()]).map(|(x, y)| x * y).sum()).collect();
                    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = s.iter().map(|z| (z - m).exp()).collect();
                    let z: f32 = e.iter().sum();
                    for j in 0..n {
                        a[i][j] = e[j] / z;
                        for d in r.clone() {
                            ctx[i][d] += a[i][j] * v[j][d];
                        }
                    }
                }
                att.push(a);
            }
            attn_all.push(att);
            for i in 0..n {
                let o = b.o.f(&ctx[i]);
                for d in 0..h {
                    x[i][d] += o[d];
                }
                let l2 = layer_norm(&x[i], &b.ln2, self.eps);
                let up: Vec<f32> = b.up.f(&l2).into_iter().map(gelu).collect();
                let dn = b.down.f(&up);
                for d in 0..h {
                    x[i][d] += dn[d];
                }
            }
        }
        let hidden: Vec<Vec<f32>> = x.iter().map(|r| layer_norm(r, &self.ln_after, self.eps)).collect();
        let logits = match &self.lm {
            Some(lm) => hidden
                .iter()
                .map(|r| {
                    let y: Vec<f32> = lm.dense.f(r).into_iter().map(gelu).collect();
                    let y = layer_norm(&y, &lm.ln, self.eps);
                    (0..lm.bias.len()).map(|t| lm.bias[t] + self.emb[t * h..(t + 1) * h].iter().zip(&y).map(|(a, b)| a * b).sum::<f32>()).collect()
                })
                .collect(),
            None => Vec::new(),
        };
        EsmOut { tokens: ids.to_vec(), logits, hidden, attn: attn_all }
    }

    /// Residue–residue contact probabilities (L × L, without `<cls>`/`<eos>`) from the model's
    /// contact head; without one, the APC-corrected mean attention map (unnormalised).
    pub fn contacts(&self, out: &EsmOut) -> Vec<Vec<f32>> {
        let n = out.tokens.len();
        let l = n.saturating_sub(2);
        let mut feats: Vec<Vec<Vec<f32>>> = Vec::new();
        for layer in &out.attn {
            for a in layer {
                let mut s = vec![vec![0.0f32; l]; l];
                for i in 0..l {
                    for j in 0..l {
                        s[i][j] = a[i + 1][j + 1] + a[j + 1][i + 1];
                    }
                }
                let rs: Vec<f32> = s.iter().map(|r| r.iter().sum()).collect();
                let tot: f32 = rs.iter().sum();
                for i in 0..l {
                    for j in 0..l {
                        s[i][j] -= rs[i] * rs[j] / tot;
                    }
                }
                feats.push(s);
            }
        }
        let mut c = vec![vec![0.0f32; l]; l];
        for i in 0..l {
            for j in 0..l {
                c[i][j] = match &self.contact {
                    Some((w, b)) => {
                        let z: f32 = b + feats.iter().zip(w).map(|(f, w)| f[i][j] * w).sum::<f32>();
                        1.0 / (1.0 + (-z).exp())
                    }
                    None => feats.iter().map(|f| f[i][j]).sum::<f32>() / feats.len().max(1) as f32,
                };
            }
        }
        c
    }

    /// Masked-marginal mutation scan: for every residue, mask it and score each amino acid as
    /// log p(aa) − log p(wild type). Rows = positions, columns = [`AMINO`].
    pub fn mutation_scan(&self, seq: &str) -> Vec<Vec<f32>> {
        let ids = self.encode(seq);
        (0..seq.chars().count())
            .map(|p| {
                let mut m = ids.clone();
                m[p + 1] = self.mask_id;
                let o = self.forward(&m);
                let lg = &o.logits[p + 1];
                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + lg.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
                let wt = lg[ids[p + 1]] - lse;
                AMINO.chars().map(|a| lg[self.id(&a.to_string())] - lse - wt).collect()
            })
            .collect()
    }

    /// Pseudo-log-likelihood of a sequence (sum over masked marginals of the true residue).
    pub fn pseudo_ll(&self, seq: &str) -> f32 {
        let ids = self.encode(seq);
        (1..ids.len() - 1)
            .map(|p| {
                let mut m = ids.clone();
                m[p] = self.mask_id;
                let lg = &self.forward(&m).logits[p];
                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                lg[ids[p]] - mx - lg.iter().map(|x| (x - mx).exp()).sum::<f32>().ln()
            })
            .sum()
    }
}

pub const AMINO: &str = "ACDEFGHIKLMNPQRSTVWY";
const DEFAULT_VOCAB: &str = "<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>";

/// Mean-pooled sequence embedding (residues only), for the embedding-space view.
pub fn embed(m: &Esm, seq: &str) -> Vec<f32> {
    let o = m.forward(&m.encode(seq));
    let l = o.hidden.len().saturating_sub(2).max(1);
    (0..m.hidden).map(|d| o.hidden[1..o.hidden.len() - 1].iter().map(|r| r[d]).sum::<f32>() / l as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Option<std::path::PathBuf> {
        let p = std::env::var("MODELDIVE_BIO_ESM").ok().map(std::path::PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio/fix/esm"));
        p.join("reference.json").exists().then_some(p)
    }

    fn arr2(j: &Json) -> Vec<Vec<f32>> {
        j.as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()).collect()
    }

    #[test]
    fn esm_matches_torch() {
        let Some(dir) = fixture() else {
            eprintln!("ESM fixture not present; skipped");
            return;
        };
        let m = Esm::open(&dir).unwrap();
        let r = Json::parse(&std::fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
        let seq = r.get("seq").and_then(Json::as_str).unwrap();
        let ids = m.encode(seq);
        let want: Vec<usize> = r.get("ids").unwrap().as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
        assert_eq!(ids, want);
        let o = m.forward(&ids);
        let max_diff = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff(&o.logits, &arr2(r.get("logits").unwrap())) < 1e-4, "logits {}", max_diff(&o.logits, &arr2(r.get("logits").unwrap())));
        assert!(max_diff(&o.hidden, &arr2(r.get("hidden_last").unwrap())) < 1e-4);
        let mean: Vec<Vec<f32>> = (0..ids.len()).map(|i| (0..ids.len()).map(|j| o.attn[m.layers - 1].iter().map(|a| a[i][j]).sum::<f32>() / m.heads as f32).collect()).collect();
        assert!(max_diff(&mean, &arr2(r.get("attn_last_mean").unwrap())) < 1e-5);
        let c = m.contacts(&o);
        assert!(max_diff(&c, &arr2(r.get("contacts").unwrap())) < 1e-4, "contacts {}", max_diff(&c, &arr2(r.get("contacts").unwrap())));
        let mut mids = ids.clone();
        mids[5] = m.mask_id;
        let mo = m.forward(&mids);
        let want5: Vec<f32> = r.get("masked_logits_pos5").unwrap().as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        assert!(mo.logits[5].iter().zip(&want5).all(|(a, b)| (a - b).abs() < 1e-4));
        let scan = m.mutation_scan(&seq[..6]);
        assert_eq!(scan.len(), 6);
        let wt = AMINO.find(seq.chars().next().unwrap()).unwrap();
        assert!(scan[0][wt].abs() < 1e-6);
        assert_eq!(embed(&m, seq).len(), m.hidden);
    }
}
