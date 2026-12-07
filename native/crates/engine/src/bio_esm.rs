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
    /// Batched linear projection `Y [tokens, o] = X [tokens, i] · Wᵀ + b` via BLAS/SIMD `sgemm`.
    fn forward_batch(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        if tokens == 0 || self.o == 0 {
            return Vec::new();
        }
        let mut y = vec![0.0f32; tokens * self.o];
        modeldive_analysis::linalg::sgemm(false, true, tokens, self.o, self.i, 1.0, x, &self.w, 0.0, &mut y);
        for row in y.chunks_exact_mut(self.o) {
            for (v, &b) in row.iter_mut().zip(&self.b) {
                *v += b;
            }
        }
        y
    }
}

fn layer_norm_slice(x: &[f32], p: &(Vec<f32>, Vec<f32>), eps: f32, out: &mut [f32]) {
    let n = x.len().max(1) as f32;
    let m = x.iter().sum::<f32>() / n;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / n;
    let s = 1.0 / (v + eps).sqrt();
    for (i, &a) in x.iter().enumerate() {
        out[i] = (a - m) * s * p.0[i] + p.1[i];
    }
}

fn layer_norm_batch(x: &[f32], n: usize, h: usize, p: &(Vec<f32>, Vec<f32>), eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * h];
    for t in 0..n {
        layer_norm_slice(&x[t * h..(t + 1) * h], p, eps, &mut out[t * h..(t + 1) * h]);
    }
    out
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
        // Pass `path` directly so `modeldive_core::open` handles sharded checkpoints (3B / 15B) as well as single files.
        let src = modeldive_core::open(path).map_err(|e| e.to_string())?;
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
        if n == 0 || h == 0 || nh == 0 {
            return EsmOut { tokens: ids.to_vec(), logits: Vec::new(), hidden: Vec::new(), attn: Vec::new() };
        }
        let dh = h / nh;
        let vocab_rows = self.emb.len() / h;
        let nmask = ids.iter().filter(|&&i| i == self.mask_id).count();
        // Guard `nmask < n` so all-masked sequences never divide by zero.
        let scale = if self.token_dropout && nmask < n { (1.0 - 0.15 * 0.8) / (1.0 - nmask as f32 / n as f32) } else { 1.0 };
        let mut x = vec![0.0f32; n * h];
        for (t, &id) in ids.iter().enumerate() {
            if self.token_dropout && id == self.mask_id {
                continue;
            }
            if id < vocab_rows {
                for (dst, &src) in x[t * h..(t + 1) * h].iter_mut().zip(&self.emb[id * h..(id + 1) * h]) {
                    *dst = src * scale;
                }
            }
        }
        let half = dh / 2;
        let inv: Vec<f32> = (0..half).map(|k| 1.0 / self.theta.powf(2.0 * k as f32 / dh as f32)).collect();
        // Hoist RoPE (cos, sin) tables outside layers & heads.
        let mut cos_tab = vec![0.0f32; n * half];
        let mut sin_tab = vec![0.0f32; n * half];
        for pos in 0..n {
            for k in 0..half {
                let a = pos as f32 * inv[k];
                cos_tab[pos * half + k] = a.cos();
                sin_tab[pos * half + k] = a.sin();
            }
        }
        let apply_rope = |buf: &mut [f32]| {
            for pos in 0..n {
                let cs = &cos_tab[pos * half..(pos + 1) * half];
                let sn = &sin_tab[pos * half..(pos + 1) * half];
                let row = &mut buf[pos * h..(pos + 1) * h];
                for hd in 0..nh {
                    let s = &mut row[hd * dh..(hd + 1) * dh];
                    for k in 0..half {
                        let (x1, x2) = (s[k], s[k + half]);
                        s[k] = x1 * cs[k] - x2 * sn[k];
                        s[k + half] = x2 * cs[k] + x1 * sn[k];
                    }
                }
            }
        };
        let sc = 1.0 / (dh as f32).sqrt();
        let mut attn_all = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let ln = layer_norm_batch(&x, n, h, &b.ln1, self.eps);
            let mut q = b.q.forward_batch(&ln, n);
            q.iter_mut().for_each(|v| *v *= sc);
            apply_rope(&mut q);
            let mut k = b.k.forward_batch(&ln, n);
            apply_rope(&mut k);
            let v = b.v.forward_batch(&ln, n);

            // Parallelise multi-head attention across heads using `crate::pool::run`.
            let mut att: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nh];
            let mut ctx = vec![0.0f32; n * h];
            let att_ptr = SharedAttn(att.as_mut_ptr());
            let ctx_ptr = SharedF32(ctx.as_mut_ptr());
            let (ap, cp) = (&att_ptr, &ctx_ptr);
            crate::pool::run(nh, |hd| {
                let off = hd * dh;
                let mut a = vec![vec![0.0f32; n]; n];
                let mut s = vec![0.0f32; n];
                for i in 0..n {
                    let qi = &q[i * h + off..i * h + off + dh];
                    let mut m = f32::NEG_INFINITY;
                    for j in 0..n {
                        let kj = &k[j * h + off..j * h + off + dh];
                        let dot: f32 = qi.iter().zip(kj).map(|(x, y)| x * y).sum();
                        s[j] = dot;
                        if dot > m {
                            m = dot;
                        }
                    }
                    let mut z = 0.0f32;
                    for val in &mut s {
                        *val = (*val - m).exp();
                        z += *val;
                    }
                    let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
                    let dst = unsafe { std::slice::from_raw_parts_mut(cp.0.add(i * h + off), dh) };
                    for j in 0..n {
                        let w = s[j] * inv_z;
                        a[i][j] = w;
                        let vj = &v[j * h + off..j * h + off + dh];
                        for (d_val, &v_val) in dst.iter_mut().zip(vj) {
                            *d_val += w * v_val;
                        }
                    }
                }
                unsafe { *ap.0.add(hd) = a };
            });
            attn_all.push(att);

            let o = b.o.forward_batch(&ctx, n);
            for (dst, src) in x.iter_mut().zip(&o) {
                *dst += *src;
            }
            let l2 = layer_norm_batch(&x, n, h, &b.ln2, self.eps);
            let mut up = b.up.forward_batch(&l2, n);
            up.iter_mut().for_each(|v| *v = gelu(*v));
            let dn = b.down.forward_batch(&up, n);
            for (dst, src) in x.iter_mut().zip(&dn) {
                *dst += *src;
            }
        }
        let hidden_flat = layer_norm_batch(&x, n, h, &self.ln_after, self.eps);
        let logits = match &self.lm {
            Some(lm) => {
                let mut y = lm.dense.forward_batch(&hidden_flat, n);
                y.iter_mut().for_each(|v| *v = gelu(*v));
                let y = layer_norm_batch(&y, n, h, &lm.ln, self.eps);
                let vlen = lm.bias.len();
                let mut out_lg = vec![0.0f32; n * vlen];
                modeldive_analysis::linalg::sgemm(false, true, n, vlen, h, 1.0, &y, &self.emb[..vlen * h], 0.0, &mut out_lg);
                out_lg
                    .chunks_exact(vlen)
                    .map(|row| row.iter().zip(&lm.bias).map(|(&a, &b)| a + b).collect())
                    .collect()
            }
            None => Vec::new(),
        };
        let hidden = hidden_flat.chunks_exact(h).map(|r| r.to_vec()).collect();
        EsmOut { tokens: ids.to_vec(), logits, hidden, attn: attn_all }
    }

    /// Residue–residue contact probabilities (L × L, without `<cls>`/`<eos>`) from the model's
    /// contact head; without one, the APC-corrected mean attention map (unnormalised).
    pub fn contacts(&self, out: &EsmOut) -> Vec<Vec<f32>> {
        let n = out.tokens.len();
        let l = n.saturating_sub(2);
        if l == 0 {
            return Vec::new();
        }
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
                if tot > 1e-12 {
                    for i in 0..l {
                        for j in 0..l {
                            s[i][j] -= rs[i] * rs[j] / tot;
                        }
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
    /// Returns empty when the checkpoint has no LM head (`EsmModel`).
    pub fn mutation_scan(&self, seq: &str) -> Vec<Vec<f32>> {
        if self.lm.is_none() {
            return Vec::new();
        }
        let len = seq.chars().count();
        if len == 0 {
            return Vec::new();
        }
        let ids = self.encode(seq);
        let aa_ids: Vec<usize> = AMINO.chars().map(|a| self.id(&a.to_string())).collect();
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); len];
        let ptr = SharedRows(rows.as_mut_ptr());
        let sp = &ptr;
        crate::pool::run(len, |p| {
            let mut m = ids.clone();
            m[p + 1] = self.mask_id;
            let o = self.forward(&m);
            let lg = &o.logits[p + 1];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + lg.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            let wt = lg[ids[p + 1]] - lse;
            let row: Vec<f32> = aa_ids.iter().map(|&aid| lg[aid] - lse - wt).collect();
            unsafe { *sp.0.add(p) = row };
        });
        rows
    }

    /// Pseudo-log-likelihood of a sequence (sum over masked marginals of the true residue).
    /// Returns `f32::NAN` when the checkpoint has no LM head.
    pub fn pseudo_ll(&self, seq: &str) -> f32 {
        if self.lm.is_none() {
            return f32::NAN;
        }
        let ids = self.encode(seq);
        let n = ids.len().saturating_sub(2);
        if n == 0 {
            return 0.0;
        }
        let mut scores = vec![0.0f32; n];
        let ptr = SharedF32(scores.as_mut_ptr());
        let sp = &ptr;
        crate::pool::run(n, |idx| {
            let p = idx + 1;
            let mut m = ids.clone();
            m[p] = self.mask_id;
            let o = self.forward(&m);
            let lg = &o.logits[p];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let val = lg[ids[p]] - mx - lg.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            unsafe { *sp.0.add(idx) = val };
        });
        scores.iter().sum()
    }
}

struct SharedF32(*mut f32);
unsafe impl Sync for SharedF32 {}
struct SharedRows(*mut Vec<f32>);
unsafe impl Sync for SharedRows {}
struct SharedAttn(*mut Vec<Vec<f32>>);
unsafe impl Sync for SharedAttn {}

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
