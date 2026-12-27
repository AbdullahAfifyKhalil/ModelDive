//! Recommender models, run so that every score can be taken apart.
//!
//! Families: matrix factorisation (user · item + biases), two-tower retrieval (user and item
//! towers, L2-normalised, cosine / temperature as in in-batch softmax training), NCF / NeuMF
//! (GMF ⊕ MLP into one prediction layer), Wide & Deep, DeepFM (first order + FM pairs + deep)
//! and DCN-v2 (full-rank cross layers, stacked) on sparse categorical fields — EmbeddingBag
//! (mean / sum) for multi-valued ones —, and the sequential SASRec (causal self-attention over
//! the history, pmixer's layout) and BERT4Rec (bidirectional, the history + [MASK]). Loading is
//! in `rec_load`, data and metrics in `rec_data`.
//!
//! Item ids are rows of the item tables; `first_item..first_item + items` are the real items
//! (sequential models keep row 0 for padding, BERT4Rec the last row for [MASK]).

use modeldive_core::{bail, Result};

use crate::rec_data::RecData;

/// An embedding table (rows × d).
#[derive(Clone, Debug)]
pub struct Table {
    pub rows: usize,
    pub d: usize,
    pub w: Vec<f32>,
}

impl Table {
    pub fn row(&self, i: usize) -> &[f32] {
        let i = i.min(self.rows.saturating_sub(1));
        &self.w[i * self.d..(i + 1) * self.d]
    }

    /// EmbeddingBag over `ids` (mean or sum); an empty bag is zeros, as torch gives.
    pub fn bag(&self, ids: &[usize], mean: bool) -> Vec<f32> {
        let mut v = vec![0f32; self.d];
        for &i in ids {
            v.iter_mut().zip(self.row(i)).for_each(|(a, b)| *a += b);
        }
        if mean && !ids.is_empty() {
            let n = ids.len() as f32;
            v.iter_mut().for_each(|a| *a /= n);
        }
        v
    }
}

/// A linear layer (out × in, row-major as torch stores it).
#[derive(Clone, Debug)]
pub struct Dense {
    pub inp: usize,
    pub out: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Dense {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        (0..self.out).map(|o| self.b.get(o).copied().unwrap_or(0.0) + self.w[o * self.inp..(o + 1) * self.inp].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect()
    }

    /// Rows `n × inp` at once.
    pub fn rows(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * self.out);
        for r in 0..n {
            out.extend(self.forward(&x[r * self.inp..(r + 1) * self.inp]));
        }
        out
    }
}

/// Linear layers with ReLU between them (and after the last when `relu_last`).
#[derive(Clone, Debug, Default)]
pub struct Mlp {
    pub layers: Vec<Dense>,
    pub relu_last: bool,
}

impl Mlp {
    pub fn forward(&self, x: &[f32], trace: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let mut h = x.to_vec();
        let n = self.layers.len();
        let mut t = trace;
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(&h);
            if i + 1 < n || self.relu_last {
                h.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            if let Some(t) = t.as_deref_mut() {
                t.push(h.clone());
            }
        }
        h
    }

    pub fn params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }
}

#[derive(Clone, Debug)]
pub struct Ln {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub eps: f32,
}

impl Ln {
    pub fn apply(&self, x: &mut [f32]) {
        let d = self.w.len();
        for row in x.chunks_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let s = 1.0 / (var + self.eps).sqrt();
            for (i, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * s * self.w[i] + self.b[i];
            }
        }
    }
}

/// A categorical input field of the feature models.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub size: usize,
    /// EmbeddingBag mode for multi-valued fields: Some(true) mean, Some(false) sum.
    pub bag: Option<bool>,
}

/// One transformer block of a sequential recommender.
#[derive(Clone, Debug)]
pub struct Block {
    /// nn.MultiheadAttention in_proj (3d × d) and out_proj.
    pub qkv: Dense,
    pub o: Dense,
    pub ln1: Ln,
    pub ln2: Ln,
    pub ff1: Dense,
    pub ff2: Dense,
}

#[derive(Clone)]
pub enum Body {
    Mf { user: Table, item: Table, ub: Vec<f32>, ib: Vec<f32>, g: f32 },
    TwoTower { user: Table, item: Table, genre: Option<Table>, ut: Mlp, it: Mlp, temp: f32 },
    NeuMf { gu: Table, gi: Table, mu: Table, mi: Table, mlp: Mlp, predict: Dense },
    WideDeep { emb: Vec<Table>, wide: Vec<Table>, bias: f32, mlp: Mlp },
    DeepFm { emb: Vec<Table>, lin: Vec<Table>, bias: f32, mlp: Mlp },
    Dcn { emb: Vec<Table>, cross: Vec<Dense>, mlp: Mlp, out: Dense },
    SasRec { item: Table, pos: Table, blocks: Vec<Block>, last: Ln, heads: usize },
    Bert4Rec { item: Table, pos: Table, emb_ln: Ln, blocks: Vec<Block>, out_bias: Vec<f32>, heads: usize, act_gelu: bool },
    Onnx(std::sync::Arc<crate::graph::Network>, crate::rec_load::OnnxPorts),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Mf,
    TwoTower,
    NeuMf,
    WideDeep,
    DeepFm,
    Dcn,
    SasRec,
    Bert4Rec,
}

impl Arch {
    pub fn name(self) -> &'static str {
        match self {
            Arch::Mf => "Matrix factorisation",
            Arch::TwoTower => "Two-tower retrieval",
            Arch::NeuMf => "NeuMF (NCF)",
            Arch::WideDeep => "Wide & Deep",
            Arch::DeepFm => "DeepFM",
            Arch::Dcn => "DCN-v2",
            Arch::SasRec => "SASRec",
            Arch::Bert4Rec => "BERT4Rec",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Arch::Mf => "mf",
            Arch::TwoTower => "two_tower",
            Arch::NeuMf => "neumf",
            Arch::WideDeep => "wide_deep",
            Arch::DeepFm => "deepfm",
            Arch::Dcn => "dcnv2",
            Arch::SasRec => "sasrec",
            Arch::Bert4Rec => "bert4rec",
        }
    }

    pub fn from_id(s: &str) -> Option<Arch> {
        [Arch::Mf, Arch::TwoTower, Arch::NeuMf, Arch::WideDeep, Arch::DeepFm, Arch::Dcn, Arch::SasRec, Arch::Bert4Rec].into_iter().find(|a| a.id() == s.to_ascii_lowercase().replace(['-', ' ', '&'], "_").replace("__", "_"))
    }

    /// Reads an item history rather than a user id.
    pub fn sequential(self) -> bool {
        matches!(self, Arch::SasRec | Arch::Bert4Rec)
    }

    /// Needs user / item side features from a dataset.
    pub fn featured(self) -> bool {
        matches!(self, Arch::WideDeep | Arch::DeepFm | Arch::Dcn | Arch::TwoTower)
    }
}

pub struct Rec {
    pub arch: Arch,
    pub body: Body,
    /// Where the weights came from ("state dict + rec.json", "pickled model", "TorchScript", "ONNX graph").
    pub origin: String,
    pub users: usize,
    pub items: usize,
    pub first_item: usize,
    pub fields: Vec<Field>,
    /// The longest history a sequential model reads.
    pub max_len: usize,
    /// The dataset the model was trained on, when the sidecar says ("ml-100k").
    pub dataset: Option<String>,
    pub notes: Vec<String>,
    pub params: usize,
}

/// Who (or what history) to recommend for.
#[derive(Clone, Debug, Default)]
pub struct Query {
    pub user: Option<usize>,
    /// Item ids, oldest first (sequential models; also what is left out of the top list).
    pub history: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    Bias,
    Dim,
    Field,
    Pair,
    Deep,
    Cross,
    History,
}

/// One piece of a score.
#[derive(Clone, Debug)]
pub struct Part {
    pub kind: PartKind,
    /// A field, latent dimension, field pair, layer or history position.
    pub name: String,
    pub value: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Explain {
    pub item: usize,
    pub score: f32,
    pub parts: Vec<Part>,
    /// The parts add up to the score (else they are occlusion effects: score − score without it).
    pub exact: bool,
    /// Sequential models: the last position's attention over the history (last block, mean of heads).
    pub attention: Vec<f32>,
    /// The history positions the attention refers to (item ids).
    pub history: Vec<usize>,
}

/// One stage the input passes through (for Live).
#[derive(Clone, Debug)]
pub struct Stage {
    pub name: String,
    pub values: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2n(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

fn gelu(x: f32) -> f32 {
    crate::ops::Activation::Gelu.apply(x)
}

impl Rec {
    pub fn item_ids(&self) -> std::ops::Range<usize> {
        self.first_item..self.first_item + self.items
    }

    fn need_user(&self, q: &Query) -> Result<usize> {
        match q.user {
            Some(u) if u < self.users.max(1) => Ok(u),
            Some(u) => bail!("user {u} is outside the model's {} users", self.users),
            None => bail!("this model scores a user; give a user id"),
        }
    }

    /// The values of every field for (user, item).
    pub fn field_values(&self, data: Option<&RecData>, user: usize, item: usize) -> Result<Vec<Vec<usize>>> {
        let mut out = Vec::with_capacity(self.fields.len());
        for f in &self.fields {
            let v = match f.name.as_str() {
                "user" => vec![user],
                "item" => vec![item],
                other => {
                    let Some(d) = data else { bail!("the field {other:?} needs a dataset (user and item side information)") };
                    d.field(other, user, item).ok_or_else(|| modeldive_core::Error::new(format!("the dataset has no field {other:?}")))?
                }
            };
            if let Some(&bad) = v.iter().find(|&&x| x >= f.size) {
                bail!("field {:?} value {bad} is outside its {} rows", f.name, f.size);
            }
            out.push(v);
        }
        Ok(out)
    }

    pub fn field_embs(&self, tables: &[Table], vals: &[Vec<usize>]) -> Vec<Vec<f32>> {
        self.fields.iter().zip(tables).zip(vals).map(|((f, t), v)| match f.bag {
            Some(mean) => t.bag(v, mean),
            None => t.row(v[0]).to_vec(),
        }).collect()
    }

    pub fn sum_first_order(&self, tables: &[Table], vals: &[Vec<usize>]) -> Vec<f32> {
        // A Some(true) bag field keeps mode "mean" in the deep part but the wide / linear tables are sums.
        self.fields.iter().zip(tables).zip(vals).map(|((f, t), v)| match f.bag {
            Some(_) => t.bag(v, false)[0],
            None => t.row(v[0])[0],
        }).collect()
    }

    /// The item genre bag of the two-tower item tower.
    pub fn item_tower_vec(&self, item: usize, data: Option<&RecData>) -> Result<Vec<f32>> {
        let Body::TwoTower { item: it_t, genre, it, .. } = &self.body else { bail!("not a two-tower model") };
        let mut x = it_t.row(item).to_vec();
        if let Some(g) = genre {
            let Some(d) = data else { bail!("the item tower reads genres; open a dataset") };
            x.extend(g.bag(&d.field("genre", 0, item).unwrap_or_default(), true));
        }
        let mut v = it.forward(&x, None);
        l2n(&mut v);
        Ok(v)
    }

    pub fn user_tower_vec(&self, user: usize, trace: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let Body::TwoTower { user: ut_t, ut, .. } = &self.body else { return Vec::new() };
        let mut v = ut.forward(ut_t.row(user), trace);
        l2n(&mut v);
        v
    }

    /// Score of every item (`item_ids()` order).
    pub fn score_all(&self, q: &Query, data: Option<&RecData>) -> Result<Vec<f32>> {
        let ids = self.item_ids();
        Ok(match &self.body {
            Body::Mf { user, item, ub, ib, g } => {
                let u = self.need_user(q)?;
                let uv = user.row(u);
                ids.map(|i| dot(uv, item.row(i)) + ub.get(u).copied().unwrap_or(0.0) + ib.get(i).copied().unwrap_or(0.0) + g).collect()
            }
            Body::TwoTower { temp, .. } => {
                let u = self.need_user(q)?;
                let uv = self.user_tower_vec(u, None);
                let mut out = Vec::with_capacity(self.items);
                for i in ids {
                    out.push(dot(&uv, &self.item_tower_vec(i, data)?) / temp);
                }
                out
            }
            Body::NeuMf { .. } | Body::WideDeep { .. } | Body::DeepFm { .. } | Body::Dcn { .. } => {
                let u = self.need_user(q)?;
                let mut out = Vec::with_capacity(self.items);
                for i in ids {
                    out.push(self.score_pair(u, i, data, None)?);
                }
                out
            }
            Body::SasRec { item, .. } | Body::Bert4Rec { item, .. } => {
                let (h, _) = self.seq_last(&q.history, None)?;
                let bias = match &self.body {
                    Body::Bert4Rec { out_bias, .. } => Some(out_bias),
                    _ => None,
                };
                ids.map(|i| dot(&h, item.row(i)) + bias.map_or(0.0, |b| b.get(i).copied().unwrap_or(0.0))).collect()
            }
            Body::Onnx(net, ports) => crate::rec_load::onnx_scores(net, ports, self, q, data)?,
        })
    }

    /// One (user, item) score of the pairwise models, optionally with a trace of stages.
    pub fn score_pair(&self, u: usize, i: usize, data: Option<&RecData>, trace: Option<&mut Vec<Stage>>) -> Result<f32> {
        let mut t = trace;
        let push = |t: &mut Option<&mut Vec<Stage>>, name: &str, v: &[f32]| {
            if let Some(t) = t.as_deref_mut() {
                t.push(Stage { name: name.to_string(), values: v.to_vec() });
            }
        };
        Ok(match &self.body {
            Body::Mf { .. } | Body::TwoTower { .. } | Body::SasRec { .. } | Body::Bert4Rec { .. } | Body::Onnx(..) => {
                let ids: Vec<usize> = self.item_ids().collect();
                let at = ids.iter().position(|&x| x == i).ok_or_else(|| modeldive_core::Error::new(format!("item {i} is not one of the model's items")))?;
                self.score_all(&Query { user: Some(u), history: Vec::new() }, data)?[at]
            }
            Body::NeuMf { gu, gi, mu, mi, mlp, predict } => {
                let g: Vec<f32> = gu.row(u).iter().zip(gi.row(i)).map(|(a, b)| a * b).collect();
                push(&mut t, "gmf", &g);
                let mut x = mu.row(u).to_vec();
                x.extend_from_slice(mi.row(i));
                push(&mut t, "mlp input", &x);
                let mut layers = Vec::new();
                let m = mlp.forward(&x, Some(&mut layers));
                for (k, l) in layers.iter().enumerate() {
                    push(&mut t, &format!("mlp {}", k + 1), l);
                }
                let mut cat = g;
                cat.extend(m);
                predict.forward(&cat)[0]
            }
            Body::WideDeep { emb, wide, bias, mlp } => {
                let vals = self.field_values(data, u, i)?;
                let w: f32 = self.sum_first_order(wide, &vals).iter().sum::<f32>() + bias;
                let x: Vec<f32> = self.field_embs(emb, &vals).concat();
                push(&mut t, "fields", &x);
                let mut layers = Vec::new();
                let deep = mlp.forward(&x, Some(&mut layers))[0];
                for (k, l) in layers.iter().enumerate() {
                    push(&mut t, &format!("deep {}", k + 1), l);
                }
                w + deep
            }
            Body::DeepFm { emb, lin, bias, mlp } => {
                let vals = self.field_values(data, u, i)?;
                let first: f32 = self.sum_first_order(lin, &vals).iter().sum::<f32>() + bias;
                let v = self.field_embs(emb, &vals);
                let x: Vec<f32> = v.concat();
                push(&mut t, "fields", &x);
                let fm = fm_pairs(&v).iter().map(|p| p.2).sum::<f32>();
                let mut layers = Vec::new();
                let deep = mlp.forward(&x, Some(&mut layers))[0];
                for (k, l) in layers.iter().enumerate() {
                    push(&mut t, &format!("deep {}", k + 1), l);
                }
                first + fm + deep
            }
            Body::Dcn { emb, cross, mlp, out } => {
                let vals = self.field_values(data, u, i)?;
                let x0: Vec<f32> = self.field_embs(emb, &vals).concat();
                push(&mut t, "fields", &x0);
                let xl = dcn_cross(cross, &x0, |k, v| push(&mut t, &format!("cross {}", k + 1), v));
                let mut layers = Vec::new();
                let h = mlp.forward(&xl, Some(&mut layers));
                for (k, l) in layers.iter().enumerate() {
                    push(&mut t, &format!("deep {}", k + 1), l);
                }
                out.forward(&h)[0]
            }
        })
    }

    /// The top `k` items not in `exclude`, best first.
    pub fn top(&self, scores: &[f32], k: usize, exclude: &[usize]) -> Vec<(usize, f32)> {
        let ex: std::collections::HashSet<usize> = exclude.iter().copied().collect();
        let mut v: Vec<(usize, f32)> = self.item_ids().zip(scores.iter().copied()).filter(|(i, _)| !ex.contains(i)).collect();
        // Stable order for ties: lower id first (as torch.topk on CPU tends to give for equal values).
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }

    /// The vector of a sequential model's last position (and attention of every block when asked).
    pub fn seq_last(&self, history: &[usize], mut attn: Option<&mut Vec<Vec<f32>>>) -> Result<(Vec<f32>, usize)> {
        let (item, pos, blocks, heads) = match &self.body {
            Body::SasRec { item, pos, blocks, heads, .. } | Body::Bert4Rec { item, pos, blocks, heads, .. } => (item, pos, blocks, *heads),
            _ => bail!("not a sequential model"),
        };
        let bert = matches!(self.body, Body::Bert4Rec { .. });
        let l = self.max_len.max(1);
        let mut h: Vec<usize> = history.iter().copied().filter(|&i| i > 0 && i < item.rows).collect();
        if bert {
            let keep = l.saturating_sub(1);
            if h.len() > keep {
                h.drain(..h.len() - keep);
            }
            h.push(self.first_item + self.items);
        } else if h.len() > l {
            h.drain(..h.len() - l);
        }
        let used = h.len() - usize::from(bert);
        let mut seq = vec![0usize; l - h.len()];
        seq.extend(h);
        let d = item.d;
        let mut x = vec![0f32; l * d];
        let scale = if bert { 1.0 } else { (d as f32).sqrt() };
        for (t, &id) in seq.iter().enumerate() {
            let row = &mut x[t * d..(t + 1) * d];
            for (k, r) in row.iter_mut().enumerate() {
                *r = item.row(id)[k] * scale + pos.row(t)[k];
            }
            if !bert && id == 0 {
                row.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        let valid: Vec<bool> = seq.iter().map(|&id| id != 0).collect();
        if let Body::Bert4Rec { emb_ln, blocks, act_gelu, .. } = &self.body {
            emb_ln.apply(&mut x);
            for (at, b) in blocks.iter().enumerate() {
                if crate::rely::skipped(at) {
                    continue;
                }
                let (a, p) = mha(&b.qkv, &b.o, &x, &x, l, d, heads, |i, j| valid[j] || (i == j && !valid.iter().any(|v| *v)));
                if let Some(t) = attn.as_deref_mut() {
                    t.push(p);
                }
                x.iter_mut().zip(&a).for_each(|(v, a)| *v += a);
                b.ln1.apply(&mut x);
                let mut f = b.ff1.rows(&x, l);
                f.iter_mut().for_each(|v| *v = if *act_gelu { gelu(*v) } else { v.max(0.0) });
                let f = b.ff2.rows(&f, l);
                x.iter_mut().zip(&f).for_each(|(v, a)| *v += a);
                b.ln2.apply(&mut x);
                crate::inner::layer(at, &mut x, d);
            }
        } else if let Body::SasRec { last, .. } = &self.body {
            for (at, b) in blocks.iter().enumerate() {
                if crate::rely::skipped(at) {
                    continue;
                }
                let mut q = x.clone();
                b.ln1.apply(&mut q);
                let (a, p) = mha(&b.qkv, &b.o, &q, &x, l, d, heads, |i, j| j <= i);
                if let Some(t) = attn.as_deref_mut() {
                    t.push(p);
                }
                x = q.iter().zip(&a).map(|(q, a)| q + a).collect();
                b.ln2.apply(&mut x);
                let mut f = b.ff1.rows(&x, l);
                f.iter_mut().for_each(|v| *v = v.max(0.0));
                let f = b.ff2.rows(&f, l);
                x.iter_mut().zip(&f).for_each(|(v, a)| *v += a);
                crate::inner::layer(at, &mut x, d);
                for (t, ok) in valid.iter().enumerate() {
                    if !ok {
                        x[t * d..(t + 1) * d].iter_mut().for_each(|v| *v = 0.0);
                    }
                }
            }
            last.apply(&mut x);
        }
        Ok((x[(l - 1) * d..].to_vec(), used))
    }

    /// Take one item's score apart.
    pub fn explain(&self, q: &Query, item: usize, data: Option<&RecData>) -> Result<Explain> {
        let mut e = Explain { item, exact: true, ..Default::default() };
        let part = |kind, name: String, value| Part { kind, name, value };
        match &self.body {
            Body::Mf { user, item: it, ub, ib, g } => {
                let u = self.need_user(q)?;
                for (k, (a, b)) in user.row(u).iter().zip(it.row(item)).enumerate() {
                    e.parts.push(part(PartKind::Dim, format!("{}", k + 1), a * b));
                }
                e.parts.push(part(PartKind::Bias, "user".into(), ub.get(u).copied().unwrap_or(0.0)));
                e.parts.push(part(PartKind::Bias, "item".into(), ib.get(item).copied().unwrap_or(0.0)));
                e.parts.push(part(PartKind::Bias, "global".into(), *g));
            }
            Body::TwoTower { temp, .. } => {
                let u = self.need_user(q)?;
                let uv = self.user_tower_vec(u, None);
                let iv = self.item_tower_vec(item, data)?;
                for (k, (a, b)) in uv.iter().zip(&iv).enumerate() {
                    e.parts.push(part(PartKind::Dim, format!("{}", k + 1), a * b / temp));
                }
            }
            Body::NeuMf { gu, gi, mu, mi, mlp, predict } => {
                let u = self.need_user(q)?;
                let g: Vec<f32> = gu.row(u).iter().zip(gi.row(item)).map(|(a, b)| a * b).collect();
                let mut x = mu.row(u).to_vec();
                x.extend_from_slice(mi.row(item));
                let m = mlp.forward(&x, None);
                let w = &predict.w;
                for (k, gk) in g.iter().enumerate() {
                    e.parts.push(part(PartKind::Dim, format!("{}", k + 1), w[k] * gk));
                }
                e.parts.push(part(PartKind::Deep, "mlp".into(), m.iter().enumerate().map(|(j, v)| w[g.len() + j] * v).sum()));
                e.parts.push(part(PartKind::Bias, "predict".into(), predict.b.first().copied().unwrap_or(0.0)));
            }
            Body::WideDeep { emb, wide, bias, mlp } => {
                let u = self.need_user(q)?;
                let vals = self.field_values(data, u, item)?;
                for (f, w) in self.fields.iter().zip(self.sum_first_order(wide, &vals)) {
                    e.parts.push(part(PartKind::Field, f.name.clone(), w));
                }
                e.parts.push(part(PartKind::Bias, "wide".into(), *bias));
                let x: Vec<f32> = self.field_embs(emb, &vals).concat();
                e.parts.push(part(PartKind::Deep, "deep".into(), mlp.forward(&x, None)[0]));
            }
            Body::DeepFm { emb, lin, bias, mlp } => {
                let u = self.need_user(q)?;
                let vals = self.field_values(data, u, item)?;
                for (f, w) in self.fields.iter().zip(self.sum_first_order(lin, &vals)) {
                    e.parts.push(part(PartKind::Field, f.name.clone(), w));
                }
                e.parts.push(part(PartKind::Bias, "linear".into(), *bias));
                let v = self.field_embs(emb, &vals);
                for (a, b, s) in fm_pairs(&v) {
                    e.parts.push(part(PartKind::Pair, format!("{} × {}", self.fields[a].name, self.fields[b].name), s));
                }
                e.parts.push(part(PartKind::Deep, "deep".into(), mlp.forward(&v.concat(), None)[0]));
            }
            Body::Dcn { .. } => {
                // No additive split: each field's effect is the score drop when its embedding is zeroed.
                let u = self.need_user(q)?;
                e.exact = false;
                let full = self.score_pair(u, item, data, None)?;
                for k in 0..self.fields.len() {
                    e.parts.push(part(PartKind::Field, self.fields[k].name.clone(), full - self.dcn_without(u, item, data, k)?));
                }
                let mut trace = Vec::new();
                self.score_pair(u, item, data, Some(&mut trace))?;
                let mut prev: Option<Vec<f32>> = None;
                for s in trace.iter().filter(|s| s.name == "fields" || s.name.starts_with("cross")) {
                    if let Some(p) = &prev {
                        let change = s.values.iter().zip(p).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                        e.parts.push(part(PartKind::Cross, s.name.clone(), change));
                    }
                    prev = Some(s.values.clone());
                }
            }
            Body::SasRec { .. } | Body::Bert4Rec { .. } => {
                e.exact = false;
                let mut attn = Vec::new();
                let (_, used) = self.seq_last(&q.history, Some(&mut attn))?;
                let hist: Vec<usize> = q.history.iter().copied().filter(|&i| i > 0).collect();
                let hist = hist[hist.len() - used..].to_vec();
                let l = self.max_len;
                if let Some(last) = attn.last() {
                    let heads = last.len() / (l * l);
                    let row = l - 1;
                    let start = l - used - usize::from(matches!(self.body, Body::Bert4Rec { .. }));
                    for p in 0..used {
                        let j = start + p;
                        e.attention.push((0..heads).map(|h| last[(h * l + row) * l + j]).sum::<f32>() / heads as f32);
                    }
                }
                let ids: Vec<usize> = self.item_ids().collect();
                let at = ids.iter().position(|&x| x == item).unwrap_or(0);
                let full = self.score_all(q, data)?[at];
                for p in 0..hist.len() {
                    let mut h = hist.clone();
                    h.remove(p);
                    let without = self.score_all(&Query { user: q.user, history: h }, data)?[at];
                    e.parts.push(part(PartKind::History, format!("{}", hist[p]), full - without));
                }
                e.history = hist;
            }
            Body::Onnx(..) => {
                e.exact = false;
            }
        }
        let ids: Vec<usize> = self.item_ids().collect();
        e.score = match ids.iter().position(|&x| x == item) {
            Some(at) => self.score_all(q, data)?[at],
            None => bail!("item {item} is not one of the model's items"),
        };
        Ok(e)
    }

    fn dcn_without(&self, u: usize, i: usize, data: Option<&RecData>, field: usize) -> Result<f32> {
        let Body::Dcn { emb, cross, mlp, out } = &self.body else { return Ok(0.0) };
        let vals = self.field_values(data, u, i)?;
        let mut v = self.field_embs(emb, &vals);
        v[field].iter_mut().for_each(|x| *x = 0.0);
        let x0 = v.concat();
        let xl = dcn_cross(cross, &x0, |_, _| {});
        Ok(out.forward(&mlp.forward(&xl, None))[0])
    }

    /// The stages a query passes through, for Live: the user (or history) side, then the item.
    pub fn trace(&self, q: &Query, item: usize, data: Option<&RecData>) -> Result<Vec<Stage>> {
        let mut out = Vec::new();
        let st = |name: &str, v: &[f32]| Stage { name: name.to_string(), values: v.to_vec() };
        match &self.body {
            Body::Mf { user, item: it, .. } => {
                let u = self.need_user(q)?;
                out.push(st("user", user.row(u)));
                out.push(st("item", it.row(item)));
                out.push(st("product", &user.row(u).iter().zip(it.row(item)).map(|(a, b)| a * b).collect::<Vec<_>>()));
            }
            Body::TwoTower { user, .. } => {
                let u = self.need_user(q)?;
                out.push(st("user", user.row(u)));
                let mut layers = Vec::new();
                let v = self.user_tower_vec(u, Some(&mut layers));
                for (k, l) in layers.iter().enumerate() {
                    out.push(st(&format!("user tower {}", k + 1), l));
                }
                out.push(st("user vector", &v));
                out.push(st("item vector", &self.item_tower_vec(item, data)?));
            }
            Body::NeuMf { .. } | Body::WideDeep { .. } | Body::DeepFm { .. } | Body::Dcn { .. } => {
                let u = self.need_user(q)?;
                self.score_pair(u, item, data, Some(&mut out))?;
            }
            Body::SasRec { item: it, .. } | Body::Bert4Rec { item: it, .. } => {
                for &h in q.history.iter().rev().take(4).collect::<Vec<_>>().iter().rev() {
                    out.push(st(&format!("item {h}"), it.row(*h)));
                }
                let (h, _) = self.seq_last(&q.history, None)?;
                out.push(st("history vector", &h));
                out.push(st("item", it.row(item)));
            }
            Body::Onnx(..) => {}
        }
        Ok(out)
    }

    /// Item vectors for the embedding map (`item_ids()` order) and what they are.
    pub fn item_vectors(&self, data: Option<&RecData>) -> Result<(Vec<Vec<f32>>, &'static str)> {
        let rows = |t: &Table| self.item_ids().map(|i| t.row(i).to_vec()).collect::<Vec<_>>();
        Ok(match &self.body {
            Body::Mf { item, .. } => (rows(item), "item embedding"),
            Body::TwoTower { .. } => (self.item_ids().map(|i| self.item_tower_vec(i, data)).collect::<Result<Vec<_>>>()?, "item tower output"),
            Body::NeuMf { gi, mi, .. } => (self.item_ids().map(|i| [gi.row(i), mi.row(i)].concat()).collect(), "GMF ⊕ MLP item embeddings"),
            Body::WideDeep { emb, .. } | Body::DeepFm { emb, .. } | Body::Dcn { emb, .. } => match self.fields.iter().position(|f| f.name == "item") {
                Some(k) => (rows(&emb[k]), "item field embedding"),
                None => bail!("this model has no item field"),
            },
            Body::SasRec { item, .. } | Body::Bert4Rec { item, .. } => (rows(item), "item embedding"),
            Body::Onnx(..) => bail!("an ONNX graph's item vectors are not reachable"),
        })
    }

    /// Cosine-nearest items to `item` in the embedding space.
    pub fn nearest(&self, vectors: &[Vec<f32>], item: usize, k: usize) -> Vec<(usize, f32)> {
        let at = item.wrapping_sub(self.first_item);
        let Some(v) = vectors.get(at) else { return Vec::new() };
        let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let mut s: Vec<(usize, f32)> = vectors
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != at)
            .map(|(j, w)| (j + self.first_item, dot(v, w) / (nv * w.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12))))
            .collect();
        s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        s.truncate(k);
        s
    }

    pub fn summary(&self) -> String {
        let what = if self.arch.sequential() { format!("histories of up to {} items", self.max_len) } else { format!("{} users", self.users) };
        format!("{} ({}) — {} items, {}, {} parameters", self.arch.name(), self.origin, self.items, what, self.params)
    }
}

/// FM second-order terms ⟨v_a, v_b⟩ for every field pair (their sum is ½((Σv)² − Σv²)).
pub fn fm_pairs(v: &[Vec<f32>]) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::new();
    for a in 0..v.len() {
        for b in a + 1..v.len() {
            out.push((a, b, dot(&v[a], &v[b])));
        }
    }
    out
}

fn dcn_cross(cross: &[Dense], x0: &[f32], mut each: impl FnMut(usize, &[f32])) -> Vec<f32> {
    let mut xl = x0.to_vec();
    for (k, c) in cross.iter().enumerate() {
        let w = c.forward(&xl);
        xl = x0.iter().zip(&w).zip(&xl).map(|((a, b), c)| a * b + c).collect();
        each(k, &xl);
    }
    xl
}

/// nn.MultiheadAttention (packed in_proj): queries from `q`, keys/values from `kv`, `allowed(i, j)`.
#[allow(clippy::too_many_arguments)]
fn mha(qkv: &Dense, o: &Dense, q: &[f32], kv: &[f32], l: usize, d: usize, heads: usize, allowed: impl Fn(usize, usize) -> bool) -> (Vec<f32>, Vec<f32>) {
    let proj = |x: &[f32], part: usize| -> Vec<f32> {
        let mut out = vec![0f32; l * d];
        for t in 0..l {
            let xr = &x[t * d..(t + 1) * d];
            for r in 0..d {
                let row = part * d + r;
                out[t * d + r] = qkv.b.get(row).copied().unwrap_or(0.0) + dot(&qkv.w[row * d..(row + 1) * d], xr);
            }
        }
        out
    };
    let (qq, kk, vv) = (proj(q, 0), proj(kv, 1), proj(kv, 2));
    let hd = d / heads.max(1);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut mixed = vec![0f32; l * d];
    let mut probs = vec![0f32; heads * l * l];
    let mut row = vec![0f32; l];
    for h in 0..heads {
        let off = h * hd;
        for i in 0..l {
            let qi = &qq[i * d + off..i * d + off + hd];
            for (j, r) in row.iter_mut().enumerate() {
                *r = if allowed(i, j) { dot(qi, &kk[j * d + off..j * d + off + hd]) * scale } else { f32::NEG_INFINITY };
            }
            crate::ops::softmax(&mut row);
            for (j, &p) in row.iter().enumerate() {
                probs[(h * l + i) * l + j] = p;
                if p != 0.0 {
                    for k in 0..hd {
                        mixed[i * d + off + k] += p * vv[j * d + off + k];
                    }
                }
            }
        }
    }
    (o.rows(&mixed, l), probs)
}
