//! Loading recommenders: PyTorch state dicts (+ a `<stem>.rec.json` / `rec.json` sidecar),
//! whole pickled models (module classes and settings read from the pickle, nothing run),
//! TorchScript archives (the weights by their module paths) and ONNX exports (run by the graph
//! interpreter, inputs recognised by name: `user`/`item`, `seq`, or one per field with
//! `<field>_offsets` for EmbeddingBag fields).
//!
//! The architecture is recognised from parameter names (see research/test-models/runners18_ref/
//! recsys.py for the conventions), or named by the sidecar's `arch`. The sidecar also gives what
//! weights cannot: the fields of feature models (`fields: [{name, size, bag}]`), attention heads
//! (else the pickle's `num_heads`, else 1), the first real item id (`first_item`, default 1 for
//! sequential models and for tables of MovieLens size, else 0), `temperature`, and the dataset
//! (`data`: a JSON file beside the model, or `ml-100k`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::{bail, Error, Json, Result, Source};

use crate::rec::{Arch, Block, Body, Dense, Field, Ln, Mlp, Query, Rec, Table};
use crate::rec_data::RecData;

/// How an ONNX recommender is fed.
#[derive(Clone, Debug)]
pub enum OnnxPorts {
    UserItem { user: String, item: String, genre: Option<(String, String)> },
    Seq { seq: String, len: usize },
    Fields { names: Vec<String> },
}

pub fn sidecar(path: &Path) -> (Json, PathBuf) {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = stem.trim_end_matches("_full").trim_end_matches("_ts").trim_end_matches("_state").to_string();
    for name in [format!("{stem}.rec.json"), "rec.json".into()] {
        if let Ok(t) = std::fs::read_to_string(dir.join(name)) {
            if let Ok(j) = Json::parse(&t) {
                return (j, dir);
            }
        }
    }
    (Json::object(), dir)
}

/// The dataset the sidecar names (a JSON file beside the model; `ml-100k` resolves through `cache`).
pub fn sidecar_data(path: &Path, cache: Option<&Path>) -> Option<PathBuf> {
    let (side, dir) = sidecar(path);
    let d = side.get("data").and_then(Json::as_str)?;
    if d == "ml-100k" || d == "movielens" {
        let c = cache?.join("ml-100k.zip");
        return c.exists().then_some(c);
    }
    Some(dir.join(d))
}

struct Ctx<'a> {
    s: &'a dyn Source,
    prefix: String,
    params: usize,
}

impl Ctx<'_> {
    fn name(&self, n: &str) -> String {
        format!("{}{n}", self.prefix)
    }
    fn has(&self, n: &str) -> bool {
        self.s.info(&self.name(n)).is_ok()
    }
    fn vec(&mut self, n: &str) -> Result<Vec<f32>> {
        let v = crate::linear::vector(self.s, &self.name(n))?;
        self.params += v.len();
        Ok(v)
    }
    fn shape(&self, n: &str) -> Vec<usize> {
        self.s.info(&self.name(n)).map(|i| i.shape.iter().map(|&x| x as usize).collect()).unwrap_or_default()
    }
    fn table(&mut self, n: &str) -> Result<Table> {
        let name = format!("{n}.weight");
        let sh = self.shape(&name);
        if sh.len() != 2 {
            bail!("{} is not an embedding table", self.name(&name));
        }
        Ok(Table { rows: sh[0], d: sh[1], w: self.vec(&name)? })
    }
    fn dense(&mut self, n: &str) -> Result<Dense> {
        let name = format!("{n}.weight");
        let sh = self.shape(&name);
        if sh.len() < 2 {
            bail!("{} is not a linear layer", self.name(&name));
        }
        let (out, inp) = (sh[0], sh[1..].iter().product());
        let w = self.vec(&name)?;
        let b = if self.has(&format!("{n}.bias")) { self.vec(&format!("{n}.bias"))? } else { Vec::new() };
        Ok(Dense { inp, out, w, b })
    }
    fn ln(&mut self, n: &str, eps: f32) -> Result<Ln> {
        Ok(Ln { w: self.vec(&format!("{n}.weight"))?, b: self.vec(&format!("{n}.bias"))?, eps })
    }
    /// The Linear layers of an nn.Sequential, in index order.
    fn mlp(&mut self, n: &str, relu_last: bool) -> Result<Mlp> {
        let pre = self.name(&format!("{n}."));
        let mut idx: Vec<usize> = self.s.tensors().iter().filter_map(|t| t.name.strip_prefix(&pre)?.strip_suffix(".weight")?.parse().ok()).collect();
        idx.sort_unstable();
        idx.dedup();
        let mut layers = Vec::new();
        for i in idx {
            layers.push(self.dense(&format!("{n}.{i}"))?);
        }
        if layers.is_empty() {
            bail!("no linear layers under {}", self.name(n));
        }
        for w in layers.windows(2) {
            if w[0].out != w[1].inp {
                bail!("the layers of {} do not chain ({} → {})", self.name(n), w[0].out, w[1].inp);
            }
        }
        Ok(Mlp { layers, relu_last })
    }
    fn count(&self, n: &str) -> usize {
        let pre = self.name(&format!("{n}."));
        let mut idx: Vec<usize> = self.s.tensors().iter().filter_map(|t| t.name.strip_prefix(&pre)?.split('.').next()?.parse().ok()).collect();
        idx.sort_unstable();
        idx.dedup();
        idx.len()
    }
}

/// Which architecture a set of parameter names is, and the prefix they sit under.
pub fn recognise(src: &dyn Source) -> Option<(Arch, String)> {
    let names: Vec<&str> = src.tensors().iter().map(|t| t.name.as_str()).collect();
    let find = |suffix: &str| names.iter().find_map(|n| n.strip_suffix(suffix).filter(|p| p.is_empty() || p.ends_with('.')).map(str::to_string));
    let with = |p: &str, n: &str| names.contains(&format!("{p}{n}").as_str());
    if let Some(p) = find("attention_layers.0.in_proj_weight") {
        return with(&p, "item_emb.weight").then_some((Arch::SasRec, p));
    }
    if let Some(p) = find("encoder.layers.0.self_attn.in_proj_weight") {
        return (with(&p, "item_emb.weight") && with(&p, "out_bias")).then_some((Arch::Bert4Rec, p));
    }
    if let Some(p) = find("gmf_user.weight") {
        return Some((Arch::NeuMf, p));
    }
    if let Some(p) = find("user_tower.0.weight") {
        return with(&p, "item_tower.0.weight").then_some((Arch::TwoTower, p));
    }
    if let Some(p) = find("cross.0.weight") {
        return with(&p, "embeddings.0.weight").then_some((Arch::Dcn, p));
    }
    if let Some(p) = find("wide.0.weight") {
        return with(&p, "embeddings.0.weight").then_some((Arch::WideDeep, p));
    }
    if let Some(p) = find("linear.0.weight") {
        if with(&p, "embeddings.0.weight") && with(&p, "mlp.0.weight") {
            return Some((Arch::DeepFm, p));
        }
    }
    if let Some(p) = find("user_emb.weight") {
        return (with(&p, "item_emb.weight") && !with(&p, "user_tower.0.weight")).then_some((Arch::Mf, p));
    }
    None
}

/// Whether a file looks like a recommender (for model-kind detection).
pub fn looks_like_rec(src: &dyn Source) -> bool {
    if src.format().contains("onnx") {
        let ins: Vec<String> = src.graph().and_then(|g| g.get("inputs").and_then(Json::as_array).map(|a| a.iter().filter_map(|i| i.get("name").and_then(Json::as_str).map(str::to_ascii_lowercase)).collect())).unwrap_or_default();
        return (ins.iter().any(|n| n == "user") && ins.iter().any(|n| n == "item")) || (ins.len() == 1 && ins[0] == "seq");
    }
    recognise(src).is_some()
}

fn pickled_setting(meta: &Json, class_suffix: &str, key: &str) -> Option<Json> {
    meta.get("modules")?.as_array()?.iter().find(|m| m.get("class").and_then(Json::as_str).is_some_and(|c| c.ends_with(class_suffix)))?.get("settings")?.get(key).cloned()
}

fn fields_of(side: &Json, n: usize) -> Result<Vec<Field>> {
    let Some(list) = side.get("fields").and_then(Json::as_array) else {
        bail!("this feature model has {n} fields; a rec.json sidecar must name them (\"fields\": [{{\"name\": \"user\", \"size\": 944}}, …])")
    };
    let fields: Vec<Field> = list
        .iter()
        .map(|f| Field {
            name: f.get("name").and_then(Json::as_str).unwrap_or("").to_string(),
            size: f.get("size").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            bag: f.get("bag").and_then(Json::as_str).map(|b| b != "sum"),
        })
        .collect();
    if fields.len() != n {
        bail!("the sidecar names {} fields; the model has {n}", fields.len());
    }
    Ok(fields)
}

pub fn open(path: &Path) -> Result<Rec> {
    let src = modeldive_core::open(path)?;
    let (side, _) = sidecar(path);
    if src.format().contains("onnx") {
        return open_onnx(src.as_ref(), &side);
    }
    let meta = src.metadata();
    let named = side.get("arch").and_then(Json::as_str).and_then(Arch::from_id);
    let (arch, prefix) = match (recognise(src.as_ref()), named) {
        (Some((a, _)), Some(n)) if a != n => bail!("the sidecar says {} but the weights are laid out as {}", n.name(), a.name()),
        (Some(x), _) => x,
        (None, _) => bail!("no recommender layout found (matrix factorisation, two-tower, NeuMF, Wide & Deep, DeepFM, DCN-v2, SASRec or BERT4Rec parameter names)"),
    };
    let origin = if meta.get("torchscript_modules").is_some() {
        "TorchScript"
    } else if meta.get("modules").is_some() {
        "pickled model"
    } else if side.get("arch").is_some() || side.get("fields").is_some() {
        "state dict + rec.json"
    } else {
        "state dict"
    };
    let mut cx = Ctx { s: src.as_ref(), prefix, params: 0 };
    let mut notes = Vec::new();
    let heads = side.get("heads").and_then(Json::as_i64).map(|h| h as usize).or_else(|| pickled_setting(&meta, "MultiheadAttention", "num_heads").and_then(|v| v.as_i64()).map(|h| h as usize));
    let heads = heads.unwrap_or_else(|| {
        if arch.sequential() {
            notes.push("attention heads not recorded; 1 assumed (give \"heads\" in rec.json)".into());
        }
        1
    });
    let mut fields = Vec::new();
    let mut max_len = 0;
    let (body, users, item_rows) = match arch {
        Arch::Mf => {
            let user = cx.table("user_emb")?;
            let item = cx.table("item_emb")?;
            let ub = if cx.has("user_bias.weight") { cx.vec("user_bias.weight")? } else { vec![0.0; user.rows] };
            let ib = if cx.has("item_bias.weight") { cx.vec("item_bias.weight")? } else { vec![0.0; item.rows] };
            let g = if cx.has("global_bias") { cx.vec("global_bias")?.first().copied().unwrap_or(0.0) } else { 0.0 };
            if user.d != item.d {
                bail!("user ({}) and item ({}) embeddings differ in width", user.d, item.d);
            }
            let (u, i) = (user.rows, item.rows);
            (Body::Mf { user, item, ub, ib, g }, u, i)
        }
        Arch::TwoTower => {
            let user = cx.table("user_emb")?;
            let item = cx.table("item_emb")?;
            let genre = if cx.has("item_genre.weight") { Some(cx.table("item_genre")?) } else { None };
            let ut = cx.mlp("user_tower", false)?;
            let it = cx.mlp("item_tower", false)?;
            let temp = side.get("temperature").and_then(Json::as_f64).map(|t| t as f32).or_else(|| cx.has("temperature").then(|| cx.vec("temperature").ok().and_then(|v| v.first().copied())).flatten()).unwrap_or(1.0);
            let (u, i) = (user.rows, item.rows);
            if genre.is_some() {
                fields.push(Field { name: "genre".into(), size: genre.as_ref().map_or(0, |g| g.rows), bag: Some(true) });
            }
            (Body::TwoTower { user, item, genre, ut, it, temp }, u, i)
        }
        Arch::NeuMf => {
            let (gu, gi, mu, mi) = (cx.table("gmf_user")?, cx.table("gmf_item")?, cx.table("mlp_user")?, cx.table("mlp_item")?);
            let mlp = cx.mlp("mlp", true)?;
            let predict = cx.dense("predict")?;
            let (u, i) = (gu.rows, gi.rows);
            (Body::NeuMf { gu, gi, mu, mi, mlp, predict }, u, i)
        }
        Arch::WideDeep | Arch::DeepFm | Arch::Dcn => {
            let n = cx.count("embeddings");
            fields = fields_of(&side, n)?;
            let emb = (0..n).map(|k| cx.table(&format!("embeddings.{k}"))).collect::<Result<Vec<_>>>()?;
            for (f, t) in fields.iter().zip(&emb) {
                if f.size != t.rows {
                    bail!("field {:?} has {} rows in the model, {} in the sidecar", f.name, t.rows, f.size);
                }
            }
            let users = fields.iter().position(|f| f.name == "user").map_or(0, |k| emb[k].rows);
            let items = fields.iter().position(|f| f.name == "item").map_or(0, |k| emb[k].rows);
            let body = match arch {
                Arch::WideDeep => {
                    let wide = (0..n).map(|k| cx.table(&format!("wide.{k}"))).collect::<Result<Vec<_>>>()?;
                    let bias = if cx.has("wide_bias") { cx.vec("wide_bias")?[0] } else { 0.0 };
                    Body::WideDeep { emb, wide, bias, mlp: cx.mlp("mlp", false)? }
                }
                Arch::DeepFm => {
                    let lin = (0..n).map(|k| cx.table(&format!("linear.{k}"))).collect::<Result<Vec<_>>>()?;
                    let bias = if cx.has("bias") { cx.vec("bias")?[0] } else { 0.0 };
                    Body::DeepFm { emb, lin, bias, mlp: cx.mlp("mlp", false)? }
                }
                _ => {
                    let cross = (0..cx.count("cross")).map(|k| cx.dense(&format!("cross.{k}"))).collect::<Result<Vec<_>>>()?;
                    Body::Dcn { emb, cross, mlp: cx.mlp("mlp", true)?, out: cx.dense("out")? }
                }
            };
            (body, users, items)
        }
        Arch::SasRec => {
            let item = cx.table("item_emb")?;
            let pos = cx.table("pos_emb")?;
            max_len = pos.rows;
            let mut blocks = Vec::new();
            for b in 0..cx.count("attention_layers") {
                let in_w = format!("attention_layers.{b}.in_proj_weight");
                let qkv = Dense { inp: item.d, out: 3 * item.d, w: cx.vec(&in_w)?, b: cx.vec(&format!("attention_layers.{b}.in_proj_bias")).unwrap_or_default() };
                blocks.push(Block {
                    qkv,
                    o: cx.dense(&format!("attention_layers.{b}.out_proj"))?,
                    ln1: cx.ln(&format!("attention_layernorms.{b}"), 1e-8)?,
                    ln2: cx.ln(&format!("forward_layernorms.{b}"), 1e-8)?,
                    ff1: cx.dense(&format!("forward_layers.{b}.conv1"))?,
                    ff2: cx.dense(&format!("forward_layers.{b}.conv2"))?,
                });
            }
            let last = cx.ln("last_layernorm", 1e-8)?;
            let rows = item.rows;
            (Body::SasRec { item, pos, blocks, last, heads }, 0, rows)
        }
        Arch::Bert4Rec => {
            let item = cx.table("item_emb")?;
            let pos = cx.table("pos_emb")?;
            max_len = pos.rows;
            let emb_ln = cx.ln("emb_ln", 1e-5)?;
            let mut blocks = Vec::new();
            for b in 0..cx.count("encoder.layers") {
                let p = format!("encoder.layers.{b}");
                let qkv = Dense { inp: item.d, out: 3 * item.d, w: cx.vec(&format!("{p}.self_attn.in_proj_weight"))?, b: cx.vec(&format!("{p}.self_attn.in_proj_bias")).unwrap_or_default() };
                blocks.push(Block {
                    qkv,
                    o: cx.dense(&format!("{p}.self_attn.out_proj"))?,
                    ln1: cx.ln(&format!("{p}.norm1"), 1e-5)?,
                    ln2: cx.ln(&format!("{p}.norm2"), 1e-5)?,
                    ff1: cx.dense(&format!("{p}.linear1"))?,
                    ff2: cx.dense(&format!("{p}.linear2"))?,
                });
            }
            let out_bias = cx.vec("out_bias")?;
            let act_gelu = side.get("act").and_then(Json::as_str).is_none_or(|a| a == "gelu");
            if pickled_setting(&meta, "TransformerEncoderLayer", "norm_first").and_then(|v| v.as_bool()) == Some(true) {
                bail!("pre-norm (norm_first) BERT4Rec layers are not supported");
            }
            let rows = item.rows;
            (Body::Bert4Rec { item, pos, emb_ln, blocks, out_bias, heads, act_gelu }, 0, rows)
        }
    };
    let movielens = item_rows == 1683 || item_rows == 1684 || item_rows == 1685;
    let first_item = side.get("first_item").and_then(Json::as_i64).map(|v| v.max(0) as usize).unwrap_or(if arch.sequential() || movielens { 1 } else { 0 });
    let reserved = match arch {
        Arch::Bert4Rec => 1,
        _ => 0,
    };
    let items = side.get("items").and_then(Json::as_i64).map(|v| v as usize).unwrap_or_else(|| item_rows.saturating_sub(first_item + reserved));
    if first_item + items + reserved > item_rows {
        bail!("{items} items from id {first_item} do not fit the {item_rows} rows of the item table");
    }
    if let Body::SasRec { heads, item, .. } | Body::Bert4Rec { heads, item, .. } = &body {
        if *heads == 0 || !item.d.is_multiple_of(*heads) {
            bail!("{} heads do not split the {}-wide embeddings", heads, item.d);
        }
    }
    let dataset = side.get("data").and_then(Json::as_str).map(str::to_string).or_else(|| movielens.then(|| "ml-100k".to_string()));
    Ok(Rec { arch, body, origin: origin.into(), users, items, first_item, fields, max_len, dataset, notes, params: cx.params })
}

fn open_onnx(src: &dyn Source, side: &Json) -> Result<Rec> {
    let net = crate::graph::Network::from_source(src)?;
    let names: Vec<String> = net.inputs.iter().map(|p| p.name.clone()).collect();
    let has = |n: &str| names.iter().any(|x| x == n);
    let arch = side.get("arch").and_then(Json::as_str).and_then(Arch::from_id);
    let first_item = side.get("first_item").and_then(Json::as_i64).unwrap_or(1).max(0) as usize;
    let num = |k: &str| side.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
    let (ports, arch, fields, max_len) = if has("seq") {
        let len = net.inputs.iter().find(|p| p.name == "seq").and_then(|p| p.dims.last().copied().flatten()).or_else(|| num("max_len")).unwrap_or(50);
        (OnnxPorts::Seq { seq: "seq".into(), len }, arch.unwrap_or(Arch::SasRec), Vec::new(), len)
    } else if has("user") && has("item") && names.len() <= 4 && !has("gender") {
        let genre = (has("genre") && has("genre_offsets")).then(|| ("genre".to_string(), "genre_offsets".to_string()));
        (OnnxPorts::UserItem { user: "user".into(), item: "item".into(), genre }, arch.unwrap_or(Arch::Mf), Vec::new(), 0)
    } else {
        let list = side.get("fields").and_then(Json::as_array).ok_or_else(|| Error::new("an ONNX feature model needs a rec.json naming its fields"))?;
        let f = fields_of(side, list.len())?;
        for x in &f {
            if !has(&x.name) {
                bail!("the ONNX graph has no input {:?}", x.name);
            }
        }
        (OnnxPorts::Fields { names: f.iter().map(|x| x.name.clone()).collect() }, arch.unwrap_or(Arch::DeepFm), f, 0)
    };
    // Rows of the table an input indexes (a Gather straight from it).
    let rows_of = |input: &str| net.nodes.iter().find(|n| n.op == "Gather" && n.inputs.get(1).is_some_and(|i| i == input)).and_then(|n| net.weights.get(&n.inputs[0])).and_then(|w| w.shape.first().copied());
    let users = num("users").or_else(|| fields.iter().find(|f| f.name == "user").map(|f| f.size)).or_else(|| rows_of("user")).unwrap_or(0);
    let items = num("items").or_else(|| fields.iter().find(|f| f.name == "item").map(|f| f.size.saturating_sub(first_item))).or_else(|| rows_of("item").map(|r| r.saturating_sub(first_item))).unwrap_or(0);
    let items = if items == 0 {
        // Sequential graphs score every row; the output width says how many.
        net.outputs.first().and_then(|o| o.dims.last().copied().flatten()).map_or(0, |w| w.saturating_sub(first_item + usize::from(arch == Arch::Bert4Rec)))
    } else {
        items
    };
    if items == 0 {
        bail!("the ONNX graph does not say how many items there are; give \"items\" in rec.json");
    }
    let params = net.params;
    let dataset = side.get("data").and_then(Json::as_str).map(str::to_string);
    Ok(Rec {
        arch,
        body: Body::Onnx(Arc::new(net), ports),
        origin: "ONNX graph".into(),
        users,
        items,
        first_item,
        fields,
        max_len,
        dataset,
        notes: vec!["run by the ONNX interpreter: scores only (no per-part explanation)".into()],
        params,
    })
}

fn ints(v: &[usize]) -> crate::graph::Tensor {
    crate::graph::Tensor::new(vec![v.len()], v.iter().map(|&x| x as f32).collect())
}

pub fn onnx_scores(net: &crate::graph::Network, ports: &OnnxPorts, rec: &Rec, q: &Query, data: Option<&RecData>) -> Result<Vec<f32>> {
    let items: Vec<usize> = rec.item_ids().collect();
    let n = items.len();
    let mut feeds = Vec::new();
    let bag = |feeds: &mut Vec<(String, crate::graph::Tensor)>, flat: &str, off: &str| -> Result<()> {
        let Some(d) = data else { bail!("this model reads item genres; open a dataset") };
        let (mut all, mut offsets) = (Vec::new(), Vec::new());
        for &i in &items {
            offsets.push(all.len());
            all.extend(d.field("genre", 0, i).unwrap_or_default());
        }
        feeds.push((flat.to_string(), ints(&all)));
        feeds.push((off.to_string(), ints(&offsets)));
        Ok(())
    };
    match ports {
        OnnxPorts::UserItem { user, item, genre } => {
            let u = q.user.ok_or_else(|| Error::new("this model scores a user; give a user id"))?;
            feeds.push((user.clone(), ints(&vec![u; n])));
            feeds.push((item.clone(), ints(&items)));
            if let Some((f, o)) = genre {
                bag(&mut feeds, f, o)?;
            }
        }
        OnnxPorts::Seq { seq, len } => {
            let mut h: Vec<usize> = q.history.iter().copied().filter(|&i| i > 0).collect();
            if rec.arch == Arch::Bert4Rec {
                let keep = len.saturating_sub(1);
                if h.len() > keep {
                    h.drain(..h.len() - keep);
                }
                h.push(rec.first_item + rec.items);
            } else if h.len() > *len {
                h.drain(..h.len() - len);
            }
            let mut s = vec![0usize; len - h.len()];
            s.extend(h);
            feeds.push((seq.clone(), crate::graph::Tensor::new(vec![1, *len], s.iter().map(|&x| x as f32).collect())));
        }
        OnnxPorts::Fields { names } => {
            let u = q.user.ok_or_else(|| Error::new("this model scores a user; give a user id"))?;
            let Some(d) = data else { bail!("this feature model needs a dataset") };
            for (f, name) in rec.fields.iter().zip(names) {
                if f.bag.is_some() {
                    bag(&mut feeds, name, &format!("{name}_offsets"))?;
                } else {
                    let v: Vec<usize> = items.iter().map(|&i| d.field(&f.name, u, i).and_then(|v| v.first().copied()).unwrap_or(0)).collect();
                    feeds.push((name.clone(), ints(&v)));
                }
            }
        }
    }
    let out = net.run(feeds, &mut |_| crate::graph::Flow::Continue)?;
    let name = net.outputs.first().map(|o| o.name.clone()).unwrap_or_default();
    let t = out.get(&name).ok_or_else(|| Error::new("the ONNX graph gave no output"))?;
    Ok(match ports {
        OnnxPorts::Seq { .. } => {
            let w = t.data.len();
            items.iter().map(|&i| t.data.get(i).copied().unwrap_or(f32::NAN)).collect::<Vec<_>>().into_iter().take(w).collect()
        }
        _ => t.data.clone(),
    })
}
