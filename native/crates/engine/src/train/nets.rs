//! Trainable networks: a layer stack (MLPs, CNNs, RNN/LSTM/GRU) and a decoder-only transformer
//! (Llama layout, so a trained checkpoint opens in the rest of ModelDive like any Hugging Face
//! model). Parameter names follow PyTorch (`{i}.weight`, `{i}.weight_ih_l0`, `model.layers.N…`).

use modeldive_core::{bail, Error, Json, Result};

use super::params::{Params, Rng};
use super::tape::{Act, Id, Tape};
use crate::ops::RopeStyle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    Rnn,
    Lstm,
    Gru,
}

#[derive(Debug, Clone)]
pub enum Layer {
    Linear { inp: usize, out: usize, bias: bool },
    Conv2d { inp: usize, out: usize, k: usize, stride: usize, pad: usize, groups: usize, bias: bool },
    Conv1d { inp: usize, out: usize, k: usize, stride: usize, pad: usize, groups: usize, bias: bool },
    Act(Act),
    MaxPool { k: usize, stride: usize },
    AvgPool { k: usize, stride: usize },
    GlobalAvgPool,
    Flatten,
    Dropout(f32),
    LayerNorm { dim: usize },
    /// `nn.BatchNorm1d/2d` over channel axis 1 (running statistics as non-trainable parameters).
    BatchNorm { dim: usize, momentum: f32, eps: f32 },
    Embedding { vocab: usize, dim: usize },
    Recurrent { cell: Cell, inp: usize, hidden: usize },
    /// The last time step of `[B, T, H]`.
    Last,
}

impl Layer {
    pub fn from_json(j: &Json) -> Result<Layer> {
        let t = j.get("type").and_then(Json::as_str).unwrap_or("");
        let u = |k: &str, d: usize| j.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let need = |k: &str| j.get(k).and_then(Json::as_i64).map(|v| v as usize).ok_or_else(|| Error::new(format!("layer {t}: \"{k}\" is missing")));
        let bias = j.get("bias").and_then(Json::as_bool).unwrap_or(true);
        Ok(match t {
            "linear" => Layer::Linear { inp: need("in")?, out: need("out")?, bias },
            "conv2d" => Layer::Conv2d { inp: need("in")?, out: need("out")?, k: u("k", 3), stride: u("stride", 1), pad: u("pad", 0), groups: u("groups", 1), bias },
            "conv1d" => Layer::Conv1d { inp: need("in")?, out: need("out")?, k: u("k", 3), stride: u("stride", 1), pad: u("pad", 0), groups: u("groups", 1), bias },
            "relu" | "gelu" | "gelu_tanh" | "silu" | "tanh" | "sigmoid" => Layer::Act(Act::from_name(t)),
            "maxpool" => Layer::MaxPool { k: u("k", 2), stride: u("stride", u("k", 2)) },
            "avgpool" => Layer::AvgPool { k: u("k", 2), stride: u("stride", u("k", 2)) },
            "global_avgpool" => Layer::GlobalAvgPool,
            "flatten" => Layer::Flatten,
            "dropout" => Layer::Dropout(j.get("p").and_then(Json::as_f64).unwrap_or(0.1) as f32),
            "layernorm" => Layer::LayerNorm { dim: need("dim")? },
            "batchnorm" | "batchnorm1d" | "batchnorm2d" => Layer::BatchNorm {
                dim: need("dim")?,
                momentum: j.get("momentum").and_then(Json::as_f64).unwrap_or(0.1) as f32,
                eps: j.get("eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32,
            },
            "embedding" => Layer::Embedding { vocab: need("vocab")?, dim: need("dim")? },
            "rnn" | "lstm" | "gru" => Layer::Recurrent { cell: match t { "lstm" => Cell::Lstm, "gru" => Cell::Gru, _ => Cell::Rnn }, inp: need("in")?, hidden: need("hidden")? },
            "last" => Layer::Last,
            other => bail!("Unknown layer type \"{other}\""),
        })
    }
    pub fn label(&self) -> String {
        match self {
            Layer::Linear { inp, out, .. } => format!("Linear {inp}→{out}"),
            Layer::Conv2d { inp, out, k, groups, .. } => format!("Conv {inp}→{out} {k}×{k}{}", if *groups > 1 { format!(" g{groups}") } else { String::new() }),
            Layer::Conv1d { inp, out, k, .. } => format!("Conv1d {inp}→{out} k{k}"),
            Layer::Act(a) => a.name().to_string(),
            Layer::MaxPool { k, .. } => format!("MaxPool {k}"),
            Layer::AvgPool { k, .. } => format!("AvgPool {k}"),
            Layer::GlobalAvgPool => "GlobalAvgPool".into(),
            Layer::Flatten => "Flatten".into(),
            Layer::Dropout(p) => format!("Dropout {p}"),
            Layer::LayerNorm { dim } => format!("LayerNorm {dim}"),
            Layer::BatchNorm { dim, .. } => format!("BatchNorm {dim}"),
            Layer::Embedding { vocab, dim } => format!("Embedding {vocab}×{dim}"),
            Layer::Recurrent { cell, inp, hidden } => format!("{} {inp}→{hidden}", match cell { Cell::Rnn => "RNN", Cell::Lstm => "LSTM", Cell::Gru => "GRU" }),
            Layer::Last => "Last step".into(),
        }
    }
}

/// A stack of layers (`nn.Sequential`-like).
#[derive(Debug, Clone)]
pub struct Stack {
    pub layers: Vec<Layer>,
    /// Parameter indices per layer.
    pub slots: Vec<Vec<usize>>,
    /// Input shape without the batch dimension (`[T]` for token ids).
    pub input: Vec<usize>,
    pub tokens: bool,
    /// Running-statistic updates from training-mode forwards, applied by `commit`.
    pub pending: std::sync::Arc<std::sync::Mutex<Vec<(usize, Vec<f32>)>>>,
}

impl Stack {
    pub fn new(layers: Vec<Layer>, input: Vec<usize>, params: &mut Params, rng: &mut Rng) -> Stack {
        let mut slots = Vec::new();
        let tokens = matches!(layers.first(), Some(Layer::Embedding { .. }));
        for (i, l) in layers.iter().enumerate() {
            let mut s = Vec::new();
            match *l {
                Layer::Linear { inp, out, bias } => {
                    s.push(params.uniform(&format!("{i}.weight"), &[out, inp], inp, rng));
                    if bias {
                        s.push(params.uniform(&format!("{i}.bias"), &[out], inp, rng));
                    }
                }
                Layer::Conv2d { inp, out, k, groups, bias, .. } => {
                    let fan = inp / groups * k * k;
                    s.push(params.uniform(&format!("{i}.weight"), &[out, inp / groups, k, k], fan, rng));
                    if bias {
                        s.push(params.uniform(&format!("{i}.bias"), &[out], fan, rng));
                    }
                }
                Layer::Conv1d { inp, out, k, groups, bias, .. } => {
                    let fan = inp / groups * k;
                    s.push(params.uniform(&format!("{i}.weight"), &[out, inp / groups, k], fan, rng));
                    if bias {
                        s.push(params.uniform(&format!("{i}.bias"), &[out], fan, rng));
                    }
                }
                Layer::LayerNorm { dim } => {
                    s.push(params.constant(&format!("{i}.weight"), &[dim], 1.0));
                    s.push(params.constant(&format!("{i}.bias"), &[dim], 0.0));
                }
                Layer::BatchNorm { dim, .. } => {
                    s.push(params.constant(&format!("{i}.weight"), &[dim], 1.0));
                    s.push(params.constant(&format!("{i}.bias"), &[dim], 0.0));
                    for (name, c) in [("running_mean", 0.0), ("running_var", 1.0)] {
                        let k = params.constant(&format!("{i}.{name}"), &[dim], c);
                        params.list[k].trainable = false;
                        s.push(k);
                    }
                }
                Layer::Embedding { vocab, dim } => s.push(params.normal(&format!("{i}.weight"), &[vocab, dim], 1.0, rng)),
                Layer::Recurrent { cell, inp, hidden } => {
                    let g = match cell {
                        Cell::Rnn => 1,
                        Cell::Lstm => 4,
                        Cell::Gru => 3,
                    };
                    s.push(params.uniform(&format!("{i}.weight_ih_l0"), &[g * hidden, inp], hidden, rng));
                    s.push(params.uniform(&format!("{i}.weight_hh_l0"), &[g * hidden, hidden], hidden, rng));
                    s.push(params.uniform(&format!("{i}.bias_ih_l0"), &[g * hidden], hidden, rng));
                    s.push(params.uniform(&format!("{i}.bias_hh_l0"), &[g * hidden], hidden, rng));
                }
                _ => {}
            }
            slots.push(s);
        }
        Stack { layers, slots, input, tokens, pending: Default::default() }
    }

    /// Runs the stack on `x` (`[B, ...input]`, or token ids for an embedding first layer).
    /// `taps` receives each layer's output id (activation statistics).
    pub fn forward(&self, tape: &mut Tape, params: &Params, x: Id, ids: Option<(&[usize], &[usize])>, taps: &mut Vec<(usize, Id)>) -> Result<Id> {
        let mut h = x;
        for (i, l) in self.layers.iter().enumerate() {
            let p: Vec<Id> = self.slots[i].iter().map(|&s| params.on(tape, s)).collect();
            h = match *l {
                Layer::Linear { bias, .. } => tape.linear(h, p[0], if bias { Some(p[1]) } else { None }),
                Layer::Conv2d { stride, pad, groups, bias, .. } => tape.conv2d(h, p[0], if bias { Some(p[1]) } else { None }, (stride, stride), (pad, pad), (1, 1), groups),
                Layer::Conv1d { stride, pad, groups, bias, .. } => tape.conv1d(h, p[0], if bias { Some(p[1]) } else { None }, stride, pad, 1, groups),
                Layer::Act(a) => tape.act(h, a),
                Layer::MaxPool { k, stride } => tape.max_pool2d(h, k, stride, 0),
                Layer::AvgPool { k, stride } => tape.avg_pool2d(h, k, stride),
                Layer::GlobalAvgPool => {
                    let s = tape.shape(h).to_vec();
                    let r = tape.reshape(h, &[s[0], s[1], s[2] * s[3]]);
                    tape.mean_axis(r, 2)
                }
                Layer::Flatten => {
                    let s = tape.shape(h).to_vec();
                    tape.reshape(h, &[s[0], s[1..].iter().product()])
                }
                Layer::Dropout(pr) => tape.dropout(h, pr),
                Layer::LayerNorm { .. } => tape.layer_norm(h, Some(p[0]), Some(p[1]), 1e-5),
                Layer::BatchNorm { momentum, eps, .. } => {
                    let (km, kv) = (self.slots[i][2], self.slots[i][3]);
                    let (rm, rv) = (params.list[km].value.clone(), params.list[kv].value.clone());
                    let (y, stats) = tape.batch_norm(h, Some(p[0]), Some(p[1]), &rm, &rv, eps);
                    if let Some((m, v)) = stats {
                        let mix = |old: &[f32], new: &[f32]| old.iter().zip(new).map(|(o, n)| (1.0 - momentum) * o + momentum * n).collect::<Vec<f32>>();
                        let mut pend = self.pending.lock().unwrap();
                        pend.push((km, mix(&rm, &m)));
                        pend.push((kv, mix(&rv, &v)));
                    }
                    y
                }
                Layer::Embedding { .. } => {
                    let (ids, shape) = ids.ok_or_else(|| Error::new("This network starts with an embedding and needs token ids"))?;
                    tape.embedding(p[0], ids, shape)
                }
                Layer::Recurrent { cell, hidden, .. } => recurrent(tape, h, &p, cell, hidden),
                Layer::Last => {
                    let s = tape.shape(h).to_vec();
                    let l = tape.slice(h, 1, s[1] - 1, 1);
                    tape.reshape(l, &[s[0], s[2]])
                }
            };
            taps.push((i, h));
        }
        Ok(h)
    }
}

impl Stack {
    /// Applies the running-statistic updates of training forwards (BatchNorm) to `params`.
    pub fn commit(&self, params: &mut Params) {
        for (k, v) in self.pending.lock().unwrap().drain(..) {
            params.list[k].value = std::sync::Arc::new(v);
        }
    }
    /// Drops pending updates (a forward whose statistics should not count).
    pub fn discard(&self) {
        self.pending.lock().unwrap().clear();
    }
}

fn recurrent(tape: &mut Tape, x: Id, p: &[Id], cell: Cell, hidden: usize) -> Id {
    let s = tape.shape(x).to_vec();
    let (b, t, inp) = (s[0], s[1], s[2]);
    let mut h = tape.input(vec![0.0; b * hidden], &[b, hidden]);
    let mut c = tape.input(vec![0.0; b * hidden], &[b, hidden]);
    let mut outs = Vec::with_capacity(t);
    for step in 0..t {
        let xt = tape.slice(x, 1, step, 1);
        let xt = tape.reshape(xt, &[b, inp]);
        let gi = tape.linear(xt, p[0], Some(p[2]));
        let gh = tape.linear(h, p[1], Some(p[3]));
        match cell {
            Cell::Rnn => {
                let a = tape.add(gi, gh);
                h = tape.tanh(a);
            }
            Cell::Lstm => {
                let g = tape.add(gi, gh);
                let i = tape.slice(g, 1, 0, hidden);
                let i = tape.sigmoid(i);
                let f = tape.slice(g, 1, hidden, hidden);
                let f = tape.sigmoid(f);
                let gg = tape.slice(g, 1, 2 * hidden, hidden);
                let gg = tape.tanh(gg);
                let o = tape.slice(g, 1, 3 * hidden, hidden);
                let o = tape.sigmoid(o);
                let fc = tape.mul(f, c);
                let ig = tape.mul(i, gg);
                c = tape.add(fc, ig);
                let tc = tape.tanh(c);
                h = tape.mul(o, tc);
            }
            Cell::Gru => {
                let (ir, iz, inn) = (tape.slice(gi, 1, 0, hidden), tape.slice(gi, 1, hidden, hidden), tape.slice(gi, 1, 2 * hidden, hidden));
                let (hr, hz, hn) = (tape.slice(gh, 1, 0, hidden), tape.slice(gh, 1, hidden, hidden), tape.slice(gh, 1, 2 * hidden, hidden));
                let r = tape.add(ir, hr);
                let r = tape.sigmoid(r);
                let z = tape.add(iz, hz);
                let z = tape.sigmoid(z);
                let rh = tape.mul(r, hn);
                let n = tape.add(inn, rh);
                let n = tape.tanh(n);
                let d = tape.sub(h, n);
                let zd = tape.mul(z, d);
                h = tape.add(n, zd);
            }
        }
        outs.push(tape.reshape(h, &[b, 1, hidden]));
    }
    tape.concat(&outs, 1)
}

// -------------------------------------------------------------------------------------------------
// Decoder-only transformer

#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub max_positions: usize,
    pub rope_theta: f64,
    pub eps: f32,
    pub tied: bool,
    pub attn_bias: bool,
    pub act: Act,
    pub dropout: f32,
    pub model_type: String,
}

impl DecoderConfig {
    pub fn from_json(c: &Json) -> Result<DecoderConfig> {
        let u = |k: &str| c.get(k).and_then(Json::as_i64).map(|v| v as usize);
        let hidden = u("hidden_size").ok_or_else(|| Error::new("config: hidden_size is missing"))?;
        let heads = u("num_attention_heads").unwrap_or(4);
        let model_type = c.get("model_type").and_then(Json::as_str).unwrap_or("llama").to_string();
        if !matches!(model_type.as_str(), "llama" | "qwen2" | "mistral") {
            bail!("Training builds Llama-style decoders (llama, qwen2, mistral); this config is \"{model_type}\".");
        }
        let theta = c.get("rope_theta").and_then(Json::as_f64).or_else(|| c.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Json::as_f64)).unwrap_or(10000.0);
        Ok(DecoderConfig {
            vocab: u("vocab_size").unwrap_or(256),
            hidden,
            layers: u("num_hidden_layers").unwrap_or(2),
            heads,
            kv_heads: u("num_key_value_heads").unwrap_or(heads),
            head_dim: u("head_dim").unwrap_or(hidden / heads),
            ff: u("intermediate_size").unwrap_or(hidden * 4),
            max_positions: u("max_position_embeddings").unwrap_or(2048),
            rope_theta: theta,
            eps: c.get("rms_norm_eps").and_then(Json::as_f64).unwrap_or(1e-6) as f32,
            tied: c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false),
            attn_bias: c.get("attention_bias").and_then(Json::as_bool).unwrap_or(model_type == "qwen2"),
            act: Act::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or("silu")),
            dropout: c.get("dropout").and_then(Json::as_f64).unwrap_or(0.0) as f32,
            model_type,
        })
    }
    pub fn to_json(&self) -> Json {
        modeldive_core::obj! {
            "architectures" => Json::Array(vec![Json::from(if self.model_type == "qwen2" { "Qwen2ForCausalLM" } else { "LlamaForCausalLM" })]),
            "model_type" => self.model_type.as_str(), "vocab_size" => self.vocab, "hidden_size" => self.hidden,
            "num_hidden_layers" => self.layers, "num_attention_heads" => self.heads, "num_key_value_heads" => self.kv_heads,
            "head_dim" => self.head_dim, "intermediate_size" => self.ff, "max_position_embeddings" => self.max_positions,
            "rope_theta" => self.rope_theta, "rms_norm_eps" => self.eps as f64, "tie_word_embeddings" => self.tied,
            "attention_bias" => self.attn_bias, "hidden_act" => self.act.name(), "torch_dtype" => "float32",
        }
    }
    pub fn inv_freq(&self) -> Vec<f64> {
        // As transformers computes it: in float32.
        (0..self.head_dim / 2).map(|i| (1.0f32 / (self.rope_theta as f32).powf((2 * i) as f32 / self.head_dim as f32)) as f64).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Decoder {
    pub cfg: DecoderConfig,
    pub embed: usize,
    pub blocks: Vec<[Option<usize>; 12]>,
    pub norm: usize,
    pub head: Option<usize>,
}

// Block slots: 0 attn norm, 1 q, 2 k, 3 v, 4 o, 5 ff norm, 6 gate, 7 up, 8 down, 9 q bias, 10 k bias, 11 v bias.
impl Decoder {
    pub fn new(cfg: DecoderConfig, params: &mut Params, rng: &mut Rng) -> Decoder {
        let std = 0.02;
        let (d, hd) = (cfg.hidden, cfg.head_dim);
        let embed = params.normal("model.embed_tokens.weight", &[cfg.vocab, d], std, rng);
        let mut blocks = Vec::new();
        for l in 0..cfg.layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            let mut b = [None; 12];
            b[0] = Some(params.constant(&p("input_layernorm.weight"), &[d], 1.0));
            b[1] = Some(params.normal(&p("self_attn.q_proj.weight"), &[cfg.heads * hd, d], std, rng));
            b[2] = Some(params.normal(&p("self_attn.k_proj.weight"), &[cfg.kv_heads * hd, d], std, rng));
            b[3] = Some(params.normal(&p("self_attn.v_proj.weight"), &[cfg.kv_heads * hd, d], std, rng));
            b[4] = Some(params.normal(&p("self_attn.o_proj.weight"), &[d, cfg.heads * hd], std, rng));
            b[5] = Some(params.constant(&p("post_attention_layernorm.weight"), &[d], 1.0));
            b[6] = Some(params.normal(&p("mlp.gate_proj.weight"), &[cfg.ff, d], std, rng));
            b[7] = Some(params.normal(&p("mlp.up_proj.weight"), &[cfg.ff, d], std, rng));
            b[8] = Some(params.normal(&p("mlp.down_proj.weight"), &[d, cfg.ff], std, rng));
            if cfg.attn_bias {
                b[9] = Some(params.constant(&p("self_attn.q_proj.bias"), &[cfg.heads * hd], 0.0));
                b[10] = Some(params.constant(&p("self_attn.k_proj.bias"), &[cfg.kv_heads * hd], 0.0));
                b[11] = Some(params.constant(&p("self_attn.v_proj.bias"), &[cfg.kv_heads * hd], 0.0));
            }
            blocks.push(b);
        }
        let norm = params.constant("model.norm.weight", &[d], 1.0);
        let head = if cfg.tied { None } else { Some(params.normal("lm_head.weight", &[cfg.vocab, d], std, rng)) };
        Decoder { cfg, embed, blocks, norm, head }
    }

    /// Logits `[B, T, V]` for token ids `[B, T]`. `taps` gets (layer, residual output) pairs.
    pub fn forward(&self, tape: &mut Tape, params: &Params, ids: &[usize], b: usize, t: usize, taps: &mut Vec<(usize, Id)>) -> Id {
        let c = &self.cfg;
        let inv = c.inv_freq();
        let e = params.on(tape, self.embed);
        let mut h = tape.embedding(e, ids, &[b, t]);
        h = tape.dropout(h, c.dropout);
        for (l, s) in self.blocks.iter().enumerate() {
            let on = |tape: &mut Tape, i: usize| s[i].map(|p| params.on(tape, p));
            let w0 = on(tape, 0);
            let x = tape.rms_norm(h, w0, c.eps, false);
            let (wq, wk, wv, wo) = (on(tape, 1).unwrap(), on(tape, 2).unwrap(), on(tape, 3).unwrap(), on(tape, 4).unwrap());
            let (bq, bk, bv) = (on(tape, 9), on(tape, 10), on(tape, 11));
            let q = tape.linear(x, wq, bq);
            let k = tape.linear(x, wk, bk);
            let v = tape.linear(x, wv, bv);
            let q = tape.rope(q, c.heads, c.head_dim, &inv, 1.0, 0, RopeStyle::Half);
            let k = tape.rope(k, c.kv_heads, c.head_dim, &inv, 1.0, 0, RopeStyle::Half);
            let a = tape.attention(q, k, v, c.heads, c.kv_heads, true, None);
            let a = tape.linear(a, wo, None);
            let a = tape.dropout(a, c.dropout);
            h = tape.add(h, a);
            let w5 = on(tape, 5);
            let x = tape.rms_norm(h, w5, c.eps, false);
            let (wg, wu, wd) = (on(tape, 6).unwrap(), on(tape, 7).unwrap(), on(tape, 8).unwrap());
            let g = tape.linear(x, wg, None);
            let g = tape.act(g, c.act);
            let u = tape.linear(x, wu, None);
            let m = tape.mul(g, u);
            let m = tape.linear(m, wd, None);
            let m = tape.dropout(m, c.dropout);
            h = tape.add(h, m);
            taps.push((l, h));
        }
        let wn = params.on(tape, self.norm);
        let h = tape.rms_norm(h, Some(wn), c.eps, false);
        let wh = params.on(tape, self.head.unwrap_or(self.embed));
        tape.linear(h, wh, None)
    }
}
