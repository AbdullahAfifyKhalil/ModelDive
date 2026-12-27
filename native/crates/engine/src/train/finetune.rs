//! Fine-tuning a loaded language model with LoRA adapters (QLoRA when the base is quantised:
//! the frozen products dequantise row blocks on the fly), supervised (SFT, loss on assistant /
//! completion tokens) or by preference (DPO with the frozen base as the reference, SimPO, ORPO).
//!
//! Memory savers: activation checkpointing per block (keep only each block's input, recompute
//! the block in the backward pass: identical gradients), bf16 storage of those checkpoints
//! (approximate), gradient accumulation, and sequence packing ("wrapped": examples concatenated
//! and cut into windows, as TRL's `packing_strategy="wrapped"`).

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use modeldive_core::{bail, obj, Error, Json, Result};

use super::llm::{self, Role};
use super::lora::{Adapter, LoraConfig};
use super::optim::{config_from, Optimizer, Schedule};
use super::params::Rng;
use super::run::{argmax, Control};
use super::tape::{Id, Tape};
use crate::linear::Linear;
use crate::model::{Controls, Model, Record, Trace};
use crate::template::{self, Message};
use crate::Tokenizer;

// -------------------------------------------------------------------------------------------------
// Data

/// One training sequence: token ids and labels aligned with them (Hugging Face convention:
/// `labels[t]` is the token at t, -100 = not scored; the shift happens in the loss).
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    pub ids: Vec<u32>,
    pub labels: Vec<i64>,
}

impl Example {
    /// Targets per position after the causal shift (`targets[t] = labels[t + 1]`).
    pub fn targets(&self) -> Vec<i64> {
        let n = self.ids.len();
        (0..n).map(|t| if t + 1 < n { self.labels[t + 1] } else { -100 }).collect()
    }
    pub fn scored(&self) -> usize {
        self.labels.iter().skip(1).filter(|&&l| l >= 0).count()
    }
    /// Document ids and per-document RoPE positions when the sequence contains packed
    /// document boundaries (marked by `labels[j] == -1` for `j > 0`). Returns `None` for
    /// single-document sequences.
    pub fn doc_layout(&self) -> Option<(Vec<u32>, Vec<usize>)> {
        if !self.labels.iter().skip(1).any(|&l| l == -1) {
            return None;
        }
        let n = self.ids.len();
        let mut doc_ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut doc = 0u32;
        let mut pos = 0usize;
        for i in 0..n {
            if i > 0 && self.labels.get(i).copied() == Some(-1) {
                doc += 1;
                pos = 0;
            }
            doc_ids.push(doc);
            positions.push(pos);
            pos += 1;
        }
        Some((doc_ids, positions))
    }
    fn truncate(&mut self, n: usize) {
        self.ids.truncate(n);
        self.labels.truncate(n);
    }
}

/// A preference pair: the same prompt with a chosen and a rejected completion.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub chosen: Example,
    pub rejected: Example,
}

#[derive(Debug, Clone)]
pub enum Dataset {
    Sft(Vec<Example>),
    Pref(Vec<Pair>),
}

impl Dataset {
    pub fn len(&self) -> usize {
        match self {
            Dataset::Sft(v) => v.len(),
            Dataset::Pref(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn tokens(&self) -> usize {
        match self {
            Dataset::Sft(v) => v.iter().map(|e| e.ids.len()).sum(),
            Dataset::Pref(v) => v.iter().map(|p| p.chosen.ids.len() + p.rejected.ids.len()).sum(),
        }
    }
    fn split(self, val: f64, seed: u64) -> (Dataset, Dataset) {
        fn part<T: Clone>(v: Vec<T>, val: f64, seed: u64) -> (Vec<T>, Vec<T>) {
            let n = v.len();
            let nv = if n >= 4 { ((n as f64 * val).round() as usize).min(n / 2) } else { 0 };
            let order = Rng::new(seed ^ 0x5911).permutation(n);
            let (mut tr, mut va) = (Vec::new(), Vec::new());
            for (k, &i) in order.iter().enumerate() {
                if k < nv {
                    va.push(v[i].clone());
                } else {
                    tr.push(v[i].clone());
                }
            }
            (tr, va)
        }
        match self {
            Dataset::Sft(v) => {
                let (a, b) = part(v, val, seed);
                (Dataset::Sft(a), Dataset::Sft(b))
            }
            Dataset::Pref(v) => {
                let (a, b) = part(v, val, seed);
                (Dataset::Pref(a), Dataset::Pref(b))
            }
        }
    }
}

/// The tokenizer and chat template of the base model.
pub struct Chat<'t> {
    pub tok: &'t Tokenizer,
    pub template: Option<String>,
}

fn messages_of(j: &Json) -> Option<Vec<Message>> {
    let a = j.as_array()?;
    let mut out = Vec::new();
    for m in a {
        let role = m.get("role").or_else(|| m.get("from")).and_then(Json::as_str)?;
        let content = m.get("content").or_else(|| m.get("value")).and_then(Json::as_str).unwrap_or("");
        let role = match role {
            "human" | "user" => "user",
            "gpt" | "assistant" | "bot" | "model" => "assistant",
            "system" => "system",
            other => other,
        };
        out.push(Message { role: role.into(), content: content.into() });
    }
    Some(out)
}

impl Chat<'_> {
    pub fn eos(&self) -> Option<u32> {
        self.tok.eos.first().copied()
    }
    fn bos_str(&self) -> String {
        self.tok.bos.map(|b| self.tok.token(b).to_string()).unwrap_or_default()
    }
    fn eos_str(&self) -> String {
        self.eos().map(|b| self.tok.token(b).to_string()).unwrap_or_default()
    }
    /// The conversation as the model's chat template renders it.
    pub fn render(&self, msgs: &[Message], add_generation_prompt: bool) -> Result<String> {
        match &self.template {
            Some(t) => template::chat(t, msgs, add_generation_prompt, &self.bos_str(), &self.eos_str(), &[]),
            None => {
                // No template: a plain "role: content" layout.
                let mut s = String::new();
                for m in msgs {
                    s.push_str(&format!("{}: {}\n", m.role, m.content));
                }
                if add_generation_prompt {
                    s.push_str("assistant: ");
                }
                Ok(s)
            }
        }
    }
    /// Tokens of rendered chat text (special tokens in the text, no extra BOS: as
    /// `apply_chat_template(tokenize=True)`).
    pub fn ids_chat(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }
    /// Tokens of plain text with the tokenizer's own special tokens (as `tokenizer(text)`).
    pub fn ids_text(&self, text: &str) -> Vec<u32> {
        self.tok.with_start(self.tok.encode(text))
    }

    /// A conversation with loss on the assistant turns (`assistant_only`) or on every token.
    /// Each assistant turn's span is found as TRL finds a completion: the tokens of the
    /// conversation up to and including that turn, after the tokens of the conversation before
    /// it with the generation prompt.
    pub fn conversation(&self, msgs: &[Message], assistant_only: bool) -> Result<Example> {
        let full = self.ids_chat(&self.render(msgs, false)?);
        let mut labels: Vec<i64> = if assistant_only { vec![-100; full.len()] } else { full.iter().map(|&v| v as i64).collect() };
        if assistant_only {
            for i in 0..msgs.len() {
                if msgs[i].role != "assistant" {
                    continue;
                }
                let start = if i == 0 { 0 } else { self.ids_chat(&self.render(&msgs[..i], true)?).len() };
                let end = self.ids_chat(&self.render(&msgs[..=i], false)?).len().min(full.len());
                for t in start.min(end)..end {
                    labels[t] = full[t] as i64;
                }
            }
        }
        Ok(Example { ids: full, labels })
    }

    /// Plain text with EOS appended unless it already ends with it (TRL's `add_eos`).
    fn with_eos(&self, text: &str) -> String {
        let e = self.eos_str();
        if e.is_empty() || text.ends_with(&e) {
            text.to_string()
        } else {
            format!("{text}{e}")
        }
    }

    /// (prompt ids, prompt + completion ids) as TRL tokenises them: conversational rows through
    /// the chat template (generation prompt after the prompt), plain rows as text with EOS
    /// after the completion.
    fn prompt_and_full(&self, prompt: &Json, completion: &Json) -> Result<(Vec<u32>, Vec<u32>)> {
        match (messages_of(prompt), messages_of(completion)) {
            (Some(p), Some(c)) => {
                let pi = self.ids_chat(&self.render(&p, true)?);
                let mut both = p.clone();
                both.extend(c);
                Ok((pi, self.ids_chat(&self.render(&both, false)?)))
            }
            _ => {
                let (p, c) = (prompt.as_str().unwrap_or(""), completion.as_str().unwrap_or(""));
                Ok((self.ids_text(p), self.ids_text(&format!("{p}{}", self.with_eos(c)))))
            }
        }
    }

    /// A prompt-completion row (TRL's SFT tokenisation): loss from where the tokenised prompt
    /// and prompt + completion diverge (`common_prefix_length`).
    pub fn prompt_completion(&self, prompt: &Json, completion: &Json, mask_prompt: bool) -> Result<Example> {
        let (p_ids, all) = self.prompt_and_full(prompt, completion)?;
        let k = common_prefix(&p_ids, &all);
        let labels = all.iter().enumerate().map(|(t, &v)| if mask_prompt && t < k { -100 } else { v as i64 }).collect();
        Ok(Example { ids: all, labels })
    }

    /// A preference row as TRL's DPO tokenises it: prompt + chosen and prompt + rejected in
    /// full, the prompt ending where either diverges from the tokenised prompt.
    pub fn pair(&self, prompt: &Json, chosen: &Json, rejected: &Json) -> Result<Pair> {
        let (p_ids, c_all) = self.prompt_and_full(prompt, chosen)?;
        let (_, r_all) = self.prompt_and_full(prompt, rejected)?;
        let k = common_prefix(&p_ids, &c_all).min(common_prefix(&p_ids, &r_all));
        let side = |all: Vec<u32>| -> Example {
            let labels = all.iter().enumerate().map(|(t, &v)| if t < k { -100 } else { v as i64 }).collect();
            Example { ids: all, labels }
        };
        Ok(Pair { chosen: side(c_all), rejected: side(r_all) })
    }

    /// One dataset row in any supported shape.
    pub fn row(&self, j: &Json, assistant_only: bool) -> Result<Option<Either>> {
        if let (Some(c), Some(r)) = (j.get("chosen"), j.get("rejected")) {
            if j.get("prompt").is_none() {
                // Implicit prompt (UltraFeedback-style): the shared leading messages.
                if let (Some(ca), Some(ra)) = (c.as_array(), r.as_array()) {
                    let k = ca.iter().zip(ra).take_while(|(a, b)| a == b).count();
                    if k > 0 {
                        let (p, c, r) = (Json::Array(ca[..k].to_vec()), Json::Array(ca[k..].to_vec()), Json::Array(ra[k..].to_vec()));
                        return Ok(Some(Either::Pair(self.pair(&p, &c, &r)?)));
                    }
                }
            }
            let p = j.get("prompt").cloned().unwrap_or(Json::from(""));
            return Ok(Some(Either::Pair(self.pair(&p, c, r)?)));
        }
        if let Some(m) = j.get("messages").or_else(|| j.get("conversations")).and_then(messages_of) {
            return Ok(Some(Either::One(self.conversation(&m, assistant_only)?)));
        }
        if let (Some(p), Some(c)) = (j.get("prompt"), j.get("completion")) {
            return Ok(Some(Either::One(self.prompt_completion(p, c, assistant_only)?)));
        }
        if let (Some(ins), Some(out)) = (j.get("instruction").and_then(Json::as_str), j.get("output").or_else(|| j.get("response")).and_then(Json::as_str)) {
            // Alpaca: instruction (+ input) as the user turn, output as the assistant turn.
            let inp = j.get("input").and_then(Json::as_str).unwrap_or("");
            let user = if inp.trim().is_empty() { ins.to_string() } else { format!("{ins}\n\n{inp}") };
            let msgs = vec![Message { role: "user".into(), content: user }, Message { role: "assistant".into(), content: out.into() }];
            return Ok(Some(Either::One(self.conversation(&msgs, assistant_only)?)));
        }
        if let Some(t) = j.get("text").and_then(Json::as_str) {
            let ids = self.ids_text(&self.with_eos(t));
            let labels = ids.iter().map(|&v| v as i64).collect();
            return Ok(Some(Either::One(Example { ids, labels })));
        }
        Ok(None)
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub enum Either {
    One(Example),
    Pair(Pair),
}

/// Rows of a JSON array / JSONL file, or the datasets-server `rows` response.
pub fn read_rows(path: &Path) -> Result<Vec<Json>> {
    let text = std::fs::read_to_string(path)?;
    let t = text.trim_start();
    if t.starts_with('[') || t.starts_with('{') && !t.contains("}\n{") {
        if let Ok(j) = Json::parse(t) {
            if let Some(a) = j.as_array() {
                return Ok(a.to_vec());
            }
            if let Some(rows) = j.get("rows").and_then(Json::as_array) {
                return Ok(rows.iter().map(|r| r.get("row").cloned().unwrap_or_else(|| r.clone())).collect());
            }
            return Ok(vec![j]);
        }
    }
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(Json::parse(line).map_err(|e| Error::new(format!("{}: line {}: {e}", path.display(), i + 1)))?);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct DataOpts {
    pub rows: usize,
    pub seq_len: usize,
    pub assistant_only: bool,
    pub pack: bool,
    pub val_fraction: f64,
    pub seed: u64,
}

impl Default for DataOpts {
    fn default() -> Self {
        DataOpts { rows: 0, seq_len: 512, assistant_only: true, pack: false, val_fraction: 0.05, seed: 0 }
    }
}

/// Wrapped packing: examples concatenated and cut into `seq_len` windows. Each internal
/// document boundary (`j > 0`) has `labels[j] = -1` so the cross-document transition is never
/// scored and `pass` applies a block-diagonal document attention mask plus per-document RoPE
/// position resets.
pub fn pack(examples: &[Example], seq_len: usize) -> Vec<Example> {
    let seq_len = seq_len.max(2);
    let mut ids = Vec::new();
    let mut labels = Vec::new();
    let mut starts = Vec::new();
    for e in examples {
        if e.ids.is_empty() {
            continue;
        }
        for (j, (&id, &lbl)) in e.ids.iter().zip(&e.labels).enumerate() {
            ids.push(id);
            labels.push(lbl);
            starts.push(j == 0);
        }
    }
    let mut out = Vec::new();
    let mut off = 0;
    while off < ids.len() {
        let end = (off + seq_len).min(ids.len());
        if end - off >= 2 {
            let mut l = labels[off..end].to_vec();
            for j in 1..l.len() {
                if starts[off + j] {
                    l[j] = -1;
                }
            }
            if l[0] == -1 {
                l[0] = -100;
            }
            out.push(Example { ids: ids[off..end].to_vec(), labels: l });
        }
        off = end;
    }
    out
}

/// A dataset file → training and validation sets.
pub fn load_data(path: &Path, chat: &Chat, o: &DataOpts) -> Result<(Dataset, Dataset)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let mut sft = Vec::new();
    let mut pref = Vec::new();
    if ext == "txt" || ext == "md" {
        let text = std::fs::read_to_string(path)?;
        let ids = chat.ids_text(&text);
        for w in ids.chunks(o.seq_len.max(2)) {
            if w.len() >= 2 {
                sft.push(Example { ids: w.to_vec(), labels: w.iter().map(|&v| v as i64).collect() });
            }
        }
    } else {
        let rows = read_rows(path)?;
        for r in rows.iter().take(if o.rows > 0 { o.rows } else { usize::MAX }) {
            match chat.row(r, o.assistant_only)? {
                Some(Either::One(mut e)) => {
                    e.truncate(o.seq_len);
                    if e.scored() > 0 {
                        sft.push(e);
                    }
                }
                Some(Either::Pair(mut p)) => {
                    p.chosen.truncate(o.seq_len);
                    p.rejected.truncate(o.seq_len);
                    if p.chosen.scored() > 0 && p.rejected.scored() > 0 {
                        pref.push(p);
                    }
                }
                None => {}
            }
        }
    }
    let data = if !pref.is_empty() {
        Dataset::Pref(pref)
    } else if o.pack {
        Dataset::Sft(pack(&sft, o.seq_len))
    } else {
        Dataset::Sft(sft)
    };
    if data.is_empty() {
        bail!("{}: no usable rows (expected messages / conversations, prompt + completion, instruction + output, prompt + chosen + rejected, or text)", path.display());
    }
    Ok(data.split(o.val_fraction, o.seed))
}

// -------------------------------------------------------------------------------------------------
// Forward / backward of one sequence

#[derive(Debug, Clone, Copy)]
pub struct PassOpts {
    /// Activation checkpointing per block.
    pub ckpt: bool,
    /// Keep the checkpoints in bf16 (approximate gradients).
    pub half: bool,
    /// Training mode (adapter dropout on).
    pub train: bool,
    /// Use the adapters (off = the frozen base).
    pub adapter: bool,
    pub seed: u64,
}

fn layer_seed(seed: u64, l: usize) -> u64 {
    (seed ^ ((l as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))) | 1
}

fn f32_to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|&x| {
            let b = x.to_bits();
            if (b & 0x7fff_ffff) > 0x7f80_0000 {
                return ((b >> 16) | 0x0040) as u16;
            }
            (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
        })
        .collect()
}

fn bf16_to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect()
}

enum SavedAct {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

impl SavedAct {
    fn from_f32(v: Vec<f32>, half: bool) -> SavedAct {
        if half {
            SavedAct::Bf16(f32_to_bf16(&v))
        } else {
            SavedAct::F32(v)
        }
    }
    fn to_f32(&self) -> Vec<f32> {
        match self {
            SavedAct::F32(v) => v.clone(),
            SavedAct::Bf16(v) => bf16_to_f32(v),
        }
    }
    fn bytes(&self) -> usize {
        match self {
            SavedAct::F32(v) => v.len() * 4,
            SavedAct::Bf16(v) => v.len() * 2,
        }
    }
}

enum Kind<'a> {
    Full { tape: Tape<'a>, loss: Id },
    Ckpt { hs: Vec<SavedAct>, doc_layout: Option<(Vec<u32>, Vec<usize>)>, tail: Tape<'a>, hin: Id, loss: Id },
}

/// One sequence through the model with its tape (or checkpoints) kept for the backward pass.
pub struct Pass<'a> {
    model: &'a Model,
    ids_len: usize,
    opts: PassOpts,
    /// Σ log p(label) over scored positions, and their count.
    pub logp: f64,
    pub n: usize,
    /// Activation bytes held at the peak of this pass.
    pub peak: usize,
    /// Largest one-block tape, the tail tape (head + loss), checkpoints held (ckpt mode).
    pub block_bytes: usize,
    pub tail_bytes: usize,
    pub held_bytes: usize,
    kind: Kind<'a>,
}

fn hook_for<'h, 'a>(ad: &'h Adapter, on: bool) -> impl FnMut(&mut Tape<'a>, usize, Role, Id, &'a Linear) -> Id + 'h {
    move |t, l, r, x, w| if on { ad.project(t, l, r, x, w) } else { t.frozen(x, w) }
}

/// Forward pass of `ex`; keeps what the backward pass needs.
pub fn pass<'a>(model: &'a Model, ad: &Adapter, ex: &Example, o: PassOpts) -> Result<Pass<'a>> {
    if !super::engine_grad::supported(model) {
        bail!("This model's layer kinds are not covered by the training tape yet");
    }
    let t = ex.ids.len();
    let d = model.hidden;
    let targets = ex.targets();
    let n = targets.iter().filter(|&&v| v >= 0).count();
    let doc_layout = ex.doc_layout();
    let doc_ids = doc_layout.as_ref().map(|(d, _)| d.as_slice());
    let positions = doc_layout.as_ref().map(|(_, p)| p.as_slice());
    let rows = llm::embed_rows(model, &ex.ids);
    let mut hook = hook_for(ad, o.adapter);
    let unsupported = || Error::new("A layer of this model is not covered by the training tape (sliding window shorter than the sequence?)");
    if !o.ckpt {
        let mut tape = Tape::new();
        tape.training = o.train;
        let r = tape.input(rows, &[t, d]);
        let mut h = llm::prelude_packed(&mut tape, model, r, t, positions);
        for l in 0..model.blocks.len() {
            tape.seed(layer_seed(o.seed, l));
            h = llm::block_packed(&mut tape, model, l, h, t, positions, doc_ids, &mut hook).ok_or_else(unsupported)?;
        }
        let logits = llm::tail(&mut tape, model, h);
        let loss = tape.cross_entropy(logits, &targets);
        let logp = -(tape.scalar(loss) as f64) * n as f64;
        let peak = tape.bytes();
        return Ok(Pass { model, ids_len: t, opts: o, logp, n, peak, block_bytes: 0, tail_bytes: 0, held_bytes: 0, kind: Kind::Full { tape, loss } });
    }
    let mut hs: Vec<SavedAct> = Vec::with_capacity(model.blocks.len() + 1);
    let mut peak = 0usize;
    let mut cur: Vec<f32> = {
        let mut tape = Tape::no_grad();
        let r = tape.input(rows, &[t, d]);
        let h = llm::prelude_packed(&mut tape, model, r, t, positions);
        let v = tape.value(h).to_vec();
        let saved = SavedAct::from_f32(v, o.half);
        let next = saved.to_f32();
        hs.push(saved);
        next
    };
    for l in 0..model.blocks.len() {
        let mut tape = Tape::no_grad();
        tape.training = o.train;
        tape.seed(layer_seed(o.seed, l));
        let x = tape.input(cur, &[t, d]);
        let y = llm::block_packed(&mut tape, model, l, x, t, positions, doc_ids, &mut hook).ok_or_else(unsupported)?;
        peak = peak.max(tape.bytes());
        let v = tape.value(y).to_vec();
        let saved = SavedAct::from_f32(v, o.half);
        cur = saved.to_f32();
        if l + 1 < model.blocks.len() {
            hs.push(saved);
        }
    }
    let mut tail = Tape::new();
    tail.training = o.train;
    let hin = tail.var(cur, &[t, d]);
    let logits = llm::tail(&mut tail, model, hin);
    let loss = tail.cross_entropy(logits, &targets);
    let logp = -(tail.scalar(loss) as f64) * n as f64;
    let held: usize = hs.iter().map(SavedAct::bytes).sum();
    let block_bytes = peak;
    let tail_bytes = tail.bytes();
    peak = held + peak.max(tail_bytes);
    Ok(Pass { model, ids_len: t, opts: o, logp, n, peak, block_bytes, tail_bytes, held_bytes: held, kind: Kind::Ckpt { hs, doc_layout, tail, hin, loss } })
}

impl Pass<'_> {
    /// Back-propagates `coef = ∂L/∂(Σ log p)` into the adapters' gradients.
    pub fn backward(self, ad: &mut Adapter, coef: f32) -> Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        // The loss node is the mean cross-entropy = −Σ log p / n.
        let seed = -coef * self.n as f32;
        match self.kind {
            Kind::Full { tape, loss } => {
                let mut g = tape.backward_with(loss, vec![seed]);
                ad.params.accumulate(&tape, &mut g, 1.0);
            }
            Kind::Ckpt { hs, doc_layout, tail, hin, loss } => {
                let (model, t, d, o) = (self.model, self.ids_len, self.model.hidden, self.opts);
                let doc_ids = doc_layout.as_ref().map(|(d, _)| d.as_slice());
                let positions = doc_layout.as_ref().map(|(_, p)| p.as_slice());
                let mut g = tail.backward_with(loss, vec![seed]);
                let mut dh = g.take(hin).unwrap_or_else(|| vec![0.0; t * d]);
                drop(tail);
                for l in (0..model.blocks.len()).rev() {
                    let mut tape = Tape::new();
                    tape.training = o.train;
                    tape.seed(layer_seed(o.seed, l));
                    let h_in = hs[l].to_f32();
                    let x = if l == 0 { tape.input(h_in, &[t, d]) } else { tape.var(h_in, &[t, d]) };
                    let y = {
                        let mut hook = hook_for(ad, o.adapter);
                        llm::block_packed(&mut tape, model, l, x, t, positions, doc_ids, &mut hook).ok_or_else(|| Error::new("unsupported block"))?
                    };
                    let mut g = tape.backward_with(y, dh);
                    ad.params.accumulate(&tape, &mut g, 1.0);
                    dh = g.take(x).unwrap_or_else(|| vec![0.0; t * d]);
                }
            }
        }
        Ok(())
    }
}

/// Σ log p and the count without keeping anything (evaluation, the DPO reference).
pub fn logp_only(model: &Model, ad: &Adapter, ex: &Example, adapter: bool) -> Result<(f64, usize)> {
    if !super::engine_grad::supported(model) {
        bail!("This model's layer kinds are not covered by the training tape yet");
    }
    let t = ex.ids.len();
    let d = model.hidden;
    let targets = ex.targets();
    let n = targets.iter().filter(|&&v| v >= 0).count();
    let doc_layout = ex.doc_layout();
    let doc_ids = doc_layout.as_ref().map(|(d, _)| d.as_slice());
    let positions = doc_layout.as_ref().map(|(_, p)| p.as_slice());
    let rows = llm::embed_rows(model, &ex.ids);
    let mut hook = hook_for(ad, adapter);
    let unsupported = || Error::new("A layer of this model is not covered by the training tape (sliding window shorter than the sequence?)");
    let mut cur: Vec<f32> = {
        let mut tape = Tape::no_grad();
        let r = tape.input(rows, &[t, d]);
        let h = llm::prelude_packed(&mut tape, model, r, t, positions);
        tape.value(h).to_vec()
    };
    for l in 0..model.blocks.len() {
        let mut tape = Tape::no_grad();
        let x = tape.input(cur, &[t, d]);
        let y = llm::block_packed(&mut tape, model, l, x, t, positions, doc_ids, &mut hook).ok_or_else(unsupported)?;
        cur = tape.value(y).to_vec();
    }
    let mut tail = Tape::no_grad();
    let hin = tail.input(cur, &[t, d]);
    let logits = llm::tail(&mut tail, model, hin);
    let loss = tail.cross_entropy(logits, &targets);
    let logp = -(tail.scalar(loss) as f64) * n as f64;
    Ok((logp, n))
}

// -------------------------------------------------------------------------------------------------
// Preference losses

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PrefLoss {
    /// DPO (sigmoid): −log σ(β((πc − rc) − (πr − rr))) with sums of log-probabilities.
    Dpo { beta: f32 },
    /// SimPO: −log σ(β(πc/|c| − πr/|r|) − γ), no reference.
    Simpo { beta: f32, gamma: f32 },
    /// ORPO: NLL(chosen) − λ log σ(log-odds(chosen) − log-odds(rejected)) on mean log-probs.
    Orpo { lambda: f32 },
}

impl PrefLoss {
    pub fn needs_reference(self) -> bool {
        matches!(self, PrefLoss::Dpo { .. })
    }
    pub fn name(self) -> &'static str {
        match self {
            PrefLoss::Dpo { .. } => "dpo",
            PrefLoss::Simpo { .. } => "simpo",
            PrefLoss::Orpo { .. } => "orpo",
        }
    }
}

fn log_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        -(-z).exp().ln_1p()
    } else {
        z - z.exp().ln_1p()
    }
}
fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Per-pair inputs to a preference loss.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairLogps {
    pub pc: f64,
    pub pr: f64,
    pub nc: usize,
    pub nr: usize,
    pub rc: f64,
    pub rr: f64,
}

fn pref_pair(kind: PrefLoss, p: PairLogps, m: f64, nc_total: usize) -> (f64, (f64, f64), (f64, f64)) {
    match kind {
        PrefLoss::Dpo { beta } => {
            let b = beta as f64;
            let z = b * ((p.pc - p.rc) - (p.pr - p.rr));
            let loss = -log_sigmoid(z) / m;
            let k = -b * sigmoid(-z) / m;
            (loss, (k, -k), (b * (p.pc - p.rc), b * (p.pr - p.rr)))
        }
        PrefLoss::Simpo { beta, gamma } => {
            let (b, g) = (beta as f64, gamma as f64);
            let (ac, ar) = (p.pc / p.nc.max(1) as f64, p.pr / p.nr.max(1) as f64);
            let z = b * (ac - ar) - g;
            let loss = -log_sigmoid(z) / m;
            let k = -b * sigmoid(-z) / m;
            (loss, (k / p.nc.max(1) as f64, -k / p.nr.max(1) as f64), (b * ac, b * ar))
        }
        PrefLoss::Orpo { lambda } => {
            let l = lambda as f64;
            const CLAMP: f64 = -1e-6;
            let raw_ac = p.pc / p.nc.max(1) as f64;
            let raw_ar = p.pr / p.nr.max(1) as f64;
            // Clamp log-probs away from 0.0 so `1.0 - exp(a)` never divides by zero or yields -Inf.
            let ac = raw_ac.min(CLAMP);
            let ar = raw_ar.min(CLAMP);
            // log odds = log p − log(1 − p) with p = exp(mean log-prob).
            let lo = (ac - (-ac.exp()).ln_1p()) - (ar - (-ar.exp()).ln_1p());
            let loss = -l * log_sigmoid(lo) / m - p.pc / nc_total.max(1) as f64;
            let k = -l * sigmoid(-lo) / m;
            // Subgradient of `min(a, CLAMP)` is 0 when clamped, preventing 1/(1-exp(-1e-6)) ≈ 1e6 spikes.
            let dc = if raw_ac >= CLAMP { 0.0 } else { k / (1.0 - ac.exp()) / p.nc.max(1) as f64 };
            let dr = if raw_ar >= CLAMP { 0.0 } else { -k / (1.0 - ar.exp()) / p.nr.max(1) as f64 };
            (loss, (dc - 1.0 / nc_total.max(1) as f64, dr), (l * ac, l * ar))
        }
    }
}

/// Loss over a batch of pairs and ∂L/∂(Σ log p) for each pair's chosen and rejected sequence,
/// plus (chosen reward, rejected reward) per pair (TRL's `rewards/*`).
pub fn pref_loss(kind: PrefLoss, pairs: &[PairLogps]) -> (f64, Vec<(f64, f64)>, Vec<(f64, f64)>) {
    let m = pairs.len().max(1) as f64;
    let nc_total: usize = pairs.iter().map(|p| p.nc).sum();
    let mut loss = 0.0;
    let mut coefs = Vec::with_capacity(pairs.len());
    let mut rewards = Vec::with_capacity(pairs.len());
    for &p in pairs {
        let (l, c, r) = pref_pair(kind, p, m, nc_total);
        loss += l;
        coefs.push(c);
        rewards.push(r);
    }
    (loss, coefs, rewards)
}

// -------------------------------------------------------------------------------------------------
// The run

#[derive(Debug, Clone)]
pub struct Recipe {
    /// lora | qlora | dpo | simpo | orpo ("qlora" = LoRA on a quantised base; same arithmetic).
    pub method: String,
    pub lora: LoraConfig,
    pub opt: super::optim::Config,
    pub schedule: Schedule,
    pub warmup: usize,
    pub steps: usize,
    pub epochs: usize,
    pub batch: usize,
    pub accum: usize,
    pub clip: f32,
    pub ckpt: bool,
    pub half_ckpt: bool,
    pub beta: f32,
    pub gamma: f32,
    pub eval_every: usize,
    pub eval_first: bool,
    pub sample_every: usize,
    pub sample_tokens: usize,
    pub save_every: usize,
    pub seed: u64,
    pub data: DataOpts,
}

impl Recipe {
    pub fn from_json(j: &Json) -> Result<Recipe> {
        super::keys::check(j, &super::keys::FINETUNE)?;
        let u = |k: &str, d: usize| j.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize).unwrap_or(d);
        let f = |k: &str, d: f32| j.get(k).and_then(Json::as_f64).map(|v| v as f32).unwrap_or(d);
        let b = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        let method = j.get("method").and_then(Json::as_str).unwrap_or("lora").to_string();
        if !matches!(method.as_str(), "lora" | "qlora" | "dpo" | "simpo" | "orpo") {
            bail!("Unknown fine-tuning method \"{method}\" (lora, qlora, dpo, simpo, orpo)");
        }
        let lora = LoraConfig::from_json(j.get("lora").unwrap_or(j));
        let mut oj = j.clone();
        if j.get("lr").is_none() {
            oj.insert("lr", if matches!(method.as_str(), "dpo" | "simpo" | "orpo") { 5e-5 } else { 2e-4 });
        }
        if j.get("weight_decay").is_none() {
            oj.insert("weight_decay", 0.0);
        }
        let seed = j.get("seed").and_then(Json::as_i64).unwrap_or(0) as u64;
        let data = DataOpts {
            rows: u("rows", 0),
            seq_len: u("seq_len", 512).max(2),
            assistant_only: j.get("mask").and_then(Json::as_str).is_none_or(|m| m != "all"),
            pack: b("pack", false),
            val_fraction: j.get("val").and_then(Json::as_f64).unwrap_or(0.05),
            seed,
        };
        Ok(Recipe {
            lora,
            opt: config_from(&oj)?,
            schedule: Schedule::from_name(j.get("schedule").and_then(Json::as_str).unwrap_or("constant")),
            warmup: u("warmup", 0),
            steps: u("steps", 0),
            epochs: u("epochs", 1).max(1),
            batch: u("batch", 1).max(1),
            accum: u("accum", 1).max(1),
            clip: f("clip", 1.0),
            ckpt: b("checkpointing", true),
            half_ckpt: b("half_checkpoints", false),
            beta: f("beta", if method == "orpo" { 0.1 } else if method == "simpo" { 2.0 } else { 0.1 }),
            gamma: f("gamma", 0.5),
            eval_every: u("eval_every", 50),
            eval_first: j.get("eval_first").and_then(Json::as_bool).unwrap_or(false),
            sample_every: u("sample_every", 0),
            sample_tokens: u("sample_tokens", 48),
            save_every: u("save_every", 0),
            seed,
            data,
            method,
        })
    }
    pub fn to_json(&self) -> Json {
        obj! {
            "method" => self.method.as_str(), "lora" => self.lora.peft_json(""), "lr" => self.opt.lr as f64, "optimizer" => self.opt.kind.name(),
            "weight_decay" => self.opt.weight_decay as f64, "schedule" => self.schedule.name(), "warmup" => self.warmup, "steps" => self.steps,
            "epochs" => self.epochs, "batch" => self.batch, "accum" => self.accum, "clip" => self.clip as f64, "checkpointing" => self.ckpt,
            "half_checkpoints" => self.half_ckpt, "beta" => self.beta as f64, "gamma" => self.gamma as f64, "seq_len" => self.data.seq_len,
            "pack" => self.data.pack, "mask" => if self.data.assistant_only { "assistant" } else { "all" }, "seed" => self.seed as i64,
        }
    }
    pub fn pref(&self) -> Option<PrefLoss> {
        match self.method.as_str() {
            "dpo" => Some(PrefLoss::Dpo { beta: self.beta }),
            "simpo" => Some(PrefLoss::Simpo { beta: self.beta, gamma: self.gamma }),
            "orpo" => Some(PrefLoss::Orpo { lambda: self.beta }),
            _ => None,
        }
    }
    pub fn per_step(&self) -> usize {
        self.batch * self.accum
    }
    pub fn total_steps(&self, n: usize) -> usize {
        if self.steps > 0 {
            self.steps
        } else {
            self.epochs * n.div_ceil(self.per_step()).max(1)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepEvent {
    pub step: usize,
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub seconds: f64,
    pub tokens: usize,
    pub peak_bytes: usize,
    /// DPO / SimPO / ORPO: mean chosen reward, rejected reward, accuracy (chosen > rejected).
    pub rewards: Option<(f32, f32, f32)>,
    /// Mean ‖s·B·A‖ per projection kind.
    pub norms: Vec<(String, f32)>,
}

#[derive(Debug, Clone)]
pub enum Event {
    Step(StepEvent),
    Eval { step: usize, loss: f32, rewards: Option<(f32, f32, f32)> },
    /// Greedy answers to the fixed prompts: (prompt, base answer at step 0 / tuned answer now).
    Samples { step: usize, texts: Vec<String> },
    Checkpoint { step: usize, path: PathBuf },
    Done { steps: usize, seconds: f64, stopped: bool },
}

/// Greedy generation with whatever adapters are installed.
pub fn generate(model: &Model, prompt: &[u32], n: usize, eos: &[u32]) -> Result<Vec<u32>> {
    let mut cache = model.new_cache();
    let mut trace = Trace::default();
    let mut logits = model.forward_last(prompt, &mut cache, &Controls::default(), Record::default(), &mut trace)?;
    let mut out = Vec::new();
    while out.len() < n {
        let v = model.vocab;
        let last = &logits[logits.len().saturating_sub(v)..];
        let next = argmax(last) as u32;
        if eos.contains(&next) {
            break;
        }
        out.push(next);
        logits = model.forward_last(&[next], &mut cache, &Controls::default(), Record::default(), &mut trace)?;
    }
    Ok(out)
}

/// Generation with this adapter installed (or without any), restoring what was installed.
pub fn generate_with(model: &Model, ad: Option<&Adapter>, prompt: &[u32], n: usize, eos: &[u32]) -> Result<Vec<u32>> {
    let before = crate::linear::adapters();
    crate::linear::set_adapters(ad.map(|a| a.deltas(model)));
    let r = generate(model, prompt, n, eos);
    crate::linear::set_adapters(before);
    r
}

/// The fine-tuning state.
pub struct Tuner<'m> {
    pub model: &'m Model,
    pub adapter: Adapter,
    pub opt: Optimizer,
    pub recipe: Recipe,
    pub step: usize,
    pub out_dir: Option<PathBuf>,
    pub base_name: String,
    pub prompts: Vec<(String, Vec<u32>)>,
    pub eos: Vec<u32>,
    /// Decodes sample answers.
    pub tok: Option<&'m Tokenizer>,
}

/// One optimiser step's statistics (before the update).
#[derive(Debug, Clone, Default)]
pub struct StepStats {
    pub loss: f64,
    pub tokens: usize,
    pub peak: usize,
    pub rewards: Option<(f32, f32, f32)>,
}

impl<'m> Tuner<'m> {
    pub fn new(model: &'m Model, recipe: Recipe) -> Result<Tuner<'m>> {
        let adapter = Adapter::new(model, recipe.lora.clone())?;
        let opt = Optimizer::new(recipe.opt.clone(), &adapter.params);
        Ok(Tuner { model, adapter, opt, recipe, step: 0, out_dir: None, base_name: String::new(), prompts: Vec::new(), eos: Vec::new(), tok: None })
    }

    fn opts(&self, micro: usize) -> PassOpts {
        PassOpts { ckpt: self.recipe.ckpt, half: self.recipe.half_ckpt, train: true, adapter: true, seed: self.recipe.seed.wrapping_mul(0x2545_f491).wrapping_add(micro as u64 * 7919 + 1) }
    }

    /// Gradients of one optimiser step over `items` (indices into the data); adds them to the
    /// adapters' stored gradients. SFT normalises by all scored tokens of the step (as
    /// transformers does with gradient accumulation).
    pub fn grads(&mut self, data: &Dataset, items: &[usize], micro: usize) -> Result<StepStats> {
        let mut st = StepStats::default();
        match data {
            Dataset::Sft(ex) => {
                let total: usize = items.iter().map(|&i| ex[i].scored()).sum::<usize>().max(1);
                for (k, &i) in items.iter().enumerate() {
                    let p = pass(self.model, &self.adapter, &ex[i], self.opts(micro + k))?;
                    st.loss += -p.logp / total as f64;
                    st.tokens += ex[i].ids.len();
                    st.peak = st.peak.max(p.peak);
                    p.backward(&mut self.adapter, -1.0 / total as f32)?;
                }
            }
            Dataset::Pref(pairs) => {
                let kind = self.recipe.pref().unwrap_or(PrefLoss::Dpo { beta: self.recipe.beta });
                let m = items.len().max(1) as f64;
                // Exact chosen-token total is known up front so ORPO (like DPO/SimPO) can backprop
                // each pair immediately and drop its [T, vocab] logits tape before the next pair.
                let nc_total: usize = items.iter().map(|&i| pairs[i].chosen.scored()).sum();
                let mut rewards = Vec::with_capacity(items.len());
                for (k, &i) in items.iter().enumerate() {
                    let pr = &pairs[i];
                    let (rc, rr) = if kind.needs_reference() {
                        (logp_only(self.model, &self.adapter, &pr.chosen, false)?.0, logp_only(self.model, &self.adapter, &pr.rejected, false)?.0)
                    } else {
                        (0.0, 0.0)
                    };
                    let o = self.opts(micro + k);
                    let pc = pass(self.model, &self.adapter, &pr.chosen, o)?;
                    let prj = pass(self.model, &self.adapter, &pr.rejected, PassOpts { seed: o.seed ^ 0xabc, ..o })?;
                    st.tokens += pr.chosen.ids.len() + pr.rejected.ids.len();
                    st.peak = st.peak.max(pc.peak + prj.peak);
                    let pl = PairLogps { pc: pc.logp, pr: prj.logp, nc: pc.n, nr: prj.n, rc, rr };
                    let (pair_loss, (kc, kr), rew) = pref_pair(kind, pl, m, nc_total);
                    st.loss += pair_loss;
                    rewards.push(rew);
                    pc.backward(&mut self.adapter, kc as f32)?;
                    prj.backward(&mut self.adapter, kr as f32)?;
                }
                let mf = rewards.len().max(1) as f32;
                let c = rewards.iter().map(|r| r.0 as f32).sum::<f32>() / mf;
                let r = rewards.iter().map(|r| r.1 as f32).sum::<f32>() / mf;
                let acc = rewards.iter().filter(|r| r.0 > r.1).count() as f32 / mf;
                st.rewards = Some((c, r, acc));
            }
        }
        Ok(st)
    }

    /// Validation loss (SFT: mean NLL per scored token; preference: the loss) and rewards.
    pub fn evaluate(&self, data: &Dataset, limit: usize) -> Result<(f32, Option<(f32, f32, f32)>)> {
        match data {
            Dataset::Sft(ex) => {
                let (mut s, mut n) = (0.0, 0usize);
                for e in ex.iter().take(limit) {
                    let (lp, k) = logp_only(self.model, &self.adapter, e, true)?;
                    s += -lp;
                    n += k;
                }
                Ok(((s / n.max(1) as f64) as f32, None))
            }
            Dataset::Pref(pairs) => {
                let kind = self.recipe.pref().unwrap_or(PrefLoss::Dpo { beta: self.recipe.beta });
                let mut lp = Vec::new();
                for p in pairs.iter().take(limit) {
                    let (pc, nc) = logp_only(self.model, &self.adapter, &p.chosen, true)?;
                    let (prr, nr) = logp_only(self.model, &self.adapter, &p.rejected, true)?;
                    let (rc, rr) = if kind.needs_reference() { (logp_only(self.model, &self.adapter, &p.chosen, false)?.0, logp_only(self.model, &self.adapter, &p.rejected, false)?.0) } else { (0.0, 0.0) };
                    lp.push(PairLogps { pc, pr: prr, nc, nr, rc, rr });
                }
                if lp.is_empty() {
                    return Ok((0.0, None));
                }
                let (loss, _, rewards) = pref_loss(kind, &lp);
                let m = rewards.len() as f32;
                let c = rewards.iter().map(|r| r.0 as f32).sum::<f32>() / m;
                let r = rewards.iter().map(|r| r.1 as f32).sum::<f32>() / m;
                let acc = rewards.iter().filter(|r| r.0 > r.1).count() as f32 / m;
                Ok((loss as f32, Some((c, r, acc))))
            }
        }
    }

    /// Greedy answers to the fixed prompts, with the adapters as they are now or without.
    pub fn answers(&self, adapter: bool) -> Result<Vec<String>> {
        let ad = adapter.then_some(&self.adapter);
        self.prompts
            .iter()
            .map(|(_, p)| {
                let ids = generate_with(self.model, ad, p, self.recipe.sample_tokens, &self.eos)?;
                Ok(match self.tok {
                    Some(t) => t.decode(&ids, true),
                    None => format!("{ids:?}"),
                })
            })
            .collect()
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        self.adapter.save_peft(self.model, dir, &self.base_name)?;
        let state = self.opt.state_tensors(&self.adapter.params);
        let refs: Vec<(String, Vec<usize>, &[f32])> = state.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
        crate::interp::write_safetensors(&dir.join("optimizer.safetensors"), &refs, &[])?;
        let state_json = obj! { "step" => self.step, "recipe" => self.recipe.to_json() }.to_pretty();
        crate::interp::write_atomic(&dir.join("trainer_state.json"), state_json.as_bytes())?;
        Ok(())
    }

    /// Continues from a checkpoint folder written by `save` (adapters + optimiser state + step).
    pub fn resume(&mut self, dir: &Path) -> Result<()> {
        let ad = Adapter::load_peft(self.model, dir, self.adapter.qk_permuted)?;
        for p in &mut self.adapter.params.list {
            if let Some(q) = ad.params.list.iter().find(|q| q.name == p.name) {
                p.value = q.value.clone();
            }
        }
        let st = std::fs::read_to_string(dir.join("trainer_state.json")).ok().and_then(|s| Json::parse(&s).ok()).unwrap_or_else(Json::object);
        let step = st.get("step").and_then(Json::as_i64).unwrap_or(0) as usize;
        if let Ok(t) = super::params::read_all(&dir.join("optimizer.safetensors")) {
            self.opt.load_state(&self.adapter.params, &t, step as u64);
        }
        self.step = step;
        Ok(())
    }

    /// The whole run: epochs over shuffled data, accumulation, schedule, clipping, events.
    pub fn run(&mut self, train: &Dataset, val: &Dataset, control: &Control, on: &mut dyn FnMut(Event)) -> Result<()> {
        let started = Instant::now();
        let n = train.len();
        if n == 0 {
            bail!("The training dataset is empty");
        }
        let per = self.recipe.per_step();
        let total = self.recipe.total_steps(n);
        let mut order: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        let mut epoch = 0usize;
        let mut stopped = false;
        let mut base_answers: Vec<String> = Vec::new();
        if self.recipe.sample_every > 0 && !self.prompts.is_empty() {
            base_answers = self.answers(false)?;
            on(Event::Samples { step: self.step, texts: interleave(&self.prompts, &base_answers, &base_answers) });
        }
        // How it does before the first step, for whoever compares.
        if self.recipe.eval_first && self.step == 0 && !val.is_empty() {
            let (loss, rewards) = self.evaluate(val, 64)?;
            on(Event::Eval { step: 0, loss, rewards });
        }
        // Skip examples consumed before a resume.
        let skip = self.step * per;
        let mut consumed = 0usize;
        while self.step < total {
            if control.stop.load(Ordering::Relaxed) {
                stopped = true;
                break;
            }
            while control.pause.load(Ordering::Relaxed) && !control.stop.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let mut items = Vec::with_capacity(per);
            while items.len() < per {
                if cursor >= order.len() {
                    order = Rng::new(self.recipe.seed ^ (epoch as u64).wrapping_mul(0x9e37)).permutation(n);
                    cursor = 0;
                    epoch += 1;
                }
                if consumed >= skip {
                    items.push(order[cursor]);
                }
                consumed += 1;
                cursor += 1;
            }
            let t0 = Instant::now();
            self.adapter.params.zero_grad();
            let st = self.grads(train, &items, self.step * per)?;
            let gn = if self.recipe.clip > 0.0 { self.adapter.params.clip_grad_norm(self.recipe.clip) } else { self.adapter.params.grad_norm() };
            let lr = self.recipe.opt.lr * self.recipe.schedule.factor(self.step, self.recipe.warmup, total);
            if gn.is_finite() {
                self.opt.update(&mut self.adapter.params, lr);
            }
            self.step += 1;
            let norms = self.adapter.norms_by_role().into_iter().map(|(r, v)| (r.short().to_string(), v)).collect();
            on(Event::Step(StepEvent { step: self.step, loss: st.loss as f32, lr, grad_norm: gn, seconds: t0.elapsed().as_secs_f64(), tokens: st.tokens, peak_bytes: st.peak, rewards: st.rewards, norms }));
            let last = self.step == total;
            if self.recipe.eval_every > 0 && !val.is_empty() && (self.step.is_multiple_of(self.recipe.eval_every) || last) {
                let (loss, rewards) = self.evaluate(val, 64)?;
                on(Event::Eval { step: self.step, loss, rewards });
            }
            if self.recipe.sample_every > 0 && !self.prompts.is_empty() && (self.step.is_multiple_of(self.recipe.sample_every) || last) {
                let now = self.answers(true)?;
                on(Event::Samples { step: self.step, texts: interleave(&self.prompts, &base_answers, &now) });
            }
            if let Some(dir) = &self.out_dir {
                if self.recipe.save_every > 0 && self.step.is_multiple_of(self.recipe.save_every) {
                    let p = dir.join(format!("checkpoint-{}", self.step));
                    self.save(&p)?;
                    on(Event::Checkpoint { step: self.step, path: p });
                }
            }
        }
        if let Some(dir) = &self.out_dir {
            let p = dir.join("adapter");
            self.save(&p)?;
            on(Event::Checkpoint { step: self.step, path: p });
        }
        on(Event::Done { steps: self.step, seconds: started.elapsed().as_secs_f64(), stopped });
        Ok(())
    }
}

/// Before-run figures: memory by part and a probed step time.
#[derive(Debug, Clone, Default)]
pub struct Estimate {
    /// Base weights as stored (memory-mapped 16-bit or quantised blocks).
    pub base_bytes: usize,
    pub adapter_params: usize,
    pub adapter_bytes: usize,
    pub grad_bytes: usize,
    pub optim_bytes: usize,
    /// Peak activation bytes per sequence with and without checkpointing.
    pub act_ckpt: usize,
    pub act_full: usize,
    /// Peak bytes held at once in one step (DPO holds a chosen and a rejected pass).
    pub per_step_factor: usize,
    pub seconds_per_step: f64,
    pub tokens_probed: usize,
    pub total_steps: usize,
    pub ckpt: bool,
}

impl Estimate {
    pub fn total(&self) -> usize {
        self.base_bytes + self.adapter_bytes + self.grad_bytes + self.optim_bytes + self.per_step_factor * if self.ckpt { self.act_ckpt } else { self.act_full }
    }
    pub fn to_json(&self) -> Json {
        obj! {
            "base_bytes" => self.base_bytes as f64, "adapter_params" => self.adapter_params as f64, "adapter_bytes" => self.adapter_bytes as f64,
            "grad_bytes" => self.grad_bytes as f64, "optim_bytes" => self.optim_bytes as f64, "activations_checkpointed" => self.act_ckpt as f64,
            "activations_full" => self.act_full as f64, "checkpointing" => self.ckpt, "total_bytes" => self.total() as f64,
            "seconds_per_step" => self.seconds_per_step, "tokens_probed" => self.tokens_probed, "total_steps" => self.total_steps,
            "minutes_total" => self.seconds_per_step * self.total_steps as f64 / 60.0,
        }
    }
}

/// Probes one micro-batch (checkpointed, so the probe itself stays small), scales to a step,
/// and adds up the memory. Leaves the adapters untouched.
pub fn estimate(tuner: &mut Tuner, data: &Dataset) -> Result<Estimate> {
    let first = match data {
        Dataset::Sft(v) => v.first().cloned(),
        Dataset::Pref(v) => v.first().map(|p| p.chosen.clone()),
    }
    .ok_or_else(|| Error::new("No training rows"))?;
    let o = PassOpts { ckpt: true, ..tuner.opts(0) };
    // The first pass reads the weights from disk and wakes the threads; only the second is timed.
    let (mut block, mut tail, mut held, mut per_seq) = (0, 0, 0, 0.0);
    for _ in 0..2 {
        let t0 = Instant::now();
        let p = pass(tuner.model, &tuner.adapter, &first, o)?;
        (block, tail, held) = (p.block_bytes, p.tail_bytes, p.held_bytes);
        p.backward(&mut tuner.adapter, 0.0)?;
        per_seq = t0.elapsed().as_secs_f64();
    }
    tuner.adapter.params.zero_grad();
    let pref = matches!(data, Dataset::Pref(_));
    let r = &tuner.recipe;
    // A preference step: chosen + rejected with gradients, and the reference forwards for DPO.
    let seqs = if pref { 2.0 + if r.pref().is_some_and(PrefLoss::needs_reference) { 0.8 } else { 0.0 } } else { 1.0 };
    let n = tuner.adapter.trainable();
    let state = super::optim::Optimizer::state_per_param(r.opt.kind, r.opt.momentum);
    let layers = tuner.model.blocks.len();
    Ok(Estimate {
        base_bytes: tuner.model.bytes,
        adapter_params: n,
        adapter_bytes: n * 4,
        grad_bytes: n * 4,
        optim_bytes: n * 4 * state,
        act_ckpt: held + block.max(tail),
        act_full: block * layers + tail,
        per_step_factor: if pref { 2 } else { 1 },
        seconds_per_step: per_seq * seqs * r.per_step() as f64,
        tokens_probed: first.ids.len(),
        total_steps: r.total_steps(data.len()),
        ckpt: r.ckpt,
    })
}

fn interleave(prompts: &[(String, Vec<u32>)], before: &[String], now: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, (p, _)) in prompts.iter().enumerate() {
        out.push(p.clone());
        out.push(before.get(i).cloned().unwrap_or_default());
        out.push(now.get(i).cloned().unwrap_or_default());
    }
    out
}

/// Logits `[T·V]` of every position through the tape, with or without the adapters.
pub fn logits(model: &Model, ad: &Adapter, ids: &[u32], adapter: bool) -> Result<Vec<f32>> {
    let mut tape = Tape::new();
    let rows = llm::embed_rows(model, ids);
    let x = tape.input(rows, &[ids.len(), model.hidden]);
    let mut hook = hook_for(ad, adapter);
    let l = llm::forward_all(&mut tape, model, x, ids.len(), &mut hook).ok_or_else(|| Error::new("This model's layer kinds are not covered by the training tape"))?;
    Ok(tape.value(l).to_vec())
}
