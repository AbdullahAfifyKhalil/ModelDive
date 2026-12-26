//! What the Look-inside views (Attention, Heads, Logit lens) read from: the language-model
//! engine, or an encoder (BERT family) through the same shapes — tokens as text, attention per
//! layer as heads × n × n, and per layer and position the head's top guesses.

use std::sync::Arc;

use modeldive_engine::encoder::{softmax, Encoder};
use modeldive_engine::seq2seq::Seq2Seq;
use modeldive_ui::canvas::Rect;
use modeldive_ui::Ui;

use super::media::loading;
use super::need_engine;
use crate::lang::{mark, tr};
use crate::util;
use crate::{Ctx, Engine, ModelKind};

#[derive(Clone)]
pub enum Probe {
    Llm(Arc<Engine>),
    Enc(Arc<Encoder>),
    S2s(Arc<Seq2Seq>),
}

/// Per layer (embeddings first), per position: the top guesses as text and probability.
pub type Lens = Vec<Vec<Vec<(String, f32)>>>;

pub fn is_encoder(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::Encoder)
}

/// The engine or encoder to probe, or a loading / error card drawn in `r`.
pub fn need_probe(ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Probe> {
    if is_seq2seq(ctx) {
        if crate::components::remote::run_choice(ui, ctx, r) {
            return None;
        }
        let runner = ctx.model.as_mut()?.translator();
        return loading(ui, r, runner, &tr("Loading the translator")).map(Probe::S2s);
    }
    if !is_encoder(ctx) {
        return need_engine(ui, ctx, r).map(Probe::Llm);
    }
    if crate::components::remote::run_choice(ui, ctx, r) {
        return None;
    }
    let runner = ctx.model.as_mut()?.encoder();
    loading(ui, r, runner, &tr("Loading the encoder")).map(Probe::Enc)
}

pub fn encoder_tokens(enc: &Encoder, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&i| util::visible(&enc.tokenizer.display(i))).collect()
}

/// The logit lens through the masked-word head: every layer's guess for every position.
pub fn encoder_lens(enc: &Encoder, text: &str, k: usize) -> Result<(Vec<String>, Lens), String> {
    if !enc.has_lens() {
        return Err(tr("This encoder has no masked-word head to read its layers through."));
    }
    let pass = enc.forward(text, None, true).map_err(|e| e.to_string())?;
    let n = pass.encoding.ids.len();
    let mut rows = Vec::new();
    for state in &pass.states {
        let logits = enc.vocab_logits(state, n).unwrap_or_default();
        let v = logits.len() / n.max(1);
        let row = (0..n)
            .map(|t| {
                let p = softmax(&logits[t * v..(t + 1) * v]);
                let mut idx: Vec<usize> = (0..v).collect();
                idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
                idx.into_iter().take(k).map(|i| (util::visible(&enc.tokenizer.display(i as u32)), p[i])).collect()
            })
            .collect();
        rows.push(row);
    }
    Ok((encoder_tokens(enc, &pass.encoding.ids), rows))
}

/// Every layer's attention (heads × n × n).
pub fn encoder_attention(enc: &Encoder, text: &str) -> Result<(Vec<String>, Vec<Vec<f32>>), String> {
    let pass = enc.forward(text, None, true).map_err(|e| e.to_string())?;
    Ok((encoder_tokens(enc, &pass.encoding.ids), pass.attention))
}

// ---------------------------------------------------------------------------------------------
// Encoder–decoder models: three kinds of attention and a decoder logit lens.

/// Which attention of an encoder–decoder model a view shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Part {
    #[default]
    EncoderSelf,
    DecoderSelf,
    Cross,
}

/// The parts in the order the selector lists them (English; translated when drawn).
pub const PARTS: [(Part, &str); 3] = [(Part::EncoderSelf, mark("Encoder self-attention")), (Part::DecoderSelf, mark("Decoder self-attention")), (Part::Cross, mark("Cross-attention"))];

pub fn is_seq2seq(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::Translation)
}

/// One run of an encoder–decoder model with everything the inside views draw.
#[derive(Clone, Default)]
pub struct S2sPass {
    /// Source pieces (encoder positions).
    pub source: Vec<String>,
    /// Decoder inputs (start token, then each written token but the last): decoder positions.
    pub target: Vec<String>,
    /// The tokens written (what each decoder position predicted).
    pub written: Vec<String>,
    /// Per layer: heads × source × source.
    pub encoder: Vec<Vec<f32>>,
    /// Per layer: heads × target × target (causal; zero above the diagonal).
    pub decoder: Vec<Vec<f32>>,
    /// Per layer: heads × target × source.
    pub cross: Vec<Vec<f32>>,
    /// Per decoder layer (embeddings first when the model reports them), per target position.
    pub lens: Lens,
    pub heads: usize,
}

impl S2sPass {
    /// Rows, columns and per-layer maps of one part.
    pub fn part(&self, part: Part) -> (&[String], &[String], &[Vec<f32>]) {
        match part {
            Part::EncoderSelf => (&self.source, &self.source, &self.encoder),
            Part::DecoderSelf => (&self.target, &self.target, &self.decoder),
            Part::Cross => (&self.target, &self.source, &self.cross),
        }
    }
}

fn s2s_piece(m: &Seq2Seq, id: u32) -> String {
    util::visible(&m.token(id).replace('▁', " "))
}

/// Encode `src` and run the decoder over `out` (written tokens, no start token) with every probe.
pub fn s2s_forced(m: &Seq2Seq, src: &[u32], pieces: Vec<String>, out: &[u32]) -> Result<S2sPass, String> {
    let enc = m.encode_ids(src, pieces).map_err(|e| e.to_string())?;
    let start = m.gen.decoder_start;
    let steps = m.replay(src, start, out).map_err(|e| e.to_string())?;
    let (t, s, heads) = (steps.len(), src.len(), m.heads.max(1));
    let layers = steps.first().map_or(0, |(_, p)| p.self_attention.len());
    let mut decoder = vec![vec![0f32; heads * t * t]; layers];
    let mut cross = vec![vec![0f32; heads * t * s]; steps.first().map_or(0, |(_, p)| p.cross_attention.len())];
    // The view's first row is the embeddings: each decoder input's (unscaled) embedding row
    // through the same final norm and head (learned positions, where a model has them, left out).
    let inputs: Vec<u32> = std::iter::once(start).chain(out.iter().copied()).take(steps.len()).collect();
    let embed = modeldive_engine::seq2seq::Probe { states: inputs.iter().map(|&i| m.embedding(i)).filter(|r| r.len() == m.hidden).collect(), ..Default::default() };
    let mut lens: Lens = if embed.states.len() == inputs.len() {
        let rows = m.lens_top(&embed, 5);
        vec![rows.into_iter().map(|g| g.into_iter().map(|(id, p)| (s2s_piece(m, id), p)).collect()).collect()]
    } else {
        vec![vec![Vec::new(); inputs.len()]]
    };
    for (q, (_, probe)) in steps.iter().enumerate() {
        for (l, a) in probe.self_attention.iter().enumerate() {
            let keys = q + 1;
            for h in 0..heads {
                for k in 0..keys {
                    if let (Some(v), Some(d)) = (a.get(h * keys + k), decoder.get_mut(l)) {
                        d[(h * t + q) * t + k] = *v;
                    }
                }
            }
        }
        for (l, a) in probe.cross_attention.iter().enumerate() {
            for h in 0..heads {
                for k in 0..s {
                    if let (Some(v), Some(c)) = (a.get(h * s + k), cross.get_mut(l)) {
                        c[(h * t + q) * s + k] = *v;
                    }
                }
            }
        }
        let top = m.lens_top(probe, 5);
        if lens.len() < top.len() + 1 {
            lens.resize(top.len() + 1, Vec::new());
        }
        for (l, guesses) in top.into_iter().enumerate() {
            lens[l + 1].push(guesses.into_iter().map(|(id, p)| (s2s_piece(m, id), p)).collect());
        }
    }
    let target = std::iter::once(start).chain(out.iter().copied()).take(t).map(|i| s2s_piece(m, i)).collect();
    Ok(S2sPass { source: enc.pieces.iter().map(|p| util::visible(&p.replace('▁', " "))).collect(), target, written: out.iter().map(|&i| s2s_piece(m, i)).collect(), encoder: enc.attention, decoder, cross, lens, heads })
}

/// Read `text`, write greedily (at most 32 tokens) and replay the output with every probe.
pub fn s2s_pass(m: &Seq2Seq, text: &str) -> Result<S2sPass, String> {
    let (pieces, ids) = m.tokenize(text);
    let g = m.gen.clone().greedy(32);
    let (_, out) = m.generate_ids(&ids, pieces.clone(), &g, |_| modeldive_engine::inspect::Flow::Continue).map_err(|e| e.to_string())?;
    s2s_forced(m, &ids, pieces, &out.ids)
}

/// The part selector over the encoder–decoder views; returns the part shown.
pub fn part_picker(ui: &mut Ui, r: Rect, part: &mut Part) -> bool {
    let names: Vec<&'static str> = PARTS.iter().map(|p| p.1).collect();
    let chosen = PARTS.iter().position(|p| p.0 == *part).unwrap_or(0);
    if let Some(i) = crate::components::segmented(ui, r, &names, chosen) {
        if i != chosen {
            *part = PARTS[i].0;
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Vision-language models in the Attention, Logit lens and Attribution views

/// The open vision-language model with the Workspace picture, when both are ready.
#[derive(Clone)]
pub struct VlmInput {
    pub vlm: Arc<modeldive_engine::vlm::Vlm>,
    pub file: String,
}

/// Image tokens shown in these views at most (spread evenly over the picture's tokens).
pub const VLM_SHOWN: usize = 16;

/// `Some` when the model is a VLM and a picture is chosen: the views then run the picture and the
/// prompt through the chat template. Shows the loading state when the VLM is still loading.
pub fn vlm_input(ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Option<VlmInput>> {
    let m = ctx.model.as_mut()?;
    if !m.vlm_model {
        return Some(None);
    }
    let file = ctx.ws.file.clone().filter(|f| !f.is_empty());
    let Some(file) = file else { return Some(None) };
    let runner = ctx.model.as_mut()?.vlm();
    let vlm = loading(ui, r, runner, &tr("Loading the vision-language model"))?;
    Some(Some(VlmInput { vlm, file }))
}

/// One VLM run's inputs: the ids, the multimodal controls, the positions shown (every text
/// position and up to `VLM_SHOWN` image tokens) and their token texts (image tokens as crops).
pub struct VlmRun {
    pub ids: Vec<u32>,
    pub controls: modeldive_engine::model::Controls,
    pub shown: Vec<usize>,
    pub tokens: Vec<String>,
    /// Image tokens shown, and in all.
    pub shown_images: usize,
    pub images: usize,
}

pub fn vlm_run(v: &VlmInput, text: &str) -> Result<VlmRun, String> {
    let vlm = &v.vlm;
    let img = modeldive_engine::image::open(std::path::Path::new(&v.file)).map_err(|e| e.to_string())?;
    let chat = vlm.chat_text(&[("user".into(), 1, text.to_string())]).map_err(|e| e.to_string())?;
    let prompt = vlm.prepare(&chat, std::slice::from_ref(&img)).map_err(|e| e.to_string())?;
    let features = vlm.features(&prompt).map_err(|e| e.to_string())?;
    let controls = vlm.controls(&prompt, &features).map_err(|e| e.to_string())?;
    let cells = vlm.cells(&prompt);
    // Image tokens to show: evenly spread over those with a place (global view first when there is one).
    let placed: Vec<usize> = (0..prompt.places.len()).filter(|&i| cells[i].is_some()).collect();
    let step = (placed.len() as f32 / VLM_SHOWN as f32).max(1.0);
    let picked: Vec<usize> = (0..VLM_SHOWN.min(placed.len())).map(|k| placed[(k as f32 * step) as usize]).collect();
    let mut shown: Vec<usize> = (0..prompt.ids.len()).filter(|p| prompt.places.binary_search(p).is_err()).collect();
    shown.extend(picked.iter().map(|&i| prompt.places[i]));
    shown.sort_unstable();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let tokens = shown
        .iter()
        .map(|&p| match prompt.places.binary_search(&p) {
            Ok(i) => {
                let c = cells[i].expect("placed");
                let (x0, y0) = ((c.rect[0].max(0.0) * img.width as f32) as i64, (c.rect[1].max(0.0) * img.height as f32) as i64);
                let (w, h) = ((((c.rect[2].min(1.0) - c.rect[0].max(0.0)) * img.width as f32) as usize).max(1), (((c.rect[3].min(1.0) - c.rect[1].max(0.0)) * img.height as f32) as usize).max(1));
                let crop = img.crop(x0, y0, w, h).resize(24, 24);
                let px = crop.rgb.chunks(3).map(|q| 0xFF00_0000 | ((q[0].clamp(0.0, 255.0) as u32) << 16) | ((q[1].clamp(0.0, 255.0) as u32) << 8) | q[2].clamp(0.0, 255.0) as u32).collect();
                crate::components::tokens::image_token(&format!("{stamp}-{i}"), 24, 24, px)
            }
            Err(_) => util::visible(&vlm.tokenizer.decode(&[prompt.ids[p]], false)),
        })
        .collect();
    Ok(VlmRun { ids: prompt.ids, controls, shown, tokens, shown_images: picked.len(), images: prompt.places.len() })
}

/// Make every row of per-layer `heads × m × m` attention sum to one again after columns were
/// dropped; returns the mean share the kept columns held before (rows with nothing kept stay 0).
pub fn renormalise_rows(layers: &mut [Vec<f32>], m: usize) -> f32 {
    let (mut total, mut rows) = (0f64, 0usize);
    for a in layers.iter_mut() {
        for row in a.chunks_mut(m.max(1)) {
            let s: f32 = row.iter().sum();
            if s > 0.0 {
                row.iter_mut().for_each(|v| *v /= s);
                total += s as f64;
                rows += 1;
            }
        }
    }
    if rows == 0 { 0.0 } else { (total / rows as f64) as f32 }
}

/// Rows and columns `shown` of per-layer `heads × n × n` attention.
pub fn pick_attention(layers: Vec<Vec<f32>>, n: usize, shown: &[usize]) -> Vec<Vec<f32>> {
    let m = shown.len();
    layers
        .into_iter()
        .map(|a| {
            let heads = a.len() / (n * n).max(1);
            let mut out = Vec::with_capacity(heads * m * m);
            for h in 0..heads {
                for &q in shown {
                    for &k in shown {
                        out.push(a[(h * n + q) * n + k]);
                    }
                }
            }
            out
        })
        .collect()
}
