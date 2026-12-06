//! Looking inside a vision-language model: where each image token sits on its picture (tile-aware
//! for SmolVLM / LLaVA-NeXT, merged-grid-aware for Qwen2-VL), attention from the answer's tokens to
//! the image tokens, the logit lens on image positions, the connector's rows against the text
//! embeddings, and attribution by occlusion (picture regions) and by dropping prompt tokens.
//!
//! The run has two phases so attention stays small: the prompt is prefilled with the residual
//! stream recorded (for the lens), then the answer tokens are fed in one step with attention
//! recorded — `heads × answer × all positions` per layer — the same rows a full forward with
//! `output_attentions` gives for the answer's queries.

use modeldive_core::{bail, Result};

use crate::image::Image;
use crate::inspect::top_k;

use crate::model::{softmax_vec, Controls, Model, Record, Trace};
use crate::vlm::{Arch, Prompt, Vlm};

/// Where one image token sits: its picture, the tile it came from (index into `Prompt::tiles`),
/// whether that tile is the downscaled whole picture (SmolVLM's global image, LLaVA-NeXT's base),
/// and its rectangle as fractions of the original picture (x0, y0, x1, y1; may reach outside
/// [0, 1] where the processor padded).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    pub picture: usize,
    pub tile: usize,
    pub global: bool,
    pub rect: [f32; 4],
}

fn grid_cells(out: &mut Vec<Option<Cell>>, picture: usize, tile: usize, global: bool, area: [f32; 4], rows: usize, cols: usize) {
    let (w, h) = ((area[2] - area[0]) / cols.max(1) as f32, (area[3] - area[1]) / rows.max(1) as f32);
    for r in 0..rows {
        for c in 0..cols {
            out.push(Some(Cell { picture, tile, global, rect: [area[0] + c as f32 * w, area[1] + r as f32 * h, area[0] + (c + 1) as f32 * w, area[1] + (r + 1) as f32 * h] }));
        }
    }
}

impl Vlm {
    /// Every image token's place on its picture, in prompt order (`None`: a token with no place,
    /// such as LLaVA-NeXT's row newline or a kept class token).
    pub fn cells(&self, prompt: &Prompt) -> Vec<Option<Cell>> {
        let mut out = Vec::with_capacity(prompt.places.len());
        let full = [0.0, 0.0, 1.0, 1.0];
        for (k, &(rows, cols, first)) in prompt.layout.iter().enumerate() {
            let (ph, pw) = prompt.sizes[k];
            match &self.arch {
                Arch::Idefics3(a) => {
                    let s = (a.seq_len as f64).sqrt().round() as usize;
                    if rows * cols > 0 {
                        for r in 0..rows {
                            for c in 0..cols {
                                let area = [c as f32 / cols as f32, r as f32 / rows as f32, (c + 1) as f32 / cols as f32, (r + 1) as f32 / rows as f32];
                                grid_cells(&mut out, k, first + r * cols + c, false, area, s, s);
                            }
                        }
                        grid_cells(&mut out, k, first + rows * cols, true, full, s, s);
                    } else {
                        grid_cells(&mut out, k, first, true, full, s, s);
                    }
                }
                Arch::Llava(a) => {
                    let side = a.tile / a.tower.patch.max(1);
                    let prefix = if a.full { a.tower.prefix } else { 0 };
                    out.extend(std::iter::repeat_n(None, prefix));
                    if a.pinpoints.is_empty() {
                        // The one tile: padded to a square, or the shorter side resized and centre-cropped.
                        let (w, h) = (pw as f32, ph as f32);
                        let area = if a.pad.is_some() {
                            let m = w.max(h);
                            [(w - m) / 2.0 / w, (h - m) / 2.0 / h, (w + m) / 2.0 / w, (h + m) / 2.0 / h]
                        } else if a.prep.crop.is_some() {
                            let m = w.min(h);
                            [(w - m) / 2.0 / w, (h - m) / 2.0 / h, (w + m) / 2.0 / w, (h + m) / 2.0 / h]
                        } else {
                            full
                        };
                        grid_cells(&mut out, k, first, true, area, side, side);
                    } else {
                        grid_cells(&mut out, k, first, true, full, side, side);
                        let (ch, cw) = crate::vlm_llava::unpadded((ph, pw), rows * side, cols * side);
                        // The kept feature map covers the whole picture; a newline ends each row.
                        let (fh, fw) = (rows * side, cols * side);
                        let (top, left) = ((fh - ch) / 2, (fw - cw) / 2);
                        for y in 0..ch {
                            for x in 0..cw {
                                let (gy, gx) = (top + y, left + x);
                                let tile = first + 1 + (gy / side) * cols + gx / side;
                                out.push(Some(Cell { picture: k, tile, global: false, rect: [x as f32 / cw as f32, y as f32 / ch as f32, (x + 1) as f32 / cw as f32, (y + 1) as f32 / ch as f32] }));
                            }
                            out.push(None);
                        }
                    }
                }
                Arch::Qwen(a) => {
                    let m = a.tower.merge.max(1);
                    let (gh, gw) = prompt.grids[k];
                    grid_cells(&mut out, k, first, true, full, gh / m, gw / m);
                }
                Arch::Pali(a) => {
                    let s = (a.tokens as f64).sqrt().round() as usize;
                    grid_cells(&mut out, k, first, true, full, s, s);
                }
            }
        }
        out.resize(prompt.places.len(), None);
        out
    }

    /// Run the prompt and an answer, recording what the inspection views need.
    pub fn look_inside(&self, prompt: &Prompt, answer: &[u32]) -> Result<Look> {
        if answer.is_empty() {
            bail!("There is no answer to look at");
        }
        let features = self.features(prompt)?;
        let prefill = self.controls(prompt, &features)?;
        let mut cache = self.llm.new_cache();
        let mut trace = Trace::default();
        let rec = Record { states: true, attention: false, routing: false, parts: false, memory: false };
        let logits = self.llm.forward(&prompt.ids, &mut cache, &prefill, rec, &mut trace)?;
        let states = std::mem::take(&mut trace.states);
        let v = self.llm.vocab;
        let first = logits[logits.len() - v..].to_vec();
        let after = Controls { position_shift: prefill.position_shift, ..Default::default() };
        let mut trace = Trace::default();
        let rec = Record { states: false, attention: true, routing: false, parts: false, memory: false };
        let answer_logits = self.llm.forward(answer, &mut cache, &after, rec, &mut trace)?;
        let mut ids = prompt.ids.clone();
        ids.extend_from_slice(answer);
        let heads = trace.attention.first().map_or(0, |a| a.len() / (answer.len() * ids.len()).max(1));
        Ok(Look { ids, prompt_len: prompt.ids.len(), places: prompt.places.clone(), cells: self.cells(prompt), heads, attention: trace.attention, states, features, first_logits: first, answer_logits })
    }

    /// The answer's log-probability (sum over its tokens) for a prompt, teacher-forced; with
    /// `zeroed` prompt positions given a zero input row (a token dropped from the prompt).
    pub fn answer_logprob(&self, prompt: &Prompt, features: &[f32], answer: &[u32], zeroed: Option<usize>) -> Result<f32> {
        let mut c = self.controls(prompt, features)?;
        if let Some(z) = zeroed {
            c.inputs.retain(|(p, _)| *p != z);
            c.inputs.push((z, vec![0.0; self.llm.hidden]));
        }
        let mut ids = prompt.ids.clone();
        ids.extend_from_slice(&answer[..answer.len().saturating_sub(1)]);
        let mut cache = self.llm.new_cache();
        let mut trace = Trace::default();
        let logits = self.llm.forward(&ids, &mut cache, &c, Default::default(), &mut trace)?;
        let v = self.llm.vocab;
        let n = prompt.ids.len();
        let mut total = 0.0;
        for (i, &t) in answer.iter().enumerate() {
            let row = &logits[(n - 1 + i) * v..(n + i) * v];
            total += softmax_vec(row)[t as usize].max(1e-30).ln();
        }
        Ok(total)
    }
}

/// One run of the prompt and its answer.
pub struct Look {
    /// Prompt then answer.
    pub ids: Vec<u32>,
    pub prompt_len: usize,
    /// The image-token positions and their places on the pictures.
    pub places: Vec<usize>,
    pub cells: Vec<Option<Cell>>,
    pub heads: usize,
    /// Per layer: `heads × answer × positions` attention from the answer's tokens.
    pub attention: Vec<Vec<f32>>,
    /// Per layer + 1 (row 0 = embeddings with the image rows): `prompt × hidden`.
    pub states: Vec<Vec<f32>>,
    /// The connector's rows, `places × hidden`.
    pub features: Vec<f32>,
    /// Logits after the prompt (predicting the answer's first token).
    pub first_logits: Vec<f32>,
    /// Logits at the answer's positions (each predicts the next).
    pub answer_logits: Vec<f32>,
}

impl Look {
    pub fn answer_len(&self) -> usize {
        self.ids.len() - self.prompt_len
    }

    pub fn layers(&self) -> usize {
        self.attention.len()
    }

    /// Attention of one head from answer token `token` to every position (None if out of range).
    pub fn row(&self, layer: usize, head: usize, token: usize) -> Option<&[f32]> {
        let a = self.attention.get(layer)?;
        let (t, n) = (self.answer_len(), self.ids.len());
        if head >= self.heads || token >= t {
            return None;
        }
        Some(&a[(head * t + token) * n..(head * t + token + 1) * n])
    }

    /// Attention to each image token (in `places` order), averaged over the chosen layers, heads
    /// and answer tokens (None = all of them).
    pub fn to_image(&self, layer: Option<usize>, head: Option<usize>, token: Option<usize>) -> Vec<f32> {
        let mut out = vec![0f32; self.places.len()];
        let layers: Vec<usize> = layer.map_or_else(|| (0..self.layers()).collect(), |l| vec![l]);
        let heads: Vec<usize> = head.map_or_else(|| (0..self.heads).collect(), |h| vec![h]);
        let tokens: Vec<usize> = token.map_or_else(|| (0..self.answer_len()).collect(), |t| vec![t]);
        let mut count = 0;
        for &l in &layers {
            for &h in &heads {
                for &t in &tokens {
                    let Some(r) = self.row(l, h, t) else { continue };
                    for (o, &p) in out.iter_mut().zip(&self.places) {
                        *o += r[p];
                    }
                    count += 1;
                }
            }
        }
        if count > 0 {
            out.iter_mut().for_each(|v| *v /= count as f32);
        }
        out
    }

    /// The share of attention that goes to image tokens, per layer (averaged over heads and
    /// answer tokens).
    pub fn image_share(&self) -> Vec<f32> {
        (0..self.layers()).map(|l| self.to_image(Some(l), None, None).iter().sum()).collect()
    }

    /// The logit lens at the image positions after `layer` (0 = the embedding rows): the final
    /// norm and output head on each image token's residual vector, top `k` words.
    pub fn lens(&self, model: &Model, layer: usize, k: usize) -> Vec<Vec<(u32, f32)>> {
        let d = model.hidden;
        let Some(s) = self.states.get(layer) else { return Vec::new() };
        let rows: Vec<f32> = self.places.iter().flat_map(|&p| s[p * d..(p + 1) * d].iter().copied()).collect();
        let logits = model.logits(&rows, self.places.len());
        (0..self.places.len()).map(|i| top_k(&softmax_vec(&logits[i * model.vocab..(i + 1) * model.vocab]), k)).collect()
    }
}

/// The text tokens nearest to each connector row by cosine similarity with the input embedding
/// matrix: (token, cosine) best first.
pub fn nearest_tokens(model: &Model, features: &[f32], k: usize, cancelled: &dyn Fn() -> bool) -> Result<Vec<Vec<(u32, f32)>>> {
    let d = model.hidden;
    let rows = features.len() / d.max(1);
    let mut emb = vec![0f32; d];
    let mut norms = vec![0f32; rows];
    for (i, n) in norms.iter_mut().enumerate() {
        *n = features[i * d..(i + 1) * d].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    }
    let mut best: Vec<Vec<(u32, f32)>> = vec![Vec::with_capacity(k + 1); rows];
    for t in 0..model.vocab {
        if t % 2048 == 0 && cancelled() {
            bail!("Stopped");
        }
        model.embed.row(t, &mut emb);
        let en = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for i in 0..rows {
            let f = &features[i * d..(i + 1) * d];
            let c = f.iter().zip(&emb).map(|(a, b)| a * b).sum::<f32>() / (norms[i] * en);
            let b = &mut best[i];
            if b.len() < k || c > b[b.len() - 1].1 {
                let at = b.partition_point(|x| x.1 >= c);
                b.insert(at, (t as u32, c));
                b.truncate(k);
            }
        }
    }
    Ok(best)
}

/// Fill a region of a picture with its mean colour (the occluder).
pub fn occlude(img: &Image, rect: [f32; 4]) -> Image {
    let mut out = img.clone();
    let n = (img.width * img.height).max(1) as f32;
    let mut mean = [0f32; 3];
    for p in img.rgb.chunks(3) {
        for c in 0..3 {
            mean[c] += p[c] / n;
        }
    }
    let (x0, y0) = ((rect[0] * img.width as f32).floor() as usize, (rect[1] * img.height as f32).floor() as usize);
    let (x1, y1) = (((rect[2] * img.width as f32).ceil() as usize).min(img.width), ((rect[3] * img.height as f32).ceil() as usize).min(img.height));
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * img.width + x) * 3;
            out.rgb[i..i + 3].copy_from_slice(&mean);
        }
    }
    out
}

/// Attribution by occlusion: for each picture, a `grid × grid` map of how much the answer's
/// log-probability falls when that region is filled with the picture's mean colour (positive =
/// the region supports the answer). `step(done, total)` returns false to stop. Deterministic.
pub fn occlusion(vlm: &Vlm, text: &str, images: &[Image], answer: &[u32], grid: usize, step: &mut dyn FnMut(usize, usize) -> bool) -> Result<(f32, Vec<Vec<f32>>)> {
    let prompt = vlm.prepare(text, images)?;
    let features = vlm.features(&prompt)?;
    let base = vlm.answer_logprob(&prompt, &features, answer, None)?;
    let total = images.len() * grid * grid;
    let mut maps = Vec::new();
    let mut done = 0;
    for (k, img) in images.iter().enumerate() {
        let mut map = vec![0f32; grid * grid];
        for (cell, m) in map.iter_mut().enumerate() {
            if !step(done, total) {
                bail!("Stopped");
            }
            let (r, c) = (cell / grid, cell % grid);
            let g = grid as f32;
            let mut pics = images.to_vec();
            pics[k] = occlude(img, [c as f32 / g, r as f32 / g, (c + 1) as f32 / g, (r + 1) as f32 / g]);
            let p = vlm.prepare(text, &pics)?;
            let f = vlm.features(&p)?;
            *m = base - vlm.answer_logprob(&p, &f, answer, None)?;
            done += 1;
        }
        maps.push(map);
    }
    step(total, total);
    Ok((base, maps))
}

/// Prompt-token attribution: the fall in the answer's log-probability when each text token of
/// the prompt is given a zero input row. Returns (position, fall) for every non-image position.
pub fn prompt_attribution(vlm: &Vlm, prompt: &Prompt, features: &[f32], answer: &[u32], step: &mut dyn FnMut(usize, usize) -> bool) -> Result<Vec<(usize, f32)>> {
    let base = vlm.answer_logprob(prompt, features, answer, None)?;
    let text: Vec<usize> = (0..prompt.ids.len()).filter(|p| prompt.places.binary_search(p).is_err()).collect();
    let mut out = Vec::with_capacity(text.len());
    for (i, &p) in text.iter().enumerate() {
        if !step(i, text.len()) {
            bail!("Stopped");
        }
        out.push((p, base - vlm.answer_logprob(prompt, features, answer, Some(p))?));
    }
    Ok(out)
}

/// The sizes along the picture's way into the language model, read from the loaded weights:
/// the tower, how many patches a tile has, how the connector folds them and its widths.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plumbing {
    pub tower_layers: usize,
    pub tower_hidden: usize,
    pub tower_heads: usize,
    pub patch: usize,
    /// The side of one tile the tower reads (Qwen2-VL: 0, the picture keeps its own size).
    pub tile: usize,
    /// Patches folded into one image token (SmolVLM's pixel shuffle s², Qwen's merge², else 1).
    pub fold: usize,
    /// What the connector is: "pixel shuffle + linear", "2-layer MLP", "patch merger", "linear".
    pub connector: &'static str,
    pub connector_in: usize,
    pub connector_out: usize,
    pub llm_layers: usize,
    pub llm_hidden: usize,
}

impl Vlm {
    pub fn plumbing(&self) -> Plumbing {
        let mut p = Plumbing { llm_layers: self.llm.blocks.len(), llm_hidden: self.llm.hidden, fold: 1, ..Default::default() };
        match &self.arch {
            Arch::Idefics3(a) => {
                (p.tower_layers, p.tower_hidden, p.tower_heads, p.patch, p.tile) = (a.tower.layers(), a.tower.hidden, a.tower.heads, a.tower.patch, a.tile);
                p.fold = a.scale * a.scale;
                (p.connector, p.connector_in, p.connector_out) = ("pixel shuffle + linear", a.proj.cols, a.proj.rows);
            }
            Arch::Llava(a) => {
                (p.tower_layers, p.tower_hidden, p.tower_heads, p.patch, p.tile) = (a.tower.layers(), a.tower.hidden, a.tower.heads, a.tower.patch, a.tile);
                (p.connector, p.connector_in, p.connector_out) = ("2-layer MLP", a.fc1.cols, a.fc2.rows);
            }
            Arch::Qwen(a) => {
                (p.tower_layers, p.tower_hidden, p.tower_heads, p.patch) = (a.tower.layers(), a.tower.hidden, a.tower.heads, a.tower.patch);
                p.fold = a.tower.merge * a.tower.merge;
                (p.connector, p.connector_in, p.connector_out) = ("patch merger", a.tower.hidden * p.fold, a.tower.out_hidden);
            }
            Arch::Pali(a) => {
                (p.tower_layers, p.tower_hidden, p.tower_heads, p.patch, p.tile) = (a.tower.layers(), a.tower.hidden, a.tower.heads, a.tower.patch, a.tile);
                (p.connector, p.connector_in, p.connector_out) = ("linear", a.proj.cols, a.proj.rows);
            }
        }
        p
    }
}
