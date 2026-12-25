//! The Live view's two-tower style (CLIP, SigLIP): the picture's patches rise through the image
//! tower on the left, the text's tokens through the text tower on the right, layer by layer,
//! and the two pooled vectors meet at the top in one similarity score. Every value drawn is
//! measured on the open model: per layer, the size of every patch / token and where the pooled
//! token (class token, end-of-text or last token) looks.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::clip::{dot, normalized, Clip};
use modeldive_engine::vit::Focus;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::media::heat;
use super::{error, working};
use crate::components::prompt_box;
use crate::glossary::{c, BG, GOLD, INK, MUTED, ORANGE, PANEL, TEAL};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::workspace::PromptSync;
use super::eqflow::{families2, Opts};
use crate::Ctx;

pub struct Towers {
    pub picture: (usize, usize, Vec<u32>),
    pub grid: (usize, usize),
    /// Per image layer: patch sizes (grid order) and the pooled token's attention (patches).
    pub image_layers: Vec<(Vec<f32>, Vec<f32>)>,
    pub pieces: Vec<String>,
    /// Per text layer: token sizes and the pooled token's attention.
    pub text_layers: Vec<(Vec<f32>, Vec<f32>)>,
    pub pooled_at: usize,
    pub cosine: f32,
    pub score: f32,
    pub prob: f32,
    pub siglip: bool,
    /// Both pooled vectors, and what the model multiplies and adds.
    pub image: Vec<f32>,
    pub words: Vec<f32>,
    pub scale: f32,
    pub bias: f32,
}

#[derive(Default)]
pub struct LiveClip {
    pub text: String,
    job: Option<Job<Arc<Towers>>>,
    sync: PromptSync,
    shown: Option<Instant>,
    file: String,
}

fn measure(m: &Clip, file: &str, text: &str) -> Result<Towers, String> {
    let image = if file.is_empty() {
        modeldive_engine::image::Image { width: 224, height: 224, rgb: super::tutorial_data::test_picture(224, 224) }
    } else {
        modeldive_engine::image::open(std::path::Path::new(file)).map_err(|e| e.to_string())?
    };
    let px = m.prepare(&image);
    let mut image_layers = Vec::new();
    let out = m
        .image(&px.values, px.height, px.width, Focus::Class, |l| {
            let np = l.norms.len();
            let heads = (l.heads.len() / np.max(1)).max(1);
            let att = (0..np).map(|i| (0..heads).map(|h| l.heads[h * np + i]).sum::<f32>() / heads as f32).collect();
            image_layers.push((l.norms.clone(), att));
        })
        .map_err(|e| e.to_string())?;
    let tok = m.tokenize(text);
    let mut text_layers = Vec::new();
    let to = m.text_ids(&tok.ids, |l| text_layers.push((l.norms[..tok.real].to_vec(), l.attention[..tok.real].to_vec()))).map_err(|e| e.to_string())?;
    let cosine = dot(&normalized(&out.embeds), &normalized(&to.embeds));
    let score = cosine * m.logit_scale.exp() + m.logit_bias.unwrap_or(0.0);
    let picture = (px.width, px.height, px.shown.rgb.chunks(3).map(|v| 0xFF00_0000 | ((v[0].clamp(0.0, 255.0) as u32) << 16) | ((v[1].clamp(0.0, 255.0) as u32) << 8) | v[2].clamp(0.0, 255.0) as u32).collect());
    Ok(Towers {
        picture,
        grid: (out.grid_h, out.grid_w),
        image_layers,
        pieces: tok.pieces[..tok.real].to_vec(),
        text_layers,
        pooled_at: to.pooled_at.min(tok.real.saturating_sub(1)),
        cosine,
        score,
        prob: 1.0 / (1.0 + (-score).exp()),
        siglip: m.logit_bias.is_some(),
        image: out.embeds,
        words: to.embeds,
        scale: m.logit_scale.exp(),
        bias: m.logit_bias.unwrap_or(0.0),
    })
}

impl LiveClip {
    pub fn context(&self) -> String {
        let mut s = format!("Live view, two-tower style, picture \"{}\", text \"{}\". ", if self.file.is_empty() { "generated test picture" } else { &self.file }, self.text);
        if let Some(Some(Ok(t))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("{} image layers, {} text layers; cosine {:.3}, score {:.2}.", t.image_layers.len(), t.text_layers.len(), t.cosine, t.score));
        }
        s
    }

    pub fn run(&mut self, prompt: Option<&str>) {
        if let Some(p) = prompt {
            self.text = p.to_string();
        }
        self.job = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Clip>) {
        if self.text.is_empty() {
            self.text = "a photo of a flower".into();
        }
        let file = ctx.ws.file.clone().filter(|f| crate::workspace::PICTURE.iter().any(|e| f.to_lowercase().ends_with(e))).unwrap_or_default();
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (bar, stage) = r.take_top(46.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        if prompt_box(ui, Rect::new(bar.x, bar.y, bar.w, 34.0), ("live-clip", &tr("Compare")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() || file != self.file {
            self.file = file.clone();
            let (text, m) = (self.text.clone(), model.clone());
            self.shown = None;
            self.job = Some(Job::spawn_model(move |p| {
                p.set(0.2, tr("Running both towers"));
                measure(&m, &file, &text).map(Arc::new)
            }).named(&tr("Live")));
        }
        ui.canvas.fill_round_rect(stage, 10.0, c(BG));
        let Some(job) = self.job.as_mut() else { return };
        let t = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, stage, &msg, k);
            }
            Some(Err(e)) => return error(ui, stage, &e.clone()),
            Some(Ok(t)) => t.clone(),
        };
        if ctx.settings.equations {
            let o = Opts { view: "Live", knobs: Vec::new(), status: trf("cosine {} · score {}", &[&format!("{:.3}", t.cosine), &format!("{:.2}", t.score)]), live: false, action: "equations" };
            let key = format!("{:p}", Arc::as_ptr(&t));
            let text = self.text.clone();
            ctx.eq.show(ui, stage.inset(12.0), "towers", key, &o, || {
                let t = t.clone();
                Box::new(move || Ok(families2::towers(&t.image, &[(text, t.words.clone())], t.scale, t.bias, t.siglip, 0)))
            });
            return;
        }
        let start = *self.shown.get_or_insert_with(Instant::now);
        let clock = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or_else(|| start.elapsed().as_secs_f32());
        let li = t.image_layers.len().max(1);
        let lt = t.text_layers.len().max(1);
        let rise = 0.35;
        let end = (li.max(lt) as f32) * rise + 1.2;
        if clock < end + 0.5 {
            ui.state.animating = true;
        }
        let inner = stage.inset(14.0);
        let phase = if clock < end - 1.0 { tr("Patches rise through the image tower, tokens through the text tower") } else { tr("The two pooled vectors meet: one similarity score") };
        ui.label(Rect::new(inner.x, inner.y, inner.w, 18.0), &phase, 13.0, Font::Medium, c(INK));
        let body = inner.pad(0.0, 26.0, 0.0, 0.0);
        let (meet, towers) = body.take_top(86.0);
        let (left, right) = towers.take_left(towers.w * 0.5);
        self.image_tower(ui, left.pad(0.0, 8.0, 8.0, 0.0), &t, clock, rise);
        self.text_tower(ui, right.pad(8.0, 8.0, 0.0, 0.0), &t, clock, rise);
        // The meeting point.
        let k = ((clock - (end - 1.2)) / 0.8).clamp(0.0, 1.0);
        let box_r = Rect::new(meet.x + meet.w * 0.3, meet.y + 4.0, meet.w * 0.4, meet.h - 10.0);
        ui.canvas.fill_round_rect(box_r, 10.0, c(PANEL));
        ui.canvas.stroke_round_rect(box_r, 10.0, 1.5, c(GOLD).with_alpha(0.3 + 0.7 * k));
        if k > 0.0 {
            ui.label_center(Rect::new(box_r.x, box_r.y + 8.0, box_r.w, 24.0), &trf("cosine {} · score {}", &[&format!("{:.3}", t.cosine), &format!("{:.2}", t.score)]), 15.0, Font::Medium, c(GOLD).with_alpha(k));
            let how = if t.siglip { trf("sigmoid: {}% that this text matches", &[&format!("{:.1}", t.prob * 100.0)]) } else { tr("softmax needs other texts to compete: see the See view") };
            ui.label_center(Rect::new(box_r.x, box_r.y + 38.0, box_r.w, 18.0), &how, 11.0, Font::Mono, c(MUTED).with_alpha(k));
        }
    }

    fn image_tower(&self, ui: &mut Ui, r: Rect, t: &Towers, clock: f32, rise: f32) {
        ui.canvas.fill_round_rect(r, 8.0, c(PANEL));
        ui.label(Rect::new(r.x + 10.0, r.y + 4.0, r.w - 20.0, 16.0), &trf("IMAGE TOWER · {} layers · patch sizes, class-token attention", &[&t.image_layers.len()]), 9.5, Font::Bold, c(MUTED));
        let a = r.inset(10.0).pad(0.0, 18.0, 0.0, 0.0);
        let (gh, gw) = t.grid;
        let n = t.image_layers.len();
        if gh == 0 || n == 0 {
            return;
        }
        // The picture at the bottom; layers stack upward as they are reached.
        let (stack, pic) = a.take_top(a.h - a.h.min(150.0));
        let side = pic.h - 6.0;
        let pr = Rect::new(pic.x + (pic.w - side) / 2.0, pic.y + 6.0, side, side);
        ui.canvas.draw_image(&t.picture.2, t.picture.0, t.picture.1, pr, true);
        let reached = ((clock / rise) as usize).min(n);
        let row_h = (stack.h / n as f32).max(6.0);
        for (l, (norms, att)) in t.image_layers.iter().enumerate().take(reached) {
            let y = stack.bottom() - (l + 1) as f32 * row_h;
            let tile_h = row_h - 3.0;
            let tile_w = tile_h * gw as f32 / gh as f32;
            ui.label(Rect::new(stack.x, y, 30.0, tile_h), &format!("L{l}"), 9.0, Font::Mono, c(MUTED));
            if norms.len() == gh * gw {
                let img = heat(norms, c(TEAL), 0.8);
                ui.canvas.draw_image(&img, gw, gh, Rect::new(stack.x + 32.0, y, tile_w, tile_h), false);
            }
            if att.len() == gh * gw {
                let img = heat(att, c(ORANGE), 0.6);
                ui.canvas.draw_image(&img, gw, gh, Rect::new(stack.x + 40.0 + tile_w, y, tile_w, tile_h), false);
            }
        }
    }

    fn text_tower(&self, ui: &mut Ui, r: Rect, t: &Towers, clock: f32, rise: f32) {
        ui.canvas.fill_round_rect(r, 8.0, c(PANEL));
        ui.label(Rect::new(r.x + 10.0, r.y + 4.0, r.w - 20.0, 16.0), &trf("TEXT TOWER · {} layers · token sizes, pooled-token attention", &[&t.text_layers.len()]), 9.5, Font::Bold, c(MUTED));
        let a = r.inset(10.0).pad(0.0, 18.0, 0.0, 0.0);
        let n = t.text_layers.len();
        let nt = t.pieces.len();
        if n == 0 || nt == 0 {
            return;
        }
        let (stack, chips) = a.take_top(a.h - 40.0);
        let w = chips.w / nt as f32;
        for (i, p) in t.pieces.iter().enumerate() {
            let cr = Rect::new(chips.x + i as f32 * w + 1.0, chips.y + 10.0, w - 2.0, 24.0);
            ui.canvas.fill_round_rect(cr, 4.0, c(if i == t.pooled_at { GOLD } else { INK }).with_alpha(0.12));
            ui.label_center(cr, p.trim(), 9.5, Font::Mono, c(if i == t.pooled_at { GOLD } else { INK }));
        }
        let reached = ((clock / rise) as usize).min(n);
        let row_h = (stack.h / n as f32).max(6.0);
        for (l, (norms, att)) in t.text_layers.iter().enumerate().take(reached) {
            let y = stack.bottom() - (l + 1) as f32 * row_h;
            let top_n = norms.iter().cloned().fold(1e-6f32, f32::max);
            let top_a = att.iter().cloned().fold(1e-6f32, f32::max);
            for i in 0..nt.min(norms.len()) {
                let x = chips.x + i as f32 * w;
                let hn = (row_h - 3.0) * (norms[i] / top_n).clamp(0.0, 1.0);
                ui.canvas.fill_rect(Rect::new(x + w * 0.15, y + row_h - 3.0 - hn, w * 0.3, hn), c(TEAL).with_alpha(0.8));
                let ha = (row_h - 3.0) * (att.get(i).copied().unwrap_or(0.0) / top_a).clamp(0.0, 1.0);
                ui.canvas.fill_rect(Rect::new(x + w * 0.55, y + row_h - 3.0 - ha, w * 0.3, ha), c(ORANGE).with_alpha(0.8));
            }
        }
    }
}

// The headset scene (6k round two): both towers, every layer's real patch attention and
// token sizes as planes and bars, and the match score.
impl LiveClip {
    pub fn xr_scene(&self, model: &str) -> Option<crate::xr::scene::Scene> {
        use crate::xr::families::{map_stack, stats, MapLayer};
        use crate::xr::scene::{Node, Pick};
        let t = self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())?;
        let (gh, gw) = t.grid;
        let stack: Vec<MapLayer> = t.image_layers.iter().enumerate().map(|(l, (norms, att))| MapLayer { label: format!("{} L{l}", tr("image")), rows: gh, cols: gw, values: att.iter().skip(att.len().saturating_sub(gh * gw)).copied().collect(), heads: Vec::new(), info: format!("{} · {}", tr("attention"), stats(att)) + &format!(" · norms {}", stats(norms)), pick: Pick { layer: Some(l), ..Default::default() } }).collect();
        let mut s = map_stack("Live", "vision", &format!("{model} — {} {:.3}", tr("cosine"), t.cosine), &stack, None, None);
        for (l, (norms, att)) in t.text_layers.iter().enumerate() {
            s.nodes.push(Node::panel(format!("T{l}"), [0.75, 0.1 + l as f32 * (1.3 / t.text_layers.len().max(1) as f32), 0.0], 0.3, 0.04).label(format!("{} L{l}", tr("text"))).bars(norms).info(format!("{} · {}", t.pieces.join(" "), stats(att))));
        }
        s.nodes.push(Node::panel("P.score", [-0.75, 0.8, 0.0], 0.3, 0.12).label(format!("{} {:.1}%", tr("match"), t.prob * 100.0)).bars(&[t.cosine.max(0.0), t.prob]).info(format!("cosine {:.4} · score {:.3}", t.cosine, t.score)));
        Some(s)
    }
}
