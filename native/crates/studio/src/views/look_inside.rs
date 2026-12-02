//! Look inside a vision-language model's answer (See → Look and Chat with pictures): attention from
//! the answer's tokens to the image tokens drawn over the picture (per layer / head, averaged or
//! per answer token; SmolVLM tiles and LLaVA-NeXT's base image apart from the global view, Qwen's
//! merged patches as one grid), the logit lens at the image positions, attribution by occluding
//! picture regions (a cancellable background job) with prompt-token attribution, and the
//! connector's rows against the text embeddings (nearest vocabulary tokens per patch).
//! Numbers from `engine::vlm_look`.

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::vlm::Vlm;
use modeldive_engine::vlm_look::{self, Look};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::jobs::Job;
use crate::lang::{mark, tr, trf};

/// What was asked: the rendered chat text, the pictures and the answer's tokens.
#[derive(Clone, PartialEq)]
pub struct Asked {
    pub text: String,
    pub pictures: Vec<String>,
    pub answer: Vec<u32>,
}

struct Pic {
    w: usize,
    h: usize,
    px: Vec<u32>,
}

pub struct Data {
    vlm: Arc<Vlm>,
    look: Look,
    pics: Vec<Pic>,
    images: Vec<modeldive_engine::image::Image>,
    answer_words: Vec<String>,
    words: Vec<String>,
    /// Whether the model has both a global view and tiles (SmolVLM split, LLaVA-NeXT).
    two_views: bool,
}

struct Occ {
    grid: usize,
    base: f32,
    maps: Vec<Vec<f32>>,
    prompt: Vec<(usize, f32)>,
}

pub const MODES: [&str; 4] = [mark("Attention"), mark("Logit lens"), mark("Occlusion"), mark("Connector")];

/// The longest answer looked at (attention is kept for every answer token).
const MAX_ANSWER: usize = 64;

#[derive(Default)]
pub struct Inside {
    asked: Option<Asked>,
    job: Option<Job<Arc<Data>>>,
    pub mode: usize,
    /// Attention: layer (== layers: every layer), head (== heads: every head), answer token.
    layer: f32,
    head: f32,
    token: Option<usize>,
    /// Lens layer (0 = the rows entering the LLM).
    lens_layer: f32,
    global: bool,
    cache: Option<((usize, usize, Option<usize>, bool), Vec<f32>)>,
    lens: HashMap<usize, Arc<Vec<Vec<(u32, f32)>>>>,
    lens_job: Option<(usize, Job<Vec<Vec<(u32, f32)>>>)>,
    near: Option<Arc<Vec<Vec<(u32, f32)>>>>,
    near_job: Option<Job<Vec<Vec<(u32, f32)>>>>,
    grid: f32,
    occ: Option<Arc<Occ>>,
    occ_job: Option<Job<Occ>>,
    pub run_occlusion: bool,
}

fn pic(img: &modeldive_engine::image::Image) -> Pic {
    let s = (480.0 / img.width.max(img.height).max(1) as f32).min(1.0);
    let (w, h) = (((img.width as f32 * s) as usize).max(1), ((img.height as f32 * s) as usize).max(1));
    let small = img.resize(w, h);
    let px = small.rgb.chunks(3).map(|p| 0xFF00_0000 | ((p[0].clamp(0.0, 255.0) as u32) << 16) | ((p[1].clamp(0.0, 255.0) as u32) << 8) | p[2].clamp(0.0, 255.0) as u32).collect();
    Pic { w, h, px }
}

impl Inside {
    pub fn busy(&self) -> bool {
        let running = |p: Option<&crate::jobs::Progress>, done: bool| p.is_some() && !done;
        running(self.job.as_ref().map(|j| &j.progress), self.job.as_ref().is_some_and(|j| j.result.is_some()))
            || self.lens_job.is_some()
            || self.near_job.is_some()
            || self.occ_job.is_some()
            || self.run_occlusion
    }

    pub fn cancel(&mut self) {
        for p in [self.job.as_ref().map(|j| &j.progress), self.lens_job.as_ref().map(|j| &j.1.progress), self.near_job.as_ref().map(|j| &j.progress), self.occ_job.as_ref().map(|j| &j.progress)].into_iter().flatten() {
            p.cancel();
        }
    }

    /// Start (or keep) the run for this question and answer.
    pub fn open(&mut self, vlm: Arc<Vlm>, asked: Asked) {
        if self.asked.as_ref() == Some(&asked) {
            return;
        }
        self.cancel();
        *self = Inside { mode: self.mode, run_occlusion: self.run_occlusion, lens_layer: if self.lens_layer > 0.0 { self.lens_layer } else { -1.0 }, grid: if self.grid < 2.0 { 6.0 } else { self.grid }, layer: f32::MAX, head: f32::MAX, ..Default::default() };
        self.asked = Some(asked.clone());
        self.job = Some(
            Job::spawn_model(move |p| {
                p.set(0.1, tr("Running the prompt and the answer"));
                let images: Vec<_> = asked.pictures.iter().map(|f| modeldive_engine::image::open(std::path::Path::new(f))).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
                let prompt = vlm.prepare(&asked.text, &images).map_err(|e| e.to_string())?;
                let answer = &asked.answer[..asked.answer.len().min(MAX_ANSWER)];
                let look = vlm.look_inside(&prompt, answer).map_err(|e| e.to_string())?;
                let answer_words = answer.iter().map(|&t| vlm.tokenizer.decode(&[t], false)).collect();
                let words = look.ids.iter().map(|&t| vlm.tokenizer.decode(&[t], false)).collect();
                let two_views = look.cells.iter().flatten().any(|c| c.global) && look.cells.iter().flatten().any(|c| !c.global);
                let pics = images.iter().map(pic).collect();
                Ok(Arc::new(Data { vlm: vlm.clone(), look, pics, images, answer_words, words, two_views }))
            })
            .named(&tr("Looking inside")),
        );
    }

    pub fn context(&self) -> String {
        let Some(d) = self.data() else { return "Look inside: not run yet.".into() };
        let share = d.look.image_share();
        let mut s = format!("Look inside ({}): {} image tokens, {} answer tokens, {} layers × {} heads. Attention share to the picture per layer: {}.", tr(MODES[self.mode]), d.look.places.len(), d.look.answer_len(), d.look.layers(), d.look.heads, share.iter().map(|v| format!("{:.0}%", v * 100.0)).collect::<Vec<_>>().join(" "));
        if let Some(o) = &self.occ {
            let best = o.maps.iter().flatten().cloned().fold(f32::MIN, f32::max);
            s.push_str(&format!(" Occlusion {}×{}: answer log-probability {:.2}, largest drop {:.2}.", o.grid, o.grid, o.base, best));
        }
        s
    }

    fn data(&self) -> Option<&Arc<Data>> {
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    pub fn data_json(&self) -> Json {
        let Some(d) = self.data() else { return Json::Null };
        let mut j = modeldive_core::obj! { "image_tokens" => d.look.places.len() as i64, "answer_tokens" => d.look.answer_len() as i64, "layers" => d.look.layers() as i64, "heads" => d.look.heads as i64,
            "image_share" => Json::Array(d.look.image_share().iter().map(|&v| Json::from(v as f64)).collect()) };
        if let Some(o) = &self.occ {
            j.insert("occlusion", modeldive_core::obj! { "grid" => o.grid as i64, "base_logprob" => o.base as f64, "maps" => Json::Array(o.maps.iter().map(|m| Json::Array(m.iter().map(|&v| Json::from(v as f64)).collect())).collect()) });
        }
        j
    }

    /// Settings from an action: mode, layer, head, token, grid, global, run.
    pub fn act(&mut self, args: &Json) -> String {
        let n = |k: &str| args.get(k).and_then(Json::as_f64);
        if let Some(m) = args.get("mode").and_then(Json::as_str) {
            self.mode = match m {
                "lens" | "logit_lens" => 1,
                "occlusion" => 2,
                "connector" => 3,
                _ => 0,
            };
        }
        if let Some(v) = n("layer") {
            self.layer = if v < 0.0 { f32::MAX } else { v as f32 };
            self.lens_layer = if v < 0.0 { -1.0 } else { v as f32 };
        }
        if let Some(v) = n("head") {
            self.head = if v < 0.0 { f32::MAX } else { v as f32 };
        }
        if let Some(v) = n("token") {
            self.token = (v >= 0.0).then_some(v as usize);
        }
        if let Some(v) = n("grid") {
            self.grid = v.clamp(2.0, 16.0) as f32;
        }
        if let Some(v) = args.get("global").and_then(Json::as_bool) {
            self.global = v;
        }
        if self.mode == 2 && args.get("run").and_then(Json::as_bool).unwrap_or(true) {
            self.run_occlusion = true;
        }
        format!("{} shown", tr(MODES[self.mode]))
    }

    pub fn draw(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.job.as_mut() else {
            ui.paragraph(r.pad(0.0, 8.0, 0.0, 0.0), &tr("Ask a question first: the inside view runs the prompt and its answer again with attention and the residual stream recorded."), 13.0, Font::Regular, t.ink2);
            return;
        };
        match job.done() {
            None => {
                ui.state.animating = true;
                let (f, m) = job.progress.get();
                ui.label(Rect::new(r.x, r.y + 8.0, r.w, 18.0), &m, 12.5, Font::Regular, t.ink2);
                ui.progress(Rect::new(r.x, r.y + 32.0, r.w.min(360.0), 6.0), f);
                return;
            }
            Some(Err(e)) => {
                let e = e.clone();
                ui.paragraph(r.pad(0.0, 8.0, 0.0, 0.0), &format!("⚠ {e}"), 13.0, Font::Regular, t.ink2);
                return;
            }
            Some(Ok(_)) => {}
        }
        let d = self.data().cloned().expect("data");
        self.pump(&d);
        // Mode tabs.
        let (top, rest) = r.take_top(34.0);
        let modes: Vec<String> = MODES.iter().map(|m| tr(m)).collect();
        let refs: Vec<&str> = modes.iter().map(String::as_str).collect();
        modeldive_ui::audit::bind("inside");
        if let Some(m) = ui.segmented(Rect::new(top.x, top.y, (top.w).min(520.0), 28.0), &refs, self.mode) {
            self.mode = m;
        }
        if d.two_views {
            modeldive_ui::audit::bind("inside");
            ui.checkbox(Rect::new(top.x + top.w.min(520.0) + 12.0, top.y + 2.0, 200.0, 24.0), &tr("Global image"), &mut self.global);
        }
        let (controls, body) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(54.0);
        let (picture_area, side) = if body.w > 760.0 { (Rect::new(body.x, body.y, body.w - 272.0, body.h), Rect::new(body.right() - 260.0, body.y, 260.0, body.h)) } else { (body, Rect::new(0.0, 0.0, 0.0, 0.0)) };
        let layers = d.look.layers();
        match self.mode {
            0 => self.attention(ui, &d, controls, picture_area, side, layers),
            1 => self.lens_mode(ui, &d, controls, picture_area, side, layers),
            2 => self.occlusion(ui, &d, controls, picture_area, side),
            _ => self.connector(ui, &d, controls, picture_area, side),
        }
    }

    fn pump(&mut self, d: &Arc<Data>) {
        if let Some((l, j)) = self.lens_job.as_mut() {
            match j.done() {
                Some(Ok(v)) => {
                    self.lens.insert(*l, Arc::new(v.clone()));
                    self.lens_job = None;
                }
                Some(Err(_)) => self.lens_job = None,
                None => {}
            }
        }
        if let Some(j) = self.near_job.as_mut() {
            match j.done() {
                Some(Ok(v)) => {
                    self.near = Some(Arc::new(v.clone()));
                    self.near_job = None;
                }
                Some(Err(_)) => self.near_job = None,
                None => {}
            }
        }
        if let Some(j) = self.occ_job.as_mut() {
            if j.done().is_some() {
                if let Some(Ok(o)) = j.result.take() {
                    self.occ = Some(Arc::new(o));
                }
                self.occ_job = None;
            }
        }
        if std::mem::take(&mut self.run_occlusion) && self.occ_job.is_none() {
            let (dd, grid) = (d.clone(), self.grid.round().max(2.0) as usize);
            let asked = self.asked.clone().expect("asked");
            self.occ_job = Some(
                Job::spawn_model(move |p| {
                    let answer = &asked.answer[..asked.answer.len().min(MAX_ANSWER)];
                    let (base, maps) = vlm_look::occlusion(&dd.vlm, &asked.text, &dd.images, answer, grid, &mut |done, total| {
                        p.set(done as f32 / (total as f32 + 1.0), trf("Hiding region {} of {}", &[&(done + 1).min(total), &total]));
                        !p.cancelled()
                    })
                    .map_err(|e| e.to_string())?;
                    p.set(0.95, tr("Dropping prompt words one at a time"));
                    let prompt = dd.vlm.prepare(&asked.text, &dd.images).map_err(|e| e.to_string())?;
                    let f = dd.look.features.clone();
                    let pa = vlm_look::prompt_attribution(&dd.vlm, &prompt, &f, answer, &mut |_, _| !p.cancelled()).map_err(|e| e.to_string())?;
                    Ok(Occ { grid, base, maps, prompt: pa })
                })
                .named(&tr("Occlusion")),
            );
        }
    }

    /// The picture(s) fitted into `r`, side by side: (picture index, screen rect).
    fn layout(d: &Data, r: Rect) -> Vec<(usize, Rect)> {
        let n = d.pics.len().max(1) as f32;
        let w = (r.w - 12.0 * (n - 1.0)) / n;
        d.pics
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let s = (w / p.w as f32).min(r.h / p.h as f32);
                let (pw, ph) = (p.w as f32 * s, p.h as f32 * s);
                (k, Rect::new(r.x + k as f32 * (w + 12.0) + (w - pw) / 2.0, r.y, pw, ph))
            })
            .collect()
    }

    fn cell_rect(pr: Rect, rect: [f32; 4]) -> Rect {
        let (x0, y0) = (pr.x + rect[0].max(0.0) * pr.w, pr.y + rect[1].max(0.0) * pr.h);
        let (x1, y1) = (pr.x + rect[2].min(1.0) * pr.w, pr.y + rect[3].min(1.0) * pr.h);
        Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    }

    /// Draw the pictures with one value per image token; returns the hovered token.
    fn overlay(&self, ui: &mut Ui, d: &Data, r: Rect, values: &[f32], color: &dyn Fn(f32) -> modeldive_ui::canvas::Color) -> Option<usize> {
        let mut hovered = None;
        let lay = Self::layout(d, r);
        for &(k, pr) in &lay {
            let p = &d.pics[k];
            ui.canvas.draw_image(&p.px, p.w, p.h, pr, true);
        }
        let want_global = !d.two_views || self.global;
        for (i, c) in d.look.cells.iter().enumerate() {
            let Some(c) = c else { continue };
            if d.two_views && c.global != want_global {
                continue;
            }
            let Some(&(_, pr)) = lay.iter().find(|(k, _)| *k == c.picture) else { continue };
            let cr = Self::cell_rect(pr, c.rect);
            let v = values.get(i).copied().unwrap_or(0.0);
            ui.canvas.fill_rect(cr, color(v));
            if ui.hover(cr) {
                hovered = Some(i);
                ui.canvas.stroke_round_rect(cr, 0.0, 1.5, ui.theme.ink);
            }
        }
        hovered
    }

    /// A control's name at the leading edge and its value at the trailing edge.
    fn name_value(ui: &mut Ui, r: Rect, name: &str, value: &str) {
        let t = ui.theme.clone();
        if ui.state.rtl {
            ui.label_right(r, name, 11.5, Font::Regular, t.ink2);
            ui.label(r, value, 11.5, Font::Mono, t.ink);
        } else {
            ui.label(r, name, 11.5, Font::Regular, t.ink2);
            ui.label_right(r, value, 11.5, Font::Mono, t.ink);
        }
    }

    /// A bar of length `w` inside `track`, growing from the leading edge.
    fn bar(ui: &Ui, track: Rect, w: f32) -> Rect {
        if ui.state.rtl {
            Rect::new(track.right() - w, track.y, w, track.h)
        } else {
            Rect::new(track.x, track.y, w, track.h)
        }
    }

    fn layer_slider(ui: &mut Ui, r: Rect, label: &str, wid: &str, v: &mut f32, hi: usize, all: bool, show: &dyn Fn(usize) -> String) {
        let mut x = if *v as usize > hi { hi as f32 } else { *v };
        let shown = if all && x as usize >= hi { tr("all") } else { show(x as usize) };
        Self::name_value(ui, Rect::new(r.x, r.y, r.w, 16.0), label, &shown);
        modeldive_ui::audit::bind("inside");
        if ui.slider_mirrored(id(wid), Rect::new(r.x, r.y + 18.0, r.w, 20.0), &mut x, 0.0, hi as f32) {
            *v = x.round();
        }
    }

    fn attention(&mut self, ui: &mut Ui, d: &Data, controls: Rect, area: Rect, side: Rect, layers: usize) {
        let t = ui.theme.clone();
        let w = (controls.w - 24.0) / 2.0;
        let first = ui.at(controls, 0.0, w.min(300.0), controls.y, 40.0);
        let second = ui.at(controls, w.min(300.0) + 24.0, w.min(300.0), controls.y, 40.0);
        Self::layer_slider(ui, first, &tr("Layer"), "vl-layer", &mut self.layer, layers, true, &|l| format!("{}", l + 1));
        Self::layer_slider(ui, second, &tr("Head"), "vl-head", &mut self.head, d.look.heads, true, &|h| format!("{}", h + 1));
        let layer = (self.layer < layers as f32).then_some(self.layer as usize);
        let head = (self.head < d.look.heads as f32).then_some(self.head as usize);
        let key = (layer.unwrap_or(usize::MAX), head.unwrap_or(usize::MAX), self.token, self.global);
        if self.cache.as_ref().is_none_or(|(k, _)| *k != key) {
            self.cache = Some((key, d.look.to_image(layer, head, self.token)));
        }
        let values = self.cache.as_ref().map(|c| c.1.clone()).unwrap_or_default();
        // Answer tokens to pick from.
        let (chips, pic_area) = area.take_bottom(64.0);
        let pic_area = Rect::new(pic_area.x, pic_area.y, pic_area.w, pic_area.h);
        let shown: Vec<f32> = values.iter().zip(&d.look.cells).filter(|(_, c)| c.is_some_and(|c| !d.two_views || c.global == self.global)).map(|(v, _)| *v).collect();
        // Scale to the 98th percentile: one sink token would otherwise wash out the rest.
        let mut sorted = shown.clone();
        sorted.sort_by(f32::total_cmp);
        let max = sorted.get((sorted.len() as f32 * 0.98) as usize).or(sorted.last()).copied().unwrap_or(1e-9).max(1e-9);
        let hovered = self.overlay(ui, d, pic_area, &values, &|v| t.sequential(v / max).with_alpha(0.25 + 0.55 * (v / max).clamp(0.0, 1.0)));
        if let Some(i) = hovered {
            ui.tip_here(trf("Image token {} · {}% of the attention", &[&(i + 1), &format!("{:.2}", values[i] * 100.0)]));
        }
        let mut x = chips.x;
        let y = chips.bottom() - 52.0;
        ui.label(Rect::new(chips.x, y - 4.0, chips.w, 14.0), &tr("Answer tokens (click one; click again for all)"), 11.0, Font::Regular, t.ink2);
        for (k, word) in d.answer_words.iter().enumerate() {
            let label = word.replace('\n', "⏎");
            let cw = ui.text_width(&label, 12.0, Font::Mono) + 14.0;
            if x + cw > chips.right() {
                break;
            }
            let rr = Rect::new(x, y + 14.0, cw, 24.0);
            let on = self.token == Some(k);
            ui.canvas.fill_round_rect(rr, 6.0, if on { t.series.with_alpha(0.35) } else { t.wash });
            ui.label_center(rr, &label, 12.0, Font::Mono, t.ink);
            modeldive_ui::audit::bind("inside");
            if ui.clicked(rr) {
                self.token = if on { None } else { Some(k) };
            }
            x += cw + 4.0;
        }
        // Side: the share of attention that goes to the picture, per layer.
        if side.w > 0.0 {
            ui.label(Rect::new(side.x, side.y, side.w, 18.0), &tr("Attention to the picture, per layer"), 12.0, Font::Bold, t.ink);
            let share = d.look.image_share();
            let bh = ((side.h - 30.0) / share.len().max(1) as f32).clamp(3.0, 16.0);
            for (l, s) in share.iter().enumerate() {
                let y = side.y + 26.0 + l as f32 * bh;
                let on = layer == Some(l);
                let track = ui.at(side, 28.0, side.w - 72.0, y, bh - 1.0);
                ui.canvas.fill_rect(Self::bar(ui, track, track.w * s.clamp(0.0, 1.0)), if on { t.series } else { t.series.with_alpha(0.5) });
                if bh >= 10.0 {
                    ui.label_center(ui.at(side, 0.0, 24.0, y - 1.0, bh), &format!("{}", l + 1), 10.0, Font::Mono, t.ink2);
                    ui.label_center(ui.at(side, side.w - 40.0, 40.0, y - 1.0, bh), &format!("{:.0}%", s * 100.0), 10.0, Font::Mono, t.ink2);
                }
                let row = Rect::new(side.x, y, side.w, bh);
                if ui.clicked(row) {
                    self.layer = l as f32;
                }
            }
        }
    }
}

fn shown(w: &str) -> String {
    let t = w.trim();
    if t.is_empty() { w.replace(' ', "␣").replace('\n', "⏎") } else { t.to_string() }
}

impl Inside {
    fn top_words(&self, d: &Data, top: &[(u32, f32)], n: usize) -> String {
        top.iter().take(n).map(|(t, p)| format!("“{}” {:.2}", shown(&d.vlm.tokenizer.decode(&[*t], false)), p)).collect::<Vec<_>>().join("  ")
    }

    fn words_on(&self, ui: &mut Ui, d: &Data, area: Rect, table: &[Vec<(u32, f32)>], what: &str) {
        let t = ui.theme.clone();
        let values: Vec<f32> = table.iter().map(|v| v.first().map_or(0.0, |x| x.1)).collect();
        let max = values.iter().cloned().fold(1e-9, f32::max);
        let hovered = self.overlay(ui, d, area, &values, &|v| t.sequential(v / max).with_alpha(0.3 + 0.4 * (v / max).clamp(0.0, 1.0)));
        // The top word on cells wide enough to read.
        let lay = Self::layout(d, area);
        let want_global = !d.two_views || self.global;
        for (i, c) in d.look.cells.iter().enumerate() {
            let Some(c) = c else { continue };
            if d.two_views && c.global != want_global {
                continue;
            }
            let Some(&(_, pr)) = lay.iter().find(|(k, _)| *k == c.picture) else { continue };
            let cr = Self::cell_rect(pr, c.rect);
            if cr.w >= 30.0 && cr.h >= 14.0 {
                if let Some((tok, _)) = table.get(i).and_then(|v| v.first()) {
                    let w = d.vlm.tokenizer.decode(&[*tok], false);
                    ui.label_center(cr, w.trim(), (cr.h * 0.45).min(11.0), Font::Mono, t.ink);
                }
            }
        }
        if let Some(i) = hovered {
            if let Some(top) = table.get(i) {
                ui.tip_here(format!("{} {}: {}", what, i + 1, self.top_words(d, top, 5)));
            }
        }
    }

    fn lens_mode(&mut self, ui: &mut Ui, d: &Arc<Data>, controls: Rect, area: Rect, side: Rect, layers: usize) {
        let t = ui.theme.clone();
        if self.lens_layer < 0.0 {
            // Start two thirds of the way up, where image tokens begin to read as words.
            self.lens_layer = (layers * 2 / 3) as f32;
        }
        let lens = ui.at(controls, 0.0, controls.w.min(420.0), controls.y, 40.0);
        Self::layer_slider(ui, lens, &tr("After layer"), "vl-lens", &mut self.lens_layer, layers, false, &|l| if l == 0 { tr("input") } else { format!("{l}") });
        let l = (self.lens_layer as usize).min(layers);
        match self.lens.get(&l).cloned() {
            Some(table) => {
                self.words_on(ui, d, area, &table, &tr("Image token"));
                if side.w > 0.0 {
                    ui.paragraph(Rect::new(side.x, side.y, side.w, 120.0), &tr("Each image token's residual vector read through the final norm and the output head: the word the language model would say there if it stopped at this layer. Hover a patch for its top five."), 12.0, Font::Regular, t.ink2);
                    // Most common top words.
                    let mut counts: HashMap<u32, usize> = HashMap::new();
                    for v in table.iter() {
                        if let Some((tok, _)) = v.first() {
                            *counts.entry(*tok).or_insert(0) += 1;
                        }
                    }
                    let mut c: Vec<(u32, usize)> = counts.into_iter().collect();
                    c.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    for (k, (tok, n)) in c.iter().take(12).enumerate() {
                        let y = side.y + 130.0 + k as f32 * 18.0;
                        ui.label(Rect::new(side.x, y, side.w - 40.0, 16.0), &format!("“{}”", shown(&d.vlm.tokenizer.decode(&[*tok], false))), 12.0, Font::Mono, t.ink);
                        ui.label_right(Rect::new(side.x, y, side.w, 16.0), &format!("{n}"), 12.0, Font::Mono, t.ink2);
                    }
                }
            }
            None => {
                if self.lens_job.as_ref().is_none_or(|(k, _)| *k != l) {
                    if let Some((_, j)) = &self.lens_job {
                        j.cancel();
                    }
                    let dd = d.clone();
                    self.lens_job = Some((l, Job::spawn(move |_| Ok(dd.look.lens(&dd.vlm.llm, l, 5))).named(&tr("Logit lens"))));
                }
                ui.state.animating = true;
                self.overlay(ui, d, area, &[], &|_| t.ink.with_alpha(0.0));
                ui.label(Rect::new(controls.x, controls.bottom() - 10.0, controls.w, 14.0), &tr("Reading the image tokens through the output head…"), 11.5, Font::Regular, t.ink2);
            }
        }
    }

    fn connector(&mut self, ui: &mut Ui, d: &Arc<Data>, controls: Rect, area: Rect, side: Rect) {
        let t = ui.theme.clone();
        ui.paragraph(Rect::new(controls.x, controls.y, controls.w.min(700.0), 44.0), &tr("The connector's output for each patch beside the text embeddings: the vocabulary tokens whose input embeddings point the same way (cosine similarity). Image tokens usually sit far from every word."), 12.0, Font::Regular, t.ink2);
        match self.near.clone() {
            Some(table) => {
                self.words_on(ui, d, area, &table, &tr("Patch"));
                if side.w > 0.0 {
                    let best: Vec<f32> = table.iter().filter_map(|v| v.first().map(|x| x.1)).collect();
                    let mean = best.iter().sum::<f32>() / best.len().max(1) as f32;
                    let max = best.iter().cloned().fold(f32::MIN, f32::max);
                    ui.label(Rect::new(side.x, side.y, side.w, 18.0), &tr("Nearest word, cosine"), 12.0, Font::Bold, t.ink);
                    ui.label(Rect::new(side.x, side.y + 24.0, side.w, 16.0), &trf("mean {} · best {}", &[&format!("{mean:.3}"), &format!("{max:.3}")]), 12.0, Font::Mono, t.ink2);
                }
            }
            None => {
                if self.near_job.is_none() {
                    let dd = d.clone();
                    self.near_job = Some(
                        Job::spawn(move |p| {
                            p.set(0.1, tr("Comparing with every word's embedding"));
                            vlm_look::nearest_tokens(&dd.vlm.llm, &dd.look.features, 5, &|| p.cancelled()).map_err(|e| e.to_string())
                        })
                        .named(&tr("Connector")),
                    );
                }
                ui.state.animating = true;
                self.overlay(ui, d, area, &[], &|_| t.ink.with_alpha(0.0));
            }
        }
    }

    fn occlusion(&mut self, ui: &mut Ui, d: &Data, controls: Rect, area: Rect, side: Rect) {
        let t = ui.theme.clone();
        let g = ui.at(controls, 0.0, controls.w.min(260.0), controls.y, 40.0);
        let mut grid = self.grid.max(2.0);
        Self::name_value(ui, Rect::new(g.x, g.y, g.w, 16.0), &tr("Grid"), &format!("{0} × {0}", grid as usize));
        modeldive_ui::audit::bind("inside");
        if ui.slider_mirrored(id("vl-grid"), Rect::new(g.x, g.y + 18.0, g.w, 20.0), &mut grid, 2.0, 16.0) {
            self.grid = grid.round();
        }
        let b = ui.at(controls, g.w + 20.0, 150.0, controls.y + 6.0, 30.0);
        if let Some(j) = &self.occ_job {
            ui.state.animating = true;
            let (f, m) = j.progress.get();
            modeldive_ui::audit::bind("inside");
            if ui.button(b, &tr("Stop"), ButtonKind::Normal) {
                j.cancel();
            }
            ui.label(ui.at(controls, g.w + 182.0, 320.0, controls.y + 4.0, 16.0), &m, 11.5, Font::Regular, t.ink2);
            ui.progress(ui.at(controls, g.w + 182.0, 240.0, controls.y + 26.0, 5.0), f);
        } else {
            modeldive_ui::audit::bind("inside");
            if ui.button(b, &tr("Hide regions"), ButtonKind::Primary) {
                self.run_occlusion = true;
            }
        }
        let lay = Self::layout(d, area);
        for &(k, pr) in &lay {
            let p = &d.pics[k];
            ui.canvas.draw_image(&p.px, p.w, p.h, pr, true);
        }
        let Some(o) = self.occ.clone() else {
            ui.label(Rect::new(area.x, area.bottom() - 18.0, area.w, 16.0), &tr("Each region is filled with the picture's mean colour in turn and the answer scored again."), 11.5, Font::Regular, t.ink2);
            return;
        };
        let m = o.maps.iter().flatten().map(|v| v.abs()).fold(1e-6, f32::max);
        for &(k, pr) in &lay {
            let Some(map) = o.maps.get(k) else { continue };
            for (i, v) in map.iter().enumerate() {
                let (r, c) = (i / o.grid, i % o.grid);
                let g = o.grid as f32;
                let cr = Self::cell_rect(pr, [c as f32 / g, r as f32 / g, (c + 1) as f32 / g, (r + 1) as f32 / g]);
                ui.canvas.fill_rect(cr, t.diverging(v / m).with_alpha(0.25 + 0.5 * (v.abs() / m)));
                if ui.hover(cr) {
                    ui.tip_here(trf("Hiding this region changes the answer's log-probability by {}", &[&format!("{:+.3}", -v)]));
                }
            }
        }
        if side.w > 0.0 {
            ui.label(Rect::new(side.x, side.y, side.w, 18.0), &tr("Prompt words that matter"), 12.0, Font::Bold, t.ink);
            ui.label(Rect::new(side.x, side.y + 20.0, side.w, 16.0), &trf("answer log-probability {}", &[&format!("{:.2}", o.base)]), 11.0, Font::Mono, t.ink2);
            let mut top: Vec<(usize, f32)> = o.prompt.clone();
            top.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            let pm = top.first().map_or(1e-6, |x| x.1.abs().max(1e-6));
            for (k, (pos, v)) in top.iter().take(((side.h - 50.0) / 20.0).max(0.0) as usize).enumerate() {
                let y = side.y + 44.0 + k as f32 * 20.0;
                let w = d.words.get(*pos).map(|s| s.replace('\n', "⏎")).unwrap_or_default();
                let track = ui.at(side, 110.0, side.w - 160.0, y + 3.0, 12.0);
                ui.canvas.fill_rect(Self::bar(ui, track, track.w * v.abs() / pm), t.diverging(v / pm));
                ui.label(ui.at(side, 0.0, 106.0, y, 18.0), &format!("“{}”", w.trim()), 11.5, Font::Mono, t.ink);
                ui.label_center(ui.at(side, side.w - 48.0, 48.0, y, 18.0), &format!("{v:+.2}"), 11.0, Font::Mono, t.ink2);
            }
        }
    }
}
