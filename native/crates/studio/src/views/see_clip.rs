//! The See view for two-tower image–text models (CLIP, SigLIP): zero-shot classification (labels
//! one per line through a prompt template), an image × text similarity matrix, a text-query heat
//! map over the patch grid (an approximation of where the text matches, not a trained output) and
//! the image tower's patch attention (the ViT page, `see_vit`).

use std::sync::Arc;

use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use modeldive_engine::clip::{dot, normalized, Clip, Kind};
use modeldive_engine::vit::Focus;
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, ceiling, loading, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, TEAL};
use crate::Ctx;

pub const TABS: [&str; 4] = [mark("Zero-shot"), mark("Similarity"), mark("Text heat map"), mark("Attention")];
const ZERO: usize = 0;
const MATRIX: usize = 1;
const HEAT: usize = 2;
const ATTN: usize = 3;

type Picture = (usize, usize, Vec<u32>);

pub enum Answer {
    Zero { picture: Picture, labels: Vec<String>, scores: Vec<f32>, probs: Vec<f32>, prompts: usize },
    Matrix { names: Vec<String>, thumbs: Vec<Picture>, texts: Vec<String>, cos: Vec<f32>, probs: Vec<f32> },
    Heat { picture: Picture, grid: (usize, usize), sims: Vec<f32>, query: String, score: f32, patch: usize },
}

pub struct SeeClip {
    pub tab: usize,
    pub path: String,
    pub labels: String,
    pub template: String,
    pub query: String,
    /// Similarity matrix: picture paths and texts, one per line.
    pub pictures: String,
    pub texts: String,
    pub run_next: bool,
    offered: bool,
    pub choosing: bool,
    job: Option<Job<Answer>>,
    pub answer: Option<Answer>,
    files: crate::workspace::FileSync,
    seen_prompt: u64,
    /// The main picture resampled to its on-screen size once (device pixels).
    scaled: Option<(usize, usize, Vec<u32>)>,
    pub vit: super::see_vit::SeeVit,
}

fn env(k: &str, d: &str) -> String {
    std::env::var(k).map(|v| v.replace("\\n", "\n")).unwrap_or_else(|_| d.to_string())
}

impl Default for SeeClip {
    fn default() -> Self {
        let path = std::env::var("MODELDIVE_FILE").unwrap_or_default();
        SeeClip {
            tab: std::env::var("MODELDIVE_SEE_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(3),
            labels: env("MODELDIVE_CLIP_LABELS", "cat\ndog\nflower\nbuilding\ncar\ndiagram"),
            template: env("MODELDIVE_CLIP_TEMPLATE", "a photo of a {}."),
            query: env("MODELDIVE_CLIP_QUERY", "a flower"),
            pictures: env("MODELDIVE_CLIP_PICTURES", &path),
            texts: env("MODELDIVE_CLIP_TEXTS", "a photo of a flower\na photo of a building\na photo of a cat\na diagram"),
            path,
            run_next: false,
            offered: false,
            choosing: false,
            job: None,
            answer: None,
            files: Default::default(),
            seen_prompt: 0,
            scaled: None,
            vit: super::see_vit::SeeVit::new(),
        }
    }
}

fn argb(px: &modeldive_engine::vit_prep::Pixels) -> Picture {
    (px.width, px.height, px.shown.rgb.chunks(3).map(|v| 0xFF00_0000 | ((v[0].clamp(0.0, 255.0) as u32) << 16) | ((v[1].clamp(0.0, 255.0) as u32) << 8) | v[2].clamp(0.0, 255.0) as u32).collect())
}

fn lines(s: &str) -> Vec<String> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect()
}

fn open_picture(path: &str) -> Result<modeldive_engine::image::Image, String> {
    modeldive_engine::image::open(std::path::Path::new(path.trim())).map_err(|e| e.to_string())
}

/// Zero-shot: each label through the template, scored against the picture.
fn zero_shot(clip: &Clip, path: &str, labels: &[String], template: &str) -> Result<Answer, String> {
    let img = open_picture(path)?;
    let px = clip.prepare(&img);
    let e = normalized(&clip.image(&px.values, px.height, px.width, Focus::Class, |_| {}).map_err(|e| e.to_string())?.embeds);
    let tpl = if template.contains("{}") { template.to_string() } else { "{}".to_string() };
    let mut scores = Vec::new();
    for l in labels {
        let t = clip.label_embedding(l, &[&tpl]).map_err(|e| e.to_string())?;
        scores.push(dot(&e, &t) * clip.logit_scale.exp() + clip.logit_bias.unwrap_or(0.0));
    }
    let probs = clip.probabilities(&scores);
    Ok(Answer::Zero { picture: argb(&px), labels: labels.to_vec(), scores, probs, prompts: 1 })
}

fn matrix(clip: &Clip, paths: &[String], texts: &[String]) -> Result<Answer, String> {
    let (mut thumbs, mut ie) = (Vec::new(), Vec::new());
    for p in paths {
        let img = open_picture(p)?;
        let px = clip.prepare(&img);
        ie.push(normalized(&clip.image(&px.values, px.height, px.width, Focus::Class, |_| {}).map_err(|e| e.to_string())?.embeds));
        thumbs.push(argb(&px));
    }
    let te: Vec<Vec<f32>> = texts.iter().map(|t| clip.text_embeds(t).map(|v| normalized(&v)).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let cos: Vec<f32> = ie.iter().flat_map(|i| te.iter().map(move |t| dot(i, t))).collect();
    let scale = clip.logit_scale.exp();
    let mut probs = Vec::new();
    for row in cos.chunks(texts.len().max(1)) {
        probs.extend(clip.probabilities(&row.iter().map(|v| v * scale + clip.logit_bias.unwrap_or(0.0)).collect::<Vec<_>>()));
    }
    let names = paths.iter().map(|p| std::path::Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).collect();
    Ok(Answer::Matrix { names, thumbs, texts: texts.to_vec(), cos, probs })
}

fn heat_map(clip: &Clip, path: &str, query: &str) -> Result<Answer, String> {
    let img = open_picture(path)?;
    let px = clip.prepare(&img);
    let out = clip.image(&px.values, px.height, px.width, Focus::Class, |_| {}).map_err(|e| e.to_string())?;
    let t = clip.text_embeds(query).map_err(|e| e.to_string())?;
    let sims = clip.patch_similarity(&out, &t);
    let score = dot(&normalized(&out.embeds), &normalized(&t));
    Ok(Answer::Heat { picture: argb(&px), grid: (out.grid_h, out.grid_w), sims, query: query.to_string(), score, patch: clip.vision.patch })
}

/// As `fit`, drawing from a copy resampled once to the device size (kept in `cache`).
fn fit_cached(ui: &mut Ui, r: Rect, p: &Picture, cache: &mut Option<(usize, usize, Vec<u32>)>) -> Rect {
    let aspect = p.0 as f32 / p.1.max(1) as f32;
    let (mut w, mut h) = (r.w, r.w / aspect);
    if h > r.h {
        h = r.h;
        w = h * aspect;
    }
    let at = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    let s = ui.canvas.scale;
    let (sw, sh) = ((w * s).round().max(1.0) as usize, (h * s).round().max(1.0) as usize);
    if cache.as_ref().is_none_or(|c| (c.0, c.1) != (sw, sh)) && sw * sh < 40_000_000 && p.0 > 0 && p.1 > 0 {
        *cache = Some((sw, sh, super::see_vit::resample(&p.2, p.0, p.1, sw, sh)));
    }
    match cache {
        Some((sw, sh, px)) => ui.canvas.draw_image(px, *sw, *sh, at, false),
        None => ui.canvas.draw_image(&p.2, p.0, p.1, at, true),
    }
    at
}

/// A picture fitted (aspect kept) and centred in `r`; returns where it went.
fn fit(ui: &mut Ui, r: Rect, p: &Picture) -> Rect {
    let aspect = p.0 as f32 / p.1.max(1) as f32;
    let (mut w, mut h) = (r.w, r.w / aspect);
    if h > r.h {
        h = r.h;
        w = h * aspect;
    }
    let at = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.draw_image(&p.2, p.0, p.1, at, true);
    at
}

impl SeeClip {
    pub fn busy(&self) -> bool {
        self.job.is_some() || self.vit.busy()
    }

    fn start(&mut self, clip: Arc<Clip>) {
        let tab = self.tab;
        let (path, labels, template, query, pictures, texts) = (self.path.clone(), lines(&self.labels), self.template.clone(), self.query.clone(), lines(&self.pictures), lines(&self.texts));
        self.job = Some(
            Job::spawn_model(move |p| {
                p.set(0.2, tr("Running both towers"));
                match tab {
                    ZERO => zero_shot(&clip, &path, &labels, &template),
                    MATRIX => matrix(&clip, &pictures, &texts),
                    _ => heat_map(&clip, &path, &query),
                }
            })
            .named(&tr("See")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        if let Some(j) = self.job.as_mut() {
            if let Some(r) = j.done() {
                match r {
                    Ok(_) => {}
                    Err(e) => ctx.notice = Some((e.clone(), 0.0)),
                }
                if let Some(Ok(a)) = self.job.take().and_then(|mut j| j.result.take()) {
                    self.answer = Some(a);
                    self.scaled = None;
                }
            }
        }
    }

    pub fn context(&self, model: Option<&Clip>) -> String {
        let mut s = format!("See view (two-tower image–text model), tab {}. Picture: {}. ", TABS[self.tab], if self.path.is_empty() { "none" } else { &self.path });
        if let Some(m) = model {
            s.push_str(&format!("{}. ", m.describe()));
        }
        match &self.answer {
            Some(Answer::Zero { labels, probs, .. }) => {
                let mut order: Vec<usize> = (0..labels.len()).collect();
                order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
                let top: Vec<String> = order.iter().take(5).map(|&i| format!("{} {:.1}%", labels[i], probs[i] * 100.0)).collect();
                s.push_str(&format!("Zero-shot with template \"{}\": {}. ", self.template, top.join(", ")));
            }
            Some(Answer::Matrix { names, texts, cos, .. }) => {
                for (i, n) in names.iter().enumerate() {
                    let row = &cos[i * texts.len()..(i + 1) * texts.len()];
                    let best = row.iter().enumerate().fold((0, f32::MIN), |b, (j, &v)| if v > b.1 { (j, v) } else { b });
                    s.push_str(&format!("{n} best matches \"{}\" (cosine {:.3}). ", texts.get(best.0).cloned().unwrap_or_default(), best.1));
                }
            }
            Some(Answer::Heat { query, score, .. }) => s.push_str(&format!("Heat map of \"{query}\" over the patches (approximate localisation); whole-picture cosine {score:.3}. ")),
            None => {}
        }
        s
    }

    pub fn act(&mut self, action: &str, args: &modeldive_core::Json) -> Option<String> {
        use modeldive_core::Json;
        let text = |k: &str| args.get(k).and_then(|v| match v {
            Json::Array(a) => Some(a.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("\n")),
            Json::Str(s) => Some(s.clone()),
            _ => None,
        });
        if let Some(f) = args.get("file").and_then(Json::as_str) {
            self.path = f.to_string();
        }
        match action {
            "zeroshot" => {
                self.tab = ZERO;
                if let Some(l) = text("labels") {
                    self.labels = l;
                }
                if let Some(t) = text("template") {
                    self.template = t;
                }
            }
            "similarity" => {
                self.tab = MATRIX;
                if let Some(p) = text("pictures") {
                    self.pictures = p;
                }
                if let Some(t) = text("texts") {
                    self.texts = t;
                }
            }
            "heatmap" => {
                self.tab = HEAT;
                if let Some(q) = text("query").or_else(|| text("prompt")) {
                    self.query = q;
                }
            }
            "attention" => {
                self.tab = ATTN;
                self.vit.path = self.path.clone();
                self.vit.run_next = true;
                return Some("looking".into());
            }
            _ => return None,
        }
        self.run_next = true;
        Some(format!("running {}", TABS[self.tab]))
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.clip();
        let Some(model) = loading(ui, r, runner, &tr("Loading the image–text model")) else { return };
        let (tabs_r, rest) = r.take_top(34.0);
        let tabs_r = crate::components::header::ask_chip(ui, tabs_r);
        let names: Vec<String> = TABS.iter().map(|t| tr(t)).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let tw = (refs.iter().map(|t| ui.text_width(t, 13.0, Font::Regular) + 28.0).sum::<f32>()).min(tabs_r.w);
        if let Some(t) = ui.segmented(Rect::new(tabs_r.x, tabs_r.y + 2.0, tw, 28.0), &refs, self.tab) {
            self.tab = t;
        }
        let what = if model.kind == Kind::Siglip { tr("SigLIP: each text judged on its own (sigmoid)") } else { tr("CLIP: the texts compete (softmax)") };
        ui.label_right(Rect::new(tabs_r.x + tw + 12.0, tabs_r.y + 8.0, (tabs_r.w - tw - 12.0).max(0.0), 18.0), &what, 11.0, Font::Mono, c(MUTED));
        if self.tab == ATTN {
            if self.vit.path.is_empty() {
                self.vit.path = self.path.clone();
            }
            self.vit.draw_model(ui, ctx, rest.pad(0.0, 6.0, 0.0, 0.0), model.vision.clone());
            self.path = self.vit.path.clone();
            return;
        }
        let rest = rest.pad(0.0, 6.0, 0.0, 0.0);
        // The picture path (shared with the other views), unless the matrix lists its own.
        let (bar, rest) = rest.take_top(40.0);
        let go_w = ui.button_width(&tr("Compare")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::PICTURE);
        if self.path.is_empty() && !std::mem::replace(&mut self.offered, true) {
            self.path = crate::practice_data::example("picture").unwrap_or_default();
            self.run_next = !self.path.is_empty();
        }
        if ctx.ws.prompt_rev != self.seen_prompt {
            self.seen_prompt = ctx.ws.prompt_rev;
            if !ctx.ws.prompt.is_empty() {
                self.query = ctx.ws.prompt.clone();
            }
        }
        if self.tab == MATRIX {
            ui.label(field.pad(0.0, 10.0, 8.0, 3.0), &tr("pictures and texts below, one per line"), 12.0, Font::Regular, c(MUTED));
        } else {
            ui.text_field(id("see-clip-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("A picture (png, jpg, heic…) — or drop one here"));
            if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
                self.choosing = true;
                modeldive_ui::request_open(false);
            }
        }
        self.files.push(&mut ctx.ws, &self.path);
        let ready = if self.tab == MATRIX { !lines(&self.pictures).is_empty() && !lines(&self.texts).is_empty() } else { !self.path.is_empty() };
        let auto = self.answer.is_none() && ready && std::env::var_os("MODELDIVE_AUTOSTART").is_some();
        if (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Compare"), ButtonKind::Primary, ready && self.job.is_none()) || std::mem::take(&mut self.run_next) || auto) && ready && self.job.is_none() {
            self.start(model.clone());
        }
        let items = [
            (mark("Model"), model.kind.name().to_string()),
            (mark("Image"), trf("{} layers", &[&model.vision.layers()])),
            (mark("Text"), trf("{} layers", &[&model.text.layers()])),
            (mark("Embedding size"), model.embed_dim().to_string()),
            (mark("Scale"), format!("{:.1}", model.logit_scale.exp())),
            (mark("Bias"), model.logit_bias.map(|b| format!("{b:.2}")).unwrap_or("—".into())),
        ];
        let status = if self.job.is_some() { mark("● comparing") } else if self.answer.is_none() { mark("ready") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.job.is_some());
        if self.job.is_some() {
            ui.state.animating = true;
        }
        match self.tab {
            ZERO => self.draw_zero(ui, inner, &model),
            MATRIX => self.draw_matrix(ui, inner, &model),
            _ => self.draw_heat(ui, inner),
        }
    }

    fn draw_zero(&mut self, ui: &mut Ui, r: Rect, model: &Clip) {
        let (left, right) = r.take_left(r.w * 0.42);
        let (tpl_r, labels_r) = left.take_top(52.0);
        ui.label(Rect::new(tpl_r.x, tpl_r.y, tpl_r.w, 16.0), &tr("prompt template ({} = the label)"), 10.0, Font::Mono, c(MUTED));
        ui.text_field(id("see-clip-template"), Rect::new(tpl_r.x, tpl_r.y + 18.0, tpl_r.w - 10.0, 28.0), &mut self.template, "a photo of a {}.");
        let (pic_r, lab_r) = labels_r.take_top(labels_r.h * 0.5);
        ui.label(Rect::new(lab_r.x, lab_r.y + 4.0, lab_r.w, 16.0), &tr("labels, one per line"), 10.0, Font::Mono, c(MUTED));
        ui.text_area(id("see-clip-labels"), Rect::new(lab_r.x, lab_r.y + 22.0, lab_r.w - 10.0, lab_r.h - 26.0), &mut self.labels, "cat\ndog");
        let a = panel(ui, right.pad(10.0, 0.0, 0.0, 0.0), &tr(if model.kind == Kind::Siglip { mark("ZERO-SHOT · sigmoid per label") } else { mark("ZERO-SHOT · softmax over labels") }));
        let Some(Answer::Zero { picture, labels, scores, probs, .. }) = &self.answer else {
            ui.label_center(pic_r, &tr("choose a picture, write labels and press Compare"), 12.0, Font::Mono, c(MUTED));
            ui.paragraph(a, &tr("Every label becomes a sentence through the template; the text tower embeds each, the image tower embeds the picture, and the closest sentences win. No training on these labels: that is what zero-shot means."), 11.5, Font::Regular, c(INK).with_alpha(0.85));
            return;
        };
        fit_cached(ui, pic_r.pad(0.0, 4.0, 10.0, 4.0), picture, &mut self.scaled);
        let mut order: Vec<usize> = (0..labels.len()).collect();
        order.sort_by(|x, y| probs[*y].total_cmp(&probs[*x]));
        let h = (a.h / order.len().max(1) as f32).clamp(18.0, 34.0);
        for (k, &i) in order.iter().enumerate() {
            let y = a.y + k as f32 * h;
            if y + h > a.bottom() + 1.0 {
                break;
            }
            ui.label(Rect::new(a.x, y, a.w - 130.0, 16.0), &labels[i], 11.5, Font::Regular, c(INK));
            ui.label_right(Rect::new(a.x, y, a.w, 16.0), &format!("{:.1}%  ·  {:.2}", probs[i] * 100.0, scores[i]), 10.5, Font::Mono, c(if k == 0 { GOLD } else { MUTED }));
            let bar = Rect::new(a.x, y + 17.0, a.w, (h - 22.0).clamp(3.0, 10.0));
            ui.canvas.fill_rect(bar, c(INK).with_alpha(0.08));
            ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * probs[i].clamp(0.0, 1.0), bar.h), c(if k == 0 { ORANGE } else { BLUE }));
        }
    }

    fn draw_matrix(&mut self, ui: &mut Ui, r: Rect, model: &Clip) {
        let (left, right) = r.take_left(r.w * 0.3);
        let (p_r, t_r) = left.take_top(left.h * 0.5);
        ui.label(Rect::new(p_r.x, p_r.y, p_r.w, 16.0), &tr("pictures (paths), one per line"), 10.0, Font::Mono, c(MUTED));
        ui.text_area(id("see-clip-pictures"), Rect::new(p_r.x, p_r.y + 18.0, p_r.w - 10.0, p_r.h - 24.0), &mut self.pictures, "/path/a.jpg");
        ui.label(Rect::new(t_r.x, t_r.y, t_r.w, 16.0), &tr("texts, one per line"), 10.0, Font::Mono, c(MUTED));
        ui.text_area(id("see-clip-texts"), Rect::new(t_r.x, t_r.y + 18.0, t_r.w - 10.0, t_r.h - 24.0), &mut self.texts, "a photo of a cat");
        let a = panel(ui, right.pad(10.0, 0.0, 0.0, 0.0), &tr("SIMILARITY · cosine, picture × text"));
        let Some(Answer::Matrix { names, thumbs, texts, cos, probs }) = &self.answer else {
            ui.paragraph(a, &tr("Every picture against every text: the cosine of their two vectors in the shared space. Each row's best text is outlined; the small number is the row's probability."), 11.5, Font::Regular, c(INK).with_alpha(0.85));
            return;
        };
        let (ni, nt) = (thumbs.len(), texts.len());
        if ni == 0 || nt == 0 {
            return;
        }
        let head_h = 54.0;
        let thumb_w = ((a.h - head_h) / ni as f32).min(90.0);
        let cell_w = ((a.w - thumb_w - 8.0) / nt as f32).max(30.0);
        let (lo, hi) = cos.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        for (j, t) in texts.iter().enumerate() {
            let x = a.x + thumb_w + 8.0 + j as f32 * cell_w;
            ui.paragraph(Rect::new(x + 2.0, a.y, cell_w - 4.0, head_h - 4.0), t, 10.0, Font::Regular, c(INK));
        }
        for i in 0..ni {
            let y = a.y + head_h + i as f32 * thumb_w;
            let at = fit(ui, Rect::new(a.x, y + 2.0, thumb_w - 4.0, thumb_w - 4.0), &thumbs[i]);
            if ui.hover(at) {
                ui.tip_here(names[i].clone());
            }
            let row = &cos[i * nt..(i + 1) * nt];
            let best = row.iter().enumerate().fold((0, f32::MIN), |b, (j, &v)| if v > b.1 { (j, v) } else { b }).0;
            for j in 0..nt {
                let v = row[j];
                let t = if hi > lo { (v - lo) / (hi - lo) } else { 0.5 };
                let cell = Rect::new(a.x + thumb_w + 8.0 + j as f32 * cell_w, y + 2.0, cell_w - 4.0, thumb_w - 4.0);
                ui.canvas.fill_round_rect(cell, 4.0, c(TEAL).with_alpha(0.08 + 0.75 * t));
                if j == best {
                    ui.canvas.stroke_round_rect(cell, 4.0, 2.0, c(ORANGE));
                }
                ui.label_center(Rect::new(cell.x, cell.y + cell.h / 2.0 - 14.0, cell.w, 16.0), &format!("{v:.3}"), 11.0, Font::Mono, c(INK));
                ui.label_center(Rect::new(cell.x, cell.y + cell.h / 2.0 + 2.0, cell.w, 14.0), &format!("{:.0}%", probs[i * nt + j] * 100.0), 9.5, Font::Mono, c(MUTED));
                if ui.hover(cell) {
                    ui.tip_here(trf("{} × \"{}\"\ncosine {} · score {}", &[&names[i], &texts[j], &format!("{v:.4}"), &format!("{:.2}", v * model.logit_scale.exp() + model.logit_bias.unwrap_or(0.0))]));
                }
            }
        }
    }

    fn draw_heat(&mut self, ui: &mut Ui, r: Rect) {
        let (q_r, rest) = r.take_top(40.0);
        ui.label(Rect::new(q_r.x, q_r.y + 10.0, 80.0, 16.0), &tr("text query"), 10.0, Font::Mono, c(MUTED));
        ui.text_field(id("see-clip-query"), Rect::new(q_r.x + 84.0, q_r.y + 4.0, q_r.w * 0.5, 28.0), &mut self.query, "a flower");
        let (pic_r, side) = rest.take_left(rest.w * 0.58);
        let a = panel(ui, side.pad(10.0, 0.0, 0.0, 0.0), &tr("TEXT HEAT MAP · an approximation"));
        ui.paragraph(Rect::new(a.x, a.y, a.w, a.h * 0.6), &tr("Each patch's final features are sent through the image tower's last norm and projection — as if the patch were the whole picture — and compared with the text (cosine). The model was never trained to do this, so read it as a rough hint of where the text matches, not as a detector."), 11.0, Font::Regular, c(INK).with_alpha(0.85));
        let Some(Answer::Heat { picture, grid: (gh, gw), sims, query, score, patch }) = &self.answer else {
            ui.label_center(pic_r, &tr("choose a picture, write a text and press Compare"), 12.0, Font::Mono, c(MUTED));
            return;
        };
        let at = fit_cached(ui, pic_r.pad(0.0, 4.0, 0.0, 4.0), picture, &mut self.scaled);
        if sims.len() == gh * gw && *gh > 0 {
            let (lo, hi) = sims.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            let overlay: Vec<u32> = sims
                .iter()
                .map(|&v| {
                    let t = if hi > lo { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.0 };
                    pixel(c(0x000000).mix(c(ORANGE), t * 0.45).with_alpha(0.78 * (1.0 - t) + 0.15 * t))
                })
                .collect();
            let cover = Rect::new(at.x, at.y, at.w * (gw * patch) as f32 / picture.0.max(1) as f32, at.h * (gh * patch) as f32 / picture.1.max(1) as f32);
            ui.canvas.draw_image(&overlay, *gw, *gh, cover, false);
            if ui.hover(cover) {
                let col = ((((ui.input.mouse.0 - cover.x) / cover.w) * *gw as f32) as usize).min(gw - 1);
                let row = ((((ui.input.mouse.1 - cover.y) / cover.h) * *gh as f32) as usize).min(gh - 1);
                ui.tip_here(trf("patch row {}, column {}\ncosine with the text {}", &[&row, &col, &format!("{:.3}", sims[row * gw + col])]));
            }
            let top = ceiling(sims);
            let y = a.y + a.h * 0.62;
            ui.label(Rect::new(a.x, y, a.w, 16.0), &format!("\"{query}\""), 12.0, Font::Medium, c(INK));
            ui.label(Rect::new(a.x, y + 22.0, a.w, 16.0), &trf("whole picture: cosine {}", &[&format!("{score:.3}")]), 10.5, Font::Mono, c(GOLD));
            ui.label(Rect::new(a.x, y + 40.0, a.w, 16.0), &trf("patches: {} to {} (brightest {})", &[&format!("{lo:.3}"), &format!("{hi:.3}"), &format!("{top:.3}")]), 10.5, Font::Mono, c(MUTED));
        }
    }
}
