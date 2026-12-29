//! The Generate view's GAN / flow mode. Samples: a seed (torch's CPU generator, so seed s is
//! `torch.manual_seed(s); torch.randn(1, nz)`), truncation ψ for StyleGAN2, a temperature for
//! flows, and a grid of samples from consecutive seeds. Latent: sliders along the first principal
//! directions of 256 sampled latents (w space for StyleGAN2, GANSpace-style; z otherwise).
//! Interpolate: two seeds, linear or spherical, a scrubber and a strip. Encode (flows): a picture
//! (the Workspace file, else a bundled MNIST digit or the model's own sample) → latent → decoded
//! again, with the exact log-likelihood, bits per dimension and every layer's log-determinant.
//! Runs are on worker threads; single pictures for sliders and the scrubber are made on demand
//! (small models) and cached by their settings.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::gen::{Gen, Model};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::gen_run::{interpolate, latent_of, measure, render, GenRun, Picture};
use super::media::{c, panel, stage, GOLD, INK, MUTED, TEAL};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

pub const TABS: [&str; 4] = [mark("Samples"), mark("Latent directions"), mark("Interpolate"), mark("Encode")];

pub struct GanMode {
    pub tab: usize,
    pub seed: u64,
    pub psi: f32,
    pub temperature: f32,
    pub sliders: [f32; 5],
    pub seed_b: u64,
    pub t: f32,
    pub spherical: bool,
    job: Option<(String, Job<Arc<GenRun>>)>,
    run: Option<Arc<GenRun>>,
    single: Option<(String, Picture)>,
    strip: Option<(String, Vec<Picture>)>,
    seed_text: String,
    seed_b_text: String,
    picture_from: Option<String>,
    error: Option<String>,
}

impl Default for GanMode {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let mut sliders = [0.0; 5];
        if let Some(v) = env("MODELDIVE_GAN_SLIDERS") {
            for (i, x) in v.split(',').filter_map(|t| t.trim().parse::<f32>().ok()).take(5).enumerate() {
                sliders[i] = x;
            }
        }
        let seed = env("MODELDIVE_GAN_SEED").and_then(|v| v.parse().ok()).unwrap_or(0);
        let seed_b = env("MODELDIVE_GAN_SEED_B").and_then(|v| v.parse().ok()).unwrap_or(1);
        GanMode {
            tab: env("MODELDIVE_GAN_TAB").and_then(|v| v.parse().ok()).unwrap_or(0),
            seed,
            psi: env("MODELDIVE_GAN_PSI").and_then(|v| v.parse().ok()).unwrap_or(1.0),
            temperature: 0.5,
            sliders,
            seed_b,
            t: env("MODELDIVE_GAN_T").and_then(|v| v.parse().ok()).unwrap_or(0.5),
            spherical: env("MODELDIVE_GAN_LERP").is_none(),
            job: None,
            run: None,
            single: None,
            strip: None,
            seed_text: seed.to_string(),
            seed_b_text: seed_b.to_string(),
            picture_from: None,
            error: None,
        }
    }
}

fn draw_pic(ui: &mut Ui, r: Rect, p: &Picture) {
    if p.w == 0 {
        return;
    }
    let f = super::generate::fit(r, p.w, p.h);
    ui.canvas.draw_image(&p.px, p.w, p.h, f, p.w >= 64);
    ui.canvas.stroke_round_rect(f, 2.0, 1.0, c(INK).with_alpha(0.12));
}

impl GanMode {
    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|(_, j)| j.result.is_none())
    }

    fn key(&self) -> String {
        format!("{}|{:.3}|{:?}", self.seed, self.psi, self.picture_from)
    }

    fn pump(&mut self, ctx: &mut Ctx, g: &Arc<Gen>) {
        if g.is_flow() && self.picture_from != ctx.ws.file {
            self.picture_from = ctx.ws.file.clone();
        }
        let key = self.key();
        if self.job.as_ref().is_none_or(|(k, _)| *k != key) {
            let (gg, seed, psi) = (g.clone(), self.seed, self.psi);
            let pic = self.picture_from.as_ref().and_then(|f| modeldive_engine::image::open(std::path::Path::new(f)).ok().map(|im| {
                let px: Vec<u32> = im.rgb.chunks(3).map(|p| 0xff00_0000 | ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32).collect();
                (px, im.width, im.height, std::path::Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
            }));
            self.job = Some((key, Job::spawn(move |p| {
                p.set(0.3, tr("Sampling"));
                measure(&gg, seed, psi, 16, pic).map(Arc::new)
            })));
        }
        if let Some((_, j)) = &mut self.job {
            match j.done() {
                Some(Ok(r)) => {
                    self.run = Some(r.clone());
                    self.error = None;
                }
                Some(Err(e)) => self.error = Some(e.clone()),
                None => {}
            }
        }
    }

    /// The picture for the current sliders (cached by their values).
    fn slider_picture(&mut self, g: &Gen, run: &GenRun) -> Option<Picture> {
        let key = format!("{}|{:?}|{:.3}|{:.2}", self.seed, self.sliders, self.psi, self.temperature);
        if self.single.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut lat = latent_of(g, self.seed);
            for (k, (dir, sd)) in run.dirs.iter().enumerate() {
                for (v, d) in lat.iter_mut().zip(dir) {
                    *v += self.sliders[k] * sd * d;
                }
            }
            let p = render(g, &lat, self.psi, self.temperature, run.space == "w").ok()?;
            self.single = Some((key, p));
        }
        self.single.as_ref().map(|(_, p)| p.clone())
    }

    fn interp_strip(&mut self, g: &Gen) -> Vec<Picture> {
        let key = format!("{}|{}|{}|{:.3}", self.seed, self.seed_b, self.spherical, self.psi);
        if self.strip.as_ref().is_none_or(|(k, _)| *k != key) {
            let pics = (0..8).filter_map(|k| interpolate(g, self.seed, self.seed_b, k as f32 / 7.0, self.spherical, self.psi).ok()).collect();
            self.strip = Some((key, pics));
        }
        self.strip.as_ref().map(|(_, s)| s.clone()).unwrap_or_default()
    }

    pub fn output_png(&self) -> Option<Vec<u8>> {
        if let Some((_, p)) = &self.single {
            if self.tab == 1 {
                return Some(p.png());
            }
        }
        self.run.as_ref().map(|r| r.image.png())
    }

    pub fn context(&self) -> String {
        match &self.run {
            Some(r) => {
                let mut s = format!("Generate view, GAN / flow mode: {} — tab {}, seed {}, truncation ψ {:.2}, {:.2} ms per picture.", r.summary, TABS[self.tab.min(3)], self.seed, self.psi, r.ms_per_image);
                if let Some(e) = &r.encoding {
                    s.push_str(&format!(" Encoded {}: log p(x) = {:.2} nats{}, max reconstruction error {:.1e}.", e.source, e.log_px, e.bpd.map(|b| format!(", {b:.3} bits per dimension")).unwrap_or_default(), e.recon_err));
                }
                if self.tab == 2 {
                    s.push_str(&format!(" Interpolating seed {} → {} ({}), t = {:.2}.", self.seed, self.seed_b, if self.spherical { "spherical" } else { "linear" }, self.t));
                }
                s
            }
            None => "Generate view, GAN / flow mode: not run yet.".into(),
        }
    }

    pub fn data(&self) -> Json {
        let Some(r) = &self.run else { return Json::Null };
        let mut j = obj! { "model" => r.summary.clone(), "family" => r.family.clone(), "seed" => self.seed as f64, "psi" => self.psi as f64, "tab" => TABS[self.tab.min(3)], "ms_per_picture" => r.ms_per_image, "latent_dim" => r.latent_dim as f64, "space" => r.space,
            "sliders" => Json::Array(self.sliders.iter().map(|&v| Json::from(v as f64)).collect()),
            "direction_spread" => Json::Array(r.dirs.iter().map(|d| Json::from(d.1 as f64)).collect()),
            "seed_b" => self.seed_b as f64, "t" => self.t as f64, "spherical" => self.spherical };
        if let Some(e) = &r.encoding {
            j.insert("encoded", obj! { "source" => e.source.clone(), "log_px" => e.log_px, "bits_per_dim" => e.bpd.map_or(Json::Null, Json::from), "reconstruction_error" => e.recon_err as f64,
                "layer_logdets" => Json::Array(e.logdets.iter().map(|(n, d)| obj! { "layer" => n.clone(), "logdet" => *d }).collect()) });
        }
        j
    }

    pub fn act(&mut self, action: &str, args: &Json) -> Option<String> {
        let num = |k: &str| args.get(k).and_then(Json::as_f64);
        match action {
            "sample" => {
                if let Some(v) = num("seed") {
                    self.seed = v.max(0.0) as u64;
                    self.seed_text = self.seed.to_string();
                }
                if let Some(v) = num("psi") {
                    self.psi = v.clamp(0.0, 1.0) as f32;
                }
                if let Some(v) = num("temperature") {
                    self.temperature = v.clamp(0.0, 1.5) as f32;
                }
                self.tab = 0;
                Some(format!("Sampling seed {} (ψ {:.2}) and the 16 seeds after it.", self.seed, self.psi))
            }
            "latent" => {
                if let Some(a) = args.get("values").and_then(Json::as_array) {
                    for (i, v) in a.iter().take(5).enumerate() {
                        self.sliders[i] = v.as_f64().unwrap_or(0.0).clamp(-3.0, 3.0) as f32;
                    }
                }
                if let (Some(i), Some(v)) = (num("direction"), num("value")) {
                    let i = (i as usize).min(4);
                    self.sliders[i] = v.clamp(-3.0, 3.0) as f32;
                }
                self.tab = 1;
                Some(format!("Latent directions set to {:?} standard deviations.", self.sliders))
            }
            "interpolate" => {
                if let Some(v) = num("from") {
                    self.seed = v.max(0.0) as u64;
                    self.seed_text = self.seed.to_string();
                }
                if let Some(v) = num("to") {
                    self.seed_b = v.max(0.0) as u64;
                    self.seed_b_text = self.seed_b.to_string();
                }
                if let Some(v) = num("t") {
                    self.t = v.clamp(0.0, 1.0) as f32;
                }
                if let Some(m) = args.get("mode").and_then(Json::as_str) {
                    self.spherical = m != "linear";
                }
                self.tab = 2;
                Some(format!("Interpolating seed {} → {} ({}), t = {:.2}.", self.seed, self.seed_b, if self.spherical { "spherical" } else { "linear" }, self.t))
            }
            "encode" => {
                self.tab = 3;
                Some("Showing the encoding of the Workspace picture (or the default sample).".into())
            }
            _ => None,
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, g: Arc<Gen>) {
        self.pump(ctx, &g);
        let flow = g.is_flow();
        let mut status = if self.busy() { tr("sampling…") } else { tr("ready") };
        if let Some(r) = &self.run {
            if !self.busy() {
                status = trf("{} ms per picture", &[&format!("{:.2}", r.ms_per_image)]);
            }
        }
        let items: Vec<(&str, String)> = vec![(mark("Model"), g.family().to_string()), (mark("Latent"), g.latent_dim().to_string()), (mark("Seed"), self.seed.to_string())];
        let inner = stage(ui, r, &items, &status, self.busy());
        if let Some(e) = &self.error {
            return super::error(ui, inner, e);
        }
        let Some(run) = self.run.clone() else {
            ui.state.animating = true;
            return super::working(ui, inner, &tr("Sampling"), 0.4);
        };
        let tabs: Vec<&str> = TABS.iter().enumerate().filter(|(i, _)| *i < 3 || flow).map(|(_, t)| *t).collect();
        let labels: Vec<String> = tabs.iter().map(|t| tr(t)).collect();
        let lrefs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let (top, body) = inner.take_top(36.0);
        let tw = (lrefs.len() as f32 * 150.0).min(top.w * 0.7);
        if let Some(t) = ui.segmented(Rect::new(top.x, top.y + 2.0, tw, 28.0), &lrefs, self.tab.min(tabs.len() - 1)) {
            self.tab = t;
        }
        self.tab = self.tab.min(tabs.len() - 1);
        let (side, main) = body.take_left(250.0);
        let main = main.pad(12.0, 0.0, 0.0, 0.0);
        // Controls common to every tab.
        let mut y = side.y + 4.0;
        let lab = |ui: &mut Ui, y: f32, s: &str| ui.label(Rect::new(side.x, y, side.w, 14.0), s, 9.5, Font::Bold, c(MUTED));
        lab(ui, y, &tr("SEED"));
        y += 16.0;
        if ui.text_field(id("gan-seed"), Rect::new(side.x, y, side.w - 70.0, 26.0), &mut self.seed_text, "0") {
            if let Ok(v) = self.seed_text.trim().parse() {
                self.seed = v;
            }
        }
        if ui.button(Rect::new(side.right() - 62.0, y, 62.0, 26.0), &tr("Next"), ButtonKind::Normal) {
            self.seed += 1;
            self.seed_text = self.seed.to_string();
        }
        y += 38.0;
        if matches!(g.model, Model::StyleGan2(_)) {
            lab(ui, y, &trf("TRUNCATION ψ {}", &[&format!("{:.2}", self.psi)]));
            y += 16.0;
            ui.slider(id("gan-psi"), Rect::new(side.x, y, side.w, 20.0), &mut self.psi, 0.0, 1.0);
            y += 30.0;
        }
        if flow {
            lab(ui, y, &trf("TEMPERATURE {}", &[&format!("{:.2}", self.temperature)]));
            y += 16.0;
            ui.slider(id("gan-temp"), Rect::new(side.x, y, side.w, 20.0), &mut self.temperature, 0.0, 1.2);
            y += 30.0;
        }
        lab(ui, y, &tr("CLASS"));
        y += 16.0;
        ui.label(Rect::new(side.x, y, side.w, 28.0), &tr("unconditional model: no class to pick"), 9.5, Font::Regular, c(MUTED));
        y += 30.0;
        ui.paragraph(Rect::new(side.x, y, side.w, 80.0), &run.summary, 9.5, Font::Mono, c(MUTED));
        match self.tab {
            0 => self.samples(ui, main, &run),
            1 => self.directions(ui, main, &g, &run),
            2 => self.interpolation(ui, main, &g),
            _ => self.encoding(ui, main, &run),
        }
        if self.busy() {
            ui.state.animating = true;
        }
    }

    fn samples(&mut self, ui: &mut Ui, r: Rect, run: &GenRun) {
        let (big, grid) = r.take_left((r.w * 0.42).min(r.h));
        let p = panel(ui, big.pad(0.0, 0.0, 10.0, 0.0), &trf("SEED {}", &[&self.seed]));
        draw_pic(ui, p, &run.image);
        let p = panel(ui, grid, &trf("SEEDS {}–{}", &[&self.seed, &(self.seed + run.grid.len().max(1) as u64 - 1)]));
        let n = run.grid.len().max(1);
        let cols = (n as f32).sqrt().ceil() as usize;
        let rows = n.div_ceil(cols);
        let cell = (p.w / cols as f32).min(p.h / rows as f32);
        for (k, pic) in run.grid.iter().enumerate() {
            let rr = Rect::new(p.x + (k % cols) as f32 * cell, p.y + (k / cols) as f32 * cell, cell - 4.0, cell - 4.0);
            draw_pic(ui, rr, pic);
            if ui.clicked(rr) {
                self.seed += k as u64;
                self.seed_text = self.seed.to_string();
            }
        }
    }

    fn directions(&mut self, ui: &mut Ui, r: Rect, g: &Gen, run: &GenRun) {
        let (ctl, pic) = r.take_left(300.0);
        let p = panel(ui, ctl.pad(0.0, 0.0, 10.0, 0.0), &trf("PRINCIPAL DIRECTIONS IN {}", &[&run.space.to_uppercase()]));
        if run.dirs.is_empty() {
            ui.paragraph(p, &tr("The latent is too large to compute principal directions here."), 10.0, Font::Regular, c(MUTED));
        }
        for (k, (_, sd)) in run.dirs.iter().enumerate() {
            let y = p.y + k as f32 * 52.0;
            ui.label(Rect::new(p.x, y, p.w, 14.0), &trf("direction {} · spread {} · {} sd", &[&(k + 1), &format!("{sd:.3}"), &format!("{:+.1}", self.sliders[k])]), 9.5, Font::Mono, c(INK));
            ui.slider(id(&format!("gan-dir{k}")), Rect::new(p.x, y + 18.0, p.w, 20.0), &mut self.sliders[k], -3.0, 3.0);
        }
        let by = p.y + run.dirs.len() as f32 * 52.0 + 6.0;
        if ui.button(Rect::new(p.x, by, 90.0, 26.0), &tr("Reset"), ButtonKind::Normal) {
            self.sliders = [0.0; 5];
        }
        ui.paragraph(Rect::new(p.x, by + 36.0, p.w, 90.0), &if run.space == "w" { tr("Directions of most variance among 256 mapped latents w (as GANSpace does); moving along one often changes one attribute.") } else { tr("Directions of most variance among 256 sampled latents z. A Gaussian z has no preferred directions, so these are close to arbitrary; StyleGAN's mapped w is where they mean something.") }, 9.5, Font::Regular, c(MUTED));
        let pp = panel(ui, pic, &tr("PICTURE"));
        if let Some(img) = self.slider_picture(g, run) {
            draw_pic(ui, pp, &img);
        }
    }

    fn interpolation(&mut self, ui: &mut Ui, r: Rect, g: &Gen) {
        let (ctl, rest) = r.take_top(70.0);
        let mut x = ctl.x;
        ui.label(Rect::new(x, ctl.y, 80.0, 14.0), &tr("FROM SEED"), 9.5, Font::Bold, c(MUTED));
        if ui.text_field(id("gan-a"), Rect::new(x, ctl.y + 16.0, 80.0, 26.0), &mut self.seed_text, "0") {
            if let Ok(v) = self.seed_text.trim().parse() {
                self.seed = v;
            }
        }
        x += 96.0;
        ui.label(Rect::new(x, ctl.y, 80.0, 14.0), &tr("TO SEED"), 9.5, Font::Bold, c(MUTED));
        if ui.text_field(id("gan-b"), Rect::new(x, ctl.y + 16.0, 80.0, 26.0), &mut self.seed_b_text, "1") {
            if let Ok(v) = self.seed_b_text.trim().parse() {
                self.seed_b = v;
            }
        }
        x += 96.0;
        let modes = [tr("Linear"), tr("Spherical")];
        let mr: Vec<&str> = modes.iter().map(String::as_str).collect();
        if let Some(m) = ui.segmented(Rect::new(x, ctl.y + 16.0, 200.0, 26.0), &mr, usize::from(self.spherical)) {
            self.spherical = m == 1;
        }
        x += 214.0;
        ui.label(Rect::new(x, ctl.y, 200.0, 14.0), &trf("t = {}", &[&format!("{:.2}", self.t)]), 9.5, Font::Bold, c(MUTED));
        ui.slider(id("gan-t"), Rect::new(x, ctl.y + 18.0, (ctl.right() - x).max(80.0), 22.0), &mut self.t, 0.0, 1.0);
        let strip = self.interp_strip(g);
        let (row, big) = rest.take_bottom((rest.h * 0.3).min(rest.w / 8.0 + 30.0));
        let key = format!("{}|{}|{}|{:.3}|{:.3}", self.seed, self.seed_b, self.spherical, self.psi, self.t);
        if self.single.as_ref().is_none_or(|(k, _)| *k != key) {
            if let Ok(p) = interpolate(g, self.seed, self.seed_b, self.t, self.spherical, self.psi) {
                self.single = Some((key, p));
            }
        }
        let p = panel(ui, big.pad(0.0, 0.0, 0.0, 8.0), &trf("SEED {} → SEED {}", &[&self.seed, &self.seed_b]));
        if let Some((_, img)) = &self.single {
            draw_pic(ui, p, img);
        }
        let p = panel(ui, row, &tr("EIGHT STEPS"));
        let cw = p.w / 8.0;
        for (k, pic) in strip.iter().enumerate() {
            let rr = Rect::new(p.x + k as f32 * cw, p.y, cw - 4.0, p.h);
            draw_pic(ui, rr, pic);
            if ui.clicked(rr) {
                self.t = k as f32 / 7.0;
            }
        }
        let mx = p.x + self.t * (p.w - cw) + cw / 2.0;
        ui.canvas.fill_rect(Rect::new(mx - 1.0, p.bottom() + 1.0, 2.0, 5.0), c(GOLD));
    }

    fn encoding(&mut self, ui: &mut Ui, r: Rect, run: &GenRun) {
        let Some(e) = &run.encoding else {
            return super::empty(ui, r, &tr("Nothing to encode"), &tr("Only flows can encode pictures exactly."));
        };
        let (top, bottom) = r.take_top(r.h * 0.55);
        let cols = top.columns(3, 10.0);
        let titles = [tr("PICTURE x"), tr("LATENT z = f(x)"), tr("DECODED f⁻¹(z)")];
        for (k, (rr, pic)) in cols.iter().zip([&e.input, &e.latent, &e.recon]).enumerate() {
            let p = panel(ui, *rr, &titles[k]);
            draw_pic(ui, p, pic);
        }
        let (nums, bars) = bottom.pad(0.0, 10.0, 0.0, 0.0).take_left(360.0);
        let p = panel(ui, nums.pad(0.0, 0.0, 10.0, 0.0), &tr("LIKELIHOOD"));
        let mut lines = vec![trf("source: {}", &[&e.source]), trf("log p(x) = {} nats", &[&format!("{:.2}", e.log_px)])];
        if let Some(b) = e.bpd {
            lines.push(trf("{} bits per dimension ({} dimensions, 8-bit)", &[&format!("{b:.3}"), &e.dims]));
        }
        lines.push(trf("max |f⁻¹(f(x)) − x| = {}", &[&format!("{:.1e}", e.recon_err)]));
        for (k, l) in lines.iter().enumerate() {
            ui.label(Rect::new(p.x, p.y + k as f32 * 20.0, p.w, 16.0), l, 10.0, Font::Mono, c(if k == 2 { GOLD } else { INK }));
        }
        let p = panel(ui, bars, &tr("LOG-DETERMINANT OF EACH LAYER"));
        let n = e.logdets.len().max(1);
        let top_v = e.logdets.iter().map(|d| d.1.abs()).fold(1e-9, f64::max);
        let bw = p.w / n as f32;
        let mid = p.y + p.h / 2.0;
        for (k, (_, d)) in e.logdets.iter().enumerate() {
            let h = (d.abs() / top_v) as f32 * (p.h / 2.0 - 10.0);
            let x = p.x + k as f32 * bw;
            let rr = if *d >= 0.0 { Rect::new(x + 1.0, mid - h, (bw - 2.0).max(1.0), h) } else { Rect::new(x + 1.0, mid, (bw - 2.0).max(1.0), h) };
            ui.canvas.fill_rect(rr, c(if *d >= 0.0 { TEAL } else { super::media::PINK }));
            if ui.hover(Rect::new(x, p.y, bw, p.h)) {
                ui.tip_here(format!("{}: {:.3}", e.logdets[k].0, d));
            }
        }
        ui.canvas.fill_rect(Rect::new(p.x, mid, p.w, 1.0), c(INK).with_alpha(0.2));
        ui.label(Rect::new(p.x, p.bottom() - 12.0, p.w, 12.0), &tr("data → noise, left to right; up = the layer stretches space, down = it squeezes"), 9.0, Font::Mono, c(MUTED));
    }
}
