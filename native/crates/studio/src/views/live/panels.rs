//! LiveView side panels, token inspector, HUD overlays, and PCA tests.

use super::*;

// ---------------------------------------------------------------------------------------------
// Strip, transport and panels

impl LiveView {
    pub(super) fn draw_strip(&mut self, ui: &mut Ui, r: Rect, engine: &Engine) {
        let answer = &self.tokens[self.prompt_len.min(self.tokens.len())..];
        let elapsed = answer.last().map(|t| t.time).unwrap_or(0.0) - answer.first().map(|t| t.time).unwrap_or(0.0);
        let tps = if elapsed > 0.0 { (answer.len().saturating_sub(1)) as f64 / elapsed } else { 0.0 };
        let model = &engine.model;
        let doubt = self.head().filter(|&h| h >= self.prompt_len).map(|h| trf("{} bits", &[&format!("{:.2}", self.tokens[h].entropy)])).unwrap_or("—".into());
        let items = [
            (mark("Model"), model.model_type.clone()),
            (mark("Layers"), model.layers().to_string()),
            if self.recurrent { (mark("State"), util::bytes(model.blocks.iter().map(|b| b.state_floats()).sum::<usize>() as f64 * 4.0)) } else { (mark("Heads"), model.heads().to_string()) },
            (mark("Prompt"), self.prompt_len.to_string()),
            (mark("Written"), answer.len().to_string()),
            (mark("Speed"), format!("{tps:.1} tok/s")),
            (mark("Doubt"), doubt),
            (mark("Frame time"), format!("{:.1} ms", self.draw_ms)),
        ];
        let status = if self.stream.is_some() { mark("● thinking") } else if self.tokens.is_empty() { mark("ready") } else { mark("done") };
        let status_s = if self.stream.is_none() && model.max_positions > 0 && self.tokens.len() >= model.max_positions { tr("window full") } else { tr(status) };
        let status_w = ui.text_width(&status_s, 10.5, Font::Mono) + 20.0;
        let actions_w = if self.head().is_some() {
            140.0 + crate::components::open_in_width(ui) + crate::components::ask::width(ui) + 18.0
        } else {
            status_w
        };
        let right_limit = r.right() - actions_w.max(status_w);
        let mut x = r.x + 12.0;
        for (k, v) in items {
            let k = &super::super::media::fact(k);
            let kw = ui.text_width(k, 9.5, Font::Mono);
            let vw = ui.text_width(&v, 10.5, Font::Mono);
            if x + kw + vw + 14.0 > right_limit {
                break;
            }
            ui.label(Rect::new(x, r.y + 4.0, kw + 4.0, r.h - 4.0), k, 9.5, Font::Mono, c(MUTED));
            ui.label(Rect::new(x + kw + 6.0, r.y + 4.0, vw + 4.0, r.h - 4.0), &v, 10.5, Font::Mono, c(INK));
            x += kw + vw + 22.0;
        }
        ui.label_right(Rect::new(r.x, r.y + 4.0, r.w - 12.0, r.h - 4.0), &status_s, 10.5, Font::Mono, c(if self.stream.is_some() { ORANGE } else { MUTED }));
        ui.canvas.fill_rect(Rect::new(r.x + 8.0, r.bottom(), r.w - 16.0, 1.0), white(0.06));
    }

    pub(super) fn draw_transport(&mut self, ui: &mut Ui, r: Rect) {
        use crate::components::playback::{transport, Event, Transport};
        let made = self.made();
        let speeds: Vec<String> = PACES.iter().map(|(name, _)| tr(name)).collect();
        // While writing, the rail keeps room for what is still to come.
        let full = if self.stream.is_some() { made + 8 } else { made.max(1) };
        let answer = &self.tokens[self.prompt_len.min(self.tokens.len())..];
        let ticks = |i: usize| match answer.get(i) {
            Some(tk) if tk.p < 0.3 => c(PINK),
            Some(tk) => c(TEAL).mix(c(BLUE), 1.0 - tk.p),
            None => white(0.0),
        };
        let tip = |i: usize| answer.get(i).map(|tk| trf("token {}: “{}” · {}% sure", &[&(i + 1), &tk.text.trim(), &format!("{:.0}", tk.p * 100.0)])).unwrap_or_default();
        let bar = Transport { playing: self.playing, position: self.shown as f32, len: full, speeds: &speeds, speed: self.pace, start: true, ticks: Some(&ticks), segments: None, tip: Some(&tip), count: format!("{} / {}", self.shown, made), extra_w: 70.0, ink: c(INK), accent: c(TEAL) };
        let wid = id("live-transport");
        let (events, rec_slot) = transport(ui, r, wid, &bar);
        self.scrubbing = ui.state.active == Some(wid);
        for e in events {
            match e {
                Event::Start => {
                    self.set_shown(0);
                    self.budget = 0.0;
                }
                Event::Back => {
                    self.playing = false;
                    self.set_shown(self.shown.saturating_sub(1));
                }
                Event::Toggle => self.toggle_play(),
                Event::Next => {
                    self.playing = false;
                    self.set_shown(self.shown + 1);
                }
                Event::Speed(k) => {
                    self.pace = k;
                    self.budget = 0.0;
                    self.playing = true;
                }
                Event::Seek(p) => {
                    self.playing = false;
                    self.set_shown((p.round().max(0.0) as usize).min(made));
                }
            }
        }
        // Record, in the bar's own slot (native MP4 video encoder is currently macOS-only).
        let recording = self.recording();
        let label = if recording { format!("■ {:02}:{:02}", ((self.t - self.rec_started_t()) as u64) / 60, ((self.t - self.rec_started_t()) as u64) % 60) } else { "● REC".to_string() };
        let rec_r = Rect::new(rec_slot.x, rec_slot.y + (rec_slot.h - 22.0) / 2.0, rec_slot.w, 22.0);
        let rec_supported = cfg!(target_os = "macos");
        let hover = rec_supported && ui.hover(rec_r);
        if rec_supported {
            ui.canvas.fill_round_rect(rec_r, 6.0, if recording { c(PINK).with_alpha(0.35) } else if hover { white(0.10) } else { white(0.04) });
            ui.canvas.stroke_round_rect(rec_r, 6.0, 1.0, c(PINK).with_alpha(if recording { 0.9 } else { 0.5 }));
            ui.label_center(rec_r, &label, 10.5, Font::Mono, if recording { c(INK) } else { c(PINK) });
            ui.tooltip(rec_r, if recording { tr("Stop recording and save the video") } else { tr("Record the Live view to an MP4 video (Settings → Live & recording for frame rate, size and folder)") });
            if hover {
                ui.set_cursor(Cursor::Hand);
            }
            if ui.clicked(rec_r) {
                self.rec_request = true;
            }
        } else {
            ui.canvas.fill_round_rect(rec_r, 6.0, white(0.02));
            ui.canvas.stroke_round_rect(rec_r, 6.0, 1.0, c(MUTED).with_alpha(0.3));
            ui.label_center(rec_r, &label, 10.5, Font::Mono, c(MUTED).with_alpha(0.55));
            ui.tooltip(rec_r, tr("MP4 recording is currently available on macOS"));
        }
        ui.tooltip(Rect::new(r.x, r.y, 150.0, r.h), trf("space plays and pauses · ← → step · Home / End jump · 1–{} switch views", &[&self.modes().len()]));
    }

    pub(super) fn draw_panels(&mut self, ui: &mut Ui, r: Rect, engine: &Engine) {
        let cols = r.columns(6, 6.0);
        let titles = [mark("TOKEN LOG"), mark("LAYER GUESSES"), mark("CHOICES"), if self.recurrent { mark("HALF-LIFE") } else { mark("HEAD FOCUS") }, mark("CONFIDENCE"), if engine.model.experts > 0 { mark("EXPERTS") } else { mark("STREAM") }];
        let live = self.stream.is_some() && self.shown >= self.made();
        for (i, col) in cols.iter().enumerate() {
            ui.canvas.fill_round_rect(*col, 4.0, c(PANEL));
            ui.canvas.stroke_round_rect(*col, 4.0, 1.0, white(0.07));
            ui.label(Rect::new(col.x + 8.0, col.y + 4.0, col.w - 16.0, 16.0), &tr(titles[i]), 9.5, Font::Bold, c(INK));
            let tag = if live { mark("live") } else if self.tokens.is_empty() { "" } else { mark("replay") };
            ui.label_right(Rect::new(col.x, col.y + 4.0, col.w - 8.0, 16.0), &tr(tag), 9.5, Font::Mono, c(if live { TEAL } else { MUTED }));
        }
        let inner: Vec<Rect> = cols.iter().map(|c| c.pad(8.0, 24.0, 8.0, 8.0)).collect();
        let Some(h) = self.head() else { return };
        let end = h + 1;
        let tk = &self.tokens[h];
        let look = tk.look.as_deref();

        // 1. Token log.
        let rows = (inner[0].h / 13.0) as usize;
        let start = end.saturating_sub(rows);
        // The tag column is as wide as its longest word in this language.
        let tag_w = [mark("read"), mark("doubt"), mark("write")].iter().map(|k| ui.text_width(&tr(k), 9.0, Font::Mono)).fold(32.0, f32::max) + 8.0;
        for (k, t) in self.tokens[start..end].iter().enumerate() {
            let y = inner[0].y + k as f32 * 13.0;
            let kind = if t.prompt { mark("read") } else if t.p < 0.3 { mark("doubt") } else { mark("write") };
            let color = if t.prompt { c(MUTED) } else if t.p < 0.3 { c(PINK) } else { c(BLUE) };
            if start + k == h {
                ui.canvas.fill_rect(Rect::new(inner[0].x - 4.0, y, inner[0].w + 8.0, 13.0), white(0.06));
            }
            ui.label(Rect::new(inner[0].x, y, 44.0, 13.0), &format!("{:05.2}", t.time), 9.0, Font::Mono, c(MUTED).with_alpha(0.7));
            ui.label(Rect::new(inner[0].x + 44.0, y, tag_w, 13.0), &tr(kind), 9.0, Font::Mono, color);
            ui.label(Rect::new(inner[0].x + 44.0 + tag_w, y, inner[0].w - 44.0 - tag_w, 13.0), t.text.trim(), 9.0, Font::Mono, c(INK).with_alpha(0.85));
        }

        // 2. Layer guesses (logit lens of the token on stage).
        if let Some(l) = look {
            let guesses: Vec<&(usize, String, f32)> = l.lens.iter().collect();
            // With every layer read, show an even selection that fits.
            let fit = ((inner[1].h / 20.0) as usize).max(2);
            let pick: Vec<&(usize, String, f32)> = if guesses.len() > fit { (0..fit).map(|k| guesses[k * (guesses.len() - 1) / (fit - 1)]).collect() } else { guesses };
            let rh = (inner[1].h / pick.len().max(1) as f32).min(28.0);
            let name_w = (ui.text_width(&tr("embed"), 9.0, Font::Mono) + 8.0).max(40.0);
            for (k, (state, g, p)) in pick.iter().enumerate() {
                let y = inner[1].y + k as f32 * rh;
                let name = if *state == 0 { tr("embed") } else { format!("L{}", state - 1) };
                ui.label(Rect::new(inner[1].x, y, name_w, 13.0), &name, 9.0, Font::Mono, c(MUTED));
                ui.label(Rect::new(inner[1].x + name_w, y, inner[1].w - name_w - 40.0, 13.0), g.trim(), 9.5, Font::Mono, c(INK));
                ui.label_right(Rect::new(inner[1].x, y, inner[1].w, 13.0), &format!("{:.0}%", p * 100.0), 9.0, Font::Mono, c(MUTED));
                let bar = Rect::new(inner[1].x, y + 14.0, inner[1].w, 3.0);
                ui.canvas.fill_rect(bar, white(0.06));
                ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * p, 3.0), c(ACCENTS[k % 6]));
            }
            if l.lens.is_empty() {
                let lbl = tr("Enable layer guesses");
                let bw = (ui.text_width(&lbl, 10.5, Font::Medium) + 16.0).min(inner[1].w);
                let br = Rect::new(inner[1].x, inner[1].y + 4.0, bw, 22.0);
                let hot = ui.hover(br);
                ui.canvas.fill_round_rect(br, 6.0, c(TEAL).with_alpha(if hot { 0.28 } else { 0.14 }));
                ui.label_center(br, &lbl, 10.5, Font::Medium, c(TEAL));
                if hot {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(br) {
                    self.guesses = 1;
                    self.autorun = true;
                }
            }
        }

        // 3. Choices radar: the alternatives it weighed.
        if !tk.prompt {
            let a = inner[2];
            let (ox, oy) = (a.x + a.w / 2.0, a.y + a.h / 2.0 + 4.0);
            let rad = (a.w.min(a.h) / 2.0 - 16.0).max(10.0);
            let n = tk.alternatives.len().max(3);
            let tau = std::f32::consts::TAU;
            let angle = |k: usize| k as f32 / n as f32 * tau - std::f32::consts::FRAC_PI_2;
            for ring in 1..=3 {
                let rr = rad * ring as f32 / 3.0;
                let pts: Vec<(f32, f32)> = (0..=n).map(|i| (ox + angle(i).cos() * rr, oy + angle(i).sin() * rr)).collect();
                ui.canvas.polyline(&pts, 0.8, white(0.08));
            }
            let grow = self.arrival();
            let pts: Vec<(f32, f32)> = (0..=n)
                .map(|i| {
                    let k = i % n;
                    let p = tk.alternatives.get(k).map(|x| x.1).unwrap_or(0.0).sqrt() * grow;
                    (ox + angle(k).cos() * rad * p, oy + angle(k).sin() * rad * p)
                })
                .collect();
            for w in pts.windows(2) {
                ui.canvas.fill_triangle([(ox, oy), w[0], w[1]], c(TEAL).with_alpha(0.28));
            }
            ui.canvas.polyline(&pts, 1.4, c(TEAL));
            for (k, (s, p)) in tk.alternatives.iter().enumerate().take(n) {
                let (lx, ly) = (ox + angle(k).cos() * (rad + 8.0), oy + angle(k).sin() * (rad + 8.0));
                ui.label_center(Rect::new(lx - 40.0, ly - 6.0, 80.0, 12.0), &format!("{} {:.0}", s.trim(), p * 100.0), 8.5, Font::Mono, if k == 0 { c(INK) } else { c(MUTED) });
            }
        }

        // 4. Head focus: layers × heads, how sharply each head looked. Recurrent models: each
        // layer's half-life at this token (log scale), as bars.
        if let Some(l) = look.filter(|l| !l.memory.is_empty()) {
            let a = inner[3];
            let n = l.memory.len();
            let bw = a.w / n as f32;
            let top = l.memory.iter().map(|m| m.half_life.clamp(0.0, 1e4).ln_1p()).fold(1e-6f32, f32::max);
            for (i, m) in l.memory.iter().enumerate() {
                let h = m.half_life.clamp(0.0, 1e4).ln_1p() / top * (a.h - 16.0);
                let bar = Rect::new(a.x + i as f32 * bw + bw * 0.15, a.bottom() - 14.0 - h, bw * 0.7, h.max(1.0));
                ui.canvas.fill_rect(bar, c(ACCENTS[m.layer % ACCENTS.len()]).with_alpha(0.85));
                if ui.hover(Rect::new(a.x + i as f32 * bw, a.y, bw, a.h)) {
                    ui.tip_here(trf("layer {}: half-life {} tokens, keeps {}% per token", &[&m.layer, &format!("{:.1}", m.half_life), &format!("{:.1}", m.kept * 100.0)]));
                }
            }
            ui.label(Rect::new(a.x, a.bottom() - 12.0, a.w, 12.0), &tr("layer 0 → last, log scale"), 8.5, Font::Mono, c(MUTED));
        } else if let Some(l) = look {
            let heads = l.heads.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
            if heads > 0 {
                let a = inner[3];
                let cw = a.w / heads as f32;
                let ch = a.h / l.heads.len() as f32;
                for (li, (_, row)) in l.heads.iter().enumerate() {
                    for (k, &v) in row.iter().enumerate() {
                        let cell = Rect::new(a.x + k as f32 * cw, a.y + li as f32 * ch, (cw - 1.0).max(1.0), (ch - 1.0).max(1.0));
                        ui.canvas.fill_rect(cell, c(BLUE).mix(c(PINK), v).with_alpha(0.15 + 0.85 * v));
                    }
                }
                if ui.hover(a) {
                    let k = ((ui.input.mouse.0 - a.x) / cw) as usize;
                    let li = ((ui.input.mouse.1 - a.y) / ch) as usize;
                    if let Some(((layer, row), v)) = l.heads.get(li).and_then(|(layer, r)| r.get(k).map(|v| ((layer, r), v))) {
                        let _ = row;
                        ui.tip_here(trf("layer {}, head {}\nputs {}% on one token", &[&layer, &k, &format!("{:.0}", v * 100.0)]));
                    }
                }
            }
        }

        // 5. Confidence: a gauge for the token on stage and a line of the answer so far.
        let answer = &self.tokens[self.prompt_len.min(end)..end];
        if let Some(t) = answer.last() {
            let a = inner[4];
            let (ox, oy) = (a.x + a.w / 2.0, a.y + a.h * 0.62);
            let rad = (a.w / 2.0 - 14.0).min(a.h * 0.42);
            let steps = 48;
            let p = t.p * self.arrival() + answer.len().checked_sub(2).map(|i| answer[i].p).unwrap_or(0.0) * (1.0 - self.arrival());
            let ang = |k: f32| std::f32::consts::PI * (1.0 - k);
            for i in 0..steps {
                let k0 = i as f32 / steps as f32;
                let k1 = (i + 1) as f32 / steps as f32;
                let lit = k1 <= p;
                ui.canvas.line(ox + ang(k0).cos() * rad, oy - ang(k0).sin() * rad, ox + ang(k1).cos() * rad, oy - ang(k1).sin() * rad, 6.0, if lit { c(TEAL) } else { white(0.08) });
            }
            ui.label_center(Rect::new(ox - 40.0, oy - 22.0, 80.0, 24.0), &format!("{:.0}", p * 100.0), 20.0, Font::Mono, c(INK));
            ui.label_center(Rect::new(ox - 60.0, oy + 2.0, 120.0, 14.0), &tr("% sure"), 9.0, Font::Mono, c(MUTED));
            let recent: Vec<&Token> = answer.iter().rev().take(60).rev().collect();
            let line: Vec<(f32, f32)> = recent.iter().enumerate().map(|(i, t)| (a.x + i as f32 / 59.0 * a.w, a.y + 4.0 + (1.0 - t.p) * a.h * 0.22)).collect();
            ui.canvas.polyline(&line, 1.2, c(GOLD));
            let unsure = answer.iter().filter(|t| t.p < 0.3).count();
            ui.label(Rect::new(a.x, a.bottom() - 12.0, a.w, 12.0), &trf("unsure tokens · {}", &[&unsure]), 9.0, Font::Mono, c(PINK));
        }

        // 6. Experts chosen (MoE) or the size of the residual stream per layer.
        if let Some(l) = look {
            let a = inner[5];
            if engine.model.experts > 0 {
                let e = engine.model.experts;
                let ch = a.h / l.experts.len().max(1) as f32;
                let cw = a.w / e as f32;
                for (li, (_, chosen)) in l.experts.iter().enumerate() {
                    let top = chosen.iter().map(|x| x.1).fold(1e-9, f32::max);
                    for &(k, v) in chosen {
                        ui.canvas.fill_rect(Rect::new(a.x + k as f32 * cw, a.y + li as f32 * ch, cw.max(1.0), (ch - 1.0).max(1.0)), c(GOLD).with_alpha(0.2 + 0.8 * v / top));
                    }
                }
            } else {
                let top = l.norms.iter().cloned().fold(1e-9, f32::max);
                let bw = a.w / l.norms.len().max(1) as f32;
                for (i, &v) in l.norms.iter().enumerate() {
                    let h = (v / top).sqrt() * (a.h - 14.0);
                    ui.canvas.fill_rect(Rect::new(a.x + i as f32 * bw, a.bottom() - 14.0 - h, (bw - 1.0).max(1.0), h), c(ACCENTS[i % 6]).with_alpha(0.75));
                }
                ui.tooltip(a, tr("Size of the residual stream after each layer, for the token on stage"));
            }
            ui.label_right(Rect::new(a.x, a.bottom() - 12.0, a.w, 12.0), &trf("{} ms / step", &[&format!("{:.0}", l.seconds * 1000.0)]), 9.0, Font::Mono, c(MUTED));
        }
    }
}


// ---------------------------------------------------------------------------------------------
// The headset scene (6k): the same stage as data.

/// A hidden vector's direction as a colour: three fixed pseudo-random ±1 projections.
pub(super) fn direction_rgb(v: &[f32]) -> [u8; 3] {
    if v.is_empty() {
        return [150, 160, 190];
    }
    let mut acc = [0f32; 3];
    for (i, x) in v.iter().enumerate() {
        let h = (i as u32).wrapping_mul(2654435761);
        for (k, a) in acc.iter_mut().enumerate() {
            *a += if (h >> (k * 7 + 3)) & 1 == 1 { *x } else { -*x };
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6) * 0.25;
    acc.map(|a| (128.0 + 127.0 * (a / n).tanh()) as u8)
}

/// Top-three principal-component scores of `rows` (centred), as colours (Gram matrix + power
/// iteration with deflation; n ≤ a few dozen rows, so n×n is tiny). Fewer than 3 rows: None.
pub(crate) fn pca_rgb(rows: &[&[f32]]) -> Option<Vec<[u8; 3]>> {
    let n = rows.len();
    let d = rows.iter().map(|r| r.len()).min()?;
    if n < 3 || d == 0 {
        return None;
    }
    let mean: Vec<f32> = (0..d).map(|j| rows.iter().map(|r| r[j]).sum::<f32>() / n as f32).collect();
    let mut g = vec![0f64; n * n];
    for a in 0..n {
        for b in a..n {
            let v: f64 = (0..d).map(|j| ((rows[a][j] - mean[j]) * (rows[b][j] - mean[j])) as f64).sum();
            g[a * n + b] = v;
            g[b * n + a] = v;
        }
    }
    let mut scores = vec![[0f64; 3]; n];
    for k in 0..3 {
        let mut v: Vec<f64> = (0..n).map(|i| 1.0 + (i * (k + 3)) as f64 % 7.0).collect();
        let mut lam = 0.0;
        for _ in 0..60 {
            let w: Vec<f64> = (0..n).map(|i| (0..n).map(|j| g[i * n + j] * v[j]).sum()).collect();
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-12 {
                break;
            }
            lam = norm;
            v = w.into_iter().map(|x| x / norm).collect();
        }
        for (i, s) in scores.iter_mut().enumerate() {
            s[k] = v[i] * lam.sqrt();
        }
        for i in 0..n {
            for j in 0..n {
                g[i * n + j] -= lam * v[i] * v[j];
            }
        }
    }
    let m: Vec<f64> = (0..3).map(|k| scores.iter().map(|s| s[k].abs()).fold(1e-9, f64::max)).collect();
    Some(scores.iter().map(|s| [0, 1, 2].map(|k| (128.0 + 120.0 * s[k] / m[k]) as u8)).collect())
}

impl LiveView {
    /// PCA colours per shown token and state, cached until the run or the shown count changes.
    pub(super) fn stream_pca(&self, shown: usize) -> Arc<Vec<Vec<[u8; 3]>>> {
        let probe = self.tokens.first().and_then(|t| t.look.as_ref()).and_then(|l| l.residual.first()).and_then(|v| v.first()).map_or(0, |x| x.to_bits() as u64);
        let key = (shown as u64) << 32 ^ probe ^ (self.tokens.len() as u64) << 48;
        if let Ok(c) = self.pca.lock() {
            if c.0 == key && !c.1.is_empty() {
                return c.1.clone();
            }
        }
        let looks: Vec<Option<&Vec<Vec<f32>>>> = self.tokens.iter().take(shown).map(|t| t.look.as_ref().map(|l| &l.residual).filter(|r| !r.is_empty() && !r[0].is_empty())).collect();
        let states = looks.iter().flatten().map(|r| r.len()).max().unwrap_or(0);
        let mut out: Vec<Vec<[u8; 3]>> = looks.iter().map(|_| Vec::new()).collect();
        for s in 0..states {
            let idx: Vec<usize> = (0..looks.len()).filter(|&i| looks[i].is_some_and(|r| r.get(s).is_some_and(|v| !v.is_empty()))).collect();
            let rows: Vec<&[f32]> = idx.iter().map(|&i| looks[i].unwrap()[s].as_slice()).collect();
            let Some(cols) = pca_rgb(&rows) else { continue };
            for (k, &i) in idx.iter().enumerate() {
                let o = &mut out[i];
                if o.len() <= s {
                    o.resize(s + 1, [0, 0, 0]);
                }
                o[s] = cols[k];
            }
        }
        // States a token did not take part in fall back (zeros are replaced by the caller's default).
        for o in out.iter_mut() {
            o.iter_mut().for_each(|c| if *c == [0, 0, 0] { *c = [150, 160, 190] });
        }
        let arc = Arc::new(out);
        if let Ok(mut c) = self.pca.lock() {
            *c = (key, arc.clone());
        }
        arc
    }

    /// The layer's weight matrices as terrains: block means of |w| on a ≤ 48 × 48 grid, with
    /// outlier rows and near-zero share. Made once per layer (reads every row once).
    pub(super) fn weight_maps(&self, layer: usize) -> Vec<crate::xr::families::WeightMap> {
        use crate::xr::families::WeightMap;
        if let Some(w) = self.terrain.lock().ok().and_then(|t| t.get(&layer).cloned()) {
            return (*w).clone();
        }
        let Some(e) = self.engine_seen.as_ref() else { return Vec::new() };
        let Some(b) = e.model.blocks.get(layer) else { return Vec::new() };
        let mut mats: Vec<(&str, &modeldive_engine::linear::Linear)> = Vec::new();
        if !b.attention_free() {
            mats.extend([("q", &b.attention.q), ("k", &b.attention.k), ("v", &b.attention.v), ("o", &b.attention.o)]);
        }
        if let modeldive_engine::model::FeedForward::Dense(x) = &b.feed_forward {
            if let Some(g) = &x.gate {
                mats.push(("gate", g));
            }
            mats.push(("up", &x.up));
            mats.push(("down", &x.down));
        }
        let mut out = Vec::new();
        for (name, m) in mats {
            if m.rows == 0 || m.cols == 0 {
                continue;
            }
            let (gr, gc) = (m.rows.min(48), m.cols.min(48));
            let mut sum = vec![0f64; gr * gc];
            let mut cnt = vec![0f64; gr * gc];
            let mut row = vec![0f32; m.cols];
            let (mut tot, mut tot2, mut zeros, n) = (0f64, 0f64, 0usize, (m.rows * m.cols) as f64);
            let mut row_max = Vec::with_capacity(m.rows);
            // Simulated 4-bit round trip per block of 32 (as `inspect::quant_error_grid`).
            let (mut qe, mut qp) = (vec![0f64; gr * gc], vec![0f64; gr * gc]);
            for r in 0..m.rows {
                m.row(r, &mut row);
                let gy = r * gr / m.rows;
                for (b, block) in row.chunks(32).enumerate() {
                    let scale = block.iter().fold(0f32, |a, v| a.max(v.abs())) / 7.0;
                    let k = gy * gc + (b * 32) * gc / m.cols;
                    for &w in block {
                        let q = if scale > 0.0 { (w / scale).round().clamp(-8.0, 7.0) * scale } else { 0.0 };
                        qe[k] += ((w - q) as f64).powi(2);
                        qp[k] += (w as f64).powi(2);
                    }
                }
                let mut mx = 0f32;
                for (c, w) in row.iter().enumerate() {
                    let a = w.abs();
                    let k = gy * gc + c * gc / m.cols;
                    sum[k] += a as f64;
                    cnt[k] += 1.0;
                    tot += *w as f64;
                    tot2 += (*w as f64) * (*w as f64);
                    if a < 1e-3 {
                        zeros += 1;
                    }
                    mx = mx.max(a);
                }
                row_max.push(mx);
            }
            let sd = (tot2 / n - (tot / n).powi(2)).max(0.0).sqrt() as f32;
            let outliers = row_max.iter().filter(|x| **x > 12.0 * sd).count();
            let mean_abs: Vec<f32> = sum.iter().zip(&cnt).map(|(s, c)| (s / c.max(1.0)) as f32).collect();
            let info = format!("{} {}×{} · σ {sd:.4} · {} {outliers} · {} {:.1}%", name, m.rows, m.cols, tr("outlier rows (>12σ)"), tr("near zero"), zeros as f64 / n * 100.0);
            let quant = qe.iter().zip(&qp).map(|(e, p)| if *p > 0.0 { (e / p).sqrt() as f32 } else { 0.0 }).collect();
            out.push(WeightMap { name: name.into(), rows: m.rows, cols: m.cols, grid: (gr, gc), mean_abs, info, quant });
        }
        if let Ok(mut t) = self.terrain.lock() {
            t.insert(layer, Arc::new(out.clone()));
        }
        out
    }
}

impl LiveView {
    /// The galaxy, the tokens on stage, the trail between them and where the newest token looked,
    /// in metres (galaxy units × 0.12, centred on the origin).
    /// Round seven: the tokenization space (each token's characters and merges) and the
    /// embedding space (the whole vocabulary, each token's place, the stage token's neighbours
    /// and its path through the layers) added to the text scene. See `xr::spaces`.
    pub(super) fn xr_spaces(&self, scene: &mut crate::xr::scene::Scene, shown: usize) {
        use crate::xr::scene::{Edge, Pick};
        use crate::xr::spaces;
        let (Some(engine), Some(g)) = (self.xr_engine.as_ref(), self.galaxy.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())) else { return };
        let first = shown.saturating_sub(crate::xr::families::LATTICE_TOKENS);
        for (i, t) in self.tokens.iter().enumerate().take(shown).skip(first) {
            let Some(at) = scene.nodes.iter().find(|n| n.id == format!("t{i}")).map(|n| n.p) else { continue };
            if !t.special {
                spaces::tokenization(&mut scene.nodes, &mut scene.edges, i, t.id, &spaces::merge_tree(&engine.tokenizer, t.id), at);
            }
            scene.nodes.push(spaces::star(format!("es{i}"), "estar", t.at, 0.006, if t.prompt { [150, 190, 255] } else { [255, 190, 90] }).label(spaces::show(&t.text)).pick(Pick { token: Some(i), ..Default::default() }).info(format!("{} #{}", tr("token id"), t.id)));
            scene.edges.push(Edge::new(format!("et{i}"), format!("es{i}"), format!("t{i}"), 0.3, [150, 170, 220]));
        }
        // The vocabulary's words are the same for as long as the model is: spelled out once, not at
        // every update (tens of thousands of them, many times a second).
        {
            let key = (std::sync::Arc::as_ptr(engine) as usize, g.cloud.as_ptr() as usize, g.cloud.len());
            let mut kept = self.xr_cloud.lock().unwrap_or_else(|e| e.into_inner());
            if kept.as_ref().is_none_or(|c| c.0 != key) {
                let texts: String = (0..g.cloud.len() / 3).map(|i| spaces::show(engine.tokenizer.token(i as u32)).chars().take(24).collect::<String>()).collect::<Vec<_>>().join("\u{1}");
                *kept = Some((key, spaces::cloud(&g.cloud, &texts)));
            }
            scene.nodes.extend(kept.as_ref().map(|c| c.1.clone()));
        }
        let Some(h) = self.head().filter(|h| *h < shown) else { return };
        let tk = &self.tokens[h];
        // Its nearest rows (looked up once per token, not while the model is writing).
        let near = {
            let mut cache = self.xr_near.lock().unwrap_or_else(|e| e.into_inner());
            if cache.as_ref().is_none_or(|c| c.0 != tk.id) && self.stream.is_none() {
                let e = &engine.model.embed;
                *cache = Some((tk.id, spaces::neighbours(&|i, o: &mut [f32]| e.row(i, o), e.rows, e.cols, tk.id as usize, 8)));
            }
            cache.as_ref().filter(|c| c.0 == tk.id).map(|c| c.1.clone()).unwrap_or_default()
        };
        for (k, (id, cos)) in near.iter().enumerate() {
            scene.nodes.push(spaces::star(format!("nb{k}"), "nbr", g.place(engine, *id as u32), 0.005, [120, 220, 170]).label(spaces::show(engine.tokenizer.token(*id as u32))).pick(Pick { unit: Some(*id), ..Default::default() }).info(format!("{} #{id} · {} {cos:.3}", tr("token id"), tr("cosine"))));
            scene.edges.push(Edge::new(format!("ne{k}"), format!("es{h}"), format!("nb{k}"), cos.clamp(0.1, 1.0), [120, 220, 170]));
        }
        // The token's stream after every layer, on the same axes as the vocabulary.
        if let Some(l) = tk.look.as_ref().filter(|l| !l.residual.is_empty()) {
            for (s, v) in l.residual.iter().enumerate().filter(|(_, v)| v.len() == g.mean.len()) {
                let p = [0, 1, 2].map(|k| squash(v.iter().zip(&g.mean).zip(&g.axes[k]).map(|((x, m), a)| (x - m) * a).sum::<f32>() * g.scale[k]));
                scene.nodes.push(spaces::star(format!("tj{s}"), "traj", p, 0.004, [255, 120, 200]).label(if s == 0 { tr("embedding") } else { format!("L{}", s - 1) }).pick(Pick { token: Some(h), layer: s.checked_sub(1), ..Default::default() }));
                if s > 0 {
                    scene.edges.push(Edge::new(format!("tje{s}"), format!("tj{}", s - 1), format!("tj{s}"), 0.6, [255, 120, 200]));
                }
            }
        }
    }

    pub(super) fn xr_scene(&self, ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        use crate::xr::families::{self, TextRun, TextStep, TextToken};
        use crate::xr::scene::Node;
        let m = ctx.model.as_ref()?;
        if m.kind == crate::ModelKind::ImageGeneration {
            return self.sd.xr_scene(&m.name());
        }
        if m.vlm_model {
            return self.vlm.xr_scene(&m.name());
        }
        if m.contrastive {
            return self.clip.xr_scene(&m.name());
        }
        if m.kind == crate::ModelKind::SpeechToText {
            return self.audio.xr_scene(&m.name(), ctx.ws.layer);
        }
        if m.kind == crate::ModelKind::Gnn {
            return self.gnn.xr_scene(&m.name());
        }
        if m.kind != crate::ModelKind::TextGeneration {
            return None;
        }
        if self.mode == Mode::Cell {
            return Some(self.cell.xr_scene(&m.name()));
        }
        let crate::xr::TextDims { layers, heads, kv_heads, hidden, head_dim } = crate::xr::text_dims(m.source.as_ref());
        // `shown` counts written tokens on stage; the prompt is always there (the same rule as
        // `head()`, so the headset's playback matches the window's).
        let shown = (self.prompt_len + self.shown).min(self.tokens.len());
        let stage = self.head().filter(|h| *h < shown).and_then(|i| self.tokens[i].look.as_ref().map(|l| (i, l)));
        let mut run = TextRun {
            model: m.name(),
            layers,
            heads,
            kv_heads: if self.recurrent { 0 } else { kv_heads },
            head_dim,
            hidden,
            tokens: self.tokens.iter().map(|t| TextToken { text: t.text.clone(), prompt: t.prompt, special: t.special, p: t.p, entropy: t.entropy, alternatives: t.alternatives.clone() }).collect(),
            shown,
            stage: stage.map(|(i, l)| (i, TextStep { focus: l.focus.clone(), heads: l.heads.clone(), layer_top: l.layer_top.clone(), lens: l.lens.clone(), experts: l.experts.clone(), norms: l.norms.clone(), memory: l.memory.iter().map(|x| (x.layer, x.half_life, x.kept, x.gate, x.lane.clone())).collect(), seconds: l.seconds, head_top: l.head_top.clone(), head_out: l.head_out.clone(), residual: l.residual.clone(), ffn: l.ffn.clone(), lens_top: l.lens_top.clone(), kv: l.kv.clone(),
                neurons: l.neurons.iter().map(|n| (n.layer, n.width, n.index.iter().enumerate().map(|(k, &i)| (i, n.act[k], n.gate[k], n.up[k], n.dla.get(k).copied().unwrap_or(f32::NAN))).collect())).collect(),
                kv_raw: l.kv_raw.clone(),
                head_dla: l.head_dla.clone(),
                grad: self.grad.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).filter(|g| g.token == i).map(|g| (g.norms.clone(), g.gxa.clone())),
            })),
            layer: ctx.ws.layer,
            head: ctx.ws.head,
            kv_bytes: 2,
            // Every shown token's stream: its size per layer, and its direction as a colour (a
            // fixed pseudo-random projection of the hidden vector onto three axes).
            // Colours: the top three principal components of the kept vectors at each state
            // (one PCA per layer across tokens), so similar tokens share a hue.
            stream: {
                let pca = self.stream_pca(shown);
                self.tokens.iter().take(shown).enumerate().map(|(i, t)| match &t.look {
                    Some(l) => (l.norms.clone(), l.residual.iter().enumerate().map(|(s, v)| pca.get(i).and_then(|c| c.get(s)).copied().unwrap_or_else(|| direction_rgb(v))).collect()),
                    None => (Vec::new(), Vec::new()),
                }).collect()
            },
            tops: self.tokens.iter().take(shown).map(|t| t.look.as_ref().map(|l| l.layer_top.iter().filter_map(|(layer, top)| top.first().map(|(p, w)| (*layer, *p, *w))).collect()).unwrap_or_default()).collect(),
            neuron: ctx.ws.layer.zip(ctx.ws.unit).map(|(l, u)| (l, u, self.tokens.iter().take(shown).enumerate().filter_map(|(i, t)| t.look.as_ref().and_then(|k| k.ffn.get(l)).and_then(|f| f.get(u)).map(|v| (i, *v))).collect())),
            weights: ctx.ws.layer.map(|l| self.weight_maps(l)).unwrap_or_default(),
            colour_by: self.colour_by.to_string(),
            quant: self.quant.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|q| q.iter().map(|x| x.0).collect()).unwrap_or_default(),
            head_roles: Vec::new(),
        };
        // What every head did over this run (previous token, sink, induction, …): from each
        // token's strongest look per head. Token i's pass stood at position i − 1.
        {
            let ids: Vec<u32> = self.tokens.iter().take(shown).map(|t| t.id).collect();
            let passes: Vec<(usize, &[(usize, Vec<Vec<(usize, f32)>>)])> = self.tokens.iter().take(shown).enumerate().skip(1).filter_map(|(i, t)| t.look.as_ref().filter(|l| !l.head_top.is_empty()).map(|l| (i - 1, l.head_top.as_slice()))).collect();
            run.head_roles = crate::xr::families::head_roles(&passes, &ids, layers);
        }
        // The guess after every layer of the token on stage (prompt positions too), once the
        // worker has it; until then the run's own sparser lens.
        if let (Some((i, l)), Some(e)) = (stage, self.engine_seen.as_ref()) {
            let ids: Vec<u32> = self.tokens.iter().take(i).map(|t| t.id).collect();
            if let (Some((lens, top)), Some((_, st))) = (self.xr_lens(e, i, l, &ids), run.stage.as_mut()) {
                st.lens = lens;
                st.lens_top = top;
            }
        }
        let mut scene = families::text(&run);
        scene.family = if self.recurrent { "recurrent".into() } else { "text".into() };
        // Interventions in effect and their effect on the answer (before / after).
        if !self.intervention_log.is_empty() || self.baseline.is_some() {
            let after: String = self.tokens[self.prompt_len.min(self.tokens.len())..].iter().filter(|t| !t.special).map(|t| t.text.clone()).collect();
            let mut info: Vec<String> = self.intervention_log.iter().map(|l| crate::xr::families::log_line(l)).collect();
            if let Some(b) = &self.baseline {
                info.push(format!("{} {}", tr("before:"), b.trim()));
                info.push(format!("{} {}", tr("after:"), after.trim()));
            }
            scene.nodes.push(Node::panel("P.compare", [0.0, 1.62, 0.0], 0.6, 0.16).label(tr("Interventions (re-run the model)")).info(info.join(" · ")));
        }
        self.xr_spaces(&mut scene, shown);
        // The embedding galaxy under the tower (≤ 1,500 stars, sampled evenly).
        let rgb = |c: Color| [(c.r.clamp(0.0, 1.0) * 255.0) as u8, (c.g.clamp(0.0, 1.0) * 255.0) as u8, (c.b.clamp(0.0, 1.0) * 255.0) as u8];
        if let Some(g) = self.galaxy.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) {
            let step = (g.stars.len() / 1500).max(1);
            for (i, s) in g.stars.iter().enumerate().step_by(step) {
                scene.nodes.push(Node::sphere(format!("s{i}"), "star", [s.p[0] * 0.12, -0.25 + s.p[2] * 0.05, s.p[1] * 0.12], 0.003 + 0.004 * s.bright, rgb(s.color)).alpha(0.35 + 0.5 * s.bright));
            }
        }
        Some(scene)
    }
}

pub(super) type LensOut = (Vec<(usize, String, f32)>, Vec<(usize, Vec<(String, f32)>)>);

/// The logit lens of one token, asked for by the headset scene: which token (`key`), the answer
/// once the worker has it, or the slot the worker will fill.
#[derive(Default)]
pub(super) struct XrLens {
    key: u64,
    done: Option<LensOut>,
    pending: Option<Arc<std::sync::Mutex<Option<LensOut>>>>,
}

impl LiveView {
    /// The logit lens after every layer for token `i`, from its kept residual stream: one
    /// unembedding per layer on a worker thread, asked once per token on stage and never while
    /// the model writes — so the run itself need not compute every layer's guess for every
    /// token (which slowed generation), and prompt tokens (whose pass keeps the residual stream
    /// but no lens) get theirs too.
    ///
    /// Round nine: a token whose stream is no longer kept (older than the newest
    /// `KEEP_VECTORS`) gets its lens too — the worker runs the text up to that token again
    /// (`ids`: the tokens before it) and reads the stream at the last position.
    pub(super) fn xr_lens(&self, e: &Arc<crate::Engine>, i: usize, l: &Look, ids: &[u32]) -> Option<LensOut> {
        let states = l.residual.len();
        let kept = states >= 2 && !l.residual[0].is_empty();
        let layers = e.model.blocks.len();
        if self.stream.is_some() || (kept && l.lens.len() >= states) || (!kept && (ids.is_empty() || ids.len() > 1024 || l.lens.len() > layers)) {
            return None;
        }
        let key = if kept {
            (l.residual[states - 1].first().map_or(0, |x| x.to_bits() as u64) ^ ((i as u64) << 40) ^ ((states as u64) << 32)).max(1)
        } else {
            (ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, t| (h ^ *t as u64).wrapping_mul(0x0100_0000_01b3)) ^ ((i as u64) << 40)).max(1)
        };
        let mut c = self.xr_lens.lock().unwrap_or_else(|e| e.into_inner());
        if c.key != key {
            *c = XrLens { key, ..Default::default() };
        }
        if let Some(out) = c.pending.as_ref().and_then(|p| p.lock().ok().and_then(|mut o| o.take())) {
            c.done = Some(out);
            c.pending = None;
        }
        if c.done.is_some() {
            return c.done.clone();
        }
        if c.pending.is_none() {
            let slot = Arc::new(std::sync::Mutex::new(None));
            c.pending = Some(slot.clone());
            let (e, mut res, ids) = (e.clone(), if kept { l.residual.clone() } else { Vec::new() }, ids.to_vec());
            let _ = std::thread::Builder::new().name("modeldive-xr-lens".into()).spawn(move || {
                if res.is_empty() {
                    // The stream was let go: one pass over the text before this token.
                    let record = modeldive_engine::model::Record { states: true, ..Default::default() };
                    let h = e.model.hidden;
                    match modeldive_engine::inspect::probe(&e.model, &ids, &Default::default(), record) {
                        Ok(p) => res = p.states.iter().filter(|s| s.len() >= h).map(|s| s[s.len() - h..].to_vec()).collect(),
                        Err(_) => return,
                    }
                }
                let tops = modeldive_engine::inspect::lens_of_states(&e.model, &res);
                let dec = |k: u32| e.tokenizer.decode(&[k], false);
                let lens = tops.iter().enumerate().filter_map(|(s, t)| t.first().map(|(k, p)| (s, dec(*k), *p))).collect();
                let top = tops.iter().enumerate().map(|(s, t)| (s, t.iter().map(|(k, p)| (dec(*k), *p)).collect())).collect();
                if let Ok(mut o) = slot.lock() {
                    *o = Some((lens, top));
                }
            });
        }
        None
    }
}

#[cfg(test)]
pub(super) mod pca_tests {
    #[test]
    pub(super) fn pca_colours_group_similar_vectors() {
        // Two clusters along the first axis: same-cluster rows get the same first channel side.
        let a = [5.0f32, 0.1, 0.0, 0.2];
        let b = [5.1f32, 0.0, 0.1, 0.0];
        let c = [-5.0f32, 0.2, 0.0, 0.1];
        let e = [-4.9f32, 0.0, 0.2, 0.0];
        let rows: Vec<&[f32]> = vec![&a, &b, &c, &e];
        let cols = super::pca_rgb(&rows).unwrap();
        assert_eq!(cols[0][0] > 128, cols[1][0] > 128);
        assert_eq!(cols[2][0] > 128, cols[3][0] > 128);
        assert_ne!(cols[0][0] > 128, cols[2][0] > 128);
        assert!(super::pca_rgb(&rows[..2]).is_none());
    }
}
