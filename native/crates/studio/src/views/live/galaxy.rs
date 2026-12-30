//! 3-D token galaxy projection, camera interaction, and trajectory rendering.

use super::*;

// ---------------------------------------------------------------------------------------------
// Galaxy and 3D

pub(super) struct Projection {
    cx: f32,
    cy: f32,
    unit: f32,
    camera: (f32, f32),
    space: Option<(f32, f32, f32, f32)>, // cos/sin of yaw and pitch
}

impl Projection {
    /// Screen position and depth scale of a point.
    pub(super) fn at(&self, p: [f32; 3]) -> (f32, f32, f32) {
        match self.space {
            None => (self.cx + (p[0] - self.camera.0) * self.unit, self.cy - (p[1] - self.camera.1) * self.unit, 1.0),
            Some((cy, sy, cp, sp)) => {
                let x = p[0] * cy + p[2] * sy;
                let z = -p[0] * sy + p[2] * cy;
                let y = p[1] * cp - z * sp;
                let z = p[1] * sp + z * cp;
                let s = 7.0 / (7.0 + z).max(0.5);
                (self.cx + x * self.unit * s, self.cy - y * self.unit * s, s)
            }
        }
    }
}

impl LiveView {
    pub(super) fn draw_space(&mut self, ui: &mut Ui, r: Rect, galaxy: &Galaxy, controls: &[Rect]) {
        let space = self.mode == Mode::Space;
        let head = self.head();
        let arrive = self.arrival();
        // Where the core is: gliding from the previous token to the newest.
        let core_world = head.map(|h| {
            let to = self.tokens[h].at;
            let from = if h > 0 { self.tokens[h - 1].at } else { to };
            [0, 1, 2].map(|k| from[k] + (to[k] - from[k]) * arrive)
        });
        if space && self.dragging.is_none() && self.spinning() {
            self.yaw += self.dt * 0.12;
        }
        let base = r.w.min(r.h) * if space { 0.13 } else { 0.16 };
        // Smooth zoom about the anchor.
        let z0 = self.zoom;
        let k = 1.0 - (-self.dt * 12.0).exp();
        let z1 = z0 + (self.zoom_target - z0) * k;
        let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
        if !space {
            if let Some((mx, my)) = self.anchor {
                let (u0, u1) = (base * z0, base * z1);
                let wx = self.camera.0 + (mx - cx) / u0;
                let wy = self.camera.1 - (my - cy) / u0;
                self.camera = (wx - (mx - cx) / u1, wy + (my - cy) / u1);
            }
            if self.follow {
                if let Some(p) = core_world {
                    let f = (1.0 - 0.6 / z1).clamp(0.35, 1.0);
                    let ease = 1.0 - (-self.dt * 3.5).exp();
                    self.camera.0 += (p[0] * f - self.camera.0) * ease;
                    self.camera.1 += (p[1] * f - self.camera.1) * ease;
                }
            }
        }
        self.zoom = if (self.zoom_target - z1).abs() < 1e-4 { self.zoom_target } else { z1 };
        if self.zoom == self.zoom_target {
            self.anchor = None;
        }
        let unit = base * self.zoom;
        let proj = Projection { cx, cy, unit, camera: self.camera, space: space.then(|| (self.yaw.cos(), self.yaw.sin(), self.pitch.cos(), self.pitch.sin())) };
        let core = core_world.map(|p| proj.at(p));
        self.camera_input(ui, r, controls, unit, core.map(|c| (c.0, c.1)));
        let time = self.t as f32;

        // Stars: bigger as you zoom in; they twinkle only while something moves.
        if self.stars {
            let grow = self.zoom.sqrt().clamp(0.8, 2.2);
            for (i, s) in galaxy.stars.iter().enumerate() {
                let (sx, sy, depth) = proj.at(s.p);
                let twinkle = 0.78 + 0.22 * (time * 1.3 + i as f32 * 0.37).sin();
                let size = if s.bright > 0.85 { 1.6 } else { 1.0 } * grow * depth.sqrt();
                let fade = if space { depth.powf(1.5).min(1.4) } else { 1.0 };
                ui.canvas.point(sx, sy, size, s.color.with_alpha((0.10 + 0.45 * s.bright * twinkle) * fade));
            }
        }

        let shown_end = head.map(|h| h + 1).unwrap_or(0);
        // Prompt tokens: faint labels where they live, skipping ones that would overlap.
        let mut taken: Vec<Rect> = Vec::new();
        for tk in &self.tokens[..self.prompt_len] {
            let (sx, sy, _) = proj.at(tk.at);
            ui.canvas.fill_circle(sx, sy, if tk.special { 1.4 } else { 2.0 }, c(INK).with_alpha(if tk.special { 0.25 } else { 0.55 }));
            if self.labels && !tk.special && !tk.text.trim().is_empty() {
                let w = ui.text_width(tk.text.trim(), 10.0, Font::Mono) + 4.0;
                let box_ = Rect::new(sx + 5.0, sy - 8.0, w, 14.0);
                if !taken.iter().any(|b| b.intersect(&box_).w > 0.0 && b.intersect(&box_).h > 0.0) {
                    ui.label(box_, tk.text.trim(), 10.0, Font::Mono, c(INK).with_alpha(0.5));
                    taken.push(box_);
                }
            }
        }

        // The trail of the answer, with its newest segment growing toward the core.
        let answer = &self.tokens[self.prompt_len.min(shown_end)..shown_end];
        if self.trail && !answer.is_empty() {
            let mut path: Vec<(f32, f32)> = answer.iter().map(|tk| { let p = proj.at(tk.at); (p.0, p.1) }).collect();
            if let (Some(core), Some(last)) = (core, path.last_mut()) {
                *last = (core.0, core.1);
            }
            let n = path.len();
            for (i, w) in path.windows(2).enumerate() {
                let k = (i + 1) as f32 / n as f32;
                ui.canvas.line(w[0].0, w[0].1, w[1].0, w[1].1, 1.0, c(BLUE).with_alpha(0.08 + 0.5 * k * k));
            }
            for (i, (tk, &(x, y))) in answer.iter().zip(&path).enumerate() {
                let k = (i + 1) as f32 / n as f32;
                let col = if tk.p < 0.3 { c(PINK) } else { c(GOLD) };
                ui.canvas.fill_circle(x, y, 1.6 + 1.4 * k, col.with_alpha(0.25 + 0.6 * k));
                if self.labels && self.zoom > 2.2 && i + 1 < n {
                    ui.label(Rect::new(x + 5.0, y - 8.0, 120.0, 14.0), tk.text.trim(), 9.5, Font::Mono, c(GOLD).with_alpha(0.6));
                }
            }
        }

        // The core with spokes, and links to what it attended to.
        let (Some(h), Some((sx, sy, depth))) = (head, core) else { return };
        let tk = &self.tokens[h];
        if self.links {
            if let Some(look) = &tk.look {
                let mut order: Vec<usize> = (0..look.focus.len().min(self.tokens.len())).collect();
                order.sort_by(|a, b| look.focus[*b].total_cmp(&look.focus[*a]));
                for (rank, &k) in order.iter().take(9).enumerate() {
                    let w = look.focus[k];
                    if w < 0.01 {
                        continue;
                    }
                    let (tx, ty, _) = proj.at(self.tokens[k].at);
                    // Labels sit on a ring around the core so they never pile up.
                    let angle = rank as f32 * 0.7 - 1.2 + time * 0.03;
                    let reach = (70.0 + rank as f32 * 14.0) * arrive.max(0.2);
                    let (lx, ly) = (sx + angle.cos() * reach, sy + angle.sin() * reach * 0.8);
                    let a = arrive;
                    ui.canvas.line(sx, sy, tx, ty, 0.6 + 1.6 * w.sqrt(), c(ORANGE).with_alpha((0.10 + 0.55 * w.sqrt()) * a));
                    ui.canvas.fill_circle(tx, ty, 2.5 + 4.0 * w.sqrt(), c(ORANGE).with_alpha(0.35 * a));
                    ui.canvas.line(sx, sy, lx, ly, 0.8, c(PINK).with_alpha(0.35 * a));
                    let label = format!("{}  {:.0}%", seen(&self.tokens[k].text), w * 100.0);
                    let lw = ui.text_width(&label, 10.5, Font::Mono) + 10.0;
                    let tag = Rect::new(lx, ly - 8.0, lw, 16.0);
                    ui.canvas.fill_round_rect(tag, 3.0, c(PINK).with_alpha((0.22 + 0.5 * w.sqrt()) * a));
                    ui.canvas.stroke_round_rect(tag, 3.0, 1.0, c(PINK).with_alpha(0.8 * a));
                    ui.label(tag.pad(5.0, 0.0, 2.0, 0.0), &label, 10.5, Font::Mono, c(INK).with_alpha(a));
                }
            }
        }
        let size = depth.sqrt().clamp(0.6, 1.6);
        for i in 0..36 {
            let a = i as f32 / 36.0 * std::f32::consts::TAU + time * 0.15;
            let len = (22.0 + 14.0 * ((i * 37 % 11) as f32 / 11.0) + 4.0 * (time * 2.0 + i as f32).sin()) * size;
            ui.canvas.line(sx + a.cos() * 14.0 * size, sy + a.sin() * 14.0 * size, sx + a.cos() * len, sy + a.sin() * len, 0.7, c(TEAL).with_alpha(0.5));
        }
        let pulse = (1.0 + 0.08 * (time * 4.0).sin()) * size;
        ui.canvas.fill_circle(sx, sy, 26.0 * pulse, c(TEAL).with_alpha(0.05));
        ui.canvas.fill_circle(sx, sy, 17.0 * pulse, c(TEAL).with_alpha(0.12));
        ui.canvas.stroke_circle(sx, sy, 13.0 * pulse, 1.5, c(TEAL).with_alpha(0.9));
        ui.canvas.fill_circle(sx, sy, 5.5 * size, c(PINK));
        ui.label_center(Rect::new(sx - 140.0, sy - 50.0, 280.0, 22.0), tk.text.trim(), 16.0, Font::Mono, c(ORANGE).mix(Color::WHITE, 0.2).with_alpha(0.4 + 0.6 * arrive));
        let sub = if tk.prompt { tr("reading the prompt") } else { trf("{}% sure · token {}", &[&format!("{:.0}", tk.p * 100.0), &self.shown]) };
        ui.label_center(Rect::new(sx - 140.0, sy - 32.0, 280.0, 14.0), &sub, 9.5, Font::Mono, c(MUTED));
    }

    /// The answer so far, top left.
    pub(super) fn draw_answer(&mut self, ui: &mut Ui, r: Rect) {
        let end = self.head().map(|h| h + 1).unwrap_or(0);
        let answer: String = self.tokens[self.prompt_len.min(end)..end].iter().filter(|t| !t.special).map(|t| t.text.replace('↵', "\n")).collect();
        let box_r = Rect::new(r.x + 14.0, r.y + 12.0, (r.w * 0.34).min(440.0), 120.0);
        ui.canvas.fill_rect(Rect::new(box_r.x, box_r.y, 3.0, 40.0), c(ORANGE));
        let title = if self.tokens.is_empty() { tr("READY") } else if self.stream.is_some() && self.shown >= self.made() { trf("{} WRITING", &[&format!("{:02}", self.shown)]) } else { format!("{:02} / {:02}", self.shown, self.made()) };
        ui.label(Rect::new(box_r.x + 12.0, box_r.y, box_r.w, 20.0), &title, 14.0, Font::Mono, c(INK));
        if let Some(e) = &self.failure {
            ui.label(Rect::new(box_r.x + 12.0, box_r.y + 24.0, box_r.w, 15.0), &format!("⚠ {e}"), 11.0, Font::Mono, c(PINK));
            return;
        }
        let lines = ui.text.wrap(&answer, box_r.w - 14.0, 11.0, Font::Mono, ui.canvas.scale);
        let shown: Vec<&String> = lines.iter().rev().take(6).collect();
        for (i, l) in shown.iter().rev().enumerate() {
            ui.label(Rect::new(box_r.x + 12.0, box_r.y + 24.0 + i as f32 * 15.0, box_r.w, 15.0), l, 11.0, Font::Mono, c(MUTED).mix(c(INK), 0.5));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Text

impl LiveView {
    pub(super) fn draw_text(&mut self, ui: &mut Ui, r: Rect, controls: &[Rect]) {
        let area = r.pad(28.0, 70.0, 28.0, 16.0);
        let Some(h) = self.head() else { return };
        let end = h + 1;
        let size = 13.0;
        let lh = 26.0;
        // Lay out every token on stage as flowing text.
        let mut boxes: Vec<Rect> = Vec::with_capacity(end);
        let (mut x, mut y) = (0.0f32, 0.0f32);
        for tk in &self.tokens[..end] {
            let s = if tk.special { tk.text.trim().to_string() } else { tk.text.clone() };
            let font = Font::Mono;
            let w = ui.text_width(&s, if tk.special { 10.0 } else { size }, font).max(4.0) + if tk.special { 6.0 } else { 0.0 };
            if x + w > area.w && x > 0.0 {
                x = 0.0;
                y += lh;
            }
            boxes.push(Rect::new(x, y, w, lh - 6.0));
            x += w + if tk.special { 4.0 } else { 0.0 };
            if tk.text.contains('↵') {
                x = 0.0;
                y += lh;
            }
        }
        // Keep the newest token in view; scrolling reads back.
        let content = y + lh;
        let over = ui.hover(r) && !controls.iter().any(|c| c.contains(ui.input.mouse.0, ui.input.mouse.1));
        if over && ui.input.scroll.1 != 0.0 {
            self.follow = false;
            self.text_target -= ui.input.scroll.1;
        }
        if self.follow {
            self.text_target = boxes[h].y - area.h * 0.6;
        }
        self.text_target = self.text_target.clamp(0.0, (content - area.h).max(0.0));
        self.text_scroll += (self.text_target - self.text_scroll) * (1.0 - (-self.dt * 10.0).exp());
        let (ox, oy) = (area.x, area.y - self.text_scroll);
        let at = |b: &Rect| Rect::new(ox + b.x, oy + b.y, b.w, b.h);
        let look = self.tokens[h].look.as_deref();
        let arrive = self.arrival();
        let mut hovered = None;
        for (i, (tk, b)) in self.tokens[..end].iter().zip(&boxes).enumerate() {
            let b = at(b);
            if b.bottom() < r.y || b.y > r.bottom() {
                continue;
            }
            let w = look.and_then(|l| l.focus.get(i)).copied().unwrap_or(0.0);
            if self.links && w > 0.015 && i != h {
                ui.canvas.fill_round_rect(b.pad(-2.0, 0.0, -2.0, 0.0), 3.0, c(ORANGE).with_alpha((0.12 + 0.6 * w.sqrt()) * arrive));
            }
            let color = if tk.special {
                c(MUTED).with_alpha(0.6)
            } else if tk.prompt {
                c(INK).with_alpha(0.5)
            } else if tk.p < 0.3 {
                c(PINK)
            } else {
                c(INK).mix(c(TEAL), (1.0 - tk.p) * 0.6)
            };
            if tk.special {
                ui.canvas.stroke_round_rect(b, 3.0, 1.0, white(0.12));
                ui.label_center(b, tk.text.trim(), 10.0, Font::Mono, color);
            } else {
                ui.label(b, &tk.text.replace('↵', ""), size, Font::Mono, color);
            }
            if ui.hover(b) {
                hovered = Some(i);
            }
        }
        // The newest token, and arcs to what it looked at.
        let hb = at(&boxes[h]);
        if self.links {
            if let Some(look) = look {
                let mut order: Vec<usize> = (0..look.focus.len().min(h)).collect();
                order.sort_by(|a, b| look.focus[*b].total_cmp(&look.focus[*a]));
                let (sx, sy) = (hb.x + hb.w / 2.0, hb.y);
                for &k in order.iter().take(9) {
                    let w = look.focus[k];
                    if w < 0.015 {
                        continue;
                    }
                    let tb = at(&boxes[k]);
                    let (tx, ty) = (tb.x + tb.w / 2.0, tb.y);
                    let lift = 18.0 + ((sx - tx).abs() * 0.12 + (sy - ty).abs() * 0.3).min(90.0);
                    let (mx, my) = ((sx + tx) / 2.0, sy.min(ty) - lift);
                    let pts: Vec<(f32, f32)> = (0..=20)
                        .map(|j| {
                            let s = j as f32 / 20.0 * arrive;
                            let a = (1.0 - s) * (1.0 - s);
                            let b = 2.0 * (1.0 - s) * s;
                            let cc = s * s;
                            (a * sx + b * mx + cc * tx, a * sy + b * my + cc * ty)
                        })
                        .collect();
                    ui.canvas.polyline(&pts, 0.8 + 2.0 * w.sqrt(), c(ORANGE).with_alpha(0.25 + 0.6 * w.sqrt()));
                }
            }
        }
        let glow = 0.5 + 0.5 * arrive;
        ui.canvas.fill_round_rect(hb.pad(-4.0, -2.0, -4.0, -2.0), 4.0, c(TEAL).with_alpha(0.18 * glow));
        ui.canvas.stroke_round_rect(hb.pad(-4.0, -2.0, -4.0, -2.0), 4.0, 1.5, c(TEAL).with_alpha(0.9 * glow));
        let tk = &self.tokens[h];
        if !tk.prompt {
            ui.label(Rect::new(hb.x - 4.0, hb.bottom() + 2.0, 200.0, 12.0), &trf("{}% sure", &[&format!("{:.0}", tk.p * 100.0)]), 9.0, Font::Mono, c(TEAL));
        }
        if let Some(i) = hovered {
            let tk = &self.tokens[i];
            let mut s = format!("“{}”", tk.text.trim());
            if tk.prompt {
                s.push_str(&format!(" · {}", tr("in the prompt")));
            } else {
                let alts: Vec<String> = tk.alternatives.iter().skip(1).take(5).map(|(t, p)| format!("{} {:.0}%", t.trim(), p * 100.0)).collect();
                s.push_str(&format!(" · {}\n{}", trf("{}% sure · {} bits of doubt", &[&format!("{:.0}", tk.p * 100.0), &format!("{:.2}", tk.entropy)]), trf("also weighed: {}", &[&alts.join(", ")])));
            }
            if let Some(w) = look.and_then(|l| l.focus.get(i)) {
                s.push_str(&format!("\n{}", trf("the current token gives it {}% of its attention", &[&format!("{:.1}", w * 100.0)])));
            }
            ui.tip_here(s);
        }
        // Title.
        ui.canvas.fill_rect(Rect::new(r.x + 14.0, r.y + 12.0, 3.0, 40.0), c(ORANGE));
        ui.label(Rect::new(r.x + 26.0, r.y + 12.0, 400.0, 20.0), &trf("{} / {} TOKENS", &[&format!("{:02}", self.shown), &format!("{:02}", self.made())]), 14.0, Font::Mono, c(INK));
        ui.label(Rect::new(r.x + 26.0, r.y + 32.0, 600.0, 16.0), &tr("orange: where the current token looks · pink: tokens it was unsure of"), 10.0, Font::Mono, c(MUTED));
    }
}

// ---------------------------------------------------------------------------------------------
// Layers

impl LiveView {
    pub(super) fn draw_layers(&mut self, ui: &mut Ui, r: Rect, engine: &Engine) {
        let Some(h) = self.head() else { return };
        let tk = &self.tokens[h];
        ui.canvas.fill_rect(Rect::new(r.x + 14.0, r.y + 12.0, 3.0, 40.0), c(ORANGE));
        ui.label(Rect::new(r.x + 26.0, r.y + 12.0, 600.0, 20.0), &trf("“{}”  THROUGH {} LAYERS", &[&tk.text.trim(), &engine.model.layers()]), 14.0, Font::Mono, c(INK));
        let Some(look) = tk.look.as_deref() else {
            ui.label(Rect::new(r.x + 26.0, r.y + 32.0, 600.0, 16.0), &tr("the prompt is read in one pass; press play to follow the answer"), 10.0, Font::Mono, c(MUTED));
            return;
        };
        ui.label(Rect::new(r.x + 26.0, r.y + 32.0, 700.0, 16.0), &trf("{}% sure in the end · {} ms for this step", &[&format!("{:.0}", tk.p * 100.0), &format!("{:.0}", look.seconds * 1000.0)]), 10.0, Font::Mono, c(MUTED));
        let area = r.pad(20.0, 104.0, 20.0, 26.0);
        let layers = engine.model.layers();
        let rows = layers + 1;
        let rh = (area.h / rows as f32).min(24.0);
        let size = (rh * 0.62).clamp(7.0, 11.0);
        let text = rh >= 9.0;
        // Columns: layer · its guess · where it looked · head focus · stream size.
        let name_w = 44.0;
        let guess_w = (area.w * 0.2).clamp(120.0, 220.0);
        let norm_w = 90.0;
        let heads_w = (area.w * 0.18).clamp(80.0, 200.0);
        let look_w = area.w - name_w - guess_w - norm_w - heads_w - 30.0;
        let gx = area.x + name_w;
        let lx = gx + guess_w + 10.0;
        let hx = lx + look_w + 10.0;
        let nx = hx + heads_w + 10.0;
        for (x, label) in [(area.x, mark("LAYER")), (gx, mark("WOULD SAY")), (lx, mark("LOOKS AT")), (hx, if engine.model.experts > 0 { mark("EXPERTS") } else { mark("HEADS") }), (nx, mark("STREAM"))] {
            ui.label(Rect::new(x, area.y - 20.0, 160.0, 14.0), &tr(label), 9.0, Font::Bold, c(MUTED));
        }
        let top_norm = look.norms.iter().cloned().fold(1e-9, f32::max);
        let arrive = self.arrival();
        let mouse = ui.input.mouse;
        for state in 0..rows {
            let y = area.y + state as f32 * rh;
            let row = Rect::new(area.x, y, area.w, rh);
            if state % 2 == 1 {
                ui.canvas.fill_rect(row, white(0.02));
            }
            let hover = row.contains(mouse.0, mouse.1);
            if hover {
                ui.canvas.fill_rect(row, white(0.05));
            }
            let name = if state == 0 { tr("embed") } else { format!("L{}", state - 1) };
            if text {
                ui.label(Rect::new(area.x, y, name_w, rh), &name, size, Font::Mono, c(MUTED));
            }
            // Its guess.
            if let Some((_, g, p)) = look.lens.iter().find(|(i, _, _)| *i == state) {
                let bar = Rect::new(gx, y + rh * 0.15, guess_w * p * arrive, rh * 0.7);
                ui.canvas.fill_round_rect(bar, 2.0, c(BLUE).with_alpha(0.35));
                if text {
                    ui.label(Rect::new(gx + 4.0, y, guess_w - 44.0, rh), g.trim(), size, Font::Mono, if g.trim() == tk.text.trim() { c(TEAL) } else { c(INK) });
                    ui.label_right(Rect::new(gx, y, guess_w - 4.0, rh), &format!("{:.0}%", p * 100.0), size * 0.9, Font::Mono, c(MUTED));
                }
            } else if text && state > 0 {
                ui.label(Rect::new(gx + 4.0, y, guess_w, rh), "·", size, Font::Mono, c(MUTED).with_alpha(0.4));
            }
            if state == 0 {
                continue;
            }
            let layer = state - 1;
            // Where it looked.
            if let Some((_, top)) = look.layer_top.iter().find(|(l, _)| *l == layer) {
                let mut x = lx;
                for &(pos, w) in top {
                    if w < 0.02 || pos >= self.tokens.len() {
                        continue;
                    }
                    let label = if text { format!("{} {:.0}", self.tokens[pos].text.trim(), w * 100.0) } else { String::new() };
                    let cw = if text { ui.text_width(&label, size, Font::Mono) + 10.0 } else { (look_w / 4.0) * w.sqrt() };
                    if x + cw > lx + look_w {
                        break;
                    }
                    let chip = Rect::new(x, y + rh * 0.1, cw, rh * 0.8);
                    ui.canvas.fill_round_rect(chip, 3.0, c(ORANGE).with_alpha((0.12 + 0.75 * w.sqrt()) * arrive));
                    if text {
                        ui.label_center(chip, &label, size, Font::Mono, c(INK));
                    }
                    x += cw + 4.0;
                }
            } else if text {
                ui.label(Rect::new(lx, y, look_w, rh), &tr("no attention in this layer"), size * 0.9, Font::Mono, c(MUTED).with_alpha(0.5));
            }
            // Heads (or experts).
            if engine.model.experts > 0 {
                if let Some((_, chosen)) = look.experts.iter().find(|(l, _)| *l == layer) {
                    let e = engine.model.experts as f32;
                    ui.canvas.fill_rect(Rect::new(hx, y + rh * 0.45, heads_w, 1.0), white(0.08));
                    for &(ex, w) in chosen {
                        let px = hx + ex as f32 / e * heads_w;
                        ui.canvas.fill_rect(Rect::new(px, y + rh * 0.1, (heads_w / e).max(2.0), rh * 0.8), c(GOLD).with_alpha(0.3 + 0.7 * w.sqrt()));
                    }
                }
            } else if let Some((_, sharp)) = look.heads.iter().find(|(l, _)| *l == layer) {
                let cw = heads_w / sharp.len().max(1) as f32;
                for (k, &v) in sharp.iter().enumerate() {
                    ui.canvas.fill_rect(Rect::new(hx + k as f32 * cw, y + rh * 0.1, (cw - 1.0).max(1.0), rh * 0.8), c(BLUE).mix(c(PINK), v).with_alpha(0.15 + 0.85 * v));
                }
            }
            // Stream size.
            if let Some(&n) = look.norms.get(state) {
                let w = (n / top_norm).sqrt() * norm_w;
                ui.canvas.fill_round_rect(Rect::new(nx, y + rh * 0.25, w, rh * 0.5), 2.0, c(ACCENTS[layer % 6]).with_alpha(0.75));
            }
            if hover {
                let mut s = trf("layer {}", &[&layer]);
                if let Some((_, g, p)) = look.lens.iter().find(|(i, _, _)| *i == state) {
                    s.push_str(&format!("\n{}", trf("would say “{}” ({}%)", &[&g.trim(), &format!("{:.0}", p * 100.0)])));
                }
                if let Some((_, top)) = look.layer_top.iter().find(|(l, _)| *l == layer) {
                    let parts: Vec<String> = top.iter().filter(|(p, _)| *p < self.tokens.len()).map(|&(p, w)| format!("“{}” {:.0}%", self.tokens[p].text.trim(), w * 100.0)).collect();
                    s.push_str(&format!("\n{}", trf("looks at {}", &[&parts.join(", ")])));
                }
                if let Some(&n) = look.norms.get(state) {
                    s.push_str(&format!("\n{}", trf("stream size {}", &[&format!("{n:.1}")])));
                }
                ui.state.tooltip = Some((s, mouse));
            }
        }
    }
}


/// A token as it can be seen: one made only of spaces or a line break shows their signs.
fn seen(text: &str) -> String {
    let t = text.trim();
    if t.is_empty() { text.replace(' ', "␣").replace('\n', "↵").replace('\t', "⇥") } else { t.to_string() }
}
