//! The Math view's "Live lab" and "Variants" tabs (round two): what-if sliders that re-run the
//! sampler, the norm and the model live; a real AdamW descent on the unembedding with before →
//! after and a morphing heatmap scrubbed by the shared clock; a recording of every walked token
//! that can be replayed and exported as an animated GIF; a guided story through one block with
//! the residual stream drawn as vectors; probe statistics (bootstrap CI, permutation test); the
//! cards for block variants and model families; and a read-only code view for any formula.
//! A child module of `math`, so it reads the view's own state.

use std::sync::Arc;

use modeldive_engine::math::{self, blocks, live, whole};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::math_tex;
use super::MathView;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

pub const SUBS: [&str; 5] = [mark("What if"), mark("Training"), mark("Record"), mark("Story"), mark("Weights & LoRA")];

#[derive(Default)]
pub struct Lab {
    pub sub: usize,
    pub temperature: f32,
    pub top_k: f32,
    /// log₁₀ ε of the block's first norm.
    pub log_eps: f32,
    /// α of a nudge along one residual direction (steering), propagated to the output.
    pub nudge: f32,
    pub unit: f32,
    sample_key: Option<(usize, u32, u32)>,
    sample: Vec<f64>,
    steer_job: Option<Job<whole::Steer>>,
    steer_key: Option<(i32, usize, usize)>,
    steer: Option<whole::Steer>,
    descent_job: Option<Job<Arc<live::Descent>>>,
    descent_for: Option<usize>,
    pub step: f32,
    pub rec: live::Recording,
    rec_last: Option<usize>,
    pub scrub: f32,
    pub story: usize,
    story_at: f64,
    pub story_play: bool,
    /// The weight what-if: matrix index in the block, row, column, δ.
    pub w_which: usize,
    pub w_row: f32,
    pub w_col: f32,
    pub w_delta: f32,
    w_job: Option<Job<live::WeightNudge>>,
    w_key: Option<(usize, usize, usize, usize, i32, usize)>,
    w_result: Option<live::WeightNudge>,
    /// The LoRA lab: rank, α, rsLoRA.
    pub lora_rank: f32,
    pub lora_alpha: f32,
    pub lora_rs: bool,
    lora_job: Option<Job<Arc<live::LoraLab>>>,
    lora: Option<Arc<live::LoraLab>>,
    pub lora_step: f32,
    /// The formula whose code is open (path, function).
    pub code: Option<String>,
    pub status: Option<String>,
}

impl Lab {
    pub fn new() -> Lab {
        Lab { temperature: 1.0, top_k: 0.0, log_eps: -6.0, nudge: 0.0, w_which: 2, w_delta: 0.5, lora_rank: 4.0, lora_alpha: 8.0, ..Default::default() }
    }
}

fn mono(ui: &mut Ui, r: Rect, s: &str, c: modeldive_ui::canvas::Color) {
    ui.label(r, s, 11.0, Font::Mono, c);
}

/// A labelled slider row; returns true on change.
fn slider(ui: &mut Ui, key: &str, r: Rect, label: &str, v: &mut f32, lo: f32, hi: f32, shown: &str) -> bool {
    let t = ui.theme.clone();
    ui.label(Rect::new(r.x, r.y, 120.0, 20.0), label, 12.0, Font::Regular, t.ink2);
    let ch = ui.slider(modeldive_ui::id(key), Rect::new(r.x + 124.0, r.y, r.w - 124.0 - 84.0, 20.0), v, lo, hi);
    ui.label_right(Rect::new(r.right() - 80.0, r.y, 80.0, 20.0), shown, 11.5, Font::Mono, t.ink);
    ch
}

/// Read-only source around `fn name` of a `path Type::name` reference (from this checkout).
pub fn code_lines(reference: &str) -> Option<(String, usize, Vec<String>)> {
    let mut parts = reference.split_whitespace();
    let path = parts.next()?;
    let func = parts.next().and_then(|f| f.rsplit("::").next()).map(|s| s.trim_end_matches(')').trim_start_matches('(').to_string());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join(path)).ok()?;
    let lines: Vec<&str> = text.lines().collect();
    let at = func.as_ref().and_then(|f| lines.iter().position(|l| l.contains(&format!("fn {f}")))).unwrap_or(0);
    let from = at.saturating_sub(2);
    Some((path.to_string(), at + 1, lines[from..(from + 40).min(lines.len())].iter().map(|s| s.to_string()).collect()))
}

impl MathView {
    pub(super) fn draw_code(&mut self, ui: &mut Ui, r: Rect) -> bool {
        let Some(reference) = self.lab.code.clone() else { return false };
        let t = ui.theme.clone();
        ui.card(r);
        let r = r.inset(14.0);
        let close = tr("Close");
        let bw = ui.button_width(&close);
        if ui.button(Rect::new(r.right() - bw, r.y, bw, 26.0), &close, ButtonKind::Ghost) {
            self.lab.code = None;
        }
        match code_lines(&reference) {
            Some((path, line, lines)) => {
                ui.label(Rect::new(r.x, r.y + 4.0, r.w - bw, 18.0), &format!("{path}:{line}  ({})", tr("read only")), 12.0, Font::Mono, t.ink);
                let mut y = r.y + 34.0;
                let first = line.saturating_sub(2).max(1);
                for (i, l) in lines.iter().enumerate() {
                    if y > r.bottom() - 14.0 {
                        break;
                    }
                    let n = first + i;
                    if n == line {
                        ui.canvas.fill_rect(Rect::new(r.x, y - 1.0, r.w, 16.0), t.selection);
                    }
                    mono(ui, Rect::new(r.x, y, 44.0, 15.0), &format!("{n:>4}"), t.muted);
                    mono(ui, Rect::new(r.x + 48.0, y, r.w - 48.0, 15.0), l, t.ink2);
                    y += 16.0;
                }
            }
            None => {
                ui.label(Rect::new(r.x, r.y + 4.0, r.w, 18.0), &reference, 12.0, Font::Mono, t.ink);
                ui.label(Rect::new(r.x, r.y + 30.0, r.w, 18.0), &tr("The source is not next to this build"), 12.0, Font::Regular, t.muted);
            }
        }
        true
    }

    /// Record every walked token (clock = token) the first time its pack arrives.
    pub(super) fn record_pack(&mut self) {
        let Some(p) = self.pack.clone() else { return };
        let Some(w) = p.walk.as_ref() else { return };
        let key = Arc::as_ptr(&p) as usize;
        if self.lab.rec_last == Some(key) {
            return;
        }
        self.lab.rec_last = Some(key);
        let mut vals = Vec::new();
        for id in ["input", "attn_out", "ff_out", "output"] {
            if let Some(s) = w.stage(id) {
                vals.push((id.to_string(), s.row.iter().take(256).copied().collect()));
            }
        }
        let n = w.tokens;
        if w.probs.len() >= n * n {
            vals.push(("attention".into(), w.probs[w.token * n..(w.token + 1) * n].to_vec()));
        }
        self.lab.rec.frames.retain(|f| f.clock != w.token);
        self.lab.rec.push(w.token, vals);
        self.lab.rec.frames.sort_by_key(|f| f.clock);
    }

    pub(super) fn draw_lab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let (bar, rest) = r.take_top(38.0);
        if let Some(i) = crate::components::segmented(ui, Rect::new(bar.x, bar.y, 420.0f32.min(bar.w), 28.0), &SUBS, self.lab.sub) {
            self.lab.sub = i;
        }
        let Some(pack) = self.pack.clone() else {
            if let Some(j) = self.job.as_mut() {
                let (k, m) = j.progress.get();
                return crate::views::working(ui, rest, &m, k);
            }
            return crate::views::empty(ui, rest, &tr("Nothing to step through yet"), &tr("Open a text model to step through its maths"));
        };
        self.record_pack();
        let rest = rest.pad(0.0, 4.0, 0.0, 0.0);
        match self.lab.sub {
            0 => self.draw_whatif(ui, ctx, rest, &pack),
            1 => self.draw_training(ui, ctx, rest, &pack),
            2 => self.draw_record(ui, ctx, rest, &pack),
            3 => self.draw_story(ui, ctx, rest, &pack),
            _ => self.draw_weights(ui, ctx, rest, &pack),
        }
        if let Some(s) = &self.lab.status {
            ui.label(Rect::new(r.x, r.bottom() - 16.0, r.w, 16.0), s, 11.0, Font::Regular, t.muted);
        }
    }

    fn draw_whatif(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pack: &super::Pack) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let cols = r.columns(2, 16.0);
        let (a, b) = (cols[0], cols[1]);
        ui.card(a);
        let a = a.inset(16.0);
        let mut y = a.y;
        ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("Sampling: change T and top-k"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let tshow = format!("{:.2}", self.lab.temperature);
        slider(ui, "lab-T", Rect::new(a.x, y, a.w, 20.0), &tr("Temperature"), &mut self.lab.temperature, 0.05, 2.5, &tshow);
        y += 28.0;
        let kshow = if self.lab.top_k < 1.0 { tr("all") } else { format!("{}", self.lab.top_k as usize) };
        slider(ui, "lab-k", Rect::new(a.x, y, a.w, 20.0), &tr("Top-k"), &mut self.lab.top_k, 0.0, 40.0, &kshow);
        y += 30.0;
        let k = self.lab.top_k as usize;
        let key = (Arc::as_ptr(self.pack.as_ref().unwrap()) as usize, self.lab.temperature.to_bits(), k as u32);
        if self.lab.sample_key != Some(key) && !pack.logits.is_empty() {
            self.lab.sample = live::what_if_sample(&pack.logits, self.lab.temperature, k);
            self.lab.sample_key = Some(key);
        }
        let base = live::what_if_sample(&pack.logits, 1.0, 0);
        let tex = format!("p_i = \\frac{{e^{{z_i/{:.2}}}}}{{\\sum_{{j \\in \\mathrm{{top}}_{{{}}}}} e^{{z_j/{:.2}}}}}", self.lab.temperature, if k == 0 { "V".to_string() } else { k.to_string() }, self.lab.temperature);
        let mut hits = Vec::new();
        let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(a.x, y, a.w, 44.0), 15.0, &st, 1.0, &mut hits);
        y += bx.a + bx.d + 12.0;
        let entropy = |p: &[f64]| -p.iter().filter(|v| **v > 0.0).map(|v| v * v.ln()).sum::<f64>();
        mono(ui, Rect::new(a.x, y, a.w, 16.0), &format!("H {:.3} → {:.3} nats", entropy(&base), entropy(&self.lab.sample)), t.ink2);
        y += 22.0;
        let bar_w = a.w - 150.0;
        for (i, name) in pack.names.iter().take(((a.bottom() - y) / 20.0).max(0.0) as usize) {
            let (p0, p1) = (base[*i], self.lab.sample[*i]);
            ui.label(Rect::new(a.x, y, 90.0, 16.0), &name.replace('\n', "⏎"), 11.0, Font::Mono, t.ink);
            ui.canvas.fill_rect(Rect::new(a.x + 94.0, y + 3.0, bar_w * p0 as f32, 5.0), t.muted.with_alpha(0.5));
            ui.canvas.fill_rect(Rect::new(a.x + 94.0, y + 9.0, bar_w * p1 as f32, 5.0), t.series);
            mono(ui, Rect::new(a.right() - 52.0, y, 52.0, 16.0), &format!("{:.3}", p1), t.ink2);
            y += 20.0;
        }
        // Right: ε of the norm, and a nudge propagated through the model.
        ui.card(b);
        let b = b.inset(16.0);
        let mut y = b.y;
        let w = pack.walk.as_ref();
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("The norm's ε"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let eshow = super::small(10f64.powf(self.lab.log_eps as f64));
        slider(ui, "lab-eps", Rect::new(b.x, y, b.w, 20.0), "ε", &mut self.lab.log_eps, -12.0, 1.0, &eshow);
        y += 28.0;
        // The block's own norm rerun with the new ε (exact for LayerNorm and RMSNorm, γ and β kept).
        let block_norm = w.and_then(|wk| ctx.model.as_mut().and_then(|m| m.engine()).and_then(|e| e.model.blocks.get(wk.layer).and_then(|b| b.attn_norm.clone())));
        if let (Some(inp), Some(nrm), Some(bn)) = (w.and_then(|w| w.stage("input")), w.and_then(|w| w.stage("attn_norm")), block_norm) {
            let layer_norm = bn.kind == modeldive_engine::ops::NormKind::Layer;
            let n = inp.row.len().max(1) as f64;
            let mu = if layer_norm { inp.row.iter().map(|v| *v as f64).sum::<f64>() / n } else { 0.0 };
            let var = inp.row.iter().map(|v| (*v as f64 - mu).powi(2)).sum::<f64>() / n;
            let eps = 10f64.powf(self.lab.log_eps as f64);
            let new_row = live::norm_with_eps(&bn, &inp.row, eps as f32);
            let tex = if layer_norm {
                format!("\\hat x = \\frac{{x - {}}}{{\\sqrt{{{} + {}}}}} \\odot \\gamma + \\beta", math::num(mu), math::num(var), math::num(eps))
            } else {
                format!("\\hat x = \\frac{{x}}{{\\sqrt{{{} + {}}}}} \\odot \\gamma", math::num(var), math::num(eps))
            };
            let mut hits = Vec::new();
            let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(b.x, y, b.w, 40.0), 14.0, &st, 1.0, &mut hits);
            y += bx.a + bx.d + 8.0;
            let dmax = new_row.iter().zip(&nrm.row).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            y += ui.paragraph(Rect::new(b.x, y, b.w, 34.0), &trf("The model uses ε = {}. With yours the largest value moves by {}: the first row is the model's, the second is yours.", &[&super::small(bn.eps as f64), &super::small(dmax as f64)]), 11.0, Font::Regular, t.ink2) + 6.0;
            let k = new_row.len().min(64);
            let sc = nrm.row.iter().take(k).chain(new_row.iter().take(k)).fold(1e-6f32, |a, v| a.max(v.abs()));
            let cw = b.w / k.max(1) as f32;
            for j in 0..k {
                ui.canvas.fill_rect(Rect::new(b.x + j as f32 * cw, y, cw - 0.5, 8.0), t.diverging(nrm.row[j] / sc));
                ui.canvas.fill_rect(Rect::new(b.x + j as f32 * cw, y + 10.0, cw - 0.5, 8.0), t.diverging(new_row[j] / sc));
            }
            y += 30.0;
        }
        ui.divider_h(b.x, b.right(), y);
        y += 12.0;
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("Nudge the residual stream, follow it to the output"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let d = pack.h_final.len().max(1);
        let ushow = format!("{}", self.lab.unit as usize);
        slider(ui, "lab-unit", Rect::new(b.x, y, b.w, 20.0), &tr("Which number of the state"), &mut self.lab.unit, 0.0, (d - 1) as f32, &ushow);
        y += 28.0;
        let nshow = format!("{:+.1}", self.lab.nudge);
        slider(ui, "lab-nudge", Rect::new(b.x, y, b.w, 20.0), "α", &mut self.lab.nudge, -8.0, 8.0, &nshow);
        y += 30.0;
        let layer = w.map(|w| w.layer).unwrap_or(0);
        let skey = ((self.lab.nudge * 10.0).round() as i32, self.lab.unit as usize, layer);
        let pressed = !ui.input.down;
        if self.lab.steer_key != Some(skey) && pressed && self.lab.steer_job.as_ref().is_none_or(|j| j.result.is_some()) {
            if let Some(e) = ctx.model.as_mut().and_then(|m| m.engine()) {
                self.lab.steer_key = Some(skey);
                let ids = pack.ids.clone();
                let (alpha, unit) = (skey.0 as f32 / 10.0, skey.1);
                self.lab.steer_job = Some(Job::spawn_model(move |_| {
                    let mut dir = vec![0f32; e.model.hidden];
                    let last = dir.len() - 1;
                    dir[unit.min(last)] = 1.0;
                    whole::steer(&e.model, &ids, layer, &dir, alpha).map_err(|x| x.to_string())
                }));
            }
        }
        if let Some(Some(Ok(s))) = self.lab.steer_job.as_mut().map(|j| j.done().cloned()) {
            self.lab.steer = Some(s);
        }
        if let Some(s) = &self.lab.steer {
            let tex = format!("h^{{({})}} \\leftarrow h + {:.1}\\,e_{{{}}}", s.layer, s.alpha, self.lab.unit as usize);
            let mut hits = Vec::new();
            let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(b.x, y, b.w, 30.0), 14.0, &st, 1.0, &mut hits);
            y += bx.a + bx.d + 8.0;
            if s.alpha == 0.0 {
                y += ui.paragraph(Rect::new(b.x, y, b.w, 34.0), &tr("Move α away from 0 to push the state and see which next words gain or lose."), 11.5, Font::Regular, t.muted) + 6.0;
            } else {
            y += ui.paragraph(Rect::new(b.x, y, b.w, 34.0), &trf("The push has size {} at layer {} and {} at the end; the chances move by {} nats (KL).", &[&format!("{:.2}", s.delta_at), &s.layer, &format!("{:.2}", s.delta_last), &format!("{:.4}", s.kl)]), 11.0, Font::Regular, t.ink2) + 6.0;
            ui.label(Rect::new(b.x, y, b.w, 16.0), &tr("Old → new next-token probabilities"), 11.0, Font::Medium, t.muted);
            y += 20.0;
            for (tok, p0, p1) in s.moved.iter().take(6) {
                let name = pack.names.iter().find(|(i, _)| i == tok).map(|(_, n)| n.clone()).unwrap_or_else(|| ctx.model.as_mut().and_then(|m| m.engine()).map(|e| e.tokenizer.decode(&[*tok as u32], false)).unwrap_or_else(|| format!("#{tok}")));
                let name = if name == " " { "␣".to_string() } else { name };
                mono(ui, Rect::new(b.x, y, b.w, 16.0), &format!("{:<12} {:.4} → {:.4}", name.replace('\n', "⏎"), p0, p1), if p1 > p0 { t.good } else { t.critical });
                y += 18.0;
            }
            }
        }
        if let Some(wk) = w {
            y += 8.0;
            if y < b.bottom() - 40.0 && !wk.quant.is_empty() {
                ui.label(Rect::new(b.x, y, b.w, 16.0), &tr("Quantisation, old → new"), 11.0, Font::Medium, t.muted);
                y += 20.0;
                for (q, rel, dw) in &wk.quant {
                    if y > b.bottom() - 16.0 {
                        break;
                    }
                    ui.label(Rect::new(b.x, y, b.w, 16.0), &trf("{}: this layer's answer moves by {}%, one weight by at most {}", &[&crate::lang::tr_dyn(q), &format!("{:.2}", rel * 100.0), &super::small(*dw as f64)]), 11.0, Font::Regular, t.ink2);
                    y += 18.0;
                }
            }
        }
    }

    fn draw_training(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pack: &super::Pack) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let key = Arc::as_ptr(self.pack.as_ref().unwrap()) as usize;
        if self.lab.descent_for != Some(key) {
            if let Some(e) = ctx.model.as_mut().and_then(|m| m.engine()) {
                self.lab.descent_for = Some(key);
                let (h, l, target) = (pack.h_final.clone(), pack.logits.clone(), pack.target);
                self.lab.descent_job = Some(Job::spawn_model(move |_| {
                    let cfg = modeldive_engine::train::optim::Config { lr: 2e-2, weight_decay: 0.01, ..Default::default() };
                    Ok(Arc::new(live::unembed_descent(&e.model, &h, &l, target, &cfg, 40, 32)))
                }));
            }
        }
        let d = match self.lab.descent_job.as_mut().map(|j| j.done().cloned()) {
            Some(Some(Ok(d))) => d,
            Some(Some(Err(e))) => return crate::views::error(ui, r, &e),
            _ => return crate::views::working(ui, r, &tr("Training the unembedding rows"), 0.3),
        };
        let n = d.frames.len();
        let cols = r.columns(2, 16.0);
        let (a, b) = (cols[0], cols[1]);
        ui.card(a);
        let a = a.inset(16.0);
        let mut y = a.y;
        ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("AdamW on W_U, step by step"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let sshow = format!("{}", self.lab.step as usize + 1);
        if slider(ui, "lab-step", Rect::new(a.x, y, a.w, 20.0), &tr("Step"), &mut self.lab.step, 0.0, (n - 1) as f32, &sshow) {
            ctx.ws.tick("math", None, Some(self.lab.step as usize), false);
        }
        // Follow a step clock set elsewhere (a Train job).
        if ctx.ws.clock.source != "math" {
            if let Some(s) = ctx.ws.clock.step {
                self.lab.step = (s.min(n - 1)) as f32;
            }
        }
        y += 30.0;
        let s = self.lab.step as usize;
        let f = d.frames[s.min(n - 1)];
        let tex = format!(
            "m_{{{t}}} = {m},\\ v_{{{t}}} = {v},\\ \\hat m = m/{bc1},\\ \\hat v = v/{bc2},\\ w: {b} \\to {a}",
            t = f.t,
            m = math::num(f.m as f64),
            v = math::num(f.v as f64),
            bc1 = math::num(f.bc1 as f64),
            bc2 = math::num(f.bc2 as f64),
            b = math::num(f.before as f64),
            a = math::num(f.after as f64)
        );
        let mut hits = Vec::new();
        let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(a.x, y, a.w, 40.0), 14.0, &st, 1.0, &mut hits);
        y += bx.a + bx.d + 8.0;
        mono(ui, Rect::new(a.x, y, a.w, 16.0), &trf("g {} · effective step η/(1−β₁ᵗ) {} · engine {} · max |ours − engine| {}", &[&math::num(f.g as f64), &math::num(f.step_size as f64), &math::num(f.engine as f64), &format!("{:.0e}", d.max_err.max(1e-12))]), t.ink2);
        y += 26.0;
        // Loss curve with the current step.
        let ch = Rect::new(a.x, y, a.w, (a.bottom() - y - 10.0).max(60.0));
        ui.canvas.fill_round_rect(ch, 6.0, t.wash);
        let (lo, hi) = d.loss.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
        let span = (hi - lo).max(1e-12);
        let pts: Vec<(f32, f32)> = d.loss.iter().enumerate().map(|(i, v)| (ch.x + 8.0 + (ch.w - 16.0) * i as f32 / (n.max(2) - 1) as f32, ch.bottom() - 8.0 - (ch.h - 16.0) * ((v - lo) / span) as f32)).collect();
        ui.canvas.polyline(&pts, 2.0, t.series);
        if let Some(p) = pts.get(s) {
            ui.canvas.fill_circle(p.0, p.1, 4.0, t.series_strong);
        }
        mono(ui, Rect::new(ch.x + 10.0, ch.y + 6.0, ch.w, 16.0), &format!("−log p(y): {:.3} → {:.3}", d.loss[0], d.loss[s.min(n - 1)]), t.ink2);
        // Morphing heatmap: rows × first columns, before | now | Δ.
        ui.card(b);
        let b = b.inset(16.0);
        let mut y = b.y;
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("Weights before → after, and the change"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let (w0, wn) = (&d.hist[0], &d.hist[(s + 1).min(d.hist.len() - 1)]);
        let amax = w0.iter().chain(wn.iter()).fold(1e-12f32, |m, v| m.max(v.abs()));
        let dmax = w0.iter().zip(wn).fold(1e-12f32, |m, (a, b)| m.max((b - a).abs()));
        let rows = d.rows.len();
        let cell = ((b.w - 20.0) / (3.0 * d.width as f32 + 2.0)).min(14.0);
        for (k, (name, getv, scale)) in [(tr("before"), 0, amax), (tr("now"), 1, amax), ("Δ".to_string(), 2, dmax)].into_iter().enumerate() {
            let x0 = b.x + k as f32 * (cell * d.width as f32 + cell);
            ui.label(Rect::new(x0, y, 100.0, 16.0), &name, 11.0, Font::Medium, t.muted);
            for rr in 0..rows {
                for c in 0..d.width {
                    let i = rr * d.width + c;
                    let v = match getv {
                        0 => w0[i],
                        1 => wn[i],
                        _ => wn[i] - w0[i],
                    };
                    ui.canvas.fill_rect(Rect::new(x0 + c as f32 * cell, y + 20.0 + rr as f32 * cell * 1.6, cell - 1.0, cell * 1.6 - 1.0), t.diverging(v / scale));
                }
            }
        }
        y += 30.0 + rows as f32 * cell * 1.6;
        for (k, r) in d.rows.iter().enumerate() {
            let name = pack.names.iter().find(|(i, _)| i == r).map(|(_, n)| n.clone()).unwrap_or_else(|| format!("#{r}"));
            mono(ui, Rect::new(b.x, y, b.w, 16.0), &format!("row {k}: W_U[{r}] \"{}\"{}", name.replace('\n', "⏎"), if k == 0 { tr(" (target)") } else { String::new() }), t.ink2);
            y += 18.0;
        }
        y += 8.0;
        let gif = tr("Export GIF");
        let bw = ui.button_width(&gif);
        if ui.button(Rect::new(b.x, y, bw, 26.0), &gif, ButtonKind::Normal) {
            let mut rec = live::Recording::default();
            for (i, h) in d.hist.iter().enumerate() {
                rec.push(i, vec![("w".into(), h.clone())]);
            }
            self.lab.status = Some(save_gif(&rec, "w", d.width, "training"));
        }
    }

    fn draw_record(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pack: &super::Pack) {
        let t = ui.theme.clone();
        let n = self.lab.rec.frames.len();
        ui.card(r);
        let r = r.inset(16.0);
        let mut y = r.y;
        ui.label(Rect::new(r.x, y, r.w, 18.0), &trf("{} tokens recorded at this layer; scrub to replay (drives the shared clock)", &[&n]), 13.0, Font::Bold, t.ink);
        y += 28.0;
        if n == 0 {
            return;
        }
        let mut sc = self.lab.scrub.min((n - 1) as f32);
        let f = &self.lab.rec.frames[sc as usize];
        let show = format!("t = {}", f.clock);
        if slider(ui, "lab-scrub", Rect::new(r.x, y, r.w, 20.0), &tr("Replay"), &mut sc, 0.0, (n - 1) as f32, &show) {
            let clock = self.lab.rec.frames[sc as usize].clock;
            ctx.ws.tick("math", Some(clock), None, false);
            self.token = Some(clock);
        }
        self.lab.scrub = sc;
        y += 30.0;
        let f = self.lab.rec.frames[sc as usize].clone();
        let prev = if sc as usize > 0 { Some(self.lab.rec.frames[sc as usize - 1].clock) } else { None };
        for (name, v) in &f.values {
            if y > r.bottom() - 60.0 {
                break;
            }
            let amax = v.iter().fold(1e-12f32, |m, x| m.max(x.abs()));
            let tok = pack.tokens.get(f.clock).cloned().unwrap_or_default();
            mono(ui, Rect::new(r.x, y, r.w, 16.0), &format!("{name} @ \"{}\"  max |·| {:.3}", tok.replace('\n', "⏎"), amax), t.ink2);
            y += 18.0;
            let cw = (r.w / v.len().max(1) as f32).max(1.0);
            for (i, x) in v.iter().enumerate() {
                ui.canvas.fill_rect(Rect::new(r.x + i as f32 * cw, y, cw, 14.0), t.diverging(x / amax));
            }
            y += 18.0;
            if let Some(dl) = prev.and_then(|p| self.lab.rec.delta(p, f.clock, name)) {
                let dmax = dl.iter().fold(1e-12f32, |m, x| m.max(x.abs()));
                for (i, x) in dl.iter().enumerate() {
                    ui.canvas.fill_rect(Rect::new(r.x + i as f32 * cw, y, cw, 6.0), t.diverging(x / dmax));
                }
                y += 10.0;
            }
            y += 8.0;
        }
        let gif = tr("Export GIF");
        let bw = ui.button_width(&gif);
        if ui.button(Rect::new(r.x, r.bottom() - 26.0, bw, 26.0), &gif, ButtonKind::Normal) {
            self.lab.status = Some(save_gif(&self.lab.rec, "output", 16, "residual"));
        }
        // Probe statistics on the layer output norms over tokens.
        let x: Vec<f64> = pack.norms.iter().map(|v| *v as f64).collect();
        if x.len() >= 4 {
            let (m, lo, hi) = live::bootstrap_ci(&x, 0.95, 1000, 7);
            let half = x.len() / 2;
            let p = live::permutation_test(&x[..half], &x[half..], 999, 7);
            mono(ui, Rect::new(r.x + bw + 16.0, r.bottom() - 22.0, r.w - bw - 16.0, 16.0), &trf("‖h‖ mean {} (95% CI {} … {}, bootstrap) · early vs late tokens p = {} (permutation)", &[&format!("{m:.3}"), &format!("{lo:.3}"), &format!("{hi:.3}"), &format!("{p:.3}")]), t.ink2);
        }
    }

    fn draw_story(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pack: &super::Pack) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let Some(w) = pack.walk.as_ref() else {
            return crate::views::error(ui, r, pack.walk_error.as_deref().unwrap_or(""));
        };
        let n = w.stages.len();
        let now = ui.input.time;
        if self.lab.story_play {
            ui.state.animating = true;
            if now - self.lab.story_at > 2.5 {
                self.lab.story_at = now;
                self.lab.story = (self.lab.story + 1) % n;
            }
        }
        let i = self.lab.story.min(n - 1);
        let s = &w.stages[i];
        let (left, right) = r.take_left(r.w * 0.55);
        ui.card(left);
        let a = left.inset(18.0);
        let mut y = a.y;
        let tok = pack.tokens.get(w.token).cloned().unwrap_or_default();
        ui.label(Rect::new(a.x, y, a.w, 18.0), &trf("Token \"{}\" through layer {} — step {} of {}", &[&tok.replace('\n', "⏎"), &w.layer, &(i + 1), &n]), 13.0, Font::Bold, t.ink);
        y += 30.0;
        ui.label(Rect::new(a.x, y, a.w, 20.0), &tr_dyn_title(&s.title), 16.0, Font::Bold, t.series_strong);
        y += 30.0;
        let mut hits = Vec::new();
        let bx = math_tex::formula(ui, &math_tex::parse(&s.tex), Rect::new(a.x, y, a.w, 40.0), 18.0, &st, 1.0, &mut hits);
        y += bx.a + bx.d + 12.0;
        let nrm = s.row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let text = story_text(&s.id, s.width, nrm);
        let ph = ui.paragraph_height(a.w, &text, 12.5, Font::Regular);
        ui.paragraph(Rect::new(a.x, y, a.w, ph), &text, 12.5, Font::Regular, t.ink2);
        y += ph + 12.0;
        mono(ui, Rect::new(a.x, y, a.w, 16.0), &s.row.iter().take(8).map(|v| format!("{v:+.3}")).collect::<Vec<_>>().join(" "), t.ink);
        y += 20.0;
        if let Some(e) = s.engine_err {
            mono(ui, Rect::new(a.x, y, a.w, 16.0), &trf("matches the engine to {}", &[&format!("{e:.1e}")]), t.good);
        }
        let by = a.bottom() - 28.0;
        let (pv, nx, pl) = (tr("Back"), tr("Next"), if self.lab.story_play { tr("Pause") } else { tr("Play") });
        let mut x = a.x;
        for (k, label) in [pv, nx, pl].iter().enumerate() {
            let bw = ui.button_width(label);
            if ui.button(Rect::new(x, by, bw, 26.0), label, if k == 1 { ButtonKind::Primary } else { ButtonKind::Normal }) {
                match k {
                    0 => self.lab.story = (i + n - 1) % n,
                    1 => self.lab.story = (i + 1) % n,
                    _ => {
                        self.lab.story_play = !self.lab.story_play;
                        self.lab.story_at = now;
                    }
                }
            }
            x += bw + 8.0;
        }
        let _ = ctx;
        // Right: the residual stream as vectors in the plane of h and the layer's total write.
        ui.card(right.pad(14.0, 0.0, 0.0, 0.0));
        let b = right.pad(14.0, 0.0, 0.0, 0.0).inset(16.0);
        ui.label(Rect::new(b.x, b.y, b.w, 18.0), &tr("The residual stream, drawn"), 13.0, Font::Bold, t.ink);
        let (Some(h), Some(ao), Some(fo)) = (w.stage("input"), w.stage("attn_out"), w.stage("ff_out")) else { return };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let hn = dot(&h.row, &h.row).sqrt().max(1e-9);
        let u1: Vec<f32> = h.row.iter().map(|v| v / hn).collect();
        let total: Vec<f32> = ao.row.iter().zip(&fo.row).map(|(a, b)| a + b).collect();
        let along = dot(&total, &u1);
        let mut u2: Vec<f32> = total.iter().zip(&u1).map(|(t, u)| t - along * u).collect();
        let n2 = dot(&u2, &u2).sqrt();
        if n2 > 1e-9 {
            u2.iter_mut().for_each(|v| *v /= n2);
        }
        let proj = |v: &[f32]| (dot(v, &u1), dot(v, &u2));
        let (ph_, pa, pf) = (proj(&h.row), proj(&ao.row), proj(&fo.row));
        let pts = [(0.0, 0.0), ph_, (ph_.0 + pa.0, ph_.1 + pa.1), (ph_.0 + pa.0 + pf.0, ph_.1 + pa.1 + pf.1)];
        let (mut lo, mut hi) = ((0f32, 0f32), (0f32, 0f32));
        for p in pts {
            lo = (lo.0.min(p.0), lo.1.min(p.1));
            hi = (hi.0.max(p.0), hi.1.max(p.1));
        }
        let plot = Rect::new(b.x, b.y + 30.0, b.w, b.h - 80.0);
        ui.canvas.fill_round_rect(plot, 8.0, t.wash);
        let sc = ((plot.w - 40.0) / (hi.0 - lo.0).max(1e-6)).min((plot.h - 40.0) / (hi.1 - lo.1).max(1e-6));
        let map = |p: (f32, f32)| (plot.x + 20.0 + (p.0 - lo.0) * sc, plot.bottom() - 20.0 - (p.1 - lo.1) * sc);
        let colors = [t.muted, t.palette[0], t.palette[2]];
        let names = ["h", "W_O o", "y (FF)"];
        // Animate the arrows growing in story order.
        let grow = ((now - self.lab.story_at) as f32 / 0.6).clamp(0.0, 1.0);
        ui.state.animating |= grow < 1.0;
        for k in 0..3 {
            let (p0, p1) = (map(pts[k]), map(pts[k + 1]));
            let f = if k == 2 { grow } else { 1.0 };
            let e = (p0.0 + (p1.0 - p0.0) * f, p0.1 + (p1.1 - p0.1) * f);
            ui.canvas.line(p0.0, p0.1, e.0, e.1, 2.5, colors[k]);
            ui.canvas.fill_circle(e.0, e.1, 4.0, colors[k]);
            ui.label(Rect::new(e.0 + 6.0, e.1 - 8.0, 80.0, 16.0), names[k], 11.0, Font::Mono, colors[k]);
        }
        let o = map(pts[0]);
        let end = map(pts[3]);
        ui.canvas.line(o.0, o.1, end.0, end.1, 1.0, t.ink2.with_alpha(0.5));
        mono(ui, Rect::new(b.x, b.bottom() - 40.0, b.w, 16.0), &format!("‖h‖ {hn:.2} · write along h {along:+.2} · across {n2:.2}"), t.ink2);
        mono(ui, Rect::new(b.x, b.bottom() - 20.0, b.w, 16.0), &tr("plane spanned by h and the block's total write"), t.muted);
    }

    /// Change one real weight and follow it to the output; a LoRA adapter trained on one layer.
    fn draw_weights(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pack: &super::Pack) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let Some(e) = ctx.model.as_mut().and_then(|m| m.engine()) else {
            return crate::views::empty(ui, r, &tr("Weights & LoRA"), &tr("Needs a text model the engine runs"));
        };
        let Some(wk) = pack.walk.as_ref() else { return };
        let layer = wk.layer;
        let names: Vec<(&'static str, usize, usize)> = e.model.blocks.get(layer).map(|b| live::block_linears(b).iter().map(|(n, l)| (*n, l.rows, l.cols)).collect()).unwrap_or_default();
        if names.is_empty() {
            return crate::views::empty(ui, r, &tr("Weights & LoRA"), &tr("This block has no matrix to change"));
        }
        // A matrix picked in the inspector (its symbol) selects it here.
        if let Some(sym) = &self.chosen_sym {
            let s = sym.to_ascii_lowercase().replace(['_', '{', '}', '\\'], "");
            if let Some(i) = names.iter().position(|(n, _, _)| n.to_ascii_lowercase().replace('_', "") == s) {
                self.lab.w_which = i;
            }
        }
        self.lab.w_which = self.lab.w_which.min(names.len() - 1);
        let cols = r.columns(2, 16.0);
        let (a, b) = (cols[0], cols[1]);
        ui.card(a);
        let a = a.inset(16.0);
        let mut y = a.y;
        ui.label(Rect::new(a.x, y, a.w, 18.0), &trf("Change one weight of layer {} and follow it to the output", &[&layer]), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let labels: Vec<&str> = names.iter().map(|n| n.0).collect();
        if let Some(i) = crate::components::segmented(ui, Rect::new(a.x, y, a.w.min(70.0 * labels.len() as f32), 26.0), &labels, self.lab.w_which) {
            self.lab.w_which = i;
        }
        y += 34.0;
        let (_, rows, cols_n) = names[self.lab.w_which];
        let rshow = format!("{}", self.lab.w_row as usize);
        slider(ui, "lab-w-row", Rect::new(a.x, y, a.w, 20.0), &tr("Row"), &mut self.lab.w_row, 0.0, (rows - 1) as f32, &rshow);
        y += 26.0;
        let cshow = format!("{}", self.lab.w_col as usize);
        slider(ui, "lab-w-col", Rect::new(a.x, y, a.w, 20.0), &tr("Column"), &mut self.lab.w_col, 0.0, (cols_n - 1) as f32, &cshow);
        y += 26.0;
        let dshow = format!("{:+.2}", self.lab.w_delta);
        slider(ui, "lab-w-delta", Rect::new(a.x, y, a.w, 20.0), "δ", &mut self.lab.w_delta, -4.0, 4.0, &dshow);
        y += 30.0;
        let key = (Arc::as_ptr(self.pack.as_ref().unwrap()) as usize, self.lab.w_which, self.lab.w_row as usize, self.lab.w_col as usize, (self.lab.w_delta * 100.0).round() as i32, layer);
        if self.lab.w_key != Some(key) && !ui.input.down && self.lab.w_job.as_ref().is_none_or(|j| j.result.is_some()) {
            self.lab.w_key = Some(key);
            let ids = pack.ids.clone();
            let e2 = e.clone();
            let (which, row, col, delta) = (key.1, key.2, key.3, key.4 as f32 / 100.0);
            self.lab.w_job = Some(Job::spawn_model(move |_| live::weight_nudge(&e2.model, &ids, layer, which, row, col, delta).map_err(|x| x.to_string())));
        }
        match self.lab.w_job.as_mut().map(|j| j.done().cloned()) {
            Some(Some(Ok(w))) => self.lab.w_result = Some(w),
            Some(Some(Err(x))) => {
                ui.label(Rect::new(a.x, y, a.w, 18.0), &x, 11.5, Font::Regular, t.warning);
                y += 20.0;
            }
            _ => {}
        }
        if let Some(w) = self.lab.w_result.clone() {
            let tex = format!("W'_{{{},{}}} = {} {} {} = {}", w.row, w.col, math::num(w.weight as f64), if w.delta < 0.0 { "-" } else { "+" }, math::num(w.delta.abs() as f64), math::num((w.weight + w.delta) as f64));
            let mut hits = Vec::new();
            let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(a.x, y, a.w, 34.0), 15.0, &st, 1.0, &mut hits);
            y += bx.a + bx.d + 6.0;
            mono(ui, Rect::new(a.x, y, a.w, 16.0), &w.tensor, t.muted);
            y += 18.0;
            if w.at_weight.is_finite() {
                mono(ui, Rect::new(a.x, y, a.w, 16.0), &trf("Δ(W x)_r = δ·x_c = {} at the last token", &[&format!("{:.3e}", w.at_weight)]), t.ink2);
                y += 18.0;
            }
            ui.label(Rect::new(a.x, y, a.w, 16.0), &tr("‖Δh‖ after each later layer (last token)"), 11.0, Font::Medium, t.muted);
            y += 18.0;
            let mx = w.per_layer.iter().copied().fold(1e-12, f32::max);
            let bw = (a.w / w.per_layer.len().max(1) as f32).min(28.0);
            for (i, v) in w.per_layer.iter().enumerate() {
                let hgt = 48.0 * v / mx;
                ui.canvas.fill_rect(Rect::new(a.x + i as f32 * bw, y + 48.0 - hgt, bw - 2.0, hgt), t.series);
            }
            y += 54.0;
            mono(ui, Rect::new(a.x, y, a.w, 16.0), &trf("KL(before ‖ after) {} · unchanged walk vs engine {}", &[&format!("{:.3e}", w.kl), &format!("{:.1e}", w.check)]), t.ink2);
            y += 20.0;
            for (tok, p0, p1) in w.moved.iter().take(((a.bottom() - y) / 18.0).max(0.0) as usize) {
                let name = pack.names.iter().find(|(i, _)| i == tok).map(|(_, n)| n.clone()).unwrap_or_else(|| e.tokenizer.decode(&[*tok as u32], false));
                mono(ui, Rect::new(a.x, y, a.w, 16.0), &format!("{:<12} {:.4} → {:.4}", name.replace('\n', "⏎"), p0, p1), if p1 > p0 { t.good } else { t.critical });
                y += 18.0;
            }
        }
        // Right: LoRA on the unembedding rows (the output layer), matched to train::.
        ui.card(b);
        let b = b.inset(16.0);
        let mut y = b.y;
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("LoRA on the output layer, step by step"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        let rk = format!("{}", self.lab.lora_rank as usize);
        let c1 = slider(ui, "lab-lora-r", Rect::new(b.x, y, b.w, 20.0), &tr("Rank r"), &mut self.lab.lora_rank, 1.0, 16.0, &rk);
        y += 26.0;
        let al = format!("{:.0}", self.lab.lora_alpha);
        let c2 = slider(ui, "lab-lora-a", Rect::new(b.x, y, b.w, 20.0), "α", &mut self.lab.lora_alpha, 1.0, 64.0, &al);
        y += 28.0;
        let rs = tr("rsLoRA");
        let rsw = ui.button_width(&rs);
        if ui.button(Rect::new(b.x, y, rsw, 24.0), &rs, if self.lab.lora_rs { ButtonKind::Primary } else { ButtonKind::Normal }) {
            self.lab.lora_rs = !self.lab.lora_rs;
            self.lab.lora = None;
        }
        let go = tr("Train 30 steps");
        let gw = ui.button_width(&go);
        let start = ui.button(Rect::new(b.x + rsw + 10.0, y, gw, 24.0), &go, ButtonKind::Normal);
        y += 32.0;
        if (c1 || c2) && !ui.input.down {
            self.lab.lora = None;
        }
        if (start || self.lab.lora.is_none()) && self.lab.lora_job.as_ref().is_none_or(|j| j.result.is_some()) && !pack.logits.is_empty() && (start || self.lab.lora_job.is_none() || !ui.input.down) {
            let (h, l, target) = (pack.h_final.clone(), pack.logits.clone(), pack.target);
            let (rank, alpha, rsl) = (self.lab.lora_rank as usize, self.lab.lora_alpha, self.lab.lora_rs);
            let e2 = e.clone();
            self.lab.lora_job = Some(Job::spawn_model(move |_| {
                let cfg = modeldive_engine::train::optim::Config { lr: 1e-2, weight_decay: 0.0, ..Default::default() };
                Ok(Arc::new(live::lora_head(&e2.model, &h, &l, target, rank, alpha, rsl, &cfg, 30, 24)))
            }));
            self.lab.lora = Some(Arc::new(live::LoraLab::default()));
        }
        if let Some(Some(Ok(l))) = self.lab.lora_job.as_mut().map(|j| j.done().cloned()) {
            if self.lab.lora.as_ref().is_none_or(|o| !Arc::ptr_eq(o, &l)) && !l.loss.is_empty() {
                self.lab.lora = Some(l);
            }
        }
        let Some(l) = self.lab.lora.clone().filter(|l| !l.loss.is_empty()) else {
            return crate::views::working(ui, Rect::new(b.x, y, b.w, 60.0), &tr("Training the adapter"), 0.4);
        };
        let tex = format!("W' = W + {}\\,B A,\\; B \\in \\mathbb{{R}}^{{{} \\times {}}},\\; A \\in \\mathbb{{R}}^{{{} \\times d}}", math::num(l.scale as f64), l.rows.len(), l.rank, l.rank);
        let mut hits = Vec::new();
        let bx = math_tex::formula(ui, &math_tex::parse(&tex), Rect::new(b.x, y, b.w, 34.0), 14.0, &st, 1.0, &mut hits);
        y += bx.a + bx.d + 6.0;
        mono(ui, Rect::new(b.x, y, b.w, 16.0), &trf("{} trainable · gradients vs train:: tape {} · AdamW vs train::optim {}", &[&l.trainable, &format!("{:.1e}", l.grad_err), &format!("{:.1e}", l.adam_err)]), if l.grad_err < 1e-4 { t.good } else { t.warning });
        y += 22.0;
        let n = l.loss.len();
        let sshow = format!("{}", self.lab.lora_step as usize + 1);
        if slider(ui, "lab-lora-step", Rect::new(b.x, y, b.w, 20.0), &tr("Step"), &mut self.lab.lora_step, 0.0, (n - 1) as f32, &sshow) {
            ctx.ws.tick("math", None, Some(self.lab.lora_step as usize), false);
        }
        let si = (self.lab.lora_step as usize).min(n - 1);
        y += 28.0;
        mono(ui, Rect::new(b.x, y, b.w, 16.0), &trf("loss {} → {} · ‖sBA‖ {}", &[&format!("{:.4}", l.loss[0]), &format!("{:.4}", l.loss[si]), &format!("{:.3e}", l.delta_norm[si + 1])]), t.ink2);
        y += 20.0;
        let ch = Rect::new(b.x, y, b.w, 60.0);
        let (lo, hi) = l.loss.iter().fold((f64::MAX, f64::MIN), |(a, c), v| (a.min(*v), c.max(*v)));
        let pts: Vec<(f32, f32)> = l.loss.iter().enumerate().map(|(i, v)| (ch.x + ch.w * i as f32 / (n - 1).max(1) as f32, ch.bottom() - ch.h * ((v - lo) / (hi - lo).max(1e-12)) as f32)).collect();
        ui.canvas.polyline(&pts, 2.0, t.series);
        ui.canvas.fill_circle(pts[si].0, pts[si].1, 4.0, t.palette[3]);
        y += 68.0;
        ui.label(Rect::new(b.x, y, b.w, 16.0), &tr("s·B·A (rows: target and likeliest tokens)"), 11.0, Font::Medium, t.muted);
        y += 18.0;
        let heat = &l.hist[si + 1];
        let k = l.rows.len();
        let cw = b.w / l.width.max(1) as f32;
        let chh = ((b.bottom() - y) / k.max(1) as f32).clamp(4.0, 14.0);
        let mx = l.hist.last().map_or(1e-9, |h| h.iter().fold(1e-9f32, |a, v| a.max(v.abs())));
        for rr in 0..k {
            for c in 0..l.width {
                ui.canvas.fill_rect(Rect::new(b.x + c as f32 * cw, y + rr as f32 * chh, cw - 0.5, chh - 1.0), t.diverging(heat[rr * l.width + c] / mx));
            }
        }
    }

    pub(super) fn draw_variants(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let level = self.level;
        let mut list = vec![blocks::variant_block()];
        list.extend(blocks::FAMILY_KINDS.iter().filter_map(|k| blocks::family_block(k)));
        let mut open_code = None;
        ui.scroll(modeldive_ui::id("math-variants"), r, |ui, r| {
            let mut y = r.y;
            for b in &list {
                ui.label(Rect::new(r.x, y, r.w, 20.0), &b.title, 14.0, Font::Bold, t.ink);
                y += 26.0;
                let cols = 2usize;
                let cw = (r.w - 12.0) / cols as f32;
                let mut row_h = 0f32;
                for (i, e) in b.eqs.iter().enumerate() {
                    let x = r.x + (i % cols) as f32 * (cw + 12.0);
                    if i % cols == 0 && i > 0 {
                        y += row_h + 10.0;
                        row_h = 0.0;
                    }
                    let text = super::level_text(e, level);
                    let ph = ui.paragraph_height(cw - 28.0, &text, 11.5, Font::Regular);
                    let h = 120.0 + ph;
                    let card = Rect::new(x, y, cw, h);
                    ui.card(card);
                    let c = card.inset(14.0);
                    ui.label(Rect::new(c.x, c.y, c.w, 18.0), &crate::lang::tr_dyn(&e.title), 12.5, Font::Bold, t.ink);
                    let mut hits = Vec::new();
                    math_tex::formula(ui, &math_tex::parse(&e.tex), Rect::new(c.x, c.y + 24.0, c.w, 40.0), 14.0, &st, 1.0, &mut hits);
                    ui.paragraph(Rect::new(c.x, c.y + 68.0, c.w, ph), &text, 11.5, Font::Regular, t.ink2);
                    ui.label(Rect::new(c.x, c.bottom() - 16.0, c.w - 60.0, 16.0), &e.paper.0, 10.5, Font::Regular, t.muted);
                    let code = tr("Code");
                    let bw = ui.button_width(&code);
                    if ui.button(Rect::new(c.right() - bw, c.bottom() - 22.0, bw, 22.0), &code, ButtonKind::Ghost) {
                        open_code = Some(format!("{} {}", e.code, e.id.replace('-', "_")));
                    }
                    row_h = row_h.max(h);
                }
                y += row_h + 22.0;
            }
            y - r.y
        });
        if let Some(c) = open_code {
            self.lab.code = Some(c);
        }
    }
}

fn tr_dyn_title(s: &str) -> String {
    crate::lang::tr_dyn(s)
}

/// The story's plain-language line for one stage.
fn story_text(id: &str, width: usize, norm: f32) -> String {
    let base = match id {
        "input" => tr("The token arrives as a vector: everything earlier layers wrote about it, added together."),
        "attn_norm" => tr("The norm rescales the vector to a fixed size so the next step sees a steady scale."),
        "q" => tr("The query asks: what am I looking for in earlier tokens?"),
        "k" => tr("Each key advertises what its token offers."),
        "v" => tr("Each value is what a token hands over when it is looked at."),
        "rope" => tr("Rotary positions turn each query pair by an angle that grows with position."),
        "heads" => tr("Every head mixes the values of the tokens it attends to."),
        "gate" => tr("A sigmoid gate dims or keeps each channel of the heads' output."),
        "attn_out" => tr("The heads' results are projected back to the residual width."),
        "resid1" => tr("Attention's write is added to the stream: nothing is overwritten."),
        "ff_inner" => tr("The feed-forward lifts the vector into many units and gates them."),
        "ff_out" => tr("The units' contributions are projected back and written."),
        "output" => tr("The token leaves the layer: the input plus both writes."),
        _ => tr("One step of the block, computed from its equation."),
    };
    format!("{base} {}", trf("({} numbers, length {})", &[&width, &format!("{norm:.3}")]))
}

/// Write a recording as a GIF heatmap into the settings folder's exports.
fn save_gif(rec: &live::Recording, name: &str, cols: usize, stem: &str) -> String {
    let Some(bytes) = math::gif::from_recording(rec, name, cols, 8) else { return tr("Nothing recorded yet") };
    let dir = crate::settings::dir().join("exports");
    let _ = std::fs::create_dir_all(&dir);
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let p = dir.join(format!("math-{stem}-{stamp}.gif"));
    match std::fs::write(&p, bytes) {
        Ok(()) => trf("Saved {}", &[&p.display()]),
        Err(e) => e.to_string(),
    }
}
