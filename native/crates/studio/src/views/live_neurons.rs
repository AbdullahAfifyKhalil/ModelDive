//! Live's Neurons style (headset round four, ROADMAP 6k): the MLP intermediate neurons firing on
//! the token on stage (act(gate)·up with its gate and up values), direct logit attribution of
//! every head and of those neurons to the chosen token, this token's raw K and V, one backward
//! pass on demand (gradient and gradient × activation per layer), the simulated 4-bit
//! quantisation error per layer, and the interventions in effect with the answer before and after.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Ui};

use super::Look;
use crate::lang::{tr, trf};
use crate::Engine;

/// One backward pass for one token.
#[derive(Debug, Clone, Default)]
pub struct GradResult {
    /// Token index and text.
    pub token: usize,
    pub text: String,
    /// The logit that was differentiated.
    pub logit: f32,
    /// Per state (embedding first): size of the gradient at the last input position.
    pub norms: Vec<f32>,
    /// Per state: gradient × activation per channel (empty when the activation was not kept).
    pub gxa: Vec<Vec<f32>>,
    pub seconds: f64,
}

/// Gradient of token `h`'s logit given `ids` (everything before it), at every state's last
/// position; `act` is that position's residual per state (the Live look of token `h`).
pub fn gradient(engine: &Engine, ids: &[u32], token: u32, h: usize, text: String, act: &[Vec<f32>]) -> Result<GradResult, String> {
    let t0 = std::time::Instant::now();
    let d = engine.model.hidden;
    let Some((logit, grads)) = modeldive_engine::train::engine_grad::residual_grads(&engine.model, ids, token).map_err(|e| e.to_string())? else {
        return Err(tr("Exact gradients do not cover this architecture yet"));
    };
    let t = ids.len();
    let mut norms = Vec::with_capacity(grads.len());
    let mut gxa = Vec::with_capacity(grads.len());
    for (s, g) in grads.iter().enumerate() {
        let row = &g[(t - 1) * d..t * d];
        norms.push(row.iter().map(|v| v * v).sum::<f32>().sqrt());
        gxa.push(match act.get(s).filter(|a| a.len() == d) {
            Some(a) => row.iter().zip(a).map(|(g, a)| g * a).collect(),
            None => Vec::new(),
        });
    }
    Ok(GradResult { token: h, text, logit, norms, gxa, seconds: t0.elapsed().as_secs_f64() })
}

/// Per layer: the simulated 4-bit round-trip error (relative RMS) of its weight matrices,
/// weighted by size, and a line per matrix. Reads every 8th row (bounded time).
pub fn quant_layers(engine: &Engine) -> Vec<(f32, String)> {
    use modeldive_engine::inspect::quant_error_grid;
    engine
        .model
        .blocks
        .iter()
        .map(|b| {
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
            let (mut sum, mut n) = (0f64, 0f64);
            let mut parts = Vec::new();
            for (name, m) in mats {
                if m.rows == 0 || m.cols == 0 {
                    continue;
                }
                let (_, _, _, e) = quant_error_grid(m, 8, 8);
                let w = (m.rows * m.cols) as f64;
                sum += e as f64 * w;
                n += w;
                parts.push(format!("{name} {:.1}%", e * 100.0));
            }
            ((sum / n.max(1.0)) as f32, parts.join(" · "))
        })
        .collect()
}

/// What the page shows.
pub struct Page<'a> {
    pub token: Option<(usize, String, Option<&'a Look>)>,
    pub layer: Option<usize>,
    pub neurons_k: usize,
    pub grad: Option<&'a GradResult>,
    pub grad_busy: bool,
    pub quant: Option<&'a [(f32, String)]>,
    pub interventions: &'a [String],
    pub baseline: Option<&'a str>,
    pub answer: &'a str,
    pub running: bool,
}

fn clean(s: &str, n: usize) -> String {
    s.replace('\n', "↵").replace('↵', " ").trim().chars().take(n).collect()
}

/// A diverging colour for `v` in −1…1 over the surface.
fn diverge(ui: &Ui, v: f32) -> Color {
    let t = &ui.theme;
    let v = v.clamp(-1.0, 1.0);
    if v >= 0.0 {
        t.surface.mix(t.diverge[1], v.sqrt())
    } else {
        t.surface.mix(t.diverge[0], (-v).sqrt())
    }
}

fn bars(ui: &mut Ui, r: Rect, v: &[f32], color: Color) {
    if v.is_empty() {
        return;
    }
    let top = v.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
    let w = r.w / v.len() as f32;
    let mid = r.y + r.h * 0.5;
    let signed = v.iter().any(|x| *x < 0.0);
    for (i, x) in v.iter().enumerate() {
        let k = x.abs() / top;
        let (y, h) = if signed { if *x >= 0.0 { (mid - k * r.h * 0.5, k * r.h * 0.5) } else { (mid, k * r.h * 0.5) } } else { (r.bottom() - k * r.h, k * r.h) };
        ui.canvas.fill_rect(Rect::new(r.x + i as f32 * w, y, (w - 1.0).max(1.0), h.max(0.5)), if *x < 0.0 { ui.theme.diverge[0] } else { color });
    }
}

fn title(ui: &mut Ui, r: Rect, s: &str) {
    let t = ui.theme.clone();
    ui.canvas.fill_rect(Rect::new(r.x, r.y + 2.0, 3.0, 14.0), t.series_strong);
    ui.label(Rect::new(r.x + 9.0, r.y, r.w - 9.0, 18.0), s, 11.0, Font::Bold, t.ink);
}

/// Draw the page; returns the button pressed ("gradient" or "quant").
pub fn draw(ui: &mut Ui, r: Rect, p: &Page) -> Option<&'static str> {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    let r = r.pad(16.0, 12.0, 16.0, 12.0);
    let mut pressed = None;
    let Some((at, text, look)) = &p.token else {
        ui.label(Rect::new(r.x, r.y + 40.0, r.w, 20.0), &tr("Run a prompt to see the neurons firing on each token"), 13.0, Font::Regular, t.muted);
        return None;
    };
    let head = trf("Neurons firing on “{}” (token {})", &[&clean(text, 24), at]);
    ui.label(Rect::new(r.x, r.y + 40.0, r.w * 0.6, 22.0), &head, 15.0, Font::Bold, t.ink);
    let Some(look) = look else {
        ui.label(Rect::new(r.x, r.y + 64.0, r.w, 18.0), &tr("the prompt is read in one pass; press play to follow the answer"), 11.0, Font::Regular, t.muted);
        return None;
    };
    let cost = if p.neurons_k == 0 {
        tr("capture off (options neurons=0)")
    } else {
        trf("capture: top {} neurons per layer · {} KB kept · {} ms extra this step", &[&p.neurons_k, &format!("{:.1}", look.capture_bytes as f64 / 1024.0), &format!("{:.1}", look.capture_seconds * 1000.0)])
    };
    ui.label(Rect::new(r.x, r.y + 64.0, r.w * 0.62, 16.0), &cost, 10.5, Font::Mono, t.muted);
    let body = Rect::new(r.x, r.y + 88.0, r.w, r.h - 88.0);
    let (left, right) = (Rect::new(body.x, body.y, body.w * 0.46, body.h), Rect::new(body.x + body.w * 0.49, body.y, body.w * 0.51, body.h));

    // Left: the strongest neurons over every layer.
    let lh = (left.h * 0.62).max(120.0);
    title(ui, left, &tr("Strongest MLP neurons, all layers (act = act(gate)·up)"));
    let mut all: Vec<(usize, u32, f32, f32, f32, f32)> = Vec::new();
    for n in &look.neurons {
        for (k, &i) in n.index.iter().enumerate() {
            all.push((n.layer, i, n.act[k], n.gate[k], n.up[k], n.dla.get(k).copied().unwrap_or(f32::NAN)));
        }
    }
    all.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
    let cols = [0.0, 0.14, 0.32, 0.6, 0.73, 0.86];
    let hy = left.y + 24.0;
    for (x, l) in cols.iter().zip([tr("layer"), tr("neuron"), tr("act"), tr("gate"), tr("up"), tr("DLA")]) {
        ui.label(Rect::new(left.x + left.w * x, hy, left.w * 0.16, 14.0), &l, 9.5, Font::Bold, t.muted);
    }
    let rows = (((lh - 44.0) / 17.0) as usize).clamp(4, 40);
    let top_act = all.first().map(|x| x.2.abs()).unwrap_or(1.0).max(1e-9);
    let top_dla = all.iter().filter(|x| x.5.is_finite()).map(|x| x.5.abs()).fold(1e-9, f32::max);
    if all.is_empty() {
        ui.label(Rect::new(left.x, hy + 20.0, left.w, 16.0), &tr("no neurons kept for this token (dense MLP layers only)"), 10.5, Font::Regular, t.muted);
    }
    for (k, (l, i, a, g, u, dla)) in all.iter().take(rows).enumerate() {
        let y = hy + 18.0 + k as f32 * 17.0;
        if k % 2 == 0 {
            ui.canvas.fill_rect(Rect::new(left.x, y - 1.0, left.w, 17.0), t.wash);
        }
        ui.label(Rect::new(left.x + 4.0, y, 60.0, 15.0), &format!("L{l}"), 10.5, Font::Mono, t.ink2);
        ui.label(Rect::new(left.x + left.w * cols[1], y, 80.0, 15.0), &format!("#{i}"), 10.5, Font::Mono, t.ink);
        let bw = left.w * 0.2 * (a.abs() / top_act);
        ui.canvas.fill_rect(Rect::new(left.x + left.w * cols[2], y + 3.0, bw, 10.0), if *a >= 0.0 { t.series } else { t.diverge[0] });
        ui.label(Rect::new(left.x + left.w * cols[2] + bw + 3.0, y, 70.0, 15.0), &format!("{a:.2}"), 10.0, Font::Mono, t.ink);
        ui.label(Rect::new(left.x + left.w * cols[3], y, 60.0, 15.0), &format!("{g:.2}"), 10.0, Font::Mono, t.ink2);
        ui.label(Rect::new(left.x + left.w * cols[4], y, 60.0, 15.0), &format!("{u:.2}"), 10.0, Font::Mono, t.ink2);
        if dla.is_finite() {
            ui.canvas.fill_rect(Rect::new(left.x + left.w * cols[5] - 4.0, y + 1.0, 3.0, 13.0), diverge(ui, dla / top_dla));
            ui.label(Rect::new(left.x + left.w * cols[5], y, 70.0, 15.0), &format!("{dla:+.2}"), 10.0, Font::Mono, if *dla >= 0.0 { t.good } else { t.critical });
        }
    }

    // Left bottom: interventions and their effect.
    let ib = Rect::new(left.x, left.y + lh + 6.0, left.w, left.h - lh - 6.0);
    title(ui, ib, &tr("Interventions (re-run the model)"));
    let mut y = ib.y + 22.0;
    if p.interventions.is_empty() {
        ui.label(Rect::new(ib.x + 9.0, y, ib.w, 15.0), &tr("none — scale a head, add to a neuron, steer a direction or patch from another run"), 10.5, Font::Regular, t.muted);
        y += 18.0;
    }
    for s in p.interventions.iter().rev().take(3) {
        ui.label(Rect::new(ib.x + 9.0, y, ib.w - 9.0, 15.0), &format!("• {}", clean(s, 90)), 10.5, Font::Mono, t.ink);
        y += 16.0;
    }
    let ans = clean(p.answer, 70);
    if let Some(b) = p.baseline {
        ui.label(Rect::new(ib.x + 9.0, y + 4.0, ib.w - 9.0, 16.0), &format!("{} {}", tr("before:"), clean(b, 64)), 11.5, Font::Mono, t.ink2);
        ui.label(Rect::new(ib.x + 9.0, y + 22.0, ib.w - 9.0, 16.0), &format!("{} {}", tr("after:"), ans), 11.5, Font::Bold, t.series_strong);
        let changed = clean(b, 64).trim() != clean(p.answer, 64).trim();
        ui.label(Rect::new(ib.x + 9.0, y + 40.0, ib.w - 9.0, 15.0), &if changed { tr("the intervention changed the answer") } else { tr("same answer") }, 10.5, Font::Regular, if changed { t.good } else { t.muted });
    } else if !ans.is_empty() {
        let what = if p.running && !p.interventions.is_empty() { tr("after (running; the unchanged answer follows):") } else { tr("answer:") };
        ui.label(Rect::new(ib.x + 9.0, y + 4.0, ib.w - 9.0, 16.0), &format!("{what} {ans}"), 11.0, Font::Mono, t.ink2);
    }

    // Right: head DLA heatmap.
    let hh = right.h * 0.34;
    title(ui, right, &tr("Direct logit attribution per head (to this token)"));
    let rows_h = look.head_dla.iter().filter(|v| !v.is_empty()).count();
    let cols_h = look.head_dla.iter().map(Vec::len).max().unwrap_or(0);
    if rows_h > 0 && cols_h > 0 {
        let hm = Rect::new(right.x + 30.0, right.y + 22.0, right.w * 0.62, hh - 26.0);
        let top = look.head_dla.iter().flatten().fold(1e-9f32, |a, x| a.max(x.abs()));
        let (cw, rh) = (hm.w / cols_h as f32, hm.h / look.head_dla.len().max(1) as f32);
        let mut best: Vec<(usize, usize, f32)> = Vec::new();
        for (l, v) in look.head_dla.iter().enumerate() {
            for (h, x) in v.iter().enumerate() {
                ui.canvas.fill_rect(Rect::new(hm.x + h as f32 * cw, hm.y + l as f32 * rh, cw.max(1.0), rh.max(1.0)), diverge(ui, x / top));
                best.push((l, h, *x));
            }
        }
        ui.label(Rect::new(right.x, hm.y - 2.0, 30.0, 12.0), "L0", 8.5, Font::Mono, t.muted);
        ui.label(Rect::new(right.x, hm.bottom() - 10.0, 30.0, 12.0), &format!("L{}", look.head_dla.len() - 1), 8.5, Font::Mono, t.muted);
        best.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        for (k, (l, h, x)) in best.iter().take(7).enumerate() {
            ui.label(Rect::new(hm.right() + 10.0, hm.y + k as f32 * 15.0, right.right() - hm.right() - 10.0, 14.0), &format!("L{l} H{h} {x:+.2}"), 10.0, Font::Mono, if *x >= 0.0 { t.good } else { t.critical });
        }
    } else {
        ui.label(Rect::new(right.x + 9.0, right.y + 24.0, right.w, 15.0), &tr("no head attribution for this step (capture off or no attention)"), 10.5, Font::Regular, t.muted);
    }

    // Right: raw K and V of this token, chosen layer.
    let kv = Rect::new(right.x, right.y + hh + 4.0, right.w, right.h * 0.2);
    let kl = p.layer.filter(|l| look.kv_raw.get(*l).is_some_and(|x| !x.0.is_empty())).or_else(|| look.kv_raw.iter().rposition(|x| !x.0.is_empty()));
    match kl.and_then(|l| look.kv_raw.get(l).map(|x| (l, x))) {
        Some((l, (k, v))) => {
            title(ui, kv, &trf("Raw K and V of this token, layer {} ({} + {} values)", &[&l, &k.len(), &v.len()]));
            bars(ui, Rect::new(kv.x + 22.0, kv.y + 22.0, kv.w - 22.0, (kv.h - 30.0) * 0.5), k, t.palette[1]);
            bars(ui, Rect::new(kv.x + 22.0, kv.y + 26.0 + (kv.h - 30.0) * 0.5, kv.w - 22.0, (kv.h - 30.0) * 0.5), v, t.palette[2]);
            ui.label(Rect::new(kv.x, kv.y + 22.0, 20.0, 12.0), "K", 9.0, Font::Bold, t.muted);
            ui.label(Rect::new(kv.x, kv.y + 26.0 + (kv.h - 30.0) * 0.5, 20.0, 12.0), "V", 9.0, Font::Bold, t.muted);
        }
        None => title(ui, kv, &tr("Raw K and V: not captured for this step")),
    }

    // Right bottom: gradient and quantisation error, side by side.
    let gq = Rect::new(right.x, kv.bottom() + 8.0, right.w, right.bottom() - kv.bottom() - 8.0);
    let (g, q) = (Rect::new(gq.x, gq.y, gq.w * 0.49, gq.h), Rect::new(gq.x + gq.w * 0.51, gq.y, gq.w * 0.49, gq.h));
    title(ui, g, &tr("Gradient of this token's logit per layer"));
    let bw = ui.button_width(&tr("Backward pass")).max(110.0);
    match p.grad.filter(|r| r.token == *at) {
        Some(gr) => {
            ui.label(Rect::new(g.x + 9.0, g.y + 20.0, g.w, 14.0), &format!("“{}” · {}", clean(&gr.text, 12), trf("logit {} · {} ms · |grad| per state", &[&format!("{:.2}", gr.logit), &format!("{:.0}", gr.seconds * 1000.0)])), 10.0, Font::Mono, t.muted);
            bars(ui, Rect::new(g.x + 9.0, g.y + 38.0, g.w - 12.0, (g.h - 90.0).max(30.0)), &gr.norms, t.palette[3]);
            // The strongest gradient × activation channel of the chosen (or last) layer.
            let s = p.layer.map(|l| l + 1).filter(|s| gr.gxa.get(*s).is_some_and(|v| !v.is_empty())).or_else(|| gr.gxa.iter().rposition(|v| !v.is_empty()));
            if let Some((s, v)) = s.and_then(|s| gr.gxa.get(s).map(|v| (s, v))) {
                let mut o: Vec<usize> = (0..v.len()).collect();
                o.sort_by(|a, b| v[*b].abs().total_cmp(&v[*a].abs()));
                let txt: Vec<String> = o.iter().take(4).map(|&c| format!("#{c} {:+.2}", v[c])).collect();
                ui.label(Rect::new(g.x + 9.0, g.bottom() - 46.0, g.w, 14.0), &format!("{} L{}: {}", tr("grad × act"), s as i64 - 1, txt.join(" ")), 9.5, Font::Mono, t.ink2);
            }
        }
        None if p.grad_busy => ui.label(Rect::new(g.x + 9.0, g.y + 24.0, g.w, 14.0), &tr("running one backward pass…"), 10.5, Font::Regular, t.muted),
        None => ui.label(Rect::new(g.x + 9.0, g.y + 24.0, g.w, 14.0), &tr("on demand: one backward pass"), 10.5, Font::Regular, t.muted),
    }
    if crate::components::act::button(ui, "gradient", Rect::new(g.x + 9.0, g.bottom() - 28.0, bw, 26.0), &tr("Backward pass"), ButtonKind::Normal) {
        pressed = Some("gradient");
    }
    title(ui, q, &tr("4-bit quantisation error per layer"));
    match p.quant {
        Some(v) => {
            let e: Vec<f32> = v.iter().map(|x| x.0).collect();
            let worst = e.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, x)| (i, *x)).unwrap_or((0, 0.0));
            ui.label(Rect::new(q.x + 9.0, q.y + 20.0, q.w, 14.0), &trf("relative RMS error · worst L{} {}%", &[&worst.0, &format!("{:.1}", worst.1 * 100.0)]), 10.0, Font::Mono, t.muted);
            bars(ui, Rect::new(q.x + 9.0, q.y + 38.0, q.w - 12.0, (q.h - 90.0).max(30.0)), &e, t.palette[4]);
            if let Some((_, line)) = v.get(p.layer.unwrap_or(worst.0)) {
                ui.label(Rect::new(q.x + 9.0, q.bottom() - 46.0, q.w, 14.0), &clean(line, 60), 9.5, Font::Mono, t.ink2);
            }
        }
        None => ui.label(Rect::new(q.x + 9.0, q.y + 24.0, q.w, 14.0), &tr("simulated Q4 blocks of 32, every 8th row"), 10.5, Font::Regular, t.muted),
    }
    if p.quant.is_none() && crate::components::act::button(ui, "quant", Rect::new(q.x + 9.0, q.bottom() - 28.0, bw, 26.0), &tr("Measure"), ButtonKind::Normal) {
        pressed = Some("quant");
    }
    pressed
}
