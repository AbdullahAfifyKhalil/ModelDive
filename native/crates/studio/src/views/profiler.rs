//! Profiler: where the engine spends time and memory, layer by layer (ROADMAP E23). A flame chart
//! of one forward pass (prompt processing or one generated token): the pass, then embedding /
//! each layer / output head, then each layer's token mixer, feed-forward and the rest; a table of
//! per-layer time, weights, KV cache and the bandwidth each layer reaches; and the totals checked
//! against the engine's speed bench run on the same sizes. Measuring is `pro::profile`.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, working, View};
use crate::components::stagecraft::{caption, chips, ground, pill, pill_width};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::pro::profile;
use crate::util::{arr, bytes, f, s};
use crate::Ctx;

const PHASES: [&str; 2] = [mark("One new token"), mark("Prompt")];
const PHASE_IDS: [&str; 2] = ["decode", "prefill"];

pub struct Profiler {
    prompt: f32,
    generate: f32,
    bench: bool,
    phase: usize,
    model: String,
    job: Option<Job<Json>>,
    pending: bool,
    started: bool,
    table: crate::components::table::Table,
    /// When the result on show was first drawn.
    born: Option<f64>,
}

impl Default for Profiler {
    fn default() -> Self {
        Profiler { prompt: 128.0, generate: 16.0, bench: true, phase: 0, model: "open".into(), job: None, pending: false, started: false, table: Default::default(), born: None }
    }
}

fn ms(v: f64) -> String {
    if v >= 1e-3 {
        format!("{:.2} ms", v * 1e3)
    } else {
        format!("{:.0} µs", v * 1e6)
    }
}

impl Profiler {
    fn result(&self) -> Option<&Json> {
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn start(&mut self, ctx: &mut Ctx) -> bool {
        let all = super::eval::contenders(ctx);
        let Some((_, c)) = all.iter().find(|(k, c)| *k == self.model || c.name == self.model).or(all.first()) else { return false };
        let e = c.engine.clone();
        // Never more than the model can hold: the prompt gives way first.
        let window = e.model.max_positions;
        if window > 0 {
            self.generate = self.generate.min((window / 4).max(1) as f32);
            self.prompt = self.prompt.min((window.saturating_sub(self.generate as usize + 1)).max(1) as f32);
            self.prompt = if self.prompt >= 8.0 { (self.prompt / 8.0).floor() * 8.0 } else { self.prompt };
        }
        let cfg = profile::Config { prompt: self.prompt as usize, generate: self.generate as usize, bench: self.bench };
        let name = c.name.clone();
        self.born = None;
        self.job = Some(
            Job::spawn_model(move |p| {
                let mut j = profile::run(&e, cfg, p)?;
                j.insert("name", name);
                Ok(j)
            })
            .named(&tr("Profiler")),
        );
        true
    }

    /// The picture of one pass in `r`: the flame chart growing in from its start (`grow` 0 to 1),
    /// and under it the time of each layer as a line with the slowest one marked.
    fn flame(&self, ui: &mut Ui, r: Rect, res: &Json, grow: f32) {
        let t = ui.theme.clone();
        let ph = PHASE_IDS[self.phase];
        let key = if self.phase == 0 { "decode_s" } else { "prefill_s" };
        let pass = res.get(ph).cloned().unwrap_or(Json::Null);
        let layers = arr(res, "layers");
        let total = f(&pass, "wall").max(1e-12);
        let inner = r;
        let has_curve = layers.len() >= 2 && inner.h >= 190.0;
        // The rows take what the stage gives them (no row taller than 110), the line of the
        // layers the rest.
        let flame_h = if has_curve { (inner.h * 0.62).min(3.0 * 110.0 + 44.0) } else { inner.h };
        // Three rows and the line that names the parts under them.
        let row_h = ((flame_h - 44.0) / 3.0).clamp(14.0, 110.0);
        let rows_y = inner.y;
        let width = inner.w;
        let seg = |ui: &mut Ui, x0: f64, dt: f64, depth: usize, c: Color, label: &str, tip: String| {
            let x = (x0 / total) as f32 * width;
            let w = ((dt / total) as f32 * width).max(0.5);
            // Not there yet while the pass is still being drawn.
            let w = w.min(width * grow - x);
            if w <= 0.0 {
                return;
            }
            let rr = ui.at(inner, x, w, rows_y + depth as f32 * (row_h + 4.0), row_h);
            let hover = ui.hover(rr);
            let body = Rect::new(rr.x + 0.75, rr.y, (rr.w - 1.5).max(0.5), rr.h);
            ui.canvas.fill_round_rect(body, (body.w / 2.0).min(5.0), if hover { c.mix(t.ink, 0.25) } else { c });
            if rr.w > ui.text_width(label, 11.0, Font::Medium) + 8.0 {
                ui.label_center(rr, label, 11.0, Font::Medium, t.on_accent);
            }
            ui.tooltip(rr, tip);
        };
        let share = |dt: f64| format!("{:.1}%", dt / total * 100.0);
        seg(ui, 0.0, total, 0, t.series_strong, &tr("Forward pass"), trf("Forward pass · {}", &[&ms(total)]));
        let mut x = 0.0;
        let embed = f(&pass, "embed");
        seg(ui, x, embed, 1, t.palette[4], &tr("Embed"), trf("Embedding · {} ({})", &[&ms(embed), &share(embed)]));
        x += embed;
        let parts = [tr("Mixer"), tr("Feed-forward"), tr("Rest")];
        let colours = [t.palette[0], t.palette[2], t.muted];
        for l in layers {
            let v: Vec<f64> = arr(l, ph).iter().filter_map(Json::as_f64).collect();
            let sum: f64 = v.iter().sum();
            let li = f(l, "layer") as usize;
            seg(ui, x, sum, 1, t.series.with_alpha(0.85), &format!("{li}"), trf("Layer {} ({}) · {} ({})", &[&li, &s(l, "kind"), &ms(sum), &share(sum)]));
            let mut px = x;
            for (k, dt) in v.iter().enumerate().take(3) {
                seg(ui, px, *dt, 2, colours[k], &parts[k], trf("Layer {} · {} {} ({})", &[&li, &parts[k], &ms(*dt), &share(*dt)]));
                px += dt;
            }
            x += sum;
        }
        let head = f(&pass, "head");
        seg(ui, x, head, 1, t.palette[4], &tr("Head"), trf("Final norm and output head · {} ({})", &[&ms(head), &share(head)]));
        x += head;
        // What the clock saw outside the measured parts (calls, allocation).
        let gap = (total - x).max(0.0);
        if gap > 0.0 {
            seg(ui, x, gap, 1, t.track, "", trf("Outside the measured parts · {} ({})", &[&ms(gap), &share(gap)]));
        }
        // The three parts of a layer, named once under the chart.
        let ly = rows_y + 3.0 * (row_h + 4.0) + 4.0;
        let mut lx = 0.0;
        for (k, p) in parts.iter().enumerate() {
            let sw = ui.at(inner, lx, 10.0, ly + 3.0, 10.0);
            ui.canvas.fill_round_rect(sw, 3.0, colours[k]);
            let w = ui.text_width(p, 11.0, Font::Regular) + 24.0;
            ui.label(ui.at(inner, lx + 14.0, w, ly, 16.0), p, 11.0, Font::Regular, t.ink2);
            lx += w + 10.0;
        }
        if !has_curve {
            return;
        }
        // Layer by layer: the time of each as a line over an area; the slowest one beats.
        let area = Rect::new(inner.x + 8.0, ly + 30.0, inner.w - 16.0, (inner.bottom() - ly - 36.0).max(30.0));
        let times: Vec<f64> = layers.iter().map(|l| f(l, key)).collect();
        let peak = times.iter().copied().fold(1e-12, f64::max);
        let slow = times.iter().position(|v| *v >= peak).unwrap_or(0);
        let n = times.len();
        let rtl = ui.state.rtl;
        let at = |k: usize, v: f64| {
            let u = k as f32 / (n - 1) as f32;
            (if rtl { area.right() - area.w * u } else { area.x + area.w * u }, area.bottom() - (v / peak) as f32 * (area.h - 14.0) * grow)
        };
        let mut pts: Vec<(f32, f32)> = times.iter().enumerate().map(|(k, v)| at(k, *v)).collect();
        if rtl {
            pts.reverse();
        }
        ui.canvas.line(area.x, area.bottom(), area.right(), area.bottom(), 1.0, t.border);
        ui.canvas.fill_under(&pts, area.bottom(), t.series.with_alpha(0.14));
        ui.canvas.polyline(&pts, 2.0, t.series);
        let sum: f64 = times.iter().sum::<f64>().max(1e-12);
        for (k, v) in times.iter().enumerate() {
            let (px, py) = at(k, *v);
            let hit = Rect::new(px - (area.w / n as f32 / 2.0).max(5.0), area.y, (area.w / n as f32).max(10.0), area.h);
            let hover = ui.hover(hit);
            if k == slow {
                let beat = 0.5 + 0.5 * (ui.input.time as f32 * 3.0).sin();
                ui.canvas.fill_circle(px, py, 7.0 + 4.0 * beat, t.warning.with_alpha(0.28 - 0.14 * beat));
                ui.canvas.fill_circle(px, py, 4.5, t.warning);
                ui.state.animating = true;
            } else if n <= 48 || hover {
                ui.canvas.fill_circle(px, py, if hover { 4.0 } else { 2.6 }, t.series);
            }
            if hover {
                ui.canvas.line(px, area.y, px, area.bottom(), 1.0, t.border);
            }
            // With few layers there is room to write each one's number and time by its dot.
            if n <= 12 && grow >= 1.0 {
                let text = crate::lang::quantity(&format!("{} · {}", f(&layers[k], "layer") as usize, ms(*v)));
                let w = ui.text_width(&text, 11.0, Font::Medium) + 6.0;
                let lx = (px - w / 2.0).clamp(area.x, area.right() - w);
                ui.label_center(Rect::new(lx, py + 10.0, w, 16.0), &text, 11.0, Font::Medium, t.ink2);
            }
            ui.tooltip(hit, trf("Layer {} ({}) · {} ({})", &[&(f(&layers[k], "layer") as usize), &s(&layers[k], "kind"), &ms(*v), &format!("{:.1}%", v / sum * 100.0)]));
        }
    }
}

impl View for Profiler {
    fn name(&self) -> &'static str {
        mark("Profiler")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Time and memory of every layer of the engine, as a flame chart, checked against the speed bench")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.pending || self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn reset(&mut self) {
        self.job = None;
        self.pending = false;
        self.started = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(r) = self.result() else { return "Profiler: not run yet.".into() };
        let d = r.get("decode").cloned().unwrap_or(Json::Null);
        let p = r.get("prefill").cloned().unwrap_or(Json::Null);
        let mut slow: Vec<(f64, usize)> = arr(r, "layers").iter().map(|l| (f(l, "decode_s"), f(l, "layer") as usize)).collect();
        slow.sort_by(|a, b| b.0.total_cmp(&a.0));
        let b = r.get("bench").cloned().unwrap_or(Json::Null);
        format!(
            "Profiler on {}: prompt {} tokens at {:.1} tok/s, one token {:.3} ms ({:.1} tok/s); layers cover {:.1}% of a token's time; slowest layers {:?}; weights {} B, KV cache {} B at context {}. Speed bench: pp {:.1}, tg {:.1} tok/s (profiler differs by {:+.1}% / {:+.1}%).",
            s(r, "name"), f(&p, "tokens"), f(&p, "tokens_per_second"), f(&d, "wall") * 1e3, f(&d, "tokens_per_second"),
            f(r.get("coverage").unwrap_or(&Json::Null), "decode") * 100.0, slow.iter().take(3).map(|x| x.1).collect::<Vec<_>>(),
            f(r.get("memory").unwrap_or(&Json::Null), "weights_layers"), f(r.get("memory").unwrap_or(&Json::Null), "kv"), f(r, "context"),
            f(&b, "pp"), f(&b, "tg"), f(&b, "pp_diff") * 100.0, f(&b, "tg_diff") * 100.0
        )
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "name, model, context, layers [{layer, kind, prefill [mixer, ff, rest] s, decode [mixer, ff, rest] s, prefill_s, decode_s, weights_mixer, weights_ff, kv_bytes, bandwidth_gbs}], prefill {tokens, embed, head, total, wall, layers_sum, tokens_per_second}, decode {steps, …}, memory {weights_layers, embed, head, kv, process_before, process_after, activations_estimate}, coverage {prefill, decode}, bench {pp, tg, profiler_pp, profiler_tg, pp_diff, tg_diff}, record.");
        vec![
            A::new("run", mark("Profile the model"), "Time one forward pass layer by layer: prompt processing of N tokens and M single-token steps (mean), per layer split into token mixer / feed-forward / rest, with weight bytes, KV cache and bandwidth per layer; then the speed bench on the same sizes for comparison. The run goes to the results history (kind profile).").int("prompt", "Prompt tokens (default 128).").int("generate", "Generated tokens to average (default 16).").bool("bench", "Also run the speed bench (default true).").str("model", "Model name (default the open model; any loaded session).").long().returns("data", data.clone()),
            A::new("phase", mark("Choose a pass"), "Show the flame chart of one new token or of the prompt.").choice("phase", "Which pass.", &PHASE_IDS).req().returns("data", data.clone()),
            A::new("read", mark("Read the profile"), "The last profile, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                if let Some(n) = args.get("prompt").and_then(Json::as_i64) {
                    self.prompt = n.clamp(2, 8192) as f32;
                }
                if let Some(n) = args.get("generate").and_then(Json::as_i64) {
                    self.generate = n.clamp(1, 1024) as f32;
                }
                if let Some(b) = args.get("bench").and_then(Json::as_bool) {
                    self.bench = b;
                }
                if let Some(m) = args.get("model").and_then(Json::as_str) {
                    self.model = m.to_string();
                }
                self.pending = true;
                Some("profiling".into())
            }
            "phase" => {
                self.phase = PHASE_IDS.iter().position(|t| Some(*t) == args.get("phase").and_then(Json::as_str))?;
                Some(format!("showing {}", PHASE_IDS[self.phase]))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = self.result().cloned().unwrap_or_else(|| obj! { "prompt" => self.prompt as i64, "generate" => self.generate as i64 });
        j.insert("phase", PHASE_IDS[self.phase]);
        if let Some(Some(Err(e))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            j.insert("error", e.to_string());
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if !self.started {
            self.started = true;
            if let Some(n) = std::env::var("MODELDIVE_PROFILE_PROMPT").ok().and_then(|v| v.parse().ok()) {
                self.prompt = n;
            }
            if let Some(n) = std::env::var("MODELDIVE_PROFILE_GENERATE").ok().and_then(|v| v.parse().ok()) {
                self.generate = n;
            }
            if let Ok(p) = std::env::var("MODELDIVE_PROFILE_PHASE") {
                self.phase = PHASE_IDS.iter().position(|x| *x == p).unwrap_or(0);
            }
            if std::env::var("MODELDIVE_AUTOSTART").is_ok() {
                self.pending = true;
            }
        }
        let r = super::header(ui, r, &tr("Profiler"), &tr("Where one forward pass spends its time and memory, layer by layer and part by part, measured on this computer and checked against the speed bench."));
        let all = super::eval::contenders(ctx);
        let waiting = ctx.model.as_ref().is_some_and(|m| m.engine.as_ref().is_some_and(|j| j.result.is_none()));
        if self.pending && !waiting && !all.is_empty() {
            self.pending = false;
            self.start(ctx);
        }
        let (bar, rest) = r.take_top(46.0);
        let names: Vec<String> = all.iter().map(|(_, c)| c.name.clone()).collect();
        let chosen = all.iter().position(|(k, c)| *k == self.model || c.name == self.model).unwrap_or(0);
        let dw = (bar.w * 0.28).min(280.0);
        if !names.is_empty() {
            if let Some(k) = ui.dropdown(id("prof-model"), ui.at(bar, 0.0, dw, bar.y + 6.0, 30.0), &names, chosen) {
                self.model = all[k].0.clone();
            }
        }
        let sw = ((bar.w - dw - 300.0) / 2.0).max(80.0);
        let x = dw + 16.0;
        ui.label(ui.at(bar, x, sw, bar.y, 14.0), &trf("{} prompt tokens", &[&(self.prompt as usize)]), 11.0, Font::Regular, t.ink2);
        ui.slider(id("prof-prompt"), ui.at(bar, x, sw, bar.y + 20.0, 20.0), &mut self.prompt, 8.0, 2048.0);
        self.prompt = (self.prompt / 8.0).round() * 8.0;
        ui.label(ui.at(bar, x + sw + 12.0, sw, bar.y, 14.0), &trf("{} new tokens", &[&(self.generate as usize)]), 11.0, Font::Regular, t.ink2);
        ui.slider(id("prof-gen"), ui.at(bar, x + sw + 12.0, sw, bar.y + 20.0, 20.0), &mut self.generate, 1.0, 128.0);
        self.generate = self.generate.round();
        let mut b = self.bench;
        if ui.checkbox(ui.at(bar, bar.w - 270.0, 150.0, bar.y + 10.0, 24.0), &tr("Check with bench"), &mut b) {
            self.bench = b;
        }
        let running = self.job.as_ref().is_some_and(|j| j.result.is_none());
        if ui.button_enabled(ui.at(bar, bar.w - 110.0, 110.0, bar.y + 6.0, 32.0), &if running { tr("Stop") } else { tr("Measure") }, if running { ButtonKind::Normal } else { ButtonKind::Primary }, running || !all.is_empty()) {
            if running {
                if let Some(j) = &self.job {
                    j.progress.cancel();
                }
            } else {
                self.start(ctx);
            }
        }
        if all.is_empty() {
            return super::need_engine(ui, ctx, rest).map(|_| ()).unwrap_or(());
        }
        let Some(job) = self.job.as_mut() else {
            return empty(ui, rest, &tr("Not profiled yet"), &tr("Press Measure: the model reads the prompt once, writes the new tokens one by one, and every layer's time is measured on the way."));
        };
        let res = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, rest, &if msg.is_empty() { tr("Profiling") } else { msg }, k);
            }
            Some(Err(e)) => return error(ui, rest, &e.clone()),
            Some(Ok(j)) => j.clone(),
        };
        let d = res.get("decode").cloned().unwrap_or(Json::Null);
        let p = res.get("prefill").cloned().unwrap_or(Json::Null);
        let mem = res.get("memory").cloned().unwrap_or(Json::Null);
        let bench = res.get("bench").cloned().unwrap_or(Json::Null);
        let cov = res.get("coverage").cloned().unwrap_or(Json::Null);
        // When this result was first seen: the picture grows in from there.
        let now = ui.input.time;
        let born = *self.born.get_or_insert(now);
        let grow = if now > 0.0 { (((now - born) / 0.9).clamp(0.0, 1.0)) as f32 } else { 1.0 };
        let grow = 1.0 - (1.0 - grow).powi(3);
        if grow < 1.0 {
            ui.state.animating = true;
        }
        let n_layers = arr(&res, "layers").len();
        // The picture takes the page; the table of every layer keeps a strip under it.
        let table_h = (n_layers as f32 * 26.0 + 44.0).clamp(96.0, (rest.h * 0.3).max(96.0));
        let (table_r, stage) = rest.take_bottom(table_h);
        let stage = stage.pad(0.0, 0.0, 0.0, 10.0);
        ground(ui, stage);
        // Which pass, then three figures; the rest of the figures are what pointing at them says.
        let mut px = 10.0;
        for (k, name) in PHASES.iter().enumerate() {
            let l = tr(name);
            let w = pill_width(ui, &l);
            if pill(ui, ui.at(stage, px, w, stage.y + 8.0, 28.0), &l, k == self.phase) {
                self.phase = k;
                self.born = Some(now);
            }
            px += w + 4.0;
        }
        let speed = |v: f64| crate::lang::quantity(&if v >= 1000.0 { crate::util::count(v) } else { format!("{v:.1}") });
        let bench_tip = if bench.get("tg").is_some() {
            trf("Speed bench {}: the profiler's speeds differ by {} (prompt) and {} (new tokens).", &[&s(&bench, "config"), &format!("{:+.1}%", f(&bench, "pp_diff") * 100.0), &format!("{:+.1}%", f(&bench, "tg_diff") * 100.0)])
        } else {
            String::new()
        };
        let items = [
            (format!("{} · {}", tr("New tokens/s"), speed(f(&d, "tokens_per_second"))), Some(t.series), bench_tip.clone()),
            (format!("{} · {}", tr("Prompt tok/s"), speed(f(&p, "tokens_per_second"))), None, bench_tip),
            (format!("{} · {}", tr("Weights"), bytes(f(&mem, "weights_layers") + f(&mem, "embed") + f(&mem, "head"))), None, format!("{} · {}", trf("KV cache at {} tokens", &[&f(&res, "context")]), bytes(f(&mem, "kv")))),
            (format!("{} · {:.1}% · {:.1}%", tr("Layers explain"), f(&cov, "decode") * 100.0, f(&cov, "prefill") * 100.0), None, String::new()),
        ];
        chips(ui, stage, px + 8.0, &items);
        let pass = if self.phase == 0 { &d } else { &p };
        let say = if self.phase == 0 { trf("One new token at context {} · {} per token", &[&f(&res, "context"), &ms(f(pass, "wall"))]) } else { trf("{} prompt tokens in one pass · {}", &[&f(pass, "tokens"), &ms(f(pass, "wall"))]) };
        let cap = caption(ui, stage, &say, &say, 10.0);
        self.flame(ui, Rect::new(stage.x + 16.0, stage.y + 50.0, stage.w - 32.0, (cap.y - stage.y - 60.0).max(60.0)), &res, grow);
        let rest = table_r;
        let layers: Vec<Json> = arr(&res, "layers").to_vec();
        let key = if self.phase == 0 { "decode_s" } else { "prefill_s" };
        let total: f64 = layers.iter().map(|l| f(l, key)).sum::<f64>().max(1e-12);
        ui.card(rest);
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Layer"), 0.08), Column::new(mark("Kind"), 0.14), Column::new(mark("Token time"), 0.13), Column::new(mark("Prompt time"), 0.13), Column::new(mark("Share"), 0.1), Column::new(mark("Weights"), 0.14), Column::new(mark("KV cache"), 0.14), Column::new(mark("GB/s"), 0.14)];
        let cell = |k: usize, c: usize| {
            let l = &layers[k];
            match c {
                0 => Value::Num(f(l, "layer"), format!("{}", f(l, "layer"))),
                1 => Value::Text(s(l, "kind").to_string()),
                2 => Value::Num(f(l, "decode_s"), ms(f(l, "decode_s"))),
                3 => Value::Num(f(l, "prefill_s"), ms(f(l, "prefill_s"))),
                4 => Value::Num(f(l, key) / total, format!("{:.1}%", f(l, key) / total * 100.0)),
                5 => Value::Num(f(l, "weights_mixer") + f(l, "weights_ff"), bytes(f(l, "weights_mixer") + f(l, "weights_ff"))),
                6 => Value::Num(f(l, "kv_bytes"), bytes(f(l, "kv_bytes"))),
                _ => Value::Num(f(l, "bandwidth_gbs"), format!("{:.1}", f(l, "bandwidth_gbs"))),
            }
        };
        self.table.draw(ui, ctx, "prof-layers", rest.inset(6.0), &cols, layers.len(), 26.0, &cell, None);
    }
}
