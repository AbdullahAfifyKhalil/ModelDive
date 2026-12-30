//! Upstream (App): what is new in llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX and
//! TFLite against what ModelDive supports (ROADMAP 6n, `engine::upstream`). Opens on the pinned
//! manifest with no network; "Check upstream now" reads public GitHub and PyPI metadata only
//! (never anything about the user or the model) and lists the gaps with severity and links.

use modeldive_core::Json;
use modeldive_engine::upstream::{self, GapKind, Report, Severity};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Theme, Ui};

use super::{ActionSpec, View};
use crate::components::stagecraft as sc;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

const SEVERITIES: &[&str] = &["all", "high", "medium", "low", "info"];

#[derive(Default)]
pub struct Upstream {
    report: Option<Report>,
    job: Option<Job<Report>>,
    /// Index into `SEVERITIES`.
    severity: usize,
    /// A category id, or all.
    category: Option<String>,
    error: Option<String>,
    copied: Option<(String, f64)>,
    /// When the rings began to fill.
    grown: Option<f64>,
}

/// Category titles and effects, translated (the engine keeps them in English for the API).
fn title(id: &str) -> String {
    tr(match id {
        "gguf_types" => mark("GGUF tensor types"),
        "gguf_value_types" => mark("GGUF metadata value types"),
        "gguf_archs" => mark("GGUF architectures"),
        "gguf_pre_tokenizers" => mark("GGUF pre-tokenizers"),
        "safetensors_dtypes" => mark("safetensors dtypes"),
        "transformers_model_types" => mark("transformers model types"),
        "mlx_lm_models" => mark("mlx-lm model types"),
        "diffusers_pipelines" => mark("diffusers pipelines"),
        "onnx_ops" => mark("ONNX operators"),
        "onnx_opset" => mark("ONNX opset versions"),
        "tflite_ops" => mark("TFLite builtin operators"),
        "tflite_types" => mark("TFLite tensor types"),
        _ => mark("Release versions"),
    })
}

fn effect(id: &str) -> String {
    tr(match id {
        "gguf_types" | "safetensors_dtypes" => mark("Listed with shape and bytes, but values cannot be decoded."),
        "gguf_value_types" => mark("The header is read up to the first such key; tensors after it cannot be located."),
        "gguf_archs" => mark("The family is guessed as a causal language model; it may not run."),
        "gguf_pre_tokenizers" => mark("Text is split with the Llama 3 pattern, which can differ from the model's."),
        "transformers_model_types" | "mlx_lm_models" => mark("The family comes from the class name or the weights instead of the model type."),
        "diffusers_pipelines" => mark("Shown as other diffusion instead of its family."),
        "onnx_ops" => mark("The graph opens and is drawn, but a model using this operator cannot run."),
        "onnx_opset" => mark("Operators changed in newer opsets run with the newest reviewed semantics."),
        "tflite_ops" => mark("Shown by number instead of its name."),
        "tflite_types" => mark("Listed as unknown; values are not read."),
        _ => mark("A new release may bring new formats, types or model families: review its notes."),
    })
}

fn severity_name(s: Severity) -> String {
    tr(match s {
        Severity::High => mark("High"),
        Severity::Medium => mark("Medium"),
        Severity::Low => mark("Low"),
        Severity::Info => mark("Info"),
    })
}

fn severity_color(t: &Theme, s: Severity) -> Color {
    match s {
        Severity::High => t.critical,
        Severity::Medium => t.warning,
        Severity::Low => t.series,
        Severity::Info => t.muted,
    }
}

fn kind_name(k: GapKind) -> String {
    tr(match k {
        GapKind::Unsupported => mark("Not supported"),
        GapKind::NewSupported => mark("New, already supported"),
        GapKind::Removed => mark("Removed upstream"),
        GapKind::Release => mark("New release"),
    })
}

impl Upstream {
    fn report(&mut self) -> &Report {
        self.report.get_or_insert_with(upstream::status)
    }

    fn start_check(&mut self) -> bool {
        if self.job.as_mut().is_some_and(|j| j.running()) {
            return false;
        }
        self.error = None;
        self.job = Some(
            Job::spawn(|p| {
                let r = upstream::check(&|f, what| p.set(f, what.to_string()));
                if r.live {
                    Ok(r)
                } else {
                    Err(r.categories.iter().find_map(|c| c.error.clone()).unwrap_or_else(|| "no source could be read".into()))
                }
            })
            .named(&tr("Upstream check")),
        );
        true
    }

    fn pump(&mut self) {
        let Some(j) = self.job.as_mut() else { return };
        if j.running() {
            return;
        }
        match j.done() {
            Some(Ok(r)) => {
                self.report = Some(r.clone());
                self.grown = None;
            }
            Some(Err(e)) => self.error = Some(e.clone()),
            None => return,
        }
        self.job = None;
    }

    fn visible<'a>(&self, r: &'a Report) -> Vec<&'a upstream::Gap> {
        let sev = SEVERITIES[self.severity.min(SEVERITIES.len() - 1)];
        r.gaps.iter().filter(|g| sev == "all" || g.severity.name() == sev).filter(|g| self.category.as_deref().is_none_or(|c| c == g.category)).collect()
    }
}

impl View for Upstream {
    fn name(&self) -> &'static str {
        mark("Upstream")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn hint(&self) -> &'static str {
        mark("What is new upstream (llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX, TFLite) and what ModelDive does not support yet")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let r = self.report.clone().unwrap_or_else(upstream::status);
        format!("Upstream view. {}", r.text(40))
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let r = self.report.clone().unwrap_or_else(upstream::status);
        let mut j = r.to_json();
        j.insert("filter", modeldive_core::obj! { "severity" => SEVERITIES[self.severity], "category" => self.category.clone().map_or(Json::Null, Json::from) });
        if let Some(e) = &self.error {
            j.insert("error", e.clone());
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        const CATS: &[&str] = &["all", "gguf_types", "gguf_value_types", "gguf_archs", "gguf_pre_tokenizers", "safetensors_dtypes", "transformers_model_types", "mlx_lm_models", "diffusers_pipelines", "onnx_ops", "onnx_opset", "tflite_ops", "tflite_types", "releases"];
        vec![
            A::new("status", mark("Upstream gaps"), "What upstream projects list that ModelDive does not support, by category with severity (high: a file opens but values cannot be read; medium: it opens but may not run or is misnamed; low: cosmetic or family detection; info: new releases). From the last check, or from the pinned manifest when nothing was checked. No network.").read_only(),
            A::new("check", mark("Check upstream now"), "Read the current lists from public upstream sources (raw GitHub files of llama.cpp, safetensors, transformers, diffusers, ONNX and TensorFlow; the GitHub API for mlx-lm's model directory and llama.cpp's latest release; PyPI JSON for versions) and diff them with what ModelDive supports. Sends nothing about the user or the model; only runs when called. Uses the network.").long(),
            A::new("filter", mark("Filter upstream gaps"), "Show only gaps of one severity and/or one category in the view (data.gaps is not filtered; use the filter in data to read it).").choice("severity", "Severity to show.", SEVERITIES).choice("category", "Category id.", CATS),
            A::new("roadmap", mark("Upstream gaps as ROADMAP entries"), "The gap list as ROADMAP.md lines (the block `modeldive upstream regen --roadmap` writes under 6n).").read_only().returns("roadmap", crate::catalog::spec::t("string", "Markdown lines.")),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "status" => {
                let r = self.report().clone();
                Some(r.text(60))
            }
            "check" => Some(if self.start_check() { "checking upstream (public GitHub and PyPI metadata)".into() } else { "a check is already running".into() }),
            "filter" => {
                if let Some(s) = args.get("severity").and_then(Json::as_str) {
                    self.severity = SEVERITIES.iter().position(|x| *x == s).unwrap_or(0);
                }
                if let Some(c) = args.get("category").and_then(Json::as_str) {
                    self.category = (c != "all" && upstream::category(c).is_some()).then(|| c.to_string());
                }
                let r = self.report().clone();
                Some(format!("{} gaps shown", self.visible(&r).len()))
            }
            "roadmap" => {
                let r = self.report().clone();
                Some(upstream::roadmap_block(&r))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, _ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Upstream"), &tr("New tensor types, dtypes, architectures, model types, pipelines and operators in the projects ModelDive follows, against what ModelDive supports. Files with values ModelDive does not know still open: what is new is explained where it appears."));
        let mut y = r.y;
        let now = ui.input.time;
        let running = self.job.as_mut().is_some_and(|j| j.running());
        // One row: the check, how fresh the list is, and the level shown.
        let label = tr("Check upstream now");
        let bw = ui.button_width(&label).max(150.0);
        let check = ui.at(r, 0.0, bw, y, 30.0);
        if ui.button_enabled(check, &label, ButtonKind::Primary, !running) {
            self.start_check();
        }
        let private = tr("The check reads public release metadata only (GitHub source files and PyPI versions) and only when you press the button. Nothing about you, this computer or your models is sent.");
        ui.tooltip(check, private.clone());
        let report = self.report().clone();
        let (_, what) = self.job.as_ref().map(|j| j.progress.get()).unwrap_or_default();
        let status = if running {
            let (f, what) = self.job.as_ref().map(|j| j.progress.get()).unwrap_or_default();
            ui.state.animating = true;
            (trf("Checking… {}% · {}", &[&((f * 100.0).round() as i64), &title_for(&what)]), t.muted)
        } else if let Some(e) = &self.error {
            (trf("⚠ The check failed: {}", &[e]), t.critical)
        } else if report.live {
            (trf("Checked {} against the current upstream lists", &[&report.date]), t.good)
        } else {
            let pinned = report.categories.first().map(|c| c.checked.clone()).unwrap_or_default();
            (trf("The list from {}, kept in the app", &[&pinned]), t.muted)
        };
        let opts: Vec<String> = [mark("All"), mark("High"), mark("Medium"), mark("Low"), mark("Info")].iter().map(|s| tr(s)).collect();
        let opt_refs: Vec<&str> = opts.iter().map(String::as_str).collect();
        let seg_w = 360.0_f32.min(r.w);
        let beside = r.w >= bw + 14.0 + 200.0 + seg_w + 12.0;
        let said = ui.at(r, bw + 14.0, (r.w - bw - 14.0 - if beside { seg_w + 12.0 } else { 0.0 }).max(80.0), y, 30.0);
        ui.label(said, &status.0, 13.0, Font::Medium, status.1);
        ui.tooltip(said, if self.error.is_some() { format!("{}\n{private}", status.0) } else { private });
        if !beside {
            y += 36.0;
        }
        if let Some(i) = ui.segmented(ui.at(r, if beside { r.w - seg_w } else { 0.0 }, seg_w, y, 30.0), &opt_refs, self.severity) {
            self.severity = i;
        }
        y += 40.0;
        // The rings fill when the page opens and when a new list arrives.
        let grow = match self.grown {
            Some(from) if now > 0.0 => (((now - from) / 0.9).clamp(0.0, 1.0)) as f32,
            None if now > 0.0 => {
                self.grown = Some(now);
                0.0
            }
            _ => 1.0,
        };
        if grow < 1.0 {
            ui.state.animating = true;
        }
        let grow = 1.0 - (1.0 - grow) * (1.0 - grow);
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        // Every list this app follows as a card: a ring of how much of it is read, and a mark
        // with the number that is not. Choosing one shows only its gaps.
        let n_cards = report.categories.len() + 1;
        let gap = 8.0;
        let big_cols = (((body.w + gap) / (132.0 + gap)).floor() as usize).clamp(1, n_cards);
        let big_rows = n_cards.div_ceil(big_cols);
        let big = big_rows as f32 * (122.0 + gap) <= body.h * 0.55;
        // With nothing missing anywhere, the cards are the page: they grow to fill its height.
        let calm = self.category.is_none() && report.gaps.is_empty();
        let tall = if big && calm { ((body.h - 70.0 + gap) / big_rows as f32 - gap).clamp(122.0, 360.0) } else { 122.0 };
        let rad = ((tall - 74.0) / 2.0).clamp(24.0, 72.0).min((body.w / big_cols as f32 - gap) * 0.36);
        let (cols, card_h) = if big { (big_cols, tall) } else { ((((body.w + gap) / (200.0 + gap)).floor() as usize).clamp(1, n_cards), 44.0) };
        let rows = n_cards.div_ceil(cols);
        let cw = (body.w + gap) / cols as f32 - gap;
        let grid_h = rows as f32 * (card_h + gap);
        let cards = Rect::new(body.x, body.y, body.w, if big { grid_h } else { grid_h.min((body.h * 0.45).max(card_h + gap)) });
        let total_un = report.gaps.iter().filter(|g| g.kind == GapKind::Unsupported).count();
        let all_up: usize = report.categories.iter().map(|c| c.upstream.len()).sum();
        let mut chosen = None;
        let sel = self.category.clone();
        let mut draw_cards = |ui: &mut Ui, a: Rect| -> f32 {
            for k in 0..n_cards {
                let b = ui.at(a, (k % cols) as f32 * (cw + gap), cw, a.y + (k / cols) as f32 * (card_h + gap), card_h);
                if b.bottom() < cards.y || b.y > cards.bottom() {
                    continue;
                }
                // The first card is all of them together.
                let c = k.checked_sub(1).map(|i| &report.categories[i]);
                let (name, ours, up, un, new) = match c {
                    Some(c) => (title(c.id), c.ours.len(), c.upstream.len(), report.gaps.iter().filter(|g| g.category == c.id && g.kind == GapKind::Unsupported).count(), report.gaps.iter().filter(|g| g.category == c.id && g.new).count()),
                    None => (tr("All categories"), all_up - total_un.min(all_up), all_up, total_un, report.gaps.iter().filter(|g| g.new).count()),
                };
                let on = c.map(|c| c.id.to_string()) == sel;
                let hover = ui.hover(b);
                let stale = c.is_some_and(|c| c.error.is_some() && report.live);
                let tint = if un > 0 { c.map_or(t.warning, |c| severity_color(&t, upstream::category(c.id).map_or(Severity::Low, |x| x.severity))) } else if stale { t.warning } else { t.good };
                ui.canvas.fill_round_rect(b, 10.0, if on { t.surface.mix(tint, if t.dark { 0.2 } else { 0.1 }) } else { t.surface });
                ui.canvas.stroke_round_rect(b, 10.0, if on { 1.6 } else { 1.0 }, if on { tint } else { t.border.with_alpha(if hover { 1.0 } else { 0.6 }) });
                // The ring is the share that is not missing (a list of releases has nothing to read).
                let frac = if up == 0 { 1.0 } else { 1.0 - (un as f32 / up as f32).min(1.0) };
                let busy = running && c.is_some_and(|c| c.title == what);
                let count = if ours == 0 && un == 0 { crate::lang::digits(&up.to_string()) } else { format!("{} / {}", crate::lang::digits(&ours.to_string()), crate::lang::digits(&up.to_string())) };
                let scale = ui.canvas.scale;
                if big {
                    let (cx, cy) = (b.x + b.w / 2.0, b.y + ((b.h - 60.0) / 2.0).max(12.0 + rad));
                    ring(ui, cx, cy, rad, (rad * 0.2).max(5.0), frac * grow, tint, busy.then_some(now as f32));
                    ui.label_center(Rect::new(cx - rad, cy - 10.0, rad * 2.0, 20.0), &format!("{}%", crate::lang::digits(&((frac * grow * 100.0).floor() as i64).to_string())), if rad > 40.0 { 16.0 } else { 11.0 }, Font::Bold, t.ink);
                    let lines = ui.text.wrap(&name, b.w - 12.0, 11.5, Font::Medium, scale);
                    for (i, line) in lines.iter().take(2).enumerate() {
                        ui.label_center(Rect::new(b.x + 6.0, b.bottom() - 54.0 + 15.0 * i as f32, b.w - 12.0, 15.0), line, 11.5, if on { Font::Bold } else { Font::Medium }, t.ink);
                    }
                    ui.label_center(Rect::new(b.x + 6.0, b.bottom() - 20.0, b.w - 12.0, 14.0), &count, 10.5, Font::Mono, t.muted);
                } else {
                    let ring_at = ui.at(b, 8.0, 28.0, b.y + 8.0, 28.0);
                    ring(ui, ring_at.x + 14.0, ring_at.y + 14.0, 12.0, 3.5, frac * grow, tint, busy.then_some(now as f32));
                    ui.label(ui.at(b, 44.0, b.w - 50.0 - if un > 0 { 30.0 } else { 0.0 }, b.y + 5.0, 17.0), &name, 12.0, if on { Font::Bold } else { Font::Medium }, t.ink);
                    ui.label(ui.at(b, 44.0, b.w - 50.0, b.y + 23.0, 15.0), &count, 10.5, Font::Mono, t.muted);
                }
                if un > 0 {
                    // How many are not read, as a mark in the corner.
                    let m = ui.at(b, b.w - 34.0, 28.0, b.y + 6.0, 18.0);
                    ui.canvas.fill_round_rect(m, 9.0, tint);
                    ui.label_center(m, &crate::lang::digits(&un.to_string()), 10.5, Font::Bold, t.on_accent);
                }
                let mut tip = format!("{name}\n{}", trf("{} of {} supported · {} not", &[&ours, &up, &un]));
                if new > 0 {
                    tip.push_str(&trf(" · {} new", &[&new]));
                }
                if let Some(c) = c {
                    if !c.live && report.live {
                        tip.push_str(&format!(" · {}", tr("pinned")));
                    }
                    tip.push_str(&format!("\n{}", effect(c.id)));
                }
                if hover {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    ui.tooltip(b, tip);
                }
                if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &name, on) {
                    chosen = Some(c.map(|c| c.id.to_string()));
                }
            }
            grid_h
        };
        if big {
            draw_cards(ui, cards);
        } else {
            ui.scroll(id("upstream-cats"), cards, draw_cards);
        }
        if let Some(c) = chosen {
            self.category = c;
        }
        // What is missing, on the ground under the cards.
        let right = Rect::new(body.x, cards.bottom() + 4.0, body.w, (body.bottom() - cards.bottom() - 4.0).max(40.0));
        sc::ground(ui, right);
        let n = report.counts();
        let mut chips: Vec<(String, Option<Color>, String)> = vec![(self.category.as_deref().map_or_else(|| tr("All categories"), title), Some(t.series), trf("Not supported: {} high · {} medium · {} low", &[&n[0], &n[1], &n[2]]))];
        for (k, s) in [Severity::High, Severity::Medium, Severity::Low].into_iter().enumerate() {
            chips.push((format!("{} {}", severity_name(s), crate::lang::digits(&n[k].to_string())), (n[k] > 0).then(|| severity_color(&t, s)), chips[0].2.clone()));
        }
        // In a low window the chips give way to the sentence or the list.
        let low = right.h < 130.0;
        if !low {
            sc::chips(ui, right, 10.0, &chips);
        }
        let right = right.pad(14.0, if low { 8.0 } else { 44.0 }, 14.0, 8.0);
        let gaps: Vec<upstream::Gap> = self.visible(&report).into_iter().cloned().collect();
        let mut copy = None;
        if gaps.is_empty() {
            // Nothing is missing: say so in one sentence, and show what is read.
            let any = report.gaps.iter().any(|g| self.category.as_deref().is_none_or(|c| c == g.category));
            let say = if any { tr("Nothing missing at this level. Choose All to see the rest.") } else { tr("Nothing is missing here: ModelDive reads every entry these projects list.") };
            let full = self.category.as_deref().map(effect).unwrap_or_default();
            let cap = sc::caption(ui, Rect::new(right.x, right.y, right.w, right.h), &say, &if full.is_empty() { String::new() } else { format!("{say}\n{full}") }, 4.0);
            let room = Rect::new(right.x, right.y, right.w, (cap.y - right.y - 8.0).max(0.0));
            match self.category.as_deref().and_then(|id| report.categories.iter().find(|c| c.id == id)) {
                // One list: every name it holds.
                Some(c) if !any && room.h > 30.0 => {
                    let names: String = c.ours.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ");
                    ui.scroll(id("upstream-gaps"), room, |ui, a| ui.paragraph(Rect::new(a.x, a.y, a.w - 10.0, 20.0), &names, 12.0, Font::Regular, t.ink2) + 8.0);
                }
                // All of them: a tick drawn in a ring.
                _ if !any && room.h > 60.0 => {
                    let (cx, cy, rad) = (room.x + room.w / 2.0, room.y + room.h / 2.0, (room.h * 0.32).clamp(18.0, 54.0));
                    ring(ui, cx, cy, rad, (rad * 0.16).max(3.0), grow, t.good, None);
                    let tick = [(cx - rad * 0.42, cy + rad * 0.02), (cx - rad * 0.1, cy + rad * 0.34), (cx + rad * 0.46, cy - rad * 0.3)];
                    let far = grow * 2.0;
                    let mid = (tick[0].0 + (tick[1].0 - tick[0].0) * far.min(1.0), tick[0].1 + (tick[1].1 - tick[0].1) * far.min(1.0));
                    ui.canvas.line(tick[0].0, tick[0].1, mid.0, mid.1, (rad * 0.16).max(3.0), t.good);
                    if far > 1.0 {
                        let k = far - 1.0;
                        ui.canvas.line(tick[1].0, tick[1].1, tick[1].0 + (tick[2].0 - tick[1].0) * k, tick[1].1 + (tick[2].1 - tick[1].1) * k, (rad * 0.16).max(3.0), t.good);
                    }
                }
                _ => {}
            }
        } else {
            ui.scroll(id("upstream-gaps"), right, |ui, a| {
                let mut yy = a.y;
                if let Some(c) = &self.category {
                    let h = ui.paragraph(Rect::new(a.x, yy, a.w - 10.0, 20.0), &sc::one_sentence(&effect(c)), 12.0, Font::Regular, t.ink2);
                    yy += h + 8.0;
                }
                // Long lists are drawn only where visible.
                let row_h = 24.0;
                for (i, g) in gaps.iter().enumerate() {
                    let ry = yy + i as f32 * row_h;
                    if ry + row_h < right.y || ry > right.bottom() {
                        continue;
                    }
                    let line = Rect::new(a.x, ry, a.w - 10.0, row_h - 4.0);
                    let sc = severity_color(&t, g.severity);
                    let dot = ui.at(line, 0.0, 8.0, ry + 6.0, 8.0);
                    ui.canvas.fill_round_rect(dot, 4.0, sc);
                    ui.label(ui.at(line, 14.0, 64.0, ry, row_h - 4.0), &severity_name(g.severity), 11.0, Font::Medium, sc);
                    let item = if g.new { format!("{}  ★", g.item) } else { g.item.clone() };
                    ui.label(ui.at(line, 80.0, 230.0, ry, row_h - 4.0), &item, 12.0, Font::Bold, t.ink);
                    let what = if self.category.is_none() { format!("{} · {}", title(g.category), kind_name(g.kind)) } else { kind_name(g.kind) };
                    let cw = ui.button_width(&tr("Copy link"));
                    ui.label(ui.at(line, 316.0, (line.w - 316.0 - cw - 6.0).max(40.0), ry, row_h - 4.0), &what, 11.5, Font::Regular, t.muted);
                    let copied = self.copied.as_ref().is_some_and(|(l, at)| *l == g.link && now - at < 1.5);
                    if ui.button(ui.at(line, line.w - cw, cw, ry, row_h - 4.0), &if copied { tr("Copied") } else { tr("Copy link") }, ButtonKind::Ghost) {
                        copy = Some(g.link.clone());
                    }
                }
                yy + gaps.len() as f32 * row_h - a.y + 8.0
            });
        }
        if let Some(link) = copy {
            ui.state.clipboard_out = Some(link.clone());
            self.copied = Some((link, now));
        }
    }
}

/// A ring filled to `frac` from its top, clockwise; `spin` (a time) turns a short piece of it
/// round instead, for something that is being read.
fn ring(ui: &mut Ui, cx: f32, cy: f32, rad: f32, width: f32, frac: f32, c: Color, spin: Option<f32>) {
    use std::f32::consts::TAU;
    let track = ui.theme.border.with_alpha(0.55);
    ui.canvas.stroke_circle(cx, cy, rad, width, track);
    let (from, len) = match spin {
        Some(time) => (time * 4.0, 0.28),
        None => (0.0, frac.clamp(0.0, 1.0)),
    };
    if len <= 0.004 {
        return;
    }
    let n = ((len * 56.0).ceil() as usize).max(2);
    let pts: Vec<(f32, f32)> = (0..=n).map(|k| { let a = from + len * TAU * k as f32 / n as f32 - TAU / 4.0; (cx + a.cos() * rad, cy + a.sin() * rad) }).collect();
    ui.canvas.polyline(&pts, width, c);
}

/// The progress message is the English category title: show it translated.
fn title_for(what: &str) -> String {
    upstream::CATEGORIES.iter().find(|c| c.title == what).map_or_else(|| what.to_string(), |c| title(c.id))
}
