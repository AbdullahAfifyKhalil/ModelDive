//! Upstream (App): what is new in llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX and
//! TFLite against what ModelDive supports (ROADMAP 6n, `engine::upstream`). Opens on the pinned
//! manifest with no network; "Check upstream now" reads public GitHub and PyPI metadata only
//! (never anything about the user or the model) and lists the gaps with severity and links.

use modeldive_core::Json;
use modeldive_engine::upstream::{self, GapKind, Report, Severity};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Theme, Ui};

use super::{ActionSpec, View};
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
            Some(Ok(r)) => self.report = Some(r.clone()),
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
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let label = tr("Check upstream now");
        let bw = ui.button_width(&label).max(150.0);
        if ui.button_enabled(ui.at(r, 0.0, bw, y, 30.0), &label, ButtonKind::Primary, !running) {
            self.start_check();
        }
        let report = self.report().clone();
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
        ui.label(ui.at(r, bw + 14.0, (r.w - bw - 14.0).max(80.0), y, 30.0), &status.0, 13.0, Font::Medium, status.1);
        y += 36.0;
        y += ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), y, 20.0), &tr("The check reads public release metadata only (GitHub source files and PyPI versions) and only when you press the button. Nothing about you, this computer or your models is sent."), 12.0, Font::Regular, t.muted) + 10.0;
        let n = report.counts();
        ui.label(ui.at(r, 0.0, r.w, y, 20.0), &trf("Not supported: {} high · {} medium · {} low", &[&n[0], &n[1], &n[2]]), 13.5, Font::Bold, t.ink);
        y += 28.0;
        let opts: Vec<String> = [mark("All"), mark("High"), mark("Medium"), mark("Low"), mark("Info")].iter().map(|s| tr(s)).collect();
        let opt_refs: Vec<&str> = opts.iter().map(String::as_str).collect();
        if let Some(i) = ui.segmented(ui.at(r, 0.0, 420.0_f32.min(r.w), y, 28.0), &opt_refs, self.severity) {
            self.severity = i;
        }
        y += 40.0;
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let (left, right) = if body.w > 760.0 { (Rect::new(body.x, body.y, 330.0, body.h), Rect::new(body.x + 346.0, body.y, body.w - 346.0, body.h)) } else { (Rect::new(body.x, body.y, body.w, 190.0_f32.min(body.h)), Rect::new(body.x, body.y + 200.0, body.w, (body.h - 200.0).max(40.0))) };
        // Categories: click one to filter.
        let mut chosen = None;
        ui.scroll(id("upstream-cats"), left, |ui, a| {
            let mut yy = a.y;
            let all = self.category.is_none();
            let row = Rect::new(a.x, yy, a.w - 8.0, 26.0);
            if all {
                ui.canvas.fill_round_rect(row, 6.0, t.wash);
            }
            ui.label(row.inset(6.0), &tr("All categories"), 12.5, if all { Font::Bold } else { Font::Medium }, t.ink);
            if ui.clicked(row) {
                chosen = Some(None);
            }
            yy += 30.0;
            for c in &report.categories {
                let un = report.gaps.iter().filter(|g| g.category == c.id && g.kind == GapKind::Unsupported).count();
                let new = report.gaps.iter().filter(|g| g.category == c.id && g.new).count();
                let row = Rect::new(a.x, yy, a.w - 8.0, 40.0);
                let on = self.category.as_deref() == Some(c.id);
                if on {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                }
                ui.label(ui.at(row, 6.0, row.w - 12.0, row.y + 3.0, 18.0), &title(c.id), 12.5, if on { Font::Bold } else { Font::Medium }, t.ink);
                let mut line = trf("{} of {} supported · {} not", &[&c.ours.len(), &c.upstream.len(), &un]);
                if new > 0 {
                    line.push_str(&trf(" · {} new", &[&new]));
                }
                if !c.live && report.live {
                    line.push_str(&format!(" · {}", tr("pinned")));
                }
                let col = if c.error.is_some() && report.live { t.warning } else { t.muted };
                ui.label(ui.at(row, 6.0, row.w - 12.0, row.y + 21.0, 16.0), &line, 11.0, Font::Regular, col);
                if ui.clicked(row) {
                    chosen = Some(Some(c.id.to_string()));
                }
                yy += 44.0;
            }
            yy - a.y
        });
        if let Some(c) = chosen {
            self.category = c;
        }
        // Gaps.
        let gaps: Vec<upstream::Gap> = self.visible(&report).into_iter().cloned().collect();
        let now = ui.input.time;
        let mut copy = None;
        ui.scroll(id("upstream-gaps"), right, |ui, a| {
            let mut yy = a.y;
            if let Some(c) = &self.category {
                let h = ui.paragraph(Rect::new(a.x, yy, a.w - 10.0, 20.0), &effect(c), 12.0, Font::Regular, t.ink2);
                yy += h + 8.0;
            }
            if gaps.is_empty() {
                // Nothing is missing: say so, and show what is read.
                let any = report.gaps.iter().any(|g| self.category.as_deref().is_none_or(|c| c == g.category));
                if any {
                    ui.label(Rect::new(a.x, yy, a.w, 20.0), &tr("Nothing missing at this level. Choose All to see the rest."), 13.0, Font::Regular, t.ink2);
                    return yy + 30.0 - a.y;
                }
                yy += ui.paragraph(Rect::new(a.x, yy, a.w - 10.0, 40.0), &tr("Nothing is missing here: ModelDive reads every entry these projects list."), 14.0, Font::Bold, t.ink) + 14.0;
                for c in report.categories.iter().filter(|c| self.category.as_deref().is_none_or(|x| x == c.id)) {
                    ui.label(Rect::new(a.x, yy, a.w - 10.0, 18.0), &title(c.id), 12.5, Font::Bold, t.ink);
                    yy += 22.0;
                    let all = self.category.is_some();
                    let shown = if all { c.ours.len() } else { c.ours.len().min(12) };
                    let mut names: String = c.ours.iter().take(shown).map(|s| s.to_string()).collect::<Vec<_>>().join(", ");
                    if shown < c.ours.len() {
                        names.push_str(&trf(" and {} more", &[&(c.ours.len() - shown)]));
                    }
                    yy += ui.paragraph(Rect::new(a.x, yy, a.w - 10.0, 20.0), &names, 12.0, Font::Regular, t.ink2) + 14.0;
                }
                return yy - a.y;
            }
            // Long lists are drawn only where visible.
            let row_h = 24.0;
            for (i, g) in gaps.iter().enumerate() {
                let ry = yy + i as f32 * row_h;
                if ry + row_h < right.y || ry > right.bottom() {
                    continue;
                }
                let sc = severity_color(&t, g.severity);
                ui.canvas.fill_round_rect(Rect::new(a.x, ry + 6.0, 8.0, 8.0), 4.0, sc);
                ui.label(Rect::new(a.x + 14.0, ry, 64.0, row_h - 4.0), &severity_name(g.severity), 11.0, Font::Medium, sc);
                let item = if g.new { format!("{}  ★", g.item) } else { g.item.clone() };
                ui.label(Rect::new(a.x + 80.0, ry, 230.0, row_h - 4.0), &item, 12.0, Font::Bold, t.ink);
                let what = if self.category.is_none() { format!("{} · {}", title(g.category), kind_name(g.kind)) } else { kind_name(g.kind) };
                let cw = ui.button_width(&tr("Copy link"));
                ui.label(Rect::new(a.x + 316.0, ry, (a.w - 316.0 - cw - 16.0).max(40.0), row_h - 4.0), &what, 11.5, Font::Regular, t.muted);
                let copied = self.copied.as_ref().is_some_and(|(l, at)| *l == g.link && now - at < 1.5);
                if ui.button(Rect::new(a.right() - cw - 10.0, ry, cw, row_h - 4.0), &if copied { tr("Copied") } else { tr("Copy link") }, ButtonKind::Ghost) {
                    copy = Some(g.link.clone());
                }
            }
            yy + gaps.len() as f32 * row_h - a.y + 8.0
        });
        if let Some(link) = copy {
            ui.state.clipboard_out = Some(link.clone());
            self.copied = Some((link, now));
        }
    }
}

/// The progress message is the English category title: show it translated.
fn title_for(what: &str) -> String {
    upstream::CATEGORIES.iter().find(|c| c.title == what).map_or_else(|| what.to_string(), |c| title(c.id))
}
