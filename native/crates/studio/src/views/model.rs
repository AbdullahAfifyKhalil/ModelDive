//! Views of the file itself: what it is, its tensors, its architecture, its health, its experts.

use crate::lang::{mark, tr, tr_dyn, trf};
use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::{Json, Source};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, id2, ButtonKind, Font, Ui};

use super::{empty, error, header, pairs, stat, working, View};
use crate::jobs::Job;
use crate::util::{self, arr, f, floats, s};
use crate::Ctx;

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Overview {
    config_open: bool,
    /// The registry's verdict for the open model (path, match), worked out once per model.
    family: Option<(String, modeldive_engine::family::Match)>,
    contents: Option<(String, Json, Json)>,
    /// A diffusion pipeline's components (path, rows), worked out once per model.
    pipe: Option<(String, Vec<super::model_pipe::Component>)>,
    /// Cached disk size (path, bytes), worked out once per model (avoids per-frame directory walks).
    disk: Option<(String, f64)>,
}

/// The family of the open source: its folder's small files plus its tensors and metadata.
pub fn family_of(source: &dyn Source) -> modeldive_engine::family::Match {
    use modeldive_engine::family;
    let mut e = family::evidence_for_path(source.path());
    family::add_source(&mut e, source);
    family::detect_from(&e)
}

/// Bytes on disk: the tensors' bytes, or the file itself when the format keeps none we can see.
fn disk_bytes(tensor_bytes: f64, path: &std::path::Path) -> f64 {
    if tensor_bytes > 0.0 {
        return tensor_bytes;
    }
    let len = |p: &std::path::Path| std::fs::metadata(p).map(|m| if m.is_file() { m.len() } else { 0 }).unwrap_or(0);
    if path.is_dir() {
        std::fs::read_dir(path).map(|rd| rd.flatten().take(2000).map(|e| len(&e.path())).sum::<u64>()).unwrap_or(0) as f64
    } else {
        len(path) as f64
    }
}

/// Where a clue came from, in the user's language (file names and keys stay as they are).
fn clue_source(source: &str) -> String {
    match source {
        "Hub pipeline tag" => tr("Hub pipeline tag"),
        "Hub library" => tr("Hub library"),
        "Hub tags" => tr("Hub tags"),
        "files" => tr("Files"),
        "ONNX operators" => tr("ONNX operators"),
        "tensor names" => tr("Tensor names"),
        "config.json experts" => tr("Experts in config.json"),
        "open_clip config" => tr("open_clip configuration"),
        other => other.to_string(),
    }
}

/// The registry card: family, what it is, whether it runs, the evidence and the glossary terms.
fn draw_family(ui: &mut Ui, ctx: &mut Ctx, r: Rect, m: &modeldive_engine::family::Match) -> f32 {
    use modeldive_engine::family::Run;
    let t = ui.theme.clone();
    let shown: Vec<_> = m.evidence.iter().take(6).collect();
    let h = 168.0 + shown.len().max(1) as f32 * 19.0 + if m.against.is_empty() { 0.0 } else { 19.0 };
    let inner = ui.panel(Rect::new(r.x, r.y, r.w, h), &tr("Model family"));
    let name = crate::lang::tr_dyn(m.family.name);
    ui.label(ui.at(inner, 0.0, inner.w * 0.7, inner.y, 22.0), &name, 15.0, Font::Medium, t.ink);
    let sure = trf("{}% confidence", &[&format!("{:.0}", m.confidence * 100.0)]);
    let sw = ui.text_width(&sure, 12.0, Font::Medium) + 4.0;
    ui.label(ui.at(inner, inner.w - sw, sw, inner.y + 2.0, 18.0), &sure, 12.0, Font::Medium, if m.confidence >= 0.7 { t.good } else { t.warning });
    ui.label(ui.at(inner, 0.0, inner.w, inner.y + 24.0, 20.0), &crate::lang::tr_dyn(m.family.description), 12.5, Font::Regular, t.ink2);
    let (run, color) = match m.family.run {
        Run::Yes(note) => (trf("Runs in ModelDive: {}", &[&crate::lang::tr_dyn(note)]), t.good),
        Run::Partly(note) => (trf("Runs in part: {}", &[&crate::lang::tr_dyn(note)]), t.warning),
        Run::InspectOnly => (tr("Inspect only — runner not built yet"), t.muted),
    };
    ui.label(ui.at(inner, 0.0, inner.w, inner.y + 46.0, 20.0), &run, 12.5, Font::Medium, color);
    let mut y = inner.y + 74.0;
    if shown.is_empty() {
        ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &tr("No evidence: no configuration, card or recognisable tensor names"), 12.0, Font::Regular, t.muted);
        y += 19.0;
    }
    for c in &shown {
        let line = format!("• {}: {}", clue_source(c.source), c.value);
        ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &line, 12.0, Font::Mono, t.muted);
        y += 19.0;
    }
    if !m.against.is_empty() {
        let line = trf("Clues pointing elsewhere: {}", &[&m.against.len()]);
        ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &line, 11.5, Font::Regular, t.muted);
    }
    y += 22.0;
    // Glossary terms that explain the family open in the Tutorial.
    let mut x = 0.0;
    for id in m.family.terms {
        let Some(term) = crate::glossary::TERMS.iter().find(|g| g.id == *id) else { continue };
        let label = crate::lang::tr_dyn(term.name);
        let w = ui.text_width(&label, 12.0, Font::Medium) + 18.0;
        if x + w > inner.w {
            break;
        }
        if ui.button(ui.at(inner, x, w, y, 22.0), &label, ButtonKind::Link) {
            ctx.open_in(mark("Tutorial"), crate::workspace::Target { term: Some(id.to_string()), ..Default::default() });
        }
        x += w + 6.0;
    }
    h + 12.0
}

fn brief(j: &Json) -> String {
    j.to_compact().chars().take(1500).collect()
}

impl View for Overview {
    fn name(&self) -> &'static str {
        mark("Overview")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("What this file is: size, number types, kind of model and its settings")
    }
    fn context(&self, ctx: &Ctx) -> String {
        ctx.model.as_ref().map(|m| format!("Overview of {}: {}", m.name(), brief(&m.summary))).unwrap_or_default()
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("read", mark("Read the overview"), "The open model's summary as the Overview shows it: name, path, size on disk, kind, architecture, parameters, number types, its settings.").read_only().returns("data", crate::catalog::spec::t("object", "name, path, kind, disk_bytes, summary (the full summary object).")),
            A::new("settings", mark("Show all settings"), "Show every setting of the model's config in the Overview (or only the first 14).").bool("all", "Show all.").req(),
            A::new("term", mark("Explain a term"), "Open the Tutorial's glossary card for a term the Overview links (e.g. attention, quantization).").str("term", "The glossary term id.").req(),
            A::new("live", mark("Watch it run"), "Open Live network, which runs the model step by step (for networks)."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "read" => Some("read".into()),
            "settings" => {
                self.config_open = args.get("all").and_then(Json::as_bool)?;
                Some(if self.config_open { "showing every setting".into() } else { "showing the first settings".into() })
            }
            "term" => {
                let term = args.get("term").and_then(Json::as_str)?.to_string();
                ctx.open_in(mark("Tutorial"), crate::workspace::Target { term: Some(term.clone()), ..Default::default() });
                Some(format!("explaining {term}"))
            }
            "live" => {
                ctx.open_in(mark("Live network"), crate::workspace::Target::new());
                Some("opening Live network".into())
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let Some(m) = ctx.model.as_ref() else { return Json::Null };
        modeldive_core::obj! { "name" => m.name(), "path" => m.path.display().to_string(), "kind" => crate::catalog::spec::kind_slug(m.kind), "disk_bytes" => disk_bytes(f(&m.summary, "bytes"), &m.path), "summary" => m.summary.clone() }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(m) = ctx.model.as_ref() else { return };
        let t = ui.theme.clone();
        let sm = m.summary.clone();
        let name = m.name();
        let path = m.path.display().to_string();
        let disk = if self.disk.as_ref().is_none_or(|(p, _)| *p != path) {
            let b = disk_bytes(f(&sm, "bytes"), &m.path);
            self.disk = Some((path.clone(), b));
            b
        } else {
            self.disk.as_ref().map_or(0.0, |(_, b)| *b)
        };
        let remote_line = m.remote.as_ref().map(|r| r.read_line());
        let (run_kind, run_contrastive) = (m.kind, m.contrastive);
        let config_open = &mut self.config_open;
        if self.family.as_ref().is_none_or(|(p, _)| *p != path) {
            self.family = Some((path.clone(), family_of(m.source.as_ref())));
        }
        let family = self.family.as_ref().map(|(_, f)| f.clone());
        if self.contents.as_ref().is_none_or(|(p, _, _)| *p != path) {
            // Only what the contents panel reads: notices of opaque files and tree summaries.
            let meta = m.source.metadata();
            let keep = meta.get("notice").is_some();
            let extras = m.source.extras();
            let trees = extras.get("trees").is_some();
            self.contents = Some((path.clone(), if keep { meta } else { Json::object() }, if trees { extras } else { Json::object() }));
        }
        if self.pipe.as_ref().is_none_or(|(p, _)| *p != path) {
            self.pipe = Some((path.clone(), super::model_pipe::components(m.source.as_ref())));
        }
        let pipe_rows = self.pipe.as_ref().map(|(_, r)| r.clone()).unwrap_or_default();
        let (meta, extras) = self.contents.as_ref().map(|(_, a, b)| (a.clone(), b.clone())).unwrap_or_default();
        ui.scroll(id("overview"), r, |ui, area| {
            let body = header(ui, area, &name, &path);
            let mut y = body.y;
            let cards = Rect::new(body.x, y, body.w, 64.0).columns(4, 12.0);
            // Each number opens the view that explains it.
            crate::components::stat_link(ui, ctx, cards[0], &tr("Parameters"), &util::count(f(&sm, "params")), mark("Architecture"));
            crate::components::stat_link(ui, ctx, cards[1], &tr("Size on disk"), &util::bytes(disk), mark("Hardware"));
            crate::components::stat_link(ui, ctx, cards[2], &tr("Tensors"), &util::thousands(f(&sm, "tensor_count") as u64), mark("Tensors"));
            crate::components::stat_link(ui, ctx, cards[3], &tr("Format"), &s(&sm, "format").to_uppercase(), mark("Health"));
            y += 80.0;

            // Prominent Live & Deep-Dive quick-launch bar at the top of Overview (both Simple & Advanced).
            {
                let has_learn = ctx.settings.has_module(crate::settings::WorkspaceModule::Learn);
                let actions: [(&str, &str); 7] = [
                    (mark("Watch Live"), "Live"),
                    (mark("3-D World"), "3-D world"),
                    (mark("Headset"), "Headset"),
                    (mark("Logit Lens"), "Logit lens"),
                    (mark("Attention"), "Attention"),
                    (mark("Chat"), "Chat"),
                    (mark("Interactive Tutorial"), "Tutorial"),
                ];
                let shown: Vec<(String, &'static str, f32)> = actions
                    .iter()
                    .filter(|&&(_, v)| (v != "Tutorial" || (ctx.settings.is_simple() && has_learn)) && (ctx.views_here.contains(&v) || (v == "Tutorial" && ctx.settings.is_simple() && has_learn)))
                    .map(|&(k, v)| {
                        let l = tr(k);
                        let w = ui.button_width(&l) + 4.0;
                        (l, v, w)
                    })
                    .collect();
                if !shown.is_empty() {
                    let tot: f32 = shown.iter().map(|(_, _, w)| *w).sum::<f32>() + (shown.len().saturating_sub(1)) as f32 * 8.0;
                    let mut open_v: Option<&'static str> = None;
                    crate::components::hstrip(ui, id("overview-quick-bar"), Rect::new(body.x, y, body.w, 32.0), tot, t.page, |ui, sr, sx| {
                        let mut ax = 0.0f32;
                        for (i, (lbl, view_name, bw)) in shown.iter().enumerate() {
                            if ui.button(ui.at(sr, ax - sx, *bw, sr.y + 1.0, 30.0), lbl, if i == 0 { ButtonKind::Primary } else { ButtonKind::Normal }) {
                                open_v = Some(*view_name);
                            }
                            ax += *bw + 8.0;
                        }
                    });
                    if let Some(v) = open_v {
                        let target = if v == "Live" {
                            crate::workspace::Target { run: true, ..Default::default() }
                        } else {
                            crate::workspace::Target::new()
                        };
                        ctx.open_in(v, target);
                    }
                    y += 42.0;
                }
            }

            // Number types, as one bar split by share of parameters.
            let dtypes = arr(&sm, "dtypes").to_vec();
            let total: f64 = dtypes.iter().map(|d| f(d, "params")).sum::<f64>().max(1.0);
            let card = Rect::new(body.x, y, body.w, 92.0);
            let inner = ui.panel(card, &tr("Number types"));
            let mut x = inner.x;
            for (i, d) in dtypes.iter().enumerate() {
                let w = (f(d, "params") / total) as f32 * inner.w;
                let c = t.palette[i % 8];
                ui.canvas.fill_round_rect(Rect::new(x, inner.y, (w - 2.0).max(2.0), 10.0), 3.0, c);
                ui.tooltip(Rect::new(x, inner.y, w, 10.0), trf("{}: {} parameters, {}", &[&s(d, "dtype"), &util::count(f(d, "params")), &util::bytes(f(d, "bytes"))]));
                x += w;
            }
            let mut lx = inner.x;
            for (i, d) in dtypes.iter().enumerate() {
                let label = format!("{}  {:.0}%", s(d, "dtype"), f(d, "params") / total * 100.0);
                ui.canvas.fill_circle(lx + 5.0, inner.y + 31.0, 4.0, t.palette[i % 8]);
                let w = ui.text_width(&label, 12.0, Font::Regular);
                ui.label(Rect::new(lx + 14.0, inner.y + 22.0, w + 4.0, 18.0), &label, 12.0, Font::Regular, t.ink2);
                lx += w + 30.0;
            }
            y += 104.0;

            // Diffusion pipelines: one row per component.
            y += super::model_pipe::draw(ui, ctx, Rect::new(body.x, y, body.w, 0.0), &pipe_rows);
            // The paradigm registry's family, its evidence and whether it runs.
            if let Some(fm) = &family {
                y += draw_family(ui, ctx, Rect::new(body.x, y, body.w, 0.0), fm);
            }
            // Unknown files and vendor binaries: what can be said, and the first bytes.
            y += draw_contents(ui, Rect::new(body.x, y, body.w, 0.0), &meta, &extras);
            // Tabular models: predicting a row is the main thing to do with them.
            let tabular = extras.get("trees").is_some() || family.as_ref().is_some_and(|fm| fm.family.id == "classical");
            if tabular {
                let label = tr("Predict a row");
                let w = ui.button_width(&label) + 24.0;
                let b = Rect::new(body.x, y, w, 32.0);
                if ui.button(b, &label, ButtonKind::Primary) {
                    ctx.open_in(mark("Live network"), crate::workspace::Target::new());
                }
                ui.tooltip(b, tr("Type values or pick a CSV row and see the path through every tree, each feature's part and the decision boundary"));
                ui.label(Rect::new(b.right() + 12.0, y + 8.0, body.w - w - 12.0, 18.0), &tr("in Live network: the input as an editable table row"), 12.0, Font::Regular, ui.theme.muted);
                y += 44.0;
            }

            // What kind of model, and why we think so + Memory needed to run.
            let kind = sm.get("kind").cloned().unwrap_or_default();
            let evidence: Vec<String> = arr(&kind, "evidence").iter().filter_map(Json::as_str).map(String::from).collect();
            let mut mem_rows = vec![(tr("Weights"), util::bytes(f(&sm, "bytes")))];
            mem_rows.extend(super::hardware::run_memory_rows(run_kind, run_contrastive, &sm));
            match &remote_line {
                // On Hugging Face: what has been read so far, small files included.
                Some(line) => mem_rows.push((tr("On Hugging Face"), line.clone())),
                None => mem_rows.push((tr("Weights are read from disk as needed"), "".into())),
            }
            let kh = (70.0 + evidence.len() as f32 * 20.0).max(52.0 + mem_rows.len() as f32 * 26.0).max(150.0);
            let cols = Rect::new(body.x, y, body.w, kh).columns(2, 12.0);
            let inner = ui.panel(cols[0], &tr("Kind"));
            // The modality guess knows LLMs and media models; otherwise the registry's family speaks.
            let fam = family.as_ref().map(|f| f.family).filter(|f| f.id != "unknown");
            let unknown_kind = matches!(s(&kind, "label"), "" | "Unknown model type");
            let (title, sub) = match fam {
                Some(f) if unknown_kind => (crate::lang::tr_dyn(f.name), format!("{} · {}", s(&sm, "format"), crate::lang::tr_dyn(f.description))),
                _ => (crate::lang::tr_dyn(s(&kind, "label")), format!("{} · {}", s(&kind, "modality"), s(&kind, "architecture"))),
            };
            ui.label(Rect::new(inner.x, inner.y, inner.w, 22.0), &title, 15.0, Font::Medium, t.ink);
            ui.label(Rect::new(inner.x, inner.y + 22.0, inner.w, 20.0), &sub, 12.5, Font::Regular, t.ink2);
            for (i, e) in evidence.iter().enumerate() {
                ui.label(Rect::new(inner.x, inner.y + 48.0 + i as f32 * 20.0, inner.w, 18.0), &format!("• {e}"), 12.0, Font::Regular, t.muted);
            }
            // Memory needed to run, from the config.
            let inner = ui.panel(cols[1], &tr("Memory to run"));
            pairs(ui, inner, &mem_rows);
            y += kh + 12.0;

            // Settings.
            let cfg = sm.get("config").cloned().unwrap_or_default();
            let mut items: Vec<(String, String)> = cfg.as_object().unwrap_or(&[]).iter().map(|(k, v)| (k.clone(), short(v))).collect();
            if items.is_empty() {
                items = sm.get("metadata").and_then(Json::as_object).unwrap_or(&[]).iter().map(|(k, v)| (k.clone(), short(v))).collect();
            }
            let cfg_limit = if ctx.settings.is_simple() { 6 } else { 14 };
            let shown = if *config_open { items.len() } else { items.len().min(cfg_limit) };
            let ch = 44.0 + shown as f32 * 26.0 + if items.len() > cfg_limit { 34.0 } else { 0.0 };
            let card = Rect::new(body.x, y, body.w, ch);
            let inner = ui.panel(card, &tr("Settings"));
            pairs(ui, inner, &items[..shown]);
            if items.len() > cfg_limit {
                let label = if *config_open { tr("Show fewer") } else { trf("Show all {}", &[&items.len()]) };
                if ui.button(Rect::new(inner.x, inner.y + shown as f32 * 26.0 + 6.0, 140.0, 22.0), &label, ButtonKind::Link) {
                    *config_open = !*config_open;
                }
            }
            y += ch + 20.0;
            y - area.y
        });
    }
}

/// The notice, vendor hints, strings and hex of a file whose weights cannot be read, and the
/// summary of tree ensembles. Returns the height used (0 when there is nothing to say).
fn draw_contents(ui: &mut Ui, r: Rect, meta: &Json, extras: &Json) -> f32 {
    let t = ui.theme.clone();
    let mut h = 0.0;
    if let Some(notice) = meta.get("notice").and_then(Json::as_str) {
        let compiled = meta.get("compiled").and_then(Json::as_bool).unwrap_or(false);
        let hex: Vec<&str> = meta.get("hex").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).take(16).collect();
        let found: Vec<&str> = meta.get(if compiled { "hints" } else { "strings" }).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).take(24).collect();
        let lines = 3 + hex.len() + found.len().div_ceil(3);
        let card = Rect::new(r.x, r.y, r.w, 44.0 + lines as f32 * 18.0 + 24.0);
        let inner = ui.panel(card, &if compiled { tr("Compiled for one device") } else { tr("Unrecognised file") });
        let mut y = inner.y;
        ui.label(Rect::new(inner.x, y, inner.w, 20.0), &tr_dyn(notice), 13.5, Font::Medium, t.ink);
        y += 24.0;
        if compiled {
            let vendor = meta.get("vendor").and_then(Json::as_str).unwrap_or("?");
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &trf("Vendor: {} · the weights and layers are packed for that runtime; only its own tools can read them.", &[&vendor]), 12.0, Font::Regular, t.ink2);
            y += 22.0;
        }
        if !found.is_empty() {
            ui.label(Rect::new(inner.x, y, inner.w, 16.0), &if compiled { tr("Readable hints (versions, devices, inputs)") } else { tr("Readable strings") }, 11.0, Font::Bold, t.muted);
            y += 18.0;
            for chunk in found.chunks(3) {
                let cols = Rect::new(inner.x, y, inner.w, 18.0).columns(3, 10.0);
                for (c, s) in cols.iter().zip(chunk) {
                    ui.label(*c, s, 11.0, Font::Mono, t.ink2);
                    ui.tooltip(*c, s.to_string());
                }
                y += 18.0;
            }
        }
        ui.label(Rect::new(inner.x, y + 4.0, inner.w, 16.0), &tr("First bytes"), 11.0, Font::Bold, t.muted);
        y += 22.0;
        for line in hex {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), line, 11.0, Font::Mono, t.ink2);
            y += 18.0;
        }
        h += card.h + 12.0;
    }
    if let Some(trees) = extras.get("trees").and_then(Json::as_f64) {
        let nodes = extras.get("tree_nodes").and_then(Json::as_f64).unwrap_or(0.0);
        let gain: Vec<f64> = extras.get("feature_gain").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        let splits: Vec<f64> = extras.get("feature_splits").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        let metric = if gain.iter().any(|&g| g > 0.0) { &gain } else { &splits };
        let mut order: Vec<usize> = (0..metric.len()).filter(|&i| metric[i] > 0.0).collect();
        order.sort_by(|a, b| metric[*b].total_cmp(&metric[*a]));
        order.truncate(8);
        let card = Rect::new(r.x, r.y + h, r.w, 96.0 + order.len() as f32 * 20.0);
        let inner = ui.panel(card, &tr("Trees"));
        ui.label(Rect::new(inner.x, inner.y, inner.w, 20.0), &trf("{} trees, {} nodes", &[&util::thousands(trees as u64), &util::thousands(nodes as u64)]), 13.5, Font::Medium, t.ink);
        let title = if std::ptr::eq(metric, &gain) { tr("Most important features (total gain)") } else { tr("Most important features (splits)") };
        ui.label(Rect::new(inner.x, inner.y + 24.0, inner.w, 16.0), &title, 11.0, Font::Bold, t.muted);
        let top = order.first().map_or(1.0, |&i| metric[i]).max(1e-12);
        let names: Vec<&str> = extras.get("feature_names").and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_str().unwrap_or("")).collect();
        for (k, &i) in order.iter().enumerate() {
            let y = inner.y + 44.0 + k as f32 * 20.0;
            let name = names.get(i).filter(|n| !n.is_empty()).map_or_else(|| format!("f{i}"), |n| n.to_string());
            ui.label(Rect::new(inner.x, y, 150.0, 18.0), &name, 11.5, Font::Mono, t.ink2);
            let w = (inner.w - 290.0).max(0.0) * (metric[i] / top) as f32;
            ui.canvas.fill_round_rect(Rect::new(inner.x + 154.0, y + 4.0, w.max(2.0), 10.0), 3.0, t.palette[0]);
            ui.label_right(Rect::new(inner.x, y, inner.w, 18.0), &format!("{:.4}", metric[i]), 11.0, Font::Mono, t.muted);
        }
        h += card.h + 12.0;
    }
    h
}

fn short(v: &Json) -> String {
    let s = match v {
        Json::Str(s) => s.clone(),
        other => other.to_compact(),
    };
    if s.chars().count() > 120 {
        s.chars().take(117).collect::<String>() + "…"
    } else {
        s
    }
}

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Tensors {
    filter: String,
    table: crate::components::table::Table,
    jobs: HashMap<(String, &'static str), Job<Json>>,
    tab: usize,
}

fn analysis_job(source: Arc<dyn Source>, name: String, kind: &'static str) -> Job<Json> {
    Job::spawn(move |_| {
        let r = match kind {
            "stats" => modeldive_analysis::stats::analyze(source.as_ref(), &name),
            "preview" => modeldive_analysis::preview::analyze(source.as_ref(), &name),
            _ => modeldive_analysis::spectral::analyze(source.as_ref(), &name),
        };
        r.map_err(|e| e.to_string())
    })
}

/// The layer a tensor belongs to, read from its name ("model.layers.12.mlp…", "blk.12.attn…").
pub fn layer_of(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    parts.windows(2).find(|w| matches!(w[0], "layers" | "layer" | "blk" | "h" | "block" | "blocks")).and_then(|w| w[1].parse().ok())
}

/// Where a tensor can be taken: its health, the embedding map for embedding tables, and the
/// views of its layer.
fn tensor_choices(name: &str) -> Vec<crate::components::OpenIn> {
    use crate::workspace::Target;
    let mut out = vec![(mark("Health"), Target::new().tensor(name))];
    let low = name.to_lowercase();
    if low.contains("embed") || low.contains("wte") || low.contains("token_embd") || low.contains("lm_head") {
        out.push((mark("Embeddings"), Target::new().tensor(name)));
    }
    if let Some(l) = layer_of(name) {
        for v in [mark("Attention"), mark("Logit lens"), mark("Heads")] {
            out.push((v, Target::new().tensor(name).layer(l)));
        }
    }
    out
}

impl View for Tensors {
    fn name(&self) -> &'static str {
        mark("Tensors")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Every weight matrix: its shape and type, its values, a picture of it and its spectrum")
    }
    fn reset(&mut self) {
        self.jobs.clear();
        self.filter.clear();
    }
    fn busy(&self) -> bool {
        self.jobs.values().any(|j| j.result.is_none())
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        match &ctx.ws.tensor {
            Some(n) => format!("Tensors view; selected tensor {n} (tab {}).", ["values", "picture", "spectrum"][self.tab.min(2)]),
            None => "Tensors view; no tensor selected.".into(),
        }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("select", mark("Select a tensor"), "Select a weight tensor (sets the Workspace tensor).").str("name", "The tensor's full name.").req(),
            A::new("filter", mark("Filter the tensors"), "Filter the tensor list by a substring of the name.").str("text", "Substring (empty shows all)."),
            A::new("tab", mark("Show values, picture or spectrum"), "Show one tab of the chosen tensor: its value statistics, a picture of the matrix, or its singular-value spectrum.").int("tab", "0 values, 1 picture, 2 spectrum.").req().range(0.0, 2.0),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let text = args.get("name").or_else(|| args.get("text")).and_then(Json::as_str).unwrap_or("").to_string();
        match action {
            "select" if !text.is_empty() => {
                ctx.ws.tensor = Some(text.clone());
                Some(format!("selected {text}"))
            }
            "filter" => {
                self.filter = text;
                Some(format!("filtering by \"{}\"", self.filter))
            }
            "tab" => {
                self.tab = args.get("tab").and_then(Json::as_i64).unwrap_or(0).clamp(0, 2) as usize;
                Some(format!("showing {}", ["values", "picture", "spectrum"][self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(m) = ctx.model.as_ref() else { return };
        let t = ui.theme.clone();
        let source = m.source.clone();
        let (list_r, detail_r) = r.take_left((r.w * 0.42).clamp(320.0, 560.0));
        let detail_r = detail_r.pad(16.0, 0.0, 0.0, 0.0);
        let (ask_r, detail_r) = detail_r.take_top(34.0);
        crate::components::header::ask_chip(ui, Rect::new(ask_r.x, ask_r.y, ask_r.w, 28.0));

        // The list.
        let (search, list) = list_r.take_top(38.0);
        modeldive_ui::audit::bind("filter");
        ui.text_field(id("tensor-filter"), search.pad(0.0, 0.0, 0.0, 6.0), &mut self.filter, &tr("Filter tensors (e.g. layers.3 or attn)"));
        let all_tensors = source.tensors();
        let filtered: Option<Vec<&modeldive_core::TensorInfo>> = if self.filter.trim().is_empty() {
            None
        } else {
            let words: Vec<String> = self.filter.to_lowercase().split_whitespace().map(String::from).collect();
            Some(all_tensors.iter().filter(|ti| words.iter().all(|w| ti.name.to_lowercase().contains(w))).collect())
        };
        let item_count = filtered.as_ref().map_or(all_tensors.len(), Vec::len);
        let item_at = |i: usize| -> &modeldive_core::TensorInfo {
            match &filtered {
                Some(v) => v[i],
                None => &all_tensors[i],
            }
        };
        ui.card(list);
        use crate::components::table::{Column, Value};
        use std::fmt::Write as _;
        let cols = [Column::new(mark("Name"), 0.52).mono(), Column::new(mark("Shape"), 0.22), Column::new(mark("Type"), 0.1), Column::new(mark("Size"), 0.16)];
        let cell = |r: usize, c: usize| {
            let ti = item_at(r);
            match c {
                0 => Value::Text(ti.name.clone()),
                1 => {
                    let mut s = String::with_capacity(24);
                    for (i, &v) in ti.shape.iter().enumerate() {
                        if i > 0 {
                            s.push('×');
                        }
                        let _ = write!(s, "{v}");
                    }
                    Value::Num(ti.numel() as f64, s)
                }
                2 => Value::Text(ti.dtype.to_string()),
                _ => Value::Num(ti.nbytes as f64, util::bytes(ti.nbytes as f64)),
            }
        };
        // The chosen tensor is the shared one.
        self.table.selected = ctx.ws.tensor.as_ref().and_then(|n| (0..item_count).position(|i| item_at(i).name == *n));
        let choices = |r: usize| tensor_choices(&item_at(r).name);
        let ev = self.table.draw(ui, ctx, "tensor-list", list.inset(4.0), &cols, item_count, 28.0, &cell, Some(&choices));
        if let Some(r) = ev.clicked {
            ctx.ws.tensor = (r < item_count).then(|| item_at(r).name.clone());
        }
        if item_count == 0 {
            ui.label_center(list, &tr("No tensor matches"), 13.0, Font::Regular, t.muted);
        }

        // The detail.
        let Some(name) = ctx.ws.tensor.clone() else {
            empty(ui, detail_r, &tr("Choose a tensor"), &tr("Pick one on the left to see its values: their spread, a picture of the matrix, and its singular values (how much each direction matters)."));
            return;
        };
        let Ok(info) = source.info(&name) else {
            ctx.ws.tensor = None;
            empty(ui, detail_r, &tr("Choose a tensor"), &tr("Pick one on the left to see its values: their spread, a picture of the matrix, and its singular values (how much each direction matters)."));
            return;
        };
        let info = info.clone();
        let ow = crate::components::open_in_width(ui);
        ui.label(ui.at(detail_r, 0.0, detail_r.w - ow - 8.0, detail_r.y, 24.0), &name, 15.0, Font::Mono, t.ink);
        let choices = tensor_choices(&name);
        crate::components::open_in_menu(ui, ctx, ui.at(detail_r, detail_r.w - ow, ow, detail_r.y + 1.0, 22.0), None, id("tensor-open-in"), &choices);
        let sub = trf("{} · {} · {} values · {}", &[&info.shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" × "), &info.dtype, &util::thousands(info.numel()), &util::bytes(info.nbytes as f64)]);
        ui.label(Rect::new(detail_r.x, detail_r.y + 26.0, detail_r.w, 20.0), &sub, 12.5, Font::Regular, t.ink2);
        if let Some(note) = &info.note {
            ui.label(Rect::new(detail_r.x, detail_r.y + 46.0, detail_r.w, 20.0), note, 12.0, Font::Regular, t.muted);
        }
        if !info.readable {
            return;
        }
        let tabs = [mark("Values"), mark("Picture"), mark("Spectrum")];
        modeldive_ui::audit::bind("tab");
        if let Some(k) = super::segmented(ui, Rect::new(detail_r.x, detail_r.y + 70.0, 300.0, 30.0), &tabs, self.tab) {
            self.tab = k;
        }
        let area = detail_r.pad(0.0, 112.0, 0.0, 0.0);
        let kind: &'static str = ["stats", "preview", "spectral"][self.tab];
        if kind == "spectral" && !modeldive_analysis::spectral::applicable(&info) {
            empty(ui, area, &tr("No spectrum"), &tr("The spectrum applies to matrices (two or more dimensions)."));
            return;
        }
        let key = (name.clone(), kind);
        if !self.jobs.contains_key(&key) {
            // Cancel stale in-flight tensor scans and keep the cache bounded.
            for (k, j) in &self.jobs {
                if k != &key && j.result.is_none() {
                    j.cancel();
                }
            }
            if self.jobs.len() >= 16 {
                self.jobs.retain(|_, j| j.result.is_none());
            }
        }
        let job = self.jobs.entry(key).or_insert_with(|| analysis_job(source.clone(), name.clone(), kind));
        match job.done() {
            None => {
                ui.state.animating = true;
                let (k, msg) = job.progress.get();
                working(ui, area, &if msg.is_empty() { tr("Reading the values") } else { msg.clone() }, k);
            }
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok(j)) => {
                let j = j.clone();
                match kind {
                    "stats" => draw_stats(ui, area, &j),
                    "preview" => draw_preview(ui, area, &j),
                    _ => draw_spectrum(ui, area, &j),
                }
            }
        }
    }
}

fn draw_stats(ui: &mut Ui, r: Rect, j: &Json) {
    let t = ui.theme.clone();
    let cards = Rect::new(r.x, r.y, r.w, 64.0).columns(4, 10.0);
    stat(ui, cards[0], crate::lang::tr_s("Mean"), &util::num(f(j, "mean")));
    stat(ui, cards[1], crate::lang::tr_s("Spread (std)"), &util::num(f(j, "std")));
    stat(ui, cards[2], crate::lang::tr_s("Smallest"), &util::num(f(j, "min")));
    stat(ui, cards[3], crate::lang::tr_s("Largest"), &util::num(f(j, "max")));
    let empty_json = Json::Null;
    let hist = j.get("histogram").unwrap_or(&empty_json);
    let card = Rect::new(r.x, r.y + 78.0, r.w, (r.h - 78.0 - 200.0).clamp(200.0, 360.0));
    let inner = ui.panel(card, crate::lang::tr_s("How the values are spread"));
    charts::histogram(ui, inner, &floats(hist, "counts"), f(hist, "min") as f32, f(hist, "max") as f32, t.series);
    let q = hist.get("quantiles").unwrap_or(&empty_json);
    let mut items: Vec<(String, String)> = q.as_object().unwrap_or(&[]).iter().map(|(k, v)| (trf("{} percentile", &[&k.replace('p', "")]), util::num(v.as_f64().unwrap_or(0.0)))).collect();
    items.extend([
        (tr("Zeros"), format!("{:.2}%", f(j, "zero_fraction") * 100.0)),
        (tr("Not a number / infinite"), format!("{} / {}", f(j, "nan"), f(j, "inf"))),
        (tr("Skewness"), util::num(f(j, "skewness"))),
        (tr("Excess kurtosis (tails)"), util::num(f(j, "excess_kurtosis"))),
        (tr("Length (L2 norm)"), util::num(f(j, "l2_norm"))),
    ]);
    let y = card.bottom() + 12.0;
    let card = Rect::new(r.x, y, r.w, 44.0 + items.len() as f32 * 26.0);
    let inner = ui.panel(card, crate::lang::tr_s("Numbers"));
    pairs(ui, inner, &items);
}

fn draw_preview(ui: &mut Ui, r: Rect, j: &Json) {
    let t = ui.theme.clone();
    let rows = f(j, "rows") as usize;
    let cols = f(j, "cols") as usize;
    let values = floats(j, "values");
    let side = r.w.min(r.h - 70.0).max(120.0);
    let aspect = (rows as f32 / cols.max(1) as f32).clamp(0.25, 4.0);
    let (w, h) = if aspect > 1.0 { (side / aspect, side) } else { (side, side * aspect) };
    let area = Rect::new(r.x, r.y, w, h);
    let sr = f(j, "source_rows") as usize;
    let sc = f(j, "source_cols") as usize;
    charts::heatmap(ui, area, &values, rows, cols, false, &|rr, cc, v| {
        let (r0, r1) = (rr * sr / rows.max(1), (rr + 1) * sr / rows.max(1));
        let (c0, c1) = (cc * sc / cols.max(1), (cc + 1) * sc / cols.max(1));
        trf("rows {}–{}, columns {}–{}\nmean size {}", &[&r0, &r1, &c0, &c1, &util::num(v as f64)])
    });
    charts::legend_bar(ui, Rect::new(r.x, area.bottom() + 10.0, w.max(240.0), 16.0), f(j, "min") as f32, f(j, "max") as f32, false);
    ui.paragraph(Rect::new(r.x, area.bottom() + 36.0, r.w.min(640.0), 40.0), &tr("Each cell is the average size of the weights in one block of the matrix. Bright stripes are rows or columns that carry more weight."), 12.0, Font::Regular, t.ink2);
}

fn draw_spectrum(ui: &mut Ui, r: Rect, j: &Json) {
    let t = ui.theme.clone();
    let cards = Rect::new(r.x, r.y, r.w, 64.0).columns(4, 10.0);
    stat(ui, cards[0], &tr("Stable rank"), &util::num(f(j, "stable_rank")));
    stat(ui, cards[1], &tr("Effective rank"), &util::num(f(j, "effective_rank")));
    stat(ui, cards[2], &tr("Condition number"), &util::num(f(j, "condition_number")));
    let alpha = j.at(&["power_law", "alpha"]).and_then(Json::as_f64);
    stat(ui, cards[3], &tr("Power-law α"), &alpha.map(util::num).unwrap_or("—".into()));
    let sv = j.get("singular_values").cloned().unwrap_or_default();
    let values = floats(&sv, "value");
    let index = floats(&sv, "index");
    let card = Rect::new(r.x, r.y + 78.0, r.w, (r.h - 78.0) * 0.55);
    let inner = ui.panel(card, &tr("Singular values (largest first)"));
    charts::line_chart(ui, inner, &[Series { name: &tr("singular value"), values: &values, color: t.series }], &|i| format!("#{}", index.get(i).copied().unwrap_or(i as f32 + 1.0) as usize));
    let esd = j.get("esd").cloned().unwrap_or_default();
    let card2 = Rect::new(r.x, card.bottom() + 12.0, r.w, (r.h - 78.0) * 0.45 - 12.0);
    let inner = ui.panel(card2, &tr("Eigenvalue spread (log scale) — heavy right tails mean well-trained layers"));
    let lo = f(&esd, "log10_min") as f32;
    let hi = f(&esd, "log10_max") as f32;
    charts::histogram(ui, inner, &floats(&esd, "counts"), lo, hi, t.palette[2]);
    let _ = Color::WHITE;
}

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Architecture {
    job: Option<Job<Json>>,
}

impl View for Architecture {
    fn name(&self) -> &'static str {
        mark("Architecture")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("How the model is built: its family, sizes, the order of its parts and the techniques it uses")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok(j)) => format!("Architecture: {}", brief(j)),
            _ => "Architecture view: reading the layout.".into(),
        }
    }
    fn reset(&mut self) {
        self.job = None;
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("read", mark("Read the architecture"), "The model's family, its sizes (dimensions), the stack from input to output and the techniques it uses, as data.").read_only().returns("data", crate::catalog::spec::t("object", "family {title, what, meaning}, dimensions [{label, value}], stack [part], techniques…")),
            A::new("open", mark("Open a layer elsewhere"), "Take a layer of the repeated block to a view that looks inside it.").int("layer", "Layer, from 0.").req().range(0.0, 1.0e6).choice("view", "Where.", &["Attention", "Heads", "Logit lens", "Tensors"]).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "read" => Some("read".into()),
            "open" => {
                let layer = args.get("layer").and_then(Json::as_i64).filter(|v| *v >= 0)? as usize;
                let view = args.get("view").and_then(Json::as_str)?.to_string();
                ctx.open_in(&view, crate::workspace::Target::new().layer(layer));
                Some(format!("opening layer {layer} in {view}"))
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok(j)) => j.clone(),
            // Not drawn yet: describe it now (cheap: names and shapes only).
            _ => ctx.model.as_ref().map(|m| modeldive_analysis::anatomy::describe(m.source.as_ref())).unwrap_or(Json::Null),
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(m) = ctx.model.as_ref() else { return };
        let source = m.source.clone();
        let job = self.job.get_or_insert_with(|| Job::spawn(move |_| Ok(modeldive_analysis::anatomy::describe(source.as_ref()))));
        let Some(Ok(j)) = job.done() else {
            working(ui, r, &tr("Reading the architecture"), 0.0);
            return;
        };
        let j = j.clone();
        let t = ui.theme.clone();
        crate::components::header::ask_chip(ui, Rect::new(r.x, r.y, r.w, 28.0));
        let r = r.pad(0.0, 34.0, 0.0, 0.0);
        ui.scroll(id("architecture"), r, |ui, area| {
            let fam = j.get("family").cloned().unwrap_or_default();
            let title = if s(&fam, "title").is_empty() { tr("Architecture") } else { s(&fam, "title").to_string() };
            let mut body = header(ui, area, &title, s(&fam, "what"));
            if !s(&fam, "meaning").is_empty() {
                let h = ui.paragraph(Rect::new(body.x, body.y, body.w.min(860.0), 80.0), s(&fam, "meaning"), 13.0, Font::Regular, t.ink);
                body = body.pad(0.0, h + 14.0, 0.0, 0.0);
            }
            let mut y = body.y;
            // Sizes.
            let dims = arr(&j, "dimensions").to_vec();
            if !dims.is_empty() {
                let n = dims.len().min(7);
                let cards = Rect::new(body.x, y, body.w, 64.0).columns(n, 10.0);
                for (i, d) in dims.iter().take(n).enumerate() {
                    let v = d.get("value").map(|v| match v {
                        Json::Int(i) => util::thousands(*i as u64),
                        other => short(other),
                    });
                    stat(ui, cards[i], s(d, "label"), &v.unwrap_or_default());
                }
                y += 80.0;
            }
            // The stack, as a diagram from input to output.
            let stack: Vec<String> = arr(&j, "stack").iter().filter_map(Json::as_str).map(String::from).collect();
            if !stack.is_empty() {
                let box_h = 46.0;
                let ch = 44.0 + stack.len() as f32 * (box_h + 18.0);
                let card = Rect::new(body.x, y, body.w, ch);
                let inner = ui.panel(card, &tr("From input to output"));
                for (i, part) in stack.iter().enumerate() {
                    let by = inner.y + i as f32 * (box_h + 18.0);
                    let b = Rect::new(inner.x, by, inner.w.min(760.0), box_h);
                    let repeated = part.contains('×') || part.to_lowercase().contains("layers") || part.to_lowercase().contains("block");
                    let c = if repeated { t.series } else { t.palette[2] };
                    ui.canvas.fill_round_rect(b, 8.0, c.with_alpha(0.10));
                    ui.canvas.stroke_round_rect(b, 8.0, 1.0, c.with_alpha(0.5));
                    if repeated {
                        // A shadow card: this part repeats.
                        ui.canvas.stroke_round_rect(Rect::new(b.x + 4.0, b.y - 4.0, b.w, b.h), 8.0, 1.0, c.with_alpha(0.25));
                    }
                    ui.label(b.pad(14.0, 0.0, 14.0, 0.0), part, 13.0, Font::Regular, t.ink);
                    if repeated {
                        // The repeated block: take the chosen layer to the views that look inside it.
                        let target = crate::workspace::Target::new().layer(ctx.ws.layer.unwrap_or(0));
                        let choices: Vec<crate::components::OpenIn> = [mark("Attention"), mark("Heads"), mark("Logit lens"), mark("Tensors")].into_iter().map(|v| (v, target.clone())).collect();
                        let ow = crate::components::open_in_width(ui);
                        crate::components::open_in_menu(ui, ctx, Rect::new(b.right() - ow - 10.0, b.y + (b.h - 22.0) / 2.0, ow, 22.0), Some(b), id2("arch-open-in", i), &choices);
                    }
                    if i + 1 < stack.len() {
                        let ax = b.x + 30.0;
                        ui.canvas.line(ax, b.bottom() + 2.0, ax, b.bottom() + 16.0, 1.5, t.axis);
                        ui.canvas.line(ax - 4.0, b.bottom() + 11.0, ax, b.bottom() + 16.0, 1.5, t.axis);
                        ui.canvas.line(ax + 4.0, b.bottom() + 11.0, ax, b.bottom() + 16.0, 1.5, t.axis);
                    }
                }
                y += ch + 12.0;
            }
            // Techniques.
            let techniques = arr(&j, "techniques").to_vec();
            if !techniques.is_empty() {
                ui.label(Rect::new(body.x, y, body.w, 22.0), &tr("Techniques it uses"), 14.0, Font::Bold, t.ink);
                y += 30.0;
                let cols = if body.w > 900.0 { 3 } else { 2 };
                let cw = (body.w - 12.0 * (cols - 1) as f32) / cols as f32;
                let mut heights = vec![0f32; cols];
                for (i, tech) in techniques.iter().enumerate() {
                    let c = i % cols;
                    let text = format!("{}{}", s(tech, "what"), if s(tech, "evidence").is_empty() { String::new() } else { format!("\n\n{}", trf("Seen as: {}", &[&s(tech, "evidence")])) });
                    let ph = ui.paragraph_height(cw - 28.0, &text, 12.5, Font::Regular);
                    let h = 50.0 + ph;
                    let b = Rect::new(body.x + c as f32 * (cw + 12.0), y + heights[c], cw, h);
                    ui.card(b);
                    ui.label(Rect::new(b.x + 14.0, b.y + 10.0, b.w - 28.0, 22.0), s(tech, "title"), 13.5, Font::Bold, t.ink);
                    ui.paragraph(Rect::new(b.x + 14.0, b.y + 36.0, b.w - 28.0, ph), &text, 12.5, Font::Regular, t.ink2);
                    heights[c] += h + 12.0;
                }
                y += heights.iter().cloned().fold(0.0, f32::max);
            }
            y - area.y + 20.0
        });
    }
}

// ---------------------------------------------------------------------------------------------

const HEALTH_METRICS: [&str; 5] = ["std", "abs_mean", "max", "excess_kurtosis", "l2_norm"];

#[derive(Default)]
pub struct Health {
    job: Option<Job<Json>>,
    table: crate::components::table::Table,
    metric: usize,
    /// 0 = the report, 1 = weight spectra.
    tab: usize,
    spectra: Option<Job<Json>>,
    spectra_table: crate::components::table::Table,
    chosen: usize,
}

const HEALTH_TABS: [&str; 2] = ["report", "spectra"];

impl Health {
    fn start_spectra(&mut self, ctx: &Ctx) {
        let Some(m) = ctx.model.as_ref() else { return };
        if self.spectra.is_none() {
            let path = m.path.clone();
            self.spectra = Some(
                Job::spawn(move |p| modeldive_engine::weights::spectra::run(&path, None, &|k, msg| p.set(k as f32, msg.to_string())).map_err(|e| e.to_string())).named(&tr("Weight spectra")),
            );
        }
    }

    /// Heavy-tailed weight spectra: power-law alpha per layer and matrix kind, and eigenvalue density.
    fn draw_spectra(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.spectra.as_mut() else {
            if crate::components::act::button(ui, "spectra", Rect::new(body.x, body.y, 200.0, 34.0), &tr("Compute the spectra"), ButtonKind::Primary) {
                self.start_spectra(ctx);
            }
            ui.paragraph(Rect::new(body.x + 216.0, body.y, body.w - 216.0, 40.0), &tr("Singular values of every weight matrix: the power-law exponent alpha of the eigenvalue tail (2–6 is typical of well-trained layers), stable rank, and eigenvalues outside the random-matrix bulk."), 12.0, Font::Regular, t.muted);
            return;
        };
        let j = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                working(ui, body, &format!("{msg}…"), k);
                return;
            }
            Some(Err(e)) => {
                error(ui, body, &e.clone());
                return;
            }
            Some(Ok(j)) => j.clone(),
        };
        let mats = arr(&j, "matrices").to_vec();
        let cards = [
            (tr("Matrices"), format!("{}", f(&j, "count") as i64)),
            (tr("Mean alpha"), format!("{:.2}", f(&j, "mean_alpha"))),
            (tr("Alpha in 2–6"), format!("{} / {}", f(&j, "alpha_in_2_6") as i64, f(&j, "count") as i64)),
        ];
        for (i, (k, v)) in cards.iter().enumerate() {
            stat(ui, Rect::new(body.x + i as f32 * 188.0, body.y, 180.0, 56.0), k, v);
        }
        let y = body.y + 68.0;
        let h = (body.bottom() - y).max(240.0);
        let (left, right) = (Rect::new(body.x, y, body.w * 0.55 - 8.0, h * 0.55), Rect::new(body.x + body.w * 0.55 + 8.0, y, body.w * 0.45 - 8.0, h));
        // Alpha through the layers, one line per matrix kind.
        let mut kinds: Vec<String> = Vec::new();
        let mut by_kind: Vec<Vec<f32>> = Vec::new();
        for m in &mats {
            let (Some(l), Some(a)) = (m.get("layer").and_then(Json::as_i64), m.get("alpha").and_then(Json::as_f64)) else { continue };
            let k = s(m, "kind").to_string();
            let i = kinds.iter().position(|x| *x == k).unwrap_or_else(|| {
                kinds.push(k.clone());
                by_kind.push(Vec::new());
                kinds.len() - 1
            });
            let v = &mut by_kind[i];
            if v.len() <= l as usize {
                v.resize(l as usize + 1, f32::NAN);
            }
            v[l as usize] = a as f32;
        }
        let inner = ui.panel(left, &tr("Alpha through the layers"));
        let series: Vec<Series> = kinds.iter().zip(&by_kind).take(8).enumerate().map(|(i, (name, v))| Series { name, values: v, color: t.palette[i % 8] }).collect();
        charts::line_chart(ui, inner, &series, &|i| trf("layer {}", &[&i]));
        // The chosen matrix's eigenvalue density.
        let chosen = mats.get(self.chosen.min(mats.len().saturating_sub(1))).cloned().unwrap_or(Json::Null);
        let low = Rect::new(body.x, y + h * 0.55 + 12.0, body.w * 0.55 - 8.0, h * 0.45 - 12.0);
        let inner = ui.panel(low, &trf("Eigenvalue density of {}", &[&s(&chosen, "name")]));
        if let Some(esd) = chosen.get("esd") {
            let counts: Vec<f32> = arr(esd, "counts").iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
            charts::histogram(ui, inner, &counts, f(esd, "log10_min") as f32, f(esd, "log10_max") as f32, t.series_strong);
        }
        let inner = ui.panel(right, &tr("Every matrix"));
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Matrix"), 0.46).mono(), Column::new(mark("Alpha"), 0.14), Column::new(mark("Stable rank"), 0.2), Column::new(mark("Spikes"), 0.2)];
        let cell = |i: usize, c: usize| {
            let m = &mats[i];
            match c {
                0 => Value::Text(s(m, "name").to_string()),
                1 => {
                    let a = m.get("alpha").and_then(Json::as_f64).unwrap_or(f64::NAN);
                    Value::Num(a, format!("{a:.2}"))
                }
                2 => Value::Num(f(m, "stable_rank"), format!("{:.1}", f(m, "stable_rank"))),
                _ => Value::Num(f(m, "spikes"), format!("{}", f(m, "spikes") as i64)),
            }
        };
        let ev = self.spectra_table.draw(ui, ctx, "health-spectra", inner, &cols, mats.len(), 24.0, &cell, None);
        if let Some(i) = ev.clicked.or(ev.activated) {
            self.chosen = i;
        }
    }
}

impl View for Health {
    fn name(&self) -> &'static str {
        mark("Health")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok(j)) => format!("Health report: {}", brief(j)),
            _ => "Health view: reading every tensor.".into(),
        }
    }
    fn reset(&mut self) {
        self.job = None;
        self.spectra = None;
        self.chosen = 0;
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.spectra.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "ready, issues [{level, name, message}], metric, by_role {role: [value per layer]}, tensors (count).");
        vec![
            A::new("check", mark("Check every tensor"), "Read every weight tensor once: broken values (NaN/Inf), empty or dead tensors, extreme outliers, and measures per layer.").long().returns("data", data.clone()),
            A::new("metric", mark("Chart a measure"), "Chart one measure through the layers: std (spread), abs_mean (mean size), max (largest), excess_kurtosis (tails) or l2_norm (length).").choice("metric", "The measure.", &HEALTH_METRICS).req().returns("data", data.clone()),
            A::new("read", mark("Read the report"), "The health report as data (problems and the charted measure per role and layer).").read_only().returns("data", data),
            A::new("open", mark("Open a tensor in Tensors"), "Open a tensor named in the report in the Tensors view.").str("tensor", "The tensor's name.").req(),
            A::new("tab", mark("Show report or spectra"), "Switch the Health view between the tensor report and the weight spectra.").choice("tab", "report or spectra.", &HEALTH_TABS).req(),
            A::new("spectra", mark("Compute weight spectra"), "Singular-value spectra of every weight matrix: power-law alpha of the eigenvalue tail, stable rank, eigenvalues outside the Marchenko–Pastur bulk (spikes), per layer.")
                .long()
                .returns("spectra", crate::catalog::spec::t("object", "matrices [{name, layer, kind, alpha, stable_rank, spikes, spectral_norm}], layers [{layer, mean_alpha, spikes}], mean_alpha, alpha_in_2_6, count.")),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "tab" => {
                self.tab = HEALTH_TABS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", HEALTH_TABS[self.tab]))
            }
            "spectra" => {
                self.tab = 1;
                self.start_spectra(ctx);
                Some("computing the weight spectra".into())
            }
            "check" => {
                let m = ctx.model.as_ref()?;
                if self.job.is_none() {
                    let source = m.source.clone();
                    self.job = Some(Job::spawn(move |p| crate::jobs::with_analysis(p, |progress| modeldive_analysis::scan::health(source.as_ref(), false, progress).map_err(|e| e.to_string()))));
                }
                Some("checking every tensor".into())
            }
            "metric" => {
                let k = args.get("metric").and_then(Json::as_str)?;
                self.metric = HEALTH_METRICS.iter().position(|m| *m == k)?;
                Some(format!("charting {k}"))
            }
            "read" => Some("read".into()),
            "open" => {
                let name = args.get("tensor").and_then(Json::as_str)?;
                let mut target = crate::workspace::Target::new().tensor(name);
                target.layer = layer_of(name);
                ctx.open_in("Tensors", target);
                Some(format!("opening {name}"))
            }
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let Some(Ok(j)) = self.job.as_ref().and_then(|j| j.result.as_ref()) else { return obj! { "ready" => false, "metric" => HEALTH_METRICS[self.metric] } };
        let key = HEALTH_METRICS[self.metric];
        let mut by_role = Json::object();
        for tj in arr(j, "tensors") {
            if tj.get("layer").and_then(Json::as_i64).is_none() {
                continue;
            }
            let role = s(tj, "role").to_string();
            let mut list = by_role.get(&role).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
            list.push(Json::from(f(tj, key)));
            by_role.insert(role, Json::Array(list));
        }
        obj! { "ready" => true, "issues" => Json::Array(arr(j, "issues").to_vec()), "metric" => key, "by_role" => by_role, "tensors" => arr(j, "tensors").len() as i64 }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if ctx.model.is_none() {
            return;
        }
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Health"), &tr("Every tensor is read once. Problems are listed first; the chart shows how a measure changes through the layers."));
        let names = [tr("Report"), tr("Spectra")];
        if let Some(k) = crate::components::act::tabs(ui, "tab", Rect::new(body.x, body.y, 280.0, 30.0), &[names[0].as_str(), names[1].as_str()], self.tab) {
            self.tab = k;
        }
        let body = Rect::new(body.x, body.y + 42.0, body.w, body.h - 42.0);
        if self.tab == 1 {
            self.draw_spectra(ui, ctx, body);
            return;
        }
        let Some(m) = ctx.model.as_ref() else { return };
        let Some(job) = self.job.as_mut() else {
            if crate::components::act::button(ui, "check", Rect::new(body.x, body.y, 160.0, 34.0), &tr("Check every tensor"), ButtonKind::Primary) {
                let source = m.source.clone();
                self.job = Some(Job::spawn(move |p| {
                    crate::jobs::with_analysis(p, |progress| modeldive_analysis::scan::health(source.as_ref(), false, progress).map_err(|e| e.to_string()))
                }));
            }
            ui.label(Rect::new(body.x + 176.0, body.y, 400.0, 34.0), &tr("Reads all the weights once; large models take a while."), 12.5, Font::Regular, t.muted);
            return;
        };
        match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                working(ui, body, &format!("{msg}…"), k);
            }
            Some(Err(e)) => error(ui, body, &e.clone()),
            Some(Ok(j)) => {
                let j = j.clone();
                let issues = arr(&j, "issues").to_vec();
                let tensors = arr(&j, "tensors").to_vec();
                let mut y = body.y;
                let ih = if issues.is_empty() { 60.0 } else { 70.0 + issues.len().min(8) as f32 * 28.0 };
                let card = Rect::new(body.x, y, body.w, ih);
                let inner = ui.panel(card, &if issues.is_empty() { tr("No problems found") } else { trf("{} things to look at", &[&issues.len()]) });
                if issues.is_empty() {
                    ui.label(inner, &tr("No broken values, empty tensors or extreme outliers."), 12.5, Font::Regular, t.good);
                } else {
                    use crate::components::table::{Column, Value};
                    let cols = [Column::new(mark("Level"), 0.12), Column::new(mark("Tensor"), 0.38).mono(), Column::new(mark("Problem"), 0.5)];
                    let rank = |l: &str| match l {
                        "critical" | "error" => 2.0,
                        "warning" => 1.0,
                        _ => 0.0,
                    };
                    let cell = |r: usize, c: usize| {
                        let issue = &issues[r];
                        match c {
                            0 => Value::Num(rank(s(issue, "level")), crate::lang::tr_dyn(s(issue, "level"))),
                            1 => Value::Text(s(issue, "name").to_string()),
                            _ => Value::Text(s(issue, "message").to_string()),
                        }
                    };
                    let choices = |r: usize| {
                        let name = s(&issues[r], "name");
                        let mut target = crate::workspace::Target::new().tensor(name);
                        target.layer = layer_of(name);
                        target.about = Some(format!("A health problem ({}): {}", s(&issues[r], "level"), s(&issues[r], "message")));
                        vec![(mark("Tensors"), target)]
                    };
                    self.table.draw(ui, ctx, "health-issues", inner, &cols, issues.len(), 28.0, &cell, Some(&choices));
                }
                y += ih + 12.0;
                // A measure per tensor, in file order, coloured by role.
                let metrics = HEALTH_METRICS;
                let names = [mark("Spread"), mark("Mean size"), mark("Largest"), mark("Tails (kurtosis)"), mark("Length")];
                modeldive_ui::audit::bind("metric");
                if let Some(k) = super::segmented(ui, Rect::new(body.x, y, 470.0, 30.0), &names, self.metric) {
                    self.metric = k;
                }
                y += 40.0;
                let key = metrics[self.metric];
                let mut roles: Vec<String> = Vec::new();
                let mut by_role: Vec<Vec<f32>> = Vec::new();
                for tj in &tensors {
                    if tj.get("layer").and_then(Json::as_i64).is_none() {
                        continue;
                    }
                    let role = s(tj, "role").to_string();
                    let i = roles.iter().position(|x| *x == role).unwrap_or_else(|| {
                        roles.push(role.clone());
                        by_role.push(Vec::new());
                        roles.len() - 1
                    });
                    by_role[i].push(f(tj, key) as f32);
                }
                let card = Rect::new(body.x, y, body.w, (r.bottom() - y).max(260.0));
                let inner = ui.panel(card, &tr("Through the layers"));
                let (legend, plot) = inner.take_right(260.0f32.min(inner.w * 0.35));
                let series: Vec<Series> = roles.iter().zip(&by_role).take(8).enumerate().map(|(i, (name, v))| Series { name, values: v, color: t.palette[i % 8] }).collect();
                charts::line_chart(ui, plot, &series, &|i| trf("layer {}", &[&i]));
                for (i, name) in roles.iter().take(8).enumerate() {
                    let ly = legend.y + 8.0 + i as f32 * 22.0;
                    ui.canvas.fill_rect(Rect::new(legend.x + 12.0, ly + 9.0, 14.0, 2.5), t.palette[i % 8]);
                    let short_name = name.rsplit("*.").next().unwrap_or(name);
                    ui.label(Rect::new(legend.x + 32.0, ly, legend.w - 32.0, 20.0), short_name, 11.5, Font::Mono, t.ink2);
                }
                let _ = Color::WHITE;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Experts {
    found: Option<Json>,
    compare: Option<Job<Json>>,
    layer: usize,
}

impl View for Experts {
    fn name(&self) -> &'static str {
        mark("Experts")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("For mixture-of-experts models: where the experts are and how alike they are")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.found {
            Some(j) => format!("Experts, layer {}: {}", self.layer, brief(j)),
            None => "Experts view: no experts found yet.".into(),
        }
    }
    fn reset(&mut self) {
        self.found = None;
        self.compare = None;
        self.layer = 0;
    }
    fn busy(&self) -> bool {
        self.compare.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "is_moe, experts, top_k, layers [{layer, mean_similarity}], chosen {layer, similarity (expert × expert), distinctness (per expert)}.");
        vec![
            A::new("compare", mark("Compare the experts"), "Find the experts and compare them layer by layer (cosine similarity of their weights).").long().returns("data", data.clone()),
            A::new("layer", mark("Choose a layer"), "Show one layer's expert × expert similarity and each expert's distinctness.").int("index", "Index into the MoE layers (0 = the first MoE layer).").req().range(0.0, 1.0e4).returns("data", data.clone()),
            A::new("read", mark("Read the experts"), "The experts found and how alike they are, as data.").read_only().returns("data", data),
            A::new("open", mark("Open the layer elsewhere"), "Open the chosen layer in Routing or Tensors.").choice("view", "Where.", &["Routing", "Tensors"]).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let m = ctx.model.as_ref()?;
        let source = m.source.clone();
        let found = self.found.get_or_insert_with(|| modeldive_analysis::experts::find(source.as_ref())).clone();
        if found.get("is_moe").and_then(Json::as_bool) != Some(true) {
            return Some("this model is dense: it has no experts".into());
        }
        match action {
            "compare" => {
                if self.compare.is_none() {
                    self.compare = Some(Job::spawn(move |p| crate::jobs::with_analysis(p, |progress| modeldive_analysis::experts::compare(source.as_ref(), progress).map_err(|e| e.to_string()))));
                }
                Some("comparing the experts".into())
            }
            "layer" => {
                self.layer = args.get("index").and_then(Json::as_i64).filter(|v| *v >= 0)? as usize;
                Some(format!("layer index {}", self.layer))
            }
            "read" => Some("read".into()),
            "open" => {
                let view = args.get("view").and_then(Json::as_str)?.to_string();
                let layer = self.compare.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).and_then(|j| arr(j, "layers").get(self.layer).map(|l| f(l, "layer") as usize)).unwrap_or(0);
                ctx.open_in(&view, crate::workspace::Target::new().layer(layer));
                Some(format!("opening layer {layer} in {view}"))
            }
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let mut out = obj! { "is_moe" => self.found.as_ref().and_then(|j| j.get("is_moe")).and_then(Json::as_bool).unwrap_or(false), "experts" => self.found.as_ref().map(|j| f(j, "experts") as i64), "top_k" => self.found.as_ref().map(|j| f(j, "top_k") as i64) };
        if let Some(Ok(j)) = self.compare.as_ref().and_then(|j| j.result.as_ref()) {
            let layers = arr(j, "layers");
            out.insert("layers", Json::Array(layers.iter().map(|l| obj! { "layer" => f(l, "layer") as i64, "mean_similarity" => f(l, "mean_similarity") }).collect()));
            if let Some(l) = layers.get(self.layer.min(layers.len().saturating_sub(1))) {
                out.insert("chosen", obj! { "layer" => f(l, "layer") as i64, "similarity" => l.get("similarity").cloned().unwrap_or(Json::Null), "distinctness" => l.get("distinctness").cloned().unwrap_or(Json::Null) });
            }
        }
        out
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(m) = ctx.model.as_ref() else { return };
        let t = ui.theme.clone();
        let source = m.source.clone();
        let found = self.found.get_or_insert_with(|| modeldive_analysis::experts::find(source.as_ref())).clone();
        if found.get("is_moe").and_then(Json::as_bool) != Some(true) {
            empty(ui, r, &tr("No experts"), &tr("This model is dense: every token goes through the same feed-forward weights. Mixture-of-experts models (Mixtral, Qwen MoE, DeepSeek, gpt-oss…) route each token to a few of many experts."));
            return;
        }
        let body = header(ui, r, &tr("Experts"), &trf("{} experts per layer, {} chosen for each token.", &[&f(&found, "experts"), &f(&found, "top_k")]));
        let job = self.compare.get_or_insert_with(|| {
            let source = source.clone();
            Job::spawn(move |p| crate::jobs::with_analysis(p, |progress| modeldive_analysis::experts::compare(source.as_ref(), progress).map_err(|e| e.to_string())))
        });
        match job.done() {
            None => working(ui, body, &tr("Comparing the experts"), 0.0),
            Some(Err(e)) => error(ui, body, &e.clone()),
            Some(Ok(j)) => {
                let layers = arr(j, "layers").to_vec();
                if layers.is_empty() {
                    return;
                }
                let names: Vec<String> = layers.iter().map(|l| format!("{}", f(l, "layer"))).collect();
                let mean: Vec<f32> = layers.iter().map(|l| f(l, "mean_similarity") as f32).collect();
                let top = Rect::new(body.x, body.y, body.w, 200.0);
                let inner = ui.panel(top, &tr("How alike the experts are, per layer (mean cosine similarity)"));
                if let Some(k) = charts::bar_chart(ui, inner, &mean, &|i| trf("layer {}", &[&names[i]]), &|_| t.series) {
                    if ui.input.pressed {
                        self.layer = k;
                    }
                }
                self.layer = self.layer.min(layers.len() - 1);
                let l = &layers[self.layer];
                let sim: Vec<f32> = arr(l, "similarity").iter().flat_map(|row| row.as_array().unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect::<Vec<_>>()).collect();
                let n = (sim.len() as f32).sqrt() as usize;
                let side = (r.bottom() - top.bottom() - 70.0).min(body.w / 2.0 - 20.0).max(160.0);
                let cards = Rect::new(body.x, top.bottom() + 12.0, body.w, side + 50.0).columns(2, 12.0);
                let inner = ui.panel(cards[0], &trf("Layer {}: expert × expert similarity (click a bar above)", &[&names[self.layer]]));
                let real_layer = f(l, "layer") as usize;
                let ow = crate::components::open_in_width(ui);
                crate::components::open_in_menu(ui, ctx, Rect::new(cards[0].right() - ow - 10.0, cards[0].y + 8.0, ow, 22.0), None, id("experts-open-in"), &[(mark("Routing"), crate::workspace::Target::new().layer(real_layer)), (mark("Tensors"), crate::workspace::Target::new().layer(real_layer))]);
                charts::heatmap(ui, Rect::new(inner.x, inner.y, side.min(inner.w), side.min(inner.h)), &sim, n, n, true, &|a, b, v| trf("expert {} vs {}: {}", &[&a, &b, &util::num(v as f64)]));
                let inner = ui.panel(cards[1], &tr("How different each expert is from the others"));
                let dist = floats(l, "distinctness");
                charts::bar_chart(ui, inner, &dist, &|i| trf("expert {}", &[&i]), &|i| t.palette[i % 8]);
                let _ = id2("x", 0);
            }
        }
    }
}

#[cfg(test)]
mod family_strings {
    use modeldive_engine::family::{Run, FAMILIES};

    /// The registry's names, descriptions and run notes live in the engine (drawn with `tr_dyn`),
    /// so the source scan of the language test misses them; check them here.
    #[test]
    fn every_language_translates_the_families() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/lang");
        let mut keys: Vec<&str> = Vec::new();
        for f in FAMILIES {
            keys.push(f.name);
            keys.push(f.description);
            if let Run::Yes(n) | Run::Partly(n) = f.run {
                keys.push(n);
            }
        }
        for entry in std::fs::read_dir(&dir).expect("lang folder").flatten() {
            let text = std::fs::read_to_string(entry.path()).unwrap_or_default();
            let have: std::collections::HashSet<&str> = text.lines().filter_map(|l| l.split_once('\t').map(|p| p.0)).collect();
            let missing: Vec<&&str> = keys.iter().filter(|k| !have.contains(**k)).collect();
            assert!(missing.is_empty(), "{:?} lacks {:?}", entry.file_name(), missing);
        }
    }
}
