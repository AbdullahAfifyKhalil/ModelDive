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
    /// When the open model's picture began to draw itself (path, time).
    born: Option<(String, f64)>,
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

/// How far something that draws itself in has come, 0 to 1. Where no clock runs it is whole.
fn grown(now: f64, since: f64, secs: f64) -> f32 {
    if now <= 0.0 || since <= 0.0 {
        return 1.0;
    }
    let k = ((now - since) / secs).clamp(0.0, 1.0) as f32;
    1.0 - (1.0 - k) * (1.0 - k) * (1.0 - k)
}

/// A row of layers the signal runs along, from the tokens in to the answer out. `lit` is where
/// the signal is (in layers, may lie outside); `built` is how much of the row stands, 0 to 1.
/// Returns each drawn layer's place, with the layer it stands for.
fn layer_row(ui: &mut Ui, r: Rect, layers: usize, lit: Option<f32>, built: f32, tint: Color, ends: bool) -> Vec<(Rect, usize)> {
    let t = ui.theme.clone();
    let n = layers.clamp(1, 48);
    let (lead, trail) = if ends { (34.0, 34.0) } else { (4.0, 4.0) };
    let room = (r.w - lead - trail).max(40.0);
    let pitch = (room / n as f32).min(34.0);
    let w = (pitch * 0.72).max(2.0);
    let x0 = r.x + lead + (room - pitch * n as f32) / 2.0;
    let cy = r.y + r.h / 2.0;
    let rail = t.axis.with_alpha(0.55);
    if ends {
        ui.canvas.line(r.x + 12.0, cy, r.right() - 12.0, cy, 1.5, rail);
    }
    // What goes in: three pieces of text.
    for k in 0..if ends { 3 } else { 0 } {
        ui.canvas.fill_round_rect(Rect::new(r.x + 2.0, cy - 15.0 + k as f32 * 11.0, [16.0, 11.0, 14.0][k], 7.0), 3.5, t.palette[(k * 2) % 8].with_alpha(0.75));
    }
    let mut out = Vec::with_capacity(n);
    let standing = (built * n as f32).ceil() as usize;
    for i in 0..n.min(standing) {
        // The row is lower at its ends, like a stack seen from the side.
        let u = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
        let h = r.h * (0.62 + 0.38 * (u * std::f32::consts::PI).sin());
        let near = lit.map_or(0.0, |p| (-(i as f32 - p * n as f32 / layers.max(1) as f32).powi(2) / 2.4).exp());
        let b = Rect::new(x0 + i as f32 * pitch + (pitch - w) / 2.0, cy - h / 2.0 - near * 4.0, w, h + near * 8.0);
        let radius = (w / 2.0).min(6.0);
        ui.canvas.fill_round_rect(b, radius, t.surface.mix(tint, 0.22 + 0.68 * near));
        // The upper part mixes tokens, the lower part thinks about each: two tones.
        ui.canvas.fill_round_rect(Rect::new(b.x, b.y, b.w, b.h * 0.42), radius, tint.with_alpha(0.22 + 0.5 * near));
        out.push((b, i * layers.max(1) / n));
    }
    if !ends {
        return out;
    }
    // What comes out.
    let ox = r.right() - 14.0;
    let done = lit.map_or(0.0, |p| ((p - layers as f32) / 2.0).clamp(0.0, 1.0));
    ui.canvas.fill_triangle([(ox - 8.0, cy - 6.0), (ox - 8.0, cy + 6.0), (ox + 2.0, cy)], rail);
    ui.canvas.fill_circle(ox + 8.0, cy, 5.0 + 2.0 * done, t.palette[1].with_alpha(0.7 + 0.3 * done));
    out
}

/// A ring split by share (each part: share, colour), drawn clockwise from the top as far as `built`.
fn ring(ui: &mut Ui, cx: f32, cy: f32, radius: f32, width: f32, parts: &[(f32, Color)], built: f32) {
    let track = ui.theme.track;
    ui.canvas.stroke_circle(cx, cy, radius, width, track);
    let total: f32 = parts.iter().map(|p| p.0).sum::<f32>().max(1e-9);
    let mut from = 0.0f32;
    for (share, c) in parts {
        let to = from + share / total;
        let (a, b) = (from * built, to * built);
        let steps = (((b - a) * 96.0).ceil() as usize).max(2);
        let pts: Vec<(f32, f32)> = (0..=steps)
            .map(|k| {
                let ang = (a + (b - a) * k as f32 / steps as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                (cx + ang.cos() * radius, cy + ang.sin() * radius)
            })
            .collect();
        ui.canvas.polyline(&pts, width, *c);
        from = to;
    }
}

/// The open model as a picture: a ring of its number types around its size, its layers in a
/// row with the signal running along them, three chips and one sentence. What the family card
/// said in words is one hover away.
fn model_stage(ui: &mut Ui, r: Rect, sm: &Json, family: Option<&modeldive_engine::family::Match>, born: f64) {
    use crate::components::stagecraft::{caption, chips, ground};
    use modeldive_engine::family::Run;
    let t = ui.theme.clone();
    let now = ui.input.time;
    let built = grown(now, born, 1.4);
    let hover = ui.hover(r);
    if built < 1.0 || hover {
        ui.state.animating = true;
    }
    ground(ui, r);
    let kind = sm.get("kind").cloned().unwrap_or_default();
    let unknown_kind = matches!(s(&kind, "label"), "" | "Unknown model type");
    let fam = family.map(|f| f.family).filter(|f| f.id != "unknown");
    let (title, sub) = match fam {
        Some(f) if unknown_kind => (tr_dyn(f.name), format!("{} · {}", s(sm, "format"), tr_dyn(f.description))),
        _ => (tr_dyn(s(&kind, "label")), [s(&kind, "modality"), s(&kind, "architecture")].into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" · ")),
    };
    // What it is, how sure, and its number types: chips; the reasons are what pointing says.
    let mut why = sub.clone();
    for e in arr(&kind, "evidence").iter().filter_map(Json::as_str) {
        why.push_str(&format!("\n• {e}"));
    }
    let mut items: Vec<(String, Option<Color>, String)> = Vec::new();
    if !title.is_empty() {
        items.push((title.clone(), Some(t.series), why));
    }
    let mut said = sub.clone();
    let mut full = String::new();
    let mut run_line: Option<(String, Color)> = None;
    if let Some(m) = family {
        let name = tr_dyn(m.family.name);
        let mut clues = String::new();
        for c in m.evidence.iter().take(6) {
            clues.push_str(&format!("• {}: {}\n", clue_source(c.source), c.value));
        }
        if m.evidence.is_empty() {
            clues.push_str(&tr("No evidence: no configuration, card or recognisable tensor names"));
        }
        if !m.against.is_empty() {
            clues.push_str(&trf("Clues pointing elsewhere: {}", &[&m.against.len()]));
        }
        if name != title {
            items.push((name.clone(), None, clues.trim_end().to_string()));
        }
        items.push((trf("{}% confidence", &[&format!("{:.0}", m.confidence * 100.0)]), Some(if m.confidence >= 0.7 { t.good } else { t.warning }), clues.trim_end().to_string()));
        let own = m.evidence.iter().any(|c| c.source == "trained in ModelDive");
        run_line = Some(match m.family.run {
            _ if own => (tr("It was trained here, and it runs here: open Live"), t.good),
            Run::Yes(note) => (trf("Runs in ModelDive: {}", &[&tr_dyn(note)]), t.good),
            Run::Partly(note) => (trf("Runs in part: {}", &[&tr_dyn(note)]), t.warning),
            Run::InspectOnly if m.family.id == "unknown" => (tr("Its tensors can be read here. To run it, the app needs its config file beside it"), t.muted),
            Run::InspectOnly => (tr("This kind can be read here, not run yet"), t.muted),
        });
        said = tr_dyn(m.family.description);
        full = format!("{name}\n{said}\n{}\n{}", run_line.as_ref().map_or("", |r| r.0.as_str()), clues.trim_end());
    }
    let dtypes = arr(sm, "dtypes").to_vec();
    let total: f64 = dtypes.iter().map(|d| f(d, "params")).sum::<f64>().max(1.0);
    for (i, d) in dtypes.iter().enumerate().take(3) {
        let tip = trf("{}: {} parameters, {}", &[&s(d, "dtype"), &util::count(f(d, "params")), &util::bytes(f(d, "bytes"))]);
        items.push((format!("{}  {:.0}%", s(d, "dtype"), f(d, "params") / total * 100.0), Some(t.palette[i % 8]), tip));
    }
    chips(ui, r, 12.0, &items);
    // Whether it runs here: one coloured line under the chips.
    if let Some((line, color)) = &run_line {
        let lr = ui.at(r, 14.0, r.w - 28.0, r.y + 40.0, 18.0);
        ui.canvas.fill_circle(if ui.state.rtl { lr.right() - 4.0 } else { lr.x + 4.0 }, lr.y + 9.0, 3.5, *color);
        ui.label(ui.at(r, 28.0, r.w - 42.0, r.y + 40.0, 18.0), line, 12.0, Font::Medium, *color);
        ui.tooltip(lr, line.clone());
    }
    let pic = r.pad(14.0, 66.0, 14.0, 52.0);
    // The ring of number types, the parameters counted up inside it.
    let wide = r.w >= 560.0;
    let ring_w = if wide { pic.h.min(150.0) } else { 0.0 };
    if wide {
        let (cx, cy, rad) = (pic.x + ring_w / 2.0, pic.y + pic.h / 2.0, ring_w / 2.0 - 9.0);
        let parts: Vec<(f32, Color)> = dtypes.iter().enumerate().map(|(i, d)| ((f(d, "params") / total) as f32, t.palette[i % 8])).collect();
        ring(ui, cx, cy, rad, 11.0, &parts, built);
        ui.label_center(Rect::new(cx - rad, cy - 17.0, rad * 2.0, 24.0), &crate::lang::quantity(&util::count(f(sm, "params") * f64::from(built))), 19.0, Font::Bold, t.ink);
        ui.label_center(Rect::new(cx - rad, cy + 7.0, rad * 2.0, 16.0), &tr("parameters"), 10.5, Font::Regular, t.muted);
    }
    // The layers, the signal running along them once (and again while pointed at).
    let dims = modeldive_analysis::anatomy::dimensions(&sm.get("config").cloned().unwrap_or_default(), &sm.get("metadata").cloned().unwrap_or_default());
    let layers = dims.layers.filter(|l| *l > 0).map(|l| l as usize);
    let row = Rect::new(pic.x + ring_w + if wide { 22.0 } else { 0.0 }, pic.y + 4.0, pic.w - ring_w - if wide { 22.0 } else { 0.0 }, (pic.h - 44.0).max(40.0));
    let count = layers.unwrap_or_else(|| (f(sm, "tensor_count") as usize).clamp(1, 24));
    let lit = if now > 0.0 && (hover || now - born < 3.2) {
        let since = if now - born < 3.2 { now - born - 0.9 } else { now % 2.6 };
        Some((since / 1.9) as f32 * (count as f32 + 3.0) - 1.0)
    } else {
        None
    };
    let places = layer_row(ui, row, count, lit, built, t.series, true);
    if layers.is_some() {
        for (b, l) in &places {
            if ui.hover(*b) {
                ui.tip_here(trf("layer {}", &[l]));
            }
        }
    }
    // Its sizes, under the row: a figure and one word each.
    let mut figures: Vec<(String, String)> = Vec::new();
    match layers {
        Some(l) => figures.push((util::thousands((l as f32 * built).round() as u64), tr("Layers"))),
        None => figures.push((util::thousands((f(sm, "tensor_count") as f32 * built).round() as u64), tr("Tensors"))),
    }
    if let Some(w) = dims.width {
        figures.push((util::thousands((w as f32 * built).round() as u64), tr("Width")));
    }
    if let Some(v) = dims.vocabulary {
        figures.push((util::thousands((v as f32 * built).round() as u64), tr("Vocabulary")));
    }
    if let Some(c) = dims.context {
        figures.push((util::thousands((c as f32 * built).round() as u64), tr("Context length")));
    }
    let slot = (row.w / figures.len().max(1) as f32).min(170.0);
    for (i, (v, k)) in figures.iter().enumerate() {
        if (i + 1) as f32 * slot > row.w + 1.0 {
            break;
        }
        let c = ui.at(row, i as f32 * slot, slot - 8.0, row.bottom() + 8.0, 36.0);
        ui.label(Rect::new(c.x, c.y, c.w, 20.0), &crate::lang::quantity(v), 15.0, Font::Bold, t.ink);
        ui.label(Rect::new(c.x, c.y + 19.0, c.w, 15.0), k, 10.5, Font::Regular, t.muted);
    }
    if !said.is_empty() {
        let say = crate::components::stagecraft::one_sentence(&said);
        caption(ui, r, &say, if full.is_empty() { &said } else { &full }, 8.0);
    }
}

/// The glossary terms that explain the family, as one row of links; they open in the Tutorial.
/// Returns the height used.
fn family_terms(ui: &mut Ui, ctx: &mut Ctx, r: Rect, m: &modeldive_engine::family::Match) -> f32 {
    let mut x = 0.0;
    for id in m.family.terms {
        let Some(term) = crate::glossary::TERMS.iter().find(|g| g.id == *id) else { continue };
        let label = tr_dyn(term.name);
        let w = ui.text_width(&label, 12.0, Font::Medium) + 18.0;
        if x + w > r.w {
            break;
        }
        if ui.button(ui.at(r, x, w, r.y, 22.0), &label, ButtonKind::Link) {
            ctx.open_in(mark("Tutorial"), crate::workspace::Target { term: Some(id.to_string()), ..Default::default() });
        }
        x += w + 6.0;
    }
    if x > 0.0 { 32.0 } else { 0.0 }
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
        if self.born.as_ref().is_none_or(|(p, _)| *p != path) {
            self.born = Some((path.clone(), ui.input.time));
        }
        let born = self.born.as_ref().map_or(0.0, |(_, at)| *at);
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
            // The scroll bar has a gutter of its own.
            let area = ui.at(area, 0.0, area.w - 12.0, area.y, area.h);
            // The end of the path says enough; all of it is one hover away.
            let body = header(ui, area, &name, &crate::util::short_path(&path));
            ui.tooltip(Rect::new(area.x, area.y + 26.0, area.w * 0.75, (body.y - area.y - 36.0).max(18.0)), path.clone());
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
                let actions: [(&str, &str); 8] = [
                    (mark("Watch Live"), "Live"),
                    (mark("Watch Live"), "Live network"),
                    (mark("3-D World"), "3-D world"),
                    (mark("Headset"), "Headset"),
                    (mark("Logit Lens"), "Logit lens"),
                    (mark("Attention"), "Attention"),
                    (mark("Chat"), "Chat"),
                    (mark("Interactive Tutorial"), "Tutorial"),
                ];
                use crate::components::stagecraft::{card, card_width, Sign};
                let sign_of = |v: &str| match v {
                    "Live" => Sign::Dots,
                    "Live network" => Sign::States,
                    "3-D world" => Sign::Orbit,
                    "Headset" => Sign::Helix,
                    "Logit lens" => Sign::Table,
                    "Attention" => Sign::Tree,
                    "Chat" => Sign::Letters,
                    _ => Sign::Curve,
                };
                let shown: Vec<(String, &'static str, f32)> = actions
                    .iter()
                    .filter(|&&(_, v)| (v != "Tutorial" || (ctx.settings.is_simple() && has_learn)) && (ctx.views_here.contains(&v) || (v == "Tutorial" && ctx.settings.is_simple() && has_learn)))
                    .map(|&(k, v)| {
                        let l = tr(k);
                        let w = card_width(ui, &l);
                        (l, v, w)
                    })
                    .collect();
                if !shown.is_empty() {
                    let tot: f32 = shown.iter().map(|(_, _, w)| *w).sum::<f32>() + (shown.len().saturating_sub(1)) as f32 * 8.0;
                    let mut open_v: Option<&'static str> = None;
                    crate::components::hstrip(ui, id("overview-quick-bar"), Rect::new(body.x, y, body.w, 40.0), tot, t.page, |ui, sr, sx| {
                        let mut ax = 0.0f32;
                        for (i, (lbl, view_name, bw)) in shown.iter().enumerate() {
                            let tip = crate::lang::trf("Open in {}", &[&tr_dyn(crate::shell::sidebar::display_name(view_name))]);
                            if card(ui, ui.at(sr, ax - sx, *bw, sr.y + 2.0, 36.0), lbl, sign_of(view_name), t.palette[i % 8], i == 0, &tip) {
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
                    y += 50.0;
                }
            }

            // The model itself: its number types as a ring, its layers as a row the signal runs along.
            let known = !matches!(sm.at(&["kind", "label"]).and_then(Json::as_str).unwrap_or(""), "" | "Unknown model type");
            let shown_family = family.as_ref().filter(|f| f.family.id != "unknown" || !known);
            let stage = Rect::new(body.x, y, body.w, if body.w >= 560.0 { 268.0 } else { 236.0 });
            model_stage(ui, stage, &sm, shown_family, born);
            y += stage.h + 10.0;
            if let Some(fm) = shown_family {
                y += family_terms(ui, ctx, Rect::new(body.x, y, body.w, 24.0), fm);
            }

            // Diffusion pipelines: one row per component.
            y += super::model_pipe::draw(ui, ctx, Rect::new(body.x, y, body.w, 0.0), &pipe_rows);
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

            // Memory needed to run, from the config: one figure each.
            let mut mem_rows = vec![(tr("Weights"), util::bytes(f(&sm, "bytes")))];
            mem_rows.extend(super::hardware::run_memory_rows(run_kind, run_contrastive, &sm));
            let note = match &remote_line {
                // On Hugging Face: what has been read so far, small files included.
                Some(line) => format!("{}: {line}", tr("On Hugging Face")),
                None => tr("Weights are read from disk as needed"),
            };
            ui.label(ui.at(body, 0.0, body.w, y, 18.0), &tr("Memory to run").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 20.0;
            let figures: Vec<&(String, String)> = mem_rows.iter().filter(|(_, v)| !v.is_empty()).take(4).collect();
            let cells = Rect::new(body.x, y, body.w, 60.0).columns(figures.len().max(1), 12.0);
            for (c, (k, v)) in cells.iter().zip(&figures) {
                stat(ui, *c, k, v);
                ui.tooltip(*c, note.clone());
            }
            y += 72.0;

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
    /// The tensor whose spread is shown, and when it began to rise.
    risen: Option<(String, f64)>,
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
    /// The chosen tensor with everything measured about it; without one, the list.
    fn data(&self, ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let Some(m) = ctx.model.as_ref() else { return Json::Null };
        let row = |t: &modeldive_core::TensorInfo| obj! { "name" => t.name.clone(), "shape" => Json::Array(t.shape.iter().map(|v| Json::from(*v as i64)).collect()), "type" => t.dtype.to_string(), "bytes" => t.nbytes as i64 };
        match ctx.ws.tensor.as_ref().and_then(|n| m.source.info(n).ok()) {
            Some(t) => {
                let mut j = row(t);
                for (key, at) in [("values", "stats"), ("spectrum", "spectral")] {
                    if let Some(Some(Ok(v))) = self.jobs.get(&(t.name.clone(), at)).map(|j| j.result.as_ref()) {
                        j.insert(key, v.clone());
                    }
                }
                j
            }
            None => obj! { "tensors" => Json::Array(m.source.tensors().iter().take(4096).map(row).collect()) },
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
        let r = super::header(ui, r, &tr("Tensors"), &tr("Every block of numbers in the file. Choose one to see how its values spread, what the matrix looks like and how many directions it really uses."));
        let (list_r, detail_r) = r.take_left((r.w * 0.48).clamp(340.0, 640.0));
        let detail_r = detail_r.pad(16.0, 0.0, 0.0, 0.0);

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
        let cols = [Column::new(mark("Name"), 0.52).mono(), Column::new(mark("Shape"), 0.18), Column::new(mark("Type"), 0.12), Column::new(mark("Size"), 0.18)];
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
                2 => Value::Text(ti.dtype.to_string().replace("bfloat", "BF").replace("float", "F").replace("uint", "U").replace("int", "I")),
                _ => Value::Num(ti.nbytes as f64, util::bytes(ti.nbytes as f64)),
            }
        };
        // The chosen tensor is the shared one.
        // Before anybody chooses, the first matrix of a layer (the largest tables take longest to read).
        let shown = ctx.ws.tensor.clone().or_else(|| all_tensors.iter().filter(|t| t.shape.len() == 2 && t.readable).min_by_key(|t| (!t.name.contains("layers.0.") && !t.name.contains("blk.0."), t.numel())).map(|t| t.name.clone()));
        self.table.selected = shown.as_ref().and_then(|n| (0..item_count).position(|i| item_at(i).name == *n));
        let choices = |r: usize| tensor_choices(&item_at(r).name);
        let ev = self.table.draw(ui, ctx, "tensor-list", list.inset(4.0), &cols, item_count, 28.0, &cell, Some(&choices));
        if let Some(r) = ev.clicked {
            ctx.ws.tensor = (r < item_count).then(|| item_at(r).name.clone());
        }
        if item_count == 0 {
            ui.label_center(list, &tr("No tensor matches"), 13.0, Font::Regular, t.muted);
        }

        // The detail.
        let Some(name) = shown else {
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
                    "stats" => {
                        let now = ui.input.time;
                        if self.risen.as_ref().is_none_or(|(n, _)| *n != name) {
                            self.risen = Some((name.clone(), now));
                        }
                        let built = grown(now, self.risen.as_ref().map_or(0.0, |(_, at)| *at), 0.7);
                        ui.state.animating |= built < 1.0;
                        draw_stats(ui, area, &j, built)
                    }
                    "preview" => draw_preview(ui, area, &j),
                    _ => draw_spectrum(ui, area, &j),
                }
            }
        }
    }
}

/// The values of a tensor as one shape: how many values lie where, with the percentiles marked
/// on it; the other figures are chips under it. `built` (0 to 1) is how far the shape has risen.
fn draw_stats(ui: &mut Ui, r: Rect, j: &Json, built: f32) {
    use crate::components::stagecraft::{chip, chip_width, ground};
    let t = ui.theme.clone();
    let cards = Rect::new(r.x, r.y, r.w, 64.0).columns(4, 10.0);
    stat(ui, cards[0], crate::lang::tr_s("Mean"), &util::num(f(j, "mean")));
    stat(ui, cards[1], crate::lang::tr_s("Spread (std)"), &util::num(f(j, "std")));
    stat(ui, cards[2], crate::lang::tr_s("Smallest"), &util::num(f(j, "min")));
    stat(ui, cards[3], crate::lang::tr_s("Largest"), &util::num(f(j, "max")));
    let empty_json = Json::Null;
    let hist = j.get("histogram").unwrap_or(&empty_json);
    let figures = [
        (tr("Zeros"), format!("{:.2}%", f(j, "zero_fraction") * 100.0)),
        (tr("Not a number / infinite"), format!("{} / {}", f(j, "nan"), f(j, "inf"))),
        (tr("Skewness"), util::num(f(j, "skewness"))),
        (tr("Excess kurtosis (tails)"), util::num(f(j, "excess_kurtosis"))),
        (tr("Length (L2 norm)"), util::num(f(j, "l2_norm"))),
    ];
    let stage = Rect::new(r.x, r.y + 76.0, r.w, (r.h - 76.0 - 76.0).clamp(120.0, 520.0));
    ground(ui, stage);
    let title = crate::lang::tr_s("How the values are spread");
    let tw = chip_width(ui, title);
    chip(ui, ui.at(stage, 12.0, tw, stage.y + 10.0, 24.0), title, Some(t.series));
    let counts = floats(hist, "counts");
    let (lo, hi) = (f(hist, "min") as f32, f(hist, "max") as f32);
    let plot = stage.pad(18.0, 48.0, 18.0, 40.0);
    if counts.len() >= 2 && hi > lo && plot.h > 30.0 {
        let most = counts.iter().fold(1e-9f32, |a, v| a.max(*v));
        let n = counts.len();
        let pts: Vec<(f32, f32)> = (0..n).map(|i| (plot.x + plot.w * (i as f32 + 0.5) / n as f32, plot.bottom() - counts[i] / most * plot.h * built)).collect();
        ui.canvas.fill_under(&pts, plot.bottom(), t.series.with_alpha(0.2));
        ui.canvas.polyline(&pts, 2.0, t.series);
        ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.axis);
        let x_of = |v: f32| plot.x + plot.w * ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        let height_at = |x: f32| {
            let i = (((x - plot.x) / plot.w * n as f32) as usize).min(n - 1);
            counts[i] / most * plot.h * built
        };
        // The percentiles stand on the shape: the middle one strong, the others light.
        let q = hist.get("quantiles").unwrap_or(&empty_json);
        let mut last_label = f32::NEG_INFINITY;
        for (k, v) in q.as_object().unwrap_or(&[]) {
            let v = v.as_f64().unwrap_or(0.0);
            let x = x_of(v as f32);
            let middle = k == "p50";
            let c = if middle { t.series_strong } else { t.ink2.with_alpha(0.55) };
            ui.canvas.line(x, plot.bottom(), x, plot.bottom() - height_at(x).max(8.0), if middle { 2.0 } else { 1.0 }, c);
            ui.canvas.fill_circle(x, plot.bottom(), if middle { 4.0 } else { 2.6 }, c);
            let name = trf("{} percentile", &[&k.replace('p', "")]);
            if x - last_label > 46.0 && x + 23.0 < plot.right() + 18.0 {
                ui.label_center(Rect::new(x - 23.0, plot.bottom() + 5.0, 46.0, 14.0), &crate::lang::quantity(&format!("{}%", k.replace('p', ""))), 10.0, if middle { Font::Bold } else { Font::Mono }, if middle { t.ink } else { t.muted });
                last_label = x;
            }
            let near = Rect::new(x - 5.0, plot.y, 10.0, plot.h + 22.0);
            if ui.hover(near) {
                ui.tip_here(format!("{name}: {}", util::num(v)));
            }
        }
        ui.label(Rect::new(stage.x + 8.0, stage.bottom() - 18.0, 90.0, 14.0), &util::num(f64::from(lo)), 10.0, Font::Mono, t.muted);
        ui.label_right(Rect::new(stage.right() - 98.0, stage.bottom() - 18.0, 90.0, 14.0), &util::num(f64::from(hi)), 10.0, Font::Mono, t.muted);
        // Pointing anywhere on the shape says how many values lie there.
        if ui.hover(plot) {
            let i = (((ui.input.mouse.0 - plot.x) / plot.w * n as f32) as usize).min(n - 1);
            let (a, b) = (lo + (hi - lo) * i as f32 / n as f32, lo + (hi - lo) * (i + 1) as f32 / n as f32);
            ui.canvas.fill_circle(pts[i].0, pts[i].1, 4.0, t.ink);
            ui.tip_here(format!("{} … {}: {}", util::num(f64::from(a)), util::num(f64::from(b)), util::thousands(counts[i] as u64)));
        }
    }
    // The other figures: chips, wrapping onto a second line when they must.
    let (mut x, mut y) = (0.0, stage.bottom() + 10.0);
    for (k, v) in &figures {
        let text = format!("{k}  {v}");
        let w = chip_width(ui, &text);
        if x + w > r.w && x > 0.0 {
            x = 0.0;
            y += 30.0;
        }
        chip(ui, ui.at(r, x, w.min(r.w), y, 24.0), &text, None);
        x += w + 6.0;
    }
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
    /// The walk from input to output: which part is shown, and whether it began by itself.
    player: crate::components::stagecraft::Player,
    step: usize,
    began: bool,
    /// The technique chosen, and the one pointed at in the last frame: its sentence is the caption.
    tech: Option<usize>,
    tech_hover: Option<usize>,
}

/// The parts of the stack a size belongs to: the block that repeats, the first part, or neither.
fn size_home(label: &str) -> u8 {
    match label {
        "Layers" | "Attention heads" | "Key/value heads" | "Feed-forward width" => 1,
        "Vocabulary" | "Width" => 0,
        _ => 2,
    }
}

/// How long the walk stays on one part, at the three speeds.
const PART_SECS: [f64; 3] = [5.0, 3.0, 1.6];

/// The first words of a part of the stack: its name on the picture.
fn part_name(part: &str) -> String {
    let end = part.find([':', ',']).unwrap_or(part.len());
    let name = part[..end].trim();
    if name.chars().count() > 46 {
        name.chars().take(45).collect::<String>() + "…"
    } else {
        name.to_string()
    }
}

/// Whether a part of the stack is the block that repeats.
fn repeats(part: &str) -> bool {
    part.contains('×') || part.to_lowercase().contains("layers") || part.to_lowercase().contains("block")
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
        (self.step, self.began, self.tech, self.tech_hover) = (0, false, None, None);
        self.player.stop();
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
        let (mut player, mut step, mut began, mut tech) = (self.player, self.step, self.began, self.tech);
        let shown_tech = self.tech_hover.or(tech);
        let mut tech_hover = None;
        ui.scroll(id("architecture"), r, |ui, area| {
            use crate::components::stagecraft::{caption, card, card_width, chip, chip_width, ground, one_sentence, Sign};
            // The scroll bar has a gutter of its own.
            let area = ui.at(area, 0.0, area.w - 12.0, area.y, area.h);
            let fam = j.get("family").cloned().unwrap_or_default();
            let title = if s(&fam, "title").is_empty() { tr("Architecture") } else { s(&fam, "title").to_string() };
            let body = header(ui, area, &title, s(&fam, "what"));
            let mut y = body.y;
            // What the family means: one sentence, the rest on hover.
            if !s(&fam, "meaning").is_empty() {
                let line = ui.at(body, 0.0, body.w, y, 20.0);
                ui.label(line, &one_sentence(s(&fam, "meaning")), 13.0, Font::Regular, t.ink2);
                ui.tooltip(line, s(&fam, "meaning").to_string());
                y += 28.0;
            }
            let dims = arr(&j, "dimensions").to_vec();
            let size_of = |label: &str| dims.iter().find(|d| s(d, "label") == label).and_then(|d| d.get("value")).and_then(Json::as_i64);
            let figure = |d: &Json| match d.get("value") {
                Some(Json::Int(i)) => util::thousands(*i as u64),
                Some(other) => short(other),
                None => String::new(),
            };
            let stack: Vec<String> = arr(&j, "stack").iter().filter_map(Json::as_str).map(String::from).collect();
            let techniques = arr(&j, "techniques").to_vec();
            // The techniques are small tiles under the picture: how many lines they take.
            let widths: Vec<f32> = techniques.iter().map(|k| card_width(ui, s(k, "title")).min(body.w)).collect();
            let mut lines = usize::from(!widths.is_empty());
            let mut run = 0.0;
            for w in &widths {
                if run + w > body.w && run > 0.0 {
                    lines += 1;
                    run = 0.0;
                }
                run += w + 8.0;
            }
            let tiles_h = lines as f32 * 44.0;
            // The stack as a picture: its parts stand on one line from input to output, the
            // block that repeats as a row of layers, each with its sizes under it; the walk goes
            // from part to part by itself. The picture takes the height that is free.
            if !stack.is_empty() {
                let now = ui.input.time;
                if !began {
                    began = true;
                    step = 0;
                    player.play(now);
                }
                step = step.min(stack.len() - 1);
                let block = stack.iter().position(|p| repeats(p));
                let stage = Rect::new(body.x, y, body.w, (area.bottom() - y - 56.0 - tiles_h - 8.0).max(340.0));
                ground(ui, stage);
                let cw = chip_width(ui, &tr("From input to output"));
                chip(ui, ui.at(stage, 12.0, cw, stage.y + 10.0, 24.0), &tr("From input to output"), Some(t.series));
                // Sizes that belong to no part stand beside the title.
                let mut cx = 12.0 + cw + 6.0;
                for d in dims.iter().filter(|d| size_home(s(d, "label")) == 2 || (size_home(s(d, "label")) == 1 && block.is_none())) {
                    let text = format!("{}  {}", crate::lang::quantity(&figure(d)), tr_dyn(s(d, "label")));
                    let w = chip_width(ui, &text);
                    if cx + w < stage.w - 110.0 {
                        chip(ui, ui.at(stage, cx, w, stage.y + 10.0, 24.0), &text, None);
                        cx += w + 6.0;
                    }
                }
                let within = player.within(now, PART_SECS);
                let line = stage.pad(18.0, 48.0, 18.0, 66.0);
                let under = 112.0;
                let pic = Rect::new(line.x, line.y, line.w, (line.h - under).max(70.0));
                // A repeated block takes four times the room of a single part.
                let weight = |p: &String| if repeats(p) { 4.0 } else { 1.0 };
                let total: f32 = stack.iter().map(weight).sum();
                let cy = pic.y + pic.h / 2.0;
                ui.canvas.line(line.x, cy, line.right(), cy, 1.5, t.axis.with_alpha(0.55));
                let scale = ui.canvas.scale;
                let mut x = line.x;
                let mut chosen = None;
                for (i, part) in stack.iter().enumerate() {
                    let w = line.w * weight(part) / total;
                    let slot = Rect::new(x, line.y, w, line.h);
                    x += w;
                    let on = i == step && shown_tech.is_none();
                    let c = if repeats(part) { t.series } else { t.palette[2] };
                    if repeats(part) {
                        let layers = size_of("Layers").filter(|l| *l > 0).unwrap_or(6) as usize;
                        let lit = (on && player.playing).then_some(within * (layers as f32 + 2.0) - 1.0);
                        let row = Rect::new(slot.x + 4.0, pic.y, slot.w - 8.0, pic.h);
                        if on {
                            ui.canvas.fill_round_rect(row, 12.0, c.with_alpha(0.08));
                            ui.canvas.stroke_round_rect(row, 12.0, 1.4, c.with_alpha(0.6));
                        }
                        layer_row(ui, row.pad(8.0, 10.0, 8.0, 10.0), layers, lit, 1.0, c, false);
                    } else {
                        // A single part: a station on the line, larger while the walk is on it.
                        let swell = if on && player.playing { (within * std::f32::consts::PI).sin() * 3.0 } else { 0.0 };
                        let rad = (pic.h * 0.2).clamp(15.0, 30.0).min(slot.w / 2.0 - 6.0) + if on { 3.0 } else { 0.0 } + swell;
                        let cx = slot.x + slot.w / 2.0;
                        ui.canvas.fill_circle(cx, cy, rad, t.surface);
                        ui.canvas.fill_circle(cx, cy, rad, c.with_alpha(if on { 0.3 } else { 0.12 }));
                        ui.canvas.stroke_circle(cx, cy, rad, if on { 2.0 } else { 1.2 }, c.with_alpha(if on { 1.0 } else { 0.55 }));
                        ui.label_center(Rect::new(cx - rad, cy - 10.0, rad * 2.0, 20.0), &crate::lang::digits(&(i + 1).to_string()), 13.5, Font::Bold, t.ink);
                    }
                    // Its name, on two lines when one is too short for it.
                    let names = ui.text.wrap(&part_name(part), slot.w - 6.0, 11.5, if on { Font::Bold } else { Font::Regular }, scale);
                    for (k, l) in names.iter().take(2).enumerate() {
                        ui.label_center(Rect::new(slot.x + 2.0, pic.bottom() + 6.0 + k as f32 * 15.0, slot.w - 4.0, 15.0), l, 11.5, if on { Font::Bold } else { Font::Regular }, if on { t.ink } else { t.ink2 });
                    }
                    // Its sizes: a figure and one word each.
                    let home = if Some(i) == block { 1 } else if i == 0 && block != Some(0) { 0 } else { 3 };
                    let mine: Vec<&Json> = dims.iter().filter(|d| size_home(s(d, "label")) == home).collect();
                    let per = if home == 1 { mine.len().max(1) } else { 1 };
                    let per = if slot.w / per as f32 >= 84.0 { per } else { per.div_ceil(2).max(1) };
                    let cell_w = slot.w / per as f32;
                    for (k, d) in mine.iter().enumerate() {
                        let cell = Rect::new(slot.x + (k % per) as f32 * cell_w, pic.bottom() + 40.0 + (k / per) as f32 * 34.0, cell_w, 32.0);
                        if cell.bottom() > line.bottom() + 4.0 {
                            break;
                        }
                        ui.label_center(Rect::new(cell.x, cell.y, cell.w, 18.0), &crate::lang::quantity(&figure(d)), 14.0, Font::Bold, t.ink);
                        ui.label_center(Rect::new(cell.x, cell.y + 17.0, cell.w, 14.0), &tr_dyn(s(d, "label")), 10.0, Font::Regular, t.muted);
                    }
                    let hit = Rect::new(slot.x, pic.y, slot.w, pic.h + 36.0);
                    if ui.hover(hit) {
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                        ui.tooltip(hit, part.clone());
                    }
                    if ui.clicked(hit) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hit, &part_name(part), on) {
                        chosen = Some(i);
                    }
                    if repeats(part) && i == step {
                        // The repeated block: take the chosen layer to the views that look inside it.
                        let target = crate::workspace::Target::new().layer(ctx.ws.layer.unwrap_or(0));
                        let choices: Vec<crate::components::OpenIn> = [mark("Attention"), mark("Heads"), mark("Logit lens"), mark("Tensors")].into_iter().map(|v| (v, target.clone())).collect();
                        let ow = crate::components::open_in_width(ui);
                        crate::components::open_in_menu(ui, ctx, ui.at(stage, stage.w - ow - 12.0, ow, stage.y + 11.0, 22.0), None, id2("arch-open-in", i), &choices);
                    }
                }
                if let Some(i) = chosen {
                    step = i;
                    tech = None;
                    player.stop();
                }
                // One sentence: the part the walk is on, or the technique pointed at or chosen.
                match shown_tech.and_then(|k| techniques.get(k)) {
                    Some(k) => {
                        let whole = format!("{}: {}{}", s(k, "title"), s(k, "what"), if s(k, "evidence").is_empty() { String::new() } else { format!("\n\n{}", trf("Seen as: {}", &[&s(k, "evidence")])) });
                        caption(ui, stage, &format!("{}: {}", s(k, "title"), one_sentence(s(k, "what"))), &whole, 8.0);
                    }
                    None => {
                        caption(ui, stage, &stack[step], &stack[step], 8.0);
                    }
                }
                y += stage.h + 6.0;
                let names: Vec<String> = stack.iter().map(|p| part_name(p)).collect();
                let before = (step, player.playing);
                player.bar(ui, Rect::new(body.x, y, body.w, 40.0), id("arch-walk"), &mut step, stack.len(), PART_SECS, t.series, &|k| names.get(k).cloned().unwrap_or_default());
                if before != (step, player.playing) {
                    tech = None;
                }
                y += 48.0;
            } else if !dims.is_empty() {
                // No stack to draw: the sizes alone.
                let n = dims.len().min(7);
                let cards = Rect::new(body.x, y, body.w, 60.0).columns(n, 10.0);
                for (c, d) in cards.iter().zip(&dims) {
                    stat(ui, *c, s(d, "label"), &figure(d));
                }
                y += 72.0;
            }
            // Techniques: a tile with a moving sign and a name each; the sentence is the caption.
            const SIGNS: [Sign; 8] = [Sign::States, Sign::Tree, Sign::Letters, Sign::Orbit, Sign::Curve, Sign::Table, Sign::Dots, Sign::Chain];
            let mut x = 0.0;
            for (i, k) in techniques.iter().enumerate() {
                let w = widths[i];
                if x + w > body.w && x > 0.0 {
                    x = 0.0;
                    y += 44.0;
                }
                let b = ui.at(body, x, w, y, 36.0);
                if ui.hover(b) {
                    tech_hover = Some(i);
                }
                let tip = if stack.is_empty() { format!("{}\n\n{}", s(k, "what"), trf("Seen as: {}", &[&s(k, "evidence")])) } else { String::new() };
                if card(ui, b, s(k, "title"), SIGNS[i % 8], t.palette[i % 8], tech == Some(i), &tip) {
                    tech = if tech == Some(i) { None } else { Some(i) };
                    player.stop();
                }
                x += w + 8.0;
            }
            if !techniques.is_empty() {
                y += 44.0;
            }
            y - area.y + 12.0
        });
        (self.player, self.step, self.began, self.tech, self.tech_hover) = (player, step, began, tech, tech_hover);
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
            let small = ctx.model.as_ref().is_some_and(|m| m.source.tensors().iter().map(|t| t.nbytes).sum::<u64>() < 200 << 20);
            if crate::components::act::button(ui, "spectra", Rect::new(body.x, body.y, 200.0, 34.0), &tr("Compute the spectra"), ButtonKind::Primary) || small {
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
        let note = tr("Alpha says how a matrix's strength is shared among its directions. In well-trained models it usually lies between 2 and 6. Near or under 2, a few directions carry too much, a sign of training too hard or too long; far above 6, the matrix is still close to random.");
        let nx = 3.0 * 188.0;
        let (nr, below) = if body.w - nx > 260.0 { (Rect::new(body.x + nx, body.y, body.w - nx, 64.0), 0.0) } else { (Rect::new(body.x, body.y + 62.0, body.w, 34.0), 40.0) };
        ui.paragraph(nr, &note, 11.0, Font::Regular, ui.theme.muted);
        let y = body.y + 76.0 + below;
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
        let small = m.source.tensors().iter().map(|t| t.nbytes).sum::<u64>() < 1 << 30;
        let Some(job) = self.job.as_mut() else {
            // A small file is read in a moment: no need to ask.
            if crate::components::act::button(ui, "check", ui.at(body, 0.0, 180.0, body.y, 34.0), &tr("Check every tensor"), ButtonKind::Primary) || small {
                let source = m.source.clone();
                self.job = Some(Job::spawn(move |p| {
                    crate::jobs::with_analysis(p, |progress| modeldive_analysis::scan::health(source.as_ref(), false, progress).map_err(|e| e.to_string()))
                }));
            }
            ui.label(ui.at(body, 196.0, 400.0, body.y, 34.0), &tr("Reads all the weights once; large models take a while."), 12.5, Font::Regular, t.muted);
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

#[cfg(test)]
mod family_strings {
    use modeldive_engine::family::{Run, FAMILIES};

    /// The registry's names, descriptions and run notes live in the engine (drawn with `tr_dyn`),
    /// so the source scan of the language test misses them; check them here.
    #[test]
    fn every_language_translates_the_families() {
        let mut keys: Vec<String> = Vec::new();
        for f in FAMILIES {
            keys.push(f.name.into());
            keys.push(f.description.into());
            if let Run::Yes(n) | Run::Partly(n) = f.run {
                keys.push(n.into());
            }
        }
        for code in crate::lang::complete().map(|l| l.code) {
            let missing = crate::lang::missing(code, &keys);
            assert!(missing.is_empty(), "{code} lacks {missing:?}");
        }
    }
}
