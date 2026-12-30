//! Fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?
//! 256 values of every tensor are compared; the verdict comes with its evidence: the numbers it
//! rests on, what unrelated weights reach, which layer of one model is which layer of the other,
//! and which parts changed. The work is in `analysis::fingerprint`.

use std::path::PathBuf;
use std::sync::Arc;

use modeldive_analysis::{fingerprint as fp, timeline as tl, zoo};
use modeldive_core::{obj, Json, Source};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Theme, Ui};

use super::super::creative5::depth_parts as parts;
use super::super::{ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::stagecraft;
use crate::components::table::{Column, Table, Value};
use crate::components::{act, segmented_strip};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::Ctx;

const TABS: [&str; 3] = [mark("Layer against layer"), mark("Part by part"), mark("Every tensor")];
const TAB_KEYS: [&str; 3] = ["layers", "parts", "tensors"];

fn verdict_name(v: fp::Verdict) -> String {
    tr(match v {
        fp::Verdict::Identical => mark("Identical weights"),
        fp::Verdict::SameWeights => mark("The same weights, or nearly (converted, quantised or lightly tuned)"),
        fp::Verdict::Derived => mark("Derived from the same base (fine-tuned or merged)"),
        fp::Verdict::SameArchitecture => mark("Same architecture, independent weights"),
        fp::Verdict::Unrelated => mark("Unrelated"),
    })
}

fn verdict_color(t: &Theme, v: fp::Verdict) -> Color {
    match v {
        fp::Verdict::Identical | fp::Verdict::SameWeights => t.good,
        fp::Verdict::Derived => t.series_strong,
        fp::Verdict::SameArchitecture => t.warning,
        fp::Verdict::Unrelated => t.muted,
    }
}

fn r3(v: f32) -> String {
    util::ltr(crate::lang::digits(&format!("{v:.3}")))
}

/// Another model beside the open one.
struct Kin {
    name: String,
    path: String,
    m: fp::Match,
    map: fp::LayerMap,
    /// |r| of tensors that do not belong together: the middle and the 95th percentile.
    chance: Option<(f32, f32)>,
}

impl Kin {
    /// Why this verdict: the numbers against the marks they had to reach.
    fn evidence(&self) -> String {
        let (r, c) = (r3(self.m.similarity), parts::pct(f64::from(self.m.coverage)));
        let mut s = match self.m.verdict {
            fp::Verdict::Identical => tr("Every sampled value is the same, bit for bit."),
            fp::Verdict::SameWeights => trf("Half of the paired tensors correlate above {}; 0.97 is needed for this verdict. {} of the tensors have a partner. A small amount of training and a change of number type look alike here; Every tensor shows which ones differ.", &[&r, &c]),
            fp::Verdict::Derived if self.m.coverage < 0.5 => trf("The smaller of the two is inside the larger one: half of the tensors they share correlate above {}, and only {} of the larger one's tensors have a partner.", &[&r, &c]),
            fp::Verdict::Derived => trf("Half of the paired tensors correlate above {}: too little for a copy (0.97), too much for independent weights (0.3). {} of the tensors have a partner.", &[&r, &c]),
            fp::Verdict::SameArchitecture => trf("{} of the tensors have a partner of the same shape, but half of them correlate below {}: the shapes agree and the values do not.", &[&c, &r]),
            fp::Verdict::Unrelated => trf("Only {} of the tensors have a partner of the same shape; 80% are needed to call the architecture the same.", &[&c]),
        };
        if let Some((_, high)) = self.chance.filter(|_| self.m.verdict != fp::Verdict::Identical) {
            s += " ";
            s += &trf("Tensors that do not belong together stay below {} here.", &[&r3(high)]);
        }
        let (found, moved) = self.map.moved();
        if moved > 0 {
            s += " ";
            s += &trf("{} of its {} layers match a layer at another place: layers were dropped, repeated or moved.", &[&moved, &found]);
        }
        s
    }
    /// The tensor that changed most.
    fn furthest(&self) -> Option<&fp::Pair> {
        self.m.pairs.iter().min_by(|a, b| a.r.total_cmp(&b.r))
    }
}

enum Event {
    Tensor(String, f32, f32),
    Own(Arc<fp::Fingerprint>),
    Other(Box<Kin>),
    /// A model the search found and could not read.
    Unread,
    Failed(String),
}

#[derive(Default)]
pub struct Fingerprint {
    stream: Option<Stream<Event>>,
    own: Option<Arc<fp::Fingerprint>>,
    /// (name, mean, std) per tensor as the print forms.
    bars: Vec<(String, f32, f32)>,
    results: Vec<Kin>,
    /// Path of the result on show.
    pick: String,
    tab: usize,
    path: String,
    error: Option<String>,
    model: String,
    suggested: bool,
    /// Models of the last search that could not be read.
    unread: usize,
    choosing: bool,
    table: Table,
    tensors: Table,
}

impl Fingerprint {
    fn start(&mut self, ctx: &Ctx, others: Vec<PathBuf>, scan_zoo: bool) -> bool {
        let Some(m) = &ctx.model else { return false };
        if self.stream.is_some() {
            return false;
        }
        let src: Arc<dyn Source> = m.source.clone();
        let own_path = m.path.clone();
        let known = self.own.clone();
        if known.is_none() {
            self.bars.clear();
        }
        self.error = None;
        self.unread = 0;
        self.stream = Some(
            Stream::spawn(move |send, p| {
                let progress = modeldive_analysis::Progress::new();
                let own = match known {
                    Some(k) => k,
                    None => match fp::fingerprint(&*src, &progress, &mut |t| {
                        send(Event::Tensor(t.name.clone(), t.mean, t.std));
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(e) => {
                            send(Event::Failed(e.to_string()));
                            return;
                        }
                    },
                };
                send(Event::Own(own.clone()));
                let named = !others.is_empty();
                let mut list = others;
                if scan_zoo {
                    p.set(0.0, tr("Looking for models of a similar size"));
                    let size = own.params as f64;
                    zoo::scan(&[], &mut |e| {
                        if e.path != own_path && (e.bytes as f64) < size * 8.0 && (e.bytes as f64) > size / 8.0 && list.len() < 24 {
                            list.push(e.path);
                        }
                        !p.cancelled()
                    });
                    if list.is_empty() {
                        send(Event::Failed(tr("No other model of a similar size was found on this computer.")));
                    }
                }
                for (i, path) in list.iter().enumerate() {
                    let name = modeldive_core::source::display_name(path);
                    p.set(i as f32 / list.len().max(1) as f32, trf("Comparing with {}", &[&name]));
                    let print = modeldive_core::open(path).and_then(|o| fp::fingerprint(&*o, &progress, &mut |_| {}));
                    let other = match print {
                        Ok(o) => o,
                        Err(e) => {
                            // Found by the search: skipped. Asked for by name: said.
                            if named {
                                send(Event::Failed(trf("{} could not be read: {}", &[&name, &e])));
                            } else {
                                send(Event::Unread);
                            }
                            continue;
                        }
                    };
                    let m = fp::compare(&own, &other);
                    let kin = Kin { name, path: path.display().to_string(), map: fp::layer_map(&own, &other), chance: fp::background(&own, &other, &m), m };
                    if !send(Event::Other(Box::new(kin))) || p.cancelled() {
                        return;
                    }
                }
            })
            .named(&tr("Fingerprint")),
        );
        true
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for e in s.items.drain(..) {
            match e {
                Event::Tensor(n, m, sd) => self.bars.push((n, m, sd)),
                Event::Own(f) => self.own = Some(f),
                Event::Other(k) => {
                    self.results.retain(|x| x.path != k.path);
                    self.pick = k.path.clone();
                    self.results.push(*k);
                    self.results.sort_by(|a, b| b.m.similarity.total_cmp(&a.m.similarity));
                }
                Event::Unread => self.unread += 1,
                Event::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }
    fn picked(&self) -> Option<&Kin> {
        self.results.iter().find(|k| k.path == self.pick).or(self.results.first())
    }
    /// A model to compare with, ready in the field: another checkpoint of the same run, if any.
    fn suggest(&mut self, ctx: &Ctx) {
        if std::mem::replace(&mut self.suggested, true) || !self.path.is_empty() {
            return;
        }
        if let Some(m) = &ctx.model {
            let list = tl::checkpoints(&tl::run_folder(&m.path));
            if let Some(c) = list.iter().find(|c| c.path != m.path) {
                self.path = c.path.display().to_string();
            }
        }
    }
    fn summary(&self) -> String {
        let mut s = match &self.own {
            Some(f) => format!("Fingerprint {} of {} ({} tensors sampled, {} parameters).", f.id(), self.model, f.tensors.len(), f.params),
            None => "Fingerprint not made yet.".into(),
        };
        for k in self.results.iter().take(12) {
            s += &format!(" {}: {} (median r {:.3}, {:.0}% of tensors paired). {}", k.name, k.m.verdict.english(), k.m.similarity, k.m.coverage * 100.0, k.evidence());
        }
        s
    }
}

impl View for Fingerprint {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Fingerprint")
    }
    fn group(&self) -> &'static str {
        mark("Compare")
    }
    fn hint(&self) -> &'static str {
        mark("A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = Fingerprint::default();
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn path_chosen(&mut self, ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.path = path.into();
        self.start(ctx, vec![PathBuf::from(path)], false);
    }
    fn context(&self, _ctx: &Ctx) -> String {
        format!("Fingerprint view. {}", self.summary())
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let results: Vec<Json> = self.results.iter().map(|k| {
            let mut j = k.m.to_json(3);
            j.insert("name", k.name.clone());
            j.insert("path", k.path.clone());
            j.insert("evidence", k.evidence());
            j.insert("unrelated_reach", k.chance.map(|c| f64::from(c.1)));
            let (found, moved) = k.map.moved();
            j.insert("layers_matched", found);
            j.insert("layers_elsewhere", moved);
            j
        }).collect();
        let mut out = obj! { "fingerprint" => self.own.as_ref().map(|f| f.to_json()), "compared" => results, "error" => self.error.clone() };
        if let Some(k) = self.picked() {
            out.insert("chosen", k.name.clone());
            out.insert("tensors", Json::Array(k.m.pairs.iter().map(|p| obj! { "tensor" => p.a.clone(), "partner" => p.b.clone(), "correlation" => f64::from(p.r) }).collect()));
            out.insert("layers", Json::Array(k.map.best().iter().enumerate().map(|(i, b)| obj! { "layer" => i, "most_like" => b.0, "correlation" => f64::from(b.1) }).collect()));
        }
        out
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let one = object(&[("name", ty("string", "The other model.")), ("verdict", ty("string", "identical, same_weights, derived, same_architecture or unrelated.")), ("similarity", ty("number", "Median correlation of the paired tensors.")), ("coverage", ty("number", "Share of tensors with a partner.")), ("evidence", ty("string", "Why this verdict.")), ("unrelated_reach", ty("number", "The 95th percentile of |r| between tensors that do not belong together.")), ("layers_elsewhere", ty("integer", "Layers whose best match is at another place."))]);
        let data = object(&[("fingerprint", ty("object", "The open model's print and its id.")), ("compared", array_of(one, "Every model compared, most alike first.")), ("tensors", ty("array", "The chosen one's tensor pairs with their correlation.")), ("layers", ty("array", "Each layer's most similar layer in the chosen one."))]);
        vec![
            A::new("make", mark("Make the fingerprint"), "Sample 256 values from every tensor of the open model (fixed positions, format-independent) and return its fingerprint id. Reads weights only; fast even for large models.").long().returns("data", data.clone()),
            A::new("compare", mark("Compare with a model file"), "Fingerprint another model file or folder and compare it with the open model: verdict identical / same_weights (re-saved, converted, quantised) / derived (fine-tuned or merged from the same base) / same_architecture (independent weights) / unrelated, with the median per-tensor correlation, the share of tensors paired, what unrelated tensors reach, and which layer matches which.").path("path", "Path of the other model (file or folder).").req().long().returns("data", data.clone()),
            A::new("scan", mark("Find relatives on this computer"), "Compare the open model with every model of similar size found on this computer (Hugging Face cache, Ollama, LM Studio, ~/models, ~/Downloads); results are sorted by similarity.").long().returns("data", data.clone()),
            A::new("choose", mark("Look at one comparison"), "Show one of the models compared.").str("name", "Its name or path.").req().returns("data", data),
            A::new("show", mark("Show layers, parts or tensors"), "Choose the tab of the comparison.").choice("what", "The tab.", &TAB_KEYS).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or_default().to_string();
        let no = "no model is open, or work is running";
        match action {
            "make" => Some(if self.start(ctx, Vec::new(), false) { "making the fingerprint" } else { no }.into()),
            "compare" => {
                self.path = s("path");
                let p = PathBuf::from(self.path.trim());
                if !p.exists() {
                    return Some(format!("no such path: {}", self.path));
                }
                Some(if self.start(ctx, vec![p], false) { "comparing" } else { no }.into())
            }
            "scan" => Some(if self.start(ctx, Vec::new(), true) { "looking for relatives on this computer" } else { no }.into()),
            "choose" => {
                let n = s("name");
                Some(match self.results.iter().find(|k| k.path == n || k.name.eq_ignore_ascii_case(&n)) {
                    Some(k) => {
                        self.pick = k.path.clone();
                        format!("{}: {}", k.name, k.evidence())
                    }
                    None => format!("not compared yet: {n}"),
                })
            }
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| *k == s("what")).unwrap_or(self.tab);
                Some(format!("showing {}", TAB_KEYS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let body = super::super::header(ui, r, &tr("Fingerprint"), &tr("Is another model the same weights, a copy at fewer bits, a fine-tune, or something else with the same shape? 256 values of every tensor, read at the same places in any format, are enough to tell."));
        if ctx.model.is_none() {
            return super::super::empty(ui, body, &tr("No model open"), &tr("Open a model to fingerprint it."));
        }
        self.model = parts::model_name(ctx);
        self.suggest(ctx);
        if self.own.is_none() && self.stream.is_none() && self.error.is_none() {
            let others = std::env::var("MODELDIVE_FP_SCAN").map(|p| p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect()).unwrap_or_default();
            self.start(ctx, others, false);
        }
        ui.state.animating |= self.stream.is_some();
        ui.scroll(id("fp-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let mut y = page.y + self.inputs(ui, ctx, page);
            if let Some(s) = &self.stream {
                let (k, what) = s.progress.get();
                y += parts::working(ui, Rect::new(page.x, y, page.w, 24.0), k, &what);
            }
            if let Some(e) = &self.error {
                y += parts::warn(ui, Rect::new(page.x, y, page.w, 20.0), e);
            }
            if self.results.is_empty() {
                let say = tr("Compare with a file, or let ModelDive look for relatives among the models on this computer.");
                y += self.print(ui, Rect::new(page.x, y, page.w, (body.bottom() - y - 6.0).max(300.0)), &say, "");
                return y - page.y;
            }
            if self.unread > 0 {
                y += parts::say(ui, Rect::new(page.x, y, page.w, 20.0), &trf("{} of the models found could not be read.", &[&self.unread]), ui.theme.muted);
            }
            // The print is the page; which model it is held against is chosen under it.
            if let Some((name, full)) = self.picked().map(|k| (verdict_name(k.m.verdict), k.evidence())) {
                let listed = (self.results.len() as f32 * 28.0 + 44.0).min(240.0) + 20.0;
                y += self.print(ui, Rect::new(page.x, y, page.w, (body.bottom() - y - listed).max(320.0)), &name, &format!("{name}\n{full}")) + 12.0;
            }
            y += self.list(ui, ctx, Rect::new(page.x, y, page.w, 100.0));
            y += self.detail(ui, ctx, Rect::new(page.x, y, page.w, (body.bottom() - y).max(300.0)));
            y + 10.0 - page.y
        });
    }
}

impl Fingerprint {
    fn inputs(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let idle = self.stream.is_none();
        let (choose, compare, find) = (tr("Choose…"), tr("Compare"), tr("Find relatives on this computer"));
        let (cw, ow, fw) = (ui.button_width(&choose), ui.button_width(&compare), ui.button_width(&find));
        let one_row = r.w >= cw + ow + fw + 220.0;
        let mut y = r.y;
        let w = if one_row { r.w - cw - ow - fw - 24.0 } else { r.w - cw - ow - 16.0 };
        let enter = act::text_field(ui, "compare", id("fp-path"), ui.at(r, 0.0, w, y, 30.0), &mut self.path, &tr("Path of another model…"));
        if ui.button(ui.at(r, w + 8.0, cw, y, 30.0), &choose, ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(true);
        }
        let ready = idle && !self.path.trim().is_empty();
        if (act::button_enabled(ui, "compare", ui.at(r, w + cw + 16.0, ow, y, 30.0), &compare, ButtonKind::Primary, ready) || enter) && ready {
            self.start(ctx, vec![PathBuf::from(self.path.trim())], false);
        }
        let mut x = w + cw + ow + 24.0;
        if !one_row {
            y += 38.0;
            x = 0.0;
        }
        if act::button_enabled(ui, "scan", ui.at(r, x, fw, y, 30.0), &find, ButtonKind::Normal, idle) {
            self.start(ctx, Vec::new(), true);
        }
        y + 42.0 - r.y
    }

    /// The open model's own print, drawn as one: a ridge for every tensor from the first in the
    /// middle to the last at the rim, as thick as its values spread. Beside another model each
    /// ridge is coloured by how alike the two are there.
    fn print(&self, ui: &mut Ui, r: Rect, say: &str, full: &str) -> f32 {
        let t = ui.theme.clone();
        let stage = r;
        stagecraft::ground(ui, stage);
        let title = match &self.own {
            Some(f) => trf("This model's print: {}", &[&util::ltr(f.id())]),
            None => tr("The print, tensor by tensor"),
        };
        let mut said = vec![(title, Some(t.series), String::new())];
        let kin = self.picked();
        if let Some(k) = kin {
            said.push((format!("{} · {}", k.name, r3(k.m.similarity)), Some(verdict_color(&t, k.m.verdict)), verdict_name(k.m.verdict)));
        }
        stagecraft::chips(ui, stage, 12.0, &said);
        let mut foot = stage.bottom() - 12.0;
        if !say.is_empty() {
            foot = stagecraft::caption(ui, stage, say, full, 12.0).y - 10.0;
        }
        if self.bars.is_empty() {
            return stage.h;
        }
        let like: std::collections::HashMap<&str, f32> = kin.map(|k| k.m.pairs.iter().map(|p| (p.a.as_str(), p.r)).collect()).unwrap_or_default();
        let most = self.bars.iter().map(|b| b.2).fold(1e-9f32, f32::max);
        // Neighbours share a ridge where there are more tensors than ridges fit.
        let (cx, top) = (stage.x + stage.w / 2.0, stage.y + 44.0);
        let high = (foot - top) / 2.0;
        let cy = top + high;
        let each = self.bars.len().div_ceil((high / 4.0).max(8.0) as usize).max(1);
        let rings: Vec<&[(String, f32, f32)]> = self.bars.chunks(each).collect();
        let n = rings.len();
        let pitch = high / (n as f32 + 1.0);
        let grown = parts::grow(ui, id("fp-grow"), id(&self.model) ^ kin.map_or(0, |k| id(&k.path)), 1.6);
        let wide = (stage.w * 0.42 / high).min(1.5);
        let mouse = ui.input.mouse;
        let reach = { let (dx, dy) = ((mouse.0 - cx) / wide, mouse.1 - cy); (dx * dx + dy * dy).sqrt() };
        let over = ui.hover(Rect::new(stage.x, top, stage.w, foot - top)).then(|| (reach / pitch - 0.5).floor()).filter(|k| *k >= 0.0 && (*k as usize) < n).map(|k| k as usize);
        for (k, group) in rings.iter().enumerate() {
            if k as f32 > grown * n as f32 {
                break;
            }
            let sd = group.iter().map(|b| b.2).fold(0f32, f32::max);
            let mean = group.iter().map(|b| b.1).sum::<f32>() / group.len() as f32;
            let rad = (k as f32 + 1.0) * pitch;
            let thick = ((sd / most).sqrt() * pitch * 0.78).max(1.0);
            // No partner in the other model: a pale ridge.
            let c = match kin {
                None => t.series,
                Some(_) => {
                    let r = group.iter().filter_map(|b| like.get(b.0.as_str())).copied().fold(f32::NAN, f32::min);
                    if r.is_nan() { t.track } else { t.critical.mix(t.good, r.clamp(0.0, 1.0)) }
                }
            };
            let c = if over.is_some_and(|o| o != k) { c.with_alpha(0.35) } else { c };
            // The ridge opens where the mean of its values turns it to, as no two prints do alike.
            let turn = mean * 400.0 + k as f32 * 0.21;
            let steps = (18 + k * 2).min(72);
            let mut last: Option<(f32, f32)> = None;
            for q in 0..=steps {
                let u = q as f32 / steps as f32 * 5.75 + turn;
                let bend = 1.0 + 0.05 * (u * 3.0 + k as f32 * 0.35).sin();
                let p = (cx + u.cos() * rad * wide * bend, cy + u.sin() * rad * bend.min(1.0));
                if let Some(l) = last {
                    ui.canvas.line(l.0, l.1, p.0, p.1, thick, c);
                }
                last = Some(p);
            }
        }
        if let Some(k) = over {
            let tips: Vec<String> = rings[k].iter().take(6).map(|(n, m, sd)| {
                let line = trf("{}: mean {}, spread {}", &[n, &util::num(f64::from(*m)), &util::num(f64::from(*sd))]);
                like.get(n.as_str()).map_or(line.clone(), |r| format!("{line} · {}", r3(*r)))
            }).collect();
            ui.tip_here(tips.join("\n"));
        }
        stage.h
    }

    fn list(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let results = &self.results;
        let cols = [Column::new(mark("Model"), 0.32), Column::new(mark("Verdict"), 0.38), Column::new(mark("Correlation"), 0.15), Column::new(mark("Paired"), 0.15)];
        let cell = |k: usize, c: usize| {
            let x = &results[k];
            match c {
                0 => Value::Text(x.name.clone()),
                1 => Value::Text(verdict_name(x.m.verdict)),
                2 => Value::Num(f64::from(x.m.similarity), r3(x.m.similarity)),
                _ => Value::Num(f64::from(x.m.coverage), parts::pct(f64::from(x.m.coverage))),
            }
        };
        let h = (results.len() as f32 * 28.0 + 44.0).min(240.0);
        let card = Rect::new(r.x, r.y, r.w, h);
        ui.card(card);
        self.table.selected = results.iter().position(|k| k.path == self.pick).or(Some(0));
        let ev = self.table.draw(ui, ctx, "fp-results", card.inset(6.0), &cols, results.len(), 28.0, &cell, None);
        if let Some(k) = ev.clicked {
            self.pick = results[k].path.clone();
        }
        h + 14.0
    }

    fn detail(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let mut tensors = std::mem::take(&mut self.tensors);
        let mut tab = self.tab;
        let Some(k) = self.picked() else { return 0.0 };
        ui.label(Rect::new(r.x, y, r.w, 22.0), &verdict_name(k.m.verdict), 15.0, Font::Bold, verdict_color(&t, k.m.verdict));
        y += 26.0;
        let evidence = k.evidence();
        let h = parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &stagecraft::one_sentence(&evidence), t.ink);
        ui.tooltip(Rect::new(r.x, y, r.w, h), evidence);
        y += h;
        if let Some(p) = k.furthest().filter(|p| p.r < 0.999) {
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("The tensor that differs most is {}, at {}.", &[&util::ltr(&p.a), &r3(p.r)]), t.ink2);
        }
        y += 4.0;
        modeldive_ui::audit::bind("show");
        if let Some(i) = segmented_strip(ui, "fp-tabs", Rect::new(r.x, y, r.w, 30.0), &TABS, tab) {
            tab = i;
        }
        y += 42.0;
        match tab {
            0 => y += layers(ui, ctx, Rect::new(r.x, y, r.w, 300.0), k),
            1 => y += part_by_part(ui, ctx, Rect::new(r.x, y, r.w, 300.0), k),
            _ => {
                let cols = [Column::new(mark("Tensor"), 0.43).mono(), Column::new(mark("Its partner"), 0.43).mono(), Column::new(mark("Correlation"), 0.14)];
                let cell = |i: usize, c: usize| {
                    let p = &k.m.pairs[i];
                    match c {
                        0 => Value::Text(p.a.clone()),
                        1 => Value::Text(p.b.clone()),
                        _ => Value::Num(f64::from(p.r), r3(p.r)),
                    }
                };
                let h = (k.m.pairs.len() as f32 * 26.0 + 44.0).clamp(80.0, 420.0);
                let card = Rect::new(r.x, y, r.w, h);
                ui.card(card);
                tensors.draw(ui, ctx, "fp-tensors", card.inset(6.0), &cols, k.m.pairs.len(), 26.0, &cell, None);
                y += h + 12.0;
            }
        }
        self.tensors = tensors;
        self.tab = tab;
        y - r.y
    }
}

fn layers(ui: &mut Ui, ctx: &mut Ctx, r: Rect, k: &Kin) -> f32 {
    let t = ui.theme.clone();
    let m = &k.map;
    if m.rows == 0 || m.cols == 0 {
        return parts::say(ui, r, &tr("The tensor names of one of the two hold no layer numbers, so layers cannot be told apart. The other tabs compare tensor by tensor."), t.ink2);
    }
    let mut y = r.y;
    y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("Each row is a layer of this model, each column a layer of the other. A related model draws a line from corner to corner; a break or a shift in it is where layers were dropped, repeated or moved."), t.ink2);
    let side = (r.w - 90.0).min(440.0);
    let h = (side * m.rows as f32 / m.cols as f32).clamp(80.0, 440.0);
    let inner = ui.panel(Rect::new(r.x, y, r.w, h + 74.0), &trf("Layers of this model against layers of {}", &[&k.name]));
    let lw = 60.0;
    let map = Rect::new(inner.x + lw, inner.y, side.min(inner.w - lw), h);
    let hit = charts::heatmap(ui, map, &m.r, m.rows, m.cols, true, &|a, b, v| trf("layer {} and layer {}: {}", &[&a, &b, &r3(v)]));
    let (sh, sw) = (h / m.rows as f32, map.w / m.cols as f32);
    let (ev, eh) = ((14.0 / sh).ceil().max(1.0) as usize, (26.0 / sw).ceil().max(1.0) as usize);
    for l in (0..m.rows).step_by(ev) {
        ui.label_right(Rect::new(inner.x, map.y + l as f32 * sh, lw - 6.0, sh.max(12.0)), &trf("layer {}", &[&l]), 10.5, Font::Regular, t.ink2);
    }
    for l in (0..m.cols).step_by(eh) {
        ui.label_center(Rect::new(map.x + l as f32 * sw, map.bottom() + 4.0, sw.max(24.0), 14.0), &l.to_string(), 10.5, Font::Regular, t.ink2);
    }
    if let Some((a, _)) = hit.filter(|_| ui.input.pressed) {
        ctx.ws.layer = Some(a);
    }
    y + h + 86.0 - r.y
}

fn part_by_part(ui: &mut Ui, ctx: &mut Ctx, r: Rect, k: &Kin) -> f32 {
    let t = ui.theme.clone();
    let (rows, cols, mut vals) = fp::part_map(&k.m);
    if rows.is_empty() || cols.is_empty() {
        return parts::say(ui, r, &tr("The tensor names of one of the two hold no layer numbers, so layers cannot be told apart. The other tabs compare tensor by tensor."), t.ink2);
    }
    // A part without a partner is drawn as no relation, and named so in the tip.
    let none: Vec<bool> = vals.iter().map(|v| v.is_nan()).collect();
    vals.iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = 0.0);
    let mut y = r.y;
    y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("How alike each part of each layer is. A fine-tune that trained only some parts, or an adapter that was merged in, shows as pale columns."), t.ink2);
    let h = (rows.len() as f32 * 18.0).clamp(60.0, 420.0);
    let inner = ui.panel(Rect::new(r.x, y, r.w, h + 78.0), &tr("Correlation by layer (rows) and part (columns)"));
    let lw = 60.0;
    let map = Rect::new(inner.x + lw, inner.y, inner.w - lw, h);
    let n = cols.len();
    let hit = charts::heatmap(ui, map, &vals, rows.len(), n, true, &|a, c, v| if none[a * n + c] { trf("layer {} · {}: no partner", &[&rows[a], &cols[c]]) } else { format!("{} · {}: {}", trf("layer {}", &[&rows[a]]), cols[c], r3(v)) });
    let sh = h / rows.len() as f32;
    for (i, l) in rows.iter().enumerate().step_by((14.0 / sh).ceil().max(1.0) as usize) {
        ui.label_right(Rect::new(inner.x, map.y + i as f32 * sh, lw - 6.0, sh.max(12.0)), &trf("layer {}", &[l]), 10.5, Font::Regular, t.ink2);
    }
    let sw = map.w / n as f32;
    for (c, name) in cols.iter().enumerate() {
        // The telling piece of the name: `self_attn.q_proj.weight` is q_proj.
        let mut bits = name.rsplit('.').filter(|b| *b != "weight");
        let word = bits.next().unwrap_or(name);
        let at = Rect::new(map.x + c as f32 * sw, map.bottom() + 4.0, sw - 2.0, 14.0);
        ui.label_center(at, word, 10.0, Font::Mono, t.ink2);
        if ui.hover(at) {
            ui.tooltip(at, name.clone());
        }
    }
    if let Some((a, _)) = hit.filter(|_| ui.input.pressed) {
        ctx.ws.layer = Some(rows[a]);
    }
    y + h + 90.0 - r.y
}
