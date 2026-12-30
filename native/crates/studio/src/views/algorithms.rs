//! Algorithms (ROADMAP 6u): a tab for algorithms, not models. The registry and the
//! implementations live in `modeldive_analysis::algo` (built-ins, step-language samples and the
//! user's `<settings>/algorithms/*.json`), shared with the CLI through `crate::algos`.
//!
//! Tabs: Run (live animation of the trace in a picture made for the data structure, scrubbing,
//! counters, the complexity chart against the theoretical curve), Race (every algorithm of the
//! same problem on the same input), Math (the key equation typeset with live counters and the
//! fitted constant; the lesson), 3-D (a walk-inside room per data-structure kind through
//! `f3d::Stage`, the same scene the headset gets), About (three levels of description,
//! complexity, parameters, references, related algorithms).

use modeldive_analysis::algo::{self, Entry, Input, Run, Shape, FAMILIES, GENS};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::algo_draw;
use super::f3d::{scene_spec, Stage};
use super::math_tex;
use super::{Section, View};
use crate::catalog::spec::t;
use crate::components::act;
use crate::components::stagecraft::{self as sc, Sign};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::util::ltr;
use crate::Ctx;

type A = super::ActionSpec;

const TABS: [&str; 5] = [mark("Run"), mark("Race"), mark("Math"), mark("3-D"), mark("About")];
const TAB_KEYS: [&str; 5] = ["run", "race", "math", "3d", "about"];
const GEN_WORDS: [&str; 6] = [mark("random"), mark("sorted"), mark("reversed"), mark("few unique"), mark("nearly sorted"), mark("adversarial")];
const LEVELS: [&str; 3] = [mark("Plain words"), mark("How it works"), mark("Expert")];
/// Family names, marked so every language must translate them.
const FAMILY_WORDS: [&str; 44] = [
    mark("sorting"),
    mark("searching"),
    mark("selection"),
    mark("graphs"),
    mark("strings"),
    mark("dynamic programming"),
    mark("greedy"),
    mark("divide and conquer"),
    mark("geometry"),
    mark("number theory"),
    mark("cryptography"),
    mark("compression"),
    mark("coding theory"),
    mark("numerical"),
    mark("signal processing"),
    mark("optimisation"),
    mark("probability and statistics"),
    mark("machine learning"),
    mark("data structures"),
    mark("automata and parsing"),
    mark("scheduling"),
    mark("distributed"),
    mark("simulation"),
    mark("bioinformatics"),
    mark("game search"),
    mark("satisfiability"),
    mark("constraint solving"),
    mark("planning"),
    mark("quantum"),
    mark("streaming and sketching"),
    mark("online algorithms"),
    mark("approximation"),
    mark("computer graphics"),
    mark("image processing"),
    mark("computational linguistics"),
    mark("databases"),
    mark("operating systems"),
    mark("networking"),
    mark("concurrency"),
    mark("computational finance"),
    mark("robotics"),
    mark("control"),
    mark("user"),
    mark("other"),
];
const SPEEDS: [f32; 4] = [2.0, 8.0, 30.0, 120.0];
/// Steps kept per run (the rest are counted).
const KEEP: usize = 3000;

struct AlgoListCache {
    reg_ptr: usize,
    cat_ptr: usize,
    lang: &'static str,
    query: String,
    family: usize,
    family_opts: Vec<String>,
    indices: Vec<usize>,
    ctotal: usize,
    status: String,
}

pub struct Algorithms {
    query: String,
    family: usize,
    scroll: usize,
    sel: String,
    tab: usize,
    level: usize,
    gen: usize,
    size: f32,
    seed: u64,
    typed: String,
    input: Option<(String, Input)>,
    run: Option<Run>,
    cursor: f32,
    playing: bool,
    last_time: f64,
    speed: usize,
    scaling: Option<(String, Vec<(usize, u64)>)>,
    /// A scaling measurement running on a worker thread (id, receiver).
    scaling_job: Option<(String, std::sync::mpsc::Receiver<Vec<(usize, u64)>>)>,
    race: Option<(String, Vec<Run>)>,
    stage: Stage,
    env_done: bool,
    recorded: Option<String>,
    /// The theme of the last frame drawn (scene colours follow it, light or dark).
    dark: bool,
    /// The glossary term opened from the Math lesson (its card is drawn over the view).
    term: Option<(&'static str, Rect)>,
    synced_exp: Option<crate::settings::Experience>,
    /// Cached filtered algorithm indices & family dropdown labels (avoids cloning 1,041 entries/frame).
    list_cache: Option<AlgoListCache>,
    /// The page has been shown with a running clock: the first run has played by itself.
    opened: bool,
}

impl Default for Algorithms {
    fn default() -> Self {
        Algorithms {
            query: String::new(),
            family: 0,
            scroll: 0,
            sel: "bubble-sort".into(),
            tab: 0,
            level: 0,
            gen: 0,
            size: 16.0,
            seed: 7,
            typed: String::new(),
            input: None,
            run: None,
            cursor: 0.0,
            playing: false,
            last_time: 0.0,
            speed: 1,
            scaling: None,
            scaling_job: None,
            race: None,
            stage: Stage::default(),
            env_done: false,
            recorded: None,
            dark: false,
            term: None,
            synced_exp: None,
            list_cache: None,
            opened: false,
        }
    }
}

fn fam_word(f: &str) -> String {
    FAMILY_WORDS.iter().find(|w| **w == f).map(|w| tr_dyn(w)).unwrap_or_else(|| f.to_string())
}

fn not_runnable_msg(x: &Entry) -> String {
    if x.source.starts_with("catalogue") {
        tr("Catalogued, not runnable yet: add a step-language body to its line to run it.")
    } else {
        tr("Listed in the registry, not implemented yet.")
    }
}

impl Algorithms {
    fn entry(&self) -> Option<Entry> {
        crate::algos::lookup(&self.sel)
    }

    /// The bulk-catalogue query for the current search (the family name joins the words).
    fn cat_query(&self) -> String {
        let fam = if self.family == 0 { "" } else { FAMILIES.get(self.family - 1).copied().unwrap_or("") };
        format!("{} {}", self.query, fam)
    }

    fn filtered(&self) -> Vec<Entry> {
        let r = crate::algos::registry();
        let fam = if self.family == 0 { None } else { FAMILIES.get(self.family - 1).copied() };
        let base: Vec<&Entry> = if self.query.trim().is_empty() { r.entries.iter().collect() } else { r.search(&self.query) };
        base.into_iter().filter(|x| fam.is_none_or(|f| x.family == f)).cloned().collect()
    }

    fn select(&mut self, id: &str) -> Result<String, String> {
        let x = crate::algos::lookup(id).ok_or_else(|| format!("No algorithm called {}", id))?;
        self.sel = x.id.clone();
        self.input = None;
        self.run = None;
        self.cursor = 0.0;
        self.playing = false;
        self.recorded = None;
        self.typed.clear();
        Ok(x.name.clone())
    }

    fn ensure_input(&mut self, x: &Entry) {
        if self.input.as_ref().is_none_or(|(id, _)| *id != x.id) {
            let i = algo::generate(x, GENS[self.gen.min(GENS.len() - 1)], self.size.max(1.0) as usize, self.seed);
            self.input = Some((x.id.clone(), i));
            self.run = None;
        }
    }

    fn ensure_run(&mut self, x: &Entry) {
        self.ensure_input(x);
        if self.run.as_ref().is_none_or(|r| r.id != x.id) {
            let i = &self.input.as_ref().unwrap().1;
            self.run = Some(algo::run(x, i, KEEP));
            self.cursor = 0.0;
        }
    }

    /// Scaling runs on a worker thread so big inputs never stall the frame; the chart appears
    /// when the measurement arrives.
    fn ensure_scaling(&mut self, x: &Entry) {
        if let Some((id, rx)) = &self.scaling_job {
            match rx.try_recv() {
                Ok(pts) => {
                    self.scaling = Some((id.clone(), pts));
                    self.scaling_job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.scaling = Some((id.clone(), Vec::new()));
                    self.scaling_job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let have = self.scaling.as_ref().is_some_and(|s| s.0 == x.id);
        let pending = self.scaling_job.as_ref().is_some_and(|j| j.0 == x.id);
        if x.implemented() && !have && !pending {
            let (tx, rx) = std::sync::mpsc::channel();
            let (e, g) = (x.clone(), GENS[self.gen.min(GENS.len() - 1)]);
            if std::thread::Builder::new()
                .spawn(move || {
                    if let Ok(pts) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| algo::scaling(&e, g, &crate::algos::sizes(&e)))) {
                        let _ = tx.send(pts);
                    }
                })
                .is_ok()
            {
                self.scaling_job = Some((x.id.clone(), rx));
            } else {
                self.scaling = Some((x.id.clone(), Vec::new()));
            }
        }
    }

    fn ensure_race(&mut self, x: &Entry) {
        self.ensure_input(x);
        if self.race.as_ref().is_none_or(|r| r.0 != x.id) {
            let r = crate::algos::registry();
            let rivals = r.problem(&x.problem);
            let runs = algo::race(&rivals, &self.input.as_ref().unwrap().1, 600);
            self.race = Some((x.id.clone(), runs));
        }
    }

    fn step_index(&self) -> usize {
        let n = self.run.as_ref().map(|r| r.steps.len()).unwrap_or(0);
        (self.cursor as usize).min(n.saturating_sub(1))
    }

    fn set_input(&mut self, x: &Entry, args: &Json) -> Result<String, String> {
        if let Some(g) = args.get("generator").and_then(Json::as_str) {
            self.gen = GENS.iter().position(|&w| w == g).ok_or_else(|| format!("Unknown generator {}", g))?;
        }
        if let Some(n) = args.get("size").and_then(Json::as_f64) {
            self.size = n.clamp(1.0, 100_000.0) as f32;
        }
        if let Some(s) = args.get("seed").and_then(Json::as_f64) {
            self.seed = s.max(0.0) as u64;
        }
        let mut i = algo::generate(x, GENS[self.gen], self.size as usize, self.seed);
        if let Some(text) = args.get("typed").and_then(Json::as_str) {
            i = crate::algos::parse_typed(x, text, &i)?;
            self.typed = text.to_string();
        }
        if args.get("input").is_some() || args.get("params").is_some() {
            let mut a = args.clone();
            a.remove("generator");
            i = {
                let base = crate::algos::input_from(x, &a);
                // input_from starts from the sample; keep the generated input underneath.
                let mut merged = i.clone();
                let j = args.get("input").cloned().unwrap_or(Json::Null);
                for k in ["nums", "text", "pattern", "words", "graph", "points", "labels", "matrix", "rhs", "target", "k"] {
                    if j.get(k).is_some() {
                        match k {
                            "nums" => merged.nums = base.nums.clone(),
                            "text" => merged.text = base.text.clone(),
                            "pattern" => merged.pat = base.pat.clone(),
                            "words" => merged.words = base.words.clone(),
                            "graph" => merged.graph = base.graph.clone(),
                            "points" => merged.pts = base.pts.clone(),
                            "labels" => merged.labels = base.labels.clone(),
                            "matrix" => merged.mat = base.mat.clone(),
                            "rhs" => merged.rhs = base.rhs.clone(),
                            "target" => merged.target = base.target,
                            _ => merged.k = base.k,
                        }
                    }
                }
                for (k, v) in &base.params {
                    if j.get("params").and_then(|p| p.get(k)).is_some() || args.get("params").and_then(|p| p.get(k)).is_some() {
                        merged = merged.with(k, *v);
                    }
                }
                merged
            };
        }
        self.input = Some((x.id.clone(), i));
        self.run = None;
        self.race = None;
        self.scaling = None;
        self.recorded = None;
        Ok("Input set".to_string())
    }

    /// Push the run's kept steps into the shared recordings (replayable in Recordings).
    fn record(&mut self, x: &Entry) -> String {
        self.ensure_run(x);
        let Some(run) = self.run.as_ref() else { return "Nothing to record".to_string() };
        let src = "Algorithms";
        let n = run.steps.len().max(1);
        let every = n.div_ceil(400).max(1);
        for (k, s) in run.steps.iter().enumerate().step_by(every) {
            let c = s.at;
            crate::recordings::push(src, &x.name, "algorithms", k, k as f32 / n as f32, &s.note, &[("comparisons", c.cmp as f64), ("swaps", c.swap as f64), ("reads", c.read as f64), ("writes", c.write as f64), ("ops", c.ops as f64), ("total", c.total() as f64)]);
        }
        let id = crate::recordings::finish(src);
        self.recorded = id.clone();
        match id {
            Some(id) => format!("Recorded {}", id),
            None => "Nothing to record".to_string(),
        }
    }

    fn apply_env(&mut self) {
        if self.env_done {
            return;
        }
        self.env_done = true;
        if let Ok(id) = std::env::var("MODELDIVE_ALGO") {
            let _ = self.select(&id);
        }
        if let Ok(q) = std::env::var("MODELDIVE_ALGO_QUERY") {
            self.query = q;
        }
        if let Ok(t) = std::env::var("MODELDIVE_ALGO_TAB") {
            if let Some(k) = TAB_KEYS.iter().position(|&k| k == t) {
                self.tab = k;
            }
        }
        if let Ok(l) = std::env::var("MODELDIVE_ALGO_LEVEL") {
            self.level = l.parse::<usize>().unwrap_or(0).min(2);
        }
    }

    fn scene_now(&self, x: &Entry, th: &modeldive_ui::Theme) -> Option<crate::xr::scene::Scene> {
        let run = self.run.as_ref()?;
        let s = run.steps.get(self.step_index())?;
        let i = &self.input.as_ref()?.1;
        // The headset plays the trace by its timeline and shows what each step does.
        let mut sc = algo_draw::scene(&x.name, x.kind, &s.frame, i, th);
        sc.timeline = Some((run.steps.len(), self.step_index() + 1));
        sc.title = format!("{} — {}", x.name, s.note);
        Some(sc)
    }

    // ---------- drawing ----------

    /// The list as the top of the page: the search box and the family in one row, and what was
    /// found as a strip of cards with moving signs, a page at a time.
    fn draw_list(&mut self, ui: &mut Ui, search: Rect, family: Rect, strip: Rect) {
        let th = ui.theme.clone();
        let mut q = self.query.clone();
        if act::text_field(ui, "search", id("algo-search"), search, &mut q, &tr("Search algorithms")) || q != self.query {
            self.query = q;
            self.scroll = 0;
        }
        let reg = crate::algos::registry();
        let cat = crate::algos::catalog();
        let reg_ptr = std::sync::Arc::as_ptr(&reg) as usize;
        let cat_ptr = std::sync::Arc::as_ptr(&cat) as usize;
        let lang_code = crate::lang::code();
        let cache_hit = self.list_cache.as_ref().is_some_and(|c| {
            c.reg_ptr == reg_ptr && c.cat_ptr == cat_ptr && c.lang == lang_code && c.query == self.query && c.family == self.family
        });
        if !cache_hit {
            let mut family_opts = Vec::with_capacity(FAMILIES.len() + 1);
            family_opts.push(tr("All families"));
            let table = reg.table();
            for f in FAMILIES {
                let (i, n) = table.iter().find(|t| t.0 == *f).map(|t| (t.1, t.2)).unwrap_or((0, 0));
                family_opts.push(format!("{} ({i}/{n})", fam_word(f)));
            }
            let fam = if self.family == 0 { None } else { FAMILIES.get(self.family - 1).copied() };
            let indices: Vec<usize> = if self.query.trim().is_empty() {
                reg.entries.iter().enumerate().filter(|(_, x)| fam.is_none_or(|f| x.family == f)).map(|(i, _)| i).collect()
            } else {
                let hits = reg.search(&self.query);
                let base_ptr = reg.entries.as_ptr() as usize;
                let stride = std::mem::size_of::<Entry>().max(1);
                hits.into_iter()
                    .filter(|x| fam.is_none_or(|f| x.family == f))
                    .filter_map(|x| {
                        let p = (x as *const Entry) as usize;
                        if p >= base_ptr {
                            let idx = (p - base_ptr) / stride;
                            (idx < reg.entries.len()).then_some(idx)
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            let cq = self.cat_query();
            let (ctotal, _) = if cat.is_empty() { (0, vec![]) } else { cat.search(&cq, 0, 0) };
            let total = indices.len() + ctotal;
            let status = if cat.is_empty() {
                if indices.len() == reg.entries.len() { trf("{} algorithms", &[&reg.entries.len()]) } else { trf("{} of {} algorithms", &[&indices.len(), &reg.entries.len()]) }
            } else {
                trf("{} of {} implemented · {} catalogued · {} shown", &[&reg.implemented(), &reg.entries.len(), &cat.len(), &total])
            };
            self.list_cache = Some(AlgoListCache {
                reg_ptr,
                cat_ptr,
                lang: lang_code,
                query: self.query.clone(),
                family: self.family,
                family_opts,
                indices,
                ctotal,
                status,
            });
        }
        let mut family_pick = None;
        if let Some(cache) = self.list_cache.as_ref() {
            if let Some(k) = act::dropdown(ui, "family", id("algo-family"), family, &cache.family_opts, self.family) {
                family_pick = Some(k);
            }
        }
        if let Some(k) = family_pick {
            self.family = k;
            self.scroll = 0;
        }
        let (list_len, ctotal, total, status) = {
            let cache = self.list_cache.as_ref().unwrap();
            (cache.indices.len(), cache.ctotal, cache.indices.len() + cache.ctotal, cache.status.clone())
        };
        // The cards share the strip's width evenly between the two page arrows.
        let (arrow, gap) = (26.0, 6.0);
        let room = (strip.w - 2.0 * (arrow + gap)).max(90.0);
        let rows = ((room + gap) / (196.0 + gap)).floor().max(1.0) as usize;
        let cw = (room + gap) / rows as f32 - gap;
        if ui.hover(strip) && (ui.input.scroll.0 != 0.0 || ui.input.scroll.1 != 0.0) {
            let (dx, dy) = ui.input.scroll;
            let d = if dx.abs() > dy.abs() { dx } else { dy };
            self.scroll = (self.scroll as i64 - d.signum() as i64).clamp(0, total.saturating_sub(rows) as i64) as usize;
        }
        self.scroll = self.scroll.min(total.saturating_sub(rows));
        // What the strip shows: registry entries first, then a page of the bulk catalogue.
        struct AlgoCard {
            id: String,
            name: String,
            tip: String,
            raw_fam: String,
            imp: bool,
        }
        let mut shown: Vec<AlgoCard> = Vec::with_capacity(rows);
        if let Some(cache) = self.list_cache.as_ref() {
            for &idx in cache.indices.iter().skip(self.scroll).take(rows) {
                let x = &reg.entries[idx];
                let summary = if !x.about[0].is_empty() { tr_dyn(&x.about[0]) } else { tr_dyn(&x.problem) };
                let name = tr_dyn(&x.name);
                let mut tip = format!("{name}\n{summary}\n{} · {}", fam_word(&x.family), ltr(pretty_big_o(&x.time)));
                if !x.space.is_empty() && x.space != "?" {
                    tip += &format!(" · {}", ltr(pretty_big_o(&x.space)));
                }
                if !x.implemented() {
                    tip += &format!("\n{}", tr("not implemented"));
                }
                shown.push(AlgoCard { id: x.id.clone(), name, tip, raw_fam: x.family.clone(), imp: x.implemented() });
            }
        }
        if shown.len() < rows && ctotal > 0 {
            let cq = self.cat_query();
            let off = self.scroll.saturating_sub(list_len);
            let (_, page) = cat.search(&cq, off, rows - shown.len());
            for rr in page {
                let rfam = cat.family(rr).to_string();
                let name = tr_dyn(cat.name(rr));
                let tip = format!("{name}\n{}\n{} · {}", tr_dyn(cat.problem(rr)), fam_word(&rfam), tr_dyn(cat.status(rr)));
                shown.push(AlgoCard { id: cat.id(rr).to_string(), name, tip, raw_fam: rfam, imp: cat.runnable(rr) });
            }
        }
        let mut pick = None;
        for (k, item) in shown.iter().enumerate() {
            let b = ui.at(strip, arrow + gap + k as f32 * (cw + gap), cw, strip.y, 36.0);
            let tint = if item.imp { algo_family_color(&item.raw_fam, th.series, th.dark) } else { th.muted };
            let label = ellipsize_to_width(ui, &item.name, (cw - 52.0).max(20.0), 12.5, Font::Medium);
            if sc::card(ui, b, &label, fam_sign(&item.raw_fam), tint, item.id == self.sel, &item.tip) {
                pick = Some(item.id.clone());
            }
        }
        // The page arrows at the two ends; pointing at one says where the list stands.
        let pages = total.div_ceil(rows).max(1);
        let page = (self.scroll / rows).min(pages - 1);
        let place = format!("{}\n{status}", trf("Page {} of {}", &[&(page + 1), &pages]));
        let back = ui.at(strip, 0.0, arrow, strip.y, 36.0);
        if act::button(ui, "page", back, if ui.state.rtl { "›" } else { "‹" }, ButtonKind::Normal) && self.scroll > 0 {
            self.scroll = self.scroll.saturating_sub(rows);
        }
        ui.tooltip(back, place.clone());
        let next = ui.at(strip, strip.w - arrow, arrow, strip.y, 36.0);
        if act::button(ui, "page", next, if ui.state.rtl { "‹" } else { "›" }, ButtonKind::Normal) && self.scroll + rows < total {
            self.scroll = (self.scroll + rows).min(total.saturating_sub(rows));
        }
        ui.tooltip(next, place);
        if let Some(p) = pick {
            // A choice plays by itself from its first step.
            if self.select(&p).is_ok() && ui.input.time > 0.0 {
                self.cursor = 0.0;
                self.playing = true;
            }
        }
    }

    /// Where the run stands, as chips on the picture: the step, the counters that count and the
    /// first figure of the result; the rest of each is said on pointing at it.
    fn run_chips(&self, x: &Entry, tint: Color) -> Vec<(String, Option<Color>, String)> {
        let Some(run) = self.run.as_ref() else { return Vec::new() };
        let (k, total) = (self.step_index(), run.steps.len());
        let c = run.steps.get(k).map(|s| s.at).unwrap_or(run.counters);
        let items = [(tr("comparisons"), c.cmp), (tr("swaps"), c.swap), (tr("reads"), c.read), (tr("writes"), c.write), (tr("other operations"), c.ops)];
        let all: Vec<String> = items.iter().map(|(n, v)| format!("{n} {}", crate::lang::digits(&v.to_string()))).collect();
        let all = all.join("\n");
        let dropped = if run.dropped > 0 { format!(" (+{})", run.dropped) } else { String::new() };
        let about = if x.about[0].is_empty() { tr_dyn(&x.problem) } else { tr_dyn(&x.about[0]) };
        let mut chips = vec![(format!("{}{dropped}", trf("Step {} of {}", &[&(k + 1).min(total), &total])), Some(tint), about)];
        // The counters this run makes over its whole length are the ones worth a chip.
        let whole = [run.counters.cmp, run.counters.swap, run.counters.read, run.counters.write, run.counters.ops];
        let mut order: Vec<usize> = (0..items.len()).filter(|&i| whole[i] > 0).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(whole[i]));
        order.truncate(3);
        order.sort();
        for i in order {
            chips.push((format!("{} {}", items[i].0, crate::lang::digits(&items[i].1.to_string())), None, all.clone()));
        }
        if let Ok(j) = run.out.as_ref() {
            let rows = crate::components::readout::rows(j, true);
            let whole: Vec<String> = rows.iter().map(|x| format!("{}{} {}", "  ".repeat(x.depth), x.key, x.text).trim_end().to_string()).collect();
            let whole = format!("{}\n{}", tr("Result"), whole.join("\n"));
            match rows.iter().find(|x| x.depth == 0 && !x.key.is_empty() && !x.text.is_empty() && x.key.chars().count() + x.text.chars().count() <= 24) {
                Some(x) => chips.push((format!("{} {}", x.key, x.text), None, whole)),
                None => chips.push((tr("Result"), None, whole)),
            }
        }
        chips
    }

    fn draw_run(&mut self, ui: &mut Ui, ctx: &mut Ctx, x: &Entry, r: Rect, switch_here: bool) {
        let th = ui.theme.clone();
        // Input row: generator, size, typed input, run, record (and the picture | equations switch).
        let gens: Vec<String> = GEN_WORDS.iter().map(|g| tr_dyn(g)).collect();
        let sww = if switch_here { super::eqflow::pane::Pane::switch_width(ui) + 10.0 } else { 0.0 };
        let row = if ui.state.rtl { Rect::new(r.x + sww, r.y, r.w - sww, 30.0) } else { Rect::new(r.x, r.y, r.w - sww, 30.0) };
        if switch_here {
            ctx.eq.switch(ui, Rect::new(r.x, r.y, r.w, 30.0), &mut ctx.settings);
        }
        // In a narrow row the slider stands without its word, so the buttons stay in sight.
        let (tight, narrow) = (row.w < 720.0, row.w < 540.0);
        let (gw, slw) = if narrow { (104.0, 56.0) } else if tight { (124.0, 78.0) } else { (150.0, 130.0) };
        if let Some(k) = act::dropdown(ui, "input", id("algo-gen"), ui.at(row, 0.0, gw, row.y, 30.0), &gens, self.gen) {
            self.gen = k;
            let _ = self.set_input(x, &obj! {});
        }
        let word = if narrow { 8.0 } else { 46.0 };
        if !narrow {
            ui.label(ui.at(row, gw + 10.0, 40.0, row.y + 7.0, 16.0), &tr("Size"), 11.5, Font::Regular, th.ink2);
        }
        let mut sz = self.size;
        let slider = ui.at(row, gw + word, slw, row.y + 5.0, 20.0);
        if act::slider(ui, "input", id("algo-size"), slider, &mut sz, 1.0, 256.0) {
            self.size = sz.round();
            let _ = self.set_input(x, &obj! {});
        }
        if narrow {
            ui.tooltip(slider, tr("Size"));
        }
        ui.label(ui.at(row, gw + word + slw + 8.0, 30.0, row.y + 7.0, 16.0), &(self.size as usize).to_string(), 11.5, Font::Mono, th.ink);
        let foff = gw + word + slw + 42.0;
        let (run_w, rec_w) = (ui.button_width(&tr("Run")).max(64.0), ui.button_width(&tr("Record")).max(72.0));
        let fw = (row.w - foff - run_w - rec_w - 16.0).max(40.0);
        let mut typed = self.typed.clone();
        let hint = match x.shape {
            Shape::Nums | Shape::Params => tr("Numbers, e.g. 5 3 8 1"),
            Shape::Text => tr("Text | pattern"),
            Shape::Graph => tr("Edges, e.g. 0-1:4, 1-2:3"),
            Shape::Points => tr("Points, e.g. 1,2; 3,4"),
            Shape::Matrix => tr("Matrix rows, e.g. 4 1; 1 3"),
        };
        let enter = act::text_field(ui, "input", id("algo-typed"), ui.at(row, foff, fw, row.y, 30.0), &mut typed, &hint);
        self.typed = typed;
        if enter && !self.typed.trim().is_empty() {
            let t2 = self.typed.clone();
            match self.set_input(x, &obj! { "typed" => t2.as_str() }) {
                Ok(_) => {}
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Warning, e),
            }
        }
        if act::button(ui, "run", ui.at(row, foff + fw + 8.0, run_w, row.y, 30.0), &tr("Run"), ButtonKind::Primary) {
            if !self.typed.trim().is_empty() {
                let t2 = self.typed.clone();
                if let Err(e) = self.set_input(x, &obj! { "typed" => t2.as_str() }) {
                    ctx.notify(modeldive_ui::NoticeKind::Warning, e);
                }
            } else {
                self.seed = self.seed.wrapping_add(1);
                let _ = self.set_input(x, &obj! {});
            }
            self.cursor = 0.0;
            self.playing = true;
        }
        if act::button(ui, "record", ui.at(row, foff + fw + 16.0 + run_w, rec_w, row.y, 30.0), &tr("Record"), ButtonKind::Normal) {
            let m = self.record(x);
            ctx.notify(modeldive_ui::NoticeKind::Success, m);
        }
        let bar_h = 36.0;
        let area = Rect::new(r.x, r.y + 38.0, r.w, (r.h - 38.0 - bar_h - 4.0).max(90.0));
        sc::ground(ui, area);
        if !x.implemented() {
            sc::caption(ui, area, &not_runnable_msg(x), "", 12.0);
            return;
        }
        self.ensure_run(x);
        // The first one shown plays by itself, once, where a clock runs.
        if !self.opened && ui.input.time > 0.0 {
            self.opened = true;
            if self.cursor == 0.0 {
                self.playing = true;
            }
        }
        let tint = algo_family_color(&x.family, th.series, th.dark);
        let chips = self.run_chips(x, tint);
        let run = self.run.as_ref().unwrap();
        let total = run.steps.len();
        // Playback (real dt + frame wake so Play runs smoothly at any refresh rate).
        let dt = if self.last_time > 0.0 { (ui.input.time - self.last_time).clamp(0.0, 0.1) as f32 } else { 1.0 / 60.0 };
        self.last_time = ui.input.time;
        if self.playing {
            ui.state.animating = true;
            self.cursor += dt * SPEEDS[self.speed];
            if self.cursor >= total.saturating_sub(1) as f32 {
                self.cursor = total.saturating_sub(1) as f32;
                self.playing = false;
            }
        }
        let k = self.step_index();
        let note = run.steps.get(k).map(|s| s.note.clone()).unwrap_or_default();
        let err = run.out.as_ref().err().cloned();
        // How the work grows with the input, as a small picture in the corner when there is room.
        self.ensure_scaling(x);
        let run = self.run.as_ref().unwrap();
        let low = area.h < 190.0;
        let inset = area.w >= 760.0 && area.h >= 300.0 && !ctx.settings.equations;
        let iw = if inset { 236.0 } else { 0.0 };
        let growth = trf("Time {}, space {}", &[&ltr(pretty_big_o(&x.time)), &ltr(pretty_big_o(&x.space))]);
        let mut says = String::new();
        if let Some((_, pts)) = &self.scaling {
            let f = |n: f64| algo::curve(&x.time, n);
            let fit = algo::fit(pts, f);
            let c = fit.map(|f| f.0).unwrap_or(0.0);
            let fitted = move |n: f64| algo::curve(&x.time, n).map(|y| y * c);
            if let Some((_, r2)) = fit {
                says = if r2 > 0.98 { tr("Measured counts follow the theory.") } else if r2 > 0.8 { tr("Measured counts follow the theory roughly.") } else { tr("On these inputs the counts leave the theory's curve.") };
            }
            if inset {
                let card = ui.at(area, area.w - iw - 6.0, iw - 6.0, area.y + 44.0, (area.h - 130.0).min(190.0));
                ui.label(Rect::new(card.x + 8.0, card.y, card.w - 16.0, 16.0), &growth, 11.5, Font::Medium, th.ink);
                algo_draw::complexity_chart(ui, Rect::new(card.x, card.y + 20.0, card.w, card.h - 20.0), pts, &fitted, &th, (&tr("Measured operations"), &trf("Theory: {}", &[&ltr(pretty_big_o(&x.time))])));
                if !says.is_empty() {
                    ui.tooltip(card, says.clone());
                }
            }
        }
        // A very low stage keeps the picture and says the sentence on pointing at it.
        let bare = area.h < 150.0;
        let pic = ui.at(area, 18.0, area.w - 36.0 - iw, area.y + 44.0, (area.h - 44.0 - if bare { 8.0 } else if low { 50.0 } else { 70.0 }).max(30.0));
        if ctx.settings.equations {
            use super::eqflow::{algos, Opts};
            let input = self.input.as_ref().map(|i| i.1.clone()).unwrap_or_default();
            // While the run plays, the cards follow it.
            let o = Opts { view: "Algorithms", knobs: Vec::new(), status: trf("Step {} of {}", &[&(k + 1).min(total), &total]), live: self.playing, action: "equations" };
            let key = format!("{}:{k}:{:p}:{}", x.id, run.steps.as_ptr(), run.counters.total());
            ctx.eq.show(ui, area.pad(12.0, 44.0, 12.0, 10.0), "algorithm", key, &o, || {
                let now = algos::Now::of(x, &input, run, k, size_of(x, &input));
                Box::new(move || Ok(algos::stages(&now)))
            });
        } else {
            if let Some(s) = run.steps.get(k) {
                let input = self.input.as_ref().map(|i| i.1.clone()).unwrap_or_default();
                algo_draw::draw_frame(ui, pic, &s.frame, &input, &th);
            }
            // One sentence of what the step does; all of it on pointing at it.
            match &err {
                Some(e) if bare => ui.tooltip(pic, format!("⚠ {}", trf("Stopped: {}", &[e]))),
                None if bare => ui.tooltip(pic, capital(&note)),
                Some(e) => {
                    sc::caption(ui, area, &format!("⚠ {}", trf("Stopped: {}", &[e])), "", if low { 6.0 } else { 12.0 });
                }
                None => {
                    sc::caption(ui, area, &capital(&sc::one_sentence(&note)), &note, if low { 6.0 } else { 12.0 });
                }
            }
        }
        let mut chips = chips;
        if !inset {
            chips.push((ltr(pretty_big_o(&x.time)), None, format!("{growth}\n{says}").trim_end().to_string()));
        }
        sc::chips(ui, area, 10.0, &chips);
        use crate::components::playback::{transport, Event, Transport};
        let speeds: Vec<String> = ["¼×", "1×", "4×", "16×"].iter().map(|s| s.to_string()).collect();
        let dropped = if run.dropped > 0 { format!(" (+{})", run.dropped) } else { String::new() };
        let tip = |i: usize| run.steps.get(i).map(|s| sc::one_sentence(&s.note)).unwrap_or_default();
        let bar = Transport { playing: self.playing, position: self.cursor, len: total.max(1), speeds: &speeds, speed: self.speed, start: true, ticks: None, segments: None, tip: Some(&tip), count: format!("{} / {}{dropped}", (k + 1).min(total), total), extra_w: 0.0, ink: th.ink, accent: tint };
        let (events, _) = transport(ui, Rect::new(r.x, area.bottom() + 4.0, r.w, bar_h), id("algo-transport"), &bar);
        for e in events {
            match e {
                Event::Start => {
                    self.cursor = 0.0;
                    self.playing = false;
                }
                Event::Back => {
                    self.playing = false;
                    self.cursor = (self.cursor.floor() - 1.0).max(0.0);
                }
                Event::Toggle => {
                    if !self.playing && self.cursor as usize + 1 >= total {
                        self.cursor = 0.0;
                    }
                    self.playing = !self.playing;
                }
                Event::Next => {
                    self.playing = false;
                    self.cursor = (self.cursor.floor() + 1.0).min(total.saturating_sub(1) as f32);
                }
                Event::Speed(s) => self.speed = s.min(SPEEDS.len() - 1),
                Event::Seek(p) => {
                    self.cursor = p.min(total.saturating_sub(1) as f32);
                    self.playing = false;
                }
            }
        }
    }

    fn draw_race(&mut self, ui: &mut Ui, x: &Entry, r: Rect) {
        let th = ui.theme.clone();
        if !x.implemented() {
            ui.paragraph(Rect::new(r.x, r.y + 10.0, r.w, 60.0), &not_runnable_msg(x), 13.0, Font::Regular, th.ink2);
            return;
        }
        if act::button(ui, "race", ui.at(r, 0.0, 150.0, r.y, 30.0), &tr("Run the race"), ButtonKind::Primary) {
            self.race = None;
            self.seed = self.seed.wrapping_add(1);
            let _ = self.set_input(x, &obj! {});
            self.cursor = 0.0;
            self.playing = true;
        }
        self.ensure_race(x);
        let Some((_, runs)) = self.race.as_ref() else { return };
        ui.label(ui.at(r, 164.0, r.w - 170.0, r.y + 8.0, 16.0), &trf("{} algorithms for {} on the same input", &[&runs.len(), &tr_dyn(&x.problem)]), 12.0, Font::Regular, th.ink2);
        let longest = runs.iter().map(|r| r.steps.len()).max().unwrap_or(1).max(1);
        let dt = if self.last_time > 0.0 { (ui.input.time - self.last_time).clamp(0.0, 0.1) as f32 } else { 1.0 / 60.0 };
        self.last_time = ui.input.time;
        if self.playing {
            ui.state.animating = true;
            self.cursor += dt * SPEEDS[self.speed];
            if self.cursor as usize >= longest {
                self.playing = false;
            }
        }
        let frac = (self.cursor / longest as f32).min(1.0);
        // The lanes are as long as the slowest runner shown.
        let maxops = runs.iter().take(16).map(|r| r.counters.total()).max().unwrap_or(1).max(1) as f32;
        let show = runs.len().min(8);
        let cols = if show > 4 { 4 } else { show.max(1) };
        let grid_rows = show.div_ceil(cols);
        let area = Rect::new(r.x, r.y + 40.0, r.w, r.h - 40.0);
        let bars_h = (runs.len().min(16) as f32 * 18.0 + 10.0).min(area.h * 0.4);
        let cell_h = (area.h - bars_h - 10.0) / grid_rows.max(1) as f32;
        let cw = area.w / cols as f32;
        let input = self.input.as_ref().map(|i| i.1.clone()).unwrap_or_default();
        for (k, run) in runs.iter().take(show).enumerate() {
            let cell = ui.at(area, (k % cols) as f32 * cw, cw - 8.0, area.y + (k / cols) as f32 * cell_h, cell_h - 8.0);
            ui.canvas.fill_round_rect(cell, 6.0, th.surface);
            ui.canvas.stroke_round_rect(cell, 6.0, 1.0, if run.id == x.id { th.series_strong } else { th.border });
            let name = crate::algos::registry().get(&run.id).map(|e| tr_dyn(&e.name)).unwrap_or_default();
            ui.label(ui.at(cell, 8.0, cell.w - 16.0, cell.y + 4.0, 14.0), &format!("{}. {name}", k + 1), 11.0, Font::Medium, th.ink);
            let at = ((frac * run.steps.len() as f32) as usize).min(run.steps.len().saturating_sub(1));
            if let Some(s) = run.steps.get(at) {
                algo_draw::draw_frame(ui, Rect::new(cell.x + 6.0, cell.y + 22.0, cell.w - 12.0, cell.h - 28.0), &s.frame, &input, &th);
            }
        }
        let by = area.bottom() - bars_h;
        let bar_rows = ((bars_h - 4.0) / 18.0).floor().max(1.0) as usize;
        for (k, run) in runs.iter().take(bar_rows.min(16)).enumerate() {
            let y = by + k as f32 * 18.0;
            let name = crate::algos::registry().get(&run.id).map(|e| tr_dyn(&e.name)).unwrap_or_default();
            ui.label(ui.at(area, 0.0, 220.0, y, 16.0), &name, 10.5, Font::Regular, th.ink2);
            // A runner on its lane: it stops where its own work is done, so the shortest lane wins.
            let lane = (area.w - 330.0).max(40.0);
            let done = (self.cursor / run.steps.len().max(1) as f32).min(1.0);
            let w = lane * run.counters.total() as f32 / maxops * done;
            let mine = run.id == x.id;
            let c = if mine { th.series_strong } else { th.series };
            let track = ui.at(area, 226.0, lane, y + 8.0, 1.0);
            ui.canvas.fill_rect(track, th.grid);
            let went = ui.at(area, 226.0, w.max(1.0), y + 7.0, 3.0);
            ui.canvas.fill_round_rect(went, 1.5, c.with_alpha(0.7));
            let head = if ui.state.rtl { went.x } else { went.right() };
            ui.canvas.fill_circle(head, y + 8.5, if mine { 5.5 } else { 4.0 }, c);
            ui.label(ui.at(area, 236.0 + w, 100.0, y, 16.0), &((run.counters.total() as f32 * done) as u64).to_string(), 10.5, Font::Mono, th.muted);
        }
    }

    fn draw_math(&mut self, ui: &mut Ui, x: &Entry, r: Rect) {
        let th = ui.theme.clone();
        if x.implemented() {
            self.ensure_run(x);
            self.ensure_scaling(x);
            if self.scaling_job.is_some() {
                ui.wake_in(0.1);
            }
        }
        let st = math_tex::Style { var: th.ink, ink: th.ink2, num: th.series_strong, op: th.ink2, sym: Box::new(|_: &str| th.ink), hot: None, glow: th.series.with_alpha(0.15) };
        let run_info = if x.implemented() {
            let run = self.run.as_ref().unwrap();
            // Before anybody steps through it, the whole run's counts.
            let c = if self.step_index() == 0 { run.counters } else { run.steps.get(self.step_index()).map(|s| s.at).unwrap_or(run.counters) };
            let n = self.input.as_ref().map(|(_, i)| size_of(x, i)).unwrap_or(1) as f64;
            let pts = self.scaling.as_ref().map(|(_, p)| p.clone());
            Some((c, n, pts))
        } else {
            None
        };
        let mut next_term = self.term;
        let mut go_rel: Option<String> = None;
        ui.scroll(id("algo-math"), r, |ui, r| {
            let mut y = r.y;
            let mut hits = Vec::new();
            ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("Key equation"), 13.0, Font::Medium, th.ink);
            y += 26.0;
            if !x.eq.is_empty() {
                let bx = math_tex::formula(ui, &math_tex::parse(&x.eq), Rect::new(r.x, y, r.w, 48.0), 19.0, &st, 1.0, &mut hits);
                y += bx.a + bx.d + 18.0;
            } else {
                ui.label(Rect::new(r.x, y, r.w, 16.0), &tr("No equation recorded for this algorithm."), 12.0, Font::Regular, th.muted);
                y += 26.0;
            }
            if let Some((c, n, pts)) = &run_info {
                ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("Complexity, measured live"), 13.0, Font::Medium, th.ink);
                y += 26.0;
                let fit = pts.as_ref().and_then(|p| algo::fit(p, |m| algo::curve(&x.time, m)));
                let theory = algo::curve(&x.time, *n).unwrap_or(0.0);
                let lines = [
                    format!("T(n) = O({})", tex_of(&x.time)),
                    format!("C_{{\\mathrm{{cmp}}}} = {},\\quad C_{{\\mathrm{{swap}}}} = {},\\quad C_{{\\mathrm{{total}}}} = {}", c.cmp, c.swap, c.total()),
                    format!("n = {},\\quad f(n) = {}", *n as u64, fmt_num(theory)),
                    match fit {
                        Some((k, r2)) => format!("C_{{\\mathrm{{total}}}}(n) \\approx {:.3} \\cdot f(n),\\quad R^2 = {:.3}", k, r2),
                        None => "C_{\\mathrm{total}}(n) \\approx c \\cdot f(n)".into(),
                    },
                    format!("\\frac{{C_{{\\mathrm{{total}}}}}}{{f(n)}} = {}", fmt_num(c.total() as f64 / theory.max(1e-9))),
                ];
                for l in lines {
                    let bx = math_tex::formula(ui, &math_tex::parse(&l), Rect::new(r.x + 12.0, y, r.w - 12.0, 30.0), 15.0, &st, 1.0, &mut hits);
                    y += bx.a + bx.d + 10.0;
                }
                if let Some(pts) = pts {
                    let rows: Vec<String> = pts.iter().map(|(m, ops)| format!("n\u{a0}=\u{a0}{m}:\u{a0}{ops}")).collect();
                    let ph = ui.paragraph(Rect::new(r.x + 12.0, y, r.w - 24.0, 60.0), &rows.join("    "), 11.5, Font::Regular, th.ink2);
                    y += ph + 12.0;
                }
            }
            ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("Lesson"), 13.0, Font::Medium, th.ink);
            y += 24.0;
            for (k, text) in [tr_dyn(&x.about[0]), x.about[1].clone(), x.expert()].iter().enumerate() {
                if text.is_empty() {
                    continue;
                }
                ui.label(ui.at(r, 12.0, r.w - 24.0, y, 14.0), &tr_dyn(LEVELS[k]), 11.0, Font::Medium, th.muted);
                y += 16.0;
                let h = ui.paragraph(ui.at(r, 12.0, r.w - 24.0, y, 160.0), text, 12.5, Font::Regular, th.ink);
                y += h + 10.0;
            }
            // Glossary links: terms the lesson mentions, each opening its explanation card.
            let text = format!("{} {} {} {}", x.about[0], x.about[1], x.about[2], x.name);
            let mut terms: Vec<&'static str> = Vec::new();
            for (_, id) in crate::glossary::find_terms(&text) {
                if !terms.contains(&id) {
                    terms.push(id);
                }
            }
            if !terms.is_empty() {
                ui.label(ui.at(r, 0.0, 90.0, y, 18.0), &tr("Glossary"), 12.0, Font::Medium, th.ink2);
                let mut off = 90.0;
                for id in terms {
                    let Some(term) = crate::glossary::get(id) else { continue };
                    let name = crate::glossary::name(term);
                    let w = ui.button_width(&name).min(220.0);
                    if off + w > r.w {
                        break;
                    }
                    let b = ui.at(r, off, w, y - 4.0, 26.0);
                    if act::button(ui, "term", b, &name, ButtonKind::Ghost) {
                        next_term = if next_term.is_some_and(|t| t.0 == id) { None } else { Some((id, b)) };
                    }
                    off += w + 6.0;
                }
                y += 30.0;
            }
            if !x.related.is_empty() {
                ui.label(ui.at(r, 0.0, 90.0, y, 18.0), &tr("Related"), 12.0, Font::Medium, th.ink2);
                let mut off = 90.0;
                let reg = crate::algos::registry();
                for rel in &x.related {
                    let name = reg.get(rel).map(|e| tr_dyn(&e.name)).unwrap_or_else(|| rel.clone());
                    let w = ui.button_width(&name).min(220.0);
                    if off + w > r.w {
                        break;
                    }
                    if act::button(ui, "select", ui.at(r, off, w, y - 4.0, 26.0), &name, ButtonKind::Normal) {
                        go_rel = Some(rel.clone());
                    }
                    off += w + 6.0;
                }
                y += 34.0;
            }
            y - r.y + 8.0
        });
        self.term = next_term;
        if let Some(g) = go_rel {
            let _ = self.select(&g);
        }
        if let Some((id, anchor)) = self.term {
            if let Some(term) = crate::glossary::get(id) {
                crate::glossary::term_card(ui, anchor, term, 1.0);
            }
        }
    }

    fn draw_3d(&mut self, ui: &mut Ui, ctx: &mut Ctx, x: &Entry, r: Rect) {
        let th = ui.theme.clone();
        if !x.implemented() {
            ui.paragraph(Rect::new(r.x, r.y + 10.0, r.w, 60.0), &not_runnable_msg(x), 13.0, Font::Regular, th.ink2);
            return;
        }
        self.ensure_run(x);
        if let Some(sc) = self.scene_now(x, &th) {
            let key = format!("{}#{}", x.id, self.step_index());
            self.stage.set(key, sc, ui.input.time);
        }
        let bar = Rect::new(r.x, r.bottom() - 38.0, r.w, 34.0);
        self.stage.draw(ui, ctx, Rect::new(r.x, r.y, r.w, r.h - 44.0), &[bar], false);
        let total = self.run.as_ref().map(|r| r.steps.len()).unwrap_or(1);
        let dt = if self.last_time > 0.0 { (ui.input.time - self.last_time).clamp(0.0, 0.1) as f32 } else { 1.0 / 60.0 };
        self.last_time = ui.input.time;
        if self.playing {
            ui.state.animating = true;
            self.cursor += dt * SPEEDS[self.speed];
            if self.cursor as usize + 1 >= total {
                self.playing = false;
            }
        }
        let mut c = self.cursor;
        if act::slider(ui, "step", id("algo-3d-step"), ui.at(bar, 110.0, bar.w - 120.0, bar.y + 8.0, 20.0), &mut c, 0.0, total.saturating_sub(1) as f32) {
            self.cursor = c.round();
            self.playing = false;
        }
        if act::button(ui, "run", ui.at(bar, 0.0, 100.0, bar.y, 30.0), &if self.playing { tr("Pause") } else { tr("Play") }, ButtonKind::Normal) {
            if !self.playing && self.cursor as usize + 1 >= total {
                self.cursor = 0.0;
            }
            self.playing = !self.playing;
        }
    }

    fn draw_about(&mut self, ui: &mut Ui, x: &Entry, r: Rect) {
        let th = ui.theme.clone();
        let lv: Vec<String> = LEVELS.iter().map(|l| tr_dyn(l)).collect();
        let lr: Vec<&str> = lv.iter().map(String::as_str).collect();
        if let Some(k) = act::tabs(ui, "describe", ui.at(r, 0.0, r.w.min(420.0), r.y, 28.0), &lr, self.level) {
            self.level = k;
        }
        let level = self.level;
        let mut go_rel: Option<String> = None;
        // The words, and under them (beside them on a low, wide page) the algorithm at work.
        let all = r.pad(0.0, 36.0, 0.0, 0.0);
        let (words, stage) = if all.h >= 460.0 {
            let said = ui.state.floats.get(&id("algo-about-height")).copied().unwrap_or(190.0).min(all.h * 0.5);
            let (a, b) = all.take_top(said);
            (a, Some(b.pad(0.0, 12.0, 0.0, 0.0)))
        } else if all.w >= 760.0 {
            let (a, b) = ui.lead(all, all.w * 0.55);
            (a, Some(if ui.state.rtl { b.pad(0.0, 0.0, 14.0, 0.0) } else { b.pad(14.0, 0.0, 0.0, 0.0) }))
        } else {
            (all, None)
        };
        let stage = stage.filter(|b| b.h >= 90.0);
        if stage.is_some() && x.implemented() {
            self.ensure_run(x);
        }
        if let (Some(b), Some(run)) = (stage, self.run.as_ref()) {
            sc::ground(ui, b);
            let n = run.steps.len();
            // The whole run in about twelve seconds, whatever its length; the last picture rests.
            let time = super::build_parts::clock(ui);
            let k = if n < 2 { 0 } else { (((time / 12.0).fract() * 1.12).min(1.0) * (n - 1) as f32) as usize };
            if let Some(s) = run.steps.get(k) {
                let input = self.input.as_ref().map(|i| i.1.clone()).unwrap_or_default();
                algo_draw::draw_frame(ui, b.pad(18.0, 18.0, 18.0, if b.h >= 200.0 { 62.0 } else { 14.0 }), &s.frame, &input, &th);
                if b.h >= 200.0 {
                    sc::caption(ui, b, &capital(&sc::one_sentence(&s.note)), &s.note, 10.0);
                }
            }
        }
        ui.scroll(id("algo-about"), words, |ui, r| {
            let mut y = r.y;
            let text = match level {
                0 => tr_dyn(&x.about[0]),
                1 => if x.about[1].is_empty() { tr_dyn(&x.about[0]) } else { x.about[1].clone() },
                _ => x.expert(),
            };
            let h = ui.paragraph(Rect::new(r.x, y, r.w, 220.0), &text, 14.0, Font::Regular, th.ink);
            y += h + 18.0;
            let facts = [
                (tr("Family"), fam_word(&x.family)),
                (tr("Problem"), tr_dyn(&x.problem)),
                (tr("Time"), format!("{} · {}: {}", ltr(pretty_big_o(&x.time)), tr("worst"), ltr(pretty_big_o(if x.worst.is_empty() { &x.time } else { &x.worst })))),
                (tr("Space"), ltr(pretty_big_o(&x.space))),
                (tr("Input"), tr_dyn(x.shape.name())),
                (tr("Source"), x.source.clone()),
                (tr("Aliases"), x.aliases.join(", ")),
            ];
            // The facts as chips that wrap; a long one keeps to the width and says the rest on pointing.
            let mut off = 0.0;
            for (i, (k, v)) in facts.iter().filter(|f| !f.1.is_empty()).enumerate() {
                let whole = format!("{k} {v}");
                let text = ellipsize_to_width(ui, &whole, (r.w - 24.0).max(60.0), 11.5, Font::Bold);
                let w = sc::chip_width(ui, &text).min(r.w);
                if off + w > r.w && off > 0.0 {
                    off = 0.0;
                    y += 30.0;
                }
                let b = ui.at(r, off, w, y, 24.0);
                sc::chip(ui, b, &text, (i == 0).then(|| algo_family_color(&x.family, th.series, th.dark)));
                if text != whole {
                    ui.tooltip(b, whole);
                }
                off += w + 6.0;
            }
            y += 36.0;
            if !x.params.is_empty() {
                y += 6.0;
                ui.label(Rect::new(r.x, y, r.w, 16.0), &tr("Parameters"), 12.0, Font::Medium, th.ink2);
                y += 20.0;
                for p in &x.params {
                    ui.label(ui.at(r, 12.0, r.w - 12.0, y, 16.0), &format!("{} = {} ({} … {}): {}", p.name, p.default, p.min, p.max, p.about), 11.5, Font::Mono, th.ink);
                    y += 18.0;
                }
            }
            if !x.refs.is_empty() {
                y += 6.0;
                ui.label(Rect::new(r.x, y, r.w, 16.0), &tr("References"), 12.0, Font::Medium, th.ink2);
                y += 20.0;
                for rf in &x.refs {
                    ui.label(ui.at(r, 12.0, r.w - 12.0, y, 16.0), rf, 11.5, Font::Regular, th.ink);
                    y += 18.0;
                }
            }
            if !x.related.is_empty() {
                y += 10.0;
                ui.label(ui.at(r, 0.0, 90.0, y, 18.0), &tr("Related"), 12.0, Font::Medium, th.ink2);
                let mut off = 90.0;
                let reg = crate::algos::registry();
                for rel in &x.related {
                    let name = reg.get(rel).map(|e| tr_dyn(&e.name)).unwrap_or_else(|| rel.clone());
                    let w = ui.button_width(&name).min(220.0);
                    if off + w > r.w {
                        break;
                    }
                    if act::button(ui, "select", ui.at(r, off, w, y - 4.0, 26.0), &name, ButtonKind::Normal) {
                        go_rel = Some(rel.clone());
                    }
                    off += w + 6.0;
                }
                y += 32.0;
            }
            ui.state.floats.insert(id("algo-about-height"), y - r.y + 8.0);
            y - r.y + 8.0
        });
        if let Some(g) = go_rel {
            let _ = self.select(&g);
        }
    }
}

/// A step's note starts with a capital where it stands as a sentence.
fn capital(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

pub(super) fn size_of(x: &Entry, i: &Input) -> usize {
    match x.shape {
        Shape::Nums => i.nums.len(),
        Shape::Text => i.text.chars().count(),
        Shape::Graph => i.graph.n,
        Shape::Points => i.pts.len(),
        Shape::Matrix => i.mat.r,
        Shape::Params => i.k.max(i.nums.len()),
    }
}

fn fmt_num(v: f64) -> String {
    if v.abs() >= 1e5 || (v != 0.0 && v.abs() < 1e-3) {
        let e = v.abs().log10().floor();
        format!("{:.3} \\times 10^{{{}}}", v / 10f64.powf(e), e as i64)
    } else if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        format!("{v:.3}")
    }
}

/// "n log n" → "n \log n" for the typesetter.
fn tex_of(time: &str) -> String {
    time.replace("log^2", "\\log^2").replace("log ", "\\log ").replace("sqrt ", "\\sqrt ").replace("α", "\\alpha")
}

impl View for Algorithms {
    fn name(&self) -> &'static str {
        mark("Algorithms")
    }
    fn group(&self) -> &'static str {
        mark("Learn")
    }
    fn section(&self) -> Section {
        Section::Learn
    }
    fn hint(&self) -> &'static str {
        "Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D"
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.scaling_job.is_some()
    }
    fn reset(&mut self) {}
    fn context(&self, _ctx: &Ctx) -> String {
        let r = crate::algos::registry();
        let x = r.get(&self.sel);
        let run = self.run.as_ref().map(|r| format!("; run: {} steps kept ({} more counted), counters {}, output {}", r.steps.len(), r.dropped, r.counters.to_json().to_compact(), r.out.as_ref().map(|j| j.to_compact().chars().take(300).collect::<String>()).unwrap_or_else(|e| e.clone()))).unwrap_or_default();
        format!(
            "Algorithms view: {} of {} algorithms implemented. Selected: {}{}; tab {}; step {}{}.",
            r.implemented(),
            r.entries.len(),
            x.map(|x| format!("{} ({}, {}, O({}))", x.name, x.family, x.problem, x.time)).unwrap_or_default(),
            x.map(|x| format!(" — {}", x.about[0])).unwrap_or_default(),
            TAB_KEYS[self.tab],
            self.step_index(),
            run
        )
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let r = crate::algos::registry();
        let x = r.get(&self.sel);
        let step = self.run.as_ref().and_then(|run| run.steps.get(self.step_index())).map(|s| obj! { "index" => self.step_index(), "note" => s.note.as_str(), "frame" => s.frame.to_json(), "counters" => s.at.to_json() }).unwrap_or(Json::Null);
        obj! {
            "selected" => x.map(Entry::to_json).unwrap_or(Json::Null),
            "tab" => TAB_KEYS[self.tab],
            "input" => self.input.as_ref().map(|i| i.1.to_json()).unwrap_or(Json::Null),
            "run" => self.run.as_ref().map(|r| r.to_json(false)).unwrap_or(Json::Null),
            "step" => step,
            "scaling" => self.scaling.as_ref().map(|(_, p)| Json::Array(p.iter().map(|&(n, c)| Json::Array(vec![n.into(), c.into()])).collect())).unwrap_or(Json::Null),
            "race" => self.race.as_ref().map(|(_, runs)| Json::Array(runs.iter().map(|r| obj! { "id" => r.id.as_str(), "total" => r.counters.total(), "ok" => r.out.is_ok() }).collect())).unwrap_or(Json::Null),
            "families" => crate::algos::table_json(&r),
            "implemented" => r.implemented(),
            "total" => r.entries.len(),
            "recorded" => self.recorded.clone().map(Json::from).unwrap_or(Json::Null),
            "user_folder" => crate::algos::user_dir().display().to_string(),
        }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "selected (the registry entry), tab, input, run {ok, output, counters, steps}, step {index, note, frame, counters}, scaling [[n, operations]], race [{id, total}], families [{family, implemented, listed}], implemented, total, recorded, user_folder.");
        vec![
            A::new("select", "Choose an algorithm", "Show an algorithm by id, name or alias (bubble-sort, Dijkstra, KMP, SHA-256…).").str("id", "Algorithm id, name or alias.").req().returns("data", d.clone()),
            A::new("search", "Search the algorithms", "List the algorithms whose names, family, problem or description contain every word of the query, optionally in one family.").str("query", "Words to find (empty lists all).").choice("family", "Only this family.", &FAMILIES).num("limit", "At most this many (default 50).").read_only().returns("data", t("object", "count, implemented, total, algorithms [{id, name, family, problem, time, implementation}], errors (broken user files).")),
            A::new("family", "Filter by family", "Show only one family in the list (empty: all).").choice("family", "Family.", &FAMILIES).returns("data", d.clone()),
            A::new("input", "Set the input", "Set the selected algorithm's input: a generator (random, sorted, reversed, few unique, nearly sorted, adversarial) with a size and seed, a typed line (numbers; text | pattern; edges 0-1:4, 1-2:3; points 1,2; 3,4; matrix rows 4 1; 1 3), or an input object {nums, text, pattern, words, graph {n, edges [[u, v, w]], directed}, points, labels, matrix, rhs, target, k, params}.").choice("generator", "Input generator.", &GENS).num("size", "Items (1–100000).").num("seed", "Random seed.").str("typed", "A typed input line.").any("input", "An input object.").any("params", "Parameter values {name: number}.").returns("data", d.clone()),
            A::new("run", "Run the algorithm", "Run the selected algorithm (optionally another one by id) on the current input; the trace is kept for replay and the counters are returned.").str("id", "Algorithm (default: the selected one).").bool("play", "Animate the steps (default true).").bool("trace", "Return every kept step (frames and counters), not just the summary.").returns("data", d.clone()),
            A::new("step", "Go to a step", "Move the replay to a step of the trace (0 = the first; negative counts from the end).").num("to", "Step index.").req().returns("data", d.clone()),
            A::new("race", "Race the algorithms", "Run every implemented algorithm of the same problem on the same input and rank them by counted operations.").returns("data", t("object", "problem, ranking [{id, ok, total, counters, ms}].")),
            A::new("scaling", "Measure the growth", "Run on generated inputs of growing size and fit c·f(n) to the operation counts (f from the stated time complexity).").str("id", "Algorithm (default: the selected one).").choice("generator", "Input generator.", &GENS).read_only().returns("data", t("object", "time, points [[n, operations]], constant, r2.")),
            A::new("tab", "Switch tab", "Show a tab of the view.").choice("tab", "run, race, math, 3d or about.", &TAB_KEYS).req().returns("data", d.clone()),
            A::new("describe", "Describe the algorithm", "The registry entry: names, family, problem, three levels of description, complexity, parameters, input, references, related algorithms, implementation.").str("id", "Algorithm (default: the selected one).").num("level", "Description level shown (0 plain, 1 how it works, 2 expert).").read_only().returns("data", t("object", "the entry (id, name, aliases, family, problem, about [3], time, worst, space, params, input, kind, refs, related, equation, implementation, source).")),
            A::new("add", "Add an algorithm", "Add an algorithm as data to <settings>/algorithms/user.json: {id, name, family, problem, input, kind, time, space, about [plain, how, expert], refs, dsl (a step-language program over the array a), example {input, output}}. The program is parsed and its example checked before saving.").any("entry", "The algorithm as a JSON object.").req().returns("data", d.clone()),
            A::new("record", "Record the run", "Save the current run's steps and counters as a recording (Recordings view: replay, export).").returns("data", d.clone()),
            A::new("table", "Count by family", "Implemented and listed algorithms per family.").read_only().returns("data", t("object", "families [{family, implemented, listed}], implemented, total.")),
            A::new("rooms", "List the 3-D rooms", "The walk-inside rooms of the connected 3-D world, one per data-structure kind, with algorithm counts and featured algorithms.").read_only().returns("data", t("array", "[{id, title, kind, algorithms, implemented, featured}].")),
            A::new("term", "Open a glossary term", "Show (or hide) the glossary card of a term the Math lesson links to.").str("id", "Glossary term id (empty closes the card).").returns("data", t("object", "the term: id, name, short, long, formula.")),
            A::new("page", "Page the list", "Move the algorithm list (registry entries, then the bulk catalogue) to a page.").num("to", "Page number from 0 (or use step).").num("step", "Pages to move: −1 previous, 1 next.").returns("data", t("object", "page, pages, shown.")),
            A::new("catalog", "Search the bulk catalogue", "Page through the algorithms imported from .algocat files (names, aliases, family, problem; token-prefix search over millions of entries).").str("query", "Words to find (empty lists all).").num("page", "Page number from 0.").num("per_page", "Entries per page (default 50, at most 500).").read_only().returns("data", t("object", "total, page, pages, per_page, catalogued, search_ms, algorithms [{id, name, family, problem, status}], files, errors.")),
            A::new("import", "Import a catalogue file", "Copy an .algocat file (one algorithm per line: id, name, aliases, family, problem, time, space, refs, description, optional step-language body; tab-separated) into <settings>/algorithms and reload.").path("path", "Path of the .algocat file.").req().returns("data", t("object", "message.")),
            super::eqflow::pane::action(),
            scene_spec("The 3-D room of the selected algorithm's data structure at the current step (array bars, graph nodes and edges, grid walls to walk between, string blocks, matrix, plane, tree, bits panel)."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action == "equations" {
            self.tab = 0;
            return Some(ctx.eq.act(&mut ctx.settings, args));
        }
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let r = match action {
            "select" => self.select(&s("id")?).map(|n| format!("Showing {}", n)).unwrap_or_else(|e| e),
            "search" => {
                self.query = s("query").unwrap_or_default();
                if let Some(f) = s("family") {
                    self.family = FAMILIES.iter().position(|&x| x == f).map(|k| k + 1).unwrap_or(0);
                }
                let reg = crate::algos::registry();
                let fam = s("family").unwrap_or_default();
                let lim = args.get("limit").and_then(Json::as_f64).unwrap_or(50.0) as usize;
                let j = crate::algos::list_json(&reg, &self.query, &fam, lim);
                return Some(j.to_compact());
            }
            "family" => {
                let f = s("family").unwrap_or_default();
                self.family = FAMILIES.iter().position(|&x| x == f).map(|k| k + 1).unwrap_or(0);
                format!("{} algorithms", self.filtered().len())
            }
            "input" => {
                let x = self.entry()?;
                self.set_input(&x, args).unwrap_or_else(|e| e)
            }
            "run" => {
                if let Some(id) = s("id") {
                    if let Err(e) = self.select(&id) {
                        return Some(e);
                    }
                }
                let x = self.entry()?;
                if !x.implemented() {
                    return Some(format!("{} is listed but not implemented yet", x.name));
                }
                self.run = None;
                self.ensure_run(&x);
                self.playing = args.get("play").and_then(Json::as_bool).unwrap_or(true);
                let run = self.run.as_ref().unwrap();
                if args.get("trace").and_then(Json::as_bool).unwrap_or(false) {
                    return Some(run.to_json(true).to_compact());
                }
                match &run.out {
                    Ok(o) => format!("{}: {} steps, {} operations; {}", x.name, (run.steps.len() + run.dropped), run.counters.total(), o.to_compact().chars().take(200).collect::<String>()),
                    Err(e) => trf("Stopped: {}", &[e]),
                }
            }
            "step" => {
                let x = self.entry()?;
                self.ensure_run(&x);
                let n = self.run.as_ref().map(|r| r.steps.len()).unwrap_or(0) as i64;
                let to = args.get("to").and_then(Json::as_f64)? as i64;
                let k = if to < 0 { (n + to).max(0) } else { to.min(n - 1).max(0) };
                self.cursor = k as f32;
                self.playing = false;
                let note = self.run.as_ref().and_then(|r| r.steps.get(k as usize)).map(|s| s.note.clone()).unwrap_or_default();
                format!("Step {}: {}", k, note)
            }
            "race" => {
                let x = self.entry()?;
                self.race = None;
                self.ensure_race(&x);
                self.tab = 1;
                self.cursor = 0.0;
                self.playing = true;
                let reg = crate::algos::registry();
                return Some(crate::algos::race_json(&reg, &x, &self.input.as_ref().unwrap().1).to_compact());
            }
            "scaling" => {
                let reg = crate::algos::registry();
                let x = match s("id") {
                    Some(id) => reg.get(&id).cloned(),
                    None => self.entry(),
                }?;
                if !x.implemented() {
                    return Some(format!("{} is listed but not implemented yet", x.name));
                }
                return Some(crate::algos::scaling_json(&x, &s("generator").unwrap_or_else(|| "random".into())).to_compact());
            }
            "tab" => {
                let t = s("tab")?;
                self.tab = TAB_KEYS.iter().position(|&k| k == t)?;
                tr_dyn(TABS[self.tab])
            }
            "describe" => {
                if let Some(l) = args.get("level").and_then(Json::as_f64) {
                    self.level = (l as usize).min(2);
                    self.tab = 4;
                }
                let reg = crate::algos::registry();
                let x = match s("id") {
                    Some(id) => reg.get(&id).cloned(),
                    None => self.entry(),
                }?;
                return Some(x.to_json().to_compact());
            }
            "add" => {
                let e = args.get("entry")?;
                match crate::algos::add_user(e) {
                    Ok(id) => {
                        let _ = self.select(&id);
                        format!("Added {}", id)
                    }
                    Err(e) => e,
                }
            }
            "record" => {
                let x = self.entry()?;
                self.record(&x)
            }
            "table" => {
                let reg = crate::algos::registry();
                return Some(obj! { "families" => crate::algos::table_json(&reg), "implemented" => reg.implemented(), "total" => reg.entries.len() }.to_compact());
            }
            "rooms" => return Some(crate::algos::rooms_json().to_compact()),
            "term" => {
                let id = s("id").unwrap_or_default();
                let Some(term) = crate::glossary::get(&id) else {
                    self.term = None;
                    return Some("closed".into());
                };
                self.tab = 2;
                self.term = Some((term.id, Rect::new(400.0, 300.0, 120.0, 26.0)));
                return Some(obj! { "id" => term.id, "name" => crate::glossary::name(term), "short" => tr_dyn(term.short), "long" => tr_dyn(term.long), "formula" => term.formula }.to_compact());
            }
            "page" => {
                let rows = 20usize;
                let total = self.filtered().len() + crate::algos::catalog().search(&self.cat_query(), 0, 0).0;
                let pages = total.div_ceil(rows).max(1);
                let cur = self.scroll / rows;
                let to = match (args.get("to").and_then(Json::as_f64), args.get("step").and_then(Json::as_f64)) {
                    (Some(p), _) => p.max(0.0) as usize,
                    (None, Some(d)) => (cur as i64 + d as i64).max(0) as usize,
                    _ => cur,
                }
                .min(pages - 1);
                self.scroll = to * rows;
                return Some(obj! { "page" => to, "pages" => pages, "shown" => total }.to_compact());
            }
            "catalog" => {
                let q = s("query").unwrap_or_default();
                let page = args.get("page").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as usize;
                let per = args.get("per_page").and_then(Json::as_f64).unwrap_or(50.0) as usize;
                return Some(crate::algos::catalog_json(&q, page, per).to_compact());
            }
            "import" => {
                let p = s("path")?;
                match crate::algos::import_catalog(std::path::Path::new(&p)) {
                    Ok(m) => m,
                    Err(e) => e,
                }
            }
            "scene" => {
                let x = self.entry()?;
                self.ensure_run(&x);
                if let Some(sc) = self.scene_now(&x, &modeldive_ui::Theme::for_frame(self.dark)) {
                    let key = format!("{}#{}", x.id, self.step_index());
                    self.stage.set(key, sc, 0.0);
                }
                return self.stage.op(args);
            }
            _ => return None,
        };
        Some(r)
    }
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        let x = self.entry()?;
        self.scene_now(&x, &modeldive_ui::Theme::for_frame(self.dark))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if self.synced_exp != Some(ctx.settings.experience) {
            self.synced_exp = Some(ctx.settings.experience);
            self.level = ctx.settings.experience.math_level();
        }
        self.apply_env();
        if self.scaling_job.is_some() {
            ui.wake_in(0.1);
        }
        let th = ui.theme.clone();
        self.dark = th.dark;
        let advanced = ctx.settings.is_advanced();
        let x = self.entry();
        let title = x.as_ref().map(|x| tr_dyn(&x.name)).unwrap_or_else(|| tr("Algorithms"));
        let sub = x.as_ref().map(|x| trf("a {} algorithm, {} steps for n items", &[&fam_word(&x.family), &ltr(pretty_big_o(&x.time))])).unwrap_or_default();
        let r = crate::components::header::header(ui, r, &tr("Algorithms"), &if sub.is_empty() { title.clone() } else { format!("{title}: {sub}") });
        // Simple mode shows the 3 essential tabs (Run · Math · About); Advanced shows all 5.
        let simple_idx: [usize; 3] = [0, 2, 4];
        let show_simple = !advanced && simple_idx.contains(&self.tab);
        let tabs_w = r.w.min(if show_simple { 290.0 } else { 460.0 });
        // One row: the search box, the family, the quick filters and, where they fit, the tabs.
        let all_lbl = tr("All");
        let ml_lbl = tr("ML & AI");
        let (aw, mw) = if advanced { (0.0, 0.0) } else { (crate::components::pill_width(ui, &all_lbl), crate::components::pill_width(ui, &ml_lbl)) };
        let quick = if advanced { 0.0 } else { aw + mw + 20.0 };
        let tabs_beside = r.w >= 150.0 + 140.0 + quick + tabs_w + 24.0;
        let free = r.w - quick - if tabs_beside { tabs_w + 16.0 } else { 0.0 };
        let sw = ((free - 8.0) * 0.55).clamp(110.0, 260.0);
        let fw = (free - 8.0 - sw).clamp(100.0, 230.0);
        let top = Rect::new(r.x, r.y, r.w, 30.0);
        if !advanced {
            // Quick beginner ML & AI filter so learners jump straight to the ML algorithms.
            let ml_fam_idx = FAMILIES.iter().position(|f| *f == "machine learning").map(|i| i + 1);
            let is_ml = ml_fam_idx.is_some_and(|idx| self.family == idx);
            let off = sw + fw + 20.0;
            if crate::components::small_pill(ui, ui.at(top, off, aw, top.y + 3.0, 24.0), &all_lbl, self.family == 0, None) {
                self.family = 0;
                self.scroll = 0;
            }
            if let Some(idx) = ml_fam_idx {
                if crate::components::small_pill(ui, ui.at(top, off + aw + 6.0, mw, top.y + 3.0, 24.0), &ml_lbl, is_ml, Some(&tr("Show machine learning & AI algorithms"))) {
                    self.family = idx;
                    self.scroll = 0;
                    if let Some(first_ml) = crate::algos::registry().entries.iter().find(|e| e.family == "machine learning" && e.implemented()) {
                        let _ = self.select(&first_ml.id);
                    }
                }
            }
        }
        let strip = Rect::new(r.x, r.y + 38.0, r.w, 36.0);
        self.draw_list(ui, ui.at(top, 0.0, sw, top.y, 30.0), ui.at(top, sw + 8.0, fw, top.y, 30.0), strip);
        let Some(x) = x else { return };
        let tabs: Vec<String> = if show_simple {
            simple_idx.iter().map(|&i| tr_dyn(TABS[i])).collect()
        } else {
            TABS.iter().map(|s| tr_dyn(s)).collect()
        };
        let tr_: Vec<&str> = tabs.iter().map(String::as_str).collect();
        let active = if show_simple {
            simple_idx.iter().position(|&i| i == self.tab).unwrap_or(0)
        } else {
            self.tab
        };
        // The tabs end the first row, or take a row of their own in a narrow window.
        let mut y = strip.bottom() + 8.0;
        let tabs_at = if tabs_beside {
            ui.at(top, r.w - tabs_w, tabs_w, top.y, 30.0)
        } else {
            y += 38.0;
            ui.at(r, 0.0, tabs_w, y - 38.0, 30.0)
        };
        if let Some(k) = act::tabs(ui, "tab", tabs_at, &tr_, active) {
            self.tab = if show_simple { simple_idx[k] } else { k };
        }
        // Picture | equations: in the row of the run's controls when it is wide, else beside the
        // tabs, else in a row of its own.
        let mut switch_here = false;
        if self.tab == 0 {
            let w = super::eqflow::pane::Pane::switch_width(ui);
            if r.w >= 640.0 + w {
                switch_here = true;
            } else if !tabs_beside && r.w - tabs_w - 10.0 >= w {
                ctx.eq.switch(ui, ui.at(r, tabs_w + 10.0, r.w - tabs_w - 10.0, y - 38.0, 30.0), &mut ctx.settings);
            } else {
                ctx.eq.switch(ui, Rect::new(r.x, y, r.w, 30.0), &mut ctx.settings);
                y += 36.0;
            }
        }
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(60.0));
        match self.tab {
            0 => self.draw_run(ui, ctx, &x, body, switch_here),
            1 => self.draw_race(ui, &x, body),
            2 => self.draw_math(ui, &x, body),
            3 => self.draw_3d(ui, ctx, &x, body),
            _ => self.draw_about(ui, &x, body),
        }
    }
}

/// The small moving sign of a family: the nearest picture of what its algorithms work on.
fn fam_sign(family: &str) -> Sign {
    match family {
        "sorting" | "selection" | "scheduling" | "online algorithms" | "operating systems" => Sign::Reads,
        "searching" | "strings" | "compression" | "coding theory" | "computational linguistics" | "automata and parsing" => Sign::Letters,
        "graphs" | "planning" | "networking" | "distributed" | "concurrency" | "game search" => Sign::States,
        "dynamic programming" | "databases" | "image processing" | "constraint solving" | "satisfiability" => Sign::Table,
        "divide and conquer" | "data structures" | "greedy" => Sign::Tree,
        "geometry" | "computer graphics" | "robotics" | "quantum" | "control" => Sign::Orbit,
        "numerical" | "optimisation" | "machine learning" | "approximation" | "computational finance" | "signal processing" => Sign::Curve,
        "bioinformatics" => Sign::Helix,
        "simulation" => Sign::Tube,
        "probability and statistics" | "streaming and sketching" | "number theory" | "cryptography" => Sign::Dots,
        _ => Sign::Chain,
    }
}

/// Distinct semantic accent color for each of the 44 algorithm families (tuned for Light & Dark).
fn algo_family_color(family: &str, fallback: Color, dark: bool) -> Color {
    match family {
        "sorting" | "selection" => {
            if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }
        }
        "searching" | "game search" => {
            if dark { Color::hex(0x38bdf8) } else { Color::hex(0x0284c7) }
        }
        "graphs" | "networking" | "distributed" => {
            if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }
        }
        "data structures" | "databases" => {
            if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) }
        }
        "strings" | "computational linguistics" | "automata and parsing" => {
            if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }
        }
        "dynamic programming" | "optimisation" | "greedy" | "divide and conquer" | "approximation" => {
            if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }
        }
        "geometry" | "computer graphics" | "image processing" => {
            if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }
        }
        "number theory" | "numerical" | "probability and statistics" | "computational finance" => {
            if dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) }
        }
        "signal processing" => {
            if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) }
        }
        "cryptography" | "coding theory" => {
            if dark { Color::hex(0xf87171) } else { Color::hex(0xdc2626) }
        }
        "compression" => {
            if dark { Color::hex(0xa5b4fc) } else { Color::hex(0x6366f1) }
        }
        "machine learning" | "planning" | "robotics" | "control" => {
            if dark { Color::hex(0x60a5fa) } else { Color::hex(0x1d4ed8) }
        }
        "bioinformatics" => {
            if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0f766e) }
        }
        "quantum" => {
            if dark { Color::hex(0xc084fc) } else { Color::hex(0x9333ea) }
        }
        "satisfiability" | "constraint solving" => {
            if dark { Color::hex(0xfb923c) } else { Color::hex(0xea580c) }
        }
        _ => fallback,
    }
}

/// Format complexity strings cleanly with universal Latin-1 superscripts (`n^2` → `n²`).
fn pretty_big_o(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let clean = trimmed.replace("^2", "²").replace("^3", "³");
    if clean.starts_with("O(") || clean.starts_with("Θ(") || clean.starts_with("Ω(") {
        clean
    } else {
        format!("O({clean})")
    }
}

/// UTF-8 safe binary-search ellipsis so card titles, descriptions and pills never clip mid-glyph.
fn ellipsize_to_width(ui: &mut Ui, s: &str, max_w: f32, size: f32, font: Font) -> String {
    if s.is_empty() || max_w <= 8.0 {
        return String::new();
    }
    if ui.text_width(s, size, font) <= max_w {
        return s.to_string();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let byte_end = if mid < chars.len() { chars[mid].0 } else { s.len() };
        let cand = format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'));
        if ui.text_width(&cand, size, font) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return "…".to_string();
    }
    let byte_end = if lo < chars.len() { chars[lo].0 } else { s.len() };
    format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'))
}
