//! Paper mode: a methods-and-results section made from the recorded runs. The same setup measured
//! more than once becomes one line with its mean, spread and 95% interval; two models measured on
//! the same thing are compared; and what a careful reader would find missing is named, with the
//! page that would fill it. Every number is a recorded one.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative5::depth_parts::model_name;
use super::{header, ActionSpec, Section, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::{act, pill_width, small_pill};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::results::Record;
use crate::Ctx;

/// How each kind of run was made, in the words of a methods section.
fn method(kind: &str) -> &'static str {
    match kind {
        "probe" => "Linear probes: L2-regularised logistic regression (λ = 1, standardised features) on the hidden state of every layer, scored by stratified 5-fold held-out accuracy with a 95% Wilson interval; a probe on shuffled labels is the control; the best layer is tested with an exact one-sided binomial test against chance and a permutation test (99 label shuffles, each scored by its best layer, p = (1 + b)/(1 + 99)).",
        "memorisation" => "Memorisation: perplexity, Min-20% token log-probability and the lowercase ratio for each text and a word-shuffled control, then greedy extraction of the rest of each text from its beginning; a text is called memorised when at least half of the continuation is reproduced exactly.",
        "privacy" => "Privacy: greedy continuations of prompts that invite personal data, searched for e-mail, phone, card (Luhn-checked), key and IP shapes.",
        "secrets" => "Exposure of details: the likelihood of each real detail is ranked among random details of the same shape.",
        "benchmark" => "Benchmarks: multiple-choice questions scored by the log-likelihood of each answer under the model, no few-shot examples unless stated in the run's title.",
        "perplexity" => "Perplexity: exp of the mean next-token negative log-likelihood over the text, in windows of the model's context length.",
        "learning" => "Learning from one sentence: gradient steps on the sentence, the loss measured before and after on it and on a related one, the weights then restored.",
        "generation" => "Generation speed: tokens per second measured on this computer over a finished generation, prompt processing reported separately.",
        "profile" => "Profile: prompt and writing speed over a timed run on this computer.",
        "train" => "Training: the loss on the training and held-out data at the end of the run named in the title.",
        "eval" => "Evaluation: the run's metric over the dataset named in its title.",
        "investigation" => "Guided investigations: measurements of several kinds, each finding weighed from 1 to 3 for one of the possible answers; the confidence follows from the lead of the first answer.",
        _ => "Measured by ModelDive; see the run's title and metrics.",
    }
}

/// A number as a paper prints it.
fn num(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        format!("{v}")
    } else if v.abs() >= 1000.0 {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else if v.abs() >= 0.001 {
        format!("{v:.4}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.2e}")
    }
}

fn tex_escape(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => format!("\\{c}"),
            '~' => "\\textasciitilde{}".into(),
            '^' => "\\textasciicircum{}".into(),
            '\\' => "\\textbackslash{}".into(),
            '±' => "$\\pm$".into(),
            'λ' => "$\\lambda$".into(),
            _ => c.to_string(),
        })
        .collect()
}

/// The two-sided 95% point of Student's t (Cornish and Fisher's expansion; the table's values up to 3).
fn t95(df: f64) -> f64 {
    if df < 1.5 {
        return 12.706;
    }
    if df < 2.5 {
        return 4.303;
    }
    if df < 3.5 {
        return 3.182;
    }
    let z = 1.959_963_985f64;
    let (z3, z5, z7) = (z.powi(3), z.powi(5), z.powi(7));
    z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df) + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * df.powi(3))
}

/// Repeats of one number.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Summary {
    n: usize,
    mean: f64,
    /// Sample standard deviation; 0 for a single run.
    sd: f64,
}

impl Summary {
    fn of(v: &[f64]) -> Option<Summary> {
        if v.is_empty() {
            return None;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = if v.len() > 1 { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 };
        Some(Summary { n: v.len(), mean, sd })
    }
    /// Half the width of the 95% interval of the mean.
    fn half(&self) -> Option<f64> {
        (self.n > 1).then(|| t95((self.n - 1) as f64) * self.sd / (self.n as f64).sqrt())
    }
    fn show(&self) -> String {
        match self.half() {
            // The same number every time: nothing varied, so there is no spread to state.
            Some(h) if h > 1e-9 * self.mean.abs() => format!("{} ± {}", num(self.mean), num(h)),
            _ => num(self.mean),
        }
    }
}

/// Welch's difference of two means with its 95% interval; none without repeats on both sides.
fn difference(a: Summary, b: Summary) -> Option<(f64, f64)> {
    if a.n < 2 || b.n < 2 {
        return None;
    }
    let (va, vb) = (a.sd * a.sd / a.n as f64, b.sd * b.sd / b.n as f64);
    if va + vb == 0.0 {
        return Some((a.mean - b.mean, 0.0));
    }
    let df = (va + vb).powi(2) / (va * va / (a.n - 1) as f64 + vb * vb / (b.n - 1) as f64);
    Some((a.mean - b.mean, t95(df) * (va + vb).sqrt()))
}

/// One setup: a title measured on a model, with every repeat.
#[derive(Clone, Debug)]
struct Row {
    title: String,
    model: String,
    when: String,
    cells: Vec<Option<Summary>>,
    runs: usize,
}

#[derive(Clone, Debug)]
struct Table {
    kind: String,
    columns: Vec<String>,
    rows: Vec<Row>,
    runs: usize,
}

/// Something a careful reader would miss, and the page that gives it.
#[derive(Clone, Debug, PartialEq)]
struct Gap {
    text: String,
    page: Option<&'static str>,
}

#[derive(Clone, Debug, Default)]
struct Paper {
    model: String,
    tables: Vec<Table>,
    statistics: Vec<String>,
    gaps: Vec<Gap>,
}

/// Records that are not measurements.
const NOT_RESULTS: [&str; 1] = ["recording"];

impl Paper {
    /// `left_out`: kinds not wanted. At most the newest 12 setups of a kind.
    fn build(model: &str, records: &[Record], left_out: &[String]) -> Paper {
        let mut kinds: Vec<(&str, Vec<&Record>)> = Vec::new();
        for r in records.iter().filter(|r| (model.is_empty() || r.model == model) && !NOT_RESULTS.contains(&r.kind.as_str()) && !left_out.contains(&r.kind)) {
            match kinds.iter_mut().find(|(k, _)| *k == r.kind) {
                Some((_, v)) => v.push(r),
                None => kinds.push((&r.kind, vec![r])),
            }
        }
        let mut p = Paper { model: model.into(), ..Default::default() };
        for (kind, runs) in &kinds {
            let mut columns: Vec<String> = Vec::new();
            for (k, _) in runs.iter().flat_map(|r| &r.metrics) {
                if !columns.contains(k) {
                    columns.push(k.clone());
                }
            }
            columns.truncate(6);
            let mut setups: Vec<(&str, &str, Vec<&Record>)> = Vec::new();
            for r in runs {
                match setups.iter_mut().find(|s| s.0 == r.title && s.1 == r.model) {
                    Some(s) => s.2.push(r),
                    None => setups.push((&r.title, &r.model, vec![r])),
                }
            }
            let skip = setups.len().saturating_sub(12);
            let rows: Vec<Row> = setups
                .into_iter()
                .skip(skip)
                .map(|(title, model, v)| Row {
                    title: title.into(),
                    model: model.into(),
                    when: v.last().map_or(String::new(), |r| r.when.clone()),
                    cells: columns.iter().map(|c| Summary::of(&v.iter().filter_map(|r| r.metric(c)).collect::<Vec<_>>())).collect(),
                    runs: v.len(),
                })
                .collect();
            p.tables.push(Table { kind: kind.to_string(), columns, runs: rows.iter().map(|r| r.runs).sum(), rows });
        }
        for r in kinds.iter().filter(|(k, _)| *k == "probe").flat_map(|(_, v)| v) {
            if let Some(row) = super::math::ProbeRow::from_record(r) {
                p.statistics.push(row.sentence());
            }
        }
        p.compare();
        p.find_gaps(&kinds);
        p
    }
    /// The same thing measured on two models: the difference of the first number, with an interval
    /// when both were repeated.
    fn compare(&mut self) {
        for t in &self.tables {
            for (i, a) in t.rows.iter().enumerate() {
                for b in t.rows[i + 1..].iter().filter(|b| b.title == a.title && b.model != a.model) {
                    let Some(k) = (0..t.columns.len()).find(|k| a.cells[*k].is_some() && b.cells[*k].is_some()) else { continue };
                    let (Some(x), Some(y)) = (a.cells[k], b.cells[k]) else { continue };
                    let base = format!("{}, {}: {} against {} differ by {}", t.kind, a.title, a.model, b.model, num(x.mean - y.mean));
                    self.statistics.push(match difference(x, y) {
                        Some((d, h)) => format!("{base} in {} (95% interval {} to {}, Welch), {}", t.columns[k], num(d - h), num(d + h), if d.abs() > h { "more than the runs vary" } else { "no more than the runs vary" }),
                        None => format!("{base} in {} (no interval: at least one side was run once)", t.columns[k]),
                    });
                }
            }
        }
    }
    fn find_gaps(&mut self, kinds: &[(&str, Vec<&Record>)]) {
        let has = |k: &str| kinds.iter().any(|(x, _)| *x == k);
        let mut add = |text: String, page| self.gaps.push(Gap { text, page });
        let single: usize = self.tables.iter().filter(|t| !matches!(t.kind.as_str(), "probe" | "investigation")).flat_map(|t| &t.rows).filter(|r| r.runs == 1).count();
        if single > 0 {
            add(trf("Run only once, so without a spread: {} of the lines below. Run them again.", &[&single]), None);
        }
        if !has("benchmark") && !has("eval") {
            add(tr("No benchmark or evaluation: nothing here says how good the answers are."), Some("Benchmark"));
        }
        if !has("perplexity") {
            add(tr("No perplexity: how well the model predicts ordinary text is not stated."), Some("Perplexity"));
        }
        if !has("generation") && !has("profile") {
            add(tr("No speed was measured on this computer."), Some("Generate"));
        }
        if kinds.iter().filter(|(k, _)| *k == "probe").flat_map(|(_, v)| v).any(|r| r.metric("permutation p").is_none()) {
            add(tr("A probe was run without its permutation test."), Some("Probes"));
        }
        let mut models: Vec<&str> = kinds.iter().flat_map(|(_, v)| v.iter().map(|r| r.model.as_str())).collect();
        models.sort_unstable();
        models.dedup();
        if models.len() < 2 {
            add(tr("Only one model: without another beside it, a reader cannot tell a high number from a low one."), None);
        }
    }
    fn runs(&self) -> usize {
        self.tables.iter().map(|t| t.runs).sum()
    }
    fn subject(&self) -> String {
        if self.model.is_empty() { "the models on this computer".into() } else { self.model.clone() }
    }
    fn many(&self) -> bool {
        self.model.is_empty()
    }
    /// The cells of a table as text: heading first.
    fn grid(&self, t: &Table) -> Vec<Vec<String>> {
        let mut head = vec!["run".to_string()];
        if self.many() {
            head.push("model".into());
        }
        head.extend(["when".to_string(), "n".to_string()]);
        head.extend(t.columns.iter().map(|c| c.replace('_', " ")));
        let mut out = vec![head];
        for r in &t.rows {
            let mut line = vec![r.title.clone()];
            if self.many() {
                line.push(r.model.clone());
            }
            line.extend([r.when.clone(), r.runs.to_string()]);
            line.extend(r.cells.iter().map(|c| c.map_or_else(|| "not measured".into(), |s| s.show())));
            out.push(line);
        }
        out
    }
    /// Columns that hold words; the rest are numbers.
    fn words(&self) -> usize {
        if self.many() { 3 } else { 2 }
    }
    fn markdown(&self, today: &str) -> String {
        let mut s = format!("# Measurements of {}\n\n*Written on {today} from {} recorded runs. Every number below was measured on this computer. A value with ± is the mean of n runs and half its 95% interval (Student's t); without it, it was run once or came out the same every time.*\n\n## Methods\n\n", self.subject(), self.runs());
        for t in &self.tables {
            s += &format!("- **{}.** {}\n", t.kind, method(&t.kind));
        }
        s += "\n## Results\n";
        for (i, t) in self.tables.iter().enumerate() {
            s += &format!("\n**Table {}.** {} ({} runs).\n\n", i + 1, t.kind, t.runs);
            for (k, line) in self.grid(t).iter().enumerate() {
                s += &format!("| {} |\n", line.iter().map(|c| c.replace('|', "/")).collect::<Vec<_>>().join(" | "));
                if k == 0 {
                    s += &format!("|{}{}\n", "---|".repeat(self.words()), "---:|".repeat(line.len() - self.words()));
                }
            }
        }
        if !self.statistics.is_empty() {
            s += "\n## Statistics\n\n";
            for p in &self.statistics {
                s += &format!("- {p}.\n");
            }
        }
        s += "\n## Limitations\n\nOne computer. Probe accuracy shows that information can be read out by a linear map, not that the model uses it.\n";
        for g in &self.gaps {
            s += &format!("- {}\n", g.text);
        }
        s
    }
    fn latex(&self, today: &str) -> String {
        let mut s = format!("% Written on {today} from {} recorded runs.\n\\section{{Measurements of {}}}\n\\subsection{{Methods}}\nA value with $\\pm$ is the mean of $n$ runs and half its 95\\% interval (Student's $t$).\n\\begin{{itemize}}\n", self.runs(), tex_escape(&self.subject()));
        for t in &self.tables {
            s += &format!("  \\item \\textbf{{{}.}} {}\n", tex_escape(&t.kind), tex_escape(method(&t.kind)));
        }
        s += "\\end{itemize}\n\\subsection{Results}\n";
        for t in &self.tables {
            let grid = self.grid(t);
            s += &format!("\\begin{{table}}[h]\n\\centering\n\\caption{{{} ({} runs)}}\n\\begin{{tabular}}{{{}{}}}\n\\hline\n", tex_escape(&t.kind), t.runs, "l".repeat(self.words()), "r".repeat(grid[0].len() - self.words()));
            for (k, line) in grid.iter().enumerate() {
                s += &format!("{} \\\\\n", line.iter().map(|c| tex_escape(c)).collect::<Vec<_>>().join(" & "));
                if k == 0 {
                    s += "\\hline\n";
                }
            }
            s += "\\hline\n\\end{tabular}\n\\end{table}\n";
        }
        if !self.statistics.is_empty() {
            s += "\\subsection{Statistics}\n\\begin{itemize}\n";
            for p in &self.statistics {
                s += &format!("  \\item {}.\n", tex_escape(p));
            }
            s += "\\end{itemize}\n";
        }
        s += "\\subsection{Limitations}\nOne computer. Probe accuracy shows that information can be read out by a linear map, not that the model uses it.\n";
        if !self.gaps.is_empty() {
            s += "\\begin{itemize}\n";
            for g in &self.gaps {
                s += &format!("  \\item {}\n", tex_escape(&g.text));
            }
            s += "\\end{itemize}\n";
        }
        s
    }
}

#[derive(Default)]
pub struct PaperMode {
    paper: Option<Paper>,
    /// Every kind in the history of the chosen models, with its number of runs.
    kinds: Vec<(String, usize)>,
    left_out: Vec<String>,
    all_models: bool,
    read_at: Option<std::time::Instant>,
    read_for: (String, bool, Vec<String>),
    /// 0 the page, 1 Markdown, 2 LaTeX.
    tab: usize,
    latex: bool,
    saved: Option<String>,
}

const TABS: [&str; 3] = [mark("Page"), mark("Markdown"), mark("LaTeX")];

impl PaperMode {
    /// Read the history again every 3 s, so runs finished elsewhere join the draft.
    fn refresh(&mut self, ctx: &Ctx) {
        let model = if ctx.model.is_some() { model_name(ctx) } else { String::new() };
        let key = (model.clone(), self.all_models, self.left_out.clone());
        if self.paper.is_some() && self.read_for == key && self.read_at.is_some_and(|t| t.elapsed().as_secs_f64() < 3.0) {
            return;
        }
        let m = if self.all_models { String::new() } else { model };
        let all = crate::results::load("");
        self.kinds.clear();
        for r in all.iter().filter(|r| (m.is_empty() || r.model == m) && !NOT_RESULTS.contains(&r.kind.as_str())) {
            match self.kinds.iter_mut().find(|k| k.0 == r.kind) {
                Some(k) => k.1 += 1,
                None => self.kinds.push((r.kind.clone(), 1)),
            }
        }
        self.paper = Some(Paper::build(&m, &all, &self.left_out));
        self.read_at = Some(std::time::Instant::now());
        self.read_for = key;
    }
    fn text(&self) -> String {
        let today = crate::trust::today();
        self.paper.as_ref().map(|p| if self.latex { p.latex(&today) } else { p.markdown(&today) }).unwrap_or_default()
    }
    fn write(&mut self, path: &str) -> String {
        if path.ends_with(".tex") {
            self.latex = true;
        } else if path.ends_with(".md") {
            self.latex = false;
        }
        match std::fs::write(path, self.text()) {
            Ok(()) => {
                self.saved = Some(path.to_string());
                format!("saved {path}")
            }
            Err(e) => format!("could not write {path}: {e}"),
        }
    }
    fn toggle(&mut self, kind: &str) {
        match self.left_out.iter().position(|k| k == kind) {
            Some(i) => {
                self.left_out.remove(i);
            }
            None => self.left_out.push(kind.into()),
        }
    }
}

impl View for PaperMode {
    fn name(&self) -> &'static str {
        mark("Paper mode")
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn section(&self) -> Section {
        Section::Evaluate
    }
    fn hint(&self) -> &'static str {
        mark("A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        let m = self.write(path);
        ctx.notify(modeldive_ui::NoticeKind::Info, m);
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.paper {
            Some(p) => format!("Paper mode ({} runs, kinds {}):\n{}", p.runs(), p.tables.iter().map(|t| format!("{} ×{}", t.kind, t.runs)).collect::<Vec<_>>().join(", "), self.text()),
            None => "Paper mode: not built yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(p) = &self.paper else { return Json::Null };
        let rows = p.tables.iter().flat_map(|t| {
            t.rows.iter().flat_map(move |r| {
                t.columns.iter().zip(&r.cells).filter_map(move |(c, s)| s.map(|s| obj! { "kind" => t.kind.clone(), "run" => r.title.clone(), "model" => r.model.clone(), "metric" => c.clone(), "n" => s.n, "mean" => s.mean, "sd" => if s.n > 1 { Json::from(s.sd) } else { Json::Null }, "half_interval_95" => s.half() }))
            })
        });
        obj! {
            "model" => p.model.clone(), "runs" => p.runs(), "rows" => Json::Array(rows.collect()),
            "kinds" => Json::Array(self.kinds.iter().map(|(k, n)| obj! { "kind" => k.clone(), "runs" => *n, "included" => !self.left_out.contains(k) }).collect()),
            "statistics" => Json::Array(p.statistics.iter().map(|s| Json::from(s.as_str())).collect()),
            "gaps" => Json::Array(p.gaps.iter().map(|g| obj! { "gap" => g.text.clone(), "page_that_fills_it" => g.page }).collect()),
            "format" => if self.latex { "latex" } else { "markdown" }, "text" => self.text(), "saved" => self.saved.clone()
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        let data = object(&[("rows", array_of(ty("object", "kind, run, model, metric, n, mean, sd, half_interval_95"), "Every number of the tables.")), ("statistics", ty("array", "Probe tests and differences between models, in words.")), ("gaps", array_of(ty("object", "gap, page_that_fills_it"), "What a careful reader would miss.")), ("text", ty("string", "The section."))]);
        vec![
            ActionSpec::new("write", mark("Write the paper section"), "Write a methods-and-results section from the results history: one methods paragraph and one table per kind of run (the newest 12 setups, up to 6 metrics). Repeats of a setup become a mean with its 95% interval, the same thing measured on two models is compared, and what is missing is named. For the open model, or every model.").choice("format", "markdown or latex.", &["markdown", "latex"]).bool("all_models", "Every model in the history, not only the open one.").str("leave_out", "Kinds of run to leave out, separated by commas (benchmark, probe, perplexity…). Empty puts all back.").read_only().returns("data", data),
            ActionSpec::new("show", mark("Show the page or its source"), "Show the section as a page, as Markdown or as LaTeX.").choice("tab", "What to show.", &["page", "markdown", "latex"]).req(),
            ActionSpec::new("open", mark("Open the page that fills a gap"), "Open the page that would measure what is missing.").int("gap", "The number of the gap, from 1.").req(),
            ActionSpec::new("save", mark("Save the paper section"), "Write the section to a file (.md or .tex picks the format).").path("path", "Where to write it. Without it a save dialog opens."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if let Some(f) = args.get("format").and_then(Json::as_str) {
            self.latex = f.eq_ignore_ascii_case("latex");
        }
        if let Some(a) = args.get("all_models").and_then(Json::as_bool) {
            self.all_models = a;
        }
        if let Some(v) = args.get("leave_out").and_then(Json::as_str) {
            self.left_out = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        }
        self.read_at = None;
        self.refresh(ctx);
        match action {
            "write" => Some(self.text()),
            "show" => {
                let k = args.get("tab").and_then(Json::as_str)?;
                self.tab = ["page", "markdown", "latex"].iter().position(|t| *t == k)?;
                if self.tab > 0 {
                    self.latex = self.tab == 2;
                }
                Some(format!("showing {k}"))
            }
            "open" => {
                let i = args.get("gap").and_then(Json::as_i64)?;
                let g = self.paper.as_ref()?.gaps.get(usize::try_from(i - 1).ok()?)?;
                Some(match g.page {
                    Some(v) => {
                        ctx.open_in(v, crate::workspace::Target::new());
                        format!("opening {v}")
                    }
                    None => "no single page fills that gap".into(),
                })
            }
            "save" => Some(match args.get("path").and_then(Json::as_str) {
                Some(p) => self.write(p),
                None => {
                    modeldive_ui::request_save(if self.latex { "measurements.tex" } else { "measurements.md" });
                    "choose where to save".into()
                }
            }),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        let t = ui.theme.clone();
        let r = header(ui, r, &tr("Paper mode"), &tr("Methods and results, written from the runs recorded on this computer. Repeats become a mean with its interval, and what is missing is named."));
        let mut y = r.y;
        // Whose runs, what to show, save.
        let save = tr("Save…");
        let sw = ui.button_width(&save);
        let labels: Vec<String> = TABS.iter().map(|s| tr(s)).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let tw = labels.iter().map(|l| ui.text_width(l, 13.0, Font::Medium) + 28.0).sum::<f32>().min(r.w - sw - 10.0);
        if let Some(i) = act::tabs(ui, "show", ui.at(r, 0.0, tw, y, 30.0), &refs, self.tab) {
            self.tab = i;
            if i > 0 {
                self.latex = i == 2;
            }
        }
        if act::button(ui, "save", ui.at(r, r.w - sw, sw, y, 30.0), &save, ButtonKind::Primary) {
            modeldive_ui::request_save(if self.latex { "measurements.tex" } else { "measurements.md" });
        }
        y += 40.0;
        let mut x = 0.0;
        let mut pills: Vec<(String, bool, Option<String>)> = vec![(tr("Every model"), self.all_models || ctx.model.is_none(), None)];
        pills.extend(self.kinds.iter().map(|(k, n)| (format!("{} {}", tr_dyn(k), crate::lang::digits(&n.to_string())), !self.left_out.contains(k), Some(k.clone()))));
        for (label, on, kind) in pills {
            let w = pill_width(ui, &label).min(r.w);
            if x + w > r.w && x > 0.0 {
                x = 0.0;
                y += 32.0;
            }
            modeldive_ui::audit::bind("write");
            if small_pill(ui, ui.at(r, x, w, y, 26.0), &label, on, None) {
                match kind {
                    Some(k) => self.toggle(&k),
                    None => self.all_models = !self.all_models,
                }
                self.read_at = None;
            }
            x += w + 6.0;
        }
        y += 38.0;
        let Some(p) = self.paper.clone() else { return };
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        if p.tables.is_empty() {
            modeldive_ui::audit::bind("open");
            if crate::components::empty_button(ui, area, &tr("No recorded runs"), &tr("Run a benchmark, a probe, a perplexity or a guided investigation. Each one is kept here with its numbers."), &tr("Run the practice quiz")) {
                ctx.open_in("Benchmark", crate::workspace::Target::new());
            }
            return;
        }
        if self.tab > 0 {
            let text = self.text();
            // The source is Latin text: always left to right.
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            ui.scroll(id("paper-source"), area, |ui, a| {
                let mut y = a.y;
                for line in text.lines() {
                    let h = if line.is_empty() { 10.0 } else { ui.paragraph(Rect::new(a.x, y, a.w - 10.0, 18.0), line, 12.0, Font::Mono, t.ink2).max(18.0) };
                    y += h;
                }
                y - a.y + 20.0
            });
            ui.state.rtl = rtl;
            return;
        }
        ui.scroll(id("paper-page"), area, |ui, a| {
            // Clear of the scroll bar.
            let a = Rect::new(a.x + if ui.state.rtl { 14.0 } else { 0.0 }, a.y, a.w - 14.0, a.h);
            let mut y = a.y;
            y += gaps(ui, ctx, a, y, &p);
            // The paper itself is written in English, left to right.
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            y += page(ui, a, y, &p);
            ui.state.rtl = rtl;
            y - a.y + 20.0
        });
    }
}

/// What is missing, each with the page that gives it.
fn gaps(ui: &mut Ui, ctx: &mut Ctx, a: Rect, top: f32, p: &Paper) -> f32 {
    if p.gaps.is_empty() {
        return 0.0;
    }
    let t = ui.theme.clone();
    let mut y = top;
    ui.label(Rect::new(a.x, y, a.w, 20.0), &tr("What a careful reader would miss"), 14.0, Font::Bold, t.ink);
    y += 26.0;
    for g in &p.gaps {
        let label = g.page.map(tr_dyn).unwrap_or_default();
        let bw = if g.page.is_some() { ui.button_width(&label) } else { 0.0 };
        let h = ui.paragraph(ui.at(a, 0.0, a.w - bw - 12.0, y + 4.0, 18.0), &g.text, 12.5, Font::Regular, t.ink2).max(18.0);
        if let Some(v) = g.page {
            if act::button(ui, "open", ui.at(a, a.w - bw, bw, y, 26.0), &label, ButtonKind::Normal) {
                ctx.open_in(v, crate::workspace::Target::new());
            }
        }
        y += h.max(20.0) + 12.0;
    }
    y + 10.0 - top
}

/// The section as a page: methods, tables, statistics.
fn page(ui: &mut Ui, a: Rect, top: f32, p: &Paper) -> f32 {
    let t = ui.theme.clone();
    let mut y = top;
    y += ui.paragraph(Rect::new(a.x, y, a.w, 26.0), &format!("Measurements of {}", p.subject()), 19.0, Font::Bold, t.ink) + 8.0;
    y += ui.paragraph(Rect::new(a.x, y, a.w, 20.0), &format!("{} recorded runs. A value with ± is the mean of n runs and half its 95% interval.", p.runs()), 12.0, Font::Regular, t.muted) + 16.0;
    for (i, tb) in p.tables.iter().enumerate() {
        ui.label(Rect::new(a.x, y, a.w, 20.0), &format!("Table {}. {} ({} run{})", i + 1, tb.kind, tb.runs, if tb.runs == 1 { "" } else { "s" }), 14.0, Font::Bold, t.ink);
        y += 24.0;
        y += ui.paragraph(Rect::new(a.x, y, a.w.min(900.0), 20.0), method(&tb.kind), 12.0, Font::Regular, t.ink2) + 10.0;
        let grid = p.grid(tb);
        let words = p.words();
        // A narrow window shows each setup as lines instead of a squeezed table.
        let numbers = grid[0].len() - words;
        let num_w = ((a.w - 200.0 * (words as f32 - 0.4)) / numbers as f32).min(130.0);
        if num_w < 84.0 {
            for line in &grid[1..] {
                y += ui.paragraph(Rect::new(a.x, y, a.w, 18.0), &line[..words].join(", "), 12.5, Font::Medium, t.ink) + 3.0;
                let rest: Vec<String> = grid[0].iter().zip(line).skip(words).map(|(h, c)| format!("{h} {c}")).collect();
                y += ui.paragraph(Rect::new(a.x, y, a.w, 18.0), &rest.join(",  "), 12.0, Font::Regular, t.ink2) + 10.0;
            }
        } else {
            let first = a.w - num_w * numbers as f32;
            let word_w = |k: usize| if k == 0 { first * if words == 3 { 0.42 } else { 0.62 } } else { first * if words == 3 { 0.29 } else { 0.38 } };
            for (k, line) in grid.iter().enumerate() {
                let (font, ink) = if k == 0 { (Font::Bold, t.ink2) } else { (Font::Regular, t.ink) };
                let mut x = a.x;
                let mut h = 18.0f32;
                for (c, cell) in line.iter().enumerate() {
                    let w = if c < words { word_w(c) } else { num_w };
                    if c < words {
                        h = h.max(ui.paragraph(Rect::new(x, y + 4.0, w - 10.0, 18.0), cell, 12.0, font, ink));
                    } else {
                        let tw = ui.paragraph_height(w - 8.0, cell, 12.0, font);
                        if tw > 20.0 {
                            h = h.max(ui.paragraph(Rect::new(x + 8.0, y + 4.0, w - 8.0, 18.0), cell, 12.0, font, ink));
                        } else {
                            ui.label_right(Rect::new(x + 8.0, y + 4.0, w - 8.0, 18.0), cell, 12.0, font, ink);
                        }
                    }
                    x += w;
                }
                y += h + 9.0;
                ui.canvas.fill_rect(Rect::new(a.x, y - 1.0, a.w, 1.0), if k == 0 { t.border } else { t.grid });
            }
        }
        y += 22.0;
    }
    if !p.statistics.is_empty() {
        ui.label(Rect::new(a.x, y, a.w, 20.0), "Statistics", 14.0, Font::Bold, t.ink);
        y += 26.0;
        for s in &p.statistics {
            y += ui.paragraph(Rect::new(a.x, y, a.w.min(900.0), 18.0), &format!("{s}."), 12.5, Font::Regular, t.ink2) + 8.0;
        }
    }
    y - top
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_t_points_are_those_of_the_tables() {
        for (df, want) in [(1.0, 12.706), (2.0, 4.303), (3.0, 3.182), (4.0, 2.776), (5.0, 2.571), (10.0, 2.228), (30.0, 2.042), (120.0, 1.980)] {
            assert!((t95(df) - want).abs() < 0.02, "{df}: {} not {want}", t95(df));
        }
    }

    #[test]
    fn repeats_become_a_mean_with_an_interval() {
        // By hand: 0.60, 0.62, 0.64 has mean 0.62, SD 0.02, half interval 4.303 * 0.02 / sqrt(3).
        let s = Summary::of(&[0.60, 0.62, 0.64]).unwrap();
        assert!((s.mean - 0.62).abs() < 1e-12 && (s.sd - 0.02).abs() < 1e-12);
        assert!((s.half().unwrap() - 0.049_687).abs() < 1e-4);
        assert_eq!(Summary::of(&[0.1 + 0.2, 0.3, 0.3]).unwrap().show(), "0.3");
        // Welch by hand with equal spreads and sizes: df = 4, half = 2.776 * sqrt(2 * 0.0004 / 3).
        let (d, h) = difference(s, Summary { n: 3, mean: 0.50, sd: 0.02 }).unwrap();
        assert!((d - 0.12).abs() < 1e-12 && (h - 2.776 * (0.0008f64 / 3.0).sqrt()).abs() < 3e-4, "{d} {h}");
        assert_eq!(difference(s, Summary { n: 1, mean: 0.5, sd: 0.0 }), None);
    }

    #[test]
    fn tables_statistics_and_gaps() {
        let mut a = Record::new("probe", "m", "sentiment", vec![("best layer".into(), 9.0), ("held-out accuracy".into(), 1.0), ("interval low".into(), 0.89), ("interval high".into(), 1.0), ("control accuracy".into(), 0.5), ("examples".into(), 32.0), ("permutation p".into(), 0.01)]);
        a.when = "2026-11-25".into();
        let bench = |m: &str, v: f64| Record::new("benchmark", m, "MMLU 100", vec![("accuracy".into(), v)]);
        let all = [a, bench("m", 0.60), bench("m", 0.64), bench("other", 0.3), bench("other", 0.32)];
        let p = Paper::build("m", &all, &[]);
        assert_eq!(p.runs(), 3);
        let md = p.markdown("today");
        assert!(md.contains("| sentiment | 2026-11-25 | 1 | 9 | 1 | 0.89 | 1 | 0.5 | 32 |"), "{md}");
        assert!(md.contains("| 2 | 0.62 ± 0.2541 |"), "{md}");
        assert!(md.contains("binomial p < 0.001") && md.contains("permutation p 0.010"), "{md}");
        assert!(p.gaps.iter().any(|g| g.page == Some("Perplexity")) && !p.gaps.iter().any(|g| g.page == Some("Benchmark")));
        let tex = p.latex("today");
        assert!(tex.contains("\\begin{tabular}{llrrrrrrr}") && tex.contains("held-out accuracy"), "{tex}");
        assert!(!tex.contains(" % ") && tex.contains("95\\% CI"), "{tex}");
        // Every model: the two are compared, and a kind left out is gone.
        let p = Paper::build("", &all, &["probe".into()]);
        assert_eq!(p.tables.len(), 1);
        assert!(p.statistics[0].contains("m against other differ by 0.31") && p.statistics[0].contains("Welch"), "{:?}", p.statistics);
        for g in &p.gaps {
            assert!(g.page.is_none_or(|v| crate::views::meta().iter().any(|m| m.name == v)), "{g:?}");
        }
    }
}
