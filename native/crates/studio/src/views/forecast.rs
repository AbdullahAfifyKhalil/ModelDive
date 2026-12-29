//! Forecast: run a time-series forecaster on a CSV (pick the time and target columns) or the
//! built-in example, with context length, horizon, number of samples and seed; the quantile fan
//! (median, 10–90 and 5–95 bands) over the history, the distribution of any step on hover, CSV
//! export; and Look inside: what the model read for the selected step (attention or the head's
//! patch contributions), the encoder's attention, Autoformer's trend / seasonal split and
//! Chronos' value-token probabilities.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::ts::{Arch, Forecast, Forecaster, Freq, Options, Stamp, Table};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{heat, loading, panel, stage};
use super::ts_draw::{fan, short, step_card, weights_strip, Fan};
use super::View;
use crate::glossary::{c, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, ModelKind};

/// A series to forecast: a table with the chosen columns.
#[derive(Clone)]
pub struct Series {
    pub label: String,
    pub path: Option<String>,
    pub table: Table,
    pub target: usize,
    pub time: Option<usize>,
}

impl Series {
    /// A deterministic example: hourly with daily and weekly cycles (720 steps), or monthly with
    /// a yearly cycle and trend (240 steps) for models trained on monthly data.
    pub fn example(monthly: bool) -> Series {
        let mut text = String::from("time,value\n");
        let mut s = 12345u64;
        let mut noise = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        if monthly {
            for i in 0..240 {
                let st = Stamp { year: 2004 + i / 12, month: (i % 12) as u32 + 1, day: 1, hour: 0, minute: 0 };
                let season = (i as f32 * std::f32::consts::TAU / 12.0).sin() * 18.0 + (i as f32 * std::f32::consts::TAU / 6.0).cos() * 6.0;
                text.push_str(&format!("{},{:.2}\n", st.text(false), 120.0 + i as f32 * 0.6 + season * (1.0 + i as f32 / 300.0) + noise() * 8.0));
            }
        } else {
            let start = Stamp::parse("2024-03-01 00:00").unwrap().minutes();
            for i in 0..720 {
                let st = Stamp::from_minutes(start + i * 60);
                let day = ((i % 24) as f32 * std::f32::consts::TAU / 24.0 - 1.9).sin() * 9.0;
                let week = if st.weekday() >= 5 { -5.0 } else { 0.0 };
                text.push_str(&format!("{},{:.2}\n", st.text(true), 40.0 + day + week + i as f32 * 0.01 + noise() * 2.5));
            }
        }
        let table = Table::parse(&text);
        Series { label: if monthly { tr("built-in example (synthetic, monthly)") } else { tr("built-in example (synthetic, hourly)") }, path: None, target: 1, time: Some(0), table }
    }

    pub fn load(path: &str) -> Result<Series, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let table = Table::parse(&text);
        if table.rows() < 8 {
            return Err(tr("The file has too few rows to forecast."));
        }
        let time = table.time_column();
        let target = std::env::var("MODELDIVE_TS_TARGET").ok().and_then(|n| table.find(&n)).or_else(|| (0..table.names.len()).rev().find(|&i| table.is_numeric(i))).ok_or_else(|| tr("No numeric column in the file."))?;
        let label = std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Series { label, path: Some(path.into()), table, target, time })
    }

    pub fn values(&self) -> Vec<f32> {
        self.table.numbers(self.target)
    }

    pub fn stamps(&self) -> Vec<Stamp> {
        self.time.map(|c| self.table.columns[c].iter().filter_map(|v| Stamp::parse(v)).collect()).unwrap_or_default()
    }

    pub fn freq(&self) -> Option<Freq> {
        Freq::infer(&self.stamps())
    }

    /// Target first, then the other numeric columns (multichannel models).
    pub fn targets(&self, channels: usize) -> Vec<usize> {
        let mut t = vec![self.target];
        if channels > 1 {
            t.extend((0..self.table.names.len()).filter(|&i| i != self.target && Some(i) != self.time && self.table.is_numeric(i)));
        }
        t
    }

    /// Cut the table to its first `n` rows (a back-test keeps the rest as truth).
    pub fn head(&self, n: usize) -> Series {
        let mut s = self.clone();
        for col in s.table.columns.iter_mut() {
            col.truncate(n);
        }
        s
    }

    /// The stamp label of history index `i` (or forecast step past the end).
    pub fn when(&self, i: usize) -> String {
        let st = self.stamps();
        let f = self.freq();
        match (st.last(), f) {
            (Some(_), _) if i < st.len() => st[i].text(!matches!(f, Some(Freq::Daily | Freq::Weekly | Freq::Monthly | Freq::Quarterly | Freq::Yearly))),
            (Some(l), Some(f)) => {
                let mut s = *l;
                for _ in st.len()..=i {
                    s = f.next(s);
                }
                s.text(!matches!(f, Freq::Daily | Freq::Weekly | Freq::Monthly | Freq::Quarterly | Freq::Yearly))
            }
            _ => format!("t = {i}"),
        }
    }
}

/// Run a forecast on a series with the given settings (shared with Live and Benchmark).
pub fn run(m: &Forecaster, s: &Series, horizon: usize, samples: usize, seed: u64, context: Option<usize>, on: &mut dyn FnMut(&modeldive_engine::ts::Progress) -> modeldive_engine::inspect::Flow) -> Result<Forecast, String> {
    let mut input = m.input_from_table(&s.table, &s.targets(m.channels()), s.time, horizon);
    if let Some(cx) = context {
        // A shorter context: drop older history (the models that need a fixed context keep theirs).
        let need = m.history_needed().max(cx);
        let n = input.channels[0].len();
        if n > need {
            for ch in input.channels.iter_mut() {
                ch.drain(..n - need);
            }
            if let Some(tf) = input.time_features.as_mut() {
                tf.drain(..(n - need).min(tf.len()));
            }
        }
    }
    let mut f = m.forecast_live(&input, &Options { horizon, samples, seed, context, channel: 0 }, on).map_err(|e| e.to_string())?;
    // Indices back into the full series.
    let shift = s.table.rows() - input.channels[0].len();
    f.context_start += shift;
    for sp in f.spans.iter_mut() {
        sp.start += shift;
        sp.end += shift;
    }
    Ok(f)
}

enum Ev {
    Step(usize, Vec<Vec<f32>>),
    Done(Box<Forecast>),
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Inside {
    Read,
    Encoder,
    Decomposition,
    Tokens,
}

pub struct ForecastView {
    series: Option<Series>,
    horizon: usize,
    samples: usize,
    seed: u64,
    context: usize,
    stream: Option<Stream<Ev>>,
    partial: Option<(usize, Vec<Vec<f32>>)>,
    result: Option<Arc<Forecast>>,
    step: usize,
    inside: Inside,
    choosing: bool,
    saved: Option<String>,
    run_next: bool,
    error: Option<String>,
    /// Hold back the last `holdout` values as truth (back-test).
    holdout: bool,
}

impl Default for ForecastView {
    fn default() -> Self {
        ForecastView {
            series: None,
            horizon: std::env::var("MODELDIVE_TS_HORIZON").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            samples: std::env::var("MODELDIVE_TS_SAMPLES").ok().and_then(|v| v.parse().ok()).unwrap_or(100),
            seed: 0,
            context: 0,
            stream: None,
            partial: None,
            result: None,
            step: std::env::var("MODELDIVE_TS_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            inside: Inside::Read,
            choosing: false,
            saved: None,
            run_next: false,
            error: None,
            holdout: std::env::var("MODELDIVE_TS_HOLDOUT").is_ok(),
        }
    }
}

impl ForecastView {
    fn ensure_series(&mut self, m: &Forecaster) {
        if self.series.is_none() {
            self.series = Some(match std::env::var("MODELDIVE_FILE").ok().filter(|f| f.ends_with(".csv") || f.ends_with(".tsv") || f.ends_with(".txt")) {
                Some(f) => Series::load(&f).unwrap_or_else(|e| {
                    self.error = Some(e);
                    Series::example(matches!(m.arch, Arch::Tst | Arch::Informer | Arch::Autoformer))
                }),
                None => Series::example(matches!(m.arch, Arch::Tst | Arch::Informer | Arch::Autoformer)),
            });
        }
        if self.horizon == 0 {
            self.horizon = m.prediction_length().min(m.max_horizon());
        }
    }

    /// The series the model reads (minus the held-out tail) and the held-out truth.
    fn split(&self, m: &Forecaster) -> (Series, Vec<f32>) {
        let s = self.series.clone().unwrap();
        if self.holdout {
            let n = s.table.rows();
            let h = self.horizon.min(n.saturating_sub(m.history_needed().max(16)));
            let truth = s.values()[n - h..].to_vec();
            return (s.head(n - h), truth);
        }
        (s, Vec::new())
    }

    fn start(&mut self, m: Arc<Forecaster>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.partial = None;
        self.result = None;
        self.error = None;
        let (s, _) = self.split(&m);
        let (h, n, seed) = (self.horizon, self.samples, self.seed);
        let cx = (self.context > 0).then_some(self.context);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.05, tr("Forecasting"));
                    let r = run(&m, &s, h, n, seed, cx, &mut |pr| {
                        p.set((pr.step + 1) as f32 / pr.horizon.max(1) as f32, tr("Forecasting"));
                        if send(Ev::Step(pr.step, pr.partial.to_vec())) {
                            modeldive_engine::inspect::Flow::Continue
                        } else {
                            modeldive_engine::inspect::Flow::Stop
                        }
                    });
                    send(match r {
                        Ok(f) => Ev::Done(Box::new(f)),
                        Err(e) => Ev::Failed(e),
                    });
                },
                Ev::Failed,
            )
            .named(&tr("Forecast")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Step(t, p) => self.partial = Some((t, p)),
                Ev::Done(f) => {
                    self.step = self.step.min(f.horizon.saturating_sub(1));
                    self.result = Some(Arc::new(*f));
                    self.partial = None;
                }
                Ev::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    /// The forecast as CSV: step, time, mean, median and the 5/10/90/95 quantiles.
    fn csv(&self) -> Option<String> {
        let f = self.result.as_ref()?;
        let s = self.series.as_ref()?;
        let n = s.table.rows() - if self.holdout { f.horizon } else { 0 };
        let qs: Vec<Vec<f32>> = [0.05, 0.1, 0.5, 0.9, 0.95].iter().map(|q| f.quantiles(*q)).collect();
        let mut out = String::from("step,time,mean,q05,q10,median,q90,q95\n");
        for t in 0..f.horizon {
            let vals = f.step_values(t);
            let mean = if vals.is_empty() { f32::NAN } else { vals.iter().sum::<f32>() / vals.len() as f32 };
            out.push_str(&format!("{},{},{},{},{},{},{},{}\n", t + 1, s.when(n + t), mean, qs[0][t], qs[1][t], qs[2][t], qs[3][t], qs[4][t]));
        }
        Some(out)
    }

    fn save(&mut self, path: &str) -> Result<String, String> {
        let Some(c) = self.csv() else {
            return Err(tr("No forecast to export yet."));
        };
        std::fs::write(path, c).map_err(|e| trf("Could not write {}: {}", &[&path, &e]))?;
        self.saved = Some(path.to_string());
        Ok(format!("saved {path}"))
    }
}

impl View for ForecastView {
    fn name(&self) -> &'static str {
        mark("Forecast")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Forecast a time series from a CSV: a quantile fan over the history, each step's distribution, and what the model read")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::Forecaster
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        *self = ForecastView::default();
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("csv" | "tsv" | "json" | "jsonl" | "txt"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        match Series::load(path) {
            Ok(s) => {
                self.series = Some(s);
                self.result = None;
                self.run_next = true;
            }
            Err(e) => self.error = Some(e),
        }
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        if let Err(e) = self.save(path) {
            ctx.notify(modeldive_ui::NoticeKind::Error, e);
        }
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(f) = &target.file {
            if let Ok(s) = Series::load(f) {
                self.series = Some(s);
            }
        }
        self.run_next |= target.run;
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "series {label, rows, target, time, columns}, horizon, samples, seed, context, running, forecast {model, horizon, context_start, median [..], q05, q10, q90, q95 [..], point (bool), seconds, attention_note, step_attention (selected step) [..]}, saved.");
        vec![
            A::new("forecast", mark("Forecast the series"), "Forecast the loaded series (a CSV, or the built-in example) with the open time-series model. Samples paths for probabilistic models; quantiles 5/10/50/90/95.").path("file", "A CSV to load first (optional).").str("target", "Target column name (default: the last numeric column).").str("time", "Time column name (default: the first column of dates).").int("horizon", "Steps ahead (default: the model's prediction length).").int("samples", "Sample paths (1–1000).").int("seed", "Sampling seed.").int("context", "Use at most this many past steps (0 = the model's own).").bool("holdout", "Hold back the last `horizon` values and draw them as truth (a back-test).").returns("data", data.clone()),
            A::new("step", mark("Select a forecast step"), "Select the forecast step whose distribution and attention Look inside shows.").int("step", "Step, 1-based.").req().returns("data", data.clone()),
            A::new("export", mark("Export the forecast as CSV"), "Write step, time, mean, median and the 5/10/90/95 quantiles to a CSV file.").path("file", "Where to write it (.csv).").req().returns("data", data.clone()),
            A::new("read", mark("Read the forecast"), "The last forecast: quantiles per step and what the model read.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "forecast" => {
                if let Some(f) = args.get("file").and_then(Json::as_str) {
                    match Series::load(f) {
                        Ok(s) => self.series = Some(s),
                        Err(e) => return Some(e),
                    }
                }
                if let Some(s) = self.series.as_mut() {
                    if let Some(i) = args.get("target").and_then(Json::as_str).and_then(|n| s.table.find(n)) {
                        s.target = i;
                    }
                    if let Some(i) = args.get("time").and_then(Json::as_str).and_then(|n| s.table.find(n)) {
                        s.time = Some(i);
                    }
                }
                if let Some(v) = args.get("horizon").and_then(Json::as_i64) {
                    self.horizon = v.max(1) as usize;
                }
                if let Some(v) = args.get("samples").and_then(Json::as_i64) {
                    self.samples = v.clamp(1, 1000) as usize;
                }
                if let Some(v) = args.get("seed").and_then(Json::as_i64) {
                    self.seed = v.max(0) as u64;
                }
                if let Some(v) = args.get("context").and_then(Json::as_i64) {
                    self.context = v.max(0) as usize;
                }
                if let Some(v) = args.get("holdout").and_then(Json::as_bool) {
                    self.holdout = v;
                }
                self.run_next = true;
                Some("forecasting".into())
            }
            "step" => {
                self.step = args.get("step").and_then(Json::as_i64).unwrap_or(1).max(1) as usize - 1;
                Some(format!("step {}", self.step + 1))
            }
            "export" => {
                let f = args.get("file").and_then(Json::as_str)?.to_string();
                match self.save(&f) {
                    Ok(msg) => Some(msg),
                    Err(e) => Some(format!("error: {e}")),
                }
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = obj! { "horizon" => self.horizon as i64, "samples" => self.samples as i64, "seed" => self.seed as i64, "context" => self.context as i64, "running" => self.stream.is_some(), "holdout" => self.holdout, "saved" => self.saved.clone() };
        if let Some(s) = &self.series {
            j.insert("series", obj! { "label" => s.label.clone(), "rows" => s.table.rows() as i64, "target" => s.table.names.get(s.target).cloned().unwrap_or_default(), "time" => s.time.and_then(|t| s.table.names.get(t).cloned()), "columns" => Json::Array(s.table.names.iter().map(|n| Json::from(n.clone())).collect()) });
        }
        if let Some(f) = &self.result {
            let arr = |v: Vec<f32>| Json::Array(v.into_iter().map(|x| Json::from(x as f64)).collect());
            j.insert("forecast", obj! {
                "model" => f.arch.map(Arch::title).unwrap_or(""),
                "horizon" => f.horizon as i64,
                "context_start" => f.context_start as i64,
                "median" => arr(f.median()),
                "q05" => arr(f.quantiles(0.05)),
                "q10" => arr(f.quantiles(0.1)),
                "q90" => arr(f.quantiles(0.9)),
                "q95" => arr(f.quantiles(0.95)),
                "point" => f.point,
                "seconds" => f.seconds,
                "attention_note" => f.attention_note.clone(),
                "step_attention" => arr(f.step_attention.get(self.step).cloned().unwrap_or_default()),
            });
        }
        if let Some(e) = &self.error {
            j.insert("error", e.clone());
        }
        j
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Forecast view. Horizon {}, {} samples, seed {}. ", self.horizon, self.samples, self.seed);
        if let Some(se) = &self.series {
            s.push_str(&format!("Series: {} ({} rows, target column {:?}). ", se.label, se.table.rows(), se.table.names.get(se.target)));
        }
        if let Some(f) = &self.result {
            let m = f.median();
            s.push_str(&format!("Forecast median first/last: {:.4} / {:.4}; 80% band at the last step {:.4}–{:.4}. ", m.first().unwrap_or(&0.0), m.last().unwrap_or(&0.0), f.quantiles(0.1).last().unwrap_or(&0.0), f.quantiles(0.9).last().unwrap_or(&0.0)));
        }
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let Some(model) = loading(ui, r, m.forecaster(), &tr("Loading the forecaster")) else { return };
        self.ensure_series(&model);
        // Controls.
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Forecast")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let ew = ui.button_width(&tr("Export CSV…")) + 8.0;
        let (exp_r, field) = field.take_right(ew);
        let ow = ui.button_width(&tr("Open CSV…")) + 8.0;
        let (open_r, field) = field.take_left(ow);
        if ui.button(open_r.pad(0.0, 3.0, 8.0, 3.0), &tr("Open CSV…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        if ui.button_enabled(exp_r.pad(0.0, 3.0, 8.0, 3.0), &tr("Export CSV…"), ButtonKind::Normal, self.result.is_some()) {
            modeldive_ui::request_save("forecast.csv");
        }
        let series = self.series.clone().unwrap();
        let numeric: Vec<usize> = (0..series.table.names.len()).filter(|&i| series.table.is_numeric(i)).collect();
        let names: Vec<String> = numeric.iter().map(|&i| series.table.names[i].clone()).collect();
        // Five controls need room: under the buttons when the window is narrow.
        let (field, rest) = if field.w < 620.0 { rest.take_top(40.0) } else { (field, rest) };
        let cols = field.pad(4.0, 3.0, 4.0, 3.0).columns(5, 18.0);
        let chosen = numeric.iter().position(|&i| i == series.target).unwrap_or(0);
        if let Some(k) = ui.dropdown(id("ts-target"), cols[0], &names, chosen) {
            if let Some(s) = self.series.as_mut() {
                s.target = numeric[k];
                self.run_next = true;
            }
        }
        let mut tnames = vec![tr("no time column")];
        tnames.extend(series.table.names.iter().cloned());
        if let Some(k) = ui.dropdown(id("ts-time"), cols[1], &tnames, series.time.map(|t| t + 1).unwrap_or(0)) {
            if let Some(s) = self.series.as_mut() {
                s.time = k.checked_sub(1);
            }
        }
        let mh = model.max_horizon().max(1) as f32;
        let mut hv = self.horizon as f32;
        ui.label(Rect::new(cols[2].x, cols[2].y - 2.0, cols[2].w, 12.0), &trf("horizon {}", &[&self.horizon]), 9.0, Font::Mono, c(MUTED));
        if ui.slider(id("ts-h"), cols[2].pad(0.0, 10.0, 0.0, 0.0), &mut hv, 1.0, mh) {
            self.horizon = hv.round().max(1.0) as usize;
        }
        let mut sv = self.samples as f32;
        ui.label(Rect::new(cols[3].x, cols[3].y - 2.0, cols[3].w, 12.0), &trf("samples {}", &[&self.samples]), 9.0, Font::Mono, c(MUTED));
        if ui.slider(id("ts-n"), cols[3].pad(0.0, 10.0, 0.0, 0.0), &mut sv, 1.0, 500.0) {
            self.samples = sv.round().max(1.0) as usize;
        }
        let rows = series.table.rows() as f32;
        let mut cv = if self.context == 0 { rows } else { self.context as f32 };
        let cl = if self.context == 0 { tr("context: all") } else { trf("context {}", &[&self.context]) };
        ui.label(Rect::new(cols[4].x, cols[4].y - 2.0, cols[4].w, 12.0), &cl, 9.0, Font::Mono, c(MUTED));
        if ui.slider(id("ts-c"), cols[4].pad(0.0, 10.0, 0.0, 0.0), &mut cv, (model.history_needed().max(16) as f32).min(rows), rows) {
            self.context = if cv >= rows - 0.5 { 0 } else { cv.round() as usize };
        }
        let run_next = std::mem::take(&mut self.run_next);
        if self.stream.is_none() && (ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Forecast"), ButtonKind::Primary) || run_next || (self.result.is_none() && self.error.is_none() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) {
            self.start(model.clone());
        }
        ui.state.rtl = false;
        let f = self.result.clone();
        let items = [
            (mark("Model"), model.arch.title().to_string()),
            (mark("Series"), format!("{} · {}", series.label, series.table.names.get(series.target).cloned().unwrap_or_default())),
            (mark("Rows"), series.table.rows().to_string()),
            (mark("Frequency"), series.freq().map(|f| f.name()).unwrap_or_else(|| "—".into())),
            (mark("Context"), model.context_length().to_string()),
            (mark("Took"), f.as_ref().map(|f| format!("{:.0} ms", f.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● forecasting") } else if f.is_none() { mark("ready") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if let Some(e) = &self.error {
            ui.label(Rect::new(inner.x, inner.y, inner.w, 16.0), e, 11.0, Font::Regular, c(PINK));
        }
        let (s_used, truth) = self.split(&model);
        let hist = s_used.values();
        let from = hist.len().saturating_sub(model.context_length().max(self.horizon * 4).max(96).min(hist.len()) + 8);
        let (chart_r, below) = inner.pad(0.0, 18.0, 0.0, 0.0).take_top(inner.h * 0.52);
        // While streaming: a partial forecast from the sample paths so far.
        let partial_f = self.partial.as_ref().map(|(t, p)| Forecast { horizon: t + 1, samples: p.clone(), context_start: hist.len().saturating_sub(model.context_length()), ..Default::default() });
        let shown = f.as_deref().or(partial_f.as_ref());
        let weights = f.as_ref().and_then(|f| f.step_attention.get(self.step).cloned());
        let (_, hovered) = fan(ui, chart_r, &Fan { history: &hist, truth: &truth, forecast: shown, from, paths: if f.as_ref().is_some_and(|f| f.point) { 0 } else { 12 }, weights: weights.as_deref(), step: Some(self.step), arcs: true, ..Default::default() });
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        if let (Some(t), true) = (hovered, ui.input.pressed) {
            self.step = t;
        }
        let Some(f) = f else {
            if self.stream.is_none() {
                ui.label_center(below, &tr("press Forecast"), 12.0, Font::Mono, c(MUTED));
            }
            return;
        };
        let t = hovered.unwrap_or(self.step).min(f.horizon.saturating_sub(1));
        let (card_r, look_r) = below.pad(0.0, 8.0, 0.0, 0.0).take_left(below.w * 0.32);
        step_card(ui, card_r, &f, t, &s_used.when(hist.len() + t));
        // Look inside.
        let look_r = look_r.pad(8.0, 0.0, 0.0, 0.0);
        let mut tabs: Vec<(Inside, String)> = vec![(Inside::Read, tr("What it read")), (Inside::Encoder, tr("Encoder attention"))];
        if f.decomposition.is_some() {
            tabs.push((Inside::Decomposition, tr("Trend and season")));
        }
        if !f.token_probs.is_empty() {
            tabs.push((Inside::Tokens, tr("Value tokens")));
        }
        if !tabs.iter().any(|x| x.0 == self.inside) {
            self.inside = Inside::Read;
        }
        let (tab_r, body) = look_r.take_top(28.0);
        let labels: Vec<&str> = tabs.iter().map(|x| x.1.as_str()).collect();
        let cur = tabs.iter().position(|x| x.0 == self.inside).unwrap_or(0);
        if let Some(k) = ui.segmented(tab_r.pad(0.0, 0.0, 0.0, 4.0), &labels, cur) {
            self.inside = tabs[k].0;
        }
        match self.inside {
            Inside::Read => {
                let a = panel(ui, body, &trf("LOOK INSIDE · step {} · {}", &[&(t + 1), &f.attention_note]));
                if let Some(w) = f.step_attention.get(t) {
                    weights_strip(ui, a, &hist, &f, w, PINK);
                } else {
                    ui.label(a, &tr("This model gives no per-step weights."), 10.0, Font::Mono, c(MUTED));
                }
            }
            Inside::Encoder => {
                let n = f.spans.len();
                let a = panel(ui, body, &trf("ENCODER · self-attention between the {} context pieces (last layer, mean of heads)", &[&n]));
                if n > 0 && f.encoder_attention.len() == n * n {
                    let side = a.w.min(a.h);
                    ui.canvas.draw_image(&heat(&f.encoder_attention, c(BLUE), 0.6), n, n, Rect::new(a.x, a.y, side, side), false);
                    ui.label(Rect::new(a.x + side + 10.0, a.y, a.w - side - 10.0, 40.0), &tr("rows: each piece of the context; columns: the pieces it reads"), 9.5, Font::Mono, c(MUTED));
                } else {
                    ui.label(a, &tr("Auto-correlation replaces attention here: see What it read."), 10.0, Font::Mono, c(MUTED));
                }
            }
            Inside::Decomposition => {
                let d = f.decomposition.as_ref().unwrap();
                let a = panel(ui, body, &tr("AUTOFORMER · trend (moving average) and season, in the context and in the forecast centre"));
                let rows = a.rows(2, 6.0);
                let ctx_len = d.context_trend.len();
                let all_t: Vec<f32> = d.context_trend.iter().chain(&d.forecast_trend).copied().collect();
                let all_s: Vec<f32> = d.context_seasonal.iter().chain(&d.forecast_seasonal).copied().collect();
                for (k, (vals, col, name)) in [(&all_t, GOLD, tr("trend")), (&all_s, TEAL, tr("season"))].into_iter().enumerate() {
                    let rr = rows[k];
                    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let x = |i: usize| rr.x + i as f32 / (vals.len().max(2) - 1) as f32 * rr.w;
                    let y = |v: f32| rr.bottom() - (v - lo) / (hi - lo).max(1e-9) * rr.h;
                    let p: Vec<(f32, f32)> = vals.iter().enumerate().map(|(i, v)| (x(i), y(*v))).collect();
                    ui.canvas.polyline(&p[..ctx_len.min(p.len())], 1.4, c(col));
                    if p.len() > ctx_len {
                        ui.canvas.polyline(&p[ctx_len.saturating_sub(1)..], 2.0, c(ORANGE));
                    }
                    ui.label(Rect::new(rr.x, rr.y, 200.0, 14.0), &name, 9.5, Font::Mono, c(col));
                }
            }
            Inside::Tokens => {
                let a = panel(ui, body, &trf("CHRONOS · the next value token at step {} (sample 0; before top-k)", &[&(t + 1)]));
                if let Some(top) = f.token_probs.get(t) {
                    let mx = top.first().map(|x| x.1).unwrap_or(1.0).max(1e-9);
                    let rh = (a.h / top.len().max(1) as f32).min(22.0);
                    for (i, (tok, p, v)) in top.iter().enumerate() {
                        let y = a.y + i as f32 * rh;
                        ui.label(Rect::new(a.x, y, 150.0, rh), &format!("#{tok} ≈ {}", short(*v)), 10.0, Font::Mono, c(INK));
                        let w = (a.w - 230.0).max(10.0) * p / mx;
                        ui.canvas.fill_rect(Rect::new(a.x + 155.0, y + 3.0, w, rh - 6.0), c(GOLD).with_alpha(0.7));
                        ui.label(Rect::new(a.x + 160.0 + w, y, 70.0, rh), &format!("{:.1}%", p * 100.0), 10.0, Font::Mono, c(MUTED));
                    }
                }
                ui.label(Rect::new(a.x, a.bottom() - 14.0, a.w, 14.0), &trf("context: {} value tokens, scale {}", &[&f.context_tokens.len(), &short(f.scale)]), 9.0, Font::Mono, c(MUTED));
            }
        }
        if let Some(sv) = &self.saved {
            ui.label(Rect::new(card_r.x, card_r.bottom() - 14.0, card_r.w, 14.0), &trf("saved {}", &[sv]), 9.0, Font::Mono, c(MUTED));
        }
    }
}
