//! Cost & carbon: what running this model costs in time, energy, money and CO₂, from its size and
//! its measured speed. A day of use on this computer against a hosted price, the same model on
//! other machines and at other precisions, and what training it would take. The arithmetic is in
//! `analysis::cost`; every estimate says so and shows its inputs.

use std::sync::Arc;

use modeldive_analysis::cost::{self, Day, DayCost};
use modeldive_core::{obj, Json};
use modeldive_engine::model::{Controls, Record as Rec, Trace};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::super::creative5::depth_parts as parts;
use super::super::{ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::stagecraft;
use crate::components::table::{Column, Table, Value};
use crate::components::{act, segmented_strip};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::pro::deploy::{PRECISIONS, TARGETS};
use crate::util;
use crate::{Ctx, Engine};

const TABS: [&str; 4] = [mark("Every day"), mark("Other machines"), mark("Precisions"), mark("Training")];
const TAB_KEYS: [&str; 4] = ["day", "machines", "precisions", "training"];
/// Power under load (W) and peak arithmetic at 16 bits (TFLOP/s) of each machine class in
/// `TARGETS`, from vendor sheets of typical members.
const POWER: [(&str, f64, f64); 10] = [("phone", 5.0, 2.0), ("laptop16", 28.0, 0.5), ("mac16", 25.0, 4.0), ("mac64", 75.0, 14.0), ("mac192", 180.0, 28.0), ("gpu8", 115.0, 15.0), ("gpu24", 450.0, 82.0), ("gpu48", 300.0, 85.0), ("gpu80", 700.0, 990.0), ("server", 500.0, 6.0)];
/// The names of `PRECISIONS`, in its order.
const PRECISION_KEYS: [&str; 8] = [PRECISIONS[0].0, PRECISIONS[1].0, PRECISIONS[2].0, PRECISIONS[3].0, PRECISIONS[4].0, PRECISIONS[5].0, PRECISIONS[6].0, PRECISIONS[7].0];
/// Months drawn on the pay-back chart.
const MONTHS: usize = 36;

fn small(v: f64) -> String {
    let s = if v == 0.0 { "0".into() } else if v.abs() >= 1e7 { format!("{v:.2e}") } else if v.abs() >= 10_000.0 { format!("{},{:03}", v.round() as i64 / 1000, (v.round() as i64 % 1000).abs()) } else if v.abs() >= 100.0 { format!("{v:.0}") } else if v.abs() >= 10.0 { format!("{v:.1}") } else if v.abs() >= 1.0 { format!("{v:.2}") } else {
        // Three digits that mean something, however small.
        let d = (2.0 - v.abs().log10().floor()).clamp(0.0, 12.0) as usize;
        if d > 7 { format!("{v:.1e}") } else { format!("{v:.d$}") }
    };
    util::ltr(crate::lang::digits(&s))
}

fn energy(joules: f64) -> String {
    let (v, u) = cost::energy_unit(joules);
    util::ltr(format!("{} {u}", small(v)))
}

fn mass(grams: f64) -> String {
    let (v, u) = cost::mass_unit(grams);
    util::ltr(format!("{} {u}", small(v)))
}

fn duration(hours: f64) -> String {
    let s = hours * 3600.0;
    if s < 60.0 {
        trf("{} s", &[&small(s)])
    } else if s < 3600.0 {
        trf("{} min", &[&small(s / 60.0)])
    } else if hours < 48.0 {
        trf("{} hours", &[&small(hours)])
    } else if hours < 24.0 * 730.0 {
        trf("{} days", &[&small(hours / 24.0)])
    } else {
        trf("{} years", &[&small(hours / 8766.0)])
    }
}

fn money(v: f64) -> String {
    // Less than a thousandth of any currency buys nothing.
    if v > 0.0 && v < 0.001 {
        return util::ltr("<0.001");
    }
    small(v)
}

fn number(s: &str) -> Option<f64> {
    s.trim().replace(',', ".").parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

/// Speeds measured on this computer just now, in tokens per second.
#[derive(Clone, Copy, Debug)]
struct Speeds {
    read: f64,
    write: f64,
}

/// Read a prompt of 256 tokens and write 32 more, one at a time, three times; the fastest counts,
/// since anything else the computer does only slows it.
fn measure(e: &Engine, p: &crate::jobs::Progress) -> Result<Speeds, String> {
    let ids = e.tokenizer.with_start(e.tokenizer.encode(&(parts::PLAIN_TEXT.to_string() + " ").repeat(12)));
    let most = e.model.max_positions.max(8);
    let n = ids.len().min(256).min(most - most / 8 - 1).max(1);
    let write = 32.min(most / 8).max(1);
    let mut best = Speeds { read: 0.0, write: 0.0 };
    for k in 0..3 {
        p.set(k as f32 / 3.0, trf("Measuring, {} of {}", &[&(k + 1), &3]));
        let mut cache = e.model.new_cache();
        let mut step = |ids: &[u32]| e.model.forward_last(ids, &mut cache, &Controls::default(), Rec::default(), &mut Trace::default()).map_err(|x| x.to_string());
        let t = std::time::Instant::now();
        step(&ids[..n])?;
        best.read = best.read.max(n as f64 / t.elapsed().as_secs_f64().max(1e-9));
        let t = std::time::Instant::now();
        for i in 0..write {
            step(&ids[i % n..i % n + 1])?;
        }
        best.write = best.write.max(write as f64 / t.elapsed().as_secs_f64().max(1e-9));
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
    }
    Ok(best)
}

/// The model on one machine class.
struct Place {
    name: &'static str,
    fits: bool,
    speed: f64,
    watts: f64,
    day: DayCost,
}

pub struct CostMeter {
    watts: f32,
    price: f32,
    grams: f32,
    tflops: f32,
    /// log10 of the training tokens.
    train_log: f32,
    // A day of use.
    requests: String,
    read: String,
    written: String,
    // The other side of the comparison.
    hosted_read: String,
    hosted_written: String,
    bought: String,
    precision: usize,
    batch: usize,
    tab: usize,
    /// (tokens, seconds) of this model's finished generations.
    runs: Vec<(f64, f64)>,
    loaded_at: f64,
    clock: std::time::Instant,
    bandwidth: Option<f64>,
    cached_model: String,
    cached_active: Option<cost::ActiveSize>,
    measuring: Option<Job<Speeds>>,
    measured: Option<Speeds>,
    want: bool,
    error: Option<String>,
    machines: Table,
    precisions: Table,
}

impl Default for CostMeter {
    fn default() -> Self {
        let d = cost::Inputs::default();
        CostMeter {
            watts: d.watts as f32,
            price: d.price_kwh as f32,
            grams: d.grams_kwh as f32,
            tflops: d.train_tflops as f32,
            train_log: 9.0,
            requests: "1000".into(),
            read: "500".into(),
            written: "200".into(),
            hosted_read: "0.1".into(),
            hosted_written: "0.4".into(),
            bought: "0".into(),
            precision: 4,
            batch: 1,
            tab: std::env::var("MODELDIVE_COST_TAB").ok().and_then(|v| TAB_KEYS.iter().position(|k| *k == v)).unwrap_or(0),
            runs: Vec::new(),
            loaded_at: -10.0,
            clock: std::time::Instant::now(),
            bandwidth: modeldive_ui::sys::machine().bandwidth,
            cached_model: String::new(),
            cached_active: None,
            measuring: None,
            measured: None,
            want: false,
            error: None,
            machines: Table::default(),
            precisions: Table::default(),
        }
    }
}

impl CostMeter {
    fn inputs(&self, ctx: &Ctx) -> cost::Inputs {
        let size = match (&self.cached_active, ctx.model.as_ref()) {
            (Some(sz), Some(m)) if m.path.to_string_lossy() == self.cached_model => Some(*sz),
            (_, Some(m)) => Some(cost::active_size(m.source.as_ref())),
            _ => None,
        };
        let (params, bytes) = size.map_or((0.0, 0.0), |s| (s.active_params as f64, s.active_bytes as f64));
        // A measurement asked for just now is worth more than the history of generations.
        let speed = self.measured.map(|m| m.write).or_else(|| {
            (!self.runs.is_empty()).then(|| {
                let (t, s) = self.runs.iter().fold((0.0, 0.0), |a, r| (a.0 + r.0, a.1 + r.1));
                t / s.max(1e-9)
            })
        });
        cost::Inputs { params, weight_bytes: bytes, watts: self.watts as f64, price_kwh: self.price as f64, grams_kwh: self.grams as f64, tokens_per_s: speed, bandwidth_gbs: self.bandwidth, train_tflops: self.tflops as f64, train_tokens: 10f64.powf(self.train_log as f64) }
    }
    /// The open model's finished generations (tokens, seconds), reread every two seconds so
    /// the meter climbs while text is written elsewhere.
    fn refresh(&mut self, ctx: &Ctx) {
        match ctx.model.as_ref() {
            Some(m) => {
                let path = m.path.to_string_lossy();
                if self.cached_active.is_none() || self.cached_model != path {
                    self.cached_model = path.into_owned();
                    self.cached_active = Some(cost::active_size(m.source.as_ref()));
                    self.measured = None;
                }
            }
            None => {
                self.cached_model.clear();
                self.cached_active = None;
            }
        }
        let now = self.clock.elapsed().as_secs_f64();
        if now - self.loaded_at < 2.0 {
            return;
        }
        self.loaded_at = now;
        let name = parts::model_name(ctx);
        self.runs = crate::results::load("generation")
            .iter()
            .filter(|r| r.model == name)
            .filter_map(|r| {
                let tok = r.metric("tokens")?;
                let rate = r.metric("tokens per second").filter(|v| *v > 0.0)?;
                Some((tok, tok / rate))
            })
            .collect();
    }
    fn use_per_day(&self) -> Day {
        let n = |s: &str| number(s).unwrap_or(0.0);
        Day { requests: n(&self.requests), read: n(&self.read), written: n(&self.written) }
    }
    fn hosted(&self) -> f64 {
        cost::hosted(&self.use_per_day(), number(&self.hosted_read).unwrap_or(0.0), number(&self.hosted_written).unwrap_or(0.0))
    }
    /// A machine's speed when nobody measured it there: from bandwidth, arithmetic and batch.
    fn places(&self, i: &cost::Inputs, precision: usize) -> Vec<Place> {
        let bytes = i.params * PRECISIONS[precision].1 / 8.0;
        let total = self.cached_active.map_or(bytes, |s| s.total_params as f64 * PRECISIONS[precision].1 / 8.0);
        TARGETS
            .iter()
            .filter_map(|m| {
                let p = POWER.iter().find(|p| p.0 == m.id)?;
                let speed = cost::batch_speed(bytes, i.params, m.bandwidth_gb_s, p.2, self.batch as f64);
                // Reading the prompt is arithmetic only.
                let read = p.2 * 1e12 * 0.5 / (2.0 * i.params.max(1.0));
                let there = cost::Inputs { watts: p.1, ..*i };
                Some(Place { name: m.name, fits: total * 1.1 <= m.memory_gb * 1e9, speed, watts: p.1, day: cost::day(&self.use_per_day(), &there, speed, Some(read)) })
            })
            .collect()
    }
    fn start_measure(&mut self, e: Arc<Engine>) {
        self.error = None;
        self.measuring = Some(Job::spawn_model(move |p| measure(&e, p)).named(&tr("Cost & carbon")));
    }
    fn pump(&mut self) {
        if let Some(j) = self.measuring.as_mut() {
            match j.done() {
                None => return,
                Some(Ok(s)) => self.measured = Some(*s),
                Some(Err(e)) => self.error = Some(e.clone()),
            }
            self.measuring = None;
        }
    }
    /// The day on this computer in words, and whether it can be done.
    fn verdict(&self, d: &DayCost) -> (String, bool) {
        if d.hours > 24.0 {
            let most = self.use_per_day().requests * 24.0 / d.hours;
            return (trf("This computer cannot keep up: a day of this use is {} of work. It can answer about {} such requests a day.", &[&duration(d.hours), &util::count(most.floor())]), false);
        }
        let hosted = self.hosted();
        let price = number(&self.bought).unwrap_or(0.0);
        let s = match cost::break_even(price, d.cost, hosted) {
            Some(days) if price > 0.0 => trf("It takes {} of work a day and costs {} in electricity. Hosted, the same day costs {}: the machine has paid for itself after {}.", &[&duration(d.hours), &money(d.cost), &money(hosted), &duration(days * 24.0)]),
            Some(_) => trf("It takes {} of work a day and costs {} in electricity. Hosted, the same day costs {}.", &[&duration(d.hours), &money(d.cost), &money(hosted)]),
            None => trf("It takes {} of work a day and costs {} in electricity. Hosted, the same day costs {}, which is no more: at this use a machine of your own never pays for itself.", &[&duration(d.hours), &money(d.cost), &money(hosted)]),
        };
        (s, true)
    }
}

impl View for CostMeter {
    fn name(&self) -> &'static str {
        mark("Cost & carbon")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Energy, money and CO₂ per million tokens and for training, from this model's size and speed")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.measuring.is_some()
    }
    fn reset(&mut self) {
        self.runs.clear();
        self.loaded_at = -10.0;
        self.cached_model.clear();
        self.cached_active = None;
        self.measuring = None;
        self.measured = None;
        self.want = false;
        self.error = None;
    }
    fn context(&self, ctx: &Ctx) -> String {
        let i = self.inputs(ctx);
        let e = cost::estimate(&i);
        let d = cost::day(&self.use_per_day(), &i, e.tokens_per_s, self.measured.map(|m| m.read));
        format!("Cost & carbon: {:.1} tokens/s ({}), {} per token, {}, {:.3e} money and {} CO2e per million tokens at {} W, {}/kWh, {} g/kWh. A day of {} requests of {} + {} tokens: {:.3} h of work, {}, {:.3e} money, {} CO2e; hosted {:.4}. Training on {:.2e} tokens: {:.2e} FLOPs, {:.1} h at {} TFLOP/s, {}, {} CO2e.", e.tokens_per_s, if e.measured { "measured" } else { "estimated from bandwidth" }, energy(e.joules_per_token), energy(e.joules_per_token * 1e6), e.cost_per_million, mass(e.grams_per_million), i.watts, i.price_kwh, i.grams_kwh, self.requests, self.read, self.written, d.hours, energy(d.kwh * 3.6e6), d.cost, mass(d.grams), self.hosted(), i.train_tokens, e.train_flops, e.train_hours, i.train_tflops, energy(e.train_kwh * 3.6e6), mass(e.train_kg * 1000.0))
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let i = self.inputs(ctx);
        let e = cost::estimate(&i);
        let mut j = e.to_json();
        let (tok, joules, money, grams) = cost::session(&self.runs, &i);
        j.insert("so_far", obj! { "tokens" => tok, "joules" => joules, "cost" => money, "grams_co2" => grams, "runs" => self.runs.len() });
        j.insert("inputs", obj! { "watts" => i.watts, "price_kwh" => i.price_kwh, "grams_kwh" => i.grams_kwh, "train_tflops" => i.train_tflops, "train_tokens" => i.train_tokens, "bandwidth_gbs" => i.bandwidth_gbs, "precision" => PRECISIONS[self.precision].0, "batch" => self.batch });
        j.insert("prompt_tokens_per_s", self.measured.map(|m| m.read));
        let d = cost::day(&self.use_per_day(), &i, e.tokens_per_s, self.measured.map(|m| m.read));
        let hosted = self.hosted();
        j.insert("day", obj! { "requests" => number(&self.requests), "read" => number(&self.read), "written" => number(&self.written), "hours" => d.hours, "kwh" => d.kwh, "cost" => d.cost, "grams_co2" => d.grams, "hosted_cost" => hosted, "break_even_days" => cost::break_even(number(&self.bought).unwrap_or(0.0), d.cost, hosted), "says" => self.verdict(&d).0 });
        let row = |p: &Place| obj! { "machine" => p.name, "fits" => p.fits, "watts" => p.watts, "tokens_per_s" => p.speed, "joules_per_token" => p.watts / p.speed.max(1e-12), "hours_a_day" => p.day.hours, "cost_a_day" => p.day.cost, "grams_a_day" => p.day.grams };
        j.insert("machines", Json::Array(self.places(&i, self.precision).iter().map(row).collect()));
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let place = object(&[("machine", ty("string", "The machine class.")), ("fits", ty("boolean", "Whether the weights fit its memory at the chosen precision.")), ("tokens_per_s", ty("number", "Estimated speed for the chosen batch.")), ("joules_per_token", ty("number", "Energy per token.")), ("hours_a_day", ty("number", "Work for the day of use.")), ("cost_a_day", ty("number", "Electricity.")), ("grams_a_day", ty("number", "CO2e."))]);
        let data = object(&[("tokens_per_s", ty("number", "Speed of the open model.")), ("speed_measured", ty("boolean", "Measured, or estimated from bandwidth.")), ("joules_per_token", ty("number", "Energy per token written.")), ("cost_per_million_tokens", ty("number", "Electricity.")), ("day", ty("object", "A day of use: hours of work, energy, cost, CO2e, the hosted cost and days to break even.")), ("machines", array_of(place, "The same model on other machines."))]);
        vec![
            A::new("estimate", mark("Estimate cost and carbon"), "Energy (J/token, kWh per million tokens), money and grams of CO2e per million tokens for the open model, from its measured speed (measured here, or finished generations in the results store) or a memory-bandwidth estimate; a day of use with its hosted price and break-even; the same on ten machine classes; plus training compute (6·N·D FLOPs), hours, energy and CO2e. Optionally sets the inputs first.")
                .num("watts", "Device power under load, W.").range(1.0, 5000.0)
                .num("price_kwh", "Electricity price per kWh.").range(0.0, 10.0)
                .num("grams_kwh", "Grid carbon intensity, g CO2e per kWh.").range(0.0, 2000.0)
                .num("requests", "Requests a day.").range(0.0, 1e12)
                .num("read", "Prompt tokens per request.").range(0.0, 1e8)
                .num("written", "Tokens written per request.").range(0.0, 1e8)
                .num("hosted_read", "Hosted price per million prompt tokens.").range(0.0, 1e6)
                .num("hosted_written", "Hosted price per million tokens written.").range(0.0, 1e6)
                .num("machine_price", "What the machine costs to buy, for the break-even.").range(0.0, 1e9)
                .choice("precision", "Precision on the other machines.", &PRECISION_KEYS)
                .int("batch", "Answers written together on the other machines.").range(1.0, 1024.0)
                .num("train_tflops", "Sustained training throughput, TFLOP/s.").range(0.01, 100000.0)
                .num("train_tokens", "Training tokens.").range(1.0, 1e14)
                .read_only().returns("data", data.clone()),
            A::new("measure", mark("Measure the speed here"), "Time the open language model on this computer: tokens per second reading a 256-token prompt and writing 32 tokens, best of three.").long().returns("data", data),
            A::new("show", mark("Show daily use, machines, precisions or training"), "Show one page of Cost and carbon: daily use, machines, precisions or training.").choice("what", "The tab.", &TAB_KEYS).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let g = |k: &str| args.get(k).and_then(Json::as_f64);
        match action {
            "estimate" => {
                for (k, to) in [("watts", &mut self.watts), ("price_kwh", &mut self.price), ("grams_kwh", &mut self.grams), ("train_tflops", &mut self.tflops)] {
                    if let Some(v) = g(k) {
                        *to = v as f32;
                    }
                }
                for (k, to) in [("requests", &mut self.requests), ("read", &mut self.read), ("written", &mut self.written), ("hosted_read", &mut self.hosted_read), ("hosted_written", &mut self.hosted_written), ("machine_price", &mut self.bought)] {
                    if let Some(v) = g(k) {
                        *to = v.to_string();
                    }
                }
                if let Some(v) = g("train_tokens") {
                    self.train_log = v.max(1.0).log10() as f32;
                }
                if let Some(i) = args.get("precision").and_then(Json::as_str).and_then(|p| PRECISIONS.iter().position(|x| x.0 == p)) {
                    self.precision = i;
                }
                if let Some(b) = g("batch") {
                    self.batch = b.max(1.0) as usize;
                }
                self.loaded_at = -10.0;
                self.refresh(ctx);
                Some(self.context(ctx))
            }
            "measure" => {
                if ctx.model.as_ref().is_none_or(|m| m.kind != crate::ModelKind::TextGeneration) {
                    return Some("only a language model writes token by token: open one".into());
                }
                self.want = true;
                Some("measuring the speed on this computer".into())
            }
            "show" => {
                self.tab = args.get("what").and_then(Json::as_str).and_then(|w| TAB_KEYS.iter().position(|k| *k == w)).unwrap_or(self.tab);
                Some(format!("showing {}", TAB_KEYS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        self.pump();
        let body = super::super::header(ui, r, &tr("Cost & carbon"), &tr("What this model costs to run in time, energy, money and CO₂: a day of your use here against a hosted price, the same on other machines and precisions, and what training it takes. Energy is power times time, so the speed decides."));
        let Some(kind) = ctx.model.as_ref().map(|m| m.kind) else {
            return super::super::empty(ui, body, &tr("No model open"), &tr("Open a model to estimate its cost."));
        };
        // The measurement needs the engine: the page waits for it only when it was asked for.
        if self.want && self.measuring.is_none() {
            let Some(e) = super::super::need_engine(ui, ctx, body) else { return };
            self.want = false;
            self.start_measure(e);
        }
        ui.state.animating |= self.measuring.is_some();
        let writes = kind == crate::ModelKind::TextGeneration;
        ui.scroll(id("cost-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let t = ui.theme.clone();
            let i = self.inputs(ctx);
            let e = cost::estimate(&i);
            let mut y = page.y;
            let speed = if writes { if e.measured { tr("Tokens per second, measured") } else { tr("Tokens per second, estimated") } } else { tr("Passes per second, estimated") };
            let facts = [(speed, small(e.tokens_per_s)), (if writes { tr("Energy per token") } else { tr("Energy per pass") }, energy(e.joules_per_token)), (if writes { tr("A million tokens") } else { tr("A million passes") }, energy(e.joules_per_token * 1e6)), (tr("Their cost and CO₂"), format!("{} · {}", money(e.cost_per_million), mass(e.grams_per_million)))];
            let guess = !writes || !e.measured;
            let said: Vec<(String, Option<Color>, String)> = facts.iter().enumerate().map(|(k, (n, v))| (format!("{n} {v}"), (k == 0).then_some(if guess { t.warning } else { t.good }), String::new())).collect();
            parts::facts(ui, Rect::new(page.x, y, page.w, 24.0), &said);
            y += 34.0;
            // Where the speed comes from, beside the button that measures it.
            let (note, doubt) = if !writes {
                (tr("This model does not write token by token. The numbers are for one reading of all its weights, the least a run can cost."), true)
            } else if let Some(m) = self.measured {
                (trf("Measured just now: it reads a prompt at {} tokens per second and writes at {}.", &[&small(m.read), &small(m.write)]), false)
            } else if e.measured {
                (trf("The speed comes from {} finished generations of this model.", &[&self.runs.len()]), false)
            } else {
                (trf("The speed is a guess from this computer's memory bandwidth ({} GB/s, 60% of it used). For a small model it is far too high: measure it.", &[&format!("{:.0}", i.bandwidth_gbs.unwrap_or(100.0))]), true)
            };
            let mut from = 0.0;
            if writes {
                let label = tr("Measure the speed here");
                let w = ui.button_width(&label);
                if act::button_enabled(ui, "measure", ui.at(page, 0.0, w, y, 30.0), &label, ButtonKind::Primary, self.measuring.is_none()) {
                    self.want = true;
                }
                from = w + 14.0;
            }
            if page.w - from < 240.0 {
                from = 0.0;
                y += 36.0;
            }
            let beside = ui.at(page, from, page.w - from, y + 5.0, 20.0);
            let mut full = note.clone();
            if !self.runs.is_empty() {
                let (tok, joules, m, grams) = cost::session(&self.runs, &i);
                full += "\n";
                full += &trf("Written so far: {} tokens for {}, {} and {} of CO₂.", &[&util::count(tok), &energy(joules), &money(m), &mass(grams)]);
            }
            let used = if let Some(j) = &self.measuring {
                let (k, what) = j.progress.get();
                parts::working(ui, beside, k, &what)
            } else {
                let short = stagecraft::one_sentence(&note);
                let h = if doubt { parts::warn(ui, beside, &short) } else { parts::say(ui, beside, &short, t.ink2) };
                ui.tooltip(Rect::new(beside.x, beside.y, beside.w, h), full);
                h
            };
            y += used.max(30.0) + 10.0;
            if let Some(e) = &self.error {
                y += parts::say(ui, Rect::new(page.x, y, page.w, 20.0), e, t.critical);
            }
            y += self.rates(ui, Rect::new(page.x, y, page.w, 100.0));
            modeldive_ui::audit::bind("show");
            if let Some(k) = segmented_strip(ui, "cost-tabs", Rect::new(page.x, y, page.w, 30.0), &TABS, self.tab) {
                self.tab = k;
            }
            y += 42.0;
            let left = Rect::new(page.x, y, page.w, (body.bottom() - y).max(300.0));
            y += match self.tab {
                0 => self.day_tab(ui, left, &i, &e),
                1 => self.machines_tab(ui, ctx, left, &i),
                2 => self.precisions_tab(ui, ctx, left, &i, &e),
                _ => self.training_tab(ui, left, &i, &e),
            };
            y + 10.0 - page.y
        });
    }
}

/// A name and its value over a slider, 44 points high.
fn knob(ui: &mut Ui, r: Rect, name: &str, shown: &str, wid: u64, v: &mut f32, lo: f32, hi: f32) {
    let t = ui.theme.clone();
    let vw = ui.text_width(shown, 12.0, Font::Bold) + 6.0;
    ui.label(ui.at(r, 0.0, (r.w - vw - 6.0).max(20.0), r.y, 16.0), name, 11.5, Font::Regular, t.muted);
    ui.label_right(ui.at(r, r.w - vw, vw, r.y, 16.0), shown, 12.0, Font::Bold, t.ink);
    act::slider(ui, "estimate", wid, Rect::new(r.x, r.y + 17.0, r.w, 24.0), v, lo, hi);
}

impl CostMeter {
    /// What everything here rests on: power, price and grid.
    fn rates(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let across = if r.w >= 560.0 { 3 } else { 1 };
        let w = (r.w - 24.0 * (across - 1) as f32) / across as f32;
        let at = |ui: &Ui, k: usize| ui.at(r, (k % across) as f32 * (w + 24.0), w, r.y + (k / across) as f32 * 46.0, 42.0);
        let watts = util::ltr(format!("{:.0} W", self.watts));
        knob(ui, at(ui, 0), &tr("Power while it works"), &watts, id("cost-w"), &mut self.watts, 1.0, 700.0);
        let price = money(f64::from(self.price));
        knob(ui, at(ui, 1), &tr("Electricity price per kWh"), &price, id("cost-p"), &mut self.price, 0.0, 1.0);
        let grams = util::ltr(format!("{:.0} g", self.grams));
        knob(ui, at(ui, 2), &tr("Grid carbon, g CO₂ per kWh"), &grams, id("cost-g"), &mut self.grams, 0.0, 1000.0);
        3usize.div_ceil(across) as f32 * 46.0 + 8.0
    }

    fn day_tab(&mut self, ui: &mut Ui, r: Rect, i: &cost::Inputs, e: &cost::Estimate) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let across = if r.w >= 860.0 { 6 } else if r.w >= 480.0 { 3 } else { 2 };
        let w = (r.w - 12.0 * (across - 1) as f32) / across as f32;
        let fields: [(String, u64, &mut String); 6] = [
            (tr("Requests a day"), id("cost-req"), &mut self.requests),
            (tr("Tokens read, each"), id("cost-read"), &mut self.read),
            (tr("Tokens written, each"), id("cost-written"), &mut self.written),
            (tr("Hosted price, a million read"), id("cost-hr"), &mut self.hosted_read),
            (tr("Hosted price, a million written"), id("cost-hw"), &mut self.hosted_written),
            (tr("Price of your machine"), id("cost-buy"), &mut self.bought),
        ];
        let n = fields.len();
        for (k, (name, wid, v)) in fields.into_iter().enumerate() {
            let at = ui.at(r, (k % across) as f32 * (w + 12.0), w, y + (k / across) as f32 * 58.0, 50.0);
            let wrong = number(v).is_none();
            ui.label(Rect::new(at.x, at.y, w, 16.0), &name, 11.5, Font::Regular, if wrong { t.critical } else { t.muted });
            act::text_field(ui, "estimate", wid, Rect::new(at.x, at.y + 18.0, w, 30.0), v, "0");
        }
        y += n.div_ceil(across) as f32 * 58.0 + 6.0;
        let d = cost::day(&self.use_per_day(), i, e.tokens_per_s, self.measured.map(|m| m.read));
        let (say, sound) = self.verdict(&d);
        let year = 365.25;
        // The day as a clock, and the money it adds up to beside what a host would take.
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y).max(330.0));
        stagecraft::ground(ui, stage);
        let facts = [(tr("Energy a day"), energy(d.kwh * 3.6e6)), (tr("Electricity a year"), money(d.cost * year)), (tr("Hosted, a year"), money(self.hosted() * year)), (tr("CO₂ a year"), mass(d.grams * year))];
        let said: Vec<(String, Option<Color>, String)> = facts.iter().map(|(n, v)| (format!("{n} {v}"), None, String::new())).collect();
        stagecraft::chips(ui, stage, 12.0, &said);
        let mut full = say.clone();
        if self.measured.is_none() {
            full += "\n";
            full += &tr("Reading the prompts is left out until the speed is measured.");
        }
        full += "\n";
        full += &tr("Prices are in any one currency. The hosted ones are examples: type those of the service you compare with.");
        let foot = stagecraft::caption(ui, stage, &stagecraft::one_sentence(&say), &full, 12.0).y - 12.0;
        let room = Rect::new(stage.x, stage.y + 46.0, stage.w, foot - stage.y - 46.0);
        let grown = parts::grow(ui, id("cost-day"), d.hours.to_bits() ^ d.cost.to_bits().rotate_left(9) ^ self.hosted().to_bits().rotate_left(21), 0.9);
        let dial = if d.hours <= 24.0 { ui.at(room, 0.0, (room.w * 0.36).min(room.h + 40.0), room.y, room.h) } else { room };
        clock(ui, dial, d.hours, grown, sound);
        if d.hours <= 24.0 {
            let month = 30.44;
            let bought = number(&self.bought).unwrap_or(0.0);
            let own: Vec<f64> = (0..=MONTHS).map(|m| bought + d.cost * month * m as f64).collect();
            let host: Vec<f64> = (0..=MONTHS).map(|m| self.hosted() * month * m as f64).collect();
            spent(ui, ui.at(room, dial.w + 16.0, room.w - dial.w - 34.0, room.y, room.h), &own, &host, grown);
        }
        stage.bottom() - r.y
    }

    fn precision_menu(&mut self, ui: &mut Ui, r: Rect) {
        let names: Vec<String> = PRECISIONS.iter().map(|p| util::ltr(p.0)).collect();
        let x = parts::name(ui, r, 0.0, &tr("Precision"));
        if let Some(k) = act::dropdown(ui, "estimate", id("cost-prec"), ui.at(r, x, 110.0, r.y, 28.0), &names, self.precision) {
            self.precision = k;
        }
        let x = parts::name(ui, r, x + 126.0, &tr("Answers at once"));
        let sizes = [1usize, 4, 16, 64, 256];
        let names: Vec<String> = sizes.iter().map(ToString::to_string).collect();
        if let Some(k) = act::dropdown(ui, "estimate", id("cost-batch"), ui.at(r, x, 80.0, r.y, 28.0), &names, sizes.iter().position(|s| *s >= self.batch).unwrap_or(4)) {
            self.batch = sizes[k];
        }
    }

    fn machines_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, i: &cost::Inputs) -> f32 {
        let t = ui.theme.clone();
        self.precision_menu(ui, Rect::new(r.x, r.y, r.w, 28.0));
        let mut y = r.y + 40.0;
        let rows = self.places(i, self.precision);
        let able: Vec<&Place> = rows.iter().filter(|p| p.fits && p.day.hours <= 24.0).collect();
        let best = able.iter().min_by(|a, b| a.day.kwh.total_cmp(&b.day.kwh));
        let text = match best {
            Some(b) => trf("{} machines of {} can hold the model and finish the day's requests. The least energy: {}, {} a day.", &[&able.len(), &rows.len(), &tr_dyn(b.name), &energy(b.day.kwh * 3.6e6)]),
            None => tr("No machine here can hold the model and finish the day's requests. Try a smaller precision, or more answers at once."),
        };
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, t.ink);
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y - 60.0).max(280.0));
        field(ui, stage, &rows);
        y += stage.h + 12.0;
        let cols = [Column::new(mark("Machine"), 0.3), Column::new(mark("Holds it"), 0.1), Column::new(mark("Tokens per second"), 0.15), Column::new(mark("Energy per token"), 0.15), Column::new(mark("Work a day"), 0.15), Column::new(mark("Electricity a day"), 0.15)];
        let cell = |k: usize, c: usize| {
            let p = &rows[k];
            let dot = || Value::Num(f64::MAX, "·".into());
            match c {
                0 => Value::Text(tr_dyn(p.name)),
                1 => Value::Text(if p.fits { tr("yes") } else { tr("no") }),
                _ if !p.fits => dot(),
                2 => Value::Num(p.speed, small(p.speed)),
                3 => Value::Num(p.watts / p.speed.max(1e-12), energy(p.watts / p.speed.max(1e-12))),
                4 => Value::Num(p.day.hours, if p.day.hours > 24.0 { tr("over a day") } else { duration(p.day.hours) }),
                _ => Value::Num(p.day.cost, money(p.day.cost)),
            }
        };
        let h = rows.len() as f32 * 28.0 + 44.0;
        let card = Rect::new(r.x, y, r.w, h);
        ui.card(card);
        self.machines.draw(ui, ctx, "cost-machines", card.inset(6.0), &cols, rows.len(), 28.0, &cell, None);
        y += h + 8.0;
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("These are estimates from typical memory, bandwidth, power and arithmetic of each kind of machine. Real ones reach half to all of the speed, small models less."), t.muted);
        y - r.y
    }

    fn precisions_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, i: &cost::Inputs, e: &cost::Estimate) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let about = tr("The same model on this computer at other precisions. Fewer bits mean fewer bytes to read for each token, so less time and energy. What it costs in quality is measured in Convert.");
        let own = i.weight_bytes * 8.0 / i.params.max(1.0);
        // Best first, and the file as it is on top.
        let mut list: Vec<(String, f64)> = vec![(tr("this file"), own)];
        let mut others: Vec<_> = PRECISIONS.iter().map(|p| (util::ltr(p.0), p.1)).collect();
        others.sort_by(|a, b| b.1.total_cmp(&a.1));
        list.extend(others);
        let per = |bits: f64| {
            // Time scales with the bytes read for each token.
            let speed = e.tokens_per_s * own / bits.max(1e-9);
            (speed, i.watts / speed.max(1e-12))
        };
        // Each precision as a block with as much area as it has bytes.
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y - 50.0).max(280.0));
        stagecraft::ground(ui, stage);
        let foot = stagecraft::caption(ui, stage, &stagecraft::one_sentence(&about), &about, 12.0).y - 10.0;
        let most = list.iter().map(|l| l.1).fold(1e-9, f64::max);
        let n = list.len() as f32;
        let sum: f32 = list.iter().map(|l| (l.1 / most).sqrt() as f32).sum();
        let gap = 14.0;
        let base = foot - 56.0;
        // A narrow page gives every block the room its words need.
        let side = ((stage.w - 32.0 - gap * (n - 1.0)) / sum).min(base - stage.y - 24.0).max(12.0);
        // Wide pages leave room above: the row then stands near the middle.
        let base = base - (base - side - stage.y - 24.0).max(0.0) * 0.42;
        let grown = parts::grow(ui, id("cost-blocks"), own.to_bits(), 0.9);
        let slot = (stage.w - 32.0) / n;
        let tight = list.iter().any(|l| ((l.1 / most).sqrt() as f32) * side < 56.0);
        let mut x = 16.0 + if tight { 0.0 } else { (stage.w - 32.0 - sum * side - gap * (n - 1.0)) / 2.0 };
        for (k, (name, bits)) in list.iter().enumerate() {
            let s0 = (bits / most).sqrt() as f32 * side;
            let s1 = if tight { s0.min(slot - 6.0) } else { s0 };
            let wide = if tight { slot } else { s1 };
            let (speed, j) = per(*bits);
            let b = ui.at(stage, x + (wide - s1) / 2.0, s1, base - s1 * grown, s1 * grown);
            let c = if k == 0 { t.series_strong } else { t.series.mix(t.surface, 0.35) };
            ui.canvas.fill_round_rect(b, (s1 * 0.08).min(10.0), c);
            // A weight's bits as lines across the block.
            for q in 1..(*bits).round().clamp(1.0, 32.0) as usize {
                let yy = b.y + b.h * q as f32 / bits.round() as f32;
                ui.canvas.fill_rect(Rect::new(b.x + 3.0, yy, (b.w - 6.0).max(1.0), 1.0), t.surface.with_alpha(0.35));
            }
            let words = ui.at(stage, x - 4.0, wide + 8.0, base + 6.0, 18.0);
            let line = |dy: f32| Rect::new(words.x, words.y + dy, words.w, 16.0);
            ui.label_center(line(0.0), name, 12.5, Font::Bold, t.ink);
            ui.label_center(line(17.0), &util::bytes(i.params * bits / 8.0), 11.5, Font::Medium, t.ink2);
            ui.label_center(line(33.0), &energy(j * 1e6), 11.0, Font::Regular, t.muted);
            ui.tooltip(Rect::new(words.x, b.y.min(base - 20.0), words.w, base + 52.0 - b.y.min(base - 20.0)), format!("{name}\n{}: {}\n{}: {}\n{}: {}", tr("Bits per weight"), small(*bits), tr("Tokens per second"), small(speed), tr("Energy, a million"), energy(j * 1e6)));
            x += wide + if tight { 0.0 } else { gap };
        }
        y += stage.h + 12.0;
        let cols = [Column::new(mark("Precision"), 0.22), Column::new(mark("Bits per weight"), 0.18), Column::new(mark("Weights"), 0.18), Column::new(mark("Tokens per second"), 0.2), Column::new(mark("Energy, a million"), 0.22)];
        let cell = |k: usize, c: usize| {
            let (name, bits) = &list[k];
            let (speed, j) = per(*bits);
            match c {
                0 => Value::Text(name.clone()),
                1 => Value::Num(*bits, small(*bits)),
                2 => Value::Num(*bits, util::bytes(i.params * bits / 8.0)),
                3 => Value::Num(speed, small(speed)),
                _ => Value::Num(j, energy(j * 1e6)),
            }
        };
        let h = list.len() as f32 * 28.0 + 44.0;
        let card = Rect::new(r.x, y, r.w, h);
        ui.card(card);
        self.precisions.draw(ui, ctx, "cost-precisions", card.inset(6.0), &cols, list.len(), 28.0, &cell, None);
        y += h + 8.0;
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &if e.measured { tr("The first row is measured. The others assume that time follows the bytes read, which holds for models larger than the processor's cache.") } else { tr("All of these follow from the memory bandwidth. Measure the speed for a first row to trust.") }, t.muted);
        let ow = crate::components::open_in_width(ui);
        crate::components::open_in_menu(ui, ctx, ui.at(r, 0.0, ow, y, 22.0), None, id("cost-open"), &["Convert", "Hardware", "Deploy"].map(|v| (v, crate::workspace::Target::new())));
        y + 30.0 - r.y
    }

    fn training_tab(&mut self, ui: &mut Ui, r: Rect, i: &cost::Inputs, e: &cost::Estimate) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let tokens = util::count(i.train_tokens);
        let two = r.w >= 560.0;
        let w = if two { (r.w - 24.0) / 2.0 } else { r.w };
        knob(ui, ui.at(r, 0.0, w, y, 42.0), &tr("Tokens to train on"), &tokens, id("cost-d"), &mut self.train_log, 6.0, 13.0);
        let flops = util::ltr(format!("{:.1}", self.tflops));
        let second = if two { ui.at(r, w + 24.0, w, y, 42.0) } else { Rect::new(r.x, y + 46.0, r.w, 42.0) };
        knob(ui, second, &tr("Training speed, TFLOP/s"), &flops, id("cost-f"), &mut self.tflops, 0.1, 1000.0);
        y = second.bottom() + 10.0;
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y).max(320.0));
        stagecraft::ground(ui, stage);
        let facts = [(tr("Time"), duration(e.train_hours)), (tr("Energy"), energy(e.train_kwh * 3.6e6)), (tr("Cost"), money(e.train_cost)), (tr("CO₂"), mass(e.train_kg * 1000.0))];
        let said: Vec<(String, Option<Color>, String)> = facts.iter().map(|(n, v)| (format!("{n} {v}"), None, String::new())).collect();
        stagecraft::chips(ui, stage, 12.0, &said);
        // What the training weighs beside a day of use: two discs, their areas in proportion.
        let day = self.use_per_day();
        let d = cost::day(&day, i, e.tokens_per_s, self.measured.map(|m| m.read));
        let what = trf("Training on {} tokens takes about {} operations: {} of work and {} of electricity.", &[&tokens, &util::ltr(format!("{:.1e}", e.train_flops)), &duration(e.train_hours), &energy(e.train_kwh * 3.6e6)]);
        let mut say = what.clone();
        if d.kwh > 0.0 && e.train_kwh > 0.0 {
            say = trf("The daily use above needs {} to spend as much energy as this training.", &[&duration(e.train_kwh / d.kwh * 24.0)]);
        }
        let full = format!("{what}\n{say}\n{}", tr("A token takes about 6 operations per parameter to train on: 2 forward and 4 back. Data work, failed runs and tuning come on top, often several times over."));
        let foot = stagecraft::caption(ui, stage, &say, &full, 12.0).y - 44.0;
        let top = stage.y + 48.0;
        let high = ((foot - top) / 2.0).min(stage.w * 0.22).max(20.0);
        let most = e.train_kwh.max(d.kwh).max(1e-12);
        let grown = parts::grow(ui, id("cost-train"), e.train_kwh.to_bits() ^ d.kwh.to_bits().rotate_left(7), 0.8);
        for (k, (name, kwh, c)) in [(tr("Training"), e.train_kwh, t.palette[1]), (tr("Energy a day"), d.kwh, t.palette[0])].into_iter().enumerate() {
            let rad = ((kwh / most).sqrt() as f32 * high * grown).max(1.5);
            let mid = ui.at(stage, stage.w * if k == 0 { 0.3 } else { 0.7 }, 0.0, 0.0, 0.0).x;
            let cy = foot - high;
            ui.canvas.fill_circle(mid, cy, rad, c.with_alpha(0.85));
            if !ui.state.reduced_motion && rad > 12.0 {
                let pulse = (ui.input.time as f32 * 0.5).fract();
                ui.canvas.stroke_circle(mid, cy, rad + 10.0 * pulse, 1.4, c.with_alpha(0.4 * (1.0 - pulse)));
            }
            let words = Rect::new(mid - stage.w * 0.19, foot + 8.0, stage.w * 0.38, 18.0);
            ui.label_center(words, &format!("{name} · {}", energy(kwh * 3.6e6)), 13.5, Font::Bold, t.ink);
        }
        stage.bottom() - r.y
    }
}

/// The hours of work of a day on a clock of 24.
fn clock(ui: &mut Ui, r: Rect, hours: f64, grown: f32, fine: bool) {
    let t = ui.theme.clone();
    let rad = (r.w.min(r.h) / 2.0 - 20.0).max(24.0);
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let at = |u: f32, d: f32| {
        let a = u * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        (cx + a.cos() * d, cy + a.sin() * d)
    };
    let thick = (rad * 0.17).clamp(8.0, 30.0);
    let arc = |ui: &mut Ui, to: f32, c: Color| {
        let n = (to * 120.0).ceil().max(1.0) as usize;
        let pts: Vec<(f32, f32)> = (0..=n).map(|k| at(to * k as f32 / n as f32, rad - thick / 2.0)).collect();
        ui.canvas.polyline(&pts, thick, c);
    };
    arc(ui, 1.0, t.track);
    let share = ((hours / 24.0) as f32).clamp(0.0, 1.0);
    let c = if fine { t.series_strong } else { t.critical };
    if share > 0.0 {
        arc(ui, (share * grown).max(0.002), c);
    }
    for h in 0..24 {
        let long = h % 6 == 0;
        let (a, b) = (at(h as f32 / 24.0, rad - thick - 5.0), at(h as f32 / 24.0, rad - thick - if long { 13.0 } else { 9.0 }));
        ui.canvas.line(a.0, a.1, b.0, b.1, if long { 2.0 } else { 1.0 }, t.muted);
        if long {
            let p = at(h as f32 / 24.0, rad + 10.0);
            ui.label_center(Rect::new(p.0 - 16.0, p.1 - 8.0, 32.0, 16.0), &crate::lang::digits(&h.to_string()), 11.0, Font::Medium, t.muted);
        }
    }
    let end = at(share * grown, rad - thick / 2.0);
    ui.canvas.fill_circle(end.0, end.1, thick * 0.62, c);
    ui.canvas.fill_circle(end.0, end.1, thick * 0.25, t.surface);
    let wide = rad * 1.4;
    ui.label_center(Rect::new(cx - wide / 2.0, cy - 20.0, wide, 28.0), &duration(hours), (rad * 0.2).clamp(14.0, 26.0), Font::Bold, t.ink);
    ui.label_center(Rect::new(cx - wide / 2.0, cy + 10.0, wide, 16.0), &tr("Work a day"), 11.5, Font::Regular, t.muted);
}

/// The money of the machine and that of a host as two hills over the months.
fn spent(ui: &mut Ui, r: Rect, own: &[f64], host: &[f64], grown: f32) {
    let t = ui.theme.clone();
    let most = own.iter().chain(host).copied().fold(1e-12, f64::max);
    let n = own.len() - 1;
    let end = [tr("your machine and its electricity"), tr("hosted")].iter().map(|s| ui.text_width(s, 10.5, Font::Regular)).fold(96.0f32, f32::max).ceil().min(r.w * 0.36) + 12.0;
    let plot = ui.at(r, 0.0, r.w - end, r.y + 24.0, r.h - 46.0);
    ui.label(Rect::new(r.x, r.y, r.w, 16.0), &tr("Money spent, month by month"), 12.0, Font::Medium, t.ink2);
    let x = |ui: &Ui, m: f32| ui.at(plot, m / n as f32 * plot.w, 0.0, 0.0, 0.0).x;
    let y = |v: f64| plot.bottom() - (v / most) as f32 * plot.h * grown;
    for m in (0..=n).step_by(12) {
        let px = x(ui, m as f32);
        ui.canvas.fill_rect(Rect::new(px, plot.y, 1.0, plot.h), t.grid);
        ui.label_center(Rect::new(px - 40.0, plot.bottom() + 5.0, 80.0, 15.0), &trf("month {}", &[&m]), 10.5, Font::Regular, t.muted);
    }
    let mut lines = [(tr("your machine and its electricity"), own, t.palette[0]), (tr("hosted"), host, t.palette[1])];
    // The higher hill first, so that the lower one is seen.
    if own[n] < host[n] {
        lines.reverse();
    }
    let ends = [y(lines[0].1[n]), y(lines[1].1[n])];
    let low = (ends[1].max(ends[0] + 34.0)).min(plot.bottom() - 10.0);
    let marks = [ends[0].min(low - 34.0), low];
    for (k, (name, v, c)) in lines.iter().enumerate() {
        let mut pts: Vec<(f32, f32)> = v.iter().enumerate().map(|(m, v)| (x(ui, m as f32), y(*v))).collect();
        if ui.state.rtl {
            pts.reverse();
        }
        ui.canvas.fill_under(&pts, plot.bottom(), c.with_alpha(0.22));
        ui.canvas.polyline(&pts, 2.6, *c);
        ui.canvas.fill_circle(x(ui, n as f32), ends[k], 5.0, *c);
        let word = ui.at(r, r.w - end + 10.0, end - 10.0, marks[k] - 16.0, 16.0);
        ui.label(word, &money(v[n]), 14.0, Font::Bold, *c);
        ui.label(Rect::new(word.x, word.y + 16.0, word.w, 14.0), name, 10.5, Font::Regular, t.muted);
        ui.tooltip(Rect::new(word.x, word.y, word.w, 30.0), name.clone());
    }
    // Where the machine has paid for itself.
    if let Some(m) = (1..=n).find(|m| own[0] > 0.0 && host[*m] >= own[*m]) {
        let p = (x(ui, m as f32), y(own[m]));
        ui.canvas.fill_circle(p.0, p.1, 7.0, t.surface);
        ui.canvas.stroke_circle(p.0, p.1, 6.0, 2.4, t.good);
    }
    if ui.hover(plot) {
        let u = (ui.input.mouse.0 - plot.x) / plot.w;
        let m = ((if ui.state.rtl { 1.0 - u } else { u }) * n as f32).round().clamp(0.0, n as f32) as usize;
        let px = x(ui, m as f32);
        ui.canvas.fill_rect(Rect::new(px, plot.y, 1.0, plot.h), t.ink2);
        ui.tip_here(format!("{}\n{}: {}\n{}: {}", trf("month {}", &[&m]), tr("your machine and its electricity"), money(own[m]), tr("hosted"), money(host[m])));
    }
}

/// Every machine where its speed (across) and its energy for a token (up) put it, both on scales
/// of tens. Those that cannot hold the model stand in a row at the side.
fn field(ui: &mut Ui, stage: Rect, rows: &[Place]) {
    let t = ui.theme.clone();
    stagecraft::ground(ui, stage);
    let spot: Vec<(&Place, f64, f64)> = rows.iter().filter(|p| p.fits && p.speed > 0.0).map(|p| (p, p.speed.log10(), (p.watts / p.speed).log10())).collect();
    let plot = stage.pad(58.0, 24.0, 40.0, 40.0);
    let (mut a, mut b, mut c, mut d) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (_, x, y) in &spot {
        (a, b, c, d) = (a.min(*x), b.max(*x), c.min(*y), d.max(*y));
    }
    ui.label_center(Rect::new(plot.x, stage.bottom() - 24.0, plot.w, 16.0), &tr("Tokens per second"), 11.5, Font::Medium, t.ink2);
    ui.label(ui.at(stage, 14.0, 200.0, stage.y + 10.0, 16.0), &tr("Energy per token"), 11.5, Font::Medium, t.ink2);
    if spot.is_empty() {
        return;
    }
    let (sx, sy) = ((b - a).max(0.3), (d - c).max(0.3));
    let grown = parts::grow(ui, id("cost-field"), a.to_bits() ^ d.to_bits(), 0.8);
    let place = |ui: &Ui, x: f64, y: f64| (ui.at(plot, 20.0 + ((x - a) / sx) as f32 * (plot.w - 150.0) * grown, 0.0, 0.0, 0.0).x, plot.y + 16.0 + ((d - y) / sy) as f32 * (plot.h - 32.0));
    for (x, first) in [(a, true), (b, false)] {
        let p = place(ui, x, c);
        ui.canvas.fill_rect(Rect::new(p.0, plot.y, 1.0, plot.h), t.grid);
        if first || b - a > 0.3 {
            ui.label_center(Rect::new(p.0 - 50.0, plot.bottom() + 1.0, 100.0, 14.0), &small(10f64.powf(x)), 10.5, Font::Regular, t.muted);
        }
    }
    for y in [c, d] {
        let p = place(ui, a, y);
        ui.canvas.fill_rect(Rect::new(plot.x, p.1, plot.w, 1.0), t.grid);
        ui.label(ui.at(stage, 10.0, 60.0, p.1 - 8.0, 16.0), &energy(10f64.powf(y)), 10.5, Font::Regular, t.muted);
    }
    // The names keep clear of each other: the lower ones move down.
    let mut order: Vec<usize> = (0..spot.len()).collect();
    order.sort_by(|i, j| spot[*j].2.total_cmp(&spot[*i].2));
    let mut taken: Vec<(f32, f32)> = Vec::new();
    for i in order {
        let (p, x, y) = spot[i];
        let at = place(ui, x, y);
        let good = p.day.hours <= 24.0;
        let c = if good { t.series_strong } else { t.warning };
        ui.canvas.fill_circle(at.0, at.1, 13.0, c.with_alpha(0.2));
        ui.canvas.fill_circle(at.0, at.1, 7.0, c);
        let name = tr_dyn(p.name);
        let mut ly = at.1;
        while taken.iter().any(|q| (q.0 - at.0).abs() < 130.0 && (q.1 - ly).abs() < 15.0) {
            ly += 3.0;
        }
        taken.push((at.0, ly));
        let w = (ui.text_width(&name, 11.5, Font::Medium) + 6.0).min(170.0);
        let words = Rect::new(if ui.state.rtl { at.0 - 18.0 - w } else { at.0 + 18.0 }, ly - 8.0, w, 16.0);
        ui.label(words, &name, 11.5, Font::Medium, t.ink);
        let day = if good { duration(p.day.hours) } else { tr("over a day") };
        let tip = format!("{name}\n{}: {}\n{}: {}\n{}: {day}", tr("Tokens per second"), small(p.speed), tr("Energy per token"), energy(p.watts / p.speed), tr("Work a day"));
        ui.tooltip(Rect::new(at.0 - 13.0, at.1 - 13.0, 26.0, 26.0), tip.clone());
        ui.tooltip(words, tip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amounts_keep_digits_that_mean_something() {
        assert_eq!([small(0.0), small(1234.4), small(12.34), small(0.01234), small(0.0000123)], ["0", "1234", "12.3", "0.0123", "0.0000123"].map(String::from));
        assert_eq!(energy(0.000_018), "18.0 µJ");
        assert_eq!(mass(0.0021), "2.10 mg");
        assert_eq!((number("0,5"), number("x"), number("-1")), (Some(0.5), None, None));
    }

    /// Every machine class has its power, and measuring the small test model gives real speeds.
    #[test]
    fn machines_are_known_and_the_speed_is_measured() {
        assert!(TARGETS.iter().all(|m| POWER.iter().any(|p| p.0 == m.id)));
        let s = measure(&parts::tiny_engine(), &crate::jobs::Progress::default()).unwrap();
        assert!(s.read > 0.0 && s.write > 0.0);
    }
}
