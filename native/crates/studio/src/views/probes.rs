//! Probes: a small classifier trained on the states of every layer says where a property can be
//! read. It is held against luck (shuffled labels) and against the words alone (no model), its
//! mistakes are shown one by one, and the direction it found is pushed into the model to see
//! whether the model uses it at all.

use std::sync::Arc;

use modeldive_analysis::{probe_fit, probe_more};
use modeldive_core::{obj, Json};
use modeldive_engine::measure2::{self, Used};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative3::{p_value, PERMUTATIONS};
use super::creative5::depth_parts::{model_name, numbers, pct, say, warn};
use super::probe::{need_probe, Probe};
use super::{empty, error, header, working, ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::table::{Column, Table, Value};
use crate::components::{act, open_in_menu, open_in_width, pill_width, segmented_strip, small_pill};
use crate::jobs::{Job, Progress, Stream};
use crate::lang::{digits, mark, tr, trf};
use crate::util::ltr;
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

const POSITIVE: &str = "I loved every minute of this film.
What a wonderful, generous host she was.
The food was delicious and the staff were kind.
This is the best book I have read all year.
The concert was a joy from start to finish.
Our holiday was perfect and relaxing.
He gave a brilliant, moving speech.
The new phone is fast, light and beautiful.
I am so happy with how the garden turned out.
The children had a fantastic time at the park.
That was a delightful surprise.
The team played superbly and deserved the win.
Thank you, this gift is lovely.
The hotel room was spotless and comfortable.
She has a warm and cheerful laugh.
The museum was fascinating and well organised.";

const NEGATIVE: &str = "I hated every minute of this film.
What a rude, careless host she was.
The food was cold and the staff were unkind.
This is the worst book I have read all year.
The concert was a bore from start to finish.
Our holiday was a stressful disaster.
He gave a dull, confusing speech.
The new phone is slow, heavy and ugly.
I am so upset with how the garden turned out.
The children had a miserable time at the park.
That was a horrible surprise.
The team played terribly and deserved to lose.
Sorry, but this gift is awful.
The hotel room was filthy and uncomfortable.
She has a cold and bitter laugh.
The museum was boring and badly organised.";

const PAST: &str = "She walked to the station.
They finished the bridge in June.
He kept the letters in a tin.
The rain stopped before noon.
We ate at the corner table.
The train left without them.
I found the key under the mat.
The choir sang two songs.
He painted the door green.
The baker opened at six.
They laughed at the old story.
She wrote her name on the box.";

const PRESENT: &str = "She walks to the station.
They finish the bridge in June.
He keeps the letters in a tin.
The rain stops before noon.
We eat at the corner table.
The train leaves without them.
I find the key under the mat.
The choir sings two songs.
He paints the door green.
The baker opens at six.
They laugh at the old story.
She writes her name on the box.";

const QUESTION: &str = "Is the station open today?
Have they finished the bridge?
Did he keep the letters?
Will the rain stop before noon?
Can we eat at the corner table?
Has the train left already?
Where did you find the key?
Who sang the second song?
Why is the door green?
When does the baker open?
Do they know the old story?
Is that her name on the box?";

const STATEMENT: &str = "The station is open today.
They have finished the bridge.
He did keep the letters.
The rain will stop before noon.
We can eat at the corner table.
The train has left already.
You found the key over there.
The boy sang the second song.
The door is green now.
The baker opens in the morning.
They know the old story.
That is her name on the box.";

const FRENCH: &str = "La gare est ouverte aujourd'hui.
Ils ont fini le pont en juin.
Il garde les lettres dans une boîte.
La pluie cesse avant midi.
Nous mangeons à la table du coin.
Le train est parti sans eux.
J'ai trouvé la clé sous le tapis.
Le chœur chante deux chansons.
Il peint la porte en vert.
Le boulanger ouvre à six heures.
Ils rient de la vieille histoire.
Elle écrit son nom sur la boîte.";

/// Ready sets: name, what the examples share, with it, without it.
const SETS: [(&str, &str, &str, &str); 4] = [
    (mark("Feeling"), "positive sentiment", POSITIVE, NEGATIVE),
    (mark("Tense"), "past tense", PAST, PRESENT),
    (mark("Questions"), "question", QUESTION, STATEMENT),
    (mark("Language"), "French", FRENCH, PRESENT),
];

const TABS: [&str; 3] = [mark("Where it can be read"), mark("Example by example"), mark("Does the model use it")];
const TAB_KEYS: [&str; 3] = ["layers", "examples", "use"];
const PLACES: [&str; 2] = [mark("at the last token"), mark("averaged over the text")];
const PLACE_KEYS: [&str; 2] = ["last", "mean"];
/// How strongly the probe is held back from fitting its examples.
const HOLDS: [f64; 4] = [0.1, 1.0, 10.0, 100.0];

#[derive(Clone, Debug)]
enum ProbeMsg {
    /// States read for example i of n.
    Read(usize, usize),
    Layer(usize, probe_fit::Fit),
    /// The same probe given only which words occur.
    Words(probe_fit::Fit),
    /// Shuffles done in the permutation test at the best layer.
    Shuffled(usize),
    Permutation(probe_fit::Permutation),
    /// Held-out score of every example at the best layer, and the push along the direction found.
    Best(usize, Vec<f64>, Arc<Vec<f32>>),
    Failed(String),
}

pub struct Probes {
    name: String,
    yes: String,
    no: String,
    place: usize,
    hold: f64,
    tab: usize,
    stream: Option<Stream<ProbeMsg>>,
    fits: Vec<(usize, probe_fit::Fit)>,
    words: Option<probe_fit::Fit>,
    /// What the shown results were made from.
    texts: Vec<(String, bool)>,
    scores: Option<(usize, Vec<f64>, Arc<Vec<f32>>)>,
    uses: Option<Job<(usize, Used, Vec<String>)>>,
    use_next: bool,
    read: (usize, usize),
    layers: usize,
    error: Option<String>,
    start_next: bool,
    hover: Option<usize>,
    /// Shuffles done, and the finished permutation test at the best layer.
    shuffled: usize,
    permutation: Option<probe_fit::Permutation>,
    /// Accuracy of always naming the larger side.
    baseline: f64,
    table: Table,
}

impl Default for Probes {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_PROBES_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(2);
        Probes { name: SETS[0].1.into(), yes: POSITIVE.into(), no: NEGATIVE.into(), place: 0, hold: 1.0, tab, stream: None, fits: Vec::new(), words: None, texts: Vec::new(), scores: None, uses: None, use_next: false, read: (0, 0), layers: 0, error: None, start_next: false, hover: None, shuffled: 0, permutation: None, baseline: 0.5, table: Table::default() }
    }
}

/// Non-empty lines.
fn lines(s: &str) -> Vec<String> {
    s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
}

fn layer_name(l: usize) -> String {
    if l == 0 {
        tr("embeddings")
    } else {
        trf("layer {}", &[&(l - 1)])
    }
}

/// The state of every layer (embeddings first) for each text, at its last token or averaged.
fn read_states(p: &Probe, texts: &[String], mean: bool, each: &mut dyn FnMut(usize) -> bool) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let mut out = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        let (states, n): (Vec<Vec<f32>>, usize) = match p {
            Probe::Llm(e) => {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
                if ids.is_empty() {
                    return Err(tr("An example produced no tokens."));
                }
                let got = modeldive_engine::inspect::probe(&e.model, &ids, &Default::default(), modeldive_engine::model::Record { states: true, ..Default::default() }).map_err(|x| x.to_string())?;
                (got.states, ids.len())
            }
            Probe::Enc(e) => {
                let got = e.forward(text, None, true).map_err(|x| x.to_string())?;
                let n = got.encoding.ids.len();
                (got.states, n)
            }
            Probe::S2s(_) => return Err(tr("Probes read language models and encoders.")),
        };
        out.push(
            states
                .iter()
                .map(|s| {
                    let d = s.len() / n.max(1);
                    if !mean {
                        return s[(n - 1) * d..n * d].to_vec();
                    }
                    // The first token is a start mark in most models: its state dwarfs the rest.
                    let from = usize::from(n > 1);
                    let mut m = vec![0f32; d];
                    s[from * d..n * d].chunks_exact(d).for_each(|r| m.iter_mut().zip(r).for_each(|(a, b)| *a += b / (n - from) as f32));
                    m
                })
                .collect(),
        );
        if !each(i) {
            return Err(tr("Stopped."));
        }
    }
    Ok(out)
}

/// The probe's direction in the model's own space, as long as the two sides lie apart along it.
fn push_of(xs: &[&[f32]], labels: &[bool], fit: &probe_fit::Probe) -> Vec<f32> {
    let raw: Vec<f64> = fit.scale.iter().zip(&fit.weights).map(|(s, w)| w / s.max(1e-12)).collect();
    let len = raw.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let side = |want: bool| {
        let v: Vec<f64> = xs.iter().zip(labels).filter(|(_, l)| **l == want).map(|(x, _)| x.iter().zip(&raw).map(|(a, b)| f64::from(*a) * b / len).sum()).collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    let gap = side(true) - side(false);
    raw.iter().map(|v| (v / len * gap) as f32).collect()
}

/// Where the property can be read, as one picture: the accuracy on examples not seen as a line
/// over the layers with its 95% interval as a band around it, the shuffled-label control and the
/// words-alone score to hold it against, and the best layer marked. `curves` is accuracy, low,
/// high and control, in percent, with gaps where a layer is not trained yet. Returns the layer
/// pointed at.
fn read_curve(ui: &mut Ui, r: Rect, curves: [&[f32]; 4], words: f32, best: usize, name: &dyn Fn(usize) -> String) -> Option<usize> {
    let t = ui.theme.clone();
    let [acc, lo, hi, ctl] = curves;
    let n = acc.len();
    let plot = r.pad(36.0, 26.0, 14.0, 22.0);
    if n < 2 || plot.w < 40.0 || plot.h < 40.0 {
        return None;
    }
    let rtl = ui.state.rtl;
    let px = |i: usize| { let u = i as f32 / (n - 1) as f32; plot.x + plot.w * if rtl { 1.0 - u } else { u } };
    let py = |v: f32| plot.bottom() - (v / 100.0).clamp(0.0, 1.0) * plot.h;
    for v in [0.0, 50.0, 100.0] {
        ui.canvas.line(plot.x, py(v), plot.right(), py(v), 1.0, if v == 50.0 { t.axis.with_alpha(0.5) } else { t.grid });
        ui.label_center(Rect::new(plot.x - 36.0, py(v) - 7.0, 32.0, 14.0), &digits(&format!("{v:.0}")), 10.5, Font::Regular, t.muted);
    }
    // The interval, as a band between its two edges wherever both are known.
    for i in 1..n {
        if [lo[i - 1], lo[i], hi[i - 1], hi[i]].iter().all(|v| v.is_finite()) {
            let (a, b, c, d) = ((px(i - 1), py(hi[i - 1])), (px(i), py(hi[i])), (px(i), py(lo[i])), (px(i - 1), py(lo[i - 1])));
            ui.canvas.fill_triangle([a, b, c], t.series.with_alpha(0.16));
            ui.canvas.fill_triangle([a, c, d], t.series.with_alpha(0.16));
        }
    }
    let line = |ui: &mut Ui, v: &[f32], w: f32, c: Color| {
        for i in 1..n {
            if v[i - 1].is_finite() && v[i].is_finite() {
                ui.canvas.line(px(i - 1), py(v[i - 1]), px(i), py(v[i]), w, c);
            }
        }
    };
    line(ui, ctl, 1.4, t.muted);
    if words.is_finite() {
        let mut x = plot.x;
        while x < plot.right() {
            ui.canvas.line(x, py(words), (x + 7.0).min(plot.right()), py(words), 1.5, t.palette[1]);
            x += 12.0;
        }
    }
    line(ui, acc, 2.4, t.series_strong);
    for i in (0..n).filter(|i| acc[*i].is_finite() && n <= 64) {
        ui.canvas.fill_circle(px(i), py(acc[i]), 3.0, t.series_strong);
    }
    if best < n && acc[best].is_finite() {
        let (x, y) = (px(best), py(acc[best]));
        ui.canvas.line(x, y, x, plot.bottom(), 1.2, t.warning.with_alpha(0.6));
        ui.canvas.fill_circle(x, y, 5.0, t.warning);
        ui.canvas.stroke_circle(x, y, 9.0, 1.6, t.warning.with_alpha(0.7));
    }
    // What the marks are, in a row over the plot.
    let mut lx = 0.0;
    for (kind, c, text) in [(0, t.series_strong, tr("held-out accuracy")), (3, t.series.with_alpha(0.3), tr("95% interval")), (1, t.muted, tr("shuffled labels")), (2, t.palette[1], tr("words alone"))] {
        let w = ui.text_width(&text, 11.0, Font::Regular) + 34.0;
        if lx + w > plot.w {
            break;
        }
        let at = ui.at(plot, lx, w, r.y, 16.0);
        let (x0, x1) = if rtl { (at.right() - 18.0, at.right()) } else { (at.x, at.x + 18.0) };
        if kind == 3 {
            ui.canvas.fill_round_rect(Rect::new(x0, at.y + 3.0, 18.0, 10.0), 2.0, c);
        } else if kind == 2 {
            ui.canvas.line(x0, at.y + 8.0, x0 + 7.0, at.y + 8.0, 1.5, c);
            ui.canvas.line(x0 + 11.0, at.y + 8.0, x1, at.y + 8.0, 1.5, c);
        } else {
            ui.canvas.line(x0, at.y + 8.0, x1, at.y + 8.0, if kind == 0 { 2.4 } else { 1.4 }, c);
        }
        ui.label(ui.at(at, 24.0, w - 24.0, at.y, 16.0), &text, 11.0, Font::Regular, t.ink2);
        lx += w + 8.0;
    }
    // The layers named under the plot: as many as have room.
    let every = ((n as f32 * 70.0 / plot.w).ceil() as usize).max(1);
    for i in (0..n).step_by(every) {
        ui.label_center(Rect::new(px(i) - 40.0, plot.bottom() + 5.0, 80.0, 14.0), &name(i), 10.5, Font::Regular, t.muted);
    }
    let (mx, my) = ui.input.mouse;
    if !plot.contains(mx, my) {
        return None;
    }
    let u = ((mx - plot.x) / plot.w).clamp(0.0, 1.0);
    let i = ((if rtl { 1.0 - u } else { u }) * (n - 1) as f32).round() as usize;
    ui.canvas.line(px(i), plot.y, px(i), plot.bottom(), 1.0, t.ink2.with_alpha(0.4));
    if acc[i].is_finite() {
        ui.canvas.fill_circle(px(i), py(acc[i]), 4.5, t.series_strong);
    }
    Some(i)
}

fn percent(v: f64) -> String {
    ltr(digits(&format!("{:.0}%", v * 100.0)))
}

impl Probes {
    fn clear(&mut self) {
        self.fits.clear();
        self.words = None;
        self.scores = None;
        self.uses = None;
        self.shuffled = 0;
        self.permutation = None;
        self.error = None;
    }
    fn start(&mut self, e: Probe, model: String) {
        let (yes, no) = (lines(&self.yes), lines(&self.no));
        self.clear();
        if yes.len() < 4 || no.len() < 4 {
            self.error = Some(tr("Give at least four examples on each side."));
            return;
        }
        self.layers = match &e {
            Probe::Llm(e) => e.model.layers() + 1,
            _ => 0,
        };
        self.baseline = yes.len().max(no.len()) as f64 / (yes.len() + no.len()) as f64;
        self.texts = yes.iter().map(|t| (t.clone(), true)).chain(no.iter().map(|t| (t.clone(), false))).collect();
        let (name, mean, hold) = (self.name.clone(), self.place == 1, self.hold);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    if let Err(x) = work(&e, &yes, &no, (&name, &model), (mean, hold), send, p) {
                        send(ProbeMsg::Failed(x));
                    }
                },
                ProbeMsg::Failed,
            )
            .named(&tr("Training probes")),
        );
    }
    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                ProbeMsg::Read(i, n) => self.read = (i, n),
                ProbeMsg::Layer(l, f) => self.fits.push((l, f)),
                ProbeMsg::Words(f) => self.words = Some(f),
                ProbeMsg::Shuffled(i) => self.shuffled = i,
                ProbeMsg::Permutation(p) => self.permutation = Some(p),
                ProbeMsg::Best(l, s, d) => self.scores = Some((l, s, d)),
                ProbeMsg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }
    fn best(&self) -> Option<&(usize, probe_fit::Fit)> {
        self.fits.iter().max_by(|a, b| a.1.held_out_accuracy.total_cmp(&b.1.held_out_accuracy).then(b.0.cmp(&a.0)))
    }
    fn best_binomial_p(&self, f: &probe_fit::Fit) -> f64 {
        let m = self.fits.len().max(self.layers).max(1) as f64;
        (probe_fit::binomial_p_with_baseline(f.correct, f.total, self.baseline) * m).min(1.0)
    }
    fn used(&self) -> Option<&(usize, Used, Vec<String>)> {
        self.uses.as_ref()?.result.as_ref()?.as_ref().ok()
    }
    fn start_use(&mut self, p: &Probe) {
        let (Probe::Llm(e), Some((l, _, push))) = (p, &self.scores) else { return };
        let (e, push) = (e.clone(), push.clone());
        // The embeddings themselves cannot be pushed; the first layer is the nearest place.
        let layer = l.saturating_sub(1);
        let texts = self.texts.clone();
        self.uses = Some(Job::spawn_model(move |j| {
            let side = |want: bool| -> Vec<Vec<u32>> { texts.iter().filter(|t| t.1 == want).map(|t| e.tokenizer.with_start(e.tokenizer.encode(&t.0))).filter(|v| !v.is_empty()).collect() };
            let u = measure2::used(&e.model, &side(true), &side(false), layer, &push, 4, &|k| j.set(k as f32, "")).map_err(|x| x.to_string())?;
            let words = u.gained.iter().map(|g| super::learning::shown(&e.tokenizer.decode(&[g.0], false))).collect();
            Ok((layer, u, words))
        }));
    }
    /// What the probes say, and whether it is a warning.
    fn verdict(&self) -> Option<(String, bool)> {
        let (l, f) = self.best()?;
        let p = self.permutation.as_ref().map_or_else(|| self.best_binomial_p(f), |p| p.p);
        if p >= 0.05 {
            return Some((trf("No layer tells the two sides apart better than luck does (best {}, p = {}). Give more examples, or the model does not hold this property.", &[&percent(f.held_out_accuracy), &p_value(p)]), true));
        }
        if let Some(w) = self.words.as_ref().filter(|w| w.held_out_accuracy >= f.held_out_accuracy - 0.02) {
            return Some((trf("The words alone tell the two sides apart as well ({}) as the model's states do ({}), so this does not show that the model understands the property. Use examples that share their words.", &[&percent(w.held_out_accuracy), &percent(f.held_out_accuracy)]), true));
        }
        Some((trf("The property can be read best at {}: {} right on examples the probe never saw, against {} with shuffled labels.", &[&layer_name(*l), &percent(f.held_out_accuracy), &percent(f.control_accuracy)]), false))
    }
}

/// What pushing along the direction did, in a sentence.
fn use_verdict(u: &Used) -> (String, bool) {
    let share = |after: f64| (u.gap - after) / u.gap.max(1e-12);
    let (mine, luck) = (share(u.pushed), share(u.random));
    if u.gap < 0.01 {
        (tr("The two sides lead to nearly the same next words, so this cannot show whether the model uses the direction. Try examples that stop in the middle of a sentence."), true)
    } else if mine > luck + 0.05 && mine > 0.05 {
        (trf("The model uses this direction: a push along it closes {} of the distance between what follows the two sides; a random push of the same size closes {}.", &[&pct(mine), &pct(luck)]), false)
    } else {
        (trf("The property can be read here, but the model does not seem to use this direction: a push along it closes {} of the distance between what follows the two sides, and a random push {}.", &[&pct(mine), &pct(luck)]), true)
    }
}

/// The whole training run.
fn work(e: &Probe, yes: &[String], no: &[String], (name, model): (&str, &str), (mean, hold): (bool, f64), send: &dyn Fn(ProbeMsg) -> bool, p: &Progress) -> Result<(), String> {
    let texts: Vec<String> = yes.iter().chain(no).cloned().collect();
    let labels: Vec<bool> = (0..texts.len()).map(|i| i < yes.len()).collect();
    let n = texts.len();
    let table = probe_more::word_table(&texts);
    send(ProbeMsg::Words(probe_fit::fit(&table.iter().map(Vec::as_slice).collect::<Vec<_>>(), &labels, 5, hold, 0x5EED)));
    let states = read_states(e, &texts, mean, &mut |i| {
        p.set(0.5 * (i + 1) as f32 / n as f32, trf("Reading hidden states: {} of {}", &[&(i + 1), &n]));
        send(ProbeMsg::Read(i + 1, n))
    })?;
    let layers = states.first().map_or(0, Vec::len);
    if layers == 0 {
        return Err(tr("No layer states were recorded."));
    }
    let at = |l: usize| -> Vec<&[f32]> { states.iter().map(|s| s[l].as_slice()).collect() };
    let mut best = (0usize, probe_fit::Fit::default());
    for l in 0..layers {
        p.set(0.5 + 0.3 * (l + 1) as f32 / layers as f32, trf("Training the probe at layer {} of {}", &[&l, &(layers - 1)]));
        let f = probe_fit::fit(&at(l), &labels, 5, hold, 0x5EED);
        if f.held_out_accuracy > best.1.held_out_accuracy {
            best = (l, f.clone());
        }
        if !send(ProbeMsg::Layer(l, f)) {
            return Ok(());
        }
    }
    let xs = at(best.0);
    let full = probe_fit::train(&xs, &labels, hold);
    let push = Arc::new(push_of(&xs, &labels, &full));
    send(ProbeMsg::Best(best.0, probe_more::held_out_scores(&xs, &labels, 5, hold), push));
    // Is the best layer better than luck? Refit every layer with shuffled labels and keep the
    // best of each shuffle, which allows for having chosen the best of all the layers.
    let all: Vec<Vec<&[f32]>> = (0..layers).map(at).collect();
    let perm = probe_fit::permutation_test_best(&all, &labels, 5, hold, PERMUTATIONS, 0xC0FFEE, &mut |i| {
        p.set(0.8 + 0.2 * i as f32 / PERMUTATIONS as f32, trf("Permutation test: {} of {} shuffles", &[&i, &PERMUTATIONS]));
        send(ProbeMsg::Shuffled(i))
    });
    if perm.null.len() < PERMUTATIONS {
        return Ok(());
    }
    let baseline = probe_fit::majority_baseline(&labels);
    let raw_binom = probe_fit::binomial_p_with_baseline(best.1.correct, best.1.total, baseline);
    let binom = (raw_binom * layers as f64).min(1.0);
    send(ProbeMsg::Permutation(perm.clone()));
    let mut rec = crate::results::Record::new("probe", model, name, vec![("best layer".into(), best.0 as f64), ("held-out accuracy".into(), best.1.held_out_accuracy), ("interval low".into(), best.1.low), ("interval high".into(), best.1.high), ("control accuracy".into(), best.1.control_accuracy), ("majority baseline".into(), baseline), ("examples".into(), n as f64), ("correct".into(), best.1.correct as f64), ("permutation p".into(), perm.p), ("binomial p".into(), binom)]);
    // The direction in the model's own space, for the 3-D world's features room.
    let dir: Vec<Json> = full.scale.iter().zip(&full.weights).map(|(s, w)| Json::from(((w / s.max(1e-12)) as f32) as f64)).collect();
    rec.detail = obj! { "property" => name, "folds" => 5, "lambda" => hold, "read_at" => PLACE_KEYS[usize::from(mean)], "layers_tested" => layers as i64, "majority_baseline" => baseline, "permutations" => PERMUTATIONS, "raw_binomial_p" => raw_binom, "null" => Json::Array(perm.null.iter().map(|&v| Json::from(v)).collect()), "direction" => Json::Array(dir) };
    crate::results::append(&rec);
    Ok(())
}

impl View for Probes {
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Probes")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Train a linear probe at every layer: where can a property be read from the hidden states?")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        matches!(kind, ModelKind::TextGeneration | ModelKind::Encoder | ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.start_next || self.use_next || self.uses.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn reset(&mut self) {
        self.stream = None;
        self.clear();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Linear probes for \"{}\" ({} vs {} examples, 5-fold held-out accuracy, read {}, shuffled-label control).", self.name, lines(&self.yes).len(), lines(&self.no).len(), PLACES[self.place]);
        for (l, f) in &self.fits {
            s += &format!(" {}: {:.0}% [{:.0}–{:.0}%], control {:.0}%.", layer_name(*l), f.held_out_accuracy * 100.0, f.low * 100.0, f.high * 100.0, f.control_accuracy * 100.0);
        }
        if let Some((l, f)) = self.best() {
            s += &format!(" Best: {} at {:.1}%; Bonferroni-adjusted binomial p against majority baseline ({:.0}%): {}.", layer_name(*l), f.held_out_accuracy * 100.0, self.baseline * 100.0, p_value(self.best_binomial_p(f)));
        }
        if let Some(w) = &self.words {
            s += &format!(" The words alone, without the model: {:.0}%.", w.held_out_accuracy * 100.0);
        }
        if let Some(p) = &self.permutation {
            s += &format!(" Permutation test of the best layer ({} label shuffles, each scored by its best of {} layers): p = {}.", p.null.len(), self.fits.len().max(1), p_value(p.p));
        }
        if let Some((v, _)) = self.verdict() {
            s += &format!(" {v}");
        }
        if let Some((_, scores, _)) = &self.scores {
            let wrong: Vec<&str> = self.texts.iter().zip(scores).filter(|(t, s)| (**s > 0.0) != t.1).map(|(t, _)| t.0.as_str()).collect();
            s += &format!(" Examples it got wrong: {}.", if wrong.is_empty() { "none".into() } else { wrong.join(" | ") });
        }
        if let Some((l, u, w)) = self.used() {
            s += &format!(" Pushing the texts without it along the direction at layer {l}: {} Words that gained most: {}.", use_verdict(u).0, w.join(", "));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! {
            "property" => self.name.clone(), "running" => self.stream.is_some(), "error" => self.error.clone(),
            "read_at" => PLACE_KEYS[self.place], "held_back" => self.hold,
            "verdict" => self.verdict().map(|v| v.0),
            "majority_baseline" => self.baseline,
            "words_alone" => self.words.as_ref().map(|w| w.held_out_accuracy),
            "best_layer" => self.best().map(|b| Json::from(b.0 as i64)).unwrap_or(Json::Null),
            "best_accuracy" => self.best().map(|b| b.1.held_out_accuracy),
            "binomial_p" => self.best().map(|b| Json::from(self.best_binomial_p(&b.1))).unwrap_or(Json::Null),
            "permutation" => self.permutation.as_ref().map(|p| obj! { "p" => p.p, "shuffles" => p.null.len(), "observed" => p.observed, "null" => Json::Array(p.null.iter().map(|&v| Json::from(v)).collect()) }).unwrap_or(Json::Null),
            "layers" => Json::Array(self.fits.iter().map(|(l, f)| obj! { "layer" => *l as i64, "name" => layer_name(*l), "held_out_accuracy" => f.held_out_accuracy, "correct" => f.correct, "total" => f.total, "interval_95" => Json::Array(vec![Json::from(f.low), Json::from(f.high)]), "train_accuracy" => f.train_accuracy, "control_accuracy" => f.control_accuracy }).collect()),
            "examples" => self.scores.as_ref().map(|(_, s, _)| Json::Array(self.texts.iter().zip(s).map(|(t, s)| obj! { "text" => t.0.clone(), "has_it" => t.1, "score" => *s, "right" => (*s > 0.0) == t.1 }).collect())),
            "use" => self.used().map(|(l, u, w)| obj! { "layer" => *l, "distance" => u.gap, "distance_pushed" => u.pushed, "distance_random_push" => u.random, "verdict" => use_verdict(u).0, "gained" => Json::Array(w.iter().zip(&u.gained).map(|(w, g)| obj! { "token" => w.clone(), "chance_before" => g.1, "chance_after" => g.2 }).collect()) }),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let data = object(&[("best_layer", ty("integer", "0 is the embeddings, 1 the first layer.")), ("best_accuracy", ty("number", "Held out.")), ("words_alone", ty("number", "The same probe given only which words occur.")), ("layers", array_of(ty("object", "layer, held_out_accuracy, interval_95, train_accuracy, control_accuracy"), "Every layer.")), ("examples", array_of(ty("object", "text, has_it, score, right"), "Held-out score of every example at the best layer.")), ("permutation", ty("object", "p, shuffles, observed, null")), ("use", ty("object", "distance, distance_pushed, distance_random_push, gained")), ("verdict", ty("string", "What it means."))]);
        vec![
            A::new("train", mark("Train probes"), "Read the hidden state at every layer for each example, then fit an L2 logistic-regression probe per layer (standardised features) and score it by 5-fold held-out accuracy with a 95% Wilson interval, a shuffled-label control and a probe that sees only the words. Default: 16 positive vs 16 negative sentences (sentiment). Then a permutation test of the best layer (99 label shuffles, each scored by the best of all the layers, p = (1 + shuffles at least as accurate) / 100) and an exact binomial test against guessing. The best layer goes to the results history (kind probe), with both p-values.")
                .str("property", "Name of the property (shown and stored).")
                .str("yes", "Examples with the property, one per line.")
                .str("no", "Examples without it, one per line.")
                .choice("read_at", "The last token's state, or the mean over the text.", &PLACE_KEYS)
                .num("hold", "How strongly the probe is held back from fitting its examples (the L2 weight, default 1).").range(0.0001, 10000.0)
                .long()
                .returns("data", data.clone()),
            A::new("use", mark("Test whether the model uses it"), "Language models, after training: push the examples without the property along the direction the probe found, at its best layer, and measure how much nearer the next-word chances come to those of the examples with it (KL divergence), against random pushes of the same size. Says which words gained most.").long().kinds(&["text-generation"]).returns("data", data),
            A::new("show", mark("Show layers, examples or use"), "Choose what the page shows.").choice("what", "layers, examples or use.", &TAB_KEYS).req(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "train" => {
                if let Some(v) = s("property") {
                    self.name = v;
                }
                if let Some(v) = s("yes") {
                    self.yes = v;
                }
                if let Some(v) = s("no") {
                    self.no = v;
                }
                if let Some(k) = s("read_at").and_then(|v| PLACE_KEYS.iter().position(|x| *x == v)) {
                    self.place = k;
                }
                if let Some(v) = args.get("hold").and_then(Json::as_f64) {
                    self.hold = v.clamp(1e-4, 1e4);
                }
                self.start_next = true;
                Some(format!("training probes for {} on {} + {} examples", self.name, lines(&self.yes).len(), lines(&self.no).len()))
            }
            "use" => {
                if self.scores.is_none() {
                    return Some("train the probes first".into());
                }
                self.tab = 2;
                self.use_next = true;
                Some("pushing the model along the direction".into())
            }
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| s("what").as_deref() == Some(k))?;
                Some(format!("showing {}", TABS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let body = header(ui, r, &tr("Probes"), &tr("A probe is a small classifier trained on what the model holds inside. Where it tells your two sets apart on examples it never saw, the property is there to be read."));
        let Some(p) = need_probe(ui, ctx, body) else { return };
        super::learning::roomy(ui, "probe-page", body, 520.0, |ui, body| self.page(ui, ctx, body, p));
    }
}

impl Probes {
    fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, p: Probe) {
        let running = self.stream.is_some();
        if running {
            ui.state.animating = true;
        }
        let body = self.inputs(ui, body, running);
        let fresh = self.fits.is_empty() && self.error.is_none();
        if (std::mem::take(&mut self.start_next) || fresh) && !running {
            self.start(p.clone(), model_name(ctx));
        }
        if let Some(e) = &self.error {
            return error(ui, body, &e.clone());
        }
        let (row, body) = body.take_top(40.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "probe-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        if self.fits.is_empty() {
            let (k, m) = self.stream.as_ref().map(|s| s.progress.get()).unwrap_or_default();
            return working(ui, body, &if m.is_empty() { trf("Reading hidden states: {} of {}", &[&self.read.0, &self.read.1]) } else { m }, k);
        }
        match self.tab {
            0 => self.draw_layers(ui, ctx, body),
            1 => self.draw_examples(ui, ctx, body),
            _ => self.draw_use(ui, ctx, body, &p),
        }
    }
}

impl Probes {
    fn inputs(&mut self, ui: &mut Ui, body: Rect, running: bool) -> Rect {
        let t = ui.theme.clone();
        let (strip, body) = body.take_top(34.0);
        let mut x = 0.0;
        for (name, prop, yes, no) in SETS {
            let s = tr(name);
            let w = pill_width(ui, &s);
            if x + w > strip.w {
                break;
            }
            modeldive_ui::audit::bind("train");
            if small_pill(ui, ui.at(strip, x, w, strip.y, 24.0), &s, self.yes == yes && self.no == no, None) && !running {
                (self.name, self.yes, self.no) = (prop.into(), yes.into(), no.into());
                self.start_next = true;
            }
            x += w + 6.0;
        }
        let h = if body.h < 420.0 { 46.0 } else { 78.0 };
        let (sets, body) = body.take_top(h + 28.0);
        let half = (sets.w - 12.0) / 2.0;
        ui.label(ui.at(sets, 0.0, half, sets.y, 16.0), &trf("With it ({})", &[&lines(&self.yes).len()]), 11.5, Font::Medium, t.ink2);
        ui.label(ui.at(sets, half + 12.0, half, sets.y, 16.0), &trf("Without it ({})", &[&lines(&self.no).len()]), 11.5, Font::Medium, t.ink2);
        act::text_area(ui, "train", id("probe-yes"), ui.at(sets, 0.0, half, sets.y + 18.0, h), &mut self.yes, &tr("One example per line"));
        act::text_area(ui, "train", id("probe-no"), ui.at(sets, half + 12.0, half, sets.y + 18.0, h), &mut self.no, &tr("One example per line"));
        let label = if running { tr("Stop") } else { tr("Train probes") };
        let bw = ui.button_width(&label).max(110.0);
        let places: Vec<String> = PLACES.iter().map(|p| tr(p)).collect();
        let mut holds = HOLDS.to_vec();
        if !holds.contains(&self.hold) {
            holds.push(self.hold);
            holds.sort_by(f64::total_cmp);
        }
        let hold_names: Vec<String> = holds.iter().map(|h| trf("held back {}", &[&ltr(digits(&h.to_string()))])).collect();
        let wide = |ui: &mut Ui, v: &[String]| v.iter().map(|n| ui.text_width(n, 13.0, Font::Regular)).fold(0.0, f32::max) + 40.0;
        let (pw, hw) = (wide(ui, &places), wide(ui, &hold_names));
        let (row, body) = body.take_top(42.0);
        if act::button(ui, "train", ui.at(row, 0.0, bw, row.y, 32.0), &label, if running { ButtonKind::Normal } else { ButtonKind::Primary }) {
            match self.stream.as_ref().filter(|_| running) {
                Some(s) => s.progress.cancel(),
                None => self.start_next = true,
            }
        }
        let x = bw + 8.0;
        if x + pw <= row.w {
            if let Some(i) = act::dropdown(ui, "train", id("probe-place"), ui.at(row, x, pw, row.y, 32.0), &places, self.place) {
                self.place = i;
                self.start_next = true;
            }
        }
        if x + pw + 8.0 + hw <= row.w {
            let at = ui.at(row, x + pw + 8.0, hw, row.y, 32.0);
            if let Some(i) = act::dropdown(ui, "train", id("probe-hold"), at, &hold_names, holds.iter().position(|h| *h == self.hold).unwrap_or(1)) {
                self.hold = holds[i];
                self.start_next = true;
            }
            ui.tooltip(at, tr("A probe that fits its examples too freely learns them by heart. A larger number holds it back."));
        }
        let from = x + pw + hw + 24.0;
        if let Some(s) = self.stream.as_ref().filter(|_| from + 120.0 < row.w && !self.fits.is_empty()) {
            let (k, msg) = s.progress.get();
            let c = t.muted;
            ui.label(ui.at(row, from, row.w - from, row.y + 4.0, 18.0), &msg, 11.5, Font::Regular, c);
            ui.progress(ui.at(row, from, row.w - from, row.y + 25.0, 3.0), k);
        }
        body
    }

    fn draw_layers(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let mut hover = self.hover;
        ui.scroll(id("probe-layers"), area, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            if let Some((v, bad)) = self.verdict().filter(|_| self.stream.is_none()) {
                y += if bad { warn(ui, line(y), &v) } else { say(ui, line(y), &v, t.ink) };
            }
            let Some((l, f)) = self.best().cloned() else { return 0.0 };
            let perm = match &self.permutation {
                Some(p) => ltr(digits(&p_value(p.p))),
                None => format!("{} / {}", self.shuffled, PERMUTATIONS),
            };
            // The four figures sit on the picture as chips.
            crate::components::stagecraft::chips(ui, Rect::new(a.x, y - 10.0, a.w, 44.0), 0.0, &[
                (format!("{} {}", tr("Best layer"), layer_name(l)), Some(t.warning), String::new()),
                (format!("{} {}", trf("Held-out accuracy ({} to {})", &[&percent(f.low), &percent(f.high)]), pct(f.held_out_accuracy)), Some(t.series), String::new()),
                (format!("{} {}", tr("The words alone"), self.words.as_ref().map(|w| pct(w.held_out_accuracy)).unwrap_or_default()), Some(t.palette[1]), String::new()),
                (format!("{} {}", tr("Chance of luck (p)"), perm), None, String::new()),
            ]);
            y += 34.0;
            let h = (area.bottom() - (y - a.y + area.y) - 40.0).max(190.0);
            let inner = ui.panel(Rect::new(a.x, y, a.w, h), &tr("Held-out accuracy by layer, in percent"));
            let n = self.layers.max(self.fits.len());
            let col = |g: &dyn Fn(&probe_fit::Fit) -> f64| -> Vec<f32> {
                let mut v = vec![f32::NAN; n];
                self.fits.iter().filter(|(l, _)| *l < n).for_each(|(l, f)| v[*l] = (g(f) * 100.0) as f32);
                v
            };
            let (acc, lo, hi, ctl) = (col(&|f| f.held_out_accuracy), col(&|f| f.low), col(&|f| f.high), col(&|f| f.control_accuracy));
            let words = self.words.as_ref().map_or(f32::NAN, |w| (w.held_out_accuracy * 100.0) as f32);
            hover = read_curve(ui, inner, [&acc, &lo, &hi, &ctl], words, l, &|i| layer_name(i));
            y += h + 8.0;
            let note = match hover.and_then(|h| self.fits.iter().find(|(l, _)| *l == h)) {
                Some((l, f)) => trf("{}: {} of {} right on examples not seen, {} on those it was trained on, {} with shuffled labels", &[&layer_name(*l), &f.correct, &f.total, &percent(f.train_accuracy), &percent(f.control_accuracy)]),
                None => tr("Every example is judged by a probe trained without it. Point at a layer for its numbers."),
            };
            let w = open_in_width(ui);
            ui.label(ui.at(a, 0.0, a.w - w - 10.0, y, 22.0), &note, 11.5, Font::Regular, t.muted);
            let layer = l.saturating_sub(1);
            let to = || Target::new().layer(layer);
            open_in_menu(ui, ctx, ui.at(a, a.w - w, w, y, 22.0), None, id("probe-open"), &[("Steering", to()), ("Logit lens", to()), ("Attention", to())]);
            y + 30.0 - a.y
        });
        self.hover = hover;
    }

    fn draw_examples(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let Some((l, scores, _)) = &self.scores else { return working(ui, area, &tr("Training the probes"), 0.0) };
        let t = ui.theme.clone();
        let right = |i: usize| (scores[i] > 0.0) == self.texts[i].1;
        let wrong = (0..scores.len()).filter(|i| !right(*i)).count();
        let text = if wrong == 0 { trf("At {} the probe is right about every example, each judged by a probe that never saw it.", &[&layer_name(*l)]) } else { trf("At {} the probe is wrong about {} of {} examples. What they share often says what the probe really learned.", &[&layer_name(*l), &wrong, &scores.len()]) };
        let used = say(ui, area, &text, t.ink);
        let cols = [Column::new(mark("Example"), 4.0), Column::new(mark("Truth"), 0.9), Column::new(mark("The probe says"), 1.1), Column::new(mark("How sure"), 0.9)];
        // Mistakes first, the surest ones on top.
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| right(*a).cmp(&right(*b)).then(scores[*b].abs().total_cmp(&scores[*a].abs())));
        let side = |yes: bool| if yes { tr("with it") } else { tr("without it") };
        self.table.draw(ui, ctx, "probe-examples", area.pad(0.0, used + 4.0, 0.0, 0.0), &cols, order.len(), 26.0, &|r, c| {
            let i = order[r];
            match c {
                0 => Value::Text(self.texts[i].0.clone()),
                1 => Value::Text(side(self.texts[i].1)),
                2 => Value::Text(if right(i) { side(scores[i] > 0.0) } else { trf("{} (wrong)", &[&side(scores[i] > 0.0)]) }),
                _ => { let p = 1.0 / (1.0 + (-scores[i].abs()).exp()); Value::Num(p, pct(p)) }
            }
        }, None);
    }

    fn draw_use(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, p: &Probe) {
        if !matches!(p, Probe::Llm(_)) {
            self.use_next = false;
            return empty(ui, area, &tr("Not for this kind of model"), &tr("An encoder writes nothing, so there is no next word to push. The first two tabs hold for it."));
        }
        if self.scores.is_none() {
            return working(ui, area, &tr("Training the probes"), 0.0);
        }
        let running = self.uses.as_ref().is_some_and(|j| j.result.is_none());
        if (std::mem::take(&mut self.use_next) || self.uses.is_none()) && !running {
            self.start_use(p);
        }
        let Some(job) = self.uses.as_mut() else { return };
        let k = job.progress.get().0;
        let (layer, u, words) = match job.done() {
            None => return working(ui, area, &tr("Pushing the model along the direction"), k),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(v)) => v,
        };
        let t = ui.theme.clone();
        ui.scroll(id("probe-use"), area, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            let (v, bad) = use_verdict(u);
            y += if bad { warn(ui, line(y), &v) } else { say(ui, line(y), &v, t.ink) };
            let n3 = |v: f64| ltr(digits(&format!("{v:.3}")));
            y += numbers(ui, line(y), &[(tr("Pushed after layer"), digits(&layer.to_string())), (tr("Distance before"), n3(u.gap)), (tr("After the push"), n3(u.pushed)), (tr("After a random push"), n3(u.random))]) + 8.0;
            let h = 52.0 + 26.0 * words.len().max(1) as f32;
            let inner = ui.panel(Rect::new(a.x, y, a.w, h), &tr("Next words that gained most from the push"));
            let top = u.gained.iter().map(|g| g.2).fold(1e-9, f32::max);
            for (i, (w, g)) in words.iter().zip(&u.gained).enumerate() {
                let yy = inner.y + i as f32 * 26.0;
                ui.label(ui.at(inner, 0.0, 130.0, yy, 22.0), &super::creative5::depth_parts::own(ui, w), 13.0, Font::Medium, t.ink);
                let room = (inner.w - 280.0).max(20.0);
                // Where the word stood and where the push carried it: two points and the way between.
                let track = ui.at(inner, 140.0, room, yy + 10.0, 2.0);
                ui.canvas.fill_round_rect(track, 1.0, t.grid);
                let place = |v: f32| if ui.state.rtl { track.right() - (v / top).clamp(0.0, 1.0) * track.w } else { track.x + (v / top).clamp(0.0, 1.0) * track.w };
                let (was, now) = (place(g.1), place(g.2));
                ui.canvas.line(was, yy + 11.0, now, yy + 11.0, 3.0, t.series.with_alpha(0.45));
                ui.canvas.fill_circle(was, yy + 11.0, 4.0, t.surface);
                ui.canvas.stroke_circle(was, yy + 11.0, 4.0, 1.5, t.muted);
                ui.canvas.fill_circle(now, yy + 11.0, 5.0, t.series);
                let (b, c) = (pct(f64::from(g.1)), pct(f64::from(g.2)));
                ui.label(ui.at(inner, inner.w - 130.0, 130.0, yy, 22.0), &if ui.state.rtl { format!("{c} ← {b}") } else { format!("{b} → {c}") }, 11.5, Font::Regular, t.ink2);
            }
            y += h + 12.0;
            y += say(ui, line(y), &tr("The distance is how differently the model goes on after the two sides (KL divergence, in nats). The texts without the property were pushed as far as the two sides lie apart along the probe's direction."), t.ink2);
            let w = open_in_width(ui);
            open_in_menu(ui, ctx, ui.at(a, 0.0, w, y, 22.0), None, id("probe-use-open"), &[("Steering", Target::new().layer(*layer)), ("Logit lens", Target::new().layer(*layer))]);
            y + 34.0 - a.y
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_push_joins_the_two_sides() {
        // Two sides apart by 2 along the first axis only: the push is that step.
        let xs: Vec<Vec<f32>> = (0..12).map(|i| vec![if i < 6 { 1.0 } else { -1.0 }, (i % 3) as f32]).collect();
        let labels: Vec<bool> = (0..12).map(|i| i < 6).collect();
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let p = push_of(&refs, &labels, &probe_fit::train(&refs, &labels, 1.0));
        assert!((p[0] - 2.0).abs() < 1e-3 && p[1].abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn states_match_the_older_reader_and_ready_sets_are_whole() {
        let e = Arc::new(crate::views::creative5::depth_parts::tiny_engine());
        let texts = vec!["ab ab".to_string(), "ba".to_string()];
        let old = crate::views::creative3::states_of(&e, &texts, &mut |_| true).unwrap();
        assert_eq!(read_states(&Probe::Llm(e), &texts, false, &mut |_| true).unwrap(), old);
        for (_, _, yes, no) in SETS {
            assert_eq!(lines(yes).len(), lines(no).len());
        }
    }
}
