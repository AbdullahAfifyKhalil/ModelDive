//! What-if lab: change a word of a prompt and measure what follows. One prompt, its edit and any
//! number of other words for the same place run through the model; each is compared with the
//! first by its next-word chances, by how far every layer's state moved, and by the text written
//! after it, scored word by word under both prompts. Eight ordinary words put in the same place
//! say how much any word there would move it. Text encoders have the same page without the
//! writing: their sentence vector and masked word are compared.

use std::sync::Arc;

use modeldive_analysis::probe_fit::wilson;
use modeldive_analysis::shift::{self as far, Shift};
use modeldive_core::{obj, Json};
use modeldive_engine::encoder::Encoder;
use modeldive_engine::inspect::{self, Flow, Sampling, Session};
use modeldive_engine::model::{softmax_vec, Controls, Record as Rec, Trace};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::super::probe::{need_probe, Probe};
use super::super::{ActionSpec, View};
use super::depth_parts::{self as parts, pct, short};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::stagecraft;
use crate::components::table::{Column, Table, Value};
use crate::components::{act, open_in_menu, open_in_width, segmented_strip};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::util::{self, visible};
use crate::workspace::Target;
use crate::{Ctx, Engine};

const TABS: [&str; 4] = [mark("Next word"), mark("Layer by layer"), mark("What it writes"), mark("Every word tried")];
const TAB_KEYS: [&str; 4] = ["next_word", "layers", "writing", "words"];
const ORDERS: [&str; 3] = [mark("Changed most"), mark("Top after A"), mark("Top after the edit")];
const ORDER_KEYS: [&str; 3] = ["change", "a", "b"];
const METERS: [&str; 3] = [mark("Direction"), mark("Distance"), mark("Next word so far")];
const METER_KEYS: [&str; 3] = ["direction", "distance", "next_word"];
/// Ordinary words of different kinds, put in the edited place as the control.
const ORDINARY: [&str; 8] = ["table", "river", "seven", "blue", "Monday", "music", "small", "window"];
/// The most words tried at once, the edit itself included.
const MOST: usize = 16;
/// Rows of the next-word list.
const ROWS: usize = 14;

/// A model that can be asked what follows a text, or what a text means to it.
#[derive(Clone)]
enum Asked {
    Llm(Arc<Engine>),
    Enc(Arc<Encoder>),
}

/// One prompt read by the model.
struct Read {
    ids: Vec<u32>,
    tokens: Vec<String>,
    /// Chances of every next token (of the masked word for an encoder; empty without one).
    probs: Vec<f32>,
    /// Per layer, the embedding first: tokens × width.
    states: Vec<Vec<f32>>,
    /// Per layer: the vector the answer is read from (the last token, or the sentence vector).
    point: Vec<Vec<f32>>,
    /// Per layer: the next-word chances if the model stopped there.
    lens: Vec<Vec<f32>>,
}

/// A token of a written text, with the log of its chance under both prompts.
#[derive(Clone, Debug)]
struct Scored {
    token: String,
    own: f64,
    other: f64,
}

/// One edited prompt beside the first.
#[derive(Clone, Default)]
struct Variant {
    text: String,
    word: String,
    shift: Option<Shift>,
    probs: Arc<Vec<f32>>,
    /// Per layer: (1 − cosine, distance over length, KL through the lens in nats).
    moved: Vec<(f64, f64, f64)>,
    /// Layers × kept tokens: 1 − cosine at every token the two prompts share.
    map: Vec<f32>,
    /// The shared tokens: (position in A, text).
    kept: Vec<(usize, String)>,
    written: String,
    /// How many written tokens are the same as after A before the first difference.
    agree: usize,
    /// A's text and this one's, scored under both prompts.
    scored: [Vec<Scored>; 2],
}

/// What ordinary words in the same place do: the yardstick.
#[derive(Clone, Default)]
struct Usual {
    js: Vec<f64>,
    end: Vec<f64>,
    /// Per layer, the mean of the three measures.
    moved: Vec<(f64, f64, f64)>,
}

enum Msg {
    First(Arc<Vec<f32>>, Vec<String>),
    Variant(usize, Box<Variant>),
    Usual(Usual),
    Writing(Option<usize>, String),
    Written(usize, usize, [Vec<Scored>; 2]),
    Sample(usize, String),
    Failed(String),
}

pub struct WhatIf {
    a: String,
    b: String,
    others: String,
    length: f32,
    temperature: f32,
    samples: usize,
    watch: String,
    tab: usize,
    order: usize,
    meter: usize,
    pick: usize,
    // What was measured.
    ran: Option<(String, String)>,
    first: Arc<Vec<f32>>,
    tokens: Vec<String>,
    wrote: String,
    variants: Vec<Variant>,
    usual: Option<Usual>,
    drawn: [Vec<String>; 2],
    drawn_for: usize,
    model: Option<Asked>,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    sample_next: bool,
    table: Table,
}

impl Default for WhatIf {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_WHATIF_TAB").ok().and_then(|v| TAB_KEYS.iter().position(|k| *k == v)).unwrap_or(0);
        WhatIf {
            a: "The doctor said that".into(),
            b: "The nurse said that".into(),
            others: "teacher, pilot, judge, robot".into(),
            length: 24.0,
            temperature: 0.8,
            samples: 8,
            watch: String::new(),
            tab,
            order: 0,
            meter: 0,
            pick: 0,
            ran: None,
            first: Arc::default(),
            tokens: Vec::new(),
            wrote: String::new(),
            variants: Vec::new(),
            usual: None,
            drawn: Default::default(),
            drawn_for: 0,
            model: None,
            stream: None,
            error: None,
            start_next: false,
            sample_next: false,
            table: Table::default(),
        }
    }
}

impl Asked {
    fn token(&self, i: u32) -> String {
        visible(&match self {
            Asked::Llm(e) => e.tokenizer.decode(&[i], false),
            Asked::Enc(e) => e.tokenizer.display(i),
        })
    }
    /// Run one text; `deep` keeps the states and the layer-by-layer chances.
    fn read(&self, text: &str, deep: bool) -> Result<Read, String> {
        if text.trim().is_empty() {
            return Err(tr("The prompt is empty."));
        }
        match self {
            Asked::Llm(e) => {
                let mut ids = e.tokenizer.with_start(e.tokenizer.encode(text));
                if ids.is_empty() {
                    return Err(tr("The prompt produced no tokens."));
                }
                ids.drain(..ids.len().saturating_sub(e.model.max_positions.max(2)));
                let mut trace = Trace::default();
                let logits = e.model.forward_last(&ids, &mut e.model.new_cache(), &Controls::default(), Rec { states: true, ..Rec::default() }, &mut trace).map_err(|x| x.to_string())?;
                let (v, d, n) = (e.model.vocab, e.model.hidden, ids.len());
                let probs = softmax_vec(&logits[logits.len() - v..]);
                let point: Vec<Vec<f32>> = trace.states.iter().filter(|s| s.len() >= n * d).map(|s| s[(n - 1) * d..n * d].to_vec()).collect();
                let lens = if deep { point.iter().map(|h| softmax_vec(&e.model.logits(h, 1))).collect() } else { Vec::new() };
                Ok(Read { tokens: ids.iter().map(|i| self.token(*i)).collect(), ids, probs, states: if deep { trace.states } else { Vec::new() }, point, lens })
            }
            Asked::Enc(e) => {
                let pass = e.forward(text, None, true).map_err(|x| x.to_string())?;
                let (ids, d) = (pass.encoding.ids.clone(), e.hidden);
                let n = ids.len();
                let hole = e.tokenizer.mask.and_then(|m| ids.iter().position(|i| *i == m));
                let at = |s: &Vec<f32>| hole.and_then(|h| e.vocab_logits(&s[h * d..(h + 1) * d], 1)).map(|l| softmax_vec(&l)).unwrap_or_default();
                let probs = pass.states.last().map(at).unwrap_or_default();
                let lens = if deep && hole.is_some() { pass.states.iter().map(at).collect() } else { Vec::new() };
                let point = pass.states.iter().map(|s| e.pool(s, n)).collect();
                Ok(Read { tokens: ids.iter().map(|i| self.token(*i)).collect(), ids, probs, states: pass.states, point, lens })
            }
        }
    }
}

/// `b` beside `a`: everything that needs no writing.
fn beside(a: &Read, b: &Read, text: &str, word: &str) -> Variant {
    let kl = |l: usize| match (a.lens.get(l), b.lens.get(l)) {
        (Some(x), Some(y)) if !x.is_empty() => far::shift(x, y, 1).kl,
        _ => f64::NAN,
    };
    let moved = a.point.iter().zip(&b.point).enumerate().map(|(l, (x, y))| {
        let (c, r) = far::moved(x, y);
        (c, r, kl(l))
    });
    let (head, tail) = far::align(&a.ids, &b.ids);
    let (na, nb) = (a.ids.len(), b.ids.len());
    // Edited tokens are compared one to one when there are as many on both sides.
    let same = na == nb;
    let pairs: Vec<(usize, usize)> = (0..na).filter_map(|i| if same || i < head { Some((i, i)) } else if i >= na - tail { Some((i, nb - (na - i))) } else { None }).collect();
    let mut map = Vec::with_capacity(pairs.len() * a.states.len());
    for (x, y) in a.states.iter().zip(&b.states) {
        let d = x.len() / na.max(1);
        map.extend(pairs.iter().map(|(i, j)| far::moved(&x[i * d..(i + 1) * d], &y[j * d..(j + 1) * d]).0 as f32));
    }
    Variant {
        text: text.into(),
        word: word.into(),
        shift: (!a.probs.is_empty() && a.probs.len() == b.probs.len()).then(|| far::shift(&a.probs, &b.probs, 8)),
        probs: Arc::new(b.probs.clone()),
        moved: moved.collect(),
        map,
        kept: pairs.iter().map(|(i, _)| (*i, a.tokens[*i].clone())).collect(),
        ..Default::default()
    }
}

/// The prompts to try: the edit, then its place filled with every other word. Each comes with
/// the words that were put in.
fn tries(a: &str, b: &str, others: &[String]) -> Vec<(String, String)> {
    let (before, _, new, after) = far::edit(a, b);
    let with = |w: &str| before.iter().copied().chain(std::iter::once(w)).chain(after.iter().copied()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    let mut out = vec![(b.to_string(), if new.is_empty() { tr("(left out)") } else { new.join(" ") })];
    for w in others {
        let text = with(w);
        if out.len() < MOST && text != a.split_whitespace().collect::<Vec<_>>().join(" ") && out.iter().all(|o| o.1 != *w) {
            out.push((text, w.clone()));
        }
    }
    out
}

/// The end of `ids` scored under `prompt`: the log of every written token's chance.
fn score(e: &Engine, prompt: &[u32], written: &[u32]) -> Result<Vec<f64>, String> {
    let ids: Vec<u32> = prompt.iter().chain(written).copied().collect();
    let all = inspect::score_text(&e.model, &ids, 0).map_err(|x| x.to_string())?;
    Ok(all[all.len() - written.len()..].iter().map(|x| x.0).collect())
}

struct Plan {
    a: String,
    b: String,
    others: Vec<String>,
    length: usize,
    model: String,
}

fn work(m: &Asked, plan: &Plan, send: &dyn Fn(Msg) -> bool, p: &crate::jobs::Progress) -> Result<(), String> {
    p.set(0.02, tr("Reading the first prompt"));
    let a = m.read(&plan.a, true)?;
    if !send(Msg::First(Arc::new(a.probs.clone()), a.tokens.clone())) {
        return Ok(());
    }
    let list = tries(&plan.a, &plan.b, &plan.others);
    let mut read = Vec::new();
    let mut edit = None;
    for (i, (text, word)) in list.iter().enumerate() {
        p.set(0.05 + 0.35 * i as f32 / list.len() as f32, trf("Reading prompt {} of {}", &[&(i + 1), &list.len()]));
        let r = m.read(text, true)?;
        let v = beside(&a, &r, text, word);
        if i == 0 {
            edit = v.shift;
        }
        read.push(r.ids);
        if !send(Msg::Variant(i, Box::new(v))) {
            return Ok(());
        }
    }
    // The yardstick: ordinary words in the same place.
    let plain: Vec<String> = ORDINARY.iter().map(|w| w.to_string()).collect();
    let mut usual = Usual::default();
    let mut n = 0.0;
    for (i, (text, _)) in tries(&plan.a, &plan.b, &plain).iter().skip(1).enumerate() {
        p.set(0.4 + 0.15 * i as f32 / ORDINARY.len() as f32, tr("Trying ordinary words in the same place"));
        let v = beside(&a, &m.read(text, true)?, text, "");
        usual.js.extend(v.shift.map(|s| s.js));
        usual.end.extend(v.moved.last().map(|x| x.0));
        usual.moved.resize(v.moved.len(), (0.0, 0.0, 0.0));
        n += 1.0;
        usual.moved.iter_mut().zip(&v.moved).for_each(|(s, x)| *s = (s.0 + x.0, s.1 + x.1, s.2 + x.2));
    }
    usual.moved.iter_mut().for_each(|s| *s = (s.0 / n, s.1 / n, s.2 / n));
    let mean = usual.js.iter().sum::<f64>() / usual.js.len().max(1) as f64;
    if !send(Msg::Usual(usual)) {
        return Ok(());
    }
    // What each prompt makes it write, and how likely each text is after the other prompt.
    if let Asked::Llm(e) = m {
        let write = |ids: &[u32], who: Option<usize>| {
            let mut so_far = Vec::new();
            modeldive_engine::memo::continue_greedy(&e.model, ids, plan.length, &e.tokenizer.eos, &mut |t| {
                so_far.push(t);
                send(Msg::Writing(who, e.tokenizer.decode(&so_far, true)))
            })
            .map_err(|x| x.to_string())
        };
        p.set(0.55, trf("Writing from prompt {} of {}", &[&1, &(list.len() + 1)]));
        let own = write(&a.ids, None)?;
        for (i, ids) in read.iter().enumerate() {
            p.set(0.55 + 0.45 * (i + 1) as f32 / (list.len() + 1) as f32, trf("Writing from prompt {} of {}", &[&(i + 2), &(list.len() + 1)]));
            let its = write(ids, Some(i))?;
            let agree = own.iter().zip(&its).take_while(|(x, y)| x == y).count();
            let pair = |text: &[u32], first: &[u32], second: &[u32]| -> Result<Vec<Scored>, String> {
                if text.is_empty() {
                    return Ok(Vec::new());
                }
                let (x, y) = (score(e, first, text)?, score(e, second, text)?);
                Ok(text.iter().zip(x.iter().zip(&y)).map(|(t, (o, r))| Scored { token: m.token(*t), own: *o, other: *r }).collect())
            };
            if !send(Msg::Written(i, agree, [pair(&own, &a.ids, ids)?, pair(&its, ids, &a.ids)?])) {
                return Ok(());
            }
        }
    }
    if let Some(s) = edit {
        let metrics = vec![("kl".into(), s.kl), ("total variation".into(), s.tv), ("top-1 changed".into(), f64::from(u8::from(s.top1_changed))), ("top-8 overlap".into(), s.overlap as f64), ("js bits".into(), s.js), ("js bits, ordinary word".into(), mean)];
        let mut rec = crate::results::Record::new("what-if", &plan.model, &short(&format!("{} → {}", plan.a, plan.b), 60), metrics);
        rec.detail = obj! { "a" => plan.a.clone(), "b" => plan.b.clone() };
        crate::results::append(&rec);
    }
    Ok(())
}

fn sampled(e: &Engine, prompts: [String; 2], n: usize, length: usize, temperature: f32, send: &dyn Fn(Msg) -> bool, p: &crate::jobs::Progress) -> Result<(), String> {
    for (side, text) in prompts.iter().enumerate() {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
        let mut s = Session::new(&e.model);
        for k in 0..n {
            p.set((side * n + k) as f32 / (2 * n) as f32, trf("Writing text {} of {}", &[&(side * n + k + 1), &(2 * n)]));
            // The same seeds on both sides, so the prompt is the only difference.
            let how = Sampling { temperature, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1000 + 7919 * k as u64, ..Sampling::default() };
            let mut out = Vec::new();
            s.generate(&ids, &how, length, &e.tokenizer.eos, |st| {
                out.push(st.token);
                if p.cancelled() { Flow::Stop } else { Flow::Continue }
            })
            .map_err(|x| x.to_string())?;
            if !send(Msg::Sample(side, e.tokenizer.decode(&out, true))) {
                return Ok(());
            }
        }
    }
    Ok(())
}

impl WhatIf {
    fn clear(&mut self) {
        self.ran = None;
        self.first = Arc::default();
        self.tokens.clear();
        self.wrote.clear();
        self.variants.clear();
        self.usual = None;
        self.drawn = Default::default();
        self.error = None;
        self.pick = 0;
    }
    fn start(&mut self, m: Asked, model: String) {
        self.clear();
        self.ran = Some((self.a.clone(), self.b.clone()));
        self.model = Some(m.clone());
        let plan = Plan { a: self.a.clone(), b: self.b.clone(), others: parts::list(Some(&Json::from(self.others.as_str()))).unwrap_or_default(), length: self.length.round() as usize, model };
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    if let Err(e) = work(&m, &plan, send, p) {
                        send(Msg::Failed(e));
                    }
                },
                Msg::Failed,
            )
            .named(&tr("What-if lab")),
        );
    }
    fn sample(&mut self) {
        let Some(Asked::Llm(e)) = self.model.clone() else { return };
        let (Some((a, _)), Some(v)) = (self.ran.clone(), self.variants.get(self.pick)) else { return };
        self.drawn = Default::default();
        self.drawn_for = self.pick;
        self.error = None;
        let (b, n, length, heat) = (v.text.clone(), self.samples.clamp(2, 50), self.length.round() as usize, self.temperature);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    if let Err(x) = sampled(&e, [a, b], n, length, heat, send, p) {
                        send(Msg::Failed(x));
                    }
                },
                Msg::Failed,
            )
            .named(&tr("What-if lab")),
        );
    }
    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::First(p, t) => {
                    self.first = p;
                    self.tokens = t;
                }
                Msg::Variant(i, v) => {
                    self.variants.truncate(i);
                    self.variants.push(*v);
                }
                Msg::Usual(u) => self.usual = Some(u),
                Msg::Writing(None, t) => self.wrote = t,
                Msg::Writing(Some(i), t) => {
                    if let Some(v) = self.variants.get_mut(i) {
                        v.written = t;
                    }
                }
                Msg::Written(i, agree, scored) => {
                    if let Some(v) = self.variants.get_mut(i) {
                        v.agree = agree;
                        v.scored = scored;
                    }
                }
                Msg::Sample(side, t) => self.drawn[side].push(t),
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }
    fn variant(&self) -> Option<&Variant> {
        self.variants.get(self.pick)
    }
    /// How far the chosen edit moved the answer, and what an ordinary word does there. For a text
    /// without next-word chances it is the sentence vector that moves.
    fn size(&self) -> Option<(f64, Option<f64>)> {
        let v = self.variant()?;
        let mean = |x: &[f64]| (!x.is_empty()).then(|| x.iter().sum::<f64>() / x.len() as f64);
        Some(match &v.shift {
            Some(s) => (s.js, self.usual.as_ref().and_then(|u| mean(&u.js))),
            None => (v.moved.last()?.0, self.usual.as_ref().and_then(|u| mean(&u.end))),
        })
    }
    /// The result in one sentence, and whether it means anything.
    fn verdict(&self) -> Option<(String, bool)> {
        let v = self.variant()?;
        let (it, usual) = self.size()?;
        let usual = usual?;
        let word = short(&v.word, 30);
        Some(if it < 1e-4 && usual < 1e-4 {
            (tr("Nothing in this place changes the answer: the model does not use it. Try a longer prompt, or one it knows."), false)
        } else if it < 0.5 * usual {
            (trf("“{}” moves the answer less than an ordinary word here does ({} against {}). To the model the two prompts are close.", &[&word, &sig(it), &sig(usual)]), true)
        } else if it <= 1.5 * usual {
            (trf("“{}” moves the answer about as much as any ordinary word here does ({} against {}). The change says little about this word itself.", &[&word, &sig(it), &sig(usual)]), true)
        } else {
            (trf("“{}” moves the answer {} times as far as an ordinary word here does ({} against {}).", &[&word, &format!("{:.1}", it / usual.max(1e-9)), &sig(it), &sig(usual)]), true)
        })
    }
    /// The token a watched word starts with.
    fn watched(&self) -> Option<u32> {
        let w = self.watch.trim();
        if w.is_empty() {
            return None;
        }
        match self.model.as_ref()? {
            Asked::Llm(e) => match e.tokenizer.encode(&format!(" {w}"))[..] {
                [one] => Some(one),
                _ => e.tokenizer.encode(w).first().copied(),
            },
            Asked::Enc(e) => (0..self.first.len() as u32).find(|i| visible(&e.tokenizer.display(*i)).trim().eq_ignore_ascii_case(w)),
        }
    }
    /// The rows of the next-word list: (token, chance after A, chance after the edit).
    fn rows(&self, v: &Variant, n: usize) -> Vec<(u32, f32, f32)> {
        if self.first.is_empty() || v.probs.len() != self.first.len() {
            return Vec::new();
        }
        let both = |l: Vec<(u32, f32)>| l.into_iter().map(|(t, _)| (t, self.first[t as usize], v.probs[t as usize])).collect::<Vec<_>>();
        let mut rows = match self.order {
            0 => far::movers(&self.first, &v.probs, n),
            1 => both(far::top_k(&self.first, n)),
            _ => both(far::top_k(&v.probs, n)),
        };
        if let Some(w) = self.watched().filter(|w| (*w as usize) < self.first.len()) {
            rows.retain(|r| r.0 != w);
            rows.insert(0, (w, self.first[w as usize], v.probs[w as usize]));
            rows.truncate(n);
        }
        rows
    }
    fn token(&self, i: u32) -> String {
        crate::components::tokens::shown(&self.model.as_ref().map(|m| m.token(i)).unwrap_or_default()).to_string()
    }
    fn top(&self, p: &[f32]) -> String {
        far::top_k(p, 1).first().map(|t| self.token(t.0)).unwrap_or_default()
    }
    /// How many of the sampled texts of each side hold the watched word.
    fn holds(&self) -> Option<[(usize, usize); 2]> {
        let w = self.watch.trim().to_lowercase();
        (!w.is_empty() && self.drawn.iter().all(|d| !d.is_empty())).then(|| [0, 1].map(|s| (self.drawn[s].iter().filter(|t| t.to_lowercase().contains(&w)).count(), self.drawn[s].len())))
    }
    fn summary(&self) -> String {
        let mut s = format!("What-if lab. A: {:?}\n", self.a);
        if self.variants.is_empty() {
            return s + &format!("B: {:?}\nNot compared yet.", self.b);
        }
        if !self.first.is_empty() {
            s += &format!("After A: {}\n", far::top_k(&self.first, 8).iter().map(|(t, p)| format!("{:?} {:.1}%", self.token(*t), p * 100.0)).collect::<Vec<_>>().join(", "));
        }
        for v in &self.variants {
            s += &format!("Edit {:?} ({:?})", v.word, v.text);
            if let Some(x) = &v.shift {
                s += &format!(": Jensen-Shannon {:.4} bits, KL(A‖B) {:.4} nats, total variation {:.4}, top word {} ({:?}), top-8 overlap {}/8", x.js, x.kl, x.tv, if x.top1_changed { "changed" } else { "same" }, self.top(&v.probs), x.overlap);
            }
            if let Some(m) = v.moved.last() {
                s += &format!(", last layer turned by {:.4} (1 - cosine)", m.0);
            }
            if !v.written.is_empty() {
                s += &format!(", writes {:?}, same as after A for {} tokens", v.written, v.agree);
            }
            s += "\n";
        }
        if !self.wrote.is_empty() {
            s += &format!("A continues: {:?}\n", self.wrote);
        }
        if let Some((t, _)) = self.verdict() {
            s += &t;
        }
        s
    }
}

/// A small number with a few digits that mean something.
fn sig(v: f64) -> String {
    let s = if v == 0.0 { "0".to_string() } else if v.abs() < 1e-4 { "<0.0001".to_string() } else if v.abs() < 0.01 { format!("{v:.4}") } else { format!("{v:.3}") };
    util::ltr(crate::lang::digits(&s))
}

impl View for WhatIf {
    fn name(&self) -> &'static str {
        mark("What-if lab")
    }
    fn group(&self) -> &'static str {
        "Model"
    }
    fn section(&self) -> super::super::Section {
        super::super::Section::Understand
    }
    fn hint(&self) -> &'static str {
        mark("Change one word of a prompt and see how the model's next word and continuation move")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Encoder | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        self.stream = None;
        self.clear();
        self.model = None;
        self.start_next = false;
        self.sample_next = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        if self.variants.is_empty() {
            return obj! { "a" => self.a.clone(), "b" => self.b.clone(), "ready" => false };
        }
        let watch = self.watched();
        let of = |p: &[f32]| watch.and_then(|w| p.get(w as usize)).map(|v| f64::from(*v));
        let words = self.variants.iter().map(|v| {
            let s = v.shift.unwrap_or_default();
            let n = |x: f64| v.shift.map(|_| x);
            obj! { "word" => v.word.clone(), "prompt" => v.text.clone(), "js_bits" => n(s.js), "kl" => n(s.kl), "kl_back" => n(s.kl_back), "total_variation" => n(s.tv), "entropy_bits" => n(s.entropy[1]), "top_word" => (!v.probs.is_empty()).then(|| self.top(&v.probs)), "top1_changed" => v.shift.map(|s| s.top1_changed), "top8_overlap" => v.shift.map(|s| s.overlap), "watched_chance" => of(&v.probs), "last_layer_turn" => v.moved.last().map(|m| m.0), "same_tokens" => v.agree, "continuation" => v.written.clone() }
        });
        let mut j = obj! { "a" => self.a.clone(), "b" => self.b.clone(), "words" => Json::Array(words.collect()), "a_continuation" => self.wrote.clone(), "a_top_word" => (!self.first.is_empty()).then(|| self.top(&self.first)), "watched" => (!self.watch.trim().is_empty()).then(|| self.watch.clone()), "a_watched_chance" => of(&self.first), "says" => self.verdict().map(|v| v.0) };
        if let Some(v) = self.variant() {
            if let Some(s) = &v.shift {
                j.insert("kl", s.kl);
                j.insert("js_bits", s.js);
                j.insert("total_variation", s.tv);
                j.insert("top1_changed", s.top1_changed);
                j.insert("top8_overlap", s.overlap);
            }
            j.insert("chosen", v.word.clone());
            j.insert("next_words", Json::Array(self.rows(v, 40).iter().map(|(t, a, b)| obj! { "token" => self.token(*t), "after_a" => f64::from(*a), "after_edit" => f64::from(*b), "change" => f64::from(b - a) }).collect()));
            let usual = |l: usize| self.usual.as_ref().and_then(|u| u.moved.get(l).copied());
            let num = |v: f64| v.is_finite().then_some(v);
            j.insert("layers", Json::Array(v.moved.iter().enumerate().map(|(l, m)| obj! { "layer" => if l == 0 { Json::from("embedding") } else { Json::from(l - 1) }, "turn" => m.0, "distance" => m.1, "lens_kl" => num(m.2), "ordinary_turn" => usual(l).map(|u| u.0), "ordinary_distance" => usual(l).map(|u| u.1), "ordinary_lens_kl" => usual(l).and_then(|u| num(u.2)) }).collect()));
            for (k, name) in ["a_text_scored", "edit_text_scored"].iter().enumerate() {
                j.insert(*name, Json::Array(v.scored[k].iter().map(|s| obj! { "token" => s.token.clone(), "log_chance_own" => s.own, "log_chance_other" => s.other }).collect()));
            }
        }
        if let Some(u) = &self.usual {
            j.insert("ordinary_js_bits", u.js.clone());
            j.insert("ordinary_last_layer_turn", u.end.clone());
        }
        if !self.drawn[0].is_empty() {
            let w = self.watch.trim().to_lowercase();
            j.insert("samples", Json::Array((0..2).flat_map(|s| self.drawn[s].iter().map(move |t| (s, t))).map(|(s, t)| obj! { "side" => if s == 0 { "a" } else { "edit" }, "text" => t.clone(), "holds_watched" => (!w.is_empty()).then(|| t.to_lowercase().contains(&w)) }).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let word = object(&[("word", ty("string", "What was put in the edited place.")), ("js_bits", ty("number", "Jensen-Shannon divergence of the next-token chances, 0 (same) to 1 (nothing in common).")), ("kl", ty("number", "KL(A‖edit), nats.")), ("top_word", ty("string", "Likeliest next token.")), ("same_tokens", ty("integer", "Greedy tokens equal to A's before the first difference."))]);
        let data = object(&[("words", array_of(word, "Every word tried.")), ("ordinary_js_bits", ty("array", "The same distance for eight ordinary words in the same place: the control.")), ("layers", ty("array", "Per layer: turn (1 - cosine), distance, lens_kl, and the control's.")), ("next_words", ty("array", "Tokens with their chance after A and after the edit.")), ("says", ty("string", "The result in one sentence."))]);
        vec![
            A::new("compare", mark("Compare the two prompts"), "Run a prompt, an edited copy and other words in the edited place; compare the next-token chances (Jensen-Shannon, KL, total variation, top word), how far each layer's state moved, and the greedy text after each, scored word by word under both prompts. Eight ordinary words in the same place are the control. On a text encoder the sentence vector and the masked word are compared.")
                .str("a", "The original prompt.").str("b", "The edited prompt.")
                .list("others", "Other words to put where b differs from a (at most 15).")
                .int("length", "Tokens to write from each prompt.").range(4.0, 128.0)
                .str("watch", "A word whose chance to follow is reported for every prompt.")
                .long().returns("data", data.clone()),
            A::new("choose", mark("Choose one of the words tried"), "Show one of the edits, by its word, in every tab.").str("word", "The word put in, as in data.words.").req().returns("data", data.clone()),
            A::new("show", mark("Show words, layers, writing or every edit"), "Choose what the page shows and how it is sorted or measured.")
                .choice("what", "The tab.", &TAB_KEYS)
                .choice("order", "Next words by the size of the change, or by their chance after A or after the edit.", &ORDER_KEYS)
                .choice("measure", "Layers: direction (1 - cosine), distance (over the length of A's state) or next_word (KL of the chances read at that layer).", &METER_KEYS),
            A::new("watch", mark("Watch one word"), "Report this word's chance after every prompt, and count the sampled texts that hold it.").str("word", "The word; empty to stop.").req().returns("data", data.clone()),
            A::new("sample", mark("Write several texts from both prompts"), "Sample texts from A and from the chosen edit with the same random seeds, to see the usual difference rather than the single likeliest text.").int("count", "Texts from each prompt.").range(2.0, 50.0).num("temperature", "Sampling temperature.").range(0.1, 2.0).long().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let one = |k: &str, keys: &[&str]| s(k).and_then(|v| keys.iter().position(|x| *x == v));
        match action {
            "compare" => {
                if let Some(a) = s("a") {
                    self.a = a;
                }
                if let Some(b) = s("b") {
                    self.b = b;
                }
                if let Some(o) = parts::list(args.get("others")) {
                    self.others = o.join(", ");
                }
                if let Some(n) = args.get("length").and_then(Json::as_f64) {
                    self.length = n as f32;
                }
                if let Some(w) = s("watch") {
                    self.watch = w;
                }
                self.stream = None;
                self.start_next = true;
                Some(format!("comparing {:?} with {:?}", self.a, self.b))
            }
            "choose" => {
                let w = s("word")?;
                match self.variants.iter().position(|v| v.word.eq_ignore_ascii_case(w.trim())) {
                    Some(i) => {
                        self.pick = i;
                        Some(format!("showing {:?}", self.variants[i].word))
                    }
                    None => Some(format!("{w:?} was not tried; tried: {}", self.variants.iter().map(|v| v.word.as_str()).collect::<Vec<_>>().join(", "))),
                }
            }
            "show" => {
                self.tab = one("what", &TAB_KEYS).unwrap_or(self.tab);
                self.order = one("order", &ORDER_KEYS).unwrap_or(self.order);
                self.meter = one("measure", &METER_KEYS).unwrap_or(self.meter);
                Some(format!("showing {}", TAB_KEYS[self.tab]))
            }
            "watch" => {
                self.watch = s("word").unwrap_or_default();
                Some(if self.watch.trim().is_empty() { "watching no word".into() } else { format!("watching {:?}", self.watch) })
            }
            "sample" => {
                if let Some(n) = args.get("count").and_then(Json::as_i64) {
                    self.samples = n.clamp(2, 50) as usize;
                }
                if let Some(t) = args.get("temperature").and_then(Json::as_f64) {
                    self.temperature = t as f32;
                }
                if matches!(self.model, Some(Asked::Enc(_))) {
                    return Some("a text encoder writes nothing: only text generation models can be sampled".into());
                }
                if self.variants.is_empty() || self.stream.is_some() {
                    return Some("compare the prompts first".into());
                }
                self.tab = 2;
                self.sample_next = true;
                Some(format!("writing {} texts from each prompt", self.samples))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme.clone();
        let body = super::super::header(ui, r, &tr("What-if lab"), &tr("Change a word and see what follows from it: the chances of the next word, how far each layer moved, and the text the model goes on to write. Ordinary words in the same place show how much any word there would change."));
        let Some(probe) = need_probe(ui, ctx, body) else { return };
        let model = match probe {
            Probe::Llm(e) => Asked::Llm(e),
            Probe::Enc(e) => Asked::Enc(e),
            Probe::S2s(_) => return super::super::empty(ui, body, &tr("Not for this kind of model"), &tr("This page reads a language model or a text encoder. Compare two translations in Text to text.")),
        };
        if self.ran.is_none() && self.stream.is_none() && self.error.is_none() && std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") {
            self.start_next = true;
        }
        let enc = matches!(model, Asked::Enc(_));
        if enc && self.ran.is_none() && self.a == "The doctor said that" {
            // An encoder fills a gap: the example has one when the model has a word for it.
            if let Asked::Enc(e) = &model {
                if let Some(m) = e.tokenizer.mask.filter(|_| e.has_lens()) {
                    let m = e.tokenizer.display(m);
                    self.a = format!("The doctor said that {m} was tired.");
                    self.b = format!("The nurse said that {m} was tired.");
                }
            }
        }
        let running = self.stream.is_some();
        ui.state.animating |= running;
        if std::mem::take(&mut self.start_next) && !running {
            self.start(model.clone(), parts::model_name(ctx));
        }
        if std::mem::take(&mut self.sample_next) && !running {
            self.sample();
        }
        ui.scroll(id("whatif-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let mut y = page.y;
            y += self.inputs(ui, ctx, Rect::new(page.x, y, page.w, 200.0), &model, running);
            if let Some(s) = &self.stream {
                let (k, msg) = s.progress.get();
                y += parts::working(ui, Rect::new(page.x, y, page.w, 24.0), k, &msg);
            }
            if let Some(e) = &self.error {
                super::super::error(ui, Rect::new(page.x, y, page.w, 84.0), e);
                return y + 94.0 - page.y;
            }
            if self.variants.is_empty() {
                if !running {
                    super::super::empty(ui, Rect::new(page.x, y + 6.0, page.w, 120.0), &tr("Nothing compared yet"), &tr("Press Compare to run the prompts above. To try your own, change a word in the second one."));
                }
                return y + 130.0 - page.y;
            }
            y += self.answer(ui, Rect::new(page.x, y, page.w, 200.0));
            modeldive_ui::audit::bind("show");
            if let Some(k) = segmented_strip(ui, "whatif-tabs", Rect::new(page.x, y, page.w, 30.0), &TABS, self.tab) {
                self.tab = k;
            }
            y += 42.0;
            let left = Rect::new(page.x, y, page.w, (body.bottom() - y).max(300.0));
            y += match self.tab {
                0 => self.next_words(ui, ctx, left),
                1 => self.layers(ui, ctx, left),
                2 => self.writing(ui, left, running, enc),
                _ => self.every(ui, ctx, left),
            };
            let _ = &t;
            y + 10.0 - page.y
        });
    }
}

impl WhatIf {
    /// The prompts, the other words and the button. Returns the height used.
    fn inputs(&mut self, ui: &mut Ui, ctx: &Ctx, r: Rect, model: &Asked, running: bool) -> f32 {
        let wide = r.w >= 620.0;
        let half = if wide { (r.w - 12.0) / 2.0 } else { r.w };
        let mut enter = act::text_field(ui, "compare", id("whatif-a"), ui.at(r, 0.0, half, r.y, 30.0), &mut self.a, &tr("Prompt A"));
        let mut y = r.y + if wide { 0.0 } else { 38.0 };
        enter |= act::text_field(ui, "compare", id("whatif-b"), ui.at(r, if wide { half + 12.0 } else { 0.0 }, half, y, 30.0), &mut self.b, &tr("The same prompt with a change"));
        y += 40.0;
        let label = tr("Compare");
        let bw = ui.button_width(&label).max(110.0);
        let (button, field) = ui.trail(Rect::new(r.x, y, r.w, 30.0), bw);
        let new = far::edit(&self.a, &self.b).2.join(" ");
        let ask = if new.is_empty() { tr("Also try here") } else { trf("Also try, instead of “{}”", &[&short(&new, 24)]) };
        let x = parts::name(ui, field, 0.0, &ask);
        enter |= act::text_field(ui, "compare", id("whatif-others"), ui.at(field, x, (field.w - x - 10.0).max(60.0), y, 30.0), &mut self.others, &tr("Words, with commas between them"));
        let ready = !running && !self.a.trim().is_empty() && !self.b.trim().is_empty() && self.a.trim() != self.b.trim();
        if (act::button_enabled(ui, "compare", button, &label, ButtonKind::Primary, ready) || enter) && ready {
            self.start(model.clone(), parts::model_name(ctx));
        }
        if self.a.trim() == self.b.trim() {
            y += 36.0;
            let c = ui.theme.muted;
            ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("The two prompts are the same: change a word in the second one."), 12.0, Font::Regular, c);
            y -= 14.0;
        }
        y + 42.0 - r.y
    }

    /// The four numbers and the sentence.
    fn answer(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let Some(v) = self.variant() else { return 0.0 };
        let (it, usual) = self.size().unwrap_or((0.0, None));
        let usual = usual.map_or("…".into(), sig);
        let items = match &v.shift {
            Some(s) => {
                let (a, b) = (self.top(&self.first), self.top(&v.probs));
                vec![
                    (tr("Distance, 0 to 1 bit"), sig(it)),
                    (tr("An ordinary word here"), usual),
                    (if s.top1_changed { tr("Top word changed") } else { tr("Top word stays") }, if s.top1_changed { parts::own(ui, &format!("“{a}” → “{b}”")) } else { parts::own(ui, &format!("“{a}”")) }),
                    (tr("Top 8 shared"), trf("{} of {}", &[&s.overlap, &8])),
                ]
            }
            None => vec![(tr("The sentence turned by"), sig(it)), (tr("An ordinary word here"), usual)],
        };
        // The numbers as chips, and one sentence of what they say; the rest when pointed at.
        let verdict = self.verdict();
        let tint = if verdict.as_ref().is_some_and(|v| !v.1) { t.warning } else { t.series };
        let said: Vec<(String, Option<Color>, String)> = items.iter().enumerate().map(|(i, (k, v))| (format!("{k} {v}"), (i == 0).then_some(tint), String::new())).collect();
        parts::facts(ui, r, &said);
        let mut y = r.y + 34.0;
        if let Some((text, sound)) = verdict {
            let first = stagecraft::one_sentence(&text);
            let at = Rect::new(r.x, y, r.w, 20.0);
            let h = if sound { parts::say(ui, at, &first, t.ink) } else { parts::warn(ui, at, &first) };
            if first.len() < text.len() {
                ui.tooltip(Rect::new(r.x, y, r.w, h), text);
            }
            y += h + 4.0;
        }
        // Which of the words tried is shown.
        if self.variants.len() > 1 {
            let words: Vec<String> = self.variants.iter().map(|v| short(&v.word, 22)).collect();
            let widths: Vec<f32> = words.iter().map(|w| crate::components::pill_width(ui, w)).collect();
            let total = widths.iter().map(|w| w + 6.0).sum();
            let mut hit = None;
            crate::components::hstrip(ui, id("whatif-words"), Rect::new(r.x, y, r.w, 26.0), total, t.page, |ui, sr, sx| {
                let mut x = 0.0;
                for (i, w) in words.iter().enumerate() {
                    if crate::components::small_pill(ui, ui.at(sr, x - sx, widths[i], sr.y, 26.0), w, i == self.pick, None) {
                        hit = Some(i);
                    }
                    x += widths[i] + 6.0;
                }
            });
            self.pick = hit.unwrap_or(self.pick);
            y += 38.0;
        }
        y - r.y
    }

    fn next_words(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let Some(v) = self.variant() else { return 0.0 };
        if v.shift.is_none() {
            return parts::say(ui, r, &tr("There is no word to guess here: put the model's mask word where one is missing, or look at Layer by layer."), t.ink2);
        }
        let rows = self.rows(v, ROWS);
        let word = short(&v.word, 22);
        let (a, b) = (t.palette[0], t.palette[1]);
        // Sorting, and a word to follow.
        let fw = 200.0f32.min(r.w * 0.4);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "whatif-order", ui.at(r, 0.0, r.w - fw - 12.0, y, 28.0), &ORDERS, self.order) {
            self.order = k;
        }
        act::text_field(ui, "watch", id("whatif-watch"), ui.at(r, r.w - fw, fw, y, 28.0), &mut self.watch, &tr("Watch a word…"));
        y += 40.0;
        // Two posts, one for each prompt, and every word a line from its chance on the first to its
        // chance on the second: what rises was made likelier by the edit.
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y - 40.0).max(340.0));
        stagecraft::ground(ui, stage);
        let label_w = (stage.w * 0.24).clamp(96.0, 220.0);
        let (x0, x1) = (label_w + 24.0, stage.w - label_w - 40.0);
        let (top, foot) = (stage.y + 52.0, stage.bottom() - 26.0);
        let most = rows.iter().map(|r| r.1.max(r.2)).fold(1e-6f32, f32::max);
        // The root of the chance is the height, so that small chances are told apart as well.
        let up = |p: f32| foot - (p / most).max(0.0).sqrt() * (foot - top);
        for (x, name, c) in [(x0, tr("after prompt A"), a), (x1, trf("after the edit, “{}”", &[&word]), b)] {
            let post = ui.at(stage, x, 0.0, top, 0.0).x;
            ui.canvas.fill_round_rect(Rect::new(post - 2.0, top - 8.0, 4.0, foot - top + 16.0), 2.0, c.with_alpha(0.5));
            let w = (ui.text_width(&name, 12.5, Font::Bold) + 8.0).min(stage.w * 0.45);
            ui.label_center(Rect::new(post - w / 2.0, stage.y + 14.0, w, 18.0), &name, 12.5, Font::Bold, c);
        }
        // The names on each side stand as near their height as they can without touching.
        let gap = ((foot - top + 20.0) / rows.len().max(1) as f32).min(20.0);
        let spread = |of: &dyn Fn(usize) -> f32| -> Vec<f32> {
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.sort_by(|i, j| of(*i).total_cmp(&of(*j)));
            let mut at = vec![0f32; rows.len()];
            let mut from = f32::MIN;
            for &i in &order {
                at[i] = of(i).max(from + gap);
                from = at[i];
            }
            let mut to = foot + 12.0 + gap;
            for &i in order.iter().rev() {
                at[i] = at[i].min(to - gap);
                to = at[i];
            }
            at
        };
        let (left, right) = (spread(&|i| up(rows[i].1)), spread(&|i| up(rows[i].2)));
        let watched = self.watched();
        let key = rows.iter().fold(id(&word), |k, r| k ^ (r.0 as u64).wrapping_mul(0x9e37_79b9) ^ u64::from(r.2.to_bits()));
        let grown = parts::grow(ui, id("whatif-grow"), key, 1.2);
        let mut set = None;
        let over = (0..rows.len()).find(|&i| {
            let l = ui.at(stage, 10.0, x0 - 20.0, left[i] - gap / 2.0, gap);
            let rr = ui.at(stage, x1 + 10.0, stage.w - x1 - 20.0, right[i] - gap / 2.0, gap);
            ui.hover(l) || ui.hover(rr)
        });
        for (i, (tok, pa, pb)) in rows.iter().enumerate() {
            let text = self.token(*tok);
            let change = f64::from(pb - pa) * 100.0;
            let c = if change >= 0.05 { b } else if change <= -0.05 { a } else { t.muted };
            let bold = watched == Some(*tok) || over == Some(i);
            let quiet = over.is_some() && over != Some(i);
            let (p, q) = ((ui.at(stage, x0, 0.0, 0.0, 0.0).x, up(*pa)), (ui.at(stage, x1, 0.0, 0.0, 0.0).x, up(*pb)));
            let tip = (p.0 + (q.0 - p.0) * grown, p.1 + (q.1 - p.1) * grown);
            let thick = 1.6 + 5.0 * (pa.max(*pb) / most).sqrt();
            ui.canvas.line(p.0, p.1, tip.0, tip.1, thick, c.with_alpha(if quiet { 0.15 } else if bold { 0.95 } else { 0.6 }));
            ui.canvas.fill_circle(p.0, p.1, 4.5, a);
            ui.canvas.fill_circle(tip.0, tip.1, 5.0, c);
            let shown = util::ltr(crate::lang::digits(&if change.abs() >= 0.05 { format!("{change:+.1}") } else { "0".into() }));
            let ink = if quiet { t.muted } else { t.ink };
            let font = if bold { Font::Bold } else { Font::Medium };
            let name = format!("“{}”", parts::own(ui, &text));
            let (lr, rr) = (ui.at(stage, 10.0, x0 - 24.0, left[i] - 9.0, 18.0), ui.at(stage, x1 + 14.0, stage.w - x1 - 24.0, right[i] - 9.0, 18.0));
            ui.label_right(lr, &format!("{name}  {}", pct(f64::from(*pa))), 12.0, font, ink);
            ui.label(rr, &format!("{name}  {}", pct(f64::from(*pb))), 12.0, font, ink);
            ui.label_right(rr, &shown, 12.0, Font::Bold, if quiet { t.muted } else { c });
            let (ly, ry) = (left[i], right[i]);
            ui.canvas.line(p.0, p.1, ui.at(stage, x0 - 12.0, 0.0, 0.0, 0.0).x, ly, 1.0, t.muted.with_alpha(0.5));
            ui.canvas.line(q.0, q.1, ui.at(stage, x1 + 12.0, 0.0, 0.0, 0.0).x, ry, 1.0, t.muted.with_alpha(0.5));
            for hit in [lr, rr] {
                if ui.hover(hit) {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    ui.tooltip(hit, trf("“{}”: {} after A, {} after the edit. Click to watch it.", &[&text, &pct(f64::from(*pa)), &pct(f64::from(*pb))]));
                }
                if ui.clicked(hit) {
                    set = Some(text.trim().to_string());
                }
            }
        }
        if let Some(w) = set {
            self.watch = w;
        }
        y = stage.bottom() + 8.0;
        let ow = open_in_width(ui);
        if let Some(text) = self.variant().map(|v| v.text.clone()) {
            open_in_menu(ui, ctx, ui.at(r, r.w - ow, ow, y, 22.0), None, id("whatif-open"), &["Attribution", "Patching", "Logit lens", "Chat"].map(|v| (v, Target::new().prompt(&text))));
        }
        y + 30.0 - r.y
    }

    fn layers(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "whatif-meter", Rect::new(r.x, y, r.w, 28.0), &METERS, self.meter) {
            self.meter = k;
        }
        y += 38.0;
        let about = match self.meter {
            0 => tr("How far the state the answer is read from turned at each layer: 0 is the same direction, 1 is a right angle."),
            1 => tr("The length of the change at each layer, as a part of the length of the state itself."),
            _ => tr("How different the next word would be if the model stopped at each layer (KL, in nats). It shows where in the model the change turns into a different answer."),
        };
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &about, t.ink2);
        let Some(v) = self.variant() else { return 0.0 };
        let read = |m: &(f64, f64, f64)| (match self.meter { 0 => m.0, 1 => m.1, _ => m.2 }) as f32;
        let its: Vec<f32> = v.moved.iter().map(read).collect();
        if its.iter().all(|x| !x.is_finite()) {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("This needs a next word: put the model's mask word where one is missing."), t.ink2);
        }
        let usual: Vec<f32> = self.usual.as_ref().map(|u| u.moved.iter().map(read).collect()).unwrap_or_default();
        let name = |i: usize| if i == 0 { tr("embed") } else { trf("layer {}", &[&(i - 1)]) };
        let word = short(&v.word, 22);
        let ch = (r.bottom() - y - 60.0).clamp(210.0, 420.0);
        let panel = ui.panel(Rect::new(r.x, y, r.w, ch), &trf("“{}” against ordinary words, layer by layer", &[&word]));
        let mut series = vec![Series { name: &word, values: &its, color: t.palette[1] }];
        let plain = tr("ordinary words, mean");
        if !usual.is_empty() {
            series.push(Series { name: &plain, values: &usual, color: t.muted });
        }
        let hit = charts::line_chart(ui, panel, &series, &name);
        if let Some(i) = hit.filter(|i| *i > 0 && ui.input.pressed) {
            ctx.ws.layer = Some(i - 1);
        }
        y += ch + 10.0;
        // Where the two part most, in words.
        if let Some((i, w)) = its.iter().enumerate().filter(|x| x.1.is_finite()).max_by(|a, b| a.1.total_cmp(b.1)) {
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("The two prompts are furthest apart at {}: {}. At the end: {}.", &[&name(i), &sig(f64::from(*w)), &sig(f64::from(its.last().copied().unwrap_or(0.0)))]), t.ink);
        }
        // The same, at every token both prompts have.
        let (cols, rows) = (v.kept.len(), v.moved.len());
        if cols > 0 && v.map.len() == cols * rows {
            let h = (rows as f32 * 14.0).clamp(90.0, 320.0);
            let inner = ui.panel(Rect::new(r.x, y, r.w, h + 74.0), &tr("Which tokens feel the change (columns), and at which layer (rows)"));
            let lw = 60.0;
            let map = Rect::new(inner.x + lw, inner.y, inner.w - lw, h);
            // The last layer on top, as in the other views.
            let grid: Vec<f32> = (0..rows).rev().flat_map(|l| v.map[l * cols..(l + 1) * cols].iter().copied()).collect();
            let kept = &v.kept;
            let hit = charts::heatmap(ui, map, &grid, rows, cols, false, &|row, c, x| format!("{} · “{}”: {}", name(rows - 1 - row), kept[c].1, sig(f64::from(x))));
            let step = h / rows as f32;
            let every = (14.0 / step).ceil().max(1.0) as usize;
            for l in (0..rows).filter(|l| l % every == 0) {
                ui.label_right(Rect::new(inner.x, map.y + (rows - 1 - l) as f32 * step, lw - 6.0, step.max(12.0)), &name(l), 10.5, Font::Regular, t.ink2);
            }
            let cw = map.w / cols as f32;
            for (c, (_, tk)) in kept.iter().enumerate() {
                if cw >= 24.0 || c % (24.0 / cw).ceil() as usize == 0 {
                    let w = cw.max(24.0);
                    ui.label_center(Rect::new(map.x + c as f32 * cw, map.bottom() + 3.0, w, 14.0), &fit(tk, w), 10.5, Font::Mono, t.ink2);
                }
            }
            let hint = if self.tokens.len() > cols { tr("The changed words are left out: they have a different number of tokens in the two prompts.") } else { tr("Click a cell to take its layer and token to another page.") };
            ui.label(ui.at(inner, 0.0, inner.w, map.bottom() + 20.0, 16.0), &hint, 11.0, Font::Regular, t.muted);
            if let Some((row, c)) = hit.filter(|_| ui.input.pressed) {
                ctx.ws.layer = Some((rows - 1 - row).saturating_sub(1));
                ctx.ws.token = Some(kept[c].0);
            }
            y += h + 84.0;
        }
        if let Some(l) = ctx.ws.layer.filter(|l| *l + 1 < rows) {
            let ow = open_in_width(ui);
            ui.label(ui.at(r, 0.0, r.w - ow - 12.0, y, 22.0), &trf("Chosen: layer {}", &[&l]), 12.0, Font::Medium, t.ink);
            let text = v.text.clone();
            let to = |view: &'static str| {
                let g = Target::new().layer(l).prompt(&text);
                (view, if let Some(k) = ctx.ws.token { g.token(k) } else { g })
            };
            let list = [to("Patching"), to("Logit lens"), to("Attention"), to("Heads")];
            open_in_menu(ui, ctx, ui.at(r, r.w - ow, ow, y, 22.0), None, id("whatif-open-layer"), &list);
            y += 30.0;
        }
        y - r.y
    }

    fn writing(&mut self, ui: &mut Ui, r: Rect, running: bool, enc: bool) -> f32 {
        let t = ui.theme.clone();
        if enc {
            return parts::say(ui, r, &tr("A text encoder reads and does not write. Its other tabs hold the comparison."), t.ink2);
        }
        let mut y = r.y;
        let Some(v) = self.variant().cloned() else { return 0.0 };
        let wide = r.w >= 620.0;
        let half = if wide { (r.w - 12.0) / 2.0 } else { r.w };
        if v.scored.iter().any(|s| !s.is_empty()) {
            let gap = |k: usize| v.scored[k].iter().map(|s| s.own - s.other).sum::<f64>();
            let text = if v.agree >= v.scored[0].len().max(v.scored[1].len()) { tr("Both prompts lead to the same text, word for word.") } else { trf("The two texts are the same for {} tokens, then part. In all, A's text is {} nats likelier after A, and the edit's text is {} nats likelier after the edit.", &[&v.agree, &format!("{:.1}", gap(0)), &format!("{:.1}", gap(1))]) };
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, t.ink);
        }
        let mut tall: f32 = 0.0;
        let top = y;
        for k in 0..2 {
            let at = ui.at(r, if wide && k == 1 { half + 12.0 } else { 0.0 }, half, y, 0.0);
            let title = if k == 0 { tr("After prompt A") } else { trf("After the edit, “{}”", &[&short(&v.word, 22)]) };
            let plain = if k == 0 { &self.wrote } else { &v.written };
            let h = scored(ui, at, &title, &v.scored[k], plain, t.palette[k]);
            if wide {
                tall = tall.max(h);
            } else {
                y += h + 10.0;
            }
        }
        if wide {
            y = top + tall + 10.0;
        }
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("A marked word is one the other prompt would have found less likely; the darker, the less likely. Point at it for both chances."), t.muted);
        // Length, and several texts instead of one.
        let row = Rect::new(r.x, y, r.w, 30.0);
        let mut x = parts::name(ui, row, 0.0, &trf("Length: {} tokens", &[&(self.length.round() as usize)]));
        act::slider(ui, "compare", id("whatif-len"), ui.at(row, x, 110.0, y + 2.0, 26.0), &mut self.length, 8.0, 96.0);
        x += 126.0;
        if !wide {
            y += 34.0;
            x = 0.0;
        }
        let row = Rect::new(r.x, y, r.w, 30.0);
        x = parts::name(ui, row, x, &trf("Temperature: {}", &[&format!("{:.1}", self.temperature)]));
        act::slider(ui, "sample", id("whatif-heat"), ui.at(row, x, 100.0, y + 2.0, 26.0), &mut self.temperature, 0.1, 2.0);
        y += 40.0;
        let row = Rect::new(r.x, y, r.w, 30.0);
        let counts = [4usize, 8, 16, 32];
        let opts: Vec<String> = counts.iter().map(|n| trf("{} texts each", &[n])).collect();
        if let Some(i) = act::dropdown(ui, "sample", id("whatif-n"), ui.at(row, 0.0, 130.0, y, 30.0), &opts, counts.iter().position(|c| *c >= self.samples).unwrap_or(1)) {
            self.samples = counts[i];
        }
        let label = tr("Write several");
        let bw = ui.button_width(&label).max(110.0);
        if act::button_enabled(ui, "sample", ui.at(row, 140.0, bw, y, 30.0), &label, ButtonKind::Normal, !running) {
            self.sample();
        }
        let fx = 150.0 + bw;
        if r.w - fx > 110.0 {
            act::text_field(ui, "watch", id("whatif-watch2"), ui.at(row, fx, (r.w - fx).min(240.0), y, 30.0), &mut self.watch, &tr("Count a word in them…"));
        }
        y += 42.0;
        if self.drawn[0].is_empty() {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("The texts above are the single likeliest ones. Write several to see what usually follows each prompt."), t.muted);
        }
        if self.drawn_for != self.pick {
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("The texts below belong to “{}”. Press Write several for the word chosen now.", &[&self.variants.get(self.drawn_for).map(|v| v.word.clone()).unwrap_or_default()]), t.warning);
        }
        if let Some(h) = self.holds() {
            let (a, b) = (wilson(h[0].0, h[0].1), wilson(h[1].0, h[1].1));
            let say = |h: (usize, usize), w: (f64, f64)| trf("{} of {} (95% interval {} to {})", &[&h.0, &h.1, &pct(w.0), &pct(w.1)]);
            let text = trf("“{}” is in {} texts after A and in {} after the edit.", &[&self.watch.trim(), &say(h[0], a), &say(h[1], b)]);
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, t.ink);
            if a.0 <= b.1 && b.0 <= a.1 {
                y += parts::warn(ui, Rect::new(r.x, y, r.w, 20.0), &tr("The two intervals overlap: with so few texts this difference may be chance. Write more to be sure."));
            }
        }
        let needle = self.watch.trim().to_lowercase();
        for i in 0..self.drawn[0].len().max(self.drawn[1].len()) {
            let hs = [0, 1].map(|k| self.drawn[k].get(i).map_or(0.0, |s| ui.paragraph_height(half - 24.0, &parts::own(ui, s.trim()), 12.0, Font::Regular)) + 14.0);
            for k in 0..2 {
                let Some(s) = self.drawn[k].get(i) else { continue };
                let h = if wide { hs[0].max(hs[1]) } else { hs[k] };
                let at = ui.at(r, if wide && k == 1 { half + 12.0 } else { 0.0 }, half, y, h);
                ui.canvas.fill_round_rect(at, 6.0, t.wash);
                let edge = ui.at(at, 0.0, 3.0, at.y, h);
                ui.canvas.fill_rect(edge, t.palette[k]);
                let has = !needle.is_empty() && s.to_lowercase().contains(&needle);
                ui.paragraph(ui.at(at, 14.0, half - 24.0, y + 7.0, h), &parts::own(ui, s.trim()), 12.0, if has { Font::Medium } else { Font::Regular }, if has || needle.is_empty() { t.ink } else { t.ink2 });
                if !wide {
                    y += h + 6.0;
                }
            }
            if wide {
                y += hs[0].max(hs[1]) + 6.0;
            }
        }
        y - r.y
    }

    fn every(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let mut table = std::mem::take(&mut self.table);
        let t = ui.theme.clone();
        let watch = self.watched();
        let first = far::top_k(&self.first, 1).first().map(|x| x.0);
        let follow = watch.or(first);
        let head = follow.map(|w| trf("Chance of “{}”", &[&self.token(w).trim()])).unwrap_or_default();
        let mut cols = vec![Column::new(mark("Word put in"), 0.2)];
        let words = !self.first.is_empty();
        if words {
            cols.extend([Column::new(mark("Distance, bits"), 0.14), Column::new(mark("KL, nats"), 0.12), Column::new(mark("Top word"), 0.16).mono(), Column::named(&head, 0.2)]);
        }
        cols.extend([Column::new(mark("Last layer turned"), 0.16), Column::new(mark("Same text for"), 0.14)]);
        // The prompt itself is the first row: what the others are measured from.
        let names: Vec<(String, Option<usize>)> = std::iter::once((trf("A: {}", &[&short(&far::edit(&self.a, &self.b).1.join(" "), 24)]), None)).chain(self.variants.iter().enumerate().map(|(i, v)| (v.word.clone(), Some(i)))).collect();
        let cell = |row: usize, c: usize| {
            let v = names[row].1.map(|i| &self.variants[i]);
            let s = v.and_then(|v| v.shift).unwrap_or_default();
            let p: &[f32] = v.map_or(&self.first, |v| &v.probs);
            let num = |x: f64| Value::Num(x, sig(x));
            match (c, words) {
                (0, _) => Value::Text(names[row].0.clone()),
                (1, true) => num(s.js),
                (2, true) => num(s.kl),
                (3, true) => Value::Text(self.top(p)),
                (4, true) => {
                    let x = follow.and_then(|w| p.get(w as usize)).map_or(0.0, |x| f64::from(*x));
                    Value::Num(x, pct(x))
                }
                (5, true) | (1, false) => num(v.and_then(|v| v.moved.last()).map_or(0.0, |m| m.0)),
                _ => match v {
                    Some(v) if !v.scored[1].is_empty() => Value::Num(v.agree as f64, trf("{} tokens", &[&v.agree])),
                    _ => Value::Num(-1.0, "·".into()),
                },
            }
        };
        let h = 30.0 + names.len() as f32 * 28.0 + 14.0;
        let card = Rect::new(r.x, r.y, r.w, h);
        ui.card(card);
        table.selected = Some(self.pick + 1);
        let ev = table.draw(ui, ctx, "whatif-every", card.inset(6.0), &cols, names.len(), 28.0, &cell, None);
        self.table = table;
        if let Some(i) = ev.clicked.and_then(|r| names[r].1) {
            self.pick = i;
        }
        let mut y = card.bottom() + 10.0;
        if let Some(u) = &self.usual {
            let v: &[f64] = if words { &u.js } else { &u.end };
            let (lo, hi) = v.iter().fold((f64::MAX, 0.0f64), |a, x| (a.0.min(*x), a.1.max(*x)));
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("Eight ordinary words in the same place ({}) lie between {} and {}.", &[&ORDINARY.join(", "), &sig(lo), &sig(hi)]), t.ink2);
        }
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("Click a heading to sort and a row to see that word in the other tabs."), t.muted);
        y - r.y
    }
}

/// Cut a token to the width of its column.
fn fit(s: &str, w: f32) -> String {
    let n = (w / 6.4).floor().max(1.0) as usize;
    let s = s.trim();
    if s.chars().count() > n { s.chars().take(n).collect() } else { s.to_string() }
}

/// A written text as its tokens, each marked by how much less likely the other prompt finds it.
fn scored(ui: &mut Ui, r: Rect, title: &str, text: &[Scored], plain: &str, color: Color) -> f32 {
    let t = ui.theme.clone();
    let inner_w = r.w - 28.0;
    let (size, line) = (12.5, 22.0);
    // Lay the tokens out first: the card needs its height. The text is the model's own, so it
    // runs left to right whatever the interface does.
    let mut at = Vec::new();
    let (mut x, mut y) = (0.0f32, 0.0f32);
    for s in text {
        let w = ui.text_width(&s.token, size, Font::Regular).max(2.0);
        if x + w > inner_w && x > 0.0 {
            x = 0.0;
            y += line;
        }
        at.push((x, y, w));
        x += w;
        if s.token.contains('↵') {
            x = 0.0;
            y += line;
        }
    }
    let ph = if text.is_empty() { ui.paragraph_height(inner_w, plain, size, Font::Regular).max(line) } else { y + line };
    let h = 40.0 + ph + 10.0;
    let card = Rect::new(r.x, r.y, r.w, h);
    ui.card(card);
    let head = Rect::new(card.x + 14.0, card.y + 11.0, inner_w, 18.0);
    let dot = ui.at(head, 0.0, 9.0, head.y + 4.0, 9.0);
    ui.canvas.fill_round_rect(dot, 2.0, color);
    ui.label(ui.at(head, 16.0, inner_w - 16.0, head.y, 18.0), title, 12.5, Font::Bold, t.ink);
    let top = card.y + 38.0;
    if text.is_empty() {
        let shown = if plain.is_empty() { "…" } else { plain };
        ui.paragraph(Rect::new(card.x + 14.0, top, inner_w, ph), shown, size, Font::Regular, t.ink2);
        return h;
    }
    let rtl = std::mem::replace(&mut ui.state.rtl, false);
    for (s, (x, y, w)) in text.iter().zip(&at) {
        let cell = Rect::new(card.x + 14.0 + x, top + y, *w, line - 2.0);
        let gap = (s.own - s.other).max(0.0);
        if gap > 0.05 {
            ui.canvas.fill_round_rect(cell, 3.0, color.with_alpha((0.10 + 0.14 * gap as f32).min(0.6)));
        }
        ui.label(Rect::new(cell.x, cell.y, w + 4.0, cell.h), &s.token, size, Font::Regular, t.ink);
        if ui.hover(cell) {
            ui.tooltip(cell, trf("“{}”: {} after its own prompt, {} after the other", &[&s.token.trim(), &pct(s.own.exp()), &pct(s.other.exp())]));
        }
    }
    ui.state.rtl = rtl;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_word_goes_in_the_edited_place() {
        let words = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let t = tries("The doctor said that", "The nurse said that", &words(&["pilot", "nurse", "doctor"]));
        // The word already there, and the prompt itself, are not tried again.
        assert_eq!(t, vec![("The nurse said that".into(), "nurse".into()), ("The pilot said that".into(), "pilot".to_string())]);
        // A word added, and a word left out.
        assert_eq!(tries("I am sure", "I am not sure", &words(&["quite"]))[1].0, "I am quite sure");
        assert_eq!(tries("I am not sure", "I am sure", &words(&["quite"]))[1].0, "I am quite sure");
    }

    /// On the small test model: the numbers of the page against a direct run of the model.
    #[test]
    fn numbers_agree_with_a_direct_run() {
        let e = Arc::new(parts::tiny_engine());
        let m = Asked::Llm(e.clone());
        let (a, b) = (m.read("the cat sat", true).unwrap(), m.read("the dog sat", true).unwrap());
        let v = beside(&a, &b, "the dog sat", "dog");
        // The chances at the last layer, read through the lens, are the model's own.
        let last = a.lens.last().unwrap();
        assert!(last.iter().zip(&a.probs).all(|(x, y)| (x - y).abs() < 1e-5));
        // So the last layer's lens KL is the KL of the answers.
        let s = v.shift.unwrap();
        assert!((v.moved.last().unwrap().2 - s.kl).abs() < 1e-5, "{} {}", v.moved.last().unwrap().2, s.kl);
        // A text's score is the product of the chances met one token at a time.
        let own = modeldive_engine::memo::continue_greedy(&e.model, &a.ids, 6, &[], &mut |_| true).unwrap();
        let logs = score(&e, &a.ids, &own).unwrap();
        let mut ids = a.ids.clone();
        for (t, l) in own.iter().zip(&logs) {
            let mut trace = Trace::default();
            let row = e.model.forward_last(&ids, &mut e.model.new_cache(), &Controls::default(), Rec::default(), &mut trace).unwrap();
            let p = softmax_vec(&row[row.len() - e.model.vocab..])[*t as usize];
            assert!((l.exp() - f64::from(p)).abs() < 1e-4);
            ids.push(*t);
        }
    }
}
