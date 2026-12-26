//! Attribution: why this word and not another. Three readings of one answer: what each layer and
//! head pushed it with (an exact split of the score that adds up), which words of the prompt it
//! rests on (three methods side by side), and what really happens when a part is taken out and
//! the model runs again.

use modeldive_core::{obj, Json};
use modeldive_engine::inspect;
use modeldive_engine::interp::{self, Part};
use modeldive_engine::measure;
use modeldive_engine::model::{Controls, Model};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, Font, Ui};

use super::{error, header, need_engine, working, ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::table::{Column, Table, Value};
use crate::components::{act, prompt_box, segmented_strip, stat};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::{PromptSync, Target};
use crate::Ctx;

const TABS: [&str; 3] = [mark("Layers and heads"), mark("Words of the prompt"), mark("Take parts out")];
const METHODS: [&str; 3] = [mark("Remove the word"), mark("Gradient × input"), mark("Integrated gradients")];
const METHOD_KEYS: [&str; 3] = ["removal", "gradient", "integrated"];
/// Parts taken out one by one on the third tab.
const TAKEN: usize = 10;

/// The first reading: the score split into what every part wrote.
struct Split {
    ids: Vec<u32>,
    controls: Controls,
    /// Real positions of the shown tokens (an image prompt shows only some).
    shown: Vec<usize>,
    tokens: Vec<String>,
    at: usize,
    a: (u32, String),
    b: Option<(u32, String)>,
    parts: Vec<(Part, f32)>,
    score: f32,
    sum: f32,
    approximate: bool,
    heads: usize,
    layers: usize,
    /// Chance of `a` after each layer.
    through: Vec<f32>,
    top: Vec<(String, f32)>,
}

struct Words {
    metric: f32,
    baseline: f32,
    by: [Vec<f32>; 3],
    exact: bool,
    forwards: usize,
    against: String,
}

pub struct Attribution {
    text: String,
    target: String,
    other: String,
    tab: usize,
    method: usize,
    job: Option<Job<Split>>,
    words: Option<Job<Words>>,
    taken: Option<Job<Vec<(Part, f32)>>>,
    sync: PromptSync,
    /// The shared token the last run explained (None: the last position).
    at: Option<usize>,
    table: Table,
}

impl Default for Attribution {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_ATTRIBUTION_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(2);
        Attribution { text: "The Eiffel Tower is located in the city of".into(), target: String::new(), other: String::new(), tab, method: 0, job: None, words: None, taken: None, sync: PromptSync::default(), at: None, table: Table::default() }
    }
}

fn part_name(p: &Part) -> String {
    match p {
        Part::Embed => tr("the word itself"),
        Part::Head(l, h) => trf("layer {} head {}", &[l, h]),
        Part::Attn(l) => trf("layer {} attention", &[l]),
        Part::Mlp(l) => trf("layer {} feed-forward", &[l]),
        Part::Constant => tr("fixed part"),
    }
}

/// A token's text; a lone space is shown as an open box, or nothing would be seen.
fn seen(s: &str) -> String {
    if s == " " { "␣".into() } else { util::visible(s) }
}

/// A word as one token: with a leading space when that is one token (as it would follow a word).
fn token_of(tk: &modeldive_engine::tokenizer::Tokenizer, word: &str) -> Result<u32, String> {
    let spaced = if word.trim().is_empty() { Vec::new() } else { tk.encode(&format!(" {}", word.trim())) };
    if let [one] = spaced[..] {
        return Ok(one);
    }
    tk.encode(word).first().copied().ok_or_else(|| tr("That token is empty"))
}

impl Attribution {
    fn split(&self) -> Option<&Split> {
        self.job.as_ref()?.result.as_ref()?.as_ref().ok()
    }
    fn strongest(s: &Split, n: usize) -> Vec<(Part, f32)> {
        let mut p: Vec<(Part, f32)> = s.parts.iter().filter(|p| !matches!(p.0, Part::Constant)).copied().collect();
        p.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        p.truncate(n);
        p
    }
    fn clear(&mut self) {
        self.job = None;
        self.words = None;
        self.taken = None;
    }
    /// Start what the open tab needs once the first reading is there.
    fn follow_up(&mut self, model: impl Fn() -> Option<Box<dyn std::ops::Deref<Target = Model> + Send>>) {
        let Some(s) = self.split() else { return };
        match self.tab {
            1 if self.words.is_none() => {
                let Some(m) = model() else { return };
                let (ids, controls, last, a) = (s.ids.clone(), s.controls.clone(), s.shown[s.at], s.a.0);
                // Against the runner-up when no other word was given: "why this rather than that".
                let given = s.b.clone();
                let second = s.top.iter().map(|t| t.0.clone()).find(|t| *t != s.a.1).unwrap_or_default();
                self.words = Some(Job::spawn_model(move |p| {
                    let ids = &ids[..=last];
                    let (b, against) = match given {
                        Some(b) => b,
                        None => {
                            let l = m.forward(ids, &mut m.new_cache(), &controls, Default::default(), &mut Default::default()).map_err(|e| e.to_string())?;
                            let row = &l[last * m.vocab..(last + 1) * m.vocab];
                            let b = inspect::top_k(row, 2).into_iter().map(|x| x.0).find(|x| *x != a).unwrap_or(a);
                            (b, second)
                        }
                    };
                    let r = interp::contrastive(&m, ids, &controls, a, b, 16, 1e-3, &|f| p.set(f as f32, "")).map_err(|e| e.to_string())?;
                    Ok(Words { metric: r.metric, baseline: r.baseline, by: [r.occlusion, r.grad_input, r.integrated], exact: r.exact, forwards: r.forwards, against })
                }));
            }
            2 if self.taken.is_none() => {
                let Some(m) = model() else { return };
                let (ids, controls, last, a, b) = (s.ids.clone(), s.controls.clone(), s.shown[s.at], s.a.0, s.b.as_ref().map(|b| b.0));
                let parts: Vec<Part> = Self::strongest(s, TAKEN + 1).into_iter().map(|p| p.0).filter(|p| !matches!(p, Part::Embed)).take(TAKEN).collect();
                self.taken = Some(Job::spawn_model(move |p| measure::removal(&m, &ids, &controls, last, a, b, &parts, &|f| p.set(f as f32, "")).map_err(|e| e.to_string())));
            }
            _ => {}
        }
    }
    /// What the numbers say, in one sentence.
    fn verdict(s: &Split) -> String {
        let up: f32 = s.parts.iter().map(|p| p.1.max(0.0)).sum();
        let Some((p, v)) = Self::strongest(s, 1).first().copied() else { return String::new() };
        let part = part_name(&p);
        if v >= 0.0 {
            trf("The strongest push came from {}: {} of the {} points pushing up.", &[&part, &format!("{v:.2}"), &format!("{up:.2}")])
        } else {
            trf("The strongest part, {}, pushed against this word: {} points.", &[&part, &format!("{v:.2}")])
        }
    }
}

/// Keeps a model alive inside a job, whichever kind of opened model it belongs to.
struct Held<T, F: Fn(&T) -> &Model>(T, F);
impl<T, F: Fn(&T) -> &Model> std::ops::Deref for Held<T, F> {
    type Target = Model;
    fn deref(&self) -> &Model {
        (self.1)(&self.0)
    }
}

impl View for Attribution {
    fn name(&self) -> &'static str {
        mark("Attribution")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Why this word: which layers, heads and words of the prompt it rests on")
    }
    fn reset(&mut self) {
        self.clear();
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        let waits = |r: Option<bool>| r == Some(true);
        waits(self.job.as_ref().map(|j| j.result.is_none())) || waits(self.words.as_ref().map(|j| j.result.is_none())) || waits(self.taken.as_ref().map(|j| j.result.is_none()))
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Attribution of the next token after \"{}\". ", self.text);
        let Some(r) = self.split() else { return s };
        s.push_str(&format!("Position {} (“{}”). Explaining “{}”", r.at, r.tokens.get(r.at).map(String::as_str).unwrap_or(""), r.a.1));
        if let Some(b) = &r.b {
            s.push_str(&format!(" rather than “{}”", b.1));
        }
        s.push_str(&format!(": score {:.2}, the parts add up to {:.2}. Strongest parts: {}. ", r.score, r.sum, Self::strongest(r, 5).iter().map(|(p, v)| format!("{} {v:+.2}", p.label())).collect::<Vec<_>>().join(", ")));
        s.push_str(&format!("Top guesses: {}. ", r.top.iter().map(|(t, p)| format!("{t} {:.0}%", p * 100.0)).collect::<Vec<_>>().join(", ")));
        if let Some(Some(Ok(w))) = self.words.as_ref().map(|j| j.result.as_ref()) {
            let v = &w.by[self.method];
            let mut o: Vec<usize> = (0..v.len()).collect();
            o.sort_by(|a, b| v[*b].abs().total_cmp(&v[*a].abs()));
            s.push_str(&format!("Words it rests on ({}, against “{}”): {}. ", METHOD_KEYS[self.method], w.against, o.iter().take(5).filter_map(|i| Some(format!("“{}” {:+.2}", self.word(r, *i)?, v[*i]))).collect::<Vec<_>>().join(", ")));
        }
        if let Some(Some(Ok(x))) = self.taken.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("Taking a part out lowers the score by: {}.", x.iter().map(|(p, v)| format!("{} {v:.2}", p.label())).collect::<Vec<_>>().join(", ")));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(r) = self.split() else { return Json::Null };
        let mut j = obj! {
            "prompt" => self.text.clone(), "position" => r.at, "token" => r.a.1.clone(), "rather_than" => r.b.as_ref().map(|b| b.1.clone()),
            "score" => f64::from(r.score), "sum_of_parts" => f64::from(r.sum), "approximate" => r.approximate,
            "parts" => Json::Array(r.parts.iter().map(|(p, v)| obj! { "part" => p.label(), "layer" => p.layer().map(|l| l as i64), "push" => f64::from(*v) }).collect()),
            "chance_after_layer" => Json::Array(r.through.iter().map(|v| Json::from(f64::from(*v))).collect()),
            "top" => Json::Array(r.top.iter().map(|(t, p)| obj! { "token" => t.clone(), "chance" => f64::from(*p) }).collect())
        };
        if let Some(Some(Ok(w))) = self.words.as_ref().map(|j| j.result.as_ref()) {
            j.insert("words_against", w.against.clone());
            j.insert("words", Json::Array((0..w.by[0].len()).map(|i| obj! { "position" => i, "token" => self.word(r, i), "removal" => f64::from(w.by[0][i]), "gradient" => f64::from(w.by[1][i]), "integrated" => f64::from(w.by[2][i]) }).collect()));
            j.insert("integrated_sum", f64::from(w.by[2].iter().sum::<f32>()));
            j.insert("integrated_should_sum_to", f64::from(w.metric - w.baseline));
        }
        if let Some(Some(Ok(x))) = self.taken.as_ref().map(|j| j.result.as_ref()) {
            j.insert("taken_out", Json::Array(x.iter().map(|(p, v)| obj! { "part" => p.label(), "push" => f64::from(push_of(r, p)), "score_lost" => f64::from(*v) }).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let part = object(&[("part", ty("string", "embed, L<layer>H<head>, L<layer> attn, L<layer> MLP or bias.")), ("push", ty("number", "Points added to the score."))]);
        vec![
            A::new("run", mark("Explain the next token again"), "Split the score of the next token (its logit, or its logit less that of `rather_than`) into what every layer and head wrote. The parts add up to the score.").str("prompt", "The text.").str("token", "The token to explain (default: the model's top guess).").str("rather_than", "Explain it against this other token.").int("position", "Explain what follows this token of the prompt, from 0 (default the last).").range(0.0, 1.0e6).long().returns("data", object(&[("parts", array_of(part, "Every part and its push."))])),
            A::new("words", mark("Which words it rests on"), "Attribute the choice to the words of the prompt with three methods: removing each word, gradient × input, and integrated gradients (whose sum must equal the whole difference). Against `rather_than`, or the runner-up.").choice("method", "The one to show.", &METHOD_KEYS).long(),
            A::new("take_out", mark("Take the strongest parts out"), "Silence the ten strongest heads and feed-forward layers one at a time, run again, and report how far the score falls beside each one's direct push.").long(),
            A::new("show", mark("Show layers, words or parts taken out"), "Choose what the page shows.").choice("what", "layers, words or taken_out.", &["layers", "words", "taken_out"]).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "run" => {
                self.clear();
                self.target = s("token").unwrap_or_default();
                self.other = s("rather_than").unwrap_or_default();
                if let Some(p) = s("prompt") {
                    self.text = p;
                    ctx.ws.token = None;
                }
                if let Some(p) = args.get("position").and_then(Json::as_i64) {
                    ctx.ws.token = Some(p.max(0) as usize);
                }
                Some(format!("running on \"{}\"", self.text))
            }
            "words" => {
                self.tab = 1;
                if let Some(m) = s("method").and_then(|m| METHOD_KEYS.iter().position(|k| *k == m)) {
                    self.method = m;
                }
                Some("attributing the choice to the words of the prompt".into())
            }
            "take_out" => {
                self.tab = 2;
                Some("taking the strongest parts out, one at a time".into())
            }
            "show" => {
                self.tab = ["layers", "words", "taken_out"].iter().position(|k| s("what").as_deref() == Some(k))?;
                Some(format!("showing {}", TABS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {

        let body = header(ui, r, &tr("Attribution"), &tr("Why the model says this word. Its score is split into what each layer and head added (orange) or took away (blue); then see which words of the prompt it rests on, and what happens without a part."));
        let Some(vin) = super::probe::vlm_input(ui, ctx, body) else { return };
        let engine = match &vin {
            Some(_) => None,
            None => match need_engine(ui, ctx, body) {
                Some(e) => Some(e),
                None => return,
            },
        };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let narrow = body.w < 640.0;
        let fields = if narrow { Rect::new(body.x, body.y + 42.0, body.w, 34.0) } else { ui.trail(Rect::new(body.x, body.y, body.w, 34.0), 330.0).0 };
        let pr = if narrow { Rect::new(body.x, body.y, body.w, 34.0) } else { ui.trail(Rect::new(body.x, body.y, body.w, 34.0), 340.0).1 };
        let mut two = fields.columns(2, 8.0);
        if ui.state.rtl {
            two.reverse();
        }
        let enter = act::text_field(ui, "run", id("dla-target"), two[0], &mut self.target, &tr("Word (blank = top)"));
        let enter = act::text_field(ui, "run", id("dla-other"), two[1], &mut self.other, &tr("Rather than…")) || enter;
        // The shared token, when chosen, is the position whose next token is explained.
        let moved = !running && self.job.is_some() && ctx.ws.token != self.at;
        if prompt_box(ui, pr, ("dla-text", &tr("Explain")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() || moved || (enter && !running) {
            self.words = None;
            self.taken = None;
            let e = engine.clone();
            let vin2 = vin.clone();
            let (text, target, other) = (self.text.clone(), self.target.clone(), self.other.clone());
            self.at = ctx.ws.token;
            let at = self.at;
            self.job = Some(Job::spawn_model(move |_| {
                // A VLM runs the picture and the prompt through its chat template; the strip shows
                // the text positions and a few image tokens.
                let run = match &vin2 {
                    Some(v) => Some(super::probe::vlm_run(v, &text)?),
                    None => None,
                };
                let (model, tokenizer) = match (&vin2, &e) {
                    (Some(v), _) => (&v.vlm.llm, &v.vlm.tokenizer),
                    (None, Some(e)) => (&e.model, &e.tokenizer),
                    _ => return Err(tr("No model")),
                };
                let (ids, controls, tokens, shown) = match run {
                    Some(r) => (r.ids, r.controls, r.tokens, r.shown),
                    None => {
                        let ids = tokenizer.with_start(tokenizer.encode(&text));
                        let tokens = ids.iter().map(|&i| seen(&tokenizer.decode(&[i], false))).collect::<Vec<_>>();
                        let shown = (0..ids.len()).collect();
                        (ids, Controls::default(), tokens, shown)
                    }
                };
                if ids.is_empty() || shown.is_empty() {
                    return Err(tr("The prompt produced no tokens."));
                }
                let word = |i: u32| (i, seen(&tokenizer.decode(&[i], false)));
                let (trace, logits) = interp::full_trace(model, &ids, &controls).map_err(|x| x.to_string())?;
                let at = at.map_or(shown.len() - 1, |a| a.min(shown.len() - 1));
                let pos = shown[at];
                let v = model.vocab;
                let row = &logits[pos * v..(pos + 1) * v];
                let a = if target.is_empty() { inspect::argmax(row) } else { token_of(tokenizer, &target)? };
                let b = if other.trim().is_empty() { None } else { Some(token_of(tokenizer, &other)?) };
                if b == Some(a) {
                    return Err(tr("Both words start with the same token, so there is nothing to compare."));
                }
                let mut d = interp::decompose(model, &ids, &trace, &logits, pos, a);
                if let Some(b) = b {
                    let e = interp::decompose(model, &ids, &trace, &logits, pos, b);
                    d.parts.iter_mut().zip(&e.parts).for_each(|(x, y)| x.1 -= y.1);
                    d.logit -= e.logit;
                    d.sum -= e.sum;
                }
                let probs = modeldive_engine::model::softmax_vec(row);
                let top = inspect::top_k(&probs, 8).into_iter().map(|(i, q)| (word(i).1, q)).collect();
                let hidden = model.hidden;
                let through = trace.states.iter().map(|s| modeldive_engine::model::softmax_vec(&model.logits(&s[pos * hidden..(pos + 1) * hidden], 1))[a as usize]).collect();
                let heads = d.parts.iter().filter_map(|p| if let Part::Head(_, h) = p.0 { Some(h + 1) } else { None }).max().unwrap_or(0);
                Ok(Split { ids, controls, shown, tokens, at, a: word(a), b: b.map(word), parts: d.parts, score: d.logit, sum: d.sum, approximate: d.approximate, heads, layers: model.layers(), through, top })
            }));
        }
        let area = body.pad(0.0, if narrow { 86.0 } else { 44.0 }, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        match job.done() {
            None => return working(ui, area, &tr("Taking the answer apart"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(_)) => {}
        }
        self.follow_up(|| match (&vin, &engine) {
            (Some(v), _) => Some(Box::new(Held(v.vlm.clone(), |v| &v.llm))),
            (None, Some(e)) => Some(Box::new(Held(e.clone(), |e| &e.model))),
            _ => None,
        });
        let area = self.prompt_strip(ui, ctx, area);
        // What to look at, and the four numbers that say whether to believe it.
        let (row, area) = area.take_top(40.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "dla-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        let Some(s) = self.split() else { return };
        let (tiles, area) = area.take_top(62.0);
        let mut items = vec![(match &s.b { Some(b) => trf("“{}” over “{}”", &[&s.a.1, &b.1]), None => trf("Score of “{}”", &[&s.a.1]) }, format!("{:.2}", s.score))];
        match self.tab {
            0 => {
                let pick = |f: &dyn Fn(&Part) -> bool| s.parts.iter().filter(|p| f(&p.0)).map(|p| p.1).sum::<f32>();
                items.push((tr("The parts add up to"), format!("{:.2}", s.sum)));
                items.push((tr("From attention"), format!("{:+.2}", pick(&|p| matches!(p, Part::Head(..) | Part::Attn(_))))));
                items.push((tr("From feed-forward"), format!("{:+.2}", pick(&|p| matches!(p, Part::Mlp(_))))));
            }
            1 => {
                if let Some(Some(Ok(w))) = self.words.as_ref().map(|j| j.result.as_ref()) {
                    items = vec![(trf("“{}” over “{}”", &[&s.a.1, &w.against]), format!("{:.2}", w.metric)), (tr("With no words at all"), format!("{:.2}", w.baseline)), (tr("These words add"), format!("{:.2}", w.by[self.method].iter().sum::<f32>())), (tr("Runs of the model"), w.forwards.to_string())];
                }
            }
            _ => {
                if let Some(Some(Ok(x))) = self.taken.as_ref().map(|j| j.result.as_ref()) {
                    let worst = x.iter().max_by(|a, b| a.1.total_cmp(&b.1));
                    items.push((tr("Hurts most without"), worst.map(|w| w.0.label()).unwrap_or_default()));
                    items.push((tr("Score lost"), worst.map(|w| format!("{:.2}", w.1)).unwrap_or_default()));
                }
            }
        }
        let mut cols = tiles.columns(items.len().max(3), 10.0);
        if ui.state.rtl {
            cols.reverse();
        }
        for (c, (k, v)) in cols.iter().zip(&items) {
            stat(ui, *c, k, v);
        }
        match self.tab {
            0 => self.draw_split(ui, ctx, area),
            1 => self.draw_words(ui, area),
            _ => self.draw_taken(ui, ctx, area),
        }

    }
}

fn push_of(s: &Split, p: &Part) -> f32 {
    s.parts.iter().find(|x| x.0 == *p).map_or(0.0, |x| x.1)
}

impl Attribution {
    /// The text of the token at a real position (image positions that are not shown have none).
    fn word(&self, s: &Split, pos: usize) -> Option<String> {
        s.shown.iter().position(|p| *p == pos).and_then(|i| s.tokens.get(i)).map(|t| crate::components::tokens::plain(t).to_string())
    }

    /// The prompt's tokens: click one to explain what comes after it.
    fn prompt_strip(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) -> Rect {
        let t = ui.theme.clone();
        let Some(s) = self.split() else { return area };
        let (strip, rest) = area.take_top(62.0);
        let (tokens, at, text) = (s.tokens.clone(), s.at, self.text.clone());
        let widths: Vec<f32> = tokens.iter().map(|tk| ui.text_width(tk, 12.0, Font::Mono) + 12.0).collect();
        let total: f32 = widths.iter().map(|w| w + 4.0).sum();
        let mut clicked = None;
        let page = t.page;
        crate::components::hstrip(ui, id("dla-tokens"), Rect::new(strip.x, strip.y, strip.w, 26.0), total, page, |ui, sr, sx| {
            let mut x = 0.0;
            for (i, tk) in tokens.iter().enumerate() {
                let chip = ui.at(sr, x - sx, widths[i], sr.y + 1.0, 24.0);
                ui.canvas.fill_round_rect(chip, 4.0, if i == at { t.series.with_alpha(0.25) } else { t.wash });
                crate::components::tokens::label(ui, chip, tk, 12.0, Font::Mono, t.ink, false);
                if ui.clicked(chip) {
                    clicked = Some(i);
                }
                x += widths[i] + 4.0;
            }
        });
        crate::components::tokens::token_row(ui, ctx, Rect::new(strip.x, strip.y + 30.0, strip.w, 26.0), &tokens, &text, "Attribution");
        if clicked.is_some() {
            ctx.ws.token = clicked;
        }
        rest
    }

    fn draw_split(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let Some(s) = self.split() else { return };
        let (note, area) = area.take_top(24.0);
        ui.label(note, &Self::verdict(s), 12.5, Font::Medium, t.ink2);
        let (side, main) = if area.w >= 640.0 { ui.trail(area, 250.0) } else { (Rect::new(area.x, area.y, 0.0, 0.0), area) };
        let main = if side.w > 0.0 { ui.at(main, 0.0, main.w - 14.0, main.y, main.h) } else { main };
        let low = (main.h * 0.38).clamp(110.0, 220.0);
        let map_r = Rect::new(main.x, main.y, main.w, main.h - low - 12.0);
        // Rows: layers, last on top. Columns: the heads, what attention wrote outside them, the
        // feed-forward layer.
        let cols = s.heads + 2;
        let mut grid = vec![0f32; s.layers * cols];
        let row_of = |l: usize| s.layers - 1 - l;
        for (p, v) in &s.parts {
            match p {
                Part::Head(l, h) => grid[row_of(*l) * cols + h] = *v,
                Part::Attn(l) => grid[row_of(*l) * cols + s.heads] = *v,
                Part::Mlp(l) => grid[row_of(*l) * cols + s.heads + 1] = *v,
                _ => {}
            }
        }
        let col_name = |c: usize| if c < s.heads { trf("head {}", &[&c]) } else if c == s.heads { tr("attention") } else { tr("feed-forward") };
        let inner = ui.panel(map_r, &trf("Push on “{}”: every layer (rows) and head (columns)", &[&s.a.1]));
        let (names, map) = inner.take_left(56.0);
        let map = Rect::new(map.x, map.y, map.w, map.h - 18.0);
        let step = map.h / s.layers.max(1) as f32;
        let every = ((14.0 / step).ceil() as usize).max(1);
        for l in (0..s.layers).filter(|l| l % every == 0) {
            ui.label_right(Rect::new(names.x, map.y + row_of(l) as f32 * step, names.w - 6.0, step.max(12.0)), &trf("layer {}", &[&l]), 10.5, Font::Regular, t.ink2);
        }
        let cw = map.w / cols as f32;
        for c in 0..cols {
            let name = if c < s.heads { c.to_string() } else if c == s.heads { "attn".into() } else { "MLP".into() };
            if cw >= 26.0 || c >= s.heads && cw >= 22.0 || c % 8 == 0 && c < s.heads {
                ui.label_center(Rect::new(map.x + c as f32 * cw - 6.0, map.bottom() + 2.0, cw + 12.0, 14.0), &name, 10.0, Font::Regular, t.muted);
            }
        }
        let hit = charts::heatmap(ui, map, &grid, s.layers, cols, true, &|r, c, v| format!("{} · {}: {v:+.3}", trf("layer {}", &[&(s.layers - 1 - r)]), col_name(c)));
        let low_r = Rect::new(main.x, map_r.bottom() + 12.0, main.w, low);
        let inner = ui.panel(low_r, &trf("Chance of “{}” after each layer", &[&s.a.1]));
        charts::line_chart(ui, inner, &[Series { name: &tr("probability"), values: &s.through, color: t.series }], &|i| if i == 0 { tr("embed") } else { trf("layer {}", &[&(i - 1)]) });
        let (heads, layers) = (s.heads, s.layers);
        let mut pick = None;
        if side.w > 0.0 {
            let inner = ui.panel(side, &tr("The model's top guesses"));
            for (i, (w, p)) in s.top.iter().enumerate() {
                let y = inner.y + i as f32 * 32.0;
                if y + 28.0 > inner.bottom() - 34.0 {
                    break;
                }
                let row = Rect::new(inner.x - 4.0, y - 2.0, inner.w + 8.0, 28.0);
                let hov = ui.hover(row);
                if hov {
                    ui.canvas.fill_round_rect(row, 5.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    ui.tip_here(tr("Explain this word instead"));
                    if ui.clicked(row) {
                        pick = Some(w.clone());
                    }
                }
                ui.label(ui.at(inner, 0.0, inner.w - 60.0, y, 20.0), w, 13.0, Font::Mono, if hov { t.series_strong } else { t.ink });
                let pct = format!("{:.1}%", p * 100.0);
                let pr = ui.at(inner, inner.w - 58.0, 58.0, y, 20.0);
                ui.label_center(pr, &pct, 12.0, Font::Regular, t.ink2);
                ui.progress(Rect::new(inner.x, y + 21.0, inner.w, 3.0), *p);
            }
            let ow = crate::components::open_in_width(ui);
            let go = ui.at(inner, 0.0, ow, inner.bottom() - 24.0, 22.0);
            if let Some(l) = ctx.ws.layer {
                let target = |v: &'static str| (v, match ctx.ws.head { Some(h) => Target::new().layer(l).head(h), None => Target::new().layer(l) });
                crate::components::open_in_menu(ui, ctx, go, None, id("dla-open"), &[target("Heads"), target("Attention"), target("Logit lens"), target("Patching"), target("Live")]);
            }
        }
        if let Some((r, c)) = hit.filter(|_| ui.input.pressed) {
            ctx.ws.layer = Some(layers - 1 - r);
            ctx.ws.head = (c < heads).then_some(c);
        }
        if let Some(w) = pick {
            self.target = if w == "␣" { " ".into() } else { w };
            self.clear();
        }
    }

    fn draw_words(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let (row, area) = area.take_top(40.0);
        modeldive_ui::audit::bind("words");
        if let Some(k) = segmented_strip(ui, "dla-method", Rect::new(row.x, row.y, row.w, 30.0), &METHODS, self.method) {
            self.method = k;
        }
        let Some(job) = self.words.as_mut() else { return };
        let progress = job.progress.get().0;
        let (v, exact, gap, whole) = match job.done() {
            None => return working(ui, area, &tr("Weighing every word"), progress),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(w)) => (w.by[self.method].clone(), w.exact, (w.metric - w.baseline) - w.by[2].iter().sum::<f32>(), w.metric - w.baseline),
        };
        let about = match self.method {
            0 => tr("How far the lead falls when one word's meaning is blanked out. Direct, but words that say the same thing hide each other."),
            1 => tr("How strongly the lead reacts to a tiny change in each word. Quick, but it only sees the slope at this exact prompt."),
            _ => trf("The slope added up on the way from an empty prompt to this one. The words must add up to {}; they miss it by {}.", &[&format!("{whole:.2}"), &format!("{:.2}", gap.abs())]),
        };
        let h = ui.paragraph(Rect::new(area.x, area.y, area.w.min(860.0), 40.0), &about, 12.5, Font::Regular, t.ink2);
        let area = area.pad(0.0, h + 14.0, 0.0, 0.0);
        let Some(s) = self.split() else { return };
        let words: Vec<String> = (0..v.len()).map(|i| self.word(s, i).unwrap_or_else(|| "·".into())).collect();
        let span = v.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
        let widths: Vec<f32> = words.iter().map(|w| (ui.text_width(w, 15.0, Font::Mono) + 14.0).max(26.0)).collect();
        ui.scroll(id("dla-words"), area, |ui, a| {
            let (mut x, mut y) = (0.0, a.y);
            for (i, w) in words.iter().enumerate() {
                if x + widths[i] > a.w && x > 0.0 {
                    x = 0.0;
                    y += 50.0;
                }
                let c = ui.at(a, x, widths[i], y, 28.0);
                let k = v[i] / span;
                ui.canvas.fill_round_rect(c, 5.0, t.diverge[usize::from(k >= 0.0)].with_alpha(0.08 + 0.55 * k.abs()));
                ui.label_center(c, w, 15.0, Font::Mono, t.ink);
                if widths[i] >= 34.0 || k.abs() > 0.3 {
                    ui.label_center(Rect::new(c.x - 8.0, c.bottom() + 1.0, c.w + 16.0, 14.0), &format!("{:+.1}", v[i]), 10.5, Font::Regular, t.muted);
                }
                if ui.hover(c) {
                    ui.tip_here(format!("“{w}”: {:+.3}", v[i]));
                }
                x += widths[i] + 4.0;
            }
            y += 58.0;
            if !exact {
                y += ui.paragraph(Rect::new(a.x, y, a.w.min(860.0), 40.0), &tr("This kind of model has no exact gradient here, so slopes are measured by nudging each word a little."), 11.5, Font::Regular, t.muted);
            }
            y - a.y + 10.0
        });
    }

    fn draw_taken(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.taken.as_mut() else { return };
        let progress = job.progress.get().0;
        let rows = match job.done() {
            None => return working(ui, area, &tr("Running the model without each part"), progress),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(x)) => x.clone(),
        };
        let h = ui.paragraph(Rect::new(area.x, area.y, area.w.min(860.0), 40.0), &tr("The push is what a part wrote for this word directly. The loss is measured: the part is switched off and the whole model runs again. A large push with a small loss means later layers made up for it; a small push with a large loss means others were reading from it."), 12.5, Font::Regular, t.ink2);
        let area = area.pad(0.0, h + 12.0, 0.0, 0.0);
        let Some(s) = self.split() else { return };
        let pushes: Vec<f32> = rows.iter().map(|r| push_of(s, &r.0)).collect();
        let cols = [Column::new(mark("Part"), 1.5), Column::new(mark("Its push"), 1.0), Column::new(mark("Score lost without it"), 1.2), Column::new(mark("What it means"), 2.2)];
        let mean = |i: usize| {
            let (p, l) = (pushes[i], rows[i].1);
            if l.abs() < 0.05 && p.abs() < 0.05 {
                tr("hardly matters here")
            } else if p > 0.0 && l < p * 0.4 {
                tr("others make up for it")
            } else if l > p.max(0.0) * 1.6 {
                tr("others read from it")
            } else if l < 0.0 {
                tr("the answer is surer without it")
            } else {
                tr("counts about as much as it writes")
            }
        };
        let mut table = std::mem::take(&mut self.table);
        let ev = table.draw(ui, ctx, "dla-taken", area, &cols, rows.len(), 28.0, &|r, c| match c {
            0 => Value::Text(part_name(&rows[r].0)),
            1 => Value::Num(f64::from(pushes[r]), format!("{:+.2}", pushes[r])),
            2 => Value::Num(f64::from(rows[r].1), format!("{:+.2}", rows[r].1)),
            _ => Value::Text(mean(r)),
        }, None);
        self.table = table;
        if let Some(i) = ev.clicked {
            ctx.ws.layer = rows[i].0.layer();
            ctx.ws.head = if let Part::Head(_, h) = rows[i].0 { Some(h) } else { None };
        }

    }
}
