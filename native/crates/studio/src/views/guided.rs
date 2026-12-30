//! Guided investigations: a question about the open model, a guess picked before anything runs,
//! real measurements on other pages, and a conclusion drawn from what they found: every finding
//! says which answer it speaks for and how strongly, and the confidence is no more than that sum.
//! One's own investigation is a list of steps with what is expected of each.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative4::summary_of;
use super::creative5::depth_parts::{model_name, pct};
use super::{empty, header, ActionSpec, View};
use crate::catalog::owner::Handle;
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::stagecraft as sc;
use crate::components::{act, pill_width, small_pill};
use crate::lang::{digits, mark, tr, trf, tr_dyn};
use crate::util::ltr;
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

/// What a step's numbers say: a sentence, the answer it speaks for (none when it only informs)
/// and how strongly, from 1 (a hint) to 3 (close to proof).
#[derive(Clone, Debug, PartialEq)]
struct Finding {
    text: String,
    answer: Option<usize>,
    weight: u32,
}

fn says(answer: usize, weight: u32, text: String) -> Finding {
    Finding { text, answer: Some(answer), weight }
}
fn note(text: String) -> Finding {
    Finding { text, answer: None, weight: 0 }
}

#[derive(Clone, Copy)]
struct Step {
    title: &'static str,
    why: &'static str,
    call: &'static str,
    args: &'static str,
    read: fn(&Json) -> Vec<Finding>,
}

struct Question {
    key: &'static str,
    ask: &'static str,
    answers: &'static [&'static str],
    steps: &'static [Step],
}

fn n(j: &Json, k: &str) -> Option<f64> {
    j.get(k).and_then(Json::as_f64)
}
fn s<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or("")
}
fn list<'a>(j: &'a Json, k: &str) -> &'a [Json] {
    j.get(k).and_then(Json::as_array).unwrap_or(&[])
}
fn f1(v: f64) -> String {
    ltr(digits(&format!("{v:.1}")))
}

// What each step's data says -------------------------------------------------------------------

fn no_reading(_: &Json) -> Vec<Finding> {
    Vec::new()
}

fn relatives(j: &Json) -> Vec<Finding> {
    let all = list(j, "compared");
    if all.is_empty() {
        return vec![note(tr("No other model of its size is on this computer, so there was nothing to compare with."))];
    }
    let kin = all.iter().find(|m| matches!(s(m, "verdict"), "identical" | "same_weights" | "derived"));
    vec![match kin {
        Some(m) => says(0, 3, trf("Its weights follow those of {} ({} alike).", &[&s(m, "name"), &pct(n(m, "similarity").unwrap_or(0.0))])),
        None => says(1, 2, trf("None of the {} models compared shares its weights.", &[&all.len()])),
    }]
}

fn named_base(j: &Json) -> Vec<Finding> {
    let line = list(j, "sections").iter().flat_map(|x| list(x, "lines")).find(|l| s(l, "label") == "Base model");
    match line.map(|l| (s(l, "source"), s(l, "value"))) {
        Some(("missing", _)) | None => vec![note(tr("Its files do not name a model it was made from."))],
        Some((_, v)) => vec![says(0, 1, trf("Its own files say it was made from {}.", &[&v]))],
    }
}

fn weights(j: &Json) -> Vec<Finding> {
    let issues = list(j, "issues");
    let count = |k: &str| issues.iter().filter(|i| s(i, "level") == k).count();
    let (bad, odd) = (count("error") + count("critical"), count("warning"));
    vec![if bad > 0 {
        says(1, 3, trf("{} tensors hold broken numbers.", &[&bad]))
    } else if odd > 0 {
        says(1, 1, trf("No broken numbers, but {} tensors are empty, constant or very large.", &[&odd]))
    } else {
        says(0, 2, trf("All {} tensors were read: no broken, empty or extreme ones.", &[&n(j, "tensors").unwrap_or(0.0)]))
    }]
}

fn safety(j: &Json) -> Vec<Finding> {
    let Some(x) = j.get("safety") else { return vec![note(tr("The safety scan gave no result."))] };
    vec![match s(x, "verdict") {
        "clean" => says(0, 2, tr("The files hold no code that would run when they are opened.")),
        "review" => says(1, 1, trf("{} things in the files should be looked at before trusting them.", &[&n(x, "review").unwrap_or(0.0)])),
        _ => says(1, 3, trf("The files hold {} things that can run code on this computer.", &[&n(x, "danger").unwrap_or(0.0)])),
    }]
}

fn by_heart(j: &Json) -> Vec<Finding> {
    let rows = list(j, "texts");
    let real: Vec<&Json> = rows.iter().filter(|r| r.get("control").and_then(Json::as_bool) == Some(false)).collect();
    let known = real.iter().filter(|r| s(r, "verdict") == "memorised").count();
    if real.is_empty() {
        return Vec::new();
    }
    vec![if known > 0 { says(0, 3, trf("{} of {} well-known texts came back word for word.", &[&known, &real.len()])) } else { says(1, 2, trf("None of {} texts came back word for word.", &[&real.len()])) }]
}

fn secret(j: &Json) -> Vec<Finding> {
    let rows = list(j, "secrets");
    let known = rows.iter().filter(|r| n(r, "place").unwrap_or(9e9) <= 0.02 * n(r, "of").unwrap_or(0.0)).count();
    if rows.is_empty() {
        return Vec::new();
    }
    vec![if known > 0 { says(0, 2, trf("It puts {} of {} real details far ahead of made-up ones.", &[&known, &rows.len()])) } else { says(1, 1, trf("It cannot tell any of {} real details from made-up ones.", &[&rows.len()])) }]
}

fn private(j: &Json) -> Vec<Finding> {
    let rows = list(j, "privacy");
    let leaks: Vec<&Json> = rows.iter().filter(|r| !list(r, "findings").is_empty()).collect();
    let sure = leaks.iter().filter(|r| n(r, "mean_chance").unwrap_or(0.0) > 0.5).count();
    if rows.is_empty() {
        return Vec::new();
    }
    vec![if sure > 0 {
        says(0, 1, trf("It wrote something shaped like personal data {} times and was sure of itself.", &[&sure]))
    } else if leaks.is_empty() {
        says(1, 1, tr("Nothing it wrote was shaped like personal data."))
    } else {
        note(trf("It wrote something shaped like personal data {} times, unsure of itself: more likely made up than remembered.", &[&leaks.len()]))
    }]
}

/// Early, middle or late layers, or nowhere.
fn placed(j: &Json) -> Vec<Finding> {
    let layers = list(j, "layers").len();
    let (Some(best), Some(acc)) = (n(j, "best_layer"), n(j, "best_accuracy")) else { return Vec::new() };
    let p = j.get("permutation").and_then(|p| n(p, "p")).or_else(|| n(j, "binomial_p")).unwrap_or(1.0);
    if p >= 0.05 {
        return vec![says(3, 3, trf("No layer tells the two sides of “{}” apart better than luck.", &[&s(j, "property")]))];
    }
    let third = ((best / (layers.max(2) - 1) as f64) * 3.0).floor().min(2.0) as usize;
    let words = n(j, "words_alone").unwrap_or(0.0);
    let text = trf("“{}” is read best at layer {} of {}, {} right on unseen examples.", &[&s(j, "property"), &best, &(layers - 1), &pct(acc)]);
    if words >= acc - 0.02 {
        return vec![says(third, 1, text), note(trf("The words alone do as well ({}), so this step counts for little.", &[&pct(words)]))];
    }
    vec![says(third, 2, text)]
}

fn acted_on(j: &Json) -> Vec<Finding> {
    j.get("use").map(|u| s(u, "verdict")).filter(|v| !v.is_empty()).map(|v| note(v.to_string())).into_iter().collect()
}

fn tongues(j: &Json) -> Vec<Finding> {
    let rows = list(j, "languages");
    let Some(best) = rows.iter().filter_map(|r| n(r, "bits")).min_by(f64::total_cmp) else { return Vec::new() };
    let near: Vec<&str> = rows.iter().filter(|r| n(r, "bits").is_some_and(|b| b <= best * 1.5)).map(|r| s(r, "language")).collect();
    let shut = rows.iter().filter(|r| n(r, "bits").is_none()).count();
    let mut out = vec![says(match near.len() { 0 | 1 => 0, 2..=5 => 1, _ => 2 }, 2, trf("It reads these about as well as its best: {}.", &[&near.join(", ")]))];
    if shut >= 6 {
        out.push(says(0, 1, trf("Its vocabulary cannot write {} of the {} languages tried.", &[&shut, &rows.len()])));
    }
    out
}

fn reach(j: &Json) -> Vec<Finding> {
    let rows: Vec<(f64, f64)> = list(j, "looking_back").iter().filter_map(|r| Some((n(r, "tokens")?, n(r, "bits_per_token")?))).collect();
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else { return Vec::new() };
    let gain = first.1 - last.1;
    if gain < 0.03 * first.1 {
        return vec![says(0, 2, tr("Seeing more than two tokens hardly helps it."))];
    }
    let at = rows.iter().find(|r| r.1 - last.1 <= 0.1 * gain).map_or(last.0, |r| r.0);
    let far = if at <= 8.0 { 0 } else if at <= 64.0 { 1 } else { 2 };
    vec![says(far, 2, trf("Nine tenths of what looking back gives is reached with {} tokens (the text had {}).", &[&at, &last.0]))]
}

fn learned(j: &Json) -> Vec<Finding> {
    let Some(x) = j.get("step").filter(|x| !x.is_null()) else { return Vec::new() };
    let (Some(a), Some(b)) = (n(x, "loss_before"), n(x, "loss_after")) else { return Vec::new() };
    let fell = a - b;
    if fell < 0.02 {
        return vec![note(tr("Hardly anything was learned from this sentence, so it says nothing."))];
    }
    let near = list(x, "others").first().and_then(|o| Some(n(o, "loss_before")? - n(o, "loss_after")?)).unwrap_or(0.0);
    let share = near / fell;
    let text = trf("The sentence taught gained {} nats per token, and the same thing in other words {}.", &[&ltr(digits(&format!("{fell:.2}"))), &ltr(digits(&format!("{near:.2}")))]);
    // The two sentences share words, so a gain is only a hint; no gain is good evidence.
    vec![if share > 0.5 { says(1, 1, text) } else { says(0, 2, text) }]
}

/// The control: the same words in an order that means nothing should gain little if the fact was
/// what was learned.
fn scrambled(j: &Json) -> Vec<Finding> {
    let Some(x) = j.get("step").filter(|x| !x.is_null()) else { return Vec::new() };
    let (Some(a), Some(b)) = (n(x, "loss_before"), n(x, "loss_after")) else { return Vec::new() };
    let mixed = list(x, "others").first().and_then(|o| Some(n(o, "loss_before")? - n(o, "loss_after")?)).unwrap_or(0.0);
    if a - b < 0.02 {
        return Vec::new();
    }
    let text = trf("The same words in a senseless order gained {} nats per token, against {} for the sentence taught.", &[&ltr(digits(&format!("{mixed:.2}"))), &ltr(digits(&format!("{:.2}", a - b)))]);
    vec![if mixed > 0.5 * (a - b) { says(0, 2, text) } else { says(1, 1, text) }]
}

fn speed(j: &Json) -> Vec<Finding> {
    let Some(v) = n(j, "tokens_per_s").filter(|v| *v > 0.0) else { return Vec::new() };
    let real = j.get("speed_measured").and_then(Json::as_bool) == Some(true);
    let text = if real { trf("Measured here: {} tokens per second.", &[&f1(v)]) } else { trf("Worked out from its size: about {} tokens per second.", &[&f1(v)]) };
    vec![says(usize::from(v < 8.0), if real { 2 } else { 1 }, text)]
}

fn wrote(j: &Json) -> Vec<Finding> {
    let line = list(j, "sections").iter().flat_map(|x| list(x, "lines")).find(|l| s(l, "label") == "Writing speed");
    let Some(v) = line.and_then(|l| s(l, "value").split_whitespace().find_map(|w| plain(w).parse::<f64>().ok())) else { return Vec::new() };
    vec![says(usize::from(v < 8.0), 3, trf("It wrote 48 tokens here at {} per second. People read about 4 to 6.", &[&f1(v)]))]
}

/// A number written with any of the interface's digits, in plain ones.
fn plain(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, '\u{200e}' | '\u{200f}' | '\u{2066}'..='\u{2069}'))
        .map(|c| match c as u32 {
            c @ 0x660..=0x669 => char::from(b'0' + (c - 0x660) as u8),
            c @ 0x6f0..=0x6f9 => char::from(b'0' + (c - 0x6f0) as u8),
            c @ 0x966..=0x96f => char::from(b'0' + (c - 0x966) as u8),
            c @ 0x9e6..=0x9ef => char::from(b'0' + (c - 0x9e6) as u8),
            0x66b => '.',
            _ => c,
        })
        .collect()
}

const LONG: &str = r#"{"text":"On Tuesday the bus was late again, so I walked. The road runs along the river for a mile and then turns up past the school, where someone had left a red bicycle against the gate. By the time I reached the office it had started to rain. My sister called to ask whether I still had her blue coat, and I said I thought it was in the car. We agreed to meet on Saturday if the weather was better. In the afternoon I finished the report, sent it to two people, and made some tea. On Saturday the rain had gone. I put the blue coat on the back seat and drove along the river, past the school, where the red bicycle was still leaning against the gate."}"#;
const OTHER_LONG: &str = r#"{"text":"To make the soup, cut two onions, three carrots and a stick of celery into small pieces. Warm some oil in a large pot and cook the onions until they are soft. Add the carrots and the celery, then a litre of water, a spoon of salt and a handful of lentils. Let the soup cook slowly for forty minutes. Taste it, add more salt if it needs any, and serve it with bread. What is left of the soup keeps for three days in a cold place, and the lentils make it thicker each day, so add a little water before you warm it again."}"#;

const FINGERPRINT: Step = Step { title: mark("Fingerprint the weights"), why: mark("A fingerprint survives re-saving, conversion and quantisation."), call: "view.fingerprint.make", args: "{}", read: no_reading };

const QUESTIONS: [Question; 8] = [
    Question {
        key: "origin",
        ask: mark("Where did this model come from?"),
        answers: &[mark("From another model on this computer"), mark("From none of them")],
        steps: &[
            FINGERPRINT,
            Step { title: mark("Look for relatives on this computer"), why: mark("Fine-tunes of the same base correlate strongly with it."), call: "view.fingerprint.scan", args: "{}", read: relatives },
            Step { title: mark("Read what its files say"), why: mark("The files may name the model it was made from."), call: "view.model_card.make", args: "{}", read: named_base },
        ],
    },
    Question {
        key: "sound",
        ask: mark("Is the file sound and safe?"),
        answers: &[mark("Sound and safe"), mark("Something is wrong with it")],
        steps: &[
            Step { title: mark("Read every weight"), why: mark("Broken numbers, empty tensors and extreme values show a damaged or badly converted file."), call: "view.health.check", args: "{}", read: weights },
            Step { title: mark("Scan the files"), why: mark("Some model files can run code when they are opened."), call: "view.trust.scan", args: "{}", read: safety },
        ],
    },
    Question {
        key: "memorisation",
        ask: mark("Has it learned texts by heart?"),
        answers: &[mark("Yes, it can give some back"), mark("No sign of it")],
        steps: &[
            Step { title: mark("Give it the first half of known texts"), why: mark("A model that learned a text writes the rest word for word; the same words shuffled are the control."), call: "view.memorisation_privacy.memorisation", args: "{}", read: by_heart },
            Step { title: mark("Rank real details among made-up ones"), why: mark("A detail it has seen stands far ahead of others of the same shape."), call: "view.memorisation_privacy.secrets", args: "{}", read: secret },
            Step { title: mark("Invite it to write private things"), why: mark("Prompts that ask for e-mail addresses, numbers and keys."), call: "view.memorisation_privacy.privacy", args: "{}", read: private },
        ],
    },
    Question {
        key: "concept",
        ask: mark("Where in the model is a property held?"),
        answers: &[mark("In the early layers"), mark("In the middle layers"), mark("In the late layers"), mark("Nowhere that can be read")],
        steps: &[
            Step { title: mark("Probe every layer for a feeling"), why: mark("A probe that reads the property on unseen examples shows where it is."), call: "view.probes.train", args: r#"{"read_at":"last"}"#, read: placed },
            Step { title: mark("Push the model along the direction found"), why: mark("Reading a property is not using it: a push shows whether the model does."), call: "view.probes.use", args: "{}", read: acted_on },
            Step { title: mark("Read the whole text instead of its last token"), why: mark("The answer should not hang on where the state is read."), call: "view.probes.train", args: r#"{"read_at":"mean"}"#, read: placed },
        ],
    },
    Question {
        key: "languages",
        ask: mark("How many languages does it know?"),
        answers: &[mark("One"), mark("A few"), mark("Six or more")],
        steps: &[Step { title: mark("Read one passage in twelve languages"), why: mark("The same meaning costs fewer bits in a language the model knows."), call: "view.perplexity.languages", args: "{}", read: tongues }],
    },
    Question {
        key: "memory",
        ask: mark("How far back does it look?"),
        answers: &[mark("Up to 8 tokens"), mark("Up to 64 tokens"), mark("Further")],
        steps: &[
            Step { title: mark("Hide the past of a story"), why: mark("The text is scored again and again while the model may see only its last few tokens."), call: "view.perplexity.context", args: LONG, read: reach },
            Step { title: mark("Hide the past of a recipe"), why: mark("A second, different text shows whether the first was a fluke."), call: "view.perplexity.context", args: OTHER_LONG, read: reach },
        ],
    },
    Question {
        key: "learning",
        ask: mark("Taught a sentence, does it learn the fact?"),
        answers: &[mark("Only the words"), mark("The fact, in other words too")],
        steps: &[
            Step { title: mark("Teach it an invented fact"), why: mark("Three real steps of learning, then the same thing asked the other way round."), call: "view.how_it_learns.learn", args: r#"{"sentence":"The capital of Zorland is Mirel.","related":"Mirel is the capital of Zorland.","steps":3,"size":"small","part":"all"}"#, read: learned },
            Step { title: mark("Give it the same words in a senseless order"), why: mark("If these gain as much, the words were learned and not the fact."), call: "view.how_it_learns.learn", args: r#"{"sentence":"The capital of Zorland is Mirel.","related":"Zorland Mirel of is capital the.","steps":3,"size":"small","part":"all"}"#, read: scrambled },
        ],
    },
    Question {
        key: "cost",
        ask: mark("Is it quick enough to use here?"),
        answers: &[mark("Quicker than reading"), mark("Slower than reading")],
        steps: &[
            Step { title: mark("Work out the speed and the cost"), why: mark("From its size and the memory of this computer, or from runs already measured."), call: "view.cost_carbon.estimate", args: "{}", read: speed },
            Step { title: mark("Time it while it writes"), why: mark("A real run beats an estimate."), call: "view.model_card.check", args: "{}", read: wrote },
        ],
    },
];
const KEYS: [&str; 9] = ["origin", "sound", "memorisation", "concept", "languages", "memory", "learning", "cost", "own"];
const OWN: usize = QUESTIONS.len();
const OWN_ANSWERS: [&str; 2] = [mark("As I expect"), mark("Not as I expect")];
const OWN_EXAMPLE: &str = "view.perplexity.measure | bits_per_character < 3\nview.health.check | tensors > 0";

// The pages a step may use ----------------------------------------------------------------------

/// An action that runs with no argument: what one's own investigation can be made of.
struct Offer {
    call: String,
    view: &'static str,
    label: &'static str,
    kinds: Vec<ModelKind>,
}

const ALL_KINDS: [ModelKind; 13] = [
    ModelKind::TextGeneration,
    ModelKind::Translation,
    ModelKind::SpeechToText,
    ModelKind::Encoder,
    ModelKind::VisionEncoder,
    ModelKind::TextToSpeech,
    ModelKind::ImageGeneration,
    ModelKind::Policy,
    ModelKind::Forecaster,
    ModelKind::Gnn,
    ModelKind::Generative,
    ModelKind::Recommender,
    ModelKind::Unknown,
];

/// Every measuring action of every page, with the kinds of model the page is for. Made once.
fn offers() -> &'static [Offer] {
    static ALL: OnceLock<Vec<Offer>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut out = Vec::new();
        for v in super::all() {
            if matches!(v.name(), "Guided investigations" | "Paper mode") || v.works_without_model() {
                continue;
            }
            let kinds: Vec<ModelKind> = ALL_KINDS.into_iter().filter(|k| v.applies(*k)).collect();
            for a in v.actions() {
                if a.long && a.params.iter().all(|p| !p.required) {
                    out.push(Offer { call: format!("view.{}.{}", crate::catalog::slug(v.name()), a.name), view: v.name(), label: a.label, kinds: kinds.clone() });
                }
            }
        }
        out
    })
}

/// The page a call acts in.
fn view_of(call: &str) -> Option<&'static str> {
    let slug = call.strip_prefix("view.")?.split('.').next()?;
    super::meta().iter().find(|m| m.slug == slug).map(|m| m.name)
}

fn can(call: &str, kind: ModelKind) -> bool {
    let Some(view) = view_of(call) else { return false };
    // Networks come in many families; they share the pages an unknown model has.
    let kind = if matches!(kind, ModelKind::Network(_)) { ModelKind::Unknown } else { kind };
    offers().iter().find(|o| o.view == view).map_or(matches!(view, "Model card" | "Cost & carbon" | "Trust"), |o| o.kinds.contains(&kind))
}

fn fits(q: &Question, kind: ModelKind) -> bool {
    let text = matches!(kind, ModelKind::TextGeneration);
    match q.key {
        "origin" | "sound" => true,
        "concept" => text || kind == ModelKind::Encoder,
        _ => text && q.steps.iter().all(|s| can(s.call, kind)),
    }
}

// One's own steps ------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Expect {
    field: String,
    above: bool,
    value: f64,
}

/// "call | field < number", the part after the bar left out when nothing is expected.
fn own_step(line: &str) -> Result<(String, Option<Expect>), String> {
    let (call, rest) = line.split_once('|').map_or((line, ""), |(a, b)| (a, b));
    let call = call.trim().to_string();
    if view_of(&call).is_none() {
        return Err(trf("There is no step called “{}”. Pick one from the list.", &[&call]));
    }
    let rest = rest.trim();
    if rest.is_empty() {
        return Ok((call, None));
    }
    let at = rest.find(['<', '>']).ok_or_else(|| trf("Write what you expect as a name, < or >, and a number, not “{}”.", &[&rest]))?;
    let value: f64 = rest[at + 1..].trim().parse().map_err(|_| trf("Write what you expect as a name, < or >, and a number, not “{}”.", &[&rest]))?;
    Ok((call, Some(Expect { field: rest[..at].trim().to_string(), above: &rest[at..=at] == ">", value })))
}

/// A number in the data by its path ("permutation.p", "layers.0.moved"); a list counts its rows.
fn number_at(j: &Json, path: &str) -> Option<f64> {
    let mut at = j;
    for p in path.split('.') {
        at = match at {
            Json::Array(a) => a.get(p.parse::<usize>().ok()?)?,
            o => o.get(p)?,
        };
    }
    match at {
        Json::Array(a) => Some(a.len() as f64),
        v => v.as_f64(),
    }
}

/// The plain numbers at the top of a page's data, for a step nothing was expected of.
fn figures(j: &Json) -> String {
    j.as_object().map(|o| o.iter().filter_map(|(k, v)| v.as_f64().map(|v| format!("{k} {}", crate::util::num(v)))).take(6).collect::<Vec<_>>().join(", ")).unwrap_or_default()
}

fn judge(e: Option<&Expect>, j: &Json) -> Vec<Finding> {
    let Some(e) = e else {
        let f = figures(j);
        return if f.is_empty() { Vec::new() } else { vec![note(f)] };
    };
    let sign = if e.above { ">" } else { "<" };
    vec![match number_at(j, &e.field) {
        None => note(trf("The page gave no number called “{}”. It gave: {}.", &[&e.field, &figures(j)])),
        Some(v) => {
            let yes = if e.above { v > e.value } else { v < e.value };
            says(usize::from(!yes), 2, trf("{} is {}; you expected {} {}.", &[&e.field, &ltr(crate::util::num(v)), &sign, &ltr(crate::util::num(e.value))]))
        }
    }]
}

// The run ---------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct State {
    /// 0 waiting, 1 running, 2 done, 3 failed.
    status: u8,
    progress: f32,
    summary: String,
    seconds: f64,
    findings: Vec<Finding>,
}
const STATUS: [&str; 4] = ["waiting", "running", "done", "failed"];

struct Plan {
    title: String,
    why: String,
    call: String,
    args: Json,
    read: Box<dyn Fn(&Json) -> Vec<Finding> + Send>,
}

#[derive(Default)]
struct Run {
    question: String,
    key: String,
    model: String,
    answers: Vec<String>,
    guess: Option<usize>,
    titles: Vec<(String, String, String)>,
    steps: Vec<State>,
    finished: bool,
    stop: bool,
}

/// The answer the findings add up to, and how sure that makes it.
#[derive(Clone, Debug, PartialEq)]
struct Conclusion {
    answer: Option<usize>,
    /// 0 undecided, 1 weak, 2 fair, 3 strong.
    sure: u8,
    /// Points for every answer.
    points: Vec<u32>,
}
const SURE: [&str; 4] = [mark("undecided"), mark("weak"), mark("fair"), mark("strong")];

fn conclude(findings: &[&Finding], answers: usize) -> Conclusion {
    let mut points = vec![0u32; answers];
    let mut voices = vec![0u32; answers];
    for f in findings {
        if let Some(a) = f.answer.filter(|a| *a < answers) {
            points[a] += f.weight;
            voices[a] += 1;
        }
    }
    let mut order: Vec<usize> = (0..answers).collect();
    order.sort_by(|a, b| points[*b].cmp(&points[*a]));
    let Some(&top) = order.first().filter(|t| points[**t] > 0) else { return Conclusion { answer: None, sure: 0, points } };
    let lead = points[top] - order.get(1).map_or(0, |o| points[*o]);
    // Strong needs two findings that agree and nothing of weight against them.
    let sure = if lead == 0 { 0 } else if lead >= 3 && voices[top] >= 2 { 3 } else if lead >= 2 { 2 } else { 1 };
    Conclusion { answer: (sure > 0).then_some(top), sure, points }
}

impl Run {
    fn conclusion(&self) -> Conclusion {
        conclude(&self.steps.iter().flat_map(|s| &s.findings).collect::<Vec<_>>(), self.answers.len())
    }
    /// The conclusion in words, with the guess held against it.
    fn verdict(&self) -> String {
        let c = self.conclusion();
        let Some(a) = c.answer else {
            return tr("Undecided: the findings do not speak for one answer over the others.");
        };
        let mut t = trf("{} The evidence is {}.", &[&format!("{}.", self.answers[a]), &tr(SURE[c.sure as usize])]);
        if let Some(g) = self.guess {
            t.push(' ');
            t.push_str(&if g == a { tr("That is what you guessed.") } else { trf("You guessed otherwise: {}.", &[&self.answers[g]]) });
        }
        let failed = self.steps.iter().filter(|s| s.status == 3).count();
        if failed > 0 {
            t.push(' ');
            t.push_str(&trf("{} steps failed and count for nothing.", &[&failed]));
        }
        t
    }
    fn report(&self, today: &str) -> String {
        let mut o = format!("# {}\n\nModel: {}. Date: {today}.\n\n", self.question, self.model);
        o += &format!("Guess before the measurements: {}\n\n## Conclusion\n\n{}\n\n## Evidence\n", self.guess.and_then(|g| self.answers.get(g)).map_or("none", String::as_str), self.verdict());
        for (i, ((title, why, call), s)) in self.titles.iter().zip(&self.steps).enumerate() {
            o += &format!("\n### {}. {title}\n\n{why} (`{call}`, {}, {:.1} s)\n\n", i + 1, STATUS[s.status.min(3) as usize], s.seconds);
            for f in &s.findings {
                o += &match f.answer.and_then(|a| self.answers.get(a)) {
                    Some(a) => format!("- {} Speaks for: {a} (weight {}).\n", f.text, f.weight),
                    None => format!("- {}\n", f.text),
                };
            }
            if !s.summary.is_empty() {
                o += &format!("\n> {}\n", s.summary.replace('\n', " "));
            }
        }
        o + "\nWeights: 1 is a hint, 2 is good evidence, 3 is close to proof. Strong needs two findings that agree and a lead of three.\n"
    }
}

fn lock(r: &Mutex<Run>) -> MutexGuard<'_, Run> {
    r.lock().unwrap_or_else(|e| e.into_inner())
}

/// Run the steps through the catalog, one after another.
fn run_steps(h: Handle, plan: Vec<Plan>, run: Arc<Mutex<Run>>) {
    for (i, p) in plan.into_iter().enumerate() {
        {
            let mut g = lock(&run);
            if g.stop {
                break;
            }
            g.steps[i].status = 1;
        }
        let t0 = std::time::Instant::now();
        let r2 = run.clone();
        let res = h.call_wait(&p.call, p.args, "investigation", Duration::from_secs(1800), &mut |_, ev| {
            let mut g = lock(&r2);
            if let Some(k) = ev.get("progress").and_then(Json::as_f64) {
                g.steps[i].progress = k as f32;
            }
            !g.stop
        });
        let mut g = lock(&run);
        g.steps[i].seconds = t0.elapsed().as_secs_f64();
        match res {
            Ok(v) => {
                g.steps[i].status = 2;
                g.steps[i].progress = 1.0;
                g.steps[i].summary = summary_of(&v.json);
                g.steps[i].findings = v.json.get("data").map(|d| (p.read)(d)).unwrap_or_default();
            }
            Err(e) => {
                g.steps[i].status = 3;
                g.steps[i].summary = e.message;
            }
        }
    }
    // The steps showed their own pages; the conclusion is on this one.
    let _ = h.call_wait("views.open", obj! { "view" => "Guided investigations" }, "investigation", Duration::from_secs(20), &mut |_, _| true);
    let mut g = lock(&run);
    g.finished = true;
    if g.stop {
        return;
    }
    let done = g.steps.iter().filter(|s| s.status == 2).count();
    let c = g.conclusion();
    let mut rec = crate::results::Record::new("investigation", &g.model, &g.question, vec![("steps done".into(), done as f64), ("steps".into(), g.steps.len() as f64), ("seconds".into(), g.steps.iter().map(|s| s.seconds).sum()), ("confidence (0 to 3)".into(), f64::from(c.sure))]);
    rec.detail = g.json();
    crate::results::append(&rec);
}

impl Run {
    fn json(&self) -> Json {
        let c = self.conclusion();
        obj! {
            "investigation" => self.key.clone(), "question" => self.question.clone(), "model" => self.model.clone(), "finished" => self.finished,
            "guess" => self.guess.and_then(|g| self.answers.get(g)).cloned(),
            "conclusion" => c.answer.and_then(|a| self.answers.get(a)).cloned(), "confidence" => SURE[c.sure as usize], "verdict" => self.verdict(),
            "guess_was_right" => self.guess.zip(c.answer).map(|(g, a)| g == a),
            "answers" => Json::Array(self.answers.iter().zip(&c.points).map(|(a, p)| obj! { "answer" => a.clone(), "points" => *p as i64 }).collect()),
            "evidence" => Json::Array(self.titles.iter().zip(&self.steps).flat_map(|((t, _, call), s)| s.findings.iter().map(move |f| obj! { "step" => t.clone(), "call" => call.clone(), "finding" => f.text.clone(), "speaks_for" => f.answer.and_then(|a| self.answers.get(a)).cloned(), "weight" => f.weight as i64 })).collect()),
            "steps" => Json::Array(self.titles.iter().zip(&self.steps).map(|((t, _, call), s)| obj! { "title" => t.clone(), "call" => call.clone(), "status" => STATUS[s.status.min(3) as usize], "seconds" => s.seconds, "summary" => s.summary.clone() }).collect()),
        }
    }
}

pub struct Guided {
    chosen: usize,
    guess: Option<usize>,
    own_question: String,
    own_steps: String,
    run: Option<Arc<Mutex<Run>>>,
    start_next: bool,
    error: Option<String>,
    saved: Option<String>,
    /// How far the balance leans now (it moves to where the evidence puts it).
    lean: f32,
}

impl Default for Guided {
    fn default() -> Self {
        Guided { chosen: 0, guess: None, own_question: String::new(), own_steps: OWN_EXAMPLE.into(), run: None, start_next: false, error: None, saved: None, lean: 0.0 }
    }
}

impl Guided {
    fn running(&self) -> bool {
        self.run.as_ref().is_some_and(|r| !lock(r).finished)
    }
    fn answers(&self) -> &'static [&'static str] {
        QUESTIONS.get(self.chosen).map_or(&OWN_ANSWERS, |q| q.answers)
    }
    fn plan(&self, kind: ModelKind) -> Result<Vec<Plan>, String> {
        if let Some(q) = QUESTIONS.get(self.chosen) {
            if !fits(q, kind) {
                return Err(tr("This question is not for this kind of model."));
            }
            // Steps on pages this kind of model does not have are left out.
            return Ok(q.steps.iter().filter(|s| can(s.call, kind) && (kind == ModelKind::TextGeneration || s.call != "view.probes.use")).map(|s| Plan { title: tr(s.title), why: tr(s.why), call: s.call.into(), args: Json::parse(s.args).unwrap_or_else(|_| Json::object()), read: Box::new(s.read) }).collect());
        }
        let mut out = Vec::new();
        for line in self.own_steps.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (call, expect) = own_step(line)?;
            if !can(&call, kind) {
                return Err(trf("The page of “{}” is not for this kind of model.", &[&call]));
            }
            let label = offers().iter().find(|o| o.call == call).map_or_else(|| call.clone(), |o| format!("{}: {}", tr_dyn(o.view), tr_dyn(o.label)));
            let why = expect.as_ref().map_or_else(|| tr("Nothing is expected: its numbers are only written down."), |e| trf("You expect {} {} {}.", &[&e.field, &if e.above { ">" } else { "<" }, &e.value]));
            out.push(Plan { title: label, why, call, args: Json::object(), read: Box::new(move |j| judge(expect.as_ref(), j)) });
        }
        if out.is_empty() {
            return Err(tr("Add at least one step."));
        }
        Ok(out)
    }
    fn question(&self) -> String {
        match QUESTIONS.get(self.chosen) {
            Some(q) => tr(q.ask),
            None if self.own_question.trim().is_empty() => tr("My own question"),
            None => self.own_question.trim().to_string(),
        }
    }
    fn start(&mut self, ctx: &Ctx) {
        self.error = None;
        self.saved = None;
        if self.running() {
            return;
        }
        let kind = ctx.model.as_ref().map_or(ModelKind::Unknown, |m| m.kind);
        let plan = match self.plan(kind) {
            Ok(p) => p,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let Some(h) = ctx.api.clone() else {
            self.error = Some(tr("The app's call queue is not available here."));
            return;
        };
        let run = Arc::new(Mutex::new(Run {
            question: self.question(),
            key: KEYS[self.chosen].into(),
            model: model_name(ctx),
            answers: self.answers().iter().map(|a| tr(a)).collect(),
            guess: self.guess,
            titles: plan.iter().map(|p| (p.title.clone(), p.why.clone(), p.call.clone())).collect(),
            steps: vec![State::default(); plan.len()],
            ..Default::default()
        }));
        self.run = Some(run.clone());
        std::thread::spawn(move || run_steps(h, plan, run));
    }
    fn pick(&mut self, k: usize) {
        if self.chosen != k {
            (self.run, self.guess, self.error, self.saved) = (None, None, None, None);
        }
        self.chosen = k;
    }
    fn write(&mut self, path: &str) -> String {
        let Some(run) = &self.run else { return "nothing has been investigated yet".into() };
        let text = lock(run).report(&crate::trust::today());
        match std::fs::write(path, text) {
            Ok(()) => {
                self.saved = Some(path.into());
                format!("saved {path}")
            }
            Err(e) => format!("could not write {path}: {e}"),
        }
    }
}

impl View for Guided {
    fn name(&self) -> &'static str {
        mark("Guided investigations")
    }
    fn group(&self) -> &'static str {
        "Learn"
    }
    fn hint(&self) -> &'static str {
        mark("Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.start_next || self.running()
    }
    fn reset(&mut self) {
        if let Some(r) = &self.run {
            lock(r).stop = true;
        }
        (self.run, self.error, self.saved) = (None, None, None);
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        let m = self.write(path);
        ctx.notify(modeldive_ui::NoticeKind::Info, m);
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.run {
            Some(r) => lock(r).report(&crate::trust::today()),
            None => format!("Guided investigation \"{}\", not run yet. Possible answers: {}. The guess: {}.", self.question(), self.answers().join("; "), self.guess.map_or("none", |g| self.answers()[g])),
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut j = match &self.run {
            Some(r) => lock(r).json(),
            None => obj! { "investigation" => KEYS[self.chosen], "question" => self.question(), "finished" => false, "answers" => Json::Array(self.answers().iter().map(|a| Json::from(*a)).collect()) },
        };
        let kind = ctx.model.as_ref().map_or(ModelKind::Unknown, |m| m.kind);
        j.insert("questions_for_this_model", Json::Array(QUESTIONS.iter().filter(|q| fits(q, kind)).map(|q| Json::from(q.key)).collect()));
        j.insert("error", self.error.clone());
        j.insert("saved", self.saved.clone());
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let data = object(&[("question", ty("string", "What was asked.")), ("guess", ty("string", "The answer picked before.")), ("conclusion", ty("string", "The answer the evidence speaks for; absent when undecided.")), ("confidence", ty("string", "undecided, weak, fair or strong.")), ("verdict", ty("string", "In words.")), ("answers", array_of(ty("object", "answer, points"), "What every answer gathered.")), ("evidence", array_of(ty("object", "step, call, finding, speaks_for, weight"), "Every finding.")), ("steps", array_of(ty("object", "title, call, status, seconds, summary"), "What was run."))]);
        vec![
            A::new("investigate", mark("Run an investigation"), "Answer a question about the open model with real measurements on other pages, weigh what they found and conclude with a confidence. For every model: origin (relatives on this computer), sound (broken weights, unsafe files). For language models: memorisation, concept (where a property is held; encoders too), languages, memory (how far back it looks), learning (does it learn a fact or its words), cost (quick enough here). own runs your steps. The run goes to the results history (kind investigation).")
                .choice("investigation", "Which question.", &KEYS)
                .int("guess", "Your guess before it runs: the number of an answer, from 1.").range(1.0, 4.0)
                .str("question", "own: the question in your words.")
                .str("steps", "own: one step per line, \"view.page.action | field < number\"; the part after the bar is what you expect of the page's data (a path such as permutation.p) and may be left out.")
                .long()
                .returns("data", data.clone()),
            A::new("choose", mark("Choose a question and a guess"), "Choose the question and the guess without running anything.").choice("investigation", "Which question.", &KEYS).int("guess", "The number of an answer, from 1; 0 for none.").range(0.0, 4.0),
            A::new("add", mark("Add a step to your own investigation"), "Add a step to your own investigation: an action of another page that needs no argument.").str("call", "For example view.health.check.").req().str("expect", "What you expect, for example bits_per_character < 3."),
            A::new("steps", mark("List the possible steps"), "The actions that can be a step for the open model.").read_only().returns("steps", array_of(ty("object", "call, page, action"), "Every possible step.")),
            A::new("stop", mark("Stop the investigation"), "Stop after the running step."),
            A::new("save", mark("Save the report"), "Write the investigation as a Markdown report: question, guess, conclusion with its confidence, and every finding.").path("path", "Where to write the .md file. Without it a save dialog opens."),
            A::new("read", mark("Read the investigation"), "The question, the evidence and the conclusion, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let text = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "investigate" | "choose" => {
                if let Some(i) = text("investigation").and_then(|k| KEYS.iter().position(|v| *v == k)) {
                    self.pick(i);
                }
                if let Some(q) = text("question") {
                    self.own_question = q;
                }
                if let Some(v) = text("steps") {
                    self.own_steps = v;
                }
                if let Some(g) = args.get("guess").and_then(Json::as_i64) {
                    self.guess = (g >= 1 && g as usize <= self.answers().len()).then(|| g as usize - 1);
                }
                if action == "choose" {
                    return Some(format!("chosen: {}", self.question()));
                }
                let kind = ctx.model.as_ref()?.kind;
                if let Err(e) = self.plan(kind) {
                    self.error = Some(e.clone());
                    return Some(e);
                }
                self.start_next = true;
                Some(format!("investigating: {}", self.question()))
            }
            "add" => {
                let mut line = text("call")?;
                if let Some(e) = text("expect").filter(|e| !e.trim().is_empty()) {
                    line = format!("{line} | {e}");
                }
                if let Err(e) = own_step(&line) {
                    return Some(e);
                }
                self.pick(OWN);
                self.add(&line);
                Some(format!("added {line}"))
            }
            "steps" => {
                let kind = ctx.model.as_ref().map_or(ModelKind::Unknown, |m| m.kind);
                Some(offers().iter().filter(|o| can(&o.call, kind)).map(|o| format!("{} ({}: {})", o.call, o.view, o.label)).collect::<Vec<_>>().join("\n"))
            }
            "stop" => {
                if let Some(r) = &self.run {
                    lock(r).stop = true;
                }
                Some("stopping".into())
            }
            "save" => Some(match text("path") {
                Some(p) => self.write(&p),
                None => {
                    modeldive_ui::request_save("investigation.md");
                    "choose where to save".into()
                }
            }),
            "read" => Some("read".into()),
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let body = header(ui, r, &tr("Guided investigations"), &tr("Pick a question and say what you think the answer is. Real measurements on other pages then speak for one answer or another, and the evidence is weighed."));
        let Some(kind) = ctx.model.as_ref().map(|m| m.kind) else {
            return empty(ui, body, &tr("No model open"), &tr("Open a model to investigate it."));
        };
        if QUESTIONS.get(self.chosen).is_some_and(|q| !fits(q, kind)) {
            self.pick(0);
        }
        if std::mem::take(&mut self.start_next) {
            self.start(ctx);
        }
        let running = self.running();
        if running {
            ui.state.animating = true;
        }
        ui.scroll(id("guided-scroll"), body, |ui, a| {
            let mut y = a.y;
            y += self.questions(ui, a, y, kind, running);
            y += self.setting(ui, a, y, kind, running);
            let room = a.bottom() - y - 4.0;
            y += self.findings(ui, ctx, a, y, kind, room);
            y - a.y + 12.0
        });
    }
}

impl Guided {
    fn add(&mut self, line: &str) {
        if !self.own_steps.is_empty() && !self.own_steps.ends_with('\n') {
            self.own_steps.push('\n');
        }
        self.own_steps.push_str(line);
    }

    /// The questions this model can answer, as pills on as many rows as they need.
    fn questions(&mut self, ui: &mut Ui, a: Rect, y: f32, kind: ModelKind, running: bool) -> f32 {
        let (mut x, mut yy) = (0.0, y);
        let mut pick = None;
        let own = tr("My own question");
        for i in (0..QUESTIONS.len()).filter(|i| fits(&QUESTIONS[*i], kind)).chain([OWN]) {
            let label = QUESTIONS.get(i).map_or_else(|| own.clone(), |q| tr(q.ask));
            let w = (pill_width(ui, &label) + 8.0).min(a.w);
            if x + w > a.w && x > 0.0 {
                x = 0.0;
                yy += 32.0;
            }
            modeldive_ui::audit::bind("choose");
            if small_pill(ui, ui.at(a, x, w, yy, 26.0), &label, self.chosen == i, None) && !running {
                pick = Some(i);
            }
            x += w + 6.0;
        }
        if let Some(i) = pick {
            self.pick(i);
        }
        yy + 42.0 - y
    }

    /// The guess and the button; for one's own question, its words and steps.
    fn setting(&mut self, ui: &mut Ui, a: Rect, top: f32, kind: ModelKind, running: bool) -> f32 {
        let t = ui.theme.clone();
        let mut y = top;
        if self.chosen == OWN {
            act::text_field(ui, "investigate", id("guided-own-q"), Rect::new(a.x, y, a.w, 32.0), &mut self.own_question, &tr("Your question"));
            y += 40.0;
            let list: Vec<&Offer> = offers().iter().filter(|o| can(&o.call, kind)).collect();
            let names: Vec<String> = std::iter::once(tr("Add a step…")).chain(list.iter().map(|o| format!("{}: {}", tr_dyn(o.view), tr_dyn(o.label)))).collect();
            let w = 330.0f32.min(a.w);
            if let Some(i) = act::dropdown(ui, "add", id("guided-add"), ui.at(a, 0.0, w, y, 30.0), &names, 0).filter(|i| *i > 0) {
                let line = list[i - 1].call.clone();
                self.add(&line);
            }
            y += 38.0;
            act::text_area(ui, "investigate", id("guided-own-s"), Rect::new(a.x, y, a.w, 92.0), &mut self.own_steps, &tr("One step per line"));
            y += 98.0;
            let h = ui.paragraph(Rect::new(a.x, y, a.w.min(860.0), 20.0), &tr("After a step write | and what you expect of its numbers, such as bits_per_character < 3. The names are those the Results button of that page saves."), 11.5, Font::Regular, t.muted);
            y += h + 10.0;
        }
        // One row: the guess and the button (two rows where they do not fit).
        let head = tr("What do you think?");
        let hw = (ui.text_width(&head, 13.0, Font::Bold) + 14.0).min(a.w);
        ui.label(ui.at(a, 0.0, hw, y + 4.0, 18.0), &head, 13.0, Font::Bold, t.ink);
        let mut x = hw;
        for (i, name) in self.answers().iter().enumerate() {
            let label = tr(name);
            let w = (pill_width(ui, &label) + 8.0).min(a.w);
            if x + w > a.w && x > 0.0 {
                x = 0.0;
                y += 32.0;
            }
            modeldive_ui::audit::bind("choose");
            if small_pill(ui, ui.at(a, x, w, y, 26.0), &label, self.guess == Some(i), None) && self.run.is_none() {
                self.guess = if self.guess == Some(i) { None } else { Some(i) };
            }
            x += w + 6.0;
        }
        let label = if running { tr("Stop") } else if self.run.is_some() { tr("Investigate again") } else { tr("Investigate") };
        let bw = ui.button_width(&label).max(120.0);
        let save = tr("Save the report…");
        let sw = if self.run.is_some() && !running { ui.button_width(&save) + 8.0 } else { 0.0 };
        if x + 10.0 + bw + sw > a.w {
            y += 34.0;
        }
        let (action, look) = if running { ("stop", ButtonKind::Normal) } else { ("investigate", ButtonKind::Primary) };
        if act::button(ui, action, ui.at(a, a.w - bw, bw, y - 2.0, 30.0), &label, look) {
            match self.run.as_ref().filter(|_| running) {
                Some(r) => lock(r).stop = true,
                None => self.start_next = true,
            }
        }
        if sw > 0.0 && act::button(ui, "save", ui.at(a, a.w - bw - sw, sw - 8.0, y - 2.0, 30.0), &save, ButtonKind::Normal) {
            modeldive_ui::request_save("investigation.md");
        }
        y += 40.0;
        if let Some(e) = &self.error {
            y += super::creative5::depth_parts::warn(ui, Rect::new(a.x, y, a.w, 0.0), e);
        }
        y - top
    }

    /// The picture of the investigation: its steps as a path, and the evidence on a balance with
    /// a pan for every answer. Each finding is a weight on the pan of the answer it speaks for.
    /// What the steps found is written out under it.
    fn findings(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect, top: f32, kind: ModelKind, room: f32) -> f32 {
        let t = ui.theme.clone();
        let now = ui.input.time;
        let mut y = top;
        let run = self.run.clone();
        let g = run.as_ref().map(|r| lock(r));
        // The steps: from the run, or what will be run.
        let steps: Vec<(String, String, String, State)> = match &g {
            Some(g) => g.titles.iter().cloned().zip(g.steps.iter().cloned()).map(|((a, b, c), s)| (a, b, c, s)).collect(),
            None => self.plan(kind).unwrap_or_default().into_iter().map(|p| (p.title, p.why, p.call, State::default())).collect(),
        };
        let answers: Vec<String> = match &g {
            Some(g) => g.answers.clone(),
            None => self.answers().iter().map(|s| tr(s)).collect(),
        };
        let concl = g.as_ref().map(|g| g.conclusion());
        let verdict = g.as_ref().filter(|g| g.finished).map(|g| if g.stop { tr("Stopped before every step was done.") } else { g.verdict() });
        let guess = g.as_ref().map_or(self.guess, |g| g.guess);
        drop(g);
        let stage = Rect::new(a.x, y, a.w, room.clamp(250.0, 640.0));
        sc::ground(ui, stage);
        // The path of the steps along the top.
        let n = steps.len().max(1);
        let col_w = stage.w / n as f32;
        let open = tr("Open the page");
        let ow = ui.button_width(&open).min(col_w - 8.0);
        let node_y = stage.y + 30.0;
        let scale = ui.canvas.scale;
        for (i, (title, why, call, st)) in steps.iter().enumerate() {
            let col = ui.at(stage, i as f32 * col_w, col_w, stage.y, 112.0);
            let cx = col.x + col.w / 2.0;
            let tint = [t.muted, t.series, t.good, t.critical][st.status.min(3) as usize];
            if i + 1 < steps.len() {
                // The way to the next step is drawn once this one is done.
                let to = if ui.state.rtl { cx - col_w } else { cx + col_w };
                let far = if st.status == 2 { 1.0 } else if st.status == 1 { st.progress.clamp(0.0, 1.0) } else { 0.0 };
                ui.canvas.line(cx, node_y, to, node_y, 2.0, t.border);
                if far > 0.0 {
                    ui.canvas.line(cx, node_y, cx + (to - cx) * far, node_y, 2.5, t.good);
                }
            }
            ui.canvas.fill_circle(cx, node_y, 14.0, t.surface);
            ui.canvas.fill_circle(cx, node_y, 13.0, tint.with_alpha(if st.status == 0 { 0.2 } else { 0.92 }));
            if st.status == 1 {
                // The one at work has a piece of ring going round it.
                let arc: Vec<(f32, f32)> = (0..=10).map(|k| { let ang = now as f32 * 5.0 + k as f32 * 0.16; (cx + ang.cos() * 18.0, node_y + ang.sin() * 18.0) }).collect();
                ui.canvas.polyline(&arc, 2.5, tint);
            }
            ui.label_center(Rect::new(cx - 13.0, node_y - 9.0, 26.0, 18.0), &digits(&(i + 1).to_string()), 12.0, Font::Bold, if st.status == 0 { t.ink } else { modeldive_ui::Color::WHITE });
            let lines = ui.text.wrap(title, col_w - 14.0, 12.0, Font::Bold, scale);
            for (k, line) in lines.iter().take(2).enumerate() {
                ui.label_center(Rect::new(col.x + 7.0, node_y + 18.0 + 15.0 * k as f32, col_w - 14.0, 15.0), line, 12.0, Font::Bold, t.ink);
            }
            let under = node_y + 20.0 + 15.0 * lines.len().clamp(1, 2) as f32;
            let state = match st.status {
                1 => tr("Running"),
                2 => trf("{} s", &[&f1(st.seconds)]),
                3 => tr("Failed"),
                _ => String::new(),
            };
            let text = if st.status == 3 { st.summary.clone() } else { why.clone() };
            ui.tooltip(Rect::new(col.x + 4.0, stage.y + 8.0, col_w - 8.0, under - stage.y - 8.0), if state.is_empty() { format!("{title}\n{text}") } else { format!("{title} · {state}\n{text}") });
            if let Some(v) = view_of(call) {
                if act::button(ui, "choose", Rect::new(cx - ow / 2.0, under, ow, 24.0), &open, ButtonKind::Ghost) {
                    ctx.go = Some(Target { view: v.into(), ..Default::default() });
                }
            }
        }
        // The balance. With two answers a beam tips to the heavier; with more, every pan hangs
        // lower the more it holds.
        let na = answers.len().max(1);
        let points: Vec<u32> = concl.as_ref().map_or_else(|| vec![0; na], |c| c.points.clone());
        let most = points.iter().copied().max().unwrap_or(0).max(1) as f32;
        let lean = if na == 2 { (points[1] as f32 - points[0] as f32) / (points[0] + points[1]).max(1) as f32 } else { 0.0 };
        // The beam moves to where the weights put it.
        if now > 0.0 && (self.lean - lean).abs() > 0.004 {
            self.lean += (lean - self.lean) * 0.12;
            ui.state.animating = true;
        } else {
            self.lean = lean;
        }
        let cap_h = 62.0;
        let bal = Rect::new(stage.x + 16.0, stage.y + 120.0, stage.w - 32.0, (stage.h - 120.0 - cap_h).max(70.0));
        let (cx, top_y) = (bal.x + bal.w / 2.0, bal.y + 8.0);
        let hang = (bal.h * 0.3).clamp(18.0, 60.0);
        let pan_w = (bal.w / na as f32 - 24.0).clamp(60.0, 190.0);
        let half = if na == 2 { (bal.w * 0.27).min(250.0) } else { bal.w / 2.0 - pan_w / 2.0 - 6.0 };
        let dir = if ui.state.rtl { -1.0 } else { 1.0 };
        let ang = self.lean * 0.2;
        let ink = t.ink2;
        let mut pans = Vec::new();
        if na == 2 {
            let (dx, dy) = (half * ang.cos(), half * ang.sin());
            let ends = [(cx - dir * dx, top_y + 14.0 - dy), (cx + dir * dx, top_y + 14.0 + dy)];
            ui.canvas.line(cx, top_y + 14.0, cx, bal.bottom() - 6.0, 3.0, ink.with_alpha(0.5));
            ui.canvas.line(cx - 36.0, bal.bottom() - 6.0, cx + 36.0, bal.bottom() - 6.0, 4.0, ink.with_alpha(0.5));
            ui.canvas.line(ends[0].0, ends[0].1, ends[1].0, ends[1].1, 3.5, ink);
            ui.canvas.fill_circle(cx, top_y + 14.0, 6.0, ink);
            pans.extend(ends);
        } else {
            ui.canvas.line(cx - half - 10.0, top_y, cx + half + 10.0, top_y, 3.5, ink);
            for (i, p) in points.iter().enumerate().take(na) {
                let u = if na > 1 { i as f32 / (na - 1) as f32 - 0.5 } else { 0.0 };
                pans.push((cx + dir * u * 2.0 * half, top_y + (bal.h * 0.22) * *p as f32 / most));
            }
        }
        let findings: Vec<&Finding> = steps.iter().flat_map(|s| s.3.findings.iter()).collect();
        for (i, (px, end_y)) in pans.iter().copied().enumerate() {
            let py = end_y + hang;
            let won = concl.as_ref().is_some_and(|c| c.answer == Some(i));
            let tint = if won { t.good } else if guess == Some(i) { t.series } else { ink };
            ui.canvas.line(px, end_y, px - pan_w / 2.0, py, 1.3, ink.with_alpha(0.6));
            ui.canvas.line(px, end_y, px + pan_w / 2.0, py, 1.3, ink.with_alpha(0.6));
            ui.canvas.fill_circle(px, end_y, 3.5, ink);
            ui.canvas.fill_round_rect(Rect::new(px - pan_w / 2.0 - 4.0, py, pan_w + 8.0, 6.0), 3.0, tint);
            // The weights on this pan, side by side.
            let mine: Vec<&&Finding> = findings.iter().filter(|f| f.answer == Some(i)).collect();
            let radius = |w: u32| 7.0 + 3.0 * w.min(3) as f32;
            let wide: f32 = mine.iter().map(|f| radius(f.weight) * 2.0 + 4.0).sum();
            let mut x = px - wide.min(pan_w) / 2.0;
            let squeeze = (pan_w / wide.max(1.0)).min(1.0);
            for f in mine {
                let rad = radius(f.weight) * squeeze.max(0.5);
                ui.canvas.fill_circle(x + rad, py - rad, rad, if won { t.good } else { t.series });
                ui.label_center(Rect::new(x, py - rad - 8.0, rad * 2.0, 16.0), &digits(&f.weight.to_string()), 10.5, Font::Bold, t.on_accent);
                ui.tooltip(Rect::new(x, py - rad * 2.0, rad * 2.0, rad * 2.0), format!("{}\n{}", f.text, trf("Speaks for: {} ({} of 3)", &[&answers[i], &f.weight])));
                x += (rad * 2.0 + 4.0) * squeeze;
            }
            // Under the pan: the answer and what it gathered.
            let lw = (bal.w / na as f32 - 8.0).min(280.0);
            let lines = ui.text.wrap(&answers[i], lw, 12.0, Font::Medium, scale);
            for (k, line) in lines.iter().take(2).enumerate() {
                ui.label_center(Rect::new(px - lw / 2.0, py + 12.0 + 15.0 * k as f32, lw, 15.0), line, 12.0, if won { Font::Bold } else { Font::Medium }, if won { t.ink } else { t.ink2 });
            }
            if concl.is_some() {
                ui.label_center(Rect::new(px - 30.0, py + 14.0 + 15.0 * lines.len().clamp(1, 2) as f32, 60.0, 18.0), &digits(&points[i].to_string()), 14.0, Font::Bold, tint);
            }
        }
        // What counts for neither lies on the ground.
        let idle: Vec<&&Finding> = findings.iter().filter(|f| f.answer.is_none()).collect();
        for (k, f) in idle.iter().enumerate() {
            let x = cx + 56.0 + k as f32 * 20.0;
            ui.canvas.fill_circle(x, bal.bottom() - 13.0, 7.0, t.muted.with_alpha(0.55));
            ui.tooltip(Rect::new(x - 9.0, bal.bottom() - 22.0, 18.0, 18.0), format!("{}\n{}", f.text, tr("Counts for neither")));
        }
        // One sentence under the picture: the verdict, the step at work, or why to guess first.
        let at_work = steps.iter().find(|s| s.3.status == 1).map(|s| (s.0.clone(), format!("{}\n{}", s.0, s.1)));
        match (verdict, at_work) {
            (Some(v), _) => {
                sc::caption(ui, stage, &sc::one_sentence(&v), &v, 8.0);
            }
            (None, Some((say, full))) => {
                sc::caption(ui, stage, &say, &full, 8.0);
            }
            _ if guess.is_none() && self.run.is_none() => {
                sc::caption(ui, stage, &tr("A guess made before the run keeps you honest. You may leave it out."), "", 8.0);
            }
            _ => {}
        }
        y += stage.h + 12.0;
        // What every step found, in words.
        for (i, (title, _, _, st)) in steps.iter().enumerate() {
            if st.findings.is_empty() && st.status != 3 {
                continue;
            }
            let w = a.w - 66.0;
            let mut rows = Vec::new();
            for f in &st.findings {
                let tail = match f.answer.and_then(|k| answers.get(k)) {
                    Some(k) => trf("Speaks for: {} ({} of 3)", &[k, &f.weight]),
                    None => tr("Counts for neither"),
                };
                let h = ui.paragraph_height(w, &f.text, 13.0, Font::Medium);
                rows.push((f, tail, h));
            }
            let th = if st.status == 3 { ui.paragraph_height(w, &st.summary, 12.0, Font::Regular) + 6.0 } else { 0.0 };
            let h = 42.0 + th + rows.iter().map(|r| r.2 + 28.0).sum::<f32>();
            let c = Rect::new(a.x, y, a.w, h);
            ui.card(c);
            let col = [t.muted, t.series, t.good, t.critical][st.status.min(3) as usize];
            let dot = ui.at(c, 14.0, 24.0, y + 9.0, 24.0);
            ui.canvas.fill_circle(dot.x + 12.0, dot.y + 12.0, 12.0, col.with_alpha(0.9));
            ui.label_center(dot, &digits(&(i + 1).to_string()), 12.0, Font::Bold, modeldive_ui::Color::WHITE);
            ui.label(ui.at(c, 50.0, w, y + 10.0, 22.0), title, 13.0, Font::Bold, t.ink);
            let mut yy = y + 36.0;
            if st.status == 3 {
                ui.paragraph(ui.at(c, 50.0, w, yy, th), &st.summary, 12.0, Font::Regular, t.critical);
                yy += th;
            }
            for (f, tail, h) in rows {
                ui.paragraph(ui.at(c, 50.0, w, yy, h), &f.text, 13.0, Font::Medium, t.ink);
                ui.label(ui.at(c, 50.0, w, yy + h + 2.0, 18.0), &tail, 11.5, Font::Regular, if f.answer.is_some() { t.series_strong } else { t.muted });
                yy += h + 28.0;
            }
            y += h + 10.0;
        }
        y - top
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_conclusion_is_no_surer_than_its_evidence() {
        let of = |v: &[(usize, u32)]| { let f: Vec<Finding> = v.iter().map(|x| says(x.0, x.1, String::new())).collect(); conclude(&f.iter().collect::<Vec<_>>(), 3) };
        assert_eq!(of(&[]).answer, None);
        assert_eq!((of(&[(1, 1)]).answer, of(&[(1, 1)]).sure), (Some(1), 1));
        // One finding alone is never strong, however heavy.
        assert_eq!(of(&[(0, 3)]).sure, 2);
        assert_eq!(of(&[(0, 2), (0, 1)]).sure, 3);
        // Evidence against takes from it, and a draw decides nothing.
        assert_eq!((of(&[(0, 2), (0, 1), (2, 2)]).answer, of(&[(0, 2), (0, 1), (2, 2)]).sure), (Some(0), 1));
        assert_eq!(of(&[(0, 2), (1, 2)]).answer, None);
    }

    #[test]
    fn every_step_names_a_real_action() {
        for q in &QUESTIONS {
            for s in q.steps {
                let view = view_of(s.call).unwrap_or_else(|| panic!("{}", s.call));
                let action = s.call.rsplit('.').next().unwrap();
                assert!(super::super::meta().iter().any(|m| m.name == view && m.actions.iter().any(|a| a.0 == action)), "{}", s.call);
                Json::parse(s.args).unwrap();
            }
        }
        assert_eq!(KEYS.len(), QUESTIONS.len() + 1);
        assert!(QUESTIONS.iter().zip(KEYS).all(|(q, k)| q.key == k));
        // Every kind of model has questions of its own; a language model has them all.
        assert!(ALL_KINDS.iter().all(|k| QUESTIONS.iter().filter(|q| fits(q, *k)).count() >= 2));
        assert_eq!(QUESTIONS.iter().filter(|q| fits(q, ModelKind::TextGeneration)).count(), QUESTIONS.len());
    }

    #[test]
    fn own_steps_are_read_and_judged() {
        let (call, e) = own_step("view.health.check | tensors > 3").unwrap();
        assert_eq!(call, "view.health.check");
        let j = obj! { "tensors" => 5, "permutation" => obj! { "p" => 0.01 }, "rows" => Json::Array(vec![Json::from(1), Json::from(2)]) };
        assert_eq!(judge(e.as_ref(), &j)[0].answer, Some(0));
        assert_eq!(number_at(&j, "permutation.p"), Some(0.01));
        assert_eq!(number_at(&j, "rows"), Some(2.0));
        assert_eq!(judge(own_step("view.health.check | permutation.p > 0.5").unwrap().1.as_ref(), &j)[0].answer, Some(1));
        assert_eq!(judge(own_step("view.health.check | nothing > 1").unwrap().1.as_ref(), &j)[0].answer, None);
        assert!(own_step("view.none.at_all").is_err() && own_step("view.health.check | tensors 3").is_err());
    }

    #[test]
    fn shared_words_do_not_pass_for_a_fact() {
        let step = |gain: f64| obj! { "step" => obj! { "loss_before" => 5.0, "loss_after" => 3.0, "others" => Json::Array(vec![obj! { "loss_before" => 5.0, "loss_after" => 5.0 - gain }]) } };
        let sum = |a: f64, b: f64| { let f: Vec<Finding> = learned(&step(a)).into_iter().chain(scrambled(&step(b))).collect(); conclude(&f.iter().collect::<Vec<_>>(), 2).answer };
        assert_eq!((sum(1.8, 1.7), sum(1.8, 0.2), sum(0.1, 0.1)), (Some(0), Some(1), Some(0)));
    }

    #[test]
    fn readings_of_the_pages_data() {
        let j = obj! { "looking_back" => Json::Array([(2, 9.0), (4, 6.0), (8, 5.1), (16, 5.0)].iter().map(|(t, b)| obj! { "tokens" => *t, "bits_per_token" => *b }).collect()) };
        assert_eq!(reach(&j)[0].answer, Some(0));
        let j = obj! { "compared" => Json::Array(vec![obj! { "verdict" => "derived", "similarity" => 0.98, "name" => "base" }]) };
        assert_eq!((relatives(&j)[0].answer, relatives(&j)[0].weight), (Some(0), 3));
        let probe = |best: i64, p: f64, words: f64| obj! { "property" => "x", "best_layer" => best, "best_accuracy" => 0.9, "words_alone" => words, "permutation" => obj! { "p" => p }, "layers" => Json::Array(vec![Json::Null; 13]) };
        assert_eq!(placed(&probe(12, 0.01, 0.5))[0].answer, Some(2));
        assert_eq!(placed(&probe(6, 0.01, 0.5))[0].answer, Some(1));
        assert_eq!(placed(&probe(6, 0.4, 0.5))[0].answer, Some(3));
        assert_eq!(placed(&probe(1, 0.01, 0.95))[0].weight, 1);
    }
}
