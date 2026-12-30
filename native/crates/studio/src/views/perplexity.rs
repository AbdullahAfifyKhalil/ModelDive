//! Perplexity: how surprised the model is by a text, and what it expected instead. One text is
//! held against plainer guessers and against a kept reading of another model; two texts are
//! weighed against each other; the page also measures how much looking back helps and in which
//! languages the model is at home.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative5::depth_parts::{bar, grow, model_name, numbers, own, pct, say, short, warn};
use super::perplexity_read::{apart, read, Ask, Reading};
use super::probe::{need_probe, Probe};
use super::{empty, error, header, working, ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use super::learning::shown;
use crate::components::stagecraft;
use crate::components::{act, open_in_menu, open_in_width, pill_width, segmented_fit, segmented_strip, segmented_width, small_pill};
use crate::jobs::Job;
use crate::lang::{digits, mark, tr, trf};
use crate::util::{self, ltr, thousands};
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

const TABS: [&str; 4] = [mark("One text"), mark("Two texts"), mark("Looking back"), mark("Languages")];
const TAB_KEYS: [&str; 4] = ["text", "pair", "context", "languages"];
const UNITS: [&str; 3] = [mark("Tokens"), mark("Words"), mark("Sentences")];
const UNIT_KEYS: [&str; 3] = ["token", "word", "sentence"];
const WINDOWS: [usize; 6] = [8, 32, 128, 512, 1024, 4096];
/// A text shorter than this says little about the model.
const SHORT: usize = 50;
/// Surprise shown at full strength, in bits.
const FULL: f64 = 12.0;

const EXAMPLE: &str = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.";
const SOURCE: &str = "The house is small, but the garden is large.";

/// Ordinary writing, made for this page, so no model has learned it by heart.
pub(super) const ORDINARY: &str = "On Tuesday the bus was late again, so I walked. The road runs along the river for a mile and then turns up past the school, where someone had left a red bicycle against the gate. By the time I reached the office it had started to rain. My sister called to ask whether I still had her blue coat, and I said I thought it was in the car. We agreed to meet on Saturday if the weather was better. In the afternoon I finished the report, sent it to two people, and made some tea.";

const PAIRS: [(&str, &str, &str); 4] = [
    (mark("Grammar"), "The keys to the cabinet are on the table.", "The keys to the cabinet is on the table."),
    (mark("Meaning"), "She poured the milk into the glass.", "She poured the glass into the milk."),
    (mark("Fact"), "The capital of France is Paris.", "The capital of France is Rome."),
    (mark("Order"), "We went home because it was late.", "We late home was because it went."),
];

/// The first article of the Universal Declaration of Human Rights: the same thing said in twelve
/// languages, by the United Nations' own translators.
pub(super) const LANGUAGES: [(&str, &str); 12] = [
    ("English", "All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience and should act towards one another in a spirit of brotherhood."),
    ("Français", "Tous les êtres humains naissent libres et égaux en dignité et en droits. Ils sont doués de raison et de conscience et doivent agir les uns envers les autres dans un esprit de fraternité."),
    ("Español", "Todos los seres humanos nacen libres e iguales en dignidad y derechos y, dotados como están de razón y conciencia, deben comportarse fraternalmente los unos con los otros."),
    ("Português", "Todos os seres humanos nascem livres e iguais em dignidade e em direitos. Dotados de razão e de consciência, devem agir uns para com os outros em espírito de fraternidade."),
    ("Deutsch", "Alle Menschen sind frei und gleich an Würde und Rechten geboren. Sie sind mit Vernunft und Gewissen begabt und sollen einander im Geist der Brüderlichkeit begegnen."),
    ("Русский", "Все люди рождаются свободными и равными в своем достоинстве и правах. Они наделены разумом и совестью и должны поступать в отношении друг друга в духе братства."),
    ("Türkçe", "Bütün insanlar hür, haysiyet ve haklar bakımından eşit doğarlar. Akıl ve vicdana sahiptirler ve birbirlerine karşı kardeşlik zihniyeti ile hareket etmelidirler."),
    ("العربية", "يولد جميع الناس أحرارًا متساوين في الكرامة والحقوق. وقد وهبوا عقلاً وضميرًا وعليهم أن يعامل بعضهم بعضًا بروح الإخاء."),
    ("हिन्दी", "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है। उन्हें बुद्धि और अन्तरात्मा की देन प्राप्त है और परस्पर उन्हें भाईचारे के भाव से बर्ताव करना चाहिए।"),
    ("Bahasa Indonesia", "Semua orang dilahirkan merdeka dan mempunyai martabat dan hak-hak yang sama. Mereka dikaruniai akal dan hati nurani dan hendaknya bergaul satu sama lain dalam semangat persaudaraan."),
    ("中文", "人人生而自由，在尊严和权利上一律平等。他们赋有理性和良心，并应以兄弟关系的精神相对待。"),
    ("日本語", "すべての人間は、生れながらにして自由であり、かつ、尊厳と権利とについて平等である。人間は、理性と良心とを授けられており、互いに同胞の精神をもって行動しなければならない。"),
];

/// Something the reading is held against.
struct Beside {
    name: String,
    key: &'static str,
    per_char: f64,
}

struct One {
    reading: Reading,
    beside: Vec<Beside>,
    text: String,
    masked: bool,
}

struct Kept {
    model: String,
    text: String,
    reading: Reading,
}

struct Tongue {
    name: &'static str,
    /// None when the tokenizer cannot write it.
    reading: Option<Reading>,
    lost: usize,
}

pub struct Perplexity {
    text: String,
    other: String,
    source: String,
    language: Option<String>,
    file: Option<String>,
    choosing: bool,
    tab: usize,
    unit: usize,
    window: usize,
    limit: usize,
    one: Option<Job<One>>,
    pair: Option<Job<(Reading, Reading)>>,
    looks: Option<Job<Vec<(usize, f64)>>>,
    tongues: Option<Job<Vec<Tongue>>>,
    kept: Option<Kept>,
    keep_next: bool,
    run_next: bool,
    no_engine: bool,
    chosen: Option<usize>,
    widths: Vec<f32>,
}

impl Default for Perplexity {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_PERPLEXITY_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(3);
        Perplexity { text: EXAMPLE.into(), other: String::new(), source: SOURCE.into(), language: None, file: None, choosing: false, tab, unit: 0, window: 1024, limit: 8192, one: None, pair: None, looks: None, tongues: None, kept: None, keep_next: false, run_next: false, no_engine: false, chosen: None, widths: Vec::new() }
    }
}

fn n2(v: f64) -> String {
    let s = if !v.is_finite() { "∞".to_string() } else if v.abs() >= 10000.0 { format!("{v:.2e}") } else if v.abs() >= 100.0 { format!("{v:.0}") } else { format!("{v:.2}") };
    ltr(digits(&s))
}

fn done<T: Send + 'static>(j: &Option<Job<T>>) -> Option<&T> {
    j.as_ref()?.result.as_ref()?.as_ref().ok()
}

fn waits<T: Send + 'static>(j: &Option<Job<T>>) -> bool {
    j.as_ref().is_some_and(|j| j.result.is_none())
}

/// The text to read when a file was chosen: its beginning, enough for the limit.
fn load(path: &str, limit: usize) -> Result<String, String> {
    use std::io::Read;
    let mut raw = Vec::new();
    std::fs::File::open(path).and_then(|f| f.take(limit as u64 * 16).read_to_end(&mut raw)).map_err(|e| e.to_string())?;
    if raw.iter().take(4096).any(|b| *b == 0) {
        return Err(tr("This is not a text file."));
    }
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

/// What one reading says, in a sentence, and whether it is a warning.
fn verdict(o: &One) -> (String, bool) {
    let r = &o.reading;
    let of = |k: &str| o.beside.iter().find(|b| b.key == k).map(|b| b.per_char);
    let mine = r.per_char();
    if let Some(l) = of("letters").filter(|l| mine > *l) {
        return (trf("The model does not know this kind of text: it needs {} bits for each character, and a plain table of how often each letter occurs needs {}.", &[&n2(mine), &n2(l)]), true);
    }
    if let Some(s) = of("no_source") {
        return if s > mine * 1.05 { (trf("Reading the source saves {} of every {} bits, so the translation really follows it.", &[&n2(s - mine), &n2(s)]), false) } else { (tr("The target is no easier with its source than without it: the model does not see one as a translation of the other."), true) };
    }
    if let Some(s) = of("shuffled").filter(|_| r.pieces.len() >= 12) {
        if mine > s * 0.97 {
            return (tr("The same words in a random order are as easy for the model, so it is not following the sentences."), true);
        }
        if let Some(p) = of("ordinary") {
            let word = if mine < p * 0.7 { tr("Much easier than ordinary writing: the model may know this text, or one very like it.") } else if mine > p * 1.4 { tr("Harder than ordinary writing: an unusual subject, style or language for this model.") } else { tr("About as easy as ordinary writing.") };
            return (word, false);
        }
    }
    (trf("On average the model hesitated between {} equally likely tokens.", &[&n2(r.perplexity())]), false)
}

/// Which of two texts the model finds likelier, said only as strongly as the numbers allow.
fn weigh(a: &Reading, b: &Reading) -> String {
    let shared = a.words.iter().filter(|w| b.words.iter().any(|v| a.span_text(w).trim() == b.span_text(v).trim())).count();
    if shared * 2 >= a.words.len().max(b.words.len()) {
        let d = b.bits() - a.bits();
        let who = if d >= 0.0 { "A" } else { "B" };
        if d.abs() < 0.5 {
            return tr("The model finds the two about equally likely.");
        }
        return trf("The model finds {} likelier, by {} bits: 1 to {} against the other.", &[&who, &n2(d.abs()), &n2(d.abs().exp2())]);
    }
    let (d, e) = (b.per_char() - a.per_char(), 1.96 * a.per_char_error().hypot(b.per_char_error()));
    if !e.is_finite() || d.abs() < e {
        trf("The texts are too short to tell apart: they differ by {} bits per character, and chance alone moves that by {}.", &[&n2(d.abs()), &n2(e)])
    } else {
        trf("Text {} is easier: {} bits per character less, more than chance moves it ({}).", &[&if d > 0.0 { "A" } else { "B" }, &n2(d.abs()), &n2(e)])
    }
}

fn looking_back(v: &[(usize, f64)]) -> String {
    let (Some(first), Some(last)) = (v.first(), v.last()) else { return String::new() };
    let gain = first.1 - last.1;
    if gain < first.1 * 0.03 {
        return tr("Looking further back does not help here: the model guesses from the last few tokens alone.");
    }
    let enough = v.iter().find(|x| x.1 - last.1 <= gain * 0.1).unwrap_or(last);
    trf("Looking back saves {} bits per token. Nine tenths of that is reached with {} tokens.", &[&n2(gain), &enough.0])
}

fn reading_json(r: &Reading) -> Json {
    let group = |g: &[std::ops::Range<usize>]| Json::Array(g.iter().take(4096).map(|w| obj! { "text" => r.span_text(w), "bits" => r.span_bits(w), "tokens" => w.len() }).collect());
    let (lo, hi) = r.range();
    let fin = |v: f64| if v.is_finite() { Json::from(v) } else { Json::Null };
    obj! {
        "perplexity" => r.perplexity(), "perplexity_low" => fin(lo), "perplexity_high" => fin(hi), "tokens" => r.pieces.len(), "characters" => r.chars(),
        "bits" => r.bits(), "bits_per_token" => r.per_token(), "bits_per_character" => r.per_char(), "first_guess_right" => r.first_guess(),
        "characters_not_in_vocabulary" => r.lost, "tokens_of_whole_text" => r.cut_from.map(|n| n as i64),
        "words" => group(&r.words), "sentences" => group(&r.sentences),
        "per_token" => Json::Array(r.pieces.iter().take(4096).map(|p| obj! { "piece" => p.text.clone(), "surprise" => f64::from(p.nats), "bits" => f64::from(p.nats) / std::f64::consts::LN_2, "probability" => f64::from(-p.nats).exp(), "rank" => i64::from(p.rank), "doubt_bits" => f64::from(p.doubt), "expected" => p.expected.first().map(|e| e.0.clone()), "expected_chance" => p.expected.first().map(|e| f64::from(e.1)) }).collect())
    }
}

impl Perplexity {
    fn ask(&self) -> Ask {
        Ask { text: self.text.clone(), source: self.source.clone(), language: self.language.clone(), window: self.window, limit: self.limit, keep: 6 }
    }
    fn running(&self) -> bool {
        waits(&self.one) || waits(&self.pair) || waits(&self.looks) || waits(&self.tongues)
    }
    fn start(&mut self, p: &Probe, model: String) {
        let (p, mut a) = (p.clone(), self.ask());
        match self.tab {
            0 => {
                self.chosen = None;
                self.widths.clear();
                let file = self.file.clone();
                self.one = Some(Job::spawn_model(move |j| {
                    if let Some(f) = &file {
                        a.text = load(f, a.limit)?;
                    }
                    let mut reading = read(&p, &a, &|k| j.set(k as f32 * 0.6, ""))?;
                    if file.is_some() && reading.cut_from.is_none() {
                        let size = std::fs::metadata(file.as_deref().unwrap_or_default()).map(|m| m.len()).unwrap_or(0) as usize;
                        reading.cut_from = (size > a.text.len()).then(|| reading.pieces.len() * (size / a.text.len().max(1)));
                    }
                    let mut beside = Vec::new();
                    // The comparisons read at most a page: enough for an average.
                    let page: String = a.text.chars().take(2000).collect();
                    let small = |text: String, source: String| Ask { text, source, keep: 0, ..a.clone() };
                    let mut add = |name: String, key: &'static str, ask: Ask, k: f32| {
                        j.set(k, "");
                        if let Ok(r) = read(&p, &ask, &|_| {}) {
                            beside.push(Beside { name, key, per_char: r.per_char() });
                        }
                    };
                    if matches!(p, Probe::S2s(_)) {
                        add(tr("Without its source"), "no_source", small(page.clone(), String::new()), 0.7);
                    } else {
                        add(tr("Ordinary English writing"), "ordinary", small(ORDINARY.into(), String::new()), 0.8);
                    }
                    add(tr("The same words, shuffled"), "shuffled", small(super::creative3::shuffled_words(&page), a.source.clone()), 0.9);
                    beside.push(Beside { name: tr("Letter counts alone"), key: "letters", per_char: modeldive_engine::measure2::letters_alone(&page) });
                    let title: String = file.unwrap_or_else(|| a.text.chars().take(48).collect());
                    crate::results::append(&crate::results::Record::new("perplexity", &model, &title, vec![("perplexity".into(), reading.perplexity()), ("bits_per_character".into(), reading.per_char()), ("tokens".into(), reading.pieces.len() as f64)]));
                    Ok(One { reading, beside, text: a.text, masked: matches!(p, Probe::Enc(_)) })
                }));
            }
            1 => {
                let other = self.other.clone();
                self.pair = Some(Job::spawn_model(move |j| {
                    let x = read(&p, &a, &|k| j.set(k as f32 * 0.5, ""))?;
                    a.text = other;
                    Ok((x, read(&p, &a, &|k| j.set(0.5 + k as f32 * 0.5, ""))?))
                }));
            }
            2 => {
                let file = self.file.clone();
                self.looks = Some(Job::spawn_model(move |j| {
                    let Probe::Llm(e) = &p else { return Err(tr("Only a model that reads from left to right looks back.")) };
                    if let Some(f) = &file {
                        a.text = load(f, a.limit)?;
                    }
                    let mut ids = super::perplexity_read::ids_of(e, &a.text);
                    ids.truncate(a.limit.min(4096));
                    if ids.len() < 8 {
                        return Err(tr("Too short to look back: write at least a sentence or two."));
                    }
                    let most = ids.len().min(e.model.max_positions.max(2));
                    let mut w: Vec<usize> = (1..20).map(|k| 1usize << k).take_while(|w| *w < most).collect();
                    w.push(most);
                    modeldive_engine::measure2::by_window(&e.model, &ids, &w, &|k| j.set(k as f32, "")).map_err(|x| x.to_string())
                }));
            }
            _ => {
                self.tongues = Some(Job::spawn_model(move |j| {
                    let mut out = Vec::new();
                    for (i, (name, text)) in LANGUAGES.iter().enumerate() {
                        j.set(i as f32 / LANGUAGES.len() as f32, *name);
                        let r = read(&p, &Ask { text: (*text).into(), keep: 0, ..a.clone() }, &|_| {});
                        match r {
                            Ok(r) => {
                                let share = r.lost as f64 / text.chars().count() as f64;
                                out.push(Tongue { name, lost: r.lost, reading: (share < 0.05).then_some(r) });
                            }
                            // One language that gives no tokens is a finding; a broken run is not.
                            Err(_) if i > 0 => out.push(Tongue { name, lost: text.chars().count(), reading: None }),
                            Err(e) => return Err(e),
                        }
                    }
                    out.sort_by(|a, b| { let of = |t: &Tongue| t.reading.as_ref().map_or(f64::INFINITY, Reading::bits); of(a).total_cmp(&of(b)) });
                    Ok(out)
                }));
            }
        }
    }
}

impl View for Perplexity {
    fn name(&self) -> &'static str {
        mark("Perplexity")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("How surprised the model is by a text, token by token, and what it expected instead")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        matches!(kind, ModelKind::TextGeneration | ModelKind::Translation | ModelKind::Encoder | ModelKind::Unknown)
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        // The kept reading stays: that is how two models are compared.
        (self.one, self.pair, self.looks, self.tongues) = (None, None, None, None);
        self.language = None;
        self.chosen = None;
    }
    fn busy(&self) -> bool {
        self.running() || (self.run_next && !self.no_engine)
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let l = path.to_ascii_lowercase();
        [".txt", ".md", ".html", ".csv", ".json", ".jsonl", ".py", ".rs", ".js", ".c", ".tex", ".log"].iter().any(|e| l.ends_with(e))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.file = Some(path.to_string());
        if self.tab != 2 {
            self.tab = 0;
        }
        self.run_next = true;
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = String::from("Perplexity. ");
        if let Some(o) = done(&self.one) {
            let r = &o.reading;
            s.push_str(&format!("“{}”: perplexity {:.2}, {:.2} bits per token, {:.2} bits per character, {} tokens, first guess right {:.0}%. {} ", short(&o.text, 120), r.perplexity(), r.per_token(), r.per_char(), r.pieces.len(), r.first_guess() * 100.0, verdict(o).0));
            s.push_str(&format!("Beside it, bits per character: {}. ", o.beside.iter().map(|b| format!("{} {:.2}", b.name, b.per_char)).collect::<Vec<_>>().join(", ")));
            let mut w: Vec<_> = r.words.iter().collect();
            w.sort_by(|a, b| r.span_bits(b).total_cmp(&r.span_bits(a)));
            s.push_str(&format!("Hardest words: {}. ", w.iter().take(6).map(|w| format!("“{}” {:.1} bits (expected “{}”)", r.span_text(w).trim(), r.span_bits(w), r.pieces[w.start].expected.first().map_or("", |e| e.0.trim()))).collect::<Vec<_>>().join(", ")));
            if r.pieces.len() < SHORT {
                s.push_str("The text is short, so the average is not reliable. ");
            }
        } else {
            s.push_str(&format!("A text of {} characters, not scored yet. ", self.text.chars().count()));
        }
        if let Some((a, b)) = done(&self.pair) {
            s.push_str(&format!("Two texts: A {:.1} bits, B {:.1} bits. {} ", a.bits(), b.bits(), weigh(a, b)));
        }
        if let Some(v) = done(&self.looks) {
            s.push_str(&format!("Bits per token by how far it looks back: {}. {} ", v.iter().map(|x| format!("{}: {:.2}", x.0, x.1)).collect::<Vec<_>>().join(", "), looking_back(v)));
        }
        if let Some(v) = done(&self.tongues) {
            s.push_str(&format!("Bits for the same passage: {}. ", v.iter().map(|t| t.reading.as_ref().map_or(format!("{} cannot be written", t.name), |r| format!("{} {:.0}", t.name, r.bits()))).collect::<Vec<_>>().join(", ")));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = obj! { "text" => self.text.clone() };
        if let Some(o) = done(&self.one) {
            j = reading_json(&o.reading);
            j.insert("text", short(&o.text, 4000));
            j.insert("file", self.file.clone());
            j.insert("verdict", verdict(o).0);
            j.insert("beside", Json::Array(o.beside.iter().map(|b| obj! { "what" => b.key, "bits_per_character" => b.per_char }).collect()));
            if let Some(k) = &self.kept {
                j.insert("kept", obj! { "model" => k.model.clone(), "text" => short(&k.text, 200), "perplexity" => k.reading.perplexity(), "bits_per_character" => k.reading.per_char() });
                j.insert("differences", Json::Array(apart(&k.reading, &o.reading).into_iter().take(200).map(|(w, a, b)| obj! { "word" => w, "bits_kept" => a, "bits_now" => b }).collect()));
            }
        }
        if let Some((a, b)) = done(&self.pair) {
            j.insert("pair", Json::Array([("A", &self.text, a), ("B", &self.other, b)].iter().map(|(n, t, r)| obj! { "which" => *n, "text" => (*t).clone(), "bits" => r.bits(), "bits_per_character" => r.per_char(), "perplexity" => r.perplexity(), "tokens" => r.pieces.len() }).collect()));
            j.insert("pair_verdict", weigh(a, b));
        }
        if let Some(v) = done(&self.looks) {
            j.insert("looking_back", Json::Array(v.iter().map(|x| obj! { "tokens" => x.0, "bits_per_token" => x.1, "perplexity" => x.1.exp2() }).collect()));
        }
        if let Some(v) = done(&self.tongues) {
            j.insert("languages", Json::Array(v.iter().map(|t| obj! { "language" => t.name, "bits" => t.reading.as_ref().map(Reading::bits), "bits_per_character" => t.reading.as_ref().map(Reading::per_char), "tokens" => t.reading.as_ref().map(|r| r.pieces.len()), "characters_not_in_vocabulary" => t.lost }).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let tok = object(&[("piece", ty("string", "The token's text.")), ("bits", ty("number", "Its surprise in bits.")), ("rank", ty("integer", "Its place in the model's order, from 1.")), ("expected", ty("string", "The model's first guess instead."))]);
        let data = object(&[("perplexity", ty("number", "exp of the mean surprise.")), ("bits_per_character", ty("number", "Comparable between models with different tokenizers.")), ("beside", array_of(ty("object", "what, bits_per_character"), "Ordinary writing, the same words shuffled, letter counts alone.")), ("words", array_of(ty("object", "text, bits, tokens"), "Every word's total.")), ("sentences", array_of(ty("object", "text, bits, tokens"), "Every sentence's total.")), ("per_token", array_of(tok, "Every token."))]);
        let how = |a: A| a.int("window", "Tokens the model may look back at (default 1024).").range(2.0, 1.0e6).int("limit", "Read at most this many tokens (default 8192).").range(2.0, 262144.0).str("source", "Translation models: the source text the target is read after.").str("language", "Translation models that mark languages: the target's code.");
        vec![
            how(A::new("measure", mark("Measure perplexity"), "Score a text: perplexity with its 95% range, bits per token and per character, the surprise of every token, word and sentence with what the model expected instead, and the same measure for ordinary writing, for the words shuffled and for plain letter counts. Works for language models, translators (given `source`) and masked-word encoders.").str("text", "The text to score (default: the text in the view).")).long().returns("data", data.clone()),
            how(A::new("file", mark("Score a file"), "Score a text file from this computer, or its beginning when it is longer than `limit`.").path("path", "A text file. Without it a file dialog opens.")).long().returns("data", data.clone()),
            how(A::new("compare", mark("Compare two texts"), "Which of two texts the model finds likelier, and by how many bits. For two versions of one sentence the totals are compared, otherwise bits per character with the range chance allows.").str("a", "The first text.").str("b", "The second text.")).long().returns("data", object(&[("pair", array_of(ty("object", "which, text, bits, bits_per_character, perplexity, tokens"), "Both texts.")), ("pair_verdict", ty("string", "What the difference says."))])),
            how(A::new("context", mark("Measure how much looking back helps"), "Score the text again and again while the model may see only the last 2, 4, 8… tokens.").str("text", "The text (default: the one in the view).")).long().kinds(&["text-generation"]).returns("data", object(&[("looking_back", array_of(ty("object", "tokens, bits_per_token, perplexity"), "One entry for each length."))])),
            A::new("languages", mark("Compare languages"), "Score one passage in twelve languages (the first article of the Universal Declaration of Human Rights). The fewer bits for the same meaning, the better the model knows the language.").long().returns("data", object(&[("languages", array_of(ty("object", "language, bits, bits_per_character, tokens, characters_not_in_vocabulary"), "Best first."))])),
            A::new("keep", mark("Keep this reading beside the next"), "Keep the present reading. The next one, of another text or by another model opened after this, is shown against it, word by word when the text is the same.").bool("on", "false lets the kept reading go (default true)."),
            A::new("choose", mark("Look at one place in the text"), "Choose a token, word or sentence and show what the model expected there.").int("index", "Its number, from 0.").range(0.0, 1.0e7).choice("unit", "What the text is coloured by.", &UNIT_KEYS),
            A::new("show", mark("Show one text, two, looking back or languages"), "Choose what the page shows.").choice("what", "text, pair, context or languages.", &TAB_KEYS).req(),
            A::new("text", mark("Set the text"), "Put a text in the Perplexity view without scoring it.").str("text", "The text.").req().returns("data", data.clone()),
            A::new("read", mark("Read the score"), "The last score and each token's surprise, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let n = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        if matches!(action, "measure" | "file" | "compare" | "context") {
            self.window = n("window").unwrap_or(self.window).max(2);
            self.limit = n("limit").unwrap_or(self.limit).clamp(2, 262_144);
            self.source = s("source").unwrap_or(std::mem::take(&mut self.source));
            self.language = s("language").or(self.language.take());
        }
        match action {
            "measure" | "context" => {
                if let Some(t) = s("text") {
                    self.text = t;
                    self.file = None;
                }
                if self.text.trim().is_empty() && self.file.is_none() {
                    return None;
                }
                self.tab = if action == "measure" { 0 } else { 2 };
                self.run_next = true;
                Some(format!("scoring {} characters", self.text.chars().count()))
            }
            "file" => match s("path") {
                Some(p) => {
                    self.path_chosen(ctx, &p);
                    Some(format!("scoring {p}"))
                }
                None => {
                    self.choosing = true;
                    modeldive_ui::request_open(false);
                    Some("choosing a file".into())
                }
            },
            "compare" => {
                self.text = s("a").unwrap_or(std::mem::take(&mut self.text));
                self.other = s("b").unwrap_or(std::mem::take(&mut self.other));
                self.file = None;
                self.tab = 1;
                self.run_next = true;
                Some("weighing the two texts".into())
            }
            "languages" => {
                self.tab = 3;
                self.run_next = true;
                Some("scoring one passage in twelve languages".into())
            }
            "keep" => {
                if args.get("on").and_then(Json::as_bool) == Some(false) {
                    self.kept = None;
                    return Some("the kept reading is gone".into());
                }
                done(&self.one)?;
                self.keep_next = true;
                Some("kept; open another model or change the text and measure again".into())
            }
            "choose" => {
                if let Some(u) = s("unit").and_then(|u| UNIT_KEYS.iter().position(|k| *k == u)) {
                    self.unit = u;
                }
                self.tab = 0;
                let o = done(&self.one)?;
                self.chosen = n("index").and_then(|i| match self.unit {
                    0 => (i < o.reading.pieces.len()).then_some(i),
                    1 => o.reading.words.get(i).map(|w| w.start),
                    _ => o.reading.sentences.get(i).map(|w| w.start),
                });
                let p = self.chosen.map(|i| &o.reading.pieces[i]);
                Some(p.map_or("nothing chosen".into(), |p| format!("“{}”: {:.1} bits, place {}; expected {}", shown(&p.text), p.nats / std::f32::consts::LN_2, p.rank, p.expected.iter().map(|e| format!("“{}” {:.0}%", shown(&e.0), e.1 * 100.0)).collect::<Vec<_>>().join(", "))))
            }
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| s("what").as_deref() == Some(k))?;
                Some(format!("showing {}", TABS[self.tab]))
            }
            "text" => {
                self.text = s("text")?;
                self.file = None;
                Some("text set".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.no_engine = ctx.model.as_ref().is_some_and(|m| !self.applies(m.kind));
        let body = header(ui, r, &tr("Perplexity"), &tr("The model reads a text one token at a time and says how likely each next one was. The less it is surprised, the better it knows this kind of text."));
        let Some(p) = need_probe(ui, ctx, body) else { return };
        if self.other.is_empty() && self.pair.is_none() {
            self.other = PAIRS[0].2.into();
        }
        // The second tab opens with two versions of one sentence, not with the first tab's example.
        if self.tab == 1 && self.pair.is_none() && self.other == PAIRS[0].2 && self.text == Perplexity::default().text {
            self.text = PAIRS[0].1.into();
        }
        super::learning::roomy(ui, "ppl-page", body, 470.0, |ui, body| self.page(ui, ctx, body, p));
    }
}

impl Perplexity {
    fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, p: Probe) {
        let name = model_name(ctx);
        if std::mem::take(&mut self.keep_next) {
            if let Some(o) = done(&self.one) {
                self.kept = Some(Kept { model: name.clone(), text: o.text.clone(), reading: o.reading.clone() });
            }
        }
        let (row, body) = body.take_top(38.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "ppl-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        let impossible = match (&p, self.tab) {
            (Probe::S2s(_), 2) => Some(tr("A translator looks at the whole source, not back along one text. Its reading with and without the source is on the first tab.")),
            (Probe::Enc(_), 2) => Some(tr("This encoder sees both sides of every word at once, so there is no looking back to measure.")),
            (Probe::S2s(_), 3) => Some(tr("A translator writes the languages it was made for. Weigh two translations of one source on the second tab instead.")),
            _ => None,
        };
        if let Some(why) = impossible {
            return empty(ui, body, &tr("Not for this kind of model"), &why);
        }
        let body = self.inputs(ui, &p, body);
        let fresh = match self.tab { 0 => self.one.is_none(), 1 => self.pair.is_none(), 2 => self.looks.is_none(), _ => self.tongues.is_none() };
        if (std::mem::take(&mut self.run_next) || fresh) && !self.running() {
            self.start(&p, name);
        }
        let state = |ui: &mut Ui, k: Option<(f32, String)>, e: Option<String>| -> bool {
            if let Some((k, m)) = k {
                working(ui, body, &if m.is_empty() { tr("Scoring every token") } else { m }, k);
            } else if let Some(e) = e {
                error(ui, body, &e);
            } else {
                return true;
            }
            false
        };
        macro_rules! ready {
            ($j:expr) => {{
                let Some(j) = $j.as_mut() else { return };
                let wait = j.done().is_none().then(|| j.progress.get());
                let bad = j.result.as_ref().and_then(|r| r.as_ref().err().cloned());
                if !state(ui, wait, bad) {
                    return;
                }
            }};
        }
        match self.tab {
            0 => {
                ready!(self.one);
                self.draw_one(ui, ctx, body, matches!(p, Probe::Llm(_)));
            }
            1 => {
                ready!(self.pair);
                self.draw_pair(ui, body);
            }
            2 => {
                ready!(self.looks);
                self.draw_looks(ui, body);
            }
            _ => {
                ready!(self.tongues);
                self.draw_tongues(ui, body);
            }
        }
    }
}

impl Perplexity {
    /// The texts, what the model may see of them, and the button; returns the room left.
    fn inputs(&mut self, ui: &mut Ui, p: &Probe, body: Rect) -> Rect {
        let t = ui.theme.clone();
        let running = self.running();
        let mut body = body;
        if self.tab == 3 {
            let (row, rest) = body.take_top(40.0);
            self.go(ui, row, "languages", &tr("Measure again"), running);
            return rest;
        }
        if self.tab == 1 {
            let (strip, rest) = body.take_top(32.0);
            body = rest;
            let names: Vec<(String, f32)> = PAIRS.iter().map(|x| { let s = tr(x.0); let w = pill_width(ui, &s); (s, w) }).collect();
            let total = names.iter().map(|x| x.1 + 6.0).sum();
            let mut pick = None;
            crate::components::hstrip(ui, id("ppl-pairs"), Rect::new(strip.x, strip.y, strip.w, 26.0), total, t.page, |ui, sr, sx| {
                let mut x = 0.0;
                for (i, (s, w)) in names.iter().enumerate() {
                    modeldive_ui::audit::bind("compare");
                    if small_pill(ui, ui.at(sr, x - sx, *w, sr.y + 1.0, 24.0), s, self.text == PAIRS[i].1 && self.other == PAIRS[i].2, None) {
                        pick = Some(i);
                    }
                    x += w + 6.0;
                }
            });
            if let Some(i) = pick {
                self.text = PAIRS[i].1.into();
                self.other = PAIRS[i].2.into();
                self.file = None;
                self.run_next = true;
            }
        }
        if matches!(p, Probe::S2s(_)) {
            let (row, rest) = body.take_top(40.0);
            body = rest;
            act::text_field(ui, "measure", id("ppl-source"), Rect::new(row.x, row.y, row.w, 32.0), &mut self.source, &tr("The source it translates"));
        }
        let h = if body.h < 380.0 { 54.0 } else { 74.0 };
        let (row, rest) = body.take_top(h + 8.0);
        body = rest;
        let row = Rect::new(row.x, row.y, row.w, h);
        if self.tab == 1 {
            let two = row.columns(2, 10.0);
            let (a, b) = if ui.state.rtl { (two[1], two[0]) } else { (two[0], two[1]) };
            act::text_area(ui, "compare", id("ppl-a"), a, &mut self.text, &tr("Text A"));
            act::text_area(ui, "compare", id("ppl-b"), b, &mut self.other, &tr("Text B"));
        } else if let Some(f) = self.file.clone() {
            ui.canvas.fill_round_rect(row, 8.0, t.inset);
            let back = tr("Back to the text");
            let bw = ui.button_width(&back);
            let name = std::path::Path::new(&f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(f);
            ui.label(ui.at(row, 14.0, row.w - bw - 40.0, row.y, row.h), &trf("Reading the file {}", &[&name]), 13.0, Font::Medium, t.ink);
            if act::button(ui, "text", ui.at(row, row.w - bw - 12.0, bw, row.y + (row.h - 30.0) / 2.0, 30.0), &back, ButtonKind::Normal) {
                self.file = None;
                self.one = None;
                self.looks = None;
            }
        } else {
            act::text_area(ui, "text", id("ppl-text"), row, &mut self.text, &tr("Text to score"));
        }
        let (row, rest) = body.take_top(42.0);
        let row = Rect::new(row.x, row.y, row.w, 32.0);
        let (action, label) = [("measure", tr("Measure")), ("compare", tr("Compare")), ("context", tr("Measure"))][self.tab].clone();
        let mut x = self.go(ui, row, action, &label, running) + 8.0;
        if self.tab != 1 {
            let l = tr("Score a file…");
            let w = ui.button_width(&l);
            if x + w <= row.w && act::button_enabled(ui, "file", ui.at(row, x, w, row.y, 32.0), &l, ButtonKind::Normal, !running) {
                self.choosing = true;
                modeldive_ui::request_open(false);
            }
            x += w + 8.0;
        }
        if self.tab == 0 {
            let l = if self.kept.is_some() { tr("Let the kept one go") } else { tr("Keep beside") };
            let w = ui.button_width(&l);
            let r = ui.at(row, x, w, row.y, 32.0);
            if x + w <= row.w {
                if act::button_enabled(ui, "keep", r, &l, ButtonKind::Normal, self.kept.is_some() || done(&self.one).is_some()) && self.kept.take().is_none() {
                    self.keep_next = true;
                }
                ui.tooltip(r, tr("Keeps this reading. Open another model, or change the text, and the next one is shown against it."));
            }
            x += w + 14.0;
        }
        // What the model may look back at, or the language a translator writes.
        match p {
            Probe::Llm(_) if self.tab != 2 => {
                let mut sizes: Vec<usize> = WINDOWS.to_vec();
                if !sizes.contains(&self.window) {
                    sizes.push(self.window);
                    sizes.sort_unstable();
                }
                let names: Vec<String> = sizes.iter().map(|w| trf("sees {} tokens back", &[w])).collect();
                let w = names.iter().map(|n| ui.text_width(n, 13.0, Font::Regular)).fold(0.0, f32::max) + 44.0;
                if x + w <= row.w {
                    let at = sizes.iter().position(|w| *w == self.window).unwrap_or(0);
                    if let Some(i) = act::dropdown(ui, action, id("ppl-window"), ui.at(row, row.w - w, w, row.y, 32.0), &names, at) {
                        self.window = sizes[i];
                        self.run_next = true;
                    }
                }
            }
            Probe::S2s(m) if !m.languages().0.is_empty() && m.model_type != "marian" => {
                let codes: Vec<String> = m.languages().0.iter().map(|l| l.0.clone()).collect();
                let at = self.language.as_ref().and_then(|l| codes.iter().position(|c| c == l));
                if x + 130.0 <= row.w {
                    if let Some(i) = act::dropdown(ui, action, id("ppl-lang"), ui.at(row, row.w - 130.0, 130.0, row.y, 32.0), &codes, at.unwrap_or(0)) {
                        self.language = Some(codes[i].clone());
                        self.run_next = true;
                    }
                }
            }
            _ => {}
        }
        rest
    }

    /// The button that starts this tab's measurement, or stops it. Returns its width.
    fn go(&mut self, ui: &mut Ui, row: Rect, action: &'static str, label: &str, running: bool) -> f32 {
        let label = if running { tr("Stop") } else { label.to_string() };
        let w = ui.button_width(&label).max(104.0);
        let kind = if running { ButtonKind::Normal } else { ButtonKind::Primary };
        if act::button(ui, action, ui.at(row, 0.0, w, row.y, 32.0), &label, kind) {
            if running {
                if let Some(j) = &self.one { j.progress.cancel(); }
                if let Some(j) = &self.pair { j.progress.cancel(); }
                if let Some(j) = &self.looks { j.progress.cancel(); }
                if let Some(j) = &self.tongues { j.progress.cancel(); }
            } else {
                self.run_next = true;
            }
        }
        w
    }

    fn draw_one(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, llm: bool) {
        let t = ui.theme.clone();
        let Some(Job { result: Some(Ok(o)), .. }) = &self.one else { return };
        let r = &o.reading;
        if self.widths.len() != r.pieces.len() {
            self.widths = r.pieces.iter().map(|p| ui.text_width(&util::visible(&p.text), 14.0, Font::Regular)).collect();
        }
        let (mut unit, mut chosen, mut clear) = (self.unit, self.chosen, false);
        let mut open: Option<usize> = None;
        let widths = &self.widths;
        let kept = &self.kept;
        ui.scroll(id("ppl-one"), area, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            let (words, bad) = verdict(o);
            let (lo, hi) = r.range();
            if r.pieces.len() < SHORT {
                y += warn(ui, line(y), &trf("Only {} pieces were scored. With so few, chance alone could put the perplexity anywhere from {} to {}.", &[&r.pieces.len(), &n2(lo), &n2(hi)]));
            }
            if r.lost > 0 {
                y += warn(ui, line(y), &trf("{} characters of this text are not in the model's vocabulary. They are left out or read as unknown, so the score is not fair to them.", &[&r.lost]));
            }
            if let Some(n) = r.cut_from {
                y += say(ui, line(y), &trf("The first {} tokens were read, of about {}.", &[&thousands(r.pieces.len() as u64), &thousands(n as u64)]), t.ink2);
            }
            if o.masked {
                y += say(ui, line(y), &tr("Every word was hidden in turn and guessed from both sides. That is easier than guessing only from what came before, so do not compare these numbers with a writing model's."), t.ink2);
            }
            // The text with its surprise standing over it as hills, filling the page; under it
            // what was expected at the chosen place.
            const GUESSES: f32 = 104.0;
            let least = (area.h - (y - a.y) - 6.0).max(400.0);
            let pick = chosen.filter(|i| *i < r.pieces.len()).unwrap_or_else(|| hardest(r, 1).first().map_or(0, |w| w.start));
            let plan = rows_for(a.w - 40.0, least - GUESSES - 104.0, widths, r, unit);
            let stage = Rect::new(a.x, y, a.w, (plan.0 * plan.2 as f32 + GUESSES + 104.0).max(least));
            stagecraft::ground(ui, stage);
            let uw = segmented_width(ui, &UNITS).min(stage.w * 0.5);
            modeldive_ui::audit::bind("choose");
            if let Some(k) = segmented_fit(ui, ui.at(stage, stage.w - uw - 10.0, uw, stage.y + 8.0, 28.0), &UNITS, unit) {
                unit = k;
            }
            let chip = |n: String, v: String| format!("{n} {v}");
            stagecraft::chips(ui, ui.at(stage, 0.0, stage.w - uw - 14.0, stage.y, stage.h), 12.0, &[
                (chip(tr("Perplexity"), n2(r.perplexity())), Some(if bad { t.warning } else { t.good }), trf("Perplexity ({} to {})", &[&n2(lo), &n2(hi)])),
                (chip(if o.masked { tr("Bits per word") } else { tr("Bits per token") }, n2(r.per_token())), None, String::new()),
                (chip(tr("Bits per character"), n2(r.per_char())), None, String::new()),
                (chip(tr("First guess was right"), pct(r.first_guess())), None, String::new()),
            ]);
            let cap = stagecraft::caption(ui, stage, &stagecraft::one_sentence(&words), &words, 12.0);
            let hills = Rect::new(stage.x + 20.0, stage.y + 44.0, stage.w - 40.0, cap.y - GUESSES - 8.0 - stage.y - 44.0);
            let grown = grow(ui, id("ppl-grow"), id(&o.text) ^ (r.bits() * 1000.0) as u64, 1.3);
            let hit = landscape(ui, hills, r, widths, (unit, plan.1, plan.2), pick, grown, area);
            if let Some(i) = hit {
                (chosen, clear) = (Some(i), chosen == Some(i));
            }
            let ow = if llm && o.text.len() < 4000 { open_in_width(ui) } else { 0.0 };
            let strip = Rect::new(hills.x, hills.bottom() + 2.0, hills.w, GUESSES);
            expected(ui, strip, r, pick, ow);
            if ow > 0.0 {
                open = Some(pick);
                let target = || Target::new().prompt(&o.text).token(pick);
                open_in_menu(ui, ctx, ui.at(strip, strip.w - ow, ow, strip.y + 8.0, 22.0), None, id("ppl-open"), &[("Attribution", target()), ("Logit lens", target()), ("Inspect tokens", target()), ("Live", target())]);
            }
            y = stage.bottom() + 12.0;
            // Held against plainer guessers, all on one line.
            let mut rows: Vec<(String, f64, bool)> = vec![(tr("This text"), r.per_char(), true)];
            if let Some(k) = kept {
                rows.push((trf("Kept: {} by {}", &[&short(&k.text, 18), &k.model]), k.reading.per_char(), false));
            }
            rows.extend(o.beside.iter().map(|b| (b.name.clone(), b.per_char, false)));
            y += on_one_line(ui, Rect::new(a.x, y, a.w, 10.0), &tr("Bits per character, beside others"), &rows) + 12.0;
            let differ = kept.as_ref().filter(|k| k.text == o.text).map(|k| apart(&k.reading, r)).unwrap_or_default();
            if !differ.is_empty() {
                let fit = differ.len().min(8);
                let ph = 48.0 + 26.0 * fit as f32;
                let inner = ui.panel(Rect::new(a.x, y, a.w, ph), &tr("Where the kept reading and this one differ"));
                for (i, (w, was, now)) in differ.iter().take(fit).enumerate() {
                    let yy = inner.y + i as f32 * 26.0;
                    ui.label(ui.at(inner, 0.0, inner.w * 0.4, yy, 24.0), &own(ui, w), 13.0, Font::Medium, t.ink);
                    let c = t.diverge[usize::from(now > was)];
                    ui.label(ui.at(inner, inner.w * 0.42, inner.w * 0.58, yy, 24.0), &trf("{} bits before, {} now", &[&n2(*was), &n2(*now)]), 12.0, Font::Regular, c);
                }
                y += ph + 14.0;
            }
            // A long text once more as one line: its hills do not fit on the page together.
            if r.pieces.len() > 400 {
                let inner = ui.panel(Rect::new(a.x, y, a.w, 190.0), &tr("Surprise along the text, in bits"));
                let each = r.pieces.len().div_ceil(300).max(1);
                let v: Vec<f32> = r.pieces.chunks(each).map(|c| c.iter().map(|p| p.nats).sum::<f32>() / c.len() as f32 / std::f32::consts::LN_2).collect();
                let at = charts::line_chart(ui, inner, &[Series { name: &tr("surprise"), values: &v, color: t.series }], &|i| util::visible(&r.pieces[(i * each).min(r.pieces.len() - 1)..(i * each + each).min(r.pieces.len())].iter().take(12).map(|p| p.text.as_str()).collect::<String>()));
                if let Some(i) = at.filter(|_| ui.input.pressed) {
                    chosen = Some((i * each).min(r.pieces.len() - 1));
                }
                y += 200.0;
            }
            y - a.y
        });
        self.unit = unit;
        self.chosen = if clear { None } else { chosen };
        if self.chosen.is_some() && open.is_some() {
            ctx.ws.token = self.chosen;
        }
    }

    fn draw_pair(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let Some((a, b)) = done(&self.pair) else { return };
        ui.scroll(id("ppl-pair"), area, |ui, v| {
            let v = super::learning::clear(ui, v);
            let mut y = v.y;
            y += say(ui, Rect::new(v.x, y, v.w, 0.0), &weigh(a, b), t.ink);
            for r in [a, b] {
                if r.lost > 0 {
                    y += warn(ui, Rect::new(v.x, y, v.w, 0.0), &trf("{} characters of this text are not in the model's vocabulary. They are left out or read as unknown, so the score is not fair to them.", &[&r.lost]));
                }
            }
            y += numbers(ui, Rect::new(v.x, y, v.w, 0.0), &[(tr("A, total bits"), n2(a.bits())), (tr("B, total bits"), n2(b.bits())), (tr("A, bits per character"), n2(a.per_char())), (tr("B, bits per character"), n2(b.per_char()))]) + 8.0;
            let wide = v.w >= 560.0;
            let w = if wide { (v.w - 14.0) / 2.0 } else { v.w };
            let mut low = y;
            for (i, (name, r)) in [("A", a), ("B", b)].into_iter().enumerate() {
                let top = if wide { y } else { low };
                let at = ui.at(v, if wide { i as f32 * (w + 14.0) } else { 0.0 }, w, top, 0.0);
                ui.label(Rect::new(at.x, at.y, at.w, 20.0), &trf("Text {}", &[&name]), 13.0, Font::Bold, t.ink);
                let widths: Vec<f32> = r.pieces.iter().map(|p| ui.text_width(&util::visible(&p.text), 14.0, Font::Regular)).collect();
                let (h, _) = coloured(ui, Rect::new(at.x, at.y + 26.0, at.w, 10.0), r, &widths, 1, None, area);
                low = low.max(top + 26.0 + h + 14.0);
            }
            // The words that make the difference, when both have the same number of them.
            let d: Vec<_> = apart(a, b).into_iter().filter(|x| (x.1 - x.2).abs() > 0.05).take(8).collect();
            if !d.is_empty() {
                let inner = ui.panel(Rect::new(v.x, low, v.w, 50.0 + d.len() as f32 * 28.0), &tr("Where the difference comes from"));
                let span = d.iter().map(|x| (x.1 - x.2).abs()).fold(1e-9, f64::max);
                for (i, (word, x, z)) in d.iter().enumerate() {
                    let yy = inner.y + i as f32 * 28.0;
                    ui.label(ui.at(inner, 0.0, inner.w * 0.3, yy, 24.0), &own(ui, word), 13.0, Font::Medium, t.ink);
                    bar(ui, ui.at(inner, inner.w * 0.32, inner.w * 0.3, yy + 9.0, 6.0), ((x - z).abs() / span) as f32, t.diverge[usize::from(z > x)]);
                    ui.label(ui.at(inner, inner.w * 0.65, inner.w * 0.35, yy, 24.0), &trf("A {} bits, B {} bits", &[&n2(*x), &n2(*z)]), 12.0, Font::Regular, t.ink2);
                }
                low += 64.0 + d.len() as f32 * 28.0;
            }
            low - v.y + 10.0
        });
    }

    fn draw_looks(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let Some(v) = done(&self.looks) else { return };
        ui.scroll(id("ppl-looks"), area, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y + say(ui, Rect::new(a.x, a.y, a.w, 0.0), &looking_back(v), t.ink);
            let (first, last) = (v[0], v[v.len() - 1]);
            y += numbers(ui, Rect::new(a.x, y, a.w, 0.0), &[(trf("Bits per token, seeing {}", &[&first.0]), n2(first.1)), (trf("Bits per token, seeing {}", &[&last.0]), n2(last.1)), (tr("Perplexity at first"), n2(first.1.exp2())), (tr("Perplexity at last"), n2(last.1.exp2()))]) + 8.0;
            let h = (area.bottom() - y - 40.0).clamp(180.0, 340.0);
            let inner = ui.panel(Rect::new(a.x, y, a.w, h), &tr("Bits per token by how many tokens the model sees"));
            let values: Vec<f32> = v.iter().map(|x| x.1 as f32).collect();
            charts::line_chart(ui, inner, &[Series { name: &tr("bits per token"), values: &values, color: t.series }], &|i| v.get(i).map(|x| digits(&x.0.to_string())).unwrap_or_default());
            y += h + 10.0;
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &tr("The text is cut into pieces of that length, each overlapping the one before by half. The last point is the whole text, or all the model can take in."), t.muted);
            y - a.y
        });
    }

    fn draw_tongues(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let Some(v) = done(&self.tongues) else { return };
        ui.scroll(id("ppl-tongues"), area, |ui, a| {
            let a = super::learning::clear(ui, a);
            let read: Vec<&Tongue> = v.iter().filter(|x| x.reading.is_some()).collect();
            let bits = |x: &Tongue| x.reading.as_ref().map_or(0.0, Reading::bits);
            let words = match (read.first(), read.last()) {
                (Some(b), Some(w)) if read.len() > 1 => trf("The model is most at home in {}. The same passage costs it {} times as many bits in {}.", &[&b.name, &n2(bits(w) / bits(b).max(1e-9)), &w.name]),
                (Some(b), _) => trf("Of these languages the model can only write {}.", &[&b.name]),
                _ => tr("The model's vocabulary cannot write any of these languages."),
            };
            let mut y = a.y + say(ui, Rect::new(a.x, a.y, a.w, 0.0), &words, t.ink);
            let top = read.iter().map(|x| bits(x)).fold(1e-9, f64::max);
            let nw = 140.0f32.min(a.w * 0.28);
            for x in v {
                let row = Rect::new(a.x, y, a.w, 30.0);
                ui.label(ui.at(row, 0.0, nw, y, 28.0), &own(ui, x.name), 13.0, Font::Medium, t.ink);
                let right = (a.w - nw) * 0.46;
                let note = match &x.reading {
                    Some(r) => {
                        bar(ui, ui.at(row, nw + 8.0, a.w - nw - right - 24.0, y + 11.0, 7.0), (bits(x) / top) as f32, t.series);
                        if a.w < 640.0 { trf("{} bits, {} each character", &[&digits(&format!("{:.0}", r.bits())), &n2(r.per_char())]) } else { trf("{} bits · {} per character · {} tokens", &[&n2(r.bits()), &n2(r.per_char()), &r.pieces.len()]) }
                    }
                    None => trf("{} characters are not in its vocabulary", &[&x.lost]),
                };
                ui.label(ui.at(row, a.w - right, right, y, 28.0), &note, 12.0, Font::Regular, t.ink2);
                ui.canvas.fill_rect(Rect::new(a.x, y + 30.0, a.w, 1.0), t.grid);
                y += 34.0;
            }
            y += 8.0;
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &tr("The passage is the first article of the Universal Declaration of Human Rights in the United Nations' own translations, so every line says the same thing and total bits can be compared. It is a famous text: a large model may partly know it by heart."), t.muted);
            y - a.y
        });
    }
}

/// The words with the largest totals.
fn hardest(r: &Reading, n: usize) -> Vec<std::ops::Range<usize>> {
    let mut w = r.words.clone();
    w.sort_by(|a, b| r.span_bits(b).total_cmp(&r.span_bits(a)));
    w.truncate(n);
    w
}

/// Text written from right to left keeps its own side, whatever the interface does.
fn right_to_left(r: &Reading) -> bool {
    r.pieces.iter().flat_map(|p| p.text.chars()).find(|c| c.is_alphabetic()).is_some_and(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFEFC))
}

/// The text with every token, word or sentence shaded by its surprise. Returns the height and the
/// first token of the part clicked.
fn coloured(ui: &mut Ui, r: Rect, read: &Reading, widths: &[f32], unit: usize, chosen: Option<usize>, seen: Rect) -> (f32, Option<usize>) {
    let t = ui.theme.clone();
    let rtl = right_to_left(read);
    let single: Vec<std::ops::Range<usize>>;
    let groups = match unit {
        0 => {
            single = (0..read.pieces.len()).map(|i| i..i + 1).collect();
            &single
        }
        1 => &read.words,
        _ => &read.sentences,
    };
    let (mut x, mut y) = (0.0f32, r.y);
    let mut hit = None;
    if !read.lead.is_empty() {
        let lead = util::visible(&read.lead);
        let w = ui.text_width(&lead, 14.0, Font::Regular);
        let cx = if rtl { r.right() - w } else { r.x };
        ui.text.draw(ui.canvas, &lead, cx, y + 17.0, 14.0, Font::Regular, t.muted);
        x = w;
    }
    for g in groups {
        let bits = read.span_bits(g);
        let mean = bits / g.len().max(1) as f64;
        let on = chosen.is_some_and(|c| g.contains(&c));
        let shade = t.warning.with_alpha((0.04 + 0.56 * (mean / FULL).min(1.0)) as f32);
        // A word stays on one line when it fits on one; letters of joined scripts are drawn together.
        let whole: f32 = g.clone().map(|i| widths.get(i).copied().unwrap_or(0.0)).sum();
        let joined = unit == 1 && (rtl || whole <= r.w);
        if joined && x + whole > r.w && x > 0.0 {
            (x, y) = (0.0, y + 26.0);
        }
        let parts: Vec<(String, f32, bool)> = if joined {
            let s = util::visible(&read.span_text(g));
            let w = ui.text_width(&s, 14.0, Font::Regular);
            vec![(s, w, read.span_text(g).contains('\n'))]
        } else {
            g.clone().map(|i| (util::visible(&read.pieces[i].text), widths.get(i).copied().unwrap_or(0.0), read.pieces[i].text.contains('\n'))).collect()
        };
        for (s, w, breaks) in parts {
            if x + w > r.w && x > 0.0 {
                (x, y) = (0.0, y + 26.0);
            }
            let c = Rect::new(if rtl { r.right() - x - w } else { r.x + x }, y, w, 23.0);
            if w > 0.0 && c.bottom() >= seen.y && c.y <= seen.bottom() {
                ui.canvas.fill_round_rect(c, 3.0, shade);
                if on {
                    ui.canvas.fill_rect(Rect::new(c.x, c.bottom() - 2.0, c.w, 2.0), t.series);
                }
                ui.text.draw(ui.canvas, &s, c.x, c.y + 16.5, 14.0, Font::Regular, t.ink);
                if ui.hover(c) {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    let tip = if g.len() == 1 { trf("{} bits · chance {} · place {}", &[&n2(bits), &pct((-bits).exp2()), &read.pieces[g.start].rank]) } else { trf("{} bits over {} tokens", &[&n2(bits), &g.len()]) };
                    ui.tip_here(tip);
                    if ui.clicked(c) {
                        hit = Some(g.start);
                    }
                }
            }
            x += w;
            if breaks {
                (x, y) = (0.0, y + 26.0);
            }
        }
    }
    (y + 30.0 - r.y, hit)
}

/// The parts of a text that are shaded and stand as one hill each.
fn parts(read: &Reading, unit: usize) -> Vec<std::ops::Range<usize>> {
    match unit {
        0 => (0..read.pieces.len()).map(|i| i..i + 1).collect(),
        1 => read.words.clone(),
        _ => read.sentences.clone(),
    }
}

/// Where each token stands when the text is set `scale` times its measured size on lines `w`
/// wide: (line, x, width). A word is kept whole where it fits.
fn set_text(w: f32, scale: f32, widths: &[f32], read: &Reading) -> (Vec<(usize, f32, f32)>, usize) {
    let (mut x, mut row) = (0.0f32, 0usize);
    let mut out = vec![(0, 0.0, 0.0); read.pieces.len()];
    for word in &read.words {
        let whole: f32 = word.clone().map(|i| widths.get(i).copied().unwrap_or(0.0) * scale).sum();
        if x > 0.0 && x + whole > w && whole <= w {
            (x, row) = (0.0, row + 1);
        }
        for i in word.clone() {
            let pw = widths.get(i).copied().unwrap_or(0.0) * scale;
            if x > 0.0 && x + pw > w {
                (x, row) = (0.0, row + 1);
            }
            if let Some(o) = out.get_mut(i) {
                *o = (row, x, pw);
            }
            x += pw;
            if read.pieces[i].text.contains('\n') {
                (x, row) = (0.0, row + 1);
            }
        }
    }
    (out, row + 1)
}

/// How tall a line of the landscape is, the size of its letters, and how many lines there are:
/// the largest letters with which the hills still have room.
fn rows_for(w: f32, h: f32, widths: &[f32], read: &Reading, _unit: usize) -> (f32, f32, usize) {
    for size in [24.0, 21.0, 18.0, 16.0] {
        let n = set_text(w, size / 14.0, widths, read).1;
        if h / n as f32 >= 88.0 {
            return ((h / n as f32).min(320.0), size, n);
        }
    }
    let n = set_text(w, 1.0, widths, read).1;
    ((h / n as f32).clamp(66.0, 320.0), 14.0, n)
}

/// The text over the page with the surprise at each token, word or sentence as hills over it.
/// Returns the first token of the part clicked.
#[allow(clippy::too_many_arguments)]
fn landscape(ui: &mut Ui, r: Rect, read: &Reading, widths: &[f32], (unit, size, rows): (usize, f32, usize), chosen: usize, grown: f32, seen: Rect) -> Option<usize> {
    let t = ui.theme.clone();
    let rtl = right_to_left(read);
    let (at, _) = set_text(r.w, size / 14.0, widths, read);
    let row_h = r.h / rows.max(1) as f32;
    let text_h = size + 8.0;
    let groups = parts(read, unit);
    let mean = |g: &std::ops::Range<usize>| read.span_bits(g) / g.len().max(1) as f64;
    let most = groups.iter().map(&mean).fold(1e-6, f64::max);
    // The three highest hills say how high they are.
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by(|a, b| mean(&groups[*b]).total_cmp(&mean(&groups[*a])));
    let named: Vec<usize> = order.into_iter().take(3).collect();
    let place = |x: f32, w: f32| if rtl { r.right() - x - w } else { r.x + x };
    let mut hit = None;
    let mut hills: Vec<Vec<(f32, f32)>> = vec![Vec::new(); rows];
    let mut tops: Vec<(usize, f32, f32, f64)> = Vec::new();
    for (k, g) in groups.iter().enumerate() {
        let v = mean(g);
        let up = (v / most) as f32 * (row_h - text_h - 26.0).max(12.0) * grown;
        // A part that runs over lines has a hill on each.
        let mut i = g.start;
        while i < g.end {
            let row = at[i].0;
            let mut j = i;
            while j + 1 < g.end && at[j + 1].0 == row {
                j += 1;
            }
            let (x0, x1) = (at[i].1, at[j].1 + at[j].2);
            let base = r.y + (row + 1) as f32 * row_h - text_h - 4.0;
            let left = place(x0, x1 - x0);
            if x1 > x0 && row < rows {
                // Long parts are flat-topped, single tokens come to a point.
                let slope = ((x1 - x0) * 0.35).min(14.0);
                if x1 - x0 > 34.0 {
                    hills[row].push((left + slope, base - up));
                    hills[row].push((left + x1 - x0 - slope, base - up));
                } else {
                    hills[row].push((left + (x1 - x0) / 2.0, base - up));
                }
                if named.contains(&k) && i == g.start {
                    tops.push((row, left + (x1 - x0) / 2.0, base - up, v));
                }
            }
            i = j + 1;
        }
    }
    for (row, pts) in hills.iter_mut().enumerate() {
        let base = r.y + (row + 1) as f32 * row_h - text_h - 4.0;
        if pts.is_empty() || base < seen.y - 10.0 || base - row_h > seen.bottom() {
            continue;
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Eased from point to point, so that it reads as land.
        let mut soft = vec![(pts[0].0 - 5.0, base)];
        for w in pts.windows(2) {
            for q in 0..6 {
                let u = q as f32 / 6.0;
                let e = u * u * (3.0 - 2.0 * u);
                soft.push((w[0].0 + (w[1].0 - w[0].0) * u, w[0].1 + (w[1].1 - w[0].1) * e));
            }
        }
        soft.push(pts[pts.len() - 1]);
        soft.push((pts[pts.len() - 1].0 + 5.0, base));
        ui.canvas.fill_under(&soft, base, t.warning.with_alpha(0.24));
        ui.canvas.polyline(&soft, 1.8, t.warning);
        ui.canvas.line(r.x, base, r.right(), base, 1.0, t.border);
    }
    for g in &groups {
        let on = g.contains(&chosen);
        let shade = t.warning.with_alpha((0.04 + 0.56 * (mean(g) / FULL).min(1.0)) as f32);
        for i in g.clone() {
            let (row, x, w) = at[i];
            let y = r.y + (row + 1) as f32 * row_h - text_h;
            let c = Rect::new(place(x, w), y, w, text_h - 3.0);
            if w <= 0.0 || c.bottom() < seen.y || c.y > seen.bottom() {
                continue;
            }
            ui.canvas.fill_round_rect(c, 3.0, if on { t.series.with_alpha(0.28) } else { shade });
            // Joined scripts are drawn a word at a time, or their letters would come apart.
            if !rtl {
                ui.text.draw(ui.canvas, &util::visible(&read.pieces[i].text), c.x, c.y + size + 1.0, size, Font::Regular, t.ink);
            }
            let col = Rect::new(c.x, y - row_h + text_h, c.w, row_h);
            if ui.hover(col) {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                ui.canvas.line(c.x + c.w / 2.0, col.y + 6.0, c.x + c.w / 2.0, c.y - 4.0, 1.0, t.ink2.with_alpha(0.5));
                let bits = read.span_bits(g);
                let mut tip = if g.len() == 1 { trf("{} bits · chance {} · place {}", &[&n2(bits), &pct((-bits).exp2()), &read.pieces[g.start].rank]) } else { trf("{} bits over {} tokens", &[&n2(bits), &g.len()]) };
                if let Some(e) = read.pieces[g.start].expected.first() {
                    tip = format!("{tip}\n{}", trf("expected “{}”", &[&shown(&e.0)]));
                }
                ui.tip_here(tip);
                if ui.clicked(col) {
                    hit = Some(g.start);
                }
            }
        }
    }
    if rtl {
        for word in &read.words {
            let (Some(first), Some(last)) = (at.get(word.start), at.get(word.end.saturating_sub(1))) else { continue };
            let y = r.y + (first.0 + 1) as f32 * row_h - text_h;
            ui.text.draw(ui.canvas, &util::visible(&read.span_text(word)), place(first.1, last.1 + last.2 - first.1), y + size + 1.0, size, Font::Regular, t.ink);
        }
    }
    // The chosen place is a mast over its token.
    if let Some((row, x, w)) = at.get(chosen).copied() {
        let base = r.y + (row + 1) as f32 * row_h - text_h - 4.0;
        let x = place(x, w) + w / 2.0;
        let g = groups.iter().find(|g| g.contains(&chosen));
        let up = g.map_or(0.0, |g| (mean(g) / most) as f32) * (row_h - text_h - 26.0).max(12.0) * grown;
        ui.canvas.line(x, base, x, base - up, 1.6, t.series);
        ui.canvas.fill_circle(x, base - up, 5.0, t.series);
    }
    let mut said: Vec<Rect> = Vec::new();
    tops.sort_by(|a, b| b.3.total_cmp(&a.3));
    for (_, x, y, v) in tops {
        let say = trf("{} bits", &[&n2(v)]);
        let w = ui.text_width(&say, 11.5, Font::Bold) + 6.0;
        let b = Rect::new((x - w / 2.0).clamp(r.x, (r.right() - w).max(r.x)), y - 21.0, w, 15.0);
        // Two peaks side by side: the first one named (the higher) keeps its number.
        if said.iter().any(|o| b.x < o.right() && o.x < b.right() && b.y < o.bottom() && o.y < b.bottom()) {
            continue;
        }
        said.push(b);
        ui.label_center(b, &say, 11.5, Font::Bold, t.ink);
    }
    hit
}

/// Values on one line, each named where it stands; the first kind (`true`) is the one shown.
/// Returns the height drawn.
fn on_one_line(ui: &mut Ui, r: Rect, title: &str, rows: &[(String, f64, bool)]) -> f32 {
    let t = ui.theme.clone();
    let r = Rect::new(r.x, r.y, r.w, 118.0);
    let inner = ui.panel(r, title);
    let mut v: Vec<&(String, f64, bool)> = rows.iter().filter(|x| x.1.is_finite()).collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (Some(low), Some(top)) = (v.first().map(|x| x.1), v.last().map(|x| x.1)) else { return r.h };
    let track = Rect::new(inner.x + 12.0, inner.y + 14.0, inner.w - 24.0, 2.0);
    ui.canvas.fill_round_rect(track, 1.0, t.border);
    let rtl = ui.state.rtl;
    let place = |v: f64| {
        let u = (0.06 + 0.88 * (v - low) / (top - low).max(1e-9)).clamp(0.0, 1.0) as f32;
        if rtl { track.right() - u * track.w } else { track.x + u * track.w }
    };
    let most = (inner.w / v.len().max(1) as f32 - 8.0).max(40.0);
    // The names keep clear of each other: pushed along from one side, then back from the other.
    let names: Vec<(String, f32)> = v.iter().map(|x| { let n = own(ui, &x.0); let w = ui.text_width(&n, 12.0, Font::Medium).max(ui.text_width(&n2(x.1), 12.0, Font::Bold)) + 6.0; (n, w.min(most)) }).collect();
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|a, b| place(v[*a].1).total_cmp(&place(v[*b].1)));
    let mut at = vec![0f32; v.len()];
    let mut from = inner.x;
    for &i in &order {
        at[i] = (place(v[i].1) - names[i].1 / 2.0).max(from);
        from = at[i] + names[i].1 + 8.0;
    }
    let mut to = inner.right();
    for &i in order.iter().rev() {
        at[i] = at[i].min(to - names[i].1);
        to = at[i] - 8.0;
    }
    for i in 0..v.len() {
        let (x, mine) = (place(v[i].1), v[i].2);
        let mid = at[i] + names[i].1 / 2.0;
        ui.canvas.line(x, track.y + 1.0, mid, inner.y + 34.0, 1.0, if mine { t.series } else { t.border });
        let c = Rect::new(at[i], inner.y + 34.0, names[i].1, 16.0);
        ui.label_center(c, &names[i].0, 12.0, if mine { Font::Bold } else { Font::Regular }, if mine { t.ink } else { t.ink2 });
        ui.label_center(Rect::new(c.x, c.y + 16.0, c.w, 16.0), &n2(v[i].1), 12.0, Font::Bold, t.ink);
        ui.tooltip(Rect::new(c.x, c.y, c.w, 32.0), format!("{} · {}", v[i].0, n2(v[i].1)));
    }
    for x in &v {
        if x.2 {
            ui.canvas.fill_circle(place(x.1), track.y + 1.0, 7.0, t.series);
        } else {
            ui.canvas.fill_circle(place(x.1), track.y + 1.0, 5.0, t.surface);
            ui.canvas.stroke_circle(place(x.1), track.y + 1.0, 5.0, 1.8, t.ink2);
        }
    }
    r.h
}

/// What the model thought would come at one place: every guess a disc as large as its chance,
/// and what came in the end. `keep` is left free at the far end.
fn expected(ui: &mut Ui, r: Rect, read: &Reading, i: usize, keep: f32) {
    let t = ui.theme.clone();
    let Some(p) = read.pieces.get(i) else { return };
    let before: String = std::iter::once(read.lead.as_str()).chain(read.pieces[..i].iter().map(|p| p.text.as_str())).collect();
    let n = before.chars().count();
    let tail: String = before.chars().skip(n.saturating_sub(26)).collect();
    let after = if n > 26 { format!("…{tail}") } else { tail };
    let nw = (r.w * 0.27).clamp(120.0, 230.0);
    ui.label(ui.at(r, 0.0, nw, r.y + 8.0, 18.0), &tr("What it expected here"), 12.5, Font::Bold, t.ink);
    ui.label(ui.at(r, 0.0, nw, r.y + 27.0, 18.0), &trf("after “{}”", &[&util::visible(&after)]), 12.0, Font::Regular, t.muted);
    ui.label(ui.at(r, 0.0, nw, r.y + 50.0, 18.0), &trf("What came: “{}”", &[&shown(&p.text)]), 12.5, Font::Medium, t.ink);
    ui.label(ui.at(r, 0.0, nw, r.y + 68.0, 18.0), &trf("place {}, {} bits", &[&thousands(u64::from(p.rank)), &n2(f64::from(p.nats) / std::f64::consts::LN_2)]), 12.0, Font::Regular, t.ink2);
    let room = ui.at(r, nw + 10.0, (r.w - nw - keep - 24.0).max(40.0), r.y, r.h);
    let k = p.expected.len().clamp(1, 8);
    let each = room.w / k as f32;
    let largest = p.expected.iter().map(|e| e.1).fold(1e-6f32, f32::max);
    let full = (each * 0.44).min(34.0);
    for (j, (s, q)) in p.expected.iter().take(8).enumerate() {
        if each < 34.0 && j as f32 * 34.0 > room.w {
            break;
        }
        let same = *s == p.text || (s.trim() == p.text.trim() && !s.trim().is_empty());
        let c = ui.at(room, j as f32 * each, each, room.y, room.h);
        let (x, y) = (c.x + c.w / 2.0, room.y + 40.0);
        let rad = (full * (q / largest).sqrt()).max(4.0);
        ui.canvas.fill_circle(x, y, rad, if same { t.good } else { t.series }.with_alpha(0.26 + 0.4 * (q / largest)));
        if same {
            ui.canvas.stroke_circle(x, y, rad + 3.0, 1.6, t.good);
        }
        ui.label_center(Rect::new(c.x, y - 9.0, c.w, 18.0), &own(ui, &shown(s)), 13.0, Font::Bold, t.ink);
        ui.label_center(Rect::new(c.x, room.y + 78.0, c.w, 16.0), &pct(f64::from(*q)), 11.5, Font::Medium, t.ink2);
    }
}
