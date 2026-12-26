//! Tokenizer: how a model's text is cut into tokens, for every kind of model that reads or
//! writes text. The pieces of any text and whether they read back as the same text, the same
//! sentence in many languages (what each costs), and the whole vocabulary.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::loading;
use super::probe::{need_probe, Probe};
use super::{header, ActionSpec, View};
use crate::components::table::{Column, Table, Value};
use crate::components::{act, segmented_strip, stat};
use crate::lang::{mark, tr, trf};
use crate::{util, Ctx, ModelKind};

const TABS: [&str; 3] = [mark("Pieces of a text"), mark("What each language costs"), mark("The whole vocabulary")];
const TAB_KEYS: [&str; 3] = ["pieces", "languages", "vocabulary"];

/// The first article of the Universal Declaration of Human Rights, and two texts that are not prose.
const SAME: [(&str, &str); 14] = [
    ("English", "All human beings are born free and equal in dignity and rights."),
    ("العربية", "يولد جميع الناس أحرارا متساوين في الكرامة والحقوق."),
    ("Deutsch", "Alle Menschen sind frei und gleich an Würde und Rechten geboren."),
    ("Español", "Todos los seres humanos nacen libres e iguales en dignidad y derechos."),
    ("Français", "Tous les êtres humains naissent libres et égaux en dignité et en droits."),
    ("Русский", "Все люди рождаются свободными и равными в своем достоинстве и правах."),
    ("Türkçe", "Bütün insanlar hür, haysiyet ve haklar bakımından eşit doğarlar."),
    ("हिन्दी", "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है।"),
    ("中文", "人人生而自由，在尊严和权利上一律平等。"),
    ("日本語", "すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。"),
    ("한국어", "모든 인간은 태어날 때부터 자유로우며 그 존엄과 권리에 있어 동등하다."),
    ("Tiếng Việt", "Tất cả mọi người sinh ra đều được tự do và bình đẳng về nhân phẩm và quyền lợi."),
    (mark("Program code"), "for (int i = 0; i < 10; i++) { total += price[i] * 1.14; }"),
    (mark("Numbers"), "3.14159265 + 1234567890 = 1234567893.14159265"),
];

/// Any of the tokenizers a model may carry.
enum Cut {
    Model(Probe),
    Speech(Arc<modeldive_engine::whisper::Whisper>),
}

impl Cut {
    /// The ids of a text, without what the model adds around it.
    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.encode(text),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.body(text),
            Cut::Model(Probe::S2s(m)) => {
                let (_, ids) = m.tokenize(text);
                ids.into_iter().filter(|i| *i != m.eos).collect()
            }
            Cut::Speech(w) => w.tokenizer.encode_bare(text),
        }
    }
    /// The start tokens the model puts first (positions in the Workspace count them).
    fn start(&self) -> Vec<u32> {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.with_start(Vec::new()),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.cls.into_iter().collect(),
            _ => Vec::new(),
        }
    }
    fn piece(&self, id: u32) -> String {
        let text = self.text(id);
        // A piece that ends inside a letter, or is a sign nobody can see, is shown by its bytes.
        if text.contains('\u{FFFD}') || text.chars().any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t')) { half_letter(&self.raw(id)).unwrap_or(text) } else { text }
    }
    fn text(&self, id: u32) -> String {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.decode(&[id], false),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.display(id),
            Cut::Model(Probe::S2s(m)) => m.tokenizer().display(id),
            Cut::Speech(w) => w.tokenizer.decode(&[id], false),
        }
    }
    fn back(&self, ids: &[u32]) -> String {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.decode(ids, false),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.decode(ids, &[]),
            Cut::Model(Probe::S2s(m)) => m.tokenizer().decode(ids),
            Cut::Speech(w) => w.tokenizer.decode(ids, false),
        }
    }
    fn vocab(&self) -> usize {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.vocab_size(),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.vocab_size(),
            Cut::Model(Probe::S2s(m)) => m.tokenizer().vocab_size(),
            Cut::Speech(w) => w.tokenizer.vocab_size(),
        }
    }
    /// How the token is written in the model's own table.
    fn raw(&self, id: u32) -> String {
        match self {
            Cut::Model(Probe::Llm(e)) => e.tokenizer.token(id).to_string(),
            Cut::Model(Probe::Enc(e)) => e.tokenizer.token(id).to_string(),
            Cut::Model(Probe::S2s(m)) => m.tokenizer().token(id).to_string(),
            Cut::Speech(w) => w.tokenizer.token(id).to_string(),
        }
    }
}

/// One language's row: name, tokens, characters, and whether the text came back whole.
struct Cost {
    name: String,
    tokens: usize,
    characters: usize,
    whole: bool,
}

/// The same text but for spaces at the ends and letter case (some models have no capitals).
fn whole(text: &str, back: &str) -> bool {
    let plain = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    plain(text) == plain(back)
}

#[derive(Default)]
pub struct Tokenizer {
    text: String,
    ids: Vec<u32>,
    pieces: Vec<String>,
    last: String,
    /// The text the pieces give when they are put together again.
    back: String,
    /// The start tokens the model adds (positions in the Workspace count them).
    offset: usize,
    /// This model has no tokenizer to wait for.
    none: bool,
    tab: usize,
    costs: Vec<Cost>,
    /// Every token: (its text, as written in the table).
    /// Each token: its text, how the model's file writes it, and how many characters it holds.
    vocab: Vec<(String, String, usize)>,
    /// How many tokens have 1, 2, 3… characters.
    lengths: Vec<f32>,
    filter: String,
    found: Option<(String, Vec<usize>)>,
    table: Table,
    cost_table: Table,
    sync: crate::workspace::PromptSync,
}

/// The bytes of a token in the model's own table, as "D9 85": the table writes one as `<0xD9>`, or
/// every byte as a letter of its own (GPT-2's way).
fn half_letter(raw: &str) -> Option<String> {
    if let Some(hex) = raw.strip_prefix("<0x").and_then(|r| r.strip_suffix('>')) {
        return Some(hex.to_uppercase());
    }
    let own = |b: u32| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let moved: Vec<u32> = (0..256).filter(|b| !own(*b)).collect();
    let bytes: Option<Vec<String>> = raw.chars().map(|c| c as u32).map(|c| if own(c) { Some(c) } else { moved.get(c.checked_sub(256)? as usize).copied() }).map(|b| b.map(|b| format!("{b:02X}"))).collect();
    bytes.filter(|b| !b.is_empty()).map(|b| b.join(" "))
}

impl Tokenizer {
    fn cut(&mut self, cut: &Cut) {
        if self.text == self.last && !self.ids.is_empty() {
            return;
        }
        self.ids = cut.encode(&self.text);
        self.pieces = self.ids.iter().map(|&i| cut.piece(i)).collect();
        self.back = cut.back(&self.ids);
        self.last = self.text.clone();
        self.offset = cut.start().len();
    }

    fn pieces(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, cut: &Cut) {
        let t = ui.theme.clone();
        let input = Rect::new(area.x, area.y, area.w, 84.0f32.min(area.h * 0.3));
        act::text_area(ui, "encode", id("tok-text"), input, &mut self.text, &tr("Text to cut into tokens"));
        self.sync.push(&mut ctx.ws, &self.text);
        let chars = self.text.chars().count();
        let (row, _) = area.pad(0.0, input.h + 12.0, 0.0, 0.0).take_top(50.0);
        let (copy, row) = ui.trail(row, 120.0);
        if act::button(ui, "ids", Rect::new(copy.x + 8.0, copy.y + 8.0, 112.0, 28.0), &tr("Copy ids"), ButtonKind::Normal) {
            ui.state.clipboard_out = Some(self.ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
        }
        let mut cells = row.columns(4, 10.0);
        if ui.state.rtl {
            cells.reverse();
        }
        stat(ui, cells[0], &tr("Tokens"), &self.ids.len().to_string());
        stat(ui, cells[1], &tr("Characters"), &chars.to_string());
        stat(ui, cells[2], &tr("Characters per token"), &format!("{:.2}", chars as f32 / self.ids.len().max(1) as f32));
        stat(ui, cells[3], &tr("Reads back the same"), &if whole(&self.text, &self.back) { tr("Yes") } else { tr("No") });
        let area = area.pad(0.0, input.h + 76.0, 0.0, 0.0);
        let chosen = crate::components::tokens::chosen(ctx, self.ids.len() + self.offset).and_then(|k| k.checked_sub(self.offset));
        let mut picked = None;
        ui.scroll(id("tok-chips"), area, |ui, a| {
            let rtl = ui.state.rtl;
            let (mut x, mut y) = (0.0, a.y);
            for (i, piece) in self.pieces.iter().enumerate() {
                let shown = util::visible(piece);
                let shown = if shown.is_empty() { "∅".to_string() } else { shown };
                let w = (ui.text_width(&shown, 13.0, Font::Mono) + 14.0).min(a.w);
                if x + w > a.w {
                    x = 0.0;
                    y += 34.0;
                }
                let chip = Rect::new(if rtl { a.right() - x - w } else { a.x + x }, y, w, 28.0);
                ui.canvas.fill_round_rect(chip, 5.0, t.palette[i % 6].with_alpha(0.16));
                if chosen == Some(i) {
                    ui.canvas.stroke_round_rect(chip, 5.0, 1.5, t.series_strong);
                }
                ui.label_center(chip, &shown, 13.0, Font::Mono, t.ink);
                if ui.clicked(chip) {
                    picked = Some(i + self.offset);
                }
                ui.tooltip(chip, format!("{}\n“{}”", trf("token {}", &[&self.ids[i]]), piece.escape_debug()));
                x += w + 4.0;
            }
            let mut y = y + 44.0;
            if !whole(&self.text, &self.back) {
                y += ui.paragraph(Rect::new(a.x, y, a.w.min(860.0), 40.0), &trf("Put together again the pieces give a different text, so the model never sees what was lost: “{}”", &[&self.back]), 12.5, Font::Regular, t.warning) + 8.0;
            }
            if let Some(i) = chosen.filter(|i| *i < self.ids.len()) {
                y += ui.paragraph(Rect::new(a.x, y, a.w.min(860.0), 40.0), &trf("Chosen: token number {} in this text, id {} in the vocabulary, written there as “{}”. It appears {} times here.", &[&(i + 1), &self.ids[i], &cut.raw(self.ids[i]), &self.ids.iter().filter(|x| **x == self.ids[i]).count()]), 12.5, Font::Regular, t.ink2) + 8.0;
            }
            y - a.y
        });
        if picked.is_some() {
            ctx.ws.token = picked;
        }
    }

    fn measure(&mut self, cut: &Cut) {
        if self.costs.is_empty() {
            self.costs = SAME
                .iter()
                .map(|(name, text)| {
                    let ids = cut.encode(text);
                    Cost { name: tr(name), tokens: ids.len(), characters: text.chars().count(), whole: whole(text, &cut.back(&ids)) }
                })
                .collect();
        }
    }

    fn languages(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let h = ui.paragraph(Rect::new(area.x, area.y, area.w.min(860.0), 40.0), &tr("The same sentence in twelve languages. A language that needs more tokens costs more to use, runs slower and fills the model's memory sooner; one that does not come back whole cannot be read by this model at all."), 12.5, Font::Regular, t.ink2);
        let area = area.pad(0.0, h + 12.0, 0.0, 0.0);
        let base = self.costs[0].tokens.max(1) as f32;
        let (chart, list) = area.take_top((area.h * 0.42).clamp(120.0, 260.0));
        let inner = ui.panel(Rect::new(chart.x, chart.y, chart.w, chart.h - 12.0), &tr("Tokens for the same sentence, times English"));
        let v: Vec<f32> = self.costs.iter().take(12).map(|c| c.tokens as f32 / base).collect();
        charts::bar_chart(ui, inner, &v, &|i| self.costs[i].name.clone(), &|i| if self.costs[i].whole { t.series } else { t.critical });
        let cols = [Column::new(mark("Text"), 1.4), Column::new(mark("Tokens"), 0.8), Column::new(mark("Times English"), 0.9), Column::new(mark("Characters per token"), 1.2), Column::new(mark("Reads back the same"), 1.2)];
        let mut table = std::mem::take(&mut self.cost_table);
        table.draw(ui, ctx, "tok-costs", list, &cols, self.costs.len(), 26.0, &|r, c| {
            let x = &self.costs[r];
            match c {
                0 => Value::Text(x.name.clone()),
                1 => Value::Num(x.tokens as f64, x.tokens.to_string()),
                2 => Value::Num(f64::from(x.tokens as f32 / base), if r < 12 { format!("{:.1}×", x.tokens as f32 / base) } else { String::new() }),
                3 => Value::Num(x.characters as f64 / x.tokens.max(1) as f64, format!("{:.1}", x.characters as f32 / x.tokens.max(1) as f32)),
                _ => Value::Text(if x.whole { tr("Yes") } else { tr("No") }),
            }
        }, None);
        self.cost_table = table;
    }

    fn vocabulary(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, cut: &Cut) {
        if self.vocab.is_empty() {
            self.vocab = (0..cut.vocab() as u32).map(|i| (cut.piece(i), cut.raw(i), cut.text(i).chars().count())).collect();
            self.lengths = vec![0.0; 16];
            for (_, _, n) in &self.vocab {
                self.lengths[(*n).clamp(1, 16) - 1] += 1.0;
            }
        }
        let key = self.filter.trim().to_lowercase();
        if self.found.as_ref().is_none_or(|f| f.0 != key) {
            let hit = self.vocab.iter().enumerate().filter(|(i, (p, w, _))| key.is_empty() || p.to_lowercase().contains(&key) || w.to_lowercase().contains(&key) || i.to_string() == key).map(|(i, _)| i).collect();
            self.found = Some((key, hit));
        }
        let (chart, list) = area.take_top((area.h * 0.36).clamp(110.0, 220.0));
        let inner = ui.panel(Rect::new(chart.x, chart.y, chart.w, chart.h - 12.0), &trf("{} tokens, by how many characters each holds", &[&util::thousands(self.vocab.len() as u64)]));
        let series = ui.theme.series;
        charts::bar_chart(ui, inner, &self.lengths, &|i| if i == 15 { "16+".into() } else { (i + 1).to_string() }, &|_| series);
        let (bar, list) = list.take_top(38.0);
        act::text_field(ui, "search", id("tok-find"), Rect::new(bar.x, bar.y, bar.w.min(420.0), 30.0), &mut self.filter, &tr("Find a token by its text or number"));
        let found = self.found.as_ref().map(|f| f.1.as_slice()).unwrap_or(&[]);
        let cols = [Column::new(mark("Id"), 0.6), Column::new(mark("Token"), 2.0).mono(), Column::new(mark("Written in the model's file as"), 2.0).mono(), Column::new(mark("Characters"), 0.8)];
        let mut table = std::mem::take(&mut self.table);
        table.draw(ui, ctx, "tok-vocab", list, &cols, found.len(), 26.0, &|r, c| {
            let i = found[r];
            let (p, w, n) = &self.vocab[i];
            match c {
                0 => Value::Num(i as f64, i.to_string()),
                1 => Value::Text(util::visible(p)),
                2 => Value::Text(w.clone()),
                _ => Value::Num(*n as f64, n.to_string()),
            }
        }, None);
        self.table = table;
    }
}

impl View for Tokenizer {
    fn name(&self) -> &'static str {
        mark("Tokenizer")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("How text is cut into the pieces the model reads")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        use ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Encoder | Translation | SpeechToText)
    }
    fn reset(&mut self) {
        *self = Tokenizer { text: std::mem::take(&mut self.text), tab: self.tab, ..Default::default() };
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Tokenizer: \"{}\" is {} tokens; read back it {}. ", self.text.chars().take(500).collect::<String>(), self.ids.len(), if whole(&self.text, &self.back) { "is the same text" } else { "differs" });
        if !self.costs.is_empty() {
            s.push_str(&format!("Tokens for the same sentence: {}.", self.costs.iter().map(|c| format!("{} {}{}", c.name, c.tokens, if c.whole { "" } else { " (loses characters)" })).collect::<Vec<_>>().join(", ")));
        }
        s
    }
    fn busy(&self) -> bool {
        self.text != self.last && !self.none
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let data = crate::catalog::spec::t("object", "text, count, characters, characters_per_token, reads_back, tokens [{index, id, piece}], selected (index or null), languages [{name, tokens, characters, reads_back}].");
        vec![
            A::new("encode", mark("Cut text into tokens"), "Put text in the Tokenizer view and cut it into the model's tokens; the result lists every token's id and text piece, and whether they read back as the same text.").str("text", "The text.").req().long().returns("data", data.clone()),
            A::new("select", mark("Select a token"), "Select one token of the text (the selection is shared: Attention, Logit lens… follow it).").int("index", "Token index in the text, from 0 (start tokens not counted).").req().range(0.0, 1.0e7).returns("data", data.clone()),
            A::new("ids", mark("Token ids"), "The token ids of the text shown (what Copy ids copies).").read_only().returns("data", data.clone()),
            A::new("show", mark("Show the pieces, the languages or the vocabulary"), "Choose what the page shows: the pieces of the text, what the same sentence costs in each language, or the whole vocabulary.").choice("what", "pieces, languages or vocabulary.", &TAB_KEYS).req().returns("data", data),
            A::new("search", mark("Find a token in the vocabulary"), "Filter the vocabulary by a token's text or id.").str("text", "Part of the token's text, or its id (empty shows all)."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let text = args.get("text").and_then(Json::as_str);
        match action {
            "encode" => {
                self.text = text?.to_string();
                self.tab = 0;
                self.sync.push(&mut ctx.ws, &self.text);
                Some(format!("tokenizing {} characters", self.text.chars().count()))
            }
            "select" => {
                let i = args.get("index").and_then(Json::as_i64).filter(|v| *v >= 0)? as usize;
                if i >= self.ids.len() {
                    return None;
                }
                ctx.ws.token = Some(i + self.offset);
                Some(format!("token {i} selected"))
            }
            "ids" => Some(self.ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")),
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| args.get("what").and_then(Json::as_str) == Some(k))?;
                Some(format!("showing {}", TABS[self.tab]))
            }
            "search" => {
                self.tab = 2;
                self.filter = text.unwrap_or("").to_string();
                Some(format!("filtering by \"{}\"", self.filter))
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let chars = self.text.chars().count();
        let toks: Vec<Json> = self.ids.iter().zip(&self.pieces).enumerate().take(4096).map(|(i, (id, p))| obj! { "index" => i as i64, "id" => *id as i64, "piece" => p.clone() }).collect();
        obj! {
            "text" => self.text.clone(), "count" => self.ids.len() as i64, "characters" => chars as i64,
            "characters_per_token" => chars as f64 / self.ids.len().max(1) as f64, "reads_back" => whole(&self.text, &self.back), "tokens" => Json::Array(toks),
            "selected" => ctx.ws.token.and_then(|t| t.checked_sub(self.offset)).filter(|t| *t < self.ids.len()).map(|t| t as i64),
            "languages" => Json::Array(self.costs.iter().map(|c| obj! { "name" => c.name.clone(), "tokens" => c.tokens, "characters" => c.characters, "reads_back" => c.whole }).collect())
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let body = header(ui, r, &tr("Tokenizer"), &tr("Type anything: each coloured piece is one token, the unit the model reads and writes."));
        let kind = ctx.model.as_ref().map(|m| m.kind);
        self.none = kind.is_some_and(|k| !self.applies(k));
        let cut = if kind == Some(ModelKind::SpeechToText) {
            if crate::components::remote::run_choice(ui, ctx, body) {
                return;
            }
            let Some(m) = ctx.model.as_mut() else { return };
            let runner = m.listener();
            let Some(w) = loading(ui, body, runner, &tr("Loading the speech model")) else { return };
            Cut::Speech(w)
        } else {
            let Some(p) = need_probe(ui, ctx, body) else { return };
            Cut::Model(p)
        };
        if self.text.is_empty() && self.last.is_empty() {
            self.text = "ModelDive looks inside models. مرحبا بالعالم! 1234567 tokens…".into();
        }
        self.sync.pull(&ctx.ws, &mut self.text);
        self.cut(&cut);
        let (row, area) = body.take_top(40.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "tok-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        match self.tab {
            0 => self.pieces(ui, ctx, area, &cut),
            1 => {
                self.measure(&cut);
                self.languages(ui, ctx, area);
            }
            _ => self.vocabulary(ui, ctx, area, &cut),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_a_letter_is_shown_by_its_bytes() {
        assert_eq!(super::half_letter("<0xd9>").as_deref(), Some("D9"));
        // The Arabic letter meem is D9 85: "Ù" and the 0x85 that GPT-2 moves to U+0127.
        assert_eq!(super::half_letter("\u{D9}\u{127}").as_deref(), Some("D9 85"));
        assert_eq!(super::half_letter("\u{4E2D}"), None);
    }

    #[test]
    fn reading_back_ignores_only_case_and_spaces() {
        assert!(super::whole("Hello  World", "hello world "));
        assert!(!super::whole("Würde", "Wrde"));
    }
}
