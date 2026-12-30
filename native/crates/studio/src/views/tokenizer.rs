//! Tokenizer: how a model's text is cut into tokens, for every kind of model that reads or
//! writes text. The pieces of any text and whether they read back as the same text, the same
//! sentence in many languages (what each costs), and the whole vocabulary.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::loading;
use super::probe::{need_probe, Probe};
use super::{header, ActionSpec, View};
use crate::components::table::{Column, Table, Value};
use crate::components::stagecraft::{caption, chip, chip_width, ground, Player};
use crate::components::{act, segmented_strip};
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
    /// The cut, piece by piece: the walk along the pieces, and where a new cut starts to differ.
    player: Player,
    step: usize,
    recut: Option<usize>,
}

/// How long the walk stays on one piece, at the three speeds.
const PIECE_SECS: [f64; 3] = [0.5, 0.22, 0.09];

/// A row of values as one shape: an area under a line, a dot on each value, the largest marked
/// with its figure. `name` labels a place, `tip` is what pointing at it says.
fn shape(ui: &mut Ui, r: Rect, values: &[f32], name: &dyn Fn(usize) -> String, tip: &dyn Fn(usize) -> String) {
    let t = ui.theme.clone();
    let n = values.len();
    if n < 2 || r.h < 50.0 {
        return;
    }
    let most = values.iter().fold(1e-9f32, |a, v| a.max(*v));
    let best = (0..n).max_by(|a, b| values[*a].total_cmp(&values[*b])).unwrap_or(0);
    let plot = r.pad(8.0, 24.0, 8.0, 20.0);
    let step = plot.w / (n - 1) as f32;
    let rtl = ui.state.rtl;
    let x = |i: usize| if rtl { plot.right() - step * i as f32 } else { plot.x + step * i as f32 };
    let pts: Vec<(f32, f32)> = (0..n).map(|i| (x(i), plot.bottom() - values[i] / most * plot.h)).collect();
    let mut ordered = pts.clone();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    ui.canvas.fill_under(&ordered, plot.bottom(), t.series.with_alpha(0.16));
    ui.canvas.polyline(&ordered, 2.0, t.series);
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.grid);
    let every = ((34.0 / step).ceil() as usize).max(1);
    for i in 0..n {
        ui.canvas.fill_circle(pts[i].0, pts[i].1, if i == best { 5.0 } else { 3.0 }, if i == best { t.series_strong } else { t.series });
        if i % every == 0 || i == best {
            ui.label_center(Rect::new(pts[i].0 - 24.0, plot.bottom() + 4.0, 48.0, 15.0), &name(i), 10.5, if i == best { Font::Bold } else { Font::Regular }, if i == best { t.ink } else { t.muted });
        }
        let col = Rect::new(pts[i].0 - step / 2.0, r.y, step, r.h);
        if ui.hover(col) {
            ui.canvas.fill_rect(Rect::new(pts[i].0 - 0.5, plot.y, 1.0, plot.h), t.axis.with_alpha(0.5));
            ui.tip_here(tip(i));
        }
    }
    let figure = crate::lang::quantity(&util::thousands(values[best] as u64));
    let w = ui.text_width(&figure, 11.5, Font::Bold) + 14.0;
    let tag = Rect::new((pts[best].0 - w / 2.0).clamp(r.x, r.right() - w), (pts[best].1 - 27.0).max(r.y), w, 20.0);
    ui.canvas.fill_round_rect(tag, 10.0, t.series_strong);
    ui.label_center(tag, &figure, 11.5, Font::Bold, t.page);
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
        let ids = cut.encode(&self.text);
        self.recut = Some(ids.iter().zip(&self.ids).take_while(|(a, b)| a == b).count());
        self.ids = ids;
        self.pieces = self.ids.iter().map(|&i| cut.piece(i)).collect();
        self.back = cut.back(&self.ids);
        self.last = self.text.clone();
        self.offset = cut.start().len();
    }

    fn pieces(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, cut: &Cut) {
        let t = ui.theme.clone();
        let now = ui.input.time;
        let input = Rect::new(area.x, area.y, area.w, 56.0f32.min(area.h * 0.25));
        act::text_area(ui, "encode", id("tok-text"), input, &mut self.text, &tr("Text to cut into tokens"));
        self.sync.push(&mut ctx.ws, &self.text);
        let n = self.ids.len();
        // A new cut is walked piece by piece, from the first piece that changed.
        if let Some(from) = self.recut.take() {
            self.step = from.min(n.saturating_sub(1));
            if n == 0 || from >= n || !self.player.play(now) {
                self.step = n.saturating_sub(1);
                self.player.stop();
            }
        }
        let chars = self.text.chars().count();
        let same = whole(&self.text, &self.back);
        let (bar, stage) = area.pad(0.0, input.h + 10.0, 0.0, 0.0).take_bottom(46.0);
        let stage = Rect::new(stage.x, stage.y, stage.w, (stage.h - 6.0).max(60.0));
        ground(ui, stage);
        // Three figures on the picture; the fourth is what pointing at them says.
        let per = trf("{} tokens · {} characters · {} characters per token", &[&n, &chars, &format!("{:.2}", chars as f32 / n.max(1) as f32)]);
        let copy_w = ui.button_width(&tr("Copy ids")).max(96.0);
        let figures = [(trf("{} tokens", &[&n]), Some(t.series), per.clone()), (trf("{} characters", &[&chars]), None, per), (format!("{}: {}", tr("Reads back the same"), if same { tr("Yes") } else { tr("No") }), Some(if same { t.good } else { t.warning }), String::new())];
        let mut x = 12.0;
        for (text, tint, tip) in &figures {
            let w = chip_width(ui, text);
            if x + w > stage.w - copy_w - 24.0 {
                break;
            }
            let c = ui.at(stage, x, w, stage.y + 10.0, 24.0);
            chip(ui, c, text, *tint);
            if !tip.is_empty() {
                ui.tooltip(c, tip.clone());
            }
            x += w + 6.0;
        }
        if act::button(ui, "ids", ui.at(stage, stage.w - copy_w - 10.0, copy_w, stage.y + 8.0, 28.0), &tr("Copy ids"), ButtonKind::Normal) {
            ui.state.clipboard_out = Some(self.ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
        }
        let chosen = crate::components::tokens::chosen(ctx, n + self.offset).and_then(|k| k.checked_sub(self.offset));
        // One sentence under the pieces: what was lost, or what the chosen piece is.
        let say = if !same {
            Some(trf("Put together again the pieces give a different text, so the model never sees what was lost: “{}”", &[&self.back]))
        } else {
            chosen.filter(|i| *i < n).map(|i| trf("Chosen: token number {} in this text, id {} in the vocabulary, written there as “{}”. It appears {} times here.", &[&(i + 1), &self.ids[i], &cut.raw(self.ids[i]), &self.ids.iter().filter(|x| **x == self.ids[i]).count()]))
        };
        let mut field = stage.pad(14.0, 46.0, 10.0, 8.0);
        if let Some(say) = &say {
            let cap = caption(ui, stage, say, say, 8.0);
            field.h = (cap.y - 8.0 - field.y).max(34.0);
        }
        // Many pieces: smaller, without their numbers underneath.
        let small = n > 160 || field.h < 100.0;
        // A short text is drawn large; the pieces stand in the middle of the picture.
        let large = !small && n <= 48 && field.h >= 260.0 && field.w >= 520.0;
        let (size, high, pitch) = if small { (13.0, 28.0, 34.0) } else if large { (22.0, 50.0, 86.0) } else { (16.0, 36.0, 62.0) };
        let widths: Vec<f32> = self.pieces.iter().enumerate().map(|(i, piece)| {
            let shown = util::visible(piece);
            let under = if small { 0.0 } else { ui.text_width(&self.ids[i].to_string(), 10.0, Font::Mono) + 6.0 };
            (ui.text_width(if shown.is_empty() { "∅" } else { &shown }, size, Font::Mono) + if large { 26.0 } else { 18.0 }).max(under).min(field.w - 12.0)
        }).collect();
        let mut rows = 1.0;
        let mut run = 0.0;
        for w in &widths {
            if run + w > field.w - 12.0 && run > 0.0 {
                rows += 1.0;
                run = 0.0;
            }
            run += w + 5.0;
        }
        let lift = ((field.h - rows * pitch) * 0.42).max(0.0);
        let (playing, step) = (self.player.playing, self.step);
        let within = self.player.within(now, PIECE_SECS);
        let mut picked = None;
        ui.scroll(id("tok-chips"), field, |ui, a| {
            let rtl = ui.state.rtl;
            let (mut x, mut y) = (0.0, a.y + 4.0 + lift);
            for (i, piece) in self.pieces.iter().enumerate() {
                let shown = util::visible(piece);
                let shown = if shown.is_empty() { "∅".to_string() } else { shown };
                let w = widths[i].min(a.w);
                if x + w > a.w {
                    x = 0.0;
                    y += pitch;
                }
                let at = Rect::new(if rtl { a.right() - x - w } else { a.x + x }, y, w, high);
                x += w + 5.0;
                // Pieces the walk has not reached yet are only outlined.
                if playing && i > step {
                    ui.canvas.stroke_round_rect(at, 7.0, 1.0, t.border.with_alpha(0.5));
                    continue;
                }
                let now_cut = playing && i == step;
                let drop = if now_cut { (1.0 - within) * 6.0 } else { 0.0 };
                let chip = Rect::new(at.x, at.y - drop, at.w, at.h);
                let c = t.palette[i % 6];
                ui.canvas.fill_round_rect(chip, 7.0, c.with_alpha(if now_cut { 0.38 } else { 0.18 }));
                if now_cut {
                    ui.canvas.stroke_round_rect(chip, 7.0, 1.6, c);
                }
                if chosen == Some(i) {
                    ui.canvas.stroke_round_rect(chip, 7.0, 1.8, t.series_strong);
                }
                ui.label_center(chip, &shown, size, Font::Mono, t.ink);
                if !small {
                    ui.label_center(Rect::new(at.x - 2.0, at.bottom() + 3.0, at.w + 4.0, 14.0), &self.ids[i].to_string(), 10.0, Font::Mono, t.muted);
                }
                if ui.clicked(chip) {
                    picked = Some(i + self.offset);
                }
                ui.tooltip(chip, format!("{}\n“{}”", trf("token {}", &[&self.ids[i]]), piece.escape_debug()));
            }
            y + pitch - a.y - lift
        });
        if picked.is_some() {
            ctx.ws.token = picked;
        }
        if n > 0 {
            let pieces = &self.pieces;
            self.player.bar(ui, Rect::new(bar.x, bar.y + 3.0, bar.w, 40.0), id("tok-walk"), &mut self.step, n, PIECE_SECS, t.series, &|k| pieces.get(k).map(|p| util::visible(p)).unwrap_or_default());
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
        // Each language's sentence as its pieces in a row: more pieces, a longer row.
        let rows = self.costs.len().min(12);
        let row_h = ((area.h * 0.5 - 50.0) / rows.max(1) as f32).clamp(13.0, 22.0);
        let (chart, list) = area.take_top(row_h * rows as f32 + 58.0);
        let inner = ui.panel(Rect::new(chart.x, chart.y, chart.w, chart.h - 12.0), &tr("Tokens for the same sentence, times English"));
        let most = self.costs.iter().take(rows).map(|c| c.tokens).max().unwrap_or(1).max(1) as f32;
        let name_w = 92.0f32.min(inner.w * 0.24);
        let unit = ((inner.w - name_w - 56.0) / most).clamp(1.5, 16.0);
        for (i, c) in self.costs.iter().take(rows).enumerate() {
            let y = inner.y + i as f32 * row_h;
            let line = Rect::new(inner.x, y, inner.w, row_h);
            ui.label(ui.at(inner, 0.0, name_w - 6.0, y, row_h), &c.name, 11.5, Font::Regular, t.ink2);
            let tint = if c.whole { t.palette[i % 6] } else { t.critical };
            for k in 0..c.tokens {
                let piece = ui.at(inner, name_w + k as f32 * unit, (unit - 1.5).max(1.0), y + 3.0, row_h - 6.0);
                ui.canvas.fill_round_rect(piece, (unit / 3.0).min(3.0), tint.with_alpha(if i == 0 { 0.9 } else { 0.6 }));
            }
            let times = ui.at(inner, name_w + c.tokens as f32 * unit + 6.0, 48.0, y, row_h);
            ui.label(times, &crate::lang::quantity(&format!("{:.1}×", c.tokens as f32 / base)), 11.0, Font::Bold, if c.whole { t.ink } else { t.critical });
            ui.tooltip(line, format!("{}: {}", c.name, trf("{} tokens", &[&c.tokens])));
        }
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
        let lengths = &self.lengths;
        let place = |i: usize| if i == 15 { "16+".to_string() } else { (i + 1).to_string() };
        shape(ui, inner, lengths, &place, &|i| format!("{}: {}", trf("{} characters", &[&place(i)]), trf("{} tokens", &[&util::thousands(lengths[i] as u64)])));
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
