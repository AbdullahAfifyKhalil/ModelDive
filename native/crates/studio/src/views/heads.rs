//! Heads: what each attention head does, found with the classic probe.
//!
//! The model reads a run of random tokens twice over. Heads that look one token back are
//! previous-token heads; heads that, in the repeat, look at the token right after the earlier
//! copy of the current one are induction heads (they let a model continue patterns it has seen);
//! heads that look at the earlier copy itself are duplicate-token heads; heads that pour their
//! attention onto the first token are attention sinks (resting heads).

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

use super::{error, working, View};
use crate::jobs::Job;
use crate::{Ctx, Engine};

const KINDS: [&str; 4] = [mark("previous token"), mark("induction"), mark("duplicate token"), mark("attention sink")];

/// The heading over each kind's strongest heads (whole phrases, so they translate cleanly).
const STRONGEST: [&str; 4] = [mark("Strongest previous-token heads"), mark("Strongest induction heads"), mark("Strongest duplicate-token heads"), mark("Strongest attention-sink heads")];

/// Scores per head: [previous, induction, duplicate, sink], each the mean attention (0–1).
pub struct Scores {
    layers: usize,
    heads: usize,
    /// Whether layer `l` actually has attention (false for Mamba / RWKV / DeltaNet / ShortConv blocks).
    has_attn: Vec<bool>,
    s: Vec<[f32; 4]>,
    length: usize,
    /// What the score rests on (language models): the tokens read twice, for the switch-off test.
    twice: Option<Vec<u32>>,
    /// Attention heads really present in each layer.
    present: Vec<usize>,
}

/// One line of the switch-off test: whose heads were off, and the loss on the second reading.
#[derive(Clone)]
struct Off {
    kind: Option<usize>,
    heads: Vec<(usize, usize)>,
    first: f32,
    second: f32,
}

/// Switch off the four strongest heads of each kind, and four picked at random, and read the
/// repeated tokens again. Only what the second reading loses beyond the first is copying lost.
fn switch_off(engine: &Engine, sc: &Scores, p: &crate::jobs::Progress) -> Result<Vec<Off>, String> {
    let Some(ids) = &sc.twice else { return Err(tr("This test is for language models.")) };
    let model = &engine.model;
    let real: Vec<(usize, usize)> = (0..sc.layers).filter(|l| sc.has_attn[*l]).flat_map(|l| (0..sc.present[l]).map(move |h| (l, h))).collect();
    let take = 4.min(real.len());
    let mut sets: Vec<(Option<usize>, Vec<(usize, usize)>)> = vec![(None, Vec::new())];
    for k in 0..KINDS.len() {
        let mut o = real.clone();
        o.sort_by(|a, b| sc.s[b.0 * sc.heads + b.1][k].total_cmp(&sc.s[a.0 * sc.heads + a.1][k]));
        sets.push((Some(k), o[..take].to_vec()));
    }
    let mut pool = real.clone();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let chance = (0..take)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            pool.swap_remove((rng % pool.len() as u64) as usize)
        })
        .collect();
    sets.push((Some(KINDS.len()), chance));
    let (n, v) = (ids.len(), model.vocab);
    let offset = n - 2 * sc.length;
    let count = sets.len();
    let mut out = Vec::new();
    for (i, (kind, heads)) in sets.into_iter().enumerate() {
        p.set(i as f32 / count as f32, tr("Reading again without some heads"));
        let c = modeldive_engine::model::Controls { silenced_heads: heads.clone(), ..Default::default() };
        let l = model.forward(ids, &mut model.new_cache(), &c, Default::default(), &mut Default::default()).map_err(|e| e.to_string())?;
        // The mean loss of the tokens at `from..to`, each guessed from the one before.
        let loss = |from: usize, to: usize| (from..to).map(|q| -modeldive_engine::model::softmax_vec(&l[(q - 1) * v..q * v])[ids[q] as usize].max(1e-30).ln()).sum::<f32>() / (to - from).max(1) as f32;
        out.push(Off { kind, heads, first: loss(offset.max(1), offset + sc.length), second: loss(offset + sc.length + 1, n) });
    }
    Ok(out)
}

fn classify(engine: &Engine, length: usize, p: &crate::jobs::Progress) -> Result<Scores, String> {
    let model = &engine.model;
    let layers = model.layers();
    let has_attn: Vec<bool> = model
        .blocks
        .iter()
        .map(|b| b.attention.heads > 0 && b.conv.is_none() && b.delta.is_none() && b.mamba.is_none() && b.recur.is_none())
        .collect();
    let heads = model.blocks.iter().zip(&has_attn).filter(|(_, &a)| a).map(|(b, _)| b.attention.heads).max().unwrap_or(0);
    if layers == 0 || heads == 0 {
        return Err(tr("This model has no attention layers to classify."));
    }
    // Ordinary vocabulary tokens drawn with a fixed seed, so runs are repeatable.
    let mut pool: Vec<u32> = engine.tokenizer.encode(" the of and to in is was for that on with as by at from his her they which are this be had not but have one were an all their there been has when who more no if out so said what up its about into than them can only other new some could time these two may first then do any like my now over such our man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three").into_iter().filter(|&t| (t as usize) < model.vocab).collect();
    if pool.is_empty() {
        let bos = engine.tokenizer.start_token.or(engine.tokenizer.bos);
        pool = (0..model.vocab.min(512) as u32)
            .filter(|t| Some(*t) != bos && !engine.tokenizer.eos.contains(t))
            .skip(4)
            .take(128)
            .collect();
    }
    if pool.is_empty() {
        return Err(tr("The tokenizer gave no ordinary words to probe with."));
    }
    let mut rng = 0x2545F4914F6CDD1Du64;
    let random: Vec<u32> = (0..length)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            pool[(rng % pool.len() as u64) as usize]
        })
        .collect();
    let mut ids = Vec::with_capacity(2 * length + 1);
    if let Some(b) = engine.tokenizer.start_token.or(engine.tokenizer.bos) {
        ids.push(b);
    }
    let offset = ids.len();
    ids.extend(&random);
    ids.extend(&random);
    p.set(0.2, tr("Reading random tokens twice"));
    let probe = inspect::probe(model, &ids, &Default::default(), inspect::record_all()).map_err(|e| e.to_string())?;
    p.set(0.8, tr("Scoring every head"));
    let mut s = vec![[0f32; 4]; layers * heads];
    for l in 0..layers {
        if !has_attn[l] {
            continue;
        }
        let layer_heads = model.blocks[l].attention.heads.min(heads);
        for h in 0..layer_heads {
            let (mut prev, mut ind, mut dup, mut sink, mut n) = (0f32, 0f32, 0f32, 0f32, 0f32);
            // The repeated half, where every kind of head can show itself.
            for q in offset + length + 1..ids.len() {
                let Some(row) = probe.attention_row(l, h, q) else { continue };
                if q >= row.len() || q < length {
                    continue;
                }
                prev += row[q - 1];
                dup += row[q - length];
                ind += row[q - length + 1];
                sink += row[0];
                n += 1.0;
            }
            if n > 0.0 {
                s[l * heads + h] = [prev / n, ind / n, dup / n, sink / n];
            }
        }
    }
    let present = model.blocks.iter().map(|b| b.attention.heads.min(heads)).collect();
    Ok(Scores { layers, heads, has_attn, s, length, twice: Some(ids), present })
}

/// The same probe on an encoder: random vocabulary words read twice between its special tokens.
/// Attention runs both ways, so "previous token" and the rest are measured the same way, and the
/// sink is the first special token ([CLS] / <s>).
fn classify_encoder(enc: &modeldive_engine::encoder::Encoder, length: usize, p: &crate::jobs::Progress) -> Result<Scores, String> {
    let tok = &enc.tokenizer;
    if enc.heads == 0 {
        return Err(tr("This model has no attention layers to classify."));
    }
    let words: Vec<&str> = "the of and to in is was for that on with as by at from his her they which are this be had not but have one were an all their there been has when who more no if out so said what up its about into than them can only other new some could time these two may first then do any like my now over such our man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three".split(' ').collect();
    // Pre-filter to words that survive encoding without splitting at the boundary; fall back to all words.
    let single_words: Vec<&str> = words
        .iter()
        .copied()
        .filter(|w| {
            let e = tok.encode(&format!("the {w}"), None);
            let stripped = e.ids.len().saturating_sub(usize::from(tok.cls.is_some()) + usize::from(tok.sep.is_some()));
            stripped == 2
        })
        .collect();
    let vocab_words = if single_words.len() >= 8 { &single_words } else { &words };
    if vocab_words.is_empty() {
        return Err(tr("The tokenizer gave no ordinary words to probe with."));
    }
    let mut rng = 0x2545F4914F6CDD1Du64;
    let random: Vec<&str> = (0..length)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            vocab_words[(rng % vocab_words.len() as u64) as usize]
        })
        .collect();
    let half = random.join(" ");
    // Prepend a leading anchor word so both copies of `half` begin with an identical leading space
    // and produce identically aligned token ID sequences under BPE/SentencePiece tokenizers.
    let prefix = vocab_words[0];
    let prefix_enc = tok.encode(prefix, None);
    let prefix_body_len = prefix_enc
        .ids
        .len()
        .saturating_sub(usize::from(tok.cls.is_some_and(|c| prefix_enc.ids.first() == Some(&c))))
        .saturating_sub(usize::from(tok.sep.is_some_and(|c| prefix_enc.ids.last() == Some(&c))));
    p.set(0.2, tr("Reading random tokens twice"));
    let pass = enc.forward(&format!("{prefix} {half} {half}"), None, true).map_err(|e| e.to_string())?;
    p.set(0.8, tr("Scoring every head"));
    let ids = &pass.encoding.ids;
    let n = ids.len();
    let cls_off = usize::from(tok.cls.is_some_and(|c| ids.first() == Some(&c)));
    let sep_tail = usize::from(tok.sep.is_some_and(|c| ids.last() == Some(&c)));
    let offset = (cls_off + prefix_body_len).min(n);
    let body = n.saturating_sub(offset + sep_tail);
    let mut span = body / 2;
    // Verify exact token-ID match between the two halves (handles any truncation or boundary split).
    if span >= 2 && offset + 2 * span <= n && ids[offset..offset + span] != ids[offset + span..offset + 2 * span] {
        // Search for the longest exact adjacent repeated block starting near `offset`.
        span = 0;
        for cand in (2..=body / 2).rev() {
            if offset + 2 * cand <= n && ids[offset..offset + cand] == ids[offset + cand..offset + 2 * cand] {
                span = cand;
                break;
            }
        }
    }
    if span < 2 {
        return Err(tr("The encoder could not align a repeated token sequence within its context window."));
    }
    let (layers, heads) = (pass.attention.len(), enc.heads);
    let has_attn: Vec<bool> = pass.attention.iter().map(|a| a.len() >= heads * n * n).collect();
    let mut s = vec![[0f32; 4]; layers * heads];
    for (l, a) in pass.attention.iter().enumerate() {
        if !has_attn[l] {
            continue;
        }
        for h in 0..heads {
            let (mut prev, mut ind, mut dup, mut sink, mut count) = (0f32, 0f32, 0f32, 0f32, 0f32);
            for q in offset + span + 1..offset + 2 * span {
                let row = &a[(h * n + q) * n..(h * n + q + 1) * n];
                prev += row[q - 1];
                dup += row[q - span];
                ind += row[q - span + 1];
                sink += row[0];
                count += 1.0;
            }
            if count > 0.0 {
                s[l * heads + h] = [prev / count, ind / count, dup / count, sink / count];
            }
        }
    }
    Ok(Scores { layers, heads, has_attn, s, length: span, twice: None, present: vec![heads; layers] })
}

/// Mean scores over the repeated half of `n` positions: `offset` positions lead the first copy
/// of `length` tokens. `a` is heads × n × n.
fn score_layers(attention: &[Vec<f32>], heads: usize, n: usize, offset: usize, length: usize) -> Vec<[f32; 4]> {
    let mut s = vec![[0f32; 4]; attention.len() * heads];
    for (l, a) in attention.iter().enumerate() {
        for h in 0..heads {
            let (mut prev, mut ind, mut dup, mut sink, mut count) = (0f32, 0f32, 0f32, 0f32, 0f32);
            for q in offset + length + 1..(offset + 2 * length).min(n) {
                let Some(row) = a.get((h * n + q) * n..(h * n + q + 1) * n) else { continue };
                prev += row[q - 1];
                dup += row[q - length];
                ind += row[q - length + 1];
                sink += row[0];
                count += 1.0;
            }
            if count > 0.0 {
                s[l * heads + h] = [prev / count, ind / count, dup / count, sink / count];
            }
        }
    }
    s
}

/// The probe on an encoder–decoder model: random source words read twice by the encoder, or the
/// same random tokens written twice by the decoder (teacher-forced after its start token).
fn classify_s2s(m: &modeldive_engine::seq2seq::Seq2Seq, length: usize, decoder: bool, p: &crate::jobs::Progress) -> Result<Scores, String> {
    let (_, pool) = m.tokenize("the of and to in is was for that on with as by at from his her they which are this be had not but have one were an all their there been has when who more no if out so said what up its about into than them can only other new some could time these two may first then do any like my now over such our man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here");
    let pool: Vec<u32> = pool.into_iter().filter(|&t| t != m.eos).collect();
    if pool.is_empty() {
        return Err(tr("The tokenizer gave no ordinary words to probe with."));
    }
    let mut rng = 0x2545F4914F6CDD1Du64;
    let random: Vec<u32> = (0..length)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            pool[(rng % pool.len() as u64) as usize]
        })
        .collect();
    let twice: Vec<u32> = random.iter().chain(&random).copied().collect();
    p.set(0.2, tr("Reading random tokens twice"));
    let heads = m.heads.max(1);
    let (attention, n, offset) = if decoder {
        // Source: the same tokens, so cross-attention has something to read.
        let pass = super::probe::s2s_forced(m, &twice, twice.iter().map(|&t| m.token(t).to_string()).collect(), &twice)?;
        let n = pass.target.len();
        (pass.decoder, n, 1)
    } else {
        let enc = m.encode_ids(&twice, Vec::new()).map_err(|e| e.to_string())?;
        (enc.attention, twice.len(), 0)
    };
    p.set(0.8, tr("Scoring every head"));
    let layers = attention.len();
    let has_attn: Vec<bool> = attention.iter().map(|a| !a.is_empty()).collect();
    // Decoder positions: start, then the first copy (1..=length), then the second copy.
    Ok(Scores { layers, heads, has_attn, s: score_layers(&attention, heads, n, offset, length), length, twice: None, present: vec![heads; layers] })
}

#[derive(Default)]
pub struct Heads {
    job: Option<Job<Arc<Scores>>>,
    hover: Option<(usize, usize)>,
    /// Encoder–decoder models: probe the decoder (else the encoder).
    decoder: bool,
    /// The switch-off test.
    off: Option<Job<Vec<Off>>>,
    test: bool,
    table: crate::components::table::Table,
    /// When the scores were first shown: the dials turn up from there.
    born: f64,
}

/// What a head of one kind does, in a few strokes: six tokens in a row and the look from the
/// reading token back to what this kind looks at. `time` moves a point along the look.
fn kind_sign(ui: &mut Ui, r: Rect, kind: usize, time: f32, c: Color) {
    let t = ui.theme.clone();
    let n = 6;
    let step = r.w / n as f32;
    let base = r.bottom() - 5.0;
    let x = |i: usize| r.x + step * (i as f32 + 0.5);
    // Tokens that are the same word share a colour: the copy and what followed it.
    let same: &[usize] = match kind {
        1 | 2 => &[0, 4],
        _ => &[],
    };
    for i in 0..n {
        let mark = same.contains(&i);
        ui.canvas.fill_circle(x(i), base, if mark { 3.4 } else { 2.6 }, if mark { t.palette[1] } else { t.muted.with_alpha(0.55) });
    }
    let looks: &[(usize, usize)] = match kind {
        0 => &[(5, 4)],
        1 => &[(4, 1)],
        2 => &[(4, 0)],
        _ => &[(5, 0), (4, 0), (3, 0), (2, 0)],
    };
    for (k, (from, to)) in looks.iter().enumerate() {
        let (a, b) = (x(*from), x(*to));
        let rise = ((a - b).abs() * 0.5).min(r.h - 9.0);
        let at = |u: f32| (a + (b - a) * u, base - 4.0 - (u * std::f32::consts::PI).sin() * rise);
        let pts: Vec<(f32, f32)> = (0..=14).map(|i| at(i as f32 / 14.0)).collect();
        ui.canvas.polyline(&pts, 1.5, c.with_alpha(0.55));
        let u = (time * 0.7 + k as f32 * 0.21).fract();
        let p = at(u);
        ui.canvas.fill_circle(p.0, p.1, 2.6, c);
    }
}

/// A small dial: a ring filled as far as `value` (0 to 1), the figure inside.
fn dial(ui: &mut Ui, (cx, cy): (f32, f32), radius: f32, value: f32, shown: f32, c: Color, strong: bool) {
    let t = ui.theme.clone();
    ui.canvas.stroke_circle(cx, cy, radius, 4.0, t.grid);
    let sweep = (value * shown).clamp(0.0, 1.0);
    let steps = ((sweep * 40.0).ceil() as usize).max(2);
    let pts: Vec<(f32, f32)> = (0..=steps)
        .map(|k| {
            let a = sweep * k as f32 / steps as f32 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
            (cx + a.cos() * radius, cy + a.sin() * radius)
        })
        .collect();
    ui.canvas.polyline(&pts, 4.0, c);
    if strong {
        ui.canvas.stroke_circle(cx, cy, radius + 4.5, 1.6, t.series_strong);
    }
    ui.label_center(Rect::new(cx - radius, cy - 8.0, radius * 2.0, 16.0), &crate::lang::digits(&format!("{:.0}", value * shown * 100.0)), 10.5, Font::Bold, t.ink);
}

impl Heads {
    /// The switch-off test under the map; returns what is left for the map.
    fn switched(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) -> Rect {
        use crate::components::table::{Column, Value};
        let t = ui.theme.clone();
        let done = self.off.as_mut().map(|j| (j.progress.get().0, j.done().cloned()));
        let Some((progress, done)) = done else {
            let (map, bar) = area.take_top(area.h - 44.0);
            let label = tr("Switch the strongest heads off");
            let w = ui.text_width(&label, 13.0, Font::Regular) + 32.0;
            if crate::components::act::button(ui, "test", ui.at(bar, 0.0, w, bar.y + 8.0, 30.0), &label, modeldive_ui::ButtonKind::Primary) {
                self.test = true;
            }
            ui.label(ui.at(bar, w + 12.0, bar.w - w - 12.0, bar.y + 8.0, 30.0), &tr("and see whether the model can still repeat what it has read"), 12.5, Font::Regular, t.muted);
            return map;
        };
        let (map, low) = area.take_top((area.h * 0.5).max(area.h - 262.0));
        let low = low.pad(0.0, 8.0, 0.0, 0.0);
        match done {
            None => working(ui, low, &tr("Reading again without some heads"), progress),
            Some(Err(e)) => error(ui, low, &e),
            Some(Ok(v)) => {
                let base = v[0].second;
                let rise = |k: usize| v.iter().find(|o| o.kind == Some(k)).map_or(0.0, |o| o.second - base);
                let (ind, chance) = (rise(1), rise(KINDS.len()));
                // Copying is only there to lose when the second reading is easier than the first.
                let copies = v[0].first - v[0].second;
                let say = if copies < 0.5 {
                    trf("This model hardly repeats what it has read: the second reading is only {} easier than the first, so there is little copying to switch off.", &[&format!("{copies:.2}")])
                } else if ind > chance.max(0.0) * 2.0 + 0.2 {
                    trf("Without its induction heads the model repeats much worse (loss +{}, against +{} without four random heads): these heads do the copying.", &[&format!("{ind:.2}"), &format!("{chance:.2}")])
                } else {
                    trf("Without its induction heads the loss changes by {}, against {} without four random heads: other heads take over the copying.", &[&format!("{ind:+.2}"), &format!("{chance:+.2}")])
                };
                let h = ui.paragraph(Rect::new(low.x, low.y, low.w, 36.0), &say, 12.5, Font::Bold, t.ink);
                let cols = [Column::new(mark("Switched off"), 1.6), Column::new(mark("Heads"), 2.2), Column::new(mark("Loss, first reading"), 1.0), Column::new(mark("Loss, second reading"), 1.0), Column::new(mark("Change"), 0.8)];
                self.table.draw(ui, ctx, "heads-off", low.pad(0.0, h + 8.0, 0.0, 0.0), &cols, v.len(), 26.0, &|r, c| {
                    let o = &v[r];
                    match c {
                        0 => Value::Text(match o.kind {
                            None => tr("nothing"),
                            Some(k) => KINDS.get(k).map_or_else(|| tr("four at random"), |s| tr(s)),
                        }),
                        1 => Value::Text(o.heads.iter().map(|(l, h)| format!("L{l}·H{h}")).collect::<Vec<_>>().join("  ")),
                        2 => Value::Num(f64::from(o.first), format!("{:.2}", o.first)),
                        3 => Value::Num(f64::from(o.second), format!("{:.2}", o.second)),
                        _ => Value::Num(f64::from(o.second - base), if r == 0 { String::new() } else { format!("{:+.2}", o.second - base) }),
                    }
                }, None);
            }
        }
        map
    }
}

impl View for Heads {
    fn name(&self) -> &'static str {
        mark("Heads")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Encoder | Translation)
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Find previous-token, induction, duplicate-token and attention-sink heads")
    }
    fn reset(&mut self) {
        self.job = None;
        self.off = None;
        self.born = 0.0;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.off.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let Some(Some(Ok(sc))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return Json::Null };
        let heads = (0..sc.layers).filter(|l| sc.has_attn[*l]).flat_map(|l| (0..sc.present[l]).map(move |h| (l, h))).map(|(l, h)| {
            let v = sc.s[l * sc.heads + h];
            obj! { "layer" => l, "head" => h, "previous_token" => f64::from(v[0]), "induction" => f64::from(v[1]), "duplicate_token" => f64::from(v[2]), "attention_sink" => f64::from(v[3]) }
        });
        let mut j = obj! { "random_tokens_read_twice" => sc.length, "heads" => Json::Array(heads.collect()) };
        if let Some(Some(Ok(v))) = self.off.as_ref().map(|j| j.result.as_ref()) {
            j.insert("switched_off", Json::Array(v.iter().map(|o| obj! { "kind" => match o.kind { None => "none", Some(k) => KINDS.get(k).copied().unwrap_or("random") }, "heads" => o.heads.iter().map(|(l, h)| format!("L{l}.H{h}")).collect::<Vec<_>>().join(" "), "loss_first_reading" => f64::from(o.first), "loss_second_reading" => f64::from(o.second) }).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("part", mark("Probe the encoder or the decoder (encoder–decoder models)"), "Encoder-decoder models: probe the heads of the encoder or of the decoder.").choice("part", "Which stack.", &["encoder", "decoder"]).req().long(),
            A::new("test", mark("Switch the strongest heads off"), "Language models: switch off the four strongest heads of each kind, and four at random, and measure how much worse the repeated tokens are predicted. Shows whether the heads found really do the copying.").long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action == "test" {
            self.test = true;
            return Some("reading again without the strongest heads".into());
        }
        (action == "part").then(|| {
            let decoder = args.get("part").and_then(modeldive_core::Json::as_str) == Some("decoder");
            if decoder != self.decoder {
                self.decoder = decoder;
                self.job = None;
            }
            format!("probing the {}", if decoder { "decoder" } else { "encoder" })
        })
    }
    fn context(&self, ctx: &Ctx) -> String {
        let Some(Some(Ok(sc))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return "Heads view: not run yet.".into() };
        let mut out = String::new();
        if let (Some(l), Some(h)) = (ctx.ws.layer, ctx.ws.head) {
            out.push_str(&format!("Chosen head: L{l}.H{h}. "));
        }
        out += &format!("Heads view: {} layers × {} heads probed with {} random tokens read twice. Strongest heads of each kind (layer.head score): ", sc.layers, sc.heads, sc.length);
        for (k, kind) in KINDS.iter().enumerate() {
            let mut order: Vec<usize> = (0..sc.s.len()).filter(|&i| sc.has_attn.get(i / sc.heads).copied().unwrap_or(true)).collect();
            order.sort_by(|a, b| sc.s[*b][k].total_cmp(&sc.s[*a][k]));
            let top: Vec<String> = order.iter().take(5).map(|&i| format!("L{}.H{} {:.2}", i / sc.heads, i % sc.heads, sc.s[i][k])).collect();
            out.push_str(&format!("{kind}: {}; ", top.join(", ")));
        }
        out
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Heads"), &tr("Each attention head has a job. This probe reads a run of random tokens twice and measures, for every head, how much it looks one token back (previous token), at the token after the earlier copy (induction), at the earlier copy itself (duplicate), or at the very first token (a resting \"sink\")."));
        let Some(probe) = super::probe::need_probe(ui, ctx, r) else { return };
        let mut r = r;
        if matches!(probe, super::probe::Probe::S2s(_)) {
            let (bar, rest) = r.take_top(36.0);
            let parts = [mark("Encoder self-attention"), mark("Decoder self-attention")];
            if let Some(i) = crate::components::segmented(ui, Rect::new(bar.x, bar.y, 320.0f32.min(bar.w), 28.0), &parts, usize::from(self.decoder)) {
                if (i == 1) != self.decoder {
                    self.decoder = i == 1;
                    self.job = None;
                }
            }
            r = rest;
        }
        let decoder = self.decoder;
        let kept = probe.clone();
        let job = self.job.get_or_insert_with(|| {
            Job::spawn_model(move |p| match &probe {
                super::probe::Probe::Llm(e) => classify(e, 48, p).map(Arc::new),
                super::probe::Probe::Enc(enc) => classify_encoder(enc, 24, p).map(Arc::new),
                super::probe::Probe::S2s(m) => classify_s2s(m, 16, decoder, p).map(Arc::new),
            })
            .named(&tr("Classifying heads"))
        });
        let sc = match job.done() {
            None => {
                let (k, m) = job.progress.get();
                return working(ui, r, &m, k);
            }
            Some(Err(e)) => return error(ui, r, &e.clone()),
            Some(Ok(s)) => s.clone(),
        };
        // Grid: layers down, heads across; colour by the head's strongest kind.
        let colors = [t.palette[0], t.palette[1], t.palette[2], t.palette[6]];
        let (legend, rest) = r.take_top(30.0);
        let mut x = legend.x;
        for (k, kind) in KINDS.iter().enumerate() {
            ui.canvas.fill_round_rect(Rect::new(x, legend.y + 8.0, 12.0, 12.0), 3.0, colors[k]);
            let kind = tr(kind);
            let w = ui.text_width(&kind, 12.5, Font::Regular);
            ui.label(Rect::new(x + 18.0, legend.y, w + 4.0, 28.0), &kind, 12.5, Font::Regular, t.ink2);
            x += w + 40.0;
        }
        let rest = if sc.twice.is_some() { self.switched(ui, ctx, rest) } else { rest };
        let (grid_r, side) = rest.take_left((rest.w * 0.62).max(300.0));
        let grid = grid_r.pad(40.0, 26.0, 10.0, 10.0);
        let cw = (grid.w / sc.heads as f32).min(76.0);
        let ch = (grid.h / sc.layers as f32).min(48.0);
        for h in (0..sc.heads).step_by((sc.heads / 16).max(1)) {
            ui.label_center(Rect::new(grid.x + h as f32 * cw, grid.y - 20.0, cw, 16.0), &h.to_string(), 10.0, Font::Mono, t.muted);
        }
        let mut hover = None;
        let chosen = ctx.ws.layer.zip(ctx.ws.head);
        for l in 0..sc.layers {
            // Rows lower than the letters: name only every second, third… layer.
            if l % (sc.layers / 16).max((12.0 / ch.max(0.5)).ceil() as usize).max(1) == 0 {
                ui.label_right(Rect::new(grid_r.x, grid.y + l as f32 * ch, 34.0, ch), &format!("L{l}"), 10.0, Font::Mono, t.muted);
            }
            let layer_has_attn = sc.has_attn.get(l).copied().unwrap_or(true);
            for h in 0..sc.heads {
                let cell = Rect::new(grid.x + h as f32 * cw, grid.y + l as f32 * ch, cw - 2.0, ch - 2.0);
                if !layer_has_attn {
                    ui.canvas.fill_round_rect(cell, 3.0, t.wash);
                    if ui.hover(cell) {
                        hover = Some((l, h));
                    }
                    continue;
                }
                let v = sc.s[l * sc.heads + h];
                let (k, best) = v.iter().enumerate().fold((0, 0f32), |acc, (i, &x)| if x > acc.1 { (i, x) } else { acc });
                let base = t.inset;
                ui.canvas.fill_round_rect(cell, 3.0, base.mix(colors[k], (best * 1.4).min(1.0)));
                if ui.hover(cell) {
                    hover = Some((l, h));
                    ui.canvas.stroke_round_rect(cell, 3.0, 1.5, t.ink);
                    if ui.input.pressed {
                        ctx.ws.layer = Some(l);
                        ctx.ws.head = Some(h);
                    }
                }
                if chosen == Some((l, h)) {
                    ui.canvas.stroke_round_rect(cell.inset(-1.5), 3.0, 2.5, t.series_strong);
                }
            }
        }
        if let Some((l, h)) = hover {
            if !sc.has_attn.get(l).copied().unwrap_or(true) {
                ui.tip_here(trf("layer {} (no attention)", &[&l]));
            } else {
                let v = sc.s[l * sc.heads + h];
                let mut tip = trf("layer {}, head {}", &[&l, &h]);
                for (k, kind) in KINDS.iter().enumerate() {
                    tip.push_str(&format!("\n{} {:.0}%", tr(kind), v[k] * 100.0));
                }
                ui.tip_here(tip);
            }
        }
        self.hover = hover;
        if std::mem::take(&mut self.test) {
            if let super::probe::Probe::Llm(e) = &kept {
                let (e, sc) = (e.clone(), sc.clone());
                self.off = Some(Job::spawn_model(move |p| switch_off(&e, &sc, p)));
            }
        }
        // Strongest heads of each kind, after the chosen head and where to take it.
        let side = side.pad(20.0, 0.0, 0.0, 0.0);
        let mut y = side.y;
        if let Some((l, h)) = ctx.ws.layer.zip(ctx.ws.head).filter(|(l, h)| *l < sc.layers && *h < sc.heads) {
            let v = sc.s[l * sc.heads + h];
            let (k, best) = v.iter().enumerate().fold((0, 0f32), |acc, (i, &x)| if x > acc.1 { (i, x) } else { acc });
            ui.label(ui.at(side, 0.0, side.w, y, 20.0), &trf("Chosen: layer {}, head {}", &[&l, &h]), 13.0, Font::Bold, t.series_strong);
            y += 22.0;
            ui.label(ui.at(side, 0.0, side.w, y, 18.0), &format!("{} {:.0}%", tr(KINDS[k]), best * 100.0), 12.0, Font::Regular, t.ink2);
            let ow = crate::components::open_in_width(ui);
            let choices: Vec<crate::components::OpenIn> = [mark("Attention"), mark("Logit lens"), mark("Patching"), mark("Live")].into_iter().map(|v| (v, crate::workspace::Target::new().layer(l).head(h))).collect();
            crate::components::open_in_menu(ui, ctx, ui.at(side, side.w - ow, ow, y - 2.0, 22.0), None, modeldive_ui::id("heads-open-in"), &choices);
            y += 34.0;
        }
        // Each kind is a card: what such a head does, drawn, and its four strongest heads as dials.
        let now = ui.input.time;
        if self.born <= 0.0 {
            self.born = now;
        }
        let shown = if now <= 0.0 { 1.0 } else { let k = ((now - self.born) / 0.9).clamp(0.0, 1.0) as f32; 1.0 - (1.0 - k) * (1.0 - k) };
        if shown < 1.0 {
            ui.state.animating = true;
        }
        let gap = 8.0;
        let card_h = ((side.bottom() - y - gap * 3.0) / 4.0).clamp(76.0, 190.0);
        let top = y;
        let (mut pick, layers, heads) = (None, sc.layers, sc.heads);
        ui.scroll(modeldive_ui::id("heads-kinds"), Rect::new(side.x, top, side.w, (side.bottom() - top).max(60.0)), |ui, sa| {
            let side = Rect::new(sa.x, sa.y, sa.w - if card_h * 4.0 + gap * 3.0 > sa.h { 10.0 } else { 0.0 }, sa.h);
            let mut y = sa.y;
            let chosen_kind = chosen.filter(|(l, h)| *l < layers && *h < heads).map(|(l, h)| sc.s[l * sc.heads + h].iter().enumerate().fold((0, 0f32), |acc, (i, &x)| if x > acc.1 { (i, x) } else { acc }).0);
            for (k, title) in STRONGEST.iter().enumerate() {
                let card = Rect::new(side.x, y, side.w, card_h);
                let live = ui.hover(card) || chosen_kind == Some(k);
                ui.canvas.fill_round_rect(card, 10.0, if chosen_kind == Some(k) { t.surface.mix(colors[k], 0.08) } else { t.surface });
                ui.canvas.stroke_round_rect(card, 10.0, 1.0, if live { colors[k].with_alpha(0.7) } else { t.border.with_alpha(0.6) });
                if ui.hover(card) {
                    ui.state.animating = true;
                }
                let sign_w = 104.0f32.min(card.w * 0.36);
                let lead = ui.at(card, 10.0, sign_w.min(78.0), card.y + 8.0, (card_h - 34.0).clamp(22.0, 70.0));
                kind_sign(ui, lead, k, if ui.hover(card) { now as f32 } else { 0.35 }, colors[k]);
                let name = ui.at(card, 10.0, sign_w + 6.0, lead.bottom() + 2.0, 18.0);
                ui.label(name, &tr(KINDS[k]), 11.5, Font::Bold, t.ink);
                ui.tooltip(Rect::new(lead.x, lead.y, sign_w, card_h - 16.0), tr(title));
                let mut order: Vec<usize> = (0..sc.s.len()).filter(|&i| sc.has_attn.get(i / sc.heads).copied().unwrap_or(true)).collect();
                order.sort_by(|a, b| sc.s[*b][k].total_cmp(&sc.s[*a][k]));
                let dials = ui.at(card, sign_w + 22.0, card.w - sign_w - 30.0, card.y, card_h);
                let named = card_h >= 78.0;
                let radius = ((card_h - if named { 40.0 } else { 22.0 }) / 2.0).min(dials.w / 8.0 - 8.0).clamp(11.0, 30.0);
                // A narrow card shows as many of the four as stand side by side.
                let fit = ((dials.w / (radius * 2.0 + 12.0)).floor() as usize).clamp(1, 4);
                let slot = dials.w / fit as f32;
                for (n, &i) in order.iter().take(fit).enumerate() {
                    let v = sc.s[i][k];
                    let cell = ui.at(dials, n as f32 * slot, slot, card.y + 4.0, card_h - 8.0);
                    let (l, h) = (i / sc.heads, i % sc.heads);
                    let (cx, cy) = (cell.x + cell.w / 2.0, cell.y + if named { (cell.h - 16.0) / 2.0 } else { cell.h / 2.0 });
                    dial(ui, (cx, cy), radius, v, shown, colors[k], chosen == Some((l, h)));
                    if named {
                        ui.label_center(Rect::new(cell.x, cell.bottom() - 17.0, cell.w, 15.0), &format!("L{l}·H{h}"), 10.5, Font::Mono, t.ink2);
                    }
                    if ui.hover(cell) {
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                        ui.tip_here(format!("{}\n{} {:.0}%", trf("layer {}, head {}", &[&l, &h]), tr(KINDS[k]), v * 100.0));
                    }
                    if ui.clicked(cell) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cell, &format!("L{l}·H{h}"), chosen == Some((l, h))) {
                        pick = Some((l, h));
                    }
                }
                y += card_h + gap;
            }
            y - sa.y - gap
        });
        if let Some((l, h)) = pick {
            ctx.ws.layer = Some(l);
            ctx.ws.head = Some(h);
        }
    }
}
