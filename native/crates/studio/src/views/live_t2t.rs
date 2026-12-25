//! The Live view's text-to-text style (encoder–decoder models): the encoder reads the whole
//! source at once, the decoder writes token by token, cross-attention beams show what each
//! written token reads, and a real beam search runs beside it. The pictures are the Tutorial's
//! translation stages (`tutorial_seq_draw`), measured on the open model and the user's text.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::seq2seq::Seq2Seq;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::tutorial_data::Measured;
use super::tutorial_seq_draw as draw;
use super::{error, working};
use crate::components::prompt_box;
use crate::glossary::{c, BG, INK, MUTED, PANEL};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::workspace::PromptSync;
use super::eqflow::{families4, Event, Knob, Opts};
use crate::Ctx;

#[derive(Default)]
pub struct LiveT2t {
    pub text: String,
    job: Option<Job<Arc<Measured>>>,
    sync: PromptSync,
    /// When the shown run finished (the animation's clock).
    shown: Option<Instant>,
}

/// A first sentence for the model: its first task prefix (T5) before a short English sentence.
fn starter(m: &Seq2Seq) -> String {
    let sentence = "The house is wonderful and the garden is full of flowers.";
    let prefix = m.prefixes.iter().find(|(t, _)| t.contains("translation")).or(m.prefixes.first()).map(|(_, p)| p.as_str()).unwrap_or("");
    format!("{prefix}{sentence}")
}

impl LiveT2t {
    pub fn context(&self) -> String {
        let mut s = format!("Live view, text-to-text style, on \"{}\". ", self.text);
        if let Some(Some(Ok(m))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            if let Some(seq) = &m.seq {
                s.push_str(&format!("Greedy output \"{}\"; beam search (4) \"{}\"; {} source pieces, {} written tokens; cross-attention drawn from decoder layer {}.", seq.answer, seq.beam_answer, m.tokens.len(), seq.output.len(), seq.cross_layer));
            }
        }
        s
    }

    pub fn run(&mut self, prompt: Option<&str>) {
        if let Some(p) = prompt {
            self.text = p.to_string();
        }
        self.job = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Seq2Seq>) {
        if self.text.is_empty() {
            self.text = starter(&model);
        }
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (bar, stage) = r.take_top(46.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        if prompt_box(ui, Rect::new(bar.x, bar.y, bar.w, 34.0), ("live-t2t", &tr("Write")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() {
            let text = self.text.clone();
            let m = model.clone();
            self.shown = None;
            self.job = Some(Job::spawn_model(move |p| super::tutorial_seq::measure_translation_of(&m, &text, p).map(Arc::new)).named(&tr("Text to text")));
        }
        ui.canvas.fill_round_rect(stage, 10.0, c(BG));
        let Some(job) = self.job.as_mut() else { return };
        let m = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, stage, &msg, k);
            }
            Some(Err(e)) => return error(ui, stage, &e.clone()),
            Some(Ok(m)) => m.clone(),
        };
        let Some(seq) = m.seq.as_ref() else { return };
        if ctx.settings.equations {
            let layers = model.decoder_layers().max(1);
            let layer = ctx.eq.picks[0].min(layers - 1);
            let head = ctx.eq.picks[2].min(model.heads.max(1) - 1);
            let n = seq.output.len();
            let tok = ctx.eq.picks[1].min(n.saturating_sub(1));
            let count = |n: usize| (1..=n).map(|k| k.to_string()).collect::<Vec<_>>();
            let knobs = vec![Knob { name: tr("token"), options: seq.output.iter().map(|t| t.text.clone()).collect(), value: tok }, Knob { name: tr("layer"), options: count(layers), value: layer }, Knob { name: tr("head"), options: count(model.heads), value: head }];
            let o = Opts { view: "Live", knobs, status: trf("written token {} of {}", &[&(tok + 1), &n]), live: false, action: "equations" };
            let key = format!("{:p}:{tok}:{layer}:{head}", Arc::as_ptr(&m));
            let ev = ctx.eq.show(ui, stage.inset(12.0), "translator", key, &o, || {
                let (s, m) = (model.clone(), m.clone());
                Box::new(move || {
                    let Some(seq) = m.seq.as_ref().filter(|q| !q.output.is_empty()) else { return Err(tr("The model wrote no answer")) };
                    let src: Vec<u32> = m.tokens.iter().map(|t| t.1).collect();
                    let mut read = vec![s.decoder_start];
                    read.extend(seq.output[..tok].iter().map(|t| t.id));
                    let g = s.glance(&src, &read, layer, head).map_err(|e| e.to_string())?;
                    let wrote = seq.output[tok].id as usize;
                    let (keep, rest) = families4::best(&g.logits, 8, Some(wrote));
                    let words = keep.into_iter().map(|id| {
                        let (row, bias) = s.word(id as u32);
                        families4::Word { id, text: crate::util::visible(s.token(id as u32)), row, bias }
                    });
                    Ok(families4::decoder(&g, m.tokens.iter().map(|t| t.0.clone()).collect(), false, layer, head, words.collect(), rest, Some(wrote)))
                })
            });
            for Event::Knob(i, v) in ev {
                ctx.eq.picks[[1, 0, 2][i.min(2)]] = v;
            }
            return;
        }
        // The scene clock: MODELDIVE_T freezes it (snapshots); otherwise it runs from the result.
        let start = *self.shown.get_or_insert_with(Instant::now);
        let t = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or_else(|| start.elapsed().as_secs_f32());
        let written = seq.output.len() as f32;
        let end = 1.6 + written * 0.35 + 1.0;
        if t < end.max(3.5 + seq.beams.len() as f32 * 0.5) {
            ui.state.animating = true;
        }
        let inner = stage.inset(14.0);
        let (top, bottom) = inner.take_top(inner.h * 0.55);
        // Headline: what is happening now.
        let phase = if t < 1.2 {
            tr("The encoder reads every source piece at once")
        } else if t < end - 1.0 {
            trf("The decoder writes token {} of {}", &[&(((t - 1.6) / 0.35).max(0.0) as usize + 1).min(seq.output.len()), &seq.output.len()])
        } else {
            tr("Done: the decoder wrote its last token")
        };
        ui.label(Rect::new(top.x, top.y, top.w, 18.0), &phase, 13.0, Font::Medium, c(INK));
        draw::encdec(ui, top.pad(0.0, 20.0, 0.0, 0.0), t, &m, seq);
        let (left, right) = bottom.pad(0.0, 10.0, 0.0, 0.0).take_left(bottom.w * 0.55);
        ui.canvas.fill_round_rect(left, 8.0, c(PANEL));
        ui.canvas.fill_round_rect(right.pad(10.0, 0.0, 0.0, 0.0), 8.0, c(PANEL));
        ui.label(Rect::new(left.x + 10.0, left.y + 4.0, left.w - 20.0, 16.0), &tr("CROSS-ATTENTION · each written token over the source"), 9.5, Font::Bold, c(MUTED));
        draw::cross(ui, left.inset(10.0).pad(0.0, 16.0, 0.0, 0.0), (t - 1.6).max(0.0), seq);
        let rr = right.pad(20.0, 0.0, 0.0, 0.0);
        ui.label(Rect::new(rr.x, rr.y + 4.0, rr.w - 10.0, 16.0), &tr("BEAMS · four beams searched on the same text"), 9.5, Font::Bold, c(MUTED));
        draw::beam(ui, rr.inset(10.0).pad(0.0, 16.0, 0.0, 0.0), (t - 1.6).max(0.0), seq);
    }
}
