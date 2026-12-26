//! "Find my level": three questions for each level of the road, from the lessons themselves. Two
//! right answers open the next level; otherwise that is where to begin.

use super::lessons::LEVELS;
use super::player::{answer_cards, stage_button};
use super::practice::stage_words;
use super::stage::{c, BG, INK, MUTED, TEAL};
use super::find;
use crate::lang::{tr, tr_dyn, trf};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

/// The lessons whose question is asked, level by level. The last level and the maths need no
/// question: who passes all of these begins there.
pub const ASKED: [[&str; 3]; 7] = [
    ["learning", "splits", "neighbours"],
    ["py-list", "py-if", "py-function"],
    ["leakage", "imbalance", "precision"],
    ["descent", "learning-rate", "filters"],
    ["recommend", "graph-ai", "explore"],
    ["tokens", "kv-cache", "rag"],
    ["code-shapes", "lora", "ablation"],
];

#[derive(Default)]
pub struct Exam {
    level: usize,
    at: usize,
    right: usize,
    picked: Option<usize>,
    pub place: Option<usize>,
}

pub enum Said {
    Nothing,
    Close,
    StartAt(usize),
}

impl Exam {
    /// The answer to the question shown is in: on to the next, the next level or the result.
    pub fn answer(&mut self, right: bool) {
        self.right += usize::from(right);
        self.at += 1;
        self.picked = None;
        if self.right == 2 {
            (self.level, self.at, self.right) = (self.level + 1, 0, 0);
            if self.level == ASKED.len() {
                self.place = Some(self.level);
            }
        } else if self.at == 3 || self.at - self.right == 2 {
            self.place = Some(self.level);
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, r: Rect) -> Said {
        let _digits = crate::lang::PlainDigits::hold();
        ui.canvas.fill_round_rect(r, 12.0, c(BG));
        let body = r.pad(18.0, 14.0, 18.0, 14.0);
        let w = body.w.min(640.0);
        let x = body.x + (body.w - w) / 2.0;
        let foot = Rect::new(x, body.bottom() - 34.0, w, 32.0);
        let close = tr("Close");
        let cw = ui.text_width(&close, 12.5, Font::Medium) + 30.0;
        if stage_button(ui, ui.at(foot, 0.0, cw, foot.y, 32.0), &close, false) {
            return Said::Close;
        }
        if let Some(p) = self.place {
            let y = body.y + (body.h - 170.0).max(0.0) / 2.0;
            ui.label_center(Rect::new(x, y, w, 22.0), &tr("Begin here:"), 14.5, Font::Regular, c(MUTED));
            let name = format!("{} · {}", p + 1, tr_dyn(LEVELS[p].0));
            ui.label_center(Rect::new(x, y + 28.0, w, 38.0), &name, 24.0, Font::Bold, c(TEAL));
            stage_words(ui, x, y + 76.0, w, &tr("Earlier levels stay open: go back whenever a word is new to you."), 14.5, INK);
            let label = tr("Start");
            let bw = (ui.text_width(&label, 12.5, Font::Medium) + 40.0).max(130.0);
            if stage_button(ui, ui.at(foot, w - bw, bw, foot.y, 32.0), &label, true) {
                return Said::StartAt(p);
            }
            return Said::Nothing;
        }
        let Some(q) = find(ASKED[self.level][self.at]).and_then(|l| l.quiz.as_ref()) else {
            self.answer(true);
            return Said::Nothing;
        };
        for i in 0..ASKED.len() {
            let dw = (w - 4.0 * 4.0) / 5.0;
            let b = ui.at(Rect::new(x, body.y, w, 5.0), i as f32 * (dw + 4.0), dw, body.y, 5.0);
            ui.canvas.fill_round_rect(b, 2.5, c(if i < self.level { TEAL } else { INK }).with_alpha(if i < self.level { 0.8 } else if i == self.level { 0.5 } else { 0.14 }));
        }
        ui.label_center(Rect::new(x, body.y + 12.0, w, 20.0), &trf("Level {}: {}", &[&(self.level + 1), &tr_dyn(LEVELS[self.level].0)]), 12.5, Font::Medium, c(MUTED));
        let small = body.h < 380.0;
        let size = if small { 16.0 } else { 19.0 };
        let mut y = body.y + if small { 38.0 } else { 58.0 };
        for l in ui.text.wrap(&tr_dyn(q.ask), w, size, Font::Bold, ui.canvas.scale) {
            ui.label_center(Rect::new(x, y, w, size * 1.5), &l, size, Font::Bold, c(INK));
            y += size * 1.5;
        }
        let texts: Vec<(String, String)> = q.answers.iter().map(|a| (tr_dyn(a.0), tr_dyn(a.1))).collect();
        let first = self.picked;
        answer_cards(ui, x, y + 14.0, w, &texts, q.right, if small { 7.0 } else { 11.0 }, &mut self.picked);
        // The first pick counts.
        self.picked = first.or(self.picked);
        let label = if self.picked.is_some() { tr("Continue") } else { tr("I don't know") };
        let bw = (ui.text_width(&label, 12.5, Font::Medium) + 34.0).max(110.0);
        let b = ui.at(foot, w - bw, bw, foot.y, 32.0);
        if stage_button(ui, b, &label, self.picked.is_some()) {
            self.answer(self.picked == Some(q.right));
        }
        Said::Nothing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_right_answers_open_the_next_level() {
        let run = |a: &[bool]| {
            let mut e = Exam::default();
            for r in a {
                assert!(e.place.is_none());
                e.answer(*r);
            }
            e.place
        };
        assert_eq!(run(&[false, false]), Some(0));
        assert_eq!(run(&[true, true, false, true, false]), Some(1));
        assert_eq!(run(&[true; 14]), Some(7));
        assert_eq!(run(&[true, false, true]), None);
        for (i, level) in ASKED.iter().enumerate() {
            for id in level {
                let l = find(id).unwrap_or_else(|| panic!("no lesson {id}"));
                assert!(l.quiz.is_some() && super::super::lessons::level_of(l.chapter) == i, "{id}");
            }
        }
    }
}
