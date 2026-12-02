//! The per-step lane under the flow drawing of a sequence transformer: for every input step
//! (token or frame), the network's prediction at that step — its own output per position, or a
//! rerun on each prefix — as a coloured cell whose strength is the confidence, a confidence
//! trace, and the step's token above it.

use super::{c, top_of, LiveNet, Shown, BLUE, GOLD, MUTED, ORANGE, PANEL, PINK, PURPLE, TEAL, INK};
use crate::lang::{tr, trf};
use modeldive_engine::graph::{self, Network};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

/// The height the lane takes at the bottom of the stage.
pub const LANE_H: f32 = 64.0;

impl LiveNet {
    /// True when there is a per-step answer to show for this run.
    pub(super) fn has_step_lane(&self) -> bool {
        self.steps.as_ref().is_some_and(|p| p.rows.len() > 1) && matches!(self.shown, Shown::Tokens(_) | Shown::Sequence { .. })
    }

    pub(super) fn step_lane(&self, ui: &mut Ui, net: &Network, r: Rect) {
        let Some(p) = self.steps.as_ref() else { return };
        let steps = p.rows.len();
        if steps == 0 {
            return;
        }
        let label_w = 120.0;
        let lane = Rect::new(r.x + label_w, r.y + 4.0, r.w - label_w, r.h - 8.0);
        let col_w = lane.w / steps as f32;
        ui.label(Rect::new(r.x, r.y + 6.0, label_w, 14.0), &tr("PER STEP"), 9.5, Font::Bold, c(GOLD));
        let note = match p.how {
            graph::steps::StepHow::Own => tr("the network's own output per step"),
            graph::steps::StepHow::PaddedPrefix => tr("rerun on each padded prefix"),
            graph::steps::StepHow::Prefix if p.every > 1 => trf("rerun on every {}th prefix", &[&p.every]),
            _ => tr("rerun on each prefix"),
        };
        ui.paragraph(Rect::new(r.x, r.y + 20.0, label_w - 8.0, r.h - 20.0), &note, 8.0, Font::Regular, c(MUTED));
        ui.canvas.fill_round_rect(lane, 3.0, c(PANEL));
        let tokens = match &self.shown {
            Shown::Tokens(t) => Some(t),
            _ => None,
        };
        let mut pts = Vec::with_capacity(steps);
        for (t, row) in p.rows.iter().enumerate() {
            let x = lane.x + t as f32 * col_w;
            if let Some(tok) = tokens.and_then(|tk| tk.get(t)).filter(|_| col_w > 8.0) {
                let shown = if tok == " " || tok == "<space>" { "␣" } else { tok.as_str() };
                ui.label_center(Rect::new(x, lane.y + 1.0, col_w, 14.0), shown, (col_w * 0.55).clamp(7.0, 11.0), Font::Mono, c(INK).with_alpha(0.8));
            }
            let Some(&(cls, conf)) = top_of(row, 1).first() else { continue };
            let cell = Rect::new(x + 0.5, lane.y + 17.0, (col_w - 1.0).max(1.0), 12.0);
            ui.canvas.fill_rect(cell, c([GOLD, TEAL, PINK, BLUE, ORANGE, PURPLE][cls % 6]).with_alpha(0.3 + 0.6 * conf));
            pts.push((x + col_w / 2.0, lane.bottom() - 3.0 - conf * (lane.h - 34.0)));
            ui.tooltip(Rect::new(x, lane.y, col_w.max(1.0), lane.h), trf("step {}: {} ({}%)", &[&t, &LiveNet::label(net, cls), &format!("{:.1}", conf * 100.0)]));
        }
        if pts.len() >= 2 {
            ui.canvas.polyline(&pts, 1.2, c(GOLD));
        }
    }
}
