//! What the window shows before a model is open.
use crate::lang;
use std::path::PathBuf;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::{open, Studio};

impl Studio {
    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let card = Rect::new(r.x + (r.w - 560.0).max(0.0) / 2.0, r.y + 60.0, 560.0f32.min(r.w - 40.0), (r.h - 240.0).clamp(200.0, 470.0));
        ui.card(card);
        self.welcome_assistant(ui, Rect::new(card.x, card.bottom() + 14.0, card.w, 100.0));
        let inner = card.inset(28.0);
        ui.label(Rect::new(inner.x, inner.y, inner.w, 28.0), &lang::tr("Look inside a model"), 22.0, Font::Bold, t.ink);
        let h = ui.paragraph(
            Rect::new(inner.x, inner.y + 40.0, inner.w, 80.0),
            &lang::tr("Open a model file or folder: safetensors, GGUF, PyTorch, ONNX, NumPy or MLX. ModelDive reads it in place, without loading it all into memory, and runs it with its own engine."),
            13.5,
            Font::Regular,
            t.ink2,
        );
        let by = inner.y + 52.0 + h;
        if ui.button(ui.at(inner, 0.0, 150.0, by, 34.0), &lang::tr("Open a model…"), ButtonKind::Primary) {
            modeldive_ui::request_open(true);
        }
        let hf = lang::tr("Open from Hugging Face…");
        let hw = ui.button_width(&hf) + 6.0;
        if ui.button(ui.at(inner, 164.0, hw, by, 34.0), &hf, ButtonKind::Normal) {
            self.hub.show("");
        }
        let kg = lang::tr("Open from Kaggle…");
        let kw = ui.button_width(&kg) + 6.0;
        if ui.button(ui.at(inner, 164.0 + hw + 10.0, kw, by, 34.0), &kg, ButtonKind::Normal) {
            self.kaggle.show("");
        }
        let hw = hw + kw + 10.0;
        ui.label(ui.at(inner, 0.0, inner.w, by + 40.0, 22.0), &lang::tr("or drop it on this window"), 12.5, Font::Regular, t.muted);
        // No model needed: the Architecture map's tiny examples of every file format.
        let ex = lang::tr("Explore file formats");
        let ew = ui.button_width(&ex) + 6.0;
        let up = lang::tr("What's new upstream");
        let uw = ui.button_width(&up) + 6.0;
        // Longer translations (Arabic, German…) do not fit on the button row: the two ghost
        // buttons then go to the trailing end of the next row, beside "or drop it".
        let (gx, gy) = if 164.0 + hw + 14.0 + ew + 8.0 + uw <= inner.w { (164.0 + hw + 14.0, by) } else { ((inner.w - ew - 8.0 - uw).max(0.0), by + 34.0) };
        if ui.button(ui.at(inner, gx, ew, gy, 34.0), &ex, ButtonKind::Ghost) {
            self.select("Architecture map");
        }
        // Also without a model: what is new upstream and not supported yet.
        if ui.button(ui.at(inner, gx + ew + 8.0, uw, gy, 34.0), &up, ButtonKind::Ghost) {
            self.select("Upstream");
        }
        let mut y = by + 76.0;
        if !self.ctx.recent.is_empty() {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 24.0;
            let recent = self.ctx.recent.clone();
            for p in recent.iter().take(((card.bottom() - y - 20.0) / 30.0).max(0.0) as usize) {
                let row = Rect::new(inner.x - 8.0, y, inner.w + 16.0, 28.0);
                if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let name = modeldive_core::source::display_name(std::path::Path::new(p));
                let nw = ui.text_width(&name, 13.0, Font::Medium).min(inner.w * 0.5);
                ui.label(ui.at(inner, 0.0, nw + 4.0, y, 28.0), &name, 13.0, Font::Medium, t.ink);
                ui.label(ui.at(inner, nw + 14.0, inner.w - nw - 14.0, y, 28.0), p, 12.0, Font::Regular, t.muted);
                if ui.clicked(row) {
                    self.ctx.opening = Some(open(PathBuf::from(p)));
                }
                y += 30.0;
            }
        }
    }

    /// The assistant's card under the welcome: what it does, and a button to open it.
    fn welcome_assistant(&mut self, ui: &mut Ui, card: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(card, 12.0, t.series.with_alpha(if t.dark { 0.16 } else { 0.08 }));
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.series.with_alpha(0.35));
        let inner = card.pad(22.0, 16.0, 22.0, 14.0);
        let label = lang::tr("Ask AI");
        let bw = ui.text_width(&format!("✦ {label}"), 13.0, Font::Medium) + 30.0;
        ui.label(ui.at(inner, 0.0, inner.w - bw - 12.0, inner.y, 22.0), &lang::tr("An assistant that can drive the app"), 15.0, Font::Bold, t.ink);
        // Mirrored with the button (ui.at): in a right-to-left language the button sits on the left.
        let pr = ui.at(inner, 0.0, inner.w - bw - 12.0, inner.y + 28.0, 60.0);
        ui.paragraph(pr, &lang::tr("Ask it to explain what you see, run views for you, compare models or benchmark them. Bring an API key or use the open model."), 12.5, Font::Regular, t.ink2);
        let look = self.assistant_look(ui.input.time);
        let b = ui.at(inner, inner.w - bw, bw, inner.y + 18.0, 32.0);
        if super::ask::ask_button(ui, b, look, &label, &super::ask::ask_tip(look)) {
            self.ctx.settings.assistant_open = true;
        }
    }
}
