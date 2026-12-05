//! The bar along the top: the app's name, the open model and its engine, Open….
use crate::lang;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::{util, EngineState, Studio};

impl Studio {
    pub(crate) fn topbar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.surface);
        ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 1.0, r.w, 1.0), t.border);
        // Room for the macOS window traffic lights when windowed (unified toolbar ends at x=79);
        // normal margin in Full Screen and on Windows/Linux.
        let left_pad = if cfg!(target_os = "macos") && !ui.state.fullscreen { 92.0 } else { 14.0 };
        let inner = r.pad(left_pad, 0.0, 14.0, 0.0);
        let (left, rest) = ui.lead(inner, 152.0);
        let brand = ui.at(left, 0.0, 128.0, left.y + 8.0, left.h - 16.0);
        if ui.hover(brand) {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        // Crisp 24×24 ModelDive app icon beside the brand name (cached by pixel size).
        let icon_sz = 24.0;
        let px = (icon_sz * ui.canvas.scale).round() as usize;
        TOPBAR_ICON.with(|c| {
            let mut b = c.borrow_mut();
            if b.as_ref().map(|i| i.1) != Some(px) {
                *b = Some((crate::icon::render(px).px, px));
            }
            if let Some((img, n)) = b.as_ref() {
                let ir = ui.at(left, 0.0, icon_sz, left.y + (left.h - icon_sz) / 2.0, icon_sz);
                ui.canvas.draw_image(img, *n, *n, ir, true);
            }
        });
        ui.label(ui.at(left, icon_sz + 8.0, left.w - icon_sz - 8.0, left.y, left.h), "ModelDive", 15.0, Font::Bold, t.ink);
        if ui.clicked(brand) {
            self.go_home();
        }
        let open_label = lang::tr("Open…");
        let open_w = (ui.text_width(&open_label, 13.0, Font::Medium) + 28.0).max(96.0);
        let (open_r, rest) = ui.trail(rest, open_w);
        let open_btn = Rect::new(open_r.x, r.y + (r.h - 30.0) / 2.0, open_w, 30.0);
        TOPBAR_OPEN.with(|c| c.set(Some(open_btn)));
        if ui.button(open_btn, &open_label, ButtonKind::Primary) || (!self.modal_open() && ui.input.command_key('o')) {
            modeldive_ui::request_open(true);
        }
        // "Ask AI" beside Open, showing the assistant's state.
        let look = self.assistant_look(ui.input.time);
        let ask = lang::tr("Ask AI");
        let ask_w = ui.text_width(&format!("✦ {ask}"), 13.0, Font::Medium) + 30.0;
        let (ask_r, rest) = ui.trail(rest, ask_w + 8.0);
        let ask_r = Rect::new(if ui.state.rtl { ask_r.x + 8.0 } else { ask_r.x }, r.y + (r.h - 30.0) / 2.0, ask_w, 30.0);
        TOPBAR_ASK.with(|c| c.set(Some(ask_r)));
        if super::ask::ask_button(ui, ask_r, look, &ask, &super::ask::ask_tip(look)) {
            self.toggle_assistant();
        }
        // Subtle "Tour" pill and "Import / Export" pill beside Ask AI on roomy windows.
        let mut exclude = vec![brand, ask_r, open_btn];
        let rest = if r.w >= 760.0 {
            let tour_lbl = format!("▶ {}", lang::tr("Tour"));
            let tour_w = ui.text_width(&tour_lbl, 12.5, Font::Medium) + 22.0;
            let (tr_slot, rest2) = ui.trail(rest, tour_w + 8.0);
            let tour_r = Rect::new(if ui.state.rtl { tr_slot.x + 8.0 } else { tr_slot.x }, r.y + (r.h - 28.0) / 2.0, tour_w, 28.0);
            let hover = ui.hover(tour_r);
            if hover || self.tour.open {
                ui.canvas.fill_round_rect(tour_r, 7.0, if self.tour.open { t.series.with_alpha(0.18) } else { t.wash });
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.canvas.stroke_round_rect(tour_r, 7.0, 1.0, if hover || self.tour.open { t.series.with_alpha(0.45) } else { t.border });
            ui.label_center(tour_r, &tour_lbl, 12.5, Font::Medium, if hover || self.tour.open { t.series_strong } else { t.ink2 });
            let tip = lang::tr("Take the interactive app tour");
            ui.tooltip(tour_r, tip.clone());
            if ui.clicked(tour_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, tour_r, &tip, self.tour.open) {
                self.open_tour(0);
            }
            exclude.push(tour_r);

            // Compact "Import / Export" pill (shows full label on wide windows, crisp ⇅ on narrower ones).
            let port_lbl = if r.w >= 960.0 {
                format!("⇅ {}", lang::tr("Import / Export"))
            } else {
                "⇅".to_string()
            };
            let port_w = (ui.text_width(&port_lbl, 12.5, Font::Medium) + if r.w >= 960.0 { 22.0 } else { 18.0 }).max(32.0);
            let (pr_slot, rest3) = ui.trail(rest2, port_w + 8.0);
            let port_r = Rect::new(if ui.state.rtl { pr_slot.x + 8.0 } else { pr_slot.x }, r.y + (r.h - 28.0) / 2.0, port_w, 28.0);
            let phov = ui.hover(port_r);
            if phov || self.port.open {
                ui.canvas.fill_round_rect(port_r, 7.0, if self.port.open { t.series.with_alpha(0.18) } else { t.wash });
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.canvas.stroke_round_rect(port_r, 7.0, 1.0, if phov || self.port.open { t.series.with_alpha(0.45) } else { t.border });
            ui.label_center(port_r, &port_lbl, 12.5, Font::Medium, if phov || self.port.open { t.series_strong } else { t.ink2 });
            let ptip = lang::tr("Import or export workspace bundles, models, reports, notes & recipes (⇧⌘I / ⇧⌘E)");
            ui.tooltip(port_r, ptip.clone());
            if ui.clicked(port_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, port_r, &ptip, self.port.open) {
                self.port.show(super::port::Tab::Import);
            }
            exclude.push(port_r);
            rest3
        } else {
            rest
        };
        // Always keep the empty top bar acting as a native macOS titlebar (drag to move / expand
        // to full screen at the top edge, double-click to Fill) so WindowServer never drops the
        // CGS drag region while centered modals are open.
        if !ui.state.fullscreen {
            ui.set_titlebar(r, &exclude);
        }
        let mid = rest.pad(0.0, 0.0, 12.0, 0.0);
        if let Some(job) = self.ctx.opening.as_mut() {
            let (k, m) = job.progress.get();
            let sr = ui.at(mid, 0.0, 20.0, mid.y, mid.h);
            ui.spinner(sr.x + 10.0, sr.y + sr.h / 2.0, 7.0);
            ui.label(ui.at(mid, 26.0, (mid.w - 26.0).max(0.0), mid.y, mid.h), &format!("{m}…"), 13.0, Font::Regular, t.ink2);
            let _ = k;
        } else if let Some(m) = self.ctx.model.as_mut() {
            let name = m.name();
            let w = ui.text_width(&name, 14.0, Font::Medium);
            ui.label(Rect::new(mid.x, mid.y, mid.w, mid.h), &name, 14.0, Font::Medium, t.ink);
            let rtl = ui.state.rtl;
            let mut x = if rtl { mid.right() - w - 12.0 } else { mid.x + w + 12.0 };
            let params = m.summary.get("params").and_then(Json::as_f64).unwrap_or(0.0);
            let fmt = m.summary.get("format").and_then(Json::as_str).unwrap_or("").to_string();
            let label = chip_label(m.kind, m.summary.at(&["kind", "label"]).and_then(Json::as_str).unwrap_or(""), m.family.family).to_string();
            // Screen readers: the model name and its chips as read-only text in a group.
            let group = modeldive_ui::id("topbar.model");
            let mut gn = modeldive_ui::a11y::Node::new(group, modeldive_ui::a11y::Role::Group, &crate::lang::tr("Open model"), mid);
            gn.value = Some(name.clone());
            ui.a11y_node(gn);
            let text_node = |ui: &mut Ui, r: Rect, s: &str, k: u64| {
                let mut n = modeldive_ui::a11y::Node::new(group ^ (k + 1).rotate_left(17), modeldive_ui::a11y::Role::StaticText, s, r);
                n.parent = Some(group);
                ui.a11y_node(n);
            };
            text_node(ui, Rect::new(if rtl { mid.right() - w } else { mid.x }, mid.y, w, mid.h), &name, 0);
            for (k, (s, c)) in [(util::count(params), t.series_strong), (lang::tr_dyn(&fmt.to_uppercase()), t.ink2), (lang::tr_dyn(&label), t.ink2)].into_iter().enumerate() {
                if s.is_empty() {
                    continue;
                }
                let by = mid.y + (mid.h - 20.0) / 2.0;
                if rtl {
                    let bw = ui.text_width(&s, 11.5, Font::Medium) + 14.0;
                    if x - bw > mid.x + 60.0 {
                        ui.badge(x - bw, by, &s, c);
                        text_node(ui, Rect::new(x - bw, by, bw, 20.0), &s, k as u64 + 1);
                        x -= bw + 6.0;
                    }
                } else if x < mid.right() - 60.0 {
                    let bw = ui.badge(x, by, &s, c);
                    text_node(ui, Rect::new(x, by, bw, 20.0), &s, k as u64 + 1);
                    x += bw + 6.0;
                }
            }
            match m.engine_state() {
                EngineState::Loading(k, msg) if (rtl && x > mid.x + 200.0) || (!rtl && x < mid.right() - 200.0) => {
                    let pr = ui.at(mid, mid.w - 180.0, 120.0, mid.y + mid.h / 2.0 - 2.0, 4.0);
                    ui.progress(pr, k);
                    ui.label_right(ui.at(mid, mid.w - 340.0, 154.0, mid.y, mid.h), &msg, 12.0, Font::Regular, t.muted);
                    ui.state.animating = true;
                }
                EngineState::Ready => {
                    let ready = lang::tr("● Engine ready");
                    let rw = ui.text_width(&ready, 12.0, Font::Regular) + 12.0;
                    let fits = if rtl { x > mid.x + rw } else { x + rw < mid.right() };
                    if fits {
                        ui.label_right(ui.at(mid, mid.w - rw, rw, mid.y, mid.h), &ready, 12.0, Font::Regular, t.good);
                    }
                }
                _ => {}
            }
        }
    }

}

thread_local! {
    static TOPBAR_ASK: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_OPEN: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_ICON: std::cell::RefCell<Option<(Vec<u32>, usize)>> = const { std::cell::RefCell::new(None) };
}

/// Where the top bar drew "Ask AI" last (scripted flows and tour spotlight).
pub fn ask_rect() -> Option<Rect> {
    TOPBAR_ASK.with(|c| c.get())
}

/// Where the top bar drew "Open…" last (tour spotlight).
pub fn open_rect() -> Option<Rect> {
    TOPBAR_OPEN.with(|c| c.get())
}

/// The model-kind chip: the registry family when it is known (it names every kind, text-to-text,
/// vision, CLIP…), else the modality guess, else the runner kind.
pub fn chip_label<'a>(kind: crate::ModelKind, guess: &'a str, family: &'static modeldive_engine::family::Family) -> &'a str {
    if family.id != "unknown" {
        family.name
    } else if !guess.is_empty() && !guess.starts_with("Unknown") {
        guess
    } else if kind != crate::ModelKind::Unknown {
        kind.title()
    } else {
        guess
    }
}

#[cfg(test)]
mod tests {
    use super::chip_label;
    use crate::ModelKind;
    use modeldive_engine::family::{self, FAMILIES};

    const KINDS: &[ModelKind] = &[ModelKind::TextGeneration, ModelKind::Translation, ModelKind::SpeechToText, ModelKind::Encoder, ModelKind::VisionEncoder, ModelKind::Unknown];

    #[test]
    fn every_family_shows_its_own_name_for_every_kind() {
        for f in FAMILIES.iter().filter(|f| f.id != "unknown") {
            for &k in KINDS {
                for guess in ["", "Language model", "Vision model", "Unknown model type"] {
                    assert_eq!(chip_label(k, guess, f), f.name, "{} / {k:?} / {guess}", f.id);
                }
            }
        }
        assert_eq!(chip_label(ModelKind::TextGeneration, "Language model", family::by_id("text2text")), family::by_id("text2text").name);
    }

    #[test]
    fn unknown_family_falls_back_to_guess_then_kind() {
        let u = family::unknown();
        for &k in KINDS.iter().filter(|k| **k != ModelKind::Unknown) {
            assert_eq!(chip_label(k, "", u), k.title());
            assert_eq!(chip_label(k, "Unknown model type", u), k.title());
            assert_eq!(chip_label(k, "Vision model", u), "Vision model");
        }
    }
}
