//! The bar along the bottom: what is running, memory, threads, the assistant toggle.
use crate::lang::{self, tr, trf};

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

use crate::{jobs, util, EngineState, Studio};

impl Studio {
    /// The bar along the bottom: what is running now, and memory.
    pub(crate) fn statusbar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.chrome);
        ui.canvas.fill_rect(Rect::new(r.x, r.y, r.w, 1.0), t.border);
        let inner = r.pad(12.0, 0.0, 12.0, 0.0);
        // The monospace face has no Arabic or Hebrew letters; use the regular one there.
        let mono = if ui.state.rtl { Font::Regular } else { Font::Mono };
        // Laid out left to right, then mirrored for right-to-left languages.
        let rtl = ui.state.rtl;
        let flip = move |a: Rect| if rtl { Rect::new(r.x + r.right() - a.right(), a.y, a.w, a.h) } else { a };
        // Right side: memory, history, remote bytes, threads (quiet status strip — Ask AI lives in the top bar).
        let mut right = inner.right();
        if let Some(used) = modeldive_ui::sys::memory_in_use() {
            let total = modeldive_ui::sys::memory_installed().unwrap_or(0);
            let s = if total > 0 { trf("RAM {} of {}", &[&util::mem_bytes(used as f64), &util::mem_bytes(total as f64)]) } else { format!("RAM {}", util::mem_bytes(used as f64)) };
            let w = ui.text_width(&s, 11.5, mono) + 4.0;
            let k = if total > 0 { used as f32 / total as f32 } else { 0.0 };
            let col = if k > 0.8 { t.critical } else if k > 0.6 { t.warning } else { t.ink2 };
            ui.label(flip(Rect::new(right - w, r.y, w, r.h)), &s, 11.5, mono, col);
            ui.tooltip(flip(Rect::new(right - w, r.y, w, r.h)), tr("Memory ModelDive is using now (weights are read from disk as needed, so this stays well below the file size)"));
            right -= w + 14.0;
        }
        // The results history.
        let hist = tr("History");
        let hw = ui.text_width(&hist, 11.5, Font::Regular) + 16.0;
        let hr = flip(Rect::new(right - hw, r.y + 3.0, hw, r.h - 6.0));
        if ui.hover(hr) || self.results.open {
            ui.canvas.fill_round_rect(hr, 5.0, t.wash);
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        ui.label_center(hr, &hist, 11.5, Font::Regular, if self.results.open { t.series_strong } else { t.ink2 });
        ui.tooltip(hr, tr("Every stored run, to compare two of the same kind"));
        if ui.clicked(hr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hr, &hist, self.results.open) {
            self.results.toggle();
            if self.results.open {
                self.jobs_open = false;
            }
        }
        right -= hw + 14.0;
        // A model on Hugging Face: how much of it has been read, and the fetch running now.
        if let Some(rm) = self.ctx.model.as_ref().and_then(|m| m.remote.as_ref()) {
            let s = match modeldive_core::remote::in_flight() {
                Some((file, got, want)) => {
                    ui.state.animating = true;
                    trf("Fetching {} · {} of {}", &[&file, &util::bytes(got as f64), &util::bytes(want as f64)])
                }
                None => format!("Hugging Face · {}", rm.read_line()),
            };
            let w = (ui.text_width(&s, 11.5, Font::Regular) + 4.0).min(360.0);
            let a = flip(Rect::new(right - w, r.y, w, r.h));
            ui.label(a, &s, 11.5, Font::Regular, t.series_strong);
            ui.tooltip(a, tr("Bytes fetched from Hugging Face so far, out of the model's weights; the rest stays on the server until a view needs it"));
            right -= w + 14.0;
        }
        let threads = std::env::var("MODELDIVE_THREADS").ok().unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get().to_string()).unwrap_or_default());
        let s = lang::trf("{} threads", &[&threads]);
        let w = ui.text_width(&s, 11.5, mono) + 4.0;
        ui.label(flip(Rect::new(right - w, r.y, w, r.h)), &s, 11.5, mono, t.muted);
        right -= w + 14.0;
        // The view showing is recording a run (6p): a chip that opens it in Recordings.
        if let Some(live) = crate::recordings::live_for(self.current()) {
            let label = trf("● Recording · {} frames", &[&live.frames.len().to_string()]);
            let w = ui.text_width(&label, 11.0, Font::Medium) + 18.0;
            let a = flip(Rect::new(right - w, r.y + 3.0, w, r.h - 6.0));
            let src = self.current();
            crate::components::recorder::chip(ui, &mut self.ctx, a, src);
            right -= w + 14.0;
        }
        // Failed jobs: lay out on the right before the left side so it never overlaps status text
        // or double-toggles `jobs_open` with the running-jobs click area.
        let failed = jobs::failures();
        if !failed.is_empty() {
            let s = lang::trf("⚠ {} failed", &[&failed.len()]);
            let w = ui.text_width(&s, 11.5, Font::Medium) + 10.0;
            let a = flip(Rect::new((right - w).max(inner.x), r.y, w.min((right - inner.x).max(0.0)), r.h));
            ui.label(a, &s, 11.5, Font::Medium, t.critical);
            ui.tooltip(a, tr("Jobs that failed: click to see why"));
            if ui.hover(a) {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if ui.clicked(a) | ui.a11y_control(modeldive_ui::a11y::Role::Button, a, &s, self.jobs_open) {
                self.jobs_open = !self.jobs_open;
                if self.jobs_open {
                    self.results.open = false;
                }
            }
            JOBS_FAILED_RECT.with(|c| c.set(Some(a)));
            right -= w + 14.0;
        }
        // Left side: activities.
        let list = jobs::active();
        let mut x = inner.x;
        if list.is_empty() {
            let state = match self.ctx.model.as_mut().map(|m| m.status_state()) {
                Some(EngineState::Ready) => lang::tr("● Ready"),
                Some(EngineState::Failed(e)) => lang::trf("Engine failed: {}", &[&e]),
                Some(_) => lang::tr("Model open · the engine loads when a view needs it"),
                None => lang::tr("No model open"),
            };
            ui.label(flip(Rect::new(x, r.y, (right - x).max(0.0), r.h)), &state, 11.5, Font::Regular, t.muted);
        } else {
            for a in list.iter().rev().take(3) {
                let label = if a.label.is_empty() { tr("Working") } else { a.label.clone() };
                let text = if a.message.is_empty() { format!("{label} · {:.1}s", a.seconds) } else { format!("{label} — {} · {:.1}s", a.message, a.seconds) };
                let room = (right - x - 30.0).max(0.0);
                let w = (ui.text_width(&text, 11.5, Font::Regular) + 4.0).min(room);
                if w < 40.0 {
                    break;
                }
                ui.spinner(if rtl { r.x + r.right() - x - 7.0 } else { x + 7.0 }, r.y + r.h / 2.0, 5.0);
                ui.label(flip(Rect::new(x + 18.0, r.y, w, r.h)), &text, 11.5, Font::Regular, t.ink2);
                if a.fraction > 0.0 && a.fraction < 1.0 {
                    ui.progress(flip(Rect::new(x + 18.0, r.bottom() - 4.0, w.min(160.0), 2.0)), a.fraction);
                }
                x += w + 34.0;
            }
            ui.state.animating = true;
            // Clicking the activities opens the list of every job, each with Cancel.
            let area = flip(Rect::new(inner.x, r.y, (x - inner.x).min((right - inner.x).max(0.0)).max(0.0), r.h));
            ui.tooltip(area, tr("Click for every running job"));
            if area.w > 0.0 && (ui.clicked(area) | ui.a11y_control(modeldive_ui::a11y::Role::Button, area, &tr("Click for every running job"), self.jobs_open)) {
                self.jobs_open = !self.jobs_open;
                if self.jobs_open {
                    self.results.open = false;
                }
            }
        }
        if list.is_empty() && failed.is_empty() {
            self.jobs_open = false;
        }
    }

    /// Popovers anchored to the status bar — drawn over the assistant and views so nothing covers them.
    pub(crate) fn status_popovers(&mut self, ui: &mut Ui, bar: Rect, allow_escape: bool) {
        if self.jobs_open {
            let list = jobs::active();
            let failed = jobs::failures();
            if list.is_empty() && failed.is_empty() {
                self.jobs_open = false;
            } else {
                self.jobs_popover(ui, bar, &list, &failed, allow_escape);
            }
        }
        if self.results.open {
            self.history_popover(ui, bar, allow_escape);
        }
    }

    /// Every running job, its progress and a Cancel button, above the status bar.
    fn jobs_popover(&mut self, ui: &mut Ui, bar: Rect, list: &[jobs::Activity], failed: &[jobs::Failure], allow_escape: bool) {
        let t = ui.theme.clone();
        let w = 460.0f32.min(bar.w - 24.0);
        let fail_h = if failed.is_empty() { 0.0 } else { 26.0 + failed.len() as f32 * 76.0 };
        let max_h = (bar.y - 80.0).max(120.0);
        let h = (40.0 + list.len() as f32 * 46.0 + fail_h).min(max_h);
        let card = ui.at(bar, 12.0, w, bar.y - h - 6.0, h);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h), 10.0, Color::rgba(0, 0, 0, 0.18));
        ui.canvas.fill_round_rect(card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
        let inner = card.pad(14.0, 10.0, 14.0, 8.0);
        ui.label(ui.at(inner, 0.0, inner.w, inner.y, 20.0), &tr("Running jobs"), 13.0, Font::Bold, t.ink);
        let view = self.current();
        let mut close_jobs = false;
        let scroll_r = Rect::new(inner.x, inner.y + 26.0, inner.w, (inner.h - 26.0).max(40.0));
        ui.scroll(modeldive_ui::id("jobs-popover-scroll"), scroll_r, |ui, area| {
            let mut y = area.y;
            let aw_full = (area.w - 6.0).max(80.0);
            let row_area = Rect::new(area.x, area.y, aw_full, area.h);
            for a in list {
                let label = if a.label.is_empty() { tr("Working") } else { a.label.clone() };
                let cancel = tr("Cancel");
                let cw = ui.button_width(&cancel).max(70.0);
                ui.label(ui.at(row_area, 0.0, aw_full - cw - 10.0, y, 18.0), &format!("{label} · {:.1}s", a.seconds), 12.5, Font::Medium, t.ink);
                ui.label(ui.at(row_area, 0.0, aw_full - cw - 10.0, y + 18.0, 16.0), &a.message, 11.5, Font::Regular, t.ink2);
                if a.fraction > 0.0 {
                    ui.progress(ui.at(row_area, 0.0, aw_full - cw - 10.0, y + 38.0, 3.0), a.fraction.min(1.0));
                }
                if ui.button(ui.at(row_area, aw_full - cw, cw, y + 4.0, 26.0), &cancel, modeldive_ui::ButtonKind::Normal) {
                    jobs::cancel(a.id);
                }
                y += 46.0;
            }
            if !failed.is_empty() {
                ui.label(ui.at(row_area, 0.0, aw_full, y, 20.0), &tr("Failed"), 12.0, Font::Bold, t.critical);
                y += 24.0;
                for (i, f) in failed.iter().enumerate().rev() {
                    let label = if f.label.is_empty() { tr("Working") } else { f.label.clone() };
                    ui.label(ui.at(row_area, 0.0, aw_full, y, 18.0), &format!("{label} · {:.1}s", f.seconds), 12.5, Font::Medium, t.ink);
                    ui.label(ui.at(row_area, 0.0, aw_full, y + 18.0, 16.0), &f.error, 11.5, Font::Regular, t.ink2);
                    let aw = crate::components::ask::why_width(ui).min(aw_full * 0.7);
                    let b = ui.at(row_area, 0.0, aw, y + 38.0, 26.0);
                    if i + 1 == failed.len() {
                        JOBS_ASK_RECT.with(|c| c.set(Some(b)));
                    }
                    let what = format!("job: {label}\nview: {view}\nlast step: {}\nran for {:.1} s", f.doing, f.seconds);
                    if crate::components::ask::why_failed(ui, b, &f.error, &what) {
                        close_jobs = true;
                    }
                    let dismiss = tr("Dismiss");
                    let dw = ui.button_width(&dismiss).max(70.0);
                    if ui.button(ui.at(row_area, aw + 8.0, dw, y + 38.0, 26.0), &dismiss, modeldive_ui::ButtonKind::Normal) {
                        jobs::dismiss_failure(i);
                    }
                    y += 76.0;
                }
            }
            y - area.y + 4.0
        });
        if close_jobs || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) || (ui.input.pressed && !ui.hover(card) && !ui.hover(bar)) {
            self.jobs_open = false;
        }
    }

}

thread_local! {
    static JOBS_FAILED_RECT: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static JOBS_ASK_RECT: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
}

/// Where the "N failed" label and the newest failure's "Ask why this failed" were drawn
/// (scripted flows click them).
pub fn failure_rects() -> (Option<Rect>, Option<Rect>) {
    (JOBS_FAILED_RECT.with(|c| c.get()), JOBS_ASK_RECT.with(|c| c.get()))
}
