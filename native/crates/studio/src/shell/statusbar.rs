//! The bar along the bottom: live Jobs & Downloads Center, cached 1 s RAM & GPU/VRAM telemetry,
//! threads, History popover, and remote transfer status.
use std::cell::RefCell;
use std::time::{Duration, Instant};

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::lang::{self, tr, tr_s, trf};
use crate::{jobs, util, EngineState, Studio};

struct SysSnap {
    at: Instant,
    used: Option<u64>,
    total: u64,
    gpu: Option<modeldive_ui::sys::GpuInfo>,
    threads: String,
}

thread_local! {
    static SYS_CACHE: RefCell<Option<SysSnap>> = const { RefCell::new(None) };
}

fn cached_sys() -> (Option<u64>, u64, Option<modeldive_ui::sys::GpuInfo>, String) {
    SYS_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let stale = guard.as_ref().is_none_or(|s| s.at.elapsed() >= Duration::from_secs(1));
        if stale {
            let total = guard
                .as_ref()
                .map(|s| s.total)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| modeldive_ui::sys::memory_installed().unwrap_or(0));
            let threads = guard
                .as_ref()
                .map(|s| s.threads.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    std::env::var("MODELDIVE_THREADS")
                        .ok()
                        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get().to_string()).unwrap_or_default())
                });
            *guard = Some(SysSnap {
                at: Instant::now(),
                used: modeldive_ui::sys::memory_in_use(),
                total,
                gpu: modeldive_ui::sys::gpu_info(),
                threads,
            });
        }
        let s = guard.as_ref().unwrap();
        (s.used, s.total, s.gpu.clone(), s.threads.clone())
    })
}

fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 || secs > 86_400.0 * 7.0 {
        return String::new();
    }
    let s = secs.round() as u64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

impl Studio {
    /// The bar along the bottom: live Jobs & Downloads Center, GPU/VRAM, RAM, History, and status.
    pub(crate) fn statusbar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.page);
        ui.canvas.fill_rect(Rect::new(r.x, r.y, r.w, 1.0), t.border.with_alpha(0.5));
        let inner = r.pad(12.0, 0.0, 12.0, 0.0);
        let mono = if ui.state.rtl { Font::Regular } else { Font::Mono };
        let rtl = ui.state.rtl;
        let flip = move |a: Rect| if rtl { Rect::new(r.x + r.right() - a.right(), a.y, a.w, a.h) } else { a };

        let (mem_used, mem_total, gpu_opt, threads) = cached_sys();
        let advanced = self.ctx.settings.is_advanced();

        // Right side: in Simple mode, keep the bottom bar calm and quiet (only surface RAM when
        // memory is tight, and Jobs when active/downloading/failed); Advanced shows full telemetry.
        let mut right = inner.right();
        if let Some(used) = mem_used {
            let k = if mem_total > 0 { used as f32 / mem_total as f32 } else { 0.0 };
            if advanced || k > 0.65 {
                let s = if mem_total > 0 {
                    trf("RAM {} of {}", &[&util::mem_bytes(used as f64), &util::mem_bytes(mem_total as f64)])
                } else {
                    trf("RAM {}", &[&util::mem_bytes(used as f64)])
                };
                let w = ui.text_width(&s, 11.5, mono) + 4.0;
                let col = if k > 0.8 { t.critical } else if k > 0.6 { t.warning } else { t.ink2 };
                let mr = flip(Rect::new(right - w, r.y, w, r.h));
                ui.label(mr, &s, 11.5, mono, col);
                if ui.hover(mr) {
                    ui.tooltip(mr, tr("Memory ModelDive is using now (weights are read from disk as needed, so this stays well below the file size)"));
                }
                right -= w + 12.0;
            }
        }

        // Live GPU / VRAM telemetry pill on roomy windows (Advanced mode).
        if advanced && r.w >= 900.0 {
            if let Some(gpu) = &gpu_opt {
                if gpu.vram_total > 0 || !gpu.name.is_empty() {
                    let s = if gpu.vram_total > 0 {
                        match gpu.vram_used {
                            Some(u) if u > 0 => trf("GPU {} / {}", &[&util::mem_bytes(u as f64), &util::mem_bytes(gpu.vram_total as f64)]),
                            _ => trf("GPU {}", &[&util::mem_bytes(gpu.vram_total as f64)]),
                        }
                    } else {
                        trf("GPU {}", &[&gpu.name])
                    };
                    let w = ui.text_width(&s, 11.5, mono) + 4.0;
                    if right - w > inner.x + 260.0 {
                        let gr = flip(Rect::new(right - w, r.y, w, r.h));
                        ui.label(gr, &s, 11.5, mono, t.muted);
                        if ui.hover(gr) {
                            let kind = if gpu.unified { tr_s("Unified memory") } else { tr_s("Dedicated VRAM") };
                            let tip = if gpu.vram_total > 0 {
                                format!("{} · {} ({})", gpu.name, kind, util::mem_bytes(gpu.vram_total as f64))
                            } else {
                                format!("{} · {}", gpu.name, kind)
                            };
                            ui.tooltip(gr, tip);
                        }
                        right -= w + 12.0;
                    }
                }
            }
        }

        // Results history button (Advanced mode or when statusbar-anchored History is open).
        if advanced || (self.results.open && !self.results.anchor_top) {
            let hist = tr_s("History");
            let hw = ui.text_width(hist, 11.5, Font::Regular) + 16.0;
            let hr = flip(Rect::new(right - hw, r.y + 3.0, hw, r.h - 6.0));
            let hr_hov = ui.hover(hr);
            if hr_hov || self.results.open {
                ui.canvas.fill_round_rect(hr, 5.0, t.wash);
            }
            if hr_hov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.label_center(hr, hist, 11.5, Font::Regular, if self.results.open { t.series_strong } else { t.ink2 });
            if hr_hov {
                ui.tooltip(hr, tr("Every stored run, to compare two of the same kind or export a report"));
            }
            if ui.clicked(hr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hr, hist, self.results.open) {
                self.results.toggle();
                if self.results.open {
                    self.jobs_open = false;
                    self.topbar_overflow = false;
                }
            }
            right -= hw + 10.0;
        }

        // Unified Jobs & Downloads Center trigger (always shown in Advanced, or when active/open in Simple).
        let list = jobs::active();
        let failed = jobs::failures();
        let dl = modeldive_core::remote::in_flight_info();
        if advanced || dl.is_some() || !list.is_empty() || self.jobs_open {
            let jobs_lbl = if let Some(info) = &dl {
                if !info.paused {
                    if ui.state.reduced_motion {
                        ui.wake_in(0.25);
                    } else {
                        ui.state.animating = true;
                    }
                }
                if info.paused {
                    tr("Paused")
                } else if info.bps > 1024.0 {
                    format!("↓ {}/s", util::bytes(info.bps))
                } else {
                    tr("Downloading…")
                }
            } else if !list.is_empty() {
                trf("Jobs ({})", &[&list.len()])
            } else {
                tr("Jobs")
            };
            let jw = ui.text_width(&jobs_lbl, 11.5, Font::Regular) + 16.0;
            if right - jw > inner.x + 180.0 {
                let jr = flip(Rect::new(right - jw, r.y + 3.0, jw, r.h - 6.0));
                let jr_hov = ui.hover(jr);
                if jr_hov || self.jobs_open {
                    ui.canvas.fill_round_rect(jr, 5.0, t.wash);
                }
                if jr_hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let jcol = if dl.is_some() || !list.is_empty() || self.jobs_open { t.series_strong } else { t.ink2 };
                ui.label_center(jr, &jobs_lbl, 11.5, Font::Regular, jcol);
                if jr_hov {
                    ui.tooltip(jr, tr("Jobs & downloads queue: pause, resume, or cancel transfers and background tasks"));
                }
                if ui.clicked(jr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, jr, &jobs_lbl, self.jobs_open) {
                    self.jobs_open = !self.jobs_open;
                    if self.jobs_open {
                        self.results.open = false;
                        self.topbar_overflow = false;
                    }
                }
                right -= jw + 10.0;
            }
        }

        // A model on Hugging Face: how much of it has been read, or live fetch status.
        if let Some(rm) = self.ctx.model.as_ref().and_then(|m| m.remote.as_ref()) {
            let s = match &dl {
                Some(info) => {
                    if !info.paused {
                        if ui.state.reduced_motion {
                            ui.wake_in(0.25);
                        } else {
                            ui.state.animating = true;
                        }
                    }
                    if info.paused {
                        format!("{} · {} / {}", tr("Paused"), util::bytes(info.got as f64), util::bytes(info.want as f64))
                    } else {
                        trf("Fetching {} · {} of {}", &[&info.file, &util::bytes(info.got as f64), &util::bytes(info.want as f64)])
                    }
                }
                None => format!("Hugging Face · {}", rm.read_line()),
            };
            let w = (ui.text_width(&s, 11.5, Font::Regular) + 4.0).min(300.0);
            if right - w > inner.x + 160.0 {
                let a = flip(Rect::new(right - w, r.y, w, r.h));
                ui.label(a, &s, 11.5, Font::Regular, t.series_strong);
                if ui.hover(a) {
                    ui.tooltip(a, tr("Bytes fetched from Hugging Face so far, out of the model's weights; the rest stays on the server until a view needs it"));
                }
                right -= w + 12.0;
            }
        }

        // Thread count (Advanced mode on wider windows).
        if advanced && r.w >= 820.0 {
            let s = lang::trf("{} threads", &[&threads]);
            let w = ui.text_width(&s, 11.5, mono) + 4.0;
            if right - w > inner.x + 160.0 {
                ui.label(flip(Rect::new(right - w, r.y, w, r.h)), &s, 11.5, mono, t.muted);
                right -= w + 12.0;
            }
        }

        // Recording chip if live-recording this view (O(1) summary without cloning frames).
        if let Some(live) = crate::recordings::live_summary_for(self.current()) {
            let label = trf("● Recording · {} frames", &[&live.frames.to_string()]);
            let w = ui.text_width(&label, 11.0, Font::Medium) + 18.0;
            let a = flip(Rect::new(right - w, r.y + 3.0, w, r.h - 6.0));
            let src = self.current();
            crate::components::recorder::chip(ui, &mut self.ctx, a, src);
            right -= w + 12.0;
        }

        // Failed jobs badge.
        if !failed.is_empty() {
            let s = lang::trf("⚠ {} failed", &[&failed.len()]);
            let w = ui.text_width(&s, 11.5, Font::Medium) + 14.0;
            let a = flip(Rect::new((right - w).max(inner.x), r.y + 3.0, w.min((right - inner.x).max(0.0)), r.h - 6.0));
            let fhov = ui.hover(a);
            ui.canvas.fill_round_rect(a, 5.0, t.critical.with_alpha(if fhov { 0.22 } else { 0.12 }));
            ui.label_center(a, &s, 11.5, Font::Medium, t.critical);
            if fhov {
                ui.tooltip(a, tr("Jobs that failed: click to see why"));
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if ui.clicked(a) | ui.a11y_control(modeldive_ui::a11y::Role::Button, a, &s, self.jobs_open) {
                self.jobs_open = !self.jobs_open;
                if self.jobs_open {
                    self.results.open = false;
                    self.topbar_overflow = false;
                }
            }
            JOBS_FAILED_RECT.with(|c| c.set(Some(a)));
            right -= w + 10.0;
        }

        // Left side: active work summary or model readiness.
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
            let mut items: Vec<(String, f32, f32)> = Vec::with_capacity(3);
            let mut tx = x;
            for a in list.iter().rev().take(3) {
                let label = if a.label.is_empty() { tr("Working") } else { a.label.clone() };
                let text = if a.message.is_empty() { format!("{label} · {:.1}s", a.seconds) } else { format!("{label} — {} · {:.1}s", a.message, a.seconds) };
                let room = (right - tx - 30.0).max(0.0);
                let w = (ui.text_width(&text, 11.5, Font::Regular) + 4.0).min(room);
                if w < 40.0 {
                    break;
                }
                items.push((text, w, a.fraction));
                tx += w + 34.0;
            }
            let chip_w = (tx - inner.x).min((right - inner.x).max(0.0)).max(0.0);
            let area = flip(Rect::new((inner.x - 4.0).max(r.x), r.y + 3.0, (chip_w + 4.0).min((right - (inner.x - 4.0).max(r.x)).max(0.0)), r.h - 6.0));
            if area.w > 0.0 && ui.hover(area) {
                ui.canvas.fill_round_rect(area, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                ui.tooltip(area, tr("Click for every running job"));
            }
            for (text, w, fraction) in &items {
                ui.spinner(if rtl { r.x + r.right() - x - 7.0 } else { x + 7.0 }, r.y + r.h / 2.0, 5.0);
                ui.label(flip(Rect::new(x + 18.0, r.y, *w, r.h)), text, 11.5, Font::Regular, t.ink2);
                if *fraction > 0.0 && *fraction < 1.0 {
                    ui.progress(flip(Rect::new(x + 18.0, r.bottom() - 4.0, w.min(160.0), 2.0)), *fraction);
                }
                x += *w + 34.0;
            }
            if ui.state.reduced_motion {
                ui.wake_in(0.25);
            } else {
                ui.state.animating = true;
            }
            if area.w > 0.0 && (ui.clicked(area) | ui.a11y_control(modeldive_ui::a11y::Role::Button, area, &tr("Click for every running job"), self.jobs_open)) {
                self.jobs_open = !self.jobs_open;
                if self.jobs_open {
                    self.results.open = false;
                    self.topbar_overflow = false;
                }
            }
        }
    }

    /// Popovers anchored to the status bar (or Topbar History) — drawn over the assistant and views so nothing covers them.
    pub(crate) fn status_popovers(&mut self, ui: &mut Ui, top: Rect, bar: Rect, allow_escape: bool) {
        if self.jobs_open {
            let list = jobs::active();
            let failed = jobs::failures();
            let completed = jobs::completed();
            self.jobs_popover(ui, bar, &list, &failed, &completed, allow_escape);
        }
        if self.results.open {
            self.history_popover(ui, top, bar, allow_escape);
        }
    }

    /// Unified Jobs & Downloads Center popover above the status bar.
    fn jobs_popover(&mut self, ui: &mut Ui, bar: Rect, list: &[jobs::Activity], failed: &[jobs::Failure], completed: &[jobs::Completed], allow_escape: bool) {
        let t = ui.theme.clone();
        let dl = modeldive_core::remote::in_flight_info();
        let w = 490.0f32.min(bar.w - 24.0);
        let dl_h = if dl.is_some() { 76.0 } else { 0.0 };
        let jobs_h = if list.is_empty() { 0.0 } else { 22.0 + list.len() as f32 * 48.0 };
        let fail_h = if failed.is_empty() { 0.0 } else { 26.0 + failed.len() as f32 * 76.0 };
        let done_h = if completed.is_empty() { 0.0 } else { 26.0 + completed.len().min(6) as f32 * 24.0 };
        let empty_h = if dl.is_none() && list.is_empty() && failed.is_empty() && completed.is_empty() { 54.0 } else { 0.0 };
        let max_h = (bar.y - 80.0).max(140.0);
        let h = (48.0 + dl_h + jobs_h + fail_h + done_h + empty_h).clamp(110.0, max_h);
        let card = ui.at(bar, bar.w - w - 12.0, w, bar.y - h - 6.0, h);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h), 8.0, Color::rgba(0, 0, 0, 0.18));
        ui.canvas.fill_round_rect(card, 8.0, t.surface);
        ui.canvas.stroke_round_rect(card, 8.0, 1.0, t.border);
        let inner = card.pad(14.0, 10.0, 14.0, 8.0);
        ui.label(ui.at(inner, 0.0, inner.w - 72.0, inner.y, 20.0), tr_s("Jobs & downloads"), 13.0, Font::Bold, t.ink);
        let mut close_jobs = ui.button(ui.at(inner, inner.w - 64.0, 64.0, inner.y - 2.0, 22.0), tr_s("Close"), ButtonKind::Ghost);

        let view = self.current();
        let scroll_r = Rect::new(inner.x, inner.y + 28.0, inner.w, (inner.h - 28.0).max(40.0));
        ui.scroll(modeldive_ui::id("jobs-popover-scroll"), scroll_r, |ui, area| {
            let mut y = area.y;
            let aw_full = (area.w - 6.0).max(80.0);
            let row_area = Rect::new(area.x, area.y, aw_full, area.h);

            // 1. Active Network Download (with live MB/s, ETA, Pause/Resume).
            if let Some(info) = &dl {
                let box_r = Rect::new(area.x, y, aw_full, 66.0);
                ui.canvas.fill_round_rect(box_r, 6.0, t.page);
                ui.canvas.stroke_round_rect(box_r, 6.0, 1.0, t.series.with_alpha(0.35));
                let pause_lbl = if info.paused { tr_s("Resume") } else { tr_s("Pause") };
                let pw = ui.button_width(pause_lbl).clamp(64.0, 92.0);
                let text_w = (box_r.w - pw - 26.0).max(60.0);
                ui.label(ui.at(box_r, 10.0, text_w, box_r.y + 7.0, 18.0), &info.file, 12.5, Font::Medium, t.ink);
                let speed_s = if info.paused {
                    tr("Paused — resumes right where it stopped")
                } else {
                    let rate = if info.bps > 0.0 { format!("{}/s", util::bytes(info.bps)) } else { "—".into() };
                    let eta = if info.want > info.got && info.bps > 1.0 {
                        let e = format_eta((info.want - info.got) as f64 / info.bps);
                        if e.is_empty() { String::new() } else { trf(" · ETA {}", &[&e]) }
                    } else {
                        String::new()
                    };
                    if info.want > 0 {
                        format!("{} / {} · {rate}{eta}", util::bytes(info.got as f64), util::bytes(info.want as f64))
                    } else {
                        format!("{} · {rate}", util::bytes(info.got as f64))
                    }
                };
                ui.label(ui.at(box_r, 10.0, text_w, box_r.y + 27.0, 16.0), &speed_s, 11.0, Font::Mono, t.ink2);
                let frac = if info.want > 0 { (info.got as f32 / info.want as f32).clamp(0.0, 1.0) } else { 0.0 };
                ui.progress(ui.at(box_r, 10.0, (box_r.w - 20.0).max(40.0), box_r.y + 50.0, 4.0), frac);
                if ui.button(ui.at(box_r, box_r.w - pw - 10.0, pw, box_r.y + 12.0, 26.0), pause_lbl, ButtonKind::Normal) {
                    modeldive_core::remote::set_paused(!info.paused);
                }
                y += 74.0;
            }

            // 2. Active Background Compute Jobs.
            if !list.is_empty() {
                ui.label(ui.at(row_area, 0.0, aw_full, y, 18.0), tr_s("Running"), 11.5, Font::Bold, t.muted);
                y += 22.0;
                for a in list {
                    let label = if a.label.is_empty() { tr("Working") } else { a.label.clone() };
                    let cancel = tr("Cancel");
                    let cw = ui.button_width(&cancel).max(70.0);
                    ui.label(ui.at(row_area, 0.0, aw_full - cw - 10.0, y, 18.0), &format!("{label} · {:.1}s", a.seconds), 12.5, Font::Medium, t.ink);
                    ui.label(ui.at(row_area, 0.0, aw_full - cw - 10.0, y + 18.0, 16.0), &a.message, 11.5, Font::Regular, t.ink2);
                    if a.fraction > 0.0 {
                        ui.progress(ui.at(row_area, 0.0, aw_full - cw - 10.0, y + 38.0, 3.0), a.fraction.min(1.0));
                    }
                    if ui.button(ui.at(row_area, aw_full - cw, cw, y + 4.0, 26.0), &cancel, ButtonKind::Normal) {
                        jobs::cancel(a.id);
                    }
                    y += 48.0;
                }
            }

            // 3. Recent Completed Jobs.
            if !completed.is_empty() {
                let clr = tr_s("Clear");
                let clw = ui.button_width(clr).clamp(48.0, 74.0);
                ui.label(ui.at(row_area, 0.0, aw_full - clw - 8.0, y, 20.0), tr_s("Completed recently"), 11.5, Font::Bold, t.good);
                if ui.button(ui.at(row_area, aw_full - clw, clw, y - 2.0, 20.0), clr, ButtonKind::Ghost) {
                    jobs::clear_completed();
                }
                y += 24.0;
                for c in completed.iter().rev().take(6) {
                    ui.label(ui.at(row_area, 0.0, aw_full - 68.0, y, 18.0), &format!("✓ {}", c.label), 12.0, Font::Regular, t.ink2);
                    ui.label_right(ui.at(row_area, aw_full - 64.0, 64.0, y, 18.0), &format!("{:.1}s", c.seconds), 11.0, Font::Mono, t.muted);
                    y += 22.0;
                }
                y += 4.0;
            }

            // 4. Failed Jobs.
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
                    if ui.button(ui.at(row_area, aw + 8.0, dw, y + 38.0, 26.0), &dismiss, ButtonKind::Normal) {
                        jobs::dismiss_failure(i);
                    }
                    y += 76.0;
                }
            }

            if dl.is_none() && list.is_empty() && failed.is_empty() && completed.is_empty() {
                ui.label(ui.at(row_area, 0.0, aw_full, y + 8.0, 20.0), tr_s("No active downloads or background jobs."), 12.0, Font::Regular, t.muted);
                y += 40.0;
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
