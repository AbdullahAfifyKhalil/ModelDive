//! Headset: open the 3-D Live views in any WebXR headset (Meta Quest, Vision Pro, Android XR,
//! Pico, PC VR) or a second browser. One switch; pair by scanning the QR code or typing the
//! 4-digit code; the links the headset can use (Wi-Fi/Ethernet, USB cable, Thunderbolt Bridge),
//! who is watching (link, latency, frame rate) and the paired devices, removable at any time.

use std::sync::Arc;

use crate::components::motion_previews::{self, PreviewKind};
use crate::lang::{mark, tr, tr_s, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::xr::{qr::Qr, Cmd};
use crate::Ctx;

#[derive(Default)]
pub struct Headset {
    /// The QR code for the current pairing link.
    qr: Option<(String, Arc<Qr>)>,
    copied: Option<(String, f64)>,
}

impl Headset {
    fn qr_for(&mut self, url: &str) -> Option<Arc<Qr>> {
        if self.qr.as_ref().is_none_or(|(u, _)| u != url) {
            self.qr = Qr::encode(url.as_bytes()).map(|q| (url.to_string(), Arc::new(q)));
        }
        self.qr.as_ref().map(|(_, q)| q.clone())
    }

    fn copy(&mut self, ui: &mut Ui, r: Rect, what: &str, text: &str) {
        let label = if self.copied.as_ref().is_some_and(|(w, t)| w == what && ui.input.time - t < 1.5) { tr("Copied") } else { tr("Copy") };
        if ui.button(r, &label, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(text.to_string());
            self.copied = Some((what.to_string(), ui.input.time));
        }
    }
}

fn draw_qr(ui: &mut Ui, q: &Qr, r: Rect) {
    // A light square with the quiet zone (4 modules), whatever the theme: scanners need it.
    let n = q.size + 8;
    let m = (r.w.min(r.h) / n as f32).floor().max(1.0);
    let side = m * n as f32;
    let o = Rect::new(r.x + (r.w - side) / 2.0, r.y, side, side);
    ui.canvas.fill_round_rect(o, 8.0, Color::WHITE);
    for y in 0..q.size {
        for x in 0..q.size {
            if q.dark(x, y) {
                ui.canvas.fill_rect(Rect::new(o.x + (x + 4) as f32 * m, o.y + (y + 4) as f32 * m, m, m), Color::BLACK);
            }
        }
    }
}

impl View for Headset {
    fn name(&self) -> &'static str {
        mark("Headset")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        match &ctx.xr.info {
            Some(i) => format!(
                "Headset view: headset mode is on ({}). Pairing code {} ({} s left). {} viewer(s) connected: {}. {} paired device(s). Links: {}. USB: {}.",
                if i.https { "HTTPS on the network" } else { "HTTP only" },
                i.code,
                i.code_seconds,
                i.peers.len(),
                i.peers.iter().map(|p| format!("{} over {} ({} ms, {} fps, {})", p.device, p.link, p.rtt_ms.map(|r| r.round() as i64).unwrap_or(-1), p.fps.map(|f| f.round() as i64).unwrap_or(-1), p.mode)).collect::<Vec<_>>().join("; "),
                i.devices.iter().filter(|d| !d.revoked).count(),
                i.urls.iter().map(|u| u.2.clone()).chain(std::iter::once(i.local_url.clone())).collect::<Vec<_>>().join(", "),
                if i.adb { format!("{} device(s)", i.usb.len()) } else { "adb not found".into() }
            ),
            None => "Headset view: headset mode is off.".into(),
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let s = &ctx.xr.settings;
        let mut j = obj! { "on" => s.on, "lan_port" => s.lan_port, "local_port" => s.local_port, "https" => s.https, "lan" => s.lan, "error" => ctx.xr.error.clone() };
        if let Some(i) = &ctx.xr.info {
            j.insert("running", i.to_json());
        }
        j.insert("rooms", Json::Array(crate::xr::rooms::list()));
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("switch", mark("Turn headset mode on or off"), "Turn headset mode on or off: the app serves its WebXR page on the local network (HTTPS) and on this computer (HTTP, also over a USB cable with adb reverse), announces itself over mDNS, and streams the current view's 3-D scene and the selection to every paired headset or browser.")
                .bool("on", "On or off.")
                .req()
                .int("lan_port", "Network (HTTPS) port.")
                .range(1024.0, 65535.0)
                .int("local_port", "This computer / USB (HTTP) port.")
                .range(1024.0, 65535.0)
                .bool("https", "Serve the network side over HTTPS with a locally made certificate (WebXR needs a secure context).")
                .bool("network", "Listen on the local network at all (off: this computer and USB only)."),
            A::new("labels", mark("Labels in 3-D"), "Text on the parts of 3-D scenes, on the desktop and in every headset or browser page: all (every label that fits), hover (only the part pointed at, chosen, pinned or in focus) or off. Without `mode`, says which is in effect.").choice("mode", "The mode (next = cycle).", &["all", "hover", "off", "next"]),
            A::new("rooms", mark("Manage saved AR rooms"), "Saved AR room layouts (where each model sits in a real room, scale, turn, locks, shelf, anchor handle): list them, or delete, rename, undo the last save, export to a file or import from one.").str("op", "list (default), delete, rename, undo, export or import.").str("name", "The room.").str("to", "New name (rename).").path("file", "File to export to or import from."),
            A::new("new_code", mark("Make a new pairing code"), "Make a new pairing code and QR link (the old one stops working). Codes also expire after ten minutes and after five wrong tries."),
            A::new("revoke", mark("Remove a paired headset"), "Remove a paired headset: its token is revoked and it is disconnected within seconds.").str("device", "The device id (from the view's data: running.paired_devices[].id).").req(),
            A::new("status", mark("Headset status"), "Headset mode in words and data: links (URLs per network interface, USB devices and forwarding, mDNS, RDMA), the pairing code, connected viewers with link, latency and frame rate, and paired devices.").read_only(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "rooms" => {
                use crate::xr::rooms;
                let name = args.get("name").and_then(Json::as_str).unwrap_or("");
                let file = args.get("file").and_then(Json::as_str).map(std::path::PathBuf::from);
                let r = match args.get("op").and_then(Json::as_str).unwrap_or("list") {
                    "delete" => rooms::delete(name).map(|_| format!("deleted {name}")),
                    "rename" => rooms::rename(name, args.get("to").and_then(Json::as_str).unwrap_or("")).map(|_| "renamed".to_string()),
                    "undo" => rooms::undo(name).map(|_| format!("{name}: last save undone")),
                    "export" => file.ok_or_else(|| "file?".to_string()).and_then(|f| rooms::export(name, &f).map(|_| format!("exported to {}", f.display()))),
                    "import" => file.ok_or_else(|| "file?".to_string()).and_then(|f| rooms::import(&f, (!name.is_empty()).then_some(name)).map(|n| format!("imported as {n}"))),
                    _ => Ok(rooms::list().iter().map(|r| r.to_compact()).collect::<Vec<_>>().join("\n")),
                };
                Some(r.unwrap_or_else(|e| format!("error: {e}")))
            }
            "switch" => {
                let s = &mut ctx.xr.settings;
                s.on = args.get("on").and_then(Json::as_bool)?;
                if let Some(p) = args.get("lan_port").and_then(Json::as_i64) {
                    s.lan_port = p as u16;
                }
                if let Some(p) = args.get("local_port").and_then(Json::as_i64) {
                    s.local_port = p as u16;
                }
                if let Some(b) = args.get("https").and_then(Json::as_bool) {
                    s.https = b;
                }
                if let Some(b) = args.get("network").and_then(Json::as_bool) {
                    s.lan = b;
                }
                ctx.xr.error = None;
                Some(if s.on { format!("headset mode on (network port {}, this computer and USB port {})", s.lan_port, s.local_port) } else { "headset mode off".into() })
            }
            "new_code" => {
                ctx.xr.cmds.push(Cmd::NewCode);
                Some(if ctx.xr.settings.on { "a new pairing code is shown".into() } else { "headset mode is off; turn it on first".into() })
            }
            "revoke" => {
                let id = args.get("device").and_then(Json::as_str)?.to_string();
                let known = ctx.xr.info.as_ref().is_some_and(|i| i.devices.iter().any(|d| d.id == id));
                if !known {
                    return Some(format!("no paired headset with id {id}"));
                }
                ctx.xr.cmds.push(Cmd::Revoke(id.clone()));
                Some(format!("headset {id} removed"))
            }
            "labels" => {
                if let Some(m) = args.get("mode").and_then(Json::as_str) {
                    crate::xr::labels::set(m)?;
                }
                Some(tr(crate::xr::labels::TITLES[crate::xr::labels::mode().min(2)]))
            }
            "status" => Some(self.context(ctx)),
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Headset"), &tr("See the model in 3-D in a VR or AR headset and walk inside it while you work here: the headset's browser opens a page this app serves (WebXR, no app to install), and every selection, view change and live run stays in step both ways. Works with Meta Quest, Apple Vision Pro, Android XR, Pico, PC VR headsets and any second browser."));
        let on = ctx.xr.settings.on;
        let info = ctx.xr.info.clone();
        let accent = Color::hex(0x06B6D4);
        let mut toggle_xr = false;

        // Top Framed Headset Control Strip.
        let ctrl_r = Rect::new(r.x, r.y, r.w, 50.0);
        ui.canvas.fill_round_rect(ctrl_r, 10.0, t.surface);
        ui.canvas.stroke_round_rect(ctrl_r, 10.0, 1.0, if on { t.good.with_alpha(0.40) } else { t.border });
        let ch = ctrl_r.pad(14.0, 10.0, 14.0, 10.0);
        let sw = ui.button_width(&tr("Turn off")).max(ui.button_width(&tr("Turn on"))).max(102.0);
        if ui.button(ui.at(ch, 0.0, sw, ch.y, 30.0), &if on { tr("Turn off") } else { tr("Turn on") }, if on { ButtonKind::Normal } else { ButtonKind::Primary }) {
            toggle_xr = true;
        }
        let (st_txt, st_col, st_live) = match (&info, &ctx.xr.error) {
            (_, Some(e)) if on => (format!("⚠ {e}"), t.critical, false),
            (Some(i), _) => (trf("Live · {} · {} watching", &[&if i.https { tr("HTTPS") } else { tr("HTTP") }, &i.peers.len()]), t.good, true),
            (None, _) if on => (tr("Starting WebXR server…"), t.muted, false),
            _ => (tr("Headset mode off · No app install needed"), t.muted, false),
        };
        let sp_w = (ui.text_width(&st_txt, 11.5, Font::Medium) + 26.0).min((ch.w - sw - 16.0).max(80.0));
        let sp_r = ui.at(ch, sw + 12.0, sp_w, ch.y + 3.0, 24.0);
        ui.canvas.fill_round_rect(sp_r, 12.0, st_col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
        ui.canvas.stroke_round_rect(sp_r, 12.0, 1.0, st_col.with_alpha(0.30));
        let dot = ui.at(sp_r, 9.0, 7.0, sp_r.y + 8.5, 7.0);
        ui.canvas.fill_circle(dot.x + 3.5, dot.y + 3.5, 3.2, if st_live { st_col } else { st_col.with_alpha(0.55) });
        ui.label(ui.at(sp_r, 20.0, (sp_r.w - 26.0).max(20.0), sp_r.y, sp_r.h), &st_txt, 11.5, Font::Medium, st_col);

        let rest_r = Rect::new(r.x, ctrl_r.bottom() + 12.0, r.w, (r.bottom() - ctrl_r.bottom() - 12.0).max(120.0));
        let Some(info) = info else {
            let guide = motion_previews::guide_for("Headset");
            ui.scroll(id("headset-off-scroll"), rest_r, |ui, a| {
                let col_w = a.w.max(240.0);
                let stacked = col_w < 680.0;
                let cpad = 18.0;
                let inner_w = (col_w - cpad * 2.0).max(200.0);
                let stage_w = if stacked { inner_w } else { (inner_w * 0.44).clamp(240.0, 380.0) };
                let info_w = if stacked { inner_w } else { (inner_w - stage_w - 22.0).max(220.0) };
                let head = tr_s(guide.headline);
                let sum = tr_s(guide.summary);
                let hlines = ui.text.wrap(head, info_w, 16.5, Font::Bold, ui.canvas.scale);
                let hh = hlines.len().max(1) as f32 * 22.0;
                let slines = ui.text.wrap(sum, info_w, 12.5, Font::Regular, ui.canvas.scale);
                let sh = slines.len().max(1) as f32 * 18.5;
                let bh: f32 = guide.bullets.iter().map(|b| ui.text.wrap(tr_s(b), (info_w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale).len().max(1) as f32 * 17.5 + 4.0).sum();
                let info_h = 26.0 + hh + 6.0 + sh + 10.0 + bh;
                let stage_h = if stacked { 172.0 } else { info_h.max(200.0) };
                let top_h = if stacked { stage_h + 16.0 + info_h } else { stage_h.max(info_h) };
                let hero_h = cpad + top_h + 16.0 + 26.0 + cpad;
                let hero = Rect::new(a.x, a.y, col_w, hero_h);
                ui.canvas.fill_round_rect(hero, 14.0, t.surface);
                ui.canvas.stroke_round_rect(hero, 14.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));

                let inner = Rect::new(hero.x + cpad, hero.y + cpad, inner_w, hero_h - cpad * 2.0);
                let (stage_r, info_r) = if stacked {
                    (Rect::new(inner.x, inner.y, stage_w, stage_h), Rect::new(inner.x, inner.y + stage_h + 16.0, info_w, info_h))
                } else {
                    (ui.at(inner, 0.0, stage_w, inner.y, stage_h), ui.at(inner, stage_w + 22.0, info_w, inner.y, top_h))
                };
                motion_previews::draw_preview(ui, stage_r, PreviewKind::HeadsetVr, accent, guide.badge);

                let mut iy = info_r.y;
                let tag = tr("WebXR · Zero App Install");
                let tw = (ui.text_width(&tag, 10.5, Font::Bold) + 18.0).min(info_r.w);
                let pr = ui.at(info_r, 0.0, tw, iy, 20.0);
                ui.canvas.fill_round_rect(pr, 10.0, accent.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.canvas.stroke_round_rect(pr, 10.0, 1.0, accent.with_alpha(0.32));
                ui.label_center(pr, &tag, 10.5, Font::Bold, if t.dark { accent.mix(Color::WHITE, 0.25) } else { accent });
                iy += 26.0;
                for l in &hlines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 22.0), l, 16.5, Font::Bold, t.ink);
                    iy += 22.0;
                }
                iy += 4.0;
                for l in &slines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 18.5), l, 12.5, Font::Regular, t.ink2);
                    iy += 18.5;
                }
                iy += 10.0;
                for b in &guide.bullets {
                    let bt = tr_s(b);
                    let blines = ui.text.wrap(bt, (info_r.w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale);
                    let dot = ui.at(info_r, 0.0, 14.0, iy + 2.0, 14.0);
                    ui.canvas.fill_circle(dot.x + 7.0, dot.y + 7.0, 6.5, accent.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                    let ck = if t.dark { accent.mix(Color::WHITE, 0.28) } else { accent };
                    ui.canvas.line(dot.x + 4.4, dot.y + 7.1, dot.x + 6.4, dot.y + 9.2, 1.4, ck);
                    ui.canvas.line(dot.x + 6.4, dot.y + 9.2, dot.x + 10.0, dot.y + 5.0, 1.4, ck);
                    for (li, bl) in blines.iter().enumerate() {
                        ui.label(ui.at(info_r, 20.0, (info_r.w - 20.0).max(80.0), iy + li as f32 * 17.5, 17.5), bl, 12.0, Font::Regular, t.ink);
                    }
                    iy += blines.len().max(1) as f32 * 17.5 + 4.0;
                }

                // Single-line supported headsets chip strip at the bottom of hero card.
                let hy = inner.y + top_h + 16.0;
                ui.canvas.fill_rect(Rect::new(inner.x, hy - 8.0, inner.w, 1.0), t.border.with_alpha(0.5));
                let headsets = ["Meta Quest", "Apple Vision Pro", "Android XR", "Pico", "PC VR", "Second Browser"];
                let hws: Vec<f32> = headsets.iter().map(|s| ui.text_width(s, 11.0, Font::Medium) + 20.0).collect();
                let htot: f32 = hws.iter().sum::<f32>() + (headsets.len() - 1) as f32 * 6.0;
                crate::components::hstrip(ui, id("headset-compat-strip"), Rect::new(inner.x, hy, inner.w, 24.0), htot, t.surface, |ui, sr, sx| {
                    let mut ox = 0.0f32;
                    for (&lbl, &w) in headsets.iter().zip(&hws) {
                        let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 22.0);
                        ui.canvas.fill_round_rect(cr, 11.0, t.chrome);
                        ui.canvas.stroke_round_rect(cr, 11.0, 1.0, t.border.with_alpha(0.75));
                        ui.label_center(cr, lbl, 11.0, Font::Medium, t.ink2);
                        ox += w + 6.0;
                    }
                });

                // 3-Step Visual Setup Cards.
                let mut y = hero.bottom() + 16.0;
                ui.label(Rect::new(a.x, y, col_w, 18.0), &tr("How to connect in 3 steps").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 22.0;
                let steps = [
                    ("1", tr("Turn on headset mode"), tr("Click Turn on above to start a local encrypted WebXR room on Wi-Fi and USB."), Color::hex(0x3B82F6)),
                    ("2", tr("Scan QR or enter 4-digit code"), tr("Open your headset's browser, scan the QR code, or type the short local URL."), Color::hex(0x06B6D4)),
                    ("3", tr("Walk, pinch & inspect in 3-D"), tr("Press Enter VR or AR. Trigger/pinch chooses layers & tokens; left stick walks, right turns."), Color::hex(0x10B981)),
                ];
                let cols = if col_w >= 640.0 { 3 } else { 1 };
                let ch_card = if cols == 3 { 112.0 } else { 88.0 };
                let gap = 10.0;
                let cw = (col_w - gap * (cols - 1) as f32) / cols as f32;
                for (i, (num, title, desc, col)) in steps.iter().enumerate() {
                    let cr = if cols == 3 {
                        ui.at(Rect::new(a.x, y, col_w, ch_card), i as f32 * (cw + gap), cw, y, ch_card)
                    } else {
                        Rect::new(a.x, y + i as f32 * (ch_card + gap), col_w, ch_card)
                    };
                    ui.canvas.fill_round_rect(cr, 10.0, t.surface);
                    ui.canvas.stroke_round_rect(cr, 10.0, 1.0, t.border);
                    let badge_r = ui.at(cr, 12.0, 24.0, cr.y + 12.0, 24.0);
                    ui.canvas.fill_round_rect(badge_r, 12.0, col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                    ui.label_center(badge_r, num, 11.5, Font::Bold, *col);
                    ui.label(ui.at(cr, 44.0, (cr.w - 56.0).max(40.0), cr.y + 14.0, 18.0), title, 12.5, Font::Bold, t.ink);
                    ui.paragraph(ui.at(cr, 12.0, (cr.w - 24.0).max(60.0), cr.y + 44.0, cr.h - 50.0), desc, 11.5, Font::Regular, t.ink2);
                }
                y += if cols == 3 { ch_card } else { 3.0 * ch_card + 2.0 * gap } + 12.0;

                // USB Direct Cable Card (Quest & Android XR).
                let usb_r = Rect::new(a.x, y, col_w, 60.0);
                ui.canvas.fill_round_rect(usb_r, 10.0, t.chrome);
                ui.canvas.stroke_round_rect(usb_r, 10.0, 1.0, t.border);
                let uic = ui.at(usb_r, 14.0, 28.0, usb_r.y + 16.0, 28.0);
                let ucol = Color::hex(0x8B5CF6);
                ui.canvas.fill_round_rect(uic, 7.0, ucol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                ui.canvas.line(uic.x + 8.0, uic.y + 14.0, uic.x + 20.0, uic.y + 14.0, 1.6, ucol);
                ui.canvas.fill_circle(uic.x + 8.0, uic.y + 14.0, 2.2, ucol);
                ui.canvas.fill_round_rect(Rect::new(uic.x + 17.5, uic.y + 11.5, 4.5, 5.0), 1.0, ucol);
                ui.label(ui.at(usb_r, 52.0, (usb_r.w - 64.0).max(60.0), usb_r.y + 10.0, 18.0), &tr("Zero-latency USB cable mode (Quest & Android XR)"), 12.5, Font::Bold, t.ink);
                ui.label(ui.at(usb_r, 52.0, (usb_r.w - 64.0).max(60.0), usb_r.y + 30.0, 18.0), &tr("Enable developer mode once; ModelDive forwards adb automatically — open http://localhost:47801 in the headset."), 11.5, Font::Regular, t.ink2);
                usb_r.bottom() - a.y + 16.0
            });
            if toggle_xr {
                ctx.xr.settings.on = !on;
                ctx.xr.error = None;
            }
            return;
        };
        if toggle_xr {
            ctx.xr.settings.on = !on;
            ctx.xr.error = None;
        }
        // The pairing column: QR, code, link inside framed cards.
        let y = rest_r.y;
        let col = rest_r.w.min(300.0);
        let (left_card, right_wrap) = ui.lead(rest_r, col);
        ui.canvas.fill_round_rect(left_card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(left_card, 10.0, 1.0, t.border);
        let left = left_card.inset(14.0);
        let right_card = right_wrap.pad(if ui.state.rtl { 0.0 } else { 12.0 }, 0.0, if ui.state.rtl { 12.0 } else { 0.0 }, 0.0);
        ui.canvas.fill_round_rect(right_card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(right_card, 10.0, 1.0, t.border);
        let right = right_card.inset(14.0);
        let _ = y;
        let mut ly = left.y;
        ui.label(Rect::new(left.x, ly, left.w, 20.0), &tr("Scan with the headset"), 13.0, Font::Medium, t.ink);
        ly += 26.0;
        if let Some(q) = self.qr_for(&info.pair_url) {
            draw_qr(ui, &q, Rect::new(left.x, ly, left.w, left.w.min(250.0)));
            ly += left.w.min(250.0) + 12.0;
        }
        ui.label(Rect::new(left.x, ly, left.w, 16.0), &tr("or type this code"), 12.0, Font::Regular, t.muted);
        ly += 20.0;
        let code: String = info.code.chars().flat_map(|c| [c, ' ']).collect();
        ui.label(Rect::new(left.x, ly, left.w, 36.0), code.trim(), 30.0, Font::Mono, t.ink);
        ly += 42.0;
        ui.label(Rect::new(left.x, ly, left.w, 16.0), &trf("New code in {} min", &[&info.code_seconds.div_ceil(60)]), 12.0, Font::Regular, t.muted);
        let nw = ui.button_width(&tr("New code")).max(90.0);
        if ui.button(ui.at(left, left.w - nw, nw, ly - 4.0, 24.0), &tr("New code"), ButtonKind::Ghost) {
            ctx.xr.cmds.push(Cmd::NewCode);
        }
        ly += 28.0;
        let first = info.urls.first().map(|u| u.2.clone()).unwrap_or_else(|| info.local_url.clone());
        ui.label(Rect::new(left.x, ly, left.w, 16.0), &tr("at"), 12.0, Font::Regular, t.muted);
        ly += 18.0;
        ui.label(Rect::new(left.x, ly, left.w, 18.0), &first, 12.0, Font::Mono, t.ink);
        ly += 24.0;
        if !info.fingerprint.is_empty() {
            let fp: String = info.fingerprint.chars().take(16).collect::<Vec<_>>().chunks(4).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>().join(" ");
            let h = ui.paragraph(Rect::new(left.x, ly, left.w, 80.0), &trf("The headset shows a certificate warning the first time: this computer made its own certificate (SHA-256 {}…). Choose Advanced → Continue once; or use the USB cable, which needs none.", &[&fp]), 11.5, Font::Regular, t.muted);
            ly += h;
        }
        let _ = ly;

        // Links, viewers, devices.
        let mut ry = right.y;
        let section = |ui: &mut Ui, ry: &mut f32, s: &str| {
            ui.label(Rect::new(right.x, *ry, right.w, 20.0), s, 13.0, Font::Medium, t.ink);
            *ry += 26.0;
        };
        section(ui, &mut ry, &tr("Links"));
        let lw = 150.0f32.min(right.w * 0.3);
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(60.0);
        let rows: Vec<(String, String, String)> = info.urls.iter().map(|(k, iface, u)| (tr(crate::xr::links::link_label(k)), iface.clone(), u.clone())).chain(std::iter::once((tr(crate::xr::links::link_label("usb")), "adb reverse".to_string(), info.local_url.clone()))).chain(info.mdns_url.iter().map(|u| (tr("Name (mDNS)"), String::new(), u.clone()))).collect();
        for (i, (label, iface, url)) in rows.iter().enumerate() {
            ui.label(ui.at(right, 0.0, lw, ry, 22.0), label, 12.5, Font::Medium, t.ink2);
            let uw = (ui.text_width(url, 12.0, Font::Mono) + 10.0).min(right.w - lw - cw - 10.0).max(60.0);
            ui.label(ui.at(right, lw, uw, ry, 22.0), url, 12.0, Font::Mono, t.ink);
            self.copy(ui, ui.at(right, lw + uw + 4.0, cw, ry - 1.0, 22.0), &format!("u{i}"), url);
            if !iface.is_empty() && lw + uw + cw + 12.0 < right.w {
                ui.label(ui.at(right, lw + uw + cw + 12.0, right.w - lw - uw - cw - 12.0, ry, 22.0), iface, 11.5, Font::Regular, t.muted);
            }
            ry += 26.0;
        }
        // USB devices, mDNS, RDMA.
        let usb = if !info.adb {
            tr("USB: adb (Android platform tools) not found — install it once to use the cable")
        } else if info.usb.is_empty() {
            tr("USB: no headset plugged in (or developer mode is off)")
        } else {
            info.usb
                .iter()
                .map(|d| match d.state.as_str() {
                    "device" if d.forwarded => trf("USB: {} — ready, open {} in the headset", &[&if d.model.is_empty() { d.serial.clone() } else { d.model.clone() }, &info.local_url]),
                    "unauthorized" => trf("USB: {} — put on the headset and allow USB debugging", &[&d.serial]),
                    _ => trf("USB: {} — {}", &[&d.serial, &d.error.clone().unwrap_or_else(|| d.state.clone())]),
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        for line in usb.lines() {
            ui.label(Rect::new(right.x, ry, right.w, 20.0), line, 12.0, Font::Regular, t.ink2);
            ry += 20.0;
        }
        let mdns = if info.mdns.0 { trf("Discovery: announced on the local network ({})", &[&info.mdns.1]) } else { trf("Discovery: off ({})", &[&info.mdns.1]) };
        ui.label(Rect::new(right.x, ry, right.w, 20.0), &mdns, 12.0, Font::Regular, t.ink2);
        ry += 20.0;
        if let Some(on) = info.rdma {
            ui.label(Rect::new(right.x, ry, right.w, 20.0), &if on { tr("RDMA over Thunderbolt: on (for Mac-to-Mac links)") } else { tr("RDMA over Thunderbolt: available, off (macOS setting; for Mac-to-Mac links, not headsets)") }, 12.0, Font::Regular, t.muted);
            ry += 20.0;
        }
        ry += 12.0;
        section(ui, &mut ry, &trf("Watching now ({})", &[&info.peers.len()]));
        if info.peers.is_empty() {
            ui.label(Rect::new(right.x, ry, right.w, 20.0), &tr("Nobody yet. Open the link in the headset's browser."), 12.0, Font::Regular, t.muted);
            ry += 24.0;
        }
        for p in &info.peers {
            let mode = match p.mode.as_str() {
                "immersive-vr" => tr("in VR"),
                "immersive-ar" => tr("in AR"),
                _ => tr("2-D page"),
            };
            let rtt = p.rtt_ms.map(|v| trf("{} ms", &[&(v.round() as i64)])).unwrap_or_else(|| "…".into());
            let fps = p.fps.map(|v| trf("{} fps", &[&(v.round() as i64)])).unwrap_or_default();
            let line = format!("● {} · {} · {} · {} {}", p.device.trim_start_matches("Headset · "), tr(crate::xr::links::link_label(&p.link)), mode, rtt, fps);
            ui.label(Rect::new(right.x, ry, right.w, 20.0), line.trim(), 12.5, Font::Regular, t.good);
            ry += 22.0;
        }
        ry += 12.0;
        let devices: Vec<_> = info.devices.iter().filter(|d| !d.revoked).collect();
        section(ui, &mut ry, &trf("Paired devices ({})", &[&devices.len()]));
        let rw = ui.button_width(&tr("Remove")).max(70.0);
        for d in devices {
            ui.label(ui.at(right, 0.0, right.w - rw - 8.0, ry, 22.0), d.name.trim_start_matches("Headset · "), 12.5, Font::Regular, t.ink);
            if ui.button(ui.at(right, right.w - rw, rw, ry - 1.0, 22.0), &tr("Remove"), ButtonKind::Ghost) {
                ctx.xr.cmds.push(Cmd::Revoke(d.id.clone()));
            }
            ry += 26.0;
        }
        ry += 12.0;
        section(ui, &mut ry, &tr("If the headset cannot connect"));
        let mut tips: Vec<String> = info.notes.clone();
        tips.push(tr("Both must be on the same Wi-Fi; guest networks often keep devices apart — use the main network or the USB cable."));
        tips.push(tr("A firewall may block the port: allow ModelDive for incoming connections."));
        tips.push(tr("Vision Pro: Safari has VR but no live passthrough yet; “View in your room” shows a still copy of the scene with AR Quick Look."));
        for s in tips {
            let h = ui.paragraph(Rect::new(right.x, ry, right.w, 80.0), &format!("• {s}"), 12.0, Font::Regular, t.muted);
            ry += h + 4.0;
        }
    }
}
