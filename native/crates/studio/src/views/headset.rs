//! Headset: open the 3-D Live views in any WebXR headset (Meta Quest, Vision Pro, Android XR,
//! Pico, PC VR) or a second browser. One switch; pair by scanning the QR code or typing the
//! 6-digit code; the links the headset can use (Wi-Fi/Ethernet, USB cable, Thunderbolt Bridge),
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

    /// Headset mode off: the way in is the first thing on the page. One press turns it on over
    /// Wi-Fi, and the QR code and the number take its place.
    fn wifi_start(&self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, toggle: &mut bool) -> Rect {
        let t = ui.theme.clone();
        let text = tr("Headset and computer on the same network: scan the QR code or open the link, then type the code. No cable, nothing to install.");
        let go = tr("Turn on with Wi-Fi");
        let gw = (ui.button_width(&go) + 32.0).max(200.0);
        let side = r.w >= gw + 400.0;
        let tw = (r.w - 88.0 - if side { gw + 34.0 } else { 14.0 }).max(80.0);
        let th = ui.text.wrap(&text, tw, 12.5, Font::Regular, ui.canvas.scale).len().max(1) as f32 * 18.0;
        let head = 56.0 + th;
        let card = Rect::new(r.x, r.y, r.w, head + if side { 0.0 } else { 58.0 });
        ui.canvas.fill_round_rect(card, 14.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.10 }));
        ui.canvas.stroke_round_rect(card, 14.0, 2.0, t.series);
        let ic = ui.at(card, 18.0, 52.0, card.y + (head - 52.0) * 0.5, 52.0);
        ui.canvas.fill_round_rect(ic, 13.0, t.series);
        draw_wifi(ui, ic, Color::WHITE);
        ui.label(ui.at(card, 88.0, tw, card.y + 14.0, 24.0), &tr("Wi-Fi: the easiest way"), 17.0, Font::Bold, t.ink);
        ui.paragraph(ui.at(card, 88.0, tw, card.y + 41.0, th), &text, 12.5, Font::Regular, t.ink2);
        let b = if side { ui.at(card, card.w - gw - 18.0, gw, card.y + (card.h - 46.0) * 0.5, 46.0) } else { Rect::new(card.x + 18.0, card.bottom() - 60.0, card.w - 36.0, 46.0) };
        if ui.button(b, &go, ButtonKind::Primary) {
            ctx.xr.settings.lan = true;
            *toggle = true;
        }
        card
    }

    fn copy(&mut self, ui: &mut Ui, r: Rect, what: &str, text: &str) {
        let label = if self.copied.as_ref().is_some_and(|(w, t)| w == what && ui.input.time - t < 1.5) { tr("Copied") } else { tr("Copy") };
        if ui.button(r, &label, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(text.to_string());
            self.copied = Some((what.to_string(), ui.input.time));
        }
    }
}

/// The Wi-Fi sign: a dot and three arcs over it.
fn draw_wifi(ui: &mut Ui, r: Rect, c: Color) {
    let (cx, cy, u) = (r.x + r.w * 0.5, r.y + r.h * 0.74, r.w / 34.0);
    ui.canvas.fill_circle(cx, cy, 2.4 * u, c);
    for k in 1..=3 {
        let rad = (k as f32 * 5.2 + 1.2) * u;
        let at = |i: i32| {
            let a = (-135.0 + 90.0 * i as f32 / 10.0).to_radians();
            (cx + rad * a.cos(), cy + rad * a.sin())
        };
        for i in 0..10 {
            let (p, q) = (at(i), at(i + 1));
            ui.canvas.line(p.0, p.1, q.0, q.1, (2.4 * u).max(1.2), c);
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
                "Headset view: headset mode is on ({}). The pairing code is shown in the window ({} s left). {} viewer(s) connected: {}. {} paired device(s). Links: {}. USB: {}.",
                if i.https { "HTTPS on the network" } else { "HTTP only" },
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
            A::new("rooms", mark("Manage saved AR rooms"), "Saved AR room layouts (where each model sits in a real room, scale, turn, locks, shelf, anchor handle): list them, or delete, rename, undo the last save, export to a file or import from one.").str("op", "list (default), delete, rename, undo, export or import.").str("name", "The room.").str("to", "New name (rename).").path("file", "File to export to or import from.").bool("overwrite", "Export over a file that exists."),
            A::new("new_code", mark("Make a new pairing code"), "Make a new pairing code and QR link (the old one stops working). A code also expires after ten minutes and after five wrong tries (the QR link lasts the ten minutes)."),
            A::new("revoke", mark("Remove a paired headset"), "Remove a paired headset: its token is revoked and it is disconnected within seconds.").str("device", "The device id (from the view's data: running.paired_devices[].id).").req(),
            A::new("status", mark("Headset status"), "Headset mode in words and data: links (URLs per network interface, USB devices and forwarding, mDNS, RDMA), connected viewers with link, latency and frame rate, and paired devices. The pairing code itself is in the data (running.pair_code) only for callers that hold the modify and run scopes.").read_only(),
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
                    "export" => file.ok_or_else(|| "file?".to_string()).and_then(|f| rooms::export(name, &f, args.get("overwrite").and_then(Json::as_bool).unwrap_or(false)).map(|_| format!("exported to {}", f.display()))),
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
        let info = ctx.xr.info.clone().map(|i| if ctx.hide.pairing { Arc::new(i.without_pairing()) } else { i });
        let accent = t.palette[2];
        let mut toggle_xr = false;

        // Top Tonal Headset Control Strip.
        let ctrl_r = if on { Rect::new(r.x, r.y, r.w, 50.0) } else { self.wifi_start(ui, ctx, r, &mut toggle_xr) };
        if on {
            ui.canvas.fill_round_rect(ctrl_r, 10.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(ctrl_r, 10.0, 1.0, t.good.with_alpha(0.55));
            }
            let ch = ctrl_r.pad(14.0, 10.0, 14.0, 10.0);
            let sw = ui.button_width(&tr("Turn off")).max(102.0);
            if ui.button(ui.at(ch, 0.0, sw, ch.y, 30.0), &tr("Turn off"), ButtonKind::Normal) {
                toggle_xr = true;
            }
            let (st_txt, st_col, st_live) = match (&info, &ctx.xr.error) {
                (_, Some(e)) => (format!("⚠ {e}"), t.critical, false),
                (Some(i), _) => (trf("Live · {} · {} watching", &[&if i.https { tr("HTTPS") } else { tr("HTTP") }, &i.peers.len()]), t.good, true),
                (None, _) => (tr("Starting WebXR server…"), t.muted, false),
            };
            let sp_w = (ui.text_width(&st_txt, 11.5, Font::Medium) + 26.0).min((ch.w - sw - 16.0).max(80.0));
            let sp_r = ui.at(ch, sw + 12.0, sp_w, ch.y + 3.0, 24.0);
            ui.canvas.fill_round_rect(sp_r, 12.0, st_col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
            let dot = ui.at(sp_r, 9.0, 7.0, sp_r.y + 8.5, 7.0);
            ui.canvas.fill_circle(dot.x + 3.5, dot.y + 3.5, 3.2, if st_live { st_col } else { st_col.with_alpha(0.55) });
            ui.label(ui.at(sp_r, 20.0, (sp_r.w - 26.0).max(20.0), sp_r.y, sp_r.h), &st_txt, 11.5, Font::Medium, st_col);
            if let Some(i) = &info {
                let nw = ui.button_width(&tr("New code")).max(96.0);
                if ch.w > sw + sp_w + nw + 36.0 {
                    if ui.button(ui.at(ch, ch.w - nw, nw, ch.y + 1.0, 28.0), &tr("New code"), ButtonKind::Ghost) {
                        ctx.xr.cmds.push(Cmd::NewCode);
                    }
                    let mdns_lbl = if i.mdns.0 { "mDNS active" } else { "mDNS off" };
                    let mw = ui.text_width(mdns_lbl, 11.0, Font::Medium) + 18.0;
                    if ch.w > sw + sp_w + nw + mw + 48.0 {
                        let mr = ui.at(ch, ch.w - nw - mw - 10.0, mw, ch.y + 3.0, 24.0);
                        ui.canvas.fill_round_rect(mr, 12.0, t.inset);
                        ui.label_center(mr, mdns_lbl, 11.0, Font::Medium, if i.mdns.0 { t.ink2 } else { t.muted });
                    }
                }
            }
        }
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

                let mut y = hero.bottom() + 16.0;
                // 3-Step Visual Setup Cards.
                ui.label(Rect::new(a.x, y, col_w, 18.0), &tr("How to connect in 3 steps").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 22.0;
                let steps = [
                    ("1", tr("Turn on headset mode"), tr("Click Turn on above to start a local encrypted WebXR room on your Wi-Fi."), t.series),
                    ("2", tr("Scan QR or enter 6-digit code"), tr("Open your headset's browser, scan the QR code, or type the short local URL."), t.palette[2]),
                    ("3", tr("Walk, pinch & inspect in 3-D"), tr("Press Enter VR or AR. Trigger/pinch chooses layers & tokens; left stick walks, right turns."), t.good),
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
                    if t.high_contrast {
                        ui.canvas.stroke_round_rect(cr, 10.0, 1.0, t.border);
                    }
                    let badge_r = ui.at(cr, 12.0, 24.0, cr.y + 12.0, 24.0);
                    ui.canvas.fill_round_rect(badge_r, 12.0, col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                    ui.label_center(badge_r, num, 11.5, Font::Bold, *col);
                    ui.label(ui.at(cr, 44.0, (cr.w - 56.0).max(40.0), cr.y + 14.0, 18.0), title, 12.5, Font::Bold, t.ink);
                    ui.paragraph(ui.at(cr, 12.0, (cr.w - 24.0).max(60.0), cr.y + 44.0, cr.h - 50.0), desc, 11.5, Font::Regular, t.ink2);
                }
                y += if cols == 3 { ch_card } else { 3.0 * ch_card + 2.0 * gap } + 12.0;

                // The cable, as a quiet second choice.
                let usb_r = Rect::new(a.x, y, col_w, 30.0);
                ui.paragraph(ui.at(usb_r, 14.0, (usb_r.w - 28.0).max(60.0), usb_r.y + 4.0, 34.0), &tr("Or with a USB cable: turn on the headset's developer mode once, then open http://localhost:47801 in it.").replace("47801", &ctx.xr.settings.local_port.to_string()), 11.5, Font::Regular, t.muted);

                // Unified Standard Headset Guide & Controls Card.
                let guide_y = usb_r.bottom() + 12.0;
                let guide_r = Rect::new(a.x, guide_y, col_w, 128.0);
                ui.canvas.fill_round_rect(guide_r, 10.0, t.surface);
                if t.high_contrast {
                    ui.canvas.stroke_round_rect(guide_r, 10.0, 1.0, t.border);
                }
                let gi = guide_r.inset(14.0);
                ui.label(Rect::new(gi.x, gi.y, gi.w, 18.0), "STANDARD HEADSET GUIDE (QUEST 3 / 3S · VISION PRO · PICO · ANDROID XR)", 10.5, Font::Bold, t.muted);
                let guide_lines = [
                    "• Wi-Fi: Open the HTTPS link in the headset browser → Advanced → Proceed (once) → enter 6-digit code → Enter VR or AR Passthrough.",
                    "• USB-C: Plug in with Developer Mode on → open http://localhost:47801 (zero latency, no certificate prompt).",
                    "• Controls: Left stick walks/flies · Right stick turns · Trigger or hand pinch selects layers, heads & tokens (two-way desktop sync).",
                    "• Best 3-D views: Live Galaxy, 3-D World, Model MRI, Embedding Space, and Attention — switch on desktop to update the headset live.",
                ];
                let mut gy = gi.y + 22.0;
                for line in &guide_lines {
                    let h = ui.paragraph(Rect::new(gi.x, gy, gi.w, 36.0), &line.replace("47801", &ctx.xr.settings.local_port.to_string()), 11.5, Font::Regular, t.ink2);
                    gy += h + 3.0;
                }
                (gy.max(guide_r.bottom())) - a.y + 16.0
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
        // Structured, scrollable 2-column card layout when Headset mode is ON (no empty full-height slabs).
        let mut new_code_clicked = false;
        let mut get_tool_clicked = false;
        let mut revoke_id: Option<String> = None;
        let qr_opt = self.qr_for(&info.pair_url);
        ui.scroll(id("headset-on-scroll"), rest_r, |ui, a| {
            let gap = 14.0;
            let stacked = a.w < 780.0;
            let left_w = if stacked { a.w } else { 312.0f32.min(a.w * 0.34) };
            let right_w = if stacked { a.w } else { (a.w - left_w - gap).max(260.0) };
            let left_x = if ui.state.rtl && !stacked { a.right() - left_w } else { a.x };
            let right_x = if stacked { a.x } else if ui.state.rtl { a.x } else { a.x + left_w + gap };

            // ---- Left Column: Pair Your Headset Card ----
            let qr_sz = (left_w - 60.0).clamp(160.0, 212.0);
            let fp_text = if !info.fingerprint.is_empty() {
                let fp: String = info.fingerprint.chars().take(16).collect::<Vec<_>>().chunks(4).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>().join(" ");
                Some(trf("The headset shows a certificate warning the first time: this computer made its own certificate (SHA-256 {}…). Choose Advanced → Continue once; or use the USB cable, which needs none.", &[&fp]))
            } else {
                None
            };
            let fp_lines = fp_text.as_deref().map(|s| ui.text.wrap(s, (left_w - 48.0).max(120.0), 11.0, Font::Regular, ui.canvas.scale).len().max(1)).unwrap_or(0);
            let fp_box_h = if fp_lines > 0 { fp_lines as f32 * 16.0 + 18.0 } else { 0.0 };
            let left_h = 18.0 + 22.0 + 10.0 + (qr_sz + 18.0) + 14.0 + 16.0 + 8.0 + 44.0 + 10.0 + 24.0 + 12.0 + 34.0 + (if fp_box_h > 0.0 { 12.0 + fp_box_h } else { 0.0 }) + 16.0;
            let left_card = Rect::new(left_x, a.y, left_w, left_h);
            ui.canvas.fill_round_rect(left_card, 12.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(left_card, 12.0, 1.0, t.border);
            }
            let lc = left_card.inset(16.0);
            let mut ly = lc.y;
            let by_wifi = info.urls.first().is_some_and(|u| u.0 == "wifi");
            ui.label(Rect::new(lc.x, ly, lc.w, 20.0), &tr("Scan with the headset"), 13.5, Font::Bold, t.ink);
            if by_wifi {
                let tw = ui.text_width("Wi-Fi", 11.0, Font::Bold) + 34.0;
                let tag = ui.at(lc, lc.w - tw, tw, ly - 1.0, 22.0);
                ui.canvas.fill_round_rect(tag, 11.0, t.series);
                draw_wifi(ui, ui.at(tag, 6.0, 18.0, tag.y + 2.0, 18.0), Color::WHITE);
                ui.label(ui.at(tag, 25.0, tag.w - 28.0, tag.y, tag.h), "Wi-Fi", 11.0, Font::Bold, Color::WHITE);
            }
            ly += 28.0;

            // Clean centered QR frame (always white quiet-zone so cameras scan reliably in Dark & Light themes).
            let qr_box = Rect::new(lc.x + (lc.w - (qr_sz + 18.0)) * 0.5, ly, qr_sz + 18.0, qr_sz + 18.0);
            ui.canvas.fill_round_rect(qr_box, 10.0, Color::WHITE);
            if let Some(q) = &qr_opt {
                draw_qr(ui, q, qr_box.inset(9.0));
            }
            ly = qr_box.bottom() + 14.0;

            // Styled 6-digit pairing code tiles.
            ui.label_center(Rect::new(lc.x, ly, lc.w, 16.0), &tr("or type this code"), 11.5, Font::Medium, t.muted);
            ly += 20.0;
            let digits: Vec<char> = info.code.chars().filter(|c| !c.is_whitespace()).collect();
            let dcount = digits.len().max(1);
            let dgap = 8.0;
            let dw = ((lc.w - dgap * (dcount as f32 - 1.0)) / dcount as f32).min(48.0);
            let dtot = dw * dcount as f32 + dgap * (dcount as f32 - 1.0);
            let dx0 = lc.x + (lc.w - dtot) * 0.5;
            for (di, ch) in digits.iter().enumerate() {
                let dr = Rect::new(dx0 + di as f32 * (dw + dgap), ly, dw, 42.0);
                ui.canvas.fill_round_rect(dr, 8.0, t.inset);
                ui.label_center(dr, &ch.to_string(), 22.0, Font::Mono, t.ink);
            }
            ly += 50.0;

            // Expiry + New code row.
            let nw = ui.button_width(&tr("New code")).max(84.0);
            ui.label(Rect::new(lc.x, ly + 3.0, (lc.w - nw - 8.0).max(40.0), 18.0), &trf("New code in {} min", &[&info.code_seconds.div_ceil(60)]), 11.5, Font::Regular, t.muted);
            if ui.button(Rect::new(lc.right() - nw, ly, nw, 24.0), &tr("New code"), ButtonKind::Ghost) {
                new_code_clicked = true;
            }
            ly += 34.0;

            // Primary URL pill with 1-click Copy.
            let first_url = info.urls.first().map(|u| u.2.clone()).unwrap_or_else(|| info.local_url.clone());
            let url_pill = Rect::new(lc.x, ly, lc.w, 34.0);
            ui.canvas.fill_round_rect(url_pill, 8.0, t.inset);
            let cp_w = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(58.0);
            let url_r = ui.at(url_pill, 10.0, (url_pill.w - cp_w - 18.0).max(60.0), url_pill.y, url_pill.h);
            ui.canvas.push_clip(url_r);
            ui.label(url_r, &first_url, 11.5, Font::Mono, t.ink);
            ui.canvas.pop_clip();
            self.copy(ui, ui.at(url_pill, url_pill.w - cp_w - 5.0, cp_w, url_pill.y + 5.0, 24.0), "primary-url", &first_url);
            ly = url_pill.bottom() + 12.0;

            if let Some(fp_s) = &fp_text {
                let fbox = Rect::new(lc.x, ly, lc.w, fp_box_h);
                ui.canvas.fill_round_rect(fbox, 8.0, t.chrome);
                ui.paragraph(fbox.inset(9.0), fp_s, 11.0, Font::Regular, t.muted);
            }

            // ---- Right Column: Modular Cards ----
            let mut ry = if stacked { left_card.bottom() + gap } else { a.y };

            // Card 1: Connection Links (clean aligned rows + USB status).
            let rows: Vec<(String, String, String)> = info
                .urls
                .iter()
                .map(|(k, iface, u)| (tr(crate::xr::links::link_label(k)), iface.clone(), u.clone()))
                .chain(std::iter::once((tr(crate::xr::links::link_label("usb")), String::new(), info.local_url.clone())))
                .chain(info.mdns_url.iter().map(|u| (tr("Name (mDNS)"), String::new(), u.clone())))
                .collect();
            let usb_status = if !info.adb {
                match info.getting {
                    crate::xr::links::GetTool::Idle => tr("USB: the cable needs Google's Android platform tools; without them, use the Wi-Fi link or the QR code"),
                    crate::xr::links::GetTool::Waiting => tr("Download it from the page that opened; ModelDive finds it in Downloads and sets it up by itself."),
                    crate::xr::links::GetTool::Refused => tr("The downloaded tool is not Google's or does not run, so it was not used. Download it again from Google's page."),
                }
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
                    .join("  ·  ")
            };
            let links_h = 16.0 + 22.0 + 8.0 + rows.len() as f32 * 40.0 + if info.adb { 26.0 } else { 40.0 } + 14.0;
            let links_card = Rect::new(right_x, ry, right_w, links_h);
            ui.canvas.fill_round_rect(links_card, 12.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(links_card, 12.0, 1.0, t.border);
            }
            let lc2 = links_card.inset(16.0);
            ui.label(Rect::new(lc2.x, lc2.y, lc2.w, 20.0), &tr("Links"), 13.5, Font::Bold, t.ink);
            let mut row_y = lc2.y + 28.0;
            let lbl_w = 112.0f32.min(lc2.w * 0.24);
            let easiest = tr("Easiest");
            for (i, (label, iface, url)) in rows.iter().enumerate() {
                // The links come best first; Wi-Fi leads when there is one, and is the one to take.
                let lead = i == 0 && info.urls.first().is_some_and(|u| u.0 == "wifi");
                let iface = if lead { &easiest } else { iface };
                let rr = Rect::new(lc2.x, row_y, lc2.w, 34.0);
                ui.canvas.fill_round_rect(rr, 8.0, if lead { t.series.with_alpha(if t.dark { 0.22 } else { 0.10 }) } else { t.inset });
                if lead {
                    ui.canvas.stroke_round_rect(rr, 8.0, 1.5, t.series);
                }
                ui.label(ui.at(rr, 10.0, lbl_w, rr.y, rr.h), label, 12.0, if lead { Font::Bold } else { Font::Medium }, if lead { t.ink } else { t.ink2 });
                let tag_w = if !iface.is_empty() && rr.w > 420.0 { ui.text_width(iface, 10.5, if lead { Font::Bold } else { Font::Regular }) + 16.0 } else { 0.0 };
                let u_w = (rr.w - lbl_w - cp_w - tag_w - 28.0).max(80.0);
                let u_r = ui.at(rr, lbl_w + 10.0, u_w, rr.y, rr.h);
                ui.canvas.push_clip(u_r);
                ui.label(u_r, url, 12.0, Font::Mono, t.ink);
                ui.canvas.pop_clip();
                if tag_w > 0.0 {
                    let tr_tag = ui.at(rr, rr.w - cp_w - tag_w - 10.0, tag_w, rr.y + 7.0, 20.0);
                    ui.canvas.fill_round_rect(tr_tag, 6.0, if lead { t.series } else { t.surface });
                    ui.label_center(tr_tag, iface, 10.5, if lead { Font::Bold } else { Font::Regular }, if lead { Color::WHITE } else { t.muted });
                }
                self.copy(ui, ui.at(rr, rr.w - cp_w - 6.0, cp_w, rr.y + 5.0, 24.0), &format!("u{i}"), url);
                row_y += 40.0;
            }
            if info.adb {
                ui.label(Rect::new(lc2.x, row_y + 2.0, lc2.w, 18.0), &usb_status, 11.5, Font::Regular, t.muted);
            } else {
                let get = tr("Get the cable tool");
                let gw = ui.button_width(&get);
                ui.paragraph(ui.at(lc2, 0.0, (lc2.w - gw - 12.0).max(80.0), row_y + 1.0, 34.0), &usb_status, 11.5, Font::Regular, t.muted);
                if ui.button(ui.at(lc2, lc2.w - gw, gw, row_y + 2.0, 28.0), &get, ButtonKind::Ghost) {
                    crate::views::serve::open_external_url(crate::xr::links::ADB_PAGE);
                    get_tool_clicked = true;
                }
            }
            ry = links_card.bottom() + gap;

            // Card 2: Side-by-side Watching Now & Paired Devices cards.
            let devices: Vec<_> = info.devices.iter().filter(|d| !d.revoked).collect();
            let half_split = right_w >= 540.0;
            let hw = if half_split { (right_w - gap) * 0.5 } else { right_w };
            let watch_rows_h = info.peers.len().max(1) as f32 * 26.0;
            let dev_rows_h = devices.len().max(1) as f32 * 28.0;
            let pair_h = (16.0 + 22.0 + 8.0 + watch_rows_h.max(dev_rows_h) + 16.0).max(86.0);

            let watch_card = Rect::new(right_x, ry, hw, pair_h);
            ui.canvas.fill_round_rect(watch_card, 12.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(watch_card, 12.0, 1.0, t.border);
            }
            let wc = watch_card.inset(16.0);
            ui.label(Rect::new(wc.x, wc.y, wc.w, 20.0), &trf("Watching now ({})", &[&info.peers.len()]), 13.0, Font::Bold, t.ink);
            let mut wy = wc.y + 28.0;
            if info.peers.is_empty() {
                ui.label(Rect::new(wc.x, wy, wc.w, 20.0), &tr("Nobody yet. Open the link in the headset's browser."), 11.5, Font::Regular, t.muted);
            } else {
                for p in &info.peers {
                    let mode = match p.mode.as_str() {
                        "immersive-vr" => tr("in VR"),
                        "immersive-ar" => tr("in AR"),
                        _ => tr("2-D page"),
                    };
                    let rtt = p.rtt_ms.map(|v| trf("{} ms", &[&(v.round() as i64)])).unwrap_or_else(|| "…".into());
                    let fps = p.fps.map(|v| trf("{} fps", &[&(v.round() as i64)])).unwrap_or_default();
                    let line = format!("● {} · {} · {} · {} {}", p.device.trim_start_matches("Headset · "), tr(crate::xr::links::link_label(&p.link)), mode, rtt, fps);
                    ui.label(Rect::new(wc.x, wy, wc.w, 20.0), line.trim(), 12.0, Font::Medium, t.good);
                    wy += 24.0;
                }
            }

            let dev_card = if half_split {
                Rect::new(right_x + hw + gap, ry, hw, pair_h)
            } else {
                Rect::new(right_x, watch_card.bottom() + gap, right_w, pair_h)
            };
            ui.canvas.fill_round_rect(dev_card, 12.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(dev_card, 12.0, 1.0, t.border);
            }
            let dc = dev_card.inset(16.0);
            ui.label(Rect::new(dc.x, dc.y, dc.w, 20.0), &trf("Paired devices ({})", &[&devices.len()]), 13.0, Font::Bold, t.ink);
            let mut dy = dc.y + 28.0;
            let rem_w = ui.button_width(&tr("Remove")).max(68.0);
            if devices.is_empty() {
                ui.label(Rect::new(dc.x, dy, dc.w, 20.0), "No paired headsets yet — enter the 6-digit code to pair.", 11.5, Font::Regular, t.muted);
            } else {
                for d in &devices {
                    ui.label(ui.at(dc, 0.0, (dc.w - rem_w - 8.0).max(40.0), dy, 22.0), d.name.trim_start_matches("Headset · "), 12.0, Font::Medium, t.ink);
                    if ui.button(ui.at(dc, dc.w - rem_w, rem_w, dy - 1.0, 24.0), &tr("Remove"), ButtonKind::Ghost) {
                        revoke_id = Some(d.id.clone());
                    }
                    dy += 28.0;
                }
            }
            ry = dev_card.bottom() + gap;

            // Card 3: Standard Headset Guide & Controls (Quest 3/3S · Vision Pro · Pico · Android XR).
            let guide_h = if right_w >= 560.0 { 164.0 } else { 226.0 };
            let guide_card = Rect::new(right_x, ry, right_w, guide_h);
            ui.canvas.fill_round_rect(guide_card, 12.0, t.surface);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(guide_card, 12.0, 1.0, t.border);
            }
            let gc = guide_card.inset(16.0);
            ui.label(Rect::new(gc.x, gc.y, gc.w, 20.0), "Quick Guide & Controls (Quest 3 / 3S · Vision Pro · Pico · Android XR)", 13.0, Font::Bold, t.ink);
            let mini_steps = [
                ("1", "Open Link", "Type the HTTPS link in your headset browser → Advanced → Proceed once.", t.series),
                ("2", "Pair & Enter", "Enter the 6-digit code, then press Enter VR or Enter AR (Passthrough).", t.palette[2]),
                ("3", "Walk & Pinch", "Left stick walks · Right stick turns · Trigger / pinch selects layers & tokens.", t.good),
            ];
            let mcols = if gc.w >= 520.0 { 3 } else { 1 };
            let mgap = 10.0;
            let mcw = (gc.w - mgap * (mcols - 1) as f32) / mcols as f32;
            let mch = if mcols == 3 { 78.0 } else { 52.0 };
            let my0 = gc.y + 28.0;
            for (i, (num, title, desc, col)) in mini_steps.iter().enumerate() {
                let mr = if mcols == 3 {
                    Rect::new(gc.x + i as f32 * (mcw + mgap), my0, mcw, mch)
                } else {
                    Rect::new(gc.x, my0 + i as f32 * (mch + 6.0), gc.w, mch)
                };
                ui.canvas.fill_round_rect(mr, 8.0, t.inset);
                let br = ui.at(mr, 10.0, 20.0, mr.y + 9.0, 20.0);
                ui.canvas.fill_round_rect(br, 10.0, col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                ui.label_center(br, num, 10.5, Font::Bold, *col);
                ui.label(ui.at(mr, 36.0, (mr.w - 44.0).max(40.0), mr.y + 10.0, 18.0), title, 12.0, Font::Bold, t.ink);
                ui.paragraph(ui.at(mr, 10.0, (mr.w - 20.0).max(60.0), mr.y + 34.0, (mr.h - 38.0).max(16.0)), desc, 11.0, Font::Regular, t.ink2);
            }
            let views_y = my0 + if mcols == 3 { mch + 10.0 } else { 3.0 * mch + 20.0 };
            ui.label(Rect::new(gc.x, views_y, gc.w, 18.0), "Best 3-D views: Live Galaxy · 3-D World · Model MRI · Embedding Space · Attention (updates live in sync)", 11.5, Font::Regular, t.muted);
            ry = guide_card.bottom() + gap;

            // Card 4: Compact Connection Troubleshooting card.
            let mut tips: Vec<String> = info.notes.iter().filter(|n| !n.starts_with("USB: adb")).cloned().collect();
            tips.push(tr("Both must be on the same Wi-Fi; guest networks often keep devices apart — use the main network or the USB cable."));
            tips.push(tr("A firewall may block the port: allow ModelDive for incoming connections."));
            tips.push(tr("Vision Pro: Safari has VR but no live passthrough yet; “View in your room” shows a still copy of the scene with AR Quick Look."));
            let tips_h: f32 = tips.iter().map(|s| ui.text.wrap(&format!("• {s}"), (right_w - 32.0).max(120.0), 11.5, Font::Regular, ui.canvas.scale).len().max(1) as f32 * 16.5 + 4.0).sum();
            let tr_card = Rect::new(right_x, ry, right_w, 16.0 + 22.0 + 6.0 + tips_h + 14.0);
            ui.canvas.fill_round_rect(tr_card, 12.0, t.chrome);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(tr_card, 12.0, 1.0, t.border);
            }
            let tc = tr_card.inset(16.0);
            ui.label(Rect::new(tc.x, tc.y, tc.w, 20.0), &tr("If the headset cannot connect"), 12.5, Font::Bold, t.ink2);
            let mut ty = tc.y + 26.0;
            for s in &tips {
                let h = ui.paragraph(Rect::new(tc.x, ty, tc.w, 60.0), &format!("• {s}"), 11.5, Font::Regular, t.muted);
                ty += h + 4.0;
            }
            ry = tr_card.bottom();
            ry.max(left_card.bottom()) - a.y + 16.0
        });
        if get_tool_clicked {
            ctx.xr.cmds.push(Cmd::GetTool);
        }
        if new_code_clicked {
            ctx.xr.cmds.push(Cmd::NewCode);
        }
        if let Some(id) = revoke_id {
            ctx.xr.cmds.push(Cmd::Revoke(id));
        }
    }
}
