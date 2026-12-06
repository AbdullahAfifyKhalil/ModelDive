//! Headset: open the 3-D Live views in any WebXR headset (Meta Quest, Vision Pro, Android XR,
//! Pico, PC VR) or a second browser. One switch; pair by scanning the QR code or typing the
//! 4-digit code; the links the headset can use (Wi-Fi/Ethernet, USB cable, Thunderbolt Bridge),
//! who is watching (link, latency, frame rate) and the paired devices, removable at any time.

use std::sync::Arc;

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Ui};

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
        let mut y = r.y;
        let sw = ui.button_width(&tr("Turn off")).max(ui.button_width(&tr("Turn on"))).max(96.0);
        if ui.button(ui.at(r, 0.0, sw, y, 30.0), &if on { tr("Turn off") } else { tr("Turn on") }, if on { ButtonKind::Normal } else { ButtonKind::Primary }) {
            ctx.xr.settings.on = !on;
            ctx.xr.error = None;
        }
        let info = ctx.xr.info.clone();
        let status = match (&info, &ctx.xr.error) {
            (_, Some(e)) if on => (format!("⚠ {e}"), t.critical),
            (Some(i), _) => (trf("● On · {} · {} watching", &[&if i.https { tr("HTTPS on the network") } else { tr("HTTP only") }, &i.peers.len()]), t.good),
            (None, _) if on => (tr("Starting…"), t.muted),
            _ => (tr("○ Off"), t.muted),
        };
        ui.label(ui.at(r, sw + 14.0, (r.w - sw - 14.0).max(80.0), y, 30.0), &status.0, 13.0, Font::Medium, status.1);
        y += 44.0;
        let Some(info) = info else {
            let steps = [
                tr("1. Turn on headset mode."),
                tr("2. In the headset, open the browser and scan the QR code (or type the link and the 4-digit code)."),
                tr("3. Press Enter VR or Enter passthrough AR. Point and pull the trigger (or pinch) to choose a layer, head or token; grab empty space to move the model; use two hands to scale it; the left stick walks, the right stick turns."),
                tr("With a USB cable (Quest, Android XR): turn on developer mode in the headset once; the app forwards the port by itself, then open http://localhost:47801 in the headset."),
            ];
            for s in steps {
                let h = ui.paragraph(Rect::new(r.x, y, r.w.min(720.0), 200.0), &s, 13.0, Font::Regular, t.ink2);
                y += h + 8.0;
            }
            return;
        };
        // The pairing column: QR, code, link.
        let col = r.w.min(300.0);
        let (left, right) = ui.lead(Rect::new(r.x, y, r.w, r.bottom() - y), col);
        let right = right.pad(if ui.state.rtl { 0.0 } else { 24.0 }, 0.0, if ui.state.rtl { 24.0 } else { 0.0 }, 0.0);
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
