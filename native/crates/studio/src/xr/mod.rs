//! Headset (XR) mode (ROADMAP 6k): the app's 3-D scene, selection and playback, live in any
//! WebXR browser — Meta Quest Browser, Android XR Chrome, Pico, Vision Pro Safari, PC VR in
//! desktop Chromium/Firefox — and in a plain browser as a 2-D view. No native headset app: the
//! app serves its own page (`client/`, hand-written JS + WebGL 2), pairs devices by QR code or a
//! 6-digit code, and keeps everyone in step over a WebSocket.
//!
//! - `scene` — the shared scene (nodes, edges, timeline) and its deltas: the open protocol.
//! - `hub` — the ordered stream of scene and state changes, peers, resync.
//! - `server` — HTTPS (LAN) + HTTP (localhost/USB), pairing, WebSocket, USDZ.
//! - `ws`, `qr`, `tls`, `links` (addresses, USB/adb, mDNS, RDMA status), `usdz`.
//!
//! The studio runs it (`Studio::xr_tick`): each tick the current view's `View::scene` (or a
//! layer tower for views without one) and the Workspace selection are published; headsets'
//! selections arrive as catalog calls (`workspace.set`, `views.open`) with their own token.

pub mod circuits;
pub mod data_rooms;
pub mod facade;
pub mod families;
pub mod halls;
pub mod net_scene;
pub mod hub;
pub mod labels;
pub mod lessons;
pub mod links;
pub mod qr;
pub mod query;
pub mod rooms;
pub mod scene;
pub mod server;
pub mod spaces;
pub mod tls;
pub mod usdz;
pub mod ws;

use std::sync::Arc;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use crate::catalog::clients::{Client, Clients};
use crate::catalog::confirm::Gate;
use crate::catalog::owner::Handle;

/// Default ports: HTTPS on the network, HTTP on this computer (and the USB cable).
pub const LAN_PORT: u16 = 47800;
pub const LOCAL_PORT: u16 = 47801;

/// What is kept between launches (`<settings>/xr.json`): on or off, ports.
#[derive(Clone, Debug, PartialEq)]
pub struct XrSettings {
    pub on: bool,
    pub lan_port: u16,
    pub local_port: u16,
    /// Serve the network side over HTTPS (needed for WebXR off localhost).
    pub https: bool,
    /// Listen on the network at all (off: this computer and USB only).
    pub lan: bool,
}

impl Default for XrSettings {
    fn default() -> Self {
        XrSettings { on: false, lan_port: LAN_PORT, local_port: LOCAL_PORT, https: true, lan: true }
    }
}

impl XrSettings {
    fn path() -> std::path::PathBuf {
        crate::settings::dir().join("xr.json")
    }
    pub fn load() -> XrSettings {
        let d = XrSettings::default();
        let Ok(t) = std::fs::read_to_string(XrSettings::path()) else { return d };
        let Ok(j) = Json::parse(&t) else { return d };
        let port = |k: &str, v: u16| j.get(k).and_then(Json::as_i64).filter(|p| (1024..65536).contains(p)).map(|p| p as u16).unwrap_or(v);
        XrSettings { on: j.get("on").and_then(Json::as_bool).unwrap_or(false), lan_port: port("lan_port", d.lan_port), local_port: port("local_port", d.local_port), https: j.get("https").and_then(Json::as_bool).unwrap_or(true), lan: j.get("lan").and_then(Json::as_bool).unwrap_or(true) }
    }
    pub fn save(&self) {
        let j = obj! { "on" => self.on, "lan_port" => self.lan_port, "local_port" => self.local_port, "https" => self.https, "lan" => self.lan };
        let _ = std::fs::create_dir_all(crate::settings::dir());
        let _ = std::fs::write(XrSettings::path(), j.to_pretty());
    }
}

/// What views ask of the running headset mode (the Headset view's buttons, its actions).
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    NewCode,
    /// Look in Downloads for the USB cable's tool (its page was opened).
    GetTool,
    Revoke(String),
    Forget(String),
}

/// The headset mode as the views see it (in `Ctx`).
#[derive(Default)]
pub struct XrCtx {
    pub settings: XrSettings,
    /// As last written to disk.
    pub saved: XrSettings,
    /// Loaded from disk once.
    pub loaded: bool,
    pub cmds: Vec<Cmd>,
    pub info: Option<Arc<Info>>,
    pub error: Option<String>,
    /// The weights on the fronts of the file's building.
    pub reading: facade::Reading,
}

/// A snapshot of the running headset mode for the Headset view and its `data()`.
#[derive(Clone, Debug, Default)]
pub struct Info {
    pub https: bool,
    pub lan_port: Option<u16>,
    pub local_port: u16,
    /// (link kind, interface, URL) for each address a headset can use.
    pub urls: Vec<(&'static str, String, String)>,
    pub local_url: String,
    pub mdns_url: Option<String>,
    /// The link the QR code opens (pairs at once).
    pub pair_url: String,
    pub code: String,
    pub code_seconds: u64,
    pub fingerprint: String,
    pub usb: Vec<links::UsbDevice>,
    pub adb: bool,
    pub getting: links::GetTool,
    pub mdns: (bool, String),
    pub rdma: Option<bool>,
    pub peers: Vec<hub::Peer>,
    pub devices: Vec<Client>,
    pub notes: Vec<String>,
    pub seq: u64,
    pub scene_nodes: usize,
    pub scene_source: String,
}

impl Info {
    /// The same, with nothing a device could pair with.
    pub fn without_pairing(&self) -> Info {
        Info { code: self.code.chars().map(|_| '•').collect(), pair_url: self.pair_url.split("#pair=").next().unwrap_or_default().to_string(), ..self.clone() }
    }

    /// As data. The pairing code is not in it: whoever may have it gets it from the catalog
    /// (`catalog::owner`).
    pub fn to_json(&self) -> Json {
        obj! {
            "https" => self.https,
            "lan_port" => self.lan_port,
            "local_port" => self.local_port,
            "urls" => Json::Array(self.urls.iter().map(|(k, i, u)| obj! { "link" => *k, "interface" => i.as_str(), "url" => u.as_str() }).collect()),
            "local_url" => self.local_url.as_str(),
            "mdns_url" => self.mdns_url.clone(),
            "pair_code_seconds" => self.code_seconds,
            "certificate_sha256" => self.fingerprint.as_str(),
            "usb" => Json::Array(self.usb.iter().map(|d| obj! { "serial" => d.serial.as_str(), "model" => d.model.as_str(), "state" => d.state.as_str(), "forwarded" => d.forwarded, "error" => d.error.clone() }).collect()),
            "adb_found" => self.adb,
            "mdns" => obj! { "active" => self.mdns.0, "note" => self.mdns.1.as_str() },
            "rdma_enabled" => self.rdma,
            "viewers" => Json::Array(self.peers.iter().map(hub::peer_json).collect()),
            "paired_devices" => Json::Array(self.devices.iter().map(|c| obj! { "id" => c.id.as_str(), "name" => c.name.as_str(), "revoked" => c.revoked, "last_used" => c.last_used }).collect()),
            "notes" => Json::Array(self.notes.iter().map(|n| Json::from(n.as_str())).collect()),
            "seq" => self.seq,
            "scene" => obj! { "source" => self.scene_source.as_str(), "nodes" => self.scene_nodes },
        }
    }
}

/// The running headset mode.
pub struct Xr {
    pub server: server::XrServer,
    pub usb: links::UsbWatch,
    pub mdns: links::Mdns,
    pub cert: Option<tls::Cert>,
    pub notes: Vec<String>,
    pub settings: XrSettings,
    clients: Arc<Clients>,
    last_scene: Instant,
    last_info: Instant,
    published_once: bool,
}

impl Xr {
    pub fn start(clients: Arc<Clients>, gate: Gate, handle: Option<Handle>, s: &XrSettings) -> Result<Xr, String> {
        let mut notes = Vec::new();
        let addrs = links::addresses();
        let mut names: Vec<String> = addrs.iter().map(|a| a.ip.to_string()).collect();
        names.push(links::local_name());
        names.push("localhost".into());
        names.push("127.0.0.1".into());
        let (mut cert, mut acceptor) = (None, None);
        let mut allow_lan = s.lan;
        if s.lan && s.https {
            match tls::ensure(&crate::settings::dir().join("secrets").join("xr"), &names).and_then(|c| tls::Acceptor::new(&c).map(|a| (c, a))) {
                Ok((c, a)) => {
                    cert = Some(c);
                    acceptor = Some(a);
                }
                Err(e) => {
                    // Fail closed: never silently downgrade LAN WebXR to cleartext HTTP on 0.0.0.0.
                    allow_lan = false;
                    notes.push(format!("HTTPS is off ({e}); LAN listener disabled for safety. Use USB (http://localhost) or disable HTTPS explicitly if you accept plaintext LAN traffic."));
                }
            }
        }
        let ca_pem = cert.as_ref().and_then(|c| std::fs::read_to_string(c.ca_pem()).ok());
        let server = server::XrServer::start(hub::Hub::new(), clients.clone(), gate, handle, server::Options { lan_port: allow_lan.then_some(s.lan_port), local_port: s.local_port, tls: acceptor, ca_pem })?;
        let usb = links::UsbWatch::start(server.local_port);
        if !usb.has_adb() {
            notes.push("USB: adb (Android platform tools) not found, or turned off with MODELDIVE_ADB=0; the cable link needs it.".into());
        }
        let port = server.lan_port.unwrap_or(server.local_port);
        let local = server.local_port.to_string();
        let mdns = links::Mdns::announce(&format!("ModelDive on {}", links::host_name()), port, &[("v", "1"), ("path", "/"), ("tls", if server.https { "1" } else { "0" }), ("local", &local)]);
        Ok(Xr { server, usb, mdns, cert, notes, settings: s.clone(), clients, last_scene: Instant::now() - Duration::from_secs(10), last_info: Instant::now() - Duration::from_secs(10), published_once: false })
    }

    pub fn hub(&self) -> &Arc<hub::Hub> {
        &self.server.hub
    }

    pub fn stop(&self) {
        self.server.stop();
    }

    /// Publish now? (30 Hz while a model is actively running & someone watches; 16 Hz idle-watching; 1 Hz otherwise.)
    pub fn due(&mut self, busy: bool) -> bool {
        let watching = !self.server.hub.peers().is_empty();
        let every = if watching && busy {
            Duration::from_millis(16)
        } else if watching {
            Duration::from_millis(16)
        } else {
            Duration::from_secs(1)
        };
        if self.last_scene.elapsed() >= every || !self.published_once {
            self.last_scene = Instant::now();
            self.published_once = true;
            return true;
        }
        false
    }

    pub fn info_due(&mut self) -> bool {
        if self.last_info.elapsed() >= Duration::from_millis(400) {
            self.last_info = Instant::now();
            return true;
        }
        false
    }

    pub fn apply(&self, cmd: &Cmd) {
        match cmd {
            Cmd::NewCode => self.server.pairing.rotate(),
            Cmd::GetTool => self.usb.get_tool(),
            Cmd::Revoke(id) => {
                let _ = self.clients.revoke(id);
            }
            Cmd::Forget(id) => {
                let _ = self.clients.forget(id);
            }
        }
    }

    pub fn info(&self) -> Info {
        let s = &self.server;
        let (code, secret, secs) = s.pairing.current();
        let scheme = if s.https { "https" } else { "http" };
        let urls: Vec<(&'static str, String, String)> = match s.lan_port {
            Some(p) => links::addresses().into_iter().map(|a| (a.kind, a.interface.clone(), format!("{scheme}://{}:{p}/", a.ip))).collect(),
            None => Vec::new(),
        };
        let local_url = format!("http://localhost:{}/", s.local_port);
        let base = urls.first().map(|u| u.2.clone()).unwrap_or_else(|| local_url.clone());
        let mdns_url = s.lan_port.filter(|_| self.mdns.active).map(|p| format!("{scheme}://{}:{p}/", links::local_name()));
        let scene = s.hub.scene();
        s.usb.store(self.usb.any_forwarded(), std::sync::atomic::Ordering::Relaxed);
        Info {
            https: s.https,
            lan_port: s.lan_port,
            local_port: s.local_port,
            urls,
            local_url,
            mdns_url,
            pair_url: format!("{base}#pair={secret}"),
            code,
            code_seconds: secs,
            fingerprint: self.cert.as_ref().map(|c| c.fingerprint.clone()).unwrap_or_default(),
            usb: self.usb.devices.lock().map(|d| d.clone()).unwrap_or_default(),
            adb: self.usb.has_adb(),
            getting: self.usb.getting.lock().map(|g| *g).unwrap_or_default(),
            mdns: (self.mdns.active, self.mdns.note.clone()),
            rdma: rdma_cached(),
            peers: s.hub.peers(),
            devices: self.clients.list().into_iter().filter(|c| c.name.starts_with("Headset · ")).collect(),
            notes: self.notes.clone(),
            seq: s.hub.seq(),
            scene_nodes: scene.nodes.len(),
            scene_source: scene.source,
        }
    }
}

fn rdma_cached() -> Option<bool> {
    static R: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *R.get_or_init(links::rdma_status)
}

impl Drop for Xr {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Both of the app's themes as hex colours for the page (structure, data, selection, ramps).
pub fn theme_json() -> Json {
    static T: std::sync::OnceLock<Json> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let hex = |c: modeldive_ui::Color| Json::from(format!("#{:02x}{:02x}{:02x}", (c.r.clamp(0.0, 1.0) * 255.0) as u8, (c.g.clamp(0.0, 1.0) * 255.0) as u8, (c.b.clamp(0.0, 1.0) * 255.0) as u8));
        let one = |t: modeldive_ui::Theme| {
            obj! {
                "page" => hex(t.page), "surface" => hex(t.surface), "ink" => hex(t.ink), "muted" => hex(t.muted), "border" => hex(t.border),
                "series" => hex(t.series), "series_strong" => hex(t.series_strong), "selection" => hex(t.selection),
                "good" => hex(t.good), "warning" => hex(t.warning), "critical" => hex(t.critical),
                "palette" => Json::Array(t.palette.iter().map(|c| hex(*c)).collect()),
                "diverge" => Json::Array(t.diverge.iter().map(|c| hex(*c)).collect()),
            }
        };
        obj! { "light" => one(modeldive_ui::Theme::light()), "dark" => one(modeldive_ui::Theme::dark()) }
    })
    .clone()
}

/// The state every viewer shares (besides the scene).
pub fn state_json(ctx: &crate::Ctx, view: &str) -> Json {
    let ws = &ctx.ws;
    obj! {
        "view" => view,
        // The page changes its words when this changes.
        "lang" => crate::lang::code(),
        // The app's appearance (0 system, 1 light, 2 dark): the page follows it.
        "appearance" => ctx.settings.appearance,
        // Which of the two palettes the app's own scenes are coloured with now.
        "dark" => modeldive_ui::scene::shown_dark(),
        // Text on parts in 3-D: all / hover / off (`xr::labels`; the desktop reads the same).
        "labels" => labels::name(),
        // The app's palettes (`app.theme`), so the page styles itself from the same colours.
        "theme" => theme_json(),
        "model" => ctx.model.as_ref().map(|m| m.name()),
        // The name to show: an example has one of its own, a file goes by its name without the ending.
        "model_title" => ctx.model.as_ref().map(|m| crate::examples::of(&m.path.display().to_string()).map_or_else(|| { let n = m.name(); [".onnx", ".pt", ".pth", ".gguf", ".safetensors"].iter().find_map(|e| n.strip_suffix(e)).map(str::to_string).unwrap_or(n) }, |e| e.name.to_string())),
        // What kind of model it is, in words ("Picture classifier"), so the headset can say it.
        "kind" => ctx.model.as_ref().map(|m| crate::examples::of(&m.path.display().to_string()).map_or_else(|| crate::lang::tr_dyn(m.kind.title()), |e| crate::lang::tr_dyn(e.kind))),
        // Saved with a room, so reopening it pre-warms the same file (round six).
        "model_path" => ctx.model.as_ref().map(|m| m.path.display().to_string()),
        "layer" => ws.layer,
        "head" => ws.head,
        "token" => ws.token,
        "unit" => ws.unit,
        "views" => Json::Array(ctx.views_here.iter().map(|v| Json::from(*v)).collect()),
        "view_hints" => Json::Array(ctx.hints_here.iter().map(|v| Json::from(crate::lang::tr_dyn(v))).collect()),
        // What an example model does, in a sentence.
        "about" => ctx.model.as_ref().and_then(|m| crate::examples::of(&m.path.display().to_string())).map(|e| crate::lang::tr_dyn(e.about)),
        "view_labels" => Json::Array(ctx.views_here.iter().map(|v| Json::from(crate::lang::tr_dyn(v))).collect()),
    }
}

/// The current view's actions, as the headset's menu lists them (each one is a catalog call
/// `view.<slug>.<name>`; the app checks the device's scopes and asks for confirmation as usual).
pub fn actions_json(v: &dyn crate::views::View) -> Json {
    let slug = crate::catalog::slug(v.name());
    Json::Array(
        v.actions()
            .iter()
            .take(40)
            .map(|a| {
                obj! {
                    "name" => format!("view.{slug}.{}", a.name),
                    "label" => crate::lang::tr(a.label),
                    "read_only" => a.read_only,
                    "long" => a.long,
                    "params" => Json::Array(a.params.iter().map(|p| { let mut j = p.schema(); j.remove("description"); j.insert("hint", p.description.chars().take(60).collect::<String>()); j.insert("name", p.name); j.insert("required", p.required); j }).collect()),
                }
            })
            .collect(),
    )
}

/// The sizes a text scene is drawn with (0: the file does not say).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextDims {
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub head_dim: usize,
}

/// Those sizes from the config, else the GGUF metadata, else (the layers) the tensor names.
pub fn text_dims(source: &dyn modeldive_core::Source) -> TextDims {
    let (cfg, meta) = (source.config(), source.metadata());
    let d = modeldive_analysis::anatomy::dimensions(&cfg, &meta);
    let num = |keys: &[&str]| keys.iter().find_map(|k| cfg.get(k).or_else(|| cfg.at(&["text_config", k])).and_then(Json::as_i64));
    let size = |v: Option<i64>| v.filter(|v| *v > 0).map(|v| v as usize);
    let gguf = |k: &str| meta.get("general.architecture").and_then(Json::as_str).and_then(|a| meta.get(&format!("{a}.{k}"))).and_then(Json::as_i64);
    let named = || source.tensors().iter().filter_map(|t| halls::layer_of(&t.name)).max().map(|m| m + 1);
    let heads = size(d.heads).unwrap_or(0);
    let hidden = size(d.width).unwrap_or(0);
    TextDims {
        layers: size(d.layers.or_else(|| num(&["n_layers", "block_count"]))).or_else(named).unwrap_or(12),
        heads,
        kv_heads: size(d.kv_heads.or_else(|| num(&["n_head_kv"]))).unwrap_or(heads),
        hidden,
        head_dim: size(num(&["head_dim"]).or_else(|| gguf("attention.key_length"))).unwrap_or(hidden.checked_div(heads).unwrap_or(0)),
    }
}

/// A scene for any open model: its layers (count and heads from the config).
pub fn fallback_scene(ctx: &crate::Ctx, view: &str) -> scene::Scene {
    let Some(m) = ctx.model.as_ref() else {
        return scene::Scene { source: view.into(), style: "empty".into(), title: crate::lang::tr("No model open"), ..Default::default() };
    };
    // Every page without a scene of its own shows the model itself: its file as a building whose
    // fronts are its weights.
    if !m.source.tensors().is_empty() {
        let ts: Vec<halls::FileTensor> = m.source.tensors().iter().map(|t| halls::FileTensor { name: t.name.clone(), shape: t.shape.clone(), dtype: t.dtype.clone(), bytes: t.nbytes }).collect();
        return halls::file_building(view, &m.name(), &ts, ctx.ws.layer, &ctx.xr.reading.of(&m.source));
    }
    let d = text_dims(m.source.as_ref());
    let mut s = scene::layer_tower(view, &m.name(), d.layers, ctx.ws.layer, d.heads);
    s.family = "layers".into();
    s
}

/// The open protocol, served at `/protocol` and written to `docs/xr-protocol.md`.
pub fn protocol_doc() -> Json {
    obj! {
        "protocol" => scene::PROTOCOL,
        "transport" => "WebSocket at /ws (wss on the network, ws on localhost). JSON text messages; every message from the server has \"t\" (type) and broadcast ones \"seq\" (one ordered stream).",
        "client_to_server" => obj! {
            "hello" => "{t, token, have?: last seq seen, agent, mode: 2d|immersive-vr|immersive-ar, caps: {vr, ar, hands, controllers, transient_pointer, layers, depth}} — first message, within 10 s",
            "select" => "{t, id?, layer?, head?, token?, unit?} → catalog workspace.set with the device's token",
            "open" => "{t, id?, view} → catalog views.open",
            "call" => "{t, id, name, args} → any catalog capability, checked against the device's scopes (read + modify) and the window's confirmation",
            "stats" => "{t, fps, mode, inputs, head: [x,y,z]} — shown in the app; head positions are shared with other viewers",
            "pong" => "{t, ts} — answer to the server's ping (round trip)",
            "ping" => "{t, ts} — the client's own round trip",
            "resync" => "{t} — send me everything again",
            "ticket" => "{t} — a one-time link to /scene.usdz (AR Quick Look)",
        },
        "server_to_client" => obj! {
            "welcome" => "{t, protocol, device, peer, link, server, can_change, page: a mark of the page's script, so a page left open across an update loads again}",
            "full" => "{t, seq, protocol, scene, state, peers} — on join, on resync, or when the client fell behind the 512-message buffer",
            "scene" => "{t, seq, scene} — a whole new scene (when that is smaller than the delta)",
            "delta" => "{t, seq, d: {add: [node], upd: [node], del: [id], eset: [edge], edel: [id], source?, style?, title?, timeline?}}",
            "state" => "{t, seq, state: {view, model, layer, head, token, unit, views}}",
            "peers" => "{t, seq, peers: [{id, device, link, mode, rtt_ms, fps, head}]}",
            "result" => "{t, id, ok, name, result | error}",
            "ping" => "{t, ts}", "rtt" => "{t, ms}", "ticket" => "{t, url}", "bye" => "{t, reason, message}",
        },
        "node" => "{id, k: star|token|layer|head|unit|block|panel|label, p: [x,y,z] metres (y up), s: radius, b?: [hx,hy,hz] box half extents, c: #rrggbb, a?: alpha, l?: label, t?: {layer, head, token, unit} (what picking it selects)}",
        "edge" => "{id, a: node id, b: node id, w: 0..1, c: #rrggbb, h?: arc height (metres)}",
        "pairing" => "POST /pair {secret (from the QR link's #pair=) | code (6 digits), name} → {token, id, device}. The token is a client token (read + modify) the app can revoke; the page keeps it in sessionStorage and reconnects by itself.",
        "conflicts" => "The app is the single writer: viewers send intentions (select/open/call); the app applies them in arrival order and broadcasts the resulting state; the last applied wins and every viewer converges on it.",
    }
}


impl crate::Studio {
    /// Start, stop and feed headset mode (once per frame in the window; on the headless loop).
    pub fn xr_tick(&mut self) {
        if !self.ctx.xr.loaded {
            self.ctx.xr.loaded = true;
            let mut s = XrSettings::load();
            self.ctx.xr.saved = s.clone();
            // MODELDIVE_XR=1 turns it on (tests, snapshots, `modeldive xr`); ports from the environment.
            if std::env::var("MODELDIVE_XR").as_deref() == Ok("1") {
                s.on = true;
            }
            let port = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u16>().ok());
            if let Some(p) = port("MODELDIVE_XR_PORT") {
                s.lan_port = p;
            }
            if let Some(p) = port("MODELDIVE_XR_LOCAL_PORT") {
                s.local_port = p;
            }
            // `modeldive xr --http`: plain HTTP from the first start (switching after the start
            // raced the old listener's port: "address already in use").
            if std::env::var("MODELDIVE_XR_HTTPS").as_deref() == Ok("0") {
                s.https = false;
            }
            if std::env::var("MODELDIVE_XR_LAN").as_deref() == Ok("0") {
                s.lan = false;
            }
            self.ctx.xr.settings = s;
        }
        let want = self.ctx.xr.settings.clone();
        if self.xr.as_ref().is_some_and(|x| !want.on || x.settings.lan_port != want.lan_port || x.settings.local_port != want.local_port || x.settings.https != want.https || x.settings.lan != want.lan) {
            self.xr = None;
            self.ctx.xr.info = None;
        }
        if want.on && self.xr.is_none() && self.ctx.xr.error.is_none() {
            self.ensure_clients();
            let clients = self.ctx.clients.clone().unwrap_or_else(|| Arc::new(Clients::memory("")));
            let gate = Gate { clients: Some(clients.clone()), confirm: self.ctx.confirm.clone() };
            match Xr::start(clients, gate, self.api_handle(), &want) {
                Ok(x) => self.xr = Some(x),
                Err(e) => {
                    self.ctx.notify(modeldive_ui::NoticeKind::Error, e.clone());
                    self.ctx.xr.error = Some(e);
                }
            }
        }
        if !want.on {
            self.ctx.xr.error = None;
        }
        if want != self.ctx.xr.saved && !self.in_snapshot && std::env::var_os("MODELDIVE_XR").is_none() {
            want.save();
            self.ctx.xr.saved = want;
        }
        // Extra model sessions start when memory frees up, whether or not a headset watches.
        self.ctx.sessions.tick();
        let Some(x) = self.xr.as_mut() else { return };
        for c in std::mem::take(&mut self.ctx.xr.cmds) {
            x.apply(&c);
        }
        let view_busy = self.views.get(self.section).is_some_and(|v| v.busy());
        let due = x.due(view_busy);
        let info_due = x.info_due();
        if due {
            // The comparison model, for the spaces' two-model questions (only once it is loaded).
            if query::WANT_OTHER.load(std::sync::atomic::Ordering::Relaxed) {
                // A two-model question was asked. The comparison model is the app's "other"
                // model when one is open; else the file the Compare view is comparing with is
                // opened as it (once), and its engine loaded.
                static OPENING: std::sync::Mutex<Option<crate::Job<crate::Opened>>> = std::sync::Mutex::new(None);
                let mut opening = OPENING.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(m) = self.ctx.other.as_mut() {
                    let _ = m.engine();
                    query::WANT_OTHER.store(false, std::sync::atomic::Ordering::Relaxed);
                } else if let Some(job) = opening.as_mut() {
                    if !job.running() {
                        match opening.take().and_then(|mut j| j.result.take()) {
                            Some(Ok(m)) => self.ctx.other = Some(m),
                            _ => query::WANT_OTHER.store(false, std::sync::atomic::Ordering::Relaxed),
                        }
                    }
                } else {
                    let path = self.views.iter().find(|v| v.name() == "Compare").and_then(|v| v.data(&self.ctx).get("other").and_then(Json::as_str).map(std::path::PathBuf::from));
                    match path {
                        Some(p) if p.exists() => *opening = Some(crate::open(p)),
                        _ => query::WANT_OTHER.store(false, std::sync::atomic::Ordering::Relaxed),
                    }
                }
            }
            if let Ok(mut o) = query::other().lock() {
                *o = self.ctx.other.as_ref().and_then(|m| m.engine.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|e| (m.name(), e.clone())));
            }
            let view = self.current();
            // A view with a scene of its own shows it; one that only publishes its data (Math,
            // Agent lab) gets the room laid out from that; the rest the file or the tower.
            let own = self
                .views
                .get(self.section)
                .and_then(|v| v.scene(&self.ctx).or_else(|| data_rooms::room(view, &self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default(), &v.data(&self.ctx), &|t| self.ctx.model.as_ref().and_then(|m| self.ctx.xr.reading.of(&m.source).get(t).cloned()))));
            let its_own = own.is_some();
            let mut scene = own.unwrap_or_else(|| fallback_scene(&self.ctx, view));
            // Every extra model session as a live tower beside the open model (`sessions`).
            scene.nodes.extend(self.ctx.sessions.xr_nodes());
            let mut state = state_json(&self.ctx, view);
            // Without a scene of its own the headset shows the page itself as well.
            state.insert("own_scene", its_own);
            state.insert("models", Json::Array(self.ctx.sessions.list.iter().map(|s| s.to_json()).collect()));
            if let Some(v) = self.views.get(self.section) {
                state.insert("actions", actions_json(v.as_ref()));
                state.insert("busy", v.busy());
            }
            if let Some(x) = &self.xr {
                x.hub().publish_scene(scene);
                x.hub().publish_state(state);
            }
        }
        if info_due {
            if let Some(x) = &self.xr {
                self.ctx.xr.info = Some(Arc::new(x.info()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{text_dims, TextDims};
    use modeldive_core::Json;
    #[test]
    fn protocol_doc_names_every_message() {
        let d = super::protocol_doc();
        for k in ["hello", "select", "open", "call", "stats", "pong", "resync", "ticket"] {
            assert!(d.at(&["client_to_server", k]).is_some(), "{k}");
        }
        for k in ["welcome", "full", "scene", "delta", "state", "peers", "result", "bye"] {
            assert!(d.at(&["server_to_client", k]).is_some(), "{k}");
        }
    }

    struct Named(Vec<modeldive_core::TensorInfo>, Json, Json);
    impl modeldive_core::Source for Named {
        fn format(&self) -> String {
            "gguf".into()
        }
        fn path(&self) -> &std::path::Path {
            std::path::Path::new("m.gguf")
        }
        fn tensors(&self) -> &[modeldive_core::TensorInfo] {
            &self.0
        }
        fn metadata(&self) -> Json {
            self.1.clone()
        }
        fn config(&self) -> Json {
            self.2.clone()
        }
        fn read_range(&self, name: &str, _: u64, _: u64) -> modeldive_core::Result<Vec<f32>> {
            Err(modeldive_core::Error::new(name.to_string()))
        }
    }

    /// A GGUF file has no config: its sizes come from its metadata (a 28-layer model was drawn
    /// with 12 layers).
    #[test]
    fn a_gguf_model_is_drawn_with_all_its_layers() {
        let meta = Json::parse(r#"{"general.architecture":"qwen2","qwen2.block_count":28,"qwen2.embedding_length":1536,"qwen2.attention.head_count":12,"qwen2.attention.head_count_kv":2}"#).unwrap();
        let d = text_dims(&Named(Vec::new(), meta, Json::object()));
        assert_eq!(d, TextDims { layers: 28, heads: 12, kv_heads: 2, hidden: 1536, head_dim: 128 });
        let cfg = Json::parse(r#"{"num_hidden_layers":4,"num_attention_heads":8,"hidden_size":64,"head_dim":16}"#).unwrap();
        assert_eq!(text_dims(&Named(Vec::new(), Json::object(), cfg)), TextDims { layers: 4, heads: 8, kv_heads: 8, hidden: 64, head_dim: 16 });
    }
}
