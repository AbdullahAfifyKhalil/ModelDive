//! The shared state every headset, browser and the app agree on: the scene, the selection and
//! playback (`state`), and who is connected. Changes are numbered (`seq`, one ordered stream for
//! scene deltas and state); a client that reconnects says the last number it has and gets what it
//! missed, or the whole state when that has left the buffer. The app is the single writer: what a
//! headset changes goes through the catalog to the app, and comes back here as state, so every
//! viewer (desktop included) sees one order of events — the last change the app applied wins.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::scene::{Scene, PROTOCOL};

/// Messages kept for clients that reconnect.
pub const BUFFER: usize = 512;
pub const BUFFER_BYTES: usize = 48 << 20;

#[derive(Clone, Debug)]
pub struct Peer {
    pub id: u64,
    /// The paired device's name (its client token's name) and id.
    pub device: String,
    pub client: String,
    pub agent: String,
    pub address: String,
    /// The link this connection came over (Wi-Fi/Ethernet, USB, Thunderbolt Bridge, this computer).
    pub link: String,
    /// Round trip measured by the server's pings, ms.
    pub rtt_ms: Option<f32>,
    /// What the client reports: frames per second, mode (2d, immersive-vr, immersive-ar), inputs.
    pub fps: Option<f32>,
    pub mode: String,
    pub inputs: String,
    pub caps: Json,
    pub since: Instant,
    /// Where the viewer's head is in the scene (for other viewers to see), metres.
    pub head: Option<[f32; 3]>,
}

#[derive(Default)]
struct Inner {
    seq: u64,
    /// Bytes in `log`.
    held: usize,
    scene: Scene,
    state: Json,
    log: VecDeque<(u64, Arc<String>)>,
    peers: BTreeMap<u64, Peer>,
    next_peer: u64,
    /// What clients sent (selection, calls), newest last, for the status line and tests.
    heard: VecDeque<Json>,
    closed: bool,
}

pub struct Hub {
    /// Which run of the server this is: numbers of another run mean nothing here.
    pub epoch: String,
    inner: Mutex<Inner>,
    cv: Condvar,
}

impl Hub {
    pub fn new() -> Arc<Hub> {
        static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let run = RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Arc::new(Hub { epoch: format!("{at:x}-{:x}-{run:x}", std::process::id()), inner: Mutex::default(), cv: Condvar::new() })
    }

    fn push(&self, i: &mut Inner, mut msg: Json) {
        i.seq += 1;
        msg.insert("seq", i.seq);
        let text = Arc::new(msg.to_compact());
        i.held += text.len();
        let seq = i.seq;
        i.log.push_back((seq, text));
        while i.log.len() > BUFFER || (i.held > BUFFER_BYTES && i.log.len() > 1) {
            let Some((_, old)) = i.log.pop_front() else { break };
            i.held -= old.len();
        }
        self.cv.notify_all();
    }

    /// Put a new scene in place: sends a delta (or the whole scene when that is smaller).
    /// Returns true when something changed.
    pub fn publish_scene(&self, next: Scene) -> bool {
        let Ok(mut i) = self.inner.lock() else { return false };
        let Some(d) = i.scene.diff(&next) else { return false };
        // Another room, or nearly everything different: the whole scene. Judged by counting, since
        // writing both out only to compare their lengths took longer than sending either.
        let count = |k: &str| d.get(k).and_then(Json::as_array).map_or(0, <[Json]>::len);
        let changed: usize = ["add", "upd", "del", "eset", "edel"].iter().map(|k| count(k)).sum();
        let whole = changed > next.nodes.len() + next.edges.len() || (i.scene.source != next.source && count("add") * 2 > next.nodes.len());
        let msg = if whole { obj! { "t" => "scene", "scene" => next.to_json() } } else { obj! { "t" => "delta", "d" => d } };
        i.scene = next;
        self.push(&mut i, msg);
        true
    }

    /// The selection, playback and view (an object). Sent when it differs.
    pub fn publish_state(&self, state: Json) -> bool {
        let Ok(mut i) = self.inner.lock() else { return false };
        if i.state == state {
            return false;
        }
        i.state = state.clone();
        self.push(&mut i, obj! { "t" => "state", "state" => state });
        true
    }

    /// Tell everyone who is here (names, links, heads), e.g. after a join or leave.
    pub fn publish_peers(&self) {
        let Ok(mut i) = self.inner.lock() else { return };
        let list: Vec<Json> = i.peers.values().map(peer_json).collect();
        self.push(&mut i, obj! { "t" => "peers", "peers" => Json::Array(list) });
    }

    pub fn seq(&self) -> u64 {
        self.inner.lock().map(|i| i.seq).unwrap_or(0)
    }

    pub fn scene(&self) -> Scene {
        self.inner.lock().map(|i| i.scene.clone()).unwrap_or_default()
    }

    pub fn state(&self) -> Json {
        self.inner.lock().map(|i| i.state.clone()).unwrap_or_default()
    }

    /// Everything at once: the message a client gets on joining, or when it fell too far behind.
    pub fn full(&self) -> (u64, String) {
        let Ok(i) = self.inner.lock() else { return (0, String::new()) };
        let peers: Vec<Json> = i.peers.values().map(peer_json).collect();
        let m = obj! { "t" => "full", "seq" => i.seq, "protocol" => PROTOCOL, "scene" => i.scene.to_json(), "state" => i.state.clone(), "peers" => Json::Array(peers) };
        (i.seq, m.to_compact())
    }

    /// Messages after `seq`, or None when some of them have left the buffer (send `full`).
    pub fn since(&self, seq: u64) -> Option<Vec<(u64, Arc<String>)>> {
        let i = self.inner.lock().ok()?;
        // A number from the future: the server restarted; start over.
        if seq > i.seq {
            return None;
        }
        if seq == i.seq {
            return Some(Vec::new());
        }
        match i.log.front() {
            Some((first, _)) if *first <= seq + 1 => Some(i.log.iter().filter(|(s, _)| *s > seq).cloned().collect()),
            _ => None,
        }
    }

    /// Wait until there is something after `seq` (or the hub closes), at most `d`.
    pub fn wait(&self, seq: u64, d: Duration) {
        let Ok(i) = self.inner.lock() else { return };
        if i.seq > seq || i.closed {
            return;
        }
        let _ = self.cv.wait_timeout_while(i, d, |i| i.seq <= seq && !i.closed);
    }

    pub fn close(&self) {
        if let Ok(mut i) = self.inner.lock() {
            i.closed = true;
        }
        self.cv.notify_all();
    }

    pub fn closed(&self) -> bool {
        self.inner.lock().map(|i| i.closed).unwrap_or(true)
    }

    pub fn join(&self, mut p: Peer) -> u64 {
        let id = {
            let Ok(mut i) = self.inner.lock() else { return 0 };
            i.next_peer += 1;
            p.id = i.next_peer;
            let id = p.id;
            i.peers.insert(id, p);
            id
        };
        self.publish_peers();
        id
    }

    pub fn leave(&self, id: u64) {
        if let Ok(mut i) = self.inner.lock() {
            i.peers.remove(&id);
        }
        self.publish_peers();
    }

    pub fn update_peer(&self, id: u64, f: impl FnOnce(&mut Peer)) {
        if let Ok(mut i) = self.inner.lock() {
            if let Some(p) = i.peers.get_mut(&id) {
                f(p);
            }
        }
    }

    pub fn peers(&self) -> Vec<Peer> {
        self.inner.lock().map(|i| i.peers.values().cloned().collect()).unwrap_or_default()
    }

    pub fn heard(&self, m: Json) {
        if let Ok(mut i) = self.inner.lock() {
            i.heard.push_back(m);
            while i.heard.len() > 64 {
                i.heard.pop_front();
            }
        }
    }

    pub fn last_heard(&self) -> Vec<Json> {
        self.inner.lock().map(|i| i.heard.iter().cloned().collect()).unwrap_or_default()
    }
}

pub fn peer_json(p: &Peer) -> Json {
    let mut o = obj! { "id" => p.id, "device" => p.device.as_str(), "client" => p.client.as_str(), "agent" => p.agent.as_str(), "address" => p.address.as_str(), "link" => p.link.as_str(), "mode" => p.mode.as_str(), "inputs" => p.inputs.as_str(), "seconds" => p.since.elapsed().as_secs() };
    if let Some(r) = p.rtt_ms {
        o.insert("rtt_ms", (r * 10.0).round() / 10.0);
    }
    if let Some(f) = p.fps {
        o.insert("fps", f.round());
    }
    if let Some(h) = p.head {
        o.insert("head", Json::Array(h.iter().map(|v| Json::Float((*v as f64 * 100.0).round() / 100.0)).collect()));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xr::scene::layer_tower;

    #[test]
    fn ordered_deltas_and_resync() {
        let h = Hub::new();
        assert!(h.publish_scene(layer_tower("A", "t", 3, None, 0)));
        assert!(!h.publish_scene(layer_tower("A", "t", 3, None, 0)));
        assert!(h.publish_state(obj! { "layer" => 1 }));
        assert!(!h.publish_state(obj! { "layer" => 1 }));
        assert!(h.publish_scene(layer_tower("A", "t", 3, Some(1), 2)));
        assert_eq!(h.seq(), 3);
        let after1 = h.since(1).unwrap();
        assert_eq!(after1.len(), 2);
        assert!(after1[0].1.contains("\"t\":\"state\"") && after1[1].0 == 3);
        // A client far behind gets the whole state.
        for l in 0..BUFFER + 4 {
            h.publish_state(obj! { "layer" => l });
        }
        assert!(h.since(2).is_none());
        let (seq, full) = h.full();
        assert_eq!(seq, h.seq());
        let j = Json::parse(&full).unwrap();
        assert_eq!(j.get("t").and_then(Json::as_str), Some("full"));
        assert_eq!(Scene::from_json(j.get("scene").unwrap()).nodes.len(), h.scene().nodes.len());
    }
}
