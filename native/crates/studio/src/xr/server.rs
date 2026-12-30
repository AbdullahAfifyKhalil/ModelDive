//! The headset server: the WebXR page and its scripts, pairing, the scene as USDZ, and the
//! WebSocket that keeps every viewer in step with the app.
//!
//! Two listeners: HTTPS on the local network (`lan_port`, every interface — the headset is
//! another device), and plain HTTP on 127.0.0.1 (`local_port`) for this computer's browser and
//! the USB cable (`adb reverse` makes the headset's `localhost:local_port` this one; `localhost`
//! is a secure context, so WebXR works with no certificate). Every WebSocket starts with a
//! `hello` carrying the device's token (made at pairing: a client token with the read and
//! modify scopes, `catalog::clients`); what a device changes goes through the catalog (`Handle`)
//! with that token's scopes and the window's confirmation, exactly like an API client.
//! Requests from another site's page are refused (the `Origin` must be this server).

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::hub::{Hub, Peer};
use super::tls::{Acceptor, Conn};
use super::ws::{self, Frame};
use crate::catalog::clients::{Caller, Clients};
use crate::catalog::confirm::Gate;
use crate::catalog::owner::Handle;
use crate::catalog::scopes::Scope;
use crate::lang::mark;
use crate::server::http;

pub const MAX_CONNECTIONS: usize = 24;
/// Of those, at most this many may be held by devices that have not shown a valid token, so that
/// a stranger on the network cannot keep a paired headset out by opening connections.
pub const MAX_GUESTS: usize = 16;
/// And at most this many by one such address (a browser opens about six at a time).
pub const MAX_GUESTS_PER_IP: usize = 8;
/// Wrong codes typed before a new code is made.
pub const MAX_FAILS: u32 = 5;
/// Capabilities a paired headset may call without asking each time (it changes what is shown).
pub const APPROVED: [&str; 4] = ["workspace.set", "views.open", "history.back", "history.forward"];
/// What a paired headset holds (user decision 2026-11-25): it sees, changes what is shown and
/// runs models. Files, network and admin stay with the window. Scopes can still be narrowed or
/// the device removed in the app; every call re-reads them.
/// Kept in a paired device's approvals: it came through headset pairing (not a capability name).
pub const PAIRED_MARK: &str = "xr.paired";
pub const HEADSET_SCOPES: [Scope; 3] = [Scope::Read, Scope::Modify, Scope::Run];

/// Interactive model-inspection and room views whose local controls a paired headset may run
/// without a per-call desktop confirmation. Privileged views (`plugins`, `script_console`,
/// `edit`, `train`, `convert`, `pipeline_canvas`, `serve`, etc.) are deliberately excluded.
const HEADSET_VIEWS: &[&str] = &[
    "overview", "tensors", "architecture", "architecture_map", "model_mri", "math", "health", "experts", "embeddings", "tokenizer", "embedding_space", "tokenization_space",
    "live", "chat", "perplexity", "inspect_tokens", "logit_lens", "3_d_world", "thought_timeline", "neuron_biographies", "concept_search", "attention", "attribution",
    "heads", "routing", "patching", "steering", "circuits", "features", "compare", "what_if_lab", "sound_of_the_model", "probes", "live_network", "loss_landscape", "bioinformatics", "datasets_3_d", "algorithms", "mindbreaker",
];

/// The arguments a headset's call keeps. A network is run from the headset on its built-in
/// example, on a drawing made there, on a digit chosen there or on words typed there: that action
/// also takes a file, and a headset never names files, so words that could be one are left out.
fn headset_args(name: &str, args: Json) -> Json {
    if name != "view.live_network.run" {
        return args;
    }
    let mut kept = Json::object();
    if let Some(d) = args.get("drawing").and_then(Json::as_str).filter(|d| d.len() <= 64 * 64 && d.bytes().all(|c| c.is_ascii_digit())) {
        kept.insert("drawing", d);
    }
    if let Some(k) = args.get("digit").and_then(Json::as_i64).filter(|k| (0..=9).contains(k)) {
        kept.insert("digit", k);
    }
    let words = |t: &&str| !t.trim().is_empty() && t.len() <= 600 && !t.contains(['/', '\\', ':']) && !t.contains(char::is_control) && !std::path::Path::new(t.trim()).exists();
    if let Some(t) = args.get("text").and_then(Json::as_str).filter(words) {
        kept.insert("text", t);
    }
    kept
}

/// Whether a text that starts with two slashes names a share of another computer (`\\name\share`,
/// on Windows also `//name/share`) or is only written like one, as a comment in code is (`// adds`).
/// `None`: it does not start that way.
fn other_computer(p: &str, windows: bool) -> Option<bool> {
    let slash = |c: char| c == '\\' || windows && c == '/';
    let p = p.trim_start();
    let rest = p.strip_prefix(slash)?.strip_prefix(slash)?;
    let name = rest.find(slash).map(|i| &rest[..i]);
    Some(name.is_some_and(|n| !n.is_empty() && !n.contains(char::is_whitespace)))
}

/// A call that names a file of this computer. The open model is `current: true`, others are chosen
/// from lists: a path typed or restored by a headset is asked about in the window. Many pages take
/// a file where they take a text, so every text of a view's call is looked at, line by line.
fn names_a_file(name: &str, args: &Json) -> bool {
    fn file(p: &str) -> bool {
        // A share of another computer is not even looked up: asking for it would already reach out.
        if let Some(share) = other_computer(p, cfg!(windows)) {
            return share;
        }
        // A plain word may be the name of a folder here by chance; only a file could be read by it.
        [p, p.trim()].iter().any(|p| if p.contains(['/', '\\']) { std::path::Path::new(p).exists() } else { std::path::Path::new(p).is_file() })
    }
    fn any(v: &Json) -> bool {
        match v {
            Json::Str(s) => file(s) || s.lines().any(file),
            Json::Array(a) => a.iter().any(any),
            Json::Object(o) => o.iter().any(|(_, v)| any(v)),
            _ => false,
        }
    }
    name.starts_with("view.") && any(args) || name == "view.models.add" && args.get("current").and_then(Json::as_bool) != Some(true)
}

/// View actions a paired headset may call without the window asking each time: running a model
/// and intervening on it (the headset is where these are worked), and the model sessions. Every
/// other call that changes something still asks in the window. Scopes are checked first, always.
pub fn headset_approved(name: &str) -> bool {
    let mut it = name.split('.');
    match (it.next(), it.next(), it.next(), it.next()) {
        // A model this computer has opened before, by its place in the list (never by a path).
        (Some("model"), Some("reopen" | "example"), None, None) => true,
        // One of the app's own checked models, by its name in that list (never another address).
        (Some("models"), Some("start"), None, None) => true,
        // Asking the assistant from inside: it is the user's own, set up in the window, and what it
        // wants to change or write is still asked about there.
        (Some("learn"), Some("equations" | "progress" | "ask"), None, None) => true,
        (Some("view"), Some("models"), Some(a), None) => matches!(a, "add" | "run" | "pause" | "stop" | "unload" | "place" | "status"),
        // The second row is round eight: what the rooms' consoles turn while you stand in them
        // (the text being tokenized, the sampling rules, the patch a picture is asked from, a
        // word looked up, a region walked to) — view-local, nothing is written or loaded.
        (Some("view"), Some(view), Some(a), None) if HEADSET_VIEWS.contains(&view) => {
            matches!(a, "run" | "stop" | "pause" | "live" | "intervene" | "options" | "gradient" | "quant" | "focus" | "scene")
                || matches!(a, "tokenize" | "sample" | "look" | "find" | "analogy" | "go" | "slide" | "frame")
                // Data, molecules and algorithms worked by hand. Nothing here takes a file path;
                // an edited dataset stays in memory until it is exported at the computer.
                || match view {
                    "datasets_3_d" => matches!(a, "sample" | "edit" | "select" | "clear" | "filter" | "color" | "cluster" | "method" | "time_axis" | "arrange"),
                    "bioinformatics" => matches!(a, "show" | "step" | "tab" | "align" | "algorithm" | "structure" | "replay" | "brush" | "genome" | "life"),
                    "live" => a == "cell",
                    // The model in pieces: tried in memory, never written. Teaching, saving,
                    // measuring with a file and other models stay with the window.
                    "mindbreaker" => matches!(a, "select" | "piece" | "move" | "drop" | "double" | "weights" | "behaviour" | "try" | "undo" | "redo" | "reset"),
                    "algorithms" => matches!(a, "select" | "input" | "step" | "race" | "scaling" | "tab"),
                    _ => false,
                }
        }
        _ => false,
    }
}

const INDEX: &str = include_str!("client/index.html");
/// The page's script: the files of `client/js` joined in the order of their numbers (`build.rs`).
pub const SCRIPT: &str = include_str!(concat!(env!("OUT_DIR"), "/xr.js"));
const WORKER: &str = include_str!("client/sw.js");
const MANIFEST: &str = include_str!("client/manifest.webmanifest");
const ICON: &str = include_str!("client/icon.svg");
/// The hand and controller models the page draws (`/models/<name>.glb`), from the WebXR input
/// profiles; their licence is at `/models/LICENSE.txt`.
const MODELS: &[(&str, &[u8])] = &[
    ("hand-left.glb", include_bytes!("client/models/hand-left.glb")),
    ("hand-right.glb", include_bytes!("client/models/hand-right.glb")),
    ("touch-plus-left.glb", include_bytes!("client/models/touch-plus-left.glb")),
    ("touch-plus-right.glb", include_bytes!("client/models/touch-plus-right.glb")),
    ("LICENSE.txt", include_bytes!("client/models/LICENSE.txt")),
];

/// The page's files: the built-in ones, or (for working on the page without rebuilding the app)
/// the ones in the folder `MODELDIVE_XR_CLIENT` names, read on every request.
fn client_file(name: &str, built_in: &'static str) -> std::borrow::Cow<'static, str> {
    let dir = std::env::var_os("MODELDIVE_XR_CLIENT").map(std::path::PathBuf::from);
    let read = |d: std::path::PathBuf| std::fs::read_to_string(d.join(name)).ok().or_else(|| if name == "xr.js" { joined(&d.join("js")) } else { None });
    match dir.and_then(read) {
        Some(t) => t.into(),
        None => built_in.into(),
    }
}

/// The script files of a folder as one text, in the order of their names.
fn joined(dir: &std::path::Path) -> Option<String> {
    let mut files: Vec<_> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "js")).collect();
    files.sort();
    files.iter().map(|p| std::fs::read_to_string(p).ok()).collect()
}

/// Which script the page should be running (FNV-1a of its text): a page left open in a headset
/// across an update of the app sees that it is an old one and loads itself again.
fn page_version() -> String {
    let h = client_file("xr.js", SCRIPT).bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    format!("{h:016x}")
}

/// The page's words, in the app's language (`/strings.json`).
pub const PAGE_STRINGS: &[&str] = &[
    // Lessons, equations and the ready models.
    mark("Go on"), mark("Charts"), mark("Try it there"), mark("Lessons"), mark("Projects"), mark("Take me there"), mark("Left-handed"), mark("Seated mode"), mark("Settings"),
    mark("Start here"), mark("AI from zero, one small step at a time"), mark("The ideas behind what you see"), mark("Why?"), mark("Equations"), mark("What is being calculated now, with the real numbers"), mark("Run something first: its calculation appears here"), mark("Next lesson"), mark("Ready models"), mark("From Hugging Face, checked to run here"), mark("Mine"),
    mark("Connecting…"), mark("Reconnecting…"), mark("Connected"), mark("Not paired"), mark("Enter VR"), mark("Enter passthrough AR"), mark("View in your room"),
    mark("Pair this headset"), mark("Type the 6-digit code shown in ModelDive (Headset view), or scan its QR code."), mark("Pair"), mark("Paired"), mark("Pairing failed"),
    mark("The app said no"), mark("Could not start"),
    mark("Buttons"), mark("Press the stick, or the small button, to bring the buttons back"), mark("The numbers of this layer, on the wall beside you"),
    mark("The headset has not answered yet. Look for a question from the browser or the headset, answer it, then press again."), mark("This browser has no WebGL 2"), mark("This page is not a secure context: headsets need HTTPS (or the USB cable link) for VR."),
    mark("layer"), mark("head"), mark("token"), mark("unit"),
    // The console at your hands.
    mark("Worlds"), mark("More"), mark("Move around"), mark("Places"), mark("What is this?"), mark("Point at anything and I say what it is"), mark("To where you stood before"), mark("The one before this in the list"), mark("The one after this in the list"), mark("Easier to follow, step by step"), mark("Back to the usual speed"), mark("Through the long parts quickly"), mark("Assistant"), mark("Read"), mark("Learn"),
    // Working on a part in the headset.
    mark("Take out"), mark("Put it back"), mark("What changed"), mark("Clusters"), mark("Bioinformatics"), mark("Choose"), mark("AI models"), mark("Answer"), mark("Home"), mark("Speed"), mark("The picture, drawn again"), mark("What the colours mean"), mark("Above zero: the brighter, the stronger"), mark("Below zero"), mark("The signal on its way"), mark("The most likely answer"), mark("Same colour: same group"), mark("Wrong answer"), mark("From the start of the chain to its end"), mark("Carbon"), mark("Oxygen"), mark("Nitrogen"), mark("The strongest contacts"), mark("The ground: what changing each amino acid does"), mark("Small value"), mark("Large value"), mark("Being worked on now"), mark("Near means alike"), mark("Your words"), mark("The words the model writes"), mark("Brighter: working harder here"), mark("Each one listens to its neighbours"), mark("What goes in"), mark("Go in"), mark("Go deeper"), mark("Keep going to enter"), mark("This is as deep as it goes"), mark("Pick a world and go in"), mark("Different kinds of models: see how each one thinks"), mark("Watch each step as it happens"), mark("Every row is a point you can hold"), mark("Proteins, atom by atom"), mark("On this computer"), mark("Write your own words for the model"), mark("Next word here"), mark("Copies from the word just before"), mark("Resting: it looks at the first word when it has nothing to do"), mark("Looks at the word itself"), mark("Continues a pattern seen earlier"), mark("Finds the same word earlier in the text"), mark("Fixes on one particular word"), mark("Spreads its attention over many words"), mark("What the model has learned: each height is the size of its weights"), mark("Turns each word into numbers the model can work with"), mark("The numbers flowing through here, one point each"), mark("One amino acid of the chain"), mark("Point where to go and push the stick, or pinch and push your hand"), mark("Looks back at earlier words and brings over what it needs"), mark("Rewrites each word with what the model has learned"), mark("One step of the model: every word passes through it"), mark("A word on its way up through the layers"), mark("Switch it off and see how the answer changes"), mark("Half as strong"), mark("Double it"), mark("Ask both"), mark("Redo"), mark("The original file never changes"), mark("The model as it was and as it is now answer the same question"), mark("Twice as strong"), mark("Undo what you did to this part"), mark("Undo every change"), mark("Stand inside this layer"), mark("Leave this row out; the file is not touched"), mark("Bring back the last change"), mark("Sentences"), mark("Colours"), mark("Cities"), mark("Messages"), mark("Previous"), mark("Human Insulin"), mark("GFP Fluorophore"), mark("Hemoglobin Beta"), mark("p53 Tumor Suppressor"), mark("MLP neuron"), mark("Each dot is one row. Near means alike; the colour is its label"), mark("ModelDive was updated: leave VR and enter again"), mark("Protein model"), mark("Stop"), mark("Recent models"), mark("Back"), mark("Next"), mark("Run the protein model"), mark("Projection method"), mark("Clustering"), mark("Show a sample dataset"), mark("Running on the computer…"), mark("Algorithms"), mark("Datasets"),
    mark("One hand: turn around it, come closer, go up and down. Two hands: move it and resize it"),
    mark("Left stick: closer and around it. A and B: down and up. Grips: move and resize it. X: go inside"), mark("Dive"), mark("Grab and pull to swim; let go to glide"),
    mark("Wi-Fi"), mark("Ethernet"), mark("Thunderbolt Bridge"), mark("Direct cable"), mark("USB cable"), mark("This computer"), mark("Network"),
    // Round two: menus, panels, kinds and families.
    mark("Menu"), mark("Models"), mark("Legend"), mark("Adding a live model"), mark("Live models: each runs on its own; the app checks memory first"), mark("Add the open model"), mark("Run all"), mark("Stop all"), mark("The same prompt for every model"), mark("This model's prompt"), mark("Pause"), mark("Resume"), mark("Unload"), mark("No extra models yet"), mark("Queued"), mark("Loading"), mark("Ready"), mark("Running"), mark("Paused"), mark("Refused"), mark("Failed"), mark("Unloaded"), mark("dataset"), mark("points"), mark("Tools"), mark("Find"), mark("Actions"), mark("Saved"), mark("Inspect"), mark("Actions of this view (the app asks to confirm when needed)"), mark("Bookmarked"), mark("Bookmarks"), mark("Bookmark"), mark("Choose something first"), mark("Compare off"), mark("Pin run A"), mark("Run A"), mark("Run A pinned: run again to compare"), mark("Filter"), mark("Layout saved"), mark("Layout"), mark("Layouts"), mark("Save layout"), mark("Point at a layer, head or token and press select"), mark("Prompt"), mark("Results"), mark("Run"), mark("Run again"), mark("Scene"), mark("Search layers, heads, tokens…"), mark("Sent"), mark("This view has no prompt to run"), mark("edges"), mark("nodes"), mark("Undo"), mark("Redo"), mark("Isolate"), mark("Hide"), mark("Show all"), mark("Expand / collapse"), mark("Detail"), mark("all"), mark("chosen"), mark("layers"), mark("◀ token"), mark("token ▶"), mark("star"), mark("panel"), mark("label"), mark("block"), mark("patch"), mark("map"), mark("point"), mark("expert"), mark("kv"), mark("logit"), mark("step"), mark("group"), mark("value"), mark("elements"), mark("stream"), mark("field"), mark("terrain"), mark("Theme"), mark("light"), mark("dark"), mark("Room"), mark("Rooms"), mark("now"), mark("Room name"), mark("Save room"), mark("Delete"), mark("Added to the shelf"), mark("The model is locked"), mark("Model locked in the room"), mark("Model unlocked"), mark("Point at a floor or table and press select"), mark("This headset has no hit test: move the model with the grip"), mark("Placed"), mark("Place on a surface"), mark("Size"), mark("desk"), mark("room"), mark("walk-in"), mark("Unlock model"), mark("Lock model"), mark("Unlock me"), mark("Lock me"), mark("Passthrough"), mark("Add to shelf"), mark("Shelf off/on"), mark("Clear shelf"), mark("Torn off: silenced"), mark("Put back: restored"), mark("No layers in this scene"), mark("Inside layer"), mark("Run a prompt first"), mark("Go inside"), mark("Layer up"), mark("Layer down"), mark("Ride the token"), mark("Overview"), mark("Seated mode"), mark("Comfort vignette"), mark("on"), mark("off"), mark("Quality"), mark("fast"), mark("high"), mark("selected"), mark("This view cannot intervene"), mark("Select by rule, e.g. kind:head layer:10-20 value<0.2"), mark("Select by rule"), mark("Select"), mark("Steer this channel"), mark("Bigger"), mark("Smaller"), mark("Hide selection"), mark("Isolate selection"), mark("Clear selection"), mark("Silence (re-run)"), mark("Clear interventions"), mark("text"), mark("diffusion"), mark("vision"), mark("cnn"), mark("graph"), mark("recurrent"), mark("vlm"), mark("audio"),
    // Round six: room re-align, marker, links.
    mark("Align in passthrough AR"), mark("No camera access here: touch two points instead"), mark("Look at the room marker"), mark("Touch the same two points as when the room was saved"), mark("Touch two points on the floor or a table"), mark("One more point"), mark("Room re-aligned"), mark("Reference points saved with the room"), mark("Now choose the part of another model to link"), mark("Link parts of two different models"), mark("Linked"), mark("Links"), mark("Room marker"), mark("Re-align"), mark("touch two points"), mark("room marker"), mark("Forget reference points"), mark("Link to another model"), mark("Clear links"),
    // Round four: control tab, colour-by, keyboard, presets.
    mark("Control"), mark("Colour"), mark("Colour by"), mark("default"), mark("activation"), mark("dla"), mark("gradient"), mark("quant"), mark("Gradient (backward)"), mark("Head ×0.5 (re-run)"), mark("Head ×2 (re-run)"), mark("Neuron +10 (re-run)"), mark("Neuron −10 (re-run)"), mark("This view cannot do that"), mark("Choose a head, neuron or layer first"), mark("Head scale"), mark("Neuron add"), mark("Channel add"), mark("Residual direction (words)"), mark("toward, e.g. Rome"), mark("away from, e.g. Paris"), mark("toward"), mark("away from"), mark("Direction strength"), mark("Patch from another run"), mark("The other prompt"), mark("Patch and re-run"), mark("Keyboard"), mark("space"), mark("Clear"), mark("neuron"),
    // Round seven: the hall layout and the page's console.
    mark("embedding"), mark("Output"), mark("Top-k next tokens"), mark("Logit lens"), mark("Heads"), mark("tokens"), mark("before:"), mark("after:"),
    mark("hall"), mark("tower"), mark("Wall panels"), mark("Flow"),
    mark("Embedding space"), mark("Tokenization"), mark("character"), mark("merge"), mark("token id"),
    // Round eight: rooms, the world map, the live tokenization bar, the embedding tools, the lectern.
    mark("(the replay differs from the tokenizer here)"), mark("Analogy"), mark("Asking the app…"), mark("Choose tokens first (find a word or lasso some)"), mark("Close"),
    mark("Compare models"), mark("Console"), mark("Data"), mark("Direction"), mark("Draw a direction first"), mark("Draw a loop around tokens of the cloud"),
    mark("Embedding tools"), mark("Go there"), mark("Grab and pull along the arrow to steer; push back to steer against it."),
    mark("Grab the arrow head (Ctrl+drag) or use the strength slider, then the model re-runs steered along this direction."), mark("Inside the model"), mark("Lasso"),
    mark("Lasso off"), mark("Neighbours"), mark("Path of a prompt"), mark("Portal"), mark("Runs"), mark("Steer (re-run)"), mark("Training"), mark("UMAP"),
    mark("Vocabulary forest"), mark("Walk in"), mark("Weights and the file"), mark("World map"), mark("bytes"), mark("centre"), mark("chat"), mark("class"), mark("col"),
    mark("cosine"), mark("file"), mark("forest"), mark("length"), mark("merge depth"), mark("merges"), mark("nearest by cosine"), mark("neighbours both models share (of 10)"),
    mark("neighbours kept"), mark("no merge learned for"), mark("no merges (one piece of the vocabulary each)"), mark("not in its vocabulary"),
    mark("other vocabulary pieces match"), mark("parts"), mark("prompt"), mark("row"), mark("steer"), mark("temperature"), mark("tightness"), mark("to"), mark("top_k"),
    mark("top_p"), mark("vocabulary"), mark("word"),
    // Round eight, second part: roles, the legend, focus and the command bar.
    mark("A storey per layer, a room per tensor; floor area = bytes, colour = how it is stored."),
    mark("Below the floor: the vocabulary, every token where the embedding table puts it. In front of the entrance: what you are typing, split and merged into tokens."),
    mark("Columns on the ring: one per token; a bead per layer, as large as the residual stream there, coloured by its direction."),
    mark("Controls: drag = look around · wheel = zoom · W A S D Q E = move · click = choose · double click or F = focus · Esc = step out · / = find a part · N = walk in · O = overview · M = world map · Ctrl+drag = grab a part · right click = quick menu · Ctrl+Z = undo"),
    mark("Discs on each floor: every channel of the residual stream (inner) and of the MLP output (outer) for the token on stage; warm = positive, cool = negative, brightness = size."),
    mark("Each landing is a denoising step, as high as its noise level; its relief is the latent. Lanterns are the prompt’s words, as large as the picture attended to them at that step."),
    mark("Find a part"),
    mark("Floor relief: where the query looked over the picture (or the feature map itself); higher and brighter = more."),
    mark("Focus"),
    mark("Focus on the chosen part"),
    mark("Heads (the core): colour and proportions = what the head did on this text; size = its strongest weight."),
    mark("Lens words beside the stage column: what the model would say if it stopped after that layer."),
    mark("Letters stand where they were heard (size = confidence); words span their letters. The landscape on the right is layers × time."),
    mark("No part matches"),
    mark("Build the world"),
    mark("Press the path to walk there. The left stick walks too."),
    mark("Walk through the model: from what it reads, past a wall for every layer with the numbers it really handed on, to its answer."),
    mark("One prompt, start to end: its text, tokens, embedding rows, the layers, the top logits, the distribution after the sampling rules (pillar height = probability), the output. Glass panes are portals."),
    mark("Pillars at the far end: the answer; height = probability."),
    mark("Pin"),
    mark("Pinned"),
    mark("Ring floors: one per layer, as wide as the stream grew in it. Ribbons: attention, from the token read (one floor down) through the head to the token being written; width = weight."),
    mark("Sizes, heights and colours are the values the app measured for this view; point at a part to read them."),
    mark("Step in"),
    mark("Step out"),
    mark("The graph on the ground; each floor above is a layer, every node standing where that layer’s features put it. Colour = predicted class, red = wrong, size = confidence."),
    mark("Time runs along the walk. The floor is the sound; each line on the left wall is one layer, its bumps the size of every frame; arcs join a frame to the frame it attended to most."),
    mark("What am I looking at?"),
    mark("Windows: one per head (or strongest channel) with its own map. Lanterns: one per head or channel, size = its strongest value. Beams: from a head to the patch it looked at most."),
    mark("You walk from the input to the answer; each bay is one layer (or operator)."),
    mark("diffuse"),
    mark("direct logit attribution"),
    mark("first token (sink)"),
    mark("induction"),
    mark("itself"),
    mark("layer 14 head 3 · neuron 4480 · MLP 20 · token text"),
    mark("not among the strongest neurons of this token"),
    mark("one other token"),
    mark("previous token"),
    mark("reads"),
    mark("same token earlier"),
    mark("weights of this layer as terrain"),
    mark("writes down"),
    mark("writes up"),
    // Round nine.
    mark("Labels"),
    mark("all"),
    mark("on hover and selection"),
    mark("among the strongest of this token"),
    mark("double click: focus on this neuron"),
    mark("distance between the two models"),
    mark("shared tokens"),
    mark("mean cosine after the turn"),
    mark("closest"),
    mark("furthest apart"),
    mark("This model: the shared tokens on its own three main directions"),
    mark("The comparison model: the same tokens, turned onto this model’s directions by the best rotation"),
    mark("Structure"),
    mark("Trunks in the core: the keys and values a pod of heads shares (grouped-query attention)."),
    mark("Rings on the ground: rotary position bands, a tick every wavelength of tokens back from the token on stage; brightness = the chosen head’s QK energy in that band."),
    mark("Thin rings in the core: norms — under a block when they come before it, over it when after."),
    mark("Satellite above a head: its OV circuit copies the token it attends to (gold) or suppresses it (blue) — from the weights."),
    mark("Plate under a head: its QK circuit matches by position (violet) or the same token (green) — from the weights."),
    mark("A bay per block of the model’s equations; every plate on the walls is one equation (its formula is its label, the tensors it names are in its details); the lit plate is the one the Math view shows. Pedestals in the aisle: a block walked on a real input — the first values of every stage, green when they match the engine’s own, red when they do not."),
    mark("Time runs along the walk; a lane per kind of step; a block per step from its start to its end, as tall as the tokens it used, red when it failed, amber while it runs. Pillars at the far end: the models, as tall as their share of the tokens. The gate is the playhead."),
    mark("copies"),
    mark("suppresses"),
    mark("same token"),
    mark("From the weights"),
    mark("Shares its keys and values with heads"),
    mark("Attending to a token raises it most for"),
    mark("and lowers it most for"),
    mark("Position kernel"),
    mark("peak"),
    mark("range"),
    mark("Reads earlier heads (composition)"),
    mark("Read by later heads"),
    mark("Working out its QK and OV matrices…"),
    mark("District"),
    mark("neurons"),
    mark("Reading the corpus…"),
    mark("Fires most on"),
    mark("nothing in the corpus fired it"),
    mark("MLP districts (neurons clustered by what they write)"),
    mark("heads"),
    mark("key/value groups"),
    mark("rotary"),
    mark("window"),
    mark("sinks"),
    mark("norm"),
    mark("before"),
    mark("after"),
    mark("experts"),
    mark("per token"),
    mark("norm before the block"),
    mark("norm after the block"),
    mark("keys and values of group"),
    mark("shared by heads"),
    mark("not chosen for this token"),
    mark("router"),
    mark("experts per token"),
    mark("state"),
    mark("state channels"),
    mark("all heads"),
    mark("Rotary band"),
    mark("one turn every"),
    mark("QK energy"),
    mark("back"),
    mark("learned position row"),
    mark("sink"),
    mark("heads rest on the first token when they have nothing to read (attention sink)"),
    mark("learned attention sink (an extra logit per head)"),
    mark("promotes"),
    mark("who it looks for"),
    mark("QK matrix: rows = the token looking, columns = the token looked at; warm = attracts, cool = repels"),
    mark("what attending writes"),
    mark("OV matrix through the unembedding: rows = the token attended to, columns = the token whose logit moves; a warm diagonal = copying"),
    mark("districts"),
    mark("Choose a part, then focus on it"),
    mark("Squeeze a part and pull it toward you, or pick it in the tree."),
    mark("nothing smaller to step into"),
    mark("Two clouds"),
    mark("mamba"),
    mark("convolution"),
    mark("delta"),
    mark("none"),
    mark("channel mix"),
    mark("dense+experts"),
    // The VR quick menu, status lines and AR placement.
    mark("Quick"),
    mark("Run live prompt"),
    mark("Stop live run"),
    mark("Place here"),
    mark("Stop spin"),
    mark("Auto-spin"),
    mark("Recenter"),
    mark("Exit VR / AR"),
    mark("Starting the live run…"),
    mark("Stopping the live run…"),
    mark("The live model is writing: look up"),
    mark("Scale"),
    mark("Recentered in front of you"),
    mark("Leaving VR / AR"),
    mark("Thinking: {} tokens, {} layers"),
    mark("No surface there: point at a floor or a table"),
    mark("Enter all digits of the code shown in ModelDive (Headset view)."),
    mark("Right stick: push, pull and spin · Left stick: fly · Grip: move, two hands to scale · Trigger or A: select · B or Y: menu"),
    mark("Left stick: fly · Right stick: spin and height · X: walk in · A: reset · B or Y: menu · L3: lock · R3: spin"),
    mark("Hide console"),
    mark("Numeric keypad"),
    mark("View"),
    mark("Live Galaxy"),
    mark("3-D world"),
    mark("Opening {}"),
    mark("Opened {}"),
    mark("Loading…"),
    mark("Done"),
    mark("Error"),
    mark("Reset"),
    mark("Code"),
    mark("from"),
    mark("strength"),
    mark("Language"),
    mark("Nothing changed"),
    mark("Computed for real on your computer"),
    // The dock, the processes of life, the tokenizer and what each tool does.
    mark("A small board with the numbers of this place"), mark("A: adenine"), mark("About"),
    mark("Add a letter"), mark("Another model, dataset or method"), mark("Ask"),
    mark("Ask the assistant about what you see"), mark("Built-in examples and models on this computer"), mark("C: cytosine"),
    mark("CRISPR-Cas9"), mark("Change a letter"), mark("Change the words, the picture or the numbers it is given"),
    mark("Change what goes in"), mark("Compare two sequences"), mark("DNA replication"),
    mark("DNA, RNA and proteins at work, letter by letter"), mark("Done: these are its pieces"), mark("Draw with the beam; let go and it runs"),
    mark("Every dot is one member and every line joins two that belong together. In each layer every member asks its neighbours once more"), mark("Every piece has a number in the vocabulary"), mark("Every place there is, and what each one shows"),
    mark("Every word stands on the ring. Each floor is one layer: it looks back at the words before and prepares the next one"), mark("Everything in front of you again"), mark("Explain it as if I were new to this"),
    mark("Faster"), mark("Fly through it: point where to go and push the stick"), mark("Folding (simplified model)"),
    mark("From part to part, each explained, with the rest in view"), mark("G: guanine"), mark("Hide, isolate, compare, resize, save"),
    mark("Hold everything still, then let it go on"), mark("It asks for your OK in the ModelDive window"), mark("It begins with noise and takes a little of it away at every step, until the picture is there"),
    mark("It knows the place you are in and the part you chose"), mark("Journey"), mark("Keep it fixed where it is"),
    mark("Let it work on what goes in, and watch"), mark("Letters that often stand together are joined"), mark("Mutation"),
    mark("One part alone"), mark("One part of what you were looking at, by itself"), mark("Only one kind of part, such as the experts"),
    mark("PCR"), mark("Press Home again to leave this place"), mark("Press again to go home"),
    mark("Remove a letter"), mark("Restriction digest and gel"), mark("See the whole from outside again"),
    mark("Set up the assistant once in the ModelDive window"), mark("Short lessons with moving pictures"), mark("Show as a map"),
    mark("Show as a table"), mark("Slower"), mark("Splicing"),
    mark("Stand among the parts; walk away from them to come out"), mark("Step by step, worked out from the letters"), mark("T: thymine"),
    mark("Take the headset off the model and go back to the page"), mark("The calculation itself, step by step"), mark("The language of everything you read here"),
    mark("The names written on the parts"), mark("The number picks a row of values: that is what the model reads"), mark("The picture is cut into tiles, and the words look at them to find the answer"),
    mark("The picture is cut into tiles. Each floor is one layer in which the tiles look at each other"), mark("The sound flows from one side to the other, and each layer hears more of what it means"), mark("Thinking"),
    mark("Transcription"), mark("Protein synthesis"), mark("U: uracil, in RNA"),
    mark("What can I do"), mark("What does this part do?"), mark("What goes in is on the left. It passes through one layer after the other, and the answer comes out on the right"),
    mark("What you can do with what is in front of you"), mark("Why is the answer this one?"), mark("Write your own question"),
    mark("You are outside again"), mark("Your text, letter by letter"), mark("pair number"),
    mark("pieces in all"), mark("Go one change back or forward"), mark("Show only what is chosen"),
    mark("Put what is chosen out of sight"), mark("Bring everything back into sight"), mark("Open or fold the parts of a layer"),
    mark("How much is drawn: less is faster"), mark("Remember this part to come back to it"), mark("Remember how things stand now"),
    mark("Keep this run and see the next one beside it"), mark("One word back or on"), mark("The same input once more"),
    mark("Change the size of what you see"), mark("Choose nothing"), mark("What the colours stand for"),
    mark("Which parts the answer depended on most"), mark("Turn it up or down and run again"), mark("Stand among the parts, one layer at a time"),
    mark("Travel with a word up through the layers"), mark("Step out and see the whole"), mark("Another way to arrange the model"),
    mark("The light that runs along the lines"), mark("Put the model on your table or floor"), mark("Let it turn slowly by itself"),
    mark("How your own room and the model fit together"), mark("Keep models side by side and join their parts"), mark("Make it comfortable for you"),
    mark("How it looks"),
];

fn page_strings() -> Json {
    let mut s = Json::object();
    for &k in PAGE_STRINGS {
        s.insert(k, crate::lang::tr(k));
    }
    // The live processes of Bioinformatics, from their registry: the page lists what is there.
    s.insert("life:keys", modeldive_analysis::life::keys().join(","));
    for p in modeldive_analysis::life::ALL {
        s.insert(format!("life:{}", p.key()), crate::lang::tr_dyn(p.name()));
    }
    // The ready catalogue's own words (the page asks for the list in English).
    for (purpose, e) in crate::ready::entries() {
        s.insert(purpose, crate::lang::tr_dyn(purpose));
        s.insert(e.what, crate::lang::tr_dyn(e.what));
    }
    obj! { "lang" => crate::lang::code(), "dir" => if crate::lang::rtl() { "rtl" } else { "ltr" }, "strings" => s, "languages" => Json::Array(crate::lang::languages().iter().map(|l| Json::Array(vec![l.code.into(), l.native.into()])).collect()) }
}

/// The one-time pairing secret (in the QR code's link) and the 6-digit code to type instead.
pub struct Pairing {
    inner: Mutex<PairInner>,
}

#[derive(Clone)]
struct PairInner {
    code: String,
    secret: String,
    made: Instant,
    fails: u32,
}

/// How many digits the typed code has.
pub const CODE_DIGITS: usize = 6;
/// Codes last ten minutes.
pub const PAIR_TTL: Duration = Duration::from_secs(600);

impl Pairing {
    fn fresh_code() -> String {
        // 56 random bits: the remainder is even over the codes to about one part in 10^10.
        let n = u64::from_str_radix(&crate::catalog::util::random_hex(7), 16).unwrap_or(0);
        format!("{:0w$}", n % 10u64.pow(CODE_DIGITS as u32), w = CODE_DIGITS)
    }
    fn fresh() -> PairInner {
        PairInner { code: Pairing::fresh_code(), secret: crate::catalog::util::random_hex(12), made: Instant::now(), fails: 0 }
    }
    pub fn new() -> Pairing {
        Pairing { inner: Mutex::new(Pairing::fresh()) }
    }
    pub fn rotate(&self) {
        if let Ok(mut i) = self.inner.lock() {
            *i = Pairing::fresh();
        }
    }
    /// (code, secret, seconds left); a new pair when the old one expired.
    pub fn current(&self) -> (String, String, u64) {
        let Ok(mut i) = self.inner.lock() else { return Default::default() };
        if i.made.elapsed() > PAIR_TTL {
            *i = Pairing::fresh();
        }
        (i.code.clone(), i.secret.clone(), PAIR_TTL.saturating_sub(i.made.elapsed()).as_secs())
    }
    /// Does this secret or code pair now? A match is used up (both are made anew).
    /// `MAX_FAILS` wrong codes make a new code, so guesses never add up against one code. The QR
    /// link's secret stays: 96 bits cannot be guessed, and a peer that types wrong codes on
    /// purpose must not be able to break pairing by QR. `pair()` limits the rate on top.
    pub fn check(&self, secret: Option<&str>, code: Option<&str>) -> bool {
        let Ok(mut i) = self.inner.lock() else { return false };
        if i.made.elapsed() > PAIR_TTL {
            *i = Pairing::fresh();
            return false;
        }
        let ok = secret.is_some_and(|s| !s.is_empty() && constant_eq(s, &i.secret)) || code.is_some_and(|c| c.len() == CODE_DIGITS && constant_eq(c, &i.code));
        if ok {
            *i = Pairing::fresh();
        } else if code.is_some() {
            i.fails += 1;
            if i.fails >= MAX_FAILS {
                i.code = Pairing::fresh_code();
                i.fails = 0;
            }
        }
        ok
    }
}

impl Default for Pairing {
    fn default() -> Self {
        Pairing::new()
    }
}

fn constant_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub struct Options {
    /// HTTPS (or HTTP without a certificate) on every interface; 0 = any free port; None = off.
    pub lan_port: Option<u16>,
    /// Plain HTTP on 127.0.0.1 (this computer, USB); 0 = any free port.
    pub local_port: u16,
    pub tls: Option<Acceptor>,
    /// The CA certificate (PEM) offered at /ca.pem for devices that want to trust it.
    pub ca_pem: Option<String>,
}

struct Shared {
    hub: Arc<Hub>,
    pairing: Arc<Pairing>,
    clients: Arc<Clients>,
    gate: Gate,
    handle: Option<Handle>,
    stop: Arc<AtomicBool>,
    tls: Option<Arc<Acceptor>>,
    ca_pem: Option<String>,
    /// A USB forward is active (connections to 127.0.0.1 may be the headset).
    pub usb: Arc<AtomicBool>,
    tickets: Mutex<Vec<(String, Instant)>>,
    doors: Doors,
    active_calls: Arc<AtomicUsize>,
    /// Per-IP pairing failure backoff: IP → (consecutive failures, last_fail, blocked_until).
    pair_backoff: Mutex<std::collections::HashMap<IpAddr, (u32, Instant, Instant)>>,
    /// Global failed-pairing timestamps over the last 60 s (caps distributed LAN brute force).
    pair_global_fails: Mutex<VecDeque<Instant>>,
    host: String,
    local_port: u16,
    lan_port: Option<u16>,
}

const MAX_ACTIVE_CALLS: usize = 32;
const PAIR_BACKOFF_TTL: Duration = Duration::from_secs(600);
const PAIR_GLOBAL_WINDOW: Duration = Duration::from_secs(60);
const PAIR_GLOBAL_LIMIT: usize = 15;

struct SlotGuard<'a>(&'a AtomicUsize);
impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Who holds the connection slots.
#[derive(Default)]
struct Doors(Mutex<DoorsInner>);

#[derive(Default)]
struct DoorsInner {
    open: usize,
    guests: usize,
    guests_by_ip: std::collections::HashMap<IpAddr, usize>,
    /// Addresses a paired device connected from while this server ran: its page and scripts may
    /// use the reserved slots too when it reconnects.
    known: VecDeque<IpAddr>,
}

/// Addresses remembered in `DoorsInner::known`.
const MAX_KNOWN: usize = 64;

/// One held connection slot; let go on drop.
struct Door<'a> {
    doors: &'a Doors,
    ip: Option<IpAddr>,
    guest: AtomicBool,
}

impl Doors {
    fn lock(&self) -> std::sync::MutexGuard<'_, DoorsInner> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Take a slot for a new connection; false when this address may not have one now.
    fn enter(&self, ip: Option<IpAddr>) -> bool {
        let mut d = self.lock();
        if d.open >= MAX_CONNECTIONS {
            return false;
        }
        let mine = ip.and_then(|ip| d.guests_by_ip.get(&ip).copied()).unwrap_or(0);
        // This computer's own browser and the USB cable share the loopback address.
        let one_device = ip.is_some_and(|ip| !ip.is_loopback());
        let known = ip.is_some_and(|ip| d.known.contains(&ip));
        if !known && (d.guests >= MAX_GUESTS || (one_device && mine >= MAX_GUESTS_PER_IP)) {
            return false;
        }
        d.open += 1;
        d.guests += 1;
        if let Some(ip) = ip {
            *d.guests_by_ip.entry(ip).or_insert(0) += 1;
        }
        true
    }
    fn end_guest(d: &mut DoorsInner, ip: Option<IpAddr>) {
        d.guests = d.guests.saturating_sub(1);
        if let Some(ip) = ip {
            if let Some(n) = d.guests_by_ip.get_mut(&ip) {
                *n -= 1;
                if *n == 0 {
                    d.guests_by_ip.remove(&ip);
                }
            }
        }
    }
    /// The slot taken by `enter`, as something that lets go of it.
    fn door(&self, ip: Option<IpAddr>) -> Door<'_> {
        Door { doors: self, ip, guest: AtomicBool::new(true) }
    }
}

impl Door<'_> {
    /// The device showed a valid token: it no longer takes a guest's place.
    fn authenticated(&self) {
        if self.guest.swap(false, Ordering::SeqCst) {
            let mut d = self.doors.lock();
            Doors::end_guest(&mut d, self.ip);
            if let Some(ip) = self.ip.filter(|ip| !ip.is_loopback()) {
                d.known.retain(|k| *k != ip);
                d.known.push_back(ip);
                if d.known.len() > MAX_KNOWN {
                    d.known.pop_front();
                }
            }
        }
    }
}

impl Drop for Door<'_> {
    fn drop(&mut self) {
        let mut d = self.doors.lock();
        d.open = d.open.saturating_sub(1);
        if self.guest.load(Ordering::SeqCst) {
            Doors::end_guest(&mut d, self.ip);
        }
    }
}

pub struct XrServer {
    pub lan_port: Option<u16>,
    pub local_port: u16,
    pub https: bool,
    pub hub: Arc<Hub>,
    pub pairing: Arc<Pairing>,
    pub usb: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

/// The room marker: a QR code of `modeldive-room:NAME`, 4-module quiet zone, the room's name
/// under it, sized to print at 12 cm.
pub fn marker_svg(room: &str) -> Option<String> {
    if room.trim().is_empty() {
        return None;
    }
    let q = super::qr::Qr::encode(format!("modeldive-room:{room}").as_bytes())?;
    let n = q.size + 8;
    let mut d = String::new();
    for y in 0..q.size {
        for x in 0..q.size {
            if q.dark(x, y) {
                d.push_str(&format!("M{} {}h1v1h-1z", x + 4, y + 4));
            }
        }
    }
    let esc: String = room.chars().map(|c| match c { '<' => "&lt;".to_string(), '>' => "&gt;".into(), '&' => "&amp;".into(), '"' => "&quot;".into(), c => c.to_string() }).collect();
    Some(format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"120mm\" height=\"132mm\" viewBox=\"0 0 {n} {h}\"><rect width=\"{n}\" height=\"{h}\" fill=\"#fff\"/><path d=\"{d}\" fill=\"#000\"/><text x=\"{c}\" y=\"{t}\" font-family=\"sans-serif\" font-size=\"2.4\" text-anchor=\"middle\">{esc}</text></svg>", h = n + 4, c = n as f32 / 2.0, t = n + 2))
}

/// Bind, retrying for up to 1.5 s while the port is still held: a restart (HTTP ↔ HTTPS, new
/// ports) drops the old server, whose accept thread lets go of the socket on its next poll.
fn bind_retry(a: (&str, u16)) -> std::io::Result<TcpListener> {
    let end = Instant::now() + Duration::from_millis(1500);
    loop {
        match TcpListener::bind(a) {
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && a.1 != 0 && Instant::now() < end => std::thread::sleep(Duration::from_millis(50)),
            r => return r,
        }
    }
}

/// Why a port could not be had. Nearly always a second ModelDive, in a window or a terminal.
fn no_port(port: u16, e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::AddrInUse {
        return crate::lang::trf("Another ModelDive is already using the headset port {}. Close it (a window or a terminal), then turn headset mode on again.", &[&port]);
    }
    crate::lang::trf("Could not listen on port {}: {}", &[&port, e])
}

impl XrServer {
    pub fn start(hub: Arc<Hub>, clients: Arc<Clients>, gate: Gate, handle: Option<Handle>, o: Options) -> Result<XrServer, String> {
        let local = bind_retry(("127.0.0.1", o.local_port)).map_err(|e| no_port(o.local_port, &e))?;
        let local_port = local.local_addr().map(|a| a.port()).unwrap_or(o.local_port);
        let lan = match o.lan_port {
            Some(p) => {
                let l = bind_retry(("0.0.0.0", p)).map_err(|e| no_port(p, &e))?;
                Some(l)
            }
            None => None,
        };
        let lan_port = lan.as_ref().and_then(|l| l.local_addr().ok()).map(|a| a.port());
        let https = o.tls.is_some();
        let stop = Arc::new(AtomicBool::new(false));
        let usb = Arc::new(AtomicBool::new(false));
        let pairing = Arc::new(Pairing::new());
        let shared = Arc::new(Shared {
            hub: hub.clone(),
            pairing: pairing.clone(),
            clients,
            gate,
            handle,
            stop: stop.clone(),
            tls: o.tls.map(Arc::new),
            ca_pem: o.ca_pem,
            usb: usb.clone(),
            tickets: Mutex::new(Vec::new()),
            doors: Doors::default(),
            active_calls: Arc::new(AtomicUsize::new(0)),
            pair_backoff: Mutex::new(std::collections::HashMap::new()),
            pair_global_fails: Mutex::new(VecDeque::new()),
            host: super::links::host_name(),
            local_port,
            lan_port,
        });
        listen(local, shared.clone(), false)?;
        if let Some(l) = lan {
            listen(l, shared, https)?;
        }
        Ok(XrServer { lan_port, local_port, https, hub, pairing, usb, stop })
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.hub.close();
    }
}

impl Drop for XrServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn listen(l: TcpListener, s: Arc<Shared>, tls: bool) -> Result<(), String> {
    l.set_nonblocking(true).map_err(|e| e.to_string())?;
    std::thread::Builder::new()
        .name("modeldive-xr".into())
        .spawn(move || {
            while !s.stop.load(Ordering::Relaxed) {
                match l.accept() {
                    Ok((stream, from)) => {
                        let ip = Some(from.ip());
                        if !s.doors.enter(ip) {
                            continue;
                        }
                        let s2 = s.clone();
                        let spawned = std::thread::Builder::new().name("modeldive-xr-conn".into()).spawn(move || {
                            let door = s2.doors.door(ip);
                            connection(stream, &s2, tls, &door);
                        });
                        if spawned.is_err() {
                            drop(s.doors.door(ip));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
                    Err(_) => std::thread::sleep(Duration::from_millis(100)),
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn split_host_port(raw: &str) -> Option<(String, Option<u16>)> {
    let raw = raw.trim();
    if raw.is_empty() || raw.bytes().any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#')) {
        return None;
    }
    if let Some(rest) = raw.strip_prefix('[') {
        let (addr, tail) = rest.split_once(']')?;
        addr.parse::<std::net::Ipv6Addr>().ok()?;
        if tail.is_empty() {
            return Some((addr.to_ascii_lowercase(), None));
        }
        let p = tail.strip_prefix(':')?;
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let port = p.parse::<u16>().ok()?;
        return Some((addr.to_ascii_lowercase(), Some(port)));
    }
    if let Some((h, p)) = raw.rsplit_once(':') {
        if h.is_empty() || h.contains(':') || p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let port = p.parse::<u16>().ok()?;
        return Some((h.to_ascii_lowercase(), Some(port)));
    }
    Some((raw.to_ascii_lowercase(), None))
}

/// Validates the HTTP `Host` header against this server's bound local/LAN addresses, `localhost`,
/// and `.local` mDNS hostname (stopping DNS-rebinding attacks from external domains).
fn valid_host_for(raw: &str, expected_port: Option<u16>, local_ip: Option<IpAddr>, host_name: &str, local_mdns: &str, lan_ips: &[std::net::Ipv4Addr], tls: bool) -> bool {
    let Some((host, port)) = split_host_port(raw) else { return false };
    let effective_port = port.unwrap_or(if tls { 443 } else { 80 });
    if let Some(ep) = expected_port {
        if effective_port != ep {
            return false;
        }
    }
    let h = host.trim_end_matches('.');
    if matches!(h, "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    if let Some(ip) = local_ip {
        if h.eq_ignore_ascii_case(&ip.to_string()) {
            return true;
        }
    }
    if !host_name.is_empty() && h.eq_ignore_ascii_case(host_name.trim_end_matches('.')) {
        return true;
    }
    if !local_mdns.is_empty() && h.eq_ignore_ascii_case(local_mdns.trim_end_matches('.')) {
        return true;
    }
    lan_ips.iter().any(|ip| h == ip.to_string())
}

fn valid_host(raw: &str, local: Option<SocketAddr>, s: &Shared, tls: bool) -> bool {
    let expected_port = local.map(|a| a.port()).or(if tls { s.lan_port } else { Some(s.local_port) });
    let local_ip = local.map(|a| a.ip());
    let mdns = super::links::local_name();
    let lan_ips: Vec<std::net::Ipv4Addr> = super::links::addresses().into_iter().map(|a| a.ip).collect();
    valid_host_for(raw, expected_port, local_ip, &s.host, &mdns, &lan_ips, tls)
}

/// Is `origin` this very server (the page we served), as reached through `host` with the exact
/// scheme (`https://` when TLS is active, `http://` when plain HTTP)?
fn same_origin(origin: &str, host: &str, tls: bool) -> bool {
    let o = origin.trim_end_matches('/');
    let scheme = if tls { "https://" } else { "http://" };
    let Some(rest) = o.strip_prefix(scheme) else { return false };
    let (Some((oh, op)), Some((hh, hp))) = (split_host_port(rest), split_host_port(host)) else { return false };
    let def = if tls { 443 } else { 80 };
    oh == hh && op.unwrap_or(def) == hp.unwrap_or(def)
}

struct DeadlineRead<'a, R: ?Sized> {
    inner: &'a mut R,
    deadline: Instant,
}

impl<R: Read + ?Sized> Read for DeadlineRead<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if Instant::now() >= self.deadline {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "request deadline exceeded"));
        }
        self.inner.read(buf)
    }
}

fn connection(stream: TcpStream, s: &Shared, tls: bool, door: &Door) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_nodelay(true);
    let local = stream.local_addr().ok();
    let peer_ip = stream.peer_addr().ok().map(|a| a.ip());
    let remote = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
    let raw = match stream.try_clone() {
        Ok(r) => r,
        Err(_) => return,
    };
    let mut conn: Box<dyn Conn> = if tls {
        match s.tls.as_ref().map(|a| a.accept(stream)) {
            Some(Ok(c)) => c,
            _ => return,
        }
    } else {
        Box::new(stream)
    };
    // Keep-alive: a few requests per connection (page, script, manifest…).
    for _ in 0..32 {
        // A developer taking pictures of the page (`MODELDIVE_XR_SHOTS=<folder>`) posts whole frames.
        let shots = std::env::var("MODELDIVE_XR_SHOTS").ok().filter(|d| !d.is_empty());
        let limits = http::Limits { head: 16 << 10, headers: 64, body: if shots.is_some() { 48 << 20 } else { 64 << 10 } };
        let req = {
            let mut bounded = DeadlineRead { inner: &mut *conn, deadline: Instant::now() + Duration::from_secs(15) };
            match http::read_request(&mut bounded, limits) {
                Ok(r) => r,
                Err(http::ParseError::Closed) => return,
                Err(e) => {
                    http::error(&mut conn, e.status(), "bad_request", e.message());
                    return;
                }
            }
        };
        if req.header_values("host").count() != 1 || req.header_values("origin").count() > 1 {
            http::error(&mut conn, 400, "bad_request", "missing or duplicate Host/Origin header");
            return;
        }
        let host = req.header("host").unwrap_or("").to_string();
        if !valid_host(&host, local, s, tls) {
            http::error(&mut conn, 403, "forbidden_host", "unknown Host header");
            return;
        }
        if let Some(o) = req.header("origin") {
            if !same_origin(o, &host, tls) {
                http::error(&mut conn, 403, "forbidden_origin", "requests from other sites are refused");
                return;
            }
        }
        let path = req.path.clone();
        let sec = [("Cache-Control", "no-store".to_string()), ("X-Content-Type-Options", "nosniff".into()), ("Referrer-Policy", "no-referrer".into())];
        match (req.method.as_str(), path.as_str()) {
            ("GET", "/") | ("GET", "/index.html") => {
                let mut h = sec.to_vec();
                h.push(("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'".into()));
                h.push(("Permissions-Policy", "xr-spatial-tracking=(self)".into()));
                http::respond(&mut conn, 200, "text/html; charset=utf-8", &h, client_file("index.html", INDEX).as_bytes());
            }
            ("GET", "/xr.js") => {
                http::respond(&mut conn, 200, "text/javascript; charset=utf-8", &sec, client_file("xr.js", SCRIPT).as_bytes());
            }
            ("GET", "/sw.js") => {
                http::respond(&mut conn, 200, "text/javascript; charset=utf-8", &sec, WORKER.as_bytes());
            }
            ("GET", "/manifest.webmanifest") => {
                http::respond(&mut conn, 200, "application/manifest+json", &sec, MANIFEST.as_bytes());
            }
            ("GET", "/icon.svg") => {
                http::respond(&mut conn, 200, "image/svg+xml", &sec, ICON.as_bytes());
            }
            ("GET", p) if p.starts_with("/models/") => match MODELS.iter().find(|(n, _)| *n == &p["/models/".len()..]) {
                Some((n, bytes)) => {
                    http::respond(&mut conn, 200, if n.ends_with(".txt") { "text/plain; charset=utf-8" } else { "model/gltf-binary" }, &sec, bytes);
                }
                None => {
                    http::error(&mut conn, 404, "not_found", "no such model");
                }
            },
            ("GET", "/marker.svg") => {
                // A saved room's marker to print or show on a screen (round six): a QR code of
                // the room's name; the page finds its three finder squares through the camera.
                let room = req.query.iter().find(|(k, _)| k == "room").map(|(_, v)| v.chars().take(80).collect::<String>()).unwrap_or_default();
                match marker_svg(&room) {
                    Some(svg) => {
                        http::respond(&mut conn, 200, "image/svg+xml", &sec, svg.as_bytes());
                    }
                    None => {
                        http::error(&mut conn, 400, "bad_room", "give ?room=NAME");
                    }
                }
            }
            ("GET", "/strings.json") => {
                http::json(&mut conn, 200, &page_strings(), &sec);
            }
            // The course: words anyone may read, and pictures drawn for a paired headset.
            ("GET", "/lessons.json") => {
                http::json(&mut conn, 200, &super::lessons::list(), &sec);
            }
            ("GET", "/lesson.png") => {
                if !s.clients.known(req.bearer()) {
                    http::error(&mut conn, 401, "unauthorized", "pair this device first");
                } else if let Some((png, hand, answer)) = super::lessons::picture(req.bearer().unwrap_or_default(), &super::lessons::Want::read(|k| req.param(k).map(String::from))) {
                    let mut head = sec.to_vec();
                    head.push(("X-Hand", hand.map(|v| v.to_string()).join(",")));
                    head.push(("X-Answer", answer.map(|a| a.to_string()).unwrap_or_default()));
                    http::respond(&mut conn, 200, "image/png", &head, &png);
                } else {
                    http::error(&mut conn, 404, "not_found", "no such lesson");
                }
            }
            ("GET", "/health") => {
                http::json(&mut conn, 200, &obj! { "status" => "ok", "protocol" => super::scene::PROTOCOL, "name" => s.host.as_str(), "https" => tls }, &sec);
            }
            ("GET", "/protocol") => {
                http::json(&mut conn, 200, &super::protocol_doc(), &sec);
            }
            ("GET", "/ca.pem") => match &s.ca_pem {
                Some(p) => {
                    let mut h = sec.to_vec();
                    h.push(("Content-Disposition", "attachment; filename=\"modeldive-local-authority.pem\"".into()));
                    http::respond(&mut conn, 200, "application/x-x509-ca-cert", &h, p.as_bytes());
                }
                None => {
                    http::error(&mut conn, 404, "not_found", "no certificate (HTTPS is off)");
                }
            },
            ("POST", "/pair") => {
                pair(&mut conn, &req, s, peer_ip, &sec);
            }
            // Development aid, off unless `MODELDIVE_XR_SHOTS` names a folder: the page's own
            // picture of itself (`__modeldive.shot(name)`) saved there as `<name>.jpg|png`.
            // Restricted to loopback or an authenticated client token.
            ("POST", "/dev/shot") if shots.is_some() => {
                let allowed = peer_ip.is_some_and(|ip| ip.is_loopback()) || s.clients.authenticate(req.bearer()).is_ok();
                if !allowed {
                    http::error(&mut conn, 401, "unauthorized", "/dev/shot requires loopback or a valid client token");
                } else {
                    let name: String = req.query.iter().find(|(k, _)| k == "name").map(|(_, v)| v.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').take(80).collect()).unwrap_or_default();
                    let ext = if req.body.starts_with(&[0x89, b'P', b'N', b'G']) { "png" } else { "jpg" };
                    let dir = std::path::PathBuf::from(shots.as_deref().unwrap_or(""));
                    if name.is_empty() || std::fs::write(dir.join(format!("{name}.{ext}")), &req.body).is_err() {
                        http::error(&mut conn, 400, "bad_shot", "give ?name= and a folder that exists");
                    } else {
                        http::json(&mut conn, 200, &obj! { "saved" => format!("{name}.{ext}"), "bytes" => req.body.len() }, &sec);
                    }
                }
            }
            ("GET", "/scene.usdz") => {
                let ok = req.param("ticket").is_some_and(|t| {
                    let Ok(mut l) = s.tickets.lock() else { return false };
                    l.retain(|(_, at)| at.elapsed() < Duration::from_secs(120));
                    let found = l.iter().position(|(x, _)| constant_eq(x, t));
                    found.map(|i| l.remove(i)).is_some()
                });
                if !ok {
                    http::error(&mut conn, 401, "unauthorized", "ask for a ticket over the connection first");
                } else {
                    let bytes = super::usdz::usdz(&s.hub.scene());
                    http::respond(&mut conn, 200, "model/vnd.usdz+zip", &sec, &bytes);
                }
            }
            ("GET", "/ws") if req.header("upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket")) => {
                if req.header("sec-websocket-version").map(str::trim) != Some("13") {
                    let mut h = sec.to_vec();
                    h.push(("Sec-WebSocket-Version", "13".into()));
                    http::respond(&mut conn, 426, "text/plain; charset=utf-8", &h, b"Sec-WebSocket-Version: 13 required");
                    return;
                }
                let Some(key) = req.header("sec-websocket-key").map(str::to_string) else {
                    http::error(&mut conn, 400, "bad_request", "missing Sec-WebSocket-Key");
                    return;
                };
                if ws::upgrade(&mut conn, &key).is_err() {
                    return;
                }
                let is_local = local.is_some_and(|a| a.ip().is_loopback());
                let link = super::links::link_of(local.map(|a| a.ip()).unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)), is_local && s.usb.load(Ordering::Relaxed));
                let _ = raw.set_read_timeout(Some(Duration::from_millis(20)));
                socket(conn, s, link, &remote, &req, door);
                return;
            }
            _ => {
                http::error(&mut conn, 404, "not_found", &format!("no route for {} {path}", req.method));
            }
        }
        if req.header("connection").is_some_and(|c| c.eq_ignore_ascii_case("close")) {
            return;
        }
    }
}

fn check_pair_rate_limit(
    backoff: &Mutex<std::collections::HashMap<IpAddr, (u32, Instant, Instant)>>,
    global: &Mutex<VecDeque<Instant>>,
    peer_ip: Option<IpAddr>,
    by_code: bool,
    now: Instant,
) -> bool {
    if let Some(ip) = peer_ip {
        if let Ok(mut b) = backoff.lock() {
            b.retain(|_, (_, last_fail, _)| now.saturating_duration_since(*last_fail) < PAIR_BACKOFF_TTL);
            if let Some((_, _, blocked_until)) = b.get(&ip) {
                if *blocked_until > now {
                    return false;
                }
            }
        }
    }
    // The cap over all addresses is for guessing codes; the QR link's secret cannot be guessed, so
    // strangers who use the cap up do not stop pairing by QR.
    if !by_code {
        return true;
    }
    if let Ok(mut g) = global.lock() {
        while g.front().is_some_and(|t| now.saturating_duration_since(*t) >= PAIR_GLOBAL_WINDOW) {
            g.pop_front();
        }
        if g.len() >= PAIR_GLOBAL_LIMIT {
            return false;
        }
    }
    true
}

fn record_pair_failure(
    backoff: &Mutex<std::collections::HashMap<IpAddr, (u32, Instant, Instant)>>,
    global: &Mutex<VecDeque<Instant>>,
    peer_ip: Option<IpAddr>,
    by_code: bool,
    now: Instant,
) {
    if let (true, Ok(mut g)) = (by_code, global.lock()) {
        while g.front().is_some_and(|t| now.saturating_duration_since(*t) >= PAIR_GLOBAL_WINDOW) {
            g.pop_front();
        }
        g.push_back(now);
    }
    if let Some(ip) = peer_ip {
        if let Ok(mut b) = backoff.lock() {
            b.retain(|_, (_, last_fail, _)| now.saturating_duration_since(*last_fail) < PAIR_BACKOFF_TTL);
            if b.len() >= 1024 && !b.contains_key(&ip) {
                // Evict oldest entries rather than clearing everyone's backoff state.
                let mut oldest: Vec<(IpAddr, Instant)> = b.iter().map(|(k, (_, lf, _))| (*k, *lf)).collect();
                oldest.sort_by_key(|(_, lf)| *lf);
                for (k, _) in oldest.into_iter().take(256) {
                    b.remove(&k);
                }
            }
            let entry = b.entry(ip).or_insert((0, now, now));
            entry.0 = entry.0.saturating_add(1);
            entry.1 = now;
            // Exponential backoff starting from attempt #1: 1s, 2s, 4s, 8s, 16s, 32s, 60s.
            let secs = 1u64.checked_shl((entry.0 - 1).min(6)).unwrap_or(60).min(60);
            entry.2 = now + Duration::from_secs(secs);
        }
    }
}

fn pair(w: &mut impl Write, req: &http::Request, s: &Shared, peer_ip: Option<IpAddr>, sec: &[(&str, String)]) {
    let Ok(body) = Json::parse(std::str::from_utf8(&req.body).unwrap_or("")) else {
        http::error(w, 400, "bad_request", "send JSON: {\"secret\" or \"code\", \"name\"}");
        return;
    };
    let secret = body.get("secret").and_then(Json::as_str);
    // One or the other: a request with a secret is not also a guess at the code.
    let code = body.get("code").and_then(Json::as_str).filter(|_| secret.is_none());
    if !check_pair_rate_limit(&s.pair_backoff, &s.pair_global_fails, peer_ip, secret.is_none(), Instant::now()) {
        http::error(w, 429, "rate_limited", "too many wrong pairing attempts; wait a moment and try again");
        return;
    }
    if !s.pairing.check(secret, code) {
        record_pair_failure(&s.pair_backoff, &s.pair_global_fails, peer_ip, secret.is_none(), Instant::now());
        // Each running copy of ModelDive has its own code: a right code from another copy lands here too.
        let port = s.lan_port.filter(|_| !peer_ip.is_some_and(|ip| ip.is_loopback())).unwrap_or(s.local_port);
        http::error(w, 403, "pairing_refused", &format!("this is not the current code of the ModelDive on port {port}. A code lasts ten minutes. If ModelDive is open twice (the app and a terminal), each has its own code: use the one shown next to port {port}"));
        return;
    }
    if let Some(ip) = peer_ip {
        if let Ok(mut b) = s.pair_backoff.lock() {
            b.remove(&ip);
        }
    }
    let raw_name: String = body.get("name").and_then(Json::as_str).unwrap_or("Headset").chars().filter(|c| !c.is_control()).take(48).collect();
    let name = format!("Headset · {}", if raw_name.trim().is_empty() { "browser" } else { raw_name.trim() });
    // Paired headset tokens expire after 30 days (re-pairing mints a fresh token).
    match s.clients.create(&name, HEADSET_SCOPES.to_vec(), Some(30.0), Some(600)) {
        Ok((c, token)) => {
            for cap in APPROVED {
                s.clients.approve(&c.id, cap);
            }
            s.clients.approve(&c.id, PAIRED_MARK);
            s.hub.heard(obj! { "t" => "paired", "device" => name.as_str() });
            http::json(w, 200, &obj! { "token" => token, "id" => c.id.as_str(), "device" => name.as_str() }, sec);
        }
        Err(e) => {
            http::error(w, 500, "pairing_failed", &e);
        }
    }
}

/// What the connection loop sends after work finished on another thread (call results).
type Outbox = Arc<Mutex<Vec<String>>>;

fn send(conn: &mut Box<dyn Conn>, text: &str) -> bool {
    ws::write(conn, &Frame::Text(text.to_string())).is_ok()
}

fn socket(mut conn: Box<dyn Conn>, s: &Shared, link: &'static str, remote: &str, req: &http::Request, door: &Door) {
    let mut reader = ws::Reader::default();
    // hello first, within ten seconds.
    let started = Instant::now();
    let hello = loop {
        if started.elapsed() > Duration::from_secs(10) || s.stop.load(Ordering::Relaxed) {
            return;
        }
        match reader.poll(&mut conn, true) {
            Ok(Some(Frame::Text(t))) => break Json::parse(&t).unwrap_or_default(),
            Ok(Some(Frame::Close)) | Err(_) => return,
            _ => {}
        }
    };
    if hello.get("t").and_then(Json::as_str) != Some("hello") {
        let _ = send(&mut conn, &obj! { "t" => "bye", "reason" => "say hello first" }.to_compact());
        return;
    }
    let caller = match s.clients.authenticate(hello.get("token").and_then(Json::as_str)) {
        Ok(c) if c.scopes.contains(&Scope::Read) => c,
        _ => {
            let _ = send(&mut conn, &obj! { "t" => "bye", "reason" => "unpaired", "message" => "pair this device again (its token is unknown or revoked)" }.to_compact());
            let _ = ws::write(&mut conn, &Frame::Close);
            return;
        }
    };
    door.authenticated();
    let agent: String = hello.get("agent").and_then(Json::as_str).or(req.header("user-agent")).unwrap_or("").chars().take(200).collect();
    let peer = Peer {
        id: 0,
        device: caller.name.clone(),
        client: caller.id.clone(),
        agent,
        address: remote.to_string(),
        link: link.to_string(),
        rtt_ms: None,
        fps: None,
        mode: hello.get("mode").and_then(Json::as_str).unwrap_or("2d").to_string(),
        inputs: String::new(),
        caps: hello.get("caps").cloned().unwrap_or_default(),
        since: Instant::now(),
        head: None,
    };
    let me = s.hub.join(peer);
    modeldive_ui::wake();
    let welcome = obj! { "t" => "welcome", "protocol" => super::scene::PROTOCOL, "device" => caller.name.as_str(), "peer" => me, "link" => link, "server" => s.host.as_str(), "can_change" => caller.scopes.contains(&Scope::Modify), "page" => page_version(), "epoch" => s.hub.epoch.as_str() };
    if !send(&mut conn, &welcome.to_compact()) {
        s.hub.leave(me);
        return;
    }
    // Resume where the client was, or start from the whole state.
    let same_run = hello.get("epoch").and_then(Json::as_str) == Some(s.hub.epoch.as_str());
    let have = hello.get("have").and_then(Json::as_i64).filter(|_| same_run).map(|v| v.max(0) as u64);
    let mut last = match have.and_then(|h| s.hub.since(h).map(|m| (h, m))) {
        Some((h, msgs)) if h > 0 => {
            let mut l = h;
            for (seq, m) in msgs {
                if !send(&mut conn, &m) {
                    s.hub.leave(me);
                    return;
                }
                l = seq;
            }
            l
        }
        _ => {
            let (seq, full) = s.hub.full();
            if !send(&mut conn, &full) {
                s.hub.leave(me);
                return;
            }
            seq
        }
    };
    let outbox: Outbox = Default::default();
    let origin = format!("headset [{}]", caller.label());
    let opened = Instant::now();
    let mut last_ping = Instant::now() - Duration::from_secs(10);
    let mut last_auth = Instant::now();
    let mut last_peers = Instant::now();
    loop {
        if s.stop.load(Ordering::Relaxed) || s.hub.closed() {
            let _ = send(&mut conn, &obj! { "t" => "bye", "reason" => "stopped" }.to_compact());
            let _ = ws::write(&mut conn, &Frame::Close);
            break;
        }
        // Out: what changed since `last`.
        match s.hub.since(last) {
            Some(msgs) => {
                let mut ok = true;
                for (seq, m) in msgs {
                    ok &= send(&mut conn, &m);
                    last = seq;
                }
                if !ok {
                    break;
                }
            }
            None => {
                let (seq, full) = s.hub.full();
                if !send(&mut conn, &full) {
                    break;
                }
                last = seq;
            }
        }
        let done: Vec<String> = outbox.lock().map(|mut o| std::mem::take(&mut *o)).unwrap_or_default();
        if done.iter().any(|m| !send(&mut conn, m)) {
            break;
        }
        if last_ping.elapsed() > Duration::from_secs(2) {
            last_ping = Instant::now();
            if !send(&mut conn, &obj! { "t" => "ping", "ts" => opened.elapsed().as_secs_f64() * 1000.0 }.to_compact()) {
                break;
            }
        }
        // A revoked or expired device is dropped within seconds.
        if last_auth.elapsed() > Duration::from_secs(3) {
            last_auth = Instant::now();
            let now = crate::catalog::clients::now();
            if s.clients.get(&caller.id).is_none_or(|c| c.revoked || c.expired(now)) {
                let _ = send(&mut conn, &obj! { "t" => "bye", "reason" => "unpaired", "message" => "this device was removed or expired in the app" }.to_compact());
                let _ = ws::write(&mut conn, &Frame::Close);
                let _ = conn.flush();
                std::thread::sleep(Duration::from_millis(50));
                break;
            }
        }
        // In.
        match reader.poll(&mut conn, true) {
            Ok(Some(Frame::Text(t))) => {
                let m = Json::parse(&t).unwrap_or_default();
                if !inbound(&m, s, &caller, me, &origin, &outbox, opened, &mut last_peers, &mut conn, &mut last) {
                    break;
                }
            }
            Ok(Some(Frame::Ping(p))) => {
                let _ = ws::write(&mut conn, &Frame::Pong(p));
            }
            Ok(Some(Frame::Close)) | Err(_) => break,
            Ok(_) => {}
        }
    }
    s.hub.leave(me);
}

/// One message from a client. Returns false to close.
#[allow(clippy::too_many_arguments)]
fn inbound(m: &Json, s: &Shared, caller: &Caller, me: u64, origin: &str, outbox: &Outbox, opened: Instant, last_peers: &mut Instant, conn: &mut Box<dyn Conn>, last: &mut u64) -> bool {
    let kind = m.get("t").and_then(Json::as_str).unwrap_or("");
    match kind {
        "pong" => {
            if let Some(ts) = m.get("ts").and_then(Json::as_f64) {
                let rtt = (opened.elapsed().as_secs_f64() * 1000.0 - ts).max(0.0) as f32;
                s.hub.update_peer(me, |p| p.rtt_ms = Some(rtt));
                return send(conn, &obj! { "t" => "rtt", "ms" => rtt }.to_compact());
            }
        }
        "ping" => {
            return send(conn, &obj! { "t" => "pong", "ts" => m.get("ts").cloned().unwrap_or_default() }.to_compact());
        }
        "stats" => {
            let head = m.get("head").and_then(Json::as_array).and_then(|a| Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32]));
            s.hub.update_peer(me, |p| {
                p.fps = m.get("fps").and_then(Json::as_f64).map(|v| v as f32);
                if let Some(x) = m.get("mode").and_then(Json::as_str) {
                    p.mode = x.chars().take(24).collect();
                }
                if let Some(x) = m.get("inputs").and_then(Json::as_str) {
                    p.inputs = x.chars().take(200).collect();
                }
                if head.is_some() {
                    p.head = head;
                }
            });
            if last_peers.elapsed() > Duration::from_millis(500) {
                *last_peers = Instant::now();
                s.hub.publish_peers();
            }
        }
        "labels" => {
            // The shared label setting (round nine): a view preference, changed by any device
            // that may change the view; every page and the desktop follow through the state.
            if !caller.scopes.contains(&Scope::Modify) {
                return send(conn, &obj! { "t" => "labels", "ok" => false, "error" => "this device may not change the view" }.to_compact());
            }
            let set = super::labels::set(m.get("mode").and_then(Json::as_str).unwrap_or("next"));
            send(conn, &obj! { "t" => "labels", "ok" => set.is_some(), "mode" => super::labels::name() }.to_compact());
        }
        "rooms" | "room_save" | "room_load" | "room_delete" | "room_rename" | "room_undo" => {
            // Saved AR room layouts (files in the app's settings; the app is the single writer).
            let name = m.get("name").and_then(Json::as_str).unwrap_or("");
            let writes = kind != "rooms" && kind != "room_load";
            if writes && !caller.scopes.contains(&Scope::Modify) {
                return send(conn, &obj! { "t" => "rooms", "ok" => false, "error" => "this device may not change rooms" }.to_compact());
            }
            let r: Result<Option<Json>, String> = match kind {
                "room_save" => super::rooms::save(name, m.get("room").unwrap_or(&Json::Null)).map(Some),
                "room_load" => Ok(super::rooms::load(name)),
                "room_delete" => super::rooms::delete(name).map(|_| None),
                "room_rename" => super::rooms::rename(name, m.get("to").and_then(Json::as_str).unwrap_or("")).map(|_| None),
                "room_undo" => super::rooms::undo(name).map(Some),
                _ => Ok(None),
            };
            // Reopening a room pre-warms its models app-side (open, re-add sessions, place them,
            // re-run what was running) through the same gate, confirmation, and concurrency limits
            // as every other headset call; `warm: false` skips it.
            if let (Ok(Some(room)), Some(h)) = (&r, s.handle.clone()) {
                if kind == "room_load" && m.get("warm").and_then(Json::as_bool) != Some(false) {
                    let now_ts = crate::catalog::clients::now();
                    let fresh_caller = match s.clients.get(&caller.id) {
                        Some(c) if !c.revoked && !c.expired(now_ts) => Some(Caller { id: caller.id.clone(), name: caller.name.clone(), scopes: c.scopes.clone(), trusted: caller.trusted }),
                        Some(_) => None,
                        None => Some(caller.clone()),
                    };
                    if let Some(fresh_caller) = fresh_caller {
                        if s.active_calls.fetch_add(1, Ordering::SeqCst) < MAX_ACTIVE_CALLS {
                            let room = room.clone();
                            let (may_load, may_run) = (fresh_caller.scopes.contains(&Scope::Modify), fresh_caller.scopes.contains(&Scope::Run));
                            let (out, origin) = (outbox.clone(), origin.to_string());
                            let active = s.active_calls.clone();
                            let gate = s.gate.clone();
                            let clients = s.clients.clone();
                            let spawned = std::thread::Builder::new().name("modeldive-xr-room".into()).spawn(move || {
                                let _guard = SlotGuard(&active);
                                let checked_call = |name: &str, args: Json| -> Result<Json, crate::catalog::CallError> {
                                    let args = headset_args(name, args);
                                    if headset_approved(name) && !names_a_file(name, &args) && clients.approved(&fresh_caller.id, PAIRED_MARK) && !clients.approved(&fresh_caller.id, name) {
                                        clients.approve(&fresh_caller.id, name);
                                    }
                                    h.call_wait_checked(name, args, &origin, Some(fresh_caller.clone()), &gate, Duration::from_secs(300), &mut |_, _| true).map(|v| v.json)
                                };
                                let open = checked_call("model.current", Json::object()).ok().and_then(|j| j.get("path").and_then(Json::as_str).map(str::to_string));
                                let sessions: Vec<String> = checked_call("view.models.status", Json::object()).ok().and_then(|j| j.at(&["data", "sessions"]).and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.get("path").and_then(Json::as_str).map(str::to_string)).collect())).unwrap_or_default();
                                let plan = super::rooms::restore_plan(&room, open.as_deref(), &sessions, may_load, may_run);
                                let mut done = Vec::new();
                                for (name, args) in plan {
                                    let ok = checked_call(&name, args).is_ok();
                                    done.push(obj! { "call" => name.as_str(), "ok" => ok });
                                }
                                if let Ok(mut o) = out.lock() {
                                    o.push(obj! { "t" => "room_warm", "name" => room.get("name").cloned().unwrap_or_default(), "calls" => Json::Array(done), "may_load" => may_load, "may_run" => may_run }.to_compact());
                                }
                            });
                            if spawned.is_err() {
                                s.active_calls.fetch_sub(1, Ordering::SeqCst);
                            }
                        } else {
                            s.active_calls.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                }
            }
            let mut out = obj! { "t" => "rooms", "ok" => r.is_ok(), "op" => kind, "rooms" => Json::Array(super::rooms::list()) };
            match r {
                Ok(Some(room)) => out.insert("room", room),
                Ok(None) => {}
                Err(e) => out.insert("error", e),
            }
            return send(conn, &out.to_compact());
        }
        "resync" => {
            let (seq, full) = s.hub.full();
            *last = seq;
            return send(conn, &full);
        }
        "ticket" => {
            let t = crate::catalog::util::random_hex(16);
            if let Ok(mut l) = s.tickets.lock() {
                l.push((t.clone(), Instant::now()));
                let n = l.len();
                if n > 16 {
                    l.drain(..n - 16);
                }
            }
            return send(conn, &obj! { "t" => "ticket", "url" => format!("/scene.usdz?ticket={t}") }.to_compact());
        }
        "select" | "open" | "call" => {
            s.hub.heard(m.clone());
            // Scopes as they are now (the user may have granted, removed, or revoked this device
            // since hello). Reject immediately if the client was revoked, expired, or deleted.
            let Some(fresh_rec) = s.clients.get(&caller.id) else {
                let id = m.get("id").cloned().unwrap_or_default();
                return send(conn, &obj! { "t" => "result", "id" => id, "ok" => false, "error" => "device revoked or removed" }.to_compact());
            };
            let now_s = crate::catalog::clients::now();
            if fresh_rec.revoked || fresh_rec.expires.is_some_and(|e| e <= now_s) {
                let id = m.get("id").cloned().unwrap_or_default();
                return send(conn, &obj! { "t" => "result", "id" => id, "ok" => false, "error" => "device token revoked or expired" }.to_compact());
            }
            let fresh_caller = Caller { id: caller.id.clone(), name: caller.name.clone(), scopes: fresh_rec.scopes.clone(), trusted: caller.trusted };
            let caller = &fresh_caller;
            let (name, args) = match kind {
                "select" => {
                    let mut a = Json::object();
                    for k in ["layer", "head", "token", "unit", "row"] {
                        if let Some(v) = m.get(k).and_then(Json::as_i64).filter(|v| *v >= 0) {
                            a.insert(k, v);
                        }
                    }
                    ("workspace.set".to_string(), a)
                }
                "open" => ("views.open".to_string(), obj! { "view" => m.get("view").and_then(Json::as_str).unwrap_or("") }),
                _ => (m.get("name").and_then(Json::as_str).unwrap_or("").to_string(), m.get("args").cloned().filter(|a| a.as_object().is_some()).unwrap_or_else(Json::object)),
            };
            let args = headset_args(&name, args);
            let id = m.get("id").cloned().unwrap_or_default();
            let Some(h) = s.handle.clone() else {
                // No app behind this server (protocol tests): acknowledge only.
                return send(conn, &obj! { "t" => "result", "id" => id, "ok" => true, "name" => name.as_str() }.to_compact());
            };
            // The page only ever adds the open model; a path here was written by something else.
            if names_a_file(&name, &args) {
                return send(conn, &obj! { "t" => "result", "id" => id, "ok" => false, "name" => name.as_str(), "error" => obj! { "code" => "forbidden", "message" => "a headset cannot name a file: open the model at the computer" } }.to_compact());
            }
            if headset_approved(&name) && s.clients.approved(&caller.id, PAIRED_MARK) && !s.clients.approved(&caller.id, &name) {
                s.clients.approve(&caller.id, &name);
            }
            let (out, origin) = (outbox.clone(), origin.to_string());
            if s.active_calls.fetch_add(1, Ordering::SeqCst) >= MAX_ACTIVE_CALLS {
                s.active_calls.fetch_sub(1, Ordering::SeqCst);
                return send(conn, &obj! { "t" => "result", "id" => id, "ok" => false, "name" => name.as_str(), "error" => obj! { "code" => "busy", "message" => "too many concurrent headset requests" } }.to_compact());
            }
            let active = s.active_calls.clone();
            let caller_owned = caller.clone();
            let gate = s.gate.clone();
            // Calls (including preflight, gate/confirmation and dispatch) run off the WebSocket thread.
            let spawned = std::thread::Builder::new().name("modeldive-xr-call".into()).spawn(move || {
                let _guard = SlotGuard(&active);
                let r = h.call_wait_checked(&name, args, &origin, Some(caller_owned), &gate, Duration::from_secs(300), &mut |_, _| true);
                let msg = match r {
                    Ok(v) => {
                        let mut j = v.json.clone();
                        j.remove("context");
                        // The picture of a page that has no 3-D scene of its own, to read inside.
                        if let (Some(png), "snapshot.view") = (&v.png, name.as_str()) {
                            j.insert("png", modeldive_analysis::scan::base64(png));
                        }
                        obj! { "t" => "result", "id" => id, "ok" => true, "name" => name.as_str(), "result" => j }
                    }
                    Err(e) => obj! { "t" => "result", "id" => id, "ok" => false, "name" => name.as_str(), "error" => e.to_json() },
                };
                if let Ok(mut o) = out.lock() {
                    o.push(msg.to_compact());
                }
            });
            if spawned.is_err() {
                s.active_calls.fetch_sub(1, Ordering::SeqCst);
            }
        }
        _ => {}
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name that is no view would approve nothing, and the headset would wait for the window.
    #[test]
    fn headset_views_are_views() {
        let names: Vec<String> = crate::views::all().iter().map(|v| crate::catalog::slug(v.name())).collect();
        for v in HEADSET_VIEWS {
            assert!(names.iter().any(|n| n == v), "{v} is not a view");
        }
        assert!(headset_approved("view.datasets_3_d.edit") && headset_approved("view.bioinformatics.algorithm"));
        assert!(headset_approved("view.bioinformatics.life") && headset_approved("view.bioinformatics.step"));
        assert!(headset_args("view.live_network.run", obj! { "path" => "/etc/hosts" }).as_object().is_some_and(|o| o.is_empty()));
        assert!(headset_args("view.live_network.run", obj! { "drawing" => "/etc/hosts", "digit" => 12 }).as_object().is_some_and(|o| o.is_empty()));
        for t in ["/etc/hosts", "..\\secret", "C:notes", "src", "Cargo.toml", " Cargo.toml ", ""] {
            assert!(headset_args("view.live_network.run", obj! { "text" => t }).as_object().is_some_and(|o| o.is_empty()), "{t}");
        }
        assert_eq!(headset_args("view.live_network.run", obj! { "text" => "what a day!" }).get("text").and_then(Json::as_str), Some("what a day!"));
        let kept = headset_args("view.live_network.run", obj! { "drawing" => "0099", "digit" => 7, "path" => "/etc/hosts" });
        assert_eq!((kept.get("drawing").and_then(Json::as_str), kept.get("digit").and_then(Json::as_i64), kept.get("path").is_none()), (Some("0099"), Some(7), true));
        assert!(headset_approved("model.reopen") && headset_approved("model.example") && !headset_approved("model.open") && !headset_approved("model.close"));
        assert!(headset_approved("view.mindbreaker.drop") && !headset_approved("view.mindbreaker.save") && !headset_approved("view.mindbreaker.teach") && !headset_approved("view.mindbreaker.graft"));
        let here = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        assert!(names_a_file("view.mindbreaker.try", &obj! { "input" => here }) && !names_a_file("view.mindbreaker.try", &obj! { "input" => "Why is the sky blue?" }));
        assert!(names_a_file("view.3_d_world.run", &obj! { "prompt" => here }) && !names_a_file("view.3_d_world.run", &obj! { "which" => 3 }));
        assert!(names_a_file("view.mindbreaker.find", &obj! { "with" => format!("#1\n {here} "), "without" => "#2\n#3" }) && !names_a_file("view.mindbreaker.find", &obj! { "with" => "#1\n#3", "without" => "#2" }));
        assert!(names_a_file("view.mindbreaker.find", &obj! { "with" => Json::Array(vec![Json::from(env!("CARGO_MANIFEST_DIR"))]) }));
        assert!(!names_a_file("view.algorithms.tab", &obj! { "tab" => "src" }) && !names_a_file("view.live.run", &obj! { "prompt" => "// adds two numbers\n.\nfn add(" }));
        assert!(names_a_file("view.live.run", &obj! { "file" => "\\\\other\\share\\a.wav" }));
        for windows in [false, true] {
            assert_eq!(other_computer(" \\\\other\\share\\a.wav", windows), Some(true));
            assert_eq!(other_computer("\\\\ a new line in a formula", windows), Some(false));
            assert_eq!(other_computer("C:\\a.wav", windows), None);
            assert_eq!(other_computer("/etc/hosts", windows), None);
        }
        assert_eq!(other_computer("// adds two numbers\n.\nfn add(", true), Some(false));
        assert_eq!(other_computer("//comment", true), Some(false));
        assert_eq!(other_computer("//other/share/a.wav", true), Some(true));
        assert_eq!(other_computer("//?/C:/a.wav", true), Some(true));
        assert_eq!(other_computer("//etc/hosts", false), None);
        assert!(!headset_approved("view.datasets_3_d.export") && !headset_approved("view.bioinformatics.open"));
    }

    #[test]
    fn a_port_in_use_names_the_other_copy() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        let e = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap_err();
        let said = super::no_port(port, &e);
        assert!(said.contains(&port.to_string()) && said.contains("ModelDive"), "{said}");
    }

    #[test]
    fn pairing_codes() {
        let p = Pairing::new();
        let (code, secret, left) = p.current();
        assert!(code.len() == 6 && code.bytes().all(|b| b.is_ascii_digit()), "{code}");
        assert!(left > 500);
        assert!(!p.check(Some("nope"), None));
        assert!(p.check(Some(&secret), None));
        // Used up: neither pairs again.
        assert!(!p.check(Some(&secret), None));
        assert_ne!(p.current().1, secret);
    }

    #[test]
    fn wrong_codes_make_a_new_code_but_keep_the_qr_link() {
        let p = Pairing::new();
        let (code, secret, _) = p.current();
        let wrong = if code == "000000" { "000001" } else { "000000" };
        for _ in 1..MAX_FAILS {
            assert!(!p.check(None, Some(wrong)));
            assert_eq!(p.current().0, code, "a few slips keep the shown code");
        }
        // Wrong links are not guesses at the code.
        for _ in 0..20 {
            assert!(!p.check(Some("nope"), None));
        }
        assert_eq!(p.current().0, code);
        assert!(!p.check(None, Some(wrong)));
        let (code2, secret2, _) = p.current();
        assert_ne!(code2, code);
        assert!(!p.check(None, Some(&code)), "the old code is gone");
        assert_eq!(secret2, secret);
        assert!(p.check(Some(&secret), None), "the QR link still pairs");
    }

    #[test]
    fn strangers_cannot_take_every_connection() {
        let ip = |n: u8| Some(IpAddr::from([192, 168, 1, n]));
        let doors = Doors::default();
        // The headset paired and connected earlier.
        assert!(doors.enter(ip(7)));
        doors.door(ip(7)).authenticated();
        let take = |who: Option<IpAddr>, n: usize| (0..n).filter(|_| doors.enter(who)).count();
        assert_eq!(take(ip(50), 100), MAX_GUESTS_PER_IP);
        assert_eq!(take(ip(51), 100), MAX_GUESTS - MAX_GUESTS_PER_IP);
        assert_eq!(take(ip(52), 100), 0);
        // It comes back while they hold on.
        assert!(doors.enter(ip(7)));
        let headset = doors.door(ip(7));
        headset.authenticated();
        assert_eq!(doors.lock().guests, MAX_GUESTS);
        drop(headset);
        // A slot let go of can be taken again, and nothing is left over in the end.
        drop(doors.door(ip(50)));
        assert_eq!(take(ip(52), 100), 1);
        drop(doors.door(ip(52)));
        for _ in 1..MAX_GUESTS_PER_IP {
            drop(doors.door(ip(50)));
        }
        for _ in 0..MAX_GUESTS - MAX_GUESTS_PER_IP {
            drop(doors.door(ip(51)));
        }
        let d = doors.lock();
        assert!(d.open == 0 && d.guests == 0 && d.guests_by_ip.is_empty());
    }

    #[test]
    fn pair_backoff_blocks_from_first_failure() {
        let backoff = Mutex::new(std::collections::HashMap::new());
        let global = Mutex::new(VecDeque::new());
        let ip: IpAddr = "192.168.1.50".parse().unwrap();
        let t0 = Instant::now();
        assert!(check_pair_rate_limit(&backoff, &global, Some(ip), true, t0));
        // Attempt #1 fails → blocked for 1 s immediately.
        record_pair_failure(&backoff, &global, Some(ip), true, t0);
        assert!(!check_pair_rate_limit(&backoff, &global, Some(ip), true, t0 + Duration::from_millis(500)));
        assert!(check_pair_rate_limit(&backoff, &global, Some(ip), true, t0 + Duration::from_secs(2)));
        // Attempt #2 fails → attempt count persisted (NOT wiped by retain) → blocked for 2 s.
        let t2 = t0 + Duration::from_secs(2);
        record_pair_failure(&backoff, &global, Some(ip), true, t2);
        assert!(!check_pair_rate_limit(&backoff, &global, Some(ip), true, t2 + Duration::from_millis(1500)));
        assert!(check_pair_rate_limit(&backoff, &global, Some(ip), true, t2 + Duration::from_secs(3)));
        // Global cap blocks distributed LAN brute force across distinct IPs.
        let t3 = t2 + Duration::from_secs(3);
        for i in 0..PAIR_GLOBAL_LIMIT {
            let other: IpAddr = format!("192.168.2.{}", i + 1).parse().unwrap();
            record_pair_failure(&backoff, &global, Some(other), true, t3);
        }
        let fresh_ip: IpAddr = "192.168.2.200".parse().unwrap();
        assert!(!check_pair_rate_limit(&backoff, &global, Some(fresh_ip), true, t3));
        // The QR link is not a guess: it is not held up by the cap, only by its own address's wait.
        assert!(check_pair_rate_limit(&backoff, &global, Some(fresh_ip), false, t3));
        record_pair_failure(&backoff, &global, Some(fresh_ip), false, t3);
        assert!(!check_pair_rate_limit(&backoff, &global, Some(fresh_ip), false, t3));
        assert_eq!(global.lock().unwrap().len(), PAIR_GLOBAL_LIMIT + 2);
    }

    #[test]
    fn room_marker() {
        let svg = marker_svg("Living <room>").unwrap();
        assert!(svg.starts_with("<svg") && svg.contains("Living &lt;room&gt;") && svg.matches('M').count() > 100);
        assert!(marker_svg(" ").is_none());
    }

    #[test]
    fn origins_and_hosts() {
        assert!(same_origin("https://192.168.1.4:47800", "192.168.1.4:47800", true));
        assert!(!same_origin("http://192.168.1.4:47800", "192.168.1.4:47800", true));
        assert!(same_origin("http://localhost:47801", "localhost:47801", false));
        assert!(!same_origin("https://localhost:47801", "localhost:47801", false));
        assert!(!same_origin("https://evil.example", "192.168.1.4:47800", true));

        let lan = ["192.168.1.4".parse().unwrap()];
        assert!(valid_host_for("127.0.0.1:47801", Some(47801), None, "mymac", "mymac.local", &lan, false));
        assert!(valid_host_for("localhost:47801", Some(47801), None, "mymac", "mymac.local", &lan, false));
        assert!(valid_host_for("[::1]:47801", Some(47801), None, "mymac", "mymac.local", &lan, false));
        assert!(valid_host_for("192.168.1.4:47800", Some(47800), None, "mymac", "mymac.local", &lan, true));
        assert!(valid_host_for("mymac.local:47800", Some(47800), None, "mymac", "mymac.local", &lan, true));
        // DNS rebinding domain and wrong port are rejected.
        assert!(!valid_host_for("evil.example:47801", Some(47801), None, "mymac", "mymac.local", &lan, false));
        assert!(!valid_host_for("127.0.0.1:9999", Some(47801), None, "mymac", "mymac.local", &lan, false));
        assert!(!valid_host_for("user@localhost:47801", Some(47801), None, "mymac", "mymac.local", &lan, false));
    }
}
