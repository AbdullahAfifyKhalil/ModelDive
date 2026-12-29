//! Live network: any network the general runner (`modeldive_engine::graph`) can run, drawn as it
//! runs, in a style of its own for each family:
//!
//! - Convolutional — "the eye": the picture, feature-map stacks flowing left to right, receptive
//!   fields, first-layer kernels, a class-activation map and the top classes.
//! - Recurrent — "the tape": the sequence on a tape, the hidden state drawing in step by step, gate
//!   lanes, cell-state traces, a second tape running backwards for bidirectional nets.
//! - MLP — "the lattice": layers of nodes, the strongest weight × activation edges lit.
//! - Autoencoder: shrinking stacks, the bottleneck code, growing stacks, the reconstruction.
//! - Everything else — "the flow": the graph's nodes, pulsing as they run.
//!
//! The network itself runs in a few milliseconds; a pace control replays it layer by layer (or
//! step by step) so it can be followed.

use crate::lang::{mark, tr, tr_dyn, trf};
use std::collections::HashMap;
use std::sync::Arc;

use modeldive_engine::inner::Adjust;
use modeldive_engine::graph::{self, input::Wants, Cell, Family, Network, RnnTrace, Tensor};
use modeldive_ui::canvas::{pixel, Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

#[path = "live_net_lane.rs"]
mod lane;
#[path = "live_net_ml.rs"]
mod ml;
#[path = "live_net_eq.rs"]
mod eq;

use super::{error, working, View};
use crate::jobs::Stream;
use crate::{Ctx, ModelKind, Runner};

const BG: u32 = 0x07080b;
const PANEL: u32 = 0x0d0f13;
const INK: u32 = 0xe9e7e0;
const MUTED: u32 = 0x7b7a74;
const ORANGE: u32 = 0xf08a4b;
const TEAL: u32 = 0x2fd0b0;
const BLUE: u32 = 0x5aa0ff;
const PINK: u32 = 0xe0558a;
const GOLD: u32 = 0xf2d14b;
const PURPLE: u32 = 0xa98bff;

/// What a rebuilt PyTorch network's facts are about (engine words), so they are translated.
const FACTS: [&str; 8] = [mark("activation"), mark("pooling"), mark("layout"), mark("input size"), mark("layer order"), mark("head input"), mark("output"), mark("skipped")];

/// The family names, so they are translated.
const FAMILIES: [&str; 6] = [mark("Convolutional network"), mark("Recurrent network"), mark("Multilayer perceptron"), mark("Transformer"), mark("Autoencoder"), mark("Neural network")];

fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

fn white(a: f32) -> Color {
    modeldive_ui::scene::glow(a)
}

fn ceiling(values: &[f32]) -> f32 {
    let mut v: Vec<f32> = values.iter().map(|x| x.abs()).filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 1e-9;
    }
    let k = ((v.len() - 1) as f32 * 0.98) as usize;
    v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    v[k].max(1e-9)
}

/// A heat image: 0 → the panel colour, the ceiling → `color`. Negative values in blue.
fn heat(values: &[f32], color: Color) -> Vec<u32> {
    let top = ceiling(values);
    values
        .iter()
        .map(|&v| {
            let t = (v / top).clamp(-1.0, 1.0);
            if t >= 0.0 {
                pixel(c(PANEL).mix(color, t.powf(0.8)))
            } else {
                pixel(c(PANEL).mix(c(BLUE), (-t).powf(0.8)))
            }
        })
        .collect()
}

/// Downsample a `h × w` plane to at most `max` on a side (box filter).
fn shrink(plane: &[f32], h: usize, w: usize, max: usize) -> (usize, usize, Vec<f32>) {
    if h <= max && w <= max {
        return (h, w, plane.to_vec());
    }
    let f = h.max(w).div_ceil(max);
    let (oh, ow) = (h.div_ceil(f), w.div_ceil(f));
    let mut out = vec![0f32; oh * ow];
    let mut n = vec![0f32; oh * ow];
    for y in 0..h {
        for x in 0..w {
            out[(y / f) * ow + x / f] += plane[y * w + x];
            n[(y / f) * ow + x / f] += 1.0;
        }
    }
    out.iter_mut().zip(&n).for_each(|(o, n)| *o /= n.max(1.0));
    (oh, ow, out)
}

/// What came out of one node, kept small enough to draw from.
struct Rec {
    index: usize,
    name: String,
    op: String,
    shape: Vec<usize>,
    seconds: f64,
    mean: f32,
    max: f32,
    min: f32,
    /// Fraction of values that are exactly zero (after a ReLU).
    zeros: f32,
    /// A 2-D picture of the whole output, for the flow and thumbnails: (h, w, values).
    thumb: (usize, usize, Vec<f32>),
    /// For [N, C, H, W]: the strongest channels (by mean), downsampled.
    maps: Vec<(usize, Vec<f32>)>,
    map_hw: (usize, usize),
    channel_means: Vec<f32>,
    /// (channels, height, width) when the output is a feature map (2-D, or one depth slice of 3-D).
    chw: Option<(usize, usize, usize)>,
    /// 3-D maps ([N, C, D, H, W]): the same channels at every depth; `maps` holds one of them.
    slices: Vec<Vec<(usize, Vec<f32>)>>,
    /// Heat images of `maps` and of the thumbnail, made on the worker thread.
    heat: Vec<Vec<u32>>,
    thumb_heat: Vec<u32>,
    /// The output itself, when it is small enough to keep (CAM, MLP layers, the code).
    full: Option<Arc<Tensor>>,
    trace: Option<Arc<RnnTrace>>,
}

fn record(step: &graph::Step, teal: bool) -> Rec {
    let t = step.output;
    let n = t.data.len().max(1) as f32;
    let (mut lo, mut hi, mut sum, mut zeros) = (f32::INFINITY, f32::NEG_INFINITY, 0f32, 0usize);
    for &v in &t.data {
        lo = lo.min(v);
        hi = hi.max(v);
        sum += v;
        zeros += (v == 0.0) as usize;
    }
    let mut maps = Vec::new();
    let mut slices = Vec::new();
    let mut map_hw = (0, 0);
    let mut channel_means = Vec::new();
    let mut chw = None;
    
    let spatial = (t.shape.len() == 4 && t.shape[2] * t.shape[3] > 1) || (t.shape.len() == 5 && t.shape[3] * t.shape[4] > 1);
    let thumb = if spatial {
        let r = t.shape.len();
        let (ch, d, h, w) = if r == 5 { (t.shape[1], t.shape[2], t.shape[3], t.shape[4]) } else { (t.shape[1], 1, t.shape[2], t.shape[3]) };
        let plane = h * w;
        let vol = d * plane;
        chw = Some((ch, h, w));
        channel_means = (0..ch).map(|k| t.data[k * vol..(k + 1) * vol].iter().sum::<f32>() / vol as f32).collect();
        let mut order: Vec<usize> = (0..ch).collect();
        order.sort_by(|a, b| channel_means[*b].total_cmp(&channel_means[*a]));
        // Only a sample of the channels is kept (the strongest 8), downsampled to ≤ 56 px.
        for z in 0..d {
            let mut at = Vec::new();
            for &k in order.iter().take(8) {
                let start = k * vol + z * plane;
                let (sh, sw, v) = shrink(&t.data[start..start + plane], h, w, 56);
                map_hw = (sh, sw);
                at.push((k, v));
            }
            slices.push(at);
        }
        maps = slices[d / 2].clone();
        if r == 4 {
            slices.clear();
        }
        let z = d / 2;
        let mean: Vec<f32> = (0..plane).map(|i| (0..ch).map(|k| t.data[k * vol + z * plane + i]).sum::<f32>() / ch as f32).collect();
        shrink(&mean, h, w, 32)
    } else {
        // Rows × columns of whatever it is: the last dimension across.
        let cols = *t.shape.last().unwrap_or(&1).max(&1);
        let rows = t.data.len() / cols;
        if rows <= 1 {
            let side = (cols as f32).sqrt().ceil() as usize;
            let mut v = t.data.clone();
            v.resize(side * side, 0.0);
            shrink(&v, side, side, 32)
        } else if rows * cols > 4_000_000 {
            (1, 1, vec![sum / n])
        } else {
            shrink(&t.data, rows, cols, 32)
        }
    };
    let col = if teal { c(TEAL) } else { c(ORANGE) };
    let heat_maps = maps.iter().map(|(_, v)| heat(v, col)).collect();
    let thumb_heat = heat(&thumb.2, c(ORANGE));
    let keep = t.data.len() <= 300_000;
    Rec {
        index: step.index,
        name: step.node.name.clone(),
        op: step.node.op.clone(),
        shape: t.shape.clone(),
        seconds: step.seconds,
        mean: sum / n,
        max: hi,
        min: lo,
        zeros: zeros as f32 / n,
        thumb,
        maps,
        map_hw,
        channel_means,
        chw,
        slices,
        heat: heat_maps,
        thumb_heat,
        full: keep.then(|| Arc::new(t.clone())),
        trace: step.trace.cloned().map(Arc::new),
    }
}

enum Shown {
    None,
    Picture { w: usize, h: usize, px: Vec<u32>, values: Tensor },
    Tokens(Vec<String>),
    Sequence { values: Vec<f32>, features: usize },
    Vector(Vec<f32>),
}

enum NEvent {
    /// What the network answers with nothing changed inside.
    Baseline(Vec<f32>),
    Input(Shown),
    /// The input tensors by name, for the Equations style.
    Feeds(Vec<(String, Arc<Tensor>)>),
    Node(Box<Rec>),
    Done { outputs: Vec<(String, Tensor)>, seconds: f64 },
    /// A prediction per time step (recurrent networks).
    Steps(graph::steps::PerStep),
    /// Which input steps each position of each 1-D convolution reads (sequence CNNs).
    Reach(graph::steps::Reach),
    Failed(String),
}

/// A drawn layer of a CNN, autoencoder or MLP: a node doing real work, shown after the
/// activation that follows it.
#[derive(Clone)]
struct Column {
    node: usize,
    show: usize,
}

/// Where a feature-map cell looks in the input: (jump between cells, window size, centre of cell 0).
#[derive(Clone, Copy)]
struct Field {
    jump: f32,
    size: f32,
    start: f32,
}

struct Plan {
    columns: Vec<Column>,
    fields: HashMap<usize, Field>,
    /// The global-average-pool → linear head, for a true class-activation map: (feature node, weights).
    cam: Option<(usize, String)>,
}

fn plan(net: &Network) -> Plan {
    const KEY: [&str; 18] = ["Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Gemm", "MatMul", "Resize", "Upsample", "LSTM", "GRU", "QLinearConv", "QLinearMatMul", "QLinearGlobalAveragePool", "ConvInteger", "MatMulInteger", "QGemm"];
    const PASS: [&str; 22] = ["Relu", "LeakyRelu", "BatchNormalization", "Sigmoid", "Tanh", "Clip", "Elu", "Selu", "Gelu", "HardSwish", "HardSigmoid", "Mish", "PRelu", "InstanceNormalization", "Dropout", "Identity", "QuantizeLinear", "DequantizeLinear", "Swish", "GroupNormalization", "LayerNormalization", "QLinearLeakyRelu"];
    let nodes = &net.nodes;
    let mut producer: HashMap<&str, usize> = HashMap::new();
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for o in &n.outputs {
            producer.insert(o.as_str(), i);
        }
        for x in &n.inputs {
            consumers.entry(x.as_str()).or_default().push(i);
        }
    }
    let mut columns = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if !KEY.contains(&n.op.as_str()) || (matches!(n.op.as_str(), "MatMul" | "QLinearMatMul" | "MatMulInteger") && !n.inputs.iter().any(|x| net.weights.contains_key(x))) {
            continue;
        }
        let mut show = i;
        loop {
            let next = consumers.get(nodes[show].outputs[0].as_str()).map(Vec::as_slice).unwrap_or(&[]);
            match next {
                [k] if PASS.contains(&nodes[*k].op.as_str()) => show = *k,
                _ => break,
            }
        }
        columns.push(Column { node: i, show });
    }
    // Receptive fields, along each node's first input.
    let mut fields: HashMap<usize, Field> = HashMap::new();
    let mut by_name: HashMap<&str, Field> = HashMap::new();
    for p in &net.inputs {
        by_name.insert(p.name.as_str(), Field { jump: 1.0, size: 1.0, start: 0.5 });
    }
    for (i, n) in nodes.iter().enumerate() {
        let ins: Vec<Field> = n.inputs.iter().filter_map(|x| by_name.get(x.as_str()).copied()).collect();
        let Some(f) = ins.first().copied() else { continue };
        let pick = |v: Option<Vec<i64>>, d: i64| v.and_then(|v| v.last().copied()).unwrap_or(d) as f32;
        let out = match n.op.as_str() {
            "Conv" | "QLinearConv" | "ConvInteger" | "MaxPool" | "AveragePool" => {
                let wi = if n.op == "QLinearConv" { 3 } else { 1 };
                let k = if n.op.contains("Conv") { n.inputs.get(wi).and_then(|x| net.weights.get(x)).and_then(|w| w.shape.last().copied()).unwrap_or(1) as f32 } else { pick(n.ints("kernel_shape"), 1) };
                let (s, d, p) = (pick(n.ints("strides"), 1), pick(n.ints("dilations"), 1), n.ints("pads").and_then(|p| p.first().copied()).unwrap_or(0) as f32);
                let ke = d * (k - 1.0) + 1.0;
                Field { jump: f.jump * s, size: f.size + (ke - 1.0) * f.jump, start: f.start + ((ke - 1.0) / 2.0 - p) * f.jump }
            }
            "GlobalAveragePool" | "GlobalMaxPool" => Field { jump: f.jump, size: 1e6, start: f.start },
            "ConvTranspose" | "Resize" | "Upsample" => Field { jump: f.jump / 2.0, size: f.size, start: f.start },
            _ => Field { size: ins.iter().map(|g| g.size).fold(f.size, f32::max), ..f },
        };
        for o in &n.outputs {
            by_name.insert(o.as_str(), out);
        }
        fields.insert(i, out);
    }
    // GAP → (Flatten | Reshape)* → Gemm/MatMul with a weight: a true CAM.
    let mut cam = None;
    if let Some(g) = nodes.iter().position(|n| n.op == "GlobalAveragePool") {
        let mut at = g;
        loop {
            let next = consumers.get(nodes[at].outputs[0].as_str()).map(Vec::as_slice).unwrap_or(&[]);
            match next {
                [k] if matches!(nodes[*k].op.as_str(), "Flatten" | "Reshape" | "Squeeze") => at = *k,
                [k] if nodes[*k].op == "Gemm" && nodes[*k].int("transB", 0) == 1 => {
                    if let Some(&f) = producer.get(nodes[g].inputs[0].as_str()) {
                        cam = Some((f, nodes[*k].inputs[1].clone()));
                    }
                    break;
                }
                _ => break,
            }
        }
    }
    Plan { columns, fields, cam }
}

pub struct LiveNet {
    input: String,
    choosing: bool,
    stream: Option<Stream<NEvent>>,
    recs: Vec<Rec>,
    by_node: Vec<Option<usize>>,
    shown: Shown,
    outputs: Vec<(String, Tensor)>,
    feeds: Vec<(String, Arc<Tensor>)>,
    /// Counts runs, so the Equations style knows when its numbers are old.
    run_no: usize,
    seconds: f64,
    failed: Option<String>,
    cursor: f32,
    playing: bool,
    speed: f32,
    last_time: f64,
    selected: Option<usize>,
    layer: usize,
    pad: Vec<f32>,
    pad_used: bool,
    /// Runs of an example so far (each run gets another picture, sentence or signal) and the
    /// sentence it put in the box.
    sample: usize,
    sample_text: String,
    signal: usize,
    plan: Option<(usize, Plan)>,
    images: HashMap<(usize, usize), Vec<u32>>,
    cam: Option<(usize, usize, Vec<u32>, String)>,
    kernels: Option<(usize, Vec<(usize, Vec<u32>)>)>,
    started_once: bool,
    wants_run: bool,
    /// A prediction per time step, for recurrent networks.
    steps: Option<graph::steps::PerStep>,
    reach: Option<graph::steps::Reach>,
    /// The time step under the pointer in the sequence-CNN view.
    tcn_hover: Option<usize>,
    /// Which depth of 3-D feature maps is shown (0..1 through each layer's depth).
    depth: f32,
    depth_shown: f32,
    /// The flow's zoom, pan offset and drag anchor.
    zoom: f32,
    pan: (f32, f32),
    drag: Option<(f32, f32)>,
    /// Choices for graph-less PyTorch files, and the network rebuilt with them.
    choices: graph::torch::Choices,
    custom: Option<(Arc<Network>, graph::torch::Choices)>,
    custom_error: Option<String>,
    custom_base: usize,
    /// A stroke on the drawing pad is under way.
    drawing: bool,
    /// The eye's middle area as drawn last, with what it showed.
    mid_cache: Option<(String, modeldive_ui::canvas::Grabbed)>,
    /// The layer, chosen node and input file as last synced with the workspace.
    synced: (usize, Option<usize>, String),
    /// The node clicked last: its operation and its first weight, for "Open in…".
    picked: Option<(String, Option<String>)>,
    /// Trees / linear / SVM models: the row, paths and boundary slice.
    ml: ml::MlState,
    /// The input shape typed for a file that stores none, and the network it was applied to
    /// (base key, the shape text, the network with that shape).
    shape_text: String,
    shaped: Option<(usize, String, Arc<Network>)>,
    shape_error: Option<String>,
    /// Outputs of layers made weaker, stronger or silent (action `intervene`), and what the same
    /// input gave before that.
    edits: Arc<Vec<Adjust>>,
    baseline: Vec<f32>,
}

/// "1×3×224×224", "1x3x224x224" or "1, 3, 224, 224" as numbers.
fn parse_shape(s: &str) -> Option<Vec<usize>> {
    let v: Vec<usize> = s.split(|c: char| c == '×' || c == 'x' || c == 'X' || c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()).map(|p| p.parse().ok()).collect::<Option<_>>()?;
    (!v.is_empty()).then_some(v)
}

impl Default for LiveNet {
    fn default() -> Self {
        LiveNet {
            input: std::env::var("MODELDIVE_FILE").unwrap_or_default(),
            choosing: false,
            stream: None,
            recs: Vec::new(),
            by_node: Vec::new(),
            shown: Shown::None,
            outputs: Vec::new(),
            feeds: Vec::new(),
            run_no: 0,
            seconds: 0.0,
            failed: None,
            cursor: 0.0,
            playing: true,
            speed: 0.0,
            last_time: 0.0,
            selected: None,
            layer: 0,
            pad: Vec::new(),
            pad_used: false,
            sample: 3,
            sample_text: String::new(),
            signal: 0,
            plan: None,
            images: HashMap::new(),
            cam: None,
            kernels: None,
            started_once: false,
            wants_run: false,
            steps: None,
            reach: None,
            tcn_hover: None,
            depth: 0.5,
            depth_shown: 0.5,
            zoom: 1.0,
            pan: (0.0, 0.0),
            drag: None,
            choices: Default::default(),
            custom: None,
            synced: (0, None, String::new()),
            picked: None,
            custom_error: None,
            custom_base: 0,
            drawing: false,
            mid_cache: None,
            ml: Default::default(),
            shape_text: std::env::var("MODELDIVE_NET_SHAPE").unwrap_or_default(),
            shaped: None,
            shape_error: None,
            edits: Default::default(),
            baseline: Vec::new(),
        }
    }
}

fn picture_pixels(net: &Network, t: &Tensor) -> Vec<u32> {
    let (ch, h, w) = (t.shape[1], t.shape[2], t.shape[3]);
    let plane = h * w;
    let (mean, std) = net.picture_norm();
    (0..plane)
        .map(|i| {
            let v = |k: usize| (((t.data[k.min(ch - 1) * plane + i] * std[k] + mean[k]) * 255.0).clamp(0.0, 255.0)) as u32;
            0xFF00_0000 | (v(0) << 16) | (v(1) << 8) | v(2)
        })
        .collect()
}

impl LiveNet {
    fn start(&mut self, net: Arc<Network>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        if net.torch.as_ref().is_some_and(|t| t.unverified_chain) && !self.choices.chain {
            // Never run a guessed wiring silently.
            self.failed = Some(tr("This pickled model's forward() code is not in the file, and its layers sit in custom classes, so how they are wired (skip connections, branches) is unknown. Running them one after another in registration order may compute something else."));
            return;
        }
        self.run_no += 1;
        self.recs.clear();
        self.by_node = vec![None; net.nodes.len()];
        self.outputs.clear();
        self.failed = None;
        self.cursor = 0.0;
        self.playing = true;
        self.images.clear();
        self.cam = None;
        self.steps = None;
        self.reach = None;
        self.started_once = true;
        let text = self.input.clone();
        let pad = (self.pad_used && !self.pad.is_empty()).then(|| self.pad.clone());
        let signal = self.signal;
        let edits = self.edits.clone();
        self.baseline.clear();
        self.stream = Some(
            Stream::spawn_model(move |send, p| {
                p.set(0.05, tr("Preparing the input"));
                let path = std::path::Path::new(text.trim());
                let feeds = if let Some(values) = pad {
                    net.feed_text(&values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
                } else if !text.trim().is_empty() && path.is_file() {
                    net.feed_file(path)
                } else if text.trim().is_empty() {
                    match net.wants() {
                        Wants::Sequence { features } => Ok(vec![(net.inputs[0].name.clone(), net.sequence_tensor(&graph::input::signal(48, features, signal, 7)))]),
                        Wants::Vector { width } => net.feed_text(&vec!["0.5"; width].join(",")),
                        Wants::Tokens => net.feed_text("hello world"),
                        Wants::Picture { .. } | Wants::Clip { .. } => Err(modeldive_core::Error::new(tr("Choose a picture first"))),
                    }
                } else {
                    net.feed_text(&text)
                };
                let feeds = match feeds {
                    Ok(f) => net.fit_tokens(f),
                    Err(e) => {
                        send(NEvent::Failed(e.to_string()));
                        return;
                    }
                };
                let first = &feeds[0].1;
                let shown = match net.wants() {
                    Wants::Picture { .. } => {
                        // [C, H, W] inputs (detection models) are shown as [1, C, H, W].
                        let mut pic = first.clone();
                        if pic.shape.len() == 3 {
                            pic.shape.insert(0, 1);
                        }
                        Shown::Picture { w: pic.shape[3], h: pic.shape[2], px: picture_pixels(&net, &pic), values: pic }
                    }
                    Wants::Clip { channels, frames, height, width } => {
                        // The first frame stands for the clip.
                        let plane = height * width;
                        let data = (0..channels).flat_map(|c| first.data[c * frames * plane..c * frames * plane + plane].to_vec()).collect();
                        let frame = Tensor::new(vec![1, channels, height, width], data);
                        Shown::Picture { w: width, h: height, px: picture_pixels(&net, &frame), values: frame }
                    }
                    Wants::Tokens => Shown::Tokens(first.data.iter().map(|&i| net.token(i as usize)).collect()),
                    Wants::Sequence { features } => Shown::Sequence { values: first.data.clone(), features },
                    Wants::Vector { .. } => Shown::Vector(first.data.clone()),
                };
                send(NEvent::Feeds(feeds.iter().filter(|f| f.1.data.len() <= 300_000).map(|(n, t)| (n.clone(), Arc::new(t.clone()))).collect()));
                send(NEvent::Input(shown));
                let started = std::time::Instant::now();
                let total = net.nodes.len().max(1);
                let seq_conv = LiveNet::sequence_cnn(&net);
                let again = (net.family == Family::Recurrent || seq_conv || net.family == Family::Transformer).then(|| feeds.clone());
                let half = net.nodes.len() / 2;
                let ae = net.family == Family::Autoencoder;
                if !edits.is_empty() {
                    if let Some(t) = net.run(feeds.clone(), &mut |_| if p.cancelled() { graph::Flow::Stop } else { graph::Flow::Continue }).ok().and_then(|o| net.outputs.first().and_then(|x| o.get(&x.name).map(|t| t.data.clone()))) {
                        send(NEvent::Baseline(t));
                    }
                }
                modeldive_engine::inner::adjusting(&edits, || {
                let r = net.run(feeds, &mut |step| {
                    p.set(step.index as f32 / total as f32, trf("Node {} of {}", &[&(step.index + 1), &total]));
                    if p.cancelled() || !send(NEvent::Node(Box::new(record(step, ae && step.index > half)))) {
                        graph::Flow::Stop
                    } else {
                        graph::Flow::Continue
                    }
                });
                match r {
                    Ok(out) => {
                        let outputs = net.outputs.iter().filter_map(|o| out.get(&o.name).map(|t| (o.name.clone(), (**t).clone()))).collect();
                        send(NEvent::Done { outputs, seconds: started.elapsed().as_secs_f64() });
                        if let Some(feeds) = again {
                            if seq_conv {
                                if let Ok(Some(r)) = net.reach(&feeds) {
                                    send(NEvent::Reach(r));
                                }
                            }
                            if let Ok(Some(steps)) = net.per_step(feeds) {
                                send(NEvent::Steps(steps));
                            }
                        }
                    }
                    Err(e) => {
                        send(NEvent::Failed(e.to_string()));
                    }
                }
                });
            }, NEvent::Failed)
            .named(&tr("Live network")),
        );
    }

    fn pump(&mut self, net: &Network) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                NEvent::Feeds(f) => self.feeds = f,
                NEvent::Input(shown) => self.shown = shown,
                NEvent::Node(r) => {
                    if let Some(slot) = self.by_node.get_mut(r.index) {
                        *slot = Some(self.recs.len());
                    }
                    let ri = self.recs.len();
                    let mut r = r;
                    for (k, img) in std::mem::take(&mut r.heat).into_iter().enumerate() {
                        self.images.insert((ri, k), img);
                    }
                    self.images.insert((ri, 99), std::mem::take(&mut r.thumb_heat));
                    self.recs.push(*r);
                }
                NEvent::Done { outputs, seconds } => {
                    self.outputs = outputs;
                    self.seconds = seconds;
                    if std::env::var_os("MODELDIVE_AUTOSTART").is_some() {
                        let at = std::env::var("MODELDIVE_NET_AT").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
                        self.cursor = self.items(net) as f32 * at;
                        self.playing = false;
                    }
                }
                NEvent::Baseline(v) => self.baseline = v,
                NEvent::Steps(st) => self.steps = Some(st),
                NEvent::Reach(r) => self.reach = Some(r),
                NEvent::Failed(e) => {
                    if e != "Stopped" {
                        self.failed = Some(e);
                    }
                }
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn rec(&self, node: usize) -> Option<&Rec> {
        self.by_node.get(node).copied().flatten().map(|i| &self.recs[i])
    }

    fn rec_index(&self, node: usize) -> Option<usize> {
        self.by_node.get(node).copied().flatten()
    }

    /// A convolutional network over a sequence (a TCN, a 1-D CNN): only 1-D convolutions and a
    /// [N, C, T] input of numbers.
    /// Something for an example model to look at: another digit, sentence or signal each run.
    fn next_sample(&mut self, net: &Network) {
        let k = self.sample;
        self.sample += 1;
        let side = match net.wants() {
            Wants::Picture { channels: 1, height, width } if height == width => height,
            Wants::Vector { width: 64 } => 8,
            Wants::Tokens => {
                self.sample_text = crate::examples::SENTENCES[k % crate::examples::SENTENCES.len()].into();
                self.input = self.sample_text.clone();
                self.pad_used = false;
                return;
            }
            Wants::Sequence { .. } => {
                self.signal = k % 3;
                return;
            }
            _ => return,
        };
        self.input.clear();
        self.pad = crate::examples::digit(k, side);
        self.pad_used = true;
    }

    /// A picture drawn by hand becomes the input: the pad where the network has one, else a file.
    fn show_drawing(&mut self, net: &Network, v: &[f32], side: usize) -> Result<(), String> {
        let pad = match net.wants() {
            Wants::Picture { channels: 1, height, width } if height == width => height,
            Wants::Vector { width } if width >= 16 && ((width as f32).sqrt() as usize).pow(2) == width => (width as f32).sqrt() as usize,
            Wants::Picture { .. } | Wants::Clip { .. } => 0,
            _ => return Err("This network does not read pictures".into()),
        };
        if pad > 0 {
            self.input.clear();
            self.pad = crate::examples::resized(v, side, pad);
            self.pad_used = true;
        } else {
            self.input = crate::examples::drawn(v, side)?.display().to_string();
            self.pad_used = false;
        }
        Ok(())
    }

    /// The answer in a few words, from the scores of the last layer.
    fn said(&self, v: &[f32], net: &Network, example: Option<&crate::examples::Example>) -> String {
        if v.is_empty() || v.len() > 100_000 {
            return String::new();
        }
        if v.len() == 1 {
            return format!("{:.3}", v[0]);
        }
        top_of(v, 2).into_iter().map(|(i, p)| format!("{} {:.0}%", example.and_then(|e| crate::examples::answer(e.id, i)).unwrap_or_else(|| LiveNet::label(net, i)), p * 100.0)).collect::<Vec<_>>().join(", ")
    }

    /// The same answer before and after what was changed inside, for the headset's cards.
    fn compared(&self, mut scene: crate::xr::scene::Scene, net: Option<&Arc<Network>>, example: Option<&crate::examples::Example>) -> crate::xr::scene::Scene {
        if let (Some(net), false) = (net, self.edits.is_empty()) {
            let now = self.outputs.first().map(|o| o.1.data.as_slice()).unwrap_or_default();
            let info = if self.baseline.is_empty() || now.is_empty() { String::new() } else { format!("{} {} · {} {}", tr("before:"), self.said(&self.baseline, net, example), tr("after:"), self.said(now, net, example)) };
            scene.nodes.push(crate::xr::scene::Node::panel("P.compare", [0.0, 1.62, 0.0], 0.6, 0.16).label(tr("Interventions (re-run the model)")).info(info));
        }
        scene
    }

    /// A small network as one picture, from the input to the answer; None when it is a large one.
    fn small_scene(&self, name: &str, shown: usize, chosen: Option<usize>, classes: &[(String, f32)], stages: &[crate::xr::halls::CnnStage]) -> Option<crate::xr::scene::Scene> {
        use crate::xr::net_scene::{network, plumbing, NetInput, NetStage, MAX_STAGES};
        // The first Gather is the word table; later ones only pick numbers out.
        let table = self.recs.iter().position(|r| r.op == "Gather");
        let keep: Vec<usize> = (0..self.recs.len()).filter(|&i| !plumbing(&self.recs[i].op) && (self.recs[i].op != "Gather" || Some(i) == table) && self.recs[i].shape.iter().product::<usize>() > 2).collect();
        if keep.is_empty() || keep.len() > 3 * MAX_STAGES || self.recs.iter().any(|r| r.chw.is_some_and(|c| c.1.max(c.2) > 64)) {
            return None;
        }
        // A layer is shown as it is after its activation, not twice.
        let bends = |i: usize| matches!(self.recs[i].op.as_str(), "Relu" | "LeakyRelu" | "Gelu" | "Elu" | "Selu" | "HardSwish" | "Tanh" | "Sigmoid" | "Clip" | "BatchNormalization");
        let mut layers: Vec<(usize, usize)> = Vec::new();
        for i in keep {
            match layers.last_mut() {
                Some(l) if bends(i) && self.recs[i].shape == self.recs[l.1].shape => l.1 = i,
                _ => layers.push((i, i)),
            }
        }
        let name_of: std::collections::HashMap<usize, usize> = layers.iter().map(|&(a, b)| (b, a)).collect();
        let keep: Vec<usize> = layers.into_iter().map(|l| l.1).collect();
        // Too many to stand side by side: the steps with learned weights first, then evenly.
        let learned = |i: &usize| matches!(self.recs[name_of[i]].op.as_str(), "Conv" | "ConvTranspose" | "Gemm" | "MatMul" | "LSTM" | "GRU" | "RNN" | "Gather" | "Softmax");
        let mut keep = if keep.len() > MAX_STAGES { keep.iter().copied().filter(learned).collect() } else { keep };
        if keep.len() > MAX_STAGES {
            let n = keep.len();
            keep = (0..MAX_STAGES).map(|i| keep[i * (n - 1) / (MAX_STAGES - 1)]).collect();
        }
        let list: Vec<NetStage> = keep
            .iter()
            .map(|&i| {
                let r = &self.recs[i];
                let row = r.shape.iter().filter(|&&d| d > 1).count() <= 1;
                let mut stage = stages[i].clone();
                // A layer that remembers is its hidden numbers over time, not only its last output.
                if let Some(t) = r.trace.as_ref().filter(|t| t.steps > 1 && t.h.first().is_some_and(|h| h.len() >= t.steps * t.hidden)) {
                    stage.chw = None;
                    stage.thumb = (t.steps, t.hidden, t.h[0][..t.steps * t.hidden].to_vec());
                }
                let row = row && r.trace.is_none();
                NetStage { op: self.recs[name_of[&i]].op.clone(), stage, units: r.full.as_ref().filter(|_| row).map(|t| t.data.clone()).unwrap_or_default() }
            })
            .collect();
        let input = match &self.shown {
            Shown::None => NetInput::default(),
            // A file without its word list names tokens by number; the letters typed say more.
            // A network of a fixed length reads only so many letters, or gets empty places after them.
            Shown::Tokens(w) if !self.input.is_empty() && w.iter().all(|t| t.starts_with('#')) => {
                NetInput { words: self.input.chars().map(String::from).chain(std::iter::repeat("·".into())).take(w.len()).collect(), ..Default::default() }
            }
            Shown::Tokens(w) => NetInput { words: w.clone(), ..Default::default() },
            Shown::Picture { w, h, values, .. } => NetInput { rows: *h, cols: *w, values: values.data.iter().take(w * h).copied().collect(), ..Default::default() },
            Shown::Sequence { values, features } => NetInput { rows: *features, cols: values.len() / (*features).max(1), values: (0..*features).flat_map(|f| values.iter().skip(f).step_by((*features).max(1)).copied()).collect(), ..Default::default() },
            Shown::Vector(v) => {
                let side = (v.len() as f32).sqrt() as usize;
                let (rows, cols) = if side > 2 && side * side == v.len() { (side, side) } else { (1, v.len()) };
                NetInput { rows, cols, values: v.clone(), ..Default::default() }
            }
        };
        let reached = keep.iter().filter(|&&i| i < shown).count();
        Some(network("Live network", name, &input, &list, reached, chosen.and_then(|c| keep.iter().position(|&i| i == c)), classes))
    }

    fn sequence_cnn(net: &Network) -> bool {
        net.family == Family::Convolutional
            && net.picture_input().is_none()
            && !net.inputs.first().is_some_and(|p| p.integer)
            && net.inputs.first().is_some_and(|p| p.dims.len() == 3)
            && net.nodes.iter().filter(|n| n.op == "Conv").all(|n| n.ints("kernel_shape").is_none_or(|k| k.len() == 1))
    }

    fn style(net: &Network) -> Family {
        match net.family {
            Family::Convolutional if net.picture_input().is_none() && !matches!(net.wants(), Wants::Clip { .. }) => Family::Other,
            Family::Transformer => Family::Other,
            f => f,
        }
    }

    /// What the pace control steps over: layers, or time steps for recurrent nets.
    fn items(&self, net: &Network) -> usize {
        if ml::is_classical(net) {
            return self.ml.items();
        }
        match LiveNet::style(net) {
            Family::Recurrent => self.recs.iter().filter_map(|r| r.trace.as_ref()).map(|t| t.steps).max().unwrap_or(0),
            Family::Other => self.visible(net).iter().filter(|v| **v).count(),
            _ => self.plan.as_ref().map_or(0, |(_, p)| p.columns.len()),
        }
    }

    /// The final scores as probabilities, with their class indices, best first.
    fn top(&self, net: &Network, k: usize) -> Vec<(usize, f32)> {
        let _ = net;
        let Some((_, t)) = self.outputs.first() else { return Vec::new() };
        if t.data.len() < 2 || t.data.len() > 100_000 || t.shape.len() > 2 && t.shape[2..].iter().product::<usize>() > 1 {
            return Vec::new();
        }
        top_of(&t.data, k)
    }

    fn label(net: &Network, i: usize) -> String {
        net.labels.get(i).cloned().unwrap_or_else(|| format!("#{i}"))
    }
}

/// Scores (or probabilities) as probabilities with their indices, best first.
fn top_of(v: &[f32], k: usize) -> Vec<(usize, f32)> {
    {
        let v = v.to_vec();
        let v = &v;
        let probabilities = v.iter().all(|&x| (0.0..=1.0).contains(&x)) && (v.iter().sum::<f32>() - 1.0).abs() < 1e-3;
        let p: Vec<f32> = if probabilities {
            v.clone()
        } else {
            let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|x| x / s).collect()
        };
        let mut order: Vec<usize> = (0..p.len()).collect();
        order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
        order.into_iter().take(k).map(|i| (i, p[i])).collect()
    }
}

impl LiveNet {
    /// Steps per second that suit this kind of network.
    fn base_speed(net: &Network) -> f32 {
        if ml::is_classical(net) {
            return 4.0;
        }
        match LiveNet::style(net) {
            Family::Recurrent => 14.0,
            Family::Other => 10.0,
            Family::Mlp => 2.5,
            _ => 6.0,
        }
    }

    /// Keep the chosen layer (of the recurrent tape), the chosen node (as the unit) and an input
    /// file in step with the workspace: a change made here is written there, otherwise a change
    /// made elsewhere is taken.
    fn sync(&mut self, ws: &mut crate::workspace::Workspace) {
        if self.layer != self.synced.0 {
            ws.layer = Some(self.layer);
        } else if let Some(l) = ws.layer.filter(|&l| l != self.layer) {
            self.layer = l;
        }
        if self.selected != self.synced.1 {
            ws.unit = self.selected;
        } else if ws.unit.is_some() && ws.unit != self.selected {
            self.selected = ws.unit;
        }
        if self.input != self.synced.2 {
            if std::path::Path::new(self.input.trim()).is_file() {
                ws.file = Some(self.input.trim().to_string());
            }
        } else if let Some(f) = ws.file.as_ref().filter(|f| **f != self.input && std::path::Path::new(f.as_str()).is_file()) {
            self.input = f.clone();
            self.pad_used = false;
        }
        self.synced = (self.layer, self.selected, self.input.clone());
    }
}

impl View for LiveNet {
    fn name(&self) -> &'static str {
        mark("Live network")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Run any network on your input and watch every layer fire, drawn in the style of its family")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        matches!(kind, ModelKind::Network(_))
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = LiveNet::default();
    }
    /// The headset scene (6k round two): every recorded layer's real output — feature maps of
    /// the strongest channels as planes, channel means beside them, min/max/mean/zeros in place.
    fn scene(&self, ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        use crate::xr::halls::{cnn, CnnStage};
        if self.recs.is_empty() {
            return None;
        }
        let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        // Every stage that has run; while the window's replay is under way, the stages it has reached.
        let shown = if self.cursor <= 1.0 { self.recs.len() } else { (self.cursor.ceil() as usize).clamp(1, self.recs.len()) };
        let stages: Vec<CnnStage> = self
            .recs
            .iter()
            .map(|r| CnnStage {
                index: r.index,
                label: format!("{} {}", r.op, r.name.chars().take(18).collect::<String>()),
                info: format!("{:?} · min {:.3} · max {:.3} · mean {:.3} · {:.0}% zero · {:.1} ms", r.shape, r.min, r.max, r.mean, r.zeros * 100.0, r.seconds * 1000.0),
                chw: r.chw,
                thumb: r.thumb.clone(),
                maps: r.maps.clone(),
                map_hw: r.map_hw,
                channel_means: r.channel_means.clone(),
                zeros: r.zeros,
                seconds: r.seconds,
            })
            .collect();
        let chosen = ctx.ws.layer.and_then(|l| self.recs.iter().take(shown).position(|r| r.index == l));
        // The answer, once the whole network has run.
        let net = ctx.model.as_ref().and_then(|m| m.network.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok());
        let example = ctx.model.as_ref().and_then(|m| m.path.to_str().and_then(crate::examples::of));
        let classes: Vec<(String, f32)> = match net {
            Some(net) => {
                self.top(net, 8).into_iter().map(|(i, p)| (example.and_then(|e| crate::examples::answer(e.id, i)).unwrap_or_else(|| if net.labels.is_empty() && example.is_some() { format!("{} {}", tr("Group"), i + 1) } else { Self::label(net, i) }), p)).collect()
            }
            _ => Vec::new(),
        };
        if let Some(s) = self.small_scene(&name, shown, chosen, &classes, &stages) {
            return Some(self.compared(s, net, example));
        }
        // Walked through, a large network gives its answer when the replay gets to the end.
        let classes = if shown == self.recs.len() { classes } else { Vec::new() };
        Some(self.compared(cnn("Live network", &name, &stages[..shown], self.recs.len(), chosen, &classes), net, example))
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("png" | "jpg" | "jpeg" | "bmp" | "webp" | "wav" | "mp3" | "m4a" | "flac" | "ogg" | "csv" | "tsv" | "json" | "jsonl" | "txt"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.input = path.to_string();
        self.pad_used = false;
    }

    fn context(&self, ctx: &Ctx) -> String {
        let Some(net) = ctx.model.as_ref().and_then(|m| m.network.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) else { return "Live network view: the network is not loaded yet.".into() };
        let mut s = format!(
            "Live network view. {} ({}), {} nodes, {} layers, {} parameters. Input {:?}: {}. ",
            net.family.title(),
            net.origin,
            net.nodes.len(),
            net.layers(),
            net.params,
            net.inputs.first().map(|p| p.dims.clone()).unwrap_or_default(),
            if self.input.is_empty() { "built-in example".to_string() } else { self.input.clone() }
        );
        if let Some(e) = &self.failed {
            s.push_str(&format!("The last run failed: {e}. "));
        }
        if !self.recs.is_empty() {
            s.push_str(&format!("Ran {} nodes in {:.2} ms. ", self.recs.len(), self.seconds * 1000.0));
            let top = self.top(net, 5);
            if !top.is_empty() {
                let list: Vec<String> = top.iter().map(|(i, p)| format!("{} {:.1}%", LiveNet::label(net, *i), p * 100.0)).collect();
                s.push_str(&format!("Top predictions: {}. ", list.join(", ")));
            }
            let mut slow: Vec<&Rec> = self.recs.iter().collect();
            slow.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
            s.push_str(&format!("Slowest nodes: {}. ", slow.iter().take(3).map(|r| format!("{} ({}) {:.2} ms", r.name, r.op, r.seconds * 1000.0)).collect::<Vec<_>>().join(", ")));
            let sparse: Vec<String> = self.recs.iter().filter(|r| r.op == "Relu" && r.zeros > 0.7).take(4).map(|r| format!("{} {:.0}% zeros", r.name, r.zeros * 100.0)).collect();
            if !sparse.is_empty() {
                s.push_str(&format!("Very sparse activations: {}. ", sparse.join(", ")));
            }
            let big = self.recs.iter().max_by(|a, b| a.max.total_cmp(&b.max)).map(|r| format!("Largest activation {:.3} at {} ({}). ", r.max, r.name, r.op));
            s.push_str(&big.unwrap_or_default());
            for r in self.recs.iter().filter(|r| r.trace.is_some()) {
                let t = r.trace.as_ref().unwrap();
                let mut line = format!("{} {}: {} steps, {} units, {} direction(s)", t.cell.name(), r.name, t.steps, t.hidden, t.directions);
                if t.cell == Cell::Lstm {
                    let f = &t.gates[1][0];
                    line.push_str(&format!(", mean forget gate {:.2}", f.iter().sum::<f32>() / f.len().max(1) as f32));
                }
                s.push_str(&line);
                s.push_str(". ");
            }
        }
        s
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Run the network"), "General networks (CNN, RNN, MLP, tabular models): run the network on an input file (picture, audio, CSV) or the built-in example and show it layer by layer.").str("input", "Input file path or text (default: the built-in example).").str("text", "Same as input.").str("path", "Same as input.").str("drawing", "Networks that read a picture: one drawn by hand, a square of digits from 0 (empty) to 9 (full), row by row.").int("digit", "Networks that read a picture: a handwritten digit, 0 to 9.").range(0.0, 9.0).long(),
            A::new("intervene", mark("Intervene and re-run"), "General networks: make one output of a layer (a channel, a hidden number) weaker, stronger or silent, or a whole layer, and run the same input again so the answers before and after can be compared. clear=true removes every change. The file is never changed.").int("layer", "The layer's node number, as the scene gives it.").range(0.0, 1.0e6).int("unit", "One output of it (default: all of them).").range(0.0, 1.0e6).num("scale", "What it is multiplied by: 0 silent (default), 0.5 half, 2 twice.").num("add", "What is added to it (default 0).").bool("clear", "Remove every change.").long(),
            super::eqflow::pane::action(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action == "equations" {
            return Some(ctx.eq.act(&mut ctx.settings, args));
        }
        if action == "intervene" {
            use modeldive_core::Json;
            let Runner::Ready(net) = ctx.model.as_mut()?.network() else { return Some("The network is still loading".into()) };
            let mut edits = if args.get("clear").and_then(Json::as_bool) == Some(true) { Vec::new() } else { self.edits.to_vec() };
            let mut said = "Every change is undone".to_string();
            if let Some(shown) = args.get("layer").and_then(Json::as_i64) {
                // What is shown is a layer after its activation; what is changed is the layer.
                let Some(layer) = net.nodes.iter().take(shown.max(0) as usize + 1).rposition(|n| graph::is_layer(&n.op) && n.inputs.iter().any(|i| net.weights.contains_key(i))) else {
                    return Some("Nothing with learned weights comes before this step".into());
                };
                let unit = args.get("unit").and_then(Json::as_i64).map(|u| u.max(0) as usize);
                let num = |k: &str, or: f64| args.get(k).and_then(Json::as_f64).filter(|v| v.is_finite()).unwrap_or(or).clamp(-1e4, 1e4) as f32;
                let (scale, add) = (num("scale", 0.0), num("add", 0.0));
                edits.retain(|e| (e.layer, e.unit) != (layer, unit));
                edits.push(Adjust { layer, unit, scale, add });
                said = format!("{}{} × {scale}", net.nodes[layer].name, unit.map(|u| format!(" #{u}")).unwrap_or_default());
            }
            self.edits = Arc::new(edits);
            self.start(net);
            return Some(format!("{said}: running again on the same input"));
        }
        if action != "run" {
            return None;
        }
        let drawn = match (args.get("drawing").and_then(|v| v.as_str()), args.get("digit").and_then(|v| v.as_i64())) {
            (Some(d), _) => match crate::examples::drawing(d) {
                Some(d) => Some(d),
                None => return Some("The drawing is a square of digits, 8 to 64 on a side".into()),
            },
            (None, Some(k)) => Some((crate::examples::digit(k.max(0) as usize, 28), 28)),
            _ => None,
        };
        if let Some(i) = args.get("input").or_else(|| args.get("text")).or_else(|| args.get("path")).and_then(|v| v.as_str()) {
            self.input = i.to_string();
            self.pad_used = false;
        }
        let m = ctx.model.as_mut()?;
        let example = m.path.to_str().and_then(crate::examples::of);
        match m.network() {
            Runner::Ready(net) => {
                if let Some((v, side)) = &drawn {
                    if let Err(e) = self.show_drawing(&net, v, *side) {
                        return Some(e);
                    }
                }
                let free = drawn.is_none() && (self.input.trim().is_empty() || self.input == self.sample_text);
                if free && example.is_some() {
                    self.next_sample(&net);
                } else if free && !self.pad_used && matches!(net.wants(), Wants::Picture { .. } | Wants::Clip { .. }) {
                    // A picture network of your own, and no picture given: it looks at a drawn digit
                    // (it used to say that it ran, and wait for a picture).
                    match crate::examples::picture(self.sample) {
                        Ok(f) => {
                            self.sample += 1;
                            self.sample_text = f.display().to_string();
                            self.input = self.sample_text.clone();
                        }
                        Err(e) => return Some(e),
                    }
                }
                self.start(net);
                Some(format!("Running the network on {}", if self.input.is_empty() { "the built-in example" } else { &self.input }))
            }
            Runner::Loading(..) => Some("The network is still loading".into()),
            Runner::Failed(e) => Some(format!("The network cannot run: {e}")),
        }
    }

    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(f) = &target.file {
            self.input = f.clone();
            self.pad_used = false;
        }
        self.wants_run |= target.run;
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.sync(&mut ctx.ws);
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let (registry_family, registry_name) = (m.family.family.id, m.family.family.name);
        let net = match m.network() {
            Runner::Ready(n) => n,
            Runner::Loading(k, msg) => {
                working(ui, r, &format!("{}: {msg}", tr("Loading the network")), k);
                ui.state.animating = true;
                return;
            }
            Runner::Failed(e) => {
                error(ui, r, &e);
                return;
            }
        };
        let path = m.path.clone();
        // A graph-less PyTorch file rebuilt with the person's choices replaces the loaded one.
        let base = net.clone();
        let base_key = Arc::as_ptr(&base) as usize;
        let net = match &self.custom {
            Some((n, c)) if *c == self.choices && self.custom_base == base_key => n.clone(),
            _ => base.clone(),
        };
        // A picture input whose shape the file leaves open: the shape typed below, once applied.
        let open_shape = base.picture_shape_unknown();
        if open_shape && self.shape_text.is_empty() {
            if let Some((c, h, w)) = base.picture_input() {
                let p = &base.inputs[0];
                self.shape_text = if p.dims.len() == 3 { format!("{c}×{h}×{w}") } else { format!("1×{c}×{h}×{w}") };
            }
        }
        if open_shape && self.shaped.as_ref().is_none_or(|(k, _, _)| *k != base_key) && std::env::var_os("MODELDIVE_NET_SHAPE").is_some() {
            if let Some(n) = parse_shape(&self.shape_text).and_then(|d| net.with_input_dims(&d)) {
                self.shaped = Some((base_key, self.shape_text.clone(), Arc::new(n)));
            }
        }
        let net = match &self.shaped {
            Some((k, _, n)) if *k == base_key && open_shape => n.clone(),
            _ => net,
        };
        // The plan first: finishing a run reads it (to jump the replay to the end).
        let key = Arc::as_ptr(&net) as usize;
        if self.plan.as_ref().is_none_or(|(k, _)| *k != key) {
            self.plan = Some((key, plan(&net)));
            self.kernels = None;
            self.mid_cache = None;
        }
        self.pump(&net);
        self.apply_depth(&net);
        let style = LiveNet::style(&net);
        if self.speed == 0.0 {
            self.speed = LiveNet::base_speed(&net);
        }
        let wants = net.wants();
        if self.pad.is_empty() {
            if let Wants::Vector { width } = wants {
                let side = (width as f32).sqrt().round() as usize;
                if side * side == width && (8..=32).contains(&side) {
                    self.pad = vec![0.0; width];
                }
            }
        }
        // Input bar.
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Run")).max(ui.button_width(&tr("Stop"))).max(100.0);
        let (go, field) = bar.take_right(go_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, mut field) = field.take_right(choose_w);
        if matches!(wants, Wants::Sequence { .. }) && !ml::is_classical(&net) {
            let names = [mark("sine"), mark("square"), mark("saw"), mark("noise")];
            let (seg, f) = field.take_right(250.0);
            field = f;
            let chosen = if self.input.trim().is_empty() { self.signal } else { usize::MAX };
            if let Some(k) = super::segmented(ui, seg.pad(0.0, 6.0, 8.0, 6.0), &names, chosen) {
                self.signal = k;
                self.input.clear();
                self.start(net.clone());
            }
        }
        let hint = match wants {
            Wants::Picture { .. } => tr("A picture (png, jpg…) — or drop one here"),
            Wants::Clip { .. } => tr("A picture to make a moving clip from — or numbers (CSV)"),
            Wants::Tokens => tr("Text to read, or a file"),
            Wants::Sequence { .. } => tr("Numbers (CSV) or a file — empty uses the signal"),
            Wants::Vector { width } => trf("{} numbers, a CSV file — or draw below", &[&width]),
        };
        let field = match (&self.picked, self.selected) {
            (Some((op, weight)), Some(unit)) => {
                let ow = crate::components::open_in_width(ui);
                let (b, rest) = field.take_right(ow + 8.0);
                let mut target = crate::workspace::Target::new();
                target.unit = Some(unit);
                let mut choices = vec![(mark("Architecture"), target.clone()), (mark("Tutorial"), target.clone().term(term_for_op(op)))];
                if let Some(w) = weight {
                    choices.insert(0, (mark("Tensors"), target.clone().tensor(w)));
                }
                crate::components::open_in_menu(ui, ctx, Rect::new(b.x, b.y + 6.0, ow, b.h - 12.0), None, id("net-open-in"), &choices);
                rest
            }
            _ => field,
        };
        if ui.text_field(id("net-input"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.input, &hint) {
            self.pad_used = false;
        }
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        let can_run = !matches!(wants, Wants::Picture { .. } | Wants::Clip { .. }) || !self.input.trim().is_empty();
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Run"), ButtonKind::Primary, can_run) || (!self.started_once && can_run && std::env::var_os("MODELDIVE_AUTOSTART").is_some()) {
            self.start(net.clone());
        }
        let mut rest = rest;
        // The facts and choices of the network in use (rebuilt or as loaded).
        if let Some(info) = net.torch.clone().or_else(|| base.torch.clone()) {
            let (row, below) = rest.take_top(34.0);
            rest = below;
            self.torch_controls(ui, &base, base_key, &info, &path, row.pad(0.0, 8.0, 0.0, 0.0));
        }
        if open_shape {
            let (row, below) = rest.take_top(34.0);
            rest = below;
            let row = row.pad(0.0, 6.0, 0.0, 2.0);
            let label = tr("Input shape — this file does not store one:");
            let lw = ui.text_width(&label, 11.0, Font::Regular) + 12.0;
            ui.label(Rect::new(row.x, row.y + 4.0, lw, 18.0), &label, 11.0, Font::Regular, c(MUTED));
            let apply_w = ui.button_width(&tr("Apply")).max(80.0);
            let field = Rect::new(row.x + lw, row.y, 170.0, row.h);
            ui.text_field(id("net-shape"), field, &mut self.shape_text, "1×3×224×224");
            let applied = self.shaped.as_ref().is_some_and(|(k, s, _)| *k == base_key && *s == self.shape_text);
            if ui.button_enabled(Rect::new(field.x + field.w + 8.0, row.y, apply_w, row.h), &tr("Apply"), ButtonKind::Normal, !applied && self.stream.is_none()) {
                match parse_shape(&self.shape_text).and_then(|d| base.with_input_dims(&d)) {
                    Some(n) => {
                        self.shaped = Some((base_key, self.shape_text.clone(), Arc::new(n)));
                        self.shape_error = None;
                        self.recs.clear();
                        self.outputs.clear();
                    }
                    None => self.shape_error = Some(trf("A shape of {} numbers, each at least 1", &[&base.inputs[0].dims.len()])),
                }
            }
            let note = match (&self.shape_error, applied) {
                (Some(e), _) => e.clone(),
                (None, true) => tr("in use"),
                (None, false) => tr("press Apply to use it"),
            };
            ui.label(Rect::new(field.x + field.w + apply_w + 18.0, row.y + 4.0, 260.0, 18.0), &note, 10.0, Font::Mono, c(if self.shape_error.is_some() { PINK } else { MUTED }));
        }
        let r = rest.pad(0.0, 8.0, 0.0, 0.0);
        ui.state.rtl = false;
        // The stage and its top strip.
        let input_shape = net.inputs.first().map(|p| p.dims.iter().map(|d| d.map_or("n".to_string(), |v| v.to_string())).collect::<Vec<_>>().join("×")).unwrap_or_default();
        // Tree ensembles and linear models have no layers: the registry names them, and the
        // count is of the graph's operations.
        let (family_word, layer_row) = if net.layers() == 0 && registry_family != "unknown" {
            (tr_dyn(registry_name), (tr("OPERATIONS"), net.nodes.len().to_string()))
        } else {
            (tr_dyn(net.family.title()), (tr("LAYERS"), net.layers().to_string()))
        };
        let items = [
            (tr("FAMILY"), family_word),
            layer_row,
            (tr("PARAMETERS"), crate::util::count(net.params as f64)),
            (tr("INPUT"), input_shape),
            (tr("TIME"), if self.outputs.is_empty() { "—".into() } else { format!("{:.2} ms", self.seconds * 1000.0) }),
        ];
        let status = if self.stream.is_some() { tr("● running") } else if self.recs.is_empty() { tr("ready") } else { tr("done") };
        let inner = stage(ui, r, &items, &status, self.stream.is_some());
        // Every tooltip of this view stays on the stage and clear of what it describes.
        ui.state.tooltip_bounds = Some(r);
        // The equations have a clock of their own; one is enough.
        let body = if ctx.eq.on(&mut ctx.settings) && self.stream.is_none() && (ml::is_classical(&net) || !self.recs.is_empty()) {
            inner
        } else {
            let (pace, body) = inner.take_bottom(38.0);
            self.pace(ui, &net, pace.pad(0.0, 4.0, 0.0, 0.0));
            body
        };
        if ml::is_classical(&net) {
            // Classical models are evaluated here, row by row; the streamed run is not needed.
            self.classical(ui, ctx, &net, body);
            return;
        }
        if let Some(e) = &self.failed {
            ui.paragraph(body.pad(0.0, 10.0, 0.0, 0.0), e, 12.0, Font::Mono, c(PINK));
            return;
        }
        if self.recs.is_empty() && self.stream.is_none() {
            let msg = match wants {
                Wants::Picture { .. } | Wants::Clip { .. } => tr("choose a picture and press Run"),
                _ => tr("press Run to send the input through the network"),
            };
            if style == Family::Mlp && !self.pad.is_empty() {
                self.lattice(ui, &net, body);
                if std::mem::take(&mut self.wants_run) {
                    self.start(net.clone());
                }
            } else {
                ui.label_center(body, &msg, 12.0, Font::Mono, c(MUTED));
            }
            return;
        }
        let (bar, body) = body.take_top(32.0);
        if ctx.eq.switch(ui, bar.pad(0.0, 0.0, 0.0, 4.0), &mut ctx.settings) {
            self.equations(ui, ctx, &net, body);
        } else {
        match style {
            _ if LiveNet::sequence_cnn(&net) => self.tcn(ui, &net, body),
            Family::Convolutional => self.eye(ui, &net, body),
            Family::Recurrent => self.tape(ui, &net, body),
            Family::Mlp => self.lattice(ui, &net, body),
            Family::Autoencoder => self.hourglass(ui, &net, body),
            _ if self.has_step_lane() => {
                let (strip, rest) = body.take_bottom(lane::LANE_H);
                self.flow(ui, &net, rest);
                self.step_lane(ui, &net, strip);
            }
            _ => self.flow(ui, &net, body),
        }
        }
        // A request made while a run is still going waits for it to finish.
        if self.wants_run && self.stream.is_none() {
            self.wants_run = false;
            self.start(net.clone());
        }
    }
}

/// The dark stage with a strip of facts on top; returns the area inside.
fn stage(ui: &mut Ui, r: Rect, items: &[(String, String)], status: &str, live: bool) -> Rect {
    ui.canvas.fill_round_rect(r, 10.0, c(BG));
    let (strip, rest) = r.take_top(26.0);
    let mut x = strip.x + 12.0;
    // The facts stop where the status begins.
    let end = strip.right() - 24.0 - ui.text_width(status, 10.5, Font::Mono);
    for (k, v) in items {
        let kw = ui.text_width(k, 9.5, Font::Mono);
        let vw = ui.text_width(v, 10.5, Font::Mono).min(end - x - kw - 10.0);
        if vw < 24.0 {
            break;
        }
        ui.label(Rect::new(x, strip.y + 4.0, kw + 4.0, strip.h - 4.0), k, 9.5, Font::Mono, c(MUTED));
        ui.label(Rect::new(x + kw + 6.0, strip.y + 4.0, vw + 4.0, strip.h - 4.0), v, 10.5, Font::Mono, c(INK));
        x += kw + vw + 22.0;
    }
    ui.label_right(Rect::new(strip.x, strip.y + 4.0, strip.w - 12.0, strip.h - 4.0), status, 10.5, Font::Mono, c(if live { ORANGE } else { MUTED }));
    ui.canvas.fill_rect(Rect::new(strip.x + 8.0, strip.bottom(), strip.w - 16.0, 1.0), white(0.06));
    rest.inset(10.0)
}

fn panel(ui: &mut Ui, r: Rect, title: &str) -> Rect {
    ui.canvas.fill_round_rect(r, 4.0, c(PANEL));
    ui.canvas.stroke_round_rect(r, 4.0, 1.0, white(0.07));
    ui.label(Rect::new(r.x + 8.0, r.y + 4.0, r.w - 16.0, 16.0), title, 9.5, Font::Bold, c(INK));
    r.pad(8.0, 24.0, 8.0, 8.0)
}

/// Fit a `w × h` picture inside `r`, centred.
fn fit(r: Rect, w: usize, h: usize) -> Rect {
    let aspect = w as f32 / h.max(1) as f32;
    let (mut dw, mut dh) = (r.w, r.w / aspect);
    if dh > r.h {
        dh = r.h;
        dw = dh * aspect;
    }
    Rect::new(r.x + (r.w - dw) / 2.0, r.y + (r.h - dh) / 2.0, dw, dh)
}

fn fmt_shape(s: &[usize]) -> String {
    s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("×")
}

/// Short words for an operator, for column captions.
fn caption(net: &Network, node: usize) -> String {
    let n = &net.nodes[node];
    let wi = if n.op == "QLinearConv" { 3 } else { 1 };
    let k = n.ints("kernel_shape").or_else(|| net.weights.get(n.inputs.get(wi)?).map(|w| w.shape.iter().skip(2).map(|&d| d as i64).collect()));
    let s = n.ints("strides").and_then(|s| s.first().copied()).unwrap_or(1);
    match n.op.as_str() {
        "Conv" | "QLinearConv" | "ConvInteger" | "ConvTranspose" | "MaxPool" | "AveragePool" => {
            let name = match n.op.as_str() {
                "Conv" | "QLinearConv" | "ConvInteger" => "conv",
                "ConvTranspose" => "up-conv",
                "MaxPool" => "max",
                _ => "avg",
            };
            let k = k.and_then(|k| k.first().copied()).unwrap_or(1);
            if s > 1 { format!("{name} {k}×{k}/{s}") } else { format!("{name} {k}×{k}") }
        }
        "GlobalAveragePool" => "gap".into(),
        "GlobalMaxPool" => "gmp".into(),
        "Gemm" | "MatMul" | "QLinearMatMul" | "MatMulInteger" | "QGemm" => "linear".into(),
        "QLinearGlobalAveragePool" => "gap".into(),
        other => other.to_lowercase(),
    }
}

fn op_color(op: &str) -> Color {
    c(match op {
        "Conv" | "ConvTranspose" | "QLinearConv" | "ConvInteger" => ORANGE,
        "Gemm" | "MatMul" | "Attention" => BLUE,
        "Relu" | "LeakyRelu" | "Sigmoid" | "Tanh" | "Gelu" | "Elu" | "Selu" | "HardSwish" | "HardSigmoid" | "Mish" | "Softplus" | "PRelu" | "Clip" | "Softmax" | "LogSoftmax" => TEAL,
        "BatchNormalization" | "LayerNormalization" | "InstanceNormalization" => GOLD,
        "MaxPool" | "AveragePool" | "GlobalAveragePool" | "GlobalMaxPool" | "Resize" | "Upsample" => PINK,
        "LSTM" | "GRU" | "RNN" => PURPLE,
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Sqrt" | "Exp" | "Log" | "Neg" | "Abs" | "Erf" | "Where" => 0xc9a46b,
        _ => 0x6f7480,
    })
}

/// Words for how a fact about a rebuilt PyTorch network is known (translated).
fn how_word(h: graph::torch::How) -> String {
    use graph::torch::How;
    tr(match h {
        How::Recorded => "recorded in the file",
        How::Inferred => "inferred from shapes",
        How::Assumed => "assumed",
        How::Chosen => "your choice",
    })
}

impl LiveNet {
    /// For graph-less PyTorch files: what was rebuilt and how it is known, with dropdowns for what
    /// the file does not say (activation, pooling, layout). A change rebuilds the network and reruns it.
    fn torch_controls(&mut self, ui: &mut Ui, base: &Arc<Network>, base_key: usize, info: &graph::torch::TorchInfo, path: &std::path::Path, r: Rect) {
        use graph::torch::{Act, PoolKind};
        let mut changed = false;
        let mut at = r.x;
        let mut field = |ui: &mut Ui, label: &str, w: f32| -> Rect {
            let lw = ui.text_width(label, 10.0, Font::Mono) + 6.0;
            ui.label(Rect::new(at, r.y + 6.0, lw, 14.0), label, 10.0, Font::Mono, c(MUTED));
            let d = Rect::new(at + lw, r.y, w, 26.0);
            at += lw + w + 14.0;
            d
        };
        if let Some(act) = info.activation {
            let names: Vec<String> = Act::ALL.iter().map(|a| a.title().to_string()).collect();
            let chosen = Act::ALL.iter().position(|a| *a == act).unwrap_or(0);
            let d = field(ui, &tr("activation"), 120.0);
            if let Some(k) = ui.dropdown(id("net-act"), d, &names, chosen) {
                self.choices.activation = Some(Act::ALL[k]);
                changed = true;
            }
        }
        if let Some(kind) = info.pool {
            let names = vec![tr("max pooling"), tr("average pooling")];
            let d = field(ui, &tr("pooling"), 150.0);
            if let Some(k) = ui.dropdown(id("net-pool"), d, &names, (kind == PoolKind::Avg) as usize) {
                self.choices.pool = Some(if k == 0 { PoolKind::Max } else { PoolKind::Avg });
                changed = true;
            }
        }
        if info.layouts.len() > 1 {
            let d = field(ui, &tr("layout"), 330.0);
            if let Some(k) = ui.dropdown(id("net-layout"), d, &info.layouts, info.layout) {
                self.choices.layout = Some(k);
                changed = true;
            }
        }
        if info.unverified_chain && !self.choices.chain {
            let label = tr("Run as a plain chain anyway");
            let w = ui.button_width(&label) + 16.0;
            if ui.button(Rect::new(at, r.y, w, 26.0), &label, ButtonKind::Normal) {
                self.choices.chain = true;
                self.start(base.clone());
            }
            at += w + 14.0;
        }
        // What is known, and how.
        let facts: Vec<String> = info.guesses.iter().map(|g| format!("{} {} · {}", tr_dyn(g.what), g.value, how_word(g.how))).collect();
        let text = facts.join("   ");
        let note = Rect::new(at, r.y + 6.0, (r.right() - at).max(0.0), 14.0);
        ui.label(note, &text, 9.0, Font::Mono, c(MUTED));
        ui.tooltip(note, facts.join("\n"));
        if let Some(e) = &self.custom_error {
            ui.label(Rect::new(at, r.y + 18.0, (r.right() - at).max(0.0), 12.0), e, 9.0, Font::Mono, c(PINK));
        }
        if changed {
            match Network::open_with(path, &self.choices) {
                Ok(n) => {
                    let n = Arc::new(n);
                    self.custom = Some((n.clone(), self.choices.clone()));
                    self.custom_base = base_key;
                    self.custom_error = None;
                    self.plan = None;
                    self.start(n);
                }
                Err(e) => {
                    self.custom_error = Some(e.to_string());
                    let _ = base;
                }
            }
        }
    }

    /// Show the chosen depth slice of 3-D feature maps (images rebuilt when it moves).
    fn apply_depth(&mut self, net: &Network) {
        if (self.depth - self.depth_shown).abs() < 1e-3 {
            return;
        }
        self.depth_shown = self.depth;
        let half = net.nodes.len() / 2;
        for (ri, r) in self.recs.iter_mut().enumerate() {
            if r.slices.is_empty() {
                continue;
            }
            let z = ((r.slices.len() - 1) as f32 * self.depth).round() as usize;
            r.maps = r.slices[z].clone();
            let col = if net.family == Family::Autoencoder && r.index > half { c(TEAL) } else { c(ORANGE) };
            for (k, (_, v)) in r.maps.iter().enumerate() {
                self.images.insert((ri, k), heat(v, col));
            }
        }
    }

    /// Play / pause, one step, speed, and a scrubber over layers or time steps.
    fn pace(&mut self, ui: &mut Ui, net: &Network, r: Rect) {
        let total = self.items(net);
        let now = ui.input.time;
        let dt = if self.last_time > 0.0 { (now - self.last_time).clamp(0.0, 0.1) as f32 } else { 0.0 };
        self.last_time = now;
        if self.playing && total > 0 {
            if self.cursor < total as f32 {
                self.cursor = (self.cursor + dt * self.speed).min(total as f32);
                ui.state.animating = true;
            } else {
                self.playing = false;
            }
        }
        use crate::components::playback::{transport, Event, Transport};
        // Speeds are multiples of the rate that suits this kind of network.
        let base = LiveNet::base_speed(net);
        const TIMES: [f32; 4] = [0.5, 1.0, 2.0, 4.0];
        let speeds: Vec<String> = ["½×", "1×", "2×", "4×"].iter().map(|s| s.to_string()).collect();
        let speed = TIMES.iter().enumerate().min_by(|a, b| (a.1 * base - self.speed).abs().total_cmp(&(b.1 * base - self.speed).abs())).map_or(1, |(i, _)| i);
        let unit = if ml::is_classical(net) { self.ml.unit() } else if LiveNet::style(net) == Family::Recurrent { tr("step") } else { tr("layer") };
        let count = format!("{unit} {} / {total}", (self.cursor.ceil() as usize).min(total));
        let bar = Transport { playing: self.playing, position: self.cursor, len: total.max(1), speeds: &speeds, speed, start: true, ticks: None, segments: None, tip: None, count, extra_w: 0.0, ink: c(INK), accent: c(TEAL) };
        let (events, _) = transport(ui, r, id("net-transport"), &bar);
        for e in events {
            match e {
                Event::Start => {
                    self.cursor = 0.0;
                    self.playing = false;
                }
                Event::Back => {
                    self.playing = false;
                    self.cursor = (self.cursor.ceil() - 1.0).max(0.0);
                }
                Event::Toggle => {
                    if !self.playing && self.cursor >= total as f32 {
                        self.cursor = 0.0;
                    }
                    self.playing = !self.playing;
                }
                Event::Next => {
                    self.playing = false;
                    self.cursor = (self.cursor.floor() + 1.0).min(total as f32);
                }
                Event::Speed(k) => self.speed = TIMES[k] * base,
                Event::Seek(p) => {
                    self.cursor = p.min(total as f32);
                    self.playing = false;
                }
            }
        }
    }

    /// How far the replay has got through column / item `i`: 0 not yet, 1 fully shown.
    fn lit(&self, i: usize) -> f32 {
        (self.cursor - i as f32).clamp(0.0, 1.0)
    }

    /// The input picture at display size (cached): small pictures are smoothed once, here.
    fn display_picture(&mut self) -> (usize, usize) {
        let Shown::Picture { w, h, px, .. } = &self.shown else { return (1, 1) };
        let (dw, dh) = if *w < 160 { let f = 192 / (*w).max(*h).max(1); (w * f.max(1), h * f.max(1)) } else { (*w, *h) };
        self.images.entry((usize::MAX, 0)).or_insert_with(|| {
            
            if (dw, dh) == (*w, *h) { px.clone() } else { upscale(px, *w, *h, dw, dh) }
        });
        (dw, dh)
    }

    fn top_bars(&self, ui: &mut Ui, net: &Network, a: Rect, k: usize) {
        let top = self.top(net, k);
        self.bars(ui, net, a, k, top);
    }

    fn bars(&self, ui: &mut Ui, net: &Network, a: Rect, k: usize, top: Vec<(usize, f32)>) {
        if top.is_empty() {
            if let Some((_, t)) = self.outputs.first() {
                ui.label(a, &format!("{} {}", tr("OUTPUT"), fmt_shape(&t.shape)), 10.0, Font::Mono, c(MUTED));
            }
            return;
        }
        let row = (a.h / k as f32).min(26.0);
        for (j, (i, p)) in top.iter().enumerate() {
            let y = a.y + j as f32 * row;
            let name = LiveNet::label(net, *i);
            ui.label(Rect::new(a.x, y, a.w * 0.42, row - 4.0), &name, 11.0, if j == 0 { Font::Bold } else { Font::Regular }, c(INK));
            let bx = a.x + a.w * 0.42;
            let bw = a.w * 0.58 - 46.0;
            ui.canvas.fill_rect(Rect::new(bx, y + row * 0.3, bw, row * 0.32), white(0.05));
            ui.canvas.fill_rect(Rect::new(bx, y + row * 0.3, bw * p, row * 0.32), if j == 0 { c(GOLD) } else { c(GOLD).with_alpha(0.55) });
            ui.label_right(Rect::new(a.x, y, a.w, row - 4.0), &format!("{:.1}%", p * 100.0), 10.0, Font::Mono, c(MUTED));
            ui.tooltip(Rect::new(a.x, y, a.w, row), format!("{name} (class {i}): p = {p:.5}"));
        }
    }

    // -----------------------------------------------------------------------------------------
    // Convolutional: the eye

    fn eye(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let Some((_, plan)) = self.plan.take() else { return };
        let (left, rest) = body.take_left((body.w * 0.2).clamp(180.0, 300.0));
        let (right, mid) = rest.take_right((rest.w * 0.27).clamp(220.0, 360.0));
        let mid = mid.pad(10.0, 0.0, 10.0, 0.0);
        let right = right.pad(0.0, 0.0, 0.0, 0.0);
        let (flow_r, strip_r) = mid.take_top(mid.h * 0.66);
        let cols = &plan.columns;
        let n = cols.len().max(1);
        // Which column is looked at closely: chosen, else the last conv shown.
        let shown = (self.cursor.ceil() as usize).min(n);
        let chosen = self.selected.filter(|&i| i < n).or_else(|| (0..shown).rev().find(|&i| net.nodes[cols[i].node].op.contains("Conv") && self.rec(cols[i].show).is_some_and(|r| !r.maps.is_empty())));
        // The middle (stacks and strip) is drawn once and then reused while nothing in it changes
        // and the pointer is elsewhere: hundreds of tiles cost more than a copy.
        let key = format!("{:?}{}{:?}{}{}{}{}", (mid.x, mid.y, mid.w, mid.h), self.cursor, self.selected, self.depth_shown, self.recs.len(), self.images.len(), ui.canvas.scale);
        let pointer_in = mid.contains(ui.input.mouse.0, ui.input.mouse.1);
        let settled = self.stream.is_none() && !self.playing;
        let mut hover_cell: Option<(usize, usize, usize, usize)> = None;
        if settled && !pointer_in && self.mid_cache.as_ref().is_some_and(|(k, _)| *k == key) {
            ui.canvas.put(&self.mid_cache.as_ref().unwrap().1);
        } else {
        // The flow of stacks.
        ui.canvas.fill_round_rect(flow_r, 4.0, c(PANEL));
        let area = flow_r.pad(8.0, 22.0, 8.0, 0.0);
        // Many layers wrap into rows, read like lines of text.
        let per_row = n.min(if n > 14 { n.div_ceil(n.div_ceil(12)) } else { 14 });
        let band_h = area.h / n.div_ceil(per_row) as f32;
        ui.label(Rect::new(flow_r.x + 8.0, flow_r.y + 4.0, flow_r.w, 16.0), &tr("FEATURE MAPS · strongest channels of each layer"), 9.5, Font::Bold, c(INK));
        // 3-D maps: one depth slice is shown; a scrubber moves through the depth of every layer.
        if self.recs.iter().any(|r| !r.slices.is_empty()) {
            let label = trf("depth slice {}%", &[&((self.depth * 100.0).round() as i32)]);
            let lw = ui.text_width(&label, 9.0, Font::Mono) + 8.0;
            let sr = Rect::new(flow_r.right() - 170.0 - lw, flow_r.y + 2.0, 160.0, 18.0);
            ui.label(Rect::new(sr.right() + 6.0, flow_r.y + 4.0, lw, 14.0), &label, 9.0, Font::Mono, c(MUTED));
            let mut d = self.depth;
            if ui.slider(id("net-depth"), sr, &mut d, 0.0, 1.0) {
                self.depth = d;
            }
            ui.tooltip(sr, tr("Which depth (time) slice of the 3-D feature maps to show"));
        }
        let max_side = cols.iter().filter_map(|col| self.rec(col.show)).filter_map(|r| r.chw).map(|c| c.1).max().unwrap_or(1).max(2) as f32;
        let slot = area.w / per_row as f32;
        for (i, col) in cols.iter().enumerate() {
            let k = self.lit(i);
            let fx = Rect::new(area.x, area.y + (i / per_row) as f32 * band_h, area.w, band_h - 34.0);
            let x0 = fx.x + (i % per_row) as f32 * slot;
            let rec_i = self.rec_index(col.show);
            let rec = rec_i.map(|ri| &self.recs[ri]);
            let cx = x0 + slot / 2.0;
            let base = fx.bottom();
            if let Some(rec) = rec.filter(|_| k > 0.0) {
                if let (Some((chans, side, _)), false) = (rec.chw, rec.maps.is_empty()) {
                    let side = side as f32;
                    // Tile size follows the map's size (log scale); depth follows the channels.
                    let depth = ((chans as f32).log2().ceil() as usize).clamp(1, 8).min(rec.maps.len());
                    let off = (slot * 0.22 / depth as f32).clamp(1.5, 6.0);
                    let room = (slot * 0.92 - off * (depth - 1) as f32).min(fx.h * 0.6).min(150.0);
                    let t = ((side.ln() / max_side.ln()).clamp(0.2, 1.0) * room).max(6.0);
                    let tx = cx - (t + off * (depth - 1) as f32) / 2.0;
                    let ty = fx.y + (fx.h - t - off * (depth - 1) as f32) / 2.0;
                    stack(ui, &self.images, rec_i.unwrap(), rec.map_hw, depth, tx, ty, t, off, k, white(0.35));
                    // The front tile: hover a cell to see where it looks.
                    let front = Rect::new(tx, ty + off * (depth - 1) as f32, t, t);
                    if ui.hover(front) {
                        let (mh, mw) = rec.map_hw;
                        let cxm = (((ui.input.mouse.0 - front.x) / front.w) * mw as f32) as usize;
                        let cym = (((ui.input.mouse.1 - front.y) / front.h) * mh as f32) as usize;
                        hover_cell = Some((i, cym.min(mh - 1), cxm.min(mw - 1), 0));
                    }
                    if chosen == Some(i) {
                        ui.canvas.stroke_round_rect(front.inset(-3.0), 2.0, 1.5, c(GOLD));
                    }
                } else {
                    // A vector (pooled features, logits): a thin bar column.
                    let v = rec.full.as_ref().map(|f| f.data.clone()).unwrap_or_default();
                    let hgt = fx.h * 0.7;
                    let bars = v.len().clamp(1, 64);
                    let top = ceiling(&v);
                    let y0 = fx.y + (fx.h - hgt) / 2.0;
                    for b in 0..bars {
                        let val = v.get(b * v.len() / bars).copied().unwrap_or(0.0);
                        let len = (val / top).clamp(-1.0, 1.0) * slot * 0.4;
                        let y = y0 + b as f32 * hgt / bars as f32;
                        ui.canvas.fill_rect(Rect::new(cx.min(cx + len), y, len.abs().max(1.0), (hgt / bars as f32 - 1.0).max(1.0)), (if val >= 0.0 { c(TEAL) } else { c(BLUE) }).with_alpha(0.3 + 0.7 * k));
                    }
                }
                let caption_ = caption(net, col.node);
                let caption_ = if slot < ui.text_width(&caption_, 8.5, Font::Mono) + 4.0 { caption_.split(' ').next().unwrap_or("").to_string() } else { caption_ };
                ui.label_center(Rect::new(x0 - 6.0, base + 2.0, slot + 12.0, 13.0), &caption_, 8.5, Font::Mono, c(INK).with_alpha(0.4 + 0.6 * k));
                let dims = match rec.chw {
                    Some((ch, h, _)) if rec.shape.len() == 5 => format!("{ch}·{}·{h}²", rec.shape[2]),
                    Some((ch, h, _)) => format!("{ch}·{h}²"),
                    None => rec.shape.last().map(|d| d.to_string()).unwrap_or_default(),
                };
                ui.label_center(Rect::new(x0 - 6.0, base + 15.0, slot + 12.0, 13.0), &dims, 8.0, Font::Mono, c(MUTED));
                let cell = Rect::new(x0, fx.y, slot, fx.h);
                if ui.hover(cell) && hover_cell.is_none() {
                    ui.tip(format!("{} ({})\n{} · {:.2} ms\nmean {:.3} · max {:.3} · {:.0}% zeros\n{}", rec.name, rec.op, fmt_shape(&rec.shape), rec.seconds * 1000.0, rec.mean, rec.max, rec.zeros * 100.0, tr("click to look closer")), cell);
                }
                if ui.clicked(cell) {
                    self.selected = Some(i);
                    let node = &net.nodes[col.node];
                    self.picked = Some((node.op.clone(), node.inputs.iter().skip(1).find(|n| !n.is_empty()).cloned()));
                }
            } else {
                ui.canvas.fill_round_rect(Rect::new(cx - 2.0, fx.y + fx.h / 2.0 - 2.0, 4.0, 4.0), 2.0, white(0.12));
            }
            // A wire to the next column, lit as the signal passes.
            if i + 1 < n && (i + 1) % per_row != 0 {
                let y = fx.y + fx.h / 2.0;
                ui.canvas.line(x0 + slot * 0.86, y, x0 + slot * 1.14, y, 1.0, white(0.06 + 0.25 * self.lit(i + 1)));
            }
        }
        // Per-layer strip: sparsity, mean/max activation, time.
        self.strip(ui, net, cols, strip_r.pad(0.0, 8.0, 0.0, 0.0), area.w / n as f32, area.x);
            if settled && !pointer_in {
                self.mid_cache = Some((key, ui.canvas.grab(mid)));
            }
        }
        // Left: the input, with the receptive field; and the class-activation map.
        let (pic_r, cam_r) = left.take_top(left.h * 0.5);
        let a = panel(ui, pic_r.pad(0.0, 0.0, 0.0, 4.0), &tr("INPUT"));
        let mut pic_box = None;
        if let Shown::Picture { w, h, .. } = self.shown {
            let img_r = fit(a, w, h);
            let (dw, dh) = self.display_picture();
            ui.canvas.draw_image(&self.images[&(usize::MAX, 0)], dw, dh, img_r, false);
            pic_box = Some((img_r, w, h));
        }
        // The receptive field of the hovered (or strongest) cell.
        let focus = hover_cell.or_else(|| {
            let i = chosen?;
            let rec = self.rec(cols[i].show)?;
            let (mh, mw) = rec.map_hw;
            let v = &rec.maps.first()?.1;
            let best = (0..v.len()).max_by(|a, b| v[*a].total_cmp(&v[*b]))?;
            Some((i, best / mw.max(1), best % mw.max(1), mh))
        });
        if let (Some((i, cy, cx, _)), Some((img_r, w, ph))) = (focus, pic_box) {
            if let (Some(rec), Some(f)) = (self.rec(cols[i].show), plan.fields.get(&cols[i].show)) {
                let full_h = rec.chw.map_or(1, |c| c.1) as f32;
                let scale_cell = full_h / rec.map_hw.0.max(1) as f32;
                let (yc, xc) = (f.start + (cy as f32 + 0.5) * scale_cell * f.jump - f.jump * 0.5, f.start + (cx as f32 + 0.5) * scale_cell * f.jump - f.jump * 0.5);
                let half = (f.size + (scale_cell - 1.0) * f.jump) / 2.0;
                let k = img_r.w / w as f32;
                let rf = Rect::new(img_r.x + (xc - half).max(0.0) * k, img_r.y + (yc - half).max(0.0) * k, ((xc + half).min(w as f32) - (xc - half).max(0.0)) * k, ((yc + half).min(ph as f32) - (yc - half).max(0.0)) * k);
                let rf = rf.intersect(&img_r);
                ui.canvas.fill_rect(rf, c(GOLD).with_alpha(0.12));
                ui.canvas.stroke_round_rect(rf, 1.0, 1.5, c(GOLD));
                ui.label(Rect::new(a.x, a.bottom() - 13.0, a.w, 13.0), &trf("{}: cell ({}, {}) sees {} px", &[&caption(net, cols[i].node), &cy, &cx, &(f.size.min(w as f32) as usize)]), 8.5, Font::Mono, c(GOLD));
                if hover_cell.is_some() {
                    ui.tip_here(trf("this cell sees a {}×{} px patch of the input", &[&(f.size.min(w as f32) as usize), &(f.size.min(w as f32) as usize)]));
                }
            }
        }
        let a = panel(ui, cam_r.pad(0.0, 4.0, 0.0, 0.0), &tr("WHERE IT LOOKED"));
        if !self.outputs.is_empty() && self.cursor >= n as f32 - 0.01 {
            self.build_cam(net, &plan);
            let (dw, dh) = self.display_picture();
            if let (Some((cw, ch, img, how)), Shown::Picture { w, h, .. }) = (&self.cam, &self.shown) {
                let (note, body) = a.take_bottom(13.0);
                let img_r = fit(body, *w, *h);
                if !self.images.contains_key(&(usize::MAX, 1)) {
                    // The picture dimmed, with the class map laid over it, composed once.
                    let heat = upscale(img, *cw, *ch, dw, dh);
                    let base = &self.images[&(usize::MAX, 0)];
                    let composed = base.iter().zip(&heat).map(|(&p, &q)| blend_px(blend_px(p, pixel(c(BG).with_alpha(0.45))), q)).collect();
                    self.images.insert((usize::MAX, 1), composed);
                }
                ui.canvas.draw_image(&self.images[&(usize::MAX, 1)], dw, dh, img_r, false);
                ui.label(note, how, 8.5, Font::Mono, c(MUTED));
            }
        } else {
            ui.label_center(a, &tr("after the last layer"), 10.0, Font::Mono, c(MUTED));
        }
        // Right: top classes, first-layer kernels, the chosen layer up close.
        let rows = right.rows(3, 6.0);
        let a = panel(ui, rows[0], &tr("TOP 5"));
        if self.cursor >= n as f32 - 0.01 {
            self.top_bars(ui, net, a, 5);
        }
        let a = panel(ui, rows[1], &tr("FIRST-LAYER KERNELS"));
        self.draw_kernels(ui, net, a);
        let a = panel(ui, rows[2], &chosen.map_or(tr("LAYER"), |i| format!("{} · {}", tr("LAYER"), caption(net, cols[i].node))));
        if let Some(i) = chosen {
            if let (Some(ri), Some(rec)) = (self.rec_index(cols[i].show), self.rec(cols[i].show)) {
                let count = rec.maps.len().min(8);
                let per_row = 4;
                let side = ((a.w - 3.0 * 4.0) / per_row as f32).min((a.h - 14.0) / 2.0 - 4.0).max(10.0);
                for (j, (ch, _)) in rec.maps.iter().enumerate().take(count) {
                    let tile = Rect::new(a.x + (j % per_row) as f32 * (side + 4.0), a.y + (j / per_row) as f32 * (side + 4.0), side, side);
                    if let Some(img) = self.images.get(&(ri, j)) {
                        ui.canvas.draw_image(img, rec.map_hw.1, rec.map_hw.0, tile, false);
                    }
                    ui.canvas.stroke_round_rect(tile, 1.0, 1.0, white(0.15));
                    ui.label(Rect::new(tile.x + 2.0, tile.y + 1.0, tile.w, 11.0), &format!("{ch}"), 8.0, Font::Mono, c(INK).with_alpha(0.8));
                    let mean = rec.channel_means.get(*ch).copied().unwrap_or(0.0);
                    ui.tooltip(tile, format!("channel {ch} · mean {mean:.4}"));
                }
                ui.label(Rect::new(a.x, a.bottom() - 12.0, a.w, 12.0), &trf("{} of {} channels, strongest first", &[&count, &rec.shape.get(1).copied().unwrap_or(0)]), 8.5, Font::Mono, c(MUTED));
            }
        }
        self.plan = Some((self.plan.as_ref().map_or(0, |p| p.0), plan));
    }

    /// Bars under each column: zeros after ReLU, mean and max activation, milliseconds.
    fn strip(&self, ui: &mut Ui, _net: &Network, cols: &[Column], r: Rect, slot: f32, x0: f32) {
        ui.canvas.fill_round_rect(r, 4.0, c(PANEL));
        let lanes = [(tr("zeros"), TEAL), (tr("mean / max"), ORANGE), (tr("ms"), PURPLE)];
        let inner = r.pad(0.0, 6.0, 0.0, 4.0);
        let lane_h = inner.h / 3.0;
        let max_ms = cols.iter().filter_map(|c| self.rec(c.show)).map(|r| r.seconds).fold(1e-9, f64::max);
        let max_act = cols.iter().filter_map(|c| self.rec(c.show)).map(|r| r.max).fold(1e-9, f32::max);
        for (l, (name, color)) in lanes.iter().enumerate() {
            let y = inner.y + l as f32 * lane_h;
            ui.label(Rect::new(r.x + 6.0, y, 80.0, 12.0), name, 8.5, Font::Mono, c(MUTED));
            ui.canvas.fill_rect(Rect::new(r.x + 4.0, y + lane_h - 1.0, r.w - 8.0, 1.0), white(0.04));
            for (i, col) in cols.iter().enumerate() {
                let k = self.lit(i);
                let Some(rec) = self.rec(col.show).filter(|_| k > 0.0) else { continue };
                let bx = x0 + i as f32 * slot + slot * 0.2;
                let bw = (slot * 0.6).max(2.0);
                let room = lane_h - 16.0;
                let bottom = y + lane_h - 2.0;
                match l {
                    0 => {
                        let h = rec.zeros * room;
                        ui.canvas.fill_rect(Rect::new(bx, bottom - h, bw, h), c(*color).with_alpha(0.85 * k));
                    }
                    1 => {
                        let hm = (rec.max / max_act).clamp(0.0, 1.0) * room;
                        let h = (rec.mean.max(0.0) / max_act).clamp(0.0, 1.0) * room;
                        ui.canvas.fill_rect(Rect::new(bx, bottom - hm, bw, hm), c(*color).with_alpha(0.25 * k));
                        ui.canvas.fill_rect(Rect::new(bx, bottom - h.max(1.0), bw, h.max(1.0)), c(*color).with_alpha(k));
                    }
                    _ => {
                        let h = (rec.seconds / max_ms) as f32 * room;
                        ui.canvas.fill_rect(Rect::new(bx, bottom - h.max(1.0), bw, h.max(1.0)), c(*color).with_alpha(0.85 * k));
                    }
                }
                ui.tooltip(Rect::new(bx - slot * 0.2, y, slot, lane_h), format!("{}\n{:.1}% zeros · mean {:.4} · max {:.4} · {:.3} ms", rec.name, rec.zeros * 100.0, rec.mean, rec.max, rec.seconds * 1000.0));
            }
        }
    }

    fn draw_kernels(&mut self, ui: &mut Ui, net: &Network, a: Rect) {
        let Some(first) = net.nodes.iter().find(|n| matches!(n.op.as_str(), "Conv" | "QLinearConv" | "ConvInteger")) else { return };
        let wi = if first.op == "QLinearConv" { 3 } else { 1 };
        let Some(w) = first.inputs.get(wi).and_then(|n| net.weights.get(n)) else { return };
        // 3-D kernels: their middle depth slice.
        let mid;
        let w = if w.shape.len() == 5 {
            let (m, ch, kd, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3], w.shape[4]);
            let z = kd / 2;
            let data = (0..m * ch).flat_map(|i| w.data[(i * kd + z) * kh * kw..(i * kd + z + 1) * kh * kw].to_vec()).collect();
            mid = Tensor::new(vec![m, ch, kh, kw], data);
            &mid
        } else {
            w.as_ref()
        };
        if w.shape.len() != 4 {
            return;
        }
        let (m, ch, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
        if self.kernels.is_none() {
            let per = ch * kh * kw;
            let tiles: Vec<(usize, Vec<u32>)> = (0..m.min(64))
                .map(|k| {
                    let v = &w.data[k * per..(k + 1) * per];
                    let top = v.iter().fold(1e-9f32, |a, b| a.max(b.abs()));
                    let px = (0..kh * kw)
                        .map(|i| {
                            if ch >= 3 {
                                let g = |c: usize| ((v[c * kh * kw + i] / top * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u32;
                                0xFF00_0000 | (g(0) << 16) | (g(1) << 8) | g(2)
                            } else {
                                let t = v[i] / top;
                                pixel(if t >= 0.0 { c(PANEL).mix(c(ORANGE), t) } else { c(PANEL).mix(c(BLUE), -t) })
                            }
                        })
                        .collect();
                    (k, px)
                })
                .collect();
            self.kernels = Some((kh, tiles));
        }
        let Some((_, tiles)) = &self.kernels else { return };
        let n = tiles.len();
        let per_row = ((n as f32 * a.w / a.h.max(1.0)).sqrt().ceil() as usize).clamp(1, 16);
        let side = (a.w / per_row as f32 - 3.0).min(a.h / n.div_ceil(per_row) as f32 - 3.0).max(4.0);
        for (j, (k, px)) in tiles.iter().enumerate() {
            let t = Rect::new(a.x + (j % per_row) as f32 * (side + 3.0), a.y + (j / per_row) as f32 * (side + 3.0), side, side);
            ui.canvas.draw_image(px, kw, kh, t, false);
            ui.tooltip(t, format!("kernel {k} · {kh}×{kw} × {ch} channels"));
        }
    }

    fn build_cam(&mut self, net: &Network, plan: &Plan) {
        if self.cam.is_some() {
            return;
        }
        let top = self.top(net, 1);
        let class = top.first().map(|t| t.0);
        // A true CAM: the class's weights over the last feature maps.
        if let (Some((feat, wname)), Some(class)) = (&plan.cam, class) {
            if let (Some(f), Some(w)) = (self.rec(*feat).and_then(|r| r.full.as_ref()), net.weights.get(wname)) {
                if f.shape.len() == 4 && w.shape.len() == 2 && w.shape[1] == f.shape[1] && class < w.shape[0] {
                    let (ch, h, wd) = (f.shape[1], f.shape[2], f.shape[3]);
                    let mut map = vec![0f32; h * wd];
                    for k in 0..ch {
                        let wk = w.data[class * ch + k];
                        for (m, v) in map.iter_mut().zip(&f.data[k * h * wd..(k + 1) * h * wd]) {
                            *m += wk * v;
                        }
                    }
                    let lo = map.iter().cloned().fold(f32::INFINITY, f32::min);
                    let hi = map.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let img = map.iter().map(|v| { let t = ((v - lo) / (hi - lo).max(1e-9)).powf(1.5); pixel(c(ORANGE).mix(c(GOLD), t).with_alpha(t * 0.85)) }).collect();
                    self.cam = Some((wd, h, img, trf("class map for {} (CAM)", &[&LiveNet::label(net, class)])));
                    return;
                }
            }
        }
        // Otherwise: mean activation of the last feature map.
        let last = self.recs.iter().rev().find(|r| (r.shape.len() == 4 && r.shape[2] > 1 || r.shape.len() == 5 && r.shape[3] > 1) && r.full.is_some());
        if let Some(r) = last {
            let f = r.full.as_ref().unwrap();
            // 3-D maps are averaged over depth as well.
            let (ch, d, h, wd) = if f.shape.len() == 5 { (f.shape[1], f.shape[2], f.shape[3], f.shape[4]) } else { (f.shape[1], 1, f.shape[2], f.shape[3]) };
            let map: Vec<f32> = (0..h * wd).map(|i| (0..ch * d).map(|k| f.data[k * h * wd + i]).sum::<f32>() / (ch * d) as f32).collect();
            let lo = map.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = map.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let img = map.iter().map(|v| { let t = ((v - lo) / (hi - lo).max(1e-9)).powf(1.5); pixel(c(ORANGE).mix(c(GOLD), t).with_alpha(t * 0.85)) }).collect();
            self.cam = Some((wd, h, img, trf("mean activation of {}", &[&r.name])));
        }
    }

    // -----------------------------------------------------------------------------------------
    // Recurrent: the tape

    fn tape(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let layers: Vec<usize> = (0..self.recs.len()).filter(|&i| self.recs[i].trace.is_some()).collect();
        if layers.is_empty() {
            return;
        }
        let li = layers[self.layer.min(layers.len() - 1)];
        let rec = &self.recs[li];
        let trace = rec.trace.as_ref().unwrap();
        let steps = trace.steps.max(1);
        let (right, main) = body.take_right((body.w * 0.2).clamp(200.0, 300.0));
        let main = main.pad(0.0, 0.0, 10.0, 0.0);
        let label_w = 92.0;
        let lane = Rect::new(main.x + label_w, main.y, main.w - label_w, main.h);
        let col_w = lane.w / steps as f32;
        let at = self.cursor;
        let step_x = |t: usize| lane.x + t as f32 * col_w;
        // Layer chooser.
        let mut y = main.y;
        let mut x = main.x;
        for (k, &l) in layers.iter().enumerate() {
            let name = format!("{} {}", self.recs[l].trace.as_ref().unwrap().cell.name(), k + 1);
            let w = ui.text_width(&name, 10.0, Font::Mono) + 16.0;
            let b = Rect::new(x, y, w, 20.0);
            ui.canvas.fill_round_rect(b, 4.0, if k == self.layer.min(layers.len() - 1) { c(PURPLE).with_alpha(0.35) } else { white(0.05) });
            ui.label_center(b, &name, 10.0, Font::Mono, c(INK));
            if ui.clicked(b) {
                self.layer = k;
            }
            x += w + 6.0;
        }
        ui.label(Rect::new(x + 8.0, y + 2.0, 500.0, 18.0), &trf("{} units · {} steps · {}", &[&trace.hidden, &steps, &if trace.directions == 2 { tr("bidirectional") } else { tr("forward") }]), 9.5, Font::Mono, c(MUTED));
        y += 28.0;
        // The input tape.
        let tape_h = 34.0;
        ui.label(Rect::new(main.x, y + 10.0, label_w, 14.0), &tr("INPUT"), 9.5, Font::Bold, c(INK));
        ui.canvas.fill_round_rect(Rect::new(lane.x, y, lane.w, tape_h), 3.0, c(PANEL));
        match &self.shown {
            Shown::Tokens(tokens) => {
                for (t, tok) in tokens.iter().enumerate().take(steps) {
                    let cell = Rect::new(step_x(t) + 1.0, y + 3.0, col_w - 2.0, tape_h - 6.0);
                    let past = at > t as f32;
                    ui.canvas.fill_round_rect(cell, 2.0, if past { c(PURPLE).with_alpha(0.22) } else { white(0.03) });
                    let shown = if tok == " " || tok == "<space>" { "␣".to_string() } else { tok.clone() };
                    if col_w > 7.0 {
                        ui.label_center(cell, &shown, (col_w * 0.6).clamp(7.0, 14.0), Font::Mono, c(INK).with_alpha(if past { 1.0 } else { 0.45 }));
                    }
                }
            }
            Shown::Sequence { values, features } => {
                let f = (*features).max(1);
                let top = ceiling(values);
                let pts: Vec<(f32, f32)> = (0..steps).map(|t| (step_x(t) + col_w / 2.0, y + tape_h / 2.0 - values.get(t * f).copied().unwrap_or(0.0) / top * (tape_h / 2.0 - 4.0))).collect();
                ui.canvas.polyline(&pts, 1.0, white(0.25));
                let cut = (at.ceil() as usize).min(pts.len());
                if cut >= 2 {
                    ui.canvas.polyline(&pts[..cut], 1.6, c(TEAL));
                }
            }
            _ => {}
        }
        y += tape_h + 6.0;
        // A prediction at every step: the top class, its confidence as a trace.
        if let Some(p) = self.steps.as_ref().filter(|p| p.rows.len() == steps) {
            let lane_h = 30.0;
            ui.label(Rect::new(main.x, y + 2.0, label_w, 14.0), &tr("PREDICTION"), 9.5, Font::Bold, c(GOLD));
            let note = match p.how {
                graph::steps::StepHow::Own => tr("the network's own output per step"),
                graph::steps::StepHow::HeadEachStep => tr("head applied to each step"),
                graph::steps::StepHow::PaddedPrefix => tr("rerun on each padded prefix"),
                graph::steps::StepHow::Prefix if p.every > 1 => trf("rerun on every {}th prefix", &[&p.every]),
                graph::steps::StepHow::Prefix => tr("rerun on each prefix"),
            };
            ui.label(Rect::new(main.x, y + 15.0, label_w - 4.0, 14.0), &note, 7.5, Font::Mono, c(MUTED));
            let area = Rect::new(lane.x, y, lane.w, lane_h);
            ui.canvas.fill_round_rect(area, 3.0, c(PANEL));
            let shown_steps = (at.ceil() as usize).min(steps);
            let mut pts = Vec::with_capacity(shown_steps);
            let mut prev = usize::MAX;
            for t in 0..shown_steps {
                let Some(&(cls, conf)) = top_of(&p.rows[t], 1).first() else { continue };
                let cell = Rect::new(step_x(t), y + 1.0, col_w, lane_h - 2.0);
                let hue = [GOLD, TEAL, PINK, BLUE, ORANGE, PURPLE][cls % 6];
                ui.canvas.fill_rect(cell, c(hue).with_alpha(0.12 + 0.4 * conf));
                // The class name where it changes (and when there is room).
                if cls != prev {
                    let name = LiveNet::label(net, cls);
                    let room = (steps - t) as f32 * col_w;
                    if room > 18.0 {
                        ui.label(Rect::new(cell.x + 2.0, y + 2.0, room.min(120.0), 12.0), &name, 8.5, Font::Mono, c(INK));
                    }
                    prev = cls;
                }
                pts.push((cell.x + col_w / 2.0, area.bottom() - 2.0 - conf * (lane_h - 16.0)));
                ui.tooltip(cell, trf("step {}: {} ({}%)", &[&t, &LiveNet::label(net, cls), &format!("{:.1}", conf * 100.0)]));
            }
            if pts.len() >= 2 {
                ui.canvas.polyline(&pts, 1.3, c(INK).with_alpha(0.8));
            }
            y += lane_h + 8.0;
        } else {
            y += 4.0;
        }
        // Hidden state per direction, a heat column per step; units ordered by when they peak.
        let dirs = trace.directions;
        let gate_names = trace.cell.gates();
        let lanes_h = main.bottom() - y;
        let n_gates = gate_names.len();
        let hidden_h = (lanes_h * if n_gates > 0 { 0.42 } else { 0.62 } / dirs as f32 - 8.0).max(20.0);
        let order = unit_order(&trace.h[0], trace.hidden, steps);
        let mut hover_step: Option<usize> = None;
        for d in 0..dirs {
            let title = if d == 0 { tr("HIDDEN →") } else { tr("← HIDDEN") };
            ui.label(Rect::new(main.x, y + 2.0, label_w, 14.0), &title, 9.5, Font::Bold, c(INK));
            ui.label(Rect::new(main.x, y + 16.0, label_w - 6.0, 26.0), &trf("{} units", &[&trace.hidden]), 8.5, Font::Mono, c(MUTED));
            let area = Rect::new(lane.x, y, lane.w, hidden_h);
            ui.canvas.fill_rect(area, c(PANEL));
            let key = (li, 1000 + d);
            self.images.entry(key).or_insert_with(|| {
                
                time_image(&trace.h[d], trace.hidden, steps, &order, c(PURPLE))
            });
            // Forward reads left to right, backward right to left: reveal accordingly.
            let shown_steps = (at.ceil() as usize).min(steps);
            let (from, to) = if d == 0 { (0, shown_steps) } else { (steps - shown_steps, steps) };
            if to > from {
                let img = &self.images[&key];
                let part = crop_cols(img, steps, trace.hidden, from, to);
                ui.canvas.draw_image(&part, to - from, trace.hidden, Rect::new(step_x(from), area.y, (to - from) as f32 * col_w, area.h), false);
            }
            // Playhead.
            let head = if d == 0 { at.min(steps as f32) } else { steps as f32 - at.min(steps as f32) };
            let hx = lane.x + head * col_w;
            ui.canvas.fill_rect(Rect::new(hx - 1.0, area.y - 2.0, 2.0, area.h + 4.0), c(GOLD).with_alpha(if self.playing { 0.9 } else { 0.5 }));
            let arrow = if d == 0 { [(hx + 2.0, area.y - 6.0), (hx + 2.0, area.y + 2.0), (hx + 8.0, area.y - 2.0)] } else { [(hx - 2.0, area.y - 6.0), (hx - 2.0, area.y + 2.0), (hx - 8.0, area.y - 2.0)] };
            ui.canvas.fill_triangle(arrow, c(GOLD));
            if ui.hover(area) {
                hover_step = Some((((ui.input.mouse.0 - lane.x) / col_w) as usize).min(steps - 1));
            }
            y += hidden_h + 8.0;
        }
        // Gate lanes (first direction), mean over the most active units, plus a heat strip.
        if n_gates > 0 {
            let gh = ((main.bottom() - y) * 0.55 / n_gates as f32 - 4.0).max(10.0);
            let colors = [TEAL, PINK, ORANGE, GOLD];
            let gate_words: Vec<String> = gate_names.iter().map(|g| tr_dyn(gate_word(g))).collect();
            for (g, name) in gate_words.iter().enumerate() {
                let area = Rect::new(lane.x, y, lane.w, gh);
                ui.label(Rect::new(main.x, y + (gh - 12.0) / 2.0, label_w - 6.0, 12.0), name, 9.0, Font::Mono, c(colors[g % 4]));
                ui.canvas.fill_rect(area, c(PANEL));
                let key = (li, 2000 + g);
                self.images.entry(key).or_insert_with(|| {
                    
                    time_image(&trace.gates[g][0], trace.hidden, steps, &order, c(colors[g % 4]))
                });
                let shown_steps = (at.ceil() as usize).min(steps);
                if shown_steps > 0 {
                    let part = crop_cols(&self.images[&key], steps, trace.hidden, 0, shown_steps);
                    ui.canvas.draw_image(&part, shown_steps, trace.hidden, Rect::new(lane.x, y, shown_steps as f32 * col_w, gh), false);
                    // The mean gate value as a line on top.
                    let pts: Vec<(f32, f32)> = (0..shown_steps).map(|t| {
                        let m = trace.gates[g][0][t * trace.hidden..(t + 1) * trace.hidden].iter().sum::<f32>() / trace.hidden as f32;
                        let m = if gate_names[g] == "cell" || gate_names[g] == "new" { m * 0.5 + 0.5 } else { m };
                        (step_x(t) + col_w / 2.0, area.bottom() - m.clamp(0.0, 1.0) * gh)
                    }).collect();
                    if pts.len() >= 2 {
                        ui.canvas.polyline(&pts, 1.4, c(INK).with_alpha(0.85));
                    }
                }
                y += gh + 4.0;
            }
        }
        // Cell-state (or hidden-state) traces of the most active units.
        let traces_r = Rect::new(lane.x, y + 4.0, lane.w, main.bottom() - y - 4.0);
        if traces_r.h > 24.0 {
            let (series, what) = if trace.cell == Cell::Lstm { (&trace.c[0], tr("CELL STATE")) } else { (&trace.h[0], tr("STATE")) };
            ui.label(Rect::new(main.x, traces_r.y + 2.0, label_w, 14.0), &what, 9.5, Font::Bold, c(INK));
            ui.label(Rect::new(main.x, traces_r.y + 16.0, label_w - 6.0, 26.0), &tr("5 busiest units"), 8.5, Font::Mono, c(MUTED));
            ui.canvas.fill_rect(traces_r, c(PANEL));
            ui.canvas.fill_rect(Rect::new(traces_r.x, traces_r.y + traces_r.h / 2.0, traces_r.w, 1.0), white(0.06));
            let busiest = busiest_units(series, trace.hidden, steps, 5);
            let top = busiest.iter().map(|&u| (0..steps).map(|t| series[t * trace.hidden + u].abs()).fold(0f32, f32::max)).fold(1e-6, f32::max);
            let shown_steps = (at.ceil() as usize).min(steps);
            let colors = [GOLD, TEAL, PINK, BLUE, ORANGE];
            for (k, &u) in busiest.iter().enumerate() {
                let pts: Vec<(f32, f32)> = (0..shown_steps).map(|t| (step_x(t) + col_w / 2.0, traces_r.y + traces_r.h / 2.0 - series[t * trace.hidden + u] / top * (traces_r.h / 2.0 - 3.0))).collect();
                if pts.len() >= 2 {
                    ui.canvas.polyline(&pts, 1.3, c(colors[k]));
                }
                if let Some(p) = pts.last() {
                    ui.label(Rect::new(p.0 + 3.0, p.1 - 6.0, 40.0, 12.0), &format!("u{u}"), 8.0, Font::Mono, c(colors[k]));
                }
            }
        }
        // Hover a step: the units that changed most.
        if let Some(t) = hover_step {
            let h = &trace.h[0];
            let hid = trace.hidden;
            let mut change: Vec<(usize, f32)> = (0..hid).map(|u| (u, h[t * hid + u] - if t > 0 { h[(t - 1) * hid + u] } else { 0.0 })).collect();
            change.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            let tok = match &self.shown {
                Shown::Tokens(tk) => tk.get(t).map(|s| format!("“{s}”")).unwrap_or_default(),
                Shown::Sequence { values, features } => values.get(t * features.max(&1)).map(|v| format!("{v:.3}")).unwrap_or_default(),
                _ => String::new(),
            };
            let lines: Vec<String> = change.iter().take(5).map(|(u, d)| format!("u{u}: {:+.3} → {:.3}", d, h[t * hid + u])).collect();
            let mut text = format!("{} {t} {tok}\n{}\n{}", tr("step"), tr("units that changed most:"), lines.join("\n"));
            if trace.cell == Cell::Lstm {
                let f = trace.gates[1][0][t * hid..(t + 1) * hid].iter().sum::<f32>() / hid as f32;
                let i = trace.gates[0][0][t * hid..(t + 1) * hid].iter().sum::<f32>() / hid as f32;
                text.push_str(&format!("\n{} {f:.2} · {} {i:.2}", tr("forget gate"), tr("input gate")));
            }
            if let Some(p) = self.steps.as_ref().filter(|p| p.rows.len() == steps) {
                if let Some(&(cls, conf)) = top_of(&p.rows[t], 1).first() {
                    text.push_str(&format!("\n{} {} ({:.1}%)", tr("prediction"), LiveNet::label(net, cls), conf * 100.0));
                }
            }
            ui.tip_here(text);
            let hx = step_x(t);
            ui.canvas.stroke_round_rect(Rect::new(hx, main.y + 28.0, col_w, main.h - 28.0), 1.0, 1.0, white(0.35));
        }
        // Right: the output.
        let rows = right.rows(2, 6.0);
        let now = (at.ceil() as usize).clamp(1, steps) - 1;
        let per_step = self.steps.as_ref().filter(|p| p.rows.len() == steps);
        match per_step {
            Some(p) if at < steps as f32 - 0.01 || p.how == graph::steps::StepHow::Own => {
                let a = panel(ui, rows[0], &trf("OUTPUT · step {}", &[&now]));
                let top = top_of(&p.rows[now], 5);
                let k = top.len().max(1);
                self.bars(ui, net, a, k, top);
            }
            _ => {
                let a = panel(ui, rows[0], &tr("OUTPUT"));
                if at >= steps as f32 - 0.01 {
                    self.top_bars(ui, net, a, 5.min(self.top(net, 5).len().max(1)));
                } else {
                    ui.label_center(a, &tr("after the last step"), 10.0, Font::Mono, c(MUTED));
                }
            }
        }
        let a = panel(ui, rows[1], &tr("WHAT THE LANES MEAN"));
        let text = tr("Columns are time steps; purple is the hidden state of each unit. A gate near 1 lets information through, near 0 blocks it: a forget or update gate near 1 means the unit is remembering.");
        ui.paragraph(a, &text, 10.5, Font::Regular, c(INK).with_alpha(0.8));
    }

    // -----------------------------------------------------------------------------------------
    // Sequence CNN (TCN): the input over time, each 1-D convolution as a strip over its output
    // positions, the steps the hovered position reads drawn over every layer below it.

    fn tcn(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let convs: Vec<usize> = (0..self.recs.len()).filter(|&i| self.recs[i].op == "Conv" && self.recs[i].shape.len() == 3).collect();
        // The input is [1, C, T], channel after channel; drawn as the mean over channels.
        let raw: &[f32] = match &self.shown {
            Shown::Sequence { values, .. } | Shown::Vector(values) => values,
            _ => return self.flow(ui, net, body),
        };
        let chans = net.inputs.first().and_then(|p| p.dims.get(1).copied().flatten()).unwrap_or(1).max(1);
        let steps = raw.len() / chans;
        if steps == 0 {
            return;
        }
        let values: Vec<f32> = (0..steps).map(|t| (0..chans).map(|c| raw[c * steps + t]).sum::<f32>() / chans as f32).collect();
        let values = &values;
        let (right, main) = body.take_right((body.w * 0.2).clamp(200.0, 300.0));
        let main = main.pad(0.0, 0.0, 10.0, 0.0);
        let label_w = 120.0;
        let lane = Rect::new(main.x + label_w, main.y, main.w - label_w, main.h);
        let col_w = lane.w / steps as f32;
        let step_x = |t: usize| lane.x + t as f32 * col_w;
        let reach = self.reach.as_ref().filter(|r| r.steps == steps);
        // Receptive field of the whole stack: what the last convolution's positions read.
        let field = reach.and_then(|r| r.layers.last()).map(|(_, v)| v.iter().flatten().map(|(lo, hi)| hi + 1 - lo).max().unwrap_or(0)).unwrap_or(0);
        let mut y = main.y;
        let head = if field > 0 { trf("{} convolutions over {} steps · receptive field {} steps", &[&convs.len(), &steps, &field]) } else { trf("{} convolutions over {} steps", &[&convs.len(), &steps]) };
        ui.label(Rect::new(main.x, y + 2.0, main.w, 16.0), &head, 9.5, Font::Mono, c(MUTED));
        y += 24.0;
        // Rows: the convolutions from the last (top) to the first, then the input.
        let rows = convs.len() + 1;
        let pred_h = if self.steps.is_some() { 46.0 } else { 0.0 };
        let row_h = ((main.bottom() - y - pred_h) / rows as f32).clamp(14.0, 60.0);
        // The hovered step of a layer → the input steps (and lower-layer positions) it reads.
        let mut hovered: Option<(usize, usize)> = None; // (conv row, position)
        let order: Vec<usize> = convs.iter().rev().copied().collect();
        let mut row_rects = Vec::new();
        for (k, &ri) in order.iter().enumerate() {
            let rec = &self.recs[ri];
            let node = &net.nodes[rec.index];
            let kernel = node.ints("kernel_shape").and_then(|v| v.first().copied()).unwrap_or(1);
            let dil = node.ints("dilations").and_then(|v| v.first().copied()).unwrap_or(1);
            let r = Rect::new(lane.x, y, lane.w, row_h - 4.0);
            row_rects.push((ri, r));
            ui.label(Rect::new(main.x, y + (row_h - 4.0) / 2.0 - 7.0, label_w - 6.0, 14.0), &trf("conv k{} · d{}", &[&kernel, &dil]), 9.0, Font::Mono, c(INK));
            ui.canvas.fill_round_rect(r, 3.0, c(PANEL));
            if let Some(t) = &rec.full {
                let len = *t.shape.last().unwrap_or(&1);
                let ch = t.data.len() / len.max(1);
                let strength: Vec<f32> = (0..len).map(|p| (0..ch).map(|c| t.data[c * len + p].abs()).sum::<f32>() / ch as f32).collect();
                let top = strength.iter().copied().fold(1e-6, f32::max);
                let w = r.w / len as f32;
                for (p, v) in strength.iter().enumerate() {
                    ui.canvas.fill_rect(Rect::new(r.x + p as f32 * w, r.y + 2.0, w.max(1.0), r.h - 4.0), c(ORANGE).with_alpha(0.12 + 0.88 * v / top));
                }
                if ui.hover(r) {
                    let p = (((ui.input.mouse.0 - r.x) / w) as usize).min(len - 1);
                    hovered = Some((k, p));
                }
            }
            y += row_h;
        }
        // The input.
        let inp = Rect::new(lane.x, y, lane.w, row_h - 4.0);
        ui.label(Rect::new(main.x, y + (row_h - 4.0) / 2.0 - 7.0, label_w - 6.0, 14.0), &tr("INPUT"), 9.5, Font::Bold, c(INK));
        ui.canvas.fill_round_rect(inp, 3.0, c(PANEL));
        let top = ceiling(values);
        let pts: Vec<(f32, f32)> = (0..steps).map(|t| (step_x(t) + col_w / 2.0, inp.y + inp.h / 2.0 - values[t] / top * (inp.h / 2.0 - 3.0))).collect();
        ui.canvas.polyline(&pts, 1.4, c(TEAL));
        if ui.hover(inp) {
            self.tcn_hover = Some((((ui.input.mouse.0 - lane.x) / col_w) as usize).min(steps - 1));
        } else {
            self.tcn_hover = None;
        }
        // The reach of the hovered position, over the input and every layer below it.
        if let (Some((k, p)), Some(reach)) = (hovered, reach) {
            let ri = order[k];
            let node = self.recs[ri].index;
            if let Some((_, spans)) = reach.layers.iter().find(|(n, _)| *n == node) {
                if let Some(Some((lo, hi))) = spans.get(p) {
                    let band = Rect::new(step_x(*lo), inp.y, step_x(*hi + 1) - step_x(*lo), inp.h);
                    ui.canvas.fill_rect(band, c(GOLD).with_alpha(0.22));
                    ui.canvas.stroke_round_rect(band, 2.0, 1.2, c(GOLD));
                    // Lower layers: the positions that themselves read inside that span.
                    for &(rj, r) in row_rects.iter().skip(k + 1) {
                        let n = self.recs[rj].index;
                        if let Some((_, sp)) = reach.layers.iter().find(|(m, _)| *m == n) {
                            let w = r.w / sp.len().max(1) as f32;
                            for (q, s) in sp.iter().enumerate() {
                                if let Some((a, b)) = s {
                                    if *a >= *lo && *b <= *hi {
                                        ui.canvas.fill_rect(Rect::new(r.x + q as f32 * w, r.y, w.max(1.0), 2.0), c(GOLD));
                                    }
                                }
                            }
                        }
                    }
                    let (_, r) = row_rects[k];
                    let len = spans.len().max(1);
                    let w = r.w / len as f32;
                    ui.canvas.stroke_round_rect(Rect::new(r.x + p as f32 * w, r.y, w.max(2.0), r.h), 1.0, 1.4, c(GOLD));
                    ui.tooltip(Rect::new(r.x + p as f32 * w, r.y, w.max(2.0), r.h), trf("position {} reads input steps {}–{} ({} steps)", &[&p, lo, hi, &(hi + 1 - lo)]));
                }
            }
        } else if reach.is_none() && !convs.is_empty() {
            ui.label(Rect::new(inp.x, inp.bottom() + 2.0, inp.w, 12.0), &tr("working out which steps each layer reads…"), 8.5, Font::Mono, c(MUTED));
        }
        y += row_h + 4.0;
        // A prediction per step.
        if let Some(p) = self.steps.as_ref().filter(|p| p.rows.len() == steps) {
            let area = Rect::new(lane.x, y, lane.w, 30.0);
            ui.label(Rect::new(main.x, y + 2.0, label_w, 14.0), &tr("PREDICTION"), 9.5, Font::Bold, c(GOLD));
            let note = match p.how {
                graph::steps::StepHow::Own => tr("the network's own output per step"),
                graph::steps::StepHow::PaddedPrefix => tr("rerun on each padded prefix"),
                graph::steps::StepHow::Prefix if p.every > 1 => trf("rerun on every {}th prefix", &[&p.every]),
                _ => tr("rerun on each prefix"),
            };
            ui.label(Rect::new(main.x, y + 15.0, label_w - 4.0, 14.0), &note, 7.5, Font::Mono, c(MUTED));
            ui.canvas.fill_round_rect(area, 3.0, c(PANEL));
            let mut pts = Vec::with_capacity(steps);
            for t in 0..steps {
                let Some(&(cls, conf)) = top_of(&p.rows[t], 1).first() else { continue };
                let cell = Rect::new(step_x(t), y + 2.0, col_w.max(1.0), 10.0);
                ui.canvas.fill_rect(cell, c([GOLD, TEAL, PINK, BLUE, ORANGE, PURPLE][cls % 6]).with_alpha(0.3 + 0.6 * conf));
                pts.push((step_x(t) + col_w / 2.0, area.bottom() - 2.0 - conf * 14.0));
                ui.tooltip(Rect::new(step_x(t), y, col_w.max(1.0), 30.0), trf("step {}: {} ({}%)", &[&t, &LiveNet::label(net, cls), &format!("{:.1}", conf * 100.0)]));
            }
            ui.canvas.polyline(&pts, 1.2, c(GOLD));
        }
        // Right: the answer.
        let a = panel(ui, right, &tr("OUTPUT"));
        if let Some((_, out)) = self.outputs.first() {
            let mut yy = a.y;
            for (cls, p) in top_of(&out.data, 5) {
                ui.label(Rect::new(a.x, yy, a.w * 0.6, 14.0), &LiveNet::label(net, cls), 10.0, Font::Mono, c(INK));
                ui.label_right(Rect::new(a.x, yy, a.w, 14.0), &format!("{:.1}%", p * 100.0), 10.0, Font::Mono, c(MUTED));
                yy += 18.0;
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // MLP: the lattice

    fn lattice(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let Some((_, plan)) = self.plan.take() else { return };
        let (right, main) = body.take_right((body.w * 0.22).clamp(220.0, 320.0));
        let main = main.pad(0.0, 0.0, 10.0, 0.0);
        // Tooltips over the lattice stay beside it, off the panels on the right.
        ui.state.tooltip_bounds = Some(main);
        // Input: a drawing pad when the input is a small square picture.
        let side = (self.pad.len() as f32).sqrt() as usize;
        let (pad_r, net_r) = if side > 0 { main.take_left((main.h * 0.55).min(main.w * 0.3)) } else { (Rect::new(main.x, main.y, 0.0, 0.0), main) };
        let input: Vec<f32> = match &self.shown {
            Shown::Vector(v) => v.clone(),
            Shown::Picture { values, .. } => values.data.clone(),
            _ => self.pad.clone(),
        };
        if side > 0 {
            // The pad panel hugs the square pad at the top of its column (no empty band above it).
            let snug = Rect::new(pad_r.x, pad_r.y, pad_r.w, pad_r.h.min(pad_r.w + 64.0));
            let a = panel(ui, snug, &tr("DRAW"));
            let (buttons, pad_area) = a.take_bottom(26.0);
            let sq = fit(pad_area, side, side);
            let values: &Vec<f32> = if self.pad_used || input.len() != self.pad.len() { &self.pad } else { &input };
            let img: Vec<u32> = values.iter().map(|&v| pixel(c(PANEL).mix(c(INK), v.clamp(0.0, 1.0)))).collect();
            ui.canvas.draw_image(&img, side, side, sq, false);
            ui.canvas.stroke_round_rect(sq, 2.0, 1.0, white(0.2));
            // A stroke starts with a press on the pad and lasts until the button is released,
            // wherever the pointer goes meanwhile; releasing runs the network.
            if ui.hover(sq) {
                ui.set_cursor(Cursor::Hand);
                if ui.input.pressed {
                    self.drawing = true;
                }
            }
            if self.drawing && ui.input.down {
                if !self.pad_used {
                    // Draw over the picture that was given; the built-in example (flat grey) is wiped.
                    self.pad = if self.input.trim().is_empty() { vec![0.0; values.len()] } else { values.clone() };
                    self.pad_used = true;
                }
                let fx = (ui.input.mouse.0 - sq.x) / sq.w * side as f32;
                let fy = (ui.input.mouse.1 - sq.y) / sq.h * side as f32;
                let radius = side as f32 / 9.0 + 0.4;
                for yy in 0..side {
                    for xx in 0..side {
                        let d = ((xx as f32 + 0.5 - fx).powi(2) + (yy as f32 + 0.5 - fy).powi(2)).sqrt();
                        let v = (1.0 - (d - radius * 0.5) / radius).clamp(0.0, 1.0);
                        let cell = &mut self.pad[yy * side + xx];
                        *cell = cell.max(v);
                    }
                }
                ui.state.animating = true;
            }
            if self.drawing && !ui.input.down {
                self.drawing = false;
                if self.pad_used {
                    self.input.clear();
                    self.wants_run = true;
                }
            }
            if ui.button(Rect::new(buttons.x, buttons.y + 2.0, 80.0, 22.0), &tr("Clear"), ButtonKind::Ghost) {
                self.pad.iter_mut().for_each(|v| *v = 0.0);
                self.pad_used = true;
            }
            ui.label(Rect::new(buttons.x + 88.0, buttons.y + 6.0, buttons.w - 88.0, 14.0), &trf("{1}×{1} · release to run", &[&side]), 8.5, Font::Mono, c(MUTED));
        }
        // Layers: the input, then each linear layer after its activation.
        let mut layers: Vec<(String, Vec<f32>, Option<usize>)> = vec![(tr("input"), input.clone(), None)];
        for (i, col) in plan.columns.iter().enumerate() {
            let v = self.rec(col.show).and_then(|r| r.full.as_ref()).map(|t| t.data.clone()).unwrap_or_default();
            layers.push((format!("{} {}", caption(net, col.node), i + 1), v, Some(col.node)));
        }
        // The last layer as probabilities, the way the scores are read.
        let probs = self.top(net, usize::MAX);
        if let (Some(last), false) = (layers.last_mut(), probs.is_empty()) {
            if last.1.len() == probs.len() {
                for (i, p) in &probs {
                    last.1[*i] = *p;
                }
            }
        }
        let area = net_r.pad(16.0, 18.0, if net.labels.is_empty() { 16.0 } else { 70.0 }, 26.0);
        let nl = layers.len();
        let gap = area.w / (nl.max(2) - 1) as f32;
        const SHOWN: usize = 22;
        // Which units each layer shows: all when few, else evenly spread.
        let picks: Vec<Vec<usize>> = layers.iter().enumerate().map(|(li, (_, v, node))| {
            let width = if v.is_empty() {
                node.and_then(|n| net.nodes.get(n))
                    .and_then(|nd| nd.inputs.get(1).and_then(|k| net.weights.get(k)).map(|w| (nd, w)))
                    .and_then(|(nd, w)| if nd.int("transB", 0) == 1 { w.shape.first() } else { w.shape.get(1) })
                    .copied()
                    .unwrap_or(0)
            } else {
                v.len()
            };
            let width = if li == 0 && width == 0 { input.len() } else { width };
            if width <= SHOWN { (0..width).collect() } else { (0..SHOWN).map(|k| k * width / SHOWN).collect() }
        }).collect();
        let pos = |li: usize, k: usize, count: usize| -> (f32, f32) {
            let x = area.x + li as f32 * gap;
            let span = area.h;
            let y = area.y + (k as f32 + 0.5) * span / count.max(1) as f32;
            (x, y)
        };
        // Edges: weight × activation, the strongest bright.
        for li in 1..nl {
            let k = self.lit(li - 1);
            if k <= 0.0 {
                continue;
            }
            let Some(node) = layers[li].2 else { continue };
            let Some(n) = net.nodes.get(node) else { continue };
            let Some(w) = n.inputs.get(1).and_then(|k| net.weights.get(k)) else { continue };
            let tb = n.int("transB", 0) == 1;
            let Some(&in_w) = (if tb { w.shape.get(1) } else { w.shape.first() }) else { continue };
            let prev = &layers[li - 1].1;
            let mut edges: Vec<(usize, usize, f32)> = Vec::new();
            for (a, &i) in picks[li - 1].iter().enumerate() {
                let act = prev.get(i).copied().unwrap_or(0.0);
                for (b, &o) in picks[li].iter().enumerate() {
                    let wv = if tb { w.data.get(o * in_w + i) } else { w.data.get(i * w.shape[1] + o) }.copied().unwrap_or(0.0);
                    edges.push((a, b, wv * act));
                }
            }
            let top = edges.iter().map(|e| e.2.abs()).fold(1e-9, f32::max);
            edges.sort_by(|x, y| x.2.abs().total_cmp(&y.2.abs()));
            let na = picks[li - 1].len();
            let nb = picks[li].len();
            let skip = edges.len().saturating_sub(70);
            for &(a, b, v) in &edges[skip..] {
                let t = (v.abs() / top).powf(0.7);
                if t < 0.08 {
                    continue;
                }
                let (x0, y0) = pos(li - 1, a, na);
                let (x1, y1) = pos(li, b, nb);
                let col = if v >= 0.0 { c(ORANGE) } else { c(BLUE) };
                ui.canvas.line(x0, y0, x1, y1, 0.5 + 1.3 * t, col.with_alpha(t * 0.85 * k));
            }
            // Signal pulses travelling the strongest edges of the layer firing now.
            if k < 1.0 {
                for &(a, b, v) in edges.iter().rev().take(24) {
                    let (x0, y0) = pos(li - 1, a, na);
                    let (x1, y1) = pos(li, b, nb);
                    let p = k;
                    ui.canvas.fill_circle(x0 + (x1 - x0) * p, y0 + (y1 - y0) * p, 2.2, if v >= 0.0 { c(GOLD) } else { c(BLUE) });
                }
            }
        }
        // Nodes.
        for (li, (name, v, _)) in layers.iter().enumerate() {
            let k = if li == 0 { 1.0 } else { self.lit(li - 1) };
            let count = picks[li].len();
            let top = ceiling(v);
            let r = (area.h / count.max(1) as f32 * 0.36).clamp(2.5, 9.0);
            for (j, &u) in picks[li].iter().enumerate() {
                let (x, y) = pos(li, j, count);
                let a = v.get(u).copied().unwrap_or(0.0);
                let t = (a / top).clamp(-1.0, 1.0) * k;
                let fill = if t >= 0.0 { c(PANEL).mix(c(GOLD), t) } else { c(PANEL).mix(c(BLUE), -t) };
                ui.canvas.fill_circle(x, y, r, fill);
                ui.canvas.stroke_circle(x, y, r, 1.0, white(0.25));
                let hit = Rect::new(x - r - 2.0, y - r - 2.0, 2.0 * r + 4.0, 2.0 * r + 4.0);
                if ui.hover(hit) {
                    let label = if li + 1 == nl { format!(" ({})", LiveNet::label(net, u)) } else { String::new() };
                    ui.tip_here(format!("{name} · unit {u}{label}\n{} {a:.5}", tr("activation")));
                    // Step around the node and its class label, so the tip never covers its neighbours.
                    let labelled = li + 1 == nl && count <= 12 && !net.labels.is_empty();
                    ui.state.tooltip_avoid = Some(Rect::new(hit.x, hit.y, hit.w + if labelled { 84.0 } else { 0.0 }, hit.h));
                }
                if li + 1 == nl && count <= 12 && !net.labels.is_empty() {
                    ui.label(Rect::new(x + r + 4.0, y - 6.0, 80.0, 12.0), &LiveNet::label(net, u), 9.0, Font::Mono, c(INK).with_alpha(0.4 + 0.6 * k));
                }
            }
            let width = if v.is_empty() { picks[li].len() } else { v.len() };
            let (x, _) = pos(li, 0, 1);
            ui.label_center(Rect::new(x - 60.0, area.bottom() + 6.0, 120.0, 12.0), name, 9.0, Font::Mono, c(INK));
            let extra = if width > count { format!("{count} / {width}") } else { width.to_string() };
            ui.label_center(Rect::new(x - 60.0, area.y - 16.0, 120.0, 12.0), &extra, 8.5, Font::Mono, c(MUTED));
        }
        let rows = right.rows(2, 6.0);
        let a = panel(ui, rows[0], &tr("TOP 5"));
        if self.cursor >= plan.columns.len() as f32 - 0.01 {
            self.top_bars(ui, net, a, 5);
        }
        let a = panel(ui, rows[1], &tr("LAYERS"));
        let mut y = a.y;
        for col in plan.columns.iter() {
            if let Some(r) = self.rec(col.show) {
                ui.label(Rect::new(a.x, y, a.w, 14.0), &format!("{} → {}", caption(net, col.node), fmt_shape(&r.shape)), 9.5, Font::Mono, c(INK));
                ui.label(Rect::new(a.x, y + 13.0, a.w, 13.0), &format!("{:.0}% {} · max {:.2} · {:.3} ms", r.zeros * 100.0, tr("zeros"), r.max, r.seconds * 1000.0), 8.5, Font::Mono, c(MUTED));
                y += 32.0;
            }
        }
        self.plan = Some((self.plan.as_ref().map_or(0, |p| p.0), plan));
    }

    // -----------------------------------------------------------------------------------------
    // Autoencoder: the hourglass

    fn hourglass(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let Some((_, plan)) = self.plan.take() else { return };
        let cols = plan.columns.clone();
        let n = cols.len().max(1);
        let (top, bottom) = body.take_top(body.h * 0.7);
        // The code: the smallest layer.
        let code = cols.iter().enumerate().filter_map(|(i, col)| self.rec(col.show).map(|r| (i, r.shape.iter().product::<usize>()))).min_by_key(|(_, s)| *s).map(|(i, _)| i);
        let (in_r, rest) = top.take_left((top.h * 0.9).min(top.w * 0.18));
        let (out_r, mid) = rest.take_right((top.h * 0.9).min(top.w * 0.18));
        let mid = mid.pad(12.0, 0.0, 12.0, 0.0);
        ui.canvas.fill_round_rect(mid, 4.0, c(PANEL));
        let slot = mid.w / n as f32;
        let max_size = cols.iter().filter_map(|col| self.rec(col.show)).map(|r| r.shape.iter().skip(1).product::<usize>()).max().unwrap_or(1).max(2) as f32;
        let cy = mid.y + mid.h / 2.0;
        for (i, col) in cols.iter().enumerate() {
            let k = self.lit(i);
            let Some(ri) = self.rec_index(col.show).filter(|_| k > 0.0) else { continue };
            let rec = &self.recs[ri];
            let x0 = mid.x + i as f32 * slot;
            let size = rec.shape.iter().skip(1).product::<usize>() as f32;
            let h = ((size.ln() / max_size.ln()).clamp(0.12, 1.0) * mid.h * 0.8).max(12.0);
            let decoder = code.is_some_and(|c_| i > c_);
            let tint = if decoder { c(TEAL) } else { c(ORANGE) };
            if Some(i) == code {
                // The bottleneck as a strip of bars.
                let v = rec.full.as_ref().map(|t| t.data.clone()).unwrap_or_default();
                let topv = ceiling(&v);
                let bh = mid.h * 0.8;
                let y0 = cy - bh / 2.0;
                let bars = v.len().max(1);
                for (b, val) in v.iter().enumerate() {
                    let len = (val / topv).clamp(-1.0, 1.0) * slot * 0.42;
                    let y = y0 + b as f32 * bh / bars as f32;
                    ui.canvas.fill_rect(Rect::new(x0 + slot / 2.0 + len.min(0.0), y, len.abs().max(1.0), (bh / bars as f32 - 1.5).max(1.0)), c(GOLD).with_alpha(k));
                }
                ui.canvas.fill_rect(Rect::new(x0 + slot / 2.0, y0, 1.0, bh), white(0.2));
                ui.label_center(Rect::new(x0 - 20.0, y0 - 16.0, slot + 40.0, 12.0), &trf("code · {}", &[&v.len()]), 9.0, Font::Bold, c(GOLD));
                ui.tooltip(Rect::new(x0, y0, slot, bh), format!("{}\n{}", tr("the bottleneck: everything the decoder gets"), v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" ")));
            } else if rec.chw.is_some() && !rec.maps.is_empty() {
                let depth = ((rec.chw.unwrap().0 as f32).log2().ceil() as usize).clamp(1, 6).min(rec.maps.len());
                let off = (slot * 0.25 / depth as f32).clamp(1.5, 6.0);
                let t = h.min(slot * 0.9 - off * (depth - 1) as f32).min(150.0);
                let tx = x0 + (slot - t - off * (depth - 1) as f32) / 2.0;
                let ty = cy - (t + off * (depth - 1) as f32) / 2.0;
                stack(ui, &self.images, ri, rec.map_hw, depth, tx, ty, t, off, k, tint.with_alpha(0.7));
            } else {
                // A wide vector layer: a column whose height follows its width.
                let v = rec.full.as_ref().map(|t| t.data.clone()).unwrap_or_default();
                let img = heat(&shrink(&v, v.len().max(1), 1, 64).2, tint);
                let rows_ = img.len().max(1);
                ui.canvas.draw_image(&img, 1, rows_, Rect::new(x0 + slot * 0.35, cy - h / 2.0, slot * 0.3, h), false);
            }
            ui.label_center(Rect::new(x0 - 6.0, mid.bottom() - 26.0, slot + 12.0, 12.0), &caption(net, col.node), 8.5, Font::Mono, c(INK).with_alpha(0.4 + 0.6 * k));
            ui.label_center(Rect::new(x0 - 6.0, mid.bottom() - 14.0, slot + 12.0, 12.0), &fmt_shape(rec.shape.get(1..).unwrap_or(&[])), 8.0, Font::Mono, c(MUTED));
            ui.tooltip(Rect::new(x0, mid.y, slot, mid.h - 28.0), format!("{} ({})\n{} · mean {:.4} · max {:.4} · {:.3} ms", rec.name, rec.op, fmt_shape(&rec.shape), rec.mean, rec.max, rec.seconds * 1000.0));
        }
        ui.label(Rect::new(mid.x + 8.0, mid.y + 4.0, mid.w, 14.0), &tr("ENCODER → CODE → DECODER"), 9.5, Font::Bold, c(INK));
        // Input and reconstruction.
        let a = panel(ui, in_r, &tr("INPUT"));
        let pic = if let Shown::Picture { w, h, px, values } = &self.shown { Some((*w, *h, px.clone(), values.clone())) } else { None };
        if let Some((w, h, _, _)) = &pic {
            let (dw, dh) = self.display_picture();
            ui.canvas.draw_image(&self.images[&(usize::MAX, 0)], dw, dh, fit(a, *w, *h), false);
        }
        let a = panel(ui, out_r, &tr("RECONSTRUCTION"));
        let done = self.cursor >= n as f32 - 0.01;
        let recon = self.outputs.first().map(|o| o.1.clone()).filter(|_| done);
        if let (Some(out), Some((w, h, _, values))) = (&recon, &pic) {
            if out.shape == values.shape {
                let (dw, dh) = self.display_picture();
                self.images.entry((usize::MAX, 2)).or_insert_with(|| {
                    let rp = picture_pixels(net, out);
                    
                    if (dw, dh) == (*w, *h) { rp } else { upscale(&rp, *w, *h, dw, dh) }
                });
                ui.canvas.draw_image(&self.images[&(usize::MAX, 2)], dw, dh, fit(a, *w, *h), false);
                // The error map and its numbers.
                let err: Vec<f32> = (0..w * h).map(|i| (0..out.shape[1]).map(|k| (out.data[k * w * h + i] - values.data[k * w * h + i]).abs()).sum::<f32>() / out.shape[1] as f32).collect();
                let mse = out.data.iter().zip(&values.data).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / out.data.len() as f32;
                let bt = bottom.pad(0.0, 8.0, 0.0, 0.0);
                let (er, info) = bt.take_left(bt.h * 1.0);
                let ea = panel(ui, er, &tr("ERROR MAP"));
                let img: Vec<u32> = err.iter().map(|&e| pixel(c(PANEL).mix(c(PINK), (e * 3.0).clamp(0.0, 1.0)))).collect();
                ui.canvas.draw_image(&img, *w, *h, fit(ea, *w, *h), false);
                let ia = panel(ui, info.pad(8.0, 0.0, 0.0, 0.0), &tr("HOW CLOSE"));
                let psnr = if mse > 0.0 { 10.0 * (1.0 / mse).log10() } else { 99.0 };
                ui.label(Rect::new(ia.x, ia.y, ia.w, 18.0), &format!("MSE {mse:.5} · PSNR {psnr:.1} dB"), 13.0, Font::Mono, c(INK));
                ui.paragraph(Rect::new(ia.x, ia.y + 26.0, ia.w.min(620.0), ia.h - 26.0), &tr("The decoder rebuilds the picture from the code alone. Pink marks what the code could not carry."), 11.0, Font::Regular, c(INK).with_alpha(0.8));
            }
        } else if !done {
            ui.label_center(a, &tr("after the last layer"), 10.0, Font::Mono, c(MUTED));
        }
        if let (Some(r), None) = (recon, &pic) {
            let v = r.data;
            ui.label(a, &format!("{} values", v.len()), 10.0, Font::Mono, c(MUTED));
        }
        self.plan = Some((self.plan.as_ref().map_or(0, |p| p.0), plan));
    }

    // -----------------------------------------------------------------------------------------
    // Everything else: the flow

    /// Nodes worth drawing in the flow: not constants, and not the little shape computations
    /// exporters add (their outputs are a handful of integers).
    fn visible(&self, net: &Network) -> Vec<bool> {
        const SHAPEY: [&str; 18] = ["Shape", "Gather", "Unsqueeze", "Squeeze", "Concat", "Slice", "Cast", "Range", "Equal", "Where", "Mul", "Add", "Div", "Sub", "Mod", "Expand", "ConstantOfShape", "Reshape"];
        let feeds: Vec<&str> = net.inputs.iter().map(|p| p.name.as_str()).collect();
        let mut plumbing: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(net.nodes.len());
        for (i, n) in net.nodes.iter().enumerate() {
            let from_data = n.inputs.iter().any(|x| feeds.contains(&x.as_str()) || (!x.is_empty() && !plumbing.contains(x.as_str()) && !net.weights.contains_key(x)));
            let small = self.rec(i).is_some_and(|r| r.shape.len() <= 1 && r.shape.iter().product::<usize>() <= 16);
            let tiny = small || self.rec(i).is_none();
            let hide = n.op == "Constant" || n.op == "Shape" || (!from_data && tiny) || (SHAPEY.contains(&n.op.as_str()) && small);
            if hide {
                for o in &n.outputs {
                    plumbing.insert(o.as_str());
                }
            }
            out.push(!hide);
        }
        out
    }

    fn flow(&mut self, ui: &mut Ui, net: &Network, body: Rect) {
        let nodes = &net.nodes;
        let shown = self.visible(net);
        // Pace order: the n-th visible node lights at cursor n.
        let mut order = vec![0usize; nodes.len()];
        let mut k = 0;
        for i in 0..nodes.len() {
            order[i] = k;
            if shown[i] {
                k += 1;
            }
        }
        // Nodes stay above the legend however far the graph is panned.
        ui.canvas.push_clip(Rect::new(body.x, body.y, body.w, body.h - 22.0));
        // Depth of each node: one more than its deepest input.
        let mut depth_of: HashMap<&str, usize> = HashMap::new();
        let mut depth = vec![0usize; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            if !shown[i] {
                continue;
            }
            let d = n.inputs.iter().filter_map(|x| depth_of.get(x.as_str())).max().map_or(0, |d| d + 1);
            depth[i] = d;
            for o in &n.outputs {
                depth_of.insert(o.as_str(), d);
            }
        }
        let levels = (0..nodes.len()).filter(|&i| shown[i]).map(|i| depth[i]).max().map_or(1, |d| d + 1);
        let mut per_level = vec![0usize; levels];
        let mut slot_in = vec![0usize; nodes.len()];
        for i in (0..nodes.len()).filter(|&i| shown[i]) {
            slot_in[i] = per_level[depth[i]];
            per_level[depth[i]] += 1;
        }
        let widest = per_level.iter().copied().max().unwrap_or(1);
        let (legend, area) = body.take_bottom(22.0);
        // Very deep graphs wrap into rows.
        let col_w_min = 78.0;
        let per_row = ((area.w / col_w_min) as usize).max(4).min(levels);
        let rows = levels.div_ceil(per_row);
        let row_h = area.h / rows as f32;
        let col_w = area.w / per_row as f32;
        let box_h = ((row_h - 24.0) / widest as f32 - 6.0).clamp(8.0, 30.0);
        let box_w = (col_w - 18.0).clamp(20.0, 120.0);
        // Zoom (scroll or pinch, about the pointer) and pan (drag); double-click resets.
        if ui.hover(area) {
            let (wheel, pinch) = (ui.input.scroll.1, ui.input.zoom);
            if wheel != 0.0 || pinch != 0.0 {
                let z0 = self.zoom;
                // exp(): a strong pinch-out (magnification below -1) must still shrink, never flip sign.
                let z1 = (z0 * (wheel * 0.006).exp() * pinch.exp()).clamp(0.3, 10.0);
                let (mx, my) = ui.input.mouse;
                self.pan.0 = mx - area.x - (mx - area.x - self.pan.0) * z1 / z0;
                self.pan.1 = my - area.y - (my - area.y - self.pan.1) * z1 / z0;
                self.zoom = z1;
            }
            if ui.input.double {
                self.zoom = 1.0;
                self.pan = (0.0, 0.0);
            } else if ui.input.pressed {
                self.drag = Some(ui.input.mouse);
            }
        }
        if let Some((lx, ly)) = self.drag {
            if !ui.input.down {
                self.drag = None;
            } else {
                let (mx, my) = ui.input.mouse;
                self.pan.0 += mx - lx;
                self.pan.1 += my - ly;
                self.drag = Some((mx, my));
                ui.set_cursor(Cursor::Grab);
            }
        }
        let (z, pan) = (self.zoom, self.pan);
        let place = |i: usize| -> Rect {
            let d = depth[i];
            let (row, col) = (d / per_row, d % per_row);
            let count = per_level[d];
            let x = area.x + col as f32 * col_w + (col_w - box_w) / 2.0;
            let total = count as f32 * (box_h + 6.0);
            let y = area.y + row as f32 * row_h + (row_h - total) / 2.0 + slot_in[i] as f32 * (box_h + 6.0);
            Rect::new(area.x + (x - area.x) * z + pan.0, area.y + (y - area.y) * z + pan.1, box_w * z, box_h * z)
        };
        let mut producer: HashMap<&str, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for o in &n.outputs {
                producer.insert(o.as_str(), i);
            }
        }
        // Edges with their tensor shapes.
        for (i, n) in nodes.iter().enumerate() {
            if !shown[i] {
                continue;
            }
            let b = place(i);
            for x in &n.inputs {
                let Some(&p) = producer.get(x.as_str()).filter(|&&p| shown[p]) else { continue };
                let a = place(p);
                let lit = self.lit(order[i]);
                let (x0, y0, x1, y1) = (a.right(), a.y + a.h / 2.0, b.x, b.y + b.h / 2.0);
                if (y1 - y0).abs() > row_h * 0.9 && x1 < x0 {
                    continue;
                }
                if !outside(a, body) || !outside(b, body) {
                    ui.canvas.line(x0, y0, x1, y1, 1.0, white(0.07 + 0.25 * lit));
                    if let Some(r) = self.rec(p).filter(|_| lit > 0.0 && col_w * z > 70.0) {
                        let s = fmt_shape(&r.shape);
                        let f = (7.0 * z.sqrt()).clamp(7.0, 11.0);
                        ui.label_center(Rect::new((x0 + x1) / 2.0 - 60.0, (y0 + y1) / 2.0 - f - 4.0, 120.0, f + 3.0), &s, f, Font::Mono, c(MUTED));
                    }
                }
            }
        }
        // Nodes, pulsing as they run.
        for (i, n) in nodes.iter().enumerate() {
            if !shown[i] {
                continue;
            }
            let b = place(i);
            if outside(b, body) {
                continue;
            }
            let lit = self.lit(order[i]);
            let col = op_color(&n.op);
            let pulse = if lit > 0.0 && lit < 1.0 { (1.0 - lit) * 6.0 } else { 0.0 };
            if pulse > 0.0 {
                ui.canvas.fill_round_rect(b.inset(-pulse), 5.0, col.with_alpha(0.25 * (1.0 - lit)));
            }
            ui.canvas.fill_round_rect(b, 3.0, if lit > 0.0 { c(PANEL).mix(col, 0.25) } else { c(PANEL) });
            ui.canvas.stroke_round_rect(b, 3.0, 1.0, col.with_alpha(0.3 + 0.7 * lit));
            let ri = self.rec_index(i);
            let thumb_w = if b.h >= 18.0 && b.w > b.h * 1.8 && lit > 0.0 { b.h - 4.0 } else { 0.0 };
            if let (Some(ri), true) = (ri, thumb_w > 0.0) {
                let r = &self.recs[ri];
                if let Some(img) = self.images.get(&(ri, 99)) {
                    ui.canvas.draw_image(img, r.thumb.1, r.thumb.0, Rect::new(b.right() - thumb_w - 2.0, b.y + 2.0, thumb_w, thumb_w), false);
                }
            }
            if b.h >= 10.0 {
                let f = (8.5 * z.sqrt()).clamp(8.5, 13.0).min(b.h - 2.0);
                ui.label(Rect::new(b.x + 4.0, b.y + (b.h - f - 2.0) / 2.0, b.w - thumb_w - 6.0, f + 2.0), &n.op, f, Font::Mono, c(INK).with_alpha(0.5 + 0.5 * lit));
            }
            if ui.hover(b) {
                let detail = ri.map(|ri| {
                    let r = &self.recs[ri];
                    format!("\n{} · {:.3} ms\nmean {:.4} · min {:.4} · max {:.4}", fmt_shape(&r.shape), r.seconds * 1000.0, r.mean, r.min, r.max)
                });
                ui.tip_here(format!("{} ({})\n{} → {}{}", n.name, n.op, n.inputs.join(", "), n.outputs.join(", "), detail.unwrap_or_default()));
            }
        }
        ui.canvas.pop_clip();
        ui.canvas.push_clip(body);
        // A legend of op families.
        let groups: [(&str, &str); 8] = [(mark("convolution"), "Conv"), (mark("linear"), "Gemm"), (mark("activation"), "Relu"), (mark("normalisation"), "LayerNormalization"), (mark("pooling"), "MaxPool"), (mark("recurrent"), "LSTM"), (mark("arithmetic"), "Add"), (mark("shape"), "Reshape")];
        let mut x = legend.x;
        for (word, op) in groups {
            let w = tr_dyn(word);
            ui.canvas.fill_round_rect(Rect::new(x, legend.y + 8.0, 9.0, 9.0), 2.0, op_color(op));
            let tw = ui.text_width(&w, 9.0, Font::Mono);
            ui.label(Rect::new(x + 13.0, legend.y + 5.0, tw + 4.0, 14.0), &w, 9.0, Font::Mono, c(MUTED));
            x += tw + 30.0;
        }
        ui.canvas.pop_clip();
        let hint = tr("scroll or pinch to zoom · drag to pan · double-click to reset");
        let hw = ui.text_width(&hint, 8.5, Font::Mono) + 8.0;
        ui.label(Rect::new(body.right() - hw, body.y + 2.0, hw, 12.0), &hint, 8.5, Font::Mono, c(MUTED).with_alpha(0.7));
        let top = self.top(net, 3);
        if !top.is_empty() && self.cursor >= k as f32 - 0.01 {
            let s: Vec<String> = top.iter().map(|(i, p)| format!("{} {:.1}%", LiveNet::label(net, *i), p * 100.0)).collect();
            ui.label_right(legend, &format!("{}  {}", tr("OUTPUT"), s.join(" · ")), 9.5, Font::Mono, c(GOLD));
        }
    }
}

/// Whether `a` lies wholly outside `b`.
fn outside(a: Rect, b: Rect) -> bool {
    a.right() < b.x || a.x > b.right() || a.bottom() < b.y || a.y > b.bottom()
}

/// Bilinear resize of an ARGB image.
fn upscale(img: &[u32], w: usize, h: usize, dw: usize, dh: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(dw * dh);
    let ch = |p: u32, s: u32| ((p >> s) & 0xFF) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) / dh as f32 * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0);
        let (y0, ty) = (fy as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) / dw as f32 * w as f32 - 0.5).clamp(0.0, w as f32 - 1.0);
            let (x0, tx) = (fx as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            let (a, b, c_, d) = (img[y0 * w + x0], img[y0 * w + x1], img[y1 * w + x0], img[y1 * w + x1]);
            let mut v = 0u32;
            for s in [0, 8, 16, 24] {
                let top = ch(a, s) * (1.0 - tx) + ch(b, s) * tx;
                let bottom = ch(c_, s) * (1.0 - tx) + ch(d, s) * tx;
                v |= ((top * (1.0 - ty) + bottom * ty).round() as u32).min(255) << s;
            }
            out.push(v);
        }
    }
    out
}

/// `top` (premultiplied, as `pixel` makes it) laid over an opaque `base`.
fn blend_px(base: u32, top: u32) -> u32 {
    let a = ((top >> 24) & 0xFF) as f32 / 255.0;
    let mix = |s: u32| {
        let (b, t) = (((base >> s) & 0xFF) as f32, ((top >> s) & 0xFF) as f32);
        ((b * (1.0 - a) + t).round() as u32).min(255) << s
    };
    0xFF00_0000 | mix(16) | mix(8) | mix(0)
}

/// A stack of feature-map tiles, the strongest in front; the ones behind show only their edges.
#[allow(clippy::too_many_arguments)]
fn stack(ui: &mut Ui, images: &HashMap<(usize, usize), Vec<u32>>, rec: usize, hw: (usize, usize), depth: usize, tx: f32, ty: f32, t: f32, off: f32, k: f32, edge: Color) {
    for d in (0..depth).rev() {
        let tile = Rect::new(tx + off * d as f32, ty + off * (depth - 1 - d) as f32, t, t);
        if let Some(img) = images.get(&(rec, d)) {
            if d == 0 {
                ui.canvas.draw_image(img, hw.1, hw.0, tile, false);
            } else {
                // Only the strips above and to the right of the tile in front are visible.
                for strip in [Rect::new(tile.x, tile.y, t, off), Rect::new(tile.right() - off, tile.y, off, t)] {
                    ui.canvas.push_clip(strip);
                    ui.canvas.draw_image(img, hw.1, hw.0, tile, false);
                    ui.canvas.pop_clip();
                }
            }
        }
        ui.canvas.stroke_round_rect(tile, 1.0, 1.0, if d == 0 { edge } else { white(0.12) });
        if k < 1.0 {
            ui.canvas.fill_rect(tile, c(PANEL).with_alpha(1.0 - k));
        }
    }
}

fn gate_word(g: &str) -> &'static str {
    match g {
        "input" => mark("input gate"),
        "forget" => mark("forget gate"),
        "cell" => mark("cell candidate"),
        "output" => mark("output gate"),
        "update" => mark("update gate"),
        "reset" => mark("reset gate"),
        _ => mark("candidate"),
    }
}

/// Units ordered by the step where they are most active, so the heat reads as a wave.
fn unit_order(h: &[f32], hidden: usize, steps: usize) -> Vec<usize> {
    let mut peak: Vec<(usize, usize)> = (0..hidden).map(|u| ((0..steps).max_by(|a, b| h[a * hidden + u].abs().total_cmp(&h[b * hidden + u].abs())).unwrap_or(0), u)).collect();
    peak.sort();
    peak.into_iter().map(|(_, u)| u).collect()
}

/// A `hidden × steps` heat image (units down, time across).
fn time_image(series: &[f32], hidden: usize, steps: usize, order: &[usize], color: Color) -> Vec<u32> {
    let mut v = vec![0f32; hidden * steps];
    for (row, &u) in order.iter().enumerate() {
        for t in 0..steps {
            v[row * steps + t] = series[t * hidden + u];
        }
    }
    heat(&v, color)
}

fn crop_cols(img: &[u32], w: usize, h: usize, from: usize, to: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity((to - from) * h);
    for y in 0..h {
        out.extend_from_slice(&img[y * w + from..y * w + to]);
    }
    out
}

fn busiest_units(series: &[f32], hidden: usize, steps: usize, k: usize) -> Vec<usize> {
    let mut var: Vec<(f32, usize)> = (0..hidden)
        .map(|u| {
            let m = (0..steps).map(|t| series[t * hidden + u]).sum::<f32>() / steps as f32;
            ((0..steps).map(|t| (series[t * hidden + u] - m).powi(2)).sum::<f32>(), u)
        })
        .collect();
    var.sort_by(|a, b| b.0.total_cmp(&a.0));
    var.into_iter().take(k).map(|(_, u)| u).collect()
}

pub fn family_word(f: Family) -> String {
    let _ = (FAMILIES, FACTS);
    tr_dyn(f.title())
}

/// The glossary term that explains a network operation.
fn term_for_op(op: &str) -> &'static str {
    let o = op.to_ascii_lowercase();
    if o.contains("conv") {
        "convolution"
    } else if o.contains("lstm") {
        "lstm"
    } else if o.contains("gru") {
        "gru"
    } else if o.contains("pool") {
        "pooling"
    } else if o.contains("relu") {
        "relu"
    } else if o.contains("attention") {
        "attention"
    } else {
        "layer"
    }
}
