//! What can be taken out of the input of each kind of model, for `rely`: pictures, tables,
//! sequences and clips (`network`), picture encoders (`vit`, `clip`, `vision`) and forecasters.
//! The other kinds are in `rely_more`.

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::{bail, Json, Result};

use crate::graph::input::Wants;
use crate::graph::{is_layer, Family, Network, Node, Tensor};
use crate::image::Image;
use crate::inspect::Flow;
use crate::rely::{skipping, Ask, Blank, Cut, LayerOf, Part, Picture, Plan, Shown, Spot, Subject, Unit};
use crate::ts::Rng;
use crate::vit::{Focus, Vit};

// ------------------------------------------------------------------ shared pieces

/// Cut `n` things into about `parts` stretches of nearly equal length.
pub fn stretches(n: usize, parts: usize) -> Vec<(usize, usize)> {
    let k = parts.clamp(1, n.max(1));
    (0..k).map(|i| (i * n / k, (i + 1) * n / k)).filter(|(a, b)| b > a).collect()
}

/// The usual spread of values.
pub fn spread(v: &[f32]) -> f32 {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n).sqrt()
}

/// What a row of scores is: chances add up to one, and so do logarithms of chances once raised.
pub fn unit_of(v: &[f32]) -> Unit {
    let sum: f32 = v.iter().sum();
    if v.len() >= 2 && v.iter().all(|x| (-1e-6..=1.0 + 1e-5).contains(x)) && (sum - 1.0).abs() < 1e-3 {
        Unit::Chance
    } else if v.len() >= 2 && v.iter().all(|x| *x <= 1e-6) && (v.iter().map(|x| x.exp()).sum::<f32>() - 1.0).abs() < 1e-3 {
        Unit::LogChance
    } else {
        Unit::Logits
    }
}

/// How alike two outputs are: 1 for the same, 0 for no closer than the blank input's output.
pub fn likeness(x: &[f32], whole: &[f32], blank: &[f32]) -> f32 {
    let d = |a: &[f32]| a.iter().zip(whole).map(|(p, q)| f64::from((p - q) * (p - q))).sum::<f64>();
    let far = d(blank);
    if far <= 0.0 { 1.0 } else { (1.0 - d(x) / far) as f32 }
}

/// A `c × h × w` picture cut into tiles.
pub struct Canvas {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
    blank: Vec<f32>,
    /// Tiles along the longer side, and along each.
    pub rows: usize,
    pub cols: usize,
    /// To turn values back into 0..1 for showing.
    mean: [f32; 3],
    std: [f32; 3],
    spread: f32,
}

impl Canvas {
    pub fn new(c: usize, h: usize, w: usize, data: Vec<f32>, norm: ([f32; 3], [f32; 3]), side: usize, blank: Blank) -> Canvas {
        let long = h.max(w).max(1);
        let side = side.clamp(1, long);
        let part = |n: usize| ((n * side + long / 2) / long).clamp(1, n);
        let (rows, cols) = (part(h), part(w));
        let plane = h * w;
        let mut empty = vec![0f32; data.len()];
        for (k, (out, src)) in empty.chunks_mut(plane).zip(data.chunks(plane)).enumerate() {
            match blank {
                Blank::Zero => {
                    let i = k.min(2);
                    out.fill(-norm.0[i] / norm.1[i]);
                }
                Blank::Blur => out.copy_from_slice(&blurred(src, h, w, (long / side).max(long / 12).max(1))),
                _ => out.fill(src.iter().sum::<f32>() / plane as f32),
            }
        }
        let spread = spread(&data);
        Canvas { c, h, w, data, blank: empty, rows, cols, mean: norm.0, std: norm.1, spread }
    }
    pub fn parts(&self) -> Vec<Part> {
        let (r, c) = (self.rows, self.cols);
        (0..r * c)
            .map(|i| {
                let (y, x) = (i / c, i % c);
                Part { name: format!("{}:{}", y + 1, x + 1), spot: Spot::Tile([x as f32 / c as f32, y as f32 / r as f32, 1.0 / c as f32, 1.0 / r as f32]) }
            })
            .collect()
    }
    /// The tile that a pixel lies in.
    fn tile(&self, y: usize, x: usize) -> usize {
        y * self.rows / self.h * self.cols + x * self.cols / self.w
    }
    pub fn compose(&self, keep: &[bool]) -> Vec<f32> {
        let plane = self.h * self.w;
        let on: Vec<bool> = (0..plane).map(|i| keep[self.tile(i / self.w, i % self.w)]).collect();
        self.data.iter().zip(&self.blank).enumerate().map(|(i, (a, b))| if on[i % plane] { *a } else { *b }).collect()
    }
    pub fn noisy(&self, amount: f32, seed: u64) -> Vec<f32> {
        noisy(&self.data, amount * self.spread, seed)
    }
    pub fn of(&self, a: Ask) -> Vec<f32> {
        match a {
            Ask::Keep(k) => self.compose(k),
            Ask::Noise(a, s) => self.noisy(a, s),
            Ask::Without(_) => self.data.clone(),
        }
    }
    /// The first frame of a clip, or the picture.
    pub fn show(&self, keep: &[bool]) -> Picture {
        let v = self.compose(keep);
        let plane = self.h * self.w;
        // A clip is laid out colour by colour, frame by frame.
        let (colours, frames) = if self.c > 4 && self.c.is_multiple_of(3) { (3, self.c / 3) } else { (self.c.min(3), 1) };
        let at = |k: usize, i: usize| {
            let k = if colours >= 3 { k } else { 0 };
            ((v[k * frames * plane + i] * self.std[k] + self.mean[k]).clamp(0.0, 1.0) * 255.0) as u32
        };
        Picture { w: self.w, h: self.h, px: (0..plane).map(|i| 0xff00_0000 | at(0, i) << 16 | at(1, i) << 8 | at(2, i)).collect() }
    }
}

pub fn noisy(v: &[f32], by: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    v.iter().map(|x| x + by * rng.normal() as f32).collect()
}

/// Three box blurs one after another, close to a Gaussian.
fn blurred(v: &[f32], h: usize, w: usize, r: usize) -> Vec<f32> {
    let mut v = v.to_vec();
    let line = |src: &[f32]| -> Vec<f32> {
        let n = src.len();
        let mut sum = vec![0f64; n + 1];
        (0..n).for_each(|i| sum[i + 1] = sum[i] + f64::from(src[i]));
        (0..n).map(|i| { let (a, b) = (i.saturating_sub(r), (i + r + 1).min(n)); ((sum[b] - sum[a]) / (b - a) as f64) as f32 }).collect()
    };
    for _ in 0..3 {
        for y in 0..h {
            let row = line(&v[y * w..(y + 1) * w]);
            v[y * w..(y + 1) * w].copy_from_slice(&row);
        }
        for x in 0..w {
            let col: Vec<f32> = line(&(0..h).map(|y| v[y * w + x]).collect::<Vec<_>>());
            col.iter().enumerate().for_each(|(y, c)| v[y * w + x] = *c);
        }
    }
    v
}

const PICTURE_SIDES: [usize; 6] = [3, 4, 6, 8, 10, 14];

/// A series of `f` channels cut into stretches of time, or by channel.
pub struct Lane {
    pub f: usize,
    pub values: Vec<f32>,
    spans: Vec<(usize, usize)>,
    by_channel: bool,
    blank: Blank,
    mean: Vec<f32>,
    spread: Vec<f32>,
}

impl Lane {
    /// `from` is the first step that is cut (earlier ones are never read).
    pub fn new(values: Vec<f32>, f: usize, from: usize, parts: usize, by_channel: bool, blank: Blank) -> Lane {
        let steps = values.len() / f.max(1);
        let column = |c: usize| values.iter().skip(from * f + c).step_by(f).copied().collect::<Vec<f32>>();
        let mean = (0..f).map(|c| { let v = column(c); v.iter().sum::<f32>() / v.len().max(1) as f32 }).collect();
        let spread = (0..f).map(|c| spread(&column(c))).collect();
        let spans = if by_channel { vec![(from, steps); f] } else { stretches(steps - from, parts).into_iter().map(|(a, b)| (a + from, b + from)).collect() };
        Lane { f, values, spans, by_channel, blank, mean, spread }
    }
    pub fn parts(&self, names: &[String]) -> Vec<Part> {
        if self.by_channel {
            return (0..self.f).map(|c| Part { name: names.get(c).cloned().unwrap_or_else(|| format!("x{}", c + 1)), spot: Spot::Entry(c, 1) }).collect();
        }
        self.spans.iter().map(|&(a, b)| Part { name: if b - a == 1 { format!("{}", a + 1) } else { format!("{}–{}", a + 1, b) }, spot: Spot::Span(a, b) }).collect()
    }
    pub fn of(&self, a: Ask) -> Vec<f32> {
        match a {
            Ask::Keep(k) => self.compose(k),
            Ask::Noise(a, s) => {
                let mut rng = Rng::new(s);
                self.values.iter().enumerate().map(|(i, v)| v + a * self.spread[i % self.f] * rng.normal() as f32).collect()
            }
            Ask::Without(_) => self.values.clone(),
        }
    }
    pub fn compose(&self, keep: &[bool]) -> Vec<f32> {
        let mut v = self.values.clone();
        let f = self.f;
        if self.by_channel {
            for c in (0..f).filter(|c| !keep[*c]) {
                let fill = if self.blank == Blank::Zero { 0.0 } else { self.mean[c] };
                v.iter_mut().skip(c).step_by(f).for_each(|x| *x = fill);
            }
            return v;
        }
        let mut i = 0;
        while i < self.spans.len() {
            if keep[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < self.spans.len() && !keep[i] {
                i += 1;
            }
            let (a, b) = (self.spans[first].0, self.spans[i - 1].1);
            let steps = v.len() / f;
            for c in 0..f {
                // The values on either side of the gap; with none, the mean.
                let left = (first > 0).then(|| self.values[(a - 1) * f + c]);
                let right = (b < steps).then(|| self.values[b * f + c]);
                for t in a..b {
                    v[t * f + c] = match (self.blank, left, right) {
                        (Blank::Zero, ..) => 0.0,
                        (Blank::Line, Some(l), Some(r)) => l + (r - l) * (t + 1 - a) as f32 / (b - a + 1) as f32,
                        (Blank::Line, Some(x), None) | (Blank::Line, None, Some(x)) => x,
                        _ => self.mean[c],
                    };
                }
            }
        }
        v
    }
}

// ------------------------------------------------------------------ networks

/// What a network is asked about: its input tensors, and where they come from.
#[derive(Default, Clone)]
pub struct Feed {
    pub feeds: Vec<(String, Tensor)>,
    /// Other rows of the same table, for the mean and the spread of every column.
    pub rows: Vec<Vec<f32>>,
    /// Tokens of a text that were really typed (the rest is padding).
    pub typed: usize,
    /// The text the tokens were made from, if any.
    pub text: String,
}

/// The value of an output port that is explained, and how to read it.
#[derive(Clone)]
struct Reader {
    port: String,
    names: Vec<String>,
    unit: Unit,
    /// One sigmoid output: the chance of yes, given as no and yes.
    yes: bool,
    /// An output as large as the input: how alike it stays.
    like: Option<(Vec<f32>, Vec<f32>)>,
}

impl Reader {
    fn row(t: &Tensor) -> Vec<f32> {
        let k = t.shape.last().copied().unwrap_or(1).max(1);
        if let [_, c, h, w] = t.shape[..] {
            if h * w > 1 {
                // A map per class: the mean of each.
                return t.data.chunks(h * w).take(c).map(|m| m.iter().sum::<f32>() / m.len() as f32).collect();
            }
            return t.data.iter().take(c).copied().collect();
        }
        // The last step of a sequence.
        t.data[t.data.len().saturating_sub(k)..].to_vec()
    }
    fn read(&self, outs: &HashMap<String, Arc<Tensor>>) -> Result<Vec<f32>> {
        let Some(t) = outs.get(&self.port) else { bail!("The network did not give its output {}", self.port) };
        if let Some((whole, blank)) = &self.like {
            return Ok(vec![likeness(&t.data, whole, blank)]);
        }
        let v = Reader::row(t);
        Ok(if self.yes { vec![1.0 - v[0], v[0]] } else { v })
    }
}

fn reader(net: &Network, outs: &HashMap<String, Arc<Tensor>>, input: usize) -> Result<Reader> {
    let mut best: Option<(i32, &str, &Arc<Tensor>)> = None;
    for (i, o) in net.outputs.iter().enumerate() {
        let Some(t) = outs.get(&o.name).filter(|t| t.items.is_none() && !t.data.is_empty()) else { continue };
        let name = o.name.to_lowercase();
        let whole_numbers = net.nodes.iter().any(|n| n.outputs.contains(&o.name) && matches!(n.op.as_str(), "ArgMax" | "Cast" | "TopK"));
        let mut s = -(i as i32);
        s += if ["prob", "shares", "logit", "score"].iter().any(|k| name.contains(k)) { 20 } else { 0 };
        s += if t.shape.last().is_some_and(|k| *k > 1) { 10 } else { 0 };
        s -= if whole_numbers || name.contains("label") { 30 } else { 0 };
        s += if net.family == Family::Autoencoder && t.data.len() == input { 40 } else { 0 };
        if best.is_none_or(|b| s > b.0) {
            best = Some((s, &o.name, t));
        }
    }
    let Some((_, port, t)) = best else { bail!("The network gave no numbers to explain") };
    let made_by = net.nodes.iter().find(|n| n.outputs.iter().any(|o| o == port)).map_or("", |n| n.op.as_str());
    let mut r = Reader { port: port.to_string(), names: Vec::new(), unit: Unit::Amount, yes: false, like: None };
    if t.data.len() == input && input > 16 {
        r.like = Some((t.data.clone(), Vec::new()));
        r.names = vec!["likeness".into()];
        return Ok(r);
    }
    let v = Reader::row(t);
    if v.len() == 1 && made_by == "Sigmoid" {
        r.yes = true;
        r.unit = Unit::Chance;
        r.names = if net.labels.len() == 2 { net.labels.clone() } else { vec!["no".into(), "yes".into()] };
        return Ok(r);
    }
    if v.len() > 1 {
        r.unit = match made_by {
            // Rounding of a wide softmax can hide that it adds up to one.
            "Softmax" => Unit::Chance,
            "LogSoftmax" => Unit::LogChance,
            _ => unit_of(&v),
        };
    }
    r.names = (0..v.len()).map(|i| net.labels.get(i).cloned().unwrap_or_else(|| if v.len() == 1 { net.outputs.iter().find(|o| o.name == port).map_or("y".into(), |o| o.name.clone()) } else { i.to_string() })).collect();
    Ok(r)
}

/// The layers of a network that can be passed over or silenced: (node, passed over).
fn network_layers(net: &Network, feeds: &[(String, Tensor)], silence: bool) -> Result<Vec<(usize, bool)>> {
    let mut shapes: HashMap<String, Vec<usize>> = feeds.iter().map(|(n, t)| (n.clone(), t.shape.clone())).collect();
    let mut found = Vec::new();
    net.run(feeds.to_vec(), &mut |s| {
        if is_layer(&s.node.op) && s.node.inputs.iter().any(|i| net.weights.contains_key(i)) {
            let same = s.node.inputs.first().and_then(|i| shapes.get(i)).is_some_and(|x| *x == s.output.shape);
            found.push((s.index, same && !silence));
        }
        if let Some(o) = s.node.outputs.first() {
            shapes.insert(o.clone(), s.output.shape.clone());
        }
        Flow::Continue
    })?;
    // Without the last one there is no output left to look at.
    found.pop();
    found.retain(|(i, _)| net.nodes[*i].graphs.is_empty());
    Ok(found)
}

/// The network with one node passed over, or its output set to zero.
fn without_node(net: &Network, at: usize, skip: bool) -> Network {
    let mut n = Network {
        nodes: net.nodes.clone(),
        weights: net.weights.clone(),
        inputs: net.inputs.clone(),
        outputs: net.outputs.clone(),
        family: net.family,
        params: net.params,
        census: Vec::new(),
        origin: String::new(),
        labels: Vec::new(),
        feature_names: Vec::new(),
        vocab: Vec::new(),
        embedding: None,
        opset: net.opset,
        dtypes: net.dtypes.clone(),
        torch: None,
    };
    let old = &net.nodes[at];
    if skip {
        n.nodes[at] = Node::new(&old.name, "Identity", &[&old.inputs[0]], &[&old.outputs[0]], Json::object());
        return n;
    }
    n.weights.insert("rely.zero".into(), Arc::new(Tensor::scalar(0.0)));
    let mut extra = Vec::new();
    for (k, o) in old.outputs.iter().enumerate().filter(|o| !o.1.is_empty()) {
        let raw = format!("{o}.rely");
        extra.push(Node::new(&raw, "Mul", &[&raw, "rely.zero"], &[o], Json::object()));
        n.nodes[at].outputs[k] = raw;
    }
    n.nodes.splice(at + 1..at + 1, extra);
    n
}

/// The mean of every column that the network itself remembers (what it takes out of its input).
/// What a network reads, with one more thing told apart: a table row, whose columns have names or
/// were scaled one by one in training, is not a sequence although any number of rows may be given.
pub fn reads(net: &Network) -> Wants {
    match (net.wants(), net.inputs.first()) {
        (Wants::Sequence { features }, Some(p)) if p.dims.len() == 2 && features > 1 && (net.feature_names.len() == features || own_mean(net, features).is_some()) => Wants::Vector { width: features },
        (w, _) => w,
    }
}

fn own_mean(net: &Network, width: usize) -> Option<Vec<f32>> {
    if let Some(m) = net.weights.get("input.mean").filter(|m| m.data.len() == width) {
        return Some(m.data.clone());
    }
    net.nodes.iter().find(|n| n.op == "Scaler").and_then(|n| n.floats("offset")).filter(|m| m.len() == width)
}

fn own_spread(net: &Network, width: usize) -> Option<Vec<f32>> {
    if let Some(m) = net.weights.get("input.spread").filter(|m| m.data.len() == width) {
        return Some(m.data.clone());
    }
    net.nodes.iter().find(|n| n.op == "Scaler").and_then(|n| n.floats("scale")).filter(|m| m.len() == width).map(|m| m.iter().map(|v| 1.0 / v.abs().max(1e-9)).collect())
}

type Fill = Box<dyn Fn(Ask) -> Vec<(String, Tensor)> + Send + Sync>;

/// A general network on one input.
pub fn network(net: Arc<Network>, feed: &Feed, cut: &Cut) -> Result<Subject> {
    let Some((first, tensor)) = feed.feeds.first().cloned() else { bail!("There is no input to take apart") };
    let rest: Vec<(String, Tensor)> = feed.feeds[1..].to_vec();
    let shape = tensor.shape.clone();
    let give = move |t: Vec<f32>, shape: Vec<usize>| -> Vec<(String, Tensor)> { std::iter::once((first.clone(), Tensor::new(shape, t))).chain(rest.iter().cloned()).collect() };
    let n = tensor.data.len();
    let side = (n as f32).sqrt().round() as usize;
    let flat_picture = side * side == n && side >= 8 && net.feature_names.is_empty();
    let (parts, plan, fill, show, noise): (Vec<Part>, Plan, Fill, crate::rely::Show, bool) = match reads(&net) {
        Wants::Vector { .. } if !flat_picture => {
            let mean = if feed.rows.iter().any(|r| r.len() == n) {
                let rows: Vec<&Vec<f32>> = feed.rows.iter().filter(|r| r.len() == n).collect();
                Some((0..n).map(|c| rows.iter().map(|r| r[c]).sum::<f32>() / rows.len() as f32).collect::<Vec<f32>>())
            } else {
                own_mean(&net, n)
            };
            let blanks: &[Blank] = if mean.is_some() { &[Blank::Mean, Blank::Zero] } else { &[Blank::Zero] };
            let plan = Plan::settle(cut, 24, if n > 8 { &[8, 12, 16, 24, 48] } else { &[] }, blanks, &[]);
            let base = if plan.blank == Some(Blank::Mean) { mean.clone().unwrap_or_default() } else { vec![0.0; n] };
            let by: Vec<f32> = if feed.rows.len() > 2 {
                (0..n).map(|c| spread(&feed.rows.iter().filter_map(|r| r.get(c).copied()).collect::<Vec<_>>())).collect()
            } else {
                own_spread(&net, n).unwrap_or_else(|| vec![spread(&tensor.data); n])
            };
            let groups = stretches(n, plan.parts);
            let name = |i: usize| net.feature_names.get(i).cloned().unwrap_or_else(|| format!("x{}", i + 1));
            let parts = groups.iter().map(|&(a, b)| Part { name: if b - a == 1 { name(a) } else { format!("{} – {}", name(a), name(b - 1)) }, spot: Spot::Entry(a, b - a) }).collect();
            let x = tensor.data.clone();
            let blank = move |keep: &[bool]| {
                let mut v = x.clone();
                groups.iter().zip(keep).filter(|g| !g.1).for_each(|((a, b), _)| v[*a..*b].copy_from_slice(&base[*a..*b]));
                v
            };
            let blank = Arc::new(blank);
            let (b2, x) = (blank.clone(), tensor.data.clone());
            let fill = move |a: Ask| {
                let v = match a {
                    Ask::Keep(k) => blank(k),
                    Ask::Noise(a, s) => {
                        let mut rng = Rng::new(s);
                        x.iter().zip(&by).map(|(v, b)| v + a * b * rng.normal() as f32).collect()
                    }
                    Ask::Without(_) => x.clone(),
                };
                give(v, shape.clone())
            };
            (parts, plan, Box::new(fill), Box::new(move |k| Shown::Numbers(b2(k))), true)
        }
        w @ (Wants::Picture { .. } | Wants::Clip { .. } | Wants::Vector { .. }) => {
            let (c, h, w) = match w {
                Wants::Vector { .. } => (1, side, side),
                _ => {
                    let d = tensor.shape.len();
                    let (h, w) = (tensor.shape[d - 2], tensor.shape[d - 1]);
                    (n / (h * w).max(1), h, w)
                }
            };
            if h * w == 0 || c * h * w != n {
                bail!("The picture has no size");
            }
            // Bright strokes on a dark ground: dark is what "nothing there" looks like.
            let dark = c == 1 && tensor.data.iter().sum::<f32>() / (n as f32) < 0.35;
            let blanks = if dark { [Blank::Zero, Blank::Mean, Blank::Blur] } else { [Blank::Blur, Blank::Mean, Blank::Zero] };
            let sizes: Vec<usize> = PICTURE_SIDES.iter().copied().filter(|s| *s <= h.max(w)).map(|s| s * s).collect();
            let plan = Plan::settle(cut, if h.max(w) < 48 { 16 } else { 36 }, &sizes, &blanks, &[]);
            let canvas = Arc::new(Canvas::new(c, h, w, tensor.data.clone(), net.picture_norm(), (plan.parts as f32).sqrt().round() as usize, plan.blank.unwrap_or(Blank::Mean)));
            let shown = canvas.clone();
            (canvas.parts(), plan, Box::new(move |a: Ask| give(canvas.of(a), shape.clone())), Box::new(move |k| Shown::Picture(shown.show(k))), true)
        }
        Wants::Sequence { features } => {
            let f = features.max(1);
            let steps = n / f;
            if steps < 2 && f < 2 {
                bail!("One number cannot be taken apart");
            }
            let ways: &[&'static str] = if f > 1 && steps > 1 { &["time", "columns"] } else if f > 1 { &["columns"] } else { &["time"] };
            let plan = Plan::settle(cut, 12, &[6, 8, 12, 16, 24, 48], &[Blank::Mean, Blank::Line, Blank::Zero], ways);
            let by_channel = plan.ways[plan.way] == "columns";
            let lane = Arc::new(Lane::new(tensor.data.clone(), f, 0, plan.parts, by_channel, plan.blank.unwrap_or(Blank::Mean)));
            let shown = lane.clone();
            (lane.parts(&net.feature_names), plan, Box::new(move |a: Ask| give(lane.of(a), shape.clone())), Box::new(move |k| Shown::Series(shown.compose(k), f)), true)
        }
        Wants::Tokens => {
            let typed = if feed.typed == 0 { n } else { feed.typed.min(n) };
            let ids = tensor.data.clone();
            // A length the file was exported with: what is taken out is padded at the end instead.
            let shorter = |k: usize| {
                let mut s = shape.clone();
                if let Some(l) = s.last_mut() {
                    *l = k;
                }
                net.run(give(ids[..k].to_vec(), s), &mut |_| Flow::Continue).is_ok()
            };
            let padded = typed < n || n > 1 && !shorter(n - 1);
            let find = |names: &[&str]| net.vocab.iter().position(|v| names.contains(&v.as_str())).map(|i| i as f32);
            let unknown = find(&["<unk>", "[UNK]", "<UNK>", "unk"]);
            let mut blanks = vec![Blank::Remove, Blank::Pad];
            if unknown.is_some() {
                blanks.push(Blank::Unknown);
            }
            let plan = Plan::settle(cut, 24, &[8, 12, 16, 24, 48], &blanks, &[]);
            // Characters are read as words; whole words stay whole.
            // Without a vocabulary the network is given letters by their code: the text itself is shown.
            let letters: Vec<String> = feed.text.chars().map(String::from).collect();
            let pieces: Vec<String> = if net.vocab.is_empty() && letters.len() == typed { letters } else { ids[..typed].iter().map(|i| net.token(*i as usize)).collect() };
            let letters = pieces.iter().filter(|p| p.chars().count() <= 1).count() * 2 > typed;
            let mut words: Vec<(usize, usize)> = Vec::new();
            for (i, p) in pieces.iter().enumerate() {
                match words.last_mut() {
                    Some(w) if letters && !p.trim().is_empty() && !pieces[i - 1].trim().is_empty() => w.1 = i + 1,
                    _ if letters && p.trim().is_empty() => {}
                    _ => words.push((i, i + 1)),
                }
            }
            // One long word is taken apart letter by letter.
            if words.len() < 3 {
                words = (0..typed).map(|i| (i, i + 1)).collect();
            }
            let groups: Vec<(usize, usize)> = stretches(words.len(), plan.parts).into_iter().map(|(a, b)| (words[a].0, words[b - 1].1)).collect();
            let text = |a: usize, b: usize| if letters { pieces[a..b].concat() } else { pieces[a..b].join(" ") };
            let names: Vec<String> = groups.iter().map(|&(a, b)| text(a, b)).collect();
            let parts = names.iter().enumerate().map(|(i, w)| Part { name: w.clone(), spot: Spot::Word(i) }).collect();
            let (pad, how) = (net.pad_value(), plan.blank);
            let fill = move |a: Ask| {
                let mut v = ids.clone();
                if let Ask::Keep(keep) = a {
                    for ((a, b), _) in groups.iter().zip(keep).filter(|g| !g.1) {
                        let with = match how {
                            Some(Blank::Unknown) => unknown.unwrap_or(pad),
                            Some(Blank::Pad) => pad,
                            _ => f32::NAN,
                        };
                        v[*a..*b].fill(with);
                    }
                    v.retain(|x| !x.is_nan());
                    if v.is_empty() || padded {
                        v.resize(if padded { n } else { 1 }, pad);
                    }
                }
                let mut s = shape.clone();
                if let Some(l) = s.last_mut() {
                    *l = v.len();
                }
                give(v, s)
            };
            (parts, plan, Box::new(fill), Box::new(move |k| Shown::Words(names.iter().zip(k).map(|(n, k)| if *k { n.clone() } else { String::new() }).collect())), false)
        }
    };
    let whole = net.run(feed.feeds.clone(), &mut |_| Flow::Continue)?;
    let mut read = reader(&net, &whole, n)?;
    if let Some((_, blank)) = &mut read.like {
        let outs = net.run(fill(Ask::Keep(&vec![false; parts.len()])), &mut |_| Flow::Continue)?;
        *blank = outs.get(&read.port).map(|t| t.data.clone()).unwrap_or_default();
    }
    let found = network_layers(&net, &feed.feeds, cut.silence)?;
    let layers = found.iter().map(|&(i, skips)| LayerOf { name: net.nodes[i].name.clone(), skips }).collect();
    let (outputs, unit) = (read.names.clone(), read.unit);
    let raw = read.like.as_ref().map(|l| l.0.clone()).unwrap_or_default();
    let run = move |a: Ask| {
        let feeds = fill(a);
        let outs = match a {
            Ask::Without(l) => without_node(&net, found[l].0, found[l].1).run(feeds, &mut |_| Flow::Continue)?,
            _ => net.run(feeds, &mut |_| Flow::Continue)?,
        };
        read.read(&outs)
    };
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise, layers, run: Box::new(run), show, drawn: None, raw, plan })
}

// ------------------------------------------------------------------ picture encoders

fn picture_plan(cut: &Cut, side: usize) -> Plan {
    let sizes: Vec<usize> = PICTURE_SIDES.iter().copied().filter(|s| *s <= side).map(|s| s * s).collect();
    Plan::settle(cut, 36, &sizes, &[Blank::Blur, Blank::Mean, Blank::Zero], &[])
}

fn layer_names(n: usize) -> Vec<LayerOf> {
    (0..n).map(|l| LayerOf { name: (l + 1).to_string(), skips: true }).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    crate::encoder::cosine(a, b)
}

/// What a picture encoder is asked: its classes, or how alike the picture stays to itself.
pub fn vit(vit: Arc<Vit>, image: &Image, cut: &Cut) -> Result<Subject> {
    let px = vit.prepare(image);
    let plan = picture_plan(cut, px.width.max(px.height));
    let norm = (vit.prep.mean, vit.prep.std);
    let canvas = Arc::new(Canvas::new(3, px.height, px.width, px.values, norm, (plan.parts as f32).sqrt().round() as usize, plan.blank.unwrap_or(Blank::Blur)));
    let whole = vit.forward(&canvas.data, canvas.h, canvas.w, Focus::Class, |_| {})?;
    let classes = whole.logits.len();
    let (outputs, unit) = if classes > 1 { ((0..classes).map(|i| vit.labels.get(i).cloned().unwrap_or_else(|| i.to_string())).collect(), Unit::Logits) } else { (vec!["likeness".to_string()], Unit::Amount) };
    // The last layer is left in where it is the only one.
    let can: Vec<usize> = (0..vit.layers()).filter(|l| vit.can_skip(*l)).collect();
    let layers = can.iter().map(|l| LayerOf { name: (l + 1).to_string(), skips: true }).collect();
    let shown = canvas.clone();
    let parts = canvas.parts();
    let raw = if classes > 1 { Vec::new() } else { whole.embeds.clone() };
    let run = move |a: Ask| {
        let v = canvas.of(a);
        let go = || vit.forward(&v, canvas.h, canvas.w, Focus::Class, |_| {});
        let o = match a {
            Ask::Without(l) => skipping(can[l], go)?,
            _ => go()?,
        };
        Ok(if classes > 1 { o.logits } else { vec![cosine(&o.embeds, &whole.embeds)] })
    };
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise: true, layers, run: Box::new(run), show: Box::new(move |k| Shown::Picture(shown.show(k))), drawn: None, raw, plan })
}

/// A picture against a few descriptions (CLIP, SigLIP).
pub fn clip(clip: Arc<crate::clip::Clip>, image: &Image, texts: &[String], cut: &Cut) -> Result<Subject> {
    if texts.len() < 2 {
        bail!("Give at least two descriptions to choose between");
    }
    let px = clip.prepare(image);
    let plan = picture_plan(cut, px.width.max(px.height));
    let norm = (clip.vision.prep.mean, clip.vision.prep.std);
    let canvas = Arc::new(Canvas::new(3, px.height, px.width, px.values, norm, (plan.parts as f32).sqrt().round() as usize, plan.blank.unwrap_or(Blank::Blur)));
    let read: Vec<Vec<f32>> = texts.iter().map(|t| clip.text_embeds(t)).collect::<Result<_>>()?;
    let shown = canvas.clone();
    let parts = canvas.parts();
    let layers = layer_names(clip.vision.layers());
    let run = move |a: Ask| {
        let v = canvas.of(a);
        let go = || clip.image(&v, canvas.h, canvas.w, Focus::Class, |_| {});
        let o = match a {
            Ask::Without(l) => skipping(l, go)?,
            _ => go()?,
        };
        Ok(read.iter().map(|t| clip.logit(&o.embeds, t)).collect())
    };
    Ok(Subject { parts, outputs: texts.to_vec(), unit: Unit::Logits, tolerance: Vec::new(), noise: true, layers, run: Box::new(run), show: Box::new(move |k| Shown::Picture(shown.show(k))), drawn: None, raw: Vec::new(), plan })
}

/// The picture side of a language model that reads pictures (Qwen-VL): how alike what it hands on stays.
pub fn vision(m: Arc<crate::vision::Vision>, image: &Image, cut: &Cut) -> Result<Subject> {
    let plan = picture_plan(cut, image.width.max(image.height));
    let plane = image.width * image.height;
    let mut data = vec![0f32; 3 * plane];
    image.rgb.chunks(3).enumerate().for_each(|(i, p)| (0..3).for_each(|c| data[c * plane + i] = p[c] / 255.0));
    let canvas = Arc::new(Canvas::new(3, image.height, image.width, data, ([0.0; 3], [1.0; 3]), (plan.parts as f32).sqrt().round() as usize, plan.blank.unwrap_or(Blank::Blur)));
    let (width, height) = (image.width, image.height);
    let see = move |v: &[f32]| -> Result<Vec<f32>> {
        let rgb = (0..plane).flat_map(|i| (0..3).map(move |c| v[c * plane + i].clamp(0.0, 1.0) * 255.0)).collect();
        Ok(m.encode_live(&Image { width, height, rgb }, crate::vision::Focus::Average, |_| {})?.merged)
    };
    let whole = see(&canvas.data)?;
    let raw = whole.clone();
    let parts = canvas.parts();
    let (input, shown) = (canvas.clone(), canvas);
    let run = move |a: Ask| Ok(vec![cosine(&see(&input.of(a))?, &whole)]);
    Ok(Subject { parts, outputs: vec!["likeness".into()], unit: Unit::Amount, tolerance: Vec::new(), noise: true, layers: Vec::new(), run: Box::new(run), show: Box::new(move |k| Shown::Picture(shown.show(k))), drawn: None, raw, plan })
}

// ------------------------------------------------------------------ forecasters

/// A forecaster on a series: the stretches of the past, or the channels, against the steps ahead.
pub fn forecaster(f: Arc<crate::ts::Forecaster>, input: &crate::ts::Input, options: &crate::ts::Options, cut: &Cut) -> Result<Subject> {
    use crate::ts::Runner;
    let len = input.len();
    let reads = f.context_length().max(f.history_needed()).min(options.context.unwrap_or(usize::MAX).max(f.history_needed()));
    let from = len.saturating_sub(reads);
    if len - from < 4 {
        bail!("The series is too short to take apart");
    }
    let c = input.channels.len();
    let distinct = c > 1 && input.channels[1..].iter().any(|x| *x != input.channels[0]);
    let ways: &[&'static str] = if distinct { &["time", "columns"] } else { &["time"] };
    let plan = Plan::settle(cut, 12, &[6, 8, 12, 16, 24, 32], &[Blank::Line, Blank::Mean, Blank::Zero], ways);
    let filled: Vec<Vec<f32>> = input.channels.iter().map(|x| crate::ts::fill_missing(x)).collect();
    let flat: Vec<f32> = (0..len).flat_map(|t| filled.iter().map(move |x| x[t])).collect();
    let lane = Arc::new(Lane::new(flat, c, from, plan.parts, plan.way == 1, plan.blank.unwrap_or(Blank::Line)));
    let options = options.clone();
    let ask = input.clone();
    let shown = lane.clone();
    let parts = lane.parts(&[]);
    let layers = match &f.runner {
        Runner::PatchTst(m) => m.layers.len(),
        Runner::Tst(m) => m.enc.len(),
        Runner::Chronos(m) => m.w.encoder.layers.len(),
        Runner::Bolt(m) => m.w.encoder.layers.len(),
    };
    let run = move |a: Ask| {
        let v = lane.of(a);
        let mut now = ask.clone();
        now.channels = (0..c).map(|k| v.iter().skip(k).step_by(c).copied().collect()).collect();
        // The same random draws every time, so that only the input makes a difference.
        let go = || f.forecast(&now, &options);
        let out = match a {
            Ask::Without(l) => skipping(l, go)?,
            _ => go()?,
        }
        .point_forecast();
        Ok(std::iter::once(out.iter().sum::<f32>() / out.len().max(1) as f32).chain(out.iter().copied()).collect::<Vec<f32>>())
    };
    let whole = run(Ask::Keep(&vec![true; parts.len()]))?;
    let outputs = std::iter::once("mean".to_string()).chain((1..whole.len()).map(|t| t.to_string())).collect();
    Ok(Subject { parts, outputs, unit: Unit::Amount, tolerance: Vec::new(), noise: true, layers: layer_names(layers), run: Box::new(run), show: Box::new(move |k| Shown::Series(shown.compose(k), c)), drawn: None, raw: Vec::new(), plan })
}
