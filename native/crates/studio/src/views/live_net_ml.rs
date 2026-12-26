//! Live network styles for classical models (ONNX-ML operators, from ONNX, XGBoost, LightGBM...):
//! - Trees: the input as an editable table row (a CSV row from the shared workspace file, or typed
//!   values), the current tree with the path this row takes, each tree's contribution and the
//!   running total, feature importance (splits per feature, and the ones this row used), and a
//!   two-feature decision-boundary slice with the row marked. Playback steps through the trees.
//! - Linear (linear / logistic regression, linear SVM, scaler pipelines) and kernel SVMs: weight ×
//!   feature bars with the running score, the boundary slice and the prediction. Playback steps
//!   through the features.
//!
//! Everything heavy (the run, the paths, the boundary grid) is computed when the row or the
//! chosen features change, never per frame.

use super::*;
use modeldive_engine::graph::ml::{self as mlops, Mode, Tree};
use modeldive_engine::graph::Flow;

/// Up to this many feature cells are drawn in the row editor.
const MAX_CELLS: usize = 64;
/// The boundary grid is G × G.
const G: usize = 40;
/// Tree drawing shows this many levels below the root.
const DEPTH: usize = 7;
const CLASS_COLORS: [u32; 8] = [BLUE, ORANGE, TEAL, PINK, GOLD, PURPLE, 0x8fd16a, 0xc9a46b];

#[derive(Clone)]
pub(super) enum Kind {
    Trees { trees: Vec<Tree>, classes: usize, regression: bool },
    Linear { coef: Vec<f32>, intercept: Vec<f32>, classes: usize },
    Svm,
    /// Several parts, or none of the kinds above: every calculation in order with this row's numbers.
    Steps,
}

#[derive(Default)]
pub(super) struct MlState {
    key: usize,
    kind: Option<Kind>,
    /// The ML node and its input's name.
    node: usize,
    features: usize,
    names: Vec<String>,
    /// Rows from the input (CSV file or typed), the source they came from, the row in use.
    rows: Vec<Vec<f32>>,
    /// The average training row, for a network that keeps it: what the cells begin with.
    usual: Vec<f32>,
    source: String,
    row: usize,
    cells: Vec<String>,
    values: Vec<f32>,
    /// What the last evaluation used, to know when to evaluate again.
    evaluated: Option<(Vec<u32>, usize, usize)>,
    /// The ML node's input for this row (after scalers etc.), the graph outputs, the paths.
    fed: Vec<f32>,
    outputs: Vec<(String, Vec<f32>)>,
    paths: Vec<Vec<usize>>,
    /// Per tree: its leaf weight per class / target.
    contrib: Vec<Vec<f32>>,
    /// Every calculation for this row: (result name, operator, values, how many values).
    steps: Vec<(String, String, Vec<f32>, usize)>,
    /// Splits per feature over all trees, and splits on this row's paths.
    splits: Vec<usize>,
    used: Vec<usize>,
    /// The two features of the boundary slice and the picture (G × G).
    pick: (usize, usize),
    picked_by_hand: bool,
    ranges: Vec<(f32, f32)>,
    boundary: Vec<u32>,
    boundary_note: String,
    error: Option<String>,
    replayed: bool,
    /// Total gain per feature when the file records it (XGBoost, LightGBM).
    gain: Option<Vec<f32>>,
}

/// The one tree, linear or SVM node that is the whole model (ensembles and the rest have none).
fn ml_node(net: &Network) -> Option<usize> {
    let kinds = ["TreeEnsembleClassifier", "TreeEnsembleRegressor", "LinearClassifier", "LinearRegressor", "SVMClassifier", "SVMRegressor"];
    let mut all = net.nodes.iter().enumerate().filter(|(_, n)| kinds.contains(&n.op.as_str())).map(|(i, _)| i);
    let first = all.next()?;
    if !table_input(net) {
        return Some(first);
    }
    // Anything after it but a sign, a scale or a link means it is one part of a larger answer.
    let after = net.nodes[first + 1..].iter().all(|n| matches!(n.op.as_str(), "Constant" | "Neg" | "Div" | "ReduceSum" | "Exp" | "ZipMap" | "Cast" | "Identity"));
    (all.next().is_none() && (after || net.nodes[first].op.starts_with("Tree"))).then_some(first)
}

/// The readers of table models call their input `X`: [rows, features].
fn table_input(net: &Network) -> bool {
    matches!(&net.inputs[..], [x] if x.name == "X" && x.dims.len() == 2 && x.dims[1].is_some_and(|f| f > 0)) && !net.outputs.is_empty()
}

pub(super) fn is_classical(net: &Network) -> bool {
    table_input(net) || ml_node(net).is_some()
}

/// Bookkeeping between calculations, not worth a line of its own.
fn plumbing(op: &str) -> bool {
    matches!(op, "Constant" | "Reshape" | "Cast" | "Concat" | "Identity" | "Unsqueeze" | "Squeeze" | "Shape")
}

/// A result's name without the counter the reader adds: `distances_12` is "distances".
fn plain_name(s: &str) -> String {
    let base = s.rsplit_once('_').filter(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())).map_or(s, |(b, _)| b);
    base.replace('_', " ")
}

fn numbers_in(line: &str) -> Option<Vec<f32>> {
    let v: Option<Vec<f32>> = line
        .split(|c: char| c == ',' || c == ';' || c == '\t' || c.is_whitespace())
        .filter(|v| !v.is_empty())
        .map(|v| if v.eq_ignore_ascii_case("nan") || v == "?" { Some(f32::NAN) } else { v.parse::<f32>().ok() })
        .collect();
    v.filter(|v| !v.is_empty())
}

/// Rows of `width` numbers from a CSV file or typed text (a header line is skipped).
/// A header that names the network's columns picks them out of a wider table.
fn read_rows(net: &Network, input: &str, width: usize) -> Vec<Vec<f32>> {
    let text = input.trim();
    let path = std::path::Path::new(text);
    let body = if !text.is_empty() && path.is_file() {
        // Tabular inputs are small; refuse anything huge rather than stall a frame.
        match std::fs::metadata(path) {
            Ok(m) if m.len() <= 16 << 20 => std::fs::read_to_string(path).unwrap_or_default(),
            _ => String::new(),
        }
    } else {
        text.to_string()
    };
    if body.contains('\n') && net.feature_names.len() == width {
        if let Ok(t) = crate::catalog::runners::table_rows(net, &body) {
            if t.rows.first().is_some_and(|r| r.len() == width) {
                return t.rows;
            }
        }
    }
    let mut rows = Vec::new();
    for line in body.lines().take(100_000) {
        let Some(v) = numbers_in(line) else { continue };
        if v.len() == width {
            rows.push(v);
        } else if width > 0 && v.len() > width && v.len() % width == 0 && rows.is_empty() {
            rows.extend(v.chunks(width).map(<[f32]>::to_vec));
        }
    }
    rows
}

fn fmt_value(v: f32) -> String {
    if v.is_nan() {
        "NaN".into()
    } else if v != 0.0 && (v.abs() >= 1e5 || v.abs() < 1e-3) {
        format!("{v:.3e}")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// What the Equations style needs of one evaluated row.
pub(super) struct MlView {
    pub kind: Kind,
    pub names: Vec<String>,
    pub fed: Vec<f32>,
    pub paths: Vec<Vec<usize>>,
    pub contrib: Vec<Vec<f32>>,
    pub class_names: Vec<String>,
    pub outputs: Vec<(String, Vec<f32>)>,
}

impl MlState {
    /// Is the model several calculations in a row, with none of the simple pictures?
    pub(super) fn many_steps(&self) -> bool {
        matches!(self.kind, Some(Kind::Steps | Kind::Svm))
    }
    /// The network's input with this row's values.
    pub(super) fn feed(&self, net: &Network) -> Option<(String, Tensor)> {
        (self.features > 0).then(|| (net.inputs.first().map(|p| p.name.clone()).unwrap_or_default(), Tensor::new(vec![1, self.features], self.values.clone())))
    }
    /// (classes, row, a fingerprint of the values the model reads).
    pub(super) fn now(&self) -> (usize, usize, u64) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.fed.iter().chain(&self.values).for_each(|v| v.to_bits().hash(&mut h));
        let classes = match &self.kind {
            Some(Kind::Trees { classes, .. } | Kind::Linear { classes, .. }) => *classes,
            _ => 1,
        };
        (classes, self.row, h.finish())
    }

    pub(super) fn view(&self, net: &Network) -> MlView {
        let classes = match &self.kind {
            Some(Kind::Trees { classes, .. } | Kind::Linear { classes, .. }) => *classes,
            _ => 1,
        };
        MlView { kind: self.kind.clone().unwrap_or(Kind::Svm), names: self.names.clone(), fed: self.fed.clone(), paths: self.paths.clone(), contrib: self.contrib.clone(), class_names: (0..classes).map(|k| LiveNet::label(net, k)).collect(), outputs: self.outputs.clone() }
    }

    /// Read the model's structure once per network.
    fn prepare(&mut self, net: &Network) {
        let key = net as *const Network as usize;
        if self.key == key && self.kind.is_some() {
            return;
        }
        *self = MlState { key, ..Default::default() };
        self.features = net.inputs.first().and_then(|p| p.dims.last().copied().flatten()).unwrap_or(0);
        self.usual = net.weights.get("input.mean").filter(|t| t.data.len() == self.features).map(|t| t.data.iter().map(|v| (v * 10.0).round() / 10.0).collect()).unwrap_or_default();
        let Some(ni) = ml_node(net) else {
            self.names = self.feature_names(net);
            self.kind = Some(Kind::Steps);
            self.ranges = vec![(0.0, 1.0); self.features];
            return;
        };
        let node = &net.nodes[ni];
        self.node = ni;
        let kind = match node.op.as_str() {
            "TreeEnsembleClassifier" | "TreeEnsembleRegressor" => {
                let reg = node.op == "TreeEnsembleRegressor";
                match mlops::trees(node, if reg { "target" } else { "class" }) {
                    Ok(trees) => {
                        let classes = if reg {
                            node.int("n_targets", 1).max(1) as usize
                        } else {
                            node.ints("classlabels_int64s").map(|v| v.len()).or_else(|| node.strs("classlabels_strings").map(|v| v.len())).unwrap_or(2).max(1)
                        };
                        let fmax = trees.iter().flat_map(|t| t.feature.iter().zip(&t.mode).filter(|(_, m)| **m != Mode::Leaf).map(|(f, _)| *f + 1)).max().unwrap_or(0);
                        self.features = self.features.max(fmax);
                        Kind::Trees { trees, classes, regression: reg }
                    }
                    Err(e) => {
                        self.error = Some(e.0);
                        return;
                    }
                }
            }
            "LinearClassifier" | "LinearRegressor" => {
                let coef = node.floats("coefficients").unwrap_or_default();
                let intercept = node.floats("intercepts").unwrap_or_default();
                let classes = if node.op == "LinearRegressor" { node.int("targets", 1).max(1) as usize } else { intercept.len().max(1) };
                Kind::Linear { coef, intercept, classes }
            }
            _ => Kind::Svm,
        };
        self.names = self.feature_names(net);
        self.kind = Some(kind);
        self.ranges = vec![(0.0, 1.0); self.features];
    }

    fn feature_names(&self, net: &Network) -> Vec<String> {
        (0..self.features).map(|i| net.feature_names.get(i).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| format!("f{i}"))).collect()
    }

    /// A number for an answer (one output), not a class, a group or an outlier flag.
    fn regression(&self, net: &Network) -> bool {
        match &self.kind {
            Some(Kind::Steps) => net.outputs.len() == 1,
            Some(Kind::Trees { regression, .. }) => *regression && net.outputs.len() == 1,
            _ => matches!(net.nodes[self.node].op.as_str(), "LinearRegressor" | "SVMRegressor"),
        }
    }

    pub(super) fn items(&self) -> usize {
        match &self.kind {
            Some(Kind::Steps) => self.steps.len(),
            Some(Kind::Trees { trees, .. }) => trees.len(),
            Some(Kind::Linear { .. }) | Some(Kind::Svm) => self.features.min(16),
            None => 0,
        }
    }

    pub(super) fn unit(&self) -> String {
        match &self.kind {
            Some(Kind::Trees { .. }) => tr("tree"),
            Some(Kind::Steps) => tr("step"),
            _ => tr("feature"),
        }
    }

    /// Take the rows from the input (file or typed) and the row from the workspace.
    fn sync_rows(&mut self, net: &Network, input: &str, ws: &mut crate::workspace::Workspace) {
        if self.source != input || self.rows.is_empty() && self.values.is_empty() {
            self.source = input.to_string();
            self.rows = read_rows(net, input, self.features);
            self.row = ws.row.unwrap_or(0).min(self.rows.len().saturating_sub(1));
            self.load_row();
        } else if let Some(r) = ws.row.filter(|&r| r != self.row && r < self.rows.len()) {
            self.row = r;
            self.load_row();
        }
        // The ranges for the boundary: the rows' spread, padded, else around the value.
        let mut ranges = Vec::with_capacity(self.features);
        for f in 0..self.features {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for r in self.rows.iter().take(20_000) {
                if let Some(&v) = r.get(f).filter(|v| v.is_finite()) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            if let Some(Kind::Trees { trees, .. }) = &self.kind {
                for t in trees.iter().take(2000) {
                    for (k, &tf) in t.feature.iter().enumerate() {
                        if tf == f && t.mode[k] != Mode::Leaf && t.value[k].is_finite() {
                            lo = lo.min(t.value[k]);
                            hi = hi.max(t.value[k]);
                        }
                    }
                }
            }
            let v = self.values.get(f).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
            lo = lo.min(v);
            hi = hi.max(v);
            if !lo.is_finite() || !hi.is_finite() || hi - lo < 1e-6 {
                lo = v - v.abs().max(1.0);
                hi = v + v.abs().max(1.0);
            }
            let pad = (hi - lo) * 0.06;
            ranges.push((lo - pad, hi + pad));
        }
        self.ranges = ranges;
    }

    fn load_row(&mut self) {
        self.values = self.rows.get(self.row).cloned().unwrap_or_else(|| self.usual.clone());
        self.values.resize(self.features, 0.0);
        self.cells = self.values.iter().map(|&v| fmt_value(v)).collect();
    }

    /// Run the network on the row (and the boundary grid) when something changed.
    fn evaluate(&mut self, net: &Network) {
        let bits: Vec<u32> = self.values.iter().map(|v| v.to_bits()).collect();
        let want = (bits, self.pick.0, self.pick.1);
        if self.evaluated.as_ref() == Some(&want) || self.features == 0 {
            return;
        }
        self.evaluated = Some(want);
        self.error = None;
        let input = net.inputs.first().map(|p| p.name.clone()).unwrap_or_default();
        let whole = matches!(self.kind, Some(Kind::Steps));
        let ml_in = if whole { String::new() } else { net.nodes[self.node].inputs.first().cloned().unwrap_or_default() };
        let mut steps = Vec::new();
        let mut fed: Option<Vec<f32>> = None;
        let row = Tensor::new(vec![1, self.features], self.values.clone());
        let res = net.run(vec![(input.clone(), row)], &mut |s| {
            if s.node.outputs.first() == Some(&ml_in) {
                fed = Some(s.output.data.clone());
            }
            if whole && !plumbing(&s.node.op) && steps.len() < 5000 {
                let name = s.node.outputs.first().map(|n| plain_name(n)).unwrap_or_default();
                steps.push((name, s.node.op.clone(), s.output.data.iter().take(8).copied().collect(), s.output.data.len()));
            }
            Flow::Continue
        });
        match res {
            Ok(out) => {
                self.outputs = net.outputs.iter().filter_map(|o| out.get(&o.name).map(|t| (o.name.clone(), t.data.clone()))).collect();
            }
            Err(e) => {
                self.error = Some(e.0);
                self.outputs.clear();
                return;
            }
        }
        self.steps = steps;
        self.fed = fed.unwrap_or_else(|| self.values.clone());
        // Paths, contributions and importance.
        if let Some(Kind::Trees { trees, classes, .. }) = &self.kind {
            self.paths = trees.iter().map(|t| t.path(&self.fed)).collect();
            self.contrib = trees
                .iter()
                .zip(&self.paths)
                .map(|(t, p)| {
                    let mut v = vec![0.0; *classes];
                    if let Some(&leaf) = p.last() {
                        for &(k, w) in t.leaf.get(leaf).map_or(&[][..], |l| &l[..]) {
                            if let Some(s) = v.get_mut(k) {
                                *s += w;
                            }
                        }
                    }
                    v
                })
                .collect();
            let mut splits = vec![0usize; self.features];
            let mut used = vec![0usize; self.features];
            for (t, p) in trees.iter().zip(&self.paths) {
                for (k, &f) in t.feature.iter().enumerate() {
                    if t.mode[k] != Mode::Leaf {
                        if let Some(s) = splits.get_mut(f) {
                            *s += 1;
                        }
                    }
                }
                for &k in p.iter().filter(|&&k| t.mode.get(k).is_some_and(|m| *m != Mode::Leaf)) {
                    if let Some(u) = used.get_mut(t.feature[k]) {
                        *u += 1;
                    }
                }
            }
            self.splits = splits;
            self.used = used;
        }
        if !self.picked_by_hand {
            self.pick = self.default_pick();
            if let Some(e) = self.evaluated.as_mut() {
                e.1 = self.pick.0;
                e.2 = self.pick.1;
            }
        }
        self.boundary(net, &input);
    }

    /// The two features that matter most: most splits (trees), largest |weight × spread| (linear).
    fn default_pick(&self) -> (usize, usize) {
        let score: Vec<f32> = match &self.kind {
            Some(Kind::Trees { .. }) => self.splits.iter().map(|&s| s as f32).collect(),
            Some(Kind::Linear { coef, .. }) => (0..self.features).map(|f| coef.iter().skip(f).step_by(self.features.max(1)).map(|w| w.abs()).sum::<f32>() * (self.ranges[f].1 - self.ranges[f].0)).collect(),
            _ => self.ranges.iter().map(|r| r.1 - r.0).collect(),
        };
        let mut order: Vec<usize> = (0..self.features).collect();
        order.sort_by(|a, b| score[*b].total_cmp(&score[*a]));
        (order.first().copied().unwrap_or(0), order.get(1).copied().unwrap_or(0))
    }

    /// Colour the G × G slice through the two chosen features, the others fixed at the row.
    fn boundary(&mut self, net: &Network, input: &str) {
        let (fx, fy) = self.pick;
        if self.features == 0 || fx >= self.features || fy >= self.features {
            self.boundary.clear();
            return;
        }
        let (x0, x1) = self.ranges[fx];
        let (y0, y1) = self.ranges[fy];
        let mut data = Vec::with_capacity(G * G * self.features);
        for j in 0..G {
            for i in 0..G {
                let mut r = self.values.clone();
                r[fx] = x0 + (x1 - x0) * (i as f32 + 0.5) / G as f32;
                r[fy] = y1 - (y1 - y0) * (j as f32 + 0.5) / G as f32;
                data.extend(r);
            }
        }
        let out = match net.run(vec![(input.to_string(), Tensor::new(vec![G * G, self.features], data))], &mut |_| Flow::Continue) {
            Ok(o) => o,
            Err(e) => {
                self.boundary.clear();
                self.boundary_note = e.0;
                return;
            }
        };
        let first = net.outputs.first().and_then(|o| out.get(&o.name));
        let scores = net.outputs.get(1).and_then(|o| out.get(&o.name)).filter(|t| t.data.len() >= G * G * 2);
        let regression = self.regression(net);
        self.boundary = if regression {
            let v: Vec<f32> = first.map(|t| t.data.clone()).unwrap_or_default();
            let lo = v.iter().copied().filter(|x| x.is_finite()).fold(f32::INFINITY, f32::min);
            let hi = v.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            self.boundary_note = format!("{} … {}", fmt_value(lo), fmt_value(hi));
            v.iter().map(|&x| { let t = if hi > lo { (x - lo) / (hi - lo) } else { 0.5 }; c(BLUE).mix(c(ORANGE), t.clamp(0.0, 1.0)) }).map(pixel_of).collect()
        } else {
            // Class from the label output; shade by the winning score when there is one.
            let labels: Vec<f32> = first.map(|t| t.data.clone()).unwrap_or_default();
            let mut distinct: Vec<f32> = labels.iter().copied().filter(|v| v.is_finite()).collect();
            distinct.sort_by(f32::total_cmp);
            distinct.dedup();
            let width = scores.map_or(1, |s| s.data.len() / (G * G));
            self.boundary_note = String::new();
            labels
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    let ci = distinct.iter().position(|d| d == l).unwrap_or(0);
                    let base = c(CLASS_COLORS[ci % CLASS_COLORS.len()]);
                    let conf = scores.map_or(1.0, |s| {
                        let row = &s.data[k * width..((k + 1) * width).min(s.data.len())];
                        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if row.iter().all(|v| (0.0..=1.0).contains(v)) { m } else { 1.0 }
                    });
                    c(BG).mix(base, 0.35 + 0.5 * conf.clamp(0.0, 1.0))
                })
                .map(pixel_of)
                .collect()
        };
    }
}

fn pixel_of(col: Color) -> u32 {
    pixel(col)
}

impl LiveNet {
    /// The classical-model stage: row editor on top, then the style's panels.
    pub(super) fn classical(&mut self, ui: &mut Ui, ctx: &mut Ctx, net: &std::sync::Arc<Network>, body: Rect) {
        self.ml.prepare(net);
        if self.ml.gain.is_none() {
            let g: Vec<f32> = ctx.model.as_ref().map(|m| m.source.extras()).and_then(|e| e.get("feature_gain").and_then(|g| g.as_array()).map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect())).unwrap_or_default();
            self.ml.gain = Some(g);
        }
        self.ml.sync_rows(net, &self.input.clone(), &mut ctx.ws);
        self.ml.evaluate(net);
        if !self.ml.replayed && std::env::var_os("MODELDIVE_AUTOSTART").is_some() {
            // Snapshots show the finished replay.
            self.ml.replayed = true;
            self.cursor = self.ml.items() as f32;
            self.playing = false;
        }
        if let Some(e) = self.ml.error.clone() {
            ui.paragraph(body.pad(0.0, 10.0, 0.0, 0.0), &e, 12.0, Font::Mono, c(PINK));
            return;
        }
        let (editor, rest) = body.take_top(if self.ml.features > 16 { 92.0 } else { 62.0 });
        self.row_editor(ui, ctx, editor);
        let rest = rest.pad(0.0, 8.0, 0.0, 0.0);
        let (bar, rest) = rest.take_top(32.0);
        if ctx.eq.switch(ui, bar.pad(0.0, 0.0, 0.0, 4.0), &mut ctx.settings) && self.ml.kind.is_some() {
            return self.classical_equations(ui, ctx, net, rest);
        }
        match &self.ml.kind {
            Some(Kind::Trees { .. }) => self.trees_style(ui, net, rest),
            Some(Kind::Steps) => self.steps_style(ui, net, rest),
            Some(_) => self.linear_style(ui, net, rest),
            None => {}
        }
    }

    /// The row as editable cells, with the row stepper for multi-row inputs.
    fn row_editor(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let inner = panel(ui, r, &tr("INPUT ROW"));
        let rows = self.ml.rows.len();
        // Row stepper on the panel's title line.
        if rows > 1 {
            let title = Rect::new(r.right() - 190.0, r.y + 2.0, 182.0, 20.0);
            let (prev, rest) = title.take_left(24.0);
            let (next, label) = rest.take_right(24.0);
            let mut moved = None;
            if ui.button(prev, "‹", ButtonKind::Normal) {
                moved = Some(self.ml.row.saturating_sub(1));
            }
            if ui.button(next, "›", ButtonKind::Normal) {
                moved = Some((self.ml.row + 1).min(rows - 1));
            }
            ui.label_center(label, &trf("row {} of {}", &[&(self.ml.row + 1), &rows]), 10.0, Font::Mono, c(INK));
            if let Some(k) = moved {
                self.ml.row = k;
                self.ml.load_row();
                ctx.ws.row = Some(k);
            }
        } else {
            let note = if self.input.trim().is_empty() { tr("type values in the cells, or give a CSV file above") } else { tr("one row") };
            ui.label_right(Rect::new(r.x, r.y + 4.0, r.w - 10.0, 16.0), &note, 9.5, Font::Mono, c(MUTED));
        }
        let n = self.ml.features.min(MAX_CELLS);
        if n == 0 {
            return;
        }
        let per_line = if n > 16 { n.div_ceil(2) } else { n };
        let cw = (inner.w / per_line as f32).max(30.0);
        let lines = n.div_ceil(per_line);
        let lh = inner.h / lines.max(1) as f32;
        let mut changed = false;
        for f in 0..n {
            let (line, col) = (f / per_line, f % per_line);
            let cell = Rect::new(inner.x + col as f32 * cw, inner.y + line as f32 * lh, cw - 3.0, lh - 2.0);
            let (name, field) = cell.take_top(11.0);
            let mark_used = self.ml.used.get(f).copied().unwrap_or(0) > 0 || (f == self.ml.pick.0 || f == self.ml.pick.1);
            ui.label(name, &self.ml.names[f], 8.5, Font::Mono, c(if mark_used { TEAL } else { MUTED }));
            if let Some(text) = self.ml.cells.get_mut(f) {
                if ui.text_field(id(&format!("ml-cell-{f}")), field, text, "0") {
                    if let Some(v) = numbers_in(text).and_then(|v| v.first().copied()).or(text.trim().is_empty().then_some(0.0)) {
                        self.ml.values[f] = v;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            if let Some(r) = self.ml.rows.get_mut(self.ml.row) {
                r.clone_from(&self.ml.values);
            }
        }
    }

    fn trees_style(&mut self, ui: &mut Ui, net: &Network, r: Rect) {
        let Some(Kind::Trees { trees, classes, regression }) = &self.ml.kind else { return };
        let (classes, regression) = (*classes, *regression);
        let total = trees.len();
        let k = (self.cursor.ceil() as usize).clamp(1, total.max(1)) - 1;
        let (left, right) = r.take_left(r.w * 0.6);
        let (strip_r, tree_r) = left.take_bottom(left.h * 0.36);
        let tree_r = tree_r.pad(0.0, 0.0, 8.0, 8.0);
        let strip_r = strip_r.pad(0.0, 0.0, 8.0, 0.0);
        // The current tree and this row's path through it.
        let inner = panel(ui, tree_r, &trf("TREE {} OF {} — THE PATH THIS ROW TAKES", &[&(k + 1), &total]));
        if let Some(t) = trees.get(k) {
            let path = self.ml.paths.get(k).cloned().unwrap_or_default();
            draw_tree(ui, t, &path, &self.ml.names, inner);
        }
        // Each tree's contribution (the predicted class, or target 0) and the running total.
        let shown_class = self.predicted_class(classes);
        let title = if regression || classes <= 1 { tr("EACH TREE'S CONTRIBUTION · RUNNING TOTAL") } else { trf("EACH TREE'S VOTE FOR CLASS {} · RUNNING TOTAL", &[&shown_class]) };
        let inner = panel(ui, strip_r, &title);
        let vals: Vec<f32> = self.ml.contrib.iter().map(|v| v.get(shown_class).copied().unwrap_or(0.0)).collect();
        draw_contributions(ui, &vals, self.cursor, k, inner);
        // Right column: prediction, importance, boundary.
        let (out_r, rest) = right.take_top(right.h * 0.26);
        let (imp_r, bnd_r) = rest.take_top(rest.h * 0.42);
        self.prediction_panel(ui, net, out_r.pad(0.0, 0.0, 0.0, 8.0));
        let gain = self.ml.gain.clone().filter(|g| g.iter().any(|&v| v > 0.0));
        let title = if gain.is_some() { tr("FEATURE IMPORTANCE · GAIN · SPLITS (THIS ROW'S PATH)") } else { tr("FEATURE IMPORTANCE · SPLITS (THIS ROW'S PATH)") };
        let inner = panel(ui, imp_r.pad(0.0, 0.0, 0.0, 8.0), &title);
        let splits = self.ml.splits.clone();
        let used = self.ml.used.clone();
        let metric: Vec<f32> = gain.unwrap_or_else(|| splits.iter().map(|&v| v as f32).collect());
        importance_bars(ui, &self.ml.names, &metric, &splits, &used, inner);
        self.boundary_panel(ui, bnd_r);
    }

    /// Every calculation in order with this row's own numbers, up to the answer.
    fn steps_style(&mut self, ui: &mut Ui, net: &Network, r: Rect) {
        let (left, right) = r.take_left(r.w * 0.6);
        let inner = panel(ui, left.pad(0.0, 0.0, 8.0, 0.0), &tr("EVERY STEP TO THE ANSWER, WITH THIS ROW'S NUMBERS"));
        let total = self.ml.steps.len();
        let shown = (self.cursor.ceil() as usize).min(total);
        let rh = 30.0;
        let fit = ((inner.h / rh) as usize).max(1);
        // Keep the current step in view, with the next ones below it.
        let from = shown.saturating_sub(fit.div_ceil(2)).min(total.saturating_sub(fit));
        for (row, (name, op, v, n)) in self.ml.steps.iter().enumerate().skip(from).take(fit) {
            let y = inner.y + (row - from) as f32 * rh;
            let (lit, now) = (row < shown, row + 1 == shown);
            if now {
                ui.canvas.fill_rect(Rect::new(inner.x - 4.0, y, inner.w + 8.0, rh - 2.0), c(TEAL).with_alpha(0.16));
            }
            let ink = c(if lit { INK } else { MUTED });
            ui.label(Rect::new(inner.x, y, 30.0, rh - 2.0), &(row + 1).to_string(), 9.0, Font::Mono, c(MUTED));
            ui.label(Rect::new(inner.x + 32.0, y, inner.w * 0.32, 15.0), name, 11.0, Font::Bold, ink);
            ui.label(Rect::new(inner.x + 32.0, y + 14.0, inner.w * 0.32, 12.0), op, 8.5, Font::Mono, c(MUTED));
            let x = inner.x + 40.0 + inner.w * 0.32;
            let text = if lit { v.iter().map(|&v| fmt_value(v)).collect::<Vec<_>>().join("   ") + if *n > v.len() { "   …" } else { "" } } else { "·".into() };
            ui.label(Rect::new(x, y, (inner.right() - x - 58.0).max(0.0), rh - 2.0), &text, 10.0, Font::Mono, c(if now { GOLD } else if lit { INK } else { MUTED }));
            ui.label(Rect::new(inner.right() - 54.0, y, 54.0, rh - 2.0), &format!("× {n}"), 9.0, Font::Mono, c(MUTED));
        }
        let (out_r, bnd_r) = right.take_top(right.h * 0.34);
        self.prediction_panel(ui, net, out_r.pad(0.0, 0.0, 0.0, 8.0));
        self.boundary_panel(ui, bnd_r);
    }

    fn linear_style(&mut self, ui: &mut Ui, net: &Network, r: Rect) {
        let (left, right) = r.take_left(r.w * 0.6);
        let left = left.pad(0.0, 0.0, 8.0, 0.0);
        let f = self.ml.features;
        let (bars, intercept, title) = match &self.ml.kind {
            Some(Kind::Linear { coef, intercept, classes }) => {
                let cls = self.predicted_class(*classes).min(classes.saturating_sub(1));
                let w: Vec<f32> = (0..f).map(|i| coef.get(cls * f + i).copied().unwrap_or(0.0)).collect();
                let contrib: Vec<(usize, f32, f32, f32)> = (0..f).map(|i| { let x = self.ml.fed.get(i).copied().unwrap_or(0.0); (i, w[i], x, w[i] * x) }).collect();
                let t = if *classes > 1 { trf("WEIGHT × FEATURE FOR CLASS {} · RUNNING SCORE", &[&cls]) } else { tr("WEIGHT × FEATURE · RUNNING SCORE") };
                (contrib, intercept.get(cls).copied().unwrap_or(0.0), t)
            }
            _ => {
                let contrib: Vec<(usize, f32, f32, f32)> = (0..f).map(|i| { let x = self.ml.fed.get(i).copied().unwrap_or(0.0); (i, f32::NAN, x, x) }).collect();
                (contrib, 0.0, tr("FEATURES AS THE KERNEL SEES THEM (AFTER SCALING)"))
            }
        };
        let inner = panel(ui, left, &title);
        let mut order: Vec<usize> = (0..bars.len()).collect();
        order.sort_by(|a, b| bars[*b].3.abs().total_cmp(&bars[*a].3.abs()));
        order.truncate(16);
        let shown = (self.cursor.ceil() as usize).min(order.len());
        let maxv = order.iter().map(|&i| bars[i].3.abs()).fold(1e-9f32, f32::max);
        let rh = ((inner.h - 22.0) / order.len().max(1) as f32).min(24.0);
        let mid = inner.x + 130.0 + (inner.w - 200.0) / 2.0;
        let half = (inner.w - 200.0) / 2.0;
        let mut running = intercept;
        for (row, &i) in order.iter().enumerate() {
            let (fi, w, x, v) = bars[i];
            let y = inner.y + row as f32 * rh;
            let lit = row < shown;
            if lit {
                running += v;
            }
            let label = if w.is_nan() { format!("{} = {}", self.ml.names[fi], fmt_value(x)) } else { format!("{} {} × {}", self.ml.names[fi], fmt_value(w), fmt_value(x)) };
            ui.label(Rect::new(inner.x, y, 128.0, rh.min(16.0)), &label, 9.0, Font::Mono, c(if lit { INK } else { MUTED }));
            let len = v.abs() / maxv * half;
            let bar = if v >= 0.0 { Rect::new(mid, y + 2.0, len, (rh - 4.0).max(2.0)) } else { Rect::new(mid - len, y + 2.0, len, (rh - 4.0).max(2.0)) };
            ui.canvas.fill_rect(bar, c(if v >= 0.0 { TEAL } else { PINK }).with_alpha(if lit { 0.95 } else { 0.25 }));
            ui.label(Rect::new(inner.right() - 66.0, y, 66.0, rh.min(16.0)), &fmt_value(v), 9.0, Font::Mono, c(MUTED));
        }
        ui.canvas.fill_rect(Rect::new(mid, inner.y, 1.0, rh * order.len() as f32), white(0.2));
        let foot = if bars.first().is_some_and(|b| !b.1.is_nan()) { trf("intercept {} · score so far {}", &[&fmt_value(intercept), &fmt_value(running)]) } else { String::new() };
        ui.label(Rect::new(inner.x, inner.bottom() - 16.0, inner.w, 16.0), &foot, 10.0, Font::Mono, c(GOLD));
        let (out_r, bnd_r) = right.take_top(right.h * 0.34);
        self.prediction_panel(ui, net, out_r.pad(0.0, 0.0, 0.0, 8.0));
        self.boundary_panel(ui, bnd_r);
    }

    /// The class index the model predicts for this row (0 for regressors).
    fn predicted_class(&self, classes: usize) -> usize {
        if classes <= 1 {
            return 0;
        }
        // The score output's argmax (the label output may hold label values, not indices).
        if let Some((_, s)) = self.ml.outputs.get(1).filter(|(_, s)| s.len() == classes) {
            return s.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        }
        self.ml.outputs.first().and_then(|(_, v)| v.first()).map_or(0, |&v| (v.max(0.0) as usize).min(classes - 1))
    }

    fn prediction_panel(&mut self, ui: &mut Ui, net: &Network, r: Rect) {
        let inner = panel(ui, r, &tr("PREDICTION"));
        let Some((_, first)) = self.ml.outputs.first() else { return };
        let label = first.first().copied().unwrap_or(f32::NAN);
        let regression = self.ml.regression(net);
        let head = if regression { fmt_value(label) } else { net.labels.get(label.max(0.0) as usize).cloned().unwrap_or_else(|| trf("class {}", &[&fmt_value(label)])) };
        ui.label(Rect::new(inner.x, inner.y, inner.w, 22.0), &head, 18.0, Font::Bold, c(INK));
        if let Some((_, scores)) = self.ml.outputs.get(1) {
            let n = scores.len().min(8);
            let area = inner.pad(0.0, 26.0, 0.0, 0.0);
            let rh = (area.h / n.max(1) as f32).min(16.0);
            let probs = scores.iter().all(|v| (0.0..=1.0).contains(v));
            let maxv = scores.iter().map(|v| v.abs()).fold(1e-9f32, f32::max);
            for (k, &v) in scores.iter().take(n).enumerate() {
                let y = area.y + k as f32 * rh;
                let name = net.labels.get(k).cloned().unwrap_or_else(|| format!("#{k}"));
                ui.label(Rect::new(area.x, y, 58.0, rh), &name, 9.0, Font::Mono, c(MUTED));
                let w = (area.w - 120.0).max(0.0) * if probs { v } else { v.abs() / maxv };
                ui.canvas.fill_rect(Rect::new(area.x + 60.0, y + 2.0, w.max(0.0), (rh - 4.0).max(2.0)), c(CLASS_COLORS[k % CLASS_COLORS.len()]));
                ui.label(Rect::new(area.right() - 56.0, y, 56.0, rh), &fmt_value(v), 9.0, Font::Mono, c(INK));
            }
        }
    }

    fn boundary_panel(&mut self, ui: &mut Ui, r: Rect) {
        let inner = panel(ui, r, &tr("DECISION BOUNDARY · TWO FEATURES, THE REST FIXED AT THIS ROW"));
        if self.ml.features < 2 || self.ml.boundary.len() != G * G {
            ui.label_center(inner, &self.ml.boundary_note.clone(), 10.0, Font::Mono, c(MUTED));
            return;
        }
        let (pick_row, area) = inner.take_top(24.0);
        let names = self.ml.names.clone();
        let (a, b) = pick_row.take_left(pick_row.w / 2.0);
        let (fx, fy) = self.ml.pick;
        let mut changed = false;
        if let Some(k) = ui.dropdown(id("ml-fx"), a.pad(0.0, 0.0, 4.0, 2.0), &names, fx) {
            self.ml.pick.0 = k;
            changed = true;
        }
        if let Some(k) = ui.dropdown(id("ml-fy"), b.pad(4.0, 0.0, 0.0, 2.0), &names, fy) {
            self.ml.pick.1 = k;
            changed = true;
        }
        if changed {
            self.ml.picked_by_hand = true;
        }
        let plot = fit(area.pad(18.0, 4.0, 0.0, 14.0), 1, 1);
        ui.canvas.draw_image(&self.ml.boundary, G, G, plot, false);
        ui.canvas.stroke_round_rect(plot, 2.0, 1.0, white(0.15));
        let (x0, x1) = self.ml.ranges[fx];
        let (y0, y1) = self.ml.ranges[fy];
        let vx = self.ml.values.get(fx).copied().unwrap_or(0.0);
        let vy = self.ml.values.get(fy).copied().unwrap_or(0.0);
        let px = plot.x + (vx - x0) / (x1 - x0) * plot.w;
        let py = plot.y + (y1 - vy) / (y1 - y0) * plot.h;
        if px.is_finite() && py.is_finite() {
            ui.canvas.fill_circle(px.clamp(plot.x, plot.right()), py.clamp(plot.y, plot.bottom()), 5.0, c(INK));
            ui.canvas.stroke_circle(px.clamp(plot.x, plot.right()), py.clamp(plot.y, plot.bottom()), 7.0, 1.5, c(BG));
        }
        let short = |v: f32| if v.abs() >= 10.0 { format!("{v:.0}") } else { format!("{v:.1}") };
        ui.label_center(Rect::new(area.x, plot.bottom() + 1.0, area.w, 12.0), &format!("{} {} … {}", names[fx], short(x0), short(x1)), 8.5, Font::Mono, c(MUTED));
        ui.label(Rect::new(area.x, plot.y, (plot.x - area.x - 4.0).max(18.0), 12.0), &names[fy], 8.5, Font::Mono, c(MUTED));
        if !self.ml.boundary_note.is_empty() {
            ui.label_right(Rect::new(area.x, plot.bottom() + 1.0, area.w, 12.0), &self.ml.boundary_note.clone(), 8.5, Font::Mono, c(MUTED));
        }
        ui.tooltip(plot, trf("The model's answer as {} and {} change; every other feature stays at this row's value. The dot is the row.", &[&names[fx], &names[fy]]));
    }
}

/// Draw a tree top-down, at most DEPTH levels, with `path` highlighted.
fn draw_tree(ui: &mut Ui, t: &Tree, path: &[usize], names: &[String], r: Rect) {
    if t.mode.is_empty() {
        return;
    }
    // Lay out by in-order position over the shown levels.
    let mut pos: Vec<Option<(f32, usize)>> = vec![None; t.mode.len()];
    let mut order = 0usize;
    let mut stack: Vec<(usize, usize, bool)> = vec![(0, 0, false)];
    let mut guard = 0;
    while let Some((n, d, visited)) = stack.pop() {
        guard += 1;
        if guard > 20_000 || n >= t.mode.len() {
            break;
        }
        let leaf = t.mode[n] == Mode::Leaf || d >= DEPTH;
        if leaf {
            pos[n] = Some((order as f32, d));
            order += 1;
            continue;
        }
        if visited {
            pos[n] = Some((order as f32 - 0.5, d));
            stack.push((t.no[n], d + 1, false));
        } else {
            stack.push((n, d, true));
            stack.push((t.yes[n], d + 1, false));
        }
    }
    let cols = order.max(1) as f32;
    let depth = pos.iter().flatten().map(|p| p.1).max().unwrap_or(0) + 1;
    let xy = |p: (f32, usize)| (r.x + (p.0 + 0.5) / cols * r.w, r.y + 10.0 + p.1 as f32 * (r.h - 30.0) / depth.max(1) as f32);
    let on: std::collections::HashSet<usize> = path.iter().copied().collect();
    for n in 0..t.mode.len() {
        let Some(p) = pos[n] else { continue };
        if t.mode[n] == Mode::Leaf || p.1 >= DEPTH {
            continue;
        }
        let (x, y) = xy(p);
        for child in [t.yes[n], t.no[n]] {
            if let Some(Some(q)) = pos.get(child) {
                let (cx, cy) = xy(*q);
                let hot = on.contains(&n) && on.contains(&child);
                ui.canvas.line(x, y, cx, cy, if hot { 2.5 } else { 1.0 }, if hot { c(TEAL) } else { white(0.14) });
            }
        }
    }
    for n in 0..t.mode.len() {
        let Some(p) = pos[n] else { continue };
        let (x, y) = xy(p);
        let hot = on.contains(&n);
        let leaf = t.mode[n] == Mode::Leaf;
        let rad = if hot { 5.0 } else { 3.0 };
        let col = if leaf { c(GOLD) } else { c(BLUE) };
        ui.canvas.fill_circle(x, y, rad, if hot { col } else { col.with_alpha(0.4) });
        let text = if leaf {
            t.leaf.get(n).map(|l| l.iter().map(|(_, w)| fmt_value(*w)).collect::<Vec<_>>().join(" ")).unwrap_or_default()
        } else {
            let op = match t.mode[n] { Mode::Leq => "≤", Mode::Lt => "<", Mode::Gte => "≥", Mode::Gt => ">", Mode::Eq => "=", Mode::Neq => "≠", Mode::Leaf => "" };
            format!("{} {op} {}", names.get(t.feature[n]).map_or("?", String::as_str), fmt_value(t.value[n]))
        };
        let hit = Rect::new(x - 6.0, y - 6.0, 12.0, 12.0);
        if hot {
            let w = ui.text_width(&text, 9.0, Font::Mono) + 4.0;
            ui.label(Rect::new(x + 7.0, y - 7.0, w, 13.0), &text, 9.0, Font::Mono, c(INK));
        }
        if !leaf && p.1 + 1 >= DEPTH && (t.mode.get(t.yes[n]).is_some_and(|m| *m != Mode::Leaf)) {
            ui.label_center(Rect::new(x - 10.0, y + 4.0, 20.0, 10.0), "…", 9.0, Font::Mono, c(MUTED));
        }
        ui.tooltip(hit, text);
    }
}

/// One bar per tree (lit up to the cursor) and the running total as a line.
fn draw_contributions(ui: &mut Ui, vals: &[f32], cursor: f32, current: usize, r: Rect) {
    if vals.is_empty() {
        return;
    }
    let n = vals.len();
    let maxv = vals.iter().map(|v| v.abs()).fold(1e-9f32, f32::max);
    let mut total = 0.0f32;
    let mut cum = Vec::with_capacity(n);
    for v in vals {
        total += v;
        cum.push(total);
    }
    let cmax = cum.iter().map(|v| v.abs()).fold(1e-9f32, f32::max);
    let mid = r.y + r.h / 2.0;
    let bw = r.w / n as f32;
    for (i, &v) in vals.iter().enumerate() {
        let lit = (i as f32) < cursor;
        let h = v.abs() / maxv * (r.h / 2.0 - 4.0);
        let x = r.x + i as f32 * bw;
        let bar = if v >= 0.0 { Rect::new(x, mid - h, (bw - 1.0).max(1.0), h) } else { Rect::new(x, mid, (bw - 1.0).max(1.0), h) };
        let col = if i == current { c(GOLD) } else if v >= 0.0 { c(TEAL) } else { c(PINK) };
        ui.canvas.fill_rect(bar, col.with_alpha(if lit { 0.9 } else { 0.18 }));
    }
    ui.canvas.fill_rect(Rect::new(r.x, mid, r.w, 1.0), white(0.15));
    let shown = (cursor.ceil() as usize).min(n);
    let pts: Vec<(f32, f32)> = cum.iter().take(shown).enumerate().map(|(i, &v)| (r.x + (i as f32 + 0.5) * bw, mid - v / cmax * (r.h / 2.0 - 4.0))).collect();
    ui.canvas.polyline(&pts, 1.5, c(INK));
    let so_far = cum.get(shown.saturating_sub(1)).copied().unwrap_or(0.0);
    ui.label_right(Rect::new(r.x, r.bottom() - 12.0, r.w, 12.0), &trf("total {} after {} trees", &[&fmt_value(so_far), &shown]), 9.0, Font::Mono, c(GOLD));
}

/// Top features by `metric` (gain, else split count), with splits and this row's use.
fn importance_bars(ui: &mut Ui, names: &[String], metric: &[f32], splits: &[usize], used: &[usize], r: Rect) {
    let mut order: Vec<usize> = (0..metric.len()).filter(|&f| metric[f] > 0.0).collect();
    order.sort_by(|a, b| metric[*b].total_cmp(&metric[*a]));
    let rows = ((r.h / 13.0) as usize).clamp(1, 12);
    order.truncate(rows);
    let maxv = order.first().map_or(1.0, |&f| metric[f]).max(1e-12);
    let rh = r.h / rows as f32;
    // The name column grows with the longest shown name (mono 9 pt ≈ 5.5 pt a character), up to
    // 40% of the panel; longer names are cut with an ellipsis and shown whole on hover.
    const CHAR_W: f32 = 5.5;
    let longest = order.iter().map(|&f| names.get(f).map_or(1, |n| n.chars().count())).max().unwrap_or(1);
    let name_w = (longest as f32 * CHAR_W + 4.0).clamp(46.0, (r.w * 0.4).max(46.0));
    let fit = ((name_w - 4.0) / CHAR_W).max(3.0) as usize;
    for (k, &f) in order.iter().enumerate() {
        let y = r.y + k as f32 * rh;
        let full = names.get(f).map_or("?", String::as_str);
        let shown = if full.chars().count() > fit { format!("{}…", full.chars().take(fit.saturating_sub(1)).collect::<String>()) } else { full.to_string() };
        let cell = Rect::new(r.x, y, name_w, rh);
        ui.label(cell, &shown, 9.0, Font::Mono, c(INK));
        if shown != full {
            ui.tooltip(cell, full);
        }
        let w = (r.w - name_w - 102.0).max(0.0);
        let len = w * metric[f] / maxv;
        ui.canvas.fill_rect(Rect::new(r.x + name_w + 2.0, y + 2.0, len, (rh - 4.0).max(2.0)), c(BLUE).with_alpha(0.55));
        let (s, u) = (splits.get(f).copied().unwrap_or(0), used.get(f).copied().unwrap_or(0));
        if u > 0 && s > 0 {
            ui.canvas.fill_rect(Rect::new(r.x + name_w + 2.0, y + 2.0, len * u as f32 / s as f32, (rh - 4.0).max(2.0)), c(TEAL));
        }
        ui.label_right(Rect::new(r.x, y, r.w, rh), &format!("{} · {s} ({u})", fmt_value(metric[f])), 9.0, Font::Mono, c(MUTED));
    }
}
