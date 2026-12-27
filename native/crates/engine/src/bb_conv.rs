//! Convolutional backbones: ConvNeXt / ConvNeXt-V2 (transformers `convnext` / `convnextv2`, timm
//! `convnext_*` / `convnextv2_*`) and ResNet (transformers `resnet`, timm `resnet18…152`).
//!
//! Feature maps are pixel-major (`sd_nn::Map`), so LayerNorm over channels, the pointwise
//! layers and the classifier read cells as rows. ConvNeXt's 7 × 7 depthwise convolution runs on
//! the graph engine's direct grouped kernel (`graph::ops::conv`, one task per channel plane).
//! Dense convolutions (stems, 2 × 2 downsampling, ResNet's 1 × 1 / 3 × 3) are `sd_nn::Conv`;
//! batch norms are folded into the convolution before them at load.
//!
//! ConvNeXt block: `x += γ · fc2(GRN(gelu(fc1(LN(dwconv7(x))))))` (γ: layer scale, V1; GRN:
//! global response norm, V2 — `x + w·(x·N(x)) + b` with `N = ‖x‖₂ over the grid / channel mean`).
//! The head: mean over the grid → LayerNorm → classifier. ResNet: 7 × 7 stride-2 stem + 3 × 3
//! max pool, basic or bottleneck blocks, mean → classifier.

use modeldive_core::{bail, Json, Result, Source};

use crate::bb::{cell, has, int, ints, likeness, norms, Report};
use crate::graph::{Node, Tensor};
use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::sd_nn::{Conv, Map};

/// A depthwise convolution kept as graph tensors.
struct Depthwise {
    node: Node,
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Depthwise {
    fn load(s: &dyn Source, name: &str) -> Result<Depthwise> {
        let info = s.info(&format!("{name}.weight"))?;
        let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        let [c, 1, k, k2] = shape[..] else { bail!("{name}: {shape:?} is not a depthwise convolution") };
        if k != k2 {
            bail!("{name}: a {k} × {k2} kernel is not square");
        }
        let weight = Tensor::new(shape.clone(), crate::linear::vector(s, &format!("{name}.weight"))?);
        let bias = if has(s, &format!("{name}.bias")) { Some(Tensor::new(vec![c], crate::linear::vector(s, &format!("{name}.bias"))?)) } else { None };
        let p = (k / 2) as i64;
        let attrs = Json::parse(&format!("{{\"group\": {c}, \"pads\": [{p}, {p}, {p}, {p}], \"strides\": [1, 1]}}"))?;
        Ok(Depthwise { node: Node::new(name, "Conv", &[], &[], attrs), weight, bias })
    }

    fn forward(&self, x: &Map) -> Result<Map> {
        let t = Tensor::new(vec![1, x.c, x.h, x.w], x.to_planar());
        let y = crate::graph::ops::conv(&self.node, &t, &self.weight, self.bias.as_ref())?;
        let (h, w) = (y.shape[2], y.shape[3]);
        Ok(Map::from_planar(x.c, h, w, &y.data))
    }
}

/// A convolution with the batch norm after it folded in (`eps` 1e-5).
fn conv_bn(s: &dyn Source, conv: &str, bn: &str, stride: usize) -> Result<Conv> {
    let info = s.info(&format!("{conv}.weight"))?;
    let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    let [cout, cin, k, k2] = shape[..] else { bail!("{conv}: {shape:?} is not a 2-D convolution") };
    if k != k2 {
        bail!("{conv}: a {k} × {k2} kernel is not square");
    }
    let mut w = crate::linear::vector(s, &format!("{conv}.weight"))?;
    let gamma = crate::linear::vector(s, &format!("{bn}.weight"))?;
    let beta = crate::linear::vector(s, &format!("{bn}.bias"))?;
    let mean = crate::linear::vector(s, &format!("{bn}.running_mean"))?;
    let var = crate::linear::vector(s, &format!("{bn}.running_var"))?;
    let conv_bias = if has(s, &format!("{conv}.bias")) { Some(crate::linear::vector(s, &format!("{conv}.bias"))?) } else { None };
    let kk = cin * k * k;
    let mut bias = vec![0f32; cout];
    for o in 0..cout {
        let scale = gamma[o] / (var[o] + 1e-5).sqrt();
        w[o * kk..(o + 1) * kk].iter_mut().for_each(|v| *v *= scale);
        bias[o] = beta[o] + (conv_bias.as_ref().map_or(0.0, |b| b[o]) - mean[o]) * scale;
    }
    Ok(Conv { w: Linear::from_f32(cout, kk, w).with_bias(Some(bias)), cin, cout, k, stride, pad: [k / 2; 4] })
}

fn lin(s: &dyn Source, w: &str) -> Result<Linear> {
    Linear::load(s, &format!("{w}.weight"), Some(&format!("{w}.bias")))
}

fn ln(s: &dyn Source, w: &str, eps: f32) -> Result<Norm> {
    crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), eps)
}

fn relu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x = x.max(0.0));
}

enum Stem {
    /// ConvNeXt: a `patch × patch` stride-`patch` convolution, LayerNorm over channels.
    Patch { conv: Conv, norm: Norm },
    /// ResNet: convolution (+ folded batch norm), ReLU, 3 × 3 stride-2 max pool.
    Res { conv: Conv },
}

enum Unit {
    /// ConvNeXt downsampling between stages: LayerNorm, 2 × 2 stride-2 convolution.
    Down { norm: Norm, conv: Conv },
    Next { dw: Depthwise, norm: Norm, fc1: Linear, fc2: Linear, grn: Option<(Vec<f32>, Vec<f32>)>, gamma: Option<Vec<f32>> },
    /// ResNet: convolutions (ReLU after all but the last), shortcut, ReLU after the sum.
    Res { convs: Vec<Conv>, shortcut: Option<Conv> },
}

pub struct ConvNet {
    stem: Stem,
    units: Vec<Unit>,
    /// On the pooled vector (ConvNeXt).
    final_norm: Option<Norm>,
    head: Option<Linear>,
    act: Activation,
    pub grn: bool,
    pub depths: Vec<usize>,
    pub widths: Vec<usize>,
    pub stem_width: usize,
}

fn max_pool3(x: &Map) -> Map {
    let (oh, ow) = ((x.h + 2 - 3) / 2 + 1, (x.w + 2 - 3) / 2 + 1);
    let c = x.c;
    let mut out = Map { c, h: oh, w: ow, data: vec![f32::NEG_INFINITY; oh * ow * c] };
    for y in 0..oh {
        for xx in 0..ow {
            let dst = &mut out.data[(y * ow + xx) * c..(y * ow + xx + 1) * c];
            for ky in 0..3 {
                let iy = (y * 2 + ky) as isize - 1;
                if iy < 0 || iy >= x.h as isize {
                    continue;
                }
                for kx in 0..3 {
                    let ix = (xx * 2 + kx) as isize - 1;
                    if ix < 0 || ix >= x.w as isize {
                        continue;
                    }
                    let src = &x.data[(iy as usize * x.w + ix as usize) * c..][..c];
                    for (d, v) in dst.iter_mut().zip(src) {
                        *d = d.max(*v);
                    }
                }
            }
        }
    }
    out
}

/// Global response norm over a `p × c` block (cells × channels).
fn grn(x: &mut [f32], c: usize, w: &[f32], b: &[f32]) {
    let mut g = vec![0f32; c];
    for row in x.chunks(c) {
        for (a, v) in g.iter_mut().zip(row) {
            *a += v * v;
        }
    }
    g.iter_mut().for_each(|v| *v = v.sqrt());
    let mean = g.iter().sum::<f32>() / c.max(1) as f32;
    let nx: Vec<f32> = g.iter().map(|v| v / (mean + 1e-6)).collect();
    for row in x.chunks_mut(c) {
        for i in 0..c {
            row[i] += w[i] * (row[i] * nx[i]) + b[i];
        }
    }
}

impl ConvNet {
    pub fn classes(&self) -> usize {
        self.head.as_ref().map_or(0, |h| h.rows)
    }

    fn next_block(s: &dyn Source, dw: &str, norm: &str, fc1: &str, fc2: &str, grn_w: &str, grn_b: &str, gamma: &str) -> Result<Unit> {
        let grn = if has(s, grn_w) { Some((crate::linear::vector(s, grn_w)?, crate::linear::vector(s, grn_b)?)) } else { None };
        let gamma = if has(s, gamma) { Some(crate::linear::vector(s, gamma)?) } else { None };
        Ok(Unit::Next { dw: Depthwise::load(s, dw)?, norm: ln(s, norm, 1e-6)?, fc1: lin(s, fc1)?, fc2: lin(s, fc2)?, grn, gamma })
    }

    fn down(s: &dyn Source, norm: &str, conv: &str) -> Result<Unit> {
        let info = s.info(&format!("{conv}.weight"))?;
        let k = info.shape.get(2).copied().unwrap_or(2) as usize;
        let mut c = Conv::load(s, conv, k, [0; 4])?;
        c.stride = k;
        Ok(Unit::Down { norm: ln(s, norm, 1e-6)?, conv: c })
    }

    fn finish(stem: Stem, units: Vec<Unit>, final_norm: Option<Norm>, head: Option<Linear>) -> ConvNet {
        let mut depths = Vec::new();
        let mut widths = Vec::new();
        let stem_width = match &stem {
            Stem::Patch { conv, .. } | Stem::Res { conv } => conv.cout,
        };
        let mut width = stem_width;
        let mut current = 0;
        let mut started = false;
        for u in &units {
            match u {
                Unit::Down { conv, .. } => {
                    if started {
                        depths.push(current);
                        widths.push(width);
                    }
                    current = 0;
                    width = conv.cout;
                    started = true;
                }
                Unit::Next { fc2, .. } => {
                    current += 1;
                    width = fc2.rows;
                    started = true;
                }
                Unit::Res { convs, shortcut } => {
                    let out = convs.last().map_or(width, |c| c.cout);
                    // A new stage starts where the width or the grid changes.
                    if started && (shortcut.is_some() && current > 0) {
                        depths.push(current);
                        widths.push(width);
                        current = 0;
                    }
                    current += 1;
                    width = out;
                    started = true;
                }
            }
        }
        if current > 0 {
            depths.push(current);
            widths.push(width);
        }
        let grn = units.iter().any(|u| matches!(u, Unit::Next { grn: Some(_), .. }));
        ConvNet { stem, units, final_norm, head, act: Activation::Gelu, grn, depths, widths, stem_width }
    }

    /// transformers `convnext` / `convnextv2`.
    pub fn hf_convnext(s: &dyn Source, config: &Json, mt: &str) -> Result<ConvNet> {
        let stem = if mt == "convnextv2" { "convnextv2." } else { "convnext." };
        let p = if has(s, &format!("{stem}embeddings.patch_embeddings.weight")) { stem.to_string() } else { String::new() };
        let patch = int(config, "patch_size").unwrap_or(4);
        let conv = Conv::load(s, &format!("{p}embeddings.patch_embeddings"), patch, [0; 4])?;
        let stem = Stem::Patch { conv, norm: ln(s, &format!("{p}embeddings.layernorm"), 1e-6)? };
        let mut units = Vec::new();
        let nst = (0..).take_while(|i| has(s, &format!("{p}encoder.stages.{i}.layers.0.dwconv.weight"))).count();
        if nst == 0 {
            bail!("No ConvNeXt stages ({p}encoder.stages.0.layers.0…) in the weights");
        }
        for i in 0..nst {
            let sp = format!("{p}encoder.stages.{i}.");
            if has(s, &format!("{sp}downsampling_layer.1.weight")) {
                units.push(Self::down(s, &format!("{sp}downsampling_layer.0"), &format!("{sp}downsampling_layer.1"))?);
            }
            for j in 0.. {
                let b = format!("{sp}layers.{j}.");
                if !has(s, &format!("{b}dwconv.weight")) {
                    break;
                }
                units.push(Self::next_block(s, &format!("{b}dwconv"), &format!("{b}layernorm"), &format!("{b}pwconv1"), &format!("{b}pwconv2"), &format!("{b}grn.weight"), &format!("{b}grn.bias"), &format!("{b}layer_scale_parameter"))?);
            }
        }
        let eps = config.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(1e-12) as f32;
        let final_norm = Some(ln(s, &format!("{p}layernorm"), eps)?);
        let head = if has(s, "classifier.weight") { Some(lin(s, "classifier")?) } else { None };
        let mut net = Self::finish(stem, units, final_norm, head);
        net.act = Activation::from_name(config.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu"));
        Ok(net)
    }

    /// timm `convnext_*` / `convnextv2_*` (stem.0/1, stages.N.downsample, blocks, head.norm/fc).
    pub fn timm_convnext(s: &dyn Source) -> Result<ConvNet> {
        let info = s.info("stem.0.weight")?;
        let patch = info.shape.get(2).copied().unwrap_or(4) as usize;
        let stem = Stem::Patch { conv: Conv::load(s, "stem.0", patch, [0; 4])?, norm: ln(s, "stem.1", 1e-6)? };
        let mut units = Vec::new();
        let nst = (0..).take_while(|i| has(s, &format!("stages.{i}.blocks.0.conv_dw.weight"))).count();
        if nst == 0 {
            bail!("No ConvNeXt stages (stages.0.blocks.0…) in the weights");
        }
        for i in 0..nst {
            let sp = format!("stages.{i}.");
            if has(s, &format!("{sp}downsample.1.weight")) {
                units.push(Self::down(s, &format!("{sp}downsample.0"), &format!("{sp}downsample.1"))?);
            }
            for j in 0.. {
                let b = format!("{sp}blocks.{j}.");
                if !has(s, &format!("{b}conv_dw.weight")) {
                    break;
                }
                units.push(Self::next_block(s, &format!("{b}conv_dw"), &format!("{b}norm"), &format!("{b}mlp.fc1"), &format!("{b}mlp.fc2"), &format!("{b}mlp.grn.weight"), &format!("{b}mlp.grn.bias"), &format!("{b}gamma"))?);
            }
        }
        let final_norm = if has(s, "head.norm.weight") { Some(ln(s, "head.norm", 1e-6)?) } else { None };
        let head = if has(s, "head.fc.weight") { Some(lin(s, "head.fc")?) } else { None };
        Ok(Self::finish(stem, units, final_norm, head))
    }

    /// transformers `resnet` (basic or bottleneck layers).
    pub fn hf_resnet(s: &dyn Source, config: &Json) -> Result<ConvNet> {
        let p = if has(s, "resnet.embedder.embedder.convolution.weight") { "resnet." } else { "" };
        let e = format!("{p}embedder.embedder.");
        let stem = Stem::Res { conv: conv_bn(s, &format!("{e}convolution"), &format!("{e}normalization"), 2)? };
        let first_down = config.get("downsample_in_first_stage").and_then(Json::as_bool).unwrap_or(false);
        let in_bottleneck = config.get("downsample_in_bottleneck").and_then(Json::as_bool).unwrap_or(false);
        let mut units = Vec::new();
        let nst = (0..).take_while(|i| has(s, &format!("{p}encoder.stages.{i}.layers.0.layer.0.convolution.weight"))).count();
        if nst == 0 {
            bail!("No ResNet stages ({p}encoder.stages.0.layers.0…) in the weights");
        }
        let depths = ints(config, "depths").unwrap_or_default();
        for i in 0..nst {
            let stride = if i == 0 && !first_down { 1 } else { 2 };
            let n = depths.get(i).copied().unwrap_or_else(|| (0..).take_while(|j| has(s, &format!("{p}encoder.stages.{i}.layers.{j}.layer.0.convolution.weight"))).count());
            for j in 0..n {
                let b = format!("{p}encoder.stages.{i}.layers.{j}.");
                let st = if j == 0 { stride } else { 1 };
                let nconv = (0..).take_while(|k| has(s, &format!("{b}layer.{k}.convolution.weight"))).count();
                let mut convs = Vec::new();
                for k in 0..nconv {
                    let s_here = match (nconv, k) {
                        (3, 0) if in_bottleneck => st,
                        (3, 1) if !in_bottleneck => st,
                        (2, 0) => st,
                        _ => 1,
                    };
                    convs.push(conv_bn(s, &format!("{b}layer.{k}.convolution"), &format!("{b}layer.{k}.normalization"), s_here)?);
                }
                let shortcut = if has(s, &format!("{b}shortcut.convolution.weight")) { Some(conv_bn(s, &format!("{b}shortcut.convolution"), &format!("{b}shortcut.normalization"), st)?) } else { None };
                units.push(Unit::Res { convs, shortcut });
            }
        }
        let head = if has(s, "classifier.1.weight") { Some(lin(s, "classifier.1")?) } else { None };
        let mut net = Self::finish(stem, units, None, head);
        net.act = Activation::Relu;
        Ok(net)
    }

    /// timm `resnet18…152` (conv1/bn1, layerN.M.convK/bnK, downsample.0/1, fc).
    pub fn timm_resnet(s: &dyn Source) -> Result<ConvNet> {
        if !has(s, "conv1.weight") || !has(s, "bn1.weight") {
            bail!("Only timm's plain ResNet layout (conv1, bn1, layer1…4, fc) is supported");
        }
        let stem = Stem::Res { conv: conv_bn(s, "conv1", "bn1", 2)? };
        let mut units = Vec::new();
        for i in 1..=4 {
            for j in 0.. {
                let b = format!("layer{i}.{j}.");
                if !has(s, &format!("{b}conv1.weight")) {
                    break;
                }
                let st = if j == 0 && i > 1 { 2 } else { 1 };
                let bottleneck = has(s, &format!("{b}conv3.weight"));
                let mut convs = Vec::new();
                let n = if bottleneck { 3 } else { 2 };
                for k in 1..=n {
                    let here = if (bottleneck && k == 2) || (!bottleneck && k == 1) { st } else { 1 };
                    convs.push(conv_bn(s, &format!("{b}conv{k}"), &format!("{b}bn{k}"), here)?);
                }
                let shortcut = if has(s, &format!("{b}downsample.0.weight")) { Some(conv_bn(s, &format!("{b}downsample.0"), &format!("{b}downsample.1"), st)?) } else { None };
                units.push(Unit::Res { convs, shortcut });
            }
        }
        let head = if has(s, "fc.weight") { Some(lin(s, "fc")?) } else { None };
        let mut net = Self::finish(stem, units, None, head);
        net.act = Activation::Relu;
        Ok(net)
    }

    pub fn stem(&self, pixels: &[f32], height: usize, width: usize) -> Result<Map> {
        let x = Map::from_planar(3, height, width, &pixels[..3 * height * width]);
        match &self.stem {
            Stem::Patch { conv, norm } => {
                let mut y = conv.forward(&x)?;
                norm.apply(&mut y.data, y.c);
                Ok(y)
            }
            Stem::Res { conv } => {
                let mut y = conv.forward(&x)?;
                relu(&mut y.data);
                Ok(max_pool3(&y))
            }
        }
    }

    /// Whether block `l` gives back a map of the shape it reads.
    pub fn keeps_shape(&self, l: usize) -> bool {
        self.units.iter().filter(|u| !matches!(u, Unit::Down { .. })).nth(l).is_some_and(|u| !matches!(u, Unit::Res { shortcut: Some(_), .. }))
    }

    pub fn run(&self, mut x: Map, at: crate::bb::FocusAt, report: &mut dyn FnMut(Report)) -> Result<(Map, Vec<f32>, Vec<f32>)> {
        let mut at_block = 0;
        for u in &self.units {
            crate::stop::check()?;
            if !matches!(u, Unit::Down { .. }) {
                at_block += 1;
                // A block that keeps the shape can be left out; one that changes it cannot.
                if crate::rely::skipped(at_block - 1) && !matches!(u, Unit::Res { shortcut: Some(_), .. }) {
                    continue;
                }
            }
            let branch = match u {
                Unit::Down { norm, conv } => {
                    norm.apply(&mut x.data, x.c);
                    x = conv.forward(&x)?;
                    continue;
                }
                Unit::Next { dw, norm, fc1, fc2, grn: g, gamma } => {
                    let mut y = dw.forward(&x)?;
                    let (p, c) = (y.pixels(), y.c);
                    norm.apply(&mut y.data, c);
                    let mut mid = fc1.forward(&y.data, p);
                    mid.iter_mut().for_each(|v| *v = self.act.apply(*v));
                    if let Some((w, b)) = g {
                        grn(&mut mid, fc1.rows, w, b);
                    }
                    let mut out = fc2.forward(&mid, p);
                    if let Some(gm) = gamma {
                        for row in out.chunks_mut(c) {
                            row.iter_mut().zip(gm).for_each(|(a, g)| *a *= g);
                        }
                    }
                    crate::nn::add(&mut x.data, &out);
                    out
                }
                Unit::Res { convs, shortcut } => {
                    let mut y = x.clone();
                    let last = convs.len().saturating_sub(1);
                    for (k, cv) in convs.iter().enumerate() {
                        y = cv.forward(&y)?;
                        if k < last {
                            relu(&mut y.data);
                        }
                    }
                    let short = match shortcut {
                        Some(sc) => sc.forward(&x)?,
                        None => x,
                    };
                    if short.data.len() != y.data.len() {
                        bail!("A ResNet block's shortcut ({}×{}×{}) does not match its output ({}×{}×{})", short.h, short.w, short.c, y.h, y.w, y.c);
                    }
                    let branch = y.data.clone();
                    y.add(&short);
                    relu(&mut y.data);
                    x = y;
                    branch
                }
            };
            if !matches!(u, Unit::Down { .. }) {
                let c = x.c;
                crate::inner::layer(at_block - 1, &mut x.data, c);
            }
            let maps = match at {
                Some(a) => likeness(&x.data, x.c, cell(a, x.h, x.w)),
                None => norms(&branch, x.c),
            };
            report(Report { h: x.h, w: x.w, heads: 1, maps, norms: norms(&x.data, x.c) });
        }
        let mut pooled = crate::bb::mean_cells(&x);
        if let Some(n) = &self.final_norm {
            n.apply(&mut pooled, x.c);
        }
        let logits = self.head.as_ref().map(|h| h.forward(&pooled, 1)).unwrap_or_default();
        Ok((x, pooled, logits))
    }
}
