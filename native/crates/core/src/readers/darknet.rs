//! Darknet (YOLO): a `.cfg` text file of `[sections]` with `key=value` lines and a `.weights` file
//! (header: major, minor, revision as int32, then `seen` as uint64 when major*10+minor >= 2, else
//! uint32; then float32 weights layer by layer in cfg order).
//!
//! Convolutional weights are stored biases, [scales, rolling mean, rolling variance when
//! batch_normalize], then the kernel [filters, channels/groups, size, size]; connected layers are
//! biases, weights [outputs, inputs], then the batch-norm triple. Batch norm runs as
//! (x - mean) / sqrt(var + 1e-5) * scale + bias (AlexeyAB darknet and OpenCV's importer).

use std::path::{Path, PathBuf};

use super::memory::{read_file, MemorySource};
use super::netbuild::{census, Net, MAX_NUMEL};
use crate::{bail, obj, Json, Result};

/// A cfg file: optional comments, then `[net]` / `[network]`.
pub fn sniff_cfg(head: &[u8]) -> bool {
    let t = String::from_utf8_lossy(&head[..head.len().min(4096)]);
    for line in t.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with(';') {
            continue;
        }
        let l = l.to_ascii_lowercase();
        return (l == "[net]" || l == "[network]") && t.contains('[') && t.contains('=');
    }
    false
}

/// A .weights header with plausible version numbers.
pub fn sniff_weights(head: &[u8]) -> bool {
    if head.len() < 16 {
        return false;
    }
    let w = |i: usize| i32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
    let (major, minor, rev) = (w(0), w(4), w(8));
    (0..1000).contains(&major) && (0..1000).contains(&minor) && (0..10_000_000).contains(&rev)
}

struct Section {
    kind: String,
    kv: Vec<(String, String)>,
}

impl Section {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.iter().rev().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }
    fn int(&self, k: &str, d: i64) -> i64 {
        self.get(k).and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).map_or(d, |v| v as i64)
    }
    fn float(&self, k: &str, d: f32) -> f32 {
        self.get(k).and_then(|v| v.trim().parse().ok()).unwrap_or(d)
    }
    fn ints(&self, k: &str) -> Vec<i64> {
        self.get(k).unwrap_or("").split(',').filter_map(|v| v.trim().parse().ok()).collect()
    }
    fn floats(&self, k: &str) -> Vec<f32> {
        self.get(k).unwrap_or("").split(',').filter_map(|v| v.trim().parse().ok()).collect()
    }
    fn act(&self) -> String {
        self.get("activation").unwrap_or("linear").trim().to_ascii_lowercase()
    }
}

fn parse_cfg(text: &str) -> Vec<Section> {
    let mut out: Vec<Section> = Vec::new();
    for line in text.lines().take(1 << 20) {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with(';') {
            continue;
        }
        if let Some(name) = l.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            out.push(Section { kind: name.trim().to_ascii_lowercase(), kv: Vec::new() });
        } else if let (Some((k, v)), Some(s)) = (l.split_once('='), out.last_mut()) {
            s.kv.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    out
}

fn companion(path: &Path, ext: &str) -> Option<PathBuf> {
    let p = path.with_extension(ext);
    p.is_file().then_some(p)
}

/// Weights read in order from the file.
struct Weights<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Weights<'_> {
    fn take(&mut self, n: u64) -> Option<Vec<f32>> {
        let bytes = usize::try_from(n.checked_mul(4)?).ok()?;
        let end = self.pos.checked_add(bytes)?;
        let s = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(super::netbuild::f32s(s))
    }
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let is_weights = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("weights"));
    let cfg_path = if is_weights { companion(path, "cfg").ok_or_else(|| crate::Error::new(format!("{name}: the .cfg file with the same name is missing")))? } else { path.to_path_buf() };
    let weights_path = if is_weights { Some(path.to_path_buf()) } else { companion(path, "weights") };
    let text = String::from_utf8_lossy(&read_file(&cfg_path)?).into_owned();
    let sections = parse_cfg(&text);
    let Some(net) = sections.first().filter(|s| s.kind == "net" || s.kind == "network") else { bail!("{name}: a Darknet cfg starts with [net]") };
    let wbytes = match &weights_path {
        Some(p) => Some(read_file(p)?),
        None => None,
    };
    let mut source = MemorySource::new(path, "darknet");
    let layers = &sections[1..];
    let mut meta = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "layers" => layers.len(),
        "input" => vec![net.int("channels", 3), net.int("height", 416), net.int("width", 416)],
        "cfg" => crate::source::display_name(&cfg_path),
    };
    let mut wr = None;
    if let Some(b) = &wbytes {
        if b.len() < 16 {
            bail!("{name}: the weights file is too short for its header");
        }
        let w = |i: usize| i32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let (major, minor, rev) = (w(0), w(4), w(8));
        let wide = (i64::from(major) * 10 + i64::from(minor)) >= 2 && major < 1000 && minor < 1000;
        let seen = if wide { b.get(12..20).map(|s| u64::from_le_bytes(s.try_into().unwrap_or([0; 8]))).unwrap_or(0) } else { u64::from(w(12) as u32) };
        meta.insert("weights_version", format!("{major}.{minor}.{rev}"));
        meta.insert("images_seen", seen);
        if major > 1000 || minor > 1000 {
            meta.insert("note", "transposed connected weights (old header) are read as stored");
        }
        wr = Some(Weights { b, pos: if wide { 20 } else { 16 } });
    } else {
        meta.insert("note", "no .weights file beside the .cfg: structure only");
    }
    let kinds: Vec<String> = layers.iter().map(|s| s.kind.clone()).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    let result = lower(&mut source, net, layers, wr.as_mut());
    if let Some(w) = &wr {
        let left = w.b.len().saturating_sub(w.pos);
        if left > 0 && result.is_ok() {
            meta.insert("unread_weight_bytes", left);
        }
    }
    source.metadata = meta;
    match result {
        Ok(g) if wr.is_some() => source.graph = Some(g),
        Ok(_) => {}
        Err(e) => source.metadata.insert("graph_note", e),
    }
    Ok(source)
}

fn lower(source: &mut MemorySource, net: &Section, layers: &[Section], mut w: Option<&mut Weights>) -> std::result::Result<Json, String> {
    if layers.len() > 1 << 16 {
        return Err(format!("too many layers ({})", layers.len()));
    }
    let mut g = Net::default();
    let (c0, h0, w0) = (net.int("channels", 3), net.int("height", 416), net.int("width", 416));
    if !(1..=4096).contains(&c0) || !(1..=16384).contains(&h0) || !(1..=16384).contains(&w0) {
        return Err("input size out of range".into());
    }
    g.input("data", vec![1, c0, h0, w0]);
    // Per layer: value name and (C, H, W).
    let mut outs: Vec<(String, [i64; 3])> = Vec::new();
    let mut prev = ("data".to_string(), [c0, h0, w0]);
    let mut finals: Vec<String> = Vec::new();
    let mut box_heads: Vec<(String, i64, i64)> = Vec::new();
    let mut read = |n: u64, what: &str, i: usize| -> std::result::Result<Vec<f32>, String> {
        if n > MAX_NUMEL {
            return Err(format!("layer {i}: {what} too large"));
        }
        match w.as_deref_mut() {
            Some(w) => w.take(n).ok_or_else(|| format!("layer {i}: the weights file ends before its {what}")),
            None => Ok(Vec::new()),
        }
    };
    for (i, s) in layers.iter().enumerate() {
        let (x, [c, h, wd]) = prev.clone();
        let out = format!("{}_{i}", short(&s.kind));
        #[allow(clippy::needless_late_init)]
        let shape: [i64; 3];
        match s.kind.as_str() {
            "convolutional" | "conv" => {
                let n = s.int("filters", 1);
                let size = s.int("size", 1);
                let stride = s.int("stride", 1);
                let (sy, sx) = (s.int("stride_y", stride), s.int("stride_x", stride));
                let pad = if s.int("pad", 0) != 0 { size / 2 } else { s.int("padding", 0) };
                let groups = s.int("groups", 1).max(1);
                let dil = s.int("dilation", 1).max(1);
                let bn = s.int("batch_normalize", 0) != 0;
                if n < 1 || size < 1 || sy < 1 || sx < 1 || c % groups != 0 || n % groups != 0 || pad < 0 {
                    return Err(format!("layer {i}: bad convolution settings"));
                }
                let un = n as u64;
                let bias = read(un, "biases", i)?;
                let bnp = if bn { Some((read(un, "scales", i)?, read(un, "rolling mean", i)?, read(un, "rolling variance", i)?)) } else { None };
                let wshape = vec![n, c / groups, size, size];
                let wv = read(super::netbuild::numel(&wshape), "weights", i)?;
                let wn = g.weight(source, &format!("conv_{i}.weight"), wshape, wv);
                let bname = g.weight(source, &format!("conv_{i}.bias"), vec![n], bias);
                let attrs = obj! { "kernel_shape" => vec![size, size], "strides" => vec![sy, sx], "pads" => vec![pad, pad, pad, pad], "dilations" => vec![dil, dil], "group" => groups };
                let conv_out = g.temp(&out);
                if let Some((sc, mean, var)) = bnp {
                    g.node("Conv", &[&x, &wn], &[&conv_out], attrs);
                    let sc = g.weight(source, &format!("conv_{i}.bn_scale"), vec![n], sc);
                    let mean = g.weight(source, &format!("conv_{i}.bn_mean"), vec![n], mean);
                    let var = g.weight(source, &format!("conv_{i}.bn_variance"), vec![n], var);
                    let bn_out = g.temp(&out);
                    g.node("BatchNormalization", &[&conv_out, &sc, &bname, &mean, &var], &[&bn_out], obj! { "epsilon" => 1e-5f32 });
                    g.activation(&s.act(), &bn_out, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                } else {
                    g.node("Conv", &[&x, &wn, &bname], &[&conv_out], attrs);
                    g.activation(&s.act(), &conv_out, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                }
                let span = |v: i64, st: i64| -> std::result::Result<i64, String> {
                    let eff = dil.checked_mul(size - 1).and_then(|d| v.checked_add(pad.checked_mul(2)?)?.checked_sub(d)?.checked_sub(1)).ok_or_else(|| format!("layer {i}: output spatial size overflow"))?;
                    let out_dim = eff / st + 1;
                    if out_dim <= 0 || out_dim > 1 << 20 {
                        return Err(format!("layer {i}: invalid convolution output size {out_dim}"));
                    }
                    Ok(out_dim)
                };
                shape = [n, span(h, sy)?, span(wd, sx)?];
            }
            "connected" => {
                let n = s.int("output", 1);
                let inputs = c.checked_mul(h).and_then(|v| v.checked_mul(wd)).ok_or_else(|| format!("layer {i}: connected input size overflow"))?;
                if n < 1 || inputs < 1 {
                    return Err(format!("layer {i}: bad connected layer dimensions ({n}, {inputs})"));
                }
                let bias = read(n as u64, "biases", i)?;
                let w_numel = (n as u64).checked_mul(inputs as u64).ok_or_else(|| format!("layer {i}: connected weight count overflow"))?;
                let wv = read(w_numel, "weights", i)?;
                let bn = s.int("batch_normalize", 0) != 0;
                let bnp = if bn { Some((read(n as u64, "scales", i)?, read(n as u64, "rolling mean", i)?, read(n as u64, "rolling variance", i)?)) } else { None };
                let wn = g.weight(source, &format!("fc_{i}.weight"), vec![n, inputs], wv);
                let bname = g.weight(source, &format!("fc_{i}.bias"), vec![n], bias);
                let flat = g.temp(&out);
                g.node("Flatten", &[&x], &[&flat], obj! { "axis" => 1 });
                let mm = g.temp(&out);
                if let Some((sc, mean, var)) = bnp {
                    g.node("Gemm", &[&flat, &wn], &[&mm], obj! { "transB" => 1 });
                    let sc = g.weight(source, &format!("fc_{i}.bn_scale"), vec![n], sc);
                    let mean = g.weight(source, &format!("fc_{i}.bn_mean"), vec![n], mean);
                    let var = g.weight(source, &format!("fc_{i}.bn_variance"), vec![n], var);
                    let bo = g.temp(&out);
                    g.node("BatchNormalization", &[&mm, &sc, &bname, &mean, &var], &[&bo], obj! { "epsilon" => 1e-5f32 });
                    g.activation(&s.act(), &bo, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                } else {
                    g.node("Gemm", &[&flat, &wn, &bname], &[&mm], obj! { "transB" => 1 });
                    g.activation(&s.act(), &mm, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                }
                shape = [n, 1, 1];
            }
            "maxpool" | "max" => {
                let size = s.int("size", 2).max(1);
                let stride = s.int("stride", 2).max(1);
                let padding = s.int("padding", size - 1).max(0);
                let (a, b) = (padding / 2, padding - padding / 2);
                g.node("MaxPool", &[&x], &[&out], obj! { "kernel_shape" => vec![size, size], "strides" => vec![stride, stride], "pads" => vec![a, a, b, b] });
                let span = |v: i64| -> std::result::Result<i64, String> {
                    let out_dim = v.checked_add(padding).and_then(|x| x.checked_sub(size)).ok_or_else(|| format!("layer {i}: maxpool size overflow"))? / stride + 1;
                    if out_dim <= 0 || out_dim > 1 << 20 {
                        return Err(format!("layer {i}: invalid maxpool output size {out_dim}"));
                    }
                    Ok(out_dim)
                };
                shape = [c, span(h)?, span(wd)?];
            }
            "avgpool" | "avg" => {
                g.un("GlobalAveragePool", &x, &out);
                shape = [c, 1, 1];
            }
            "route" => {
                let picks = s.ints("layers");
                let groups = s.int("groups", 1).max(1);
                let gid = s.int("group_id", 0).clamp(0, groups - 1);
                let mut names = Vec::new();
                let mut total = 0;
                let mut hw = (h, wd);
                for p in picks {
                    let idx = if p < 0 { i as i64 + p } else { p };
                    let Some((v, sh)) = usize::try_from(idx).ok().and_then(|k| outs.get(k)).cloned() else { return Err(format!("layer {i}: route to missing layer {p}")) };
                    hw = (sh[1], sh[2]);
                    if groups > 1 {
                        let part = sh[0] / groups;
                        let t = g.temp(&out);
                        let (st, en, ax) = (g.ints(&[gid * part]), g.ints(&[(gid + 1) * part]), g.ints(&[1]));
                        g.node("Slice", &[&v, &st, &en, &ax], &[&t], Json::object());
                        names.push(t);
                        total += part;
                    } else {
                        names.push(v);
                        total += sh[0];
                    }
                }
                if names.is_empty() {
                    return Err(format!("layer {i}: route without layers"));
                }
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                if refs.len() == 1 {
                    g.un("Identity", refs[0], &out);
                } else {
                    g.node("Concat", &refs, &[&out], obj! { "axis" => 1 });
                }
                shape = [total, hw.0, hw.1];
            }
            "shortcut" => {
                let from = s.ints("from");
                let p = from.first().copied().unwrap_or(-1);
                let idx = if p < 0 { i as i64 + p } else { p };
                let Some((v, _)) = usize::try_from(idx).ok().and_then(|k| outs.get(k)).cloned() else { return Err(format!("layer {i}: shortcut from missing layer {p}")) };
                let t = g.temp(&out);
                g.bin("Add", &x, &v, &t);
                g.activation(&s.act(), &t, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                shape = [c, h, wd];
            }
            "upsample" => {
                let st = s.int("stride", 2).clamp(1, 64);
                let scale = s.float("scale", 1.0);
                let sc = g.constant(&out, vec![4], vec![1.0, 1.0, st as f32, st as f32]);
                let t = if scale != 1.0 { g.temp(&out) } else { out.clone() };
                g.node("Resize", &[&x, "", &sc], &[&t], obj! { "mode" => "nearest", "coordinate_transformation_mode" => "asymmetric", "nearest_mode" => "floor" });
                if scale != 1.0 {
                    let k = g.scalar(scale);
                    g.bin("Mul", &t, &k, &out);
                }
                shape = [c, h * st, wd * st];
            }
            "yolo" | "region" => {
                let classes = s.int("classes", 80).max(0);
                let per = 5 + classes;
                let mask_idx = s.ints("mask");
                let anchors = if s.kind == "yolo" { mask_idx.len().max(1) as i64 } else { s.int("num", 5).max(1) };
                if anchors * per != c {
                    return Err(format!("layer {i}: {anchors} anchors x {per} values do not match {c} channels"));
                }
                let new_coords = s.kind == "yolo" && s.int("new_coords", 0) != 0;
                // Logistic on x, y, objectness (and classes for yolo); w, h stay raw.
                // With Darknet `new_coords=1`, the preceding conv already applied logistic.
                if new_coords {
                    g.un("Identity", &x, &out);
                } else {
                    let mut mask = vec![0f32; c as usize];
                    for a in 0..anchors {
                        for k in 0..per {
                            let on = k < 2 || k == 4 || (s.kind == "yolo" && k > 4);
                            if on {
                                mask[(a * per + k) as usize] = 1.0;
                            }
                        }
                    }
                    let m = g.constant(&format!("{out}_mask"), vec![c, 1, 1], mask.clone());
                    let inv = g.constant(&format!("{out}_keep"), vec![c, 1, 1], mask.iter().map(|v| 1.0 - v).collect());
                    let (sg, a1, a2) = (g.temp(&out), g.temp(&out), g.temp(&out));
                    g.un("Sigmoid", &x, &sg);
                    g.bin("Mul", &sg, &m, &a1);
                    g.bin("Mul", &x, &inv, &a2);
                    if s.kind == "yolo" || classes == 0 {
                        g.bin("Add", &a1, &a2, &out);
                    } else {
                        // Region: softmax over the classes of each anchor.
                        let mixed = g.temp(&out);
                        g.bin("Add", &a1, &a2, &mixed);
                        let r = g.temp(&out);
                        g.reshape(&mixed, &[1, anchors, per, h * wd], &r);
                        let (head, cls, sm) = (g.temp(&out), g.temp(&out), g.temp(&out));
                        let (s0, s5, se, ax) = (g.ints(&[0]), g.ints(&[5]), g.ints(&[per]), g.ints(&[2]));
                        g.node("Slice", &[&r, &s0, &s5, &ax], &[&head], Json::object());
                        g.node("Slice", &[&r, &s5, &se, &ax], &[&cls], Json::object());
                        g.node("Softmax", &[&cls], &[&sm], obj! { "axis" => 2 });
                        let cat = g.temp(&out);
                        g.node("Concat", &[&head, &sm], &[&cat], obj! { "axis" => 2 });
                        g.reshape(&cat, &[1, c, h, wd], &out);
                    }
                }
                // Decode anchor boxes to normalized image coordinates [1, A*H*W, 5+classes]
                // whenever the layer specifies anchor dimensions.
                let anchor_vals = s.floats("anchors");
                let picks: Vec<usize> = if s.kind == "yolo" && !mask_idx.is_empty() {
                    mask_idx.iter().filter_map(|&m| usize::try_from(m).ok()).collect()
                } else {
                    (0..anchors as usize).collect()
                };
                if picks.len() == anchors as usize && picks.iter().all(|&m| 2 * m + 1 < anchor_vals.len()) {
                    // YOLO anchors are in network input pixels; Region (YOLOv2) anchors are in grid cells.
                    let (denom_w, denom_h) = if s.kind == "yolo" { (w0 as f32, h0 as f32) } else { (wd as f32, h as f32) };
                    let aw: Vec<f32> = picks.iter().map(|&m| anchor_vals[2 * m] / denom_w).collect();
                    let ah: Vec<f32> = picks.iter().map(|&m| anchor_vals[2 * m + 1] / denom_h).collect();
                    let t5 = g.temp(&format!("{out}_box"));
                    g.reshape(&out, &[1, anchors, per, h, wd], &t5);
                    let (i0, i1, i2, i3, i4, ie, ax2) = (g.ints(&[0]), g.ints(&[1]), g.ints(&[2]), g.ints(&[3]), g.ints(&[4]), g.ints(&[per]), g.ints(&[2]));
                    let (mut tx, mut ty, tw, th, rest) = (g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out));
                    g.node("Slice", &[&t5, &i0, &i1, &ax2], &[&tx], Json::object());
                    g.node("Slice", &[&t5, &i1, &i2, &ax2], &[&ty], Json::object());
                    g.node("Slice", &[&t5, &i2, &i3, &ax2], &[&tw], Json::object());
                    g.node("Slice", &[&t5, &i3, &i4, &ax2], &[&th], Json::object());
                    g.node("Slice", &[&t5, &i4, &ie, &ax2], &[&rest], Json::object());
                    let scale_xy = s.float("scale_x_y", 1.0);
                    if (scale_xy - 1.0).abs() > 1e-6 {
                        let sc = g.scalar(scale_xy);
                        let sh = g.scalar(0.5 * (scale_xy - 1.0));
                        let (mx, sx, my, sy) = (g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out));
                        g.bin("Mul", &tx, &sc, &mx);
                        g.bin("Sub", &mx, &sh, &sx);
                        g.bin("Mul", &ty, &sc, &my);
                        g.bin("Sub", &my, &sh, &sy);
                        tx = sx;
                        ty = sy;
                    }
                    let gx = g.constant(&format!("{out}_gx"), vec![1, 1, 1, 1, wd], (0..wd).map(|k| k as f32).collect());
                    let gy = g.constant(&format!("{out}_gy"), vec![1, 1, 1, h, 1], (0..h).map(|k| k as f32).collect());
                    let (inv_w, inv_h) = (g.scalar(1.0 / wd as f32), g.scalar(1.0 / h as f32));
                    let (ax_t, ay_t, bx, by) = (g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out));
                    g.bin("Add", &tx, &gx, &ax_t);
                    g.bin("Mul", &ax_t, &inv_w, &bx);
                    g.bin("Add", &ty, &gy, &ay_t);
                    g.bin("Mul", &ay_t, &inv_h, &by);
                    let aw_c = g.constant(&format!("{out}_aw"), vec![1, anchors, 1, 1, 1], aw);
                    let ah_c = g.constant(&format!("{out}_ah"), vec![1, anchors, 1, 1, 1], ah);
                    let (bw, bh) = (g.temp(&out), g.temp(&out));
                    if new_coords {
                        let two = g.scalar(2.0);
                        let (w2, wsq, h2, hsq) = (g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out));
                        g.bin("Mul", &tw, &two, &w2);
                        g.bin("Mul", &w2, &w2, &wsq);
                        g.bin("Mul", &wsq, &aw_c, &bw);
                        g.bin("Mul", &th, &two, &h2);
                        g.bin("Mul", &h2, &h2, &hsq);
                        g.bin("Mul", &hsq, &ah_c, &bh);
                    } else {
                        let (ew, eh) = (g.temp(&out), g.temp(&out));
                        g.un("Exp", &tw, &ew);
                        g.bin("Mul", &ew, &aw_c, &bw);
                        g.un("Exp", &th, &eh);
                        g.bin("Mul", &eh, &ah_c, &bh);
                    }
                    let (cat5, perm, bflat) = (g.temp(&out), g.temp(&out), format!("{out}_boxes"));
                    g.node("Concat", &[&bx, &by, &bw, &bh, &rest], &[&cat5], obj! { "axis" => 2 });
                    g.transpose(&cat5, &[0, 1, 3, 4, 2], &perm);
                    let nboxes = anchors * h * wd;
                    g.reshape(&perm, &[1, nboxes, per], &bflat);
                    g.shapes.insert(bflat.clone(), vec![1, nboxes, per]);
                    box_heads.push((bflat, nboxes, per));
                }
                finals.push(out.clone());
                shape = [c, h, wd];
            }
            "dropout" => {
                g.un("Identity", &x, &out);
                shape = [c, h, wd];
            }
            "softmax" => {
                let flat = g.temp(&out);
                g.node("Flatten", &[&x], &[&flat], obj! { "axis" => 1 });
                g.node("Softmax", &[&flat], &[&out], obj! { "axis" => 1 });
                shape = [c * h * wd, 1, 1];
            }
            "batchnorm" => {
                let n = c as u64;
                let (sc, mean, var) = (read(n, "scales", i)?, read(n, "rolling mean", i)?, read(n, "rolling variance", i)?);
                let sc = g.weight(source, &format!("bn_{i}.scale"), vec![c], sc);
                let mean = g.weight(source, &format!("bn_{i}.mean"), vec![c], mean);
                let var = g.weight(source, &format!("bn_{i}.variance"), vec![c], var);
                let zero = g.constant(&format!("{out}_zero"), vec![c], vec![0.0; c as usize]);
                g.node("BatchNormalization", &[&x, &sc, &zero, &mean, &var], &[&out], obj! { "epsilon" => 1e-5f32 });
                shape = [c, h, wd];
            }
            "activation" => {
                g.activation(&s.act(), &x, &out, 0.1).map_err(|a| format!("layer {i}: activation {a}"))?;
                shape = [c, h, wd];
            }
            other => return Err(format!("layer {i}: [{other}] is not run")),
        }
        if shape.iter().any(|&d| d < 1) {
            return Err(format!("layer {i}: the output would be empty"));
        }
        g.shapes.insert(out.clone(), vec![1, shape[0], shape[1], shape[2]]);
        outs.push((out.clone(), shape));
        prev = (out, shape);
    }
    if finals.is_empty() {
        finals.push(prev.0);
    }
    for f in finals {
        g.output(&f);
    }
    if !box_heads.is_empty() {
        let per0 = box_heads[0].2;
        if box_heads.len() == 1 {
            let (name, nboxes, per) = &box_heads[0];
            g.un("Identity", name, "boxes");
            g.shapes.insert("boxes".into(), vec![1, *nboxes, *per]);
            g.output("boxes");
        } else if box_heads.iter().all(|b| b.2 == per0) {
            let refs: Vec<&str> = box_heads.iter().map(|b| b.0.as_str()).collect();
            let total: i64 = box_heads.iter().map(|b| b.1).sum();
            g.node("Concat", &refs, &["boxes"], obj! { "axis" => 1 });
            g.shapes.insert("boxes".into(), vec![1, total, per0]);
            g.output("boxes");
        } else {
            for (name, _, _) in &box_heads {
                g.output(name);
            }
        }
    }
    Ok(g.graph())
}

fn short(kind: &str) -> &str {
    match kind {
        "convolutional" => "conv",
        "connected" => "fc",
        other => other,
    }
}
