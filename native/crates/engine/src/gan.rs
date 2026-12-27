//! Generative adversarial networks: DCGAN-style generators and discriminators (a sequence of
//! (transposed) convolutions, batch norms and activations) and StyleGAN2 generators in
//! rosinality's `stylegan2-pytorch` layout (mapping network, modulated / demodulated
//! convolutions, noise inputs, `upfirdn2d` resampling, ToRGB skips, truncation).
//!
//! DCGAN layers come from a pickled model's module list (classes and settings are read from the
//! pickle, nothing is run), a TorchScript archive (classes from the archive, strides and
//! paddings from the recorded `_convolution` calls), or a plain state dict (the PyTorch DCGAN
//! example's conventions, overridable by a `<stem>.gen.json` sidecar).

use modeldive_core::{bail, Error, Json, Result, Source};

use crate::gen_nn::{conv2d, conv_transpose2d, leaky, make_kernel, matvec, sigmoid, upfirdn2d, Chw, Conv};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    Relu,
    Leaky(f32),
    Tanh,
    Sigmoid,
}

impl Act {
    pub fn apply(self, v: &mut [f32]) {
        for x in v {
            *x = match self {
                Act::Relu => x.max(0.0),
                Act::Leaky(s) => leaky(*x, s),
                Act::Tanh => x.tanh(),
                Act::Sigmoid => sigmoid(*x),
            };
        }
    }
    pub fn name(self) -> String {
        match self {
            Act::Relu => "ReLU".into(),
            Act::Leaky(s) => format!("LeakyReLU({s})"),
            Act::Tanh => "Tanh".into(),
            Act::Sigmoid => "Sigmoid".into(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Layer {
    Conv(Conv),
    /// Batch norm folded to a per-channel scale and shift.
    Norm { a: Vec<f32>, b: Vec<f32> },
    Act(Act),
}

/// One layer's output, for looking inside.
#[derive(Debug, Clone)]
pub struct Stage {
    pub name: String,
    pub map: Chw,
}

/// A DCGAN-style network: generator (z → picture) or discriminator (picture → probability).
#[derive(Debug, Clone)]
pub struct Dcgan {
    pub layers: Vec<(String, Layer)>,
    pub generator: bool,
    /// Generator: latent size; discriminator: input channels.
    pub nz: usize,
    pub channels: usize,
    pub origin: String,
}

impl Dcgan {
    pub fn params(&self) -> usize {
        self.layers.iter().map(|(_, l)| match l {
            Layer::Conv(c) => c.params(),
            Layer::Norm { a, .. } => 2 * a.len(),
            Layer::Act(_) => 0,
        }).sum()
    }

    /// Run on one input (`nz × 1 × 1` for a generator); every layer's output when `trace`.
    pub fn run(&self, x: Chw, trace: bool) -> (Chw, Vec<Stage>) {
        let mut x = x;
        let mut stages = Vec::new();
        let mut at = 0;
        for (i, (name, l)) in self.layers.iter().enumerate() {
            match l {
                Layer::Conv(c) => x = c.forward(&x),
                Layer::Norm { a, b } => x.affine(a, b),
                Layer::Act(a) => {
                    a.apply(&mut x.data);
                    if i + 1 < self.layers.len() {
                        let n = x.c;
                        crate::inner::planes(at, &mut x.data, n);
                        at += 1;
                    }
                }
            }
            if trace {
                stages.push(Stage { name: name.clone(), map: x.clone() });
            }
        }
        (x, stages)
    }

    pub fn generate(&self, z: &[f32], trace: bool) -> (Chw, Vec<Stage>) {
        self.run(Chw::new(z.len(), 1, 1, z.to_vec()), trace)
    }

    pub fn out_size(&self) -> usize {
        let (o, _) = self.run(Chw::zeros(self.nz, 1, 1), false);
        o.h
    }
}

fn strip_prefix(names: &[String]) -> String {
    for p in ["module.", "netG.", "netD.", "generator.", "G."] {
        if !names.is_empty() && names.iter().all(|n| n.starts_with(p)) {
            return p.to_string();
        }
    }
    String::new()
}

/// Settings for one layer read from a pickle / TorchScript / conventions.
struct LSet {
    class: String,
    stride: Option<usize>,
    pad: Option<usize>,
    slope: Option<f32>,
    eps: Option<f32>,
}

fn ts_code_for(code: &Json, class: &str) -> Option<String> {
    // "__torch__.torch.nn.modules.conv.___torch_mangle_0.ConvTranspose2d" → "__torch__/torch/nn/modules/conv/___torch_mangle_0.py"
    let module = class.rsplit_once('.')?.0;
    let file = format!("{}.py", module.replace('.', "/"));
    code.get(&file).and_then(Json::as_str).map(str::to_string)
}

fn bracket_ints(s: &str) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find('[') {
        let Some(j) = rest[i..].find(']') else { break };
        let inner = &rest[i + 1..i + j];
        let v: Vec<usize> = inner.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        out.push(v);
        rest = &rest[i + j + 1..];
    }
    out
}

/// Open a DCGAN-style network from an opened file.
pub fn open_dcgan(src: &dyn Source, side: &Json) -> Result<Dcgan> {
    let names: Vec<String> = src.tensors().iter().map(|t| t.name.clone()).collect();
    let pre = strip_prefix(&names);
    let meta = src.metadata();
    let mut sets: std::collections::BTreeMap<String, LSet> = Default::default();
    let mut origin = "PyTorch state dict".to_string();
    if let Some(list) = meta.get("modules").and_then(Json::as_array) {
        origin = "pickled PyTorch model".into();
        for m in list {
            let path = m.get("path").and_then(Json::as_str).unwrap_or("");
            let class = m.get("class").and_then(Json::as_str).unwrap_or("");
            let s = m.get("settings").cloned().unwrap_or_else(Json::object);
            let first = |k: &str| s.get(k).and_then(|v| v.as_array().and_then(|a| a.first().and_then(Json::as_i64)).or_else(|| v.as_i64())).map(|v| v as usize);
            sets.insert(path.to_string(), LSet { class: class.rsplit('.').next().unwrap_or("").into(), stride: first("stride"), pad: first("padding"), slope: s.get("negative_slope").and_then(Json::as_f64).map(|v| v as f32), eps: s.get("eps").and_then(Json::as_f64).map(|v| v as f32) });
        }
    } else if let Some(tree) = meta.get("torchscript_modules") {
        origin = "TorchScript".into();
        let code = meta.get("torchscript_code").cloned().unwrap_or_else(Json::object);
        fn walk(t: &Json, path: &str, code: &Json, sets: &mut std::collections::BTreeMap<String, LSet>) {
            let class = t.get("__class__").and_then(Json::as_str).unwrap_or("").to_string();
            let leaf = class.rsplit('.').next().unwrap_or("").to_string();
            let mut ls = LSet { class: leaf, stride: None, pad: None, slope: None, eps: None };
            if let Some(src) = ts_code_for(code, &class) {
                if let Some(i) = src.find("_convolution(") {
                    let b = bracket_ints(&src[i..]);
                    ls.stride = b.first().and_then(|v| v.first().copied());
                    ls.pad = b.get(1).and_then(|v| v.first().copied());
                }
                if let Some(i) = src.find("leaky_relu") {
                    ls.slope = src[i..].split(')').next().and_then(|c| c.split(',').nth(1)).and_then(|t| t.trim().parse().ok());
                }
            }
            sets.insert(path.to_string(), ls);
            if let Some(o) = t.as_object() {
                for (k, v) in o {
                    if v.get("__class__").is_some() {
                        let p = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                        walk(v, &p, code, sets);
                    }
                }
            }
        }
        walk(tree, "", &code, &mut sets);
    }
    // Layer paths: from the module list (leaf modules under the sequence), else from tensor names.
    let mut paths: Vec<String> = Vec::new();
    let leafs = ["Conv2d", "ConvTranspose2d", "BatchNorm2d", "ReLU", "LeakyReLU", "Tanh", "Sigmoid"];
    for (p, s) in &sets {
        if leafs.contains(&s.class.as_str()) {
            paths.push(p.clone());
        }
    }
    for n in &names {
        let n = n.strip_prefix(&pre).unwrap_or(n);
        if let Some(p) = n.rsplit_once('.').map(|(a, _)| a.to_string()) {
            if !paths.contains(&p) {
                paths.push(p);
            }
        }
    }
    let key = |p: &str| -> (String, usize) {
        let (a, b) = p.rsplit_once('.').unwrap_or(("", p));
        (a.to_string(), b.parse().unwrap_or(0))
    };
    paths.sort_by_key(|p| key(p));
    paths.dedup();
    let info = |n: &str| src.tensors().iter().find(|t| t.name == n).map(|t| t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>());
    let read = |n: &str| -> Result<Vec<f32>> { Ok(src.read(n)?.data) };
    let convs: Vec<(String, Vec<usize>)> = paths.iter().filter_map(|p| info(&format!("{pre}{p}.weight")).filter(|s| s.len() == 4).map(|s| (p.clone(), s))).collect();
    if convs.is_empty() {
        bail!("no convolution weights found");
    }
    let side_type = side.get("type").and_then(Json::as_str).unwrap_or("");
    let generator = if sets.values().any(|s| s.class == "ConvTranspose2d") {
        true
    } else if !sets.is_empty() && sets.values().any(|s| s.class == "Conv2d") {
        false
    } else if side_type.contains("_d") || side_type.contains("disc") {
        false
    } else if side_type.contains("_g") || side_type.contains("gen") {
        true
    } else {
        let last = &convs.last().unwrap().1;
        !(last[0] == 1 && last[1] > 1)
    };
    let mut layers = Vec::new();
    let n_conv = convs.len();
    let mut conv_i = 0;
    let has_class = !sets.is_empty();
    let mut prev_idx: Option<usize> = None;
    for p in &paths {
        let (_, idx) = key(p);
        let s = sets.get(p);
        let class = s.map(|s| s.class.as_str()).unwrap_or("");
        // State dicts: the activations sit in the index gaps.
        if !has_class {
            if let Some(pi) = prev_idx {
                if idx > pi + 1 {
                    let a = if generator { Act::Relu } else { Act::Leaky(0.2) };
                    layers.push((format!("{}.{}", p.rsplit_once('.').map_or("", |x| x.0), pi + 1).trim_start_matches('.').to_string(), Layer::Act(a)));
                }
            }
            prev_idx = Some(idx);
        }
        let wname = format!("{pre}{p}.weight");
        if let Some(shape) = info(&wname).filter(|s| s.len() == 4) {
            let transposed = if class.is_empty() { generator } else { class == "ConvTranspose2d" };
            let first = conv_i == 0;
            let last = conv_i + 1 == n_conv;
            let (ds, dp) = if (generator && first) || (!generator && last) { (1, 0) } else { (2, 1) };
            let stride = s.and_then(|s| s.stride).unwrap_or(ds);
            let pad = s.and_then(|s| s.pad).unwrap_or(dp);
            let (cin, cout) = if transposed { (shape[0], shape[1]) } else { (shape[1], shape[0]) };
            let b = if info(&format!("{pre}{p}.bias")).is_some() { Some(read(&format!("{pre}{p}.bias"))?) } else { None };
            layers.push((p.clone(), Layer::Conv(Conv { cin, cout, k: shape[2], stride, pad, transposed, w: read(&wname)?, b })));
            conv_i += 1;
        } else if info(&format!("{pre}{p}.running_mean")).is_some() {
            let mean = read(&format!("{pre}{p}.running_mean"))?;
            let var = read(&format!("{pre}{p}.running_var"))?;
            let n = mean.len();
            let g = if info(&wname).is_some() { read(&wname)? } else { vec![1.0; n] };
            let bb = if info(&format!("{pre}{p}.bias")).is_some() { read(&format!("{pre}{p}.bias"))? } else { vec![0.0; n] };
            let eps = s.and_then(|s| s.eps).unwrap_or(1e-5);
            let a: Vec<f32> = (0..n).map(|i| g[i] / (var[i] + eps).sqrt()).collect();
            let b: Vec<f32> = (0..n).map(|i| bb[i] - mean[i] * a[i]).collect();
            layers.push((p.clone(), Layer::Norm { a, b }));
        } else {
            let act = match class {
                "ReLU" => Some(Act::Relu),
                "LeakyReLU" => Some(Act::Leaky(s.and_then(|s| s.slope).unwrap_or(0.01))),
                "Tanh" => Some(Act::Tanh),
                "Sigmoid" => Some(Act::Sigmoid),
                _ => None,
            };
            if let Some(a) = act {
                layers.push((p.clone(), Layer::Act(a)));
            }
        }
    }
    if !has_class {
        let a = if generator { Act::Tanh } else { Act::Sigmoid };
        let n = prev_idx.map_or(0, |i| i + 1);
        let base = paths.last().and_then(|p| p.rsplit_once('.')).map_or(String::new(), |x| format!("{}.", x.0));
        layers.push((format!("{base}{n}"), Layer::Act(a)));
    }
    let first = convs[0].1.clone();
    let nz = if generator { first[0] } else { first[1] };
    let channels = if generator { convs.last().unwrap().1[1] } else { first[1] };
    Ok(Dcgan { layers, generator, nz, channels, origin })
}

/// Whether tensor names look like a DCGAN-style sequence (`main.N.weight` 4-D, no attention).
pub fn looks_like_dcgan(src: &dyn Source) -> bool {
    let meta = src.metadata();
    let classes = meta.get("modules").and_then(Json::as_array).map(|l| l.iter().filter_map(|m| m.get("class").and_then(Json::as_str).map(str::to_string)).collect::<Vec<_>>()).unwrap_or_default();
    let top = meta.get("model_class").and_then(Json::as_str).unwrap_or("").to_ascii_lowercase();
    if top.contains("generator") || top.contains("discriminator") || classes.iter().any(|c| c.ends_with("ConvTranspose2d")) {
        let t = src.tensors();
        return t.iter().filter(|t| t.shape.len() == 4).count() >= 3 && t.iter().all(|t| t.shape.len() != 2 || t.name.contains("running"));
    }
    false
}

// ---------------------------------------------------------------------------------------------
// StyleGAN2 (rosinality)

#[derive(Debug, Clone)]
struct ModConv {
    /// `out × in × k × k`, already times 1/√fan_in.
    w: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
    mod_w: Vec<f32>,
    mod_b: Vec<f32>,
    mod_scale: f32,
    demod: bool,
    up: bool,
}

impl ModConv {
    fn styles(&self, w: &[f32]) -> Vec<f32> {
        let mut s = matvec(&self.mod_w, None, w, self.cin);
        for (i, v) in s.iter_mut().enumerate() {
            *v = *v * self.mod_scale + self.mod_b[i];
        }
        s
    }

    fn forward(&self, x: &Chw, wlat: &[f32], blur: &[f32], kn: usize) -> Chw {
        let s = self.styles(wlat);
        let kk = self.k * self.k;
        let mut wt = self.w.clone();
        for o in 0..self.cout {
            let row = &mut wt[o * self.cin * kk..(o + 1) * self.cin * kk];
            for i in 0..self.cin {
                for v in &mut row[i * kk..(i + 1) * kk] {
                    *v *= s[i];
                }
            }
            if self.demod {
                let d = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + 1e-8).sqrt();
                row.iter_mut().for_each(|v| *v *= d);
            }
        }
        if self.up {
            // conv_transpose2d(stride 2, padding 0) with in/out swapped, then the blur.
            let mut wtt = vec![0f32; wt.len()];
            for o in 0..self.cout {
                for i in 0..self.cin {
                    wtt[(i * self.cout + o) * kk..][..kk].copy_from_slice(&wt[(o * self.cin + i) * kk..][..kk]);
                }
            }
            let y = conv_transpose2d(x, &wtt, self.cout, self.k, 2, 0, None);
            let k4: Vec<f32> = blur.iter().map(|v| v * 4.0).collect();
            let p = (kn as isize - 2) - (self.k as isize - 1);
            let pad0 = (p + 1) / 2 + 1;
            let pad1 = p / 2 + 1;
            upfirdn2d(&y, &k4, kn, kn, 1, 1, [pad0, pad1, pad0, pad1])
        } else {
            conv2d(x, &wt, self.cout, self.k, 1, [self.k / 2; 4], None)
        }
    }
}

#[derive(Debug, Clone)]
struct StyledConv {
    conv: ModConv,
    noise_w: f32,
    bias: Vec<f32>,
    noise: Option<Chw>,
}

#[derive(Debug, Clone)]
struct ToRgb {
    conv: ModConv,
    bias: Vec<f32>,
}

/// A StyleGAN2 generator (rosinality's layout).
#[derive(Debug, Clone)]
pub struct StyleGan2 {
    pub size: usize,
    pub style_dim: usize,
    pub n_mlp: usize,
    mapping: Vec<(Vec<f32>, Vec<f32>)>,
    lr_mul: f32,
    input: Chw,
    conv1: StyledConv,
    to_rgb1: ToRgb,
    convs: Vec<StyledConv>,
    to_rgbs: Vec<ToRgb>,
    blur: Vec<f32>,
    kn: usize,
    /// The mean mapped latent (from the checkpoint's `latent_avg`, else measured).
    pub w_avg: Vec<f32>,
    pub w_avg_from_file: bool,
    pub params: usize,
    pub origin: String,
}

/// What a StyleGAN2 pass records: the mapped latent, and per resolution the features and the
/// running RGB picture.
#[derive(Debug, Clone, Default)]
pub struct SgTrace {
    pub w: Vec<f32>,
    pub stages: Vec<Stage>,
    pub rgb: Vec<Stage>,
}

impl StyleGan2 {
    pub fn n_latent(&self) -> usize {
        let log = self.size.trailing_zeros() as usize;
        log * 2 - 2
    }

    /// The mapping network: z → w.
    pub fn map(&self, z: &[f32]) -> Vec<f32> {
        let ms = (z.iter().map(|v| v * v).sum::<f32>() / z.len() as f32 + 1e-8).sqrt();
        let mut x: Vec<f32> = z.iter().map(|v| v / ms).collect();
        let scale = (1.0 / (self.style_dim as f32).sqrt()) * self.lr_mul;
        for (w, b) in &self.mapping {
            let y = matvec(w, None, &x, self.style_dim);
            x = y.iter().zip(b).map(|(v, b)| leaky(v * scale + b * self.lr_mul, 0.2) * std::f32::consts::SQRT_2).collect();
        }
        x
    }

    /// Truncate towards the mean latent: w̄ + ψ (w − w̄).
    pub fn truncate(&self, w: &[f32], psi: f32) -> Vec<f32> {
        w.iter().zip(&self.w_avg).map(|(w, a)| a + psi * (w - a)).collect()
    }

    fn styled(&self, l: &StyledConv, x: &Chw, w: &[f32], noise: Option<&Chw>) -> Chw {
        let mut y = l.conv.forward(x, w, &self.blur, self.kn);
        let hw = y.h * y.w;
        let nz = noise.or(l.noise.as_ref());
        for c in 0..y.c {
            for p in 0..hw {
                let n = nz.map_or(0.0, |n| n.data[p % n.data.len().max(1)]);
                let v = y.data[c * hw + p] + l.noise_w * n + l.bias[c];
                y.data[c * hw + p] = leaky(v, 0.2) * std::f32::consts::SQRT_2;
            }
        }
        y
    }

    fn rgb(&self, t: &ToRgb, x: &Chw, w: &[f32], skip: Option<&Chw>) -> Chw {
        let mut y = t.conv.forward(x, w, &self.blur, self.kn);
        let hw = y.h * y.w;
        for c in 0..3 {
            for v in &mut y.data[c * hw..(c + 1) * hw] {
                *v += t.bias[c];
            }
        }
        if let Some(s) = skip {
            let k4: Vec<f32> = self.blur.iter().map(|v| v * 4.0).collect();
            let p = self.kn as isize - 2;
            let pad0 = (p + 1) / 2 + 1;
            let pad1 = p / 2;
            let up = upfirdn2d(s, &k4, self.kn, self.kn, 2, 1, [pad0, pad1, pad0, pad1]);
            for (a, b) in y.data.iter_mut().zip(&up.data) {
                *a += b;
            }
        }
        y
    }

    /// Synthesis from per-layer latents (`n_latent` of them; one repeated for no style mixing).
    /// `noise` overrides the stored noise buffers per layer.
    pub fn synthesize(&self, ws: &[Vec<f32>], noise: Option<&[Chw]>, trace: bool) -> (Chw, SgTrace) {
        let lat = |i: usize| &ws[i.min(ws.len() - 1)];
        let nz = |i: usize| noise.and_then(|n| n.get(i));
        let mut tr = SgTrace { w: lat(0).clone(), ..Default::default() };
        let mut out = self.styled(&self.conv1, &self.input, lat(0), nz(0));
        let n = out.c;
        crate::inner::planes(0, &mut out.data, n);
        let mut skip = self.rgb(&self.to_rgb1, &out, lat(1), None);
        if trace {
            tr.stages.push(Stage { name: "conv1 (4×4)".into(), map: out.clone() });
            tr.rgb.push(Stage { name: "to_rgb1".into(), map: skip.clone() });
        }
        let mut i = 1;
        for (j, t) in self.to_rgbs.iter().enumerate() {
            out = self.styled(&self.convs[2 * j], &out, lat(i), nz(2 * j + 1));
            out = self.styled(&self.convs[2 * j + 1], &out, lat(i + 1), nz(2 * j + 2));
            let n = out.c;
            crate::inner::planes(j + 1, &mut out.data, n);
            skip = self.rgb(t, &out, lat(i + 2), Some(&skip));
            if trace {
                tr.stages.push(Stage { name: format!("convs.{}–{} ({}×{})", 2 * j, 2 * j + 1, out.h, out.w), map: out.clone() });
                tr.rgb.push(Stage { name: format!("to_rgbs.{j}"), map: skip.clone() });
            }
            i += 2;
        }
        (skip, tr)
    }

    /// z → picture with truncation ψ (1 = none).
    pub fn generate(&self, z: &[f32], psi: f32, trace: bool) -> (Chw, SgTrace) {
        let w = self.map(z);
        let w = if psi < 1.0 { self.truncate(&w, psi) } else { w };
        let (img, mut tr) = self.synthesize(std::slice::from_ref(&w), None, trace);
        tr.w = w;
        (img, tr)
    }

    pub fn has_noise_buffers(&self) -> bool {
        self.conv1.noise.is_some()
    }
}

/// Whether tensor names are rosinality's StyleGAN2 generator (`style.1.weight`, `convs.0.conv.modulation.weight`, `to_rgbs.0…`).
pub fn sg2_prefix(src: &dyn Source) -> Option<String> {
    for p in ["g_ema.", "", "g.", "module."] {
        if src.tensors().iter().any(|t| t.name == format!("{p}conv1.conv.modulation.weight")) && src.tensors().iter().any(|t| t.name == format!("{p}input.input")) {
            return Some(p.to_string());
        }
    }
    None
}

pub fn open_stylegan2(src: &dyn Source, origin: &str) -> Result<StyleGan2> {
    let pre = sg2_prefix(src).ok_or_else(|| Error::new("not a rosinality StyleGAN2 generator"))?;
    let shape = |n: &str| src.tensors().iter().find(|t| t.name == format!("{pre}{n}")).map(|t| t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>());
    let read = |n: &str| -> Result<Vec<f32>> { Ok(src.read(&format!("{pre}{n}"))?.data) };
    let style_dim = shape("conv1.conv.modulation.weight").map_or(0, |s| s[1]);
    let mut mapping = Vec::new();
    let mut i = 1;
    while shape(&format!("style.{i}.weight")).is_some() {
        mapping.push((read(&format!("style.{i}.weight"))?, read(&format!("style.{i}.bias"))?));
        i += 1;
    }
    let mut params = 0usize;
    let modconv = |p: &str, demod: bool, up: bool| -> Result<ModConv> {
        let s = shape(&format!("{p}.weight")).ok_or_else(|| Error::new(format!("no {p}.weight")))?;
        let (cout, cin, k) = (s[1], s[2], s[3]);
        let scale = 1.0 / ((cin * k * k) as f32).sqrt();
        let w: Vec<f32> = read(&format!("{p}.weight"))?.iter().map(|v| v * scale).collect();
        let ms = shape(&format!("{p}.modulation.weight")).unwrap();
        Ok(ModConv { w, cin, cout, k, mod_w: read(&format!("{p}.modulation.weight"))?, mod_b: read(&format!("{p}.modulation.bias"))?, mod_scale: 1.0 / (ms[1] as f32).sqrt(), demod, up })
    };
    let noise_buf = |idx: usize| -> Option<Chw> {
        let s = shape(&format!("noises.noise_{idx}"))?;
        Some(Chw::new(1, s[2], s[3], read(&format!("noises.noise_{idx}")).ok()?))
    };
    let styled = |p: &str, up: bool, nidx: usize| -> Result<StyledConv> {
        Ok(StyledConv { conv: modconv(&format!("{p}.conv"), true, up)?, noise_w: read(&format!("{p}.noise.weight"))?[0], bias: read(&format!("{p}.activate.bias"))?, noise: noise_buf(nidx) })
    };
    let to_rgb = |p: &str| -> Result<ToRgb> { Ok(ToRgb { conv: modconv(&format!("{p}.conv"), false, false)?, bias: read(&format!("{p}.bias"))? }) };
    let ins = shape("input.input").unwrap();
    let input = Chw::new(ins[1], ins[2], ins[3], read("input.input")?);
    let conv1 = styled("conv1", false, 0)?;
    let to_rgb1 = to_rgb("to_rgb1")?;
    let mut convs = Vec::new();
    let mut to_rgbs = Vec::new();
    let mut j = 0;
    while shape(&format!("to_rgbs.{j}.bias")).is_some() {
        convs.push(styled(&format!("convs.{}", 2 * j), true, 2 * j + 1)?);
        convs.push(styled(&format!("convs.{}", 2 * j + 1), false, 2 * j + 2)?);
        to_rgbs.push(to_rgb(&format!("to_rgbs.{j}"))?);
        j += 1;
    }
    for t in src.tensors() {
        if t.name.starts_with(&pre) && !t.name.contains("noises.") && !t.name.ends_with("kernel") {
            params += t.shape.iter().product::<u64>() as usize;
        }
    }
    let kern = if shape("convs.0.conv.blur.kernel").is_some() { read("convs.0.conv.blur.kernel")? } else { make_kernel(&[1.0, 3.0, 3.0, 1.0]) };
    let kn = (kern.len() as f64).sqrt() as usize;
    // The blur buffer is stored already scaled (×4 for the upsampling blur): normalise to sum 1.
    let ks: f32 = kern.iter().sum();
    let blur: Vec<f32> = kern.iter().map(|v| v / ks).collect();
    let size = 4 << to_rgbs.len();
    let mut g = StyleGan2 { size, style_dim, n_mlp: mapping.len(), mapping, lr_mul: 0.01, input, conv1, to_rgb1, convs, to_rgbs, blur, kn, w_avg: vec![0.0; style_dim], w_avg_from_file: false, params, origin: origin.into() };
    let avg = ["latent_avg", "mean_latent"].iter().find_map(|n| src.tensors().iter().find(|t| t.name == *n).and_then(|t| src.read(&t.name).ok()).map(|t| t.data));
    if let Some(a) = avg.filter(|a| a.len() == style_dim) {
        g.w_avg = a;
        g.w_avg_from_file = true;
    } else {
        // rosinality's mean_latent(4096), with ModelDive's seeded generator.
        let mut rng = crate::sd_rng::TorchGen::new(0);
        let n = 4096;
        let mut acc = vec![0f32; style_dim];
        let zs = rng.randn(n * style_dim);
        for k in 0..n {
            let w = g.map(&zs[k * style_dim..(k + 1) * style_dim]);
            for (a, v) in acc.iter_mut().zip(&w) {
                *a += v / n as f32;
            }
        }
        g.w_avg = acc;
    }
    Ok(g)
}
