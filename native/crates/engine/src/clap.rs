//! CLAP (transformers `ClapModel`, LAION `clap-htsat-*`): contrastive audio–text embeddings.
//!
//! Audio side (HTSAT): 48 kHz audio, padded / repeated to 10 s (`ClapFeatureExtractor`), a
//! 64-band log-mel spectrogram in dB (1024-point Hann STFT every 480 samples; Slaney filters
//! for `rand_trunc`, HTK for `fusion`), a batch norm per mel band, the 1001 frames stretched
//! to 1024 (bicubic, corners aligned) and folded into a 256 × 256 picture (four 256-frame
//! strips of 64 bands stacked), then a Swin transformer (4 × 4 patches, 8 × 8 windows) whose
//! final cells are averaged. Fused checkpoints (`enable_fusion`) also see three local copies of
//! the mel through a strided convolution, mixed with the global patches by an attentional
//! feature-fusion block before the patch norm.
//!
//! Text side: RoBERTa (our encoder runner, on the `text_model.` weights), the first token
//! through the pooler (dense + tanh). Both sides go through a two-layer ReLU projection and are
//! L2-normalised; similarity is the cosine times `exp(logit_scale_a)`.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source, TensorInfo};

use crate::bb_swin::Swin;
use crate::encoder::Encoder;
use crate::linear::Linear;
use crate::sd_nn::Map;

/// A checkpoint seen under other names: each rule maps a prefix we ask for to the prefix the
/// file uses.
pub struct Renamed<'a> {
    inner: &'a dyn Source,
    rules: Vec<(String, String)>,
    tensors: Vec<TensorInfo>,
}

impl<'a> Renamed<'a> {
    pub fn new(inner: &'a dyn Source, rules: &[(&str, &str)]) -> Renamed<'a> {
        let rules: Vec<(String, String)> = rules.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let tensors = inner.tensors().iter().filter_map(|t| rules.iter().find_map(|(ours, real)| t.name.strip_prefix(real.as_str()).map(|rest| TensorInfo { name: format!("{ours}{rest}"), ..t.clone() }))).collect();
        Renamed { inner, rules, tensors }
    }

    fn real(&self, name: &str) -> String {
        self.rules.iter().find_map(|(ours, real)| name.strip_prefix(ours.as_str()).map(|rest| format!("{real}{rest}"))).unwrap_or_else(|| name.to_string())
    }
}

impl Source for Renamed<'_> {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        self.inner.read_range(&self.real(name), start, count)
    }
    fn mapped(&self, name: &str) -> Option<modeldive_core::map::Mapped> {
        self.inner.mapped(&self.real(name))
    }
}

/// An eval-mode batch norm folded to `x · scale + shift` per channel.
struct Bn {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Bn {
    fn load(s: &dyn Source, p: &str) -> Result<Bn> {
        let v = |n: &str| crate::linear::vector(s, &format!("{p}.{n}"));
        let (w, b, m, var) = (v("weight")?, v("bias")?, v("running_mean")?, v("running_var")?);
        let scale: Vec<f32> = w.iter().zip(&var).map(|(w, v)| w / (v + 1e-5).sqrt()).collect();
        let shift = b.iter().zip(&m).zip(&scale).map(|((b, m), s)| b - m * s).collect();
        Ok(Bn { scale, shift })
    }
    /// Channel-last rows of `scale.len()` values.
    fn apply(&self, x: &mut [f32]) {
        let c = self.scale.len();
        for row in x.chunks_mut(c) {
            for ((v, s), b) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                *v = *v * s + b;
            }
        }
    }
}

/// conv 1×1 → BN → ReLU → conv 1×1 → BN (channel-last rows).
struct Squeeze {
    a: Linear,
    bn_a: Bn,
    b: Linear,
    bn_b: Bn,
}

impl Squeeze {
    fn load(s: &dyn Source, p: &str, first: usize) -> Result<Squeeze> {
        let lin = |i: usize| Linear::load(s, &format!("{p}.{i}.weight"), Some(&format!("{p}.{i}.bias")));
        Ok(Squeeze { a: lin(first)?, bn_a: Bn::load(s, &format!("{p}.{}", first + 1))?, b: lin(first + 3)?, bn_b: Bn::load(s, &format!("{p}.{}", first + 4))? })
    }
    fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.a.forward(x, n);
        self.bn_a.apply(&mut h);
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        let mut o = self.b.forward(&h, n);
        self.bn_b.apply(&mut o);
        o
    }
}

/// The fused path: three local mel copies through a (4, 12)-strided convolution, mixed into
/// the global patches by attentional feature fusion.
struct Fusion {
    mel_conv: Linear,
    kh: usize,
    kw: usize,
    local: Squeeze,
    global: Squeeze,
}

pub struct Clap {
    pub folder: PathBuf,
    swin: Swin,
    batch_norm: Bn,
    fusion: Option<Fusion>,
    audio_proj: (Linear, Linear),
    pub text: Encoder,
    pooler: Linear,
    text_proj: (Linear, Linear),
    pub logit_scale_a: f32,
    pub logit_scale_t: f32,
    pub sample_rate: u32,
    pub hop: usize,
    pub n_fft: usize,
    pub mels: usize,
    pub max_samples: usize,
    pub spec_size: usize,
    /// "repeatpad", "repeat" or "pad".
    pub padding: String,
    /// "fusion" (HTK filters, four channels) or "rand_trunc" (Slaney filters, one channel).
    pub truncation: String,
    filters: Vec<f64>,
    pub embed_dim: usize,
}

/// The mel input of one clip: `channels × frames × mels` dB values.
pub struct Features {
    pub channels: usize,
    pub frames: usize,
    pub mels: usize,
    pub data: Vec<f32>,
    /// The clip was cut to the model's 10 s (its first 10 s are read).
    pub cut: bool,
}

/// One audio pass: the normalised embedding and what the views show.
pub struct AudioOut {
    pub embedding: Vec<f32>,
    pub features: Features,
    /// Cell-feature sizes after the last block of every stage (`h × w` each).
    pub stages: Vec<(usize, usize, Vec<f32>)>,
    pub seconds: f64,
}

fn hz_to_mel(f: f64, htk: bool) -> f64 {
    if htk {
        return 2595.0 * (1.0 + f / 700.0).log10();
    }
    let (f_sp, min_log_hz, min_log_mel, log_step) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / log_step
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64, htk: bool) -> f64 {
    if htk {
        return 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    }
    let (f_sp, min_log_hz, min_log_mel, log_step) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * ((m - min_log_mel) * log_step).exp()
    } else {
        m * f_sp
    }
}

/// transformers `mel_filter_bank`: `mels × freqs`, triangular; Slaney area norm unless `htk`.
pub fn mel_filter_bank(freqs: usize, mels: usize, fmin: f64, fmax: f64, sample_rate: f64, htk: bool) -> Vec<f64> {
    let (lo, hi) = (hz_to_mel(fmin, htk), hz_to_mel(fmax, htk));
    let edges: Vec<f64> = (0..mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (mels + 1) as f64, htk)).collect();
    let fft: Vec<f64> = (0..freqs).map(|i| i as f64 * (sample_rate / 2.0) / (freqs - 1) as f64).collect();
    let mut out = vec![0f64; mels * freqs];
    for b in 0..mels {
        let enorm = if htk { 1.0 } else { 2.0 / (edges[b + 2] - edges[b]) };
        for (k, &f) in fft.iter().enumerate() {
            let down = (f - edges[b]) / (edges[b + 1] - edges[b]);
            let up = (edges[b + 2] - f) / (edges[b + 2] - edges[b + 1]);
            out[b * freqs + k] = down.min(up).max(0.0) * enorm;
        }
    }
    out
}

/// In-place radix-2 complex FFT (`re`, `im` of a power-of-two length).
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// Log-mel in dB, `frames × mels`: centred frames (reflect padding), periodic Hann window,
/// power spectrum, filters, `10 · log10(max(x, 1e-10))`.
pub fn log_mel_db(samples: &[f32], n_fft: usize, hop: usize, filters: &[f64], mels: usize) -> Vec<f32> {
    let freqs = n_fft / 2 + 1;
    let pad = n_fft / 2;
    let len = samples.len();
    let at = |i: isize| -> f64 {
        if len == 1 {
            return samples[0] as f64;
        }
        let mut j = i;
        while j < 0 || j as usize >= len {
            j = if j < 0 { -j } else { 2 * (len as isize - 1) - j };
        }
        samples[j as usize] as f64
    };
    let frames = 1 + len / hop;
    let window: Vec<f64> = (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos()).collect();
    let mut out = vec![0f32; frames * mels];
    let chunks: Vec<(usize, usize)> = (0..frames).step_by(64).map(|f| (f, (f + 64).min(frames))).collect();
    let parts: Vec<std::sync::Mutex<Vec<f32>>> = (0..chunks.len()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    crate::pool::run(chunks.len(), |ci| {
        let (f0, f1) = chunks[ci];
        let mut part = vec![0f32; (f1 - f0) * mels];
        let (mut re, mut im) = (vec![0f64; n_fft], vec![0f64; n_fft]);
        let mut power = vec![0f64; freqs];
        for f in f0..f1 {
            for i in 0..n_fft {
                re[i] = at((f * hop + i) as isize - pad as isize) * window[i];
                im[i] = 0.0;
            }
            fft(&mut re, &mut im);
            for k in 0..freqs {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            for b in 0..mels {
                let row = &filters[b * freqs..(b + 1) * freqs];
                let m: f64 = row.iter().zip(&power).map(|(a, p)| a * p).sum();
                part[(f - f0) * mels + b] = (10.0 * m.max(1e-10).log10()) as f32;
            }
        }
        *parts[ci].lock().unwrap_or_else(|e| e.into_inner()) = part;
    });
    for (ci, part) in parts.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).enumerate() {
        let f0 = chunks[ci].0;
        out[f0 * mels..f0 * mels + part.len()].copy_from_slice(&part);
    }
    out
}

/// torch `interpolate(mode="bicubic", align_corners=True)` of `rows × width` along rows.
fn bicubic_rows(x: &[f32], rows: usize, width: usize, out_rows: usize) -> Vec<f32> {
    let a = -0.75f32;
    let cc1 = |t: f32| ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let cc2 = |t: f32| ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a;
    let scale = if out_rows > 1 { (rows - 1) as f32 / (out_rows - 1) as f32 } else { 0.0 };
    let mut out = vec![0f32; out_rows * width];
    for o in 0..out_rows {
        let real = scale * o as f32;
        let i0 = real.floor();
        let t = real - i0;
        let w = [cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2(2.0 - t)];
        let i0 = i0 as isize;
        for (k, wk) in w.iter().enumerate() {
            let src = (i0 - 1 + k as isize).clamp(0, rows as isize - 1) as usize;
            let (dst, s) = (&mut out[o * width..(o + 1) * width], &x[src * width..(src + 1) * width]);
            for (d, v) in dst.iter_mut().zip(s) {
                *d += wk * v;
            }
        }
    }
    out
}

fn proj(s: &dyn Source, p: &str) -> Result<(Linear, Linear)> {
    let l = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
    Ok((l("linear1")?, l("linear2")?))
}

fn project(p: &(Linear, Linear), x: &[f32]) -> Vec<f32> {
    let mut h = p.0.forward(x, 1);
    h.iter_mut().for_each(|v| *v = v.max(0.0));
    crate::clip::normalized(&p.1.forward(&h, 1))
}

fn read_json(path: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

pub fn supports(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("clap")
}

impl Clap {
    pub fn open(path: &Path) -> Result<Clap> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Clap::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json) -> Result<Clap> {
        if !supports(c) {
            bail!("Not a CLAP model");
        }
        let (Some(ac), Some(tc)) = (c.get("audio_config"), c.get("text_config")) else { bail!("CLAP config without its audio and text parts") };
        let int = |j: &Json, k: &str, d: usize| j.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let e = "audio_model.audio_encoder.";
        let fusion_on = ac.get("enable_fusion").and_then(Json::as_bool).unwrap_or(false);
        if fusion_on && ac.get("fusion_type").and_then(Json::as_str).is_some_and(|t| t != "aff_2d") {
            bail!("CLAP fusion of type {:?} is not supported (only the attentional 2-D fusion)", ac.get("fusion_type"));
        }
        let renamed = Renamed::new(s, &[("embeddings.patch_embeddings.projection.", &format!("{e}patch_embed.proj.")), ("embeddings.norm.", &format!("{e}patch_embed.norm.")), ("encoder.layers.", &format!("{e}layers.")), ("layernorm.", &format!("{e}norm."))]);
        let mut sc = ac.clone();
        sc.insert("image_size", int(ac, "spec_size", 256) as i64);
        let swin = Swin::hf(&renamed, &sc, false)?;
        let fusion = if fusion_on {
            let info = s.info(&format!("{e}patch_embed.mel_conv2d.weight"))?;
            let (kh, kw) = (info.shape.get(2).copied().unwrap_or(4) as usize, info.shape.get(3).copied().unwrap_or(12) as usize);
            let f = format!("{e}patch_embed.fusion_model.");
            Some(Fusion {
                mel_conv: Linear::load(s, &format!("{e}patch_embed.mel_conv2d.weight"), Some(&format!("{e}patch_embed.mel_conv2d.bias")))?,
                kh,
                kw,
                local: Squeeze::load(s, &format!("{f}local_att"), 0)?,
                global: Squeeze::load(s, &format!("{f}global_att"), 1)?,
            })
        } else {
            None
        };
        // The text tower: RoBERTa under `text_model.`.
        let text_src = crate::musicgen::Prefixed::new(s, "text_model.");
        let mut tcfg = tc.clone();
        tcfg.insert("model_type", "roberta");
        let text = Encoder::from_source(&text_src, folder.clone(), &tcfg, None)?;
        let pooler = Linear::load(s, "text_model.pooler.dense.weight", Some("text_model.pooler.dense.bias"))?;
        let pre = read_json(&folder.join("preprocessor_config.json")).unwrap_or_else(Json::object);
        let pf = |k: &str, d: f64| pre.get(k).and_then(Json::as_f64).unwrap_or(d);
        let ps = |k: &str, d: &str| pre.get(k).and_then(Json::as_str).unwrap_or(d).to_string();
        let sample_rate = pf("sampling_rate", 48000.0) as u32;
        let n_fft = pf("fft_window_size", 1024.0) as usize;
        let mels = pf("feature_size", int(ac, "num_mel_bins", 64) as f64) as usize;
        let truncation = ps("truncation", if fusion_on { "fusion" } else { "rand_trunc" });
        let filters = mel_filter_bank(n_fft / 2 + 1, mels, pf("frequency_min", 0.0), pf("frequency_max", 14000.0), sample_rate as f64, truncation == "fusion");
        let audio_proj = proj(s, "audio_projection")?;
        let embed_dim = audio_proj.1.rows;
        let scalar = |n: &str| crate::linear::vector(s, n).ok().and_then(|v| v.first().copied()).unwrap_or((1.0f32 / 0.07).ln());
        Ok(Clap {
            batch_norm: Bn::load(s, &format!("{e}batch_norm"))?,
            swin,
            fusion,
            audio_proj,
            text,
            pooler,
            text_proj: proj(s, "text_projection")?,
            logit_scale_a: scalar("logit_scale_a"),
            logit_scale_t: scalar("logit_scale_t"),
            sample_rate,
            hop: pf("hop_length", 480.0) as usize,
            n_fft,
            mels,
            max_samples: pf("max_length_s", 10.0) as usize * sample_rate as usize,
            spec_size: int(ac, "spec_size", 256),
            padding: ps("padding", "repeatpad"),
            truncation,
            filters,
            embed_dim,
            folder,
        })
    }

    pub fn fused(&self) -> bool {
        self.fusion.is_some()
    }

    pub fn depths(&self) -> Vec<usize> {
        self.swin.depths()
    }

    pub fn layer_count(&self) -> usize {
        self.swin.depths().iter().sum::<usize>() + self.text.layers()
    }

    /// `ClapFeatureExtractor` for one clip at the model's rate. Clips longer than 10 s are cut
    /// to their first 10 s (transformers takes a random crop, or random fused crops).
    pub fn features(&self, samples: &[f32]) -> Features {
        let max = self.max_samples;
        let cut = samples.len() > max;
        let mut wave: Vec<f32> = samples[..samples.len().min(max)].to_vec();
        if wave.is_empty() {
            wave.push(0.0);
        }
        if wave.len() < max {
            let n = wave.len();
            match self.padding.as_str() {
                "repeat" => wave = wave.iter().copied().cycle().take(n * (max / n + 1)).take(max).collect(),
                "repeatpad" => wave = wave.iter().copied().cycle().take(n * (max / n)).collect(),
                _ => {}
            }
            wave.resize(max, 0.0);
        }
        let mel = log_mel_db(&wave, self.n_fft, self.hop, &self.filters, self.mels);
        let frames = mel.len() / self.mels;
        let channels = if self.truncation == "fusion" { 4 } else { 1 };
        let mut data = Vec::with_capacity(channels * mel.len());
        for _ in 0..channels {
            data.extend_from_slice(&mel);
        }
        Features { channels, frames, mels: self.mels, data, cut }
    }

    /// The audio embedding (normalised) of samples at `sample_rate`.
    pub fn audio(&self, samples: &[f32], mut on_block: impl FnMut(usize, usize)) -> Result<AudioOut> {
        let t0 = std::time::Instant::now();
        let features = self.features(samples);
        let (ch, frames, mels) = (features.channels, features.frames, features.mels);
        let spec = self.spec_size;
        let ratio = (spec / mels).max(1);
        let (width, height) = (spec * ratio, spec / ratio);
        if frames > width || mels > height {
            bail!("The mel ({frames} × {mels}) is larger than this model's {width} × {height} input");
        }
        if mels != height {
            bail!("This CLAP expects {height} mel bands, the features have {mels}");
        }
        // Batch norm per band, frames stretched to `width`, folded to spec × spec.
        let mut imgs = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut x = features.data[c * frames * mels..(c + 1) * frames * mels].to_vec();
            self.batch_norm.apply(&mut x);
            let x = if frames < width { bicubic_rows(&x, frames, mels, width) } else { x };
            let strip = width / ratio;
            let mut img = vec![0f32; spec * spec];
            for r in 0..ratio {
                for f in 0..mels {
                    for t in 0..strip {
                        img[(r * mels + f) * strip + t] = x[(r * strip + t) * mels + f];
                    }
                }
            }
            imgs.push(img);
        }
        let mut map = self.swin.project(&imgs[0], spec, spec)?;
        if let Some(fu) = &self.fusion {
            self.fuse(fu, &mut map, &imgs[1..], spec)?;
        }
        self.swin.norm_stem(&mut map);
        let total: usize = self.swin.depths().iter().sum();
        let mut done = 0;
        let mut stages = Vec::new();
        let depths = self.swin.depths();
        let ends: Vec<usize> = depths.iter().scan(0, |a, d| {
            *a += d;
            Some(*a)
        }).collect();
        let (_, pooled, _) = self.swin.run(map, None, &mut |r| {
            done += 1;
            on_block(done, total);
            if ends.contains(&done) {
                stages.push((r.h, r.w, r.norms));
            }
        })?;
        let embedding = project(&self.audio_proj, &pooled);
        Ok(AudioOut { embedding, features, stages, seconds: t0.elapsed().as_secs_f64() })
    }

    fn fuse(&self, fu: &Fusion, map: &mut Map, locals: &[Vec<f32>], spec: usize) -> Result<()> {
        let (kh, kw) = (fu.kh, fu.kw);
        let (gh, gw) = (spec / kh, spec / kw);
        let c = map.c;
        if fu.mel_conv.rows != c || gh != map.h {
            bail!("CLAP fusion sizes do not match the patch grid");
        }
        // local[y][x] (x = copy · gw + column), zero beyond, channel-last.
        let mut local = vec![0f32; map.h * map.w * c];
        for (li, img) in locals.iter().enumerate() {
            let mut patches = vec![0f32; gh * gw * kh * kw];
            for y in 0..gh {
                for x in 0..gw {
                    let dst = &mut patches[(y * gw + x) * kh * kw..(y * gw + x + 1) * kh * kw];
                    for dy in 0..kh {
                        dst[dy * kw..(dy + 1) * kw].copy_from_slice(&img[(y * kh + dy) * spec + x * kw..(y * kh + dy) * spec + x * kw + kw]);
                    }
                }
            }
            let out = fu.mel_conv.forward(&patches, gh * gw);
            for y in 0..gh {
                for x in 0..gw {
                    let col = li * gw + x;
                    if col < map.w {
                        local[(y * map.w + col) * c..(y * map.w + col + 1) * c].copy_from_slice(&out[(y * gw + x) * c..(y * gw + x + 1) * c]);
                    }
                }
            }
        }
        let n = map.h * map.w;
        let sum: Vec<f32> = map.data.iter().zip(&local).map(|(a, b)| a + b).collect();
        let l = fu.local.forward(&sum, n);
        let mean: Vec<f32> = (0..c).map(|k| (0..n).map(|i| sum[i * c + k]).sum::<f32>() / n as f32).collect();
        let g = fu.global.forward(&mean, 1);
        for i in 0..n {
            for k in 0..c {
                let w = 1.0 / (1.0 + (-(l[i * c + k] + g[k])).exp());
                let (x, r) = (map.data[i * c + k], local[i * c + k]);
                map.data[i * c + k] = 2.0 * x * w + 2.0 * r * (1.0 - w);
            }
        }
        Ok(())
    }

    /// A text's embedding (normalised) and its token ids.
    pub fn text_embed(&self, text: &str) -> Result<(Vec<f32>, Vec<u32>)> {
        let pass = self.text.forward(text, None, false)?;
        let last = pass.states.last().map_or(&[][..], Vec::as_slice);
        let d = self.text.hidden;
        if last.len() < d {
            bail!("The text gave no tokens");
        }
        let mut cls = self.pooler.forward(&last[..d], 1);
        cls.iter_mut().for_each(|v| *v = v.tanh());
        Ok((project(&self.text_proj, &cls), pass.encoding.ids))
    }

    /// Audio-to-text logits (`logits_per_audio`): cosine × exp(logit_scale_a).
    pub fn logit(&self, audio: &[f32], text: &[f32]) -> f32 {
        crate::clip::dot(audio, text) * self.logit_scale_a.exp()
    }

    /// Zero-shot classification: each label through `template` (`{}` = the label), softmax of
    /// the logits. Returns (label, logit, probability) in the labels' order.
    pub fn zero_shot(&self, audio: &[f32], labels: &[String], template: &str) -> Result<Vec<(String, f32, f32)>> {
        let mut logits = Vec::new();
        for l in labels {
            let text = if template.contains("{}") { template.replace("{}", l) } else { l.clone() };
            logits.push(self.logit(audio, &self.text_embed(&text)?.0));
        }
        let p = crate::model::softmax_vec(&logits);
        Ok(labels.iter().cloned().zip(logits).zip(p).map(|((l, g), p)| (l, g, p)).collect())
    }

    pub fn describe(&self) -> String {
        format!("CLAP · HTSAT {:?}{} + RoBERTa {} layers → {}", self.swin.depths(), if self.fused() { " (fused)" } else { "" }, self.text.layers(), self.embed_dim)
    }
}

pub fn open(path: &Path) -> Result<Clap> {
    Clap::open(path)
}
