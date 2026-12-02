//! Runs of a GAN or normalising flow that the Generate view's GAN / flow mode, the Live style
//! and the Tutorial share: a grid of samples from consecutive seeds, one sample's path through
//! the network (StyleGAN2: the mapped latent and the picture at every resolution; DCGAN: every
//! layer; Glow: every flow step from data to noise, with its log-determinant), principal latent
//! directions from sampled latents, and a flow's encoding of a picture (exact log-likelihood, bits
//! per dimension, reconstruction). RealNVP's 2-D samples are drawn as point clouds.

use std::sync::Arc;

use modeldive_engine::flow::bits_per_dim;
use modeldive_engine::gen::{lerp, principal_directions, slerp, to_rgba, Gen, Model};
use modeldive_engine::gen_nn::Chw;

/// An RGBA picture.
#[derive(Debug, Clone, Default)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

impl Picture {
    pub fn png(&self) -> Vec<u8> {
        modeldive_ui::png::encode(&self.px, self.w, self.h)
    }
}

/// One point on a sample's path through the network.
#[derive(Debug, Clone)]
pub struct Stage {
    pub name: String,
    pub pic: Picture,
    /// Channels × height × width of the activation shown.
    pub shape: (usize, usize, usize),
    /// A flow step's log-determinant.
    pub logdet: Option<f64>,
    /// StyleGAN2: the picture so far (ToRGB skip sum) rather than features.
    pub rgb: bool,
}

/// A flow's encoding of one picture (or of 2-D points for RealNVP).
#[derive(Debug, Clone)]
pub struct Encoding {
    pub source: String,
    pub input: Picture,
    pub latent: Picture,
    pub recon: Picture,
    pub log_px: f64,
    pub bpd: Option<f64>,
    pub recon_err: f32,
    /// (layer, log-det) in the order applied.
    pub logdets: Vec<(String, f64)>,
    pub dims: usize,
}

#[derive(Debug, Clone)]
pub struct GenRun {
    pub summary: String,
    pub family: String,
    pub flow: bool,
    pub tabular: bool,
    pub seed: u64,
    pub psi: f32,
    pub image: Picture,
    pub stages: Vec<Stage>,
    pub grid: Vec<Picture>,
    /// Principal directions (unit vectors) with their spread, in `space`.
    pub dirs: Vec<(Vec<f32>, f32)>,
    pub space: &'static str,
    pub ms_per_image: f64,
    pub encoding: Option<Encoding>,
    /// StyleGAN2 mapping: z (first 32 values), w (first 32 values), mapping layer count.
    pub mapping: Option<(Vec<f32>, Vec<f32>, usize)>,
    pub latent_dim: usize,
    pub params: usize,
}

/// A feature map as a heat picture: mean |activation| over channels, normalised.
pub fn heat_of(x: &Chw) -> Picture {
    let hw = x.h * x.w;
    let mut m = vec![0f32; hw];
    for c in 0..x.c {
        for p in 0..hw {
            m[p] += x.data[c * hw + p].abs() / x.c as f32;
        }
    }
    let top = m.iter().cloned().fold(1e-9, f32::max);
    let px = m
        .iter()
        .map(|v| {
            let t = (v / top).clamp(0.0, 1.0);
            let (r, g, b) = (13.0 + t * (242.0 - 13.0), 15.0 + t * (209.0 - 15.0), 19.0 + t * (75.0 - 19.0));
            0xff00_0000 | ((r as u32) << 16) | ((g as u32) << 8) | b as u32
        })
        .collect();
    Picture { w: x.w, h: x.h, px }
}

/// 2-D points as a density picture over a fixed square.
pub fn scatter(points: &[[f32; 2]], extent: f32, side: usize, colour: (u8, u8, u8)) -> Picture {
    let mut acc = vec![0f32; side * side];
    for p in points {
        let x = ((p[0] / extent * 0.5 + 0.5) * side as f32) as isize;
        let y = ((0.5 - p[1] / extent * 0.5) * side as f32) as isize;
        if x >= 0 && y >= 0 && (x as usize) < side && (y as usize) < side {
            acc[y as usize * side + x as usize] += 1.0;
        }
    }
    let top = acc.iter().cloned().fold(1.0, f32::max);
    let px = acc
        .iter()
        .map(|&v| {
            if v == 0.0 {
                0xff0d_0f13
            } else {
                let t = (0.35 + 0.65 * (v / top).sqrt()).min(1.0);
                0xff00_0000 | (((colour.0 as f32 * t) as u32) << 16) | (((colour.1 as f32 * t) as u32) << 8) | (colour.2 as f32 * t) as u32
            }
        })
        .collect();
    Picture { w: side, h: side, px }
}

pub fn picture_of(g: &Gen, x: &Chw) -> Picture {
    Picture { w: x.w, h: x.h, px: to_rgba(x, g.range()) }
}

/// The latent space the sliders move in: StyleGAN2's w (mapped), else z.
pub fn space(g: &Gen) -> &'static str {
    if matches!(g.model, Model::StyleGan2(_)) {
        "w"
    } else {
        "z"
    }
}

/// A picture from a latent in `space` (w for StyleGAN2: truncation applies on top).
pub fn render(g: &Gen, latent: &[f32], psi: f32, temperature: f32, in_w: bool) -> Result<Picture, String> {
    if let Model::RealNvp(r) = &g.model {
        // A cloud: 512 samples around the latent (the latent itself is one 2-D point).
        let mut rng = modeldive_engine::sd_rng::TorchGen::new(1);
        let zs = rng.randn(1024);
        let pts: Vec<[f32; 2]> = zs.chunks(2).map(|z| {
            let zz = [z[0] * temperature, z[1] * temperature];
            let _ = latent;
            let x = r.sample(&zz, None);
            [x[0], x[1]]
        }).collect();
        return Ok(scatter(&pts, 3.0, 96, (90, 160, 255)));
    }
    if in_w {
        if let Model::StyleGan2(s) = &g.model {
            let w = if psi < 1.0 { s.truncate(latent, psi) } else { latent.to_vec() };
            let (img, _) = s.synthesize(std::slice::from_ref(&w), None, false);
            return Ok(picture_of(g, &img));
        }
    }
    g.generate(latent, psi, temperature).map(|x| picture_of(g, &x)).map_err(|e| e.to_string())
}

/// The latent of a seed in `space`.
pub fn latent_of(g: &Gen, seed: u64) -> Vec<f32> {
    let z = g.z_from_seed(seed);
    match &g.model {
        Model::StyleGan2(s) => s.map(&z),
        _ => z,
    }
}

/// Interpolation between two seeds' latents (z space: StyleGAN2 maps each point).
pub fn interpolate(g: &Gen, a: u64, b: u64, t: f32, spherical: bool, psi: f32) -> Result<Picture, String> {
    let (za, zb) = (g.z_from_seed(a), g.z_from_seed(b));
    let z = if spherical { slerp(&za, &zb, t) } else { lerp(&za, &zb, t) };
    if let Model::RealNvp(r) = &g.model {
        let x = r.sample(&z, None);
        let mut pts = vec![[x[0], x[1]]; 1];
        for k in 0..=16 {
            let tt = k as f32 / 16.0;
            let zz = if spherical { slerp(&za, &zb, tt) } else { lerp(&za, &zb, tt) };
            let x = r.sample(&zz, None);
            pts.push([x[0], x[1]]);
        }
        return Ok(scatter(&pts, 3.0, 64, (242, 209, 75)));
    }
    g.generate(&z, psi, 1.0).map(|x| picture_of(g, &x)).map_err(|e| e.to_string())
}

/// Encode a picture (or the model's own sample) with a flow.
pub fn encode(g: &Gen, input: Option<(&[u32], usize, usize, String)>) -> Option<Encoding> {
    match &g.model {
        Model::Glow(gl) => {
            let s = g.size;
            let (x, source) = match input {
                Some((px, w, h, src)) => (modeldive_engine::gen::from_rgba(px, w, h, s, gl.in_channel), src),
                None => {
                    // A bundled MNIST test digit when the model is single-channel, else its own sample.
                    if gl.in_channel == 1 {
                        let d = &crate::mnist16::DIGITS[0];
                        let px: Vec<u32> = d.iter().map(|&v| 0xff00_0000 | (v as u32) << 16 | (v as u32) << 8 | v as u32).collect();
                        (modeldive_engine::gen::from_rgba(&px, 16, 16, s, 1), format!("MNIST test digit 0 (label {})", crate::mnist16::LABELS[0]))
                    } else {
                        let z = g.z_from_seed(0);
                        let img = g.generate(&z, 1.0, 0.5).ok()?;
                        // Quantise to 8 bits like a real picture.
                        let q = Chw::new(img.c, img.h, img.w, img.data.iter().map(|v| (((v + 0.5) * 256.0).floor().clamp(0.0, 255.0)) / 256.0 - 0.5).collect());
                        (q, "the model's own sample (seed 0, temperature 0.5)".to_string())
                    }
                }
            };
            let e = gl.encode(&x);
            let dims = x.data.len();
            let rec = gl.decode(&e.z, true, 1.0, None);
            let recon_err = rec.data.iter().zip(&x.data).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            // The latents laid side by side as one heat strip (block by block, unsqueezed to size).
            let flat: Vec<f32> = e.z.iter().flat_map(|z| z.data.clone()).collect();
            let side = (flat.len() as f32).sqrt().ceil() as usize;
            let mut lat = flat.clone();
            lat.resize(side * side, 0.0);
            let top = lat.iter().map(|v| v.abs()).fold(1e-6, f32::max);
            let lpx = lat.iter().map(|v| {
                let t = (v / top).clamp(-1.0, 1.0);
                let (r, gg, b) = if t >= 0.0 { (13.0 + 227.0 * t, 15.0 + 123.0 * t, 19.0 + 56.0 * t) } else { (13.0 + 77.0 * -t, 15.0 + 145.0 * -t, 19.0 + 236.0 * -t) };
                0xff00_0000 | ((r as u32) << 16) | ((gg as u32) << 8) | b as u32
            }).collect();
            Some(Encoding {
                source,
                input: picture_of(g, &x),
                latent: Picture { w: side, h: side, px: lpx },
                recon: picture_of(g, &rec),
                log_px: e.log_p + e.logdet,
                bpd: Some(bits_per_dim(e.log_p + e.logdet, dims, 8)),
                recon_err,
                logdets: e.stages.iter().map(|s| (s.name.clone(), s.logdet)).collect(),
                dims,
            })
        }
        Model::RealNvp(r) => {
            // 512 two-moons-like samples from the model itself, encoded back to noise.
            let mut rng = modeldive_engine::sd_rng::TorchGen::new(3);
            let zs = rng.randn(1024);
            let xs: Vec<Vec<f32>> = zs.chunks(2).map(|z| r.sample(z, None)).collect();
            let mut log_px = 0.0;
            let mut err = 0f32;
            let mut dets = vec![0f64; r.layers()];
            let mut lat = Vec::new();
            let mut back = Vec::new();
            for x in &xs {
                let (z, _, d, _) = r.encode(x);
                log_px += r.log_prob(x) / xs.len() as f64;
                for (a, b) in dets.iter_mut().zip(&d) {
                    *a += b / xs.len() as f64;
                }
                let y = r.sample(&z, None);
                err = err.max((y[0] - x[0]).abs().max((y[1] - x[1]).abs()));
                lat.push([z[0], z[1]]);
                back.push([y[0], y[1]]);
            }
            let pts: Vec<[f32; 2]> = xs.iter().map(|x| [x[0], x[1]]).collect();
            let n = r.layers();
            Some(Encoding {
                source: "512 samples of the model itself".into(),
                input: scatter(&pts, 3.0, 96, (90, 160, 255)),
                latent: scatter(&lat, 3.0, 96, (242, 209, 75)),
                recon: scatter(&back, 3.0, 96, (47, 208, 176)),
                log_px,
                bpd: None,
                recon_err: err,
                logdets: dets.iter().enumerate().map(|(i, d)| (format!("coupling {}", n - 1 - i), *d)).collect(),
                dims: 2,
            })
        }
        _ => None,
    }
}

/// Encode a 16 × 16 MNIST digit (0..255 levels) with a single-channel Glow; bits per dimension.
pub fn digit_bpd(g: &Gen, digit: &[u8]) -> Option<f64> {
    let Model::Glow(gl) = &g.model else { return None };
    let px: Vec<u32> = digit.iter().map(|&v| 0xff00_0000 | (v as u32) << 16 | (v as u32) << 8 | v as u32).collect();
    let side = (digit.len() as f64).sqrt() as usize;
    let x = modeldive_engine::gen::from_rgba(&px, side, side, g.size, gl.in_channel);
    let e = gl.encode(&x);
    Some(bits_per_dim(e.log_p + e.logdet, x.data.len(), 8))
}

/// Everything the views show for one seed.
pub fn measure(g: &Arc<Gen>, seed: u64, psi: f32, grid: usize, picture: Option<(Vec<u32>, usize, usize, String)>) -> Result<GenRun, String> {
    if g.is_discriminator() {
        return Err(crate::lang::tr("This is a discriminator: it scores pictures and does not generate. Open the generator saved beside it."));
    }
    let z = g.z_from_seed(seed);
    let mut stages = Vec::new();
    let mut mapping = None;
    let t0 = std::time::Instant::now();
    let image = match &g.model {
        Model::StyleGan2(s) => {
            let (img, tr) = s.generate(&z, psi, true);
            mapping = Some((z.iter().take(32).copied().collect(), tr.w.iter().take(32).copied().collect(), s.n_mlp));
            for (f, rgb) in tr.stages.iter().zip(&tr.rgb) {
                stages.push(Stage { name: f.name.clone(), pic: heat_of(&f.map), shape: (f.map.c, f.map.h, f.map.w), logdet: None, rgb: false });
                stages.push(Stage { name: rgb.name.clone(), pic: picture_of(g, &rgb.map), shape: (3, rgb.map.h, rgb.map.w), logdet: None, rgb: true });
            }
            picture_of(g, &img)
        }
        Model::Dcgan(d) => {
            let (img, st) = d.generate(&z, true);
            for s in st.iter().filter(|s| !s.name.is_empty()) {
                let last = s.map.c <= 3 && s.map.h == img.h;
                stages.push(Stage { name: s.name.clone(), pic: if last { picture_of(g, &s.map) } else { heat_of(&s.map) }, shape: (s.map.c, s.map.h, s.map.w), logdet: None, rgb: last });
            }
            picture_of(g, &img)
        }
        Model::Glow(gl) => {
            let eps = g.split_glow(gl, &z);
            let mut tr = Vec::new();
            let img = gl.decode(&eps, false, 0.5, Some(&mut tr));
            // Data → noise direction for the stages: encode the sample, record each step.
            let e = gl.encode(&img);
            for s in &e.stages {
                stages.push(Stage { name: s.name.clone(), pic: heat_of(&s.map), shape: (s.map.c, s.map.h, s.map.w), logdet: Some(s.logdet), rgb: false });
            }
            picture_of(g, &img)
        }
        Model::RealNvp(r) => {
            let mut rng = modeldive_engine::sd_rng::TorchGen::new(seed);
            let zs = rng.randn(1024);
            let mut clouds: Vec<Vec<[f32; 2]>> = vec![Vec::new(); r.layers() + 1];
            for zz in zs.chunks(2) {
                clouds[0].push([zz[0], zz[1]]);
                let mut tr = Vec::new();
                r.sample(zz, Some(&mut tr));
                for (k, x) in tr.iter().enumerate() {
                    clouds[k + 1].push([x[0], x[1]]);
                }
            }
            // Noise → data: stage 0 is the Gaussian, then each coupling.
            for (k, cl) in clouds.iter().enumerate() {
                let name = if k == 0 { "noise z".to_string() } else { format!("coupling {}", k - 1) };
                stages.push(Stage { name, pic: scatter(cl, 3.0, 96, if k == 0 { (242, 209, 75) } else { (90, 160, 255) }), shape: (1, 1, 2), logdet: None, rgb: false });
            }
            stages.last().map(|s| s.pic.clone()).unwrap_or_default()
        }
        Model::Onnx(..) => render(g, &z, psi, 1.0, false)?,
    };
    let one = t0.elapsed().as_secs_f64();
    let mut pics = Vec::new();
    let t1 = std::time::Instant::now();
    if !matches!(g.model, Model::RealNvp(_)) {
        for k in 0..grid {
            let zz = g.z_from_seed(seed + k as u64);
            let x = g.generate(&zz, psi, 0.5).map_err(|e| e.to_string())?;
            pics.push(picture_of(g, &x));
        }
    } else {
        for k in 0..grid {
            let mut rng = modeldive_engine::sd_rng::TorchGen::new(seed + k as u64);
            let zs = rng.randn(512);
            let Model::RealNvp(r) = &g.model else { unreachable!() };
            let pts: Vec<[f32; 2]> = zs.chunks(2).map(|zz| { let x = r.sample(zz, None); [x[0], x[1]] }).collect();
            pics.push(scatter(&pts, 3.0, 64, (90, 160, 255)));
        }
    }
    let ms = if grid > 0 { t1.elapsed().as_secs_f64() * 1000.0 / grid as f64 } else { one * 1000.0 };
    // Principal directions from 256 sampled latents (in w for StyleGAN2, GANSpace-style).
    let rows: Vec<Vec<f32>> = (0..256).map(|k| latent_of(g, 10_000 + k)).collect();
    let dirs = if g.latent_dim() <= 512 { principal_directions(&rows, 5) } else { Vec::new() };
    let encoding = if g.is_flow() { encode(g, picture.as_ref().map(|(p, w, h, s)| (p.as_slice(), *w, *h, s.clone()))) } else { None };
    Ok(GenRun {
        summary: g.describe(),
        family: g.family().into(),
        flow: g.is_flow(),
        tabular: matches!(g.model, Model::RealNvp(_)),
        seed,
        psi,
        image,
        stages,
        grid: pics,
        dirs,
        space: space(g),
        ms_per_image: ms,
        encoding,
        mapping,
        latent_dim: g.latent_dim(),
        params: g.params(),
    })
}
