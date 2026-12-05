//! `modeldive gen MODEL [seed=S] [z=SPEC] [psi=P] [wavg=SPEC] [x=SPEC] [eps=SPEC] [temp=T]
//! [values] [trace] [time=N]`: run a GAN (DCGAN generator / discriminator, StyleGAN2) or a
//! normalising flow (Glow, RealNVP).
//!
//! SPEC is a comma list of numbers or `file.json#a.b` (a member, nested lists flattened). A
//! generator takes latents (`z`, several when its length is a multiple of the latent size; else
//! `seed`), a discriminator or a flow's encoder takes data `x`; Glow samples from `eps`.

use std::path::Path;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::gen::{Gen, Model};
use modeldive_engine::gen_nn::Chw;

fn nums(j: &Json) -> Vec<f32> {
    match j.as_array() {
        Some(a) => a.iter().flat_map(nums).collect(),
        None => j.as_f64().map(|v| vec![v as f32]).unwrap_or_default(),
    }
}

pub fn spec(s: &str) -> Result<Vec<f32>> {
    if let Some((file, key)) = s.split_once('#') {
        let j = Json::parse(&std::fs::read_to_string(file).map_err(|e| Error::new(format!("{file}: {e}")))?)?;
        let mut cur = &j;
        for k in key.split('.') {
            cur = cur.get(k).ok_or_else(|| Error::new(format!("{file}: no member {key}")))?;
        }
        return Ok(nums(cur));
    }
    s.split(',').map(|t| t.trim().parse::<f32>().map_err(|_| Error::new(format!("not a number: {t}")))).collect()
}

fn f64s(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|&x| Json::from(x as f64)).collect())
}

pub fn gen_cmd(model: &Path, rest: &[String]) -> Result<Json> {
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let flag = |k: &str| rest.iter().any(|a| a == k);
    let t0 = std::time::Instant::now();
    let mut g = Gen::open(model)?;
    let load_s = t0.elapsed().as_secs_f64();
    if let (Some(w), Model::StyleGan2(s)) = (opt("wavg"), &mut g.model) {
        s.w_avg = spec(&w)?;
    }
    let psi: f32 = opt("psi").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let temp: f32 = opt("temp").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let values = flag("values");
    let mut out = obj! { "model" => g.describe(), "family" => g.family(), "params" => g.params() as f64, "load_seconds" => load_s };
    let dim = g.latent_dim();
    match &g.model {
        Model::Dcgan(d) if !d.generator => {
            let x = spec(&opt("x").ok_or_else(|| Error::new("a discriminator needs x=SPEC (pictures, C×H×W each)"))?)?;
            let c = d.channels;
            let side = opt("size").and_then(|v| v.parse().ok()).unwrap_or(64usize);
            let per = c.checked_mul(side).and_then(|n| n.checked_mul(side)).unwrap_or(0);
            if side == 0 || per == 0 {
                return Err(Error::new("size must be greater than 0"));
            }
            if x.is_empty() || !x.len().is_multiple_of(per) {
                return Err(Error::new(format!("x has {} values; expected a non-empty multiple of {c}x{side}x{side} ({per})", x.len())));
            }
            let mut scores = Vec::new();
            for chunk in x.chunks_exact(per) {
                let (y, _) = d.run(Chw::new(c, side, side, chunk.to_vec()), false);
                scores.extend(y.data);
            }
            out.insert("out", f64s(&scores));
        }
        Model::Glow(gl) => {
            if let Some(xs) = opt("x") {
                let x = spec(&xs)?;
                let s = g.size;
                let dims = gl.in_channel.checked_mul(s).and_then(|n| n.checked_mul(s)).unwrap_or(0);
                if s == 0 || dims == 0 {
                    return Err(Error::new("model image size is 0"));
                }
                if x.is_empty() || !x.len().is_multiple_of(dims) {
                    return Err(Error::new(format!("x has {} values; expected a non-empty multiple of {}x{s}x{s} ({dims})", x.len(), gl.in_channel)));
                }
                // Several pictures: the mean bits per dimension over all of them.
                let bpds: Vec<f64> = x.chunks_exact(dims).map(|c| {
                    let e = gl.encode(&Chw::new(gl.in_channel, s, s, c.to_vec()));
                    modeldive_engine::flow::bits_per_dim(e.log_p + e.logdet, dims, 8)
                }).collect();
                out.insert("bpd_mean", bpds.iter().sum::<f64>() / bpds.len().max(1) as f64);
                out.insert("pictures", bpds.len() as f64);
                let e = gl.encode(&Chw::new(gl.in_channel, s, s, x[..dims].to_vec()));
                out.insert("log_p", e.log_p);
                out.insert("logdet", e.logdet);
                out.insert("bpd", modeldive_engine::flow::bits_per_dim(e.log_p + e.logdet, dims, 8));
                out.insert("flow_logdets", Json::Array(e.stages.iter().map(|s| Json::from(s.logdet)).collect()));
                let flat: Vec<f32> = e.z.iter().flat_map(|z| z.data.clone()).collect();
                let rec = gl.decode(&e.z, true, 1.0, None);
                if values {
                    out.insert("z", f64s(&flat));
                    out.insert("rec", f64s(&rec.data));
                }
            }
            if let Some(es) = opt("eps") {
                let eps = spec(&es)?;
                let img = gl.decode(&g.split_glow(gl, &eps), false, temp, None);
                out.insert("sample", f64s(&img.data));
            }
        }
        Model::RealNvp(r) => {
            if let Some(xs) = opt("x") {
                let x = spec(&xs)?;
                if r.dim == 0 || x.is_empty() || !x.len().is_multiple_of(r.dim) {
                    return Err(Error::new(format!("x has {} values; expected a non-empty multiple of {}", x.len(), r.dim)));
                }
                let (mut zs, mut lds, mut lps, mut per) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for row in x.chunks_exact(r.dim) {
                    let (z, ld, dets, _) = r.encode(row);
                    zs.extend(z);
                    lds.push(ld as f32);
                    lps.push(r.log_prob(row) as f32);
                    per.push(Json::Array(dets.iter().map(|&d| Json::from(d)).collect()));
                }
                out.insert("z", f64s(&zs));
                out.insert("logdet", f64s(&lds));
                out.insert("log_prob", f64s(&lps));
                out.insert("layer_logdets", Json::Array(per));
            }
            if let Some(zs) = opt("zs") {
                let z = spec(&zs)?;
                if r.dim == 0 || z.is_empty() || !z.len().is_multiple_of(r.dim) {
                    return Err(Error::new(format!("zs has {} values; expected a non-empty multiple of {}", z.len(), r.dim)));
                }
                let s: Vec<f32> = z.chunks_exact(r.dim).flat_map(|row| r.sample(row, None)).collect();
                out.insert("sample", f64s(&s));
            }
        }
        _ => {
            let z = match opt("z") {
                Some(s) => spec(&s)?,
                None => g.z_from_seed(opt("seed").and_then(|v| v.parse().ok()).unwrap_or(0)),
            };
            if dim == 0 || z.is_empty() || !z.len().is_multiple_of(dim) {
                return Err(Error::new(format!("z has {} values; expected a non-empty multiple of the latent size {dim}", z.len())));
            }
            let mut all = Vec::new();
            let mut shape = Vec::new();
            for zz in z.chunks(dim) {
                let img = g.generate(zz, psi, temp)?;
                shape = vec![img.c, img.h, img.w];
                all.extend(img.data);
            }
            if let Model::StyleGan2(s) = &g.model {
                let w = s.map(&z[..dim]);
                out.insert("w", f64s(&w));
                out.insert("w_avg_from_file", s.w_avg_from_file);
            }
            out.insert("shape", Json::Array(shape.iter().map(|&v| Json::from(v as f64)).collect()));
            if values {
                out.insert("out", f64s(&all));
            } else {
                let mean = all.iter().sum::<f32>() / all.len().max(1) as f32;
                out.insert("mean", mean as f64);
            }
            if let Some(n) = opt("time").and_then(|v| v.parse::<usize>().ok()) {
                let t = std::time::Instant::now();
                for i in 0..n {
                    let zz = g.z_from_seed(i as u64);
                    g.generate(&zz, psi, temp)?;
                }
                out.insert("images_per_second", n as f64 / t.elapsed().as_secs_f64());
            }
        }
    }
    Ok(out)
}
