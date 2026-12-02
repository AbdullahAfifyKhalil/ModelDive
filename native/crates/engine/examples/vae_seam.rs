//! Tiled against untiled VAE decode of one latent (seam error), at a large size:
//! `cargo run --release -p modeldive-engine --example vae_seam MODEL LATENT.f32 H W [UPSCALE] [TILE] [OUT_PREFIX]`
//! LATENT.f32 is NCHW float32 (4 × H × W); UPSCALE (default 2) enlarges it bilinearly first.

use modeldive_engine::sd_nn::Map;
use modeldive_engine::sd_vae::Vae;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        return Err("usage: vae_seam MODEL LATENT.f32 H W [UPSCALE] [TILE] [OUT_PREFIX]".into());
    }
    let model = std::path::Path::new(&a[1]);
    let bytes = std::fs::read(&a[2])?;
    let (h, w): (usize, usize) = (a[3].parse()?, a[4].parse()?);
    let up: usize = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(2);
    let tile: usize = a.get(6).and_then(|v| v.parse().ok()).unwrap_or(64);
    let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if v.len() != 4 * h * w {
        return Err(format!("{} values, expected {}", v.len(), 4 * h * w).into());
    }
    // Bilinear enlargement (align_corners = false), channel by channel.
    let (bh, bw) = (h * up, w * up);
    let mut big = vec![0f32; 4 * bh * bw];
    for c in 0..4 {
        for y in 0..bh {
            let sy = ((y as f32 + 0.5) / up as f32 - 0.5).clamp(0.0, (h - 1) as f32);
            let (y0, fy) = (sy.floor() as usize, sy - sy.floor());
            let y1 = (y0 + 1).min(h - 1);
            for x in 0..bw {
                let sx = ((x as f32 + 0.5) / up as f32 - 0.5).clamp(0.0, (w - 1) as f32);
                let (x0, fx) = (sx.floor() as usize, sx - sx.floor());
                let x1 = (x0 + 1).min(w - 1);
                let p = |yy: usize, xx: usize| v[c * h * w + yy * w + xx];
                big[c * bh * bw + y * bw + x] = (p(y0, x0) * (1.0 - fx) + p(y0, x1) * fx) * (1.0 - fy) + (p(y1, x0) * (1.0 - fx) + p(y1, x1) * fx) * fy;
            }
        }
    }
    let source = modeldive_core::open(model)?;
    let cfg = modeldive_core::Json::parse(&std::fs::read_to_string(model.join("vae/config.json"))?)?;
    let vae = Vae::load(source.as_ref(), "vae/", &cfg)?;
    let z = Map::from_planar(4, bh, bw, &big);
    let t0 = std::time::Instant::now();
    let full = vae.decode(&z, None)?;
    let t_full = t0.elapsed().as_secs_f32();
    let t1 = std::time::Instant::now();
    let tiled = vae.decode(&z, Some(tile))?;
    let t_tiled = t1.elapsed().as_secs_f32();
    let level = |x: f32| ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as i32;
    let (mut max, mut sum, mut seam_max, mut seam_sum, mut seam_n) = (0i32, 0f64, 0i32, 0f64, 0usize);
    let f = 8;
    let stride = (tile - (tile / 4).max(1)) * f;
    for (i, (a, b)) in full.data.iter().zip(&tiled.data).enumerate() {
        let d = (level(*a) - level(*b)).abs();
        max = max.max(d);
        sum += d as f64;
        let p = i / 3;
        let (y, x) = (p / full.w, p % full.w);
        // Within 16 pixels of a tile boundary (start of a later tile).
        let near = |k: usize| k >= stride && (k % stride < 16 || stride - k % stride < 16);
        if near(y) || near(x) {
            seam_max = seam_max.max(d);
            seam_sum += d as f64;
            seam_n += 1;
        }
    }
    println!(
        "{{\"size\": [{}, {}], \"tile_latent\": {tile}, \"max_levels\": {max}, \"mean_levels\": {:.4}, \"seam_max\": {seam_max}, \"seam_mean\": {:.4}, \"untiled_s\": {t_full:.1}, \"tiled_s\": {t_tiled:.1}}}",
        full.w,
        full.h,
        sum / full.data.len() as f64,
        seam_sum / seam_n.max(1) as f64
    );
    if let Some(prefix) = a.get(7) {
        for (name, m) in [("untiled", &full), ("tiled", &tiled)] {
            let px: Vec<u32> = m.data.chunks_exact(3).map(|p| 0xFF00_0000 | (level(p[0]) as u32) << 16 | (level(p[1]) as u32) << 8 | level(p[2]) as u32).collect();
            std::fs::write(format!("{prefix}_{name}.ppm"), [format!("P6 {} {} 255\n", m.w, m.h).into_bytes(), px.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect()].concat())?;
        }
    }
    Ok(())
}
