//! `modeldive sd MODEL OUT.png '{json}'`: generate a picture with a Stable Diffusion pipeline
//! (a diffusers folder or a single-file checkpoint). JSON keys: prompt, negative, steps,
//! guidance, rescale, width, height, seed, scheduler (euler, euler_a, dpmpp_2m, ddim, pndm,
//! lcm), karras, clip_skip, init (picture file) + strength, tile (latent pixels), preview
//! ("none" | "approx" | "vae"), lora (file, list, or [[file, strength]]) + lora_scale, mask (picture or "alpha"; inpainting), latents (f32 NCHW file), raw (write the [0,1] floats there).
//! Prints timings, the memory estimate and the peak footprint sampled while it runs.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::sd_pipe::{Pipeline, Preview, Request};
use modeldive_engine::sd_sched::Kind;

pub fn sd_cmd(model: &std::path::Path, out: &str, rest: &[String]) -> Result<Json> {
    let opts = match rest.first() {
        Some(t) => Json::parse(t)?,
        None => Json::object(),
    };
    let s = |k: &str| opts.get(k).and_then(Json::as_str).map(str::to_string);
    let n = |k: &str| opts.get(k).and_then(Json::as_f64);
    let peak = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    struct SamplerGuard {
        done: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }
    impl SamplerGuard {
        fn stop(&mut self) {
            self.done.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
    impl Drop for SamplerGuard {
        fn drop(&mut self) {
            self.stop();
        }
    }
    let sampler = {
        let (peak, done) = (peak.clone(), done.clone());
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if let Some(m) = modeldive_ui::sys::memory_in_use() {
                    peak.fetch_max(m, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
        })
    };
    let mut sampler_guard = SamplerGuard { done, handle: Some(sampler) };
    let t0 = std::time::Instant::now();
    // "lora": "file" or ["file", ...] with "lora_scale", or [["file", strength], ...].
    let mut adapters = Vec::new();
    let scale = n("lora_scale").unwrap_or(1.0) as f32;
    let one = |v: &Json| -> Option<modeldive_engine::sd_lora::Adapter> {
        if let Some(p) = v.as_str() {
            return Some(modeldive_engine::sd_lora::Adapter { path: p.into(), strength: scale });
        }
        let a = v.as_array()?;
        Some(modeldive_engine::sd_lora::Adapter { path: a.first()?.as_str()?.into(), strength: a.get(1).and_then(Json::as_f64).map_or(scale, |x| x as f32) })
    };
    match opts.get("lora") {
        Some(v) if v.as_str().is_some() => adapters.extend(one(v)),
        Some(v) => adapters.extend(v.as_array().into_iter().flatten().filter_map(one)),
        None => {}
    }
    modeldive_engine::sd_pipe::set_available_memory(modeldive_ui::sys::memory_available().unwrap_or(0));
    let pipe = Pipeline::open_with(model, &adapters)?;
    let load_seconds = t0.elapsed().as_secs_f64();
    if let Some(t) = s("taesd") {
        pipe.set_taesd(std::path::Path::new(&t))?;
    }
    let native = pipe.native_size();
    let (def_steps, def_guidance) = if pipe.family.is_flow() {
        let d = modeldive_engine::sd_flowpipe::defaults(&pipe);
        (d.0 as f64, d.1 as f64)
    } else {
        (20.0, 7.5)
    };
    let mut req = Request {
        prompt: s("prompt").unwrap_or_default(),
        negative: s("negative").unwrap_or_default(),
        steps: n("steps").unwrap_or(def_steps) as usize,
        guidance: n("guidance").unwrap_or(def_guidance) as f32,
        rescale: n("rescale").unwrap_or(0.0) as f32,
        width: n("width").map_or(native, |v| v as usize),
        height: n("height").map_or(native, |v| v as usize),
        seed: n("seed").unwrap_or(0.0) as u64,
        scheduler: match s("scheduler") {
            Some(k) => Some(Kind::from_short(&k).ok_or_else(|| Error::new(format!("Unknown scheduler {k}")))?),
            None => None,
        },
        karras: opts.get("karras").and_then(Json::as_bool),
        clip_skip: n("clip_skip").map(|v| v as usize),
        strength: n("strength").unwrap_or(0.75) as f32,
        preview: match s("preview").as_deref() {
            Some("vae") => Preview::Vae,
            Some("approx") => Preview::Approx,
            Some("taesd") => Preview::Taesd,
            _ => Preview::None,
        },
        tile: n("tile").map(|v| v as usize),
        t5_len: n("t5_len").map(|v| v as usize),
        no_t5: opts.get("no_t5").and_then(Json::as_bool).unwrap_or(false),
        shift: n("shift").map(|v| v as f32),
        maps: opts.get("maps").and_then(Json::as_bool).unwrap_or(false),
        ..Request::default()
    };
    if s("scheduler").as_deref() == Some("dpmpp_2m_karras") {
        req.karras = Some(true);
    }
    if let Some(f) = s("init") {
        let img = modeldive_engine::image::open(std::path::Path::new(&f))?;
        let img = if img.width != req.width || img.height != req.height { img.resize_with(req.width, req.height, modeldive_engine::image::Filter::Lanczos) } else { img };
        req.init = Some((img.width, img.height, img.rgb.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()));
    }
    // "mask": a picture (white = repaint; a transparent area also counts as repaint) or "alpha"
    // to repaint where the starting picture is transparent.
    if let Some(m) = s("mask") {
        let src = if m == "alpha" { s("init").ok_or_else(|| Error::new("\"mask\": \"alpha\" needs \"init\""))? } else { m.clone() };
        req.mask = Some(modeldive_engine::sd_mask::load(std::path::Path::new(&src), m == "alpha", req.width, req.height)?);
    }
    if let Some(f) = s("latents") {
        let b = std::fs::read(&f)?;
        req.latents = Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
    }
    let mut steps = Vec::new();
    let dump = std::env::var_os("MODELDIVE_SD_DUMP").map(std::path::PathBuf::from);
    // Per-stage time of the conditional pass (the unconditional pass and the sampler are the rest).
    let mark = std::cell::Cell::new(std::time::Instant::now());
    let stages = std::cell::RefCell::new(Vec::<(String, f64)>::new());
    let lap = |label: String| {
        let now = std::time::Instant::now();
        let dt = now.duration_since(mark.replace(now)).as_secs_f64();
        let mut st = stages.borrow_mut();
        match st.iter_mut().find(|(l, _)| *l == label) {
            Some(e) => e.1 += dt,
            None => st.push((label, dt)),
        }
    };
    let first_step = std::cell::Cell::new(true);
    let output = pipe.generate(
        &req,
        &mut |st| {
            lap("uncond + sampler".into());
            first_step.set(false);
            steps.push(Json::from(st.seconds as f64));
            if let Some(d) = &dump {
                // Each step's latent (NCHW float32), for parity checks.
                let bytes: Vec<u8> = st.latent.to_planar().iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(d.join(format!("step{:03}.f32", st.index)), bytes);
            }
        },
        &mut |_, stage| {
            if first_step.get() && matches!(stage, modeldive_engine::sd_unet::Stage::Down(0)) && stages.borrow().is_empty() {
                // The first lap also holds the text encoders: start counting at the UNet.
                mark.set(std::time::Instant::now());
                return;
            }
            lap(format!("{stage:?}"));
        },
    );
    sampler_guard.stop();
    let output = output?;
    let px: Vec<u32> = output.rgb.chunks_exact(3).map(|c| 0xFF00_0000 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32).collect();
    std::fs::write(out, modeldive_ui::png::encode(&px, output.width, output.height))?;
    let (u, v, t) = pipe.weight_bytes();
    let nsteps = steps.len();
    Ok(obj! {
        "family" => pipe.family.label(), "layout" => pipe.layout, "width" => output.width, "height" => output.height,
        "scheduler" => if pipe.family.is_flow() { "flow_match_euler" } else { req.scheduler.unwrap_or(pipe.scheduler.kind).label() }, "steps" => steps.len(),
        "load_seconds" => load_seconds, "lora_modules" => pipe.lora.modules.len() as i64, "lora_unmatched" => Json::Array(pipe.lora.unmatched.iter().map(|s| Json::from(s.as_str())).collect()), "text_seconds" => output.text_seconds as f64, "seconds_per_step" => output.step_seconds as f64,
        "decode_seconds" => output.decode_seconds as f64, "step_seconds" => Json::Array(steps),
        "unet_bytes" => u, "vae_bytes" => v, "text_bytes" => t, "estimate_work_bytes" => pipe.work_bytes(req.width, req.height, req.tile),
        "peak_footprint_bytes" => peak.load(Ordering::Relaxed), "stage_seconds" => Json::Array(stages.borrow().iter().map(|(l, t)| obj! { "stage" => l.as_str(), "seconds_per_step" => *t / nsteps.max(1) as f64 }).collect()), "tokens" => Json::Array(output.tokens.iter().map(|t| Json::from(t.clone())).collect()), "out" => out
    })
}
