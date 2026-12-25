//! One Stable Diffusion run on a worker thread, streamed step by step to a view (Generate and
//! the Live view's diffusion style share it). `MODELDIVE_SD_PAUSE_AT=N` holds the run after
//! step N until it is cancelled, so snapshots can show a picture genuinely mid-run.

use std::sync::Arc;

use modeldive_engine::sd_pipe::{Guided, Pipeline, Request, StageMaps, StageTime, StepInfo};
use modeldive_engine::sd_unet::Stage;

use crate::jobs::Stream;
use crate::lang::{tr, trf};

/// One finished step as the views keep it (pictures as ARGB, maps on the grid).
pub struct Frame {
    pub t: f32,
    pub sigma: f32,
    pub seconds: f32,
    pub preview: Option<(usize, usize, Vec<u32>)>,
    /// Channel 0 of the guided noise and of the clean estimate, and every latent channel
    /// stacked (width, height × channels).
    pub noise: (usize, usize, Vec<f32>),
    pub denoised: (usize, usize, Vec<f32>),
    pub latent: (usize, usize, Vec<f32>),
    pub maps: Vec<StageMaps>,
    pub grid: (usize, usize),
    /// Maps at each stage's own resolution (asked for; the views keep them for the newest step only).
    pub native: Vec<StageMaps>,
    pub stages: Vec<StageTime>,
    pub guided: Option<Guided>,
    /// Channel 0 of the sample before the step, and how the sampler blends it (Equations).
    pub before: Vec<f32>,
    pub rule: Option<modeldive_engine::sd_sched::Rule>,
}

impl Frame {
    /// Bytes this frame holds (for keeping a run's history bounded).
    pub fn bytes(&self) -> usize {
        let maps: usize = self.maps.iter().chain(&self.native).map(|m| m.maps.len()).sum();
        let pics = self.preview.as_ref().map_or(0, |p| p.2.len());
        4 * (maps + pics + self.noise.2.len() + self.denoised.2.len() + self.latent.2.len() + self.before.len()) + self.guided.as_ref().map_or(0, |g| 4 * (g.cond.len() + g.uncond.len()))
    }
}

pub enum Event {
    Tokens(Vec<String>),
    Step(Box<Frame>),
    Stage(usize, Stage),
    Done(usize, usize, Vec<u32>),
    /// The process footprint's peak while the run went (sampled every 40 ms).
    Peak(u64),
    Failed(String),
}

pub fn argb(rgb: &[u8]) -> Vec<u32> {
    rgb.chunks_exact(3).map(|p| 0xFF00_0000 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32).collect()
}

fn channel(m: &modeldive_engine::sd_nn::Map, ch: usize) -> (usize, usize, Vec<f32>) {
    (m.w, m.h, (0..m.pixels()).map(|p| m.data[p * m.c + ch.min(m.c - 1)]).collect())
}

fn frame(st: &StepInfo) -> Frame {
    Frame {
        t: st.timestep,
        sigma: st.sigma,
        seconds: st.seconds,
        preview: st.preview.as_ref().map(|(w, h, px)| (*w, *h, argb(px))),
        noise: channel(&st.noise, 0),
        denoised: channel(&st.denoised, 0),
        latent: (st.latent.w, st.latent.h * st.latent.c, (0..st.latent.c).flat_map(|ch| channel(&st.latent, ch).2).collect()),
        maps: st.maps.clone(),
        grid: st.grid,
        native: st.native.clone(),
        stages: st.stages.clone(),
        guided: st.guided.clone(),
        before: channel(&st.before, 0).2,
        rule: st.rule,
    }
}

/// Start `req` on `pipe`. The stream ends with `Peak` and `Done` (or `Failed`).
pub fn spawn(pipe: Arc<Pipeline>, req: Request) -> Stream<Event> {
    let pause_at: Option<usize> = std::env::var("MODELDIVE_SD_PAUSE_AT").ok().and_then(|v| v.parse().ok());
    Stream::spawn_model(
        move |send, p| {
            let toks = if pipe.family.is_flow() {
                modeldive_engine::sd_flowpipe::prompt_tokens(&pipe, &req.prompt)
            } else {
                pipe.text[0].tok.encode(&req.prompt, pipe.text[0].max_len).iter().map(|&i| pipe.text[0].tok.display(i)).collect()
            };
            send(Event::Tokens(toks));
            let peak = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let sampler = {
                let (peak, done) = (peak.clone(), done.clone());
                std::thread::spawn(move || {
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        if let Some(m) = modeldive_ui::sys::memory_in_use() {
                            peak.fetch_max(m, std::sync::atomic::Ordering::Relaxed);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(40));
                    }
                })
            };
            let r = pipe.generate(
                &req,
                &mut |st: &StepInfo| {
                    p.set((st.index + 1) as f32 / st.total as f32, trf("Step {} of {}", &[&(st.index + 1), &st.total]));
                    send(Event::Step(Box::new(frame(st))));
                    if pause_at == Some(st.index + 1) {
                        // Snapshot hold: the run stays mid-way until it is cancelled.
                        while !p.cancelled() {
                            std::thread::sleep(std::time::Duration::from_millis(50));
                        }
                    }
                },
                &mut |i, s| {
                    send(Event::Stage(i, s));
                },
            );
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = sampler.join();
            send(Event::Peak(peak.load(std::sync::atomic::Ordering::Relaxed)));
            match r {
                Ok(o) => send(Event::Done(o.width, o.height, argb(&o.rgb))),
                Err(e) => send(Event::Failed(e.to_string())),
            };
        },
        Event::Failed,
    )
    .named(&tr("Generate"))
}

/// Snapshot runs: a view with this many steps done does not count as busy, so the snapshot is
/// taken (or the frame bench runs) while the run is held at `MODELDIVE_SD_PAUSE_AT` or, with
/// `MODELDIVE_SD_NOTBUSY=1`, while it is still computing.
pub fn snapshot_ready(steps_done: usize) -> bool {
    std::env::var_os("MODELDIVE_SD_NOTBUSY").is_some() && steps_done > 0
        || std::env::var("MODELDIVE_SD_PAUSE_AT").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|n| steps_done >= n)
}

/// A stage's short name ("down 0", "mid", "up 2", "out").
pub fn stage_name(s: Stage) -> String {
    match s {
        Stage::Down(b) => format!("down {b}"),
        Stage::Mid => "mid".into(),
        Stage::Up(b) => format!("up {b}"),
        Stage::Out => "out".into(),
        Stage::Block(b) => format!("block {b}"),
        Stage::Single(b) => format!("single {b}"),
    }
}
