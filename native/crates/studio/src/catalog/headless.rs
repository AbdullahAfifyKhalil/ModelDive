//! The catalog without a window: a thread that owns a `Studio` and draws its frames off screen
//! only while work is going on (views advance their work when drawn), for `modeldive serve`,
//! `modeldive mcp`, `modeldive call` and tests.

use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::Duration;

use super::owner::Handle;
use crate::Studio;

/// What the owner thread hands back: the catalog handle, and the engine slot it fills for the
/// OpenAI routes when a language model's engine is ready.
pub struct Headless {
    pub handle: Handle,
    pub engine: crate::server::EngineSlot,
    /// The vision-language model for the chat route, when the open model is one.
    pub vlm: crate::server::VlmSlot,
}

/// Start the owner thread with `model` opened (if given). `load_engine` starts loading a
/// language model's engine at once (for `serve`).
pub fn spawn(model: Option<PathBuf>, load_engine: bool) -> Result<Headless, String> {
    let (tx, rx) = channel();
    let engine: crate::server::EngineSlot = Default::default();
    let slot = engine.clone();
    let vlm: crate::server::VlmSlot = Default::default();
    let vslot = vlm.clone();
    std::thread::Builder::new()
        .name("modeldive-owner".into())
        .stack_size(32 << 20)
        .spawn(move || {
            let mut studio = Studio::new(model);
            studio.headless = true;
            let Some(handle) = studio.api_handle() else { return };
            // The catalog is ready before anyone may ask for it: a client that lists the tools at once
            // gets them all.
            studio.api_tick();
            let _ = tx.send(handle);
            // Drawing the unseen window (which moves some views along) takes far longer than a
            // headset update, so with a viewer watching it is done at most every 120 ms.
            let mut drawn = std::time::Instant::now() - Duration::from_secs(1);
            // A small network runs between two looks at `busy`, and its results are taken in by the
            // page when it is drawn: after a call, or once work ends, a few more frames are drawn.
            let (mut settle, mut worked) = (0u8, false);
            loop {
                if studio.api_tick() {
                    settle = 3;
                }
                studio.xr_tick();
                studio.rec_tick();
                if load_engine {
                    let want_vlm = studio.ctx.model.as_mut().filter(|m| m.vlm_model).and_then(|m| {
                        let name = m.name();
                        match m.vlm() {
                            crate::Runner::Ready(v) => Some((v, name)),
                            _ => None,
                        }
                    });
                    if let Ok(mut s) = vslot.lock() {
                        let same = match (&*s, &want_vlm) {
                            (Some((a, an)), Some((b, bn))) => std::sync::Arc::ptr_eq(a, b) && an == bn,
                            (None, None) => true,
                            _ => false,
                        };
                        if !same {
                            *s = want_vlm;
                        }
                    }
                    let want_llm = studio.ctx.model.as_mut().filter(|m| m.kind == crate::ModelKind::TextGeneration).and_then(|m| {
                        let name = m.name();
                        m.engine().map(|e| (e, name))
                    });
                    if let Ok(mut s) = slot.lock() {
                        let same = match (&*s, &want_llm) {
                            (Some((a, an)), Some((b, bn))) => std::sync::Arc::ptr_eq(a, b) && an == bn,
                            (None, None) => true,
                            _ => false,
                        };
                        if !same {
                            *s = want_llm;
                        }
                    }
                }
                let working = studio.api_active() || modeldive_ui::App::busy(&studio) || studio.ctx.opening.is_some();
                if worked && !working {
                    settle = settle.max(2);
                }
                worked = working;
                let working = working || settle > 0;
                let watched = studio.xr.as_ref().is_some_and(|x| !x.hub().peers().is_empty());
                if working && watched && drawn.elapsed() < Duration::from_millis(120) {
                    studio.api_wait(Duration::from_millis(8));
                } else if working {
                    let t0 = std::time::Instant::now();
                    // With a viewer the pixels are thrown away: a sixteenth of them is enough.
                    modeldive_ui::render_offscreen(&mut studio, 1280.0, 800.0, if watched { 0.25 } else { 1.0 }, false, &[]);
                    if std::env::var_os("MODELDIVE_XR_TIMES").is_some() {
                        eprintln!("unseen window: {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    drawn = std::time::Instant::now();
                    settle = settle.saturating_sub(1);
                    if !watched {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                } else {
                    let wait = if studio.xr.as_ref().is_some_and(|x| !x.hub().peers().is_empty()) { 16 } else { 250 };
                    studio.api_wait(Duration::from_millis(wait));
                }
            }
        })
        .map_err(|e| e.to_string())?;
    let handle = rx.recv_timeout(Duration::from_secs(60)).map_err(|_| "the app did not start".to_string())?;
    Ok(Headless { handle, engine, vlm })
}
