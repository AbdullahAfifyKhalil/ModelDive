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
            let _ = tx.send(handle);
            loop {
                studio.api_tick();
                studio.xr_tick();
                studio.rec_tick();
                if load_engine {
                    if let Some(m) = studio.ctx.model.as_mut().filter(|m| m.vlm_model) {
                        let name = m.name();
                        if let crate::Runner::Ready(v) = m.vlm() {
                            if let Ok(mut s) = vslot.lock() {
                                if s.as_ref().is_none_or(|(old, _)| !std::sync::Arc::ptr_eq(old, &v)) {
                                    *s = Some((v, name));
                                }
                            }
                        }
                    }
                    if let Some(m) = studio.ctx.model.as_mut().filter(|m| m.kind == crate::ModelKind::TextGeneration) {
                        let name = m.name();
                        if let Some(e) = m.engine() {
                            if let Ok(mut s) = slot.lock() {
                                if s.as_ref().is_none_or(|(old, _)| !std::sync::Arc::ptr_eq(old, &e)) {
                                    *s = Some((e, name));
                                }
                            }
                        }
                    }
                }
                let working = studio.api_active() || modeldive_ui::App::busy(&studio) || studio.ctx.opening.is_some();
                if working {
                    modeldive_ui::render_offscreen(&mut studio, 1280.0, 800.0, 1.0, false, &[]);
                    std::thread::sleep(Duration::from_millis(15));
                } else {
                    // Headset viewers want the scene ten times a second.
                    let wait = if studio.xr.as_ref().is_some_and(|x| !x.hub().peers().is_empty()) { 50 } else { 250 };
                    studio.api_wait(Duration::from_millis(wait));
                }
            }
        })
        .map_err(|e| e.to_string())?;
    let handle = rx.recv_timeout(Duration::from_secs(60)).map_err(|_| "the app did not start".to_string())?;
    Ok(Headless { handle, engine, vlm })
}
