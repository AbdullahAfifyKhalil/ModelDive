//! The card shown before a model kept on Hugging Face runs: the hardware estimate first, then
//! the user's choice — stream the weights into memory, or use hosted inference — and the
//! explicit "Keep a local copy".

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::lang::{tr, trf};
use crate::remote::RunMode;
use crate::{util, Ctx};

/// Draw the card when the open model is remote and not streamed; true when it was drawn (the
/// caller then shows nothing that needs the engine).
pub fn run_choice(ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> bool {
    let Some(m) = ctx.model.as_ref() else { return false };
    let Some(rm) = m.remote.as_ref() else { return false };
    if rm.mode == RunMode::Stream {
        return false;
    }
    super::states::page_ask_beside(ui, r, 640.0);
    // Hugging Face answers for this model directly: the box, the button and the answer.
    if rm.mode == RunMode::Hosted {
        let repo = rm.repo.clone();
        if let Some(kind) = crate::ready::find(&repo).and_then(|e| e.hosted) {
            hosted_page(ui, ctx, r, &repo, kind);
            return true;
        }
    }
    let t = ui.theme.clone();
    let need = crate::views::hardware::job_need(m).max(rm.total);
    let free = modeldive_ui::sys::memory_available().unwrap_or(0);
    let fits = free == 0 || need < free;
    let hosted = rm.mode == RunMode::Hosted;
    let w = r.w.min(640.0);
    let card = ui.at(r, 0.0, w, r.y, if hosted { 230.0 } else { 262.0 });
    ui.card(card);
    let x = card.x + 20.0;
    let iw = card.w - 40.0;
    let mut y = card.y + 18.0;
    let title = if hosted { tr("Runs on Hugging Face servers") } else { tr("This model stays on Hugging Face") };
    ui.label(Rect::new(x, y, iw, 22.0), &title, 15.0, Font::Bold, t.ink);
    y += 30.0;
    let body = if hosted {
        trf("Prompts are sent to Hugging Face Inference Providers for {}. It needs a token, and may cost money on your Hugging Face account. Use Chat, or Benchmark's comparison.", &[&rm.repo])
    } else {
        trf("Only what the views needed has been fetched so far ({}). To run it, choose how — nothing is downloaded silently.", &[&rm.read_line()])
    };
    y += ui.paragraph(Rect::new(x, y, iw, 60.0), &body, 13.0, Font::Regular, t.ink2) + 10.0;
    // The hardware estimate first.
    let est = trf("Hardware estimate: needs about {} of memory; {} is free now.", &[&util::bytes(need as f64), &util::bytes(free as f64)]);
    ui.label(Rect::new(x, y, iw, 20.0), &est, 12.5, Font::Medium, if fits { t.ink } else { t.critical });
    y += 30.0;
    let mut chosen = None;
    if !hosted {
        let a = tr("Stream into memory");
        let aw = ui.button_width(&a) + 8.0;
        if ui.button_enabled(ui.at(card.inset(20.0), 0.0, aw, y, 32.0), &a, ButtonKind::Primary, fits) {
            chosen = Some(RunMode::Stream);
        }
        let b = tr("Use hosted inference");
        let bw = ui.button_width(&b) + 8.0;
        if ui.button(ui.at(card.inset(20.0), aw + 10.0, bw, y, 32.0), &b, ButtonKind::Normal) {
            chosen = Some(RunMode::Hosted);
        }
        y += 42.0;
        ui.label(Rect::new(x, y, iw, 18.0), &tr("Hosted inference runs on Hugging Face servers, needs a token and may cost money."), 11.5, Font::Regular, t.muted);
        y += 26.0;
    } else {
        let b = tr("Stream into memory instead");
        let bw = ui.button_width(&b) + 8.0;
        if ui.button_enabled(ui.at(card.inset(20.0), 0.0, bw, y, 32.0), &b, ButtonKind::Normal, fits) {
            chosen = Some(RunMode::Stream);
        }
        y += 42.0;
    }
    // Keep a local copy: only on this click.
    let keep_state = ctx.model.as_mut().and_then(|m| m.remote.as_mut()).and_then(|r| r.keep.as_mut()).map(|j| match j.done() {
        None => (true, trf("Downloading… {}", &[&j.progress.get().1])),
        Some(Ok(p)) => (false, trf("Local copy kept in {}", &[&p.display()])),
        Some(Err(e)) => (false, e.clone()),
    });
    let k = tr("Keep a local copy");
    let kw = ui.button_width(&k) + 8.0;
    let busy = keep_state.as_ref().is_some_and(|s| s.0);
    if busy {
        ui.state.animating = true;
    }
    if ui.button_enabled(ui.at(card.inset(20.0), 0.0, kw, y, 28.0), &k, ButtonKind::Normal, !busy) {
        if let Some(r) = ctx.model.as_mut().and_then(|m| m.remote.as_mut()) {
            r.keep_local();
        }
    }
    let note = keep_state.map(|s| s.1).unwrap_or_else(|| trf("Downloads {} into the Hugging Face cache, so other tools can use it too.", &[&util::bytes(rm_total(ctx) as f64)]));
    ui.label(ui.at(card.inset(20.0), kw + 10.0, iw - kw - 10.0, y, 28.0), &note, 11.5, Font::Regular, t.muted);
    if let Some(mode) = chosen {
        choose(ctx, mode);
    }
    true
}

fn hosted_page(ui: &mut Ui, ctx: &mut Ctx, r: Rect, repo: &str, kind: crate::ready::Hosted) {
    let t = ui.theme.clone();
    let a = ui.at(r, 0.0, r.w.min(640.0), r.y, r.h);
    ui.label(Rect::new(a.x, a.y, a.w, 24.0), &tr("Runs on Hugging Face servers"), 15.0, Font::Bold, t.ink);
    let mut y = a.y + 30.0;
    y += ui.paragraph(Rect::new(a.x, y, a.w, 60.0), &trf("What you write is sent to Hugging Face, where {} runs. It needs a token, and may cost money on your Hugging Face account.", &[&repo]), 13.0, Font::Regular, t.ink2) + 14.0;
    if let Some(rm) = ctx.model.as_mut().and_then(|m| m.remote.as_mut()) {
        y += rm.task.draw(ui, Rect::new(a.x, y, a.w, 0.0), repo, kind) + 14.0;
    }
    let here = tr("Run it on this computer instead");
    let w = ui.button_width(&here).min(a.w);
    if ui.button(ui.at(a, 0.0, w, y, 30.0), &here, ButtonKind::Normal) {
        choose(ctx, RunMode::Stream);
    }
}

fn rm_total(ctx: &Ctx) -> u64 {
    ctx.model.as_ref().and_then(|m| m.remote.as_ref()).map_or(0, |r| r.total)
}

/// Switch a remote model's run mode (the engine and runners start afresh).
pub fn choose(ctx: &mut Ctx, mode: RunMode) {
    let Some(m) = ctx.model.as_mut() else { return };
    let Some(r) = m.remote.as_mut() else { return };
    match mode {
        RunMode::Stream => r.stream(),
        RunMode::Hosted => {
            r.mode = RunMode::Hosted;
            let repo = r.repo.clone();
            let s = &mut ctx.settings;
            if let Some(i) = s.providers.iter().position(|p| p.name == crate::settings::HF_PROVIDER) {
                s.providers[i].model = repo;
                s.provider = i;
            }
        }
        RunMode::Choose => r.mode = RunMode::Choose,
    }
    m.engine = None;
    m.translator = None;
    m.listener = None;
    m.audio = None;
    m.policy = None;
    m.forecaster = None;
    m.gnn = None;
    m.rec = None;
    m.generative = None;
    m.vision = None;
    m.vit = None;
    m.clip = None;
    m.diffusion = None;
    m.encoder = None;
    m.network = None;
    m.vlm = None;
}
