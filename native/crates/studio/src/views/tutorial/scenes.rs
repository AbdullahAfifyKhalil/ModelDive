//! Interactive animated diagrams and measured-number scenes for the Tutorial view.

use super::*;

// ---- the pictures ----

pub(super) fn accent(i: usize) -> Color {
    c([ORANGE, TEAL, BLUE, PINK, GOLD, PURPLE][i % 6])
}

/// Text in the stage's ink, centred in `r`.
pub(super) fn note(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, &numeric(s), r, size, Font::Mono, color, 0.5);
}

/// A label that is only a quantity ("0.42", "86%", "+1.3", "16 × 16 = 256", "0.12  …  3.4") in
/// the interface's digits; anything else (formulas, ids, words) unchanged.
pub(crate) fn numeric(s: &str) -> String {
    let quantity = s.chars().any(|c| c.is_ascii_digit()) && s.chars().all(|c| c.is_ascii_digit() || " .,%+-−×=…·".contains(c));
    if quantity {
        crate::lang::digits(s)
    } else {
        s.to_string()
    }
}

pub(super) const NEXT: [&str; 8] = [" and", ",", ".", " per", " again", " only", " then", " time"];
pub(super) const SENTENCE: [&str; 7] = ["The", " model", " reads", " one", " token", " at", " once"];

/// Whether a scene shows numbers that a run of the model can measure.
pub(super) fn uses_data(pic: Pic, f: &Facts) -> bool {
    if matches!(pic, Pic::VlmPatches | Pic::VlmConnector | Pic::VlmShare | Pic::VlmLooked | Pic::TsPieces | Pic::TsAttention | Pic::TsFan | Pic::GnnPass | Pic::GnnWeights | Pic::GnnSmooth | Pic::RecEmbed | Pic::RecDot | Pic::RecCross | Pic::RecAttend | Pic::GenGrid | Pic::GenGrow | Pic::GenWalk | Pic::GenLogdet | Pic::SoundCodec | Pic::SoundDelay | Pic::SoundGuide | Pic::VoiceSwap) {
        return true;
    }
    if matches!(f.kind, Some(ModelKind::Translation | ModelKind::SpeechToText | ModelKind::VisionEncoder)) {
        return seq_draws(pic, f.kind) || matches!(pic, Pic::Contrast | Pic::ZeroShot | Pic::Tokens | Pic::Map | Pic::Logits | Pic::Probs | Pic::Residual | Pic::Norm | Pic::Sweep | Pic::Weights | Pic::Causal);
    }
    if matches!(pic, Pic::SdLatent | Pic::SdSchedule | Pic::SdStep | Pic::SdUnet | Pic::SdCross | Pic::SdGuidance | Pic::SdSamplers | Pic::FlowSchedule | Pic::FlowBlocks | Pic::FlowPack) {
        return true;
    }
    match pic {
        Pic::Tokens | Pic::Sweep | Pic::Causal | Pic::Logits | Pic::Probs | Pic::Residual | Pic::Map | Pic::Norm | Pic::Quant | Pic::Kernel | Pic::Maps | Pic::Pool | Pic::Sentences | Pic::Lanes | Pic::Forget => true,
        Pic::Weights => f.family.is_none() || f.family == Some(Family::Transformer),
        _ => false,
    }
}

/// Whether this run measured what a scene needs.
pub(super) fn has_data(pic: Pic, m: &Measured) -> bool {
    if matches!(pic, Pic::TsPieces | Pic::TsAttention | Pic::TsFan) {
        return m.ts.is_some();
    }
    if matches!(pic, Pic::GnnPass | Pic::GnnWeights | Pic::GnnSmooth) {
        return m.gnn.is_some();
    }
    if matches!(pic, Pic::RecEmbed | Pic::RecDot | Pic::RecCross | Pic::RecAttend) {
        return m.rec.is_some();
    }
    if matches!(pic, Pic::SoundCodec | Pic::SoundDelay | Pic::SoundGuide) {
        return m.sound.as_ref().is_some_and(|s| s.music.is_some());
    }
    if pic == Pic::VoiceSwap {
        return m.sound.as_ref().is_some_and(|s| s.voice.is_some());
    }
    if matches!(pic, Pic::GenGrid | Pic::GenGrow | Pic::GenWalk) {
        return m.generative.is_some();
    }
    if matches!(pic, Pic::GenLogdet) {
        return m.generative.as_ref().is_some_and(|d| d.run.encoding.is_some());
    }
    if let Some(d) = &m.vlm {
        return matches!(pic, Pic::VlmPatches | Pic::VlmConnector) || (matches!(pic, Pic::VlmShare | Pic::VlmLooked) && !d.share.is_empty());
    }
    if let Some(d) = &m.sd {
        return match pic {
            Pic::SdLatent => !d.latents.is_empty(),
            Pic::SdSchedule => !d.train_sigmas.is_empty(),
            Pic::SdStep => d.step_maps.len() == 4,
            Pic::SdUnet => !d.stages.is_empty(),
            Pic::SdCross => !d.word_maps.is_empty(),
            Pic::SdGuidance => d.guidance.len() == 4,
            Pic::SdSamplers => !d.samplers.is_empty(),
            Pic::FlowSchedule => !d.shift_curves.is_empty(),
            Pic::FlowBlocks => !d.stages.is_empty(),
            Pic::FlowPack => d.grid.0 > 0 && !d.latents.is_empty(),
            _ => false,
        };
    }
    if let Some(s) = &m.seq {
        let vision = s.kind == data_seq::SeqKind::Vision;
        match pic {
            Pic::EncDec | Pic::Cross | Pic::Beam | Pic::Special => return !s.output.is_empty(),
            Pic::Spectro => return s.spectro.is_some(),
            Pic::SoundConv => return s.conv.is_some() && s.spectro.is_some(),
            Pic::Patches => return m.picture.is_some(),
            Pic::Lookup => return vision && s.patch_vecs.is_some(),
            Pic::Sweep | Pic::Weights | Pic::Causal if vision => return s.patch_attn.is_some(),
            Pic::Pooled => return s.pooled.is_some(),
            _ => {}
        }
    }
    match pic {
        Pic::Tokens => !m.tokens.is_empty() && m.tokens.iter().any(|t| t.1 != 0),
        Pic::Sweep | Pic::Causal | Pic::Weights => m.has_attention(),
        Pic::Logits | Pic::Probs => !m.top.is_empty(),
        Pic::Residual => m.stream.len() > 1,
        Pic::Map => m.points.len() > 4,
        Pic::Sentences | Pic::Contrast => m.sentences.len() > 2,
        Pic::ZeroShot => !m.top.is_empty(),
        Pic::Lanes => !m.lives.is_empty(),
        Pic::Forget => m.kept_bins > 0 && m.kept.len() == m.kept_bins * m.tokens.len(),
        Pic::Norm => !m.norm_before.is_empty(),
        Pic::Quant => m.hist.is_some(),
        Pic::Kernel => !m.kernels.is_empty() && !m.maps.is_empty() && m.picture.is_some(),
        Pic::Maps => !m.maps.is_empty(),
        Pic::Pool => !m.pooled.is_empty() && !m.maps.is_empty(),
        _ => false,
    }
}

pub(super) fn draw_pic(ui: &mut Ui, r: Rect, pic: Pic, t: f32, f: &Facts, m: Option<&Measured>) {
    // The file's own quantisation beats any estimate made from dequantised values.
    if let (Pic::Quant, Some(h)) = (pic, &f.file_quant) {
        return hist_scene(ui, r, t, h);
    }
    if let Some(d) = m.and_then(|m| m.generative.as_ref()) {
        match pic {
            Pic::GenGrid => return crate::views::tutorial_gen::grid(ui, r, t, d),
            Pic::GenGrow => return crate::views::tutorial_gen::growing(ui, r, t, d),
            Pic::GenWalk => return crate::views::tutorial_gen::walk(ui, r, t, d),
            Pic::GenLogdet => return crate::views::tutorial_gen::logdets(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.sound.as_ref()) {
        match (pic, &d.music, &d.voice) {
            (Pic::SoundCodec, Some(mu), _) => return crate::views::tutorial_sound::codec(ui, r, t, mu),
            (Pic::SoundDelay, Some(mu), _) => return crate::views::tutorial_sound::delay(ui, r, t, mu),
            (Pic::SoundGuide, Some(mu), _) => return crate::views::tutorial_sound::guidance(ui, r, t, mu),
            (Pic::VoiceSwap, _, Some(v)) => return crate::views::tutorial_sound::voice(ui, r, t, v),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.rec.as_ref()) {
        match pic {
            Pic::RecEmbed => return crate::views::tutorial_rec::embed(ui, r, t, d),
            Pic::RecDot => return crate::views::tutorial_rec::dot(ui, r, t, d),
            Pic::RecCross => return crate::views::tutorial_rec::cross(ui, r, t, d),
            Pic::RecAttend => return crate::views::tutorial_rec::attend(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.gnn.as_ref()) {
        match pic {
            Pic::GnnPass => return crate::views::tutorial_gnn::passing(ui, r, t, d),
            Pic::GnnWeights => return crate::views::tutorial_gnn::weights(ui, r, t, d),
            Pic::GnnSmooth => return crate::views::tutorial_gnn::smoothing(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.ts.as_ref()) {
        match pic {
            Pic::TsPieces => return crate::views::tutorial_ts::pieces(ui, r, t, d),
            Pic::TsAttention => return crate::views::tutorial_ts::attention(ui, r, t, d),
            Pic::TsFan => return crate::views::tutorial_ts::probabilistic(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.vlm.as_ref()) {
        use crate::views::tutorial_vlm as vlm;
        match pic {
            Pic::VlmPatches => return vlm::patches(ui, r, t, d),
            Pic::VlmConnector => return vlm::connector(ui, r, t, d),
            Pic::VlmShare => return vlm::share(ui, r, t, d),
            Pic::VlmLooked => return vlm::looked(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.sd.as_ref()) {
        use crate::views::tutorial_sd as sd;
        match pic {
            Pic::SdLatent => return sd::latent(ui, r, t, d),
            Pic::SdSchedule => return sd::schedule(ui, r, t, d),
            Pic::SdStep => return sd::step(ui, r, t, d),
            Pic::SdUnet => return sd::unet(ui, r, t, d),
            Pic::SdCross => return sd::cross(ui, r, t, d),
            Pic::SdGuidance => return sd::guidance(ui, r, t, d),
            Pic::SdSamplers => return sd::samplers(ui, r, t, d),
            Pic::FlowSchedule => return sd::flow_schedule(ui, r, t, d),
            Pic::FlowBlocks => return sd::blocks(ui, r, t, d),
            Pic::FlowPack => return sd::pack(ui, r, t, d),
            _ => {}
        }
    }
    if let Some((m, s)) = m.and_then(|m| m.seq.as_ref().map(|s| (m, s))) {
        let vision = s.kind == data_seq::SeqKind::Vision;
        match pic {
            Pic::EncDec => return seq_draw::encdec(ui, r, t, m, s),
            Pic::Cross => return seq_draw::cross(ui, r, t, s),
            Pic::Spectro => return seq_draw::spectro(ui, r, t, s),
            Pic::SoundConv => return seq_draw::conv(ui, r, t, s),
            Pic::Beam => return seq_draw::beam(ui, r, t, s),
            Pic::Special => return seq_draw::special(ui, r, t, s),
            Pic::Patches => return stage_patches(ui, r, t, f, Some(m)),
            Pic::Lookup if vision => return seq_draw::patch_embed(ui, r, t, m, s),
            Pic::Sweep | Pic::Weights | Pic::Causal if vision => return seq_draw::patch_attention(ui, r, t, m, s),
            Pic::Pooled => return seq_draw::pooled(ui, r, t, m, s),
            _ => {}
        }
    }
    if let Some(m) = m {
        match pic {
            Pic::Tokens => return real_tokens(ui, r, t, m),
            Pic::Sweep => return real_sweep(ui, r, t, m),
            Pic::Causal => return real_pattern(ui, r, t, m, f),
            Pic::Weights => return real_row(ui, r, t, m),
            Pic::Logits => return real_logits(ui, r, t, m, f),
            Pic::Probs => return real_probs(ui, r, t, m),
            Pic::Residual => return real_stream(ui, r, t, m),
            Pic::Map => return real_map(ui, r, t, m),
            Pic::Lanes if !m.lives.is_empty() => return real_lanes(ui, r, t, m),
            Pic::Forget if m.kept_bins > 0 && m.kept.len() == m.kept_bins * m.tokens.len() => return real_forget(ui, r, t, m),
            Pic::ZeroShot if !m.top.is_empty() => {
                real_bars(ui, r, ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0)), m);
                return note(ui, Rect::new(r.x, r.y, r.w, 18.0), "s = τ · cos(image, text)   →   p = softmax(s)", 13.0, c(MUTED));
            }
            Pic::Sentences | Pic::Contrast if m.sentences.len() > 2 => {
                scatter(ui, r, t, &m.sentences);
                return note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &m.pool_name, 11.0, c(MUTED));
            }
            Pic::Norm => return real_norm(ui, r, t, m),
            Pic::Quant => return real_quant(ui, r, t, m),
            Pic::Kernel => return real_kernel(ui, r, t, m),
            Pic::Maps => return real_maps(ui, r, t, m),
            Pic::Pool => return real_pool(ui, r, t, m),
            _ => {}
        }
    }
    match pic {
        Pic::Probs => pic_weights(ui, r, t),
        Pic::Check => {}
        Pic::File => pic_file(ui, r, t, f),
        Pic::Stack => pic_stack(ui, r, t, f),
        Pic::Tokens => pic_tokens(ui, r, t, f),
        Pic::Vocab => pic_vocab(ui, r, t, f),
        Pic::Lookup => pic_lookup(ui, r, t, f),
        Pic::Map => sketch_map(ui, r, t, f),
        Pic::Sweep => pic_sweep(ui, r, t),
        Pic::Weights => pic_weights(ui, r, t),
        Pic::Causal => pic_causal(ui, r, t, f),
        Pic::Heads => pic_heads(ui, r, t, f),
        Pic::Groups => pic_groups(ui, r, t, f),
        Pic::Cache => pic_cache(ui, r, t, f),
        Pic::Ffn => pic_ffn(ui, r, t, f),
        Pic::Experts => pic_experts(ui, r, t, f),
        Pic::Residual => pic_residual(ui, r, t, f),
        Pic::Norm => sketch_norm(ui, r, t),
        Pic::Rope => pic_rope(ui, r, t, f),
        Pic::Logits => pic_logits(ui, r, t, f),
        Pic::Sampling => pic_sampling(ui, r, t),
        Pic::Quant => sketch_quant(ui, r, t, f),
        Pic::QuantBlocks => pic_qblocks(ui, r, t, f),
        Pic::EncDec => pic_encdec(ui, r, t, f),
        Pic::Cross => glyph(ui, r, Anim::CrossAttention, t),
        Pic::Spectro => pic_spectro(ui, r, t, f),
        Pic::SoundConv => pic_soundconv(ui, r, t),
        Pic::Patches => stage_patches(ui, r, t, f, m),
        Pic::Pooled | Pic::Sentences | Pic::Contrast => pic_pooled(ui, r, t),
        Pic::ZeroShot => pic_weights(ui, r, t),
        Pic::Towers => pic_towers(ui, r, t, f),
        Pic::Lanes => glyph(ui, r, Anim::Recurrent, t),
        Pic::Forget => pic_gates(ui, r, t),
        Pic::NetFile => pic_netfile(ui, r, t, f),
        Pic::Kernel => sketch_kernel(ui, r, t),
        Pic::Maps => real_maps(ui, r, t, &data::sketch_conv()),
        Pic::Pool => sketch_pool(ui, r, t),
        Pic::Activation => glyph(ui, r, Anim::Activation, t),
        Pic::Lattice => glyph(ui, r, Anim::Mlp, t),
        Pic::Unroll => glyph(ui, r, Anim::Recurrent, t),
        Pic::Gates => pic_gates(ui, r, t),
        Pic::Swiglu => pic_swiglu(ui, r, t, f),
        Pic::Hourglass => glyph(ui, r, Anim::Bottleneck, t),
        Pic::Classes => pic_classes(ui, r, t, f),
        Pic::Ops => pic_ops(ui, r, t, f),
        Pic::Beam => glyph(ui, r, Anim::Sampling, t),
        Pic::Special => glyph(ui, r, Anim::Tokens, t),
        Pic::Glyph(a) => glyph(ui, r, a, t),
        // Diffusion scenes while the run is pending (or could not be made): the term's picture.
        Pic::SdLatent => glyph(ui, r, Anim::Bottleneck, t),
        Pic::SdSchedule => glyph(ui, r, Anim::Schedule, t),
        Pic::SdStep | Pic::SdSamplers | Pic::FlowSchedule => glyph(ui, r, Anim::Diffusion, t),
        Pic::FlowBlocks | Pic::FlowPack => glyph(ui, r, Anim::CrossAttention, t),
        Pic::SdUnet => glyph(ui, r, Anim::UShape, t),
        Pic::SdCross => glyph(ui, r, Anim::CrossAttention, t),
        Pic::SdGuidance => glyph(ui, r, Anim::Guidance, t),
        Pic::VlmPatches => glyph(ui, r, Anim::Patches, t),
        Pic::VlmConnector => glyph(ui, r, Anim::Embed, t),
        Pic::VlmShare => glyph(ui, r, Anim::Attention, t),
        Pic::VlmLooked => glyph(ui, r, Anim::CrossAttention, t),
        Pic::TsPieces => glyph(ui, r, Anim::Patches, t),
        Pic::TsAttention => glyph(ui, r, Anim::Attention, t),
        Pic::TsFan => glyph(ui, r, Anim::Sampling, t),
        Pic::GnnPass => glyph(ui, r, Anim::Mlp, t),
        Pic::GnnWeights => glyph(ui, r, Anim::Attention, t),
        Pic::GnnSmooth => glyph(ui, r, Anim::Curve, t),
        Pic::SoundCodec => glyph(ui, r, Anim::Spectrogram, t),
        Pic::SoundDelay => glyph(ui, r, Anim::Tokens, t),
        Pic::SoundGuide => glyph(ui, r, Anim::Guidance, t),
        Pic::VoiceSwap => glyph(ui, r, Anim::Spectrogram, t),
        Pic::RecEmbed => glyph(ui, r, Anim::Embed, t),
        Pic::RecDot | Pic::RecCross => glyph(ui, r, Anim::Mlp, t),
        Pic::RecAttend => glyph(ui, r, Anim::Attention, t),
        Pic::GenGrid => glyph(ui, r, Anim::Sampling, t),
        Pic::GenGrow => glyph(ui, r, Anim::Diffusion, t),
        Pic::GenWalk | Pic::GenLogdet => glyph(ui, r, Anim::Curve, t),
    }
}

/// A glossary animation, centred at a comfortable size and faded in.
pub(super) fn glyph(ui: &mut Ui, r: Rect, a: Anim, t: f32) {
    let w = r.w.min(760.0);
    let h = r.h.min(w * 0.42).min(320.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    glossary::animate(ui, g, a, t);
    fade_in(ui, r, t);
}

/// Cover the picture with the stage colour while it appears.
pub(super) fn fade_in(ui: &mut Ui, r: Rect, t: f32) {
    let k = phase(t, 0.0, 0.7, Ease::OutCubic);
    if k < 1.0 {
        ui.canvas.fill_rect(r.inset(-24.0), c(BG).with_alpha(1.0 - k));
    }
}

pub(super) fn pic_file(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let k = phase(t, 0.2, 1.2, Ease::OutCubic);
    let (cx, cy) = (r.x + r.w * 0.24, r.y + r.h / 2.0);
    let fw = (r.h * 0.5).min(150.0);
    let fh = fw * 1.25;
    let file = Rect::new(cx - fw / 2.0, cy - fh / 2.0, fw, fh);
    ui.canvas.fill_round_rect(file, 10.0, white(0.08));
    ui.canvas.stroke_round_rect(file, 10.0, 1.5, white(0.3));
    ui.canvas.fill_triangle([(file.right() - 26.0, file.y), (file.right(), file.y + 26.0), (file.right() - 26.0, file.y + 26.0)], white(0.2));
    note(ui, Rect::new(file.x, file.y + fh * 0.36, fw, 20.0), &f.format, 14.0, c(GOLD));
    note(ui, Rect::new(file.x, file.y + fh * 0.52, fw, 18.0), &util::bytes(f.bytes), 12.0, c(INK));
    note(ui, Rect::new(file.x, file.y + fh * 0.66, fw, 18.0), &trf("{} tensors", &[&n(f.tensors as i64)]), 11.0, c(MUTED));
    // Tensors fly out into a wall of blocks.
    let cols = 24usize;
    let rows = 10usize;
    let wall = Rect::new(r.x + r.w * 0.44, r.y + r.h * 0.12, r.w * 0.52, r.h * 0.76);
    let cw = wall.w / cols as f32;
    let ch = wall.h / rows as f32;
    for j in 0..rows {
        for i in 0..cols {
            let idx = j * cols + i;
            let delay = 0.2 + (idx as f32 / (cols * rows) as f32) * 1.4;
            let kk = ease(Ease::OutCubic, ((t - delay) / 0.6).clamp(0.0, 1.0));
            if kk <= 0.0 {
                continue;
            }
            let to = (wall.x + i as f32 * cw, wall.y + j as f32 * ch);
            let from = (file.right() - 10.0, cy);
            let x = motion::lerp(from.0, to.0, kk);
            let y = motion::lerp(from.1, to.1, kk);
            let v = hash01(i as u32, j as u32);
            let shimmer = 0.15 * wave(t, 3.0, v);
            ui.canvas.fill_round_rect(Rect::new(x, y, cw - 2.0, ch - 2.0), 2.0, accent((v * 3.0) as usize).with_alpha((0.25 + 0.5 * v + shimmer) * kk));
        }
    }
    note(ui, Rect::new(wall.x, wall.bottom() + 8.0, wall.w, 18.0), &trf("{} parameters", &[&util::count(f.params)]), 13.0, c(INK).with_alpha(k));
}

pub(super) fn pic_stack(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = f.layers.max(1) as usize;
    let shown = layers.min(40);
    let k = phase(t, 0.1, 1.6, Ease::OutCubic);
    let w = (r.w * 0.5).min(520.0);
    let x = r.x + (r.w - w) / 2.0;
    let slab = (r.h - 30.0) / shown as f32;
    for i in 0..shown {
        let appear = ease(Ease::OutBack, ((k * shown as f32 * 1.2 - i as f32) / 3.0).clamp(0.0, 1.0));
        let y = r.bottom() - 20.0 - (i + 1) as f32 * slab;
        let skew = 12.0 * (1.0 - appear);
        let col = c(BLUE).mix(c(TEAL), i as f32 / shown as f32);
        ui.canvas.fill_round_rect(Rect::new(x + skew, y + 1.0, w * appear, (slab - 2.0).max(1.5)), 2.0, col.with_alpha(0.35 + 0.3 * appear));
    }
    // A token climbing through the stack.
    let climb = looped(t, 4.0);
    let ty = r.bottom() - 20.0 - climb * shown as f32 * slab;
    ui.canvas.fill_circle(x + w / 2.0, ty, 7.0, c(ORANGE));
    ui.canvas.stroke_circle(x + w / 2.0, ty, 10.0 + 4.0 * pulse(t, 1.0), 1.0, c(ORANGE).with_alpha(0.5));
    let label = trf("{} layers", &[&layers]);
    note(ui, Rect::new(x + w + 16.0, r.y + r.h / 2.0 - 10.0, (r.right() - x - w - 16.0).max(60.0), 20.0), &label, 13.0, c(INK));
    // The width as a ruler under the stack.
    ui.canvas.line(x, r.bottom() - 6.0, x + w, r.bottom() - 6.0, 1.0, white(0.3));
    note(ui, Rect::new(x, r.bottom() - 4.0, w, 16.0), &format!("d = {}", f.width), 11.0, c(MUTED));
}

/// Two stacks of layers, picture and text, joined at the shared space.
pub(super) fn pic_towers(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let k = phase(t, 0.1, 1.6, Ease::OutCubic);
    let w = (r.w * 0.22).min(240.0);
    let top = r.y + 40.0;
    let base = r.bottom() - 40.0;
    let towers = [(f.layers.max(1) as usize, f.width, r.x + r.w * 0.28, BLUE, "image"), (f.text_layers.max(1) as usize, f.text_width, r.x + r.w * 0.72, TEAL, "text")];
    let most = towers.iter().map(|t| t.0).max().unwrap_or(1).min(40);
    let slab = (base - top - 30.0) / most as f32;
    for (layers, width, cx, col, name) in towers {
        let shown = layers.min(40);
        for i in 0..shown {
            let appear = ((k * shown as f32 * 1.2 - i as f32) / 3.0).clamp(0.0, 1.0);
            let y = base - (i + 1) as f32 * slab;
            ui.canvas.fill_round_rect(Rect::new(cx - w / 2.0, y + 1.0, w * appear, (slab - 2.0).max(1.5)), 2.0, c(col).with_alpha(0.3 + 0.35 * appear));
        }
        note(ui, Rect::new(cx - w, base + 6.0, 2.0 * w, 16.0), &format!("{name}  L = {layers}  d = {width}"), 11.0, c(MUTED));
        let ty = base - looped(t, 4.0) * shown as f32 * slab;
        ui.canvas.fill_circle(cx, ty, 6.0, c(ORANGE));
        ui.canvas.line(cx, base - shown as f32 * slab, r.x + r.w / 2.0, top, 1.5, c(GOLD).with_alpha(0.6 * k));
    }
    ui.canvas.fill_circle(r.x + r.w / 2.0, top, 9.0 + 3.0 * pulse(t, 1.0), c(GOLD));
    note(ui, Rect::new(r.x, r.y + 4.0, r.w, 18.0), &format!("cos(image, text)   ·   {} dims", f.proj), 13.0, c(GOLD));
}

pub(super) fn pic_tokens(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let size = 26.0;
    let split = phase(t, 0.8, 1.2, Ease::InOutCubic);
    let ids = phase(t, 2.2, 0.8, Ease::OutCubic);
    let gap = 18.0 * split;
    let widths: Vec<f32> = SENTENCE.iter().map(|p| ui.text_width(p, size, Font::Mono)).collect();
    let total: f32 = widths.iter().sum::<f32>() + gap * (SENTENCE.len() - 1) as f32;
    let mut x = r.x + (r.w - total) / 2.0;
    let y = r.y + r.h * 0.42;
    let vocab: Vec<(usize, String)> = f.vocab_sample.clone();
    for (i, p) in SENTENCE.iter().enumerate() {
        let w = widths[i];
        let chip = Rect::new(x - 6.0, y - size, w + 12.0, size * 1.5);
        ui.canvas.fill_round_rect(chip, 6.0, accent(i).with_alpha(0.06 + 0.22 * split));
        if split > 0.0 {
            ui.canvas.stroke_round_rect(chip, 6.0, 1.0, accent(i).with_alpha(0.6 * split));
        }
        ui.text.draw(ui.canvas, p, x, y + size * 0.15, size, Font::Mono, c(INK));
        let id = f.sentence_ids.get(i).copied().flatten().map(|v| v as i64).unwrap_or_else(|| (vocab.get(i * 3).map(|v| v.0).unwrap_or(100 + i * 997) as i64 % f.vocab.max(1)).max(0));
        ui.canvas.line(chip.x + chip.w / 2.0, chip.bottom() + 4.0, chip.x + chip.w / 2.0, chip.bottom() + 4.0 + 18.0 * ids, 1.0, accent(i).with_alpha(0.6 * ids));
        note(ui, Rect::new(chip.x - 20.0, chip.bottom() + 24.0, chip.w + 40.0, 20.0), &id.to_string(), 15.0, accent(i).with_alpha(ids));
        x += w + gap;
    }
}

pub(super) fn pic_vocab(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let cols = 8usize;
    let rows = 7usize;
    let cw = r.w / cols as f32;
    let ch = (r.h - 30.0) / rows as f32;
    let scroll = (t * 0.6) as usize;
    let sample = &f.vocab_sample;
    for j in 0..rows {
        for i in 0..cols {
            let idx = (j + scroll) * cols + i;
            let appear = phase(t, (j * cols + i) as f32 * 0.015, 0.4, Ease::OutCubic);
            let cell = Rect::new(r.x + i as f32 * cw + 4.0, r.y + j as f32 * ch + 4.0, cw - 8.0, ch - 8.0);
            let lit = hash01(idx as u32, 3) > 0.9;
            ui.canvas.fill_round_rect(cell, 5.0, if lit { c(TEAL).with_alpha(0.22 * appear) } else { white(0.05 * appear) });
            let (tid, word) = if sample.is_empty() { (idx * 1013 % f.vocab.max(1) as usize, format!("#{}", idx)) } else { sample[idx % sample.len()].clone() };
            ui.text.draw_in(ui.canvas, &word, Rect::new(cell.x, cell.y + 4.0, cell.w, cell.h * 0.55), 14.0, Font::Mono, c(INK).with_alpha(appear), 0.5);
            ui.text.draw_in(ui.canvas, &tid.to_string(), Rect::new(cell.x, cell.y + cell.h * 0.55, cell.w, cell.h * 0.4), 10.5, Font::Mono, c(MUTED).with_alpha(appear), 0.5);
        }
    }
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), &format!("V = {}", util::thousands(f.vocab.max(0) as u64)), 14.0, c(GOLD));
}

pub(super) fn pic_lookup(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // The table: many rows, one picked, its row sliding out as a vector.
    let rows = 26usize;
    let table = Rect::new(r.x + r.w * 0.06, r.y, r.w * 0.36, r.h - 26.0);
    let rh = table.h / rows as f32;
    let pick = ((t / 3.0) as usize * 7 + 9) % rows;
    let k = ease(Ease::InOutCubic, (looped(t, 3.0) * 2.0 - 0.3).clamp(0.0, 1.0));
    for j in 0..rows {
        for i in 0..24 {
            let v = hash01(i as u32, j as u32 + 300);
            let cell = Rect::new(table.x + i as f32 * table.w / 24.0, table.y + j as f32 * rh, table.w / 24.0 - 1.0, rh - 1.0);
            let col = if v > 0.5 { c(ORANGE).with_alpha((v - 0.5) * 1.2) } else { c(BLUE).with_alpha((0.5 - v) * 1.2) };
            ui.canvas.fill_rect(cell, if j == pick { col.with_alpha(1.0) } else { col.with_alpha(0.35) });
        }
    }
    ui.canvas.stroke_round_rect(Rect::new(table.x - 3.0, table.y + pick as f32 * rh - 2.0, table.w + 6.0, rh + 3.0), 3.0, 1.5, c(GOLD));
    note(ui, Rect::new(table.x, table.bottom() + 4.0, table.w, 18.0), &format!("E ∈ ℝ^({} × {})", f.vocab, f.width), 12.0, c(MUTED));
    let id_r = Rect::new(table.x - r.w * 0.055, table.y + pick as f32 * rh - 8.0, r.w * 0.05, rh + 16.0);
    note(ui, id_r, &format!("{}", (pick * 4099) % f.vocab.max(1) as usize), 11.0, c(GOLD));
    // The vector.
    let vec_r = Rect::new(r.x + r.w * 0.56, r.y + r.h * 0.4, r.w * 0.38, 26.0);
    let from_y = table.y + pick as f32 * rh;
    let y = motion::lerp(from_y, vec_r.y, k);
    let x = motion::lerp(table.x, vec_r.x, k);
    let w = motion::lerp(table.w, vec_r.w, k);
    let h = motion::lerp(rh, vec_r.h, k);
    for i in 0..24 {
        let v = hash01(i as u32, pick as u32 + 300);
        let col = if v > 0.5 { c(ORANGE).with_alpha((v - 0.5) * 2.0) } else { c(BLUE).with_alpha((0.5 - v) * 2.0) };
        ui.canvas.fill_rect(Rect::new(x + i as f32 * w / 24.0, y, w / 24.0 - 1.0, h), col);
    }
    note(ui, Rect::new(vec_r.x, vec_r.bottom() + 10.0, vec_r.w, 18.0), &format!("x ∈ ℝ^{}", f.width), 13.0, c(INK).with_alpha(k));
}

/// The sample sentence as chips along a row; returns their centres.
pub(super) fn token_row(ui: &mut Ui, r: Rect, y: f32, size: f32, lit: &dyn Fn(usize) -> f32) -> Vec<(f32, f32)> {
    let widths: Vec<f32> = SENTENCE.iter().map(|p| ui.text_width(p.trim(), size, Font::Mono) + 18.0).collect();
    let gap = 14.0;
    let total: f32 = widths.iter().sum::<f32>() + gap * (SENTENCE.len() - 1) as f32;
    let mut x = r.x + (r.w - total) / 2.0;
    let mut out = Vec::new();
    for (i, p) in SENTENCE.iter().enumerate() {
        let w = widths[i];
        let l = lit(i);
        let chip = Rect::new(x, y - size, w, size * 2.0);
        ui.canvas.fill_round_rect(chip, 6.0, c(BLUE).with_alpha(0.12 + 0.6 * l));
        ui.text.draw_in(ui.canvas, p.trim(), chip, size, Font::Mono, c(INK), 0.5);
        out.push((x + w / 2.0, y));
        x += w + gap;
    }
    out
}

pub(super) fn pic_sweep(ui: &mut Ui, r: Rect, t: f32) {
    let n = SENTENCE.len();
    let q = ((t / 2.2) as usize + 2) % n;
    let local = looped(t, 2.2);
    let weights: Vec<f32> = (0..n).map(|j| if j <= q { (0.25 + hash01(q as u32, j as u32)).powi(2) * if j == q { 1.3 } else { 1.0 } } else { 0.0 }).collect();
    let s: f32 = weights.iter().sum::<f32>().max(1e-3);
    let keys_y = r.y + r.h * 0.3;
    let sweep = ease(Ease::InOutCubic, (local * 1.6).min(1.0));
    let lit = |j: usize| if j <= q && (j as f32) <= sweep * q as f32 + 0.01 { weights[j] / s } else { 0.0 };
    let centers = token_row(ui, r, keys_y, 15.0, &|j| lit(j) * 1.4);
    let (qx, _) = centers[q];
    let qy = r.bottom() - 50.0;
    for (j, (x, y)) in centers.iter().enumerate() {
        let w = lit(j);
        if j <= q && w > 0.0 {
            let pts = motion::bezier((qx, qy - 14.0), ((qx + x) / 2.0, (qy + y) / 2.0 + 30.0), (*x, y + 18.0), 20);
            ui.canvas.polyline(&pts, 1.0 + 7.0 * w, c(ORANGE).with_alpha(0.25 + 0.75 * w));
            note(ui, Rect::new(x - 30.0, y - 40.0, 60.0, 16.0), &format!("{:.2}", w), 11.0, c(GOLD).with_alpha(0.4 + 0.6 * w));
        } else if j > q {
            ui.canvas.fill_round_rect(Rect::new(x - 3.0, y - 3.0, 6.0, 6.0), 3.0, white(0.2));
        }
    }
    ui.canvas.fill_circle(qx, qy, 12.0, c(ORANGE));
    ui.canvas.stroke_circle(qx, qy, 16.0 + 6.0 * pulse(t, 1.1), 1.2, c(ORANGE).with_alpha(0.45));
    note(ui, Rect::new(qx - 60.0, qy + 16.0, 120.0, 16.0), "q", 13.0, c(ORANGE));

}

pub(super) fn pic_weights(ui: &mut Ui, r: Rect, t: f32) {
    let w = r.w.min(720.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + 10.0, w, r.h - 50.0);
    glossary::softmax_bars(ui, g, t, 1.0);
    note(ui, Rect::new(r.x, r.bottom() - 26.0, r.w, 22.0), "pᵢ = e^{zᵢ} / Σ e^{zⱼ}", 15.0, c(GOLD));
    fade_in(ui, r, t);
}

pub(super) fn pic_causal(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n = 10usize;
    let side = (r.h - 20.0).min(r.w * 0.5);
    let cell = side / n as f32;
    let ox = r.x + (r.w - side) / 2.0;
    let oy = r.y + (r.h - side) / 2.0;
    let fill = phase(t, 0.3, 3.0, Ease::Linear) * (n * n) as f32;
    let causal = f.kind != Some(ModelKind::SpeechToText) && f.kind != Some(ModelKind::VisionEncoder);
    for i in 0..n {
        for j in 0..n {
            let idx = (i * n + j) as f32;
            let cr = Rect::new(ox + j as f32 * cell + 1.0, oy + i as f32 * cell + 1.0, cell - 2.0, cell - 2.0);
            let masked = causal && j > i;
            if masked {
                ui.canvas.fill_rect(cr, white(0.025));
                continue;
            }
            let v = hash01(i as u32, j as u32 + 17).powi(2) + if j == 0 { 0.4 } else { 0.0 } + if i == j { 0.3 } else { 0.0 };
            let a = if idx <= fill { 1.0 } else { 0.0 };
            ui.canvas.fill_rect(cr, c(TEAL).with_alpha((0.1 + 0.8 * v.min(1.0)) * a));
        }
    }
    if causal {
        let k = phase(t, 3.2, 0.8, Ease::OutCubic);
        ui.canvas.line(ox, oy, ox + side * k, oy + side * k, 2.0, c(GOLD).with_alpha(0.8));
        note(ui, Rect::new(ox + side * 0.55, oy + side * 0.12, side * 0.45, 18.0), "−∞", 15.0, c(MUTED).with_alpha(k));
    }
    note(ui, Rect::new(ox - 50.0, oy + side / 2.0 - 8.0, 40.0, 16.0), "q", 13.0, c(ORANGE));
    note(ui, Rect::new(ox, oy - 20.0, side, 16.0), "k", 13.0, c(BLUE));
}

pub(super) fn pic_heads(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let heads = f.heads.max(1) as usize;
    let shown = heads.min(32);
    let split = ease(Ease::InOutCubic, (pulse(t, 6.0) * 1.6 - 0.2).clamp(0.0, 1.0));
    let k_in = phase(t, 0.0, 0.8, Ease::OutCubic);
    let w = r.w * 0.86;
    let x0 = r.x + (r.w - w) / 2.0;
    let seg = w / shown as f32;
    let cy = r.y + r.h * 0.5;
    note(ui, Rect::new(x0, r.y, w, 18.0), &format!("d = {} = {} × {}", f.width, heads, f.head_dim), 13.0, c(INK).with_alpha(k_in));
    for i in 0..shown {
        let spread = (i as f32 - (shown as f32 - 1.0) / 2.0) * 4.0 * split;
        let lift = (if i % 2 == 0 { -1.0 } else { 1.0 }) * r.h * 0.16 * split;
        let x = x0 + seg * i as f32 + spread;
        let rect = Rect::new(x + 1.0, cy - 10.0 + lift, seg - 3.0, 20.0);
        ui.canvas.fill_round_rect(rect, 3.0, accent(i).with_alpha(0.75 * k_in));
        if split > 0.4 {
            // Each head's own little attention pattern.
            let a = (split - 0.4) / 0.6;
            let py = if lift < 0.0 { rect.y - 26.0 } else { rect.bottom() + 6.0 };
            for b in 0..4 {
                let h = 4.0 + 16.0 * hash01(i as u32, b + (t * 0.5) as u32);
                ui.canvas.fill_rect(Rect::new(rect.x + b as f32 * (rect.w / 4.0), py + 20.0 - h, (rect.w / 4.0 - 1.0).max(1.0), h), accent(i).with_alpha(0.55 * a));
            }
        }
    }
    if heads > shown {
        note(ui, Rect::new(x0, r.bottom() - 18.0, w, 16.0), &trf("{} of {}", &[&shown, &heads]), 11.0, c(MUTED));
    }
}

pub(super) fn pic_groups(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let heads = f.heads.max(1) as usize;
    let kv = f.kv_heads.clamp(1, heads as i64) as usize;
    let qs = heads.min(32);
    let ks = kv.min(qs);
    let w = r.w * 0.86;
    let x0 = r.x + (r.w - w) / 2.0;
    let qy = r.y + r.h * 0.22;
    let ky = r.y + r.h * 0.74;
    let k = phase(t, 0.3, 1.5, Ease::InOutCubic);
    let group = (qs / ks).max(1);
    let qx = |i: usize| x0 + w * (i as f32 + 0.5) / qs as f32;
    let kx = |j: usize| x0 + w * (j as f32 + 0.5) / ks as f32;
    for i in 0..qs {
        let g = (i / group).min(ks - 1);
        let lit = 0.35 + 0.65 * pulse(t + g as f32 * 0.3, 2.5);
        ui.canvas.line(qx(i), qy + 9.0, motion::lerp(qx(i), kx(g), k), motion::lerp(qy + 9.0, ky - 11.0, k), 1.2, accent(g).with_alpha(0.5 * lit));
    }
    let qw = (w / qs as f32 - 3.0).clamp(4.0, 22.0);
    for i in 0..qs {
        let g = (i / group).min(ks - 1);
        ui.canvas.fill_round_rect(Rect::new(qx(i) - qw / 2.0, qy - 9.0, qw, 18.0), 3.0, accent(g).with_alpha(0.8));
    }
    let kw = (w / ks as f32 - 8.0).clamp(10.0, 60.0);
    for j in 0..ks {
        ui.canvas.fill_round_rect(Rect::new(kx(j) - kw / 2.0, ky - 11.0, kw, 22.0), 4.0, accent(j));
    }
    note(ui, Rect::new(r.x, qy - 34.0, r.w, 16.0), &format!("Q × {heads}"), 12.0, c(INK));
    note(ui, Rect::new(r.x, ky + 18.0, r.w, 16.0), &format!("K, V × {kv}"), 12.0, c(INK));
}

pub(super) fn pic_cache(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = (f.layers.max(1) as usize).min(16);
    let steps = 24usize;
    let filled = ((looped(t, 8.0) * (steps as f32 + 4.0)) as usize).min(steps);
    let cw = (r.w - 60.0) / steps as f32;
    let rh = (r.h - 40.0) / layers as f32;
    for l in 0..layers {
        let y = r.y + l as f32 * rh;
        for s in 0..steps {
            let x = r.x + 50.0 + s as f32 * cw;
            let on = s < filled;
            let fresh = on && s + 1 == filled;
            let half = (rh - 3.0) / 2.0;
            ui.canvas.fill_rect(Rect::new(x, y, cw - 2.0, half), if fresh { c(ORANGE) } else if on { c(BLUE).with_alpha(0.6) } else { white(0.04) });
            ui.canvas.fill_rect(Rect::new(x, y + half + 1.0, cw - 2.0, half), if fresh { c(ORANGE) } else if on { c(TEAL).with_alpha(0.6) } else { white(0.04) });
        }
        if l == 0 {
            ui.text.draw(ui.canvas, "K V", r.x, y + rh * 0.8, 10.0, Font::Mono, c(MUTED));
        }
    }
    let total = f.kv_bytes_per_token() * filled as f64;
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), &trf("{} tokens → {}", &[&filled, &util::bytes(total)]), 14.0, c(GOLD));
}

pub(super) fn pic_ffn(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let d = f.width.max(1) as f32;
    let ff = f.ff.max(1) as f32;
    let ratio = (ff / d).clamp(1.0, 8.0);
    let base_h = r.h * 0.7 / ratio.sqrt().max(1.0);
    let wide_h = (base_h * ratio).min(r.h * 0.92);
    let cy = r.y + r.h / 2.0;
    let xs = [r.x + r.w * 0.14, r.x + r.w * 0.5, r.x + r.w * 0.86];
    let hs = [base_h, wide_h, base_h];
    let k = phase(t, 0.2, 1.2, Ease::OutCubic);
    let cols = [c(BLUE), c(PURPLE), c(TEAL)];
    for i in 0..3 {
        let h = hs[i] * if i == 1 { k } else { 1.0 };
        let rect = Rect::new(xs[i] - 14.0, cy - h / 2.0, 28.0, h);
        let cells = (h / 6.0) as usize;
        for c_ in 0..cells {
            let v = hash01(i as u32 * 97 + c_ as u32, (t * 1.5) as u32);
            let on = if i == 1 { v > 0.45 } else { true };
            ui.canvas.fill_rect(Rect::new(rect.x, rect.y + c_ as f32 * 6.0, rect.w, 5.0), cols[i].with_alpha(if on { 0.35 + 0.6 * v } else { 0.06 }));
        }
    }
    // Connections fanning out and back in, with signal flowing.
    for i in 0..2 {
        for s in 0..9 {
            let a = (s as f32 + 0.5) / 9.0;
            let (h0, h1) = (hs[i] * if i == 1 { k } else { 1.0 }, hs[i + 1] * if i == 0 { k } else { 1.0 });
            let p0 = (xs[i] + 16.0, cy - h0 / 2.0 + a * h0);
            let p1 = (xs[i + 1] - 16.0, cy - h1 / 2.0 + a * h1);
            let path = Path::new(vec![p0, p1]);
            ui.canvas.line(p0.0, p0.1, p1.0, p1.1, 1.0, white(0.08));
            motion::particles(ui.canvas, &path, t + s as f32 * 0.13 + i as f32 * 0.5, 2, 0.5, 2.2, cols[i + 1].with_alpha(0.9));
        }
    }
    note(ui, Rect::new(xs[0] - 60.0, cy + hs[0] / 2.0 + 10.0, 120.0, 18.0), &format!("d = {}", f.width), 12.0, c(INK));
    note(ui, Rect::new(xs[1] - 80.0, cy + wide_h * k / 2.0 + 6.0, 160.0, 18.0), &format!("{} = {}", f.act, f.ff), 12.0, c(INK));
    note(ui, Rect::new(xs[2] - 60.0, cy + hs[2] / 2.0 + 10.0, 120.0, 18.0), &format!("d = {}", f.width), 12.0, c(INK));
}

pub(super) fn pic_experts(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n = (f.experts.max(2) as usize).min(128);
    let k = (f.experts_used.max(1) as usize).min(n);
    let cols = (n as f32).sqrt().ceil() as usize * 2;
    let rows = n.div_ceil(cols);
    let grid = Rect::new(r.x + r.w * 0.34, r.y + 10.0, r.w * 0.62, r.h - 40.0);
    let cw = grid.w / cols as f32;
    let ch = (grid.h / rows as f32).min(cw);
    let step = (t / 1.6) as u32;
    let mut scores: Vec<(usize, f32)> = (0..n).map(|i| (i, hash01(step, i as u32))).collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let chosen: Vec<usize> = scores.iter().take(k).map(|s| s.0).collect();
    let local = ease(Ease::OutCubic, (looped(t, 1.6) * 2.5).min(1.0));
    let token = (r.x + r.w * 0.06, r.y + r.h / 2.0);
    let router = Rect::new(r.x + r.w * 0.18, r.y + r.h / 2.0 - 40.0, 26.0, 80.0);
    ui.canvas.fill_circle(token.0, token.1, 10.0, c(ORANGE));
    arrow(ui.canvas, (token.0 + 12.0, token.1), (router.x - 4.0, token.1), 1.5, 7.0, white(0.4));
    ui.canvas.fill_round_rect(router, 5.0, c(GOLD).with_alpha(0.85));
    note(ui, Rect::new(router.x - 50.0, router.bottom() + 6.0, router.w + 100.0, 16.0), &tr_dyn(glossary::get("router").map_or("Router", |t| t.name)), 11.0, c(GOLD));
    for i in 0..n {
        let (gx, gy) = (i % cols, i / cols);
        let cell = Rect::new(grid.x + gx as f32 * cw + 2.0, grid.y + gy as f32 * ch + 2.0, cw - 4.0, ch - 4.0);
        let on = chosen.contains(&i);
        if on {
            let (ex, ey) = (cell.x + cell.w / 2.0, cell.y + cell.h / 2.0);
            let (sx, sy) = (router.right(), router.y + router.h / 2.0);
            ui.canvas.line(sx, sy, motion::lerp(sx, ex, local), motion::lerp(sy, ey, local), 2.0, c(TEAL).with_alpha(0.85));
        }
        ui.canvas.fill_round_rect(cell, 3.0, if on { c(TEAL).with_alpha(0.3 + 0.7 * local) } else { white(0.07) });
    }
    note(ui, Rect::new(grid.x, r.bottom() - 22.0, grid.w, 20.0), &format!("top-{k} of {n}"), 14.0, c(GOLD));
}

pub(super) fn pic_residual(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = f.layers.max(1) as usize;
    let shown = layers.min(28);
    let y = r.y + r.h * 0.62;
    let k = phase(t, 0.0, 6.0, Ease::Linear);
    let x0 = r.x + 20.0;
    let x1 = r.right() - 20.0;
    let step = (x1 - x0) / shown as f32;
    // The stream thickens as layers write into it.
    for s in 0..shown {
        let a = x0 + s as f32 * step;
        let reached = (k * shown as f32 - s as f32).clamp(0.0, 1.0);
        let wdt = 3.0 + 10.0 * (s as f32 / shown as f32) * reached + 3.0 * (1.0 - reached) * 0.0;
        ui.canvas.line(a, y, a + step, y, wdt.max(3.0), c(TEAL).with_alpha(0.25 + 0.45 * reached));
    }
    for s in 0..shown {
        let bx = x0 + (s as f32 + 0.5) * step;
        let reached = (k * shown as f32 - s as f32).clamp(0.0, 1.0);
        let bh = r.h * 0.2;
        let block = Rect::new(bx - step * 0.32, r.y + r.h * 0.2, step * 0.64, bh);
        let lit = (1.0 - (k * shown as f32 - s as f32 - 0.5).abs()).clamp(0.0, 1.0);
        ui.canvas.fill_round_rect(block, 3.0, accent(s % 2 + 1).with_alpha(0.15 + 0.35 * reached + 0.4 * lit));
        ui.canvas.line(bx - step * 0.15, y - 4.0, bx - step * 0.15, block.bottom(), 1.0, white(0.15 + 0.3 * reached));
        arrow(ui.canvas, (bx + step * 0.15, block.bottom()), (bx + step * 0.15, y - 6.0), 1.2, 5.0, white(0.15 + 0.6 * lit));
    }
    let path = Path::new(vec![(x0, y), (x1, y)]);
    motion::particles(ui.canvas, &path, t, 10, 0.15, 2.5, c(INK));
    note(ui, Rect::new(x0, y + 22.0, x1 - x0, 18.0), &format!("h = x + Σ fₗ(h)   l = 1 … {layers}"), 13.0, c(GOLD));
}

pub(super) fn pic_rope(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let d = f.head_dim.max(8) as f32;
    let picks = [0.0, d / 8.0, d / 4.0, d / 2.0 - 1.0];
    let pos = (t * 1.5).floor();
    let rad = (r.h * 0.28).min(r.w / 10.0);
    for (n_, i) in picks.iter().enumerate() {
        let theta = (f.rope_theta as f32).powf(-2.0 * i / d);
        let cx = r.x + r.w * (n_ as f32 + 0.5) / 4.0;
        let cy = r.y + r.h * 0.45;
        ui.canvas.stroke_circle(cx, cy, rad, 1.0, white(0.15));
        // Ticks at each earlier position, so the speed is visible.
        for p in 0..=(pos as i32).min(24) {
            let a = p as f32 * theta;
            ui.canvas.fill_circle(cx + a.cos() * rad, cy - a.sin() * rad, 2.0, accent(n_).with_alpha(0.25));
        }
        let a = (t * 1.5) * theta;
        arrow(ui.canvas, (cx, cy), (cx + a.cos() * rad, cy - a.sin() * rad), 2.5, 9.0, accent(n_));
        note(ui, Rect::new(cx - rad - 10.0, cy + rad + 12.0, 2.0 * rad + 20.0, 16.0), &format!("i = {}", *i as i64), 11.0, c(MUTED));
        note(ui, Rect::new(cx - rad - 10.0, cy + rad + 30.0, 2.0 * rad + 20.0, 16.0), &format!("θ = {:.2e}", theta), 11.0, c(INK));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("m = {}   base = {}", pos as i64, theta_text(f.rope_theta)), 13.0, c(GOLD));
}

pub(super) fn pic_logits(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let words: Vec<String> = if f.next_words.len() >= 8 { f.next_words.iter().map(|v| v.1.clone()).collect() } else { NEXT.iter().map(|s| s.trim().to_string()).collect() };
    let logits = [3.1f32, 2.4, 1.7, 1.1, 0.6, 0.0, -0.6, -1.2];
    let k = ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0));
    let e: Vec<f32> = logits.iter().map(|z| (z - 3.1).exp()).collect();
    let s: f32 = e.iter().sum();
    let n_ = logits.len();
    let bw = r.w * 0.8 / n_ as f32;
    let x0 = r.x + r.w * 0.1;
    let base = r.y + r.h * 0.66;
    ui.canvas.fill_rect(Rect::new(x0, base, bw * n_ as f32, 1.0), white(0.2));
    for i in 0..n_ {
        let z = logits[i] / 3.5;
        let p = e[i] / s;
        let h = motion::lerp(z * r.h * 0.5, p * r.h * 0.62, k);
        let x = x0 + i as f32 * bw + bw * 0.15;
        let rect = if h >= 0.0 { Rect::new(x, base - h, bw * 0.7, h.max(1.0)) } else { Rect::new(x, base, bw * 0.7, -h) };
        ui.canvas.fill_round_rect(rect, 3.0, c(BLUE).mix(c(TEAL), k).with_alpha(0.9));
        let lbl = if k < 0.5 { format!("{:+.1}", logits[i]) } else { format!("{:.0}%", p * 100.0) };
        note(ui, Rect::new(x - 10.0, if h >= 0.0 { base - h - 18.0 } else { base - 18.0 }, bw * 0.7 + 20.0, 16.0), &lbl, 11.0, c(GOLD));
        note(ui, Rect::new(x - 10.0, base + r.h * 0.18, bw * 0.7 + 20.0, 16.0), &words[i], 13.0, c(INK));
        if let Some((id, _)) = f.next_words.get(i) {
            note(ui, Rect::new(x - 10.0, base + r.h * 0.18 + 18.0, bw * 0.7 + 20.0, 14.0), &id.to_string(), 10.5, c(MUTED));
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), if k < 0.5 { "z = h · W_U" } else { "p = softmax(z)" }, 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} of {}", &[&n_, &util::thousands(f.vocab.max(0) as u64)]), 11.0, c(MUTED));
}

pub(super) fn pic_sampling(ui: &mut Ui, r: Rect, t: f32) {
    let w = r.w.min(720.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + 20.0, w, r.h - 60.0);
    glossary::animate(ui, g, Anim::Sampling, t);
    note(ui, Rect::new(r.x, r.bottom() - 26.0, r.w, 22.0), "t ~ p   (top-k · top-p · min-p)", 14.0, c(GOLD));
    fade_in(ui, r, t);
}

pub(super) fn pic_qblocks(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let blocks = 6usize;
    let per = 32usize;
    let bw = r.w * 0.9 / blocks as f32;
    let x0 = r.x + r.w * 0.05;
    let cy = r.y + r.h * 0.45;
    let k = phase(t, 0.4, 2.0, Ease::InOutCubic);
    let bits = f.quant.as_ref().map(|q| q.1).unwrap_or(4.5);
    let levels = 2f32.powi(bits.floor().clamp(2.0, 8.0) as i32);
    for b in 0..blocks {
        let bx = x0 + b as f32 * bw;
        let scale = 0.5 + hash01(b as u32, 5);
        ui.canvas.fill_round_rect(Rect::new(bx + 2.0, cy - r.h * 0.3, bw - 4.0, r.h * 0.6), 6.0, white(0.04));
        for i in 0..per {
            let v = (hash01(b as u32, i as u32) - 0.5) * 2.0 * scale;
            let q = (v / scale * levels / 2.0).round() / (levels / 2.0) * scale;
            let y = motion::lerp(v, q, k);
            let x = bx + 6.0 + i as f32 * (bw - 12.0) / per as f32;
            ui.canvas.fill_rect(Rect::new(x, cy - y * r.h * 0.22 - 1.5, (bw - 12.0) / per as f32 - 1.0, 3.0), c(GOLD).mix(c(TEAL), k));
        }
        let sc = Rect::new(bx + bw / 2.0 - 24.0, cy + r.h * 0.3 + 6.0, 48.0, 18.0);
        ui.canvas.fill_round_rect(sc, 4.0, c(PINK).with_alpha(0.25 + 0.5 * k));
        note(ui, sc, &format!("×{scale:.2}"), 10.5, c(INK));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("{} · {} weights per block", &[&f.quant.as_ref().map(|q| q.0.clone()).unwrap_or_else(|| "Q4".into()), &per]), 13.0, c(GOLD));
}

pub(super) fn pic_encdec(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let e = f.enc_layers.max(1) as usize;
    let d = f.dec_layers.max(1) as usize;
    let col_w = r.w * 0.26;
    let enc = Rect::new(r.x + r.w * 0.12, r.y + 16.0, col_w, r.h - 50.0);
    let dec = Rect::new(r.right() - r.w * 0.12 - col_w, r.y + 16.0, col_w, r.h - 50.0);
    let k = phase(t, 0.2, 1.4, Ease::OutCubic);
    for (stack, n_, col) in [(enc, e.min(24), c(BLUE)), (dec, d.min(24), c(ORANGE))] {
        let sh = stack.h / n_ as f32;
        for i in 0..n_ {
            let a = ((k * n_ as f32 * 1.3 - i as f32) / 2.0).clamp(0.0, 1.0);
            ui.canvas.fill_round_rect(Rect::new(stack.x, stack.bottom() - (i + 1) as f32 * sh + 1.0, stack.w * a, sh - 2.0), 3.0, col.with_alpha(0.3 + 0.4 * a));
        }
    }
    note(ui, Rect::new(enc.x, enc.bottom() + 8.0, enc.w, 18.0), &format!("{} × {e}", tr("Encoder")), 13.0, c(BLUE));
    note(ui, Rect::new(dec.x, dec.bottom() + 8.0, dec.w, 18.0), &format!("{} × {d}", tr("Decoder")), 13.0, c(ORANGE));
    // Cross-attention links from the top of the encoder into every decoder layer.
    let dn = d.min(24);
    let sh = dec.h / dn as f32;
    for i in 0..dn {
        let y = dec.bottom() - (i as f32 + 0.5) * sh;
        let lit = pulse(t + i as f32 * 0.15, 2.0);
        if i % 2 == 0 || dn < 10 {
            ui.canvas.line(enc.right() + 4.0, enc.y + 8.0, dec.x - 4.0, y, 1.0, c(GOLD).with_alpha(0.1 + 0.4 * lit * k));
        }
    }
    let path = Path::new(vec![(enc.right() + 4.0, enc.y + 8.0), (dec.x - 4.0, dec.y + dec.h / 2.0)]);
    motion::particles(ui.canvas, &path, t, 5, 0.4, 2.5, c(GOLD));
}

pub(super) fn pic_spectro(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // A waveform on the left becomes the spectrogram on the right.
    let wave_r = Rect::new(r.x, r.y + r.h * 0.25, r.w * 0.3, r.h * 0.5);
    let mut pts = Vec::new();
    for i in 0..120 {
        let x = i as f32 / 120.0;
        let env = (x * 9.0 + t * 2.0).sin().abs() * 0.7 + 0.2;
        let y = (x * 140.0 + t * 25.0).sin() * env * (0.6 + 0.4 * (x * 31.0).sin());
        pts.push((wave_r.x + x * wave_r.w, wave_r.y + wave_r.h / 2.0 - y * wave_r.h * 0.45));
    }
    ui.canvas.polyline(&pts, 1.4, c(TEAL));
    arrow(ui.canvas, (wave_r.right() + 12.0, wave_r.y + wave_r.h / 2.0), (wave_r.right() + 52.0, wave_r.y + wave_r.h / 2.0), 2.0, 9.0, white(0.5));
    let spec = Rect::new(wave_r.right() + 66.0, r.y + 10.0, r.right() - wave_r.right() - 70.0, r.h - 40.0);
    glossary::animate(ui, spec, Anim::Spectrogram, t);
    note(ui, Rect::new(spec.x, spec.bottom() + 6.0, spec.w, 18.0), &trf("{} mel bands × 100 frames a second", &[&f.mel]), 12.0, c(GOLD));
    fade_in(ui, r, t);
}

pub(super) fn pic_soundconv(ui: &mut Ui, r: Rect, t: f32) {
    let spec = Rect::new(r.x, r.y + 6.0, r.w, r.h * 0.45);
    glossary::animate(ui, spec, Anim::Spectrogram, t * 0.3);
    let k = looped(t, 5.0);
    let kx = spec.x + k * (spec.w - 40.0);
    ui.canvas.stroke_round_rect(Rect::new(kx, spec.y - 2.0, 40.0, spec.h + 4.0), 3.0, 2.0, c(ORANGE));
    // The shorter row of vectors it writes.
    let n_ = 30;
    let y = r.y + r.h * 0.7;
    let cw = r.w / n_ as f32;
    for i in 0..n_ {
        let done = (i as f32 / n_ as f32) <= k;
        ui.canvas.fill_round_rect(Rect::new(r.x + i as f32 * cw + 2.0, y, cw - 4.0, r.h * 0.18), 3.0, if done { c(BLUE).with_alpha(0.75) } else { white(0.05) });
    }
    arrow(ui.canvas, (kx + 20.0, spec.bottom() + 4.0), (r.x + (k * n_ as f32).floor() * cw + cw / 2.0, y - 4.0), 1.5, 7.0, c(ORANGE).with_alpha(0.7));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), "conv1d · stride 2", 12.0, c(MUTED));
}

pub(super) fn pic_pooled(ui: &mut Ui, r: Rect, t: f32) {
    let g = 6usize;
    let side = (r.h * 0.8).min(r.w * 0.35);
    let cell = side / g as f32;
    let ox = r.x + r.w * 0.12;
    let oy = r.y + (r.h - side) / 2.0;
    let k = ease(Ease::InOutCubic, (pulse(t, 6.0) * 1.4 - 0.2).clamp(0.0, 1.0));
    let target = (r.x + r.w * 0.78, r.y + r.h / 2.0);
    for i in 0..g * g {
        let (gx, gy) = (i % g, i / g);
        let from = (ox + gx as f32 * cell + cell / 2.0, oy + gy as f32 * cell + cell / 2.0);
        let x = motion::lerp(from.0, target.0, k);
        let y = motion::lerp(from.1, target.1, k);
        let s = motion::lerp(cell - 3.0, 6.0, k);
        ui.canvas.fill_round_rect(Rect::new(x - s / 2.0, y - s / 2.0, s, s), 2.0, accent(i % 5).with_alpha(0.8 - 0.4 * k));
    }
    let bar = Rect::new(target.0 - 8.0, target.1 - r.h * 0.35, 16.0, r.h * 0.7);
    for j in 0..24 {
        let v = hash01(j, 9);
        ui.canvas.fill_rect(Rect::new(bar.x, bar.y + j as f32 * bar.h / 24.0, bar.w, bar.h / 24.0 - 1.0), c(GOLD).with_alpha(k * (0.3 + 0.7 * v)));
    }
}

pub(super) fn pic_netfile(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // The graph as a chain of operator blocks lighting up in order.
    let ops = f.nodes.clamp(3, 18);
    let w = r.w / ops as f32;
    let y = r.y + r.h * 0.45;
    let k = looped(t, 6.0) * ops as f32;
    for i in 0..ops {
        let x = r.x + i as f32 * w + w / 2.0;
        let lit = (1.0 - (k - i as f32).abs()).clamp(0.0, 1.0);
        let h = 30.0 + 40.0 * hash01(i as u32, 2);
        ui.canvas.fill_round_rect(Rect::new(x - w * 0.35, y - h / 2.0, w * 0.7, h), 4.0, accent(i % 4).with_alpha(0.25 + 0.7 * lit));
        if i + 1 < ops {
            arrow(ui.canvas, (x + w * 0.36, y), (x + w * 0.64, y), 1.2, 5.0, white(0.3));
        }
    }
    note(ui, Rect::new(r.x, r.bottom() - 30.0, r.w, 20.0), &trf("{} operations · {} parameters", &[&f.nodes, &util::count(f.params)]), 14.0, c(GOLD));
}

/// The operators the graph contains, most used first (control flow highlighted).
pub(super) fn pic_ops(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let shown: Vec<&(String, usize)> = f.census.iter().take(14).collect();
    if shown.is_empty() {
        return pic_netfile(ui, r, t, f);
    }
    let top = shown[0].1.max(1) as f32;
    let rh = ((r.h - 30.0) / shown.len() as f32).min(26.0);
    let lw = (r.w * 0.34).min(170.0);
    let x0 = r.x + r.w * 0.08 + lw;
    let bw = (r.w * 0.78 - lw).max(24.0);
    for (i, (op, k)) in shown.iter().enumerate() {
        let a = phase(t, 0.1 + i as f32 * 0.08, 0.6, Ease::OutCubic);
        let y = r.y + 10.0 + i as f32 * rh;
        let ctrl = matches!(op.as_str(), "If" | "Loop" | "Scan");
        ui.text.draw_in(ui.canvas, op, Rect::new(x0 - lw - 10.0, y, lw, rh), (rh * 0.55).min(13.0), Font::Mono, c(INK), 1.0);
        let w = (*k as f32 / top).sqrt() * bw * a;
        ui.canvas.fill_round_rect(Rect::new(x0, y + rh * 0.18, w.max(2.0), rh * 0.64), 3.0, if ctrl { c(PINK) } else { accent(i % 3 + 1) }.with_alpha(0.85));
        ui.text.draw(ui.canvas, &k.to_string(), x0 + w + 8.0, y + rh * 0.72, (rh * 0.5).min(12.0), Font::Mono, c(GOLD).with_alpha(a));
    }
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} operations · {} parameters", &[&f.nodes, &util::count(f.params)]), 12.0, c(MUTED));
}

pub(super) fn pic_gates(ui: &mut Ui, r: Rect, t: f32) {
    // Three gates on three lanes: forget, input, output, each opening in its own rhythm.
    let names = ["f", "i", "o"];
    for (n_, name) in names.iter().enumerate() {
        let lane = Rect::new(r.x, r.y + r.h * (n_ as f32 / 3.0) + 6.0, r.w, r.h / 3.0 - 16.0);
        ui.canvas.fill_round_rect(lane, 8.0, white(0.025));
        let open = ease(Ease::InOutCubic, pulse(t + n_ as f32 * 0.9, 3.2));
        let y = lane.y + lane.h / 2.0;
        let gx = lane.x + lane.w * 0.5;
        let path_in = Path::new(vec![(lane.x + 40.0, y), (gx - 8.0, y)]);
        motion::particles(ui.canvas, &path_in, t + n_ as f32, 8, 0.5, 3.0, accent(n_ + 1));
        let half = lane.h * 0.45 * (1.0 - open);
        ui.canvas.fill_round_rect(Rect::new(gx - 5.0, lane.y, 10.0, half), 3.0, c(GOLD));
        ui.canvas.fill_round_rect(Rect::new(gx - 5.0, lane.bottom() - half, 10.0, half), 3.0, c(GOLD));
        for i in 0..8 {
            let kk = (t * 0.5 + i as f32 / 8.0).rem_euclid(1.0);
            let x = gx + 10.0 + kk * (lane.w * 0.45 - 20.0);
            ui.canvas.fill_circle(x, y, 3.0 * open.max(0.05), accent(n_ + 1).with_alpha(open * (kk * std::f32::consts::PI).sin()));
        }
        ui.text.draw(ui.canvas, name, lane.x + 8.0, y + 6.0, 16.0, Font::Mono, c(GOLD));
        note(ui, Rect::new(lane.right() - 90.0, y - 8.0, 90.0, 16.0), &format!("σ = {open:.2}"), 11.0, c(MUTED));
    }
}

pub(super) fn theta_text(v: f64) -> String {
    if v.fract() == 0.0 && v < 1e12 {
        util::thousands(v as u64)
    } else {
        util::num(v)
    }
}

/// The gated block: the input splits into a gate path (through SiLU) and an up path; they
/// multiply, and the down projection brings the result back to the model's width.
pub(super) fn pic_swiglu(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let cy = r.y + r.h / 2.0;
    let x_in = r.x + r.w * 0.08;
    let x_mid = r.x + r.w * 0.42;
    let x_mul = r.x + r.w * 0.64;
    let x_out = r.x + r.w * 0.9;
    let up_y = cy - r.h * 0.26;
    let gate_y = cy + r.h * 0.26;
    let open = ease(Ease::InOutCubic, pulse(t, 3.0));
    let bar = |ui: &mut Ui, x: f32, y: f32, h: f32, col: Color, label: &str| {
        let cells = (h / 7.0) as usize;
        for i in 0..cells {
            let v = hash01(i as u32, (x as u32) ^ (t * 1.3) as u32);
            ui.canvas.fill_rect(Rect::new(x - 12.0, y - h / 2.0 + i as f32 * 7.0, 24.0, 6.0), col.with_alpha(0.3 + 0.6 * v));
        }
        note(ui, Rect::new(x - 80.0, y + h / 2.0 + 6.0, 160.0, 16.0), label, 11.5, c(MUTED));
    };
    bar(ui, x_in, cy, r.h * 0.34, c(BLUE), &format!("x · {}", f.width));
    bar(ui, x_mid, up_y, r.h * 0.3, c(PURPLE), "x W_up");
    bar(ui, x_mid, gate_y, r.h * 0.3, c(GOLD), "SiLU(x W_gate)");
    for (y, col) in [(up_y, c(PURPLE)), (gate_y, c(GOLD))] {
        let p = Path::new(vec![(x_in + 14.0, cy), (x_mid - 16.0, y)]);
        ui.canvas.line(x_in + 14.0, cy, x_mid - 16.0, y, 1.2, white(0.12));
        motion::particles(ui.canvas, &p, t, 5, 0.6, 2.5, col);
    }
    // The gate path controls how much of the up path reaches the product.
    let p_up = Path::new(vec![(x_mid + 16.0, up_y), (x_mul - 18.0, cy - 4.0)]);
    ui.canvas.line(x_mid + 16.0, up_y, x_mul - 18.0, cy - 4.0, 1.2, white(0.12));
    for i in 0..6 {
        let k = (t * 0.6 + i as f32 / 6.0).rem_euclid(1.0);
        let (x, y) = p_up.at(k);
        ui.canvas.fill_circle(x, y, 2.6, c(PURPLE).with_alpha((0.2 + 0.8 * open) * (k * std::f32::consts::PI).sin()));
    }
    let p_gate = Path::new(vec![(x_mid + 16.0, gate_y), (x_mul - 18.0, cy + 4.0)]);
    ui.canvas.line(x_mid + 16.0, gate_y, x_mul - 18.0, cy + 4.0, 1.2 + 3.0 * open, c(GOLD).with_alpha(0.25 + 0.5 * open));
    motion::particles(ui.canvas, &p_gate, t, 4, 0.6, 2.5, c(GOLD));
    ui.canvas.fill_circle(x_mul, cy, 16.0, white(0.08));
    ui.canvas.stroke_circle(x_mul, cy, 16.0, 1.5, c(INK).with_alpha(0.5));
    note(ui, Rect::new(x_mul - 16.0, cy - 9.0, 32.0, 18.0), "⊙", 16.0, c(INK));
    note(ui, Rect::new(x_mul - 60.0, cy + 22.0, 120.0, 16.0), &format!("σ ≈ {open:.2}"), 11.0, c(GOLD));
    let p_out = Path::new(vec![(x_mul + 18.0, cy), (x_out - 16.0, cy)]);
    arrow(ui.canvas, (x_mul + 18.0, cy), (x_out - 16.0, cy), 1.5, 8.0, white(0.25));
    motion::particles(ui.canvas, &p_out, t, 4, 0.5, 3.0 * (0.3 + 0.7 * open), c(TEAL));
    bar(ui, x_out, cy, r.h * 0.34, c(TEAL), &format!("W_down · {}", f.width));
    fade_in(ui, r, t);
}

pub(super) fn pic_classes(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n_ = f.classes.clamp(2, 10);
    let labels: Vec<String> = (0..n_).map(|i| f.labels.get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
    let win = (hash01((t / 4.0) as u32, 1) * n_ as f32) as usize % n_;
    let k = ease(Ease::OutCubic, (looped(t, 4.0) * 2.0).min(1.0));
    let bh = ((r.h - 20.0) / n_ as f32).min(44.0);
    let lw = r.w * 0.22;
    let r = Rect::new(r.x, r.y + (r.h - bh * n_ as f32) / 2.0, r.w, bh * n_ as f32);
    for i in 0..n_ {
        let p = if i == win { 0.62 } else { 0.38 / (n_ - 1) as f32 * (0.5 + hash01(i as u32, (t / 4.0) as u32)) };
        let y = r.y + i as f32 * bh;
        let lab = ui.text.fit(&labels[i], lw - 12.0, 13.0, Font::Mono, ui.canvas.scale);
        ui.text.draw_in(ui.canvas, &lab, Rect::new(r.x + r.w * 0.1, y, lw - 12.0, bh - 4.0), 13.0, Font::Mono, c(INK), 1.0);
        let bar = Rect::new(r.x + r.w * 0.1 + lw, y + 3.0, (r.w * 0.55) * p * k, bh - 8.0);
        ui.canvas.fill_round_rect(bar, 3.0, if i == win { c(ORANGE) } else { c(TEAL).with_alpha(0.5) });
        note(ui, Rect::new(bar.right() + 6.0, y, 60.0, bh - 4.0), &format!("{:.0}%", p * k * 100.0), 11.0, c(GOLD));
    }
}


// ---- scenes drawn from measured numbers ----

/// Words as chips along a row, shrunk to fit; returns their centres.
pub(super) fn word_row(ui: &mut Ui, r: Rect, y: f32, size: f32, words: &[String], lit: &dyn Fn(usize) -> f32) -> Vec<(f32, f32)> {
    let gap = 10.0;
    let mut size = size;
    let mut widths: Vec<f32> = Vec::new();
    for _ in 0..4 {
        widths = words.iter().map(|p| ui.text_width(p.trim(), size, Font::Mono).max(size * 0.6) + 16.0).collect();
        if widths.iter().sum::<f32>() + gap * words.len().saturating_sub(1) as f32 <= r.w || size < 10.0 {
            break;
        }
        size *= 0.8;
    }
    let total: f32 = widths.iter().sum::<f32>() + gap * words.len().saturating_sub(1) as f32;
    let mut x = r.x + ((r.w - total) / 2.0).max(0.0);
    let mut out = Vec::new();
    for (i, p) in words.iter().enumerate() {
        let w = widths[i];
        let l = lit(i);
        let chip = Rect::new(x, y - size, w, size * 2.0);
        ui.canvas.fill_round_rect(chip, 6.0, c(BLUE).with_alpha(0.12 + 0.6 * l.min(1.0)));
        ui.text.draw_in(ui.canvas, p.trim(), chip, size, Font::Mono, c(INK), 0.5);
        out.push((x + w / 2.0, y));
        x += w + gap;
    }
    out
}

pub(super) fn token_words(m: &Measured) -> Vec<String> {
    m.tokens.iter().map(|t| if t.0.trim().is_empty() { "␣".to_string() } else { t.0.clone() }).collect()
}

pub(super) fn real_tokens(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let split = phase(t, 0.8, 1.2, Ease::InOutCubic);
    let ids = phase(t, 2.2, 0.8, Ease::OutCubic);
    let words = token_words(m);
    let y = r.y + r.h * 0.42;
    let centers = word_row(ui, r, y, 22.0, &words, &|i| 0.2 + 0.3 * split * (i % 2) as f32);
    for (i, (x, _)) in centers.iter().enumerate() {
        ui.canvas.line(*x, y + 26.0, *x, y + 26.0 + 18.0 * ids, 1.0, accent(i).with_alpha(0.6 * ids));
        // An id, not a quantity: always 0–9.
        ui.text.draw_in(ui.canvas, &m.tokens[i].1.to_string(), Rect::new(x - 40.0, y + 48.0, 80.0, 18.0), 14.0, Font::Mono, accent(i).with_alpha(ids), 0.5);
    }
    note(ui, Rect::new(r.x, r.bottom() - 20.0, r.w, 18.0), &trf("{} tokens", &[&m.tokens.len()]), 12.0, c(MUTED));
}

/// One query's real attention over the sample, the query moving along the sentence.
pub(super) fn real_sweep(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let q = ((t / 2.2) as usize + n / 2) % n;
    let local = looped(t, 2.2);
    let row = &m.attention[q * n..(q + 1) * n];
    let keys_y = r.y + r.h * 0.3;
    let sweep = ease(Ease::InOutCubic, (local * 1.6).min(1.0));
    let words = token_words(m);
    let lit = |j: usize| if (j as f32) <= sweep * n as f32 + 0.01 { row[j] } else { 0.0 };
    let centers = word_row(ui, r, keys_y, 15.0, &words, &|j| lit(j) * 1.4);
    let (qx, _) = centers[q];
    let qy = r.bottom() - 50.0;
    for (j, (x, y)) in centers.iter().enumerate() {
        let w = lit(j);
        if w > 0.004 {
            let pts = motion::bezier((qx, qy - 14.0), ((qx + x) / 2.0, (qy + y) / 2.0 + 30.0), (*x, y + 18.0), 20);
            ui.canvas.polyline(&pts, 1.0 + 7.0 * w, c(ORANGE).with_alpha(0.2 + 0.8 * w));
        }
        if row[j] > 0.0 || j <= q {
            note(ui, Rect::new(x - 30.0, y - 40.0, 60.0, 16.0), &format!("{:.2}", row[j]), 11.0, c(GOLD).with_alpha(0.3 + 0.7 * w.min(1.0)));
        }
    }
    ui.canvas.fill_circle(qx, qy, 12.0, c(ORANGE));
    ui.canvas.stroke_circle(qx, qy, 16.0 + 6.0 * pulse(t, 1.1), 1.2, c(ORANGE).with_alpha(0.45));
    note(ui, Rect::new(qx - 80.0, qy + 16.0, 160.0, 16.0), &format!("q = {}", words[q].trim()), 13.0, c(ORANGE));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w * 0.3, 16.0), &trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)]), 11.0, c(MUTED));
}

/// The real attention pattern: rows are queries, columns keys.
pub(super) fn real_pattern(ui: &mut Ui, r: Rect, t: f32, m: &Measured, f: &Facts) {
    let n = m.tokens.len();
    let words = token_words(m);
    let labels = n <= 16;
    let lab_w = if labels { 90.0 } else { 0.0 };
    let side = (r.h - 40.0).min(r.w * 0.55 - lab_w);
    let cell = side / n as f32;
    let ox = r.x + (r.w - side) / 2.0 + lab_w / 2.0;
    let oy = r.y + (r.h - side) / 2.0 + 10.0;
    let fill = phase(t, 0.3, 3.0, Ease::Linear) * n as f32;
    for i in 0..n {
        for j in 0..n {
            let v = m.attention[i * n + j];
            let cr = Rect::new(ox + j as f32 * cell + 0.5, oy + i as f32 * cell + 0.5, cell - 1.0, cell - 1.0);
            if (i as f32) > fill {
                continue;
            }
            if v <= 0.0 && j > i {
                ui.canvas.fill_rect(cr, white(0.025));
            } else {
                ui.canvas.fill_rect(cr, c(TEAL).with_alpha(0.06 + 0.94 * v.sqrt()));
            }
        }
        if labels {
            ui.text.draw_in(ui.canvas, words[i].trim(), Rect::new(ox - lab_w - 6.0, oy + i as f32 * cell, lab_w, cell), (cell * 0.5).clamp(9.0, 13.0), Font::Mono, c(ORANGE).with_alpha(0.9), 1.0);
        }
    }
    let causal = (0..n).all(|i| ((i + 1)..n).all(|j| m.attention[i * n + j] <= 1e-6));
    if causal && n > 2 {
        let k = phase(t, 3.2, 0.8, Ease::OutCubic);
        note(ui, Rect::new(ox + side * 0.55, oy + side * 0.12, side * 0.45, 18.0), "−∞", 15.0, c(MUTED).with_alpha(k));
    }
    let _ = f;
    note(ui, Rect::new(ox, oy - 22.0, side, 16.0), &format!("k →   {}", trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)])), 12.0, c(MUTED));
}

/// The last query's real attention weights as bars.
pub(super) fn real_row(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let words = token_words(m);
    let q = n - 1;
    let row = &m.attention[q * n..(q + 1) * n];
    let k = phase(t, 0.3, 1.4, Ease::OutCubic);
    let shown = n.min(24);
    let start = n - shown;
    let bw = (r.w * 0.86 / shown as f32).min(80.0);
    let x0 = r.x + (r.w - bw * shown as f32) / 2.0;
    let base = r.y + r.h * 0.7;
    let top = row.iter().copied().fold(0f32, f32::max).max(1e-6);
    for (i, j) in (start..n).enumerate() {
        let h = row[j] / top * r.h * 0.55 * k;
        let x = x0 + i as f32 * bw;
        ui.canvas.fill_round_rect(Rect::new(x + bw * 0.15, base - h, bw * 0.7, h.max(1.0)), 3.0, c(TEAL).with_alpha(0.9));
        note(ui, Rect::new(x, base - h - 18.0, bw, 16.0), &format!("{:.2}", row[j]), 10.5, c(GOLD));
        ui.text.draw_in(ui.canvas, words[j].trim(), Rect::new(x, base + 6.0, bw, 18.0), 12.0, Font::Mono, c(INK), 0.5);
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("softmax(q·kᵀ/√d)   q = {}   ({})", words[q].trim(), trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)])), 13.0, c(MUTED));
}

pub(super) fn real_bars(ui: &mut Ui, r: Rect, k: f32, m: &Measured) {
    let n_ = m.top.len();
    let bw = r.w * 0.8 / n_ as f32;
    let x0 = r.x + r.w * 0.1;
    let base = r.y + r.h * 0.66;
    let zmax = m.top.iter().map(|v| v.1.abs()).fold(1e-6f32, f32::max);
    ui.canvas.fill_rect(Rect::new(x0, base, bw * n_ as f32, 1.0), white(0.2));
    for (i, (word, z, p)) in m.top.iter().enumerate() {
        let h = motion::lerp(z / zmax * r.h * 0.5, p * r.h * 0.62, k);
        let x = x0 + i as f32 * bw + bw * 0.15;
        let rect = if h >= 0.0 { Rect::new(x, base - h, bw * 0.7, h.max(1.0)) } else { Rect::new(x, base, bw * 0.7, -h) };
        ui.canvas.fill_round_rect(rect, 3.0, c(BLUE).mix(c(TEAL), k).with_alpha(0.9));
        let lbl = if k < 0.5 { format!("{z:+.1}") } else if *p >= 0.01 { format!("{:.0}%", p * 100.0) } else { format!("{:.1}%", p * 100.0) };
        note(ui, Rect::new(x - 10.0, if h >= 0.0 { base - h - 18.0 } else { base - 18.0 }, bw * 0.7 + 20.0, 16.0), &lbl, 11.0, c(GOLD));
        let w = if word.trim().is_empty() { "␣".to_string() } else { word.clone() };
        ui.text.draw_in(ui.canvas, &w, Rect::new(x - 10.0, base + r.h * 0.18, bw * 0.7 + 20.0, 16.0), 13.0, Font::Mono, c(INK), 0.5);
    }
}

/// What the model read, for the labels: the seq sample, or the tokens joined.
pub(super) fn sample_text(m: &Measured) -> String {
    match &m.seq {
        Some(s) => s.sample.clone(),
        None => m.tokens.iter().map(|t| t.0.as_str()).collect(),
    }
}

/// Whether a translation, speech or vision scene has a measured picture of its own.
pub(super) fn seq_draws(pic: Pic, kind: Option<ModelKind>) -> bool {
    match kind {
        Some(ModelKind::Translation) => matches!(pic, Pic::EncDec | Pic::Cross | Pic::Beam),
        Some(ModelKind::SpeechToText) => matches!(pic, Pic::Spectro | Pic::SoundConv | Pic::EncDec | Pic::Cross | Pic::Special),
        Some(ModelKind::VisionEncoder) => matches!(pic, Pic::Patches | Pic::Lookup | Pic::Pooled),
        _ => false,
    }
}

pub(super) fn real_logits(ui: &mut Ui, r: Rect, t: f32, m: &Measured, f: &Facts) {
    let k = ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0));
    real_bars(ui, r, k, m);
    let sample = sample_text(m);
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{}   →   {}", sample.trim(), if k < 0.5 { "z = h · W_U" } else { "p = softmax(z)" }), 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} of {}", &[&m.top.len(), &util::thousands(f.vocab.max(0) as u64)]), 11.0, c(MUTED));
}

pub(super) fn real_probs(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let k = phase(t, 0.5, 1.5, Ease::InOutCubic);
    real_bars(ui, r, k, m);
    let sample = sample_text(m);
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{} …", sample.trim()), 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), "pᵢ = e^{zᵢ} / Σ e^{zⱼ}", 14.0, c(GOLD));
}

/// The size of the residual stream after each layer, as measured.
/// Every layer's median half-life, measured (log scale).
pub(super) fn real_lanes(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.lives.len();
    let k = phase(t, 0.0, 3.0, Ease::Linear);
    let x0 = r.x + 40.0;
    let x1 = r.right() - 20.0;
    let base = r.y + r.h * 0.8;
    let top = m.lives.iter().map(|v| v.ln_1p()).fold(1e-6f32, f32::max);
    let step = (x1 - x0) / n as f32;
    ui.canvas.fill_rect(Rect::new(x0, base, x1 - x0, 1.0), white(0.2));
    for (i, v) in m.lives.iter().enumerate() {
        let reached = (k * n as f32 - i as f32).clamp(0.0, 1.0);
        let h = v.ln_1p() / top * r.h * 0.6 * reached;
        let x = x0 + i as f32 * step;
        ui.canvas.fill_rect(Rect::new(x + step * 0.15, base - h, step * 0.7, h.max(1.0)), accent(i).with_alpha(0.35 + 0.55 * reached));
        if n <= 48 && (i == 0 || i == n - 1 || i % (n / 6).max(1) == 0) {
            note(ui, Rect::new(x - 10.0, base + 6.0, step + 20.0, 14.0), &i.to_string(), 10.0, c(MUTED));
            if reached > 0.5 {
                let s = if *v >= 1e4 { "∞".to_string() } else if *v >= 100.0 { format!("{v:.0}") } else { format!("{v:.1}") };
                note(ui, Rect::new(x - 20.0, base - h - 16.0, step + 40.0, 14.0), &s, 10.0, c(GOLD));
            }
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("half-life = ln ½ / ln(kept per token)   ·   state {}", &[&util::bytes(m.state_bytes)]), 13.0, c(GOLD));
}

/// One layer's fraction kept per token: tokens across, channel groups down (longest memory on top).
pub(super) fn real_forget(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let bins = m.kept_bins;
    let k = phase(t, 0.0, 3.0, Ease::Linear);
    let area = Rect::new(r.x + 40.0, r.y + 30.0, r.w - 60.0, r.h - 70.0);
    let cw = area.w / n as f32;
    let ch = area.h / bins as f32;
    for tk in 0..n {
        let shown = (k * n as f32 - tk as f32).clamp(0.0, 1.0);
        for b in 0..bins {
            let v = m.kept[tk * bins + b].clamp(0.0, 1.0);
            ui.canvas.fill_rect(Rect::new(area.x + tk as f32 * cw, area.y + b as f32 * ch, (cw - 1.0).max(1.0), (ch - 1.0).max(1.0)), c(TEAL).with_alpha((0.05 + 0.9 * v) * shown));
        }
        note(ui, Rect::new(area.x + tk as f32 * cw - 10.0, area.bottom() + 6.0, cw + 20.0, 14.0), m.tokens[tk].0.trim(), 10.0, c(MUTED));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("layer {}: kept per token, hᵗ = a·hᵗ⁻¹ + b·xᵗ", &[&m.kept_layer]), 13.0, c(GOLD));
}

pub(super) fn real_stream(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.stream.len();
    let k = phase(t, 0.0, 4.0, Ease::Linear);
    let x0 = r.x + 40.0;
    let x1 = r.right() - 20.0;
    let base = r.y + r.h * 0.78;
    let top = m.stream.iter().copied().fold(1e-6f32, f32::max);
    // A square-root scale keeps the early layers visible next to large late ones.
    let hgt = |v: f32| (v / top).sqrt() * r.h * 0.62;
    let step = (x1 - x0) / n as f32;
    ui.canvas.fill_rect(Rect::new(x0, base, x1 - x0, 1.0), white(0.2));
    for (i, v) in m.stream.iter().enumerate() {
        let reached = (k * n as f32 - i as f32).clamp(0.0, 1.0);
        let h = hgt(*v) * reached;
        let x = x0 + i as f32 * step;
        ui.canvas.fill_rect(Rect::new(x + step * 0.15, base - h, step * 0.7, h), (if i == 0 { c(GOLD) } else { c(TEAL) }).with_alpha(0.35 + 0.55 * reached));
        if n <= 40 && (i == 0 || i == n - 1 || i % (n / 6).max(1) == 0) {
            note(ui, Rect::new(x - 10.0, base + 6.0, step + 20.0, 14.0), &(if i == 0 { "E".to_string() } else { i.to_string() }), 10.0, c(MUTED));
            if reached > 0.5 {
                note(ui, Rect::new(x - 20.0, base - h - 16.0, step + 40.0, 14.0), &format!("{v:.2}"), 10.0, c(GOLD));
            }
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("‖h‖ₗ  (RMS)   l = 0 … {}", n - 1), 13.0, c(GOLD));
}

/// Token embeddings on their first two principal components.
pub(super) fn real_map(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    scatter(ui, r, t, &m.points);
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} token embeddings · first two principal components", &[&m.points.len()]), 11.0, c(MUTED));
}

pub(super) fn scatter(ui: &mut Ui, r: Rect, t: f32, pts: &[(String, f32, f32)]) {
    let (mut lo, mut hi) = ((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY));
    for (_, a, b) in pts {
        lo = (lo.0.min(*a), lo.1.min(*b));
        hi = (hi.0.max(*a), hi.1.max(*b));
    }
    let area = r.pad(30.0, 10.0, 30.0, 30.0);
    let k = phase(t, 0.2, 1.6, Ease::OutCubic);
    let (cx, cy) = (area.x + area.w / 2.0, area.y + area.h / 2.0);
    let mut placed: Vec<Rect> = Vec::new();
    for (i, (w, a, b)) in pts.iter().enumerate() {
        let x = area.x + (a - lo.0) / (hi.0 - lo.0).max(1e-9) * area.w;
        let y = area.y + (1.0 - (b - lo.1) / (hi.1 - lo.1).max(1e-9)) * area.h;
        let (x, y) = (motion::lerp(cx, x, k), motion::lerp(cy, y, k));
        ui.canvas.fill_circle(x, y, 3.0, accent(i).with_alpha(0.85));
        // Labels where they do not collide.
        let tw = ui.text_width(w, 11.0, Font::Mono);
        let lr = Rect::new(x + 5.0, y - 7.0, tw, 14.0);
        if k > 0.9 && !placed.iter().any(|p| p.intersect(&lr).w > 0.0 && p.intersect(&lr).h > 0.0) {
            ui.text.draw(ui.canvas, w, lr.x, lr.y + 11.0, 11.0, Font::Mono, c(INK).with_alpha(0.8));
            placed.push(lr);
        }
    }
}

/// A vector before and after a normalisation, as measured.
pub(super) fn real_norm(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    norm_rows(ui, r, t, &m.norm_before, &m.norm_after, &m.norm_name);
}

pub(super) fn norm_rows(ui: &mut Ui, r: Rect, t: f32, before: &[f32], after: &[f32], name: &str) {
    let k = phase(t, 1.0, 1.5, Ease::InOutCubic);
    let n = before.len().min(after.len()).max(1);
    let bw = r.w * 0.86 / n as f32;
    let x0 = r.x + r.w * 0.07;
    let rmsv = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    let mb = before.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    let ma = after.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    for (row, (vals, m, y, label)) in [(before, mb, r.y + r.h * 0.28, tr("before")), (after, ma, r.y + r.h * 0.7, tr("after"))].into_iter().enumerate() {
        let a = if row == 0 { 1.0 } else { k };
        ui.canvas.fill_rect(Rect::new(x0, y, bw * n as f32, 1.0), white(0.2 * a));
        for i in 0..n {
            let h = vals[i] / m * r.h * 0.17 * a;
            let x = x0 + i as f32 * bw;
            let col = if vals[i] >= 0.0 { c(ORANGE) } else { c(BLUE) };
            let rect = if h >= 0.0 { Rect::new(x + 0.5, y - h, bw - 1.0, h.max(0.5)) } else { Rect::new(x + 0.5, y, bw - 1.0, -h) };
            ui.canvas.fill_rect(rect, col.with_alpha(0.85 * a));
        }
        note(ui, Rect::new(r.x, y - r.h * 0.2 - 16.0, r.w, 16.0), &format!("{label}   RMS = {:.3}   max |x| = {:.3}", rmsv(vals), m), 12.0, c(GOLD).with_alpha(a));
    }
    arrow(ui.canvas, (r.x + r.w / 2.0, r.y + r.h * 0.4), (r.x + r.w / 2.0, r.y + r.h * 0.46), 1.4, 6.0, white(0.5 * k));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &format!("{name} · {}", trf("first {} of the numbers", &[&n])), 11.0, c(MUTED));
}

pub(super) fn sketch_norm(ui: &mut Ui, r: Rect, t: f32) {
    let before: Vec<f32> = (0..48).map(|i| (hash01(i, 41) - 0.5) * 6.0 * if i % 11 == 3 { 4.0 } else { 1.0 }).collect();
    let rms = (before.iter().map(|x| x * x).sum::<f32>() / 48.0).sqrt();
    let after: Vec<f32> = before.iter().map(|x| x / rms).collect();
    norm_rows(ui, r, t, &before, &after, "x / RMS(x)");
}

pub(super) fn sketch_map(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let pts: Vec<(String, f32, f32)> = f.vocab_sample.iter().take(60).enumerate().map(|(i, (_, w))| (w.clone(), hash01(i as u32, 5) + 0.3 * hash01(i as u32 / 6, 9), hash01(i as u32, 6) + 0.3 * hash01(i as u32 / 6, 10))).collect();
    if pts.len() > 4 {
        scatter(ui, r, t, &pts);
    } else {
        glyph(ui, r, Anim::Embed, t);
    }
}

/// A weight histogram with the levels its integers can hold.
pub(super) fn real_quant(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let Some(h) = m.hist.as_ref() else { return };
    hist_scene(ui, r, t, h);
}

pub(super) fn hist_scene(ui: &mut Ui, r: Rect, t: f32, h: &data::Hist) {
    let k = phase(t, 0.3, 1.5, Ease::OutCubic);
    let area = Rect::new(r.x + r.w * 0.06, r.y + 24.0, r.w * 0.88, r.h * 0.5);
    let n = h.bins.len().max(1);
    let top = h.bins.iter().copied().max().unwrap_or(1).max(1) as f32;
    let bw = area.w / n as f32;
    for (i, b) in h.bins.iter().enumerate() {
        let hh = (*b as f32 / top).sqrt() * area.h * k;
        ui.canvas.fill_rect(Rect::new(area.x + i as f32 * bw + 0.5, area.bottom() - hh, bw - 1.0, hh), c(BLUE).with_alpha(0.8));
    }
    let xof = |v: f32| area.x + (v - h.lo) / (h.hi - h.lo).max(1e-12) * area.w;
    let q = phase(t, 1.8, 1.2, Ease::OutCubic);
    // The grid of representable values.
    let lv: Vec<f32> = if h.block.is_empty() { h.levels.clone() } else { h.levels.clone() };
    for v in &lv {
        let x = xof(*v);
        if x >= area.x - 1.0 && x <= area.right() + 1.0 {
            ui.canvas.line(x, area.bottom() + 4.0, x, area.bottom() + 14.0, 1.0, c(GOLD).with_alpha(0.7 * q));
        }
    }
    note(ui, Rect::new(area.x, area.bottom() + 18.0, area.w, 16.0), &format!("{:.3}  …  {:.3}", h.lo, h.hi), 11.0, c(MUTED));
    // One real block snapping to its levels.
    if !h.block.is_empty() {
        let s = phase(t, 3.2, 1.4, Ease::InOutCubic);
        let row = Rect::new(area.x, area.bottom() + 46.0, area.w, r.bottom() - area.bottom() - 70.0);
        let bm = h.block.iter().fold(1e-9f32, |a, v| a.max(v.abs()));
        let per = h.block.len();
        for (i, v) in h.block.iter().enumerate() {
            let snapped = h.levels.iter().copied().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap_or(*v);
            let y = motion::lerp(*v, snapped, s) / bm;
            let x = row.x + (i as f32 + 0.5) * row.w / per as f32;
            ui.canvas.fill_circle(x, row.y + row.h / 2.0 - y * row.h * 0.45, 3.0, c(GOLD).mix(c(TEAL), s));
        }
        ui.canvas.fill_rect(Rect::new(row.x, row.y + row.h / 2.0, row.w, 1.0), white(0.15));
        note(ui, Rect::new(row.x, row.bottom() + 2.0, row.w, 16.0), &trf("one block of {} weights → {} levels", &[&per, &h.levels.len()]), 11.0, c(MUTED));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{} · {} · {:.0}-bit", h.tensor, trf("{} weights", &[&util::thousands(h.count as u64)]), h.bits), 12.0, c(GOLD));
}

pub(super) fn sketch_quant(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // A bell-shaped spread of made-up weights, cut to the real format's number of levels.
    let bits = f.quant.as_ref().map(|q| q.1).unwrap_or(4.0);
    let vals: Vec<f32> = (0..4000u32).map(|i| (0..6).map(|k| hash01(i, k + 70)).sum::<f32>() - 3.0).collect();
    let block: Vec<f32> = vals.iter().take(32).copied().collect();
    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut bins = vec![0u32; 64];
    for v in &vals {
        bins[(((v - lo) / (hi - lo)) * 64.0).min(63.0) as usize] += 1;
    }
    let b = bits.round().clamp(2.0, 8.0) as i32;
    let qn = (1 << (b - 1)) - 1;
    let bm = block.iter().fold(0f32, |a, v| a.max(v.abs()));
    let levels = (-qn - 1..=qn).map(|k| k as f32 * bm / qn as f32).collect();
    let h = data::Hist { tensor: f.quant.as_ref().map(|q| q.0.clone()).unwrap_or_else(|| "Q4".into()), count: vals.len(), lo, hi, bins, levels, block, bits };
    hist_scene(ui, r, t, &h);
}

/// The test picture cut at the model's patch size; the first patches leave as tokens.
pub(super) fn stage_patches(ui: &mut Ui, r: Rect, t: f32, f: &Facts, m: Option<&Measured>) {
    static PIC: std::sync::OnceLock<(usize, usize, Vec<u32>)> = std::sync::OnceLock::new();
    let (pw, ph, px) = match m.and_then(|m| m.picture.as_ref()) {
        Some(p) => p.clone(),
        None => PIC.get_or_init(|| data::picture_px(224)).clone(),
    };
    let image = if f.image > 0 { f.image as usize } else { 224 };
    let patch = f.patch.max(1) as usize;
    let across = (image / patch).max(1);
    let side = (r.h - 40.0).min(r.w * 0.45);
    let ox = r.x + r.w * 0.06;
    let oy = r.y + (r.h - side) / 2.0;
    let pic = Rect::new(ox, oy, side, side);
    ui.canvas.draw_image(&px, pw, ph, pic, false);
    let g = phase(t, 0.6, 1.0, Ease::OutCubic);
    let cell = side / across as f32;
    for i in 0..=across {
        let p = i as f32 * cell;
        ui.canvas.line(ox + p, oy, ox + p, oy + side * g, 1.0, white(0.55 * g));
        ui.canvas.line(ox, oy + p, ox + side * g, oy + p, 1.0, white(0.55 * g));
    }
    // Patches from one row fly out to a row of tokens.
    let shown = 10.min(across * across);
    let tx = r.x + r.w * 0.58;
    let tw = (r.w * 0.38 / shown as f32).min(40.0);
    for k in 0..shown {
        let s = phase(t, 2.0 + k as f32 * 0.25, 0.9, Ease::InOutCubic);
        if s <= 0.0 {
            continue;
        }
        // A row of patches across the middle of the picture, where the shapes are.
        let (gx, gy) = ((k * across / shown).min(across - 1), (across * 38 / 100).min(across - 1));
        let from = Rect::new(ox + gx as f32 * cell, oy + gy as f32 * cell, cell, cell);
        let to = Rect::new(tx + k as f32 * tw, r.y + r.h * 0.45, tw - 4.0, tw - 4.0);
        let cur = Rect::new(motion::lerp(from.x, to.x, s), motion::lerp(from.y, to.y, s), motion::lerp(from.w, to.w, s), motion::lerp(from.h, to.h, s));
        // The patch's own pixels.
        let (sx, sy) = (gx * pw / across, gy * ph / across);
        let n = (pw / across).max(1);
        let sub: Vec<u32> = (0..n * n).map(|i| px[((sy + i / n).min(ph - 1)) * pw + (sx + i % n).min(pw - 1)]).collect();
        ui.canvas.draw_image(&sub, n, n, cur, false);
        ui.canvas.stroke_round_rect(cur, 2.0, 1.0, c(GOLD).with_alpha(s));
    }
    let q = phase(t, 2.0, 0.6, Ease::OutCubic);
    note(ui, Rect::new(tx, r.y + r.h * 0.45 + tw + 6.0, tw * shown as f32, 16.0), &format!("{} × {} = {}", across, across, across * across), 13.0, c(GOLD).with_alpha(q));
    note(ui, Rect::new(ox, oy + side + 4.0, side, 16.0), &trf("{} px patches on a {} px picture (generated test picture)", &[&patch, &image]), 11.0, c(MUTED));
}

/// Real first-layer kernels sliding over the picture, the feature map filling in behind.
pub(super) fn real_kernel(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let Some((pw, ph, px)) = m.picture.as_ref() else { return };
    let side = (r.h - 50.0).min(r.w * 0.3);
    let y0 = r.y + (r.h - side) / 2.0;
    let pic = Rect::new(r.x + r.w * 0.04, y0, side, side);
    ui.canvas.draw_image(px, *pw, *ph, pic, false);
    let k = ((t / 5.0) as usize) % m.kernels.len().min(m.maps.len()).max(1);
    let kern = &m.kernels[k];
    let map = &m.maps[k.min(m.maps.len() - 1)];
    let scan = looped(t, 5.0);
    let pos = (scan * (map.w * map.h) as f32) as usize;
    let (mx, my) = (pos % map.w.max(1), pos / map.w.max(1));
    // The window on the picture.
    let ks = side * kern.w as f32 / *pw as f32 * (*pw as f32 / map.w as f32).max(1.0);
    let wx = pic.x + mx as f32 / map.w as f32 * side;
    let wy = pic.y + my as f32 / map.h as f32 * side;
    ui.canvas.stroke_round_rect(Rect::new(wx - ks / 2.0, wy - ks / 2.0, ks.max(6.0), ks.max(6.0)), 2.0, 1.6, c(GOLD));
    // The kernels, the current one highlighted.
    let kx = pic.right() + r.w * 0.05;
    let kcell = ((r.h - 40.0) / m.kernels.len().min(8) as f32).min(44.0);
    for (i, kn) in m.kernels.iter().take(8).enumerate() {
        let kr = Rect::new(kx, r.y + 20.0 + i as f32 * (kcell + 4.0), kcell, kcell);
        ui.canvas.draw_image(&kn.px, kn.w, kn.h, kr, false);
        if i == k {
            ui.canvas.stroke_round_rect(kr.inset(-2.0), 2.0, 1.6, c(GOLD));
            ui.canvas.line(wx + ks / 2.0, wy, kr.x - 4.0, kr.y + kr.h / 2.0, 1.0, c(GOLD).with_alpha(0.5));
        }
    }
    note(ui, Rect::new(kx - 10.0, r.y, kcell + 20.0, 16.0), &format!("{}×{}", kern.w, kern.h), 11.0, c(MUTED));
    // The feature map, written up to the window.
    let out = Rect::new(kx + kcell + r.w * 0.06, y0, side, side);
    let mut partial = map.px.clone();
    for (i, p) in partial.iter_mut().enumerate() {
        if i > pos {
            *p = modeldive_ui::canvas::pixel(c(0x0d0f16));
        }
    }
    ui.canvas.draw_image(&partial, map.w, map.h, out, false);
    ui.canvas.stroke_round_rect(out, 2.0, 1.0, white(0.2));
    let ox = out.x + mx as f32 / map.w as f32 * side;
    let oy = out.y + my as f32 / map.h as f32 * side;
    ui.canvas.fill_circle(ox, oy, 3.0, c(GOLD));
    note(ui, Rect::new(out.x, out.bottom() + 4.0, out.w, 16.0), &format!("{} × {}", map.w, map.h), 11.0, c(MUTED));
    note(ui, Rect::new(pic.x, pic.bottom() + 4.0, pic.w, 16.0), &format!("{} × {}", pw, ph), 11.0, c(MUTED));
}

pub(super) fn real_maps(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.maps.len().min(8);
    let cols = if n > 4 { 4 } else { n.max(1) };
    let rows = n.div_ceil(cols);
    let side = ((r.w - 20.0) / cols as f32 - 12.0).min((r.h - 30.0) / rows as f32 - 12.0);
    let total_w = cols as f32 * (side + 12.0);
    let x0 = r.x + (r.w - total_w) / 2.0;
    for (i, map) in m.maps.iter().take(n).enumerate() {
        let a = phase(t, 0.2 + i as f32 * 0.15, 0.6, Ease::OutCubic);
        let cell = Rect::new(x0 + (i % cols) as f32 * (side + 12.0), r.y + 10.0 + (i / cols) as f32 * (side + 12.0), side, side);
        ui.canvas.draw_image(&map.px, map.w, map.h, cell, false);
        if a < 1.0 {
            ui.canvas.fill_rect(cell, c(BG).with_alpha(1.0 - a));
        }
        if let Some(k) = m.kernels.get(i) {
            let kr = Rect::new(cell.x + 4.0, cell.y + 4.0, side * 0.18, side * 0.18);
            ui.canvas.draw_image(&k.px, k.w, k.h, kr, false);
            ui.canvas.stroke_round_rect(kr, 1.0, 1.0, white(0.6));
        }
    }
}

pub(super) fn real_pool(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let map = &m.maps[0];
    let pooled = &m.pooled[0];
    let side = (r.h - 40.0).min(r.w * 0.38);
    let y0 = r.y + (r.h - side) / 2.0;
    let a = Rect::new(r.x + r.w * 0.08, y0, side, side);
    let ps = side * pooled.w as f32 / map.w as f32;
    let b = Rect::new(r.right() - r.w * 0.08 - side, y0 + (side - ps) / 2.0, ps, ps * pooled.h as f32 / pooled.w as f32);
    ui.canvas.draw_image(&map.px, map.w, map.h, a, false);
    let k = phase(t, 0.5, 1.0, Ease::OutCubic);
    ui.canvas.draw_image(&pooled.px, pooled.w, pooled.h, b, false);
    if k < 1.0 {
        ui.canvas.fill_rect(b.inset(-1.0), c(BG).with_alpha(1.0 - k));
    }
    // The window moving over the map and the cell it writes.
    let scan = looped(t, 6.0);
    let i = (scan * (pooled.w * pooled.h) as f32) as usize % (pooled.w * pooled.h).max(1);
    let (px_, py_) = (i % pooled.w, i / pooled.w);
    let (fx, fy) = (map.w as f32 / pooled.w as f32, map.h as f32 / pooled.h as f32);
    let win = Rect::new(a.x + px_ as f32 * fx * side / map.w as f32, a.y + py_ as f32 * fy * side / map.h as f32, fx * side / map.w as f32, fy * side / map.h as f32);
    let cellr = Rect::new(b.x + px_ as f32 * b.w / pooled.w as f32, b.y + py_ as f32 * b.h / pooled.h as f32, b.w / pooled.w as f32, b.h / pooled.h as f32);
    ui.canvas.stroke_round_rect(win.inset(-1.5), 1.0, 1.5, c(GOLD));
    ui.canvas.stroke_round_rect(cellr.inset(-1.5), 1.0, 1.5, c(GOLD));
    ui.canvas.line(win.right(), win.y + win.h / 2.0, cellr.x, cellr.y + cellr.h / 2.0, 1.0, c(GOLD).with_alpha(0.5));
    note(ui, Rect::new(a.x, a.bottom() + 4.0, a.w, 16.0), &format!("{} × {}", map.w, map.h), 11.0, c(MUTED));
    note(ui, Rect::new(b.x - 40.0, b.bottom() + 4.0, b.w + 80.0, 16.0), &format!("{} → {} × {}", m.pool_name, pooled.w, pooled.h), 11.0, c(MUTED));
}

pub(super) fn sketch_kernel(ui: &mut Ui, r: Rect, t: f32) {
    real_kernel(ui, r, t, &data::sketch_conv());
}

pub(super) fn sketch_pool(ui: &mut Ui, r: Rect, t: f32) {
    real_pool(ui, r, t, &data::sketch_conv());
}

