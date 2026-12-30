//! Bespoke 60 fps pure-vector motion-graphics preview engine for ModelDive views.
//!
//! Every view that waits for a model, dataset, headset, agent trace, or recording renders its
//! own live, immediately interpretable motion-graphics animation so beginners and experts alike
//! understand what the view visualizes at a glance before opening a file.

use crate::lang::tr;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::{Font, Ui};


/// Distinct motion-graphics scene rendered for each studio view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewKind {
    Overview,
    ModelMri,
    LiveGalaxy,
    EmbeddingSpace,
    Tokenization,
    LogitLens,
    World3d,
    ThoughtTimeline,
    NeuronBio,
    ConceptSearch,
    Attention,
    RecurrentState,
    Attribution,
    AttentionHeads,
    MoeRouting,
    Patching,
    Apart,
    Steering,
    Circuits,
    SaeFeatures,
    WhatIf,
    LinearProbes,
    ChatStream,
    VisionPatch,
    AudioWave,
    GraphNet,
    ForecastFan,
    TensorsHealth,
    Recordings,
    HeadsetVr,
    MultiModels,
    AgentTrace,
    Datasets3d,
    DataPrep,
}

/// The moving picture of a page and its colour.
#[derive(Debug, Clone, Copy)]
pub struct ViewGuide {
    pub kind: PreviewKind,
    pub accent_hex: u32,
}

/// The picture that belongs to a page.
pub fn guide_for(view_name: &str) -> ViewGuide {
    match view_name {
        "Overview" => ViewGuide {
            kind: PreviewKind::Overview,
            accent_hex: 0x3B82F6,
        },
        "Model MRI" => ViewGuide {
            kind: PreviewKind::ModelMri,
            accent_hex: 0x06B6D4,
        },
        "Live" => ViewGuide {
            kind: PreviewKind::LiveGalaxy,
            accent_hex: 0x6366F1,
        },
        "Embedding space" | "Embeddings" => ViewGuide {
            kind: PreviewKind::EmbeddingSpace,
            accent_hex: 0x8B5CF6,
        },
        "Tokenization space" | "Tokenizer" | "Inspect tokens" => ViewGuide {
            kind: PreviewKind::Tokenization,
            accent_hex: 0x10B981,
        },
        "Logit lens" => ViewGuide {
            kind: PreviewKind::LogitLens,
            accent_hex: 0xF59E0B,
        },
        "3-D world" => ViewGuide {
            kind: PreviewKind::World3d,
            accent_hex: 0x14B8A6,
        },
        "Thought timeline" => ViewGuide {
            kind: PreviewKind::ThoughtTimeline,
            accent_hex: 0x38BDF8,
        },
        "Neuron biographies" => ViewGuide {
            kind: PreviewKind::NeuronBio,
            accent_hex: 0xEC4899,
        },
        "Concept search" => ViewGuide {
            kind: PreviewKind::ConceptSearch,
            accent_hex: 0x22D3EE,
        },
        "Attention" => ViewGuide {
            kind: PreviewKind::Attention,
            accent_hex: 0x3B82F6,
        },
        "State" => ViewGuide {
            kind: PreviewKind::RecurrentState,
            accent_hex: 0xA855F7,
        },
        "What it relies on" => ViewGuide {
            kind: PreviewKind::Attribution,
            accent_hex: 0x0EA5E9,
        },
        "Attribution" => ViewGuide {
            kind: PreviewKind::Attribution,
            accent_hex: 0xF97316,
        },
        "Heads" => ViewGuide {
            kind: PreviewKind::AttentionHeads,
            accent_hex: 0x6366F1,
        },
        "Routing" | "Experts" => ViewGuide {
            kind: PreviewKind::MoeRouting,
            accent_hex: 0x10B981,
        },
        "Patching" => ViewGuide {
            kind: PreviewKind::Patching,
            accent_hex: 0xEF4444,
        },
        "Steering" => ViewGuide {
            kind: PreviewKind::Steering,
            accent_hex: 0x14B8A6,
        },
        "Circuits" => ViewGuide {
            kind: PreviewKind::Circuits,
            accent_hex: 0x8B5CF6,
        },
        "Features" => ViewGuide {
            kind: PreviewKind::SaeFeatures,
            accent_hex: 0xF59E0B,
        },
        "What-if lab" => ViewGuide {
            kind: PreviewKind::WhatIf,
            accent_hex: 0x06B6D4,
        },
        "Probes" => ViewGuide {
            kind: PreviewKind::LinearProbes,
            accent_hex: 0x10B981,
        },
        "Chat" | "Text to text" | "Encode" | "Arena" | "Compare" => ViewGuide {
            kind: PreviewKind::ChatStream,
            accent_hex: 0x3B82F6,
        },
        "See" | "Generate" => ViewGuide {
            kind: PreviewKind::VisionPatch,
            accent_hex: 0xEC4899,
        },
        "Listen" | "Speak" | "Sound of the model" => ViewGuide {
            kind: PreviewKind::AudioWave,
            accent_hex: 0x14B8A6,
        },
        "Graph" | "Recommend" | "Live network" => ViewGuide {
            kind: PreviewKind::GraphNet,
            accent_hex: 0x6366F1,
        },
        "Forecast" | "Loss landscape" | "Time machine" | "Training runs" => ViewGuide {
            kind: PreviewKind::ForecastFan,
            accent_hex: 0xF59E0B,
        },
        "Recordings" => ViewGuide {
            kind: PreviewKind::Recordings,
            accent_hex: 0x3B82F6,
        },
        "Headset" => ViewGuide {
            kind: PreviewKind::HeadsetVr,
            accent_hex: 0x06B6D4,
        },
        "Models" => ViewGuide {
            kind: PreviewKind::MultiModels,
            accent_hex: 0x8B5CF6,
        },
        "Agent lab" => ViewGuide {
            kind: PreviewKind::AgentTrace,
            accent_hex: 0x3B82F6,
        },
        "Datasets 3-D" => ViewGuide {
            kind: PreviewKind::Datasets3d,
            accent_hex: 0x14B8A6,
        },
        "Data prep" => ViewGuide {
            kind: PreviewKind::DataPrep,
            accent_hex: 0x10B981,
        },
        "Tensors" => ViewGuide {
            kind: PreviewKind::TensorsHealth,
            accent_hex: 0x3B82F6,
        },
        "Architecture" => ViewGuide {
            kind: PreviewKind::Overview,
            accent_hex: 0x6366F1,
        },
        "Health" => ViewGuide {
            kind: PreviewKind::TensorsHealth,
            accent_hex: 0x10B981,
        },
        "Benchmark" | "Eval" => ViewGuide {
            kind: PreviewKind::ForecastFan,
            accent_hex: 0x0EA5E9,
        },
        "Perplexity" => ViewGuide {
            kind: PreviewKind::LogitLens,
            accent_hex: 0xF59E0B,
        },
        "Profiler" => ViewGuide {
            kind: PreviewKind::Recordings,
            accent_hex: 0x06B6D4,
        },
        "Cost & carbon" => ViewGuide {
            kind: PreviewKind::ForecastFan,
            accent_hex: 0x22C55E,
        },
        "Red-team bench" => ViewGuide {
            kind: PreviewKind::WhatIf,
            accent_hex: 0xEF4444,
        },
        "Memorisation & privacy" => ViewGuide {
            kind: PreviewKind::ConceptSearch,
            accent_hex: 0xF97316,
        },
        "Model card" => ViewGuide {
            kind: PreviewKind::Overview,
            accent_hex: 0x6366F1,
        },
        "Mindbreaker" => ViewGuide {
            kind: PreviewKind::Apart,
            accent_hex: 0xEC4899,
        },
        "Model surgery" | "Edit" => ViewGuide {
            kind: PreviewKind::Patching,
            accent_hex: 0xEC4899,
        },
        "Deploy" => ViewGuide {
            kind: PreviewKind::MultiModels,
            accent_hex: 0x0EA5E9,
        },
        "Trust" | "Fingerprint" => ViewGuide {
            kind: PreviewKind::Circuits,
            accent_hex: 0x14B8A6,
        },
        "How it learns" => ViewGuide {
            kind: PreviewKind::ThoughtTimeline,
            accent_hex: 0x8B5CF6,
        },
        "Guided investigations" => ViewGuide {
            kind: PreviewKind::AgentTrace,
            accent_hex: 0x3B82F6,
        },
        "Dataset link" => ViewGuide {
            kind: PreviewKind::Datasets3d,
            accent_hex: 0x14B8A6,
        },
        _ => ViewGuide {
            kind: PreviewKind::TensorsHealth,
            accent_hex: 0x3B82F6,
        },
    }
}

/// Draw a sleek framed 60 fps pure-vector motion-graphics preview inside `r`.
pub fn draw_preview(ui: &mut Ui, r: Rect, kind: PreviewKind, accent: Color) {
    if r.w < 60.0 || r.h < 60.0 {
        return;
    }
    let reduced = ui.state.reduced_motion;
    let time = if reduced { 1.4f32 } else { ui.input.time as f32 };
    if !reduced {
        ui.state.animating = true;
    }

    // Cinematic dark slate studio stage (high contrast in both Light and Dark app themes).
    let stage_bg = if ui.theme.dark { Color::hex(0x0B101D) } else { Color::hex(0x0F172A) };
    let stage_top = Color::hex(0x16223A);
    ui.canvas.fill_round_rect(r, 12.0, stage_bg);
    ui.canvas.push_clip(r);

    // Soft ambient radial tint + subtle technical dot grid.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.54;
    let rad = r.w.min(r.h) * 0.55;
    ui.canvas.fill_circle(cx, cy, rad, accent.with_alpha(0.09));
    ui.canvas.fill_circle(cx + rad * 0.35, cy - rad * 0.25, rad * 0.55, stage_top.with_alpha(0.45));

    let step = 20.0;
    let mut gx = r.x + 14.0;
    while gx < r.right() - 8.0 {
        let mut gy = r.y + 14.0;
        while gy < r.bottom() - 8.0 {
            ui.canvas.fill_dot(gx, gy, 0.9, Color::WHITE.with_alpha(0.08));
            gy += step;
        }
        gx += step;
    }

    let art = Rect::new(r.x + 12.0, r.y + 14.0, (r.w - 24.0).max(40.0), (r.h - 26.0).max(40.0));
    match kind {
        PreviewKind::Overview => anim_overview(ui, art, time, accent),
        PreviewKind::ModelMri => anim_model_mri(ui, art, time, accent),
        PreviewKind::LiveGalaxy => anim_live_galaxy(ui, art, time, accent),
        PreviewKind::EmbeddingSpace => anim_embedding_space(ui, art, time, accent),
        PreviewKind::Tokenization => anim_tokenization(ui, art, time, accent),
        PreviewKind::LogitLens => anim_logit_lens(ui, art, time, accent),
        PreviewKind::World3d => anim_world_3d(ui, art, time, accent),
        PreviewKind::ThoughtTimeline => anim_thought_timeline(ui, art, time, accent),
        PreviewKind::NeuronBio => anim_neuron_bio(ui, art, time, accent),
        PreviewKind::ConceptSearch => anim_concept_search(ui, art, time, accent),
        PreviewKind::Attention => anim_attention(ui, art, time, accent),
        PreviewKind::RecurrentState => anim_recurrent_state(ui, art, time, accent),
        PreviewKind::Attribution => anim_attribution(ui, art, time, accent),
        PreviewKind::AttentionHeads => anim_attention_heads(ui, art, time, accent),
        PreviewKind::MoeRouting => anim_moe_routing(ui, art, time, accent),
        PreviewKind::Apart => anim_apart(ui, art, time, accent),
        PreviewKind::Patching => anim_patching(ui, art, time, accent),
        PreviewKind::Steering => anim_steering(ui, art, time, accent),
        PreviewKind::Circuits => anim_circuits(ui, art, time, accent),
        PreviewKind::SaeFeatures => anim_sae_features(ui, art, time, accent),
        PreviewKind::WhatIf => anim_what_if(ui, art, time, accent),
        PreviewKind::LinearProbes => anim_linear_probes(ui, art, time, accent),
        PreviewKind::ChatStream => anim_chat_stream(ui, art, time, accent),
        PreviewKind::VisionPatch => anim_vision_patch(ui, art, time, accent),
        PreviewKind::AudioWave => anim_audio_wave(ui, art, time, accent),
        PreviewKind::GraphNet => anim_graph_net(ui, art, time, accent),
        PreviewKind::ForecastFan => anim_forecast_fan(ui, art, time, accent),
        PreviewKind::TensorsHealth => anim_tensors_health(ui, art, time, accent),
        PreviewKind::Recordings => anim_recordings(ui, art, time, accent),
        PreviewKind::HeadsetVr => anim_headset_vr(ui, art, time, accent),
        PreviewKind::MultiModels => anim_multi_models(ui, art, time, accent),
        PreviewKind::AgentTrace => anim_agent_trace(ui, art, time, accent),
        PreviewKind::Datasets3d => anim_datasets_3d(ui, art, time, accent),
        PreviewKind::DataPrep => anim_data_prep(ui, art, time, accent),
    }

    ui.canvas.pop_clip();
    ui.canvas.stroke_round_rect(r, 12.0, 1.0, accent.with_alpha(if ui.theme.dark { 0.34 } else { 0.28 }));
}

// =============================================================================================
// Individual pure-vector 60 fps motion-graphics animations
// =============================================================================================

const PAL: [u32; 6] = [0x38BDF8, 0x818CF8, 0x34D399, 0xFBBF24, 0xF472B6, 0x2DD4BF];

fn draw_glow_node(c: &mut Canvas, x: f32, y: f32, r: f32, col: Color) {
    c.fill_circle(x, y, r * 2.1, col.with_alpha(0.18));
    c.fill_circle(x, y, r, col);
    c.fill_circle(x - r * 0.25, y - r * 0.25, r * 0.34, Color::WHITE.with_alpha(0.55));
}

fn draw_quad_bezier(c: &mut Canvas, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), w: f32, col: Color) {
    let mut pts = [(0.0f32, 0.0f32); 17];
    for (i, slot) in pts.iter_mut().enumerate() {
        let t = i as f32 / 16.0;
        let u = 1.0 - t;
        *slot = (u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0, u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1);
    }
    c.polyline(&pts, w, col);
}

fn anim_overview(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Left: stacked architecture blocks with flowing packet pulse; Right: animated precision ring + bars.
    let lw = r.w * 0.54;
    let labels = ["Embed", "Attn ×32", "MLP ×32", "LM Head"];
    let cols = [Color::hex(0x818CF8), acc, Color::hex(0x2DD4BF), Color::hex(0x34D399)];
    let bh = ((r.h - 24.0) / 4.0).clamp(18.0, 28.0);
    let gap = 6.0;
    let total_h = bh * 4.0 + gap * 3.0;
    let y0 = r.y + (r.h - total_h) * 0.5;
    let pulse_y = y0 + ((t * 0.65).fract()) * total_h;
    for i in 0..4 {
        let by = y0 + i as f32 * (bh + gap);
        let br = Rect::new(r.x + 4.0, by, lw - 12.0, bh);
        let dist = ((by + bh * 0.5) - pulse_y).abs() / 36.0;
        let glow = (1.0 - dist.min(1.0)).powi(2);
        ui.canvas.fill_round_rect(br, 6.0, cols[i].with_alpha(0.14 + 0.24 * glow));
        ui.canvas.stroke_round_rect(br, 6.0, 1.0 + glow * 0.8, cols[i].with_alpha(0.45 + 0.50 * glow));
        ui.text.draw_in(ui.canvas, labels[i], Rect::new(br.x + 10.0, br.y, br.w - 40.0, br.h), 10.5, Font::Bold, Color::WHITE.with_alpha(0.9), 0.0);
        let fill_w = (br.w * 0.32) * (0.65 + 0.35 * (t * 2.0 + i as f32).sin().abs());
        ui.canvas.fill_round_rect(Rect::new(br.right() - fill_w - 8.0, br.y + bh * 0.35, fill_w, bh * 0.30), 3.0, cols[i].with_alpha(0.75));
    }
    // Right: animated parameter donut ring.
    let cx = r.x + lw + (r.w - lw) * 0.52;
    let cy = r.y + r.h * 0.5;
    let rad = ((r.w - lw).min(r.h) * 0.34).clamp(22.0, 44.0);
    ui.canvas.stroke_circle(cx, cy, rad, 6.0, Color::WHITE.with_alpha(0.10));
    let segs = 36;
    for s in 0..segs {
        let a0 = -1.57 + s as f32 / segs as f32 * std::f32::consts::TAU;
        let a1 = a0 + std::f32::consts::TAU / segs as f32;
        let phase = ((s as f32 / segs as f32) + t * 0.12).fract();
        let col = if phase < 0.45 { acc } else if phase < 0.78 { Color::hex(0x34D399) } else { Color::hex(0x818CF8) };
        ui.canvas.line(cx + a0.cos() * rad, cy + a0.sin() * rad, cx + a1.cos() * rad, cy + a1.sin() * rad, 5.5, col);
    }
    ui.label_center(Rect::new(cx - 28.0, cy - 10.0, 56.0, 20.0), "Q4_K", 11.5, Font::Mono, Color::WHITE);
}

fn anim_model_mri(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 6 isometric 3-D weight slices stacked along Z with a glowing cyan laser scan plane sweeping across.
    let n = 6usize;
    let scan = (t * 0.55).sin() * 0.5 + 0.5;
    let scan_idx = scan * (n - 1) as f32;
    let sx_span = (r.w * 0.58).min(170.0);
    let slice_w = (r.w * 0.28).clamp(48.0, 74.0);
    let slice_h = (r.h * 0.58).clamp(56.0, 96.0);
    let x0 = r.x + (r.w - sx_span - slice_w) * 0.5;
    let cy = r.y + r.h * 0.52;
    for i in 0..n {
        let frac = i as f32 / (n - 1) as f32;
        let x = x0 + frac * sx_span;
        let y = cy - slice_h * 0.5 + (frac - 0.5) * 14.0;
        let skew = 16.0;
        let near = (1.0 - (i as f32 - scan_idx).abs().min(1.5) / 1.5).powi(2);
        let col = if near > 0.3 { acc } else { Color::hex(PAL[i % PAL.len()]) };
        let p0 = (x, y + skew);
        let p1 = (x + slice_w, y);
        let p2 = (x + slice_w, y + slice_h - skew);
        let p3 = (x, y + slice_h);
        let fill = col.with_alpha(0.11 + 0.26 * near);
        ui.canvas.fill_triangle([p0, p1, p2], fill);
        ui.canvas.fill_triangle([p0, p2, p3], fill);
        let edge = col.with_alpha(0.45 + 0.55 * near);
        ui.canvas.polyline(&[p0, p1, p2, p3, p0], 1.2 + near * 1.1, edge);
        // Weight activation voxels inside the active slice.
        if near > 0.15 {
            for r_i in 0..3 {
                for c_i in 0..3 {
                    let u = (c_i as f32 + 0.5) / 3.0;
                    let v = (r_i as f32 + 0.5) / 3.0;
                    let px = x + u * slice_w;
                    let py = y + skew * (1.0 - u) + v * (slice_h - skew);
                    let act = ((i * 7 + r_i * 5 + c_i * 3) as f32 + t * 2.5).sin() * 0.5 + 0.5;
                    ui.canvas.fill_circle(px, py, 1.8 + act * 2.2 * near, Color::WHITE.with_alpha(0.25 + 0.65 * act * near));
                }
            }
        }
    }
    // Sweeping laser scan beam.
    let lx = x0 + scan * sx_span + slice_w * 0.5;
    ui.canvas.line(lx, r.y + 4.0, lx, r.bottom() - 4.0, 4.0, acc.with_alpha(0.22));
    ui.canvas.line(lx, r.y + 4.0, lx, r.bottom() - 4.0, 1.5, Color::WHITE.with_alpha(0.85));
}

fn anim_live_galaxy(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let rx = r.w * 0.39;
    let ry = r.h * 0.34;
    // Tilted orbital rings.
    for ring in [0.55f32, 0.92f32] {
        let mut pts = [(0.0f32, 0.0f32); 37];
        for (i, slot) in pts.iter_mut().enumerate() {
            let a = i as f32 / 36.0 * std::f32::consts::TAU;
            *slot = (cx + a.cos() * rx * ring, cy + a.sin() * ry * ring);
        }
        ui.canvas.polyline(&pts, 1.0, Color::WHITE.with_alpha(0.11));
    }
    // Orbiting token stars + glowing attention arcs to active focus star.
    let mut stars = [(0.0f32, 0.0f32, 0.0f32); 9];
    for (i, slot) in stars.iter_mut().enumerate() {
        let orbit = if i % 2 == 0 { 0.92 } else { 0.55 };
        let a = t * (0.42 + (i % 3) as f32 * 0.14) + i as f32 * 0.72;
        let x = cx + a.cos() * rx * orbit;
        let y = cy + a.sin() * ry * orbit;
        let z = a.sin() * 0.5 + 0.5;
        *slot = (x, y, z);
    }
    let focus = ((t * 0.7) as usize) % stars.len();
    let fpt = (stars[focus].0, stars[focus].1);
    for (i, &(x, y, _)) in stars.iter().enumerate() {
        if i == focus {
            continue;
        }
        let mid = ((x + fpt.0) * 0.5, (y + fpt.1) * 0.5 - 14.0);
        let strength = ((i as f32 * 1.7 + t).sin() * 0.5 + 0.5).powi(2);
        draw_quad_bezier(ui.canvas, (x, y), mid, fpt, 1.0 + strength * 1.4, acc.with_alpha(0.18 + 0.65 * strength));
    }
    for (i, &(x, y, z)) in stars.iter().enumerate() {
        let col = if i == focus { Color::hex(0x39D9C6) } else { Color::hex(PAL[i % PAL.len()]) };
        draw_glow_node(ui.canvas, x, y, if i == focus { 5.5 } else { 2.8 + z * 2.2 }, col);
    }
}

fn anim_embedding_space(ui: &mut Ui, r: Rect, t: f32, _acc: Color) {
    // 3 rotating semantic clusters in 3-D perspective with tether edges.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let scale = r.w.min(r.h) * 0.42;
    let clusters: [((f32, f32, f32), u32, &str); 3] = [
        ((-0.62, -0.25, 0.25), 0x38BDF8, "Code"),
        ((0.58, -0.18, -0.35), 0x34D399, "Science"),
        ((0.02, 0.46, 0.30), 0xF472B6, "World"),
    ];
    let ang = t * 0.45;
    let (sa, ca) = ang.sin_cos();
    let proj = |x: f32, y: f32, z: f32| -> (f32, f32, f32) {
        let rx = x * ca - z * sa;
        let rz = x * sa + z * ca;
        let persp = 1.0 / (2.3 - rz * 0.55);
        (cx + rx * scale * 1.9 * persp, cy + y * scale * 1.7 * persp, persp)
    };
    for (ci, &((ox, oy, oz), hex, name)) in clusters.iter().enumerate() {
        let col = Color::hex(hex);
        let (hx, hy, hp) = proj(ox, oy, oz);
        ui.canvas.fill_circle(hx, hy, 22.0 * hp, col.with_alpha(0.10));
        for k in 0..6 {
            let kf = k as f32;
            let dx = (kf * 2.1 + ci as f32).sin() * 0.22;
            let dy = (kf * 1.7 + ci as f32 * 2.0).cos() * 0.18;
            let dz = (kf * 2.9).sin() * 0.20;
            let (px, py, pp) = proj(ox + dx, oy + dy, oz + dz);
            ui.canvas.line(hx, hy, px, py, 0.9, col.with_alpha(0.28));
            ui.canvas.fill_circle(px, py, (2.4 + (k % 2) as f32) * pp * 1.5, col.with_alpha(0.88));
        }
        ui.label_center(Rect::new(hx - 28.0, hy - 22.0 * hp - 10.0, 56.0, 14.0), name, 9.5, Font::Bold, col);
    }
}

fn anim_tokenization(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Live subword pills separating smoothly with token ID badges beneath.
    let pieces = [("Trans", "8912"), ("form", "1420"), ("ers", "388"), (" think", "1781"), ("!", "0")];
    let split = ((t * 0.9).sin() * 0.5 + 0.5).powf(0.7);
    let gap = 2.0 + split * 9.0;
    let widths: Vec<f32> = pieces.iter().map(|(s, _)| ui.text_width(s, 12.0, Font::Bold) + 14.0).collect();
    let total = widths.iter().sum::<f32>() + gap * (pieces.len() - 1) as f32;
    let scale = if total > r.w - 8.0 { (r.w - 8.0) / total } else { 1.0 };
    let mut x = r.x + (r.w - total * scale) * 0.5;
    let cy = r.y + r.h * 0.44;
    let active = ((t * 1.4) as usize) % pieces.len();
    for (i, ((tok, tid), &w0)) in pieces.iter().zip(&widths).enumerate() {
        let w = w0 * scale;
        let col = Color::hex(PAL[i % PAL.len()]);
        let hot = i == active;
        let pr = Rect::new(x, cy - 16.0 - if hot { 3.0 } else { 0.0 }, w, 28.0);
        ui.canvas.fill_round_rect(pr, 7.0, col.with_alpha(if hot { 0.34 } else { 0.16 }));
        ui.canvas.stroke_round_rect(pr, 7.0, if hot { 1.6 } else { 1.0 }, col.with_alpha(if hot { 0.95 } else { 0.55 }));
        ui.label_center(pr, tok, 11.5 * scale.max(0.8), Font::Bold, Color::WHITE);
        ui.label_center(Rect::new(x, cy + 16.0, w, 16.0), tid, 9.5, Font::Mono, if hot { acc } else { Color::WHITE.with_alpha(0.55) });
        x += w + gap * scale;
    }
    // Animated BPE merge bridge under active token pair.
    let bx = r.x + r.w * (0.24 + 0.52 * split);
    ui.canvas.line(bx - 18.0, cy + 38.0, bx + 18.0, cy + 38.0, 1.8, acc.with_alpha(0.75));
    ui.canvas.fill_circle(bx, cy + 38.0, 3.0, acc);
}

fn anim_logit_lens(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 5 layers evolving from uncertain guesses at L0 to confident "Paris 94%" at L32.
    let rows = [
        ("L0", "the", 0.22f32),
        ("L8", "city", 0.41),
        ("L16", "France", 0.62),
        ("L24", "Paris", 0.81),
        ("L32", "Paris", 0.95),
    ];
    let active = ((t * 1.1) as usize) % rows.len();
    let rh = ((r.h - 14.0) / 5.0).clamp(16.0, 24.0);
    let y0 = r.y + (r.h - rh * 5.0) * 0.5;
    for (i, &(layer, word, base_p)) in rows.iter().enumerate() {
        let y = y0 + i as f32 * rh;
        let p = (base_p + 0.04 * (t * 2.4 + i as f32).sin()).clamp(0.1, 0.98);
        let hot = i == active;
        let col = if i >= 3 { Color::hex(0x34D399) } else if i == 2 { acc } else { Color::hex(0x818CF8) };
        ui.label(Rect::new(r.x + 2.0, y, 30.0, rh), layer, 10.0, Font::Mono, if hot { Color::WHITE } else { Color::WHITE.with_alpha(0.55) });
        let bar_x = r.x + 34.0;
        let bar_max = (r.w - 118.0).max(40.0);
        ui.canvas.fill_round_rect(Rect::new(bar_x, y + 4.0, bar_max, rh - 8.0), 4.0, Color::WHITE.with_alpha(0.08));
        ui.canvas.fill_round_rect(Rect::new(bar_x, y + 4.0, bar_max * p, rh - 8.0), 4.0, col.with_alpha(if hot { 0.92 } else { 0.58 }));
        ui.label(Rect::new(bar_x + bar_max + 8.0, y, 72.0, rh), &format!("{word} {:.0}%", p * 100.0), 10.0, Font::Mono, if hot { Color::WHITE } else { col });
    }
}

fn anim_world_3d(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Rotating isometric 3-D neural tower with floating floor decks + rising activation beam.
    let cx = r.x + r.w * 0.5;
    let floors = 5usize;
    let ang = t * 0.65;
    let rw = (r.w * 0.28).clamp(38.0, 68.0);
    let rh = rw * 0.38;
    let top_y = r.y + 18.0;
    let bot_y = r.bottom() - 18.0;
    let elev_y = bot_y - ((t * 0.48).fract()) * (bot_y - top_y);
    // Vertical elevator beams.
    ui.canvas.line(cx, top_y, cx, bot_y, 2.5, acc.with_alpha(0.28));
    draw_glow_node(ui.canvas, cx, elev_y, 4.5, Color::WHITE);
    for i in 0..floors {
        let f = i as f32 / (floors - 1) as f32;
        let fy = bot_y - f * (bot_y - top_y);
        let col = Color::hex(PAL[i % PAL.len()]);
        let near = (1.0 - (fy - elev_y).abs() / 36.0).clamp(0.0, 1.0);
        let mut pts = [(0.0f32, 0.0f32); 5];
        for (k, slot) in pts.iter_mut().take(4).enumerate() {
            let a = ang + k as f32 * std::f32::consts::FRAC_PI_2;
            *slot = (cx + a.cos() * rw, fy + a.sin() * rh);
        }
        pts[4] = pts[0];
        ui.canvas.fill_triangle([pts[0], pts[1], pts[2]], col.with_alpha(0.12 + 0.24 * near));
        ui.canvas.fill_triangle([pts[0], pts[2], pts[3]], col.with_alpha(0.12 + 0.24 * near));
        ui.canvas.polyline(&pts, 1.1 + near * 1.0, col.with_alpha(0.55 + 0.45 * near));
    }
}

fn anim_thought_timeline(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Multi-track flowing residual-stream ribbons + live moving playhead.
    let tracks = [Color::hex(0x38BDF8), Color::hex(0x818CF8), Color::hex(0x34D399), Color::hex(0xF472B6)];
    let n = 36usize;
    let play_u = (t * 0.28).fract();
    let px = r.x + play_u * r.w;
    for (ti, &col) in tracks.iter().enumerate() {
        let mut pts = Vec::with_capacity(n);
        let base_y = r.y + r.h * (0.24 + ti as f32 * 0.18);
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            let wave = (u * 7.0 + t * (1.4 + ti as f32 * 0.25) + ti as f32 * 1.3).sin() * (r.h * 0.10);
            let wave2 = (u * 13.0 - t * 1.1).cos() * (r.h * 0.04);
            pts.push((r.x + u * r.w, (base_y + wave + wave2).clamp(r.y + 6.0, r.bottom() - 6.0)));
        }
        ui.canvas.polyline(&pts, 2.0, col.with_alpha(0.85));
        let idx = ((play_u * (n - 1) as f32).round() as usize).min(n - 1);
        draw_glow_node(ui.canvas, pts[idx].0, pts[idx].1, 3.4, col);
    }
    ui.canvas.line(px, r.y + 4.0, px, r.bottom() - 4.0, 1.4, acc.with_alpha(0.75));
}

fn anim_neuron_bio(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Left: firing neuron soma + dendrites; Right: scrolling activation spike trace.
    let sx = r.x + r.w * 0.25;
    let sy = r.y + r.h * 0.5;
    let fire = ((t * 2.2).sin().max(0.0)).powi(2);
    for k in 0..6 {
        let a = k as f32 / 6.0 * std::f32::consts::TAU + 0.3;
        let len = (r.h * 0.34).min(38.0);
        let ex = sx + a.cos() * len;
        let ey = sy + a.sin() * len;
        ui.canvas.line(sx, sy, ex, ey, 1.4, acc.with_alpha(0.45 + 0.45 * fire));
        ui.canvas.fill_circle(ex, ey, 2.5, acc.with_alpha(0.75));
    }
    draw_glow_node(ui.canvas, sx, sy, 8.0 + fire * 3.0, acc);
    // Scrolling spike oscilloscope on the right.
    let ox = r.x + r.w * 0.45;
    let ow = r.w * 0.52;
    let oy = r.bottom() - 16.0;
    ui.canvas.line(ox, oy, ox + ow, oy, 1.0, Color::WHITE.with_alpha(0.16));
    let mut pts = Vec::with_capacity(40);
    for i in 0..40 {
        let u = i as f32 / 39.0;
        let ph = u * 10.0 - t * 3.0;
        let spike = (ph.sin().max(0.0)).powi(6) * (r.h * 0.62);
        let noise = (ph * 3.7).sin() * 2.5;
        pts.push((ox + u * ow, (oy - spike - 4.0 + noise).clamp(r.y + 6.0, oy)));
    }
    ui.canvas.polyline(&pts, 2.0, acc);
}

fn anim_concept_search(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Rotating vector radar sweep locking onto concept targets.
    let cx = r.x + r.w * 0.44;
    let cy = r.y + r.h * 0.52;
    let rad = (r.w.min(r.h) * 0.42).clamp(26.0, 56.0);
    for f in [0.35f32, 0.68, 1.0] {
        ui.canvas.stroke_circle(cx, cy, rad * f, 1.0, acc.with_alpha(0.22));
    }
    let ang = t * 1.4;
    let bx = cx + ang.cos() * rad;
    let by = cy + ang.sin() * rad;
    ui.canvas.line(cx, cy, bx, by, 2.0, acc);
    let targets = [(0.55f32, 0.6f32, "0.94"), (2.3, 0.82, "0.87"), (4.4, 0.52, "0.81")];
    for &(ta, tf, score) in &targets {
        let tx = cx + ta.cos() * rad * tf;
        let ty = cy + ta.sin() * rad * tf;
        let diff = ((ang - ta).rem_euclid(std::f32::consts::TAU)).min(std::f32::consts::TAU);
        let ping = (1.0 - (diff / 2.2).min(1.0)).powi(2);
        draw_glow_node(ui.canvas, tx, ty, 3.0 + ping * 2.5, Color::hex(0x34D399));
        if ping > 0.25 {
            ui.label(Rect::new(tx + 6.0, ty - 8.0, 36.0, 14.0), score, 9.5, Font::Mono, Color::WHITE.with_alpha(0.4 + 0.6 * ping));
        }
    }
    // Right side matching bars.
    let rx = cx + rad + 16.0;
    let rw = (r.right() - rx - 4.0).max(30.0);
    if rw > 42.0 {
        for (i, (lbl, frac)) in [("L18", 0.94f32), ("L21", 0.87), ("L14", 0.78)].iter().enumerate() {
            let y = r.y + 18.0 + i as f32 * 28.0;
            ui.label(Rect::new(rx, y, rw, 12.0), lbl, 9.5, Font::Mono, Color::WHITE.with_alpha(0.75));
            ui.canvas.fill_round_rect(Rect::new(rx, y + 14.0, rw, 6.0), 3.0, Color::WHITE.with_alpha(0.10));
            ui.canvas.fill_round_rect(Rect::new(rx, y + 14.0, rw * (*frac), 6.0), 3.0, acc);
        }
    }
}

fn anim_attention(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Left: causal lower-triangular attention heatmap; Right: live curved attention arcs.
    let n = 6usize;
    let cell = ((r.h - 14.0) / n as f32).min((r.w * 0.46) / n as f32).clamp(11.0, 22.0);
    let gx0 = r.x + 8.0;
    let gy0 = r.y + (r.h - cell * n as f32) * 0.5;
    let active_row = ((t * 1.1) as usize) % n;
    for row in 0..n {
        for col in 0..=row {
            let w = ((row * 3 + col * 5) as f32 * 0.9 + t * 1.5).sin() * 0.35 + 0.55;
            let boost = if row == active_row { 1.0 } else { 0.45 };
            let cr = Rect::new(gx0 + col as f32 * cell + 1.0, gy0 + row as f32 * cell + 1.0, cell - 2.0, cell - 2.0);
            ui.canvas.fill_round_rect(cr, 3.0, acc.with_alpha((w * boost).clamp(0.12, 0.96)));
        }
    }
    // Right: vertical token columns with Bezier attention ribbons.
    let rx0 = gx0 + cell * n as f32 + 22.0;
    let rw = (r.right() - rx0 - 10.0).max(36.0);
    let x_l = rx0;
    let x_r = rx0 + rw;
    for i in 0..n {
        let y = gy0 + (i as f32 + 0.5) * cell;
        let is_q = i == active_row;
        ui.canvas.fill_circle(x_l, y, if is_q { 4.0 } else { 2.5 }, if is_q { Color::WHITE } else { acc.with_alpha(0.6) });
        ui.canvas.fill_circle(x_r, y, 2.5, Color::hex(0x34D399).with_alpha(0.75));
        if i <= active_row {
            let qy = gy0 + (active_row as f32 + 0.5) * cell;
            let strength = ((active_row * 3 + i * 5) as f32 * 0.9 + t * 1.5).sin() * 0.35 + 0.55;
            draw_quad_bezier(ui.canvas, (x_l, qy), ((x_l + x_r) * 0.5, (qy + y) * 0.5), (x_r, y), 1.0 + strength * 2.0, acc.with_alpha(0.25 + 0.65 * strength));
        }
    }
}

fn anim_recurrent_state(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Glowing circular state reservoir with spiraling decay waves.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let rad = (r.w.min(r.h) * 0.38).clamp(24.0, 48.0);
    for ring in 0..4 {
        let rr = rad * (0.4 + ring as f32 * 0.22);
        let a = t * (1.2 - ring as f32 * 0.22) + ring as f32;
        ui.canvas.stroke_circle(cx, cy, rr, 1.4, acc.with_alpha(0.18 + ring as f32 * 0.14));
        draw_glow_node(ui.canvas, cx + a.cos() * rr, cy + a.sin() * rr, 3.2, Color::hex(PAL[ring % PAL.len()]));
    }
    // Incoming token pulse entering the state ring from the left.
    let u = (t * 0.85).fract();
    let ix = r.x + 8.0 + u * (cx - rad - r.x - 8.0);
    ui.canvas.line(r.x + 8.0, cy, cx - rad, cy, 1.5, acc.with_alpha(0.35));
    draw_glow_node(ui.canvas, ix, cy, 3.5, Color::WHITE);
    ui.label_center(Rect::new(cx - 24.0, cy - 8.0, 48.0, 16.0), "h(t)", 11.0, Font::Mono, Color::WHITE);
}

fn anim_attribution(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Diverging positive/negative token influence bars around a central zero baseline.
    let items = [("capital", 0.88f32), ("of", 0.24), ("France", 0.94), ("is", 0.18), ("not", -0.56)];
    let mid_x = r.x + r.w * 0.48;
    ui.canvas.line(mid_x, r.y + 6.0, mid_x, r.bottom() - 6.0, 1.0, Color::WHITE.with_alpha(0.22));
    let rh = ((r.h - 12.0) / items.len() as f32).clamp(16.0, 24.0);
    let y0 = r.y + (r.h - rh * items.len() as f32) * 0.5;
    let max_bar = (r.w * 0.42).max(24.0);
    for (i, &(tok, v0)) in items.iter().enumerate() {
        let v = (v0 * (0.85 + 0.15 * (t * 2.1 + i as f32).sin())).clamp(-1.0, 1.0);
        let y = y0 + i as f32 * rh;
        let col = if v >= 0.0 { Color::hex(0x34D399) } else { Color::hex(0xF43F5E) };
        let bw = v.abs() * max_bar;
        let bx = if v >= 0.0 { mid_x + 2.0 } else { mid_x - 2.0 - bw };
        ui.canvas.fill_round_rect(Rect::new(bx, y + 4.0, bw.max(4.0), rh - 8.0), 3.5, col.with_alpha(0.85));
        ui.label(Rect::new(r.x + 4.0, y, 56.0, rh), tok, 10.5, Font::Mono, Color::WHITE.with_alpha(0.85));
    }
    let _ = acc;
}

fn anim_attention_heads(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 4×3 grid of mini attention head pattern cards (diagonal, stripe, induction).
    let cols = 4usize;
    let rows = 3usize;
    let gap = 7.0;
    let cw = ((r.w - gap * (cols - 1) as f32) / cols as f32).max(24.0);
    let ch = ((r.h - gap * (rows - 1) as f32) / rows as f32).max(20.0);
    let hot = ((t * 1.5) as usize) % (cols * rows);
    for idx in 0..(cols * rows) {
        let c = idx % cols;
        let rr = idx / cols;
        let box_r = Rect::new(r.x + c as f32 * (cw + gap), r.y + rr as f32 * (ch + gap), cw, ch);
        let col = Color::hex(PAL[idx % PAL.len()]);
        let is_hot = idx == hot;
        ui.canvas.fill_round_rect(box_r, 5.0, col.with_alpha(if is_hot { 0.24 } else { 0.10 }));
        ui.canvas.stroke_round_rect(box_r, 5.0, if is_hot { 1.5 } else { 0.9 }, col.with_alpha(if is_hot { 0.95 } else { 0.42 }));
        // Pattern glyph inside each head: prev-token diagonal, sink column, or induction off-diagonal.
        let p = box_r.inset(5.0);
        match idx % 3 {
            0 => ui.canvas.line(p.x, p.y, p.right(), p.bottom(), 1.8, col),
            1 => ui.canvas.line(p.x + 3.0, p.y, p.x + 3.0, p.bottom(), 2.2, col),
            _ => {
                ui.canvas.line(p.x, p.y + p.h * 0.35, p.x + p.w * 0.65, p.bottom(), 1.6, col);
                ui.canvas.line(p.x + p.w * 0.35, p.y, p.right(), p.y + p.h * 0.65, 1.4, acc);
            }
        }
    }
}

fn anim_moe_routing(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Left tokens → center Router gate → Top-2 active experts out of 6.
    let tx = r.x + 24.0;
    let rx = r.x + r.w * 0.42;
    let ex = r.right() - 48.0;
    let cy = r.y + r.h * 0.5;
    let e1 = ((t * 1.1) as usize) % 6;
    let e2 = (e1 + 2) % 6;
    // Router diamond node.
    let rd = 16.0;
    let dpts = [(rx, cy - rd), (rx + rd, cy), (rx, cy + rd), (rx - rd, cy), (rx, cy - rd)];
    ui.canvas.fill_triangle([dpts[0], dpts[1], dpts[2]], acc.with_alpha(0.28));
    ui.canvas.fill_triangle([dpts[0], dpts[2], dpts[3]], acc.with_alpha(0.28));
    ui.canvas.polyline(&dpts, 1.6, acc);
    // Input tokens → router.
    for i in 0..3 {
        let ty = r.y + r.h * (0.24 + i as f32 * 0.26);
        ui.canvas.line(tx, ty, rx - rd, cy, 1.2, Color::WHITE.with_alpha(0.24));
        draw_glow_node(ui.canvas, tx, ty, 3.8, Color::hex(PAL[i]));
    }
    // Router → 6 experts (2 lit brightly with moving packet dots).
    let pkt = (t * 1.6).fract();
    for i in 0..6 {
        let ey = r.y + 12.0 + i as f32 * ((r.h - 24.0) / 5.0);
        let active = i == e1 || i == e2;
        let col = if active { Color::hex(0x34D399) } else { Color::WHITE.with_alpha(0.18) };
        draw_quad_bezier(ui.canvas, (rx + rd, cy), ((rx + ex) * 0.5, ey), (ex - 6.0, ey), if active { 2.0 } else { 0.9 }, col);
        if active {
            let px = rx + rd + (ex - 6.0 - rx - rd) * pkt;
            let py = cy + (ey - cy) * pkt;
            draw_glow_node(ui.canvas, px, py, 3.0, Color::WHITE);
        }
        let er = Rect::new(ex - 4.0, ey - 8.0, 44.0, 16.0);
        ui.canvas.fill_round_rect(er, 4.0, if active { Color::hex(0x34D399).with_alpha(0.32) } else { Color::WHITE.with_alpha(0.08) });
        ui.label_center(er, &format!("E{}", i + 1), 9.5, Font::Mono, if active { Color::WHITE } else { Color::WHITE.with_alpha(0.45) });
    }
}

/// A stack of blocks lies open; one is lifted out and the answer below bends.
pub(crate) fn anim_apart(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    let n = 9usize;
    let open = 0.5 - 0.5 * (t * 0.9).cos();
    let step = (r.w - 40.0) / n as f32;
    let (w, h) = (step * (0.86 - 0.34 * open), r.h * 0.5);
    let taken = ((t * 0.9 / std::f32::consts::TAU) as usize * 3 + 4) % n;
    let base = Color::hex(0x818CF8);
    for i in 0..n {
        let out = i == taken;
        let x = r.x + 20.0 + (i as f32 + 0.5) * step - w / 2.0;
        let slab = Rect::new(x, r.y + r.h * 0.16 - if out { open * r.h * 0.12 } else { 0.0 }, w, h);
        let c = if out { acc } else { base };
        ui.canvas.fill_round_rect(slab, 4.0, c.with_alpha(if out { 0.75 } else { 0.22 + 0.03 * i as f32 }));
        ui.canvas.stroke_round_rect(slab, 4.0, 1.2, c.with_alpha(0.9));
    }
    let line = |k: f32| -> Vec<(f32, f32)> {
        (0..=60)
            .map(|i| i as f32 / 60.0)
            .map(|u| (r.x + 20.0 + u * (r.w - 40.0), r.y + r.h * 0.84 - ((u * 9.0).sin() * 5.0 + k * ((u * 23.0).sin() * 6.0) * u)))
            .collect()
    };
    ui.canvas.polyline(&line(0.0), 1.4, Color::WHITE.with_alpha(0.28));
    ui.canvas.polyline(&line(open), 2.0, acc);
}

fn anim_patching(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Top track = Clean (emerald), Bottom track = Corrupted (rose), animated surgical patch swapping layer 2.
    let y_top = r.y + r.h * 0.28;
    let y_bot = r.y + r.h * 0.72;
    let n = 5usize;
    let x0 = r.x + 22.0;
    let step = (r.w - 44.0) / (n - 1) as f32;
    let patch_i = ((t * 0.7) as usize) % n;
    let clean = Color::hex(0x34D399);
    let corr = Color::hex(0xF43F5E);
    ui.canvas.line(x0, y_top, x0 + step * (n - 1) as f32, y_top, 2.0, clean.with_alpha(0.55));
    ui.canvas.line(x0, y_bot, x0 + step * (n - 1) as f32, y_bot, 2.0, corr.with_alpha(0.55));
    for i in 0..n {
        let x = x0 + i as f32 * step;
        draw_glow_node(ui.canvas, x, y_top, 5.0, clean);
        let bcol = if i >= patch_i { clean } else { corr };
        draw_glow_node(ui.canvas, x, y_bot, 5.0, bcol);
    }
    // Glowing vertical surgical patch transfer arrow at `patch_i`.
    let px = x0 + patch_i as f32 * step;
    let u = (t * 1.4).fract();
    ui.canvas.line(px, y_top + 8.0, px, y_bot - 8.0, 2.2, acc);
    draw_glow_node(ui.canvas, px, y_top + 8.0 + u * (y_bot - y_top - 16.0), 4.0, Color::WHITE);
}

fn anim_steering(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Steering vector dial pushing activation dot along concept axis + shifting output bars.
    let cx = r.x + r.w * 0.34;
    let cy = r.y + r.h * 0.52;
    let rad = (r.h * 0.36).clamp(24.0, 44.0);
    let steer = (t * 1.1).sin();
    ui.canvas.stroke_circle(cx, cy, rad, 1.2, Color::WHITE.with_alpha(0.16));
    ui.canvas.line(cx - rad, cy, cx + rad, cy, 1.2, Color::WHITE.with_alpha(0.22));
    let dx = steer * rad * 0.85;
    ui.canvas.line(cx, cy, cx + dx, cy - 8.0 * steer.abs(), 2.4, acc);
    draw_glow_node(ui.canvas, cx + dx, cy - 8.0 * steer.abs(), 5.0, Color::hex(0x39D9C6));
    // Live steered concept probabilities on the right.
    let rx = r.x + r.w * 0.62;
    let rw = (r.right() - rx - 8.0).max(40.0);
    let p_pos = (0.5 + steer * 0.42).clamp(0.08, 0.95);
    let p_neg = 1.0 - p_pos;
    for (i, (lbl, p, col)) in [("+Concept", p_pos, Color::hex(0x34D399)), ("Baseline", p_neg, Color::hex(0x818CF8))].iter().enumerate() {
        let y = r.y + r.h * (0.30 + i as f32 * 0.30);
        ui.label(Rect::new(rx, y, rw, 14.0), lbl, 9.5, Font::Bold, *col);
        ui.canvas.fill_round_rect(Rect::new(rx, y + 16.0, rw, 8.0), 4.0, Color::WHITE.with_alpha(0.10));
        ui.canvas.fill_round_rect(Rect::new(rx, y + 16.0, rw * *p, 8.0), 4.0, *col);
    }
}

fn anim_circuits(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Directed mechanistic DAG with luminous traveling pulses along edges.
    let nodes = [
        (0.10f32, 0.50f32, 0x38BDF8),
        (0.36, 0.24, 0x818CF8),
        (0.36, 0.76, 0x2DD4BF),
        (0.64, 0.34, 0xFBBF24),
        (0.64, 0.72, 0xF472B6),
        (0.90, 0.50, 0x34D399),
    ];
    let edges = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)];
    let pt = |i: usize| (r.x + nodes[i].0 * r.w, r.y + nodes[i].1 * r.h);
    for (ei, &(a, b)) in edges.iter().enumerate() {
        let p0 = pt(a);
        let p1 = pt(b);
        let mid = ((p0.0 + p1.0) * 0.5, (p0.1 + p1.1) * 0.5 - 8.0);
        draw_quad_bezier(ui.canvas, p0, mid, p1, 1.5, acc.with_alpha(0.45));
        let u = (t * 0.75 + ei as f32 * 0.19).fract();
        let v = 1.0 - u;
        let px = v * v * p0.0 + 2.0 * v * u * mid.0 + u * u * p1.0;
        let py = v * v * p0.1 + 2.0 * v * u * mid.1 + u * u * p1.1;
        ui.canvas.fill_circle(px, py, 2.6, Color::WHITE.with_alpha(0.9));
    }
    for (i, &(_, _, hex)) in nodes.iter().enumerate() {
        let (x, y) = pt(i);
        draw_glow_node(ui.canvas, x, y, 5.5, Color::hex(hex));
    }
}

fn anim_sae_features(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Sparse dictionary bar spectrum where only 4 monosemantic features spike brightly.
    let bars = 24usize;
    let gap = 3.0;
    let bw = ((r.w - gap * (bars - 1) as f32) / bars as f32).max(2.0);
    let base_y = r.bottom() - 10.0;
    let max_h = (r.h - 22.0).max(20.0);
    let hot_set = [3usize, 9, 15, 20];
    let shift = ((t * 0.6) as usize) % bars;
    for i in 0..bars {
        let is_hot = hot_set.iter().any(|&h| (h + shift) % bars == i);
        let frac = if is_hot {
            0.62 + 0.34 * (t * 2.5 + i as f32).sin().abs()
        } else {
            0.05 + 0.04 * (i as f32 * 1.7 + t).sin().abs()
        };
        let bh = (frac * max_h).max(3.0);
        let col = if is_hot { if i % 2 == 0 { acc } else { Color::hex(0x34D399) } } else { Color::WHITE.with_alpha(0.18) };
        let x = r.x + i as f32 * (bw + gap);
        ui.canvas.fill_round_rect(Rect::new(x, base_y - bh, bw, bh), 2.0, col);
        if is_hot {
            ui.canvas.fill_circle(x + bw * 0.5, base_y - bh - 4.0, 2.5, Color::WHITE);
        }
    }
}

fn anim_what_if(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Prompt root branching into 3 live counterfactual paths with shifting odds.
    let root = (r.x + 20.0, r.y + r.h * 0.5);
    let branches = [(0.22f32, 0x34D399, "T=0.2"), (0.50, 0x38BDF8, "T=0.7"), (0.78, 0xF472B6, "T=1.2")];
    let end_x = r.right() - 56.0;
    let u = (t * 0.9).fract();
    for (i, &(yf, hex, lbl)) in branches.iter().enumerate() {
        let col = Color::hex(hex);
        let end = (end_x, r.y + r.h * yf);
        let mid = ((root.0 + end.0) * 0.5, end.1);
        draw_quad_bezier(ui.canvas, root, mid, end, 2.0, col.with_alpha(0.75));
        let v = 1.0 - u;
        let px = v * v * root.0 + 2.0 * v * u * mid.0 + u * u * end.0;
        let py = v * v * root.1 + 2.0 * v * u * mid.1 + u * u * end.1;
        draw_glow_node(ui.canvas, px, py, 3.0, col);
        let pill = Rect::new(end_x + 4.0, end.1 - 10.0, 48.0, 20.0);
        ui.canvas.fill_round_rect(pill, 6.0, col.with_alpha(0.20));
        ui.label_center(pill, lbl, 9.5, Font::Mono, col);
        let _ = i;
    }
    draw_glow_node(ui.canvas, root.0, root.1, 6.5, acc);
}

fn anim_linear_probes(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 2-D activation scatter separated by a gently settling linear hyperplane + accuracy readout.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let tilt = 0.45 + 0.14 * (t * 1.1).sin();
    let dx = r.w * 0.40;
    let dy = dx * tilt;
    ui.canvas.line(cx - dx, cy + dy, cx + dx, cy - dy, 2.0, acc);
    for k in 0..8 {
        let kf = k as f32;
        let x1 = cx - r.w * (0.12 + 0.25 * ((kf * 1.9).sin() * 0.5 + 0.5));
        let y1 = cy - r.h * (0.10 + 0.28 * ((kf * 2.7).cos() * 0.5 + 0.5));
        draw_glow_node(ui.canvas, x1, y1, 3.2, Color::hex(0x34D399));
        let x2 = cx + r.w * (0.12 + 0.25 * ((kf * 2.3).sin() * 0.5 + 0.5));
        let y2 = cy + r.h * (0.08 + 0.28 * ((kf * 1.5).cos() * 0.5 + 0.5));
        draw_glow_node(ui.canvas, x2, y2, 3.2, Color::hex(0xF43F5E));
    }
    ui.label_right(Rect::new(r.x + r.w * 0.5 - 40.0, r.y + 2.0, 80.0, 16.0), "94.2% acc", 10.0, Font::Mono, Color::hex(0x34D399));
}

fn anim_chat_stream(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Streaming chat bubbles + animated cursor + token speed indicator.
    let b1 = Rect::new(r.right() - r.w * 0.54, r.y + 8.0, r.w * 0.52, 26.0);
    ui.canvas.fill_round_rect(b1, 9.0, acc.with_alpha(0.32));
    ui.canvas.stroke_round_rect(b1, 9.0, 1.0, acc.with_alpha(0.65));
    ui.label(Rect::new(b1.x + 10.0, b1.y, b1.w - 16.0, b1.h), &tr("Explain attention…"), 10.5, Font::Medium, Color::WHITE);

    let b2 = Rect::new(r.x + 4.0, r.y + 44.0, r.w * 0.78, (r.h - 52.0).max(48.0));
    ui.canvas.fill_round_rect(b2, 10.0, Color::WHITE.with_alpha(0.07));
    ui.canvas.stroke_round_rect(b2, 10.0, 1.0, Color::WHITE.with_alpha(0.14));
    let prog = (t * 0.40 + 0.62).fract();
    let lines = [0.85f32, 0.72, 0.48];
    for (i, &w_frac) in lines.iter().enumerate() {
        let lp = ((prog * 3.0) - i as f32).clamp(0.0, 1.0);
        if lp <= 0.01 {
            continue;
        }
        let lw = (b2.w - 24.0) * w_frac * lp;
        let ly = b2.y + 12.0 + i as f32 * 16.0;
        ui.canvas.fill_round_rect(Rect::new(b2.x + 12.0, ly, lw.max(6.0), 7.0), 3.5, Color::WHITE.with_alpha(0.55));
        if lp < 0.99 {
            ui.canvas.fill_round_rect(Rect::new(b2.x + 14.0 + lw, ly - 1.0, 2.0, 9.0), 1.0, acc);
        }
    }
}

fn anim_vision_patch(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 5×4 image patch grid with glowing attention spotlight sweeping across patches.
    let cols = 5usize;
    let rows = 4usize;
    let cell = ((r.h - 10.0) / rows as f32).min((r.w - 20.0) / cols as f32).clamp(14.0, 28.0);
    let gx0 = r.x + (r.w - cols as f32 * cell) * 0.5;
    let gy0 = r.y + (r.h - rows as f32 * cell) * 0.5;
    let fx = (t * 1.1).sin() * 1.6 + 2.0;
    let fy = (t * 0.85).cos() * 1.2 + 1.5;
    for rr in 0..rows {
        for cc in 0..cols {
            let d = (cc as f32 - fx).hypot(rr as f32 - fy);
            let glow = (1.0 - (d / 2.6).min(1.0)).powi(2);
            let pr = Rect::new(gx0 + cc as f32 * cell + 2.0, gy0 + rr as f32 * cell + 2.0, cell - 4.0, cell - 4.0);
            let col = if glow > 0.35 { acc } else { Color::hex(0x818CF8) };
            ui.canvas.fill_round_rect(pr, 4.0, col.with_alpha(0.14 + 0.72 * glow));
            ui.canvas.stroke_round_rect(pr, 4.0, 1.0, col.with_alpha(0.35 + 0.65 * glow));
        }
    }
}

fn anim_audio_wave(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Animated symmetric spectral audio equalizer bars.
    let bars = 26usize;
    let gap = 3.0;
    let bw = ((r.w - gap * (bars - 1) as f32) / bars as f32).max(2.0);
    let cy = r.y + r.h * 0.5;
    let max_h = r.h * 0.44;
    for i in 0..bars {
        let u = i as f32 / (bars - 1) as f32;
        let env = (u * std::f32::consts::PI).sin();
        let amp = ((u * 12.0 - t * 3.8).sin() * 0.5 + 0.5) * 0.7 + ((u * 23.0 + t * 5.2).cos() * 0.5 + 0.5) * 0.3;
        let hh = (env * amp * max_h).max(3.0);
        let col = if i % 3 == 0 { acc } else { Color::hex(0x38BDF8) };
        let x = r.x + i as f32 * (bw + gap);
        ui.canvas.fill_round_rect(Rect::new(x, cy - hh, bw, hh * 2.0), bw * 0.45, col.with_alpha(0.82));
    }
}

fn anim_graph_net(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Force-like graph with animated message passing between neighbors.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let rx = r.w * 0.36;
    let ry = r.h * 0.38;
    let mut pts = [(0.0f32, 0.0f32); 7];
    pts[0] = (cx, cy);
    for i in 1..7 {
        let a = (i - 1) as f32 / 6.0 * std::f32::consts::TAU + t * 0.22;
        let rad = 0.78 + 0.16 * (t * 1.4 + i as f32).sin();
        pts[i] = (cx + a.cos() * rx * rad, cy + a.sin() * ry * rad);
    }
    let edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 2), (3, 4), (5, 6)];
    let u = (t * 0.85).fract();
    for &(a, b) in &edges {
        ui.canvas.line(pts[a].0, pts[a].1, pts[b].0, pts[b].1, 1.3, acc.with_alpha(0.42));
        let px = pts[a].0 + (pts[b].0 - pts[a].0) * u;
        let py = pts[a].1 + (pts[b].1 - pts[a].1) * u;
        ui.canvas.fill_circle(px, py, 2.2, Color::WHITE.with_alpha(0.85));
    }
    for (i, &(x, y)) in pts.iter().enumerate() {
        draw_glow_node(ui.canvas, x, y, if i == 0 { 6.5 } else { 4.2 }, Color::hex(PAL[i % PAL.len()]));
    }
}

fn anim_forecast_fan(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Historical time-series line transitioning into a breathing probabilistic forecast cone.
    let split_x = r.x + r.w * 0.52;
    let mut hist = Vec::with_capacity(20);
    for i in 0..20 {
        let u = i as f32 / 19.0;
        let y = r.y + r.h * 0.56 - (u * 5.0 + t * 0.8).sin() * r.h * 0.18 - u * r.h * 0.12;
        hist.push((r.x + u * (split_x - r.x), y));
    }
    let last = *hist.last().unwrap_or(&(split_x, r.y + r.h * 0.5));
    ui.canvas.polyline(&hist, 2.2, Color::hex(0x38BDF8));
    // Forecast uncertainty fan.
    let spread = (r.h * 0.30) * (0.88 + 0.12 * (t * 1.8).sin());
    let end_x = r.right() - 6.0;
    let end_y = last.1 - r.h * 0.14;
    ui.canvas.fill_triangle([last, (end_x, end_y - spread), (end_x, end_y + spread)], acc.with_alpha(0.18));
    ui.canvas.fill_triangle([last, (end_x, end_y - spread * 0.5), (end_x, end_y + spread * 0.5)], acc.with_alpha(0.26));
    ui.canvas.line(last.0, last.1, end_x, end_y, 2.2, acc);
    draw_glow_node(ui.canvas, last.0, last.1, 4.0, Color::WHITE);
}

fn anim_tensors_health(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Animated bell-curve weight distribution + scanning health check line.
    let bars = 18usize;
    let gap = 3.0;
    let bw = ((r.w - gap * (bars - 1) as f32) / bars as f32).max(2.5);
    let base_y = r.bottom() - 10.0;
    let max_h = (r.h - 24.0).max(20.0);
    let scan_x = r.x + ((t * 0.55).fract()) * r.w;
    for i in 0..bars {
        let z = (i as f32 / (bars - 1) as f32 - 0.5) * 4.4;
        let bell = (-0.5 * z * z).exp();
        let bh = (bell * max_h * (0.9 + 0.1 * (t * 2.0 + i as f32).sin())).max(3.0);
        let x = r.x + i as f32 * (bw + gap);
        let near = (1.0 - ((x - scan_x).abs() / 28.0).min(1.0)).powi(2);
        let col = if near > 0.3 { Color::hex(0x34D399) } else { acc };
        ui.canvas.fill_round_rect(Rect::new(x, base_y - bh, bw, bh), 2.5, col.with_alpha(0.55 + 0.40 * near));
    }
    ui.canvas.line(scan_x, r.y + 6.0, scan_x, base_y, 1.5, Color::hex(0x34D399).with_alpha(0.85));
}

fn anim_recordings(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Live training loss + accuracy curves being recorded across a scrubbing playhead with frame ticks.
    let chart = Rect::new(r.x + 8.0, r.y + 6.0, (r.w - 16.0).max(40.0), (r.h - 32.0).max(36.0));
    let n = 36usize;
    let play_u = 0.16 + 0.82 * (t * 0.22 + 0.68).fract();
    let max_i = ((play_u * (n - 1) as f32).ceil() as usize).clamp(4, n);
    let mut loss_pts = Vec::with_capacity(max_i);
    let mut acc_pts = Vec::with_capacity(max_i);
    for i in 0..max_i {
        let u = i as f32 / (n - 1) as f32;
        let x = chart.x + u * chart.w;
        let loss_y = chart.y + chart.h * (0.14 + 0.72 * (1.0 - (-3.2 * u).exp()) + 0.04 * (u * 18.0).sin());
        let acc_y = chart.bottom() - chart.h * (0.12 + 0.76 * (1.0 - (-2.6 * u).exp()) + 0.03 * (u * 14.0).cos());
        loss_pts.push((x, loss_y.clamp(chart.y, chart.bottom())));
        acc_pts.push((x, acc_y.clamp(chart.y, chart.bottom())));
    }
    let play_x = chart.x + chart.w * play_u;
    ui.canvas.line(play_x, chart.y, play_x, chart.bottom(), 1.0, acc.with_alpha(0.35));
    ui.canvas.polyline(&loss_pts, 2.2, Color::hex(0xF59E0B));
    ui.canvas.polyline(&acc_pts, 2.2, Color::hex(0x34D399));
    if let Some(&(lx, ly)) = loss_pts.last() {
        draw_glow_node(ui.canvas, lx, ly, 3.6, Color::hex(0xF59E0B));
    }
    if let Some(&(ax, ay)) = acc_pts.last() {
        draw_glow_node(ui.canvas, ax, ay, 3.6, Color::hex(0x34D399));
    }
    // Timeline scrubber track at bottom.
    let ty = r.bottom() - 12.0;
    ui.canvas.fill_round_rect(Rect::new(chart.x, ty, chart.w, 4.0), 2.0, Color::WHITE.with_alpha(0.14));
    ui.canvas.fill_round_rect(Rect::new(chart.x, ty, chart.w * play_u, 4.0), 2.0, acc);
    draw_glow_node(ui.canvas, play_x, ty + 2.0, 4.2, Color::WHITE);
}

fn anim_headset_vr(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Sleek wireframe VR visor at bottom projecting a holographic rotating 3-D model tower above.
    let cx = r.x + r.w * 0.5;
    let vr_y = r.bottom() - 20.0;
    let vw = 62.0;
    let vh = 24.0;
    let visor = Rect::new(cx - vw * 0.5, vr_y - vh * 0.5, vw, vh);
    ui.canvas.fill_round_rect(visor, 9.0, acc.with_alpha(0.18));
    ui.canvas.stroke_round_rect(visor, 9.0, 1.8, acc);
    ui.canvas.fill_circle(cx - 14.0, vr_y, 5.0, acc.with_alpha(0.55));
    ui.canvas.fill_circle(cx + 14.0, vr_y, 5.0, acc.with_alpha(0.55));
    // Holographic projection beams rising from visor lenses.
    let top_cy = r.y + r.h * 0.36;
    ui.canvas.line(cx - 14.0, visor.y, cx - 54.0, top_cy, 1.1, acc.with_alpha(0.32));
    ui.canvas.line(cx + 14.0, visor.y, cx + 54.0, top_cy, 1.1, acc.with_alpha(0.32));
    // Floating rotating 3-D holographic diamond layers.
    let ang = t * 0.9;
    let rw = 40.0;
    let rh = 13.0;
    for i in 0..3 {
        let fy = top_cy + (1.0 - i as f32) * 16.0 + (t * 2.0 + i as f32).sin() * 2.5;
        let col = Color::hex(PAL[i]);
        let mut pts = [(0.0f32, 0.0f32); 5];
        for (k, slot) in pts.iter_mut().take(4).enumerate() {
            let a = ang + k as f32 * std::f32::consts::FRAC_PI_2;
            *slot = (cx + a.cos() * rw, fy + a.sin() * rh);
        }
        pts[4] = pts[0];
        ui.canvas.fill_triangle([pts[0], pts[1], pts[2]], col.with_alpha(0.20));
        ui.canvas.fill_triangle([pts[0], pts[2], pts[3]], col.with_alpha(0.20));
        ui.canvas.polyline(&pts, 1.4, col);
    }
}

fn anim_multi_models(ui: &mut Ui, r: Rect, t: f32, _acc: Color) {
    // 3 synchronized side-by-side model cards streaming tokens at different tok/s rates.
    let gap = 8.0;
    let cw = ((r.w - gap * 2.0) / 3.0).max(40.0);
    let specs = [
        ("A", "", 0x38BDF8, 1.0f32),
        ("B", "", 0x34D399, 1.45),
        ("C", "", 0x818CF8, 0.72),
    ];
    for (i, &(name, spd, hex, rate)) in specs.iter().enumerate() {
        let col = Color::hex(hex);
        let cr = Rect::new(r.x + i as f32 * (cw + gap), r.y + 4.0, cw, (r.h - 8.0).max(48.0));
        ui.canvas.fill_round_rect(cr, 8.0, col.with_alpha(0.10));
        ui.canvas.stroke_round_rect(cr, 8.0, 1.0, col.with_alpha(0.45));
        ui.label(Rect::new(cr.x + 8.0, cr.y + 6.0, cr.w - 16.0, 14.0), name, 10.0, Font::Bold, Color::WHITE);
        ui.label(Rect::new(cr.x + 8.0, cr.y + 21.0, cr.w - 16.0, 12.0), spd, 9.0, Font::Mono, col);
        let prog = 0.35 + 0.65 * (t * 0.38 * rate + 0.42 + i as f32 * 0.23).fract();
        for l in 0..4 {
            let ly = cr.y + 40.0 + l as f32 * 13.0;
            if ly + 6.0 > cr.bottom() - 8.0 {
                break;
            }
            let max_lw = (cr.w - 16.0).max(8.0);
            ui.canvas.fill_round_rect(Rect::new(cr.x + 8.0, ly, max_lw, 5.5), 2.5, Color::WHITE.with_alpha(0.08));
            let lp = (prog * 4.0 - l as f32).clamp(0.0, 1.0);
            let lw = max_lw * lp;
            if lw > 2.0 {
                ui.canvas.fill_round_rect(Rect::new(cr.x + 8.0, ly, lw, 5.5), 2.5, col.with_alpha(0.78));
            }
        }
    }
}

fn anim_agent_trace(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Live Agent DAG: Prompt → Planner → (Tool A + Tool B) → Verdict with moving packets.
    let nodes = [
        (0.12f32, 0.50f32, "Prompt", 0x38BDF8),
        (0.38, 0.50, "Agent", 0x818CF8),
        (0.66, 0.25, "Search", 0xFBBF24),
        (0.66, 0.75, "Code", 0x2DD4BF),
        (0.90, 0.50, "Reply", 0x34D399),
    ];
    let edges = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)];
    let pos = |i: usize| (r.x + nodes[i].0 * r.w, r.y + nodes[i].1 * r.h);
    for (ei, &(a, b)) in edges.iter().enumerate() {
        let p0 = pos(a);
        let p1 = pos(b);
        let mid = ((p0.0 + p1.0) * 0.5, p1.1);
        draw_quad_bezier(ui.canvas, p0, mid, p1, 1.6, acc.with_alpha(0.55));
        let u = (t * 0.8 + ei as f32 * 0.22).fract();
        let v = 1.0 - u;
        let px = v * v * p0.0 + 2.0 * v * u * mid.0 + u * u * p1.0;
        let py = v * v * p0.1 + 2.0 * v * u * mid.1 + u * u * p1.1;
        draw_glow_node(ui.canvas, px, py, 2.8, Color::WHITE);
    }
    for (i, &(_, _, lbl, hex)) in nodes.iter().enumerate() {
        let (x, y) = pos(i);
        let col = Color::hex(hex);
        let nr = Rect::new(x - 24.0, y - 12.0, 48.0, 24.0);
        ui.canvas.fill_round_rect(nr, 6.0, Color::hex(0x0F172A));
        ui.canvas.fill_round_rect(nr, 6.0, col.with_alpha(0.22));
        ui.canvas.stroke_round_rect(nr, 6.0, 1.2, col);
        ui.label_center(nr, lbl, 9.0, Font::Bold, Color::WHITE);
    }
}

fn anim_datasets_3d(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // 48 depth-sorted 3-D UMAP cluster points rotating smoothly + pulsing lasso ring.
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.52;
    let scale = r.w.min(r.h) * 0.44;
    let ang = t * 0.48;
    let (sa, ca) = ang.sin_cos();
    let centers = [(-0.55f32, -0.22f32, 0.28f32), (0.55, -0.18, -0.32), (0.04, 0.45, 0.22), (-0.18, 0.18, -0.52)];
    for ci in 0..4 {
        let col = Color::hex(PAL[ci]);
        let (ox, oy, oz) = centers[ci];
        for k in 0..12 {
            let kf = k as f32;
            let x = ox + (kf * 2.3 + ci as f32).sin() * 0.24;
            let y = oy + (kf * 1.7 + ci as f32 * 2.0).cos() * 0.20;
            let z = oz + (kf * 3.1 + ci as f32).sin() * 0.22;
            let rx = x * ca - z * sa;
            let rz = x * sa + z * ca;
            let p = 1.0 / (2.2 - rz * 0.55);
            let sx = cx + rx * scale * 2.0 * p;
            let sy = cy + y * scale * 1.7 * p;
            ui.canvas.fill_circle(sx, sy, (2.2 + (k % 3) as f32 * 0.7) * p * 1.4, col.with_alpha((0.45 + 0.5 * p).clamp(0.2, 0.95)));
        }
    }
    // Sweeping dashed lasso selection circle.
    let lx = cx + (t * 0.7).cos() * scale * 0.42;
    let ly = cy + (t * 0.7).sin() * scale * 0.24;
    ui.canvas.stroke_circle(lx, ly, 22.0 + 3.0 * (t * 2.5).sin(), 1.4, acc.with_alpha(0.75));
}

fn anim_data_prep(ui: &mut Ui, r: Rect, t: f32, acc: Color) {
    // Raw noisy rows on the left flowing through a glowing transform badge into clean histograms on the right.
    let lw = r.w * 0.36;
    let rw = r.w * 0.36;
    let rx = r.right() - rw - 4.0;
    let rows = 4usize;
    let rh = ((r.h - 18.0) / rows as f32).clamp(14.0, 22.0);
    let y0 = r.y + (r.h - rh * rows as f32) * 0.5;
    let active = ((t * 1.4) as usize) % rows;
    for i in 0..rows {
        let y = y0 + i as f32 * rh;
        let bad = i == 1;
        let lbox = Rect::new(r.x + 4.0, y + 2.0, lw, rh - 5.0);
        ui.canvas.fill_round_rect(lbox, 4.0, if bad { Color::hex(0xF43F5E).with_alpha(0.24) } else { Color::WHITE.with_alpha(0.09) });
        ui.label(Rect::new(lbox.x + 6.0, lbox.y, lbox.w - 10.0, lbox.h), if bad { "null · dup" } else { "row_ok" }, 9.0, Font::Mono, if bad { Color::hex(0xFDA4AF) } else { Color::WHITE.with_alpha(0.7) });
        let rbox = Rect::new(rx, y + 2.0, rw, rh - 5.0);
        ui.canvas.fill_round_rect(rbox, 4.0, acc.with_alpha(if i == active { 0.30 } else { 0.14 }));
        ui.label(Rect::new(rbox.x + 6.0, rbox.y, rbox.w - 10.0, rbox.h), "✓ clean", 9.0, Font::Mono, Color::hex(0x34D399));
    }
    // Glowing central transform arrow with moving packet.
    let mx = r.x + r.w * 0.5;
    let my = r.y + r.h * 0.5;
    let u = (t * 1.2).fract();
    ui.canvas.line(r.x + lw + 10.0, my, rx - 8.0, my, 1.8, acc.with_alpha(0.55));
    draw_glow_node(ui.canvas, r.x + lw + 10.0 + u * (rx - 8.0 - (r.x + lw + 10.0)), my, 3.6, Color::WHITE);
    ui.canvas.fill_circle(mx, my, 12.0, Color::hex(0x0F172A));
    ui.canvas.stroke_circle(mx, my, 12.0, 1.6, acc);
    ui.label_center(Rect::new(mx - 10.0, my - 8.0, 20.0, 16.0), "⚡", 10.5, Font::Bold, acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

    /// Every moving picture at two moments, on one sheet, to look at:
    /// `MODELDIVE_SHEETS=folder cargo test … page_pictures_sheet -- --ignored`.
    #[test]
    #[ignore]
    fn page_pictures_sheet() {
        let dir = std::env::var("MODELDIVE_SHEETS").expect("MODELDIVE_SHEETS=folder");
        // MODELDIVE_LANG picks the language.
        crate::lang::set("en");
        let mut kinds: Vec<ViewGuide> = Vec::new();
        for v in crate::views::all() {
            let g = guide_for(v.name());
            if !kinds.iter().any(|k| k.kind == g.kind) {
                kinds.push(g);
            }
        }
        let (w, h, cols) = (400usize, 240usize, 6usize);
        let mut canvas = Canvas::new(w * cols, h * (kinds.len() * 2).div_ceil(cols), 1.0);
        let (mut text, theme) = (Text::new(), Theme::light());
        let mut state = UiState { rtl: crate::lang::rtl(), ..Default::default() };
        for (i, g) in kinds.iter().enumerate() {
            for (k, time) in [2.0, 5.3].into_iter().enumerate() {
                let (n, input) = (i * 2 + k, Input { time, ..Default::default() });
                let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &input, theme: &theme, state: &mut state, blocked: None };
                let r = Rect::new((n % cols * w) as f32 + 4.0, (n / cols * h) as f32 + 4.0, w as f32 - 8.0, h as f32 - 8.0);
                draw_preview(&mut ui, r, g.kind, Color::hex(g.accent_hex));
            }
        }
        std::fs::write(format!("{dir}/pages.png"), modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h)).unwrap();
    }
}
