//! Overview of a diffusion pipeline folder: one row per component (UNet, VAE, text encoders,
//! tokenizer, scheduler) with its parameters, size on disk, number type and key settings, and
//! an "Open in…" that shows that component's tensors.

use std::path::Path;

use modeldive_core::{Json, Source};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id2, Font, Ui};

use crate::lang::tr;
use crate::{util, Ctx};

/// One component row, worked out once per model.
#[derive(Clone, Debug, Default)]
pub struct Component {
    pub folder: String,
    pub class: String,
    pub params: f64,
    pub bytes: f64,
    pub dtype: String,
    pub settings: Vec<(String, String)>,
}

fn read(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

fn val(j: &Json, key: &str) -> Option<String> {
    j.get(key).map(|v| match v {
        Json::Str(s) => s.clone(),
        other => other.to_compact(),
    })
}

/// The settings worth showing for each kind of component.
fn keys_for(folder: &str) -> &'static [&'static str] {
    if folder.starts_with("transformer") {
        // SD3 / Flux diffusion transformers.
        &["num_layers", "num_single_layers", "num_attention_heads", "attention_head_dim", "joint_attention_dim", "qk_norm", "dual_attention_layers", "guidance_embeds", "patch_size", "axes_dims_rope", "in_channels"]
    } else if folder.starts_with("unet") {
        &["in_channels", "block_out_channels", "cross_attention_dim", "attention_head_dim", "sample_size", "layers_per_block"]
    } else if folder.starts_with("vae") {
        &["latent_channels", "scaling_factor", "block_out_channels", "sample_size"]
    } else if folder.starts_with("text_encoder") {
        &["hidden_size", "num_hidden_layers", "num_attention_heads", "max_position_embeddings", "projection_dim"]
    } else if folder.starts_with("tokenizer") {
        &["model_max_length", "tokenizer_class"]
    } else if folder.starts_with("scheduler") {
        &["prediction_type", "beta_schedule", "num_train_timesteps", "timestep_spacing", "steps_offset", "shift", "use_dynamic_shifting", "base_shift", "max_shift"]
    } else {
        &[]
    }
}

/// The components of a pipeline folder (`model_index.json` beside the weights), or empty.
pub fn components(source: &dyn Source) -> Vec<Component> {
    let root = source.folder();
    let index = read(&root.join("model_index.json"));
    let Some(entries) = index.as_object() else { return Vec::new() };
    let mut out = Vec::new();
    for (name, v) in entries {
        if name.starts_with('_') {
            continue;
        }
        let class = v.as_array().and_then(|a| a.get(1)).and_then(Json::as_str).unwrap_or("").to_string();
        if class.is_empty() {
            continue;
        }
        let dir = root.join(name);
        if !dir.is_dir() {
            continue;
        }
        let cfg = ["config.json", "scheduler_config.json", "tokenizer_config.json", "preprocessor_config.json"].iter().map(|f| read(&dir.join(f))).find(|j| !j.is_empty()).unwrap_or_default();
        let prefix = format!("{name}/");
        let mut params = 0f64;
        let mut bytes = 0f64;
        let mut types: Vec<(String, f64)> = Vec::new();
        for t in source.tensors().iter().filter(|t| t.name.starts_with(&prefix)) {
            let n = t.shape.iter().product::<u64>() as f64;
            params += n;
            bytes += t.nbytes as f64;
            match types.iter_mut().find(|(d, _)| *d == t.dtype) {
                Some(e) => e.1 += n,
                None => types.push((t.dtype.clone(), n)),
            }
        }
        types.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut settings: Vec<(String, String)> = keys_for(name).iter().filter_map(|k| val(&cfg, k).map(|v| (k.to_string(), v))).collect();
        // Settings that diffusers fills in when the config leaves them out.
        let defaults: &[(&str, &str, &str)] = &[("vae", "scaling_factor", "0.18215"), ("scheduler", "prediction_type", "epsilon")];
        let flow = cfg.get("_class_name").and_then(Json::as_str).is_some_and(|c| c.starts_with("FlowMatch"));
        for (pre, k, v) in defaults.iter().filter(|d| !(flow && d.1 == "prediction_type")) {
            if name.starts_with(pre) && !settings.iter().any(|(sk, _)| sk == k) {
                settings.insert(0, (k.to_string(), format!("{v} ({})", tr("default"))));
            }
        }
        if name.starts_with("tokenizer") {
            if let Ok(t) = std::fs::read_to_string(dir.join("vocab.json")) {
                if let Some(o) = Json::parse(&t).ok().as_ref().and_then(Json::as_object) {
                    settings.insert(0, ("vocab".into(), o.len().to_string()));
                }
            }
        }
        let disk: f64 = std::fs::read_dir(&dir).map(|rd| rd.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len() as f64).sum()).unwrap_or(0.0);
        out.push(Component { folder: name.clone(), class, params, bytes: if bytes > 0.0 { disk.max(bytes) } else { disk }, dtype: types.first().map(|t| t.0.clone()).unwrap_or_default(), settings });
    }
    out
}

/// The table; returns the height used.
pub fn draw(ui: &mut Ui, ctx: &mut Ctx, r: Rect, rows: &[Component]) -> f32 {
    if rows.is_empty() {
        return 0.0;
    }
    let row_h = 40.0;
    let h = 70.0 + rows.len() as f32 * row_h;
    let t = ui.theme.clone();
    let inner = ui.panel(Rect::new(r.x, r.y, r.w, h), &tr("Pipeline components"));
    let ow = crate::components::open_in_width(ui);
    let cols = [0.0, 0.22, 0.34, 0.46, 0.56];
    let heads = [tr("Component"), tr("Parameters"), tr("Size on disk"), tr("Number type"), tr("Key settings")];
    for (k, hd) in heads.iter().enumerate() {
        ui.label(Rect::new(inner.x + cols[k] * inner.w, inner.y, inner.w * 0.2, 16.0), hd, 11.0, Font::Medium, t.muted);
    }
    for (i, c) in rows.iter().enumerate() {
        let y = inner.y + 22.0 + i as f32 * row_h;
        let x = |k: usize| inner.x + cols[k] * inner.w;
        ui.label(Rect::new(x(0), y, inner.w * 0.21, 18.0), &c.folder, 12.5, Font::Medium, t.ink);
        ui.label(Rect::new(x(0), y + 17.0, inner.w * 0.21, 16.0), &c.class, 10.5, Font::Mono, t.muted);
        let p = if c.params > 0.0 { util::count(c.params) } else { "—".into() };
        ui.label(Rect::new(x(1), y, inner.w * 0.11, 18.0), &p, 12.5, Font::Regular, t.ink2);
        ui.label(Rect::new(x(2), y, inner.w * 0.11, 18.0), &util::bytes(c.bytes), 12.5, Font::Regular, t.ink2);
        ui.label(Rect::new(x(3), y, inner.w * 0.1, 18.0), if c.dtype.is_empty() { "—" } else { &c.dtype }, 12.5, Font::Mono, t.ink2);
        let s: Vec<String> = c.settings.iter().map(|(k, v)| format!("{k} {v}")).collect();
        let sw = inner.w * 0.44 - ow - 8.0;
        ui.label(Rect::new(x(4), y, sw, 18.0), &s.iter().take(3).cloned().collect::<Vec<_>>().join(" · "), 11.0, Font::Mono, t.ink2);
        ui.label(Rect::new(x(4), y + 17.0, sw, 16.0), &s.iter().skip(3).cloned().collect::<Vec<_>>().join(" · "), 11.0, Font::Mono, t.muted);
        if c.params > 0.0 {
            let choices = [(crate::lang::mark("Tensors"), crate::workspace::Target::new().action("filter", modeldive_core::obj! { "text" => Json::from(format!("{}/", c.folder)) }))];
            crate::components::open_in_menu(ui, ctx, Rect::new(inner.right() - ow, y, ow, 22.0), None, id2("pipe-open-in", i), &choices);
        }
    }
    h + 12.0
}
