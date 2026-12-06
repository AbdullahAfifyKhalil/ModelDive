//! Loading Mamba (v1) and Mamba-2 mixers, with every size checked against the others so a
//! malformed file is refused instead of failing inside a matrix product. Layouts: transformers
//! (`backbone.layers.N.mixer.*`), the original state-spaces checkpoints (same names, d_model /
//! ssm_cfg config) and llama.cpp's GGUF Mamba (renamed to these names by `gguf.rs`; it stores
//! A = −exp(A_log) directly).

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::vector;
use crate::model::{linear, Mamba};
use crate::recur::Mamba2;

fn has(source: &dyn Source, name: &str) -> bool {
    source.info(name).is_ok()
}

pub fn load_v1(source: &dyn Source, mb: &str, conv_bias: bool) -> Result<Mamba> {
    let a = if has(source, &format!("{mb}.A_log")) {
        vector(source, &format!("{mb}.A_log"))?.iter().map(|v| -v.exp()).collect::<Vec<_>>()
    } else {
        vector(source, &format!("{mb}.A"))?
    };
    let a_name = if has(source, &format!("{mb}.A_log")) { format!("{mb}.A_log") } else { format!("{mb}.A") };
    let inner = source.info(&a_name)?.shape.first().copied().unwrap_or(0) as usize;
    if inner == 0 || a.len() % inner != 0 {
        bail!("{mb}: A does not have one row per inner channel.");
    }
    let state = a.len() / inner;
    let conv_w = format!("{mb}.conv1d.weight");
    let kernel = source.info(&conv_w)?.shape.last().copied().unwrap_or(4) as usize;
    let conv = vector(source, &conv_w)?;
    let in_proj = linear(source, &format!("{mb}.in_proj"))?;
    let x_proj = linear(source, &format!("{mb}.x_proj"))?;
    let dt_proj = linear(source, &format!("{mb}.dt_proj"))?;
    let out_proj = linear(source, &format!("{mb}.out_proj"))?;
    let d = vector(source, &format!("{mb}.D"))?;
    let dt_rank = dt_proj.cols;
    let conv_bias = if conv_bias { Some(vector(source, &format!("{mb}.conv1d.bias"))?) } else { None };
    if kernel == 0 || conv.len() != inner * kernel || in_proj.rows != 2 * inner || x_proj.cols != inner || x_proj.rows != dt_rank + 2 * state || dt_proj.rows != inner || out_proj.cols != inner || d.len() != inner || out_proj.rows != in_proj.cols || conv_bias.as_ref().is_some_and(|b| b.len() != inner) {
        bail!("{mb}: the Mamba projections do not fit together (inner {inner}, state {state}, kernel {kernel}).");
    }
    Ok(Mamba { in_proj, conv, conv_bias, kernel, x_proj, dt_rank, dt_proj, a, d, out_proj, inner, state })
}

pub fn load_v2(source: &dyn Source, mb: &str, config: &Json, eps: f32) -> Result<Mamba2> {
    let a: Vec<f32> = vector(source, &format!("{mb}.A_log"))?.iter().map(|v| -v.exp()).collect();
    let heads = a.len();
    let in_proj = linear(source, &format!("{mb}.in_proj"))?;
    let out_proj = linear(source, &format!("{mb}.out_proj"))?;
    let inner = out_proj.cols;
    let conv_w = format!("{mb}.conv1d.weight");
    let kernel = source.info(&conv_w)?.shape.last().copied().unwrap_or(4) as usize;
    let conv = vector(source, &conv_w)?;
    let conv_dim = conv.len().checked_div(kernel).unwrap_or(0);
    let ssm = config.get("ssm_cfg");
    let state = ["state_size", "d_state"].iter().find_map(|k| config.get(k).or_else(|| ssm.and_then(|s| s.get(k))).and_then(Json::as_i64)).unwrap_or(128) as usize;
    if heads == 0 || inner % heads != 0 || conv_dim <= inner || state == 0 || (conv_dim - inner) % (2 * state) != 0 {
        bail!("{mb}: the Mamba-2 sizes do not fit together (heads {heads}, inner {inner}, conv {conv_dim}, state {state}).");
    }
    let groups = (conv_dim - inner) / (2 * state);
    let cb = format!("{mb}.conv1d.bias");
    let conv_bias = if has(source, &cb) { Some(vector(source, &cb)?) } else { None };
    let dt_bias = vector(source, &format!("{mb}.dt_bias"))?;
    let d = vector(source, &format!("{mb}.D"))?;
    let norm = vector(source, &format!("{mb}.norm.weight"))?;
    if in_proj.rows != 2 * inner + 2 * groups * state + heads || out_proj.rows != in_proj.cols || dt_bias.len() != heads || d.len() != heads || norm.len() != inner || conv.len() != conv_dim * kernel || conv_bias.as_ref().is_some_and(|b| b.len() != conv_dim) || groups == 0 || !heads.is_multiple_of(groups) {
        bail!("{mb}: the Mamba-2 projections do not fit together.");
    }
    // transformers normalises the gated output over its whole width; mamba_ssm per group.
    let norm_groups = if ssm.is_some() { groups } else { 1 };
    let limit = config.get("time_step_limit").and_then(Json::as_array).map(|l| l.iter().map(|v| v.as_f64().unwrap_or(f64::INFINITY) as f32).collect::<Vec<_>>());
    let dt_limit = match limit.as_deref() {
        Some([lo, hi]) => (*lo, *hi),
        _ => (0.0, f32::INFINITY),
    };
    Ok(Mamba2 { in_proj, conv, conv_bias, kernel, dt_bias, a, d, norm, eps, out_proj, heads, head_dim: inner / heads, groups, state, norm_groups, dt_limit })
}
