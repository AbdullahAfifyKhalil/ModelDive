//! The quantisation scene's numbers read from the file itself: one quantised weight tensor's
//! values, and the exact levels one of its blocks can hold — from the block's own scales for
//! llama.cpp formats (GGUF Q4_0 … Q8_K), from the group's scale and bias for MLX.

use modeldive_core::readers::quant;
use modeldive_core::Source;

use super::tutorial_data::{histogram, Hist};

/// At most this many weights are read for the histogram.
const SAMPLE: usize = 64 * 1024;

/// A histogram and real block levels for the first quantised tensor whose format we can read;
/// None when the file holds no such tensor.
pub fn file_hist(src: &dyn Source) -> Option<Hist> {
    gguf_hist(src).or_else(|| mlx_hist(src))
}

fn bits_of(type_id: u32) -> f64 {
    match type_id {
        2 | 3 | 12 => 4.0,
        6 | 7 | 13 => 5.0,
        8 | 9 | 15 => 8.0,
        10 => 2.0,
        11 => 3.0,
        14 => 6.0,
        _ => 4.0,
    }
}

fn gguf_hist(src: &dyn Source) -> Option<Hist> {
    // A weight matrix of the first block (an attention or MLP projection), else any.
    let mut names: Vec<&str> = src.tensors().iter().map(|t| t.name.as_str()).collect();
    names.sort_by_key(|n| (!n.contains("blk.0."), !n.ends_with(".weight")));
    for name in names {
        let Some((type_id, mapped)) = src.quantized(name) else { continue };
        let Some((per_block, block_bytes)) = quant::block_layout(type_id) else { continue };
        let raw = mapped.bytes();
        let Some(first) = raw.get(..block_bytes) else { continue };
        let Some((sub, levels)) = quant::first_grid(type_id, first) else { continue };
        let blocks = (SAMPLE / per_block).max(1).min(raw.len() / block_bytes);
        let mut values = Vec::with_capacity(blocks * per_block);
        quant::decode(type_id, &raw[..blocks * block_bytes], &mut values);
        let (lo, hi, bins) = histogram(&values, 64);
        let dtype = src.tensors().iter().find(|t| t.name == name).map(|t| t.dtype.clone()).unwrap_or_default();
        return Some(Hist { tensor: format!("{name} · {dtype}"), count: values.len(), lo, hi, bins, block: values[..sub.min(values.len())].to_vec(), levels, bits: bits_of(type_id) });
    }
    None
}

fn mlx_hist(src: &dyn Source) -> Option<Hist> {
    // A tensor at the model's main bit width (mixed-precision files keep some layers wider).
    let main = src.config().get("quantization").and_then(|q| q.get("bits")).and_then(modeldive_core::Json::as_i64);
    let mut grouped: Vec<(&modeldive_core::TensorInfo, (u32, usize, f32, f32))> = src.tensors().iter().filter_map(|t| Some((t, src.first_group(&t.name)?))).collect();
    grouped.sort_by_key(|(_, g)| main.is_none_or(|b| b != g.0 as i64));
    for (t, (bits, group, scale, bias)) in grouped {
        let cols = *t.shape.last()? as usize;
        let n = SAMPLE.min(t.shape.iter().product::<u64>() as usize).max(group.min(cols));
        let Ok(values) = src.read_range(&t.name, 0, n as u64) else { continue };
        let (lo, hi, bins) = histogram(&values, 64);
        let levels: Vec<f32> = (0..1u32 << bits).map(|q| q as f32 * scale + bias).collect();
        return Some(Hist { tensor: format!("{} · {}", t.name, t.dtype), count: values.len(), lo, hi, bins, block: values[..group.min(values.len())].to_vec(), levels, bits: bits as f64 });
    }
    None
}
