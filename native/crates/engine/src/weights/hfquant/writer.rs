//! Quantized safetensors / AWQ / GPTQ / FP8 export pipeline.

use super::*;

// ---------------------------------------------------------------------------------------------
// Writing.

pub(super) struct Pick {
    name: String,
    shape: Vec<u64>,
    dtype: Dtype,
    quant: bool,
}

pub(super) fn plan_picks(source: &dyn Source, o: &HqOptions) -> Vec<Pick> {
    source
        .tensors()
        .iter()
        .filter(|t| t.readable)
        .map(|t| Pick { name: t.name.clone(), shape: t.shape.clone(), dtype: Dtype::like(&t.dtype), quant: quantisable(&t.name, &t.shape, o) })
        .collect()
}

/// What a run would do: which tensors are quantised, output size, bits per weight.
pub fn plan(src: &Path, o: &HqOptions) -> Result<Json> {
    o.check()?;
    let source = crate::gguf::open(src)?;
    let picks = plan_picks(source.as_ref(), o);
    let (mut qn, mut qbits, mut out) = (0u64, 0f64, 0u64);
    let mut rows = Vec::new();
    for p in &picks {
        let n: u64 = p.shape.iter().product();
        let bytes = if p.quant {
            let b = o.bits_per_weight(p.shape[0], p.shape[1]);
            qn += n;
            qbits += b * n as f64;
            (b * n as f64 / 8.0) as u64
        } else {
            n * p.dtype.size() as u64
        };
        out += bytes;
        let from = format!("{:?}", p.dtype).to_ascii_uppercase();
        let to = if p.quant { quant_label(o) } else { from.clone() };
        rows.push(obj! { "name" => p.name.as_str(), "shape" => Json::Array(p.shape.iter().map(|&d| Json::Int(d as i64)).collect()), "quantised" => p.quant, "from" => from, "to" => to, "why" => if p.quant { "preset" } else { "kept (not a matrix)" }, "bytes" => bytes as i64 });
    }
    // Rotation unties a tied head: the written folder gains lm_head.weight (kept in the model dtype).
    let tied = source.config().get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false) && !picks.iter().any(|p| p.name == "lm_head.weight");
    if o.rotate && tied {
        if let Some(e) = picks.iter().find(|p| p.name.ends_with("embed_tokens.weight")) {
            let n: u64 = e.shape.iter().product();
            let bytes = n * e.dtype.size() as u64;
            out += bytes;
            let from = format!("{:?}", e.dtype).to_ascii_uppercase();
            rows.push(obj! { "name" => "lm_head.weight", "shape" => Json::Array(e.shape.iter().map(|&d| Json::Int(d as i64)).collect()), "quantised" => false, "from" => from.clone(), "to" => from, "why" => "untied by the rotation (a copy of the rotated embeddings)", "bytes" => bytes as i64 });
        }
    }
    let calibrated = o.method.calibrated();
    Ok(obj! {
        "method" => o.method.name(),
        "format" => format_name(o),
        "tensors" => Json::Array(rows),
        "quantised" => picks.iter().filter(|p| p.quant).count() as i64,
        "out_bytes" => out as i64,
        "bits_per_weight" => if qn > 0 { qbits / qn as f64 } else { 0.0 },
        "calibration" => calibrated,
    })
}

/// Short type label for the plan ("GPTQ 4b g128", "FP8 E4M3 channel", "NF4"…).
pub fn quant_label(o: &HqOptions) -> String {
    let g = if o.group == 0 { "ch".to_string() } else { format!("g{}", o.group) };
    match o.method {
        Method::Gptq => format!("GPTQ {}b {g}{}", o.bits, if o.act_order { " act" } else { "" }),
        Method::Rtn => format!("RTN {}b {g}", o.bits),
        Method::Awq => format!("AWQ 4b {g}"),
        Method::Fp8 => format!("FP8 {} {}", if o.e5m2 { "E5M2" } else { "E4M3" }, match o.fp8_scheme { Fp8Scheme::Tensor => "tensor", Fp8Scheme::Channel => "channel", Fp8Scheme::Block => "block" }),
        Method::Nf4 => "NF4".into(),
        Method::Fp4 => "FP4".into(),
        Method::Int8 => "INT8".into(),
        Method::Hqq => format!("HQQ {}b {g}", o.bits),
        Method::SmoothQuant => format!("W8A8 SQ α{}", o.alpha),
        Method::PackQuantized => format!("W{}A16 {g}", o.bits),
        Method::Exl2 => format!("EXL2 {:.2} bpw", o.bpw),
        Method::Quip => "QuIP# E8P 2b".into(),
    }
}

pub fn format_name(o: &HqOptions) -> &'static str {
    match o.method {
        Method::Gptq | Method::Rtn => "gptq",
        Method::Awq => "awq",
        Method::Fp8 if o.hf_fp8 => "fp8",
        Method::Fp8 | Method::SmoothQuant | Method::PackQuantized => "compressed-tensors",
        Method::Nf4 | Method::Fp4 | Method::Int8 => "bitsandbytes",
        Method::Hqq => "hqq",
        Method::Exl2 => "exl2",
        Method::Quip => "quip#",
    }
}

pub(super) fn dtype_name(d: Dtype) -> &'static str {
    match d {
        Dtype::BF16 => "bfloat16",
        Dtype::F16 => "float16",
        Dtype::F32 => "float32",
    }
}

pub(super) fn quant_config(o: &HqOptions, d: Dtype, kept: &[String]) -> Json {
    let not_converted = Json::Array(kept.iter().map(|k| Json::Str(k.clone())).collect());
    match o.method {
        Method::Gptq | Method::Rtn => obj! {
            "quant_method" => "gptq",
            "bits" => o.bits as i64,
            "group_size" => if o.group == 0 { -1 } else { o.group as i64 },
            "desc_act" => o.act_order,
            "sym" => o.sym,
            "damp_percent" => o.damp,
            "true_sequential" => o.true_sequential,
            "static_groups" => false,
            "lm_head" => false,
            "modules_to_not_convert" => not_converted,
            "checkpoint_format" => "gptq",
            "format" => "gptq",
            "pack_dtype" => "int32",
            "meta" => obj! { "quantizer" => Json::Array(vec![Json::Str(format!("modeldive:{}", o.method.name()))]) },
        },
        Method::Awq => obj! {
            "quant_method" => "awq",
            "bits" => 4,
            "group_size" => o.group as i64,
            "zero_point" => true,
            "version" => "gemm",
            "modules_to_not_convert" => not_converted,
        },
        Method::Fp8 if o.hf_fp8 => obj! {
            "quant_method" => "fp8",
            "activation_scheme" => "dynamic",
            "weight_block_size" => Json::Array(vec![Json::Int(128), Json::Int(128)]),
            "modules_to_not_convert" => not_converted,
        },
        Method::Fp8 => {
            let (strategy, block) = match o.fp8_scheme {
                Fp8Scheme::Tensor => ("tensor", Json::Null),
                Fp8Scheme::Channel => ("channel", Json::Null),
                Fp8Scheme::Block => ("block", Json::Array(vec![Json::Int(128), Json::Int(128)])),
            };
            let act = if o.fp8_scheme == Fp8Scheme::Block {
                obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => "group", "group_size" => 128, "dynamic" => true, "observer" => Json::Null }
            } else {
                obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => "token", "dynamic" => true, "observer" => Json::Null }
            };
            let mut weights = obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => strategy, "dynamic" => false, "group_size" => Json::Null, "block_structure" => block, "observer" => "minmax", "actorder" => Json::Null };
            if o.e5m2 {
                weights.insert("modeldive_fp8_format", "e5m2");
            }
            obj! {
                "quant_method" => "compressed-tensors",
                "format" => "float-quantized",
                "quantization_status" => "compressed",
                "config_groups" => obj! { "group_0" => obj! { "targets" => Json::Array(vec![Json::Str("Linear".into())]), "weights" => weights, "input_activations" => if o.e5m2 { Json::Null } else { act }, "output_activations" => Json::Null } },
                "ignore" => not_converted,
                "kv_cache_scheme" => Json::Null,
                "global_compression_ratio" => Json::Null,
            }
        }
        Method::Nf4 | Method::Fp4 => obj! {
            "quant_method" => "bitsandbytes",
            "_load_in_4bit" => true,
            "_load_in_8bit" => false,
            "load_in_4bit" => true,
            "load_in_8bit" => false,
            "bnb_4bit_quant_type" => if o.method == Method::Fp4 { "fp4" } else { "nf4" },
            "bnb_4bit_use_double_quant" => o.double_quant,
            "bnb_4bit_compute_dtype" => dtype_name(d),
            "bnb_4bit_quant_storage" => "uint8",
            "llm_int8_threshold" => 6.0,
            "llm_int8_skip_modules" => not_converted,
            "llm_int8_enable_fp32_cpu_offload" => false,
            "llm_int8_has_fp16_weight" => false,
        },
        Method::Int8 => obj! {
            "quant_method" => "bitsandbytes",
            "_load_in_4bit" => false,
            "_load_in_8bit" => true,
            "load_in_4bit" => false,
            "load_in_8bit" => true,
            "llm_int8_threshold" => 6.0,
            "llm_int8_skip_modules" => not_converted,
            "llm_int8_enable_fp32_cpu_offload" => false,
            "llm_int8_has_fp16_weight" => false,
        },
        Method::PackQuantized => obj! {
            "quant_method" => "compressed-tensors",
            "format" => "pack-quantized",
            "quantization_status" => "compressed",
            "config_groups" => obj! { "group_0" => obj! {
                "targets" => Json::Array(vec![Json::Str("Linear".into())]),
                "weights" => obj! { "num_bits" => o.bits as i64, "type" => "int", "symmetric" => true, "strategy" => if o.group == 0 { "channel" } else { "group" }, "dynamic" => false, "group_size" => if o.group == 0 { Json::Null } else { Json::Int(o.group as i64) }, "block_structure" => Json::Null, "observer" => "minmax", "actorder" => Json::Null },
                "input_activations" => Json::Null,
                "output_activations" => Json::Null,
            } },
            "ignore" => not_converted,
            "kv_cache_scheme" => Json::Null,
            "global_compression_ratio" => Json::Null,
        },
        Method::SmoothQuant => obj! {
            "quant_method" => "compressed-tensors",
            "format" => "int-quantized",
            "quantization_status" => "compressed",
            "config_groups" => obj! { "group_0" => obj! {
                "targets" => Json::Array(vec![Json::Str("Linear".into())]),
                "weights" => obj! { "num_bits" => 8, "type" => "int", "symmetric" => true, "strategy" => "channel", "dynamic" => false, "group_size" => Json::Null, "block_structure" => Json::Null, "observer" => "minmax", "actorder" => Json::Null },
                "input_activations" => obj! { "num_bits" => 8, "type" => "int", "symmetric" => true, "strategy" => "token", "dynamic" => true, "observer" => Json::Null },
                "output_activations" => Json::Null,
            } },
            "ignore" => not_converted,
            "kv_cache_scheme" => Json::Null,
            "global_compression_ratio" => Json::Null,
            "modeldive_smoothing_strength" => o.alpha,
        },
        Method::Exl2 => obj! {
            "quant_method" => "exl2",
            "version" => "0.3.2",
            "bits" => o.bpw,
            "head_bits" => 16,
            "calibration" => obj! { "rows" => o.chunks as i64, "length" => o.chunk as i64, "dataset" => if o.text.is_some() { "text_file" } else { "(built-in)" } },
            "modeldive" => obj! { "measurement" => "Hessian-weighted output error per module (not exllamav2's module forward)", "head" => "kept in the model dtype" },
        },
        Method::Quip => obj! {
            "quant_method" => "quip#",
            "codebook" => "E8P12",
            "codebook_version" => 1,
            "codesz" => 8,
            "packsz" => 4,
            "pack_out" => false,
            "idx_dtype" => "torch.int64",
            "lora_rank" => 0,
            "rescale_WH" => false,
            "resid_scale_override" => -1,
            "fused" => false,
            "modeldive" => obj! { "quip_tune_iters" => o.tune_iters as i64, "sigma_reg" => o.sigma_reg, "finetune" => false, "seed" => o.seed as i64 },
        },
        Method::Hqq => obj! {
            "quant_method" => "hqq",
            "quant_config" => obj! {
                "weight_quant_params" => hqq_params(o),
                "scale_quant_params" => Json::Null,
                "zero_quant_params" => Json::Null,
                "offload_meta" => false,
            },
            "skip_modules" => not_converted,
        },
    }
}

/// hqq's `BaseQuantizeConfig(nbits, group_size, axis=1)` weight parameters.
pub(super) fn hqq_params(o: &HqOptions) -> Json {
    obj! { "nbits" => o.bits as i64, "channel_wise" => true, "group_size" => o.group as i64, "optimize" => true, "round_zero" => o.bits == 4, "axis" => 1, "view_as_float" => false }
}

/// One output tensor: declaration and bytes.
pub(super) type Out = Vec<(Decl, Vec<u8>)>;

pub(super) fn raw(name: &str, shape: &[u64], dtype: &str, data: Vec<u8>) -> (Decl, Vec<u8>) {
    (Decl { name: name.into(), shape: shape.to_vec(), dtype: dtype.into(), bytes: data.len() as u64 }, data)
}

pub(super) fn floats(name: &str, shape: &[u64], d: Dtype, x: &[f32]) -> (Decl, Vec<u8>) {
    let mut b = Vec::with_capacity(x.len() * d.size());
    d.encode(x, &mut b);
    raw(name, shape, d.code(), b)
}

pub(super) const BNB_STATE_PAD: usize = 256;

pub(super) fn decl_only(name: &str, shape: &[u64], dtype: &str, elem_bytes: u64) -> Decl {
    Decl { name: name.into(), shape: shape.to_vec(), dtype: dtype.into(), bytes: shape.iter().product::<u64>() * elem_bytes }
}

/// Deterministic Pass-1 safetensors declarations for one quantised matrix (exact byte sizes
/// computed without loading weights or running quantisation).
pub(super) fn plan_decls_for_matrix(name: &str, rows: usize, cols: usize, d: Dtype, o: &HqOptions) -> Vec<Decl> {
    let p = name.trim_end_matches(".weight");
    let (r, c) = (rows as u64, cols as u64);
    let ds = d.size() as u64;
    let dc = d.code();
    match o.method {
        Method::Gptq | Method::Rtn => {
            let g = cols.checked_div(o.group).unwrap_or(1) as u64;
            let b = o.bits as u64;
            vec![
                decl_only(&format!("{p}.qweight"), &[c * b / 32, r], "I32", 4),
                decl_only(&format!("{p}.qzeros"), &[g, r * b / 32], "I32", 4),
                decl_only(&format!("{p}.scales"), &[g, r], "F16", 2),
                decl_only(&format!("{p}.g_idx"), &[c], "I32", 4),
            ]
        }
        Method::Awq => {
            let g = (cols / o.group) as u64;
            vec![
                decl_only(&format!("{p}.qweight"), &[c, r / 8], "I32", 4),
                decl_only(&format!("{p}.qzeros"), &[g, r / 8], "I32", 4),
                decl_only(&format!("{p}.scales"), &[g, r], "F16", 2),
            ]
        }
        Method::Fp8 => {
            let sd = if o.hf_fp8 { Dtype::F32 } else { d };
            let scale_name = if o.hf_fp8 { format!("{p}.weight_scale_inv") } else { format!("{p}.weight_scale") };
            let scale_shape: Vec<u64> = match o.fp8_scheme {
                Fp8Scheme::Tensor => vec![],
                Fp8Scheme::Channel => vec![r, 1],
                Fp8Scheme::Block => vec![r.div_ceil(128), c.div_ceil(128)],
            };
            vec![
                decl_only(name, &[r, c], if o.e5m2 { "F8_E5M2" } else { "F8_E4M3" }, 1),
                decl_only(&scale_name, &scale_shape, sd.code(), sd.size() as u64),
            ]
        }
        Method::Nf4 | Method::Fp4 => {
            let kind = if o.method == Method::Fp4 { "fp4" } else { "nf4" };
            let numel = r * c;
            let packed_len = numel.div_ceil(2);
            let absmax_len = numel.div_ceil(o.bnb_block.max(1) as u64);
            let mut out = vec![decl_only(name, &[packed_len, 1], "U8", 1)];
            if o.double_quant {
                let nested_len = absmax_len.div_ceil(256);
                out.push(decl_only(&format!("{name}.absmax"), &[absmax_len], "U8", 1));
                out.push(decl_only(&format!("{name}.quant_map"), &[16], "F32", 4));
                out.push(decl_only(&format!("{name}.nested_absmax"), &[nested_len], "F32", 4));
                out.push(decl_only(&format!("{name}.nested_quant_map"), &[256], "F32", 4));
            } else {
                out.push(decl_only(&format!("{name}.absmax"), &[absmax_len], "F32", 4));
                out.push(decl_only(&format!("{name}.quant_map"), &[16], "F32", 4));
            }
            out.push(decl_only(&format!("{name}.quant_state.bitsandbytes__{kind}"), &[BNB_STATE_PAD as u64], "U8", 1));
            out
        }
        Method::Int8 => vec![
            decl_only(name, &[r, c], "I8", 1),
            decl_only(&format!("{p}.SCB"), &[r], "F32", 4),
        ],
        Method::PackQuantized => {
            let g = if o.group == 0 { cols } else { o.group };
            let per = (32 / o.bits) as u64;
            vec![
                decl_only(&format!("{p}.weight_packed"), &[r, c / per], "I32", 4),
                decl_only(&format!("{p}.weight_scale"), &[r, (cols / g) as u64], dc, ds),
                decl_only(&format!("{p}.weight_shape"), &[2], "I64", 8),
            ]
        }
        Method::SmoothQuant => vec![
            decl_only(name, &[r, c], "I8", 1),
            decl_only(&format!("{p}.weight_scale"), &[r, 1], dc, ds),
        ],
        Method::Exl2 => {
            let qp = o.exl2_plan.get(name).cloned().unwrap_or_else(|| {
                let (slot, mlp) = crate::weights::exl2::module_of(name).map(|m| (m.1, m.2)).unwrap_or((0, false));
                crate::weights::exl2::fixed_option(o.bpw, cols, rows, slot, mlp)
            });
            let bg = qp.groups(cols);
            let mut g_count = 0u64;
            let mut out_row = 0u64;
            let mut b = 0usize;
            for (bi, &bits) in qp.bits.iter().enumerate() {
                for _ in 0..bg[bi] {
                    let a = b;
                    b = (a + qp.group[bi]).min(cols);
                    if a >= b {
                        break;
                    }
                    g_count += 1;
                    out_row += ((b - a) * bits as usize).div_ceil(32) as u64;
                }
            }
            vec![
                decl_only(&format!("{p}.q_invperm"), &[c], "I32", 4),
                decl_only(&format!("{p}.q_scale_max"), &[g_count], "F16", 2),
                decl_only(&format!("{p}.q_groups"), &[2 * g_count], "I16", 2),
                decl_only(&format!("{p}.q_scale"), &[g_count, r / 8], "I32", 4),
                decl_only(&format!("{p}.q_weight"), &[out_row, r], "I32", 4),
            ]
        }
        Method::Quip => vec![
            decl_only(&format!("{p}.Qidxs"), &[r, c / 32], "I64", 8),
            decl_only(&format!("{p}.codebook_id"), &[], "I64", 8),
            decl_only(&format!("{p}.SU"), &[c], "F16", 2),
            decl_only(&format!("{p}.SV"), &[r], "F16", 2),
            decl_only(&format!("{p}.Wscale"), &[], "F32", 4),
        ],
        Method::Hqq => {
            let n_groups = (rows * cols) / o.group;
            let (prow, pdt, pdt_sz) = if o.bits == 3 {
                (n_groups.div_ceil(10), "I32", 4u64)
            } else {
                let parts = (8 / o.bits) as usize;
                (if parts <= 1 { n_groups } else { n_groups / parts }, "U8", 1u64)
            };
            let n = n_groups as u64;
            let compute = format!("torch.{}", dtype_name(d));
            let pack_s = hqq_packing(o.bits);
            let unpack_s = if o.bits == 3 { "torch.int32" } else { "torch.uint8" };
            vec![
                decl_only(&format!("{p}.W_q"), &[prow as u64, o.group as u64], pdt, pdt_sz),
                decl_only(&format!("{p}.nbits"), &[], "I32", 4),
                decl_only(&format!("{p}.group_size"), &[], "I32", 4),
                decl_only(&format!("{p}.shape"), &[2], "I64", 8),
                decl_only(&format!("{p}.scale"), &[n, 1], dc, ds),
                decl_only(&format!("{p}.zero"), &[n, 1], dc, ds),
                decl_only(&format!("{p}.axis"), &[], "I32", 4),
                decl_only(&format!("{p}.packing"), &[pack_s.len() as u64], "U8", 1),
                decl_only(&format!("{p}.unpack_view_dtype"), &[unpack_s.len() as u64], "U8", 1),
                decl_only(&format!("{p}.view_as_float"), &[], "U8", 1),
                decl_only(&format!("{p}.quant_scale"), &[], "U8", 1),
                decl_only(&format!("{p}.quant_zero"), &[], "U8", 1),
                decl_only(&format!("{p}.compute_dtype"), &[compute.len() as u64], "U8", 1),
                decl_only(&format!("{p}.offload_meta"), &[], "U8", 1),
                decl_only(&format!("{p}.encoded_state_dict"), &[], "U8", 1),
                decl_only(&format!("{p}.stores_quant_config"), &[], "U8", 1),
                decl_only(&format!("{p}.channel_wise"), &[], "U8", 1),
                decl_only(&format!("{p}.optimize"), &[], "U8", 1),
                decl_only(&format!("{p}.round_zero"), &[], "U8", 1),
            ]
        }
    }
}

/// Quantise one matrix into its stored tensors; returns them and the dequantised error stats.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_matrix(name: &str, w: &[f32], rows: usize, cols: usize, d: Dtype, o: &HqOptions, h: Option<&[f32]>, exl2_prep: Option<&crate::weights::exl2::Prepared>) -> Result<Out> {
    let p = name.trim_end_matches(".weight");
    let (r, c) = (rows as u64, cols as u64);
    Ok(match o.method {
        Method::Gptq | Method::Rtn => {
            let q = gptq(w, rows, cols, if o.method == Method::Gptq { h } else { None }, o.bits, o.group, o.sym, o.act_order, o.damp)?;
            let (qw, qz, sc, gi) = pack_gptq(&q, o.bits);
            let b = o.bits as u64;
            vec![
                raw(&format!("{p}.qweight"), &[c * b / 32, r], "I32", qw),
                raw(&format!("{p}.qzeros"), &[q.groups as u64, r * b / 32], "I32", qz),
                raw(&format!("{p}.scales"), &[q.groups as u64, r], "F16", sc),
                raw(&format!("{p}.g_idx"), &[c], "I32", gi),
            ]
        }
        Method::Awq => {
            let q = awq_codes(w, rows, cols, o.group);
            let (qw, qz, sc) = pack_awq(&q);
            vec![
                raw(&format!("{p}.qweight"), &[c, r / 8], "I32", qw),
                raw(&format!("{p}.qzeros"), &[q.groups as u64, r / 8], "I32", qz),
                raw(&format!("{p}.scales"), &[q.groups as u64, r], "F16", sc),
            ]
        }
        Method::Fp8 => {
            let sd = if o.hf_fp8 { Dtype::F32 } else { d };
            let f = fp8(w, rows, cols, o.fp8_scheme, o.e5m2, sd);
            let scale_name = if o.hf_fp8 { format!("{p}.weight_scale_inv") } else { format!("{p}.weight_scale") };
            vec![raw(name, &[r, c], if o.e5m2 { "F8_E5M2" } else { "F8_E4M3" }, f.data), floats(&scale_name, &f.scale_shape, sd, &f.scales)]
        }
        Method::Nf4 | Method::Fp4 => {
            use modeldive_core::readers::hfquant::{FP4, NF4};
            let fp4 = o.method == Method::Fp4;
            let (packed, absmax) = bnb4(w, o.bnb_block, fp4);
            let kind = if fp4 { "fp4" } else { "nf4" };
            let mut state = obj! { "quant_type" => kind, "blocksize" => o.bnb_block as i64, "dtype" => dtype_name(d), "shape" => Json::Array(vec![Json::Int(r as i64), Json::Int(c as i64)]) };
            let mut out = vec![raw(name, &[packed.len() as u64, 1], "U8", packed)];
            if o.double_quant {
                let (codes, nested, offset) = bnb_double(&absmax);
                state.insert("nested_blocksize", 256);
                state.insert("nested_dtype", "float32");
                state.insert("nested_offset", offset as f64);
                let map: Vec<f32> = modeldive_core::readers::hfquant::DYNAMIC_MAP.iter().map(|b| f32::from_bits(*b)).collect();
                out.push(raw(&format!("{name}.absmax"), &[codes.len() as u64], "U8", codes));
                out.push(floats(&format!("{name}.quant_map"), &[16], Dtype::F32, if fp4 { &FP4 } else { &NF4 }));
                out.push(floats(&format!("{name}.nested_absmax"), &[nested.len() as u64], Dtype::F32, &nested));
                out.push(floats(&format!("{name}.nested_quant_map"), &[256], Dtype::F32, &map));
            } else {
                out.push(floats(&format!("{name}.absmax"), &[absmax.len() as u64], Dtype::F32, &absmax));
                out.push(floats(&format!("{name}.quant_map"), &[16], Dtype::F32, if fp4 { &FP4 } else { &NF4 }));
            }
            let mut js = state.to_compact().into_bytes();
            if js.len() < BNB_STATE_PAD {
                js.resize(BNB_STATE_PAD, b' ');
            }
            out.push(raw(&format!("{name}.quant_state.bitsandbytes__{kind}"), &[js.len() as u64], "U8", js));
            out
        }
        Method::Int8 => {
            let (q, scb) = int8_rows(w, rows, cols);
            vec![raw(name, &[r, c], "I8", q), floats(&format!("{p}.SCB"), &[r], Dtype::F32, &scb)]
        }
        Method::PackQuantized => {
            let g = if o.group == 0 { cols } else { o.group };
            let (q, scale) = int_sym(w, g, o.bits, d);
            let per = 32 / o.bits as usize;
            let off = 1i32 << (o.bits - 1);
            let mut packed = Vec::with_capacity(rows * cols / per * 4);
            for row in q.chunks_exact(cols) {
                for wds in row.chunks_exact(per) {
                    let word = wds.iter().enumerate().fold(0u32, |a, (k, &v)| a | (((v as i8 as i32 + off) as u32) << (k as u32 * o.bits)));
                    packed.extend(word.to_le_bytes());
                }
            }
            let shape: Vec<u8> = [r as i64, c as i64].iter().flat_map(|v| v.to_le_bytes()).collect();
            vec![
                raw(&format!("{p}.weight_packed"), &[r, c / per as u64], "I32", packed),
                floats(&format!("{p}.weight_scale"), &[r, (cols / g) as u64], d, &scale),
                raw(&format!("{p}.weight_shape"), &[2], "I64", shape),
            ]
        }
        Method::SmoothQuant => {
            let (q, scale) = int8_channel(w, cols, d);
            vec![raw(name, &[r, c], "I8", q), floats(&format!("{p}.weight_scale"), &[r, 1], d, &scale)]
        }
        Method::Exl2 => {
            let qp = o.exl2_plan.get(name).cloned().unwrap_or_else(|| {
                let (slot, mlp) = crate::weights::exl2::module_of(name).map(|m| (m.1, m.2)).unwrap_or((0, false));
                crate::weights::exl2::fixed_option(o.bpw, cols, rows, slot, mlp)
            });
            let owned;
            let prep = match exl2_prep {
                Some(pr) => pr,
                None => {
                    owned = crate::weights::exl2::prepare(w, rows, cols, h)?;
                    &owned
                }
            };
            let m = crate::weights::exl2::quantize(prep, &qp);
            crate::weights::exl2::pack(prep, &m)?.into_iter().map(|(k, shape, dt, b)| raw(&format!("{p}.{k}"), &shape, dt, b)).collect()
        }
        Method::Quip => {
            let seed = name.bytes().fold(o.seed ^ 0xC0DE, |a, b| a.wrapping_mul(0x100000001B3).wrapping_add(b as u64));
            let su = crate::weights::quip::signs(cols, seed);
            let sv = crate::weights::quip::signs(rows, seed ^ 0xABCD);
            let q = crate::weights::quip::quantize(w, rows, cols, h, &su, &sv, o.tune_iters, o.sigma_reg as f32)?;
            let packed = modeldive_core::quip::pack_idxs(&q.idx, rows, cols / 8);
            let f16v = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|&v| f16_bits(v).to_le_bytes()).collect() };
            vec![
                raw(&format!("{p}.Qidxs"), &[r, c / 32], "I64", packed.iter().flat_map(|v| v.to_le_bytes()).collect()),
                raw(&format!("{p}.codebook_id"), &[], "I64", 7i64.to_le_bytes().to_vec()),
                raw(&format!("{p}.SU"), &[c], "F16", f16v(&q.su)),
                raw(&format!("{p}.SV"), &[r], "F16", f16v(&q.sv)),
                raw(&format!("{p}.Wscale"), &[], "F32", 1f32.to_le_bytes().to_vec()),
            ]
        }
        Method::Hqq => {
            let q = hqq(w, o.bits, o.group);
            let (packed, prow, pdt) = pack_hqq(&q.codes, q.codes.len() / o.group, o.group, o.bits);
            let n = q.scale.len() as u64;
            let s = |v: &str| v.bytes().collect::<Vec<u8>>();
            let text = |k: &str, v: &str| raw(&format!("{p}.{k}"), &[v.len() as u64], "U8", s(v));
            let byte = |k: &str, v: u8| raw(&format!("{p}.{k}"), &[], "U8", vec![v]);
            let int = |k: &str, v: i32| raw(&format!("{p}.{k}"), &[], "I32", v.to_le_bytes().to_vec());
            let shape: Vec<u8> = [r as i64, c as i64].iter().flat_map(|v| v.to_le_bytes()).collect();
            let compute = format!("torch.{}", dtype_name(d));
            // Keys in hqq's `HQQLinear.state_dict` order (bias stays a tensor of its own).
            vec![
                raw(&format!("{p}.W_q"), &[prow as u64, o.group as u64], pdt, packed),
                int("nbits", o.bits as i32),
                int("group_size", o.group as i32),
                raw(&format!("{p}.shape"), &[2], "I64", shape),
                floats(&format!("{p}.scale"), &[n, 1], d, &q.scale),
                floats(&format!("{p}.zero"), &[n, 1], d, &q.zero),
                int("axis", 1),
                text("packing", hqq_packing(o.bits)),
                text("unpack_view_dtype", if o.bits == 3 { "torch.int32" } else { "torch.uint8" }),
                byte("view_as_float", 0),
                byte("quant_scale", 0),
                byte("quant_zero", 0),
                text("compute_dtype", &compute),
                byte("offload_meta", 0),
                byte("encoded_state_dict", 1),
                byte("stores_quant_config", 1),
                byte("channel_wise", 1),
                byte("optimize", 1),
                byte("round_zero", (o.bits == 4) as u8),
            ]
        }
    })
}

/// AWQ scale folding for one layer: which linears share an input and what precedes them.
pub(super) struct AwqGroup {
    linears: Vec<String>,
    /// A norm weight (and bias) or a previous linear whose output rows are divided by s.
    prev: Option<String>,
}

/// Extracts the layer prefix (e.g. `model.layers.0`, `transformer.h.0`, `transformer.blocks.0`)
/// regardless of nesting depth inside MoE expert modules.
pub(super) fn layer_prefix(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    if let Some(i) = parts.iter().position(|p| p.parse::<usize>().is_ok()) {
        return parts[..=i].join(".");
    }
    let base = name.rsplit_once('.').map(|x| x.0).unwrap_or(name);
    let parent = base.rsplit_once('.').map(|x| x.0).unwrap_or("");
    parent.rsplit_once('.').map(|x| x.0).unwrap_or("").to_string()
}

pub(super) fn awq_groups(names: &[String], all: &HashMap<String, Vec<u64>>) -> Vec<AwqGroup> {
    let mut out = Vec::new();
    let mut done = HashSet::new();
    for n in names {
        if done.contains(n) {
            continue;
        }
        let key = input_key(n);
        let members: Vec<String> = names.iter().filter(|m| input_key(m) == key).cloned().collect();
        members.iter().for_each(|m| {
            done.insert(m.clone());
        });
        let layer = layer_prefix(n);
        let find_any = |cands: &[String]| -> Option<String> { cands.iter().find(|c| all.contains_key(*c)).cloned() };
        let prev = if key.contains("q_proj.") || key.contains("qkv_proj.") || key.contains("c_attn.") || key.contains("query_key_value.") || key.contains(".query.") {
            // Attention input projections: Llama/Qwen/Mistral/Gemma/Phi-3 (`input_layernorm`),
            // GPT-2/Falcon (`ln_1`/`ln_attn`), OPT/RoBERTa (`self_attn_layer_norm`), Phi-2 (`input_layernorm`).
            find_any(&[
                format!("{layer}.input_layernorm.weight"),
                format!("{layer}.ln_1.weight"),
                format!("{layer}.ln_attn.weight"),
                format!("{layer}.self_attn_layer_norm.weight"),
            ])
        } else if key.contains("gate_proj.")
            || key.contains("gate_up_proj.")
            || key.contains(".w1.")
            || key.contains(".fc1.")
            || key.contains(".c_fc.")
            || key.contains("dense_h_to_4h.")
        {
            // MLP / MoE expert input projections: Gemma 2/3 (`pre_feedforward_layernorm`),
            // Llama/Qwen/Mistral/Mixtral/Phi-3 (`post_attention_layernorm`), GPT-2 (`ln_2`),
            // Falcon (`ln_mlp` or `input_layernorm` for parallel blocks), OPT (`final_layer_norm`).
            find_any(&[
                format!("{layer}.pre_feedforward_layernorm.weight"),
                format!("{layer}.post_attention_layernorm.weight"),
                format!("{layer}.ln_2.weight"),
                format!("{layer}.ln_mlp.weight"),
                format!("{layer}.final_layer_norm.weight"),
                format!("{layer}.input_layernorm.weight"),
            ])
        } else if n.contains("down_proj.") {
            let up = n.replace("down_proj.", "up_proj.");
            let gate_up = n.replace("down_proj.", "gate_up_proj.");
            match (all.get(&up), all.get(&gate_up), all.get(n)) {
                (Some(us), _, Some(ds)) if us.len() == 2 && ds.len() == 2 && us[0] == ds[1] => Some(up),
                (_, Some(gus), Some(ds)) if gus.len() == 2 && ds.len() == 2 && gus[0] == 2 * ds[1] => Some(gate_up),
                _ => None,
            }
        } else if n.contains(".w2.") {
            let w3 = n.replace(".w2.", ".w3.");
            match (all.get(&w3), all.get(n)) {
                (Some(ws), Some(ds)) if ws.len() == 2 && ds.len() == 2 && ws[0] == ds[1] => Some(w3),
                _ => None,
            }
        } else if n.contains("o_proj.") {
            // Only when v_proj's output dimension matches o_proj's input dimension (`vs[0] == os[1]`),
            // allowing non-square o_proj (e.g. Gemma 2/3, Qwen3) while still rejecting GQA sharing.
            let v = n.replace("o_proj.", "v_proj.");
            match (all.get(&v), all.get(n)) {
                (Some(vs), Some(os)) if vs.len() == 2 && os.len() == 2 && vs[0] == os[1] => Some(v),
                _ => None,
            }
        } else {
            None
        };
        out.push(AwqGroup { linears: members, prev });
    }
    out
}

/// Quantise `src` into a Hugging Face quantised folder at `out_dir`, streaming tensor-by-tensor
/// in two passes into sharded `<= 4.5 GB` safetensors (zero whole-model RAM accumulation).
pub fn write(src: &Path, out_dir: &Path, o: &HqOptions, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    o.check()?;
    if out_dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")) {
        bail!("The output is a folder (config.json + model.safetensors); give a folder path");
    }
    let source = crate::gguf::open(src)?;
    if modeldive_core::readers::hfquant::is_hf_quant(source.as_ref()) || modeldive_core::readers::mlx::is_mlx(source.as_ref()) {
        // Quantising an already quantised model works from its dequantised values; say so.
    }
    let src_config = source.config();
    let is_gemma = src_config.get("model_type").and_then(Json::as_str).is_some_and(|m| m.starts_with("gemma"));
    let mut picks = plan_picks(source.as_ref(), o);
    let mut shapes: HashMap<String, Vec<u64>> = picks.iter().map(|p| (p.name.clone(), p.shape.clone())).collect();
    let qnames: Vec<String> = picks.iter().filter(|p| p.quant).map(|p| p.name.clone()).collect();
    if qnames.is_empty() {
        bail!("No weight matrix of this model fits {} (shapes, group size or the skip list rule them all out)", o.method.name());
    }
    let model_dtype = picks.iter().find(|p| p.quant).map(|p| p.dtype).unwrap_or(Dtype::BF16);
    // Streaming Hadamard rotation plan (`O(n)` RAM, zero weight copy!).
    let rotation: Option<RotationPlan> = if o.rotate {
        Some(RotationPlan::plan(&shapes, &src_config, o.seed)?)
    } else {
        None
    };
    let untied = rotation.as_ref().is_some_and(|r| r.untied);
    if untied {
        let e = &shapes["model.embed_tokens.weight"];
        picks.push(Pick { name: "lm_head.weight".into(), shape: e.clone(), dtype: model_dtype, quant: false });
    }
    let shapes: HashMap<String, Vec<u64>> = {
        shapes.extend(picks.iter().map(|p| (p.name.clone(), p.shape.clone())));
        shapes
    };
    let read_raw = |n: &str| -> Result<Vec<f32>> {
        let numel: u64 = shapes.get(n).map(|s| s.iter().product()).unwrap_or(0);
        source.read_range(n, 0, numel)
    };
    let read_eff = |n: &str| -> Result<Vec<f32>> {
        match &rotation {
            Some(rot) => rot.read_rotated(n, &shapes, &read_raw),
            None => read_raw(n),
        }
    };
    // Calibration: only for methods that use it, and only where the engine runs the model on text.
    let mut calibration = "none".to_string();
    let mut model = if o.method.calibrated() {
        match crate::model::Model::load(source.as_ref(), &|_, _| {}) {
            Ok(m) => Some(m),
            Err(e) => {
                calibration = format!("none ({}; quantised without activations, i.e. round-to-nearest with {}'s layout; give images= or audio= to calibrate vision / speech models)", e.0.lines().next().unwrap_or(""), o.method.name());
                None
            }
        }
    } else {
        None
    };
    let media = if model.is_none() && o.method.calibrated() && (!o.images.is_empty() || !o.audio.is_empty()) {
        let folder = source.folder();
        if !o.images.is_empty() {
            let files = media_files(&o.images, &["jpg", "jpeg", "png", "bmp", "webp"]);
            if files.is_empty() {
                bail!("No pictures found in images=");
            }
            let v = crate::vit::open(&folder).map_err(|e| Error::new(format!("Image calibration needs a ViT-family classifier the engine runs: {}", e.0)))?;
            calibration = format!("{} pictures", files.len());
            Some(Media::Vision(Box::new(v), files))
        } else {
            let files = media_files(&o.audio, &["wav", "flac", "mp3", "ogg"]);
            if files.is_empty() {
                bail!("No recordings found in audio=");
            }
            let sp = crate::speech::open(&folder).map_err(|e| Error::new(format!("Audio calibration needs a wav2vec 2.0 / HuBERT / WavLM model: {}", e.0)))?;
            calibration = format!("{} recordings", files.len());
            Some(Media::Speech(Box::new(sp), files))
        }
    } else {
        None
    };
    let mut cal_tokens = 0usize;
    let ids = match &model {
        Some(_) => {
            let tok = crate::gguf::tokenizer(source.as_ref())?;
            let text = o.text.clone().unwrap_or_else(|| crate::weights::ops::CALIBRATION.to_string());
            let ids = tok.encode(&text);
            cal_tokens = (ids.len() / o.chunk.max(1)).clamp(1, o.chunks.max(1)) * o.chunk;
            calibration = format!("{} tokens ({} chunks of {})", (ids.len()).min(o.chunk * o.chunks), (ids.len() / o.chunk.max(1)).clamp(1, o.chunks.max(1)), o.chunk);
            ids
        }
        None => Vec::new(),
    };
    // Layers in passes, so the statistics held at once stay under the budget.
    let stat_bytes = |n: &String| -> u64 {
        let c = shapes[n][1];
        if matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip) {
            c * c * 4
        } else if o.method == Method::SmoothQuant {
            c * 4
        } else {
            c * (o.chunk * o.chunks) as u64 * 4
        }
    };
    let mut passes: Vec<Vec<String>> = Vec::new();
    {
        let mut by_layer: Vec<(Option<usize>, Vec<String>)> = Vec::new();
        for n in &qnames {
            let l = layer_of(n);
            match by_layer.iter_mut().find(|(k, _)| *k == l) {
                Some((_, v)) => v.push(n.clone()),
                None => by_layer.push((l, vec![n.clone()])),
            }
        }
        let mut cur: Vec<String> = Vec::new();
        let mut cur_bytes = 0u64;
        let sequential = o.sequential && model.is_some() && matches!(o.method, Method::Gptq | Method::Awq);
        for (_, names) in by_layer {
            if sequential {
                if !cur.is_empty() {
                    passes.push(std::mem::take(&mut cur));
                }
                if o.true_sequential && o.method != Method::Awq {
                    // Module order inside the layer: attention inputs, attention output, MLP inputs, MLP output.
                    let rank = |n: &str| ["q_proj", "o_proj", "gate_proj", "down_proj"].iter().position(|k| input_key(n).contains(k)).unwrap_or(4);
                    let mut groups: Vec<(usize, Vec<String>)> = Vec::new();
                    for n in names {
                        let r = rank(&n);
                        match groups.iter_mut().find(|(k, _)| *k == r) {
                            Some((_, v)) => v.push(n),
                            None => groups.push((r, vec![n])),
                        }
                    }
                    groups.sort_by_key(|g| g.0);
                    passes.extend(groups.into_iter().map(|g| g.1));
                } else {
                    passes.push(names);
                }
                continue;
            }
            let b: u64 = names.iter().filter(|n| input_key(n) == **n).map(stat_bytes).sum();
            if !cur.is_empty() && cur_bytes + b > o.stats_budget {
                passes.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur.extend(names);
            cur_bytes += b;
        }
        if !cur.is_empty() {
            passes.push(cur);
        }
    }
    let mut o_plan = o.clone();
    let mut exl2_report = Json::Null;
    let mut exl2_cached: HashMap<String, crate::weights::exl2::Prepared> = HashMap::new();
    if o.method == Method::Exl2 {
        let (rep, cached) = exl2_measure(
            &mut o_plan,
            out_dir,
            &passes,
            &qnames,
            &shapes,
            &read_eff,
            &|pass| match &model {
                Some(m) => collect(m, &ids, o, &pass.iter().cloned().collect(), &|_, _| {}, 0.0, 0.0),
                None => Ok(HashMap::new()),
            },
            progress,
        )?;
        exl2_report = rep;
        exl2_cached = cached;
    }
    let o = &o_plan;

    // Pass 1: Plan deterministic emission order & safetensors shard layout (`<= 4.5 GB` per shard).
    // Attach each layer's unquantised tensors (norms, biases) to the last pass touching that layer
    // so AWQ/SmoothQuant folding finishes before they stream out; global tensors stream at the end.
    let mut last_pass_for_layer: HashMap<usize, usize> = HashMap::new();
    for (pi, pass) in passes.iter().enumerate() {
        for n in pass {
            if let Some(l) = layer_of(n) {
                last_pass_for_layer.insert(l, pi);
            }
        }
    }
    let mut flush_after_pass: Vec<Vec<usize>> = vec![Vec::new(); passes.len()];
    let mut trailing_unquant: Vec<usize> = Vec::new();
    for (idx, p) in picks.iter().enumerate() {
        if p.quant {
            continue;
        }
        if let Some(pi) = layer_of(&p.name).and_then(|l| last_pass_for_layer.get(&l).copied()) {
            flush_after_pass[pi].push(idx);
        } else {
            trailing_unquant.push(idx);
        }
    }
    // Pre-compute each pass's exact quantisation emission order so Pass 1 decls and Pass 2 writes match 1-to-1.
    let pass_orders: Vec<Vec<String>> = passes
        .iter()
        .map(|pass| {
            if matches!(o.method, Method::Awq | Method::SmoothQuant) {
                awq_groups(pass, &shapes).into_iter().flat_map(|g| g.linears).collect()
            } else {
                pass.clone()
            }
        })
        .collect();
    let mut decl_groups: Vec<Vec<Decl>> = Vec::new();
    for (pi, order_names) in pass_orders.iter().enumerate() {
        for n in order_names {
            let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
            decl_groups.push(plan_decls_for_matrix(n, rows, cols, model_dtype, o));
        }
        for &idx in &flush_after_pass[pi] {
            let p = &picks[idx];
            decl_groups.push(vec![Decl::new(&p.name, &p.shape, p.dtype)]);
        }
    }
    for &idx in &trailing_unquant {
        let p = &picks[idx];
        decl_groups.push(vec![Decl::new(&p.name, &p.shape, p.dtype)]);
    }
    std::fs::create_dir_all(out_dir)?;
    let mut writer = ShardedStWriter::create(&out_dir.join("model.safetensors"), decl_groups, vec![("format".into(), "pt".into())], MAX_SHARD_BYTES)?;

    // Pass 2: Stream each pass's quantised & layer-local unquantised tensors directly to disk.
    let n_passes = passes.len().max(1) as f64;
    let total_q: u64 = qnames.iter().map(|n| shapes[n].iter().product::<u64>()).sum();
    let mut done_q = 0u64;
    // Only holds layer-local AWQ/SmoothQuant modified tensors for the CURRENT pass (flushed & dropped right after).
    let mut changed: HashMap<String, Vec<f32>> = HashMap::new();
    let mut errors: Vec<Json> = Vec::new();
    let mut deq_pass: HashMap<String, Vec<f32>> = HashMap::new();
    let mut seq_updates = 0usize;
    let mut block_groups: Vec<Json> = Vec::new();
    let mut q_written_bytes = 0u64;
    for (pi, pass) in passes.iter().enumerate() {
        let base = 0.9 * pi as f64 / n_passes;
        let span = 0.9 / n_passes;
        let mut stats = match &model {
            Some(m) => collect(m, &ids, o, &pass.iter().cloned().collect(), progress, base, span * 0.3)?,
            None => match &media {
                Some(md) => collect_media(md, o, &pass.iter().cloned().collect(), progress, base, span * 0.3)?,
                None => HashMap::new(),
            },
        };
        if let Some(rot) = &rotation {
            for (k, st) in stats.iter_mut() {
                if let Some(nn) = rot.stat_norm.get(k) {
                    let g = read_raw(nn)?;
                    rot.op.apply_stat(st, &g);
                }
            }
        }
        if o.method == Method::Awq {
            for g in awq_groups(pass, &shapes) {
                modeldive_core::stop::check()?;
                let key = input_key(&g.linears[0]);
                let cols = shapes[&g.linears[0]][1] as usize;
                let mut ws: Vec<Vec<f32>> = g.linears.iter().map(|n| changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))).collect::<Result<_>>()?;
                if let Some(st) = stats.get(&key).filter(|s| s.tokens > 0) {
                    let tokens = st.tokens;
                    let mut x = st.x.clone();
                    if let Some(prev) = &g.prev {
                        let rows: Vec<usize> = g.linears.iter().map(|n| shapes[n][0] as usize).collect();
                        let lin: Vec<(&[f32], usize)> = ws.iter().zip(&rows).map(|(w, &r)| (w.as_slice(), r)).collect();
                        let blk = if o.awq_block_loss {
                            let cur = |n: &str| -> Result<Vec<f32>> { changed.get(n).cloned().map(Ok).unwrap_or_else(|| read_eff(n)) };
                            awq_block(&g.linears, &shapes, &cur, &src_config, o.chunk.max(8).min(model.as_ref().map(|m| m.max_positions.max(8)).unwrap_or(usize::MAX)))
                        } else {
                            None
                        };
                        if let Some(b) = &blk {
                            block_groups.push(Json::from(format!("{} ({})", key, match b { AwqBlockKind::Mlp { .. } => "mlp", AwqBlockKind::Attn { .. } => "attention" })));
                        }
                        let s = {
                            let xr = &x;
                            let blk_fn = blk.as_ref().map(|b| move |ws: &[&[f32]]| b.forward(xr, tokens, ws));
                            awq_search_block(&x, tokens, cols, &lin, o.group, blk_fn.as_ref().map(|f| f as AwqBlock))
                        };
                        for w in ws.iter_mut() {
                            w.iter_mut().enumerate().for_each(|(i, v)| *v *= s[i % cols]);
                        }
                        let mut pv = changed.remove(prev).map(Ok).unwrap_or_else(|| read_eff(prev))?;
                        let pshape = &shapes[prev];
                        if pshape.len() == 1 {
                            if is_gemma {
                                pv.iter_mut().zip(&s).for_each(|(v, k)| *v = (1.0 + *v) / k - 1.0);
                            } else {
                                pv.iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                            }
                            let bias = prev.replace(".weight", ".bias");
                            if shapes.contains_key(&bias) {
                                let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                                b.iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                                changed.insert(bias, b);
                            }
                        } else {
                            let pc = pshape[1] as usize;
                            let pr = pshape[0] as usize;
                            let off = pr - cols;
                            for r in 0..cols {
                                pv[(off + r) * pc..(off + r + 1) * pc].iter_mut().for_each(|v| *v /= s[r]);
                            }
                            let bias = prev.replace(".weight", ".bias");
                            if shapes.contains_key(&bias) {
                                let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                                b[off..].iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                                changed.insert(bias, b);
                            }
                        }
                        changed.insert(prev.clone(), pv);
                        x.chunks_mut(cols).for_each(|row| row.iter_mut().zip(&s).for_each(|(v, k)| *v /= k));
                    }
                    for (n, w) in g.linears.iter().zip(ws.iter_mut()) {
                        let lower = n.to_ascii_lowercase();
                        if !["q_", "k_", "query", "key", "wqkv"].iter().any(|k| lower.contains(k)) {
                            awq_clip(w, shapes[n][0] as usize, cols, &x, tokens, o.group);
                        }
                    }
                }
                for (n, w) in g.linears.iter().zip(ws) {
                    changed.insert(n.clone(), w);
                }
            }
        } else if o.method == Method::SmoothQuant {
            for g in awq_groups(pass, &shapes) {
                modeldive_core::stop::check()?;
                let key = input_key(&g.linears[0]);
                let cols = shapes[&g.linears[0]][1] as usize;
                if let (Some(prev), Some(st)) = (g.prev.as_ref().filter(|p| shapes[*p].len() == 1), stats.get(&key).filter(|s| !s.amax.is_empty())) {
                    let mut ws: Vec<Vec<f32>> = g.linears.iter().map(|n| changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))).collect::<Result<_>>()?;
                    let s = smooth_scales(&st.amax, &ws.iter().map(|w| w.as_slice()).collect::<Vec<_>>(), cols, o.alpha as f32);
                    let round = |v: f32| round_to(v, model_dtype);
                    for w in ws.iter_mut() {
                        w.iter_mut().enumerate().for_each(|(i, v)| *v = round(*v * s[i % cols]));
                    }
                    let mut pv = changed.remove(prev).map(Ok).unwrap_or_else(|| read_eff(prev))?;
                    if is_gemma {
                        pv.iter_mut().zip(&s).for_each(|(v, k)| *v = round((1.0 + *v) / k - 1.0));
                    } else {
                        pv.iter_mut().zip(&s).for_each(|(v, k)| *v = round(*v / k));
                    }
                    changed.insert(prev.clone(), pv);
                    let bias = prev.replace(".weight", ".bias");
                    if shapes.contains_key(&bias) {
                        let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                        b.iter_mut().zip(&s).for_each(|(v, k)| *v = round(*v / k));
                        changed.insert(bias, b);
                    }
                    for (n, w) in g.linears.iter().zip(ws) {
                        changed.insert(n.clone(), w);
                    }
                }
            }
        }
        // Encode and immediately stream each quantised matrix to disk (zero whole-model HashMap!).
        for n in &pass_orders[pi] {
            modeldive_core::stop::check()?;
            let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
            let w = changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))?;
            let h = stats.get(&input_key(n)).filter(|s| !s.h.is_empty()).map(|s| s.h.as_slice());
            let prep = exl2_cached.remove(n);
            let enc = encode_matrix(n, &w, rows, cols, model_dtype, o, h, prep.as_ref())?;
            let deq = dequant_out(n, &enc, rows, cols);
            let err = rel_err(&w, &deq);
            errors.push(obj! { "name" => n.as_str(), "rel_err" => err });
            done_q += (rows * cols) as u64;
            progress(base + span * (0.3 + 0.7 * done_q as f64 / total_q.max(1) as f64 * n_passes / (pi as f64 + 1.0)).min(span), &format!("{} {n} · error {:.4}", o.method.name(), err));
            if o.sequential {
                deq_pass.insert(n.clone(), deq);
            }
            for (_, b) in enc {
                q_written_bytes += b.len() as u64;
                writer.tensor(&b)?;
            }
        }
        if let (true, Some(m)) = (o.sequential, model.as_mut()) {
            let norms: HashMap<String, Vec<f32>> = changed.iter().filter(|(k, _)| k.contains("norm") || k.contains("ln_")).map(|(k, v)| (k.clone(), v.clone())).collect();
            seq_updates += m.replace_weights(&|name| deq_pass.get(name).cloned().or_else(|| norms.get(name).cloned()));
            deq_pass.clear();
        }
        // Immediately stream layer-local unquantised tensors (norms, biases) and drop them from `changed`.
        for &idx in &flush_after_pass[pi] {
            modeldive_core::stop::check()?;
            let p = &picks[idx];
            let x = match changed.remove(&p.name) {
                Some(v) => v,
                None => read_eff(&p.name)?,
            };
            let mut b = Vec::with_capacity(x.len() * p.dtype.size());
            p.dtype.encode(&x, &mut b);
            writer.tensor(&b)?;
        }
    }
    drop(model);
    // Stream trailing global unquantised tensors (embeddings, final norm, lm_head).
    for (i, &idx) in trailing_unquant.iter().enumerate() {
        modeldive_core::stop::check()?;
        let p = &picks[idx];
        progress(0.9 + 0.1 * i as f64 / trailing_unquant.len().max(1) as f64, &format!("writing {}", p.name));
        let x = match changed.remove(&p.name) {
            Some(v) => v,
            None => read_eff(&p.name)?,
        };
        let mut b = Vec::with_capacity(x.len() * p.dtype.size());
        p.dtype.encode(&x, &mut b);
        writer.tensor(&b)?;
    }
    let written = writer.finish()?;
    let src_dir = source.folder();
    crate::weights::tools::copy_sidecars(&src_dir, out_dir);
    let mut config = match std::fs::read_to_string(src_dir.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()) {
        Some(c) => c,
        None => src_config,
    };
    let mut kept: Vec<String> = picks.iter().filter(|p| !p.quant && p.shape.len() == 2 && p.name.ends_with(".weight")).map(|p| p.name.trim_end_matches(".weight").to_string()).collect();
    if !kept.iter().any(|k| k == "lm_head") {
        kept.push("lm_head".into());
    }
    config.remove("quantization");
    config.remove("modeldive_interleaved_rope");
    if untied {
        config.insert("tie_word_embeddings", false);
    }
    config.insert("quantization_config", quant_config(o, model_dtype, &kept));
    if config.get("torch_dtype").is_none() && config.get("dtype").is_none() {
        config.insert("torch_dtype", dtype_name(model_dtype));
    }
    modeldive_core::map::atomic_write(&out_dir.join("config.json"), config.to_pretty().as_bytes())?;
    let qbytes: u64 = picks.iter().filter(|p| p.quant).map(|p| p.shape.iter().product::<u64>()).sum();
    let mean_err = errors.iter().filter_map(|e| e.get("rel_err").and_then(Json::as_f64)).sum::<f64>() / errors.len().max(1) as f64;
    let qstored = q_written_bytes;
    // A Hessian X·Xᵀ from fewer tokens than input columns is rank deficient: GPTQ then fits the
    // calibration text instead of the model (the part-B2 sequential row used 2.6 k tokens).
    let widest = qnames.iter().map(|n| shapes[n][1] as usize).max().unwrap_or(0);
    let cal_warning = if matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip) && cal_tokens > 0 && cal_tokens < widest {
        format!("{cal_tokens} calibration tokens for inputs up to {widest} wide: the Hessian is rank deficient; give at least {widest} tokens (text_file= with more text)")
    } else {
        String::new()
    };
    progress(1.0, "done");
    Ok(obj! {
        "format" => format_name(o),
        "method" => o.method.name(),
        "output" => out_dir.to_string_lossy().to_string(),
        "files" => Json::Array(written.files.into_iter().map(Json::Str).collect()),
        "removed" => Json::Array(written.removed.into_iter().map(Json::Str).collect()),
        "skipped" => crate::weights::tools::left_out(source.tensors()),
        "bytes" => written.bytes as i64,
        "in_bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>() as i64,
        "quantised" => qnames.len() as i64,
        "bits_per_weight" => qstored as f64 * 8.0 / qbytes.max(1) as f64,
        "calibration" => calibration,
        "rotation" => if o.rotate { "hadamard" } else { "none" },
        "sequential" => o.sequential && o.method.calibrated(),
        "true_sequential" => o.true_sequential && o.method.calibrated(),
        "sequential_updates" => seq_updates as i64,
        "calibration_warning" => cal_warning,
        "exl2" => exl2_report,
        "awq_block_loss" => Json::Array(block_groups),
        "passes" => passes.len() as i64,
        "mean_rel_err" => mean_err,
        "tensors" => Json::Array(errors),
        "seconds" => started.elapsed().as_secs_f64(),
    })
}

pub(super) fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// Dequantise freshly encoded tensors the way the reader does (a check of the layout, and the
/// error shown live).
pub(super) fn dequant_out(name: &str, enc: &Out, rows: usize, cols: usize) -> Vec<f32> {
    use modeldive_core::readers::hfquant as hq;
    let get = |suffix: &str| enc.iter().find(|(d, _)| d.name.ends_with(suffix)).map(|(d, b)| (d, b.as_slice()));
    let f16s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect() };
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let decode_floats = |d: &Decl, b: &[u8]| -> Vec<f32> {
        match d.dtype.as_str() {
            "F16" => f16s(b),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            _ => f32s(b),
        }
    };
    if let (Some((qd, qw)), Some((_, qz)), Some((_, sc))) = (get(".qweight"), get(".qzeros"), get(".scales")) {
        let gi = get(".g_idx").map(|(_, b)| b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<i32>>());
        if gi.is_some() {
            let bits = (qd.shape[0] * 32 / cols as u64) as u32;
            return hq::decode_gptq(qw, qz, &f16s(sc), gi.as_deref(), rows, cols, bits, false);
        }
        return hq::decode_awq(qw, qz, &f16s(sc), rows, cols, 4);
    }
    if let (Some((_, qw)), Some((_, qs)), Some((_, qm)), Some((_, qg)), Some((_, ip))) = (get(".q_weight"), get(".q_scale"), get(".q_scale_max"), get(".q_groups"), get(".q_invperm")) {
        let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let qg: Vec<i32> = qg.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32).collect();
        let ip: Vec<i32> = words(ip).into_iter().map(|v| v as i32).collect();
        return hq::decode_exl2(&words(qw), &words(qs), &f16s(qm), &qg, &ip, rows, cols);
    }
    if let (Some((_, qi)), Some((_, su)), Some((_, sv))) = (get(".Qidxs"), get(".SU"), get(".SV")) {
        let words: Vec<u64> = qi.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let idx = modeldive_core::quip::unpack_idxs(&words, rows, cols / 8);
        return modeldive_core::quip::dequantize(&idx, &f16s(su), &f16s(sv), rows, cols);
    }
    if let Some((qd, wq)) = get(".W_q") {
        let (sd, sb) = get(".scale").unwrap();
        let (_, zb) = get(".zero").unwrap();
        let bits = get(".nbits").map(|(_, b)| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32).unwrap_or(4);
        let round = hq::Round::of(&sd.dtype);
        return hq::decode_hqq(wq, qd.shape[0] as usize, qd.shape[1] as usize, bits, &decode_floats(sd, sb), &decode_floats(sd, zb), rows, cols, 1, round);
    }
    if let Some((ad, absmax)) = get(".absmax") {
        let (_, map) = get(".quant_map").unwrap();
        let (_, packed) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let am: Vec<f32> = if ad.dtype == "U8" {
            let (_, na) = get(".nested_absmax").unwrap();
            let na = f32s(na);
            let off = get("bitsandbytes__nf4").or_else(|| get("bitsandbytes__fp4")).and_then(|(_, b)| Json::parse(std::str::from_utf8(b).ok()?).ok()).and_then(|j| j.get("nested_offset").and_then(Json::as_f64)).unwrap_or(0.0) as f32;
            absmax.iter().enumerate().map(|(i, &c)| f32::from_bits(hq::DYNAMIC_MAP[c as usize]) * na[i / 256] + off).collect()
        } else {
            f32s(absmax)
        };
        let block = (rows * cols) / am.len().max(1);
        return hq::decode_bnb4(packed, &am, &f32s(map), block, rows * cols);
    }
    if let Some((_, scb)) = get(".SCB") {
        let (_, q) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let s = f32s(scb);
        return q.iter().enumerate().map(|(i, &v)| v as i8 as f32 * s[i / cols] / 127.0).collect();
    }
    if let (Some((pd, pb)), Some((sd, sb))) = (get(".weight_packed"), get(".weight_scale")) {
        let bits = (32 * pd.shape[1] / cols as u64) as u32;
        let (per, off, mask) = (32 / bits as usize, 1i32 << (bits - 1), (1u32 << bits) - 1);
        let s = decode_floats(sd, sb);
        let groups = s.len() / rows.max(1);
        let group = cols / groups.max(1);
        let words: Vec<u32> = pb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        return (0..rows * cols)
            .map(|i| {
                let (o, c) = (i / cols, i % cols);
                let v = ((words[o * (cols / per) + c / per] >> ((c % per) as u32 * bits)) & mask) as i32 - off;
                v as f32 * s[o * groups + c / group]
            })
            .collect();
    }
    if let Some((sd, sb)) = get(".weight_scale").or_else(|| get(".weight_scale_inv")) {
        let (wd, q) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let w: Vec<f32> = if wd.dtype == "I8" {
            q.iter().map(|&b| b as i8 as f32).collect()
        } else if wd.dtype == "F8_E5M2" { q.iter().map(|&b| from_e5m2(b)).collect() } else { q.iter().map(|&b| crate::weights::mlx_out::from_fp8(b)).collect() };
        return hq::apply_scale(&w, &decode_floats(sd, sb), &sd.shape, rows, cols);
    }
    vec![0.0; rows * cols]
}

// ---------------------------------------------------------------------------------------------
// Fidelity for speech encoders (CTC).

/// Compare two CTC speech models (wav2vec 2.0 / HuBERT / WavLM) over recordings: mean KL of the
/// per-frame token distributions, frame argmax agreement, word error rate of the quantised
/// transcript against the base transcript.
pub fn audio_fidelity(base: &Path, quant: &Path, clips: &[std::path::PathBuf], progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = crate::speech::open(base)?;
    let b = crate::speech::open(quant)?;
    if a.task() != "ctc" {
        bail!("audio fidelity compares CTC speech models (this one is {})", a.task());
    }
    let (mut kl, mut agree, mut frames, mut errs, mut words) = (0f64, 0usize, 0usize, 0usize, 0usize);
    let mut rows = Vec::new();
    for (i, path) in clips.iter().enumerate() {
        modeldive_core::stop::check()?;
        let x = crate::audio::load_rate(path, 16000)?;
        let oa = a.forward(&x, &[], |_, _| {})?;
        let ob = b.forward(&x, &[], |_, _| {})?;
        let v = oa.logits.len() / oa.frames.max(1);
        for (ra, rb) in oa.logits.chunks_exact(v).zip(ob.logits.chunks_exact(v)) {
            let lse = |r: &[f32]| {
                let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                m + r.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
            };
            let (la, lb) = (lse(ra), lse(rb));
            kl += ra.iter().zip(rb).map(|(p, q)| ((*p as f64 - la).exp()) * ((*p as f64 - la) - (*q as f64 - lb))).sum::<f64>();
            let am = |r: &[f32]| r.iter().enumerate().fold((0, f32::NEG_INFINITY), |acc, (k, &x)| if x > acc.1 { (k, x) } else { acc }).0;
            agree += (am(ra) == am(rb)) as usize;
            frames += 1;
        }
        let (ta, tb) = (a.ctc_decode(&oa).text, b.ctc_decode(&ob).text);
        let (e, n) = crate::audio_model::error_rate(&ta, &tb, false);
        errs += e;
        words += n;
        rows.push(obj! { "clip" => path.to_string_lossy().to_string(), "base" => ta, "quant" => tb });
        progress((i + 1) as f64 / clips.len() as f64, &format!("clip {} of {}", i + 1, clips.len()));
    }
    Ok(obj! {
        "clips" => clips.len() as i64,
        "frames" => frames as i64,
        "kl_mean" => kl / frames.max(1) as f64,
        "frame_agree" => agree as f64 / frames.max(1) as f64,
        "wer_vs_base" => errs as f64 / words.max(1) as f64,
        "transcripts" => Json::Array(rows),
    })
}

// ---------------------------------------------------------------------------------------------
// Fidelity for non-text families: image classifiers.

/// Compare two image classifiers (e.g. a model and its quantised copy) over the pictures in
/// `images` (files or a folder): mean KL of the class distributions, top-1 agreement, top-5
/// overlap.
pub fn vision_fidelity(base: &Path, quant: &Path, images: &[std::path::PathBuf], progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = crate::vit::open(base)?;
    let b = crate::vit::open(quant)?;
    let (mut kl, mut agree, mut top5, mut n) = (0f64, 0usize, 0f64, 0usize);
    let softmax = |l: &[f32]| -> Vec<f64> {
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = l.iter().map(|v| ((v - m) as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|v| v / s).collect()
    };
    let top = |p: &[f64], k: usize| -> Vec<usize> {
        let mut i: Vec<usize> = (0..p.len()).collect();
        i.sort_by(|x, y| p[*y].partial_cmp(&p[*x]).unwrap_or(std::cmp::Ordering::Equal));
        i.truncate(k);
        i
    };
    for (i, path) in images.iter().enumerate() {
        modeldive_core::stop::check()?;
        let img = crate::image::open(path)?;
        let (_, oa) = a.classify(&img, crate::vit::Focus::Class, |_| {})?;
        let (_, ob) = b.classify(&img, crate::vit::Focus::Class, |_| {})?;
        if oa.logits.is_empty() || oa.logits.len() != ob.logits.len() {
            bail!("{} has no classifier head to compare", base.display());
        }
        let (pa, pb) = (softmax(&oa.logits), softmax(&ob.logits));
        kl += pa.iter().zip(&pb).map(|(p, q)| if *p > 0.0 { p * (p / q.max(1e-30)).ln() } else { 0.0 }).sum::<f64>();
        let (ta, tb) = (top(&pa, 5), top(&pb, 5));
        agree += (ta[0] == tb[0]) as usize;
        top5 += ta.iter().filter(|x| tb.contains(x)).count() as f64 / 5.0;
        n += 1;
        progress((i + 1) as f64 / images.len() as f64, &format!("image {} of {} · top-1 agreement {:.3}", i + 1, images.len(), agree as f64 / n as f64));
    }
    Ok(obj! { "images" => n as i64, "kl_mean" => kl / n.max(1) as f64, "top1_agree" => agree as f64 / n.max(1) as f64, "top5_overlap" => top5 / n.max(1) as f64 })
}

/// EXL2 measurement (or a reused measurement.json) and the optimisation that turns it into one
/// option per matrix for the target bits per weight; writes `measurement.json` into `out_dir`.
#[allow(clippy::too_many_arguments)]
pub(super) fn exl2_measure(
    o: &mut HqOptions,
    out_dir: &Path,
    passes: &[Vec<String>],
    qnames: &[String],
    shapes: &HashMap<String, Vec<u64>>,
    read: &dyn Fn(&str) -> Result<Vec<f32>>,
    stats_for: &dyn Fn(&[String]) -> Result<HashMap<String, Stat>>,
    progress: &dyn Fn(f64, &str),
) -> Result<(Json, HashMap<String, crate::weights::exl2::Prepared>)> {
    use crate::weights::exl2;
    let started = std::time::Instant::now();
    let mut cached: HashMap<String, exl2::Prepared> = HashMap::new();
    let mut cached_bytes = 0u64;
    let cache_budget = o.stats_budget.max(128 << 20);
    let measurement: Json = match &o.measurement {
        Some(p) => {
            let j = Json::parse(&std::fs::read_to_string(p).map_err(|e| Error::new(format!("{p}: {e}")))?).map_err(|e| Error::new(format!("{p}: {}", e.0)))?;
            j.get("measurement").cloned().unwrap_or(j)
        }
        None => {
            let mut modules: Vec<(String, bool, HashMap<usize, (String, exl2::Measured)>)> = Vec::new();
            let total: usize = passes.iter().map(|p| p.len()).sum();
            let mut done = 0usize;
            for pass in passes {
                let stats = stats_for(pass)?;
                for n in pass {
                    modeldive_core::stop::check()?;
                    done += 1;
                    let Some((module, slot, mlp)) = exl2::module_of(n) else { continue };
                    let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
                    let w = read(n)?;
                    let hs = stats.get(&input_key(n)).filter(|s| !s.h.is_empty()).map(|s| s.h.as_slice());
                    let prep = exl2::prepare(&w, rows, cols, hs)?;
                    let column: Vec<exl2::QParams> = if mlp { exl2::mlp_options().into_iter().map(|r| r[slot].clone()).collect() } else { exl2::attn_options().into_iter().map(|r| r[slot].clone()).collect() };
                    let bias = shapes.contains_key(&n.replace(".weight", ".bias"));
                    let mut measured = exl2::Measured::new();
                    for qp in column {
                        if measured.contains_key(&qp.desc()) {
                            continue;
                        }
                        let m = exl2::quantize(&prep, &qp);
                        let (e, base) = exl2::output_error(&prep, &m);
                        measured.insert(qp.desc(), (e, base, qp.total_bits(cols, rows, bias)));
                    }
                    let prep_bytes = ((prep.wt.len() + prep.hinv.len() + prep.hp.len()) * 4) as u64;
                    if cached_bytes.saturating_add(prep_bytes) <= cache_budget {
                        cached_bytes += prep_bytes;
                        cached.insert(n.clone(), prep);
                    }
                    progress(0.45 * done as f64 / total.max(1) as f64, &format!("EXL2 measuring {n} ({} options)", measured.len()));
                    match modules.iter_mut().find(|m| m.0 == module) {
                        Some(m) => {
                            m.2.insert(slot, (n.clone(), measured));
                        }
                        None => modules.push((module.clone(), mlp, HashMap::from([(slot, (n.clone(), measured))]))),
                    }
                }
            }
            let mut j = Json::Object(Vec::new());
            for (module, mlp, members) in &modules {
                j.insert(module, Json::Array(exl2::module_records(module, *mlp, members)));
            }
            j
        }
    };
    let measure_seconds = started.elapsed().as_secs_f64();
    std::fs::create_dir_all(out_dir)?;
    modeldive_core::map::atomic_write(
        &out_dir.join("measurement.json"),
        obj! { "measurement" => measurement.clone(), "modeldive" => obj! { "error" => "Hessian-weighted output error of each module's linears", "seconds" => measure_seconds } }.to_pretty().as_bytes(),
    )?;
    // Slots in model order; the budget covers the matrices of measured modules.
    let mut keys: Vec<String> = Vec::new();
    let mut numel = 0u64;
    for n in qnames {
        if let Some((m, _, _)) = exl2::module_of(n) {
            if measurement.get(&m).is_some() {
                numel += shapes[n].iter().product::<u64>();
                if !keys.contains(&m) {
                    keys.push(m);
                }
            }
        }
    }
    let mut slots = Vec::new();
    let mut recs = Vec::new();
    for k in &keys {
        let list = measurement.get(k).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        let slot: Vec<(u64, f32)> = list.iter().map(|r| (r.get("total_bits").and_then(Json::as_f64).unwrap_or(0.0) as u64, (1.0 - r.get("accuracy").and_then(Json::as_f64).unwrap_or(0.0)) as f32)).collect();
        if slot.is_empty() {
            bail!("measurement for {k} has no options");
        }
        slots.push(slot);
        recs.push(list);
    }
    let budget = (numel as f64 * o.bpw) as u64;
    let pick = if slots.is_empty() { Vec::new() } else { exl2::optimize(&slots, budget, o.seed, &|f, m| progress(0.45 + 0.05 * f, m)) };
    let mut strategy = Vec::new();
    let mut bits_total = 0u64;
    for ((k, list), &i) in keys.iter().zip(&recs).zip(&pick) {
        let r = &list[i];
        bits_total += r.get("total_bits").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        if let Json::Object(fields) = r {
            for (leaf, v) in fields.iter() {
                if let Some(qp) = exl2::QParams::from_json(v) {
                    o.exl2_plan.insert(format!("{k}.{leaf}.weight"), qp);
                }
            }
        }
        strategy.push(obj! { "module" => k.as_str(), "option" => i as i64, "accuracy" => r.get("accuracy").cloned().unwrap_or(Json::Null), "total_bits" => r.get("total_bits").cloned().unwrap_or(Json::Null) });
    }
    Ok((
        obj! {
            "target_bpw" => o.bpw,
            "planned_bpw" => bits_total as f64 / numel.max(1) as f64,
            "modules" => keys.len() as i64,
            "measured" => o.measurement.is_none(),
            "measure_seconds" => measure_seconds,
            "strategy" => Json::Array(strategy),
        },
        cached,
    ))
}

/// The block an AWQ group is scored on (AutoAWQ `module2inspect`), for Llama / Qwen2 / Mistral
/// style decoders: SwiGLU MLP (gate/up → down) or causal RoPE attention (q/k/v → o_proj).
pub(super) enum AwqBlockKind {
    /// `at`: where gate / up sit in the group (the group follows the file's tensor order).
    Mlp { down: Vec<f32>, inter: usize, hidden: usize, at: [usize; 2] },
    /// `at`: where q / k / v sit in the group.
    Attn { o: Vec<f32>, bias: [Option<Vec<f32>>; 3], heads: usize, kv: usize, hd: usize, theta: f32, seq: usize, hidden: usize, at: [usize; 3] },
}

impl AwqBlockKind {
    fn forward(&self, x: &[f32], tokens: usize, ws: &[&[f32]]) -> Vec<f32> {
        use modeldive_analysis::linalg::sgemm;
        match self {
            AwqBlockKind::Mlp { down, inter, hidden, at } => {
                let cols = x.len() / tokens.max(1);
                let (mut g, mut u) = (vec![0f32; tokens * inter], vec![0f32; tokens * inter]);
                sgemm(false, true, tokens, *inter, cols, 1.0, x, ws[at[0]], 0.0, &mut g);
                sgemm(false, true, tokens, *inter, cols, 1.0, x, ws[at[1]], 0.0, &mut u);
                g.iter_mut().zip(&u).for_each(|(a, b)| *a = *a / (1.0 + (-*a).exp()) * b);
                let mut y = vec![0f32; tokens * hidden];
                sgemm(false, true, tokens, *hidden, *inter, 1.0, &g, down, 0.0, &mut y);
                y
            }
            AwqBlockKind::Attn { o, bias, heads, kv, hd, theta, seq, hidden, at } => {
                let (heads, kv, hd, theta, seq, hidden) = (*heads, *kv, *hd, *theta, *seq, *hidden);
                if tokens == 0 || heads == 0 || kv == 0 || hd == 0 || seq == 0 || hidden == 0 {
                    return vec![0f32; tokens.saturating_mul(hidden)];
                }
                let cols = x.len() / tokens;
                let proj = |w: &[f32], rows: usize, b: &Option<Vec<f32>>| {
                    let mut y = vec![0f32; tokens * rows];
                    sgemm(false, true, tokens, rows, cols, 1.0, x, w, 0.0, &mut y);
                    if let Some(b) = b {
                        y.chunks_mut(rows).for_each(|r| r.iter_mut().zip(b).for_each(|(v, k)| *v += k));
                    }
                    y
                };
                let (mut q, mut k, v) = (proj(ws[at[0]], heads * hd, &bias[0]), proj(ws[at[1]], kv * hd, &bias[1]), proj(ws[at[2]], kv * hd, &bias[2]));
                // RoPE (rotate-half), positions restart every `seq` tokens.
                let half = hd / 2;
                let rope = |m: &mut [f32], nh: usize| {
                    for t in 0..tokens {
                        let pos = (t % seq) as f32;
                        for h in 0..nh {
                            let base = t * nh * hd + h * hd;
                            for i in 0..half {
                                let f = pos / theta.powf(2.0 * i as f32 / hd as f32);
                                let (c, sn) = (f.cos(), f.sin());
                                let (a, b) = (m[base + i], m[base + half + i]);
                                m[base + i] = a * c - b * sn;
                                m[base + half + i] = b * c + a * sn;
                            }
                        }
                    }
                };
                rope(&mut q, heads);
                rope(&mut k, kv);
                let mut att = vec![0f32; tokens * heads * hd];
                let scale = 1.0 / (hd as f32).sqrt();
                let group = (heads / kv).max(1);
                let shared = AttnPtr(att.as_mut_ptr());
                let sp = &shared;
                crate::pool::run(tokens.div_ceil(seq) * heads, |job| {
                    let (sq, h) = (job / heads, job % heads);
                    let kh = (h / group).min(kv - 1);
                    let t0 = sq * seq;
                    let t1 = ((sq + 1) * seq).min(tokens);
                    let mut p = vec![0f32; seq];
                    for t in t0..t1 {
                        let qv = &q[t * heads * hd + h * hd..][..hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (j, u) in (t0..=t).enumerate() {
                            let kv_ = &k[u * kv * hd + kh * hd..][..hd];
                            p[j] = qv.iter().zip(kv_).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(p[j]);
                        }
                        let n = t - t0 + 1;
                        let mut z = 0f32;
                        if mx.is_finite() {
                            p[..n].iter_mut().for_each(|v| {
                                *v = (*v - mx).exp();
                                z += *v;
                            });
                        }
                        let out = unsafe { std::slice::from_raw_parts_mut(sp.0.add(t * heads * hd + h * hd), hd) };
                        out.iter_mut().for_each(|v| *v = 0.0);
                        if z > 0.0 && z.is_finite() {
                            for (j, u) in (t0..=t).enumerate() {
                                let vv = &v[u * kv * hd + kh * hd..][..hd];
                                let wgt = p[j] / z;
                                out.iter_mut().zip(vv).for_each(|(a, b)| *a += wgt * b);
                            }
                        }
                    }
                });
                let mut y = vec![0f32; tokens * hidden];
                sgemm(false, true, tokens, hidden, heads * hd, 1.0, &att, o, 0.0, &mut y);
                y
            }
        }
    }
}

pub(super) struct AttnPtr(*mut f32);
unsafe impl Sync for AttnPtr {}

pub(super) fn awq_block(linears: &[String], shapes: &HashMap<String, Vec<u64>>, read: &dyn Fn(&str) -> Result<Vec<f32>>, config: &Json, seq: usize) -> Option<AwqBlockKind> {
    let pos = |k: &str| linears.iter().position(|n| n.contains(k));
    let first = linears.first()?;
    let cfg = config.get("text_config").unwrap_or(config);
    let hidden = cfg.get("hidden_size").and_then(Json::as_i64)? as usize;
    let _ = first;
    if let (Some(g), Some(u), 2) = (pos("gate_proj."), pos("up_proj."), linears.len()) {
        let down = linears[g].replace("gate_proj.", "down_proj.");
        let inter = *shapes.get(&down)?.get(1)? as usize;
        return Some(AwqBlockKind::Mlp { down: read(&down).ok()?, inter, hidden, at: [g, u] });
    }
    if let (Some(qi), Some(ki), Some(vi), 3) = (pos("q_proj."), pos("k_proj."), pos("v_proj."), linears.len()) {
        let first = &linears[qi];
        let heads = cfg.get("num_attention_heads").and_then(Json::as_i64)? as usize;
        let kv = cfg.get("num_key_value_heads").and_then(Json::as_i64).unwrap_or(heads as i64) as usize;
        let hd = cfg.get("head_dim").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(hidden / heads);
        // Only plain RoPE (no scaling, full rotary width).
        // transformers 5 writes `rope_parameters` ({rope_theta, rope_type}); older configs `rope_scaling`.
        let rp = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling")).filter(|r| !matches!(r, Json::Null));
        let kind = rp.and_then(|r| r.get("rope_type").or_else(|| r.get("type"))).and_then(Json::as_str).unwrap_or("default");
        if kind != "default" || cfg.get("partial_rotary_factor").is_some_and(|p| p.as_f64() != Some(1.0)) {
            return None;
        }
        let theta = cfg.get("rope_theta").or_else(|| rp.and_then(|r| r.get("rope_theta"))).and_then(Json::as_f64).unwrap_or(10000.0) as f32;
        let o = first.replace("q_proj.", "o_proj.");
        if shapes.get(&o.replace(".weight", ".bias")).is_some() {
            return None;
        }
        let b = |n: &String| -> Option<Vec<f32>> {
            let bn = n.replace(".weight", ".bias");
            shapes.contains_key(&bn).then(|| read(&bn).ok()).flatten()
        };
        return Some(AwqBlockKind::Attn { o: read(&o).ok()?, bias: [b(&linears[qi]), b(&linears[ki]), b(&linears[vi])], heads, kv, hd, theta, seq, hidden, at: [qi, ki, vi] });
    }
    None
}

