//! ExecuTorch programs (`.pte`): a FlatBuffer `Program` (file identifier "ET12", schema
//! `executorch/schema/program.fbs`) optionally followed by data segments, located by the
//! extended header "eh00" at byte 8 (header length, program size, segment base offset).
//!
//! Field numbers (vtable slots, from program.fbs):
//! Program: 0 version, 1 execution_plan, 2 constant_buffer, 3 backend_delegate_data, 4 segments,
//! 5 constant_segment, 6 mutable_data_segments, 7 named_data. ExecutionPlan: 0 name, 2 values,
//! 3 inputs, 4 outputs, 5 chains, 6 operators, 7 delegates. Chain: 2 instructions.
//! Instruction: 0 instr_args_type (1 KernelCall, 2 DelegateCall, 3 MoveCall, 4 JumpFalseCall,
//! 5 FreeCall), 1 instr_args. EValue: 0 val_type (1 Null, 2 Int, 3 Bool, 4 Double, 5 Tensor,
//! 6 String, 7 IntList, 8 DoubleList, 9 BoolList, 10 TensorList, 11 OptionalTensorList), 1 val.
//! Tensor: 0 scalar_type, 1 storage_offset, 2 sizes, 3 dim_order, 5 data_buffer_idx, 9 extra_tensor_info.
//!
//! Constant tensors become source tensors; ExecutionPlans lower both portable ATen / edge
//! instructions AND hardware delegate subgraphs (`XnnpackBackend` XN00/XN01/XH00 FlatBuffers
//! and `CoreMLBackend` embedded `.mlmodel` / `.mlpackage` payloads) into ModelDive's executable
//! graph IR, while `VulkanBackend` and other delegates expose structured compile specs and
//! payload header / SPIR-V metadata.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::netbuild::Net;
use super::plain::{Enc, PlainSource};
use crate::codec::flatbuf::{self, Table};
use crate::{bail, obj, Json, Result, Source, Storage};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn sniff(head: &[u8]) -> bool {
    head.get(4..8) == Some(b"ET12")
}

fn scalar(t: u8) -> (Option<Storage>, &'static str) {
    match t {
        0 => (Some(Storage::U8), "uint8"),
        1 => (Some(Storage::I8), "int8"),
        2 => (Some(Storage::I16), "int16"),
        3 => (Some(Storage::I32), "int32"),
        4 => (Some(Storage::I64), "int64"),
        5 => (Some(Storage::F16), "float16"),
        6 => (Some(Storage::F32), "float32"),
        7 => (Some(Storage::F64), "float64"),
        11 => (Some(Storage::Bool), "bool"),
        12 => (Some(Storage::I8), "qint8"),
        13 => (Some(Storage::U8), "quint8"),
        14 => (Some(Storage::I32), "qint32"),
        15 => (Some(Storage::BF16), "bfloat16"),
        16 => (None, "quint4x2"),
        17 => (None, "quint2x4"),
        23 => (Some(Storage::F8E5M2), "float8_e5m2"),
        24 => (Some(Storage::F8E4M3), "float8_e4m3fn"),
        27 => (Some(Storage::U16), "uint16"),
        28 => (Some(Storage::U32), "uint32"),
        29 => (Some(Storage::U64), "uint64"),
        _ => (None, "unknown"),
    }
}

#[derive(Clone, Debug)]
enum EtVal {
    Null,
    Int(i64),
    Bool(bool),
    Double(f64),
    Tensor { shape: Vec<i64>, buf_idx: usize },
    Str(String),
    IntList(Vec<i64>),
    TensorList(Vec<i32>),
}

impl EtVal {
    fn as_i64(&self) -> Option<i64> {
        match self {
            EtVal::Int(v) => Some(*v),
            EtVal::Bool(b) => Some(i64::from(*b)),
            EtVal::Double(d) => Some(*d as i64),
            _ => None,
        }
    }
    fn as_f32(&self) -> Option<f32> {
        match self {
            EtVal::Double(d) => Some(*d as f32),
            EtVal::Int(v) => Some(*v as f32),
            EtVal::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            EtVal::Bool(b) => Some(*b),
            EtVal::Int(v) => Some(*v != 0),
            _ => None,
        }
    }
    fn as_ints(&self) -> Option<Vec<i64>> {
        match self {
            EtVal::IntList(v) => Some(v.clone()),
            EtVal::Int(v) => Some(vec![*v]),
            _ => None,
        }
    }
    fn is_null(&self) -> bool {
        matches!(self, EtVal::Null)
    }
}

fn parse_evalue(v: &Table) -> EtVal {
    let ty = v.u8(0, 0);
    let Some(t) = v.table(1) else { return EtVal::Null };
    match ty {
        1 => EtVal::Null,
        2 => EtVal::Int(t.i64(0, 0)),
        3 => EtVal::Bool(t.bool(0)),
        4 => EtVal::Double(t.f64(0, 0.0)),
        5 => {
            let shape: Vec<i64> = t.i32s(2).into_iter().map(i64::from).collect();
            let buf_idx = t.u32(5, 0) as usize;
            EtVal::Tensor { shape, buf_idx }
        }
        6 => EtVal::Str(t.string(0).unwrap_or_default()),
        7 => EtVal::IntList(t.i64s(0)),
        10 | 11 => EtVal::TensorList(t.i32s(0)),
        _ => EtVal::Null,
    }
}

fn lower_plan(
    plan: &Table,
    ops: &[String],
    buf_names: &HashMap<usize, String>,
    delegates: &[ParsedDelegate],
) -> std::result::Result<Json, String> {
    let raw_vals = plan.tables(2);
    let vals: Vec<EtVal> = raw_vals.iter().map(parse_evalue).collect();

    let mut g = Net::default();
    let mut cur: Vec<Option<String>> = vec![None; vals.len()];
    let mut shapes: Vec<Vec<i64>> = vec![Vec::new(); vals.len()];

    // Bind constant tensors.
    for (vi, ev) in vals.iter().enumerate() {
        if let EtVal::Tensor { shape, buf_idx } = ev {
            shapes[vi] = shape.clone();
            if *buf_idx > 0 {
                let Some(cname) = buf_names.get(buf_idx) else {
                    return Err(format!("constant tensor EValue {vi} (buffer {buf_idx}) is unreadable"));
                };
                cur[vi] = Some(cname.clone());
            }
        }
    }

    // Bind plan inputs.
    let plan_inputs = plan.i32s(3);
    for (ii, &vi_i32) in plan_inputs.iter().enumerate() {
        let vi = usize::try_from(vi_i32).map_err(|_| format!("invalid input EValue index {vi_i32}"))?;
        if vi >= vals.len() {
            return Err(format!("input EValue index {vi} out of range"));
        }
        if cur[vi].is_some() {
            continue;
        }
        let iname = format!("input_{ii}");
        let sh = shapes[vi].clone();
        g.input(&iname, sh);
        cur[vi] = Some(iname);
    }

    // Execute chains of instructions.
    let mut step = 0usize;
    for chain in plan.tables(5) {
        for instr in chain.tables(2) {
            let itype = instr.u8(0, 0);
            let Some(iarg) = instr.table(1) else { continue };
            match itype {
                1 => {
                    // KernelCall: slot 0 = op_index (i32, FlatBuffer default 0), slot 1 = args (i32s)
                    let op_idx = usize::try_from(iarg.i32(0, 0)).map_err(|_| "negative op_index")?;
                    let op_full = ops.get(op_idx).ok_or_else(|| format!("op_index {op_idx} out of range"))?;
                    let args = iarg.i32s(1);
                    lower_kernel(&mut g, op_full, &args, &vals, &mut cur, &shapes, step)?;
                    step += 1;
                }
                2 => {
                    // DelegateCall: slot 0 = delegate_index (i32), slot 1 = args ([i32]: inputs followed by outputs)
                    let didx = usize::try_from(iarg.i32(0, 0)).map_err(|_| "negative delegate_index")?;
                    let args = iarg.i32s(1);
                    let Some(del) = delegates.get(didx) else {
                        return Err(format!("delegate_index {didx} out of range"));
                    };
                    lower_delegate_call(&mut g, del, didx, &args, &mut cur, step)?;
                    step += 1;
                }
                3 => {
                    // MoveCall: slot 0 = move_from (i32, default 0), slot 1 = move_to (i32, default 0)
                    let from = usize::try_from(iarg.i32(0, 0)).map_err(|_| "bad MoveCall from")?;
                    let to = usize::try_from(iarg.i32(1, 0)).map_err(|_| "bad MoveCall to")?;
                    if from >= cur.len() || to >= cur.len() {
                        return Err("MoveCall index out of range".into());
                    }
                    cur[to] = cur[from].clone();
                }
                4 => return Err("dynamic control-flow JumpFalseCall is not lowered".into()),
                5 => {} // FreeCall: no-op in SSA graph
                other => return Err(format!("unknown ExecuTorch instruction type {other}")),
            }
        }
    }

    let plan_outputs = plan.i32s(4);
    if plan_outputs.is_empty() {
        return Err("execution plan declares no outputs".into());
    }
    for &vi_i32 in &plan_outputs {
        let vi = usize::try_from(vi_i32).map_err(|_| format!("invalid output EValue index {vi_i32}"))?;
        let oname = cur.get(vi).and_then(Clone::clone).ok_or_else(|| format!("output EValue {vi} was never produced"))?;
        g.output(&oname);
    }
    if g.inputs.is_empty() {
        return Err("execution plan declares no inputs".into());
    }
    Ok(g.graph())
}

#[allow(clippy::too_many_arguments)]
fn lower_kernel(
    g: &mut Net,
    op_full: &str,
    args: &[i32],
    vals: &[EtVal],
    cur: &mut [Option<String>],
    shapes: &[Vec<i64>],
    step: usize,
) -> std::result::Result<(), String> {
    // Strip overload suffix (`aten::add.out` -> `aten::add`, `edge_ops::...` -> base name).
    let base = op_full.split('.').next().unwrap_or(op_full);
    let get_val = |pos: usize| -> std::result::Result<&EtVal, String> {
        let idx = *args.get(pos).ok_or_else(|| format!("{op_full}: missing arg {pos}"))?;
        let u = usize::try_from(idx).map_err(|_| format!("{op_full}: negative EValue index {idx}"))?;
        vals.get(u).ok_or_else(|| format!("{op_full}: EValue index {u} OOB"))
    };
    let get_tensor = |pos: usize| -> std::result::Result<String, String> {
        let idx = *args.get(pos).ok_or_else(|| format!("{op_full}: missing tensor arg {pos}"))?;
        let u = usize::try_from(idx).map_err(|_| format!("{op_full}: negative tensor index {idx}"))?;
        cur.get(u).and_then(Clone::clone).ok_or_else(|| format!("{op_full}: tensor arg {pos} (EValue {u}) is unset"))
    };
    let get_opt_tensor = |pos: usize| -> Option<String> {
        let idx = *args.get(pos)?;
        let u = usize::try_from(idx).ok()?;
        if vals.get(u).is_some_and(EtVal::is_null) {
            return None;
        }
        cur.get(u).and_then(Clone::clone)
    };
    let rank_of = |pos: usize| -> usize {
        args.get(pos)
            .and_then(|&idx| usize::try_from(idx).ok())
            .and_then(|u| shapes.get(u))
            .map_or(0, Vec::len)
    };
    let set_out = |cur: &mut [Option<String>], pos: usize| -> std::result::Result<String, String> {
        let idx = *args.get(pos).ok_or_else(|| format!("{op_full}: missing out arg {pos}"))?;
        let u = usize::try_from(idx).map_err(|_| format!("{op_full}: negative out index {idx}"))?;
        if u >= cur.len() {
            return Err(format!("{op_full}: out index {u} OOB"));
        }
        let name = format!("v{u}_s{step}");
        cur[u] = Some(name.clone());
        Ok(name)
    };
    let last_pos = args.len().checked_sub(1).ok_or_else(|| format!("{op_full}: no arguments"))?;

    match base {
        "aten::linear" => {
            // (input, weight, bias?, out)
            let x = get_tensor(0)?;
            let w = get_tensor(1)?;
            let bias = if args.len() >= 4 { get_opt_tensor(2) } else { None };
            let out = set_out(cur, last_pos)?;
            let wt = g.temp(&out);
            g.transpose(&w, &[1, 0], &wt);
            if let Some(b) = bias {
                let mm = g.temp(&out);
                g.bin("MatMul", &x, &wt, &mm);
                g.bin("Add", &mm, &b, &out);
            } else {
                g.bin("MatMul", &x, &wt, &out);
            }
        }
        "aten::mm" | "aten::bmm" | "aten::matmul" => {
            let a = get_tensor(0)?;
            let b = get_tensor(1)?;
            let out = set_out(cur, last_pos)?;
            g.bin("MatMul", &a, &b, &out);
        }
        "aten::addmm" => {
            // (self_bias, mat1, mat2, beta, alpha, out)
            let bias = get_tensor(0)?;
            let m1 = get_tensor(1)?;
            let m2 = get_tensor(2)?;
            let beta = if args.len() >= 5 { get_val(3)?.as_f32().unwrap_or(1.0) } else { 1.0 };
            let alpha = if args.len() >= 6 { get_val(4)?.as_f32().unwrap_or(1.0) } else { 1.0 };
            let out = set_out(cur, last_pos)?;
            let mut mm = g.temp(&out);
            g.bin("MatMul", &m1, &m2, &mm);
            if alpha != 1.0 {
                let a_s = g.scalar(alpha);
                let sc = g.temp(&out);
                g.bin("Mul", &mm, &a_s, &sc);
                mm = sc;
            }
            let b_eff = if beta != 1.0 {
                let b_s = g.scalar(beta);
                let sb = g.temp(&out);
                g.bin("Mul", &bias, &b_s, &sb);
                sb
            } else {
                bias
            };
            g.bin("Add", &mm, &b_eff, &out);
        }
        "aten::convolution" => {
            // (input, weight, bias?, stride, padding, dilation, transposed, output_padding, groups, out)
            let x = get_tensor(0)?;
            let w = get_tensor(1)?;
            let bias = get_opt_tensor(2);
            let strides = get_val(3)?.as_ints().unwrap_or_else(|| vec![1, 1]);
            let pads_half = get_val(4)?.as_ints().unwrap_or_else(|| vec![0, 0]);
            let dilations = get_val(5)?.as_ints().unwrap_or_else(|| vec![1, 1]);
            let transposed = get_val(6)?.as_bool().unwrap_or(false);
            let out_pads = get_val(7)?.as_ints().unwrap_or_default();
            let groups = get_val(8)?.as_i64().unwrap_or(1).max(1);
            let out = set_out(cur, last_pos)?;
            let mut pads = pads_half.clone();
            pads.extend_from_slice(&pads_half);
            let mut attrs = obj! {
                "strides" => strides,
                "pads" => pads,
                "dilations" => dilations,
                "group" => groups,
            };
            if transposed && !out_pads.is_empty() && out_pads.iter().any(|&p| p != 0) {
                attrs.insert("output_padding", out_pads);
            }
            let mut ins_vec = vec![x, w];
            if let Some(b) = bias {
                ins_vec.push(b);
            }
            let refs: Vec<&str> = ins_vec.iter().map(String::as_str).collect();
            g.node(if transposed { "ConvTranspose" } else { "Conv" }, &refs, &[&out], attrs);
        }
        "aten::relu" | "aten::relu_" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un("Relu", &x, &out);
        }
        "aten::gelu" => {
            let x = get_tensor(0)?;
            let approx = if args.len() >= 3 {
                match get_val(1).ok() {
                    Some(EtVal::Str(s)) => s.clone(),
                    _ => String::new(),
                }
            } else {
                String::new()
            };
            let out = set_out(cur, last_pos)?;
            let mut attrs = Json::object();
            if approx == "tanh" {
                attrs.insert("approximate", "tanh");
            }
            g.node("Gelu", &[&x], &[&out], attrs);
        }
        "aten::silu" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un("Swish", &x, &out);
        }
        "aten::sigmoid" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un("Sigmoid", &x, &out);
        }
        "aten::tanh" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un("Tanh", &x, &out);
        }
        "aten::hardtanh" => {
            let x = get_tensor(0)?;
            let lo = get_val(1)?.as_f32().unwrap_or(-1.0);
            let hi = get_val(2)?.as_f32().unwrap_or(1.0);
            let out = set_out(cur, last_pos)?;
            g.clip(&x, &out, lo, hi);
        }
        "aten::leaky_relu" => {
            let x = get_tensor(0)?;
            let slope = if args.len() >= 3 { get_val(1)?.as_f32().unwrap_or(0.01) } else { 0.01 };
            let out = set_out(cur, last_pos)?;
            g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => slope });
        }
        "aten::neg" | "aten::abs" | "aten::exp" | "aten::log" | "aten::sqrt" | "aten::sin" | "aten::cos" | "aten::erf" | "aten::floor" | "aten::ceil" => {
            let onnx = match base {
                "aten::neg" => "Neg",
                "aten::abs" => "Abs",
                "aten::exp" => "Exp",
                "aten::log" => "Log",
                "aten::sqrt" => "Sqrt",
                "aten::sin" => "Sin",
                "aten::cos" => "Cos",
                "aten::erf" => "Erf",
                "aten::floor" => "Floor",
                _ => "Ceil",
            };
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un(onnx, &x, &out);
        }
        "aten::rsqrt" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            let sq = g.temp(&out);
            g.un("Sqrt", &x, &sq);
            g.un("Reciprocal", &sq, &out);
        }
        "aten::_softmax" | "aten::softmax" | "aten::_log_softmax" | "aten::log_softmax" => {
            let x = get_tensor(0)?;
            let dim = get_val(1)?.as_i64().unwrap_or(-1);
            let out = set_out(cur, last_pos)?;
            let op = if base.contains("log_softmax") { "LogSoftmax" } else { "Softmax" };
            g.node(op, &[&x], &[&out], obj! { "axis" => dim });
        }
        "aten::native_layer_norm" => {
            // (input, normalized_shape, weight?, bias?, eps, out, mean_out, rstd_out)
            let x = get_tensor(0)?;
            let norm_shape = get_val(1)?.as_ints().unwrap_or_else(|| vec![1]);
            let w = get_opt_tensor(2);
            let b = get_opt_tensor(3);
            let eps = get_val(4)?.as_f32().unwrap_or(1e-5);
            let out_pos = if args.len() >= 8 { 5 } else { last_pos };
            let out = set_out(cur, out_pos)?;
            let axis = -(norm_shape.len() as i64);
            let mut ins_vec = vec![x];
            if let Some(wn) = w {
                ins_vec.push(wn);
                if let Some(bn) = b {
                    ins_vec.push(bn);
                }
            } else if let Some(bn) = b {
                ins_vec.push(String::new());
                ins_vec.push(bn);
            }
            let refs: Vec<&str> = ins_vec.iter().map(String::as_str).collect();
            g.node("LayerNormalization", &refs, &[&out], obj! { "axis" => axis, "epsilon" => eps });
        }
        "aten::native_batch_norm_legit_no_training" | "aten::_native_batch_norm_legit_no_training" => {
            // (x, weight?, bias?, mean, var, momentum, eps, out, save_mean, save_invstd)
            let x = get_tensor(0)?;
            let w = get_opt_tensor(1);
            let b = get_opt_tensor(2);
            let mean = get_tensor(3)?;
            let var = get_tensor(4)?;
            let eps = get_val(6)?.as_f32().unwrap_or(1e-5);
            let out_pos = if args.len() >= 10 { 7 } else { last_pos };
            let out = set_out(cur, out_pos)?;
            let c_len = args
                .get(3)
                .and_then(|&idx| usize::try_from(idx).ok())
                .and_then(|u| shapes.get(u))
                .and_then(|s| s.first().copied())
                .unwrap_or(1);
            let wn = w.unwrap_or_else(|| g.constant(&out, vec![c_len], vec![1.0; c_len.max(1) as usize]));
            let bn = b.unwrap_or_else(|| g.constant(&out, vec![c_len], vec![0.0; c_len.max(1) as usize]));
            g.node("BatchNormalization", &[&x, &wn, &bn, &mean, &var], &[&out], obj! { "epsilon" => eps });
        }
        "aten::add" | "aten::sub" | "aten::mul" | "aten::div" | "aten::pow" | "aten::maximum" | "aten::minimum" => {
            let a = get_tensor(0)?;
            let b = match get_opt_tensor(1) {
                Some(t) => t,
                None => {
                    let sv = get_val(1)?.as_f32().ok_or_else(|| format!("{op_full}: missing second operand"))?;
                    g.scalar(sv)
                }
            };
            let out = set_out(cur, last_pos)?;
            let alpha = if matches!(base, "aten::add" | "aten::sub") && args.len() >= 4 {
                get_val(2).ok().and_then(EtVal::as_f32).unwrap_or(1.0)
            } else {
                1.0
            };
            let b_eff = if alpha != 1.0 {
                let s = g.scalar(alpha);
                let sb = g.temp(&out);
                g.bin("Mul", &b, &s, &sb);
                sb
            } else {
                b
            };
            let onnx = match base {
                "aten::add" => "Add",
                "aten::sub" => "Sub",
                "aten::mul" => "Mul",
                "aten::div" => "Div",
                "aten::pow" => "Pow",
                "aten::maximum" => "Max",
                _ => "Min",
            };
            g.bin(onnx, &a, &b_eff, &out);
        }
        "aten::clamp" => {
            let x = get_tensor(0)?;
            let lo = get_val(1).ok().and_then(EtVal::as_f32).unwrap_or(f32::NEG_INFINITY);
            let hi = if args.len() >= 4 { get_val(2).ok().and_then(EtVal::as_f32).unwrap_or(f32::INFINITY) } else { f32::INFINITY };
            let out = set_out(cur, last_pos)?;
            g.clip(&x, &out, lo, hi);
        }
        "aten::view_copy" | "aten::view" | "aten::_unsafe_view" | "aten::reshape" | "executorch_prim::et_view" => {
            let x = get_tensor(0)?;
            let shape = get_val(1)?.as_ints().ok_or_else(|| format!("{op_full}: missing shape IntList"))?;
            let out = set_out(cur, last_pos)?;
            g.reshape(&x, &shape, &out);
        }
        "aten::permute_copy" | "aten::permute" => {
            let x = get_tensor(0)?;
            let perm = get_val(1)?.as_ints().ok_or_else(|| format!("{op_full}: missing perm IntList"))?;
            let out = set_out(cur, last_pos)?;
            g.transpose(&x, &perm, &out);
        }
        "aten::transpose_copy" | "aten::transpose" => {
            let x = get_tensor(0)?;
            let r = rank_of(0);
            if r == 0 {
                return Err(format!("{op_full}: unknown input rank for transpose"));
            }
            let fix = |d: i64| -> usize { (if d < 0 { d + r as i64 } else { d }).clamp(0, r as i64 - 1) as usize };
            let d0 = fix(get_val(1)?.as_i64().unwrap_or(0));
            let d1 = fix(get_val(2)?.as_i64().unwrap_or(1));
            let mut perm: Vec<i64> = (0..r as i64).collect();
            perm.swap(d0, d1);
            let out = set_out(cur, last_pos)?;
            g.transpose(&x, &perm, &out);
        }
        "aten::t_copy" | "aten::t" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.transpose(&x, &[1, 0], &out);
        }
        "aten::cat" => {
            // (TensorList, dim, out)
            let EtVal::TensorList(list) = get_val(0)? else {
                return Err(format!("{op_full}: arg 0 is not a TensorList"));
            };
            let dim = if args.len() >= 3 { get_val(1)?.as_i64().unwrap_or(0) } else { 0 };
            let mut parts = Vec::with_capacity(list.len());
            for &vi in list {
                let u = usize::try_from(vi).map_err(|_| format!("{op_full}: negative cat EValue"))?;
                let nm = cur.get(u).and_then(Clone::clone).ok_or_else(|| format!("{op_full}: cat EValue {u} unset"))?;
                parts.push(nm);
            }
            let out = set_out(cur, last_pos)?;
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => dim });
        }
        "aten::slice_copy" | "aten::slice" => {
            // (x, dim, start?, end?, step, out)
            let x = get_tensor(0)?;
            let dim = get_val(1)?.as_i64().unwrap_or(0);
            let start = get_val(2).ok().and_then(EtVal::as_i64).unwrap_or(0);
            let end = get_val(3).ok().and_then(EtVal::as_i64).unwrap_or(i64::MAX / 2);
            let step_v = if args.len() >= 6 { get_val(4).ok().and_then(EtVal::as_i64).unwrap_or(1) } else { 1 };
            let out = set_out(cur, last_pos)?;
            let (s_t, e_t, a_t, st_t) = (g.ints(&[start]), g.ints(&[end]), g.ints(&[dim]), g.ints(&[step_v]));
            g.node("Slice", &[&x, &s_t, &e_t, &a_t, &st_t], &[&out], Json::object());
        }
        "aten::select_copy" | "aten::select" => {
            let x = get_tensor(0)?;
            let dim = get_val(1)?.as_i64().unwrap_or(0);
            let index = get_val(2)?.as_i64().unwrap_or(0);
            let out = set_out(cur, last_pos)?;
            let idx_t = g.constant(&out, vec![], vec![index as f32]);
            g.node("Gather", &[&x, &idx_t], &[&out], obj! { "axis" => dim });
        }
        "aten::squeeze_copy" | "aten::squeeze" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            if args.len() >= 3 {
                if let Some(dims) = get_val(1).ok().and_then(EtVal::as_ints) {
                    let a = g.ints(&dims);
                    g.bin("Squeeze", &x, &a, &out);
                    return Ok(());
                }
            }
            g.un("Squeeze", &x, &out);
        }
        "aten::unsqueeze_copy" | "aten::unsqueeze" => {
            let x = get_tensor(0)?;
            let dim = get_val(1)?.as_i64().unwrap_or(0);
            let out = set_out(cur, last_pos)?;
            let a = g.ints(&[dim]);
            g.bin("Unsqueeze", &x, &a, &out);
        }
        "aten::expand_copy" | "aten::expand" => {
            let x = get_tensor(0)?;
            let sizes = get_val(1)?.as_ints().ok_or_else(|| format!("{op_full}: missing expand sizes"))?;
            let out = set_out(cur, last_pos)?;
            let sh = g.ints(&sizes);
            g.bin("Expand", &x, &sh, &out);
        }
        "aten::embedding" => {
            // (weight, indices, padding_idx?, scale_grad?, sparse?, out)
            let w = get_tensor(0)?;
            let idx = get_tensor(1)?;
            let out = set_out(cur, last_pos)?;
            g.node("Gather", &[&w, &idx], &[&out], obj! { "axis" => 0 });
        }
        "aten::mean" | "aten::sum" | "aten::amax" | "aten::amin" => {
            let x = get_tensor(0)?;
            let dims = if args.len() >= 3 { get_val(1).ok().and_then(EtVal::as_ints) } else { None };
            let keepdim = if args.len() >= 4 { i64::from(get_val(2).ok().and_then(EtVal::as_bool).unwrap_or(false)) } else { 0 };
            let out = set_out(cur, last_pos)?;
            let onnx = match base {
                "aten::mean" => "ReduceMean",
                "aten::sum" => "ReduceSum",
                "aten::amax" => "ReduceMax",
                _ => "ReduceMin",
            };
            if let Some(ax) = dims.filter(|v| !v.is_empty()) {
                let ax_t = g.ints(&ax);
                g.node(onnx, &[&x, &ax_t], &[&out], obj! { "keepdims" => keepdim });
            } else {
                g.node(onnx, &[&x], &[&out], obj! { "keepdims" => keepdim });
            }
        }
        "aten::max_pool2d_with_indices" => {
            // (x, kernel_size, stride, padding, dilation, ceil_mode, out, indices)
            let x = get_tensor(0)?;
            let k = get_val(1)?.as_ints().unwrap_or_else(|| vec![2, 2]);
            let s_raw = get_val(2)?.as_ints().unwrap_or_default();
            let s = if s_raw.is_empty() { k.clone() } else { s_raw };
            let p_half = get_val(3)?.as_ints().unwrap_or_else(|| vec![0, 0]);
            let mut pads = p_half.clone();
            pads.extend_from_slice(&p_half);
            let ceil_mode = i64::from(get_val(5).ok().and_then(EtVal::as_bool).unwrap_or(false));
            let out_pos = if args.len() >= 8 { 6 } else { last_pos };
            let out = set_out(cur, out_pos)?;
            g.node("MaxPool", &[&x], &[&out], obj! { "kernel_shape" => k, "strides" => s, "pads" => pads, "ceil_mode" => ceil_mode });
        }
        "aten::avg_pool2d" => {
            // (x, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, out)
            let x = get_tensor(0)?;
            let k = get_val(1)?.as_ints().unwrap_or_else(|| vec![2, 2]);
            let s_raw = get_val(2)?.as_ints().unwrap_or_default();
            let s = if s_raw.is_empty() { k.clone() } else { s_raw };
            let p_half = get_val(3)?.as_ints().unwrap_or_else(|| vec![0, 0]);
            let mut pads = p_half.clone();
            pads.extend_from_slice(&p_half);
            let ceil_mode = i64::from(get_val(4).ok().and_then(EtVal::as_bool).unwrap_or(false));
            let inc_pad = i64::from(get_val(5).ok().and_then(EtVal::as_bool).unwrap_or(true));
            let out = set_out(cur, last_pos)?;
            g.node("AveragePool", &[&x], &[&out], obj! { "kernel_shape" => k, "strides" => s, "pads" => pads, "ceil_mode" => ceil_mode, "count_include_pad" => inc_pad });
        }
        "aten::adaptive_avg_pool2d" => {
            let x = get_tensor(0)?;
            let sz = get_val(1)?.as_ints().unwrap_or_else(|| vec![1, 1]);
            let out = set_out(cur, last_pos)?;
            g.node("AdaptivePool", &[&x], &[&out], obj! { "output_size" => sz, "max" => 0i64 });
        }
        "aten::where" => {
            let c = get_tensor(0)?;
            let x = get_tensor(1)?;
            let y = get_tensor(2)?;
            let out = set_out(cur, last_pos)?;
            g.node("Where", &[&c, &x, &y], &[&out], Json::object());
        }
        "aten::clone" | "aten::alias_copy" | "aten::_to_copy" | "aten::to_copy" | "aten::contiguous" | "aten::detach_copy" | "aten::dropout" | "dim_order_ops::_to_dim_order_copy" => {
            let x = get_tensor(0)?;
            let out = set_out(cur, last_pos)?;
            g.un("Identity", &x, &out);
        }
        _ => return Err(format!("ExecuTorch operator {op_full} is not lowered yet")),
    }
    Ok(())
}

// ---------------------------------------------------------------- hardware delegates

enum DelegatePayload {
    Xnnpack(XnnGraphParsed),
    CoreMl(CoreMlParsed),
    Opaque(String),
}

struct ParsedDelegate {
    backend: String,
    meta: Json,
    payload: DelegatePayload,
}

#[derive(Clone)]
struct XnnValInfo {
    dims: Vec<i64>,
    const_tensor: Option<String>,
    /// Optional per-tensor quantization `(scale, zero_point)` for dequantizing int8/uint8 weights.
    quant_scale: Option<f32>,
    quant_zp: i32,
}

struct XnnNodeSpec {
    kind: u8,
    /// Table fields captured directly so we don't keep lifetimes tied to the temporary payload slice.
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
    u4: u32,
    u5: u32,
    u6: u32,
    u7: u32,
    u8_: u32,
    u9: u32,
    u10: u32,
    u11: u32,
    u12: u32,
    u13: u32,
    u14: u32,
    u15: u32,
    u16_: u32,
    u17: u32,
    u18: u32,
    f0: f32,
    f2: f32,
    v0: Vec<u32>,
    v1: Vec<u32>,
    v2: Vec<u32>,
    out_min: Option<f32>,
    out_max: Option<f32>,
}

struct XnnGraphParsed {
    input_ids: Vec<u32>,
    output_ids: Vec<u32>,
    vals: HashMap<u32, XnnValInfo>,
    nodes: Vec<XnnNodeSpec>,
}

struct CoreMlParsed {
    graph: Json,
    /// Inline constant tensors (name, shape, float values) extracted from the Core ML model.
    consts: Vec<(String, Vec<i64>, Vec<f32>)>,
}

fn xnn_datatype(dt: u8) -> (Option<Storage>, &'static str) {
    match dt {
        1 | 13 => (Some(Storage::F32), "float32"),
        2 => (Some(Storage::F16), "float16"),
        3 | 6 | 9 => (Some(Storage::I8), "int8"),
        4 => (Some(Storage::U8), "uint8"),
        5 | 7 | 11 => (Some(Storage::I32), "int32"),
        8 | 10 => (None, "int4"),
        12 => (Some(Storage::BF16), "bfloat16"),
        _ => (None, "unknown"),
    }
}

fn xnn_op_name(kind: u8) -> &'static str {
    match kind {
        1 => "XNNAdd",
        2 => "XNNFullyConnected",
        3 => "XNNSoftmax",
        4 => "XNNSigmoid",
        5 => "XNNStaticTranspose",
        6 => "XNNClamp",
        7 => "XNNConv2d",
        8 => "XNNDiv",
        9 => "XNNStaticResizeBilinear2D",
        10 => "XNNStaticConstantPad",
        11 => "XNNAvgPooling2d",
        12 => "XNNMinimum",
        13 => "XNNDepthwiseConv2d",
        14 => "XNNMaxPooling2d",
        15 => "XNNMultiply",
        16 => "XNNSubtract",
        17 => "XNNFloor",
        18 => "XNNConvert",
        19 => "XNNGlobalAvgPooling2d",
        20 => "XNNStaticReshape",
        21 => "XNNArgMaxPooling2d",
        22 => "XNNSquareRoot",
        23 => "XNNCeiling",
        24 => "XNNHardswish",
        25 => "XNNLeakyReLU",
        26 => "XNNMaximum",
        27 => "XNNNegate",
        28 => "XNNSquare",
        29 => "XNNELU",
        30 => "XNNAbs",
        31 => "XNNPReLU",
        32 => "XNNConcatenate2",
        33 => "XNNConcatenate3",
        34 => "XNNConcatenate4",
        35 => "XNNStaticSlice",
        36 => "XNNScaledDotProductAttention",
        37 => "XNNBatchMatrixMultiply",
        38 => "XNNConcatenate5",
        39 => "XNNConvTranspose2d",
        40 => "XNNReciprocalSquareRoot",
        41 => "XNNLog",
        42 => "XNNGelu",
        43 => "XNNTanh",
        44 => "XNNExp",
        45 => "XNNSin",
        46 => "XNNCopy",
        47 => "XNNCos",
        48 => "XNNApproxGelu",
        _ => "XNNUnknown",
    }
}

/// Parse XNNPACK delegate header (`XH00` 24-byte header, padded 30-byte `XH00`/`XN00`/`XN01` header,
/// or bare FlatBuffer with `XN00`/`XN01` file identifier). Returns `(fb_slice, cd_base_rel)`.
fn split_xnn_payload(payload: &[u8]) -> Option<(&[u8], usize, &'static str)> {
    let u32_le = |off: usize| -> Option<usize> {
        Some(u32::from_le_bytes(payload.get(off..off + 4)?.try_into().ok()?) as usize)
    };
    let u64_le = |off: usize| -> Option<usize> {
        usize::try_from(u64::from_le_bytes(payload.get(off..off + 8)?.try_into().ok()?)).ok()
    };
    // Variant A: 24-byte XH00 header at byte 0 (`XH00`, fb_off u32, fb_sz u32, cd_off u32, cd_sz u64).
    if payload.len() >= 24 && &payload[0..4] == b"XH00" {
        let fb_off = u32_le(4)?;
        let fb_sz = u32_le(8)?;
        let cd_off = u32_le(12)?;
        let cd_sz = u64_le(16)?;
        let fb_end = fb_off.checked_add(fb_sz)?;
        let cd_end = cd_off.checked_add(cd_sz)?;
        if fb_end <= payload.len() && cd_end <= payload.len() && fb_sz >= 8 {
            return Some((&payload[fb_off..fb_end], cd_off, "XNNHeader (XH00)"));
        }
    }
    // Variant B: 30-byte padded header (`[0,0,0,0]`, magic `XH00`/`XN00`/`XN01`, u16 hdr_sz, u32 fb_off, u32 fb_sz, u32 cd_off, u64 cd_sz).
    if payload.len() >= 30 && &payload[0..4] == b"\0\0\0\0" && matches!(&payload[4..8], b"XH00" | b"XN00" | b"XN01") {
        let fb_off = u32_le(10)?;
        let fb_sz = u32_le(14)?;
        let cd_off = u32_le(18)?;
        let cd_sz = u64_le(22)?;
        let fb_end = fb_off.checked_add(fb_sz)?;
        let cd_end = cd_off.checked_add(cd_sz)?;
        if fb_end <= payload.len() && cd_end <= payload.len() && fb_sz >= 8 {
            return Some((&payload[fb_off..fb_end], cd_off, "XNNHeader (extended)"));
        }
    }
    // Variant C: bare FlatBuffer with identifier `XN00` or `XN01`.
    if payload.len() >= 12 && matches!(flatbuf::identifier(payload), Some(b"XN00" | b"XN01")) {
        return Some((payload, 0, "XNNGraph FlatBuffer"));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn parse_xnnpack_delegate(
    payload: &[u8],
    payload_file_off: u64,
    pname: &str,
    didx: usize,
    named_data: &HashMap<String, (u64, u64)>,
    src: &mut PlainSource,
) -> std::result::Result<(XnnGraphParsed, Json), String> {
    let Some((fb_slice, cd_base_rel, container)) = split_xnn_payload(payload) else {
        return Err("XNNPACK delegate payload does not have a recognized XH00/XN00/XN01 header".into());
    };
    let Some(root) = flatbuf::root(fb_slice) else {
        return Err("corrupt XNNGraph FlatBuffer".into());
    };
    let version = root.string(0).unwrap_or_default();
    let xnodes_fb = root.tables(1);
    let xvalues_fb = root.tables(2);
    let input_ids: Vec<u32> = root.i32s(4).into_iter().map(|v| v as u32).collect();
    let output_ids: Vec<u32> = root.i32s(5).into_iter().map(|v| v as u32).collect();
    let inline_bufs = root.tables(6);
    let const_data = root.tables(8);
    let fb_rel = fb_slice.as_ptr() as usize - payload.as_ptr() as usize;

    let mut vals: HashMap<u32, XnnValInfo> = HashMap::with_capacity(xvalues_fb.len());
    for (vi, xv) in xvalues_fb.iter().enumerate() {
        let vtype = xv.u8(0, 0);
        let Some(inner) = xv.table(1) else { continue };
        let (tv, q_scale, q_zp) = match vtype {
            1 => (inner, None, 0),
            2 => {
                let Some(t) = inner.table(0) else { continue };
                let qtype = inner.u8(1, 0);
                let (sc, zp) = if qtype == 1 {
                    inner.table(2).map_or((None, 0), |q| (Some(q.f32(0, 1.0)), q.i32(1, 0)))
                } else {
                    (None, 0)
                };
                (t, sc, zp)
            }
            _ => continue,
        };
        let (st, dname) = xnn_datatype(tv.u8(0, 0));
        let dims_u32: Vec<u32> = tv.i32s(2).into_iter().map(|v| v as u32).collect();
        let dims_i64: Vec<i64> = dims_u32.iter().map(|&d| i64::from(d)).collect();
        let dims_u64: Vec<u64> = dims_u32.iter().map(|&d| u64::from(d)).collect();
        let cbuf_idx = tv.u32(3, 0) as usize;
        let id_out = if tv.has(6) { tv.u32(6, vi as u32) } else { vi as u32 };

        let mut const_tensor = None;
        if cbuf_idx > 0 {
            let tname = format!("{pname}/xnn_d{didx}_v{id_out}");
            // Resolve constant data offset: ConstantDataOffset (slot 8) -> named_data or cd_base_rel + offset, else deprecated inline Buffer (slot 6).
            let file_off = if let Some(cdo) = const_data.get(cbuf_idx) {
                let named_key = cdo.string(2).unwrap_or_default();
                if !named_key.is_empty() {
                    named_data.get(&named_key).map(|&(o, _)| o)
                } else {
                    let rel = cdo.u64(0, 0);
                    let sz = cdo.u64(1, 0);
                    let local_end = (cd_base_rel as u64).checked_add(rel).and_then(|o| o.checked_add(sz));
                    if local_end.is_some_and(|e| e <= payload.len() as u64) {
                        payload_file_off.checked_add(cd_base_rel as u64).and_then(|o| o.checked_add(rel))
                    } else {
                        None
                    }
                }
            } else if let Some(buf_t) = inline_bufs.get(cbuf_idx) {
                buf_t.bytes(0).and_then(|s| {
                    let s_off = s.as_ptr() as usize - fb_slice.as_ptr() as usize;
                    payload_file_off.checked_add((fb_rel + s_off) as u64)
                })
            } else {
                None
            };
            match (st, file_off) {
                (Some(s), Some(off)) => {
                    src.add(tname.clone(), dims_u64, Enc::Plain(s), off);
                    const_tensor = Some(tname);
                }
                (None, _) => {
                    src.add_note(tname, dims_u64, dname, 0, "XNNPACK packed quantized constant");
                }
                (_, None) => {
                    let numel: u64 = dims_u64.iter().product();
                    src.add_note(tname, dims_u64, dname, numel, "XNNPACK constant buffer offset missing");
                }
            }
        }
        vals.insert(id_out, XnnValInfo { dims: dims_i64, const_tensor, quant_scale: q_scale, quant_zp: q_zp });
    }

    let mut nodes = Vec::with_capacity(xnodes_fb.len());
    let mut op_counts: Vec<(&'static str, u64)> = Vec::new();
    for xn in xnodes_fb {
        let kind = xn.u8(0, 0);
        let Some(t) = xn.table(1) else { continue };
        let oname = xnn_op_name(kind);
        match op_counts.iter_mut().find(|(n, _)| *n == oname) {
            Some(e) => e.1 += 1,
            None => op_counts.push((oname, 1)),
        }
        let (out_min, out_max) = xn.table(3).map_or((None, None), |mm| {
            let mn = if mm.has(0) { Some(mm.f32(0, f32::NEG_INFINITY)) } else { None };
            let mx = if mm.has(1) { Some(mm.f32(1, f32::INFINITY)) } else { None };
            (mn, mx)
        });
        let u32_vec = |slot: usize| -> Vec<u32> { t.i32s(slot).into_iter().map(|v| v as u32).collect() };
        nodes.push(XnnNodeSpec {
            kind,
            u0: t.u32(0, 0),
            u1: t.u32(1, 0),
            u2: t.u32(2, 0),
            u3: t.u32(3, 0),
            u4: t.u32(4, 0),
            u5: t.u32(5, 0),
            u6: t.u32(6, 0),
            u7: t.u32(7, 0),
            u8_: t.u32(8, 0),
            u9: t.u32(9, 0),
            u10: t.u32(10, 0),
            u11: t.u32(11, 0),
            u12: t.u32(12, 0),
            u13: t.u32(13, 0),
            u14: t.u32(14, 0),
            u15: t.u32(15, 0),
            u16_: t.u32(16, 0),
            u17: t.u32(17, u32::MAX),
            u18: t.u32(18, 0),
            f0: t.f32(0, 0.0),
            f2: t.f32(2, 0.0),
            v0: if matches!(kind, 10) { u32_vec(0) } else { Vec::new() },
            v1: if matches!(kind, 5 | 10 | 20 | 35) { u32_vec(1) } else { Vec::new() },
            v2: if matches!(kind, 35) { u32_vec(2) } else { Vec::new() },
            out_min,
            out_max,
        });
    }
    let mut ops_j = Json::object();
    for (n, c) in op_counts {
        ops_j.insert(n, c);
    }
    let info = obj! {
        "payload_format" => container,
        "version" => version,
        "xnodes" => nodes.len() as u64,
        "xvalues" => vals.len() as u64,
        "inputs" => input_ids.len() as u64,
        "outputs" => output_ids.len() as u64,
        "constant_buffers" => const_data.len().max(inline_bufs.len()) as u64,
        "operators" => ops_j,
    };
    Ok((XnnGraphParsed { input_ids, output_ids, vals, nodes }, info))
}

fn lower_xnnpack(
    g: &mut Net,
    xg: &XnnGraphParsed,
    didx: usize,
    args: &[i32],
    cur: &mut [Option<String>],
    step: usize,
) -> std::result::Result<(), String> {
    let n_in = xg.input_ids.len();
    let n_out = xg.output_ids.len();
    if args.len() < n_in + n_out {
        return Err(format!("XnnpackBackend delegate {didx}: expected {} args ({n_in} in + {n_out} out), got {}", n_in + n_out, args.len()));
    }
    let mut vmap: HashMap<u32, String> = HashMap::new();
    // Register constant tensors (dequantizing per-tensor quantized constants on the fly when needed).
    for (&vid, info) in &xg.vals {
        if let Some(cname) = &info.const_tensor {
            if let Some(sc) = info.quant_scale {
                let mut t = cname.clone();
                if info.quant_zp != 0 {
                    let zp = g.scalar(info.quant_zp as f32);
                    let sub = g.temp(&format!("xnn_dq_{vid}"));
                    g.bin("Sub", &t, &zp, &sub);
                    t = sub;
                }
                let s_t = g.scalar(sc);
                let dq = g.temp(&format!("xnn_dq_{vid}"));
                g.bin("Mul", &t, &s_t, &dq);
                vmap.insert(vid, dq);
            } else {
                vmap.insert(vid, cname.clone());
            }
        }
    }
    // Bind delegate inputs.
    for (i, &xid) in xg.input_ids.iter().enumerate() {
        let ev = usize::try_from(args[i]).map_err(|_| "negative XNNPACK input EValue")?;
        let name = cur.get(ev).and_then(Clone::clone).ok_or_else(|| format!("XnnpackBackend input {i} (EValue {ev}) is unset"))?;
        vmap.insert(xid, name);
    }

    let get_v = |vmap: &HashMap<u32, String>, id: u32, op: &str| -> std::result::Result<String, String> {
        vmap.get(&id).cloned().ok_or_else(|| format!("XnnpackBackend {op}: value id {id} is unset"))
    };

    for (ni, n) in xg.nodes.iter().enumerate() {
        let op = xnn_op_name(n.kind);
        let mk_out = |oid: u32| format!("xnn_d{didx}_s{step}_n{ni}_v{oid}");
        let has_fuse_clamp = n.kind != 6
            && (n.out_min.is_some_and(|v| v.is_finite() && v > -1e37) || n.out_max.is_some_and(|v| v.is_finite() && v < 1e37));
        let emit_clamp = |g: &mut Net, src_t: &str, dst_t: &str| {
            let lo = n.out_min.unwrap_or(f32::NEG_INFINITY);
            let hi = n.out_max.unwrap_or(f32::INFINITY);
            g.clip(src_t, dst_t, lo, hi);
        };
        let finish = |vmap: &mut HashMap<u32, String>, g: &mut Net, oid: u32, raw_out: String| {
            if has_fuse_clamp {
                let final_out = mk_out(oid);
                emit_clamp(g, &raw_out, &final_out);
                vmap.insert(oid, final_out);
            } else {
                vmap.insert(oid, raw_out);
            }
        };
        let target_name = |g: &mut Net, oid: u32| -> String {
            if has_fuse_clamp { g.temp(&format!("xnn_pre_{oid}")) } else { mk_out(oid) }
        };

        match n.kind {
            // Binary 2x1 ops: u0=in1, u1=in2, u2=out, u3=flags
            1 | 8 | 12 | 15 | 16 | 26 | 31 => {
                let a = get_v(&vmap, n.u0, op)?;
                let b = get_v(&vmap, n.u1, op)?;
                let out = target_name(g, n.u2);
                let onnx = match n.kind {
                    1 => "Add",
                    8 => "Div",
                    12 => "Min",
                    15 => "Mul",
                    16 => "Sub",
                    26 => "Max",
                    _ => "PRelu",
                };
                g.bin(onnx, &a, &b, &out);
                finish(&mut vmap, g, n.u2, out);
            }
            // Unary 1x1 ops: u0=in, u1=out, u2=flags
            3 | 4 | 6 | 17 | 18 | 22 | 23 | 24 | 27 | 28 | 30 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 => {
                let x = get_v(&vmap, n.u0, op)?;
                let out = target_name(g, n.u1);
                match n.kind {
                    3 => g.node("Softmax", &[&x], &[&out], obj! { "axis" => -1i64 }),
                    4 => g.un("Sigmoid", &x, &out),
                    6 => emit_clamp(g, &x, &out),
                    17 => g.un("Floor", &x, &out),
                    18 | 46 => g.un("Identity", &x, &out),
                    22 => g.un("Sqrt", &x, &out),
                    23 => g.un("Ceil", &x, &out),
                    24 => g.un("HardSwish", &x, &out),
                    27 => g.un("Neg", &x, &out),
                    28 => g.bin("Mul", &x, &x, &out),
                    30 => g.un("Abs", &x, &out),
                    40 => {
                        let sq = g.temp(&out);
                        g.un("Sqrt", &x, &sq);
                        g.un("Reciprocal", &sq, &out);
                    }
                    41 => g.un("Log", &x, &out),
                    42 | 48 => g.un("Gelu", &x, &out),
                    43 => g.un("Tanh", &x, &out),
                    44 => g.un("Exp", &x, &out),
                    45 => g.un("Sin", &x, &out),
                    47 => g.un("Cos", &x, &out),
                    _ => unreachable!(),
                }
                finish(&mut vmap, g, n.u1, out);
            }
            // XNNFullyConnected: u0=in1, u1=filter, u2=bias, u3=out, u4=flags
            2 => {
                let x = get_v(&vmap, n.u0, op)?;
                let w = get_v(&vmap, n.u1, op)?;
                let bias = if n.u2 != u32::MAX { vmap.get(&n.u2).cloned() } else { None };
                let out = target_name(g, n.u3);
                let w_eff = if n.u4 & 1 == 0 {
                    let wt = g.temp(&out);
                    g.transpose(&w, &[1, 0], &wt);
                    wt
                } else {
                    w
                };
                if let Some(b) = bias {
                    let mm = g.temp(&out);
                    g.bin("MatMul", &x, &w_eff, &mm);
                    g.bin("Add", &mm, &b, &out);
                } else {
                    g.bin("MatMul", &x, &w_eff, &out);
                }
                finish(&mut vmap, g, n.u3, out);
            }
            // XNNStaticTranspose: u0=num_dims, v1=perm, u2=in, u3=out
            5 => {
                let x = get_v(&vmap, n.u2, op)?;
                let out = target_name(g, n.u3);
                let perm: Vec<i64> = n.v1.iter().map(|&d| i64::from(d)).collect();
                g.transpose(&x, &perm, &out);
                finish(&mut vmap, g, n.u3, out);
            }
            // XNNConv2d (7), XNNDepthwiseConv2d (13), XNNConvTranspose2d (39) — NHWC tensors!
            7 | 13 | 39 => {
                let x = get_v(&vmap, n.u15, op)?;
                let w = get_v(&vmap, n.u16_, op)?;
                let bias = if n.u17 != u32::MAX { vmap.get(&n.u17).cloned() } else { None };
                let out = target_name(g, n.u18);
                let x_nchw = g.temp(&out);
                g.transpose(&x, &[0, 3, 1, 2], &x_nchw);
                let w_conv = g.temp(&out);
                if n.kind == 7 {
                    // OHWI -> OIHW
                    g.transpose(&w, &[0, 3, 1, 2], &w_conv);
                } else if n.kind == 13 {
                    // Depthwise [1, KH, KW, C] -> [C, 1, KH, KW]
                    g.transpose(&w, &[3, 0, 1, 2], &w_conv);
                } else {
                    // ConvTranspose2d [O, KH, KW, I] -> [I, O, KH, KW]
                    g.transpose(&w, &[3, 0, 1, 2], &w_conv);
                }
                let groups = if n.u12 > 0 {
                    i64::from(n.u12)
                } else if n.kind == 13 {
                    xg.vals.get(&n.u16_).and_then(|v| v.dims.get(3).copied()).unwrap_or(1).max(1)
                } else {
                    1
                };
                let mut attrs = obj! {
                    "strides" => vec![i64::from(n.u6.max(1)), i64::from(n.u7.max(1))],
                    "pads" => vec![i64::from(n.u0), i64::from(n.u3), i64::from(n.u2), i64::from(n.u1)],
                    "dilations" => vec![i64::from(n.u8_.max(1)), i64::from(n.u9.max(1))],
                    "group" => groups,
                };
                if n.kind == 39 && (n.u13 != 0 || n.u14 != 0) {
                    attrs.insert("output_padding", vec![i64::from(n.u13), i64::from(n.u14)]);
                }
                let conv_op = if n.kind == 39 { "ConvTranspose" } else { "Conv" };
                let y_nchw = g.temp(&out);
                if let Some(b) = bias {
                    g.node(conv_op, &[&x_nchw, &w_conv, &b], &[&y_nchw], attrs);
                } else {
                    g.node(conv_op, &[&x_nchw, &w_conv], &[&y_nchw], attrs);
                }
                g.transpose(&y_nchw, &[0, 2, 3, 1], &out);
                finish(&mut vmap, g, n.u18, out);
            }
            // XNNStaticConstantPad: v0=pre_pads, v1=post_pads, f2=pad_val, u3=in, u4=out
            10 => {
                let x = get_v(&vmap, n.u3, op)?;
                let out = target_name(g, n.u4);
                let mut pads: Vec<i64> = n.v0.iter().map(|&p| i64::from(p)).collect();
                pads.extend(n.v1.iter().map(|&p| i64::from(p)));
                let pt = g.ints(&pads);
                let cv = g.scalar(n.f2);
                g.node("Pad", &[&x, &pt, &cv], &[&out], obj! { "mode" => "constant" });
                finish(&mut vmap, g, n.u4, out);
            }
            // XNNAvgPooling2d (11) / XNNMaxPooling2d (14) — NHWC tensors!
            11 | 14 => {
                let x = get_v(&vmap, n.u10, op)?;
                let out = target_name(g, n.u11);
                let x_nchw = g.temp(&out);
                g.transpose(&x, &[0, 3, 1, 2], &x_nchw);
                let y_nchw = g.temp(&out);
                let mut attrs = obj! {
                    "kernel_shape" => vec![i64::from(n.u4.max(1)), i64::from(n.u5.max(1))],
                    "strides" => vec![i64::from(n.u6.max(1)), i64::from(n.u7.max(1))],
                    "pads" => vec![i64::from(n.u0), i64::from(n.u3), i64::from(n.u2), i64::from(n.u1)],
                };
                if n.kind == 11 {
                    attrs.insert("count_include_pad", 0i64);
                    g.node("AveragePool", &[&x_nchw], &[&y_nchw], attrs);
                } else {
                    g.node("MaxPool", &[&x_nchw], &[&y_nchw], attrs);
                }
                g.transpose(&y_nchw, &[0, 2, 3, 1], &out);
                finish(&mut vmap, g, n.u11, out);
            }
            // XNNGlobalAvgPooling2d: u0=in, u1=out (NHWC spatial axes 1, 2)
            19 => {
                let x = get_v(&vmap, n.u0, op)?;
                let out = target_name(g, n.u1);
                let keepdims = i64::from(xg.vals.get(&n.u1).is_none_or(|v| v.dims.len() >= 4));
                let ax = g.ints(&[1, 2]);
                g.node("ReduceMean", &[&x, &ax], &[&out], obj! { "keepdims" => keepdims });
                finish(&mut vmap, g, n.u1, out);
            }
            // XNNStaticReshape: u0=num_dims, v1=new_shape (0 means inferred -1), u2=in, u3=out
            20 => {
                let x = get_v(&vmap, n.u2, op)?;
                let out = target_name(g, n.u3);
                let sh: Vec<i64> = n.v1.iter().map(|&d| if d == 0 { -1 } else { i64::from(d) }).collect();
                g.reshape(&x, &sh, &out);
                finish(&mut vmap, g, n.u3, out);
            }
            // XNNLeakyReLU (25): f0=negative_slope, u1=in, u2=out
            25 => {
                let x = get_v(&vmap, n.u1, op)?;
                let out = target_name(g, n.u2);
                g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => n.f0 });
                finish(&mut vmap, g, n.u2, out);
            }
            // XNNELU (29): f0=alpha, u1=in, u2=out
            29 => {
                let x = get_v(&vmap, n.u1, op)?;
                let out = target_name(g, n.u2);
                g.node("Elu", &[&x], &[&out], obj! { "alpha" => n.f0 });
                finish(&mut vmap, g, n.u2, out);
            }
            // XNNConcatenate2/3/4/5: u0=axis, u1..u4=in1..in4, u5=out, u7=in5
            32 | 33 | 34 | 38 => {
                let n_inputs = match n.kind {
                    32 => 2,
                    33 => 3,
                    34 => 4,
                    _ => 5,
                };
                let ids = [n.u1, n.u2, n.u3, n.u4, n.u7];
                let mut ins_v = Vec::with_capacity(n_inputs);
                for &id in &ids[..n_inputs] {
                    ins_v.push(get_v(&vmap, id, op)?);
                }
                let out = target_name(g, n.u5);
                let refs: Vec<&str> = ins_v.iter().map(String::as_str).collect();
                g.node("Concat", &refs, &[&out], obj! { "axis" => i64::from(n.u0) });
                finish(&mut vmap, g, n.u5, out);
            }
            // XNNStaticSlice: u0=num_dims, v1=offsets, v2=sizes, u3=in, u4=out
            35 => {
                let x = get_v(&vmap, n.u3, op)?;
                let out = target_name(g, n.u4);
                let starts: Vec<i64> = n.v1.iter().map(|&v| i64::from(v)).collect();
                let ends: Vec<i64> = n.v1.iter().zip(&n.v2).map(|(&s, &l)| i64::from(s) + i64::from(l)).collect();
                let axes: Vec<i64> = (0..starts.len() as i64).collect();
                let (st_t, en_t, ax_t) = (g.ints(&starts), g.ints(&ends), g.ints(&axes));
                g.node("Slice", &[&x, &st_t, &en_t, &ax_t], &[&out], Json::object());
                finish(&mut vmap, g, n.u4, out);
            }
            // XNNBatchMatrixMultiply (37): u0=in1, u1=in2, u2=out, u3=flags (bit 0 = transpose B)
            37 => {
                let a = get_v(&vmap, n.u0, op)?;
                let b = get_v(&vmap, n.u1, op)?;
                let out = target_name(g, n.u2);
                let b_eff = if n.u3 & 1 != 0 {
                    let rank = xg.vals.get(&n.u1).map_or(2, |v| v.dims.len()).max(2);
                    let mut perm: Vec<i64> = (0..rank as i64).collect();
                    perm.swap(rank - 2, rank - 1);
                    let bt = g.temp(&out);
                    g.transpose(&b, &perm, &bt);
                    bt
                } else {
                    b
                };
                g.bin("MatMul", &a, &b_eff, &out);
                finish(&mut vmap, g, n.u2, out);
            }
            _ => return Err(format!("XnnpackBackend operator {op} (tag {}) is not lowered yet", n.kind)),
        }
    }

    // Bind delegate outputs back into the ExecutionPlan's EValue slots.
    for (j, &xid) in xg.output_ids.iter().enumerate() {
        let ev = usize::try_from(args[n_in + j]).map_err(|_| "negative XNNPACK output EValue")?;
        if ev >= cur.len() {
            return Err(format!("XnnpackBackend output EValue {ev} out of range"));
        }
        let name = vmap.get(&xid).cloned().ok_or_else(|| format!("XnnpackBackend output {j} (xvalue {xid}) was never produced"))?;
        cur[ev] = Some(name);
    }
    Ok(())
}

/// Inspect and optionally parse an embedded Core ML payload (direct `.mlmodel` protobuf,
/// ZIP `.mlpackage` bundle, or compiled MIL blob) inside `CoreMLBackend`'s `processed` bytes.
fn parse_coreml_delegate(payload: &[u8]) -> (Option<CoreMlParsed>, Json) {
    // 1. Try direct `.mlmodel` protobuf or ZIP-wrapped `.mlmodel` (+ optional `weights/weight.bin`).
    let mut mlmodel_bytes: Option<Vec<u8>> = None;
    let mut weight_bytes: Option<Vec<u8>> = None;
    let mut detected_fmt = "opaque Core ML payload";

    if super::coreml::sniff(payload) {
        mlmodel_bytes = Some(payload.to_vec());
        detected_fmt = "Core ML .mlmodel protobuf";
    } else if payload.starts_with(b"PK\x03\x04") {
        // Scan ZIP entries for `.mlmodel` and `weight.bin` using our native zip reader.
        let mut dir_tmp = std::env::temp_dir();
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        dir_tmp.push(format!("modeldive_et_zip_{}_{seq}.zip", std::process::id()));
        if std::fs::write(&dir_tmp, payload).is_ok() {
            if let Ok(zblob) = crate::blob::Blob::open(&dir_tmp) {
                if let Ok(z) = super::zip::Zip::open(&zblob) {
                    for entry in &z.entries {
                        if entry.name.ends_with(".mlmodel") && mlmodel_bytes.is_none() {
                            if let Ok(b) = entry.read_all(&zblob) {
                                mlmodel_bytes = Some(b);
                                detected_fmt = "Core ML .mlpackage ZIP";
                            }
                        } else if entry.name.ends_with("weight.bin") && weight_bytes.is_none() {
                            if let Ok(b) = entry.read_all(&zblob) {
                                weight_bytes = Some(b);
                            }
                        }
                    }
                }
            }
            let _ = std::fs::remove_file(&dir_tmp);
        }
    }

    if let Some(spec) = mlmodel_bytes {
        let mut dir = std::env::temp_dir();
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        dir.push(format!("modeldive_et_cml_{}_{seq}", std::process::id()));
        if std::fs::create_dir_all(&dir).is_ok() {
            let model_path = dir.join("model.mlmodel");
            let write_ok = std::fs::write(&model_path, &spec).is_ok()
                && match &weight_bytes {
                    Some(w) => std::fs::create_dir_all(dir.join("weights")).is_ok() && std::fs::write(dir.join("weights").join("weight.bin"), w).is_ok(),
                    None => true,
                };
            let opened = if write_ok { super::coreml::open(&model_path).ok() } else { None };
            let _ = std::fs::remove_dir_all(&dir);
            if let Some(cml) = opened {
                let mut info = obj! {
                    "payload_format" => detected_fmt,
                    "coreml_kind" => cml.metadata.get("model_type").or_else(|| cml.metadata.get("kind")).and_then(Json::as_str).unwrap_or("mlmodel"),
                    "specification_version" => cml.metadata.get("specification_version").and_then(Json::as_i64).unwrap_or(0),
                    "tensors" => cml.tensors().len() as u64,
                };
                if let Some(ins) = cml.metadata.get("inputs") {
                    info.insert("inputs", ins.clone());
                }
                if let Some(outs) = cml.metadata.get("outputs") {
                    info.insert("outputs", outs.clone());
                }
                if let Some(ops) = cml.extras.get("operators") {
                    info.insert("operators", ops.clone());
                }
                if let Some(graph) = cml.graph.clone() {
                    let mut consts = Vec::new();
                    for (ti, t) in cml.tensors.iter().enumerate() {
                        if let Some(vals) = cml.values.get(ti).filter(|v| !v.is_empty()) {
                            let sh: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
                            consts.push((t.name.clone(), sh, vals.clone()));
                        }
                    }
                    info.insert("lowered", true);
                    return (Some(CoreMlParsed { graph, consts }), info);
                }
                if let Some(note) = cml.metadata.get("graph_note").and_then(Json::as_str) {
                    info.insert("graph_note", note);
                }
                return (None, info);
            }
        }
    }

    // Fallback: inspect compiled Core ML / MIL markers inside AOT / inmemoryfs blobs.
    let has_mil = payload.windows(9).any(|w| w == b"model.mil") || payload.windows(8).any(|w| w == b"program(");
    let has_weight_bin = payload.windows(10).any(|w| w == b"weight.bin");
    let has_mlmodelc = payload.windows(9).any(|w| w == b".mlmodelc");
    let fmt = if has_mlmodelc {
        "Core ML compiled .mlmodelc AOT bundle"
    } else if has_mil {
        "Core ML MIL AOT bundle"
    } else {
        detected_fmt
    };
    let info = obj! {
        "payload_format" => fmt,
        "has_mil" => has_mil,
        "has_weight_blob" => has_weight_bin,
        "lowered" => false,
    };
    (None, info)
}

fn lower_coreml(
    g: &mut Net,
    cm: &CoreMlParsed,
    didx: usize,
    args: &[i32],
    cur: &mut [Option<String>],
    step: usize,
) -> std::result::Result<(), String> {
    let cm_inputs: Vec<String> = cm
        .graph
        .get("inputs")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|i| i.get("name").and_then(Json::as_str).map(str::to_string))
        .collect();
    let cm_outputs: Vec<String> = cm
        .graph
        .get("outputs")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|o| o.get("name").and_then(Json::as_str).map(str::to_string))
        .collect();
    let (n_in, n_out) = (cm_inputs.len(), cm_outputs.len());
    if args.len() < n_in + n_out {
        return Err(format!("CoreMLBackend delegate {didx}: expected {} args ({n_in} in + {n_out} out), got {}", n_in + n_out, args.len()));
    }
    let prefix = format!("coreml_d{didx}_s{step}_");
    let mut rename: HashMap<String, String> = HashMap::new();
    for (i, in_name) in cm_inputs.iter().enumerate() {
        let ev = usize::try_from(args[i]).map_err(|_| "negative CoreML input EValue")?;
        let caller = cur.get(ev).and_then(Clone::clone).ok_or_else(|| format!("CoreMLBackend input {i} (EValue {ev}) is unset"))?;
        rename.insert(in_name.clone(), caller);
    }
    // Emit Core ML weight constants inline so the spliced graph runs directly without separate MemorySource.
    for (cname, shape, vals) in &cm.consts {
        let local = format!("{prefix}c_{cname}");
        g.constant_named(&local, shape.clone(), vals.clone());
        rename.insert(cname.clone(), local);
    }
    let map_name = |rename: &mut HashMap<String, String>, orig: &str| -> String {
        if orig.is_empty() {
            return String::new();
        }
        rename.entry(orig.to_string()).or_insert_with(|| format!("{prefix}{orig}")).clone()
    };
    for node in cm.graph.get("nodes").and_then(Json::as_array).unwrap_or(&[]) {
        let op = node.get("op").and_then(Json::as_str).unwrap_or("");
        let nname = format!("{prefix}{}", node.get("name").and_then(Json::as_str).unwrap_or(op));
        let ins: Vec<String> = node
            .get("inputs")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|v| map_name(&mut rename, v.as_str().unwrap_or("")))
            .collect();
        let outs: Vec<String> = node
            .get("outputs")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|v| map_name(&mut rename, v.as_str().unwrap_or("")))
            .collect();
        let attrs = node.get("attrs").cloned().unwrap_or_else(Json::object);
        let in_refs: Vec<&str> = ins.iter().map(String::as_str).collect();
        let out_refs: Vec<&str> = outs.iter().map(String::as_str).collect();
        g.named(&nname, op, &in_refs, &out_refs, attrs);
    }
    for (j, out_name) in cm_outputs.iter().enumerate() {
        let ev = usize::try_from(args[n_in + j]).map_err(|_| "negative CoreML output EValue")?;
        if ev >= cur.len() {
            return Err(format!("CoreMLBackend output EValue {ev} out of range"));
        }
        let produced = rename.get(out_name).cloned().ok_or_else(|| format!("CoreMLBackend output '{out_name}' was never produced"))?;
        cur[ev] = Some(produced);
    }
    Ok(())
}

/// Decode a `CompileSpec` value into a human-readable JSON entry (UTF-8 string, small int, or hex preview).
fn decode_compile_spec(key: String, val: &[u8]) -> Json {
    let mut out = obj! { "key" => key, "size" => val.len() as u64 };
    if val.is_empty() {
        out.insert("value", "");
    } else if let Some(s) = std::str::from_utf8(val).ok().filter(|s| s.chars().all(|c| !c.is_control() || matches!(c, '\n' | '\r' | '\t'))) {
        out.insert("value", s);
    } else if val.len() == 1 {
        out.insert("value", i64::from(val[0]));
    } else if val.len() == 4 {
        out.insert("value", i64::from(i32::from_le_bytes(val.try_into().unwrap())));
    } else if val.len() == 8 {
        out.insert("value", i64::from_le_bytes(val.try_into().unwrap()));
    } else {
        out.insert("value_hex", hex_preview(val, 32));
    }
    out
}

fn hex_preview(b: &[u8], limit: usize) -> String {
    let mut s = String::with_capacity(b.len().min(limit) * 2 + 3);
    for &x in b.iter().take(limit) {
        use std::fmt::Write;
        let _ = write!(s, "{x:02x}");
    }
    if b.len() > limit {
        s.push_str("...");
    }
    s
}

/// Inspect Vulkan (`VK00`/SPIR-V) or unknown hardware delegate payload headers for structured metadata.
fn inspect_opaque_delegate(backend: &str, payload: &[u8]) -> Json {
    let mut info = Json::object();
    // Check for Vulkan ExecuTorch FlatBuffer header (`VH00` / `VK00` / `VK01`) or embedded SPIR-V shaders (`0x07230203`).
    let spirv_le = 0x0723_0203u32.to_le_bytes();
    let spirv_be = 0x0723_0203u32.to_be_bytes();
    let mut spirv_count = 0u64;
    let mut first_spirv_ver: Option<(u8, u8)> = None;
    let mut first_spirv_bound: Option<u32> = None;
    for (off, w) in payload.windows(4).enumerate() {
        if (w == spirv_le || w == spirv_be) && off + 20 <= payload.len() {
            let be = w == spirv_be;
            let rd = |o: usize| -> u32 {
                let b: [u8; 4] = payload[o..o + 4].try_into().unwrap();
                if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
            };
            let ver = rd(off + 4);
            let major = ((ver >> 16) & 0xff) as u8;
            let minor = ((ver >> 8) & 0xff) as u8;
            if major == 1 && minor <= 6 && (ver & 0xff) == 0 && (ver >> 24) == 0 {
                spirv_count += 1;
                if first_spirv_ver.is_none() {
                    first_spirv_ver = Some((major, minor));
                    first_spirv_bound = Some(rd(off + 12));
                }
            }
        }
    }
    let fb_id = payload
        .get(4..8)
        .filter(|id| id.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_'))
        .and_then(|id| std::str::from_utf8(id).ok())
        .map(str::to_string);
    let head_magic = payload
        .get(0..4)
        .filter(|id| id.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_'))
        .and_then(|id| std::str::from_utf8(id).ok())
        .map(str::to_string);
    let fmt = if let Some(ref m) = head_magic.as_ref().filter(|m| m.starts_with("VH") || m.starts_with("VK")) {
        format!("Vulkan delegate ({m})")
    } else if let Some(ref id) = fb_id {
        format!("FlatBuffer ({id})")
    } else if spirv_count > 0 {
        "Vulkan SPIR-V shader bundle".into()
    } else if payload.starts_with(b"PK\x03\x04") {
        "ZIP archive".into()
    } else if payload.is_empty() {
        "empty".into()
    } else {
        format!("{backend} binary blob")
    };
    info.insert("payload_format", fmt);
    if let Some(id) = fb_id {
        info.insert("flatbuffer_id", id);
    }
    if spirv_count > 0 {
        info.insert("spirv_modules", spirv_count);
        if let Some((maj, min)) = first_spirv_ver {
            info.insert("spirv_version", format!("{maj}.{min}"));
        }
        if let Some(bound) = first_spirv_bound {
            info.insert("spirv_id_bound", u64::from(bound));
        }
    }
    if !payload.is_empty() {
        info.insert("header_hex", hex_preview(payload, 16));
    }
    info.insert("lowered", false);
    info
}

fn lower_delegate_call(
    g: &mut Net,
    del: &ParsedDelegate,
    didx: usize,
    args: &[i32],
    cur: &mut [Option<String>],
    step: usize,
) -> std::result::Result<(), String> {
    match &del.payload {
        DelegatePayload::Xnnpack(xg) => lower_xnnpack(g, xg, didx, args, cur, step),
        DelegatePayload::CoreMl(cm) => lower_coreml(g, cm, didx, args, cur, step),
        DelegatePayload::Opaque(reason) => Err(format!("program delegates subgraph to backend {} ({reason})", del.backend)),
    }
}

pub fn open(path: &Path) -> Result<PlainSource> {
    let mut src = PlainSource::new(path, "executorch")?;
    let name = src.blob.name();
    let len = src.blob.len();
    let head = src.blob.read(0, len.min(64) as usize)?;
    if !sniff(&head) {
        bail!("{name} is not an ExecuTorch program");
    }
    let (program_size, segment_base) = if head.get(8..12) == Some(b"eh00") && head.len() >= 32 {
        let u64_at = |a: usize| u64::from_le_bytes(head[a..a + 8].try_into().unwrap_or([0; 8]));
        (u64_at(16), u64_at(24))
    } else {
        (len, 0)
    };
    if program_size > len || program_size > super::memory::MAX_MEMORY_FILE {
        bail!("{name}: bad ExecuTorch header (program of {program_size} bytes)");
    }
    let buf = src.blob.read(0, program_size as usize)?;
    let root = flatbuf::root(&buf).ok_or_else(|| crate::Error::new(format!("{name}: corrupt ExecuTorch program")))?;
    let at_of = |s: &[u8]| s.as_ptr() as usize - buf.as_ptr() as usize;
    let segments: Vec<(u64, u64)> = root.tables(4).iter().map(|s| (s.u64(0, 0), s.u64(1, 0))).collect();
    let buffers = root.tables(2);
    let inline_delegates = root.tables(3);
    let cseg = root.table(5);
    let cseg_offsets: Vec<u64> = cseg.map(|t| t.i64s(1).iter().map(|&v| v as u64).collect()).unwrap_or_default();
    let cseg_base = cseg.and_then(|t| segments.get(t.u32(0, 0) as usize)).map(|s| segment_base + s.0);

    // Index named_data first so XNNPACK ConstantDataOffset.named_key resolves directly.
    let mut named_data_map: HashMap<String, (u64, u64)> = HashMap::new();
    for nd in root.tables(7).iter().take(1_000_000) {
        let key = nd.string(0).unwrap_or_default();
        if let Some(&(off, size)) = segments.get(nd.u32(1, 0) as usize) {
            let file_off = segment_base + off;
            named_data_map.insert(key.clone(), (file_off, size));
            src.add(format!("named_data/{key}"), vec![size], Enc::Plain(Storage::U8), file_off);
            if let Some(last) = src.tensors.last_mut() {
                last.note = Some("Raw bytes kept for a delegate (layout is the backend's own)".into());
            }
        }
    }

    let mut plans = Vec::new();
    let mut ops_all = Vec::new();
    let mut buf_names: HashMap<usize, String> = HashMap::new();
    let mut lowered_graph: Option<Json> = None;
    let mut graph_note: Option<String> = None;

    for (pi, plan) in root.tables(1).iter().enumerate().take(64) {
        let pname = plan.string(0).unwrap_or_else(|| format!("plan{pi}"));
        let ops: Vec<String> = plan
            .tables(6)
            .iter()
            .map(|o| {
                let n = o.string(0).unwrap_or_default();
                match o.string(1).filter(|s| !s.is_empty()) {
                    Some(ov) => format!("{n}.{ov}"),
                    None => n,
                }
            })
            .collect();

        // Parse and inspect every BackendDelegate payload (XNNPACK, Core ML, Vulkan, unknown).
        let mut parsed_delegates = Vec::new();
        for (didx, d) in plan.tables(7).iter().enumerate() {
            let backend = d.string(0).unwrap_or_else(|| "unknown".into());
            let compile_specs: Vec<Json> = d
                .tables(2)
                .iter()
                .map(|c| decode_compile_spec(c.string(0).unwrap_or_default(), c.bytes(1).unwrap_or(&[])))
                .collect();
            let (loc_name, seg_idx, payload_bytes, payload_file_off) = if let Some(proc) = d.table(1) {
                let loc = proc.u8(0, 0);
                let idx = proc.u32(1, 0) as usize;
                if loc == 0 {
                    if let Some(bytes) = inline_delegates.get(idx).and_then(|b| b.bytes(0)) {
                        ("inline", idx, bytes.to_vec(), at_of(bytes) as u64)
                    } else {
                        ("inline", idx, Vec::new(), 0)
                    }
                } else if let Some(&(off, size)) = segments.get(idx) {
                    let foff = segment_base + off;
                    let data = if size <= super::memory::MAX_MEMORY_FILE {
                        src.blob.read(foff, size as usize).unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    ("segment", idx, data, foff)
                } else {
                    ("segment", idx, Vec::new(), 0)
                }
            } else {
                ("none", 0, Vec::new(), 0)
            };

            let mut meta = obj! {
                "backend" => backend.clone(),
                "location" => loc_name,
                "index" => seg_idx as u64,
                "payload_bytes" => payload_bytes.len() as u64,
                "compile_specs" => Json::Array(compile_specs),
            };
            let payload = if backend == "XnnpackBackend" || split_xnn_payload(&payload_bytes).is_some() {
                match parse_xnnpack_delegate(&payload_bytes, payload_file_off, &pname, didx, &named_data_map, &mut src) {
                    Ok((xg, info)) => {
                        if let Json::Object(map) = info {
                            for (k, v) in map {
                                meta.insert(k, v);
                            }
                        }
                        meta.insert("lowered", true);
                        DelegatePayload::Xnnpack(xg)
                    }
                    Err(e) => {
                        meta.insert("lowered", false);
                        meta.insert("parse_note", e.clone());
                        DelegatePayload::Opaque(e)
                    }
                }
            } else if backend == "CoreMLBackend" {
                let (parsed, info) = parse_coreml_delegate(&payload_bytes);
                if let Json::Object(map) = info {
                    for (k, v) in map {
                        meta.insert(k, v);
                    }
                }
                match parsed {
                    Some(cm) => DelegatePayload::CoreMl(cm),
                    None => DelegatePayload::Opaque("compiled Core ML payload (not an uncompiled .mlmodel/.mlpackage)".into()),
                }
            } else {
                let info = inspect_opaque_delegate(&backend, &payload_bytes);
                if let Json::Object(map) = info {
                    for (k, v) in map {
                        meta.insert(k, v);
                    }
                }
                DelegatePayload::Opaque("hardware-specific compiled payload".into())
            };
            parsed_delegates.push(ParsedDelegate { backend, meta, payload });
        }

        let delegates_json: Vec<Json> = parsed_delegates.iter().map(|d| d.meta.clone()).collect();
        let chains = plan.tables(5);
        let instructions: usize = chains.iter().map(|c| c.tables(2).len()).sum();
        let values = plan.tables(2);
        for v in values.iter() {
            if v.u8(0, 0) != 5 {
                continue;
            }
            let Some(t) = v.table(1) else { continue };
            let idx = t.u32(5, 0) as usize;
            if idx == 0 || buf_names.contains_key(&idx) {
                continue;
            }
            let shape: Vec<u64> = t.i32s(2).iter().map(|&d| d.max(0) as u64).collect();
            let fqn = t.table(9).and_then(|e| e.string(1)).filter(|s| !s.is_empty());
            let tname = fqn.unwrap_or_else(|| format!("{pname}/constant_{idx}"));
            let (st, dname) = scalar(t.u8(0, 0));
            let offset = if let Some(base) = cseg_base.filter(|_| !cseg_offsets.is_empty()) {
                cseg_offsets.get(idx).map(|o| base + o)
            } else {
                buffers.get(idx).and_then(|b| b.bytes(0)).map(|s| at_of(s) as u64)
            };
            let numel: u64 = shape.iter().product();
            match (st, offset) {
                (Some(s), Some(off)) => {
                    let dims_order: Vec<i32> = t.bytes(3).map(|b| b.iter().map(|&x| x as i32).collect()).unwrap_or_default();
                    src.add(tname.clone(), shape, Enc::Plain(s), off);
                    buf_names.insert(idx, tname);
                    if dims_order.iter().enumerate().any(|(i, &d)| d != i as i32) {
                        if let Some(last) = src.tensors.last_mut() {
                            last.note = Some(format!("Stored in dim order {dims_order:?} (not contiguous row-major)"));
                        }
                    }
                }
                (None, _) => src.add_note(tname, shape, dname, 0, "A packed sub-byte type: listed, not decoded"),
                (_, None) => src.add_note(tname, shape, dname, numel, "Its data buffer is missing"),
            }
        }
        // Lower the "forward" plan (or the first plan) to an executable graph.
        if lowered_graph.is_none() && (pname == "forward" || pi == 0) && instructions > 0 {
            match lower_plan(plan, &ops, &buf_names, &parsed_delegates) {
                Ok(g) => lowered_graph = Some(g),
                Err(e) => graph_note = Some(e),
            }
        }
        ops_all.extend(ops.iter().cloned());
        plans.push(obj! {
            "name" => pname,
            "values" => values.len() as u64,
            "inputs" => plan.i32s(3).len() as u64,
            "outputs" => plan.i32s(4).len() as u64,
            "instructions" => instructions as u64,
            "operators" => Json::Array(ops.iter().map(|o| Json::from(o.as_str())).collect()),
            "delegates" => Json::Array(delegates_json),
        });
    }
    src.graph = lowered_graph;
    src.metadata = obj! {
        "container" => "ExecuTorch program (ET12)",
        "version" => root.u32(0, 0) as u64,
        "opsets" => obj! { "ai.onnx" => 17 },
        "execution_plans" => Json::Array(plans),
        "segments" => segments.len() as u64,
        "named_data" => root.tables(7).len() as u64,
    };
    if let Some(note) = graph_note {
        src.metadata.insert("graph_note", note);
    }
    let mut census: Vec<(String, u64)> = Vec::new();
    for o in ops_all {
        match census.iter_mut().find(|(n, _)| *n == o) {
            Some(e) => e.1 += 1,
            None => census.push((o, 1)),
        }
    }
    let mut ops = Json::object();
    for (n, c) in census {
        ops.insert(n, c);
    }
    src.extras = obj! { "operators" => ops };
    Ok(src)
}
