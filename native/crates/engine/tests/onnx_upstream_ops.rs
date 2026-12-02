//! Comprehensive parity test suite covering ALL 54 newly implemented ONNX operators
//! plus ONNX opset 19–29 (`ai.onnx`) and `ai.onnx.ml` 4–5 features.
//!
//! Reference vectors were generated directly from `onnx.reference.ReferenceEvaluator` (onnx 1.23.2,
//! opset 28 / ai.onnx.ml 5), `onnxruntime` (1.30.0), `numpy`, and `PIL`.

#![allow(clippy::excessive_precision)]

use std::collections::HashMap;

use modeldive_core::{obj, Json, Result};
use modeldive_engine::graph::{self, Node, Tensor};

fn eval(node: &Node, ins: &[Option<&Tensor>], opset: i64) -> Result<Vec<Tensor>> {
    Ok(graph::eval(node, ins, opset)?.0)
}

fn eval_with_scope(node: &Node, ins: &[Option<&Tensor>], sc: &(i64, HashMap<String, String>)) -> Result<Vec<Tensor>> {
    Ok(graph::eval_with_dtypes(node, ins, &sc.1, sc.0)?.0)
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch {} vs {}", got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else {
            let diff = (g - w).abs();
            assert!(diff <= tol, "{label}[{i}]: got {g}, want {w} (diff={diff} > tol={tol})");
        }
    }
}

fn scope_with(opset: i64, dtypes: &[(&str, &str)]) -> (i64, HashMap<String, String>) {
    let mut map = HashMap::new();
    for &(k, v) in dtypes {
        map.insert(k.to_string(), v.to_string());
    }
    (opset, map)
}

fn tensor_attr(dims: &[i64], dtype: &str, values: &[f32]) -> Json {
    obj! {
        "tensor" => Json::Array(dims.iter().map(|&d| Json::Int(d)).collect()),
        "dtype" => dtype,
        "values" => Json::Array(values.iter().map(|&v| Json::Float(v as f64)).collect()),
    }
}

// ---------------------------------------------------------------------------------------------
// 1–5: BitwiseAnd, BitwiseOr, BitwiseXor, BitwiseNot, BitCast

#[test]
fn bitwise_ops_u8_and_i32_parity() {
    let a_u8 = Tensor::new(vec![3], vec![0b1010_1100u8 as f32, 0b1111_0000u8 as f32, 0b0000_1111u8 as f32]);
    let b_u8 = Tensor::new(vec![3], vec![0b1100_1010u8 as f32, 0b0011_1100u8 as f32, 0b0101_0101u8 as f32]);
    let sc_u8 = scope_with(28, &[("A", "uint8"), ("B", "uint8")]);
    for (op, want) in [
        ("BitwiseAnd", &[136.0f32, 48.0f32, 5.0f32]),
        ("BitwiseOr", &[238.0f32, 252.0f32, 95.0f32]),
        ("BitwiseXor", &[102.0f32, 204.0f32, 90.0f32]),
    ] {
        let n = Node::new("bw", op, &["A", "B"], &["C"], Json::object());
        let out = eval_with_scope(&n, &[Some(&a_u8), Some(&b_u8)], &sc_u8).unwrap();
        assert_close(&out[0].data, want, 0.0, op);
    }
    let n_not = Node::new("bwn", "BitwiseNot", &["A"], &["Y"], Json::object());
    assert_close(&eval_with_scope(&n_not, &[Some(&a_u8)], &sc_u8).unwrap()[0].data, &[83.0f32, 15.0f32, 240.0f32], 0.0, "BitwiseNot_u8");

    let a_i32 = Tensor::new(vec![4], vec![-5.0, 12.0, 0.0, -1.0]);
    let b_i32 = Tensor::new(vec![4], vec![3.0, -7.0, 255.0, 15.0]);
    let sc_i32 = scope_with(28, &[("A", "int32"), ("B", "int32")]);
    let n_and = Node::new("bwa", "BitwiseAnd", &["A", "B"], &["C"], Json::object());
    assert_close(&eval_with_scope(&n_and, &[Some(&a_i32), Some(&b_i32)], &sc_i32).unwrap()[0].data, &[3.0f32, 8.0f32, 0.0f32, 15.0f32], 0.0, "BitwiseAnd_i32");
    assert_close(&eval_with_scope(&n_not, &[Some(&a_i32)], &sc_i32).unwrap()[0].data, &[4.0f32, -13.0f32, -1.0f32, 0.0f32], 0.0, "BitwiseNot_i32");
}

#[test]
fn bitcast_parity() {
    // float32 -> int32 (exact bit pattern; f32 stores top 24 bits of large int32 so verify roundtrip too)
    let x = Tensor::new(vec![4], vec![1.0, -2.5, 0.0, std::f32::consts::PI]);
    let sc_f32 = scope_with(28, &[("X", "float32")]);
    let n_i32 = Node::new("bc1", "BitCast", &["X"], &["Y"], obj! { "to" => 6i64 });
    let y_i32 = eval_with_scope(&n_i32, &[Some(&x)], &sc_f32).unwrap();
    let want_i32: &[f32] = &[1065353216.0f32, -1071644672.0f32, 0.0f32, 1078530011.0f32];
    assert_close(&y_i32[0].data, want_i32, 64.0, "BitCast_f32_to_i32");

    // float16 -> uint16 -> float16 (exact 16-bit lossless roundtrip in f32!)
    let f16 = Tensor::new(vec![3], vec![1.0, -0.5, 6.0]);
    let sc_f16 = scope_with(28, &[("X", "float16")]);
    let n_u16 = Node::new("bc2", "BitCast", &["X"], &["Y"], obj! { "to" => 4i64 });
    let y_u16 = eval_with_scope(&n_u16, &[Some(&f16)], &sc_f16).unwrap();
    assert_close(&y_u16[0].data, &[15360.0f32, 47104.0f32, 17920.0f32], 0.0, "BitCast_f16_to_u16");

    let sc_u16 = scope_with(28, &[("X", "uint16")]);
    let n_f16 = Node::new("bc3", "BitCast", &["X"], &["Y"], obj! { "to" => 10i64 });
    let y_f16 = eval_with_scope(&n_f16, &[Some(&y_u16[0])], &sc_u16).unwrap();
    assert_close(&y_f16[0].data, &[1.0f32, -0.5f32, 6.0f32], 0.0, "BitCast_u16_to_f16");

    // uint8 <-> float8e4m3fn (0x38 = 1.0, 0xBC = -1.5) & float8e5m2 (0x3C = 1.0, 0xBE = -1.5)
    let sc_u8 = scope_with(28, &[("X", "uint8")]);
    let u8_e4 = Tensor::new(vec![2], vec![0x38u8 as f32, 0xBCu8 as f32]);
    let y_e4 = eval_with_scope(&Node::new("bc4", "BitCast", &["X"], &["Y"], obj! { "to" => 17i64 }), &[Some(&u8_e4)], &sc_u8).unwrap();
    assert_close(&y_e4[0].data, &[1.0, -1.5], 0.0, "BitCast_u8_to_f8e4m3");
    let sc_e4 = scope_with(28, &[("X", "f8e4m3fn")]);
    let back_u8 = eval_with_scope(&Node::new("bc5", "BitCast", &["X"], &["Y"], obj! { "to" => 2i64 }), &[Some(&y_e4[0])], &sc_e4).unwrap();
    assert_close(&back_u8[0].data, &[0x38u8 as f32, 0xBCu8 as f32], 0.0, "BitCast_f8e4m3_to_u8");
}

// ---------------------------------------------------------------------------------------------
// 6–10: Expm1, Log1p, GeGLU, SwiGLU, GroupedMatMul

#[test]
fn expm1_and_log1p_parity() {
    let x = Tensor::new(vec![5], vec![-1e-5, 0.0, 1e-5, 1.0, -0.5]);
    let e = eval(&Node::new("e", "Expm1", &["X"], &["Y"], Json::object()), &[Some(&x)], 29).unwrap();
    assert_close(&e[0].data, &[-9.99994973e-06f32, 0.0f32, 1.00000498e-05f32, 1.71828187f32, -0.393469334f32], 1e-6, "Expm1");
    let l = eval(&Node::new("l", "Log1p", &["X"], &["Y"], Json::object()), &[Some(&x)], 29).unwrap();
    assert_close(&l[0].data, &[-1.00000498e-05f32, 0.0f32, 9.99994973e-06f32, 0.693147182f32, -0.693147182f32], 1e-6, "Log1p");
}

#[test]
fn geglu_and_swiglu_parity() {
    let a = Tensor::new(vec![5], vec![-1.5, -0.5, 0.0, 0.75, 2.0]);
    let b = Tensor::new(vec![5], vec![2.0, -1.0, 3.0, 0.5, -0.25]);
    let g0 = eval(&Node::new("g0", "GeGLU", &["A", "B"], &["Y"], obj! { "approximate" => "none" }), &[Some(&a), Some(&b)], 29).unwrap();
    assert_close(&g0[0].data, &[-0.200421572f32, 0.154268771f32, 0.0f32, 0.290014744f32, -0.48862493f32], 1e-5, "GeGLU_none");
    let g1 = eval(&Node::new("g1", "GeGLU", &["A", "B"], &["Y"], obj! { "approximate" => "tanh" }), &[Some(&a), Some(&b)], 29).unwrap();
    assert_close(&g1[0].data, &[-0.200856835f32, 0.154285982f32, 0.0f32, 0.289980292f32, -0.488649428f32], 1e-5, "GeGLU_tanh");
    let s1 = eval(&Node::new("s1", "SwiGLU", &["A", "B"], &["Y"], obj! { "alpha" => 1.0 }), &[Some(&a), Some(&b)], 28).unwrap();
    assert_close(&s1[0].data, &[-0.547276616f32, 0.188770339f32, 0.0f32, 0.254692018f32, -0.440398514f32], 1e-5, "SwiGLU_a1");
    let s2 = eval(&Node::new("s2", "SwiGLU", &["A", "B"], &["Y"], obj! { "alpha" => 1.702 }), &[Some(&a), Some(&b)], 28).unwrap();
    assert_close(&s2[0].data, &[-0.216675609f32, 0.149611562f32, 0.0f32, 0.293195009f32, -0.483914644f32], 1e-5, "SwiGLU_a17");
}

#[test]
fn grouped_matmul_parity() {
    let x = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0]);
    let w = Tensor::new(vec![2, 3, 2], (1..=12).map(|v| v as f32 * 0.25).collect());
    let idx = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
    let bias = Tensor::new(vec![2, 2], vec![0.1, -0.2, 0.3, 0.4]);
    let n = Node::new("gm", "GroupedMatMul", &["X", "W", "I", "B"], &["Y"], Json::object());
    let out = eval(&n, &[Some(&x), Some(&w), Some(&idx), Some(&bias)], 29).unwrap();
    assert_eq!(out[0].shape, vec![2, 2, 2]);
    assert_close(&out[0].data, &[14.8000002f32, 16.3999996f32, 5.5999999f32, 6.80000019f32, 2.7249999f32, 2.79999995f32, 5.17500019f32, 5.6500001f32], 1e-5, "GroupedMatMul");
}

// ---------------------------------------------------------------------------------------------
// 11–16: RMSNormalization, RotaryEmbedding, TensorScatter, Attention, CausalConvWithState, LinearAttention

#[test]
fn rms_normalization_parity() {
    let x = Tensor::new(vec![2, 4], vec![1.0, -2.0, 3.0, 0.5, 0.25, 0.5, -0.75, 1.5]);
    let s = Tensor::new(vec![4], vec![1.2, 0.8, 1.5, 0.5]);
    let n = Node::new("rms", "RMSNormalization", &["X", "scale"], &["Y"], obj! { "axis" => -1i64, "epsilon" => 1e-5 });
    let out = eval(&n, &[Some(&x), Some(&s)], 28).unwrap();
    assert_close(&out[0].data, &[0.635774612f32, -0.847699463f32, 2.3841548f32, 0.132453039f32, 0.339409113f32, 0.452545464f32, -1.27278411f32, 0.848522723f32], 1e-5, "RMSNormalization");
}

#[test]
fn rotary_embedding_parity() {
    let x = Tensor::new(vec![1, 2, 3, 4], vec![0.304717094f32, -1.03998411f32, 0.750451207f32, 0.940564692f32, -1.95103514f32, -1.30217946f32, 0.1278404f32, -0.316242605f32, -0.016801158f32, -0.853043914f32, 0.879397988f32, 0.777791917f32, 0.066030696f32, 1.12724125f32, 0.467509329f32, -0.859292448f32, 0.368750781f32, -0.95888263f32, 0.878450274f32, -0.0499259122f32, -0.18486236f32, -0.680929542f32, 1.22254133f32, -0.154529482f32]);
    let cos = Tensor::new(vec![6, 2], vec![1.0f32, 0.955336511f32, 0.825335622f32, 0.621609926f32, 0.362357736f32, 0.070737198f32, -0.227202162f32, -0.504846215f32, -0.737393796f32, -0.904072165f32, -0.989992499f32, -0.987479746f32]);
    let sin = Tensor::new(vec![6, 2], vec![0.0f32, 0.295520216f32, 0.564642489f32, 0.783326924f32, 0.932039082f32, 0.997494996f32, 0.973847628f32, 0.863209307f32, 0.67546314f32, 0.427379847f32, 0.141120002f32, -0.157745883f32]);
    let pos = Tensor::new(vec![1, 3], vec![1.0, 3.0, 5.0]);

    let n0 = Node::new("r0", "RotaryEmbedding", &["X", "c", "s", "p"], &["Y"], obj! { "interleaved" => 0i64 });
    let y0 = eval(&n0, &[Some(&x), Some(&cos), Some(&sin), Some(&pos)], 28).unwrap();
    assert_close(&y0[0].data, &[-0.172242761f32, -1.38323414f32, 0.791430295f32, -0.229983211f32, 0.31878233f32, 0.930383921f32, -1.92905653f32, -0.964399576f32, -0.107467629f32, 0.965057075f32, -0.872968376f32, -0.633489609f32, -0.20947814f32, 1.37381124f32, 0.423135847f32, 0.348853707f32, -0.939257741f32, 0.527184784f32, 0.159521282f32, -0.802511513f32, 0.010487318f32, 0.648027718f32, -1.23639452f32, 0.260008574f32], 1e-5, "RotaryEmbedding_half");

    let n1 = Node::new("r1", "RotaryEmbedding", &["X", "c", "s", "p"], &["Y"], obj! { "interleaved" => 1i64 });
    let y1 = eval(&n1, &[Some(&x), Some(&cos), Some(&sin), Some(&pos)], 28).unwrap();
    assert_close(&y1[0].data, &[0.838713109f32, -0.686279714f32, -0.270281762f32, 1.17251301f32, 1.71140373f32, -1.60415292f32, 0.208443806f32, 0.270006895f32, 0.137014583f32, 0.842136145f32, -0.74569422f32, -0.906775177f32, -0.581990838f32, 0.967636108f32, 0.963715315f32, -0.167932063f32, 0.850024581f32, 0.576967299f32, -0.400385797f32, 0.783491373f32, 0.279105127f32, 0.64802736f32, -1.23161125f32, -0.0402561277f32], 1e-5, "RotaryEmbedding_interleaved");
}

#[test]
fn tensor_scatter_linear_and_circular_parity() {
    let past = Tensor::new(vec![2, 1, 4, 2], vec![0.0; 16]);
    let upd = Tensor::new(vec![2, 1, 2, 2], (1..=8).map(|v| v as f32).collect());
    let w_lin = Tensor::new(vec![2], vec![1.0, 2.0]);
    let n_lin = Node::new("ts1", "TensorScatter", &["p", "u", "w"], &["y"], obj! { "axis" => -2i64, "mode" => "linear" });
    assert_close(&eval(&n_lin, &[Some(&past), Some(&upd), Some(&w_lin)], 28).unwrap()[0].data, &[0.0f32, 0.0f32, 1.0f32, 2.0f32, 3.0f32, 4.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 5.0f32, 6.0f32, 7.0f32, 8.0f32], 0.0, "TensorScatter_linear");

    let w_circ = Tensor::new(vec![2], vec![1.0, 3.0]);
    let n_circ = Node::new("ts2", "TensorScatter", &["p", "u", "w"], &["y"], obj! { "axis" => -2i64, "mode" => "circular" });
    assert_close(&eval(&n_circ, &[Some(&past), Some(&upd), Some(&w_circ)], 28).unwrap()[0].data, &[0.0f32, 0.0f32, 1.0f32, 2.0f32, 3.0f32, 4.0f32, 0.0f32, 0.0f32, 7.0f32, 8.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 5.0f32, 6.0f32], 0.0, "TensorScatter_circular");
}

#[test]
fn attention_opset25_4d_and_3d_parity() {
    let q = Tensor::new(vec![1, 4, 2, 4], vec![-0.428327829f32, -0.352133542f32, 0.532309175f32, 0.365444064f32, 0.412732601f32, 0.430821002f32, 2.14164758f32, -0.406415015f32, -0.512242734f32, -0.813772738f32, 0.615979433f32, 1.12897229f32, -0.113947459f32, -0.840156496f32, -0.824481189f32, 0.650592804f32, 0.743254185f32, 0.54315424f32, -0.665509701f32, 0.232161328f32, 0.116685808f32, 0.218688592f32, 0.871428788f32, 0.223595545f32, 0.678913534f32, 0.0675790682f32, 0.289119393f32, 0.63128823f32, -1.45715582f32, -0.319671214f32, -0.470372647f32, -0.638877869f32]);
    let k = Tensor::new(vec![1, 2, 2, 4], vec![-0.275142252f32, 1.49494135f32, -0.865831137f32, 0.968278348f32, -1.68286979f32, -0.334885031f32, 0.16275306f32, 0.586222351f32, 0.711226583f32, 0.793347239f32, -0.34872508f32, -0.462351799f32, 0.8579759f32, -0.191304326f32, -1.27568626f32, -1.13328719f32]);
    let v = Tensor::new(vec![1, 2, 2, 3], vec![-0.91945231f32, 0.497160733f32, 0.142425731f32, 0.690485358f32, -0.42725265f32, 0.158539698f32, 0.625590384f32, -0.309346527f32, 0.456775248f32, -0.661925912f32, -0.363053858f32, -0.381737888f32]);
    let pk = Tensor::new(vec![1, 2, 3, 4], vec![-1.19583964f32, 0.486972481f32, -0.469402343f32, 0.0124941189f32, 0.480746657f32, 0.446531177f32, 0.665385127f32, -0.0984854847f32, -0.423298299f32, -0.0797182098f32, -1.68733442f32, -1.44711244f32, -1.32269967f32, -0.997246802f32, 0.399774224f32, -0.905479074f32, -0.378162563f32, 1.29922831f32, -0.356263965f32, 0.737515569f32, -0.933617651f32, -0.205437556f32, -0.950022042f32, -0.339033067f32]);
    let pv = Tensor::new(vec![1, 2, 3, 3], vec![0.84030813f32, -1.72732043f32, 0.434423655f32, 0.237735599f32, -0.594149947f32, -1.4460578f32, 0.0721295103f32, -0.529492736f32, 0.232676208f32, 0.021852145f32, 1.60177886f32, -0.239355624f32, -1.02349746f32, 0.179275632f32, 0.219996691f32, 1.3591876f32, 0.83511126f32, 0.356871068f32]);
    let n = Node::new(
        "att", "Attention", &["Q", "K", "V", "", "pk", "pv"], &["Y", "presk", "presv", "qk"],
        obj! { "is_causal" => 1i64, "softcap" => 5.0, "left_window_size" => 2i64, "qk_matmul_output_mode" => 3i64 },
    );
    let outs = eval(&n, &[Some(&q), Some(&k), Some(&v), None, Some(&pk), Some(&pv)], 28).unwrap();
    assert_eq!(outs[0].shape, vec![1, 4, 2, 3]);
    assert_eq!(outs[1].shape, vec![1, 2, 5, 4]);
    assert_eq!(outs[2].shape, vec![1, 2, 5, 3]);
    assert_close(&outs[0].data, &[-0.19111447f32, -0.211459875f32, -0.512506723f32, 0.0767628253f32, -0.146778598f32, 0.165030032f32, -0.250118345f32, -0.14867422f32, -0.544755399f32, 0.0285262167f32, -0.205893099f32, 0.17979604f32, 0.175338671f32, 0.115991861f32, 0.348131776f32, 0.508356392f32, 0.00816106796f32, 0.213222563f32, 0.115369335f32, 0.123673275f32, 0.341041535f32, 0.775015473f32, 0.385325134f32, 0.19705157f32], 1e-5, "Attention_4d_Y");
    assert_close(&outs[3].data, &[0.0f32, 0.425800204f32, 0.237607241f32, 0.336592585f32, 0.0f32, 0.0f32, 0.0f32, 0.157273829f32, 0.320802063f32, 0.521924078f32, 0.0f32, 0.441668779f32, 0.159583658f32, 0.398747623f32, 0.0f32, 0.0f32, 0.0f32, 0.347110897f32, 0.277849972f32, 0.37503919f32, 0.0f32, 0.368391961f32, 0.214366928f32, 0.417241096f32, 0.0f32, 0.0f32, 0.0f32, 0.289442897f32, 0.454584807f32, 0.255972296f32, 0.0f32, 0.401462018f32, 0.20695965f32, 0.391578406f32, 0.0f32, 0.0f32, 0.0f32, 0.618067503f32, 0.145828679f32, 0.236103833f32], 1e-5, "Attention_qk_mode3");

    // 3D layout + nonpad_kv_seqlen + causal
    let q3 = Tensor::new(vec![2, 2, 8], vec![1.46330285f32, -1.18876302f32, -0.639751554f32, -0.926575959f32, -0.389809817f32, -1.3766861f32, 0.635150969f32, -0.222222701f32, -1.47080624f32, -1.0155791f32, 0.313513845f32, 0.83812654f32, 1.99673092f32, 2.91386247f32, 0.414409429f32, -0.989538133f32, -2.13204622f32, 0.267711461f32, -0.812941074f32, -0.415357262f32, -0.612096786f32, -0.14079088f32, 1.0659802f32, 0.157048568f32, -0.158634841f32, -1.03565371f32, -1.67468297f32, -0.486307919f32, -0.0537825525f32, 1.76792991f32, 0.130274519f32, 0.982739508f32]);
    let k3 = Tensor::new(vec![2, 4, 4], vec![-0.499295592f32, -1.1849438f32, -0.965116739f32, -0.725226045f32, 2.12846971f32, -0.821386695f32, 0.838489175f32, -0.90292716f32, 0.931573033f32, 0.384950966f32, -0.156637892f32, -0.0407625251f32, -0.654787719f32, 0.446072191f32, -0.454983473f32, -1.22560573f32, -1.27793753f32, 0.172587916f32, 1.57909131f32, 0.159991607f32, -0.118638329f32, 0.285826147f32, 1.30600178f32, 0.219382495f32, -0.410927236f32, 1.10628867f32, 0.428756446f32, 1.53575599f32, 0.183234438f32, -1.22446907f32, -1.36815917f32, 1.6509279f32]);
    let v3 = Tensor::new(vec![2, 4, 4], vec![1.72366571f32, -0.179519206f32, -0.383187324f32, 1.46144426f32, -1.10704565f32, -0.894726992f32, 0.643326819f32, -0.39460513f32, -0.00512186671f32, -0.163442895f32, 0.337574542f32, 1.40748191f32, 0.090584904f32, 0.64393878f32, -2.05017209f32, -0.0487184003f32, -0.843230247f32, -1.21881306f32, -0.87815237f32, -0.334123433f32, 0.915902555f32, -1.32639277f32, 0.0306314919f32, -0.484169424f32, -0.327673107f32, 1.00275779f32, 0.538115442f32, 1.33739805f32, -0.154505685f32, -0.69594264f32, -0.223858818f32, 0.242496789f32]);
    let np = Tensor::new(vec![2], vec![3.0, 2.0]);
    let n3 = Node::new(
        "att3", "Attention", &["Q", "K", "V", "", "", "", "np"], &["Y", "pk", "pv", "qk"],
        obj! { "is_causal" => 1i64, "q_num_heads" => 2i64, "kv_num_heads" => 1i64 },
    );
    let outs3 = eval(&n3, &[Some(&q3), Some(&k3), Some(&v3), None, None, None, Some(&np)], 28).unwrap();
    assert_eq!(outs3[0].shape, vec![2, 2, 8]);
    assert_close(&outs3[0].data, &[-0.457786083f32, -0.730685055f32, 0.40788278f32, 0.0311033409f32, 0.428249568f32, -0.506819129f32, 0.0865755081f32, 0.612061858f32, 1.12419772f32, -0.253254324f32, -0.149693042f32, 1.25367093f32, -0.543809056f32, -0.536925912f32, 0.483731985f32, 0.488402009f32, -0.843230247f32, -1.21881306f32, -0.87815237f32, -0.334123433f32, -0.843230247f32, -1.21881306f32, -0.87815237f32, -0.334123433f32, 0.0643135384f32, -1.27431393f32, -0.409307063f32, -0.41153276f32, 0.0716397464f32, -1.27476192f32, -0.405522317f32, -0.412157685f32], 1e-5, "Attention_3d_Y");
}

#[test]
fn causal_conv_with_state_parity() {
    let x1 = Tensor::new(vec![1, 2, 4], vec![0.176573351f32, -1.08438802f32, 0.0904897824f32, 0.228228331f32, 2.51747394f32, 1.87684464f32, -0.853243351f32, -0.287383348f32]);
    let x2 = Tensor::new(vec![1, 2, 2], vec![-1.46344197f32, -0.590707004f32, 0.315605015f32, 1.20585358f32]);
    let w = Tensor::new(vec![2, 1, 3], vec![-0.729083836f32, -0.654146433f32, -2.14728904f32, -0.162665918f32, -1.06241441f32, -0.529439449f32]);
    let b = Tensor::new(vec![2], vec![0.2, -0.3]);
    let n1 = Node::new("cc1", "CausalConvWithState", &["x", "w", "b"], &["y", "s"], obj! { "activation" => "silu" });
    let o1 = eval(&n1, &[Some(&x1), Some(&w), Some(&b)], 28).unwrap();
    assert_close(&o1[0].data, &[-0.081574358f32, 2.21467209f32, 0.376710147f32, 0.268592805f32, -0.266873538f32, -0.0736321211f32, -0.214363158f32, 0.277195275f32], 1e-5, "CausalConv_y1");
    assert_close(&o1[1].data, &[0.0904897824f32, 0.228228331f32, -0.853243351f32, -0.287383348f32], 1e-5, "CausalConv_s1");

    let n2 = Node::new("cc2", "CausalConvWithState", &["x", "w", "b", "ps"], &["y", "s"], obj! { "activation" => "silu" });
    let o2 = eval(&n2, &[Some(&x2), Some(&w), Some(&b), Some(&o1[1])], 28).unwrap();
    assert_close(&o2[0].data, &[2.995821f32, 2.04571176f32, -0.0113579584f32, -0.278169185f32], 1e-5, "CausalConv_y2");
    assert_close(&o2[1].data, &[-1.46344197f32, -0.590707004f32, 0.315605015f32, 1.20585358f32], 1e-5, "CausalConv_s2");
}

#[test]
fn linear_attention_gated_delta_parity() {
    let q = Tensor::new(vec![1, 3, 8], vec![-0.876860797f32, -0.0942625552f32, -1.75772834f32, -1.46704519f32, 2.12924719f32, -1.28742254f32, -1.09678555f32, 1.83691359f32, 2.90506721f32, -1.17156661f32, -0.368248969f32, 0.341555566f32, 1.72869766f32, -0.986857057f32, -0.245277852f32, 0.777337551f32, 0.434766084f32, -0.376156062f32, -0.133822963f32, -1.37489581f32, -0.238173738f32, -0.266387492f32, 0.232169896f32, -0.555327237f32]);
    let k = Tensor::new(vec![1, 3, 4], vec![0.471538514f32, 1.01271582f32, 0.155429333f32, 0.351756394f32, 0.0531553477f32, 8.43930902e-05f32, -0.721558034f32, 0.316494256f32, -0.0972865969f32, 2.09316826f32, 1.57335496f32, 0.385846555f32]);
    let v = Tensor::new(vec![1, 3, 3], vec![-0.763057232f32, -1.1124115f32, 1.19114292f32, 0.262749225f32, 0.480143398f32, -1.74458599f32, 0.927438498f32, 0.454420328f32, -1.11043072f32]);
    let dec = Tensor::new(vec![1, 3, 1], vec![-0.471524805f32, -0.263717204f32, -0.0524667986f32]);
    let beta = Tensor::new(vec![1, 3, 1], vec![0.389498174f32, 0.0672761053f32, 0.268034011f32]);
    let n = Node::new(
        "la", "LinearAttention", &["q", "k", "v", "", "dec", "beta"], &["y", "st"],
        obj! { "q_num_heads" => 2i64, "kv_num_heads" => 1i64, "update_rule" => "gated_delta" },
    );
    let outs = eval(&n, &[Some(&q), Some(&k), Some(&v), None, Some(&dec), Some(&beta)], 28).unwrap();
    assert_eq!(outs[0].shape, vec![1, 3, 6]);
    assert_eq!(outs[1].shape, vec![1, 1, 4, 3]);
    assert_close(&outs[0].data, &[0.192915648f32, 0.281239152f32, -0.301143974f32, -0.0261399169f32, -0.0381076932f32, 0.0408047587f32, -0.023349693f32, -0.0323150046f32, 0.0127424393f32, -0.00118163833f32, -4.11653054e-05f32, -0.0212641377f32, -0.239821717f32, -0.162974223f32, 0.335055768f32, -0.0202802494f32, 0.0151304454f32, 0.033943776f32], 1e-5, "LinearAttention_Y");
    assert_close(&outs[1].data, &[-0.139748231f32, -0.180158183f32, 0.207086578f32, 0.609012306f32, 0.387772977f32, -0.810097456f32, 0.576652229f32, 0.460309774f32, -0.733021557f32, 0.0819208696f32, 0.0292084739f32, -0.128925502f32], 1e-5, "LinearAttention_state");
}

// ---------------------------------------------------------------------------------------------
// 17–20: CumProd, LogCumSumExp, Det, GlobalLpPool

#[test]
fn cumprod_logcumsumexp_det_globallppool_parity() {
    let cpx = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 2.0, 0.5, 4.0, 1.5]);
    let ax = Tensor::scalar(1.0);
    let cp0 = eval(&Node::new("cp0", "CumProd", &["x", "a"], &["y"], obj! { "exclusive" => 0i64, "reverse" => 0i64 }), &[Some(&cpx), Some(&ax)], 28).unwrap();
    assert_close(&cp0[0].data, &[1.0f32, 2.0f32, 6.0f32, 24.0f32, 2.0f32, 1.0f32, 4.0f32, 6.0f32], 1e-5, "CumProd_inc");
    let cp1 = eval(&Node::new("cp1", "CumProd", &["x", "a"], &["y"], obj! { "exclusive" => 1i64, "reverse" => 1i64 }), &[Some(&cpx), Some(&ax)], 28).unwrap();
    assert_close(&cp1[0].data, &[24.0f32, 12.0f32, 4.0f32, 1.0f32, 3.0f32, 6.0f32, 1.5f32, 1.0f32], 1e-5, "CumProd_excrev");

    let lcx = Tensor::new(vec![2, 4], vec![0.0, 1.0, -2.0, 3.0, 10.0, 10.0, 10.0, 10.0]);
    let lc = eval(&Node::new("lc", "LogCumSumExp", &["x"], &["y"], obj! { "axis" => 1i64 }), &[Some(&lcx)], 29).unwrap();
    assert_close(&lc[0].data, &[0.0f32, 1.31326175f32, 1.34901226f32, 3.17551541f32, 10.0f32, 10.6931477f32, 11.0986128f32, 11.3862944f32], 1e-5, "LogCumSumExp");

    let dx = Tensor::new(vec![2, 3, 3], vec![1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 1.0, 0.0, 6.0, 2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0]);
    let dt = eval(&Node::new("dt", "Det", &["X"], &["Y"], Json::object()), &[Some(&dx)], 28).unwrap();
    assert_eq!(dt[0].shape, vec![2]);
    assert_close(&dt[0].data, &[22.0f32, 4.0f32], 1e-5, "Det");

    let gx = Tensor::new(vec![1, 2, 2, 2], vec![1.0, -2.0, 3.0, -4.0, 0.5, 0.5, -0.5, 1.5]);
    let gp2 = eval(&Node::new("gp2", "GlobalLpPool", &["X"], &["Y"], obj! { "p" => 2i64 }), &[Some(&gx)], 28).unwrap();
    assert_eq!(gp2[0].shape, vec![1, 2, 1, 1]);
    assert_close(&gp2[0].data, &[5.47722578f32, 1.73205078f32], 1e-5, "GlobalLpPool_p2");
    let gp1 = eval(&Node::new("gp1", "GlobalLpPool", &["X"], &["Y"], obj! { "p" => 1i64 }), &[Some(&gx)], 28).unwrap();
    assert_close(&gp1[0].data, &[10.0f32, 3.0f32], 1e-5, "GlobalLpPool_p1");
}

// ---------------------------------------------------------------------------------------------
// 21–28: AffineGrid, DeformConv, Col2Im, CenterCropPad, MaxRoiPool, MaxUnpool, RoiAlign, ImageDecoder

#[test]
fn affine_grid_2d_and_3d_parity() {
    let t2 = Tensor::new(vec![1, 2, 3], vec![0.5, -0.2, 0.1, 0.3, 0.8, -0.25]);
    let s2 = Tensor::new(vec![4], vec![1.0, 1.0, 3.0, 4.0]);
    let g0 = eval(&Node::new("ag0", "AffineGrid", &["t", "s"], &["g"], obj! { "align_corners" => 0i64 }), &[Some(&t2), Some(&s2)], 28).unwrap();
    assert_eq!(g0[0].shape, vec![1, 3, 4, 2]);
    assert_close(&g0[0].data, &[-0.141666666f32, -1.00833333f32, 0.108333334f32, -0.858333349f32, 0.358333349f32, -0.708333313f32, 0.608333349f32, -0.558333337f32, -0.275000006f32, -0.475000024f32, -0.0249999985f32, -0.325000018f32, 0.225000009f32, -0.174999997f32, 0.474999994f32, -0.0249999911f32, -0.408333331f32, 0.0583333336f32, -0.158333331f32, 0.208333343f32, 0.0916666687f32, 0.358333349f32, 0.341666669f32, 0.508333325f32], 1e-5, "AffineGrid_2d_ac0");
    let g1 = eval(&Node::new("ag1", "AffineGrid", &["t", "s"], &["g"], obj! { "align_corners" => 1i64 }), &[Some(&t2), Some(&s2)], 28).unwrap();
    assert_close(&g1[0].data, &[-0.199999988f32, -1.35000002f32, 0.13333334f32, -1.14999998f32, 0.466666669f32, -0.949999988f32, 0.800000012f32, -0.75f32, -0.400000006f32, -0.550000012f32, -0.0666666627f32, -0.349999994f32, 0.266666681f32, -0.149999991f32, 0.600000024f32, 0.0500000119f32, -0.600000024f32, 0.25f32, -0.266666681f32, 0.450000018f32, 0.0666666627f32, 0.650000036f32, 0.400000006f32, 0.850000024f32], 1e-5, "AffineGrid_2d_ac1");

    let t3 = Tensor::new(vec![1, 3, 4], vec![1.0, 0.1, 0.0, 0.2, 0.0, 0.9, -0.1, 0.0, 0.1, 0.0, 0.8, -0.3]);
    let s3 = Tensor::new(vec![5], vec![1.0, 1.0, 2.0, 2.0, 3.0]);
    let g3 = eval(&Node::new("ag3", "AffineGrid", &["t", "s"], &["g"], obj! { "align_corners" => 0i64 }), &[Some(&t3), Some(&s3)], 28).unwrap();
    assert_eq!(g3[0].shape, vec![1, 2, 2, 3, 3]);
    assert_close(&g3[0].data, &[-0.516666651f32, -0.399999976f32, -0.76666671f32, 0.150000006f32, -0.399999976f32, -0.700000048f32, 0.816666663f32, -0.399999976f32, -0.633333325f32, -0.416666657f32, 0.5f32, -0.76666671f32, 0.25f32, 0.5f32, -0.700000048f32, 0.916666687f32, 0.5f32, -0.633333325f32, -0.516666651f32, -0.5f32, 0.0333333276f32, 0.150000006f32, -0.5f32, 0.099999994f32, 0.816666663f32, -0.5f32, 0.166666657f32, -0.416666657f32, 0.399999976f32, 0.0333333276f32, 0.25f32, 0.399999976f32, 0.099999994f32, 0.916666687f32, 0.399999976f32, 0.166666657f32], 1e-5, "AffineGrid_3d_ac0");
}

#[test]
fn deform_conv_parity() {
    let x = Tensor::new(vec![1, 2, 4, 4], vec![0.152562514f32, 1.47149193f32, -2.5666585f32, -0.236850262f32, 0.17651242f32, 0.295993984f32, -0.371914595f32, -1.75672174f32, 0.327995479f32, 1.72735023f32, -1.5338614f32, 0.863828003f32, -0.328525215f32, -0.0613243468f32, -1.05289853f32, -0.334456176f32, 1.30004454f32, 0.582655251f32, 1.73231161f32, 1.17741191f32, 0.439086676f32, 1.74393451f32, 0.438993156f32, 0.827988148f32, -0.296570957f32, 0.0665458143f32, -0.697423816f32, 0.98958391f32, -1.1783036f32, 0.782350361f32, -0.190651059f32, 1.17124712f32]);
    let w = Tensor::new(vec![2, 2, 2, 2], vec![0.750868976f32, 1.82064617f32, 0.730774701f32, -1.5720402f32, -0.0669531748f32, -1.1720072f32, -0.51827985f32, 1.51122844f32, 0.637533784f32, -0.698930442f32, -1.01371741f32, 0.0327820927f32, -1.21656013f32, -0.671140254f32, 0.312009484f32, 1.15531206f32]);
    let off = Tensor::new(vec![1, 8, 3, 3], vec![0.304380745f32, -1.14564478f32, 0.152183369f32, 0.0360167883f32, 0.206945136f32, 0.808104813f32, -1.03161919f32, -0.295551717f32, 0.295453161f32, -0.790797174f32, 0.737974524f32, 0.184178308f32, 0.423291981f32, -0.285471827f32, 0.406881839f32, 0.534235775f32, 0.116439007f32, 0.117200449f32, 0.135171622f32, -0.431672633f32, -0.0737643391f32, -0.0762612671f32, 0.191696927f32, 0.499912113f32, -0.529268026f32, -0.0625045151f32, 0.740727782f32, -0.371794105f32, -0.411125004f32, 0.101153098f32, 0.422192603f32, 0.0057130279f32, 0.664480269f32, 0.428397f32, 0.420910031f32, 0.277058244f32, 1.16382658f32, -0.102580845f32, -1.0017612f32, 0.802127182f32, -0.228849709f32, 0.0539402217f32, 0.654775321f32, -0.801129758f32, -0.625823617f32, -0.800638974f32, -0.397068143f32, 0.219818309f32, 0.262093931f32, 0.138137087f32, -0.70638293f32, -1.15505171f32, 0.0271767918f32, -0.235888019f32, 0.229692891f32, 0.350976825f32, 0.0691207126f32, 0.380066544f32, 0.114605688f32, 0.265032351f32, -0.352336645f32, -0.0898057073f32, 0.098388046f32, 0.410264224f32, -0.19687058f32, 0.260583639f32, -0.132919401f32, -0.058771085f32, 0.414759517f32, -0.996530175f32, -0.648236156f32, -0.741092682f32]);
    let b = Tensor::new(vec![2], vec![0.25, -0.5]);
    let mask = Tensor::new(vec![1, 4, 3, 3], vec![0.849408865f32, 0.0572319403f32, 0.800963879f32, 0.92779541f32, 0.772108376f32, 0.698120773f32, 0.837980211f32, 0.040151298f32, 0.201782107f32, 0.124923676f32, 0.504530966f32, 0.745188117f32, 0.630011857f32, 0.851131082f32, 0.155212998f32, 0.734621108f32, 0.193041489f32, 0.270758748f32, 0.709904671f32, 0.980204761f32, 0.611543596f32, 0.0545003153f32, 0.616308987f32, 0.042350553f32, 0.884145737f32, 0.709578276f32, 0.173127845f32, 0.0917210057f32, 0.183533221f32, 0.980027199f32, 0.458560646f32, 0.784080923f32, 0.636408329f32, 0.572413146f32, 0.145130262f32, 0.946024477f32]);
    let n = Node::new(
        "dc", "DeformConv", &["X", "W", "offset", "B", "mask"], &["Y"],
        obj! { "kernel_shape" => Json::Array(vec![Json::Int(2), Json::Int(2)]), "strides" => Json::Array(vec![Json::Int(1), Json::Int(1)]), "pads" => Json::Array(vec![Json::Int(0); 4]), "dilations" => Json::Array(vec![Json::Int(1), Json::Int(1)]), "group" => 1i64, "offset_group" => 1i64 },
    );
    let y = eval(&n, &[Some(&x), Some(&w), Some(&off), Some(&b), Some(&mask)], 28).unwrap();
    assert_eq!(y[0].shape, vec![1, 2, 3, 3]);
    assert_close(&y[0].data, &[0.488230467f32, -0.813844264f32, -0.811444283f32, -1.01649344f32, 0.584697843f32, 0.105563223f32, -0.530176044f32, 0.83432287f32, 1.11098373f32, -0.817329645f32, -0.463098973f32, -1.04083252f32, -1.80310297f32, -2.20127535f32, -0.464838564f32, -2.41593337f32, -1.25597703f32, -0.449707508f32], 1e-5, "DeformConv");
}

#[test]
fn col2im_and_center_crop_pad_parity() {
    let c2i = Tensor::new(vec![1, 8, 4], (1..=32).map(|v| v as f32).collect());
    let img = Tensor::new(vec![2], vec![3.0, 3.0]);
    let blk = Tensor::new(vec![2], vec![2.0, 2.0]);
    let n = Node::new("c2i", "Col2Im", &["x", "i", "b"], &["y"], Json::object());
    let y = eval(&n, &[Some(&c2i), Some(&img), Some(&blk)], 28).unwrap();
    assert_eq!(y[0].shape, vec![1, 2, 3, 3]);
    assert_close(&y[0].data, &[1.0f32, 7.0f32, 6.0f32, 12.0f32, 34.0f32, 22.0f32, 11.0f32, 27.0f32, 16.0f32, 17.0f32, 39.0f32, 22.0f32, 44.0f32, 98.0f32, 54.0f32, 27.0f32, 59.0f32, 32.0f32], 1e-5, "Col2Im");

    let ccp_x = Tensor::new(vec![4, 5], (1..=20).map(|v| v as f32).collect());
    let ccp_s = Tensor::new(vec![2], vec![6.0, 3.0]);
    let nc = Node::new("ccp", "CenterCropPad", &["x", "s"], &["y"], obj! { "axes" => Json::Array(vec![Json::Int(0), Json::Int(1)]) });
    let yc = eval(&nc, &[Some(&ccp_x), Some(&ccp_s)], 28).unwrap();
    assert_eq!(yc[0].shape, vec![6, 3]);
    assert_close(&yc[0].data, &[0.0f32, 0.0f32, 0.0f32, 2.0f32, 3.0f32, 4.0f32, 7.0f32, 8.0f32, 9.0f32, 12.0f32, 13.0f32, 14.0f32, 17.0f32, 18.0f32, 19.0f32, 0.0f32, 0.0f32, 0.0f32], 0.0, "CenterCropPad");
}

#[test]
fn max_roi_pool_max_unpool_and_roi_align_parity() {
    let mrp_x = Tensor::new(vec![1, 2, 4, 4], (1..=32).map(|v| v as f32).collect());
    let mrp_rois = Tensor::new(vec![2, 5], vec![0.0, 0.0, 0.0, 3.0, 3.0, 0.0, 1.0, 1.0, 3.0, 2.0]);
    let nmrp = Node::new("mrp", "MaxRoiPool", &["X", "rois"], &["Y"], obj! { "pooled_shape" => Json::Array(vec![Json::Int(2), Json::Int(2)]), "spatial_scale" => 1.0 });
    let ymrp = eval(&nmrp, &[Some(&mrp_x), Some(&mrp_rois)], 28).unwrap();
    assert_eq!(ymrp[0].shape, vec![2, 2, 2, 2]);
    assert_close(&ymrp[0].data, &[6.0f32, 8.0f32, 14.0f32, 16.0f32, 22.0f32, 24.0f32, 30.0f32, 32.0f32, 7.0f32, 8.0f32, 11.0f32, 12.0f32, 23.0f32, 24.0f32, 27.0f32, 28.0f32], 1e-5, "MaxRoiPool");

    // MaxPool (returning real argmax indices) -> MaxUnpool
    let mp_x = Tensor::new(vec![1, 1, 4, 4], (1..=16).map(|v| v as f32).collect());
    let nmp = Node::new("mp", "MaxPool", &["X"], &["Y", "I"], obj! { "kernel_shape" => Json::Array(vec![Json::Int(2), Json::Int(2)]), "strides" => Json::Array(vec![Json::Int(2), Json::Int(2)]) });
    let mp_out = eval(&nmp, &[Some(&mp_x)], 28).unwrap();
    assert_close(&mp_out[1].data, &[5.0f32, 7.0f32, 13.0f32, 15.0f32], 0.0, "MaxPool_indices");
    let nmu = Node::new("mu", "MaxUnpool", &["X", "I"], &["Y"], obj! { "kernel_shape" => Json::Array(vec![Json::Int(2), Json::Int(2)]), "strides" => Json::Array(vec![Json::Int(2), Json::Int(2)]) });
    let mu_out = eval(&nmu, &[Some(&mp_out[0]), Some(&mp_out[1])], 28).unwrap();
    assert_eq!(mu_out[0].shape, vec![1, 1, 4, 4]);
    assert_close(&mu_out[0].data, &[0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 6.0f32, 0.0f32, 8.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 14.0f32, 0.0f32, 16.0f32], 0.0, "MaxUnpool");

    // RoiAlign (avg+half_pixel and max+output_half_pixel)
    let ra_x = Tensor::new(vec![1, 2, 5, 5], (1..=50).map(|v| v as f32 * 0.5).collect());
    let ra_rois = Tensor::new(vec![2, 4], vec![0.5, 0.5, 3.5, 4.0, 1.0, 0.0, 4.5, 4.5]);
    let ra_bi = Tensor::new(vec![2], vec![0.0, 0.0]);
    let nra1 = Node::new("ra1", "RoiAlign", &["X", "r", "b"], &["Y"], obj! {
        "mode" => "avg", "output_height" => 2i64, "output_width" => 2i64,
        "sampling_ratio" => 2i64, "spatial_scale" => 1.0, "coordinate_transformation_mode" => "half_pixel"
    });
    assert_close(&eval(&nra1, &[Some(&ra_x), Some(&ra_rois), Some(&ra_bi)], 28).unwrap()[0].data, &[3.0625f32, 3.8125f32, 7.4375f32, 8.1875f32, 15.5625f32, 16.3125f32, 19.9375f32, 20.6875f32, 2.75f32, 3.625f32, 8.375f32, 9.25f32, 15.25f32, 16.125f32, 20.875f32, 21.75f32], 1e-5, "RoiAlign_avg_hp");
    let nra2 = Node::new("ra2", "RoiAlign", &["X", "r", "b"], &["Y"], obj! {
        "mode" => "max", "output_height" => 2i64, "output_width" => 2i64,
        "sampling_ratio" => 2i64, "spatial_scale" => 1.0, "coordinate_transformation_mode" => "output_half_pixel"
    });
    assert_close(&eval(&nra2, &[Some(&ra_x), Some(&ra_rois), Some(&ra_bi)], 28).unwrap()[0].data, &[4.265625f32, 4.9765625f32, 5.4140625f32, 5.90625f32, 13.1523438f32, 13.9453125f32, 12.6328125f32, 13.234375f32, 3.07226562f32, 5.15625f32, 7.41210938f32, 11.71875f32, 8.98046875f32, 13.75f32, 15.46875f32, 23.4375f32], 1e-5, "RoiAlign_max_leg");
}

#[test]
fn image_decoder_png_bmp_ppm_and_macos_jpeg() {
    let want: &[f32] = &[255.0f32, 0.0f32, 0.0f32, 0.0f32, 255.0f32, 0.0f32, 0.0f32, 0.0f32, 255.0f32, 10.0f32, 20.0f32, 30.0f32, 100.0f32, 150.0f32, 200.0f32, 250.0f32, 240.0f32, 230.0f32];
    for (name, bytes) in [
        ("PNG", &[137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2, 0, 0, 0, 18, 22, 241, 77, 0, 0, 0, 25, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 192, 0, 198, 76, 220, 34, 114, 41, 211, 79, 252, 250, 240, 28, 0, 60, 240, 7, 209, 179, 166, 123, 143, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130] as &[u8]),
        ("BMP", &[66u8, 77, 78, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 24, 0, 0, 0, 0, 0, 24, 0, 0, 0, 196, 14, 0, 0, 196, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 20, 10, 200, 150, 100, 230, 240, 250, 0, 0, 0, 0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 0, 0] as &[u8]),
        ("PPM", &[80u8, 54, 10, 51, 32, 50, 10, 50, 53, 53, 10, 255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 100, 150, 200, 250, 240, 230] as &[u8]),
    ] {
        let stream = Tensor::new(vec![bytes.len()], bytes.iter().map(|&b| b as f32).collect());
        let n = Node::new("id", "ImageDecoder", &["s"], &["img"], obj! { "pixel_format" => "RGB" });
        let out = eval(&n, &[Some(&stream)], 28).unwrap();
        assert_eq!(out[0].shape, vec![2, 3, 3], "{name} shape");
        assert_close(&out[0].data, want, 0.0, name);
    }
    // Verify BGR and Grayscale pixel_format conversions on PNG
    let png_bytes: &[u8] = &[137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2, 0, 0, 0, 18, 22, 241, 77, 0, 0, 0, 25, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 192, 0, 198, 76, 220, 34, 114, 41, 211, 79, 252, 250, 240, 28, 0, 60, 240, 7, 209, 179, 166, 123, 143, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
    let stream = Tensor::new(vec![png_bytes.len()], png_bytes.iter().map(|&b| b as f32).collect());
    let bgr = eval(&Node::new("idb", "ImageDecoder", &["s"], &["img"], obj! { "pixel_format" => "BGR" }), &[Some(&stream)], 28).unwrap();
    assert_eq!(&bgr[0].data[..3], &[0.0, 0.0, 255.0]); // pure red RGB -> BGR (0, 0, 255)
    let gray = eval(&Node::new("idg", "ImageDecoder", &["s"], &["img"], obj! { "pixel_format" => "Grayscale" }), &[Some(&stream)], 28).unwrap();
    assert_eq!(gray[0].shape, vec![2, 3, 1]);

    #[cfg(target_os = "macos")]
    {
        let jpg_bytes: &[u8] = &[255u8, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 3, 3, 3, 3, 3, 2, 2, 3, 4, 3, 3, 4, 4, 4, 4, 4, 2, 3, 5, 5, 4, 4, 5, 4, 4, 4, 4, 255, 219, 0, 67, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 4, 3, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 255, 192, 0, 17, 8, 0, 2, 0, 3, 3, 1, 17, 0, 2, 17, 1, 3, 17, 1, 255, 196, 0, 31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 196, 0, 31, 1, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 17, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113, 19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 253, 180, 255, 0, 130, 80, 254, 197, 191, 177, 207, 198, 255, 0, 248, 38, 255, 0, 236, 105, 241, 75, 227, 71, 236, 155, 251, 52, 124, 94, 248, 157, 226, 223, 129, 90, 61, 207, 138, 190, 35, 124, 80, 248, 17, 225, 111, 31, 248, 239, 196, 210, 91, 198, 246, 118, 242, 106, 26, 189, 245, 140, 215, 119, 13, 21, 189, 181, 188, 8, 211, 72, 197, 99, 130, 52, 24, 85, 80, 63, 78, 143, 141, 254, 52, 120, 63, 66, 143, 135, 222, 18, 241, 126, 105, 146, 100, 24, 106, 116, 167, 71, 3, 151, 102, 24, 188, 14, 14, 148, 241, 52, 227, 138, 196, 74, 150, 27, 13, 90, 149, 26, 114, 175, 137, 173, 91, 17, 90, 80, 130, 117, 107, 213, 171, 90, 110, 85, 42, 74, 79, 143, 134, 114, 204, 183, 60, 193, 226, 179, 252, 239, 15, 12, 70, 63, 25, 140, 204, 49, 56, 138, 245, 97, 26, 149, 171, 226, 113, 56, 252, 77, 124, 70, 34, 181, 73, 167, 58, 181, 235, 214, 169, 58, 213, 170, 206, 82, 169, 86, 172, 231, 82, 114, 148, 228, 219, 255, 217];
        let jpg_stream = Tensor::new(vec![jpg_bytes.len()], jpg_bytes.iter().map(|&b| b as f32).collect());
        let n = Node::new("idj", "ImageDecoder", &["s"], &["img"], obj! { "pixel_format" => "RGB" });
        let out = eval(&n, &[Some(&jpg_stream)], 28).unwrap();
        assert_eq!(out[0].shape, vec![2, 3, 3]);
        // Compare 4:4:4 JPEG decode against PIL (allowing small IDCT/YCbCr rounding difference).
        assert_close(&out[0].data, &[255.0f32, 1.0f32, 0.0f32, 0.0f32, 255.0f32, 5.0f32, 1.0f32, 0.0f32, 254.0f32, 10.0f32, 20.0f32, 30.0f32, 101.0f32, 152.0f32, 199.0f32, 251.0f32, 239.0f32, 227.0f32], 6.0, "ImageDecoder_JPEG_macOS");
    }
}

// ---------------------------------------------------------------------------------------------
// 29–34: HannWindow, HammingWindow, BlackmanWindow, DFT, STFT, MelWeightMatrix

#[test]
fn window_functions_parity() {
    let size = Tensor::scalar(7.0);
    for (op, p0, p1) in [
        ("HannWindow", &[0.0f32, 0.25f32, 0.75f32, 1.0f32, 0.74999994f32, 0.249999896f32, 6.3201231e-17f32] as &[f32], &[0.0f32, 0.188255101f32, 0.611260474f32, 0.950484455f32, 0.950484395f32, 0.611260355f32, 0.188255087f32] as &[f32]),
        ("HammingWindow", &[0.0869565234f32, 0.315217406f32, 0.771739125f32, 1.0f32, 0.771739066f32, 0.315217316f32, 0.0869565234f32] as &[f32], &[0.0869565234f32, 0.258841634f32, 0.645063937f32, 0.954790115f32, 0.954790115f32, 0.645063818f32, 0.258841604f32] as &[f32]),
        ("BlackmanWindow", &[0.0f32, 0.129999995f32, 0.629999995f32, 1.0f32, 0.629999995f32, 0.129999995f32, 0.0f32] as &[f32], &[0.0f32, 0.0904534236f32, 0.459182948f32, 0.920363605f32, 0.920363605f32, 0.459182948f32, 0.0904534236f32] as &[f32]),
    ] {
        let y0 = eval(&Node::new("w0", op, &["s"], &["y"], obj! { "periodic" => 0i64 }), &[Some(&size)], 28).unwrap();
        assert_close(&y0[0].data, p0, 1e-5, &format!("{op}_p0"));
        let y1 = eval(&Node::new("w1", op, &["s"], &["y"], obj! { "periodic" => 1i64 }), &[Some(&size)], 28).unwrap();
        assert_close(&y1[0].data, p1, 1e-5, &format!("{op}_p1"));
    }
}

#[test]
fn dft_stft_and_mel_weight_matrix_parity() {
    let x = Tensor::new(vec![1, 6, 1], vec![1.0, 2.0, -1.0, 0.5, 3.0, -2.0]);
    let f1 = eval(&Node::new("d1", "DFT", &["x"], &["y"], obj! { "inverse" => 0i64, "onesided" => 1i64 }), &[Some(&x)], 28).unwrap();
    assert_eq!(f1[0].shape, vec![1, 4, 2]);
    assert_close(&f1[0].data, &[3.5f32, 0.0f32, -0.5f32, 0.0f32, 0.5f32, -6.92820311f32, 2.5f32, 0.0f32], 1e-4, "DFT_fwd_1s");

    let f2 = eval(&Node::new("d2", "DFT", &["x"], &["y"], obj! { "inverse" => 0i64, "onesided" => 0i64 }), &[Some(&x)], 28).unwrap();
    assert_eq!(f2[0].shape, vec![1, 6, 2]);
    assert_close(&f2[0].data, &[3.5f32, 0.0f32, -0.5f32, 0.0f32, 0.5f32, -6.92820311f32, 2.5f32, 0.0f32, 0.5f32, 6.92820311f32, -0.5f32, 0.0f32], 1e-4, "DFT_fwd_2s");

    let i2 = eval(&Node::new("d3", "DFT", &["x"], &["y"], obj! { "inverse" => 1i64, "onesided" => 0i64 }), &[Some(&f2[0])], 28).unwrap();
    assert_close(&i2[0].data, &[1.0f32, 0.0f32, 2.0f32, 0.0f32, -1.0f32, 0.0f32, 0.49999994f32, 0.0f32, 3.0f32, 0.0f32, -2.0f32, 0.0f32], 1e-4, "DFT_inv_2s");

    let i1 = eval(&Node::new("d4", "DFT", &["x"], &["y"], obj! { "inverse" => 1i64, "onesided" => 1i64 }), &[Some(&f1[0])], 28).unwrap();
    assert_eq!(i1[0].shape, vec![1, 6, 1]);
    assert_close(&i1[0].data, &[1.0f32, 2.0f32, -1.0f32, 0.49999994f32, 3.0f32, -2.0f32], 1e-4, "DFT_inv_1s");

    let sig = Tensor::new(vec![1, 10, 1], (1..=10).map(|v| v as f32 * 0.25).collect());
    let step = Tensor::scalar(2.0);
    let win = Tensor::new(vec![4], vec![0.0, 0.5, 1.0, 0.5]);
    let fl = Tensor::scalar(4.0);
    let st = eval(&Node::new("st", "STFT", &["s", "st", "w", "fl"], &["y"], obj! { "onesided" => 1i64 }), &[Some(&sig), Some(&step), Some(&win), Some(&fl)], 28).unwrap();
    assert_eq!(st[0].shape, vec![1, 4, 3, 2]);
    assert_close(&st[0].data, &[1.5f32, 0.0f32, -0.75f32, 0.25f32, 0.0f32, 0.0f32, 2.5f32, 0.0f32, -1.25f32, 0.25f32, 0.0f32, 0.0f32, 3.5f32, 0.0f32, -1.75f32, 0.25f32, 0.0f32, 0.0f32, 4.5f32, 0.0f32, -2.25f32, 0.25f32, 0.0f32, 0.0f32], 1e-4, "STFT");

    let m1 = eval(
        &Node::new("m1", "MelWeightMatrix", &["nb", "dl", "sr", "lo", "hi"], &["y"], Json::object()),
        &[Some(&Tensor::scalar(4.0)), Some(&Tensor::scalar(8.0)), Some(&Tensor::scalar(8000.0)), Some(&Tensor::scalar(100.0)), Some(&Tensor::scalar(3800.0))],
        28,
    ).unwrap();
    assert_eq!(m1[0].shape, vec![5, 4]);
    assert_close(&m1[0].data, &[1.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], 1e-5, "MelWeightMatrix");

    let m2 = eval(
        &Node::new("m2", "MelWeightMatrix", &["nb", "dl", "sr", "lo", "hi"], &["y"], Json::object()),
        &[Some(&Tensor::scalar(4.0)), Some(&Tensor::scalar(32.0)), Some(&Tensor::scalar(16000.0)), Some(&Tensor::scalar(80.0)), Some(&Tensor::scalar(7600.0))],
        28,
    ).unwrap();
    assert_eq!(m2[0].shape, vec![17, 4]);
    assert_close(&m2[0].data, &[1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.5f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.666666687f32, 0.333333343f32, 0.0f32, 0.0f32, 0.333333343f32, 0.666666687f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.75f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.0f32, 0.0f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], 1e-5, "MelWeightMatrix_rich");
}

// ---------------------------------------------------------------------------------------------
// 35–40: RandomNormal, RandomNormalLike, RandomUniform, RandomUniformLike, Bernoulli, Multinomial

#[test]
fn random_and_sampling_ops_distribution_and_determinism() {
    let rn = Node::new("rn", "RandomNormal", &[], &["y"], obj! { "shape" => Json::Array(vec![Json::Int(4000)]), "mean" => 2.5, "scale" => 0.75, "seed" => 42.0 });
    let a = eval(&rn, &[], 28).unwrap();
    let b = eval(&rn, &[], 28).unwrap();
    assert_eq!(a[0].data, b[0].data, "seeded RandomNormal must be deterministic");
    let mean = a[0].data.iter().sum::<f32>() / a[0].data.len() as f32;
    let var = a[0].data.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / a[0].data.len() as f32;
    assert!((mean - 2.5).abs() < 0.06, "RandomNormal mean={mean}");
    assert!((var.sqrt() - 0.75).abs() < 0.06, "RandomNormal std={}", var.sqrt());

    let like = Tensor::new(vec![2, 3], vec![0.0; 6]);
    let rnl = eval(&Node::new("rnl", "RandomNormalLike", &["x"], &["y"], obj! { "seed" => 7.0 }), &[Some(&like)], 28).unwrap();
    assert_eq!(rnl[0].shape, vec![2, 3]);

    let ru = eval(&Node::new("ru", "RandomUniform", &[], &["y"], obj! { "shape" => Json::Array(vec![Json::Int(4000)]), "low" => -2.0, "high" => 4.0, "seed" => 9.0 }), &[], 28).unwrap();
    assert!(ru[0].data.iter().all(|&v| (-2.0..=4.0).contains(&v)));
    let umean = ru[0].data.iter().sum::<f32>() / ru[0].data.len() as f32;
    assert!((umean - 1.0).abs() < 0.1, "RandomUniform mean={umean}");

    let rul = eval(&Node::new("rul", "RandomUniformLike", &["x"], &["y"], obj! { "low" => 1.0, "high" => 2.0, "seed" => 3.0 }), &[Some(&like)], 28).unwrap();
    assert_eq!(rul[0].shape, vec![2, 3]);
    assert!(rul[0].data.iter().all(|&v| (1.0..=2.0).contains(&v)));

    // Bernoulli: p=0 always 0, p=1 always 1, p=0.35 empirical rate ~0.35
    let bp = Tensor::new(vec![2], vec![0.0, 1.0]);
    let bo = eval(&Node::new("b0", "Bernoulli", &["p"], &["y"], obj! { "seed" => 1.0 }), &[Some(&bp)], 28).unwrap();
    assert_eq!(bo[0].data, vec![0.0, 1.0]);
    let bp35 = Tensor::new(vec![4000], vec![0.35; 4000]);
    let bo35 = eval(&Node::new("b1", "Bernoulli", &["p"], &["y"], obj! { "seed" => 11.0 }), &[Some(&bp35)], 28).unwrap();
    let rate = bo35[0].data.iter().sum::<f32>() / 4000.0;
    assert!((rate - 0.35).abs() < 0.03, "Bernoulli rate={rate}");

    // Multinomial: strongly peaked row always picks class 2; uniform row picks all 3 classes
    let logits = Tensor::new(vec![2, 3], vec![-100.0, -100.0, 10.0, 0.0, 0.0, 0.0]);
    let mn = eval(&Node::new("mn", "Multinomial", &["x"], &["y"], obj! { "sample_size" => 300i64, "seed" => 13.0 }), &[Some(&logits)], 28).unwrap();
    assert_eq!(mn[0].shape, vec![2, 300]);
    assert!(mn[0].data[..300].iter().all(|&c| c == 2.0));
    let mut counts = [0usize; 3];
    for &c in &mn[0].data[300..] {
        counts[c as usize] += 1;
    }
    assert!(counts.iter().all(|&c| (60..=140).contains(&c)), "Multinomial uniform counts={counts:?}");
}

// ---------------------------------------------------------------------------------------------
// 41–42: NegativeLogLikelihoodLoss, SoftmaxCrossEntropyLoss

#[test]
fn nll_and_softmax_cross_entropy_loss_parity() {
    let x = Tensor::new(vec![3, 3], vec![-1.2, -0.5, -2.0, -0.3, -1.8, -0.9, -0.7, -0.7, -0.7]);
    let t = Tensor::new(vec![3], vec![1.0, 2.0, -100.0]);
    let w = Tensor::new(vec![3], vec![0.5, 2.0, 1.5]);
    let nm = Node::new("nll1", "NegativeLogLikelihoodLoss", &["x", "t", "w"], &["y"], obj! { "reduction" => "mean", "ignore_index" => -100i64 });
    assert_close(&eval(&nm, &[Some(&x), Some(&t), Some(&w)], 28).unwrap()[0].data, &[0.671428561f32], 1e-5, "NLL_mean");
    let nn = Node::new("nll2", "NegativeLogLikelihoodLoss", &["x", "t", "w"], &["y"], obj! { "reduction" => "none", "ignore_index" => -100i64 });
    assert_close(&eval(&nn, &[Some(&x), Some(&t), Some(&w)], 28).unwrap()[0].data, &[1.0f32, 1.3499999f32, 0.0f32], 1e-5, "NLL_none");

    let scores = Tensor::new(vec![3, 3], vec![1.0, 2.0, -0.5, -1.0, 0.5, 2.5, 0.0, 0.0, 0.0]);
    let nsce = Node::new("sce", "SoftmaxCrossEntropyLoss", &["x", "t", "w"], &["y", "lp"], obj! { "reduction" => "mean", "ignore_index" => -100i64 });
    let out = eval(&nsce, &[Some(&scores), Some(&t), Some(&w)], 28).unwrap();
    assert_close(&out[0].data, &[0.2779558f32], 1e-5, "SCE_loss");
    assert_close(&out[1].data, &[-1.371539f32, -0.371538997f32, -2.87153888f32, -3.65317822f32, -2.15317822f32, -0.15317823f32, -1.09861231f32, -1.09861231f32, -1.09861231f32], 1e-5, "SCE_logprob");
}

// ---------------------------------------------------------------------------------------------
// 43–45: DequantizePacked, Pack, Unpack

#[test]
fn dequantize_packed_pack_and_unpack_parity() {
    // Hand-constructed Q4_0 block (18 bytes = f16 scale 1.0 [0x00, 0x3C] + 16 packed bytes = 32 values)
    let mut raw = vec![0x00u8, 0x3Cu8]; // f16 1.0
    for i in 0..16u8 {
        let lo = (i % 8) + 8;
        let hi = 8 - (i % 4);
        raw.push((hi << 4) | lo);
    }
    let mut expected = Vec::new();
    modeldive_core::readers::quant::decode(2, &raw, &mut expected);
    let inp = Tensor::new(vec![18], raw.iter().map(|&b| b as f32).collect());
    let ndp = Node::new("dp", "DequantizePacked", &["x"], &["y"], obj! { "format" => "gguf:q4_0", "shape" => Json::Array(vec![Json::Int(1), Json::Int(32)]) });
    let y = eval(&ndp, &[Some(&inp)], 29).unwrap();
    assert_eq!(y[0].shape, vec![1, 32]);
    assert_close(&y[0].data, &expected, 1e-6, "DequantizePacked_q4_0");

    // Official ONNX opset 29 Pack & Unpack spec examples:
    // 1. bits=3 UINT8: [0..=7] -> [136, 198, 250]
    let x3 = Tensor::new(vec![8], (0..8).map(|v| v as f32).collect());
    let pk3 = eval(&Node::new("pk3", "Pack", &["X"], &["Y"], obj! { "bits" => 3i64 }), &[Some(&x3)], 29).unwrap();
    assert_eq!(pk3[0].shape, vec![3]);
    assert_eq!(pk3[0].data, vec![136.0, 198.0, 250.0]);
    let un3 = eval(&Node::new("un3", "Unpack", &["X", "c"], &["Y"], obj! { "bits" => 3i64 }), &[Some(&pk3[0]), Some(&Tensor::scalar(8.0))], 29).unwrap();
    assert_eq!(un3[0].data, x3.data);

    // 2. bits=5 2D UINT8: [[1, 2, 3], [31, 0, 16]] -> [[65, 12], [31, 64]]
    let x5 = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 31.0, 0.0, 16.0]);
    let pk5 = eval(&Node::new("pk5", "Pack", &["X"], &["Y"], obj! { "bits" => 5i64 }), &[Some(&x5)], 29).unwrap();
    assert_eq!(pk5[0].shape, vec![2, 2]);
    assert_eq!(pk5[0].data, vec![65.0, 12.0, 31.0, 64.0]);
    let un5 = eval(&Node::new("un5", "Unpack", &["X", "c"], &["Y"], obj! { "bits" => 5i64 }), &[Some(&pk5[0]), Some(&Tensor::scalar(3.0))], 29).unwrap();
    assert_eq!(un5[0].data, x5.data);

    // 3. bits=5 UINT32 storage (output_type=12): [1, 2, 3] -> [3137]
    let x5u32 = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
    let pk5w = eval(&Node::new("pk5w", "Pack", &["X"], &["Y"], obj! { "bits" => 5i64, "output_type" => 12i64 }), &[Some(&x5u32)], 29).unwrap();
    assert_eq!(pk5w[0].data, vec![3137.0]);
    let sc_u32 = scope_with(29, &[("X", "uint32")]);
    let un5w = eval_with_scope(&Node::new("un5w", "Unpack", &["X", "c"], &["Y"], obj! { "bits" => 5i64 }), &[Some(&pk5w[0]), Some(&Tensor::scalar(3.0))], &sc_u32).unwrap();
    assert_eq!(un5w[0].data, x5u32.data);

    // 4. Grouped ternary packing (radix=3, group_size=5): [0, 1, 2, 1, 2] -> 0+3+18+27+162 = 210
    let xt = Tensor::new(vec![5], vec![0.0, 1.0, 2.0, 1.0, 2.0]);
    let pkt = eval(&Node::new("pkt", "Pack", &["X"], &["Y"], obj! { "radix" => 3i64, "group_size" => 5i64 }), &[Some(&xt)], 29).unwrap();
    assert_eq!(pkt[0].data, vec![210.0]);
    let unt = eval(&Node::new("unt", "Unpack", &["X", "c"], &["Y"], obj! { "radix" => 3i64, "group_size" => 5i64 }), &[Some(&pkt[0]), Some(&Tensor::scalar(5.0))], 29).unwrap();
    assert_eq!(unt[0].data, xt.data);
}

// ---------------------------------------------------------------------------------------------
// 46–54: Optional*, ReverseSequence, Unique, RegexFullMatch, StringConcat, StringSplit, TfIdfVectorizer

#[test]
fn optional_ops_parity() {
    let x = Tensor::new(vec![2], vec![3.0, 4.0]);
    let opt_some = eval(&Node::new("o1", "Optional", &["x"], &["y"], Json::object()), &[Some(&x)], 28).unwrap();
    let opt_none = eval(&Node::new("o2", "Optional", &[], &["y"], Json::object()), &[], 28).unwrap();

    let has1 = eval(&Node::new("h1", "OptionalHasElement", &["x"], &["y"], Json::object()), &[Some(&opt_some[0])], 28).unwrap();
    let has0 = eval(&Node::new("h0", "OptionalHasElement", &["x"], &["y"], Json::object()), &[Some(&opt_none[0])], 28).unwrap();
    assert_eq!(has1[0].data, vec![1.0]);
    assert_eq!(has0[0].data, vec![0.0]);

    let got = eval(&Node::new("g1", "OptionalGetElement", &["x"], &["y"], Json::object()), &[Some(&opt_some[0])], 28).unwrap();
    assert_eq!(got[0].data, vec![3.0, 4.0]);
    assert!(eval(&Node::new("g0", "OptionalGetElement", &["x"], &["y"], Json::object()), &[Some(&opt_none[0])], 28).is_err());
}

#[test]
fn reverse_sequence_and_unique_parity() {
    let x = Tensor::new(vec![4, 4], (1..=16).map(|v| v as f32).collect());
    let lens = Tensor::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let r0 = eval(&Node::new("rs0", "ReverseSequence", &["x", "l"], &["y"], obj! { "time_axis" => 0i64, "batch_axis" => 1i64 }), &[Some(&x), Some(&lens)], 28).unwrap();
    assert_close(&r0[0].data, &[1.0f32, 6.0f32, 11.0f32, 16.0f32, 5.0f32, 2.0f32, 7.0f32, 12.0f32, 9.0f32, 10.0f32, 3.0f32, 8.0f32, 13.0f32, 14.0f32, 15.0f32, 4.0f32], 0.0, "ReverseSequence_t0b1");
    let r1 = eval(&Node::new("rs1", "ReverseSequence", &["x", "l"], &["y"], obj! { "time_axis" => 1i64, "batch_axis" => 0i64 }), &[Some(&x), Some(&lens)], 28).unwrap();
    assert_close(&r1[0].data, &[1.0f32, 2.0f32, 3.0f32, 4.0f32, 6.0f32, 5.0f32, 7.0f32, 8.0f32, 11.0f32, 10.0f32, 9.0f32, 12.0f32, 16.0f32, 15.0f32, 14.0f32, 13.0f32], 0.0, "ReverseSequence_t1b0");

    let uq_x = Tensor::new(vec![6], vec![2.0, 1.0, 1.0, 3.0, 4.0, 3.0]);
    let us = eval(&Node::new("u1", "Unique", &["x"], &["y", "i", "inv", "c"], obj! { "sorted" => 1i64 }), &[Some(&uq_x)], 28).unwrap();
    assert_close(&us[0].data, &[1.0f32, 2.0f32, 3.0f32, 4.0f32], 0.0, "Unique_sorted_Y");
    assert_close(&us[1].data, &[1.0f32, 0.0f32, 3.0f32, 4.0f32], 0.0, "Unique_sorted_idx");
    assert_close(&us[2].data, &[1.0f32, 0.0f32, 0.0f32, 2.0f32, 3.0f32, 2.0f32], 0.0, "Unique_sorted_inv");
    assert_close(&us[3].data, &[2.0f32, 1.0f32, 2.0f32, 1.0f32], 0.0, "Unique_sorted_cnt");

    let uu = eval(&Node::new("u0", "Unique", &["x"], &["y", "i", "inv", "c"], obj! { "sorted" => 0i64 }), &[Some(&uq_x)], 28).unwrap();
    assert_close(&uu[0].data, &[2.0f32, 1.0f32, 3.0f32, 4.0f32], 0.0, "Unique_unsorted_Y");
    assert_close(&uu[1].data, &[0.0f32, 1.0f32, 3.0f32, 4.0f32], 0.0, "Unique_unsorted_idx");
    assert_close(&uu[2].data, &[0.0f32, 1.0f32, 1.0f32, 2.0f32, 3.0f32, 2.0f32], 0.0, "Unique_unsorted_inv");
    assert_close(&uu[3].data, &[1.0f32, 2.0f32, 2.0f32, 1.0f32], 0.0, "Unique_unsorted_cnt");
}

#[test]
fn string_ops_and_tfidf_vectorizer_parity() {
    // RegexFullMatch (full match vs partial match vs empty string)
    let sx = Tensor::strings(vec![4], vec!["abc123".into(), "abc123!".into(), "xyz".into(), "".into()]);
    let rfm = eval(&Node::new("rfm", "RegexFullMatch", &["x"], &["y"], obj! { "pattern" => "[a-z]+[0-9]+" }), &[Some(&sx)], 28).unwrap();
    assert_eq!(rfm[0].data, vec![1.0, 0.0, 0.0, 0.0]);
    let rfm_empty = eval(&Node::new("rfme", "RegexFullMatch", &["x"], &["y"], obj! { "pattern" => "" }), &[Some(&sx)], 28).unwrap();
    assert_eq!(rfm_empty[0].data, vec![0.0, 0.0, 0.0, 1.0]);

    // StringConcat with broadcasting
    let sa = Tensor::strings(vec![2, 1], vec!["hello ".into(), "bye ".into()]);
    let sb = Tensor::strings(vec![1, 2], vec!["world".into(), "onnx".into()]);
    let sc = eval(&Node::new("sc", "StringConcat", &["a", "b"], &["z"], Json::object()), &[Some(&sa), Some(&sb)], 28).unwrap();
    assert_eq!(sc[0].shape, vec![2, 2]);
    assert_eq!(sc[0].as_strings().unwrap(), &["hello world", "hello onnx", "bye world", "bye onnx"]);

    // StringSplit (delimiter + maxsplit + default whitespace)
    let sp_in = Tensor::strings(vec![2], vec!["a,b,c,d".into(), "x,y".into()]);
    let sp = eval(&Node::new("sp", "StringSplit", &["x"], &["y", "z"], obj! { "delimiter" => ",", "maxsplit" => 2i64 }), &[Some(&sp_in)], 28).unwrap();
    assert_eq!(sp[0].shape, vec![2, 3]);
    assert_eq!(sp[0].as_strings().unwrap(), &["a", "b", "c,d", "x", "y", ""]);
    assert_eq!(sp[1].data, vec![3.0, 2.0]);

    // TfIdfVectorizer
    let tf_x = Tensor::new(vec![2, 6], vec![1.0, 1.0, 3.0, 3.0, 3.0, 7.0, 8.0, 6.0, 7.0, 5.0, 6.0, 8.0]);
    let ntf = Node::new("tf", "TfIdfVectorizer", &["x"], &["y"], obj! {
        "mode" => "TFIDF", "min_gram_length" => 1i64, "max_gram_length" => 2i64, "max_skip_count" => 0i64,
        "ngram_counts" => Json::Array(vec![Json::Int(0), Json::Int(4)]),
        "ngram_indexes" => Json::Array(vec![0, 1, 2, 3, 4, 5, 6].into_iter().map(Json::Int).collect()),
        "pool_int64s" => Json::Array(vec![2, 3, 5, 4, 5, 6, 7, 8, 6, 7].into_iter().map(Json::Int).collect()),
        "weights" => Json::Array(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].into_iter().map(Json::Float).collect()),
    });
    let ytf = eval(&ntf, &[Some(&tf_x)], 28).unwrap();
    assert_eq!(ytf[0].shape, vec![2, 7]);
    assert_close(&ytf[0].data, &[0.0f32, 6.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 3.0f32, 0.0f32, 5.0f32, 0.0f32, 7.0f32], 1e-5, "TfIdfVectorizer");
}

// ---------------------------------------------------------------------------------------------
// Opset 19–29 & ai.onnx.ml 4–5 updates

#[test]
fn opset_19_to_29_semantics_parity() {
    // Pad opset 19 wrap mode
    let px = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let pp = Tensor::new(vec![4], vec![1.0, 2.0, 1.0, 1.0]);
    let py = eval(&Node::new("pw", "Pad", &["x", "p"], &["y"], obj! { "mode" => "wrap" }), &[Some(&px), Some(&pp)], 28).unwrap();
    assert_eq!(py[0].shape, vec![4, 6]);
    assert_close(&py[0].data, &[5.0f32, 6.0f32, 4.0f32, 5.0f32, 6.0f32, 4.0f32, 2.0f32, 3.0f32, 1.0f32, 2.0f32, 3.0f32, 1.0f32, 5.0f32, 6.0f32, 4.0f32, 5.0f32, 6.0f32, 4.0f32, 2.0f32, 3.0f32, 1.0f32, 2.0f32, 3.0f32, 1.0f32], 0.0, "Pad_wrap");

    // SpaceToDepth opset 28 DCR vs CRD
    let s2d = Tensor::new(vec![1, 2, 4, 4], (1..=32).map(|v| v as f32).collect());
    let dcr = eval(&Node::new("s1", "SpaceToDepth", &["x"], &["y"], obj! { "blocksize" => 2i64, "mode" => "DCR" }), &[Some(&s2d)], 28).unwrap();
    assert_close(&dcr[0].data, &[1.0f32, 3.0f32, 9.0f32, 11.0f32, 17.0f32, 19.0f32, 25.0f32, 27.0f32, 2.0f32, 4.0f32, 10.0f32, 12.0f32, 18.0f32, 20.0f32, 26.0f32, 28.0f32, 5.0f32, 7.0f32, 13.0f32, 15.0f32, 21.0f32, 23.0f32, 29.0f32, 31.0f32, 6.0f32, 8.0f32, 14.0f32, 16.0f32, 22.0f32, 24.0f32, 30.0f32, 32.0f32], 0.0, "SpaceToDepth_DCR");
    let crd = eval(&Node::new("s2", "SpaceToDepth", &["x"], &["y"], obj! { "blocksize" => 2i64, "mode" => "CRD" }), &[Some(&s2d)], 28).unwrap();
    assert_close(&crd[0].data, &[1.0f32, 3.0f32, 9.0f32, 11.0f32, 2.0f32, 4.0f32, 10.0f32, 12.0f32, 5.0f32, 7.0f32, 13.0f32, 15.0f32, 6.0f32, 8.0f32, 14.0f32, 16.0f32, 17.0f32, 19.0f32, 25.0f32, 27.0f32, 18.0f32, 20.0f32, 26.0f32, 28.0f32, 21.0f32, 23.0f32, 29.0f32, 31.0f32, 22.0f32, 24.0f32, 30.0f32, 32.0f32], 0.0, "SpaceToDepth_CRD");

    // GridSample opset 20 3D volumetric trilinear ("linear")
    let gs3_x = Tensor::new(vec![1, 1, 2, 2, 2], (1..=8).map(|v| v as f32).collect());
    let gs3_g = Tensor::new(vec![1, 1, 1, 2, 3], vec![0.0, 0.0, 0.0, -1.0, 1.0, 0.5]);
    let gs3 = eval(&Node::new("gs3", "GridSample", &["x", "g"], &["y"], obj! { "mode" => "linear", "padding_mode" => "border", "align_corners" => 1i64 }), &[Some(&gs3_x), Some(&gs3_g)], 28).unwrap();
    assert_close(&gs3[0].data, &[4.5f32, 6.0f32], 1e-5, "GridSample_3d");

    // Cast opset 19–28: FP8 E4M3FN (saturate=1 vs 0), INT4, FLOAT4E2M1, BF16
    let cx = Tensor::new(vec![4], vec![500.0, -500.0, 1.5, 0.125]);
    let cf8_sat = eval(&Node::new("c1", "Cast", &["x"], &["y"], obj! { "to" => 17i64, "saturate" => 1i64 }), &[Some(&cx)], 28).unwrap();
    assert_close(&cf8_sat[0].data, &[448.0, -448.0, 1.5, 0.125], 1e-6, "Cast_f8e4m3_sat");
    let cf8_nosat = eval(&Node::new("c2", "Cast", &["x"], &["y"], obj! { "to" => 17i64, "saturate" => 0i64 }), &[Some(&cx)], 28).unwrap();
    assert!(cf8_nosat[0].data[0].is_nan() && cf8_nosat[0].data[1].is_nan());
    let ci4 = eval(&Node::new("c3", "Cast", &["x"], &["y"], obj! { "to" => 22i64 }), &[Some(&Tensor::new(vec![4], vec![-10.0, -3.7, 2.9, 9.0]))], 28).unwrap();
    assert_eq!(ci4[0].data, vec![-8.0, -3.0, 2.0, 7.0]);
    let cf4 = eval(&Node::new("c4", "Cast", &["x"], &["y"], obj! { "to" => 23i64 }), &[Some(&Tensor::new(vec![4], vec![0.4, 1.2, 5.5, -10.0]))], 28).unwrap();
    assert_eq!(cf4[0].data, vec![0.5, 1.0, 6.0, -6.0]);
}

#[test]
fn ai_onnx_ml_opset_4_and_5_parity() {
    // TreeEnsemble opset 5 (unified interior nodes + BRANCH_MEMBER + leaf arrays)
    let te_x = Tensor::new(vec![3, 2], vec![0.5, 2.0, 2.5, 1.0, 0.5, 5.0]);
    let te_n = Node::new("te", "TreeEnsemble", &["X"], &["Y"], obj! {
        "n_targets" => 1i64,
        "aggregate_function" => 1i64,
        "post_transform" => 0i64,
        "tree_roots" => Json::Array(vec![Json::Int(0)]),
        "nodes_featureids" => Json::Array(vec![Json::Int(0), Json::Int(1)]),
        "nodes_modes" => tensor_attr(&[2], "uint8", &[0.0, 6.0]),
        "nodes_splits" => tensor_attr(&[2], "float32", &[1.0, 0.0]),
        "nodes_trueleafs" => Json::Array(vec![Json::Int(0), Json::Int(1)]),
        "nodes_truenodeids" => Json::Array(vec![Json::Int(1), Json::Int(0)]),
        "nodes_falseleafs" => Json::Array(vec![Json::Int(1), Json::Int(1)]),
        "nodes_falsenodeids" => Json::Array(vec![Json::Int(2), Json::Int(1)]),
        "nodes_missing_value_tracks_true" => Json::Array(vec![Json::Int(0), Json::Int(0)]),
        "membership_values" => tensor_attr(&[3], "float32", &[2.0, 3.0, f32::NAN]),
        "leaf_targetids" => Json::Array(vec![Json::Int(0), Json::Int(0), Json::Int(0)]),
        "leaf_weights" => tensor_attr(&[3], "float32", &[10.0, 20.0, 30.0]),
    });
    let te_y = eval(&te_n, &[Some(&te_x)], 28).unwrap();
    assert_eq!(te_y[0].shape, vec![3, 1]);
    assert_close(&te_y[0].data, &[10.0f32, 30.0f32, 20.0f32], 1e-5, "TreeEnsemble_v5");

    // TreeEnsemble opset 5 PROBIT post_transform (p=0.5 -> 0.0, p=0.8413447 -> ~1.0)
    let te_p = Node::new("tep", "TreeEnsemble", &["X"], &["Y"], obj! {
        "n_targets" => 1i64, "aggregate_function" => 1i64, "post_transform" => 4i64,
        "tree_roots" => Json::Array(vec![Json::Int(0)]),
        "nodes_featureids" => Json::Array(vec![Json::Int(0)]),
        "nodes_modes" => tensor_attr(&[1], "uint8", &[0.0]),
        "nodes_splits" => tensor_attr(&[1], "float32", &[0.0]),
        "nodes_trueleafs" => Json::Array(vec![Json::Int(1)]),
        "nodes_truenodeids" => Json::Array(vec![Json::Int(0)]),
        "nodes_falseleafs" => Json::Array(vec![Json::Int(1)]),
        "nodes_falsenodeids" => Json::Array(vec![Json::Int(1)]),
        "leaf_targetids" => Json::Array(vec![Json::Int(0), Json::Int(0)]),
        "leaf_weights" => tensor_attr(&[2], "float32", &[0.5, 0.8413447]),
    });
    let py = eval(&te_p, &[Some(&Tensor::new(vec![2, 1], vec![-1.0, 1.0]))], 28).unwrap();
    assert_close(&py[0].data, &[0.0, 1.0], 1e-3, "TreeEnsemble_v5_PROBIT");

    // LabelEncoder opset 4 tensor attributes + duplicate key (last wins)
    let le_x = Tensor::new(vec![3], vec![10.0, 20.0, 30.0]);
    let le_n = Node::new("le", "LabelEncoder", &["X"], &["Y"], obj! {
        "keys_tensor" => tensor_attr(&[3], "float32", &[10.0, 20.0, 10.0]),
        "values_tensor" => tensor_attr(&[3], "float32", &[999.0, 200.0, 100.0]),
        "default_tensor" => tensor_attr(&[1], "float32", &[-1.0]),
    });
    let le_y = eval(&le_n, &[Some(&le_x)], 28).unwrap();
    assert_close(&le_y[0].data, &[100.0f32, 200.0f32, -1.0f32], 0.0, "LabelEncoder_v4");
}
