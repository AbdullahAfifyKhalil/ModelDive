//! A small builder for the ONNX-style graph JSON that `engine::graph` runs, shared by the readers
//! that lower layer lists (Caffe, Darknet, NCNN, MNN, MXNet, PaddlePaddle).
//!
//! Weights with more than 16 values become tensors of the source (shown in the views, read by name
//! when the graph runs); small values become `Constant` nodes.

use std::collections::HashMap;

use super::memory::MemorySource;
use crate::{obj, Json};

/// Largest tensor a lowering reader decodes (elements).
pub const MAX_NUMEL: u64 = 1 << 28;

#[derive(Default)]
pub struct Net {
    pub nodes: Vec<Json>,
    pub inputs: Vec<Json>,
    pub outputs: Vec<Json>,
    count: usize,
    /// Static shapes where known (NCHW).
    pub shapes: HashMap<String, Vec<i64>>,
}

/// Product of dims as u64, saturating; negative dims count as 0.
pub fn numel(shape: &[i64]) -> u64 {
    shape.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64))
}

impl Net {
    pub fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
    }
    pub fn named(&mut self, name: &str, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
    }
    pub fn temp(&mut self, hint: &str) -> String {
        self.count += 1;
        format!("{hint}__t{}", self.count)
    }
    pub fn constant_named(&mut self, name: &str, shape: Vec<i64>, values: Vec<f32>) {
        self.nodes.push(obj! { "name" => format!("const_{name}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![name.to_string()], "attrs" => obj! { "value" => obj! { "tensor" => shape.clone(), "dtype" => "float32", "values" => values } } });
        self.shapes.insert(name.to_string(), shape);
    }
    pub fn constant(&mut self, hint: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        let n = self.temp(hint);
        self.constant_named(&n, shape, values);
        n
    }
    /// An int64 constant (shapes, axes, split sizes).
    pub fn ints(&mut self, v: &[i64]) -> String {
        let n = self.temp("c");
        self.nodes.push(obj! { "name" => format!("const_{n}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![n.clone()], "attrs" => obj! { "value" => obj! { "tensor" => vec![v.len() as i64], "dtype" => "int64", "values" => v.to_vec() } } });
        n
    }
    pub fn scalar(&mut self, v: f32) -> String {
        self.constant("s", vec![], vec![v])
    }
    /// A named weight: always a source tensor (shown in the views, read by name when the graph runs).
    pub fn weight(&mut self, source: &mut MemorySource, name: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        if !values.is_empty() {
            let ushape: Vec<u64> = shape.iter().map(|&d| d.max(0) as u64).collect();
            let nbytes = values.len() as u64 * 4;
            use crate::Source;
            let existing = source.tensors().iter().find(|t| t.name == name).map(|t| t.shape.clone());
            match existing {
                None => source.push(name, ushape, "float32", nbytes, values),
                // Stored with another shape (a [C] blob used as [C,1,1]): reshape in the graph.
                Some(s) if s != ushape => {
                    let r = self.temp(name);
                    self.reshape(name, &shape, &r);
                    self.shapes.insert(r.clone(), shape);
                    return r;
                }
                Some(_) => {}
            }
            self.shapes.insert(name.to_string(), shape);
            name.to_string()
        } else {
            let n = format!("{name}__c");
            self.constant_named(&n, shape, values);
            n
        }
    }
    pub fn un(&mut self, op: &str, x: &str, out: &str) {
        self.node(op, &[x], &[out], Json::object());
    }
    pub fn bin(&mut self, op: &str, a: &str, b: &str, out: &str) {
        self.node(op, &[a, b], &[out], Json::object());
    }
    pub fn transpose(&mut self, x: &str, perm: &[i64], out: &str) {
        self.node("Transpose", &[x], &[out], obj! { "perm" => perm.to_vec() });
    }
    pub fn reshape(&mut self, x: &str, shape: &[i64], out: &str) {
        let s = self.ints(shape);
        self.node("Reshape", &[x, &s], &[out], Json::object());
    }
    /// An activation by common name; unknown names are an error message.
    pub fn activation(&mut self, kind: &str, x: &str, out: &str, alpha: f32) -> Result<(), String> {
        match kind {
            "linear" | "identity" | "none" | "" => self.un("Identity", x, out),
            "relu" => self.un("Relu", x, out),
            "leaky" => self.node("LeakyRelu", &[x], &[out], obj! { "alpha" => alpha }),
            "logistic" | "sigmoid" => self.un("Sigmoid", x, out),
            "tanh" => self.un("Tanh", x, out),
            "elu" => self.node("Elu", &[x], &[out], obj! { "alpha" => alpha }),
            "mish" => self.un("Mish", x, out),
            "swish" | "silu" => self.un("Swish", x, out),
            "relu6" => self.clip(x, out, 0.0, 6.0),
            "hard_swish" | "hardswish" => self.un("HardSwish", x, out),
            "hard_sigmoid" | "hardsigmoid" => self.node("HardSigmoid", &[x], &[out], obj! { "alpha" => 1.0f32 / 6.0, "beta" => 0.5f32 }),
            "gelu" => self.un("Gelu", x, out),
            "softplus" => self.un("Softplus", x, out),
            other => return Err(other.to_string()),
        }
        Ok(())
    }
    pub fn clip(&mut self, x: &str, out: &str, lo: f32, hi: f32) {
        let (a, b) = (self.scalar(lo), self.scalar(hi));
        self.node("Clip", &[x, &a, &b], &[out], Json::object());
    }
    /// The finished graph JSON.
    pub fn graph(self) -> Json {
        obj! { "nodes" => Json::Array(self.nodes), "inputs" => self.inputs, "outputs" => self.outputs }
    }
    pub fn input(&mut self, name: &str, shape: Vec<i64>) {
        self.shapes.insert(name.to_string(), shape.clone());
        self.inputs.push(obj! { "name" => name, "shape" => shape });
    }
    pub fn output(&mut self, name: &str) {
        let shape = self.shapes.get(name).cloned().unwrap_or_default();
        self.outputs.push(obj! { "name" => name, "shape" => shape });
    }
}

/// Little-endian f32s from bytes (whole values only).
pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// IEEE half to f32.
pub fn f16(h: u16) -> f32 {
    let s = if h >> 15 == 1 { -1.0f32 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * (2f32).powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * (2f32).powi(i32::from(e) - 15),
    }
}

/// Operator census for `extras.operators`.
pub fn census(kinds: &[String]) -> Json {
    let mut out: Vec<(String, Json)> = Vec::new();
    for k in kinds {
        match out.iter_mut().find(|(n, _)| n == k) {
            Some((_, Json::Int(c))) => *c += 1,
            _ => out.push((k.clone(), Json::Int(1))),
        }
    }
    Json::Object(out)
}
