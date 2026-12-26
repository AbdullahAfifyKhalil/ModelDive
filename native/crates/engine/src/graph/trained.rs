//! Networks ModelDive trained itself (`train::run::Trainer::save`): the file records the exact
//! layers, and for tables and pictures what was done to the numbers before the first layer. Both
//! become part of the graph, so the network takes raw values and answers with class names.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Family, Network, Node, Port, Tensor};
use modeldive_core::{obj, Error, Json, Result, Source};

/// `Network::origin` of what this file builds.
pub const ORIGIN: &str = "A network trained in ModelDive";

/// The spec of a trained layer stack, when this file is one that this module can run.
fn spec(source: &dyn Source) -> Option<(Json, Json)> {
    let meta = source.metadata();
    meta.get("modeldive_train")?;
    let parse = |k: &str| meta.get(k).and_then(Json::as_str).and_then(|s| Json::parse(s).ok());
    let spec = parse("spec")?;
    let layers = spec.get("layers")?.as_array()?;
    let known = ["linear", "conv2d", "relu", "gelu", "gelu_tanh", "silu", "tanh", "sigmoid", "maxpool", "avgpool", "global_avgpool", "flatten", "dropout", "layernorm", "batchnorm", "batchnorm1d", "batchnorm2d"];
    layers.iter().all(|l| l.get("type").and_then(Json::as_str).is_some_and(|t| known.contains(&t))).then(|| {
        let mut prep = parse("prep").unwrap_or_else(Json::object);
        prep.insert("task", meta.get("task").cloned().unwrap_or(Json::Null));
        (spec.clone(), prep)
    })
}

fn sizes(j: &Json, key: &str) -> Vec<usize> {
    j.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect()
}

fn floats(j: &Json, key: &str) -> Vec<f32> {
    j.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn names(j: &Json, key: &str) -> Vec<String> {
    j.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect()
}

/// The kind and a few words about it, without reading weights.
pub fn recognize(source: &dyn Source) -> Option<(Family, String)> {
    let (spec, prep) = spec(source)?;
    let layers = spec.get("layers")?.as_array()?;
    let conv = layers.iter().any(|l| l.get("type").and_then(Json::as_str) == Some("conv2d"));
    let what = match prep.get("target").and_then(Json::as_str) {
        Some(t) => format!("tells \"{t}\", {} layers", layers.len()),
        None => format!("{} layers", layers.len()),
    };
    Some((if conv { Family::Convolutional } else { Family::Mlp }, what))
}

pub fn build(source: &dyn Source) -> Option<Result<Network>> {
    let (spec, prep) = spec(source)?;
    Some(network(source, &spec, &prep))
}

fn network(source: &dyn Source, spec: &Json, prep: &Json) -> Result<Network> {
    let mut weights: HashMap<String, Arc<Tensor>> = HashMap::new();
    for t in source.tensors() {
        let v = source.read(&t.name)?;
        weights.insert(t.name.clone(), Arc::new(Tensor::new(v.shape, v.data)));
    }
    let shape = sizes(spec, "input");
    let features = names(prep, "features");
    let table = shape.len() == 1;
    let input = if table { "X" } else { "image" };
    let mut nodes: Vec<Node> = Vec::new();
    let mut x = input.to_string();
    let mut width = shape.iter().product::<usize>();
    let mut rank = shape.len() + 1;
    // What training did to the raw numbers: take the mean out, divide by the spread.
    let (mean, sd) = (floats(prep, "mean"), floats(prep, "sd"));
    if !mean.is_empty() && mean.len() == sd.len() {
        let mut dims = vec![1usize; rank];
        dims[1] = mean.len();
        weights.insert("input.mean".into(), Arc::new(Tensor::new(dims.clone(), mean)));
        weights.insert("input.spread".into(), Arc::new(Tensor::new(dims, sd)));
        nodes.push(Node::new("centred", "Sub", &[&x, "input.mean"], &["centred"], Json::object()));
        nodes.push(Node::new("scaled", "Div", &["centred", "input.spread"], &["scaled"], Json::object()));
        x = "scaled".into();
    }
    let layers = spec.get("layers").and_then(Json::as_array).unwrap_or(&[]);
    for (i, l) in layers.iter().enumerate() {
        let kind = l.get("type").and_then(Json::as_str).unwrap_or("");
        let u = |k: &str, d: usize| l.get(k).and_then(Json::as_i64).map_or(d, |v| v.max(0) as usize) as i64;
        let (w, b) = (format!("{i}.weight"), format!("{i}.bias"));
        let bias = if weights.contains_key(&b) { b.as_str() } else { "" };
        let out = format!("{kind}_{i}");
        let mut push = |op: &str, inputs: &[&str], attrs: Json| nodes.push(Node::new(&out, op, inputs, &[&out], attrs));
        match kind {
            "linear" => {
                width = weights.get(&w).and_then(|t| t.shape.first().copied()).ok_or_else(|| Error::new(format!("The file has no {w}")))?;
                push("Gemm", &[&x, &w, bias], obj! { "transB" => 1 });
            }
            "conv2d" => {
                let (k, s, p) = (u("k", 3), u("stride", 1), u("pad", 0));
                push("Conv", &[&x, &w, bias], obj! { "kernel_shape" => vec![k, k], "strides" => vec![s, s], "pads" => vec![p, p, p, p], "group" => u("groups", 1) });
            }
            "relu" => push("Relu", &[&x], Json::object()),
            "gelu" => push("Gelu", &[&x], Json::object()),
            "gelu_tanh" => push("Gelu", &[&x], obj! { "approximate" => "tanh" }),
            "silu" => push("Swish", &[&x], Json::object()),
            "tanh" => push("Tanh", &[&x], Json::object()),
            "sigmoid" => push("Sigmoid", &[&x], Json::object()),
            "maxpool" | "avgpool" => {
                let k = u("k", 2);
                let s = u("stride", k as usize);
                push(if kind == "maxpool" { "MaxPool" } else { "AveragePool" }, &[&x], obj! { "kernel_shape" => vec![k, k], "strides" => vec![s, s] });
            }
            "global_avgpool" => {
                push("GlobalAveragePool", &[&x], Json::object());
                let flat = format!("{out}_flat");
                nodes.push(Node::new(&flat, "Flatten", &[&out], &[&flat], obj! { "axis" => 1 }));
                x = flat;
                rank = 2;
                continue;
            }
            "flatten" => {
                if rank == 2 {
                    continue;
                }
                push("Flatten", &[&x], obj! { "axis" => 1 });
                rank = 2;
            }
            "layernorm" => push("LayerNormalization", &[&x, &w, bias], obj! { "axis" => -1, "epsilon" => 1e-5 }),
            "batchnorm" | "batchnorm1d" | "batchnorm2d" => {
                let (m, v) = (format!("{i}.running_mean"), format!("{i}.running_var"));
                push("BatchNormalization", &[&x, &w, &b, &m, &v], obj! { "epsilon" => l.get("eps").and_then(Json::as_f64).unwrap_or(1e-5) });
            }
            // Dropout does nothing once training is over.
            _ => continue,
        }
        x = out;
    }
    let task = prep.get("task").and_then(Json::as_str).unwrap_or("classify");
    let port = |name: &str, width: Option<usize>| Port { name: name.into(), dims: width.map_or(vec![Some(1)], |w| vec![Some(1), Some(w)]), integer: false };
    let outputs = if task == "regress" {
        // Back from the scaled target to its own unit.
        let (m, s) = (floats(prep, "target_mean"), floats(prep, "target_sd"));
        if m.len() == 1 && s.len() == 1 {
            weights.insert("target.mean".into(), Arc::new(Tensor::new(vec![1, 1], m)));
            weights.insert("target.spread".into(), Arc::new(Tensor::new(vec![1, 1], s)));
            nodes.push(Node::new("rescaled", "Mul", &[&x, "target.spread"], &["rescaled"], Json::object()));
            nodes.push(Node::new("answer", "Add", &["rescaled", "target.mean"], &["answer"], Json::object()));
            x = "answer".into();
        }
        vec![port(&x, Some(width))]
    } else if table {
        nodes.push(Node::new("class", "ArgMax", &[&x], &["class"], obj! { "axis" => 1, "keepdims" => 0 }));
        nodes.push(Node::new("shares", "Softmax", &[&x], &["shares"], obj! { "axis" => -1 }));
        vec![port("class", None), port("shares", Some(width))]
    } else {
        vec![port(&x, Some(width))]
    };
    let mut dims = vec![if table { None } else { Some(1) }];
    dims.extend(shape.iter().map(|&d| Some(d)));
    let inputs = vec![Port { name: input.into(), dims, integer: false }];
    let family = super::classify(&nodes, &inputs, &[], &weights);
    Ok(Network {
        nodes,
        weights,
        inputs,
        outputs,
        family,
        params: 0,
        census: Vec::new(),
        origin: ORIGIN.into(),
        labels: names(prep, "classes"),
        feature_names: features,
        vocab: Vec::new(),
        embedding: None,
        opset: 17,
        dtypes: HashMap::new(),
        torch: None,
    })
}
