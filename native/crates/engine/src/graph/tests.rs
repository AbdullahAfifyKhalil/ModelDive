//! Small hand-checked cases for the operators that matter most.

use super::*;
use modeldive_core::obj;

fn t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::new(shape.to_vec(), data.to_vec())
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
    }
}

fn run1(node: Node, ins: &[Option<&Tensor>]) -> Vec<Tensor> {
    eval(&node, ins, 17).unwrap().0
}

#[test]
fn conv_3x3_with_padding_and_stride() {
    // 1×1×3×3 input 1..9, a 2×2 kernel of ones: each output sums a 2×2 window.
    let x = t(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
    let w = t(&[1, 1, 2, 2], &[1., 1., 1., 1.]);
    let y = &run1(Node::new("c", "Conv", &[], &[], obj! {}), &[Some(&x), Some(&w), None])[0];
    assert_eq!(y.shape, vec![1, 1, 2, 2]);
    close(&y.data, &[12., 16., 24., 28.]);
    // Padding 1, stride 2, bias 1: windows at (-1,-1), (-1,1), (1,-1), (1,1).
    let b = t(&[1], &[1.]);
    let y = &run1(Node::new("c", "Conv", &[], &[], obj! { "pads" => vec![1i64, 1, 1, 1], "strides" => vec![2i64, 2] }), &[Some(&x), Some(&w), Some(&b)])[0];
    close(&y.data, &[2., 6., 12., 29.]);
}

#[test]
fn grouped_and_dilated_conv() {
    // Two channels in two groups: each kernel only sees its own channel.
    let x = t(&[1, 2, 2, 2], &[1., 2., 3., 4., 10., 20., 30., 40.]);
    let w = t(&[2, 1, 1, 1], &[2., -1.]);
    let y = &run1(Node::new("c", "Conv", &[], &[], obj! { "group" => 2 }), &[Some(&x), Some(&w), None])[0];
    close(&y.data, &[2., 4., 6., 8., -10., -20., -30., -40.]);
    // Dilation 2 on a 3×3 input with a 2×2 kernel touches only the corners.
    let x = t(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
    let w = t(&[1, 1, 2, 2], &[1., 1., 1., 1.]);
    let y = &run1(Node::new("c", "Conv", &[], &[], obj! { "dilations" => vec![2i64, 2] }), &[Some(&x), Some(&w), None])[0];
    close(&y.data, &[20.]);
}

#[test]
fn conv_transpose_doubles() {
    // A 1×1 input of 1 with a 2×2 kernel and stride 2 spreads the kernel out.
    let x = t(&[1, 1, 2, 1], &[1., 2.]);
    let w = t(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
    let y = &run1(Node::new("c", "ConvTranspose", &[], &[], obj! { "strides" => vec![2i64, 2] }), &[Some(&x), Some(&w), None])[0];
    assert_eq!(y.shape, vec![1, 1, 4, 2]);
    close(&y.data, &[1., 2., 3., 4., 2., 4., 6., 8.]);
}

#[test]
fn pools() {
    let x = t(&[1, 1, 4, 4], &(1..=16).map(|v| v as f32).collect::<Vec<_>>());
    let k = obj! { "kernel_shape" => vec![2i64, 2], "strides" => vec![2i64, 2] };
    let y = &run1(Node::new("p", "MaxPool", &[], &[], k.clone()), &[Some(&x)])[0];
    close(&y.data, &[6., 8., 14., 16.]);
    let y = &run1(Node::new("p", "AveragePool", &[], &[], k), &[Some(&x)])[0];
    close(&y.data, &[3.5, 5.5, 11.5, 13.5]);
    // 3×3 windows, stride 2, ceil mode on a 4×4 input: the last window hangs over the edge.
    let y = &run1(Node::new("p", "MaxPool", &[], &[], obj! { "kernel_shape" => vec![3i64, 3], "strides" => vec![2i64, 2], "ceil_mode" => 1 }), &[Some(&x)])[0];
    assert_eq!(y.shape, vec![1, 1, 2, 2]);
    close(&y.data, &[11., 12., 15., 16.]);
    let y = &run1(Node::new("p", "GlobalAveragePool", &[], &[], obj! {}), &[Some(&x)])[0];
    close(&y.data, &[8.5]);
}

#[test]
fn lstm_one_unit_by_hand() {
    // One unit, one feature, W = 1 for every gate, R = 0, no bias. Step 1 with x = 1:
    // i = f = o = σ(1), g = tanh(1); c = i·g; h = o·tanh(c).
    let x = t(&[2, 1, 1], &[1., 0.5]);
    let w = t(&[1, 4, 1], &[1., 1., 1., 1.]);
    let r = t(&[1, 4, 1], &[0., 0., 0., 0.]);
    let node = Node::new("l", "LSTM", &[], &[], obj! { "hidden_size" => 1 });
    let (outs, trace) = eval(&node, &[Some(&x), Some(&w), Some(&r)], 17).unwrap();
    let s = |v: f32| 1.0 / (1.0 + (-v).exp());
    let c1 = s(1.0) * 1f32.tanh();
    let h1 = s(1.0) * c1.tanh();
    let c2 = s(0.5) * c1 + s(0.5) * 0.5f32.tanh();
    let h2 = s(0.5) * c2.tanh();
    close(&outs[0].data, &[h1, h2]);
    close(&outs[1].data, &[h2]);
    close(&outs[2].data, &[c2]);
    let trace = trace.unwrap();
    close(&trace.c[0], &[c1, c2]);
    close(&trace.gates[1][0], &[s(1.0), s(0.5)]);
}

#[test]
fn gru_and_reverse_direction() {
    // GRU, one unit, all weights 1, linear_before_reset: z = r = σ(x + h), n = tanh(x + r·h).
    let x = t(&[2, 1, 1], &[1., -1.]);
    let w = t(&[1, 3, 1], &[1., 1., 1.]);
    let r = t(&[1, 3, 1], &[1., 1., 1.]);
    let node = Node::new("g", "GRU", &[], &[], obj! { "hidden_size" => 1, "linear_before_reset" => 1 });
    let (outs, _) = eval(&node, &[Some(&x), Some(&w), Some(&r)], 17).unwrap();
    let s = |v: f32| 1.0 / (1.0 + (-v).exp());
    let step = |x: f32, h: f32| {
        let z = s(x + h);
        let n = (x + s(x + h) * h).tanh();
        (1.0 - z) * n + z * h
    };
    let h1 = step(1.0, 0.0);
    let h2 = step(-1.0, h1);
    close(&outs[0].data, &[h1, h2]);
    // In reverse the sequence is read from the end.
    let node = Node::new("g", "GRU", &[], &[], obj! { "hidden_size" => 1, "linear_before_reset" => 1, "direction" => "reverse" });
    let (outs, _) = eval(&node, &[Some(&x), Some(&w), Some(&r)], 17).unwrap();
    let r1 = step(-1.0, 0.0);
    let r0 = step(1.0, r1);
    close(&outs[0].data, &[r0, r1]);
}

#[test]
fn broadcasting_and_shapes() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = t(&[3], &[10., 20., 30.]);
    let y = &run1(Node::new("a", "Add", &[], &[], obj! {}), &[Some(&a), Some(&b)])[0];
    close(&y.data, &[11., 22., 33., 14., 25., 36.]);
    let col = t(&[2, 1], &[1., 2.]);
    let y = &run1(Node::new("m", "Mul", &[], &[], obj! {}), &[Some(&a), Some(&col)])[0];
    close(&y.data, &[1., 2., 3., 8., 10., 12.]);
    let y = &run1(Node::new("t", "Transpose", &[], &[], obj! {}), &[Some(&a)])[0];
    close(&y.data, &[1., 4., 2., 5., 3., 6.]);
    let starts = t(&[1], &[1.]);
    let ends = t(&[1], &[3.]);
    let axes = t(&[1], &[1.]);
    let y = &run1(Node::new("s", "Slice", &[], &[], obj! {}), &[Some(&a), Some(&starts), Some(&ends), Some(&axes)])[0];
    close(&y.data, &[2., 3., 5., 6.]);
    let idx = t(&[2], &[2., 0.]);
    let y = &run1(Node::new("g", "Gather", &[], &[], obj! { "axis" => 1 }), &[Some(&a), Some(&idx)])[0];
    close(&y.data, &[3., 1., 6., 4.]);
    let m = &run1(Node::new("mm", "MatMul", &[], &[], obj! {}), &[Some(&a), Some(&t(&[3, 1], &[1., 1., 1.]))])[0];
    close(&m.data, &[6., 15.]);
}

#[test]
fn resize_bilinear_half_pixel() {
    let x = t(&[1, 1, 1, 2], &[0., 1.]);
    let scales = t(&[4], &[1., 1., 1., 2.]);
    let y = &run1(Node::new("r", "Resize", &[], &[], obj! { "mode" => "linear" }), &[Some(&x), None, Some(&scales)])[0];
    close(&y.data, &[0., 0.25, 0.75, 1.]);
}

#[test]
fn einsum_matches_matmul_and_trace() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = t(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
    close(&more::einsum("ij,jk->ik", &[&a, &b]).unwrap().data, &[4., 5., 10., 11.]);
    let m = t(&[2, 2], &[1., 2., 3., 4.]);
    close(&more::einsum("ii", &[&m]).unwrap().data, &[5.]);
    close(&more::einsum("ij->ji", &[&a]).unwrap().data, &[1., 4., 2., 5., 3., 6.]);
}

#[test]
fn quantize_saturates_by_zero_point_type_and_rounds_to_even() {
    let x = t(&[4], &[-300.0, 2.5, 3.5, 400.0]);
    let s = t(&[], &[1.0]);
    let zp = t(&[], &[0.0]);
    close(&quant::quantize(&x, &s, Some(&zp), 1, "uint8").unwrap().data, &[0., 2., 4., 255.]);
    close(&quant::quantize(&x, &s, Some(&zp), 1, "int8").unwrap().data, &[-128., 2., 4., 127.]);
    // Per-axis scales along axis 0.
    let x = t(&[2, 2], &[1., 2., 3., 4.]);
    close(&quant::dequantize(&x, &t(&[2], &[1., 10.]), Some(&t(&[2], &[1., 0.])), 0).unwrap().data, &[0., 1., 30., 40.]);
}

#[test]
fn conv3d_equals_sum_of_2d_slices() {
    // 1×1×3×2×2 input, a 2×1×1 kernel (depth 2): out[d] = x[d] + 2·x[d+1].
    let x = t(&[1, 1, 3, 2, 2], &(0..12).map(|v| v as f32).collect::<Vec<_>>());
    let w = t(&[1, 1, 2, 1, 1], &[1., 2.]);
    let node = Node::new("c", "Conv", &[], &[], obj! {});
    let y = more::conv3d(&node, &x, &w, None).unwrap();
    assert_eq!(y.shape, vec![1, 1, 2, 2, 2]);
    close(&y.data, &[8., 11., 14., 17., 20., 23., 26., 29.]);
    let node = Node::new("p", "MaxPool", &[], &[], obj! { "kernel_shape" => vec![2i64, 2, 2] });
    close(&more::pool3d(&node, &x, true).unwrap().data, &[7., 11.]);
}

#[test]
fn topk_and_cumsum() {
    let x = t(&[1, 5], &[3., 1., 4., 1., 5.]);
    let (v, i) = more::topk(&x, 2, 1, true).unwrap();
    close(&v.data, &[5., 4.]);
    close(&i.data, &[4., 2.]);
    close(&more::cumsum(&t(&[4], &[1., 2., 3., 4.]), 0, true, true).data, &[9., 7., 4., 0.]);
}

#[test]
fn bidirectional_prefix_steps_end_on_the_real_output() {
    // A bi-LSTM classifier (3 inputs, 2 units a direction) reading the final states of both
    // directions, with made-up weights.
    let (t_len, i, h) = (5usize, 3usize, 2usize);
    let ramp = |n: usize, k: f32| (0..n).map(|v| ((v as f32 * 1.7 + k).sin()) * 0.8).collect::<Vec<f32>>();
    let nodes = vec![
        Node::new("rnn", "LSTM", &["x", "w", "r", "b"], &["y", "yh"], obj! { "hidden_size" => h as i64, "direction" => "bidirectional" }),
        Node::new("flat", "Flatten", &["yh"], &["f"], obj! { "axis" => 0i64 }),
        Node::new("head", "Gemm", &["f", "hw"], &["out"], Json::object()),
    ];
    let mut net = Network { nodes, weights: HashMap::new(), inputs: vec![Port { name: "x".into(), dims: vec![None, Some(1), Some(i)], integer: false }], outputs: vec![Port { name: "out".into(), dims: vec![Some(1), Some(2)], integer: false }], family: Family::Recurrent, params: 0, census: Vec::new(), origin: String::new(), labels: Vec::new(), feature_names: Vec::new(), vocab: Vec::new(), embedding: None, opset: 17, dtypes: HashMap::new(), torch: None };
    for (name, shape, k) in [("w", vec![2, 4 * h, i], 0.1), ("r", vec![2, 4 * h, h], 0.7), ("b", vec![2, 8 * h], 1.3), ("hw", vec![2 * h, 2], 2.1)] {
        let n = shape.iter().product();
        net.weights.insert(name.into(), Arc::new(t(&shape, &ramp(n, k))));
    }
    let feeds = vec![("x".to_string(), t(&[t_len, 1, i], &ramp(t_len * i, 0.4)))];
    let out = net.run(feeds.clone(), &mut |_| Flow::Continue).unwrap();
    let real = &out[&net.outputs[0].name];
    let p = net.per_step(feeds).unwrap().unwrap();
    assert_eq!(p.how, steps::StepHow::Prefix);
    assert_eq!(p.rows.last().unwrap(), &real.data, "the last prefix is the whole sequence");
    // An earlier prefix answers differently (the backward direction restarted from it).
    assert_ne!(p.rows[0], real.data);
}

#[test]
fn causal_reach_of_a_dilated_stack() {
    // Two causal convolutions (left padding only): k=2 then k=2 with dilation 2 → each output
    // reads itself and the 3 steps before it, never later ones.
    let nodes = vec![
        Node::new("c1", "Conv", &["x", "w"], &["h"], obj! { "pads" => vec![1i64, 0] }),
        Node::new("c2", "Conv", &["h", "w"], &["y"], obj! { "pads" => vec![2i64, 0], "dilations" => vec![2i64] }),
    ];
    let port = |n: &str| Port { name: n.into(), dims: vec![Some(1), Some(1), Some(8)], integer: false };
    let mut net = Network { nodes, weights: HashMap::new(), inputs: vec![port("x")], outputs: vec![port("y")], family: Family::Convolutional, params: 2, census: Vec::new(), origin: String::new(), labels: Vec::new(), feature_names: Vec::new(), vocab: Vec::new(), embedding: None, opset: 17, dtypes: HashMap::new(), torch: None };
    net.weights.insert("w".into(), Arc::new(t(&[1, 1, 2], &[1., 1.])));
    let feeds = vec![("x".to_string(), t(&[1, 1, 8], &[0.; 8]))];
    let r = net.reach(&feeds).unwrap().unwrap();
    assert_eq!(r.layers[1].1[5], Some((2, 5)));
    assert_eq!(r.layers[0].1[0], Some((0, 0)));
}

#[test]
fn character_vocab_with_special_entries_tokenizes_by_character() {
    let mut net = Network { nodes: Vec::new(), weights: HashMap::new(), inputs: Vec::new(), outputs: Vec::new(), family: Family::Recurrent, params: 0, census: Vec::new(), origin: String::new(), labels: Vec::new(), feature_names: Vec::new(), vocab: Vec::new(), embedding: None, opset: 17, dtypes: HashMap::new(), torch: None };
    net.vocab = ["<pad>", "<space>", "a", "b"].iter().map(|s| s.to_string()).collect();
    assert_eq!(net.tokenize("ab ba"), vec![2, 3, 1, 3, 2]);
}
