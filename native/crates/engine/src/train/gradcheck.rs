//! Gradient checks: every tape operation against central finite differences.

use super::params::Rng;
use super::tape::{Act, Id, Tape};
use crate::ops::RopeStyle;

/// Builds `f` on a fresh tape with the given inputs, reduces the output with fixed random weights
/// to a scalar, and compares the analytic gradient with central differences (in f64 sums).
/// Returns the worst relative error over checked entries.
fn check(name: &str, inputs: &[(Vec<usize>, bool)], f: &dyn Fn(&mut Tape, &[Id]) -> Id) -> f32 {
    let mut rng = Rng::new(7);
    let vals: Vec<Vec<f32>> = inputs.iter().map(|(s, _)| (0..s.iter().product::<usize>()).map(|_| rng.normal() * 0.8).collect()).collect();
    let run = |vals: &[Vec<f32>]| -> (f64, Option<Vec<Vec<f32>>>, Vec<f32>) {
        let mut tape = Tape::new();
        let ids: Vec<Id> = inputs.iter().zip(vals).map(|((s, g), v)| if *g { tape.var(v.clone(), s) } else { tape.input(v.clone(), s) }).collect();
        let out = f(&mut tape, &ids);
        let n = tape.value(out).len();
        let mut r = Rng::new(99);
        let w: Vec<f32> = (0..n).map(|_| r.normal()).collect();
        let loss: f64 = tape.value(out).iter().zip(&w).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        let g = tape.backward_with(out, w.clone());
        let grads = ids.iter().map(|&i| g.of(i).map(|v| v.to_vec()).unwrap_or_default()).collect();
        (loss, Some(grads), w)
    };
    let (_, grads, _) = run(&vals);
    let grads = grads.unwrap();
    let mut worst = 0f32;
    for (k, (_, wants)) in inputs.iter().enumerate() {
        if !wants {
            continue;
        }
        let n = vals[k].len();
        let step = (n / 24).max(1);
        for j in (0..n).step_by(step) {
            let h = 2e-3f32;
            let mut up = vals.to_vec();
            up[k][j] += h;
            let mut down = vals.to_vec();
            down[k][j] -= h;
            let fd = ((run(&up).0 - run(&down).0) / (2.0 * h as f64)) as f32;
            let an = grads[k][j];
            let err = (fd - an).abs() / (fd.abs().max(an.abs()).max(1.0));
            worst = worst.max(err);
        }
    }
    println!("gradcheck {name:<22} max rel err {worst:.2e}");
    worst
}

const TOL: f32 = 2e-2;

#[test]
fn elementwise_and_activations() {
    for a in [Act::Relu, Act::Gelu, Act::GeluTanh, Act::Silu, Act::Tanh, Act::Sigmoid] {
        assert!(check(a.name(), &[(vec![3, 5], true)], &|t, x| t.act(x[0], a)) < TOL);
    }
    assert!(check("add/sub/mul bcast", &[(vec![4, 3], true), (vec![3], true)], &|t, x| {
        let a = t.add(x[0], x[1]);
        let m = t.mul(a, x[1]);
        let s = t.sub(m, x[1]);
        t.scale(s, 0.7)
    }) < TOL);
}

#[test]
fn products_and_layout() {
    assert!(check("linear", &[(vec![2, 3, 4], true), (vec![5, 4], true), (vec![5], true)], &|t, x| t.linear(x[0], x[1], Some(x[2]))) < TOL);
    assert!(check("matmul batched", &[(vec![2, 3, 4], true), (vec![2, 4, 5], true)], &|t, x| t.matmul(x[0], x[1])) < TOL);
    assert!(check("matmul shared", &[(vec![2, 3, 4], true), (vec![4, 5], true)], &|t, x| t.matmul(x[0], x[1])) < TOL);
    assert!(check("permute", &[(vec![2, 3, 4], true)], &|t, x| t.permute(x[0], &[2, 0, 1])) < TOL);
    assert!(check("concat+slice", &[(vec![2, 3, 4], true), (vec![2, 2, 4], true)], &|t, x| {
        let c = t.concat(&[x[0], x[1]], 1);
        t.slice(c, 1, 1, 3)
    }) < TOL);
    assert!(check("gather+reshape", &[(vec![5, 3], true)], &|t, x| {
        let g = t.gather(x[0], &[4, 0, 4, 2]);
        t.reshape(g, &[2, 6])
    }) < TOL);
    assert!(check("embedding", &[(vec![6, 4], true)], &|t, x| t.embedding(x[0], &[1, 5, 1, 0], &[2, 2])) < TOL);
    assert!(check("sum/mean/mean_axis", &[(vec![3, 4, 2], true)], &|t, x| {
        let m = t.mean_axis(x[0], 1);
        let s = t.sum(m);
        let me = t.mean(x[0]);
        t.add(s, me)
    }) < TOL);
}

#[test]
fn norms_softmax_losses() {
    assert!(check("layer_norm", &[(vec![3, 6], true), (vec![6], true), (vec![6], true)], &|t, x| t.layer_norm(x[0], Some(x[1]), Some(x[2]), 1e-5)) < TOL);
    assert!(check("rms_norm", &[(vec![3, 6], true), (vec![6], true)], &|t, x| t.rms_norm(x[0], Some(x[1]), 1e-6, false)) < TOL);
    assert!(check("batch_norm train", &[(vec![4, 3, 5], true), (vec![3], true), (vec![3], true)], &|t, x| {
        t.training = true;
        t.batch_norm(x[0], Some(x[1]), Some(x[2]), &[0.0; 3], &[1.0; 3], 1e-5).0
    }) < TOL);
    assert!(check("batch_norm eval", &[(vec![4, 3, 2, 2], true), (vec![3], true), (vec![3], true)], &|t, x| t.batch_norm(x[0], Some(x[1]), Some(x[2]), &[0.1, -0.2, 0.3], &[1.5, 0.7, 2.0], 1e-5).0) < TOL);
    assert!(check("rms_norm offset", &[(vec![3, 6], true), (vec![6], true)], &|t, x| t.rms_norm(x[0], Some(x[1]), 1e-6, true)) < TOL);
    assert!(check("softmax", &[(vec![3, 5], true)], &|t, x| t.softmax(x[0])) < TOL);
    assert!(check("log_softmax", &[(vec![3, 5], true)], &|t, x| t.log_softmax(x[0])) < TOL);
    assert!(check("cross_entropy", &[(vec![4, 5], true)], &|t, x| t.cross_entropy(x[0], &[1, 4, -1, 0])) < TOL);
    assert!(check("mse", &[(vec![4, 3], true), (vec![4, 3], true)], &|t, x| t.mse(x[0], x[1])) < TOL);
}

#[test]
fn convolution_and_pooling() {
    assert!(check("conv2d pad stride", &[(vec![2, 3, 6, 5], true), (vec![4, 3, 3, 3], true), (vec![4], true)], &|t, x| t.conv2d(x[0], x[1], Some(x[2]), (2, 1), (1, 1), (1, 1), 1)) < TOL);
    assert!(check("conv2d dilated", &[(vec![1, 2, 7, 7], true), (vec![3, 2, 3, 3], true)], &|t, x| t.conv2d(x[0], x[1], None, (1, 1), (2, 2), (2, 2), 1)) < TOL);
    assert!(check("conv2d grouped", &[(vec![2, 4, 5, 5], true), (vec![6, 2, 3, 3], true)], &|t, x| t.conv2d(x[0], x[1], None, (1, 1), (1, 1), (1, 1), 2)) < TOL);
    assert!(check("conv2d depthwise", &[(vec![2, 3, 5, 5], true), (vec![3, 1, 3, 3], true), (vec![3], true)], &|t, x| t.conv2d(x[0], x[1], Some(x[2]), (1, 1), (1, 1), (1, 1), 3)) < TOL);
    assert!(check("conv1d", &[(vec![2, 3, 9], true), (vec![4, 3, 3], true), (vec![4], true)], &|t, x| t.conv1d(x[0], x[1], Some(x[2]), 2, 1, 1, 1)) < TOL);
    assert!(check("max_pool2d", &[(vec![2, 2, 6, 6], true)], &|t, x| t.max_pool2d(x[0], 2, 2, 0)) < TOL);
    assert!(check("max_pool2d pad", &[(vec![1, 2, 5, 5], true)], &|t, x| t.max_pool2d(x[0], 3, 2, 1)) < TOL);
    assert!(check("avg_pool2d", &[(vec![2, 2, 6, 6], true)], &|t, x| t.avg_pool2d(x[0], 2, 2)) < TOL);
}

#[test]
fn attention_rope_dropout() {
    assert!(check("attention causal gqa", &[(vec![2, 4, 8], true), (vec![2, 4, 4], true), (vec![2, 4, 4], true)], &|t, x| t.attention(x[0], x[1], x[2], 2, 1, true, None)) < TOL);
    assert!(check("attention full", &[(vec![1, 3, 8], true), (vec![1, 5, 8], true), (vec![1, 5, 8], true)], &|t, x| t.attention(x[0], x[1], x[2], 2, 2, false, Some(0.3))) < TOL);
    let inv: Vec<f64> = (0..2).map(|i| 1.0 / 10000f64.powf(2.0 * i as f64 / 4.0)).collect();
    for style in [RopeStyle::Half, RopeStyle::Interleaved] {
        assert!(check("rope", &[(vec![1, 3, 8], true)], &|t, x| t.rope(x[0], 2, 4, &inv, 1.0, 2, style)) < TOL);
    }
    assert!(check("dropout", &[(vec![4, 6], true)], &|t, x| {
        t.training = true;
        t.seed(3);
        t.dropout(x[0], 0.3)
    }) < TOL);
}

#[test]
fn recurrent_cells_bptt() {
    use super::nets::{Cell, Layer, Stack};
    use super::params::Params;
    for cell in [Cell::Rnn, Cell::Lstm, Cell::Gru] {
        let mut params = Params::default();
        let mut rng = Rng::new(1);
        let stack = Stack::new(vec![Layer::Recurrent { cell, inp: 3, hidden: 4 }, Layer::Last, Layer::Linear { inp: 4, out: 2, bias: true }], vec![5, 3], &mut params, &mut rng);
        let worst = check(&format!("{cell:?} bptt"), &[(vec![2, 5, 3], true)], &|t, x| {
            let mut taps = Vec::new();
            stack.forward(t, &params, x[0], None, &mut taps).unwrap()
        });
        assert!(worst < TOL);
    }
}
