//! `Linear` on weights uploaded to the GPU, against the CPU. In a test program of its own because
//! the placement is one setting for the process. Without a GPU that keeps weights both sides are the
//! CPU, and replacing the weights must still take effect.

use modeldive_engine::gpu::{set_placement, Placement};
use modeldive_engine::linear::Linear;

fn noise(len: usize, mut seed: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-3)
}

#[test]
fn replaced_weights_are_uploaded_again() {
    set_placement(Placement::Gpu);
    let (rows, cols) = (257, 513);
    let bias = noise(rows, 9);
    let mut l = Linear::from_f32(rows, cols, noise(rows * cols, 1)).with_bias(Some(bias));
    for tokens in [1usize, 3, 40] {
        let x = noise(tokens * cols, tokens as u64);
        for seed in 2..5 {
            let before = l.forward(&x, tokens);
            assert!(close(&before, &l.forward_cpu(&x, tokens)));
            l.set_f32(noise(rows * cols, seed * 10 + tokens as u64));
            let after = l.forward(&x, tokens);
            assert!(!close(&before, &after), "the product still used the old matrix");
            assert!(close(&after, &l.forward_cpu(&x, tokens)));
        }
    }
}
