//! CPU against Metal for one matrix product, by weight type, shape and token count: the numbers
//! behind the placement rule in `gpu::worth_offloading`. Usage: `gpu_placement [KIND] [REPEATS]`, or
//! `gpu_placement model PATH [PROMPT] [NEW] [ROUNDS]` to run a whole model each way in turn, or
//! `gpu_placement uploads [REPEATS]` for f32 products that copy their weights on every call.

use std::time::Instant;

use modeldive_engine::gpu::{matmul_resident, set_placement, sgemm_nt, upload_weights, Placement, WeightKind};
use modeldive_engine::linear::Linear;

/// Prefill and greedy decoding speed under each placement, interleaved so that other work on the
/// machine weighs on all of them, and how far the logits are apart.
fn model(path: &str, prompt: usize, new: usize, rounds: usize) {
    use modeldive_engine::model::{Controls, Model, Record, Trace};
    let src = modeldive_engine::gguf::open(std::path::Path::new(path)).expect("open");
    let model = Model::load(src.as_ref(), &|_, _| {}).expect("load");
    let tok = modeldive_engine::gguf::tokenizer(src.as_ref()).expect("tokenizer");
    let text = modeldive_engine::weights::ops::CALIBRATION;
    let ids: Vec<u32> = tok.encode(text).into_iter().cycle().take(prompt).collect();
    let run = |p: Placement| {
        set_placement(p);
        let (mut cache, mut trace) = (model.new_cache(), Trace::default());
        let mut step = |ids: &[u32]| model.forward_last(ids, &mut cache, &Controls::default(), Record::default(), &mut trace).expect("forward");
        let s = Instant::now();
        let first = step(&ids);
        let prefill = prompt as f64 / s.elapsed().as_secs_f64();
        let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
        let mut out = vec![top(&first)];
        let (mut logits, s) = (Vec::new(), Instant::now());
        for _ in 0..new {
            logits = step(&[*out.last().unwrap()]);
            out.push(top(&logits));
        }
        (prefill, new as f64 / s.elapsed().as_secs_f64(), out, first, logits)
    };
    let modes = [Placement::Cpu, Placement::Auto, Placement::Gpu];
    // Page the file in and upload before anything is timed.
    let base = run(Placement::Cpu);
    modes.iter().for_each(|&m| drop(run(m)));
    let mut speed = [(); 3].map(|_| (Vec::new(), Vec::new()));
    for _ in 0..rounds {
        for (m, s) in modes.iter().zip(&mut speed) {
            let r = run(*m);
            s.0.push(r.0);
            s.1.push(r.1);
        }
    }
    let mid = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for (m, s) in modes.iter().zip(&mut speed) {
        let r = run(*m);
        let same = r.2.iter().zip(&base.2).take_while(|(a, b)| a == b).count();
        let far = r.3.iter().zip(&base.3).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("{m:?}: prefill {:.1} tok/s, decode {:.1} tok/s; same greedy tokens as the CPU: {same}/{}; largest prompt logit difference {far:.2e}", mid(&mut s.0), mid(&mut s.1), r.2.len());
    }
}

/// One f32 product with its weights copied to the GPU for the call (`gpu::sgemm_nt`), against the
/// same product on the CPU, in turn.
fn uploads(reps: usize) {
    println!("{:>12} {:>6} {:>10} {:>10} {:>7}", "rows x cols", "tokens", "cpu us", "mps us", "cpu/mps");
    for (rows, cols) in [(512, 512), (1536, 1536), (8960, 1536), (4096, 4096), (12288, 4096), (65536, 1536)] {
        let bytes = noise(4 * rows * cols, WeightKind::F32);
        let w: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let cpu = Linear::from_f32(rows, cols, w.clone());
        for tokens in [8usize, 64, 128, 256, 512, 1024, 2048] {
            let x: Vec<f32> = (0..tokens * cols).map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0).collect();
            let mut y = vec![0f32; tokens * rows];
            let (mut c, mut g) = (Vec::new(), Vec::new());
            for _ in 0..reps {
                set_placement(Placement::Cpu);
                c.push(median(1, || drop(std::hint::black_box(cpu.forward_cpu(&x, tokens)))));
                set_placement(Placement::Gpu);
                g.push(median(1, || assert!(sgemm_nt(tokens, rows, cols, &x, &w, &mut y), "no Metal here")));
            }
            c.sort_by(f64::total_cmp);
            g.sort_by(f64::total_cmp);
            let (c, g) = (c[reps / 2], g[reps / 2]);
            println!("{:>12} {tokens:>6} {c:>10.0} {g:>10.0} {:>7.2}", format!("{rows}x{cols}"), c / g);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "uploads") {
        return uploads(args.get(1).and_then(|s| s.parse().ok()).unwrap_or(9).max(1));
    }
    if args.first().is_some_and(|a| a == "model") {
        let n = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
        return model(args.get(1).expect("PATH"), n(2, 64), n(3, 48), n(4, 5));
    }
    let only = std::env::args().nth(1).filter(|s| s != "all");
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(15);
    let kinds: [(&str, WeightKind, Option<u32>); 11] = [
        ("F32", WeightKind::F32, None),
        ("F16", WeightKind::F16, None),
        ("BF16", WeightKind::BF16, None),
        ("Q8_0", WeightKind::Q8_0, Some(8)),
        ("Q4_0", WeightKind::Q4_0, Some(2)),
        ("Q2_K", WeightKind::Q2K, Some(10)),
        ("Q3_K", WeightKind::Q3K, Some(11)),
        ("Q4_K", WeightKind::Q4K, Some(12)),
        ("Q5_K", WeightKind::Q5K, Some(13)),
        ("Q6_K", WeightKind::Q6K, Some(14)),
        ("IQ4_XS", WeightKind::Iq4Xs, Some(23)),
    ];
    println!("{:7} {:>12} {:>6} {:>10} {:>10} {:>7}", "kind", "rows x cols", "tokens", "cpu us", "gpu us", "cpu/gpu");
    for (name, kind, type_id) in kinds {
        if only.as_deref().is_some_and(|o| !o.eq_ignore_ascii_case(name)) {
            continue;
        }
        for (rows, cols) in [(512, 512), (1536, 1536), (8960, 1536), (4096, 4096), (12288, 4096), (65536, 1536)] {
            let bytes = noise(kind.row_bytes(cols).unwrap() * rows, kind);
            // None with MODELDIVE_NO_GPU=1 or without a GPU: then only the CPU is timed.
            let gpu = upload_weights(&bytes, kind);
            let cpu = Linear::from_stored(rows, cols, bytes, kind, type_id);
            for tokens in [1usize, 2, 4, 8, 16, 32, 64, 128, 512] {
                if rows * cols * tokens > 20_000_000_000 {
                    continue;
                }
                let x: Vec<f32> = (0..tokens * cols).map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0).collect();
                let mut y = vec![0f32; tokens * rows];
                let c = median(reps, || {
                    std::hint::black_box(cpu.forward_cpu(&x, tokens));
                });
                let g = gpu.as_ref().map_or(f64::NAN, |w| median(reps, || assert!(matmul_resident(tokens, rows, cols, &x, w, &mut y))));
                println!("{name:7} {:>12} {tokens:>6} {c:>10.0} {g:>10.0} {:>7.2}", format!("{rows}x{cols}"), c / g);
            }
        }
    }
}

/// The median time of `f` in microseconds.
fn median(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..reps.max(1))
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

/// Pseudo-random weights of a kind; floats stay finite and small.
fn noise(len: usize, kind: WeightKind) -> Vec<u8> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    match kind {
        WeightKind::F32 => (0..len / 4).flat_map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        WeightKind::BF16 => (0..len / 2).flat_map(|_| ((((next() % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).to_le_bytes()).collect(),
        WeightKind::F16 => (0..len / 2).flat_map(|_| ((next() as u16 & 0x83FF) | 0x3800).to_le_bytes()).collect(),
        // Any bit pattern is a valid block except for the half-precision scales.
        _ => (0..len).map(|_| (next() >> 24) as u8 & 0x3B).collect(),
    }
}
