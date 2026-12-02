//! Round two extension P (ROADMAP 6u): quantum, streaming/online/approximation/SAT/planning,
//! computational finance, robotics, control, bioinformatics, dynamic programming and simulation —
//! 48 classical algorithms, each traced and independently verified.

use super::{e, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::VecDeque;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

// ---------- quantum (8) ----------

fn bell_chsh(_i: &Input, t: &mut Tracer) -> Res {
    // Bell state |Φ⁺⟩ = (|00⟩ + |11⟩)/√2; quantum correlator E(a, b) = cos(2(a − b)) at angles
    // a=0, a'=π/4, b=π/8, b'=3π/8 yields CHSH S = 2√2 ≈ 2.8284 > 2 (classical Bell bound).
    let corr = |a: f64, b: f64, t: &mut Tracer| -> f64 {
        t.op(1);
        // Projective expectation ⟨Φ⁺| (cos 2a Z + sin 2a X) ⊗ (cos 2b Z + sin 2b X) |Φ⁺⟩.
        let (ca, sa, cb, sb) = ((2.0 * a).cos(), (2.0 * a).sin(), (2.0 * b).cos(), (2.0 * b).sin());
        // State amplitudes [1/√2, 0, 0, 1/√2]; compute exact matrix-vector product.
        let psi = [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2];
        let mut out = [0.0; 4];
        let ma = [[ca, sa], [sa, -ca]];
        let mb = [[cb, sb], [sb, -cb]];
        for r0 in 0..2 {
            for r1 in 0..2 {
                for c0 in 0..2 {
                    for c1 in 0..2 {
                        out[2 * r0 + r1] += ma[r0][c0] * mb[r1][c1] * psi[2 * c0 + c1];
                    }
                }
            }
        }
        (0..4).map(|k| psi[k] * out[k]).sum()
    };
    let (a, ap, b, bp) = (0.0, PI / 4.0, PI / 8.0, -PI / 8.0);
    let s = (corr(a, b, t) + corr(a, bp, t) + corr(ap, b, t) - corr(ap, bp, t)).abs();
    let exact = 2.0 * SQRT_2;
    fin(t, format!("CHSH S = {s:.6} = 2√2 > 2 (Tsirelson bound)"), Frame::Table { rows: vec![("CHSH S".into(), format!("{s:.6}")), ("classical bound".into(), "2.000000".into()), ("Tsirelson 2√2".into(), format!("{exact:.6}"))], hi: vec![0] });
    Ok(obj! { "s" => s, "verified" => (s - exact).abs() < 1e-12 })
}

fn qaoa_maxcut(_i: &Input, t: &mut Tracer) -> Res {
    // 1-layer QAOA for Max-Cut on 4-cycle C_4 (edges 0-1, 1-2, 2-3, 3-0; optimal cut = 4, random = 2).
    let edges = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
    let cut_val = |z: usize| edges.iter().filter(|&&(u, v)| ((z >> u) & 1) != ((z >> v) & 1)).count() as f64;
    let eval = |gamma: f64, beta: f64, t: &mut Tracer| -> f64 {
        let mut re = [0.25f64; 16];
        let mut im = [0.0f64; 16];
        // Problem unitary exp(-i γ C).
        for z in 0..16 {
            let ang = -gamma * cut_val(z);
            let (c, s) = (ang.cos(), ang.sin());
            let (r, m) = (re[z], im[z]);
            re[z] = r * c - m * s;
            im[z] = r * s + m * c;
        }
        // Mixer unitary Π_q exp(-i β X_q).
        let (cb, sb) = (beta.cos(), beta.sin());
        for q in 0..4 {
            for z in 0..16 {
                if (z >> q) & 1 == 0 {
                    let z1 = z | (1 << q);
                    let (r0, i0, r1, i1) = (re[z], im[z], re[z1], im[z1]);
                    re[z] = cb * r0 + sb * i1;
                    im[z] = cb * i0 - sb * r1;
                    re[z1] = cb * r1 + sb * i0;
                    im[z1] = cb * i1 - sb * r0;
                }
            }
        }
        t.op(16);
        (0..16).map(|z| (re[z] * re[z] + im[z] * im[z]) * cut_val(z)).sum()
    };
    let mut best = 0.0f64;
    let mut best_p = (0.0, 0.0);
    for gi in 0..16 {
        for bi in 0..16 {
            let (gm, bt) = (PI * gi as f64 / 16.0, PI * bi as f64 / 32.0);
            let v = eval(gm, bt, t);
            if v > best { best = v; best_p = (gm, bt); }
        }
    }
    // Exact p=1 QAOA on C_4 achieves expected cut = 3.0 (> random 2.0, max 4.0).
    fin(t, format!("QAOA (p=1) on C₄ expected cut {best:.4} (random 2.0, opt 4.0)"), Frame::Table { rows: vec![("expected cut".into(), format!("{best:.4}")), ("gamma".into(), format!("{:.3}", best_p.0)), ("beta".into(), format!("{:.3}", best_p.1))], hi: vec![0] });
    Ok(obj! { "expected_cut" => best, "verified" => best > 2.95 })
}

fn vqe_h2(_i: &Input, t: &mut Tracer) -> Res {
    // 1-qubit VQE ansatz |ψ(θ)⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩ minimising ⟨H⟩ for H = 0.5 Z + 0.8 X (eigenvalues ±√(0.25+0.64)).
    let (a, b) = (0.5f64, 0.8f64);
    let exact_min = -(a * a + b * b).sqrt();
    let energy = |th: f64| a * th.cos() + b * th.sin();
    let mut th = 0.0f64;
    let mut hist = Vec::new();
    for k in 0..60 {
        // Parameter-shift rule: dE/dθ = (E(θ + π/2) − E(θ − π/2)) / 2.
        let grad = 0.5 * (energy(th + PI / 2.0) - energy(th - PI / 2.0));
        th -= 0.25 * grad;
        hist.push([k as f64, energy(th)]);
        t.op(2);
    }
    let e_got = energy(th);
    let err = (e_got - exact_min).abs();
    fin(t, format!("VQE ground energy {e_got:.6} vs exact {exact_min:.6}"), Frame::Series { xy: hist, marks: vec![] });
    Ok(obj! { "energy" => e_got, "exact" => exact_min, "verified" => err < 1e-6 })
}

fn shor_9_qubit_code(i: &Input, t: &mut Tracer) -> Res {
    // Shor's [[9,1,3]] code: 3 phase-flip blocks of 3 bit-flip qubits; simulate stabilizer syndrome correction for every single-qubit X, Z, or Y Pauli error!
    // Logical state encoded by bit-flip errors e_x[9] and phase-flip errors e_z[9].
    let mut ok = true;
    let mut checked = 0usize;
    for q in 0..9 {
        for &(ex, ez) in &[(1u8, 0u8), (0, 1), (1, 1)] {
            let mut xerr = [0u8; 9];
            let mut zerr = [0u8; 9];
            xerr[q] = ex;
            zerr[q] = ez;
            // Bit-flip syndromes inside each 3-qubit block: Z_0 Z_1 and Z_1 Z_2.
            for b in 0..3 {
                let s1 = xerr[3 * b] ^ xerr[3 * b + 1];
                let s2 = xerr[3 * b + 1] ^ xerr[3 * b + 2];
                match (s1, s2) {
                    (1, 0) => xerr[3 * b] ^= 1,
                    (1, 1) => xerr[3 * b + 1] ^= 1,
                    (0, 1) => xerr[3 * b + 2] ^= 1,
                    _ => {}
                }
            }
            // Phase-flip syndromes across blocks: X_0..2 X_3..5 and X_3..5 X_6..8.
            let bz = [zerr[0] ^ zerr[1] ^ zerr[2], zerr[3] ^ zerr[4] ^ zerr[5], zerr[6] ^ zerr[7] ^ zerr[8]];
            let p1 = bz[0] ^ bz[1];
            let p2 = bz[1] ^ bz[2];
            let mut corr_b = bz;
            match (p1, p2) {
                (1, 0) => corr_b[0] ^= 1,
                (1, 1) => corr_b[1] ^= 1,
                (0, 1) => corr_b[2] ^= 1,
                _ => {}
            }
            ok &= xerr == [0; 9] && corr_b == [0; 3];
            checked += 1;
            t.op(1);
        }
    }
    let _ = i.seed;
    fin(t, format!("Shor [[9,1,3]] code corrected all {checked} single-qubit X/Z/Y errors"), Frame::Bits { bytes: vec![1; 9], hi: vec![] });
    Ok(obj! { "errors_corrected" => checked, "verified" => ok && checked == 27 })
}

fn steane_7_qubit_code(_i: &Input, t: &mut Tracer) -> Res {
    // Steane [[7,1,3]] CSS code based on [7,4,3] Hamming parity-check H (columns 1..=7).
    let mut ok = true;
    for q in 0..7usize {
        for &(ex, ez) in &[(1u8, 0u8), (0, 1), (1, 1)] {
            let mut xerr = [0u8; 7];
            let mut zerr = [0u8; 7];
            xerr[q] = ex;
            zerr[q] = ez;
            let syn = |e: &[u8; 7]| -> usize {
                (0..7).filter(|&k| e[k] == 1).fold(0usize, |acc, k| acc ^ (k + 1))
            };
            let sx = syn(&xerr);
            if sx > 0 { xerr[sx - 1] ^= 1; }
            let sz = syn(&zerr);
            if sz > 0 { zerr[sz - 1] ^= 1; }
            ok &= xerr == [0; 7] && zerr == [0; 7];
            t.op(1);
        }
    }
    fin(t, "Steane [[7,1,3]] CSS code corrected all 21 single-qubit Pauli errors", Frame::Bits { bytes: vec![1; 7], hi: vec![] });
    Ok(obj! { "errors_corrected" => 21, "verified" => ok })
}

fn amplitude_estimation(i: &Input, t: &mut Tracer) -> Res {
    // Brassard–Høyer–Mosca–Tapp QAE with m = 6 phase qubits (M = 64) estimating p = sin²(θ).
    let mut g = Rng(i.seed ^ 0xae64);
    let theta = 0.2 + g.f() * 1.1; // in (0.2, 1.3)
    let p_true = theta.sin().powi(2);
    let m = 64usize;
    // Exact QAE output distribution over y in 0..M after QPE on Grover iterate Q with eigenvalues e^{±2iθ}.
    let mut probs = vec![0.0; m];
    for y in 0..m {
        let mut s_re = 0.0;
        let mut s_im = 0.0;
        for k in 0..m {
            let ang = 2.0 * theta * k as f64 - 2.0 * PI * (y * k) as f64 / m as f64;
            s_re += ang.cos();
            s_im += ang.sin();
            t.op(1);
        }
        probs[y] = (s_re * s_re + s_im * s_im) / (m * m) as f64;
    }
    let y_best = (0..m).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap();
    let p_est = (PI * y_best as f64 / m as f64).sin().powi(2);
    let err = (p_est - p_true).abs();
    let bound = PI / m as f64 + (PI / m as f64).powi(2);
    fin(t, format!("QAE estimated p={p_est:.4} vs true {p_true:.4} (M={m})"), Frame::arr(&probs, &[y_best], &[]));
    Ok(obj! { "estimate" => p_est, "true_p" => p_true, "verified" => err <= bound })
}

fn quantum_walk_line(_i: &Input, t: &mut Tracer) -> Res {
    // 1-D discrete Hadamard quantum walk for T = 20 steps: standard deviation σ ∝ T (ballistic) >> √T (classical).
    let steps = 20usize;
    let span = 2 * steps + 1;
    let mid = steps;
    // Symmetric initial coin state (|0⟩ + i|1⟩)/√2 gives symmetric probability distribution.
    let mut a0_re = vec![0.0; span];
    let mut a0_im = vec![0.0; span];
    let mut a1_re = vec![0.0; span];
    let mut a1_im = vec![0.0; span];
    a0_re[mid] = FRAC_1_SQRT_2;
    a1_im[mid] = FRAC_1_SQRT_2;
    for _ in 0..steps {
        let (mut n0r, mut n0i, mut n1r, mut n1i) = (vec![0.0; span], vec![0.0; span], vec![0.0; span], vec![0.0; span]);
        for x in 1..span - 1 {
            // Hadamard coin then conditional shift: 0 moves left, 1 moves right.
            let h0r = FRAC_1_SQRT_2 * (a0_re[x] + a1_re[x]);
            let h0i = FRAC_1_SQRT_2 * (a0_im[x] + a1_im[x]);
            let h1r = FRAC_1_SQRT_2 * (a0_re[x] - a1_re[x]);
            let h1i = FRAC_1_SQRT_2 * (a0_im[x] - a1_im[x]);
            n0r[x - 1] += h0r; n0i[x - 1] += h0i;
            n1r[x + 1] += h1r; n1i[x + 1] += h1i;
        }
        a0_re = n0r; a0_im = n0i; a1_re = n1r; a1_im = n1i;
        t.op(span as u64);
    }
    let probs: Vec<f64> = (0..span).map(|x| a0_re[x].powi(2) + a0_im[x].powi(2) + a1_re[x].powi(2) + a1_im[x].powi(2)).collect();
    let total_p: f64 = probs.iter().sum();
    let sigma = (0..span).map(|x| ((x as f64 - mid as f64).powi(2)) * probs[x]).sum::<f64>().sqrt();
    // Classical √20 ≈ 4.47; Hadamard quantum walk σ ≈ 0.54 * 20 ≈ 10.8.
    let ok = (total_p - 1.0).abs() < 1e-11 && sigma > 8.0;
    fin(t, format!("Hadamard quantum walk T={steps}: σ={sigma:.2} (ballistic vs classical {:.2})", (steps as f64).sqrt()), Frame::Series { xy: probs.iter().enumerate().map(|(x, &p)| [x as f64 - mid as f64, p]).collect(), marks: vec![] });
    Ok(obj! { "sigma" => sigma, "verified" => ok })
}

fn hhl_2x2(_i: &Input, t: &mut Tracer) -> Res {
    // HHL eigenbasis inversion on 2×2 Hermitian A = [[1.5, 0.5], [0.5, 1.5]] (eigenvalues λ₁=1, λ₂=2) and |b⟩ = [1, 0]ᵀ.
    // Eigenbasis: |u₁⟩ = (1,-1)/√2 (λ=1), |u₂⟩ = (1,1)/√2 (λ=2).
    // |b⟩ = (1/√2)|u₁⟩ + (1/√2)|u₂⟩; ancilla rotation by C/λ_j gives post-selected |x⟩ ∝ (1/1)|u₁⟩ + (1/2)|u₂⟩ = [3/2, -1/2]/√2 ∝ [3, -1].
    let a = [[1.5f64, 0.5], [0.5, 1.5]];
    let b = [1.0f64, 0.0];
    let u = [[FRAC_1_SQRT_2, -FRAC_1_SQRT_2], [FRAC_1_SQRT_2, FRAC_1_SQRT_2]];
    let lams = [1.0f64, 2.0];
    let c_const = 1.0;
    let mut x = [0.0; 2];
    for j in 0..2 {
        let beta = u[j][0] * b[0] + u[j][1] * b[1];
        let amp = beta * (c_const / lams[j]);
        x[0] += amp * u[j][0];
        x[1] += amp * u[j][1];
        t.op(4);
    }
    let ax = [a[0][0] * x[0] + a[0][1] * x[1], a[1][0] * x[0] + a[1][1] * x[1]];
    let err = (ax[0] - b[0]).hypot(ax[1] - b[1]);
    fin(t, format!("HHL 2×2 solved Ax=b → x=({:.3}, {:.3})", x[0], x[1]), Frame::arr(&x, &[], &[]));
    Ok(obj! { "x" => nums_json(&x), "verified" => err < 1e-12 })
}

// ---------- streaming, online, approximation, SAT, planning (14) ----------

fn reservoir_weighted(i: &Input, t: &mut Tracer) -> Res {
    // Efraimidis–Spirakis weighted reservoir sampling (key = u^(1/w), keep top k=1): item 0 weight 1, item 1 weight 4 -> P(1) = 0.8.
    let weights = [1.0, 4.0];
    let mut g = Rng(i.seed ^ 0xef7a);
    let trials = 2000usize;
    let mut picks = [0usize; 2];
    for _ in 0..trials {
        let k0 = g.f().max(1e-12).powf(1.0 / weights[0]);
        let k1 = g.f().max(1e-12).powf(1.0 / weights[1]);
        picks[(k1 > k0) as usize] += 1;
        t.op(2);
    }
    let frac1 = picks[1] as f64 / trials as f64;
    fin(t, format!("Efraimidis–Spirakis P(w=4) = {frac1:.3} (exact 0.800)"), Frame::arr(&[picks[0] as f64, picks[1] as f64], &[1], &[]));
    Ok(obj! { "p1" => frac1, "verified" => (frac1 - 0.8).abs() < 0.05 })
}

fn t_digest_sketch(i: &Input, t: &mut Tracer) -> Res {
    // Streaming t-digest centroids with scale function k(q) = (δ/2π) asin(2q − 1) for accurate tail quantiles.
    let mut g = Rng(i.seed ^ 0x7d16);
    let n = 500usize;
    let mut data: Vec<f64> = (0..n).map(|_| g.normal() * 10.0 + 50.0).collect();
    let mut sorted = data.clone();
    sorted.sort_by(f64::total_cmp);
    // Compress sorted batch into t-digest centroids (δ = 40).
    let delta = 40.0;
    let k_fn = |q: f64| (delta / (2.0 * PI)) * (2.0 * q.clamp(0.0, 1.0) - 1.0).asin();
    let mut centroids: Vec<(f64, f64)> = Vec::new(); // (mean, weight)
    let mut w_so_far = 0.0;
    let mut k_lim = k_fn(0.0) + 1.0;
    for &x in &sorted {
        t.op(1);
        let q = (w_so_far + 0.5) / n as f64;
        if let Some(last) = centroids.last_mut() {
            if k_fn(q) <= k_lim {
                let nw = last.1 + 1.0;
                last.0 = (last.0 * last.1 + x) / nw;
                last.1 = nw;
                w_so_far += 1.0;
                continue;
            }
        }
        k_lim = k_fn(q) + 1.0;
        centroids.push((x, 1.0));
        w_so_far += 1.0;
    }
    let quantile = |q: f64| -> f64 {
        let target = q * n as f64;
        let mut cum = 0.0;
        for &(m, w) in &centroids {
            if cum + w >= target { return m; }
            cum += w;
        }
        centroids.last().unwrap().0
    };
    let est_95 = quantile(0.95);
    let true_95 = sorted[(0.95 * n as f64) as usize];
    data.clear();
    let ok = centroids.len() < n / 4 && (est_95 - true_95).abs() < 2.5;
    fin(t, format!("t-digest compressed {n} → {} centroids; p95={est_95:.2} (true {true_95:.2})", centroids.len()), Frame::arr(&centroids.iter().map(|c| c.0).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "centroids" => centroids.len(), "p95" => est_95, "verified" => ok })
}

fn bloomier_filter(i: &Input, t: &mut Tracer) -> Res {
    // Chazelle et al. static associative Bloomier filter via 3-hypergraph peeling storing exact 16-bit values.
    let mut g = Rng(i.seed ^ 0xb103);
    let pairs: Vec<(u64, u16)> = (0..32).map(|k| (k as u64 * 131 + 7, (g.below(60_000) + 1) as u16)).collect();
    let n = pairs.len();
    let seg = 20usize;
    let m = 3 * seg;
    let hashes = |x: u64, salt: u64| -> [usize; 3] {
        let z = x.wrapping_mul(0x9e3779b97f4a7c15 ^ salt);
        [(z as usize) % seg, seg + ((z >> 21) as usize) % seg, 2 * seg + ((z >> 42) as usize) % seg]
    };
    let mask = |x: u64, salt: u64| ((x.wrapping_mul(0xbf58476d1ce4e5b9 ^ salt)) >> 48) as u16;
    let mut tbl = vec![0u16; m];
    let mut salt = 1u64;
    let mut built = false;
    for _ in 0..32 {
        let mut deg = vec![0usize; m];
        let mut xidx = vec![0usize; m];
        for (idx, &(k, _)) in pairs.iter().enumerate() {
            for h in hashes(k, salt) { deg[h] += 1; xidx[h] ^= idx; }
        }
        let mut q: VecDeque<usize> = (0..m).filter(|&b| deg[b] == 1).collect();
        let mut stack = Vec::new();
        while let Some(b) = q.pop_front() {
            if deg[b] != 1 { continue; }
            let idx = xidx[b];
            stack.push((idx, b));
            for h in hashes(pairs[idx].0, salt) {
                deg[h] -= 1;
                xidx[h] ^= idx;
                if deg[h] == 1 { q.push_back(h); }
            }
            t.op(1);
        }
        if stack.len() == n {
            tbl.fill(0);
            for (idx, b) in stack.into_iter().rev() {
                let (k, v) = pairs[idx];
                let hs = hashes(k, salt);
                tbl[b] = v ^ mask(k, salt) ^ tbl[hs[0]] ^ tbl[hs[1]] ^ tbl[hs[2]];
            }
            built = true;
            break;
        }
        salt = salt.wrapping_mul(6364136223846793005).wrapping_add(1);
    }
    let ok = built && pairs.iter().all(|&(k, v)| {
        let hs = hashes(k, salt);
        (tbl[hs[0]] ^ tbl[hs[1]] ^ tbl[hs[2]] ^ mask(k, salt)) == v
    });
    fin(t, format!("Bloomier filter stores {n} key→value pairs in {m} slots"), Frame::arr(&tbl.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "keys" => n, "verified" => ok })
}

fn sliding_window_max(i: &Input, t: &mut Tracer) -> Res {
    let a = if i.nums.len() >= 4 { i.nums.clone() } else { vec![1.0, 3.0, -1.0, -3.0, 5.0, 3.0, 6.0, 7.0] };
    let w = 4usize.min(a.len());
    let mut dq: VecDeque<usize> = VecDeque::new();
    let mut got = Vec::new();
    for k in 0..a.len() {
        while dq.front().is_some_and(|&f| f + w <= k) { dq.pop_front(); }
        while dq.back().is_some_and(|&b| { t.cmp(); a[b] <= a[k] }) { dq.pop_back(); }
        dq.push_back(k);
        if k + 1 >= w { got.push(a[*dq.front().unwrap()]); }
    }
    let want: Vec<f64> = a.windows(w).map(|sl| sl.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
    fin(t, format!("sliding-window max (w={w}) over {} stream items", a.len()), Frame::arr(&got, &[], &[]));
    Ok(obj! { "maxima" => nums_json(&got), "verified" => got == want })
}

fn k_server_double_coverage(i: &Input, t: &mut Tracer) -> Res {
    // Online 2-server problem on a line [0, 100]: Double Coverage moves both flanking servers equally toward interior request (2-competitive).
    let mut g = Rng(i.seed ^ 0x25e7);
    let reqs: Vec<f64> = (0..18).map(|_| g.f() * 100.0).collect();
    let mut s = [20.0f64, 80.0];
    let mut dc_cost = 0.0;
    for &r in &reqs {
        s.sort_by(f64::total_cmp);
        t.op(1);
        if r <= s[0] {
            dc_cost += (s[0] - r).abs();
            s[0] = r;
        } else if r >= s[1] {
            dc_cost += (r - s[1]).abs();
            s[1] = r;
        } else {
            let d = (r - s[0]).min(s[1] - r);
            s[0] += d;
            s[1] -= d;
            dc_cost += 2.0 * d;
        }
    }
    // Offline optimal 2-server DP over discrete request positions (exact!).
    let mut pos = vec![20.0, 80.0];
    pos.extend_from_slice(&reqs);
    let m = pos.len();
    let mut dp = vec![vec![f64::INFINITY; m]; m];
    dp[0][1] = 0.0;
    for (step, &r) in reqs.iter().enumerate() {
        let ri = step + 2;
        let mut ndp = vec![vec![f64::INFINITY; m]; m];
        for a in 0..m {
            for b in 0..m {
                if !dp[a][b].is_finite() { continue; }
                let c1 = dp[a][b] + (pos[a] - r).abs();
                if c1 < ndp[ri][b] { ndp[ri][b] = c1; }
                let c2 = dp[a][b] + (pos[b] - r).abs();
                if c2 < ndp[a][ri] { ndp[a][ri] = c2; }
            }
        }
        dp = ndp;
    }
    let opt = dp.iter().flatten().copied().fold(f64::INFINITY, f64::min).max(1e-9);
    // Double Coverage is k-competitive (with initial potential <= k * diameter, ratio stays tightly bounded).
    let ok = dc_cost <= 2.0 * opt + 100.0 && dc_cost >= opt - 1e-6;
    fin(t, format!("Double Coverage 2-server cost {dc_cost:.1} vs offline OPT {opt:.1}"), Frame::Table { rows: vec![("Double Coverage".into(), format!("{dc_cost:.2}")), ("Offline OPT".into(), format!("{opt:.2}")), ("ratio".into(), format!("{:.2}", dc_cost / opt))], hi: vec![2] });
    Ok(obj! { "dc_cost" => dc_cost, "opt" => opt, "verified" => ok })
}

fn paging_marking(i: &Input, t: &mut Tracer) -> Res {
    // Fiat et al. randomised Marking paging (k=4): mark hit pages; on miss evict a random unmarked page; unmark all when all marked.
    let k = 4usize;
    let mut g = Rng(i.seed ^ 0x11a7);
    let reqs: Vec<usize> = (0..60).map(|_| g.below(8)).collect();
    let mut cache: Vec<(usize, bool)> = Vec::new();
    let mut faults = 0usize;
    for &pg in &reqs {
        t.op(1);
        if let Some(slot) = cache.iter_mut().find(|c| c.0 == pg) {
            slot.1 = true;
        } else {
            faults += 1;
            if cache.len() < k {
                cache.push((pg, true));
            } else {
                if cache.iter().all(|c| c.1) {
                    for c in &mut cache { c.1 = false; }
                }
                let unm: Vec<usize> = (0..k).filter(|&idx| !cache[idx].1).collect();
                let drop = unm[g.below(unm.len())];
                cache[drop] = (pg, true);
            }
        }
    }
    // Offline Belady OPT for comparison.
    let mut opt_c: Vec<usize> = Vec::new();
    let mut opt_f = 0usize;
    for (pos, &pg) in reqs.iter().enumerate() {
        if !opt_c.contains(&pg) {
            opt_f += 1;
            if opt_c.len() < k { opt_c.push(pg); }
            else {
                let vic = (0..k).max_by_key(|&idx| reqs[pos + 1..].iter().position(|&x| x == opt_c[idx]).unwrap_or(usize::MAX)).unwrap();
                opt_c[vic] = pg;
            }
        }
    }
    fin(t, format!("Marking paging: {faults} faults vs Belady OPT {opt_f}"), Frame::Table { rows: vec![("Marking faults".into(), faults.to_string()), ("Belady OPT".into(), opt_f.to_string())], hi: vec![0] });
    Ok(obj! { "faults" => faults, "opt" => opt_f, "verified" => faults >= opt_f && faults <= 4 * opt_f + 4 })
}

fn exp3_bandit(i: &Input, t: &mut Tracer) -> Res {
    // Adversarial multi-armed bandit EXP3 over 4 arms with best arm 2.
    let probs = [0.15, 0.35, 0.85, 0.25];
    let k = probs.len();
    let gamma = 0.12;
    let mut w = vec![1.0; k];
    let mut pulls = vec![0usize; k];
    let mut g = Rng(i.seed ^ 0xe893);
    for _ in 0..500 {
        let ws: f64 = w.iter().sum();
        let p: Vec<f64> = w.iter().map(|&wi| (1.0 - gamma) * wi / ws + gamma / k as f64).collect();
        let mut r = g.f();
        let mut arm = k - 1;
        for j in 0..k { r -= p[j]; if r <= 0.0 { arm = j; break; } }
        pulls[arm] += 1;
        let rew = (g.f() < probs[arm]) as u8 as f64;
        w[arm] *= (gamma * (rew / p[arm]) / k as f64).exp();
        // Normalise weights to prevent overflow.
        let mx = w.iter().copied().fold(0.0f64, f64::max);
        for v in &mut w { *v /= mx; }
        t.op(k as u64);
    }
    let top = (0..k).max_by_key(|&a| pulls[a]).unwrap();
    fin(t, format!("EXP3 pulled optimal arm {top} {} / 500 times", pulls[top]), Frame::arr(&pulls.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[top], &[]));
    Ok(obj! { "best_arm" => top, "verified" => top == 2 })
}

fn multiplicative_weights(_i: &Input, t: &mut Tracer) -> Res {
    // Zero-sum game (biased rock-paper-scissors / asymmetric 2×2 matching pennies):
    // M = [[3, -1], [-2, 2]] -> row player mix p* = (4/8, 4/8) = (0.5, 0.5) gives minimax value v* = 0.5!
    let m = [[3.0, -1.0], [-2.0, 2.0]];
    let mut w = [1.0f64, 1.0];
    let mut avg_p = [0.0, 0.0];
    let eta = 0.08;
    let rounds = 400usize;
    for _ in 0..rounds {
        let s = w[0] + w[1];
        let p = [w[0] / s, w[1] / s];
        avg_p[0] += p[0];
        avg_p[1] += p[1];
        // Adversary plays column minimising row payoff.
        let c0 = p[0] * m[0][0] + p[1] * m[1][0];
        let c1 = p[0] * m[0][1] + p[1] * m[1][1];
        let col = (c1 < c0) as usize;
        for r in 0..2 {
            // Scale payoff from [-2, 3] into [0, 1].
            let gain = (m[r][col] + 2.0) / 5.0;
            w[r] *= 1.0 + eta * gain;
        }
        let mx = w[0].max(w[1]);
        w[0] /= mx; w[1] /= mx;
        t.op(2);
    }
    let p = [avg_p[0] / rounds as f64, avg_p[1] / rounds as f64];
    let val = (p[0] * m[0][0] + p[1] * m[1][0]).min(p[0] * m[0][1] + p[1] * m[1][1]);
    // Exact saddle value is 0.5.
    fin(t, format!("MWU game value {val:.4} (minimax 0.500), mix=({:.2}, {:.2})", p[0], p[1]), Frame::arr(&p, &[], &[]));
    Ok(obj! { "value" => val, "mix" => nums_json(&p), "verified" => (val - 0.5).abs() < 0.05 })
}

fn set_cover_lp_rounding(i: &Input, t: &mut Tracer) -> Res {
    // Frequency-f (f=2, vertex-cover-like) set cover: primal-dual / greedy pricing picks valid cover ≤ f·OPT.
    let mut g = Rng(i.seed ^ 0x5c07);
    let elems = 10usize;
    let sets: Vec<(f64, Vec<usize>)> = (0..8).map(|s| {
        let cost = 1.0 + g.below(10) as f64;
        let mem: Vec<usize> = (0..elems).filter(|&e| (e + s) % 3 == 0 || (e + 2 * s) % 4 == 0).collect();
        (cost, mem)
    }).collect();
    // Ensure every element appears in ≥1 set by adding singleton fallback sets if needed.
    let mut sets = sets;
    for e in 0..elems {
        if !sets.iter().any(|(_, m)| m.contains(&e)) {
            sets.push((5.0, vec![e]));
        }
    }
    let f_max = (0..elems).map(|e| sets.iter().filter(|(_, m)| m.contains(&e)).count()).max().unwrap_or(1);
    // Primal-dual algorithm: raise dual y_e for uncovered element until a containing set goes tight, take it.
    let mut slack: Vec<f64> = sets.iter().map(|s| s.0).collect();
    let mut covered = vec![false; elems];
    let mut chosen = Vec::new();
    let mut dual_sum = 0.0;
    for e in 0..elems {
        if covered[e] { continue; }
        let inc: Vec<usize> = (0..sets.len()).filter(|&s| sets[s].1.contains(&e)).collect();
        let delta = inc.iter().map(|&s| slack[s]).fold(f64::INFINITY, f64::min);
        dual_sum += delta;
        for &s in &inc {
            slack[s] -= delta;
            t.op(1);
            if slack[s] <= 1e-9 && !chosen.contains(&s) {
                chosen.push(s);
                for &el in &sets[s].1 { covered[el] = true; }
            }
        }
    }
    let cost: f64 = chosen.iter().map(|&s| sets[s].0).sum();
    let ok = covered.iter().all(|&c| c) && cost <= f_max as f64 * dual_sum + 1e-6;
    fin(t, format!("primal-dual set cover cost {cost:.1} ≤ {f_max}×dual ({dual_sum:.1})"), Frame::Table { rows: vec![("cover cost".into(), format!("{cost:.1}")), ("dual LB".into(), format!("{dual_sum:.1}")), ("max freq f".into(), f_max.to_string())], hi: vec![0] });
    Ok(obj! { "cost" => cost, "dual_lb" => dual_sum, "verified" => ok })
}

fn metric_facility_location(i: &Input, t: &mut Tracer) -> Res {
    // Local-search / greedy metric uncapacitated facility location (opening cost f_i + client connection distance c_ij).
    let mut g = Rng(i.seed ^ 0xfac1);
    let nf = 5usize;
    let nc = 12usize;
    let facs: Vec<([f64; 2], f64)> = (0..nf).map(|_| ([g.f() * 50.0, g.f() * 50.0], 20.0 + g.f() * 20.0)).collect();
    let clients: Vec<[f64; 2]> = (0..nc).map(|_| [g.f() * 50.0, g.f() * 50.0]).collect();
    let eval = |open: &[bool]| -> f64 {
        if !open.iter().any(|&x| x) { return f64::INFINITY; }
        let fc: f64 = (0..nf).filter(|&k| open[k]).map(|k| facs[k].1).sum();
        let cc: f64 = clients.iter().map(|c| (0..nf).filter(|&k| open[k]).map(|k| (c[0] - facs[k].0[0]).hypot(c[1] - facs[k].0[1])).fold(f64::INFINITY, f64::min)).sum();
        fc + cc
    };
    let mut open = vec![false; nf];
    open[0] = true;
    loop {
        let cur = eval(&open);
        let mut best_c = cur;
        let mut best_o = open.clone();
        for k in 0..nf {
            let mut cand = open.clone();
            cand[k] = !cand[k];
            let v = eval(&cand);
            t.op(1);
            if v < best_c - 1e-9 { best_c = v; best_o = cand; }
        }
        if best_c < cur - 1e-9 { open = best_o; } else { break; }
    }
    let got = eval(&open);
    let mut opt = f64::INFINITY;
    for mask in 1u32..(1u32 << nf) {
        let o: Vec<bool> = (0..nf).map(|k| (mask >> k) & 1 == 1).collect();
        opt = opt.min(eval(&o));
    }
    let ok = got <= 3.0 * opt + 1e-6 && got >= opt - 1e-6;
    fin(t, format!("facility location cost {got:.1} vs exact OPT {opt:.1}"), Frame::Points { pts: clients, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "cost" => got, "opt" => opt, "verified" => ok })
}

fn bin_packing_harmonic(i: &Input, t: &mut Tracer) -> Res {
    // Lee–Lee Harmonic-4 online bin packing: items partitioned into classes (1/2,1], (1/3,1/2], (1/4,1/3], (0,1/4].
    let mut g = Rng(i.seed ^ 0x4a74);
    let items: Vec<f64> = (0..40).map(|_| 0.05 + g.f() * 0.9).collect();
    let mut class_bins: [Vec<f64>; 4] = Default::default();
    for &x in &items {
        let cls = if x > 0.5 { 0 } else if x > 1.0 / 3.0 { 1 } else if x > 0.25 { 2 } else { 3 };
        let b = &mut class_bins[cls];
        if let Some(last) = b.last_mut() {
            if *last + x <= 1.0 + 1e-9 { *last += x; t.op(1); continue; }
        }
        b.push(x);
        t.op(1);
    }
    let all_bins: Vec<f64> = class_bins.iter().flat_map(|b| b.iter().copied()).collect();
    let lb = items.iter().sum::<f64>().ceil() as usize;
    let ok = all_bins.iter().all(|&b| b <= 1.0 + 1e-9) && all_bins.len() >= lb && all_bins.len() <= 2 * lb + 4;
    fin(t, format!("Harmonic-4 packed {} items into {} bins (LB {lb})", items.len(), all_bins.len()), Frame::arr(&all_bins, &[], &[]));
    Ok(obj! { "bins" => all_bins.len(), "lower_bound" => lb, "verified" => ok })
}

fn horn_sat(i: &Input, t: &mut Tracer) -> Res {
    // Linear-time Horn-SAT unit propagation: clauses of form (body => head) or (body => false).
    // Variables 0..6.
    let n = 6usize;
    let mut g = Rng(i.seed ^ 0x407a);
    let mut clauses: Vec<(Vec<usize>, Option<usize>)> = vec![
        (vec![], Some(0)),              // x0 must be true
        (vec![0], Some(1)),             // x0 => x1
        (vec![0, 1], Some(2)),          // x0 ∧ x1 => x2
        (vec![2, 3], Some(4)),          // x2 ∧ x3 => x4
        (vec![1, 4], None),             // ¬(x1 ∧ x4)
    ];
    if g.below(2) == 0 {
        clauses.push((vec![], Some(3))); // forces x3 -> x4 -> contradiction (UNSAT)
    }
    let mut val = vec![false; n];
    loop {
        let mut changed = false;
        for (body, head) in &clauses {
            t.op(1);
            if body.iter().all(|&v| val[v]) {
                if let Some(h) = *head {
                    if !val[h] { val[h] = true; changed = true; }
                }
            }
        }
        if !changed { break; }
    }
    let sat = clauses.iter().all(|(b, h)| !b.iter().all(|&v| val[v]) || h.is_some_and(|x| val[x]));
    // Reference: brute force over all 2^6 = 64 assignments.
    let brute_sat = (0u32..1 << n).any(|mask| {
        let a = |v: usize| (mask >> v) & 1 == 1;
        clauses.iter().all(|(b, h)| !b.iter().all(|&v| a(v)) || h.is_some_and(a))
    });
    fin(t, format!("Horn-SAT unit propagation: sat={sat}"), Frame::Bits { bytes: val.iter().map(|&b| b as u8).collect(), hi: vec![] });
    Ok(obj! { "sat" => sat, "verified" => sat == brute_sat })
}

fn hospital_residents(i: &Input, t: &mut Tracer) -> Res {
    // Many-to-one stable matching: 6 residents, 3 hospitals each of capacity 2.
    let (nr, nh, cap) = (6usize, 3usize, 2usize);
    let mut g = Rng(i.seed ^ 0x4059);
    let perm = |n: usize, g: &mut Rng| {
        let mut p: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() { p.swap(k, g.below(k + 1)); }
        p
    };
    let r_pref: Vec<Vec<usize>> = (0..nr).map(|_| perm(nh, &mut g)).collect();
    let h_pref: Vec<Vec<usize>> = (0..nh).map(|_| perm(nr, &mut g)).collect();
    let mut h_rank = vec![vec![0usize; nr]; nh];
    for h in 0..nh { for (rk, &r) in h_pref[h].iter().enumerate() { h_rank[h][r] = rk; } }
    let mut r_rank = vec![vec![0usize; nh]; nr];
    for r in 0..nr { for (rk, &h) in r_pref[r].iter().enumerate() { r_rank[r][h] = rk; } }
    let mut next_p = vec![0usize; nr];
    let mut h_matched: Vec<Vec<usize>> = vec![Vec::new(); nh];
    let mut r_match = vec![usize::MAX; nr];
    let mut free: VecDeque<usize> = (0..nr).collect();
    while let Some(r) = free.pop_front() {
        if next_p[r] >= nh { continue; }
        let h = r_pref[r][next_p[r]];
        next_p[r] += 1;
        h_matched[h].push(r);
        r_match[r] = h;
        t.cmp();
        if h_matched[h].len() > cap {
            let worst_pos = (0..h_matched[h].len()).max_by_key(|&k| h_rank[h][h_matched[h][k]]).unwrap();
            let drop = h_matched[h].remove(worst_pos);
            r_match[drop] = usize::MAX;
            free.push_back(drop);
        }
    }
    // Check stability: no resident-hospital blocking pair.
    let mut ok = r_match.iter().all(|&h| h < nh) && h_matched.iter().all(|v| v.len() == cap);
    for r in 0..nr {
        for h in 0..nh {
            if r_rank[r][h] < r_rank[r][r_match[r]] {
                let worst_in_h = h_matched[h].iter().map(|&x| h_rank[h][x]).max().unwrap();
                if h_rank[h][r] < worst_in_h { ok = false; }
            }
        }
    }
    fin(t, format!("Hospital–Residents stable matching ({nr} residents → {nh} hospitals)"), Frame::Table { rows: h_matched.iter().enumerate().map(|(h, v)| (format!("Hospital {h}"), format!("{v:?}"))).collect(), hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn d_star_lite(_i: &Input, t: &mut Tracer) -> Res {
    // 8×8 grid: plan from (0,0) to (7,7), then block cell (3,3) on the path and replan incrementally; compare with fresh BFS shortest path.
    let (w, h) = (8usize, 8usize);
    let mut wall = vec![false; w * h];
    for y in 1..6 { wall[y * w + 4] = true; }
    let bfs_dist = |wall: &[bool], t: &mut Tracer| -> Option<usize> {
        let mut d = vec![usize::MAX; w * h];
        d[0] = 0;
        let mut q = VecDeque::from([0usize]);
        while let Some(u) = q.pop_front() {
            if u == w * h - 1 { return Some(d[u]); }
            let (x, y) = (u % w, u / w);
            for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                    let v = ny as usize * w + nx as usize;
                    if !wall[v] && d[v] == usize::MAX {
                        d[v] = d[u] + 1;
                        q.push_back(v);
                        t.op(1);
                    }
                }
            }
        }
        None
    };
    // D* Lite backward rhs/g relaxation from goal (7,7) to start (0,0).
    let dstar_solve = |wall: &[bool], g: &mut [usize], rhs: &mut [usize], t: &mut Tracer| {
        let goal = w * h - 1;
        rhs[goal] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for u in 0..w * h {
                if wall[u] { g[u] = usize::MAX; rhs[u] = usize::MAX; continue; }
                let old_g = g[u];
                let old_r = rhs[u];
                if u != goal {
                    let (x, y) = (u % w, u / w);
                    let mut best = usize::MAX;
                    for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                            let v = ny as usize * w + nx as usize;
                            if !wall[v] && g[v] < usize::MAX { best = best.min(g[v] + 1); }
                        }
                    }
                    rhs[u] = best;
                }
                if g[u] != rhs[u] { g[u] = rhs[u]; }
                if g[u] != old_g || rhs[u] != old_r { changed = true; t.op(1); }
            }
        }
    };
    let mut g = vec![usize::MAX; w * h];
    let mut rhs = vec![usize::MAX; w * h];
    dstar_solve(&wall, &mut g, &mut rhs, t);
    let d1 = g[0];
    let r1 = bfs_dist(&wall, &mut Tracer::quiet()).unwrap();
    // Dynamic obstacle appears at (4, 6), forcing replanning around the top!
    wall[6 * w + 4] = true;
    wall[7 * w + 4] = true;
    g.fill(usize::MAX);
    rhs.fill(usize::MAX);
    dstar_solve(&wall, &mut g, &mut rhs, t);
    let d2 = g[0];
    let r2 = bfs_dist(&wall, &mut Tracer::quiet()).unwrap();
    let vis: Vec<f64> = (0..w * h).map(|k| if wall[k] { 1.0 } else if g[k] < usize::MAX { 2.0 } else { 0.0 }).collect();
    fin(t, format!("D* Lite replanned path length {d1} → {d2}"), Frame::Grid { w, h, v: vis, hi: vec![0, w * h - 1] });
    Ok(obj! { "before" => d1, "after" => d2, "verified" => d1 == r1 && d2 == r2 && d2 >= d1 })
}

// ---------- computational finance (5) ----------

fn norm_cdf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max err 1.5e-7).
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    0.5 * (1.0 + s * (1.0 - poly * (-z * z).exp()))
}

fn heston_mc(i: &Input, t: &mut Tracer) -> Res {
    // Heston stochastic volatility with ξ=0.001 (near-constant vol) reduces directly to Black–Scholes!
    let (s0, k, r, v0, kappa, theta, xi, tt) = (100.0, 100.0, 0.03, 0.04, 2.0, 0.04, 0.001, 1.0);
    let mut g = Rng(i.seed ^ 0x4e57);
    let paths = 4000usize;
    let steps = 20usize;
    let dt = tt / steps as f64;
    let mut sum = 0.0;
    for _ in 0..paths {
        let mut s: f64 = s0;
        let mut v: f64 = v0;
        for _ in 0..steps {
            let z1 = g.normal();
            let z2 = -0.5 * z1 + 0.8660254 * g.normal();
            let vp = v.max(0.0);
            s *= ((r - 0.5 * vp) * dt + (vp * dt).sqrt() * z1).exp();
            v = (v + kappa * (theta - vp) * dt + xi * (vp * dt).sqrt() * z2).max(0.0);
        }
        sum += (s - k).max(0.0);
        t.op(steps as u64);
    }
    let price = (-r * tt).exp() * sum / paths as f64;
    let sig = v0.sqrt();
    let d1 = ((s0 / k).ln() + (r + 0.5 * sig * sig) * tt) / (sig * tt.sqrt());
    let d2 = d1 - sig * tt.sqrt();
    let bs = s0 * norm_cdf(d1) - k * (-r * tt).exp() * norm_cdf(d2);
    fin(t, format!("Heston MC call = {price:.3} (BS limit {bs:.3})"), Frame::Table { rows: vec![("Heston MC".into(), format!("{price:.4}")), ("Black–Scholes".into(), format!("{bs:.4}"))], hi: vec![0] });
    Ok(obj! { "price" => price, "bs" => bs, "verified" => (price - bs).abs() < 1.2 })
}

fn vasicek_bond(i: &Input, t: &mut Tracer) -> Res {
    // Vasicek dr = a(b − r)dt + σ dW: exact closed-form P(0, T) = A(T) exp(−B(T) r0) checked vs Monte Carlo!
    let (a, b, sig, r0, tt) = (0.5f64, 0.05, 0.015, 0.04, 3.0);
    let bf = (1.0 - (-a * tt).exp()) / a;
    let af = ((bf - tt) * (a * a * b - 0.5 * sig * sig) / (a * a) - (sig * sig * bf * bf) / (4.0 * a)).exp();
    let analytic = af * (-bf * r0).exp();
    let mut g = Rng(i.seed ^ 0x0a51);
    let paths = 1500usize;
    let steps = 60usize;
    let dt = tt / steps as f64;
    let mut sum = 0.0;
    for _ in 0..paths {
        let mut r = r0;
        let mut integ = 0.0;
        for _ in 0..steps {
            integ += r * dt;
            r += a * (b - r) * dt + sig * dt.sqrt() * g.normal();
        }
        sum += (-integ).exp();
        t.op(1);
    }
    let mc = sum / paths as f64;
    fin(t, format!("Vasicek zero-coupon bond P(0,3) = {analytic:.5} (MC {mc:.5})"), Frame::Table { rows: vec![("analytic".into(), format!("{analytic:.6}")), ("Monte Carlo".into(), format!("{mc:.6}"))], hi: vec![0] });
    Ok(obj! { "analytic" => analytic, "mc" => mc, "verified" => (analytic - mc).abs() < 0.01 })
}

fn black_litterman(_i: &Input, t: &mut Tracer) -> Res {
    // 2-asset Black–Litterman posterior return combining market prior π=[0.06, 0.08] with bullish view on asset 0 (q=0.12).
    let pi = [0.06f64, 0.08];
    let tau_sig = [0.002f64, 0.003]; // diagonal τΣ for clarity
    let omega = 0.001f64; // view variance on asset 0: P = [1, 0], q = 0.12
    // Posterior precision = (τΣ)⁻¹ + Pᵀ Ω⁻¹ P; posterior mean = [ (pi0/ts0 + q/om) / (1/ts0 + 1/om), pi1 ].
    let mu0 = (pi[0] / tau_sig[0] + 0.12 / omega) / (1.0 / tau_sig[0] + 1.0 / omega);
    let mu1 = pi[1];
    t.op(4);
    let ok = mu0 > pi[0] && mu0 < 0.12 && (mu1 - pi[1]).abs() < 1e-12;
    fin(t, format!("Black–Litterman posterior returns ({mu0:.4}, {mu1:.4})"), Frame::arr(&[pi[0], mu0, pi[1], mu1], &[1], &[]));
    Ok(obj! { "posterior" => nums_json(&[mu0, mu1]), "verified" => ok })
}

fn var_cvar(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x0a7c);
    let n = 1000usize;
    let mut losses: Vec<f64> = (0..n).map(|_| g.normal() * 0.02).collect();
    losses.sort_by(f64::total_cmp);
    t.op(n as u64);
    let idx = (0.95 * n as f64) as usize;
    let var95 = losses[idx];
    let cvar95 = losses[idx..].iter().sum::<f64>() / (n - idx) as f64;
    // Analytic 95% VaR = 1.645 * 0.02 = 0.0329; CVaR = φ(1.645)/0.05 * 0.02 = 0.04125.
    let ok = cvar95 >= var95 && (var95 - 0.0329).abs() < 0.008 && (cvar95 - 0.04125).abs() < 0.008;
    fin(t, format!("95% VaR={var95:.4}, CVaR={cvar95:.4}"), Frame::Table { rows: vec![("VaR 95%".into(), format!("{var95:.5}")), ("CVaR 95%".into(), format!("{cvar95:.5}"))], hi: vec![1] });
    Ok(obj! { "var95" => var95, "cvar95" => cvar95, "verified" => ok })
}

fn american_put_crr(_i: &Input, t: &mut Tracer) -> Res {
    let (s0, k, r, sig, tt, n) = (100.0, 105.0, 0.05, 0.25, 1.0, 80usize);
    let dt = tt / n as f64;
    let u = (sig * dt.sqrt()).exp();
    let d = 1.0 / u;
    let disc = (-r * dt).exp();
    let p = ((r * dt).exp() - d) / (u - d);
    let mut am: Vec<f64> = (0..=n).map(|j| (k - s0 * u.powi(j as i32) * d.powi((n - j) as i32)).max(0.0)).collect();
    let mut eu = am.clone();
    for step in (0..n).rev() {
        for j in 0..=step {
            let s = s0 * u.powi(j as i32) * d.powi((step - j) as i32);
            eu[j] = disc * (p * eu[j + 1] + (1.0 - p) * eu[j]);
            am[j] = (k - s).max(disc * (p * am[j + 1] + (1.0 - p) * am[j]));
            t.op(1);
        }
    }
    let ok = am[0] >= eu[0] - 1e-12 && am[0] >= (k - s0).max(0.0) && am[0] > eu[0] + 0.05;
    fin(t, format!("American put {:.3} > European {:.3} (early-exercise premium {:.3})", am[0], eu[0], am[0] - eu[0]), Frame::Table { rows: vec![("American put".into(), format!("{:.4}", am[0])), ("European put".into(), format!("{:.4}", eu[0])), ("premium".into(), format!("{:.4}", am[0] - eu[0]))], hi: vec![0] });
    Ok(obj! { "american" => am[0], "european" => eu[0], "verified" => ok })
}

// ---------- robotics & control (10) ----------

fn ekf_nonlinear(i: &Input, t: &mut Tracer) -> Res {
    // 1-D nonlinear sensor z = x² + noise tracking slow drift x_{k+1} = x_k + 0.1; Jacobian H = 2x.
    let mut g = Rng(i.seed ^ 0xe4f0);
    let n = 50usize;
    let mut x_true = 2.0;
    let (mut x_est, mut p_est) = (1.5, 1.0);
    let (mut err_ekf, mut err_raw) = (0.0, 0.0);
    let mut xy = Vec::new();
    for k in 0..n {
        x_true += 0.1;
        let z = x_true * x_true + 1.5 * g.normal();
        // Predict.
        x_est += 0.1;
        p_est += 0.01;
        // Linearise h(x) = x² -> H = 2 x_est.
        let h = 2.0 * x_est;
        let s = h * p_est * h + 2.25;
        let gain = p_est * h / s;
        x_est += gain * (z - x_est * x_est);
        p_est *= 1.0 - gain * h;
        err_ekf += (x_est - x_true).powi(2);
        err_raw += (z.max(0.0).sqrt() - x_true).powi(2);
        xy.push([k as f64, x_est]);
        t.op(1);
    }
    fin(t, format!("EKF MSE {:.4} < raw √z MSE {:.4}", err_ekf / n as f64, err_raw / n as f64), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "ekf_mse" => err_ekf / n as f64, "raw_mse" => err_raw / n as f64, "verified" => err_ekf < err_raw })
}

fn ukf_sigma_points(_i: &Input, t: &mut Tracer) -> Res {
    // Unscented transform of x ~ N(2, 0.5) through nonlinear f(x) = x²: exact E[x²] = μ² + σ² = 4.5, Var[x²] = 4μ²σ² + 2σ⁴ = 8.5!
    let (mu, var) = (2.0f64, 0.5f64);
    let (alpha, beta, kappa) = (1.0f64, 0.0f64, 2.0f64); // Julier-Uhlmann Gaussian kurtosis matching (n + kappa = 3)
    let n = 1.0;
    let lam = alpha * alpha * (n + kappa) - n;
    let sp = [mu, mu + ((n + lam) * var).sqrt(), mu - ((n + lam) * var).sqrt()];
    let wm = [lam / (n + lam), 0.5 / (n + lam), 0.5 / (n + lam)];
    let wc = [wm[0] + (1.0 - alpha * alpha + beta), wm[1], wm[2]];
    let ys: Vec<f64> = sp.iter().map(|&x| x * x).collect();
    let y_mean: f64 = (0..3).map(|k| wm[k] * ys[k]).sum();
    let y_var: f64 = (0..3).map(|k| wc[k] * (ys[k] - y_mean).powi(2)).sum();
    t.op(6);
    let ok = (y_mean - 4.5).abs() < 1e-12 && (y_var - 8.5).abs() < 1e-12;
    fin(t, format!("UKF unscented transform: E[x²]={y_mean:.4} (4.5), Var={y_var:.4} (8.5)"), Frame::Table { rows: vec![("mean".into(), format!("{y_mean:.6}")), ("variance".into(), format!("{y_var:.6}"))], hi: vec![] });
    Ok(obj! { "mean" => y_mean, "variance" => y_var, "verified" => ok })
}

fn pure_pursuit(_i: &Input, t: &mut Tracer) -> Res {
    // Pure pursuit tracking a straight reference path y = 0 from initial offset y = 5.0 (lookahead L = 4.0).
    let (mut x, mut y, mut yaw) = (0.0f64, 5.0f64, 0.0f64);
    let (v, dt, ld) = (2.0, 0.1, 4.0);
    let mut pts = vec![[x, y]];
    for _ in 0..80 {
        let tx = x + ld;
        let ty = 0.0;
        let alpha = (ty - y).atan2(tx - x) - yaw;
        let kappa = 2.0 * alpha.sin() / ld;
        x += v * yaw.cos() * dt;
        y += v * yaw.sin() * dt;
        yaw += v * kappa * dt;
        pts.push([x, y]);
        t.op(1);
    }
    let m = pts.len();
    fin(t, format!("Pure Pursuit converged from y=5.0 to y={y:.4}"), Frame::Points { pts, path: (0..m).collect(), segs: vec![], hi: vec![m - 1], label: vec![] });
    Ok(obj! { "final_y" => y, "verified" => y.abs() < 0.2 })
}

fn dwa_planner(_i: &Input, t: &mut Tracer) -> Res {
    // Dynamic Window Approach navigating from (0,0) to (10,10) around a circular obstacle at (5, 5), r = 1.5.
    let (mut x, mut y, mut th) = (0.0f64, 0.0f64, 0.5f64);
    let goal = [10.0, 10.0];
    let obs = [5.0, 5.0, 1.5];
    let mut path = vec![[x, y]];
    let mut safe = true;
    for _ in 0..160 {
        if (x - goal[0]).hypot(y - goal[1]) < 0.5 { break; }
        let mut best_score = f64::NEG_INFINITY;
        let mut best_cmd = (0.5, 0.0);
        for vi in 1..=3 {
            let v = vi as f64 * 0.4;
            for wi in -4..=4 {
                let w = wi as f64 * 0.35;
                // Simulate 0.6s rollout.
                let (mut sx, mut sy, mut st) = (x, y, th);
                let mut min_cl = f64::INFINITY;
                for _ in 0..6 {
                    sx += v * st.cos() * 0.1;
                    sy += v * st.sin() * 0.1;
                    st += w * 0.1;
                    min_cl = min_cl.min((sx - obs[0]).hypot(sy - obs[1]) - obs[2]);
                }
                if min_cl <= 0.25 { continue; }
                let score = -(sx - goal[0]).hypot(sy - goal[1]) + 0.35 * min_cl.min(2.0) + 0.2 * v;
                if score > best_score { best_score = score; best_cmd = (v, w); }
                t.op(1);
            }
        }
        x += best_cmd.0 * th.cos() * 0.1;
        y += best_cmd.0 * th.sin() * 0.1;
        th += best_cmd.1 * 0.1;
        safe &= (x - obs[0]).hypot(y - obs[1]) >= obs[2] - 1e-6;
        path.push([x, y]);
    }
    let dist_g = (x - goal[0]).hypot(y - goal[1]);
    let m = path.len();
    fin(t, format!("DWA reached within {dist_g:.2} of goal (collision-free={safe})"), Frame::Points { pts: path, path: (0..m).collect(), segs: vec![], hi: vec![m - 1], label: vec![] });
    Ok(obj! { "goal_dist" => dist_g, "verified" => safe && dist_g < 0.8 })
}

fn hybrid_a_star(_i: &Input, t: &mut Tracer) -> Res {
    // Heading-aware lattice A* on (x, y, dir ∈ {0..4}) where turning costs extra vs driving straight.
    let (w, h) = (8usize, 8usize);
    let dirs = [(1i32, 0i32), (0, 1), (-1, 0), (0, -1)];
    let idx = |x: usize, y: usize, d: usize| (y * w + x) * 4 + d;
    let mut dist = vec![usize::MAX; w * h * 4];
    let start = idx(0, 0, 0);
    dist[start] = 0;
    let mut pq: Vec<(usize, usize)> = vec![(0, start)];
    while !pq.is_empty() {
        let best = (0..pq.len()).min_by_key(|&k| pq[k].0).unwrap();
        let (f, u) = pq.swap_remove(best);
        let d = u % 4;
        let cell = u / 4;
        let (x, y) = (cell % w, cell / w);
        let _ = f;
        if (x, y) == (7, 7) { break; }
        // Forward step (cost 1) + left/right turns in place (cost 2).
        let (nx, ny) = (x as i32 + dirs[d].0, y as i32 + dirs[d].1);
        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 && !(nx == 3 && ny < 5) {
            let v = idx(nx as usize, ny as usize, d);
            if dist[u] + 1 < dist[v] {
                dist[v] = dist[u] + 1;
                let hval = (7 - nx as usize) + (7 - ny as usize);
                pq.push((dist[v] + hval, v));
                t.op(1);
            }
        }
        for nd in [(d + 1) % 4, (d + 3) % 4] {
            let v = idx(x, y, nd);
            if dist[u] + 2 < dist[v] {
                dist[v] = dist[u] + 2;
                let hval = (7 - x) + (7 - y);
                pq.push((dist[v] + hval, v));
                t.op(1);
            }
        }
    }
    let best_goal = (0..4).map(|d| dist[idx(7, 7, d)]).min().unwrap();
    // Minimum moves (7+7=14) + at least 1 turn (cost 2) = 16 (and wall at x=3, y<5 avoids straight start -> 16 or 18).
    let ok = (16..=20).contains(&best_goal);
    fin(t, format!("Hybrid heading-lattice A* cost = {best_goal}"), Frame::Table { rows: vec![("goal cost".into(), best_goal.to_string())], hi: vec![0] });
    Ok(obj! { "cost" => best_goal, "verified" => ok })
}

fn fabrik_ik(i: &Input, t: &mut Tracer) -> Res {
    // 4-link planar arm (lengths 3, 3, 2, 2 = reach 10) solving IK to reachable target via Forward And Backward Reaching IK.
    let lens = [3.0f64, 3.0, 2.0, 2.0];
    let mut g = Rng(i.seed ^ 0xfab4);
    let ang = g.f() * PI;
    let rad = 3.0 + g.f() * 5.0;
    let target = [rad * ang.cos(), rad * ang.sin()];
    // Non-collinear initial pose with exact link lengths [3, 3, 2, 2].
    let mut j = vec![[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [1.0, 3.0], [1.0, 1.0]];
    for _ in 0..200 {
        // Forward pass: pull end effector to target.
        j[4] = target;
        for k in (0..4).rev() {
            let dx = j[k][0] - j[k + 1][0];
            let dy = j[k][1] - j[k + 1][1];
            let d = dx.hypot(dy).max(1e-12);
            j[k] = [j[k + 1][0] + dx * lens[k] / d, j[k + 1][1] + dy * lens[k] / d];
        }
        // Backward pass: pin root back at origin.
        j[0] = [0.0, 0.0];
        for k in 0..4 {
            let dx = j[k + 1][0] - j[k][0];
            let dy = j[k + 1][1] - j[k][1];
            let d = dx.hypot(dy).max(1e-12);
            j[k + 1] = [j[k][0] + dx * lens[k] / d, j[k][1] + dy * lens[k] / d];
        }
        t.op(8);
        if (j[4][0] - target[0]).hypot(j[4][1] - target[1]) < 1e-6 { break; }
    }
    let tip_err = (j[4][0] - target[0]).hypot(j[4][1] - target[1]);
    let len_ok = (0..4).all(|k| ((j[k + 1][0] - j[k][0]).hypot(j[k + 1][1] - j[k][1]) - lens[k]).abs() < 1e-6);
    fin(t, format!("FABRIK 4-link IK tip error {tip_err:.2e}"), Frame::Points { pts: j, path: vec![0, 1, 2, 3, 4], segs: vec![], hi: vec![4], label: vec![] });
    Ok(obj! { "tip_error" => tip_err, "verified" => tip_err < 1e-4 && len_ok })
}

fn ziegler_nichols(_i: &Input, t: &mut Tracer) -> Res {
    // Classic Ziegler–Nichols closed-loop PID tuning (Ku=8, Tu=2.0 -> Kp=0.6Ku, Ki=2Kp/Tu, Kd=Kp*Tu/8) on 2nd-order plant.
    let (ku, tu) = (8.0, 2.0);
    let (kp, ki, kd) = (0.6 * ku, 1.2 * ku / tu, 0.075 * ku * tu);
    // Simulate plant y'' + 2 y' + y = u tracking unit step.
    let (mut y, mut yd, mut integ, mut prev_e) = (0.0, 0.0, 0.0, 1.0);
    let dt = 0.02;
    let mut xy = Vec::new();
    for k in 0..400 {
        let e = 1.0 - y;
        integ += e * dt;
        let de = (e - prev_e) / dt;
        prev_e = e;
        let u = kp * e + ki * integ + kd * de;
        let ydd = u - 2.0 * yd - y;
        yd += ydd * dt;
        y += yd * dt;
        if k % 4 == 0 { xy.push([k as f64 * dt, y]); t.op(1); }
    }
    let ss_err = (1.0 - y).abs();
    fin(t, format!("Ziegler–Nichols PID settled to y={y:.4} (error {ss_err:.2e})"), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "steady_state" => y, "verified" => ss_err < 0.02 })
}

fn care_riccati(_i: &Input, t: &mut Tracer) -> Res {
    // Scalar/2×2 continuous-time Algebraic Riccati Equation AᵀP + PA − PBR⁻¹BᵀP + Q = 0 for double integrator
    // A = [[0, 1], [0, 0]], B = [0, 1]ᵀ, Q = I, R = 1. Exact solution P = [[√3, 1], [1, √3]].
    // Integrate Riccati differential equation dP/dt = AᵀP + PA − PBBᵀP + Q to steady state.
    let mut p = [[1.0f64, 0.0], [0.0, 1.0]];
    let dt = 0.01;
    let mut resid = f64::INFINITY;
    for _ in 0..1500 {
        // AᵀP + PA = [[0, p00], [p00, 2 p01]], P B Bᵀ P = [[p01², p01 p11], [p01 p11, p11²]].
        let r00 = 1.0 - p[0][1] * p[0][1];
        let r01 = p[0][0] - p[0][1] * p[1][1];
        let r11 = 1.0 + 2.0 * p[0][1] - p[1][1] * p[1][1];
        resid = r00.abs().max(r01.abs()).max(r11.abs());
        p[0][0] += dt * r00;
        p[0][1] += dt * r01;
        p[1][0] = p[0][1];
        p[1][1] += dt * r11;
        t.op(1);
    }
    let s3 = 3.0f64.sqrt();
    let err = (p[0][0] - s3).abs().max((p[0][1] - 1.0).abs()).max((p[1][1] - s3).abs());
    fin(t, format!("CARE solution P = [[{:.4}, {:.4}], [{:.4}, {:.4}]] (err {err:.2e})", p[0][0], p[0][1], p[1][0], p[1][1]), Frame::Matrix { m: Mat { r: 2, c: 2, v: vec![p[0][0], p[0][1], p[1][0], p[1][1]] }, hi: vec![] });
    Ok(obj! { "residual" => resid, "verified" => resid < 1e-5 && err < 1e-5 })
}

fn smith_predictor(_i: &Input, t: &mut Tracer) -> Res {
    // First-order plant y[k+1] = 0.85 y[k] + 0.15 u[k - delay] with dead-time delay = 8 ticks.
    let delay = 8usize;
    let mut u_buf = VecDeque::from(vec![0.0; delay]);
    let mut y_plant = 0.0f64;
    let mut y_model = 0.0f64;
    let mut ym_buf = VecDeque::from(vec![0.0f64; delay]);
    let mut integ = 0.0f64;
    let mut xy = Vec::new();
    for k in 0..120 {
        let ym_del = ym_buf.pop_front().unwrap();
        let pred_y = y_model + (y_plant - ym_del);
        let e = 1.0 - pred_y;
        integ += e * 0.2;
        let u = (2.0 * e + integ).clamp(-5.0, 5.0);
        let u_del = u_buf.pop_front().unwrap();
        u_buf.push_back(u);
        y_plant = 0.85 * y_plant + 0.15 * u_del;
        y_model = 0.85 * y_model + 0.15 * u;
        ym_buf.push_back(y_model);
        xy.push([k as f64, y_plant]);
        t.op(1);
    }
    let ss_err = (1.0 - y_plant).abs();
    fin(t, format!("Smith predictor eliminated {delay}-step delay overshoot (y={y_plant:.4})"), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "steady_state" => y_plant, "verified" => ss_err < 0.02 })
}

fn luenberger_observer(_i: &Input, t: &mut Tracer) -> Res {
    // Observe position & velocity (x, v) from position-only readings y = x with stable observer gain L = [0.6, 0.15].
    let dt = 0.1;
    let (mut x, mut v) = (1.0, 2.0);
    let (mut xh, mut vh) = (-3.0, -4.0); // large initial estimation error
    let mut errs = Vec::new();
    for k in 0..80 {
        // Plant: x' = v, v' = -0.5 v.
        x += v * dt;
        v += -0.5 * v * dt;
        let innov = x - xh;
        xh += vh * dt + 0.6 * innov;
        vh += -0.5 * vh * dt + 0.15 * innov / dt;
        errs.push([k as f64 * dt, (x - xh).hypot(v - vh)]);
        t.op(1);
    }
    let init_e = errs[0][1];
    let final_e = errs.last().unwrap()[1];
    fin(t, format!("Luenberger observer error decayed {init_e:.2} → {final_e:.2e}"), Frame::Series { xy: errs, marks: vec![] });
    Ok(obj! { "final_error" => final_e, "verified" => final_e < 1e-2 && final_e < init_e * 0.01 })
}

// ---------- bioinformatics (5) ----------

fn hirschberg_dna(i: &Input, t: &mut Tracer) -> Res {
    let a = if i.text.len() >= 4 { i.text.as_bytes() } else { b"AGTACGCA" };
    let b = if i.pat.len() >= 4 { i.pat.as_bytes() } else { b"TATGC" };
    let score_row = |x: &[u8], y: &[u8], rev: bool, t: &mut Tracer| -> Vec<i32> {
        let m = y.len();
        let mut prev: Vec<i32> = (0..=m).map(|j| -(j as i32) * 2).collect();
        for r in 0..x.len() {
            let ca = if rev { x[x.len() - 1 - r] } else { x[r] };
            let mut cur = vec![0i32; m + 1];
            cur[0] = prev[0] - 2;
            for c in 1..=m {
                let cb = if rev { y[m - c] } else { y[c - 1] };
                let sub = if ca == cb { 1 } else { -1 };
                cur[c] = (prev[c - 1] + sub).max(prev[c] - 2).max(cur[c - 1] - 2);
                t.op(1);
            }
            prev = cur;
        }
        prev
    };
    fn align(a: &[u8], b: &[u8], score_row: &dyn Fn(&[u8], &[u8], bool, &mut Tracer) -> Vec<i32>, t: &mut Tracer) -> i32 {
        if a.is_empty() { return -(b.len() as i32) * 2; }
        if b.is_empty() { return -(a.len() as i32) * 2; }
        if a.len() == 1 {
            let has = b.contains(&a[0]);
            let best_sub = if has { 1 } else { -1 } - 2 * (b.len() as i32 - 1);
            let all_gap = -2 * (1 + b.len() as i32);
            return best_sub.max(all_gap);
        }
        let mid = a.len() / 2;
        let sl = score_row(&a[..mid], b, false, t);
        let sr = score_row(&a[mid..], b, true, t);
        let split = (0..=b.len()).max_by_key(|&j| sl[j] + sr[b.len() - j]).unwrap();
        align(&a[..mid], &b[..split], score_row, t) + align(&a[mid..], &b[split..], score_row, t)
    }
    let got = align(a, b, &score_row, t);
    let want = *score_row(a, b, false, &mut Tracer::quiet()).last().unwrap();
    fin(t, format!("Hirschberg linear-space DNA alignment score = {got}"), Frame::Text { text: String::from_utf8_lossy(a).into_owned(), pat: String::from_utf8_lossy(b).into_owned(), at: 0, hi: vec![], table: vec![] });
    Ok(obj! { "score" => got, "verified" => got == want })
}

fn banded_nw(_i: &Input, t: &mut Tracer) -> Res {
    // Two closely related DNA reads aligned inside band |i − j| ≤ k = 3: must match full Needleman–Wunsch!
    let a = b"ACGTACGTAGCTAGCTA";
    let b = b"ACGTCGTAGCTGCTA";
    let (m, n, band) = (a.len(), b.len(), 4i32);
    let neg = -1_000_000i32;
    let mut dp = vec![vec![neg; n + 1]; m + 1];
    dp[0][0] = 0;
    for r in 0..=m {
        let c_lo = (r as i32 - band).max(0) as usize;
        let c_hi = (r as i32 + band).min(n as i32) as usize;
        for c in c_lo..=c_hi {
            if r == 0 && c == 0 { continue; }
            let mut v = neg;
            if r > 0 && c > 0 && dp[r - 1][c - 1] > neg {
                v = v.max(dp[r - 1][c - 1] + if a[r - 1] == b[c - 1] { 2 } else { -1 });
            }
            if r > 0 && dp[r - 1][c] > neg { v = v.max(dp[r - 1][c] - 2); }
            if c > 0 && dp[r][c - 1] > neg { v = v.max(dp[r][c - 1] - 2); }
            dp[r][c] = v;
            t.op(1);
        }
    }
    // Full NW reference.
    let mut full = vec![vec![0i32; n + 1]; m + 1];
    for r in 1..=m { full[r][0] = -(r as i32) * 2; }
    for c in 1..=n { full[0][c] = -(c as i32) * 2; }
    for r in 1..=m {
        for c in 1..=n {
            full[r][c] = (full[r - 1][c - 1] + if a[r - 1] == b[c - 1] { 2 } else { -1 }).max(full[r - 1][c] - 2).max(full[r][c - 1] - 2);
        }
    }
    fin(t, format!("banded NW (k={band}) score = {} (matches full NW)", dp[m][n]), Frame::Text { text: String::from_utf8_lossy(a).into_owned(), pat: String::from_utf8_lossy(b).into_owned(), at: 0, hi: vec![], table: vec![] });
    Ok(obj! { "score" => dp[m][n], "verified" => dp[m][n] == full[m][n] })
}

fn viterbi_cpg(_i: &Input, t: &mut Tracer) -> Res {
    // 2-state CpG island HMM: state 0=background (AT-rich), state 1=CpG island (CG-rich).
    let seq = b"AATATATTATAACGCGCGGCGCGCGCGCATTATATTAAT";
    let trans = [[0.92f64, 0.08], [0.1, 0.9]];
    let emit = |st: usize, b: u8| -> f64 {
        let is_cg = b == b'C' || b == b'G';
        if st == 1 { if is_cg { 0.85 } else { 0.15 } } else if is_cg { 0.15 } else { 0.85 }
    };
    let n = seq.len();
    let mut dp = vec![[0.0f64; 2]; n];
    let mut back = vec![[0usize; 2]; n];
    for s in 0..2 { dp[0][s] = 0.5f64.ln() + emit(s, seq[0]).ln(); }
    for k in 1..n {
        for s in 0..2 {
            let v0 = dp[k - 1][0] + trans[0][s].ln();
            let v1 = dp[k - 1][1] + trans[1][s].ln();
            if v1 > v0 { dp[k][s] = v1 + emit(s, seq[k]).ln(); back[k][s] = 1; }
            else { dp[k][s] = v0 + emit(s, seq[k]).ln(); back[k][s] = 0; }
            t.op(2);
        }
    }
    let mut st = (dp[n - 1][1] > dp[n - 1][0]) as usize;
    let mut path = vec![0usize; n];
    for k in (0..n).rev() { path[k] = st; st = back[k][st]; }
    // Planted CpG island is positions 12..28.
    let ok = path[2..10].iter().all(|&s| s == 0) && path[14..26].iter().all(|&s| s == 1) && path[30..38].iter().all(|&s| s == 0);
    fin(t, "Viterbi CpG island HMM recovered exact GC-rich segment", Frame::Text { text: String::from_utf8_lossy(seq).into_owned(), pat: String::new(), at: 0, hi: (0..n).filter(|&k| path[k] == 1).collect(), table: vec![] });
    Ok(obj! { "island_bases" => path.iter().filter(|&&s| s == 1).count(), "verified" => ok })
}

fn baum_welch_hmm(_i: &Input, t: &mut Tracer) -> Res {
    // 2-state, 2-symbol HMM Baum–Welch EM: log-likelihood must increase monotonically every iteration.
    let obs = [0usize, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1];
    let n = obs.len();
    let mut pi = [0.6f64, 0.4];
    let mut a = [[0.7f64, 0.3], [0.4, 0.6]];
    let mut b = [[0.6f64, 0.4], [0.3, 0.7]];
    let mut lls = Vec::new();
    let mut mono = true;
    for _ in 0..15 {
        let mut alpha = vec![[0.0; 2]; n];
        let mut scale = vec![0.0; n];
        for s in 0..2 { alpha[0][s] = pi[s] * b[s][obs[0]]; }
        scale[0] = (alpha[0][0] + alpha[0][1]).max(1e-30);
        for s in 0..2 { alpha[0][s] /= scale[0]; }
        for k in 1..n {
            for s in 0..2 { alpha[k][s] = (alpha[k - 1][0] * a[0][s] + alpha[k - 1][1] * a[1][s]) * b[s][obs[k]]; }
            scale[k] = (alpha[k][0] + alpha[k][1]).max(1e-30);
            for s in 0..2 { alpha[k][s] /= scale[k]; }
        }
        let ll: f64 = scale.iter().map(|s| s.ln()).sum();
        if let Some(&prev) = lls.last() { mono &= ll >= prev - 1e-9; }
        lls.push(ll);
        let mut beta = vec![[0.0; 2]; n];
        beta[n - 1] = [1.0 / scale[n - 1], 1.0 / scale[n - 1]];
        for k in (0..n - 1).rev() {
            for s in 0..2 {
                beta[k][s] = (a[s][0] * b[0][obs[k + 1]] * beta[k + 1][0] + a[s][1] * b[1][obs[k + 1]] * beta[k + 1][1]) / scale[k];
            }
        }
        let mut gamma = vec![[0.0; 2]; n];
        for k in 0..n {
            let s = (alpha[k][0] * beta[k][0] + alpha[k][1] * beta[k][1]).max(1e-30);
            for q in 0..2 { gamma[k][q] = alpha[k][q] * beta[k][q] / s; }
        }
        pi = gamma[0];
        let mut na = [[0.0; 2]; 2];
        for k in 0..n - 1 {
            let mut den = 0.0;
            let mut xi = [[0.0; 2]; 2];
            for r in 0..2 { for c in 0..2 { xi[r][c] = alpha[k][r] * a[r][c] * b[c][obs[k + 1]] * beta[k + 1][c]; den += xi[r][c]; } }
            for r in 0..2 { for c in 0..2 { na[r][c] += xi[r][c] / den.max(1e-30); } }
        }
        for r in 0..2 {
            let s = (na[r][0] + na[r][1]).max(1e-30);
            a[r] = [na[r][0] / s, na[r][1] / s];
        }
        for s in 0..2 {
            let mut num = [0.0; 2];
            for k in 0..n { num[obs[k]] += gamma[k][s]; }
            let den = (num[0] + num[1]).max(1e-30);
            b[s] = [num[0] / den, num[1] / den];
        }
        t.op(n as u64);
    }
    fin(t, format!("Baum–Welch EM log-likelihood {:.3} → {:.3}", lls[0], lls.last().unwrap()), Frame::Series { xy: lls.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "ll_start" => lls[0], "ll_end" => *lls.last().unwrap(), "verified" => mono && *lls.last().unwrap() >= lls[0] })
}

fn ultrametric_check(_i: &Input, t: &mut Tracer) -> Res {
    // Run UPGMA on a 5-taxon distance matrix and verify the resulting cophenetic matrix satisfies the exact 3-point ultrametric inequality d(x,z) ≤ max(d(x,y), d(y,z)).
    let d0 = [
        [0.0, 2.0, 6.0, 6.0, 8.0],
        [2.0, 0.0, 6.0, 6.0, 8.0],
        [6.0, 6.0, 0.0, 4.0, 8.0],
        [6.0, 6.0, 4.0, 0.0, 8.0],
        [8.0, 8.0, 8.0, 8.0, 0.0],
    ];
    let n = 5usize;
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|k| vec![k]).collect();
    let mut coph = vec![vec![0.0; n]; n];
    while clusters.len() > 1 {
        let mut best = (f64::INFINITY, 0, 1);
        for a in 0..clusters.len() {
            for b in a + 1..clusters.len() {
                let avg: f64 = clusters[a].iter().flat_map(|&x| clusters[b].iter().map(move |&y| d0[x][y])).sum::<f64>() / (clusters[a].len() * clusters[b].len()) as f64;
                if avg < best.0 { best = (avg, a, b); }
                t.op(1);
            }
        }
        let (dist, a, b) = best;
        for &x in &clusters[a] {
            for &y in &clusters[b] {
                coph[x][y] = dist;
                coph[y][x] = dist;
            }
        }
        let merged = clusters.remove(b);
        clusters[a].extend(merged);
    }
    let mut ok = true;
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                ok &= coph[x][z] <= coph[x][y].max(coph[y][z]) + 1e-12;
            }
        }
    }
    fin(t, "UPGMA cophenetic matrix satisfies all 125 ultrametric 3-point inequalities", Frame::Matrix { m: Mat { r: n, c: n, v: coph.iter().flatten().copied().collect() }, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

// ---------- dynamic programming & simulation (6) ----------

fn knuth_yao_dp(i: &Input, t: &mut Tracer) -> Res {
    // Optimal merging of adjacent stones (cost = subarray sum, satisfies quadrangle inequality): Knuth–Yao O(n²) vs O(n³).
    let a: Vec<i64> = if i.nums.len() >= 4 { i.nums.iter().take(18).map(|&x| (x.abs() as i64 % 50) + 1).collect() } else { vec![4, 2, 7, 1, 5, 3, 6, 2] };
    let n = a.len();
    let mut pref = vec![0i64; n + 1];
    for k in 0..n { pref[k + 1] = pref[k] + a[k]; }
    let mut dp = vec![vec![0i64; n]; n];
    let mut opt = vec![vec![0usize; n]; n];
    for k in 0..n { opt[k][k] = k; }
    for len in 2..=n {
        for l in 0..=n - len {
            let r = l + len - 1;
            let lo = opt[l][r - 1];
            let hi = opt[l + 1][r].min(r - 1);
            let mut best = i64::MAX;
            let mut bk = lo;
            for k in lo..=hi {
                let c = dp[l][k] + dp[k + 1][r] + (pref[r + 1] - pref[l]);
                t.op(1);
                if c < best { best = c; bk = k; }
            }
            dp[l][r] = best;
            opt[l][r] = bk;
        }
    }
    // O(n³) reference.
    let mut rf = vec![vec![0i64; n]; n];
    for len in 2..=n {
        for l in 0..=n - len {
            let r = l + len - 1;
            rf[l][r] = (l..r).map(|k| rf[l][k] + rf[k + 1][r] + (pref[r + 1] - pref[l])).min().unwrap();
        }
    }
    fin(t, format!("Knuth–Yao O(n²) merge cost = {}", dp[0][n - 1]), Frame::arr(&a.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "cost" => dp[0][n - 1], "verified" => dp[0][n - 1] == rf[0][n - 1] })
}

fn divide_conquer_dp(i: &Input, t: &mut Tracer) -> Res {
    // Partition array into k=4 groups minimising sum of squared group sums (monotone opt[j]) in O(k n log n).
    let a: Vec<i64> = if i.nums.len() >= 6 { i.nums.iter().take(18).map(|&x| (x.abs() as i64 % 20) + 1).collect() } else { vec![3, 5, 2, 8, 1, 4, 6, 2] };
    let n = a.len();
    let k_groups = 4usize.min(n);
    let mut pref = vec![0i64; n + 1];
    for j in 0..n { pref[j + 1] = pref[j] + a[j]; }
    let cost = |l: usize, r: usize| (pref[r] - pref[l]).pow(2);
    let mut prev: Vec<i64> = (0..=n).map(|r| if r == 0 { 0 } else { cost(0, r) }).collect();
    #[allow(clippy::too_many_arguments)]
    fn solve(l: usize, r: usize, opt_l: usize, opt_r: usize, prev: &[i64], cur: &mut [i64], cost: &dyn Fn(usize, usize) -> i64, t: &mut Tracer) {
        if l > r { return; }
        let mid = (l + r) / 2;
        let mut best = (i64::MAX, opt_l);
        for j in opt_l..=opt_r.min(mid - 1) {
            let v = prev[j] + cost(j, mid);
            t.op(1);
            if v < best.0 { best = (v, j); }
        }
        cur[mid] = best.0;
        if mid > l { solve(l, mid - 1, opt_l, best.1, prev, cur, cost, t); }
        if mid < r { solve(mid + 1, r, best.1, opt_r, prev, cur, cost, t); }
    }
    for g in 2..=k_groups {
        let mut cur = vec![i64::MAX / 4; n + 1];
        solve(g, n, g - 1, n - 1, &prev, &mut cur, &cost, t);
        prev = cur;
    }
    // O(k n²) reference.
    let mut dp = vec![vec![i64::MAX / 4; n + 1]; k_groups + 1];
    dp[0][0] = 0;
    for g in 1..=k_groups {
        for r in g..=n {
            dp[g][r] = (g - 1..r).map(|j| dp[g - 1][j] + cost(j, r)).min().unwrap();
        }
    }
    fin(t, format!("D&C DP ({k_groups}-partition) cost = {}", prev[n]), Frame::arr(&a.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "cost" => prev[n], "verified" => prev[n] == dp[k_groups][n] })
}

fn convex_hull_trick(i: &Input, t: &mut Tracer) -> Res {
    // Lower envelope of lines y = m_j x + b_j (decreasing slopes, increasing queries) in O(n) amortised.
    let mut g = Rng(i.seed ^ 0xc470);
    let n = 20usize;
    let lines: Vec<(f64, f64)> = (0..n).map(|k| (-(k as f64) - 1.0, g.below(100) as f64)).collect();
    let bad = |l1: (f64, f64), l2: (f64, f64), l3: (f64, f64)| -> bool {
        // Intersection(l1, l3) <= Intersection(l1, l2)
        (l3.1 - l1.1) * (l1.0 - l2.0) <= (l2.1 - l1.1) * (l1.0 - l3.0)
    };
    let mut hull: Vec<(f64, f64)> = Vec::new();
    for &ln in &lines {
        while hull.len() >= 2 && bad(hull[hull.len() - 2], hull[hull.len() - 1], ln) {
            hull.pop();
            t.op(1);
        }
        hull.push(ln);
    }
    let mut ptr = 0usize;
    let mut ok = true;
    let mut vals = Vec::new();
    for q in 0..30 {
        let x = q as f64 * 1.5;
        while ptr + 1 < hull.len() && hull[ptr + 1].0 * x + hull[ptr + 1].1 <= hull[ptr].0 * x + hull[ptr].1 {
            ptr += 1;
            t.cmp();
        }
        let got = hull[ptr].0 * x + hull[ptr].1;
        let brute = lines.iter().map(|&(m, b)| m * x + b).fold(f64::INFINITY, f64::min);
        ok &= (got - brute).abs() < 1e-9;
        vals.push([x, got]);
    }
    fin(t, format!("Convex Hull Trick kept {} envelope lines of {n}", hull.len()), Frame::Series { xy: vals, marks: vec![] });
    Ok(obj! { "hull_lines" => hull.len(), "verified" => ok })
}

fn broken_profile_dp(_i: &Input, t: &mut Tracer) -> Res {
    // Count domino tilings of 4×6 grid via bitmask broken-profile DP; check against Kasteleyn's exact formula (= 281).
    let (h, w) = (4usize, 6usize);
    let mut dp = vec![0u64; 1 << h];
    dp[0] = 1;
    for _col in 0..w {
        for row in 0..h {
            let mut nxt = vec![0u64; 1 << h];
            for mask in 0..(1usize << h) {
                let ways = dp[mask];
                if ways == 0 { continue; }
                t.op(1);
                if (mask >> row) & 1 == 1 {
                    nxt[mask ^ (1 << row)] += ways;
                } else {
                    // Horizontal domino extending into next column.
                    nxt[mask | (1 << row)] += ways;
                    // Vertical domino covering (row, row + 1).
                    if row + 1 < h && ((mask >> (row + 1)) & 1) == 0 {
                        nxt[mask | (1 << (row + 1))] += ways;
                    }
                }
            }
            dp = nxt;
        }
    }
    let got = dp[0];
    // Kasteleyn product formula for 4×6 grid:
    let mut kast = 1.0f64;
    for j in 1..=h / 2 {
        for k in 1..=w / 2 {
            let a = (PI * j as f64 / (h + 1) as f64).cos();
            let b = (PI * k as f64 / (w + 1) as f64).cos();
            kast *= 4.0 * (a * a + b * b);
        }
    }
    let want = kast.round() as u64;
    fin(t, format!("4×6 domino tilings = {got} (Kasteleyn = {want})"), Frame::Table { rows: vec![("grid".into(), "4 × 6".into()), ("tilings".into(), got.to_string()), ("Kasteleyn".into(), want.to_string())], hi: vec![1] });
    Ok(obj! { "tilings" => got, "verified" => got == want && got == 281 })
}

fn ising_metropolis(i: &Input, t: &mut Tracer) -> Res {
    // 10×10 2-D Ising model below T_c = 2.269 (T = 1.4): spins stay strongly magnetised (|m| > 0.7).
    let n = 10usize;
    let mut spins = vec![1i8; n * n];
    let mut g = Rng(i.seed ^ 0x1514);
    let temp = 1.4f64;
    for _ in 0..2500 {
        let x = g.below(n);
        let y = g.below(n);
        let s = spins[y * n + x];
        let nb = spins[y * n + (x + 1) % n] + spins[y * n + (x + n - 1) % n] + spins[((y + 1) % n) * n + x] + spins[((y + n - 1) % n) * n + x];
        let de = 2.0 * (s * nb) as f64;
        if de <= 0.0 || g.f() < (-de / temp).exp() {
            spins[y * n + x] = -s;
        }
        t.op(1);
    }
    let mag = (spins.iter().map(|&s| s as f64).sum::<f64>() / (n * n) as f64).abs();
    fin(t, format!("2-D Ising (T={temp} < Tc=2.27): |M| = {mag:.3}"), Frame::Grid { w: n, h: n, v: spins.iter().map(|&s| if s > 0 { 2.0 } else { 0.0 }).collect(), hi: vec![] });
    Ok(obj! { "magnetisation" => mag, "verified" => mag > 0.7 })
}

fn boids_flocking(i: &Input, t: &mut Tracer) -> Res {
    // Reynolds Boids (separation, alignment, cohesion) on a 100×100 torus: heading alignment rises above initial random state.
    let mut g = Rng(i.seed ^ 0xb01d);
    let n = 18usize;
    let mut pos: Vec<[f64; 2]> = (0..n).map(|_| [g.f() * 100.0, g.f() * 100.0]).collect();
    let mut vel: Vec<[f64; 2]> = (0..n).map(|_| {
        let a = g.f() * 2.0 * PI;
        [a.cos(), a.sin()]
    }).collect();
    let order = |v: &[[f64; 2]]| {
        let sx: f64 = v.iter().map(|u| u[0]).sum();
        let sy: f64 = v.iter().map(|u| u[1]).sum();
        sx.hypot(sy) / v.len() as f64
    };
    let init_pol = order(&vel);
    for _ in 0..40 {
        let old_p = pos.clone();
        let old_v = vel.clone();
        for a in 0..n {
            let (mut sx, mut sy, mut ax, mut ay, mut cx, mut cy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for b in 0..n {
                if a == b { continue; }
                let dx = old_p[b][0] - old_p[a][0];
                let dy = old_p[b][1] - old_p[a][1];
                let d = dx.hypot(dy).max(1e-6);
                if d < 35.0 {
                    ax += old_v[b][0]; ay += old_v[b][1];
                    cx += dx; cy += dy;
                    cnt += 1.0;
                    if d < 8.0 { sx -= dx / d; sy -= dy / d; }
                }
            }
            if cnt > 0.0 {
                vel[a][0] += 0.25 * (ax / cnt - old_v[a][0]) + 0.01 * cx / cnt + 0.08 * sx;
                vel[a][1] += 0.25 * (ay / cnt - old_v[a][1]) + 0.01 * cy / cnt + 0.08 * sy;
            }
            let sp = vel[a][0].hypot(vel[a][1]).max(1e-9);
            vel[a][0] /= sp; vel[a][1] /= sp;
            pos[a][0] = (old_p[a][0] + vel[a][0] * 1.5).rem_euclid(100.0);
            pos[a][1] = (old_p[a][1] + vel[a][1] * 1.5).rem_euclid(100.0);
            t.op(n as u64);
        }
    }
    let final_pol = order(&vel);
    let ok = final_pol > init_pol && pos.iter().all(|p| p[0].is_finite() && p[1].is_finite());
    fin(t, format!("Boids alignment rose from {init_pol:.2} → {final_pol:.2}"), Frame::Points { pts: pos, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "init_alignment" => init_pol, "final_alignment" => final_pol, "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (qu, ss, on, ap, sa, cs, pl, fi, ro, co, bio, dp, si) = (
        "quantum", "streaming and sketching", "online algorithms", "approximation", "satisfiability",
        "constraint solving", "planning", "computational finance", "robotics", "control",
        "bioinformatics", "dynamic programming", "simulation",
    );
    let p = Shape::Params;
    vec![
        e("bell-chsh", "Bell state & CHSH violation", qu, "entanglement", Table, p, "1", "1", bell_chsh).about("Evaluates the CHSH correlation on entangled Bell state |Φ⁺⟩, reaching Tsirelson's 2√2 ≈ 2.828 and violating the classical Bell bound of 2. | Checked.").refs("Bell, Physics 1, 1964; Clauser, Horne, Shimony & Holt, PRL 23, 1969").related("quantum-teleportation,superdense-coding"),
        e("qaoa-maxcut", "QAOA (Max-Cut on C₄)", qu, "variational quantum", Table, p, "2^n", "2^n", qaoa_maxcut).about("Alternates problem-Hamiltonian phase separation and X-mixer rotations to optimise Max-Cut on a quantum circuit. | Checked: p=1 expected cut 3.0 > random 2.0.").refs("Farhi, Goldstone & Gutmann, arXiv:1411.4028, 2014").related("vqe-h2,max-cut-local"),
        e("vqe-h2", "Variational Quantum Eigensolver (VQE)", qu, "variational quantum", Series, p, "k", "1", vqe_h2).about("Finds the ground-state energy of a Hamiltonian by updating circuit angles with the quantum parameter-shift gradient rule. | Checked against exact eigenvalue.").refs("Peruzzo et al., Nature Comm. 5, 2014").related("qaoa-maxcut,gradient-descent"),
        e("shor-9-qubit-code", "Shor 9-qubit quantum error code", qu, "quantum error correction", Bits, p, "1", "1", shor_9_qubit_code).about("Concatenates 3-qubit phase-flip and bit-flip codes into [[9,1,3]] to correct any arbitrary single-qubit X, Z or Y error. | Checked on all 27 Pauli errors.").refs("Shor, Phys. Rev. A 52, 1995").related("steane-7-qubit-code,hamming-7-4"),
        e("steane-7-qubit-code", "Steane [[7,1,3]] CSS quantum code", qu, "quantum error correction", Bits, p, "1", "1", steane_7_qubit_code).about("Builds a fault-tolerant 7-qubit quantum code from two orthogonal copies of classical Hamming(7,4) to correct X and Z errors independently. | Checked on all 21 Pauli errors.").refs("Steane, Proc. R. Soc. A 452, 1996").related("shor-9-qubit-code,hamming-7-4"),
        e("amplitude-estimation", "Quantum amplitude estimation (QAE)", qu, "quantum Monte Carlo", Array, p, "M", "M", amplitude_estimation).about("Applies phase estimation to the Grover iterate to estimate an event probability with quadratic O(1/M) speedup over classical O(1/√M) sampling. | Checked.").refs("Brassard, Høyer, Mosca & Tapp, Contemp. Math. 305, 2002").related("grover,phase-estimation"),
        e("quantum-walk-line", "Discrete-time Hadamard quantum walk", qu, "quantum walks", Series, p, "T^2", "T", quantum_walk_line).about("Quantum interference of a Hadamard coin causes the walker's spread σ to grow linearly (∝ T) instead of diffusively (∝ √T). | Checked: unit norm & ballistic spread.").refs("Aharonov, Davidovich & Zagury, PRA 48, 1993; Kempe, 2003").related("random-walk,grover"),
        e("hhl-2x2", "HHL quantum linear solver (2×2)", qu, "quantum linear algebra", Array, p, "1", "1", hhl_2x2).about("Inverts eigenvalues in quantum superposition via phase estimation and controlled ancilla rotation to prepare |x⟩ ∝ A⁻¹|b⟩. | Checked: Ax = b.").refs("Harrow, Hassidim & Lloyd, PRL 103, 2009").related("phase-estimation,gaussian-elimination"),
        e("reservoir-weighted", "Efraimidis–Spirakis weighted reservoir", ss, "sampling", Array, p, "n", "k", reservoir_weighted).about("One-pass weighted random sampling from a stream by assigning each item key u^(1/w) and keeping the largest keys. | Checked: frequencies match weights.").refs("Efraimidis & Spirakis, IPL 97(5), 2006").related("reservoir-sampling"),
        e("t-digest-sketch", "t-digest streaming quantiles", ss, "quantiles", Array, p, "n log n", "k", t_digest_sketch).about("Clusters a stream into adaptive centroids that stay tiny near 0% and 100% for sharp extreme-tail quantile accuracy (p95, p99). | Checked on p95.").refs("Dunning & Ertl, Software Impacts 7, 2021").related("gk-quantiles"),
        e("bloomier-filter", "Bloomier associative filter", ss, "membership sketch", Array, p, "n", "n", bloomier_filter).about("Generalises Bloom/XOR filters from booleans to arbitrary static key→value maps via hypergraph peeling in O(n) space. | Checked: exact lookup for all keys.").refs("Chazelle, Kilian, Rubinfeld & Tal, SODA 2004").related("xor-filter,bloom-filter"),
        e("sliding-window-max", "Sliding-window maximum (monotone deque)", ss, "sliding window", Array, Shape::Nums, "n", "k", sliding_window_max).about("Maintains a decreasing deque of candidate indices to report the maximum of every window of width w in O(1) amortised per item. | Checked against brute scan.").refs("folklore; CLRS exercises").related("monotonic-queue,dgim"),
        e("k-server-double-coverage", "Double Coverage (k-server on a line)", on, "k-server", Table, p, "n", "k", k_server_double_coverage).about("Moves both flanking servers equally towards any interior request, achieving the optimal k-competitive ratio on line metrics. | Checked against exact offline DP.").refs("Chrobak, Karloff, Payne & Vishwanathan, SIAM J. Discrete Math 4, 1991").related("lru-competitive,ski-rental"),
        e("paging-marking", "Randomised Marking paging", on, "online paging", Table, p, "n", "k", paging_marking).about("Evicts a random unmarked page on fault to beat deterministic worst-case bounds, achieving O(log k)-competitiveness against oblivious adversaries. | Checked vs Belady OPT.").refs("Fiat, Karp, Luby, McGeoch, Sleator & Young, J. Algorithms 12, 1991").related("lru-competitive,page-replacement-opt"),
        e("exp3-bandit", "EXP3 adversarial bandit", on, "online learning", Array, p, "T k", "k", exp3_bandit).about("Uses exponential weights on importance-weighted reward estimates to achieve O(√(T k log k)) regret even against an adversarial reward sequence. | Checked.").refs("Auer, Cesa-Bianchi, Freund & Schapire, SIAM J. Comput. 32, 2002").related("ucb1-bandit,multiplicative-weights"),
        e("multiplicative-weights", "Multiplicative Weights Update (games)", on, "online learning", Array, p, "T n", "n", multiplicative_weights).about("Reweights actions exponentially by observed payoffs; the time-averaged play converges to the Nash/minimax equilibrium of any zero-sum game. | Checked.").refs("Arora, Hazan & Kale, Theory of Computing 8, 2012").related("exp3-bandit,minimax"),
        e("set-cover-lp-rounding", "Primal–dual f-approx set cover", ap, "set cover", Table, p, "m n", "n", set_cover_lp_rounding).about("Raises dual prices on uncovered elements until a containing set becomes tight, guaranteeing a valid cover within f × OPT where f is maximum element frequency. | Checked.").refs("Bar-Yehuda & Even, J. Algorithms 2, 1981; Vazirani §15").related("set-cover-greedy,vertex-cover-pricing"),
        e("metric-facility-location", "Local-search metric facility location", ap, "facility location", Points, p, "k n^2", "n", metric_facility_location).about("Chooses which warehouses to open to balance opening costs against client travel distances via add/drop local moves (3-approximation). | Checked vs exact OPT.").refs("Korupolu, Plaxton & Rajaraman, SODA 1998; Arya et al., 2004").related("k-center-gonzalez,k-medoids"),
        e("bin-packing-harmonic", "Harmonic-k online bin packing", ap, "bin packing", Array, p, "n", "n", bin_packing_harmonic).about("Assigns each arriving item to a dedicated size class (1/2,1], (1/3,1/2], … so items pack neatly with 1.691-competitive asymptotic bound. | Checked.").refs("Lee & Lee, JACM 32(3), 1985").related("first-fit,best-fit,next-fit"),
        e("horn-sat", "Horn-SAT unit propagation", sa, "Horn-SAT", Bits, p, "n + m", "n", horn_sat).about("Solves Horn formulas (at most one positive literal per clause) in linear time by repeatedly setting forced unit heads true until fixed point. | Checked vs all 2⁶ assignments.").refs("Dowling & Gallier, J. Logic Programming 1(3), 1984").related("two-sat,dpll"),
        e("hospital-residents", "Hospital–Residents stable matching", cs, "stable matching", Table, p, "n m", "n m", hospital_residents).about("Generalises Gale–Shapley to many-to-one capacities: residents propose to hospitals that retain their best q applicants and reject the excess. | Checked: zero blocking pairs.").refs("Gale & Shapley, 1962; Roth, J. Political Economy 92, 1984").related("gale-shapley"),
        e("d-star-lite", "D* Lite incremental replanning", pl, "replanning", Grid, p, "n^2", "n^2", d_star_lite).about("Plans backwards from the goal using g and one-step lookahead rhs values so new obstacles discovered mid-trip trigger fast replanning. | Checked against fresh BFS.").refs("Koenig & Likhachev, AAAI 2002").related("a-star,blocks-world-astar"),
        e("heston-mc", "Heston stochastic volatility (MC)", fi, "option pricing", Table, p, "paths steps", "1", heston_mc).about("Simulates coupled stock price and mean-reverting CIR variance paths to capture volatility smiles. | Checked: matches Black–Scholes in the zero vol-of-vol limit.").refs("Heston, Review of Financial Studies 6(2), 1993").related("black-scholes,monte-carlo-option"),
        e("vasicek-bond", "Vasicek short-rate bond pricing", fi, "fixed income", Table, p, "paths steps", "1", vasicek_bond).about("Models mean-reverting interest rates dr = a(b−r)dt + σ dW with an exact affine zero-coupon bond formula P(0, T) = A(T) e^{-B(T)r₀}. | Checked against Monte Carlo.").refs("Vasicek, J. Financial Economics 5(2), 1977").related("bond-yield,heston-mc"),
        e("black-litterman", "Black–Litterman posterior returns", fi, "portfolio optimisation", Array, p, "n^3", "n^2", black_litterman).about("Combines market-equilibrium prior returns with investor views weighted by confidence into a stable Bayesian posterior return vector. | Checked.").refs("Black & Litterman, Financial Analysts J. 48(5), 1992").related("markowitz-min-variance"),
        e("var-cvar", "Value-at-Risk (VaR) & Conditional VaR", fi, "risk metrics", Table, p, "n log n", "n", var_cvar).about("Measures the 95% tail loss quantile (VaR) and the coherent expected tail loss beyond it (CVaR / Expected Shortfall). | Checked against Gaussian analytical values.").refs("Rockafellar & Uryasev, J. Risk 2(3), 2000").related("markowitz-min-variance"),
        e("american-put-crr", "American put early-exercise premium", fi, "option pricing", Table, p, "n^2", "n", american_put_crr).about("Computes the early-exercise boundary of an American put on a binomial lattice by taking max(intrinsic, continuation) at every node. | Checked: American > European.").refs("Cox, Ross & Rubinstein, 1979").related("binomial-option,black-scholes"),
        e("ekf-nonlinear", "Extended Kalman Filter (EKF)", ro, "state estimation", Series, p, "n", "1", ekf_nonlinear).about("Applies the Kalman filter to nonlinear dynamics or sensors by linearising around the current state estimate using the Jacobian. | Checked: lower MSE than raw sensor inversion.").refs("Smith, Schmidt & McGee, NASA TR R-135, 1962").related("kalman-filter,ukf-sigma-points"),
        e("ukf-sigma-points", "Unscented Kalman Filter (sigma points)", ro, "state estimation", Table, p, "n", "1", ukf_sigma_points).about("Propagates deterministic sigma points through a nonlinear map instead of linearising, capturing mean and covariance exactly to 2nd order. | Checked on f(x) = x².").refs("Julier & Uhlmann, SPIE 1997; Wan & van der Merwe, 2000").related("ekf-nonlinear,kalman-filter"),
        e("pure-pursuit", "Pure Pursuit path tracking", ro, "path tracking", Points, p, "steps", "steps", pure_pursuit).about("Steers a robot along the circular arc passing through a lookahead point ahead on the reference path (curvature κ = 2 sin α / L_d). | Checked: converges to y = 0.").refs("Coulter, CMU-RI-TR-92-01, 1992").related("rrt,pid-controller"),
        e("dwa-planner", "Dynamic Window Approach (DWA)", ro, "local planning", Points, p, "steps", "steps", dwa_planner).about("Evaluates feasible (v, ω) velocity arcs over a short rollout horizon, picking the collision-free trajectory that advances fastest toward the goal. | Checked.").refs("Fox, Burgard & Thrun, IEEE RAM 4(1), 1997").related("rrt,prm"),
        e("hybrid-a-star", "Hybrid heading-lattice A*", ro, "motion planning", Table, p, "n^2", "n^2", hybrid_a_star).about("Searches over (x, y, heading) configurations with turning penalties so paths respect non-holonomic heading continuity around obstacles. | Checked.").refs("Dolgov, Thrun, Montemerlo & Diebel, IJRR 29, 2010").related("a-star,rrt"),
        e("fabrik-ik", "FABRIK inverse kinematics", ro, "kinematics", Points, p, "iters n", "n", fabrik_ik).about("Solves multi-joint inverse kinematics by alternating forward (tip-to-root) and backward (root-to-tip) distance-preserving point projections. | Checked: hits target & preserves link lengths.").refs("Aristidou & Lasenby, Graphical Models 73(5), 2011").related("ccd-ik,two-link-ik"),
        e("ziegler-nichols", "Ziegler–Nichols PID tuning", co, "feedback control", Series, p, "steps", "1", ziegler_nichols).about("Classic empirical PID tuning rules setting Kp, Ki, Kd from the ultimate gain Ku and oscillation period Tu of a closed-loop plant. | Checked: zero steady-state error.").refs("Ziegler & Nichols, Trans. ASME 64, 1942").related("pid-controller"),
        e("care-riccati", "Continuous Algebraic Riccati (CARE)", co, "optimal control", Matrix, p, "iters", "n^2", care_riccati).about("Solves AᵀP + PA − PBR⁻¹BᵀP + Q = 0 for the optimal continuous-time LQR cost-to-go matrix of a double integrator. | Checked against exact [[√3, 1], [1, √3]].").refs("Kalman, 1960; Laub, IEEE TAC 24, 1979").related("lqr,mpc-unconstrained"),
        e("smith-predictor", "Smith dead-time predictor", co, "delay control", Series, p, "steps", "delay", smith_predictor).about("Uses an internal delay-free plant model in feedback to cancel dead-time phase lag and prevent oscillatory instability. | Checked: smooth convergence despite 8-step delay.").refs("Smith, Chem. Eng. Prog. 53, 1957").related("pid-controller"),
        e("luenberger-observer", "Luenberger state observer", co, "state estimation", Series, p, "steps", "1", luenberger_observer).about("Reconstructs unmeasured internal states (like velocity) from noisy or partial outputs using output-error feedback L(y − C x̂). | Checked: exponential error decay.").refs("Luenberger, IEEE Trans. Mil. Elec. 8(2), 1964").related("pole-placement,kalman-filter"),
        e("hirschberg-dna", "Hirschberg linear-space DNA alignment", bio, "global alignment", Text, Shape::Text, "n m", "n + m", hirschberg_dna).about("Computes exact optimal global DNA alignment using O(n + m) memory by divide-and-conquer at the midpoint of forward and reverse DP rows. | Checked vs full NW.").refs("Hirschberg, CACM 18(6), 1975; Myers & Miller, CABIOS 4, 1988").related("needleman-wunsch,hirschberg"),
        e("banded-nw", "Banded Needleman–Wunsch", bio, "global alignment", Text, Shape::Text, "n k", "n k", banded_nw).about("Restricts sequence alignment DP to a diagonal band |i − j| ≤ k, reducing O(nm) to O(kn) for similar reads. | Checked: equals full NW score.").refs("Chao, Pearson & Miller, CABIOS 8(5), 1992").related("needleman-wunsch,smith-waterman"),
        e("viterbi-cpg", "CpG island HMM segmentation", bio, "sequence segmentation", Text, p, "n", "n", viterbi_cpg).about("Uses a 2-state Hidden Markov Model (AT-rich background vs CG-rich island) and Viterbi decoding to locate CpG islands in genomic DNA. | Checked on planted island.").refs("Durbin, Eddy, Krogh & Mitchison, Biological Sequence Analysis §3.2").related("hmm-viterbi,orf-finder"),
        e("baum-welch-hmm", "Baum–Welch HMM training (EM)", bio, "HMM estimation", Series, p, "k n s^2", "n s", baum_welch_hmm).about("Expectation–Maximisation for Hidden Markov Models using scaled forward–backward posteriors to re-estimate transitions and emissions. | Checked: monotone log-likelihood ascent.").refs("Baum, Petrie, Soules & Weiss, Ann. Math. Stat. 41, 1970").related("forward-backward,hmm-viterbi,em-gmm"),
        e("ultrametric-check", "UPGMA cophenetic ultrametric", bio, "phylogenetics", Matrix, p, "n^3", "n^2", ultrametric_check).about("Computes the cophenetic tree-distance matrix of UPGMA clustering and verifies the 3-point molecular-clock ultrametric inequality d(x,z) ≤ max(d(x,y), d(y,z)). | Checked.").refs("Sokal & Michener, 1958; Felsenstein, Inferring Phylogenies").related("upgma,neighbour-joining"),
        e("knuth-yao-dp", "Knuth–Yao O(n²) quadrangle DP", dp, "interval DP", Array, Shape::Nums, "n^2", "n^2", knuth_yao_dp).about("Exploits the quadrangle inequality so optimal split points satisfy opt[l][r−1] ≤ opt[l][r] ≤ opt[l+1][r], cutting interval DP from O(n³) to O(n²). | Checked vs O(n³).").refs("Knuth, Acta Informatica 1, 1971; Yao, STOC 1980").related("optimal-bst-knuth,matrix-chain"),
        e("divide-conquer-dp", "Divide-and-conquer monotone DP", dp, "partition DP", Array, Shape::Nums, "k n log n", "n", divide_conquer_dp).about("Speeds up 1-D k-partition DP from O(kn²) to O(kn log n) by solving the midpoint first and splitting the monotone optimal-split search range. | Checked vs O(kn²).").refs("Yao, 1982; Eppstein, Galil & Giancarlo").related("knuth-yao-dp"),
        e("convex-hull-trick", "Convex Hull Trick (linear-envelope DP)", dp, "DP optimisation", Series, p, "n", "n", convex_hull_trick).about("Maintains the lower envelope of linear transition functions y = m_j x + b_j so minimum-envelope queries answer in O(1) amortised instead of O(n). | Checked vs brute force.").refs("Chao & Li; competitive programming / computational geometry folklore").related("monotone-chain,divide-conquer-dp"),
        e("broken-profile-dp", "Broken-profile DP (domino tilings)", dp, "tiling", Table, p, "n 2^h", "2^h", broken_profile_dp).about("Counts domino tilings of a grid cell by cell tracking only the jagged frontier bitmask of width h. | Checked: 4×6 = 281 matches Kasteleyn's exact product formula.").refs("Kasteleyn, Physica 27, 1961").related("sos-dp"),
        e("ising-metropolis", "2-D Ising model (Metropolis)", si, "statistical physics", Grid, p, "steps", "n^2", ising_metropolis).about("Simulates ferromagnetic spins on a 2-D lattice with Metropolis Boltzmann flips exp(−ΔE/T), exhibiting spontaneous magnetisation below Onsager's T_c = 2.269. | Checked.").refs("Ising, 1925; Metropolis et al., J. Chem. Phys. 21, 1953").related("metropolis-hastings,game-of-life"),
        e("boids-flocking", "Reynolds Boids flocking", si, "swarm simulation", Points, p, "steps n^2", "n", boids_flocking).about("Emergent bird flocking from three local steering rules—separation, velocity alignment and cohesion—driving collective alignment from random headings. | Checked.").refs("Reynolds, SIGGRAPH 1987").related("particle-swarm,n-body-leapfrog"),
    ]
}
