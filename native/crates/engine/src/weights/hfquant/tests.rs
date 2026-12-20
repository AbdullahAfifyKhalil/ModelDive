    use super::*;

    fn sample(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..rows * cols)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    #[test]
    fn inverse_cholesky_matches_definition() {
        let n = 5;
        let x = sample(20, n, 3);
        let mut h = vec![0f64; n * n];
        for t in 0..20 {
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += (x[t * n + i] * x[t * n + j]) as f64;
                }
            }
        }
        (0..n).for_each(|i| h[i * n + i] += 0.01);
        let u = inverse_cholesky_upper(&h, n).unwrap();
        // Uᵀ U H = I
        for i in 0..n {
            for j in 0..n {
                let mut v = 0f64;
                for k in 0..n {
                    let mut utu = 0f64;
                    for m in 0..n {
                        utu += u[m * n + i] as f64 * u[m * n + k] as f64;
                    }
                    v += utu * h[k * n + j];
                }
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-4, "{i} {j} {v}");
            }
        }
    }

    #[test]
    fn gptq_round_trips_through_the_reader_layout() {
        let (rows, cols) = (16, 64);
        let w = sample(rows, cols, 7);
        let x = sample(40, cols, 9);
        let mut h = vec![0f32; cols * cols];
        modeldive_analysis::linalg::sgemm(true, false, cols, cols, 40, 2.0 / 40.0, &x, &x, 0.0, &mut h);
        for (sym, act) in [(true, false), (false, true)] {
            let q = gptq(&w, rows, cols, Some(&h), 4, 32, sym, act, 0.01).unwrap();
            let (qw, qz, sc, gi) = pack_gptq(&q, 4);
            let scales: Vec<f32> = sc.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect();
            let g: Vec<i32> = gi.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let d = modeldive_core::readers::hfquant::decode_gptq(&qw, &qz, &scales, Some(&g), rows, cols, 4, false);
            assert!(rel_err(&w, &d) < 0.15, "{}", rel_err(&w, &d));
        }
    }

    #[test]
    fn awq_bnb_int8_fp8_round_trip() {
        let (rows, cols) = (16, 128);
        let w = sample(rows, cols, 5);
        let q = awq_codes(&w, rows, cols, 64);
        let (qw, qz, sc) = pack_awq(&q);
        let scales: Vec<f32> = sc.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect();
        let d = modeldive_core::readers::hfquant::decode_awq(&qw, &qz, &scales, rows, cols, 4);
        assert!(rel_err(&w, &d) < 0.15);
        let (p, a) = bnb4(&w, 64, false);
        let d = modeldive_core::readers::hfquant::decode_bnb4(&p, &a, &modeldive_core::readers::hfquant::NF4, 64, rows * cols);
        assert!(rel_err(&w, &d) < 0.15);
        for scheme in [Fp8Scheme::Tensor, Fp8Scheme::Channel, Fp8Scheme::Block] {
            let o = HqOptions { method: Method::Fp8, fp8_scheme: scheme, ..Default::default() };
            let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("a.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len());
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64);
            }
            assert!(rel_err(&w, &dequant_out("a.weight", &enc, rows, cols)) < 0.05);
        }
        assert_eq!(from_e5m2(to_e5m2(1.5)), 1.5);
        assert_eq!(from_e5m2(to_e5m2(57344.0)), 57344.0);
        let o = HqOptions { method: Method::Int8, ..Default::default() };
        let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
        assert!(rel_err(&w, &dequant_out("a.weight", &enc, rows, cols)) < 0.02);
    }

    #[test]
    fn hadamard_is_orthogonal() {
        for n in [64usize, 72, 80, 96, 192] {
            let q = random_hadamard(n, 3);
            if n % 12 == 0 || n % 20 == 0 {
                // A real Hadamard matrix (fixed table): every entry ±1/√n.
                assert!(q.iter().all(|v| (v.abs() - 1.0 / (n as f32).sqrt()).abs() < 1e-5), "n {n}");
            }
            for i in 0..n {
                for j in 0..n {
                    let d: f32 = (0..n).map(|k| q[i * n + k] * q[j * n + k]).sum();
                    assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-4, "n {n} ({i},{j}) {d}");
                }
            }
        }
        // Streaming O(n log n) HadamardOp must match dense `random_hadamard` on Pow2, Table, and Factor widths.
        for n in [64usize, 48, 20, 24] {
            let q = random_hadamard(n, 7);
            let op = HadamardOp::new(n, 7);
            let a = sample(5, n, 11);
            let mut fast_r = a.clone();
            op.apply_right(&mut fast_r);
            let mut ref_r = vec![0f32; a.len()];
            modeldive_analysis::linalg::sgemm(false, false, 5, n, n, 1.0, &a, &q, 0.0, &mut ref_r);
            assert!(rel_err(&ref_r, &fast_r) < 1e-5, "apply_right mismatch for n={n}");

            let w = sample(n, 7, 13);
            let mut fast_l = w.clone();
            op.apply_left_t(&mut fast_l, 7);
            let mut ref_l = vec![0f32; w.len()];
            modeldive_analysis::linalg::sgemm(true, false, n, 7, n, 1.0, &q, &w, 0.0, &mut ref_l);
            assert!(rel_err(&ref_l, &fast_l) < 1e-5, "apply_left_t mismatch for n={n}");
        }
    }

    #[test]
    fn exl2_and_quip_round_trip() {
        let (rows, cols) = (64, 128);
        let w = sample(rows, cols, 9);
        for (method, limit) in [(Method::Exl2, 0.12), (Method::Quip, 0.45)] {
            let o = HqOptions { method, bpw: 4.0, tune_iters: 1, ..Default::default() };
            assert!(quantisable("model.layers.0.mlp.up_proj.weight", &[rows as u64, cols as u64], &o));
            let enc = encode_matrix("model.layers.0.mlp.up_proj.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("model.layers.0.mlp.up_proj.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len());
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64);
            }
            let e = rel_err(&w, &dequant_out("model.layers.0.mlp.up_proj.weight", &enc, rows, cols));
            assert!(e < limit, "{method:?} error {e}");
        }
    }

    #[test]
    fn new_layouts_round_trip() {
        let (rows, cols) = (64, 128);
        let w = sample(rows, cols, 7);
        for (method, bits, double) in [
            (Method::Hqq, 4, false),
            (Method::Hqq, 3, false),
            (Method::Hqq, 2, false),
            (Method::Rtn, 3, false),
            (Method::Awq, 4, false),
            (Method::SmoothQuant, 8, false),
            (Method::PackQuantized, 4, false),
            (Method::Nf4, 4, true),
            (Method::Nf4, 4, false),
        ] {
            let o = HqOptions { method, bits, group: 64, double_quant: double, ..Default::default() };
            let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("a.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len(), "{method:?} decl count mismatch");
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64, "{method:?} {} bytes mismatch", pd.name);
            }
            let e = rel_err(&w, &dequant_out("a.weight", &enc, rows, cols));
            let limit = match bits { 8 => 0.01, 4 => 0.15, 3 => 0.3, _ => 0.6 };
            assert!(e < limit, "{method:?} {bits}: {e}");
        }
    }
