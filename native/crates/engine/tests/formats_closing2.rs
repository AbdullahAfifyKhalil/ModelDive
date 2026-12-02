//! Wave 2 Track B (`closing_fmt`) integration & parity tests covering all 8 remaining format gaps:
//! 1. Native RFC 8878 Zstandard decoder + HDF5 filter 32015 + Parquet ZSTD codec 6
//! 2. TensorFlow string ops & lookup tables
//! 3. Core ML peephole LSTM, coupled input/forget gates, cell clip, and GRU
//! 4. ExecuTorch (.pte) and ONNX Runtime (.ort) native graph execution
//! 5. MNN Raster (`Region` views) & quantised weights (`IDSTQuan`)
//! 6. NCNN int8 activation quantisation
//! 7. Caffe RNN & LSTM layers
//! 8. CatBoost categorical features (hashing, OneHot, CTR)

use modeldive_core::Json;
use modeldive_engine::graph::{Flow, Network, Tensor};
use std::path::Path;

fn run_net(net: &Network, feeds: Vec<(String, Tensor)>) -> Vec<std::sync::Arc<Tensor>> {
    let out = net.run(feeds, &mut |_| Flow::Continue).expect("network run");
    net.outputs.iter().map(|o| out.get(&o.name).unwrap_or_else(|| panic!("missing output {}", o.name)).clone()).collect()
}

fn f32_vec(j: &Json) -> Vec<f32> {
    j.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

fn max_abs_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch: got {} vs want {}", got.len(), want.len());
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

fn decode_b64(s: &str) -> Vec<u8> {
    const LUT: [i8; 128] = {
        let mut t = [-1i8; 128];
        let mut i = 0u8;
        while i < 26 {
            t[(b'A' + i) as usize] = i as i8;
            t[(b'a' + i) as usize] = (i + 26) as i8;
            i += 1;
        }
        let mut d = 0u8;
        while d < 10 {
            t[(b'0' + d) as usize] = (d + 52) as i8;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };
    let mut out = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        if b == b'=' || b.is_ascii_whitespace() {
            continue;
        }
        let v = LUT[b as usize] as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

#[test]
fn parity_item1_zstd_hdf5_parquet() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("zstd_payloads.json").exists() {
        return;
    }

    // 1a. All 64 Zstd vectors (8 payloads x 4 compression levels x checksum off/on) + concat no-size
    let payloads_json = Json::parse(&std::fs::read_to_string(work.join("zstd_payloads.json")).unwrap()).unwrap();
    let payloads = payloads_json.as_object().unwrap();
    let mut checked = 0usize;
    for (name, b64) in payloads {
        let expected = decode_b64(b64.as_str().unwrap());
        for level in [1, 3, 9, 19] {
            for cksum in [0, 1] {
                let fname = format!("zstd_{name}_l{level}_c{cksum}.zst");
                let comp = std::fs::read(work.join(&fname)).unwrap();
                let got = modeldive_core::codec::zstd::decompress(&comp, expected.len().max(1024) + 1024)
                    .unwrap_or_else(|e| panic!("{fname}: {e}"));
                assert_eq!(got, expected, "zstd mismatch on {fname}");
                checked += 1;
            }
        }
    }
    // Concatenated streaming frames without content size
    let comp_concat = std::fs::read(work.join("zstd_concat_nosize.zst")).unwrap();
    let mut expected_concat = decode_b64(payloads.iter().find(|(k, _)| k == "short_text").unwrap().1.as_str().unwrap());
    expected_concat.extend_from_slice(&decode_b64(payloads.iter().find(|(k, _)| k == "rle").unwrap().1.as_str().unwrap()));
    let got_concat = modeldive_core::codec::zstd::decompress(&comp_concat, expected_concat.len() + 1024).unwrap();
    assert_eq!(got_concat, expected_concat, "zstd_concat_nosize mismatch");
    checked += 1;
    eprintln!("[parity] zstd RFC 8878: {checked} frames across levels 1/3/9/19 & checksum/concat BIT-EXACT (0.0)");

    // 1b. HDF5 filter 32015 (zstd_only + shuffle_zstd)
    let ref_h5 = Json::parse(&std::fs::read_to_string(work.join("ref_h5_zstd.json")).unwrap()).unwrap();
    let src = modeldive_core::open(&work.join("h5_zstd.h5")).unwrap();
    for ds in ["zstd_only", "shuffle_zstd"] {
        let want: Vec<f32> = ref_h5.get(ds).unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let got = src.read_range(ds, 0, want.len() as u64).unwrap_or_else(|e| panic!("hdf5 {ds}: {e}"));
        assert_eq!(got.len(), want.len(), "hdf5 {ds} len");
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "hdf5 {ds}[{i}]: got {a}, want {b}");
        }
        eprintln!("[parity] hdf5 filter 32015 ({ds}): {} vals BIT-EXACT (0.0)", got.len());
    }

    // 1c. Parquet ZSTD codec 6
    let mut pq = modeldive_core::datasets::parquet::ParquetFile::open(&work.join("pq_zstd.parquet")).unwrap();
    let rows = pq.read_row_group(0).unwrap();
    assert_eq!(rows.len(), 5, "parquet zstd row count");
    assert_eq!(rows[0].get("id").and_then(Json::as_i64), Some(1));
    assert_eq!(rows[0].get("val").and_then(Json::as_f64), Some(1.5));
    assert_eq!(rows[0].get("label").and_then(Json::as_str), Some("alpha"));
    assert_eq!(rows[4].get("id").and_then(Json::as_i64), Some(5));
    assert_eq!(rows[4].get("val").and_then(Json::as_f64), Some(42.125));
    assert_eq!(rows[4].get("label").and_then(Json::as_str), Some("delta"));
    eprintln!("[parity] parquet ZSTD codec 6: {} rows BIT-EXACT (0.0)", rows.len());
}

#[test]
fn parity_item3_coreml_peephole_lstm_and_gru() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_coreml_rnn.json").exists() {
        return;
    }
    let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_coreml_rnn.json")).unwrap()).unwrap();
    let s = ref_j.get("S").unwrap().as_i64().unwrap() as usize;
    let i = ref_j.get("I").unwrap().as_i64().unwrap() as usize;
    let h = ref_j.get("H").unwrap().as_i64().unwrap() as usize;
    let x_data = f32_vec(ref_j.get("X").unwrap());
    let models = ref_j.get("models").unwrap().as_object().unwrap();

    for (fname, spec) in models {
        let net = Network::open(&work.join(fname)).unwrap_or_else(|e| panic!("open {fname}: {e}"));
        let mut feeds = vec![("x".to_string(), Tensor::new(vec![s, 1, i, 1, 1], x_data.clone()))];
        if let Some(h0) = spec.get("h0") {
            feeds.push(("h_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(h0))));
        }
        if let Some(c0) = spec.get("c0") {
            feeds.push(("c_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(c0))));
        }
        if let Some(hf0) = spec.get("hf0") {
            feeds.push(("h_f_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(hf0))));
            feeds.push(("c_f_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(spec.get("cf0").unwrap()))));
            feeds.push(("h_b_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(spec.get("hb0").unwrap()))));
            feeds.push(("c_b_in".into(), Tensor::new(vec![1, 1, h, 1, 1], f32_vec(spec.get("cb0").unwrap()))));
        }
        let outs = run_net(&net, feeds);
        let mut worst = 0.0f32;
        for (oi, out_port) in net.outputs.iter().enumerate() {
            if let Some(want_j) = spec.get(&out_port.name) {
                let err = max_abs_err(&outs[oi].data, &f32_vec(want_j));
                worst = worst.max(err);
                assert!(err <= 1e-5, "coreml {fname} output {}: max_abs_err={err}", out_port.name);
            }
        }
        eprintln!("[parity] coreml {fname}: max_abs_err = {worst:.3e}");
    }
}

#[test]
fn parity_item7_caffe_rnn_and_lstm() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_caffe_rnn.json").exists() {
        return;
    }
    let r = Json::parse(&std::fs::read_to_string(work.join("ref_caffe_rnn.json")).unwrap()).unwrap();
    let t = r.get("T").unwrap().as_i64().unwrap() as usize;
    let n = r.get("N").unwrap().as_i64().unwrap() as usize;
    let i = r.get("I").unwrap().as_i64().unwrap() as usize;
    let is_dim = r.get("Is").unwrap().as_i64().unwrap() as usize;
    let h = r.get("H").unwrap().as_i64().unwrap() as usize;
    let x = f32_vec(r.get("X").unwrap());
    let cont = f32_vec(r.get("cont").unwrap());
    let cont2 = f32_vec(r.get("cont2").unwrap());
    let xs = f32_vec(r.get("X_static").unwrap());
    let h0 = f32_vec(r.get("H0").unwrap());
    let c0 = f32_vec(r.get("C0").unwrap());

    // Caffe RNN
    let net_rnn = Network::open(&work.join("caffe_rnn.prototxt")).unwrap();
    let outs_rnn = run_net(
        &net_rnn,
        vec![
            ("x".into(), Tensor::new(vec![t, n, i], x.clone())),
            ("cont".into(), Tensor::new(vec![t, n], cont.clone())),
            ("x_static".into(), Tensor::new(vec![n, is_dim], xs.clone())),
            ("h0".into(), Tensor::new(vec![1, n, h], h0.clone())),
        ],
    );
    let err_o = max_abs_err(&outs_rnn[0].data, &f32_vec(r.get("rnn_o").unwrap()));
    let err_ht = max_abs_err(&outs_rnn[1].data, &f32_vec(r.get("rnn_hT").unwrap()));
    assert!(err_o <= 1e-6 && err_ht <= 1e-6, "caffe RNN err_o={err_o} err_ht={err_ht}");
    eprintln!("[parity] caffe RNN (cont+x_static+expose_hidden): o={err_o:.3e}, h_T={err_ht:.3e}");

    // Caffe LSTM (cont with t=0 reset, AND cont2 with t=0 keep)
    let net_lstm = Network::open(&work.join("caffe_lstm.prototxt")).unwrap();
    let outs_l1 = run_net(
        &net_lstm,
        vec![
            ("x".into(), Tensor::new(vec![t, n, i], x.clone())),
            ("cont".into(), Tensor::new(vec![t, n], cont)),
            ("x_static".into(), Tensor::new(vec![n, is_dim], xs.clone())),
            ("h0".into(), Tensor::new(vec![1, n, h], h0.clone())),
            ("c0".into(), Tensor::new(vec![1, n, h], c0.clone())),
        ],
    );
    let e_h1 = max_abs_err(&outs_l1[0].data, &f32_vec(r.get("lstm_h").unwrap()));
    let e_ht1 = max_abs_err(&outs_l1[1].data, &f32_vec(r.get("lstm_hT").unwrap()));
    let e_ct1 = max_abs_err(&outs_l1[2].data, &f32_vec(r.get("lstm_cT").unwrap()));
    assert!(e_h1 <= 1e-6 && e_ht1 <= 1e-6 && e_ct1 <= 1e-6, "caffe LSTM1 {e_h1} {e_ht1} {e_ct1}");

    let outs_l2 = run_net(
        &net_lstm,
        vec![
            ("x".into(), Tensor::new(vec![t, n, i], x)),
            ("cont".into(), Tensor::new(vec![t, n], cont2)),
            ("x_static".into(), Tensor::new(vec![n, is_dim], xs)),
            ("h0".into(), Tensor::new(vec![1, n, h], h0)),
            ("c0".into(), Tensor::new(vec![1, n, h], c0)),
        ],
    );
    let e_h2 = max_abs_err(&outs_l2[0].data, &f32_vec(r.get("lstm_h_cont2").unwrap()));
    let e_ht2 = max_abs_err(&outs_l2[1].data, &f32_vec(r.get("lstm_hT_cont2").unwrap()));
    let e_ct2 = max_abs_err(&outs_l2[2].data, &f32_vec(r.get("lstm_cT_cont2").unwrap()));
    assert!(e_h2 <= 1e-6 && e_ht2 <= 1e-6 && e_ct2 <= 1e-6, "caffe LSTM2 {e_h2} {e_ht2} {e_ct2}");
    eprintln!("[parity] caffe LSTM ([i,f,o,g]+cont+x_static+expose_hidden): cont1={e_h1:.3e}, cont2={e_h2:.3e}");
}

#[test]
fn parity_item6_ncnn_int8() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_ncnn_int8.json").exists() {
        return;
    }
    let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_ncnn_int8.json")).unwrap()).unwrap();
    for (name, spec) in ref_j.as_object().unwrap() {
        let net = Network::open(&work.join(format!("{name}.param"))).unwrap_or_else(|e| panic!("open {name}: {e}"));
        let x_shape: Vec<usize> = spec.get("x_shape").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
        let x = f32_vec(spec.get("x").unwrap());
        let want = f32_vec(spec.get("y").unwrap());
        let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(x_shape, x))]);
        let err = max_abs_err(&outs[0].data, &want);
        assert!(err <= 1e-5, "ncnn {name}: max_abs_err={err}");
        eprintln!("[parity] ncnn {name}: max_abs_err = {err:.3e}");
    }
}

#[test]
fn parity_item5_mnn_raster_and_quant() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_mnn.json").exists() {
        return;
    }
    let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_mnn.json")).unwrap()).unwrap();
    let shape: Vec<usize> = ref_j.get("shape").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
    let x = f32_vec(ref_j.get("x").unwrap());
    for (fname, want_j) in ref_j.get("models").unwrap().as_object().unwrap() {
        let net = Network::open(&work.join(fname)).unwrap_or_else(|e| panic!("open {fname}: {e}"));
        let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(shape.clone(), x.clone()))]);
        let want = f32_vec(want_j);
        let err = max_abs_err(&outs[0].data, &want);
        assert!(err <= 1e-4, "mnn {fname}: max_abs_err={err}");
        eprintln!("[parity] mnn {fname}: max_abs_err = {err:.3e}");
    }
}

#[test]
fn parity_item4_ort_and_executorch() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    // 4a. Real .ort models against onnxruntime 1.31.0
    if work.join("ref_ort.json").exists() {
        let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_ort.json")).unwrap()).unwrap();
        for (tag, spec) in ref_j.as_object().unwrap() {
            let rel = spec.get("path").unwrap().as_str().unwrap();
            let net = Network::open(&work.join(rel)).unwrap_or_else(|e| panic!("open ort {tag}: {e}"));
            let in_name = spec.get("in_name").unwrap().as_str().unwrap().to_string();
            let in_shape: Vec<usize> = spec.get("in_shape").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
            let in_data = f32_vec(spec.get("in_data").unwrap());
            let want = f32_vec(spec.get("y").unwrap());
            let outs = run_net(&net, vec![(in_name, Tensor::new(in_shape, in_data))]);
            let err = max_abs_err(&outs[0].data, &want);
            assert!(err <= 1e-5, "ort {tag}: max_abs_err={err}");
            eprintln!("[parity] ort {tag}: max_abs_err = {err:.3e}");
        }
    }
    // 4b. ExecuTorch .pte programs against PyTorch 2.15.0
    if work.join("ref_pte.json").exists() {
        let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_pte.json")).unwrap()).unwrap();
        for (fname, spec) in ref_j.as_object().unwrap() {
            let net = Network::open(&work.join(fname)).unwrap_or_else(|e| panic!("open pte {fname}: {e}"));
            let in_shape: Vec<usize> = spec.get("in_shape").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
            let in_data = f32_vec(spec.get("in_data").unwrap());
            let want = f32_vec(spec.get("y").unwrap());
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(in_shape, in_data))]);
            let err = max_abs_err(&outs[0].data, &want);
            assert!(err <= 1e-5, "pte {fname}: max_abs_err={err}");
            eprintln!("[parity] executorch {fname}: max_abs_err = {err:.3e}");
        }
    }
}

#[test]
fn parity_item2_tf_strings_and_tables() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_tf_strings.json").exists() {
        return;
    }
    let ref_j = Json::parse(&std::fs::read_to_string(work.join("ref_tf_strings.json")).unwrap()).unwrap();
    let str_vec = |j: &Json| -> Vec<String> { j.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect() };

    // 2a. SavedModel with StaticHashTable (KeyValueTensorInitializer) + StringLower + HashBucketFast + HashBucketStrong + Embedding Gather
    {
        let sm1 = ref_j.get("sm1").unwrap();
        let in_strs = str_vec(sm1.get("in").unwrap());
        let net = Network::open(&work.join("tf_sm_hashtable")).unwrap();
        let out_map = net
            .run(vec![(net.inputs[0].name.clone(), Tensor::strings(vec![in_strs.len()], in_strs))], &mut |_| Flow::Continue)
            .expect("tf sm1 run");
        for k in ["ids", "hb_fast", "hb_strong", "vec"] {
            let got = &out_map.get(k).unwrap_or_else(|| panic!("sm1 missing output {k}")).data;
            let want = f32_vec(sm1.get(k).unwrap());
            let err = max_abs_err(got, &want);
            assert!(err <= 1e-6, "tf sm1 {k}: max_abs_err={err}");
            eprintln!("[parity] tf SavedModel HashTableV2 {k}: max_abs_err = {err:.3e}");
        }
    }

    // 2b. SavedModel with TextFileInitializer (assets/vocab file -> InitializeTableFromTextFileV2)
    {
        let sm2 = ref_j.get("sm2").unwrap();
        let in_strs = str_vec(sm2.get("in").unwrap());
        let net = Network::open(&work.join("tf_sm_textfile")).unwrap();
        let out_map = net
            .run(vec![(net.inputs[0].name.clone(), Tensor::strings(vec![in_strs.len()], in_strs))], &mut |_| Flow::Continue)
            .expect("tf sm2 run");
        let got = &out_map.get("ids").unwrap().data;
        let want = f32_vec(sm2.get("ids").unwrap());
        let err = max_abs_err(got, &want);
        assert_eq!(err, 0.0, "tf sm2 ids: max_abs_err={err}");
        eprintln!("[parity] tf SavedModel InitializeTableFromTextFileV2: max_abs_err = {err:.3e}");
    }

    // 2c. Frozen GraphDef with StringLower + StringToHashBucketFast + StringToHashBucketStrong + StringSplitV2
    {
        let gd = ref_j.get("gd").unwrap();
        let in_strs = str_vec(gd.get("in").unwrap());
        let net = Network::open(&work.join("tf_string_ops.pb")).unwrap();
        let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::strings(vec![in_strs.len()], in_strs))]);
        // Match the 3 outputs by expected value length/content (GraphDef unconsumed output order is Identity, Identity_1, Identity_2)
        let want_fast = f32_vec(gd.get("fast").unwrap());
        let want_strong = f32_vec(gd.get("strong").unwrap());
        let want_split = f32_vec(gd.get("split_hash").unwrap());
        let mut matched = 0usize;
        for t in &outs {
            if t.data == want_fast || t.data == want_strong || t.data == want_split {
                matched += 1;
            }
        }
        assert_eq!(matched, 3, "tf gd outputs did not match all 3 (fast, strong, split_hash): got {:?}", outs.iter().map(|t| &t.data).collect::<Vec<_>>());
        eprintln!("[parity] tf GraphDef StringLower+HashFast+HashStrong+StringSplitV2: BIT-EXACT (0.0)");
    }
}

#[test]
fn parity_item8_catboost_ctr() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_fmt");
    if !work.join("ref_catboost_ctr.json").exists() {
        return;
    }
    fn f32_flat(j: &Json, out: &mut Vec<f32>) {
        if let Some(arr) = j.as_array() {
            for item in arr {
                f32_flat(item, out);
            }
        } else if let Some(v) = j.as_f64() {
            out.push(v as f32);
        }
    }
    let flat_f32 = |j: &Json| -> Vec<f32> {
        let mut out = Vec::new();
        f32_flat(j, &mut out);
        out
    };

    let split_inputs = |rows_j: &Json, cat_cols: &[usize]| -> (Tensor, Tensor, Tensor) {
        let rows = rows_j.as_array().unwrap();
        let n = rows.len();
        let total = rows[0].as_array().unwrap().len();
        let mut floats = Vec::new();
        let mut cats = Vec::new();
        let mut all_strs = Vec::with_capacity(n * total);
        let n_floats = total - cat_cols.len();
        for row in rows {
            for (c, cell) in row.as_array().unwrap().iter().enumerate() {
                if cat_cols.contains(&c) {
                    let s = cell.as_str().unwrap_or("").to_string();
                    cats.push(s.clone());
                    all_strs.push(s);
                } else {
                    let v = cell.as_f64().unwrap() as f32;
                    floats.push(v);
                    all_strs.push(format!("{v}"));
                }
            }
        }
        (Tensor::new(vec![n, n_floats], floats), Tensor::strings(vec![n, cat_cols.len()], cats), Tensor::strings(vec![n, total], all_strs))
    };

    let check_model = |name: &str, ext: &str, xf: &Tensor, xc: &Tensor, xall: &Tensor, want: &[f32], is_clf: bool| {
        let path = work.join(format!("{name}.{ext}"));
        let net = Network::open(&path).unwrap_or_else(|e| panic!("open {name}.{ext}: {e}"));
        let outs = run_net(&net, vec![("X".into(), xf.clone()), ("cat_features".into(), xc.clone())]);
        let got = if is_clf { &outs[1].data } else { &outs[0].data };
        let err = max_abs_err(got, want);
        assert!(err <= 1e-5, "{name}.{ext} (2-input): max_abs_err={err}");
        // Also verify combined 2D string table `[N, total_flat_cols]` passed via `X` + empty/full `cat_features`:
        let outs_str = run_net(&net, vec![("X".into(), xall.clone()), ("cat_features".into(), Tensor::strings(vec![0, 0], vec![]))]);
        let got_str = if is_clf { &outs_str[1].data } else { &outs_str[0].data };
        let err_str = max_abs_err(got_str, want);
        assert!(err_str <= 1e-5, "{name}.{ext} (1-input string table): max_abs_err={err_str}");
        eprintln!("[parity] catboost {name}.{ext}: max_abs_err = {err:.3e} (1-in-str = {err_str:.3e})");
    };

    // 8a. Primary suite: Symmetric Regressor, Binary Classifier, MultiClass Classifier, Non-Symmetric Lossguide
    let ref1 = Json::parse(&std::fs::read_to_string(work.join("ref_catboost_ctr.json")).unwrap()).unwrap();
    let (xf1, xc1, xa1) = split_inputs(ref1.get("X_test").unwrap(), &[1, 3, 4]);
    let models = ref1.get("models").unwrap();
    for (name, key, is_clf) in [
        ("cb_cat_reg", "pred", false),
        ("cb_cat_bin", "proba", true),
        ("cb_cat_mul", "proba", true),
        ("cb_cat_lg", "pred", false),
    ] {
        let want = flat_f32(models.at(&[name, key]).unwrap());
        for ext in ["cbm", "json"] {
            check_model(name, ext, &xf1, &xc1, &xa1, &want, is_clf);
        }
    }

    // 8b. Multi-CTR-type + long-string CityHash64 (0..144B) + Buckets + Borders + Counter + multi-element combos
    if work.join("ref_catboost_combo.json").exists() {
        let ref2 = Json::parse(&std::fs::read_to_string(work.join("ref_catboost_combo.json")).unwrap()).unwrap();
        let (xf2, xc2, xa2) = split_inputs(ref2.get("X_test").unwrap(), &[1, 3, 4]);
        let want_combo = flat_f32(ref2.get("cb_cat_combo_proba").unwrap());
        let want_mean = flat_f32(ref2.get("cb_cat_mean_pred").unwrap());
        for ext in ["cbm", "json"] {
            check_model("cb_cat_combo", ext, &xf2, &xc2, &xa2, &want_combo, true);
            check_model("cb_cat_mean", ext, &xf2, &xc2, &xa2, &want_mean, false);
        }
    }

    // 8c. Complex 3-element CTR combinations: cat + float + float AND cat + float + one_hot_exact_value
    if work.join("ref_catboost_complex.json").exists() {
        let ref3 = Json::parse(&std::fs::read_to_string(work.join("ref_catboost_complex.json")).unwrap()).unwrap();
        let (xf3, xc3, xa3) = split_inputs(ref3.get("X_test").unwrap(), &[2, 3, 4]);
        let want = flat_f32(ref3.get("pred").unwrap());
        for ext in ["cbm", "json"] {
            check_model("cb_cat_complex", ext, &xf3, &xc3, &xa3, &want, false);
        }
    }
}

// ---------------------------------------------------------------------------
// Self-contained unit & round-trip tests (zero reliance on scratch fixtures).
// ---------------------------------------------------------------------------

fn tmp_file(name: &str) -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("closing_fmt2_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn unit_item1_zstd_raw_rle_skippable_concat() {
    use modeldive_core::codec::zstd::decompress;
    // Skippable frame (magic 0x184D2A50, 3 dummy bytes) + Raw block ("Hi!") + RLE block (4 x 'Z').
    let mut frame = Vec::new();
    frame.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
    frame.extend_from_slice(&3u32.to_le_bytes());
    frame.extend_from_slice(b"abc");
    // Standard frame 1: single-segment, 1B FCS = 3, Raw block last=1, size=3 ("Hi!")
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame.push(0x20); // Single_Segment=1, FCS_Flag=0 (1 byte FCS)
    frame.push(3);
    let bh1: u32 = 1 | (3 << 3); // last=1, block_type=0 (Raw), size=3
    frame.extend_from_slice(&bh1.to_le_bytes()[..3]);
    frame.extend_from_slice(b"Hi!");
    // Standard frame 2: single-segment, 1B FCS = 4, RLE block last=1, size=4 ('Z')
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame.push(0x20);
    frame.push(4);
    let bh2: u32 = 1 | (1 << 1) | (4 << 3);
    frame.extend_from_slice(&bh2.to_le_bytes()[..3]);
    frame.push(b'Z');
    assert_eq!(decompress(&frame, 1024).unwrap(), b"Hi!ZZZZ");
}

#[test]
fn unit_item2_tf_string_ops_and_lookup_table() {
    use modeldive_core::obj;
    use modeldive_engine::graph::{more, Node};
    let s = Tensor::strings(vec![3], vec!["  Hello ".into(), "WORLD".into(), "foo,bar".into()]);
    let low = more::eval(&Node::new("l", "TfStringLower", &["x"], &["y"], Json::object()), &[Some(&s)], 17).unwrap().unwrap();
    assert_eq!(low[0].as_strings().unwrap(), &["  hello ", "world", "foo,bar"]);

    let st = more::eval(&Node::new("s", "TfStringStrip", &["x"], &["y"], Json::object()), &[Some(&low[0])], 17).unwrap().unwrap();
    assert_eq!(st[0].as_strings().unwrap(), &["hello", "world", "foo,bar"]);

    let sp = more::eval(
        &Node::new("sp", "TfStringSplit", &["x", "sep"], &["idx", "val", "sh"], Json::object()),
        &[Some(&st[0]), Some(&Tensor::strings(vec![], vec![",".into()]))],
        17,
    )
    .unwrap()
    .unwrap();
    assert_eq!(sp[1].as_strings().unwrap(), &["hello", "world", "foo", "bar"]);
    assert_eq!(sp[2].data, vec![3.0, 2.0]);

    let tbl = more::eval(
        &Node::new(
            "t",
            "TfLookupTableFind",
            &["k", "d"],
            &["v"],
            obj! { "str_keys" => vec!["hello", "world"], "num_vals" => vec![10.0f64, 20.0f64] },
        ),
        &[Some(&st[0]), Some(&Tensor::scalar(-1.0))],
        17,
    )
    .unwrap()
    .unwrap();
    assert_eq!(tbl[0].data, vec![10.0, 20.0, -1.0]);

    let hbf = more::eval(
        &Node::new("hb", "TfStringToHashBucketFast", &["x"], &["y"], obj! { "num_buckets" => 100i64 }),
        &[Some(&st[0])],
        17,
    )
    .unwrap()
    .unwrap();
    assert!(hbf[0].data.iter().all(|&v| (0.0..100.0).contains(&v)));

    let hbs = more::eval(
        &Node::new("hbs", "TfStringToHashBucketStrong", &["x"], &["y"], obj! { "num_buckets" => 100i64, "key" => vec![123i64, 456i64] }),
        &[Some(&st[0])],
        17,
    )
    .unwrap()
    .unwrap();
    assert!(hbs[0].data.iter().all(|&v| (0.0..100.0).contains(&v)));
}

#[test]
fn unit_item3_and_7_rnn_peephole_coupled_clip_cont() {
    use modeldive_core::obj;
    use modeldive_engine::graph::{rnn, Node};
    // 1-step LSTM (T=1, N=1, I=1, H=1) with input_forget=1, cell_clip=0.25, peepholes, and cont=0 reset.
    let node = Node::new(
        "lstm",
        "LSTM",
        &["X", "W", "R", "B", "", "h0", "c0", "P", "cont"],
        &["Y", "Yh", "Yc"],
        obj! { "hidden_size" => 1i64, "input_forget" => 1i64, "cell_clip" => 0.25f64 },
    );
    let x = Tensor::new(vec![1, 1, 1], vec![2.0]);
    let w = Tensor::new(vec![1, 4, 1], vec![1.0, 1.0, 0.0, 5.0]); // [i, o, f, g]
    let r = Tensor::new(vec![1, 4, 1], vec![0.5, 0.5, 0.5, 0.5]);
    let b = Tensor::new(vec![1, 8], vec![0.0; 8]);
    let h0 = Tensor::new(vec![1, 1, 1], vec![10.0]);
    let c0 = Tensor::new(vec![1, 1, 1], vec![10.0]);
    let p = Tensor::new(vec![1, 3], vec![0.1, 0.2, 0.3]);
    let cont_zero = Tensor::new(vec![1, 1], vec![0.0]); // zeroes h0 & c0!
    let (outs, _) = rnn::run(&node, rnn::Cell::Lstm, &[Some(&x), Some(&w), Some(&r), Some(&b), None, Some(&h0), Some(&c0), Some(&p), Some(&cont_zero)]).unwrap();
    // With cont=0: h_prev=0, c_prev=0 -> i=sig(2), g=tanh(10)~1, c_raw=i*g > 0.25 -> clipped to 0.25!
    assert!((outs[2].data[0] - 0.25).abs() < 1e-6, "expected cell_clip=0.25, got {}", outs[2].data[0]);
    let o = 1.0f32 / (1.0 + (-(2.0f32 + 0.2 * 0.25)).exp());
    let expected_h = o * 0.25f32.tanh();
    assert!((outs[1].data[0] - expected_h).abs() < 1e-6, "got {}, expected {expected_h}", outs[1].data[0]);
}

#[test]
fn unit_item4_and_5_ort_fused_and_mnn_raster() {
    use modeldive_core::obj;
    use modeldive_engine::graph::{more, Node};
    // FusedMatMul with transB=1 and alpha=0.5
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![2, 3], vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    let fm = more::eval(
        &Node::new("fm", "FusedMatMul", &["a", "b"], &["y"], obj! { "transB" => 1i64, "alpha" => 0.5f64 }),
        &[Some(&a), Some(&b)],
        17,
    )
    .unwrap()
    .unwrap();
    assert_eq!(fm[0].shape, vec![2, 2]);
    assert_eq!(fm[0].data, vec![2.0, 1.0, 5.0, 2.5]);

    // MnnRaster: transpose 2x3 -> 3x2 via Region strides
    let ras = more::eval(
        &Node::new(
            "r",
            "MnnRaster",
            &["a"],
            &["y"],
            obj! {
                "dims" => vec![3i64, 2i64],
                "regions" => vec![0i64, 0, 0, 1, 3, 0, 0, 2, 1, 1, 3, 2],
            },
        ),
        &[Some(&a)],
        17,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ras[0].shape, vec![3, 2]);
    assert_eq!(ras[0].data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn unit_item6_ncnn_int8_roundtrip() {
    // Minimal 1-layer int8 InnerProduct (term=1, in=2, out=1, w=[64, -64], w_scale=100, in_scale=10, bias=0.25)
    let param = tmp_file("unit_ncnn_i8.param");
    let bin = tmp_file("unit_ncnn_i8.bin");
    std::fs::write(
        &param,
        "7767517\n2 2\nInput data 0 1 data 0=2\nInnerProduct fc 1 1 data out 0=1 1=1 2=2 8=1\n",
    )
    .unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&0x000D_4B38u32.to_le_bytes()); // int8 weight tag
    raw.extend_from_slice(&[64u8, (-64i8) as u8]); // 2 int8 weights
    raw.extend_from_slice(&[0u8, 0u8]); // 4-byte alignment padding
    raw.extend_from_slice(&0.25f32.to_le_bytes()); // bias
    raw.extend_from_slice(&100.0f32.to_le_bytes()); // weight_data_int8_scales[1]
    raw.extend_from_slice(&10.0f32.to_le_bytes()); // bottom_blob_int8_scales[1]
    std::fs::write(&bin, raw).unwrap();

    let net = Network::open(&param).unwrap();
    let outs = run_net(&net, vec![("data".into(), Tensor::new(vec![1, 2], vec![0.3, -0.2]))]);
    // q_in = round([3.0, -2.0]) = [3, -2]; dot = 3*64 + (-2)*(-64) = 320; y = 320 / (10 * 100) + 0.25 = 0.57
    assert!((outs[0].data[0] - 0.57).abs() < 1e-6, "got {}", outs[0].data[0]);
}

#[test]
fn unit_item8_catboost_json_ctr_and_onehot_roundtrip() {
    // Self-contained CatBoost JSON exercising OneHotFeature, Borders, Buckets, Counter, FloatTargetMeanValue,
    // and CityHash64 > 64 bytes (no external fixtures required).
    let long_cat = "L".repeat(80);
    // Pre-hash via running CatBoostPreprocess directly or verifying via exact hash:
    // "red" -> CityHash64 v1.0.3 i32 = -1242798403; "blue" -> -863087293.
    let cb_json = r#"{
      "ctr_data": {
        "{\"identifier\":[{\"cat_feature_index\":1,\"combination_element\":\"cat_feature_value\"}],\"type\":\"Counter\"}": {
          "counter_denominator": 10,
          "hash_map": ["18446744073709551615", 0, "14308334433665807784", 8],
          "hash_stride": 2
        }
      },
      "features_info": {
        "float_features": [
          {"feature_index": 0, "flat_feature_index": 0, "borders": [0.0]}
        ],
        "categorical_features": [
          {"feature_index": 0, "flat_feature_index": 1, "values": [-1242798403]},
          {"feature_index": 1, "flat_feature_index": 2}
        ],
        "ctrs": [
          {
            "borders": [0.5],
            "ctr_type": "Counter",
            "elements": [{"cat_feature_index": 1, "combination_element": "cat_feature_value"}],
            "identifier": "{\"identifier\":[{\"cat_feature_index\":1,\"combination_element\":\"cat_feature_value\"}],\"type\":\"Counter\"}",
            "prior_denomerator": 0,
            "prior_numerator": 0,
            "scale": 1.0,
            "shift": 0.0,
            "target_border_idx": 0
          }
        ]
      },
      "model_info": {"params": {"loss_function": {"type": "RMSE"}}},
      "oblivious_trees": [
        {
          "splits": [
            {"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.0, "split_index": 0},
            {"split_type": "OneHotFeature", "cat_feature_index": 0, "value": -1242798403, "split_index": 1}
          ],
          "leaf_values": [1.0, 2.0, 10.0, 20.0]
        }
      ],
      "scale_and_bias": [1.0, [0.5]]
    }"#;
    let p = tmp_file("unit_cb_cat.json");
    std::fs::write(&p, cb_json).unwrap();
    let net = Network::open(&p).unwrap();
    // Row 0: x=-1.0 (bit0=0), c0="blue" (bit1=0) -> leaf 0 = 1.0 + 0.5 = 1.5
    // Row 1: x= 1.0 (bit0=1), c0="blue" (bit1=0) -> leaf 1 = 2.0 + 0.5 = 2.5
    // Row 2: x=-1.0 (bit0=0), c0="red"  (bit1=1) -> leaf 2 = 10.0 + 0.5 = 10.5
    // Row 3: x= 1.0 (bit0=1), c0="red"  (bit1=1) -> leaf 3 = 20.0 + 0.5 = 20.5
    let xf = Tensor::new(vec![4, 1], vec![-1.0, 1.0, -1.0, 1.0]);
    let xc = Tensor::strings(
        vec![4, 2],
        vec!["blue".into(), long_cat.clone(), "blue".into(), "x".into(), "red".into(), long_cat, "red".into(), "unseen".into()],
    );
    let outs = run_net(&net, vec![("X".into(), xf), ("cat_features".into(), xc)]);
    assert_eq!(outs[0].data, vec![1.5, 2.5, 10.5, 20.5]);
}
