//! Track 2 (`final_edges_fmt`) integration & parity tests covering ALL 7 remaining
//! non-bio format/container edges:
//! 1. Orbax OCDBT B-tree values (manifest.ocdbt + d/ + Zstd + Zarr v2/v3)
//! 2. Legacy pre-0.4 tar-based PyTorch checkpoints (storages/tensors/pickle + strided views)
//! 3. HDF5 Extensible Array super blocks (EASB), Blosc (filter 32001), and SZIP (filter 4)
//! 4. Big-endian GGUF decoding (FUGG + GGUF --bigendian, scalar + quant block byte-swapping)
//! 5. ONNX text format (.onnxtxt textual DSL & .textproto protobuf text format)
//! 6. CatBoost text (BoW, NaiveBayes, BM25) & embedding (LDA, KNN) estimated features
//! 7. ExecuTorch hardware delegate blobs (XnnpackBackend, CoreMLBackend, VulkanBackend)

use modeldive_core::{Json, Source};
use modeldive_engine::graph::{Flow, Network, Tensor};
use std::path::Path;

fn fixtures_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_fmt/fixtures")
}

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

fn read_raw_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn read_source_tensor(src: &dyn Source, name: &str) -> Vec<f32> {
    let idx = src
        .tensors()
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("tensor '{name}' not found in {:?}", src.tensors().iter().map(|t| &t.name).collect::<Vec<_>>()));
    let n = src.tensors()[idx].numel();
    src.read_range(name, 0, n).unwrap_or_else(|e| panic!("read_range('{name}'): {e}"))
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

// ============================================================================
// Edge 1: Orbax OCDBT B-tree values (real Orbax 0.12.9 + multi-level + spec-exact)
// ============================================================================

#[test]
fn parity_edge1_orbax_ocdbt() {
    let dir = fixtures_dir();
    if !dir.join("orbax_real.json").exists() {
        return;
    }

    // 1A: Real Orbax 0.12.9 + TensorStore 0.1.86 OCDBT checkpoint
    let src = modeldive_core::open(&dir.join("orbax_real")).expect("open orbax_real");
    let gold = Json::parse(&std::fs::read_to_string(dir.join("orbax_real.json")).unwrap()).unwrap();
    let mut worst_real = 0.0f32;
    for (k, v) in gold.as_object().unwrap() {
        let tname = k.replace('.', "/");
        let got = read_source_tensor(src.as_ref(), &tname);
        let want = f32_vec(v);
        let err = max_abs_err(&got, &want);
        assert_eq!(err, 0.0, "orbax_real tensor '{tname}' mismatch: {err}");
        worst_real = worst_real.max(err);
    }

    // 1B: Multi-level TensorStore 0.1.86 OCDBT (height >= 2, Zarr v2 + Zarr v3, multi-chunk)
    let src_multi = modeldive_core::open(&dir.join("ocdbt_multi")).expect("open ocdbt_multi");
    let gold_multi = Json::parse(&std::fs::read_to_string(dir.join("ocdbt_multi.json")).unwrap()).unwrap();
    for (k, v) in gold_multi.as_object().unwrap() {
        let got = read_source_tensor(src_multi.as_ref(), k);
        let want = f32_vec(v);
        let err = max_abs_err(&got, &want);
        assert_eq!(err, 0.0, "ocdbt_multi tensor '{k}' mismatch: {err}");
    }

    // 1C: Independent spec-exact Python OCDBT + Zstd (mk_orbax.py: float32, bfloat16, int32, inline + indirect, height 1)
    let src_spec = modeldive_core::open(&dir.join("orbax_spec_bf16")).expect("open orbax_spec_bf16");
    let gold_spec = Json::parse(&std::fs::read_to_string(dir.join("orbax_spec_bf16.json")).unwrap()).unwrap();
    for (k, v) in gold_spec.as_object().unwrap() {
        let got = read_source_tensor(src_spec.as_ref(), k);
        let want = f32_vec(v);
        let err = max_abs_err(&got, &want);
        assert_eq!(err, 0.0, "orbax_spec_bf16 tensor '{k}' mismatch: {err}");
    }
    eprintln!("PARITY edge1_orbax_ocdbt: real={worst_real:.3e} multi=0.0 spec_bf16=0.0");
}

// ============================================================================
// Edge 2: Legacy pre-0.4 tar-based PyTorch checkpoints
// ============================================================================

#[test]
fn parity_edge2_pre04_tar_pytorch() {
    let dir = fixtures_dir();
    let tar_path = dir.join("pre04_legacy.tar");
    if !tar_path.exists() {
        return;
    }
    let src = modeldive_core::open(&tar_path).expect("open pre04_legacy.tar");
    assert_eq!(src.format(), "pytorch", "pre-0.4 tar must identify as pytorch, not generic archive");
    let gold = Json::parse(&std::fs::read_to_string(dir.join("pre04_legacy.json")).unwrap()).unwrap();
    let mut worst = 0.0f32;
    for (k, v) in gold.as_object().unwrap() {
        let got = read_source_tensor(src.as_ref(), k);
        let want = f32_vec(v);
        let err = max_abs_err(&got, &want);
        assert_eq!(err, 0.0, "pre04_legacy tensor '{k}' mismatch: {err}");
        worst = worst.max(err);
    }
    eprintln!("PARITY edge2_pre04_tar_pytorch: 5 tensors (incl. strided transposed view) max_err={worst:.3e}");
}

// ============================================================================
// Edge 3: HDF5 EASB (unpaged + paged), Blosc (filter 32001), SZIP (filter 4)
// ============================================================================

#[test]
fn parity_edge3_hdf5_easb_blosc_szip() {
    let dir = fixtures_dir();
    if !dir.join("easb_unpaged.h5").exists() {
        return;
    }

    // 3A: Real h5py 3.16.0 Extensible Array Super Blocks (unpaged + paged, plain + deflate + 2D)
    let src_u = modeldive_core::open(&dir.join("easb_unpaged.h5")).expect("open easb_unpaged.h5");
    for (ds, f32_file) in [
        ("plain_1d", "easb_plain_1d.f32"),
        ("deflate_1d", "easb_deflate_1d.f32"),
        ("mat_2d", "easb_mat_2d.f32"),
    ] {
        let got = read_source_tensor(src_u.as_ref(), ds);
        let want = read_raw_f32(&dir.join(f32_file));
        assert_eq!(max_abs_err(&got, &want), 0.0, "EASB unpaged '{ds}' mismatch");
    }
    let src_p = modeldive_core::open(&dir.join("easb_paged.h5")).expect("open easb_paged.h5");
    for (ds, f32_file) in [
        ("paged_plain", "easb_paged_plain.f32"),
        ("paged_deflate", "easb_paged_deflate.f32"),
    ] {
        let got = read_source_tensor(src_p.as_ref(), ds);
        let want = read_raw_f32(&dir.join(f32_file));
        assert_eq!(max_abs_err(&got, &want), 0.0, "EASB paged '{ds}' mismatch");
    }

    // 3B: Real PyTables 3.10.1 / libblosc 1.21.3 HDF5 filter 32001 (31 datasets!)
    let src_b = modeldive_core::open(&dir.join("blosc_all.h5")).expect("open blosc_all.h5");
    let gold_b = Json::parse(&std::fs::read_to_string(dir.join("blosc_all.json")).unwrap()).unwrap();
    let mut blosc_checked = 0usize;
    for (k, v) in gold_b.as_object().unwrap() {
        let got = read_source_tensor(src_b.as_ref(), k);
        let want = f32_vec(v);
        assert_eq!(max_abs_err(&got, &want), 0.0, "HDF5 Blosc dataset '{k}' mismatch");
        blosc_checked += 1;
    }
    assert!(blosc_checked >= 31);

    // 3C: Real libsz.2.dylib (libaec) SZIP filter 4 — raw byte-exact vectors AND real HDF5 filter-4 file!
    let vecs = Json::parse(&std::fs::read_to_string(dir.join("szip_vectors.json")).unwrap()).unwrap();
    let mut szip_vecs_checked = 0usize;
    for (name, obj) in vecs.as_object().unwrap() {
        let mask = obj.get("mask").unwrap().as_i64().unwrap() as u32;
        let bpp = obj.get("bpp").unwrap().as_i64().unwrap() as u32;
        let ppb = obj.get("ppb").unwrap().as_i64().unwrap() as u32;
        let pps = obj.get("pps").unwrap().as_i64().unwrap() as u32;
        let comp = decode_b64(obj.get("comp_b64").unwrap().as_str().unwrap());
        let want = decode_b64(obj.get("raw_b64").unwrap().as_str().unwrap());
        let got = modeldive_core::codec::szip::decompress_hdf5(&comp, &[mask, ppb, bpp, pps], want.len())
            .unwrap_or_else(|e| panic!("SZIP vector '{name}': {e}"));
        assert_eq!(got, want, "SZIP byte-exact mismatch on '{name}'");
        szip_vecs_checked += 1;
    }
    assert_eq!(szip_vecs_checked, 6);

    let src_sz = modeldive_core::open(&dir.join("szip_real.h5")).expect("open szip_real.h5");
    let gold_sz = Json::parse(&std::fs::read_to_string(dir.join("szip_real.json")).unwrap()).unwrap();
    for (k, v) in gold_sz.as_object().unwrap() {
        let got = read_source_tensor(src_sz.as_ref(), k);
        let want = f32_vec(v);
        assert_eq!(max_abs_err(&got, &want), 0.0, "HDF5 SZIP dataset '{k}' mismatch");
    }
    eprintln!("PARITY edge3_hdf5_easb_blosc_szip: EASB(5 ds)=0.0 Blosc({blosc_checked} ds)=0.0 SZIP(6 ds + 6 raw)=0.0");
}

// ============================================================================
// Edge 4: Big-endian GGUF decoding (FUGG + GGUF --bigendian)
// ============================================================================

#[test]
fn parity_edge4_big_endian_gguf() {
    let dir = fixtures_dir();
    let le_path = dir.join("gguf_le.gguf");
    if !le_path.exists() {
        return;
    }
    let src_le = modeldive_core::open(&le_path).expect("open gguf_le.gguf");
    let src_fugg = modeldive_core::open(&dir.join("gguf_be_fugg.gguf")).expect("open gguf_be_fugg.gguf");
    let src_llama = modeldive_core::open(&dir.join("gguf_be_llama.gguf")).expect("open gguf_be_llama.gguf");

    for (label, be) in [("FUGG", src_fugg.as_ref()), ("GGUF-BE", src_llama.as_ref())] {
        assert_eq!(be.format(), "gguf");
        assert_eq!(be.metadata().get("gguf.endianness").and_then(Json::as_str), Some("big"));
        assert_eq!(be.metadata().get("general.architecture").and_then(Json::as_str), Some("llama"));
        assert_eq!(be.metadata().get("general.name").and_then(Json::as_str), Some("be-parity-model"));
        assert_eq!(be.metadata().get("llama.block_count").and_then(Json::as_i64), Some(2));
        assert_eq!(be.tensors().len(), src_le.tensors().len());
        for i in 0..src_le.tensors().len() {
            let tname = &src_le.tensors()[i].name;
            let n = src_le.tensors()[i].numel();
            let want = src_le.read_range(tname, 0, n).unwrap();
            let got = be.read_range(tname, 0, n).unwrap_or_else(|e| panic!("{label} read_range('{tname}'): {e}"));
            assert_eq!(max_abs_err(&got, &want), 0.0, "{label} full mismatch on '{tname}'");
            // Also test non-zero offset partial slice via read_range!
            if n >= 8 {
                let want_sub = src_le.read_range(tname, 3, 5).unwrap();
                let got_sub = be.read_range(tname, 3, 5).unwrap();
                assert_eq!(max_abs_err(&got_sub, &want_sub), 0.0, "{label} slice mismatch on '{tname}'");
            }
        }
    }
    eprintln!("PARITY edge4_big_endian_gguf: FUGG + GGUF-BE across {} scalar+quant tensors max_err=0.0", src_le.tensors().len());
}

// ============================================================================
// Edge 5: ONNX text format (.onnxtxt DSL + .textproto)
// ============================================================================

#[test]
fn parity_edge5_onnx_text() {
    let dir = fixtures_dir();
    if !dir.join("onnx_text.json").exists() {
        return;
    }
    let gold = Json::parse(&std::fs::read_to_string(dir.join("onnx_text.json")).unwrap()).unwrap();
    let x = f32_vec(gold.get("x").unwrap());
    let y_ort = f32_vec(gold.get("y").unwrap());

    let net_bin = Network::open(&dir.join("onnx_bin.onnx")).expect("open onnx_bin.onnx");
    let net_tp = Network::open(&dir.join("onnx_proto.textproto")).expect("open onnx_proto.textproto");
    let net_dsl = Network::open(&dir.join("onnx_dsl.onnxtxt")).expect("open onnx_dsl.onnxtxt");

    let y_bin = run_net(&net_bin, vec![("X".into(), Tensor::new(vec![1, 2, 4, 4], x.clone()))])[0].data.clone();
    let y_tp = run_net(&net_tp, vec![("X".into(), Tensor::new(vec![1, 2, 4, 4], x.clone()))])[0].data.clone();
    let y_dsl = run_net(&net_dsl, vec![("X".into(), Tensor::new(vec![1, 2, 4, 4], x))])[0].data.clone();

    let err_tp_bin = max_abs_err(&y_tp, &y_bin);
    let err_dsl_bin = max_abs_err(&y_dsl, &y_bin);
    let err_tp_ort = max_abs_err(&y_tp, &y_ort);
    let err_dsl_ort = max_abs_err(&y_dsl, &y_ort);

    assert!(err_tp_bin <= 1e-6, "textproto vs binary onnx err={err_tp_bin}");
    assert!(err_dsl_bin <= 1e-6, "onnxtxt DSL vs binary onnx err={err_dsl_bin}");
    assert!(err_tp_ort <= 1e-6, "textproto vs ORT err={err_tp_ort}");
    assert!(err_dsl_ort <= 1e-6, "onnxtxt DSL vs ORT err={err_dsl_ort}");
    eprintln!("PARITY edge5_onnx_text: textproto_vs_bin={err_tp_bin:.3e} dsl_vs_bin={err_dsl_bin:.3e} vs_ORT={err_tp_ort:.3e}");
}

// ============================================================================
// Edge 6: CatBoost text (BoW, NaiveBayes, BM25) & embedding (LDA, KNN)
// ============================================================================

#[test]
fn parity_edge6_catboost_text_embedding() {
    let dir = fixtures_dir();
    if !dir.join("catboost_gold.json").exists() {
        return;
    }
    let gold = Json::parse(&std::fs::read_to_string(dir.join("catboost_gold.json")).unwrap()).unwrap();

    // 6a: Text models (BoW, NaiveBayes, BM25, Combined)
    for key in ["bow", "nb", "bm25", "all"] {
        let g = gold.get(&format!("txt_{key}")).unwrap();
        let floats = f32_vec(g.get("floats").unwrap());
        let texts: Vec<String> = g.get("texts").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let want = f32_vec(g.get("probs").unwrap());
        let n = texts.len();
        let net = Network::open(&dir.join(format!("cb_txt_{key}.cbm"))).unwrap_or_else(|e| panic!("open cb_txt_{key}: {e}"));
        let outs = run_net(
            &net,
            vec![
                ("X".into(), Tensor::new(vec![n, 1], floats)),
                ("text_features".into(), Tensor::strings(vec![n, 1], texts)),
            ],
        );
        let err = max_abs_err(&outs[1].data, &want);
        assert!(err < 1e-5, "CatBoost text '{key}' max_err={err}");
        eprintln!("PARITY edge6_catboost txt_{key}: max_err={err:.3e}");
    }

    // 6b: Binary embedding (KNN + LDA)
    {
        let g = gold.get("emb_cls").unwrap();
        let floats = f32_vec(g.get("floats").unwrap());
        let embs = f32_vec(g.get("embs").unwrap());
        let want = f32_vec(g.get("probs").unwrap());
        let n = floats.len();
        let net = Network::open(&dir.join("cb_emb_cls.cbm")).expect("open cb_emb_cls.cbm");
        let outs = run_net(
            &net,
            vec![
                ("X".into(), Tensor::new(vec![n, 1], floats)),
                ("embedding_features".into(), Tensor::new(vec![n, 4], embs)),
            ],
        );
        let err = max_abs_err(&outs[1].data, &want);
        assert!(err < 1e-5, "CatBoost emb_cls max_err={err}");
        eprintln!("PARITY edge6_catboost emb_cls: max_err={err:.3e}");
    }

    // 6c: 3-class MultiClass embedding (KNN + LDA)
    {
        let g = gold.get("emb_3cls").unwrap();
        let embs = f32_vec(g.get("embs").unwrap());
        let want = f32_vec(g.get("probs").unwrap());
        let n = embs.len() / 4;
        let net = Network::open(&dir.join("cb_emb_3cls.cbm")).expect("open cb_emb_3cls.cbm");
        let outs = run_net(&net, vec![("embedding_features".into(), Tensor::new(vec![n, 4], embs))]);
        let err = max_abs_err(&outs[1].data, &want);
        assert!(err < 1e-5, "CatBoost emb_3cls max_err={err}");
        eprintln!("PARITY edge6_catboost emb_3cls: max_err={err:.3e}");
    }

    // 6d: Regression embedding (KNN mean + LDA)
    {
        let g = gold.get("emb_reg").unwrap();
        let embs = f32_vec(g.get("embs").unwrap());
        let want = f32_vec(g.get("preds").unwrap());
        let n = want.len();
        let net = Network::open(&dir.join("cb_emb_reg.cbm")).expect("open cb_emb_reg.cbm");
        let outs = run_net(&net, vec![("embedding_features".into(), Tensor::new(vec![n, 4], embs))]);
        let err = max_abs_err(&outs[0].data, &want);
        assert!(err < 1e-5, "CatBoost emb_reg max_err={err}");
        eprintln!("PARITY edge6_catboost emb_reg: max_err={err:.3e}");
    }

    // 6e: Full 3-class MultiClass combo (float + cat + CTR + text + embedding ALL TOGETHER!)
    {
        let g = gold.get("combo_all").unwrap();
        let floats = f32_vec(g.get("floats").unwrap());
        let cats: Vec<String> = g.get("cats").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let texts: Vec<String> = g.get("texts").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let embs = f32_vec(g.get("embs").unwrap());
        let want = f32_vec(g.get("probs").unwrap());
        let n = floats.len();
        let net = Network::open(&dir.join("cb_combo_all.cbm")).expect("open cb_combo_all.cbm");
        let outs = run_net(
            &net,
            vec![
                ("X".into(), Tensor::new(vec![n, 1], floats)),
                ("cat_features".into(), Tensor::strings(vec![n, 1], cats)),
                ("text_features".into(), Tensor::strings(vec![n, 1], texts)),
                ("embedding_features".into(), Tensor::new(vec![n, 4], embs)),
            ],
        );
        let err = max_abs_err(&outs[1].data, &want);
        assert!(err < 1e-5, "CatBoost combo_all max_err={err}");
        eprintln!("PARITY edge6_catboost combo_all (float+cat+CTR+text+emb 3-class): max_err={err:.3e}");
    }
}

// ============================================================================
// Edge 7: ExecuTorch hardware delegate blobs (XnnpackBackend, CoreMLBackend, VulkanBackend)
// ============================================================================

#[test]
fn parity_edge7_executorch_delegates() {
    let dir = fixtures_dir();
    if !dir.join("et_xnnpack_cnn.pte").exists() {
        return;
    }

    // 7A: XnnpackBackend CNN (Transpose + Conv2d(fused ReLU) + DepthwiseConv2d + MaxPool + GlobalAvgPool + Reshape + FC + HardSwish + Add + Softmax)
    let xnn_src = modeldive_core::open(&dir.join("et_xnnpack_cnn.pte")).expect("open et_xnnpack_cnn.pte");
    let xnn_meta = xnn_src.metadata();
    let xnn_del = &xnn_meta.at(&["execution_plans"]).unwrap().as_array().unwrap()[0]
        .get("delegates").unwrap().as_array().unwrap()[0];
    assert_eq!(xnn_del.get("backend").and_then(Json::as_str), Some("XnnpackBackend"));
    assert_eq!(xnn_del.get("lowered").and_then(Json::as_bool), Some(true));
    assert_eq!(xnn_del.get("xnodes").and_then(Json::as_i64), Some(10));

    let xnn_gold = Json::parse(&std::fs::read_to_string(dir.join("et_xnnpack_cnn.json")).unwrap()).unwrap();
    let x = f32_vec(xnn_gold.get("x").unwrap());
    let y_want = f32_vec(xnn_gold.get("y").unwrap());
    let net_xnn = Network::open(&dir.join("et_xnnpack_cnn.pte")).expect("Network::open et_xnnpack_cnn.pte");
    let y_got = run_net(&net_xnn, vec![("input_0".into(), Tensor::new(vec![1, 2, 6, 6], x))])[0].data.clone();
    let err_xnn = max_abs_err(&y_got, &y_want);
    assert!(err_xnn < 1e-6, "ExecuTorch XnnpackBackend CNN max_err={err_xnn}");

    // 7B: CoreMLBackend MLP (real coremltools 9.0 .mlmodel embedded inside DelegateCall)
    let cml_src = modeldive_core::open(&dir.join("et_coreml_mlp.pte")).expect("open et_coreml_mlp.pte");
    let cml_meta = cml_src.metadata();
    let cml_del = &cml_meta.at(&["execution_plans"]).unwrap().as_array().unwrap()[0]
        .get("delegates").unwrap().as_array().unwrap()[0];
    assert_eq!(cml_del.get("backend").and_then(Json::as_str), Some("CoreMLBackend"));
    assert_eq!(cml_del.get("lowered").and_then(Json::as_bool), Some(true));
    assert_eq!(cml_del.get("coreml_kind").and_then(Json::as_str), Some("neuralNetwork"));

    let cml_gold = Json::parse(&std::fs::read_to_string(dir.join("et_coreml_mlp.json")).unwrap()).unwrap();
    let cx = f32_vec(cml_gold.get("x").unwrap());
    let cy_want = f32_vec(cml_gold.get("y").unwrap());
    let net_cml = Network::open(&dir.join("et_coreml_mlp.pte")).expect("Network::open et_coreml_mlp.pte");
    let cy_got = run_net(&net_cml, vec![("input_0".into(), Tensor::new(vec![1, 4], cx))])[0].data.clone();
    let err_cml = max_abs_err(&cy_got, &cy_want);
    assert!(err_cml < 1e-6, "ExecuTorch CoreMLBackend MLP max_err={err_cml}");

    // 7C: VulkanBackend structured compile_specs + SPIR-V 1.5 header inspection
    let vk_src = modeldive_core::open(&dir.join("et_vulkan_inspect.pte")).expect("open et_vulkan_inspect.pte");
    let vk_meta = vk_src.metadata();
    let vk_del = &vk_meta.at(&["execution_plans"]).unwrap().as_array().unwrap()[0]
        .get("delegates").unwrap().as_array().unwrap()[0];
    assert_eq!(vk_del.get("backend").and_then(Json::as_str), Some("VulkanBackend"));
    assert_eq!(vk_del.get("spirv_modules").and_then(Json::as_i64), Some(2));
    assert_eq!(vk_del.get("spirv_version").and_then(Json::as_str), Some("1.5"));
    assert_eq!(vk_del.get("spirv_id_bound").and_then(Json::as_i64), Some(64));
    let specs = vk_del.get("compile_specs").unwrap().as_array().unwrap();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].get("key").and_then(Json::as_str), Some("storage_type_override"));
    assert_eq!(specs[0].get("value").and_then(Json::as_str), Some("TEXTURE_3D"));
    assert_eq!(specs[1].get("key").and_then(Json::as_str), Some("fp16_inference"));
    assert_eq!(specs[1].get("value").and_then(Json::as_i64), Some(1));

    eprintln!("PARITY edge7_executorch_delegates: XNNPACK_CNN={err_xnn:.3e} CoreML_MLP={err_cml:.3e} Vulkan_SPIRV=2x_v1.5");
}

// ============================================================================
// Self-contained unit tests (no external scratch fixtures required)
// ============================================================================

#[test]
fn unit_edge5_onnxtxt_inline_roundtrip() {
    let text = r#"
ir_version: 9
opset_import { domain: "" version: 17 }
graph {
  name: "unit_mlp"
  input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 3 } } } } }
  output { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  initializer { name: "w" data_type: 1 dims: 3 dims: 2 float_data: 1.0 float_data: -1.0 float_data: 2.0 float_data: 0.5 float_data: -0.5 float_data: 3.0 }
  initializer { name: "b" data_type: 1 dims: 2 float_data: 0.25 float_data: -0.75 }
  node { op_type: "MatMul" input: "x" input: "w" output: "mm" }
  node { op_type: "Add" input: "mm" input: "b" output: "pre" }
  node { op_type: "Relu" input: "pre" output: "y" }
}
"#;
    let p = std::env::temp_dir().join(format!("modeldive_unit_onnxtxt_{}.onnxtxt", std::process::id()));
    std::fs::write(&p, text).unwrap();
    let net = Network::open(&p).expect("open unit onnxtxt");
    let _ = std::fs::remove_file(&p);
    let y = run_net(&net, vec![("x".into(), Tensor::new(vec![1, 3], vec![2.0, -1.0, 4.0]))])[0].data.clone();
    // [2, -1, 4] @ [[1,-1],[2,0.5],[-0.5,3]] + [0.25,-0.75] = [2-2-2+0.25, -2-0.5+12-0.75] = [-1.75, 8.75] -> Relu -> [0.0, 8.75]
    assert_eq!(max_abs_err(&y, &[0.0, 8.75]), 0.0);
}

#[test]
fn unit_edge6_catboost_json_text_and_embedding() {
    // Self-contained CatBoost JSON model exercising both BoW text and LDA embedding estimated features!
    let json_model = r#"{
      "model_info": { "params": { "loss_function": { "type": "RMSE" } } },
      "features_info": {
        "float_features": [{ "feature_index": 0, "flat_feature_index": 0, "borders": [0.0] }],
        "text_features": [{ "feature_index": 0, "flat_feature_index": 1 }],
        "embedding_features": [{ "feature_index": 0, "flat_feature_index": 2, "dimension": 2 }],
        "estimated_features": [
          { "source_feature_type": "Text", "source_feature_index": 0, "calcer_id": "t0", "local_index": 0, "borders": [0.5] },
          { "source_feature_type": "Embedding", "source_feature_index": 0, "calcer_id": "e0", "local_index": 0, "borders": [1.0] }
        ]
      },
      "text_processing": {
        "tokenizers": [{ "lowercasing": 1, "delimiter": " ", "skip_empty": 1 }],
        "dictionaries": [{ "gram_order": 1, "unigrams": { "magic": 0 } }],
        "calcers": [{ "id": "t0", "kind": "BoW", "tokenizer_index": 0, "dictionary_index": 0, "active": [0] }]
      },
      "embedding_processing": {
        "calcers": [{ "id": "e0", "kind": "LDA", "dim": 2, "proj_dim": 1, "proj": [1.0, 2.0] }]
      },
      "oblivious_trees": [{
        "splits": [
          { "split_index": 1 },
          { "split_index": 2 }
        ],
        "leaf_values": [1.0, 10.0, 100.0, 1000.0]
      }],
      "scale_and_bias": [1.0, [0.5]]
    }"#;
    let p = std::env::temp_dir().join(format!("modeldive_unit_cb_est_{}.json", std::process::id()));
    std::fs::write(&p, json_model).unwrap();
    let net = Network::open(&p).expect("open unit CatBoost JSON");
    let _ = std::fs::remove_file(&p);
    // Row 0: text="no match" (bow=0 <=0.5 -> bit0=0), emb=[0,0] (dot=0 <=1 -> bit1=0) => leaf 0 = 1.0 + 0.5 = 1.5
    // Row 1: text="MAGIC word" (bow=1 >0.5 -> bit0=1), emb=[0,0] (dot=0 <=1 -> bit1=0) => leaf 1 = 10.0 + 0.5 = 10.5
    // Row 2: text="other" (bow=0 -> bit0=0), emb=[1,1] (dot=3 >1 -> bit1=1) => leaf 2 = 100.0 + 0.5 = 100.5
    // Row 3: text="magic" (bow=1 -> bit0=1), emb=[0,1] (dot=2 >1 -> bit1=1) => leaf 3 = 1000.0 + 0.5 = 1000.5
    let out = run_net(
        &net,
        vec![
            ("X".into(), Tensor::new(vec![4, 1], vec![0.0; 4])),
            ("text_features".into(), Tensor::strings(vec![4, 1], vec!["no match".into(), "MAGIC word".into(), "other".into(), "magic".into()])),
            ("embedding_features".into(), Tensor::new(vec![4, 2], vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])),
        ],
    );
    assert_eq!(max_abs_err(&out[0].data, &[1.5, 10.5, 100.5, 1000.5]), 0.0);
}
