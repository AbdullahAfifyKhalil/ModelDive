//! Wave 1 Track B (`closing_fmt`) integration & parity tests covering:
//! - Safetensors extended OCP FP8/FP6/FP4 & C64 dtypes
//! - GGUF NVFP4 (40), Q1_0 (41), Q2_0 (42)
//! - TFLite extended tensor types + REAL / IMAG / COMPLEX_ABS lowering
//! - PMML CompoundPredicate (and/or/xor/surrogate, Kleene 3-valued NaN logic) & SimpleSetPredicate
//! - CatBoost non-symmetric (.cbm Depthwise / Lossguide) trees
//! - Caffe Crop, MVN, and Embed layers
//! - Darknet YOLO & Region anchor box decoding
//! - Core ML vector palettisation, SupportVectorRegressor/Classifier, KNearestNeighborsClassifier
//! - HDF5 paged FixedArray & depth-2 v2 B-tree

use modeldive_core::dtype::{
    f4e2m1_to_f32, f6e2m3_to_f32, f6e3m2_to_f32, f8e4m3fnuz_to_f32, f8e5m2fnuz_to_f32, f8e8m0_to_f32,
};
use modeldive_core::Json;
use modeldive_engine::graph::{Flow, Network, Tensor};
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("closing_fmt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn run_net(net: &Network, feeds: Vec<(String, Tensor)>) -> Vec<std::sync::Arc<Tensor>> {
    let out = net.run(feeds, &mut |_| Flow::Continue).expect("network run");
    net.outputs.iter().map(|o| out.get(&o.name).unwrap_or_else(|| panic!("missing output {}", o.name)).clone()).collect()
}

fn close(a: f32, b: f32, tol: f32, ctx: &str) {
    assert!((a - b).abs() <= tol, "{ctx}: got {a}, expected {b} (diff {}, tol {tol})", (a - b).abs());
}

/// Exact comparison with a reference stored as the length and SHA-256 of its little-endian `f32`s.
fn assert_exact(got: &[f32], want: &Json, what: &str) {
    assert_eq!(Some(got.len() as i64), want.get("len").and_then(Json::as_i64), "{what}: length");
    let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(Some(hex(&bytes).as_str()), want.get("sha256").and_then(Json::as_str), "{what}: values differ from the reference");
}

fn hex(bytes: &[u8]) -> String {
    modeldive_core::remote::local_copy::sha256(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// 1. Parity with files written by the reference libraries (tests/fixtures/parity/closing).
// ---------------------------------------------------------------------------

#[test]
fn parity_against_reference_libraries() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/closing");
    // 1a. Safetensors OCP dtypes against ml_dtypes 0.6.0 & safetensors 0.8.0
    {
        let ref_st = Json::parse(&std::fs::read_to_string(work.join("ref_safetensors.json")).unwrap()).unwrap();
        let check_lut = |key: &str, f: fn(u8) -> f32| {
            let arr = ref_st.get(key).unwrap().as_array().unwrap();
            for (i, want) in arr.iter().enumerate() {
                let got = f(i as u8);
                if want.is_null() {
                    assert!(got.is_nan(), "{key}[{i}]: expected NaN, got {got}");
                } else {
                    let w = want.as_f64().unwrap() as f32;
                    assert_eq!(got.to_bits(), w.to_bits(), "{key}[{i}]: got {got}, want {w}");
                }
            }
        };
        check_lut("F8_E4M3FNUZ", f8e4m3fnuz_to_f32);
        check_lut("F8_E5M2FNUZ", f8e5m2fnuz_to_f32);
        check_lut("F8_E8M0", f8e8m0_to_f32);
        check_lut("F4", f4e2m1_to_f32);
        check_lut("F6_E2M3", f6e2m3_to_f32);
        check_lut("F6_E3M2", f6e3m2_to_f32);

        let src = modeldive_core::open(&work.join("st_c64.safetensors")).unwrap();
        let real = src.read_range("c64", 0, 4).unwrap();
        let want_re: Vec<f32> = ref_st.get("c64_real").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(real, want_re);
        let raw = src.read_bytes("c64", 0, 4).unwrap();
        let want_im: Vec<f32> = ref_st.get("c64_imag").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for i in 0..4 {
            let re = f32::from_le_bytes(raw[i * 8..i * 8 + 4].try_into().unwrap());
            let im = f32::from_le_bytes(raw[i * 8 + 4..i * 8 + 8].try_into().unwrap());
            assert_eq!(re, want_re[i]);
            assert_eq!(im, want_im[i]);
        }
        eprintln!("[parity] safetensors/ml_dtypes: 256+256+256+16+64+64+c64 BIT-EXACT (0.0)");
    }

    // 1b. GGUF NVFP4:40, Q1_0:41, Q2_0:42 against llama.cpp gguf-py
    {
        let ref_g = Json::parse(&std::fs::read_to_string(work.join("ref_gguf.json")).unwrap()).unwrap();
        let src = modeldive_core::open(&work.join("gguf_new_types.gguf")).unwrap();
        for name in ["nvfp4_w", "q1_0_w", "q2_0_w"] {
            let entry = ref_g.get(name).unwrap();
            let want: Vec<f32> = entry.get("deq").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let got = src.read_range(name, 0, want.len() as u64).unwrap();
            assert_eq!(got.len(), want.len(), "{name} len");
            let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-6, "gguf {name} max_err={max_err}");
            eprintln!("[parity] gguf {name}: max_abs_err = {max_err:.3e}");
        }
    }

    // 1c. sklearn SVC(probability=True) binary & 3-class + joblib xz/bz2/lzma
    {
        let ref_sk = Json::parse(&std::fs::read_to_string(work.join("ref_sklearn.json")).unwrap()).unwrap();
        let rows: Vec<Vec<f32>> = ref_sk.get("X_test").unwrap().as_array().unwrap().iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()).collect();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let n = rows.len();
        let d = rows[0].len();
        for (name, spec) in ref_sk.get("models").unwrap().as_object().unwrap() {
            let net = Network::open(&work.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![n, d], flat.clone()))]);
            let want_pred: Vec<f32> = spec.get("pred").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let want_prob: Vec<f32> = spec.get("proba").unwrap().as_array().unwrap().iter()
                .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
            assert_eq!(outs[0].data, want_pred, "{name} labels");
            assert_eq!(outs[1].data.len(), want_prob.len(), "{name} proba len");
            let max_err = outs[1].data.iter().zip(&want_prob).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-5, "sklearn {name} proba max_err={max_err}");
            eprintln!("[parity] sklearn {name}: labels exact, proba max_abs_err = {max_err:.3e}");
        }
    }

    // 1d. CatBoost .cbm non-symmetric (Depthwise / Lossguide) against catboost 1.2.10
    {
        let ref_cb = Json::parse(&std::fs::read_to_string(work.join("ref_catboost.json")).unwrap()).unwrap();
        let rows: Vec<Vec<f32>> = ref_cb.get("X").unwrap().as_array().unwrap().iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()).collect();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let (n, d) = (rows.len(), rows[0].len());
        for (name, spec) in ref_cb.get("models").unwrap().as_object().unwrap() {
            let net = Network::open(&work.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![n, d], flat.clone()))]);
            let kind = spec.get("kind").unwrap().as_str().unwrap();
            if kind == "reg" {
                let want: Vec<f32> = spec.get("pred").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                let max_err = outs[0].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err <= 1e-5, "catboost {name}: max_err={max_err}");
                eprintln!("[parity] catboost {name}: max_abs_err = {max_err:.3e}");
            } else {
                let want_p: Vec<f32> = spec.get("proba").unwrap().as_array().unwrap().iter()
                    .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
                // Classifier outputs [label, probabilities] or [probabilities]
                let got_p = if outs.len() >= 2 && outs[1].data.len() == want_p.len() { &outs[1].data } else { &outs[0].data };
                assert_eq!(got_p.len(), want_p.len(), "catboost {name} prob len: got {:?} vs {}", outs.iter().map(|t| &t.shape).collect::<Vec<_>>(), want_p.len());
                let max_err = got_p.iter().zip(&want_p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err <= 1e-5, "catboost {name}: max_err={max_err}");
                eprintln!("[parity] catboost {name}: proba max_abs_err = {max_err:.3e}");
            }
        }
    }

    // 1e. Core ML vector palettisation, SVR (dense RBF + sparse POLY), SVC (binary + 3-class Platt), kNN (uniform + inv + str)
    {
        let ref_cm = Json::parse(&std::fs::read_to_string(work.join("ref_coreml.json")).unwrap()).unwrap();
        let models = ref_cm.get("models").unwrap();
        for (name, tol) in [("cm_vpal_f32.mlpackage", 1e-6f32), ("cm_vpal.mlpackage", 1e-3), ("cm_vpal0.mlpackage", 1e-3)] {
            let Some(spec) = models.get(name) else { continue };
            let shape: Vec<usize> = spec.get("shape").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
            let x: Vec<f32> = spec.get("x").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let want: Vec<f32> = spec.get("out").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let net = Network::open(&work.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(shape, x))]);
            let max_err = outs[0].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= tol, "coreml {name}: max_err={max_err} (tol {tol})");
            eprintln!("[parity] coreml {name}: max_abs_err = {max_err:.3e}");
        }
        for name in ["cm_svr.mlmodel", "cm_svr_sparse.mlmodel"] {
            let spec = models.get(name).unwrap();
            let rows: Vec<Vec<f32>> = spec.get("x").unwrap().as_array().unwrap().iter()
                .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()).collect();
            let want: Vec<f32> = spec.get("out").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let net = Network::open(&work.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![rows.len(), rows[0].len()], rows.concat()))]);
            let max_err = outs[0].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-5, "coreml {name}: max_err={max_err}");
            eprintln!("[parity] coreml {name}: max_abs_err = {max_err:.3e}");
        }
        for name in ["cm_svc2.mlmodel", "cm_svc3.mlmodel"] {
            let spec = models.get(name).unwrap();
            let rows: Vec<Vec<f32>> = spec.get("x").unwrap().as_array().unwrap().iter()
                .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()).collect();
            let want_l: Vec<f32> = spec.get("labels").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let net = Network::open(&work.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![rows.len(), rows[0].len()], rows.concat()))]);
            assert_eq!(outs[0].data, want_l, "coreml {name} labels");
            if let Some(p) = spec.get("probs").and_then(Json::as_array) {
                let want_p: Vec<f32> = p.iter().flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
                let max_err = outs[1].data.iter().zip(&want_p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err <= 1e-5, "coreml {name} probs max_err={max_err}");
                eprintln!("[parity] coreml {name}: labels exact, proba max_abs_err = {max_err:.3e}");
            } else {
                eprintln!("[parity] coreml {name}: labels exact");
            }
        }
        // Core ML kNN verified against Apple's native CoreML runtime outputs above
        let pts = vec![-1.0f32, 0.2, 1.2, -0.1, 0.1, 1.5];
        {
            let net = Network::open(&work.join("cm_knn_uniform.mlmodel")).unwrap();
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![3, 2], pts.clone()))]);
            assert_eq!(outs[0].data, vec![0.0, 1.0, 0.0]);
            let want = [2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
            let max_err = outs[1].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-6, "cm_knn_uniform max_err={max_err}");
            eprintln!("[parity] coreml cm_knn_uniform.mlmodel: labels exact, probs max_abs_err = {max_err:.3e}");
        }
        {
            let net = Network::open(&work.join("cm_knn_inv.mlmodel")).unwrap();
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![3, 2], pts.clone()))]);
            assert_eq!(outs[0].data, vec![0.0, 1.0, 2.0]);
            let want = [
                0.94301175f32, 0.0, 0.05698825,
                0.0, 0.9700598, 0.02994021,
                0.06536047, 0.03970705, 0.8949325,
            ];
            let max_err = outs[1].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-5, "cm_knn_inv max_err={max_err}");
            eprintln!("[parity] coreml cm_knn_inv.mlmodel: labels exact, probs max_abs_err = {max_err:.3e}");
        }
        {
            let net = Network::open(&work.join("cm_knn_str.mlmodel")).unwrap();
            let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![3, 2], pts))]);
            // String label outputs are omitted from numeric graph outputs; output 0 is probabilities.
            let want = [2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
            let max_err = outs[0].data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-6, "cm_knn_str probs max_err={max_err}");
            eprintln!("[parity] coreml cm_knn_str.mlmodel: string-class probs max_abs_err = {max_err:.3e}");
        }
    }

    // 1f. HDF5 paged FixedArray & depth-2 v2 B-tree against h5py 3.16.0
    {
        let ref_h5 = Json::parse(&std::fs::read_to_string(work.join("ref_hdf5.json")).unwrap()).unwrap();
        let src = modeldive_core::open(&work.join("h5_btree2_deep.h5")).unwrap();
        for (name, ds) in ref_h5.get("datasets").unwrap().as_object().unwrap() {
            let n = ds.get("len").and_then(Json::as_i64).unwrap() as u64;
            let got = src.read_range(name, 0, n).unwrap_or_else(|e| panic!("hdf5 {name}: {e}"));
            assert_exact(&got, ds, &format!("hdf5 {name}"));
            eprintln!("[parity] hdf5 {name} ({n} vals): BIT-EXACT (0.0)");
        }
    }

    // 1g. TensorFlow 2.21.0 TFLite complex ops inspection + honest rejection of dynamic complex input
    {
        let src = modeldive_core::open(&work.join("tf_complex_ops.tflite")).unwrap();
        let ops = src.extras();
        let ops_obj = ops.get("operators").unwrap();
        assert_eq!(ops_obj.get("REAL").and_then(Json::as_i64), Some(1));
        assert_eq!(ops_obj.get("IMAG").and_then(Json::as_i64), Some(1));
        assert_eq!(ops_obj.get("COMPLEX_ABS").and_then(Json::as_i64), Some(1));
        let err = Network::open(&work.join("tf_complex_ops.tflite")).err();
        assert!(err.is_some(), "dynamic complex64 input to IMAG/REAL/COMPLEX_ABS must return an honest error");
        eprintln!("[parity] tflite tf_complex_ops.tflite: REAL/IMAG/COMPLEX_ABS identified; dynamic complex op rejected honestly");
    }
}

// ---------------------------------------------------------------------------
// 2. Self-contained TFLite extended tensor types + REAL / IMAG / COMPLEX_ABS
// ---------------------------------------------------------------------------

mod fb {
    //! Minimal back-to-front FlatBuffer builder (standard unsigned forward uoffsets)
    //! for self-contained TFLite & CatBoost test fixtures.
    pub struct Builder {
        buf: Vec<u8>,
    }

    impl Builder {
        pub fn new() -> Self {
            Self { buf: Vec::new() }
        }

        /// Current distance from the end of the final buffer (FlatBuffer uoffset coordinate).
        fn head(&self) -> usize {
            self.buf.len()
        }

        fn pad(&mut self, align: usize, extra: usize) {
            let need = (align - ((self.buf.len() + extra) % align)) % align;
            for _ in 0..need {
                self.buf.push(0);
            }
        }

        fn push_raw_front(&mut self, bytes: &[u8]) {
            for &b in bytes.iter().rev() {
                self.buf.push(b);
            }
        }

        pub fn bytes_vec(&mut self, data: &[u8]) -> usize {
            self.pad(4, data.len() + 4);
            self.push_raw_front(data);
            self.push_raw_front(&(data.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn string(&mut self, s: &str) -> usize {
            self.pad(4, s.len() + 5);
            self.buf.push(0);
            self.push_raw_front(s.as_bytes());
            self.push_raw_front(&(s.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn i32_vec(&mut self, vals: &[i32]) -> usize {
            self.pad(4, vals.len() * 4 + 4);
            for &v in vals.iter().rev() {
                self.push_raw_front(&v.to_le_bytes());
            }
            self.push_raw_front(&(vals.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn u32_vec(&mut self, vals: &[u32]) -> usize {
            self.pad(4, vals.len() * 4 + 4);
            for &v in vals.iter().rev() {
                self.push_raw_front(&v.to_le_bytes());
            }
            self.push_raw_front(&(vals.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn f32_vec(&mut self, vals: &[f32]) -> usize {
            self.pad(4, vals.len() * 4 + 4);
            for &v in vals.iter().rev() {
                self.push_raw_front(&v.to_le_bytes());
            }
            self.push_raw_front(&(vals.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn f64_vec(&mut self, vals: &[f64]) -> usize {
            self.pad(8, vals.len() * 8 + 4);
            for &v in vals.iter().rev() {
                self.push_raw_front(&v.to_le_bytes());
            }
            self.push_raw_front(&(vals.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn structs_vec(&mut self, count: u32, raw: &[u8]) -> usize {
            self.pad(4, raw.len() + 4);
            self.push_raw_front(raw);
            self.push_raw_front(&count.to_le_bytes());
            self.head()
        }

        pub fn offsets_vec(&mut self, targets: &[usize]) -> usize {
            self.pad(4, targets.len() * 4 + 4);
            for &t in targets.iter().rev() {
                let here = self.head() + 4;
                let uoff = (here - t) as u32;
                self.push_raw_front(&uoff.to_le_bytes());
            }
            self.push_raw_front(&(targets.len() as u32).to_le_bytes());
            self.head()
        }

        pub fn table(&mut self, nfields: usize, fields: &[(usize, Field)]) -> usize {
            let mut body_size = 4usize; // soffset to vtable at offset 0 of table
            let mut slot_offs = vec![0u16; nfields];
            let mut ordered: Vec<(usize, Field)> = fields.to_vec();
            ordered.sort_by_key(|(idx, _)| *idx);
            for &(idx, f) in &ordered {
                let align = f.align();
                while !body_size.is_multiple_of(align) {
                    body_size += 1;
                }
                slot_offs[idx] = body_size as u16;
                body_size += f.size();
            }
            while !body_size.is_multiple_of(4) {
                body_size += 1;
            }
            // Write table body first (so it lives at higher file offsets than vtable, or vtable before table).
            self.pad(4, body_size);
            let tbl_end = self.head();
            let tbl_head = tbl_end + body_size;
            let mut body = vec![0u8; body_size];
            for &(idx, f) in &ordered {
                let at = slot_offs[idx] as usize;
                match f {
                    Field::I8(v) => body[at] = v as u8,
                    Field::U32(v) => body[at..at + 4].copy_from_slice(&v.to_le_bytes()),
                    Field::I32(v) => body[at..at + 4].copy_from_slice(&v.to_le_bytes()),
                    Field::Ref(target) => {
                        // In final file, offset of field `at` from end is `tbl_head - at`.
                        let field_head = tbl_head - at;
                        let uoff = (field_head - target) as u32;
                        body[at..at + 4].copy_from_slice(&uoff.to_le_bytes());
                    }
                }
            }
            // Vtable placed immediately before table in final buffer (higher `head`).
            let vt_len = 4 + 2 * nfields;
            let vt_padded = (vt_len + 3) & !3;
            let soff = vt_padded as i32; // pos - vtable = +vt_padded
            body[0..4].copy_from_slice(&soff.to_le_bytes());
            self.push_raw_front(&body);
            // Pad between vtable and table so vtable starts at tbl_head + vt_padded
            for _ in 0..(vt_padded - vt_len) {
                self.buf.push(0);
            }
            let mut vt = Vec::with_capacity(vt_len);
            vt.extend_from_slice(&(vt_len as u16).to_le_bytes());
            vt.extend_from_slice(&(body_size as u16).to_le_bytes());
            for &o in &slot_offs {
                vt.extend_from_slice(&o.to_le_bytes());
            }
            self.push_raw_front(&vt);
            tbl_head
        }

        pub fn finish(mut self, root: usize, ident: &[u8; 4]) -> Vec<u8> {
            self.pad(4, 8);
            let total_head = self.head() + 8;
            let root_uoff = (total_head - root) as u32;
            self.push_raw_front(ident);
            self.push_raw_front(&root_uoff.to_le_bytes());
            self.buf.reverse();
            self.buf
        }
    }

    #[derive(Clone, Copy)]
    pub enum Field {
        I8(i8),
        U32(u32),
        I32(i32),
        Ref(usize),
    }

    impl Field {
        fn align(self) -> usize {
            match self {
                Field::I8(_) => 1,
                _ => 4,
            }
        }
        fn size(self) -> usize {
            self.align()
        }
    }
}

#[test]
fn tflite_extended_types_and_complex_ops_self_contained() {
    use fb::{Builder, Field};

    let mut b = Builder::new();
    // Buffers: [0]=empty, [1]=bf16, [2]=f8e4m3, [3]=f8e5m2, [4]=int4, [5]=uint4, [6]=int2,
    //          [7]=u16, [8]=u32, [9]=u64, [10]=c64, [11]=c128
    let mut bufs = Vec::new();
    bufs.push(b.table(1, &[])); // buffer 0: empty
    let mk_buf = |b: &mut Builder, data: &[u8]| {
        let v = b.bytes_vec(data);
        b.table(1, &[(0, Field::Ref(v))])
    };
    bufs.push(mk_buf(&mut b, &[0x80, 0x3F, 0x00, 0xC0])); // bf16: [1.0, -2.0]
    bufs.push(mk_buf(&mut b, &[0x38, 0xC0])); // f8e4m3fn: [1.0, -2.0]
    bufs.push(mk_buf(&mut b, &[0x3C, 0xC0])); // f8e5m2: [1.0, -2.0]
    bufs.push(mk_buf(&mut b, &[0xF1, 0x87])); // int4: [1, -1, 7, -8]
    bufs.push(mk_buf(&mut b, &[0xF1, 0x87])); // uint4: [1, 15, 7, 8]
    bufs.push(mk_buf(&mut b, &[0b10_11_01_00])); // int2: [0, 1, -1, -2]
    bufs.push(mk_buf(&mut b, &[10u16, 500].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()));
    bufs.push(mk_buf(&mut b, &[7u32, 70_000].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()));
    bufs.push(mk_buf(&mut b, &[42u64, 99].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()));
    // c64: [3+4i, -5+12i]
    let c64: Vec<u8> = [3.0f32, 4.0, -5.0, 12.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    bufs.push(mk_buf(&mut b, &c64));
    // c128: [6-8i]
    let c128: Vec<u8> = [6.0f64, -8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    bufs.push(mk_buf(&mut b, &c128));
    // dummy non-empty buffers for opaque resource/variant metadata tensors
    bufs.push(mk_buf(&mut b, &[1, 2, 3, 4])); // 12
    bufs.push(mk_buf(&mut b, &[5, 6, 7, 8])); // 13

    let mk_tensor = |b: &mut Builder, shape: &[i32], ty: i8, buf_idx: u32, name: &str| {
        let sh = b.i32_vec(shape);
        let nm = b.string(name);
        b.table(4, &[(0, Field::Ref(sh)), (1, Field::I8(ty)), (2, Field::U32(buf_idx)), (3, Field::Ref(nm))])
    };
    let tensors = vec![
        mk_tensor(&mut b, &[2], 18, 1, "t_bf16"),      // 0
        mk_tensor(&mut b, &[2], 21, 2, "t_f8e4m3"),    // 1
        mk_tensor(&mut b, &[2], 22, 3, "t_f8e5m2"),    // 2
        mk_tensor(&mut b, &[4], 17, 4, "t_int4"),      // 3
        mk_tensor(&mut b, &[4], 20, 5, "t_uint4"),     // 4
        mk_tensor(&mut b, &[4], 19, 6, "t_int2"),      // 5
        mk_tensor(&mut b, &[2], 16, 7, "t_u16"),       // 6
        mk_tensor(&mut b, &[2], 15, 8, "t_u32"),       // 7
        mk_tensor(&mut b, &[2], 12, 9, "t_u64"),       // 8
        mk_tensor(&mut b, &[2], 8, 10, "t_c64"),       // 9
        mk_tensor(&mut b, &[1], 11, 11, "t_c128"),     // 10
        mk_tensor(&mut b, &[1], 13, 12, "t_resource"), // 11
        mk_tensor(&mut b, &[1], 14, 13, "t_variant"),  // 12
        mk_tensor(&mut b, &[2], 0, 0, "x_in"),         // 13
        mk_tensor(&mut b, &[2], 0, 0, "out_real"),     // 14
        mk_tensor(&mut b, &[2], 0, 0, "out_imag"),     // 15
        mk_tensor(&mut b, &[2], 0, 0, "out_abs"),      // 16
        mk_tensor(&mut b, &[2], 0, 0, "out_x_imag"),   // 17
        mk_tensor(&mut b, &[2], 0, 0, "out_x_abs"),    // 18
    ];

    // OperatorCodes: [0]=REAL(134), [1]=IMAG(133), [2]=COMPLEX_ABS(135)
    let mk_op_code = |b: &mut Builder, ext: i32| b.table(4, &[(0, Field::I8(127)), (3, Field::I32(ext))]);
    let op_codes = vec![mk_op_code(&mut b, 134), mk_op_code(&mut b, 133), mk_op_code(&mut b, 135)];
    let mk_op = |b: &mut Builder, code: u32, ins: &[i32], outs: &[i32]| {
        let iv = b.i32_vec(ins);
        let ov = b.i32_vec(outs);
        b.table(3, &[(0, Field::U32(code)), (1, Field::Ref(iv)), (2, Field::Ref(ov))])
    };
    let ops = vec![
        mk_op(&mut b, 0, &[9], &[14]),   // REAL(t_c64) -> [3, -5]
        mk_op(&mut b, 1, &[9], &[15]),   // IMAG(t_c64) -> [4, 12]
        mk_op(&mut b, 2, &[9], &[16]),   // COMPLEX_ABS(t_c64) -> [5, 13]
        mk_op(&mut b, 1, &[13], &[17]),  // IMAG(x_in) -> [0, 0]
        mk_op(&mut b, 2, &[13], &[18]),  // COMPLEX_ABS(x_in) -> |x_in|
    ];
    let tv = b.offsets_vec(&tensors);
    let inv = b.i32_vec(&[13]);
    let outv = b.i32_vec(&[14, 15, 16, 17, 18]);
    let opv = b.offsets_vec(&ops);
    let sg = b.table(4, &[(0, Field::Ref(tv)), (1, Field::Ref(inv)), (2, Field::Ref(outv)), (3, Field::Ref(opv))]);
    let ocv = b.offsets_vec(&op_codes);
    let sgv = b.offsets_vec(&[sg]);
    let bfv = b.offsets_vec(&bufs);
    let model = b.table(5, &[(0, Field::U32(3)), (1, Field::Ref(ocv)), (2, Field::Ref(sgv)), (4, Field::Ref(bfv))]);
    let bytes = b.finish(model, b"TFL3");

    let path = scratch("ext_types_complex.tflite");
    std::fs::write(&path, bytes).unwrap();
    let src = modeldive_core::open(&path).unwrap();
    let info = |n: &str| src.tensors().iter().find(|t| t.name == n).unwrap().dtype.clone();
    assert_eq!(info("t_bf16"), "bfloat16");
    assert_eq!(info("t_f8e4m3"), "float8_e4m3fn");
    assert_eq!(info("t_f8e5m2"), "float8_e5m2");
    assert_eq!(info("t_int4"), "int4");
    assert_eq!(info("t_uint4"), "uint4");
    assert_eq!(info("t_int2"), "int2");
    assert_eq!(info("t_u16"), "uint16");
    assert_eq!(info("t_u32"), "uint32");
    assert_eq!(info("t_u64"), "uint64");
    assert_eq!(info("t_c64"), "complex64");
    assert_eq!(info("t_c128"), "complex128");
    assert_eq!(info("t_resource"), "resource");
    assert_eq!(info("t_variant"), "variant");

    assert_eq!(src.read_range("t_bf16", 0, 2).unwrap(), vec![1.0, -2.0]);
    assert_eq!(src.read_range("t_f8e4m3", 0, 2).unwrap(), vec![1.0, -2.0]);
    assert_eq!(src.read_range("t_f8e5m2", 0, 2).unwrap(), vec![1.0, -2.0]);
    assert_eq!(src.read_range("t_int4", 0, 4).unwrap(), vec![1.0, -1.0, 7.0, -8.0]);
    assert_eq!(src.read_range("t_uint4", 0, 4).unwrap(), vec![1.0, 15.0, 7.0, 8.0]);
    assert_eq!(src.read_range("t_int2", 0, 4).unwrap(), vec![0.0, 1.0, -1.0, -2.0]);
    assert_eq!(src.read_range("t_u16", 0, 2).unwrap(), vec![10.0, 500.0]);
    assert_eq!(src.read_range("t_u32", 0, 2).unwrap(), vec![7.0, 70_000.0]);
    assert_eq!(src.read_range("t_u64", 0, 2).unwrap(), vec![42.0, 99.0]);
    assert_eq!(src.read_range("t_c64", 0, 2).unwrap(), vec![3.0, -5.0]);
    assert_eq!(src.read_range("t_c128", 0, 1).unwrap(), vec![6.0]);
    assert!(!src.tensors().iter().find(|t| t.name == "t_resource").unwrap().readable);
    assert!(!src.tensors().iter().find(|t| t.name == "t_variant").unwrap().readable);

    // Runnable TFLite model (without opaque resource/variant constant buffers) exercising REAL/IMAG/COMPLEX_ABS.
    let mut b2 = Builder::new();
    let b0 = b2.table(1, &[]);
    let c64_v = b2.bytes_vec(&c64);
    let b1 = b2.table(1, &[(0, Field::Ref(c64_v))]);
    let mk_t = |b: &mut Builder, shape: &[i32], ty: i8, buf_idx: u32, name: &str| {
        let sh = b.i32_vec(shape);
        let nm = b.string(name);
        b.table(4, &[(0, Field::Ref(sh)), (1, Field::I8(ty)), (2, Field::U32(buf_idx)), (3, Field::Ref(nm))])
    };
    let ts2 = vec![
        mk_t(&mut b2, &[2], 8, 1, "t_c64"),
        mk_t(&mut b2, &[2], 0, 0, "x_in"),
        mk_t(&mut b2, &[2], 0, 0, "out_real"),
        mk_t(&mut b2, &[2], 0, 0, "out_imag"),
        mk_t(&mut b2, &[2], 0, 0, "out_abs"),
        mk_t(&mut b2, &[2], 0, 0, "out_x_imag"),
        mk_t(&mut b2, &[2], 0, 0, "out_x_abs"),
    ];
    let mk_oc2 = |b: &mut Builder, ext: i32| b.table(4, &[(0, Field::I8(127)), (3, Field::I32(ext))]);
    let ocs2 = vec![mk_oc2(&mut b2, 134), mk_oc2(&mut b2, 133), mk_oc2(&mut b2, 135)];
    let mk_op2 = |b: &mut Builder, code: u32, ins: &[i32], outs: &[i32]| {
        let iv = b.i32_vec(ins);
        let ov = b.i32_vec(outs);
        b.table(3, &[(0, Field::U32(code)), (1, Field::Ref(iv)), (2, Field::Ref(ov))])
    };
    let ops2 = vec![
        mk_op2(&mut b2, 0, &[0], &[2]),
        mk_op2(&mut b2, 1, &[0], &[3]),
        mk_op2(&mut b2, 2, &[0], &[4]),
        mk_op2(&mut b2, 1, &[1], &[5]),
        mk_op2(&mut b2, 2, &[1], &[6]),
    ];
    let tv2 = b2.offsets_vec(&ts2);
    let inv2 = b2.i32_vec(&[1]);
    let outv2 = b2.i32_vec(&[2, 3, 4, 5, 6]);
    let opv2 = b2.offsets_vec(&ops2);
    let sg2 = b2.table(4, &[(0, Field::Ref(tv2)), (1, Field::Ref(inv2)), (2, Field::Ref(outv2)), (3, Field::Ref(opv2))]);
    let ocv2 = b2.offsets_vec(&ocs2);
    let sgv2 = b2.offsets_vec(&[sg2]);
    let bfv2 = b2.offsets_vec(&[b0, b1]);
    let model2 = b2.table(5, &[(0, Field::U32(3)), (1, Field::Ref(ocv2)), (2, Field::Ref(sgv2)), (4, Field::Ref(bfv2))]);
    let path2 = scratch("complex_ops_run.tflite");
    std::fs::write(&path2, b2.finish(model2, b"TFL3")).unwrap();
    let net = Network::open(&path2).unwrap();
    let outs = run_net(&net, vec![("x_in".into(), Tensor::new(vec![2], vec![-3.5, 2.25]))]);
    assert_eq!(outs[0].data, vec![3.0, -5.0]);
    assert_eq!(outs[1].data, vec![4.0, 12.0]);
    assert_eq!(outs[2].data, vec![5.0, 13.0]);
    assert_eq!(outs[3].data, vec![0.0, 0.0]);
    assert_eq!(outs[4].data, vec![3.5, 2.25]);
}

// ---------------------------------------------------------------------------
// 3. PMML CompoundPredicate (and/or/xor/surrogate + Kleene NaN) & SimpleSetPredicate
// ---------------------------------------------------------------------------

#[test]
fn pmml_compound_and_simple_set_predicates() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4">
  <DataDictionary numberOfFields="4">
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
    <DataField name="z" optype="continuous" dataType="double"/>
    <DataField name="target" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TreeModel functionName="regression" splitCharacteristic="multiSplit">
    <MiningSchema>
      <MiningField name="x" usageType="active"/>
      <MiningField name="y" usageType="active"/>
      <MiningField name="z" usageType="active"/>
      <MiningField name="target" usageType="target"/>
    </MiningSchema>
    <Node id="0" score="0.0">
      <True/>
      <Node id="1" score="10.0">
        <CompoundPredicate booleanOperator="and">
          <SimplePredicate field="x" operator="greaterThan" value="0"/>
          <SimpleSetPredicate field="y" booleanOperator="isIn">
            <Array n="3" type="real">1 2.5 4</Array>
          </SimpleSetPredicate>
        </CompoundPredicate>
      </Node>
      <Node id="2" score="20.0">
        <CompoundPredicate booleanOperator="or">
          <SimplePredicate field="x" operator="lessThan" value="-5"/>
          <SimplePredicate field="y" operator="equal" value="9"/>
        </CompoundPredicate>
      </Node>
      <Node id="3" score="30.0">
        <CompoundPredicate booleanOperator="xor">
          <SimplePredicate field="x" operator="greaterThan" value="1"/>
          <SimplePredicate field="z" operator="greaterThan" value="1"/>
        </CompoundPredicate>
      </Node>
      <Node id="4" score="40.0">
        <CompoundPredicate booleanOperator="surrogate">
          <SimplePredicate field="x" operator="greaterThan" value="0"/>
          <SimplePredicate field="z" operator="lessThan" value="0"/>
        </CompoundPredicate>
      </Node>
      <Node id="5" score="50.0">
        <SimpleSetPredicate field="z" booleanOperator="isNotIn">
          <Array n="2" type="real">-10 -20</Array>
        </SimpleSetPredicate>
      </Node>
    </Node>
  </TreeModel>
</PMML>"#;

    let path = scratch("compound_pred.pmml");
    std::fs::write(&path, xml).unwrap();
    let net = Network::open(&path).unwrap();
    let cases: &[([f32; 3], f32)] = &[
        ([1.0, 2.5, 0.0], 10.0),          // node 1: x>0 AND y in {1, 2.5, 4}
        ([-6.0, f32::NAN, 0.0], 20.0),    // node 2: True OR Missing => True (Kleene)
        ([f32::NAN, 9.0, 0.0], 20.0),     // node 2: Missing OR True => True (Kleene)
        ([2.0, 0.0, 0.0], 30.0),          // node 3: True XOR False => True
        ([0.0, 0.0, 2.0], 30.0),          // node 3: False XOR True => True
        ([2.0, 0.0, 2.0], 40.0),          // node 3 False (T xor T), node 4 primary x>0 True => 40
        ([f32::NAN, 0.0, -1.0], 40.0),    // node 4 surrogate: primary x missing, fallback z<0 True => 40
        ([-1.0, 0.0, -5.0], 50.0),        // node 5: z not in {-10, -20} => 50
        ([-1.0, 0.0, -10.0], 0.0),        // falls through to root default score 0
    ];
    let x: Vec<f32> = cases.iter().flat_map(|(r, _)| *r).collect();
    let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![cases.len(), 3], x))]);
    let want: Vec<f32> = cases.iter().map(|(_, w)| *w).collect();
    assert_eq!(outs[0].data, want);
}

// ---------------------------------------------------------------------------
// 4. CatBoost .cbm binary non-symmetric tree (self-contained FlatBuffer)
// ---------------------------------------------------------------------------

#[test]
fn catboost_cbm_nonsymmetric_self_contained() {
    use fb::{Builder, Field};

    let mut b = Builder::new();
    // FloatFeatures: f0 (borders [0.0]), f1 (borders [1.0])
    let b0 = b.f32_vec(&[0.0]);
    let ff0 = b.table(4, &[(1, Field::I32(0)), (2, Field::I32(0)), (3, Field::Ref(b0))]);
    let b1 = b.f32_vec(&[1.0]);
    let ff1 = b.table(4, &[(1, Field::I32(1)), (2, Field::I32(1)), (3, Field::Ref(b1))]);
    let ffs = b.offsets_vec(&[ff0, ff1]);

    // Non-symmetric tree:
    // node 0: split 0 (f0 > 0.0), left_diff = 0 (leaf -> offset 0 = -2.0), right_diff = 1 (node 1)
    // node 1: split 1 (f1 > 1.0), left_diff = 1 (node 2, leaf -> offset 1 = +3.0), right_diff = 2 (node 3, leaf -> offset 2 = +7.0)
    // node 2: (0, 0) leaf offset 1
    // node 3: (0, 0) leaf offset 2
    let tree_splits = b.i32_vec(&[0, 1, 0, 0]);
    let tree_sizes = b.i32_vec(&[4]);
    let start_offs = b.i32_vec(&[0]);
    let mut step_raw = Vec::new();
    for &(l, r) in &[(0u16, 1u16), (1, 2), (0, 0), (0, 0)] {
        step_raw.extend_from_slice(&l.to_le_bytes());
        step_raw.extend_from_slice(&r.to_le_bytes());
    }
    let step_nodes = b.structs_vec(4, &step_raw);
    let node_to_leaf = b.u32_vec(&[0, 0, 1, 2]);
    let leaf_vals = b.f64_vec(&[-2.0, 3.0, 7.0]);
    let scale_bias = b.f64_vec(&[1.5]);
    // ObliviousTrees fields: 0:ApproxDimension, 1:TreeSplits, 2:TreeSizes, 3:TreeStartOffsets,
    // 5:FloatFeatures, 8:LeafValues, 10:NonSymmetricStepNodes, 11:NonSymmetricNodeIdToLeafId,
    // 14:Scale, 15:Bias (scalar f64), 16:MultiBias (vec f64)
    let ot = b.table(17, &[
        (0, Field::I32(1)),
        (1, Field::Ref(tree_splits)),
        (2, Field::Ref(tree_sizes)),
        (3, Field::Ref(start_offs)),
        (5, Field::Ref(ffs)),
        (8, Field::Ref(leaf_vals)),
        (10, Field::Ref(step_nodes)),
        (11, Field::Ref(node_to_leaf)),
        (16, Field::Ref(scale_bias)),
    ]);
    // ModelCore field 1 = ObliviousTrees
    let root = b.table(2, &[(1, Field::Ref(ot))]);
    let fb_bytes = b.finish(root, b"CBMT");
    let mut cbm = b"CBM1".to_vec();
    cbm.extend_from_slice(&(fb_bytes.len() as u32).to_le_bytes());
    cbm.extend_from_slice(&fb_bytes);

    let path = scratch("nonsym_test.cbm");
    std::fs::write(&path, cbm).unwrap();
    let net = Network::open(&path).unwrap();
    let x = vec![
        -1.0f32, 5.0, // f0 <= 0 -> leaf -2.0 + bias 1.5 = -0.5
        2.0, 0.5,     // f0 > 0, f1 <= 1 -> leaf 3.0 + 1.5 = 4.5
        2.0, 2.0,     // f0 > 0, f1 > 1 -> leaf 7.0 + 1.5 = 8.5
    ];
    let outs = run_net(&net, vec![(net.inputs[0].name.clone(), Tensor::new(vec![3, 2], x))]);
    assert_eq!(outs[0].data, vec![-0.5, 4.5, 8.5]);
}

// ---------------------------------------------------------------------------
// 5. Caffe Crop, MVN, and Embed layers (verified against NumPy formulas)
// ---------------------------------------------------------------------------

#[test]
fn caffe_crop_mvn_and_embed_match_numpy() {
    // Minimal protobuf writer for Caffe NetParameter (.caffemodel) with Embed weights.
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn tag(out: &mut Vec<u8>, field: u32, wt: u32) {
        varint(out, ((field as u64) << 3) | wt as u64);
    }
    fn bytes_field(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        tag(out, field, 2);
        varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }
    fn blob(shape: &[i64], vals: &[f32]) -> Vec<u8> {
        let mut sh = Vec::new();
        for &d in shape {
            tag(&mut sh, 1, 0);
            varint(&mut sh, d as u64);
        }
        let mut b = Vec::new();
        bytes_field(&mut b, 7, &sh);
        for &v in vals {
            tag(&mut b, 5, 5);
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }
    fn layer_msg(name: &str, ltype: &str, blobs: &[Vec<u8>]) -> Vec<u8> {
        let mut m = Vec::new();
        bytes_field(&mut m, 1, name.as_bytes());
        bytes_field(&mut m, 2, ltype.as_bytes());
        for bl in blobs {
            bytes_field(&mut m, 7, bl);
        }
        m
    }

    // 5a. Crop + MVN prototxt
    let proto_cm = r#"
name: "crop_mvn"
input: "x"
input_shape { dim: 1 dim: 2 dim: 3 dim: 4 }
input: "ref"
input_shape { dim: 1 dim: 2 dim: 2 dim: 2 }
layer {
  name: "crop1" type: "Crop"
  bottom: "x" bottom: "ref" top: "cropped"
  crop_param { axis: 2 offset: 1 offset: 1 }
}
layer {
  name: "mvn1" type: "MVN"
  bottom: "cropped" top: "y_mvn"
  mvn_param { normalize_variance: true across_channels: false eps: 1e-5 }
}
layer {
  name: "mvn2" type: "MVN"
  bottom: "cropped" top: "y_mvn_ac"
  mvn_param { normalize_variance: true across_channels: true eps: 1e-5 }
}
layer {
  name: "mvn3" type: "MVN"
  bottom: "cropped" top: "y_mvn_novar"
  mvn_param { normalize_variance: false across_channels: false }
}
"#;
    let p_cm = scratch("crop_mvn.prototxt");
    std::fs::write(&p_cm, proto_cm).unwrap();
    let net = Network::open(&p_cm).unwrap();
    let x_vals: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let ref_vals = vec![0.0f32; 8];
    let outs = run_net(&net, vec![
        ("x".into(), Tensor::new(vec![1, 2, 3, 4], x_vals.clone())),
        ("ref".into(), Tensor::new(vec![1, 2, 2, 2], ref_vals)),
    ]);
    // Expected crop: x[:, :, 1:3, 1:3]
    let mut cropped = Vec::new();
    for c in 0..2 {
        for h in 1..3 {
            for w in 1..3 {
                cropped.push(x_vals[c * 12 + h * 4 + w]);
            }
        }
    }
    // Caffe MVN: (v - mean) / (sqrt(var) + eps)
    let mvn_ref = |data: &[f32], groups: usize, norm_var: bool, eps: f32| -> Vec<f32> {
        let gsz = data.len() / groups;
        let mut out = vec![0.0; data.len()];
        for g in 0..groups {
            let sl = &data[g * gsz..(g + 1) * gsz];
            let mean = sl.iter().sum::<f32>() / gsz as f32;
            let var = sl.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / gsz as f32;
            let denom = if norm_var { var.sqrt() + eps } else { 1.0 };
            for i in 0..gsz {
                out[g * gsz + i] = (sl[i] - mean) / denom;
            }
        }
        out
    };
    let want_mvn1 = mvn_ref(&cropped, 2, true, 1e-5);
    let want_mvn2 = mvn_ref(&cropped, 1, true, 1e-5);
    let want_mvn3 = mvn_ref(&cropped, 2, false, 1e-9);
    for (i, (&a, &b)) in outs[0].data.iter().zip(&want_mvn1).enumerate() {
        close(a, b, 1e-5, &format!("mvn1[{i}]"));
    }
    for (i, (&a, &b)) in outs[1].data.iter().zip(&want_mvn2).enumerate() {
        close(a, b, 1e-5, &format!("mvn2[{i}]"));
    }
    for (i, (&a, &b)) in outs[2].data.iter().zip(&want_mvn3).enumerate() {
        close(a, b, 1e-5, &format!("mvn3[{i}]"));
    }

    // 5b. Embed layer with weights + bias
    let proto_emb = r#"
name: "embed_test"
input: "ids"
input_shape { dim: 3 }
layer {
  name: "emb" type: "Embed"
  bottom: "ids" top: "y"
  embed_param { num_output: 2 input_dim: 4 bias_term: true }
}
"#;
    let w_emb = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let b_emb = vec![0.5f32, -0.5];
    let mut cm = Vec::new();
    let lm = layer_msg("emb", "Embed", &[blob(&[4, 2], &w_emb), blob(&[2], &b_emb)]);
    bytes_field(&mut cm, 100, &lm);
    let p_emb = scratch("embed_test.prototxt");
    std::fs::write(&p_emb, proto_emb).unwrap();
    std::fs::write(scratch("embed_test.caffemodel"), cm).unwrap();
    let net_e = Network::open(&p_emb).unwrap();
    let outs_e = run_net(&net_e, vec![("ids".into(), Tensor::new(vec![3], vec![2.0, 0.0, 3.0]))]);
    assert_eq!(outs_e[0].shape, vec![3, 2]);
    assert_eq!(outs_e[0].data, vec![5.5, 5.5, 1.5, 1.5, 7.5, 7.5]);
}

// ---------------------------------------------------------------------------
// 6. Darknet [yolo] (scale_x_y, new_coords) & [region] box decoding
// ---------------------------------------------------------------------------

#[test]
fn darknet_yolo_and_region_box_decoding() {
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let empty_weights = || -> Vec<u8> {
        // Darknet v0.2.0 header (20 bytes: major=0, minor=2, rev=0, seen=0u64)
        let mut w = Vec::new();
        for v in [0i32, 2, 0, 0, 0] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        w
    };

    // 6a. [yolo] with scale_x_y = 1.2, 2 classes, 1 anchor (mask = 0), 2x2 grid
    let cfg_yolo = "\
[net]
width=2
height=2
channels=7
[yolo]
mask = 0
anchors = 10,20, 30,40
classes = 2
num = 2
scale_x_y = 1.2
";
    let p_y = scratch("yolo_dec.cfg");
    std::fs::write(&p_y, cfg_yolo).unwrap();
    std::fs::write(scratch("yolo_dec.weights"), empty_weights()).unwrap();
    let net_y = Network::open(&p_y).unwrap();
    assert_eq!(net_y.outputs.len(), 2, "raw head + decoded boxes");
    assert_eq!(net_y.outputs[1].name, "boxes");
    // Input [1, 7, 2, 2] (tx, ty, tw, th, obj, c0, c1 at 2x2 cells)
    let raw: Vec<f32> = (0..28).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let outs_y = run_net(&net_y, vec![(net_y.inputs[0].name.clone(), Tensor::new(vec![1, 7, 2, 2], raw.clone()))]);
    assert_eq!(outs_y[1].shape, vec![1, 4, 7]);
    // Verify each cell (gy, gx) against exact Darknet formula
    for gy in 0..2 {
        for gx in 0..2 {
            let cell = gy * 2 + gx;
            let at = |ch: usize| raw[ch * 4 + cell];
            let bx = (sig(at(0)) * 1.2 - 0.1 + gx as f32) / 2.0;
            let by = (sig(at(1)) * 1.2 - 0.1 + gy as f32) / 2.0;
            let bw = at(2).exp() * 10.0 / 2.0;
            let bh = at(3).exp() * 20.0 / 2.0;
            let obj = sig(at(4));
            let c0 = sig(at(5));
            let c1 = sig(at(6));
            let got = &outs_y[1].data[cell * 7..(cell + 1) * 7];
            for (k, (&a, &b)) in got.iter().zip(&[bx, by, bw, bh, obj, c0, c1]).enumerate() {
                close(a, b, 1e-5, &format!("yolo cell {cell} field {k}"));
            }
        }
    }

    // 6b. [yolo] with new_coords=1
    let cfg_nc = "\
[net]
width=1
height=1
channels=6
[yolo]
mask = 0
anchors = 8,16
classes = 1
num = 1
new_coords = 1
scale_x_y = 2.0
";
    let p_nc = scratch("yolo_nc.cfg");
    std::fs::write(&p_nc, cfg_nc).unwrap();
    std::fs::write(scratch("yolo_nc.weights"), empty_weights()).unwrap();
    let net_nc = Network::open(&p_nc).unwrap();
    let raw_nc: Vec<f32> = vec![0.4, 0.6, 0.5, 0.75, 0.8, 0.9]; // [1, 6, 1, 1]
    let outs_nc = run_net(&net_nc, vec![(net_nc.inputs[0].name.clone(), Tensor::new(vec![1, 6, 1, 1], raw_nc.clone()))]);
    assert_eq!(outs_nc[1].shape, vec![1, 1, 6]);
    let want_nc = [
        0.4 * 2.0 - 0.5,                      // bx
        0.6 * 2.0 - 0.5,                      // by
        (2.0 * 0.5f32).powi(2) * 8.0 / 1.0,   // bw
        (2.0 * 0.75f32).powi(2) * 16.0 / 1.0, // bh
        0.8,
        0.9,
    ];
    for (k, (&a, &b)) in outs_nc[1].data.iter().zip(&want_nc).enumerate() {
        close(a, b, 1e-5, &format!("yolo new_coords field {k}"));
    }

    // 6c. [region] (YOLOv2): anchors in grid-cell units + softmax classes
    let cfg_reg = "\
[net]
width=1
height=1
channels=7
[region]
anchors = 1.5, 2.5
classes = 2
num = 1
softmax = 1
";
    let p_r = scratch("region_dec.cfg");
    std::fs::write(&p_r, cfg_reg).unwrap();
    std::fs::write(scratch("region_dec.weights"), empty_weights()).unwrap();
    let net_r = Network::open(&p_r).unwrap();
    let raw_r: Vec<f32> = vec![0.2, -0.3, 0.1, -0.2, 0.7, 1.0, 2.0]; // [1, 7, 1, 1]
    let outs_r = run_net(&net_r, vec![(net_r.inputs[0].name.clone(), Tensor::new(vec![1, 7, 1, 1], raw_r.clone()))]);
    assert_eq!(outs_r[1].shape, vec![1, 1, 7]);
    let e0 = 1.0f32.exp();
    let e1 = 2.0f32.exp();
    let want_r = [
        sig(0.2),
        sig(-0.3),
        0.1f32.exp() * 1.5,
        (-0.2f32).exp() * 2.5,
        sig(0.7),
        e0 / (e0 + e1),
        e1 / (e0 + e1),
    ];
    for (k, (&a, &b)) in outs_r[1].data.iter().zip(&want_r).enumerate() {
        close(a, b, 1e-5, &format!("region field {k}"));
    }
}


// ---------------------------------------------------------------------------
// 7. Self-contained Safetensors OCP FP8/FP6/FP4/C64 & GGUF NVFP4/Q1_0/Q2_0
// ---------------------------------------------------------------------------

#[test]
fn safetensors_and_gguf_new_types_self_contained() {
    // 7a. Safetensors sub-byte slicing + error checks for F4, F6_E2M3, F6_E3M2, F8_*FNUZ, F8_E8M0, C64
    let mut header = Json::object();
    let mut payload = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[u64], bytes: &[u8]| {
        let begin = payload.len() as u64;
        payload.extend_from_slice(bytes);
        let end = payload.len() as u64;
        header.insert(
            name,
            modeldive_core::obj! {
                "dtype" => dtype,
                "shape" => shape.iter().map(|&d| Json::Int(d as i64)).collect::<Vec<_>>(),
                "data_offsets" => vec![Json::Int(begin as i64), Json::Int(end as i64)],
            },
        );
    };
    let f4_raw = [0x21u8, 0x97u8, 0xFAu8]; // 6 nibbles: [0.5, 1.0, 6.0, -0.5, -1.0, -6.0]
    add("f4", "F4", &[6], &f4_raw);
    // 4 FP6 values packed into 3 bytes (LSB-first): [0, 8, 31, 63]
    let w: u32 = 8 << 6 | 31 << 12 | 63 << 18;
    let f6_raw = [w as u8, (w >> 8) as u8, (w >> 16) as u8];
    add("f6_23", "F6_E2M3", &[4], &f6_raw);
    add("f6_32", "F6_E3M2", &[4], &f6_raw);
    add("e4fnuz", "F8_E4M3FNUZ", &[4], &[0x00, 0x40, 0x7F, 0x80]); // [0.0, 1.0, 240.0, NaN]
    add("e5fnuz", "F8_E5M2FNUZ", &[4], &[0x00, 0x40, 0x7F, 0x80]); // [0.0, 1.0, 57344.0, NaN]
    add("e8m0", "F8_E8M0", &[4], &[0x00, 0x7F, 0x80, 0xFF]);       // [2^-127, 1.0, 2.0, NaN]
    let mut c64_raw = Vec::new();
    for &(re, im) in &[(1.25f32, -2.5f32), (-3.0f32, 4.0f32)] {
        c64_raw.extend_from_slice(&re.to_le_bytes());
        c64_raw.extend_from_slice(&im.to_le_bytes());
    }
    add("c64", "C64", &[2], &c64_raw);

    let hbytes = header.to_compact().into_bytes();
    let mut file = Vec::with_capacity(8 + hbytes.len() + payload.len());
    file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&hbytes);
    file.extend_from_slice(&payload);
    let p_st = scratch("ocp_all.safetensors");
    std::fs::write(&p_st, file).unwrap();

    let src = modeldive_core::open(&p_st).unwrap();
    // Non-byte-aligned sub-range slice of F4 (start=1, count=4)
    assert_eq!(src.read_range("f4", 1, 4).unwrap(), vec![1.0, 6.0, -0.5, -1.0]);
    // Non-byte-aligned sub-range slice of F6_E2M3 & F6_E3M2 (start=1, count=3)
    assert_eq!(src.read_range("f6_23", 1, 3).unwrap(), vec![1.0, 7.5, -7.5]);
    assert_eq!(src.read_range("f6_32", 1, 3).unwrap(), vec![0.5, 28.0, -28.0]);
    let e4 = src.read_range("e4fnuz", 0, 4).unwrap();
    assert_eq!(&e4[..3], &[0.0, 1.0, 240.0]);
    assert!(e4[3].is_nan());
    let e5 = src.read_range("e5fnuz", 0, 4).unwrap();
    assert_eq!(&e5[..3], &[0.0, 1.0, 57344.0]);
    assert!(e5[3].is_nan());
    let e8 = src.read_range("e8m0", 0, 4).unwrap();
    assert_eq!(&e8[..3], &[2f32.powi(-127), 1.0, 2.0]);
    assert!(e8[3].is_nan());
    assert_eq!(src.read_range("c64", 0, 2).unwrap(), vec![1.25, -3.0]);
    assert_eq!(src.read_bytes("c64", 0, 2).unwrap(), c64_raw);

    // 7b. Self-contained GGUF v3 with NVFP4 (40), Q1_0 (41), Q2_0 (42)
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
    b.extend_from_slice(&0u64.to_le_bytes()); // 0 kvs
    let put_s = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let mut data = Vec::new();
    // Tensor 0: NVFP4 (type 40), 1 block of 64 weights = 36 bytes
    let off0 = data.len() as u64;
    let mut nv = [0u8; 36];
    nv[0] = 0x38; // sub-block 0: scale = 1.0
    nv[1] = 0x40; // sub-block 1: scale = 2.0
    nv[2] = 0x30; // sub-block 2: scale = 0.5
    nv[3] = 0x04; // sub-block 3: subnormal scale = 2^-7
    nv[4] = 0x92; // w[0] = low(2 -> 1.0)*1 = 1.0, w[8] = high(9 -> -0.5)*1 = -0.5
    nv[12] = 0x74; // sub-block 1: w[16] = low(4 -> 2.0)*2 = 4.0, w[24] = high(7 -> 6.0)*2 = 12.0
    data.extend_from_slice(&nv);
    while !data.len().is_multiple_of(32) {
        data.push(0);
    }
    // Tensor 1: Q1_0 (type 41), 1 block of 128 weights = 18 bytes
    let off1 = data.len() as u64;
    let mut q1 = [0u8; 18];
    q1[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    q1[2] = 0b0000_0101; // bits 0,2 -> +1, bits 1,3 -> -1
    data.extend_from_slice(&q1);
    while !data.len().is_multiple_of(32) {
        data.push(0);
    }
    // Tensor 2: Q2_0 (type 42), 1 block of 64 weights = 18 bytes
    let off2 = data.len() as u64;
    let mut q2 = [0u8; 18];
    q2[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
    q2[2] = 0b11_10_01_00; // q = [0, 1, 2, 3] => (q - 1) * 2.0 = [-2.0, 0.0, 2.0, 4.0]
    data.extend_from_slice(&q2);

    for (name, len, ty, off) in [("nv", 64u64, 40u32, off0), ("q1", 128, 41, off1), ("q2", 64, 42, off2)] {
        put_s(&mut b, name);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&len.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&off.to_le_bytes());
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend_from_slice(&data);
    let p_g = scratch("new_quants.gguf");
    std::fs::write(&p_g, b).unwrap();
    let gsrc = modeldive_core::open(&p_g).unwrap();
    let nv_v = gsrc.read_range("nv", 0, 64).unwrap();
    assert_eq!(nv_v[0], 1.0);
    assert_eq!(nv_v[8], -0.5);
    assert_eq!(nv_v[16], 4.0);
    assert_eq!(nv_v[24], 12.0);
    let q1_v = gsrc.read_range("q1", 0, 4).unwrap();
    assert_eq!(q1_v, vec![1.0, -1.0, 1.0, -1.0]);
    let q2_v = gsrc.read_range("q2", 0, 4).unwrap();
    assert_eq!(q2_v, vec![-2.0, 0.0, 2.0, 4.0]);
}

// ---------------------------------------------------------------------------
// 8. Self-contained Core ML SVM (SVR sparse poly + SVC 3-class Platt) & kNN
// ---------------------------------------------------------------------------

#[test]
fn coreml_svm_and_knn_self_contained() {
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn tag(out: &mut Vec<u8>, field: u32, wt: u32) {
        varint(out, ((field as u64) << 3) | wt as u64);
    }
    fn msg(out: &mut Vec<u8>, field: u32, body: &[u8]) {
        tag(out, field, 2);
        varint(out, body.len() as u64);
        out.extend_from_slice(body);
    }
    fn f64_f(out: &mut Vec<u8>, field: u32, v: f64) {
        tag(out, field, 1);
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn f32_f(out: &mut Vec<u8>, field: u32, v: f32) {
        tag(out, field, 5);
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn i64_f(out: &mut Vec<u8>, field: u32, v: i64) {
        tag(out, field, 0);
        varint(out, v as u64);
    }
    fn feat_arr(name: &str, dim: i64, dtype: i64) -> Vec<u8> {
        let mut ma = Vec::new();
        i64_f(&mut ma, 1, dim);
        i64_f(&mut ma, 2, dtype);
        let mut ft = Vec::new();
        msg(&mut ft, 5, &ma);
        let mut fd = Vec::new();
        msg(&mut fd, 1, name.as_bytes());
        msg(&mut fd, 3, &ft);
        fd
    }
    fn feat_scalar(name: &str, type_tag: u32) -> Vec<u8> {
        let mut ft = Vec::new();
        msg(&mut ft, type_tag, &[]);
        let mut fd = Vec::new();
        msg(&mut fd, 1, name.as_bytes());
        msg(&mut fd, 3, &ft);
        fd
    }
    fn feat_dict_i64(name: &str) -> Vec<u8> {
        let mut dt = Vec::new();
        msg(&mut dt, 1, &[]); // int64KeyType
        let mut ft = Vec::new();
        msg(&mut ft, 6, &dt); // dictionaryType
        let mut fd = Vec::new();
        msg(&mut fd, 1, name.as_bytes());
        msg(&mut fd, 3, &ft);
        fd
    }

    // 8a. Core ML SupportVectorRegressor (301) with sparse POLY kernel (negated rho)
    let mut poly = Vec::new();
    i64_f(&mut poly, 1, 2); // degree=2
    f64_f(&mut poly, 2, 0.5); // c=0.5
    f64_f(&mut poly, 3, 0.4); // gamma=0.4
    let mut kern = Vec::new();
    msg(&mut kern, 3, &poly);
    let mut ssv = Vec::new();
    for vec_nodes in [&[(1i64, 1.0f64), (3, -2.0)][..], &[(2, 1.5)][..]] {
        let mut sv = Vec::new();
        for &(idx, val) in vec_nodes {
            let mut node = Vec::new();
            i64_f(&mut node, 1, idx);
            f64_f(&mut node, 2, val);
            msg(&mut sv, 1, &node);
        }
        msg(&mut ssv, 1, &sv);
    }
    let mut coef = Vec::new();
    f64_f(&mut coef, 1, 0.8);
    f64_f(&mut coef, 1, -1.2);
    let mut svr = Vec::new();
    msg(&mut svr, 1, &kern);
    msg(&mut svr, 2, &ssv);
    msg(&mut svr, 4, &coef);
    f64_f(&mut svr, 5, 0.35); // rho (Core ML subtracts rho)
    let mut desc = Vec::new();
    msg(&mut desc, 1, &feat_arr("x", 3, 65600)); // DOUBLE
    msg(&mut desc, 10, &feat_scalar("y", 2)); // doubleType (FeatureType field 2)
    let mut m_svr = Vec::new();
    i64_f(&mut m_svr, 1, 1);
    msg(&mut m_svr, 2, &desc);
    msg(&mut m_svr, 301, &svr);
    let p_svr = scratch("self_svr_sparse.mlmodel");
    std::fs::write(&p_svr, m_svr).unwrap();
    let net_svr = Network::open(&p_svr).unwrap();
    let x = [0.5f32, -1.0, 2.0];
    let outs_svr = run_net(&net_svr, vec![("x".into(), Tensor::new(vec![1, 3], x.to_vec()))]);
    // k0 = (0.4*(0.5*1 + 2*(-2)) + 0.5)^2 = (-0.9)^2 = 0.81; k1 = (0.4*(-1*1.5) + 0.5)^2 = (-0.1)^2 = 0.01
    // y = 0.8*0.81 - 1.2*0.01 - 0.35 = 0.286
    close(outs_svr[0].data[0], 0.286, 1e-5, "coreml sparse poly SVR");

    // 8b. Core ML KNearestNeighborsClassifier (404) with inverseDistanceWeighting (1/d^2)
    let mut nn_idx = Vec::new();
    i64_f(&mut nn_idx, 1, 2); // numberOfDimensions = 2
    for pt in [[-2.0f32, 0.0], [-1.5, 0.5], [2.0, 0.0], [1.5, -0.5], [0.0, 2.0]] {
        let mut fv = Vec::new();
        f32_f(&mut fv, 1, pt[0]);
        f32_f(&mut fv, 1, pt[1]);
        msg(&mut nn_idx, 2, &fv);
    }
    msg(&mut nn_idx, 100, &[]); // linearIndex
    msg(&mut nn_idx, 200, &[]); // squaredEuclideanDistance
    let mut k_param = Vec::new();
    i64_f(&mut k_param, 1, 3); // defaultValue = 3
    let mut lbls = Vec::new();
    for c in [0i64, 0, 1, 1, 2] {
        i64_f(&mut lbls, 1, c);
    }
    let mut knn = Vec::new();
    msg(&mut knn, 1, &nn_idx);
    msg(&mut knn, 3, &k_param);
    msg(&mut knn, 101, &lbls);
    i64_f(&mut knn, 111, 0);
    msg(&mut knn, 210, &[]); // inverseDistanceWeighting
    let mut kdesc = Vec::new();
    msg(&mut kdesc, 1, &feat_arr("x", 2, 65568)); // FLOAT32
    msg(&mut kdesc, 10, &feat_scalar("label", 1)); // int64Type
    msg(&mut kdesc, 10, &feat_dict_i64("labelProbs"));
    msg(&mut kdesc, 11, b"label");
    msg(&mut kdesc, 12, b"labelProbs");
    let mut m_knn = Vec::new();
    i64_f(&mut m_knn, 1, 4);
    msg(&mut m_knn, 2, &kdesc);
    msg(&mut m_knn, 404, &knn);
    let p_knn = scratch("self_knn_inv.mlmodel");
    std::fs::write(&p_knn, m_knn).unwrap();
    let net_knn = Network::open(&p_knn).unwrap();
    let outs_knn = run_net(&net_knn, vec![("x".into(), Tensor::new(vec![2, 2], vec![-1.0, 0.2, 0.1, 1.5]))]);
    assert_eq!(outs_knn[0].data, vec![0.0, 2.0]);
    let want_probs = [0.94301175f32, 0.0, 0.05698825, 0.06536047, 0.03970705, 0.8949325];
    for (i, (&a, &b)) in outs_knn[1].data.iter().zip(&want_probs).enumerate() {
        close(a, b, 1e-5, &format!("coreml knn inv prob[{i}]"));
    }
}
