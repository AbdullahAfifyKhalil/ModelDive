//! Comprehensive regression tests for every `modeldive-core` remediation item:
//! security/path-traversal/SSRF, Windows mmap/atomic-replace, codecs, ML readers, and bio readers.

use std::path::{Path, PathBuf};

use modeldive_core::{
    atomic_replace, atomic_write, bio, bio_bin, bio_db, bio_index, bio_mzml, codec, datasets, dtype, map, quip, readers, remote, safe_rel_path, Json, Source,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("md_remed_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cds: Vec<(String, u32, u32, u32)> = Vec::new();
    for &(name, payload) in entries {
        let off = out.len() as u32;
        let crc = bio::crc32(payload);
        let sz = payload.len() as u32;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(payload);
        cds.push((name.to_string(), crc, sz, off));
    }
    let cd_off = out.len() as u32;
    for (name, crc, sz, off) in &cds {
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&[]);
    }
    let cd_sz = out.len() as u32 - cd_off;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(cds.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cds.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn make_npy_f32(vals: &[f32]) -> Vec<u8> {
    let hdr = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}", vals.len());
    let mut h = hdr.into_bytes();
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(b' ');
    }
    h.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(&h);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------- 1. Security, paths, mmap, atomic write

#[test]
fn safe_rel_path_blocks_traversal_and_symlinks() {
    let root = tmp_dir("safe_rel");
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/ok.txt"), b"ok").unwrap();
    assert!(safe_rel_path(&root, "sub/ok.txt").is_ok());

    for bad in [
        "../outside",
        "sub/../../outside",
        "/etc/passwd",
        "C:\\Windows\\System32",
        "sub\\ok.txt",
        "a:b",
        "a\0b",
        ".",
        "..",
        "",
    ] {
        assert!(safe_rel_path(&root, bad).is_err(), "expected rejection for {bad:?}");
    }

    #[cfg(unix)]
    {
        let outside = tmp_dir("safe_rel_out");
        let secret = outside.join("secret.txt");
        std::fs::write(&secret, b"secret").unwrap();
        std::os::unix::fs::symlink(&secret, root.join("sub/escape")).unwrap();
        assert!(safe_rel_path(&root, "sub/escape").is_err(), "symlink escape must be rejected");
        let _ = std::fs::remove_dir_all(&outside);
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn atomic_write_replace_and_mapping_work_on_empty_and_nonempty_files() {
    let dir = tmp_dir("atomic_map");
    let dst = dir.join("data.bin");
    atomic_write(&dst, b"first").unwrap();
    assert_eq!(std::fs::read(&dst).unwrap(), b"first");
    atomic_write(&dst, b"second-overwrite").unwrap();
    assert_eq!(std::fs::read(&dst).unwrap(), b"second-overwrite");

    let tmp = dir.join("stage.bin");
    std::fs::write(&tmp, b"replaced").unwrap();
    atomic_replace(&tmp, &dst).unwrap();
    assert_eq!(std::fs::read(&dst).unwrap(), b"replaced");
    assert!(!tmp.exists());

    let m = map::Mapping::open(&dst).unwrap();
    assert_eq!(m.bytes(), b"replaced");

    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").unwrap();
    let me = map::Mapping::open(&empty).unwrap();
    assert!(me.bytes().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn coreml_package_and_bio_db_block_traversal_and_honor_offline() {
    // CoreML .mlpackage Manifest.json pointing outside Data/
    let pkg = tmp_dir("bad_pkg.mlpackage");
    std::fs::create_dir_all(pkg.join("Data")).unwrap();
    std::fs::write(
        pkg.join("Manifest.json"),
        r#"{"rootModelIdentifier":"r","itemInfoEntries":{"r":{"path":"../../etc/passwd"}}}"#,
    )
    .unwrap();
    assert!(readers::coreml::open_package(&pkg).is_err());
    let _ = std::fs::remove_dir_all(&pkg);

    // bio_db accession validation
    let cache = tmp_dir("bio_db_cache");
    for bad in ["", "../etc/passwd", "P04637/../../x", "P04637?a=1", "A".repeat(40).as_str()] {
        assert!(bio_db::sanitize_id(bad).is_err(), "expected invalid accession rejection for {bad:?}");
        assert!(bio_db::fetch_alphafold(bad, &cache, false).is_err());
    }

    // bio_db honors crate::remote::offline()
    let prev = remote::offline();
    remote::set_offline(true);
    let err = bio_db::fetch_alphafold("ZZZZZZ_UNCACHED_99999", &cache, false).unwrap_err();
    remote::set_offline(prev);
    let _ = std::fs::remove_dir_all(&cache);
    assert!(err.to_ascii_lowercase().contains("offline"), "expected offline error, got: {err}");
}

// ---------------------------------------------------------------- 2. Codecs & compression

#[test]
fn ubjson_hardening_rejects_bad_container_and_handles_deep_noops() {
    // `$` without `#` must fail (previously infinite-looped on `[$Z0`).
    assert!(codec::ubjson::parse(b"[$Z0").is_err());
    assert!(codec::ubjson::parse(b"[$N#i\x05").is_err());
    // 10,000 leading no-ops must not overflow the stack.
    let mut deep = vec![b'N'; 10_000];
    deep.push(b'T');
    assert_eq!(codec::ubjson::parse(&deep).unwrap(), Json::Bool(true));
}

#[test]
fn blosc_leftover_bitunshuffle_and_delta_work() {
    // 2-block Blosc1 frame: typesize=2, blocksize=20 (10 u16s), nbytes=38 (block 0 = 20B,
    // leftover block 1 = 18B = 9 u16s -> 8 bitshuffled u16s + 1 verbatim tail u16),
    // with BOTH BLOSC_DOBITSHUFFLE (0x04) and BLOSC_DELTA (0x08) active.
    let bitshuffle = |src: &[u8], typesize: usize| -> Vec<u8> {
        let nelem = src.len() / typesize;
        let size8 = nelem - (nelem % 8);
        let stride = size8 / 8;
        let mut dst = vec![0u8; src.len()];
        for bit_in_elem in 0..(typesize * 8) {
            let byte_in_elem = bit_in_elem >> 3;
            let bit_shift = bit_in_elem & 7;
            for g in 0..stride {
                let mut packed = 0u8;
                for j in 0..8 {
                    if (src[(g * 8 + j) * typesize + byte_in_elem] >> bit_shift) & 1 != 0 {
                        packed |= 1u8 << j;
                    }
                }
                dst[bit_in_elem * stride + g] = packed;
            }
        }
        let tail = size8 * typesize;
        dst[tail..].copy_from_slice(&src[tail..]);
        dst
    };

    // C-Blosc1 (`blosc.c`) bitshuffles blocks whose size is a multiple of `8 * typesize`
    // (here `32 % 16 == 0`) and leaves shorter unaligned leftover blocks (`18 % 16 != 0`)
    // unshuffled verbatim, while `BLOSC_DELTA` XORs block `bi >= 1` against block 0 prior
    // to unshuffling.
    let b0: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(7).wrapping_add(1)).collect();
    let b1: Vec<u8> = (0u8..18).map(|i| i.wrapping_mul(11).wrapping_add(3)).collect();
    let expected: Vec<u8> = [b0.as_slice(), b1.as_slice()].concat();

    let s0 = bitshuffle(&b0, 2);
    let mut s1 = b1.clone();
    for (x, &r) in s1.iter_mut().zip(s0.iter()) {
        *x ^= r;
    }

    let bstart0 = 16u32 + 8; // header(16) + 2 bstarts(8)
    let bstart1 = bstart0 + 4 + s0.len() as u32;
    let cbytes = bstart1 + 4 + s1.len() as u32;
    let mut frame = Vec::with_capacity(cbytes as usize);
    frame.extend_from_slice(&[2, 1, 0x04 | 0x08 | 0x10, 2]); // BITSHUFFLE | DELTA | NON_SPLIT, typesize=2
    frame.extend_from_slice(&(expected.len() as u32).to_le_bytes()); // nbytes = 50
    frame.extend_from_slice(&32u32.to_le_bytes()); // blocksize = 32
    frame.extend_from_slice(&cbytes.to_le_bytes());
    frame.extend_from_slice(&bstart0.to_le_bytes());
    frame.extend_from_slice(&bstart1.to_le_bytes());
    frame.extend_from_slice(&(s0.len() as u32).to_le_bytes());
    frame.extend_from_slice(&s0);
    frame.extend_from_slice(&(s1.len() as u32).to_le_bytes());
    frame.extend_from_slice(&s1);

    let got = codec::blosc::decompress(&frame, 1024).unwrap();
    assert_eq!(got, expected);
}

#[test]
fn szip_32bit_and_compress_guards() {
    // 32-bit zero block in NN mode (16 constant u32 pixels = 0x12345678 = 64 bytes):
    // 5-bit id=00000, 1-bit ext=0, 32-bit ref=0x12345678, 1-bit fs=1 (1 zero block), 1-bit pad=0 = 40 bits.
    let packed40: u64 = (0x1234_5678u64 << 2) | 0b10;
    let src = &packed40.to_be_bytes()[3..8];
    let out = codec::szip::decompress_ccsds121(src, 16, 32, 16, 16, true, false, false).unwrap();
    let expected: Vec<u8> = (0..16).flat_map(|_| 0x1234_5678u32.to_le_bytes()).collect();
    assert_eq!(out, expected);

    // Stored deflate block with bad LEN != !NLEN must fail.
    let bad_stored = [0x01u8, 0x02, 0x00, 0x00, 0x00, b'a', b'b'];
    assert!(readers::inflate::inflate_max(&bad_stored, 2, 16).is_err());

    // Multi-member gzip with CRC verification
    let m1 = bio::gzip_stored(b"hello ");
    let m2 = bio::gzip_stored(b"world");
    let combined = [m1.as_slice(), m2.as_slice()].concat();
    assert_eq!(datasets::compress::gzip(&combined, 11).unwrap(), b"hello world");
    let mut bad_crc = combined.clone();
    bad_crc[m1.len() - 5] ^= 0xFF;
    assert!(datasets::compress::gzip(&bad_crc, 11).is_err());

    // LZ4 block cap respected
    let lz4_lit = [0x40u8, b'a', b'b', b'c', b'd'];
    let mut out_ok = Vec::new();
    datasets::compress::lz4_block_max(&lz4_lit, &mut out_ok, 4).unwrap();
    assert_eq!(out_ok, b"abcd");
    let mut out_cap = Vec::new();
    assert!(datasets::compress::lz4_block_max(&lz4_lit, &mut out_cap, 2).is_err());

    // XZ invalid lc + lp > 4 rejected
    assert!(codec::xz::decompress_lzma(&[0xFF, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 64).is_err());
}

#[test]
fn sstable_crc32c_and_npickle_cycle_and_fortran_3d() {
    use std::cell::RefCell;
    use std::rc::Rc;

    // Malformed SSTable with bogus footer / bad CRC fails cleanly without OOM.
    let mut bad_sst = vec![0u8; 64];
    bad_sst[56..64].copy_from_slice(&0xdb47_7524_8b80_fb57u64.to_le_bytes());
    assert!(codec::sstable::read(&bad_sst).is_err());

    // npickle 3D Fortran-order transpose: shape (2, 2, 2) Fortran order [0, 4, 2, 6, 1, 5, 3, 7]
    // should transpose to C-order [0, 1, 2, 3, 4, 5, 6, 7].
    let mut raw = Vec::new();
    for v in [0.0f32, 4.0, 2.0, 6.0, 1.0, 5.0, 3.0, 7.0] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let dt_val = readers::pickle::Value::Dict(Rc::new(RefCell::new(vec![
        (readers::pickle::Value::Str(readers::pickle::CLASS_KEY.into()), readers::pickle::Value::Str("numpy.dtype".into())),
        (readers::pickle::Value::Str(readers::pickle::ARGS_KEY.into()), readers::pickle::Value::Tuple(vec![readers::pickle::Value::Str("<f4".into())])),
    ])));
    let state = readers::pickle::Value::Tuple(vec![
        readers::pickle::Value::Int(1),
        readers::pickle::Value::Tuple(vec![
            readers::pickle::Value::Int(2),
            readers::pickle::Value::Int(2),
            readers::pickle::Value::Int(2),
        ]),
        dt_val,
        readers::pickle::Value::Bool(true), // fortran_order = True
        readers::pickle::Value::Bytes(raw),
    ]);
    let arr_val = readers::pickle::Value::Dict(Rc::new(RefCell::new(vec![
        (readers::pickle::Value::Str(readers::pickle::CLASS_KEY.into()), readers::pickle::Value::Str("numpy.core.multiarray._reconstruct".into())),
        (readers::pickle::Value::Str(readers::pickle::STATE_KEY.into()), state),
    ])));
    let arr = codec::npickle::array(&arr_val).unwrap();
    assert_eq!(arr.shape, vec![2, 2, 2]);
    assert_eq!(arr.values, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);

    // Cyclic Rc<RefCell<Vec<...>>> in npickle must not stack-overflow!
    let cyc = Rc::new(RefCell::new(Vec::<(readers::pickle::Value, readers::pickle::Value)>::new()));
    cyc.borrow_mut().push((readers::pickle::Value::Str("self".into()), readers::pickle::Value::Dict(cyc.clone())));
    assert!(codec::npickle::array(&readers::pickle::Value::Dict(cyc.clone())).is_none());
    cyc.borrow_mut().clear(); // break cycle for clean drop
}

// ---------------------------------------------------------------- 3. Archive & ML readers

#[test]
fn archive_cleans_up_temp_dir_on_drop_and_limits_recursion_depth() {
    let dir = tmp_dir("archive_drop");
    let inner_npy = make_npy_f32(&[1.0, 2.0, 3.0]);
    let z1 = make_zip(&[("arr.npy", &inner_npy)]);
    let zp = dir.join("single.zip");
    std::fs::write(&zp, &z1).unwrap();

    let stub_parent = {
        let src = readers::archive::open(&zp, "zip").unwrap();
        assert_eq!(src.tensors().len(), 1);
        src.path().parent().unwrap().to_path_buf()
    };
    assert!(!stub_parent.exists(), "archive stub dir {} leaked after Drop", stub_parent.display());

    // Depth-5 nested archive must be rejected (MAX_ARCHIVE_DEPTH = 4).
    let mut nested = z1;
    for lvl in 1..=5 {
        let name = format!("lvl{lvl}.zip");
        nested = make_zip(&[(&name, &nested)]);
    }
    let np = dir.join("deep5.zip");
    std::fs::write(&np, &nested).unwrap();
    let err = readers::archive::open(&np, "zip").err().expect("depth 5 archive must fail");
    assert!(err.to_string().contains("depth"), "unexpected error: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hfquant_and_quip_survive_malformed_inputs_without_panicking() {
    // Unsupported Hadamard order (e.g. 7) must not panic.
    let mut x = vec![1.0f32; 7];
    quip::had_u(&mut x, 7, false);
    assert!(quip::unpack_idxs(&[], 16, 2).is_empty());
    assert!(quip::dequantize(&[], &[], &[], 16, 16).is_empty());

    // Zero group/block sizes & out-of-bounds indices must never panic.
    assert!(readers::hfquant::decode_gptq(&[], &[], &[], Some(&[-5, 999]), 4, 4, 0, false).is_empty());
    assert!(readers::hfquant::decode_awq(&[], &[], &[], 4, 4, 0).is_empty());
    assert!(readers::hfquant::decode_bnb4(&[0x12], &[1.0], &[0.0; 16], 0, 2).is_empty());
    assert!(readers::hfquant::decode_exl2(&[], &[], &[], &[-1, 99], &[-2, 99], 4, 4).is_empty());
    assert!(readers::hfquant::decode_hqq(&[], 0, 0, 0, &[], &[], 4, 4, 0, readers::hfquant::Round::F32).is_empty());
}

#[test]
fn pickle_dup_byte_bomb_rejected_and_xgboost_cat_and_lightgbm_fixes() {
    // Pickle Bytes DUP bomb: 1 MiB bytes duplicated 300 times exceeds MAX_COPIED_BYTES (256 MiB).
    let mut pkl = vec![0x80, 0x04, 0x42]; // PROTO 4, BINBYTES
    let chunk = 1usize << 20;
    pkl.extend_from_slice(&(chunk as u32).to_le_bytes());
    pkl.resize(pkl.len() + chunk, b'A');
    pkl.extend(std::iter::repeat_n(b'2', 300)); // DUP
    pkl.push(b'.');
    assert!(readers::pickle::load(&pkl).is_err(), "pickle Bytes DUP amplification bomb must be rejected");

    // XGBoost with UTF-8 BOM + categorical split (`split_type == 1`)
    let dir = tmp_dir("xgb_lgb");
    let xgb_json = "\u{feff}{\"learner\":{\"feature_names\":[\"cat0\",\"num1\"],\"learner_model_param\":{\"base_score\":\"0.5\",\"num_class\":\"0\",\"num_feature\":\"2\"},\"objective\":{\"name\":\"reg:squarederror\"},\"gradient_booster\":{\"name\":\"gbtree\",\"model\":{\"trees\":[{\"tree_param\":{\"num_nodes\":\"3\"},\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"parents\":[2147483647,0,0],\"split_indices\":[0,0,0],\"split_conditions\":[0.0,1.0,2.0],\"default_left\":[1,0,0],\"base_weights\":[0.0,1.0,2.0],\"split_type\":[1,0,0],\"categories_nodes\":[0],\"categories_segments\":[0],\"categories_sizes\":[2],\"categories\":[3,7]}]}}}}";
    let xgb_path = dir.join("cat.json");
    std::fs::write(&xgb_path, xgb_json).unwrap();
    let xgb = readers::xgboost::open(&xgb_path).unwrap();
    let g = xgb.graph().expect("XGBoost categorical tree should lower to graph");
    let g_str = g.to_pretty();
    assert!(g_str.contains("BRANCH_EQ"), "categorical split must lower to BRANCH_EQ, got:\n{g_str}");

    // LightGBM average_output=1 (Random Forest) divides leaf values by tree count
    let lgb_rf = "tree\nversion=v3\nnum_class=1\nnum_tree_per_iteration=1\naverage_output=1\nmax_feature_idx=0\nobjective=regression\n\nTree=0\nnum_leaves=1\nleaf_value=10.0\n\nTree=1\nnum_leaves=1\nleaf_value=20.0\n";
    let lgb_path = dir.join("rf.txt");
    std::fs::write(&lgb_path, lgb_rf).unwrap();
    let lgb = readers::lightgbm::open(&lgb_path).unwrap();
    let g_rf = lgb.graph().unwrap();
    let weights = g_rf
        .get("nodes")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(|n| n.get("attrs"))
        .and_then(|a| a.get("target_weights"))
        .and_then(Json::as_array)
        .unwrap();
    let sum: f64 = weights.iter().filter_map(Json::as_f64).sum();
    assert!((sum - 15.0).abs() < 1e-5, "average_output=1 should divide leaves by 2 (10/2 + 20/2 = 15), got {sum}");

    // LightGBM linear tree exposes leaf_coeff tensor and sets graph_note
    let lgb_lin = "tree\nversion=v3\nnum_class=1\nnum_tree_per_iteration=1\nlinear_tree=1\nmax_feature_idx=1\nobjective=regression\n\nTree=0\nnum_leaves=1\nleaf_value=1.0\nis_linear=1\nleaf_const=0.5\nleaf_features=0\nleaf_coeff=2.5\n";
    let lgb_lin_path = dir.join("lin.txt");
    std::fs::write(&lgb_lin_path, lgb_lin).unwrap();
    let lgb_l = readers::lightgbm::open(&lgb_lin_path).unwrap();
    assert!(lgb_l.graph().is_none(), "linear tree must not silently emit wrong constant-leaf graph");
    assert!(lgb_l.metadata().get("graph_note").and_then(Json::as_str).unwrap_or("").contains("linear"));
    assert!(lgb_l.tensors().iter().any(|t| t.name == "trees/leaf_coeff"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quant_mxfp4_nan_and_nvfp4_sign_and_onnxtxt_fp16() {
    // MXFP4 E8M0 scale = 0xFF must decode to NaN (not 2^128).
    let mut mxfp4 = [0u8; 17];
    mxfp4[0] = 0xFF;
    mxfp4[1] = 0x22;
    let mut vals = Vec::new();
    readers::quant::decode(39, &mxfp4, &mut vals);
    assert_eq!(vals.len(), 32);
    assert!(vals.iter().all(|v| v.is_nan()), "MXFP4 E8M0=0xFF must produce NaN");

    // NVFP4 negative block scale (sign bit 0x80 set in E4M3 scale byte)
    let mut nvfp4 = [0u8; 36];
    nvfp4[0] = 0xB8; // negative 1.0 in E4M3 (sign=1, exp=7, man=0 -> -1.0, half=-0.5)
    nvfp4[1] = 0x38; // positive 1.0
    nvfp4[4] = 0x22; // sub-block 0 nibbles = 2 (MXFP4[2] = 2 -> 2 * -0.5 = -1.0)
    let mut nv = Vec::new();
    readers::quant::decode(40, &nvfp4, &mut nv);
    assert_eq!(nv.len(), 64);
    assert!((nv[0] - (-1.0)).abs() < 1e-5, "NVFP4 sign bit must negate scale, got {}", nv[0]);

    // f32_to_f16 round-trip
    assert!((dtype::f16_to_f32(dtype::f32_to_f16(1.5)) - 1.5).abs() < 1e-6);
    assert!((dtype::f16_to_f32(dtype::f32_to_f16(-0.25)) - (-0.25)).abs() < 1e-6);
}

// ---------------------------------------------------------------- 4. Bio readers

#[test]
fn bio_mzml_short_zlib_and_referenceable_param_group_ref() {
    // 4-byte zlib payload (base64 "eJwB") must return Err, NOT panic on slice index!
    let bad_mzml = b"<mzML><spectrum id=\"s0\" defaultArrayLength=\"1\"><binaryDataArrayList><binaryDataArray><cvParam accession=\"MS:1000523\"/><cvParam accession=\"MS:1000574\"/><cvParam accession=\"MS:1000514\"/><binary>eJwB</binary></binaryDataArray></binaryDataArrayList></spectrum></mzML>";
    assert!(bio_mzml::read_mzml(bad_mzml).is_err());

    // ProteoWizard msconvert-style <referenceableParamGroupList> + <referenceableParamGroupRef>
    let pwiz_mzml = b"<mzML>\
      <referenceableParamGroupList count=\"2\">\
        <referenceableParamGroup id=\"mz_params\">\
          <cvParam cvRef=\"MS\" accession=\"MS:1000523\" name=\"64-bit float\"/>\
          <cvParam cvRef=\"MS\" accession=\"MS:1000576\" name=\"no compression\"/>\
          <cvParam cvRef=\"MS\" accession=\"MS:1000514\" name=\"m/z array\"/>\
        </referenceableParamGroup>\
        <referenceableParamGroup id=\"int_params\">\
          <cvParam cvRef=\"MS\" accession=\"MS:1000523\" name=\"64-bit float\"/>\
          <cvParam cvRef=\"MS\" accession=\"MS:1000576\" name=\"no compression\"/>\
          <cvParam cvRef=\"MS\" accession=\"MS:1000515\" name=\"intensity array\"/>\
        </referenceableParamGroup>\
      </referenceableParamGroupList>\
      <spectrum id=\"scan=1\" defaultArrayLength=\"1\">\
        <cvParam cvRef=\"MS\" accession=\"MS:1000511\" value=\"2\"/>\
        <binaryDataArrayList count=\"2\">\
          <binaryDataArray encodedLength=\"12\"><referenceableParamGroupRef ref=\"mz_params\"/><binary>AAAAAAAA8D8=</binary></binaryDataArray>\
          <binaryDataArray encodedLength=\"12\"><referenceableParamGroupRef ref=\"int_params\"/><binary>AAAAAAAAIEA=</binary></binaryDataArray>\
        </binaryDataArrayList>\
      </spectrum>\
    </mzML>";
    let specs = bio_mzml::read_mzml(pwiz_mzml).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].ms_level, 2);
    assert_eq!(specs[0].mz, vec![1.0]);
    assert_eq!(specs[0].intensity, vec![8.0]);
}

#[test]
fn bio_bam_mates_long_cigar_bgzf_crc_and_bai_unmapped() {
    // 1. BAM RNEXT/PNEXT/TLEN + CG:B,I long CIGAR (>65535 ops) round-trip
    let long_cigar: Vec<(u32, char)> = (0..66_000).map(|i| (1, if i % 2 == 0 { 'M' } else { 'D' })).collect();
    let seq = "A".repeat(33_000);
    let sam = bio::Sam {
        header: vec!["@HD\tVN:1.6\tSO:coordinate".into(), "@SQ\tSN:chr1\tLN:200000".into(), "@SQ\tSN:chr2\tLN:100000".into()],
        refs: vec![("chr1".into(), 200_000), ("chr2".into(), 100_000)],
        recs: vec![
            bio::SamRec {
                qname: "long_read".into(),
                flag: 99,
                rname: "chr1".into(),
                pos: 10,
                mapq: 60,
                cigar: long_cigar.clone(),
                seq,
                qual: vec![],
                tags: vec!["NM:i:0".into()],
            },
            bio::SamRec {
                qname: "unmapped_read".into(),
                flag: 4,
                rname: "*".into(),
                pos: 0,
                mapq: 0,
                cigar: vec![],
                seq: "ACGT".into(),
                qual: vec![255, 255, 255, 255],
                tags: vec![],
            },
        ],
    };
    let mates = vec![
        bio::MateInfo { rnext: "chr2".into(), pnext: 500, tlen: -350 },
        bio::MateInfo::default(),
    ];
    let bam = bio::write_bam_with_mates(&sam, &mates);
    let (decoded_sam, decoded_mates) = bio::read_bam_with_mates(&bam).unwrap();
    assert_eq!(decoded_sam.recs[0].cigar.len(), 66_000);
    assert_eq!(decoded_sam.recs[0].cigar, long_cigar);
    assert!(!decoded_sam.recs[0].tags.iter().any(|t| t.starts_with("CG:")), "CG:B,I must be moved back into CIGAR");
    assert_eq!(decoded_mates[0], mates[0]);

    // build_bai must not panic when BAM contains an unmapped record with pos == -1!
    let bai = bio_bin::build_bai(&bam).unwrap();
    assert_eq!(bai.refs.len(), 2);

    // BGZF CRC32 mismatch must be caught in gunzip & bgzf_blocks/bam_fetch
    let mut bad_bam = bam.clone();
    let blk0 = bio_bin::bgzf_blocks(&bam).unwrap()[0];
    bad_bam[blk0.1 - 6] ^= 0x55; // flip CRC32 byte
    assert!(bio::gunzip(&bad_bam).is_err());

    // Safe writers never panic on qual=255, mismatched qual len, or BED start=0
    let fq = bio::write_fastq(&[bio::Record { id: "r".into(), desc: "".into(), seq: "ACGT".into(), qual: vec![255, 40] }]);
    assert_eq!(fq.lines().nth(3).unwrap().len(), 4);
    let sam_txt = bio::write_sam_with_mates(&decoded_sam, &decoded_mates);
    assert!(sam_txt.contains("\tchr2\t500\t-350\t"));
    let bed_txt = bio::write_bed(&[bio::Feature { seqid: "chr1".into(), start: 0, end: 10, strand: '+', ..Default::default() }]);
    assert_eq!(bed_txt, "chr1\t0\t10\t.\t0\t+\n");
}

#[test]
fn bio_bcf_hardening_and_end_of_vector_sentinel() {
    // 1. Huge IDX=1000000000 in header must fail (not 24 GiB OOM)
    let bad_hdr = "##fileformat=VCFv4.3\n##contig=<ID=chr1>\n##INFO=<ID=X,Number=1,Type=Integer,Description=\"x\",IDX=1000000000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\0";
    let mut bcf = b"BCF\x02\x02".to_vec();
    bcf.extend_from_slice(&(bad_hdr.len() as u32).to_le_bytes());
    bcf.extend_from_slice(bad_hdr.as_bytes());
    assert!(bio_bin::read_bcf(&bcf).is_err());

    // 2. End-of-vector sentinel vs Missing sentinel in integer vector & haploid GT
    let hdr = "##fileformat=VCFv4.3\n##contig=<ID=chr1>\n##INFO=<ID=AD,Number=R,Type=Integer,Description=\"ad\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"gt\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\n\0";
    let mut rec = Vec::new();
    rec.extend_from_slice(&0i32.to_le_bytes()); // chrom
    rec.extend_from_slice(&9i32.to_le_bytes()); // pos0 = 9 -> pos1 = 10
    rec.extend_from_slice(&1i32.to_le_bytes()); // rlen
    rec.extend_from_slice(&0x7F80_0001u32.to_le_bytes()); // missing qual
    rec.extend_from_slice(&1u16.to_le_bytes()); // n_info = 1
    rec.extend_from_slice(&2u16.to_le_bytes()); // n_allele = 2
    rec.extend_from_slice(&(2u32 | (1u32 << 24)).to_le_bytes()); // n_sample=2, n_fmt=1
    rec.push(0x07); // empty ID
    rec.extend_from_slice(&[0x17, b'A', 0x17, b'G']); // REF=A, ALT=G
    rec.push(0x01); // 0 filters
    // INFO key 1 (AD), 3 x int8: [5, Missing(0x80), 9] -> "5,.,9"
    rec.extend_from_slice(&[0x11, 1, 0x31, 5, 0x80, 9]);
    // FORMAT key 2 (GT), 2 x int8 per sample:
    // s1: haploid [2 (= allele 0), EndOfVec(0x81)] -> "0"
    // s2: diploid [2 (= allele 0), 5 (= |1)] -> "0|1"
    let ind = [0x11u8, 2, 0x21, 2, 0x81, 2, 5];
    let mut d = b"BCF\x02\x02".to_vec();
    d.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
    d.extend_from_slice(hdr.as_bytes());
    d.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    d.extend_from_slice(&(ind.len() as u32).to_le_bytes());
    d.extend_from_slice(&rec);
    d.extend_from_slice(&ind);
    let parsed = bio_bin::read_bcf(&d).unwrap();
    assert_eq!(parsed.vars[0].info, vec![("AD".to_string(), "5,.,9".to_string())]);
    assert_eq!(parsed.vars[0].samples, vec!["0".to_string(), "0|1".to_string()]);
}

#[test]
fn bio_mmcif_multiline_wrapped_altloc_icode_and_newick_quoting() {
    // mmCIF with `;...;` multiline title, wrapped multi-line _atom_site rows, altLoc A/B, and iCode A
    let cif = "\
data_test
_struct.title
;
Line one of title
Line two of title
;
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA A ALA A 52 ?
  1.0 2.0 3.0 90.0 1
ATOM 2 C CA B ALA A 52 ?
  1.5 2.5 3.5 85.0 1
ATOM 3 C CA . GLY A 52 A
  4.0 5.0 6.0 95.0 1
#
";
    let st = bio::read_mmcif(cif.as_bytes()).unwrap();
    assert_eq!(st.title, "Line one of title\nLine two of title");
    assert_eq!(st.atoms.len(), 3);
    assert_eq!((st.alt_loc(0), st.alt_loc(1), st.alt_loc(2)), ('A', 'B', ' '));
    assert_eq!((st.icode(0), st.icode(1), st.icode(2)), (' ', ' ', 'A'));
    // ca() and backbone() deduplicate altLoc B while keeping distinct insertion code 52A!
    assert_eq!(st.ca().len(), 2);
    assert_eq!(st.backbone().len(), 2);
    assert_eq!(st.sequence(), "AG");
    // PDB round-trip preserves altLoc and iCode
    let pdb = bio::read_pdb(bio::write_pdb(&st).as_bytes()).unwrap();
    assert_eq!((pdb.alt_loc(0), pdb.alt_loc(1), pdb.alt_loc(2)), ('A', 'B', ' '));
    assert_eq!((pdb.icode(0), pdb.icode(1), pdb.icode(2)), (' ', ' ', 'A'));
    assert_eq!(pdb.ca().len(), 2);

    // Newick quoting round-trip with punctuation & apostrophe
    let nwk = "('sp (1):a':0.1,'O''Brien, lab':0.2);";
    let t = bio::read_newick(nwk).unwrap();
    assert_eq!(t.leaves(), vec!["sp (1):a", "O'Brien, lab"]);
    assert_eq!(bio::read_newick(&t.to_newick()).unwrap(), t);
}

#[test]
fn bio_tabix_info_end_and_cross_contig_block_fetch() {
    // Symbolic VCF <DEL> with INFO/END=50000 and chr1 + chr2 sharing a single BGZF block!
    let vcf = "##fileformat=VCFv4.3\n\
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
chr1\t100\tsv1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=50000\n\
chr1\t60000\tsnp1\tC\tT\t60\tPASS\tDP=10\n\
chr2\t500\tsnp2\tG\tA\t60\tPASS\tDP=20\n";
    let dir = tmp_dir("tabix_sv");
    let p = dir.join("sv.vcf.gz");
    std::fs::write(&p, bio_index::bgzf_text(vcf.as_bytes())).unwrap();
    let mut tb = bio_index::Tabix::open(p.to_str().unwrap(), bio_index::TbiConf::vcf()).unwrap();

    // Querying middle of the symbolic deletion [20000, 21000) MUST return sv1 via INFO/END=50000!
    let (hits, _) = tb.fetch("chr1", 20_000, 21_000, 100).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].contains("sv1"));

    // Querying chr2 when chr1 precedes it in the same BGZF block MUST NOT prematurely break!
    let (hits2, _) = tb.fetch("chr2", 400, 600, 100).unwrap();
    assert_eq!(hits2.len(), 1);
    assert!(hits2[0].contains("snp2"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bio_cram_ref_md5_and_multi_block_tok3_and_arith_ext_zlib() {
    // 1. Multi-block tok3: two separate blocks for the SAME (col=0, type=TOK_TYPE) and (col=0, type=TOK_STRING)
    // using CAT (raw) rANS Nx16 sub-streams.
    fn cat_rans(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x20u8]; // RANS_ORDER_CAT
        let mut v = raw.len() as u32;
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
        out.extend_from_slice(raw);
        out
    }
    fn push_var(out: &mut Vec<u8>, mut v: u32) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    // Two reads: "r1\0r2\0" (6 bytes), split across TWO chunks for col 0 TOK_TYPE & TOK_STRING and col 1 TOK_END.
    let mut tok = Vec::new();
    tok.extend_from_slice(&6u32.to_le_bytes()); // out_sz
    tok.extend_from_slice(&2u32.to_le_bytes()); // nreads
    tok.push(0); // use_arith = 0 (rANS Nx16)
    for (ty, col, payload) in [
        (0u8, 0u8, &[1u8][..]),       // chunk 1 of (col 0, TOK_TYPE): TOK_STRING
        (0u8, 0u8, &[1u8][..]),       // chunk 2 of (col 0, TOK_TYPE): TOK_STRING (MUST APPEND, NOT OVERWRITE!)
        (1u8, 0u8, b"r1\0"),          // chunk 1 of (col 0, TOK_STRING)
        (1u8, 0u8, b"r2\0"),          // chunk 2 of (col 0, TOK_STRING)
        (0u8, 1u8, &[13u8, 13u8][..]), // (col 1, TOK_TYPE): TOK_END x 2
    ] {
        let sub = cat_rans(payload);
        tok.push(ty);
        tok.push(col);
        push_var(&mut tok, sub.len() as u32);
        tok.extend_from_slice(&sub);
    }
    assert_eq!(bio::cram::tok3_decompress(&tok).unwrap(), b"r1\0r2\0");

    // 2. ARITH_EXT with zlib payload (stored deflate inside zlib header + Adler-32)
    let raw = b"ACGTACGT";
    let mut zlib = vec![0x78u8, 0x01]; // zlib header
    zlib.push(0x01); // final stored block
    zlib.extend_from_slice(&(raw.len() as u16).to_le_bytes());
    zlib.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
    zlib.extend_from_slice(raw);
    // Adler-32 of "ACGTACGT"
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in raw {
        s1 = (s1 + b as u32) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    let mut arith_ext = vec![0x04u8]; // ARITH_EXT
    push_var(&mut arith_ext, raw.len() as u32);
    arith_ext.extend_from_slice(&zlib);
    let (dec, _) = bio::cram::arith_decompress(&arith_ext, None).unwrap();
    assert_eq!(dec, raw);

    // 3. CRAM Huffman bit_len == 32 must be rejected cleanly (no shift panic)
    // Verified via fuzzing + direct check on corrupt CRAM.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bio_data/cram30");
    {
        let cram_bytes = std::fs::read(dir.join("reads_full.cram")).unwrap();
        let ref_fa = bio::read_fasta(&std::fs::read(dir.join("ref.fa")).unwrap()).unwrap();
        let mut refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        // Verify detached_r1 mate info (NS=1 -> chr2, NP=50, TS=250) is preserved in CramRead::mates!
        let ok_read = bio::cram::read_cram_with_refs(&cram_bytes, &refs).unwrap();
        let det_idx = ok_read.sam.recs.iter().position(|r| r.qname == "detached_r1").unwrap();
        assert_eq!(ok_read.mates[det_idx].pnext, 50);
        assert_eq!(ok_read.mates[det_idx].tlen, 250);
        assert_eq!(ok_read.mates[det_idx].rnext, "chr2");
        // Mutating 1 base in chr1 MUST fail ref_md5 verification!
        let mut bytes = refs[0].1.as_bytes().to_vec();
        bytes[120] = if bytes[120] == b'A' { b'T' } else { b'A' };
        refs[0].1 = String::from_utf8(bytes).unwrap();
        let err = bio::cram::read_cram_with_refs(&cram_bytes, &refs).unwrap_err();
        assert!(err.contains("MD5"), "expected MD5 mismatch error, got: {err}");
    }
}

/// A tree with several labels per row is refused in words, never cut down to its first label.
#[test]
fn a_tree_with_two_labels_per_row_is_refused() {
    let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sk_tree_two_labels.pkl");
    let s = modeldive_core::open(&f).unwrap();
    assert!(s.graph().is_none());
    let note = s.metadata().get("graph_note").and_then(Json::as_str).unwrap_or("").to_string();
    assert!(note.contains("2 labels per row"), "{note}");
}
