    use super::*;

    #[test]
    fn itf8_and_ltf8_boundaries() {
        // 1-byte (0, 127), 2-byte (128), 3-byte (16384), 4-byte (0x00454f46 "EOF"), 5-byte (-1, i32::MIN).
        let cases: &[(&[u8], i32)] = &[
            (&[0x00], 0),
            (&[0x7f], 127),
            (&[0x80, 0x80], 128),
            (&[0xc0, 0x40, 0x00], 16384),
            (&[0xe0, 0x45, 0x4f, 0x46], 0x0045_4f46),
            (&[0xff, 0xff, 0xff, 0xff, 0x0f], -1),
            (&[0xf8, 0x00, 0x00, 0x00, 0x00], i32::MIN),
        ];
        for &(bytes, want) in cases {
            let mut p = 0;
            assert_eq!(read_itf8(bytes, &mut p).unwrap(), want);
            assert_eq!(p, bytes.len());
        }
        let lcases: &[(&[u8], i64)] = &[
            (&[0x00], 0),
            (&[0x7f], 127),
            (&[0x80, 0x80], 128),
            (&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], -1),
            (&[0xff, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef], 0x0123_4567_89ab_cdef),
        ];
        for &(bytes, want) in lcases {
            let mut p = 0;
            assert_eq!(read_ltf8(bytes, &mut p).unwrap(), want);
            assert_eq!(p, bytes.len());
        }
    }

    #[test]
    fn sub_matrix_decoding() {
        // Default SM [0x1b; 5] maps 0..3 -> C,G,T,N for ref A.
        let m = decode_sub_matrix(&[0x1b; 5]);
        assert_eq!(m[0], [b'C', b'G', b'T', b'N']);
        // Custom permutation for ref A: T=0, C=1, G=2, N=3 -> (1<<6)|(2<<4)|(0<<2)|3 = 0x63.
        let m2 = decode_sub_matrix(&[0x63, 0x1b, 0x1b, 0x1b, 0x1b]);
        assert_eq!(m2[0], [b'T', b'C', b'G', b'N']);
    }

    #[test]
    fn rejects_corrupt_and_wrong_version() {
        assert!(read_cram(b"NOTCRAM").is_err());
        let mut v2 = vec![0u8; 26];
        v2[..4].copy_from_slice(b"CRAM");
        v2[4] = 2;
        v2[5] = 1;
        assert!(read_cram(&v2).unwrap_err().contains("v2.1"));
    }

    #[test]
    fn interop_python_cram3_all_codecs_and_features() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_bio/fixtures");
        if !dir.join("expect.json").exists() {
            return;
        }
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();

        let check_recs = |got: &[SamRec], want_arr: &crate::Json, label: &str| {
            let want = want_arr.as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{label}: record count");
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.qname, w.get("qname").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] qname");
                assert_eq!(g.flag as i64, w.get("flag").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] flag");
                assert_eq!(g.rname, w.get("rname").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] rname");
                assert_eq!(g.pos as i64, w.get("pos").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] pos");
                assert_eq!(g.mapq as i64, w.get("mapq").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] mapq");
                assert_eq!(crate::bio::cigar_string(&g.cigar), w.get("cigar").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] cigar");
                assert_eq!(g.seq, w.get("seq").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] seq");
                let wq: Vec<u8> = w.get("qual").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect();
                assert_eq!(g.qual, wq, "{label}[{i}] qual");
                let wt: Vec<String> = w.get("tags").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
                assert_eq!(g.tags, wt, "{label}[{i}] tags");
            }
        };

        // 1. Full feature & all-codec (raw, gzip, bzip2, lzma, rans0, rans1) reference-compressed CRAM v3.0.
        let full_bytes = std::fs::read(dir.join("reads_full.cram")).unwrap();
        let full = read_cram_with_refs(&full_bytes, &refs).unwrap();
        assert_eq!((full.major, full.minor), (3, 0));
        assert_eq!(full.missing_ref_slices, 0);
        for c in ["raw", "gzip", "bzip2", "lzma", "rans0", "rans1"] {
            assert!(full.codecs_used.iter().any(|x| x == c), "missing codec {c} in {:?}", full.codecs_used);
        }
        check_recs(&full.sam.recs, expect.get("reads_full").unwrap(), "reads_full");

        // Without external FASTA: gracefully flags missing_ref_slices while preserving coordinates, CIGAR, tags, qualities.
        let no_fa = read_cram_with_refs(&full_bytes, &[]).unwrap();
        assert_eq!(no_fa.missing_ref_slices, 1);
        assert_eq!(no_fa.sam.recs.len(), full.sam.recs.len());
        assert_eq!(no_fa.sam.recs[1].cigar, full.sam.recs[1].cigar);
        assert_eq!(no_fa.sam.recs[0].tags, full.sam.recs[0].tags);

        // summarize() works on CRAM v3.0 directly.
        let sum = crate::bio::summarize("reads_full.cram", &full_bytes).unwrap();
        assert_eq!(sum.get("format").and_then(crate::Json::as_str), Some("CRAM"));
        assert_eq!(sum.get("records").and_then(crate::Json::as_i64), Some(8));
        assert_eq!(sum.get("mapped").and_then(crate::Json::as_i64), Some(6));
        assert_eq!(sum.get("missing_reference").and_then(crate::Json::as_bool), Some(true));

        // Corrupting a byte inside a container/block must fail CRC32 verification.
        let mut tampered = full_bytes.clone();
        tampered[40] ^= 0x01;
        assert!(read_cram(&tampered).is_err(), "tampered CRAM must fail CRC32");

        // 2. Embedded-reference CRAM (no external FASTA needed!).
        let emb_bytes = std::fs::read(dir.join("reads_embedded.cram")).unwrap();
        let emb = read_cram_with_refs(&emb_bytes, &[]).unwrap();
        assert!(emb.used_embedded_ref);
        assert_eq!(emb.missing_ref_slices, 0);
        check_recs(&emb.sam.recs, expect.get("reads_embedded").unwrap(), "reads_embedded");

        // 3. Reference-free CRAM (RR=0, auto-generated read names RN=0, rANS O0 + O1).
        let nr_bytes = std::fs::read(dir.join("reads_noref.cram")).unwrap();
        let nr = read_cram_with_refs(&nr_bytes, &[]).unwrap();
        assert_eq!(nr.missing_ref_slices, 0);
        check_recs(&nr.sam.recs, expect.get("reads_noref").unwrap(), "reads_noref");

        // 4. Genome browser fixture (48 reads + ref_browser.fa).
        let br_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref_browser.fa")).unwrap()).unwrap();
        let br_refs: Vec<(String, String)> = br_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let br = read_cram_with_refs(&std::fs::read(dir.join("reads_browser.cram")).unwrap(), &br_refs).unwrap();
        assert_eq!(br.missing_ref_slices, 0);
        assert_eq!(br.sam.recs.len(), 48);

        // 5. rANS 4x8 order-0 & order-1 edge cases (empty, 1..7 B, all 256 byte values, 0x00/0xff runs, RLE wrap).
        if dir.join("rans_edges.json").exists() {
            let rows = crate::Json::parse(&std::fs::read_to_string(dir.join("rans_edges.json")).unwrap()).unwrap();
            for (i, row) in rows.as_array().unwrap().iter().enumerate() {
                let bytes_of = |k: &str| -> Vec<u8> { row.get(k).unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect() };
                let raw = bytes_of("raw");
                let (d0, o0) = rans4x8_decompress(&bytes_of("o0")).unwrap();
                assert_eq!((o0, d0), (0, raw.clone()), "rANS O0 edge case {i}");
                let (d1, o1) = rans4x8_decompress(&bytes_of("o1")).unwrap();
                assert_eq!((o1, d1), (1, raw), "rANS O1 edge case {i}");
            }
        }
    }

    #[test]
    fn cram31_all_codecs_and_edge_vectors() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_bio/fixtures");
        if !dir.join("expect_cram31.json").exists() {
            return;
        }
        let bytes_of = |obj: &crate::Json, k: &str| -> Vec<u8> {
            obj.get(k).unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect()
        };

        // 1. Standalone codec edge cases (Method 5 rANS Nx16, Method 6 Arith, Method 7 FQZcomp, Method 8 tok3).
        let edges = crate::Json::parse(&std::fs::read_to_string(dir.join("codec_edges.json")).unwrap()).unwrap();
        for row in edges.get("streams").unwrap().as_array().unwrap() {
            let label = row.get("label").and_then(crate::Json::as_str).unwrap();
            let raw = bytes_of(row, "raw");
            for key in [
                "rans16_o0_4",
                "rans16_o1_4",
                "rans16_o1_10b_comp",
                "rans16_o0_32",
                "rans16_o1_32",
                "rans16_stripe4",
                "rans16_rle_comp",
                "rans16_rle_raw",
                "rans16_cat_nosz",
                "rans16_pack",
                "rans16_pack_rle",
            ] {
                if row.get(key).is_some() {
                    let comp = bytes_of(row, key);
                    let (dec, _) = rans_nx16_decompress(&comp, Some(raw.len())).unwrap_or_else(|e| panic!("{label}/{key}: {e}"));
                    assert_eq!(dec, raw, "rANS Nx16 mismatch on {label}/{key}");
                }
            }
            for key in [
                "arith_o0",
                "arith_o1",
                "arith_stripe4",
                "arith_rle_comp",
                "arith_rle_raw",
                "arith_cat_nosz",
                "arith_ext_bz2",
                "arith_ext_rans",
                "arith_pack",
                "arith_pack_rle",
            ] {
                if row.get(key).is_some() {
                    let comp = bytes_of(row, key);
                    let (dec, _) = arith_decompress(&comp, Some(raw.len())).unwrap_or_else(|e| panic!("{label}/{key}: {e}"));
                    assert_eq!(dec, raw, "Arith mismatch on {label}/{key}");
                }
            }
        }

        let fqz = edges.get("fqz").unwrap();
        assert_eq!(fqzcomp_decompress(&bytes_of(fqz, "comp")).unwrap(), bytes_of(fqz, "raw"), "FQZcomp standalone edge vector");

        let tok3 = edges.get("tok3").unwrap();
        let tok3_want = bytes_of(tok3, "raw");
        assert_eq!(tok3_decompress(&bytes_of(tok3, "rans")).unwrap(), tok3_want, "tok3 (rANS Nx16) standalone");
        assert_eq!(tok3_decompress(&bytes_of(tok3, "arith")).unwrap(), tok3_want, "tok3 (Arith) standalone");

        // 2. Full CRAM v3.1 file exercising all 4 new codecs in real CRAM v3.1 containers/slices.
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect_cram31.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref31.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let cram_bytes = std::fs::read(dir.join("cram31_all_codecs.cram")).unwrap();
        let cr = read_cram_with_refs(&cram_bytes, &refs).unwrap();
        assert_eq!((cr.major, cr.minor), (3, 1));
        assert_eq!(cr.missing_ref_slices, 0);
        for c in ["rans_nx16", "arith", "fqzcomp", "tok3"] {
            assert!(cr.codecs_used.iter().any(|x| x == c), "missing CRAM v3.1 codec {c} in {:?}", cr.codecs_used);
        }

        let want = expect.get("cram31_all").unwrap().as_array().unwrap();
        assert_eq!(cr.sam.recs.len(), want.len());
        for (i, (g, w)) in cr.sam.recs.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.qname, w.get("qname").and_then(crate::Json::as_str).unwrap(), "rec[{i}] qname");
            assert_eq!(g.flag as i64, w.get("flag").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] flag");
            assert_eq!(g.rname, w.get("rname").and_then(crate::Json::as_str).unwrap(), "rec[{i}] rname");
            assert_eq!(g.pos as i64, w.get("pos").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] pos");
            assert_eq!(g.mapq as i64, w.get("mapq").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] mapq");
            assert_eq!(crate::bio::cigar_string(&g.cigar), w.get("cigar").and_then(crate::Json::as_str).unwrap(), "rec[{i}] cigar");
            assert_eq!(g.seq, w.get("seq").and_then(crate::Json::as_str).unwrap(), "rec[{i}] seq");
            let wq: Vec<u8> = w.get("qual").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect();
            assert_eq!(g.qual, wq, "rec[{i}] qual");
        }

        // summarize() reports version 3.1 and all 4 new codecs.
        let sum = crate::bio::summarize("cram31_all_codecs.cram", &cram_bytes).unwrap();
        assert_eq!(sum.get("version").and_then(crate::Json::as_str), Some("3.1"));
        assert_eq!(sum.get("records").and_then(crate::Json::as_i64), Some(want.len() as i64));
    }

    #[test]
    fn crai_indexed_cram_slice_level_streaming() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_bio/fixtures");
        if !dir.join("multi_slice_v31.cram").exists() {
            return;
        }
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect_cram31.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref_multi.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let cram_path = dir.join("multi_slice_v31.cram").to_string_lossy().into_owned();
        let total_slices = expect.get("multi_total_slices").and_then(crate::Json::as_i64).unwrap() as usize;

        // 1. Streaming CRAI builder agrees entry-for-entry with Python-written .crai, and write/read round-trips.
        let disk_crai = read_crai(&std::fs::read(format!("{cram_path}.crai")).unwrap()).unwrap();
        let built_crai = build_crai_from_file(&cram_path).unwrap();
        assert_eq!(built_crai, disk_crai, "streaming built .crai must match spec-written .crai");
        assert_eq!(read_crai(&write_crai(&built_crai)).unwrap(), built_crai);
        assert_eq!(built_crai.entries.len(), total_slices);

        // 2. IndexedCram::open reads ONLY SAM header container and .crai (0 slices decoded on open!).
        let mut ic = IndexedCram::open(&cram_path, &refs).unwrap();
        assert!(ic.from_file);
        assert_eq!((ic.major, ic.minor), (3, 1));
        assert_eq!(ic.slices_decoded, 0);

        let full = read_cram_with_refs(&std::fs::read(&cram_path).unwrap(), &refs).unwrap();
        assert_eq!(full.sam.recs.len(), expect.get("multi_total_recs").and_then(crate::Json::as_i64).unwrap() as usize);

        for q in expect.get("queries").unwrap().as_array().unwrap() {
            let chrom = q.get("chrom").and_then(crate::Json::as_str).unwrap();
            let beg = q.get("beg").and_then(crate::Json::as_i64).unwrap();
            let end = q.get("end").and_then(crate::Json::as_i64).unwrap();
            let max_sl = q.get("max_slices").and_then(crate::Json::as_i64).unwrap() as usize;
            let want: Vec<String> = q.get("names").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let (recs, decoded_now) = ic.fetch(chrom, beg, end, usize::MAX).unwrap();
            let mut got: Vec<String> = recs.iter().map(|r| r.qname.clone()).collect();
            got.sort();
            assert_eq!(got, want, "CRAI fetch {chrom}:{beg}-{end}");
            assert!(decoded_now <= max_sl && decoded_now < total_slices, "decoded {decoded_now} slices (max {max_sl} of {total_slices})");
            // Verify every fetched record matches the full in-memory CRAM decode byte-for-byte!
            for r in &recs {
                let full_rec = full.sam.recs.iter().find(|x| x.qname == r.qname).unwrap();
                assert_eq!(r, full_rec, "record mismatch for {}", r.qname);
            }
        }
        assert!(ic.slices_decoded < total_slices, "total slices decoded ({}) must stay < total slices ({total_slices})", ic.slices_decoded);

        // 3. Opening without .crai on disk builds index by streaming headers without decoding data blocks.
        let copy_path = std::env::temp_dir().join(format!("md_crai_nofile_{}.cram", std::process::id())).to_string_lossy().into_owned();
        std::fs::copy(&cram_path, &copy_path).unwrap();
        let mut ic2 = IndexedCram::open(&copy_path, &[]).unwrap();
        assert!(!ic2.from_file);
        assert_eq!(ic2.crai, disk_crai);
        let (r_nofa, sl1) = ic2.fetch("chr1", 10150, 10400, usize::MAX).unwrap();
        assert_eq!(sl1, 1);
        assert!(ic2.missing_ref_slices > 0 && !r_nofa.is_empty());
        ic2.set_refs(&refs);
        let (r_fa, sl2) = ic2.fetch("chr1", 10150, 10400, usize::MAX).unwrap();
        assert_eq!(sl2, 1);
        assert_eq!(ic2.missing_ref_slices, 0);
        assert!(!r_fa[0].seq.contains('N'));
        let _ = std::fs::remove_file(&copy_path);
    }
