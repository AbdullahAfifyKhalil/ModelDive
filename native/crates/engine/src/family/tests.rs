use super::*;

fn fixtures() -> Vec<(String, Json)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/configs");
    let mut out: Vec<(String, Json)> = std::fs::read_dir(&dir)
        .expect("fixtures folder")
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .map(|e| {
            let text = std::fs::read_to_string(e.path()).unwrap_or_default();
            (e.file_name().to_string_lossy().into_owned(), Json::parse(&text).unwrap_or_default())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn evidence(case: &Json) -> Evidence {
    let get = |k: &str| case.get(k).cloned().unwrap_or_else(Json::object);
    let strs = |k: &str| case.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect::<Vec<_>>();
    Evidence {
        config: get("config"),
        model_index: get("model_index"),
        modules: case.get("modules").cloned().unwrap_or_default(),
        adapter: get("adapter"),
        pipeline_tag: case.get("pipeline_tag").and_then(Json::as_str).map(str::to_string),
        library: case.get("library").and_then(Json::as_str).map(str::to_string),
        tags: strs("tags"),
        gguf: get("gguf"),
        onnx_ops: case
            .get("onnx_ops")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(|p| {
                let a = p.as_array()?;
                Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_i64()? as usize))
            })
            .collect(),
        tensor_names: strs("tensors"),
        files: strs("files"),
        ct2_spec: case.get("ct2_spec").and_then(Json::as_str).map(str::to_string),
        trained: None,
    }
}

#[test]
fn fixture_corpus_detects_expected_families() {
    let cases = fixtures();
    assert!(cases.len() >= 60, "only {} fixtures", cases.len());
    let mut wrong = Vec::new();
    for (name, case) in &cases {
        let expect = case.get("expect").and_then(Json::as_str).unwrap_or("?");
        let m = detect_from(&evidence(case));
        if m.family.id != expect {
            wrong.push(format!("{name}: expected {expect}, got {} ({:?})", m.family.id, m.evidence.iter().map(|c| (c.source, c.value.clone(), c.family)).collect::<Vec<_>>()));
        }
        if expect != "unknown" {
            assert!(m.confidence > 0.3, "{name}: confidence {}", m.confidence);
            assert!(!m.evidence.is_empty(), "{name}: no evidence");
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn registry_is_consistent() {
    assert_eq!(FAMILIES.last().map(|f| f.id), Some("unknown"));
    let mut ids: Vec<&str> = FAMILIES.iter().map(|f| f.id).collect();
    ids.sort();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n, "duplicate family ids");
    // Every family a table points to exists.
    for (mt, fam) in model_types() {
        assert!(FAMILIES.iter().any(|f| f.id == fam), "{mt} points to missing family {fam}");
    }
    let mut seen = std::collections::HashSet::new();
    for (mt, _) in model_types() {
        assert!(seen.insert(mt), "model type {mt} listed twice");
    }
    assert!(model_types().len() > 350, "{} model types", model_types().len());
}

#[test]
fn model_card_front_matter() {
    let card = "---\nlicense: mit\nlibrary_name: sentence-transformers\npipeline_tag: sentence-similarity\ntags:\n- sentence-transformers\n- feature-extraction\nlanguage: en\n---\n# x";
    let (p, l, t) = card_fields(card);
    assert_eq!(p.as_deref(), Some("sentence-similarity"));
    assert_eq!(l.as_deref(), Some("sentence-transformers"));
    assert_eq!(t, vec!["sentence-transformers", "feature-extraction"]);
}

#[test]
fn empty_evidence_is_unknown() {
    let m = detect_from(&Evidence::default());
    assert_eq!(m.family.id, "unknown");
    assert_eq!(m.confidence, 0.0);
}

/// Writes ../research/coverage.md from the registry:
/// `cargo test -p modeldive-engine coverage_report -- --ignored --nocapture`
#[test]
#[ignore]
fn coverage_report() {
    let md = coverage_markdown();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../research/coverage.md");
    std::fs::write(&path, &md).expect("write coverage.md");
    println!("{md}");
}

/// Other model files beside the opened one are not evidence about it.
#[test]
fn neighbour_model_files_are_not_evidence() {
    let dir = std::env::temp_dir().join(format!("modeldive-family-neighbours-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    for n in ["net.keras", "trees.joblib", "boost.cbm", "config.json"] {
        let _ = std::fs::write(dir.join(n), b"{}");
    }
    let e = evidence_for_path(&dir.join("net.keras"));
    assert!(e.files.contains(&"net.keras".to_string()));
    assert!(e.files.contains(&"config.json".to_string()));
    assert!(!e.files.iter().any(|f| f == "trees.joblib" || f == "boost.cbm"), "{:?}", e.files);
    assert_ne!(detect_from(&e).family.id, "classical");
    // The folder itself is a repo: everything in it counts.
    let all = evidence_for_path(&dir);
    assert!(all.files.contains(&"trees.joblib".to_string()));
    let _ = std::fs::remove_dir_all(&dir);
}
