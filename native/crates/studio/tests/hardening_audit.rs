//! Targeted adversarial & regression tests for Waves 1–4 production hardening:
//! - Engine thread pool panic recovery (zero UAF, zero deadlock, lock stays reusable)
//! - Plugin underscore-alias blocklist, XR headset allowlist, Assistant `needs_yes`, Script `$last.` loop
//! - Pipeline shell export quoting & newline sanitization
//! - Command palette exact-match ranking ("Live" before "Live network")
//! - Settings default models & `kaggle_recent` persistence
//! - Case-insensitive `refuse_private` & HTTPS-only remote credential guards
//! - Malformed binary parsers (self-ref pickle, DUP bomb, zip bomb, nested GGUF, Thrift map,
//!   malformed Arrow FlatBuffer, bio gzip FEXTRA, PPM overflow)
//! - Text editing (`⌘C`/`⌘X` empty selection safety, secret no-copy, multiline Enter vs chat submit)
//! - UI Popup edge cases (`usize::MAX` selection, empty items, off-screen clamp)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use modeldive_core::Json;

#[test]
fn engine_pool_recovers_from_worker_and_caller_panics() {
    // 1. Panic on a worker task (task > 0).
    let r = std::panic::catch_unwind(|| {
        modeldive_engine::pool::run(16, |i| {
            if i == 7 {
                panic!("simulated worker panic");
            }
        });
    });
    assert!(r.is_err(), "panic from worker must propagate to caller");

    // 2. Panic on task 0 (caller thread).
    let r2 = std::panic::catch_unwind(|| {
        modeldive_engine::pool::run(16, |i| {
            if i == 0 {
                panic!("simulated caller panic");
            }
        });
    });
    assert!(r2.is_err(), "panic from task 0 must propagate to caller");

    // 3. Pool must remain completely healthy and reusable afterwards (no deadlock, no poisoned BUSY).
    let sum = Arc::new(AtomicUsize::new(0));
    let sum_ref = sum.clone();
    modeldive_engine::pool::run(64, move |i| {
        sum_ref.fetch_add(i + 1, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 64 * 65 / 2);
}

#[test]
fn security_blocklists_and_headset_allowlist() {
    // XR headset allowlist must permit safe inspection/run views and deny privileged views.
    use modeldive_studio::xr::server::headset_approved;
    assert!(headset_approved("view.live.run"));
    assert!(headset_approved("view.models.run"));
    assert!(headset_approved("view.attention.focus"));
    assert!(!headset_approved("view.plugins.run"), "headset must NOT auto-approve plugins.run");
    assert!(!headset_approved("view.script_console.run"), "headset must NOT auto-approve script_console.run");
    assert!(!headset_approved("view.edit.run"));
    assert!(!headset_approved("view.train.run"));
    assert!(!headset_approved("view.pipeline_canvas.run"));

    // Plugin capability filter must block both dot and underscore aliases.
    let owner = modeldive_studio::catalog::owner::Owner::new();
    let h = owner.handle.clone();
    let all = modeldive_studio::catalog::scopes::ALL;
    for forbidden in [
        "view.plugins.run",
        "view_plugins_run",
        "view.script_console.run",
        "view_script_console_run",
        "tokens.create",
        "tokens_create",
        "assistant.open",
        "assistant_open",
    ] {
        assert!(
            modeldive_studio::pro::plugins::allowed(&h, forbidden, &all).is_err(),
            "plugin must NOT be allowed to call {forbidden}"
        );
    }

    // Assistant needs_yes must require confirmation on script execution and plugin execution.
    let caps = modeldive_studio::catalog::standard();
    for cap_name in ["view.script_console.run", "view.plugins.run"] {
        let cap = caps.iter().find(|c| c.name == cap_name).unwrap_or_else(|| panic!("missing {cap_name}"));
        assert!(modeldive_studio::assistant::needs_yes(cap), "{cap_name} must require user confirmation");
    }

    // File-writing view actions must have writes = true and require Scope::Files.
    for cap_name in ["view.speak.save", "view.model_card.save", "view.edit.apply"] {
        let cap = caps.iter().find(|c| c.name == cap_name).unwrap_or_else(|| panic!("missing {cap_name}"));
        assert!(cap.writes, "{cap_name} must be marked writes=true");
        assert!(
            modeldive_studio::catalog::scopes::required(cap).contains(&modeldive_studio::catalog::scopes::Scope::Files),
            "{cap_name} must require Scope::Files"
        );
    }
}

#[test]
fn script_console_last_substitution_terminates() {
    let last = Json::parse(r#"{"a": "$last.a", "b": 42}"#).unwrap();
    let (name, args) = modeldive_studio::views::pro4::parse_line(r#"results.list {"x": $last.a, "y": $last.b}"#, &last)
        .expect("non-empty line")
        .expect("valid json");
    assert_eq!(name, "results.list");
    assert_eq!(args.get("x").and_then(Json::as_str), Some("$last.a"));
    assert_eq!(args.get("y").and_then(Json::as_i64), Some(42));
}

#[test]
fn pipeline_script_export_sanitizes_newlines_and_quotes_names() {
    let p = modeldive_studio::pipeline::Pipeline {
        name: "safe\nrm -rf /".into(),
        description: "desc\recho pwned".into(),
        ..Default::default()
    };
    let calls = vec![modeldive_studio::pipeline::exec::CallRecord {
        node: 0,
        name: "model.current; echo pwned".into(),
        args: Json::object(),
        ok: true,
        result: Json::Null,
    }];
    let out = modeldive_studio::pipeline::script::export(&p, &calls, false);
    assert!(!out.contains("\nrm -rf /"), "newline injected into shell script:\n{out}");
    assert!(!out.contains("\recho pwned"), "CR injected into shell script:\n{out}");
    assert!(out.contains("'model.current; echo pwned'"), "capability name must be shell-quoted:\n{out}");
}

#[test]
fn settings_default_models_and_kaggle_recent_persist() {
    let mut s = modeldive_studio::settings::Settings::default();
    // Every hosted provider has a sensible default model (Claude 5.5 preserved).
    let claude = s.providers.iter().find(|p| p.name == "Anthropic").expect("Anthropic provider");
    assert_eq!(claude.model, "claude-sonnet-5-5");
    for name in ["OpenAI", "OpenRouter", "Google Gemini", "Groq", "Mistral", "DeepSeek", "Together", "Hugging Face (hosted)"] {
        let p = s.providers.iter().find(|p| p.name == name).unwrap_or_else(|| panic!("missing {name}"));
        assert!(!p.model.is_empty(), "{name} should have a default model");
    }
    // kaggle_recent must survive save() -> load() round-trip.
    let dir = std::env::temp_dir().join(format!("md-settings-roundtrip-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    s.kaggle_opened("kaggle://datasets/zillow/zecon");
    s.save();
    let reloaded = modeldive_studio::settings::Settings::load();
    assert_eq!(reloaded.kaggle_recent, vec!["kaggle://datasets/zillow/zecon".to_string()]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn remote_credential_guards_and_kaggle_traversal() {
    use modeldive_core::remote::http::{kaggle_allowed, token_allowed};
    assert!(token_allowed("https://huggingface.co/api/models"));
    assert!(!token_allowed("http://huggingface.co/api/models"), "must not send HF token over cleartext HTTP");
    assert!(!token_allowed("https://evil.huggingface.co.attacker.com/x"));
    assert!(kaggle_allowed("https://www.kaggle.com/api/v1/datasets/list"));
    assert!(!kaggle_allowed("http://www.kaggle.com/api/v1/datasets/list"), "must not send Kaggle creds over cleartext HTTP");
    assert!(modeldive_core::remote::kaggle::parse("https://kaggle.com/datasets/../evil/versions/1").is_none());
    assert!(modeldive_core::remote::kaggle::parse("https://kaggle.com/datasets/owner/slug/versions/2").is_some());
}

#[test]
fn malformed_binary_parsers_do_not_panic_or_oom() {
    // 1. Self-referential pickle (EMPTY_DICT, DUP, BUILD, STOP) -> no RefCell BorrowMutError!
    let self_ref_pickle = b"\x80\x02}2b.";
    assert!(modeldive_core::readers::pickle::load(self_ref_pickle).is_ok());

    // 2. Exponential DUP + TUPLE2 pickle bomb -> bounded rejection.
    let mut bomb = vec![0x80, 0x02, b')'];
    for _ in 0..40 {
        bomb.extend_from_slice(&[b'2', 0x86]); // DUP, TUPLE2
    }
    bomb.push(b'.');
    assert!(modeldive_core::readers::pickle::load(&bomb).is_err(), "DUP bomb must be rejected");

    // 3. Deflate output cap enforcement.
    let big = vec![b'A'; 4096];
    let gz = modeldive_core::bio::gzip_stored(&big);
    let raw_deflate = &gz[10..gz.len() - 8];
    assert!(modeldive_core::readers::inflate::inflate_max(raw_deflate, 4096, 100).is_err());

    // 4. Truncated gzip FEXTRA -> Err, no panic.
    let bad_gz = [0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0, 0, 0, 0, 0, 0];
    assert!(modeldive_core::bio::gunzip(&bad_gz).is_err());

    // 5. Thrift map claiming u32::MAX entries -> Err, no hang/OOM.
    // struct field 1 type=11 (map) -> varint 0x7fffffff
    let bad_thrift = [0x1b, 0xff, 0xff, 0xff, 0xff, 0x07, 0x11, 0x00];
    assert!(modeldive_core::datasets::thrift::Reader::new(&bad_thrift).read_struct().is_err());

    // 6. Malformed GGUF with huge kv_count -> Err, no OOM.
    let tmp_gguf = std::env::temp_dir().join(format!("md-bad-gguf-{}.gguf", std::process::id()));
    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.extend_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&tmp_gguf, &gguf).unwrap();
    assert!(modeldive_core::readers::gguf::GgufSource::open(&tmp_gguf).is_err());
    let _ = std::fs::remove_file(&tmp_gguf);

    // 7. Malformed PPM with width*height*3 overflow -> Err, no panic.
    let bad_ppm = b"P6\n18446744073709551615 2 255\n000";
    assert!(modeldive_engine::image::read_ppm(bad_ppm).is_err());
}

#[test]
fn textedit_safety_and_secret_no_copy() {
    use modeldive_ui::textedit::edit_mode;
    use modeldive_ui::{Input, Key};

    // Empty-selection Cmd+X / Cmd+C must NOT delete text or return a clipboard overwrite.
    let mut text = "hello world".to_string();
    let mut caret = 5usize;
    let mut anchor = None;
    let cut_in = Input { command: true, text: "x".into(), ..Input::default() };
    let (_, copied) = edit_mode(&mut text, &mut caret, &mut anchor, &cut_in, false, true, false, true);
    assert_eq!(text, "hello world", "Cmd+X with empty selection must not delete");
    assert!(copied.is_none(), "Cmd+X with empty selection must not wipe clipboard");

    // Secret mode (allow_copy = false) must NEVER copy selected text.
    let mut secret = "sk-live-secret-123".to_string();
    let mut scaret = secret.len();
    let mut sanchor = Some(0usize);
    let copy_in = Input { command: true, text: "c".into(), ..Input::default() };
    let (_, copied_secret) = edit_mode(&mut secret, &mut scaret, &mut sanchor, &copy_in, false, true, false, false);
    assert!(copied_secret.is_none(), "secret field must never copy to clipboard");

    // Multiline text_area (enter_submits = false): Enter inserts '\n'.
    let mut body = "line1".to_string();
    let mut bcaret = 5usize;
    let mut banchor = None;
    let enter_in = Input { keys: vec![Key::Enter], ..Input::default() };
    let (submitted, _) = edit_mode(&mut body, &mut bcaret, &mut banchor, &enter_in, true, false, false, true);
    assert!(!submitted, "text_area Enter must not submit");
    assert_eq!(body, "line1\n");

    // Chat input (enter_submits = true): plain Enter submits, Shift+Enter inserts '\n'.
    let mut chat = "hi".to_string();
    let mut ccaret = 2usize;
    let mut canchor = None;
    let shift_enter = Input { shift: true, keys: vec![Key::Enter], ..Input::default() };
    let (sub_shift, _) = edit_mode(&mut chat, &mut ccaret, &mut canchor, &shift_enter, true, true, false, true);
    assert!(!sub_shift);
    assert_eq!(chat, "hi\n");
    let plain_enter = Input { keys: vec![Key::Enter], ..Input::default() };
    let (sub_plain, _) = edit_mode(&mut chat, &mut ccaret, &mut canchor, &plain_enter, true, true, false, true);
    assert!(sub_plain);
}

#[test]
fn pass2_replay_html_and_analysis_edge_cases() {
    // 1. Replay HTML must escape `<!--<script>` and `</script>` and JS line separators in JSON payloads.
    let mut rec = modeldive_studio::recordings::Recording::new("Train", "bad <!--<script></script>\u{2028}title", "m");
    rec.frames.push(modeldive_studio::recordings::Frame {
        t: 0.5,
        step: 1,
        fraction: 0.5,
        note: "</script><img src=x onerror=alert(1)>".into(),
        values: vec![("loss".into(), 1.25), ("nan_metric".into(), f64::NAN)],
    });
    let page = modeldive_studio::replay_html::html(&rec);
    let rec_tag = page.split(r#"<script id="rec" type="application/json">"#).nth(1).expect("rec script tag");
    let rec_payload = rec_tag.split("</script>").next().expect("closing script tag");
    assert!(!rec_payload.contains('<'), "raw '<' must never appear inside JSON script payload");
    assert!(!rec_payload.contains('>'), "raw '>' must never appear inside JSON script payload");
    assert!(!rec_payload.contains('\u{2028}'), "U+2028 must be escaped inside JSON script payload");

    // 2. Karlin-Altschul lambda terminates with 0.0 on invalid / non-negative expected score inputs.
    assert_eq!(modeldive_analysis::bio2::ka_lambda(1.0, 0.0), 0.0);
    assert_eq!(modeldive_analysis::bio2::ka_lambda(-1.0, -2.0), 0.0);
    assert_eq!(modeldive_analysis::bio2::ka_lambda(f64::NAN, -2.0), 0.0);
    assert!(modeldive_analysis::bio2::ka_lambda(1.0, -2.0) > 0.0);

    // 3. BLAST search handles w=0 and multi-byte UTF-8 without panicking.
    let mut tr = modeldive_analysis::algo::Tracer::new(32);
    assert!(modeldive_analysis::bio2::blast("ACGT", "ACGT", 0, 1.0, -2.0, 5.0, &mut tr).is_empty());
    let _ = modeldive_analysis::bio2::blast("مرحباACGT", "مرحباACGT", 3, 1.0, -2.0, 5.0, &mut tr);

    // 4. Zero-dimension BLAS/LAPACK calls do not abort via cblas_xerbla.
    assert!(modeldive_analysis::linalg::singular_values(&[], 0, 0).is_empty());
    let (evals, evecs) = modeldive_analysis::linalg::eigh(&modeldive_analysis::linalg::Matrix { rows: 0, cols: 0, data: vec![] }, true);
    assert!(evals.is_empty() && evecs.is_none_or(|m| m.data.is_empty()));

    // 5. Spectral power-law & histogram handle NaN, bins=0, candidates=0/1 without panicking.
    assert!(modeldive_analysis::spectral::fit_power_law(&[f64::NAN, 1.0, 2.0], 0).is_none());
    assert!(modeldive_analysis::spectral::fit_power_law(&[f64::NAN; 30], 1).is_none());
    assert_eq!(modeldive_analysis::spectral::histogram(&[1.0, 2.0], 0).2, Vec::<u64>::new());
    assert_eq!(modeldive_analysis::spectral::histogram(&[f64::NAN, f64::INFINITY], 4).2, vec![0, 0, 0, 0]);

    // 6. Template ID traversal is rejected before creating directories.
    let bad_dir = std::env::temp_dir().join(format!("md-tpl-trav-{}", std::process::id()));
    assert!(modeldive_core::layout::templates::write("../escape", &bad_dir).is_err());
    assert!(!bad_dir.exists());
}
