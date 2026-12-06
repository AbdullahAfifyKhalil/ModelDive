//! Saved sessions keep absolute model paths: a session saved with a relative path restores from
//! another working directory, and a model that moved is found by name or skipped, not fatal.
//! (One test in its own process: it changes the working directory and the settings folder.)

use modeldive_studio::notes::{load_session, locate_model, save_session, SessionFile};

#[test]
fn session_restores_from_another_working_directory() {
    let root = std::env::temp_dir().join(format!("modeldive-session-paths-{}", std::process::id()));
    let (a, b, settings) = (root.join("a"), root.join("b"), root.join("settings"));
    for d in [&a, &b, &settings] {
        std::fs::create_dir_all(d).unwrap();
    }
    // Single-threaded here (one test in this binary), so setting the environment is safe.
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &settings);
    std::fs::write(a.join("tiny.gguf"), b"GGUF").unwrap();

    std::env::set_current_dir(&a).unwrap();
    let s = SessionFile { name: "paths".into(), model: Some("tiny.gguf".into()), other: Some("./tiny.gguf".into()), extra: vec!["hf://org/model".into(), "gone.gguf".into()], ..Default::default() };
    save_session(&s).unwrap();

    std::env::set_current_dir(&b).unwrap();
    let back = load_session("paths").unwrap();
    let want = std::fs::canonicalize(a.join("tiny.gguf")).unwrap().display().to_string();
    assert_eq!(back.model.as_deref(), Some(want.as_str()));
    assert_eq!(back.other.as_deref(), Some(want.as_str()));
    // Not local files: kept as written.
    assert_eq!(back.extra, vec!["hf://org/model".to_string(), "gone.gguf".to_string()]);
    assert_eq!(locate_model(&want, &[]).unwrap(), want);

    // The model moves: found by name in a recent folder, else reported and skipped.
    std::fs::rename(a.join("tiny.gguf"), b.join("tiny.gguf")).unwrap();
    let moved = std::fs::canonicalize(b.join("tiny.gguf")).unwrap().display().to_string();
    assert_eq!(locate_model(&want, std::slice::from_ref(&b)).unwrap(), moved);
    assert!(locate_model(&want, std::slice::from_ref(&a)).is_err());

    std::env::set_current_dir(std::env::temp_dir()).unwrap();
    let _ = std::fs::remove_dir_all(&root);
}
