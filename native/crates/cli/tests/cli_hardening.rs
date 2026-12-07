//! CLI hardening regression tests: `--help`/`-h`, unknown flag exit code 2, `--json -` / `@file`,
//! clean plain-text `capabilities`, `token forget`, and private temp dir for `map template:*`.

use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_modeldive")
}

fn temp_settings(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("modeldive-cli-hardening-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn help_flags_exit_zero_without_starting_servers() {
    for args in [
        &["--help"][..],
        &["-h"][..],
        &["serve", "--help"][..],
        &["serve", "-h"][..],
        &["mcp", "--help"][..],
        &["mcp", "-h"][..],
        &["xr", "--help"][..],
        &["xr", "-h"][..],
        &["call", "--help"][..],
        &["capabilities", "--help"][..],
        &["token", "--help"][..],
        &["summary", "--help"][..],
    ] {
        let out = Command::new(bin()).args(args).output().expect("run");
        assert_eq!(out.status.code(), Some(0), "{args:?}: stderr={}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Usage:") || stdout.contains("usage:"), "{args:?}: stdout={stdout}");
    }
}

#[test]
fn unknown_flags_and_commands_exit_two() {
    for args in [
        &["--no-such-flag"][..],
        &["no-such-subcommand"][..],
        &["serve", "--bogus"][..],
        &["mcp", "--bogus"][..],
        &["xr", "--bogus"][..],
        &["call", "app.info", "--bogus"][..],
        &["capabilities", "--bogus"][..],
        &["token", "--bogus"][..],
        &["token", "create", "x", "--bogus"][..],
        &["summary", "--bogus"][..],
    ] {
        let out = Command::new(bin()).args(args).output().expect("run");
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: expected exit 2, got {:?}, stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn capabilities_default_is_plain_text_not_json_array() {
    let settings = temp_settings("caps");
    let out = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .arg("capabilities")
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.trim_start().starts_with('['), "human output must not be a JSON array: {}", &stdout[..stdout.len().min(120)]);
    assert!(stdout.contains("app.info"), "missing app.info in plain capabilities");
    let _ = std::fs::remove_dir_all(&settings);
}

#[test]
fn call_accepts_stdin_and_at_file_json() {
    let settings = temp_settings("call-json");
    // 1. `--json -` reads stdin.
    let mut child = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["call", "app.info", "--json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child.stdin.take().unwrap().write_all(b"{}").unwrap();
    let out = child.wait_with_output().expect("wait");
    assert_eq!(out.status.code(), Some(0), "stdin failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("version"), "{stdout}");

    // 2. `--json @FILE` reads file.
    let payload = settings.join("args.json");
    std::fs::write(&payload, "{}").unwrap();
    let out2 = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["call", "app.info", "--json", &format!("@{}", payload.display())])
        .output()
        .expect("run");
    assert_eq!(out2.status.code(), Some(0), "@file failed: {}", String::from_utf8_lossy(&out2.stderr));
    assert!(String::from_utf8_lossy(&out2.stdout).contains("version"));
    let _ = std::fs::remove_dir_all(&settings);
}

#[test]
fn token_create_revoke_forget_and_private_map_template_dir() {
    let settings = temp_settings("tok-map");
    let created = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["token", "create", "ci-test", "--scopes", "read"])
        .output()
        .expect("create");
    assert_eq!(created.status.code(), Some(0), "{}", String::from_utf8_lossy(&created.stderr));
    let j = modeldive_core::Json::parse(&String::from_utf8_lossy(&created.stdout)).expect("json");
    let id = j.at(&["client", "id"]).and_then(modeldive_core::Json::as_str).expect("id").to_string();

    let revoked = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["token", "revoke", &id])
        .output()
        .expect("revoke");
    assert_eq!(revoked.status.code(), Some(0), "{}", String::from_utf8_lossy(&revoked.stderr));

    let forgotten = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["token", "forget", &id])
        .output()
        .expect("forget");
    assert_eq!(forgotten.status.code(), Some(0), "{}", String::from_utf8_lossy(&forgotten.stderr));
    assert!(String::from_utf8_lossy(&forgotten.stdout).contains(&id));

    // `map template:gguf` writes inside `<MODELDIVE_SETTINGS_DIR>/tmp/map-templates/gguf`.
    let mapped = Command::new(bin())
        .env("MODELDIVE_SETTINGS_DIR", &settings)
        .args(["map", "template:gguf"])
        .output()
        .expect("map");
    assert_eq!(mapped.status.code(), Some(0), "{}", String::from_utf8_lossy(&mapped.stderr));
    assert!(settings.join("tmp").join("map-templates").join("gguf").exists());
    let _ = std::fs::remove_dir_all(&settings);
}
