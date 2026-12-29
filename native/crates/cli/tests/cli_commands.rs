//! Offline CLI integration test suite covering core inspection, algorithms, bioinformatics,
//! capabilities, headless snapshots, and exit-code discipline.

use std::path::PathBuf;
use std::process::Command;

use modeldive_core::Json;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_modeldive"))
}

fn tiny_lm() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../studio/tests/fixtures/tiny_lm")
}

fn run_cli(args: &[&str]) -> std::process::Output {
    let tmp = std::env::temp_dir().join(format!("modeldive-cli-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    Command::new(bin())
        .args(args)
        .env("MODELDIVE_SETTINGS_DIR", &tmp)
        .output()
        .expect("spawn modeldive")
}

#[test]
fn version_help_and_exit_codes() {
    let v = run_cli(&["--version"]);
    assert!(v.status.success(), "stderr: {}", String::from_utf8_lossy(&v.stderr));
    let out = String::from_utf8_lossy(&v.stdout);
    assert!(out.starts_with("modeldive "), "unexpected version: {out}");

    let h = run_cli(&["--help"]);
    assert!(h.status.success());
    assert!(String::from_utf8_lossy(&h.stdout).contains("Usage:"));

    let bogus = run_cli(&["definitely-not-a-command"]);
    assert_eq!(bogus.status.code(), Some(2));

    let missing = run_cli(&["summary", "/nonexistent/modeldive-missing.gguf"]);
    assert_eq!(missing.status.code(), Some(1));
}

#[test]
fn inspect_summary_tensors_health_and_identify_on_tiny_lm() {
    let m = tiny_lm();
    let ms = m.to_str().unwrap();

    for cmd in ["summary", "tensors", "health"] {
        let out = run_cli(&[cmd, ms]);
        assert!(out.status.success(), "{cmd} failed: {}", String::from_utf8_lossy(&out.stderr));
        let parsed = Json::parse(&String::from_utf8_lossy(&out.stdout));
        assert!(parsed.is_ok(), "{cmd} did not emit valid JSON");
    }
    let safetensors = m.join("model.safetensors");
    let id_out = run_cli(&["identify", safetensors.to_str().unwrap()]);
    assert!(id_out.status.success(), "identify failed: {}", String::from_utf8_lossy(&id_out.stderr));
    assert!(Json::parse(&String::from_utf8_lossy(&id_out.stdout)).is_ok());
}

#[test]
fn algo_list_show_behavior_and_run() {
    let list = run_cli(&["algo", "list", "bubble"]);
    assert!(list.status.success(), "stderr: {}", String::from_utf8_lossy(&list.stderr));
    let j = Json::parse(&String::from_utf8_lossy(&list.stdout)).expect("valid JSON");
    let first_id = j
        .get("algorithms")
        .or_else(|| j.get("entries"))
        .or_else(|| j.get("items"))
        .and_then(Json::as_array)
        .or_else(|| j.as_array())
        .and_then(|a| a.first())
        .and_then(|e| e.get("id"))
        .and_then(Json::as_str)
        .unwrap_or("bubble-sort")
        .to_string();

    let show = run_cli(&["algo", "show", &first_id]);
    assert!(show.status.success(), "stderr: {}", String::from_utf8_lossy(&show.stderr));
    let sj = Json::parse(&String::from_utf8_lossy(&show.stdout)).expect("valid JSON");
    assert!(sj.at(&["behavior", "is_animated"]).and_then(Json::as_bool).is_some());
    assert!(sj.at(&["behavior", "scales_with_n"]).and_then(Json::as_bool).is_some());

    let run = run_cli(&["algo", "run", &first_id, "size=8"]);
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert!(Json::parse(&String::from_utf8_lossy(&run.stdout)).is_ok());
}

#[test]
fn bio_algo_list_and_capabilities() {
    let bio = run_cli(&["bio", "algo"]);
    assert!(bio.status.success(), "stderr: {}", String::from_utf8_lossy(&bio.stderr));
    let bj = Json::parse(&String::from_utf8_lossy(&bio.stdout)).expect("valid JSON");
    assert!(bj.as_array().is_some_and(|a| a.len() >= 30), "expected >=30 bio algorithms");

    let caps = run_cli(&["capabilities", "--json"]);
    assert!(caps.status.success());
    assert!(Json::parse(&String::from_utf8_lossy(&caps.stdout)).is_ok());
}

#[test]
fn headless_snapshot_welcome_writes_png() {
    let out_png = std::env::temp_dir().join(format!("modeldive-cli-snap-{}.png", std::process::id()));
    let _ = std::fs::remove_file(&out_png);
    let r = run_cli(&["snapshot", "-", "welcome", out_png.to_str().unwrap(), "640x400"]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let bytes = std::fs::read(&out_png).expect("snapshot PNG written");
    assert!(bytes.len() > 1000 && &bytes[..8] == b"\x89PNG\r\n\x1a\n");
    let _ = std::fs::remove_file(&out_png);
}

/// Add a language with one file: written, filled in, checked, and then a language of the app.
#[test]
fn a_language_is_one_file() {
    let dir = std::env::temp_dir().join(format!("modeldive-cli-lang-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let lang = |args: &[&str]| {
        let out = Command::new(bin()).arg("lang").args(args).env("MODELDIVE_SETTINGS_DIR", &dir).env_remove("MODELDIVE_LANG").output().expect("spawn modeldive");
        (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr))
    };
    let (code, said) = lang(&["list"]);
    assert_eq!(code, Some(0), "{said}");
    assert!(said.contains("العربية") && !said.contains("Kiswahili"), "{said}");

    assert_eq!(lang(&["new", "sw"]).0, Some(2), "a name is needed");
    assert_eq!(lang(&["new", "Swahili", "--name", "Kiswahili"]).0, Some(1));
    let (code, said) = lang(&["new", "sw", "--name", "Kiswahili"]);
    assert_eq!(code, Some(0), "{said}");
    let file = dir.join("lang").join("sw.tsv");
    let template = std::fs::read_to_string(&file).expect("the template");
    assert_eq!(lang(&["new", "sw", "--name", "Kiswahili"]).0, Some(1), "never over someone's work");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), template);
    assert_eq!(lang(&["check", "sw"]).0, Some(0));

    assert!(template.contains("\nSettings\t\n"));
    std::fs::write(&file, template.replace("\nSettings\t\n", "\nSettings\tMipangilio\n")).unwrap();
    let (_, said) = lang(&["list", "--json"]);
    let j = Json::parse(&said).expect("JSON");
    let sw = j.get("languages").and_then(Json::as_array).unwrap().iter().find(|l| l.get("code").and_then(Json::as_str) == Some("sw")).expect("sw is listed").clone();
    assert_eq!(sw.get("translated").and_then(Json::as_i64), Some(1));

    // The app speaks it: the setting takes it, and an unknown one is refused.
    let set = |code: &str| {
        Command::new(bin()).args(["call", "settings.set", "--json", &format!("{{\"key\":\"language\",\"value\":\"{code}\"}}")]).env("MODELDIVE_SETTINGS_DIR", &dir).output().expect("spawn modeldive")
    };
    let out = set("sw");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!set("tlh").status.success());

    // A mistake: exit code 1 and the line to repair.
    std::fs::write(&file, "#! name = Kiswahili\n{} of {}\t{}\n").unwrap();
    let (code, said) = lang(&["check", file.to_str().unwrap()]);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("line 2: {} of {}"), "{said}");

    // A file that cannot be used stops nothing.
    std::fs::write(&file, "#! name\n").unwrap();
    let (code, said) = lang(&["list"]);
    assert_eq!(code, Some(0));
    assert!(said.contains("Not used: sw.tsv: line 1"), "{said}");
    assert_eq!(lang(&["check", "ar"]).0, Some(0), "a language of the app");
    let _ = std::fs::remove_dir_all(&dir);
}
