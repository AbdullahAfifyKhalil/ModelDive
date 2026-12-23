//! Small helpers for the catalog and its servers: base64, random tokens, path checks.

use std::path::{Path, PathBuf};

use super::CallError;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], chunk.get(1).copied().unwrap_or(0), chunk.get(2).copied().unwrap_or(0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Decode standard base64 (padding optional); None if it is not base64.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for c in s.trim_end_matches('=').bytes() {
        let v = B64.iter().position(|b| *b == c)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// `n` cryptographically secure random bytes as hex, from the OS CSPRNG (`/dev/urandom` on Unix,
/// `BCryptGenRandom` on Windows). Panics rather than falling back to weak entropy if the OS CSPRNG
/// is unavailable.
pub fn random_hex(n: usize) -> String {
    let mut bytes = vec![0u8; n];
    #[cfg(unix)]
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut bytes))
            .expect("OS CSPRNG (/dev/urandom) is unavailable");
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(h_alg: *mut std::ffi::c_void, pb_buf: *mut u8, cb_buf: u32, dw_flags: u32) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe { BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), bytes.len() as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
        assert!(status >= 0, "OS CSPRNG (BCryptGenRandom) failed with status {status}");
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A path the caller wants the app to read: it must exist (a file or a folder), as anything the
/// app could open from its own open panel. `hf://` and Hub URLs pass through.
pub fn readable(path: &str) -> Result<PathBuf, CallError> {
    if path.is_empty() {
        return Err(CallError::bad("the path is empty"));
    }
    if path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.exists() {
        return Err(CallError::new("not_found", format!("no file or folder at {path}")));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// A path the caller wants written: an absolute path whose folder exists; an existing file is
/// replaced only with `overwrite`; never inside the app's secrets folder.
pub fn writable(path: &str, overwrite: bool) -> Result<PathBuf, CallError> {
    if path.is_empty() || path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.is_absolute() {
        return Err(CallError::bad("give an absolute path to write"));
    }
    let parent = p.parent().ok_or_else(|| CallError::bad("the path has no folder"))?;
    if !parent.is_dir() {
        return Err(CallError::new("not_found", format!("the folder {} does not exist", parent.display())));
    }
    if p.is_dir() {
        return Err(CallError::bad("the path is a folder"));
    }
    if p.exists() && !overwrite {
        return Err(CallError::new("refused", format!("{path} exists; pass \"overwrite\": true to replace it")));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// Where a view action puts what it makes (`output`: a file or a folder the view writes, and may
/// replace as it would from its own controls): absolute, its folder exists, never the app's
/// private settings.
pub fn output_path(path: &str) -> Result<PathBuf, CallError> {
    if path.is_empty() || path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.is_absolute() {
        return Err(CallError::bad("give an absolute output path"));
    }
    let parent = p.parent().ok_or_else(|| CallError::bad("the path has no folder"))?;
    if !parent.is_dir() {
        return Err(CallError::new("not_found", format!("the folder {} does not exist", parent.display())));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// A path the caller wants the app to read as an existing directory (e.g. `record_folder`).
pub fn readable_dir(path: &str) -> Result<PathBuf, CallError> {
    if path.is_empty() || path.contains('\0') {
        return Err(CallError::bad("the folder path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.is_dir() {
        return Err(CallError::new("not_found", format!("no folder at {path}")));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// Write `data` to `path` after verifying it is not private, using `create_new(!overwrite)` to
/// avoid TOCTOU races between checking existence and creating the file.
pub fn write_file_checked(path: &Path, data: &[u8], overwrite: bool) -> Result<(), CallError> {
    use std::io::Write;
    refuse_private(path)?;
    if !overwrite {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                CallError::new("refused", format!("{} exists; pass \"overwrite\": true to replace it", path.display()))
            } else {
                CallError::failed(e.to_string())
            }
        })?;
        f.write_all(data).map_err(|e| CallError::failed(e.to_string()))
    } else {
        // Re-check canonical target even if `path` is a symlink.
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                refuse_private(path)?;
            }
        }
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(path).map_err(|e| CallError::failed(e.to_string()))?;
        f.write_all(data).map_err(|e| CallError::failed(e.to_string()))
    }
}

/// Canonicalize `p` via its nearest existing ancestor so symlinked prefixes (like `/var` ->
/// `/private/var`) resolve even when the leaf path or intermediate folder does not exist yet.
fn canonicalize_best(p: &Path) -> PathBuf {
    if let Ok(c) = p.canonicalize() {
        return c;
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = p;
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else { break };
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(mut base) = parent.canonicalize() {
            for seg in tail.into_iter().rev() {
                base.push(seg);
            }
            return base;
        }
        cur = parent;
    }
    p.to_path_buf()
}

fn path_within(candidate: &Path, root: &Path) -> bool {
    if cfg!(any(target_os = "macos", windows)) {
        let f = candidate.to_string_lossy().to_ascii_lowercase().replace('\\', "/");
        let s = root.to_string_lossy().to_ascii_lowercase().replace('\\', "/");
        let s = s.trim_end_matches('/');
        !s.is_empty() && (f == s || f.starts_with(&format!("{s}/")))
    } else {
        candidate.starts_with(root)
    }
}

/// `.git/hooks/…` or `.git/config` of any repository (a cloned model's other files are fine).
fn in_git_hooks(p: &Path) -> bool {
    let parts: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase()).collect();
    parts.windows(2).any(|w| w[0] == ".git" && matches!(w[1].as_str(), "hooks" | "config"))
}

/// Keys, tokens, credentials, and sensitive user startup/shell/key locations are never read or
/// written through the API.
pub(crate) fn refuse_private(p: &Path) -> Result<(), CallError> {
    let full = canonicalize_best(p);
    let settings_dir = crate::settings::dir();
    let secrets_canon = canonicalize_best(&settings_dir.join("secrets"));
    let plugins_canon = canonicalize_best(&settings_dir.join("plugins"));
    let settings_file_canon = canonicalize_best(&settings_dir.join("settings.json"));
    let is_settings_name = full.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("settings.json"));
    if path_within(&full, &secrets_canon) || path_within(&full, &plugins_canon) || path_within(&full, &settings_file_canon) || is_settings_name {
        return Err(CallError::new("refused", "that path holds the app's private settings or plugins"));
    }
    // Block sensitive user credential, key, startup, and shell-init locations.
    let home = crate::settings::home_dir();
    if !home.as_os_str().is_empty() {
        let blocked_dirs = [
            home.join(".ssh"),
            home.join(".gnupg"),
            home.join(".aws"),
            home.join(".kube"),
            home.join(".docker"),
            home.join(".azure"),
            home.join(".password-store"),
            home.join(".huggingface"),
            home.join(".kaggle"),
            home.join(".claude"),
            home.join(".codex"),
            home.join(".config").join("gh"),
            home.join(".config").join("git"),
            home.join(".config").join("gcloud"),
            home.join(".config").join("fish"),
            home.join(".local").join("share").join("keyrings"),
            home.join(".config").join("autostart"),
            home.join(".config").join("systemd").join("user"),
            home.join("Library").join("LaunchAgents"),
            home.join("Library").join("Keychains"),
            home.join("AppData").join("Roaming").join("Microsoft").join("Windows").join("Start Menu").join("Programs").join("Startup"),
        ];
        for dir in &blocked_dirs {
            let d_canon = canonicalize_best(dir);
            if path_within(&full, &d_canon) {
                return Err(CallError::new("refused", "that path is a protected user credential or startup location"));
            }
        }
        let blocked_files = [
            home.join(".bashrc"),
            home.join(".bash_profile"),
            home.join(".bash_login"),
            home.join(".zshrc"),
            home.join(".zprofile"),
            home.join(".zshenv"),
            home.join(".profile"),
            home.join(".cshrc"),
            home.join(".tcshrc"),
            home.join(".kshrc"),
            home.join(".netrc"),
            home.join(".gitconfig"),
            home.join(".git-credentials"),
            home.join(".npmrc"),
            home.join(".pypirc"),
            home.join(".bash_aliases"),
            home.join(".bash_logout"),
            home.join(".zlogin"),
            home.join(".zlogout"),
            home.join(".inputrc"),
            home.join(".vimrc"),
            home.join(".xprofile"),
            home.join(".xinitrc"),
            home.join(".xsession"),
            home.join(".xsessionrc"),
            home.join(".claude.json"),
            home.join(".pgpass"),
            home.join(".cargo").join("credentials"),
            home.join(".cargo").join("credentials.toml"),
            // It can name programs that cargo runs.
            home.join(".cargo").join("config"),
            home.join(".cargo").join("config.toml"),
            home.join(".cargo").join("env"),
            // Only the tokens: models live beside them, in `hub`.
            home.join(".cache").join("huggingface").join("token"),
            home.join(".cache").join("huggingface").join("stored_tokens"),
        ];
        for f in &blocked_files {
            let f_canon = canonicalize_best(f);
            if path_within(&full, &f_canon) {
                return Err(CallError::new("refused", "that path is a protected shell or credential file"));
            }
        }
    }
    if let Some(hf) = std::env::var_os("HF_HOME").filter(|v| !v.is_empty()) {
        for name in ["token", "stored_tokens"] {
            if path_within(&full, &canonicalize_best(&Path::new(&hf).join(name))) {
                return Err(CallError::new("refused", "that path is a protected shell or credential file"));
            }
        }
    }
    if in_git_hooks(p) || in_git_hooks(&full) {
        return Err(CallError::new("refused", "that path is a git repository's hooks or settings, which git runs programs from"));
    }
    // System-wide launch agents / daemons on macOS.
    #[cfg(target_os = "macos")]
    {
        for sys_dir in ["/Library/LaunchAgents", "/Library/LaunchDaemons"] {
            if path_within(&full, &canonicalize_best(Path::new(sys_dir))) {
                return Err(CallError::new("refused", "that path is a protected system startup location"));
            }
        }
    }
    // Optional enterprise / strict workspace allowlist: when MODELDIVE_ALLOWED_ROOTS is set
    // (colon-separated on Unix, semicolon-separated on Windows), only paths inside those roots are permitted.
    if let Ok(roots) = std::env::var("MODELDIVE_ALLOWED_ROOTS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let allowed: Vec<PathBuf> = roots
            .split(sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| canonicalize_best(Path::new(s)))
            .collect();
        if !allowed.is_empty() && !allowed.iter().any(|r| path_within(&full, r)) {
            return Err(CallError::new("refused", "path is outside MODELDIVE_ALLOWED_ROOTS"));
        }
    }
    Ok(())
}

/// Milliseconds since the epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(super::random_hex(16).len(), 32);
        assert_eq!(super::base64_decode("SGVsbG8sIOS4lueVjA==").as_deref(), Some("Hello, 世界".as_bytes()));
        assert_eq!(super::base64_decode("Zm9vYmFy").as_deref(), Some(&b"foobar"[..]));
        assert!(super::base64_decode("a$b").is_none());
    }

    #[test]
    fn refuse_private_blocks_secrets_and_user_creds_even_before_dir_exists() {
        let secrets_child = crate::settings::dir().join("secrets").join("brand_new_not_created.key");
        assert!(super::refuse_private(&secrets_child).is_err());
        let home = crate::settings::home_dir();
        if !home.as_os_str().is_empty() {
            assert!(super::refuse_private(&home.join(".ssh").join("id_ed25519")).is_err());
            assert!(super::refuse_private(&home.join(".aws").join("credentials")).is_err());
            assert!(super::refuse_private(&home.join(".zshrc")).is_err());
            for p in [
                ".cargo/credentials", ".cargo/credentials.toml", ".cargo/config.toml", ".huggingface/token", ".cache/huggingface/token", ".cache/huggingface/stored_tokens",
                ".kaggle/kaggle.json", ".claude/settings.json", ".claude/x/new.md", ".claude.json", ".bash_aliases", ".zlogin", ".config/fish/functions/ls.fish", ".config/gcloud/credentials.db", ".config/git/credentials",
                "code/app/.git/hooks/pre-commit", "code/app/.git/config",
            ] {
                assert!(super::refuse_private(&home.join(p)).is_err(), "{p}");
            }
            // Where models are kept stays open.
            for p in [
                ".cache/huggingface", ".cache/huggingface/hub", ".cache/huggingface/hub/models--a--b/snapshots/1/model.safetensors", ".cache/huggingface/hub/models--a--b/snapshots/1/tokenizer.json",
                ".cache/huggingface/tokens-model/config.json", ".cargo/registry/x.gguf", "models/clone/config.json", "models/clone/.git/lfs/objects/ab/cd/abcd", "models/hooks/a.gguf", ".ollama/models/blobs/sha256-1",
            ] {
                assert!(super::refuse_private(&home.join(p)).is_ok(), "{p}");
            }
        }
    }

    #[test]
    fn write_file_checked_prevents_overwrite_race() {
        let dir = std::env::temp_dir().join(format!("modeldive-util-write-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("out.txt");
        super::write_file_checked(&target, b"first", false).unwrap();
        assert!(super::write_file_checked(&target, b"second", false).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        super::write_file_checked(&target, b"second", true).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
