//! Zero-dependency in-app auto-updater: queries GitHub Releases for newer ModelDive desktop
//! builds, selects the right installer for the running OS, verifies its SHA-256 digest against
//! `SHA256SUMS.txt` when available, and performs a 1-click in-app install & restart when running
//! from an installed desktop bundle (or opens the downloaded installer directly otherwise).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use modeldive_core::remote::http;
use modeldive_core::Json;

use crate::jobs::Progress;
use crate::trust::hash;

/// Outcome of `install_and_restart`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallOutcome {
    /// A detached updater is waiting for the current process to exit so it can swap and relaunch.
    RestartNow,
    /// Opened the downloaded installer package directly (e.g. dev binary or read-only directory).
    OpenedInstaller(PathBuf),
}

pub const RELEASES_API: &str = "https://api.github.com/repos/AbdullahAfifyKhalil/ModelDive/releases/latest";
pub const RELEASES_PAGE: &str = "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: String,
    pub tag: String,
    pub html_url: String,
    pub asset_name: Option<String>,
    pub asset_url: Option<String>,
    pub checksums_url: Option<String>,
    pub notes: String,
}

fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next().unwrap_or(trimmed);
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

/// True when `remote` is strictly newer than `current` (e.g. `"v0.3.0"` > `"0.2.0"`).
pub fn is_newer(remote: &str, current: &str) -> bool {
    match (parse_semver(remote), parse_semver(current)) {
        (Some(r), Some(c)) => r > c,
        _ => false,
    }
}

/// Pick the preferred ready-to-install desktop artifact for `os` (`"macos"`, `"windows"`, `"linux"`).
pub fn select_asset_for_os(assets: &[Json], os: &str) -> Option<(String, String)> {
    let pairs: Vec<(String, String)> = assets
        .iter()
        .filter_map(|a| {
            let name = a.get("name")?.as_str()?.to_string();
            let url = a.get("browser_download_url")?.as_str()?.to_string();
            Some((name, url))
        })
        .collect();
    let prefs: &[&str] = match os {
        "macos" => &[".dmg"],
        "windows" => &[".msi", ".zip"],
        "linux" => &[".AppImage", ".deb", ".tar.gz"],
        _ => &[],
    };
    for ext in prefs {
        if let Some(hit) = pairs.iter().find(|(n, _)| n.ends_with(ext)) {
            return Some(hit.clone());
        }
    }
    None
}

pub fn select_asset_for_platform(assets: &[Json]) -> Option<(String, String)> {
    select_asset_for_os(assets, std::env::consts::OS)
}

fn find_checksums_url(assets: &[Json]) -> Option<String> {
    assets.iter().find_map(|a| {
        let name = a.get("name")?.as_str()?;
        if name.eq_ignore_ascii_case("SHA256SUMS.txt") {
            a.get("browser_download_url")?.as_str().map(String::from)
        } else {
            None
        }
    })
}

/// Timestamp file storing the last background check (unix seconds) so automatic desktop launch
/// checks run at most once every 24 hours.
fn stamp_path() -> PathBuf {
    crate::settings::dir().join("last_update_check.txt")
}

pub fn should_auto_check() -> bool {
    if modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        return false;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let last = std::fs::read_to_string(stamp_path())
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    now.saturating_sub(last) >= 86_400
}

fn record_check_now() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let p = stamp_path();
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(p, now.to_string());
}

/// Check GitHub Releases for a version newer than `env!("CARGO_PKG_VERSION")`.
/// Returns `Ok(Some(info))` when an update is available, or `Ok(None)` when already up to date.
pub fn check_latest() -> Result<Option<ReleaseInfo>, String> {
    if modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        return Err("Offline mode is enabled".into());
    }
    let mut req = http::Get::new(RELEASES_API);
    req.accept_json = true;
    req.max_time = 20;
    let resp = http::get(&req).map_err(|e| e.to_string())?;
    if resp.status != 200 {
        return Err(format!("GitHub API returned HTTP {}", resp.status));
    }
    record_check_now();
    let text = String::from_utf8_lossy(&resp.body);
    let j = Json::parse(&text).map_err(|e| format!("Invalid release metadata: {e}"))?;
    let tag = j.get("tag_name").and_then(Json::as_str).unwrap_or("").trim().to_string();
    if tag.is_empty() {
        return Ok(None);
    }
    let version = tag.trim_start_matches(['v', 'V']).to_string();
    if !is_newer(&version, env!("CARGO_PKG_VERSION")) {
        return Ok(None);
    }
    let html_url = j
        .get("html_url")
        .and_then(Json::as_str)
        .filter(|u| u.starts_with("https://"))
        .unwrap_or(RELEASES_PAGE)
        .to_string();
    let assets = j.get("assets").and_then(Json::as_array).unwrap_or(&[]);
    let (asset_name, asset_url) = match select_asset_for_platform(assets) {
        Some((n, u)) => (Some(n), Some(u)),
        None => (None, None),
    };
    let checksums_url = find_checksums_url(assets);
    let notes = j.get("body").and_then(Json::as_str).unwrap_or("").chars().take(1200).collect();
    Ok(Some(ReleaseInfo { version, tag, html_url, asset_name, asset_url, checksums_url, notes }))
}

fn downloads_dir() -> PathBuf {
    let home = crate::settings::home_dir();
    let dl = home.join("Downloads");
    if dl.is_dir() {
        dl
    } else {
        std::env::temp_dir()
    }
}

fn expected_sha256(sums_text: &str, asset_name: &str) -> Option<String> {
    for line in sums_text.lines() {
        let mut parts = line.split_whitespace();
        let digest = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        let base = Path::new(name).file_name().and_then(|n| n.to_str()).unwrap_or(name);
        if base == asset_name && digest.len() == 64 && digest.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(digest.to_ascii_lowercase());
        }
    }
    None
}

/// Download the platform installer for `info` into Downloads, verify SHA-256 against
/// `SHA256SUMS.txt` when published, and return the local file path.
pub fn download_and_verify(info: &ReleaseInfo, progress: &Progress) -> Result<PathBuf, String> {
    let (Some(name), Some(url)) = (&info.asset_name, &info.asset_url) else {
        return Err("No installer artifact found for this operating system; opening releases page instead.".into());
    };
    if !url.starts_with("https://github.com/") && !url.starts_with("https://objects.githubusercontent.com/") {
        return Err("Refused non-GitHub download URL".into());
    }
    // Sanitize asset filename to basename only (prevents any path traversal).
    let clean_name = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && !n.contains(".."))
        .ok_or_else(|| "Invalid release filename".to_string())?;
    let dest = downloads_dir().join(clean_name);
    let part = dest.with_extension(format!(
        "{}.incomplete",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    progress.set(0.05, format!("Downloading {clean_name}…"));
    http::download_with_progress(url, None, &part, clean_name, 0, &|got| {
        let mb = got as f64 / (1024.0 * 1024.0);
        progress.set(0.5, format!("Downloading {clean_name} ({mb:.1} MB)…"));
    })
    .map_err(|e| e.to_string())?;

    if let Some(sums_url) = &info.checksums_url {
        progress.set(0.85, "Verifying SHA-256 checksum…");
        let mut sreq = http::Get::new(sums_url);
        sreq.max_time = 20;
        if let Ok(resp) = http::get(&sreq) {
            if resp.status == 200 {
                let sums_text = String::from_utf8_lossy(&resp.body);
                if let Some(want) = expected_sha256(&sums_text, clean_name) {
                    let actual = hash::file(&part, &mut |_| !progress.cancelled())
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| "Cancelled".to_string())?;
                    if actual != want {
                        let _ = std::fs::remove_file(&part);
                        return Err(format!("Checksum mismatch for {clean_name} (expected {want}, got {actual})"));
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_file(&dest);
    std::fs::rename(&part, &dest).map_err(|e| e.to_string())?;
    progress.set(1.0, format!("Downloaded {clean_name}"));
    Ok(dest)
}

/// Given a running executable path, return the enclosing `.app` bundle directory if it matches
/// `.../Something.app/Contents/MacOS/<binary>`.
pub fn detect_app_bundle_path(exe: &Path) -> Option<PathBuf> {
    let macos_dir = exe.parent()?;
    if macos_dir.file_name()?.to_str()? != "MacOS" {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name()?.to_str()? != "Contents" {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    let ext = app_dir.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("app") {
        Some(app_dir.to_path_buf())
    } else {
        None
    }
}

#[cfg(any(target_os = "macos", test))]
fn parse_hdiutil_mount_point(stdout: &str) -> Option<PathBuf> {
    for line in stdout.lines().rev() {
        let candidate = line.rsplit('\t').next()?.trim();
        if candidate.starts_with("/Volumes/")
            || candidate.starts_with("/tmp/")
            || candidate.starts_with("/private/tmp/")
        {
            return Some(PathBuf::from(candidate));
        }
    }
    None
}

#[cfg(unix)]
fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(".modeldive-update-probe-{}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Install a downloaded release package seamlessly in-place when running from a writable
/// installed app bundle (macOS `.dmg` -> `.app`, Linux `.AppImage`, Windows `.msi`), or open
/// the downloaded installer directly otherwise.
pub fn install_and_restart(downloaded: &Path) -> Result<InstallOutcome, String> {
    if !downloaded.exists() {
        return Err("Downloaded installer file was not found".into());
    }

    #[cfg(target_os = "macos")]
    {
        use std::os::unix::process::CommandExt;

        let is_dmg = downloaded
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dmg"));
        let target_app = is_dmg
            .then(|| std::env::current_exe().ok().and_then(|exe| detect_app_bundle_path(&exe)))
            .flatten()
            .filter(|app| app.is_dir() && app.parent().is_some_and(is_dir_writable));

        if let Some(target_app) = target_app {
            let attach = Command::new("/usr/bin/hdiutil")
                .args(["attach", "-nobrowse", "-readonly", "-mountrandom", "/tmp"])
                .arg(downloaded)
                .output()
                .map_err(|e| format!("Could not launch hdiutil: {e}"))?;
            if !attach.status.success() {
                let err = String::from_utf8_lossy(&attach.stderr).trim().to_string();
                return Err(if err.is_empty() {
                    "Could not mount installer disk image".into()
                } else {
                    format!("Could not mount installer disk image: {err}")
                });
            }
            let stdout = String::from_utf8_lossy(&attach.stdout);
            let mount_point = parse_hdiutil_mount_point(&stdout)
                .ok_or_else(|| "Could not determine mounted disk image location".to_string())?;
            let detach = |mp: &Path| {
                let _ = Command::new("/usr/bin/hdiutil")
                    .args(["detach", "-quiet"])
                    .arg(mp)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            };

            let preferred = mount_point.join("ModelDive.app");
            let source_app = if preferred.is_dir() {
                preferred
            } else {
                let found = std::fs::read_dir(&mount_point)
                    .ok()
                    .and_then(|entries| {
                        entries
                            .filter_map(|e| e.ok().map(|d| d.path()))
                            .find(|p| p.is_dir() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("app")))
                    });
                match found {
                    Some(p) => p,
                    None => {
                        detach(&mount_point);
                        return Err("No ModelDive.app bundle found inside disk image".into());
                    }
                }
            };

            let Some(parent) = target_app.parent() else {
                detach(&mount_point);
                return Err("Invalid target app bundle path".into());
            };
            let bundle_name = target_app.file_name().and_then(|n| n.to_str()).unwrap_or("ModelDive.app");
            let staged = parent.join(format!(".{bundle_name}.new"));
            let backup = parent.join(format!(".{bundle_name}.bak"));
            let _ = std::fs::remove_dir_all(&staged);

            let ditto = Command::new("/usr/bin/ditto")
                .arg(&source_app)
                .arg(&staged)
                .output()
                .map_err(|e| {
                    let _ = std::fs::remove_dir_all(&staged);
                    detach(&mount_point);
                    format!("Could not stage updated app bundle: {e}")
                })?;
            if !ditto.status.success() {
                let _ = std::fs::remove_dir_all(&staged);
                detach(&mount_point);
                let err = String::from_utf8_lossy(&ditto.stderr).trim().to_string();
                return Err(if err.is_empty() {
                    "Could not copy updated app bundle".into()
                } else {
                    format!("Could not copy updated app bundle: {err}")
                });
            }
            if !staged.join("Contents/MacOS/modeldive").is_file() {
                let _ = std::fs::remove_dir_all(&staged);
                detach(&mount_point);
                return Err("Staged app bundle is missing Contents/MacOS/modeldive".into());
            }

            let script = r#"trap '' HUP
pid="$1"
target="$2"
staged="$3"
backup="$4"
mount="$5"
i=0
while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 150 ]; do
    sleep 0.1
    i=$((i + 1))
done
rm -rf "$backup"
if mv "$target" "$backup"; then
    if mv "$staged" "$target"; then
        rm -rf "$backup"
        /usr/bin/hdiutil detach -quiet "$mount" 2>/dev/null || true
        /usr/bin/open -n "$target"
    else
        mv "$backup" "$target" 2>/dev/null || true
        rm -rf "$staged"
        /usr/bin/hdiutil detach -quiet "$mount" 2>/dev/null || true
    fi
else
    rm -rf "$staged"
    /usr/bin/hdiutil detach -quiet "$mount" 2>/dev/null || true
fi"#;
            let spawn_res = Command::new("/bin/sh")
                .arg("-c")
                .arg(script)
                .arg("modeldive-updater")
                .arg(std::process::id().to_string())
                .arg(&target_app)
                .arg(&staged)
                .arg(&backup)
                .arg(&mount_point)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0)
                .spawn();
            if let Err(e) = spawn_res {
                let _ = std::fs::remove_dir_all(&staged);
                detach(&mount_point);
                return Err(format!("Could not launch updater helper: {e}"));
            }
            return Ok(InstallOutcome::RestartNow);
        }

        Command::new("/usr/bin/open")
            .arg(downloaded)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open installer: {e}"))?;
        Ok(InstallOutcome::OpenedInstaller(downloaded.to_path_buf()))
    }

    #[cfg(target_os = "windows")]
    {
        let is_msi = downloaded
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("msi"));
        if is_msi {
            Command::new("msiexec")
                .arg("/i")
                .arg(downloaded)
                .arg("/passive")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Could not launch Windows Installer: {e}"))?;
            return Ok(InstallOutcome::RestartNow);
        }
        Command::new("cmd")
            .args(["/C", "start", ""])
            .arg(downloaded)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open installer: {e}"))?;
        Ok(InstallOutcome::OpenedInstaller(downloaded.to_path_buf()))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use std::os::unix::process::CommandExt;

        let is_appimage = downloaded
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("appimage"));
        if is_appimage {
            if let Some(appimage_os) = std::env::var_os("APPIMAGE") {
                let target = PathBuf::from(appimage_os);
                if target.is_file() && target.parent().is_some_and(is_dir_writable) {
                    let script = r#"trap '' HUP
pid="$1"
src="$2"
target="$3"
new="$target.new"
i=0
while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 150 ]; do
    sleep 0.1
    i=$((i + 1))
done
if cp -f "$src" "$new" && chmod +x "$new" && mv -f "$new" "$target"; then
    "$target" >/dev/null 2>&1 &
else
    rm -f "$new"
fi"#;
                    Command::new("/bin/sh")
                        .arg("-c")
                        .arg(script)
                        .arg("modeldive-updater")
                        .arg(std::process::id().to_string())
                        .arg(downloaded)
                        .arg(&target)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .process_group(0)
                        .spawn()
                        .map_err(|e| format!("Could not launch updater helper: {e}"))?;
                    return Ok(InstallOutcome::RestartNow);
                }
            }
        }
        Command::new("xdg-open")
            .arg(downloaded)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open installer: {e}"))?;
        Ok(InstallOutcome::OpenedInstaller(downloaded.to_path_buf()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn semver_comparison_handles_v_prefix_and_prereleases() {
        assert!(is_newer("v0.3.0", "0.2.0"));
        assert!(is_newer("0.2.1", "0.2.0"));
        assert!(is_newer("1.0.0", "0.9.9"));
        assert!(!is_newer("v0.2.0", "0.2.0"));
        assert!(!is_newer("0.1.9", "0.2.0"));
        assert!(is_newer("v0.3.0-rc1", "0.2.0"));
    }

    #[test]
    fn selects_correct_installer_per_os() {
        let assets = vec![
            obj! { "name" => "ModelDive-0.3.0-macos-universal.dmg", "browser_download_url" => "https://github.com/x/mac.dmg" },
            obj! { "name" => "ModelDive-0.3.0-windows-x64.msi", "browser_download_url" => "https://github.com/x/win.msi" },
            obj! { "name" => "ModelDive-0.3.0-windows-x64.zip", "browser_download_url" => "https://github.com/x/win.zip" },
            obj! { "name" => "ModelDive-0.3.0-linux-x64.AppImage", "browser_download_url" => "https://github.com/x/linux.AppImage" },
            obj! { "name" => "SHA256SUMS.txt", "browser_download_url" => "https://github.com/x/SHA256SUMS.txt" },
        ];
        assert_eq!(select_asset_for_os(&assets, "macos").unwrap().0, "ModelDive-0.3.0-macos-universal.dmg");
        assert_eq!(select_asset_for_os(&assets, "windows").unwrap().0, "ModelDive-0.3.0-windows-x64.msi");
        assert_eq!(select_asset_for_os(&assets, "linux").unwrap().0, "ModelDive-0.3.0-linux-x64.AppImage");
        assert_eq!(find_checksums_url(&assets).as_deref(), Some("https://github.com/x/SHA256SUMS.txt"));
    }

    #[test]
    fn parses_sha256sums_lines() {
        let digest = "a".repeat(64);
        let sums = format!("{digest}  ModelDive-0.3.0-macos-universal.dmg\n");
        assert_eq!(expected_sha256(&sums, "ModelDive-0.3.0-macos-universal.dmg").as_deref(), Some(digest.as_str()));
        assert_eq!(expected_sha256(&sums, "other.dmg"), None);
    }

    #[test]
    fn detects_macos_app_bundle_paths() {
        assert_eq!(
            detect_app_bundle_path(Path::new("/Applications/ModelDive.app/Contents/MacOS/modeldive")),
            Some(PathBuf::from("/Applications/ModelDive.app"))
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Users/me/Applications/ModelDive Beta.app/Contents/MacOS/modeldive")),
            Some(PathBuf::from("/Users/me/Applications/ModelDive Beta.app"))
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Users/me/dev/ModelDive/native/target/release/modeldive")),
            None
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Applications/ModelDive.app/Contents/Resources/helper")),
            None
        );
    }

    #[test]
    fn parses_hdiutil_attach_mount_point() {
        let out = "/dev/disk4          \tGUID_partition_scheme          \t\n\
                   /dev/disk4s1        \tApple_HFS                      \t/tmp/dmg.aBcDeF\n";
        assert_eq!(parse_hdiutil_mount_point(out), Some(PathBuf::from("/tmp/dmg.aBcDeF")));
        let vol = "/dev/disk5s1\tApple_APFS\t/Volumes/ModelDive 0.3.0\n";
        assert_eq!(parse_hdiutil_mount_point(vol), Some(PathBuf::from("/Volumes/ModelDive 0.3.0")));
        assert_eq!(parse_hdiutil_mount_point("no mount here\n"), None);
    }
}
