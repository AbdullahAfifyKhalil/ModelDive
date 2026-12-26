//! Installing a verified update on Linux with one press, whatever the distribution and however
//! ModelDive got there:
//!
//! - an AppImage or an unpacked tarball is replaced in place when its folder can be written to;
//! - a Debian package is updated by the package manager after the system's own password window
//!   (`pkexec`), so `dpkg` keeps knowing the installed version;
//! - anywhere else (no password window, a read-only folder, another package manager) a copy is
//!   installed for this user under `~/.local`, which needs no password, with a menu entry that
//!   takes the place of the old one.
//!
//! The new copy is started once this process has ended; when it does not stay up, the old one
//! comes back.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// How this copy of ModelDive was installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    AppImage(PathBuf),
    /// Installed by dpkg (Debian, Ubuntu, Mint, Pop!_OS…).
    Deb(PathBuf),
    /// A plain executable: the tarball, this user's own copy, or another package manager's.
    Binary(PathBuf),
}

impl Kind {
    /// Release files that can update this copy, best first.
    pub fn assets(&self) -> &'static [&'static str] {
        match self {
            Kind::AppImage(_) => &[".AppImage", ".tar.gz"],
            Kind::Deb(_) => &[".deb", ".tar.gz", ".AppImage"],
            Kind::Binary(_) => &[".tar.gz", ".AppImage"],
        }
    }
}

/// Where a copy for one user goes.
#[derive(Debug, Clone)]
pub struct Places {
    pub data: PathBuf,
    pub bin: PathBuf,
}

impl Places {
    pub fn for_user() -> Option<Places> {
        let home = std::env::var_os("HOME").map(PathBuf::from).filter(|h| h.is_absolute())?;
        let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(".local/share"));
        Some(Places { data, bin: home.join(".local/bin") })
    }
    fn program(&self) -> PathBuf {
        self.data.join("modeldive/app/modeldive")
    }
    fn desktop(&self) -> PathBuf {
        self.data.join("applications/modeldive.desktop")
    }
}

const DEB_PACKAGE: &str = "modeldive";

fn quiet(cmd: &mut Command) -> &mut Command {
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
}

fn find_program(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path).chain(["/usr/bin", "/bin", "/usr/local/bin"].map(PathBuf::from)).map(|d| d.join(name)).find(|p| p.is_file())
}

/// What dpkg says the installed version is.
fn deb_version() -> Option<String> {
    let out = Command::new("dpkg-query").args(["-W", "-f", "${db:Status-Status} ${Version}", DEB_PACKAGE]).stdin(Stdio::null()).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    text.strip_prefix("installed ").filter(|_| out.status.success()).map(|v| v.trim().to_string())
}

fn owned_by_dpkg(exe: &Path) -> bool {
    Command::new("dpkg-query")
        .arg("-S")
        .arg(exe)
        .stdin(Stdio::null())
        .output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).lines().any(|l| l.split(':').next() == Some(DEB_PACKAGE)))
}

/// How the running copy was installed (asked once: neither the file nor its owner changes while
/// it runs, and after an update the path of the running file is no longer readable).
pub fn kind() -> &'static Kind {
    static KIND: std::sync::OnceLock<Kind> = std::sync::OnceLock::new();
    KIND.get_or_init(|| {
        let exe = std::env::current_exe().unwrap_or_default();
        let inside = std::env::var_os("APPDIR").is_some_and(|d| exe.starts_with(d));
        match std::env::var_os("APPIMAGE").map(PathBuf::from) {
            // The variable is inherited by programs an AppImage starts, so it must be about us.
            Some(image) if inside && image.is_file() => Kind::AppImage(image),
            _ if owned_by_dpkg(&exe) => Kind::Deb(exe),
            _ => Kind::Binary(exe),
        }
    })
}

fn make_executable(p: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    if std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o555 == 0o555) {
        return Ok(());
    }
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).map_err(|e| format!("Could not make the update runnable: {e}"))
}

fn beside(target: &Path, suffix: &str) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    target.with_file_name(name)
}

/// Put `new` where `target` is, keeping the old file as `<target>.bak` until the new one has
/// started. Replacing the file of a running program is safe: the running copy keeps its own.
fn replace(new: &Path, target: &Path) -> Result<Option<PathBuf>, String> {
    let staged = beside(target, ".new");
    let backup = beside(target, ".bak");
    let err = |e: std::io::Error| {
        let _ = std::fs::remove_file(&staged);
        format!("Could not write the update to {}: {e}", target.display())
    };
    std::fs::copy(new, &staged).map_err(err)?;
    make_executable(&staged)?;
    let kept = target.is_file();
    if kept {
        let _ = std::fs::remove_file(&backup);
        std::fs::hard_link(target, &backup).or_else(|_| std::fs::copy(target, &backup).map(|_| ())).map_err(err)?;
    }
    std::fs::rename(&staged, target).map_err(err)?;
    Ok(kept.then_some(backup))
}

/// The program inside a verified package, unpacked into `dir` (an AppImage is one already).
fn unpack(package: &Path, dir: &Path) -> Result<PathBuf, String> {
    let name = package.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    if name.ends_with(".appimage") {
        return Ok(package.to_path_buf());
    }
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("Could not unpack the update: {e}"))?;
    let mut cmd = if name.ends_with(".deb") {
        let mut c = Command::new("dpkg-deb");
        c.arg("-x").arg(package).arg(dir);
        c
    } else {
        let mut c = Command::new("tar");
        c.arg("-xzf").arg(package).arg("-C").arg(dir);
        c
    };
    let out = cmd.stdin(Stdio::null()).output().map_err(|e| format!("Could not unpack the update: {e}"))?;
    if !out.status.success() {
        return Err(format!("Could not unpack the update: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let direct = dir.join("usr/bin/modeldive");
    if direct.is_file() {
        return Ok(direct);
    }
    std::fs::read_dir(dir).ok().into_iter().flatten().flatten().map(|e| e.path().join("modeldive")).find(|p| p.is_file()).ok_or_else(|| "The update holds no modeldive program".to_string())
}

/// The new program must start on this machine and be the version it claims, before anything here
/// is replaced by it.
fn check_runs(program: &Path, version: &str) -> Result<(), String> {
    make_executable(program)?;
    let mut cmd = Command::new(program);
    if program.extension().is_some_and(|e| e.eq_ignore_ascii_case("appimage")) {
        // Works with and without FUSE.
        cmd.env("APPIMAGE_EXTRACT_AND_RUN", "1");
    }
    let out = cmd.arg("--version").env_remove("APPDIR").env_remove("APPIMAGE").stdin(Stdio::null()).output().map_err(|e| format!("The new version does not start here: {e}"))?;
    let said = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() || !said.split_whitespace().any(|w| w == version) {
        let why = String::from_utf8_lossy(&out.stderr).trim().chars().take(200).collect::<String>();
        return Err(format!("The new version does not start here: {}", if why.is_empty() { said.trim() } else { &why }));
    }
    Ok(())
}

/// Install `program` for this user only, with a menu entry that hides the system's older one.
fn install_for_user(program: &Path, places: &Places) -> Result<(PathBuf, Option<PathBuf>), String> {
    let target = places.program();
    let make = |p: &Path| p.parent().map_or(Ok(()), std::fs::create_dir_all).map_err(|e| format!("Could not create {}: {e}", p.display()));
    make(&target)?;
    let backup = replace(program, &target)?;

    let icon = places.data.join("icons/hicolor/256x256/apps/modeldive.png");
    if !icon.is_file() && make(&icon).is_ok() {
        let _ = std::fs::write(&icon, crate::icon::png(256));
    }
    let desktop = places.desktop();
    make(&desktop)?;
    let quoted = target.display().to_string().replace('\\', "\\\\").replace('"', "\\\"").replace('`', "\\`").replace('$', "\\$").replace('%', "%%");
    let entry = include_str!("../../../../packaging/linux/modeldive.desktop").replace("Exec=modeldive %f", &format!("Exec=\"{quoted}\" %f"));
    std::fs::write(&desktop, entry).map_err(|e| format!("Could not write the menu entry: {e}"))?;
    if let Some(dir) = desktop.parent() {
        let _ = quiet(Command::new("update-desktop-database").arg(dir)).status();
    }
    // `modeldive` in a terminal: only where nothing of the user's own is in the way.
    let link = places.bin.join("modeldive");
    let ours = std::fs::read_link(&link).is_ok_and(|to| to == target);
    if !ours && std::fs::symlink_metadata(&link).is_err() && make(&link).is_ok() {
        let _ = std::os::unix::fs::symlink(&target, &link);
    }
    Ok((target, backup))
}

/// Remove this user's own copy's menu entry and terminal link once the system package is newer
/// (installed by hand meanwhile), so the menu starts the newer one.
pub fn give_way_to_newer_package() {
    let (Some(places), Some(system)) = (Places::for_user(), deb_version()) else { return };
    if std::env::current_exe().is_ok_and(|e| e == places.program()) && super::is_newer(&system, env!("CARGO_PKG_VERSION")) {
        let _ = std::fs::remove_file(places.desktop());
        let link = places.bin.join("modeldive");
        if std::fs::read_link(&link).is_ok_and(|to| to == places.program()) {
            let _ = std::fs::remove_file(link);
        }
    }
}

enum Asked {
    Done,
    /// The user closed the password window.
    Declined,
    /// No password window on this desktop, or the package manager failed.
    Unavailable,
}

/// Let the package manager install the package, behind the system's own password window.
fn install_deb(package: &Path, version: &str) -> Asked {
    let (Some(pkexec), Some(apt)) = (find_program("pkexec"), find_program("apt-get")) else { return Asked::Unavailable };
    let status = quiet(Command::new(pkexec).arg(apt).args(["install", "-y", "-o", "DPkg::Lock::Timeout=120"]).arg(package)).status();
    match status.ok().and_then(|s| s.code()) {
        Some(126) => Asked::Declined,
        Some(0) if deb_version().as_deref() == Some(version) => Asked::Done,
        _ => Asked::Unavailable,
    }
}

/// Waits for the old process, starts the new copy, and brings the old one back when the new one
/// does not stay up. Arguments: old pid, program, backup (or empty).
const RELAUNCH: &str = r#"trap '' HUP
pid="$1"; target="$2"; backup="$3"
unset APPDIR APPIMAGE ARGV0 OWD LD_LIBRARY_PATH
i=0
while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 300 ]; do sleep 0.1; i=$((i + 1)); done
"$target" >/dev/null 2>&1 &
child=$!
i=0
while kill -0 "$child" 2>/dev/null && [ "$i" -lt 10 ]; do sleep 1; i=$((i + 1)); done
# Still up, or closed by its user: the update is good. Ended with an error: it is not.
if kill -0 "$child" 2>/dev/null || wait "$child"; then
    [ -n "$backup" ] && rm -f "$backup"
elif [ -n "$backup" ] && [ -f "$backup" ]; then
    mv -f "$backup" "$target" && exec "$target" >/dev/null 2>&1
fi
exit 0"#;

fn relaunch(target: &Path, backup: Option<&Path>) -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    quiet(Command::new("/bin/sh").arg("-c").arg(RELAUNCH).arg("modeldive-updater").arg(std::process::id().to_string()).arg(target).arg(backup.unwrap_or(Path::new(""))))
        .process_group(0)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not launch updater helper: {e}"))
}

/// Install the verified `package` over the copy described by `kind`, and leave a helper behind
/// that starts it when this process ends. Returns the program that will start.
pub fn install(package: &Path, version: &str, kind: &Kind, places: Option<&Places>, scratch: &Path) -> Result<PathBuf, String> {
    let is_deb = package.extension().is_some_and(|e| e.eq_ignore_ascii_case("deb"));
    if let (Kind::Deb(exe), true) = (kind, is_deb) {
        match install_deb(package, version) {
            Asked::Done => {
                relaunch(exe, None)?;
                return Ok(exe.clone());
            }
            Asked::Declined => return Err("The password window was closed, so nothing was changed.".into()),
            Asked::Unavailable => {}
        }
    }
    let program = unpack(package, scratch)?;
    check_runs(&program, version)?;
    let is_image = program == package;
    let in_place = match kind {
        Kind::AppImage(p) if is_image => Some(p),
        Kind::Binary(p) if !is_image => Some(p),
        _ => None,
    }
    .filter(|p| p.is_file() && p.parent().is_some_and(super::is_dir_writable));
    let (target, backup) = match (in_place, places) {
        (Some(p), _) => (p.clone(), replace(&program, p)?),
        (None, Some(places)) => install_for_user(&program, places)?,
        (None, None) => return Err("There is no home folder to install the update into.".into()),
    };
    let _ = std::fs::remove_dir_all(scratch);
    relaunch(&target, backup.as_deref())?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("modeldive-linux-update-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A stand-in program: says its version, and leaves a mark when started without arguments.
    fn program(at: &Path, version: &str, mark: &Path, stays: bool) {
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at, format!("#!/bin/sh\nif [ \"$1\" = --version ]; then echo \"modeldive {version} (test)\"; exit 0; fi\necho {version} >> '{}'\n{}", mark.display(), if stays { "sleep 4" } else { "exit 1" })).unwrap();
        make_executable(at).unwrap();
    }

    fn tarball(d: &Path, version: &str, mark: &Path, stays: bool) -> PathBuf {
        let folder = format!("ModelDive-{version}-linux-x86_64");
        program(&d.join("pkg").join(&folder).join("modeldive"), version, mark, stays);
        let out = d.join(format!("{folder}.tar.gz"));
        assert!(Command::new("tar").arg("-czf").arg(&out).arg("-C").arg(d.join("pkg")).arg(&folder).status().unwrap().success());
        out
    }

    #[test]
    fn a_tarball_copy_is_replaced_in_place() {
        let d = dir("inplace");
        let exe = d.join("app/modeldive");
        program(&exe, "1.0.0", &d.join("mark"), true);
        let pkg = tarball(&d, "2.0.0", &d.join("mark"), true);
        let got = install(&pkg, "2.0.0", &Kind::Binary(exe.clone()), None, &d.join("scratch")).unwrap();
        assert_eq!(got, exe);
        assert!(check_runs(&exe, "2.0.0").is_ok());
        assert!(!d.join("scratch").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_copy_that_cannot_be_written_to_moves_to_the_home_folder() {
        let d = dir("home folder");
        let places = Places { data: d.join("share"), bin: d.join("bin") };
        let pkg = tarball(&d, "2.0.0", &d.join("mark"), true);
        // An executable that is not there stands for a folder that cannot be written to.
        let got = install(&pkg, "2.0.0", &Kind::Binary(d.join("gone/modeldive")), Some(&places), &d.join("scratch")).unwrap();
        assert_eq!(got, places.program());
        let entry = std::fs::read_to_string(places.desktop()).unwrap();
        assert!(entry.contains(&format!("Exec=\"{}\" %f", got.display())), "{entry}");
        assert_eq!(std::fs::read_link(places.bin.join("modeldive")).unwrap(), got);
        assert!(places.data.join("icons/hicolor/256x256/apps/modeldive.png").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_wrong_or_broken_package_changes_nothing() {
        let d = dir("broken");
        let exe = d.join("app/modeldive");
        program(&exe, "1.0.0", &d.join("mark"), true);
        let pkg = tarball(&d, "2.0.0", &d.join("mark"), true);
        assert!(install(&pkg, "3.0.0", &Kind::Binary(exe.clone()), None, &d.join("s")).is_err());
        std::fs::write(&pkg, b"not a tarball").unwrap();
        assert!(install(&pkg, "2.0.0", &Kind::Binary(exe.clone()), None, &d.join("s")).is_err());
        assert!(check_runs(&exe, "1.0.0").is_ok(), "the old copy is untouched");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_old_copy_comes_back_when_the_new_one_does_not_stay_up() {
        let d = dir("rollback");
        let (exe, mark) = (d.join("app/modeldive"), d.join("mark"));
        program(&exe, "1.0.0", &mark, true);
        program(&d.join("new"), "2.0.0", &mark, false);
        let backup = replace(&d.join("new"), &exe).unwrap().unwrap();
        // A process that has ended already: the helper starts the new copy at once.
        let status = Command::new("/bin/sh").arg("-c").arg(RELAUNCH).args(["t", "999999"]).arg(&exe).arg(&backup).status().unwrap();
        assert!(status.success());
        assert_eq!(std::fs::read_to_string(&mark).unwrap(), "2.0.0\n1.0.0\n");
        assert!(check_runs(&exe, "1.0.0").is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn each_kind_asks_for_a_package_it_can_install() {
        assert_eq!(Kind::Deb("/usr/bin/modeldive".into()).assets()[0], ".deb");
        assert_eq!(Kind::AppImage("/x.AppImage".into()).assets()[0], ".AppImage");
        assert_eq!(Kind::Binary("/opt/modeldive".into()).assets()[0], ".tar.gz");
    }
}
