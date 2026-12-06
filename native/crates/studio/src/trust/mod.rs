//! Trust: the safety scan, the provenance and licence card, file fingerprints and the shareable
//! report (ROADMAP E14, E18, E19). The Trust view (`views::trust`), the `modeldive trust`
//! command and the `view.trust.*` capabilities all use these functions.

pub mod hash;
pub mod provenance;
pub mod report;
pub mod safety;

use modeldive_core::Json;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub(crate) fn safety_rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).ok().filter(|r| !r.as_os_str().is_empty()).unwrap_or(p).display().to_string()
}

/// The scan started when a model opened: (path, result once done).
static ON_OPEN: Mutex<Option<(PathBuf, Option<Json>, bool)>> = Mutex::new(None);

/// Start the safety scan for a newly opened local model (a background thread; cheap: only
/// pickles and small text files are read). Remote models are not scanned here.
pub fn scan_on_open(path: &Path, metadata: Json) {
    if std::env::var("MODELDIVE_NO_SAFETY_SCAN").is_ok() || !path.exists() {
        return;
    }
    let p = path.to_path_buf();
    *ON_OPEN.lock().unwrap_or_else(|e| e.into_inner()) = Some((p.clone(), None, false));
    std::thread::spawn(move || {
        let j = safety::scan(&p, Some(&metadata), &|| false);
        if let Some(slot) = ON_OPEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut().filter(|s| s.0 == p) {
            slot.1 = Some(j);
        }
    });
}

/// The on-open scan's result for this path, if it finished.
pub fn on_open_result(path: &Path) -> Option<Json> {
    ON_OPEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|s| s.0 == path).and_then(|s| s.1.clone())
}

/// Once per model: the words for a notice when the on-open scan found something to look at.
pub fn take_alert() -> Option<String> {
    let mut g = ON_OPEN.lock().unwrap_or_else(|e| e.into_inner());
    let slot = g.as_mut()?;
    let j = slot.1.as_ref()?;
    if slot.2 {
        return None;
    }
    slot.2 = true;
    let n = |k: &str| j.get(k).and_then(Json::as_i64).unwrap_or(0);
    match j.get("verdict").and_then(Json::as_str) {
        Some("danger") => Some(crate::lang::trf("Safety scan: {} findings could run code when this model is loaded elsewhere. See Trust.", &[&n("danger")])),
        Some("review") => Some(crate::lang::trf("Safety scan: {} things to review before sharing or loading this model elsewhere. See Trust.", &[&n("review")])),
        _ => None,
    }
}

/// Today as YYYY-MM-DD (UTC).
pub fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    // Civil date from days since 1970 (Howard Hinnant's algorithm).
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mth = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mth <= 2);
    format!("{y:04}-{mth:02}-{d:02}")
}

/// The SHA-256 a file is known to have: a Hugging Face cache snapshot links each LFS file to
/// `blobs/<sha256>`, so the link's name is the Hub's own hash of the file.
pub fn expected_hash(p: &Path) -> Option<String> {
    let target = std::fs::read_link(p).ok()?;
    let name = target.file_name()?.to_str()?;
    (name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit())).then(|| name.to_ascii_lowercase())
}
