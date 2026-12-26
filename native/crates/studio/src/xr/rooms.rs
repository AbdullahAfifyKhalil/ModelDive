//! Saved AR room layouts (6k): where every model sits in a real room, its scale, turn and lock,
//! the user's own lock, passthrough dimming, the shelf, bookmarks, the WebXR persistent anchor
//! handle and the model and view that were open. One JSON file per room in
//! `<settings>/xr-rooms/`; every save keeps the previous version (`<name>.N.json`, ten kept) so a
//! save can be undone. The app is the single writer: the last save wins.

use std::path::PathBuf;

use modeldive_core::{obj, Json};

/// Versions kept per room for undo.
pub const HISTORY: usize = 10;

pub fn dir() -> PathBuf {
    crate::settings::dir().join("xr-rooms")
}

/// A safe file stem for a room name (letters, digits, space, - and _; at most 60 characters).
pub fn stem(name: &str) -> Option<String> {
    let s: String = name.trim().chars().filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_')).take(60).collect();
    let s = s.trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn path(name: &str) -> Option<PathBuf> {
    stem(name).map(|s| dir().join(format!("{s}.json")))
}

/// Every saved room: name, when saved, and the model it had.
pub fn list() -> Vec<Json> {
    let mut out: Vec<(u64, Json)> = Vec::new();
    for e in std::fs::read_dir(dir()).into_iter().flatten().flatten() {
        let p = e.path();
        let Some(name) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        if p.extension().and_then(|x| x.to_str()) != Some("json") || name.contains('.') {
            continue;
        }
        let Ok(j) = std::fs::read_to_string(&p).map(|t| Json::parse(&t).unwrap_or_default()) else { continue };
        let saved = j.get("saved").and_then(Json::as_i64).unwrap_or(0) as u64;
        out.push((saved, obj! { "name" => name, "saved" => saved, "model" => j.get("model").cloned().unwrap_or(Json::Null), "models" => j.get("shelf").and_then(Json::as_array).map(|a| a.len() + 1).unwrap_or(1), "versions" => versions(name).len() }));
    }
    out.sort_by_key(|x| std::cmp::Reverse(x.0));
    out.into_iter().map(|x| x.1).collect()
}

fn versions(name: &str) -> Vec<PathBuf> {
    let Some(s) = stem(name) else { return Vec::new() };
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let f = p.file_name()?.to_str()?.to_string();
            let n = f.strip_prefix(&format!("{s}."))?.strip_suffix(".json")?.parse::<u64>().ok()?;
            Some((n, p))
        })
        .collect();
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

/// Save (replace) a room; the previous file becomes a version. Returns the stored room.
pub fn save(name: &str, room: &Json) -> Result<Json, String> {
    let p = path(name).ok_or("a room needs a name")?;
    let text = room.to_compact();
    if text.len() > 2_000_000 {
        return Err("the room is too large (over 2 MB)".into());
    }
    std::fs::create_dir_all(dir()).map_err(|e| e.to_string())?;
    if !p.exists() && list().len() >= 100 {
        return Err("room limit reached (maximum 100 saved rooms)".into());
    }
    if p.exists() {
        let s = stem(name).unwrap_or_default();
        let next = versions(name).last().and_then(|v| v.file_name()?.to_str()?.rsplit('.').nth(1)?.parse::<u64>().ok()).map_or(1, |n| n + 1);
        let _ = std::fs::rename(&p, dir().join(format!("{s}.{next}.json")));
        let all = versions(name);
        for old in all.iter().take(all.len().saturating_sub(HISTORY)) {
            let _ = std::fs::remove_file(old);
        }
    }
    let mut r = room.clone();
    r.insert("name", stem(name).unwrap_or_default());
    r.insert("saved", crate::catalog::clients::now());
    r.insert("format", "modeldive-room/1");
    modeldive_core::map::atomic_write(&p, r.to_pretty().as_bytes()).map_err(|e| e.to_string())?;
    Ok(r)
}

pub fn load(name: &str) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path(name)?).ok()?).ok()
}

/// Undo the last save: the newest version becomes the room again.
pub fn undo(name: &str) -> Result<Json, String> {
    let p = path(name).ok_or("a room needs a name")?;
    let last = versions(name).pop().ok_or("nothing to undo")?;
    std::fs::rename(&last, &p).map_err(|e| e.to_string())?;
    load(name).ok_or_else(|| "unreadable".into())
}

pub fn delete(name: &str) -> Result<(), String> {
    let p = path(name).ok_or("a room needs a name")?;
    std::fs::remove_file(&p).map_err(|e| e.to_string())?;
    for v in versions(name) {
        let _ = std::fs::remove_file(v);
    }
    Ok(())
}

pub fn rename(from: &str, to: &str) -> Result<(), String> {
    let (a, b) = (path(from).ok_or("no such room")?, path(to).ok_or("a room needs a name")?);
    if b.exists() {
        return Err("a room with that name exists".into());
    }
    let j = load(from).ok_or("no such room")?;
    save(to, &j)?;
    let _ = std::fs::remove_file(a);
    for v in versions(from) {
        let _ = std::fs::remove_file(v);
    }
    Ok(())
}

/// Export to a file anywhere / import from one (a room file is plain JSON). A file that exists is
/// replaced only with `overwrite`.
pub fn export(name: &str, to: &std::path::Path, overwrite: bool) -> Result<(), String> {
    let j = load(name).ok_or("no such room")?;
    crate::catalog::util::write_file_checked(to, j.to_pretty().as_bytes(), overwrite).map_err(|e| e.message)
}

pub fn import(from: &std::path::Path, name: Option<&str>) -> Result<String, String> {
    let j = Json::parse(&std::fs::read_to_string(from).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if j.get("format").and_then(Json::as_str).is_some_and(|f| !f.starts_with("modeldive-room/")) {
        return Err("not a ModelDive room file".into());
    }
    let n = name.map(str::to_string).or_else(|| j.get("name").and_then(Json::as_str).map(str::to_string)).ok_or("the file has no room name")?;
    save(&n, &j)?;
    Ok(stem(&n).unwrap_or_default())
}

/// What reopening a room asks of the app (round six): pre-warm the room's model (open it when
/// another one, or none, is open), re-add every model session that was saved with the room
/// (placed where it stood), and re-run the ones that were running with their prompts. `may_load`
/// (the device's modify scope) gates the first two, `may_run` (run scope) the re-runs; the
/// scopes themselves are not changed. Returns catalog calls, in order.
pub fn restore_plan(room: &Json, open_path: Option<&str>, open_sessions: &[String], may_load: bool, may_run: bool) -> Vec<(String, Json)> {
    let mut out = Vec::new();
    if !may_load {
        return out;
    }
    let exists = |p: &str| !p.is_empty() && std::path::Path::new(p).exists();
    if let Some(p) = room.get("model_path").and_then(Json::as_str).filter(|p| exists(p)) {
        if open_path != Some(p) {
            out.push(("model.open".to_string(), obj! { "path" => p }));
        }
    }
    let mut seen: Vec<String> = open_sessions.to_vec();
    for m in room.get("sessions").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default() {
        let Some(p) = m.get("path").and_then(Json::as_str).filter(|p| exists(p)).map(str::to_string) else { continue };
        // The same file twice in one room is two sessions; one already loaded counts once.
        if let Some(k) = seen.iter().position(|x| *x == p) {
            seen.remove(k);
        } else {
            out.push(("view.models.add".to_string(), obj! { "path" => p.as_str() }));
        }
        let mut place = obj! { "path" => p.as_str() };
        if let Some(a) = m.get("place").filter(|a| a.as_array().is_some_and(|a| a.len() == 3)) {
            place.insert("at", a.clone());
        }
        if let Some(sc) = m.get("scale").and_then(Json::as_f64) {
            place.insert("scale", sc);
        }
        out.push(("view.models.place".to_string(), place));
        let running = matches!(m.get("status").and_then(Json::as_str), Some("running") | Some("paused"));
        if may_run && running {
            if let Some(pr) = m.get("prompt").and_then(Json::as_str).filter(|x| !x.is_empty()) {
                out.push(("view.models.run".to_string(), obj! { "path" => p.as_str(), "prompt" => pr }));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_undo_rename_delete() {
        // The shared per-process test settings folder (no env change); only rooms live in `dir()`.
        let d = crate::settings::test_dir().join("rooms-test");
        let _ = std::fs::create_dir_all(&d);
        let _ = std::fs::remove_dir_all(dir());
        let room = obj! { "place" => obj! { "pos" => vec![0.1, 0.0, -1.0], "yaw" => 0.5, "scale" => 0.4 }, "lock_model" => true, "lock_me" => false, "model" => "tiny" };
        save("Living room", &room).unwrap();
        let mut r2 = room.clone();
        r2.insert("lock_model", false);
        save("Living room", &r2).unwrap();
        assert_eq!(load("Living room").unwrap().get("lock_model").and_then(Json::as_bool), Some(false));
        assert_eq!(list()[0].get("versions").and_then(Json::as_i64), Some(1));
        let back = undo("Living room").unwrap();
        assert_eq!(back.get("lock_model").and_then(Json::as_bool), Some(true));
        assert_eq!(back.at(&["place", "scale"]).and_then(Json::as_f64), Some(0.4));
        rename("Living room", "Office").unwrap();
        assert!(load("Living room").is_none() && load("Office").is_some());
        let f = d.join("export.json");
        export("Office", &f, false).unwrap();
        std::fs::write(&f, "precious").unwrap();
        assert!(export("Office", &f, false).unwrap_err().contains("overwrite"));
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "precious");
        export("Office", &f, true).unwrap();
        assert_eq!(import(&f, Some("Copy")).unwrap(), "Copy");
        delete("Office").unwrap();
        assert_eq!(list().len(), 1);
        assert!(stem("../../etc").is_some_and(|s| !s.contains('/') && !s.contains('.')));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn restore_plan_warms_places_and_reruns() {
        let here = env!("CARGO_MANIFEST_DIR");
        let tiny = format!("{here}/tests/fixtures/tiny_lm");
        let room = obj! { "model_path" => tiny.as_str(), "sessions" => vec![
            obj! { "path" => tiny.as_str(), "place" => vec![1.0, 0.0, 0.0], "scale" => 0.5, "status" => "running", "prompt" => "Hi" },
            obj! { "path" => "/no/such/model", "status" => "ready" },
        ] };
        let plan = restore_plan(&room, None, &[], true, true);
        let names: Vec<&str> = plan.iter().map(|p| p.0.as_str()).collect();
        assert_eq!(names, ["model.open", "view.models.add", "view.models.place", "view.models.run"]);
        assert_eq!(plan[2].1.get("scale").and_then(Json::as_f64), Some(0.5));
        // Already open and loaded: only placed; no run scope: no re-run; no modify scope: nothing.
        let plan = restore_plan(&room, Some(&tiny), std::slice::from_ref(&tiny), true, false);
        assert_eq!(plan.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["view.models.place"]);
        assert!(restore_plan(&room, None, &[], false, true).is_empty());
    }
}
