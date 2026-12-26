//! Scopes: what a client token may do, and which scopes each capability needs (from its
//! catalog flags, so a new capability is covered the moment it is declared).
//!
//! - read: inspect, context, snapshots (read-only capabilities)
//! - run: model runs and jobs (view actions, runners, job control)
//! - modify: the Workspace, settings, views/history, opening and closing models
//! - files: anything that writes a file at a caller's path (export, save, convert)
//! - network: anything that reaches the internet (the Hub, hosted inference)
//! - admin: client-token management, and what opens the app to others (`ADMIN_SETTINGS_KEYS`,
//!   `ADMIN_ACTIONS`)
//!
//! A capability needs its base scope plus `files` when it writes and `network` when it is open
//! world. The OpenAI-compatible routes need `run`.

use modeldive_core::Json;

use super::Capability;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scope {
    Read,
    Run,
    Modify,
    Files,
    Network,
    Admin,
}

pub const ALL: [Scope; 6] = [Scope::Read, Scope::Run, Scope::Modify, Scope::Files, Scope::Network, Scope::Admin];

impl Scope {
    pub fn name(self) -> &'static str {
        match self {
            Scope::Read => "read",
            Scope::Run => "run",
            Scope::Modify => "modify",
            Scope::Files => "files",
            Scope::Network => "network",
            Scope::Admin => "admin",
        }
    }
    pub fn parse(s: &str) -> Option<Scope> {
        ALL.into_iter().find(|x| x.name().eq_ignore_ascii_case(s.trim()))
    }
    /// English, for the Settings and Serve lists (translated there).
    pub fn describe(self) -> &'static str {
        match self {
            Scope::Read => "Read: inspect the model, views, snapshots",
            Scope::Run => "Run: model runs and jobs",
            Scope::Modify => "Modify: workspace, settings, open/close models",
            Scope::Files => "Files: write files at given paths",
            Scope::Network => "Network: the Hub and hosted inference",
            Scope::Admin => "Admin: manage client tokens",
        }
    }
}

/// Parse "read,run" (or "all").
pub fn parse_list(s: &str) -> Result<Vec<Scope>, String> {
    if s.trim().eq_ignore_ascii_case("all") {
        return Ok(ALL.to_vec());
    }
    let mut out = Vec::new();
    for part in s.split(',').filter(|p| !p.trim().is_empty()) {
        let sc = Scope::parse(part).ok_or_else(|| format!("unknown scope \"{}\" (read, run, modify, files, network, admin)", part.trim()))?;
        if !out.contains(&sc) {
            out.push(sc);
        }
    }
    out.sort();
    Ok(out)
}

pub fn list_string(s: &[Scope]) -> String {
    s.iter().map(|x| x.name()).collect::<Vec<_>>().join(",")
}

const MODIFY_PREFIXES: [&str; 7] = ["model.", "models.", "workspace.", "settings.", "views.", "history.", "results."];

/// The base scope of a capability.
pub fn base(c: &Capability) -> Scope {
    if c.name.starts_with("tokens.") {
        Scope::Admin
    } else if c.read_only {
        Scope::Read
    } else if MODIFY_PREFIXES.iter().any(|p| c.name.starts_with(p)) {
        Scope::Modify
    } else {
        Scope::Run
    }
}

/// Settings keys that alter server exposure, tool execution, or filesystem destinations:
/// changing them through the API requires `Scope::Admin`.
pub const ADMIN_SETTINGS_KEYS: &[&str] = &["api_enabled", "api_port", "api_open_model_routes", "assistant_tools", "record_folder"];

/// View actions that do what `ADMIN_SETTINGS_KEYS` or `tokens.revoke` guard (or show the app's own token, which
/// holds every scope): they need `Scope::Admin` too. A test in this file finds actions that write
/// one of those settings and are missing here.
pub const ADMIN_ACTIONS: &[&str] =
    &["view.serve.keyless", "view.serve.switch", "view.serve.show_token", "view.settings.keyless", "view.settings.server", "view.settings.reset", "view.headset.switch", "view.headset.revoke"];

/// Actions that delete or change what the user made, or start long training, with the scope each
/// needs besides its usual ones (the training and import actions leave files behind). The
/// assistant asks before every one of them. `view.headset.rooms` does so only for some
/// operations: `destructive_for`.
pub const DESTRUCTIVE: &[(&str, Scope)] = &[
    ("view.annotations.remove", Scope::Modify),
    ("view.annotations.edit", Scope::Modify),
    ("view.algorithms.add", Scope::Files),
    ("view.algorithms.import", Scope::Files),
    ("view.design.custom_block", Scope::Files),
    ("view.train.start", Scope::Files),
    ("view.train.ft_start", Scope::Files),
    ("view.features.train_sae", Scope::Files),
    ("view.circuits.train_lens", Scope::Files),
];

pub fn destructive(name: &str) -> bool {
    DESTRUCTIVE.iter().any(|(n, _)| *n == name)
}

/// `destructive`, and the saved rooms' operations that delete or replace one.
pub fn destructive_for(name: &str, args: &Json) -> bool {
    destructive(name) || name == "view.headset.rooms" && args.get("op").and_then(Json::as_str).is_some_and(|o| matches!(o, "delete" | "rename" | "undo" | "import"))
}

/// Does this call reach the network, although the capability as a whole does not? Every protein
/// but the built-in example comes from the AlphaFold database.
pub fn fetches(name: &str, args: &Json) -> bool {
    name == "view.bioinformatics.show" && args.get("name").and_then(Json::as_str).is_some_and(|n| n != "example")
}

/// Does a URI / path string reach out to a remote host (Hub, Kaggle, HTTP(S))?
pub fn is_remote_uri(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("hf://")
        || lower.starts_with("kaggle://")
        || lower.starts_with("kaggle:")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
}

/// Every scope a capability needs statically.
pub fn required(c: &Capability) -> Vec<Scope> {
    let mut v = vec![base(c)];
    if c.writes && !v.contains(&Scope::Files) {
        v.push(Scope::Files);
    }
    if c.open_world && !v.contains(&Scope::Network) {
        v.push(Scope::Network);
    }
    if ADMIN_ACTIONS.contains(&c.name.as_str()) {
        v.push(Scope::Admin);
    }
    if let Some((_, s)) = DESTRUCTIVE.iter().find(|(n, _)| *n == c.name) {
        if !v.contains(s) {
            v.push(*s);
        }
    }
    v
}

/// Does this call write a file its arguments name, although the capability as a whole is not
/// flagged `writes`?
pub fn exports_room(name: &str, args: &Json) -> bool {
    name == "view.headset.rooms" && args.get("op").and_then(Json::as_str) == Some("export")
}

/// Every scope a capability needs for these specific arguments (adds dynamic scopes when a
/// capability performs network access, file writes, or security-sensitive mutations based on its
/// arguments).
pub fn required_for(c: &Capability, args: &Json) -> Vec<Scope> {
    let mut v = required(c);
    let mut add = |s: Scope| {
        if !v.contains(&s) {
            v.push(s);
        }
    };
    match c.name.as_str() {
        "model.open" => {
            if args.get("path").and_then(Json::as_str).is_some_and(is_remote_uri) {
                add(Scope::Network);
            }
        }
        "snapshot.view" => {
            if args.get("save_to").and_then(Json::as_str).is_some_and(|s| !s.is_empty()) {
                add(Scope::Files);
            }
        }
        "assistant.open" => {
            if args.get("send").and_then(Json::as_bool) == Some(true) {
                add(Scope::Network);
            }
            if args.get("image").and_then(Json::as_str).is_some_and(|s| !s.is_empty()) {
                add(Scope::Network);
                add(Scope::Files);
            }
            if args.get("confirm").and_then(Json::as_str).is_some_and(|a| matches!(a, "allow" | "always")) {
                add(Scope::Admin);
            }
        }
        _ if exports_room(&c.name, args) => add(Scope::Files),
        _ if fetches(&c.name, args) => add(Scope::Network),
        "settings.set" if args.get("key").and_then(Json::as_str).is_some_and(|k| ADMIN_SETTINGS_KEYS.contains(&k)) => {
            add(Scope::Admin);
        }
        _ => {}
    }
    v
}

/// The scopes in `need` that `have` lacks.
pub fn missing(need: &[Scope], have: &[Scope]) -> Vec<Scope> {
    need.iter().copied().filter(|s| !have.contains(s)).collect()
}

/// Calls the window asks the user about (when the client has no standing approval): anything
/// that changes state, writes a file, reaches the network or is a long run.
pub fn needs_confirmation(c: &Capability) -> bool {
    !c.read_only || c.writes || c.open_world
}

/// Dynamic confirmation check taking the call's arguments into account.
pub fn needs_confirmation_for(c: &Capability, args: &Json) -> bool {
    if needs_confirmation(c) {
        return true;
    }
    match c.name.as_str() {
        "snapshot.view" => args.get("save_to").and_then(Json::as_str).is_some_and(|s| !s.is_empty()),
        "model.open" => args.get("path").and_then(Json::as_str).is_some_and(is_remote_uri),
        "assistant.open" => {
            args.get("send").and_then(Json::as_bool) == Some(true)
                || args.get("image").and_then(Json::as_str).is_some_and(|s| !s.is_empty())
                || args.get("confirm").and_then(Json::as_str).is_some_and(|a| matches!(a, "allow" | "always"))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_list() {
        assert_eq!(parse_list("run, read").unwrap_or_default(), vec![Scope::Read, Scope::Run]);
        assert_eq!(parse_list("all").unwrap_or_default().len(), 6);
        assert!(parse_list("read,root").is_err());
        assert_eq!(list_string(&[Scope::Read, Scope::Files]), "read,files");
    }

    #[test]
    fn destructive_actions_exist_and_need_their_scope() {
        let caps = crate::catalog::standard();
        let cap = |n: &str| caps.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("no capability {n}"));
        for (n, s) in DESTRUCTIVE {
            assert!(required(cap(n)).contains(s) && !cap(n).read_only, "{n}");
            assert!(crate::assistant::needs_yes(cap(n)), "the assistant asks before {n}");
        }
        let rooms = cap("view.headset.rooms");
        for (op, asks) in [("delete", true), ("undo", true), ("rename", true), ("import", true), ("export", true), ("list", false)] {
            assert_eq!(crate::assistant::needs_yes_for(rooms, &modeldive_core::obj! { "op" => op }), asks, "{op}");
        }
    }

    #[test]
    fn what_reaches_the_network_needs_the_scope() {
        let caps = crate::catalog::standard();
        let cap = |n: &str| caps.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("no capability {n}"));
        for n in ["models.start", "models.use", "models.download", "view.bioinformatics.alphafold", "view.bioinformatics.uniprot", "view.bioinformatics.pdb", "view.agent_lab.ab_run", "view.benchmark.start"] {
            assert!(required(cap(n)).contains(&Scope::Network), "{n}");
        }
        for n in ["models.start", "models.use", "models.download"] {
            assert_eq!(base(cap(n)), Scope::Modify, "{n}");
        }
        let show = cap("view.bioinformatics.show");
        assert!(required_for(show, &modeldive_core::obj! { "name" => "p53" }).contains(&Scope::Network));
        assert!(!required_for(show, &modeldive_core::obj! { "name" => "example" }).contains(&Scope::Network));
    }

    /// Reads the sources: every place that writes a setting `ADMIN_SETTINGS_KEYS` guards (or the
    /// headset server's own settings) is either an action in `ADMIN_ACTIONS` or a function below
    /// that no API call reaches. A new one fails here until it is put in one of the two.
    #[test]
    fn every_action_that_writes_a_guarded_setting_needs_admin() {
        const NOT_ACTIONS: &[(&str, &str)] = &[
            ("catalog/app_caps.rs", "set_setting"), // checks the scope itself
            ("app.rs", "frame"), // puts back what it took out
            ("settings.rs", "load"),
            ("settings.rs", "from_json"),
            ("xr/mod.rs", "xr_tick"),
            ("views/serve.rs", "draw"),
            ("views/serve.rs", "openai"),
            ("views/headset.rs", "draw"),
            ("views/app.rs", "draw"),
            ("views/app.rs", "path_chosen"),
        ];
        fn writes_guarded(line: &str) -> bool {
            let line = line.split("//").next().unwrap_or("");
            let set = |field: &str| {
                line.match_indices(field).any(|(i, _)| {
                    let rest = line[i + field.len()..].trim_start();
                    let word_ends = !line[i + field.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_');
                    word_ends && (rest.starts_with('=') && !rest.starts_with("==") && !rest.starts_with("=>") || line[..i].contains("&mut "))
                })
            };
            ADMIN_SETTINGS_KEYS.iter().any(|k| set(&format!(".{k}")))
                || line.contains("ctx.settings = ")
                || line.contains("*s = settings::Settings::default()")
                || line.contains("&mut ctx.xr.settings")
                || line.contains("ctx.xr.settings = ")
                || set("ctx.xr.settings.on")
        }
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        walk(&src, &mut files);
        let (mut bad, mut actions) = (Vec::new(), std::collections::BTreeSet::new());
        for f in files {
            let rel = f.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
            let text = std::fs::read_to_string(&f).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            let (mut func, mut view, mut arm) = (String::new(), String::new(), String::new());
            for (n, l) in lines.iter().enumerate() {
                if l.trim() == "mod tests {" {
                    break;
                }
                if let Some(rest) = l.split("fn ").nth(1).filter(|_| l.trim_start().starts_with("fn ") || l.trim_start().starts_with("pub")) {
                    func = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                    arm.clear();
                    if func == "name" {
                        view = lines.get(n + 1).and_then(|x| x.split('"').nth(1)).map(crate::catalog::slug).unwrap_or_default();
                    }
                }
                if func == "act" && l.trim_start().starts_with('"') && l.contains("=>") {
                    arm = l.split("=>").next().unwrap_or("").to_string();
                }
                if !writes_guarded(l) {
                    continue;
                }
                if func == "act" {
                    for a in arm.split('"').skip(1).step_by(2) {
                        let name = format!("view.{view}.{a}");
                        if !ADMIN_ACTIONS.contains(&name.as_str()) {
                            bad.push(format!("{rel}:{}: {name} writes a guarded setting; add it to ADMIN_ACTIONS", n + 1));
                        }
                        actions.insert(name);
                    }
                } else if !NOT_ACTIONS.contains(&(rel.as_str(), func.as_str())) {
                    bad.push(format!("{rel}:{}: `{func}` writes a guarded setting: {}", n + 1, l.trim()));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
        // The scan sees the ones there are.
        for a in ["view.serve.keyless", "view.serve.switch", "view.settings.keyless", "view.settings.server", "view.settings.reset", "view.headset.switch"] {
            assert!(actions.contains(a), "{a} not found in the sources: {actions:?}");
        }
        let caps = crate::catalog::standard();
        for a in ADMIN_ACTIONS {
            let c = caps.iter().find(|c| c.name == *a).unwrap_or_else(|| panic!("no capability {a}"));
            assert!(required(c).contains(&Scope::Admin), "{a}");
        }
    }
}
