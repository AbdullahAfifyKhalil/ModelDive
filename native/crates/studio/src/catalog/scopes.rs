//! Scopes: what a client token may do, and which scopes each capability needs (from its
//! catalog flags, so a new capability is covered the moment it is declared).
//!
//! - read: inspect, context, snapshots (read-only capabilities)
//! - run: model runs and jobs (view actions, runners, job control)
//! - modify: the Workspace, settings, views/history, opening and closing models
//! - files: anything that writes a file at a caller's path (export, save, convert)
//! - network: anything that reaches the internet (the Hub, hosted inference)
//! - admin: client-token management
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

const MODIFY_PREFIXES: [&str; 6] = ["model.", "workspace.", "settings.", "views.", "history.", "results."];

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
    v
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
}
