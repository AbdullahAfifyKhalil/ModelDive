//! The user's preferences, kept on this computer.
//!
//! Everything lives in one JSON file in the app's support folder (~/Library/Application
//! Support/ModelDive/settings.json on macOS). API keys are not in that file: they go to the
//! system Keychain (or, if the user asks, a file only they can read).

use crate::lang::{mark};
use modeldive_core::Json;

/// The kind of service an assistant provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKind {
    /// POST {base}/chat/completions, as OpenAI, Ollama, LM Studio, llama.cpp, vLLM, OpenRouter…
    OpenAi,
    /// POST {base}/messages, Anthropic's API.
    Anthropic,
    /// The model open in ModelDive, run by its own engine.
    Local,
}

impl ApiKind {
    pub fn name(self) -> &'static str {
        match self {
            ApiKind::OpenAi => "openai",
            ApiKind::Anthropic => "anthropic",
            ApiKind::Local => "local",
        }
    }
    fn parse(s: &str) -> ApiKind {
        match s {
            "anthropic" => ApiKind::Anthropic,
            "local" => ApiKind::Local,
            _ => ApiKind::OpenAi,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Provider {
    pub name: String,
    pub kind: ApiKind,
    pub base_url: String,
    pub model: String,
    /// Does the service need a key? (Local servers usually don't.)
    pub needs_key: bool,
}

impl Provider {
    fn new(name: &str, kind: ApiKind, base_url: &str, model: &str, needs_key: bool) -> Provider {
        Provider { name: name.into(), kind, base_url: base_url.into(), model: model.into(), needs_key }
    }

    /// Where its key is kept.
    pub fn key_account(&self) -> String {
        format!("assistant:{}", self.name)
    }

    pub fn key(&self, settings: &Settings) -> String {
        if !self.needs_key {
            return String::new();
        }
        if self.name == HF_PROVIDER {
            // The token stored in the app only: a token found on disk is never spent on calls
            // that may cost money unless the user put it here.
            return settings.hf_token();
        }
        if settings.keys_in_keychain && override_dir().is_none() {
            modeldive_ui::keychain::get(&self.key_account()).unwrap_or_default()
        } else {
            std::fs::read_to_string(secret_file(&self.key_account())).unwrap_or_default().trim().to_string()
        }
    }

    pub fn set_key(&self, settings: &Settings, key: &str) -> bool {
        if self.name == HF_PROVIDER {
            return settings.set_hf_token(key);
        }
        if settings.keys_in_keychain && override_dir().is_none() {
            modeldive_ui::keychain::set(&self.key_account(), key)
        } else {
            write_private(&secret_file(&self.key_account()), key)
        }
    }
}

/// Services the assistant knows how to reach out of the box. Any other OpenAI-compatible endpoint
/// can be added as a custom one.
/// The Hugging Face Inference Providers preset (OpenAI-compatible router).
pub const HF_PROVIDER: &str = "Hugging Face (hosted)";

/// The router's base URL; `MODELDIVE_HF_ROUTER` points it at a local stand-in for tests.
pub fn hf_router() -> String {
    std::env::var("MODELDIVE_HF_ROUTER").ok().filter(|u| u.starts_with("http")).unwrap_or_else(|| "https://router.huggingface.co/v1".into())
}

pub fn presets() -> Vec<Provider> {
    vec![
        Provider::new("Anthropic", ApiKind::Anthropic, "https://api.anthropic.com/v1", "claude-sonnet-5-5", true),
        Provider::new("OpenAI", ApiKind::OpenAi, "https://api.openai.com/v1", "gpt-4.1", true),
        Provider::new("OpenRouter", ApiKind::OpenAi, "https://openrouter.ai/api/v1", "openai/gpt-4.1", true),
        Provider::new("Google Gemini", ApiKind::OpenAi, "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", true),
        Provider::new("Groq", ApiKind::OpenAi, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", true),
        Provider::new("Mistral", ApiKind::OpenAi, "https://api.mistral.ai/v1", "mistral-large-latest", true),
        Provider::new("DeepSeek", ApiKind::OpenAi, "https://api.deepseek.com/v1", "deepseek-chat", true),
        Provider::new("Together", ApiKind::OpenAi, "https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", true),
        Provider::new(mark("Ollama (this computer)"), ApiKind::OpenAi, "http://localhost:11434/v1", "", false),
        Provider::new(mark("LM Studio (this computer)"), ApiKind::OpenAi, "http://localhost:1234/v1", "", false),
        Provider::new(mark("llama.cpp server (this computer)"), ApiKind::OpenAi, "http://localhost:8080/v1", "", false),
        Provider::new(mark("The open model"), ApiKind::Local, "", "", false),
        Provider::new(HF_PROVIDER, ApiKind::OpenAi, &hf_router(), "Qwen/Qwen2.5-72B-Instruct", true),
    ]
}

/// True when `name` is one of the built-in provider presets (not a user-added custom endpoint).
pub fn is_preset_provider(name: &str) -> bool {
    matches!(
        name,
        "Anthropic"
            | "OpenAI"
            | "OpenRouter"
            | "Google Gemini"
            | "Groq"
            | "Mistral"
            | "DeepSeek"
            | "Together"
            | "Ollama (this computer)"
            | "LM Studio (this computer)"
            | "llama.cpp server (this computer)"
            | "The open model"
            | HF_PROVIDER
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// 0 follows the system, 1 light, 2 dark.
    pub appearance: usize,
    /// Worker threads for the engine; 0 uses every core. Takes effect on the next launch.
    pub threads: usize,
    pub temperature: f32,
    pub max_tokens: usize,
    pub live_pace: usize,
    pub live_guesses: usize,
    pub record_fps: usize,
    /// The room legend in the 3-D world.
    pub legend_shown: bool,
    /// 0 full resolution, 1 half.
    pub record_scale: usize,
    pub record_folder: String,
    pub assistant_open: bool,
    /// The assistant opened itself once, with its welcome, after the first model (first run).
    pub assistant_welcomed: bool,
    /// The interactive app tour has been shown once on first launch.
    pub tour_seen: bool,
    /// Width of the assistant panel, in points (dragged by its edge).
    pub assistant_width: usize,
    pub providers: Vec<Provider>,
    pub provider: usize,
    pub keys_in_keychain: bool,
    /// Give the assistant tools that run the open model (generation, lens, attention).
    pub assistant_tools: bool,
    /// Let the assistant read what is on screen.
    pub assistant_sees_view: bool,
    pub recent_limit: usize,
    /// Interface language code; empty means the system's.
    pub language: String,
    /// Western digits (0–9) even where the language's locale writes its own.
    pub western_digits: bool,
    /// Size cap of the Hugging Face block cache, in MB (0 keeps nothing on disk).
    pub hub_cache_mb: usize,
    /// Repositories opened from the Hub, newest first, and the starred ones.
    pub hub_recent: Vec<String>,
    pub hub_favourites: Vec<String>,
    /// Kaggle datasets / models / competitions opened lately (`kaggle://…`), newest first.
    pub kaggle_recent: Vec<String>,
    /// The local API + MCP server (with the OpenAI routes) runs while the app is open.
    pub api_enabled: bool,
    pub api_port: u16,
    /// The OpenAI-compatible routes answer without a token from this computer (off by default).
    pub api_open_model_routes: bool,
    /// Check GitHub Releases once a day for newer ModelDive desktop builds.
    pub auto_update_check: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let home = home_dir();
        let rec_dir = if cfg!(target_os = "windows") {
            home.join("Videos").join("ModelDive")
        } else {
            home.join("Movies").join("ModelDive")
        };
        Settings {
            appearance: 0,
            threads: 0,
            temperature: 0.7,
            max_tokens: 400,
            live_pace: 0,
            live_guesses: 1,
            record_fps: 30,
            legend_shown: true,
            record_scale: 1,
            record_folder: rec_dir.display().to_string(),
            assistant_open: false,
            assistant_welcomed: false,
            tour_seen: false,
            assistant_width: 400,
            providers: presets(),
            provider: 0,
            keys_in_keychain: true,
            assistant_tools: true,
            assistant_sees_view: true,
            recent_limit: 12,
            language: String::new(),
            western_digits: false,
            hub_cache_mb: 4096,
            hub_recent: Vec::new(),
            hub_favourites: Vec::new(),
            kaggle_recent: Vec::new(),
            api_enabled: false,
            api_port: 8765,
            api_open_model_routes: false,
            auto_update_check: true,
        }
    }
}

/// `MODELDIVE_SETTINGS_DIR`: keep settings, keys and caches in that folder instead (for tests:
/// the user's own settings file and Keychain are then never read or written).
fn override_dir() -> Option<std::path::PathBuf> {
    let env = std::env::var_os("MODELDIVE_SETTINGS_DIR").filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
    #[cfg(test)]
    let env = env.or_else(|| Some(test_dir()));
    env
}

/// Unit tests: one settings folder per test process, made once and never removed or switched,
/// so tests running in parallel never change process-wide environment (setenv while other
/// threads read it is a data race) nor delete each other's files. The hub cache goes beside it.
/// Tests that need a folder of their own use a subfolder of this one.
#[cfg(test)]
pub(crate) fn test_dir() -> std::path::PathBuf {
    static D: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("modeldive-unit-settings-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        modeldive_core::remote::set_root(&d.join("hub"));
        d
    })
    .clone()
}

pub(crate) fn home_dir() -> std::path::PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
        .unwrap_or_default()
}

pub fn dir() -> std::path::PathBuf {
    if let Some(d) = override_dir() {
        return d;
    }
    if cfg!(target_os = "macos") {
        home_dir().join("Library/Application Support/ModelDive")
    } else if cfg!(target_os = "windows") {
        if let Some(app_data) = std::env::var_os("APPDATA").filter(|d| !d.is_empty()) {
            std::path::PathBuf::from(app_data).join("ModelDive")
        } else {
            home_dir().join(".modeldive")
        }
    } else {
        home_dir().join(".modeldive")
    }
}

/// Where the Hugging Face token is kept (Keychain service "ModelDive").
pub const HF_ACCOUNT: &str = "huggingface";
/// Where the local API's bearer token is kept.
pub const API_ACCOUNT: &str = "api-token";
/// Where the Kaggle username and key are kept ("username:key").
pub const KAGGLE_ACCOUNT: &str = "kaggle";

fn secret_file(account: &str) -> std::path::PathBuf {
    dir().join("secrets").join(account.replace(['/', '\\', ':', ' '], "_"))
}

pub(crate) fn write_private(path: &std::path::Path, value: &str) -> bool {
    if value.is_empty() {
        return match std::fs::remove_file(path) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
        };
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let wrote = {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&tmp).and_then(|mut f| {
            f.write_all(value.as_bytes())?;
            f.sync_all()
        })
    };
    if wrote.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    if std::fs::rename(&tmp, path).is_ok() {
        return true;
    }
    #[cfg(windows)]
    {
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp, path).is_ok() {
            return true;
        }
    }
    let _ = std::fs::remove_file(&tmp);
    false
}

/// The settings file's schema version, written as `settings_version`. Files without it are
/// version 0 (before 2026-11-25). Bump it and add a step to `migrate` when a key changes meaning
/// or name; keys that are only added need no step (missing keys take their defaults).
pub const SETTINGS_VERSION: u32 = 1;

/// Brings a settings object from any older version up to `SETTINGS_VERSION`. A file from a newer
/// version is read as-is (unknown keys are ignored, known ones still apply).
pub fn migrate(j: Json) -> Json {
    let version = j.get("settings_version").and_then(Json::as_f64).unwrap_or(0.0) as u32;
    if version > SETTINGS_VERSION {
        crate::crash::log(crate::crash::Level::Info, &format!("settings.json is version {version}, newer than this build ({SETTINGS_VERSION}); unknown keys ignored"));
    }
    // 0 → 1: the version key itself was introduced; no key changed.
    j
}

impl Settings {
    pub fn load() -> Settings {
        let path = dir().join("settings.json");
        let Ok(text) = std::fs::read_to_string(&path) else { return Settings::default() };
        let Ok(j) = Json::parse(&text) else {
            // Keep the unreadable file for the user instead of overwriting it on the next save.
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let bad = dir().join(format!("settings.json.bad-{stamp}"));
            let _ = std::fs::rename(&path, &bad);
            crate::crash::log(crate::crash::Level::Warn, &format!("settings.json could not be read; kept as {} and defaults used", bad.display()));
            return Settings::default();
        };
        Self::from_json(j)
    }

    /// Parse settings from a JSON object (used by both disk load and bundle/settings import).
    /// Secret keys/tokens never live in settings JSON, so importing preserves all Keychain credentials.
    pub fn from_json(j: Json) -> Settings {
        let mut s = Settings::default();
        let j = migrate(j);
        let num = |k: &str| j.get(k).and_then(Json::as_f64);
        let get_usize = |k: &str, d: usize| num(k).map(|v| v.max(0.0) as usize).unwrap_or(d);
        let get_bool = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        s.appearance = get_usize("appearance", s.appearance).min(2);
        s.threads = get_usize("threads", s.threads);
        s.temperature = num("temperature").map(|v| v as f32).unwrap_or(s.temperature);
        s.max_tokens = get_usize("max_tokens", s.max_tokens).clamp(1, 32768);
        s.live_pace = get_usize("live_pace", s.live_pace);
        s.live_guesses = get_usize("live_guesses", s.live_guesses).min(2);
        s.record_fps = get_usize("record_fps", s.record_fps).clamp(10, 60);
        s.legend_shown = get_bool("legend_shown", s.legend_shown);
        s.record_scale = get_usize("record_scale", s.record_scale).min(1);
        if let Some(f) = j.get("record_folder").and_then(Json::as_str) {
            s.record_folder = f.to_string();
        }
        s.assistant_open = get_bool("assistant_open", s.assistant_open);
        s.assistant_welcomed = get_bool("assistant_welcomed", s.assistant_welcomed);
        s.tour_seen = get_bool("tour_seen", s.tour_seen);
        s.assistant_width = get_usize("assistant_width", s.assistant_width).clamp(320, 760);
        s.keys_in_keychain = get_bool("keys_in_keychain", s.keys_in_keychain);
        s.assistant_tools = get_bool("assistant_tools", s.assistant_tools);
        s.assistant_sees_view = get_bool("assistant_sees_view", s.assistant_sees_view);
        s.recent_limit = get_usize("recent_limit", s.recent_limit).clamp(1, 50);
        s.language = j.get("language").and_then(Json::as_str).unwrap_or("").to_string();
        s.western_digits = get_bool("western_digits", s.western_digits);
        s.hub_cache_mb = get_usize("hub_cache_mb", s.hub_cache_mb).min(1 << 20);
        s.api_enabled = get_bool("api_enabled", s.api_enabled);
        s.api_port = get_usize("api_port", s.api_port as usize).clamp(1024, 65535) as u16;
        s.api_open_model_routes = get_bool("api_open_model_routes", s.api_open_model_routes);
        s.auto_update_check = get_bool("auto_update_check", s.auto_update_check);
        let hub_list = |k: &str| j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(|r| modeldive_core::remote::hub::parse(r).is_some()).map(str::to_string).take(40).collect::<Vec<_>>();
        s.hub_recent = hub_list("hub_recent");
        s.hub_favourites = hub_list("hub_favourites");
        s.kaggle_recent = j.get("kaggle_recent").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(|r| modeldive_core::remote::kaggle::parse(r).is_some()).map(str::to_string).take(40).collect();
        if let Some(list) = j.get("providers").and_then(Json::as_array) {
            let saved: Vec<Provider> = list
                .iter()
                .filter_map(|p| {
                    Some(Provider {
                        name: p.get("name")?.as_str()?.to_string(),
                        kind: ApiKind::parse(p.get("kind").and_then(Json::as_str).unwrap_or("openai")),
                        base_url: p.get("base_url").and_then(Json::as_str).unwrap_or("").to_string(),
                        model: p.get("model").and_then(Json::as_str).unwrap_or("").to_string(),
                        needs_key: p.get("needs_key").and_then(Json::as_bool).unwrap_or(true),
                    })
                })
                .collect();
            if !saved.is_empty() {
                s.providers = saved;
                // New presets from later versions join the list.
                for p in presets() {
                    if !s.providers.iter().any(|q| q.name == p.name) {
                        s.providers.push(p);
                    }
                }
            }
        }
        s.provider = get_usize("provider", 0).min(s.providers.len().saturating_sub(1));
        s
    }

    pub fn to_json(&self) -> Json {
        let mut j = Json::object();
        j.insert("settings_version", SETTINGS_VERSION as i64);
        j.insert("appearance", self.appearance as i64);
        j.insert("threads", self.threads as i64);
        j.insert("temperature", self.temperature as f64);
        j.insert("max_tokens", self.max_tokens as i64);
        j.insert("live_pace", self.live_pace as i64);
        j.insert("live_guesses", self.live_guesses as i64);
        j.insert("record_fps", self.record_fps as i64);
        j.insert("legend_shown", self.legend_shown);
        j.insert("record_scale", self.record_scale as i64);
        j.insert("record_folder", self.record_folder.clone());
        j.insert("assistant_open", self.assistant_open);
        j.insert("assistant_welcomed", self.assistant_welcomed);
        j.insert("tour_seen", self.tour_seen);
        j.insert("assistant_width", self.assistant_width as i64);
        j.insert("keys_in_keychain", self.keys_in_keychain);
        j.insert("assistant_tools", self.assistant_tools);
        j.insert("assistant_sees_view", self.assistant_sees_view);
        j.insert("recent_limit", self.recent_limit as i64);
        j.insert("language", self.language.clone());
        j.insert("western_digits", self.western_digits);
        j.insert("provider", self.provider as i64);
        j.insert("hub_cache_mb", self.hub_cache_mb as i64);
        j.insert("api_enabled", self.api_enabled);
        j.insert("api_port", self.api_port as i64);
        j.insert("api_open_model_routes", self.api_open_model_routes);
        j.insert("auto_update_check", self.auto_update_check);
        j.insert("hub_recent", self.hub_recent.clone());
        j.insert("hub_favourites", self.hub_favourites.clone());
        j.insert("kaggle_recent", self.kaggle_recent.clone());
        let providers: Vec<Json> = self
            .providers
            .iter()
            .map(|p| {
                let mut o = Json::object();
                o.insert("name", p.name.clone());
                o.insert("kind", p.kind.name());
                o.insert("base_url", p.base_url.clone());
                o.insert("model", p.model.clone());
                o.insert("needs_key", p.needs_key);
                o
            })
            .collect();
        j.insert("providers", Json::Array(providers));
        j
    }

    pub fn save(&self) {
        let d = dir();
        let _ = std::fs::create_dir_all(&d);
        let tmp = d.join(format!("settings.json.tmp.{}", std::process::id()));
        // Write a temporary file, flush it to disk, then rename over the old one: a crash or
        // power cut leaves either the old or the new settings, never half a file.
        let written = std::fs::File::create(&tmp).and_then(|mut f| {
            use std::io::Write;
            f.write_all(self.to_json().to_pretty().as_bytes())?;
            f.sync_all()
        });
        let dst = d.join("settings.json");
        match written {
            Ok(()) => {
                if let Err(e) = std::fs::rename(&tmp, &dst) {
                    #[cfg(windows)]
                    let retry = {
                        let _ = e;
                        let _ = std::fs::remove_file(&dst);
                        std::fs::rename(&tmp, &dst)
                    };
                    #[cfg(not(windows))]
                    let retry: std::io::Result<()> = Err(e);
                    if let Err(e) = retry {
                        let _ = std::fs::remove_file(&tmp);
                        crate::crash::log(crate::crash::Level::Warn, &format!("could not save settings: {e}"));
                    }
                }
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                crate::crash::log(crate::crash::Level::Warn, &format!("could not save settings: {e}"));
            }
        }
    }

    pub fn provider(&self) -> &Provider {
        &self.providers[self.provider.min(self.providers.len().saturating_sub(1))]
    }

    /// The Hugging Face token stored by the app (Keychain, or a 0600 file). Never the one in
    /// `HF_TOKEN` or huggingface_hub's file: those are read by the core, read-only.
    pub fn hf_token(&self) -> String {
        if self.keys_in_keychain && override_dir().is_none() {
            modeldive_ui::keychain::get(HF_ACCOUNT).unwrap_or_default()
        } else {
            std::fs::read_to_string(secret_file(HF_ACCOUNT)).unwrap_or_default().trim().to_string()
        }
    }

    pub fn set_hf_token(&self, token: &str) -> bool {
        let ok = if self.keys_in_keychain && override_dir().is_none() { modeldive_ui::keychain::set(HF_ACCOUNT, token) } else { write_private(&secret_file(HF_ACCOUNT), token) };
        modeldive_core::remote::set_token(Some(token.to_string()));
        ok
    }

    /// The local API's bearer token: made on first use (random), kept like the other keys
    /// (Keychain, or a 0600 file under `MODELDIVE_SETTINGS_DIR`).
    pub fn api_token(&self) -> String {
        let stored = if self.keys_in_keychain && override_dir().is_none() { modeldive_ui::keychain::get(API_ACCOUNT).unwrap_or_default() } else { std::fs::read_to_string(secret_file(API_ACCOUNT)).unwrap_or_default().trim().to_string() };
        if stored.len() >= 32 {
            return stored;
        }
        self.new_api_token()
    }

    /// Replace the API token with a new one (clients must be given the new one).
    pub fn new_api_token(&self) -> String {
        let token = format!("md_{}", crate::catalog::util::random_hex(24));
        if self.keys_in_keychain && override_dir().is_none() {
            modeldive_ui::keychain::set(API_ACCOUNT, &token);
        } else {
            write_private(&secret_file(API_ACCOUNT), &token);
        }
        token
    }

    /// The Kaggle credentials stored by the app (Keychain, or a 0600 file). Never the ones in
    /// `KAGGLE_USERNAME`/`KAGGLE_KEY` or `kaggle.json`: the core reads those, read only.
    pub fn kaggle_credentials(&self) -> Option<modeldive_core::remote::kaggle::Credentials> {
        let v = if self.keys_in_keychain && override_dir().is_none() { modeldive_ui::keychain::get(KAGGLE_ACCOUNT).unwrap_or_default() } else { std::fs::read_to_string(secret_file(KAGGLE_ACCOUNT)).unwrap_or_default().trim().to_string() };
        let (u, k) = v.split_once(':')?;
        modeldive_core::remote::kaggle::Credentials::new(u, k)
    }

    /// Store (or, with an empty username, forget) the Kaggle credentials. False if they could
    /// not be saved or do not look like a username and key.
    pub fn set_kaggle_credentials(&self, username: &str, key: &str) -> bool {
        let c = modeldive_core::remote::kaggle::Credentials::new(username, key);
        if c.is_none() && !username.trim().is_empty() {
            return false;
        }
        let value = c.as_ref().map(|c| format!("{}:{}", c.username, c.key)).unwrap_or_default();
        let ok = if self.keys_in_keychain && override_dir().is_none() { modeldive_ui::keychain::set(KAGGLE_ACCOUNT, &value) } else { write_private(&secret_file(KAGGLE_ACCOUNT), &value) || value.is_empty() };
        modeldive_core::remote::kaggle::set_app_credentials(c);
        ok
    }

    /// Put a Kaggle item at the top of the recent list.
    pub fn kaggle_opened(&mut self, uri: &str) {
        self.kaggle_recent.retain(|r| r != uri);
        self.kaggle_recent.insert(0, uri.to_string());
        self.kaggle_recent.truncate(20);
    }

    /// Point the remote source at the app's folder, cache cap and token.
    pub fn apply_hub(&self) {
        modeldive_core::remote::set_root(&dir().join("hub"));
        modeldive_core::remote::cache().set_cap(self.hub_cache_mb as u64 * (1 << 20));
        let t = self.hf_token();
        modeldive_core::remote::set_token((!t.is_empty()).then_some(t));
        modeldive_core::remote::kaggle::set_app_credentials(self.kaggle_credentials());
    }

    /// Put a repository at the top of the recent list.
    pub fn hub_opened(&mut self, repo: &str) {
        self.hub_recent.retain(|r| r != repo);
        self.hub_recent.insert(0, repo.to_string());
        self.hub_recent.truncate(20);
    }

    /// Apply what has to be known before the engine starts.
    pub fn apply_at_launch(&self) {
        if self.threads > 0 && std::env::var_os("MODELDIVE_THREADS").is_none() {
            std::env::set_var("MODELDIVE_THREADS", self.threads.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_json() {
        let mut s = Settings { appearance: 2, threads: 6, temperature: 0.3, ..Settings::default() };
        s.providers[1].model = "some-model".into();
        s.provider = 1;
        let text = s.to_json().to_pretty();
        let j = Json::parse(&text).unwrap();
        assert_eq!(j.get("threads").and_then(Json::as_f64), Some(6.0));
        assert_eq!(j.at(&["providers"]).and_then(Json::as_array).map(|a| a.len()), Some(s.providers.len()));
    }

    #[test]
    fn carries_a_version_and_migrates_old_files() {
        let j = Settings::default().to_json();
        assert_eq!(j.get("settings_version").and_then(Json::as_f64), Some(SETTINGS_VERSION as f64));
        let old = Json::parse("{\"threads\": 3}").unwrap();
        assert_eq!(migrate(old).get("threads").and_then(Json::as_f64), Some(3.0));
    }
}
