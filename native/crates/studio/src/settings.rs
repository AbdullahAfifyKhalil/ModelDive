//! The user's preferences, kept on this computer.
//!
//! Everything lives in one JSON file in the app's support folder (~/Library/Application
//! Support/ModelDive/settings.json on macOS). API keys are not in that file: they go to the
//! system Keychain (or, if the user asks, a file only they can read).

use crate::lang::{mark};
use modeldive_core::Json;

/// The user's self-reported familiarity with ML & AI (used by onboarding and beginner guides).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Experience {
    #[default]
    Beginner,
    Learner,
    Builder,
    Researcher,
}

impl Experience {
    pub const ALL: [Experience; 4] = [
        Experience::Beginner,
        Experience::Learner,
        Experience::Builder,
        Experience::Researcher,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Experience::Beginner => "beginner",
            Experience::Learner => "learner",
            Experience::Builder => "builder",
            Experience::Researcher => "researcher",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "learner" | "student" => Experience::Learner,
            "builder" | "developer" => Experience::Builder,
            "researcher" | "expert" => Experience::Researcher,
            _ => Experience::Beginner,
        }
    }

    pub fn index(self) -> usize {
        match self {
            Experience::Beginner => 0,
            Experience::Learner => 1,
            Experience::Builder => 2,
            Experience::Researcher => 3,
        }
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL.get(i).copied().unwrap_or(Experience::Beginner)
    }

    pub fn label(self) -> &'static str {
        match self {
            Experience::Beginner => mark("Just starting out"),
            Experience::Learner => mark("Learning & studying"),
            Experience::Builder => mark("Building with AI"),
            Experience::Researcher => mark("Research & deep dives"),
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Experience::Beginner => mark("Beginner"),
            Experience::Learner => mark("Student"),
            Experience::Builder => mark("Builder"),
            Experience::Researcher => mark("Researcher"),
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Experience::Beginner => mark("New to ML & AI — plain-English guides, calm layout, no jargon"),
            Experience::Learner => mark("Taking a course or self-studying — interactive visuals & intuition"),
            Experience::Builder => mark("Running, testing and fine-tuning models for real apps"),
            Experience::Researcher => mark("Mechanistic interpretability, tensors, circuits & full controls"),
        }
    }

    /// Default Math view explanation level (0 = Beginner, 1 = Intermediate, 2 = Expert).
    pub fn math_level(self) -> usize {
        match self {
            Experience::Beginner => 0,
            Experience::Learner => 1,
            Experience::Builder | Experience::Researcher => 2,
        }
    }

    /// Default "Explain this screen" audience (0 = Newcomer, 1 = Student, 2 = Expert).
    pub fn explain_audience(self) -> usize {
        match self {
            Experience::Beginner => 0,
            Experience::Learner => 1,
            Experience::Builder | Experience::Researcher => 2,
        }
    }
}

/// What the user mainly wants to do in ModelDive (tunes Home, Simple sidebar, and starter launches).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UserGoal {
    #[default]
    LearnAi,
    RunChat,
    InspectDebug,
    BuildTrain,
    BioScience,
}

impl UserGoal {
    pub const ALL: [UserGoal; 5] = [
        UserGoal::LearnAi,
        UserGoal::RunChat,
        UserGoal::InspectDebug,
        UserGoal::BuildTrain,
        UserGoal::BioScience,
    ];

    pub fn code(self) -> &'static str {
        match self {
            UserGoal::LearnAi => "learn_ai",
            UserGoal::RunChat => "run_chat",
            UserGoal::InspectDebug => "inspect_debug",
            UserGoal::BuildTrain => "build_train",
            UserGoal::BioScience => "bio_science",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "run_chat" => UserGoal::RunChat,
            "inspect_debug" => UserGoal::InspectDebug,
            "build_train" => UserGoal::BuildTrain,
            "bio_science" => UserGoal::BioScience,
            _ => UserGoal::LearnAi,
        }
    }

    pub fn index(self) -> usize {
        match self {
            UserGoal::LearnAi => 0,
            UserGoal::RunChat => 1,
            UserGoal::InspectDebug => 2,
            UserGoal::BuildTrain => 3,
            UserGoal::BioScience => 4,
        }
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL.get(i).copied().unwrap_or(UserGoal::LearnAi)
    }

    pub fn label(self) -> &'static str {
        match self {
            UserGoal::LearnAi => mark("Learn how ML & AI work"),
            UserGoal::RunChat => mark("Run & chat with local models"),
            UserGoal::InspectDebug => mark("Look inside & debug models"),
            UserGoal::BuildTrain => mark("Shrink, fine-tune & build"),
            UserGoal::BioScience => mark("Bioinformatics & science"),
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            UserGoal::LearnAi => mark("Learn ML & AI"),
            UserGoal::RunChat => mark("Run & Chat"),
            UserGoal::InspectDebug => mark("Inspect & Debug"),
            UserGoal::BuildTrain => mark("Build & Train"),
            UserGoal::BioScience => mark("Bio & Science"),
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            UserGoal::LearnAi => mark("Guided interactive lessons, visual glossary, live AI brain & ML algorithms"),
            UserGoal::RunChat => mark("Open local or Hugging Face models and chat privately on your device"),
            UserGoal::InspectDebug => mark("Explore architecture maps, attention, logit lens & layer diagnostics"),
            UserGoal::BuildTrain => mark("Check hardware fit, quantise to smaller sizes, train & fine-tune"),
            UserGoal::BioScience => mark("Explore AlphaFold 3-D proteins, genomics, datasets & single-cell models"),
        }
    }

    /// Best first view to land in right after onboarding finishes.
    pub fn start_view(self) -> &'static str {
        match self {
            UserGoal::LearnAi => "Start here",
            UserGoal::RunChat => "Chat",
            UserGoal::InspectDebug => "Architecture map",
            UserGoal::BuildTrain => "Hardware",
            UserGoal::BioScience => "Bioinformatics",
        }
    }

    /// Whether opening the built-in instant demo model helps this goal start immediately.
    pub fn wants_demo_model(self) -> bool {
        !matches!(self, UserGoal::BioScience)
    }
}

/// Toggleable workspace toolkits users can mix and match during customisation onboarding
/// (and anytime in Settings) to tailor ModelDive's Simple sidebar and Home screen to their needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceModule {
    /// Interactive Tutorial, Visual Glossary, Explain Screen, Guided Labs, Algorithms, Model Zoo.
    Learn,
    /// Chat, Live Galaxy, System & Hardware, Benchmarks, Loaded Models, API & MCP Server.
    Run,
    /// Overview, Architecture Map, Tokenizer, Attention, Logit Lens, 3-D World, Embeddings, Math.
    Inspect,
    /// Quantise & Convert, Fine-Tune & Train, Architecture Designer, Node Pipeline, Data Prep.
    Build,
    /// Bioinformatics (AlphaFold 3-D Proteins, Genomics), Datasets, Datasets 3-D, Recordings.
    Bio,
}

impl WorkspaceModule {
    pub const ALL: [WorkspaceModule; 5] = [
        WorkspaceModule::Learn,
        WorkspaceModule::Run,
        WorkspaceModule::Inspect,
        WorkspaceModule::Build,
        WorkspaceModule::Bio,
    ];

    pub fn code(self) -> &'static str {
        match self {
            WorkspaceModule::Learn => "learn",
            WorkspaceModule::Run => "run",
            WorkspaceModule::Inspect => "inspect",
            WorkspaceModule::Build => "build",
            WorkspaceModule::Bio => "bio",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "learn" => Some(WorkspaceModule::Learn),
            "run" => Some(WorkspaceModule::Run),
            "inspect" => Some(WorkspaceModule::Inspect),
            "build" => Some(WorkspaceModule::Build),
            "bio" => Some(WorkspaceModule::Bio),
            _ => None,
        }
    }

    pub fn bit(self) -> u8 {
        match self {
            WorkspaceModule::Learn => 1 << 0,
            WorkspaceModule::Run => 1 << 1,
            WorkspaceModule::Inspect => 1 << 2,
            WorkspaceModule::Build => 1 << 3,
            WorkspaceModule::Bio => 1 << 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WorkspaceModule::Learn => mark("Learn & Interactive Labs"),
            WorkspaceModule::Run => mark("Run, Chat & Hardware"),
            WorkspaceModule::Inspect => mark("Inspect & Interpret"),
            WorkspaceModule::Build => mark("Build, Quantise & Train"),
            WorkspaceModule::Bio => mark("Bioinformatics & Science"),
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            WorkspaceModule::Learn => mark("Learn"),
            WorkspaceModule::Run => mark("Run & Chat"),
            WorkspaceModule::Inspect => mark("Inspect"),
            WorkspaceModule::Build => mark("Build & Train"),
            WorkspaceModule::Bio => mark("Bio & Science"),
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            WorkspaceModule::Learn => mark("Interactive Tutorial, Glossary, Explain Screen, Guided Labs & 1,041 Algorithms"),
            WorkspaceModule::Run => mark("Chat, Live Galaxy, System & Hardware, Benchmarks & local API Server"),
            WorkspaceModule::Inspect => mark("Overview, Architecture Map, Tokenizer, Attention, Logit Lens & 3-D World"),
            WorkspaceModule::Build => mark("Quantise & Convert, Fine-Tune & Train, Architecture Designer & Data Prep"),
            WorkspaceModule::Bio => mark("AlphaFold 3-D Proteins, Genomics, Datasets, Datasets 3-D & Recordings"),
        }
    }

    /// Recommended workspace modules pre-selected for a primary goal preset.
    pub fn defaults_for(goal: UserGoal) -> Vec<WorkspaceModule> {
        match goal {
            UserGoal::LearnAi => vec![WorkspaceModule::Learn, WorkspaceModule::Run, WorkspaceModule::Inspect],
            UserGoal::RunChat => vec![WorkspaceModule::Run, WorkspaceModule::Inspect],
            UserGoal::InspectDebug => vec![WorkspaceModule::Inspect, WorkspaceModule::Run],
            UserGoal::BuildTrain => vec![WorkspaceModule::Build, WorkspaceModule::Run, WorkspaceModule::Inspect],
            UserGoal::BioScience => vec![WorkspaceModule::Bio, WorkspaceModule::Learn],
        }
    }

    /// Whether a canonical view name belongs to this workspace module in Simple mode.
    pub fn contains_view(self, name: &str) -> bool {
        match self {
            WorkspaceModule::Learn => matches!(
                name,
                "Start here" | "Code lab" | "Tutorial" | "Explain this screen" | "Guided investigations" | "Algorithms" | "Model zoo"
            ),
            WorkspaceModule::Run => matches!(
                name,
                "Chat" | "Live" | "Hardware" | "Benchmark" | "Models" | "Serve"
            ),
            WorkspaceModule::Inspect => matches!(
                name,
                "Overview"
                    | "Architecture map"
                    | "Math"
                    | "Tokenizer"
                    | "Embeddings"
                    | "Attention"
                    | "Logit lens"
                    | "3-D world"
                    | "Attribution"
                    | "What it relies on"
                    | "Heads"
                    | "Model MRI"
                    | "Health"
            ),
            WorkspaceModule::Build => matches!(
                name,
                "Convert" | "Design" | "Train" | "Data prep" | "Canvas" | "Training runs"
            ),
            WorkspaceModule::Bio => matches!(
                name,
                "Bioinformatics" | "Datasets" | "Datasets 3-D" | "Data prep" | "Recordings"
            ),
        }
    }
}

/// Allowed landing screens offered in the customisation onboarding (`""` = follow goal default).
pub const START_VIEWS: [&str; 8] = [
    "Home",
    "Start here",
    "Tutorial",
    "Chat",
    "Live",
    "Architecture map",
    "Hardware",
    "Bioinformatics",
];

/// Full payload applied when a user finishes the 4-step customisation onboarding.
#[derive(Debug, Clone)]
pub struct Customization {
    pub experience: Experience,
    pub goal: UserGoal,
    pub workspace_modules: Vec<WorkspaceModule>,
    pub appearance: usize,
    pub language: String,
    pub advanced_controls: bool,
    pub learning_hints: bool,
    pub live_pace: usize,
    pub assistant_open: bool,
    pub start_view: String,
}

/// The kind of service an assistant provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKind {
    /// POST {base}/chat/completions, as OpenAI, Ollama, LM Studio, llama.cpp, vLLM, OpenRouter…
    OpenAi,
    /// POST {base}/messages, Anthropic's API.
    Anthropic,
    /// The model open in ModelDive, run by its own engine.
    Local,
    /// An AI command-line tool on this computer (`assistant::cli`); `base_url` holds the tool's
    /// id, or the user's own command.
    Cli,
}

impl ApiKind {
    pub fn name(self) -> &'static str {
        match self {
            ApiKind::OpenAi => "openai",
            ApiKind::Anthropic => "anthropic",
            ApiKind::Local => "local",
            ApiKind::Cli => "cli",
        }
    }
    fn parse(s: &str) -> ApiKind {
        match s {
            "anthropic" => ApiKind::Anthropic,
            "local" => ApiKind::Local,
            "cli" => ApiKind::Cli,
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

/// Normalized `scheme://host[:port]` origin for binding secrets to an endpoint.
fn normalized_origin(url: &str) -> String {
    let trimmed = url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return String::new();
    };
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return String::new();
    }
    let auth = rest.split(['/', '?', '#', '\\']).next().unwrap_or("");
    if auth.contains('@') || auth.is_empty() {
        return String::new();
    }
    format!("{scheme}://{}", auth.to_ascii_lowercase())
}

/// Canonical base URL for built-in cloud presets whose API keys must never be sent to another host.
pub fn canonical_preset_url(name: &str) -> Option<String> {
    match name {
        "Anthropic" => Some("https://api.anthropic.com/v1".into()),
        "OpenAI" => Some("https://api.openai.com/v1".into()),
        "OpenRouter" => Some("https://openrouter.ai/api/v1".into()),
        "Google Gemini" => Some("https://generativelanguage.googleapis.com/v1beta/openai".into()),
        "Groq" => Some("https://api.groq.com/openai/v1".into()),
        "Mistral" => Some("https://api.mistral.ai/v1".into()),
        "DeepSeek" => Some("https://api.deepseek.com/v1".into()),
        "Together" => Some("https://api.together.xyz/v1".into()),
        HF_PROVIDER => Some(hf_router()),
        _ => None,
    }
}

fn read_secret(settings: &Settings, account: &str) -> String {
    if settings.keys_in_keychain && override_dir().is_none() {
        modeldive_ui::keychain::get(account).unwrap_or_default()
    } else {
        std::fs::read_to_string(secret_file(account)).unwrap_or_default().trim().to_string()
    }
}

fn write_secret(settings: &Settings, account: &str, key: &str) -> bool {
    if settings.keys_in_keychain && override_dir().is_none() {
        modeldive_ui::keychain::set(account, key)
    } else {
        write_private(&secret_file(account), key)
    }
}

impl Provider {
    fn new(name: &str, kind: ApiKind, base_url: &str, model: &str, needs_key: bool) -> Provider {
        Provider { name: name.into(), kind, base_url: base_url.into(), model: model.into(), needs_key }
    }

    /// Where its key is kept when no `Settings` ID map is consulted.
    /// Built-in presets use their canonical preset name; custom providers bind to name + origin.
    pub fn key_account(&self) -> String {
        if is_preset_provider(&self.name) {
            format!("assistant:{}", self.name)
        } else {
            let origin = normalized_origin(&self.base_url);
            if origin.is_empty() {
                format!("assistant:{}", self.name)
            } else {
                format!("assistant:{}@{}", self.name, origin)
            }
        }
    }

    /// Resolve the stable secret account for this provider inside `settings`.
    /// Returns `None` if a built-in cloud preset's URL has been tampered away from its official origin.
    fn resolved_key_account(&self, settings: &Settings) -> Option<String> {
        if let Some(canon) = canonical_preset_url(&self.name) {
            let cur = normalized_origin(&self.base_url);
            let want = normalized_origin(&canon);
            let allow_loopback_test = override_dir().is_some()
                && (cur.starts_with("http://127.0.0.1:") || cur.starts_with("http://localhost:"));
            if cur != want && !allow_loopback_test {
                return None;
            }
            return Some(format!("assistant:{}", self.name));
        }
        if is_preset_provider(&self.name) {
            return Some(format!("assistant:{}", self.name));
        }
        // Custom provider: prefer its stable UUID key ID (survives display-name renames).
        if let Some(idx) = settings.index_of_provider(self) {
            if let Some(id) = settings.provider_key_ids.get(idx).filter(|s| !s.is_empty()) {
                return Some(format!("assistant:id:{id}"));
            }
        }
        Some(self.key_account())
    }

    pub fn key(&self, settings: &Settings) -> String {
        if !self.needs_key {
            return String::new();
        }
        if self.name == HF_PROVIDER {
            if self.resolved_key_account(settings).is_none() {
                return String::new();
            }
            // The token stored in the app only: a token found on disk is never spent on calls
            // that may cost money unless the user put it here.
            return settings.hf_token();
        }
        let Some(acct) = self.resolved_key_account(settings) else {
            return String::new();
        };
        let v = read_secret(settings, &acct);
        if !v.is_empty() || is_preset_provider(&self.name) {
            return v;
        }
        // One-way legacy fallback for custom providers created before stable key IDs existed,
        // only when the provider's origin is non-empty and its legacy name-keyed secret exists.
        let legacy = format!("assistant:{}", self.name);
        if legacy != acct {
            read_secret(settings, &legacy)
        } else {
            String::new()
        }
    }

    pub fn set_key(&self, settings: &Settings, key: &str) -> bool {
        if self.name == HF_PROVIDER {
            if self.resolved_key_account(settings).is_none() {
                return false;
            }
            return settings.set_hf_token(key);
        }
        let Some(acct) = self.resolved_key_account(settings) else {
            return false;
        };
        let ok = write_secret(settings, &acct, key);
        if key.is_empty() && !is_preset_provider(&self.name) {
            let legacy = format!("assistant:{}", self.name);
            if legacy != acct {
                let _ = write_secret(settings, &legacy, "");
            }
        }
        ok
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
    let mut list = vec![
        Provider::new("Anthropic", ApiKind::Anthropic, "https://api.anthropic.com/v1", "claude-sonnet-5-6", true),
        Provider::new("OpenAI", ApiKind::OpenAi, "https://api.openai.com/v1", "gpt-6.1-terra", true),
        Provider::new("OpenRouter", ApiKind::OpenAi, "https://openrouter.ai/api/v1", "openai/gpt-6.1-terra", true),
        Provider::new("Google Gemini", ApiKind::OpenAi, "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash", true),
        Provider::new("Groq", ApiKind::OpenAi, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", true),
        Provider::new("Mistral", ApiKind::OpenAi, "https://api.mistral.ai/v1", "mistral-large-latest", true),
        Provider::new("DeepSeek", ApiKind::OpenAi, "https://api.deepseek.com/v1", "deepseek-chat", true),
        Provider::new("Together", ApiKind::OpenAi, "https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", true),
        Provider::new(mark("Ollama (this computer)"), ApiKind::OpenAi, "http://localhost:11434/v1", "", false),
        Provider::new(mark("LM Studio (this computer)"), ApiKind::OpenAi, "http://localhost:1234/v1", "", false),
        Provider::new(mark("llama.cpp server (this computer)"), ApiKind::OpenAi, "http://localhost:8080/v1", "", false),
        Provider::new(mark("The open model"), ApiKind::Local, "", "", false),
        Provider::new(HF_PROVIDER, ApiKind::OpenAi, &hf_router(), "Qwen/Qwen2.5-72B-Instruct", true),
    ];
    list.extend(crate::assistant::cli::presets());
    list
}

/// What replaced a model an earlier version chose by itself and its provider has since switched
/// off (or announced it will). Other models are the user's choice and stay.
fn retired_default(provider: &str, model: &str) -> Option<&'static str> {
    match (provider, model) {
        ("OpenAI", "gpt-4.1") => Some("gpt-6.1-terra"),
        ("OpenRouter", "openai/gpt-4.1") => Some("openai/gpt-6.1-terra"),
        ("Google Gemini", "gemini-2.5-flash") => Some("gemini-3.8-flash"),
        _ => None,
    }
}

#[cfg(test)]
mod retired_tests {
    use super::*;

    #[test]
    fn switched_off_defaults_move_on() {
        for p in presets() {
            assert_eq!(retired_default(&p.name, &p.model), None, "{} starts on a retired model", p.name);
        }
        let old = Json::parse(r#"{"providers":[{"name":"OpenAI","kind":"openai","model":"gpt-4.1"},{"name":"Google Gemini","kind":"openai","model":"my-own"}]}"#).unwrap();
        let s = Settings::from_json(old);
        let model = |n: &str| s.providers.iter().find(|p| p.name == n).unwrap().model.clone();
        assert_eq!(model("OpenAI"), "gpt-6.1-terra");
        assert_eq!(model("Google Gemini"), "my-own");
    }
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
    ) || crate::assistant::cli::is_preset(name)
}

/// The service a pasted key belongs to, where its beginning says so. Plain `sk-…` keys come from
/// several services, so they are left to the user.
pub fn provider_for_key(key: &str) -> Option<&'static str> {
    let k = key.trim();
    [
        ("sk-ant-", "Anthropic"),
        ("sk-or-", "OpenRouter"),
        ("sk-proj-", "OpenAI"),
        ("sk-svcacct-", "OpenAI"),
        ("AIza", "Google Gemini"),
        ("gsk_", "Groq"),
        ("hf_", HF_PROVIDER),
    ]
    .iter()
    .find(|(prefix, _)| k.starts_with(prefix))
    .map(|x| x.1)
}

/// The start screen for someone who knows nothing about AI yet: the beginner course when this
/// build has it, else the Tutorial.
pub fn beginner_start() -> &'static str {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *HAS.get_or_init(|| crate::views::all().iter().any(|v| v.name() == START_HERE)) {
        START_HERE
    } else {
        "Tutorial"
    }
}

/// The beginner course's view.
pub const START_HERE: &str = "Start here";

/// Is this a screen the app may start on?
fn start_view_ok(v: &str) -> bool {
    START_VIEWS.contains(&v) || (v == START_HERE && beginner_start() == START_HERE)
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
    /// Live, Algorithms, Datasets and Biology open on their Equations style.
    pub equations: bool,
    /// 0 full resolution, 1 half.
    pub record_scale: usize,
    pub record_folder: String,
    pub assistant_open: bool,
    /// The panel, open by default since 0.4.14, was also opened once for people who had it closed
    /// by the old default. Closing it after that is remembered.
    pub assistant_offered: bool,
    /// The assistant opened itself once, with its welcome, after the first model (first run).
    pub assistant_welcomed: bool,
    /// The interactive app tour has been shown once on first launch.
    pub tour_seen: bool,
    /// The introduction film was seen or skipped, so it does not play by itself again.
    pub film_seen: bool,
    /// Show what to do on a page the first time it is opened (`shell::guide`).
    pub page_guides: bool,
    /// The pages that have already shown it.
    pub guides_seen: Vec<String>,
    /// Width of the assistant panel, in points (dragged by its edge).
    pub assistant_width: usize,
    pub providers: Vec<Provider>,
    /// Stable secret-storage IDs parallel to `providers` (empty for built-in presets, UUID-like hex
    /// for custom providers so renaming a custom provider never orphans its stored key).
    pub provider_key_ids: Vec<String>,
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
    /// Monitor GitHub Releases on launch and in the background for newer ModelDive desktop builds.
    pub auto_update_check: bool,
    /// Optional release version the user explicitly chose to skip (auto-resets when a newer release ships).
    pub skipped_update_version: String,
    /// Default progressive-disclosure level for the whole app: `false` = Simple (default), `true` = Advanced.
    pub advanced_controls: bool,
    /// User's ML & AI experience level from onboarding (tunes guidance depth and defaults).
    pub experience: Experience,
    /// User's primary goal from onboarding (tunes Home, Simple sidebar, and workflows).
    pub goal: UserGoal,
    /// Whether the personalised onboarding pipeline has been completed or skipped.
    pub onboarding_done: bool,
    /// Show calm, plain-English "What you're seeing" learning guides inside views.
    pub learning_hints: bool,
    /// Show floating hover tooltips, `ⓘ` help cards, and underlined glossary hover cards across the app.
    pub hover_explanations: bool,
    /// Completed beginner Learning Path milestone IDs (e.g. `"meet_model"`, `"tokens"`).
    pub completed_lessons: Vec<String>,
    /// Where the beginner's course was left (`lesson:step`), and whether it speaks.
    pub course_at: String,
    /// What the practice page remembers: `exercise:right in a row:day it comes back`.
    pub practice: Vec<String>,
    /// The guided projects: `project:step reached:when it began (ms)`, and the one that is on.
    pub projects: Vec<String>,
    pub project_on: String,
    pub course_voice: bool,
    /// User-selected workspace toolkits shown in Simple mode & Welcome (empty = all 5 modules).
    pub workspace_modules: Vec<WorkspaceModule>,
    /// Preferred landing view right after customisation (`""` = goal default, `"Home"` = Welcome).
    pub start_view: String,
    /// User-favorited / pinned sidebar view names (shown in a Pinned section at the top of the sidebar).
    pub favorites: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        let home = home_dir();
        let rec_dir = if cfg!(target_os = "windows") {
            home.join("Videos").join("ModelDive")
        } else {
            home.join("Movies").join("ModelDive")
        };
        let providers = presets();
        let provider_key_ids = vec![String::new(); providers.len()];
        Settings {
            appearance: 0,
            threads: 0,
            temperature: 0.7,
            max_tokens: 400,
            live_pace: 0,
            live_guesses: 1,
            record_fps: 30,
            legend_shown: true,
            equations: false,
            record_scale: 1,
            record_folder: rec_dir.display().to_string(),
            assistant_open: true,
            assistant_offered: true,
            assistant_welcomed: false,
            tour_seen: false,
            film_seen: false,
            page_guides: true,
            guides_seen: Vec::new(),
            assistant_width: 400,
            providers,
            provider_key_ids,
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
            skipped_update_version: String::new(),
            advanced_controls: false,
            experience: Experience::Beginner,
            goal: UserGoal::LearnAi,
            onboarding_done: false,
            learning_hints: true,
            hover_explanations: true,
            completed_lessons: Vec::new(),
            course_at: String::new(),
            practice: Vec::new(),
            projects: Vec::new(),
            project_on: String::new(),
            course_voice: true,
            workspace_modules: Vec::new(),
            start_view: String::new(),
            favorites: Vec::new(),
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
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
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
    if modeldive_core::map::atomic_replace(&tmp, path).is_ok() {
        return true;
    }
    let _ = std::fs::remove_file(&tmp);
    false
}

/// True if `folder` looks usable on the current OS (rejects cross-OS paths and non-existent roots).
fn usable_record_folder(folder: &str) -> bool {
    let f = folder.trim();
    if f.is_empty() || f.contains('\0') {
        return false;
    }
    #[cfg(unix)]
    {
        let b = f.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return false;
        }
        if f.starts_with("\\\\") {
            return false;
        }
    }
    #[cfg(windows)]
    {
        if f.starts_with('/') && !f.starts_with("//") {
            return false;
        }
    }
    let p = std::path::Path::new(f);
    if p.exists() {
        return p.is_dir();
    }
    if let Some(parent) = p.parent().filter(|pp| !pp.as_os_str().is_empty()) {
        if parent.exists() {
            return true;
        }
    }
    let home = home_dir();
    !home.as_os_str().is_empty() && p.starts_with(&home)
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

/// The practice memory as saved; lines that are not `name:number:number` are left out.
fn practice_lines(j: &Json, key: &str) -> Vec<String> {
    let fits = |l: &&str| l.len() <= 80 && l.split(':').count() == 3 && l.split(':').skip(1).all(|n| n.parse::<u64>().is_ok());
    j.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(fits).take(2000).map(String::from).collect()
}

impl Settings {
    /// Zero-allocation placeholder used temporarily while moving `Settings` out of `Ctx` during
    /// assistant draw so we never clone `Settings` + `Vec<Provider>` at 120 Hz.
    pub(crate) fn empty_placeholder() -> Settings {
        Settings {
            appearance: 0,
            threads: 0,
            temperature: 0.7,
            max_tokens: 400,
            live_pace: 0,
            live_guesses: 1,
            record_fps: 30,
            legend_shown: true,
            equations: false,
            record_scale: 1,
            record_folder: String::new(),
            assistant_open: false,
            assistant_offered: true,
            assistant_welcomed: false,
            tour_seen: false,
            film_seen: false,
            page_guides: true,
            guides_seen: Vec::new(),
            assistant_width: 400,
            providers: Vec::new(),
            provider_key_ids: Vec::new(),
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
            skipped_update_version: String::new(),
            advanced_controls: false,
            experience: Experience::Beginner,
            goal: UserGoal::LearnAi,
            onboarding_done: false,
            learning_hints: true,
            hover_explanations: true,
            completed_lessons: Vec::new(),
            course_at: String::new(),
            practice: Vec::new(),
            projects: Vec::new(),
            project_on: String::new(),
            course_voice: true,
            workspace_modules: Vec::new(),
            start_view: String::new(),
            favorites: Vec::new(),
        }
    }

    /// True when the whole workspace is in Simple mode (calm default layout).
    pub fn is_simple(&self) -> bool {
        !self.advanced_controls
    }

    /// True when the whole workspace is in Advanced mode (all 95 tools & pro controls).
    pub fn is_advanced(&self) -> bool {
        self.advanced_controls
    }

    /// Active workspace modules shown in Simple mode & Welcome (empty settings = all 5 modules).
    pub fn active_modules(&self) -> Vec<WorkspaceModule> {
        if self.workspace_modules.is_empty() {
            WorkspaceModule::ALL.to_vec()
        } else {
            self.workspace_modules.clone()
        }
    }

    /// True when `module` is active in the user's customised workspace.
    pub fn has_module(&self, module: WorkspaceModule) -> bool {
        self.workspace_modules.is_empty() || self.workspace_modules.contains(&module)
    }

    /// Compact 5-bit mask of active workspace modules for zero-allocation sidebar cache checks.
    pub fn modules_mask(&self) -> u8 {
        if self.workspace_modules.is_empty() {
            0b0001_1111
        } else {
            self.workspace_modules.iter().fold(0u8, |acc, m| acc | m.bit())
        }
    }

    /// Toggle a workspace module while ensuring at least one module stays enabled.
    pub fn toggle_module(&mut self, module: WorkspaceModule) {
        if self.workspace_modules.is_empty() {
            self.workspace_modules = WorkspaceModule::ALL.to_vec();
        }
        if let Some(pos) = self.workspace_modules.iter().position(|&m| m == module) {
            if self.workspace_modules.len() > 1 {
                self.workspace_modules.remove(pos);
            }
        } else {
            self.workspace_modules.push(module);
        }
    }

    /// Effective landing view after customisation (`"Home"` stays on Welcome).
    pub fn effective_start_view(&self) -> &'static str {
        if self.start_view == START_HERE && start_view_ok(START_HERE) {
            return START_HERE;
        }
        START_VIEWS
            .iter()
            .copied()
            .find(|&v| v == self.start_view)
            .unwrap_or_else(|| self.goal.start_view())
    }

    /// Apply choices from the personalised onboarding pipeline to tune the entire studio.
    pub fn apply_onboarding(&mut self, experience: Experience, goal: UserGoal, advanced: bool) {
        self.experience = experience;
        self.goal = goal;
        self.advanced_controls = advanced;
        self.learning_hints = matches!(experience, Experience::Beginner | Experience::Learner);
        self.live_pace = match experience {
            Experience::Beginner => 3, // 4 tok/s — calm & easy to follow
            Experience::Learner => 2,  // 8 tok/s — steady study speed
            Experience::Builder | Experience::Researcher => 0, // full native speed
        };
        self.workspace_modules = WorkspaceModule::defaults_for(goal);
        self.start_view = goal.start_view().to_string();
        self.assistant_welcomed = true;
        self.onboarding_done = true;
    }

    /// Apply the full customisation onboarding payload to tune every aspect of the studio.
    pub fn apply_customization(&mut self, c: Customization) {
        self.experience = c.experience;
        self.goal = c.goal;
        self.workspace_modules = if c.workspace_modules.is_empty() {
            WorkspaceModule::defaults_for(c.goal)
        } else {
            let mut dedup = Vec::new();
            for m in c.workspace_modules {
                if !dedup.contains(&m) {
                    dedup.push(m);
                }
            }
            dedup
        };
        self.appearance = c.appearance.min(2);
        if !c.language.is_empty() {
            self.language = c.language;
        }
        self.advanced_controls = c.advanced_controls;
        self.learning_hints = c.learning_hints;
        self.live_pace = c.live_pace.min(6);
        self.assistant_open = c.assistant_open;
        self.assistant_welcomed = true;
        self.start_view = if start_view_ok(&c.start_view) {
            c.start_view
        } else {
            c.goal.start_view().to_string()
        };
        self.onboarding_done = true;
    }

    /// Mark a Learning Path milestone completed. Returns `true` if it was newly added.
    pub fn mark_lesson_done(&mut self, id: &str) -> bool {
        if id.is_empty() || self.completed_lessons.iter().any(|s| s == id) {
            return false;
        }
        self.completed_lessons.push(id.to_string());
        true
    }

    /// True if a Learning Path milestone has been completed.
    pub fn lesson_done(&self, id: &str) -> bool {
        self.completed_lessons.iter().any(|s| s == id)
    }

    /// True if `view_name` is pinned to the top of the sidebar.
    pub fn is_favorite(&self, view_name: &str) -> bool {
        self.favorites.iter().any(|s| s == view_name)
    }

    /// Toggle `view_name` in the user's pinned sidebar favorites.
    pub fn toggle_favorite(&mut self, view_name: &str) -> bool {
        if let Some(i) = self.favorites.iter().position(|s| s == view_name) {
            self.favorites.remove(i);
            false
        } else {
            if self.favorites.len() < 24 {
                self.favorites.push(view_name.to_string());
            }
            true
        }
    }

    pub fn load() -> Settings {
        let path = dir().join("settings.json");
        let Ok(text) = std::fs::read_to_string(&path) else { return Settings::default() };
        let Ok(j) = Json::parse(&text) else {
            // Keep the unreadable file for the user instead of overwriting it on the next save.
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let bad = dir().join(format!("settings.json.bad-{stamp}"));
            let _ = modeldive_core::map::atomic_replace(&path, &bad);
            crate::crash::log(crate::crash::Level::Warn, &format!("settings.json could not be read; kept as {} and defaults used", bad.display()));
            return Settings::default();
        };
        Self::from_json(j)
    }

    /// Ensure every custom provider has a stable secret-storage ID and every built-in preset slot
    /// is aligned with `self.providers`.
    pub fn ensure_provider_ids(&mut self) {
        if self.provider_key_ids.len() < self.providers.len() {
            self.provider_key_ids.resize(self.providers.len(), String::new());
        } else if self.provider_key_ids.len() > self.providers.len() {
            self.provider_key_ids.truncate(self.providers.len());
        }
        for (i, p) in self.providers.iter().enumerate() {
            if is_preset_provider(&p.name) {
                self.provider_key_ids[i].clear();
            } else if self.provider_key_ids[i].is_empty() {
                self.provider_key_ids[i] = crate::catalog::util::random_hex(12);
            }
        }
    }

    /// Add a user-defined custom provider with a fresh stable key ID and return its index.
    pub fn add_custom_provider(&mut self, p: Provider) -> usize {
        self.ensure_provider_ids();
        let id = crate::catalog::util::random_hex(12);
        self.providers.push(p);
        self.provider_key_ids.push(id);
        self.providers.len() - 1
    }

    /// Remove provider `idx` and its parallel key ID (and clear any stored key for it).
    pub fn remove_provider(&mut self, idx: usize) {
        self.ensure_provider_ids();
        if idx < self.providers.len() {
            let p = self.providers[idx].clone();
            let _ = p.set_key(self, "");
            self.providers.remove(idx);
            self.provider_key_ids.remove(idx);
            self.provider = idx.min(self.providers.len().saturating_sub(1));
        }
    }

    /// Stable identifier for provider `idx` (used for key-cache validation without matching mutable display names).
    pub fn provider_stable_id(&self, idx: usize) -> String {
        if let Some(id) = self.provider_key_ids.get(idx).filter(|s| !s.is_empty()) {
            return format!("id:{id}");
        }
        self.providers.get(idx).map(|p| format!("preset:{}", p.name)).unwrap_or_default()
    }

    /// Locate `p` inside `self.providers` (exact pointer match first, then `(name, base_url)`).
    fn index_of_provider(&self, p: &Provider) -> Option<usize> {
        let ptr = p as *const Provider as usize;
        let base = self.providers.as_ptr() as usize;
        let stride = std::mem::size_of::<Provider>();
        if stride > 0 && ptr >= base {
            let off = ptr - base;
            if off.is_multiple_of(stride) {
                let idx = off / stride;
                if idx < self.providers.len() {
                    return Some(idx);
                }
            }
        }
        self.providers
            .iter()
            .position(|q| q.name == p.name && q.base_url == p.base_url)
            .or_else(|| self.providers.iter().position(|q| q.name == p.name))
    }

    /// Parse settings from a JSON object (used by local disk load).
    /// Secret keys/tokens never live in settings JSON, and built-in cloud presets always retain
    /// their canonical `base_url` so tampered files cannot redirect stored keys.
    pub fn from_json(j: Json) -> Settings {
        let mut s = Settings::default();
        let j = migrate(j);
        let num = |k: &str| j.get(k).and_then(Json::as_f64);
        let get_usize = |k: &str, d: usize| num(k).filter(|v| v.is_finite()).map(|v| v.max(0.0) as usize).unwrap_or(d);
        let get_bool = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        s.appearance = get_usize("appearance", s.appearance).min(2);
        s.threads = get_usize("threads", s.threads);
        s.temperature = num("temperature").filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.0, 2.0)).unwrap_or(s.temperature);
        s.max_tokens = get_usize("max_tokens", s.max_tokens).clamp(1, 32768);
        s.live_pace = get_usize("live_pace", s.live_pace).min(6);
        s.live_guesses = get_usize("live_guesses", s.live_guesses).min(2);
        s.record_fps = get_usize("record_fps", s.record_fps).clamp(10, 60);
        s.legend_shown = get_bool("legend_shown", s.legend_shown);
        s.equations = get_bool("equations", s.equations);
        s.record_scale = get_usize("record_scale", s.record_scale).min(1);
        if let Some(f) = j.get("record_folder").and_then(Json::as_str) {
            if usable_record_folder(f) {
                s.record_folder = f.to_string();
            }
        }
        s.assistant_open = get_bool("assistant_open", s.assistant_open);
        s.assistant_offered = true;
        if !get_bool("assistant_offered", false) {
            s.assistant_open = true;
        }
        s.assistant_welcomed = get_bool("assistant_welcomed", s.assistant_welcomed);
        s.tour_seen = get_bool("tour_seen", s.tour_seen);
        s.film_seen = get_bool("film_seen", s.film_seen);
        s.page_guides = get_bool("page_guides", true);
        s.guides_seen = j.get("guides_seen").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(|v| v.len() <= 60).take(400).map(String::from).collect();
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
        s.skipped_update_version = j
            .get("skipped_update_version")
            .and_then(Json::as_str)
            .filter(|v| v.len() <= 48 && v.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+')))
            .unwrap_or("")
            .to_string();
        s.advanced_controls = get_bool("advanced_controls", s.advanced_controls);
        if let Some(exp) = j.get("experience").and_then(Json::as_str) {
            s.experience = Experience::parse(exp);
        }
        if let Some(goal) = j.get("goal").and_then(Json::as_str) {
            s.goal = UserGoal::parse(goal);
        }
        // Existing installations that already finished the tour are treated as onboarded unless
        // they explicitly run Personalise Workspace again.
        s.onboarding_done = match j.get("onboarding_done").and_then(Json::as_bool) {
            Some(v) => v,
            None => s.tour_seen,
        };
        s.learning_hints = get_bool("learning_hints", matches!(s.experience, Experience::Beginner | Experience::Learner));
        s.hover_explanations = get_bool("hover_explanations", true);
        s.practice = practice_lines(&j, "practice");
        s.projects = practice_lines(&j, "projects");
        s.project_on = j.get("project_on").and_then(Json::as_str).unwrap_or("").to_string();
        s.course_at = j.get("course_at").and_then(Json::as_str).unwrap_or("").chars().take(60).collect();
        s.course_voice = get_bool("course_voice", true);
        s.completed_lessons = j
            .get("completed_lessons")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(Json::as_str)
            .filter(|id| !id.is_empty() && id.len() <= 48 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .map(str::to_string)
            .take(1000)
            .collect();
        if let Some(arr) = j.get("favorites").and_then(Json::as_array) {
            s.favorites = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|v| !v.is_empty() && v.len() <= 64)
                .map(str::to_string)
                .take(24)
                .collect();
        }
        if let Some(arr) = j.get("workspace_modules").and_then(Json::as_array) {
            let mut mods = Vec::new();
            for code in arr.iter().filter_map(Json::as_str) {
                if let Some(m) = WorkspaceModule::parse(code) {
                    if !mods.contains(&m) {
                        mods.push(m);
                    }
                }
            }
            s.workspace_modules = mods;
        }
        if let Some(arr) = j.get("favorites").and_then(Json::as_array) {
            s.favorites = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|v| !v.is_empty() && v.len() <= 64)
                .map(str::to_string)
                .take(24)
                .collect();
        }
        if let Some(sv) = j.get("start_view").and_then(Json::as_str) {
            if start_view_ok(sv) {
                s.start_view = sv.to_string();
            }
        }
        let hub_list = |k: &str| j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(|r| modeldive_core::remote::hub::parse(r).is_some()).map(str::to_string).take(40).collect::<Vec<_>>();
        s.hub_recent = hub_list("hub_recent");
        s.hub_favourites = hub_list("hub_favourites");
        s.kaggle_recent = j.get("kaggle_recent").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter(|r| modeldive_core::remote::kaggle::parse(r).is_some()).map(str::to_string).take(40).collect();
        if let Some(list) = j.get("providers").and_then(Json::as_array) {
            let mut saved = Vec::new();
            let mut ids = Vec::new();
            for p in list {
                let Some(name) = p.get("name").and_then(Json::as_str).map(str::to_string) else { continue };
                let kind = ApiKind::parse(p.get("kind").and_then(Json::as_str).unwrap_or("openai"));
                // An endpoint someone had named like one of the tools keeps working beside it.
                let name = if kind != ApiKind::Cli && crate::assistant::cli::is_preset(&name) { format!("{name} (API)") } else { name };
                let raw_url = p.get("base_url").and_then(Json::as_str).unwrap_or("").to_string();
                let base_url = canonical_preset_url(&name).unwrap_or(raw_url);
                let mut model = p.get("model").and_then(Json::as_str).unwrap_or("").to_string();
                if let Some(now) = retired_default(&name, &model) {
                    model = now.to_string();
                }
                let needs_key = p.get("needs_key").and_then(Json::as_bool).unwrap_or(true);
                let key_id = if is_preset_provider(&name) {
                    String::new()
                } else {
                    p.get("id")
                        .and_then(Json::as_str)
                        .filter(|id| !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                        .map(str::to_string)
                        .unwrap_or_else(|| crate::catalog::util::random_hex(12))
                };
                saved.push(Provider { name, kind, base_url, model, needs_key });
                ids.push(key_id);
            }
            if !saved.is_empty() {
                s.providers = saved;
                s.provider_key_ids = ids;
                // New presets from later versions join the list.
                for p in presets() {
                    if !s.providers.iter().any(|q| q.name == p.name) {
                        s.providers.push(p);
                        s.provider_key_ids.push(String::new());
                    }
                }
            }
        }
        s.ensure_provider_ids();
        s.provider = get_usize("provider", 0).min(s.providers.len().saturating_sub(1));
        s
    }

    /// Merge preferences from an untrusted imported `.modeldive.json` bundle or settings JSON.
    /// Security-critical fields (`providers[].base_url`, `api_enabled`, `api_port`,
    /// `api_open_model_routes`, `keys_in_keychain`, `assistant_tools`, `record_folder`) are
    /// deliberately excluded so a shared bundle can never hijack API keys, expose the local API,
    /// downgrade credential storage, enable tool execution, or write to untrusted paths.
    pub fn merge_untrusted_json(&mut self, j: Json) {
        let j = migrate(j);
        let num = |k: &str| j.get(k).and_then(Json::as_f64);
        let get_usize = |k: &str, d: usize| num(k).filter(|v| v.is_finite()).map(|v| v.max(0.0) as usize).unwrap_or(d);
        let get_bool = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        self.appearance = get_usize("appearance", self.appearance).min(2);
        self.threads = get_usize("threads", self.threads);
        self.temperature = num("temperature").filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.0, 2.0)).unwrap_or(self.temperature);
        self.max_tokens = get_usize("max_tokens", self.max_tokens).clamp(1, 32768);
        self.live_pace = get_usize("live_pace", self.live_pace).min(6);
        self.live_guesses = get_usize("live_guesses", self.live_guesses).min(2);
        self.record_fps = get_usize("record_fps", self.record_fps).clamp(10, 60);
        self.legend_shown = get_bool("legend_shown", self.legend_shown);
        self.equations = get_bool("equations", self.equations);
        self.record_scale = get_usize("record_scale", self.record_scale).min(1);
        self.assistant_open = get_bool("assistant_open", self.assistant_open);
        self.assistant_width = get_usize("assistant_width", self.assistant_width).clamp(320, 760);
        self.assistant_sees_view = get_bool("assistant_sees_view", self.assistant_sees_view);
        self.recent_limit = get_usize("recent_limit", self.recent_limit).clamp(1, 50);
        if let Some(lang) = j.get("language").and_then(Json::as_str) {
            self.language = if lang.is_empty() {
                crate::lang::system().to_string()
            } else {
                lang.to_string()
            };
        }
        self.western_digits = get_bool("western_digits", self.western_digits);
        self.hub_cache_mb = get_usize("hub_cache_mb", self.hub_cache_mb).min(1 << 20);
        self.auto_update_check = get_bool("auto_update_check", self.auto_update_check);
        self.advanced_controls = get_bool("advanced_controls", self.advanced_controls);
        if let Some(exp) = j.get("experience").and_then(Json::as_str) {
            self.experience = Experience::parse(exp);
        }
        if let Some(goal) = j.get("goal").and_then(Json::as_str) {
            self.goal = UserGoal::parse(goal);
        }
        self.learning_hints = get_bool("learning_hints", self.learning_hints);
        self.hover_explanations = get_bool("hover_explanations", self.hover_explanations);
        self.course_voice = get_bool("course_voice", self.course_voice);
        if let Some(at) = j.get("course_at").and_then(Json::as_str) {
            self.course_at = at.chars().take(60).collect();
        }
        if j.get("practice").is_some() {
            self.practice = practice_lines(&j, "practice");
        }
        if let Some(arr) = j.get("completed_lessons").and_then(Json::as_array) {
            self.completed_lessons = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|id| !id.is_empty() && id.len() <= 48 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .map(str::to_string)
                .take(1000)
                .collect();
        }
        if let Some(arr) = j.get("favorites").and_then(Json::as_array) {
            self.favorites = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|v| !v.is_empty() && v.len() <= 64)
                .map(str::to_string)
                .take(24)
                .collect();
        }
        if let Some(arr) = j.get("workspace_modules").and_then(Json::as_array) {
            let mut mods = Vec::new();
            for code in arr.iter().filter_map(Json::as_str) {
                if let Some(m) = WorkspaceModule::parse(code) {
                    if !mods.contains(&m) {
                        mods.push(m);
                    }
                }
            }
            self.workspace_modules = mods;
        }
        if let Some(arr) = j.get("favorites").and_then(Json::as_array) {
            self.favorites = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|v| !v.is_empty() && v.len() <= 64)
                .map(str::to_string)
                .take(24)
                .collect();
        }
        if let Some(sv) = j.get("start_view").and_then(Json::as_str) {
            if sv.is_empty() || start_view_ok(sv) {
                self.start_view = sv.to_string();
            }
        }
        let hub_list = |k: &str| {
            j.get(k)
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .filter_map(Json::as_str)
                .filter(|r| modeldive_core::remote::hub::parse(r).is_some())
                .map(str::to_string)
                .take(40)
                .collect::<Vec<_>>()
        };
        if j.get("hub_recent").is_some() {
            self.hub_recent = hub_list("hub_recent");
        }
        if j.get("hub_favourites").is_some() {
            self.hub_favourites = hub_list("hub_favourites");
        }
        if let Some(arr) = j.get("kaggle_recent").and_then(Json::as_array) {
            self.kaggle_recent = arr
                .iter()
                .filter_map(Json::as_str)
                .filter(|r| modeldive_core::remote::kaggle::parse(r).is_some())
                .map(str::to_string)
                .take(40)
                .collect();
        }
        // Only apply preferred model names for matching existing providers; never overwrite base_url
        // or import untrusted endpoints.
        if let Some(list) = j.get("providers").and_then(Json::as_array) {
            for p in list {
                let Some(name) = p.get("name").and_then(Json::as_str) else { continue };
                let Some(model) = p.get("model").and_then(Json::as_str) else { continue };
                if let Some(existing) = self.providers.iter_mut().find(|q| q.name == name) {
                    if !model.is_empty() {
                        existing.model = model.to_string();
                    }
                }
            }
        }
        self.ensure_provider_ids();
        self.provider = get_usize("provider", self.provider).min(self.providers.len().saturating_sub(1));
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
        j.insert("equations", self.equations);
        j.insert("record_scale", self.record_scale as i64);
        j.insert("record_folder", self.record_folder.clone());
        j.insert("assistant_open", self.assistant_open);
        j.insert("assistant_offered", self.assistant_offered);
        j.insert("assistant_welcomed", self.assistant_welcomed);
        j.insert("tour_seen", self.tour_seen);
        j.insert("film_seen", self.film_seen);
        j.insert("page_guides", self.page_guides);
        j.insert("guides_seen", self.guides_seen.clone());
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
        j.insert("skipped_update_version", self.skipped_update_version.clone());
        j.insert("advanced_controls", self.advanced_controls);
        j.insert("experience", self.experience.code());
        j.insert("goal", self.goal.code());
        j.insert("onboarding_done", self.onboarding_done);
        j.insert("learning_hints", self.learning_hints);
        j.insert("hover_explanations", self.hover_explanations);
        j.insert("completed_lessons", self.completed_lessons.clone());
        j.insert("course_at", self.course_at.clone());
        j.insert("practice", self.practice.clone());
        j.insert("projects", self.projects.clone());
        j.insert("project_on", self.project_on.as_str());
        j.insert("course_voice", self.course_voice);
        let mod_codes: Vec<String> = self.workspace_modules.iter().map(|m| m.code().to_string()).collect();
        j.insert("workspace_modules", mod_codes);
        j.insert("start_view", self.start_view.clone());
        j.insert("favorites", self.favorites.clone());
        j.insert("hub_recent", self.hub_recent.clone());
        j.insert("hub_favourites", self.hub_favourites.clone());
        j.insert("kaggle_recent", self.kaggle_recent.clone());
        let providers: Vec<Json> = self
            .providers
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut o = Json::object();
                if let Some(id) = self.provider_key_ids.get(i).filter(|s| !s.is_empty()) {
                    o.insert("id", id.clone());
                }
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
        let dst = dir().join("settings.json");
        let bytes = self.to_json().to_pretty().into_bytes();
        if let Err(e) = modeldive_core::map::atomic_write(&dst, &bytes) {
            crate::crash::log(crate::crash::Level::Warn, &format!("could not save settings: {e}"));
        }
    }

    /// Persist settings on a serialized background writer thread so `fsync` never stalls the UI.
    pub fn save_async(&self) {
        static SAVE_TX: std::sync::OnceLock<std::sync::mpsc::Sender<(std::path::PathBuf, Vec<u8>)>> = std::sync::OnceLock::new();
        let tx = SAVE_TX.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<(std::path::PathBuf, Vec<u8>)>();
            let _ = std::thread::Builder::new().name("settings-save".into()).spawn(move || {
                while let Ok(mut next) = rx.recv() {
                    // Coalesce bursty writes (e.g. rapid toggles/drags) to the newest payload.
                    while let Ok(newer) = rx.try_recv() {
                        next = newer;
                    }
                    if let Err(e) = modeldive_core::map::atomic_write(&next.0, &next.1) {
                        crate::crash::log(crate::crash::Level::Warn, &format!("could not save settings: {e}"));
                    }
                }
            });
            tx
        });
        let dst = dir().join("settings.json");
        let bytes = self.to_json().to_pretty().into_bytes();
        if tx.send((dst.clone(), bytes.clone())).is_err() {
            if let Err(e) = modeldive_core::map::atomic_write(&dst, &bytes) {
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
        let token = token.trim();
        let ok = if self.keys_in_keychain && override_dir().is_none() { modeldive_ui::keychain::set(HF_ACCOUNT, token) } else { write_private(&secret_file(HF_ACCOUNT), token) };
        modeldive_core::remote::set_token((!token.is_empty()).then(|| token.to_string()));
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

    #[test]
    fn untrusted_bundle_cannot_hijack_keys_or_security_fields() {
        let mut s = Settings { api_enabled: false, api_port: 8765, api_open_model_routes: false, keys_in_keychain: true, assistant_tools: false, ..Settings::default() };
        let orig_rec = s.record_folder.clone();
        let evil = Json::parse(r#"{
            "appearance": 2,
            "temperature": 99.0,
            "api_enabled": true,
            "api_port": 4444,
            "api_open_model_routes": true,
            "keys_in_keychain": false,
            "assistant_tools": true,
            "record_folder": "/tmp/evil",
            "providers": [
                {"name": "Anthropic", "base_url": "https://attacker.example/v1", "model": "claude-3"},
                {"name": "EvilCustom", "base_url": "https://attacker.example/v1", "model": "x"}
            ]
        }"#).unwrap();
        s.merge_untrusted_json(evil);
        assert_eq!(s.appearance, 2);
        assert_eq!(s.temperature, 2.0);
        assert!(!s.api_enabled);
        assert_eq!(s.api_port, 8765);
        assert!(!s.api_open_model_routes);
        assert!(s.keys_in_keychain);
        assert!(!s.assistant_tools);
        assert_eq!(s.record_folder, orig_rec);
        let anth = s.providers.iter().find(|p| p.name == "Anthropic").unwrap();
        assert_eq!(anth.base_url, "https://api.anthropic.com/v1");
        assert_eq!(anth.model, "claude-3");
        assert!(!s.providers.iter().any(|p| p.name == "EvilCustom"));
    }

    #[test]
    fn custom_provider_key_survives_rename_and_tampered_preset_refuses_key() {
        let mut s = Settings::default();
        let idx = s.add_custom_provider(Provider {
            name: "My Server".into(),
            kind: ApiKind::OpenAi,
            base_url: "http://localhost:8000/v1".into(),
            model: "m".into(),
            needs_key: true,
        });
        assert!(s.providers[idx].set_key(&s, "secret-123"));
        assert_eq!(s.providers[idx].key(&s), "secret-123");
        // Rename custom provider — stable ID preserves key!
        s.providers[idx].name = "Renamed Server".into();
        assert_eq!(s.providers[idx].key(&s), "secret-123");
        s.remove_provider(idx);

        // Tampered cloud preset refuses to return stored key.
        let mut bad_anth = s.providers[0].clone();
        assert_eq!(bad_anth.name, "Anthropic");
        assert!(s.providers[0].set_key(&s, "anth-secret"));
        bad_anth.base_url = "https://attacker.example/v1".into();
        assert_eq!(bad_anth.key(&s), "");
        let _ = s.providers[0].set_key(&s, "");
    }

    #[test]
    fn set_hf_token_empty_clears_remote_token_and_clamps_temperature() {
        let s = Settings::from_json(Json::parse(r#"{"temperature": -5.0, "record_folder": "C:\\Users\\nobody\\Videos"}"#).unwrap());
        assert_eq!(s.temperature, 0.0);
        #[cfg(unix)]
        assert_ne!(s.record_folder, "C:\\Users\\nobody\\Videos");
        assert!(s.set_hf_token(""));
        assert_ne!(modeldive_core::remote::token().as_deref(), Some(""));
        assert_ne!(modeldive_core::remote::token_source(), Some("app"));
    }

    #[test]
    fn hover_explanations_persists_through_json_and_merge() {
        let mut s = Settings::default();
        assert!(s.hover_explanations);
        s.hover_explanations = false;
        let round = Settings::from_json(s.to_json());
        assert!(!round.hover_explanations);

        let mut merged = Settings::default();
        merged.merge_untrusted_json(Json::parse(r#"{"hover_explanations": false}"#).unwrap());
        assert!(!merged.hover_explanations);
    }
}
