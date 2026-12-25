//! A model opened from Hugging Face whose weights stay on the server: how it runs (chosen by the
//! user), the optional local copy, and words for the remote errors.

use std::path::PathBuf;

use modeldive_core::remote::{self, RemoteError};
use modeldive_core::Json;

use crate::jobs::Job;
use crate::lang::{tr, trf};

/// How a remote model runs. Nothing runs until the user chooses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Choose,
    /// Weights fetched over the network into memory (and the block cache).
    Stream,
    /// Hugging Face Inference Providers run it; this app sends prompts.
    Hosted,
}

pub struct RemoteModel {
    /// The stub folder.
    pub stub: PathBuf,
    pub repo: String,
    pub revision: String,
    pub sha: String,
    /// Bytes of the chosen weights files.
    pub total: u64,
    /// Bytes of the small files fetched whole at open (config, tokenizer, card…).
    pub small: u64,
    pub mode: RunMode,
    pub pipeline_tag: Option<String>,
    pub library: Option<String>,
    pub tags: Vec<String>,
    pub license: Option<String>,
    /// "Keep a local copy" running or done.
    pub keep: Option<Job<PathBuf>>,
    /// One text at a time sent to the hosted service (models that do not chat).
    pub task: crate::components::hosted_task::HostedTask,
}

impl RemoteModel {
    /// The remote model behind an opened path, if it is one.
    pub fn of(path: &std::path::Path) -> Option<RemoteModel> {
        let stub = remote::stub_folder(path)?;
        let m = remote::manifest_of(&stub)?;
        let s = |k: &str| m.get(k).and_then(Json::as_str).map(str::to_string);
        Some(RemoteModel {
            repo: s("repo").or_else(|| s("url")).unwrap_or_default(),
            revision: s("revision").unwrap_or_else(|| "main".into()),
            sha: s("sha").unwrap_or_default(),
            total: m.get("total").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as u64,
            small: small_bytes(&stub),
            mode: RunMode::Choose,
            pipeline_tag: s("pipeline_tag"),
            library: s("library_name"),
            tags: m.get("tags").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect(),
            license: s("license"),
            keep: None,
            task: Default::default(),
            stub,
        })
    }

    /// Start streaming: placeholders map from memory from now on.
    pub fn stream(&mut self) {
        remote::set_stream(&self.stub, true);
        self.mode = RunMode::Stream;
    }

    /// "Read 3.1 MB of 8.2 GB": weights read so far plus the small files, out of both.
    pub fn read_line(&self) -> String {
        let (fetched, cached, total, _) = remote::stats();
        let fetched = fetched + self.small;
        let total = crate::util::bytes((total.max(self.total) + self.small) as f64);
        if cached > 0 {
            trf("read {} of {} ({} more from the cache)", &[&crate::util::bytes(fetched as f64), &total, &crate::util::bytes(cached as f64)])
        } else {
            trf("read {} of {}", &[&crate::util::bytes(fetched as f64), &total])
        }
    }

    /// Start downloading every file into the Hugging Face cache layout (only when clicked).
    pub fn keep_local(&mut self) {
        if self.keep.as_mut().is_some_and(|j| j.running()) {
            return;
        }
        let stub = self.stub.clone();
        self.keep = Some(
            Job::spawn(move |p| {
                let step = |done: u64, total: u64, file: &str| p.set(done as f32 / total.max(1) as f32, format!("{file} · {}", crate::util::bytes(done as f64)));
                if remote::kaggle::is_kaggle_stub(&stub) {
                    // Kaggle: kagglehub's cache layout instead of Hugging Face's.
                    return remote::kaggle::keep_stub(&stub, &step).map_err(|e| explain(&e));
                }
                remote::local_copy::keep(&stub, &step).map_err(|e| explain(&e))
            })
            .named(&tr("Keeping a local copy")),
        );
    }
}

/// Bytes of the files in a stub folder that are real (not placeholders, not the manifest).
fn small_bytes(dir: &std::path::Path) -> u64 {
    let Ok(list) = std::fs::read_dir(dir) else { return 0 };
    let mut n = 0;
    for e in list.flatten() {
        let p = e.path();
        if p.is_dir() {
            n += small_bytes(&p);
        } else if p.file_name().is_some_and(|f| f != remote::MANIFEST) && remote::lookup(&p).is_none() {
            n += e.metadata().map_or(0, |m| m.len());
        }
    }
    n
}

/// A remote error in the user's language, with the server's own words after it.
pub fn explain(e: &RemoteError) -> String {
    if let Some(tag) = e.detail().strip_prefix("kaggle:").map(|r| r.split(' ').next().unwrap_or("").to_string()) {
        let what = match tag.as_str() {
            "credentials" => tr("Kaggle needs your username and API key for this. Add them below (kept in the Keychain), or set KAGGLE_USERNAME and KAGGLE_KEY, or put kaggle.json in ~/.kaggle."),
            "licence" => tr("This model's licence must be accepted on kaggle.com with your account before it can be downloaded."),
            "rules" => tr("This competition's rules must be accepted on kaggle.com (Join Competition) before its data can be downloaded."),
            _ => tr("Your Kaggle account has no access to this. It may be private."),
        };
        let rest = e.detail().split_once(' ').map(|x| x.1.trim().to_string()).unwrap_or_default();
        return if rest.is_empty() { what } else { format!("{what} ({})", rest.chars().take(200).collect::<String>()) };
    }
    let what = match e {
        RemoteError::Offline(_) => tr("No connection to Hugging Face, and this part is not in the cache yet."),
        RemoteError::Timeout => tr("Hugging Face did not answer in time. Try again."),
        RemoteError::Network(_) => tr("A network error stopped the request."),
        RemoteError::Unauthorized(_) => tr("This repository is private or needs a Hugging Face token with access to it. Add a token below."),
        RemoteError::Gated(_) => tr("This repository is gated: accept its conditions on huggingface.co with your account, then add a token below."),
        RemoteError::NotFound(_) => tr("Not found on Hugging Face. Check the repository name, revision and file."),
        RemoteError::Http(..) => tr("Hugging Face refused the request."),
        RemoteError::Corrupt(_) => tr("The server's answer does not match what was asked, so it was not used."),
        RemoteError::Cancelled => tr("Cancelled"),
        RemoteError::Io(_) => tr("Could not write the cache folder."),
    };
    let d = e.detail();
    if d.is_empty() { what } else { format!("{what} ({})", d.chars().take(200).collect::<String>()) }
}

/// Explain an error string that carries a remote error's kind (`[gated]`, `[offline]`…).
pub fn explain_text(e: &str) -> String {
    for (k, err) in [
        ("[offline]", RemoteError::Offline(String::new())),
        ("[gated]", RemoteError::Gated(String::new())),
        ("[unauthorized]", RemoteError::Unauthorized(String::new())),
        ("[not_found]", RemoteError::NotFound(String::new())),
        ("[timeout]", RemoteError::Timeout),
        ("[cancelled]", RemoteError::Cancelled),
    ] {
        if e.contains(k) {
            return explain(&err);
        }
    }
    e.to_string()
}
