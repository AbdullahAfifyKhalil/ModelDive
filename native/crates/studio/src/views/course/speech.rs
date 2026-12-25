//! The voices a lesson can use: the AI service's when it can speak, and the system's.

use crate::lang::tr;
use crate::settings::{ApiKind, Settings};
use crate::voice::{self, How};
use std::sync::OnceLock;

/// The voices on offer, the system's default first.
pub fn voices(s: &Settings) -> Vec<String> {
    let p = s.provider();
    let mut out = vec![tr("System voice")];
    out.extend(voice::system_voices().into_iter().map(|(n, _)| n));
    if p.kind == ApiKind::OpenAi && !p.key(s).is_empty() {
        out.extend(voice::API_VOICES.iter().map(|v| format!("{v} · {}", p.name)));
    }
    out
}

/// How to speak with voice `i` of `voices`, and what to fall back to.
pub fn how(s: &Settings, i: usize, rate: f32) -> (How, How) {
    let list = voice::system_voices();
    let system = |i: usize| How::System { voice: if i == 0 { None } else { list.get(i - 1).map(|v| v.0.clone()) }, rate };
    if let Some(v) = i.checked_sub(1 + list.len()).and_then(|k| voice::API_VOICES.get(k)) {
        let p = s.provider();
        let key = p.key(s);
        if p.kind == ApiKind::OpenAi && !key.is_empty() {
            return (How::Api { base: p.base_url.clone(), key, voice: v.to_string() }, system(0));
        }
    }
    (system(i.min(list.len())), system(0))
}

/// Snapshots and tests stay silent (unless the voice itself is being checked).
pub fn quiet() -> bool {
    static QUIET: OnceLock<bool> = OnceLock::new();
    *QUIET.get_or_init(|| cfg!(test) || (std::env::var("MODELDIVE_FIRST_RUN").is_ok_and(|v| v == "0") && std::env::var_os("MODELDIVE_VOICE_LOG").is_none()))
}
