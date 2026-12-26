//! Prompt engineering: the assembled prompt as parts with token counts and their share of the
//! cache, word-level output diffs, scores against eval cases, versioned templates and eval sets
//! (saved under `<settings>/agentlab/`), variant runs on a hosted provider or the open model, and
//! leave-one-part-out attribution of a local model's answer to prompt parts.

use super::Tokens;
use modeldive_core::{obj, Json};

/// Tokens of a text without a tokenizer: ≈ one per 4 bytes of ASCII, one per CJK/Arabic
/// character pair — close enough to compare parts (real counts come from the provider or the
/// open model's tokenizer).
pub fn estimate_tokens(s: &str) -> usize {
    let mut ascii = 0usize;
    let mut other = 0usize;
    for c in s.chars() {
        if c.is_ascii() {
            ascii += 1;
        } else {
            other += 1;
        }
    }
    (ascii as f64 / 4.0 + other as f64 / 1.6).ceil() as usize
}

/// One piece of the assembled prompt, in the order the provider reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: String,
    pub text: String,
    /// Tokens (measured, or estimated and scaled to the provider's total).
    pub tokens: f64,
    /// Of which read from the cache / written to it.
    pub cached: f64,
    pub written: f64,
}

/// Share a request's real token counts over the parts: estimates are scaled to the reported
/// input, then the cache read covers the prefix from the first part on, the cache write the
/// next span (Anthropic caches prefixes: tools → system → messages).
pub fn split(parts: &[(String, String)], t: &Tokens, measured: Option<&[usize]>) -> Vec<Part> {
    let est: Vec<f64> = match measured {
        Some(m) => m.iter().map(|&x| x as f64).collect(),
        None => parts.iter().map(|p| estimate_tokens(&p.1) as f64).collect(),
    };
    let total: f64 = est.iter().sum();
    let real = t.total_in() as f64;
    let k = if real > 0.0 && total > 0.0 { real / total } else { 1.0 };
    let mut at = 0.0;
    let (cr, cw) = (t.cache_read as f64, t.cache_write as f64);
    parts
        .iter()
        .zip(est)
        .map(|((name, text), e)| {
            let n = e * k;
            let (a, b) = (at, at + n);
            at = b;
            let overlap = |lo: f64, hi: f64| (b.min(hi) - a.max(lo)).max(0.0);
            Part { name: name.clone(), text: text.clone(), tokens: n, cached: overlap(0.0, cr), written: overlap(cr, cr + cw) }
        })
        .collect()
}

/// Dollars for a part at `model`'s prices (plain input for the rest).
pub fn part_cost(p: &Part, model: &str) -> f64 {
    let plain = (p.tokens - p.cached - p.written).max(0.0);
    Tokens { input: plain.round() as i64, output: 0, cache_write: p.written.round() as i64, cache_read: p.cached.round() as i64 }.cost(model).unwrap_or(0.0)
}

/// Pieces of text drawn as "tokens" in the token view: the open model's tokenizer when given,
/// else word-ish pieces (a word with its leading space, punctuation alone).
pub fn pieces(s: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        let boundary = c.is_whitespace() || (!c.is_alphanumeric() && c != '_');
        if boundary && !cur.trim().is_empty() {
            out.push(std::mem::take(&mut cur));
            if out.len() >= max {
                return out;
            }
        }
        cur.push(c);
        if !c.is_alphanumeric() && !c.is_whitespace() && c != '_' {
            out.push(std::mem::take(&mut cur));
            if out.len() >= max {
                return out;
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Diffs and scores

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Same,
    Added,
    Removed,
}

/// Word-level diff of two outputs (LCS over words; long texts are cut to 600 words each).
pub fn diff(a: &str, b: &str) -> Vec<(Op, String)> {
    let wa: Vec<&str> = a.split_whitespace().take(600).collect();
    let wb: Vec<&str> = b.split_whitespace().take(600).collect();
    let (n, m) = (wa.len(), wb.len());
    let mut l = vec![vec![0u16; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            l[i][j] = if wa[i] == wb[j] { l[i + 1][j + 1] + 1 } else { l[i + 1][j].max(l[i][j + 1]) };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut out: Vec<(Op, String)> = Vec::new();
    let mut push = |op: Op, w: &str| match out.last_mut() {
        Some((o, s)) if *o == op => {
            s.push(' ');
            s.push_str(w);
        }
        _ => out.push((op, w.to_string())),
    };
    while i < n || j < m {
        if i < n && j < m && wa[i] == wb[j] {
            push(Op::Same, wa[i]);
            i += 1;
            j += 1;
        } else if j < m && (i == n || l[i][j + 1] >= l[i + 1][j]) {
            push(Op::Added, wb[j]);
            j += 1;
        } else {
            push(Op::Removed, wa[i]);
            i += 1;
        }
    }
    out
}

/// Word overlap (0…1) of two texts: the share of the longer text's words in the LCS.
pub fn similarity(a: &str, b: &str) -> f64 {
    let d = diff(a, b);
    let same: usize = d.iter().filter(|x| x.0 == Op::Same).map(|x| x.1.split_whitespace().count()).sum();
    let n = a.split_whitespace().count().max(b.split_whitespace().count()).max(1);
    same as f64 / n as f64
}

/// One eval case: an input and what a good answer has.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Case {
    pub input: String,
    /// "contains:x", "not:x", "equals:x", "max_words:n", "regex-free" plain text = contains.
    pub expect: Vec<String>,
}

/// Does an answer pass a check? Checks: `contains:` (case-insensitive), `not:`, `equals:`,
/// `starts:`, `max_words:N`, `min_words:N`, `json` (parses as JSON); anything else = contains.
pub fn check(answer: &str, expect: &str) -> bool {
    let a = answer.trim();
    let low = a.to_lowercase();
    let (k, v) = if expect.trim() == "json" { ("json", "") } else { expect.split_once(':').unwrap_or(("contains", expect)) };
    let v = v.trim();
    match k.trim() {
        "not" => !low.contains(&v.to_lowercase()),
        "equals" => a.eq_ignore_ascii_case(v),
        "starts" => low.starts_with(&v.to_lowercase()),
        "max_words" => v.parse::<usize>().is_ok_and(|n| a.split_whitespace().count() <= n),
        "min_words" => v.parse::<usize>().is_ok_and(|n| a.split_whitespace().count() >= n),
        "json" => Json::parse(a.trim_start_matches("```json").trim_matches('`').trim()).is_ok(),
        "contains" => low.contains(&v.to_lowercase()),
        _ => low.contains(&expect.trim().to_lowercase()),
    }
}

/// Share of a case's checks the answer passes (1 when it has none).
pub fn score(answer: &str, case: &Case) -> f64 {
    if case.expect.is_empty() {
        return 1.0;
    }
    case.expect.iter().filter(|e| check(answer, e)).count() as f64 / case.expect.len() as f64
}

// ---------------------------------------------------------------------------------------------
// Templates and eval sets

/// A prompt template: named parts with `{input}` where the case's input goes. Each save keeps
/// the previous text as a version.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Template {
    pub name: String,
    pub system: String,
    pub user: String,
    /// Older versions: (when, system, user), oldest first.
    pub versions: Vec<(String, String, String)>,
}

impl Template {
    pub fn version(&self) -> usize {
        self.versions.len() + 1
    }
    /// The prompt parts for one input.
    pub fn parts(&self, input: &str) -> Vec<(String, String)> {
        let mut v = Vec::new();
        if !self.system.trim().is_empty() {
            v.push(("system".to_string(), self.system.clone()));
        }
        let user = if self.user.contains("{input}") { self.user.replace("{input}", input) } else if self.user.trim().is_empty() { input.to_string() } else { format!("{}\n\n{input}", self.user) };
        v.push(("user".to_string(), user));
        v
    }
    /// Keep the current text as a version and take the new one (no version when unchanged).
    pub fn update(&mut self, system: &str, user: &str) -> bool {
        if system == self.system && user == self.user {
            return false;
        }
        self.versions.push((crate::bench::now_string(), std::mem::take(&mut self.system), std::mem::take(&mut self.user)));
        self.system = system.into();
        self.user = user.into();
        true
    }
    pub fn to_json(&self) -> Json {
        obj! { "name" => self.name.clone(), "system" => self.system.clone(), "user" => self.user.clone(), "versions" => Json::Array(self.versions.iter().map(|v| obj! { "when" => v.0.clone(), "system" => v.1.clone(), "user" => v.2.clone() }).collect()) }
    }
    pub fn from_json(j: &Json) -> Template {
        let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        Template { name: s(j, "name"), system: s(j, "system"), user: s(j, "user"), versions: j.get("versions").and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| (s(v, "when"), s(v, "system"), s(v, "user"))).collect() }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct EvalSet {
    pub name: String,
    pub cases: Vec<Case>,
}

impl EvalSet {
    pub fn to_json(&self) -> Json {
        obj! { "name" => self.name.clone(), "cases" => Json::Array(self.cases.iter().map(|c| obj! { "input" => c.input.clone(), "expect" => Json::Array(c.expect.iter().map(|e| Json::from(e.clone())).collect()) }).collect()) }
    }
    pub fn from_json(j: &Json) -> EvalSet {
        let cases = j
            .get("cases")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|c| Case {
                input: c.get("input").and_then(Json::as_str).unwrap_or("").into(),
                expect: match c.get("expect") {
                    Some(Json::Array(a)) => a.iter().filter_map(|e| e.as_str().map(String::from)).collect(),
                    Some(Json::Str(s)) => vec![s.clone()],
                    _ => Vec::new(),
                },
            })
            .collect();
        EvalSet { name: j.get("name").and_then(Json::as_str).unwrap_or("").into(), cases }
    }
}

/// The starting templates and eval set (written once into the library).
pub fn starters() -> (Vec<Template>, Vec<EvalSet>) {
    let t = vec![
        Template { name: "Terse answer".into(), system: "Answer in one short sentence. No preamble.".into(), user: "{input}".into(), versions: Vec::new() },
        Template { name: "Explain like a teacher".into(), system: "You are a patient teacher. Explain step by step, then give the answer on its own line starting with 'Answer:'.".into(), user: "Question: {input}".into(), versions: Vec::new() },
    ];
    let e = vec![EvalSet {
        name: "Basics".into(),
        cases: vec![
            Case { input: "What is the capital of France?".into(), expect: vec!["contains:Paris".into(), "max_words:40".into()] },
            Case { input: "What is 12 times 12?".into(), expect: vec!["contains:144".into()] },
            Case { input: "Name the largest planet in the solar system.".into(), expect: vec!["contains:Jupiter".into()] },
        ],
    }];
    (t, e)
}

pub fn library_path() -> std::path::PathBuf {
    crate::settings::dir().join("agentlab").join("library.json")
}

fn is_library(j: &Json) -> bool {
    j.get("templates").and_then(Json::as_array).is_some() && j.get("evals").and_then(Json::as_array).is_some()
}

pub fn load_library() -> (Vec<Template>, Vec<EvalSet>) {
    load_library_from(&library_path())
}

/// A damaged library is copied aside as soon as it is seen: the starters shown in its place are
/// what the next save writes.
fn load_library_from(p: &std::path::Path) -> (Vec<Template>, Vec<EvalSet>) {
    match crate::util::read_or_keep(p, is_library).unwrap_or_default() {
        Some(j) => (
            j.get("templates").and_then(Json::as_array).unwrap_or(&[]).iter().map(Template::from_json).collect(),
            j.get("evals").and_then(Json::as_array).unwrap_or(&[]).iter().map(EvalSet::from_json).collect(),
        ),
        None => starters(),
    }
}

/// False when it was not saved; a damaged file that could not be copied aside is left alone.
pub fn save_library(t: &[Template], e: &[EvalSet]) -> bool {
    save_library_to(&library_path(), t, e)
}

fn save_library_to(p: &std::path::Path, t: &[Template], e: &[EvalSet]) -> bool {
    if let Err(e) = crate::util::read_or_keep(p, is_library) {
        crate::crash::log(crate::crash::Level::Warn, &e);
        return false;
    }
    let j = obj! { "format" => "modeldive-promptlib-1", "templates" => Json::Array(t.iter().map(Template::to_json).collect()), "evals" => Json::Array(e.iter().map(EvalSet::to_json).collect()) };
    modeldive_core::map::atomic_write(p, j.to_pretty().as_bytes()).is_ok()
}

// ---------------------------------------------------------------------------------------------
// Running variants

/// One answer of a variant to one case.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Answer {
    pub text: String,
    pub tokens: Tokens,
    pub seconds: f64,
    pub score: f64,
    pub error: Option<String>,
}

/// Ask a hosted provider once without tools (non-streaming), with token counts.
pub fn ask_hosted(p: &crate::settings::Provider, key: &str, system: &str, user: &str, max_tokens: i64) -> Result<(String, Tokens), String> {
    use crate::settings::ApiKind;
    let model = if p.model.is_empty() && p.kind == ApiKind::Anthropic { "claude-sonnet-5-6".to_string() } else { p.model.clone() };
    let base = p.base_url.trim_end_matches('/');
    let (req, anthropic) = if p.kind == ApiKind::Anthropic {
        let mut body = obj! { "model" => model.clone(), "max_tokens" => max_tokens, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => user }]) };
        if !system.trim().is_empty() {
            body.insert("system", system);
        }
        (crate::net::Request::post(&format!("{base}/messages"), body.to_compact()).header("x-api-key", key).header("anthropic-version", "2023-06-01").timeout(120), true)
    } else {
        let mut msgs = Vec::new();
        if !system.trim().is_empty() {
            msgs.push(obj! { "role" => "system", "content" => system });
        }
        msgs.push(obj! { "role" => "user", "content" => user });
        let body = obj! { "model" => model.clone(), "max_tokens" => max_tokens, "messages" => Json::Array(msgs) };
        let mut r = crate::net::Request::post(&format!("{base}/chat/completions"), body.to_compact()).timeout(120);
        if !key.is_empty() {
            r = r.header("Authorization", &format!("Bearer {key}"));
        }
        (r, false)
    };
    let (status, text) = crate::net::send(&req)?;
    let j = Json::parse(&text).map_err(|_| format!("HTTP {status}: {}", super::clip(&text, 200)))?;
    if status != 200 {
        return Err(format!("HTTP {status}: {}", j.at(&["error", "message"]).and_then(Json::as_str).unwrap_or(&super::clip(&text, 200))));
    }
    let gi = |path: &[&str]| j.at(path).and_then(Json::as_i64).unwrap_or(0);
    if anthropic {
        let out = j.get("content").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|b| b.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join("");
        let t = Tokens { input: gi(&["usage", "input_tokens"]), output: gi(&["usage", "output_tokens"]), cache_write: gi(&["usage", "cache_creation_input_tokens"]), cache_read: gi(&["usage", "cache_read_input_tokens"]) };
        Ok((out, t))
    } else {
        let out = j.at(&["choices"]).and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.at(&["message", "content"])).and_then(Json::as_str).unwrap_or("").to_string();
        let cached = gi(&["usage", "prompt_tokens_details", "cached_tokens"]);
        Ok((out, Tokens { input: gi(&["usage", "prompt_tokens"]) - cached, output: gi(&["usage", "completion_tokens"]), cache_write: 0, cache_read: cached }))
    }
}

fn local_ids(e: &crate::Engine, parts: &[(String, String)]) -> Vec<u32> {
    let messages: Vec<modeldive_engine::template::Message> = parts.iter().map(|(n, t)| modeldive_engine::template::Message { role: if n == "system" { "system".into() } else { "user".into() }, content: t.clone() }).collect();
    // Several user parts are joined into one turn.
    let mut merged: Vec<modeldive_engine::template::Message> = Vec::new();
    for m in messages {
        match merged.last_mut() {
            Some(l) if l.role == m.role && m.role == "user" => {
                l.content.push_str("\n\n");
                l.content.push_str(&m.content);
            }
            _ => merged.push(m),
        }
    }
    crate::views::run::prompt(e, &merged, false)
}

/// Answer with the open model (greedy, up to `max_new` tokens).
pub fn ask_local(e: &crate::Engine, parts: &[(String, String)], max_new: usize, cancel: &dyn Fn() -> bool) -> Result<(String, Tokens), String> {
    use modeldive_engine::inspect::{Flow, Sampling, Session};
    let ids = local_ids(e, parts);
    let stop = crate::views::run::stop_tokens(e);
    let mut s = Session::new(&e.model);
    let mut out = Vec::new();
    s.generate(&ids, &Sampling::greedy(), max_new, &stop, |st| {
        if stop.contains(&st.token) || cancel() {
            return Flow::Stop;
        }
        out.push(st.token);
        Flow::Continue
    })
    .map_err(|x| x.to_string())?;
    Ok((e.tokenizer.decode(&out, true), Tokens { input: ids.len() as i64, output: out.len() as i64, cache_write: 0, cache_read: 0 }))
}

/// Log-probability (nats) the open model gives `answer` after the prompt.
pub fn answer_logprob(e: &crate::Engine, parts: &[(String, String)], answer: &[u32]) -> Result<f64, String> {
    use modeldive_engine::inspect::Session;
    let ids = local_ids(e, parts);
    let mut s = Session::new(&e.model);
    let mut logits = s.feed(&ids).map_err(|x| x.to_string())?;
    let mut lp = 0.0;
    for &tok in answer {
        let m = logits.iter().cloned().fold(f32::MIN, f32::max);
        let z: f64 = logits.iter().map(|&x| ((x - m) as f64).exp()).sum();
        lp += (logits.get(tok as usize).copied().unwrap_or(m) - m) as f64 - z.ln();
        logits = s.feed(&[tok]).map_err(|x| x.to_string())?;
    }
    Ok(lp)
}

/// How much each prompt part supports the open model's answer: the drop in the answer's
/// log-probability when that part is left out (nats; larger = the answer leans on it more).
/// Also gives per-token measured part sizes from the model's tokenizer.
pub fn attribute(e: &crate::Engine, parts: &[(String, String)], answer: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<(String, f64, usize)>, String> {
    let ans = e.tokenizer.encode_bare(answer);
    let ans: Vec<u32> = ans.into_iter().take(48).collect();
    if ans.is_empty() {
        return Err("the answer is empty".into());
    }
    let full = answer_logprob(e, parts, &ans)?;
    let mut out = Vec::new();
    for i in 0..parts.len() {
        if cancel() {
            return Err("cancelled".into());
        }
        let rest: Vec<(String, String)> = parts.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, p)| p.clone()).collect();
        let lp = if rest.is_empty() { full } else { answer_logprob(e, &rest, &ans)? };
        out.push((parts[i].0.clone(), full - lp, e.tokenizer.encode_bare(&parts[i].1).len()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_follows_the_cache_prefix() {
        let parts = vec![("tools".to_string(), "a".repeat(4000)), ("system".to_string(), "b".repeat(400)), ("user".to_string(), "c".repeat(40))];
        let t = Tokens { input: 10, output: 5, cache_write: 100, cache_read: 1000 };
        let p = split(&parts, &t, None);
        let sum: f64 = p.iter().map(|x| x.tokens).sum();
        assert!((sum - 1110.0).abs() < 1e-6);
        assert!((p[0].cached - p[0].tokens).abs() < 1e-6, "tools fully cached");
        let cached: f64 = p.iter().map(|x| x.cached).sum();
        let written: f64 = p.iter().map(|x| x.written).sum();
        assert!((cached - 1000.0).abs() < 1e-6 && (written - 100.0).abs() < 1e-6);
        assert!(p[2].cached < p[2].tokens);
    }

    #[test]
    fn diffs_and_checks() {
        let d = diff("the cat sat on the mat", "the dog sat on a mat");
        assert!(d.iter().any(|x| x.0 == Op::Removed && x.1.contains("cat")));
        assert!(d.iter().any(|x| x.0 == Op::Added && x.1.contains("dog")));
        assert!(similarity("a b c", "a b c") > 0.99);
        assert!(check("Paris is the capital.", "contains:paris"));
        assert!(!check("Paris is the capital.", "max_words:2"));
        assert!(check("{\"a\":1}", "json"));
        assert!(check("no", "not:yes"));
        let c = Case { input: "q".into(), expect: vec!["contains:144".into(), "max_words:3".into()] };
        assert!((score("It is 144 for sure", &c) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn a_damaged_library_is_kept() {
        let dir = std::env::temp_dir().join(format!("modeldive-library-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("library.json");
        let (t, e) = starters();
        assert!(save_library_to(&p, &t[..1], &e));
        assert_eq!(load_library_from(&p).0.len(), 1);
        std::fs::write(&p, "{\"templates\":[").unwrap();
        assert_eq!(load_library_from(&p).0.len(), t.len(), "the starters in its place");
        assert!(save_library_to(&p, &t, &e));
        let bad: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("library.json.bad-")).collect();
        assert_eq!((bad.len(), std::fs::read_to_string(bad[0].path()).unwrap().as_str()), (1, "{\"templates\":["));
        // Nothing is written where no copy can be made.
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        assert!(!save_library_to(&p, &t, &e) && p.is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn templates_keep_versions() {
        let mut t = starters().0.remove(0);
        assert_eq!(t.version(), 1);
        assert!(!t.update(&t.system.clone(), &t.user.clone()));
        assert!(t.update("Be terse.", "{input}"));
        assert_eq!(t.version(), 2);
        let back = Template::from_json(&Json::parse(&t.to_json().to_compact()).unwrap());
        assert_eq!(back, t);
        assert_eq!(t.parts("hi")[1].1, "hi");
    }
}
