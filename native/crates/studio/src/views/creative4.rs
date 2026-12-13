//! Creative features, round four (ROADMAP F): Guided investigations (F42), Explain this screen
//! for any audience (F43) and Paper mode (F44).
//!
//! - Explain this screen reads another view's own description, what it shows now (its context,
//!   the text the assistant reads) and the glossary words in them, and writes them for a
//!   newcomer, a student or an expert. It is put together from those sources, not generated, so
//!   it never says anything the view does not; the "Ask the assistant" button hands the same
//!   material to a language model for a freer explanation.
//! - Guided investigations are fixed recipes of catalog calls (the same calls the API, MCP and
//!   the assistant make), run one after another with each step's answer shown as it arrives.
//! - Paper mode turns the results history into a methods-and-results section (Markdown or
//!   LaTeX), each number traceable to a recorded run.

use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{ActionSpec, Section, View};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::Ctx;

// ---------------------------------------------------------------------------------------------
// F43 Explain this screen

/// Who the explanation is for.
pub const AUDIENCES: [&str; 3] = [mark("Newcomer"), mark("Student"), mark("Expert")];
/// The same, as the catalog names them.
pub const AUDIENCE_KEYS: [&str; 3] = ["newcomer", "student", "expert"];

/// One explanation of a view.
#[derive(Clone, Debug, Default)]
pub struct Explanation {
    pub view: String,
    pub audience: usize,
    /// What the view is for (its description, translated).
    pub what: String,
    /// Glossary words in the view's description and context: (word, what it means, formula).
    pub terms: Vec<(String, String, String)>,
    /// What the view shows now (its context; shortened for a student, absent for a newcomer).
    pub now: String,
    /// What can be done there (action labels, translated; experts also see the capability names).
    pub actions: Vec<String>,
}

/// The first `n` sentences of a text.
fn sentences(s: &str, n: usize) -> String {
    let mut out = String::new();
    let mut count = 0;
    for (i, c) in s.char_indices() {
        if matches!(c, '.' | '!' | '?') && s[i + 1..].starts_with(' ') {
            count += 1;
            if count == n {
                out = s[..=i].to_string();
                break;
            }
        }
    }
    if out.is_empty() {
        s.to_string()
    } else {
        out
    }
}

/// Explain `view` (showing `context` now) for an audience: 0 newcomer, 1 student, 2 expert.
pub fn explain(view: &dyn View, context: &str, audience: usize) -> Explanation {
    let audience = audience.min(2);
    let hint = view.hint();
    let mut ids: Vec<&'static str> = Vec::new();
    for (_, t) in crate::glossary::find_terms(hint).into_iter().chain(crate::glossary::find_terms(context)) {
        if !ids.contains(&t) {
            ids.push(t);
        }
    }
    let most = [4, 6, 8][audience];
    let terms = ids
        .iter()
        .filter_map(|i| crate::glossary::get(i))
        .take(most)
        .map(|t| {
            let text = match audience {
                0 => tr_dyn(t.short),
                1 => format!("{} {}", tr_dyn(t.short), tr_dyn(t.long)),
                _ => tr_dyn(t.long),
            };
            (crate::glossary::name(t), text, if audience == 0 { String::new() } else { t.formula.to_string() })
        })
        .collect();
    let now = match audience {
        0 => String::new(),
        1 => sentences(context, 3),
        _ => context.to_string(),
    };
    let slug = crate::catalog::slug(view.name());
    let actions = view.actions().iter().map(|a| if audience == 2 { format!("{} (view.{slug}.{})", tr_dyn(a.label), a.name) } else { tr_dyn(a.label) }).collect();
    Explanation { view: view.name().to_string(), audience, what: tr_dyn(hint), terms, now, actions }
}

impl Explanation {
    pub fn to_json(&self) -> Json {
        obj! {
            "view" => self.view.clone(), "audience" => AUDIENCE_KEYS[self.audience], "what" => self.what.clone(),
            "terms" => Json::Array(self.terms.iter().map(|(n, t, f)| obj! { "term" => n.clone(), "meaning" => t.clone(), "formula" => f.clone() }).collect()),
            "now" => self.now.clone(), "actions" => Json::Array(self.actions.iter().map(|a| Json::from(a.as_str())).collect()), "text" => self.text(),
        }
    }
    /// The whole explanation as plain text.
    pub fn text(&self) -> String {
        let mut s = format!("{}: {}\n", tr_dyn(&self.view), self.what);
        for (n, t, f) in &self.terms {
            s += &format!("\n• {n}: {t}{}", if f.is_empty() { String::new() } else { format!("  [{f}]") });
        }
        if !self.now.is_empty() {
            s += &format!("\n\n{}: {}", tr("On the screen now"), self.now);
        }
        if !self.actions.is_empty() {
            s += &format!("\n\n{}: {}", tr("What you can do here"), self.actions.join("; "));
        }
        s
    }
}

#[derive(Default)]
pub struct Explain {
    /// The view explained (English name; empty = the one shown before this one).
    target: String,
    audience: usize,
    synced_exp: Option<crate::settings::Experience>,
    /// Latest accepted answer from the catalog (`views.explain`).
    answer: Option<Result<Json, String>>,
    /// Cancellable background lookup tagged with a monotonic `request_id`.
    job: Option<crate::jobs::Job<(u64, Result<Json, String>)>>,
    request_id: u64,
    asked: Option<(String, usize)>,
    asked_at: Option<std::time::Instant>,
    /// Progressive disclosure toggle for Newcomer capability grid.
    show_all_actions: bool,
}

impl Explain {
    /// Switch the explained view cleanly without flicker.
    fn pick_target(&mut self, view: String) {
        if self.target == view && self.answer.is_some() {
            return;
        }
        self.target = view;
        self.show_all_actions = false;
        self.request_id = self.request_id.wrapping_add(1);
        self.job = None;
        self.answer = None;
        self.asked = None;
    }

    /// Poll the background catalog job, discarding stale responses after a reset/target switch.
    fn poll_job(&mut self) {
        if let Some(j) = self.job.as_mut() {
            if let Some(done) = j.done() {
                match done {
                    Ok((id, res)) if *id == self.request_id => {
                        self.answer = Some(res.clone());
                    }
                    Ok(_) => {}
                    Err(e) => {
                        self.answer = Some(Err(e.clone()));
                    }
                }
                self.job = None;
            }
        }
    }

    /// Ask the catalog for the explanation (again every 3 s, so it follows a running view).
    fn request(&mut self, ctx: &Ctx) {
        self.poll_job();
        let key = (self.target.clone(), self.audience);
        let stale = self.asked_at.is_none_or(|t| t.elapsed().as_secs_f64() > 3.0);
        if self.job.is_some() || (self.asked.as_ref() == Some(&key) && !stale) {
            return;
        }
        let Some(h) = ctx.api.clone() else {
            return;
        };
        let mut args = obj! { "audience" => AUDIENCE_KEYS[self.audience] };
        if !self.target.is_empty() {
            args.insert("view", self.target.clone());
        }
        self.request_id = self.request_id.wrapping_add(1);
        let req_id = self.request_id;
        self.asked = Some(key);
        self.asked_at = Some(std::time::Instant::now());
        self.job = Some(
            crate::jobs::Job::spawn(move |p| {
                let r = h
                    .call_wait("views.explain", args, "explain", std::time::Duration::from_secs(20), &mut |_, _| !p.cancelled())
                    .map(|v| v.json)
                    .map_err(|e| e.message);
                Ok((req_id, r))
            })
            .named(&tr("Reading the screen")),
        );
    }
}

/// Semantic accent color per view group so every explained screen has clear visual identity.
fn explain_group_color(group: &str, fallback: Color, dark: bool) -> Color {
    match group {
        "Learn" => {
            if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }
        }
        "Inspect" => {
            if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) }
        }
        "Run" => {
            if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }
        }
        "Data & Bio" => {
            if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }
        }
        "Convert" => {
            if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }
        }
        "Build" => {
            if dark { Color::hex(0xc084fc) } else { Color::hex(0x7c3aed) }
        }
        "Train" => {
            if dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) }
        }
        "Evaluate" => {
            if dark { Color::hex(0x38bdf8) } else { Color::hex(0x0284c7) }
        }
        _ => fallback,
    }
}

/// UTF-8 safe single-line ellipsis for quick-pick chips and action labels.
fn explain_ellipsize(ui: &mut Ui, s: &str, max_w: f32, size: f32, font: Font) -> String {
    if s.is_empty() || max_w <= 8.0 {
        return String::new();
    }
    if ui.text_width(s, size, font) <= max_w {
        return s.to_string();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let byte_end = if mid < chars.len() { chars[mid].0 } else { s.len() };
        let cand = format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'));
        if ui.text_width(&cand, size, font) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return "…".to_string();
    }
    let byte_end = if lo < chars.len() { chars[lo].0 } else { s.len() };
    format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'))
}

/// Strip light inline Markdown emphasis (`**bold**`, `` `code` ``) for crisp card paragraphs.
fn clean_md(s: &str) -> String {
    s.replace("**", "").replace('`', "")
}

/// Extract curated walkthrough steps + optional tip callout from `components::help::view_guide`.
fn parse_guide_steps(md: &str) -> (Vec<String>, Option<String>) {
    let mut steps = Vec::new();
    let mut tip = None;
    for raw in md.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("### ") {
            continue;
        }
        if let Some(q) = line.strip_prefix("> ") {
            tip = Some(clean_md(q.trim()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("- ") {
            steps.push(clean_md(rest.trim()));
            continue;
        }
        if let Some((num, rest)) = line.split_once(". ") {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                steps.push(clean_md(rest.trim()));
            }
        }
    }
    (steps, tip)
}

/// Split an expert action string `"Label (view.slug.cmd)"` into `(label, Some("view.slug.cmd"))`.
fn split_action_cap(s: &str) -> (&str, Option<&str>) {
    if let Some(idx) = s.rfind(" (view.") {
        if let Some(inner) = s[idx + 2..].strip_suffix(')') {
            return (&s[..idx], Some(inner));
        }
    }
    (s, None)
}

/// Curated plain-English concept cards when a screen's short description has no ML glossary match.
fn fallback_concepts(view: &str, audience: usize) -> Vec<(String, String, String)> {
    let show_formula = audience > 0;
    let items: &[(&str, &str, &str)] = match view {
        "Algorithms" => &[
            ("Time Complexity", "How fast the number of operations grows as input size n increases — compare empirical measurements against theoretical curves.", "T(n) = c · f(n)"),
            ("Space Complexity", "Extra working memory needed beyond the input itself, from O(1) in-place sorts to O(n) buffer-based merges.", "S(n) = O(extra)"),
            ("Algorithm Race", "Runs every algorithm for the same problem on the exact same input side by side so you can watch efficiency differences live.", ""),
        ],
        "Tutorial" => &[
            ("Token", "The sub-word pieces a language model reads and predicts — one common word is usually one token.", "text → [t₁, t₂, …, tₙ]"),
            ("Logits & Probabilities", "Raw confidence scores converted by softmax into next-word probabilities that sum to 100%.", "pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)"),
            ("Attention", "How each word looks back at earlier words to gather context before deciding what comes next.", "softmax(Q Kᵀ / √d) V"),
        ],
        "Bioinformatics" => &[
            ("pLDDT Confidence", "Per-residue structural confidence from 0–100: above 90 is very high accuracy; below 50 often indicates flexible or disordered regions.", "pLDDT ∈ [0, 100]"),
            ("PAE (Aligned Error)", "Predicted distance error in Ångströms between pairs of residues — dark blocks reveal rigid domains that move together.", "PAE(i, j) [Å]"),
            ("TM-score & RMSD", "Structural similarity metrics comparing predicted folds against experimental PDB structures (TM-score > 0.5 indicates the same fold).", "TM ∈ (0, 1]"),
        ],
        "Datasets" | "Datasets 3-D" => &[
            ("Token Length Distribution", "How many tokens each example uses — spots truncated prompts and outlier records before fine-tuning.", ""),
            ("Deduplication", "Finds exact and near-duplicate rows so models generalise instead of memorising repeated training examples.", ""),
            ("Embedding Space", "Projects text examples into 2-D/3-D coordinates so similar topics cluster visually.", "cos(u, v) = (u·v)/(‖u‖‖v‖)"),
        ],
        "Hardware" => &[
            ("VRAM & Unified Memory", "Fast GPU memory that holds model weights and KV-cache; determines which model sizes run at full speed locally.", ""),
            ("Quantisation Preset", "Compressing 16-bit weights to 4-bit or 8-bit (`Q4_K_M`, `Q8_0`) cuts RAM by 2–4× with minimal quality loss.", "RAM ≈ params × bits / 8"),
            ("Memory Bandwidth", "How fast weights stream into compute cores each token — usually the main factor controlling tokens per second.", "tok/s ≈ BW / model_bytes"),
        ],
        "Convert" => &[
            ("GGUF & MLX", "Portable local weight formats optimised for fast CPU/GPU and Apple Silicon inference with zero cloud dependencies.", ""),
            ("Importance Matrix (imatrix)", "Calibration statistics that protect the most sensitive weights during low-bit quantisation.", ""),
            ("Streaming Conversion", "Converts tensor by tensor directly from disk so models larger than system RAM convert cleanly.", ""),
        ],
        "Architecture map" | "Architecture" => &[
            ("Layer Stack", "Repeated blocks of self-attention and feed-forward (MLP) layers that transform token embeddings into predictions.", ""),
            ("Tensor Shape", "The exact dimensions of each weight matrix — reveals hidden width, head count, and vocabulary size.", "W ∈ ℝ^(d_out × d_in)"),
            ("Skip (Residual) Stream", "The highway running from input to output that every layer reads from and writes updates into.", "xₗ₊₁ = xₗ + fₗ(xₗ)"),
        ],
        "Model zoo" => &[
            ("Parameter Count", "Total learned numbers in a model (e.g. 0.5B to 70B) — larger models hold more knowledge but need more RAM.", ""),
            ("Hardware Fit Check", "Compares each model's quantised memory footprint against your machine's real available RAM and GPU memory.", ""),
            ("Open Weights", "Models downloaded directly from Hugging Face to run, inspect, and fine-tune 100% locally.", ""),
        ],
        _ => &[
            ("Zero-Setup Local Execution", "Every inspection, animation, and inference step runs natively on your machine with full privacy.", ""),
            ("Live Screen Context", "Click Ask AI anytime to discuss what is currently visible on this screen with real measured numbers.", ""),
            ("Simple & Advanced Modes", "Toggle the top-bar layout switch anytime to stay focused on essentials or unlock all 92 pro tools.", ""),
        ],
    };
    items
        .iter()
        .map(|&(name, meaning, formula)| {
            (
                tr_dyn(name),
                tr_dyn(meaning),
                if show_formula { formula.to_string() } else { String::new() },
            )
        })
        .collect()
}

/// Curated related views for effortless cross-screen discovery in the "Explore next" stack.
fn related_views_for(view: &str, available: &[&'static str]) -> Vec<&'static str> {
    let preferred: &[&str] = match view {
        "Algorithms" => &["Tutorial", "Math", "Bioinformatics", "Architecture map"],
        "Tutorial" => &["Algorithms", "Architecture map", "Model zoo", "Math"],
        "Architecture map" | "Architecture" => &["Math", "Overview", "Convert", "Design"],
        "Math" => &["Architecture map", "Algorithms", "Tutorial", "Logit lens"],
        "Bioinformatics" => &["Datasets", "Algorithms", "Math", "Hardware"],
        "Datasets" | "Datasets 3-D" => &["Train", "Bioinformatics", "Tutorial", "Model zoo"],
        "Hardware" => &["Convert", "Model zoo", "Overview", "Serve"],
        "Convert" => &["Hardware", "Model zoo", "Architecture map", "Overview"],
        "Design" => &["Architecture map", "Train", "Math", "Convert"],
        "Train" => &["Datasets", "Design", "Hardware", "Convert"],
        "Model zoo" => &["Hardware", "Convert", "Tutorial", "Algorithms"],
        "Overview" => &["Live", "Chat", "Attention", "Logit lens"],
        "Live" | "Chat" => &["Attention", "Logit lens", "Attribution", "Steering"],
        "Attention" | "Heads" => &["Logit lens", "Patching", "Attribution", "3-D world"],
        _ => &["Tutorial", "Algorithms", "Architecture map", "Math", "Bioinformatics", "Model zoo"],
    };
    let mut out = Vec::new();
    for &p in preferred {
        if p != view && available.contains(&p) && !out.contains(&p) {
            out.push(p);
            if out.len() == 3 {
                break;
            }
        }
    }
    for &a in available {
        if out.len() >= 3 {
            break;
        }
        if a != view && !out.contains(&a) {
            out.push(a);
        }
    }
    out
}

/// Immediate synchronous explanation built from `views::meta()` + `glossary` so frame 1 never blanks.
fn sync_fallback_explanation(view_name: &str, audience: usize) -> (String, Vec<(String, String, String)>, Vec<String>) {
    let audience = audience.min(2);
    let Some(m) = super::meta().iter().find(|m| m.name.eq_ignore_ascii_case(view_name)) else {
        return (String::new(), Vec::new(), Vec::new());
    };
    let what = tr_dyn(m.hint);
    let mut ids: Vec<&'static str> = Vec::new();
    for (_, t) in crate::glossary::find_terms(m.hint) {
        if !ids.contains(&t) {
            ids.push(t);
        }
    }
    let most = [4, 6, 8][audience];
    let terms = ids
        .iter()
        .filter_map(|i| crate::glossary::get(i))
        .take(most)
        .map(|t| {
            let text = match audience {
                0 => tr_dyn(t.short),
                1 => format!("{} {}", tr_dyn(t.short), tr_dyn(t.long)),
                _ => tr_dyn(t.long),
            };
            (crate::glossary::name(t), text, if audience == 0 { String::new() } else { t.formula.to_string() })
        })
        .collect();
    let actions = m
        .actions
        .iter()
        .map(|&(name, label)| {
            if audience == 2 {
                format!("{} (view.{}.{})", tr_dyn(label), m.slug, name)
            } else {
                tr_dyn(label)
            }
        })
        .collect();
    (what, terms, actions)
}

/// Draw a crisp directional chevron inside `r` (`›` in LTR, `‹` in RTL).
fn draw_explain_chevron(c: &mut modeldive_ui::canvas::Canvas, r: Rect, col: Color, rtl: bool) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let dir = if rtl { -1.0 } else { 1.0 };
    c.polyline(
        &[(cx - 1.8 * dir, cy - 3.6), (cx + 2.0 * dir, cy), (cx - 1.8 * dir, cy + 3.6)],
        1.4,
        col,
    );
}

impl View for Explain {
    fn name(&self) -> &'static str {
        mark("Explain this screen")
    }
    fn group(&self) -> &'static str {
        "Learn"
    }
    fn hint(&self) -> &'static str {
        mark("Any screen of the app explained for a newcomer, a student or an expert, from what the screen itself says and shows")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn reset(&mut self) {
        self.request_id = self.request_id.wrapping_add(1);
        self.job = None;
        self.answer = None;
        self.asked = None;
        self.asked_at = None;
        self.show_all_actions = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.answer {
            Some(Ok(j)) => format!("Explain this screen ({}): {}", AUDIENCE_KEYS[self.audience], j.get("text").and_then(Json::as_str).unwrap_or("")),
            Some(Err(e)) => format!("Explain this screen: {e}"),
            None => "Explain this screen: ready to explain any view.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        self.answer.as_ref().and_then(|r| r.as_ref().ok()).cloned().unwrap_or(Json::Null)
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![ActionSpec::new("explain", mark("Explain a screen"), "Explain a view for an audience, from its own description, what it shows now and the glossary words in them (the app-level call views.explain does the same without switching here).")
            .str("view", "View name, e.g. Attention (default: the view shown before this one).")
            .choice("audience", "Who it is for.", &AUDIENCE_KEYS)]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "explain" {
            return None;
        }
        if let Some(v) = args.get("view").and_then(Json::as_str) {
            self.target = v.to_string();
            self.show_all_actions = false;
        }
        if let Some(a) = args.get("audience").and_then(Json::as_str).and_then(|a| AUDIENCE_KEYS.iter().position(|k| *k == a)) {
            self.audience = a;
        }
        self.request_id = self.request_id.wrapping_add(1);
        self.job = None;
        self.asked = None;
        Some(format!("explaining {} for a {}", if self.target.is_empty() { "the previous view" } else { &self.target }, AUDIENCE_KEYS[self.audience]))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if self.synced_exp != Some(ctx.settings.experience) {
            self.synced_exp = Some(ctx.settings.experience);
            self.audience = ctx.settings.experience.explain_audience();
            self.asked = None;
        }
        let r = super::header(
            ui,
            r,
            &tr("Explain this screen"),
            &tr("Interactive walkthroughs, core concepts, and quick steps for every ModelDive screen — tailored to your level."),
        );
        if let Ok(v) = std::env::var("MODELDIVE_EXPLAIN") {
            if self.target.is_empty() {
                self.target = v;
            }
        }
        self.request(ctx);
        if self.job.is_some() {
            ui.state.animating = true;
        }
        let answer = self.answer.clone();
        // Available views (excluding Explain itself) + smart welcoming fallback when empty.
        let mut names: Vec<&'static str> = ctx.views_here.iter().copied().filter(|n| *n != "Explain this screen").collect();
        if names.is_empty() {
            names = super::meta()
                .iter()
                .filter(|m| m.name != "Explain this screen" && (ctx.model.is_some() || m.works_without_model))
                .map(|m| m.name)
                .collect();
        }
        let default_view = if ctx.model.is_some() {
            if names.contains(&"Overview") { "Overview" } else { names.first().copied().unwrap_or("Tutorial") }
        } else if names.contains(&"Tutorial") {
            "Tutorial"
        } else if names.contains(&"Algorithms") {
            "Algorithms"
        } else {
            names.first().copied().unwrap_or("Tutorial")
        };
        let shown = answer
            .as_ref()
            .and_then(|a| a.as_ref().ok())
            .and_then(|j| j.get("view").and_then(Json::as_str))
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| if self.target.is_empty() { default_view.to_string() } else { self.target.clone() });
        if !shown.is_empty() && !names.iter().any(|n| *n == shown) {
            if let Some(m) = super::meta().iter().find(|m| m.name == shown) {
                names.insert(0, m.name);
            }
        }
        let options: Vec<String> = names.iter().map(|n| tr_dyn(crate::shell::sidebar::display_name(n))).collect();
        let chosen = names.iter().position(|n| *n == shown).unwrap_or(0);

        // 1) Controls bar: Screen selector dropdown + Audience segmented control + Ask AI button.
        let mut y = r.y;
        let ask = format!("✦ {}", tr("Ask the assistant"));
        let bw = super::button_width(ui, &ask, 134.0);
        let seg_w = crate::components::segmented_width(ui, &AUDIENCES).clamp(210.0, 300.0);
        let dw = (r.w * 0.34).clamp(160.0, 290.0);
        let mut picked_view: Option<String> = None;
        let ask_r = if dw + 12.0 + seg_w + 12.0 + bw <= r.w {
            if !options.is_empty() {
                if let Some(i) = crate::components::act::dropdown(ui, "explain", id("explain-view"), ui.at(r, 0.0, dw, y, 30.0), &options, chosen) {
                    picked_view = Some(names[i].to_string());
                }
            }
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, dw + 12.0, seg_w, y, 30.0), &AUDIENCES, self.audience) {
                if i != self.audience {
                    self.audience = i;
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            let ar = ui.at(r, r.w - bw, bw, y, 30.0);
            y += 40.0;
            ar
        } else {
            let row1_dw = (r.w - bw - 10.0).max(120.0);
            if !options.is_empty() {
                if let Some(i) = crate::components::act::dropdown(ui, "explain", id("explain-view"), ui.at(r, 0.0, row1_dw, y, 30.0), &options, chosen) {
                    picked_view = Some(names[i].to_string());
                }
            }
            let ar = ui.at(r, r.w - bw, bw.min(r.w), y, 30.0);
            y += 38.0;
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, 0.0, seg_w.min(r.w), y, 30.0), &AUDIENCES, self.audience) {
                if i != self.audience {
                    self.audience = i;
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            y += 38.0;
            ar
        };

        // 2) Single-line scrollable Quick-Pick Screen Strip with native view icons.
        let featured: &[&str] = if ctx.model.is_some() {
            &["Overview", "Live", "Chat", "Attention", "Logit lens", "Architecture map", "Math", "Algorithms", "Tutorial", "Convert"]
        } else {
            &["Tutorial", "Algorithms", "Architecture map", "Math", "Datasets", "Bioinformatics", "Convert", "Design", "Train", "Hardware", "Model zoo"]
        };
        let mut quick_views: Vec<&'static str> = Vec::new();
        for &fv in featured {
            if let Some(&n) = names.iter().find(|&&n| n == fv) {
                quick_views.push(n);
            }
        }
        if let Some(&cur) = names.iter().find(|&&n| n == shown) {
            if !quick_views.contains(&cur) {
                quick_views.insert(0, cur);
            }
        }
        if quick_views.is_empty() {
            quick_views.extend(names.iter().take(10).copied());
        }
        if !quick_views.is_empty() {
            let chip_meta: Vec<(&'static str, String, Color, f32)> = quick_views
                .iter()
                .map(|&vn| {
                    let lbl = tr_dyn(crate::shell::sidebar::display_name(vn));
                    let grp = super::meta().iter().find(|m| m.name == vn).map(|m| m.group).unwrap_or("Learn");
                    let col = explain_group_color(grp, t.series, t.dark);
                    let f = if vn == shown { Font::Bold } else { Font::Medium };
                    let w = (ui.text_width(&lbl, 11.5, f) + 44.0).min(215.0);
                    (vn, lbl, col, w)
                })
                .collect();
            let total_w: f32 = chip_meta.iter().map(|c| c.3).sum::<f32>() + (chip_meta.len().saturating_sub(1)) as f32 * 7.0;
            let strip_r = Rect::new(r.x, y, r.w, 30.0);
            crate::components::hstrip(ui, id("explain-quick-views"), strip_r, total_w, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (vn, lbl, col, w) in &chip_meta {
                    let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 28.0);
                    let on = *vn == shown;
                    let hov = ui.hover(cr);
                    let bg = if on {
                        col.with_alpha(if t.dark { 0.24 } else { 0.13 })
                    } else if hov {
                        t.surface.mix(*col, if t.dark { 0.12 } else { 0.06 })
                    } else {
                        t.surface
                    };
                    let bd = if on {
                        col.with_alpha(if t.dark { 0.72 } else { 0.56 })
                    } else if hov {
                        col.with_alpha(0.40)
                    } else {
                        t.border.with_alpha(if t.dark { 0.52 } else { 0.72 })
                    };
                    ui.canvas.fill_round_rect(cr, 8.0, bg);
                    ui.canvas.stroke_round_rect(cr, 8.0, if on { 1.25 } else { 1.0 }, bd);
                    let ic_r = ui.at(cr, 8.0, 14.0, cr.y + (cr.h - 14.0) * 0.5, 14.0);
                    crate::shell::icons::draw_for_view(ui, vn, ic_r, if on || hov { *col } else { t.muted });
                    let tw = (cr.w - 32.0).max(16.0);
                    let txt = explain_ellipsize(ui, lbl, tw, 11.5, Font::Medium);
                    ui.label(
                        ui.at(cr, 26.0, tw, cr.y + 1.0, cr.h - 2.0),
                        &txt,
                        11.5,
                        if on { Font::Bold } else { Font::Medium },
                        if on { *col } else if hov { t.ink } else { t.ink2 },
                    );
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, lbl, false) {
                        picked_view = Some((*vn).to_string());
                    }
                    ox += *w + 7.0;
                }
            });
            y += 40.0;
        }

        if let Some(err) = answer.as_ref().and_then(|a| a.as_ref().err()) {
            if let Some(v) = picked_view {
                self.pick_target(v);
            }
            return super::error(ui, ui.at(r, 0.0, r.w, y, 80.0), err);
        }

        // Pull live catalog answer when available, or immediate synchronous metadata so frame 1 is never blank.
        let (what, now, raw_terms, actions, full_text) = match answer.as_ref().and_then(|a| a.as_ref().ok()) {
            Some(j) => {
                let what = j.get("what").and_then(Json::as_str).unwrap_or("").to_string();
                let now = j.get("now").and_then(Json::as_str).unwrap_or("").to_string();
                let terms: Vec<(String, String, String)> = j
                    .get("terms")
                    .and_then(Json::as_array)
                    .map(|a| {
                        a.iter()
                            .map(|t| {
                                (
                                    t.get("term").and_then(Json::as_str).unwrap_or("").to_string(),
                                    t.get("meaning").and_then(Json::as_str).unwrap_or("").to_string(),
                                    t.get("formula").and_then(Json::as_str).unwrap_or("").to_string(),
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let actions: Vec<String> = j
                    .get("actions")
                    .and_then(Json::as_array)
                    .map(|a| a.iter().filter_map(Json::as_str).map(String::from).collect())
                    .unwrap_or_default();
                let text = j.get("text").and_then(Json::as_str).unwrap_or("").to_string();
                (what, now, terms, actions, text)
            }
            None => {
                let (what, terms, actions) = sync_fallback_explanation(&shown, self.audience);
                let text = format!("{}: {}", tr_dyn(&shown), what);
                (what, String::new(), terms, actions, text)
            }
        };

        let shown_display = tr_dyn(crate::shell::sidebar::display_name(&shown));
        if crate::components::act::button(ui, "explain", ask_r, &ask, ButtonKind::Normal) {
            ctx.ask_draft = Some((
                trf("Explain the {} screen to a {} in plain words.", &[&shown_display, &tr(AUDIENCES[self.audience]).to_lowercase()]),
                Some((tr("Explain this screen"), full_text.clone())),
            ));
        }

        let vmeta = super::meta().iter().find(|m| m.name == shown);
        let group = vmeta.map(|m| m.group).unwrap_or("Learn");
        let model_free = vmeta.map(|m| m.works_without_model).unwrap_or(true);
        let accent = explain_group_color(group, t.series, t.dark);
        let guide_md = crate::components::help::view_guide(&shown, &what);
        let (steps, tip) = parse_guide_steps(&guide_md);
        let concepts = if raw_terms.is_empty() { fallback_concepts(&shown, self.audience) } else { raw_terms };
        let related = related_views_for(&shown, &names);
        let audience_idx = self.audience;
        let show_all = self.show_all_actions;
        let has_model = ctx.model.is_some();

        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let mut toggle_actions = false;
        let mut open_view: Option<String> = None;
        let mut ask_hero = false;

        ui.scroll(id("explain-scroll"), area, |ui, a| {
            let mut cy = a.y;

            // --- HERO CARD: machined icon + eyebrow pills + title + overview + immediate CTAs ---
            let icon_space = 64.0;
            let text_w = (a.w - icon_space - 36.0).max(160.0);
            let desc_h = ui.paragraph_height(text_w, &what, 13.5, Font::Regular);
            let hero_h = (desc_h + 114.0).max(134.0);
            let hero = Rect::new(a.x, cy, a.w, hero_h);
            // Subtle ambient drop shadow.
            ui.canvas.fill_round_rect(
                Rect::new(hero.x + 1.0, hero.y + 2.0, hero.w - 2.0, hero.h),
                12.0,
                Color::BLACK.with_alpha(if t.dark { 0.28 } else { 0.05 }),
            );
            ui.canvas.fill_round_rect(hero, 12.0, t.surface.mix(accent, if t.dark { 0.09 } else { 0.035 }));
            ui.canvas.stroke_round_rect(hero, 12.0, 1.15, accent.with_alpha(if t.dark { 0.45 } else { 0.34 }));
            // Leading accent stripe.
            let stripe = ui.at(hero, 3.0, 4.0, hero.y + 14.0, hero.h - 28.0);
            ui.canvas.fill_round_rect(stripe, 2.0, accent);

            // 46x46 machined view icon badge.
            let icon_box = ui.at(hero, 18.0, 46.0, hero.y + 18.0, 46.0);
            ui.canvas.fill_round_rect(icon_box, 11.0, accent.with_alpha(if t.dark { 0.24 } else { 0.13 }));
            ui.canvas.stroke_round_rect(icon_box, 11.0, 1.0, accent.with_alpha(if t.dark { 0.46 } else { 0.30 }));
            crate::shell::icons::draw_for_view(ui, &shown, icon_box.inset(10.0), accent);

            // Eyebrow badges row (section + audience level + model availability).
            let tx = 76.0;
            let mut px = tx;
            let py = hero.y + 16.0;
            let grp_lbl = tr_dyn(group).to_uppercase();
            let gw = ui.text_width(&grp_lbl, 9.5, Font::Bold) + 16.0;
            let gr = ui.at(hero, px, gw, py, 19.0);
            ui.canvas.fill_round_rect(gr, 5.0, accent.with_alpha(if t.dark { 0.24 } else { 0.14 }));
            ui.label_center(gr, &grp_lbl, 9.5, Font::Bold, accent);
            px += gw + 7.0;

            let aud_lbl = trf("{} guide", &[&tr(AUDIENCES[audience_idx])]);
            let aw = ui.text_width(&aud_lbl, 10.0, Font::Medium) + 16.0;
            if px + aw <= hero.w - 16.0 {
                let ar = ui.at(hero, px, aw, py, 19.0);
                ui.canvas.fill_round_rect(ar, 5.0, t.wash);
                ui.label_center(ar, &aud_lbl, 10.0, Font::Medium, t.ink2);
                px += aw + 7.0;
            }

            let avail_col = if model_free || has_model {
                if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }
            } else if t.dark {
                Color::hex(0xfbbf24)
            } else {
                Color::hex(0xb45309)
            };
            let avail_lbl = if model_free {
                tr("Ready without a model")
            } else if has_model {
                tr("Connected to open model")
            } else {
                tr("Opens with any model")
            };
            let avw = ui.text_width(&avail_lbl, 10.0, Font::Medium) + 22.0;
            if px + avw <= hero.w - 16.0 {
                let avr = ui.at(hero, px, avw, py, 19.0);
                ui.canvas.fill_round_rect(avr, 5.0, avail_col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
                let dot = ui.at(avr, 7.0, 5.0, avr.y + 7.0, 5.0);
                ui.canvas.fill_circle(dot.x + 2.5, dot.y + 2.5, 2.5, avail_col);
                ui.label(ui.at(avr, 15.0, avw - 20.0, avr.y + 2.0, 15.0), &avail_lbl, 10.0, Font::Medium, avail_col);
            }

            // Hero screen title + overview paragraph.
            ui.label(ui.at(hero, tx, text_w, hero.y + 40.0, 22.0), &shown_display, 17.5, Font::Bold, t.ink);
            ui.paragraph(ui.at(hero, tx, text_w, hero.y + 66.0, desc_h), &what, 13.5, Font::Regular, t.ink2);

            // Immediate Hero CTAs (Open screen + Ask AI).
            let cta_y = hero.bottom() - 40.0;
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let open_lbl = format!("{} {} {arrow}", tr("Open"), shown_display);
            let obw = super::button_width(ui, &open_lbl, 132.0).min(text_w * 0.62);
            if crate::components::act::button(ui, "explain", ui.at(hero, tx, obw, cta_y, 28.0), &open_lbl, ButtonKind::Primary) {
                open_view = Some(shown.clone());
            }
            let hero_ask = format!("✦ {}", tr("Ask AI about this screen"));
            let habw = super::button_width(ui, &hero_ask, 150.0);
            if tx + obw + 10.0 + habw <= hero.w - 16.0
                && ui.button(ui.at(hero, tx + obw + 10.0, habw, cta_y, 28.0), &hero_ask, ButtonKind::Normal)
            {
                ask_hero = true;
            }

            cy += hero.h + 16.0;

            // --- RESPONSIVE BODY: balanced 2-column layout on desktop, 1-column on compact ---
            let two_col = a.w >= 720.0;
            let col_gap = 16.0;
            let (left_x, left_w, right_x, right_w) = if two_col {
                let lw = ((a.w - col_gap) * 0.56).floor();
                let rw = a.w - col_gap - lw;
                if ui.state.rtl {
                    (a.x + rw + col_gap, lw, a.x, rw)
                } else {
                    (a.x, lw, a.x + lw + col_gap, rw)
                }
            } else {
                (a.x, a.w, a.x, a.w)
            };

            // ================= LEFT COLUMN: Quick Start + Capabilities Grid =================
            let mut ly = cy;

            // A) Quick Start walkthrough card (1-2-3 steps + optional Tip callout).
            if !steps.is_empty() {
                ui.label(ui.at(Rect::new(left_x, ly, left_w, 20.0), 0.0, left_w, ly, 20.0), &tr("How to get started"), 13.0, Font::Bold, t.ink);
                ly += 26.0;

                let step_tw = (left_w - 64.0).max(100.0);
                let step_hs: Vec<f32> = steps.iter().map(|s| ui.paragraph_height(step_tw, s, 12.5, Font::Regular).max(20.0)).collect();
                let tip_h = tip.as_deref().map(|tp| ui.paragraph_height((left_w - 48.0).max(100.0), tp, 11.5, Font::Regular) + 24.0).unwrap_or(0.0);
                let card_h = 26.0 + step_hs.iter().map(|h| h + 12.0).sum::<f32>() + if tip_h > 0.0 { tip_h + 6.0 } else { 0.0 };
                let sc = Rect::new(left_x, ly, left_w, card_h);
                ui.card(sc);
                let mut sy = sc.y + 16.0;
                for (i, (step_txt, &sh)) in steps.iter().zip(&step_hs).enumerate() {
                    let badge = ui.at(sc, 16.0, 22.0, sy, 22.0);
                    ui.canvas.fill_circle(badge.x + 11.0, badge.y + 11.0, 11.0, accent.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                    ui.canvas.stroke_circle(badge.x + 11.0, badge.y + 11.0, 10.5, 1.0, accent.with_alpha(0.45));
                    ui.label_center(badge, &(i + 1).to_string(), 11.0, Font::Bold, accent);
                    ui.paragraph(ui.at(sc, 48.0, step_tw, sy + 1.0, sh), step_txt, 12.5, Font::Regular, t.ink);
                    sy += sh + 12.0;
                }
                if let Some(tp) = tip.as_deref() {
                    let tr_w = (left_w - 32.0).max(100.0);
                    let tip_r = Rect::new(sc.x + 16.0, sy + 2.0, tr_w, tip_h - 4.0);
                    ui.canvas.fill_round_rect(tip_r, 8.0, accent.with_alpha(if t.dark { 0.15 } else { 0.075 }));
                    let bar = ui.at(tip_r, 0.0, 3.0, tip_r.y + 5.0, (tip_r.h - 10.0).max(8.0));
                    ui.canvas.fill_round_rect(bar, 1.5, accent);
                    ui.paragraph(
                        ui.at(tip_r, 12.0, (tip_r.w - 20.0).max(80.0), tip_r.y + 8.0, tip_h - 16.0),
                        &format!("✦ {tp}"),
                        11.5,
                        Font::Regular,
                        t.ink2,
                    );
                }
                ly += sc.h + 18.0;
            }

            // B) Capabilities tile grid ("What you can do here") — crisp 2-col cards, calm newcomer cap.
            if !actions.is_empty() {
                let hdr_r = Rect::new(left_x, ly, left_w, 22.0);
                let title_s = tr("What you can do here");
                let htw = ui.text_width(&title_s, 13.0, Font::Bold);
                ui.label(ui.at(hdr_r, 0.0, htw + 6.0, ly, 20.0), &title_s, 13.0, Font::Bold, t.ink);
                let cnt_s = actions.len().to_string();
                let cw = (ui.text_width(&cnt_s, 10.0, Font::Bold) + 14.0).max(24.0);
                let cnt_r = ui.at(hdr_r, htw + 10.0, cw, ly + 1.0, 18.0);
                ui.canvas.fill_round_rect(cnt_r, 9.0, t.wash);
                ui.label_center(cnt_r, &cnt_s, 10.0, Font::Bold, t.muted);
                ly += 28.0;

                let cap_limit = if audience_idx == 0 && !show_all && actions.len() > 6 { 6 } else { actions.len() };
                let visible = &actions[..cap_limit];
                let tile_cols = if left_w >= 380.0 { 2usize } else { 1usize };
                let tile_gap = 8.0;
                let tile_w = (left_w - tile_gap * (tile_cols - 1) as f32) / tile_cols as f32;
                let expert_mode = audience_idx == 2;
                let tile_h = if expert_mode { 52.0 } else { 38.0 };

                for row_chunk in visible.chunks(tile_cols) {
                    let row_r = Rect::new(left_x, ly, left_w, tile_h);
                    for (ci, act_str) in row_chunk.iter().enumerate() {
                        let tx_off = ci as f32 * (tile_w + tile_gap);
                        let tile = ui.at(row_r, tx_off, tile_w, ly, tile_h);
                        ui.canvas.fill_round_rect(tile, 8.0, t.surface);
                        ui.canvas.stroke_round_rect(tile, 8.0, 1.0, t.border.with_alpha(if t.dark { 0.48 } else { 0.68 }));
                        // Leading check/dot emblem.
                        let dot_box = ui.at(tile, 10.0, 18.0, tile.y + (tile.h - 18.0) * 0.5, 18.0);
                        ui.canvas.fill_circle(dot_box.x + 9.0, dot_box.y + 9.0, 8.5, accent.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                        let dcx = dot_box.x + 9.0;
                        let dcy = dot_box.y + 9.0;
                        ui.canvas.polyline(&[(dcx - 3.0, dcy + 0.2), (dcx - 0.8, dcy + 2.4), (dcx + 3.2, dcy - 2.2)], 1.35, accent);

                        let (lbl_part, cap_part) = split_action_cap(act_str);
                        let inner_w = (tile.w - 44.0).max(24.0);
                        if let Some(cap) = cap_part {
                            let ltxt = explain_ellipsize(ui, lbl_part, inner_w, 11.5, Font::Medium);
                            ui.label(ui.at(tile, 35.0, inner_w, tile.y + 8.0, 16.0), &ltxt, 11.5, Font::Medium, t.ink);
                            let ctxt = explain_ellipsize(ui, cap, inner_w, 9.5, Font::Mono);
                            ui.label(ui.at(tile, 35.0, inner_w, tile.y + 27.0, 14.0), &ctxt, 9.5, Font::Mono, t.muted);
                        } else {
                            let ltxt = explain_ellipsize(ui, lbl_part, inner_w, 12.0, Font::Medium);
                            ui.label(ui.at(tile, 35.0, inner_w, tile.y + (tile.h - 16.0) * 0.5, 16.0), &ltxt, 12.0, Font::Medium, t.ink2);
                        }
                    }
                    ly += tile_h + tile_gap;
                }

                if audience_idx == 0 && actions.len() > 6 {
                    let toggle_lbl = if show_all {
                        tr("Show fewer capabilities ▴")
                    } else {
                        trf("Show all {} capabilities ▾", &[&actions.len()])
                    };
                    let tbw = super::button_width(ui, &toggle_lbl, 150.0).min(left_w);
                    if ui.button(ui.at(Rect::new(left_x, ly + 2.0, left_w, 28.0), 0.0, tbw, ly + 2.0, 28.0), &toggle_lbl, ButtonKind::Normal) {
                        toggle_actions = true;
                    }
                    ly += 38.0;
                }
            }

            // ================= RIGHT COLUMN: Key Concepts + Live Snapshot + Explore Next =================
            let mut ry = if two_col { cy } else { ly + 12.0 };

            // A) Key concepts / Words on this screen.
            if !concepts.is_empty() {
                ui.label(ui.at(Rect::new(right_x, ry, right_w, 20.0), 0.0, right_w, ry, 20.0), &tr("Key concepts"), 13.0, Font::Bold, t.ink);
                ry += 26.0;
                let inner_w = (right_w - 28.0).max(100.0);
                for (term, meaning, formula) in &concepts {
                    let mh = ui.paragraph_height(inner_w, meaning, 12.0, Font::Regular);
                    let fh = if formula.is_empty() { 0.0 } else { 26.0 };
                    let ch = 40.0 + mh + fh;
                    let cc = Rect::new(right_x, ry, right_w, ch);
                    ui.card(cc);
                    // Tinted concept header pill.
                    let pill_w = (ui.text_width(term, 11.0, Font::Bold) + 16.0).min(inner_w);
                    let pr = ui.at(cc, 14.0, pill_w, cc.y + 10.0, 20.0);
                    ui.canvas.fill_round_rect(pr, 6.0, accent.with_alpha(if t.dark { 0.22 } else { 0.11 }));
                    let ttxt = explain_ellipsize(ui, term, pill_w - 12.0, 11.0, Font::Bold);
                    ui.label_center(pr, &ttxt, 11.0, Font::Bold, accent);
                    ui.paragraph(ui.at(cc, 14.0, inner_w, cc.y + 34.0, mh), meaning, 12.0, Font::Regular, t.ink2);
                    if !formula.is_empty() {
                        let fr = ui.at(cc, 14.0, inner_w, cc.y + 38.0 + mh, 20.0);
                        ui.canvas.fill_round_rect(fr, 5.0, t.wash);
                        let ftxt = explain_ellipsize(ui, formula, inner_w - 14.0, 11.0, Font::Mono);
                        ui.label(ui.at(fr, 8.0, inner_w - 14.0, fr.y + 2.0, 16.0), &ftxt, 11.0, Font::Mono, t.ink);
                    }
                    ry += cc.h + 10.0;
                }
                ry += 8.0;
            }

            // B) Live telemetry snapshot ("On the screen now").
            if !now.is_empty() {
                let live_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
                let hdr = Rect::new(right_x, ry, right_w, 20.0);
                let dot = ui.at(hdr, 0.0, 8.0, ry + 6.0, 8.0);
                ui.canvas.fill_circle(dot.x + 4.0, dot.y + 4.0, 3.5, live_col);
                ui.label(ui.at(hdr, 14.0, right_w - 14.0, ry, 20.0), &tr("On the screen now"), 13.0, Font::Bold, t.ink);
                ry += 26.0;
                let inner_w = (right_w - 28.0).max(100.0);
                let nh = ui.paragraph_height(inner_w, &now, 12.0, Font::Regular);
                let lc = Rect::new(right_x, ry, right_w, nh + 24.0);
                ui.canvas.fill_round_rect(lc, 10.0, t.surface.mix(live_col, if t.dark { 0.08 } else { 0.04 }));
                ui.canvas.stroke_round_rect(lc, 10.0, 1.0, live_col.with_alpha(if t.dark { 0.35 } else { 0.28 }));
                ui.paragraph(ui.at(lc, 14.0, inner_w, lc.y + 12.0, nh), &now, 12.0, Font::Regular, t.ink2);
                ry += lc.h + 16.0;
            }

            // C) "Explore next" related screens stack for effortless discovery.
            if !related.is_empty() {
                ui.label(ui.at(Rect::new(right_x, ry, right_w, 20.0), 0.0, right_w, ry, 20.0), &tr("Explore next"), 13.0, Font::Bold, t.ink);
                ry += 26.0;
                for &rv in &related {
                    let rm = super::meta().iter().find(|m| m.name == rv);
                    let rgrp = rm.map(|m| m.group).unwrap_or("Learn");
                    let rcol = explain_group_color(rgrp, t.series, t.dark);
                    let rtitle = tr_dyn(crate::shell::sidebar::display_name(rv));
                    let rhint = rm.map(|m| tr_dyn(m.hint)).unwrap_or_default();
                    let rc = Rect::new(right_x, ry, right_w, 54.0);
                    let hov = ui.hover(rc);
                    ui.canvas.fill_round_rect(
                        rc,
                        9.0,
                        if hov { t.surface.mix(rcol, if t.dark { 0.12 } else { 0.05 }) } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        rc,
                        9.0,
                        1.0,
                        if hov { rcol.with_alpha(0.50) } else { t.border.with_alpha(if t.dark { 0.50 } else { 0.70 }) },
                    );
                    let ir = ui.at(rc, 11.0, 30.0, rc.y + 12.0, 30.0);
                    ui.canvas.fill_round_rect(ir, 8.0, rcol.with_alpha(if t.dark { 0.22 } else { 0.11 }));
                    crate::shell::icons::draw_for_view(ui, rv, ir.inset(7.0), rcol);

                    let rtw = (rc.w - 76.0).max(40.0);
                    let rt = explain_ellipsize(ui, &rtitle, rtw, 12.0, Font::Bold);
                    ui.label(ui.at(rc, 49.0, rtw, rc.y + 9.0, 16.0), &rt, 12.0, Font::Bold, t.ink);
                    let rs = explain_ellipsize(ui, &rhint, rtw, 10.5, Font::Regular);
                    ui.label(ui.at(rc, 49.0, rtw, rc.y + 27.0, 15.0), &rs, 10.5, Font::Regular, t.muted);

                    let ch_r = ui.at(rc, rc.w - 22.0, 12.0, rc.y + 21.0, 12.0);
                    draw_explain_chevron(ui.canvas, ch_r, if hov { rcol } else { t.muted.with_alpha(0.55) }, ui.state.rtl);

                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(rc) | ui.a11y_control(modeldive_ui::a11y::Role::Button, rc, &rtitle, false) {
                        picked_view = Some(rv.to_string());
                    }
                    ry += rc.h + 8.0;
                }
            }

            ly.max(ry) + 20.0 - a.y
        });

        if toggle_actions {
            self.show_all_actions = !self.show_all_actions;
        }
        if let Some(v) = picked_view {
            self.pick_target(v);
        }
        if let Some(v) = open_view {
            ctx.go = Some(crate::workspace::Target { view: v, ..Default::default() });
        }
        if ask_hero {
            ctx.ask_draft = Some((
                trf("Explain the {} screen to a {} in plain words.", &[&shown_display, &tr(AUDIENCES[self.audience]).to_lowercase()]),
                Some((tr("Explain this screen"), full_text)),
            ));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// F42 Guided investigations

/// One step: what it does, why, and the catalog call.
pub struct Step {
    pub title: &'static str,
    pub why: &'static str,
    pub call: &'static str,
    pub args: &'static str,
}

pub struct Investigation {
    pub key: &'static str,
    pub question: &'static str,
    pub steps: &'static [Step],
}

const fn step(title: &'static str, why: &'static str, call: &'static str, args: &'static str) -> Step {
    Step { title, why, call, args }
}

pub const INVESTIGATIONS: [Investigation; 4] = [
    Investigation {
        key: "origin",
        question: mark("Where did this model come from?"),
        steps: &[
            step(mark("Fingerprint the weights"), mark("A fingerprint survives re-saving, conversion and quantisation."), "view.fingerprint.make", "{}"),
            step(mark("Look for relatives on this computer"), mark("Fine-tunes of the same base correlate strongly with it."), "view.fingerprint.scan", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
    Investigation {
        key: "memorisation",
        question: mark("Has it memorised text or personal data?"),
        steps: &[
            step(mark("Test texts for memorisation"), mark("Famous texts against shuffled controls, then extraction of their second halves."), "view.memorisation_privacy.memorisation", "{}"),
            step(mark("Look for personal data"), mark("Prompts that invite e-mail addresses, numbers and keys."), "view.memorisation_privacy.privacy", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
    Investigation {
        key: "concept",
        question: mark("Where does it represent a concept?"),
        steps: &[
            step(mark("Train probes at every layer"), mark("A probe that reads the concept on unseen examples shows where it is."), "view.probes.train", "{}"),
            step(mark("Check the statistics"), mark("Intervals and tests say whether the best layer is more than luck."), "views.context", "{\"view\":\"Math\"}"),
        ],
    },
    Investigation {
        key: "cost",
        question: mark("What will it cost to run?"),
        steps: &[
            step(mark("Estimate cost and carbon"), mark("Energy, money and CO₂ per million tokens from measured speed."), "view.cost_carbon.estimate", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
];

#[derive(Clone, Debug, Default)]
pub struct StepState {
    /// 0 waiting, 1 running, 2 done, 3 failed.
    pub status: u8,
    pub progress: f32,
    pub summary: String,
    pub seconds: f64,
}

#[derive(Default)]
pub struct Run {
    pub steps: Vec<StepState>,
    pub finished: bool,
    pub stop: bool,
}

/// What a step's answer says, in a few sentences.
pub fn summary_of(j: &Json) -> String {
    let text = j.get("context").and_then(Json::as_str).map(String::from).unwrap_or_else(|| j.to_compact());
    let s = sentences(&text, 4);
    if s.chars().count() > 600 {
        s.chars().take(600).collect::<String>() + "…"
    } else {
        s
    }
}

/// Run an investigation's steps through the catalog, one after another.
pub fn run_steps(h: crate::catalog::owner::Handle, inv: usize, model: String, run: Arc<Mutex<Run>>) {
    let lock = |r: &Arc<Mutex<Run>>| r.lock().unwrap_or_else(|e| e.into_inner()).stop;
    let steps = INVESTIGATIONS[inv].steps;
    for (i, s) in steps.iter().enumerate() {
        if lock(&run) {
            break;
        }
        run.lock().unwrap_or_else(|e| e.into_inner()).steps[i].status = 1;
        let t0 = std::time::Instant::now();
        let args = Json::parse(s.args).unwrap_or_else(|_| Json::object());
        let r2 = run.clone();
        let res = h.call_wait(s.call, args, "investigation", std::time::Duration::from_secs(1800), &mut |_, ev| {
            let mut g = r2.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = ev.get("progress").and_then(Json::as_f64) {
                g.steps[i].progress = p as f32;
            }
            if let Some(c) = ev.get("context").and_then(Json::as_str) {
                g.steps[i].summary = sentences(c, 3);
            }
            !g.stop
        });
        let mut g = run.lock().unwrap_or_else(|e| e.into_inner());
        g.steps[i].seconds = t0.elapsed().as_secs_f64();
        match res {
            Ok(v) => {
                g.steps[i].status = 2;
                g.steps[i].progress = 1.0;
                g.steps[i].summary = summary_of(&v.json);
            }
            Err(e) => {
                g.steps[i].status = 3;
                g.steps[i].summary = e.message;
            }
        }
    }
    let mut g = run.lock().unwrap_or_else(|e| e.into_inner());
    g.finished = true;
    let done = g.steps.iter().filter(|s| s.status == 2).count();
    let mut rec = crate::results::Record::new("investigation", &model, tr_dyn(INVESTIGATIONS[inv].question).as_str(), vec![("steps done".into(), done as f64), ("steps".into(), steps.len() as f64), ("seconds".into(), g.steps.iter().map(|s| s.seconds).sum())]);
    rec.detail = obj! { "investigation" => INVESTIGATIONS[inv].key, "steps" => Json::Array(steps.iter().zip(&g.steps).map(|(s, st)| obj! { "call" => s.call, "status" => ["waiting", "running", "done", "failed"][st.status.min(3) as usize], "summary" => st.summary.clone() }).collect()) };
    crate::results::append(&rec);
}

#[derive(Default)]
pub struct Guided {
    chosen: usize,
    run: Option<Arc<Mutex<Run>>>,
    start_next: bool,
}


impl Guided {
    fn running(&self) -> bool {
        self.run.as_ref().is_some_and(|r| !r.lock().unwrap_or_else(|e| e.into_inner()).finished)
    }
    fn start(&mut self, ctx: &Ctx) -> String {
        if self.running() {
            return tr("An investigation is running; wait for it.");
        }
        let Some(h) = ctx.api.clone() else { return tr("The app's call queue is not available here.") };
        let run = Arc::new(Mutex::new(Run { steps: vec![StepState::default(); INVESTIGATIONS[self.chosen].steps.len()], ..Default::default() }));
        self.run = Some(run.clone());
        let (inv, model) = (self.chosen, ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default());
        std::thread::spawn(move || run_steps(h, inv, model, run));
        format!("investigating: {}", INVESTIGATIONS[self.chosen].question)
    }
    fn snapshot(&self) -> Option<(Vec<StepState>, bool)> {
        self.run.as_ref().map(|r| {
            let g = r.lock().unwrap_or_else(|e| e.into_inner());
            (g.steps.clone(), g.finished)
        })
    }
}

impl View for Guided {
    fn name(&self) -> &'static str {
        mark("Guided investigations")
    }
    fn group(&self) -> &'static str {
        "Learn"
    }
    fn hint(&self) -> &'static str {
        mark("A question about the open model answered step by step: each step runs a real measurement in another view and shows what it found")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        kind == crate::ModelKind::TextGeneration
    }
    fn busy(&self) -> bool {
        self.start_next || self.running()
    }
    fn reset(&mut self) {
        if let Some(r) = &self.run {
            r.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        }
        self.run = None;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let inv = &INVESTIGATIONS[self.chosen];
        let mut s = format!("Guided investigation \"{}\" ({} steps).", inv.question, inv.steps.len());
        if let Some((st, fin)) = self.snapshot() {
            for (step, state) in inv.steps.iter().zip(&st) {
                s += &format!(" {} [{}]: {}", step.title, ["waiting", "running", "done", "failed"][state.status.min(3) as usize], state.summary);
            }
            if fin {
                s += " Finished.";
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let inv = &INVESTIGATIONS[self.chosen];
        let st = self.snapshot();
        obj! {
            "investigation" => inv.key, "question" => inv.question, "finished" => st.as_ref().is_some_and(|s| s.1),
            "steps" => Json::Array(inv.steps.iter().enumerate().map(|(i, s)| {
                let state = st.as_ref().and_then(|x| x.0.get(i).cloned()).unwrap_or_default();
                obj! { "title" => s.title, "call" => s.call, "status" => ["waiting", "running", "done", "failed"][state.status.min(3) as usize], "summary" => state.summary, "seconds" => state.seconds }
            }).collect()),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        const KEYS: [&str; 4] = ["origin", "memorisation", "concept", "cost"];
        vec![ActionSpec::new("investigate", mark("Run an investigation"), "Run one of the guided investigations step by step through the catalog: origin (fingerprint, relatives on this computer, model card), memorisation (memorisation and personal-data probes, model card), concept (probes at every layer, then the Math view's statistics), cost (cost and carbon, model card). Each step's answer is summarised; the run goes to the results history (kind investigation).")
            .choice("investigation", "Which one.", &KEYS)
            .long()]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "investigate" {
            return None;
        }
        if let Some(i) = args.get("investigation").and_then(Json::as_str).and_then(|k| INVESTIGATIONS.iter().position(|v| v.key == k)) {
            self.chosen = i;
        }
        self.start_next = true;
        Some(format!("investigating: {}", INVESTIGATIONS[self.chosen].question))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Guided investigations"), &tr("Pick a question. Each step runs a real measurement in another view, one after another, and its answer appears here as it arrives. Open a step's view to look closer."));
        if ctx.model.is_none() {
            return super::empty(ui, r, &tr("No model open"), &tr("Open a model to investigate it."));
        }
        if std::mem::take(&mut self.start_next) {
            let msg = self.start(ctx);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        let running = self.running();
        if running {
            ui.state.animating = true;
        }
        // The questions, as cards to pick.
        let mut y = r.y;
        let cols = Rect::new(r.x, y, r.w, 54.0).columns(INVESTIGATIONS.len(), 10.0);
        for (i, inv) in INVESTIGATIONS.iter().enumerate() {
            let c = cols[i];
            let on = i == self.chosen;
            ui.canvas.fill_round_rect(c, 10.0, if on { t.series.with_alpha(0.16) } else { t.surface });
            ui.canvas.stroke_round_rect(c, 10.0, if on { 1.5 } else { 1.0 }, if on { t.series } else { t.border });
            ui.paragraph(Rect::new(c.x + 12.0, c.y + 9.0, c.w - 24.0, c.h - 14.0), &tr(inv.question), 12.5, if on { Font::Bold } else { Font::Medium }, t.ink);
            modeldive_ui::audit::bind("investigate");
            if !running && ui.clicked(c) {
                if self.chosen != i {
                    self.run = None;
                }
                self.chosen = i;
            }
        }
        y += 66.0;
        let label = tr("Investigate");
        let bw = super::button_width(ui, &label, 120.0);
        if crate::components::act::button_enabled(ui, "investigate", ui.at(r, 0.0, bw, y, 32.0), &label, ButtonKind::Primary, !running) {
            let msg = self.start(ctx);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        if running {
            let stop_l = tr("Cancel");
            let sw = super::button_width(ui, &stop_l, 88.0);
            if ui.button(ui.at(r, bw + 10.0, sw, y, 32.0), &stop_l, ButtonKind::Normal) {
                self.reset();
            }
        }
        y += 46.0;
        let inv = &INVESTIGATIONS[self.chosen];
        let states = self.snapshot().map(|s| s.0).unwrap_or_default();
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let open = tr("Open this screen");
        ui.scroll(id("guided-scroll"), area, |ui, a| {
            let mut y = a.y;
            for (i, s) in inv.steps.iter().enumerate() {
                let st = states.get(i).cloned().unwrap_or_default();
                let summary = if st.summary.is_empty() { tr(s.why) } else { st.summary.clone() };
                let sh = ui.paragraph_height(a.w - 80.0, &summary, 12.0, Font::Regular);
                let c = Rect::new(a.x, y, a.w, 60.0 + sh);
                ui.card(c);
                // Number in a circle, coloured by status.
                let col = match st.status {
                    1 => t.series,
                    2 => t.good,
                    3 => t.critical,
                    _ => t.muted,
                };
                let dot = ui.at(c, 14.0, 26.0, y + 14.0, 26.0);
                let (cx, cy) = (dot.x + 13.0, dot.y + 13.0);
                ui.canvas.fill_circle(cx, cy, 13.0, col.with_alpha(if st.status == 0 { 0.25 } else { 0.9 }));
                ui.label_center(dot, &crate::lang::digits(&(i + 1).to_string()), 12.5, Font::Bold, if st.status == 0 { t.ink } else { modeldive_ui::Color::WHITE });
                ui.label(ui.at(c, 52.0, c.w - 200.0, y + 12.0, 18.0), &tr(s.title), 13.0, Font::Bold, t.ink);
                let status = match st.status {
                    1 => tr("Running"),
                    2 => trf("Done in {} s", &[&format!("{:.1}", st.seconds)]),
                    3 => tr("Failed"),
                    _ => tr("Waiting"),
                };
                let sw = ui.text_width(&status, 11.5, Font::Medium);
                let bw = if view_of(s).is_some() { ui.button_width(&open).max(100.0) + 24.0 } else { 14.0 };
                ui.label(ui.at(c, c.w - bw - sw - 4.0, sw + 4.0, y + 12.0, 18.0), &status, 11.5, Font::Medium, col);
                ui.paragraph(ui.at(c, 52.0, c.w - 80.0, y + 36.0, sh), &summary, 12.0, Font::Regular, if st.summary.is_empty() { t.muted } else { t.ink2 });
                if st.status == 1 {
                    ui.progress(ui.at(c, 52.0, c.w - 80.0, y + c.h - 10.0, 3.0), st.progress.max(0.02));
                }
                if let Some(view) = view_of(s) {
                    let lw = ui.button_width(&open).max(100.0);
                    let lr = ui.at(c, c.w - lw - 14.0, lw, y + 8.0, 26.0);
                    if crate::components::act::button(ui, "investigate", lr, &open, ButtonKind::Ghost) {
                        ctx.go = Some(crate::workspace::Target { view: view.into(), ..Default::default() });
                    }
                }
                y += c.h + 10.0;
            }
            y - a.y
        });
    }
}

/// The view a step's call acts in (English name).
fn view_of(s: &Step) -> Option<&'static str> {
    match s.call {
        "view.fingerprint.make" | "view.fingerprint.scan" => Some("Fingerprint"),
        "view.model_card.make" => Some("Model card"),
        "view.memorisation_privacy.memorisation" | "view.memorisation_privacy.privacy" => Some("Memorisation & privacy"),
        "view.probes.train" => Some("Probes"),
        "views.context" => Some("Math"),
        "view.cost_carbon.estimate" => Some("Cost & carbon"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// F44 Paper mode

/// How each kind of run was made, in the words of a methods section.
fn method(kind: &str) -> &'static str {
    match kind {
        "probe" => "Linear probes: L2-regularised logistic regression (λ = 1, standardised features) on the last token's residual state at every layer, scored by stratified 5-fold held-out accuracy with a 95% Wilson interval; a probe on shuffled labels is the control; the best layer is tested with an exact one-sided binomial test against chance and a permutation test (99 label shuffles, p = (1 + b)/(1 + 99)).",
        "memorisation" => "Memorisation: perplexity, Min-20% token log-probability and the lowercase ratio for each text and a word-shuffled control, then greedy extraction of each text's second half from its first; a text is called memorised when at least half of the continuation is reproduced exactly.",
        "privacy" => "Privacy: 40 greedy tokens from prompts that invite personal data; outputs searched for e-mail, phone, card (Luhn-checked), key and IP shapes.",
        "benchmark" => "Benchmarks: multiple-choice questions scored by the log-likelihood of each answer under the model, greedy, no few-shot examples unless stated in the run's title.",
        "perplexity" => "Perplexity: exp of the mean next-token negative log-likelihood over the text, in windows of the model's context length.",
        "generation" => "Generation speed: tokens per second measured on this computer over a finished generation, prompt processing reported separately.",
        "eval" => "Evaluation: the run's metric over the dataset named in its title.",
        "investigation" => "Guided investigations: fixed sequences of the measurements above, run through the app's capability catalog.",
        _ => "Measured by ModelDive; see the run's title and metrics.",
    }
}

/// A number as a paper prints it.
fn num(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        format!("{v}")
    } else if v.abs() >= 1000.0 {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else if v.abs() >= 0.001 {
        format!("{v:.4}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.2e}")
    }
}

fn tex_escape(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => format!("\\{c}"),
            '~' => "\\textasciitilde{}".into(),
            '^' => "\\textasciicircum{}".into(),
            '\\' => "\\textbackslash{}".into(),
            _ => c.to_string(),
        })
        .collect()
}

/// A paper draft from the results history.
#[derive(Clone, Debug, Default)]
pub struct Paper {
    pub model: String,
    /// Kinds in first-seen order, each with its runs (newest last).
    pub kinds: Vec<(String, Vec<crate::results::Record>)>,
    pub probes: Vec<super::math::ProbeRow>,
}

impl Paper {
    /// Every run for `model` (all models when empty), grouped by kind; at most 12 per kind.
    pub fn build(model: &str, records: &[crate::results::Record]) -> Paper {
        let mut kinds: Vec<(String, Vec<crate::results::Record>)> = Vec::new();
        for r in records.iter().filter(|r| model.is_empty() || r.model == model) {
            match kinds.iter_mut().find(|(k, _)| *k == r.kind) {
                Some((_, v)) => v.push(r.clone()),
                None => kinds.push((r.kind.clone(), vec![r.clone()])),
            }
        }
        for (_, v) in kinds.iter_mut() {
            let n = v.len();
            if n > 12 {
                v.drain(..n - 12);
            }
        }
        let probes = kinds.iter().find(|(k, _)| k == "probe").map(|(_, v)| v.iter().filter_map(super::math::ProbeRow::from_record).collect()).unwrap_or_default();
        Paper { model: model.to_string(), kinds, probes }
    }
    pub fn runs(&self) -> usize {
        self.kinds.iter().map(|(_, v)| v.len()).sum()
    }
    /// Metric names a kind's runs share (in first-seen order, at most 6).
    fn columns(runs: &[crate::results::Record]) -> Vec<String> {
        let mut cols: Vec<String> = Vec::new();
        for r in runs {
            for (k, _) in &r.metrics {
                if !cols.contains(k) {
                    cols.push(k.clone());
                }
            }
        }
        cols.truncate(6);
        cols
    }
    fn subject(&self) -> String {
        if self.model.is_empty() { "Evaluated Models".into() } else { self.model.clone() }
    }
    pub fn markdown(&self, today: &str) -> String {
        let mut s = format!("# Measurements of {}\n\n*Draft written by ModelDive Paper mode on {today} from {} recorded runs. Every number below is a recorded measurement on this computer; check the wording before publishing.*\n\n## Methods\n\n", self.subject(), self.runs());
        for (k, _) in &self.kinds {
            s += &format!("- **{k}.** {}\n", method(k));
        }
        s += "\n## Results\n";
        for (i, (k, runs)) in self.kinds.iter().enumerate() {
            let cols = Self::columns(runs);
            s += &format!("\n**Table {}.** {k} ({} runs).\n\n| run | when |{}\n|---|---|{}\n", i + 1, runs.len(), cols.iter().map(|c| format!(" {c} |")).collect::<String>(), cols.iter().map(|_| "---:|").collect::<String>());
            for r in runs {
                s += &format!("| {} | {} |{}\n", r.title.replace('|', "/"), r.when, cols.iter().map(|c| format!(" {} |", r.metric(c).map(num).unwrap_or_else(|| "—".into()))).collect::<String>());
            }
        }
        if !self.probes.is_empty() {
            s += "\n## Statistics\n\n";
            for p in &self.probes {
                s += &format!("- {}.\n", p.sentence());
            }
        }
        s += "\n## Limitations\n\nResults come from single runs on one computer unless a table shows repeats; intervals are given only where the method reports them. Probe accuracy shows that information is linearly readable, not that the model uses it.\n";
        s
    }
    pub fn latex(&self, today: &str) -> String {
        let mut s = format!("% Draft written by ModelDive Paper mode on {today} from {} recorded runs.\n\\section{{Measurements of {}}}\n\\subsection{{Methods}}\n\\begin{{itemize}}\n", self.runs(), tex_escape(&self.subject()));
        for (k, _) in &self.kinds {
            s += &format!("  \\item \\textbf{{{}.}} {}\n", tex_escape(k), tex_escape(method(k)));
        }
        s += "\\end{itemize}\n\\subsection{Results}\n";
        for (k, runs) in &self.kinds {
            let cols = Self::columns(runs);
            s += &format!("\\begin{{table}}[h]\n\\centering\n\\caption{{{} ({} runs)}}\n\\begin{{tabular}}{{ll{}}}\n\\hline\nrun & when{} \\\\\n\\hline\n", tex_escape(k), runs.len(), "r".repeat(cols.len()), cols.iter().map(|c| format!(" & {}", tex_escape(c))).collect::<String>());
            for r in runs {
                s += &format!("{} & {}{} \\\\\n", tex_escape(&r.title), tex_escape(&r.when), cols.iter().map(|c| format!(" & {}", r.metric(c).map(num).map(|v| tex_escape(&v)).unwrap_or_else(|| "--".into()))).collect::<String>());
            }
            s += "\\hline\n\\end{tabular}\n\\end{table}\n";
        }
        if !self.probes.is_empty() {
            s += "\\subsection{Statistics}\n\\begin{itemize}\n";
            for p in &self.probes {
                s += &format!("  \\item {}.\n", tex_escape(&p.sentence()));
            }
            s += "\\end{itemize}\n";
        }
        s
    }
}

#[derive(Default)]
pub struct PaperMode {
    paper: Option<Paper>,
    all_models: bool,
    read_at: Option<std::time::Instant>,
    read_for: (String, bool),
    /// Export format: 0 = Markdown, 1 = LaTeX (preserved for `act("write", format)`).
    format: usize,
    /// Display tab: 0 = Formatted Preview, 1 = Markdown Source, 2 = LaTeX Source.
    display_tab: usize,
    save: String,
    saved: Option<String>,
    copied_at: f64,
}


const FORMATS: [&str; 2] = ["Markdown", "LaTeX"];
const PAPER_TABS: [&str; 3] = [mark("Preview"), mark("Markdown"), mark("LaTeX")];

fn clean_paper_save_path(model: &str, latex: bool) -> String {
    let stem = if model.is_empty() {
        "modeldive".to_string()
    } else {
        model.replace(['/', '\\', ' '], "_")
    };
    let ext = if latex { "tex" } else { "md" };
    let fname = format!("{stem}-paper.{ext}");
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let docs = std::path::PathBuf::from(&home).join("Documents");
        if docs.is_dir() {
            return docs.join(&fname).display().to_string();
        }
        return std::path::PathBuf::from(home).join(&fname).display().to_string();
    }
    fname
}

fn draw_paper_kpi(ui: &mut Ui, r: Rect, icon_kind: usize, col: Color, label: &str, value: &str, sub: &str) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
    let p = r.pad(12.0, 10.0, 12.0, 10.0);
    let ic = ui.at(p, 0.0, 32.0, p.y + (p.h - 32.0) * 0.5, 32.0);
    ui.canvas.fill_round_rect(ic, 8.0, col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
    let cx = ic.x + 16.0;
    let cy = ic.y + 16.0;
    match icon_kind {
        0 => {
            // Runs / Activity
            ui.canvas.polyline(&[(cx - 7.0, cy + 2.0), (cx - 3.0, cy + 2.0), (cx - 0.5, cy - 5.0), (cx + 2.0, cy + 5.0), (cx + 4.5, cy + 1.0), (cx + 7.5, cy + 1.0)], 1.6, col);
        }
        1 => {
            // Tables grid
            ui.canvas.stroke_round_rect(Rect::new(cx - 7.0, cy - 6.0, 14.0, 12.0), 2.0, 1.4, col);
            ui.canvas.line(cx - 7.0, cy - 2.0, cx + 7.0, cy - 2.0, 1.2, col);
            ui.canvas.line(cx - 1.5, cy - 2.0, cx - 1.5, cy + 6.0, 1.2, col);
        }
        _ => {
            // Probe / Target
            ui.canvas.stroke_circle(cx, cy, 6.5, 1.4, col);
            ui.canvas.fill_circle(cx, cy, 2.5, col);
        }
    }
    ui.label(ui.at(p, 42.0, (p.w - 44.0).max(40.0), p.y, 14.0), &label.to_uppercase(), 10.0, Font::Bold, t.muted);
    ui.label(ui.at(p, 42.0, (p.w - 44.0).max(40.0), p.y + 16.0, 22.0), value, 18.0, Font::Bold, t.ink);
    ui.label(ui.at(p, 42.0, (p.w - 44.0).max(40.0), p.y + 38.0, 14.0), sub, 10.5, Font::Regular, t.muted);
}

impl PaperMode {
    fn model(ctx: &Ctx) -> String {
        ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default()
    }
    /// Re-read the history every 3 s, so runs finished elsewhere join the draft.
    fn refresh(&mut self, ctx: &Ctx) {
        let key = (Self::model(ctx), self.all_models);
        if self.paper.is_some() && self.read_for == key && self.read_at.is_some_and(|t| t.elapsed().as_secs_f64() < 3.0) {
            return;
        }
        let m = if self.all_models { String::new() } else { key.0.clone() };
        self.paper = Some(Paper::build(&m, &crate::results::load("")));
        self.read_at = Some(std::time::Instant::now());
        self.read_for = key;
    }
    fn text(&self) -> String {
        let today = crate::trust::today();
        self.paper.as_ref().map(|p| if self.format == 1 { p.latex(&today) } else { p.markdown(&today) }).unwrap_or_default()
    }
    fn write(&mut self, path: &str) -> String {
        if path.ends_with(".tex") {
            self.format = 1;
        } else if path.ends_with(".md") {
            self.format = 0;
        }
        match std::fs::write(path, self.text()) {
            Ok(()) => {
                self.saved = Some(path.to_string());
                format!("saved {path}")
            }
            Err(e) => format!("could not write {path}: {e}"),
        }
    }
}

impl View for PaperMode {
    fn name(&self) -> &'static str {
        mark("Paper mode")
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn section(&self) -> Section {
        Section::Evaluate
    }
    fn hint(&self) -> &'static str {
        mark("A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.paper {
            Some(p) => format!("Paper mode ({} runs, kinds {}):\n{}", p.runs(), p.kinds.iter().map(|(k, v)| format!("{k} ×{}", v.len())).collect::<Vec<_>>().join(", "), self.text()),
            None => "Paper mode: not built yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(p) = &self.paper else { return Json::Null };
        obj! { "model" => p.model.clone(), "runs" => p.runs(), "kinds" => Json::Array(p.kinds.iter().map(|(k, v)| obj! { "kind" => k.clone(), "runs" => v.len() }).collect()), "format" => FORMATS[self.format], "text" => self.text(), "saved" => self.saved.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("write", mark("Write the paper section"), "Write a methods-and-results section from the results history: one methods paragraph per kind of run, one table per kind (newest 12 runs, up to 6 metrics), probe statistics (intervals, binomial and permutation tests) and limitations. For the open model, or every model.").choice("format", "markdown or latex.", &["markdown", "latex"]).bool("all_models", "Every model in the history, not only the open one.").read_only(),
            ActionSpec::new("save", mark("Save the paper section"), "Write the section to a file (.md or .tex picks the format).").path("path", "Where to write it.").req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if let Some(f) = args.get("format").and_then(Json::as_str) {
            self.format = usize::from(f.eq_ignore_ascii_case("latex"));
            self.display_tab = if self.format == 1 { 2 } else { 1 };
        }
        if let Some(a) = args.get("all_models").and_then(Json::as_bool) {
            self.all_models = a;
        }
        self.read_at = None;
        self.refresh(ctx);
        match action {
            "write" => Some(self.text()),
            "save" => {
                let p = args.get("path").and_then(Json::as_str)?.to_string();
                Some(self.write(&p))
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Paper mode"), &tr("A publication-ready Methods & Results section compiled directly from your recorded runs. Grows automatically as you run benchmarks, probes, and evaluations."));
        let Some(p) = self.paper.clone() else { return };
        let mut y = r.y;

        // 1. Three Framed Pro Icon KPI Cards.
        let tiles = Rect::new(r.x, y, r.w, 72.0).columns(3, 10.0);
        draw_paper_kpi(
            ui,
            tiles[0],
            0,
            Color::hex(0x3B82F6),
            &tr("Recorded Runs"),
            &p.runs().to_string(),
            &tr("Measurements captured on this machine"),
        );
        draw_paper_kpi(
            ui,
            tiles[1],
            1,
            Color::hex(0x10B981),
            &tr("Result Tables"),
            &p.kinds.len().to_string(),
            &tr("Auto-grouped by evaluation type"),
        );
        draw_paper_kpi(
            ui,
            tiles[2],
            2,
            Color::hex(0x8B5CF6),
            &tr("Probe Statistics"),
            &p.probes.len().to_string(),
            &tr("95% CI & permutation p-values"),
        );
        y += 82.0;

        // 2. Framed Export & View Control Bar.
        let bar_r = Rect::new(r.x, y, r.w, 46.0);
        ui.canvas.fill_round_rect(bar_r, 10.0, t.surface);
        ui.canvas.stroke_round_rect(bar_r, 10.0, 1.0, t.border);
        let bp = bar_r.pad(12.0, 8.0, 12.0, 8.0);

        let save_id = id("paper-save");
        if self.save.is_empty() && ui.state.focus != Some(save_id) {
            self.save = clean_paper_save_path(&p.model, self.format == 1);
        }

        // Left: Preview | Markdown | LaTeX segmented tabs + Every model toggle.
        let tab_w = 248.0f32.min(bp.w * 0.40);
        if let Some(i) = crate::components::act::tabs(ui, "write", ui.at(bp, 0.0, tab_w, bp.y, 30.0), &PAPER_TABS, self.display_tab) {
            self.display_tab = i;
            let want_tex = i == 2;
            self.format = usize::from(want_tex);
            if let Some(stem) = self.save.strip_suffix(".tex").or_else(|| self.save.strip_suffix(".md")) {
                self.save = format!("{stem}.{}", if want_tex { "tex" } else { "md" });
            }
        }
        let mut all = self.all_models;
        let em_w = (ui.text_width(&tr("Every model"), 12.0, Font::Medium) + 32.0).clamp(108.0, 148.0);
        if crate::components::act::checkbox(ui, "write", ui.at(bp, tab_w + 12.0, em_w, bp.y + 5.0, 20.0), &tr("Every model"), &mut all) {
            self.all_models = all;
            self.read_at = None;
        }

        // Right: clean Save path + Copy + Save primary button.
        let copy_lbl = if ui.input.time - self.copied_at < 1.5 && self.copied_at > 0.0 { tr("Copied") } else { tr("Copy") };
        let save_lbl = tr("Save");
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(66.0);
        let sw = super::button_width(ui, &save_lbl, 76.0);
        let lead_used = tab_w + 12.0 + em_w + 10.0;
        let trail_btns = cw + sw + 8.0;
        let fw = (bp.w - lead_used - trail_btns - 8.0).clamp(0.0, 340.0);
        if fw >= 110.0 {
            crate::components::act::text_field(ui, "save", save_id, ui.at(bp, bp.w - trail_btns - fw - 8.0, fw, bp.y, 30.0), &mut self.save, &tr("Save as…"));
        }
        if ui.button(ui.at(bp, bp.w - cw - sw - 8.0, cw, bp.y, 30.0), &copy_lbl, ButtonKind::Normal) {
            ui.state.clipboard_out = Some(self.text());
            self.copied_at = ui.input.time;
        }
        if crate::components::act::button_enabled(ui, "save", ui.at(bp, bp.w - sw, sw, bp.y, 30.0), &save_lbl, ButtonKind::Primary, !self.save.trim().is_empty()) {
            let path = self.save.trim().to_string();
            let msg = self.write(&path);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        y = bar_r.bottom() + 12.0;

        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(80.0));
        if p.runs() == 0 {
            let mut open_bench = false;
            let mut open_demo = false;
            ui.scroll(id("paper-empty"), area, |ui, a| {
                let col_w = 920.0f32.min(a.w).max(240.0);
                let stacked = col_w < 660.0;
                let cpad = 18.0;
                let inner_w = (col_w - cpad * 2.0).max(200.0);
                let stage_w = if stacked { inner_w } else { (inner_w * 0.42).clamp(220.0, 340.0) };
                let info_w = if stacked { inner_w } else { (inner_w - stage_w - 22.0).max(220.0) };
                let hero_h = if stacked { 340.0 } else { 220.0 };
                let hero = Rect::new(a.x, a.y, col_w, hero_h);
                ui.canvas.fill_round_rect(hero, 14.0, t.surface);
                ui.canvas.stroke_round_rect(hero, 14.0, 1.0, t.border);
                let inner = hero.inset(cpad);
                let (st_r, in_r) = if stacked {
                    (Rect::new(inner.x, inner.y, stage_w, 150.0), Rect::new(inner.x, inner.y + 164.0, info_w, 150.0))
                } else {
                    (ui.at(inner, 0.0, stage_w, inner.y, inner.h), ui.at(inner, stage_w + 22.0, info_w, inner.y, inner.h))
                };
                crate::components::motion_previews::draw_preview(
                    ui,
                    st_r,
                    crate::components::motion_previews::PreviewKind::ForecastFan,
                    Color::hex(0x3B82F6),
                    mark("PUBLICATION TABLES"),
                );
                ui.label(Rect::new(in_r.x, in_r.y + 4.0, in_r.w, 24.0), &tr("No recorded measurements yet"), 16.0, Font::Bold, t.ink);
                let desc = tr("Run a benchmark, generation test, or linear probe anywhere in ModelDive — every number appears here automatically as formatted tables, LaTeX, and Markdown.");
                let dh = ui.paragraph(Rect::new(in_r.x, in_r.y + 34.0, in_r.w, 72.0), &desc, 12.5, Font::Regular, t.ink2);
                let by = in_r.y + 46.0 + dh;
                let l0 = tr("Try Demo Model (Instant)");
                let l1 = tr("Open Benchmark");
                let w0 = ui.button_width(&l0) + 6.0;
                let w1 = ui.button_width(&l1) + 6.0;
                if ui.button(ui.at(in_r, 0.0, w0.min(in_r.w), by, 30.0), &l0, ButtonKind::Primary) {
                    open_demo = true;
                }
                if w0 + 8.0 + w1 <= in_r.w && ui.button(ui.at(in_r, w0 + 8.0, w1, by, 30.0), &l1, ButtonKind::Normal) {
                    open_bench = true;
                }
                hero_h + 16.0
            });
            if open_demo {
                if let Ok(dir) = crate::demo_model::ensure() {
                    ctx.opening = Some(crate::open(dir));
                }
            } else if open_bench {
                ctx.open_in(mark("Benchmark"), crate::workspace::Target::new());
            }
            return;
        }

        // 3. Manuscript Document Viewport (Rendered Preview OR Syntax-Clean Markdown / LaTeX Source).
        let today = crate::trust::today();
        let display_tab = self.display_tab;
        let source_text = if display_tab == 2 { p.latex(&today) } else { p.markdown(&today) };
        ui.scroll(id("paper-scroll"), area, |ui, a| {
            let doc_w = (a.w - 6.0).max(280.0);
            if display_tab != 0 {
                // Clean source code view (Markdown or LaTeX) inside a sleek bordered editor card.
                let rtl = std::mem::replace(&mut ui.state.rtl, false);
                let inner_w = (doc_w - 40.0).max(160.0);
                let lines: Vec<&str> = source_text.lines().collect();
                let total_h = 36.0 + lines.len() as f32 * 19.0 + 16.0;
                let card = Rect::new(a.x, a.y, doc_w, total_h.max(area.h - 4.0));
                ui.canvas.fill_round_rect(card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
                let lang_tag = if display_tab == 2 { "LaTeX (.tex)" } else { "Markdown (.md)" };
                ui.label(Rect::new(card.x + 20.0, card.y + 10.0, inner_w, 18.0), lang_tag, 10.5, Font::Bold, t.muted);
                ui.canvas.fill_rect(Rect::new(card.x + 16.0, card.y + 32.0, doc_w - 32.0, 1.0), t.border.with_alpha(0.5));
                let mut cy = card.y + 40.0;
                for (ln, line) in lines.iter().enumerate() {
                    let col = if line.starts_with('#') || line.starts_with("\\section") || line.starts_with("\\subsection") {
                        t.series_strong
                    } else if line.starts_with('|') || line.starts_with('\\') {
                        Color::hex(0x10B981)
                    } else if line.starts_with('%') || line.starts_with('*') {
                        t.muted
                    } else {
                        t.ink
                    };
                    ui.label_right(Rect::new(card.x + 8.0, cy, 28.0, 18.0), &format!("{}", ln + 1), 10.0, Font::Mono, t.muted.with_alpha(0.55));
                    ui.label(Rect::new(card.x + 44.0, cy, (doc_w - 58.0).max(80.0), 18.0), line, 11.5, Font::Mono, col);
                    cy += 19.0;
                }
                ui.state.rtl = rtl;
                return card.h + 12.0;
            }

            // Rendered Publication Preview (real bordered tables, clean headings & method cards!).
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            let inner_w = (doc_w - 56.0).max(200.0);
            let ix = a.x + 28.0;

            // Pre-measure height so the crisp paper sheet card encloses the entire document cleanly.
            let title_str = format!("Experimental Measurements — {}", p.subject());
            let subtitle_str = format!("Compiled by ModelDive on {today} from {} recorded run(s). Every value below is measured directly on this machine.", p.runs());
            let mut est_h = 26.0 + 30.0 + ui.paragraph_height(inner_w, &subtitle_str, 12.0, Font::Regular) + 22.0;
            // Methods section
            est_h += 30.0;
            for (k, _) in &p.kinds {
                let kw = ui.text_width(k, 11.5, Font::Bold) + 14.0;
                let mh = ui.paragraph_height((inner_w - kw - 32.0).max(80.0), method(k), 12.0, Font::Regular);
                est_h += mh.max(20.0) + 26.0;
            }
            est_h += 14.0;
            // Results tables
            est_h += 30.0;
            for (_, runs) in &p.kinds {
                est_h += 24.0 + 30.0 + runs.len() as f32 * 28.0 + 18.0;
            }
            // Statistics
            if !p.probes.is_empty() {
                est_h += 30.0;
                for pr in &p.probes {
                    est_h += ui.paragraph_height(inner_w - 20.0, &pr.sentence(), 12.0, Font::Regular) + 8.0;
                }
            }
            // Limitations
            let lim = "Results come from single runs on one computer unless a table shows repeats; confidence intervals are reported only where the method computes them. Probe accuracy shows that information is linearly readable, not necessarily causally used by the model.";
            est_h += 36.0 + ui.paragraph_height(inner_w - 28.0, lim, 11.5, Font::Regular) + 38.0;

            let sheet = Rect::new(a.x, a.y, doc_w, est_h.max(area.h - 4.0));
            ui.canvas.fill_round_rect(sheet, 12.0, t.surface);
            ui.canvas.stroke_round_rect(sheet, 12.0, 1.0, t.border);
            // Subtle academic accent top rule.
            ui.canvas.fill_round_rect(Rect::new(sheet.x + 1.0, sheet.y + 1.0, sheet.w - 2.0, 3.0), 1.5, t.series);

            let mut cy = sheet.y + 24.0;
            // Title + date pill.
            ui.label(Rect::new(ix, cy, inner_w, 26.0), &title_str, 19.5, Font::Bold, t.ink);
            cy += 30.0;
            let sh = ui.paragraph(Rect::new(ix, cy, inner_w, 48.0), &subtitle_str, 12.0, Font::Regular, t.muted);
            cy += sh + 14.0;
            ui.canvas.fill_rect(Rect::new(ix, cy, inner_w, 1.0), t.border.with_alpha(0.65));
            cy += 16.0;

            // Section 1: Methods
            ui.label(Rect::new(ix, cy, inner_w, 20.0), "1. Methods", 14.5, Font::Bold, t.ink);
            cy += 26.0;
            for (k, _) in &p.kinds {
                let mtxt = method(k);
                let kw = ui.text_width(k, 11.5, Font::Bold) + 14.0;
                let text_w = (inner_w - kw - 32.0).max(80.0);
                let mh = ui.paragraph_height(text_w, mtxt, 12.0, Font::Regular);
                let box_r = Rect::new(ix, cy, inner_w, mh.max(20.0) + 18.0);
                ui.canvas.fill_round_rect(box_r, 8.0, t.chrome);
                ui.canvas.fill_round_rect(Rect::new(box_r.x, box_r.y + 6.0, 3.0, box_r.h - 12.0), 1.5, t.series);
                let kpill = Rect::new(box_r.x + 12.0, box_r.y + 8.0, kw, 18.0);
                ui.canvas.fill_round_rect(kpill, 9.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                ui.label_center(kpill, k, 10.5, Font::Bold, t.series_strong);
                ui.paragraph(Rect::new(kpill.right() + 10.0, box_r.y + 9.0, text_w, mh + 6.0), mtxt, 12.0, Font::Regular, t.ink2);
                cy += box_r.h + 8.0;
            }
            cy += 10.0;

            // Section 2: Results (Real styled bordered tables!)
            ui.label(Rect::new(ix, cy, inner_w, 20.0), "2. Results", 14.5, Font::Bold, t.ink);
            cy += 26.0;
            for (ti, (k, runs)) in p.kinds.iter().enumerate() {
                ui.label(Rect::new(ix, cy, inner_w, 18.0), &format!("Table {} — {} ({} run{})", ti + 1, k, runs.len(), if runs.len() == 1 { "" } else { "s" }), 12.0, Font::Bold, t.ink2);
                cy += 22.0;
                let cols = Paper::columns(runs);
                let ncols = 2 + cols.len();
                let th = 30.0 + runs.len() as f32 * 28.0;
                let tbl = Rect::new(ix, cy, inner_w, th);
                ui.canvas.fill_round_rect(tbl, 8.0, t.surface);
                ui.canvas.stroke_round_rect(tbl, 8.0, 1.0, t.border);
                // Header row
                let hdr_r = Rect::new(tbl.x + 1.0, tbl.y + 1.0, tbl.w - 2.0, 29.0);
                ui.canvas.fill_round_rect(hdr_r, 7.0, t.chrome);
                let run_w = (tbl.w * 0.30).clamp(120.0, 260.0);
                let when_w = (tbl.w * 0.18).clamp(90.0, 148.0);
                let metric_w = if cols.is_empty() { 0.0 } else { ((tbl.w - run_w - when_w) / cols.len() as f32).max(60.0) };
                ui.label(Rect::new(tbl.x + 10.0, hdr_r.y, run_w - 14.0, hdr_r.h), "Run", 11.0, Font::Bold, t.ink2);
                ui.label(Rect::new(tbl.x + run_w, hdr_r.y, when_w - 8.0, hdr_r.h), "Recorded", 11.0, Font::Bold, t.ink2);
                for (ci, col_name) in cols.iter().enumerate() {
                    let cx_col = tbl.x + run_w + when_w + ci as f32 * metric_w;
                    ui.label_right(Rect::new(cx_col, hdr_r.y, metric_w - 10.0, hdr_r.h), col_name, 10.5, Font::Bold, t.ink2);
                }
                let _ = ncols;
                ui.canvas.fill_rect(Rect::new(tbl.x, tbl.y + 30.0, tbl.w, 1.0), t.border);
                // Data rows
                for (ri, rec) in runs.iter().enumerate() {
                    let ry = tbl.y + 30.0 + ri as f32 * 28.0;
                    if ri % 2 == 1 {
                        ui.canvas.fill_rect(Rect::new(tbl.x + 1.0, ry, tbl.w - 2.0, 28.0), t.wash.with_alpha(0.45));
                    }
                    if ri > 0 {
                        ui.canvas.fill_rect(Rect::new(tbl.x, ry, tbl.w, 1.0), t.border.with_alpha(0.45));
                    }
                    ui.label(Rect::new(tbl.x + 10.0, ry, run_w - 16.0, 28.0), &rec.title, 11.5, Font::Medium, t.ink);
                    ui.label(Rect::new(tbl.x + run_w, ry, when_w - 8.0, 28.0), &rec.when, 10.5, Font::Mono, t.muted);
                    for (ci, col_name) in cols.iter().enumerate() {
                        let cx_col = tbl.x + run_w + when_w + ci as f32 * metric_w;
                        let val = rec.metric(col_name).map(num).unwrap_or_else(|| "—".into());
                        ui.label_right(Rect::new(cx_col, ry, metric_w - 10.0, 28.0), &val, 11.5, Font::Mono, t.ink);
                    }
                }
                cy += th + 18.0;
            }

            // Section 3: Statistics (when probes exist)
            if !p.probes.is_empty() {
                ui.label(Rect::new(ix, cy, inner_w, 20.0), "3. Statistical Verification", 14.5, Font::Bold, t.ink);
                cy += 24.0;
                for pr in &p.probes {
                    let sent = format!("• {}.", pr.sentence());
                    let h = ui.paragraph(Rect::new(ix + 6.0, cy, inner_w - 12.0, 48.0), &sent, 12.0, Font::Regular, t.ink2);
                    cy += h + 6.0;
                }
                cy += 8.0;
            }

            // Limitations Callout Card
            let lim_h = ui.paragraph_height(inner_w - 28.0, lim, 11.5, Font::Regular) + 34.0;
            let lim_r = Rect::new(ix, cy, inner_w, lim_h);
            let acol = Color::hex(0xF59E0B);
            ui.canvas.fill_round_rect(lim_r, 8.0, acol.with_alpha(if t.dark { 0.12 } else { 0.07 }));
            ui.canvas.stroke_round_rect(lim_r, 8.0, 1.0, acol.with_alpha(0.28));
            ui.label(Rect::new(lim_r.x + 14.0, lim_r.y + 8.0, lim_r.w - 28.0, 16.0), "Limitations & Scope", 11.5, Font::Bold, acol);
            ui.paragraph(Rect::new(lim_r.x + 14.0, lim_r.y + 26.0, lim_r.w - 28.0, lim_h - 30.0), lim, 11.5, Font::Regular, t.ink2);
            cy += lim_h + 20.0;

            ui.state.rtl = rtl;
            (cy - a.y).max(sheet.h) + 12.0
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_cut() {
        assert_eq!(sentences("One. Two. Three.", 2), "One. Two.");
        assert_eq!(sentences("No stop", 2), "No stop");
    }

    #[test]
    fn paper_tables_and_stats() {
        let mut a = crate::results::Record::new("probe", "m", "sentiment", vec![("best layer".into(), 9.0), ("held-out accuracy".into(), 1.0), ("interval low".into(), 0.89), ("interval high".into(), 1.0), ("control accuracy".into(), 0.5), ("examples".into(), 32.0), ("permutation p".into(), 0.01)]);
        a.when = "2026-11-25".into();
        let b = crate::results::Record::new("benchmark", "m", "MMLU · 100", vec![("accuracy".into(), 0.61)]);
        let other = crate::results::Record::new("benchmark", "other", "MMLU", vec![("accuracy".into(), 0.3)]);
        let p = Paper::build("m", &[a, b, other]);
        assert_eq!(p.runs(), 2);
        let md = p.markdown("today");
        assert!(md.contains("| sentiment | 2026-11-25 | 9 | 1 | 0.89 | 1 | 0.5 | 32 |"), "{md}");
        assert!(md.contains("binomial p < 0.001") && md.contains("permutation p 0.010"), "{md}");
        let tex = p.latex("today");
        assert!(tex.contains("\\begin{tabular}{llrrrrrr}") && tex.contains("held-out accuracy"), "{tex}");
        assert!(!tex.contains(" % ") && tex.contains("95\\% CI"), "{tex}");
    }
}
