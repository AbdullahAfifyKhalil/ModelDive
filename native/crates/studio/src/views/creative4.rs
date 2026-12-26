//! Explain this screen, for any audience: another view's own description, what it shows now (its
//! context, the text the assistant reads) and the glossary words in them, written for a newcomer,
//! a student or an expert. It is put together from those sources, not generated, so it never says
//! anything the view does not; "Ask the assistant" hands the same material to a language model.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{ActionSpec, View};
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
            ("Time Complexity", "How the number of steps grows with the size n of the input. The page counts the steps and draws them beside the curve theory predicts.", "T(n) = c · f(n)"),
            ("Space Complexity", "Extra working memory needed beyond the input itself, from O(1) in-place sorts to O(n) buffer-based merges.", "S(n) = O(extra)"),
            ("Algorithm Race", "Runs every algorithm for the same problem on the exact same input side by side so you can watch efficiency differences live.", ""),
        ],
        "Tutorial" => &[
            ("Token", "The pieces of text a language model reads and writes. A common word is usually one token.", "text → [t₁, t₂, …, tₙ]"),
            ("Logits & Probabilities", "Raw confidence scores converted by softmax into next-word probabilities that sum to 100%.", "pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)"),
            ("Attention", "How each word looks back at earlier words to gather context before deciding what comes next.", "softmax(Q Kᵀ / √d) V"),
        ],
        "Bioinformatics" => &[
            ("pLDDT Confidence", "Per-residue structural confidence from 0–100: above 90 is very high accuracy; below 50 often indicates flexible or disordered regions.", "pLDDT ∈ [0, 100]"),
            ("PAE (Aligned Error)", "How far off, in ångströms, two residues may be from each other. Dark blocks are parts that hold together.", "PAE(i, j) [Å]"),
            ("TM-score & RMSD", "Structural similarity metrics comparing predicted folds against experimental PDB structures (TM-score > 0.5 indicates the same fold).", "TM ∈ (0, 1]"),
        ],
        "Datasets" | "Datasets 3-D" => &[
            ("Token Length Distribution", "How many tokens each example takes. Very long rows get cut in training, and very short ones are often broken.", ""),
            ("Deduplication", "Finds exact and near-duplicate rows so models generalise instead of memorising repeated training examples.", ""),
            ("Embedding Space", "Projects text examples into 2-D/3-D coordinates so similar topics cluster visually.", "cos(u, v) = (u·v)/(‖u‖‖v‖)"),
        ],
        "Hardware" => &[
            ("VRAM & Unified Memory", "The fast memory that holds the model while it runs. Its size decides how big a model this computer can run.", ""),
            ("Quantisation Preset", "Compressing 16-bit weights to 4-bit or 8-bit (`Q4_K_M`, `Q8_0`) cuts RAM by 2–4× with minimal quality loss.", "RAM ≈ params × bits / 8"),
            ("Memory Bandwidth", "How fast the weights can be read. Every new token reads all of them once, so this is usually what limits the speed.", "tok/s ≈ BW / model_bytes"),
        ],
        "Convert" => &[
            ("GGUF & MLX", "Two file formats for running a model on your own computer: GGUF runs almost anywhere, MLX is made for Apple chips.", ""),
            ("Importance Matrix (imatrix)", "Calibration statistics that protect the most sensitive weights during low-bit quantisation.", ""),
            ("Streaming Conversion", "Converts tensor by tensor directly from disk so models larger than system RAM convert cleanly.", ""),
        ],
        "Architecture map" | "Architecture" => &[
            ("Layer Stack", "Repeated blocks of self-attention and feed-forward (MLP) layers that transform token embeddings into predictions.", ""),
            ("Tensor Shape", "How many rows and columns a block of numbers has. From the shapes you can read the model's width, its heads and its vocabulary.", "W ∈ ℝ^(d_out × d_in)"),
            ("Skip (Residual) Stream", "The highway running from input to output that every layer reads from and writes updates into.", "xₗ₊₁ = xₗ + fₗ(xₗ)"),
        ],
        "Model zoo" => &[
            ("Parameter Count", "How many learned numbers the model has, from half a billion to hundreds of billions. More can hold more, and needs more memory.", ""),
            ("Hardware Fit Check", "Compares each model's quantised memory footprint against your machine's real available RAM and GPU memory.", ""),
            ("Open Weights", "Models whose files anyone may download, run, look inside and tune, most of them from Hugging Face.", ""),
        ],
        _ => &[
            ("On this computer", "Everything the page shows is computed here. The model's files are not sent anywhere.", ""),
            ("Ask about this page", "The assistant sees the numbers on the page, so a question can be about exactly what is in front of you.", ""),
            ("Simple and Advanced", "The switch at the top changes how much each page shows. Simple keeps the essentials, Advanced shows every control.", ""),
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
            &tr("What each page shows, what its words mean, and what to try on it, at the level you choose."),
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
            crate::shell::icons::draw_big(ui, crate::shell::icons::for_view(&shown), icon_box.inset(12.0), accent);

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_cut() {
        assert_eq!(sentences("One. Two. Three.", 2), "One. Two.");
        assert_eq!(sentences("No stop", 2), "No stop");
    }
}
