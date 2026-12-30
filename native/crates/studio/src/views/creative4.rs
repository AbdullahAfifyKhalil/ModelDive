//! Explain this screen, for any audience: another view's own description, what it shows now (its
//! context, the text the assistant reads) and the glossary words in them, written for a newcomer,
//! a student or an expert. It is put together from those sources, not generated, so it never says
//! anything the view does not; "Ask the assistant" hands the same material to a language model.

use modeldive_core::{obj, Json};
use crate::components::stagecraft as sc;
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
    /// The film about the page: which page and level it tells, where it is, and what moves it.
    film_of: String,
    step: usize,
    player: sc::Player,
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

        // The page told like a film: what it is, how to begin, and what its words mean.
        let mut film = vec![Frame { head: shown_display.clone(), say: what.clone(), formula: String::new(), word: None }];
        for (i, st) in steps.iter().enumerate() {
            film.push(Frame { head: format!("{} · {}", tr("How to get started"), crate::lang::digits(&(i + 1).to_string())), say: st.clone(), formula: String::new(), word: None });
        }
        if let Some(tp) = &tip {
            film.push(Frame { head: "✦".into(), say: tp.clone(), formula: String::new(), word: None });
        }
        for (i, (term, meaning, formula)) in concepts.iter().enumerate() {
            film.push(Frame { head: term.clone(), say: meaning.clone(), formula: formula.clone(), word: Some(i) });
        }
        let key = format!("{shown}:{}", self.audience);
        if self.film_of != key {
            self.film_of = key;
            self.step = 0;
            self.player.play(ui.input.time);
        }
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let mut open_view: Option<String> = None;
        let state = if model_free { tr("Ready without a model") } else if has_model { tr("Connected to open model") } else { tr("Opens with any model") };
        let state_col = if model_free || has_model { t.good } else { t.warning };
        let mut toggle_actions = false;

        ui.scroll(id("explain-scroll"), area, |ui, a| {
            // What can be done there, as chips under the picture: how much room they need first.
            let head = tr("What you can do here");
            let limit = if audience_idx == 0 && !show_all { actions.len().min(6) } else { actions.len() };
            let toggle = (audience_idx == 0 && actions.len() > 6).then(|| if show_all { tr("Show fewer capabilities ▴") } else { trf("Show all {} capabilities ▾", &[&actions.len()]) });
            let w = a.w - 8.0;
            let mut places: Vec<(f32, f32, f32)> = Vec::new();
            let (mut cx, mut cy) = (0.0f32, 0.0f32);
            for s in actions[..limit].iter() {
                let cw = (sc::chip_width(ui, split_action_cap(s).0) + 18.0).min(w);
                if cx > 0.0 && cx + cw > w {
                    (cx, cy) = (0.0, cy + 34.0);
                }
                places.push((cx, cy, cw));
                cx += cw + 8.0;
            }
            let toggle_w = toggle.as_ref().map_or(0.0, |l| ui.button_width(l).min(w));
            if toggle_w > 0.0 && cx + toggle_w > w {
                (cx, cy) = (0.0, cy + 34.0);
            }
            let toggle_at = (cx, cy);
            let do_h = if actions.is_empty() { 0.0 } else { 26.0 + cy + 34.0 };
            let next_cols = if w >= 640.0 { related.len().max(1) } else { 1 };
            let next_h = if related.is_empty() { 0.0 } else { 26.0 + related.len().div_ceil(next_cols) as f32 * 50.0 };
            let stage_h = (a.h - 48.0 - do_h - next_h - 16.0).max(a.h.clamp(210.0, 280.0));

            // The picture of the page, moving, with the words of the page above it.
            let stage = Rect::new(a.x, a.y, w, stage_h);
            sc::ground(ui, stage);
            self.step = self.step.min(film.len() - 1);
            let frame = &film[self.step];
            let open_lbl = format!("{} {} {}", tr("Open"), shown_display, if ui.state.rtl { "←" } else { "→" });
            let obw = ui.button_width(&open_lbl).min(w * 0.6);
            if crate::components::act::button(ui, "explain", ui.at(stage, w - obw - 12.0, obw, stage.y + 12.0, 32.0), &open_lbl, ButtonKind::Primary) {
                open_view = Some(shown.clone());
            }
            let mut chips = vec![(tr_dyn(group), Some(accent), String::new()), (state.clone(), Some(state_col), String::new())];
            if !now.is_empty() {
                chips.push((tr("On the screen now"), None, now.clone()));
            }
            sc::chips(ui, Rect::new(if ui.state.rtl { stage.x + obw + 12.0 } else { stage.x }, stage.y + 4.0, w - obw - 12.0, 40.0), 12.0, &chips);
            // Its words: a press goes to what one means.
            let (mut wx, mut wy) = (12.0f32, stage.y + 54.0);
            for (i, (term, meaning, _)) in concepts.iter().enumerate() {
                let pw = sc::pill_width(ui, term);
                if wx + pw > w - 12.0 {
                    (wx, wy) = (12.0, wy + 32.0);
                    if wy + 28.0 > stage.y + stage_h * 0.4 {
                        break;
                    }
                }
                let b = ui.at(stage, wx, pw, wy, 28.0);
                if sc::pill(ui, b, term, frame.word == Some(i)) {
                    self.step = film.iter().position(|f| f.word == Some(i)).unwrap_or(0);
                    self.player.stop();
                }
                ui.tooltip(b, meaning.clone());
                wx += pw + 6.0;
            }
            let top = if concepts.is_empty() { wy } else { wy + 34.0 };
            let foot = sc::caption(ui, stage, &frame.say, &frame.say, 14.0);
            let hw = sc::chip_width(ui, &frame.head).min(w - 40.0);
            let fw = if frame.formula.is_empty() { 0.0 } else { (ui.text_width(&frame.formula, 11.5, Font::Mono) + 20.0).min(w - hw - 48.0) };
            let row = Rect::new(stage.x + (w - hw - if fw > 40.0 { fw + 8.0 } else { 0.0 }) / 2.0, foot.y - 32.0, hw + if fw > 40.0 { fw + 8.0 } else { 0.0 }, 24.0);
            sc::chip(ui, ui.at(row, 0.0, hw, row.y, 24.0), &frame.head, Some(accent));
            if fw > 40.0 {
                let f = ui.at(row, hw + 8.0, fw, row.y, 24.0);
                ui.canvas.fill_round_rect(f, 6.0, t.wash);
                ui.label(f.pad(10.0, 0.0, 6.0, 0.0), &frame.formula, 11.5, Font::Mono, t.ink);
                ui.tooltip(f, frame.formula.clone());
            }
            let art = Rect::new(stage.x + 24.0, top, w - 48.0, row.y - top - 14.0);
            if art.h > 40.0 {
                let moving = !ui.state.reduced_motion && ui.input.time > 0.0 && (self.player.playing || ui.hover(stage));
                let at = moving.then_some(ui.input.time as f32);
                crate::components::emblem::large(ui, art, &shown, at);
                if moving {
                    ui.state.animating = true;
                }
            }
            let names: Vec<String> = film.iter().map(|f| f.head.clone()).collect();
            let mut step = self.step;
            self.player.bar(ui, Rect::new(a.x, stage.bottom() + 6.0, w, 40.0), id("explain-film"), &mut step, film.len(), [10.0, 6.5, 4.0], accent, &|k| names.get(k).cloned().unwrap_or_default());
            self.step = step;
            let mut cy = stage.bottom() + 54.0;

            if !actions.is_empty() {
                ui.label(ui.at(a, 0.0, w, cy, 20.0), &format!("{head} · {}", crate::lang::digits(&actions.len().to_string())), 12.5, Font::Bold, t.ink2);
                cy += 26.0;
                for (s, (x, y, cw)) in actions.iter().zip(&places) {
                    let (label, cap) = split_action_cap(s);
                    let b = ui.at(a, *x, *cw, cy + y, 28.0);
                    ui.canvas.fill_round_rect(b, 14.0, t.surface);
                    ui.canvas.stroke_round_rect(b, 14.0, 1.0, accent.with_alpha(0.35));
                    let d = ui.at(b, 11.0, 8.0, b.y + 10.0, 8.0);
                    ui.canvas.fill_circle(d.x + 4.0, d.y + 4.0, 3.5, accent);
                    ui.label(ui.at(b, 25.0, cw - 32.0, b.y, b.h), label, 12.0, Font::Medium, t.ink);
                    if let Some(c) = cap {
                        ui.tooltip(b, crate::util::ltr(c.to_string()));
                    }
                }
                if let Some(l) = &toggle {
                    toggle_actions |= ui.button(ui.at(a, toggle_at.0, toggle_w, cy + toggle_at.1, 28.0), l, ButtonKind::Ghost);
                }
                cy += do_h - 26.0;
            }
            if !related.is_empty() {
                ui.label(ui.at(a, 0.0, w, cy, 20.0), &tr("Explore next"), 12.5, Font::Bold, t.ink2);
                cy += 26.0;
                let rw = (w - 10.0 * (next_cols - 1) as f32) / next_cols as f32;
                for (i, rv) in related.iter().enumerate() {
                    let meta = super::meta().iter().find(|m| m.name == *rv);
                    let col = explain_group_color(meta.map_or("Learn", |m| m.group), t.series, t.dark);
                    let name = tr_dyn(crate::shell::sidebar::display_name(rv));
                    let b = ui.at(a, (i % next_cols) as f32 * (rw + 10.0), rw, cy + (i / next_cols) as f32 * 50.0, 42.0);
                    let hot = ui.hover(b);
                    ui.canvas.fill_round_rect(b, 10.0, if hot { t.surface.mix(col, 0.10) } else { t.surface });
                    ui.canvas.stroke_round_rect(b, 10.0, 1.0, col.with_alpha(if hot { 0.7 } else { 0.25 }));
                    let ir = ui.at(b, 8.0, 26.0, b.y + 8.0, 26.0);
                    ui.canvas.fill_round_rect(ir, 7.0, col.with_alpha(0.14));
                    crate::shell::icons::draw_for_view(ui, rv, ir.inset(5.0), col);
                    ui.label(ui.at(b, 44.0, rw - 70.0, b.y, b.h), &name, 13.0, Font::Medium, t.ink);
                    draw_explain_chevron(ui.canvas, ui.at(b, rw - 22.0, 12.0, b.y + 15.0, 12.0), if hot { col } else { t.muted }, ui.state.rtl);
                    if hot {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(b, meta.map(|m| tr_dyn(m.hint)).unwrap_or_default());
                    }
                    if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &name, false) {
                        picked_view = Some(rv.to_string());
                    }
                }
                cy += next_h - 26.0;
            }
            cy + 4.0 - a.y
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
    }
}

/// One moment of the film about a page: a short name, what is said, and for a word of the page
/// its formula and its place among the words.
struct Frame {
    head: String,
    say: String,
    formula: String,
    word: Option<usize>,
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
