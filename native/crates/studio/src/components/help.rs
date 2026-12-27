//! Rich Markdown `ⓘ` info buttons and floating hover cards.
//!
//! Place `help::info(ui, rect, title, markdown)` beside any button, section header, or input
//! field. On hover, a styled Markdown card (headings, bold spans, inline `code` pills, bullets,
//! numbered steps, and `>` tip callouts) renders above everything at the end of `Studio::frame`.
//! Zero allocations occur unless the pointer is actually hovering an `ⓘ` icon.

use std::cell::{Cell, RefCell};

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use crate::lang::tr;

#[derive(Clone)]
struct PendingHelp {
    anchor: Rect,
    title: String,
    markdown: String,
}

thread_local! {
    static HOVERED: RefCell<Option<PendingHelp>> = const { RefCell::new(None) };
    static ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Clear any stale hover state at the start of a frame.
pub fn begin_frame() {
    HOVERED.with(|h| *h.borrow_mut() = None);
}

/// Enable or disable `ⓘ` hover icons and floating Markdown explanation cards for the current frame.
pub fn set_enabled(on: bool) {
    ENABLED.with(|e| e.set(on));
    if !on {
        begin_frame();
    }
}

/// Draw a crisp 16×16 circular `ⓘ` icon centered inside `r`. When hovered, queues a rich
/// Markdown explanation card to render above the frame.
pub fn info(ui: &mut Ui, r: Rect, title: &str, markdown: impl FnOnce() -> String) {
    if !ENABLED.with(Cell::get) {
        return;
    }
    let t = ui.theme.clone();
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let rad = (r.w.min(r.h) * 0.5 - 1.5).clamp(5.5, 7.5);
    let hot = ui.hover(r);
    if hot {
        ui.set_cursor(Cursor::Hand);
        ui.canvas.fill_circle(cx, cy, rad + 1.5, t.series.with_alpha(if t.dark { 0.24 } else { 0.14 }));
    }
    let col = if hot { t.series_strong } else { t.muted.with_alpha(0.78) };
    ui.canvas.stroke_circle(cx, cy, rad, 1.25, col);
    ui.canvas.fill_circle(cx, cy - rad * 0.42, 1.0, col);
    ui.canvas.line(cx, cy - rad * 0.08, cx, cy + rad * 0.48, 1.35, col);
    if hot {
        // Suppress plain tooltips while showing the rich Markdown card.
        ui.state.tooltip = None;
        let md = markdown();
        HOVERED.with(|h| {
            *h.borrow_mut() = Some(PendingHelp {
                anchor: r,
                title: title.to_string(),
                markdown: md,
            });
        });
    }
}

/// Convenience helper placing a 16×16 `ⓘ` icon at `(x, y)`.
pub fn info_at(ui: &mut Ui, x: f32, y: f32, title: &str, markdown: impl FnOnce() -> String) {
    info(ui, Rect::new(x, y, 16.0, 16.0), title, markdown);
}

/// Build a structured Markdown explanation + usage guide for any Studio view.
pub fn view_guide(title: &str, subtitle: &str) -> String {
    let what = tr("What it does");
    let how = tr("How to use");
    let desc = if subtitle.is_empty() { title } else { subtitle };
    let steps = match title {
        "Convert" => format!(
            "### {what}\n{desc}\n### {how}\n1. Pick a model in **Input** (click `Browse…` or `Use open model`).\n2. Choose a target **Format** (`GGUF`, `MLX`, or `Hugging Face`) and **Preset** (e.g. `Q4_K_M`).\n3. Review the live size & RAM estimate on the right, then click **Quantise**.\n> Every job streams from disk so models larger than RAM work cleanly."
        ),
        "Architecture map" => format!(
            "### {what}\n{desc}\n### {how}\n1. Click any block or format card to inspect its exact tensor layout.\n2. Scroll or pinch to zoom across layers and sub-modules.\n3. Use **Watch live** during Convert jobs to see tensors stream in real time."
        ),
        "Live" => format!(
            "### {what}\n{desc}\n### {how}\n1. Enter a prompt and press **Run** to watch tokens generate step by step.\n2. Adjust **Temperature**, **Top-k**, or **Top-p** to reshape next-token probabilities live.\n3. Scrub the timeline bar to inspect any previous token's attention and logit lens."
        ),
        "Chat" => format!(
            "### {what}\n{desc}\n### {how}\n1. Type a message and press `Enter` to chat locally with the open model.\n2. Click any generated token to jump straight to **Attention** or **Logit lens** for that step.\n> Runs 100% offline using ModelDive's built-in engine."
        ),
        "3-D world" => format!(
            "### {what}\n{desc}\n### {how}\n1. Give it an input: a prompt, a picture, a sound, a table row or whatever the open model reads. Its own example works too.\n2. Drag to orbit, scroll to walk in, and click a layer to see its numbers.\n3. Pair with **Headset** to walk inside the scene in WebXR VR."
        ),
        "Algorithms" => format!(
            "### {what}\n{desc}\n### {how}\n1. Search or filter **1,041** interactive algorithms by category.\n2. Press **Play** or scrub step by step to watch live swaps, paths, and code highlights.\n3. Switch to **Race** mode to compare empirical `O(n)` curves head to head."
        ),
        "Bioinformatics" => format!(
            "### {what}\n{desc}\n### {how}\n1. Search **UniProt / AlphaFold DB / RCSB PDB** or pick a quick-start protein (`TP53`, `HBA1`, `INS`).\n2. Orbit the 3-D structure coloured by **pLDDT** confidence (`>90` very high, `<50` disordered) or **InterPro** domains.\n3. Inspect **PAE** rigid-domain maps, compare against experimental PDB (`TM-score`, `RMSD`, `lDDT`), or browse genomic tracks."
        ),
        "Logit lens" => format!(
            "### {what}\n{desc}\n### {how}\n1. Enter a prompt and watch every layer's intermediate prediction emerge from early syntax to final answer.\n2. Click any token cell to inspect the full top-k distribution at that exact `(layer, position)`.\n> Great for spotting where factual recall or reasoning clicks into place."
        ),
        "Attention" => format!(
            "### {what}\n{desc}\n### {how}\n1. Scrub the **Layer** slider and click any head thumbnail in the scrollable grid on the left.\n2. Hover cells in the main heatmap to read exact `query → key` attention weights.\n3. Use **Open in…** to inspect that exact `(layer, head)` in Heads, Patching, or 3-D World."
        ),
        "Attribution" => format!(
            "### {what}\n{desc}\n### {how}\n1. Click any token in the prompt strip, or click any candidate in **Top guesses** on the right to switch the target token.\n2. Solid bars show **Attention** contribution; lighter bars show **Feed-Forward (MLP)** logit push per layer."
        ),
        "What it relies on" => format!(
            "### {what}\n{desc}\n### {how}\n1. The model's own example is measured at once; give a file, a text or another row to ask about yours.\n2. Orange parts speak for the answer, blue ones against it. Click a part to take it out and run again.\n3. **Is it true?** takes the heaviest parts out first and compares with random orders; **How steady** looks for the smallest change that turns the answer; **Layers** leaves out one layer at a time."
        ),
        "Routing" => format!(
            "### {what}\n{desc}\n### {how}\n1. Open a Mixture-of-Experts (`MoE`) model to see which experts fire for every token across every layer.\n2. Click a layer or token to inspect load balance, top-k router weights, and specialist clusters."
        ),
        "Patching" => format!(
            "### {what}\n{desc}\n### {how}\n1. Enter a **clean** prompt and a **corrupted** prompt with the **same token count**, plus their expected answers.\n2. Press **Patch** to sweep every `(layer, token)` and locate the exact causal bottleneck restoring the clean answer."
        ),
        "Steering" => format!(
            "### {what}\n{desc}\n### {how}\n1. Give a positive concept (`+`) and contrasting concept (`-`), pick a mid-to-late layer, and set **Strength** (`±2.0..6.0` is usually coherent).\n2. Press **Write both** to compare plain vs. steered generations side by side."
        ),
        "Circuits" => format!(
            "### {what}\n{desc}\n### {how}\n1. Use **Graph** for causal edge flow (`Tokens → Components → Answer`), **Why A, not B** for contrast attribution, and **Tuned lens** to train per-layer calibrated readouts.\n> Higher `KL divergence (nats)` indicates sharper belief updates at that layer."
        ),
        "Features" => format!(
            "### {what}\n{desc}\n### {how}\n1. Train or load a **Sparse Autoencoder (`SAE`)** on any layer (`TopK` or `ReLU + L1`) to decompose polysemantic neurons into interpretable concepts.\n2. Inspect max-activating corpus examples, boost/clamp individual features live, or compare checkpoints with **Linear CKA**."
        ),
        "Train" => format!(
            "### {what}\n{desc}\n### {how}\n1. Choose **Fine-tune** (`LoRA`, `QLoRA`, `DPO`, `SimPO`, `ORPO`) or full **Recipe** training and point to a local `.jsonl` dataset.\n2. Click **Estimate** first to verify VRAM & throughput before pressing **Start**.\n> Watch update-to-weight ratio (`~1e-3` healthy) and dead-neuron share in real time."
        ),
        "Edit" => format!(
            "### {what}\n{desc}\n### {how}\n1. Pick an edit operation (`Prune heads/neurons`, `Remove layers`, `Fact ROME`, `Steering/Direction`, `Freeze`) and click **Add to recipe**.\n2. Click **Preview** to measure before/after output shifts safely in memory.\n3. Click **Apply to a copy** to write a new edited checkpoint without modifying your original weights."
        ),
        "Mindbreaker" => format!(
            "### {what}\n{desc}\n### {how}\n1. The model lies in pieces. **Drag** a block to a new place, onto **Double**, or onto **Take out**; the scene and the list do the same.\n2. Type an input and press **Ask both**: the answer of the model as it was stands next to the answer of the changed one.\n3. **Shape** turns a piece up or down, **Weights** changes single numbers, rows and heads, **Behaviour** finds a habit and takes it out, **Teach** trains on your own data, **Measure** compares both models.\n4. **Save and more** keeps a copy, or uses the changed model in the whole app.\n> Every step can be undone, and the original file never changes."
        ),
        "Model surgery" => format!(
            "### {what}\n{desc}\n### {how}\n1. Describe an edit goal in plain language (e.g. prune redundant heads or inject a fact edit) and click **Plan**.\n2. Review each proposed surgery step and its estimated parameter impact before running."
        ),
        "Canvas" => format!(
            "### {what}\n{desc}\n### {how}\n1. Pick a starter **Template** or drag blocks from the left capability palette onto the graph.\n2. Wire typed output ports to input ports and press **Run** to execute the full pipeline with live previews on every node."
        ),
        "Agent lab" => format!(
            "### {what}\n{desc}\n### {how}\n1. Load a bundled sample trace (`Claude Code`, `OpenTelemetry`, `LangSmith`) or ask **✦ Ask AI (`{}`)** to watch live calls stream in.\n2. Click any node to inspect prompts, tool outputs, token cost, and prompt-cache hit ratio; click empty canvas to close.",
            crate::lang::shortcuts("⌘J")
        ),
        "Math" => format!(
            "### {what}\n{desc}\n### {how}\n1. Inspect exact typeset LaTeX equations derived directly from the open model's tensors (**Formulas**, **Step through**, **Whole model**).\n2. Switch to **Physics** anytime without a model to explore interactive PDE & optimisation demos, or export equations as Markdown / LaTeX / Jupyter."
        ),
        "Serve" => format!(
            "### {what}\n{desc}\n### {how}\n1. Toggle the local server on `127.0.0.1` to expose `/v1/chat/completions` and `/mcp`.\n2. Copy your scoped bearer token for OpenAI SDKs, Claude, or custom agents.\n> Binds strictly to localhost for privacy."
        ),
        "Design" => format!(
            "### {what}\n{desc}\n### {how}\n1. Pick a starter architecture template or add Transformer / SSM / MoE blocks.\n2. Watch live **parameter count**, **FLOPs**, and **KV-cache VRAM** update instantly.\n3. Export the architecture or send it straight to **Train**."
        ),
        "Datasets" | "Datasets 3-D" => format!(
            "### {what}\n{desc}\n### {how}\n1. Drop or open any `JSONL`, `CSV`, `Parquet`, `Arrow`, or Kaggle dataset.\n2. Filter columns, check distributions, and spot duplicates or contamination.\n3. Explore embeddings interactively in **Datasets 3-D**."
        ),
        "Overview" => format!(
            "### {what}\n{desc}\n### {how}\n1. Check the top summary strip for **parameter count**, **architecture**, **context window**, and **quantisation**.\n2. Scan layer health and memory footprint to verify how comfortably the model fits on your machine.\n3. Jump straight into **Live**, **Attention**, or **Convert** from the sidebar or quick actions.\n> Everything is read straight from the local weights with zero cloud uploads."
        ),
        "Tutorial" => format!(
            "### {what}\n{desc}\n### {how}\n1. Pick any visual lesson card — start with **How a neural network turns words into predictions**.\n2. Press **Play** or step through the live animation to watch tokens, embeddings, and probabilities update in real time.\n3. Open the **Visual Glossary** tab anytime to explore 100+ AI concepts with interactive diagrams.\n> Works completely offline without downloading a model."
        ),
        "Model zoo" => format!(
            "### {what}\n{desc}\n### {how}\n1. Browse curated open-weight models filtered by **task**, **size**, and **hardware fit** for your computer.\n2. Compare parameter size and estimated RAM before downloading.\n3. Click **Download & Open** to fetch directly from Hugging Face into ModelDive."
        ),
        "Hardware" => format!(
            "### {what}\n{desc}\n### {how}\n1. Inspect your CPU cores, unified/GPU memory, and bandwidth headroom.\n2. Check which quantisation presets (`Q4_K_M`, `Q8_0`, `BF16`) fit comfortably in RAM."
        ),
        _ => format!(
            "### {what}\n{desc}\n### {how}\n- Use the controls in the toolbar above to configure and run this view.\n- Press `{}` to jump to any other view or action, or click **✦ Explain this** to ask AI with live screen context.",
            crate::lang::shortcuts("⌘K")
        ),
    };
    steps
}

#[derive(Debug)]
enum Block<'a> {
    Heading(&'a str),
    Bullet(&'a str),
    Numbered(&'a str, &'a str),
    Tip(&'a str),
    Paragraph(&'a str),
}

#[derive(Debug, Clone, Copy)]
enum SpanKind {
    Plain,
    Bold,
    Code,
}

fn parse_blocks(md: &str) -> Vec<Block<'_>> {
    let mut out = Vec::new();
    for raw in md.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(h) = line.strip_prefix("### ").or_else(|| line.strip_prefix("## ")).or_else(|| line.strip_prefix("# ")) {
            out.push(Block::Heading(h.trim()));
        } else if let Some(tip) = line.strip_prefix("> ") {
            out.push(Block::Tip(tip.trim()));
        } else if let Some(b) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            out.push(Block::Bullet(b.trim()));
        } else if let Some((num, rest)) = split_numbered(line) {
            out.push(Block::Numbered(num, rest));
        } else {
            out.push(Block::Paragraph(line));
        }
    }
    out
}

fn split_numbered(line: &str) -> Option<(&str, &str)> {
    let dot = line.find(". ")?;
    let num = &line[..dot];
    if !num.is_empty() && num.len() <= 2 && num.bytes().all(|b| b.is_ascii_digit()) {
        Some((num, line[dot + 2..].trim()))
    } else {
        None
    }
}

/// Tokenise inline `**bold**` and `` `code` `` spans within a line.
fn parse_spans(text: &str) -> Vec<(SpanKind, &str)> {
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = text.as_bytes();
    let mut plain_start = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            if let Some(end) = text[i + 1..].find('`') {
                if i > plain_start {
                    out.push((SpanKind::Plain, &text[plain_start..i]));
                }
                let inner = &text[i + 1..i + 1 + end];
                if !inner.is_empty() {
                    out.push((SpanKind::Code, inner));
                }
                i += end + 2;
                plain_start = i;
                continue;
            }
        } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            if let Some(end) = text[i + 2..].find("**") {
                if i > plain_start {
                    out.push((SpanKind::Plain, &text[plain_start..i]));
                }
                let inner = &text[i + 2..i + 2 + end];
                if !inner.is_empty() {
                    out.push((SpanKind::Bold, inner));
                }
                i += end + 4;
                plain_start = i;
                continue;
            }
        }
        i += 1;
    }
    if plain_start < text.len() {
        out.push((SpanKind::Plain, &text[plain_start..]));
    }
    out
}

/// Lay out or draw inline-formatted Markdown spans with clean word wrapping. Returns total height.
fn render_inline(ui: &mut Ui, x: f32, y: f32, max_w: f32, text: &str, size: f32, base_col: Color, draw: bool) -> f32 {
    let t = ui.theme.clone();
    let lh = size * 1.48;
    let spans = parse_spans(text);
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let space_w = ui.text_width(" ", size, Font::Regular);

    for (kind, seg) in spans {
        match kind {
            SpanKind::Code => {
                let code_sz = (size - 0.8).max(10.0);
                let tw = ui.text_width(seg, code_sz, Font::Mono);
                let pw = (tw + 8.0).min(max_w);
                if cx > 0.0 && cx + pw > max_w {
                    cx = 0.0;
                    cy += lh;
                }
                if draw {
                    let pill = Rect::new(x + cx, y + cy + 1.0, pw, lh - 2.0);
                    ui.canvas.fill_round_rect(pill, 4.0, t.series.with_alpha(if t.dark { 0.18 } else { 0.10 }));
                    ui.canvas.stroke_round_rect(pill, 4.0, 0.8, t.series.with_alpha(if t.dark { 0.34 } else { 0.22 }));
                    ui.label_center(pill, seg, code_sz, Font::Mono, t.series_strong);
                }
                cx += pw + 3.0;
            }
            SpanKind::Plain | SpanKind::Bold => {
                let font = if matches!(kind, SpanKind::Bold) { Font::Bold } else { Font::Regular };
                let col = if matches!(kind, SpanKind::Bold) { t.ink } else { base_col };
                let mut first = true;
                for word in seg.split_whitespace() {
                    let ww = ui.text_width(word, size, font);
                    let lead = if !first || (cx > 0.0 && seg.starts_with(' ')) { space_w } else { 0.0 };
                    first = false;
                    if cx > 0.0 && cx + lead + ww > max_w {
                        cx = 0.0;
                        cy += lh;
                    } else {
                        cx += lead;
                    }
                    if draw {
                        ui.label(Rect::new(x + cx, y + cy, (max_w - cx).max(ww), lh), word, size, font, col);
                    }
                    cx += ww;
                }
                if seg.ends_with(' ') && cx > 0.0 && cx + space_w <= max_w {
                    cx += space_w;
                }
            }
        }
    }
    cy + lh
}

/// Measure or draw all parsed Markdown blocks inside `(x, y, w)`. Returns total height.
fn layout_markdown(ui: &mut Ui, x: f32, y: f32, w: f32, blocks: &[Block<'_>], draw: bool) -> f32 {
    let t = ui.theme.clone();
    let mut cy = 0.0f32;
    for (idx, b) in blocks.iter().enumerate() {
        match b {
            Block::Heading(h) => {
                if idx > 0 {
                    cy += 6.0;
                }
                if draw {
                    ui.label(Rect::new(x, y + cy, w, 16.0), &h.to_uppercase(), 10.0, Font::Bold, t.series_strong);
                }
                cy += 18.0;
            }
            Block::Bullet(text) => {
                let indent = 13.0;
                let bh = render_inline(ui, x + indent, y + cy, (w - indent).max(40.0), text, 11.8, t.ink2, draw);
                if draw {
                    ui.canvas.fill_circle(x + 4.5, y + cy + 8.5, 2.2, t.series);
                }
                cy += bh + 3.0;
            }
            Block::Numbered(num, text) => {
                let indent = 22.0;
                let bh = render_inline(ui, x + indent, y + cy, (w - indent).max(40.0), text, 11.8, t.ink2, draw);
                if draw {
                    let pill = Rect::new(x, y + cy + 1.5, 16.0, 15.0);
                    ui.canvas.fill_round_rect(pill, 7.5, t.series.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                    ui.label_center(pill, num, 9.5, Font::Bold, t.series_strong);
                }
                cy += bh + 4.0;
            }
            Block::Tip(text) => {
                cy += 4.0;
                let inner_w = (w - 20.0).max(40.0);
                let th = render_inline(ui, x + 12.0, y + cy + 6.0, inner_w, text, 11.3, t.ink2, false);
                let box_h = th + 12.0;
                if draw {
                    let br = Rect::new(x, y + cy, w, box_h);
                    ui.canvas.fill_round_rect(br, 7.0, t.series.with_alpha(if t.dark { 0.14 } else { 0.08 }));
                    ui.canvas.fill_round_rect(Rect::new(br.x, br.y + 3.0, 3.0, br.h - 6.0), 1.5, t.series);
                    render_inline(ui, x + 12.0, y + cy + 6.0, inner_w, text, 11.3, t.ink2, true);
                }
                cy += box_h + 4.0;
            }
            Block::Paragraph(text) => {
                let ph = render_inline(ui, x, y + cy, w, text, 11.8, t.ink2, draw);
                cy += ph + 4.0;
            }
        }
    }
    cy
}

/// Draw the hovered Markdown help card above everything at the end of `Studio::frame`.
pub fn draw_card(ui: &mut Ui) {
    let pending = HOVERED.with(|h| h.borrow_mut().take());
    if !ENABLED.with(Cell::get) {
        return;
    }
    let Some(p) = pending else { return };
    let t = ui.theme.clone();
    let (win_w, win_h) = ui.canvas.size();
    let card_w = 356.0f32.min((win_w - 24.0).max(220.0));
    let pad = 14.0;
    let inner_w = (card_w - pad * 2.0).max(160.0);
    let blocks = parse_blocks(&p.markdown);

    let prev_rtl = ui.state.rtl;
    ui.state.rtl = false;
    let body_h = layout_markdown(ui, 0.0, 0.0, inner_w, &blocks, false);
    let header_h = 26.0;
    let card_h = (pad * 2.0 + header_h + 8.0 + body_h).min(win_h - 24.0);

    // Position cleanly below anchor (or above if near the bottom edge), clamped inside the window.
    let mut cx = p.anchor.x - 16.0;
    if cx + card_w > win_w - 12.0 {
        cx = win_w - card_w - 12.0;
    }
    cx = cx.max(12.0);
    let mut cy = p.anchor.bottom() + 8.0;
    if cy + card_h > win_h - 12.0 {
        cy = (p.anchor.y - card_h - 8.0).max(12.0);
    }
    let card = Rect::new(cx, cy, card_w, card_h);

    // Soft drop shadow + surface + subtle top accent hairline.
    ui.canvas.fill_round_rect(
        Rect::new(card.x, card.y + 6.0, card.w, card.h),
        12.0,
        Color::rgba(0, 0, 0, if t.dark { 0.45 } else { 0.18 }),
    );
    ui.canvas.fill_round_rect(card, 12.0, t.surface);
    ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
    ui.canvas.fill_round_rect(Rect::new(card.x + 14.0, card.y, card.w - 28.0, 2.2), 1.1, t.series.with_alpha(0.75));

    // Title row with mini info badge.
    let hx = card.x + pad;
    let hy = card.y + pad;
    ui.canvas.fill_circle(hx + 8.0, hy + 10.0, 8.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.14 }));
    ui.canvas.fill_circle(hx + 8.0, hy + 6.8, 1.0, t.series_strong);
    ui.canvas.line(hx + 8.0, hy + 9.2, hx + 8.0, hy + 13.5, 1.4, t.series_strong);
    ui.label(Rect::new(hx + 22.0, hy, inner_w - 22.0, 20.0), &p.title, 13.5, Font::Bold, t.ink);
    ui.canvas.fill_rect(Rect::new(hx, hy + header_h, inner_w, 1.0), t.border);

    // Clip and render Markdown body.
    let body_rect = Rect::new(hx, hy + header_h + 8.0, inner_w, (card.bottom() - (hy + header_h + 8.0) - pad * 0.5).max(10.0));
    ui.canvas.push_clip(body_rect);
    layout_markdown(ui, body_rect.x, body_rect.y, body_rect.w, &blocks, true);
    ui.canvas.pop_clip();
    ui.state.rtl = prev_rtl;
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

    #[test]
    fn parses_markdown_blocks_and_spans() {
        let md = "### What it does\nQuantises **GGUF** with `Q4_K_M`.\n### How to use\n1. Pick `Input`.\n- Check estimate.\n> Streams from disk.";
        let blocks = parse_blocks(md);
        assert_eq!(blocks.len(), 6);
        let spans = parse_spans("Quantises **GGUF** with `Q4_K_M`.");
        assert_eq!(spans.len(), 5);
    }

    #[test]
    fn renders_hover_card_without_panicking() {
        let mut canvas = Canvas::new(800, 600, 2.0);
        let mut text = Text::new();
        let theme = Theme::dark();
        let input = Input { mouse: (50.0, 50.0), ..Default::default() };
        let mut state = UiState::default();
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        begin_frame();
        set_enabled(true);
        info(&mut ui, Rect::new(42.0, 42.0, 16.0, 16.0), "Convert", || view_guide("Convert", "Quantise models"));
        draw_card(&mut ui);

        // When disabled, hovering `info` must not evaluate the Markdown closure or queue a card.
        begin_frame();
        set_enabled(false);
        let mut ran = false;
        info(&mut ui, Rect::new(42.0, 42.0, 16.0, 16.0), "Convert", || {
            ran = true;
            String::from("should not run")
        });
        assert!(!ran);
        assert!(HOVERED.with(|h| h.borrow().is_none()));
        set_enabled(true);
    }
}
