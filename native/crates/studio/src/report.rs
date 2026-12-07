//! One-click Research Investigation Report export (self-contained HTML print-to-PDF with inline
//! SVG metric charts, plus GitHub-flavored Markdown). Zero external assets or network calls.

use std::fmt::Write as _;
use std::path::Path;

use modeldive_core::Json;

use crate::results::Record;

pub struct ReportInput<'a> {
    pub model_name: &'a str,
    pub model_path: &'a str,
    pub model_summary: Option<Json>,
    pub active_view: &'a str,
    pub active_data: Option<Json>,
    pub companion_view: Option<&'a str>,
    pub companion_data: Option<Json>,
    pub prompt: &'a str,
    pub layer: usize,
    pub head: usize,
    pub token: usize,
    pub results: Vec<Record>,
    pub notes_md: String,
}

fn esc_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn esc_md_cell(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.trim().chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '`' => out.push_str("\\`"),
            '\n' => out.push(' '),
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out
}

/// Compute a Markdown backtick fence longer than any consecutive run of backticks inside `body`.
fn md_fence(body: &str) -> String {
    let mut best = 0usize;
    let mut cur = 0usize;
    for b in body.bytes() {
        if b == b'`' {
            cur += 1;
            best = best.max(cur);
        } else {
            cur = 0;
        }
    }
    "`".repeat((best + 1).max(3))
}

/// Extract up to `limit` scalar numeric metrics (`(key, value)`) from a structured view JSON payload.
fn extract_numeric_metrics(j: &Json, limit: usize) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    fn walk(prefix: &str, v: &Json, out: &mut Vec<(String, f64)>, limit: usize, depth: usize) {
        if out.len() >= limit || depth > 2 {
            return;
        }
        if let Json::Object(fields) = v {
            for (k, val) in fields {
                if out.len() >= limit {
                    break;
                }
                let label = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                if let Some(n) = val.as_f64().filter(|n| n.is_finite()) {
                    out.push((label, n));
                } else if matches!(val, Json::Object(_)) {
                    walk(&label, val, out, limit, depth + 1);
                }
            }
        }
    }
    walk("", j, &mut out, limit, 0);
    out
}

fn format_num(v: f64) -> String {
    if !v.is_finite() {
        return "—".into();
    }
    if v.abs() >= 1e9 {
        format!("{:.2}B", v / 1e9)
    } else if v.abs() >= 1e6 {
        format!("{:.2}M", v / 1e6)
    } else if (v - v.round()).abs() < 1e-6 && v.abs() < 1e9 {
        format!("{:.0}", v)
    } else if v.abs() >= 100.0 {
        format!("{:.1}", v)
    } else {
        format!("{:.4}", v)
    }
}

fn render_svg_bars(metrics: &[(String, f64)]) -> String {
    if metrics.is_empty() {
        return String::new();
    }
    let has_neg = metrics.iter().any(|(_, v)| *v < 0.0);
    let max_abs = metrics.iter().map(|(_, v)| v.abs()).fold(0.0f64, f64::max);
    let row_h = 26usize;
    let h = metrics.len() * row_h + 16;
    let bar_x = 210.0f64;
    let bar_span = 320.0f64;
    let zero_x = if has_neg { bar_x + bar_span * 0.5 } else { bar_x };
    let half_span = if has_neg { bar_span * 0.5 } else { bar_span };
    let mut svg = String::new();
    let _ = write!(
        svg,
        "<svg class=\"chart\" viewBox=\"0 0 680 {h}\" width=\"100%\" role=\"img\" aria-label=\"Metrics chart\">"
    );
    // Draw zero baseline axis.
    let _ = write!(
        svg,
        "<line x1=\"{zero_x:.1}\" y1=\"4\" x2=\"{zero_x:.1}\" y2=\"{}\" stroke=\"var(--border)\" stroke-width=\"1\"/>",
        h - 4
    );
    for (i, (k, v)) in metrics.iter().enumerate() {
        let y = 8 + i * row_h;
        let frac = if max_abs > 0.0 && *v != 0.0 {
            (v.abs() / max_abs).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bw = (frac * half_span).round();
        let rx = if *v < 0.0 { zero_x - bw } else { zero_x };
        let label = esc_html(&k.chars().take(28).collect::<String>());
        let val = esc_html(&format_num(*v));
        let fill = if *v < 0.0 { "#d9534f" } else { "#2b7de9" };
        let _ = write!(svg, "<text x=\"0\" y=\"{}\" class=\"lbl\">{label}</text>", y + 13);
        if bw > 0.0 {
            let _ = write!(
                svg,
                "<rect x=\"{rx:.1}\" y=\"{}\" width=\"{bw:.1}\" height=\"16\" rx=\"4\" fill=\"{fill}\" opacity=\"0.85\"/>",
                y + 1
            );
        }
        let _ = write!(svg, "<text x=\"542\" y=\"{}\" class=\"val\">{val}</text>", y + 13);
    }
    svg.push_str("</svg>");
    svg
}

/// Build a self-contained, offline, print-to-PDF-ready HTML Research Investigation Report.
pub fn render_html(input: &ReportInput<'_>) -> String {
    let lang = crate::lang::language();
    let dir = if lang.rtl { "rtl" } else { "ltr" };
    let model = if input.model_name.is_empty() { "No model open" } else { input.model_name };
    let mut html = String::with_capacity(8192);
    let title = format!("ModelDive Research Report — {model}");
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="{}" dir="{dir}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{}</title>
<style>
:root {{ --bg:#ffffff; --card:#f7f8fa; --ink:#17191c; --muted:#5b626d; --border:#e2e6ec; --accent:#2b7de9; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111317; --card:#1a1d24; --ink:#edf0f5; --muted:#9aa3b2; --border:#2a2f3a; --accent:#4e9af1; }} }}
@media print {{ :root {{ --bg:#ffffff; --card:#ffffff; --ink:#111111; --muted:#444444; --border:#cccccc; --accent:#1b5ec4; }} body {{ max-width:none; padding:0; }} .no-print {{ display:none; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0 auto; max-width:920px; padding:32px 24px 64px; background:var(--bg); color:var(--ink); font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
h1 {{ margin:0 0 4px; font-size:24px; letter-spacing:-0.02em; }}
h2 {{ margin:28px 0 10px; font-size:16px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
.meta {{ color:var(--muted); font-size:12.5px; margin-bottom:20px; }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px 18px; margin-bottom:16px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:start; padding:7px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
th {{ color:var(--muted); font-weight:600; width:26%; }}
code, pre {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12.5px; }}
pre {{ background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:12px; overflow-x:auto; white-space:pre-wrap; word-break:break-word; }}
.chart {{ display:block; margin:8px 0; }}
.chart .lbl {{ fill:var(--ink); font-size:12px; font-family:ui-monospace,Menlo,monospace; }}
.chart .val {{ fill:var(--muted); font-size:12px; font-family:ui-monospace,Menlo,monospace; }}
.pill {{ display:inline-block; padding:2px 8px; border-radius:999px; background:rgba(43,125,233,0.14); color:var(--accent); font-size:11.5px; font-weight:600; margin-inline-end:6px; }}
</style>
</head>
<body>
<h1>{}</h1>
<div class="meta">Generated by ModelDive v{} · Offline reproducible investigation report · Print or Save as PDF from your browser</div>
"#,
        lang.code,
        esc_html(&title),
        esc_html(&title),
        env!("CARGO_PKG_VERSION"),
    );

    // Reproducibility & Workspace Context Card
    html.push_str("<div class=\"card\"><h2>Reproducibility &amp; Workspace State</h2><table>");
    let _ = write!(html, "<tr><th>Model</th><td>{}</td></tr>", esc_html(model));
    if !input.model_path.is_empty() {
        let _ = write!(html, "<tr><th>Source Path</th><td><code>{}</code></td></tr>", esc_html(input.model_path));
    }
    if let Some(sum) = &input.model_summary {
        let fmt = sum.get("format").and_then(Json::as_str).unwrap_or("—");
        let params = sum.get("params").and_then(Json::as_f64).map(format_num).unwrap_or_else(|| "—".into());
        let tensors = sum.get("tensor_count").and_then(Json::as_i64).map(|n| n.to_string()).unwrap_or_else(|| "—".into());
        let _ = write!(
            html,
            "<tr><th>Model Summary</th><td><span class=\"pill\">{}</span><span class=\"pill\">{} params</span><span class=\"pill\">{} tensors</span></td></tr>",
            esc_html(&fmt.to_uppercase()),
            esc_html(&params),
            esc_html(&tensors),
        );
    }
    let _ = write!(html, "<tr><th>Primary View</th><td>{}</td></tr>", esc_html(input.active_view));
    if let Some(comp) = input.companion_view {
        let _ = write!(html, "<tr><th>Split Companion View</th><td>{}</td></tr>", esc_html(comp));
    }
    let _ = write!(
        html,
        "<tr><th>Synced Coordinates</th><td>Layer <code>{}</code> · Head <code>{}</code> · Token <code>#{}</code></td></tr>",
        input.layer, input.head, input.token
    );
    if !input.prompt.trim().is_empty() {
        let _ = write!(html, "<tr><th>Prompt</th><td><pre>{}</pre></td></tr>", esc_html(input.prompt));
    }
    html.push_str("</table></div>");

    // Primary & Companion Live View Data
    for (heading, data_opt) in [
        (format!("Active View Metrics — {}", input.active_view), &input.active_data),
        (
            input.companion_view.map(|c| format!("Split Companion Metrics — {c}")).unwrap_or_default(),
            &input.companion_data,
        ),
    ] {
        if heading.is_empty() {
            continue;
        }
        if let Some(data) = data_opt {
            let metrics = extract_numeric_metrics(data, 12);
            html.push_str("<div class=\"card\">");
            let _ = write!(html, "<h2>{}</h2>", esc_html(&heading));
            if !metrics.is_empty() {
                html.push_str(&render_svg_bars(&metrics));
            }
            let preview: String = data.to_pretty().chars().take(4000).collect();
            let _ = write!(html, "<details><summary>Structured View Snapshot (JSON)</summary><pre>{}</pre></details>", esc_html(&preview));
            html.push_str("</div>");
        }
    }

    // Stored Results History
    if !input.results.is_empty() {
        html.push_str("<div class=\"card\"><h2>Recorded Experiment Runs</h2><table><tr><th>Kind</th><th>Model</th><th>Run</th><th>Key Metrics</th><th>When</th></tr>");
        for rec in input.results.iter().take(24) {
            let mlist: String = rec
                .metrics
                .iter()
                .take(4)
                .map(|(k, v)| format!("{k}: {}", format_num(*v)))
                .collect::<Vec<_>>()
                .join(" · ");
            let _ = write!(
                html,
                "<tr><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td><td>{}</td></tr>",
                esc_html(&rec.kind),
                esc_html(&rec.model),
                esc_html(&rec.title),
                esc_html(&mlist),
                esc_html(&rec.when),
            );
        }
        html.push_str("</table></div>");
    }

    // Investigator Notes
    if !input.notes_md.trim().is_empty() {
        let _ = write!(
            html,
            "<div class=\"card\"><h2>Investigator Notes</h2><pre>{}</pre></div>",
            esc_html(&input.notes_md)
        );
    }

    html.push_str("</body></html>\n");
    html
}

/// Build a clean GitHub-flavored Markdown Research Investigation Report.
pub fn render_markdown(input: &ReportInput<'_>) -> String {
    let model = if input.model_name.is_empty() { "No model open" } else { input.model_name };
    let mut md = String::with_capacity(4096);
    let _ = writeln!(md, "# ModelDive Research Report — {model}\n");
    let _ = writeln!(md, "_Generated by ModelDive v{}_\n", env!("CARGO_PKG_VERSION"));
    md.push_str("## Workspace & Reproducibility\n\n| Field | Value |\n| --- | --- |\n");
    let _ = writeln!(md, "| Model | {} |", esc_md_cell(model));
    if !input.model_path.is_empty() {
        let _ = writeln!(md, "| Path | `{}` |", esc_md_cell(input.model_path));
    }
    let _ = writeln!(md, "| Primary View | {} |", esc_md_cell(input.active_view));
    if let Some(comp) = input.companion_view {
        let _ = writeln!(md, "| Split Companion | {} |", esc_md_cell(comp));
    }
    let _ = writeln!(md, "| Coordinates | Layer `{}`, Head `{}`, Token `#{}` |", input.layer, input.head, input.token);
    if !input.prompt.trim().is_empty() {
        let p = input.prompt.trim().replace('\r', "");
        let fence = md_fence(&p);
        let _ = writeln!(md, "\n### Prompt\n\n{fence}\n{p}\n{fence}\n");
    }

    for (heading, data_opt) in [
        (format!("Active View Metrics ({})", input.active_view), &input.active_data),
        (
            input.companion_view.map(|c| format!("Split Companion Metrics ({c})")).unwrap_or_default(),
            &input.companion_data,
        ),
    ] {
        if heading.is_empty() {
            continue;
        }
        if let Some(data) = data_opt {
            let metrics = extract_numeric_metrics(data, 12);
            let _ = writeln!(md, "## {heading}\n");
            if !metrics.is_empty() {
                md.push_str("| Metric | Value |\n| --- | ---: |\n");
                for (k, v) in &metrics {
                    let _ = writeln!(md, "| `{}` | {} |", esc_md_cell(k), format_num(*v));
                }
                md.push('\n');
            }
        }
    }

    if !input.results.is_empty() {
        md.push_str("## Recorded Experiment Runs\n\n| Kind | Model | Title | Metrics | When |\n| --- | --- | --- | --- | --- |\n");
        for rec in input.results.iter().take(24) {
            let mlist: String = rec
                .metrics
                .iter()
                .take(4)
                .map(|(k, v)| format!("{k}: {}", format_num(*v)))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} |",
                esc_md_cell(&rec.kind),
                esc_md_cell(&rec.model),
                esc_md_cell(&rec.title),
                esc_md_cell(&mlist),
                esc_md_cell(&rec.when),
            );
        }
        md.push('\n');
    }

    if !input.notes_md.trim().is_empty() {
        md.push_str("## Investigator Notes\n\n");
        md.push_str(input.notes_md.trim());
        md.push('\n');
    }

    md
}

pub fn export_html(input: &ReportInput<'_>, path: &Path) -> Result<(), String> {
    modeldive_core::map::atomic_write(path, render_html(input).as_bytes()).map_err(|e| e.to_string())
}

pub fn export_markdown(input: &ReportInput<'_>, path: &Path) -> Result<(), String> {
    modeldive_core::map::atomic_write(path, render_markdown(input).as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn html_escapes_xss_and_embeds_svg_and_print_css() {
        let input = ReportInput {
            model_name: "Demo<script>alert(1)</script>",
            model_path: "/tmp/demo",
            model_summary: Some(obj! { "format" => "safetensors", "params" => 420_000i64, "tensor_count" => 40i64 }),
            active_view: "Logit lens",
            active_data: Some(obj! { "top_prob" => 0.87, "entropy" => 1.42 }),
            companion_view: Some("Attention"),
            companion_data: Some(obj! { "max_weight" => 0.91 }),
            prompt: "The capital of <b>France</b> is",
            layer: 2,
            head: 1,
            token: 4,
            results: vec![Record {
                kind: "benchmark".into(),
                id: "r1".into(),
                model: "Demo".into(),
                when: "2026-12-05".into(),
                title: "Speed".into(),
                metrics: vec![("tok_s".into(), 84.5)],
                detail: Json::Null,
            }],
            notes_md: "Layer 2 head 1 focuses on France.".into(),
        };
        let html = render_html(&input);
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("@media print"));
        assert!(html.contains("<svg class=\"chart\""));
        assert!(html.contains("Split Companion View"));

        let md = render_markdown(&input);
        assert!(md.contains("# ModelDive Research Report"));
        assert!(md.contains("| `top_prob` | 0.8700 |"));
        assert!(md.contains("Layer 2 head 1 focuses on France."));
    }

    #[test]
    fn markdown_fence_table_escape_and_negative_zero_svg_bars() {
        let svg = render_svg_bars(&[("neg".into(), -2.0), ("zero".into(), 0.0), ("pos".into(), 2.0)]);
        assert!(svg.contains("x1=\"370.0\""));
        assert!(svg.contains("x=\"210.0\""));
        assert!(svg.contains("x=\"370.0\""));
        // Zero value draws no bar rect (only 2 rects for neg and pos).
        assert_eq!(svg.matches("<rect ").count(), 2);

        let input = ReportInput {
            model_name: "A<b>`c`|\r",
            model_path: "",
            model_summary: None,
            active_view: "Test",
            active_data: None,
            companion_view: None,
            companion_data: None,
            prompt: "hello\n```\nworld\n```",
            layer: 0,
            head: 0,
            token: 0,
            results: vec![],
            notes_md: String::new(),
        };
        let md = render_markdown(&input);
        assert!(md.contains("````\nhello\n```\nworld\n```\n````"), "{md}");
        assert!(md.contains("A&lt;b&gt;\\`c\\`\\|"));
        let html = render_html(&input);
        assert!(html.contains("dir=\"ltr\"") || html.contains("dir=\"rtl\""));
    }
}
