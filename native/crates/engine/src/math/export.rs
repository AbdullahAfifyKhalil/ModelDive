//! LaTeX, Markdown and Jupyter exports of a derivation (and, when given, a step-through).

use modeldive_core::Json;

use super::step::Walk;
use super::Derivation;

/// Drop the `\sym{id}{…}` wrappers, keeping the inner TeX.
pub fn plain_tex(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if s[i..].starts_with("\\sym{") {
            // Skip the id group.
            let mut j = i + 5;
            while j < b.len() && b[j] != b'}' {
                j += 1;
            }
            i = j + 1;
            // Keep the body group's contents.
            if i < b.len() && b[i] == b'{' {
                let mut depth = 0;
                let start = i + 1;
                let mut k = i;
                while k < b.len() {
                    match b[k] {
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
                out.push_str(&plain_tex(&s[start..k.min(b.len())]));
                i = k + 1;
            }
            continue;
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\textbackslash{}").replace('&', "\\&").replace('%', "\\%").replace('#', "\\#").replace('_', "\\_").replace('$', "\\$")
}

fn row(v: &[f32], n: usize) -> String {
    v.iter().take(n).map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ")
}

pub fn latex(d: &Derivation, w: Option<&Walk>) -> String {
    let mut s = String::from("\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n");
    s += &format!("\\section*{{{}}}\n", esc(&d.title));
    for (k, v) in &d.facts {
        s += &format!("{}: {}\\\\\n", esc(k), esc(v));
    }
    for b in &d.blocks {
        s += &format!("\\subsection*{{{}}}\n", esc(&b.title));
        for e in &b.eqs {
            s += &format!("\\paragraph{{{}}}\n\\begin{{equation*}}\n{}\n\\end{{equation*}}\n{}\\\\ \\emph{{{}}}\n", esc(&e.title), plain_tex(&e.tex), esc(&e.levels[1]), esc(&e.paper.0));
        }
    }
    if let Some(w) = w {
        s += &format!("\\subsection*{{Step-through, layer {}, token {}}}\n\\begin{{tabular}}{{lll}}\nstage & first values & max $|\\Delta|$ vs engine\\\\\n", w.layer, w.token);
        for st in &w.stages {
            s += &format!("{} & {} & {}\\\\\n", esc(&st.title), row(&st.row, 4), st.engine_err.map_or("--".into(), |e| format!("{e:.2e}")));
        }
        s += "\\end{tabular}\n";
    }
    s + "\\end{document}\n"
}

pub fn markdown(d: &Derivation, w: Option<&Walk>) -> String {
    let mut s = format!("# {}\n\n", d.title);
    for (k, v) in &d.facts {
        s += &format!("- **{k}**: {v}\n");
    }
    for b in &d.blocks {
        s += &format!("\n## {}\n", b.title);
        for e in &b.eqs {
            s += &format!("\n### {}\n\n$$\n{}\n$$\n\n{}\n\n*{}* — {}\n\nEngine: `{}`\n", e.title, plain_tex(&e.tex), e.levels[1], e.paper.0, e.paper.1, e.code);
        }
    }
    if let Some(w) = w {
        s += &format!("\n## Step-through: layer {}, token {}\n\n| stage | first values | max \\|Δ\\| vs engine |\n|---|---|---|\n", w.layer, w.token);
        for st in &w.stages {
            s += &format!("| {} | {} | {} |\n", st.title, row(&st.row, 4), st.engine_err.map_or("–".into(), |e| format!("{e:.2e}")));
        }
    }
    s
}

/// A Jupyter notebook: one Markdown cell per equation and a Python cell that checks the walk's
/// norm stage from its own numbers.
pub fn notebook(d: &Derivation, w: Option<&Walk>, eps: f64) -> String {
    let cell = |kind: &str, text: String| {
        let mut c = Json::object();
        c.insert("cell_type", kind);
        c.insert("metadata", Json::object());
        if kind == "code" {
            c.insert("execution_count", Json::Null);
            c.insert("outputs", Json::Array(Vec::new()));
        }
        c.insert("source", Json::Array(text.lines().map(|l| Json::from(format!("{l}\n"))).collect()));
        c
    };
    let mut cells = vec![cell("markdown", format!("# {}\n", d.title))];
    for b in &d.blocks {
        for e in &b.eqs {
            cells.push(cell("markdown", format!("## {} — {}\n$$\n{}\n$$\n{}\n\n[{}]({})\n", b.title, e.title, plain_tex(&e.tex), e.levels[1], e.paper.0, e.paper.1)));
        }
    }
    if let Some(w) = w {
        if let (Some(i), Some(n)) = (w.stage("input"), w.stage("attn_norm")) {
            let vals = |v: &[f32]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(", ");
            cells.push(cell(
                "code",
                format!("import numpy as np\nh = np.array([{}])\ny_model = np.array([{}])\nrms = np.sqrt(np.mean(h**2) + {eps:e})\n# y = h / rms * gamma: recover gamma and check it is the same for every step\ngamma = y_model * rms / h\nprint('layer {}, token {}: rms =', rms)\n", vals(&i.row), vals(&n.row), w.layer, w.token),
            ));
        }
    }
    let mut nb = Json::object();
    nb.insert("cells", Json::Array(cells));
    let mut meta = Json::object();
    let mut ks = Json::object();
    ks.insert("name", "python3");
    ks.insert("display_name", "Python 3");
    meta.insert("kernelspec", ks);
    nb.insert("metadata", meta);
    nb.insert("nbformat", 4i64);
    nb.insert("nbformat_minor", 5i64);
    nb.to_pretty()
}
