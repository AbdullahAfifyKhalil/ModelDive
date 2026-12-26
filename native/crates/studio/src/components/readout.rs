//! A result read as rows instead of one line of JSON: a name, its value, and what belongs under it
//! set in. Long lists are cut with their length said, so a big result stays readable.

use crate::lang::{tr, trf};
use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

/// One line: how deep it is set in, its name, its value.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub depth: usize,
    pub key: String,
    pub text: String,
}

const ITEMS: usize = 24;
const NESTED: usize = 8;

fn number(v: f64) -> String {
    if !v.is_finite() {
        return if v.is_nan() { "?".into() } else if v > 0.0 { "∞".into() } else { "−∞".into() };
    }
    if v == v.trunc() && v.abs() < 1e15 {
        return format!("{v:.0}");
    }
    if v.abs() >= 1000.0 {
        return format!("{v:.1}");
    }
    let digits = (3 - v.abs().log10().floor() as i32).clamp(0, 9) as usize;
    let s = format!("{v:.digits$}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn scalar(j: &Json, words: bool) -> Option<String> {
    Some(match j {
        Json::Null => {
            if words {
                tr("none")
            } else {
                "null".into()
            }
        }
        Json::Bool(b) => {
            if words {
                tr(if *b { "yes" } else { "no" })
            } else {
                b.to_string()
            }
        }
        Json::Int(i) => i.to_string(),
        Json::Float(f) => number(*f),
        Json::Str(s) => s.clone(),
        _ => return None,
    })
}

fn list(items: &[Json], words: bool) -> Option<String> {
    let shown: Option<Vec<String>> = items.iter().take(ITEMS).map(|j| scalar(j, words)).collect();
    let mut s = shown?.join(", ");
    if items.is_empty() {
        s = if words { tr("empty") } else { "[]".into() };
    } else if items.len() > ITEMS {
        s.push_str(" … ");
        s.push_str(&trf("({} in all)", &[&items.len()]));
    }
    Some(s)
}

fn walk(j: &Json, key: String, depth: usize, words: bool, out: &mut Vec<Row>) {
    if out.len() > 400 {
        return;
    }
    let name = |k: &str| {
        if !words {
            return k.to_string();
        }
        let k = k.replace('_', " ");
        let mut c = k.chars();
        c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
    };
    if let Some(text) = scalar(j, words) {
        out.push(Row { depth, key, text });
        return;
    }
    let inner = if key.is_empty() { depth } else { depth + 1 };
    match j {
        Json::Array(v) => {
            if let Some(text) = list(v, words) {
                out.push(Row { depth, key, text });
                return;
            }
            if !key.is_empty() {
                out.push(Row { depth, key, text: trf("{} rows", &[&v.len()]) });
            }
            for (i, x) in v.iter().take(NESTED).enumerate() {
                walk(x, (i + 1).to_string(), inner, words, out);
            }
            if v.len() > NESTED {
                out.push(Row { depth: inner, key: String::new(), text: trf("… and {} more", &[&(v.len() - NESTED)]) });
            }
        }
        Json::Object(v) => {
            if !key.is_empty() {
                out.push(Row { depth, key, text: String::new() });
            }
            for (k, x) in v {
                walk(x, name(k), inner, words, out);
            }
        }
        _ => {}
    }
}

/// The rows of a result. `words`: names as words ("Sorted"), for a reader; otherwise the field
/// names stay as a script needs them.
pub fn rows(j: &Json, words: bool) -> Vec<Row> {
    let mut out = Vec::new();
    walk(j, String::new(), 0, words, &mut out);
    out
}

/// Draw the rows from the top of `r`; returns the height used.
pub fn draw(ui: &mut Ui, r: Rect, rows: &[Row]) -> f32 {
    let t = ui.theme;
    let mut y = r.y;
    for row in rows {
        let set_in = row.depth as f32 * 14.0;
        let line = Rect::new(if ui.state.rtl { r.x } else { r.x + set_in }, y, (r.w - set_in).max(40.0), 18.0);
        if row.key.is_empty() {
            y += ui.paragraph(line, &row.text, 12.0, Font::Regular, t.ink2).max(16.0) + 3.0;
            continue;
        }
        let kw = ui.text_width(&row.key, 12.0, Font::Medium).ceil() + 10.0;
        let vw = ui.text_width(&row.text, 12.0, Font::Regular);
        ui.label(line, &row.key, 12.0, Font::Medium, t.ink);
        if kw + vw <= line.w {
            // Short enough to stand beside its name.
            let v = ui.at(line, kw, line.w - kw, y, 18.0);
            ui.label(v, &row.text, 12.0, Font::Regular, t.ink2);
            y += 20.0;
        } else {
            y += 19.0;
            y += ui.paragraph(Rect::new(line.x, y, line.w, 18.0), &row.text, 12.0, Font::Regular, t.ink2) + 5.0;
        }
    }
    y - r.y
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn a_result_becomes_named_rows() {
        let j = obj! { "sorted" => Json::Array(vec![Json::Float(2.0), Json::Float(6.5)]), "swap_count" => 3i64, "best" => obj! { "x" => 0.123456 } };
        let r = rows(&j, true);
        assert_eq!(r[0], Row { depth: 0, key: "Sorted".into(), text: "2, 6.5".into() });
        assert_eq!(r[1].key, "Swap count");
        assert_eq!((r[2].text.as_str(), r[3].depth, r[3].text.as_str()), ("", 1, "0.1235"));
        assert_eq!(rows(&j, false)[1].key, "swap_count");
    }

    #[test]
    fn long_lists_say_their_length() {
        let j = Json::Array((0..100).map(Json::Int).collect());
        assert!(rows(&j, true)[0].text.contains("100"));
        assert_eq!(number(1234.56), "1234.6");
        assert_eq!(number(0.00012345), "0.0001234");
    }
}
