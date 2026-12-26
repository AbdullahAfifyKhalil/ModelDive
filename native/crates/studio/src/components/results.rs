//! "Results": what the present view measured, to take away. One small button in every view's
//! heading copies it, saves it as CSV or JSON, or keeps it beside earlier runs, where any two can
//! be compared (History, Results). The numbers come from the view's own `data`, so a view that
//! reports its result there has all of this without any code of its own.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::ui::Popup;
use modeldive_ui::{Cursor, Font, NoticeKind, Ui};

use crate::lang::{mark, tr, trf, tr_dyn};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Do {
    Copy,
    Csv,
    Json,
    Keep,
    Compare,
}

const MENU: [(&str, Do); 5] = [
    (mark("Copy the result"), Do::Copy),
    (mark("Save as CSV…"), Do::Csv),
    (mark("Save as JSON…"), Do::Json),
    (mark("Keep this result"), Do::Keep),
    (mark("Compare kept results"), Do::Compare),
];

/// Pages with nothing measured on them.
const NONE: &[&str] = &["Settings", "About", "Start here", "Code lab", "Headset", "Tutorial", "Script console", "Recordings", "Plugins", "Model zoo", "Explain this screen"];

thread_local! {
    static ASKED: std::cell::Cell<Option<(&'static str, Do)>> = const { std::cell::Cell::new(None) };
    /// The text waiting for the place chosen in the save dialog.
    static WAITING: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// A small word button at the trailing end of `r` that opens a menu. Returns the row without it
/// and the entry picked this frame.
pub fn menu_chip(ui: &mut Ui, r: Rect, wid: u64, label: &str, tip: &str, names: impl FnOnce() -> Vec<String>) -> (Rect, Option<usize>) {
    let t = ui.theme.clone();
    let w = ui.text_width(label, 12.0, Font::Medium) + 20.0;
    if r.w < w + 260.0 {
        return (r, None);
    }
    let h = r.h.min(26.0);
    let b = ui.at(r, r.w - w, w, r.y + (r.h - h) / 2.0, h);
    let open = ui.state.popup.as_ref().is_some_and(|p| p.wid == wid);
    if open {
        ui.state.popup_alive = true;
    }
    let hover = ui.hover(b);
    if hover || open {
        ui.canvas.fill_round_rect(b, 6.0, t.series.with_alpha(0.14));
    }
    if hover {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(b, tip.to_string());
    }
    ui.label_center(b, label, 12.0, Font::Medium, if hover || open { t.series_strong } else { t.muted });
    let mut got = None;
    if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, label, open) {
        let names = names();
        if names.len() == 1 {
            got = Some(0);
        } else {
            let (cw, ch) = ui.canvas.size();
            let w = names.iter().map(|o| ui.text_width(o, 13.0, Font::Regular) + 40.0).fold(170.0, f32::max).min(360.0).min(cw - 8.0);
            let h = names.len() as f32 * 28.0 + 8.0;
            let x = if ui.state.rtl { b.x } else { b.right() - w }.clamp(4.0, (cw - w - 4.0).max(4.0));
            let y = if b.bottom() + 4.0 + h > ch - 8.0 { b.y - 4.0 - h } else { b.bottom() + 4.0 };
            ui.state.popup = Some(Popup { wid, rect: Rect::new(x, y, w, h), options: names, chosen: usize::MAX, fresh: true, offset: 0.0 });
            ui.state.popup_alive = true;
        }
    }
    if let Some((w, i)) = ui.state.picked {
        if w == wid {
            ui.state.picked = None;
            got = Some(i);
        }
    }
    (ui.at(r, 0.0, (r.w - w - 4.0).max(0.0), r.y, r.h), got)
}

/// The button of `view`; returns the row without it.
pub fn chip(ui: &mut Ui, r: Rect, view: &'static str) -> Rect {
    if NONE.contains(&view) {
        return r;
    }
    let wid = modeldive_ui::id(&format!("results-{view}"));
    let (rest, got) = menu_chip(ui, r, wid, &tr("Results"), &tr("Copy, save or keep what this page measured, and compare it with an earlier run"), || MENU.iter().map(|m| tr(m.0)).collect());
    if let Some((_, what)) = got.and_then(|i| MENU.get(i)) {
        ASKED.with(|a| a.set(Some((view, *what))));
    }
    rest
}

/// Called by the shell after the views have drawn: do what the menu asked.
pub fn follow(st: &mut crate::Studio, ui: &mut Ui) {
    let Some((view, what)) = ASKED.with(|a| a.take()) else { return };
    if what == Do::Compare {
        st.results.open_at(crate::shell::history::HistoryTab::Results, false);
        return;
    }
    let j = result_of(st, view);
    if !has_result(&j) {
        st.ctx.notify(NoticeKind::Info, tr("Nothing measured on this page yet: run it first."));
        return;
    }
    let slug = crate::catalog::slug(view);
    let save = |name: String, text: String| {
        WAITING.with(|w| *w.borrow_mut() = Some(text));
        modeldive_ui::request_save(&name);
    };
    match what {
        Do::Copy => {
            ui.state.clipboard_out = Some(to_csv(&j));
            st.ctx.notify(NoticeKind::Success, tr("The result is copied."));
        }
        Do::Csv => save(format!("{slug}.csv"), to_csv(&j)),
        Do::Json => save(format!("{slug}.json"), j.to_pretty()),
        Do::Keep => {
            if keep(st, view).is_some() {
                st.ctx.notify(NoticeKind::Success, tr("Kept. Run it again, keep that one too, then compare the two."));
            } else {
                st.ctx.notify(NoticeKind::Error, trf("Could not write {}", &[&crate::results::path().display()]));
            }
        }
        Do::Compare => {}
    }
}

/// The save dialog returned `path`: write what was waiting. False when the dialog was not ours.
pub fn saved(ctx: &mut crate::Ctx, path: &str) -> bool {
    let Some(text) = WAITING.with(|w| w.borrow_mut().take()) else { return false };
    match std::fs::write(path, text) {
        Ok(()) => ctx.notify(NoticeKind::Success, trf("Saved: {}", &[&crate::util::short_path(path)])),
        Err(e) => ctx.notify(NoticeKind::Error, trf("Could not write {}", &[&format!("{path}: {e}")])),
    }
    true
}

/// The save dialog was closed without a choice.
pub fn cancelled() {
    WAITING.with(|w| *w.borrow_mut() = None);
}

/// A view's result with what it belongs to: the model, the time and the view's own sentence.
pub fn result_of(st: &crate::Studio, view: &str) -> Json {
    let model = st.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
    obj! { "view" => view, "model" => model, "when" => crate::bench::now_string(), "says" => st.view_context(view), "result" => st.view_data(view) }
}

fn has_result(j: &Json) -> bool {
    let empty = |j: Option<&Json>| match j {
        None | Some(Json::Null) => true,
        Some(Json::Object(o)) => o.is_empty() || o.iter().any(|(k, v)| k == "ready" && v.as_bool() == Some(false)),
        Some(Json::Array(a)) => a.is_empty(),
        _ => false,
    };
    !empty(j.get("result")) || j.get("says").and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty())
}

/// Put a view's numbers among the kept results; returns the record's id.
pub fn keep(st: &crate::Studio, view: &str) -> Option<String> {
    let j = result_of(st, view);
    if !has_result(&j) {
        return None;
    }
    let mut metrics = Vec::new();
    numbers(j.get("result").unwrap_or(&Json::Null), "", &mut metrics);
    metrics.truncate(40);
    let model = j.get("model").and_then(Json::as_str).unwrap_or_default().to_string();
    let title = title_of(j.get("result").unwrap_or(&Json::Null)).unwrap_or_else(|| view.to_string());
    let mut r = crate::results::Record::new(view, &model, &title, metrics);
    // The whole result too, unless it is a large map of numbers: the file holds every kept run.
    r.detail = if j.to_compact().len() < 200_000 { j } else { obj! { "says" => j.get("says").cloned().unwrap_or(Json::Null) } };
    crate::results::append(&r).then_some(r.id)
}

/// The text a result is about (its prompt, its path…), shortened, as the record's title.
fn title_of(j: &Json) -> Option<String> {
    let text = ["prompt", "text", "a", "sequence", "path", "name"].iter().find_map(|k| j.get(k).and_then(Json::as_str)).filter(|s| !s.trim().is_empty())?;
    let one: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    Some(if one.chars().count() > 60 { format!("{}…", one.chars().take(59).collect::<String>()) } else { one })
}

/// The single numbers of a result, named by their path (`sides.kl`). Lists are left out: they
/// are in the table.
fn numbers(j: &Json, at: &str, out: &mut Vec<(String, f64)>) {
    match j {
        Json::Object(o) => {
            for (k, v) in o {
                numbers(v, &if at.is_empty() { k.clone() } else { format!("{at}.{k}") }, out);
            }
        }
        Json::Int(_) | Json::Float(_) => {
            if let Some(v) = j.as_f64().filter(|v| v.is_finite()) {
                out.push((at.to_string(), v));
            }
        }
        _ => {}
    }
}

fn cell(j: &Json) -> String {
    let s = match j {
        Json::Null => String::new(),
        Json::Str(s) => s.clone(),
        // A short list of plain values stays readable in one cell.
        Json::Array(a) if a.iter().all(|x| !matches!(x, Json::Array(_) | Json::Object(_))) => a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_compact())).collect::<Vec<_>>().join(" "),
        _ => j.to_compact(),
    };
    // A leading sign that a spreadsheet would run as a formula is kept as text.
    let s = if s.starts_with(['=', '@']) || (s.starts_with(['+', '-']) && s.parse::<f64>().is_err()) { format!("'{s}") } else { s };
    if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s }
}

/// A result as CSV: its single values, then each list of records as a table of its own under its
/// name, with an empty line between them.
pub fn to_csv(j: &Json) -> String {
    let mut single = Vec::new();
    let mut tables: Vec<(String, &[Json])> = Vec::new();
    split(j, "", &mut single, &mut tables);
    let mut out = String::from("name,value\n");
    for (k, v) in single {
        out.push_str(&format!("{},{}\n", cell(&Json::from(k)), cell(v)));
    }
    for (name, rows) in tables {
        let mut cols: Vec<&str> = Vec::new();
        for r in rows {
            for (k, _) in r.as_object().unwrap_or_default() {
                if !cols.contains(&k.as_str()) {
                    cols.push(k);
                }
            }
        }
        out.push_str(&format!("\n{}\n", cell(&Json::from(name))));
        out.push_str(&(cols.iter().map(|c| cell(&Json::from(*c))).collect::<Vec<_>>().join(",") + "\n"));
        for r in rows {
            out.push_str(&(cols.iter().map(|c| r.get(c).map(cell).unwrap_or_default()).collect::<Vec<_>>().join(",") + "\n"));
        }
    }
    out
}

fn split<'a>(j: &'a Json, at: &str, single: &mut Vec<(String, &'a Json)>, tables: &mut Vec<(String, &'a [Json])>) {
    match j {
        Json::Object(o) => {
            for (k, v) in o {
                split(v, &if at.is_empty() { k.clone() } else { format!("{at}.{k}") }, single, tables);
            }
        }
        Json::Array(a) if !a.is_empty() && a.iter().all(|x| matches!(x, Json::Object(_))) => tables.push((at.to_string(), a)),
        _ => single.push((at.to_string(), j)),
    }
}

/// The name a kept result's kind is shown under (a view's name, in the app's language).
pub fn kind_title(kind: &str) -> String {
    tr_dyn(crate::shell::sidebar::display_name(kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_becomes_tables() {
        let j = obj! {
            "view" => "What-if lab",
            "result" => obj! { "a" => "yes, \"no\"", "kl" => 0.5, "rows" => Json::Array(vec![obj! { "token" => "x", "p" => 0.25 }, obj! { "token" => "=1+1", "rank" => 2 }]), "layers" => Json::Array(vec![Json::from(1), Json::from(2)]) }
        };
        assert_eq!(to_csv(&j), "name,value\nview,What-if lab\nresult.a,\"yes, \"\"no\"\"\"\nresult.kl,0.5\nresult.layers,1 2\n\nresult.rows\ntoken,p,rank\nx,0.25,\n'=1+1,,2\n");
        let mut n = Vec::new();
        numbers(j.get("result").unwrap(), "", &mut n);
        assert_eq!(n, vec![("kl".to_string(), 0.5)]);
        assert_eq!(title_of(j.get("result").unwrap()).as_deref(), Some("yes, \"no\""));
    }

    #[test]
    fn an_empty_page_has_no_result() {
        assert!(!has_result(&obj! { "says" => " ", "result" => Json::Null }));
        assert!(!has_result(&obj! { "says" => "", "result" => obj! { "ready" => false } }));
        assert!(has_result(&obj! { "says" => "", "result" => obj! { "kl" => 0.0 } }));
    }
}
