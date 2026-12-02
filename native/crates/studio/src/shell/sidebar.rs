//! The list of views down the side, in sections (Inspect, Run, Understand, Evaluate, Data, Learn,
//! App, with Convert, Build and Train next as they arrive). Only views that apply to the open
//! model are listed. Sections fold; a filter box narrows the list; with the filter focused, ↑ ↓
//! move and Return opens; ⌘1…9 open the first nine views listed.

use crate::lang::tr;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Key, Ui};

use crate::views::Section;
use crate::workspace::Target;
use crate::Studio;

#[derive(Default)]
pub struct SidebarState {
    pub filter: String,
    pub folded: Vec<Section>,
    /// The row picked with the arrow keys (an index into the listed views).
    pub cursor: Option<usize>,
}

/// A view as the sidebar lists it.
struct Row {
    index: usize,
    name: &'static str,
    hint: &'static str,
    section: Section,
}

/// Does `query` match `text` loosely (every query letter, in order)? Lower is a better match.
pub fn fuzzy(query: &str, text: &str) -> Option<usize> {
    let q: Vec<char> = query.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
    if q.is_empty() {
        return Some(0);
    }
    let low = text.to_lowercase();
    if let Some(at) = low.find(&query.to_lowercase()) {
        return Some(at);
    }
    let mut gaps = 0;
    let mut qi = 0;
    let mut last = None;
    for (i, c) in low.chars().enumerate() {
        if qi < q.len() && c == q[qi] {
            if let Some(l) = last {
                gaps += i - l - 1;
            }
            last = Some(i);
            qi += 1;
        }
    }
    (qi == q.len()).then_some(100 + gaps)
}

/// Whether the sidebar lists a view for a model. A kind ModelDive runs keeps each view's own
/// rule. Otherwise the registry decides: the model pages, the views every model has, and the
/// views its family lists (inspect-only families get no run views, so nothing fails to start).
pub(crate) fn listed(v: &dyn crate::views::View, kind: crate::ModelKind, family: &modeldive_engine::family::Family) -> bool {
    use crate::ModelKind;
    // Runnable families (and models the registry cannot place) keep the kind's rule.
    // A runnable vision-language model: Chat takes pictures, See has Look.
    if kind == ModelKind::VisionEncoder && family.id == "vlm" && matches!(v.name(), "Chat" | "Attention" | "Logit lens" | "Attribution") {
        return true;
    }
    // Live has picture styles for two-tower image–text models and vision-language models.
    if kind == ModelKind::VisionEncoder && v.name() == "Live" {
        return family.id == "clip" || family.id == "vlm";
    }
    // The State view is for recurrent language models; attention views are not for them.
    let recurrent = modeldive_engine::family::recurrent(family.id);
    if v.name() == "State" {
        return recurrent && family.runnable();
    }
    if recurrent && family.runnable() && matches!(v.name(), "Attention" | "Heads" | "Routing" | "Experts") {
        return false;
    }
    if (family.id == "unknown" || family.runnable()) && kind != ModelKind::Unknown {
        return v.applies(kind);
    }
    let everywhere = v.applies(ModelKind::SpeechToText) && v.applies(ModelKind::Translation);
    everywhere || matches!(v.group(), "Model" | "Compare" | "App" | "Test") || family.views.contains(&v.name())
}

impl Studio {
    fn rows(&self) -> Vec<Row> {
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        let filter = self.sidebar_state.filter.trim().to_string();
        let mut rows: Vec<Row> = self
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| model.is_none_or(|(k, f)| listed(v.as_ref(), k, f)))
            .filter(|(_, v)| filter.is_empty() || fuzzy(&filter, &tr(v.name())).is_some() || fuzzy(&filter, v.name()).is_some())
            .map(|(index, v)| Row { index, name: v.name(), hint: v.hint(), section: v.section() })
            .collect();
        rows.sort_by_key(|r| (r.section, r.index));
        rows
    }

    pub(crate) fn sidebar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.chrome);
        let edge = if ui.state.rtl { r.x } else { r.right() - 1.0 };
        ui.canvas.fill_rect(Rect::new(edge, r.y, 1.0, r.h), t.border);
        let (filter_r, list_r) = r.take_top(46.0);
        let fid = id("sidebar-filter");
        let enter = ui.text_field(fid, filter_r.pad(10.0, 10.0, 10.0, 6.0), &mut self.sidebar_state.filter, &tr("Filter views"));
        let rows = self.rows();
        // Keyboard: arrows move through the listed views while the filter has focus.
        let filtering = ui.state.focus == Some(fid);
        if filtering && !rows.is_empty() {
            let c = self.sidebar_state.cursor.unwrap_or(0).min(rows.len() - 1);
            let c = if ui.input.key(Key::Down) { (c + 1).min(rows.len() - 1) } else if ui.input.key(Key::Up) { c.saturating_sub(1) } else { c };
            self.sidebar_state.cursor = Some(c);
            if enter {
                let name = rows[c].name;
                self.go(Target { view: name.into(), ..Default::default() });
            }
            if ui.input.key(Key::Escape) {
                self.sidebar_state.filter.clear();
                ui.state.focus = None;
            }
        } else {
            self.sidebar_state.cursor = None;
        }
        let mut chosen = None;
        let mut fold = None;
        let section = self.section;
        let cursor = self.sidebar_state.cursor;
        let folded = self.sidebar_state.folded.clone();
        let searching = !self.sidebar_state.filter.trim().is_empty();
        // An inspect-only family says so, instead of offering views that cannot run.
        let inspect_note = self.ctx.model.as_ref().filter(|m| !m.family.family.runnable() && m.family.family.id != "unknown").map(|_| tr("Inspect only — runner not built yet"));
        // The assistant, first: it can drive every view below.
        let ask_label = format!("✦ {}", tr("Ask AI"));
        let ask_on = self.ctx.settings.assistant_open;
        let mut ask_clicked = false;
        ui.scroll(self.sidebar_scroll, list_r, |ui, area| {
            let mut y = area.y + 4.0;
            let item = Rect::new(area.x + 8.0, y + 2.0, area.w - 16.0, 30.0);
            let hover = ui.hover(item);
            ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if ask_on { 0.22 } else if hover { 0.16 } else { 0.09 }));
            ui.label(ui.at(item, 12.0, item.w - 54.0, item.y, item.h), &ask_label, 13.0, Font::Medium, t.series_strong);
            ui.label(ui.at(item, item.w - 40.0, 32.0, item.y, item.h), "⌘J", 11.0, Font::Regular, t.muted);
            if hover {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.tooltip(item, tr("Ask AI about the model and this screen (⌘J)"));
            if ui.clicked(item) | ui.a11y_control(modeldive_ui::a11y::Role::Button, item, &ask_label, ask_on) {
                ask_clicked = true;
            }
            y += 38.0;
            let list = id("sidebar-views");
            ui.a11y_node(modeldive_ui::a11y::Node::new(list, modeldive_ui::a11y::Role::List, &tr("Views"), area));
            let mut group = None;
            for (k, row) in rows.iter().enumerate() {
                if group != Some(row.section) {
                    group = Some(row.section);
                    y += if k == 0 { 2.0 } else { 10.0 };
                    let head = Rect::new(area.x + 8.0, y, area.w - 16.0, 20.0);
                    let closed = folded.contains(&row.section) && !searching;
                    let mark = if closed { "▸" } else { "▾" };
                    let title = format!("{mark} {}", tr(row.section.title()).to_uppercase());
                    ui.label(ui.at(head, 8.0, head.w - 8.0, head.y, head.h), &title, 10.5, Font::Bold, if ui.hover(head) { t.ink2 } else { t.muted });
                    if ui.hover(head) {
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    if ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &title, false) {
                        fold = Some(row.section);
                    }
                    y += 24.0;
                }
                if folded.contains(&row.section) && !searching && row.index != section {
                    continue;
                }
                let item = Rect::new(area.x + 8.0, y, area.w - 16.0, 30.0);
                let on = row.index == section;
                if on {
                    ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                } else if ui.hover(item) || cursor == Some(k) {
                    ui.canvas.fill_round_rect(item, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                if cursor == Some(k) {
                    ui.canvas.stroke_round_rect(item, 6.0, 1.0, t.series);
                }
                ui.label(ui.at(item, 12.0, item.w - 20.0, item.y, item.h), &tr(row.name), 13.0, if on { Font::Medium } else { Font::Regular }, if on { t.series_strong } else { t.ink });
                ui.tooltip(item, tr(row.hint));
                if ui.clicked(item) | ui.a11y_item(list, item, &tr(row.name), on) {
                    chosen = Some(row.name);
                }
                y += 32.0;
            }
            if let Some(note) = &inspect_note {
                y += 10.0;
                y += ui.paragraph(Rect::new(area.x + 16.0, y, area.w - 32.0, 60.0), note, 11.5, Font::Regular, t.muted) + 6.0;
            }
            y - area.y + 10.0
        });
        if ask_clicked {
            self.toggle_assistant();
        }
        if let Some(s) = fold {
            let f = &mut self.sidebar_state.folded;
            if let Some(i) = f.iter().position(|x| *x == s) {
                f.remove(i);
            } else {
                f.push(s);
            }
        }
        if let Some(name) = chosen {
            self.go(Target { view: name.into(), ..Default::default() });
        }
        // Keyboard: Command-1…9 open the first nine views listed.
        if ui.input.command {
            for (k, c) in "123456789".chars().enumerate() {
                if ui.input.text.contains(c) {
                    if let Some(row) = rows.get(k) {
                        let name = row.name;
                        self.go(Target { view: name.into(), ..Default::default() });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fuzzy;

    #[test]
    fn fuzzy_matches_in_order() {
        assert_eq!(fuzzy("att", "Attention"), Some(0));
        assert!(fuzzy("lgl", "Logit lens").is_some());
        assert!(fuzzy("xyz", "Logit lens").is_none());
        assert!(fuzzy("lens", "Logit lens") < fuzzy("lgl", "Logit lens"));
    }
}
