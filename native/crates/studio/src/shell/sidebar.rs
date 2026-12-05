//! The list of views down the side, in sections (Inspect, Run, Understand, Evaluate, Data,
//! Convert, Build, Train, Learn, App), with Settings and About pinned in the sidebar footer.
//! Before a model is open, ready-to-use standalone views appear first and model-only views sit
//! under a collapsible "Model tools" group (clicking any opens a prompt to load a model into that
//! view). Sections fold; a filter box narrows the list; with the filter focused, ↑ ↓ move and
//! Return opens; ⌘1…9 open the first nine views listed.

use crate::lang::{mark, tr, trf};

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Key, Ui};

use crate::views::Section;
use crate::workspace::Target;
use crate::Studio;

/// Views pinned in the sidebar footer rather than inside the scrollable sections list.
pub const FOOTER_VIEWS: [&str; 2] = ["Settings", "About"];

/// Whether `name` is pinned in the sidebar footer.
pub fn is_footer_view(name: &str) -> bool {
    FOOTER_VIEWS.contains(&name)
}

#[derive(Default)]
pub struct SidebarState {
    pub filter: String,
    pub folded: Vec<Section>,
    /// The row picked with the arrow keys (an index into the listed views).
    pub cursor: Option<usize>,
    /// When no model is open, whether the collapsed "Model tools" list is expanded.
    pub show_model_tools: bool,
}

/// A view as the sidebar lists it.
struct Row {
    index: usize,
    name: &'static str,
    hint: &'static str,
    section: Section,
    needs_model: bool,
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
    /// Scrollable sidebar rows: `(primary_rows, model_only_rows_when_no_model)`.
    /// Footer views (Settings, About) are excluded here and rendered in the pinned footer.
    fn sidebar_rows(&self) -> (Vec<Row>, Vec<Row>) {
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        let filter = self.sidebar_state.filter.trim().to_string();
        let matches_filter = |name: &'static str| filter.is_empty() || fuzzy(&filter, &tr(name)).is_some() || fuzzy(&filter, name).is_some();
        if let Some((k, f)) = model {
            let mut rows: Vec<Row> = self
                .views
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_footer_view(v.name()) && listed(v.as_ref(), k, f) && matches_filter(v.name()))
                .map(|(index, v)| Row { index, name: v.name(), hint: v.hint(), section: v.section(), needs_model: false })
                .collect();
            rows.sort_by_key(|r| (r.section, r.index));
            return (rows, Vec::new());
        }
        let mut ready: Vec<Row> = self
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| !is_footer_view(v.name()) && v.works_without_model() && matches_filter(v.name()))
            .map(|(index, v)| Row { index, name: v.name(), hint: v.hint(), section: v.section(), needs_model: false })
            .collect();
        ready.sort_by_key(|r| (r.section, r.index));
        let mut model_only: Vec<Row> = self
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| !is_footer_view(v.name()) && !v.works_without_model() && matches_filter(v.name()))
            .map(|(index, v)| Row { index, name: v.name(), hint: v.hint(), section: v.section(), needs_model: true })
            .collect();
        model_only.sort_by_key(|r| (r.section, r.index));
        (ready, model_only)
    }

    pub(crate) fn sidebar(&mut self, ui: &mut Ui, r: Rect, allow_escape: bool) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.chrome);
        let edge = if ui.state.rtl { r.x } else { r.right() - 1.0 };
        ui.canvas.fill_rect(Rect::new(edge, r.y, 1.0, r.h), t.border);
        let (filter_r, rest_r) = r.take_top(48.0);
        let (footer_r, list_r) = rest_r.take_bottom(78.0);
        let fid = id("sidebar-filter");
        let enter = ui.text_field(fid, filter_r.pad(10.0, 10.0, 10.0, 8.0), &mut self.sidebar_state.filter, &tr("Filter views"));
        let (ready_rows, model_rows) = self.sidebar_rows();
        let searching = !self.sidebar_state.filter.trim().is_empty();
        let show_model_rows = self.ctx.model.is_none() && (searching || self.sidebar_state.show_model_tools);
        // Combined keyboard-navigable list for arrow keys + Return in the filter box.
        let mut nav_names: Vec<&'static str> = ready_rows.iter().map(|r| r.name).collect();
        if show_model_rows {
            nav_names.extend(model_rows.iter().map(|r| r.name));
        }
        if searching {
            let q = self.sidebar_state.filter.trim();
            for &fnm in &FOOTER_VIEWS {
                if fuzzy(q, &tr(fnm)).is_some() || fuzzy(q, fnm).is_some() {
                    nav_names.push(fnm);
                }
            }
        }
        // Keyboard: arrows move through the listed views while the filter has focus; Escape clears it when no modal is open.
        let filtering = ui.state.focus == Some(fid);
        if filtering && allow_escape && ui.input.key(Key::Escape) {
            self.sidebar_state.filter.clear();
            self.sidebar_state.cursor = None;
            ui.state.focus = None;
        } else if filtering && !nav_names.is_empty() {
            let c = self.sidebar_state.cursor.unwrap_or(0).min(nav_names.len() - 1);
            let c = if ui.input.key(Key::Down) { (c + 1).min(nav_names.len() - 1) } else if ui.input.key(Key::Up) { c.saturating_sub(1) } else { c };
            self.sidebar_state.cursor = Some(c);
            if enter {
                let name = nav_names[c];
                self.go(Target { view: name.into(), ..Default::default() });
            }
        } else {
            self.sidebar_state.cursor = None;
        }
        let mut chosen: Option<&'static str> = None;
        let mut home_clicked = false;
        let mut fold: Option<Section> = None;
        let mut toggle_model_tools = false;
        let no_model = self.ctx.model.is_none();
        let on_welcome = self.is_welcome();
        let overlay_open = self.hub.open || self.kaggle.open;
        let active_section = if on_welcome || overlay_open { None } else { Some(self.section) };
        let cursor_name = self.sidebar_state.cursor.and_then(|c| nav_names.get(c).copied());
        let folded = self.sidebar_state.folded.clone();
        // An inspect-only family says so, instead of offering views that cannot run.
        let inspect_note = self.ctx.model.as_ref().filter(|m| !m.family.family.runnable() && m.family.family.id != "unknown").map(|_| tr("Inspect only — runner not built yet"));
        // Fixed top Home row (pinned below the filter box so it never scrolls with the section list).
        let list_r = if no_model {
            let (home_r, below_r) = list_r.take_top(42.0);
            let hitem = Rect::new(home_r.x + 10.0, home_r.y + 2.0, home_r.w - 20.0, 30.0);
            let hlabel = tr(mark("Home"));
            let hhover = ui.hover(hitem);
            if on_welcome {
                ui.canvas.fill_round_rect(hitem, 6.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.13 }));
            } else if hhover {
                ui.canvas.fill_round_rect(hitem, 6.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let icon_col = if on_welcome { t.series_strong } else if hhover { t.ink } else { t.muted };
            let ir = ui.at(hitem, 10.0, 14.0, hitem.y + (hitem.h - 14.0) / 2.0, 14.0);
            draw_home_icon(ui, ir, icon_col);
            ui.label(
                ui.at(hitem, 30.0, hitem.w - 36.0, hitem.y, hitem.h),
                &hlabel,
                13.0,
                if on_welcome { Font::Medium } else { Font::Regular },
                if on_welcome { t.series_strong } else if hhover { t.ink } else { t.ink2 },
            );
            ui.tooltip(hitem, tr("Welcome screen: open a model from disk, Hugging Face or Kaggle"));
            if ui.clicked(hitem) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hitem, &hlabel, on_welcome) {
                home_clicked = true;
            }
            ui.canvas.fill_rect(Rect::new(home_r.x, home_r.bottom() - 1.0, home_r.w, 1.0), t.border);
            below_r
        } else {
            list_r
        };
        // Pad top & bottom of the scroll viewport slightly so items never collide with the dividers.
        let scroll_r = list_r.pad(0.0, 4.0, 0.0, 6.0);
        ui.scroll(self.sidebar_scroll, scroll_r, |ui, area| {
            let mut y = area.y + 4.0;
            let list = id("sidebar-views");
            ui.a11y_node(modeldive_ui::a11y::Node::new(list, modeldive_ui::a11y::Role::List, &tr("Views"), area));
            let mut draw_group_rows = |ui: &mut Ui, rows: &[Row], allow_fold: bool, y: &mut f32| {
                let mut group = None;
                for (k, row) in rows.iter().enumerate() {
                    if group != Some(row.section) {
                        group = Some(row.section);
                        *y += if k == 0 { 2.0 } else { 14.0 };
                        let head = Rect::new(area.x + 10.0, *y, area.w - 20.0, 28.0);
                        let closed = allow_fold && folded.contains(&row.section) && !searching;
                        let mark = if closed { "▸" } else { "▾" };
                        let title = format!("{mark} {}", tr(row.section.title()));
                        let hhover = ui.hover(head);
                        if hhover {
                            ui.canvas.fill_round_rect(head, 6.0, t.wash);
                            ui.set_cursor(modeldive_ui::Cursor::Hand);
                        }
                        let head_color = if row.needs_model {
                            if hhover { t.ink } else { t.ink2 }
                        } else {
                            t.ink
                        };
                        ui.label(ui.at(head, 6.0, head.w - 10.0, head.y, head.h), &title, 14.0, Font::Bold, head_color);
                        if allow_fold && (ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &title, !closed)) {
                            fold = Some(row.section);
                        }
                        *y += 30.0;
                    }
                    if allow_fold && folded.contains(&row.section) && !searching && Some(row.index) != active_section {
                        continue;
                    }
                    let item = Rect::new(area.x + 10.0, *y, area.w - 20.0, 28.0);
                    let on = Some(row.index) == active_section;
                    let is_cursor = cursor_name == Some(row.name);
                    let hover = ui.hover(item);
                    if on {
                        ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.13 }));
                    } else if hover || is_cursor {
                        ui.canvas.fill_round_rect(item, 6.0, t.wash);
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    if is_cursor {
                        ui.canvas.stroke_round_rect(item, 6.0, 1.0, t.series);
                    }
                    let label_color = if on {
                        t.series_strong
                    } else if row.needs_model {
                        if hover { t.ink2 } else { t.muted }
                    } else if hover {
                        t.ink
                    } else {
                        t.ink2
                    };
                    ui.label(ui.at(item, 22.0, item.w - 28.0, item.y, item.h), &tr(row.name), 12.5, if on { Font::Medium } else { Font::Regular }, label_color);
                    let tip = if row.needs_model {
                        format!("{} — {}", tr(row.hint), tr("Open a model to use"))
                    } else {
                        tr(row.hint)
                    };
                    ui.tooltip(item, tip);
                    if ui.clicked(item) | ui.a11y_item(list, item, &tr(row.name), on) {
                        chosen = Some(row.name);
                    }
                    *y += 30.0;
                }
            };
            draw_group_rows(ui, &ready_rows, true, &mut y);
            // When no model is open, tuck model-only tools under a clean expandable disclosure so
            // the launch sidebar shows ready-to-use tools first while keeping every model tool discoverable.
            if no_model && !model_rows.is_empty() {
                y += 12.0;
                ui.canvas.fill_rect(Rect::new(area.x + 14.0, y, area.w - 28.0, 1.0), t.border);
                y += 10.0;
                let head = Rect::new(area.x + 10.0, y, area.w - 20.0, 30.0);
                let expanded = show_model_rows;
                let mark_ch = if expanded { "▾" } else { "▸" };
                let title = format!("{mark_ch} {}", trf("Model tools ({})", &[&model_rows.len()]));
                let hhover = ui.hover(head);
                if hhover {
                    ui.canvas.fill_round_rect(head, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                ui.label(ui.at(head, 6.0, head.w - 10.0, head.y, head.h), &title, 13.5, Font::Bold, if hhover { t.ink } else { t.ink2 });
                ui.tooltip(head, tr("Views that inspect or run a loaded model — click any to preview and open a model"));
                if !searching && (ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &title, expanded)) {
                    toggle_model_tools = true;
                }
                y += 32.0;
                if expanded {
                    draw_group_rows(ui, &model_rows, false, &mut y);
                } else if let Some(act_row) = active_section.and_then(|idx| model_rows.iter().find(|r| r.index == idx)) {
                    // Keep the active model-only view highlighted even while collapsed.
                    let item = Rect::new(area.x + 10.0, y, area.w - 20.0, 28.0);
                    ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.13 }));
                    ui.label(ui.at(item, 22.0, item.w - 28.0, item.y, item.h), &tr(act_row.name), 12.5, Font::Medium, t.series_strong);
                    if ui.clicked(item) | ui.a11y_item(list, item, &tr(act_row.name), true) {
                        chosen = Some(act_row.name);
                    }
                    y += 30.0;
                }
            }
            if let Some(note) = &inspect_note {
                y += 10.0;
                y += ui.paragraph(Rect::new(area.x + 16.0, y, area.w - 32.0, 60.0), note, 11.5, Font::Regular, t.muted) + 6.0;
            }
            y - area.y + 16.0
        });
        // Pinned footer: Settings and About always sit at the bottom of the sidebar with crisp vector icons.
        ui.canvas.fill_rect(footer_r, t.chrome);
        ui.canvas.fill_rect(Rect::new(footer_r.x, footer_r.y, footer_r.w, 1.0), t.border);
        let mut fy = footer_r.y + 8.0;
        for &fname in &FOOTER_VIEWS {
            let Some((fidx, hint)) = self.views.iter().enumerate().find(|(_, v)| v.name() == fname).map(|(i, v)| (i, v.hint())) else {
                continue;
            };
            let item = Rect::new(footer_r.x + 10.0, fy, footer_r.w - 20.0, 30.0);
            let on = Some(fidx) == active_section;
            let is_cursor = cursor_name == Some(fname);
            let hover = ui.hover(item);
            if on {
                ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.13 }));
            } else if hover || is_cursor {
                ui.canvas.fill_round_rect(item, 6.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if is_cursor {
                ui.canvas.stroke_round_rect(item, 6.0, 1.0, t.series);
            }
            let icon_col = if on { t.series_strong } else if hover { t.ink } else { t.muted };
            let ir = ui.at(item, 10.0, 14.0, item.y + (item.h - 14.0) / 2.0, 14.0);
            if fname == "Settings" {
                draw_settings_icon(ui, ir, icon_col);
            } else {
                draw_about_icon(ui, ir, icon_col);
            }
            ui.label(ui.at(item, 30.0, item.w - 36.0, item.y, item.h), &tr(fname), 13.0, if on { Font::Medium } else { Font::Regular }, if on { t.series_strong } else if hover { t.ink } else { t.ink2 });
            ui.tooltip(item, tr(hint));
            if ui.clicked(item) | ui.a11y_control(modeldive_ui::a11y::Role::Button, item, &tr(fname), on) {
                chosen = Some(fname);
            }
            fy += 32.0;
        }
        if home_clicked {
            self.go_home();
        }
        if toggle_model_tools {
            self.sidebar_state.show_model_tools = !self.sidebar_state.show_model_tools;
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
        // Keyboard: Command-1…9 open the first nine ready views listed (suppressed while a modal is open).
        if ui.input.command && !self.modal_open() {
            for (k, c) in "123456789".chars().enumerate() {
                if ui.input.text.contains(c) {
                    if let Some(row) = ready_rows.get(k) {
                        let name = row.name;
                        self.go(Target { view: name.into(), ..Default::default() });
                    }
                }
            }
        }
    }
}

/// Crisp 14×14 monochrome vector home icon.
fn draw_home_icon(ui: &mut Ui, r: Rect, c: modeldive_ui::canvas::Color) {
    let cx = r.x + r.w / 2.0;
    let roof = [(r.x + 1.5, r.y + 7.2), (cx, r.y + 1.8), (r.right() - 1.5, r.y + 7.2)];
    ui.canvas.polyline(&roof, 1.4, c);
    let walls = [
        (r.x + 3.2, r.y + 6.4),
        (r.x + 3.2, r.bottom() - 1.8),
        (r.right() - 3.2, r.bottom() - 1.8),
        (r.right() - 3.2, r.y + 6.4),
    ];
    ui.canvas.polyline(&walls, 1.4, c);
}

/// Crisp 14×14 monochrome vector sliders icon for Settings.
fn draw_settings_icon(ui: &mut Ui, r: Rect, c: modeldive_ui::canvas::Color) {
    let bg = ui.theme.chrome;
    for (ky, kx) in [(0.24f32, 0.34f32), (0.50, 0.68), (0.76, 0.42)] {
        let y = r.y + r.h * ky;
        ui.canvas.line(r.x + 1.2, y, r.right() - 1.2, y, 1.3, c);
        let x = r.x + r.w * kx;
        ui.canvas.fill_circle(x, y, 2.2, bg);
        ui.canvas.stroke_circle(x, y, 2.2, 1.3, c);
    }
}

/// Crisp 14×14 monochrome vector info-circle icon for About.
fn draw_about_icon(ui: &mut Ui, r: Rect, c: modeldive_ui::canvas::Color) {
    let cx = r.x + r.w / 2.0;
    let cy = r.y + r.h / 2.0;
    ui.canvas.stroke_circle(cx, cy, r.w.min(r.h) / 2.0 - 1.0, 1.35, c);
    ui.canvas.fill_circle(cx, r.y + 4.3, 1.0, c);
    ui.canvas.line(cx, r.y + 6.5, cx, r.bottom() - 3.4, 1.4, c);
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
