//! The data table every view uses: sortable columns (click a heading; again to reverse), rows
//! drawn only while visible, columns resized by dragging a heading's edge, right-to-left column
//! order, ↑ ↓ to move and ⏎ to open the chosen row, and "Open in…" on the chosen row (also on
//! right-click).

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, id2, Cursor, Font, Key, Ui};

use crate::components::{open_in_menu, open_in_width, OpenIn};
use crate::lang::tr_dyn;
use crate::Ctx;

/// A column: its heading (English, translated when drawn), its share of the width, and how its
/// values look.
#[derive(Clone)]
pub struct Column {
    pub title: std::borrow::Cow<'static, str>,
    /// The title is an app string to translate (not a name from the data).
    translate: bool,
    pub share: f32,
    pub mono: bool,
}

impl Column {
    pub const fn new(title: &'static str, share: f32) -> Column {
        Column { title: std::borrow::Cow::Borrowed(title), translate: true, share, mono: false }
    }
    /// A column named by the data (shown as it is).
    pub fn named(title: &str, share: f32) -> Column {
        Column { title: std::borrow::Cow::Owned(title.to_string()), translate: false, share, mono: false }
    }
    pub fn mono(mut self) -> Column {
        self.mono = true;
        self
    }
}

/// One cell.
pub enum Value {
    Text(String),
    /// A number (sorted by value) and how it is shown.
    Num(f64, String),
    /// A tick box.
    Check(bool),
}

impl Value {
    fn key(&self) -> (f64, &str) {
        match self {
            Value::Text(s) => (0.0, s),
            Value::Num(v, _) => (if v.is_finite() { *v } else { f64::MIN }, ""),
            Value::Check(b) => (*b as u8 as f64, ""),
        }
    }
}

/// What happened in the table this frame (rows are the caller's row numbers).
#[derive(Default)]
pub struct Events {
    pub clicked: Option<usize>,
    /// ⏎ or a double-click on a row.
    pub activated: Option<usize>,
    /// A tick box changed: (row, column).
    pub toggled: Option<(usize, usize)>,
}

/// A table's state, kept by the view: sort, column widths, the chosen row.
#[derive(Default)]
pub struct Table {
    sort: Option<(usize, bool)>,
    shares: Vec<f32>,
    /// Columns whose values are numbers (seen when the rows were last drawn): their titles stand over them.
    right: Vec<bool>,
    pub selected: Option<usize>,
    resizing: Option<(usize, f32, f32, f32)>,
}

const HEAD_H: f32 = 26.0;

impl Table {
    /// The row order shown (sorted when a column was clicked).
    fn order(&self, rows: usize, cell: &dyn Fn(usize, usize) -> Value) -> Vec<usize> {
        let mut order: Vec<usize> = (0..rows).collect();
        if let Some((c, descending)) = self.sort {
            let keys: Vec<Value> = (0..rows).map(|r| cell(r, c)).collect();
            order.sort_by(|&a, &b| {
                let (ka, kb) = (keys[a].key(), keys[b].key());
                let o = ka.0.total_cmp(&kb.0).then_with(|| ka.1.to_lowercase().cmp(&kb.1.to_lowercase()));
                if descending { o.reverse() } else { o }
            });
        }
        order
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, name: &str, r: Rect, cols: &[Column], rows: usize, row_h: f32, cell: &dyn Fn(usize, usize) -> Value, open_in: Option<&dyn Fn(usize) -> Vec<OpenIn>>) -> Events {
        let t = ui.theme.clone();
        let wid = id(name);
        let row_h = row_h.max(1.0);
        let mut ev = Events::default();
        if self.shares.len() != cols.len() {
            let total: f32 = cols.iter().map(|c| c.share).sum::<f32>().max(1e-6);
            self.shares = cols.iter().map(|c| c.share / total).collect();
            self.sort = None;
            self.resizing = None;
        }
        if self.sort.is_some_and(|(c, _)| c >= cols.len()) {
            self.sort = None;
        }
        // Headings stand over their numbers from the first frame, also for a table made anew each time.
        if self.right.is_empty() && rows > 0 {
            self.right = (0..cols.len()).map(|c| matches!(cell(0, c), Value::Num(..))).collect();
        }
        // Column edges, in reading order (mirrored in right-to-left languages).
        let spans: Vec<(f32, f32)> = {
            let mut acc = 0.0;
            self.shares
                .iter()
                .map(|s| {
                    let w = s * r.w;
                    let x = if ui.state.rtl { r.right() - acc - w } else { r.x + acc };
                    acc += w;
                    (x, w)
                })
                .collect()
        };
        // Headings: click to sort, drag an edge to resize.
        let head = Rect::new(r.x, r.y, r.w, HEAD_H);
        ui.canvas.fill_rect(Rect::new(r.x, head.bottom() - 1.0, r.w, 1.0), t.border);
        let mut title_buf = String::new();
        for (i, c) in cols.iter().enumerate() {
            let (x, w) = spans[i];
            let cell_r = Rect::new(x + 6.0, r.y, w - 12.0, HEAD_H);
            let arrow = match self.sort {
                Some((k, d)) if k == i => if d { " ↓" } else { " ↑" },
                _ => "",
            };
            let right = self.right.get(i) == Some(&true);
            let title = |ui: &mut Ui, r: Rect, s: &str| if right { ui.label_right(if i + 1 == cols.len() { r.pad(0.0, 0.0, 6.0, 0.0) } else { r }, s, 11.0, Font::Bold, t.muted) } else { ui.label(r, s, 11.0, Font::Bold, t.muted) };
            if !c.title.is_empty() {
                if arrow.is_empty() && !c.translate {
                    title(ui, cell_r, &c.title);
                } else {
                    title_buf.clear();
                    if c.translate {
                        title_buf.push_str(&tr_dyn(&c.title));
                    } else {
                        title_buf.push_str(&c.title);
                    }
                    title_buf.push_str(arrow);
                    title(ui, cell_r, &title_buf);
                }
            }
            let edge_x = if ui.state.rtl { x } else { x + w };
            let edge = Rect::new(edge_x - 3.0, r.y, 6.0, HEAD_H);
            if i + 1 < cols.len() && ui.hover(edge) {
                ui.set_cursor(Cursor::ResizeH);
                if ui.input.pressed {
                    self.resizing = Some((i, ui.input.mouse.0, self.shares[i], self.shares[i + 1]));
                }
            } else if ui.clicked(Rect::new(x, r.y, w, HEAD_H)) && !c.title.is_empty() {
                self.sort = match self.sort {
                    Some((k, false)) if k == i => Some((i, true)),
                    Some((k, true)) if k == i => None,
                    _ => Some((i, false)),
                };
            }
        }
        if let Some((i, x0, a, b)) = self.resizing {
            if ui.input.down && i + 1 < self.shares.len() {
                let d = (ui.input.mouse.0 - x0) / r.w.max(1.0) * if ui.state.rtl { -1.0 } else { 1.0 };
                let min_s = 0.03f32.min(a).min(b);
                let lo = -(a - min_s);
                let d = d.clamp(lo, (b - min_s).max(lo));
                self.shares[i] = a + d;
                self.shares[i + 1] = b - d;
                ui.set_cursor(Cursor::ResizeH);
            } else {
                self.resizing = None;
            }
        }
        // Unsorted tables need zero allocation; sorted tables build an order index once.
        let sorted_order = if self.sort.is_some() { Some(self.order(rows, cell)) } else { None };
        let row_at = |pos: usize| -> usize {
            match &sorted_order {
                Some(o) => o[pos],
                None => pos,
            }
        };
        let total_rows = sorted_order.as_ref().map_or(rows, Vec::len);
        // Keys while the table has focus.
        let body = r.pad(0.0, HEAD_H, 0.0, 0.0);
        // A Tab stop and a list for screen readers (rows are its items; only those in sight).
        ui.focus_stop(wid, body, false);
        ui.a11y_node(modeldive_ui::a11y::Node::new(wid, modeldive_ui::a11y::Role::List, name, body));
        if ui.state.focus == Some(wid) && total_rows > 0 {
            let at = self.selected.and_then(|s| match &sorted_order {
                Some(o) => o.iter().position(|&o| o == s),
                None => (s < rows).then_some(s),
            });
            let mut moved = None;
            for k in &ui.input.keys {
                match k {
                    Key::Down => moved = Some(at.map_or(0, |a| (a + 1).min(total_rows - 1))),
                    Key::Up => moved = Some(at.map_or(0, |a| a.saturating_sub(1))),
                    Key::Home => moved = Some(0),
                    Key::End => moved = Some(total_rows - 1),
                    Key::Enter => ev.activated = self.selected,
                    _ => {}
                }
            }
            if let Some(m) = moved {
                self.selected = Some(row_at(m));
                ev.clicked = self.selected;
                // Keep the chosen row in sight.
                let (sx, sy) = ui.state.scroll.get(&wid).copied().unwrap_or((0.0, 0.0));
                let y = m as f32 * row_h;
                let sy = if y < sy { y } else if y + row_h > sy + body.h { y + row_h - body.h } else { sy };
                ui.state.scroll.insert(wid, (sx, sy));
            }
        }
        // Rows: only those in sight are drawn, evaluating each cell ONCE per visible row.
        let count = (body.h.max(0.0) / row_h).ceil() as usize + 1;
        let selected = self.selected;
        let mut menu_row = None;
        let mut row_vals: Vec<Value> = Vec::with_capacity(cols.len());
        let mut right = std::mem::take(&mut self.right);
        let mut a11y_buf = String::with_capacity(96);
        ui.scroll(wid, body, |ui, area| {
            let sy = (body.y - area.y).max(0.0);
            let first = (sy / row_h).floor().max(0.0) as usize;
            let end = first.saturating_add(count).min(total_rows);
            for pos in first..end {
                let row = row_at(pos);
                let rr = Rect::new(area.x, area.y + pos as f32 * row_h, area.w, row_h);
                if pos == first {
                    FIRST_ROWS.with(|m| {
                        let mut map = m.borrow_mut();
                        if let Some(slot) = map.get_mut(name) {
                            *slot = rr;
                        } else {
                            map.insert(name.to_string(), rr);
                        }
                    });
                }
                let on = selected == Some(row);
                row_vals.clear();
                let build_a11y = !ui.state.a11y_skip;
                if build_a11y {
                    a11y_buf.clear();
                }
                for c in 0..cols.len() {
                    let v = cell(row, c);
                    if build_a11y {
                        if c > 0 {
                            a11y_buf.push_str(", ");
                        }
                        match &v {
                            Value::Text(s) | Value::Num(_, s) => a11y_buf.push_str(s),
                            Value::Check(b) => a11y_buf.push_str(if *b { "yes" } else { "no" }),
                        }
                    }
                    row_vals.push(v);
                }
                if build_a11y || !ui.state.a11y_actions.is_empty() {
                    let rid = id2(name, row) ^ wid;
                    if build_a11y {
                        let mut n = modeldive_ui::a11y::Node::new(rid, modeldive_ui::a11y::Role::ListItem, &a11y_buf, rr);
                        n.parent = Some(wid);
                        n.selected = on;
                        ui.a11y_node(n);
                    }
                    if ui.take_action(rid, modeldive_ui::a11y::Action::Press) {
                        ev.clicked = Some(row);
                    }
                }
                if on {
                    ui.canvas.fill_round_rect(rr.pad(2.0, 1.0, 2.0, 1.0), 5.0, t.series.with_alpha(0.12));
                } else if ui.hover(rr) && ui.hover(body) {
                    ui.canvas.fill_round_rect(rr.pad(2.0, 1.0, 2.0, 1.0), 5.0, t.wash);
                }
                right = row_vals.iter().map(|v| matches!(v, Value::Num(..))).collect();
                for (c, (col, val)) in cols.iter().zip(row_vals.iter()).enumerate() {
                    let (x, w) = spans[c];
                    let cr = Rect::new(x + 6.0, rr.y, (w - 12.0).max(0.0), row_h);
                    match val {
                        Value::Text(s) => ui.label(cr, s, 12.0, if col.mono { Font::Mono } else { Font::Regular }, t.ink),
                        Value::Num(_, s) => ui.label_right(if c + 1 == cols.len() { cr.pad(0.0, 0.0, 6.0, 0.0) } else { cr }, s, 12.0, if col.mono { Font::Mono } else { Font::Regular }, t.ink),
                        Value::Check(b) => {
                            let b = *b;
                            let cid = id2(name, row) ^ id2("checkbox", c).rotate_left(13) ^ wid;
                            let focused = ui.focus_stop(cid, cr, false);
                            let mut node = modeldive_ui::a11y::Node::new(cid, modeldive_ui::a11y::Role::CheckBox, "", cr);
                            node.value = Some(if b { "1" } else { "0" }.into());
                            ui.a11y_node(node);
                            let bx = Rect::new(if ui.state.rtl { cr.right() - 16.0 } else { cr.x }, cr.y + (cr.h - 16.0) / 2.0, 16.0, 16.0);
                            if b {
                                ui.canvas.fill_round_rect(bx, 4.0, t.series_strong);
                                ui.canvas.line(bx.x + 4.0, bx.y + 8.5, bx.x + 7.0, bx.y + 11.5, 1.8, modeldive_ui::Color::WHITE);
                                ui.canvas.line(bx.x + 7.0, bx.y + 11.5, bx.x + 12.0, bx.y + 5.0, 1.8, modeldive_ui::Color::WHITE);
                            } else {
                                ui.canvas.fill_round_rect(bx, 4.0, t.surface);
                                ui.canvas.stroke_round_rect(bx, 4.0, 1.0, t.axis);
                            }
                            if ui.hover(cr) {
                                ui.set_cursor(Cursor::Hand);
                            }
                            if ui.clicked(cr) || ui.activated(cid, focused) {
                                ev.toggled = Some((row, c));
                            }
                        }
                    }
                }
                ui.canvas.fill_rect(Rect::new(rr.x, rr.bottom() - 1.0, rr.w, 1.0), t.grid);
                if ui.hover(body) && ui.hover(rr) && ev.toggled.is_none() && (ui.input.pressed || ui.input.right) {
                    ev.clicked = Some(row);
                    ui.state.focus = Some(wid);
                    if ui.input.double {
                        ev.activated = Some(row);
                    }
                    if ui.input.right {
                        menu_row = Some((row, rr));
                    }
                }
            }
            total_rows as f32 * row_h
        });
        self.right = right;
        if ev.clicked.is_some() {
            self.selected = ev.clicked;
        }
        // "Open in…" on the chosen row, at its trailing end.
        if let (Some(choices), Some(row)) = (open_in, self.selected) {
            let pos = match &sorted_order {
                Some(o) => o.iter().position(|&o| o == row),
                None => (row < rows).then_some(row),
            };
            if let Some(pos) = pos {
                let (_, sy) = ui.state.scroll.get(&wid).copied().unwrap_or((0.0, 0.0));
                let y = body.y + pos as f32 * row_h - sy;
                let ow = open_in_width(ui);
                let b = ui.at(body, body.w - ow - 10.0, ow, y + (row_h - 22.0) / 2.0, 22.0);
                let item = menu_row.map(|(_, rr)| rr);
                if y >= body.y - 1.0 && y + row_h <= body.bottom() + 1.0 || item.is_some() {
                    ui.canvas.fill_round_rect(b.inset(-2.0), 6.0, t.surface);
                    open_in_menu(ui, ctx, b, item, id2(name, 7), &choices(row));
                }
            }
        }
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_numbers_by_value_and_text_without_case() {
        let vals = [("b", 10.0), ("A", 2.0), ("c", 33.0)];
        let cell = |r: usize, c: usize| if c == 0 { Value::Text(vals[r].0.into()) } else { Value::Num(vals[r].1, vals[r].1.to_string()) };
        let mut t = Table { sort: Some((1, false)), ..Default::default() };
        assert_eq!(t.order(3, &cell), vec![1, 0, 2]);
        t.sort = Some((1, true));
        assert_eq!(t.order(3, &cell), vec![2, 0, 1]);
        t.sort = Some((0, false));
        assert_eq!(t.order(3, &cell), vec![1, 0, 2]);
    }
}

thread_local! {
    static FIRST_ROWS: std::cell::RefCell<std::collections::BTreeMap<String, Rect>> = const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Where each table drew its first visible row last (scripted real-window flows).
pub fn first_rows() -> Vec<(String, Rect)> {
    FIRST_ROWS.with(|m| m.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect())
}
