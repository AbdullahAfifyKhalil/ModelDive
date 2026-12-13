//! Client tokens, as Settings (Privacy & data) and Serve (Tokens tab) manage them: make a named
//! token with scopes, an expiry and a rate limit (shown once), rename, revoke, forget; and the
//! in-window confirmation sheet for calls from clients.

use crate::catalog::clients::{self, Client};
use crate::catalog::confirm::Answer;
use crate::catalog::scopes::{self, Scope};
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

const EXPIRY: [&str; 4] = [mark("Never"), mark("7 days"), mark("30 days"), mark("90 days")];
const EXPIRY_DAYS: [Option<f64>; 4] = [None, Some(7.0), Some(30.0), Some(90.0)];

/// The form's state (one per view that shows it).
pub struct Form {
    name: String,
    scopes: [bool; 6],
    expiry: usize,
    rate: String,
    renaming: Option<(String, String)>,
    message: Option<(String, bool)>,
    table: super::table::Table,
}

impl Default for Form {
    fn default() -> Self {
        Form { name: String::new(), scopes: [true, true, false, false, false, false], expiry: 0, rate: clients::DEFAULT_RATE.to_string(), renaming: None, message: None, table: Default::default() }
    }
}

pub fn scope_label(s: Scope) -> String {
    tr(match s {
        Scope::Read => mark("Read: inspect the model, views, snapshots"),
        Scope::Run => mark("Run: model runs and jobs"),
        Scope::Modify => mark("Modify: workspace, settings, open/close models"),
        Scope::Files => mark("Files: write files at given paths"),
        Scope::Network => mark("Network: the Hub and hosted inference"),
        Scope::Admin => mark("Admin: manage client tokens"),
    })
}

fn when(t: Option<u64>) -> String {
    match t {
        None => tr("never"),
        Some(t) => {
            let now = clients::now();
            let d = now.abs_diff(t);
            let n = if d < 120 { trf("{} s", &[&d]) } else if d < 7200 { trf("{} min", &[&(d / 60)]) } else if d < 172_800 { trf("{} h", &[&(d / 3600)]) } else { trf("{} days", &[&(d / 86400)]) };
            if t > now {
                trf("in {}", &[&n])
            } else {
                trf("{} ago", &[&n])
            }
        }
    }
}

fn status(c: &Client) -> (String, bool) {
    if c.revoked {
        (tr("revoked"), false)
    } else if c.expired(clients::now()) {
        (tr("expired"), false)
    } else {
        (tr("active"), true)
    }
}

/// Draw the manager; returns the height used.
pub fn manage(ui: &mut Ui, ctx: &mut Ctx, r: Rect, f: &mut Form, key: &str) -> f32 {
    let t = ui.theme.clone();
    let Some(store) = ctx.clients.clone() else {
        ui.paragraph(Rect::new(r.x, r.y, r.w.min(700.0), 40.0), &tr("Client tokens become available once the server has been turned on once."), 12.5, Font::Regular, t.muted);
        return 40.0;
    };
    let mut y = r.y;
    // The token just made, shown once.
    if let Some((name, token)) = ctx.new_token.clone() {
        let bw = r.w.min(900.0);
        let copy_l = tr("Copy");
        let done_l = tr("Done");
        let copy_w = ui.button_width(&copy_l).clamp(64.0, 90.0);
        let done_w = ui.button_width(&done_l).clamp(64.0, 90.0);
        let stacked = bw < copy_w + done_w + 180.0;
        let bh = if stacked { 96.0 } else { 64.0 };
        let b = Rect::new(r.x, y, bw, bh);
        ui.canvas.fill_round_rect(b, 8.0, t.wash);
        ui.label(Rect::new(b.x + 12.0, b.y + 6.0, (b.w - 24.0).max(40.0), 20.0), &trf("Token for \"{}\" — copy it now; it is not shown again.", &[&name]), 12.5, Font::Medium, t.ink);
        if stacked {
            ui.label(Rect::new(b.x + 12.0, b.y + 30.0, (b.w - 24.0).max(40.0), 22.0), &token, 12.0, Font::Mono, t.ink);
            if ui.button(ui.at(b, 12.0, copy_w, b.y + 60.0, 26.0), &copy_l, ButtonKind::Ghost) {
                ui.state.clipboard_out = Some(token.clone());
                f.message = Some((tr("Copied"), false));
            }
            if ui.button(ui.at(b, 20.0 + copy_w, done_w, b.y + 60.0, 26.0), &done_l, ButtonKind::Normal) {
                ctx.new_token = None;
            }
        } else {
            let btns_w = copy_w + done_w + 20.0;
            ui.label(ui.at(b, 12.0, (b.w - btns_w - 20.0).max(40.0), b.y + 32.0, 22.0), &token, 12.0, Font::Mono, t.ink);
            if ui.button(ui.at(b, b.w - done_w - copy_w - 20.0, copy_w, b.y + 30.0, 26.0), &copy_l, ButtonKind::Ghost) {
                ui.state.clipboard_out = Some(token.clone());
                f.message = Some((tr("Copied"), false));
            }
            if ui.button(ui.at(b, b.w - done_w - 12.0, done_w, b.y + 30.0, 26.0), &done_l, ButtonKind::Normal) {
                ctx.new_token = None;
            }
        }
        y += bh + 10.0;
    }
    // Framed New Client Token Creator Card.
    let card_w = r.w.min(1000.0);
    let inner_w = (card_w - 28.0).max(180.0);
    let scope_cols = if inner_w >= 580.0 { 3 } else if inner_w >= 380.0 { 2 } else { 1 };
    let scope_rows = scopes::ALL.len().div_ceil(scope_cols);
    let rl = tr("calls/min");
    let rw = ui.text_width(&rl, 11.5, Font::Regular) + 8.0;
    let rate_total = 70.0 + 6.0 + rw;
    let names: Vec<String> = EXPIRY.iter().map(|e| tr(e)).collect();
    let ew: f32 = names.iter().map(|n| ui.text_width(n, 12.0, Font::Medium) + 20.0).sum::<f32>().clamp(220.0, 290.0);
    let form_two_rows = 210.0 + 10.0 + rate_total + 10.0 + ew > inner_w;
    let form_h = if form_two_rows { 66.0 } else { 30.0 };
    let scopes_h = scope_rows as f32 * 48.0 + (scope_rows.saturating_sub(1)) as f32 * 6.0;
    let creator_h = 14.0 + 26.0 + 10.0 + form_h + 12.0 + 18.0 + 6.0 + scopes_h + 12.0 + 30.0 + 14.0;
    let creator_card = Rect::new(r.x, y, card_w, creator_h);
    ui.canvas.fill_round_rect(creator_card, 10.0, t.surface);
    ui.canvas.stroke_round_rect(creator_card, 10.0, 1.0, t.border);

    let cp = creator_card.pad(14.0, 14.0, 14.0, 14.0);
    let mut cy = cp.y;
    // Card header with key icon tile.
    let kcol = Color::hex(0xF59E0B);
    let ic = ui.at(cp, 0.0, 24.0, cy, 24.0);
    ui.canvas.fill_round_rect(ic, 6.0, kcol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
    ui.canvas.stroke_circle(ic.x + 9.0, ic.y + 12.0, 3.2, 1.4, kcol);
    ui.canvas.line(ic.x + 12.2, ic.y + 12.0, ic.x + 18.0, ic.y + 12.0, 1.4, kcol);
    ui.canvas.line(ic.x + 16.5, ic.y + 12.0, ic.x + 16.5, ic.y + 15.0, 1.4, kcol);
    ui.label(ui.at(cp, 32.0, (cp.w - 32.0).max(80.0), cy + 3.0, 18.0), &tr("Create client token"), 13.0, Font::Bold, t.ink);
    cy += 34.0;

    // Input row: client name + rate limit + expiry segmented selector.
    let (mut cur_x, mut cur_y) = (0.0f32, cy);
    let name_w = if !form_two_rows { (cp.w - rate_total - ew - 20.0).clamp(180.0, 320.0) } else { (cp.w - rate_total - 10.0).clamp(120.0, 280.0) };
    ui.text_field(id(&format!("{key}-tok-name")), ui.at(cp, cur_x, name_w, cur_y, 28.0), &mut f.name, &tr("Client name, e.g. notebook or agent"));
    cur_x += name_w + 10.0;
    if cur_x + rate_total > cp.w {
        cur_x = 0.0;
        cur_y += 34.0;
    }
    ui.text_field(id(&format!("{key}-tok-rate")), ui.at(cp, cur_x, 70.0, cur_y, 28.0), &mut f.rate, "600");
    ui.label(ui.at(cp, cur_x + 76.0, rw.min((cp.w - cur_x - 76.0).max(0.0)), cur_y, 28.0), &rl, 11.5, Font::Regular, t.muted);
    cur_x += rate_total + 10.0;
    if cur_x + ew > cp.w {
        cur_x = 0.0;
        cur_y += 34.0;
    }
    let seg_w = ew.min((cp.w - cur_x).max(120.0));
    if let Some(i) = super::segmented_fit(ui, ui.at(cp, cur_x, seg_w, cur_y, 28.0), &EXPIRY, f.expiry) {
        f.expiry = i;
    }
    cy = cur_y + 40.0;

    // Selectable Scope Cards Grid.
    ui.label(Rect::new(cp.x, cy, cp.w, 16.0), &tr("Permissions & scopes").to_uppercase(), 10.0, Font::Bold, t.muted);
    cy += 22.0;
    let sgap = 7.0;
    let scw = (cp.w - sgap * (scope_cols - 1) as f32) / scope_cols as f32;
    let scope_meta: [(Color, &str, &str); 6] = [
        (Color::hex(0x3B82F6), mark("Read"), mark("Inspect model, views & snapshots")),
        (Color::hex(0x10B981), mark("Run"), mark("Execute inference & jobs")),
        (Color::hex(0xF59E0B), mark("Modify"), mark("Change workspace, settings & models")),
        (Color::hex(0x8B5CF6), mark("Files"), mark("Write output files at given paths")),
        (Color::hex(0x06B6D4), mark("Network"), mark("Access Hub & hosted inference")),
        (Color::hex(0xEF4444), mark("Admin"), mark("Create & revoke client tokens")),
    ];
    for (i, _s) in scopes::ALL.iter().enumerate() {
        let col_i = i % scope_cols;
        let row_i = i / scope_cols;
        let sr = ui.at(cp, col_i as f32 * (scw + sgap), scw, cy + row_i as f32 * 54.0, 48.0);
        let on = f.scopes[i];
        let hov = ui.hover(sr);
        let (scol, title, desc) = scope_meta[i];
        ui.canvas.fill_round_rect(sr, 8.0, if on { scol.with_alpha(if t.dark { 0.16 } else { 0.08 }) } else if hov { t.wash } else { t.chrome });
        ui.canvas.stroke_round_rect(sr, 8.0, 1.0, if on { scol.with_alpha(0.55) } else { t.border.with_alpha(0.7) });
        if hov {
            ui.set_cursor(Cursor::Hand);
        }
        // Custom crisp checkbox indicator on leading side.
        let cb = ui.at(sr, 10.0, 16.0, sr.y + 10.0, 16.0);
        ui.canvas.fill_round_rect(cb, 4.5, if on { scol } else { t.surface });
        ui.canvas.stroke_round_rect(cb, 4.5, 1.0, if on { scol } else { t.border });
        if on {
            ui.canvas.line(cb.x + 4.0, cb.y + 8.0, cb.x + 7.0, cb.y + 11.0, 1.6, Color::WHITE);
            ui.canvas.line(cb.x + 7.0, cb.y + 11.0, cb.x + 12.2, cb.y + 5.0, 1.6, Color::WHITE);
        }
        ui.label(ui.at(sr, 33.0, (sr.w - 40.0).max(40.0), sr.y + 7.0, 16.0), &tr(title), 12.0, Font::Bold, if on { t.ink } else { t.ink2 });
        ui.label(ui.at(sr, 33.0, (sr.w - 40.0).max(40.0), sr.y + 24.0, 15.0), &tr(desc), 10.5, Font::Regular, t.muted);
        if ui.clicked(sr) | ui.a11y_control(modeldive_ui::a11y::Role::CheckBox, sr, &scope_label(scopes::ALL[i]), on) {
            f.scopes[i] = !on;
        }
    }
    cy += scopes_h + 14.0;
    let make = tr("Make token");
    let mw = ui.button_width(&make).max(114.0).min(cp.w);
    if ui.button(ui.at(cp, 0.0, mw, cy, 30.0), &make, ButtonKind::Primary) {
        let chosen: Vec<Scope> = scopes::ALL.iter().zip(f.scopes).filter(|(_, on)| *on).map(|(s, _)| *s).collect();
        let rate = f.rate.trim().parse::<u32>().ok();
        match store.create(&f.name, chosen, EXPIRY_DAYS[f.expiry], rate) {
            Ok((c, token)) => {
                ctx.new_token = Some((c.name.clone(), token));
                f.name.clear();
                f.message = None;
            }
            Err(e) => f.message = Some((e, true)),
        }
    }
    if let Some((m, bad)) = &f.message {
        let msg_w = (cp.w - mw - 12.0).max(60.0);
        ui.label(ui.at(cp, mw + 12.0, msg_w, cy, 30.0), m, 12.0, Font::Medium, if *bad { t.critical } else { t.good });
    }
    y = creator_card.bottom() + 12.0;

    // Framed Active Tokens List Card.
    use super::table::{Column, Value};
    let list = store.list();
    let cols = [Column::new(mark("Name"), 0.24), Column::new(mark("Scopes"), 0.32).mono(), Column::new(mark("Last used"), 0.15), Column::new(mark("Expires"), 0.15), Column::new(mark("Status"), 0.14)];
    let cell = |row: usize, col: usize| {
        let c = &list[row];
        match col {
            0 => Value::Text(if c.builtin { tr("ModelDive app token") } else { c.name.clone() }),
            1 => Value::Text(scopes::list_string(&c.scopes)),
            2 => Value::Num(c.last_used.map_or(0.0, |v| v as f64), when(c.last_used)),
            3 => Value::Num(c.expires.map_or(f64::MAX, |v| v as f64), when(c.expires)),
            _ => Value::Text(status(c).0),
        }
    };
    let actions_h = 38.0;
    let natural_th = ((list.len() as f32 + 1.0) * 30.0 + 12.0).clamp(96.0, 240.0);
    let th = if r.bottom() > y + actions_h + 130.0 {
        natural_th.min(r.bottom() - y - actions_h - 44.0)
    } else {
        natural_th
    };
    let list_card_h = 38.0 + th + actions_h + 12.0;
    let list_card = Rect::new(r.x, y, card_w, list_card_h);
    ui.canvas.fill_round_rect(list_card, 10.0, t.surface);
    ui.canvas.stroke_round_rect(list_card, 10.0, 1.0, t.border);
    let lp = list_card.pad(14.0, 10.0, 14.0, 10.0);
    ui.label(Rect::new(lp.x, lp.y, lp.w, 22.0), &trf("Issued tokens ({})", &[&list.len()]), 12.5, Font::Bold, t.ink);
    let table_r = Rect::new(lp.x, lp.y + 28.0, lp.w, th);
    let ev = f.table.draw(ui, ctx, &format!("{key}-tokens"), table_r, &cols, list.len(), 30.0, &cell, None);
    if ev.clicked.is_some() {
        f.renaming = None;
    }
    y = table_r.bottom() + 8.0;
    let chosen = f.table.selected.and_then(|i| list.get(i)).filter(|c| !c.builtin);
    let row = Rect::new(lp.x, y, lp.w, 28.0);
    match chosen {
        None => ui.label(ui.at(row, 0.0, row.w, y, 28.0), &tr("Choose a client in the list to rename, revoke or forget it."), 12.0, Font::Regular, t.muted),
        Some(c) => {
            let mut x = 0.0;
            let mut ay = y;
            let lbl = trf("“{}”:", &[&c.name]);
            let lw = (ui.text_width(&lbl, 12.5, Font::Medium) + 10.0).min(row.w);
            ui.label(ui.at(row, x, lw, ay, 28.0), &lbl, 12.5, Font::Medium, t.ink);
            x += lw;
            let renaming = f.renaming.as_ref().is_some_and(|(id, _)| *id == c.id);
            if renaming {
                let fw = 220.0f32.min(row.w);
                if x + fw > row.w {
                    x = 0.0;
                    ay += 34.0;
                }
                if let Some((_, text)) = f.renaming.as_mut() {
                    ui.text_field(id(&format!("{key}-ren-{}", c.id)), ui.at(row, x, fw, ay, 28.0), text, "");
                }
                x += fw + 8.0;
                let save = tr("Save");
                let w = ui.button_width(&save).max(70.0).min(row.w);
                if x + w > row.w {
                    x = 0.0;
                    ay += 34.0;
                }
                if ui.button(ui.at(row, x, w, ay, 28.0), &save, ButtonKind::Normal) {
                    if let Some((cid, text)) = f.renaming.take() {
                        if let Err(e) = store.rename(&cid, &text) {
                            f.message = Some((e, true));
                        }
                    }
                }
                x += w + 8.0;
            } else {
                let ren = tr("Rename");
                let w = ui.button_width(&ren).max(70.0).min(row.w);
                if x + w > row.w {
                    x = 0.0;
                    ay += 34.0;
                }
                if ui.button(ui.at(row, x, w, ay, 28.0), &ren, ButtonKind::Normal) {
                    f.renaming = Some((c.id.clone(), c.name.clone()));
                }
                x += w + 8.0;
            }
            let good = status(c).1;
            let label = if good { tr("Revoke") } else { tr("Forget") };
            let w = ui.button_width(&label).max(70.0).min(row.w);
            if x + w > row.w {
                x = 0.0;
                ay += 34.0;
            }
            if ui.button(ui.at(row, x, w, ay, 28.0), &label, ButtonKind::Normal) {
                if good { let _ = store.revoke(&c.id); } else { let _ = store.forget(&c.id); }
            }
            y = ay;
        }
    }
    y += actions_h;
    y - r.y
}

/// The confirmation sheet for calls from clients (bottom right, does not block the window).
pub fn sheet(ui: &mut Ui, ctx: &Ctx, all: Rect) {
    sheet_with_escape(ui, ctx, all, true);
}

/// Draw the confirmation sheet, only handling Escape when `allow_escape` is true (topmost modal).
pub fn sheet_with_escape(ui: &mut Ui, ctx: &Ctx, all: Rect, allow_escape: bool) {
    SHEET_RECTS.with(|c| c.borrow_mut().clear());
    let Some(c) = ctx.confirm.clone() else { return };
    let pending = c.pending();
    let Some(a) = pending.first() else { return };
    let t = ui.theme.clone();
    let w = 440.0f32.min(all.w - 32.0);
    let wide = [tr("Allow once"), tr("Always allow"), tr("Deny")].iter().map(|l| ui.button_width(l) + 8.0).sum::<f32>() + 16.0 <= w - 28.0;
    let h = if wide { 178.0 } else { 246.0 };
    let r = Rect::new(all.right() - w - 16.0, all.bottom() - h - 40.0, w, h);
    ui.canvas.fill_round_rect(r.inset(-1.0), 11.0, t.border);
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    let x = r.x + 14.0;
    let more = if pending.len() > 1 { format!(" (+{})", pending.len() - 1) } else { String::new() };
    ui.label(Rect::new(x, r.y + 10.0, w - 28.0, 20.0), &format!("{}{more}", trf("\"{}\" wants to: {}", &[&a.client, &a.title])), 13.0, Font::Medium, t.ink);
    ui.label(Rect::new(x, r.y + 34.0, w - 28.0, 18.0), &a.capability, 12.0, Font::Mono, t.ink2);
    let args = if a.arguments.chars().count() > 160 { format!("{}…", a.arguments.chars().take(160).collect::<String>()) } else { a.arguments.clone() };
    ui.paragraph(Rect::new(x, r.y + 56.0, w - 28.0, 44.0), &args, 11.5, Font::Mono, t.muted);
    ui.label(Rect::new(x, r.y + 102.0, w - 28.0, 18.0), &trf("Denied automatically in {} s", &[&c.seconds_left(a)]), 11.5, Font::Regular, t.muted);
    // Buttons sized by their words (never cut): one row when they fit, else stacked.
    let labels = [tr("Allow once"), tr("Always allow"), tr("Deny")];
    let widths: Vec<f32> = labels.iter().map(|l| ui.button_width(l) + 8.0).collect();
    let one_row = widths.iter().sum::<f32>() + 16.0 <= w - 28.0;
    let bw = if one_row { (w - 28.0 - 16.0) / 3.0 } else { w - 28.0 };
    let answers = [Answer::Once, Answer::Always, Answer::Deny];
    let kinds = [ButtonKind::Primary, ButtonKind::Normal, ButtonKind::Ghost];
    let names = ["confirm_once", "confirm_always", "confirm_deny"];
    for k in 0..3 {
        let b = if one_row { Rect::new(x + k as f32 * (bw + 8.0), r.bottom() - 40.0, bw, 28.0) } else { Rect::new(x, r.bottom() - 40.0 - (2 - k) as f32 * 34.0, bw, 28.0) };
        SHEET_RECTS.with(|c| c.borrow_mut().push((names[k], b)));
        if ui.button(b, &labels[k], kinds[k]) || (k == 2 && allow_escape && ui.input.key(modeldive_ui::Key::Escape)) {
            c.answer(a.id, answers[k]);
        }
        if k == 1 {
            ui.tooltip(b, tr("Always allow this capability for this client"));
        }
    }
    SHEET_BOUNDS.with(|b| b.set(Some(r)));
    ui.wake_in(0.5);
}

thread_local! {
    static SHEET_RECTS: std::cell::RefCell<Vec<(&'static str, Rect)>> = const { std::cell::RefCell::new(Vec::new()) };
    static SHEET_BOUNDS: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
}

/// The sheet's outer rectangle from the previous frame, when a confirmation is active (used to
/// block clicks underneath the sheet without blocking the rest of the window).
pub fn sheet_bounds(ctx: &Ctx) -> Option<Rect> {
    if ctx.confirm.as_ref().is_some_and(|c| !c.pending().is_empty()) {
        SHEET_BOUNDS.with(|b| b.get())
    } else {
        None
    }
}

/// Where the confirmation sheet's buttons were drawn last (scripted real-window flows).
pub fn sheet_rects() -> Vec<(&'static str, Rect)> {
    SHEET_RECTS.with(|c| c.borrow().clone())
}
