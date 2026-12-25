//! "Connect your AI": the tools and local servers found on this computer as rows with one click
//! to use and a real test, drawn the same way in the assistant's panel and in first-run setup.

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Cursor, Font, Ui};

use super::cli::{self, Check, Checks};
use crate::lang::{tr, tr_dyn, trf};
use crate::settings::Settings;

/// A connection the user picked: a provider and, for a local server, one of its models.
#[derive(Debug, Clone, PartialEq)]
pub struct Pick {
    pub provider: String,
    pub model: String,
}

impl Pick {
    /// Make it the assistant's provider.
    pub fn apply(&self, s: &mut Settings) {
        if let Some(i) = s.providers.iter().position(|p| p.name == self.provider) {
            s.provider = i;
            if s.providers[i].model.is_empty() {
                s.providers[i].model = self.model.clone();
            }
        }
    }
}

/// Store a pasted key for the provider called `name` and use it. False when it could not be kept.
pub fn save_key(s: &mut Settings, name: &str, key: &str) -> bool {
    let Some(i) = s.providers.iter().position(|p| p.name == name) else { return false };
    let p = s.providers[i].clone();
    if !p.set_key(s, key.trim()) {
        return false;
    }
    s.provider = i;
    true
}

/// How the rows look and what a click on one does.
#[derive(Clone, Copy, PartialEq)]
pub enum Style {
    /// A "Use …" button on each row.
    Use,
    /// The whole row is a choice (first-run setup).
    Choose,
}

/// Draw what was found, from `r`'s top. Returns the height and what was picked.
pub fn rows(ui: &mut Ui, r: Rect, settings: &Settings, checks: &mut Checks, style: Style, chosen: Option<&str>, note: &mut dyn FnMut(usize, Rect)) -> (f32, Option<Pick>) {
    let t = ui.theme.clone();
    let mut y = r.y;
    let mut picked = None;
    let Some(found) = cli::found() else {
        ui.spinner(ui.at(r, 8.0, 0.0, y, 0.0).x, y + 12.0, 6.0);
        ui.label(ui.at(r, 24.0, r.w - 24.0, y + 2.0, 20.0), &tr("Looking for AI tools on this computer…"), 12.0, Font::Regular, t.muted);
        ui.wake_in(0.15);
        return (30.0, None);
    };
    let mut list: Vec<(Pick, String, bool)> = Vec::new();
    for (id, _) in &found.tools {
        if let Some(p) = settings.providers.iter().find(|p| cli::tool_of(p).is_some_and(|x| x.id == *id)) {
            list.push((Pick { provider: p.name.clone(), model: String::new() }, trf("Found here. Answers come from {}.", &[&cli::destination(p)]), true));
        }
    }
    for (name, models) in &found.servers {
        let sub = if models.is_empty() { tr("Running here, but it has no model yet.") } else { trf("Free and private. Answers with {}.", &[&models[0]]) };
        list.push((Pick { provider: name.to_string(), model: models.first().cloned().unwrap_or_default() }, sub, false));
    }
    if list.is_empty() {
        let s = tr("No AI tool was found on this computer. If you use Claude Code, Codex, Gemini CLI, Cursor, OpenCode, Antigravity, Muse Code, Qwen Code or GitHub Copilot CLI, install it and look again.");
        y += ui.paragraph(Rect::new(r.x, y, r.w, 200.0), &s, 12.0, Font::Regular, t.muted) + 4.0;
    }
    for (k, (pick, sub, testable)) in list.iter().enumerate() {
        let name = tr_dyn(&pick.provider);
        let check = checks.get(&pick.provider);
        let on = chosen == Some(pick.provider.as_str());
        let test_l = match check {
            Some(Check::Running) => tr("Testing…"),
            Some(Check::Works) => tr("✓ Works"),
            _ => tr("Test"),
        };
        let use_l = tr("Use");
        let test_w = if *testable { ui.button_width(&test_l).max(56.0) } else { 0.0 };
        let use_w = if style == Style::Use { ui.button_width(&use_l).max(52.0) } else { 0.0 };
        let lead = if style == Style::Choose { 38.0 } else { 12.0 };
        let text_w = (r.w - lead - test_w - use_w - 30.0).max(60.0);
        let sub_h = ui.paragraph_height(text_w, sub, 11.0, Font::Regular);
        let problem = match &check {
            Some(Check::Problem(sign_in, why)) => Some((*sign_in, why.clone())),
            _ => None,
        };
        let why_h = problem.as_ref().map(|p| ui.paragraph_height(r.w - 24.0, &p.1, 11.5, Font::Regular) + 8.0).unwrap_or(0.0);
        let head_h = (30.0 + sub_h + 6.0).max(48.0);
        let row = Rect::new(r.x, y, r.w, head_h + why_h);
        let test_r = ui.at(row, row.w - use_w - test_w - if use_w > 0.0 { 16.0 } else { 10.0 }, test_w, y + (head_h - 28.0) / 2.0, 28.0);
        let hover = ui.hover(row) && !ui.hover(test_r);
        ui.canvas.fill_round_rect(row, 10.0, if on { t.series.with_alpha(if t.dark { 0.18 } else { 0.10 }) } else if hover && style == Style::Choose { t.wash } else { t.surface });
        ui.canvas.stroke_round_rect(row, 10.0, if on { 1.6 } else { 1.0 }, if on { t.series } else { t.border });
        if style == Style::Choose {
            let dot = ui.at(row, 13.0, 14.0, y + head_h / 2.0 - 7.0, 14.0);
            ui.canvas.stroke_circle(dot.x + 7.0, dot.y + 7.0, 7.0, if on { 1.8 } else { 1.2 }, if on { t.series } else { t.muted });
            if on {
                ui.canvas.fill_circle(dot.x + 7.0, dot.y + 7.0, 3.6, t.series);
            }
        }
        ui.label(ui.at(row, lead, text_w, y + 8.0, 19.0), &name, 13.0, Font::Bold, t.ink);
        ui.paragraph(ui.at(row, lead, text_w, y + 27.0, sub_h + 2.0), sub, 11.0, Font::Regular, t.muted);
        if *testable {
            let running = matches!(check, Some(Check::Running));
            if ui.button_enabled(test_r, &test_l, ButtonKind::Ghost, !running) {
                if let Some(p) = settings.providers.iter().find(|p| p.name == pick.provider) {
                    checks.start(p);
                }
            }
            ui.tooltip(test_r, tr("Asks it for one word, to see that it answers. This counts as one short question on your plan."));
            if running {
                ui.wake_in(0.15);
            }
        }
        if style == Style::Use {
            let b = ui.at(row, row.w - use_w - 10.0, use_w, y + (head_h - 28.0) / 2.0, 28.0);
            note(k, b);
            if ui.button(b, &use_l, ButtonKind::Primary) {
                picked = Some(pick.clone());
            }
            ui.tooltip(b, trf("Use {}", &[&name]));
        } else {
            note(k, row);
            if hover {
                ui.set_cursor(Cursor::Hand);
            }
            if (ui.clicked(row) && !ui.hover(test_r)) | ui.a11y_control(Role::Button, row, &name, on) {
                picked = Some(pick.clone());
            }
        }
        if let Some((sign_in, why)) = problem {
            let ink = t.notice(if sign_in { modeldive_ui::NoticeKind::Warning } else { modeldive_ui::NoticeKind::Error }).1;
            ui.paragraph(Rect::new(row.x + 12.0, y + head_h, row.w - 24.0, why_h), &why, 11.5, Font::Regular, ink);
        }
        y += row.h + 7.0;
    }
    let again = tr("Look again");
    let aw = ui.button_width(&again);
    if ui.button(ui.at(r, 0.0, aw.min(r.w), y, 24.0), &again, ButtonKind::Ghost) {
        cli::look_again();
        checks.clear();
    }
    y += 30.0;
    (y - r.y, picked)
}
