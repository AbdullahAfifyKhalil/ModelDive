//! Editing one line or a block of text: the caret and the selection, kept in logical (typed)
//! order and drawn where the glyphs really are, so right-to-left and mixed text place them
//! correctly. Arrow keys move the way the text reads on screen.

use crate::text::Text;
use crate::ui::{Input, Key};
use crate::Font;

/// Strong right-to-left letters (Hebrew, Arabic, Syriac, Thaana, N'Ko and their presentation forms).
pub fn is_rtl(c: char) -> bool {
    matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF)
}

/// The direction a piece of text reads in: that of its first strong letter, else `fallback`.
pub fn base_rtl(s: &str, fallback: bool) -> bool {
    s.chars().find(|c| is_rtl(*c) || c.is_alphabetic()).map_or(fallback, is_rtl)
}

/// Each character's direction: letters have their own, everything else takes the last letter's.
fn directions(chars: &[char], base: bool) -> Vec<bool> {
    let mut last = base;
    chars
        .iter()
        .map(|&c| {
            if is_rtl(c) {
                last = true;
            } else if c.is_alphabetic() {
                last = false;
            }
            last
        })
        .collect()
}

/// The x of every caret position 0..=n (n = characters of `s`), measured from where the text
/// starts drawing, as `s` is drawn (`s` is exactly the drawn string).
pub fn caret_xs(text: &mut Text, s: &str, size: f32, font: Font, scale: f32, base: bool) -> Vec<f32> {
    let chars: Vec<char> = s.chars().collect();
    let dirs = directions(&chars, base);
    let mut boxes = Vec::with_capacity(chars.len());
    let mut at = 0usize;
    let mut run = 0.0f32;
    for c in &chars {
        let end = at + c.len_utf8();
        let piece = text.span(s, at..end, size, font, scale).and_then(|p| p.first().copied());
        let b = piece.unwrap_or_else(|| {
            let w = text.width(&s[at..end], size, font, scale);
            (run, run + w)
        });
        run = run.max(b.1);
        boxes.push(b);
        at = end;
    }
    let mut out = Vec::with_capacity(chars.len() + 1);
    for i in 0..=chars.len() {
        out.push(if i < chars.len() {
            if dirs[i] { boxes[i].1 } else { boxes[i].0 }
        } else if let Some(&(a, b)) = boxes.last() {
            if dirs[i - 1] { a } else { b }
        } else {
            0.0
        });
    }
    out
}

/// The caret position nearest to `x` (same origin as `caret_xs`).
pub fn index_at(xs: &[f32], x: f32) -> usize {
    xs.iter().enumerate().min_by(|a, b| (a.1 - x).abs().total_cmp(&(b.1 - x).abs())).map_or(0, |(i, _)| i)
}

/// The selected character range, if any.
pub fn selection(caret: usize, anchor: Option<usize>) -> Option<(usize, usize)> {
    anchor.filter(|&a| a != caret).map(|a| (a.min(caret), a.max(caret)))
}

/// Word boundaries `(start, end)` (in character indices) around `at`, for double-click selection.
pub fn word_bounds(s: &str, at: usize) -> (usize, usize) {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return (0, 0);
    }
    let idx = at.min(chars.len().saturating_sub(1));
    let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '-' || c == '.';
    let kind = is_word(chars[idx]);
    let mut a = idx;
    while a > 0 && is_word(chars[a - 1]) == kind && !chars[a - 1].is_whitespace() {
        a -= 1;
    }
    let mut b = idx + 1;
    while b < chars.len() && is_word(chars[b]) == kind && !chars[b].is_whitespace() {
        b += 1;
    }
    (a, b)
}

fn word_prev(chars: &[char], from: usize) -> usize {
    let mut i = from.min(chars.len());
    let is_sep = |c: char| c.is_whitespace() || matches!(c, '/' | '\\' | '.' | ',' | ':' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '-' | '_');
    while i > 0 && is_sep(chars[i - 1]) {
        i -= 1;
    }
    while i > 0 && !is_sep(chars[i - 1]) {
        i -= 1;
    }
    i
}

fn word_next(chars: &[char], from: usize) -> usize {
    let mut i = from.min(chars.len());
    let n = chars.len();
    let is_sep = |c: char| c.is_whitespace() || matches!(c, '/' | '\\' | '.' | ',' | ':' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '-' | '_');
    while i < n && !is_sep(chars[i]) {
        i += 1;
    }
    while i < n && is_sep(chars[i]) {
        i += 1;
    }
    i
}

fn line_start(chars: &[char], from: usize) -> usize {
    let mut i = from.min(chars.len());
    while i > 0 && chars[i - 1] != '\n' {
        i -= 1;
    }
    i
}

fn line_end(chars: &[char], from: usize) -> usize {
    let mut i = from.min(chars.len());
    while i < chars.len() && chars[i] != '\n' {
        i += 1;
    }
    i
}

fn move_line(chars: &[char], from: usize, up: bool) -> usize {
    let ls = line_start(chars, from);
    let col = from.saturating_sub(ls);
    if up {
        if ls == 0 {
            return 0;
        }
        let prev_end = ls - 1;
        let prev_start = line_start(chars, prev_end);
        (prev_start + col).min(prev_end)
    } else {
        let le = line_end(chars, from);
        if le >= chars.len() {
            return chars.len();
        }
        let next_start = le + 1;
        let next_end = line_end(chars, next_start);
        (next_start + col).min(next_end)
    }
}

/// Apply this frame's typing to `value`. `rtl` says the text reads right to left, so the arrow
/// keys swap. Returns (submitted, text to copy).
pub fn edit(value: &mut String, caret: &mut usize, anchor: &mut Option<usize>, input: &Input, multiline: bool, rtl: bool) -> (bool, Option<String>) {
    edit_mode(value, caret, anchor, input, multiline, multiline, rtl, true)
}

/// Apply typing with explicit control over whether plain Enter submits (chat boxes) or inserts a
/// newline (multi-line editors), and whether clipboard copy/cut is allowed (disabled for secrets).
#[allow(clippy::too_many_arguments)]
pub fn edit_mode(
    value: &mut String,
    caret: &mut usize,
    anchor: &mut Option<usize>,
    input: &Input,
    multiline: bool,
    enter_submits: bool,
    rtl: bool,
    allow_copy: bool,
) -> (bool, Option<String>) {
    let mut chars: Vec<char> = value.chars().collect();
    *caret = (*caret).min(chars.len());
    *anchor = anchor.map(|a| a.min(chars.len()));
    let mut submit = false;
    let mut copy = None;
    let delete_selection = |chars: &mut Vec<char>, caret: &mut usize, anchor: &mut Option<usize>| -> bool {
        match selection(*caret, *anchor) {
            Some((a, b)) => {
                chars.drain(a..b);
                *caret = a;
                *anchor = None;
                true
            }
            None => {
                *anchor = None;
                false
            }
        }
    };
    if allow_copy && (input.command_key('c') || input.command_key('x')) {
        // Only copy/cut an active selection (never wipe the whole field on accidental ⌘X).
        if let Some((a, b)) = selection(*caret, *anchor) {
            copy = Some(chars[a..b].iter().collect());
            if input.command_key('x') {
                chars.drain(a..b);
                *caret = a;
                *anchor = None;
            }
        }
    }
    if let Some(p) = &input.paste {
        delete_selection(&mut chars, caret, anchor);
        for c in p.chars().filter(|&c| c != '\r' && (multiline && c == '\n' || !c.is_control())) {
            chars.insert(*caret, c);
            *caret += 1;
        }
    }
    if !input.command {
        let typed: Vec<char> = input
            .text
            .chars()
            .filter(|&c| !c.is_control() && !('\u{F700}'..='\u{F8FF}').contains(&c))
            .collect();
        if !typed.is_empty() {
            delete_selection(&mut chars, caret, anchor);
            for c in typed {
                chars.insert(*caret, c);
                *caret += 1;
            }
        }
    } else if input.command_key('a') {
        *anchor = Some(0);
        *caret = chars.len();
    }
    for k in &input.keys {
        let (back, forward) = if rtl { (Key::Right, Key::Left) } else { (Key::Left, Key::Right) };
        let moving = matches!(k, Key::Left | Key::Right | Key::Home | Key::End) || (multiline && matches!(k, Key::Up | Key::Down));
        if moving {
            if input.shift {
                anchor.get_or_insert(*caret);
            } else if let Some((a, b)) = selection(*caret, *anchor) {
                // Without Shift, an arrow collapses the selection to its side.
                if (*k == back || *k == forward) && !input.command && !input.option {
                    *caret = if *k == back { a } else { b };
                    *anchor = None;
                    continue;
                }
                *anchor = None;
            } else {
                *anchor = None;
            }
        }
        match k {
            Key::Backspace => {
                if delete_selection(&mut chars, caret, anchor) || *caret == 0 {
                    continue;
                }
                if input.command {
                    let ls = line_start(&chars, *caret);
                    let to = if ls < *caret { ls } else { *caret - 1 };
                    chars.drain(to..*caret);
                    *caret = to;
                } else if input.option {
                    let i = word_prev(&chars, *caret);
                    chars.drain(i..*caret);
                    *caret = i;
                } else {
                    chars.remove(*caret - 1);
                    *caret -= 1;
                }
            }
            Key::Delete => {
                if delete_selection(&mut chars, caret, anchor) || *caret >= chars.len() {
                    continue;
                }
                if input.option {
                    let j = word_next(&chars, *caret);
                    chars.drain(*caret..j);
                } else {
                    chars.remove(*caret);
                }
            }
            k if *k == back => {
                *caret = if input.command {
                    line_start(&chars, *caret)
                } else if input.option {
                    word_prev(&chars, *caret)
                } else {
                    caret.saturating_sub(1)
                };
            }
            k if *k == forward => {
                *caret = if input.command {
                    line_end(&chars, *caret)
                } else if input.option {
                    word_next(&chars, *caret)
                } else {
                    (*caret + 1).min(chars.len())
                };
            }
            Key::Up if multiline => {
                *caret = if input.command { 0 } else { move_line(&chars, *caret, true) };
            }
            Key::Down if multiline => {
                *caret = if input.command { chars.len() } else { move_line(&chars, *caret, false) };
            }
            Key::Home => *caret = if multiline && !input.command { line_start(&chars, *caret) } else { 0 },
            Key::End => *caret = if multiline && !input.command { line_end(&chars, *caret) } else { chars.len() },
            Key::Enter => {
                if multiline {
                    if enter_submits {
                        if !input.command && input.shift {
                            delete_selection(&mut chars, caret, anchor);
                            chars.insert(*caret, '\n');
                            *caret += 1;
                        } else {
                            submit = true;
                        }
                    } else if input.command {
                        submit = true;
                    } else {
                        delete_selection(&mut chars, caret, anchor);
                        chars.insert(*caret, '\n');
                        *caret += 1;
                    }
                } else {
                    submit = true;
                }
            }
            _ => {}
        }
    }
    *value = chars.into_iter().collect();
    (submit, copy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(k: &[Key], shift: bool) -> Input {
        Input { keys: k.to_vec(), shift, ..Default::default() }
    }

    #[test]
    fn shift_arrows_select_and_typing_replaces() {
        let (mut v, mut caret, mut anchor) = ("hello world".to_string(), 11, None);
        edit(&mut v, &mut caret, &mut anchor, &keys(&[Key::Left; 5], true), false, false);
        assert_eq!(selection(caret, anchor), Some((6, 11)));
        edit(&mut v, &mut caret, &mut anchor, &Input { text: "there".into(), ..Default::default() }, false, false);
        assert_eq!(v, "hello there");
        assert_eq!((caret, anchor), (11, None));
    }

    #[test]
    fn arrows_follow_the_screen_in_right_to_left_text() {
        let (mut v, mut caret, mut anchor) = ("مرحبا".to_string(), 0, None);
        // Left moves on through Arabic text (towards its end).
        edit(&mut v, &mut caret, &mut anchor, &keys(&[Key::Left, Key::Left], false), false, true);
        assert_eq!(caret, 2);
        edit(&mut v, &mut caret, &mut anchor, &keys(&[Key::Right], false), false, true);
        assert_eq!(caret, 1);
    }

    #[test]
    fn copy_takes_the_selection_and_cut_removes_it() {
        let (mut v, mut caret, mut anchor) = ("abc def".to_string(), 3, Some(0));
        let cmd_c = Input { command: true, text: "c".into(), ..Default::default() };
        let (_, copied) = edit(&mut v, &mut caret, &mut anchor, &cmd_c, false, false);
        assert_eq!(copied.as_deref(), Some("abc"));
        let cmd_x = Input { command: true, text: "x".into(), ..Default::default() };
        edit(&mut v, &mut caret, &mut anchor, &cmd_x, false, false);
        assert_eq!(v, " def");
    }

    #[test]
    fn carets_sit_on_the_correct_side_of_mixed_text() {
        let dirs = directions(&"ab مر".chars().collect::<Vec<_>>(), false);
        assert_eq!(dirs, vec![false, false, false, true, true]);
    }
}
