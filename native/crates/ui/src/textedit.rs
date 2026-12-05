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
    let char_starts: Vec<(usize, char)> = s.char_indices().collect();
    let n = char_starts.len();
    if n == 0 {
        return vec![0.0];
    }
    let chars: Vec<char> = char_starts.iter().map(|&(_, c)| c).collect();
    let dirs = directions(&chars, base);
    let mut resolved: Vec<Option<(f32, f32)>> = vec![None; n];
    {
        let glyphs = text.line_glyphs(s, size, font, scale);
        if !glyphs.is_empty() {
            let mut sorted: Vec<(usize, f32, f32)> = glyphs.to_vec();
            sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut closed = vec![false; n];
            let mut open_ci: Option<usize> = None;
            for (b, l, r) in sorted {
                let ci = char_starts.partition_point(|&(start, _)| start <= b).saturating_sub(1).min(n - 1);
                if open_ci != Some(ci) && r > l {
                    if let Some(prev) = open_ci {
                        closed[prev] = true;
                    }
                    open_ci = Some(ci);
                }
                if !closed[ci] {
                    resolved[ci] = Some(match resolved[ci] {
                        Some((a, b2)) => (a, b2.max(r)),
                        None => (l, r),
                    });
                }
            }
        }
    }
    let mut boxes = Vec::with_capacity(n);
    let mut run = 0.0f32;
    for (i, &(at, c)) in char_starts.iter().enumerate() {
        let end = at + c.len_utf8();
        let b = resolved[i].unwrap_or_else(|| {
            let w = text.width(&s[at..end], size, font, scale);
            (run, run + w)
        });
        run = run.max(b.1);
        boxes.push(b);
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        out.push(if i < n {
            if dirs[i] { boxes[i].1 } else { boxes[i].0 }
        } else if let Some(&(a, b)) = boxes.last() {
            if dirs[i - 1] { a } else { b }
        } else {
            0.0
        });
    }
    out
}

/// Which wrapped visual line contains `caret`, placing soft-wrap boundary positions at the
/// beginning of the following visual line.
pub fn visual_line_of(lines: &[(String, usize, usize)], caret: usize) -> usize {
    if lines.is_empty() {
        return 0;
    }
    let mut found = lines.len() - 1;
    for (idx, (_, start, end)) in lines.iter().enumerate() {
        if caret >= *start && caret <= *end {
            found = idx;
            if caret < *end || idx + 1 >= lines.len() || lines[idx + 1].1 != caret {
                break;
            }
        }
    }
    found
}

/// Move `caret` up or down one wrapped visual line while preserving column offset.
pub fn move_visual_line(lines: &[(String, usize, usize)], caret: usize, up: bool) -> usize {
    if lines.is_empty() {
        return caret;
    }
    let li = visual_line_of(lines, caret);
    let col = caret.saturating_sub(lines[li].1);
    if up {
        if li == 0 {
            return 0;
        }
        let (_, ps, pe) = lines[li - 1];
        let max_pos = if lines[li].1 == pe && pe > ps { pe - 1 } else { pe };
        (ps + col).min(max_pos)
    } else {
        if li + 1 >= lines.len() {
            return lines[li].2;
        }
        let (_, ns, ne) = lines[li + 1];
        let max_pos = if li + 2 < lines.len() && lines[li + 2].1 == ne && ne > ns { ne - 1 } else { ne };
        (ns + col).min(max_pos)
    }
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
        let mut prev_cr = false;
        for c in p.chars() {
            if c == '\r' {
                if !multiline {
                    chars.insert(*caret, ' ');
                    *caret += 1;
                }
                prev_cr = true;
                continue;
            }
            if c == '\n' {
                if multiline {
                    chars.insert(*caret, '\n');
                    *caret += 1;
                } else if !prev_cr {
                    chars.insert(*caret, ' ');
                    *caret += 1;
                }
                prev_cr = false;
                continue;
            }
            prev_cr = false;
            if !c.is_control() {
                chars.insert(*caret, c);
                *caret += 1;
            }
        }
    }
    if input.command_key('a') {
        *anchor = Some(0);
        *caret = chars.len();
    } else if !input.command {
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
    }
    // Platform-native shortcuts: on macOS, Command jumps/deletes by line and Option by word;
    // on Windows and Linux, Ctrl (`input.command`) jumps/deletes by word.
    let word_mod = if cfg!(target_os = "macos") { input.option } else { input.command || input.option };
    let line_mod = cfg!(target_os = "macos") && input.command;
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
                if line_mod {
                    let ls = line_start(&chars, *caret);
                    let to = if ls < *caret { ls } else { *caret - 1 };
                    chars.drain(to..*caret);
                    *caret = to;
                } else if word_mod {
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
                if word_mod {
                    let j = word_next(&chars, *caret);
                    chars.drain(*caret..j);
                } else {
                    chars.remove(*caret);
                }
            }
            k if *k == back => {
                *caret = if line_mod {
                    line_start(&chars, *caret)
                } else if word_mod {
                    word_prev(&chars, *caret)
                } else {
                    caret.saturating_sub(1)
                };
            }
            k if *k == forward => {
                *caret = if line_mod {
                    line_end(&chars, *caret)
                } else if word_mod {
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

    #[test]
    fn shortcuts_fast_release_and_single_line_paste_sanitization() {
        // Cmd/Ctrl released before paint: shortcut arrives via `shortcuts` with `command == false`,
        // must select all without inserting 'a' into text.
        let (mut v, mut caret, mut anchor) = ("hello".to_string(), 2, None);
        let fast_cmd_a = Input { command: false, shortcuts: vec![('a', false)], ..Default::default() };
        edit(&mut v, &mut caret, &mut anchor, &fast_cmd_a, false, false);
        assert_eq!(v, "hello");
        assert_eq!(selection(caret, anchor), Some((0, 5)));

        // Single-line paste flattens embedded CR/LF into spaces.
        let paste_in = Input { paste: Some("one\r\ntwo\nthree".into()), ..Default::default() };
        edit(&mut v, &mut caret, &mut anchor, &paste_in, false, false);
        assert_eq!(v, "one two three");
    }
}
