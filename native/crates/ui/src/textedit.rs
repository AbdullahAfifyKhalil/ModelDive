//! Editing one line or a block of text: the caret and the selection, kept in logical (typed)
//! order and drawn where the glyphs really are, so right-to-left and mixed text place them
//! correctly. Arrow keys move the way the text reads on screen.

use crate::text::{is_cluster_continuation, Text};
use crate::ui::{Input, Key};
use crate::Font;

fn is_regional_indicator(c: char) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&(c as u32))
}

/// Invisible BiDi override/isolate/BOM controls stripped from pasted & typed text to prevent
/// Trojan-Source spoofing and invisible caret traps.
fn is_stripped_bidi_control(c: char) -> bool {
    matches!(c as u32, 0x202A..=0x202E | 0x2066..=0x2069 | 0xFEFF)
}

/// Previous grapheme-cluster boundary before `from` (respects combining marks, variation
/// selectors, skin-tone modifiers, ZWJ emoji sequences, and regional-indicator flag pairs).
pub fn prev_cluster(chars: &[char], from: usize) -> usize {
    let mut i = from.min(chars.len());
    if i == 0 {
        return 0;
    }
    i -= 1;
    // Walk back over combining marks / variation selectors / skin-tone modifiers / ZWJ chains.
    loop {
        while i > 0 && is_cluster_continuation(chars[i]) {
            i -= 1;
        }
        // If preceded by ZWJ, include the base before the ZWJ and keep walking.
        if i >= 2 && chars[i - 1] == '\u{200D}' {
            i -= 2;
            continue;
        }
        break;
    }
    // Pair regional indicators from the start of the contiguous RI run.
    if is_regional_indicator(chars[i]) {
        let mut run_start = i;
        while run_start > 0 && is_regional_indicator(chars[run_start - 1]) {
            run_start -= 1;
        }
        if (i - run_start) % 2 == 1 {
            i -= 1;
        }
    }
    i
}

/// Next grapheme-cluster boundary after `from`.
pub fn next_cluster(chars: &[char], from: usize) -> usize {
    let n = chars.len();
    let mut i = from.min(n);
    if i >= n {
        return n;
    }
    let start = i;
    i += 1;
    // Regional indicator pair (e.g. country flag).
    if is_regional_indicator(chars[start]) && i < n && is_regional_indicator(chars[i]) {
        let mut run_start = start;
        while run_start > 0 && is_regional_indicator(chars[run_start - 1]) {
            run_start -= 1;
        }
        if (start - run_start).is_multiple_of(2) {
            i += 1;
        }
    }
    while i < n && is_cluster_continuation(chars[i]) {
        if chars[i] == '\u{200D}' && i + 1 < n {
            // Consume ZWJ and the joined following base character.
            i += 2;
            continue;
        }
        i += 1;
    }
    i.min(n)
}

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
///
/// Combining marks share their base character's box, and multi-character ligatures (e.g. `لا`,
/// `fi`) linearly interpolate caret positions across their constituent base characters so the
/// caret never teleports across the line.
pub fn caret_xs(text: &mut Text, s: &str, size: f32, font: Font, scale: f32, base: bool) -> Vec<f32> {
    let char_starts: Vec<(usize, char)> = s.char_indices().collect();
    let n = char_starts.len();
    if n == 0 {
        return vec![0.0];
    }
    let chars: Vec<char> = char_starts.iter().map(|&(_, c)| c).collect();
    let dirs = directions(&chars, base);
    let mut resolved: Vec<Option<(f32, f32)>> = vec![None; n];
    let mut had_glyphs = false;
    {
        let glyphs = text.line_glyphs(s, size, font, scale);
        if !glyphs.is_empty() {
            had_glyphs = true;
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

    let mut boxes: Vec<(f32, f32)> = vec![(0.0, 0.0); n];
    if !had_glyphs {
        // Text engine did not report glyph positions: measure cumulative prefixes.
        let mut prev_w = 0.0f32;
        for (i, &(at, c)) in char_starts.iter().enumerate() {
            let end = at + c.len_utf8();
            let w = text.width(&s[..end], size, font, scale);
            boxes[i] = (prev_w, w.max(prev_w));
            prev_w = w.max(prev_w);
        }
    } else {
        // Fill resolved boxes, interpolating multi-base ligatures and attaching combining marks
        // to their base character without introducing bogus widths.
        let mut i = 0;
        let mut last_box = (0.0f32, 0.0f32);
        while i < n {
            if let Some(b) = resolved[i] {
                // Collect any immediately following unresolved characters in the same direction
                // (combining marks + ligature tail characters).
                let mut end = i + 1;
                while end < n && resolved[end].is_none() && dirs[end] == dirs[i] {
                    end += 1;
                }
                // Count non-continuation base chars inside i..end (e.g. 2 for Lam+Alef or f+i).
                let base_indices: Vec<usize> = (i..end)
                    .filter(|&k| k == i || (!is_cluster_continuation(chars[k]) && chars[k.saturating_sub(1)] != '\u{200D}'))
                    .collect();
                let parts = base_indices.len().max(1);
                let span = b.1 - b.0;
                for (seg_idx, &bi) in base_indices.iter().enumerate() {
                    let next_bi = base_indices.get(seg_idx + 1).copied().unwrap_or(end);
                    let f0 = seg_idx as f32 / parts as f32;
                    let f1 = (seg_idx + 1) as f32 / parts as f32;
                    let seg_box = if dirs[i] {
                        // RTL ligature: logical first char sits on the right half, second on the left.
                        (b.1 - span * f1, b.1 - span * f0)
                    } else {
                        (b.0 + span * f0, b.0 + span * f1)
                    };
                    for slot in &mut boxes[bi..next_bi] {
                        *slot = seg_box;
                    }
                    last_box = seg_box;
                }
                i = end;
            } else {
                // Leading unresolved char (e.g. stripped bidi control or leading mark): reuse
                // neighbor's edge rather than adding a fresh measurement.
                let next_box = resolved[i + 1..].iter().flatten().next().copied();
                let b = if let Some((nl, nr)) = next_box {
                    if dirs[i] { (nr, nr) } else { (nl, nl) }
                } else {
                    last_box
                };
                boxes[i] = b;
                last_box = b;
                i += 1;
            }
        }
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

/// Move `caret` one grapheme cluster visually left (`move_right == false`) or right
/// (`move_right == true`) using the line's visual caret coordinates `xs` (length `chars.len() + 1`).
pub fn step_visual(xs: &[f32], chars: &[char], caret: usize, move_right: bool) -> usize {
    let n = chars.len();
    if n == 0 || xs.len() != n + 1 {
        return caret.min(n);
    }
    // Collect valid grapheme-cluster boundary indices `0..=n`.
    let mut stops = Vec::with_capacity(n + 1);
    let mut pos = 0usize;
    stops.push(0);
    while pos < n {
        let next = next_cluster(chars, pos);
        if next <= pos {
            break;
        }
        stops.push(next);
        pos = next;
    }
    let cur = caret.min(n);
    let cur_x = xs[cur];
    const EPS: f32 = 0.25;
    let mut best: Option<(usize, f32)> = None;
    for &idx in &stops {
        if idx == cur {
            continue;
        }
        let dx = xs[idx] - cur_x;
        let ok = if move_right { dx > EPS } else { dx < -EPS };
        if ok {
            let dist = dx.abs();
            if best.is_none_or(|(_, bd)| dist < bd - 0.01) {
                best = Some((idx, dist));
            }
        }
    }
    best.map_or(cur, |(idx, _)| idx)
}

/// Move `caret` up or down one wrapped visual line while preserving horizontal pixel coordinate
/// `desired_x`, returning `(new_caret, new_desired_x)`.
#[allow(clippy::too_many_arguments)]
pub fn move_visual_line_x(
    text: &mut Text,
    lines: &[(String, usize, usize)],
    caret: usize,
    desired_x: Option<f32>,
    up: bool,
    size: f32,
    font: Font,
    scale: f32,
    base: bool,
) -> (usize, f32) {
    if lines.is_empty() {
        return (caret, desired_x.unwrap_or(0.0));
    }
    let li = visual_line_of(lines, caret);
    let cur_x = desired_x.unwrap_or_else(|| {
        let xs = caret_xs(text, &lines[li].0, size, font, scale, base);
        let col = caret.saturating_sub(lines[li].1).min(xs.len().saturating_sub(1));
        xs[col]
    });
    let target_li = if up {
        if li == 0 {
            return (0, cur_x);
        }
        li - 1
    } else {
        if li + 1 >= lines.len() {
            return (lines[li].2, cur_x);
        }
        li + 1
    };
    let (ref tline, ts, te) = lines[target_li];
    let xs = caret_xs(text, tline, size, font, scale, base);
    let max_col = if target_li + 1 < lines.len() && lines[target_li + 1].1 == te && te > ts {
        (te - ts).saturating_sub(1)
    } else {
        te - ts
    };
    let col = index_at(&xs[..=max_col.min(xs.len().saturating_sub(1))], cur_x);
    (ts + col, cur_x)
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
    edit_with_visual(value, caret, anchor, input, multiline, enter_submits, rtl, allow_copy, None)
}

/// Like `edit_mode`, also accepting optional visual caret coordinates `visual_xs` (for single-line
/// mixed-BiDi fields) so Left/Right arrows always move visually across direction boundaries.
#[allow(clippy::too_many_arguments)]
pub fn edit_with_visual(
    value: &mut String,
    caret: &mut usize,
    anchor: &mut Option<usize>,
    input: &Input,
    multiline: bool,
    enter_submits: bool,
    rtl: bool,
    allow_copy: bool,
    visual_xs: Option<&[f32]>,
) -> (bool, Option<String>) {
    let mut chars: Vec<char> = value.chars().collect();
    *caret = (*caret).min(chars.len());
    *anchor = anchor.map(|a| a.min(chars.len()));
    let mut submit = false;
    let mut copy = None;
    let mut mutated = false;
    let delete_selection = |chars: &mut Vec<char>, caret: &mut usize, anchor: &mut Option<usize>, mutated: &mut bool| -> bool {
        match selection(*caret, *anchor) {
            Some((a, b)) => {
                chars.drain(a..b);
                *caret = a;
                *anchor = None;
                *mutated = true;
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
                mutated = true;
            }
        }
    }
    if let Some(p) = &input.paste {
        delete_selection(&mut chars, caret, anchor, &mut mutated);
        let mut inserted: Vec<char> = Vec::with_capacity(p.len());
        let mut prev_cr = false;
        for c in p.chars() {
            if c == '\r' {
                inserted.push(if multiline { '\n' } else { ' ' });
                prev_cr = true;
                continue;
            }
            if c == '\n' {
                if !prev_cr {
                    inserted.push(if multiline { '\n' } else { ' ' });
                }
                prev_cr = false;
                continue;
            }
            prev_cr = false;
            if !c.is_control() && !is_stripped_bidi_control(c) {
                inserted.push(c);
            }
        }
        if !inserted.is_empty() {
            let n = inserted.len();
            chars.splice(*caret..*caret, inserted);
            *caret += n;
            mutated = true;
        }
    }
    if input.command_key('a') {
        *anchor = Some(0);
        *caret = chars.len();
    } else if !input.command {
        let typed: Vec<char> = input
            .text
            .chars()
            .filter(|&c| !c.is_control() && !is_stripped_bidi_control(c) && !('\u{F700}'..='\u{F8FF}').contains(&c))
            .collect();
        if !typed.is_empty() {
            delete_selection(&mut chars, caret, anchor, &mut mutated);
            let n = typed.len();
            chars.splice(*caret..*caret, typed);
            *caret += n;
            mutated = true;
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
                if delete_selection(&mut chars, caret, anchor, &mut mutated) || *caret == 0 {
                    continue;
                }
                if line_mod {
                    let ls = line_start(&chars, *caret);
                    let to = if ls < *caret { ls } else { prev_cluster(&chars, *caret) };
                    chars.drain(to..*caret);
                    *caret = to;
                } else if word_mod {
                    let i = word_prev(&chars, *caret);
                    chars.drain(i..*caret);
                    *caret = i;
                } else {
                    let i = prev_cluster(&chars, *caret);
                    chars.drain(i..*caret);
                    *caret = i;
                }
                mutated = true;
            }
            Key::Delete => {
                if delete_selection(&mut chars, caret, anchor, &mut mutated) || *caret >= chars.len() {
                    continue;
                }
                if word_mod {
                    let j = word_next(&chars, *caret);
                    chars.drain(*caret..j);
                } else {
                    let j = next_cluster(&chars, *caret);
                    chars.drain(*caret..j);
                }
                mutated = true;
            }
            k if *k == back => {
                *caret = if line_mod {
                    line_start(&chars, *caret)
                } else if word_mod {
                    word_prev(&chars, *caret)
                } else if let Some(xs) = visual_xs.filter(|_| !mutated) {
                    step_visual(xs, &chars, *caret, *k == Key::Right)
                } else {
                    prev_cluster(&chars, *caret)
                };
            }
            k if *k == forward => {
                *caret = if line_mod {
                    line_end(&chars, *caret)
                } else if word_mod {
                    word_next(&chars, *caret)
                } else if let Some(xs) = visual_xs.filter(|_| !mutated) {
                    step_visual(xs, &chars, *caret, *k == Key::Right)
                } else {
                    next_cluster(&chars, *caret)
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
                            delete_selection(&mut chars, caret, anchor, &mut mutated);
                            chars.insert(*caret, '\n');
                            *caret += 1;
                            mutated = true;
                        } else {
                            submit = true;
                        }
                    } else if input.command {
                        submit = true;
                    } else {
                        delete_selection(&mut chars, caret, anchor, &mut mutated);
                        chars.insert(*caret, '\n');
                        *caret += 1;
                        mutated = true;
                    }
                } else {
                    submit = true;
                }
            }
            _ => {}
        }
    }
    if mutated {
        *value = chars.into_iter().collect();
    }
    (submit, copy)
}

/// What the keys do in a code editor on top of plain editing. `before` and `was` are the text
/// and the caret before the frame; `value` has the ordinary edit already.
pub fn code_keys(input: &Input, before: &str, was: usize, value: &mut String, caret: &mut usize, anchor: &mut Option<usize>) {
    let c: Vec<char> = value.chars().collect();
    let line_at = |c: &[char], at: usize| c[..at.min(c.len())].iter().rposition(|x| *x == '\n').map_or(0, |i| i + 1);
    let put = |value: &mut String, c: Vec<char>| *value = c.into_iter().collect();
    if input.key(Key::Enter) && value.len() > before.len().saturating_sub(selection(was, *anchor).map_or(0, |s| s.1 - s.0)) && *caret > 0 && c.get(*caret - 1) == Some(&'\n') {
        // As far in as the line before, and one step more after a colon.
        let from = line_at(&c, *caret - 1);
        let above = &c[from..*caret - 1];
        let mut n = above.iter().take_while(|x| **x == ' ').count();
        if above.iter().rev().find(|x| !x.is_whitespace()) == Some(&':') {
            n += 4;
        }
        let mut c = c;
        c.splice(*caret..*caret, std::iter::repeat_n(' ', n));
        *caret += n;
        put(value, c);
    } else if input.key(Key::Tab) && !input.shift {
        let mut c = c;
        match selection(*caret, *anchor).filter(|(a, b)| c[*a..(*b).min(c.len())].contains(&'\n')) {
            Some((a, b)) => {
                // Every line of the choice moves one step in.
                let mut at = line_at(&c, a);
                let first = at;
                let mut b = b;
                while at < b {
                    c.splice(at..at, [' '; 4]);
                    b += 4;
                    at = c[at..].iter().position(|x| *x == '\n').map_or(c.len(), |i| at + i + 1);
                }
                *anchor = Some(first);
                *caret = b;
            }
            None => {
                let n = 4 - (*caret - line_at(&c, *caret)) % 4;
                c.splice(*caret..*caret, std::iter::repeat_n(' ', n));
                *caret += n;
                *anchor = None;
            }
        }
        put(value, c);
    } else if input.key(Key::Backspace) && *caret + 1 == was && before.chars().nth(*caret) == Some(' ') {
        // Inside the indentation a step goes at once.
        let from = line_at(&c, *caret);
        if c[from..*caret].iter().all(|x| *x == ' ') {
            let gone = (*caret - from) % 4;
            let mut c = c;
            c.drain(*caret - gone..*caret);
            *caret -= gone;
            put(value, c);
        }
    }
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

    #[test]
    fn grapheme_clusters_bidi_strip_and_cr_normalization() {
        // ZWJ family emoji moves/deletes as one cluster instead of splitting codepoints.
        let fam = "a👨\u{200D}👩\u{200D}👧b";
        let chars: Vec<char> = fam.chars().collect();
        assert_eq!(next_cluster(&chars, 1), 6);
        assert_eq!(prev_cluster(&chars, 6), 1);

        let (mut v, mut caret, mut anchor) = (fam.to_string(), 6, None);
        edit(&mut v, &mut caret, &mut anchor, &keys(&[Key::Backspace], false), false, false);
        assert_eq!(v, "ab");
        assert_eq!(caret, 1);

        // Paste strips BiDi overrides/isolates/BOM and normalizes bare `\r` to `\n` in multiline.
        let (mut m, mut mc, mut ma) = (String::new(), 0, None);
        let p = Input { paste: Some("\u{FEFF}a\u{202E}b\u{2066}c\rd\r\ne".into()), ..Default::default() };
        edit(&mut m, &mut mc, &mut ma, &p, true, false);
        assert_eq!(m, "abc\nd\ne");
    }

    #[test]
    fn caret_xs_interpolates_ligatures_and_combining_marks_monotonically() {
        let mut t = Text::new();
        // Arabic Lam-Alef ligature ("لا"): caret 0 (right) > caret 1 (middle) > caret 2 (left).
        let xs = caret_xs(&mut t, "لا", 16.0, Font::Regular, 2.0, true);
        assert_eq!(xs.len(), 3);
        assert!(xs[0] >= xs[1] && xs[1] >= xs[2] && xs[0] > xs[2], "unexpected RTL ligature xs: {xs:?}");

        // Combining acute accent ("e\u{0301}x"): combining mark must not teleport caret past `x`.
        let xs2 = caret_xs(&mut t, "e\u{0301}x", 16.0, Font::Regular, 2.0, false);
        assert_eq!(xs2.len(), 4);
        assert!(xs2[1] <= xs2[2] + 0.5 && xs2[2] < xs2[3], "unexpected combining mark xs: {xs2:?}");
    }

    #[test]
    fn code_keeps_its_indentation() {
        let press = |k: Key, text: &str, at: usize, sel: Option<usize>| {
            let input = Input { keys: vec![k], ..Input::default() };
            let (mut v, mut caret, mut anchor) = (text.to_string(), at, sel);
            edit_mode(&mut v, &mut caret, &mut anchor, &input, true, false, false, true);
            code_keys(&input, text, at, &mut v, &mut caret, &mut anchor);
            (v, caret)
        };
        assert_eq!(press(Key::Enter, "if x:", 5, None), ("if x:\n    ".into(), 10));
        assert_eq!(press(Key::Enter, "    a", 5, None), ("    a\n    ".into(), 10));
        assert_eq!(press(Key::Enter, "ab", 1, None), ("a\nb".into(), 2));
        assert_eq!(press(Key::Tab, "ab", 2, None), ("ab  ".into(), 4));
        assert_eq!(press(Key::Tab, "a\nb\nc", 3, Some(0)), ("    a\n    b\nc".into(), 11));
        assert_eq!(press(Key::Backspace, "        a", 8, None), ("    a".into(), 4));
        assert_eq!(press(Key::Backspace, "a  ", 3, None), ("a ".into(), 2));
    }
}
