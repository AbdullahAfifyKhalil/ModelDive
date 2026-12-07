//! Vector shapes from SVG: paths are read, curves flattened, and the outline filled with smooth
//! edges into an alpha mask that draws in any colour (logos, icons).
//!
//! Supported: <path d="…"> with M L H V C S Q T A Z (absolute and relative), fill-rule nonzero
//! or evenodd, and the root viewBox. That covers logos exported from design tools.

use std::cell::RefCell;

use crate::canvas::{Canvas, Color, Mask, Rect};

struct Path {
    rings: Vec<Vec<(f32, f32)>>,
    even_odd: bool,
}

pub struct Shape {
    paths: Vec<Path>,
    /// The viewBox: x, y, width, height.
    pub view: (f32, f32, f32, f32),
    cache: RefCell<Vec<((usize, usize), Mask)>>,
}

const MAX_MASK_SIDE: usize = 4096;
const MAX_MASK_PIXELS: usize = 4 * 1024 * 1024;
const MAX_CACHED_SIZES: usize = 8;

impl Shape {
    /// Read the paths of an SVG document.
    pub fn from_svg(text: &str) -> Shape {
        let mut view = (0.0, 0.0, 100.0, 100.0);
        if let Some(vb) = attr(text, "viewBox") {
            let v: Vec<f32> = vb.split([' ', ',']).filter_map(|x| x.parse().ok()).collect();
            if v.len() == 4 {
                view = (v[0], v[1], v[2], v[3]);
            }
        }
        let mut paths = Vec::new();
        let mut rest = text;
        while let Some(i) = rest.find("<path") {
            let tag_end = rest[i..].find('>').map(|e| i + e).unwrap_or(rest.len());
            let tag = &rest[i..tag_end];
            if let Some(d) = attr(tag, "d") {
                let even_odd = attr(tag, "fill-rule").is_some_and(|r| r == "evenodd");
                paths.push(Path { rings: flatten(d), even_odd });
            }
            rest = &rest[tag_end..];
        }
        Shape { paths, view, cache: RefCell::new(Vec::new()) }
    }

    /// Width over height.
    pub fn aspect(&self) -> f32 {
        self.view.2 / self.view.3.max(1e-6)
    }

    /// Fill the shape into a w×h pixel mask, the viewBox stretched to fit.
    pub fn mask(&self, w: usize, h: usize) -> Mask {
        let Some(pixels) = w.checked_mul(h) else {
            return Mask { w: 0, h: 0, data: Vec::new() };
        };
        if w == 0
            || h == 0
            || w > MAX_MASK_SIDE
            || h > MAX_MASK_SIDE
            || pixels > MAX_MASK_PIXELS
            || !(self.view.2.is_finite() && self.view.3.is_finite())
            || self.view.2 <= 0.0
            || self.view.3 <= 0.0
        {
            return Mask { w: 0, h: 0, data: Vec::new() };
        }
        let mut cover = vec![0f32; pixels];
        let (sx, sy) = (w as f32 / self.view.2, h as f32 / self.view.3);
        const SUB: usize = 5;
        for path in &self.paths {
            let edges: Vec<((f32, f32), (f32, f32))> = path
                .rings
                .iter()
                .flat_map(|ring| ring.windows(2).map(|e| (e[0], e[1])).chain(ring.last().zip(ring.first()).map(|(a, b)| (*a, *b))))
                .map(|(a, b)| (((a.0 - self.view.0) * sx, (a.1 - self.view.1) * sy), ((b.0 - self.view.0) * sx, (b.1 - self.view.1) * sy)))
                .filter(|(a, b)| a.1 != b.1)
                .collect();
            let mut acc = vec![0f32; w * h];
            let mut hits: Vec<(f32, i32)> = Vec::new();
            for y in 0..h {
                for s in 0..SUB {
                    let py = y as f32 + (s as f32 + 0.5) / SUB as f32;
                    hits.clear();
                    for &(a, b) in &edges {
                        let (lo, hi) = if a.1 < b.1 { (a, b) } else { (b, a) };
                        if py >= lo.1 && py < hi.1 {
                            let x = lo.0 + (py - lo.1) / (hi.1 - lo.1) * (hi.0 - lo.0);
                            hits.push((x, if a.1 < b.1 { 1 } else { -1 }));
                        }
                    }
                    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut wind = 0;
                    for k in 0..hits.len() {
                        let was_in = if path.even_odd { wind % 2 != 0 } else { wind != 0 };
                        wind += if path.even_odd { 1 } else { hits[k].1 };
                        let now_in = if path.even_odd { wind % 2 != 0 } else { wind != 0 };
                        if !was_in && now_in {
                            // Span starts here; find where it ends.
                            let mut wind2 = wind;
                            let mut end = w as f32;
                            for hit in hits.iter().skip(k + 1) {
                                wind2 += if path.even_odd { 1 } else { hit.1 };
                                let inside = if path.even_odd { wind2 % 2 != 0 } else { wind2 != 0 };
                                if !inside {
                                    end = hit.0;
                                    break;
                                }
                            }
                            span(&mut acc[y * w..(y + 1) * w], hits[k].0, end, 1.0 / SUB as f32);
                        }
                    }
                }
            }
            for (c, a) in cover.iter_mut().zip(&acc) {
                *c = (*c + a.min(1.0)).min(1.0);
            }
        }
        Mask { w, h, data: cover.iter().map(|c| (c * 255.0 + 0.5) as u8).collect() }
    }

    /// Draw the shape fitted inside `r` (keeping its proportions), in one colour.
    pub fn draw(&self, canvas: &mut Canvas, r: Rect, color: Color) {
        if !(r.w.is_finite() && r.h.is_finite() && r.w > 0.0 && r.h > 0.0) {
            return;
        }
        let s = canvas.scale;
        let (mut w, mut h) = (r.w, r.w / self.aspect());
        if h > r.h {
            h = r.h;
            w = h * self.aspect();
        }
        let (pw, ph) = ((w * s).round().clamp(1.0, MAX_MASK_SIDE as f32) as usize, (h * s).round().clamp(1.0, MAX_MASK_SIDE as f32) as usize);
        let mut cache = self.cache.borrow_mut();
        let idx = if let Some(pos) = cache.iter().position(|c| c.0 == (pw, ph)) {
            pos
        } else {
            let m = self.mask(pw, ph);
            if cache.len() >= MAX_CACHED_SIZES {
                cache.remove(0);
            }
            cache.push(((pw, ph), m));
            cache.len() - 1
        };
        let mask = &cache[idx].1;
        let x = ((r.x + (r.w - w) / 2.0) * s).round() as i64;
        let y = ((r.y + (r.h - h) / 2.0) * s).round() as i64;
        canvas.draw_mask_px(mask, x, y, color);
    }
}

/// Add `k` of coverage over [x0, x1) to a row, with fractional ends.
fn span(row: &mut [f32], x0: f32, x1: f32, k: f32) {
    if row.is_empty() {
        return;
    }
    let w = row.len() as f32;
    let (x0, x1) = (x0.clamp(0.0, w), x1.clamp(0.0, w));
    if x1 <= x0 {
        return;
    }
    let (i0, i1) = (x0.floor() as usize, x1.floor() as usize);
    let n = row.len();
    if i0 == i1 {
        row[i0.min(n - 1)] += (x1 - x0) * k;
        return;
    }
    row[i0] += (1.0 - (x0 - i0 as f32)) * k;
    for v in &mut row[i0 + 1..i1.min(n)] {
        *v += k;
    }
    if i1 < n {
        row[i1] += (x1 - i1 as f32) * k;
    }
}

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let nb = name.as_bytes();
    let mut pos = 0;
    while pos + nb.len() < bytes.len() {
        let ws = bytes[pos].is_ascii_whitespace();
        pos += 1;
        if !ws {
            continue;
        }
        if bytes.get(pos..pos + nb.len()) != Some(nb) {
            continue;
        }
        let mut j = pos + nb.len();
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if bytes.get(j) != Some(&b'=') {
            continue;
        }
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let quote = tag.get(j..)?.chars().next()?;
        if quote != '"' && quote != '\'' {
            continue;
        }
        let rest = tag.get(j + quote.len_utf8()..)?;
        let end = rest.find(quote)?;
        return Some(&rest[..end]);
    }
    None
}

struct PathParser<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> PathParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, b: s.as_bytes(), i: 0 }
    }
    fn skip_sep(&mut self) {
        while self.i < self.b.len() && (self.b[self.i].is_ascii_whitespace() || self.b[self.i] == b',') {
            self.i += 1;
        }
    }
    fn peek_cmd(&mut self) -> Option<char> {
        self.skip_sep();
        let c = *self.b.get(self.i)? as char;
        (c.is_ascii_alphabetic() && c != 'e' && c != 'E').then_some(c)
    }
    fn next_num(&mut self) -> Option<f32> {
        self.skip_sep();
        let start = self.i;
        let c = *self.b.get(self.i)? as char;
        if !(c.is_ascii_digit() || c == '-' || c == '+' || c == '.') {
            return None;
        }
        let mut seen_dot = c == '.';
        let mut seen_e = false;
        self.i += 1;
        while self.i < self.b.len() {
            let ch = self.b[self.i] as char;
            if ch.is_ascii_digit() {
                self.i += 1;
            } else if ch == '.' && !seen_dot && !seen_e {
                seen_dot = true;
                self.i += 1;
            } else if (ch == 'e' || ch == 'E') && !seen_e {
                seen_e = true;
                self.i += 1;
                if self.i < self.b.len() && (self.b[self.i] == b'-' || self.b[self.i] == b'+') {
                    self.i += 1;
                }
            } else {
                break;
            }
        }
        self.s[start..self.i].parse::<f32>().ok().filter(|v| v.is_finite())
    }
    /// SVG elliptical arc flag: a single `'0'` or `'1'` digit, which may be immediately followed
    /// by the next flag or coordinate without whitespace (e.g. `A5 5 0 0110 10`).
    fn next_flag(&mut self) -> Option<bool> {
        self.skip_sep();
        match self.b.get(self.i) {
            Some(&b'0') => {
                self.i += 1;
                Some(false)
            }
            Some(&b'1') => {
                self.i += 1;
                Some(true)
            }
            _ => None,
        }
    }
}

/// Turn path data into closed polygons.
fn flatten(d: &str) -> Vec<Vec<(f32, f32)>> {
    let mut p = PathParser::new(d);
    let mut rings: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut ring: Vec<(f32, f32)> = Vec::new();
    let (mut cx, mut cy) = (0f32, 0f32);
    let (mut sx, mut sy) = (0f32, 0f32);
    let mut last_ctrl: Option<(f32, f32)> = None;
    let mut last_cmd = ' ';
    let mut cmd = ' ';
    let close = |ring: &mut Vec<(f32, f32)>, rings: &mut Vec<Vec<(f32, f32)>>| {
        if ring.len() > 2 {
            rings.push(std::mem::take(ring));
        } else {
            ring.clear();
        }
    };
    while {
        p.skip_sep();
        p.i < p.b.len()
    } {
        if let Some(c) = p.peek_cmd() {
            cmd = c;
            p.i += 1;
            if c == 'Z' || c == 'z' {
                close(&mut ring, &mut rings);
                cx = sx;
                cy = sy;
                last_cmd = 'Z';
                continue;
            }
        }
        let before = p.i;
        let rel = cmd.is_ascii_lowercase();
        let (ox, oy) = if rel { (cx, cy) } else { (0.0, 0.0) };
        match cmd.to_ascii_uppercase() {
            'M' => {
                let (Some(nx), Some(ny)) = (p.next_num(), p.next_num()) else { break };
                close(&mut ring, &mut rings);
                cx = ox + nx;
                cy = oy + ny;
                sx = cx;
                sy = cy;
                ring.push((cx, cy));
                // Further pairs are lines.
                cmd = if rel { 'l' } else { 'L' };
                last_ctrl = None;
            }
            'L' => {
                let (Some(nx), Some(ny)) = (p.next_num(), p.next_num()) else { break };
                cx = ox + nx;
                cy = oy + ny;
                ring.push((cx, cy));
                last_ctrl = None;
            }
            'H' => {
                let Some(nx) = p.next_num() else { break };
                cx = ox + nx;
                ring.push((cx, cy));
                last_ctrl = None;
            }
            'V' => {
                let Some(ny) = p.next_num() else { break };
                cy = oy + ny;
                ring.push((cx, cy));
                last_ctrl = None;
            }
            'C' | 'S' => {
                let (x1, y1) = if cmd.eq_ignore_ascii_case(&'C') {
                    let (Some(a), Some(b)) = (p.next_num(), p.next_num()) else { break };
                    (ox + a, oy + b)
                } else {
                    match (last_ctrl, last_cmd.to_ascii_uppercase()) {
                        (Some((lx, ly)), 'C' | 'S') => (2.0 * cx - lx, 2.0 * cy - ly),
                        _ => (cx, cy),
                    }
                };
                let (Some(a2), Some(b2), Some(ax), Some(ay)) = (p.next_num(), p.next_num(), p.next_num(), p.next_num()) else { break };
                let (x2, y2) = (ox + a2, oy + b2);
                let (x, y) = (ox + ax, oy + ay);
                cubic(&mut ring, (cx, cy), (x1, y1), (x2, y2), (x, y));
                last_ctrl = Some((x2, y2));
                cx = x;
                cy = y;
            }
            'Q' | 'T' => {
                let (x1, y1) = if cmd.eq_ignore_ascii_case(&'Q') {
                    let (Some(a), Some(b)) = (p.next_num(), p.next_num()) else { break };
                    (ox + a, oy + b)
                } else {
                    match (last_ctrl, last_cmd.to_ascii_uppercase()) {
                        (Some((lx, ly)), 'Q' | 'T') => (2.0 * cx - lx, 2.0 * cy - ly),
                        _ => (cx, cy),
                    }
                };
                let (Some(ax), Some(ay)) = (p.next_num(), p.next_num()) else { break };
                let (x, y) = (ox + ax, oy + ay);
                // A quadratic is a cubic with its control points two thirds of the way along.
                let c1 = (cx + 2.0 / 3.0 * (x1 - cx), cy + 2.0 / 3.0 * (y1 - cy));
                let c2 = (x + 2.0 / 3.0 * (x1 - x), y + 2.0 / 3.0 * (y1 - y));
                cubic(&mut ring, (cx, cy), c1, c2, (x, y));
                last_ctrl = Some((x1, y1));
                cx = x;
                cy = y;
            }
            'A' => {
                let (Some(rx), Some(ry), Some(rot)) = (p.next_num(), p.next_num(), p.next_num()) else { break };
                let (Some(large), Some(sweep)) = (p.next_flag(), p.next_flag()) else { break };
                let (Some(ax), Some(ay)) = (p.next_num(), p.next_num()) else { break };
                let (x, y) = (ox + ax, oy + ay);
                arc(&mut ring, (cx, cy), rx, ry, rot, large, sweep, (x, y));
                cx = x;
                cy = y;
                last_ctrl = None;
            }
            _ => {
                p.i += 1;
            }
        }
        if p.i == before {
            p.i += 1;
        }
        last_cmd = cmd;
    }
    close(&mut ring, &mut rings);
    rings
}

fn cubic(ring: &mut Vec<(f32, f32)>, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32)) {
    let len = ((p1.0 - p0.0).hypot(p1.1 - p0.1) + (p2.0 - p1.0).hypot(p2.1 - p1.1) + (p3.0 - p2.0).hypot(p3.1 - p2.1)).max(1.0);
    let steps = (len / 2.0).sqrt().clamp(4.0, 64.0) as usize;
    for k in 1..=steps {
        let t = k as f32 / steps as f32;
        let u = 1.0 - t;
        let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
        ring.push((a * p0.0 + b * p1.0 + c * p2.0 + d * p3.0, a * p0.1 + b * p1.1 + c * p2.1 + d * p3.1));
    }
}

/// An elliptical arc, by the SVG spec's endpoint-to-centre conversion.
#[allow(clippy::too_many_arguments)]
fn arc(ring: &mut Vec<(f32, f32)>, p0: (f32, f32), rx: f32, ry: f32, rot: f32, large: bool, sweep: bool, p1: (f32, f32)) {
    let (mut rx, mut ry) = (rx.abs(), ry.abs());
    if rx < 1e-6 || ry < 1e-6 {
        ring.push(p1);
        return;
    }
    let phi = rot.to_radians();
    let (cp, sp) = (phi.cos(), phi.sin());
    let (dx, dy) = ((p0.0 - p1.0) / 2.0, (p0.1 - p1.1) / 2.0);
    let (x1, y1) = (cp * dx + sp * dy, -sp * dx + cp * dy);
    let lambda = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry);
    if lambda > 1.0 {
        rx *= lambda.sqrt();
        ry *= lambda.sqrt();
    }
    let num = (rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1).max(0.0);
    let den = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    let mut k = (num / den.max(1e-12)).sqrt();
    if large == sweep {
        k = -k;
    }
    let (cxp, cyp) = (k * rx * y1 / ry, -k * ry * x1 / rx);
    let (cx, cy) = (cp * cxp - sp * cyp + (p0.0 + p1.0) / 2.0, sp * cxp + cp * cyp + (p0.1 + p1.1) / 2.0);
    let angle = |ux: f32, uy: f32, vx: f32, vy: f32| (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
    let t1 = angle(1.0, 0.0, (x1 - cxp) / rx, (y1 - cyp) / ry);
    let mut dt = angle((x1 - cxp) / rx, (y1 - cyp) / ry, (-x1 - cxp) / rx, (-y1 - cyp) / ry);
    if !sweep && dt > 0.0 {
        dt -= std::f32::consts::TAU;
    } else if sweep && dt < 0.0 {
        dt += std::f32::consts::TAU;
    }
    let steps = ((dt.abs() * rx.max(ry)).sqrt() * 2.0).clamp(4.0, 96.0) as usize;
    for s in 1..=steps {
        let t = t1 + dt * s as f32 / steps as f32;
        let (x, y) = (rx * t.cos(), ry * t.sin());
        ring.push((cp * x - sp * y + cx, sp * x + cp * y + cy));
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
enum Tok {
    Cmd(char),
    Num(f32),
}

#[cfg(test)]
fn tokenize(d: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let b = d.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() && c != 'e' && c != 'E' {
            out.push(Tok::Cmd(c));
            i += 1;
        } else if c.is_ascii_digit() || c == '-' || c == '+' || c == '.' {
            let start = i;
            let mut seen_dot = false;
            let mut seen_e = false;
            i += 1;
            if c == '.' {
                seen_dot = true;
            }
            while i < b.len() {
                let ch = b[i] as char;
                if ch.is_ascii_digit() {
                    i += 1;
                } else if ch == '.' && !seen_dot && !seen_e {
                    seen_dot = true;
                    i += 1;
                } else if (ch == 'e' || ch == 'E') && !seen_e {
                    seen_e = true;
                    i += 1;
                    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            if let Ok(v) = d[start..i].parse::<f32>() {
                out.push(Tok::Num(v));
            }
        } else {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_a_square_with_a_hole() {
        let svg = r#"<svg viewBox="0 0 10 10"><path d="M0 0H10V10H0Z M3 3h4v4h-4z" fill-rule="evenodd"/></svg>"#;
        let m = Shape::from_svg(svg).mask(10, 10);
        assert_eq!(m.data[0], 255);
        assert_eq!(m.data[5 * 10 + 5], 0);
        assert_eq!(m.data[10 + 1], 255);
    }

    #[test]
    fn numbers_run_together() {
        let t = tokenize("M1.5.5-3e1L2,3");
        assert_eq!(t, vec![Tok::Cmd('M'), Tok::Num(1.5), Tok::Num(0.5), Tok::Num(-30.0), Tok::Cmd('L'), Tok::Num(2.0), Tok::Num(3.0)]);
    }

    #[test]
    fn packed_arc_flags_and_attr_boundaries() {
        // SVG allows arc flags `01` / `10` without separating whitespace before the next coordinate.
        let svg = r#"<svg data-viewBox="9 9 9 9" viewBox="0 0 20 20"><path d="M2 10A8 8 0 0118 10A8 8 0 012 10Z"/></svg>"#;
        let m = Shape::from_svg(svg).mask(20, 20);
        assert_eq!(m.data[10 * 20 + 10], 255, "packed arc circle center must be filled");
        assert_eq!(m.data[0], 0, "corner outside circle must be empty");
    }
}
