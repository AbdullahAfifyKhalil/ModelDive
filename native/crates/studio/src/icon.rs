//! The app icon, shaded pixel by pixel from smooth distance fields so every edge is clean at
//! every size.
//!
//! Calm and flat: three soft layers stacked in perspective, and a white navigation arrow
//! heading down into them.

use modeldive_ui::canvas::{pixel, Canvas, Color};

#[derive(Clone, Copy)]
struct Rgb(f32, f32, f32);

fn hex(v: u32) -> Rgb {
    Rgb(((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0)
}

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    Rgb(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact distance to a rhombus with half-diagonals (bx, by), rounded by `r`.
fn rhombus(x: f32, y: f32, bx: f32, by: f32, r: f32) -> f32 {
    let (bx, by) = (bx - r * 1.9, by - r * 0.9);
    let (px, py) = (x.abs(), y.abs());
    let h = (((bx - 2.0 * px) * bx - (by - 2.0 * py) * by) / (bx * bx + by * by)).clamp(-1.0, 1.0);
    let (dx, dy) = (px - 0.5 * bx * (1.0 - h), py - 0.5 * by * (1.0 + h));
    let d = (dx * dx + dy * dy).sqrt();
    d * (px * by + py * bx - bx * by).signum() - r
}

/// Exact distance to a polygon, rounded by `r`.
fn polygon(x: f32, y: f32, pts: &[(f32, f32)], r: f32) -> f32 {
    let mut d = f32::MAX;
    let mut inside = false;
    let n = pts.len();
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let (wx, wy) = (x - a.0, y - a.1);
        let t = ((wx * ex + wy * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
        let (qx, qy) = (wx - ex * t, wy - ey * t);
        d = d.min(qx * qx + qy * qy);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * ex {
            inside = !inside;
        }
    }
    d.sqrt() * if inside { -1.0 } else { 1.0 } - r
}

/// The colour at a point; (0,0) is the centre, the body spans −0.5..0.5, `px` is one pixel.
fn shade(x: f32, y: f32, px: f32) -> (Rgb, f32) {
    let r = ((x.abs() * 2.0).powf(5.0) + (y.abs() * 2.0).powf(5.0)).powf(0.2);
    let cover = 1.0 - smooth(1.0 - px * 2.0, 1.0 + px * 2.0, r);
    if cover <= 0.0 {
        return (Rgb(0.0, 0.0, 0.0), 0.0);
    }
    let edge = |d: f32| 1.0 - smooth(-px, px, d);
    // Background: one quiet gradient, lighter toward the top left.
    let mut c = mix(hex(0x1b2440), hex(0x0a0d18), smooth(-0.6, 0.6, y * 0.9 + x * 0.35));

    // Three layers, back (bottom) to front (top). Each is a flat plate with a soft shadow.
    let layers = [(0.205, hex(0x6f5bef), hex(0x5a45d6)), (0.085, hex(0x3f8cf5), hex(0x2f6fe0)), (-0.035, hex(0x39d9c6), hex(0x21bfb0))];
    let (bw, bh, round) = (0.315, 0.128, 0.022);
    for &(cy, light, dark) in &layers {
        let shadow = rhombus(x, y - cy - 0.050, bw, bh, round);
        c = mix(c, hex(0x04060c), (1.0 - smooth(-0.045, 0.060, shadow)) * 0.55);
        let d = rhombus(x, y - cy, bw, bh, round);
        // Lit from the top left: a gentle slope of light across the plate.
        let face = mix(light, dark, smooth(-0.25, 0.25, x * 0.55 + (y - cy) * 1.6));
        c = mix(c, face, edge(d));
    }

    // The navigator: a rounded navigation arrow pointing down, resting above the top layer.
    let (ax, ay) = (0.0, -0.185);
    let arrow = [(ax, ay + 0.150), (ax + 0.092, ay - 0.105), (ax, ay - 0.052), (ax - 0.092, ay - 0.105)];
    let shadow = polygon(x, y - 0.030, &arrow, 0.016);
    c = mix(c, hex(0x04060c), (1.0 - smooth(-0.030, 0.050, shadow)) * 0.45);
    let d = polygon(x, y, &arrow, 0.016);
    // Two soft facets, as a folded paper arrow has.
    let white = if x < 0.0 { Rgb(1.0, 1.0, 1.0) } else { hex(0xdfe6f5) };
    let white = mix(Rgb(1.0, 1.0, 1.0), white, smooth(-px * 1.5, px * 1.5, x.abs() - 0.0005).max(if x < 0.0 { 0.0 } else { 1.0 }));
    c = mix(c, white, edge(d));

    // A whisper of light on the upper rim of the body.
    c = mix(c, Rgb(1.0, 1.0, 1.0), smooth(0.975, 0.995, r) * smooth(0.1, -0.5, y) * 0.10);
    (c, cover)
}

/// Draw the icon at `size`×`size` pixels (transparent outside the rounded square), 4×4 MSAA.
pub fn render(size: usize) -> Canvas {
    render_samples(size, 4)
}

/// Fast 2×2 MSAA variant for on-screen UI chrome & launch intro (4× faster than `render`).
pub fn render_fast(size: usize) -> Canvas {
    render_samples(size, 2)
}

/// The five separately shaded parts of the ModelDive app icon (`size`×`size` premultiplied BGRA),
/// rendered with the exact same SDF geometry, shading, rim highlight, and drop shadows as `shade`
/// (2×2 MSAA). Composited in order (`body`, `layers[0]`, `layers[1]`, `layers[2]`, `arrow`),
/// they reproduce the app icon 1:1 while allowing each piece to assemble cleanly in the intro.
pub struct IconParts {
    pub size: usize,
    pub body: Vec<u32>,
    pub layers: [Vec<u32>; 3],
    pub arrow: Vec<u32>,
}

#[inline]
fn premul_pixel(r: f32, g: f32, b: f32, a: f32) -> u32 {
    if a <= 0.0 {
        return 0;
    }
    let a = a.clamp(0.0, 1.0);
    let q = |v: f32| (v.clamp(0.0, a) * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    ((a * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 24 | q(r) << 16 | q(g) << 8 | q(b)
}

/// Render the 5 real visual parts of the ModelDive app icon at `size`×`size` pixels (2×2 MSAA).
pub fn render_parts(size: usize) -> IconParts {
    let len = size.saturating_mul(size);
    let mut body_px = vec![0u32; len];
    let mut layers_px = [vec![0u32; len], vec![0u32; len], vec![0u32; len]];
    let mut arrow_px = vec![0u32; len];
    if size == 0 {
        return IconParts { size, body: body_px, layers: layers_px, arrow: arrow_px };
    }
    const N: usize = 2;
    let inv = 1.0 / (N * N) as f32;
    let body = size as f32 * 0.8047;
    let origin = (size as f32 - body) / 2.0;
    let px = 0.75 / body;
    let shadow_rgb = hex(0x04060c);
    let layer_defs = [
        (0.205f32, hex(0x6f5bef), hex(0x5a45d6)),
        (0.085, hex(0x3f8cf5), hex(0x2f6fe0)),
        (-0.035, hex(0x39d9c6), hex(0x21bfb0)),
    ];
    let (bw, bh, round) = (0.315f32, 0.128f32, 0.022f32);
    let (ax, ay) = (0.0f32, -0.185f32);
    let arrow_pts = [
        (ax, ay + 0.150),
        (ax + 0.092, ay - 0.105),
        (ax, ay - 0.052),
        (ax - 0.092, ay - 0.105),
    ];

    let lo = ((origin - 0.02 * body).floor().max(0.0) as usize).min(size);
    let hi = ((origin + 1.02 * body).ceil().max(0.0) as usize).min(size);
    for py in lo..hi {
        for pxx in lo..hi {
            let mut b_acc = [0.0f32; 4];
            let mut l_acc = [[0.0f32; 4]; 3];
            let mut a_acc = [0.0f32; 4];
            for sy in 0..N {
                let y = (py as f32 + (sy as f32 + 0.5) / N as f32 - origin) / body - 0.5;
                if y.abs() > 0.52 {
                    continue;
                }
                for sx in 0..N {
                    let x = (pxx as f32 + (sx as f32 + 0.5) / N as f32 - origin) / body - 0.5;
                    if x.abs() > 0.52 {
                        continue;
                    }
                    let r = ((x.abs() * 2.0).powf(5.0) + (y.abs() * 2.0).powf(5.0)).powf(0.2);
                    let cover = 1.0 - smooth(1.0 - px * 2.0, 1.0 + px * 2.0, r);
                    if cover <= 0.0 {
                        continue;
                    }
                    let edge = |d: f32| 1.0 - smooth(-px, px, d);

                    // 1. Dark navy gradient squircle + subtle top-left rim highlight.
                    let mut bg = mix(hex(0x1b2440), hex(0x0a0d18), smooth(-0.6, 0.6, y * 0.9 + x * 0.35));
                    bg = mix(bg, Rgb(1.0, 1.0, 1.0), smooth(0.975, 0.995, r) * smooth(0.1, -0.5, y) * 0.10);
                    b_acc[0] += bg.0 * cover;
                    b_acc[1] += bg.1 * cover;
                    b_acc[2] += bg.2 * cover;
                    b_acc[3] += cover;

                    // 2. Three isometric plates + soft drop shadows (clipped inside the squircle).
                    for (i, &(cy, light, dark)) in layer_defs.iter().enumerate() {
                        let shadow = rhombus(x, y - cy - 0.050, bw, bh, round);
                        let sh_a = (1.0 - smooth(-0.045, 0.060, shadow)) * 0.55;
                        let d = rhombus(x, y - cy, bw, bh, round);
                        let f_a = edge(d);
                        if sh_a <= 0.0 && f_a <= 0.0 {
                            continue;
                        }
                        let face = mix(light, dark, smooth(-0.25, 0.25, x * 0.55 + (y - cy) * 1.6));
                        let inv_f = 1.0 - f_a;
                        l_acc[i][0] += (face.0 * f_a + shadow_rgb.0 * sh_a * inv_f) * cover;
                        l_acc[i][1] += (face.1 * f_a + shadow_rgb.1 * sh_a * inv_f) * cover;
                        l_acc[i][2] += (face.2 * f_a + shadow_rgb.2 * sh_a * inv_f) * cover;
                        l_acc[i][3] += (f_a + sh_a * inv_f) * cover;
                    }

                    // 3. Folded two-facet white Dive Arrow + soft drop shadow.
                    let ash = polygon(x, y - 0.030, &arrow_pts, 0.016);
                    let sh_a = (1.0 - smooth(-0.030, 0.050, ash)) * 0.45;
                    let ad = polygon(x, y, &arrow_pts, 0.016);
                    let f_a = edge(ad);
                    if sh_a > 0.0 || f_a > 0.0 {
                        let white = if x < 0.0 { Rgb(1.0, 1.0, 1.0) } else { hex(0xdfe6f5) };
                        let white = mix(
                            Rgb(1.0, 1.0, 1.0),
                            white,
                            smooth(-px * 1.5, px * 1.5, x.abs() - 0.0005).max(if x < 0.0 { 0.0 } else { 1.0 }),
                        );
                        let inv_f = 1.0 - f_a;
                        a_acc[0] += (white.0 * f_a + shadow_rgb.0 * sh_a * inv_f) * cover;
                        a_acc[1] += (white.1 * f_a + shadow_rgb.1 * sh_a * inv_f) * cover;
                        a_acc[2] += (white.2 * f_a + shadow_rgb.2 * sh_a * inv_f) * cover;
                        a_acc[3] += (f_a + sh_a * inv_f) * cover;
                    }
                }
            }
            let idx = py * size + pxx;
            if b_acc[3] > 0.0 {
                body_px[idx] = premul_pixel(b_acc[0] * inv, b_acc[1] * inv, b_acc[2] * inv, b_acc[3] * inv);
            }
            for i in 0..3 {
                if l_acc[i][3] > 0.0 {
                    layers_px[i][idx] = premul_pixel(l_acc[i][0] * inv, l_acc[i][1] * inv, l_acc[i][2] * inv, l_acc[i][3] * inv);
                }
            }
            if a_acc[3] > 0.0 {
                arrow_px[idx] = premul_pixel(a_acc[0] * inv, a_acc[1] * inv, a_acc[2] * inv, a_acc[3] * inv);
            }
        }
    }
    IconParts { size, body: body_px, layers: layers_px, arrow: arrow_px }
}

fn render_samples(size: usize, n: usize) -> Canvas {
    let mut canvas = Canvas::new(size, size, 1.0);
    // Apple's grid: the body fills about 80% of the canvas.
    let body = size as f32 * 0.8047;
    let origin = (size as f32 - body) / 2.0;
    let px = 0.75 / body;
    for py in 0..size {
        for pxx in 0..size {
            let (mut r, mut g, mut b, mut a) = (0f32, 0f32, 0f32, 0f32);
            for sy in 0..n {
                for sx in 0..n {
                    let x = (pxx as f32 + (sx as f32 + 0.5) / n as f32 - origin) / body - 0.5;
                    let y = (py as f32 + (sy as f32 + 0.5) / n as f32 - origin) / body - 0.5;
                    if x.abs() > 0.52 || y.abs() > 0.52 {
                        continue;
                    }
                    let (c, k) = shade(x, y, px);
                    r += c.0 * k;
                    g += c.1 * k;
                    b += c.2 * k;
                    a += k;
                }
            }
            if a > 0.0 {
                canvas.px[py * size + pxx] = pixel(Color { r: (r / a).min(1.0), g: (g / a).min(1.0), b: (b / a).min(1.0), a: a / (n * n) as f32 });
            }
        }
    }
    canvas
}

/// The icon as PNG bytes.
pub fn png(size: usize) -> Vec<u8> {
    let c = render(size);
    modeldive_ui::png::encode(&c.px, c.w, c.h)
}

/// Multi-resolution Windows `.ico` file (32, 64, 256 px PNG entries; supported by Windows Vista+).
pub fn ico() -> Vec<u8> {
    let sizes: [usize; 3] = [32, 64, 256];
    let imgs: Vec<(usize, Vec<u8>)> = sizes.into_iter().map(|s| (s, png(s))).collect();
    let count = imgs.len() as u16;
    let header_len = 6 + imgs.len() * 16;
    let total_len: usize = header_len + imgs.iter().map(|(_, b)| b.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    // ICONDIR: reserved(0), type(1 = ICO), count
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    let mut offset = header_len as u32;
    for (s, bytes) in &imgs {
        let dim = if *s >= 256 { 0u8 } else { *s as u8 };
        out.push(dim); // width (0 = 256)
        out.push(dim); // height (0 = 256)
        out.push(0); // color palette
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // color planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += bytes.len() as u32;
    }
    for (_, bytes) in &imgs {
        out.extend_from_slice(bytes);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::canvas::Rect;

    #[test]
    fn render_parts_produces_five_non_empty_layers_matching_icon() {
        let size = 128;
        let parts = render_parts(size);
        assert_eq!(parts.size, size);
        let expected = size * size;
        assert_eq!(parts.body.len(), expected);
        assert_eq!(parts.arrow.len(), expected);
        for l in &parts.layers {
            assert_eq!(l.len(), expected);
        }
        let lit = |buf: &[u32]| buf.iter().filter(|&&p| (p >> 24) > 20).count();
        assert!(lit(&parts.body) > 4_000, "body should fill the squircle");
        for (i, l) in parts.layers.iter().enumerate() {
            assert!(lit(l) > 400, "layer {i} should have visible pixels");
        }
        assert!(lit(&parts.arrow) > 150, "arrow should have visible pixels");
        // Compositing all 5 parts on a blank canvas matches `render_fast(size)` closely.
        let mut comp = Canvas::new(size, size, 1.0);
        let r = Rect::new(0.0, 0.0, size as f32, size as f32);
        comp.draw_image(&parts.body, size, size, r, false);
        for l in &parts.layers {
            comp.draw_image(l, size, size, r, false);
        }
        comp.draw_image(&parts.arrow, size, size, r, false);
        let direct = render_fast(size);
        let mut max_diff = 0i32;
        let mut big_diffs = 0usize;
        for (&a, &b) in comp.px.iter().zip(direct.px.iter()) {
            for shift in [0, 8, 16, 24] {
                let d = (((a >> shift) & 0xFF) as i32 - ((b >> shift) & 0xFF) as i32).abs();
                max_diff = max_diff.max(d);
                if d > 12 {
                    big_diffs += 1;
                }
            }
        }
        // Only antialiasing edge pixels between overlapping plates can differ slightly due to
        // separate-layer premultiply vs per-subsample compositing.
        assert!(big_diffs < expected / 50, "too many differing channels vs render_fast: {big_diffs} (max diff {max_diff})");
    }
}
