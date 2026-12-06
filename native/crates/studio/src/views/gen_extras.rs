//! Generate's extra controls: LoRA adapters (files, strength, what they changed), inpainting
//! (a mask picture or the picture's transparency, previewed over the picture), the image to
//! image strength, the cross-attention options and recording the picture as it forms.

use modeldive_engine::sd_pipe::Pipeline;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, panel, INK, MUTED, ORANGE, TEAL};
use crate::lang::{mark, tr, trf};

/// Where the inpainting mask comes from.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum MaskFrom {
    #[default]
    None,
    /// A picture: white (or transparent) is repainted.
    File(String),
    /// The starting picture's own transparency.
    Alpha,
}

/// What a file dialog is open for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pick {
    Lora,
    Mask,
    Taesd,
}

pub struct Extras {
    /// LoRA files and their strengths, as the next run uses them.
    pub loras: Vec<(String, f32)>,
    pub mask: MaskFrom,
    pub picking: Option<Pick>,
    /// A TAESD file the user chose for previews (one beside the model is found by itself).
    pub taesd: Option<String>,
    /// Cross-attention: one head (None = every head averaged), the unconditional pass, each
    /// stage at its own resolution.
    pub head: Option<usize>,
    pub uncond: bool,
    pub native: bool,
    /// The mask preview: (key, width, height, picture with the mask over it).
    preview: Option<(String, usize, usize, Vec<u32>)>,
    pub record_request: bool,
    #[cfg(target_os = "macos")]
    pub recorder: Option<modeldive_ui::mac::video::Recorder>,
    pub last_recording: Option<String>,
}

impl Default for Extras {
    fn default() -> Extras {
        Extras {
            loras: std::env::var("MODELDIVE_GEN_LORA").ok().filter(|v| !v.is_empty()).map(|v| v.split('\n').map(|f| (f.to_string(), 1.0)).collect()).unwrap_or_default(),
            mask: match std::env::var("MODELDIVE_GEN_MASK").as_deref() {
                Ok("alpha") => MaskFrom::Alpha,
                Ok(f) if !f.is_empty() => MaskFrom::File(f.to_string()),
                _ => MaskFrom::None,
            },
            picking: None,
            taesd: std::env::var("MODELDIVE_GEN_TAESD").ok(),
            head: None,
            uncond: false,
            native: true,
            preview: None,
            record_request: false,
            #[cfg(target_os = "macos")]
            recorder: None,
            last_recording: None,
        }
    }
}

impl Extras {
    pub fn recording(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.recorder.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn chosen(&mut self, path: &str) {
        match self.picking.take() {
            Some(Pick::Lora) => {
                if !self.loras.iter().any(|(f, _)| f == path) {
                    self.loras.push((path.to_string(), 1.0));
                }
            }
            Some(Pick::Mask) => self.mask = MaskFrom::File(path.to_string()),
            Some(Pick::Taesd) => self.taesd = Some(path.to_string()),
            None => {}
        }
    }

    /// The fourth control row: LoRA, mask, strength, record. `loaded` = the adapters the open
    /// pipeline has; `strength` is image to image's (and inpainting's) strength.
    pub fn row(&mut self, ui: &mut Ui, r: Rect, loaded: Option<&[(String, f32)]>, strength: &mut f32, has_pic: bool) {
        let w = r.w / 6.0;
        let cell = |k: f32| Rect::new(r.x + k * w, r.y, w - 8.0, 24.0);
        let lab = |ui: &mut Ui, r: Rect, s: String| ui.label(Rect::new(r.x, r.y - 1.0, r.w, 10.0), &s, 9.0, Font::Mono, c(MUTED));
        let reload = loaded.is_some_and(|l| l != self.loras.as_slice());
        lab(ui, cell(0.0), if reload { tr("LoRA · reloads on Generate") } else { trf("LoRA · {} file(s)", &[&self.loras.len()]) });
        if ui.button(cell(0.0).pad(0.0, 10.0, 0.0, -2.0), &tr("Add LoRA…"), ButtonKind::Normal) {
            self.picking = Some(Pick::Lora);
            modeldive_ui::request_open(false);
        }
        let mut s = self.loras.first().map_or(1.0, |l| l.1);
        lab(ui, cell(1.0), trf("LoRA strength {}", &[&format!("{s:.2}")]));
        if ui.slider(id("gen-lora-strength"), cell(1.0).pad(0.0, 10.0, 0.0, 0.0), &mut s, 0.0, 2.0) {
            for l in &mut self.loras {
                l.1 = (s * 20.0).round() / 20.0;
            }
        }
        lab(ui, cell(2.0), tr("inpainting mask"));
        let mask_label = match &self.mask {
            MaskFrom::None => tr("none · choose…"),
            MaskFrom::File(f) => std::path::Path::new(f).file_name().map_or_else(|| f.clone(), |n| n.to_string_lossy().to_string()),
            MaskFrom::Alpha => tr("the picture's transparency"),
        };
        if ui.button_enabled(cell(2.0).pad(0.0, 10.0, 0.0, -2.0), &mask_label, ButtonKind::Normal, has_pic) {
            if self.mask == MaskFrom::None {
                self.picking = Some(Pick::Mask);
                modeldive_ui::request_open(false);
            } else {
                self.mask = MaskFrom::None;
            }
        }
        let mut alpha = self.mask == MaskFrom::Alpha;
        if ui.checkbox(cell(3.0).pad(0.0, 10.0, 0.0, -2.0), &tr("use transparency"), &mut alpha) {
            self.mask = if alpha { MaskFrom::Alpha } else { MaskFrom::None };
        }
        lab(ui, cell(4.0), trf("strength {}", &[&format!("{:.0}%", *strength * 100.0)]));
        ui.slider(id("gen-strength"), cell(4.0).pad(0.0, 10.0, 0.0, 0.0), strength, 0.05, 1.0);
        lab(ui, cell(5.0), tr("video of the picture forming"));
        let rec = if self.recording() { tr("Stop recording") } else { tr("Record") };
        if ui.button(cell(5.0).pad(0.0, 10.0, 0.0, -2.0), &rec, if self.recording() { ButtonKind::Primary } else { ButtonKind::Normal }) {
            self.record_request = true;
        }
    }

    /// The cross-attention options (above the maps). They apply to the next run.
    pub fn attention_options(&mut self, ui: &mut Ui, r: Rect, heads: usize) {
        let w = (r.w / 3.0).min(240.0);
        let b = |k: f32| Rect::new(r.x + k * (w + 6.0), r.y, w, 22.0);
        let head = match self.head {
            None => tr("heads: all, averaged"),
            Some(h) => trf("head {} of {}", &[&(h + 1), &heads]),
        };
        if ui.button(b(0.0), &head, ButtonKind::Normal) {
            self.head = match self.head {
                None => Some(0),
                Some(h) if h + 1 < heads => Some(h + 1),
                _ => None,
            };
        }
        let pass = tr(if self.uncond { mark("pass: unconditional (negative prompt)") } else { mark("pass: conditional (prompt)") });
        if ui.button(b(1.0), &pass, ButtonKind::Normal) {
            self.uncond = !self.uncond;
        }
        let res = tr(if self.native { mark("stages at their own resolution") } else { mark("stages on one grid") });
        if ui.button(b(2.0), &res, ButtonKind::Normal) {
            self.native = !self.native;
        }
    }

    /// The adapters and mask tab.
    pub fn draw_tab(&mut self, ui: &mut Ui, r: Rect, pipe: &Pipeline, loaded: &[(String, f32)], picture: &str, size: usize) {
        let (left, right) = r.take_left(r.w * 0.5);
        let a = panel(ui, left.pad(0.0, 0.0, 6.0, 0.0), &tr("LoRA · ADAPTERS MERGED INTO THE WEIGHTS"));
        let mut y = a.y;
        let line = |ui: &mut Ui, y: &mut f32, s: &str, col: u32| {
            ui.label(Rect::new(a.x, *y, a.w, 13.0), s, 9.5, Font::Mono, c(col));
            *y += 14.0;
        };
        if self.loras.is_empty() {
            line(ui, &mut y, &tr("No LoRA: press Add LoRA… to merge a .safetensors adapter"), MUTED);
        }
        let mut remove = None;
        for (k, (f, s)) in self.loras.iter_mut().enumerate() {
            let name = std::path::Path::new(f).file_name().map_or_else(|| f.clone(), |n| n.to_string_lossy().to_string());
            let row = Rect::new(a.x, y, a.w, 20.0);
            let (x_btn, rest) = row.take_right(24.0);
            let (sl, label) = rest.take_right(rest.w * 0.4);
            ui.label(label, &format!("{name} · {s:.2}"), 10.0, Font::Mono, c(INK));
            ui.slider(id("gen-lora").wrapping_add(k as u64), sl.pad(4.0, 4.0, 4.0, 4.0), s, 0.0, 2.0);
            if ui.button(x_btn, "×", ButtonKind::Normal) {
                remove = Some(k);
            }
            y += 22.0;
        }
        if let Some(k) = remove {
            self.loras.remove(k);
        }
        let reload = loaded != self.loras.as_slice();
        if reload {
            line(ui, &mut y, &tr("↻ changed: the pipeline reloads with these adapters on Generate"), ORANGE);
        }
        y += 4.0;
        let lora = &pipe.lora;
        line(ui, &mut y, &trf("{} modules changed · {} keys not matched", &[&lora.modules.len(), &lora.unmatched.len()]), INK);
        let room = ((a.bottom() - y) / 13.0).max(0.0) as usize;
        let shown_unmatched = lora.unmatched.len().min(room / 3);
        for m in lora.modules.iter().take(room.saturating_sub(shown_unmatched + 2)) {
            line(ui, &mut y, &format!("  {m}"), TEAL);
        }
        if !lora.unmatched.is_empty() {
            line(ui, &mut y, &tr("not matched (ignored):"), MUTED);
            for k in lora.unmatched.iter().take(shown_unmatched) {
                line(ui, &mut y, &format!("  {k}"), ORANGE);
            }
        }
        let b = panel(ui, right.pad(6.0, 0.0, 0.0, 0.0), &tr("INPAINTING · the mask over the picture (orange is repainted)"));
        let key = format!("{picture}|{:?}|{size}", self.mask);
        if self.preview.as_ref().is_none_or(|p| p.0 != key) {
            self.preview = mask_preview(picture, &self.mask, size.clamp(64, 512)).map(|(w, h, px)| (key, w, h, px));
        }
        match &self.preview {
            Some((_, w, h, px)) => ui.canvas.draw_image(px, *w, *h, super::generate::fit(b.pad(0.0, 0.0, 0.0, 16.0), *w, *h), false),
            None => ui.label_center(b, &tr(if picture.is_empty() { mark("open a picture first (it is the starting picture)") } else { mark("no mask: choose a mask picture or use the picture's transparency") }), 11.0, Font::Mono, c(MUTED)),
        }
        if self.preview.is_some() {
            ui.label(Rect::new(b.x, b.bottom() - 13.0, b.w, 12.0), &tr("white or transparent in the mask = repainted; the rest is kept"), 9.0, Font::Mono, c(MUTED));
        }
    }
}

/// The picture at `size` with the mask's repainted area tinted orange.
fn mask_preview(picture: &str, mask: &MaskFrom, size: usize) -> Option<(usize, usize, Vec<u32>)> {
    if picture.is_empty() || *mask == MaskFrom::None {
        return None;
    }
    let img = modeldive_engine::image::open(std::path::Path::new(picture)).ok()?;
    let img = img.resize_with(size, size, modeldive_engine::image::Filter::Bilinear);
    let m = match mask {
        MaskFrom::File(f) => modeldive_engine::sd_mask::load(std::path::Path::new(f), false, size, size).ok()?,
        MaskFrom::Alpha => modeldive_engine::sd_mask::load(std::path::Path::new(picture), true, size, size).ok()?,
        MaskFrom::None => return None,
    };
    let px = img
        .rgb
        .chunks_exact(3)
        .zip(&m)
        .map(|(p, &k)| {
            let (r, g, b) = (p[0], p[1], p[2]);
            let (r, g, b) = if k >= 0.5 { (r * 0.45 + 0.55 * 255.0, g * 0.45 + 0.55 * 140.0, b * 0.45 + 0.55 * 40.0) } else { (r, g, b) };
            0xFF00_0000 | (r.clamp(0.0, 255.0) as u32) << 16 | (g.clamp(0.0, 255.0) as u32) << 8 | b.clamp(0.0, 255.0) as u32
        })
        .collect();
    Some((size, size, px))
}
