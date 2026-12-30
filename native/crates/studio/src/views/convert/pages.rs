//! The six tabs of Convert as pages: the choices over the picture, the picture, and the form in a
//! band of two halves under it. The pictures themselves are in `stage`.

use super::stage::{self, least, parts, pills, pills_width, step_card, step_card_width, Snap};
use super::*;
use crate::components::stagecraft;
use crate::views::depth_parts::tall;

/// A preset as a card: its name, bits for each number, what it is good for, whether it is the
/// one chosen, and where it stands in its format's list.
type Preset = (&'static str, f32, &'static str, bool, usize);

/// How many different values a type leaves, and whether they crowd around zero.
fn levels_of(target: &str, bpw: f32) -> (Option<usize>, bool) {
    let low = target.to_lowercase();
    if bpw >= 15.0 {
        return (None, false);
    }
    if low.starts_with("tq") {
        return (Some(3), false);
    }
    let crowded = ["fp8", "nf4", "fp4", "mxfp"].iter().any(|k| low.contains(k));
    (Some(1usize << (bpw.floor() as u32).clamp(1, 8)), crowded)
}

/// The rung of the precision ladder a type stands on.
fn rung(ty: &str) -> usize {
    match ty {
        "F16" | "BF16" | "F32" => 4,
        t if t.contains('8') => 3,
        t if t.contains('6') => 2,
        t if t.contains('5') => 1,
        _ => 0,
    }
}

impl Convert {
    /// The four presets most people choose from, for a format.
    fn preset_cards(&self) -> Vec<Preset> {
        match self.format {
            0 => vec![
                ("GGUF Q8_0", 8.5, mark("Near-lossless · largest"), self.preset == 0, 0),
                ("GGUF Q6_K", 6.6, mark("High fidelity · great for coding"), self.preset == 1, 1),
                ("GGUF Q4_K_M", 4.8, mark("Best everyday balance (recommended)"), self.preset == 4, 4),
                ("GGUF Q3_K_M", 3.9, mark("Compact · fits tighter RAM"), self.preset == 6, 6),
            ],
            1 => vec![
                ("MLX 8-bit", 8.0, mark("Near-lossless Apple Silicon"), self.mlx_mode == 0 && self.mlx_bits == 5, 5),
                ("MLX 4-bit", 4.0, mark("Fast & balanced (recommended)"), self.mlx_mode == 0 && self.mlx_bits == 2, 2),
                ("MLX 3-bit", 3.0, mark("Compact for 8–16 GB Macs"), self.mlx_mode == 0 && self.mlx_bits == 1, 1),
                ("MLX 2-bit", 2.0, mark("Smallest footprint · lower fidelity"), self.mlx_mode == 0 && self.mlx_bits == 0, 0),
            ],
            _ => vec![
                ("HF FP8", 8.0, mark("Fast NVIDIA Hopper/Ada · high fidelity"), self.hq_method == 3, 3),
                ("AWQ 4-bit", 4.5, mark("Activation-aware · vLLM / TGI"), self.hq_method == 1, 1),
                ("GPTQ 4-bit", 4.5, mark("Calibrated 4-bit · broad support"), self.hq_method == 0, 0),
                ("NF4 4-bit", 4.5, mark("Zero-calibration bitsandbytes"), self.hq_method == 4, 4),
            ],
        }
    }

    pub(super) fn draw_quantise(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let formats: Vec<String> = FORMATS.iter().map(|f| f.to_string()).collect();
        let cards: Vec<(Preset, f32)> = self.preset_cards().into_iter().map(|c| { let w = step_card_width(ui, &tr(c.0)); (c, w) }).collect();
        let cards_w = cards.iter().map(|c| c.1).sum::<f32>() + 6.0 * (cards.len() - 1) as f32;
        let formats_w = pills_width(ui, &formats);
        let one = formats_w + 14.0 + cards_w <= r.w;
        let top = if one { 40.0 } else { 84.0 };
        let half = if r.w < 700.0 { r.w } else { (r.w - 12.0) / 2.0 };
        let problem = self.plan_problem().map_or(0.0, |e| ui.paragraph_height(half - 24.0 - 44.0, &e, 12.0, Font::Medium) + 2.0);
        let band = if self.advanced { 262.0 } else if self.format == 2 { 196.0 } else { 172.0 } + if self.advanced { 0.0 } else { problem };
        let need = least(r.w, top, band);
        tall(ui, id("convert-quantise"), r, need, |ui, a| {
            let p = parts(ui, a, top, band);
            self.quantise_choices(ui, p.cards, &formats, formats_w, &cards, cards_w, one);
            self.quantise_stage(ui, ctx, p.stage);
            self.quantise_form(ui, ctx, p.first);
            ui.card(p.second);
            ui.scroll(id("convert-options"), p.second.inset(12.0), |ui, inner| self.quantise_options(ui, ctx, inner));
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn quantise_choices(&mut self, ui: &mut Ui, r: Rect, formats: &[String], formats_w: f32, cards: &[(Preset, f32)], cards_w: f32, one: bool) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(0, t.dark);
        modeldive_ui::audit::bind("format");
        let row = ui.at(r, 0.0, if one { formats_w } else { r.w }, r.y, 40.0);
        if let Some(k) = pills(ui, "convert-formats", row, formats, self.format) {
            self.format = k;
            self.reset_output();
            self.plan = None;
            return;
        }
        let strip = if one { ui.at(r, r.w - cards_w, cards_w, r.y, 40.0) } else { Rect::new(r.x, r.y + 44.0, r.w, 40.0) };
        let mut picked = None;
        crate::components::hstrip(ui, id("conv-quick-recipes"), strip, cards_w, t.page, |ui, sr, sx| {
            let mut x = -sx;
            for ((name, bits, about, on, k), w) in cards {
                if step_card(ui, ui.at(sr, x, *w, sr.y + 1.0, 38.0), &tr(name), *bits, *on, accent, &tr(about)) {
                    picked = Some(*k);
                }
                x += w + 6.0;
            }
        });
        if let Some(k) = picked {
            match self.format {
                0 => self.preset = k,
                1 => {
                    self.mlx_mode = 0;
                    self.mlx_bits = k;
                    self.mlx_group = 1;
                    self.mlx_mixed = 0;
                }
                _ => self.hq_method = k,
            }
            self.reset_output();
            self.plan = None;
        }
    }

    /// The size of the input file, read again only when another one is chosen.
    fn input_bytes(&mut self) -> f64 {
        if self.input_size.0 != self.input {
            self.input_size = (self.input.clone(), crate::util::model_bytes(Path::new(&self.input)) as f64);
        }
        self.input_size.1
    }

    fn quantise_stage(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(0, t.dark);
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        stagecraft::ground(ui, area);
        let (rows, out_bytes): (Vec<Json>, f64) = match self.plan.as_mut().and_then(|j| j.ok()) {
            Some(p) => (p.get("tensors").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default(), f(p, "out_bytes")),
            None => (Vec::new(), 0.0),
        };
        // The plan, tensor by tensor, is one press away once it is worked out.
        let list = tr("What each tensor becomes");
        let lw = if rows.is_empty() { 0.0 } else { stagecraft::pill_width(ui, &list) };
        if lw > 0.0 {
            let b = ui.at(area, area.w - lw - 10.0, lw, area.y + 8.0, 28.0);
            if !self.show_plan {
                ui.canvas.fill_round_rect(b, 14.0, t.wash);
            }
            if stagecraft::pill(ui, b, &list, self.show_plan) {
                self.show_plan = !self.show_plan;
            }
        }
        let chips_area = ui.at(area, 0.0, area.w - lw - 10.0, area.y, area.h);
        if self.show_plan && !rows.is_empty() {
            // How many tensors take each type, then the whole list.
            let mut counts: Vec<(String, usize, f64)> = Vec::new();
            for row in &rows {
                let ty = s(row, "to").to_string();
                match counts.iter_mut().find(|c| c.0 == ty) {
                    Some(c) => {
                        c.1 += 1;
                        c.2 += f(row, "bytes");
                    }
                    None => counts.push((ty, 1, f(row, "bytes"))),
                }
            }
            let chips: Vec<(String, Option<Color>, String)> = counts.iter().map(|(ty, n, b)| (format!("{ty} × {n} · {}", bytes(*b)), None, String::new())).collect();
            stagecraft::chips(ui, chips_area, 12.0, &chips);
            use crate::components::table::{Column, Value};
            let cols = [Column::new(mark("Tensor"), 0.36).mono(), Column::new(mark("From"), 0.09), Column::new(mark("To"), 0.1), Column::new(mark("Why"), 0.3), Column::new(mark("Size"), 0.15)];
            let cell = |i: usize, c: usize| {
                let row = &rows[i];
                match c {
                    0 => Value::Text(s(row, "name").to_string()),
                    1 => Value::Text(s(row, "from").to_string()),
                    2 => Value::Text(s(row, "to").to_string()),
                    3 => Value::Text(why(s(row, "why"))),
                    _ => Value::Num(f(row, "bytes"), bytes(f(row, "bytes"))),
                }
            };
            self.table.draw(ui, ctx, "convert-plan", area.pad(12.0, 44.0, 12.0, 10.0), &cols, rows.len(), 24.0, &cell, None);
            return;
        }
        let (bpw, quality, note) = self.active_preset_profile();
        let target = self.active_target_label();
        let in_bytes = self.input_bytes();
        // The sizes of the real files when both are known, else what the preset does to 16 bits.
        let known = in_bytes > 0.0 && out_bytes > 0.0;
        let ratio = if known { (out_bytes / in_bytes) as f32 } else { bpw / 16.0 };
        let shown = match self.shown_ratio {
            Some(old) if ui.dt() > 0.0 && !ui.state.reduced_motion && (old - ratio).abs() > 0.002 => {
                ui.state.animating = true;
                old + (ratio - old) * (1.0 - (-ui.dt() * 6.0).exp())
            }
            _ => ratio,
        };
        self.shown_ratio = Some(shown);
        let (levels, crowded) = levels_of(&target, bpw);
        let (from, to) = if known { (bytes(in_bytes), bytes(out_bytes)) } else { (trf("{} bits", &[&16]), trf("{} bits", &[&format!("~{bpw:.1}")])) };
        let snap = Snap { levels, crowded, ratio: shown, from: (tr("Original"), from), to: (format!("{} · {target}", FORMATS[self.format]), to) };
        stage::snap_picture(ui, area.pad(4.0, 46.0, 8.0, 58.0), &snap, accent, ok_col);
        let times = 1.0 / ratio.max(0.001);
        let chips = [
            (tr(quality), Some(ok_col), tr("Quality")),
            (trf("{} bits", &[&format!("~{bpw:.1}")]), Some(accent), tr("Precision")),
            (format!("{:.0}%", ratio * 100.0), None, format!("{}: {times:.1}×", tr("Size Shrink"))),
        ];
        stagecraft::chips(ui, chips_area, 12.0, &chips);
        let whole = tr(note);
        stagecraft::caption(ui, area, &stagecraft::one_sentence(&whole), &whole, 8.0);
    }

    /// The two files, what it would take, and the button.
    fn quantise_form(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        ui.card(r);
        let a = r.inset(12.0);
        let (mut input, mut output) = (self.input.clone(), self.output.clone());
        let mut y = self.path_row_browse(
            ui, a.x, a.y, a.w, &tr("Input"), &tr("Select a model file or folder…"),
            "### Source Model\nPath to the model folder (`safetensors`) or `.gguf` file you want to quantise or convert.\n### How to use\n1. Click **Browse…** to pick a local model folder or file (or open any model in ModelDive to auto-fill).\n2. ModelDive reads weights in place without loading the whole file into RAM.",
            0xC0_01, &mut input, false, 1,
        );
        y = self.path_row_browse(
            ui, a.x, y, a.w, &tr("Output"), &tr("Auto-generated output path…"),
            "### Destination Path\nWhere the converted `.gguf` file or `MLX` / `Hugging Face` folder will be written.\n> Automatically filled once **Input** is set — click **Browse…** only if you want a custom location.",
            0xC0_02, &mut output, true, 2,
        );
        if input != self.input {
            self.input = input;
            if !self.output_custom && !self.input.is_empty() {
                self.output = self.default_output();
            }
            self.plan = None;
        }
        if output != self.output {
            self.choose_output(output);
        }
        let ready = !self.input.trim().is_empty();
        if ready {
            y += self.estimate_line(ui, Rect::new(a.x, y, a.w, 22.0)) + 8.0;
        } else {
            ui.label(Rect::new(a.x, y, a.w, 20.0), &tr("Pick a local safetensors folder or .gguf file above"), 12.0, Font::Regular, ui.theme.muted);
            y += 30.0;
        }
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let go = format!("{} {arrow}", tr("Quantise"));
        let w = ui.button_width(&go).clamp(136.0, 190.0);
        let row = Rect::new(a.x, y, a.w, 34.0);
        if act::button_enabled(ui, "quantize", ui.at(row, 0.0, w, y, 34.0), &go, ButtonKind::Primary, !self.running() && ready && self.plan_problem().is_none()) {
            self.act(ctx, "quantize", &Json::object());
        }
        let zoo = tr("Explore Model Zoo");
        let zw = ui.button_width(&zoo);
        if w + 10.0 + zw <= a.w && ui.button(ui.at(row, w + 10.0, zw, y, 34.0), &zoo, ButtonKind::Ghost) {
            ctx.open_in("Model zoo", crate::workspace::Target::new());
        }
    }

    /// The preset by name, the format's own options, what can load the result, and (advanced) the
    /// importance matrix, the rules and the saved recipes. Returns the height.
    fn quantise_options(&mut self, ui: &mut Ui, ctx: &mut Ctx, inner: Rect) -> f32 {
        let t = ui.theme.clone();
        let iw = (inner.w - 6.0).max(160.0);
        let mut y = inner.y;
        if self.format == 2 {
            y = self.draw_hf_recipe(ui, Rect::new(inner.x, y, iw, inner.h), y);
        } else if self.format == 1 {
            y = self.draw_mlx_recipe(ui, Rect::new(inner.x, y, iw, inner.h), y);
        } else {
            let preset_row = Rect::new(inner.x, y, iw, 20.0);
            let preset_lbl = tr("Quantisation preset");
            let plw = ui.text_width(&preset_lbl, 11.5, Font::Bold).min(iw - 26.0);
            ui.label(ui.at(preset_row, 0.0, plw + 4.0, y, 18.0), &preset_lbl, 11.5, Font::Bold, t.muted);
            let pinfo = ui.at(preset_row, plw + 6.0, 16.0, y + 1.0, 16.0);
            crate::components::help::info_at(ui, pinfo.x, pinfo.y, &preset_lbl, || {
                "### Quantisation Preset\nChoose precision vs. size:\n- `Q4_K_M`: Best everyday balance (~4.8 bpw, great quality).\n- `Q8_0`: Near-lossless 8-bit.\n- `IQ2_*` / `IQ1_*`: Ultra-small — pair with an **Importance matrix**.".into()
            });
            y += 22.0;
            let br_lbl = tr("Browse…");
            let cmp_lbl = tr("Compute");
            let br_w = ui.button_width(&br_lbl).clamp(64.0, 92.0);
            let cmp_w = ui.button_width(&cmp_lbl).clamp(76.0, 108.0);
            let side_by_side = iw >= 164.0 + br_w + cmp_w + 92.0;
            let opts: Vec<String> = PRESETS.iter().map(|p| p.to_string()).collect();
            let preset_w = if self.advanced && side_by_side { 150.0 } else { iw.min(240.0) };
            if let Some(k) = act::dropdown(ui, "preset", 0xC0_03, ui.at(Rect::new(inner.x, y, iw, 30.0), 0.0, preset_w, y, 30.0), &opts, self.preset) {
                self.preset = k;
                self.reset_output();
            }
            if self.advanced {
                let (im_x, im_w, im_y) = if side_by_side {
                    (inner.x + 164.0, iw - 164.0, y)
                } else {
                    y += 40.0;
                    (inner.x, iw, y + 22.0)
                };
                let im_lbl = tr("Importance matrix (optional)");
                let ilw = ui.text_width(&im_lbl, 11.5, Font::Medium).min((im_w - 26.0).max(80.0));
                ui.label(Rect::new(im_x, im_y - 22.0, ilw + 4.0, 20.0), &im_lbl, 11.5, Font::Medium, t.muted);
                crate::components::help::info_at(ui, im_x + ilw + 6.0, im_y - 20.0, &im_lbl, || {
                    "### Importance Matrix (`imatrix`)\nMeasures which weights matter most on calibration text so 2-bit and 3-bit quants stay sharp.\n1. Leave blank for `Q4_K_M` / `Q8_0`.\n2. Click **Browse…** to load an `.imatrix` file or **Compute** to generate one automatically.".into()
                });
                let mut im = self.imatrix.clone();
                let one_row_fw = im_w - br_w - cmp_w - 12.0;
                if one_row_fw >= 72.0 {
                    act::text_field(ui, "imatrix_file", 0xC0_04, Rect::new(im_x, im_y, one_row_fw, 30.0), &mut im, &tr("none"));
                    if ui.button(Rect::new(im_x + one_row_fw + 6.0, im_y, br_w, 30.0), &br_lbl, ButtonKind::Normal) {
                        self.pick_target = Some(3);
                        modeldive_ui::request_open(false);
                    }
                    if act::button_enabled(ui, "imatrix", Rect::new(im_x + im_w - cmp_w, im_y, cmp_w, 30.0), &cmp_lbl, ButtonKind::Normal, !self.running()) {
                        self.act(ctx, "imatrix", &Json::object());
                    }
                    y = im_y + 40.0;
                } else {
                    act::text_field(ui, "imatrix_file", 0xC0_04, Rect::new(im_x, im_y, im_w, 30.0), &mut im, &tr("none"));
                    let by = im_y + 36.0;
                    if ui.button(Rect::new(im_x, by, br_w, 30.0), &br_lbl, ButtonKind::Normal) {
                        self.pick_target = Some(3);
                        modeldive_ui::request_open(false);
                    }
                    if act::button_enabled(ui, "imatrix", Rect::new(im_x + br_w + 8.0, by, cmp_w, 30.0), &cmp_lbl, ButtonKind::Normal, !self.running()) {
                        self.act(ctx, "imatrix", &Json::object());
                    }
                    y = by + 40.0;
                }
                self.imatrix = im;
                ui.label(Rect::new(inner.x, y, iw, 20.0), &tr("Per-tensor rules (applied after llama.cpp's)"), 11.5, Font::Bold, t.ink2);
                y += 22.0;
                let mut remove = None;
                for (i, (p, ty)) in self.overrides.iter().enumerate().take(8) {
                    ui.label(Rect::new(inner.x, y, iw - 130.0, 24.0), p, 11.5, Font::Mono, t.ink);
                    ui.label(Rect::new(inner.x + iw - 124.0, y, 70.0, 24.0), ty, 11.5, Font::Medium, t.series_strong);
                    if act::button(ui, "override", Rect::new(inner.x + iw - 48.0, y, 48.0, 24.0), "×", ButtonKind::Ghost) {
                        remove = Some(i);
                    }
                    y += 26.0;
                }
                if let Some(i) = remove {
                    self.overrides.remove(i);
                    self.plan = None;
                }
                let aw = ui.button_width(&tr("Add")).clamp(74.0, 110.0);
                let mut pat = self.new_pattern.clone();
                act::text_field(ui, "override", 0xC0_05, Rect::new(inner.x, y, iw - aw - 116.0, 30.0), &mut pat, "blk.*.ffn_down.weight");
                self.new_pattern = pat;
                let topts: Vec<String> = TYPES.iter().map(|p| p.to_string()).collect();
                if let Some(k) = act::dropdown(ui, "override", 0xC0_06, Rect::new(inner.x + iw - aw - 108.0, y, 100.0, 30.0), &topts, self.new_type) {
                    self.new_type = k;
                }
                if act::button_enabled(ui, "override", Rect::new(inner.x + iw - aw, y, aw, 30.0), &tr("Add"), ButtonKind::Normal, !self.new_pattern.trim().is_empty()) {
                    let p = self.new_pattern.trim().to_string();
                    self.set_override(&p, TYPES[self.new_type]);
                    self.new_pattern.clear();
                }
                y += 42.0;
            } else {
                y += 40.0;
            }
        }
        let run_txt = runs_in(self.format, if self.format == 2 { HQ_METHODS[self.hq_method] } else { PRESETS[self.preset] });
        y += ui.paragraph(ui.at(inner, 0.0, iw, y, 40.0), &run_txt, 11.5, Font::Regular, t.ink2) + 10.0;
        if self.advanced {
            let mut name = self.recipe.clone();
            act::text_field(ui, "save_recipe", 0xC0_07, Rect::new(inner.x, y, iw - 100.0, 30.0), &mut name, &tr("Recipe name"));
            self.recipe = name;
            if act::button_enabled(ui, "save_recipe", Rect::new(inner.x + iw - 92.0, y, 92.0, 30.0), &tr("Save"), ButtonKind::Normal, !self.recipe.trim().is_empty()) {
                let n = self.recipe.clone();
                self.act(ctx, "save_recipe", &obj! { "name" => n });
            }
            y += 38.0;
            let saved = self.saved_recipes.get_or_insert_with(|| ops::list_recipes(&recipes_dir())).clone();
            if !saved.is_empty() {
                let sws: Vec<f32> = saved.iter().map(|(n, _)| ui.button_width(n) + 8.0).collect();
                let stot: f32 = sws.iter().sum::<f32>() + (saved.len().saturating_sub(1)) as f32 * 6.0;
                let mut picked_saved: Option<usize> = None;
                crate::components::hstrip(ui, id("conv-saved-recipes"), Rect::new(inner.x, y, iw, 28.0), stot, t.surface, |ui, sr, sx| {
                    let mut x = 0.0f32;
                    for (idx, ((n, _), &w)) in saved.iter().zip(&sws).enumerate() {
                        if act::button(ui, "load_recipe", ui.at(sr, x - sx, w, sr.y + 1.0, 26.0), n, ButtonKind::Ghost) {
                            picked_saved = Some(idx);
                        }
                        x += w + 6.0;
                    }
                });
                if let Some(idx) = picked_saved {
                    self.load_recipe(&saved[idx].1);
                    self.recipe = saved[idx].0.clone();
                }
                y += 36.0;
            }
        }
        y - inner.y
    }

    /// The two models to compare, the check after every conversion, and the button.
    fn fidelity_form(&mut self, ui: &mut Ui, ctx: &mut Ctx, p: &stage::Parts) {
        ui.card(p.first);
        ui.card(p.second);
        let (a, c) = (p.first.inset(12.0), p.second.inset(12.0));
        let (mut b, mut q) = (self.fid_base.clone(), self.fid_quant.clone());
        let y = self.path_row_pick(ui, Rect::new(a.x, a.y, a.w, 30.0), &tr("Original"), &tr("Base FP16 / BF16 model…"), 0xC1_01, &mut b, false, 4);
        self.path_row_pick(ui, Rect::new(a.x, y, a.w, 30.0), &tr("Quantised"), &tr("Quantised .gguf / MLX / HF model…"), 0xC1_02, &mut q, false, 5);
        self.fid_base = b;
        self.fid_quant = q;
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let mut auto = self.auto_parity;
        if act::checkbox(ui, "parity", ui.at(c, 0.0, c.w, c.y + 3.0, 24.0), &tr("Run automatic parity check after every conversion"), &mut auto) {
            self.auto_parity = auto;
        }
        let ml = format!("{} {arrow}", tr("Measure Fidelity"));
        let mw = ui.button_width(&ml).clamp(150.0, 230.0);
        if act::button_enabled(ui, "fidelity", ui.at(c, 0.0, mw, c.y + 36.0, 34.0), &ml, ButtonKind::Primary, !self.running() && !self.fid_quant.trim().is_empty()) {
            self.act(ctx, "fidelity", &Json::object());
        }
    }

    pub(super) fn draw_fidelity(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        // The last file made here is the one to judge.
        if self.fid.is_none() && self.fid_quant.is_empty() && !self.output.is_empty() && !self.running() && Path::new(&self.output).exists() {
            self.fid_quant = self.output.clone();
        }
        let band = 98.0;
        let need = least(r.w, 0.0, band) + if self.fid.is_some() { 300.0 } else { 0.0 };
        tall(ui, id("convert-fidelity"), r, need, |ui, a| {
            let p = parts(ui, a, 0.0, band);
            let t = ui.theme.clone();
            let accent = convert_tab_color(1, t.dark);
            self.fidelity_form(ui, ctx, &p);
            let Some(j) = self.fid.clone() else {
                stagecraft::ground(ui, p.stage);
                stage::guesses_picture(ui, p.stage.pad(0.0, 48.0, 0.0, 78.0), None, accent);
                let names = [(tr("Original"), Some(t.palette[1]), String::new()), (tr("Quantised"), Some(accent), String::new()), (tr("Example"), None, String::new())];
                stagecraft::chips(ui, p.stage, 12.0, &names);
                let about = tr("Both models read the same text, and their guesses for every next token are compared. After a conversion here, its file is filled in for you.");
                let full = format!("{about}\n\n{}: {}\n\n{}: {}", tr("Same top token"), tr("Over 95% is close to the original. Under 85%, choose more bits."), tr("The tensors that lose most"), tr("They are listed with their error. Mixed precision can give those few more bits and leave the rest small."));
                stagecraft::caption(ui, p.stage, &stagecraft::one_sentence(&about), &full, 8.0);
                return;
            };
            // Measured: the picture with its mark, then where it was lost.
            let (up, down) = p.stage.take_top((p.stage.h * 0.46).max(230.0));
            stagecraft::ground(ui, up);
            stage::guesses_picture(ui, up.pad(0.0, 48.0, 0.0, 10.0), Some(f(&j, "kld_mean")), accent);
            let chips = [
                (format!("{} {:.1}%", tr("Same top token"), f(&j, "top1_agreement") * 100.0), Some(accent), tr("Over 95% is close to the original. Under 85%, choose more bits.")),
                (format!("{} {:.3} → {:.3}", tr("Perplexity"), f(&j, "ppl_base"), f(&j, "ppl_quant")), None, String::new()),
                (format!("{} {:.4}", tr("KL p99"), f(&j, "kld_p99")), None, String::new()),
                (format!("{} {:.3}", tr("KL max"), f(&j, "kld_max")), None, String::new()),
                (format!("{} {}", tr("Tokens scored"), f(&j, "tokens") as i64), None, String::new()),
            ];
            stagecraft::chips(ui, up, 12.0, &chips);
            let row = Rect::new(down.x, down.y + 10.0, down.w, (down.h - 10.0).max(120.0));
            let half = (row.w - 12.0) / 2.0;
            let inner = ui.panel(ui.at(row, 0.0, half, row.y, row.h), &tr("Error after each block (relative)"));
            let vals: Vec<f32> = j.get("layer_rel_mse").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0).sqrt() as f32).collect()).unwrap_or_default();
            let series = [Series { name: &tr("relative RMS error"), values: &vals, color: accent }];
            charts::line_chart(ui, inner, &series, &|i| trf("block {}", &[&i]));
            let inner = ui.panel(ui.at(row, half + 12.0, half, row.y, row.h), &tr("Which tensors suffer most"));
            self.draw_sensitivity(ui, ctx, inner, false);
        });
    }

    /// One step up the ladder for a tensor (back to its preset after the last one).
    fn raise(&mut self, ctx: &mut Ctx, name: String) {
        let ladder = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16"];
        let now = self.overrides.iter().find(|(p, _)| *p == name).map(|o| o.1.clone());
        let next = match now.as_deref().and_then(|n| ladder.iter().position(|x| *x == n)) {
            Some(k) if k + 1 < ladder.len() => ladder[k + 1].to_string(),
            Some(_) => String::new(),
            None => ladder[1].to_string(),
        };
        self.act(ctx, "mixed_type", &obj! { "tensor" => name, "type" => next });
    }

    pub(super) fn draw_sensitivity(&mut self, ui: &mut Ui, ctx: &mut Ctx, inner: Rect, picker: bool) {
        let t = ui.theme.clone();
        if self.mixed.is_empty() {
            ui.label(inner, &tr("Measure fidelity first: the per-tensor errors fill this table."), 12.0, Font::Regular, t.muted);
            return;
        }
        use crate::components::table::{Column, Value};
        let rows = self.mixed.clone();
        let overrides = self.overrides.clone();
        let cols = [Column::new(mark("Tensor"), 0.5).mono(), Column::new(mark("Type"), 0.14), Column::new(mark("Error"), 0.18), Column::new(mark("Recipe"), 0.18)];
        let cell = |i: usize, c: usize| {
            let (n, ty, e, _) = &rows[i];
            match c {
                0 => Value::Text(n.clone()),
                1 => Value::Text(ty.clone()),
                2 => Value::Num(*e, format!("{:.4}", e)),
                _ => Value::Text(overrides.iter().find(|(p, _)| p == n).map(|o| o.1.clone()).unwrap_or_default()),
            }
        };
        let ev = self.table.draw(ui, ctx, if picker { "convert-mixed" } else { "convert-sens" }, inner, &cols, rows.len(), 24.0, &cell, None);
        if picker {
            if let Some(i) = ev.activated.or(ev.clicked) {
                self.raise(ctx, rows[i].0.clone());
            }
        }
    }

    pub(super) fn draw_mixed(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(2, t.dark);
        if self.mixed.is_empty() {
            tall(ui, id("convert-mixed-empty"), r, 300.0, |ui, a| {
                stagecraft::ground(ui, a);
                stage::towers_picture(ui, a.pad(0.0, 48.0, 0.0, 66.0), accent);
                stagecraft::chips(ui, a, 12.0, &[(tr("More bits where they matter"), Some(accent), String::new()), (tr("Example"), None, String::new())]);
                // What has to be done first, as the two buttons that lead there.
                let arrow = if ui.state.rtl { "←" } else { "→" };
                let (one, two) = (tr("Back to Quantise"), format!("{} {arrow}", tr("Go to Fidelity")));
                let (w1, w2) = (ui.button_width(&one), ui.button_width(&two));
                if ui.button(ui.at(a, a.w - w2 - 10.0, w2, a.y + 8.0, 30.0), &two, ButtonKind::Primary) {
                    self.tab = 1;
                }
                if a.w > w1 + w2 + 240.0 && ui.button(ui.at(a, a.w - w1 - w2 - 18.0, w1, a.y + 8.0, 30.0), &one, ButtonKind::Normal) {
                    self.tab = 0;
                }
                let full = [(tr("Quantise a model"), tr("Create a fast 4-bit GGUF or MLX baseline on the Quantise tab.")), (tr("Measure fidelity"), tr("Measure how much each tensor loses.")), (tr("Bump sensitive layers"), tr("Click any high-error tensor here to step its precision upward."))];
                let full = full.iter().enumerate().map(|(i, (h, d))| format!("{}. {h}: {d}", i + 1)).collect::<Vec<_>>().join("\n");
                stagecraft::caption(ui, a, &tr("Keep most tensors small (4-bit) while upgrading only the sensitive ones"), &full, 8.0);
            });
            return;
        }
        tall(ui, id("convert-mixed"), r, 480.0, |ui, a| {
            let (up, down) = a.take_top(a.h * 0.5);
            stagecraft::ground(ui, up);
            if let Some(name) = self.tensor_towers(ui, up.pad(8.0, 46.0, 8.0, 48.0), accent) {
                self.raise(ctx, name);
            }
            let total: f64 = self.mixed.iter().map(|m| m.3 as f64).sum();
            let raised: f64 = self.mixed.iter().filter(|m| self.overrides.iter().any(|(p, _)| *p == m.0)).map(|m| m.3 as f64).sum();
            let share = if total > 0.0 { raised / total * 100.0 } else { 0.0 };
            stagecraft::chips(ui, up, 12.0, &[(tr("More bits where they matter"), Some(accent), String::new()), (trf("{} of weights customised", &[&format!("{share:.1}%")]), None, String::new())]);
            let say = tr("Click a tensor to raise its precision; the rules join the recipe on the Quantise tab and can be saved.");
            stagecraft::caption(ui, up, &say, &say, 6.0);
            self.draw_sensitivity(ui, ctx, Rect::new(down.x, down.y + 10.0, down.w, down.h - 10.0), true);
        });
    }

    /// The measured tensors as towers: as high as the type each has, as strong in colour as its
    /// error. The worst come first. Returns the one that was clicked.
    fn tensor_towers(&self, ui: &mut Ui, r: Rect, accent: Color) -> Option<String> {
        let t = ui.theme.clone();
        let mut worst: Vec<&(String, String, f64, i64)> = self.mixed.iter().collect();
        worst.sort_by(|a, b| b.2.total_cmp(&a.2));
        worst.truncate(((r.w - 70.0) / 9.0).max(8.0) as usize);
        let most = worst.first().map_or(1.0, |w| w.2).max(1e-9);
        let plot = ui.at(r, 56.0, r.w - 74.0, r.y, r.h);
        let y_of = |k: usize| plot.bottom() - (0.2 + 0.72 * k as f32 / 4.0) * plot.h;
        for (k, name) in ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16"].iter().enumerate() {
            ui.canvas.line(plot.x, y_of(k), plot.right(), y_of(k), 1.0, t.grid);
            ui.label(ui.at(r, 6.0, 46.0, y_of(k) - 8.0, 16.0), name, 11.0, Font::Mono, t.muted);
        }
        let w = (plot.w / worst.len().max(1) as f32).min(46.0);
        let mut hit = None;
        for (i, (name, ty, err, _)) in worst.iter().enumerate() {
            let rule = self.overrides.iter().find(|(p, _)| p == name).map(|o| o.1.as_str());
            let top = y_of(rung(rule.unwrap_or(ty)));
            let b = ui.at(plot, i as f32 * w + w * 0.12, w * 0.62, top, plot.bottom() - top);
            let heat = (err / most) as f32;
            let col = if rule.is_some() { accent } else { t.muted.mix(t.palette[1], heat) };
            crate::views::build_parts::slab(ui.canvas, b, (w * 0.2).min(8.0), col, t.surface, 0.45 + 0.4 * heat);
            let slot = ui.at(plot, i as f32 * w, w, plot.y, plot.h);
            if ui.hover(slot) {
                ui.set_cursor(Cursor::Hand);
                ui.canvas.stroke_round_rect(b.inset(-2.0), 3.0, 1.5, t.ink);
                ui.tooltip(slot, format!("{name}\n{}{} · {} {err:.4}", ty, rule.map_or(String::new(), |r| format!(" → {r}")), tr("Error")));
            }
            if ui.clicked(slot) {
                hit = Some(name.clone());
            }
        }
        hit
    }

    pub(super) fn draw_files(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let top = if self.advanced || self.file_op == 1 { 40.0 } else { 0.0 };
        let band = 148.0;
        self.read_meta_quietly(ui);
        let need = least(r.w, top, band);
        tall(ui, id("convert-files"), r, need, |ui, a| {
            let p = parts(ui, a, top, band);
            let t = ui.theme.clone();
            let accent = convert_tab_color(3, t.dark);
            let subs = [tr("Usual for training"), tr("Half float"), tr("Full float")];
            let mut x = 0.0;
            if self.advanced {
                let names: Vec<String> = FILE_OPS.iter().map(|n| tr(n)).collect();
                let w = pills_width(ui, &names).min(p.cards.w);
                if let Some(k) = pills(ui, "convert-file-ops", ui.at(p.cards, 0.0, w, p.cards.y, 40.0), &names, self.file_op) {
                    self.act(ctx, "file_op", &obj! { "op" => ["cast", "split", "metadata", "rename"][k] });
                }
                x = w + 14.0;
            }
            if self.file_op == 1 && p.cards.w - x > 120.0 {
                let names: Vec<String> = DTYPES.iter().map(|d| d.to_uppercase()).collect();
                let w = pills_width(ui, &names).min(p.cards.w - x);
                if let Some(k) = pills(ui, "convert-dtypes", ui.at(p.cards, x, w, p.cards.y, 40.0), &names, self.dtype) {
                    self.dtype = k;
                    self.reset_output();
                }
            }

            // The picture: the bits of one number, the file in parts, or its label with the real
            // keys beside it once they are read.
            let mut stage_r = p.stage;
            if self.file_op >= 2 {
                if let Some(m) = self.meta.clone() {
                    let w = if p.stage.w > 640.0 { p.stage.w * 0.62 } else { p.stage.w };
                    let table = ui.at(p.stage, p.stage.w - w, w, p.stage.y, p.stage.h);
                    stage_r = ui.at(p.stage, 0.0, p.stage.w - w - 12.0, p.stage.y, p.stage.h);
                    self.meta_table(ui, ctx, table, &m);
                }
            }
            if stage_r.w > 100.0 {
                stagecraft::ground(ui, stage_r);
                let (title, about) = match self.file_op {
                    0 => (tr("Change the number type"), tr("A small quantised GGUF becomes BF16, F16 or F32 again, which training and merging need. The precision lost when it was made small does not come back.")),
                    1 => (tr("Join and cut"), tr("Give a folder whose model is in several files to get one file, or a size such as 4G to get several.")),
                    _ => (tr("Change what the file says about itself"), tr("The chat template, the model's settings and the tensors' names can be corrected. The weights stay as they are.")),
                };
                let inner = stage_r.pad(8.0, 46.0, 8.0, 66.0);
                if self.file_op == 0 {
                    if let Some(k) = stage::bits_picture(ui, inner, self.dtype, &subs, accent) {
                        self.dtype = k;
                        self.reset_output();
                    }
                } else {
                    stage::file_picture(ui, inner.pad(0.0, 0.0, 0.0, 24.0), self.file_op, accent);
                }
                stagecraft::chips(ui, stage_r, 12.0, &[(title, Some(accent), String::new())]);
                stagecraft::caption(ui, stage_r, &stagecraft::one_sentence(&about), &format!("{about}\n\n{}", tr("The file you opened is never changed: a copy is written.")), 8.0);
            }

            // The form.
            ui.card(p.first);
            ui.card(p.second);
            let (f1, f2) = (p.first.inset(12.0), p.second.inset(12.0));
            let (mut input, mut output) = (self.input.clone(), self.output.clone());
            let mut y = self.path_row_pick(ui, Rect::new(f1.x, f1.y, f1.w, 30.0), &tr("Input"), &tr("GGUF or safetensors file/folder…"), 0xC3_01, &mut input, false, 1);
            y = self.path_row_pick(ui, Rect::new(f1.x, y, f1.w, 30.0), &tr("Output"), &tr("Output path…"), 0xC3_02, &mut output, true, 2);
            if input != self.input {
                self.input = input;
                self.meta = None;
            }
            if output != self.output {
                self.choose_output(output);
            }
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let (action, label) = if self.file_op < 2 { ("cast", tr("Write the copy")) } else { ("write_meta", tr("Write edited copy")) };
            let label = format!("{label} {arrow}");
            let w = ui.button_width(&label).clamp(146.0, 220.0);
            let ready = !self.running() && (self.file_op >= 2 || !self.input.trim().is_empty());
            if act::button_enabled(ui, action, ui.at(f1, 0.0, w, y + 6.0, 34.0), &label, ButtonKind::Primary, ready) {
                self.act(ctx, action, &Json::object());
            }
            ui.scroll(id("convert-files-form"), f2, |ui, b| self.files_options(ui, ctx, b));
        });
    }

    /// Read what the file says about itself, once for each input, without holding the page up.
    fn read_meta_quietly(&mut self, ui: &mut Ui) {
        if self.file_op < 2 {
            return;
        }
        if let Some(j) = self.meta_job.as_mut() {
            if let Some(res) = j.done().cloned() {
                self.meta_job = None;
                if let Ok(m) = res {
                    self.meta = Some(m);
                }
            } else {
                ui.state.animating = true;
            }
        } else if self.meta.is_none() && self.meta_for != self.input && !self.running() && !self.input.trim().is_empty() {
            self.meta_for = self.input.clone();
            let inp = self.input.clone();
            self.meta_job = Some(Job::spawn(move |_| ops::run("meta_read", &obj! { "input" => inp.as_str() }, &|_, _| {}).map_err(|e| e.to_string())).named(&tr("Reading metadata")));
        }
    }

    fn meta_table(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, m: &Json) {
        let keys = m.get("keys").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        let inner = ui.panel(r, &trf("File Metadata ({} keys)", &[&keys.len()]));
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Key"), 0.4).mono(), Column::new(mark("Type"), 0.14), Column::new(mark("Value"), 0.46).mono()];
        let cell = |i: usize, c: usize| {
            let k = &keys[i];
            match c {
                0 => Value::Text(s(k, "key").to_string()),
                1 => Value::Text(s(k, "type").to_string()),
                _ => Value::Text(k.get("value").map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).unwrap_or_default().chars().take(120).collect()),
            }
        };
        let ev = self.table.draw(ui, ctx, "convert-meta", inner, &cols, keys.len(), 24.0, &cell, None);
        if let Some(i) = ev.clicked {
            self.meta_key = s(&keys[i], "key").to_string();
            self.meta_value = keys[i].get("value").and_then(Json::as_str).unwrap_or("").to_string();
        }
    }

    /// What the chosen file operation needs besides the two paths. Returns the height.
    fn files_options(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let aw = (a.w - 6.0).max(120.0);
        let mut y = a.y;
        match self.file_op {
            0 | 1 => {
                if self.advanced {
                    ui.label(ui.at(a, 0.0, aw, y, 18.0), &tr("Max shard size (optional)"), 11.5, Font::Medium, t.muted);
                    y += 20.0;
                    let mut sh = self.shard.clone();
                    act::text_field(ui, "cast", 0xC3_03, ui.at(a, 0.0, aw.min(200.0), y, 30.0), &mut sh, &tr("e.g. 2G or 4G"));
                    self.shard = sh;
                    y += 38.0;
                }
                y += ui.paragraph(ui.at(a, 0.0, aw, y, 40.0), &tr("A model in several parts is joined into one file. To cut one into parts, set a size in Advanced."), 12.0, Font::Regular, t.muted) + 4.0;
            }
            3 => {
                let (mut rn, mut st) = (self.rename.clone(), self.strip.clone());
                act::text_field(ui, "write_meta", 0xC3_04, ui.at(a, 0.0, aw, y, 30.0), &mut rn, &tr("rename old:new, … (globs allowed)"));
                y += 38.0;
                act::text_field(ui, "write_meta", 0xC3_05, ui.at(a, 0.0, aw, y, 30.0), &mut st, &tr("strip glob, …"));
                y += 38.0;
                self.rename = rn;
                self.strip = st;
            }
            _ => {
                let (mut k, mut v) = (self.meta_key.clone(), self.meta_value.clone());
                let queue = tr("Queue");
                let qw = ui.button_width(&queue).max(70.0);
                let kw = ((aw - qw - 16.0) * 0.45).max(60.0);
                let vw = (aw - kw - qw - 16.0).max(60.0);
                act::text_field(ui, "set_meta", 0xC3_06, ui.at(a, 0.0, kw, y, 30.0), &mut k, &tr("key"));
                act::text_field(ui, "set_meta", 0xC3_07, ui.at(a, kw + 8.0, vw, y, 30.0), &mut v, &tr("value"));
                self.meta_key = k;
                self.meta_value = v;
                if act::button_enabled(ui, "set_meta", ui.at(a, kw + vw + 16.0, qw, y, 30.0), &queue, ButtonKind::Normal, !self.meta_key.trim().is_empty()) {
                    let (k, v) = (self.meta_key.trim().to_string(), self.meta_value.clone());
                    self.act(ctx, "set_meta", &obj! { "key" => k, "value" => v });
                }
                y += 38.0;
                for (k, v) in &self.edits {
                    let shown = if v.starts_with('\u{0}') { tr("remove") } else { v.clone() };
                    ui.label(ui.at(a, 0.0, aw, y, 20.0), &format!("{k} = {shown}"), 11.5, Font::Mono, t.series_strong);
                    y += 22.0;
                }
            }
        }
        y - a.y
    }

    pub(super) fn draw_merge(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let band = 186.0;
        let need = least(r.w, 40.0, band);
        tall(ui, id("convert-merge"), r, need, |ui, a| {
            let p = parts(ui, a, 40.0, band);
            let t = ui.theme.clone();
            let accent = convert_tab_color(4, t.dark);
            let names: Vec<String> = ["Linear", "SLERP", "Task Arith", "TIES", "DARE-TIES", "DARE-Lin"].iter().map(|s| s.to_string()).collect();
            let w = pills_width(ui, &names).min(p.cards.w);
            if let Some(k) = pills(ui, "conv-merge-methods", ui.at(p.cards, 0.0, w, p.cards.y, 40.0), &names, self.method) {
                self.method = k;
                self.reset_output();
            }
            let m = METHODS[self.method];
            stagecraft::ground(ui, p.stage);
            stage::merge_picture(ui, p.stage.pad(8.0, 46.0, 8.0, 62.0), m, self.t, self.density, accent);
            let mut chips = vec![(tr("How they are combined"), Some(accent), tr("For two models start with SLERP. For three or more, TIES and DARE keep them from cancelling each other."))];
            if let Some((op, Ok(j))) = &self.last {
                if op == "merge" {
                    chips.push((format!("{} {}", tr("Tensors merged"), f(j, "tensors") as i64), None, s(j, "file").to_string()));
                    chips.push((format!("{} {}", tr("Written"), bytes(f(j, "bytes"))), None, s(j, "file").to_string()));
                }
            }
            stagecraft::chips(ui, p.stage, 12.0, &chips);
            let what = tr(match m {
                "linear" => mark("A weighted average of the models' weights."),
                "slerp" => mark("Spherical interpolation between two models, tensor by tensor."),
                "task_arithmetic" => mark("Adds each model's difference from the base, weighted."),
                "ties" => mark("Keeps the largest changes of each model, resolves sign conflicts by majority, then adds them to the base."),
                "dare_ties" => mark("Randomly drops changes and rescales the rest (DARE), then TIES' sign vote."),
                _ => mark("Randomly drops changes and rescales the rest (DARE), then adds them to the base."),
            });
            stagecraft::caption(ui, p.stage, &what, &what, 8.0);

            ui.card(p.first);
            ui.card(p.second);
            let (f1, f2) = (p.first.inset(12.0), p.second.inset(12.0));
            let mut models = self.models.clone();
            let mut y = self.path_row_pick(ui, Rect::new(f1.x, f1.y, f1.w, 30.0), &tr("Models"), &tr("pathA:0.5, pathB:0.5"), 0xC4_01, &mut models, false, 6);
            self.models = models;
            let mut base = self.base.clone();
            y = self.path_row_pick(ui, Rect::new(f1.x, y, f1.w, 30.0), &tr("Base"), &tr("Base model (for TIES / DARE / Task)"), 0xC4_02, &mut base, false, 7);
            self.base = base;
            let mut out = self.output.clone();
            y = self.path_row_pick(ui, Rect::new(f1.x, y, f1.w, 30.0), &tr("Output"), &tr("Merged safetensors path…"), 0xC4_03, &mut out, true, 2);
            if out != self.output {
                self.choose_output(out);
            }
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let ml = format!("{} {arrow}", tr("Merge Models"));
            let mw = ui.button_width(&ml).clamp(146.0, 210.0);
            if act::button_enabled(ui, "merge", ui.at(f1, 0.0, mw, y + 4.0, 34.0), &ml, ButtonKind::Primary, !self.running() && !self.models.trim().is_empty()) {
                self.act(ctx, "merge", &Json::object());
            }
            ui.scroll(id("convert-merge-options"), f2, |ui, b| self.merge_options(ui, ctx, b, accent));
        });
    }

    /// The method's own number, the checkpoints lying beside the open one, and what must be true
    /// of the models. Returns the height.
    fn merge_options(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect, accent: Color) -> f32 {
        let t = ui.theme.clone();
        let aw = (a.w - 6.0).max(120.0);
        let mut y = a.y;
        let m = METHODS[self.method];
        if m == "slerp" {
            ui.label(ui.at(a, 0.0, 104.0, y, 24.0), &trf("t = {}", &[&format!("{:.2}", self.t)]), 12.0, Font::Bold, accent);
            act::slider(ui, "merge", 0xC4_04, ui.at(a, 106.0, (aw - 110.0).max(60.0), y, 24.0), &mut self.t, 0.0, 1.0);
            y += 34.0;
        }
        if m.contains("ties") || m.contains("dare") {
            ui.label(ui.at(a, 0.0, 104.0, y, 24.0), &trf("density = {}", &[&format!("{:.2}", self.density)]), 12.0, Font::Bold, accent);
            act::slider(ui, "merge", 0xC4_05, ui.at(a, 106.0, (aw - 110.0).max(60.0), y, 24.0), &mut self.density, 0.05, 1.0);
            y += 34.0;
        }
        // The other checkpoints beside the open model: one press adds each.
        if let Some(open) = ctx.model.as_ref().map(|m| m.path.clone()) {
            if self.beside.as_ref().is_none_or(|b| b.0 != open) {
                let list = crate::views::compare::beside(&open).into_iter().map(|(n, p, _)| (n, p.display().to_string())).collect();
                self.beside = Some((open.clone(), list));
            }
            let open = open.display().to_string();
            let mut near = vec![(tr("the open model"), open)];
            near.extend(self.beside.as_ref().map(|b| b.1.clone()).unwrap_or_default());
            if near.len() > 1 {
                let mut x = 0.0f32;
                for (name, path) in near.iter().filter(|(_, p)| !self.models.contains(p.as_str())) {
                    let l = format!("+ {name}");
                    let w = crate::components::pill_width(ui, &l).min(aw);
                    if x > 0.0 && x + w > aw {
                        x = 0.0;
                        y += 28.0;
                    }
                    if crate::components::small_pill(ui, ui.at(a, x, w, y, 24.0), &l, false, Some(path)) {
                        let sep = if self.models.trim().is_empty() { "" } else { ", " };
                        self.models = format!("{}{sep}{path}:0.5", self.models.trim());
                        break;
                    }
                    x += w + 6.0;
                }
                y += 34.0;
            }
        }
        ui.label(ui.at(a, 0.0, aw, y, 18.0), &tr("They must be the same shape"), 12.5, Font::Bold, t.ink);
        y += 20.0;
        y += ui.paragraph(ui.at(a, 0.0, aw, y, 40.0), &tr("The same number of layers and the same width, usually two fine-tunes of one model. One tensor is in memory at a time, so models bigger than the memory can be merged."), 12.0, Font::Regular, t.muted);
        y - a.y
    }

    pub(super) fn draw_lora(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let band = 186.0;
        let need = least(r.w, 40.0, band);
        tall(ui, id("convert-lora"), r, need, |ui, a| {
            let p = parts(ui, a, 40.0, band);
            let t = ui.theme.clone();
            let accent = convert_tab_color(5, t.dark);
            let names: Vec<String> = LORA_NAMES.iter().map(|n| tr(n)).collect();
            let w = pills_width(ui, &names).min(p.cards.w);
            if let Some(k) = pills(ui, "conv-lora-modes", ui.at(p.cards, 0.0, w, p.cards.y, 40.0), &names, self.lora_mode) {
                self.lora_mode = k;
                self.reset_output();
            }
            stagecraft::ground(ui, p.stage);
            stage::lora_picture(ui, p.stage.pad(8.0, 46.0, 8.0, 62.0), self.lora_mode, self.rank, accent);
            let mut chips = Vec::new();
            if self.lora_mode > 0 {
                chips.push((trf("rank = {}", &[&(self.rank as i64)]), Some(accent), String::new()));
            }
            if let Some((op, Ok(j))) = &self.last {
                if op.starts_with("lora") {
                    chips.push((format!("{} {}", tr("Matrices"), j.get("matrices").or_else(|| j.get("merged_matrices")).and_then(Json::as_i64).unwrap_or(0)), None, String::new()));
                    if let Some(e) = j.get("mean_rel_error").or_else(|| j.get("max_rel_error")).and_then(Json::as_f64) {
                        chips.push((format!("{} {e:.4}", tr("Relative error")), None, String::new()));
                    }
                }
            }
            stagecraft::chips(ui, p.stage, 12.0, &chips);
            let about = match self.lora_mode {
                0 => tr("A LoRA is a small file of changes made by fine-tuning. Its two thin matrices are multiplied and added to the model's weights, so the result is one ordinary model that runs anywhere, at the same speed as before."),
                1 => tr("The difference between a fine-tuned model and the one it came from is squeezed into two thin matrices. You get a small file that turns the first model into the second, and the error says how much was lost."),
                _ => tr("The rank is how thin the two matrices are. A lower one makes a smaller file and keeps only the strongest changes."),
            };
            stagecraft::caption(ui, p.stage, &stagecraft::one_sentence(&about), &about, 8.0);

            ui.card(p.first);
            ui.card(p.second);
            let (f1, f2) = (p.first.inset(12.0), p.second.inset(12.0));
            let (la, lb) = match self.lora_mode {
                0 => (tr("Base model"), tr("Adapter")),
                1 => (tr("Base model"), tr("Fine-tuned")),
                _ => (tr("Adapter"), String::new()),
            };
            let mut va = self.lora_a.clone();
            let mut y = self.path_row_pick(ui, Rect::new(f1.x, f1.y, f1.w, 30.0), &la, &tr("Select folder or safetensors…"), 0xC5_01, &mut va, false, 8);
            self.lora_a = va;
            if !lb.is_empty() {
                let mut vb = self.lora_b.clone();
                y = self.path_row_pick(ui, Rect::new(f1.x, y, f1.w, 30.0), &lb, &tr("Select adapter or fine-tuned model…"), 0xC5_02, &mut vb, false, 9);
                self.lora_b = vb;
            }
            let mut out = self.output.clone();
            y = self.path_row_pick(ui, Rect::new(f1.x, y, f1.w, 30.0), &tr("Output"), &tr("Output folder…"), 0xC5_03, &mut out, true, 2);
            if out != self.output {
                self.choose_output(out);
            }
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let rl = format!("{} {arrow}", tr("Run"));
            let rw = ui.button_width(&rl).clamp(146.0, 210.0);
            let ready = !self.lora_a.trim().is_empty() && (self.lora_mode == 2 || !self.lora_b.trim().is_empty());
            if act::button_enabled(ui, "lora", ui.at(f1, 0.0, rw, y + 4.0, 34.0), &rl, ButtonKind::Primary, !self.running() && ready) {
                self.act(ctx, "lora", &obj! { "mode" => LORA_MODES[self.lora_mode] });
            }
            let mut y = f2.y;
            if self.lora_mode > 0 {
                ui.label(ui.at(f2, 0.0, 104.0, y, 24.0), &trf("rank = {}", &[&(self.rank as i64)]), 12.0, Font::Bold, accent);
                act::slider(ui, "lora", 0xC5_04, ui.at(f2, 106.0, (f2.w - 110.0).max(60.0), y, 24.0), &mut self.rank, 1.0, 256.0);
                self.rank = self.rank.round();
                y += 34.0;
            }
            let note = if self.lora_mode == 0 { tr("Writes one model with the changes added.") } else { tr("Writes an adapter other programs can load too (PEFT).") };
            ui.paragraph(ui.at(f2, 0.0, f2.w, y, 40.0), &note, 12.5, Font::Regular, t.ink2);
        });
    }
}
