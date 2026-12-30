//! Background conversion, quantization, and export worker routines for `Convert`.

use super::*;

impl Convert {
    /// The parity verdict strip under the job card; returns the next free y.
    pub(super) fn draw_parity(&mut self, ui: &mut Ui, r: Rect, p: &Json) -> f32 {
        let t = ui.theme.clone();
        let verdict = s(p, "verdict").to_string();
        if verdict == "running" && !self.running() {
            return r.y;
        }
        ui.card(r);
        let (word, color) = match verdict.as_str() {
            "identical" => (tr("Identical"), t.good),
            "pass" => (tr("Pass"), t.good),
            "fail" => (tr("Fail"), t.critical),
            "running" => (tr("Checking…"), t.muted),
            _ => (tr("Not checked"), t.warning),
        };
        let badge = ui.at(r, 12.0, 96.0, r.y + 14.0, 28.0);
        ui.canvas.fill_round_rect(badge, 14.0, color.with_alpha(0.16));
        ui.label(badge.inset(0.0).pad(10.0, 0.0, 0.0, 0.0), &word, 12.5, Font::Bold, color);
        let line = match verdict.as_str() {
            "running" => tr("Running the original and the converted model on the same text…"),
            "identical" | "pass" | "fail" => trf("Parity with the original: KL {} (p99 {}), top-1 agreement {}, largest logit difference {} over {} tokens", &[&format!("{:.4}", f(p, "kld_mean")), &format!("{:.4}", f(p, "kld_p99")), &format!("{:.1}%", f(p, "top1_agreement") * 100.0), &format!("{:.3}", f(p, "logit_max_diff")), &format!("{}", f(p, "tokens") as i64)]),
            _ => trf("Parity not checked: {}", &[&s(p, "error").to_string()]),
        };
        ui.label(ui.at(r, 120.0, r.w - 300.0, r.y + 6.0, 24.0), &line, 12.0, Font::Medium, t.ink);
        let sub = if verdict == "running" { String::new() } else { trf("Pass when KL ≤ {} and top-1 ≥ {}. Runs after every conversion.", &[&format!("{}", p.get("kl_tol").and_then(Json::as_f64).unwrap_or(0.1)), &format!("{:.0}%", p.get("top1_min").and_then(Json::as_f64).unwrap_or(0.85) * 100.0)]) };
        ui.label(ui.at(r, 120.0, r.w - 300.0, r.y + 28.0, 20.0), &sub, 11.0, Font::Regular, t.muted);
        let mut on = self.auto_parity;
        if act::checkbox(ui, "parity", ui.at(r, r.w - 170.0, 160.0, r.y + 16.0, 24.0), &tr("Check automatically"), &mut on) {
            self.auto_parity = on;
        }
        r.bottom() + 10.0
    }

    pub(super) fn job_op_title(&self) -> String {
        match self.job_op.as_str() {
            "quantize" => mark("Quantising").to_string(),
            "mlx" => mark("Writing MLX").to_string(),
            "hfquant" => mark("Quantising").to_string(),
            "imatrix" => mark("Importance matrix").to_string(),
            "kld" => mark("Fidelity").to_string(),
            "parity" => mark("Parity check").to_string(),
            "merge" => mark("Merging").to_string(),
            "cast" => mark("Casting").to_string(),
            "meta_edit" => mark("Writing").to_string(),
            "meta_read" => mark("Reading metadata").to_string(),
            _ => mark("LoRA").to_string(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn path_row_pick(
        &mut self,
        ui: &mut Ui,
        row: Rect,
        label: &str,
        placeholder: &str,
        id: u64,
        value: &mut String,
        save: bool,
        target: u8,
    ) -> f32 {
        let t = ui.theme.clone();
        let browse_lbl = tr("Browse…");
        let bw = ui.button_width(&browse_lbl).clamp(68.0, 96.0);
        let lbl_col = if row.w < 330.0 { 76.0 } else { 104.0 };
        ui.label(ui.at(row, 0.0, lbl_col - 6.0, row.y, 30.0), label, 12.0, Font::Medium, t.muted);
        let field_w = (row.w - lbl_col - bw - 8.0).max(40.0);
        act::text_field(ui, "paths", id, ui.at(row, lbl_col, field_w, row.y, 30.0), value, placeholder);
        if ui.button(ui.at(row, lbl_col + field_w + 8.0, bw, row.y, 30.0), &browse_lbl, ButtonKind::Normal) {
            self.pick_target = Some(target);
            if save {
                let suggested = Path::new(value.as_str())
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "model.safetensors".into());
                modeldive_ui::request_save(&suggested);
            } else {
                modeldive_ui::request_open(true);
            }
        }
        row.y + 38.0
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn path_row_browse(
        &mut self,
        ui: &mut Ui,
        x: f32,
        y: f32,
        w: f32,
        label: &str,
        placeholder: &str,
        help_md: &'static str,
        id: u64,
        value: &mut String,
        save: bool,
        target: u8,
    ) -> f32 {
        let t = ui.theme.clone();
        let row = Rect::new(x, y, w, 30.0);
        let browse_lbl = tr("Browse…");
        let bw = ui.button_width(&browse_lbl).clamp(64.0, 92.0);
        let lbl_col = if w < 310.0 { 78.0 } else { 106.0 };
        let lw = ui.text_width(label, 12.0, Font::Medium).min(lbl_col - 26.0).max(24.0);
        ui.label(ui.at(row, 0.0, lw + 4.0, y, 30.0), label, 12.0, Font::Medium, t.muted);
        let info_r = ui.at(row, lw + 6.0, 16.0, y + 7.0, 16.0);
        crate::components::help::info_at(ui, info_r.x, info_r.y, label, || help_md.to_string());
        let field_w = (w - lbl_col - bw - 6.0).max(24.0);
        act::text_field(ui, "paths", id, ui.at(row, lbl_col, field_w, y, 30.0), value, placeholder);
        if ui.button(ui.at(row, lbl_col + field_w + 6.0, bw.min((w - lbl_col - field_w - 6.0).max(0.0)), y, 30.0), &browse_lbl, ButtonKind::Normal) {
            self.pick_target = Some(target);
            if save {
                let suggested = Path::new(value.as_str())
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "model.gguf".into());
                modeldive_ui::request_save(&suggested);
            } else {
                modeldive_ui::request_open(true);
            }
        }
        y + 38.0
    }

    /// Why the conversion as it is set up cannot work (the plan's own words).
    pub(super) fn plan_problem(&self) -> Option<String> {
        match self.plan.as_ref()?.result.as_ref()? {
            Err(e) => Some(e.clone()),
            Ok(_) => None,
        }
    }

    /// Returns the height drawn: a reason that it cannot work is shown whole.
    pub(super) fn estimate_line(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let key = self.quant_args().to_compact();
        if self.plan.is_none() || self.plan_key != key {
            if !self.input.is_empty() && Path::new(&self.input).exists() {
                let a = self.quant_args();
                self.plan_key = key;
                let op = self.plan_op();
                self.plan = Some(Job::spawn(move |_| ops::run(op, &a, &|_, _| {}).map_err(|e| e.to_string())));
            }
            return r.h;
        }
        let Some(job) = self.plan.as_mut() else { return r.h };
        match job.done() {
            None => ui.label(r, &tr("Working out the plan…"), 12.0, Font::Regular, t.muted),
            Some(Err(e)) => return super::stage::trouble(ui, r, &e.clone()),
            Some(Ok(p)) => {
                let est = p.get("estimate").cloned().unwrap_or(Json::Null);
                let line = trf("Before running: output about {}, memory about {}, about {}", &[&bytes(f(p, "out_bytes")), &bytes(f(&est, "ram_bytes")), &seconds(f(&est, "seconds"))]);
                return ui.paragraph(r, &line, 12.5, Font::Medium, t.ink2).max(r.h);
            }
        }
        r.h
    }

    pub(super) fn active_target_label(&self) -> String {
        match self.format {
            0 => PRESETS[self.preset].to_string(),
            1 => self.mlx_label(),
            _ => self.hq_label(),
        }
    }

    /// Estimated bits-per-weight, plain-English quality tier, and practical tip for the current recipe.
    pub(super) fn active_preset_profile(&self) -> (f32, &'static str, &'static str) {
        match self.format {
            0 => match PRESETS[self.preset] {
                "F16" | "BF16" => (16.0, mark("Lossless"), mark("Pick a model to inspect exact per-tensor sizes and memory estimates.")),
                "Q8_0" => (8.5, mark("Near-Lossless"), mark("8-bit keeps almost identical outputs while cutting RAM nearly in half.")),
                "Q6_K" => (6.6, mark("Very High"), mark("6-bit is ideal for coding & math models when you want extra precision.")),
                "Q5_K_M" | "Q5_K_S" => (5.6, mark("Very High"), mark("5-bit balances sharp reasoning with ~3× smaller model files.")),
                "Q4_K_M" | "Q4_K_S" | "IQ4_NL" | "IQ4_XS" => (4.8, mark("Sweet Spot"), mark("4-bit Q4_K_M is the #1 everyday choice — ~70% smaller with minimal quality loss.")),
                "Q3_K_M" | "Q3_K_S" | "IQ3_M" | "IQ3_S" | "IQ3_XS" | "IQ3_XXS" => (3.6, mark("Compact"), mark("3-bit fits larger models onto 8–12 GB machines; pair with an imatrix for best quality.")),
                _ => (2.3, mark("Ultra-Tiny"), mark("Sub-3-bit maximises compression — use an Importance Matrix in Advanced mode.")),
            },
            1 => {
                let bits = match self.mlx_mode {
                    0 => MLX_BITS[self.mlx_bits].parse::<f32>().unwrap_or(4.0),
                    2 => 8.0,
                    _ => 4.0,
                };
                if bits >= 7.5 {
                    (bits, mark("Near-Lossless"), mark("Apple Silicon native MLX 8-bit — fast Metal kernels with near-original accuracy."))
                } else if bits >= 3.8 {
                    (bits, mark("Sweet Spot"), mark("Apple Silicon MLX 4-bit — ~4× smaller with unified-memory Metal acceleration."))
                } else {
                    (bits, mark("Compact"), mark("Compact MLX quantisation for running larger models on MacBooks."))
                }
            }
            _ => match HQ_METHODS[self.hq_method] {
                "fp8" | "int8" | "smoothquant" => (8.0, mark("Near-Lossless"), mark("8-bit Hugging Face folder — ideal for fast vLLM / SGLang GPU serving.")),
                "exl2" => (HQ_BPW[self.hq_bpw].parse::<f32>().unwrap_or(4.5), mark("Mixed-Bit"), mark("EXL2 measures every block to allocate extra bits where accuracy matters most.")),
                "quip#" => (2.0, mark("Ultra-Tiny"), mark("QuIP# uses Hadamard rotations + E8 lattice coding for 2-bit GPU compression.")),
                _ => (4.5, mark("High Quality"), mark("4-bit Hugging Face folder ready for transformers, vLLM, and ModelDive.")),
            },
        }
    }

    /// The Hugging Face half of the recipe: method, bits, group, FP8 scheme, GPTQ options.
    pub(super) fn draw_hf_recipe(&mut self, ui: &mut Ui, inner: Rect, mut y: f32) -> f32 {
        let t = ui.theme.clone();
        let m = HQ_METHODS[self.hq_method];
        let w = (inner.w - 24.0) / 4.0;
        ui.label(Rect::new(inner.x, y, 2.0 * w, 20.0), &tr("Method"), 12.0, Font::Regular, t.muted);
        let int_method = matches!(m, "gptq" | "rtn" | "awq" | "hqq" | "w4a16");
        if int_method {
            if m != "awq" {
                ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 20.0), &tr("Bits"), 12.0, Font::Regular, t.muted);
            }
            if self.advanced {
                ui.label(Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 20.0), &tr("Group size"), 12.0, Font::Regular, t.muted);
            }
        } else if m == "fp8" && self.advanced {
            ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 20.0), &tr("Scales"), 12.0, Font::Regular, t.muted);
        } else if m == "exl2" {
            ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 20.0), &tr("Bits per weight (target)"), 12.0, Font::Regular, t.muted);
        }
        y += 22.0;
        let names: Vec<String> = HQ_NAMES.iter().map(|x| tr(x)).collect();
        let mut changed = false;
        if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_50, Rect::new(inner.x, y, 2.0 * w + 8.0, 30.0), &names, self.hq_method) {
            self.hq_method = k;
            changed = true;
        }
        let opt = |v: &[&str]| v.iter().map(|x| if *x == "-1" { tr("per channel") } else { x.to_string() }).collect::<Vec<String>>();
        if int_method {
            if m != "awq" {
                if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_51, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &opt(&HQ_BITS), self.hq_bits) {
                    self.hq_bits = k;
                    changed = true;
                }
            }
            if self.advanced {
                if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_52, Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 30.0), &opt(&HQ_GROUPS), self.hq_group) {
                    self.hq_group = k;
                    changed = true;
                }
            }
        } else if m == "exl2" {
            let bpw: Vec<String> = HQ_BPW.iter().map(|x| x.to_string()).collect();
            if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_54, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &bpw, self.hq_bpw) {
                self.hq_bpw = k;
                changed = true;
            }
        } else if m == "fp8" && self.advanced {
            let fp8: Vec<String> = [mark("per channel"), mark("per tensor"), mark("128×128 blocks"), mark("blocks (transformers fp8)"), mark("E5M2, per channel")].iter().map(|x| tr(x)).collect();
            if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_53, Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w + 8.0, 30.0), &fp8, self.hq_fp8) {
                self.hq_fp8 = k;
                changed = true;
            }
        }
        y += 40.0;
        if self.advanced {
            if matches!(m, "gptq" | "rtn") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, 2.0 * w, 26.0), &tr("Symmetric"), &mut self.hq_sym) {
                    changed = true;
                }
                if m == "gptq" && act::checkbox(ui, "hf_options", Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 26.0), &tr("Act-order (desc_act)"), &mut self.hq_act) {
                    changed = true;
                }
                y += 34.0;
            }
            if !matches!(m, "smoothquant" | "exl2" | "quip#") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Hadamard rotation first (QuaRot / SpinQuant; Llama-style decoders)"), &mut self.hq_rot) {
                    changed = true;
                }
                y += 34.0;
            }
            if matches!(m, "gptq" | "awq") && !self.hq_rot {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Sequential calibration (each layer sees the quantised earlier ones; slower)"), &mut self.hq_seq) {
                    changed = true;
                }
                y += 34.0;
                if m == "gptq" && self.hq_seq {
                    if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Within each layer too: q/k/v, then o_proj, then gate/up, then down_proj (true_sequential)"), &mut self.hq_tseq) {
                        changed = true;
                    }
                    y += 34.0;
                }
            }
            if matches!(m, "nf4" | "fp4") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Double quantisation (absmax stored in 8 bits)"), &mut self.hq_dq) {
                    changed = true;
                }
                y += 34.0;
            }
        }
        let note = match m {
            "gptq" => tr("GPTQ: second-order error correction from activations on the built-in calibration text."),
            "awq" => tr("AWQ: activation-aware per-channel scales folded into the norms, then clipping; 4-bit with zero points."),
            "rtn" => tr("Round to nearest, no calibration: works for every family (vision, audio, encoders)."),
            "fp8" => tr("FP8: 8-bit floats with absmax scales; no calibration."),
            "w4a16" => tr("compressed-tensors pack-quantized: symmetric int4 or int8 weights per group, no calibration (vLLM's W4A16 / W8A16)."),
            "smoothquant" => tr("SmoothQuant: activation outliers moved into the weights using the calibration text, then int8 weights per channel (activations stay in float here)."),
            "hqq" => tr("HQQ: half-quadratic optimisation of zero points per group, no calibration; 1, 2, 3, 4 or 8 bits."),
            "exl2" => tr("EXL2: a measurement pass tries exllamav2's mixed-bit options on every attention and MLP block, then picks one per block to hit the target bits per weight; GPTQ with act-order inside. Writes measurement.json for reuse."),
            "quip#" => tr("QuIP#: random Hadamard rotations of weights and activations, then LDLQ rounding to the E8 lattice codebook (2 bits per weight). Slow; no fine-tuning stage."),
            _ => tr("bitsandbytes: no calibration; embeddings, norms and heads stay in full precision."),
        };
        let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 34.0), &note, 11.5, Font::Regular, t.muted);
        if changed {
            self.reset_output();
            self.plan = None;
        }
        y + h.max(17.0) + 10.0
    }

    /// The MLX half of the recipe: mode, bits, group, mlx-lm's mixed recipes, per-module rules.
    pub(super) fn draw_mlx_recipe(&mut self, ui: &mut Ui, inner: Rect, mut y: f32) -> f32 {
        let t = ui.theme.clone();
        let cols = if self.advanced { 4 } else { 2 };
        let w = (inner.w - (cols - 1) as f32 * 8.0) / cols as f32;
        let labels = [tr("Mode"), tr("Bits"), tr("Group size"), tr("Mixed recipe")];
        for (i, l) in labels.iter().take(cols).enumerate() {
            ui.label(Rect::new(inner.x + i as f32 * (w + 8.0), y, w, 20.0), l, 12.0, Font::Regular, t.muted);
        }
        y += 22.0;
        let opt = |v: &[&str]| v.iter().map(|x| if x.is_empty() { tr("none") } else { x.to_string() }).collect::<Vec<String>>();
        let affine = self.mlx_mode == 0;
        let mut changed = false;
        if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_40, Rect::new(inner.x, y, w, 30.0), &opt(&MLX_MODES), self.mlx_mode) {
            self.mlx_mode = k;
            changed = true;
        }
        if affine {
            if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_41, Rect::new(inner.x + w + 8.0, y, w, 30.0), &opt(&MLX_BITS), self.mlx_bits) {
                self.mlx_bits = k;
                changed = true;
            }
            if self.advanced {
                if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_42, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &opt(&MLX_GROUPS), self.mlx_group) {
                    self.mlx_group = k;
                    changed = true;
                }
                if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_43, Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 30.0), &opt(&MLX_MIXED), self.mlx_mixed) {
                    self.mlx_mixed = k;
                    changed = true;
                }
            }
        } else {
            let (g, b) = match self.mlx_mode {
                3 => (16, 4),
                2 => (32, 8),
                _ => (32, 4),
            };
            ui.label(Rect::new(inner.x + w + 8.0, y, (inner.w - w - 8.0).max(80.0), 30.0), &trf("{} bits, group {} (fixed by the format)", &[&b, &g]), 12.0, Font::Regular, t.ink2);
        }
        if changed {
            self.reset_output();
            self.plan = None;
        }
        y += 42.0;
        if !self.advanced {
            return y;
        }
        ui.label(Rect::new(inner.x, y, inner.w, 20.0), &tr("Per-module rules (Hugging Face names; bits or float)"), 12.0, Font::Medium, t.ink2);
        y += 24.0;
        let mut remove = None;
        for (i, (p, ty)) in self.mlx_overrides.iter().enumerate().take(6) {
            ui.label(Rect::new(inner.x, y, inner.w - 130.0, 24.0), p, 12.0, Font::Mono, t.ink);
            ui.label(Rect::new(inner.right() - 124.0, y, 70.0, 24.0), ty, 12.0, Font::Medium, t.series_strong);
            if act::button(ui, "mlx_options", Rect::new(inner.right() - 48.0, y, 48.0, 24.0), "×", ButtonKind::Ghost) {
                remove = Some(i);
            }
            y += 26.0;
        }
        if let Some(i) = remove {
            self.mlx_overrides.remove(i);
            self.plan = None;
        }
        let aw = ui.button_width(&tr("Add")).clamp(74.0, 110.0);
        let mut pat = self.new_pattern.clone();
        act::text_field(ui, "mlx_options", 0xC0_44, Rect::new(inner.x, y, inner.w - aw - 116.0, 30.0), &mut pat, "model.layers.*.mlp.down_proj");
        self.new_pattern = pat;
        if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_45, Rect::new(inner.right() - aw - 108.0, y, 100.0, 30.0), &opt(&MLX_TYPES), self.new_mlx_type) {
            self.new_mlx_type = k;
        }
        if act::button_enabled(ui, "mlx_options", Rect::new(inner.right() - aw, y, aw, 30.0), &tr("Add"), ButtonKind::Normal, !self.new_pattern.trim().is_empty()) {
            let p = self.new_pattern.trim().to_string();
            self.mlx_overrides.retain(|(q, _)| *q != p);
            self.mlx_overrides.push((p, MLX_TYPES[self.new_mlx_type].to_string()));
            self.new_pattern.clear();
            self.plan = None;
        }
        y + 44.0
    }
}

/// The page's one accent: every tab uses it, so colour is left to say something in the results.
pub(super) fn convert_tab_color(_tab: usize, dark: bool) -> Color {
    if dark {
        Color::hex(0x4e8eff)
    } else {
        Color::hex(0x2563eb)
    }
}

/// Bespoke pure-vector icon per Convert workspace tab.
pub(super) fn draw_convert_tab_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    let sw = 1.35;
    match idx {
        0 => {
            // Quantise: opposing compression arrows pressing inward on a weight bar.
            c.line(cx - 5.6 * k, cy, cx - 1.8 * k, cy, sw, col);
            c.polyline(&[(cx - 3.6 * k, cy - 2.2 * k), (cx - 1.6 * k, cy), (cx - 3.6 * k, cy + 2.2 * k)], sw, col);
            c.line(cx + 5.6 * k, cy, cx + 1.8 * k, cy, sw, col);
            c.polyline(&[(cx + 3.6 * k, cy - 2.2 * k), (cx + 1.6 * k, cy), (cx + 3.6 * k, cy + 2.2 * k)], sw, col);
            c.line(cx, cy - 4.6 * k, cx, cy + 4.6 * k, 1.4, col.with_alpha(0.75));
        }
        1 => {
            // Fidelity: twin overlapping distribution bell waves.
            c.polyline(&[(cx - 5.4 * k, cy + 3.4 * k), (cx - 2.4 * k, cy + 1.8 * k), (cx - 0.6 * k, cy - 3.8 * k), (cx + 1.8 * k, cy + 1.8 * k), (cx + 5.2 * k, cy + 3.4 * k)], sw, col);
            c.polyline(&[(cx - 4.4 * k, cy + 3.4 * k), (cx + 0.8 * k, cy - 2.2 * k), (cx + 5.4 * k, cy + 3.4 * k)], 1.15, col.with_alpha(0.55));
        }
        2 => {
            // Mixed precision: stepped vertical precision bars.
            let bw = 2.4 * k;
            let g = 1.6 * k;
            let x0 = cx - (bw * 3.0 + g * 2.0) * 0.5;
            let base = cy + 4.8 * k;
            for (i, &bh) in [4.2f32, 9.6, 6.8].iter().enumerate() {
                c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + g), base - bh * k, bw, bh * k), 0.9, col.with_alpha(0.55 + (i % 2) as f32 * 0.45));
            }
        }
        3 => {
            // Files: stacked cast/split sheets.
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 5.0 * k, 7.6 * k, 8.2 * k), 1.4, 1.2, col);
            c.polyline(&[(cx + 3.0 * k, cy - 2.6 * k), (cx + 4.8 * k, cy - 2.6 * k), (cx + 4.8 * k, cy + 5.2 * k), (cx - 2.2 * k, cy + 5.2 * k), (cx - 2.2 * k, cy + 3.4 * k)], 1.2, col.with_alpha(0.72));
        }
        4 => {
            // Merge: two branches converging into one output node.
            c.fill_circle(cx - 4.4 * k, cy - 3.6 * k, 1.6 * k, col);
            c.fill_circle(cx - 4.4 * k, cy + 3.6 * k, 1.6 * k, col.with_alpha(0.70));
            c.polyline(&[(cx - 3.0 * k, cy - 3.6 * k), (cx + 0.2 * k, cy), (cx + 4.6 * k, cy)], 1.3, col);
            c.polyline(&[(cx - 3.0 * k, cy + 3.6 * k), (cx + 0.2 * k, cy)], 1.3, col.with_alpha(0.70));
            c.fill_circle(cx + 4.6 * k, cy, 1.8 * k, col);
        }
        _ => {
            // LoRA: adapter bolt / low-rank matrix pair A×B.
            c.fill_round_rect(Rect::new(cx - 5.2 * k, cy - 4.4 * k, 3.2 * k, 8.8 * k), 1.0, col);
            c.fill_round_rect(Rect::new(cx - 0.6 * k, cy - 1.8 * k, 5.8 * k, 3.6 * k), 1.0, col.with_alpha(0.72));
        }
    }
}

/// Icon-equipped horizontal mode switcher bar for Convert (single-line, RTL-safe, capability-bound).
pub(super) fn draw_convert_mode_bar(ui: &mut Ui, r: Rect, active: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let subs = [
        tr("Compress models to GGUF, MLX, or Hugging Face quantised formats"),
        tr("Compare quantised vs original token distributions (KL, top-1, PPL)"),
        tr("Upgrade sensitive tensors individually for hybrid precision"),
        tr("Cast dtypes (BF16/F16/F32), split shards & edit metadata"),
        tr("Blend two or more models with Linear, SLERP, TIES or DARE"),
        tr("Merge, extract, or resize PEFT LoRA adapters"),
    ];
    let items: Vec<(String, String, Color, f32)> = TABS
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let lbl = tr(name);
            let col = convert_tab_color(i, t.dark);
            let w = (ui.text_width(&lbl, 12.0, Font::Bold) + 42.0).max(98.0);
            (lbl, subs[i].clone(), col, w)
        })
        .collect();
    let total_w: f32 = items.iter().map(|it| it.3).sum::<f32>() + (items.len().saturating_sub(1)) as f32 * 8.0;
    let mut picked = None;
    modeldive_ui::audit::bind("tab");
    crate::components::hstrip(ui, id("convert-mode-tabs"), r, total_w, t.page, |ui, sr, sx| {
        let mut ox = 0.0f32;
        for (i, (lbl, sub, col, w)) in items.iter().enumerate() {
            let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 34.0);
            let on = i == active;
            let hov = ui.hover(cr);
            ui.canvas.fill_round_rect(
                cr,
                9.0,
                if on { col.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else if hov { t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 }) } else { t.surface },
            );
            ui.canvas.stroke_round_rect(
                cr,
                9.0,
                if on { 1.35 } else { 1.0 },
                if on { col.with_alpha(0.78) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.70) },
            );
            let ic = ui.at(cr, 10.0, 16.0, cr.y + 9.0, 16.0);
            draw_convert_tab_icon(ui.canvas, ic, i, if on || hov { *col } else { t.muted });
            ui.label(
                ui.at(cr, 31.0, (cr.w - 38.0).max(24.0), cr.y + 8.0, 18.0),
                lbl,
                12.0,
                if on { Font::Bold } else { Font::Medium },
                if on { *col } else if hov { t.ink } else { t.ink2 },
            );
            if hov {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(cr, sub.clone());
            }
            if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, cr, lbl, on) {
                picked = Some(i);
            }
            ox += *w + 8.0;
        }
    });
    picked
}

