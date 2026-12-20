//! Live CellGemma mode: real-time visualization of Google DeepMind's CellGemma
//! (`google/cellgemma-e4b`) single-cell perturbation pipeline.
//!
//! Layout mirrors the CellGemma biological workflow:
//! - Left column: interactive Cellular Context (`Clinical TME`, `Primary Cells`, `Cell Lines`) and
//!   Perturbation Type (`Chemical`, `Cytokines`, `Clinical`, `Genetic`) cards, perturbation /
//!   SMILES input, optional Stage 2 `ExpressionDecoder` selector, and `Predict` trigger.
//! - Center: glowing CellGemma orb driven by live Gemma 4 E4B residual stream norms, connected by
//!   animated particle spline fibers, displaying `Cell Response − Mean = Residual Response` and
//!   the live streamed `+GENE` / `−GENE` residual tokens.
//! - Right column: three live biological readouts updated token-by-token:
//!   1. **Diff. Expression** (volcano: residual LFC vs. token confidence `−ln(1 − p)`)
//!   2. **Perturbation Effects** (gene × effect matrix heatmap)
//!   3. **Gene Token Shifts** (ranked Stage 1 / decoder shifts & probabilities, or true **Obs. vs. Pred.** when observed ground truth is loaded)

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use modeldive_core::{obj, Json};
use modeldive_engine::bio_cellgemma::{
    self, CellContext, CellPrediction, CellQuery, ExpressionDecoder, PerturbKind,
};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use crate::lang::{mark, tr, tr_dyn, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};

const _CELL_LABELS: [&str; 10] = [
    mark("Clinical TME"),
    mark("Patient tumors"),
    mark("Primary Cells"),
    mark("Human primary"),
    mark("Cell Lines"),
    mark("Cancer lines"),
    mark("Chemical"),
    mark("Cytokines"),
    mark("Clinical"),
    mark("Genetic"),
];

const INK: u32 = 0xe9e7e0;
const MUTED: u32 = 0x8a8c9e;
const BLUE: u32 = 0x5088ff;
const CYAN: u32 = 0x42d9cf;
const CORAL: u32 = 0xf0785a;
const VIOLET: u32 = 0x8e72f6;
const GOLD: u32 = 0xf2cf58;

fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

fn white(a: f32) -> Color {
    modeldive_ui::scene::glow(a)
}

/// Interactive state for the Live CellGemma stage.
pub struct LiveCell {
    pub query: CellQuery,
    pub available_decoders: Vec<String>,
    pub selected_decoder: Option<usize>,
    decoder_loaded: Option<(String, ExpressionDecoder)>,
    decoder_error: Option<String>,
    model_folder: Option<std::path::PathBuf>,
    pub auto_activated: bool,
    pub last_prediction: CellPrediction,
    /// Optional real observed post-perturbation expression `(gene, observed_expression)` when
    /// ground truth has been loaded. When `None`, panel 3 displays Stage 1 / decoder token shifts
    /// without fabricating an `Obs. vs. Pred.` correlation.
    pub observed: Option<Vec<(String, f32)>>,
    cached_key: Option<u64>,
}

impl Default for LiveCell {
    fn default() -> Self {
        let query = CellQuery::default();
        let pred = bio_cellgemma::parse_residual_stream(&[], &query);
        LiveCell {
            query,
            available_decoders: Vec::new(),
            selected_decoder: None,
            decoder_loaded: None,
            decoder_error: None,
            model_folder: None,
            auto_activated: false,
            last_prediction: pred,
            observed: None,
            cached_key: None,
        }
    }
}

/// Action returned by [`LiveCell::draw`] when the user clicks `Predict` or edits inputs.
pub enum CellAction {
    None,
    RunPrompt(String),
}

impl LiveCell {
    /// Sync discovered decoders when a new model folder opens.
    pub fn sync_model(&mut self, folder: &Path, decoders: &[String]) {
        if self.model_folder.as_deref() == Some(folder) && self.available_decoders == decoders {
            return;
        }
        self.model_folder = Some(folder.to_path_buf());
        self.available_decoders = decoders.to_vec();
        self.selected_decoder = None;
        self.decoder_loaded = None;
        self.decoder_error = None;
        self.cached_key = None;
    }

    pub fn select_preset(&mut self, ctx: CellContext, kind: PerturbKind) {
        self.query = CellQuery::preset(ctx, kind);
        self.cached_key = None;
    }

    pub fn select_decoder_by_name(&mut self, name: Option<&str>) -> Result<String, String> {
        let Some(name) = name.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none")) else {
            self.selected_decoder = None;
            self.decoder_loaded = None;
            self.decoder_error = None;
            self.cached_key = None;
            return Ok("Stage 1 only".into());
        };
        let Some(idx) = self.available_decoders.iter().position(|d| d.eq_ignore_ascii_case(name)) else {
            return Err(format!("unknown ExpressionDecoder '{name}' (available: {})", self.available_decoders.join(", ")));
        };
        self.load_decoder(idx)?;
        Ok(self.available_decoders[idx].clone())
    }

    fn load_decoder(&mut self, idx: usize) -> Result<(), String> {
        let name = self.available_decoders.get(idx).cloned().ok_or("decoder index out of range")?;
        if self.decoder_loaded.as_ref().is_some_and(|(n, _)| n == &name) {
            self.selected_decoder = Some(idx);
            self.decoder_error = None;
            return Ok(());
        }
        let folder = self.model_folder.as_ref().ok_or("no model folder open")?;
        match ExpressionDecoder::open(&folder.join("decoders").join(&name)) {
            Ok(dec) => {
                self.decoder_loaded = Some((name, dec));
                self.selected_decoder = Some(idx);
                self.decoder_error = None;
                self.cached_key = None;
                Ok(())
            }
            Err(e) => {
                self.decoder_error = Some(e.clone());
                Err(e)
            }
        }
    }

    /// Recompute live residual prediction from the streamed generated tokens `(text, prob)`.
    pub fn update(&mut self, generated: &[(String, f32)], shown: usize) {
        let n = shown.min(generated.len());
        let mut h = DefaultHasher::new();
        n.hash(&mut h);
        (self.query.context as u8).hash(&mut h);
        self.query.context_detail.hash(&mut h);
        (self.query.perturb_kind as u8).hash(&mut h);
        self.query.perturbation.hash(&mut h);
        self.query.smiles_or_target.hash(&mut h);
        self.selected_decoder.hash(&mut h);
        for (tok, prob) in &generated[..n] {
            tok.hash(&mut h);
            prob.to_bits().hash(&mut h);
        }
        let key = h.finish();
        if self.cached_key == Some(key) {
            return;
        }
        self.cached_key = Some(key);
        let stage1 = bio_cellgemma::parse_residual_stream(&generated[..n], &self.query);
        self.last_prediction = match &self.decoder_loaded {
            Some((_, dec)) if self.selected_decoder.is_some() => dec.decode(&stage1, &self.query),
            _ => stage1,
        };
    }

    pub fn data(&self) -> Json {
        obj! {
            "context" => self.query.context.key(),
            "perturb_kind" => self.query.perturb_kind.key(),
            "perturbation" => self.query.perturbation.as_str(),
            "decoders" => Json::Array(self.available_decoders.iter().map(|d| Json::from(d.as_str())).collect()),
            "selected_decoder" => self.selected_decoder.and_then(|i| self.available_decoders.get(i)).map(|s| Json::from(s.as_str())).unwrap_or(Json::Null),
            "has_observed" => self.observed.is_some(),
            "prediction" => self.last_prediction.to_json(),
        }
    }

    pub fn context_text(&self) -> String {
        let top: Vec<String> = self
            .last_prediction
            .effects
            .iter()
            .take(8)
            .map(|e| format!("{}{} (resid {:+.2}, pred {:+.2}, prob {:.0}%)", if e.residual_lfc >= 0.0 { "+" } else { "−" }, e.gene, e.residual_lfc, e.predicted_lfc, e.confidence * 100.0))
            .collect();
        let obs_note = match self.observed.as_deref().and_then(|o| observed_correlation(&self.last_prediction, o)) {
            Some((r, r2, n)) => format!("Obs vs Pred ({n} genes) r={r:.2} (R²={r2:.2})"),
            None => "no observed ground truth loaded".into(),
        };
        format!(
            "CellGemma Live mode · context {} ({}) · perturbation [{}] {} · up {} / down {} · {}. Top effects: {}.",
            self.query.context.title(),
            self.query.context_detail,
            self.query.perturb_kind.title(),
            self.query.perturbation,
            self.last_prediction.up_count,
            self.last_prediction.down_count,
            obs_note,
            top.join(", ")
        )
    }

    /// Render the interactive CellGemma pipeline on the Live stage.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        ui: &mut Ui,
        r: Rect,
        t: f64,
        model_label: &str,
        streaming: bool,
        stream_norm: f32,
        generated: &[(String, f32)],
        shown: usize,
    ) -> CellAction {
        self.update(generated, shown);
        let mut action = CellAction::None;

        // Leave breathing room below LiveView's top-right mode/panels chips.
        let inner = r.pad(14.0, 56.0, 14.0, 26.0);
        if inner.w < 320.0 || inner.h < 180.0 {
            return action;
        }

        let left_w = (inner.w * 0.25).clamp(175.0, 240.0);
        let right_w = (inner.w * 0.34).clamp(210.0, 340.0);
        let center_w = (inner.w - left_w - right_w).max(160.0);

        let left = Rect::new(inner.x, inner.y, left_w, inner.h);
        let center = Rect::new(left.right(), inner.y, center_w, inner.h);
        let right = Rect::new(center.right(), inner.y, right_w, inner.h);

        let orb_cx = center.x + center.w * 0.5;
        let orb_cy = center.y + center.h * 0.45;
        let orb_r = (center.w.min(center.h) * 0.23).clamp(38.0, 78.0);

        // ---- Left column: Cellular Context + Perturbation Type cards ----
        let th = ui.theme.clone();
        let mut ly = left.y;
        ui.label(Rect::new(left.x, ly, left.w, 14.0), &tr("CELLULAR CONTEXT"), 9.5, Font::Bold, th.muted);
        ly += 18.0;

        let card_gap = 6.0;
        let avail_h = (left.h - 118.0).max(160.0);
        let card_h = ((avail_h - 6.0 * card_gap) / 7.0).clamp(28.0, 44.0);

        let mut ctx_anchors: Vec<(f32, f32, bool)> = Vec::new();
        for ctx_kind in CellContext::ALL {
            let cr = Rect::new(left.x, ly, left.w, card_h);
            let active = self.query.context == ctx_kind;
            let hov = ui.hover(cr);
            let bg = if active { c(CORAL).with_alpha(if th.dark { 0.22 } else { 0.14 }) } else if hov { th.wash } else { th.surface };
            let border = if active { c(CORAL).with_alpha(0.85) } else { th.border };
            ui.canvas.fill_round_rect(cr, 7.0, bg);
            if active || th.high_contrast {
                ui.canvas.stroke_round_rect(cr, 7.0, if active { 1.5 } else { 1.0 }, border);
            }
            ui.label(Rect::new(cr.x + 10.0, cr.y + 4.0, cr.w - 16.0, 15.0), &tr_dyn(ctx_kind.title()), 11.0, Font::Bold, if active { th.ink } else { th.ink2 });
            if card_h >= 34.0 {
                ui.label(Rect::new(cr.x + 10.0, cr.y + 19.0, cr.w - 16.0, 13.0), &tr_dyn(ctx_kind.subtitle()), 9.5, Font::Regular, th.muted);
            }
            if hov {
                ui.set_cursor(Cursor::Hand);
            }
            if ui.clicked(cr) {
                let kind = self.query.perturb_kind;
                self.select_preset(ctx_kind, kind);
            }
            ctx_anchors.push((cr.right(), cr.y + cr.h * 0.5, active));
            ly += card_h + card_gap;
        }

        ly += 8.0;
        ui.label(Rect::new(left.x, ly, left.w, 14.0), &tr("PERTURBATION TYPE"), 9.5, Font::Bold, th.muted);
        ly += 18.0;

        let mut pert_anchors: Vec<(f32, f32, bool)> = Vec::new();
        for pk in PerturbKind::ALL {
            let cr = Rect::new(left.x, ly, left.w, card_h);
            let active = self.query.perturb_kind == pk;
            let hov = ui.hover(cr);
            let bg = if active { c(CORAL).with_alpha(if th.dark { 0.22 } else { 0.14 }) } else if hov { th.wash } else { th.surface };
            let border = if active { c(CORAL).with_alpha(0.85) } else { th.border };
            ui.canvas.fill_round_rect(cr, 7.0, bg);
            if active || th.high_contrast {
                ui.canvas.stroke_round_rect(cr, 7.0, if active { 1.5 } else { 1.0 }, border);
            }
            ui.label(Rect::new(cr.x + 10.0, cr.y + 4.0, cr.w - 16.0, 15.0), &tr_dyn(pk.title()), 11.0, Font::Bold, if active { th.ink } else { th.ink2 });
            if card_h >= 34.0 {
                ui.label(Rect::new(cr.x + 10.0, cr.y + 19.0, cr.w - 16.0, 13.0), pk.example(), 9.5, Font::Regular, th.muted);
            }
            if hov {
                ui.set_cursor(Cursor::Hand);
            }
            if ui.clicked(cr) {
                let ctx_k = self.query.context;
                self.select_preset(ctx_k, pk);
            }
            pert_anchors.push((cr.right(), cr.y + cr.h * 0.5, active));
            ly += card_h + card_gap;
        }

        // Perturbation name / SMILES input + Predict button + optional Stage 2 Decoder cycle button.
        let ctl_y = (ly + 4.0).min(left.bottom() - 56.0);
        let pred_l = tr("Predict");
        let pred_w = (ui.button_width(&pred_l)).min(left.w * 0.44);
        let entered = crate::components::act::text_field(
            ui,
            "cell",
            id("cellgemma-pert"),
            Rect::new(left.x, ctl_y, (left.w - pred_w - 6.0).max(60.0), 26.0),
            &mut self.query.perturbation,
            &tr("Drug, cytokine or gene"),
        );
        if crate::components::act::button(ui, "cell", Rect::new(left.right() - pred_w, ctl_y, pred_w, 26.0), &pred_l, ButtonKind::Primary) || entered {
            action = CellAction::RunPrompt(self.query.format_prompt());
        }
        if !self.available_decoders.is_empty() {
            let dec_label = match self.selected_decoder.and_then(|i| self.available_decoders.get(i)) {
                Some(d) => trf("Decoder: {}", &[d]),
                None => tr("Decoder: Stage 1 only"),
            };
            let dr = Rect::new(left.x, ctl_y + 30.0, left.w, 22.0);
            if crate::components::act::button(ui, "cell", dr, &dec_label, ButtonKind::Ghost) {
                let next = match self.selected_decoder {
                    None => Some(0),
                    Some(i) if i + 1 < self.available_decoders.len() => Some(i + 1),
                    Some(_) => None,
                };
                match next {
                    Some(i) => {
                        let _ = self.load_decoder(i);
                    }
                    None => {
                        self.selected_decoder = None;
                        self.decoder_loaded = None;
                        self.cached_key = None;
                    }
                }
            }
        } else if let Some(err) = &self.decoder_error {
            ui.label(Rect::new(left.x, ctl_y + 30.0, left.w, 16.0), err, 9.5, Font::Mono, c(CORAL));
        }

        // ---- Right column: 3 biological readout cards ----
        let panel_gap = 10.0;
        let panel_h = ((right.h - 2.0 * panel_gap) / 3.0).max(62.0);
        let p_diff = Rect::new(right.x, right.y, right.w, panel_h);
        let p_heat = Rect::new(right.x, p_diff.bottom() + panel_gap, right.w, panel_h);
        let p_obs = Rect::new(right.x, p_heat.bottom() + panel_gap, right.w, (right.bottom() - p_heat.bottom() - panel_gap).max(62.0));

        // ---- Animated spline fibers & flowing particles (left → orb → right) ----
        let speed = if streaming { 1.4 } else { 0.45 };
        for &(sx, sy, active) in ctx_anchors.iter().chain(pert_anchors.iter()) {
            draw_fiber(ui, (sx + 2.0, sy), (orb_cx - orb_r * 0.92, orb_cy), active, t * speed, c(BLUE), c(CYAN));
        }
        for pr in [p_diff, p_heat, p_obs] {
            draw_fiber(ui, (orb_cx + orb_r * 0.92, orb_cy), (pr.x - 2.0, pr.y + pr.h * 0.5), true, t * speed + 0.3, c(BLUE), c(CYAN));
        }

        // ---- Center: Glowing CellGemma Orb + Residual Response formula ----
        draw_cell_orb(ui, orb_cx, orb_cy, orb_r, t, streaming, stream_norm, model_label);

        let eq_y = orb_cy + orb_r + 18.0;
        let eq_pre = format!("{} ", tr("Cell Response − Mean ="));
        let eq_hi = tr("Residual Response");
        let w_pre = ui.text_width(&eq_pre, 11.5, Font::Regular);
        let w_hi = ui.text_width(&eq_hi, 11.5, Font::Bold);
        let eq_x = (orb_cx - (w_pre + w_hi) * 0.5).max(center.x + 4.0);
        ui.label(Rect::new(eq_x, eq_y, w_pre + 4.0, 16.0), &eq_pre, 11.5, Font::Regular, c(MUTED));
        ui.label(Rect::new(eq_x + w_pre, eq_y, w_hi + 8.0, 16.0), &eq_hi, 11.5, Font::Bold, c(CYAN));

        // Streamed residual gene chips beneath the equation.
        let chip_y = eq_y + 24.0;
        if chip_y + 20.0 < center.bottom() {
            let mut cx = center.x + 12.0;
            let mut cy = chip_y;
            for eff in self.last_prediction.effects.iter().take(8) {
                let lfc = if eff.residual_lfc.abs() > 1e-4 { eff.residual_lfc } else { eff.predicted_lfc };
                let tag = format!("{}{} {:+.2}", if lfc >= 0.0 { "+" } else { "−" }, eff.gene, lfc);
                let tw = ui.text_width(&tag, 9.5, Font::Mono) + 14.0;
                if cx + tw > center.right() - 8.0 {
                    cx = center.x + 12.0;
                    cy += 22.0;
                    if cy + 18.0 > center.bottom() {
                        break;
                    }
                }
                let col = if lfc >= 0.0 { c(CYAN) } else { c(CORAL) };
                let cr = Rect::new(cx, cy, tw, 18.0);
                ui.canvas.fill_round_rect(cr, 5.0, col.with_alpha(0.16));
                ui.canvas.stroke_round_rect(cr, 5.0, 1.0, col.with_alpha(0.60));
                ui.label_center(cr, &tag, 9.5, Font::Mono, c(INK));
                cx += tw + 5.0;
            }
        }

        // ---- Draw the 3 right biological readout panels ----
        draw_diff_expression(ui, p_diff, &self.last_prediction);
        draw_perturbation_heatmap(ui, p_heat, &self.last_prediction);
        draw_obs_vs_pred(ui, p_obs, &self.last_prediction, self.observed.as_deref());

        action
    }

    /// 3-D / WebXR walk-inside scene of the live CellGemma perturbation pipeline.
    pub fn xr_scene(&self, model: &str) -> Scene {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        // Central CellGemma orb.
        nodes.push(
            Node::sphere("cellgemma_core", "core", [0.0, 1.45, -0.8], 0.18, [80, 136, 255])
                .alpha(0.82)
                .label("CellGemma")
                .info(format!("{model} · Cell Response − Mean = Residual Response")),
        );
        // Input Context & Perturbation beacons on the left.
        for (i, ctx_k) in CellContext::ALL.iter().enumerate() {
            let active = self.query.context == *ctx_k;
            let id = format!("ctx_{i}");
            let y = 1.75 - i as f32 * 0.22;
            nodes.push(
                Node::cube(id.clone(), "context", [-0.95, y, -0.8], [0.16, 0.06, 0.04], if active { [240, 120, 90] } else { [90, 100, 125] })
                    .label(ctx_k.title())
                    .info(ctx_k.subtitle()),
            );
            edges.push(Edge::new(format!("e_ctx_{i}"), id, "cellgemma_core", if active { 2.2 } else { 0.5 }, if active { [66, 217, 207] } else { [80, 96, 130] }));
        }
        for (i, pk) in PerturbKind::ALL.iter().enumerate() {
            let active = self.query.perturb_kind == *pk;
            let id = format!("pert_{i}");
            let y = 1.12 - i as f32 * 0.18;
            nodes.push(
                Node::cube(id.clone(), "perturbation", [-0.95, y, -0.8], [0.16, 0.06, 0.04], if active { [240, 120, 90] } else { [90, 100, 125] })
                    .label(pk.title())
                    .info(pk.example()),
            );
            edges.push(Edge::new(format!("e_pert_{i}"), id, "cellgemma_core", if active { 2.2 } else { 0.5 }, if active { [66, 217, 207] } else { [80, 96, 130] }));
        }
        // Output gene residual constellation on the right.
        for (i, eff) in self.last_prediction.effects.iter().take(24).enumerate() {
            let id = format!("gene_{i}");
            let x = 0.65 + (eff.residual_lfc.clamp(-2.0, 2.0) * 0.22);
            let y = 0.95 + (eff.confidence.clamp(0.0, 1.0) * 0.85);
            let z = -1.25 + (i as f32 / 24.0) * 0.9;
            let col = if eff.residual_lfc >= 0.0 { [66, 217, 207] } else { [240, 120, 90] };
            let rad = 0.018 + eff.residual_lfc.abs().min(2.0) * 0.014;
            nodes.push(
                Node::sphere(id.clone(), "gene", [x, y, z], rad, col)
                    .label(format!("{}{}", if eff.residual_lfc >= 0.0 { "+" } else { "−" }, eff.gene))
                    .pick(Pick { token: Some(eff.step), ..Default::default() })
                    .info(format!("{} · residual {:+.2} · mean {:+.2} · pred {:+.2} · conf {:.0}%", eff.gene, eff.residual_lfc, eff.mean_lfc, eff.predicted_lfc, eff.confidence * 100.0)),
            );
            edges.push(Edge::new(format!("e_gene_{i}"), "cellgemma_core", id, 0.4 + eff.residual_lfc.abs().min(1.5) * 0.6, col));
        }
        Scene {
            source: model.into(),
            style: "world".into(),
            title: format!("CellGemma · {}", self.query.perturbation),
            family: "cellgemma".into(),
            nodes,
            edges,
            timeline: None,
        }
    }
}

fn draw_fiber(ui: &mut Ui, from: (f32, f32), to: (f32, f32), active: bool, phase: f64, col_a: Color, col_b: Color) {
    const SEG: usize = 18;
    let dx = to.0 - from.0;
    let p0 = from;
    let p1 = (from.0 + dx * 0.45, from.1);
    let p2 = (to.0 - dx * 0.45, to.1);
    let p3 = to;
    let bez = |u: f32| -> (f32, f32) {
        let m = 1.0 - u;
        let (m2, u2) = (m * m, u * u);
        let (m3, u3) = (m2 * m, u2 * u);
        (
            m3 * p0.0 + 3.0 * m2 * u * p1.0 + 3.0 * m * u2 * p2.0 + u3 * p3.0,
            m3 * p0.1 + 3.0 * m2 * u * p1.1 + 3.0 * m * u2 * p2.1 + u3 * p3.1,
        )
    };
    let pts: Vec<(f32, f32)> = (0..=SEG).map(|i| bez(i as f32 / SEG as f32)).collect();
    let line_col = if active { col_a.mix(col_b, 0.5).with_alpha(0.55) } else { white(0.11) };
    ui.canvas.polyline(&pts, if active { 1.6 } else { 1.0 }, line_col);
    if active {
        for k in 0..4 {
            let u = ((phase as f32 * 0.35 + k as f32 * 0.25) % 1.0 + 1.0) % 1.0;
            let (px, py) = bez(u);
            let pcol = col_a.mix(col_b, u);
            ui.canvas.fill_circle(px, py, 3.6, pcol.with_alpha(0.28));
            ui.canvas.fill_circle(px, py, 1.8, pcol.mix(Color::WHITE, 0.45));
        }
    }
}

fn draw_cell_orb(ui: &mut Ui, cx: f32, cy: f32, r: f32, t: f64, streaming: bool, norm: f32, model_label: &str) {
    let pulse = 1.0 + 0.045 * (t as f32 * if streaming { 4.2 } else { 1.6 }).sin() + (norm.min(50.0) / 50.0) * 0.06;
    let rr = r * pulse;
    // Layered outer aura.
    for &(scale, alpha, hex) in &[
        (1.62, 0.06, VIOLET),
        (1.40, 0.11, BLUE),
        (1.20, 0.18, BLUE),
        (1.06, 0.26, CYAN),
    ] {
        ui.canvas.fill_circle(cx, cy, rr * scale, c(hex).with_alpha(alpha));
    }
    // Translucent biological membrane body.
    ui.canvas.fill_circle(cx, cy, rr, c(BLUE).mix(c(VIOLET), 0.25).with_alpha(0.88));
    ui.canvas.fill_circle(cx - rr * 0.14, cy - rr * 0.16, rr * 0.72, c(BLUE).mix(c(CYAN), 0.40).with_alpha(0.55));
    ui.canvas.fill_circle(cx - rr * 0.28, cy - rr * 0.30, rr * 0.32, Color::WHITE.with_alpha(0.24));
    ui.canvas.stroke_circle(cx, cy, rr, 1.8, c(CYAN).mix(Color::WHITE, 0.5).with_alpha(0.75));
    // Core title.
    ui.label_center(Rect::new(cx - rr, cy - 14.0, rr * 2.0, 20.0), "CellGemma", 16.0, Font::Bold, Color::WHITE);
    let sub: String = model_label.chars().take(18).collect();
    ui.label_center(Rect::new(cx - rr, cy + 8.0, rr * 2.0, 14.0), &sub, 9.5, Font::Mono, Color::WHITE.with_alpha(0.78));
}

fn draw_panel_shell(ui: &mut Ui, r: Rect, title: &str, right_tag: &str) -> Rect {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 8.0, t.surface);
    if t.high_contrast {
        ui.canvas.stroke_round_rect(r, 8.0, 1.0, t.border);
    }
    ui.label(Rect::new(r.x + 10.0, r.y + 6.0, r.w * 0.65, 16.0), title, 11.0, Font::Bold, t.ink);
    if !right_tag.is_empty() {
        ui.label_right(Rect::new(r.x, r.y + 6.0, r.w - 10.0, 16.0), right_tag, 9.5, Font::Mono, t.series_strong);
    }
    r.pad(10.0, 26.0, 10.0, 8.0)
}

/// Panel 1: Differential Expression volcano scatter (X = residual LFC, Y = token confidence −ln(1 − p)).
/// Y depends strictly on token confidence and never mixes X (`lfc`) into Y.
fn draw_diff_expression(ui: &mut Ui, r: Rect, pred: &CellPrediction) {
    let tag = format!("+{} / −{}", pred.up_count, pred.down_count);
    let inner = draw_panel_shell(ui, r, &tr("Diff. Expression"), &tag);
    if inner.w < 20.0 || inner.h < 20.0 {
        return;
    }
    let mid_x = inner.x + inner.w * 0.5;
    ui.canvas.line(mid_x, inner.y, mid_x, inner.bottom(), 1.0, white(0.14));
    ui.canvas.line(inner.x, inner.bottom(), inner.right(), inner.bottom(), 1.0, white(0.14));
    let max_lfc = pred.effects.iter().map(|e| e.residual_lfc.abs().max(e.predicted_lfc.abs())).fold(1.8f32, f32::max);
    let neg_log = |conf: f32| (-(1.0 - conf.clamp(0.01, 0.999)).ln()).clamp(0.0, 6.9);
    let max_y = pred.effects.iter().map(|e| neg_log(e.confidence)).fold(3.0f32, f32::max);
    let mouse = ui.input.mouse;
    let mut placed: Vec<(f32, f32)> = Vec::new();
    for (k, e) in pred.effects.iter().enumerate() {
        let lfc = if e.residual_lfc.abs() > 1e-4 { e.residual_lfc } else { e.predicted_lfc };
        let conf_score = neg_log(e.confidence);
        let y_frac = (conf_score / max_y).clamp(0.04, 0.96);
        let px = mid_x + (lfc / max_lfc) * (inner.w * 0.43);
        let py = inner.bottom() - 6.0 - y_frac * (inner.h - 18.0);
        let col = if lfc >= 0.0 { c(CYAN) } else { c(CORAL) };
        ui.canvas.fill_circle(px, py, 5.2, col.with_alpha(0.24));
        ui.canvas.fill_circle(px, py, 2.9, col);
        if k < 6 {
            let tw = ui.text_width(&e.gene, 8.5, Font::Mono) + 4.0;
            let lx = if lfc >= 0.0 {
                (px + 5.0).min(inner.right() - tw)
            } else {
                (px - tw - 4.0).max(inner.x + 2.0)
            };
            let mut ly = (py - 6.0).clamp(inner.y, (inner.bottom() - 12.0).max(inner.y));
            if placed.iter().any(|&(ox, oy)| (ox - lx).abs() < 42.0 && (oy - ly).abs() < 12.0) {
                ly = (ly + 12.0).min((inner.bottom() - 12.0).max(inner.y));
            }
            if !placed.iter().any(|&(ox, oy)| (ox - lx).abs() < 42.0 && (oy - ly).abs() < 11.0) {
                ui.label(Rect::new(lx, ly, tw + 4.0, 12.0), &e.gene, 8.5, Font::Mono, c(INK).with_alpha(0.88));
                placed.push((lx, ly));
            }
        }
        if (mouse.0 - px).hypot(mouse.1 - py) < 7.0 {
            ui.tip_here(format!("{} · residual {:+.2} · pred {:+.2} · conf {:.0}% (−ln(1−p)={:.2})", e.gene, e.residual_lfc, e.predicted_lfc, e.confidence * 100.0, conf_score));
        }
    }
}

/// Panel 2: Perturbation Effects diverging heatmap (genes × [Base, Mean, Resid, Pred, Conf]).
fn draw_perturbation_heatmap(ui: &mut Ui, r: Rect, pred: &CellPrediction) {
    let tag = pred.decoder_used.as_deref().unwrap_or("Stage 1");
    let inner = draw_panel_shell(ui, r, &tr("Perturbation Effects"), tag);
    if inner.w < 40.0 || inner.h < 24.0 {
        return;
    }
    let cols_hdr = ["Base", "Mean", "Resid", "Pred", "Conf"];
    let lab_w = 54.0f32;
    let grid_x = inner.x + lab_w;
    let grid_w = (inner.w - lab_w).max(40.0);
    let cw = grid_w / cols_hdr.len() as f32;
    for (j, h) in cols_hdr.iter().enumerate() {
        ui.label_center(Rect::new(grid_x + j as f32 * cw, inner.y, cw, 12.0), h, 8.0, Font::Mono, c(MUTED));
    }
    let body_y = inner.y + 14.0;
    let rows = pred.effects.len().min(((inner.h - 14.0) / 13.0).floor().max(1.0) as usize).min(8);
    if rows == 0 {
        return;
    }
    let rh = (inner.bottom() - body_y) / rows as f32;
    for (i, e) in pred.effects.iter().take(rows).enumerate() {
        let y = body_y + i as f32 * rh;
        ui.label(Rect::new(inner.x, y, lab_w - 4.0, rh), &e.gene, 8.5, Font::Mono, c(INK).with_alpha(0.85));
        let vals = [
            (e.baseline / 6.5).clamp(0.0, 1.0),
            (e.mean_lfc / 1.5).clamp(-1.0, 1.0),
            (e.residual_lfc / 1.5).clamp(-1.0, 1.0),
            (e.predicted_lfc / 2.0).clamp(-1.0, 1.0),
            e.confidence.clamp(0.0, 1.0),
        ];
        for (j, &v) in vals.iter().enumerate() {
            let cell = Rect::new(grid_x + j as f32 * cw + 1.0, y + 1.0, (cw - 2.0).max(2.0), (rh - 2.0).max(2.0));
            let col = if j == 0 || j == 4 {
                ui.theme.inset.mix(c(BLUE), v)
            } else if v >= 0.0 {
                ui.theme.inset.mix(c(CYAN), v)
            } else {
                ui.theme.inset.mix(c(CORAL), -v)
            };
            ui.canvas.fill_round_rect(cell, 2.0, col);
            if ui.hover(cell) {
                ui.tip_here(format!("{} · Base {:.2} · Mean {:+.2} · Resid {:+.2} · Pred {:+.2}", e.gene, e.baseline, e.mean_lfc, e.residual_lfc, e.predicted_lfc));
            }
        }
    }
}

/// Pearson `r` and `R²` between real loaded observed expression and predicted expression.
/// Returns `None` when fewer than two overlapping genes exist.
fn observed_correlation(pred: &CellPrediction, observed: &[(String, f32)]) -> Option<(f32, f32, usize)> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for e in &pred.effects {
        if let Some((_, obs_val)) = observed.iter().find(|(g, _)| g.eq_ignore_ascii_case(&e.gene)) {
            xs.push(*obs_val);
            ys.push((e.baseline + e.predicted_lfc).max(0.0));
        }
    }
    let n = xs.len();
    if n < 2 {
        return None;
    }
    let mx = xs.iter().sum::<f32>() / n as f32;
    let my = ys.iter().sum::<f32>() / n as f32;
    let (mut num, mut dx, mut dy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let a = (xs[i] - mx) as f64;
        let b = (ys[i] - my) as f64;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    if dx * dy < 1e-12 {
        return None;
    }
    let r = (num / (dx * dy).sqrt()).clamp(-1.0, 1.0) as f32;
    Some((r, r * r, n))
}

/// Panel 3: True `Obs. vs. Pred.` scatter ONLY when real observed ground-truth data is loaded;
/// otherwise shows honest Stage 1 / decoder gene token shifts and token probabilities without
/// fabricating a correlation against baseline+mean.
fn draw_obs_vs_pred(ui: &mut Ui, r: Rect, pred: &CellPrediction, observed: Option<&[(String, f32)]>) {
    if let Some(obs_data) = observed {
        let corr = observed_correlation(pred, obs_data);
        let tag = match corr {
            Some((r_val, r2, _)) => format!("r={r_val:.2} · R²={r2:.2}"),
            None => tr("n < 2"),
        };
        let inner = draw_panel_shell(ui, r, &tr("Obs. vs. Pred."), &tag);
        if inner.w < 20.0 || inner.h < 20.0 {
            return;
        }
        ui.canvas.line(inner.x, inner.bottom(), inner.right(), inner.bottom(), 1.0, white(0.14));
        ui.canvas.line(inner.x, inner.y, inner.x, inner.bottom(), 1.0, white(0.14));
        ui.canvas.line(inner.x + 4.0, inner.bottom() - 4.0, inner.right() - 4.0, inner.y + 4.0, 1.0, white(0.22));
        let pairs: Vec<(&modeldive_engine::bio_cellgemma::GeneEffect, f32, f32)> = pred
            .effects
            .iter()
            .filter_map(|e| {
                let (_, obs_val) = obs_data.iter().find(|(g, _)| g.eq_ignore_ascii_case(&e.gene))?;
                Some((e, obs_val.max(0.0), (e.baseline + e.predicted_lfc).max(0.0)))
            })
            .collect();
        let hi_v = pairs.iter().fold(1.0f32, |m, &(_, o, p)| m.max(o).max(p));
        let scale_x = (inner.w - 12.0) / hi_v;
        let scale_y = (inner.h - 12.0) / hi_v;
        let mouse = ui.input.mouse;
        for (e, obs, prd) in pairs {
            let px = inner.x + 6.0 + obs * scale_x;
            let py = inner.bottom() - 6.0 - prd * scale_y;
            let lfc = if e.residual_lfc.abs() > 1e-4 { e.residual_lfc } else { e.predicted_lfc };
            let col = if lfc > 0.05 { c(CYAN) } else if lfc < -0.05 { c(CORAL) } else { c(GOLD) };
            ui.canvas.fill_circle(px, py, 3.0, col);
            if (mouse.0 - px).hypot(mouse.1 - py) < 6.0 {
                ui.tip_here(format!("{} · obs {:.2} vs pred {:.2}", e.gene, obs, prd));
            }
        }
        return;
    }

    // No observed ground truth loaded: display honest Stage 1 / decoder gene token shifts & probabilities.
    let tag = pred.decoder_used.as_deref().unwrap_or("Stage 1 · no obs.");
    let inner = draw_panel_shell(ui, r, &tr("Gene Token Shifts"), tag);
    if inner.w < 40.0 || inner.h < 20.0 {
        return;
    }
    let rows = pred.effects.len().min(((inner.h - 4.0) / 14.0).floor().max(1.0) as usize).min(8);
    if rows == 0 {
        ui.label_center(inner, &tr("Waiting for +GENE / −GENE tokens"), 10.0, Font::Regular, c(MUTED));
        return;
    }
    let max_lfc = pred.effects.iter().take(rows).map(|e| e.residual_lfc.abs().max(e.predicted_lfc.abs())).fold(1.0f32, f32::max);
    let lab_w = 54.0f32;
    let prob_w = 34.0f32;
    let bar_x = inner.x + lab_w;
    let bar_w = (inner.w - lab_w - prob_w - 6.0).max(24.0);
    let mid_x = bar_x + bar_w * 0.5;
    ui.canvas.line(mid_x, inner.y, mid_x, inner.bottom(), 1.0, white(0.14));
    let rh = inner.h / rows as f32;
    for (i, e) in pred.effects.iter().take(rows).enumerate() {
        let y = inner.y + i as f32 * rh;
        let lfc = if e.residual_lfc.abs() > 1e-4 { e.residual_lfc } else { e.predicted_lfc };
        let col = if lfc >= 0.0 { c(CYAN) } else { c(CORAL) };
        ui.label(Rect::new(inner.x, y, lab_w - 4.0, rh), &e.gene, 8.5, Font::Mono, c(INK).with_alpha(0.88));
        let half = ((lfc.abs() / max_lfc).clamp(0.0, 1.0) * (bar_w * 0.48)).max(2.0);
        let br = if lfc >= 0.0 {
            Rect::new(mid_x, y + 2.5, half, (rh - 5.0).max(3.0))
        } else {
            Rect::new(mid_x - half, y + 2.5, half, (rh - 5.0).max(3.0))
        };
        ui.canvas.fill_round_rect(br, 2.0, col.with_alpha(0.82));
        ui.label_right(Rect::new(bar_x + bar_w + 2.0, y, prob_w, rh), &format!("{:.0}%", e.confidence * 100.0), 8.5, Font::Mono, c(MUTED));
        if ui.hover(Rect::new(inner.x, y, inner.w, rh)) {
            ui.tip_here(format!("{} · residual {:+.2} · pred {:+.2} · token prob {:.0}%", e.gene, e.residual_lfc, e.predicted_lfc, e.confidence * 100.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_cell_updates_from_stream_and_builds_xr_scene() {
        let mut lc = LiveCell::default();
        let stream = vec![("+GPNMB".into(), 0.94), ("-MYC".into(), 0.89), ("+CDKN1A".into(), 0.82)];
        lc.update(&stream, stream.len());
        assert!(lc.last_prediction.effects.iter().any(|e| e.gene == "GPNMB" && e.residual_lfc > 0.0));
        assert!(lc.last_prediction.effects.iter().any(|e| e.gene == "MYC" && e.residual_lfc < 0.0));
        let sc = lc.xr_scene("cellgemma-e4b");
        assert_eq!(sc.family, "cellgemma");
        assert!(sc.nodes.iter().any(|n| n.id == "cellgemma_core"));
        assert!(sc.nodes.iter().any(|n| n.kind == "gene"));
        assert!(lc.context_text().contains("CellGemma"));
        assert!(lc.context_text().contains("no observed ground truth loaded"));
        assert!(!lc.context_text().contains("Obs vs Pred r="));

        // Changing generated tokens of the same length must invalidate the cache.
        let stream2 = vec![("+TP53".into(), 0.91), ("-BCL2".into(), 0.85), ("+BAX".into(), 0.78)];
        lc.update(&stream2, stream2.len());
        assert!(lc.last_prediction.effects.iter().any(|e| e.gene == "TP53" && e.residual_lfc > 0.0));
        assert!(!lc.last_prediction.effects.iter().any(|e| e.gene == "GPNMB" && e.residual_lfc > 0.0));
    }
}
