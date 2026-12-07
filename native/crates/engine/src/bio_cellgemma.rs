//! Native Google DeepMind CellGemma (`google/cellgemma-e4b`) support.
//!
//! CellGemma is built on the Gemma 4 E4B (`gemma4_text` / `Gemma4ForCausalLM`) backbone with an
//! extended ~20k HGNC protein-coding gene vocabulary and a two-stage residual perturbation
//! pipeline:
//!
//! 1. **Stage 1 (Gemma 4 E4B core)**: takes cellular context (Cell Lines, Primary Cells, Clinical
//!    TME), perturbation specification (Chemical / SMILES, Cytokines, Clinical therapy, Genetic
//!    CRISPR KO), baseline cell-sentence genes, and dataset mean-shift baseline, and generates
//!    ranked residual differentially expressed gene tokens (`+GENE` upregulated, `-GENE`
//!    downregulated): `Cell Response - Mean = Residual Response`.
//! 2. **Stage 2 (`ExpressionDecoder`)**: optional dataset-specific MLP decoders stored under
//!    `<model_dir>/decoders/<dataset>/` (`config.json` + `model.safetensors`) that map baseline
//!    expression and ranked residual shifts back into continuous post-perturbation expression and
//!    log-fold change (LFC) vectors.

use std::path::Path;

use modeldive_core::{obj, Json, Source};

fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn layer_norm_vec(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let wi = w.get(i).copied().unwrap_or(1.0);
            let bi = b.and_then(|bv| bv.get(i).copied()).unwrap_or(0.0);
            (v - mean) * inv * wi + bi
        })
        .collect()
}

/// Cellular context categories modelled by CellGemma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CellContext {
    ClinicalTme,
    PrimaryCells,
    #[default]
    CellLines,
}

impl CellContext {
    pub const ALL: [CellContext; 3] = [CellContext::ClinicalTme, CellContext::PrimaryCells, CellContext::CellLines];
    pub fn key(self) -> &'static str {
        match self {
            CellContext::ClinicalTme => "clinical_tme",
            CellContext::PrimaryCells => "primary_cells",
            CellContext::CellLines => "cell_lines",
        }
    }
    pub fn title(self) -> &'static str {
        match self {
            CellContext::ClinicalTme => "Clinical TME",
            CellContext::PrimaryCells => "Primary Cells",
            CellContext::CellLines => "Cell Lines",
        }
    }
    pub fn subtitle(self) -> &'static str {
        match self {
            CellContext::ClinicalTme => "Patient tumors",
            CellContext::PrimaryCells => "Human primary",
            CellContext::CellLines => "Cancer lines",
        }
    }
    pub fn parse(s: &str) -> Option<CellContext> {
        match s.trim().to_ascii_lowercase().as_str() {
            "clinical_tme" | "tme" | "tumor" | "clinical" => Some(CellContext::ClinicalTme),
            "primary_cells" | "primary" => Some(CellContext::PrimaryCells),
            "cell_lines" | "lines" | "cancer" => Some(CellContext::CellLines),
            _ => None,
        }
    }
}

/// Perturbation intervention modalities modelled by CellGemma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PerturbKind {
    #[default]
    Chemical,
    Cytokines,
    Clinical,
    Genetic,
}

impl PerturbKind {
    pub const ALL: [PerturbKind; 4] = [PerturbKind::Chemical, PerturbKind::Cytokines, PerturbKind::Clinical, PerturbKind::Genetic];
    pub fn key(self) -> &'static str {
        match self {
            PerturbKind::Chemical => "chemical",
            PerturbKind::Cytokines => "cytokines",
            PerturbKind::Clinical => "clinical",
            PerturbKind::Genetic => "genetic",
        }
    }
    pub fn title(self) -> &'static str {
        match self {
            PerturbKind::Chemical => "Chemical",
            PerturbKind::Cytokines => "Cytokines",
            PerturbKind::Clinical => "Clinical",
            PerturbKind::Genetic => "Genetic",
        }
    }
    pub fn example(self) -> &'static str {
        match self {
            PerturbKind::Chemical => "Imatinib",
            PerturbKind::Cytokines => "Interferon-gamma",
            PerturbKind::Clinical => "Anti-PD-1 therapy",
            PerturbKind::Genetic => "TP53 CRISPR KO",
        }
    }
    pub fn parse(s: &str) -> Option<PerturbKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chemical" | "drug" | "compound" | "smiles" => Some(PerturbKind::Chemical),
            "cytokines" | "cytokine" => Some(PerturbKind::Cytokines),
            "clinical" | "therapy" | "clinical_therapy" => Some(PerturbKind::Clinical),
            "genetic" | "crispr" | "ko" | "knockout" | "knockdown" => Some(PerturbKind::Genetic),
            _ => None,
        }
    }
}

/// Metadata detected from a CellGemma checkpoint directory.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CellGemmaInfo {
    pub layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub decoders: Vec<String>,
    pub gene_vocab_detected: bool,
}

/// Discover `ExpressionDecoder` subdirectories under `<folder>/decoders/`.
pub fn discover_decoders(folder: &Path) -> Vec<String> {
    let dir = folder.join("decoders");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() && (p.join("config.json").exists() || p.join("model.safetensors").exists()) {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                out.push(name.to_string());
            }
        }
    }
    out.sort();
    out
}

/// Detect whether `path` / `config` is a Google DeepMind CellGemma checkpoint.
/// Requires genuine transformer config metadata (`num_hidden_layers > 0`, `hidden_size > 0`) plus
/// explicit CellGemma configuration or Gemma-family metadata paired with signed gene-vocab tokens
/// or valid `decoders/<dataset>/` checkpoints — never matching an arbitrary folder name alone.
pub fn detect(path: &Path, config: &Json) -> Option<CellGemmaInfo> {
    let layers = config.get("num_hidden_layers").and_then(Json::as_i64).unwrap_or(0);
    let hidden_size = config.get("hidden_size").and_then(Json::as_i64).unwrap_or(0);
    if layers <= 0 || hidden_size <= 0 {
        return None;
    }
    let folder = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("").to_ascii_lowercase();
    let arch_gemma = config
        .get("architectures")
        .and_then(Json::as_array)
        .is_some_and(|a| a.iter().filter_map(Json::as_str).any(|s| s.to_ascii_lowercase().contains("gemma")));
    let is_gemma_family = mt.contains("gemma") || arch_gemma;
    let explicit_meta = config.get("cellgemma_config").is_some()
        || mt.contains("cellgemma")
        || (is_gemma_family && config.get("_name_or_path").and_then(Json::as_str).is_some_and(|s| s.to_ascii_lowercase().contains("cellgemma")));
    let decoders = discover_decoders(folder);
    let gene_vocab_detected = has_gene_vocab_markers(folder);

    if !explicit_meta && !(is_gemma_family && (!decoders.is_empty() || gene_vocab_detected)) {
        return None;
    }
    let vocab_size = config.get("vocab_size").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
    Some(CellGemmaInfo { layers: layers as usize, hidden_size: hidden_size as usize, vocab_size, decoders, gene_vocab_detected })
}

fn has_gene_vocab_markers(folder: &Path) -> bool {
    let txt = std::fs::read_to_string(folder.join("added_tokens.json"))
        .or_else(|_| std::fs::read_to_string(folder.join("tokenizer.json")))
        .unwrap_or_default();
    if txt.is_empty() {
        return false;
    }
    // Require signed residual perturbation gene tokens (`+GENE` / `-GENE`), not common housekeeping strings.
    let signed_markers = ["\"+TP53\"", "\"-TP53\"", "\"+MYC\"", "\"-MYC\"", "\"+GPNMB\"", "\"-GPNMB\"", "\"+CDKN1A\"", "\"-CDKN1A\""];
    signed_markers.iter().filter(|&&m| txt.contains(m)).count() >= 3
}

/// A structured single-cell perturbation request for CellGemma.
#[derive(Clone, Debug)]
pub struct CellQuery {
    pub context: CellContext,
    pub context_detail: String,
    pub perturb_kind: PerturbKind,
    pub perturbation: String,
    /// Optional SMILES (for chemical) or pathway/target description.
    pub smiles_or_target: String,
    /// Baseline cell sentence: `(HGNC_gene_symbol, log1p_expression)`.
    pub baseline_genes: Vec<(String, f32)>,
    /// Dataset mean-shift baseline: `(HGNC_gene_symbol, mean_lfc)`.
    pub mean_shift: Vec<(String, f32)>,
}

impl Default for CellQuery {
    fn default() -> Self {
        Self::preset(CellContext::CellLines, PerturbKind::Chemical)
    }
}

impl CellQuery {
    /// Curated realistic presets matching CellGemma's four perturbation modalities.
    pub fn preset(context: CellContext, perturb_kind: PerturbKind) -> CellQuery {
        let (perturbation, smiles_or_target, baseline_genes, mean_shift) = match perturb_kind {
            PerturbKind::Chemical => (
                "Imatinib".into(),
                "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5".into(),
                vec![
                    ("BCR".into(), 4.2), ("ABL1".into(), 4.5), ("MYC".into(), 5.1), ("BCL2L1".into(), 3.9),
                    ("CDKN1A".into(), 1.8), ("BAX".into(), 2.1), ("STAT5A".into(), 3.7), ("GPNMB".into(), 1.4),
                    ("CCND1".into(), 4.0), ("MCL1".into(), 3.6), ("GAPDH".into(), 6.2), ("ACTB".into(), 6.0),
                ],
                vec![
                    ("MYC".into(), -0.55), ("CCND1".into(), -0.35), ("CDKN1A".into(), 0.40), ("BAX".into(), 0.30),
                    ("STAT5A".into(), -0.45), ("GPNMB".into(), 0.20), ("BCL2L1".into(), -0.30), ("MCL1".into(), -0.25),
                ],
            ),
            PerturbKind::Cytokines => (
                "Interferon-gamma".into(),
                "IFNG -> JAK1/JAK2 -> STAT1 signaling".into(),
                vec![
                    ("STAT1".into(), 2.4), ("IRF1".into(), 1.9), ("CXCL10".into(), 0.8), ("HLA-A".into(), 4.1),
                    ("B2M".into(), 4.6), ("GBP1".into(), 1.2), ("IDO1".into(), 0.6), ("CD274".into(), 1.1),
                    ("MYC".into(), 3.8), ("CDK4".into(), 3.2), ("GAPDH".into(), 6.1), ("ACTB".into(), 5.9),
                ],
                vec![
                    ("STAT1".into(), 0.85), ("IRF1".into(), 0.95), ("CXCL10".into(), 1.10), ("GBP1".into(), 0.75),
                    ("HLA-A".into(), 0.45), ("CD274".into(), 0.60), ("MYC".into(), -0.25), ("CDK4".into(), -0.20),
                ],
            ),
            PerturbKind::Clinical => (
                "Anti-PD-1 therapy".into(),
                "PDCD1 checkpoint blockade (Clinical TME)".into(),
                vec![
                    ("IFNG".into(), 1.5), ("GZMB".into(), 2.2), ("PRF1".into(), 2.0), ("CXCL9".into(), 1.4),
                    ("PDCD1".into(), 3.1), ("LAG3".into(), 2.6), ("TCF7".into(), 2.3), ("CD8A".into(), 3.8),
                    ("TOX".into(), 2.9), ("MKI67".into(), 1.9), ("GAPDH".into(), 6.0), ("ACTB".into(), 5.8),
                ],
                vec![
                    ("IFNG".into(), 0.70), ("GZMB".into(), 0.65), ("PRF1".into(), 0.55), ("CXCL9".into(), 0.80),
                    ("TOX".into(), -0.40), ("LAG3".into(), -0.20), ("TCF7".into(), 0.35), ("MKI67".into(), 0.45),
                ],
            ),
            PerturbKind::Genetic => (
                "TP53 CRISPR KO".into(),
                "CRISPR-Cas9 loss-of-function target: TP53".into(),
                vec![
                    ("TP53".into(), 3.8), ("CDKN1A".into(), 3.5), ("MDM2".into(), 3.2), ("BBC3".into(), 2.6),
                    ("GADD45A".into(), 2.8), ("BAX".into(), 2.9), ("CCNB1".into(), 2.4), ("MKI67".into(), 2.7),
                    ("CDK2".into(), 2.5), ("MYC".into(), 3.3), ("GAPDH".into(), 6.2), ("ACTB".into(), 6.0),
                ],
                vec![
                    ("TP53".into(), -1.20), ("CDKN1A".into(), -0.95), ("MDM2".into(), -0.80), ("BBC3".into(), -0.65),
                    ("GADD45A".into(), -0.55), ("CCNB1".into(), 0.50), ("MKI67".into(), 0.60), ("CDK2".into(), 0.40),
                ],
            ),
        };
        CellQuery {
            context,
            context_detail: context.subtitle().into(),
            perturb_kind,
            perturbation,
            smiles_or_target,
            baseline_genes,
            mean_shift,
        }
    }

    /// Build a CellGemma query directly from an opened AnnData (`.h5ad`) cell row.
    pub fn from_anndata(var_names: &[String], row: &[f32], context: CellContext, perturb_kind: PerturbKind, perturbation: &str) -> CellQuery {
        let mut pairs: Vec<(String, f32)> = var_names.iter().zip(row.iter()).filter(|&(_, &v)| v > 0.0).map(|(g, &v)| (g.to_ascii_uppercase(), v)).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(1000);
        CellQuery {
            context,
            context_detail: context.subtitle().into(),
            perturb_kind,
            perturbation: perturbation.to_string(),
            smiles_or_target: String::new(),
            baseline_genes: pairs,
            mean_shift: Vec::new(),
        }
    }

    /// Format the structured Stage 1 CellGemma prompt (cell sentence + context + perturbation + mean shift).
    pub fn format_prompt(&self) -> String {
        let top_genes: Vec<&str> = self.baseline_genes.iter().take(64).map(|(g, _)| g.as_str()).collect();
        let mean_str: Vec<String> = self.mean_shift.iter().take(24).map(|(g, v)| format!("{}{g}", if *v >= 0.0 { "+" } else { "-" })).collect();
        let mut s = format!(
            "Context: {} ({})\nPerturbation [{}]: {}\n",
            self.context.title(),
            self.context_detail,
            self.perturb_kind.title(),
            self.perturbation
        );
        if !self.smiles_or_target.is_empty() {
            s.push_str(&format!("Descriptor: {}\n", self.smiles_or_target));
        }
        s.push_str(&format!("Baseline cell sentence: {}\n", top_genes.join(" ")));
        if !mean_str.is_empty() {
            s.push_str(&format!("Mean response: {}\n", mean_str.join(" ")));
        }
        s.push_str("Predict ranked residual differentially expressed genes (+GENE / -GENE):");
        s
    }
}

/// One gene's predicted residual & total perturbation effect.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneEffect {
    pub gene: String,
    /// +1.0 upregulated, -1.0 downregulated.
    pub sign: f32,
    /// Stage 2: quantitative residual LFC (`decoder_lfc - mean_lfc`).
    /// Stage 1 (no ExpressionDecoder): honest signed token probability (`sign * confidence` in `[-1, 1]`),
    /// NOT a fabricated quantitative log-fold change (check `CellPrediction::quantitative_lfc`).
    pub residual_lfc: f32,
    /// Dataset population mean shift.
    pub mean_lfc: f32,
    /// Stage 2: quantitative predicted LFC (`mean_lfc + residual_lfc`).
    /// Stage 1: dataset mean shift (no fabricated LFC added).
    pub predicted_lfc: f32,
    /// Baseline expression level (log1p counts).
    pub baseline: f32,
    /// Stage 1 token probability in `[0, 1]` (or `0.0` if not emitted in Stage 1).
    pub confidence: f32,
    /// Generation step index (0-based).
    pub step: usize,
}

/// Parsed live or completed CellGemma residual prediction summary.
#[derive(Clone, Debug)]
pub struct CellPrediction {
    pub effects: Vec<GeneEffect>,
    pub up_count: usize,
    pub down_count: usize,
    /// Pearson correlation `r` against true caller-supplied observed values (`f32::NAN` when no
    /// observed measurements were provided; use `observed_r` for `Option<f32>`).
    pub obs_pred_r: f32,
    /// Coefficient of determination `r²` against true observed values (`f32::NAN` when unavailable).
    pub obs_pred_r2: f32,
    /// Honest `Option` Pearson `r` (`None` unless true observed values were supplied via `with_observed`).
    pub observed_r: Option<f32>,
    /// Honest `Option` `r²` (`None` unless true observed values were supplied via `with_observed`).
    pub observed_r2: Option<f32>,
    /// `true` only when a Stage 2 `ExpressionDecoder` produced quantitative LFCs; `false` for Stage 1
    /// ranked token-probability outputs.
    pub quantitative_lfc: bool,
    pub decoder_used: Option<String>,
}

impl Default for CellPrediction {
    fn default() -> Self {
        CellPrediction {
            effects: Vec::new(),
            up_count: 0,
            down_count: 0,
            obs_pred_r: f32::NAN,
            obs_pred_r2: f32::NAN,
            observed_r: None,
            observed_r2: None,
            quantitative_lfc: false,
            decoder_used: None,
        }
    }
}

impl CellPrediction {
    /// Evaluate Pearson `r` and `r²` against genuine observed `(gene, observed_value)` measurements.
    /// Returns `None` (leaving `observed_r = None`, `obs_pred_r = f32::NAN`) when fewer than 2
    /// overlapping genes exist or either series has near-zero variance.
    pub fn with_observed(mut self, observed: &[(String, f32)]) -> CellPrediction {
        let obs_map: std::collections::HashMap<String, f32> = observed.iter().map(|(g, v)| (g.to_ascii_uppercase(), *v)).collect();
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for e in &self.effects {
            if let Some(&obs_v) = obs_map.get(&e.gene) {
                let pred_v = if self.quantitative_lfc { e.predicted_lfc } else { e.sign * e.confidence };
                if obs_v.is_finite() && pred_v.is_finite() {
                    xs.push(obs_v);
                    ys.push(pred_v);
                }
            }
        }
        if let Some(r) = pearson_r(&xs, &ys) {
            self.observed_r = Some(r);
            self.observed_r2 = Some(r * r);
            self.obs_pred_r = r;
            self.obs_pred_r2 = r * r;
        } else {
            self.observed_r = None;
            self.observed_r2 = None;
            self.obs_pred_r = f32::NAN;
            self.obs_pred_r2 = f32::NAN;
        }
        self
    }

    pub fn to_json(&self) -> Json {
        let quant = self.quantitative_lfc;
        obj! {
            "stage" => if quant { "stage2_expression_decoder" } else { "stage1_ranked_tokens" },
            "quantitative_lfc" => quant,
            "up_count" => self.up_count,
            "down_count" => self.down_count,
            "obs_pred_r" => self.observed_r.map(|v| Json::Float(v as f64)).unwrap_or(Json::Null),
            "obs_pred_r2" => self.observed_r2.map(|v| Json::Float(v as f64)).unwrap_or(Json::Null),
            "decoder" => self.decoder_used.as_deref().map(Json::from).unwrap_or(Json::Null),
            "effects" => Json::Array(self.effects.iter().map(|e| obj! {
                "gene" => e.gene.as_str(),
                "sign" => if e.sign >= 0.0 { "+" } else { "-" },
                "signed_token_prob" => (e.sign * e.confidence) as f64,
                "residual_lfc" => if quant { Json::Float(e.residual_lfc as f64) } else { Json::Null },
                "mean_lfc" => e.mean_lfc as f64,
                "predicted_lfc" => if quant { Json::Float(e.predicted_lfc as f64) } else { Json::Null },
                "baseline" => e.baseline as f64,
                "confidence" => e.confidence as f64,
                "step" => e.step,
            }).collect()),
        }
    }
}

fn is_gene_symbol(s: &str) -> bool {
    let b = s.as_bytes();
    (2..=16).contains(&b.len())
        && b[0].is_ascii_uppercase()
        && b.iter().all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'-')
        && b.iter().any(|c| c.is_ascii_uppercase())
}

/// Parse streamed Stage 1 tokens `(token_text, probability)` into ranked residual gene effects
/// (`Cell Response - Mean = Residual Response`), surfacing honest Stage 1 token probabilities
/// without fabricating quantitative log-fold changes.
pub fn parse_residual_stream(tokens: &[(String, f32)], query: &CellQuery) -> CellPrediction {
    use std::collections::HashMap;
    let base_map: HashMap<String, f32> = query.baseline_genes.iter().map(|(g, v)| (g.to_ascii_uppercase(), *v)).collect();
    let mean_map: HashMap<String, f32> = query.mean_shift.iter().map(|(g, v)| (g.to_ascii_uppercase(), *v)).collect();

    let mut effects: Vec<GeneEffect> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut pending_sign: Option<f32> = None;

    for (step, (raw, prob)) in tokens.iter().enumerate() {
        let p = if prob.is_finite() { prob.clamp(0.0, 1.0) } else { 0.0 };
        for part in raw.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
            let tok = part.trim().trim_matches(|c| c == '.' || c == ':' || c == '(' || c == ')');
            if tok.is_empty() {
                continue;
            }
            if tok == "+" {
                pending_sign = Some(1.0);
                continue;
            }
            if tok == "-" || tok == "−" {
                pending_sign = Some(-1.0);
                continue;
            }
            let (sign, sym) = if let Some(rest) = tok.strip_prefix('+') {
                (Some(1.0), rest)
            } else if let Some(rest) = tok.strip_prefix('-').or_else(|| tok.strip_prefix('−')) {
                (Some(-1.0), rest)
            } else if let Some(rest) = tok.strip_prefix("UP:") {
                (Some(1.0), rest)
            } else if let Some(rest) = tok.strip_prefix("DOWN:") {
                (Some(-1.0), rest)
            } else {
                (pending_sign.take(), tok)
            };
            let upper = sym.to_ascii_uppercase();
            if let Some(sgn) = sign {
                pending_sign = None;
                if is_gene_symbol(&upper) && !seen.contains_key(&upper) {
                    let rank = effects.len();
                    // Honest Stage 1 signed token probability (no fabricated rank-decay LFC).
                    let signed_prob = sgn * p;
                    let mean_lfc = mean_map.get(&upper).copied().unwrap_or(0.0);
                    let baseline = base_map.get(&upper).copied().unwrap_or(0.0);
                    seen.insert(upper.clone(), rank);
                    effects.push(GeneEffect {
                        gene: upper,
                        sign: sgn,
                        residual_lfc: signed_prob,
                        mean_lfc,
                        predicted_lfc: mean_lfc,
                        baseline,
                        confidence: p,
                        step,
                    });
                }
            }
        }
    }

    // Include dataset mean-shift context genes not emitted in Stage 1 (zero residual, confidence 0).
    for (g, m) in &query.mean_shift {
        let m = *m;
        let up = g.to_ascii_uppercase();
        if !seen.contains_key(&up) {
            let baseline = base_map.get(&up).copied().unwrap_or(0.0);
            effects.push(GeneEffect {
                gene: up,
                sign: if m >= 0.0 { 1.0 } else { -1.0 },
                residual_lfc: 0.0,
                mean_lfc: m,
                predicted_lfc: m,
                baseline,
                confidence: 0.0,
                step: tokens.len(),
            });
        }
    }

    finalize_prediction(effects, None, false)
}

fn pearson_r(xs: &[f32], ys: &[f32]) -> Option<f32> {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return None;
    }
    let mx = xs[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let my = ys[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let (mut num, mut dx, mut dy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let a = xs[i] as f64 - mx;
        let b = ys[i] as f64 - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    let denom = (dx * dy).sqrt();
    if denom < 1e-12 || !denom.is_finite() {
        None
    } else {
        Some((num / denom).clamp(-1.0, 1.0) as f32)
    }
}

fn finalize_prediction(effects: Vec<GeneEffect>, decoder_used: Option<String>, quantitative_lfc: bool) -> CellPrediction {
    let up_count = effects
        .iter()
        .filter(|e| if quantitative_lfc { e.predicted_lfc > 0.05 } else { e.confidence > 0.0 && e.sign > 0.0 })
        .count();
    let down_count = effects
        .iter()
        .filter(|e| if quantitative_lfc { e.predicted_lfc < -0.05 } else { e.confidence > 0.0 && e.sign < 0.0 })
        .count();
    // Never fabricate self-correlated r / R² without true observed ground-truth measurements.
    CellPrediction {
        effects,
        up_count,
        down_count,
        obs_pred_r: f32::NAN,
        obs_pred_r2: f32::NAN,
        observed_r: None,
        observed_r2: None,
        quantitative_lfc,
        decoder_used,
    }
}

// ---------------------------------------------------------------- Stage 2: ExpressionDecoder MLP

#[derive(Clone, Debug)]
struct MlpLayer {
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
    ln_w: Option<Vec<f32>>,
    ln_b: Option<Vec<f32>>,
}

/// Dataset-specific CellGemma Stage 2 `ExpressionDecoder` MLP loaded natively from
/// `<model_dir>/decoders/<dataset>/`.
#[derive(Clone, Debug)]
pub struct ExpressionDecoder {
    pub name: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub activation: String,
    pub gene_names: Vec<String>,
    layers: Vec<MlpLayer>,
}

impl ExpressionDecoder {
    /// Load a dataset-specific `ExpressionDecoder` from `dir` (`config.json` + `model.safetensors`).
    pub fn open(dir: &Path) -> Result<ExpressionDecoder, String> {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("decoder").to_string();
        let cfg = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
        let activation = cfg.get("activation").or_else(|| cfg.get("hidden_act")).and_then(Json::as_str).unwrap_or("gelu").to_ascii_lowercase();
        let gene_names: Vec<String> = cfg
            .get("gene_names")
            .or_else(|| cfg.get("genes"))
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();

        let weight_file = ["model.safetensors", "decoder.safetensors", "weights.safetensors"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists())
            .ok_or_else(|| format!("ExpressionDecoder '{}': no safetensors weights found", dir.display()))?;
        let src = modeldive_core::open(&weight_file).map_err(|e| e.to_string())?;
        Self::from_source(name, &cfg, &activation, gene_names, src.as_ref())
    }

    fn from_source(name: String, cfg: &Json, activation: &str, gene_names: Vec<String>, src: &dyn Source) -> Result<ExpressionDecoder, String> {
        // Collect all 2-D linear weight tensors in numeric index order (e.g., net.0.weight, net.2.weight, layers.0.weight, fc1.weight).
        let mut weights: Vec<(usize, String, usize, usize)> = Vec::new();
        for t in src.tensors() {
            if t.shape.len() == 2 && t.name.ends_with(".weight") {
                let ord = t
                    .name
                    .split('.')
                    .filter_map(|p| p.trim_start_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().ok())
                    .next()
                    .unwrap_or(weights.len());
                weights.push((ord, t.name.clone(), t.shape[0] as usize, t.shape[1] as usize));
            }
        }
        weights.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        if weights.is_empty() {
            return Err(format!("ExpressionDecoder '{name}': no 2-D linear layers found"));
        }

        // Collect all 1-D LayerNorm candidates so real norm weights (`ln_w`, `ln_b`) are loaded.
        let mut norms_1d: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for t in src.tensors() {
            if t.shape.len() == 1 && (t.name.ends_with(".weight") || t.name.ends_with(".gamma")) {
                norms_1d.insert(t.name.clone(), t.shape[0] as usize);
            }
        }

        let mut layers: Vec<MlpLayer> = Vec::with_capacity(weights.len());
        for (layer_idx, (ord, wname, out_dim, in_dim)) in weights.iter().enumerate() {
            if *out_dim == 0 || *in_dim == 0 {
                return Err(format!("ExpressionDecoder '{name}': layer '{wname}' has zero dimension ({out_dim}×{in_dim})"));
            }
            if layer_idx > 0 && layers[layer_idx - 1].out_dim != *in_dim {
                return Err(format!(
                    "ExpressionDecoder '{name}': layer shape mismatch between layer {} (out={}) and '{}' (in={in_dim})",
                    layer_idx - 1,
                    layers[layer_idx - 1].out_dim,
                    wname
                ));
            }
            let weight = src.read(wname).map_err(|e| e.to_string())?.data;
            if weight.len() != out_dim * in_dim {
                return Err(format!("ExpressionDecoder '{name}': '{wname}' has {} values, expected {}", weight.len(), out_dim * in_dim));
            }
            let prefix = wname.trim_end_matches(".weight");
            let bname = format!("{prefix}.bias");
            let bias = if src.info(&bname).is_ok() {
                let bv = src.read(&bname).map_err(|e| e.to_string())?.data;
                if bv.len() != *out_dim {
                    return Err(format!("ExpressionDecoder '{name}': '{bname}' length {} != out_dim {out_dim}", bv.len()));
                }
                bv
            } else {
                vec![0.0; *out_dim]
            };
            // Match real LayerNorm immediately following this linear layer across common PyTorch naming patterns:
            // Sequential (`net.{ord+1}.weight`), named (`norm.{layer_idx}.weight`, `ln.{layer_idx}.weight`,
            // `ln{layer_idx+1}.weight`, `{prefix}_norm.weight`, `{parent}.norm.weight`, `{parent}.ln.weight`).
            let parent = prefix.rsplit_once('.').map(|x| x.0).unwrap_or("");
            let mut ln_candidates = Vec::new();
            if !parent.is_empty() {
                ln_candidates.push(format!("{parent}.{}.weight", ord + 1));
                ln_candidates.push(format!("{parent}.norm.weight"));
                ln_candidates.push(format!("{parent}.ln.weight"));
            }
            ln_candidates.push(format!("{prefix}_norm.weight"));
            ln_candidates.push(format!("norm.{layer_idx}.weight"));
            ln_candidates.push(format!("ln.{layer_idx}.weight"));
            ln_candidates.push(format!("ln{}.weight", layer_idx + 1));
            ln_candidates.push(format!("layer_norm.{layer_idx}.weight"));
            let (mut ln_w, mut ln_b) = (None, None);
            for cand in &ln_candidates {
                if norms_1d.get(cand).copied() == Some(*out_dim) {
                    let wv = src.read(cand).map_err(|e| e.to_string())?.data;
                    let bn = cand.trim_end_matches(".weight").to_string() + ".bias";
                    let bv = if src.info(&bn).is_ok() {
                        let b = src.read(&bn).map_err(|e| e.to_string())?.data;
                        if b.len() != *out_dim {
                            return Err(format!("ExpressionDecoder '{name}': LayerNorm bias '{bn}' length {} != {out_dim}", b.len()));
                        }
                        Some(b)
                    } else {
                        None
                    };
                    ln_w = Some(wv);
                    ln_b = bv;
                    break;
                }
            }
            layers.push(MlpLayer { weight, bias, out_dim: *out_dim, in_dim: *in_dim, ln_w, ln_b });
        }
        let first_in = layers[0].in_dim;
        let last_out = layers.last().unwrap().out_dim;
        let input_dim = cfg.get("input_dim").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(first_in);
        let output_dim = cfg.get("output_dim").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(last_out);
        if input_dim != first_in {
            return Err(format!("ExpressionDecoder '{name}': config input_dim ({input_dim}) != first layer in_dim ({first_in})"));
        }
        if output_dim != last_out {
            return Err(format!("ExpressionDecoder '{name}': config output_dim ({output_dim}) != final layer out_dim ({last_out})"));
        }
        Ok(ExpressionDecoder { name, input_dim, output_dim, activation: activation.to_string(), gene_names, layers })
    }

    /// Run Stage 2 MLP forward pass on an input feature vector (padded/truncated cleanly to `input_dim`).
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.layers[0].in_dim];
        let copy_n = input.len().min(h.len());
        h[..copy_n].copy_from_slice(&input[..copy_n]);

        for (idx, layer) in self.layers.iter().enumerate() {
            let mut next = vec![0.0f32; layer.out_dim];
            for (r, out_val) in next.iter_mut().enumerate() {
                let row = &layer.weight[r * layer.in_dim..(r + 1) * layer.in_dim];
                let mut acc = layer.bias.get(r).copied().unwrap_or(0.0);
                for (a, b) in row.iter().zip(h.iter()) {
                    acc += a * b;
                }
                *out_val = acc;
            }
            if let Some(w) = &layer.ln_w {
                next = layer_norm_vec(&next, w, layer.ln_b.as_deref(), 1e-5);
            }
            // Apply nonlinearity on hidden layers only (final layer outputs continuous LFC/expression).
            if idx + 1 < self.layers.len() {
                for x in &mut next {
                    *x = match self.activation.as_str() {
                        "relu" => x.max(0.0),
                        "silu" | "swish" => *x / (1.0 + (-*x).exp()),
                        "tanh" => x.tanh(),
                        _ => gelu_f32(*x),
                    };
                }
            }
            h = next;
        }
        h
    }

    /// Decode a Stage 1 [`CellPrediction`] into continuous post-perturbation LFC values, mapping
    /// both Stage 1 gene signals and baseline expression by vocabulary index (with no 64-gene cap).
    pub fn decode(&self, stage1: &CellPrediction, query: &CellQuery) -> CellPrediction {
        use std::collections::HashMap;
        let base_map: HashMap<String, f32> = query.baseline_genes.iter().map(|(g, v)| (g.to_ascii_uppercase(), *v)).collect();
        let mean_map: HashMap<String, f32> = query.mean_shift.iter().map(|(g, v)| (g.to_ascii_uppercase(), *v)).collect();
        let s1_map: HashMap<String, &GeneEffect> = stage1.effects.iter().map(|e| (e.gene.to_ascii_uppercase(), e)).collect();

        let mut feat = vec![0.0f32; self.input_dim];
        if !self.gene_names.is_empty() {
            let n_genes = self.gene_names.len();
            let vocab_idx: HashMap<String, usize> = self.gene_names.iter().enumerate().map(|(i, g)| (g.to_ascii_uppercase(), i)).collect();
            let split_two_halves = self.input_dim >= 2 * n_genes;
            let base_offset = if split_two_halves { n_genes } else { self.input_dim / 2 };
            for e in &stage1.effects {
                if let Some(&idx) = vocab_idx.get(&e.gene.to_ascii_uppercase()) {
                    if idx < feat.len() {
                        feat[idx] = e.sign * e.confidence;
                    }
                }
            }
            for (g, v) in &query.baseline_genes {
                if let Some(&idx) = vocab_idx.get(&g.to_ascii_uppercase()) {
                    if split_two_halves && base_offset + idx < feat.len() {
                        feat[base_offset + idx] = *v;
                    } else if !split_two_halves && idx < feat.len() && feat[idx] == 0.0 {
                        feat[idx] = *v;
                    }
                }
            }
        } else {
            let half = feat.len() / 2;
            for (i, e) in stage1.effects.iter().enumerate() {
                if i < half.max(feat.len()) && i < feat.len() {
                    feat[i] = e.sign * e.confidence;
                }
            }
            for (i, (_, v)) in query.baseline_genes.iter().enumerate() {
                if half + i < feat.len() {
                    feat[half + i] = *v;
                }
            }
        }

        let out = self.forward(&feat);
        let mut effects = Vec::with_capacity(out.len());
        for (i, &lfc) in out.iter().enumerate() {
            let gene = self
                .gene_names
                .get(i)
                .map(|g| g.to_ascii_uppercase())
                .or_else(|| stage1.effects.get(i).map(|e| e.gene.clone()))
                .unwrap_or_else(|| format!("GENE{}", i + 1));
            let base = base_map.get(&gene).copied().unwrap_or(0.0);
            let mean = mean_map.get(&gene).copied().unwrap_or(0.0);
            let conf = s1_map.get(&gene).map(|e| e.confidence).unwrap_or(0.0);
            effects.push(GeneEffect {
                gene,
                sign: if lfc >= 0.0 { 1.0 } else { -1.0 },
                residual_lfc: lfc - mean,
                mean_lfc: mean,
                predicted_lfc: lfc,
                baseline: base,
                confidence: conf,
                step: i,
            });
        }
        finalize_prediction(effects, Some(self.name.clone()), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header_entries = Vec::new();
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            let start = data.len();
            for &v in *vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}", sh.join(",")));
        }
        let hdr = format!("{{{}}}", header_entries.join(","));
        let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn cellgemma_prompt_and_residual_stream_parsing() {
        let q = CellQuery::preset(CellContext::CellLines, PerturbKind::Chemical);
        let prompt = q.format_prompt();
        assert!(prompt.contains("Imatinib"));
        assert!(prompt.contains("BCR ABL1 MYC"));
        assert!(prompt.contains("residual"));

        let stream = vec![
            ("+GPNMB".into(), 0.92),
            (" ".into(), 0.99),
            ("-MYC".into(), 0.88),
            (" +CDKN1A".into(), 0.81),
            ("-".into(), 0.90),
            ("STAT5A".into(), 0.85),
        ];
        let pred = parse_residual_stream(&stream, &q);
        assert!(!pred.quantitative_lfc, "Stage 1 stream must not claim quantitative LFCs");
        assert_eq!(pred.observed_r, None, "must not fabricate obs_pred_r without true observed data");
        assert!(pred.obs_pred_r.is_nan());
        let gpnmb = pred.effects.iter().find(|e| e.gene == "GPNMB").unwrap();
        assert!((gpnmb.residual_lfc - 0.92).abs() < 1e-6, "Stage 1 surfaces honest signed token probability");
        let myc = pred.effects.iter().find(|e| e.gene == "MYC").unwrap();
        assert!((myc.residual_lfc - (-0.88)).abs() < 1e-6);
        let stat5a = pred.effects.iter().find(|e| e.gene == "STAT5A").unwrap();
        assert!((stat5a.residual_lfc - (-0.85)).abs() < 1e-6);
        // Supplying genuine observed values computes real Pearson r.
        let evaled = pred.with_observed(&[("GPNMB".into(), 1.0), ("MYC".into(), -1.0), ("CDKN1A".into(), 0.8), ("STAT5A".into(), -0.9)]);
        assert!(evaled.observed_r.is_some_and(|r| r > 0.95));
    }

    #[test]
    fn cellgemma_detection_and_expression_decoder_mlp_exact() {
        let dir = std::env::temp_dir().join(format!("md_cellgemma_test_{}", std::process::id()));
        let dec_dir = dir.join("decoders").join("tahoe");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dec_dir).unwrap();

        let cfg = Json::parse(r#"{"model_type":"gemma4_text","architectures":["Gemma4ForCausalLM"],"num_hidden_layers":42,"hidden_size":2560,"vocab_size":280000}"#).unwrap();
        // Empty config / arbitrary non-Gemma model in a "cellgemma" path must NOT falsely trigger.
        let fake_cfg = Json::parse(r#"{"model_type":"llama","num_hidden_layers":16,"hidden_size":512}"#).unwrap();
        assert!(detect(Path::new("/tmp/cellgemma_fake"), &fake_cfg).is_none());

        std::fs::write(dec_dir.join("config.json"), r#"{"input_dim":4,"hidden_dims":[2],"output_dim":2,"activation":"relu","gene_names":["GPNMB","MYC"]}"#).unwrap();
        // Layer 0 (2x4): row0=[1,0,0,0], row1=[0,1,0,0], bias=[0.5, -0.5]
        // Layer 2 (2x2): row0=[2, 0], row1=[0, -3], bias=[0.1, 0.2]
        write_safetensors(
            &dec_dir.join("model.safetensors"),
            &[
                ("net.0.weight", &[2, 4], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                ("net.0.bias", &[2], &[0.5, -0.5]),
                ("net.2.weight", &[2, 2], &[2.0, 0.0, 0.0, -3.0]),
                ("net.2.bias", &[2], &[0.1, 0.2]),
            ],
        );

        let info = detect(&dir, &cfg).expect("must detect CellGemma via Gemma4 config + decoders/");
        assert_eq!(info.layers, 42);
        assert_eq!(info.decoders, vec!["tahoe"]);

        let dec = ExpressionDecoder::open(&dec_dir).unwrap();
        // input=[1.0, 2.0, 0.0, 0.0] -> h0=relu([1.5, 1.5])=[1.5, 1.5] -> out=[3.1, -4.3]
        let out = dec.forward(&[1.0, 2.0, 0.0, 0.0]);
        assert!((out[0] - 3.1).abs() < 1e-6, "got {:?}", out);
        assert!((out[1] - (-4.3)).abs() < 1e-6, "got {:?}", out);

        // Verify LayerNorm loading & execution (`net.1.weight`/`net.1.bias` after `net.0`).
        let ln_dir = dir.join("decoders").join("with_ln");
        std::fs::create_dir_all(&ln_dir).unwrap();
        std::fs::write(ln_dir.join("config.json"), r#"{"input_dim":4,"output_dim":2,"activation":"relu","gene_names":["GPNMB","MYC"]}"#).unwrap();
        write_safetensors(
            &ln_dir.join("model.safetensors"),
            &[
                ("net.0.weight", &[2, 4], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                ("net.0.bias", &[2], &[0.0, 0.0]),
                ("net.1.weight", &[2], &[2.0, 2.0]),
                ("net.1.bias", &[2], &[1.0, 1.0]),
                ("net.3.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]),
                ("net.3.bias", &[2], &[0.0, 0.0]),
            ],
        );
        let dec_ln = ExpressionDecoder::open(&ln_dir).unwrap();
        assert!(dec_ln.layers[0].ln_w.is_some());
        // input [3.0, 1.0] -> mean=2, std≈1 -> norm=[1, -1] -> *2 + 1 = [3, -1] -> relu = [3, 0]
        let out_ln = dec_ln.forward(&[3.0, 1.0, 0.0, 0.0]);
        assert!((out_ln[0] - 3.0).abs() < 1e-3 && out_ln[1].abs() < 1e-3, "got {out_ln:?}");

        let q = CellQuery::preset(CellContext::CellLines, PerturbKind::Chemical);
        let s1 = parse_residual_stream(&[("+GPNMB".into(), 0.9), ("-MYC".into(), 0.9)], &q);
        let s2 = dec.decode(&s1, &q);
        assert!(s2.quantitative_lfc);
        assert_eq!(s2.observed_r, None);
        assert_eq!(s2.decoder_used.as_deref(), Some("tahoe"));
        assert_eq!(s2.effects[0].gene, "GPNMB");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
