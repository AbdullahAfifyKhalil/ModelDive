//! The text tower of a contrastive model: token and position embeddings, pre-norm blocks (the
//! image tower's `vit_core::Block`), a final norm, one pooled token and a projection.
//!
//! CLIP masks attention causally and pools the end-of-text token (the largest id, or the first
//! `eos_token_id`); SigLIP attends over the whole padded text and pools the last position.

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::vit_core::Block;

/// Which token stands for the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextPool {
    /// The position of the largest id (OpenAI CLIP: `<|endoftext|>` is the last id).
    Argmax,
    /// The first occurrence of this id.
    FirstId(u32),
    /// The last position (SigLIP, which pads to a fixed length).
    Last,
}

pub struct TextTower {
    pub hidden: usize,
    pub heads: usize,
    /// Positions the table covers.
    pub context: usize,
    pub causal: bool,
    pub pool: TextPool,
    tokens: Linear,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    projection: Option<Linear>,
}

/// One layer as the interface sees it.
#[derive(Debug, Clone)]
pub struct TextLayer {
    pub layer: usize,
    pub layers: usize,
    /// Where the pooled token looked (heads averaged), one weight per token.
    pub attention: Vec<f32>,
    /// Size of each token's features after this layer.
    pub norms: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TextOutput {
    /// `tokens × hidden` after the final norm.
    pub hidden: Vec<f32>,
    pub pooled: Vec<f32>,
    /// Projected into the shared space.
    pub embeds: Vec<f32>,
    pub pooled_at: usize,
}

fn has(s: &dyn Source, n: &str) -> bool {
    s.info(n).is_ok()
}

impl TextTower {
    /// transformers' `text_model.*` (CLIP or SigLIP).
    pub fn hf(s: &dyn Source, tc: &Json, prefix: &str, siglip: bool, projection: Option<&str>) -> Result<TextTower> {
        let e = format!("{prefix}embeddings.");
        let tokens = Linear::load(s, &format!("{e}token_embedding.weight"), None)?;
        let hidden = tokens.cols;
        let pos = crate::linear::vector(s, &format!("{e}position_embedding.weight"))?;
        let heads = tc.get("num_attention_heads").and_then(Json::as_i64).map_or((hidden / 64).max(1), |v| v.max(1) as usize);
        let eps = tc.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(if siglip { 1e-6 } else { 1e-5 }) as f32;
        let act = Activation::from_name(tc.get("hidden_act").and_then(Json::as_str).unwrap_or(if siglip { "gelu_pytorch_tanh" } else { "quick_gelu" }));
        let blocks = crate::vit_clip::hf_blocks(s, prefix, eps, act)?;
        let norm = crate::nn::layer_norm(s, &format!("{prefix}final_layer_norm.weight"), &format!("{prefix}final_layer_norm.bias"), eps)?;
        let projection = if siglip {
            Some(Linear::load(s, &format!("{prefix}head.weight"), Some(&format!("{prefix}head.bias")))?)
        } else {
            match projection {
                Some(p) if has(s, p) => Some(Linear::load(s, p, None)?),
                _ => None,
            }
        };
        let pool = if siglip {
            TextPool::Last
        } else {
            match tc.get("eos_token_id").and_then(Json::as_i64) {
                // transformers keeps argmax for the old configs that say 2.
                Some(2) | None => TextPool::Argmax,
                Some(id) => TextPool::FirstId(id as u32),
            }
        };
        let context = pos.len() / hidden.max(1);
        Ok(TextTower { hidden, heads, context, causal: !siglip, pool, tokens, pos, blocks, norm, projection })
    }

    /// open_clip's text side: `token_embedding`, `positional_embedding`, `transformer.*`,
    /// `ln_final`, `text_projection`.
    pub fn open_clip(s: &dyn Source, cfg: &Json) -> Result<TextTower> {
        let mc = cfg.get("model_cfg").cloned().unwrap_or_default();
        let tc = mc.get("text_cfg").cloned().unwrap_or_default();
        if tc.get("hf_model_name").is_some() {
            bail!("This open_clip model uses a Hugging Face text tower, which ModelDive does not read in open_clip form yet");
        }
        let tokens = Linear::load(s, "token_embedding.weight", None)?;
        let hidden = tokens.cols;
        let pos = crate::linear::vector(s, "positional_embedding")?;
        let heads = tc.get("heads").and_then(Json::as_i64).map_or(8, |v| v.max(1) as usize);
        let act = if mc.get("quick_gelu").and_then(Json::as_bool).unwrap_or(false) { Activation::QuickGelu } else { Activation::Gelu };
        let blocks = crate::vit_clip::open_clip_blocks(s, "", act)?;
        let norm = crate::nn::layer_norm(s, "ln_final.weight", "ln_final.bias", 1e-5)?;
        let projection = if has(s, "text_projection.weight") {
            Some(Linear::load(s, "text_projection.weight", Some("text_projection.bias"))?)
        } else if has(s, "text_projection") {
            Some(crate::vit_clip::transposed(s, "text_projection")?)
        } else {
            None
        };
        let causal = tc.get("causal_mask").and_then(Json::as_bool).unwrap_or(true);
        let pool = match tc.get("pool_type").and_then(Json::as_str) {
            Some("last") => TextPool::Last,
            _ => TextPool::Argmax,
        };
        let context = pos.len() / hidden.max(1);
        Ok(TextTower { hidden, heads, context, causal, pool, tokens, pos, blocks, norm, projection })
    }

    /// Forget the last block (SD 2.x reads OpenCLIP's penultimate layer).
    pub fn drop_last_layer(&mut self) {
        self.blocks.pop();
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn embed_dim(&self) -> usize {
        self.projection.as_ref().map_or(self.hidden, |p| p.rows)
    }

    /// Where the pooled token is in `ids`.
    pub fn pooled_at(&self, ids: &[u32]) -> usize {
        let n = ids.len().max(1);
        match self.pool {
            TextPool::Last => n - 1,
            TextPool::FirstId(e) => ids.iter().position(|&i| i == e).unwrap_or(n - 1),
            // The first of the largest ids, as torch's argmax.
            TextPool::Argmax => ids.iter().enumerate().fold((0, 0u32), |(bi, bv), (i, &v)| if v > bv || i == 0 { (i, v) } else { (bi, bv) }).0,
        }
    }

    /// The residual stream after the first `layers` blocks (`tokens × hidden`), optionally
    /// through the final norm: Stable Diffusion's text conditioning (`clip_skip` reads an
    /// earlier layer; SDXL reads the last but one without the norm).
    pub fn hidden_states(&self, ids: &[u32], layers: usize, final_norm: bool) -> Result<Vec<f32>> {
        let d = self.hidden;
        let n = ids.len();
        if n == 0 || n > self.context {
            bail!("{n} tokens do not fit the text tower's {} positions", self.context);
        }
        let mut h = vec![0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            if id as usize >= self.tokens.rows {
                bail!("Token id {id} is outside the vocabulary");
            }
            let row = &mut h[t * d..(t + 1) * d];
            self.tokens.row(id as usize, row);
            for (v, p) in row.iter_mut().zip(&self.pos[t * d..(t + 1) * d]) {
                *v += p;
            }
        }
        for b in self.blocks.iter().take(layers) {
            crate::stop::check()?;
            b.forward_masked(&mut h, n, d, self.heads, None, self.causal, &[]);
        }
        if final_norm {
            self.norm.apply(&mut h, d);
        }
        Ok(h)
    }

    /// Run token ids (already padded where the model needs it), reporting every layer.
    pub fn forward(&self, ids: &[u32], mut on_layer: impl FnMut(&TextLayer)) -> Result<TextOutput> {
        let d = self.hidden;
        let n = ids.len();
        if n == 0 {
            bail!("No tokens to read");
        }
        if n > self.context {
            bail!("{n} tokens are more than the text tower's {} positions", self.context);
        }
        let mut h = vec![0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            if id as usize >= self.tokens.rows {
                bail!("Token id {id} is outside the vocabulary");
            }
            let row = &mut h[t * d..(t + 1) * d];
            self.tokens.row(id as usize, row);
            for (v, p) in row.iter_mut().zip(&self.pos[t * d..(t + 1) * d]) {
                *v += p;
            }
        }
        let at = self.pooled_at(ids);
        let layers = self.blocks.len();
        for (l, b) in self.blocks.iter().enumerate() {
            crate::stop::check()?;
            let att = b.forward_masked(&mut h, n, d, self.heads, None, self.causal, &[at]);
            let heads = self.heads.max(1);
            let attention = (0..n).map(|j| (0..heads).map(|hh| att.rows.get(hh * n + j).copied().unwrap_or(0.0)).sum::<f32>() / heads as f32).collect();
            on_layer(&TextLayer { layer: l, layers, attention, norms: crate::nn::row_norms(&h, d) });
        }
        self.norm.apply(&mut h, d);
        let pooled = h[at * d..(at + 1) * d].to_vec();
        let embeds = match &self.projection {
            Some(p) => p.forward(&pooled, 1),
            None => pooled.clone(),
        };
        // SigLIP's pooled output is after its head (transformers' `pooler_output`).
        let pooled = if self.pool == TextPool::Last && !self.causal { embeds.clone() } else { pooled };
        Ok(TextOutput { hidden: h, pooled, embeds, pooled_at: at })
    }
}
