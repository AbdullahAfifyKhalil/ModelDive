//! PaliGemma: a SigLIP tower (every token after the final norm, no pooling head), one linear
//! projector, and Gemma. transformers puts the projector's rows in among embeddings that already
//! carry Gemma's √d scale, so they are divided by √d here before the engine's own scale.
//!
//! Prompt (`PaliGemmaProcessor`): `<image>` × tokens per picture, `<bos>`, the prompt, `\n`, with
//! no chat template and no start token added by the tokenizer. The whole prompt is the prefix of
//! a prefix-LM: it attends in both directions (`Controls::bidirectional`); generated tokens are
//! causal. Rotary positions start at 1.

use modeldive_core::{bail, Json, Result, Source};

use crate::image::Image;
use crate::linear::Linear;
use crate::vit::{Focus, Vit};
use crate::vit_prep::Prep;

pub struct Pali {
    pub tower: Vit,
    pub proj: Linear,
    pub prep: Prep,
    pub tile: usize,
    pub tokens: usize,
    pub scale: f32,
}

pub fn supports(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("paligemma")
}

impl Pali {
    pub fn load(s: &dyn Source, config: &Json) -> Result<Pali> {
        let folder = s.folder();
        let vc = config.get("vision_config").cloned().unwrap_or_default();
        let prefix = ["model.vision_tower.vision_model.", "vision_tower.vision_model.", "model.vision_tower.", "vision_tower."].into_iter().find(|p| s.info(&format!("{p}embeddings.patch_embedding.weight")).is_ok()).ok_or_else(|| modeldive_core::Error::new("No SigLIP tower (vision_tower.vision_model...) in the weights"))?;
        let mut tower = crate::vit_clip::hf_vision(s, folder.clone(), &vc, prefix, true, None)?;
        tower.map = None;
        tower.projection = None;
        let pname = ["model.multi_modal_projector.linear", "multi_modal_projector.linear"].into_iter().find(|n| s.info(&format!("{n}.weight")).is_ok()).ok_or_else(|| modeldive_core::Error::new("No multi_modal_projector.linear in the weights"))?;
        let bias = format!("{pname}.bias");
        let proj = Linear::load(s, &format!("{pname}.weight"), s.info(&bias).is_ok().then_some(bias.as_str()))?;
        if proj.cols != tower.hidden {
            bail!("The projector expects {} features, the tower gives {}", proj.cols, tower.hidden);
        }
        let tile = tower.grid.0 * tower.patch;
        let prep = crate::vit_clip::hf_prep(&folder, true, tile);
        let d = config.at(&["text_config", "hidden_size"]).and_then(Json::as_f64).unwrap_or(proj.rows as f64);
        Ok(Pali { tokens: tower.grid.0 * tower.grid.1, tower, proj, prep, tile, scale: (1.0 / d.sqrt()) as f32 })
    }

    pub fn shown(&self, image: &Image) -> Image {
        self.prep.apply(image).shown
    }

    pub fn pixels(&self, image: &Image) -> Vec<f32> {
        self.prep.apply(image).values
    }

    /// Projector output (what transformers inserts): `tokens × hidden`.
    pub fn projected(&self, pixels: &[f32]) -> Result<Vec<f32>> {
        let out = self.tower.forward(pixels, self.tile, self.tile, Focus::Class, |_| {})?;
        let d = self.tower.hidden;
        Ok(self.proj.forward(&out.hidden[..out.tokens * d], out.tokens))
    }
}
