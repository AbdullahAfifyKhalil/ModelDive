//! LoRA adapters for Stable Diffusion, merged into the weights while the pipeline loads.
//!
//! Two layouts are read: kohya / A1111 (`lora_unet_<module with _>.lora_down.weight`,
//! `.lora_up.weight`, `.alpha`; text encoders `lora_te_`, SDXL `lora_te1_` / `lora_te2_`) and
//! diffusers / peft (`unet.<module>.lora_A.weight`, `.lora_B.weight`, optional `.alpha`;
//! `text_encoder.<module>`). Each targeted weight becomes `W + strength · alpha / rank · up · down`
//! (alpha defaults to the rank, as peft and kohya both do). The merge happens in a wrapping
//! source, so the base files are never changed and a different strength is just a reload.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, Result, Source, TensorInfo};

#[derive(Default)]
struct Pair {
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
}

/// One LoRA file and the strength it is applied with.
#[derive(Clone, Debug)]
pub struct Adapter {
    pub path: std::path::PathBuf,
    pub strength: f32,
}

/// What a set of adapters changed.
#[derive(Clone, Debug, Default)]
pub struct Applied {
    /// Base weight names that received a delta.
    pub modules: Vec<String>,
    /// LoRA modules that matched no base weight.
    pub unmatched: Vec<String>,
}

pub struct Merged<'a> {
    inner: &'a dyn Source,
    tensors: Vec<TensorInfo>,
    owned: HashMap<String, Vec<f32>>,
    pub applied: Applied,
}

const SUFFIXES: [(&str, u8); 7] = [
    (".lora_down.weight", 0),
    (".lora_up.weight", 1),
    (".lora_A.weight", 0),
    (".lora_B.weight", 1),
    (".lora_A.default.weight", 0),
    (".lora_B.default.weight", 1),
    (".alpha", 2),
];

fn split(name: &str) -> Option<(&str, u8)> {
    SUFFIXES.iter().find_map(|(s, k)| name.strip_suffix(s).map(|m| (m, *k)))
}

/// The LoRA module keys a base weight could be stored under.
fn candidates(base: &str, sdxl: bool) -> Vec<String> {
    let Some(m) = base.strip_suffix(".weight") else { return Vec::new() };
    let mut out = Vec::new();
    if let Some(rest) = m.strip_prefix("unet/") {
        out.push(format!("lora_unet_{}", rest.replace('.', "_")));
        out.push(format!("unet.{rest}"));
        out.push(format!("base_model.model.{rest}"));
    }
    // SD3 / Flux transformers: diffusers / peft (`transformer.<module>`) and kohya
    // (`lora_transformer_…`); original single-file layouts take kohya's `lora_unet_…`.
    if let Some(rest) = m.strip_prefix("transformer/") {
        out.push(format!("transformer.{rest}"));
        out.push(format!("lora_transformer_{}", rest.replace('.', "_")));
        out.push(format!("base_model.model.{rest}"));
    }
    let orig = m.strip_prefix("model.diffusion_model.").unwrap_or(m);
    if ["double_blocks.", "single_blocks.", "joint_blocks.", "final_layer.", "img_in", "txt_in"].iter().any(|p| orig.starts_with(p)) {
        out.push(format!("lora_unet_{}", orig.replace('.', "_")));
        out.push(format!("diffusion_model.{orig}"));
        out.push(format!("transformer.{orig}"));
    }
    for (sub, kohya) in [("text_encoder/", if sdxl { "lora_te1_" } else { "lora_te_" }), ("text_encoder_2/", "lora_te2_")] {
        if let Some(rest) = m.strip_prefix(sub) {
            let full = if rest.starts_with("text_model.") { rest.to_string() } else { format!("text_model.{rest}") };
            let short = full.strip_prefix("text_model.").unwrap_or(&full).to_string();
            let dot = sub.trim_end_matches('/');
            out.push(format!("{kohya}{}", full.replace('.', "_")));
            out.push(format!("{dot}.{full}"));
            out.push(format!("{dot}.{short}"));
        }
    }
    out
}

fn read_all(s: &dyn Source, name: &str) -> Result<(Vec<u64>, Vec<f32>)> {
    let info = s.info(name)?;
    Ok((info.shape.clone(), s.read_range(name, 0, info.numel())?))
}

impl<'a> Merged<'a> {
    pub fn new(inner: &'a dyn Source, adapters: &[Adapter]) -> Result<Merged<'a>> {
        let mut m = Merged { inner, tensors: inner.tensors().to_vec(), owned: HashMap::new(), applied: Applied::default() };
        let sdxl = inner.tensors().iter().any(|t| t.name.starts_with("text_encoder_2/"));
        for a in adapters {
            m.add(&a.path, a.strength, sdxl)?;
        }
        m.applied.modules.sort();
        m.applied.modules.dedup();
        Ok(m)
    }

    fn add(&mut self, path: &Path, strength: f32, sdxl: bool) -> Result<()> {
        let lora = modeldive_core::open(path)?;
        let mut pairs: HashMap<String, Pair> = HashMap::new();
        for t in lora.tensors() {
            if let Some((module, kind)) = split(&t.name) {
                let p = pairs.entry(module.to_string()).or_default();
                match kind {
                    0 => p.down = Some(t.name.clone()),
                    1 => p.up = Some(t.name.clone()),
                    _ => p.alpha = Some(t.name.clone()),
                }
            }
        }
        if pairs.is_empty() {
            bail!("{} holds no LoRA weights (lora_down/lora_up or lora_A/lora_B)", path.display());
        }
        let mut used: Vec<String> = Vec::new();
        let names: Vec<String> = self.tensors.iter().map(|t| t.name.clone()).collect();
        for base in names {
            let Some((key, pair)) = candidates(&base, sdxl).into_iter().find_map(|k| pairs.get(&k).map(|p| (k, p))) else { continue };
            let (Some(down), Some(up)) = (&pair.down, &pair.up) else { continue };
            let (ds, d) = read_all(lora.as_ref(), down)?;
            let (us, u) = read_all(lora.as_ref(), up)?;
            let rank = ds.first().copied().unwrap_or(0) as usize;
            if rank == 0 || us.len() < 2 || us[1] as usize != rank {
                bail!("{key}: up {us:?} and down {ds:?} do not share a rank");
            }
            let out = us[0] as usize;
            let cols = d.len() / rank;
            let info = self.inner.info(&base)?.clone();
            if info.numel() as usize != out * cols {
                bail!("{key}: a {out}×{cols} delta does not fit {base} {:?}", info.shape);
            }
            let alpha = match &pair.alpha {
                Some(a) => lora.read_range(a, 0, 1)?.first().copied().unwrap_or(rank as f32),
                None => rank as f32,
            };
            let scale = strength * alpha / rank as f32;
            let mut w = match self.owned.remove(&base) {
                Some(w) => w,
                None => self.inner.read_range(&base, 0, info.numel())?,
            };
            // up is out × rank (trailing 1×1 dims for convolutions); down is rank × cols.
            let up_stride = u.len() / out;
            for o in 0..out {
                let row = &mut w[o * cols..(o + 1) * cols];
                for r in 0..rank {
                    let f = scale * u[o * up_stride + r];
                    if f != 0.0 {
                        for (x, &dv) in row.iter_mut().zip(&d[r * cols..(r + 1) * cols]) {
                            *x += f * dv;
                        }
                    }
                }
            }
            if let Some(t) = self.tensors.iter_mut().find(|t| t.name == base) {
                t.dtype = "float32".into();
                t.nbytes = info.numel() * 4;
            }
            self.owned.insert(base.clone(), w);
            self.applied.modules.push(base);
            used.push(key);
        }
        let mut unmatched: Vec<String> = pairs.keys().filter(|k| !used.contains(k)).cloned().collect();
        unmatched.sort();
        self.applied.unmatched.extend(unmatched);
        Ok(())
    }
}

impl Source for Merged<'_> {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        match self.owned.get(name) {
            Some(v) => {
                let (a, b) = (start as usize, (start + count) as usize);
                if b > v.len() {
                    bail!("{name}: range past the end");
                }
                Ok(v[a..b].to_vec())
            }
            None => self.inner.read_range(name, start, count),
        }
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        if self.owned.contains_key(name) {
            bail!("{name}: raw bytes are not available after a LoRA merge");
        }
        self.inner.read_bytes(name, start, count)
    }
    fn mapped(&self, name: &str) -> Option<modeldive_core::map::Mapped> {
        if self.owned.contains_key(name) {
            return None;
        }
        self.inner.mapped(name)
    }
    fn quantized(&self, name: &str) -> Option<(u32, modeldive_core::map::Mapped)> {
        if self.owned.contains_key(name) {
            return None;
        }
        self.inner.quantized(name)
    }
}
