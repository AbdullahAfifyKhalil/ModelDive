//! LoRA adapters on a frozen loaded model (`model::Model`): which projections get one (PEFT's
//! `target_modules` rules), the adapter path on the tape (`y = W x + s · B A dropout(x)`,
//! `s = α / r` or `α / √r` with rsLoRA), saving and loading in PEFT's format
//! (`adapter_config.json` + `adapter_model.safetensors`), and installing an adapter into the
//! model's matrices for inference without a reload (`linear::set_adapters`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use modeldive_core::{bail, obj, Error, Json, Result};

use super::llm::{linear_of, Role, ROLES};
use super::params::{read_all, Params, Rng};
use super::tape::{Id, Tape};
use crate::linear::{LoraDelta, Linear};
use crate::model::Model;

#[derive(Debug, Clone)]
pub struct LoraConfig {
    pub r: usize,
    pub alpha: f32,
    pub dropout: f32,
    /// PEFT `target_modules`: names matched as the whole module name or its last parts
    /// (`q_proj`, `self_attn.q_proj`), `*` globs over the full name, or `all-linear`.
    pub targets: Vec<String>,
    pub rslora: bool,
    /// Only these layers (PEFT `layers_to_transform`); None = all.
    pub layers: Option<Vec<usize>>,
    pub seed: u64,
}

impl Default for LoraConfig {
    fn default() -> Self {
        LoraConfig { r: 8, alpha: 16.0, dropout: 0.0, targets: vec!["q_proj".into(), "k_proj".into(), "v_proj".into(), "o_proj".into()], rslora: false, layers: None, seed: 0 }
    }
}

/// Glob with `*` (any run) and `?` (one character). O(N·M) worst-case two-pointer matcher.
pub fn glob(pat: &str, s: &str) -> bool {
    let (p, s) = (pat.as_bytes(), s.as_bytes());
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        if self.r == 0 {
            return 0.0;
        }
        if self.rslora {
            self.alpha / (self.r as f32).sqrt()
        } else {
            self.alpha / self.r as f32
        }
    }
    /// Whether the module `model.layers.{layer}.{role.module()}` gets an adapter.
    pub fn matches(&self, layer: usize, role: Role) -> bool {
        if self.layers.as_ref().is_some_and(|l| !l.contains(&layer)) {
            return false;
        }
        let full = format!("model.layers.{layer}.{}", role.module());
        self.targets.iter().any(|t| {
            t == "all-linear" || t == "all" || full == *t || full.ends_with(&format!(".{t}")) || (t.contains('*') && (glob(t, &full) || glob(t, role.short())))
        })
    }
    pub fn from_json(j: &Json) -> LoraConfig {
        let d = LoraConfig::default();
        let targets = match j.get("target_modules").or_else(|| j.get("targets")) {
            Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).map(String::from).collect(),
            Some(Json::Str(s)) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
            _ => d.targets.clone(),
        };
        LoraConfig {
            r: j.get("r").or_else(|| j.get("rank")).and_then(Json::as_i64).map(|v| v.max(1) as usize).unwrap_or(d.r),
            alpha: j.get("lora_alpha").or_else(|| j.get("alpha")).and_then(Json::as_f64).map(|v| v as f32).unwrap_or(d.alpha),
            dropout: j.get("lora_dropout").or_else(|| j.get("dropout")).and_then(Json::as_f64).map(|v| v as f32).unwrap_or(0.0),
            targets,
            rslora: j.get("use_rslora").or_else(|| j.get("rslora")).and_then(Json::as_bool).unwrap_or(false),
            layers: match j.get("layers_to_transform") {
                Some(Json::Array(a)) => Some(a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()),
                _ => None,
            },
            seed: j.get("seed").and_then(Json::as_i64).unwrap_or(0) as u64,
        }
    }
    /// PEFT's `adapter_config.json`.
    pub fn peft_json(&self, base: &str) -> Json {
        obj! {
            "peft_type" => "LORA", "task_type" => "CAUSAL_LM", "base_model_name_or_path" => base,
            "r" => self.r, "lora_alpha" => self.alpha as f64, "lora_dropout" => self.dropout as f64,
            "target_modules" => Json::Array(self.targets.iter().map(|t| Json::from(t.as_str())).collect()),
            "use_rslora" => self.rslora, "use_dora" => false, "bias" => "none", "fan_in_fan_out" => false,
            "inference_mode" => true, "init_lora_weights" => true, "modules_to_save" => Json::Null,
            "layers_to_transform" => self.layers.as_ref().map_or(Json::Null, |l| Json::Array(l.iter().map(|&v| Json::from(v)).collect())),
            "rank_pattern" => Json::object(), "alpha_pattern" => Json::object(), "revision" => Json::Null,
        }
    }
}

/// PEFT's tensor name for an adapter matrix.
pub fn tensor_name(layer: usize, role: Role, b: bool) -> String {
    format!("base_model.model.model.layers.{layer}.{}.lora_{}.weight", role.module(), if b { "B" } else { "A" })
}

/// (layer, role, is B) from a PEFT tensor name (with or without the adapter name).
pub fn parse_name(name: &str) -> Option<(usize, Role, bool)> {
    let rest = &name[name.find("layers.")? + 7..];
    let dot = rest.find('.')?;
    let layer: usize = rest[..dot].parse().ok()?;
    let rest = &rest[dot + 1..];
    let k = rest.find(".lora_")?;
    let role = Role::from_module(&rest[..k])?;
    let b = rest[k + 6..].starts_with('B');
    Some((layer, role, b))
}

/// Row permutation between Hugging Face q/k order and llama.cpp's (Llama-architecture GGUFs
/// store q/k rows interleaved for their rotary layout). `to_gguf` maps HF → GGUF.
pub fn permute_rows(m: &[f32], heads: usize, cols: usize, to_gguf: bool) -> Vec<f32> {
    if cols == 0 || heads == 0 || m.is_empty() {
        return m.to_vec();
    }
    let rows = m.len() / cols;
    let hd = rows / heads;
    let half = hd / 2;
    if rows != heads * hd || half * 2 != hd || m.len() != rows * cols {
        return m.to_vec();
    }
    let mut out = vec![0f32; m.len()];
    for h in 0..heads {
        for j in 0..2 {
            for k in 0..half {
                let hf = h * hd + j * half + k;
                let gg = h * hd + k * 2 + j;
                let (src, dst) = if to_gguf { (hf, gg) } else { (gg, hf) };
                out[dst * cols..(dst + 1) * cols].copy_from_slice(&m[src * cols..(src + 1) * cols]);
            }
        }
    }
    out
}

/// Whether a model opened from `path` keeps q/k rows in llama.cpp's order: a GGUF (file or
/// split-GGUF folder) of a model with interleaved rotary pairs.
pub fn qk_permuted(model: &Model, path: &Path) -> bool {
    let is_gguf = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        || (path.is_dir()
            && std::fs::read_dir(path)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .any(|e| e.path().extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("gguf"))));
    is_gguf && model.blocks.iter().any(|b| b.attention.rope.as_ref().is_some_and(|r| r.style == crate::ops::RopeStyle::Interleaved))
}

fn layer_qk_interleaved(model: &Model, layer: usize) -> bool {
    model.blocks.get(layer).and_then(|b| b.attention.rope.as_ref()).is_some_and(|r| r.style == crate::ops::RopeStyle::Interleaved)
}

fn pattern_lookup(pat: &Json, layer: usize, role: Role) -> Option<f32> {
    let obj = pat.as_object()?;
    let full = format!("model.layers.{layer}.{}", role.module());
    let short = role.short();
    let suffix = format!(".{}", role.module());
    let short_suffix = format!(".{short}");
    for (k, v) in obj {
        let Some(val) = v.as_f64() else { continue };
        if k == &full || k == role.module() || k == short || full.ends_with(&format!(".{k}")) || (k.contains('*') && (glob(k, &full) || glob(k, short))) || k.ends_with(&suffix) || k.ends_with(&short_suffix) {
            return Some(val as f32);
        }
    }
    None
}

/// A set of LoRA adapters for one model.
#[derive(Debug, Clone)]
pub struct Adapter {
    pub cfg: LoraConfig,
    /// lora_A `[r, in]` and lora_B `[out, r]` per adapted module, named as PEFT saves them.
    pub params: Params,
    pub slots: BTreeMap<(usize, Role), (usize, usize)>,
    /// Optional per-module alpha overrides from PEFT `alpha_pattern`.
    slot_alpha: BTreeMap<(usize, Role), f32>,
    /// Off = the frozen base (the DPO reference).
    pub enabled: bool,
    /// The model's q/k rows are in llama.cpp order (a Llama GGUF): B rows are permuted on save/load.
    pub qk_permuted: bool,
}

impl Adapter {
    /// New adapters: A as PEFT initialises it (kaiming-uniform a=√5 → U(±1/√in)), B = 0.
    pub fn new(model: &Model, cfg: LoraConfig) -> Result<Adapter> {
        let mut rng = Rng::new(cfg.seed ^ 0x10ba);
        let mut params = Params::default();
        let mut slots = BTreeMap::new();
        for l in 0..model.blocks.len() {
            for role in ROLES {
                if !cfg.matches(l, role) {
                    continue;
                }
                let Some(w) = linear_of(model, l, role) else { continue };
                if w.rows == 0 {
                    continue;
                }
                let a = params.uniform(&tensor_name(l, role, false), &[cfg.r, w.cols], w.cols, &mut rng);
                let b = params.constant(&tensor_name(l, role, true), &[w.rows, cfg.r], 0.0);
                params.list[a].no_decay = false;
                params.list[b].no_decay = false;
                slots.insert((l, role), (a, b));
            }
        }
        if slots.is_empty() {
            bail!("No module matches the target modules {:?}", cfg.targets);
        }
        Ok(Adapter { cfg, params, slots, slot_alpha: BTreeMap::new(), enabled: true, qk_permuted: false })
    }

    pub fn trainable(&self) -> usize {
        self.params.trainable_count()
    }

    fn slot_rank(&self, a: usize) -> usize {
        self.params.list[a].shape.first().copied().unwrap_or(self.cfg.r)
    }

    fn slot_scale(&self, key: (usize, Role), a: usize) -> f32 {
        let r = self.slot_rank(a);
        if r == 0 {
            return 0.0;
        }
        let alpha = self.slot_alpha.get(&key).copied().unwrap_or(self.cfg.alpha);
        if self.cfg.rslora {
            alpha / (r as f32).sqrt()
        } else {
            alpha / r as f32
        }
    }

    /// The adapted projection on the tape.
    pub fn project<'a>(&self, tape: &mut Tape<'a>, layer: usize, role: Role, x: Id, w: &'a Linear) -> Id {
        let base = tape.frozen(x, w);
        let Some(&(a, b)) = self.slots.get(&(layer, role)).filter(|_| self.enabled) else { return base };
        let xd = if self.cfg.dropout > 0.0 && tape.training { tape.dropout(x, self.cfg.dropout) } else { x };
        let pa = self.params.on(tape, a);
        let pb = self.params.on(tape, b);
        let m = tape.linear(xd, pa, None);
        let d = tape.linear(m, pb, None);
        let d = tape.scale(d, self.slot_scale((layer, role), a));
        tape.add(base, d)
    }

    /// ‖s·B·A‖_F per adapted module (through the r×r Gram matrices; no full matrix).
    pub fn norms(&self) -> Vec<((usize, Role), f32)> {
        self.slots
            .iter()
            .map(|(&k, &(a, b))| {
                let (av, bv) = (&self.params.list[a].value, &self.params.list[b].value);
                let r = self.slot_rank(a);
                let s = self.slot_scale(k, a) as f64;
                if r == 0 {
                    return (k, 0.0);
                }
                let cols = av.len() / r;
                let rows = bv.len() / r;
                // tr(BᵀB · AAᵀ)
                let mut aa = vec![0f64; r * r];
                for i in 0..r {
                    for j in 0..r {
                        aa[i * r + j] = (0..cols).map(|c| av[i * cols + c] as f64 * av[j * cols + c] as f64).sum();
                    }
                }
                let mut tr = 0f64;
                for i in 0..r {
                    for j in 0..r {
                        let bb: f64 = (0..rows).map(|o| bv[o * r + i] as f64 * bv[o * r + j] as f64).sum();
                        tr += bb * aa[j * r + i];
                    }
                }
                (k, (s * tr.max(0.0).sqrt()) as f32)
            })
            .collect()
    }

    /// Mean adapter norm per role (the live chart's series).
    pub fn norms_by_role(&self) -> Vec<(Role, f32)> {
        let mut acc: BTreeMap<Role, (f32, usize)> = BTreeMap::new();
        for ((_, role), n) in self.norms() {
            let e = acc.entry(role).or_default();
            e.0 += n;
            e.1 += 1;
        }
        acc.into_iter().map(|(r, (s, c))| (r, s / c.max(1) as f32)).collect()
    }

    fn heads_for(model: &Model, layer: usize, role: Role) -> usize {
        let a = &model.blocks[layer].attention;
        if role == Role::Q {
            a.heads
        } else {
            a.kv_heads
        }
    }

    /// Writes `adapter_config.json` + `adapter_model.safetensors` into `dir`.
    pub fn save_peft(&self, model: &Model, dir: &Path, base: &str) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut rank_pat = Json::object();
        let mut alpha_pat = Json::object();
        for (&(l, role), &(a, b)) in &self.slots {
            let pa = &self.params.list[a];
            let pb = &self.params.list[b];
            let r = self.slot_rank(a);
            if r != self.cfg.r {
                rank_pat.insert(format!("model.layers.{l}.{}", role.module()), r);
            }
            if let Some(&al) = self.slot_alpha.get(&(l, role)) {
                if (al - self.cfg.alpha).abs() > 1e-6 {
                    alpha_pat.insert(format!("model.layers.{l}.{}", role.module()), al as f64);
                }
            }
            let mut bv = pb.value.to_vec();
            if self.qk_permuted && matches!(role, Role::Q | Role::K) && layer_qk_interleaved(model, l) {
                bv = permute_rows(&bv, Self::heads_for(model, l, role), r, false);
            }
            tensors.push((pa.name.clone(), pa.shape.clone(), pa.value.to_vec()));
            tensors.push((pb.name.clone(), pb.shape.clone(), bv));
        }
        let refs: Vec<(String, Vec<usize>, &[f32])> = tensors.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
        crate::interp::write_safetensors(&dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")])?;
        let mut cfg_json = self.cfg.peft_json(base);
        cfg_json.insert("rank_pattern", rank_pat);
        cfg_json.insert("alpha_pattern", alpha_pat);
        crate::interp::write_atomic(&dir.join("adapter_config.json"), cfg_json.to_pretty().as_bytes())?;
        Ok(())
    }

    /// Opens a PEFT adapter folder (or its safetensors file) for `model`.
    pub fn load_peft(model: &Model, path: &Path, qk_permuted: bool) -> Result<Adapter> {
        let (dir, file) = if path.is_dir() { (path.to_path_buf(), path.join("adapter_model.safetensors")) } else { (path.parent().unwrap_or(Path::new(".")).to_path_buf(), path.to_path_buf()) };
        let cfg_json = std::fs::read_to_string(dir.join("adapter_config.json")).ok().and_then(|s| Json::parse(&s).ok()).unwrap_or_else(Json::object);
        let has_cfg_r = cfg_json.get("r").or_else(|| cfg_json.get("rank")).and_then(Json::as_i64).is_some();
        let mut cfg = LoraConfig::from_json(&cfg_json);
        let alpha_pat = cfg_json.get("alpha_pattern").cloned().unwrap_or_else(Json::object);
        let tensors = read_all(&file)?;
        let mut params = Params::default();
        let mut found: BTreeMap<(usize, Role), (Option<usize>, Option<usize>)> = BTreeMap::new();
        let mut first_r: Option<usize> = None;
        for (name, shape, v) in tensors {
            let Some((l, role, is_b)) = parse_name(&name) else { continue };
            if l >= model.blocks.len() {
                bail!("{name}: the model has {} layers", model.blocks.len());
            }
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                bail!("{name}: expected a 2-D LoRA tensor, got shape {shape:?}");
            }
            let w = linear_of(model, l, role).ok_or_else(|| Error::new(format!("{name}: no such projection in this model")))?;
            let (rows, cols) = (shape[0], shape[1]);
            if (is_b && rows != w.rows) || (!is_b && cols != w.cols) {
                bail!("{name}: shape {shape:?} does not fit the model's {}×{}", w.rows, w.cols);
            }
            if !is_b && first_r.is_none() {
                first_r = Some(rows);
            }
            let v = if is_b && qk_permuted && matches!(role, Role::Q | Role::K) && layer_qk_interleaved(model, l) {
                permute_rows(&v, Self::heads_for(model, l, role), cols, true)
            } else {
                v
            };
            let i = params.add(&tensor_name(l, role, is_b), &shape, v);
            params.list[i].no_decay = false;
            let e = found.entry((l, role)).or_default();
            if is_b {
                e.1 = Some(i);
            } else {
                e.0 = Some(i);
            }
        }
        if !has_cfg_r {
            if let Some(r) = first_r {
                cfg.r = r;
            }
        }
        let mut slots = BTreeMap::new();
        let mut slot_alpha = BTreeMap::new();
        for (k, (a, b)) in found {
            let (Some(a), Some(b)) = (a, b) else { continue };
            let ra = params.list[a].shape[0];
            let rb = params.list[b].shape[1];
            if ra != rb {
                bail!("LoRA rank mismatch for layer {} {}: lora_A has rank {ra}, lora_B has rank {rb}", k.0, k.1.module());
            }
            if let Some(al) = pattern_lookup(&alpha_pat, k.0, k.1) {
                slot_alpha.insert(k, al);
            }
            slots.insert(k, (a, b));
        }
        if slots.is_empty() {
            bail!("{}: no LoRA tensors found", file.display());
        }
        Ok(Adapter { cfg, params, slots, slot_alpha, enabled: true, qk_permuted })
    }

    /// The adapters as inference deltas keyed by the model's matrices (`Linear::key`).
    pub fn deltas(&self, model: &Model) -> HashMap<usize, Arc<LoraDelta>> {
        let mut m = HashMap::new();
        for (&(l, role), &(a, b)) in &self.slots {
            let Some(w) = linear_of(model, l, role) else { continue };
            let r = self.slot_rank(a);
            let scale = self.slot_scale((l, role), a);
            m.insert(w.key(), Arc::new(LoraDelta { a: self.params.list[a].value.to_vec(), b: self.params.list[b].value.to_vec(), r, scale }));
        }
        m
    }

    /// Installs these adapters into `model` for inference (replacing any installed ones).
    pub fn install(&self, model: &Model) {
        crate::linear::set_adapters(Some(self.deltas(model)));
    }
}

/// Removes every installed adapter.
pub fn uninstall() {
    crate::linear::set_adapters(None);
}
