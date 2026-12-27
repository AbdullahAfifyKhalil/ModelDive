//! diffusers' `UNet2DConditionModel`: the noise predictor of Stable Diffusion 1.x, 2.x and XL.
//!
//! A sinusoidal timestep embedding (plus SDXL's pooled text and size ids, and the LCM guidance
//! embedding when there is a `cond_proj`), then `conv_in`, down blocks (ResNet blocks that add
//! the time embedding, optional `Transformer2D` blocks reading the text, a stride-2 conv), a
//! mid block, up blocks that concatenate the skips, and `norm → SiLU → conv_out`. Channel
//! counts come from the weight shapes; heads and groups from the config.

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::sd_attn::{CrossMaps, Transformer2D};
use crate::sd_nn::{has, silu, Conv, GroupNorm, Map};

pub struct Resnet {
    pub norm1: GroupNorm,
    pub conv1: Conv,
    pub temb: Option<Linear>,
    pub norm2: GroupNorm,
    pub conv2: Conv,
    pub shortcut: Option<Conv>,
}

impl Resnet {
    pub fn load(s: &dyn Source, p: &str, groups: usize, eps: f32) -> Result<Resnet> {
        let temb = if has(s, &format!("{p}.time_emb_proj.weight")) { Some(Linear::load(s, &format!("{p}.time_emb_proj.weight"), Some(&format!("{p}.time_emb_proj.bias")))?) } else { None };
        let shortcut = if has(s, &format!("{p}.conv_shortcut.weight")) { Some(Conv::same(s, &format!("{p}.conv_shortcut"))?) } else { None };
        Ok(Resnet {
            norm1: GroupNorm::load(s, &format!("{p}.norm1"), groups, eps)?,
            conv1: Conv::same(s, &format!("{p}.conv1"))?,
            temb,
            norm2: GroupNorm::load(s, &format!("{p}.norm2"), groups, eps)?,
            conv2: Conv::same(s, &format!("{p}.conv2"))?,
            shortcut,
        })
    }

    pub fn bytes(&self) -> usize {
        self.conv1.bytes() + self.conv2.bytes() + self.temb.as_ref().map_or(0, Linear::bytes) + self.shortcut.as_ref().map_or(0, Conv::bytes)
    }

    /// `emb` is the time embedding after SiLU.
    pub fn forward(&self, x: &Map, emb: Option<&[f32]>) -> Result<Map> {
        crate::stop::check()?;
        let mut h = self.conv1.forward(&self.norm1.forward(x, true))?;
        if let (Some(t), Some(e)) = (&self.temb, emb) {
            let add = t.forward(e, 1);
            for row in h.data.chunks_mut(h.c) {
                for (v, a) in row.iter_mut().zip(&add) {
                    *v += a;
                }
            }
        }
        let mut h = self.conv2.forward(&self.norm2.forward(&h, true))?;
        match &self.shortcut {
            Some(sc) => h.add(&sc.forward(x)?),
            None => h.add(x),
        }
        Ok(h)
    }
}

pub struct Block {
    pub resnets: Vec<Resnet>,
    pub attns: Vec<Transformer2D>,
    /// Stride-2 conv (down blocks) or nearest 2× then conv (up blocks).
    pub sample: Option<Conv>,
}

impl Block {
    pub fn bytes(&self) -> usize {
        self.resnets.iter().map(Resnet::bytes).sum::<usize>() + self.attns.iter().map(Transformer2D::bytes).sum::<usize>() + self.sample.as_ref().map_or(0, Conv::bytes)
    }
}

/// Where the UNet is, for views that light its path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Down(usize),
    Mid,
    Up(usize),
    Out,
    /// A diffusion transformer's joint (double-stream) block.
    Block(usize),
    /// A Flux single-stream block.
    Single(usize),
}

/// A stage's output as it leaves: its size and mean absolute activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageStat {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub magnitude: f32,
}

impl StageStat {
    fn of(m: &Map) -> StageStat {
        // Every 7th value: the mean of a million activations does not need them all.
        let (mut sum, mut n) = (0f64, 0usize);
        for v in m.data.iter().step_by(7) {
            sum += v.abs() as f64;
            n += 1;
        }
        StageStat { h: m.h, w: m.w, c: m.c, magnitude: (sum / n.max(1) as f64) as f32 }
    }
}

/// What the UNet reports while it runs: a transformer's cross-attention maps (with the stage
/// it is in) or, once per stage as it ends, the stage's output summary.
pub type Probe<'a> = dyn FnMut(Stage, Option<CrossMaps>, Option<StageStat>) + 'a;

/// Extra conditioning SDXL adds to the time embedding.
pub struct Added<'a> {
    pub text_embeds: &'a [f32],
    pub time_ids: &'a [f32],
}

pub struct Unet {
    pub in_channels: usize,
    pub out_channels: usize,
    pub cross_dim: usize,
    pub time_dim: usize,
    pub flip: bool,
    pub shift: f32,
    pub lin1: Linear,
    pub lin2: Linear,
    pub cond_proj: Option<Linear>,
    /// SDXL `text_time`: (time id embedding width, linear_1, linear_2).
    pub add: Option<(usize, Linear, Linear)>,
    pub conv_in: Conv,
    pub down: Vec<Block>,
    pub mid: Block,
    pub up: Vec<Block>,
    pub norm_out: GroupNorm,
    pub conv_out: Conv,
    pub config: Json,
}

fn per_block(config: &Json, key: &str, blocks: usize) -> Option<Vec<usize>> {
    match config.get(key)? {
        Json::Array(a) => Some(a.iter().map(|v| v.as_i64().unwrap_or(1).max(1) as usize).collect()),
        v => v.as_i64().map(|n| vec![n.max(1) as usize; blocks]),
    }
}

/// Sinusoidal embedding of one value, as diffusers' `get_timestep_embedding` (float32).
pub fn timestep_embedding(t: f32, dim: usize, flip: bool, shift: f32) -> Vec<f32> {
    let half = dim / 2;
    let ln = -(10000f64.ln() as f32);
    let freqs: Vec<f32> = (0..half).map(|i| ((ln * i as f32) / (half as f32 - shift)).exp()).collect();
    let args: Vec<f32> = freqs.iter().map(|f| t * f).collect();
    let (sin, cos): (Vec<f32>, Vec<f32>) = args.iter().map(|a| (a.sin(), a.cos())).unzip();
    let mut out = if flip { [cos, sin].concat() } else { [sin, cos].concat() };
    out.resize(dim, 0.0);
    out
}

impl Unet {
    /// An empty UNet for pipelines whose denoiser is a transformer (`Pipeline::flow`).
    pub fn placeholder() -> Unet {
        let lin = || Linear::from_f32(0, 0, Vec::new());
        let conv = || Conv { w: lin(), cin: 0, cout: 0, k: 1, stride: 1, pad: [0; 4] };
        Unet {
            in_channels: 0,
            out_channels: 0,
            cross_dim: 0,
            time_dim: 0,
            flip: true,
            shift: 0.0,
            lin1: lin(),
            lin2: lin(),
            cond_proj: None,
            add: None,
            conv_in: conv(),
            down: Vec::new(),
            mid: Block { resnets: Vec::new(), attns: Vec::new(), sample: None },
            up: Vec::new(),
            norm_out: GroupNorm { groups: 1, eps: 1e-5, weight: Vec::new(), bias: Vec::new() },
            conv_out: conv(),
            config: Json::object(),
        }
    }

    /// `p` is the tensor-name prefix (`unet.` in a diffusers folder).
    pub fn load(s: &dyn Source, p: &str, config: &Json) -> Result<Unet> {
        let n = |x: &str| format!("{p}{x}");
        let groups = config.get("norm_num_groups").and_then(Json::as_i64).unwrap_or(32).max(1) as usize;
        let eps = config.get("norm_eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32;
        let mut blocks = 0;
        while has(s, &n(&format!("down_blocks.{blocks}.resnets.0.conv1.weight"))) {
            blocks += 1;
        }
        if blocks == 0 {
            bail!("No UNet down blocks found (expected {}down_blocks.0.resnets.0.conv1.weight)", p);
        }
        let heads = per_block(config, "num_attention_heads", blocks).or_else(|| per_block(config, "attention_head_dim", blocks)).unwrap_or(vec![8; blocks]);
        if heads.len() < blocks {
            bail!("The UNet config lists {} head counts for {blocks} blocks", heads.len());
        }
        let load_block = |kind: &str, i: usize, h: usize, sample: &str| -> Result<Block> {
            let b = n(&format!("{kind}.{i}"));
            let mut resnets = Vec::new();
            let mut attns = Vec::new();
            let mut j = 0;
            while has(s, &format!("{b}.resnets.{j}.conv1.weight")) {
                resnets.push(Resnet::load(s, &format!("{b}.resnets.{j}"), groups, eps)?);
                j += 1;
            }
            let mut j = 0;
            while has(s, &format!("{b}.attentions.{j}.proj_in.weight")) {
                attns.push(Transformer2D::load(s, &format!("{b}.attentions.{j}"), h, groups)?);
                j += 1;
            }
            let conv = format!("{b}.{sample}.0.conv");
            let sample = if has(s, &format!("{conv}.weight")) {
                Some(if kind == "down_blocks" { Conv::load(s, &conv, 2, [1; 4])? } else { Conv::same(s, &conv)? })
            } else {
                None
            };
            Ok(Block { resnets, attns, sample })
        };
        let down = (0..blocks).map(|i| load_block("down_blocks", i, heads[i], "downsamplers")).collect::<Result<Vec<_>>>()?;
        let up = (0..blocks).map(|i| load_block("up_blocks", i, heads[blocks - 1 - i], "upsamplers")).collect::<Result<Vec<_>>>()?;
        let mid = {
            let b = n("mid_block");
            let mut resnets = Vec::new();
            let mut j = 0;
            while has(s, &format!("{b}.resnets.{j}.conv1.weight")) {
                resnets.push(Resnet::load(s, &format!("{b}.resnets.{j}"), groups, eps)?);
                j += 1;
            }
            let attns = if has(s, &format!("{b}.attentions.0.proj_in.weight")) { vec![Transformer2D::load(s, &format!("{b}.attentions.0"), heads[blocks - 1], groups)?] } else { Vec::new() };
            Block { resnets, attns, sample: None }
        };
        let lin = |x: &str| Linear::load(s, &n(&format!("{x}.weight")), Some(&n(&format!("{x}.bias"))));
        let lin1 = lin("time_embedding.linear_1")?;
        let cond_proj = if has(s, &n("time_embedding.cond_proj.weight")) { Some(Linear::load(s, &n("time_embedding.cond_proj.weight"), None)?) } else { None };
        let add = if has(s, &n("add_embedding.linear_1.weight")) {
            let dim = config.get("addition_time_embed_dim").and_then(Json::as_i64).unwrap_or(256) as usize;
            Some((dim, lin("add_embedding.linear_1")?, lin("add_embedding.linear_2")?))
        } else {
            None
        };
        let conv_in = Conv::same(s, &n("conv_in"))?;
        let conv_out = Conv::same(s, &n("conv_out"))?;
        let cross_dim = down.iter().chain(&up).flat_map(|b| &b.attns).next().or(mid.attns.first()).and_then(|t| t.blocks.first()).map_or(0, |b| b.attn2.k.cols);
        Ok(Unet {
            in_channels: conv_in.cin,
            out_channels: conv_out.cout,
            cross_dim,
            time_dim: lin1.cols,
            flip: config.get("flip_sin_to_cos").and_then(Json::as_bool).unwrap_or(true),
            shift: config.get("freq_shift").and_then(Json::as_f64).unwrap_or(0.0) as f32,
            lin2: lin("time_embedding.linear_2")?,
            lin1,
            cond_proj,
            add,
            conv_in,
            down,
            mid,
            up,
            norm_out: GroupNorm::load(s, &n("conv_norm_out"), groups, eps)?,
            conv_out,
            config: config.clone(),
        })
    }

    pub fn bytes(&self) -> usize {
        self.down.iter().chain(&self.up).map(Block::bytes).sum::<usize>() + self.mid.bytes() + self.conv_in.bytes() + self.conv_out.bytes() + self.lin1.bytes() + self.lin2.bytes() + self.add.as_ref().map_or(0, |a| a.1.bytes() + a.2.bytes())
    }

    /// How many times the picture is halved on the way down.
    pub fn downsamples(&self) -> usize {
        self.down.iter().filter(|b| b.sample.is_some()).count()
    }

    /// The time embedding (before the ResNets' SiLU).
    pub fn embed(&self, t: f32, added: Option<&Added>, guidance: Option<&[f32]>) -> Result<Vec<f32>> {
        let mut e = timestep_embedding(t, self.time_dim, self.flip, self.shift);
        if let (Some(c), Some(g)) = (&self.cond_proj, guidance) {
            if g.len() != c.cols {
                bail!("The guidance embedding has {} values; the UNet expects {}", g.len(), c.cols);
            }
            crate::nn::add(&mut e, &c.forward(g, 1));
        }
        let mut emb = self.lin1.forward(&e, 1);
        silu(&mut emb);
        let mut emb = self.lin2.forward(&emb, 1);
        if let Some((dim, l1, l2)) = &self.add {
            let Some(a) = added else { bail!("This UNet (SDXL) needs the pooled text embedding and the size ids") };
            let mut v = a.text_embeds.to_vec();
            for &id in a.time_ids {
                v.extend(timestep_embedding(id, *dim, self.flip, self.shift));
            }
            if v.len() != l1.cols {
                bail!("The added embedding has {} values; the UNet expects {}", v.len(), l1.cols);
            }
            let mut a = l1.forward(&v, 1);
            silu(&mut a);
            crate::nn::add(&mut emb, &l2.forward(&a, 1));
        }
        Ok(emb)
    }

    /// One noise prediction: `x` is the (scaled) latent, `ctx` the text states
    /// (`tokens × cross_dim`). `probe` hears each stage and, when `maps` is set, the
    /// cross-attention maps of every transformer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, x: &Map, t: f32, ctx: &[f32], tokens: usize, added: Option<&Added>, guidance: Option<&[f32]>, maps: Option<usize>, probe: &mut Probe) -> Result<Map> {
        if x.c != self.in_channels {
            bail!("The UNet reads {} latent channels, got {}", self.in_channels, x.c);
        }
        if self.cross_dim > 0 && ctx.len() != tokens * self.cross_dim {
            bail!("The text states have width {}; this UNet reads {}", ctx.len() / tokens.max(1), self.cross_dim);
        }
        let mut emb = self.embed(t, added, guidance)?;
        silu(&mut emb);
        let emb = Some(emb.as_slice());
        let mut h = self.conv_in.forward(x)?;
        let mut skips = vec![h.clone()];
        for (i, b) in self.down.iter().enumerate() {
            for (j, r) in b.resnets.iter().enumerate() {
                h = r.forward(&h, emb)?;
                if let Some(a) = b.attns.get(j) {
                    let (o, m) = a.forward(&h, ctx, tokens, maps)?;
                    h = o;
                    if m.is_some() {
                        probe(Stage::Down(i), m, None);
                    }
                }
                skips.push(h.clone());
            }
            if let Some(d) = &b.sample {
                h = d.forward(&h)?;
                skips.push(h.clone());
            }
            crate::inner::layer(i, &mut h.data, h.c);
            probe(Stage::Down(i), None, Some(StageStat::of(&h)));
        }
        if let Some(r) = self.mid.resnets.first() {
            h = r.forward(&h, emb)?;
        }
        for (j, a) in self.mid.attns.iter().enumerate() {
            let (o, m) = a.forward(&h, ctx, tokens, maps)?;
            h = o;
            if m.is_some() {
                probe(Stage::Mid, m, None);
            }
            if let Some(r) = self.mid.resnets.get(j + 1) {
                h = r.forward(&h, emb)?;
            }
        }
        crate::inner::layer(self.down.len(), &mut h.data, h.c);
        probe(Stage::Mid, None, Some(StageStat::of(&h)));
        for (i, b) in self.up.iter().enumerate() {
            for (j, r) in b.resnets.iter().enumerate() {
                let Some(skip) = skips.pop() else { bail!("The UNet's up path needs more skip connections than the down path made") };
                if skip.h != h.h || skip.w != h.w {
                    bail!("The picture size must be a multiple of {} latent pixels", 1 << self.downsamples());
                }
                h = r.forward(&h.concat(&skip), emb)?;
                if let Some(a) = b.attns.get(j) {
                    let (o, m) = a.forward(&h, ctx, tokens, maps)?;
                    h = o;
                    if m.is_some() {
                        probe(Stage::Up(i), m, None);
                    }
                }
            }
            if let Some(u) = &b.sample {
                h = u.forward(&h.upsample2())?;
            }
            crate::inner::layer(self.down.len() + 1 + i, &mut h.data, h.c);
            probe(Stage::Up(i), None, Some(StageStat::of(&h)));
        }
        let out = self.conv_out.forward(&self.norm_out.forward(&h, true))?;
        probe(Stage::Out, None, Some(StageStat::of(&out)));
        Ok(out)
    }
}
