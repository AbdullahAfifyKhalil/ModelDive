//! Turning what a person gives (a picture, a sentence, numbers) into the network's input tensor.

use std::path::Path;

use super::{Network, Port, Tensor};
use crate::image::Image;
use modeldive_core::{bail, Result};

/// What the first input wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wants {
    /// [N, C, H, W]
    Picture { channels: usize, height: usize, width: usize },
    /// Token ids for an embedding.
    Tokens,
    /// [N, C, T, H, W]: a short clip (video networks, 3-D convolutions).
    Clip { channels: usize, frames: usize, height: usize, width: usize },
    /// A sequence of `features`-wide steps.
    Sequence { features: usize },
    /// One flat vector.
    Vector { width: usize },
}

impl Network {
    pub fn wants(&self) -> Wants {
        let Some(p) = self.inputs.first() else { return Wants::Vector { width: 1 } };
        if p.integer {
            return Wants::Tokens;
        }
        if let Some((channels, height, width)) = self.picture_input() {
            return Wants::Picture { channels, height, width };
        }
        if let [_, Some(c), t, h, w] = p.dims.as_slice() {
            if *c <= 4 {
                return Wants::Clip { channels: *c, frames: t.unwrap_or(16), height: h.unwrap_or(112), width: w.unwrap_or(112) };
            }
        }
        if self.family == super::Family::Recurrent || p.dims.iter().any(Option::is_none) && p.dims.len() >= 2 {
            return Wants::Sequence { features: p.dims.last().copied().flatten().unwrap_or(1) };
        }
        Wants::Vector { width: p.dims.iter().map(|d| d.unwrap_or(1)).product() }
    }

    /// Whether pictures are given to this network with ImageNet's mean and spread taken out
    /// (colour classifiers of the usual size), rather than as plain 0..1 values.
    pub fn imagenet_normalised(&self) -> bool {
        // Batch-less inputs ([C, H, W]) belong to detection models, which normalise inside.
        matches!(self.wants(), Wants::Picture { channels: 3, height, .. } if height >= 128) && self.inputs.first().is_some_and(|p| p.dims.len() == 4)
    }

    /// The mean and spread taken out of each colour: ImageNet's for large colour pictures,
    /// Kinetics' for colour clips, none otherwise.
    pub fn picture_norm(&self) -> ([f32; 3], [f32; 3]) {
        match self.wants() {
            Wants::Clip { channels: 3, .. } => ([0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]),
            _ if self.imagenet_normalised() => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            _ => ([0.0; 3], [1.0; 3]),
        }
    }

    /// A clip made from one picture: each frame slides it a little to the left, so the network
    /// sees steady motion.
    pub fn clip_tensor(&self, image: &Image) -> Result<Tensor> {
        let Wants::Clip { channels, frames, height, width } = self.wants() else { bail!("This network does not take a clip") };
        let img = image.resize(width, height);
        let plane = width * height;
        let (mean, std) = self.picture_norm();
        let mut data = vec![0f32; channels * frames * plane];
        for t in 0..frames {
            let shift = t * 2;
            for y in 0..height {
                for x in 0..width {
                    let px = &img.rgb[(y * width + (x + shift) % width) * 3..][..3];
                    for c in 0..channels {
                        let v = if channels == 1 { (px[0] + px[1] + px[2]) / (3.0 * 255.0) } else { (px[c.min(2)] / 255.0 - mean[c.min(2)]) / std[c.min(2)] };
                        data[(c * frames + t) * plane + y * width + x] = v;
                    }
                }
            }
        }
        Ok(Tensor::new(vec![1, channels, frames, height, width], data))
    }

    /// A picture as the input tensor: resized, 0..1 (grey when the network has one channel).
    pub fn picture_tensor(&self, image: &Image) -> Result<Tensor> {
        let Wants::Picture { channels, height, width } = self.wants() else { bail!("This network does not take a picture") };
        let img = image.resize(width, height);
        let plane = width * height;
        let mut data = vec![0f32; channels * plane];
        let (mean, std) = self.picture_norm();
        for i in 0..plane {
            let px = &img.rgb[i * 3..i * 3 + 3];
            if channels == 1 {
                data[i] = (px[0] + px[1] + px[2]) / (3.0 * 255.0);
            } else {
                for c in 0..channels.min(3) {
                    data[c * plane + i] = (px[c] / 255.0 - mean[c]) / std[c];
                }
            }
        }
        let shape = if self.inputs[0].dims.len() == 3 { vec![channels, height, width] } else { vec![1, channels, height, width] };
        Ok(Tensor::new(shape, data))
    }

    /// Token ids for a piece of text: by the vocabulary when there is one (characters or words),
    /// else typed integers, else character codes.
    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let rows = self.embedding.as_ref().and_then(|e| self.weights.get(e)).map_or(256, |t| t.shape[0]);
        let text = text.trim_end_matches(['\n', '\r']);
        if !self.vocab.is_empty() {
            // Special entries (<pad>, [CLS], …) do not make a character vocabulary a word one.
            let special = |v: &str| (v.starts_with('<') && v.ends_with('>')) || (v.starts_with('[') && v.ends_with(']'));
            let by_char = self.vocab.iter().all(|v| v.chars().count() <= 1 || special(v));
            let find = |s: &str| self.vocab.iter().position(|v| v == s).or_else(|| self.vocab.iter().position(|v| v.eq_ignore_ascii_case(s)));
            let unknown = find("<unk>").or_else(|| find("[UNK]")).unwrap_or(0);
            return if by_char {
                let space = find(" ").or_else(|| find("<space>")).or_else(|| find("▁")).or_else(|| find("␣"));
                text.chars().map(|c| if c == ' ' { space } else { find(&c.to_lowercase().to_string()).or_else(|| find(&c.to_string())) }.unwrap_or(unknown)).collect()
            } else {
                text.split_whitespace().map(|w| find(w).unwrap_or(unknown)).collect()
            };
        }
        let numbers: Vec<Option<usize>> = text.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().ok()).collect();
        if !numbers.is_empty() && numbers.iter().all(Option::is_some) {
            return numbers.into_iter().flatten().map(|v| v.min(rows - 1)).collect();
        }
        text.chars().map(|c| (c as usize) % rows).collect()
    }

    /// Token inputs of a fixed length the graph does not declare (its Reshapes hold the length
    /// it was exported with): the text padded with the network's padding token, or cut when no
    /// longer length works, until the network accepts it. Large networks are left as they are:
    /// trying them costs a whole pass.
    pub fn fit_tokens(&self, feeds: Vec<(String, Tensor)>) -> Vec<(String, Tensor)> {
        let small = self.weights.values().map(|t| t.data.len()).sum::<usize>() < 20_000_000;
        if !matches!(self.wants(), Wants::Tokens) || feeds.len() != 1 || !small || self.run(feeds.clone(), &mut |_| super::Flow::Continue).is_ok() {
            return feeds;
        }
        let (name, t) = &feeds[0];
        let n = t.data.len();
        let mut sizes = vec![8usize, 10, 16, 20, 25, 32, 50, 64, 100, 128, 256];
        // The nearest longer length first, then the longest that is shorter.
        sizes.sort_by_key(|&l| if l >= n { l } else { 100_000 - l });
        for len in sizes {
            let mut d = t.data.clone();
            d.resize(len, self.pad_value());
            let mut shape = t.shape.clone();
            if let Some(l) = shape.last_mut() {
                *l = len;
            }
            let f = vec![(name.clone(), Tensor::new(shape, d))];
            if self.run(f.clone(), &mut |_| super::Flow::Continue).is_ok() {
                return f;
            }
        }
        feeds
    }

    /// The token shown for an id.
    pub fn token(&self, id: usize) -> String {
        match self.vocab.get(id) {
            Some(t) => t.clone(),
            None => char::from_u32(id as u32).filter(|c| !c.is_control()).map_or(format!("#{id}"), |c| c.to_string()),
        }
    }

    /// Lay `values` (steps × features, row by row) out the way the input port wants them.
    pub fn sequence_tensor(&self, values: &[f32]) -> Tensor {
        let p = &self.inputs[0];
        let features = p.dims.last().copied().flatten().unwrap_or(1).max(1);
        let steps = (values.len() / features).max(1);
        let mut data = values[..(steps * features).min(values.len())].to_vec();
        data.resize(steps * features, 0.0);
        Tensor::new(sequence_shape(p, steps, features), data)
    }

    /// The input tensor for a file: a picture, a text, or numbers (CSV or whitespace separated).
    pub fn feed_file(&self, path: &Path) -> Result<Vec<(String, Tensor)>> {
        if self.inputs.is_empty() {
            bail!("This network has no inputs");
        }
        let name = self.inputs.first().map(|p| p.name.clone()).unwrap_or_default();
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let picture = matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "heic" | "gif" | "bmp" | "tif" | "tiff" | "webp" | "ppm");
        match self.wants() {
            Wants::Picture { .. } if picture => Ok(vec![(name, self.picture_tensor(&crate::image::open(path)?)?)]),
            Wants::Clip { .. } if picture => Ok(vec![(name, self.clip_tensor(&crate::image::open(path)?)?)]),
            Wants::Vector { width } if picture => {
                // A small picture for a flat input (8×8 or 28×28 digits).
                let side = (width as f32).sqrt().round() as usize;
                if side * side != width {
                    bail!("This network takes {width} numbers, not a picture");
                }
                let img = crate::image::open(path)?.resize(side, side);
                let data = img.rgb.chunks(3).map(|p| (p[0] + p[1] + p[2]) / (3.0 * 255.0)).collect();
                Ok(vec![(name, Tensor::new(self.inputs[0].concrete(1), data))])
            }
            _ => self.feed_text(&std::fs::read_to_string(path)?),
        }
    }

    /// The input for typed text: tokens for an embedding, else numbers.
    pub fn feed_text(&self, text: &str) -> Result<Vec<(String, Tensor)>> {
        if self.inputs.is_empty() {
            bail!("This network has no inputs");
        }
        let name = self.inputs.first().map(|p| p.name.clone()).unwrap_or_default();
        match self.wants() {
            Wants::Tokens => {
                let ids = self.tokenize(text);
                if ids.is_empty() {
                    bail!("There is no text to read");
                }
                let p = &self.inputs[0];
                let shape = if p.dims.len() == 2 { vec![1, ids.len()] } else { vec![ids.len()] };
                Ok(vec![(name, Tensor::new(shape, ids.into_iter().map(|v| v as f32).collect()))])
            }
            wants => {
                let values = numbers(text);
                if values.is_empty() {
                    bail!("No numbers found in the input");
                }
                // Several fixed-shape inputs: the numbers fill them in order when the count matches.
                if self.inputs.len() > 1 && self.inputs.iter().all(|p| p.dims.iter().skip(1).all(Option::is_some)) {
                    let sizes: Vec<usize> = self.inputs.iter().map(|p| p.concrete(1).iter().product::<usize>()).collect();
                    if sizes.iter().sum::<usize>() == values.len() {
                        let mut at = 0;
                        return Ok(self.inputs.iter().zip(&sizes).map(|(p, &n)| {
                            let part = values[at..at + n].to_vec();
                            at += n;
                            (p.name.clone(), Tensor::new(p.concrete(1), part))
                        }).collect());
                    }
                }
                // Exactly as many numbers as a fixed-shape input holds: that shape.
                let p = &self.inputs[0];
                if p.dims.iter().skip(1).all(Option::is_some) && p.dims.len() >= 2 && values.len() == p.concrete(1).iter().product::<usize>() && !matches!(wants, Wants::Sequence { .. }) {
                    return Ok(vec![(name, Tensor::new(p.concrete(1), values))]);
                }
                match wants {
                    Wants::Clip { channels, frames, height, width } => {
                        let n = channels * frames * height * width;
                        if values.len() != n {
                            bail!("This network takes a clip of {n} numbers; {} were given", values.len());
                        }
                        Ok(vec![(name, Tensor::new(vec![1, channels, frames, height, width], values))])
                    }
                    Wants::Vector { width } => {
                        if values.len() != width {
                            bail!("This network takes {width} numbers; {} were given", values.len());
                        }
                        Ok(vec![(name, Tensor::new(self.inputs[0].concrete(1), values))])
                    }
                    _ => Ok(vec![(name, self.sequence_tensor(&values))]),
                }
            }
        }
    }
}

/// Every number in a text, in order (commas, spaces, tabs and new lines all separate).
pub fn numbers(text: &str) -> Vec<f32> {
    text.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|s| !s.is_empty()).filter_map(|s| s.parse::<f32>().ok()).collect()
}

/// A test signal: a sine sweep with a little noise, `steps × features`.
pub fn signal(steps: usize, features: usize, kind: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut noise = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(steps * features);
    for t in 0..steps {
        for f in 0..features {
            let phase = t as f32 * 0.18 + f as f32 * 0.7;
            out.push(match kind {
                0 => phase.sin(),
                1 => phase.sin().signum(),
                2 => (phase / std::f32::consts::TAU).fract() * 2.0 - 1.0,
                _ => noise() * 0.8,
            });
        }
    }
    out
}

fn sequence_shape(p: &Port, steps: usize, features: usize) -> Vec<usize> {
    match p.dims.len() {
        0 | 1 => if features <= 1 { vec![steps] } else { vec![steps, features] },
        2 => vec![steps, features],
        _ => {
            // [1, T, F] (batch first) or [T, 1, F]: the free dimension is time; a fixed shape
            // (an OpenVINO IR reshaped to one length) keeps time where its length already is.
            let free = p.dims.iter().position(Option::is_none).or_else(|| p.dims[..p.dims.len() - 1].iter().rposition(|&d| d == Some(steps))).unwrap_or(0);
            let mut s = vec![1; p.dims.len()];
            s[free] = steps;
            if let Some(last) = s.last_mut() {
                *last = features;
            }
            s
        }
    }
}
