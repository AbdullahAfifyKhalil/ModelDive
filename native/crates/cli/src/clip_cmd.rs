//! `modeldive clip MODEL [--image FILE]... [--pixels FILE H W]... [--text TEXT]... [--zeroshot LABELS_FILE IMAGE...]`:
//! image and text embeddings, token ids and the pair scores of a CLIP / SigLIP model.

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::clip::Clip;

fn floats(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|&x| Json::from(x as f64)).collect())
}

fn pixels(file: &str, h: &str, w: &str) -> Result<(Vec<f32>, usize, usize)> {
    let bytes = std::fs::read(file)?;
    let (h, w): (usize, usize) = (h.parse().map_err(|_| Error::new("bad height"))?, w.parse().map_err(|_| Error::new("bad width"))?);
    let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let expected = 3usize.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| Error::new(format!("image dimensions {h} x {w} overflow")))?;
    if v.len() != expected {
        return Err(Error::new(format!("{} values, expected 3 x {h} x {w}", v.len())));
    }
    Ok((v, h, w))
}

pub fn clip_cmd(model: &std::path::Path, rest: &[String]) -> Result<Json> {
    let clip = Clip::open(model)?;
    let mut images = Vec::new();
    let mut image_embeds = Vec::new();
    let mut texts = Vec::new();
    let mut text_embeds = Vec::new();
    let mut i = 0;
    let started = std::time::Instant::now();
    let arg = |k: usize| rest.get(k).cloned().ok_or_else(|| Error::new("missing argument"));
    while i < rest.len() {
        match rest[i].as_str() {
            "--image" | "--pixels" => {
                let (values, h, w, dump) = if rest[i] == "--image" {
                    let img = modeldive_engine::image::open(std::path::Path::new(&arg(i + 1)?))?;
                    let px = clip.prepare(&img);
                    i += 2;
                    (px.values, px.height, px.width, true)
                } else {
                    let (v, h, w) = pixels(&arg(i + 1)?, &arg(i + 2)?, &arg(i + 3)?)?;
                    i += 4;
                    (v, h, w, false)
                };
                let out = clip.image(&values, h, w, modeldive_engine::vit::Focus::Class, |_| {})?;
                let mut o = obj! { "height" => h, "width" => w, "embeds" => floats(&out.embeds), "pooled" => floats(&out.pooled), "hidden" => floats(&out.hidden) };
                if dump && std::env::var_os("MODELDIVE_CLIP_PIXELS").is_some() {
                    o.insert("pixels", floats(&values));
                }
                image_embeds.push(out.embeds.clone());
                images.push(o);
            }
            "--text" => {
                let t = arg(i + 1)?;
                i += 2;
                let tok = clip.tokenize(&t);
                let out = clip.text_ids(&tok.ids, |_| {})?;
                text_embeds.push(out.embeds.clone());
                texts.push(obj! { "text" => t, "ids" => Json::Array(tok.ids.iter().map(|&x| Json::from(x as i64)).collect()), "embeds" => floats(&out.embeds), "pooled" => floats(&out.pooled), "hidden" => floats(&out.hidden) });
            }
            "--ids" => {
                let list: Vec<u32> = arg(i + 1)?.split(',').filter_map(|v| v.trim().parse().ok()).collect();
                i += 2;
                let out = clip.text_ids(&list, |_| {})?;
                text_embeds.push(out.embeds.clone());
                texts.push(obj! { "ids" => Json::Array(list.iter().map(|&x| Json::from(x as i64)).collect()), "embeds" => floats(&out.embeds), "pooled" => floats(&out.pooled), "hidden" => floats(&out.hidden) });
            }
            "--tokens" => {
                // One text per line of a file: ids only.
                let body = std::fs::read_to_string(arg(i + 1)?)?;
                i += 2;
                for line in body.lines() {
                    let tok = clip.tokenize(line);
                    texts.push(obj! { "text" => line, "ids" => Json::Array(tok.ids.iter().map(|&x| Json::from(x as i64)).collect()) });
                }
            }
            other => return Err(Error::new(format!("unknown argument {other}; usage: clip MODEL [--image FILE] [--pixels FILE H W] [--text TEXT] [--ids 1,2,3] [--tokens FILE]"))),
        }
    }
    let logits = clip.logits(&image_embeds, &text_embeds);
    Ok(obj! {
        "model" => clip.describe(), "kind" => clip.kind.name(), "logit_scale" => clip.logit_scale as f64, "logit_bias" => clip.logit_bias.map(|b| b as f64),
        "images" => Json::Array(images), "texts" => Json::Array(texts), "logits_per_image" => floats(&logits), "seconds" => started.elapsed().as_secs_f64(),
    })
}

/// `clip-tokens FOLDER TEXTS_FILE`: the ids of each line, from the tokenizer files alone.
pub fn clip_tokens_cmd(folder: &std::path::Path, rest: &[String]) -> Result<Json> {
    let config = std::fs::read_to_string(folder.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
    let siglip = config.get("model_type").and_then(Json::as_str).is_some_and(|t| t.starts_with("siglip"));
    let context = config.at(&["text_config", "max_position_embeddings"]).and_then(Json::as_i64).map_or(if siglip { 64 } else { 77 }, |v| v as usize);
    let side = modeldive_engine::clip::TextSide::open(folder, siglip, context)?;
    let file = rest.first().ok_or_else(|| Error::new("usage: clip-tokens FOLDER TEXTS_FILE (lines, or a .json list)"))?;
    let body = std::fs::read_to_string(file)?;
    let lines: Vec<String> = if file.ends_with(".json") {
        Json::parse(&body)?.as_array().unwrap_or(&[]).iter().filter_map(|v| v.as_str().map(str::to_string)).collect()
    } else {
        body.split('\n').map(str::to_string).collect()
    };
    let texts = lines.iter().map(|line| Json::Array(side.tokenize(line).ids.iter().map(|&x| Json::from(x as i64)).collect())).collect();
    Ok(obj! { "max_len" => side.max_len, "pad_id" => side.pad_id as i64, "ids" => Json::Array(texts) })
}
