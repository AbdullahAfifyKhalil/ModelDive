//! Real numbers for the Tutorial's encoder lessons (BERT family): the sample sentence with a
//! masked word read in one pass — its tokens, one middle-layer head's two-way attention, the
//! masked-word guesses, the stream's size at the mask layer by layer — and a few sentences
//! pooled into vectors and laid out on a map.

use modeldive_engine::encoder::{cosine, Encoder};

use super::tutorial_data::{pca2, Measured};
use crate::jobs::Progress;
use crate::lang::{tr, trf};
use crate::util;

/// Sentences pooled for the map: two pairs that mean the same, and two that stand alone.
pub const SENTENCES: [&str; 6] = ["A man is playing a guitar.", "Someone plays an instrument.", "The stock market fell sharply today.", "Share prices dropped this morning.", "A cat sleeps on the sofa.", "The train leaves at noon."];

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
}

pub fn measure_encoder(enc: &Encoder, p: &Progress) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    p.set(0.1, tr("Reading the sample sentence"));
    let sample = match enc.tokenizer.mask_text() {
        Some(mask) if enc.has_lens() => format!("The capital of France is {mask}."),
        _ => "The model reads every token at once.".to_string(),
    };
    let pass = enc.forward(&sample, None, true).map_err(|e| e.to_string())?;
    let ids = &pass.encoding.ids;
    let n = ids.len();
    let mut m = Measured { tokens: ids.iter().map(|&i| (util::visible(&enc.tokenizer.display(i)), i)).collect(), ..Default::default() };
    // A middle layer, and its head that spreads its attention most (least on the first token).
    let layers = pass.attention.len();
    m.layer = layers / 2;
    let heads = enc.heads.max(1);
    if let Some(a) = pass.attention.get(m.layer).filter(|a| a.len() == heads * n * n) {
        let spread = |h: usize| (0..n).map(|q| 1.0 - a[(h * n + q) * n]).sum::<f32>();
        m.head = (0..heads).max_by(|x, y| spread(*x).total_cmp(&spread(*y))).unwrap_or(0);
        m.attention = a[m.head * n * n..(m.head + 1) * n * n].to_vec();
    }
    // The masked word's guesses, and how its vector grows layer by layer.
    let focus = ids.iter().position(|&i| Some(i) == enc.tokenizer.mask).unwrap_or(0);
    let d = enc.hidden;
    if let Some(last) = pass.states.last() {
        if let Some(logits) = enc.vocab_logits(&last[focus * d..(focus + 1) * d], 1) {
            m.top = enc.top(&logits, 8).into_iter().map(|g| (util::visible(g.text.trim()), logits[g.id as usize], g.p)).collect();
        }
    }
    m.stream = pass.states.iter().map(|s| rms(&s[focus * d..(focus + 1) * d])).collect();
    // The embedding map: ordinary words spread through the vocabulary.
    p.set(0.5, tr("Projecting the embeddings"));
    let vocab = enc.tokenizer.vocab_size();
    let mut chosen: Vec<(u32, String)> = Vec::new();
    for i in (0..vocab).step_by((vocab / 700).max(1)) {
        let w = enc.tokenizer.display(i as u32);
        let t = w.trim();
        if t.chars().count() >= 3 && t.chars().all(char::is_alphabetic) && !enc.tokenizer.continues(i as u32) {
            chosen.push((i as u32, t.to_string()));
        }
        if chosen.len() >= 90 {
            break;
        }
    }
    let rows: Vec<Vec<f32>> = chosen.iter().filter_map(|(i, _)| enc.token_vector(*i)).collect();
    if rows.len() == chosen.len() && chosen.len() > 4 {
        let width = rows[0].len();
        let x: Vec<f32> = rows.concat();
        m.points = chosen.iter().zip(pca2(&x, chosen.len(), width)).map(|((_, w), (a, b))| (w.clone(), a, b)).collect();
    }
    // Pooling: every sentence becomes one vector; the map shows which ones mean the same.
    p.set(0.7, tr("Pooling sentences into vectors"));
    let vecs: Vec<Vec<f32>> = SENTENCES.iter().map(|s| enc.embed(s).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let width = vecs.first().map_or(0, Vec::len);
    let x: Vec<f32> = vecs.concat();
    m.sentences = SENTENCES.iter().zip(pca2(&x, vecs.len(), width)).map(|(s, (a, b))| (s.to_string(), a, b)).collect();
    m.pool_name = trf("cosine: same meaning {} and {}, unrelated {}", &[&format!("{:.2}", cosine(&vecs[0], &vecs[1])), &format!("{:.2}", cosine(&vecs[2], &vecs[3])), &format!("{:.2}", cosine(&vecs[0], &vecs[2]))]);
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}
