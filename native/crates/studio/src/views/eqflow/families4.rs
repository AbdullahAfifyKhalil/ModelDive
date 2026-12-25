//! Models that write while they read something else: translators and summarisers, speech
//! recognisers, composers, speakers, vision-language models.

use std::sync::Arc;

use modeldive_engine::s2s_run::Glance;

use super::build::{dot, largest, top};
use super::ex::{self, at, var};
use super::families::settle;
use super::{lm, Motion, Stage, Vals};
use crate::lang::{tr, trf};

/// A token the step could write: its text, its row of the output head and that row's bias.
pub struct Word {
    pub id: usize,
    pub text: String,
    pub row: Vec<f32>,
    pub bias: f32,
}

/// The largest `k` scores, best first, and the one score that stands for all the others together.
pub fn best(logits: &[f32], k: usize, must: Option<usize>) -> (Vec<usize>, Option<f32>) {
    let mut o: Vec<usize> = (0..logits.len()).filter(|&i| logits[i].is_finite()).collect();
    o.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let mut keep: Vec<usize> = o.iter().copied().take(k).collect();
    if let Some(m) = must.filter(|m| !keep.contains(m) && *m < logits.len()) {
        keep.push(m);
    }
    let m = o.first().map_or(0.0, |&i| logits[i]) as f64;
    let rest: f64 = o.iter().filter(|i| !keep.contains(i)).map(|&i| (logits[i] as f64 - m).exp()).sum();
    (keep, (rest > 0.0).then(|| (m + rest.ln()) as f32))
}

/// One step of a decoder that looks at a source. `words` are its best candidates (`best`), `rest`
/// the score of all the others together, `wrote` which candidate was written.
#[allow(clippy::too_many_arguments)]
pub fn decoder(g: &Glance, source: Vec<String>, sound: bool, layer: usize, head: usize, words: Vec<Word>, rest: Option<f32>, wrote: Option<usize>) -> Vec<Stage> {
    let mut out = Vec::new();
    let gr = trf("Decoder layer {} · head {}", &[&(layer + 1), &(head + 1)]);
    let (w, n) = (g.q.len(), g.probs.len());
    let (keys, q, sc) = (Arc::new(g.keys.clone()), Arc::new(g.q.clone()), g.scale);
    let s: Vec<f32> = keys.chunks(w.max(1)).map(|k| k.iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f32>() * sc).collect();
    let hot = top(&g.probs);
    let plain = |t: &str| t.to_string();
    let (k2, q2) = (keys.clone(), q.clone());
    out.push(
        Stage::new("match", &gr, if sound { tr("Compare with every moment of the sound") } else { tr("Compare with every word of the source") }, tr("The decoder asks a question, the query. Every place in the source offers a key. Where the two agree, the score is high."), if sc == 1.0 { "s_j = \\sum_d q_d\\, k_{j,d}" } else { "s_j = c \\sum_d q_d\\, k_{j,d}" }, "dot-product")
            .motion(Motion::Terms)
            .input(Vals::new("q", tr("what this head is looking for"), g.q.clone()))
            .input(Vals::picked("k", tr("the key of this place"), w, move |j| k2.get(j * w..(j + 1) * w).map(<[f32]>::to_vec).unwrap_or_default()).whole(vec![n, w]))
            .output(Vals::new("s", tr("one score per place"), s.clone()).names(source.clone()))
            .focus(hot)
            .calc(move |j, k| {
                let d = dot("q", "k", &q2, keys.get(j * w..(j + 1) * w)?, k);
                Some(if sc == 1.0 { d } else { ex::mul(vec![var("c", sc), d]) })
            }),
    );
    out.push(lm::softmax_stage("look", &gr, tr("Turn scores into shares"), tr("Softmax makes the scores into shares that add up to 100%. A large share means: this is what matters for the next word."), Vals::new("s", tr("one score per place"), s).names(source.clone()).from("match", 0), Vals::new("\\alpha", tr("the share of each place"), g.probs.clone()).names(source.clone()), None, "softmax").focus(hot));
    let (v, p) = (Arc::new(g.values.clone()), g.probs.clone());
    let v2 = v.clone();
    let f = largest(&g.mixed);
    out.push(
        Stage::new("take", &gr, tr("Take what was found"), tr("Every place also holds a value, what it has to say. The values are added up, each by its share."), "m_i = \\sum_j \\alpha_j\\, v_{j,i}", "attention")
            .motion(Motion::Terms)
            .input(Vals::new("\\alpha", tr("the share of each place"), g.probs.clone()).names(source.clone()).from("look", 0))
            .input(Vals::picked("v", tr("number i of every value"), n, move |i| (0..n).map(|j| v2[j * w + i]).collect()).whole(vec![n, w]).names(source))
            .output(Vals::new("m", tr("what this head brings back"), g.mixed.clone()))
            .focus(f)
            .calc(move |i, k| {
                let col: Vec<f32> = (0..n).map(|j| v[j * w + i]).collect();
                Some(dot("\\alpha", "v", &p, &col, k))
            }),
    );
    let ge = tr("Choosing what to write");
    let shown = wrote.and_then(|w| words.iter().position(|x| x.id == w)).unwrap_or(0);
    if !words.is_empty() && !g.state.is_empty() {
        let rows: Arc<Vec<Vec<f32>>> = Arc::new(words.iter().map(|w| w.row.clone()).collect());
        let bias: Vec<f32> = words.iter().map(|w| w.bias).collect();
        let has = bias.iter().any(|b| *b != 0.0);
        let names: Vec<String> = words.iter().map(|w| w.text.clone()).collect();
        let z: Vec<f32> = words.iter().map(|w| g.logits[w.id]).collect();
        let (st, r2) = (Arc::new(g.state.clone()), rows.clone());
        out.push(
            Stage::new("score", &ge, tr("Score every word it knows"), tr("All layers together left one final state. It is compared with the vector of every word in the vocabulary. The best candidates are shown."), if has { "z_w = \\sum_i h_i\\, E_{w,i} + b_w" } else { "z_w = \\sum_i h_i\\, E_{w,i}" }, "dot-product")
                .motion(Motion::Terms)
                .input(Vals::new("h", tr("the decoder's final state"), g.state.clone()))
                .input(Vals::picked("E", tr("the vector of this word"), g.state.len(), move |i| r2.get(i).cloned().unwrap_or_default()).whole(vec![g.logits.len(), g.state.len()]))
                .output(Vals::new("z", tr("the score of each candidate"), z.clone()).names(names.clone()).whole(vec![g.logits.len()]))
                .focus(shown)
                .calc(move |i, k| {
                    let d = dot("h", "E", &st, rows.get(i)?, k);
                    Some(super::build::with_bias(d, has.then(|| bias[i])))
                }),
        );
        let m = z.iter().copied().chain(rest).fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = z.iter().copied().chain(rest).map(|v| (v as f64 - m).exp()).sum();
        let p: Vec<f32> = z.iter().map(|v| ((*v as f64 - m).exp() / sum) as f32).collect();
        out.push(
            lm::softmax_stage("odds", &ge, tr("Turn scores into percentages"), tr("The likeliest words are shown; all the others together are one last term under the line."), Vals::new("z", tr("the score of each candidate"), z).names(names.clone()).from("score", 0), Vals::new("p", tr("the chance of each candidate"), p).names(names.clone()), rest, "softmax").focus(shown),
        );
        if let Some(t) = words.get(shown).filter(|_| wrote.is_some()) {
            if let Some(s) = out.last_mut() {
                s.title = trf("The odds, and what was written: \"{}\"", &[&plain(&t.text)]);
            }
        }
    }
    settle(out)
}

/// One step of MusicGen on its first codebook: with the prompt, without it, and what is played.
pub fn music(cond: &[f32], uncond: Option<&[f32]>, guided: &[f32], guidance: f32, top_k: usize, step: usize) -> Vec<Stage> {
    let mut out = Vec::new();
    let g = trf("Step {} · codebook 1", &[&(step + 1)]);
    let f = top(guided);
    let score = |tex: &str, l: String, v: &[f32]| Vals::new(tex, l, v.to_vec());
    if let Some(u) = uncond {
        let (c2, u2) = (cond.to_vec(), u.to_vec());
        out.push(
            Stage::new("guide", &g, tr("Listen to the prompt"), tr("The network answers twice: once with your prompt and once without. The difference is what the prompt asks for, and it is made larger."), "z_i = u_i + g\\, (c_i - u_i)", "vectors")
                .motion(Motion::Merge(Arc::new(u.to_vec()), Arc::new(guided.to_vec())))
                .input(score("c", tr("the answer with the prompt"), cond))
                .input(score("u", tr("the answer without it"), u))
                .output(score("z", tr("one score per sound token"), guided))
                .focus(f)
                .calc(move |i, _| Some(ex::add(vec![at("u", *u2.get(i)?, 1, i), ex::mul(vec![var("g", guidance), ex::sub(at("c", c2[i], 0, i), at("u", u2[i], 1, i))])]))),
        );
    }
    let (keep, _) = best(guided, top_k.clamp(1, 12), None);
    let names: Vec<String> = keep.iter().map(|i| format!("#{i}")).collect();
    let z: Vec<f32> = keep.iter().map(|&i| guided[i]).collect();
    let (all, _) = best(guided, top_k.max(1), None);
    let m = z[0] as f64;
    let out_of_view: f64 = all.iter().skip(keep.len()).map(|&i| (guided[i] as f64 - m).exp()).sum();
    let rest = (out_of_view > 0.0).then(|| (m + out_of_view.ln()) as f32);
    let sum: f64 = all.iter().map(|&i| (guided[i] as f64 - m).exp()).sum();
    let p: Vec<f32> = z.iter().map(|v| ((*v as f64 - m).exp() / sum) as f32).collect();
    let k2 = keep.clone();
    out.push(lm::softmax_stage("odds", &g, tr("The odds of the next sound"), trf("Only the {} best sound tokens may be drawn. Softmax makes their scores into chances, at a temperature of 1.", &[&top_k]), Vals::new("z", tr("the best scores"), z).names(names.clone()).linked("guide", move |_, j| k2.get(j).copied().unwrap_or(0)), Vals::new("p", tr("the chance of each one"), p).names(names), rest, "softmax"));
    settle(out)
}

/// One spoken step of SpeechT5: where it reads, how the frame is polished, whether it stops.
pub fn speaking(s: &modeldive_engine::speecht5::Synthesis, step: usize, frames_per_step: usize) -> Vec<Stage> {
    let mut out = Vec::new();
    let steps = s.stop.len().max(1);
    let step = step.min(steps - 1);
    let n = s.pieces.len();
    let g = trf("Step {} of {}", &[&(step + 1), &steps]);
    if let Some(a) = s.alignment.get(step * n..(step + 1) * n).filter(|a| !a.is_empty()) {
        out.push(
            Stage::new("look", &g, tr("Which letter is being said"), tr("The model looks along the text while it speaks. The share moves from the first letter to the last."), "\\alpha = \\operatorname{softmax}(q \\cdot k)", "attention")
                .motion(Motion::Bars { before: Arc::new(a.to_vec()), after: Arc::new(a.to_vec()), names: s.pieces.clone(), hot: Some(top(a)) })
                .output(Vals::new("\\alpha", tr("the share of each letter"), a.to_vec()).names(s.pieces.clone()))
                .note(Some(tr("The average of all heads of the last layer. The scores behind it are not kept."))),
        );
    }
    let bins = s.mel.len() / s.frames.max(1);
    let f = (step * frames_per_step).min(s.frames.saturating_sub(1));
    if let (Some(b), Some(m)) = (s.mel_before.get(f * bins..(f + 1) * bins), s.mel.get(f * bins..(f + 1) * bins)) {
        let r: Vec<f32> = m.iter().zip(b).map(|(m, b)| m - b).collect();
        out.push(lm::add_stage("polish", &g, tr("Polish the sound picture"), tr("One column of the spectrogram: how loud each pitch is at this moment. A small network adds a correction to it."), Vals::new("b", tr("the first sketch, one number per pitch"), b.to_vec()), Vals::new("r", tr("the correction"), r), Vals::new("m", tr("the finished column"), m.to_vec()), "vectors"));
        let m2 = m.to_vec();
        let amp: Vec<f32> = m.iter().map(|v| 10f32.powf(*v)).collect();
        out.push(
            Stage::new("loud", &g, tr("From logarithm to loudness"), tr("The column holds logarithms, because ears hear in ratios. Ten to the power of each number is the loudness of that pitch."), "a_i = 10^{m_i}", "functions-graphs")
                .motion(Motion::Merge(Arc::new(m.to_vec()), Arc::new(amp.clone())))
                .input(Vals::new("m", tr("the finished column"), m.to_vec()).from("polish", 0))
                .output(Vals::new("a", tr("the loudness of each pitch"), amp))
                .calc(move |i, _| Some(ex::pow(ex::n(10.0), at("m", *m2.get(i)?, 0, i)))),
        );
    }
    if let Some(p) = s.stop.get(step) {
        out.push(Stage::new("stop", &g, tr("Is the sentence over?"), tr("After every step the model gives the chance that it has said everything. When it is high enough, it stops."), "p = \\sum \\sigma(z)", "probability").output(Vals::one("p", tr("the chance that this is the end"), *p)).note(Some(tr("The scores behind this number are not kept."))));
    }
    settle(out)
}

/// One frame of a speech recogniser that labels every 20 ms.
pub fn frame(logits: &[f32], names: &[String], g: String, wrote: String) -> Vec<Stage> {
    let (keep, rest) = best(logits, 12, None);
    let z: Vec<f32> = keep.iter().map(|&i| logits[i]).collect();
    let words: Vec<String> = keep.iter().map(|&i| names.get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
    let all = super::build::softmax(logits);
    let p: Vec<f32> = keep.iter().map(|&i| all[i]).collect();
    let p2 = p.clone();
    settle(vec![
        lm::softmax_stage("odds", &g, tr("Which letter is this moment?"), tr("The last layer gives one score to every letter it knows, and to a blank that means nothing new. Softmax makes them into chances."), Vals::new("z", tr("the best scores"), z).names(words.clone()), Vals::new("p", tr("the chance of each letter"), p.clone()).names(words.clone()), rest, "softmax"),
        Stage::new("pick", &g, tr("Take the best, drop repeats and blanks"), tr("The best letter of every moment is written down. The same letter twice in a row counts once, and blanks vanish."), "c = \\arg\\max_i p_i", "sampling")
            .motion(Motion::Bars { before: Arc::new(p.clone()), after: Arc::new(p.clone()), names: words.clone(), hot: Some(0) })
            .input(Vals::new("p", tr("the chance of each letter"), p.clone()).names(words).from("odds", 0))
            .output(Vals::one("p_c", wrote, p[0]))
            .calc(move |_, _| Some(ex::max(p2.iter().enumerate().map(|(j, v)| at(format!("p_{{{j}}}"), *v, 0, j)).collect()))),
    ])
}

/// A clip classified as a whole: scores to chances (softmax, or one sigmoid per label).
pub fn labels(logits: &[f32], names: &[String], sigmoid: bool) -> Vec<Stage> {
    let g = tr("The answer");
    let (keep, rest) = best(logits, 12, None);
    let z: Vec<f32> = keep.iter().map(|&i| logits[i]).collect();
    let words: Vec<String> = keep.iter().map(|&i| names.get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
    let zv = Vals::new("z", tr("the best scores"), z.clone()).names(words.clone());
    settle(vec![if sigmoid {
        super::families::curve("p", &g, ("\\sigma", (|x| 1.0 / (1.0 + (-x).exp()), |x| 1.0 / (1.0 + (-x[0]).exp()))), zv, z.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect())
    } else {
        let all = super::build::softmax(logits);
        lm::softmax_stage("p", &g, tr("Turn scores into percentages"), tr("The likeliest words are shown; all the others together are one last term under the line."), zv, Vals::new("p", tr("the chance of each label"), keep.iter().map(|&i| all[i]).collect::<Vec<_>>()).names(words), rest, "softmax")
    }])
}

/// One answer token of a vision-language model: its look at the picture, and its odds.
pub fn seeing(look: &[f32], share: f32, words: Vec<(String, f32)>, rest: Option<f32>, token: usize, wrote: &str) -> Vec<Stage> {
    let mut out = Vec::new();
    let g = trf("Answer token {}: \"{}\"", &[&(token + 1), &wrote]);
    if !look.is_empty() {
        let l = look.to_vec();
        out.push(
            Stage::new("look", &g, tr("How much of its attention is on the picture"), tr("The picture entered as a row of tokens beside your words. These are the shares of attention on each piece of the picture; the rest is on the words."), "s = \\sum_j \\alpha_j", "attention")
                .motion(Motion::Terms)
                .input(Vals::new("\\alpha", tr("the share of each piece of the picture"), look.to_vec()))
                .output(Vals::one("s", tr("the share of the whole picture"), share))
                .note(Some(tr("The average over all layers and heads, from the run.")))
                .calc(move |_, k| Some(ex::sum_top(l.iter().map(|v| *v as f64).enumerate().collect(), k, |j| at(format!("\\alpha_{{{j}}}"), l[j], 0, j)))),
        );
    }
    if !words.is_empty() {
        let z: Vec<f32> = words.iter().map(|w| w.1).collect();
        let names: Vec<String> = words.iter().map(|w| w.0.clone()).collect();
        let m = z.iter().copied().chain(rest).fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = z.iter().copied().chain(rest).map(|v| (v as f64 - m).exp()).sum();
        let p: Vec<f32> = z.iter().map(|v| ((*v as f64 - m).exp() / sum) as f32).collect();
        out.push(lm::softmax_stage("odds", &g, tr("Turn scores into percentages"), tr("The likeliest words are shown; all the others together are one last term under the line."), Vals::new("z", tr("the score of each candidate"), z).names(names.clone()), Vals::new("p", tr("the chance of each candidate"), p).names(names), rest, "softmax"));
    }
    settle(out)
}
