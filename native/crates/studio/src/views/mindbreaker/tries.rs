//! Teaching by trying, for every kind of model: small random changes of how loud each tensor is,
//! kept only when the answers to the examples get better, and judged on examples that were not
//! used. It needs nothing of a model but its answers, so it works for sound, translation, graphs,
//! forecasts, recommendations, games and generators as well as for classifiers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::edited::{self, Change, Edits};
use modeldive_engine::kind::ModelKind;

use super::super::relies_input::Held;
use super::run::{self, Body, Got, Lessons, Question, Reading, Score};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

const MOST: usize = 60;

/// One example: what is asked and what should come out.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub input: String,
    pub other: String,
    pub answer: String,
}

/// What a model is judged by.
pub enum Exam {
    /// Questions and their answers; for models that match descriptions, all of these.
    Pairs(Vec<Pair>, String),
    /// Played games.
    Games,
    /// The end of a table of numbers over time.
    Series(Box<super::super::forecast::Series>),
    /// Every node or graph of a dataset ("" = the one the model was made for).
    Graph(String),
    /// What users chose last.
    Users,
    /// Pictures the made ones should be like.
    Like(Vec<Vec<f32>>),
}

fn is(p: &str, ends: &[&str]) -> bool {
    Path::new(p).extension().and_then(|e| e.to_str()).is_some_and(|e| ends.contains(&e.to_ascii_lowercase().as_str()))
}
const PICTURES: [&str; 5] = ["png", "jpg", "jpeg", "bmp", "webp"];
const SOUNDS: [&str; 5] = ["wav", "flac", "mp3", "ogg", "m4a"];

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path()).collect();
    v.sort();
    v
}

/// Examples from a folder (one folder for each answer, or sounds with a text of the same name
/// beside them) or from a table: what is asked, a second text if there are three columns, and the
/// answer last. A file named in it is looked for beside the table.
pub fn pairs(path: &Path) -> Result<Vec<Pair>, String> {
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let mut v = Vec::new();
    if path.is_dir() {
        for d in files(path) {
            let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if d.is_dir() {
                v.extend(files(&d).iter().map(|f| s(f)).filter(|f| is(f, &PICTURES) || is(f, &SOUNDS)).take(200).map(|input| Pair { input, other: String::new(), answer: name.clone() }));
            } else if let Ok(t) = std::fs::read_to_string(d.with_extension("txt")).map_err(|_| ()).and_then(|t| if is(&s(&d), &PICTURES) || is(&s(&d), &SOUNDS) { Ok(t) } else { Err(()) }) {
                v.push(Pair { input: s(&d), other: String::new(), answer: t.trim().to_string() });
            }
        }
    } else {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let sep = modeldive_core::datasets::csv::sniff(text.as_bytes());
        let mut r = modeldive_core::datasets::csv::CsvReader::new(text.as_bytes(), sep);
        let beside = |c: &str| match path.parent().map(|d| d.join(c)).filter(|f| !c.is_empty() && f.is_file()) {
            Some(f) => s(&f),
            None => c.to_string(),
        };
        let mut first = true;
        while let Some(row) = r.record() {
            let row: Vec<String> = row.iter().map(|c| c.trim().trim_start_matches('\u{feff}').to_string()).collect();
            let head = std::mem::take(&mut first) && row.last().is_some_and(|c| ["answer", "label", "output", "target", "text", "translation", "class", "score", "picture", "sound"].contains(&c.to_lowercase().as_str()));
            if head || row.len() < 2 || row.last().is_none_or(String::is_empty) {
                continue;
            }
            v.push(Pair { input: beside(&row[0]), other: if row.len() > 2 { row[1].clone() } else { String::new() }, answer: beside(&row[row.len() - 1]) });
        }
    }
    if v.len() < 4 {
        return Err(tr("Give at least four examples: a table with what is asked and the answer in its last column, a folder with one folder for each answer, or recordings with a text of the same name beside each."));
    }
    // Not all of one answer first: the ones kept back come from everywhere.
    let step = (1..v.len()).find(|s| *s * *s >= v.len() && gcd(*s, v.len()) == 1).unwrap_or(1);
    Ok((0..v.len()).map(|i| v[i * step % v.len()].clone()).take(MOST).collect())
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub fn exam(b: &Body, data: &str) -> Result<Exam, String> {
    let given = !data.is_empty();
    if !given && !matches!(b, Body::Any(Held::Policy(_) | Held::Rec(_) | Held::Gnn(_) | Held::Series(_))) {
        return Err(tr("Choose the data to teach with first."));
    }
    if given && !Path::new(data).exists() {
        return Err(trf("There is no file or folder {}", &[&data]));
    }
    Ok(match b {
        Body::Any(Held::Policy(p)) => {
            if p.env.is_none() {
                return Err(tr("The game this policy plays is not built in, so nothing can tell whether it plays better."));
            }
            Exam::Games
        }
        Body::Any(Held::Rec(r)) => {
            if r.data.is_none() || r.users.len() < 5 {
                return Err(tr("The choices of its users are not beside this model, so nothing can tell whether it recommends better."));
            }
            Exam::Users
        }
        Body::Any(Held::Gnn(g)) => {
            if !given && g.dataset.is_none() {
                return Err(tr("Choose a graph with known answers first."));
            }
            Exam::Graph(data.to_string())
        }
        Body::Any(Held::Series(_)) => Exam::Series(Box::new(if given { super::super::forecast::Series::load(data)? } else { super::super::forecast::Series::example(false) })),
        Body::Any(Held::Maker(_)) => {
            let v: Vec<Vec<f32>> = files(Path::new(data)).iter().filter(|f| is(&f.to_string_lossy(), &PICTURES)).take(200).filter_map(|f| modeldive_engine::image::open(f).ok()).map(|i| small(i.width, i.height, |k| [i.rgb[k * 3], i.rgb[k * 3 + 1], i.rgb[k * 3 + 2]])).collect();
            if v.is_empty() {
                return Err(tr("Choose a folder of pictures that the made ones should be more like."));
            }
            Exam::Like(v)
        }
        _ => {
            if !given {
                return Err(tr("Choose the data to teach with first."));
            }
            let v = pairs(Path::new(data))?;
            let mut all: Vec<String> = v.iter().map(|p| p.answer.clone()).collect();
            all.sort();
            all.dedup();
            Exam::Pairs(v, if all.len() >= 2 && all.len() <= 40 { all.join("\n") } else { String::new() })
        }
    })
}

/// A picture as 12 × 12 colours, to say how alike two are.
fn small(w: usize, h: usize, at: impl Fn(usize) -> [f32; 3]) -> Vec<f32> {
    const N: usize = 12;
    let mut v = Vec::with_capacity(N * N * 3);
    for y in 0..N {
        for x in 0..N {
            let (ys, xs) = (y * h / N..((y + 1) * h / N).max(y * h / N + 1), x * w / N..((x + 1) * w / N).max(x * w / N + 1));
            let mut sum = [0f32; 3];
            let mut n = 0f32;
            for j in ys {
                for i in xs.clone() {
                    let c = at(j.min(h - 1) * w + i.min(w - 1));
                    (0..3).for_each(|k| sum[k] += c[k]);
                    n += 1.0;
                }
            }
            v.extend(sum.iter().map(|s| s / n / 255.0));
        }
    }
    v
}

fn drawn(p: &modeldive_engine::rely::Picture) -> Vec<f32> {
    small(p.w, p.h, |k| {
        let [r, g, b, _] = p.px[k].to_le_bytes();
        [f32::from(r), f32::from(g), f32::from(b)]
    })
}

fn near(a: &[f32], b: &[f32]) -> f32 {
    1.0 - a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len().max(1) as f32
}

/// The colour of a sound: how strong each pitch is over all of it.
fn colour(wave: &[f32], rate: u32) -> Vec<f32> {
    const BINS: usize = 40;
    let w = if rate == 16_000 { wave.to_vec() } else { modeldive_engine::audio::resample(wave, rate, 16_000) };
    let f = modeldive_engine::ast::fbank(&w, BINS);
    let n = (f.len() / BINS).max(1) as f32;
    let mut v = [0f32; BINS];
    f.chunks(BINS).for_each(|c| v.iter_mut().zip(c).for_each(|(a, b)| *a += b / n));
    let m = v.iter().sum::<f32>() / BINS as f32;
    v.iter().map(|x| x - m).collect()
}

/// How close an answer is to the right one, 0…1.
fn closeness(r: &Reading, answer: &str) -> Result<f32, String> {
    if let Some(p) = &r.picture {
        let i = modeldive_engine::image::open(Path::new(answer)).map_err(|e| e.to_string())?;
        return Ok(near(&drawn(p), &small(i.width, i.height, |k| [i.rgb[k * 3], i.rgb[k * 3 + 1], i.rgb[k * 3 + 2]])));
    }
    if let Some((w, rate)) = &r.sound {
        let want = modeldive_engine::audio::load(Path::new(answer)).map_err(|e| e.to_string())?;
        return Ok((modeldive_engine::encoder::cosine(&colour(w, *rate), &colour(&want, 16_000)) + 1.0) / 2.0);
    }
    if !r.every.is_empty() {
        let t = answer.trim();
        let hit = r.every.iter().position(|e| e.0.trim().eq_ignore_ascii_case(t)).or_else(|| t.parse::<usize>().ok().filter(|k| *k < r.every.len() && r.every.len() > 1));
        if let Some(k) = hit {
            return Ok(r.every[k].1.clamp(0.0, 1.0));
        }
        if let Ok(v) = t.parse::<f32>() {
            return Ok(1.0 / (1.0 + (r.every[0].1 - v).abs() / v.abs().max(1.0)));
        }
        if r.text.is_empty() {
            return Err(trf("\"{}\" is not one of the answers this model can give ({}…).", &[&t, &r.every.iter().take(6).map(|e| e.0.clone()).collect::<Vec<_>>().join(", ")]));
        }
    }
    let (wrong, all) = modeldive_engine::audio_model::error_rate(answer, &r.text, true);
    Ok((1.0 - wrong as f32 / all.max(1) as f32).max(0.0))
}

/// Which examples count: those it learns from, or those kept back.
#[derive(Clone, Copy, PartialEq)]
enum Half {
    Learn,
    Judge,
}

impl Half {
    fn has(self, i: usize) -> bool {
        (i % 5 == 3) == (self == Half::Judge)
    }
}

/// The mean over the examples of one half, more = better, and how many there were.
fn mark(b: &Body, x: &Exam, half: Half, p: &Progress) -> Result<(f32, usize), String> {
    let e2s = |e: modeldive_core::Error| e.to_string();
    let mean = |v: Vec<f32>| if v.is_empty() { Err(tr("There are too few examples with an answer.")) } else { Ok((v.iter().sum::<f32>() / v.len() as f32, v.len())) };
    let quiet = Progress::default();
    match (x, b) {
        (Exam::Pairs(all, options), _) => {
            let mut v = Vec::new();
            let match_only = matches!(b, Body::Any(Held::Clip(_))) || matches!(b, Body::Any(Held::Sound(modeldive_engine::audio_model::AudioModel::Clap(_))));
            for (_, q) in all.iter().enumerate().filter(|(i, _)| half.has(*i)) {
                if p.cancelled() {
                    return Err(tr("Cancelled"));
                }
                let q2 = Question { text: q.input.clone(), other: if match_only { options.clone() } else { q.other.clone() }, which: None, long: if matches!(b, Body::Paint(_)) { 6 } else { 48 } };
                v.push(closeness(&run::read(b, &q2, &Default::default(), &None, &quiet, &|_| true)?, &q.answer)?);
            }
            mean(v)
        }
        (Exam::Games, Body::Any(Held::Policy(m))) => {
            let env = m.env.ok_or_else(|| tr("Its game is not built in."))?;
            let (seed, n) = if half == Half::Learn { (100, 6) } else { (9000, 10) };
            mean(modeldive_engine::rl_policy::evaluate(m, env, seed, n).map_err(e2s)?.into_iter().map(|v| v as f32).collect())
        }
        (Exam::Users, Body::Any(Held::Rec(r))) => {
            let mut v = Vec::new();
            for (_, u) in r.users.iter().enumerate().filter(|(i, _)| half.has(*i)).take(120) {
                let mut q = r.user_query(*u);
                let Some(last) = q.history.pop().filter(|_| !q.history.is_empty()) else { continue };
                let s = r.model.score_all(&q, r.data.as_ref()).map_err(e2s)?;
                let ids = r.model.item_ids();
                let Some(at) = s.get(last).copied().filter(|v| v.is_finite()) else { continue };
                let below = ids.clone().filter(|i| s.get(*i).is_some_and(|v| *v < at)).count();
                v.push(below as f32 / ids.len().max(2).saturating_sub(1) as f32);
            }
            mean(v)
        }
        (Exam::Graph(spec), Body::Any(Held::Gnn(g))) => {
            let spec = if spec.is_empty() { g.dataset.clone().unwrap_or_default() } else { spec.clone() };
            let r = super::super::graph_core::measure(g, &spec)?;
            let y = if r.data.graph_y.is_empty() { &r.data.y } else { &r.data.graph_y };
            // The chance given to the right answer; what is not said is shared by the others.
            let others = (r.data.classes.len().max(2) - 1) as f32;
            mean(y.iter().zip(r.pred.iter().zip(&r.conf)).enumerate().filter(|(i, (y, _))| **y >= 0 && half.has(*i)).map(|(_, (y, (p, c)))| if *p as i64 == *y { *c } else { (1.0 - c) / others }).collect())
        }
        (Exam::Series(s), Body::Any(Held::Series(f))) => {
            let h = f.prediction_length().clamp(1, 48);
            let all = s.values();
            let n = all.len();
            let m = all.iter().sum::<f32>() / n.max(1) as f32;
            let spread = (all.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n.max(1) as f32).sqrt().max(1e-9);
            // The last stretch judges; the ones before it teach.
            let ends: Vec<usize> = if half == Half::Judge { vec![n.saturating_sub(h)] } else { (2..=5).filter_map(|k| n.checked_sub(k * h)).collect() };
            let mut v = Vec::new();
            for cut in ends.into_iter().filter(|c| *c >= 8) {
                let o = super::super::forecast::run(f, &s.head(cut), h, 10, 1, None, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
                let k = o.samples.len().max(1) as f32;
                let off = (0..h.min(o.horizon)).map(|i| (o.samples.iter().filter_map(|s| s.get(i)).sum::<f32>() / k - all[cut + i]).abs()).sum::<f32>() / h as f32;
                v.push(1.0 / (1.0 + off / spread));
            }
            mean(v)
        }
        (Exam::Like(want), _) => {
            let from = if half == Half::Learn { 0 } else { 500 };
            let mut v = Vec::new();
            for i in 0..8 {
                let r = run::read(b, &Question { which: Some(from + i), ..Default::default() }, &Default::default(), &None, &quiet, &|_| true)?;
                let d = r.picture.as_ref().map(drawn).ok_or_else(|| tr("This model does not make pictures."))?;
                v.push(want.iter().map(|w| near(&d, w)).fold(0.0, f32::max));
            }
            mean(v)
        }
        _ => Err(tr("This kind of model has no way to be judged by data.")),
    }
}

/// The model with these changes, running, opened from the thread that asks.
pub fn wake(edits: Arc<Edits>, p: &Progress) -> Result<Body, String> {
    let wait = || std::thread::sleep(std::time::Duration::from_millis(2));
    let mut job = crate::opened::open_edited(edits);
    while job.done().is_none() {
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
        wait();
    }
    let mut m = job.result.take().ok_or("nothing was opened")??;
    loop {
        match run::body(&mut m) {
            Got::Ready(b) => return Ok(b),
            Got::Failed(e) => return Err(e),
            Got::Loading(..) if p.cancelled() => return Err(tr("Cancelled")),
            Got::Loading(..) => wait(),
        }
    }
}

/// How well the running model does on all the data.
pub fn score(b: &Body, data: &str, p: &Progress) -> Result<(f32, usize, Score), String> {
    let x = exam(b, data)?;
    let (a, n) = mark(b, &x, Half::Learn, p)?;
    let (c, m) = mark(b, &x, Half::Judge, p).unwrap_or((a, 0));
    Ok(((a * n as f32 + c * m as f32) / (n + m) as f32, n + m, if matches!(x, Exam::Games) { Score::Points } else { Score::Close }))
}

pub fn teach(kind: ModelKind, b: &Body, edits: &Arc<Edits>, data: &str, tries: usize, p: &Progress) -> Result<Lessons, String> {
    let x = exam(b, data)?;
    let src = edited::with(Some(edits.clone()), || modeldive_core::open(&edits.path)).map_err(|e| e.to_string())?;
    let names: Vec<String> = src.tensors().iter().filter(|t| t.readable && t.dtype.contains("float") && t.numel() > 1).map(|t| t.name.clone()).collect();
    let bytes: u64 = src.tensors().iter().map(|t| t.nbytes).sum();
    drop(src);
    if names.is_empty() {
        return Err(tr("This file holds no weights that can be changed."));
    }
    // Weights nobody changed stay in their file; the changed ones are held next to the first model.
    if bytes > crate::train_job::memory_budget() / 2 || kind == ModelKind::Unknown {
        return Err(tr("This model is too large for the memory of this computer to hold it twice. Use Train, or a smaller one of its kind."));
    }
    p.set(0.0, tr("Seeing how it does now"));
    let (before, kept_back) = mark(b, &x, Half::Judge, p)?;
    let (mut best, taught) = mark(b, &x, Half::Learn, p)?;
    let start = best;
    let mut loud = vec![0f32; names.len()];
    let mut size = 0.15f32;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut dice = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let changes = |loud: &[f32]| -> Vec<(String, Change)> { names.iter().zip(loud).filter(|(_, l)| **l != 0.0).map(|(n, l)| (n.clone(), Change::Scale(l.exp()))).collect() };
    let with = |loud: &[f32]| Arc::new(Edits { path: edits.path.clone(), base: Some(edits.clone()), changes: changes(loud).into_iter().map(|(n, c)| (n, vec![c])).collect(), ..Default::default() });
    let mut line = vec![best];
    let tries = tries.clamp(4, 1000);
    for i in 0..tries {
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
        p.set(i as f32 / tries as f32, trf("Try {} of {}, best so far {}", &[&(i + 1), &tries, &format!("{best:.3}")]));
        let share = if names.len() < 6 { 0.5 } else { 0.15 };
        let mut next = loud.clone();
        let sure = (dice() * names.len() as f32) as usize % names.len();
        for (k, l) in next.iter_mut().enumerate() {
            if k == sure || dice() < share {
                // A bell from four dice.
                *l += size * (dice() + dice() + dice() + dice() - 2.0) * 1.7;
            }
        }
        // A model that a change breaks is simply not kept.
        let got = wake(with(&next), p).and_then(|b| mark(&b, &x, Half::Learn, p)).map(|m| m.0);
        if got.as_ref().is_ok_and(|g| g.is_finite() && *g > best) {
            best = got.unwrap_or(best);
            loud = next;
            size = (size * 1.4).min(0.6);
        } else {
            size = (size * 0.93).max(0.01);
        }
        line.push(best);
    }
    let after = if best > start { mark(&wake(with(&loud), p)?, &x, Half::Judge, p)?.0 } else { before };
    // What only helped on the examples it saw is not worth keeping.
    let keep = best > start && after >= before;
    Ok(Lessons { changes: if keep { changes(&loud) } else { Vec::new() }, before, after, taught, kept_back, loss: line, score: if matches!(x, Exam::Games) { Score::Points } else { Score::Close } })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_come_from_tables_and_folders() {
        let d = std::env::temp_dir().join(format!("mindbreaker-pairs-{}", std::process::id()));
        std::fs::create_dir_all(d.join("cat")).unwrap();
        std::fs::create_dir_all(d.join("dog")).unwrap();
        for (k, n) in [("cat", 3), ("dog", 2)] {
            (0..n).for_each(|i| std::fs::write(d.join(k).join(format!("{i}.png")), [0]).unwrap());
        }
        let v = pairs(&d).unwrap();
        assert_eq!((v.len(), v.iter().filter(|p| p.answer == "cat").count()), (5, 3));
        let t = d.join("t.csv");
        std::fs::write(&t, "question,context,answer\na,b,c\nd,e,f\ng,h,i\nj,k,cat/0.png\n").unwrap();
        let v = pairs(&t).unwrap();
        assert!(v.contains(&Pair { input: "d".into(), other: "e".into(), answer: "f".into() }) && v.len() == 4);
        assert!(v.iter().any(|p| p.input == "j" && Path::new(&p.answer).is_file()));
        std::fs::write(&t, "a,b\n").unwrap();
        assert!(pairs(&t).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn close_answers_score_higher() {
        let says = |w: &str, v: f32| Reading { every: vec![(w.into(), v), ("other".into(), 1.0 - v)], ..Default::default() };
        assert!(closeness(&says("cat", 0.8), "Cat").unwrap() > closeness(&says("cat", 0.3), "cat").unwrap());
        assert!(closeness(&says("cat", 0.8), "bird").is_err());
        let text = |t: &str| Reading { text: t.into(), ..Default::default() };
        assert_eq!(closeness(&text("the ship came home"), "The ship came home.").unwrap(), 1.0);
        assert!(closeness(&text("the ship"), "the ship came home").unwrap() < 0.6);
    }
}
