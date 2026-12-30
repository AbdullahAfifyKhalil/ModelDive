//! Side-by-side arena (ROADMAP E20): two models answer the same prompt live, the user votes
//! blind, and ratings come from every vote so far.
//!
//! Ratings follow LMSYS Chatbot Arena's notebook: online Elo (K = 4, scale 400, base 10, start
//! 1000, a tie or "both bad" scores ½) and Bradley–Terry by maximum likelihood (logistic
//! regression without intercept on ±ln 10 features, ties counted as one win each way, L2 with
//! C = 10⁶ as sklearn's `LogisticRegression(fit_intercept=False, C=1e6)`; ratings 400·β + 1000),
//! 95 % intervals from bootstrap resamples of the votes (fixed seed).
//! Votes are kept in `<settings>/arena.jsonl`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::template::Message;

use crate::Engine;

#[derive(Debug, Clone, PartialEq)]
pub struct Vote {
    pub a: String,
    pub b: String,
    /// "a", "b", "tie" or "bad" (both bad).
    pub winner: String,
    pub prompt: String,
    pub when: String,
}

impl Vote {
    pub fn to_json(&self) -> Json {
        obj! { "a" => self.a.clone(), "b" => self.b.clone(), "winner" => self.winner.clone(), "prompt" => self.prompt.clone(), "when" => self.when.clone() }
    }
    pub fn from_json(j: &Json) -> Option<Vote> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let w = s("winner")?;
        matches!(w.as_str(), "a" | "b" | "tie" | "bad").then_some(())?;
        Some(Vote { a: s("a")?, b: s("b")?, winner: w, prompt: s("prompt").unwrap_or_default(), when: s("when").unwrap_or_default() })
    }
}

pub fn votes_path() -> std::path::PathBuf {
    crate::settings::dir().join("arena.jsonl")
}

pub fn load_votes(path: Option<&str>) -> Vec<Vote> {
    let p = path.map(std::path::PathBuf::from).unwrap_or_else(votes_path);
    std::fs::read_to_string(p).map(|t| t.lines().filter_map(|l| Json::parse(l).ok()).filter_map(|j| Vote::from_json(&j)).collect()).unwrap_or_default()
}

pub fn add_vote(v: &Vote) -> bool {
    use std::io::Write;
    let _ = std::fs::create_dir_all(crate::settings::dir());
    std::fs::OpenOptions::new().create(true).append(true).open(votes_path()).and_then(|mut f| writeln!(f, "{}", v.to_json().to_compact())).is_ok()
}

fn names(votes: &[Vote]) -> Vec<String> {
    let mut m: Vec<String> = Vec::new();
    for v in votes {
        for n in [&v.a, &v.b] {
            if !m.contains(n) {
                m.push(n.clone());
            }
        }
    }
    m
}

/// Online Elo in vote order.
pub fn elo(votes: &[Vote], models: &[String]) -> Vec<f64> {
    let mut r = vec![1000.0f64; models.len()];
    for v in votes {
        let (Some(a), Some(b)) = (models.iter().position(|m| *m == v.a), models.iter().position(|m| *m == v.b)) else { continue };
        let ea = 1.0 / (1.0 + 10f64.powf((r[b] - r[a]) / 400.0));
        let eb = 1.0 / (1.0 + 10f64.powf((r[a] - r[b]) / 400.0));
        let sa = match v.winner.as_str() {
            "a" => 1.0,
            "b" => 0.0,
            _ => 0.5,
        };
        r[a] += 4.0 * (sa - ea);
        r[b] += 4.0 * (1.0 - sa - eb);
    }
    r
}

fn solve(mut h: Vec<f64>, mut g: Vec<f64>, m: usize) -> Vec<f64> {
    for c in 0..m {
        let p = (c..m).max_by(|a, b| h[a * m + c].abs().total_cmp(&h[b * m + c].abs())).unwrap_or(c);
        if p != c {
            for k in 0..m {
                h.swap(c * m + k, p * m + k);
            }
            g.swap(c, p);
        }
        let d = h[c * m + c];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in c + 1..m {
            let f = h[r * m + c] / d;
            for k in c..m {
                h[r * m + k] -= f * h[c * m + k];
            }
            g[r] -= f * g[c];
        }
    }
    let mut x = vec![0f64; m];
    for c in (0..m).rev() {
        let s: f64 = (c + 1..m).map(|k| h[c * m + k] * x[k]).sum();
        x[c] = if h[c * m + c].abs() < 1e-300 { 0.0 } else { (g[c] - s) / h[c * m + c] };
    }
    x
}

/// Bradley–Terry ratings by penalised maximum likelihood (Newton's method), LMSYS scaling.
pub fn bradley_terry(votes: &[Vote], models: &[String]) -> Vec<f64> {
    let m = models.len();
    let ln10 = std::f64::consts::LN_10;
    // Rows (a, b, y, weight): a decisive vote is one row; a tie is two rows, one each way.
    let mut rows: Vec<(usize, usize, f64)> = Vec::new();
    for v in votes {
        let (Some(a), Some(b)) = (models.iter().position(|x| *x == v.a), models.iter().position(|x| *x == v.b)) else { continue };
        match v.winner.as_str() {
            "a" => rows.push((a, b, 1.0)),
            "b" => rows.push((a, b, 0.0)),
            _ => {
                rows.push((a, b, 1.0));
                rows.push((a, b, 0.0));
            }
        }
    }
    let c_inv = 1e-6;
    let mut beta = vec![0f64; m];
    for _ in 0..500 {
        let mut g: Vec<f64> = beta.iter().map(|b| b * c_inv).collect();
        let mut h = vec![0f64; m * m];
        for k in 0..m {
            h[k * m + k] = c_inv;
        }
        for &(a, b, y) in &rows {
            let z = ln10 * (beta[a] - beta[b]);
            let p = 1.0 / (1.0 + (-z).exp());
            let gr = (p - y) * ln10;
            g[a] += gr;
            g[b] -= gr;
            let w = p * (1.0 - p) * ln10 * ln10;
            h[a * m + a] += w;
            h[b * m + b] += w;
            h[a * m + b] -= w;
            h[b * m + a] -= w;
        }
        let step = solve(h, g, m);
        let big = step.iter().fold(0f64, |x, s| x.max(s.abs()));
        for (b, s) in beta.iter_mut().zip(&step) {
            *b -= s;
        }
        if big < 1e-12 {
            break;
        }
    }
    beta.iter().map(|b| 400.0 * b + 1000.0).collect()
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return 0.0;
    }
    let x = q * (v.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (x - lo as f64)
}

/// Whether the votes say how far apart the models are (Ford 1957): from every model there is a
/// chain of wins (a tie counts both ways) to every other. Without it the likeliest distance is
/// endless, and resampling the votes cannot show how unsure it is.
fn settled(wins: &[f64], m: usize) -> bool {
    let reaches = |beat: &dyn Fn(usize, usize) -> bool| {
        let (mut seen, mut todo) = (vec![false; m], vec![0]);
        while let Some(i) = todo.pop() {
            if !std::mem::replace(&mut seen[i], true) {
                todo.extend((0..m).filter(|&j| beat(i, j)));
            }
        }
        seen.into_iter().all(|x| x)
    };
    m > 0 && reaches(&|i, j| wins[i * m + j] > 0.0) && reaches(&|i, j| wins[j * m + i] > 0.0)
}

/// The leaderboard: per model Elo and Bradley–Terry with bootstrap 95 % intervals, games, wins,
/// and the win-rate matrix.
pub fn ratings(votes: &[Vote], resamples: usize) -> Json {
    let models = names(votes);
    let m = models.len();
    let e = elo(votes, &models);
    let bt = bradley_terry(votes, &models);
    let mut s = 0x853C_49E6_748F_EA9Bu64;
    let mut boot_bt: Vec<Vec<f64>> = vec![Vec::new(); m];
    let mut boot_elo: Vec<Vec<f64>> = vec![Vec::new(); m];
    for _ in 0..resamples {
        let sample: Vec<Vote> = (0..votes.len())
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                votes[(s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % votes.len()].clone()
            })
            .collect();
        let b = bradley_terry(&sample, &models);
        let o = elo(&sample, &models);
        for k in 0..m {
            boot_bt[k].push(b[k]);
            boot_elo[k].push(o[k]);
        }
    }
    let mut wins = vec![0f64; m * m];
    let mut games = vec![0f64; m * m];
    for v in votes {
        let (Some(a), Some(b)) = (models.iter().position(|x| *x == v.a), models.iter().position(|x| *x == v.b)) else { continue };
        games[a * m + b] += 1.0;
        games[b * m + a] += 1.0;
        let (wa, wb) = match v.winner.as_str() {
            "a" => (1.0, 0.0),
            "b" => (0.0, 1.0),
            _ => (0.5, 0.5),
        };
        wins[a * m + b] += wa;
        wins[b * m + a] += wb;
    }
    let settled = settled(&wins, m);
    let mut board: Vec<Json> = (0..m)
        .map(|k| {
            let g: f64 = (0..m).map(|j| games[k * m + j]).sum();
            let w: f64 = (0..m).map(|j| wins[k * m + j]).sum();
            let (lo, hi) = if resamples > 0 { (percentile(&mut boot_bt[k], 0.025), percentile(&mut boot_bt[k], 0.975)) } else { (bt[k], bt[k]) };
            let (elo_lo, elo_hi) = if resamples > 0 { (percentile(&mut boot_elo[k], 0.025), percentile(&mut boot_elo[k], 0.975)) } else { (e[k], e[k]) };
            obj! { "model" => models[k].clone(), "bt" => bt[k], "bt_lo" => if settled { Json::from(lo) } else { Json::Null }, "bt_hi" => if settled { Json::from(hi) } else { Json::Null }, "elo" => e[k], "elo_lo" => elo_lo, "elo_hi" => elo_hi, "games" => g, "wins" => w, "win_rate" => if g > 0.0 { w / g } else { 0.0 } }
        })
        .collect();
    board.sort_by(|a, b| b.get("bt").and_then(Json::as_f64).unwrap_or(0.0).total_cmp(&a.get("bt").and_then(Json::as_f64).unwrap_or(0.0)));
    let order: Vec<String> = board.iter().filter_map(|b| b.get("model").and_then(Json::as_str).map(String::from)).collect();
    let idx: Vec<usize> = order.iter().filter_map(|n| models.iter().position(|m| m == n)).collect();
    let matrix: Vec<Json> = idx.iter().map(|&i| Json::Array(idx.iter().map(|&j| if games[i * m + j] > 0.0 { Json::from(wins[i * m + j] / games[i * m + j]) } else { Json::Null }).collect())).collect();
    let ties = votes.iter().filter(|v| v.winner == "tie" || v.winner == "bad").count();
    obj! { "votes" => votes.len(), "ties" => ties, "resamples" => resamples, "settled" => settled, "board" => Json::Array(board), "order" => order, "win_rate" => Json::Array(matrix) }
}

/// The pair to show next: the two models with the fewest games between them, sides shuffled.
pub fn next_pair(models: &[String], votes: &[Vote], seed: u64) -> Option<(usize, usize)> {
    if models.len() < 2 {
        return None;
    }
    let mut best: Option<(usize, usize, usize, u64)> = None;
    let mut s = seed | 1;
    for i in 0..models.len() {
        for j in i + 1..models.len() {
            let n = votes.iter().filter(|v| (v.a == models[i] && v.b == models[j]) || (v.a == models[j] && v.b == models[i])).count();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if best.is_none_or(|b| (n, s) < (b.2, b.3)) {
                best = Some((i, j, n, s));
            }
        }
    }
    let (i, j, _, r) = best?;
    Some(if r & 2 == 0 { (i, j) } else { (j, i) })
}

/// One side's answer as it is written.
#[derive(Debug, Clone, Default)]
pub struct Answer {
    pub text: String,
    pub tokens: usize,
    pub seconds: f64,
    pub done: bool,
    pub error: String,
}

/// Write an answer to `prompt` on a thread (chat template when the model has one), streaming
/// into `out`. `stop` ends it early.
pub fn answer(engine: Arc<Engine>, prompt: String, max_tokens: usize, temperature: f32, seed: u64, out: Arc<Mutex<Answer>>, stop: Arc<AtomicBool>) {
    std::thread::Builder::new()
        .name("arena-answer".into())
        .spawn(move || {
            let ids = if engine.template.is_some() { crate::views::run::prompt(&engine, &[Message { role: "user".into(), content: prompt.clone() }], false) } else { engine.tokenizer.with_start(engine.tokenizer.encode(&prompt)) };
            let stops = crate::views::run::stop_tokens(&engine);
            let mut session = Session::new(&engine.model);
            let sampling = if temperature <= 0.0 { Sampling::greedy() } else { Sampling { temperature, seed, ..Default::default() } };
            let started = std::time::Instant::now();
            let mut got: Vec<u32> = Vec::new();
            let r = session.generate(&ids, &sampling, max_tokens, &stops, |step| {
                if stops.contains(&step.token) || stop.load(Ordering::SeqCst) {
                    return Flow::Stop;
                }
                got.push(step.token);
                let text = engine.tokenizer.decode(&got, true);
                if let Ok(mut a) = out.lock() {
                    a.text = text;
                    a.tokens = got.len();
                    a.seconds = started.elapsed().as_secs_f64();
                }
                Flow::Continue
            });
            if let Ok(mut a) = out.lock() {
                a.done = true;
                a.seconds = started.elapsed().as_secs_f64();
                if let Err(e) = r {
                    a.error = e.to_string();
                }
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &str, b: &str, w: &str) -> Vote {
        Vote { a: a.into(), b: b.into(), winner: w.into(), prompt: String::new(), when: String::new() }
    }

    #[test]
    fn stronger_model_rates_higher_and_ties_pull_together() {
        let mut votes = Vec::new();
        for i in 0..30 {
            votes.push(v("x", "y", if i % 3 == 0 { "b" } else { "a" }));
            votes.push(v("y", "z", if i % 4 == 0 { "tie" } else { "a" }));
        }
        let j = ratings(&votes, 50);
        let order: Vec<&str> = j.get("order").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_str).collect();
        assert_eq!(order, ["x", "y", "z"]);
        let board = j.get("board").and_then(Json::as_array).unwrap();
        // Mean BT rating is 1000 (sum-zero coefficients).
        let mean: f64 = board.iter().map(|b| b.get("bt").and_then(Json::as_f64).unwrap()).sum::<f64>() / 3.0;
        assert!((mean - 1000.0).abs() < 1e-6, "{mean}");
        for b in board {
            let (lo, x, hi) = (b.get("bt_lo").and_then(Json::as_f64).unwrap(), b.get("bt").and_then(Json::as_f64).unwrap(), b.get("bt_hi").and_then(Json::as_f64).unwrap());
            assert!(lo <= x + 1.0 && x <= hi + 1.0, "{lo} {x} {hi}");
        }
        assert_eq!(j.get("settled").and_then(Json::as_bool), Some(true));
        assert!(next_pair(&["x".into(), "y".into(), "z".into()], &votes, 3).is_some_and(|(i, j)| i != j));
    }

    #[test]
    fn a_model_that_never_lost_has_no_interval() {
        let one_sided = ratings(&[v("x", "y", "a"), v("x", "y", "a")], 50);
        assert_eq!(one_sided.get("settled").and_then(Json::as_bool), Some(false));
        assert!(one_sided.get("board").and_then(Json::as_array).unwrap().iter().all(|b| b.get("bt_lo").is_some_and(Json::is_null)));
        // A circle of wins, or a tie, is enough.
        let circle = [v("x", "y", "a"), v("y", "z", "a"), v("z", "x", "a")];
        assert_eq!(ratings(&circle, 0).get("settled").and_then(Json::as_bool), Some(true));
        assert_eq!(ratings(&circle[..2], 0).get("settled").and_then(Json::as_bool), Some(false));
        assert_eq!(ratings(&[v("x", "y", "tie")], 0).get("settled").and_then(Json::as_bool), Some(true));
    }
}
