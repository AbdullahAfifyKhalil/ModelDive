//! `rely` for recommenders, graph networks, text encoders, policies, listeners, translators and
//! generators. Pictures, tables and series are in `rely_kinds`.

use std::sync::Arc;

use modeldive_core::{bail, Result};

use crate::audio_model::AudioModel;
use crate::encoder::{Encoder, Task};
use crate::rec::{Body, Query, Rec, Table};
use crate::rec_data::RecData;
use crate::rely::{skipping, Ask, Blank, Cut, LayerOf, Part, Picture, Plan, Shown, Spot, Subject, Unit};
use crate::rely_kinds::{likeness, noisy, spread, stretches, unit_of};
use crate::ts::Rng;

fn layer_names(n: usize) -> Vec<LayerOf> {
    (0..n).map(|l| LayerOf { name: (l + 1).to_string(), skips: true }).collect()
}

/// The log of every chance in a row of scores.
fn log_chances(row: &[f32]) -> Vec<f32> {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let all = top + row.iter().map(|v| (v - top).exp()).sum::<f32>().ln();
    row.iter().map(|v| v - all).collect()
}

/// The log chance of one entry of a row, and how far it is ahead of the best other one.
fn one_of(row: &[f32], id: usize) -> (f32, f32) {
    let l = log_chances(row);
    let other = l.iter().enumerate().filter(|(i, _)| *i != id).map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max);
    let at = l.get(id).copied().unwrap_or(f32::NEG_INFINITY);
    (at, at - other)
}

/// Words that were blanked, as they are shown.
fn words_shown(names: Vec<String>) -> crate::rely::Show {
    Box::new(move |k| Shown::Words(names.iter().zip(k).map(|(n, k)| if *k { n.clone() } else { String::new() }).collect()))
}

// ------------------------------------------------------------------ recommenders

/// The same recommender around other weights.
pub fn with_body(r: &Rec, body: Body) -> Rec {
    Rec {
        arch: r.arch,
        body,
        origin: String::new(),
        users: r.users,
        items: r.items,
        first_item: r.first_item,
        fields: r.fields.clone(),
        max_len: r.max_len,
        dataset: None,
        notes: Vec::new(),
        params: r.params,
    }
}

fn mean_row(t: &Table) -> Vec<f32> {
    let mut m = vec![0f32; t.d];
    t.w.chunks(t.d.max(1)).for_each(|r| m.iter_mut().zip(r).for_each(|(a, b)| *a += b / t.rows.max(1) as f32));
    m
}

/// Put `fill` in the place of some numbers of one row.
fn blank_row(t: &mut Table, row: usize, dims: std::ops::Range<usize>, fill: Option<&[f32]>) {
    let d = t.d;
    for k in dims.filter(|k| *k < d) {
        t.w[row * d + k] = fill.map_or(0.0, |f| f[k]);
    }
}

/// What a recommendation rests on: the items of the history, the fields of the user and the item,
/// or the numbers the model learnt for the user. The outputs are the items not seen yet.
pub fn recommender(rec: Arc<Rec>, q: &Query, data: Option<Arc<RecData>>, cut: &Cut) -> Result<Subject> {
    let ids: Vec<usize> = rec.item_ids().collect();
    let fresh: Vec<usize> = (0..ids.len()).filter(|i| !q.history.contains(&ids[*i])).collect();
    if fresh.len() < 2 {
        bail!("There is nothing left to recommend");
    }
    let outputs = fresh.iter().map(|i| data.as_ref().map_or_else(|| format!("#{}", ids[*i]), |d| d.title(ids[*i]))).collect();
    let pick = move |all: Vec<f32>| fresh.iter().map(|i| all[*i]).collect::<Vec<f32>>();
    let title = |i: usize| data.as_ref().map_or_else(|| format!("#{i}"), |d| d.title(i));
    let subject = |parts, outputs, layers, run, show, noise, plan| Subject { parts, outputs, unit: Unit::Ranks, tolerance: Vec::new(), noise, layers, run, show, drawn: None, raw: Vec::new(), plan };

    if rec.arch.sequential() {
        let plan = Plan::settle(cut, 12, &[6, 8, 10, 12, 16, 24, 48], &[Blank::Remove], &[]);
        // The model reads the end of a long history.
        let reads = rec.max_len.max(1);
        let history: Vec<usize> = q.history[q.history.len().saturating_sub(reads)..].to_vec();
        if history.is_empty() {
            bail!("Pick at least one item for the history");
        }
        // The newest are taken out one by one; older ones stay in place.
        let fixed = history.len().saturating_sub(plan.parts);
        let parts = history[fixed..].iter().map(|&i| Part { name: title(i), spot: Spot::Item(i) }).collect();
        let layers = match &rec.body {
            Body::SasRec { blocks, .. } | Body::Bert4Rec { blocks, .. } => layer_names(blocks.len()),
            _ => Vec::new(),
        };
        let h = history.clone();
        let run = move |a: Ask| {
            let mut now = h.clone();
            if let Ask::Keep(k) = a {
                let mut at = 0;
                now.retain(|_| {
                    at += 1;
                    at <= fixed || k[at - 1 - fixed]
                });
            }
            let q = Query { user: None, history: now };
            let go = || rec.score_all(&q, data.as_deref());
            Ok(pick(match a {
                Ask::Without(l) => skipping(l, go)?,
                _ => go()?,
            }))
        };
        let show = move |k: &[bool]| Shown::Items(history.iter().enumerate().filter(|(i, _)| *i < fixed || k[*i - fixed]).map(|x| *x.1).collect());
        return Ok(subject(parts, outputs, layers, Box::new(run), Box::new(show), false, plan));
    }

    let Some(user) = q.user else { bail!("Choose a user first") };
    if user >= rec.users.max(1) {
        bail!("user {user} is outside the model's {} users", rec.users);
    }
    let blanks = [Blank::Mean, Blank::Zero];
    // Fields: a field that is out has the same row for every value.
    if let Body::WideDeep { .. } | Body::DeepFm { .. } | Body::Dcn { .. } = &rec.body {
        let plan = Plan::settle(cut, 0, &[], &blanks, &[]);
        let mean = plan.blank == Some(Blank::Mean);
        let names: Vec<String> = rec.fields.iter().map(|f| f.name.clone()).collect();
        let parts = names.iter().enumerate().map(|(i, n)| Part { name: n.clone(), spot: Spot::Entry(i, 1) }).collect();
        let run = move |a: Ask| {
            let mut body = rec.body.clone();
            let mut change = |f: &mut dyn FnMut(usize, &mut Table)| match &mut body {
                Body::WideDeep { emb, wide, .. } => emb.iter_mut().enumerate().chain(wide.iter_mut().enumerate()).for_each(|(i, t)| f(i, t)),
                Body::DeepFm { emb, lin, .. } => emb.iter_mut().enumerate().chain(lin.iter_mut().enumerate()).for_each(|(i, t)| f(i, t)),
                Body::Dcn { emb, .. } => emb.iter_mut().enumerate().for_each(|(i, t)| f(i, t)),
                _ => {}
            };
            match a {
                Ask::Keep(k) => change(&mut |i, t| {
                    if !k[i] {
                        let row = if mean { mean_row(t) } else { vec![0.0; t.d] };
                        t.w.chunks_mut(t.d).for_each(|r| r.copy_from_slice(&row));
                    }
                }),
                Ask::Noise(by, s) => {
                    let mut s = s;
                    change(&mut |_, t| {
                        s = s.wrapping_add(1);
                        t.w = noisy(&t.w, by * spread(&t.w), s);
                    })
                }
                Ask::Without(_) => {}
            }
            let r = with_body(&rec, body);
            Ok(pick(r.score_all(&Query { user: Some(user), history: Vec::new() }, data.as_deref())?))
        };
        return Ok(subject(parts, outputs, Vec::new(), Box::new(run), words_shown(names), true, plan));
    }

    // The numbers learnt for this user.
    let plan = Plan::settle(cut, 16, &[4, 8, 10, 16, 32], &blanks, &[]);
    let mean = plan.blank == Some(Blank::Mean);
    let (sizes, own): (Vec<usize>, Vec<f32>) = match &rec.body {
        Body::Mf { user: u, ub, .. } => {
            let bias = ub.get(user).copied();
            (vec![u.d, usize::from(bias.is_some())], u.row(user).iter().copied().chain(bias).collect())
        }
        Body::TwoTower { user: u, .. } => (vec![u.d], u.row(user).to_vec()),
        Body::NeuMf { gu, mu, .. } => (vec![gu.d, mu.d], gu.row(user).iter().chain(mu.row(user)).copied().collect()),
        _ => bail!("This recommender runs as a graph that cannot be given half a user. Open it as a network instead"),
    };
    // Every table is cut by itself, so that no part lies across two.
    let total: usize = sizes.iter().sum();
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    for s in sizes.iter().filter(|s| **s > 0) {
        groups.extend(stretches(*s, (plan.parts * s).div_ceil(total)).into_iter().map(|(a, b)| (a + at, b + at)));
        at += s;
    }
    let is_mf = matches!(rec.body, Body::Mf { .. });
    let first = sizes[0];
    let name = |(a, b): (usize, usize)| {
        if is_mf && a >= first {
            return "bias".to_string();
        }
        let (tag, off) = if a >= first { ("m", first) } else if sizes.len() > 1 && !is_mf { ("g", 0) } else { ("u", 0) };
        if b - a == 1 { format!("{tag}{}", a - off + 1) } else { format!("{tag}{}–{}", a - off + 1, b - off) }
    };
    let parts = groups.iter().map(|g| Part { name: name(*g), spot: Spot::Entry(g.0, g.1 - g.0) }).collect();
    let (g2, own2) = (groups.clone(), own.clone());
    let by = spread(&own);
    let run = move |a: Ask| {
        let mut body = rec.body.clone();
        // `None` for a number that stays; the noise is added to every one.
        let noise: Vec<f32> = match a {
            Ask::Noise(k, s) => noisy(&vec![0.0; total], k * by, s),
            _ => vec![0.0; total],
        };
        let shake = |t: &mut Table, off: usize| {
            let d = t.d;
            t.w[user * d..(user + 1) * d].iter_mut().zip(&noise[off..]).for_each(|(v, n)| *v += n);
        };
        let out: Vec<(usize, usize)> = match a {
            Ask::Keep(k) => groups.iter().zip(k).filter(|g| !g.1).map(|g| *g.0).collect(),
            _ => Vec::new(),
        };
        let fix = |t: &mut Table, off: usize| {
            let fill = mean.then(|| mean_row(t));
            let end = off + t.d;
            for (a, b) in out.iter().filter(|g| g.0 >= off && g.0 < end) {
                blank_row(t, user, a - off..b - off, fill.as_deref());
            }
            shake(t, off);
        };
        match &mut body {
            Body::Mf { user: u, ub, .. } => {
                let d = u.d;
                fix(u, 0);
                if out.iter().any(|g| g.0 >= d) {
                    ub[user] = if mean { ub.iter().sum::<f32>() / ub.len() as f32 } else { 0.0 };
                }
            }
            Body::TwoTower { user: u, .. } => fix(u, 0),
            Body::NeuMf { gu, mu, .. } => {
                let d = gu.d;
                fix(gu, 0);
                fix(mu, d);
            }
            _ => {}
        }
        let r = with_body(&rec, body);
        Ok(pick(r.score_all(&Query { user: Some(user), history: Vec::new() }, data.as_deref())?))
    };
    let show = move |k: &[bool]| {
        let mut v = own2.clone();
        g2.iter().zip(k).filter(|g| !g.1).for_each(|((a, b), _)| v[*a..*b].fill(0.0));
        Shown::Numbers(v)
    };
    Ok(subject(parts, outputs, Vec::new(), Box::new(run), Box::new(show), true, plan))
}

// ------------------------------------------------------------------ graphs

/// What a graph network is asked: a node, a whole graph of a batch, or the links of a node.
/// Way 0 takes links out, way 1 whole nodes.
pub fn graph(net: Arc<crate::gnn::Gnn>, all: &crate::gnn::Graph, focus: usize, cut: &Cut) -> Result<Subject> {
    use crate::gnn::Task as T;
    let whole_graph = net.task == T::Graph;
    let g = Arc::new(if whole_graph { all.subgraph(focus.min(all.graph_count() - 1)) } else { all.clone() });
    if g.n == 0 || (!whole_graph && focus >= g.n) {
        bail!("There is no such node");
    }
    let plan = Plan::settle(cut, 16, &[6, 8, 10, 16, 24, 36], &[Blank::Remove], &["links", "nodes"]);
    // Nearest first; whatever lies further than the layers reach cannot matter.
    let reach = net.convs().max(1);
    let near: Vec<(usize, usize)> = if whole_graph { (0..g.n).map(|i| (i, 0)).collect() } else { g.k_hop(focus, reach) };
    let mut far = vec![usize::MAX; g.n];
    near.iter().for_each(|(i, d)| far[*i] = *d);
    let name = |i: usize| g.names.get(i).cloned().unwrap_or_else(|| (i + 1).to_string());
    let mut links: Vec<(usize, usize)> = g.src.iter().zip(&g.dst).map(|(a, b)| (*a.min(b) as usize, *a.max(b) as usize)).filter(|(a, b)| a != b && far[*a] != usize::MAX && far[*b] != usize::MAX).collect();
    links.sort_unstable_by_key(|(a, b)| (far[*a].min(far[*b]), far[*a].max(far[*b]), *a, *b));
    links.dedup();
    let parts: Vec<Part> = if plan.way == 0 {
        links.iter().filter(|(a, b)| whole_graph || far[*a].min(far[*b]) < reach).take(plan.parts).map(|&(a, b)| Part { name: format!("{} – {}", name(a), name(b)), spot: Spot::Link(a, b) }).collect()
    } else {
        near.iter().filter(|(i, _)| whole_graph || *i != focus).take(plan.parts).map(|&(i, _)| Part { name: name(i), spot: Spot::Node(i) }).collect()
    };
    if parts.is_empty() {
        bail!("This node has no links, so there is nothing around it to take out");
    }
    let spots: Vec<Spot> = parts.iter().map(|p| p.spot.clone()).collect();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    if net.task == T::Link {
        let nb = g.neighbours();
        pairs = nb[focus].iter().map(|&j| (focus, j as usize)).take(8).collect();
        pairs.extend((0..g.n).filter(|j| *j != focus && !nb[focus].contains(&(*j as u32))).take(4).map(|j| (focus, j)));
    }
    // A node or a link that is out: its links go, and a node's own values too.
    let less = {
        let (g, spots) = (g.clone(), spots.clone());
        move |k: &[bool]| {
            let mut out = (*g).clone();
            let mut gone = vec![false; g.n];
            let mut cut = std::collections::HashSet::new();
            for s in spots.iter().zip(k).filter(|s| !s.1).map(|s| s.0) {
                match *s {
                    Spot::Node(i) => gone[i] = true,
                    Spot::Link(a, b) => {
                        cut.insert((a, b));
                    }
                    _ => {}
                }
            }
            let stays: Vec<bool> = g.src.iter().zip(&g.dst).map(|(a, b)| { let (a, b) = (*a as usize, *b as usize); !gone[a] && !gone[b] && !cut.contains(&(a.min(b), a.max(b))) }).collect();
            let mut at = 0;
            let mut hold = |v: &mut Vec<u32>| { at = 0; v.retain(|_| { at += 1; stays[at - 1] }) };
            hold(&mut out.src);
            hold(&mut out.dst);
            if g.edge_f > 0 {
                out.edge_attr = g.edge_attr.chunks(g.edge_f).zip(&stays).filter(|e| *e.1).flat_map(|e| e.0.to_vec()).collect();
            }
            for i in (0..g.n).filter(|i| gone[*i]) {
                out.x[i * g.f..(i + 1) * g.f].fill(0.0);
            }
            out
        }
    };
    let read = {
        let (net, pairs) = (net.clone(), pairs.clone());
        move |g: &crate::gnn::Graph| -> Result<Vec<f32>> {
            let t = net.run(g)?;
            if !pairs.is_empty() {
                return Ok(net.link_scores(&t, &pairs));
            }
            let Some(o) = t.output() else { bail!("The model gave no output") };
            let r = if whole_graph { 0 } else { focus };
            Ok(o.values.get(r * o.width..(r + 1) * o.width).map(<[f32]>::to_vec).unwrap_or_default())
        }
    };
    let whole = read(&g)?;
    let (unit, outputs) = if !pairs.is_empty() {
        (Unit::Amount, pairs.iter().map(|p| format!("{} – {}", name(p.0), name(p.1))).collect())
    } else if whole.len() == 1 {
        (Unit::Amount, vec!["y".to_string()])
    } else {
        (unit_of(&whole), (0..whole.len()).map(|i| g.classes.get(i).cloned().unwrap_or_else(|| i.to_string())).collect())
    };
    // Only layers with weights, and not the last.
    let mut at: Vec<usize> = net.steps.iter().enumerate().filter(|(_, s)| s.is_conv() || matches!(s, crate::gnn::Step::Linear(_))).map(|x| x.0).collect();
    at.pop();
    let mut w = net.in_features;
    let widths: Vec<bool> = net.steps.iter().map(|s| { let o = s.out_width(w); let same = o == w; w = o; same }).collect();
    let layers = at.iter().map(|&i| LayerOf { name: net.names.get(i).cloned().unwrap_or_else(|| (i + 1).to_string()), skips: widths[i] }).collect();
    let g2 = g.clone();
    let l2 = less.clone();
    let run = move |a: Ask| match a {
        Ask::Keep(k) => read(&less(k)),
        Ask::Noise(by, s) => {
            let mut n = (*g).clone();
            n.x = noisy(&g.x, by * spread(&g.x), s);
            read(&n)
        }
        Ask::Without(l) => skipping(at[l], || read(&g)),
    };
    let show = move |k: &[bool]| {
        let now = l2(k);
        let out: Vec<usize> = spots.iter().zip(k).filter(|s| !s.1).filter_map(|s| if let Spot::Node(i) = s.0 { Some(*i) } else { None }).collect();
        let nodes: Vec<usize> = near.iter().map(|x| x.0).filter(|i| !out.contains(i)).collect();
        let mut links: Vec<(usize, usize)> = now.src.iter().zip(&now.dst).map(|(a, b)| (*a.min(b) as usize, *a.max(b) as usize)).filter(|(a, b)| a != b && far[*a] != usize::MAX && far[*b] != usize::MAX).collect();
        links.sort_unstable();
        links.dedup();
        Shown::Graph { nodes, links, focus: (!whole_graph).then_some(focus) }
    };
    debug_assert!(g2.n > 0);
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise: true, layers, run: Box::new(run), show: Box::new(show), drawn: None, raw: Vec::new(), plan })
}

// ------------------------------------------------------------------ text encoders

/// A text (or a pair) through an encoder. Way 0 takes out words, way 1 tokens.
pub fn encoder(m: Arc<Encoder>, text: &str, pair: Option<&str>, cut: &Cut) -> Result<Subject> {
    let whole = m.encoding(text, pair)?;
    let tk = &m.tokenizer;
    let special: Vec<bool> = {
        let s = tk.special_ids();
        whole.ids.iter().map(|i| Some(*i) == tk.cls || Some(*i) == tk.sep || Some(*i) == tk.mask || s.contains(i)).collect()
    };
    let mut blanks = Vec::new();
    if tk.mask.is_some() {
        blanks.push(Blank::Mask);
    }
    blanks.extend([Blank::Remove, Blank::Pad]);
    let plan = Plan::settle(cut, 24, &[8, 10, 16, 24, 36, 48], &blanks, &["words", "tokens"]);
    let mut words: Vec<(usize, usize)> = Vec::new();
    for t in (0..whole.ids.len()).filter(|t| !special[*t]) {
        match words.last_mut() {
            Some(w) if plan.way == 0 && w.1 == t && tk.continues(whole.ids[t]) && whole.types[t] == whole.types[t - 1] => w.1 = t + 1,
            _ => words.push((t, t + 1)),
        }
    }
    if words.is_empty() {
        bail!("There is no text to read");
    }
    let groups: Vec<(usize, usize)> = stretches(words.len(), plan.parts).into_iter().map(|(a, b)| (words[a].0, words[b - 1].1)).collect();
    let text_of = |a: usize, b: usize| {
        let mut s = String::new();
        for t in a..b {
            let w = tk.display(whole.ids[t]);
            if t > a && !tk.continues(whole.ids[t]) && !w.starts_with(' ') {
                s.push(' ');
            }
            s.push_str(&w);
        }
        s.trim().to_string()
    };
    let names: Vec<String> = groups.iter().map(|&(a, b)| text_of(a, b)).collect();
    let parts = names.iter().enumerate().map(|(i, n)| Part { name: n.clone(), spot: Spot::Word(i) }).collect();
    let stand_in = match plan.blank {
        Some(Blank::Mask) => tk.mask,
        Some(Blank::Pad) => Some(tk.pad),
        _ => None,
    };
    // Every token's place after some were cut out.
    let less = {
        let (whole, groups) = (whole.clone(), groups.clone());
        move |keep: &[bool]| -> (crate::enc_tok::Encoding, Vec<Option<usize>>) {
            let mut on = vec![true; whole.ids.len()];
            groups.iter().zip(keep).filter(|g| !g.1).for_each(|((a, b), _)| on[*a..*b].fill(false));
            let mut e = crate::enc_tok::Encoding::default();
            let mut place = vec![None; on.len()];
            for t in 0..on.len() {
                let id = if on[t] { whole.ids[t] } else if let Some(id) = stand_in { id } else { continue };
                place[t] = Some(e.ids.len());
                e.ids.push(id);
                e.pieces.push(whole.pieces[t].clone());
                e.types.push(whole.types[t]);
            }
            if e.ids.is_empty() {
                e.ids.push(whole.ids[0]);
                e.pieces.push(String::new());
                e.types.push(0);
            }
            (e, place)
        }
    };
    let first = m.forward_encoding(whole.clone(), false)?;
    let head = m.head_output(&first)?;
    let n = whole.ids.len();
    let wide = head.len() / n.max(1);
    // What is read from the output, and at which token.
    type Read = Box<dyn Fn(&crate::encoder::Pass, &[Option<usize>]) -> Result<Vec<f32>> + Send + Sync>;
    let model = m.clone();
    let raw = if m.task == Task::Embed && pair.is_none() { head.clone() } else { Vec::new() };
    let (outputs, unit, read): (Vec<String>, Unit, Read) = match m.task {
        Task::Classify => {
            let names: Vec<String> = (0..head.len()).map(|i| m.label(i)).collect();
            (names, if head.len() > 1 { Unit::Logits } else { Unit::Amount }, Box::new(move |p, _| model.head_output(p)))
        }
        Task::FillMask => {
            let Some(at) = whole.ids.iter().position(|i| Some(*i) == tk.mask) else { bail!("Put {} in the text where a word is to be guessed", tk.mask_text().unwrap_or("a mask")) };
            let l = log_chances(&head[at * wide..(at + 1) * wide]);
            let mut top: Vec<usize> = (0..wide).collect();
            top.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
            top.truncate(12);
            let names = top.iter().map(|i| tk.display(*i as u32).trim().to_string()).collect();
            let read = move |p: &crate::encoder::Pass, place: &[Option<usize>]| {
                let Some(at) = place[at] else { bail!("The gap itself was taken out") };
                let d = model.hidden;
                let states = p.states.last().map_or(&[][..], Vec::as_slice);
                let l = log_chances(&model.vocab_logits(&states[at * d..(at + 1) * d], 1).unwrap_or_default());
                let rest = l.iter().enumerate().filter(|(i, _)| !top.contains(i)).map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max);
                Ok(top.iter().map(|i| l[*i]).chain(std::iter::once(rest)).collect())
            };
            (names, Unit::LogChance, Box::new(read))
        }
        Task::Tag => {
            // The token the model is surest to give a label to.
            let best = |t: usize| {
                let l = log_chances(&head[t * wide..(t + 1) * wide]);
                l.iter().enumerate().filter(|(i, _)| m.label(*i) != "O").map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max)
            };
            let at = (0..n).filter(|t| !special[*t]).max_by(|a, b| best(*a).total_cmp(&best(*b))).unwrap_or(0);
            let names = (0..wide).map(|i| format!("{}: {}", text_of(at, at + 1), m.label(i))).collect();
            let (cut_out, silent) = (stand_in.is_none(), vec![0.0; wide]);
            let read = move |p: &crate::encoder::Pass, place: &[Option<usize>]| {
                // A word that is not there gets no label at all.
                let Some(at) = place[at] else { return if cut_out { Ok(silent.clone()) } else { bail!("The word was taken out") } };
                Ok(model.head_output(p)?[at * wide..(at + 1) * wide].to_vec())
            };
            (names, Unit::Logits, Box::new(read))
        }
        Task::Answer => {
            let Some((s, e, _, answer)) = m.answer(&first, &head) else { bail!("Give a question and a text to answer it from") };
            let read = move |p: &crate::encoder::Pass, place: &[Option<usize>]| {
                let o = model.head_output(p)?;
                let k = o.len() / 2;
                let side = |c: usize, at: usize| place[at].map_or(-20.0, |at| log_chances(&(0..k).map(|t| o[t * 2 + c]).collect::<Vec<_>>())[at].max(-20.0));
                let (a, b) = (side(0, s), side(1, e));
                Ok(vec![a + b, a, b])
            };
            (vec![answer.clone(), format!("{answer} |‹"), format!("{answer} ›|")], Unit::Amount, Box::new(read))
        }
        Task::Embed => {
            // Alone, against itself; as a pair, one text against the other.
            let other = match pair {
                Some(b) => m.embed(b)?,
                None => head.clone(),
            };
            (vec!["likeness".into()], Unit::Amount, Box::new(move |p, _| Ok(vec![crate::encoder::cosine(&model.head_output(p)?, &other)])))
        }
    };
    if m.task == Task::Embed && pair.is_some() {
        // Only the first text is taken apart; the pair is what it is compared with.
        let mut s = encoder(m.clone(), text, None, cut)?;
        let b = pair.unwrap_or_default().to_string();
        let other = m.embed(&b)?;
        let e = m.encoding(text, None)?;
        let less = splitter(&m, &e, &s.plan);
        let l = m.clone();
        s.run = Box::new(move |a| {
            let enc = if let Ask::Keep(k) = a { less(k) } else { e.clone() };
            let go = || l.forward_encoding(enc, false);
            let p = if let Ask::Without(i) = a { skipping(i, go)? } else { go()? };
            Ok(vec![crate::encoder::cosine(&l.head_output(&p)?, &other)])
        });
        return Ok(s);
    }
    let layers = layer_names(m.layers());
    let run = move |a: Ask| {
        let every = vec![true; groups.len()];
        let (e, place) = less(if let Ask::Keep(k) = a { k } else { &every });
        let go = || m.forward_encoding(e, false);
        let p = if let Ask::Without(l) = a { skipping(l, go)? } else { go()? };
        read(&p, &place)
    };
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise: false, layers, run: Box::new(run), show: words_shown(names), drawn: None, raw, plan })
}

/// The tokens left of `e` when parts of it are out, cut as `encoder` cuts it.
fn splitter(m: &Encoder, e: &crate::enc_tok::Encoding, plan: &Plan) -> impl Fn(&[bool]) -> crate::enc_tok::Encoding + Send + Sync + use<> {
    let tk = &m.tokenizer;
    let s = tk.special_ids();
    let special = |i: u32| Some(i) == tk.cls || Some(i) == tk.sep || Some(i) == tk.mask || s.contains(&i);
    let mut words: Vec<(usize, usize)> = Vec::new();
    for t in (0..e.ids.len()).filter(|t| !special(e.ids[*t])) {
        match words.last_mut() {
            Some(w) if plan.way == 0 && w.1 == t && tk.continues(e.ids[t]) => w.1 = t + 1,
            _ => words.push((t, t + 1)),
        }
    }
    let groups: Vec<(usize, usize)> = stretches(words.len(), plan.parts).into_iter().map(|(a, b)| (words[a].0, words[b - 1].1)).collect();
    let stand_in = match plan.blank {
        Some(Blank::Mask) => tk.mask,
        Some(Blank::Pad) => Some(tk.pad),
        _ => None,
    };
    let e = e.clone();
    move |keep| {
        let mut on = vec![true; e.ids.len()];
        groups.iter().zip(keep).filter(|g| !g.1).for_each(|((a, b), _)| on[*a..*b].fill(false));
        let mut o = crate::enc_tok::Encoding::default();
        for t in 0..on.len() {
            let id = if on[t] { e.ids[t] } else if let Some(i) = stand_in { i } else { continue };
            o.ids.push(id);
            o.pieces.push(e.pieces[t].clone());
            o.types.push(e.types[t]);
        }
        if o.ids.is_empty() {
            o.ids.push(e.ids[0]);
            o.pieces.push(String::new());
            o.types.push(0);
        }
        o
    }
}

// ------------------------------------------------------------------ policies

/// The names of what an environment shows, in its own order.
pub fn observation_names(p: &crate::rl_policy::Policy) -> Vec<String> {
    use crate::rl_env::EnvKind as E;
    let known: &[&str] = match p.env {
        Some(E::CartPole) => &["cart position", "cart speed", "pole angle", "pole speed"],
        Some(E::MountainCar) => &["position", "speed"],
        Some(E::Pendulum) => &["cos of angle", "sin of angle", "turning speed"],
        Some(E::Acrobot) => &["cos of angle 1", "sin of angle 1", "cos of angle 2", "sin of angle 2", "speed 1", "speed 2"],
        _ => &[],
    };
    (0..p.obs_dim).map(|i| known.get(i).filter(|_| known.len() == p.obs_dim).map_or_else(|| format!("x{}", i + 1), |s| s.to_string())).collect()
}

/// One observation of a policy. `seen` are other observations, for the mean and the spread.
/// Way 0 explains the action, way 1 the value the critic gives the situation.
pub fn policy(p: Arc<crate::rl_policy::Policy>, obs: &[f32], seen: &[Vec<f32>], cut: &Cut) -> Result<Subject> {
    let whole = p.act(obs)?;
    let ways: &[&'static str] = if whole.value.is_some() { &["action", "value"] } else { &["action"] };
    let n = obs.len();
    let blanks: &[Blank] = if seen.len() > 1 { &[Blank::Mean, Blank::Zero] } else { &[Blank::Zero] };
    let plan = Plan::settle(cut, 24, if n > 8 { &[8, 12, 16, 24, 48] } else { &[] }, blanks, ways);
    let column = |i: usize| seen.iter().filter_map(|r| r.get(i).copied()).collect::<Vec<f32>>();
    let base: Vec<f32> = (0..n).map(|i| if plan.blank == Some(Blank::Mean) { let c = column(i); c.iter().sum::<f32>() / c.len().max(1) as f32 } else { 0.0 }).collect();
    let by: Vec<f32> = if seen.len() > 1 { (0..n).map(|i| spread(&column(i))).collect() } else { vec![spread(obs); n] };
    let groups = stretches(n, plan.parts);
    let names = observation_names(&p);
    let parts = groups.iter().map(|&(a, b)| Part { name: if b - a == 1 { names[a].clone() } else { format!("{} – {}", names[a], names[b - 1]) }, spot: Spot::Entry(a, b - a) }).collect();
    let value = plan.way == 1;
    let action = |i: usize| p.env.and_then(|e| e.action_names().get(i).copied()).map_or_else(|| (i + 1).to_string(), str::to_string);
    let (outputs, unit): (Vec<String>, Unit) = if value {
        (vec!["value".into()], Unit::Amount)
    } else if !whole.probs.is_empty() {
        ((0..whole.probs.len()).map(action).collect(), Unit::Chance)
    } else if !whole.q.is_empty() {
        ((0..whole.q.len()).map(action).collect(), Unit::Ranks)
    } else {
        ((0..whole.action.len()).map(action).collect(), Unit::Amount)
    };
    let x = obs.to_vec();
    let blank = Arc::new(move |k: &[bool]| {
        let mut v = x.clone();
        groups.iter().zip(k).filter(|g| !g.1).for_each(|((a, b), _)| v[*a..*b].copy_from_slice(&base[*a..*b]));
        v
    });
    let shown = blank.clone();
    let x = obs.to_vec();
    // The hidden layers of the network (a graph file is one piece here).
    let hidden = if p.onnx.is_some() { 0 } else { p.actor.layers.len().saturating_sub(usize::from(p.head.is_none())) };
    let layers = (0..hidden).map(|l| LayerOf { name: (l + 1).to_string(), skips: false }).collect();
    let run = move |a: Ask| {
        let v = match a {
            Ask::Keep(k) => blank(k),
            Ask::Noise(a, s) => {
                let mut r = Rng::new(s);
                x.iter().zip(&by).map(|(v, b)| v + a * b * r.normal() as f32).collect()
            }
            Ask::Without(_) => x.clone(),
        };
        let d = if let Ask::Without(l) = a { skipping(l, || p.act(&v))? } else { p.act(&v)? };
        Ok(if value { vec![d.value.unwrap_or(f32::NAN)] } else if !d.probs.is_empty() { d.probs } else if !d.q.is_empty() { d.q } else { d.action })
    };
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise: true, layers, run: Box::new(run), show: Box::new(move |k| Shown::Numbers(shown(k))), drawn: None, raw: Vec::new(), plan })
}

// ------------------------------------------------------------------ sound

/// Slices of a recording against what was heard in it: the written words (Whisper, wav2vec 2),
/// a class, or a few descriptions (CLAP). 16 kHz, one channel (CLAP: its own rate).
pub fn sound(m: &AudioModel, samples: &[f32], language: Option<&str>, texts: &[String], cut: &Cut) -> Result<Subject> {
    let n = samples.len();
    if n < 1600 {
        bail!("The recording is too short to take apart");
    }
    let plan = Plan::settle(cut, 12, &[6, 8, 10, 12, 16, 24, 36], &[Blank::Zero, Blank::Noise], &[]);
    let spans = stretches(n, plan.parts);
    let parts: Vec<Part> = spans.iter().enumerate().map(|(i, &(a, b))| Part { name: (i + 1).to_string(), spot: Spot::Span(a, b) }).collect();
    let loud = spread(samples);
    let x: Arc<Vec<f32>> = Arc::new(samples.to_vec());
    // The same noise every time, a little quieter than the recording.
    let hiss = if plan.blank == Some(Blank::Noise) { noisy(&vec![0.0; n], loud * 0.5, 7) } else { vec![0.0; n] };
    let blank = {
        let (x, spans) = (x.clone(), spans.clone());
        Arc::new(move |k: &[bool]| {
            let mut v = x.to_vec();
            spans.iter().zip(k).filter(|s| !s.1).for_each(|((a, b), _)| v[*a..*b].copy_from_slice(&hiss[*a..*b]));
            v
        })
    };
    let shown = blank.clone();
    let of = move |a: Ask| match a {
        Ask::Keep(k) => blank(k),
        Ask::Noise(by, s) => noisy(&x, by * loud, s),
        Ask::Without(_) => x.to_vec(),
    };
    let hear = |a: Ask, f: &dyn Fn(&[f32]) -> Result<Vec<f32>>, of: &dyn Fn(Ask) -> Vec<f32>| {
        let v = of(a);
        if let Ask::Without(l) = a { skipping(l, || f(&v)) } else { f(&v) }
    };
    let mut raw = Vec::new();
    let (outputs, unit, layers, run): (Vec<String>, Unit, usize, crate::rely::Run) = match m {
        AudioModel::Whisper(w) => {
            use crate::whisper::{log_mel, Options, Task, WINDOW_SAMPLES};
            if n > WINDOW_SAMPLES {
                bail!("Whisper reads 30 seconds at a time. Give a shorter recording");
            }
            let o = Options { language: language.map(str::to_string), task: Task::Transcribe, max_tokens: 48, ..Options::default() };
            let t = w.transcribe_live(samples, &o, |_| crate::inspect::Flow::Continue)?;
            let ids: Vec<u32> = t.steps.iter().map(|s| s.token).filter(|i| *i < w.eot).collect();
            if ids.is_empty() {
                bail!("The model wrote nothing for this recording");
            }
            let names = std::iter::once(t.text.trim().to_string()).chain(ids.iter().map(|i| w.tokenizer.decode(&[*i], true).trim().to_string())).collect();
            let prompt = w.prompt(&t.language);
            let (w, layers) = (w.clone(), w.encoder_layers());
            let run = move |a: Ask| {
                hear(a, &|v| {
                    let e = w.encode(&log_mel(v, w.mel_bins), |_, _, _| {})?;
                    let rows = w.forced(&e, &prompt, &ids)?;
                    let (l, d): (Vec<f32>, Vec<f32>) = rows.iter().zip(&ids).map(|(r, i)| one_of(r, *i as usize)).unzip();
                    Ok([l, d].concat())
                }, &of)
            };
            (names, Unit::Words, layers, Box::new(run))
        }
        AudioModel::Speech(s) => {
            let first = s.forward(samples, &[], |_, _| {})?;
            let layers = s.layer_count();
            let m = s.clone();
            match s.task() {
                "ctc" => {
                    let c = s.ctc_decode(&first);
                    if c.words.is_empty() {
                        bail!("The model wrote nothing for this recording");
                    }
                    let fs = s.frame_seconds();
                    // The frames of every word, and what was written at each.
                    let spans: Vec<(usize, usize)> = c.words.iter().map(|w| ((w.start / fs).round() as usize, ((w.end / fs).round() as usize).min(first.frames))).collect();
                    let names = std::iter::once(c.text.trim().to_string()).chain(c.words.iter().map(|w| w.text.clone())).collect();
                    let run = move |a: Ask| {
                        hear(a, &|v| {
                            let o = m.forward(v, &[], |_, _| {})?;
                            let k = o.classes;
                            let word = |(a, b): (usize, usize)| {
                                let v: Vec<(f32, f32)> = (a..b.min(o.frames)).map(|t| one_of(&o.logits[t * k..(t + 1) * k], c.frame_ids[t] as usize)).collect();
                                let n = v.len().max(1) as f32;
                                (v.iter().map(|x| x.0).sum::<f32>() / n, v.iter().map(|x| x.1).sum::<f32>() / n)
                            };
                            let (l, d): (Vec<f32>, Vec<f32>) = spans.iter().map(|s| word(*s)).unzip();
                            Ok([l, d].concat())
                        }, &of)
                    };
                    (names, Unit::Words, layers, Box::new(run))
                }
                "classify" => {
                    let names = (0..first.logits.len()).map(|i| s.labels().get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
                    (names, Unit::Logits, layers, Box::new(move |a: Ask| hear(a, &|v| Ok(m.forward(v, &[], |_, _| {})?.logits), &of)))
                }
                _ => {
                    raw = first.pooled.clone();
                    (vec!["likeness".into()], Unit::Amount, layers, Box::new(move |a: Ask| hear(a, &|v| Ok(vec![crate::encoder::cosine(&m.forward(v, &[], |_, _| {})?.pooled, &first.pooled)]), &of)))
                }
            }
        }
        AudioModel::Ast(t) => {
            let (m, layers) = (t.clone(), t.layer_count());
            let first = t.forward(samples, |_| {})?;
            if first.logits.len() > 1 {
                let names = (0..first.logits.len()).map(|i| t.labels.get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
                // Several sounds can be there at once, so the scores rank and do not share a whole.
                (names, Unit::Ranks, layers, Box::new(move |a: Ask| hear(a, &|v| Ok(m.forward(v, |_| {})?.logits), &of)))
            } else {
                raw = first.pooled.clone();
                (vec!["likeness".into()], Unit::Amount, layers, Box::new(move |a: Ask| hear(a, &|v| Ok(vec![crate::encoder::cosine(&m.forward(v, |_| {})?.pooled, &first.pooled)]), &of)))
            }
        }
        AudioModel::Clap(c) => {
            if texts.len() < 2 {
                bail!("Give at least two descriptions to choose between");
            }
            let read: Vec<Vec<f32>> = texts.iter().map(|t| Ok(c.text_embed(t)?.0)).collect::<Result<_>>()?;
            let m = c.clone();
            let run = move |a: Ask| {
                hear(a, &|v| {
                    let e = m.audio(v, |_, _| {})?.embedding;
                    Ok(read.iter().map(|t| m.logit(&e, t)).collect())
                }, &of)
            };
            (texts.to_vec(), Unit::Logits, 0, Box::new(run))
        }
        _ => bail!("This model makes sound, it does not listen"),
    };
    Ok(Subject { parts, outputs, unit, tolerance: Vec::new(), noise: true, layers: layer_names(layers), run, show: Box::new(move |k| Shown::Series(shown(k), 1)), drawn: None, raw, plan })
}

// ------------------------------------------------------------------ translation

/// The words of a source text against the translation the model wrote for all of it.
pub fn translation(m: Arc<crate::seq2seq::Seq2Seq>, text: &str, source: Option<&str>, g: &crate::seq2seq::GenConfig, cut: &Cut) -> Result<Subject> {
    let (pieces, ids) = m.tokenize_lang(text, source);
    let plan = Plan::settle(cut, 24, &[8, 10, 16, 24, 36, 48], &[Blank::Unknown, Blank::Remove, Blank::Pad], &["words", "tokens"]);
    let mut words: Vec<(usize, usize)> = Vec::new();
    for (t, p) in pieces.iter().enumerate() {
        let shown = m.display(ids[t]);
        // Codes of languages and the end of the sentence are not words.
        if ids[t] == m.eos || ids[t] == m.pad || shown.trim().is_empty() && p != "▁" || p.starts_with('<') && p.ends_with('>') || p.starts_with("__") || p.starts_with(">>") || p.contains('_') && p.len() == 8 {
            continue;
        }
        let new = p.starts_with('▁') || p.starts_with(' ') || p.starts_with('Ġ');
        match words.last_mut() {
            Some(w) if plan.way == 0 && !new && w.1 == t => w.1 = t + 1,
            _ => words.push((t, t + 1)),
        }
    }
    if words.is_empty() {
        bail!("There is no text to translate");
    }
    let mut written = m.generate_ids(&ids, pieces.clone(), g, |_| crate::inspect::Flow::Continue)?.1.ids;
    written.retain(|i| *i != m.pad);
    if written.first() == Some(&g.decoder_start) {
        written.remove(0);
    }
    written.truncate(48);
    if written.iter().all(|i| *i == m.eos) {
        bail!("The model wrote nothing for this text");
    }
    let groups: Vec<(usize, usize)> = stretches(words.len(), plan.parts).into_iter().map(|(a, b)| (words[a].0, words[b - 1].1)).collect();
    let names: Vec<String> = groups.iter().map(|&(a, b)| pieces[a..b].concat().replace(['▁', 'Ġ'], " ").trim().to_string()).collect();
    let parts = names.iter().enumerate().map(|(i, n)| Part { name: n.clone(), spot: Spot::Word(i) }).collect();
    let outputs = std::iter::once(m.detokenize(&written)).chain(written.iter().map(|i| m.display(*i).trim().to_string())).collect();
    let stand_in = match plan.blank {
        Some(Blank::Unknown) => Some(m.unk),
        Some(Blank::Pad) => Some(m.pad),
        _ => None,
    };
    let decoder: Vec<u32> = std::iter::once(g.decoder_start).chain(written[..written.len() - 1].iter().copied()).collect();
    let layers = layer_names(m.encoder_layers());
    let run = move |a: Ask| {
        let mut now = Vec::with_capacity(ids.len());
        for (t, id) in ids.iter().enumerate() {
            let gone = matches!(a, Ask::Keep(k) if groups.iter().zip(k).any(|((a, b), k)| !k && (*a..*b).contains(&t)));
            if !gone {
                now.push(*id);
            } else if let Some(s) = stand_in {
                now.push(s);
            }
        }
        if now.is_empty() {
            now.push(m.eos);
        }
        let go = || m.forced_logits(&now, &decoder);
        let rows = if let Ask::Without(l) = a { skipping(l, go)? } else { go()? };
        let v = rows.len() / decoder.len();
        let (l, d): (Vec<f32>, Vec<f32>) = written.iter().enumerate().map(|(t, id)| one_of(&rows[t * v..(t + 1) * v], *id as usize)).unzip();
        Ok([l, d].concat())
    };
    Ok(Subject { parts, outputs, unit: Unit::Words, tolerance: Vec::new(), noise: false, layers, run: Box::new(run), show: words_shown(names), drawn: None, raw: Vec::new(), plan })
}

// ------------------------------------------------------------------ what is made from a text

pub type Say = Arc<dyn Fn(&str) -> Result<(Vec<f32>, u32)> + Send + Sync>;
/// A text to a picture: red, green and blue bytes, its width and its height.
pub type Paint = Arc<dyn Fn(&str) -> Result<(Vec<u8>, usize, usize)> + Send + Sync>;

/// A text cut into groups of words, and what is left of it when some of them are gone.
type Left = Arc<dyn Fn(&[bool]) -> String + Send + Sync>;

fn phrases(text: &str, plan: &Plan) -> Result<(Vec<String>, Left)> {
    let words: Vec<String> = text.split_whitespace().map(str::to_string).collect();
    if words.is_empty() {
        bail!("There is no text to take apart");
    }
    let names: Vec<String> = stretches(words.len(), plan.parts).into_iter().map(|(a, b)| words[a..b].join(" ")).collect();
    let all = names.clone();
    Ok((names, Arc::new(move |k: &[bool]| all.iter().zip(k).filter(|x| *x.1).map(|x| x.0.as_str()).collect::<Vec<_>>().join(" "))))
}

/// The colour of a sound over its time: 24 bands by 48 moments, so that two sounds of other
/// lengths can stand side by side.
fn profile(x: &[f32], rate: u32) -> Vec<f32> {
    const BANDS: usize = 24;
    const TIMES: usize = 48;
    let x = if rate == 16_000 { x.to_vec() } else { crate::audio::resample(x, rate, 16_000) };
    let mut out = vec![0f32; BANDS * TIMES];
    let wide = 400usize;
    for t in 0..TIMES {
        let at = (x.len().saturating_sub(wide)) * t / (TIMES - 1);
        for b in 0..BANDS {
            // Bands as an ear spaces them, from 100 to 7000 Hz.
            let f = 100.0 * 70f32.powf(b as f32 / (BANDS - 1) as f32);
            let turn = 2.0 * std::f32::consts::PI * f / 16_000.0;
            let (mut re, mut im) = (0f32, 0f32);
            for (i, v) in x[at.min(x.len())..(at + wide).min(x.len())].iter().enumerate() {
                let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / wide as f32).cos();
                re += v * w * (turn * i as f32).cos();
                im += v * w * (turn * i as f32).sin();
            }
            out[t * BANDS + b] = (1.0 + 10.0 * (re * re + im * im).sqrt()).ln();
        }
    }
    out
}

/// The words of a text against the sound that is made of it: how alike the sound stays, and how
/// long, how loud and how bright it is.
pub fn spoken(say: Say, text: &str, cut: &Cut) -> Result<Subject> {
    let plan = Plan::settle(cut, 10, &[4, 6, 8, 10, 16, 24], &[Blank::Remove], &[]);
    let (names, left) = phrases(text, &plan)?;
    let parts = names.iter().enumerate().map(|(i, n)| Part { name: n.clone(), spot: Spot::Word(i) }).collect();
    let (wave, rate) = say(text)?;
    if wave.is_empty() {
        bail!("The model made no sound of this text");
    }
    let whole = profile(&wave, rate);
    let none = vec![0f32; whole.len()];
    let raw = whole.clone();
    let run = move |a: Ask| {
        let now = match a {
            Ask::Keep(k) if k.iter().all(|k| *k) => None,
            Ask::Keep(k) => {
                let t = left(k);
                // Of no words nothing is said.
                Some(if t.is_empty() { (Vec::new(), rate) } else { say(&t)? })
            }
            _ => None,
        };
        let (w, r) = now.as_ref().map_or((&wave[..], rate), |n| (&n.0[..], n.1));
        let alike = if w.is_empty() { 0.0 } else { likeness(&profile(w, r), &whole, &none) };
        let loud = (w.iter().map(|v| v * v).sum::<f32>() / w.len().max(1) as f32).sqrt();
        let turns = w.windows(2).filter(|v| (v[0] < 0.0) != (v[1] < 0.0)).count();
        let long = w.len() as f32 / r.max(1) as f32;
        Ok(vec![alike, long, 100.0 * loud, if long > 0.0 { turns as f32 / 2.0 / long } else { 0.0 }])
    };
    let outputs = ["likeness", "seconds", "loudness", "brightness (Hz)"].map(String::from).to_vec();
    Ok(Subject { parts, outputs, unit: Unit::Amount, tolerance: Vec::new(), noise: false, layers: Vec::new(), run: Box::new(run), show: words_shown(names), drawn: None, raw, plan })
}

/// The words of a description against the picture that is painted from it, begun from the same
/// noise every time.
pub fn painted(paint: Paint, text: &str, cut: &Cut) -> Result<Subject> {
    let plan = Plan::settle(cut, 8, &[4, 6, 8, 10, 16, 24], &[Blank::Remove], &[]);
    let (names, left) = phrases(text, &plan)?;
    let parts: Vec<Part> = names.iter().enumerate().map(|(i, n)| Part { name: n.clone(), spot: Spot::Word(i) }).collect();
    // A picture takes long: the last ones are kept, for whoever wants to see them.
    type Kept = (String, Arc<(Vec<u8>, usize, usize)>);
    let kept: Arc<std::sync::Mutex<Vec<Kept>>> = Arc::default();
    let make: Arc<dyn Fn(&str) -> Result<Arc<(Vec<u8>, usize, usize)>> + Send + Sync> = Arc::new(move |t: &str| {
        if let Some(p) = kept.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|k| k.0 == t) {
            return Ok(p.1.clone());
        }
        let p = Arc::new(paint(t)?);
        let mut k = kept.lock().unwrap_or_else(|e| e.into_inner());
        if k.len() >= 40 {
            k.remove(0);
        }
        k.push((t.to_string(), p.clone()));
        Ok(p)
    });
    let every = vec![true; parts.len()];
    let whole = make(&left(&every))?;
    let empty = make("")?;
    let (w, h) = (whole.1, whole.2);
    if w * h == 0 || whole.0.len() != empty.0.len() {
        bail!("The model made no picture of this text");
    }
    let areas: Vec<Vec<usize>> = (0..5).map(|q| (0..w * h * 3).filter(|i| { let (y, x) = (i / 3 / w, i / 3 % w); q == 0 || (q - 1) / 2 == usize::from(y * 2 >= h) && (q - 1) % 2 == usize::from(x * 2 >= w) }).collect()).collect();
    let raw = whole.0.iter().map(|v| f32::from(*v) / 255.0).collect();
    let (make2, left2) = (make.clone(), left.clone());
    let run = move |a: Ask| {
        let now = match a {
            Ask::Keep(k) => make(&left(k))?,
            _ => whole.clone(),
        };
        let at = |p: &[u8], a: &[usize]| a.iter().map(|i| f32::from(p[*i]) / 255.0).collect::<Vec<f32>>();
        Ok(areas.iter().map(|a| likeness(&at(&now.0, a), &at(&whole.0, a), &at(&empty.0, a))).collect())
    };
    let drawn = move |k: &[bool]| {
        let p = make2(&left2(k)).ok()?;
        Some(Picture { w: p.1, h: p.2, px: p.0.chunks_exact(3).map(|c| u32::from_le_bytes([c[0], c[1], c[2], 255])).collect() })
    };
    let outputs = ["likeness", "top left", "top right", "bottom left", "bottom right"].map(String::from).to_vec();
    Ok(Subject { parts, outputs, unit: Unit::Amount, tolerance: Vec::new(), noise: false, layers: Vec::new(), run: Box::new(run), show: words_shown(names), drawn: Some(Box::new(drawn)), raw, plan })
}

// ------------------------------------------------------------------ generators

/// The numbers a generator starts from, against the picture (or the point) it makes.
pub fn generator(m: Arc<crate::gen::Gen>, z: &[f32], psi: f32, temperature: f32, cut: &Cut) -> Result<Subject> {
    if m.is_discriminator() {
        bail!("This is the half of a GAN that judges pictures. It makes none, so there is nothing to take apart");
    }
    let n = z.len();
    if n == 0 {
        bail!("This generator starts from nothing that can be taken apart");
    }
    let plan = Plan::settle(cut, 16, if n > 4 { &[4, 8, 10, 16, 24, 32] } else { &[] }, &[Blank::Zero, Blank::Noise], &[]);
    let groups = stretches(n, plan.parts);
    let parts = groups.iter().map(|&(a, b)| Part { name: if b - a == 1 { format!("z{}", a + 1) } else { format!("z{}–{}", a + 1, b) }, spot: Spot::Entry(a, b - a) }).collect::<Vec<_>>();
    // Zero is the middle of what it was trained on; the other choice is a second random draw.
    let base = if plan.blank == Some(Blank::Noise) { noisy(&vec![0.0; n], 1.0, 11) } else { vec![0.0; n] };
    let x = z.to_vec();
    let blank = Arc::new(move |k: &[bool]| {
        let mut v = x.clone();
        groups.iter().zip(k).filter(|g| !g.1).for_each(|((a, b), _)| v[*a..*b].copy_from_slice(&base[*a..*b]));
        v
    });
    let make = { let m = m.clone(); move |z: &[f32]| m.generate(z, psi, temperature) };
    let whole = make(z)?;
    let empty = make(&blank(&vec![false; parts.len()]))?;
    let point = whole.h == 1 && whole.w <= 64;
    let raw = whole.data.clone();
    let (c, h, w) = (whole.c, whole.h, whole.w);
    // The whole picture, then its four quarters.
    let cells = move |q: usize| -> Vec<usize> { (0..c * h * w).filter(|i| { let (y, x) = (i / w % h, i % w); q == 0 || (q - 1) / 2 == usize::from(y * 2 >= h) && (q - 1) % 2 == usize::from(x * 2 >= w) }).collect() };
    let areas: Vec<Vec<usize>> = (0..5).map(cells).collect();
    let read = move |v: &crate::gen_nn::Chw| -> Vec<f32> {
        if point {
            return v.data.clone();
        }
        let at = |d: &[f32], a: &[usize]| a.iter().map(|i| d[*i]).collect::<Vec<f32>>();
        areas.iter().map(|a| likeness(&at(&v.data, a), &at(&whole.data, a), &at(&empty.data, a))).collect()
    };
    let outputs = if point { (0..w).map(|i| format!("y{}", i + 1)).collect() } else { ["likeness", "top left", "top right", "bottom left", "bottom right"].map(String::from).to_vec() };
    let (b2, b3, z, make2) = (blank.clone(), blank.clone(), z.to_vec(), make.clone());
    let run = move |a: Ask| {
        Ok(read(&make(&match a {
            Ask::Keep(k) => blank(k),
            Ask::Noise(by, s) => noisy(&z, by, s),
            Ask::Without(_) => z.clone(),
        })?))
    };
    let drawn = move |k: &[bool]| {
        let y = make2(&b2(k)).ok()?;
        (!point).then(|| Picture { w: y.w, h: y.h, px: crate::gen::to_rgba(&y, m.range()) })
    };
    Ok(Subject { parts, outputs, unit: Unit::Amount, tolerance: Vec::new(), noise: true, layers: Vec::new(), run: Box::new(run), show: Box::new(move |k| Shown::Numbers(b3(k))), drawn: Some(Box::new(drawn)), raw, plan })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rely::{Bench, Measure};

    /// Each word is a tone of its own length, or paints a corner of its own.
    #[test]
    fn a_sound_and_a_picture_rest_on_their_words() {
        let say: Say = Arc::new(|t| {
            Ok((t.split_whitespace().flat_map(|w| { let f = 200.0 + 300.0 * w.len() as f32; (0..1600 * w.len()).map(move |i| 0.3 * (2.0 * std::f32::consts::PI * f * i as f32 / 16_000.0).sin()) }).collect(), 16_000))
        });
        let b = Bench::new(spoken(say, "a loooooong word", &Cut::default()).unwrap()).unwrap();
        let whole = b.whole().unwrap();
        assert!((whole[0] - 1.0).abs() < 1e-5 && (whole[1] - 1.4).abs() < 0.01, "{whole:?}");
        let w = b.weigh(1, Measure::Score, 8, 1, &|_| {}).unwrap();
        // The long word is nine fourteenths of the time.
        assert!((w.share[1] - 0.9).abs() < 0.01, "{:?}", w.share);
        let w = b.weigh(0, Measure::Score, 8, 1, &|_| {}).unwrap();
        assert!(w.share[1] > w.share[0], "{:?}", w.share);

        let paint: Paint = Arc::new(|t| {
            let mut p = vec![20u8; 8 * 8 * 3];
            for (word, x0, y0) in [("sun", 0, 0), ("sea", 4, 4)] {
                if t.contains(word) {
                    (0..16).for_each(|i| { let at = ((y0 + i / 4) * 8 + x0 + i % 4) * 3; p[at..at + 3].fill(240); });
                }
            }
            Ok((p, 8, 8))
        });
        let b = Bench::new(painted(paint, "sun and sea", &Cut::default()).unwrap()).unwrap();
        let top = b.weigh(1, Measure::Score, 8, 1, &|_| {}).unwrap();
        assert!(top.share[0] > 0.99 && top.share[1].abs() < 1e-4 && top.share[2].abs() < 1e-4, "{:?}", top.share);
        let all = b.weigh(0, Measure::Score, 8, 1, &|_| {}).unwrap();
        assert!((all.share[0] - 0.5).abs() < 1e-3 && (all.share[2] - 0.5).abs() < 1e-3, "{:?}", all.share);
        assert_eq!(b.subject.drawn.as_ref().unwrap()(&[true, true, false]).unwrap().px[0].to_le_bytes()[0], 240);
    }
}
