//! Datasets 3-D as the shared scene (`xr::scene`, the headset protocol): a dataset laid out so
//! that it says what it is. Two boards (`about`: what this set is; `how`: how to read the space),
//! one island (`isl<k>`) with a sign (`lg<k>`, also the colour legend) per label or cluster, and
//! every row (`r<i>`, `pick.unit` = row) as a card with its first words, its picture or bars of
//! its numbers. Large sets show cards for typical, unusual and sampled rows, and small tiles for
//! the rest, at most `SCENE_POINTS`. The `table` arrangement stands the same cards in columns.
//! Graph datasets keep their force layout: balls and links. While the map forms the scene's
//! timeline is the method's step. The headset reads it through `View::scene`.

use std::collections::{HashMap, HashSet};

use modeldive_core::datasets::stats::{self, ColumnType};
use modeldive_core::Json;
use modeldive_ui::canvas::Color;

use super::data3d_draw::{HIDDEN, PICKED};
use super::data3d_embed::{label_column, Method, Modality, Shared};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::xr::scene::{Cell, Edge, Node, Pick, Scene};

/// Rows sent to the headset (the protocol carries every node; a headset draws ~10k small parts
/// comfortably).
pub const SCENE_POINTS: usize = 5_500;
const SCENE_EDGES: usize = 3_000;
/// Rows that all stand as cards; larger sets get about `CARDS` cards and tiles for the rest.
const ALL_CARDS: usize = 150;
const CARDS: usize = 110;
/// Islands with a name; rows of further groups share one.
const ISLANDS: usize = 12;
/// Half a card.
const CARD: [f32; 3] = [0.088, 0.05, 0.004];
const PLAIN: [u8; 3] = [120, 140, 165];
const RED: [u8; 3] = [235, 90, 80];
/// How much higher a row stands for each metre it is further back: each is read over the one in front.
const RISE: f32 = 0.6;
/// Bars of numbers, one colour a column.
const BARS: [[u8; 3]; 6] = [[96, 170, 255], [255, 178, 84], [95, 214, 168], [214, 140, 255], [255, 128, 140], [232, 222, 120]];

/// What the page is showing, besides the rows.
pub struct Look<'a> {
    pub pos: &'a [[f32; 3]],
    pub colors: &'a [Color],
    pub state: &'a [u8],
    /// Each row's place in `legend`, or -1 (coloured by a value).
    pub cat: &'a [i32],
    pub legend: &'a [(String, Color, usize)],
    pub focus: Option<usize>,
    pub path: &'a str,
    /// What sets the colour: the key (`COLOR_BY`) and its name as shown.
    pub by: &'a str,
    pub color_by: String,
    pub taken_out: usize,
    /// Columns of cards instead of the map, sorted by this column (or by group).
    pub table: bool,
    pub sort: Option<&'a str>,
    /// Time runs along the first axis.
    pub time: bool,
    /// The app's own words for one of its example sets: (name, what it is).
    pub known: Option<(String, String)>,
    /// Colours for groups the page has not coloured.
    pub palette: &'a [Color],
}

fn rgb(c: Color) -> [u8; 3] {
    [(c.r * 255.0) as u8, (c.g * 255.0) as u8, (c.b * 255.0) as u8]
}

/// The mean colour of each label's rows, when the rows carry `red`, `green` and `blue` (0–255).
fn label_colours(rows: &[Json], labels: &[Option<String>]) -> Option<HashMap<String, [u8; 3]>> {
    let mut sums: HashMap<String, ([f64; 3], f64)> = HashMap::new();
    for (row, label) in rows.iter().zip(labels) {
        let part = |k: &str| row.get(k).and_then(Json::as_f64).filter(|v| (0.0..=255.0).contains(v));
        let c = [part("red")?, part("green")?, part("blue")?];
        let e = sums.entry(label.clone()?).or_default();
        (0..3).for_each(|k| e.0[k] += c[k]);
        e.1 += 1.0;
    }
    (!sums.is_empty()).then(|| sums.into_iter().map(|(k, (c, n))| (k, c.map(|v| (v / n) as u8))).collect())
}

fn cut(t: &str, max: usize) -> String {
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() <= max { t } else { format!("{}…", t.chars().take(max.saturating_sub(1)).collect::<String>().trim_end()) }
}

/// The longest text of a row that is not its label, shortened to a few words.
pub(super) fn own_words(row: &Json, label: Option<&str>) -> Option<String> {
    words(row, label, 34)
}

fn words(row: &Json, label: Option<&str>, max: usize) -> Option<String> {
    let Json::Object(fields) = row else { return row.as_str().map(|t| cut(t, max)) };
    if let Some((_, v)) = fields.iter().find(|(_, v)| stats::media_kind(v).is_some()) {
        let p = v.as_str().or_else(|| v.get("path").and_then(Json::as_str)).unwrap_or("");
        return std::path::Path::new(p).file_name().and_then(|f| f.to_str()).filter(|f| !f.is_empty()).map(|f| cut(f, max));
    }
    fields.iter().filter_map(|(_, v)| v.as_str()).filter(|t| Some(*t) != label && !t.trim().is_empty()).max_by_key(|t| t.len()).map(|t| cut(t, max))
}

fn number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e12 { format!("{v:.0}") } else if v.abs() >= 100.0 { format!("{v:.1}") } else { format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string() }
}

/// A row on one line, as people read it: its words, then its numbers with their names.
fn line(row: &Json, label: Option<&str>, max: usize) -> String {
    let mut out: Vec<String> = words(row, label, max).into_iter().collect();
    if let Some(f) = row.as_object() {
        out.extend(f.iter().filter_map(|(k, v)| v.as_f64().filter(|_| label != Some(stats::brief(v, 40).as_str())).map(|v| format!("{k} {}", number(v)))));
    }
    if out.is_empty() {
        out.push(stats::brief(row, max));
    }
    cut(&out.join("  ·  "), max)
}

/// The columns, from a sample of the rows, and the numeric ones with their range over all rows.
struct Columns {
    names: Vec<String>,
    numeric: Vec<(String, f64, f64)>,
    words: bool,
}

fn columns(s: &Shared) -> Columns {
    let step = s.rows.len().div_ceil(400).max(1);
    let some: Vec<Json> = s.rows.iter().step_by(step).cloned().collect();
    let label = label_column(&some);
    let schema = stats::schema(&some);
    let numeric = schema
        .iter()
        .filter(|c| matches!(c.kind, ColumnType::Int | ColumnType::Float) && Some(&c.name) != label.as_ref())
        .filter_map(|c| {
            let (lo, hi) = s.rows.iter().filter_map(|r| r.get(&c.name).and_then(Json::as_f64)).filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
            (hi > lo).then(|| (c.name.clone(), lo, hi))
        })
        .collect();
    let words = schema.iter().any(|c| c.kind == ColumnType::Text && Some(&c.name) != label.as_ref());
    Columns { names: schema.into_iter().map(|c| c.name).collect(), numeric, words }
}

/// What the islands (or columns) stand for.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Label,
    Cluster,
    Other,
    Column,
}

struct Group {
    name: String,
    color: [u8; 3],
    rows: Vec<usize>,
    /// The node of its sign.
    id: String,
    /// The most typical rows, and the ones unlike their group (strongest first, with the reason).
    typical: Vec<usize>,
    odd: Vec<(usize, String)>,
}

/// Which group each row belongs to; the visible rows only. More than `ISLANDS` share the last.
fn groups(s: &Shared, look: &Look, n: usize) -> (Vec<Group>, Vec<u32>, Kind, bool) {
    let shown = |i: usize| look.state.get(i).copied() != Some(HIDDEN);
    let labelled = s.labels.iter().take(n).any(Option::is_some);
    let mut recolour = false;
    // The page's own colours, when they name something; else the label, else what was found alike.
    let (mut names, of, kind): (Vec<(String, [u8; 3])>, Vec<u32>, Kind) = if !look.legend.is_empty() && look.cat.len() >= n && (look.by != "label" || labelled) {
        let kind = match look.by {
            "label" => Kind::Label,
            "cluster" => Kind::Cluster,
            _ => Kind::Other,
        };
        (look.legend.iter().map(|(a, c, _)| (a.clone(), rgb(*c))).collect(), look.cat[..n].iter().map(|c| u32::try_from(*c).unwrap_or(u32::MAX)).collect(), kind)
    } else {
        let key = |i: usize| -> String {
            if labelled {
                s.labels[i].clone().unwrap_or_else(|| tr("No label"))
            } else {
                match s.cluster.get(i) {
                    Some(c) if *c >= 0 => trf("Group {}", &[&(c + 1)]),
                    Some(_) => tr("In no group"),
                    None => tr("All rows"),
                }
            }
        };
        let mut ids: HashMap<String, u32> = HashMap::new();
        let mut count: Vec<(String, usize)> = Vec::new();
        let of: Vec<u32> = (0..n)
            .map(|i| {
                let k = key(i);
                let g = *ids.entry(k).or_insert_with_key(|k| {
                    count.push((k.clone(), 0));
                    count.len() as u32 - 1
                });
                count[g as usize].1 += 1;
                g
            })
            .collect();
        let mut order: Vec<usize> = (0..count.len()).collect();
        order.sort_by_key(|g| std::cmp::Reverse(count[*g].1));
        let mut place = vec![0u32; order.len()];
        order.iter().enumerate().for_each(|(to, from)| place[*from] = to as u32);
        recolour = look.by == "label" && !look.palette.is_empty();
        let names = order.iter().enumerate().map(|(k, g)| (count[*g].0.clone(), if recolour { rgb(look.palette[k % look.palette.len()]) } else { PLAIN })).collect();
        (names, of.into_iter().map(|g| place[g as usize]).collect(), if labelled { Kind::Label } else { Kind::Cluster })
    };
    // Rows that are colours: each group is shown in its own, not in the next one of the palette.
    if let Some(m) = label_colours(&s.rows, &s.labels).filter(|_| look.by == "label") {
        names.iter_mut().for_each(|(l, c)| *c = m.get(l).copied().unwrap_or(*c));
    }
    let more = names.len() > ISLANDS;
    names.truncate(ISLANDS);
    let mut out: Vec<Group> = names.into_iter().enumerate().map(|(k, (name, color))| Group { name, color, rows: Vec::new(), id: format!("lg{k}"), typical: Vec::new(), odd: Vec::new() }).collect();
    if more || of.contains(&u32::MAX) {
        out.push(Group { name: tr("Other groups"), color: PLAIN, rows: Vec::new(), id: "rest".into(), typical: Vec::new(), odd: Vec::new() });
    }
    let last = out.len() as u32 - 1;
    let of: Vec<u32> = of.into_iter().map(|g| g.min(last)).collect();
    (0..n).filter(|i| shown(*i)).for_each(|i| out[of[i] as usize].rows.push(i));
    (out, of, kind, recolour)
}

/// Groups by a column's values: a number in up to eight equal parts from low to high, words by
/// their value. None when no row has such a column.
fn by_column(s: &Shared, look: &Look, n: usize, col: &str) -> Option<Vec<Group>> {
    let rows: Vec<usize> = (0..n).filter(|i| look.state.get(*i).copied() != Some(HIDDEN)).collect();
    let plain = |name: String, rows: Vec<usize>| Group { name, color: PLAIN, rows, id: String::new(), typical: Vec::new(), odd: Vec::new() };
    let num = |i: usize| s.rows[i].get(col).and_then(Json::as_f64).filter(|v| v.is_finite());
    let mut with: Vec<(f64, usize)> = rows.iter().filter_map(|i| num(*i).map(|v| (v, *i))).collect();
    let mut out: Vec<Group> = Vec::new();
    let mut none: Vec<usize> = Vec::new();
    if with.is_empty() {
        let mut at: HashMap<String, usize> = HashMap::new();
        for &i in &rows {
            let Some(v) = s.rows[i].get(col).filter(|v| !v.is_null()) else {
                none.push(i);
                continue;
            };
            let k = *at.entry(stats::brief(v, 40)).or_insert_with_key(|k| {
                out.push(plain(k.clone(), Vec::new()));
                out.len() - 1
            });
            out[k].rows.push(i);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        if out.len() > ISLANDS {
            let rest = out.split_off(ISLANDS).into_iter().flat_map(|g| g.rows).collect();
            out.push(plain(tr("Other groups"), rest));
        }
    } else {
        none.extend(rows.iter().filter(|i| num(**i).is_none()));
        with.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let per = with.len().div_ceil(8).max(4);
        for part in with.chunks(per) {
            let (a, b) = (part[0].0, part[part.len() - 1].0);
            out.push(plain(if a == b { number(a) } else { format!("{} – {}", number(a), number(b)) }, part.iter().map(|x| x.1).collect()));
        }
    }
    if out.is_empty() {
        return None;
    }
    if !none.is_empty() {
        out.push(plain(tr("No value"), none));
    }
    out.iter_mut().enumerate().for_each(|(k, g)| g.id = format!("col{k}"));
    Some(out)
}

/// Whether some row has this column (what `arrange` accepts).
pub(super) fn has_column(rows: &[Json], col: &str) -> bool {
    rows.iter().any(|r| r.get(col).is_some_and(|v| !v.is_null()))
}

/// Typical rows (closest to the middle of their group, in the numbers the map is made of) and the
/// ones unlike their group, with the reason. Returns each group's rows, closest first.
fn character(s: &Shared, look: &Look, n: usize, groups: &mut [Group], of: &[u32]) -> Vec<Vec<usize>> {
    let full = s.dim > 0 && s.emb.len() == n * s.dim;
    let names: Vec<String> = groups.iter().map(|g| g.name.clone()).collect();
    let mut out = Vec::with_capacity(groups.len());
    for (k, g) in groups.iter_mut().enumerate() {
        // Very large groups are judged by an even sample of them.
        let some: Vec<usize> = g.rows.iter().step_by(g.rows.len().div_ceil(8_000).max(1)).copied().collect();
        let d = if full { s.dim } else { 3 };
        let at = |i: usize| if full { &s.emb[i * d..(i + 1) * d] } else { &look.pos[i][..] };
        let mut mid = vec![0f32; d];
        for &i in &some {
            mid.iter_mut().zip(at(i)).for_each(|(m, v)| *m += v / some.len() as f32);
        }
        let mut near: Vec<(f32, usize)> = some.iter().map(|&i| (mid.iter().zip(at(i)).map(|(m, v)| (m - v) * (m - v)).sum(), i)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let order: Vec<usize> = near.into_iter().map(|x| x.1).collect();
        // Few rows have no typical one; all of the same kind do.
        if g.rows.len() > 3 {
            g.typical = order.iter().take(3).copied().collect();
        }
        let mut odd: Vec<(f32, usize, String)> = Vec::new();
        if names.len() > 1 || !s.lof.is_empty() {
            let nk = s.near_k;
            for &i in &g.rows {
                if nk >= 3 && s.near.len() == n * nk {
                    let mut votes = [0usize; ISLANDS + 1];
                    s.near[i * nk..(i + 1) * nk].iter().for_each(|j| votes[(of[*j as usize] as usize).min(ISLANDS)] += 1);
                    let (b, c) = votes.iter().enumerate().max_by_key(|(_, c)| **c).map_or((k, 0), |(b, c)| (b, *c));
                    if b != k && c * 5 >= nk * 4 {
                        odd.push((1.0 + c as f32 / nk as f32, i, trf("Unlike its group: {} of the {} rows most like it are in “{}”", &[&c, &nk, &names[b]])));
                        continue;
                    }
                }
                if let Some(l) = s.lof.get(i).filter(|l| l.is_finite() && **l > 1.6) {
                    odd.push(((l - 1.0).min(1.7), i, tr("Unusual: it stands far from every other row")));
                }
            }
        }
        odd.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        g.odd = odd.into_iter().map(|(_, i, w)| (i, w)).collect();
        g.typical.retain(|i| !g.odd.iter().any(|o| o.0 == *i));
        out.push(order);
    }
    out
}

/// Up to `k` of a list, evenly spread, its first and last among them.
fn spread(v: &[usize], k: usize) -> Vec<usize> {
    if v.len() <= k || k < 2 {
        return v.iter().take(k).copied().collect();
    }
    (0..k).map(|j| v[j * (v.len() - 1) / (k - 1)]).collect()
}

fn list(groups: &[Group]) -> String {
    let mut t: Vec<String> = groups.iter().take(8).map(|g| format!("{} {}", g.name, g.rows.len())).collect();
    if groups.len() > 8 {
        t.push(format!("+{}", groups.len() - 8));
    }
    t.join(", ")
}

/// What this set is, in plain words, all of it from the rows themselves.
fn about(s: &Shared, look: &Look, n: usize, cols: &Columns, groups: &[Group], kind: Kind) -> Node {
    let label = s.labels.iter().take(n).any(Option::is_some);
    let numbers = cols.numeric.len();
    let mean = s.lengths.iter().take(2000).sum::<f32>() / s.lengths.len().clamp(1, 2000) as f32;
    let what = match (s.modality.unwrap_or(Modality::Table), label) {
        (Modality::Text, true) if mean <= 160.0 => tr("a short text with a label"),
        (Modality::Text, false) if mean <= 160.0 => tr("a short text"),
        (Modality::Text, true) => tr("a long text with a label"),
        (Modality::Text, false) => tr("a long text"),
        (Modality::Image, true) => tr("a picture with a label"),
        (Modality::Image, false) => tr("a picture"),
        (Modality::Audio, true) => tr("a sound with a label"),
        (Modality::Audio, false) => tr("a sound"),
        (Modality::Graph, _) => tr("one point of a network, linked to others"),
        (Modality::Table, true) if numbers > 0 && cols.words => trf("a few words and {} numbers, with a label", &[&numbers]),
        (Modality::Table, false) if numbers > 0 && cols.words => trf("a few words and {} numbers", &[&numbers]),
        (Modality::Table, true) if numbers > 0 => trf("{} numbers with a label", &[&numbers]),
        (Modality::Table, false) if numbers > 0 => trf("{} numbers", &[&numbers]),
        (Modality::Table, _) => trf("values in {} columns", &[&cols.names.len()]),
    };
    let mut t: Vec<String> = look.known.iter().map(|k| k.1.clone()).collect();
    t.push(trf("{} rows. One row is {}.", &[&n, &what]));
    if s.total > s.rows.len() && s.done {
        t.push(trf("The whole set has {} rows; a part of them is here.", &[&s.total]));
    }
    let mut names: Vec<String> = cols.names.iter().take(8).cloned().collect();
    if cols.names.len() > 8 {
        names.push(format!("+{}", cols.names.len() - 8));
    }
    t.push(trf("Columns: {}", &[&names.join(", ")]));
    if groups.len() > 1 {
        t.push(match kind {
            Kind::Label => trf("Labels, with their rows: {}", &[&list(groups)]),
            Kind::Cluster => trf("Groups found by likeness, with their rows: {}", &[&list(groups)]),
            _ => trf("{}, with the rows of each: {}", &[&look.color_by, &list(groups)]),
        });
    }
    if look.taken_out > 0 {
        t.push(trf("Taken out by hand: {}", &[&look.taken_out]));
    }
    let file = std::path::Path::new(look.path).file_name().and_then(|f| f.to_str()).unwrap_or(look.path);
    Node::panel("about", [0.0; 3], 1.12, 0.56).label(look.known.as_ref().map_or_else(|| file.to_string(), |k| k.0.clone())).info(t.join("\n"))
}

/// How to read the space, naming what really placed the rows.
fn how(s: &Shared, look: &Look, cols: &Columns, groups: &[Group], kind: Kind, tiles: bool) -> Node {
    let graph = s.modality == Some(Modality::Graph) && !look.table;
    let mut t: Vec<String> = Vec::new();
    if graph {
        t.push(tr("Each ball is one point of the network; the lines are its links. Linked points pull each other close. A larger ball has more links."));
        t.push(trf("The colour is: {}.", &[&look.color_by]));
    } else {
        t.push(match (look.table, look.time) {
            (true, _) => match look.sort {
                Some(c) => trf("Each card is one row. The columns go from left to right by “{}”; read each one from top to bottom.", &[&c]),
                None => tr("Each card is one row. Each column is one group; read it from top to bottom."),
            },
            (_, true) => tr("Each card is one row. Time runs from left to right, and each lane is one group."),
            _ => tr("Each card is one row. Rows that are alike stand close together."),
        });
        // Without labels or a named colour the groups are the colour.
        t.push(if kind == Kind::Cluster && look.by == "label" { tr("The colour is the group found by likeness.") } else { trf("The colour is: {}.", &[&look.color_by]) });
        if !look.table && !look.time {
            if groups.len() > 1 {
                t.push(match kind {
                    Kind::Label => tr("Each island is one label. Islands are moved apart so that none covers another."),
                    Kind::Cluster => tr("Each island is one group of rows found alike. Islands are moved apart so that none covers another."),
                    _ => tr("Each island is one colour group. Islands are moved apart so that none covers another."),
                });
            }
            let by = match s.method.unwrap_or(Method::Pca) {
                Method::Pca => "PCA",
                Method::Umap => "UMAP",
                Method::Tsne => "t-SNE",
            };
            if !s.embedder.is_empty() {
                t.push(trf("Likeness is measured by: {}. Placed by {}.", &[&tr_dyn(s.embedder.split(": ").next().unwrap_or_default()), &by]));
            }
        }
        if !look.table && groups.iter().any(|g| !g.typical.is_empty()) {
            t.push(tr("The larger cards are the most typical rows of their group."));
        }
        if groups.iter().any(|g| !g.odd.is_empty()) {
            t.push(tr("A red corner marks a row that is unlike its group: point at it to see why."));
        }
        if !cols.numeric.is_empty() && s.modality == Some(Modality::Table) {
            t.push(trf("The bars on a card, from low to high: {}", &[&cols.numeric.iter().take(BARS.len()).map(|c| c.0.as_str()).collect::<Vec<_>>().join(", ")]));
        }
        if tiles {
            t.push(tr("The small tiles are the other rows."));
        }
    }
    Node::panel("how", [0.0; 3], 1.12, 0.56).label(if s.done { tr("How to read it") } else { tr("The map is still forming") }).info(t.join("\n"))
}

/// Where a shown row stands and how large it is; `tile` = a small mark, not a card.
struct Place {
    row: usize,
    p: [f32; 3],
    /// How far its foot is below it.
    stem: f32,
    size: f32,
    tile: bool,
}

/// Pushes cards apart until each can be read (wider than deep), keeping them on their island.
fn unstack(at: &mut [([f32; 2], f32)], bounds: impl Fn([f32; 2]) -> [f32; 2]) {
    let (w, d) = (CARD[0] * 2.25, CARD[0] * 1.75);
    for _ in 0..60 {
        for a in 0..at.len() {
            for b in a + 1..at.len() {
                let k = (at[a].1 + at[b].1) * 0.5;
                let (x, z) = ((at[b].0[0] - at[a].0[0]) / (w * k), (at[b].0[1] - at[a].0[1]) / (d * k));
                let l = (x * x + z * z).sqrt();
                if l >= 1.0 {
                    continue;
                }
                let turn = (a * 7 + b) as f32 * 2.399;
                let (ux, uz) = if l > 1e-3 { (x / l, z / l) } else { (turn.cos(), turn.sin()) };
                let push = (1.0 - l) * 0.35;
                at[a].0 = [at[a].0[0] - ux * push * w * k, at[a].0[1] - uz * push * d * k];
                at[b].0 = [at[b].0[0] + ux * push * w * k, at[b].0[1] + uz * push * d * k];
            }
        }
        at.iter_mut().for_each(|x| x.0 = bounds(x.0));
    }
}

pub fn scene(s: &Shared, look: &Look) -> Option<Scene> {
    let n = look.pos.len().min(look.colors.len()).min(s.rows.len()).min(s.labels.len());
    if n == 0 {
        return None;
    }
    let cols = columns(s);
    let (mut named, of, kind, recolour) = groups(s, look, n);
    let order = character(s, look, n, &mut named, &of);
    let sorted = look.sort.filter(|_| look.table).and_then(|c| by_column(s, look, n, c));
    let by_label = look.by == "label" && kind == Kind::Label && sorted.is_none();
    let visible: usize = named.iter().map(|g| g.rows.len()).sum();
    let mut out = Out { s, look, cols: &cols, named: &named, of: &of, recolour, nodes: Vec::new(), top: 0.0, back: 0.0, right: 0.0 };
    let mut edges = Vec::new();
    let tiles = visible > ALL_CARDS;
    if s.modality == Some(Modality::Graph) && !look.table {
        edges = out.network(n);
    } else if look.table {
        out.table(sorted.as_deref().unwrap_or(&named), tiles);
    } else {
        out.map(&order, tiles);
        edges = out.reasons(n);
    }
    let (top, back, right) = (out.top, out.back, out.right);
    let mut nodes = out.nodes;
    let kind_now = if sorted.is_some() { Kind::Column } else { kind };
    for (mut b, x) in [(about(s, look, n - look.taken_out.min(n), &cols, &named, kind), -0.6f32), (how(s, look, &cols, &named, kind_now, tiles), 0.6)] {
        // Over the islands, larger where these reach further; beside a table, which is as high as you.
        let k = if look.table { 1.0 } else { (right * 1.3).clamp(1.2, 2.0) };
        b.box_size = b.box_size.map(|h| [h[0] * k, h[1] * k, h[2]]);
        b.p = if look.table { [x.signum() * (right + 0.66) + if x > 0.0 { 0.3 } else { 0.0 }, (top - 0.3).max(0.3), 0.0] } else { [x * k, top + 0.08 + 0.28 * k, back - 0.05] };
        nodes.push(b);
    }
    // Where a card is dropped to take its row out; `bin1` when the signs are labels, so a card
    // dropped on one can take that label.
    nodes.push(Node::cube(if by_label { "bin1" } else { "bin0" }, "label", [right + 0.2, 0.12, 0.0], [0.05, 0.05, 0.05], RED).label(if look.taken_out == 0 { tr("Take out") } else { format!("{} · {}", tr("Take out"), look.taken_out) }));
    let timeline = (s.method_step.1 > 0).then_some((s.method_step.1, s.method_step.0));
    Some(Scene { source: look.path.to_string(), style: "points".into(), title: format!("Datasets 3-D — {}", look.color_by), family: "dataset".into(), nodes, edges, timeline })
}

struct Out<'a> {
    s: &'a Shared,
    look: &'a Look<'a>,
    cols: &'a Columns,
    named: &'a [Group],
    of: &'a [u32],
    recolour: bool,
    nodes: Vec<Node>,
    top: f32,
    back: f32,
    right: f32,
}

impl Out<'_> {
    fn picked(&self, i: usize) -> bool {
        Some(i) == self.look.focus || self.look.state.get(i).copied() == Some(PICKED)
    }

    /// The rows that stand as cards, and the ones that are tiles, in the order given.
    fn split(&self, g: &Group, order: &[usize], tiles: bool, count: usize) -> (Vec<usize>, Vec<usize>) {
        if !tiles {
            return (order.to_vec(), Vec::new());
        }
        let quota = (CARDS / count.max(1)).clamp(4, 12);
        let mut want: HashSet<usize> = order.iter().copied().filter(|i| self.picked(*i)).take(40 / count.max(1) + 1).collect();
        want.extend(g.typical.iter().chain(g.odd.iter().take(2).map(|o| &o.0)).copied().filter(|_| !self.look.table));
        for i in spread(order, quota) {
            if want.len() >= quota {
                break;
            }
            want.insert(i);
        }
        let mut cards: Vec<usize> = order.iter().copied().filter(|i| want.contains(i)).collect();
        // Rows judged by a sample may not be in `order`.
        let have: HashSet<usize> = cards.iter().copied().collect();
        cards.extend(want.iter().copied().filter(|i| !have.contains(i)));
        cards[have.len()..].sort_unstable();
        let all: usize = self.named.iter().map(|g| g.rows.len()).sum();
        let step = all.div_ceil(SCENE_POINTS).max(1);
        let rest = if self.look.table { order } else { &g.rows };
        let tiles = rest.iter().copied().step_by(step).filter(|i| !want.contains(i)).collect();
        (cards, tiles)
    }

    fn color(&self, i: usize) -> [u8; 3] {
        let g = &self.named[self.of[i] as usize];
        if self.recolour || (self.look.by == "label" && g.id != "rest") { g.color } else { rgb(self.look.colors[i]) }
    }

    fn put(&mut self, at: &Place) {
        let i = at.row;
        let row = &self.s.rows[i];
        let label = self.s.labels[i].as_deref();
        let g = &self.named[self.of[i] as usize];
        let color = self.color(i);
        let pick = Pick { unit: Some(i), ..Default::default() };
        if at.tile {
            let few = self.named.iter().map(|g| g.rows.len()).sum::<usize>() <= 1500;
            self.nodes.push(Node::cube(format!("r{i}"), "point", at.p, [at.size, at.size * 0.6, at.size], color).pick(pick).info(format!("{}\n{}", line(row, label, if few { 120 } else { 48 }), g.name)));
            return;
        }
        let k = at.size;
        let half = CARD.map(|v| v * k);
        let mut cells = Vec::new();
        if at.stem > 0.0 {
            let h = (at.stem - half[1]).max(0.002) / 2.0;
            cells.push(Cell { d: [0.0, -half[1] - h, 0.0], h: [0.0015, h, 0.0015], c: [110, 125, 145] });
        }
        let odd = g.odd.iter().find(|o| o.0 == i);
        if odd.is_some() {
            cells.push(Cell { d: [half[0] * 0.93, half[1] * 0.88, 0.002], h: [0.012 * k, 0.012 * k, half[2] + 0.002], c: RED });
        }
        // The numbers as bars on the lower half of the card, each between the lowest and the
        // highest of its column.
        let bars: Vec<f32> = match self.s.modality {
            Some(Modality::Table) => self.cols.numeric.iter().take(BARS.len()).map(|(c, lo, hi)| row.get(c).and_then(Json::as_f64).map_or(0.0, |v| ((v - lo) / (hi - lo)) as f32)).collect(),
            // The app's own reading of a sound: 32 bands from low to high.
            Some(Modality::Audio) if self.s.dim == 64 && self.s.emb.len() >= (i + 1) * 64 => {
                let e = &self.s.emb[i * 64..i * 64 + 32];
                let (lo, hi) = e.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
                e.chunks(4).map(|c| (c.iter().sum::<f32>() / c.len() as f32 - lo) / (hi - lo).max(1e-6)).collect()
            }
            _ => Vec::new(),
        };
        let sound = self.s.modality == Some(Modality::Audio);
        let w = half[0] * 1.7 / bars.len().max(1) as f32;
        for (b, v) in bars.iter().enumerate() {
            let h = half[1] * (0.03 + 0.42 * v.clamp(0.0, 1.0));
            let x = -half[0] * 0.85 + w * (b as f32 + 0.5);
            cells.push(Cell { d: [x, -half[1] * 0.88 + h, half[2] + 0.003 * k], h: [w * 0.36, h, 0.003 * k], c: BARS[if sound { 0 } else { b % BARS.len() }] });
        }
        let mut says: Vec<String> = vec![line(row, label, 240), g.name.clone()];
        if g.typical.contains(&i) {
            says.push(tr("Typical of its group: among the closest to its middle"));
        }
        says.extend(odd.map(|o| o.1.clone()));
        // Rows of numbers only say the numbers.
        let face = words(row, label, if bars.is_empty() { 60 } else { 26 }).unwrap_or_else(|| {
            let v: Vec<String> = self.cols.numeric.iter().take(4).filter_map(|c| row.get(&c.0).and_then(Json::as_f64)).map(number).collect();
            if v.is_empty() { cut(&stats::brief(row, 60), 60) } else { v.join(" · ") }
        });
        let mut nd = Node::cube(format!("r{i}"), "point", at.p, half, color).pick(pick).label(face).info(says.join("\n"));
        nd.cells = cells;
        // A picture: its small copy as rows × (3 × columns) values 0..1.
        if let Some((w, h, px)) = self.s.thumbs.get(i).and_then(Option::as_ref) {
            nd.values = px.iter().map(|v| (*v as f32 / 255.0 * 100.0).round() / 100.0).collect();
            nd.grid = Some([*h, *w * 3]);
        }
        self.nodes.push(nd);
    }

    fn sign(&mut self, g: &Group, at: [f32; 3], half: f32) {
        self.top = self.top.max(at[1] + 0.035);
        self.nodes.push(Node::cube(g.id.clone(), "label", at, [half, 0.032, 0.004], g.color).label(format!("{} · {}", g.name, g.rows.len())).info(format!("{}: {}", g.name, trf("{} rows", &[&g.rows.len()]))));
    }

    /// The floor a group stands on, and what is known of the group.
    fn island(&mut self, k: usize, at: [f32; 3], half: [f32; 3]) {
        let g = &self.named[k];
        let mut t = vec![trf("{} rows", &[&g.rows.len()])];
        if !g.typical.is_empty() {
            let v: Vec<String> = g.typical.iter().map(|i| format!("“{}”", line(&self.s.rows[*i], self.s.labels[*i].as_deref(), 60))).collect();
            t.push(trf("Typical rows: {}", &[&v.join(", ")]));
        }
        if !g.odd.is_empty() {
            t.push(trf("Rows unlike their group: {}", &[&g.odd.len()]));
        }
        self.right = self.right.max(at[0] + half[0]);
        self.back = self.back.min(at[2] - half[2]);
        self.nodes.push(Node::cube(format!("isl{k}"), "island", at, half, g.color).label(g.name.clone()).info(t.join("\n")));
    }

    fn map(&mut self, order: &[Vec<usize>], tiles: bool) {
        let named = self.named;
        let live: Vec<usize> = (0..named.len()).filter(|k| !named[*k].rows.is_empty() || named[*k].id != "rest").collect();
        let pos = self.look.pos;
        let median = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(f32::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let parts: Vec<(Vec<usize>, Vec<usize>)> = live.iter().map(|&k| self.split(&named[k], &order[k], tiles, live.len())).collect();
        let most = live.iter().map(|&k| named[k].rows.len()).max().unwrap_or(1).max(1) as f32;
        let time = self.look.time;
        // The middle of each group on the map, and how wide its island has to be.
        let mut isl: Vec<([f32; 2], f32)> = live
            .iter()
            .zip(&parts)
            .map(|(&k, (cards, _))| {
                let g = &named[k];
                let mid = [0, 1].map(|c| median(&mut g.rows.iter().map(|i| pos[*i][c]).collect()));
                let r = (0.10 + 0.108 * (cards.len() as f32).sqrt()) * if tiles { 1.0 + 0.35 * (g.rows.len() as f32 / most).sqrt() } else { 1.0 };
                ([mid[0] * 0.9, -mid[1] * 0.9], r.max(0.2))
            })
            .collect();
        let home: Vec<[f32; 2]> = live.iter().map(|&k| [0, 1].map(|c| median(&mut named[k].rows.iter().map(|i| pos[*i][c]).collect()))).collect();
        if time {
            isl.iter_mut().enumerate().for_each(|(j, x)| *x = ([0.0, j as f32 * -0.34], 0.15));
        } else {
            // Drawn together, then pushed apart: neighbours on the map stay neighbours.
            for step in 0..400 {
                if step < 300 {
                    isl.iter_mut().for_each(|x| x.0 = x.0.map(|v| v * 0.985));
                }
                for a in 0..isl.len() {
                    for b in a + 1..isl.len() {
                        let d = [isl[b].0[0] - isl[a].0[0], isl[b].0[1] - isl[a].0[1]];
                        let (l, want) = ((d[0] * d[0] + d[1] * d[1]).sqrt(), isl[a].1 + isl[b].1 + 0.07);
                        if l < want {
                            let turn = (a * 5 + b) as f32 * 2.399;
                            let u = if l > 1e-3 { [d[0] / l, d[1] / l] } else { [turn.cos(), turn.sin()] };
                            let m = (want - l) * 0.5;
                            isl[a].0 = [isl[a].0[0] - u[0] * m, isl[a].0[1] - u[1] * m];
                            isl[b].0 = [isl[b].0[0] + u[0] * m, isl[b].0[1] + u[1] * m];
                        }
                    }
                }
            }
        }
        let (lo, hi) = isl.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| (a.min(x.0[1] - x.1), b.max(x.0[1] + x.1)));
        let mid = (lo + hi) / 2.0;
        for (j, &k) in live.iter().enumerate() {
            let g = &named[k];
            let ([cx, cz], r) = isl[j];
            let half = if time { [1.42, 0.01, r] } else { [r, 0.01, r] };
            // The islands further back stand higher, so that all can be read from the front.
            let floor = (hi - cz - r) * 0.42 + 0.012;
            self.island(k, [cx, floor - 0.01, cz - mid], half);
            // How far the group reaches on the map; nine in ten of its rows stand inside.
            let off = |i: usize| [pos[i][0] - home[j][0], -(pos[i][1] - home[j][1])];
            let mut reach: Vec<f32> = g.rows.iter().map(|i| off(*i).iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
            reach.sort_by(f32::total_cmp);
            let reach = reach.get(reach.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-4);
            let depth = g.rows.iter().map(|i| pos[*i][2]).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
            let edge = |p: [f32; 2], m: f32| {
                if time {
                    return [p[0], p[1].clamp(-m, m)];
                }
                let l = (p[0] * p[0] + p[1] * p[1]).sqrt();
                if l > m { p.map(|v| v / l * m) } else { p }
            };
            let spot = |i: usize, m: f32| if time { [pos[i][0] * 1.1, edge([0.0, off(i)[1] / reach * r * 0.8], m)[1]] } else { edge(off(i).map(|v| v / reach * r * 0.8), m) };
            let (cards, rest) = &parts[j];
            let mut at: Vec<([f32; 2], f32)> = cards.iter().map(|i| (spot(*i, r * 0.92), if g.typical.contains(i) || Some(*i) == self.look.focus { 1.3 } else { 1.0 })).collect();
            unstack(&mut at, |p| edge(p, r * 0.92));
            let mut high = 0f32;
            for (&row, &([x, z], size)) in cards.iter().zip(&at) {
                // Rows further back stand higher, as in a theatre.
                let stem = 0.085 * size + (r - z) * RISE;
                high = high.max(stem + CARD[1] * size);
                self.put(&Place { row, p: [cx + x, floor + stem, cz - mid + z], stem, size, tile: false });
            }
            for &row in rest {
                let [x, z] = spot(row, r * 0.97);
                let up = 0.006 + 0.03 * (pos[row][2] - depth.0) / (depth.1 - depth.0).max(1e-6);
                self.put(&Place { row, p: [cx + x, floor + up, cz - mid + z], stem: 0.0, size: 0.0055, tile: true });
            }
            let wide = (0.05 + 0.0135 * (g.name.chars().count() + 5) as f32).clamp(0.12, r.max(0.2));
            self.sign(g, [cx, floor + high.max(0.12) + 0.055, cz - mid - r * 0.95], wide);
        }
    }

    /// From a marked row to the row it is most like, in the other group.
    fn reasons(&self, n: usize) -> Vec<Edge> {
        let nk = self.s.near_k;
        if nk == 0 || self.s.near.len() != n * nk {
            return Vec::new();
        }
        let there: HashSet<&str> = self.nodes.iter().map(|n| n.id.as_str()).collect();
        let each = (12 / self.named.len().max(1)).max(1);
        self.named
            .iter()
            .enumerate()
            .flat_map(|(k, g)| g.odd.iter().take(each).map(move |o| (k as u32, o.0)))
            .filter_map(|(k, i)| {
                let j = self.s.near[i * nk..(i + 1) * nk].iter().find(|j| self.of[**j as usize] != k)?;
                let (a, b) = (format!("r{i}"), format!("r{j}"));
                (there.contains(a.as_str()) && there.contains(b.as_str())).then(|| Edge::new(format!("why{i}"), a, b, 0.3, RED))
            })
            .take(12)
            .collect()
    }

    /// Columns of cards, to be read from top to bottom and from left to right.
    fn table(&mut self, groups: &[Group], tiles: bool) {
        const DEEP: usize = 12;
        let step = [CARD[0] * 2.0 + 0.016, CARD[1] * 2.0 + 0.014];
        let live: Vec<&Group> = groups.iter().filter(|g| !g.rows.is_empty() || g.id.starts_with("lg")).collect();
        let parts: Vec<(Vec<usize>, Vec<usize>)> = live.iter().map(|g| self.split(g, &g.rows, tiles, live.len())).collect();
        let subs: Vec<usize> = parts.iter().map(|p| p.0.len().div_ceil(DEEP).max(1)).collect();
        let gap = 0.05;
        let width = subs.iter().sum::<usize>() as f32 * step[0] + gap * (live.len() - 1) as f32;
        let deep = parts.iter().map(|p| p.0.len().min(DEEP)).max().unwrap_or(1).max(1) as f32;
        // Tiles under the cards, as many a line as the column is wide.
        let size = 0.0055;
        let across = |sub: usize| ((sub as f32 * step[0] - 0.01) / (size * 2.6)) as usize;
        let under = parts.iter().zip(&subs).map(|(p, s)| p.1.len().div_ceil(across(*s))).max().unwrap_or(0) as f32 * size * 2.6;
        let top = 0.06 + under + deep * step[1];
        let mut x = -width / 2.0;
        for ((g, (cards, rest)), sub) in live.into_iter().zip(&parts).zip(&subs) {
            let w = *sub as f32 * step[0];
            for (j, &row) in cards.iter().enumerate() {
                let p = [x + ((j / DEEP) as f32 + 0.5) * step[0], top - ((j % DEEP) as f32 + 0.5) * step[1], 0.0];
                self.put(&Place { row, p, stem: 0.0, size: 1.0, tile: false });
            }
            let (from, line) = (top - cards.len().min(DEEP) as f32 * step[1] - 0.012, across(*sub));
            for (j, &row) in rest.iter().enumerate() {
                let p = [x + 0.012 + (j % line) as f32 * size * 2.6, from - (j / line) as f32 * size * 2.6, 0.0];
                self.put(&Place { row, p, stem: 0.0, size, tile: true });
            }
            self.sign(g, [x + w / 2.0, top + 0.05, 0.0], w / 2.0 - 0.008);
            x += w + gap;
        }
        self.right = width / 2.0;
        self.back = 0.0;
    }

    /// A network where its force layout put it: balls and links over one floor.
    fn network(&mut self, n: usize) -> Vec<Edge> {
        let degree = |i: usize| self.s.lengths.get(i).copied().unwrap_or(0.0);
        let most = (0..n).map(degree).fold(1.0f32, f32::max);
        let mut rank: Vec<usize> = (0..n).filter(|i| self.look.state.get(*i).copied() != Some(HIDDEN)).collect();
        rank.sort_by(|a, b| self.picked(*b).cmp(&self.picked(*a)).then(degree(*b).total_cmp(&degree(*a))).then(a.cmp(b)));
        rank.truncate(SCENE_POINTS);
        let at = |i: usize| [self.look.pos[i][0] * 0.75, 0.95 + self.look.pos[i][1] * 0.75, self.look.pos[i][2] * 0.75];
        let small = if n > 2000 { 0.007 } else if n > 200 { 0.012 } else { 0.018 };
        let mut nodes = Vec::with_capacity(rank.len());
        let mut high = 0f32;
        for (k, &i) in rank.iter().enumerate() {
            let (p, g) = (at(i), self.of[i] as usize);
            high = high.max(p[1]);
            let links = degree(i);
            let mut nd = Node::sphere(format!("r{i}"), "point", p, small * (1.0 + 1.6 * (links / most).sqrt()), self.color(i)).pick(Pick { unit: Some(i), ..Default::default() }).info(format!("{}\n{}", line(&self.s.rows[i], None, 120), self.named[g].name));
            if k < 40 || self.picked(i) {
                nd = nd.label(self.s.rows[i].get("node").map(|v| stats::brief(v, 34)).unwrap_or_default());
            }
            nodes.push(nd);
        }
        self.nodes = nodes;
        let named = self.named;
        self.nodes.push(Node::cube("isl0", "island", [0.0, 0.0, 0.0], [0.95, 0.01, 0.95], PLAIN).label(trf("{} rows", &[&n])));
        // Its groups run through each other: their signs stand in rows above, as a key.
        let wide = |g: &Group| (0.05 + 0.0135 * (g.name.chars().count() + 5) as f32).clamp(0.12, 0.35);
        for (k, line) in named.chunks(4).enumerate() {
            let mut x = -line.iter().map(|g| wide(g) * 2.0 + 0.04).sum::<f32>() / 2.0;
            for g in line {
                x += wide(g) + 0.02;
                self.sign(g, [x, high + 0.12 + 0.09 * (named.len().div_ceil(4) - 1 - k) as f32, 0.0], wide(g));
                x += wide(g) + 0.02;
            }
        }
        self.top = self.top.max(1.8);
        self.back = -0.95;
        self.right = 0.95;
        let shown: HashSet<usize> = rank.into_iter().collect();
        let step = self.s.edges.len().div_ceil(SCENE_EDGES).max(1);
        self.s
            .edges
            .iter()
            .enumerate()
            .step_by(step)
            .filter(|(_, (a, b))| shown.contains(&(*a as usize)) && shown.contains(&(*b as usize)))
            .map(|(k, (a, b))| Edge::new(format!("e{k}"), format!("r{a}"), format!("r{b}"), 0.35, [150, 160, 175]))
            .collect()
    }
}

/// The app's own words for its example sets, by the file the `sample` action writes.
pub(super) const SAMPLE_WORDS: [(&str, &str, &str); 4] = [
    ("sentences", mark("Sentences"), mark("Short English sentences about animals, food, music and space, to see whether the ones about the same thing end up together.")),
    ("colours", mark("Colours"), mark("Named colours, each with its red, green and blue from 0 to 255.")),
    ("cities", mark("Cities"), mark("Large cities and where they are on the globe, as three numbers.")),
    ("messages", mark("Messages"), mark("Short messages from customers, sorted by what they ask for.")),
];

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    /// `n` rows of three labels in three places, with row 0 standing among another label's rows.
    fn set(n: usize) -> (Shared, Vec<Color>) {
        let names = ["ant", "bee", "cow"];
        let mut s = Shared { modality: Some(Modality::Table), total: n, done: true, dim: 3, embedder: "standardised columns".into(), method: Some(Method::Pca), near_k: 5, ..Default::default() };
        for i in 0..n {
            let g = i % 3;
            let place = if i == 0 { 1 } else { g };
            let wave = |k: usize| ((i * (7 + k)) as f32).sin() * 0.1;
            let p = [[-0.7, 0.0], [0.7, 0.0], [0.0, 0.8]][place];
            let p = [p[0] + wave(1), p[1] + wave(2), wave(3)];
            s.rows.push(obj! { "size" => i as i64, "weight" => (i * 2) as f64 + 0.5, "kind" => names[g] });
            s.labels.push(Some(names[g].into()));
            s.lengths.push(3.0);
            s.pos.push(p);
            s.emb.extend(p);
            s.cluster.push(place as i32);
            s.lof.push(1.0);
            // The next rows of the same place.
            s.near.extend((1..=5).map(|k| ((place + 3 * ((i / 3 + k) % (n / 3).max(1))).min(n - 1)) as u32));
        }
        (s, vec![Color { r: 0.5, g: 0.5, b: 0.5, a: 1.0 }; n])
    }

    fn shown(s: &Shared, colors: &[Color], table: bool, sort: Option<&str>, by: &str) -> Scene {
        let names = ["ant", "bee", "cow"];
        let state = vec![super::super::data3d_draw::SHOWN; s.rows.len()];
        let legend: Vec<_> = if by == "label" { names.iter().map(|n| (n.to_string(), colors[0], s.rows.len() / 3)).collect() } else { Vec::new() };
        let cat: Vec<i32> = (0..s.rows.len()).map(|i| if by == "label" { (i % 3) as i32 } else { -1 }).collect();
        scene(s, &Look { pos: &s.pos, colors, state: &state, cat: &cat, legend: &legend, focus: None, path: "/x/animals.csv", by, color_by: "Label".into(), taken_out: 0, table, sort, time: false, known: None, palette: colors }).unwrap()
    }

    fn node<'a>(s: &'a Scene, id: &str) -> &'a Node {
        s.nodes.iter().find(|n| n.id == id).unwrap_or_else(|| panic!("no {id}"))
    }

    #[test]
    fn the_header_says_what_the_set_is() {
        let (s, c) = set(60);
        let sc = shown(&s, &c, false, None, "label");
        let (a, h) = (node(&sc, "about"), node(&sc, "how"));
        assert_eq!((a.kind, a.label.as_str()), ("panel", "animals.csv"));
        for w in ["60 rows", "2 numbers with a label", "size, weight, kind", "ant 20", "bee 20", "cow 20"] {
            assert!(a.info.contains(w), "{w}: {}", a.info);
        }
        assert!(h.info.contains("one row") && h.info.contains("Label") && h.info.contains("PCA") && h.info.contains("standardised columns"), "{}", h.info);
    }

    #[test]
    fn islands_have_names_typical_rows_and_marked_ones() {
        let (s, c) = set(60);
        let sc = shown(&s, &c, false, None, "label");
        let isl: Vec<&Node> = sc.nodes.iter().filter(|n| n.kind == "island").collect();
        assert_eq!(isl.len(), 3);
        for a in 0..3 {
            for b in a + 1..3 {
                let d = (isl[a].p[0] - isl[b].p[0]).hypot(isl[a].p[2] - isl[b].p[2]);
                assert!(d > isl[a].size + isl[b].size - 0.01, "islands cover each other: {d}");
            }
        }
        assert_eq!(node(&sc, "lg0").label, "ant · 20");
        assert!(isl[0].info.contains("Typical rows") && isl[0].info.contains("Rows unlike their group: 1"), "{}", isl[0].info);
        // Row 0 is an ant among bees: marked, with the reason, and never typical.
        assert!(node(&sc, "r0").info.contains("“bee”") && node(&sc, "r0").cells.iter().any(|x| x.c == RED));
        let typical: Vec<&Node> = sc.nodes.iter().filter(|n| n.kind == "point" && n.info.contains("Typical")).collect();
        assert_eq!(typical.len(), 9);
        assert!(typical.iter().all(|n| n.size > CARD[0] * 1.2));
        // Each row stands on its own island and picks itself; its numbers are bars.
        for i in 0..60 {
            let (n, k) = (node(&sc, &format!("r{i}")), isl[i % 3]);
            assert_eq!(n.pick.unit, Some(i));
            assert!((n.p[0] - k.p[0]).hypot(n.p[2] - k.p[2]) <= k.size + 1e-3);
            assert!(n.cells.iter().filter(|x| BARS.contains(&x.c)).count() == 2);
        }
        assert!(sc.nodes.iter().any(|n| n.id == "bin1"));
    }

    #[test]
    fn the_table_is_read_in_order() {
        let (s, c) = set(60);
        let sc = shown(&s, &c, true, None, "label");
        assert!(!sc.nodes.iter().any(|n| n.kind == "island"));
        let key = |i: usize| node(&sc, &format!("r{i}")).p;
        assert!(key(0)[1] > key(3)[1] && key(0)[0] < key(1)[0] && key(1)[0] < key(2)[0]);
        let by = shown(&s, &c, true, Some("size"), "label");
        assert_eq!(node(&by, "col0").label, "0 – 7 · 8");
        let at = |i: usize| node(&by, &format!("r{i}")).p;
        assert!((0..59).all(|i| at(i + 1)[0] > at(i)[0] + 1e-4 || at(i + 1)[1] < at(i)[1]));
        assert!(by.nodes.iter().any(|n| n.id == "bin0") && node(&by, "how").info.contains("“size”"));
        assert!(has_column(&s.rows, "size") && !has_column(&s.rows, "none"));
    }

    #[test]
    fn fifty_thousand_rows_stay_within_the_budget() {
        let (s, c) = set(50_000);
        for (table, by) in [(false, "label"), (true, "label"), (false, "length")] {
            let sc = shown(&s, &c, table, None, by);
            assert!(sc.nodes.len() <= 6_000, "{}", sc.nodes.len());
            let cards = sc.nodes.iter().filter(|n| n.kind == "point" && !n.label.is_empty()).count();
            assert!((12..=ALL_CARDS).contains(&cards), "{cards}");
            assert!(node(&sc, "about").info.contains("50000 rows"));
            assert_eq!(sc.nodes.iter().map(|n| n.id.as_str()).collect::<HashSet<_>>().len(), sc.nodes.len());
            assert!(sc.nodes.iter().all(|n| n.p.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn a_set_without_labels_is_shown_by_likeness() {
        let (mut s, c) = set(60);
        s.labels.iter_mut().for_each(|l| *l = None);
        let sc = shown(&s, &c, false, None, "none");
        assert!(node(&sc, "lg0").label.starts_with("Group ") && node(&sc, "about").info.contains("found by likeness"));
        assert!(sc.nodes.iter().any(|n| n.id == "bin0"));
    }
}
