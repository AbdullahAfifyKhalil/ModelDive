//! Datasets 3-D as the shared scene (`xr::scene`, the headset protocol): the cloud as `point`
//! spheres (family `dataset`, style `points`), at most `SCENE_POINTS` of them — the open row,
//! the selection, then an even sample — scaled to a 1.2 m ball 1.2 m above the floor; each picks
//! its row (`pick.unit` = row). Graph datasets add their edges (sampled), and a `panel` carries
//! the counts, and `lg<k>` swatches carry the colour legend (category · rows) in place. While the map forms the scene's timeline is the
//! method's step, so the headset sees it settle. The headset reads it through `View::scene`.

use modeldive_ui::canvas::Color;

use super::data3d_draw::{HIDDEN, PICKED};
use super::data3d_embed::Worker;
use crate::xr::scene::{Edge, Node, Pick, Scene};

/// Points sent to the headset (the protocol carries every node; a headset draws ~10k spheres
/// comfortably).
pub const SCENE_POINTS: usize = 6_000;
const SCENE_EDGES: usize = 3_000;

fn rgb(c: Color) -> [u8; 3] {
    [(c.r * 255.0) as u8, (c.g * 255.0) as u8, (c.b * 255.0) as u8]
}

pub fn scene(w: &Worker, pos: &[[f32; 3]], colors: &[Color], state: &[u8], focus: Option<usize>, path: &str, color_by: String, legend: &[(String, Color, usize)]) -> Option<Scene> {
    let s = w.shared.lock().ok()?;
    let n = pos.len().min(colors.len());
    if n == 0 {
        return None;
    }
    let stride = n.div_ceil(SCENE_POINTS).max(1);
    let mut keep: Vec<usize> = Vec::with_capacity(SCENE_POINTS + 64);
    if let Some(f) = focus.filter(|f| *f < n) {
        keep.push(f);
    }
    keep.extend((0..n).filter(|i| state.get(*i).copied() == Some(PICKED)).take(SCENE_POINTS / 4));
    keep.extend((0..n).step_by(stride));
    keep.sort_unstable();
    keep.dedup();
    keep.retain(|i| state.get(*i).copied() != Some(HIDDEN));
    keep.truncate(SCENE_POINTS + 64);
    let size = if n > 20_000 { 0.006 } else if n > 2_000 { 0.009 } else { 0.014 };
    let mut nodes: Vec<Node> = Vec::with_capacity(keep.len() + 1);
    for &i in &keep {
        let p = pos[i];
        let at = [p[0] * 0.6, 1.2 + p[1] * 0.6, p[2] * 0.6];
        let mut nd = Node::sphere(format!("r{i}"), "point", at, if Some(i) == focus { size * 2.5 } else { size }, rgb(colors[i])).pick(Pick { unit: Some(i), ..Default::default() });
        if Some(i) == focus || state.get(i).copied() == Some(PICKED) && keep.len() < 400 {
            let label = s.labels.get(i).cloned().flatten().unwrap_or_else(|| format!("row {i}"));
            nd = nd.label(label);
        }
        if Some(i) == focus {
            let row = s.rows.get(i).map(|r| modeldive_core::datasets::stats::brief(r, 600)).unwrap_or_default();
            nd = nd.info(row);
        }
        nodes.push(nd);
    }
    let counts = [s.total as f32, n as f32, s.clusters as f32, s.dup_groups as f32];
    nodes.push(
        Node::panel("legend", [0.0, 2.05, -0.2], 0.6, 0.22)
            .label(format!("{} · {} rows · {color_by}", std::path::Path::new(path).file_name().and_then(|f| f.to_str()).unwrap_or(path), n))
            .bars(&counts)
            .info(format!("{} · {} dims · {} clusters · {} near-duplicate groups", s.embedder, s.dim, s.clusters, s.dup_groups)),
    );
    // The colour legend in place (and for the page's legend box): one swatch per category, the
    // largest first, in a column beside the cloud (`lg0`, `lg1`, …).
    for (k, (name, c, count)) in legend.iter().take(12).enumerate() {
        nodes.push(Node::sphere(format!("lg{k}"), "label", [0.85, 1.75 - k as f32 * 0.07, -0.2], 0.022, rgb(*c)).label(format!("{name} · {count}")).info(format!("{color_by}: {name} — {count} rows")));
    }
    let shown: std::collections::HashSet<usize> = keep.iter().copied().collect();
    let estride = s.edges.len().div_ceil(SCENE_EDGES).max(1);
    let edges: Vec<Edge> = s
        .edges
        .iter()
        .step_by(estride)
        .filter(|(a, b)| shown.contains(&(*a as usize)) && shown.contains(&(*b as usize)))
        .enumerate()
        .map(|(k, (a, b))| Edge::new(format!("e{k}"), format!("r{a}"), format!("r{b}"), 0.15, [150, 160, 175]))
        .collect();
    let timeline = (s.method_step.1 > 0).then_some((s.method_step.1, s.method_step.0));
    Some(Scene { source: path.to_string(), style: "points".into(), title: format!("Datasets 3-D — {color_by}"), family: "dataset".into(), nodes, edges, timeline })
}
