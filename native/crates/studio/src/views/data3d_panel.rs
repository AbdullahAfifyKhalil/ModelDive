//! Datasets 3-D: the page around the cloud. A sentence that says whether alike rows share a label,
//! the panel with the choices, the legend and the open row.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{preview, Data3d, COLOR_BY, COLOR_NAMES, SAMPLE_KEYS};
use crate::components::{act, practice, small_pill};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::views::data3d_draw as stage;
use crate::views::data3d_embed::{Clusterer, Method};
use crate::views::View;
use crate::{util, Ctx};

const SAMPLE_NAMES: [&str; 4] = [mark("Sentences by topic"), mark("Colours"), mark("Cities on the globe"), mark("Customer messages")];

/// Of the rows with a label, the share whose nearest row (by its numbers, not by the map) has the
/// same one, and the share that chance would give. None when no two labels are there to compare.
pub fn agreement(emb: &[f32], dim: usize, labels: &[Option<String>], most: usize) -> Option<(f64, f64)> {
    let n = labels.len().min(emb.len() / dim.max(1));
    let every = n.div_ceil(most.max(1)).max(1);
    let rows: Vec<(&[f32], &str)> = (0..n).step_by(every).filter_map(|i| Some((&emb[i * dim..(i + 1) * dim], labels[i].as_deref()?))).collect();
    let mut count = std::collections::HashMap::<&str, usize>::new();
    rows.iter().for_each(|r| *count.entry(r.1).or_insert(0) += 1);
    if dim == 0 || count.len() < 2 || rows.len() < 4 || count.len() * 2 > rows.len() {
        return None;
    }
    let mut same = 0usize;
    for (i, a) in rows.iter().enumerate() {
        let near = rows.iter().enumerate().filter(|(j, _)| *j != i).map(|(j, b)| (a.0.iter().zip(b.0).map(|(x, y)| (x - y) * (x - y)).sum::<f32>(), j)).min_by(|x, y| x.0.total_cmp(&y.0))?;
        same += usize::from(rows[near.1].1 == a.1);
    }
    let m = rows.len() as f64;
    let chance = count.values().map(|&c| c as f64 / m * (c as f64 - 1.0) / (m - 1.0)).sum();
    Some((same as f64 / m, chance))
}

impl Data3d {
    /// The page's sentence: what is on the map and whether it separates the labels.
    pub(super) fn sentence(&self) -> String {
        let Some(w) = &self.worker else { return String::new() };
        let Ok(s) = w.shared.lock() else { return String::new() };
        let mut out = trf("{} rows, each a point. Rows that are alike sit together.", &[&util::thousands(s.pos.len().min(s.rows.len()) as u64)]);
        if let Some((k, chance)) = self.agree.as_ref().and_then(|a| a.1) {
            out.push(' ');
            out.push_str(&trf("{} of 100 rows have the same label as the row most like them; by chance it would be {}.", &[&format!("{:.0}", k * 100.0), &format!("{:.0}", chance * 100.0)]));
            out.push(' ');
            out.push_str(&if k < chance + 0.1 { tr("So these columns say little about the label.") } else if k < 0.8 { tr("So these columns say something about the label, not all of it.") } else { tr("So a model can learn this label from these columns.") });
        }
        out
    }

    /// Work the sentence's numbers out once for each finished map.
    pub(super) fn judge(&mut self) {
        let Some(w) = &self.worker else { return };
        let Ok(s) = w.shared.lock() else { return };
        let key = (self.path.clone(), s.rows.len(), self.undo.len());
        if s.done && self.agree.as_ref().is_none_or(|a| a.0 != key) {
            self.agree = Some((key, agreement(&s.emb, s.dim, &s.labels, 1500)));
        }
    }

    pub(super) fn draw_page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let mut r = crate::views::header(ui, r, &tr("Datasets 3-D"), &tr("Every row as a point, and rows that are alike sit together. Turn it, click a point to read its row."));
        self.derive(&t);
        self.judge();
        let error = self.worker.as_ref().and_then(|w| w.shared.lock().ok().and_then(|s| s.error.clone())).or(self.notice.clone());
        if let Some(e) = &error {
            let h = crate::views::depth_parts::warn(ui, r, e);
            r = r.pad(0.0, h, 0.0, 0.0);
        } else {
            let s = self.sentence();
            if !s.is_empty() {
                let h = ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), r.y, 18.0), &s, 13.0, Font::Medium, t.ink) + 10.0;
                r = r.pad(0.0, h, 0.0, 0.0);
            }
        }
        let least = if r.w >= 620.0 { 300.0 } else { 560.0 };
        crate::views::depth_parts::tall(ui, id("d3-whole"), r, least, |ui, r| self.draw_parts(ui, ctx, r));
    }

    fn draw_parts(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let beside = r.w >= 620.0;
        let pw = if beside { (r.w * 0.34).clamp(250.0, 310.0) } else { r.w };
        let (view, panel) = if beside {
            (ui.at(r, 0.0, r.w - pw - 12.0, r.y, r.h), ui.at(r, r.w - pw, pw, r.y, r.h))
        } else {
            let h = (r.h * 0.52).max(180.0);
            (Rect::new(r.x, r.y, r.w, h), Rect::new(r.x, r.y + h + 10.0, r.w, (r.h - h - 10.0).max(90.0)))
        };
        self.draw_view(ui, view);
        ui.card(panel);
        ui.scroll(id("d3-panel"), panel.inset(12.0), |ui, a| {
            let inner = ui.at(a, 0.0, a.w - 12.0, a.y, a.h);
            self.draw_panel(ui, ctx, inner)
        });
    }

    fn draw_view(&mut self, ui: &mut Ui, view: Rect) {
        let t = ui.theme.clone();
        let Some(w) = &self.worker else {
            ui.card(view);
            ui.label_center(view, &tr("Choose a table, or one of the practice sets."), 13.0, Font::Regular, t.muted);
            return;
        };
        let shared = w.shared.clone();
        let (phase, fraction, done, edges) = shared.lock().map(|s| (s.phase.clone(), s.fraction, s.done || s.error.is_some(), s.edges.clone())).unwrap_or_default();
        let pos = std::mem::take(&mut self.derived.pos);
        let hit = stage::draw(ui, id("d3-stage"), view, &mut self.cam, &mut self.stage, self.derived.version, &pos, &self.derived.colors, &self.derived.state, &edges, self.lasso, self.focus);
        self.derived.pos = pos;
        self.a11y_scene(ui, view, &shared);
        self.frames.push(self.stage.frame_ms.max(0.01));
        if self.frames.len() > 60 {
            self.frames.remove(0);
        }
        if !done {
            ui.state.animating = true;
            let bar = ui.at(view, 12.0, (view.w - 24.0).min(420.0), view.y + 12.0, 40.0);
            ui.canvas.fill_round_rect(bar, 8.0, t.surface.with_alpha(0.92));
            ui.label(bar.pad(10.0, 4.0, 10.0, 20.0), &tr_dyn(&phase), 12.0, Font::Regular, t.ink);
            ui.progress(Rect::new(bar.x + 10.0, bar.y + 27.0, bar.w - 20.0, 5.0), fraction);
        }
        if let Some(rows) = hit.lassoed {
            if !ui.input.command {
                self.selected.iter_mut().for_each(|v| *v = false);
            }
            for i in rows {
                if let Some(v) = self.selected.get_mut(i) {
                    *v = true;
                }
            }
        }
        if let Some(c) = hit.clicked {
            self.focus = Some(c);
        }
        let locked = shared.lock();
        if let (Some(h), Ok(s)) = (hit.hovered, &locked) {
            let mut tip = s.rows.get(h).map(|row| preview(row, 90)).unwrap_or_default();
            if let Some(Some(l)) = s.labels.get(h) {
                tip.push_str(&format!("\n{}", trf("Label: {}", &[l])));
            }
            if let Some(Some((p, c))) = s.pred.get(h) {
                tip.push_str(&format!("\n{}", trf("The model says {} ({}%)", &[p, &format!("{:.0}", c * 100.0)])));
            }
            tip.push_str(&format!("\n{}", trf("Row {}. Click to read it.", &[&(h + 1)])));
            let (x, y) = self.stage.screen[h];
            ui.tip(tip, Rect::new(x - 7.0, y - 7.0, 14.0, 14.0));
        }
    }

    /// Everything beside the cloud. Returns the height.
    fn draw_panel(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let w = a.w;
        let head = |ui: &mut Ui, y: &mut f32, s: &str| {
            let at = ui.at(a, 0.0, w, *y, 18.0);
            ui.label(at, s, 12.5, Font::Bold, ui.theme.ink);
            *y += 24.0;
        };
        // The colours come first: they say what the picture shows.
        head(ui, &mut y, &tr("Colour the points by"));
        let has = self.colours_there();
        let list: Vec<usize> = (0..COLOR_BY.len()).filter(|&k| has[k] || k == self.color).collect();
        let names: Vec<String> = list.iter().map(|&k| tr_dyn(COLOR_NAMES[k])).collect();
        let at = list.iter().position(|&k| k == self.color).unwrap_or(0);
        if let Some(k) = act::dropdown(ui, "color", id("d3-color"), ui.at(a, 0.0, w, y, 30.0), &names, at) {
            self.color = list[k];
        }
        y += 38.0;
        y += self.draw_legend(ui, Rect::new(a.x, y, w, 20.0));
        if let Some(f) = self.focus {
            y += self.draw_row(ui, Rect::new(a.x, y, w, 20.0), f);
        }

        ui.divider_h(a.x, a.right(), y);
        y += 12.0;
        head(ui, &mut y, &tr("The rows"));
        let choose = tr("Choose…");
        let cw = crate::views::button_width(ui, &choose, 70.0);
        if act::text_field(ui, "open", id("d3-path"), ui.at(a, 0.0, w - cw - 6.0, y, 30.0), &mut self.path, &tr("A table, or a folder of pictures or sounds")) {
            self.own = true;
            self.start(ctx, false);
        }
        if act::button(ui, "open", ui.at(a, w - cw, cw, y, 30.0), &choose, ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(true);
        }
        y += 38.0;
        let (chosen, h) = practice::row(ui, Rect::new(a.x, y, w, 28.0), &["table"]);
        match chosen {
            Some(Ok(p)) => {
                self.path = p;
                self.column = None;
                self.color = 0;
                self.own = false;
                self.start(ctx, false);
            }
            Some(Err(e)) => self.notice = Some(e),
            None => {}
        }
        y += h;
        let (mut x, mut pick) = (0.0, None);
        for (k, n) in SAMPLE_NAMES.iter().enumerate() {
            let label = tr(n);
            let pw = crate::components::pill_width(ui, &label).min(w);
            if x > 0.0 && x + pw > w {
                (x, y) = (0.0, y + 28.0);
            }
            modeldive_ui::audit::bind("sample");
            let on = self.path.ends_with(&format!("{}.jsonl", SAMPLE_KEYS[k]));
            if small_pill(ui, ui.at(a, x, pw, y, 24.0), &label, on, None) {
                pick = Some(k);
            }
            x += pw + 6.0;
        }
        if let Some(k) = pick {
            self.act(ctx, "sample", &obj! {"name" => SAMPLE_KEYS[k]});
        }
        y += 36.0;

        ui.divider_h(a.x, a.right(), y);
        y += 12.0;
        head(ui, &mut y, &tr("The map"));
        let methods = [Method::Umap, Method::Tsne, Method::Pca];
        let words = ["UMAP", "t-SNE", "PCA"];
        if let Some(k) = act::tabs(ui, "method", ui.at(a, 0.0, w, y, 28.0), &words, methods.iter().position(|m| *m == self.method).unwrap_or(0)) {
            self.method = methods[k];
            self.start(ctx, true);
        }
        y += 34.0;
        let about = match self.method {
            Method::Umap => tr("Keeps neighbours together and shows groups. The distance between groups means little."),
            Method::Tsne => tr("Shows small groups clearly. The size of a group and the distance between groups mean nothing."),
            Method::Pca => tr("The three straight directions in which the rows differ most. Distances can be trusted."),
        };
        y += ui.paragraph(ui.at(a, 0.0, w, y, 18.0), &about, 11.5, Font::Regular, t.muted) + 6.0;
        if let Some(s) = self.map_words() {
            y += ui.paragraph(ui.at(a, 0.0, w, y, 18.0), &s, 11.5, Font::Regular, t.ink2) + 8.0;
        }
        ui.label(ui.at(a, 0.0, w, y, 18.0), &tr("Find groups with"), 12.0, Font::Medium, t.ink2);
        y += 22.0;
        if let Some(k) = act::tabs(ui, "cluster", ui.at(a, 0.0, w, y, 28.0), &["k-means", "HDBSCAN"], usize::from(self.clusterer == Clusterer::Hdbscan)) {
            self.clusterer = if k == 1 { Clusterer::Hdbscan } else { Clusterer::KMeans };
            self.start(ctx, true);
        }
        y += 38.0;
        ui.label(ui.at(a, 0.0, w, y, 18.0), &tr("Model that reads the rows"), 12.0, Font::Medium, t.ink2);
        y += 22.0;
        let map = tr("Map");
        let mw = crate::views::button_width(ui, &map, 60.0);
        let go = act::text_field(ui, "open", id("d3-model"), ui.at(a, 0.0, w - mw - 6.0, y, 30.0), &mut self.model, &tr("Empty: the open model, if it can"));
        if act::button_enabled(ui, "open", ui.at(a, w - mw, mw, y, 30.0), &map, ButtonKind::Primary, !self.path.trim().is_empty()) || go {
            self.own = true;
            self.start(ctx, false);
        }
        y += 42.0;

        ui.divider_h(a.x, a.right(), y);
        y += 12.0;
        head(ui, &mut y, &tr("Look and choose"));
        let half = (w - 8.0) / 2.0;
        let words = [tr("Walk inside"), tr("Draw around points"), tr("Order by time"), tr("Only the chosen")];
        let one = words.iter().any(|s| ui.text_width(s, 12.5, Font::Regular) + 28.0 > half);
        let mut walk = self.cam.walk;
        for (k, word) in words.iter().enumerate() {
            let c = if one { ui.at(a, 0.0, w, y + k as f32 * 26.0, 22.0) } else { ui.at(a, (k % 2) as f32 * (half + 8.0), half, y + (k / 2) as f32 * 26.0, 22.0) };
            match k {
                0 => {
                    if act::checkbox(ui, "camera", c, word, &mut walk) {
                        self.cam.set_walk(walk);
                        self.cam.auto = false;
                    }
                }
                1 => {
                    act::checkbox(ui, "lasso", c, word, &mut self.lasso);
                }
                2 => {
                    act::checkbox(ui, "time_axis", c, word, &mut self.time_axis);
                }
                _ => {
                    act::checkbox(ui, "filter", c, word, &mut self.only_selected);
                }
            }
        }
        y += if one { 108.0 } else { 56.0 };
        let word = tr("Point size");
        let lw = ui.text_width(&word, 12.0, Font::Medium) + 12.0;
        ui.label(ui.at(a, 0.0, lw, y, 20.0), &word, 12.0, Font::Medium, t.ink2);
        act::slider(ui, "camera", id("d3-size"), ui.at(a, lw, w - lw, y, 20.0), &mut self.cam.size, 0.3, 4.0);
        y += 30.0;
        let n = self.selected.iter().filter(|v| **v).count();
        let buttons = [(tr("Save rows…"), "export", self.worker.is_some()), (trf("Clear {} chosen", &[&n]), "clear", n > 0), (tr("Open in Data prep"), "prep", !self.path.trim().is_empty())];
        let mut x = 0.0;
        for (label, action, on) in &buttons {
            let bw = ui.button_width(label).min(w);
            if x > 0.0 && x + bw > w {
                (x, y) = (0.0, y + 36.0);
            }
            if act::button_enabled(ui, action, ui.at(a, x, bw, y, 30.0), label, ButtonKind::Normal, *on) {
                match *action {
                    "clear" => self.selected.iter_mut().for_each(|v| *v = false),
                    "export" => {
                        let stem = std::path::Path::new(self.path.trim()).file_stem().and_then(|s| s.to_str()).unwrap_or("rows").to_string();
                        modeldive_ui::request_save(&format!("{stem}-selection.jsonl"));
                    }
                    _ => ctx.open_in(mark("Data prep"), crate::workspace::Target { action: Some(("open".into(), obj! {"path" => self.path.trim().to_string()})), ..Default::default() }),
                }
            }
            x += bw + 8.0;
        }
        y + 42.0 - a.y
    }

    /// Which colourings have something to show for this map.
    fn colours_there(&self) -> [bool; 12] {
        let mut has = [true; 12];
        let Some(Ok(s)) = self.worker.as_ref().map(|w| w.shared.lock()) else { return has };
        has[0] = s.labels.iter().any(Option::is_some);
        has[1] = s.splits.iter().any(|x| Some(x) != s.splits.first());
        has[3] = s.dup.iter().any(|g| *g >= 0);
        has[6] = s.times.iter().any(Option::is_some);
        let pred = s.pred.iter().any(Option::is_some);
        (has[7], has[8]) = (pred, pred);
        has[9] = s.loss.iter().any(Option::is_some);
        has[10] = pred && has[0];
        has[11] = s.fields.iter().any(Option::is_some);
        has
    }

    /// How far the map can be trusted, and what it found.
    fn map_words(&self) -> Option<String> {
        let s = self.worker.as_ref()?.shared.lock().ok()?;
        let trust = match s.method {
            Some(Method::Pca) | None => trf("These three directions hold {}% of the differences.", &[&format!("{:.0}", s.explained.iter().sum::<f32>() * 100.0)]),
            Some(_) => trf("{}% of each row's ten nearest rows are still near it on this map.", &[&format!("{:.0}", s.kept? * 100.0)]),
        };
        let dups = s.dup.iter().filter(|g| **g >= 0).count();
        let found = if dups > 0 { trf("{} groups found. {} rows are nearly the same as another.", &[&s.clusters, &dups]) } else { trf("{} groups found, and no two rows nearly the same.", &[&s.clusters]) };
        Some(format!("{trust} {found} {}", trf("Read as: {}.", &[&tr_dyn(&s.embedder)])))
    }

    fn draw_legend(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let by = COLOR_BY[self.color];
        if matches!(by, "outlier" | "length" | "time" | "confidence" | "loss") {
            for k in 0..20 {
                let c = ui.at(r, k as f32 * r.w / 20.0, r.w / 20.0 + 0.5, y, 8.0);
                ui.canvas.fill_rect(c, t.sequential(k as f32 / 19.0));
            }
            ui.label(ui.at(r, 0.0, r.w / 2.0, y + 11.0, 16.0), &tr("low"), 11.5, Font::Regular, t.muted);
            let hi = tr("high");
            let hw = ui.text_width(&hi, 11.5, Font::Regular) + 2.0;
            ui.label(ui.at(r, r.w - hw, hw, y + 11.0, 16.0), &hi, 11.5, Font::Regular, t.muted);
            return 36.0;
        }
        let mut items: Vec<(String, Color, Option<usize>)> = self.derived.legend.iter().take(8).map(|(n, c, k)| (n.clone(), *c, Some(*k))).collect();
        let more = self.derived.legend.len().saturating_sub(8);
        if by == "error" {
            items = vec![(tr("The model is right"), t.good, None), (tr("The model is wrong"), t.critical, None)];
        }
        let mut choose = None;
        for (name, c, count) in &items {
            let row = Rect::new(r.x, y, r.w, 21.0);
            let dot = ui.at(row, 1.0, 10.0, y + 5.5, 10.0);
            ui.canvas.fill_circle(dot.x + 5.0, dot.y + 5.0, 5.0, *c);
            let n = count.map(|n| util::thousands(n as u64)).unwrap_or_default();
            let nw = ui.text_width(&n, 12.0, Font::Regular) + 4.0;
            ui.label(ui.at(row, 18.0, r.w - 22.0 - nw, y, 21.0), name, 12.5, Font::Regular, t.ink);
            ui.label(ui.at(row, r.w - nw, nw, y, 21.0), &n, 12.0, Font::Regular, t.muted);
            if by == "label" && count.is_some() {
                ui.tooltip(row, tr("Click to choose these rows"));
                modeldive_ui::audit::bind("select");
                if ui.clicked(row) {
                    choose = Some(name.clone());
                }
            }
            y += 21.0;
        }
        if more > 0 {
            ui.label(ui.at(r, 18.0, r.w - 18.0, y, 18.0), &trf("and {} more", &[&more]), 11.5, Font::Regular, t.muted);
            y += 20.0;
        }
        if let Some(l) = choose {
            self.select_where(|s, i| s.labels.get(i).and_then(|x| x.as_deref()) == Some(l.as_str()));
        }
        if y > r.y { y - r.y + 8.0 } else { 0.0 }
    }

    /// The row of the clicked point: what the map says about it, then its cells.
    fn draw_row(&mut self, ui: &mut Ui, r: Rect, f: usize) -> f32 {
        let t = ui.theme.clone();
        let Some(Ok(s)) = self.worker.as_ref().map(|w| w.shared.lock()) else { return 0.0 };
        let Some(row) = s.rows.get(f) else { return 0.0 };
        let mut y = r.y;
        ui.divider_h(r.x, r.right(), y);
        y += 10.0;
        ui.label(ui.at(r, 0.0, r.w, y, 18.0), &trf("Row {}", &[&(f + 1)]), 13.0, Font::Bold, t.ink);
        y += 24.0;
        let mut say = Vec::new();
        if let Some(c) = s.cluster.get(f) {
            say.push(if *c >= 0 { trf("In group {}.", &[&(c + 1)]) } else { tr("In no group.") });
        }
        if let Some(l) = s.lof.get(f) {
            say.push(if *l > 1.5 { trf("Far from its neighbours ({} times as sparse).", &[&format!("{l:.1}")]) } else { tr("As close to its neighbours as they are to each other.") });
        }
        if let Some(Some((p, c))) = s.pred.get(f) {
            say.push(format!("{}.", trf("The model says {} ({}%)", &[p, &format!("{:.0}", c * 100.0)])));
        }
        if let Some(Some(l)) = s.loss.get(f) {
            say.push(trf("Loss {}.", &[&format!("{l:.3}")]));
            if s.embedder.contains("language model") {
                say.push(trf("Perplexity {}.", &[&format!("{:.1}", l.exp())]));
            }
        }
        if let Some(Some(fl)) = s.fields.get(f) {
            say.push(trf("The model looks at: {}.", &[&fl.iter().map(|(k, a)| format!("{k} {:.0}%", a * 100.0)).collect::<Vec<_>>().join(", ")]));
        }
        if !say.is_empty() {
            y += ui.paragraph(ui.at(r, 0.0, r.w, y, 18.0), &say.join(" "), 12.0, Font::Regular, t.ink2) + 8.0;
        }
        for (k, v) in row.as_object().unwrap_or(&[]) {
            let text = modeldive_core::datasets::stats::brief(v, 400);
            let kw = ui.text_width(k, 12.0, Font::Regular) + 10.0;
            // A short value stands beside its name, a long one under it.
            if kw + ui.text_width(&text, 12.0, Font::Medium) <= r.w {
                ui.label(ui.at(r, 0.0, kw, y, 20.0), k, 12.0, Font::Regular, t.muted);
                ui.label(ui.at(r, kw, r.w - kw, y, 20.0), &text, 12.0, Font::Medium, t.ink);
                y += 21.0;
            } else {
                ui.label(ui.at(r, 0.0, r.w, y, 18.0), k, 12.0, Font::Regular, t.muted);
                y += 18.0;
                y += ui.paragraph(ui.at(r, 0.0, r.w, y, 18.0), &text, 12.0, Font::Regular, t.ink) + 6.0;
            }
        }
        y - r.y + 12.0
    }
}

/// The numbers of the page's sentence, for `data()`.
pub fn agreement_json(a: Option<(f64, f64)>) -> Json {
    a.map_or(Json::Null, |(k, c)| obj! {"nearest_has_same_label" => k, "by_chance" => c})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agreement_by_hand() {
        let l = |s: &[&str]| s.iter().map(|x| Some(x.to_string())).collect::<Vec<_>>();
        // On a line: a a a | b b b. Every nearest row has the same label; chance is 2/5.
        let x = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
        let (k, c) = agreement(&x, 1, &l(&["a", "a", "a", "b", "b", "b"]), 100).unwrap();
        assert_eq!(k, 1.0);
        assert!((c - 0.4).abs() < 1e-12);
        // Pairs of unlike rows: no nearest row agrees.
        let y = [0.0, 0.1, 5.0, 5.1, 9.0, 9.1];
        assert_eq!(agreement(&y, 1, &l(&["a", "b", "a", "b", "a", "b"]), 100).unwrap().0, 0.0);
        // One label, or a label for every row, has nothing to compare.
        assert!(agreement(&x, 1, &l(&["a"; 6]), 100).is_none());
        assert!(agreement(&x, 1, &l(&["a", "b", "c", "d", "e", "f"]), 100).is_none());
    }
}
