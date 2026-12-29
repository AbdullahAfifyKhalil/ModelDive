//! The See view for image classifiers and encoders (ViT, DeiT, DINOv2, BEiT, timm): the picture
//! as the model sees it with the chosen layer's and head's attention over the patch grid, every
//! head of that layer as a small grid, and the top labels with bars (or the pooled embedding for
//! an encoder without a head).

use std::sync::Arc;

use crate::lang::{mark, tr, trf};
use modeldive_engine::vit::{Arch, Focus, Layer, Output, Vit};
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::media::{c, ceiling, heat, loading, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};
use crate::jobs::Stream;
use crate::Ctx;

enum Event {
    Picture { width: usize, height: usize, pixels: Vec<u32> },
    Layer(Layer),
    Done(Box<Output>),
    Failed(String),
}

#[derive(Default)]
pub struct SeeVit {
    pub path: String,
    pub choosing: bool,
    pub run_next: bool,
    /// The example picture was put in once; an emptied field stays empty.
    offered: bool,
    stream: Option<Stream<Event>>,
    picture: Option<(usize, usize, Vec<u32>)>,
    layers: Vec<Layer>,
    output: Option<Output>,
    focus: Option<(usize, usize)>,
    /// None = heads averaged.
    head: Option<usize>,
    files: crate::workspace::FileSync,
    /// The picture resampled once to its on-screen size (device pixels), so frames only copy it.
    scaled: Option<(usize, usize, Vec<u32>)>,
    /// The chosen layer's per-head heat maps (key: layer, data address, grid, heads).
    head_atlas: Option<((usize, usize, usize, usize, usize), Vec<Vec<u32>>)>,
}

/// A convolutional backbone: its maps are how much each block changed each cell, not attention.
fn convolutional(model: &Vit) -> bool {
    matches!(model.arch, Arch::ConvNext | Arch::ConvNextV2 | Arch::ResNet)
}

/// Heads a layer reports (a Swin stage has its own count; the maps are on the shown grid).
fn heads_of(l: &Layer, np: usize) -> usize {
    l.heads.len().checked_div(np).unwrap_or(0)
}

/// Bilinear resampling of an ARGB picture (done once per size, not per frame).
pub(crate) fn resample(px: &[u32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u32> {
    let mut out = vec![0u32; nw * nh];
    let ch = |v: u32, s: u32| ((v >> s) & 0xFF) as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * h as f32 / nh as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ty) = (fy as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * w as f32 / nw as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, tx) = (fx as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            let (a, b, c, d) = (px[y0 * w + x0], px[y0 * w + x1], px[y1 * w + x0], px[y1 * w + x1]);
            let mut v = 0xFF00_0000u32;
            for s in [16u32, 8, 0] {
                let top = ch(a, s) * (1.0 - tx) + ch(b, s) * tx;
                let bottom = ch(c, s) * (1.0 - tx) + ch(d, s) * tx;
                v |= ((top * (1.0 - ty) + bottom * ty).round().clamp(0.0, 255.0) as u32) << s;
            }
            out[y * nw + x] = v;
        }
    }
    out
}

fn grid_of(out: Option<&Output>, layer: Option<&Layer>, heads: usize) -> (usize, usize) {
    match (out, layer) {
        (Some(o), _) => (o.grid_h, o.grid_w),
        (None, Some(l)) => {
            let n = l.norms.len();
            let side = (n as f64).sqrt().round() as usize;
            if side * side == n && heads > 0 {
                (side, side)
            } else {
                (1, n)
            }
        }
        _ => (0, 0),
    }
}

impl SeeVit {
    pub fn new() -> SeeVit {
        SeeVit { path: std::env::var("MODELDIVE_FILE").unwrap_or_default(), ..Default::default() }
    }

    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    fn start(&mut self, model: Arc<Vit>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.layers.clear();
        self.output = None;
        let path = std::path::PathBuf::from(&self.path);
        let focus = self.focus.map(|(r, c)| Focus::Patch(r, c)).unwrap_or(Focus::Class);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.05, tr("Decoding the picture"));
                    let image = match modeldive_engine::image::open(&path) {
                        Ok(i) => i,
                        Err(e) => {
                            send(Event::Failed(e.to_string()));
                            return;
                        }
                    };
                    let px = model.prepare(&image);
                    let pixels = px.shown.rgb.chunks(3).map(|v| 0xFF00_0000 | ((v[0] as u32) << 16) | ((v[1] as u32) << 8) | v[2] as u32).collect();
                    send(Event::Picture { width: px.width, height: px.height, pixels });
                    let r = model.forward(&px.values, px.height, px.width, focus, |layer| {
                        p.set(0.1 + 0.9 * (layer.layer + 1) as f32 / layer.layers as f32, trf("Layer {} of {}", &[&(layer.layer + 1), &layer.layers]));
                        send(Event::Layer(layer.clone()));
                    });
                    match r {
                        Ok(o) => send(Event::Done(Box::new(o))),
                        Err(e) => send(Event::Failed(e.to_string())),
                    };
                },
                Event::Failed,
            )
            .named(&tr("See")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Event::Picture { width, height, pixels } => {
                    self.picture = Some((width, height, pixels));
                    self.scaled = None;
                }
                Event::Layer(l) => self.layers.push(l),
                Event::Done(o) => {
                    self.output = Some(*o);
                }
                Event::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn context(&self, model: Option<&Vit>) -> String {
        let mut s = format!("See view (image transformer). Picture: {}. ", if self.path.is_empty() { "none" } else { &self.path });
        if let (Some(o), Some(m)) = (&self.output, model) {
            s.push_str(&format!("{}; {}×{} patch grid, {} tokens. ", m.describe(), o.grid_h, o.grid_w, o.tokens));
            if !o.logits.is_empty() {
                let top: Vec<String> = o.top(&m.labels, 5).into_iter().map(|(_, l, p)| format!("{l} {:.1}%", p * 100.0)).collect();
                s.push_str(&format!("Top labels: {}. ", top.join(", ")));
            }
        }
        if let Some(h) = self.head {
            s.push_str(&format!("Showing head {h}. "));
        }
        s
    }

    /// The attention to show for a layer: one head, or the heads averaged.
    fn values(&self, l: &Layer, heads: usize) -> Vec<f32> {
        let np = l.norms.len();
        match self.head {
            Some(h) if h < heads => l.heads[h * np..(h + 1) * np].to_vec(),
            _ => (0..np).map(|i| (0..heads).map(|h| l.heads[h * np + i]).sum::<f32>() / heads.max(1) as f32).collect(),
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.vit();
        let Some(model) = loading(ui, r, runner, &tr("Loading the image model")) else { return };
        self.draw_model(ui, ctx, r, model);
    }

    /// The page for a loaded image tower (also a contrastive model's, from its Attention tab).
    pub fn draw_model(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Vit>) {
        self.pump(ctx);
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Look")).max(ui.button_width(&tr("Stop"))).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::PICTURE);
        if self.path.is_empty() && !std::mem::replace(&mut self.offered, true) {
            self.path = crate::practice_data::example("picture").unwrap_or_default();
            self.run_next = !self.path.is_empty();
        }
        ui.text_field(id("see-vit-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("A picture (png, jpg, heic…) — or drop one here"));
        self.files.push(&mut ctx.ws, &self.path);
        let run_next = std::mem::take(&mut self.run_next);
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Look"), ButtonKind::Primary, !self.path.is_empty()) || run_next || (self.layers.is_empty() && self.output.is_none() && !self.path.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) && !self.path.is_empty() {
            if let Some(h) = std::env::var("MODELDIVE_SEE_HEAD").ok().and_then(|v| v.parse().ok()) {
                self.head = Some(h);
            }
            self.start(model.clone());
        }
        ui.state.rtl = false;
        let layer_i = ctx.ws.layer_in(self.layers.len()).unwrap_or(self.layers.len().saturating_sub(1));
        let (gh, gw) = grid_of(self.output.as_ref(), self.layers.get(layer_i), model.heads);
        // A Swin stage has its own head count: the chosen layer's.
        let heads = self.layers.get(layer_i).map(|l| heads_of(l, l.norms.len())).filter(|&h| h > 0).unwrap_or(model.heads);
        let items = [
            (mark("Model"), model.arch.name().to_string()),
            (mark("Layers"), model.layers().to_string()),
            (mark("Heads"), heads.to_string()),
            (mark("Patch size"), format!("{} px", model.patch)),
            (mark("Grid"), if gh > 0 { format!("{gh} × {gw}") } else { "—".into() }),
            (mark("Step"), self.layers.last().map(|l| format!("{:.0} ms", l.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● looking") } else if self.layers.is_empty() { mark("ready") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        let (pic_r, side) = inner.take_left(inner.w * 0.56);
        // Layer and head controls.
        let (ctl, pic_r) = pic_r.take_top(52.0);
        if !self.layers.is_empty() {
            let row = |k: f32| Rect::new(ctl.x, ctl.y + k * 26.0, ctl.w, 22.0);
            ui.label(Rect::new(ctl.x, ctl.y, 44.0, 22.0), &tr("layer"), 10.0, Font::Mono, c(MUTED));
            let mut lv = layer_i as f32;
            if ui.slider(id("see-vit-layer"), Rect::new(ctl.x + 48.0, ctl.y, ctl.w - 140.0, 22.0), &mut lv, 0.0, self.layers.len().saturating_sub(1) as f32) {
                ctx.ws.layer = Some((lv.round() as usize).min(self.layers.len().saturating_sub(1)));
            }
            ui.label_right(row(0.0), &format!("L{}", layer_i), 10.0, Font::Mono, c(INK));
            ui.label(Rect::new(ctl.x, ctl.y + 26.0, 44.0, 22.0), &tr("head"), 10.0, Font::Mono, c(MUTED));
            let mut hv = self.head.map_or(0.0, |h| h as f32 + 1.0);
            if ui.slider(id("see-vit-head"), Rect::new(ctl.x + 48.0, ctl.y + 26.0, ctl.w - 140.0, 22.0), &mut hv, 0.0, heads as f32) {
                let h = hv.round() as usize;
                self.head = if h == 0 { None } else { Some(h - 1) };
            }
            let head_label = match self.head {
                Some(h) => trf("head {}", &[&h]),
                None => tr("all heads"),
            };
            ui.label_right(row(1.0), &head_label, 10.0, Font::Mono, c(INK));
        }
        if let Some((w, h, px)) = &self.picture {
            let aspect = *w as f32 / (*h).max(1) as f32;
            let (mut dw, mut dh) = (pic_r.w, pic_r.w / aspect);
            if dh > pic_r.h {
                dh = pic_r.h;
                dw = dh * aspect;
            }
            let img_r = Rect::new(pic_r.x + (pic_r.w - dw) / 2.0, pic_r.y + (pic_r.h - dh) / 2.0, dw, dh);
            let scale = ui.canvas.scale;
            let (sw, sh) = ((img_r.w * scale).round().max(1.0) as usize, (img_r.h * scale).round().max(1.0) as usize);
            if self.scaled.as_ref().is_none_or(|s| (s.0, s.1) != (sw, sh)) && sw * sh < 40_000_000 && *w > 0 && *h > 0 {
                self.scaled = Some((sw, sh, resample(px, *w, *h, sw, sh)));
            }
            match &self.scaled {
                Some((sw, sh, scaled)) => ui.canvas.draw_image(scaled, *sw, *sh, img_r, false),
                None => ui.canvas.draw_image(px, *w, *h, img_r, true),
            }
            // The patch grid covers whole patches only.
            let cover = Rect::new(img_r.x, img_r.y, img_r.w * (gw * model.patch) as f32 / (*w).max(1) as f32, img_r.h * (gh * model.patch) as f32 / (*h).max(1) as f32);
            if let Some(l) = self.layers.get(layer_i) {
                let values = self.values(l, heads);
                if values.len() == gh * gw && gh > 0 {
                    let top = ceiling(&values);
                    // Dim what is not looked at (a coloured heat would vanish over pictures of
                    // the same colour), with a light warm tint on what is.
                    let overlay: Vec<u32> = values
                        .iter()
                        .map(|&v| {
                            let t = (v / top).clamp(0.0, 1.0).powf(0.6);
                            pixel(c(0x000000).mix(c(ORANGE), t * 0.35).with_alpha(0.82 * (1.0 - t) + 0.12 * t))
                        })
                        .collect();
                    ui.canvas.draw_image(&overlay, gw, gh, cover, false);
                }
            }
            if ui.hover(cover) && gh > 0 {
                ui.set_cursor(Cursor::Hand);
                let col = ((((ui.input.mouse.0 - cover.x) / cover.w) * gw as f32) as usize).min(gw - 1);
                let row = ((((ui.input.mouse.1 - cover.y) / cover.h) * gh as f32) as usize).min(gh - 1);
                let cell = Rect::new(cover.x + col as f32 * cover.w / gw as f32, cover.y + row as f32 * cover.h / gh as f32, cover.w / gw as f32, cover.h / gh as f32);
                ui.canvas.stroke_round_rect(cell, 1.0, 1.0, c(INK));
                if let Some(v) = self.layers.get(layer_i).map(|l| self.values(l, heads)).and_then(|v| v.get(row * gw + col).copied()) {
                    if convolutional(&model) {
                        ui.tip_here(trf("cell row {}, column {}\n{}% of this block's change · click to compare every cell with this one", &[&row, &col, &format!("{:.2}", v * 100.0)]));
                    } else {
                        ui.tip_here(trf("patch row {}, column {}\n{}% of the attention · click to ask what this patch looks at", &[&row, &col, &format!("{:.2}", v * 100.0)]));
                    }
                }
                if ui.input.pressed && self.stream.is_none() {
                    self.focus = if self.focus == Some((row, col)) { None } else { Some((row, col)) };
                    self.start(model.clone());
                }
            }
            if let Some((fr, fc)) = self.focus {
                if gh > 0 {
                    let cell = Rect::new(cover.x + fc as f32 * cover.w / gw as f32, cover.y + fr as f32 * cover.h / gh as f32, cover.w / gw as f32, cover.h / gh as f32);
                    ui.canvas.stroke_round_rect(cell, 1.0, 2.0, c(TEAL));
                }
            }
        } else {
            ui.label_center(pic_r, &tr("choose a picture and press Look"), 12.0, Font::Mono, c(MUTED));
        }
        let side = side.pad(10.0, 0.0, 0.0, 0.0);
        let (top_r, heads_r) = side.take_top(side.h * 0.55);
        self.draw_labels(ui, &model, top_r);
        self.draw_heads(ui, &model, heads_r, layer_i, (gh, gw));
    }

    fn draw_labels(&self, ui: &mut Ui, model: &Vit, r: Rect) {
        let classifier = !model.labels.is_empty();
        let a = panel(ui, r, &tr(if classifier { mark("CLASSIFICATION · top labels") } else { mark("EMBEDDING · pooled output") }));
        let Some(o) = &self.output else {
            let what = if convolutional(model) {
                tr("How much each block changes each part of the picture. Click a cell to see which parts the model finds alike to it.")
            } else if model.backbone.is_some() && self.focus.is_none() {
                tr("Swin attends inside windows: with no cell chosen, each cell's share of the attention its window gives; click a cell to see where it looks inside its window.")
            } else if self.focus.is_some() {
                tr("Where the chosen patch looks, per layer and head. Click it again to go back to the class token.")
            } else {
                tr("Where the class token looks in each layer: the patches it gathers its summary from. Click a patch to follow that patch instead.")
            };
            ui.paragraph(a, &what, 11.5, Font::Regular, c(INK).with_alpha(0.85));
            return;
        };
        if classifier {
            let rows = o.top(&model.labels, 5);
            let h = (a.h / 5.0).min(34.0);
            for (k, (_, label, p)) in rows.iter().enumerate() {
                let y = a.y + k as f32 * h;
                ui.label(Rect::new(a.x, y, a.w - 60.0, 16.0), label, 11.5, Font::Regular, c(INK));
                ui.label_right(Rect::new(a.x, y, a.w, 16.0), &format!("{:.1}%", p * 100.0), 10.5, Font::Mono, c(if k == 0 { GOLD } else { MUTED }));
                let bar = Rect::new(a.x, y + 17.0, a.w, (h - 22.0).clamp(4.0, 10.0));
                ui.canvas.fill_rect(bar, c(INK).with_alpha(0.08));
                ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * p.clamp(0.0, 1.0), bar.h), c(if k == 0 { ORANGE } else { BLUE }));
            }
        } else {
            let n = o.pooled.len();
            let (lbl, map) = a.take_top(16.0);
            ui.label(lbl, &trf("{} values · size {}", &[&n, &format!("{:.2}", o.pooled.iter().map(|v| v * v).sum::<f32>().sqrt())]), 9.5, Font::Mono, c(MUTED));
            let side = (n as f32).sqrt().ceil().max(1.0) as usize;
            let mut cells: Vec<f32> = o.pooled.iter().map(|v| v.abs()).collect();
            cells.resize(side * side, 0.0);
            let img = heat(&cells, c(TEAL), 1.0);
            let s = map.w.min(map.h);
            ui.canvas.draw_image(&img, side, side, Rect::new(map.x, map.y, s, s), false);
        }
    }

    /// Every head of the chosen layer as a small patch grid; clicking one selects it.
    fn draw_heads(&mut self, ui: &mut Ui, model: &Vit, r: Rect, layer_i: usize, (gh, gw): (usize, usize)) {
        let a = panel(ui, r.pad(0.0, 8.0, 0.0, 0.0), &tr(if convolutional(model) { mark("CHANGE · this block") } else { mark("HEADS · this layer") }));
        let Some(l) = self.layers.get(layer_i) else { return };
        let np = gh * gw;
        let heads = heads_of(l, np);
        if np == 0 || l.heads.len() < heads * np {
            return;
        }
        let cols = (heads as f32).sqrt().ceil().max(1.0) as usize;
        let rows = heads.div_ceil(cols);
        let cell = ((a.w - 4.0 * cols as f32) / cols as f32).min((a.h - 4.0 * rows as f32) / rows as f32).max(8.0);
        // Heat maps built once per layer, so a frame only copies them.
        let key = (layer_i, l.heads.as_ptr() as usize, gh, gw, heads);
        if self.head_atlas.as_ref().map(|a| a.0) != Some(key) {
            let tiles = (0..heads).map(|h| heat(&l.heads[h * np..(h + 1) * np], c(ORANGE), 0.7)).collect();
            self.head_atlas = Some((key, tiles));
        }
        let tile_h = cell * gh as f32 / gw.max(1) as f32;
        for h in 0..heads {
            let (x, y) = (a.x + (h % cols) as f32 * (cell + 4.0), a.y + (h / cols) as f32 * (cell + 4.0));
            let tile = Rect::new(x, y, cell, tile_h);
            if let Some(img) = self.head_atlas.as_ref().and_then(|a| a.1.get(h)) {
                ui.canvas.draw_image(img, gw, gh, tile, false);
            }
            if self.head == Some(h) {
                ui.canvas.stroke_round_rect(tile, 1.0, 2.0, c(PINK));
            }
            if ui.hover(tile) {
                ui.tip_here(trf("head {} · {}% to the extra tokens · click to show it", &[&h, &format!("{:.0}", l.to_prefix.get(h).copied().unwrap_or(0.0) * 100.0)]));
                if ui.input.pressed {
                    self.head = if self.head == Some(h) { None } else { Some(h) };
                }
            }
        }
    }
}

// The headset scene (6k round two): every layer's real per-head patch attention (the chosen
// layer's heads as separate planes), patch sizes, and the prediction.
impl SeeVit {
    pub fn xr_scene(&self, model: &str, chosen: Option<usize>, labels: &[String]) -> Option<crate::xr::scene::Scene> {
        use crate::xr::halls::{vision, VisionHall, VisionLayer};
        if self.layers.is_empty() {
            return None;
        }
        let np = self.layers[0].norms.len().max(1);
        let grid = self.output.as_ref().map(|o| (o.grid_h, o.grid_w)).filter(|g| g.0 * g.1 == np).unwrap_or_else(|| { let s = (np as f32).sqrt() as usize; (s, np / s.max(1)) });
        let classes = self.output.as_ref().filter(|o| !o.logits.is_empty() && !labels.is_empty()).map(|o| o.top(labels, 8).into_iter().map(|(_, l, p)| (l, p)).collect()).unwrap_or_default();
        Some(vision(&VisionHall {
            source: "See".into(),
            model: model.into(),
            grid,
            picture: self.picture.clone(),
            layers: self.layers.iter().filter(|l| l.heads.len() % np == 0).map(|l| VisionLayer { layer: l.layer, heads: l.heads.clone(), to_prefix: l.to_prefix.clone(), norms: l.norms.clone() }).collect(),
            classes,
            chosen,
            head: self.head,
            query: match self.focus { Some((r, c)) => format!("{} {r},{c}", tr("patch")), None => tr("class token") },
        }))
    }

    /// The headset's (and the catalog's) way to choose what the attention is asked from: a
    /// patch (row, column) or the class token, one head or all of them; runs again when a
    /// picture is there.
    pub fn look(&mut self, args: &modeldive_core::Json) -> String {
        if let Some(f) = args.get("file").and_then(modeldive_core::Json::as_str).filter(|f| !f.is_empty()) {
            self.path = f.to_string();
        }
        let num = |k: &str| args.get(k).and_then(modeldive_core::Json::as_f64).filter(|v| *v >= 0.0).map(|v| v as usize);
        if args.get("class").and_then(modeldive_core::Json::as_bool) == Some(true) {
            self.focus = None;
        } else if let (Some(r), Some(c)) = (num("row"), num("col")) {
            self.focus = Some((r, c));
        }
        if args.get("head").is_some() {
            self.head = num("head");
        }
        self.run_next = !self.path.is_empty();
        match self.focus {
            Some((r, c)) => format!("asking patch {r},{c}"),
            None => "asking the class token".into(),
        }
    }
}
