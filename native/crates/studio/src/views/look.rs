//! Look: ask a vision-language model (SmolVLM, LLaVA, Qwen2-VL, PaliGemma) about pictures. Shared by Chat (when
//! the open model is a VLM) and the See view's Look tab: pictures come from the shared Workspace
//! picture, the file picker or a drop; each turn shows its thumbnails; the answer streams in.

use std::sync::Arc;

use modeldive_engine::vlm::Vlm;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::loading;
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

enum Event {
    Piece(String),
    Done { encode: f64, prefill: f64, tps: f64, tokens: usize, tiles: usize, text: String, ids: Vec<u32> },
    Failed(String),
}

struct Thumb {
    w: usize,
    h: usize,
    px: Vec<u32>,
}

struct Turn {
    user: bool,
    text: String,
    pictures: Vec<String>,
    thumbs: Vec<Thumb>,
    stats: String,
}

#[derive(Default)]
pub struct Look {
    /// The picture the next question goes with.
    pub path: String,
    pub choosing: bool,
    pub run_next: bool,
    input: String,
    pending: Vec<String>,
    turns: Vec<Turn>,
    stream: Option<Stream<Event>>,
    files: crate::workspace::FileSync,
    pub max_tokens: usize,
    /// Sampling for the answer (Chat's side panel); greedy by default.
    pub sampling: Option<modeldive_engine::inspect::Sampling>,
    /// The last question and answer (for Look inside).
    asked: Option<super::look_inside::Asked>,
    asked_pictures: Vec<String>,
    pub inside: super::look_inside::Inside,
    /// Show the inside of the last answer instead of the conversation.
    pub show_inside: bool,
}

fn thumb(path: &str) -> Option<Thumb> {
    let img = modeldive_engine::image::open(std::path::Path::new(path)).ok()?;
    let s = 160.0 / img.width.max(img.height).max(1) as f32;
    let (w, h) = (((img.width as f32 * s) as usize).max(1), ((img.height as f32 * s) as usize).max(1));
    let small = img.resize(w, h);
    let px = small.rgb.chunks(3).map(|p| 0xFF00_0000 | ((p[0].clamp(0.0, 255.0) as u32) << 16) | ((p[1].clamp(0.0, 255.0) as u32) << 8) | p[2].clamp(0.0, 255.0) as u32).collect();
    Some(Thumb { w, h, px })
}

impl Look {
    pub fn new() -> Look {
        Look { path: std::env::var("MODELDIVE_FILE").unwrap_or_default(), input: std::env::var("MODELDIVE_LOOK_QUESTION").unwrap_or_default(), max_tokens: 96, ..Default::default() }
    }

    pub fn busy(&self) -> bool {
        // MODELDIVE_LOOK_NOTBUSY=1 (frame benches): not busy once the answer has started streaming.
        let streaming = self.stream.is_some() && self.turns.last().is_some_and(|t| !t.user && !t.text.is_empty());
        if streaming && std::env::var_os("MODELDIVE_LOOK_NOTBUSY").is_some() {
            return false;
        }
        self.stream.is_some() || self.run_next || self.inside.busy()
    }

    pub fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.stream = None;
        self.inside.cancel();
        self.asked = None;
        self.show_inside = false;
        self.turns.clear();
        self.pending.clear();
    }

    pub fn context(&self) -> String {
        if self.show_inside {
            return self.inside.context();
        }
        let mut s = format!("Look (vision-language model): {} turns. Picture: {}.", self.turns.len(), if self.path.is_empty() { "none" } else { &self.path });
        if let Some(t) = self.turns.last() {
            s.push_str(&format!(" Last: \"{}\" {}", t.text.chars().take(800).collect::<String>(), t.stats));
        }
        s
    }

    /// Queue a picture for the next question.
    pub fn attach(&mut self, path: &str) {
        if !path.is_empty() && !self.pending.iter().any(|p| p == path) {
            self.pending.push(path.to_string());
        }
    }

    pub fn ask(&mut self, question: &str) {
        self.input = question.to_string();
        self.run_next = true;
    }

    fn send(&mut self, vlm: Arc<Vlm>) {
        let q = self.input.trim().to_string();
        if q.is_empty() {
            return;
        }
        if self.pending.is_empty() && self.turns.iter().all(|t| t.pictures.is_empty()) && !self.path.is_empty() {
            let p = self.path.clone();
            self.attach(&p);
        }
        let pictures = std::mem::take(&mut self.pending);
        let thumbs = pictures.iter().filter_map(|p| thumb(p)).collect();
        self.turns.push(Turn { user: true, text: q, pictures, thumbs, stats: String::new() });
        self.input.clear();
        self.asked_pictures = self.turns.iter().flat_map(|t| t.pictures.clone()).collect();
        let history: Vec<(String, Vec<String>, String)> = self.turns.iter().map(|t| (if t.user { "user".to_string() } else { "assistant".to_string() }, t.pictures.clone(), t.text.clone())).collect();
        self.turns.push(Turn { user: false, text: String::new(), pictures: Vec::new(), thumbs: Vec::new(), stats: String::new() });
        let max = self.max_tokens;
        let sampling = self.sampling.clone().unwrap_or_else(modeldive_engine::inspect::Sampling::greedy);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.05, tr("Decoding the pictures"));
                    let mut images = Vec::new();
                    for (_, pics, _) in &history {
                        for f in pics {
                            match modeldive_engine::image::open(std::path::Path::new(f)) {
                                Ok(i) => images.push(i),
                                Err(e) => {
                                    send(Event::Failed(e.to_string()));
                                    return;
                                }
                            }
                        }
                    }
                    let turns: Vec<(String, usize, String)> = history.iter().map(|(r, p, t)| (r.clone(), p.len(), t.clone())).collect();
                    let run = || -> modeldive_core::Result<()> {
                        let text = vlm.chat_text(&turns)?;
                        let prompt = vlm.prepare(&text, &images)?;
                        p.set(0.2, trf("Encoding {} tiles", &[&prompt.tiles.len()]));
                        let a = vlm.generate_with(&prompt, max, &sampling, |piece| send(Event::Piece(piece.to_string())))?;
                        send(Event::Done { encode: a.encode_seconds, prefill: a.prefill_seconds, tps: a.tokens_per_second, tokens: prompt.ids.len(), tiles: prompt.tiles.len(), text, ids: a.ids.clone() });
                        Ok(())
                    };
                    if let Err(e) = run() {
                        send(Event::Failed(e.to_string()));
                    }
                },
                Event::Failed,
            )
            .named(&tr("Look")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            let Some(t) = self.turns.last_mut() else { continue };
            match ev {
                Event::Piece(p) => t.text.push_str(&p),
                Event::Done { encode, prefill, tps, tokens, tiles, text, ids } => {
                    if !ids.is_empty() {
                        self.asked = Some(super::look_inside::Asked { text, pictures: self.asked_pictures.clone(), answer: ids });
                        // MODELDIVE_LOOK_INSIDE=attention|lens|occlusion|connector (snapshots): open it at once.
                        if let Ok(m) = std::env::var("MODELDIVE_LOOK_INSIDE") {
                            self.show_inside = true;
                            self.inside.act(&modeldive_core::obj! { "mode" => m.as_str() });
                        }
                    }
                    t.stats = trf("{} tiles · {} prompt tokens · picture encoded in {} ms · prefill {} ms · {} tokens/s", &[&tiles, &tokens, &format!("{:.0}", encode * 1000.0), &format!("{:.0}", prefill * 1000.0), &format!("{tps:.1}")]);
                }
                Event::Failed(e) => t.text = format!("⚠ {e}"),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.pump();
        for d in ui.input.dropped.iter() {
            if !d.starts_with("save:") {
                self.path = d.clone();
                self.pending.push(d.clone());
            }
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.vlm();
        let Some(vlm) = loading(ui, r, runner, &tr("Loading the vision-language model")) else { return };
        // Picture bar.
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let in_label = if self.show_inside { tr("Conversation") } else { tr("Look inside") };
        let in_w = ui.button_width(&in_label).max(ui.button_width(&tr("Conversation"))).max(110.0) + 8.0;
        let (inside_b, bar) = bar.take_right(in_w);
        modeldive_ui::audit::bind("inside");
        if ui.button_enabled(inside_b.pad(8.0, 3.0, 0.0, 3.0), &in_label, ButtonKind::Normal, self.asked.is_some() || self.show_inside) {
            self.show_inside = !self.show_inside;
        }
        if self.show_inside {
            if let Some(a) = self.asked.clone() {
                self.inside.open(vlm.clone(), a);
            }
            self.inside.draw(ui, rest.pad(0.0, 8.0, 0.0, 0.0));
            return;
        }
        let add_w = ui.button_width(&tr("Add picture")).max(110.0);
        let (add, field) = bar.take_right(add_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::PICTURE);
        ui.text_field(id("look-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("A picture (png, jpg, heic…) — or drop one here"));
        self.files.push(&mut ctx.ws, &self.path);
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        if ui.button_enabled(add.pad(0.0, 3.0, 0.0, 3.0), &tr("Add picture"), ButtonKind::Normal, !self.path.is_empty()) {
            let p = self.path.clone();
            self.attach(&p);
        }
        let (compose, log) = rest.pad(0.0, 8.0, 0.0, 0.0).take_bottom(52.0);
        // Conversation.
        let w = log.w.min(860.0);
        let turns = &self.turns;
        ui.scroll(id("look-log"), log, |ui, area| {
            let mut y = area.y + 4.0;
            if turns.is_empty() {
                ui.paragraph(Rect::new(area.x, y, w, 60.0), &tr("Ask about a picture: choose or drop one, type a question and press Ask. The picture is cut into tiles, each tile becomes image tokens beside your words, and the language model answers."), 13.0, Font::Regular, t.ink2);
                y += 70.0;
            }
            for turn in turns {
                if !turn.thumbs.is_empty() {
                    let mut x = area.x + if turn.user { (w - turn.thumbs.len() as f32 * 132.0 + 12.0).max(0.0) } else { 0.0 };
                    for th in &turn.thumbs {
                        let s = 120.0 / th.w.max(th.h) as f32;
                        let rr = Rect::new(x, y, th.w as f32 * s, th.h as f32 * s);
                        ui.canvas.draw_image(&th.px, th.w, th.h, rr, true);
                        x += 132.0;
                    }
                    y += 128.0;
                }
                let text = if turn.text.is_empty() && !turn.user { "…".to_string() } else { turn.text.clone() };
                let bw = if turn.user { w * 0.7 } else { w };
                let h = ui.paragraph_height(bw - 28.0, &text, 13.5, Font::Regular);
                let b = Rect::new(area.x + if turn.user { w - bw } else { 0.0 }, y, bw, h + 18.0);
                if turn.user {
                    ui.canvas.fill_round_rect(b, 12.0, t.series.with_alpha(if t.dark { 0.28 } else { 0.14 }));
                }
                ui.paragraph(b.pad(14.0, 9.0, 14.0, 0.0), &text, 13.5, Font::Regular, t.ink);
                y += b.h + 4.0;
                if !turn.stats.is_empty() {
                    ui.label(Rect::new(b.x + 14.0, y, bw, 16.0), &turn.stats, 11.0, Font::Mono, t.ink2);
                    y += 20.0;
                }
                y += 10.0;
            }
            y - area.y
        });
        // Compose.
        let pend = if self.pending.is_empty() { String::new() } else { trf("{} pictures attached", &[&self.pending.len()]) };
        let ask_w = ui.button_width(&tr("Ask")).max(ui.button_width(&tr("Stop"))).max(90.0);
        let (go, field) = compose.pad(0.0, 8.0, 0.0, 4.0).take_right(ask_w);
        let (note, field) = if pend.is_empty() { (Rect::new(0.0, 0.0, 0.0, 0.0), field) } else { field.take_right(170.0) };
        if !pend.is_empty() {
            ui.label(note.pad(8.0, 10.0, 8.0, 0.0), &pend, 11.5, Font::Regular, t.ink2);
        }
        let entered = ui.text_field(id("look-q"), field.pad(0.0, 0.0, 8.0, 0.0), &mut self.input, &tr("Ask about the picture"));
        let auto = std::mem::take(&mut self.run_next) || (self.turns.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && !self.input.is_empty() && !self.path.is_empty());
        if self.stream.is_some() {
            ui.state.animating = true;
            if ui.button(go, &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if ui.button_enabled(go, &tr("Ask"), ButtonKind::Primary, !self.input.trim().is_empty()) || entered || auto {
            self.send(vlm);
        }
    }
}

/// Strings only built at run time, listed so they are translated.
pub const STRINGS: [&str; 1] = [mark("Look")];

impl Look {
    /// The `inside` action: show Look inside for the last answer with these settings.
    pub fn act_inside(&mut self, args: &modeldive_core::Json) -> Option<String> {
        self.asked.as_ref()?;
        self.show_inside = true;
        Some(self.inside.act(args))
    }

    pub fn inside_data(&self) -> modeldive_core::Json {
        if self.show_inside { self.inside.data_json() } else { modeldive_core::Json::Null }
    }
}
