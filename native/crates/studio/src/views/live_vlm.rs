//! The Live view's vision-language style (SmolVLM, LLaVA, Qwen2-VL, PaliGemma): the picture is
//! cut into tiles and patches, the patches go up the vision tower, the connector folds them into
//! image tokens that enter the token stream beside the question's text, and the answer is written
//! token by token with look-back arcs landing on the picture cells it attended to most. Every
//! number is measured on the open model (`engine::vlm_look`): the real tile grid and token count,
//! the tower and connector widths, and the answer's attention to each image token. The shared
//! playback bar replays the run and the stage can be recorded. The Tutorial's VLM lessons draw
//! from the same run (`VlmRun`).

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::vlm::Vlm;
use modeldive_engine::vlm_look::{Cell, Plumbing};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use super::{error, working};
use crate::components::prompt_box;
use crate::glossary::{c, BG, GOLD, INK, MUTED, ORANGE, PANEL, TEAL};
use crate::jobs::{Job, Progress};
use crate::lang::{mark, tr, trf};
use crate::workspace::PromptSync;
use crate::Ctx;

/// The answer tokens looked at (attention is kept for every one).
const MAX_ANSWER: usize = 24;
const SPEEDS: [(&str, f32); 4] = [("1/s", 1.0), ("2/s", 2.0), ("4/s", 4.0), ("10/s", 10.0)];
/// Steps before the answer: tiles, tower + connector, tokens entering the stream.
const LEAD: usize = 3;
/// The connector kinds `Plumbing` names, for translation.
pub const CONNECTORS: [&str; 4] = [mark("pixel shuffle + linear"), mark("2-layer MLP"), mark("patch merger"), mark("linear")];

/// One measured question about one picture.
#[derive(Debug)]
pub struct VlmRun {
    pub question: String,
    /// The picture (small, ARGB) and its original height × width.
    pub pic: (usize, usize, Vec<u32>),
    pub size: (usize, usize),
    /// Tile grid (rows × cols, 0 × 0 = one tile), tile count, whether a global view comes too.
    pub rows: usize,
    pub cols: usize,
    pub tiles: usize,
    pub global: bool,
    /// Every image token's place on the picture, in prompt order.
    pub cells: Vec<Option<Cell>>,
    pub plumbing: Plumbing,
    /// The prompt's pieces (true = an image token) and where the image tokens are.
    pub prompt: Vec<(String, bool)>,
    pub image_tokens: usize,
    pub answer: Vec<String>,
    pub answer_text: String,
    /// Per answer token: attention to each image token (mean over layers and heads).
    pub looks: Vec<Vec<f32>>,
    /// Per layer: the share of the answer's attention that lands on image tokens.
    pub share: Vec<f32>,
    /// Per answer token: its share on image tokens (all layers).
    pub token_share: Vec<f32>,
    /// The connector's output rows: mean size (RMS) per image token.
    pub row_rms: Vec<f32>,
    /// Per answer token: the best candidates (text, score) and the score of all others together.
    pub odds: Vec<(Vec<(String, f32)>, Option<f32>)>,
    pub encode_s: f64,
    pub prefill_s: f64,
    pub tps: f64,
}

impl VlmRun {
    /// The cells to draw attention on: the tiles when there are tiles and a global view, else all.
    pub fn shown_cells(&self) -> Vec<(usize, [f32; 4])> {
        let tiles = self.cells.iter().flatten().any(|c| !c.global);
        self.cells.iter().enumerate().filter_map(|(i, c)| c.filter(|c| c.picture == 0 && (!tiles || !c.global)).map(|c| (i, c.rect))).collect()
    }

    /// Attention of answer token `k` (None = every answer token) to each image token.
    pub fn look(&self, k: Option<usize>) -> Vec<f32> {
        match k {
            Some(k) => self.looks.get(k).cloned().unwrap_or_default(),
            None => {
                let mut out = vec![0f32; self.image_tokens];
                for l in &self.looks {
                    out.iter_mut().zip(l).for_each(|(o, v)| *o += v / self.looks.len().max(1) as f32);
                }
                out
            }
        }
    }
}

fn argb(img: &modeldive_engine::image::Image) -> (usize, usize, Vec<u32>) {
    let s = (360.0 / img.width.max(img.height).max(1) as f32).min(1.0);
    let (w, h) = (((img.width as f32 * s) as usize).max(1), ((img.height as f32 * s) as usize).max(1));
    let small = img.resize(w, h);
    (w, h, small.rgb.chunks(3).map(|p| 0xFF00_0000 | ((p[0].clamp(0.0, 255.0) as u32) << 16) | ((p[1].clamp(0.0, 255.0) as u32) << 8) | p[2].clamp(0.0, 255.0) as u32).collect())
}

/// The picture at `file` (or the generated test picture), as the engine reads it.
pub fn picture(file: &str) -> Result<modeldive_engine::image::Image, String> {
    if file.is_empty() {
        Ok(modeldive_engine::image::Image { width: 384, height: 288, rgb: super::tutorial_data::test_picture(384, 288) })
    } else {
        modeldive_engine::image::open(std::path::Path::new(file)).map_err(|e| e.to_string())
    }
}

/// Ask `question` about the picture, answer greedily, and look inside the answer.
pub fn measure(vlm: &Vlm, file: &str, question: &str, p: &Progress) -> Result<VlmRun, String> {
    p.set(0.1, tr("Cutting the picture into tiles"));
    let image = picture(file)?;
    let text = vlm.chat_text(&[("user".into(), 1, question.to_string())]).map_err(|e| e.to_string())?;
    let prompt = vlm.prepare(&text, std::slice::from_ref(&image)).map_err(|e| e.to_string())?;
    p.set(0.3, tr("Writing the answer"));
    let answer = vlm.generate(&prompt, MAX_ANSWER, |_| !p.cancelled()).map_err(|e| e.to_string())?;
    if answer.ids.is_empty() {
        return Err(tr("The model wrote no answer"));
    }
    p.set(0.7, tr("Recording where the answer looked"));
    let look = vlm.look_inside(&prompt, &answer.ids).map_err(|e| e.to_string())?;
    let n = look.places.len();
    let looks: Vec<Vec<f32>> = (0..look.answer_len()).map(|k| look.to_image(None, None, Some(k))).collect();
    let token_share = looks.iter().map(|l| l.iter().sum()).collect();
    let d = vlm.llm.hidden.max(1);
    let row_rms = (0..n).map(|i| (look.features[i * d..(i + 1) * d].iter().map(|v| v * v).sum::<f32>() / d as f32).sqrt()).collect();
    // Token k was chosen from the scores after the prompt (k = 0) or after token k − 1.
    let vocab = look.first_logits.len().max(1);
    let odds = (0..look.answer_len())
        .map(|k| {
            let row = if k == 0 { &look.first_logits[..] } else { look.answer_logits.get((k - 1) * vocab..k * vocab).unwrap_or(&[]) };
            let (keep, rest) = super::eqflow::families4::best(row, 8, answer.ids.get(k).map(|t| *t as usize));
            (keep.iter().map(|&i| (crate::util::visible(&vlm.tokenizer.decode(&[i as u32], false)), row[i])).collect(), rest)
        })
        .collect();
    let mut prompt_pieces = Vec::with_capacity(prompt.ids.len());
    for (i, &t) in prompt.ids.iter().enumerate() {
        let image = prompt.places.binary_search(&i).is_ok();
        prompt_pieces.push((if image { String::new() } else { crate::util::visible(&vlm.tokenizer.decode(&[t], false)) }, image));
    }
    let (rows, cols, _) = prompt.layout.first().copied().unwrap_or((0, 0, 0));
    let cells = look.cells.clone();
    let global = cells.iter().flatten().any(|c| c.global) && cells.iter().flatten().any(|c| !c.global);
    Ok(VlmRun {
        question: question.to_string(),
        pic: argb(&image),
        size: (image.height, image.width),
        rows,
        cols,
        tiles: prompt.tiles.len(),
        global,
        cells,
        plumbing: vlm.plumbing(),
        prompt: prompt_pieces,
        image_tokens: n,
        answer: answer.ids.iter().map(|&t| crate::util::visible(&vlm.tokenizer.decode(&[t], false))).collect(),
        answer_text: answer.text.trim().to_string(),
        share: look.image_share(),
        looks,
        token_share,
        row_rms,
        odds,
        encode_s: answer.encode_seconds,
        prefill_s: answer.prefill_seconds,
        tps: answer.tokens_per_second,
    })
}

/// The picture fitted into `r`; returns where it was drawn.
pub fn draw_picture(ui: &mut Ui, r: Rect, run: &VlmRun) -> Rect {
    let (w, h, px) = (&run.pic.0, &run.pic.1, &run.pic.2);
    let s = (r.w / *w as f32).min(r.h / *h as f32);
    let pr = Rect::new(r.x + (r.w - *w as f32 * s) / 2.0, r.y + (r.h - *h as f32 * s) / 2.0, *w as f32 * s, *h as f32 * s);
    ui.canvas.draw_image(px, *w, *h, pr, true);
    pr
}

fn cell_rect(pr: Rect, q: [f32; 4]) -> Rect {
    let x0 = pr.x + q[0].clamp(0.0, 1.0) * pr.w;
    let y0 = pr.y + q[1].clamp(0.0, 1.0) * pr.h;
    Rect::new(x0, y0, pr.x + q[2].clamp(0.0, 1.0) * pr.w - x0, pr.y + q[3].clamp(0.0, 1.0) * pr.h - y0)
}

/// Tile lines over the picture, then the patch cells appearing (k from 0 to 1).
pub fn draw_grid(ui: &mut Ui, pr: Rect, run: &VlmRun, k: f32) {
    if run.rows * run.cols > 1 {
        for i in 1..run.cols {
            let x = pr.x + pr.w * i as f32 / run.cols as f32;
            ui.canvas.line(x, pr.y, x, pr.bottom(), 2.0, c(GOLD));
        }
        for i in 1..run.rows {
            let y = pr.y + pr.h * i as f32 / run.rows as f32;
            ui.canvas.line(pr.x, y, pr.right(), y, 2.0, c(GOLD));
        }
    }
    let cells = run.shown_cells();
    let upto = ((cells.len() as f32) * k.clamp(0.0, 1.0)) as usize;
    // Thin lines are enough when cells are many; draw at most a few hundred outlines.
    let step = (cells.len() / 400).max(1);
    for (_, q) in cells.iter().take(upto).step_by(step) {
        let cr = cell_rect(pr, *q);
        ui.canvas.stroke_round_rect(cr, 0.0, 0.6, c(INK).with_alpha(0.35));
    }
}

/// Attention to the picture cells as a heat overlay; returns the top cells' centres, best first.
pub fn draw_heat(ui: &mut Ui, pr: Rect, run: &VlmRun, att: &[f32], alpha: f32, top: usize) -> Vec<(f32, f32, f32)> {
    let cells = run.shown_cells();
    let best = cells.iter().map(|(i, _)| att.get(*i).copied().unwrap_or(0.0)).fold(1e-9f32, f32::max);
    for (i, q) in &cells {
        let v = att.get(*i).copied().unwrap_or(0.0) / best;
        if v > 0.05 {
            ui.canvas.fill_rect(cell_rect(pr, *q), c(ORANGE).with_alpha(alpha * v.sqrt() * 0.75));
        }
    }
    let mut order: Vec<&(usize, [f32; 4])> = cells.iter().collect();
    order.sort_by(|a, b| att.get(b.0).copied().unwrap_or(0.0).total_cmp(&att.get(a.0).copied().unwrap_or(0.0)));
    order.iter().take(top).map(|(i, q)| {
        let cr = cell_rect(pr, *q);
        (cr.x + cr.w / 2.0, cr.y + cr.h / 2.0, att.get(*i).copied().unwrap_or(0.0) / best)
    }).collect()
}

/// A curved arc from (x0, y0) to (x1, y1), bowing upward.
pub fn arc(ui: &mut Ui, (x0, y0): (f32, f32), (x1, y1): (f32, f32), lift: f32, width: f32, col: modeldive_ui::canvas::Color) {
    let (mx, my) = ((x0 + x1) / 2.0, y0.min(y1) - lift);
    let pts: Vec<(f32, f32)> = (0..=24).map(|i| {
        let t = i as f32 / 24.0;
        let u = 1.0 - t;
        (u * u * x0 + 2.0 * u * t * mx + t * t * x1, u * u * y0 + 2.0 * u * t * my + t * t * y1)
    }).collect();
    ui.canvas.polyline(&pts, width, col);
    ui.canvas.fill_circle(x1, y1, width + 1.5, col);
}

/// The way in: tiles → vision tower → connector → image tokens, with sizes; `k` animates the flow.
pub fn draw_pipeline(ui: &mut Ui, r: Rect, run: &VlmRun, k: f32) {
    let p = &run.plumbing;
    let per_tile = if p.tile > 0 && p.patch > 0 { (p.tile / p.patch).pow(2) } else { run.image_tokens * p.fold.max(1) };
    let tiles = run.tiles.max(1);
    let boxes = [
        (tr("tiles"), if p.tile > 0 { format!("{tiles} × {}×{} px", p.tile, p.tile) } else { format!("{}×{} px", run.size.1, run.size.0) }, GOLD),
        (tr("vision tower"), trf("{} layers · {} patches/tile · d {}", &[&p.tower_layers, &per_tile, &p.tower_hidden]), TEAL),
        (tr("connector"), format!("{} · {} → {}", crate::lang::tr_dyn(p.connector), p.connector_in, p.connector_out), ORANGE),
        (tr("image tokens"), format!("{} · d {}", trf("{} tokens", &[&run.image_tokens]), p.llm_hidden), INK),
    ];
    let cols = r.columns(boxes.len(), 18.0);
    for (i, ((name, sub, col), b)) in boxes.iter().zip(&cols).enumerate() {
        let on = k * boxes.len() as f32 >= i as f32;
        ui.canvas.fill_round_rect(*b, 8.0, c(PANEL));
        ui.canvas.stroke_round_rect(*b, 8.0, 1.5, c(*col).with_alpha(if on { 0.9 } else { 0.25 }));
        ui.label_center(Rect::new(b.x, b.y + 6.0, b.w, 16.0), name, 11.5, Font::Bold, c(*col).with_alpha(if on { 1.0 } else { 0.4 }));
        ui.label_center(Rect::new(b.x + 4.0, b.y + 24.0, b.w - 8.0, 14.0), sub, 9.0, Font::Mono, c(MUTED));
        if i + 1 < cols.len() {
            let (x0, x1, y) = (b.right() + 2.0, cols[i + 1].x - 2.0, b.y + b.h / 2.0);
            ui.canvas.line(x0, y, x1, y, 1.5, c(MUTED));
            ui.canvas.fill_triangle([(x1, y), (x1 - 5.0, y - 4.0), (x1 - 5.0, y + 4.0)], c(MUTED));
            // Dots flowing through while this stage is the one working.
            let local = k * boxes.len() as f32 - i as f32;
            if (0.0..1.0).contains(&local) {
                for d in 0..3 {
                    let t = (local * 2.0 + d as f32 / 3.0).fract();
                    ui.canvas.fill_circle(x0 + (x1 - x0) * t, y, 2.5, c(*col));
                }
            }
        }
    }
}

#[derive(Default)]
pub struct LiveVlm {
    /// Set while the open model is a vision-language model (the other styles stay idle).
    pub active: bool,
    pub question: String,
    job: Option<Job<Arc<VlmRun>>>,
    sync: PromptSync,
    file: String,
    /// Playback position in steps (tiles, tower, tokens, then one per answer token).
    pos: f32,
    playing: bool,
    speed: usize,
    last: Option<Instant>,
    record_request: bool,
    #[cfg(target_os = "macos")]
    recorder: Option<modeldive_ui::mac::video::Recorder>,
    finished_at: Option<f64>,
}

#[cfg(target_os = "macos")]
fn now_s() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl LiveVlm {
    pub fn new() -> LiveVlm {
        LiveVlm { record_request: std::env::var_os("MODELDIVE_RECORD").is_some(), speed: 1, ..Default::default() }
    }

    pub fn context(&self) -> String {
        let mut s = format!("Live view, vision-language style, picture \"{}\", question \"{}\". ", if self.file.is_empty() { "generated test picture" } else { &self.file }, self.question);
        if let Some(Some(Ok(r))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!(
                "{} tiles ({}×{} grid{}), {} image tokens; tower {} layers d {}, connector {} {}→{}. Answer \"{}\". Share of attention on the picture per layer: {}. Encode {:.2} s, prefill {:.2} s, {:.1} tokens/s.",
                r.tiles, r.rows, r.cols, if r.global { " + global view" } else { "" }, r.image_tokens, r.plumbing.tower_layers, r.plumbing.tower_hidden, r.plumbing.connector, r.plumbing.connector_in, r.plumbing.connector_out, r.answer_text,
                r.share.iter().map(|v| format!("{:.0}%", v * 100.0)).collect::<Vec<_>>().join(" "), r.encode_s, r.prefill_s, r.tps
            ));
        }
        s
    }

    pub fn run(&mut self, prompt: Option<&str>) {
        if let Some(p) = prompt {
            self.question = p.to_string();
        }
        self.job = None;
    }

    pub fn busy(&self) -> bool {
        self.job.is_none() || self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.recording() || self.record_request
    }

    fn recording(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.recorder.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Vlm>) {
        self.active = true;
        if self.question.is_empty() {
            self.question = std::env::var("MODELDIVE_LOOK_QUESTION").unwrap_or_else(|_| "What is in this picture?".into());
        }
        let file = ctx.ws.file.clone().filter(|f| crate::workspace::PICTURE.iter().any(|e| f.to_lowercase().ends_with(e))).or_else(|| std::env::var("MODELDIVE_FILE").ok()).unwrap_or_default();
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (bar, rest) = r.take_top(46.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        if prompt_box(ui, Rect::new(bar.x, bar.y, bar.w, 34.0), ("live-vlm", &tr("Ask")), &mut ctx.ws, &mut self.sync, &mut self.question, running) || self.job.is_none() || file != self.file {
            self.file = file.clone();
            let (q, m) = (self.question.clone(), model.clone());
            self.pos = 0.0;
            self.playing = true;
            self.last = None;
            self.finished_at = None;
            self.job = Some(Job::spawn_model(move |p| measure(&m, &file, &q, p).map(Arc::new)).named(&tr("Live")));
        }
        let (transport, stage) = rest.take_bottom(40.0);
        ui.canvas.fill_round_rect(stage, 10.0, c(BG));
        let Some(job) = self.job.as_mut() else { return };
        let run = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, stage, &msg, k);
            }
            Some(Err(e)) => return error(ui, stage, &e.clone()),
            Some(Ok(t)) => t.clone(),
        };
        if ctx.settings.equations {
            use super::eqflow::{families4, Event, Knob, Opts};
            let n = run.answer.len();
            let k = ctx.eq.picks[1].min(n.saturating_sub(1));
            let knobs = vec![Knob { name: tr("token"), options: run.answer.clone(), value: k }];
            let o = Opts { view: "Live", knobs, status: trf("answer token {} of {}", &[&(k + 1), &n]), live: false, action: "equations" };
            let area = Rect::new(stage.x, stage.y, stage.w, transport.bottom() - stage.y).inset(12.0);
            let ev = ctx.eq.show(ui, area, "vision-language", format!("{:p}:{k}", Arc::as_ptr(&run)), &o, || {
                let run = run.clone();
                Box::new(move || {
                    let (words, rest) = run.odds.get(k).cloned().unwrap_or_default();
                    Ok(families4::seeing(run.looks.get(k).map_or(&[], |v| v.as_slice()), run.token_share.get(k).copied().unwrap_or(0.0), words, rest, k, &run.answer[k]))
                })
            });
            for Event::Knob(_, v) in ev {
                ctx.eq.picks[1] = v;
            }
            return;
        }
        let len = LEAD + run.answer.len();
        let now = Instant::now();
        if self.playing {
            let dt = self.last.map_or(0.0, |l| now.duration_since(l).as_secs_f32()).min(0.1);
            self.pos = (self.pos + dt * SPEEDS[self.speed].1 * 0.8).min(len as f32);
            if self.pos >= len as f32 {
                self.playing = false;
            }
            ui.state.animating = true;
        }
        self.last = Some(now);
        let pos = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(self.pos).min(len as f32);
        self.stage(ui, stage.inset(14.0), &run, pos);
        self.draw_transport(ui, transport.pad(0.0, 6.0, 0.0, 0.0), &run, pos, len);
        self.record(ui, ctx, stage, pos >= len as f32);
    }

    fn stage(&self, ui: &mut Ui, r: Rect, run: &VlmRun, pos: f32) {
        let k = ((pos - LEAD as f32).floor() as isize).clamp(-1, run.answer.len() as isize - 1);
        let phase = if pos < 1.0 {
            if run.rows * run.cols > 1 {
                if run.global {
                    trf("The picture is cut into {} tiles ({}×{}) plus a global view, each into patches", &[&run.tiles, &run.rows, &run.cols])
                } else {
                    trf("The picture is cut into {} tiles ({}×{}), each into patches", &[&run.tiles, &run.rows, &run.cols])
                }
            } else {
                tr("The picture is resized and cut into patches")
            }
        } else if pos < 2.0 {
            trf("Patches go up the vision tower; the connector folds them into {} image tokens", &[&run.image_tokens])
        } else if pos < LEAD as f32 {
            tr("The image tokens enter the token stream beside the question")
        } else if pos < (LEAD + run.answer.len()) as f32 {
            trf("Writing token {} of {}: arcs land on the picture cells it attended to most", &[&(k + 1), &run.answer.len()])
        } else {
            tr("Done: the whole answer, with where it looked on the picture")
        };
        ui.label(Rect::new(r.x, r.y, r.w, 18.0), &phase, 13.0, Font::Medium, c(INK));
        let body = r.pad(0.0, 26.0, 0.0, 0.0);
        let (left, right) = body.take_left(body.w * 0.42);
        // Picture with tiles, patches and (while writing) the heat of the current token.
        ui.canvas.fill_round_rect(left, 8.0, c(PANEL));
        let pr = draw_picture(ui, left.inset(12.0).pad(0.0, 0.0, 0.0, 24.0), run);
        draw_grid(ui, pr, run, pos.min(1.0));
        let mut targets = Vec::new();
        if k >= 0 {
            let att = run.look(Some(k as usize));
            targets = draw_heat(ui, pr, run, &att, 1.0, 3);
        } else if pos >= LEAD as f32 {
            targets = draw_heat(ui, pr, run, &run.look(None), 1.0, 0);
        }
        let caption = if k >= 0 {
            trf("token “{}”: {}% of its attention on the picture", &[&run.answer[k as usize].trim(), &format!("{:.0}", run.token_share.get(k as usize).copied().unwrap_or(0.0) * 100.0)])
        } else {
            trf("{}×{} px · {} image tokens", &[&run.size.1, &run.size.0, &run.image_tokens])
        };
        ui.label_center(Rect::new(left.x, left.bottom() - 26.0, left.w, 18.0), &caption, 10.0, Font::Mono, c(MUTED));
        // The way in.
        let right = right.pad(14.0, 0.0, 0.0, 0.0);
        let (pipe, stream) = right.take_top(56.0);
        draw_pipeline(ui, pipe, run, ((pos - 1.0) / 1.0).clamp(0.0, 1.0));
        let stream = stream.pad(0.0, 12.0, 0.0, 0.0);
        ui.canvas.fill_round_rect(stream, 8.0, c(PANEL));
        ui.label(Rect::new(stream.x + 10.0, stream.y + 4.0, stream.w - 20.0, 16.0), &tr("TOKEN STREAM · question text, image tokens, then the answer"), 9.5, Font::Bold, c(MUTED));
        let area = stream.inset(10.0).pad(0.0, 18.0, 0.0, 0.0);
        let entered = ((pos - 2.0).clamp(0.0, 1.0) * run.image_tokens as f32) as usize;
        let att = if k >= 0 { run.look(Some(k as usize)) } else { Vec::new() };
        let top = att.iter().cloned().fold(1e-9f32, f32::max);
        // Text chips flow; the image tokens make one block of small squares.
        let (mut x, mut y) = (area.x, area.y);
        let line_h = 22.0;
        let mut img_seen = 0usize;
        let chip = |ui: &mut Ui, x: &mut f32, y: &mut f32, text: &str, col: modeldive_ui::canvas::Color, strong: bool| -> Rect {
            let w = (ui.text_width(text, 10.0, Font::Mono) + 8.0).max(10.0);
            if *x + w > area.right() {
                *x = area.x;
                *y += line_h;
            }
            let cr = Rect::new(*x, *y, w, line_h - 4.0);
            if cr.bottom() <= area.bottom() {
                ui.canvas.fill_round_rect(cr, 4.0, col.with_alpha(if strong { 0.25 } else { 0.1 }));
                ui.label_center(cr, text, 10.0, Font::Mono, col);
            }
            *x += w + 2.0;
            cr
        };
        // Each run of image tokens is a band of small squares four high, inline with the text.
        let sq = 3.5;
        let pitch = sq + 1.0;
        let mut i = 0;
        while i < run.prompt.len() {
            let (piece, image) = &run.prompt[i];
            if !*image {
                i += 1;
                if !(piece.trim().is_empty() && piece.len() < 2) {
                    chip(ui, &mut x, &mut y, piece.trim(), c(INK), false);
                }
                continue;
            }
            let mut n = 0;
            while i + n < run.prompt.len() && run.prompt[i + n].1 {
                n += 1;
            }
            i += n;
            let mut left = n;
            while left > 0 {
                let mut cols = ((area.right() - x) / pitch).floor() as usize;
                if cols < 4 {
                    x = area.x;
                    y += line_h;
                    cols = ((area.right() - x) / pitch).floor() as usize;
                }
                let m = left.min(cols.max(1) * 4);
                for j in 0..m {
                    let t = img_seen + j;
                    if t >= entered || y + line_h > area.bottom() {
                        break;
                    }
                    let (cx, cy) = (x + (j / 4) as f32 * pitch, y + 1.0 + (j % 4) as f32 * pitch);
                    let v = att.get(t).map_or(0.0, |a| a / top);
                    let col = if k >= 0 { c(TEAL).mix(c(ORANGE), v.sqrt()) } else { c(TEAL) };
                    ui.canvas.fill_rect(Rect::new(cx, cy, sq, sq), col.with_alpha(0.9));
                }
                img_seen += m;
                left -= m;
                x += m.div_ceil(4) as f32 * pitch + 3.0;
            }
        }
        // The answer, token by token; arcs from the newest token to the picture.
        y += line_h + 4.0;
        x = area.x;
        let written = if pos < LEAD as f32 { 0 } else { (k + 1) as usize };
        let mut last = None;
        for (i, w) in run.answer.iter().take(written).enumerate() {
            let cr = chip(ui, &mut x, &mut y, if w.trim().is_empty() { "␣" } else { w.trim() }, c(GOLD), i + 1 == written);
            last = Some(cr);
        }
        if let (Some(cr), true) = (last, k >= 0) {
            for (tx, ty, v) in &targets {
                arc(ui, (cr.x + cr.w / 2.0, cr.y), (*tx, *ty), 60.0, 1.0 + 2.0 * v, c(ORANGE).with_alpha(0.5 + 0.5 * v));
            }
        }
        // Speeds of this run.
        let speed = trf("encode {} s · prefill {} s · {} tokens/s", &[&format!("{:.2}", run.encode_s), &format!("{:.2}", run.prefill_s), &format!("{:.1}", run.tps)]);
        ui.label_right(Rect::new(stream.x, stream.bottom() - 18.0, stream.w - 10.0, 14.0), &speed, 9.5, Font::Mono, c(MUTED));
    }

    fn draw_transport(&mut self, ui: &mut Ui, r: Rect, run: &VlmRun, pos: f32, len: usize) {
        use crate::components::playback::{transport, Event as Ev, Transport};
        let speeds: Vec<String> = SPEEDS.iter().map(|(n, _)| n.to_string()).collect();
        let shares = &run.token_share;
        let ticks = |i: usize| -> modeldive_ui::canvas::Color {
            if i < LEAD {
                c(GOLD)
            } else {
                c(TEAL).mix(c(ORANGE), shares.get(i - LEAD).copied().unwrap_or(0.0).clamp(0.0, 1.0))
            }
        };
        let tip = |i: usize| -> String {
            match i {
                0 => tr("tiles and patches"),
                1 => tr("vision tower and connector"),
                2 => tr("image tokens enter the stream"),
                _ => run.answer.get(i - LEAD).map(|w| trf("token “{}” · {}% on the picture", &[&w.trim(), &format!("{:.0}", shares.get(i - LEAD).copied().unwrap_or(0.0) * 100.0)])).unwrap_or_default(),
            }
        };
        let bar = Transport { playing: self.playing, position: pos, len, speeds: &speeds, speed: self.speed, start: true, ticks: Some(&ticks), segments: None, tip: Some(&tip), count: format!("{} / {}", pos.ceil() as usize, len), extra_w: 76.0, ink: c(INK), accent: c(ORANGE) };
        let (events, slot) = transport(ui, r, id("live-vlm-transport"), &bar);
        for e in events {
            match e {
                Ev::Start => self.pos = 0.0,
                Ev::Back => {
                    self.playing = false;
                    self.pos = (pos.ceil() - 1.0).max(0.0);
                }
                Ev::Toggle => {
                    if !self.playing && self.pos >= len as f32 {
                        self.pos = 0.0;
                    }
                    self.playing = !self.playing;
                }
                Ev::Next => {
                    self.playing = false;
                    self.pos = (pos.floor() + 1.0).min(len as f32);
                }
                Ev::Speed(k) => {
                    self.speed = k;
                    self.playing = true;
                }
                Ev::Seek(p) => {
                    self.playing = false;
                    self.pos = p.clamp(0.0, len as f32);
                }
            }
        }
        let rec = Rect::new(slot.x, slot.y + (slot.h - 22.0) / 2.0, slot.w, 22.0);
        let on = self.recording();
        ui.canvas.fill_round_rect(rec, 6.0, c(ORANGE).with_alpha(if on { 0.35 } else if ui.hover(rec) { 0.15 } else { 0.05 }));
        ui.label_center(rec, if on { "■ REC" } else { "● REC" }, 10.5, Font::Mono, c(if on { INK } else { ORANGE }));
        if ui.clicked(rec) {
            self.record_request = true;
            if !on {
                // A recording replays the run from the start.
                self.pos = 0.0;
                self.playing = true;
            }
        }
    }

    /// Record the stage: start/stop on request; a snapshot run (`MODELDIVE_RECORD`) stops by
    /// itself a moment after the replay ends.
    fn record(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, ended: bool) {
        #[cfg(target_os = "macos")]
        {
            let now = now_s();
            if std::mem::take(&mut self.record_request) {
                if let Some(rec) = self.recorder.take() {
                    match rec.finish() {
                        Ok(p) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Recording saved to {}", &[&p.display()])),
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                } else {
                    let half = ctx.settings.record_scale == 1;
                    let k = if half { 2.0 } else { 1.0 };
                    let (w, h) = ((r.w * ui.canvas.scale / k) as usize, (r.h * ui.canvas.scale / k) as usize);
                    let path = match std::env::var("MODELDIVE_RECORD") {
                        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
                        _ => std::path::PathBuf::from(&ctx.settings.record_folder).join(format!("ModelDive Live vision-language {}.mp4", crate::bench::now_string().replace(':', ".").replace(" UTC", ""))),
                    };
                    self.pos = 0.0;
                    self.playing = true;
                    self.finished_at = None;
                    match modeldive_ui::mac::video::Recorder::start(&path, w, h, ctx.settings.record_fps, half) {
                        Ok(rec) => self.recorder = Some(rec),
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                }
            }
            if ended && self.finished_at.is_none() {
                self.finished_at = Some(now);
            }
            if !ended {
                self.finished_at = None;
            }
            if let Some(rec) = self.recorder.as_mut() {
                rec.frame(ui.canvas, r, now);
                ui.state.animating = true;
                if std::env::var_os("MODELDIVE_RECORD").is_some() && self.finished_at.is_some_and(|t| now - t > 1.0) {
                    self.record_request = true;
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ui, ctx, r, ended);
            self.record_request = false;
        }
    }
}

// The headset scene (6k round two): the picture's image tokens as a grid of patches, the
// answer tokens in a row above, and for the answer token on stage its real attention to each patch.
impl LiveVlm {
    pub fn xr_scene(&self, model: &str) -> Option<crate::xr::scene::Scene> {
        use crate::xr::scene::{Edge, Node, Pick, Scene};
        let r = self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())?;
        let at = (self.pos.floor() as usize).saturating_sub(LEAD).min(r.answer.len().saturating_sub(1));
        let look = r.look(Some(at));
        let top = look.iter().cloned().fold(1e-9, f32::max);
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        for (i, rect) in r.shown_cells() {
            let v = look.get(i).copied().unwrap_or(0.0) / top;
            let (x, z) = ((rect[0] + rect[2]) * 0.5 - 0.5, (rect[1] + rect[3]) * 0.5 - 0.5);
            let (w, d) = ((rect[2] - rect[0]) * 0.45, (rect[3] - rect[1]) * 0.45);
            nodes.push(Node::cube(format!("p{i}"), "patch", [x * 0.8, 0.1 + 0.05 * v, z * 0.8], [w * 0.8, 0.004 + 0.03 * v, d * 0.8], [(60.0 + 195.0 * v) as u8, (90.0 + 100.0 * v) as u8, (200.0 - 120.0 * v) as u8]).pick(Pick { token: Some(i), ..Default::default() }).info(format!("{} {i} · {:.4} · rms {:.2}", tr("image token"), look.get(i).copied().unwrap_or(0.0), r.row_rms.get(i).copied().unwrap_or(0.0))));
        }
        let n = r.answer.len().max(2) as f32;
        for (k, a) in r.answer.iter().enumerate() {
            nodes.push(Node::sphere(format!("a{k}"), "token", [-0.6 + 1.2 * k as f32 / (n - 1.0), 0.7, 0.3], if k == at { 0.02 } else { 0.013 }, if k == at { [255, 210, 90] } else { [255, 170, 80] }).label(a.chars().take(20).collect::<String>()).info(format!("{} {:.0}%", tr("share on the picture"), r.token_share.get(k).copied().unwrap_or(0.0) * 100.0)));
        }
        let mut order: Vec<usize> = (0..look.len()).collect();
        order.sort_by(|a, b| look[*b].total_cmp(&look[*a]));
        for i in order.into_iter().take(12) {
            if nodes.iter().any(|n| n.id == format!("p{i}")) {
                edges.push(Edge::new(format!("lk{i}"), format!("a{at}"), format!("p{i}"), (look[i] / top).clamp(0.1, 1.0), [255, 120, 200]));
            }
        }
        nodes.push(Node::panel("P.share", [0.85, 0.7, 0.0], 0.36, 0.2).label(tr("Attention on the picture per layer")).bars(&r.share));
        Some(Scene { source: "Live".into(), style: "patches".into(), title: format!("{model} — {}", r.answer_text.chars().take(60).collect::<String>()), family: "vlm".into(), nodes, edges, timeline: Some((r.answer.len() + LEAD, (self.pos as usize).min(r.answer.len() + LEAD))) })
    }
}
