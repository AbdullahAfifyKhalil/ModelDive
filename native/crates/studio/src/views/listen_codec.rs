//! The Listen view for EnCodec on its own: a clip is encoded to tokens (one row per codebook of
//! the residual vector quantiser, one column per frame), decoded back, and compared with the
//! original — the waveforms on top of each other, the token grid, and how the reconstruction
//! error falls as more codebooks are kept (the bitrate each one costs).

use std::sync::Arc;

use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_core::{obj, Json};
use modeldive_engine::encodec::Encodec;
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{Font, Ui};

use super::media::{c, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};

pub struct Coded {
    pub original: Vec<f32>,
    pub decoded: Vec<f32>,
    pub codes: Vec<Vec<usize>>,
    /// (codebooks kept, SNR in dB) for 1..=K.
    pub snr: Vec<(usize, f64)>,
    pub seconds: f64,
}

enum Ev {
    Done(Box<Coded>),
    Failed(String),
}

#[derive(Default)]
pub struct ListenCodec {
    stream: Option<Stream<Ev>>,
    pub coded: Option<Box<Coded>>,
    grid: Option<(usize, usize, Vec<u32>)>,
    /// The model's numbers, kept from the last frame for `data()`.
    info: Option<(u32, usize, usize, f64)>,
}

/// Signal-to-noise ratio of a reconstruction, in dB.
pub fn snr_db(original: &[f32], decoded: &[f32]) -> f64 {
    let n = original.len().min(decoded.len());
    let num: f64 = original[..n].iter().zip(&decoded[..n]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = original[..n].iter().map(|a| (*a as f64).powi(2)).sum::<f64>().max(1e-12);
    10.0 * (den / num.max(1e-12)).log10()
}

/// Encode, decode with every number of codebooks, measure.
pub fn code(model: &Encodec, samples: &[f32], mut on: impl FnMut(usize, usize)) -> Result<Coded, String> {
    let t0 = std::time::Instant::now();
    let enc = model.encode(samples, None);
    let k = enc.codes.len();
    let mut snr = Vec::new();
    let mut decoded = Vec::new();
    for keep in 1..=k {
        modeldive_engine::stop::check().map_err(|e| e.to_string())?;
        let d = model.decode(&enc.codes[..keep], enc.scale);
        snr.push((keep, snr_db(samples, &d)));
        on(keep, k);
        if keep == k {
            decoded = d;
        }
    }
    Ok(Coded { original: samples.to_vec(), decoded, codes: enc.codes, snr, seconds: t0.elapsed().as_secs_f64() })
}

impl ListenCodec {
    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn stop(&self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
    }

    pub fn start(&mut self, model: Arc<Encodec>, path: &str) {
        self.stop();
        self.coded = None;
        self.grid = None;
        let path = std::path::PathBuf::from(path);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.05, tr("Decoding the audio"));
                    let samples = match modeldive_engine::audio::load_rate(&path, model.sampling_rate) {
                        Ok(s) => s,
                        Err(e) => {
                            send(Ev::Failed(e.to_string()));
                            return;
                        }
                    };
                    let r = code(&model, &samples, |k, n| p.set(0.1 + 0.85 * k as f32 / n.max(1) as f32, trf("Decoding with {} of {} codebooks", &[&k, &n])));
                    send(match r {
                        Ok(c) => Ev::Done(Box::new(c)),
                        Err(e) => Ev::Failed(e),
                    });
                },
                Ev::Failed,
            )
            .named(&tr("Listen")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Done(c) => self.coded = Some(c),
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn data(&self) -> Json {
        let mut j = obj! { "running" => self.stream.is_some() };
        if let Some((rate, k, size, fps)) = self.info {
            j.insert("sample_rate", rate as i64);
            j.insert("codebooks", k);
            j.insert("codebook_size", size);
            j.insert("frames_per_second", fps);
        }
        if let Some(c) = &self.coded {
            j.insert("frames", c.codes.first().map_or(0, Vec::len));
            j.insert("codes", Json::Array(c.codes.iter().map(|r| Json::from(r.clone())).collect()));
            j.insert("snr_db_by_codebooks", Json::Array(c.snr.iter().map(|(k, s)| obj! { "codebooks" => *k, "snr_db" => *s }).collect()));
            j.insert("seconds", c.seconds);
        }
        j
    }

    pub fn context(&self) -> String {
        let Some(c) = &self.coded else { return String::new() };
        let s: Vec<String> = c.snr.iter().map(|(k, v)| format!("{k} codebooks {v:.1} dB")).collect();
        format!("EnCodec round trip: {} frames × {} codebooks; reconstruction SNR: {}. ", c.codes.first().map_or(0, Vec::len), c.codes.len(), s.join(", "))
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: &Encodec) {
        self.pump(ctx);
        let fps = model.sampling_rate as f32 / model.hop.max(1) as f32;
        self.info = Some((model.sampling_rate, model.quantizers(), model.codebook_size, fps as f64));
        let bits = (model.codebook_size.max(2) as f32).log2();
        let co = self.coded.as_deref();
        let items = [
            (mark("Model"), format!("EnCodec · {} kHz", model.sampling_rate / 1000)),
            (mark("Codebooks"), format!("{} × {}", model.quantizers(), model.codebook_size)),
            (mark("Frame rate"), format!("{fps:.0}")),
            (mark("Bitrate"), format!("{:.1} kbps", fps * bits * model.quantizers() as f32 / 1000.0)),
            ("SNR", co.and_then(|c| c.snr.last()).map(|s| format!("{:.1} dB", s.1)).unwrap_or("—".into())),
            (mark("Took"), co.map(|c| format!("{:.0} ms", c.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● encoding") } else if co.is_none() { mark("ready") } else { mark("done") };
        let inner = stage(ui, r, &items, &tr(status), self.stream.is_some());
        ui.state.animating |= self.stream.is_some();
        let Some(co) = co else {
            let a = panel(ui, inner, &tr("TOKENS · one row per codebook, one column per frame"));
            ui.label_center(a, &tr("choose a recording and press Listen: it is encoded to tokens and decoded back"), 12.0, Font::Mono, c(MUTED));
            return;
        };
        let (wave_r, rest) = inner.take_top(inner.h * 0.3);
        let a = panel(ui, wave_r, &tr("WAVEFORM · original (blue) and decoded from the tokens (orange)"));
        let n = co.original.len().max(1);
        let cols = (a.w as usize).max(1);
        let mid = a.y + a.h / 2.0;
        let peak = co.original.iter().chain(&co.decoded).fold(1e-6f32, |m, v| m.max(v.abs()));
        for (wave, col) in [(&co.original, c(BLUE).with_alpha(0.6)), (&co.decoded, c(ORANGE).with_alpha(0.55))] {
            for x in 0..cols {
                let (s0, s1) = (x * n / cols, ((x + 1) * n / cols).clamp(x * n / cols + 1, n));
                if s0 >= wave.len() {
                    break;
                }
                let (lo, hi) = wave[s0..s1.min(wave.len())].iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
                ui.canvas.fill_rect(Rect::new(a.x + x as f32, mid - hi / peak * a.h / 2.0, 1.0, ((hi - lo) / peak * a.h / 2.0).clamp(1.0, a.h.max(1.0))), col);
            }
        }
        let (grid_r, err_r) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.55);
        let a = panel(ui, grid_r, &trf("TOKENS · {} codebooks × {} frames · each codebook codes what the ones above left over", &[&co.codes.len(), &co.codes.first().map_or(0, Vec::len)]));
        if self.grid.is_none() {
            let k = co.codes.len();
            let f = co.codes.first().map_or(0, Vec::len).max(1);
            let mut img = vec![pixel(c(0x0d0f16)); k * f];
            for (cb, row) in co.codes.iter().enumerate() {
                for (t, &tok) in row.iter().enumerate() {
                    let h = (tok as f32 * 0.618_034).fract();
                    img[cb * f + t] = pixel(c(BLUE).mix(c(GOLD), h).mix(c(PINK), (h * 3.0).fract() * 0.4));
                }
            }
            self.grid = Some((f, k, img));
        }
        if let Some((f, k, img)) = &self.grid {
            let (labels, g) = a.take_left(30.0);
            let rh = (g.h / *k as f32).min(30.0);
            ui.canvas.draw_image(img, *f, *k, Rect::new(g.x, g.y, g.w, rh * *k as f32), false);
            for cb in 0..*k {
                ui.label(Rect::new(labels.x, g.y + cb as f32 * rh, 28.0, rh), &format!("k{cb}"), 9.5, Font::Mono, c(if cb == 0 { GOLD } else { MUTED }));
            }
            if ui.hover(Rect::new(g.x, g.y, g.w, rh * *k as f32)) {
                let (mx, my) = ui.input.mouse;
                let t = (((mx - g.x) / g.w) * *f as f32) as usize;
                let cb = ((my - g.y) / rh) as usize;
                if let Some(tok) = co.codes.get(cb).and_then(|r| r.get(t)) {
                    ui.tip_here(trf("codebook {} · frame {} ({} s) · token {}", &[&cb, &t, &format!("{:.2}", t as f32 / fps), tok]));
                }
            }
        }
        let a = panel(ui, err_r.pad(0.0, 6.0, 0.0, 0.0), &tr("RECONSTRUCTION · signal-to-noise ratio keeping the first k codebooks"));
        let top = co.snr.iter().map(|s| s.1).fold(1.0f64, f64::max);
        let bw = a.w / co.snr.len().max(1) as f32;
        for (i, (k, s)) in co.snr.iter().enumerate() {
            let hgt = ((s.max(0.0) / top) as f32 * (a.h - 30.0)).max(1.0);
            let x = a.x + i as f32 * bw;
            ui.canvas.fill_rect(Rect::new(x + 3.0, a.bottom() - 16.0 - hgt, (bw - 6.0).max(1.0), hgt), c(if i + 1 == co.snr.len() { ORANGE } else { TEAL }).with_alpha(0.8));
            ui.label_center(Rect::new(x, a.bottom() - 30.0 - hgt, bw, 14.0), &format!("{s:.1}"), 9.0, Font::Mono, c(INK));
            ui.label_center(Rect::new(x, a.bottom() - 14.0, bw, 14.0), &trf("{} · {} kbps", &[k, &format!("{:.1}", fps * bits * *k as f32 / 1000.0)]), 8.5, Font::Mono, c(MUTED));
        }
    }
}
