//! The film as a file (`modeldive film`): every frame drawn off screen at an exact moment, with
//! the same sound the app plays. An MP4 with sound on macOS; elsewhere numbered PNG pictures and
//! a WAV, ready for any video tool.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{App, Input, Ui};

use super::script::{Plan, LINES};
use super::{adpcm, narration, Film};
use crate::lang::tr;

pub struct Options {
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub dark: bool,
    pub captions: bool,
    /// Use the operating system's voice when the language has no recordings. Off, there is
    /// music only.
    pub system_voice: bool,
    /// Only this stretch of the film, in seconds.
    pub from: f32,
    pub to: f32,
}

/// Calls `each` with every drawn frame.
struct Reel<'a> {
    film: Film,
    times: Vec<f32>,
    n: usize,
    each: &'a mut dyn FnMut(usize, f32, &modeldive_ui::canvas::Canvas),
}

impl App for Reel<'_> {
    fn frame(&mut self, ui: &mut Ui) {
        let (w, h) = ui.canvas.size();
        ui.state.rtl = crate::lang::rtl();
        let t = self.times[self.n.min(self.times.len() - 1)];
        self.film.hold(t);
        self.film.draw(ui, Rect::new(0.0, 0.0, w, h));
        (self.each)(self.n, t, ui.canvas);
        self.n += 1;
    }
    fn title(&self) -> String {
        String::new()
    }
}

/// Draw the film at `times`, `width` × `height` pixels, `scale` pixels to a point.
#[allow(clippy::too_many_arguments)]
pub fn draw(plan: Option<Plan>, times: Vec<f32>, width: usize, height: usize, scale: f32, dark: bool, captions: bool, bare: bool, each: &mut dyn FnMut(usize, f32, &modeldive_ui::canvas::Canvas)) {
    if times.is_empty() {
        return;
    }
    let mut film = Film::default();
    film.freeze_at(0.0);
    film.captions = captions;
    film.bare = bare;
    if let Some(p) = plan {
        film.set_plan(p);
    }
    let inputs = vec![Input::default(); times.len()];
    let mut reel = Reel { film, times, n: 0, each };
    modeldive_ui::render_offscreen(&mut reel, width as f32 / scale, height as f32 / scale, scale, dark, &inputs);
}

/// What was written, how many frames, and how long the film is.
pub struct Done {
    pub files: Vec<PathBuf>,
    pub frames: usize,
    pub seconds: f32,
    pub voice: narration::Voice,
}

pub fn export(out: &Path, o: &Options) -> Result<Done, String> {
    let texts: Vec<String> = LINES.iter().map(|l| tr(l.text)).collect();
    let track = narration::make(crate::lang::code(), &texts, &AtomicBool::new(false), o.system_voice);
    let to = o.to.min(track.plan.total);
    let from = o.from.clamp(0.0, to);
    let count = (((to - from) * o.fps as f32).floor() as usize).max(1);
    let times: Vec<f32> = (0..count).map(|i| from + i as f32 / o.fps as f32).collect();
    let rate = track.pcm.rate as f32;
    let all = &track.pcm.samples;
    let sound = &all[((from * rate) as usize * 2).min(all.len())..((to * rate) as usize * 2).min(all.len())];
    // As in a window about 720 points high, whatever the number of pixels.
    let scale = (o.width.min(o.height) as f32 / 720.0).max(0.5);
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let files = write(out, o, track.plan.clone(), times, scale, sound, track.pcm.rate)?;
    Ok(Done { files, frames: count, seconds: to - from, voice: track.voice })
}

#[cfg(target_os = "macos")]
fn write(out: &Path, o: &Options, plan: Plan, times: Vec<f32>, scale: f32, sound: &[i16], rate: u32) -> Result<Vec<PathBuf>, String> {
    let (w, h) = (o.width & !1, o.height & !1);
    let mut rec = modeldive_ui::mac::video::Recorder::start_with_sound(out, w, h, o.fps, rate)?;
    let (mut sent, mut failed) = (0usize, None);
    let chunk = rate as usize / 5 * 2;
    let count = times.len();
    draw(Some(plan), times, w, h, scale, o.dark, o.captions, true, &mut |n, _, canvas| {
        if failed.is_some() {
            return;
        }
        // The writer wants sound and picture side by side: keep the sound a second ahead.
        let ahead = (((n as f64 / o.fps as f64 + 1.0) * rate as f64) as usize * 2).min(sound.len());
        let before = rec.frames;
        let area = Rect::new(0.0, 0.0, w as f32 / canvas.scale, h as f32 / canvas.scale);
        let begin = std::time::Instant::now();
        while rec.frames == before {
            while sent < ahead {
                let end = (sent + chunk).min(sound.len());
                if !rec.sound(&sound[sent..end]) {
                    break;
                }
                sent = end;
            }
            if sent == sound.len() {
                rec.end_sound();
            }
            rec.frame(canvas, area, n as f64 / o.fps as f64);
            if rec.frames == before {
                if begin.elapsed().as_secs() > 30 {
                    failed = Some(format!("The video writer stopped at frame {n} of {count}."));
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    });
    if let Some(e) = failed {
        return Err(e);
    }
    let begin = std::time::Instant::now();
    while sent < sound.len() && begin.elapsed().as_secs() < 10 {
        let end = (sent + chunk).min(sound.len());
        if rec.sound(&sound[sent..end]) {
            sent = end;
        } else {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    // The short wait of `finish` on the main thread is for the window; here we wait for the end.
    let path = std::thread::scope(|s| {
        struct Carry(modeldive_ui::mac::video::Recorder);
        // SAFETY: the recorder is moved to one other thread, and only used there.
        unsafe impl Send for Carry {}
        impl Carry {
            fn finish(self) -> Result<PathBuf, String> {
                self.0.finish()
            }
        }
        let carry = Carry(rec);
        s.spawn(move || carry.finish()).join().unwrap_or_else(|_| Err("The video could not be finished.".into()))
    })?;
    Ok(vec![path])
}

#[cfg(not(target_os = "macos"))]
fn write(out: &Path, o: &Options, plan: Plan, times: Vec<f32>, scale: f32, sound: &[i16], rate: u32) -> Result<Vec<PathBuf>, String> {
    let dir = out.with_extension("frames");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut failed = None;
    draw(Some(plan), times, o.width, o.height, scale, o.dark, o.captions, true, &mut |n, _, canvas| {
        if failed.is_none() {
            failed = std::fs::write(dir.join(format!("{n:05}.png")), modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h)).err();
        }
    });
    if let Some(e) = failed {
        return Err(e.to_string());
    }
    let wav = out.with_extension("wav");
    std::fs::write(&wav, adpcm::wav(sound, 2, rate)).map_err(|e| e.to_string())?;
    Ok(vec![dir, wav])
}

/// One picture with a small frame for every `every` seconds, `across` in a row.
pub fn sheet(out: &Path, o: &Options, every: f32, across: usize, bare: bool) -> Result<usize, String> {
    let texts: Vec<String> = LINES.iter().map(|l| tr(l.text)).collect();
    // The timing of the recorded voice when there is one, so the sheet shows the real film.
    let plan = match narration::recorded(crate::lang::code()) {
        Some(c) => Plan::new(&c.iter().map(adpcm::Clip::seconds).collect::<Vec<_>>()),
        None => Plan::new(&LINES.iter().zip(&texts).map(|(l, t)| super::script::said_silently(l, t)).collect::<Vec<_>>()),
    };
    let to = o.to.min(plan.total);
    let times: Vec<f32> = std::iter::successors(Some(o.from), |t| Some(t + every)).take_while(|t| *t < to).collect();
    let (count, gap) = (times.len(), 8usize);
    let rows = count.div_ceil(across.max(1));
    let (sw, sh) = (across * (o.width + gap) + gap, rows * (o.height + gap) + gap);
    let mut px = vec![0xFF80_8080u32; sw * sh];
    // Small pictures of a window of normal size.
    let scale = (o.width.min(o.height) as f32 / 720.0).max(0.4);
    draw(Some(plan), times, o.width, o.height, scale, o.dark, o.captions, bare, &mut |n, _, canvas| {
        let (x0, y0) = (gap + (n % across) * (o.width + gap), gap + (n / across) * (o.height + gap));
        for y in 0..o.height.min(canvas.h) {
            let w = o.width.min(canvas.w);
            px[(y0 + y) * sw + x0..(y0 + y) * sw + x0 + w].copy_from_slice(&canvas.row(y)[..w]);
        }
    });
    std::fs::write(out, modeldive_ui::png::encode(&px, sw, sh)).map_err(|e| e.to_string())?;
    Ok(count)
}
