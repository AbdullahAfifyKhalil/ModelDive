//! Where the film's voice comes from, and the finished soundtrack.
//!
//! In order: recordings that are part of the program (`assets/film/voice/<language>/NN.adpcm`, NN
//! counted from 01 in the order of `LINES`), then the voice of the operating system in the
//! language of the interface, written to files and never played directly, so that it can be mixed
//! with the music. With neither, the film has music and captions. All of this happens on a
//! background thread; the finished sound is kept as one WAV in the cache folder.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_ui::audio::{Pcm, Player};

use super::adpcm::{self, Clip};
use super::script::{said_silently, six, Plan, LINES, LIST_STEP};
use super::synth;
use crate::lang::tr;

include!(concat!(env!("OUT_DIR"), "/film_voice.rs"));

/// Raised when the sound itself changes, so that old files in the cache are not used.
const VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Voice {
    Recorded,
    System,
    None,
}

/// The film's timing and its sound.
pub struct Track {
    pub plan: Plan,
    pub pcm: Pcm,
    pub voice: Voice,
    /// The WAV in the cache, for players that need a file.
    pub file: Option<PathBuf>,
}

/// A soundtrack being made. Dropping it stops the work.
pub struct Prep {
    rx: Receiver<(Track, Option<Player>)>,
    stop: Arc<AtomicBool>,
}

impl Prep {
    pub fn poll(&self) -> Option<(Track, Option<Player>)> {
        self.rx.try_recv().ok()
    }
}

impl Drop for Prep {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Recordings in `lang`, if every line has one that can be read.
pub fn recorded(lang: &str) -> Option<Vec<Clip>> {
    let clips: Vec<Clip> = (0..LINES.len()).map_while(|i| CLIPS.iter().find(|c| c.0 == lang && c.1 == i + 1).and_then(|c| adpcm::read(c.2).ok())).collect();
    (clips.len() == LINES.len()).then_some(clips)
}

/// Make the soundtrack in the background, and open the sound output for it when `play`.
pub fn prepare(play: bool) -> Prep {
    let (tx, rx) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let halt = stop.clone();
    let lang = crate::lang::code().to_string();
    let texts: Vec<String> = LINES.iter().map(|l| tr(l.text)).collect();
    let _ = std::thread::Builder::new().name("film-sound".into()).spawn(move || {
        let track = make(&lang, &texts, &halt, true);
        if halt.load(Ordering::Relaxed) {
            return;
        }
        let player = if play { Player::open(track.pcm.clone()) } else { None };
        // If the film was closed meanwhile, `send` fails and the player closes here.
        let _ = tx.send((track, player));
    });
    Prep { rx, stop }
}

fn hash(parts: &[String]) -> u64 {
    parts.iter().flat_map(|p| p.bytes().chain([0])).fold(0xcbf2_9ce4_8422_2325, |h: u64, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn folder() -> PathBuf {
    crate::settings::dir().join("cache").join("film")
}

/// The soundtrack for `lang`, from the cache or made now.
pub fn make(lang: &str, texts: &[String], stop: &AtomicBool, system: bool) -> Track {
    let clips = recorded(lang);
    let speaker = if clips.is_none() && system && !cfg!(test) { system_voice(lang) } else { None };
    let kind = match (&clips, &speaker) {
        (Some(_), _) => Voice::Recorded,
        (None, Some(_)) => Voice::System,
        _ => Voice::None,
    };
    let mut key = vec![format!("{VERSION} {kind:?} {lang} {speaker:?} {}", CLIPS.iter().filter(|c| c.0 == lang).map(|c| c.2.len()).sum::<usize>())];
    key.extend(texts.iter().cloned());
    let name = format!("{:016x}", hash(&key));
    let file = folder().join(format!("{name}.wav"));
    let times = folder().join(format!("{name}.txt"));
    if !cfg!(test) {
        if let Some(t) = cached(&file, &times, kind) {
            return t;
        }
    }
    let clips = clips.or_else(|| speaker.as_ref().and_then(|v| speak(v, lang, texts, stop)));
    let kind = if clips.is_some() { kind } else { Voice::None };
    let spoken: Vec<f32> = match &clips {
        Some(c) => c.iter().map(Clip::seconds).collect(),
        None => LINES.iter().zip(texts).map(|(l, t)| said_silently(l, t)).collect(),
    };
    let plan = Plan::new(&spoken);
    if stop.load(Ordering::Relaxed) {
        return Track { plan, pcm: Pcm::default(), voice: kind, file: None };
    }
    let samples = synth::soundtrack(&plan, clips.as_deref().unwrap_or(&[]));
    // Nothing is kept when the voice was expected and failed, so that it is tried again.
    let keep = !cfg!(test) && (clips.is_some() || speaker.is_none());
    let mut saved = None;
    if keep && std::fs::create_dir_all(folder()).is_ok() {
        // One soundtrack is enough; it is about 18 MB.
        for old in std::fs::read_dir(folder()).into_iter().flatten().flatten() {
            let _ = std::fs::remove_file(old.path());
        }
        let list = spoken.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("\n");
        if modeldive_core::map::atomic_write(&file, &adpcm::wav(&samples, 2, synth::RATE)).is_ok() && modeldive_core::map::atomic_write(&times, list.as_bytes()).is_ok() {
            saved = Some(file);
        }
    }
    Track { plan, pcm: Pcm { rate: synth::RATE, samples: Arc::new(samples) }, voice: kind, file: saved }
}

fn cached(file: &Path, times: &Path, voice: Voice) -> Option<Track> {
    let spoken: Vec<f32> = std::fs::read_to_string(times).ok()?.lines().filter_map(|l| l.parse().ok()).collect();
    if spoken.len() != LINES.len() {
        return None;
    }
    let plan = Plan::new(&spoken);
    let bytes = std::fs::read(file).ok()?;
    let samples: Vec<i16> = bytes.get(44..)?.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    // A file cut short is made again.
    if samples.len() / 2 < (plan.total * synth::RATE as f32) as usize {
        return None;
    }
    Some(Track { plan, pcm: Pcm { rate: synth::RATE, samples: Arc::new(samples) }, voice, file: Some(file.to_path_buf()) })
}

/// The operating system's voice for `lang`, if there is one that can write to a file.
fn system_voice(lang: &str) -> Option<String> {
    if crate::voice::is_dry() {
        return None;
    }
    if cfg!(target_os = "macos") {
        crate::voice::read_voices(lang).into_iter().next().map(|v| v.0)
    } else if cfg!(windows) {
        Some(lang.to_string())
    } else {
        ["espeak-ng", "espeak"].into_iter().find(|p| crate::voice::have(p)).map(str::to_string)
    }
}

/// The command that says the text in `text` into the WAV file `out`.
fn command(voice: &str, lang: &str, text: &str, text_file: &Path, out: &Path) -> Command {
    if cfg!(target_os = "macos") {
        let mut c = Command::new("say");
        c.args(["-v", voice, "-r", "168", "--file-format=WAVE", "--data-format=LEI16@22050", "-o"]).arg(out).arg("--").arg(text);
        c
    } else if cfg!(windows) {
        // Everything goes through the environment and a file, never into the script's own text.
        let script = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
            $v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $env:MODELDIVE_SAY_LANG } | Select-Object -First 1; \
            if (-not $v) { exit 3 }; $s.SelectVoice($v.VoiceInfo.Name); $s.SetOutputToWaveFile($env:MODELDIVE_SAY_OUT); \
            $s.Speak((Get-Content -Raw -Encoding UTF8 -LiteralPath $env:MODELDIVE_SAY_FILE)); $s.Dispose()";
        let mut c = Command::new("powershell");
        c.env("MODELDIVE_SAY_LANG", lang).env("MODELDIVE_SAY_OUT", out).env("MODELDIVE_SAY_FILE", text_file);
        c.args(["-NoProfile", "-NonInteractive", "-Command", script]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000);
        }
        c
    } else {
        let mut c = Command::new(voice);
        c.args(["-v", lang, "-s", "150", "-w"]).arg(out).arg("--").arg(text);
        c
    }
}

/// Every line said by the system voice, three at a time. None when any of them fails.
fn speak(voice: &str, lang: &str, texts: &[String], stop: &AtomicBool) -> Option<Vec<Clip>> {
    static RUN: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("modeldive-film-{}-{}", std::process::id(), RUN.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).ok()?;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let clips: Mutex<Vec<Option<Clip>>> = Mutex::new(vec![None; texts.len()]);
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= texts.len() || failed.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    return;
                }
                let (out, text_file) = (dir.join(format!("{i}.wav")), dir.join(format!("{i}.txt")));
                let say = |text: &str| {
                    std::fs::write(&text_file, text).ok()?;
                    run(command(voice, lang, text, &text_file, &out), stop)?;
                    Some(trim(adpcm::read(&std::fs::read(&out).ok()?).ok()?)).filter(|c| c.seconds() > 0.15)
                };
                let clip = match six(&texts[i]).filter(|_| LINES[i].is_list()) {
                    Some(parts) => parts.iter().map(|p| say(p)).collect::<Option<Vec<_>>>().map(steps),
                    None => say(&texts[i]),
                };
                match clip {
                    Some(c) => clips.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(c),
                    None => failed.store(true, Ordering::Relaxed),
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
    clips.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().collect()
}

/// The things of a list one after another at even steps, so that each gets its own picture.
pub fn steps(parts: Vec<Clip>) -> Clip {
    let Some(rate) = parts.first().map(|c| c.rate) else { return Clip { rate: 24_000, samples: Vec::new() } };
    // The last one may take a little longer; `script::list_step` finds the same step again.
    let last = parts.last().map_or(0.0, Clip::seconds);
    let most = parts[..parts.len() - 1].iter().map(Clip::seconds).fold(0.0, f32::max) + 0.2;
    let usual = most <= LIST_STEP && last < LIST_STEP + 0.95;
    let step = if usual { LIST_STEP } else { most.max(last).max(LIST_STEP + 0.2) };
    let step = (step * rate as f32) as usize;
    let long = parts.last().map_or(0, |c| c.samples.len()).max(step);
    let mut samples = vec![0.0; step * (parts.len() - 1) + long];
    for (i, c) in parts.iter().enumerate() {
        samples[i * step..][..c.samples.len()].copy_from_slice(&c.samples);
    }
    Clip { rate, samples }
}

/// Run to the end, or end it when the film was closed or it takes far too long.
fn run(mut c: Command, stop: &AtomicBool) -> Option<()> {
    let mut child = c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()?;
    let begin = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return s.success().then_some(()),
            Ok(None) if !stop.load(Ordering::Relaxed) && begin.elapsed() < Duration::from_secs(20) => std::thread::sleep(Duration::from_millis(15)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Without the silence before and after, and as loud as every other line.
pub fn trim(c: Clip) -> Clip {
    let peak = c.samples.iter().fold(0.0f32, |a, s| a.max(s.abs()));
    if peak < 0.01 {
        return Clip { rate: c.rate, samples: Vec::new() };
    }
    let loud = |s: &f32| s.abs() > peak * 0.02;
    let a = c.samples.iter().position(loud).unwrap_or(0);
    let b = c.samples.iter().rposition(loud).map_or(0, |i| i + 1);
    let pad = (c.rate / 50) as usize;
    let part = &c.samples[a.saturating_sub(pad)..(b + pad).min(c.samples.len())];
    Clip { rate: c.rate, samples: part.iter().map(|s| s * 0.8 / peak).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_loses_its_silence_and_gets_the_same_loudness() {
        let mut s = vec![0.0; 8000];
        s.extend((0..8000).map(|i| (i as f32 * 0.2).sin() * 0.3));
        s.extend(vec![0.0; 8000]);
        let c = trim(Clip { rate: 8000, samples: s });
        assert!((c.seconds() - 1.04).abs() < 0.01, "{}", c.seconds());
        assert!((c.samples.iter().fold(0.0f32, |a, v| a.max(v.abs())) - 0.8).abs() < 1e-3);
        assert!(trim(Clip { rate: 8000, samples: vec![0.0; 99] }).samples.is_empty());
    }

    #[test]
    fn the_things_of_a_list_start_at_even_steps() {
        let c = steps((1..=6).map(|i| Clip { rate: 1000, samples: vec![i as f32; 200 * i] }).collect());
        assert_eq!(c.samples.len(), 9000);
        for i in 0..6 {
            assert_eq!(c.samples[i * 1500], i as f32 + 1.0);
        }
        for lengths in [[1000, 1000, 1000, 1000, 1000, 1900], [2100, 900, 900, 900, 900, 900], [900, 900, 900, 900, 900, 2900]] {
            let c = steps(lengths.iter().enumerate().map(|(i, n)| Clip { rate: 1000, samples: vec![i as f32 + 1.0; *n] }).collect());
            let step = super::super::script::list_step(c.seconds());
            assert!((1..6).all(|i| c.samples[(i as f32 * step * 1000.0) as usize + 2] == i as f32 + 1.0), "{lengths:?} {step}");
        }
    }

    #[test]
    fn recordings_are_whole_or_not_used() {
        // Every language with clips has one for each line; a half-finished set would be silent.
        let mut langs: Vec<&str> = CLIPS.iter().map(|c| c.0).collect();
        langs.sort_unstable();
        langs.dedup();
        for l in langs {
            assert!(recorded(l).is_some(), "the recordings for {l} are not complete or cannot be read");
        }
        assert!(recorded("xx").is_none());
    }

    #[test]
    fn a_stopped_soundtrack_is_not_finished() {
        let texts: Vec<String> = LINES.iter().map(|l| l.text.to_string()).collect();
        let t = make("xx", &texts, &AtomicBool::new(true), false);
        assert!(t.pcm.samples.is_empty() && t.voice == Voice::None);
    }
}
