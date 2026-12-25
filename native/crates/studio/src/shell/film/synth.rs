//! The film's music and sound effects, made from scratch: a warm pad, a low bass, light plucks,
//! a soft pulse, a rush of air into every chapter and a gentle hit as it opens. The music follows
//! the plan, so it always changes with the picture. Everything is worked out from the plan alone:
//! the same plan gives the same sound.

use super::adpcm::Clip;
use super::script::{cues, Plan, Shot, LINES};

pub const RATE: u32 = 44_100;
const SR: f32 = RATE as f32;
/// No sample is ever louder than this (1 is the most a file can hold).
pub const CEILING: f32 = 0.89;

/// Chords as notes (MIDI numbers): the bass, then the pad from low to high.
type Chord = [u8; 6];
const D: Chord = [38, 50, 57, 62, 64, 66];
const BM: Chord = [35, 50, 54, 57, 62, 66];
const G: Chord = [31, 50, 55, 59, 62, 66];
const A: Chord = [33, 49, 52, 57, 62, 64];
const EM: Chord = [40, 52, 55, 59, 62, 66];
const FSM: Chord = [42, 49, 54, 57, 61, 64];

/// What each chapter plays: its chords, and how much pluck and pulse.
const SCORE: [(&[Chord], f32, f32); 10] = [
    (&[BM, G], 0.0, 0.0),
    (&[D, G, BM], 0.55, 0.0),
    (&[D, A, BM, G], 0.7, 0.55),
    (&[EM, G, A], 0.6, 0.7),
    (&[D, A, BM, G], 1.0, 0.9),
    (&[BM, FSM, G], 0.75, 0.25),
    (&[D, FSM, BM, G], 1.0, 0.95),
    (&[EM, A, D], 0.7, 0.55),
    (&[G, D, EM, A], 0.6, 0.35),
    (&[D, G, BM, A], 0.8, 0.6),
];

fn hz(note: f32) -> f32 {
    440.0 * 2f32.powf((note - 69.0) / 12.0)
}

struct Rng(u32);
impl Rng {
    /// Noise, -1 to 1.
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// One turn of a wave, read between its points.
struct Table(Vec<f32>);
impl Table {
    const N: usize = 2048;
    fn new(harmonics: &[f32]) -> Table {
        let top: f32 = harmonics.iter().map(|h| h.abs()).sum();
        Table(
            (0..=Self::N)
                .map(|i| {
                    let x = i as f32 / Self::N as f32 * std::f32::consts::TAU;
                    harmonics.iter().enumerate().map(|(k, h)| h * (x * (k + 1) as f32).sin()).sum::<f32>() / top
                })
                .collect(),
        )
    }
    #[inline]
    fn at(&self, phase: f32) -> f32 {
        let x = phase * Self::N as f32;
        let i = (x as usize).min(Self::N - 1);
        self.0[i] + (self.0[i + 1] - self.0[i]) * (x - i as f32)
    }
}

/// Two channels being added to.
struct Bus {
    l: Vec<f32>,
    r: Vec<f32>,
}

impl Bus {
    fn new(n: usize) -> Bus {
        Bus { l: vec![0.0; n], r: vec![0.0; n] }
    }

    /// Add a sound that starts at `at` seconds and lasts `len`: `f` gives its value by its own
    /// time, and `pan` is 0 (left) to 1 (right).
    fn add(&mut self, at: f32, len: f32, pan: f32, mut f: impl FnMut(f32) -> f32) {
        let from = (at.max(0.0) * SR) as usize;
        let to = (((at + len).max(0.0) * SR) as usize).min(self.l.len());
        let (gl, gr) = ((pan * 1.5708).cos(), (pan * 1.5708).sin());
        for i in from..to {
            let v = f(i as f32 / SR - at);
            self.l[i] += v * gl;
            self.r[i] += v * gr;
        }
    }
}

/// Up in `a` seconds, down in the last `r` of `len`, with soft corners.
fn swell(t: f32, len: f32, a: f32, r: f32) -> f32 {
    let k = (t / a).min((len - t) / r).clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k)
}

fn pad(dry: &mut Bus, wave: &Table, chord: &Chord, at: f32, len: f32, level: f32) {
    let len = len + 1.4;
    for (i, &n) in chord[1..].iter().enumerate() {
        for side in 0..2 {
            // Two slightly different copies, one to each side, drift against each other.
            let f = hz(n as f32 + if side == 0 { -0.045 } else { 0.045 }) / SR;
            let mut phase = (i as f32 * 0.37 + side as f32 * 0.5).fract();
            let g = level * [0.9, 1.0, 0.9, 0.75, 0.62][i];
            dry.add(at, len, if side == 0 { 0.22 } else { 0.78 }, |t| {
                phase += f;
                if phase >= 1.0 {
                    phase -= 1.0;
                }
                wave.at(phase) * g * swell(t, len, 1.1, 1.5)
            });
        }
    }
}

fn bass(dry: &mut Bus, note: u8, at: f32, len: f32, level: f32) {
    let f = hz(note as f32 + 12.0) * std::f32::consts::TAU;
    let len = len + 0.3;
    dry.add(at, len, 0.5, |t| {
        let x = t * f;
        ((x * 0.5).sin() * 0.8 + x.sin() * 0.35) * level * swell(t, len, 0.12, 0.5)
    });
}

/// A small, glassy string: bright at first, then round.
fn pluck(bus: &mut Bus, send: &mut Bus, note: f32, at: f32, pan: f32, level: f32) {
    let f = hz(note) * std::f32::consts::TAU;
    let tone = move |t: f32| {
        let env = (-t * 5.2).exp() * (t * 400.0).min(1.0);
        let bright = (-t * 16.0).exp();
        ((t * f + bright * 0.9 * (t * f * 2.0).sin()).sin() + bright * 0.25 * (t * f * 3.0).sin()) * env
    };
    bus.add(at, 1.1, pan, |t| tone(t) * level);
    send.add(at, 1.1, 1.0 - pan, |t| tone(t) * level * 0.7);
    // Two quiet echoes on the other side.
    bus.add(at + 0.31, 0.9, 1.0 - pan, |t| tone(t) * level * 0.28);
    bus.add(at + 0.62, 0.8, pan, |t| tone(t) * level * 0.12);
}

fn bell(bus: &mut Bus, send: &mut Bus, note: f32, at: f32, pan: f32, level: f32) {
    let f = hz(note) * std::f32::consts::TAU;
    let tone = move |t: f32| ((t * f).sin() * (-t * 2.4).exp() + 0.4 * (t * f * 2.76).sin() * (-t * 6.0).exp() + 0.18 * (t * f * 5.4).sin() * (-t * 11.0).exp()) * (t * 300.0).min(1.0);
    bus.add(at, 2.4, pan, |t| tone(t) * level);
    send.add(at, 2.4, 1.0 - pan, |t| tone(t) * level);
}

fn thump(bus: &mut Bus, at: f32, level: f32) {
    let mut phase = 0.0f32;
    bus.add(at, 0.42, 0.5, |t| {
        phase += (47.0 + 62.0 * (-t * 34.0).exp()) / SR;
        (phase * std::f32::consts::TAU).sin() * (-t * 9.5).exp() * (t * 500.0).min(1.0) * level
    });
}

/// Air rushing by: noise through a filter that opens until `peak` and closes after it.
fn whoosh(bus: &mut Bus, send: &mut Bus, rng: &mut Rng, peak: f32, before: f32, after: f32, level: f32) {
    let len = before + after;
    for side in 0..2 {
        let (mut low, mut band) = (0.0f32, 0.0f32);
        let mut noise = Rng(rng.0 ^ (side as u32 * 7919 + 1));
        let mut run = |t: f32| {
            let k = if t < before { (t / before).powi(3) } else { (1.0 - (t - before) / after).clamp(0.0, 1.0).powi(2) };
            let f = (std::f32::consts::PI * (260.0 + 2100.0 * k) / SR).sin() * 2.0;
            low += f * band;
            let high = noise.next() - low - 0.9 * band;
            band += f * high;
            band * k * level
        };
        let pan = side as f32;
        bus.add(peak - before, len, pan, &mut run);
        send.add(peak - before, len, pan, |t| run(t) * 0.5);
    }
    rng.next();
}

/// A room: eight ringing delays and four smearing ones for each ear.
fn reverb(send: &Bus, out: &mut Bus, level: f32) {
    const COMBS: [usize; 8] = [1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116];
    const SMEAR: [usize; 4] = [225, 556, 441, 341];
    let n = send.l.len();
    // Both ears take a little of the other side.
    let ear = |own: &[f32], other: &[f32], target: &mut [f32], offset: usize| {
        let mut lines: Vec<(Vec<f32>, usize, f32)> = COMBS.iter().map(|&c| (vec![0.0; (c + offset) * 3 / 2], 0, 0.0)).collect();
        let mut smear: Vec<(Vec<f32>, usize)> = SMEAR.iter().map(|&c| (vec![0.0; c + offset], 0)).collect();
        for i in 0..n {
            let x = (own[i] * 0.8 + other[i] * 0.2) * 0.05;
            let mut sum = 0.0;
            for (buf, at, damp) in &mut lines {
                let y = buf[*at];
                *damp = y * 0.72 + *damp * 0.28;
                buf[*at] = x + *damp * 0.86;
                *at = if *at + 1 == buf.len() { 0 } else { *at + 1 };
                sum += y;
            }
            for (buf, at) in &mut smear {
                let y = buf[*at];
                let v = sum + y * 0.5;
                buf[*at] = v;
                sum = y - v * 0.5;
                *at = if *at + 1 == buf.len() { 0 } else { *at + 1 };
            }
            target[i] += sum * level;
        }
    };
    std::thread::scope(|s| {
        let (l, r) = (&mut out.l, &mut out.r);
        s.spawn(move || ear(&send.l, &send.r, l, 0));
        ear(&send.r, &send.l, r, 23);
    });
}

/// How far into each shot its own small events fall, 0 to 1 (the picture uses the same).
pub fn chosen_at() -> f32 {
    0.74
}
/// When the logo locks into place, in seconds from the start of the last beat.
pub const LOGO_LOCK: f32 = 1.45;

/// The whole soundtrack: music and effects for `plan`, with the `voice` clips (one per line, or
/// none) on top and the music lowered under them. Interleaved stereo at `RATE`.
pub fn soundtrack(plan: &Plan, voice: &[Clip]) -> Vec<i16> {
    let tail = 0.6;
    let n = ((plan.total + tail) * SR) as usize;
    let mut dry = Bus::new(n);
    let mut send = Bus::new(n);
    let mut rng = Rng(0x9E37_79B9);
    let warm = Table::new(&[1.0, 0.42, 0.24, 0.11, 0.07, 0.035, 0.02]);
    let logo = plan.beats[LINES.len() - 1];
    let lock = logo.start + LOGO_LOCK;

    for (c, &(chords, pluck_level, pulse_level)) in SCORE.iter().enumerate() {
        let (from, mut to) = (plan.chapter_start(c), plan.chapter_end(c));
        if c == SCORE.len() - 1 {
            to = lock;
        }
        // Whole bars of about 3.2 seconds, stretched a little so the chapter ends on a bar.
        let bars = ((to - from) / 3.2).round().max(1.0) as usize;
        let bar = (to - from) / bars as f32;
        for b in 0..bars {
            let at = from + b as f32 * bar;
            let chord = &chords[b % chords.len()];
            pad(&mut dry, &warm, chord, at - 0.25, bar, 0.075);
            pad(&mut send, &warm, chord, at - 0.25, bar, 0.05);
            bass(&mut dry, chord[0], at, bar, 0.16 + 0.05 * pulse_level);
            let eighth = bar / 8.0;
            if pluck_level > 0.0 {
                const PATTERN: [usize; 8] = [1, 3, 5, 4, 2, 5, 3, 4];
                for (k, &p) in PATTERN.iter().enumerate() {
                    // Thinner where the chapter is quiet.
                    if pluck_level < 0.65 && k % 2 == 1 {
                        continue;
                    }
                    let accent = if k == 0 { 1.0 } else { 0.62 + 0.14 * ((k * 5 + b * 3) % 3) as f32 };
                    let note = chord[p] as f32 + 12.0;
                    pluck(&mut dry, &mut send, note, at + k as f32 * eighth, 0.25 + 0.5 * ((k * 3 + b) % 8) as f32 / 7.0, 0.075 * pluck_level * accent);
                }
            }
            if pulse_level > 0.0 {
                for k in 0..4 {
                    thump(&mut dry, at + k as f32 * eighth * 2.0, 0.2 * pulse_level * if k % 2 == 0 { 1.0 } else { 0.7 });
                    // A breath of air between the beats.
                    let mut air = 0.0f32;
                    let mut noise = Rng(rng.0 ^ (k as u32 + 1));
                    dry.add(at + (k as f32 * 2.0 + 1.0) * eighth, 0.09, 0.62, |t| {
                        let v = noise.next();
                        let out = v - air;
                        air = v;
                        out * (-t * 60.0).exp() * 0.012 * pulse_level
                    });
                }
                rng.next();
            }
        }
        if c > 0 {
            whoosh(&mut dry, &mut send, &mut rng, from + 0.05, 1.1, 0.7, 0.085);
            thump(&mut dry, from, 0.34);
            let root = chords[0][0] as f32;
            bell(&mut dry, &mut send, root + 48.0, from, 0.4, 0.05);
            bell(&mut dry, &mut send, root + 55.0, from + 0.03, 0.62, 0.035);
        }
    }

    // Small sounds for small events, on the picture's own cues.
    let beat = |shot: Shot| LINES.iter().position(|l| l.shot == shot).map(|i| (plan.beats[i], LINES[i].text)).unwrap_or((logo, ""));
    let (tokens, _) = beat(Shot::Tokens);
    for k in 0..5 {
        pluck(&mut dry, &mut send, [74.0, 78.0, 81.0, 83.0, 86.0][k], tokens.start + (tokens.end - tokens.start) * (0.52 + 0.045 * k as f32), 0.2 + 0.15 * k as f32, 0.06);
    }
    let (next, _) = beat(Shot::NextWord);
    let chosen = next.start + (next.end - next.start) * chosen_at();
    bell(&mut dry, &mut send, 86.0, chosen, 0.5, 0.075);
    bell(&mut dry, &mut send, 90.0, chosen + 0.09, 0.6, 0.05);
    let (headset, _) = beat(Shot::Headset);
    whoosh(&mut dry, &mut send, &mut rng, headset.start + (headset.end - headset.start) * 0.52, 1.3, 0.9, 0.1);
    for shot in [Shot::Kinds, Shot::Change] {
        let (b, text) = beat(shot);
        for (k, at) in cues(&crate::lang::tr(text), 6).into_iter().enumerate().skip(1) {
            whoosh(&mut dry, &mut send, &mut rng, b.say + b.said * at, 0.35, 0.3, 0.035);
            pluck(&mut dry, &mut send, [74.0, 78.0, 81.0, 85.0, 86.0, 90.0][k % 6], b.say + b.said * at, 0.5, 0.05);
        }
    }

    // The logo: everything gathers, then one wide, warm chord that rings out.
    whoosh(&mut dry, &mut send, &mut rng, lock, 1.4, 1.1, 0.12);
    thump(&mut dry, lock, 0.55);
    let ring = plan.total + tail - lock;
    pad(&mut dry, &warm, &D, lock - 0.12, ring - 1.4, 0.11);
    pad(&mut send, &warm, &D, lock - 0.12, ring - 1.4, 0.09);
    bass(&mut dry, D[0], lock, ring - 0.6, 0.22);
    for (k, note) in [74.0, 81.0, 86.0, 90.0, 93.0].into_iter().enumerate() {
        bell(&mut dry, &mut send, note, lock + k as f32 * 0.085, 0.25 + 0.12 * k as f32, 0.06);
    }

    reverb(&send, &mut dry, 1.0);
    drop(send);

    // The voice, all lines at one loudness.
    let mut speech = vec![0.0f32; if voice.is_empty() { 0 } else { n }];
    for (clip, b) in voice.iter().zip(&plan.beats) {
        let clip = super::adpcm::resample(clip, RATE);
        let loud: Vec<f32> = clip.samples.iter().copied().filter(|v| v.abs() > 0.01).collect();
        if loud.is_empty() {
            continue;
        }
        let rms = (loud.iter().map(|v| v * v).sum::<f32>() / loud.len() as f32).sqrt();
        let peak = loud.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let gain = (0.17 / rms).min(0.8 / peak);
        let from = (b.say * SR) as usize;
        let len = clip.samples.len();
        for (i, v) in clip.samples.iter().enumerate() {
            let Some(out) = speech.get_mut(from + i) else { break };
            // Clips may begin or end mid-breath: a few milliseconds of fade hides the cut.
            let edge = (i.min(len - 1 - i) as f32 / 220.0).min(1.0);
            *out += v * gain * edge;
        }
    }

    // Lower the music under speech (quickly down, slowly back), fade the ends, and keep the
    // loudest peaks round instead of cutting them.
    let speaking: Vec<(f32, f32)> = if voice.is_empty() { Vec::new() } else { plan.beats.iter().map(|b| (b.say - 0.18, b.say + b.said + 0.05)).collect() };
    let (mut duck, mut at) = (1.0f32, 0usize);
    let (mut hp_l, mut hp_r) = ((0.0f32, 0.0f32), (0.0f32, 0.0f32));
    let total = n as f32 / SR;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / SR;
        while at < speaking.len() && t > speaking[at].1 {
            at += 1;
        }
        let under = at < speaking.len() && t >= speaking[at].0;
        let (goal, speed) = if under { (0.44, 1.0 / (0.09 * SR)) } else { (1.0, 1.0 / (0.45 * SR)) };
        duck += (goal - duck) * speed;
        let ends = (t / 1.2).min(1.0) * ((total - t) / 1.6).clamp(0.0, 1.0);
        let v = speech.get(i).copied().unwrap_or(0.0);
        for (x, hp) in [(dry.l[i], &mut hp_l), (dry.r[i], &mut hp_r)] {
            // Take out what is too low to hear (below 25 Hz).
            hp.1 = 0.9965 * (hp.1 + x - hp.0);
            hp.0 = x;
            out.push(soft(hp.1 * 1.25 * duck * ends + v));
        }
    }
    out.into_iter().map(|v| (v * 32767.0) as i16).collect()
}

/// Straight up to 0.6, then bending so it never passes `CEILING`.
fn soft(v: f32) -> f32 {
    let a = v.abs();
    if a <= 0.6 {
        v
    } else {
        (0.6 + (CEILING - 0.6) * ((a - 0.6) / (CEILING - 0.6)).tanh()).copysign(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_music_is_bounded_present_and_the_same_every_time() {
        let plan = Plan::silent();
        let a = soundtrack(&plan, &[]);
        assert_eq!(a.len(), ((plan.total + 0.6) * SR) as usize * 2);
        let top = a.iter().map(|v| (*v as i32).abs()).max().unwrap();
        assert!(top <= (CEILING * 32768.0) as i32, "{top}");
        assert!(top > 8000, "{top}");
        // No second is silent, no step between samples is a click, and it is centred on zero.
        for (s, sec) in a.chunks(RATE as usize * 2).enumerate().skip(1).take(plan.total as usize - 3) {
            let rms = (sec.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / sec.len() as f64).sqrt();
            assert!(rms > 120.0, "second {s}: {rms}");
        }
        let jump = a.chunks_exact(2).map(|f| f[0] as i32).collect::<Vec<_>>().windows(2).map(|w| (w[1] - w[0]).abs()).max().unwrap();
        assert!(jump < 9000, "{jump}");
        let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 30.0, "{mean}");
        assert_eq!(a, soundtrack(&plan, &[]));
    }

    #[test]
    fn speech_sits_on_top_without_clipping() {
        let clip = Clip { rate: 22_050, samples: (0..22_050 * 2).map(|i| (i as f32 * 0.05).sin() * 0.95).collect() };
        let plan = Plan::new(&[2.0; LINES.len()]);
        let with = soundtrack(&plan, &vec![clip; LINES.len()]);
        assert!(with.iter().all(|v| (*v as i32).abs() <= (CEILING * 32768.0) as i32));
        let rms = |a: f32, b: f32| {
            let s = &with[(a * SR) as usize * 2..(b * SR) as usize * 2];
            (s.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt()
        };
        let b = plan.beats[4];
        assert!(rms(b.say + 0.2, b.say + 1.8) > 3500.0);
    }
}
