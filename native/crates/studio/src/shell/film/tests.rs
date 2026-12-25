//! What the film's buttons and its clock do. How it looks is checked in `tests/film.rs`.

use modeldive_ui::canvas::{Canvas, Rect};
use modeldive_ui::{Input, Key, Text, Theme, Ui, UiState};

use super::script::{Plan, CHAPTERS, LINES};
use super::*;

/// A film in a window that is drawn when a test asks for it.
struct Window {
    film: Film,
    canvas: Canvas,
    text: Text,
    state: UiState,
    theme: Theme,
    now: f64,
}

impl Window {
    fn new(w: usize, h: usize, dark: bool) -> Window {
        Window { film: Film::default(), canvas: Canvas::new(w, h, 1.0), text: Text::new(), state: UiState::default(), theme: if dark { Theme::dark() } else { Theme::light() }, now: 0.0 }
    }
    fn frame(&mut self, dt: f64, input: Input) -> bool {
        self.now += dt;
        let input = Input { time: self.now, ..input };
        self.state.animating = false;
        self.state.next_wake = None;
        self.text.next_frame();
        self.canvas.next_frame();
        let (w, h) = self.canvas.size();
        let mut ui = Ui { canvas: &mut self.canvas, text: &mut self.text, input: &input, theme: &self.theme, state: &mut self.state, blocked: None };
        let on = self.film.draw(&mut ui, Rect::new(0.0, 0.0, w, h));
        ui.finish();
        on
    }
    fn wait(&mut self, seconds: f64) {
        for _ in 0..(seconds * 60.0).round() as usize {
            self.frame(1.0 / 60.0, Input::default());
        }
    }
    fn key(&mut self, k: Key) {
        self.frame(1.0 / 60.0, Input { keys: vec![k], ..Default::default() });
    }
    fn letter(&mut self, s: &str) {
        self.frame(1.0 / 60.0, Input { text: s.into(), ..Default::default() });
    }
}

#[test]
fn it_pauses_goes_on_jumps_and_ends() {
    let mut win = Window::new(680, 500, true);
    win.film.play();
    win.wait(3.0);
    let t = win.film.seconds();
    assert!((2.8..3.1).contains(&t), "{t}");
    win.letter(" ");
    let held = win.film.seconds();
    win.wait(1.0);
    assert!(win.film.paused && win.film.seconds() == held);
    assert!(!win.state.animating, "a paused film must not keep drawing");
    win.letter(" ");
    win.wait(1.0);
    assert!((win.film.seconds() - held - 1.0).abs() < 0.06, "{} {held}", win.film.seconds());
    win.key(Key::Right);
    assert_eq!(win.film.chapter(), 1);
    win.key(Key::Right);
    win.key(Key::Left);
    assert_eq!(win.film.chapter(), 1, "back from the first moment of a chapter goes to the one before");
    win.wait(2.0);
    win.key(Key::Left);
    assert_eq!(win.film.chapter(), 1, "back from inside a chapter goes to its start");
    win.letter("m");
    win.letter("c");
    assert!(win.film.muted && !win.film.captions);
    // To the end: it closes by itself.
    for _ in 0..CHAPTERS.len() {
        win.key(Key::Right);
    }
    let left = win.film.length() - win.film.seconds();
    win.wait(left as f64 + 0.8);
    assert!(!win.film.active);
}

#[test]
fn escape_and_the_skip_button_end_it() {
    let mut win = Window::new(680, 500, false);
    win.film.play();
    win.wait(0.1);
    win.key(Key::Escape);
    assert!(!win.film.is_opaque(), "it starts to leave at once");
    assert!(matches!(win.film.out, Output::Silent) && win.film.prep.is_none());
    win.wait(0.6);
    assert!(!win.film.active);
    win.film.play();
    win.wait(0.1);
    let skip = win.state.a11y.iter().chain(win.state.a11y_tree.iter()).find(|n| n.label == "Skip").map(|n| n.rect).expect("a Skip button for screen readers");
    win.frame(0.02, Input { mouse: (skip.x + skip.w * 0.5, skip.y + skip.h * 0.5), pressed: true, ..Default::default() });
    win.wait(0.6);
    assert!(!win.film.active);
}

#[test]
fn with_less_motion_it_rests_between_pictures() {
    let mut win = Window::new(680, 500, true);
    win.state.reduced_motion = true;
    win.film.play();
    win.wait(1.5);
    let first = win.canvas.row(250).to_vec();
    win.wait(1.0);
    assert!(!win.state.animating && win.state.next_wake.is_some());
    assert_eq!(first, win.canvas.row(250), "a calm picture stands still");
    // Every beat has a settled picture before it ends.
    let show = Show::new(Plan::silent());
    let stills = show.stills();
    assert_eq!(stills.len(), LINES.len() + 10);
    assert!(stills.iter().all(|s| s.0 < s.1) && stills.windows(2).all(|w| w[0].1 <= w[1].0));
}

#[test]
fn a_voice_that_comes_late_joins_at_the_next_line() {
    let mut win = Window::new(680, 500, true);
    win.film.play();
    win.wait(1.0);
    let plan = Plan::new(&[4.0; 19]);
    win.film.late = Some(Box::new((Track { plan: plan.clone(), pcm: Default::default(), voice: narration::Voice::System, file: None }, None)));
    win.wait(1.0);
    assert!(win.film.late.is_some());
    let end = win.film.show.as_ref().unwrap().plan.beats[0].end;
    win.wait((end - win.film.seconds()) as f64 + 0.05);
    assert!(win.film.late.is_none());
    assert_eq!(win.film.length(), plan.total);
    assert_eq!(plan.beat_at(win.film.seconds()), 1);
}

/// Opens the real sound output, silenced: `cargo test film_sound -- --ignored`.
#[test]
#[ignore]
fn film_sound_and_picture_stay_together_muted() {
    let texts: Vec<String> = LINES.iter().map(|l| l.text.to_string()).collect();
    let track = narration::make("en", &texts, &std::sync::atomic::AtomicBool::new(false), false);
    let player = Player::open(track.pcm.clone()).expect("a sound output");
    player.mute(true);
    let mut win = Window::new(680, 500, true);
    win.film.play();
    win.film.muted = true;
    win.film.join(track, Some(player));
    let real = |win: &mut Window, seconds: f64| {
        let begin = std::time::Instant::now();
        let base = win.now;
        while begin.elapsed().as_secs_f64() < seconds {
            let dt = base + begin.elapsed().as_secs_f64() - win.now;
            win.frame(dt, Input::default());
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
    };
    let apart = |win: &Window| match &win.film.out {
        Output::Player(p) => p.position() as f32 - win.film.seconds(),
        _ => panic!("no player"),
    };
    real(&mut win, 2.0);
    println!("apart after 2 s: {:.3} s", apart(&win));
    assert!(apart(&win).abs() < 0.05);
    win.film.toggle_pause();
    real(&mut win, 0.7);
    win.film.toggle_pause();
    real(&mut win, 1.5);
    println!("apart after a pause: {:.3} s", apart(&win));
    assert!(apart(&win).abs() < 0.05);
    let to = win.film.show.as_ref().unwrap().plan.chapter_start(5);
    win.film.seek(to);
    real(&mut win, 1.5);
    println!("apart after a jump: {:.3} s", apart(&win));
    assert!(apart(&win).abs() < 0.05);
    win.key(Key::Escape);
    std::thread::sleep(std::time::Duration::from_millis(1200));
    assert_eq!(modeldive_ui::audio::open_devices(), 0, "the sound is closed");
}

#[test]
fn it_plays_once_between_the_logo_and_the_setup() {
    let mut studio = crate::Studio::new(None);
    studio.in_snapshot = true;
    studio.ctx.settings.onboarding_done = false;
    studio.ctx.settings.film_seen = false;
    let _env = crate::shell::tour::first_run_env(None);
    studio.prepare_desktop_launch();
    let mut state = UiState::default();
    let mut go = |studio: &mut crate::Studio, at: &[(f64, Option<Key>)]| {
        let inputs: Vec<Input> = at.iter().map(|(t, k)| Input { time: *t, keys: k.iter().copied().collect(), ..Default::default() }).collect();
        modeldive_ui::render_offscreen_with(studio, 1000.0, 700.0, 1.0, true, &inputs, &mut state);
    };
    go(&mut studio, &[(0.0, None), (1.0, None)]);
    assert!(studio.intro.active && !studio.film.active);
    go(&mut studio, &[(2.1, None), (3.0, None), (3.1, None)]);
    assert!(!studio.intro.active && studio.film.active && !studio.onboarding.open, "the film follows the logo");
    assert!(studio.ctx.settings.film_seen, "seen from its first moment");
    go(&mut studio, &[(3.2, Some(Key::Escape))]);
    assert!(!studio.film.is_opaque());
    // A key pressed while it leaves does nothing to the setup behind it.
    go(&mut studio, &[(3.3, Some(Key::Escape)), (3.4, None), (4.0, None)]);
    assert!(!studio.film.active && studio.onboarding.open, "the setup follows the film");
    // The next launch goes without it, and the setting is kept.
    let kept = crate::settings::Settings::from_json(studio.ctx.settings.to_json());
    assert!(kept.film_seen);
    let mut again = crate::Studio::new(None);
    again.in_snapshot = true;
    again.ctx.settings.onboarding_done = false;
    again.ctx.settings.film_seen = true;
    again.prepare_desktop_launch();
    go(&mut again, &[(0.0, None), (2.1, None), (3.0, None)]);
    assert!(!again.film.active && again.onboarding.open);
}
