//! The introduction film from start to end: every second of it, in both themes, in a small, a
//! normal and a tall window, in three languages. No words may touch or be cut.

use modeldive_studio::lang;
use modeldive_studio::shell::film::script::{Plan, LINES};
use modeldive_studio::shell::film::Film;
use modeldive_ui::canvas::{Canvas, Rect};
use modeldive_ui::{Input, Text, Theme, Ui, UiState};

fn draw(film: &mut Film, canvas: &mut Canvas, text: &mut Text, state: &mut UiState, theme: &Theme) {
    let input = Input::default();
    text.next_frame();
    canvas.next_frame();
    let (w, h) = canvas.size();
    let mut ui = Ui { canvas, text, input: &input, theme, state, blocked: None };
    film.draw(&mut ui, Rect::new(0.0, 0.0, w, h));
    ui.finish();
}

#[test]
fn every_second_is_drawn_and_no_words_touch() {
    let mut bad = Vec::new();
    for code in ["en", "ar", "de"] {
        lang::set(code);
        for (w, h) in [(680usize, 500usize), (1440, 900), (720, 1300)] {
            for dark in [true, false] {
                let theme = if dark { Theme::dark() } else { Theme::light() };
                let (mut canvas, mut text, mut state) = (Canvas::new(w, h, 1.0), Text::new(), UiState::default());
                state.rtl = lang::rtl();
                let mut film = Film::default();
                film.freeze_at(0.0);
                let end = Plan::silent().total;
                let mut t = if dark { 0.0 } else { 0.125 };
                while t < end {
                    film.hold(t);
                    draw(&mut film, &mut canvas, &mut text, &mut state, &theme);
                    let what = format!("{code} {w}x{h} dark={dark} at {t}");
                    let row = canvas.row(h / 2);
                    assert!(row.iter().any(|p| p != &row[0]), "{what}: empty");
                    let words = &film.words.placed;
                    for (i, (r, s)) in words.iter().enumerate() {
                        if r.x < -0.5 || r.y < -0.5 || r.right() > w as f32 + 0.5 || r.bottom() > h as f32 + 0.5 {
                            bad.push(format!("{what}: \"{s}\" is cut: {r:?}"));
                        }
                        for (q, o) in &words[i + 1..] {
                            let both = r.intersect(q);
                            if both.w > 1.5 && both.h > 3.0 {
                                bad.push(format!("{what}: \"{s}\" {r:?} lies over \"{o}\" {q:?}"));
                            }
                        }
                    }
                    t += 0.25;
                }
            }
        }
    }
    lang::set("en");
    assert!(bad.is_empty(), "{} places:\n{}", bad.len(), bad.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
}

/// `cargo test --release --test film cost -- --ignored --nocapture`: the time a frame takes in a
/// 1440 x 900 window at twice the pixels.
#[test]
#[ignore]
fn cost_of_a_frame() {
    let theme = Theme::dark();
    let (mut canvas, mut text, mut state) = (Canvas::new(2880, 1800, 2.0), Text::new(), UiState::default());
    let mut film = Film::default();
    film.freeze_at(0.0);
    let plan = Plan::silent();
    let mut all = Vec::new();
    for (l, b) in LINES.iter().zip(&plan.beats) {
        let mut ms = Vec::new();
        let mut t = b.start;
        while t < b.end {
            film.hold(t);
            let begin = std::time::Instant::now();
            draw(&mut film, &mut canvas, &mut text, &mut state, &theme);
            ms.push(begin.elapsed().as_secs_f64() * 1000.0);
            t += 1.0 / 30.0;
        }
        ms.sort_by(f64::total_cmp);
        println!("{:?}: median {:.1} ms, 95% {:.1} ms, worst {:.1} ms", l.shot, ms[ms.len() / 2], ms[ms.len() * 95 / 100], ms[ms.len() - 1]);
        all.extend(ms);
    }
    all.sort_by(f64::total_cmp);
    println!("all: median {:.1} ms, 95% {:.1} ms", all[all.len() / 2], all[all.len() * 95 / 100]);
}
