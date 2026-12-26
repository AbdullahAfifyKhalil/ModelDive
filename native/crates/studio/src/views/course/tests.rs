use super::player::Step;
use super::*;
use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

/// The lessons to draw: all, or those of the chapters in MODELDIVE_CHAPTERS (while writing some).
fn picked() -> Vec<&'static Lesson> {
    let only: Option<Vec<usize>> = std::env::var("MODELDIVE_CHAPTERS").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect());
    all().filter(|l| only.as_ref().is_none_or(|v| v.contains(&l.chapter))).collect()
}

/// Draws steps of lessons without the shell.
struct Bench {
    canvas: Canvas,
    text: Text,
    state: UiState,
    theme: Theme,
    settings: Settings,
}

impl Bench {
    fn new(w: usize, h: usize, dark: bool, rtl: bool) -> Bench {
        let state = UiState { rtl, ..Default::default() };
        Bench { canvas: Canvas::new(w, h, 1.0), text: Text::new(), state, theme: if dark { Theme::dark() } else { Theme::light() }, settings: Settings::default() }
    }
    /// One still picture of a step, `t` seconds in.
    fn shot(&mut self, l: &'static Lesson, step: usize, t: f32, stretch: f32, answer: Option<usize>, r: Rect) -> Player {
        let mut p = Player::new(l, None, false);
        p.go(step);
        p.t = t;
        p.playing = false;
        p.stretch = stretch;
        p.answer = answer;
        let input = Input { time: 100.0, ..Default::default() };
        let mut ui = Ui { canvas: &mut self.canvas, text: &mut self.text, input: &input, theme: &self.theme, state: &mut self.state, blocked: None };
        p.draw(&mut ui, &mut self.settings, 0, r);
        p
    }
}

/// Texts of a picture that touch each other or leave the sheet.
fn clashes(p: &Player) -> Vec<String> {
    let mut out = Vec::new();
    let b = p.bounds;
    for (i, (r, s)) in p.boxes.iter().enumerate() {
        if r.x < b.x - 4.0 || r.right() > b.right() + 4.0 || r.y < b.y - 5.0 || r.bottom() > b.bottom() + 7.0 {
            out.push(format!("outside: {s:?} {r:?} in {b:?}"));
        }
        for (q, u) in &p.boxes[i + 1..] {
            let w = r.right().min(q.right()) - r.x.max(q.x);
            let h = r.bottom().min(q.bottom()) - r.y.max(q.y);
            if w > 1.5 && h > 1.5 {
                out.push(format!("{s:?} on {u:?}"));
            }
        }
    }
    out
}

/// The stage of a 680 × 500 and of a 1400 × 900 window.
const ROOMS: [(usize, usize); 2] = [(456, 350), (1136, 750)];

#[test]
fn no_text_touches_another_in_any_scene() {
    let mut bad = Vec::new();
    for (w, h) in ROOMS {
        for (dark, rtl) in [(true, false), (false, true)] {
            let mut b = Bench::new(w, h, dark, rtl);
            let r = Rect::new(0.0, 0.0, w as f32, h as f32);
            for l in picked() {
                for step in 0..=l.say.len() {
                    for (t, stretch) in [(1.2, 1.0), (3.1, 1.0), (6.0, 1.2), (13.0, 1.2)] {
                        let p = b.shot(l, step, t, stretch, None, r);
                        for c in clashes(&p) {
                            bad.push(format!("{} step {} t {t} ({w}×{h}, ×{stretch}): {c}", l.id, step + 1));
                        }
                        if step == l.say.len() {
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} clashes:\n{}", bad.len(), bad.iter().take(220).cloned().collect::<Vec<_>>().join("\n"));
}

/// Every value of the sliders gives a picture without clashes too.
#[test]
fn trying_things_never_breaks_the_picture() {
    let mut bad = Vec::new();
    let mut b = Bench::new(456, 350, true, false);
    let r = Rect::new(0.0, 0.0, 456.0, 350.0);
    for l in picked() {
        for i in 0..24u32 {
            let mut p = Player::new(l, None, false);
            p.go(l.say.len());
            p.playing = false;
            for k in 0..4 {
                p.hand[k] = match i { 0 => -1e4, 1 => 1e4, _ => (stage::hash01(i, k as u32) - 0.3) * [2.0, 12.0, 100.0, 700.0][(i % 4) as usize] };
            }
            let input = Input { time: 100.0, ..Default::default() };
            let mut ui = Ui { canvas: &mut b.canvas, text: &mut b.text, input: &input, theme: &b.theme, state: &mut b.state, blocked: None };
            p.draw(&mut ui, &mut b.settings, 0, r);
            for c in clashes(&p) {
                bad.push(format!("{} {:?}: {c}", l.id, p.hand));
            }
        }
    }
    assert!(bad.is_empty(), "{} clashes:\n{}", bad.len(), bad.iter().take(120).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn lessons_are_whole() {
    let mut ids = std::collections::HashSet::new();
    let studio_views = crate::views::all();
    assert_eq!(all().count(), BOOKS.iter().map(|b| b.len()).sum::<usize>(), "a chapter is in no level, or in two");
    for l in all() {
        assert!(ids.insert(l.id), "{} twice", l.id);
        assert!(done_id(l).len() <= 48 && done_id(l).chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
        assert!(l.chapter < CHAPTERS.len() && l.say.len() >= 3 && !l.task.is_empty());
        assert_eq!(l.chapter == MATHS, l.work.is_some(), "{}", l.id);
        let v = studio_views.iter().find(|v| v.name() == l.view).unwrap_or_else(|| panic!("{}: no view {}", l.id, l.view));
        if l.model {
            assert!(v.applies(ModelKind::TextGeneration), "{}: {} is not for the demo model", l.id, l.view);
        } else {
            assert!(v.works_without_model(), "{}: {} needs a model", l.id, l.view);
        }
        for s in l.say.iter().chain([&l.task, &l.title]) {
            assert!(!s.contains('—') && !s.contains('!'), "{}: {s}", l.id);
        }
        if let Some(q) = &l.quiz {
            assert!(q.right < 3);
            let set: std::collections::HashSet<_> = q.answers.iter().map(|a| a.0).collect();
            assert_eq!(set.len(), 3, "{}", l.id);
            assert!(q.answers.iter().all(|a| !a.0.is_empty() && !a.1.is_empty()));
        } else {
            assert_eq!(l.chapter, MATHS);
        }
    }
    for l in all().filter(|l| l.view == "Algorithms") {
        let r = runs(l.id).unwrap_or_else(|| panic!("{}: which algorithm", l.id));
        assert!(crate::algos::lookup(r.1).is_some(), "no algorithm {}", r.1);
    }
    for i in 0..CHAPTERS.len() {
        assert!(all().any(|l| l.chapter == i), "{}", CHAPTERS[i]);
    }
    // The right answer is not always in the same place.
    for k in 0..3 {
        assert!(all().filter(|l| l.quiz.as_ref().is_some_and(|q| q.right == k)).count() >= 10);
    }
}

#[test]
fn every_idea_has_a_lesson_and_every_view_can_ask() {
    for id in crate::foundations::IDS {
        assert!(FOUNDATIONS.iter().any(|l| l.id == id), "no lesson for {id}");
    }
    assert_eq!(FOUNDATIONS.len(), crate::foundations::IDS.len());
    let views: Vec<_> = crate::views::all().iter().map(|v| v.name()).collect();
    for (view, ids) in crate::components::why::BEHIND {
        assert!(views.contains(view), "no view {view}");
        assert!((1..=5).contains(&ids.len()));
        for id in *ids {
            // A press on the lesson really asks for it.
            crate::foundations::request(id, Default::default());
            assert_eq!(crate::foundations::take().map(|t| t.0), Some(*id), "{view}");
        }
    }
}

/// The worked examples are true, and every value finds its place in its formula.
#[test]
fn worked_examples_add_up() {
    use crate::views::math_tex::{parse, Node};
    fn count(n: &Node, id: &str) -> usize {
        match n {
            Node::Sym(i, _) => usize::from(i == id),
            Node::Seq(v) => v.iter().map(|x| count(x, id)).sum(),
            Node::Frac(a, b) => count(a, id) + count(b, id),
            Node::Scripts(a, b, c) => count(a, id) + b.as_ref().map_or(0, |x| count(x, id)) + c.as_ref().map_or(0, |x| count(x, id)),
            Node::Sqrt(_, x) | Node::Delim(_, x, _) => count(x, id),
            _ => 0,
        }
    }
    for l in FOUNDATIONS {
        let (f, v) = l.work.unwrap();
        let v = v();
        let names: Vec<String> = v.iter().map(|x| x.0.to_string()).collect();
        let nums: Vec<f32> = v.iter().map(|x| x.1).collect();
        let n = player::with_values(&parse(f), &names, &nums);
        for i in 0..v.len() {
            assert!(count(&n, &format!("v{i}")) >= 1, "{}: {} is not in {f}", l.id, names[i]);
        }
    }
    let get = |id: &str, k: &str| {
        let v = find(id).unwrap().work.unwrap().1();
        v.iter().find(|x| x.0 == k).unwrap().1
    };
    let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} {b}");
    near(get("vectors", "L"), 5.0);
    near(get("dot-product", "s"), 2.5);
    near(get("mean-variance", "s"), 2.9439);
    near(get("distributions", "y"), 0.24197);
    near(get("conditional-bayes", "P"), 0.0917);
    near(get("softmax", "p"), 0.6652);
    near(get("entropy", "H"), 0.8113);
    near(get("activation", "y"), 0.7311);
    near(get("rounding", "e"), 0.73 - 0.125 * 6.0);
    near(get("derivative", "d"), (3.01f32.powi(2) - 9.0) / 0.01);
    near(get("clustering", "d"), 5.0);
}

#[test]
fn values_drop_into_a_formula() {
    use crate::views::math_tex::parse;
    let show = |f: &str, v: &[(&str, f32)]| {
        let names: Vec<String> = v.iter().map(|x| x.0.to_string()).collect();
        let nums: Vec<f32> = v.iter().map(|x| x.1).collect();
        format!("{:?}", player::with_values(&parse(f), &names, &nums))
    };
    let s = show(r"s = a_1 b_1", &[("a1", 2.0), ("b1", -1.5), ("s", -3.0)]);
    assert!(s.contains("\"·\""), "side by side means times: {s}");
    assert!(s.contains("Delim(\"(\""), "a negative factor gets brackets: {s}");
    assert_eq!(player::short(7e9), "7e9");
    assert_eq!(player::short(-0.5), "−0.5");
    assert_eq!(player::short(0.25), "0.25");
}

/// The sums behind the pictures.
#[test]
fn the_sums_are_right() {
    let p = calc::softmax(&[2.0, 1.0, 0.0], 1.0);
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((calc::entropy(&[0.5, 0.5]) - 1.0).abs() < 1e-6);
    assert!((calc::below(1.96) - 0.975).abs() < 1e-3);
    assert!((calc::cosine(&[1.0, 0.0], &[1.0, 1.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    // Two dice: seven is the most likely total, 6 in 36.
    let d = pics_math::dice_totals(2);
    assert_eq!(d.len(), 11);
    assert!((d[5] - 6.0 / 36.0).abs() < 1e-6);
    // The strongest layers rebuild the picture better and better.
    let pic = pics_ai::digit(30);
    let kept: Vec<f32> = (1..=8).map(|k| pics_math::layers_of(&pic, k).1).collect();
    assert!(kept.windows(2).all(|w| w[1] >= w[0] - 1e-3) && kept[7] > 0.95, "{kept:?}");
    // A price on weights: worse on known points, better on new ones than none at all.
    let (free, priced) = (pics_math::ridge_fit(0.0), pics_math::ridge_fit(0.01));
    assert!(calc::rms(&calc::wavy(0), &free) < calc::rms(&calc::wavy(0), &priced));
    assert!(calc::rms(&calc::wavy(1), &free) > calc::rms(&calc::wavy(1), &priced));
    assert_eq!(pics_math::way(0, 8).len() - 1, 5);
    let b = pics_use::boxes(0.5);
    assert_eq!(b.iter().sum::<usize>(), 40);
}

/// MODELDIVE_SHEETS=dir writes contact sheets of every step (five lessons on each).
#[test]
#[ignore = "writes pictures: needs MODELDIVE_SHEETS=folder"]
fn contact_sheets() {
    let dir = std::env::var("MODELDIVE_SHEETS").expect("MODELDIVE_SHEETS=folder");
    // MODELDIVE_LANG picks the language.
    crate::lang::set("en");
    let (w, h, cols) = (440usize, 330usize, 5usize);
    let lessons = picked();
    for (k, chunk) in lessons.chunks(4).enumerate() {
        let mut b = Bench::new(w * cols, h * chunk.len(), true, crate::lang::rtl());
        for (row, l) in chunk.iter().enumerate() {
            let steps = Player::new(l, None, false).steps();
            for (col, step) in steps.iter().take(cols).enumerate() {
                let r = Rect::new((col * w) as f32 + 3.0, (row * h) as f32 + 3.0, w as f32 - 6.0, h as f32 - 6.0);
                let answer = l.quiz.as_ref().map(|q| q.right);
                b.shot(l, col, if *step == Step::Work { 9.0 } else { 5.6 }, 1.0, answer, r);
            }
        }
        let png = modeldive_ui::png::encode(&b.canvas.px, b.canvas.w, b.canvas.h);
        std::fs::write(format!("{dir}/sheet-{:02}.png", k + 1), png).unwrap();
    }
}

/// The headset draws a lesson with `draw_still`: every step gives a picture, and time moves it.
#[test]
fn a_lesson_draws_off_screen() {
    let (mut text, mut state, theme) = (Text::new(), UiState::default(), Theme::dark());
    let mut at = |l: &'static Lesson, step: usize, t: f32| {
        let mut canvas = Canvas::new(1280, 800, 2.0);
        player::draw_still(&mut canvas, &mut text, &mut state, &theme, l, None, &mut player::Still { step, t, hand: l.hand, answer: None, input: Default::default() });
        canvas.px
    };
    for l in all() {
        for step in 0..Player::new(l, None, false).steps().len() {
            let px = at(l, step, 5.0);
            assert!(px.iter().any(|p| *p != px[0]), "{} step {step} is empty", l.id);
        }
    }
    let l = find("descent").unwrap();
    assert!(at(l, 1, 0.5) != at(l, 1, 5.0), "nothing moves");
}
