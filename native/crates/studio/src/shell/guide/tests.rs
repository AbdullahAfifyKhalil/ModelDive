//! Tests of the page guide.

use super::acts::PAGES;
use super::*;
use crate::Studio;
use modeldive_ui::{Input, UiState};

fn frame(studio: &mut Studio, state: &mut UiState, input: Input) {
    let _ = modeldive_ui::render_offscreen_with(studio, 1280.0, 820.0, 1.0, false, &[input], state);
}

#[test]
fn every_page_has_two_to_four_short_acts() {
    let studio = Studio::new(None);
    for v in studio.view_names() {
        assert!(PAGES.contains(&v), "{v} shows nothing the first time it is opened");
    }
    for p in PAGES {
        let a = acts(p);
        assert!((2..=4).contains(&a.len()), "{p}: {}", a.len());
        for x in a {
            assert!(x.say.split_whitespace().count() <= 20 && x.say.ends_with('.'), "{p}: {}", x.say);
        }
    }
}

/// The sentences reach the tables through a macro, which the general check does not read.
#[test]
fn every_sentence_is_in_every_language() {
    let mut keys: Vec<String> = Vec::new();
    for a in PAGES.iter().flat_map(|p| acts(p)) {
        keys.push(a.say.into());
    }
    keys.sort();
    keys.dedup();
    for code in crate::lang::complete().map(|l| l.code) {
        let gaps = crate::lang::missing(code, &keys);
        assert!(gaps.is_empty(), "{code} lacks {}, e.g. {:?}", gaps.len(), &gaps[..gaps.len().min(3)]);
    }
}

/// Opens once by itself, goes through its acts, ends, and does not come again.
#[test]
fn it_comes_once_and_a_press_elsewhere_ends_it() {
    let _env = super::super::tour::first_run_env(Some("0"));
    let mut studio = Studio::new(None);
    studio.in_snapshot = true;
    studio.guide.offscreen = true;
    studio.select("Datasets");
    let mut state = UiState::default();
    let mut time = 1.0;
    let mut run = |studio: &mut Studio, state: &mut UiState, secs: f64| {
        for _ in 0..(secs / 0.05) as usize {
            time += 0.05;
            frame(studio, state, Input { time, ..Default::default() });
        }
        time
    };
    run(&mut studio, &mut state, 0.4);
    assert!(!studio.guide.playing(), "not before the page stood still");
    let t = run(&mut studio, &mut state, 10.0);
    assert!(studio.guide.playing());
    let (_, n) = studio.guide.progress();
    assert!(n >= 3, "{n} acts found");
    // A press on the page ends it.
    frame(&mut studio, &mut state, Input { time: t + 0.05, mouse: (240.0, 790.0), pressed: true, down: true, ..Default::default() });
    assert!(!studio.guide.playing());
    run(&mut studio, &mut state, 2.0);
    assert!(!studio.guide.playing(), "once a visit");
    // Switched off: a page not seen yet stays quiet. "Show me" plays it all the same.
    studio.ctx.settings.page_guides = false;
    studio.select("Algorithms");
    run(&mut studio, &mut state, 2.0);
    assert!(!studio.guide.playing());
    studio.show_guide();
    run(&mut studio, &mut state, 9.0);
    assert!(studio.guide.playing());
}

/// It never changes the settings of the page: only tabs are pressed, and they go back.
#[test]
fn tabs_go_back_to_where_they_were() {
    let _env = super::super::tour::first_run_env(Some("0"));
    let mut studio = Studio::new(None);
    studio.in_snapshot = true;
    studio.guide.offscreen = true;
    studio.select("Settings");
    let mut state = UiState::default();
    let on = |s: &UiState| s.a11y_tree.iter().filter(|n| n.role == Role::Tab && n.selected).map(|n| n.label.clone()).collect::<Vec<_>>();
    frame(&mut studio, &mut state, Input { time: 0.5, ..Default::default() });
    let before = on(&state);
    let (mut time, mut moved, mut played) = (0.5, false, false);
    while time < 60.0 {
        time += 0.05;
        frame(&mut studio, &mut state, Input { time, ..Default::default() });
        played |= studio.guide.playing();
        moved |= on(&state) != before;
        if played && !studio.guide.playing() {
            break;
        }
    }
    frame(&mut studio, &mut state, Input { time: time + 0.1, ..Default::default() });
    frame(&mut studio, &mut state, Input { time: time + 0.2, ..Default::default() });
    assert!(played && moved, "played {played}, a tab was shown {moved}");
    assert_eq!(on(&state), before);
}

/// Of each page's acts, which find their control: `GUIDE_MODEL=PATH … which_acts -- --ignored`.
#[test]
#[ignore = "a listing for whoever writes the acts"]
fn which_acts() {
    let model = std::env::var("CONTROLS_MODEL").ok().filter(|m| m != "-").map(std::path::PathBuf::from);
    let listing = std::fs::read_to_string(std::env::var("CONTROLS_OUT").expect("CONTROLS_OUT")).unwrap();
    let _ = model;
    for sec in listing.split("\n## ").skip(1) {
        let mut lines = sec.lines();
        let page = lines.next().unwrap_or("");
        let nodes: Vec<Node> = lines
            .filter_map(|l| {
                let p: Vec<&str> = l.split(" | ").collect();
                if p.len() < 4 {
                    return None;
                }
                let role = [Role::Button, Role::CheckBox, Role::Slider, Role::TextField, Role::TextArea, Role::PopUpButton, Role::Tab, Role::TabGroup, Role::List, Role::ListItem, Role::Image, Role::Table, Role::Row, Role::Group, Role::StaticText].into_iter().find(|r| format!("{r:?}") == p[0])?;
                let n: Vec<f32> = p[p.len() - 1].split([',', ' ', 'x']).filter_map(|v| v.parse().ok()).collect();
                (n.len() == 4).then(|| Node::new(0, role, p[1], Rect::new(n[0], n[1], n[2], n[3])))
            })
            .collect();
        for a in acts(page) {
            match find(a, &nodes, Rect::new(224.0, 52.0, 1216.0, 822.0)) {
                None => println!("{page}: NOT FOUND {}", a.on),
                Some(s) if a.on.starts_with('@') || !nodes.iter().any(|n| n.rect == s.rect && n.label.contains(a.on.split('|').next().unwrap())) => println!("{page}: {} → {:?} {}", a.on, s.role, nodes.iter().find(|n| n.rect == s.rect).map_or("", |n| &n.label)),
                _ => {}
            }
        }
    }
}

    /// The controls of every page, for writing the acts:
    /// `CONTROLS_MODEL=PATH CONTROLS_OUT=FILE cargo test -p modeldive-studio list_controls -- --ignored`
    #[test]
    #[ignore = "a listing for whoever writes the acts"]
    fn list_controls() {
        let out = std::env::var("CONTROLS_OUT").expect("CONTROLS_OUT");
        let model = std::env::var("CONTROLS_MODEL").ok().filter(|m| m != "-").map(std::path::PathBuf::from);
        let mut studio = Studio::new(model);
        studio.in_snapshot = true;
        let mut state = UiState::default();
        let mut time = 0.0;
        let mut settle = |studio: &mut Studio, state: &mut UiState, most: f32| {
            let began = std::time::Instant::now();
            let mut quiet = 0;
            while began.elapsed().as_secs_f32() < most && quiet < 3 {
                time += 0.1;
                let _ = modeldive_ui::render_offscreen_with(studio, 1440.0, 900.0, 1.0, false, &[Input { time, ..Default::default() }], state);
                quiet = if modeldive_ui::App::busy(studio) { 0 } else { quiet + 1 };
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
        };
        settle(&mut studio, &mut state, 60.0);
        let names = if studio.ctx.model.is_some() { studio.ctx.views_here.clone() } else { studio.view_names() };
        let mut text = String::new();
        let only = std::env::var("CONTROLS_ONLY").unwrap_or_default();
        for name in names.into_iter().filter(|n| only.is_empty() || only.split(',').any(|o| o == *n)) {
            studio.select(name);
            settle(&mut studio, &mut state, 4.0);
            text += &format!("\n## {name}\n");
            for n in &state.a11y_tree {
                let r = n.rect;
                if n.hidden || r.x < 224.0 || r.y < 52.0 || r.y > 874.0 {
                    continue;
                }
                text += &format!("{:?} | {} | {} | {:.0},{:.0} {:.0}x{:.0}\n", n.role, n.label, n.value.as_deref().unwrap_or("").chars().take(40).collect::<String>(), r.x, r.y, r.w, r.h);
            }
        }
        std::fs::write(out, text).unwrap();
    }
/// The two browsers of models cover the page like a window, and still show what to do in them.
#[test]
fn it_plays_in_the_model_browsers_and_keeps_away_from_work() {
    let _env = super::super::tour::first_run_env(Some("0"));
    for kaggle in [false, true] {
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.guide.offscreen = true;
        let mut state = UiState::default();
        if kaggle { studio.kaggle.open = true } else { studio.hub.open = true }
        frame(&mut studio, &mut state, Input { time: 1.0, ..Default::default() });
        studio.show_guide();
        let mut played = false;
        for i in 0..200 {
            frame(&mut studio, &mut state, Input { time: 1.0 + f64::from(i) * 0.05, ..Default::default() });
            played |= studio.guide.playing();
        }
        assert!(played, "kaggle {kaggle}: {:?}", state.a11y_tree.iter().map(|n| (n.role, n.label.clone())).collect::<Vec<_>>());
        assert_eq!(studio.guide.here, if kaggle { "Kaggle" } else { "Hugging Face" });
    }
    // Somebody already writing: it does not come, and the page is not counted as seen.
    let mut studio = Studio::new(None);
    studio.in_snapshot = true;
    studio.guide.offscreen = true;
    studio.select("Datasets");
    let mut state = UiState::default();
    for i in 0..200 {
        let text = if i == 28 { "a".to_string() } else { String::new() };
        frame(&mut studio, &mut state, Input { time: 1.0 + f64::from(i) * 0.05, mouse: (700.0, 500.0), down: i == 28, text, ..Default::default() });
    }
    assert!(!studio.guide.playing());
    assert!(!studio.ctx.settings.guides_seen.iter().any(|v| v == "Datasets"));
}
