//! The accessibility tree and keyboard control: a screen of the toolkit's widgets is walked as a
//! screen reader sees it, Tab / Shift-Tab reach every control, Space / Enter / arrows work them,
//! and screen-reader actions reach the widgets. Also on a real view: `modeldive-studio`'s
//! `tests/a11y.rs`.

use modeldive_ui::a11y::{outline, Action, Role};
use modeldive_ui::{ButtonKind, Canvas, Input, Key, Rect, Text, Theme, Ui, UiState};

#[derive(Default)]
struct Screen {
    clicks: usize,
    on: bool,
    level: f32,
    tab: usize,
    pick: usize,
    name: String,
}

fn frame(s: &mut Screen, state: &mut UiState, input: &Input) -> Canvas {
    let mut canvas = Canvas::new(500, 300, 1.0);
    let mut text = Text::new();
    let theme = Theme::for_frame(false);
    {
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, input, theme: &theme, state, blocked: None };
        if ui.button(Rect::new(10.0, 10.0, 90.0, 26.0), "Run", ButtonKind::Primary) {
            s.clicks += 1;
        }
        ui.checkbox(Rect::new(10.0, 50.0, 120.0, 20.0), "Sample", &mut s.on);
        ui.label(Rect::new(220.0, 80.0, 100.0, 20.0), "Temperature", 12.0, modeldive_ui::Font::Regular, theme.ink);
        ui.slider(7, Rect::new(10.0, 80.0, 200.0, 20.0), &mut s.level, 0.0, 1.0);
        if let Some(i) = ui.segmented(Rect::new(10.0, 110.0, 240.0, 26.0), &["Chat", "Look", "Speak"], s.tab) {
            s.tab = i;
        }
        let opts = vec!["Greedy".to_string(), "Top-k".to_string()];
        if let Some(i) = ui.dropdown(9, Rect::new(10.0, 150.0, 140.0, 26.0), &opts, s.pick) {
            s.pick = i;
        }
        ui.text_field(11, Rect::new(10.0, 190.0, 200.0, 26.0), &mut s.name, "Prompt");
        ui.finish();
    }
    canvas
}

fn keys(k: &[Key], shift: bool) -> Input {
    Input { keys: k.to_vec(), shift, ..Input::default() }
}

#[test]
fn widgets_form_a_tree_with_roles_labels_and_values() {
    let (mut s, mut st) = (Screen { level: 0.25, ..Screen::default() }, UiState::default());
    frame(&mut s, &mut st, &Input::default());
    let tree = outline(&st.a11y_tree);
    let want = [
        "AXButton \"Run\"",
        "AXCheckBox \"Sample\" = \"0\"",
        "AXSlider \"Temperature\" = \"0.25\"",
        "AXTabGroup \"\" = \"Chat\"",
        "  AXTabButton \"Chat\" [selected]",
        "  AXTabButton \"Look\"",
        "AXPopUpButton \"\" = \"Greedy\"",
        "AXTextField \"Prompt\" = \"\"",
    ];
    for w in want {
        assert!(tree.lines().any(|l| l == w), "missing {w:?} in\n{tree}");
    }
    let slider = st.a11y_tree.iter().find(|n| n.role == Role::Slider).unwrap();
    assert_eq!(slider.range, Some((0.0, 1.0)));
    // Places are in window points.
    let run = st.a11y_tree.iter().find(|n| n.label == "Run").unwrap();
    assert_eq!((run.rect.x, run.rect.y, run.rect.w), (10.0, 10.0, 90.0));
}

#[test]
fn tab_reaches_every_control_and_keys_work_them() {
    let (mut s, mut st) = (Screen::default(), UiState::default());
    frame(&mut s, &mut st, &Input::default());
    let mut order = Vec::new();
    for _ in 0..6 {
        frame(&mut s, &mut st, &keys(&[Key::Tab], false));
        let f = st.a11y_tree.iter().find(|n| n.focused).map(|n| n.role);
        order.push(f.unwrap());
    }
    assert_eq!(order, [Role::Button, Role::CheckBox, Role::Slider, Role::TabGroup, Role::PopUpButton, Role::TextField]);
    assert!(st.focus_visible);
    // Shift-Tab goes back; wraps at the start.
    frame(&mut s, &mut st, &keys(&[Key::Tab], true));
    assert_eq!(st.a11y_tree.iter().find(|n| n.focused).unwrap().role, Role::PopUpButton);
    // Down on the drop-down steps the choice.
    frame(&mut s, &mut st, &keys(&[Key::Down], false));
    assert_eq!(s.pick, 1);
    // Back to the tabs: Right chooses the next tab.
    frame(&mut s, &mut st, &keys(&[Key::Tab], true));
    frame(&mut s, &mut st, &keys(&[Key::Right], false));
    assert_eq!(s.tab, 1);
    frame(&mut s, &mut st, &keys(&[Key::End], false));
    assert_eq!(s.tab, 2);
    // Slider: Right steps 1/20, End goes to the top.
    frame(&mut s, &mut st, &keys(&[Key::Tab], true));
    frame(&mut s, &mut st, &keys(&[Key::Right], false));
    assert!((s.level - 0.05).abs() < 1e-6, "{}", s.level);
    frame(&mut s, &mut st, &keys(&[Key::End], false));
    assert_eq!(s.level, 1.0);
    // Check box: Space toggles.
    frame(&mut s, &mut st, &keys(&[Key::Tab], true));
    frame(&mut s, &mut st, &Input { text: " ".into(), ..Input::default() });
    assert!(s.on);
    // Button: Enter presses.
    frame(&mut s, &mut st, &keys(&[Key::Tab], true));
    frame(&mut s, &mut st, &keys(&[Key::Enter], false));
    assert_eq!(s.clicks, 1);
    // Escape leaves the control; a mouse press hides the ring.
    frame(&mut s, &mut st, &keys(&[Key::Escape], false));
    assert!(st.focus.is_none());
}

#[test]
fn focus_ring_is_drawn_only_for_keyboard_focus() {
    let (mut s, mut st) = (Screen::default(), UiState::default());
    let ring = Theme::light().focus_ring();
    let has_ring = |c: &Canvas| (0..c.w).any(|x| {
        let p = c.px[7 * c.w + x];
        let (r, g, b) = ((p >> 16) & 255, (p >> 8) & 255, p & 255);
        let d = |a: u32, b: f32| (a as f32 - b * 255.0).abs();
        d(r, ring.r) + d(g, ring.g) + d(b, ring.b) < 40.0
    });
    let c = frame(&mut s, &mut st, &Input::default());
    assert!(!has_ring(&c), "no ring before keyboard focus");
    let c = frame(&mut s, &mut st, &keys(&[Key::Tab], false));
    assert_eq!(st.a11y_tree.iter().find(|n| n.focused).unwrap().label, "Run");
    // The ring is drawn the frame after focus lands (the widget draws it).
    let c2 = frame(&mut s, &mut st, &Input::default());
    assert!(has_ring(&c) || has_ring(&c2), "a ring above the focused button");
}

#[test]
fn screen_reader_actions_reach_the_widgets() {
    let (mut s, mut st) = (Screen::default(), UiState::default());
    frame(&mut s, &mut st, &Input::default());
    let id_of = |st: &UiState, f: &dyn Fn(&modeldive_ui::a11y::Node) -> bool| st.a11y_tree.iter().find(|n| f(n)).unwrap().id;
    let run = id_of(&st, &|n| n.label == "Run");
    let look = id_of(&st, &|n| n.label == "Look");
    let slider = id_of(&st, &|n| n.role == Role::Slider);
    st.a11y_actions = vec![(run, Action::Press), (look, Action::Press), (slider, Action::Increment)];
    frame(&mut s, &mut st, &Input::default());
    assert_eq!((s.clicks, s.tab), (1, 1));
    assert!((s.level - 0.05).abs() < 1e-6);
    // Focus from the screen reader shows the ring and moves keyboard focus.
    let field = id_of(&st, &|n| n.role == Role::TextField);
    st.a11y_actions = vec![(field, Action::Focus)];
    frame(&mut s, &mut st, &Input::default());
    assert_eq!(st.focus, Some(field));
}
