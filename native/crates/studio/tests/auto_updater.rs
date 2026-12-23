//! End-to-end verification for GitHub Release monitoring, the top-of-workspace Update Banner,
//! the Topbar Update button, the cross-OS Update Details modal, Skip-this-version persistence,
//! and multi-resolution / RTL zero-overlap layout integrity.

use modeldive_studio::updater::{self, ReleaseInfo};
use modeldive_studio::Studio;
use modeldive_ui::a11y::{Node, Role};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Input, Key, UiState};

fn init_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-updater-ui-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    });
}

fn sample_release(version: &str) -> ReleaseInfo {
    ReleaseInfo {
        version: version.to_string(),
        tag: format!("v{version}"),
        html_url: format!("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/tag/v{version}"),
        asset_name: Some(format!("ModelDive-{version}-macos-universal.dmg")),
        asset_url: Some(format!(
            "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v{version}/ModelDive-{version}-macos-universal.dmg"
        )),
        asset_size: Some(41_943_040),
        checksums_url: Some(format!(
            "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v{version}/SHA256SUMS.txt"
        )),
        signature_url: Some(format!(
            "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v{version}/SHA256SUMS.txt.sig"
        )),
        notes: "## What's new\n- Personalised 3-step onboarding & default Simple layout.\n- Cross-OS App Tour hardened across all Linux distros.\n- Live GitHub Release monitoring with 1-click SHA-256 verified updates.\n".into(),
    }
}

fn intersection(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn assert_no_content_overlaps(label: &str, w: f32, h: f32, tree: &[Node]) {
    let visible: Vec<&Node> = tree
        .iter()
        .filter(|n| {
            matches!(n.role, Role::Button | Role::TextField | Role::CheckBox | Role::PopUpButton | Role::Slider | Role::Tab)
                && n.rect.w >= 2.0
                && n.rect.h >= 2.0
                && n.rect.y >= 46.0
                && n.rect.bottom() <= h - 24.0
                && n.rect.x >= 0.0
                && n.rect.x < w
        })
        .collect();
    for i in 0..visible.len() {
        for j in (i + 1)..visible.len() {
            let a = visible[i];
            let b = visible[j];
            if a.id == b.id || a.parent == Some(b.id) || b.parent == Some(a.id) {
                continue;
            }
            let in_sidebar = |r: Rect| r.right() <= 226.0 || r.x >= w - 226.0;
            if in_sidebar(a.rect) && in_sidebar(b.rect) {
                continue;
            }
            let inter = intersection(a.rect, b.rect);
            if inter.w > 6.0 && inter.h > 6.0 {
                let min_area = (a.rect.w * a.rect.h).min(b.rect.w * b.rect.h).max(1.0);
                assert!(
                    (inter.w * inter.h) / min_area <= 0.20,
                    "{label}: overlap between {:?} {:?} and {:?} {:?}",
                    a.role, a.label, b.role, b.label
                );
            }
        }
    }
}

fn click(st: &mut Studio, state: &mut UiState, w: f32, h: f32, r: Rect) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let press = Input { mouse: (cx, cy), pressed: true, down: true, time: 1.0, ..Default::default() };
    let release = Input { mouse: (cx, cy), released: true, down: false, time: 1.05, ..Default::default() };
    let _ = modeldive_ui::render_offscreen_with(st, w, h, 1.0, false, &[press, release], state);
    let _ = modeldive_ui::render_offscreen_with(st, w, h, 1.0, false, &[Input { time: 1.1, ..Default::default() }], state);
}

#[test]
fn update_banner_topbar_modal_and_skip_version_work_end_to_end() {
    init_env();
    let mut st = Studio::new(None);
    let mut state = UiState::default();

    // 1. Inject a newer GitHub Release -> banner & Topbar Update button appear immediately.
    st.set_available_update(Some(sample_release("9.9.9")));
    for (w, h, dark, rtl) in [(1280.0, 820.0, false, false), (1280.0, 820.0, true, false), (1280.0, 820.0, false, true), (680.0, 500.0, false, false)] {
        let mut s = UiState { rtl, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut st, w, h, 1.0, dark, &[Input::default()], &mut s);
        assert!(
            s.a11y_tree.iter().any(|n| n.label == "Update now"),
            "Update Banner must expose 1-click 'Update now' button ({w}x{h} dark={dark} rtl={rtl})"
        );
        assert_no_content_overlaps(&format!("banner-{w}x{h}-d{dark}-r{rtl}"), w, h, &s.a11y_tree);
    }

    // Optional Retina screenshots for visual review.
    if let Ok(dir) = std::env::var("MODELDIVE_UPDATE_SHOTS_DIR") {
        let _ = std::fs::create_dir_all(&dir);
        let save = |name: &str, st: &mut Studio, dark: bool| {
            st.force_theme(Some(dark));
            let mut s = UiState::default();
            let c = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 2.0, dark, &[Input::default()], &mut s).0;
            st.force_theme(None);
            std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), modeldive_ui::png::encode(&c.px, c.w, c.h)).unwrap();
        };
        st.set_available_update(Some(sample_release("0.4.0")));
        save("01_update_banner_home_light", &mut st, false);
        st.open_update_modal();
        save("02_update_modal_dark", &mut st, true);
        st.ctx.update.modal_open = false;
        st.set_available_update(Some(sample_release("9.9.9")));
    }

    // 2. Clicking the Topbar Update button opens the Update modal and MUST NOT same-frame self-dismiss.
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
    let top_upd = state
        .a11y_tree
        .iter()
        .find(|n| n.label.contains("9.9.9") && n.rect.y < 52.0)
        .expect("Topbar Update button must exist")
        .rect;
    click(&mut st, &mut state, 1280.0, 820.0, top_upd);
    assert!(st.ctx.update.modal_open, "Clicking Topbar Update button must open and keep the Update modal open");
    assert!(state.modal_active, "modal_active must be true while Update modal is open (Wayland CSD guard)");

    // 3. Escape closes the Update modal cleanly.
    let _ = modeldive_ui::render_offscreen_with(
        &mut st,
        1280.0,
        820.0,
        1.0,
        false,
        &[Input { keys: vec![Key::Escape], time: 2.0, ..Default::default() }],
        &mut state,
    );
    assert!(!st.ctx.update.modal_open, "Escape must dismiss Update modal");
    // Next frame after closing the modal exposes underlying banner controls to a11y again.
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input { time: 2.1, ..Default::default() }], &mut state);

    // 4. Re-open via Details and click "Skip this version" -> persists & hides banner for 9.9.9.
    let details_btn = state
        .a11y_tree
        .iter()
        .find(|n| n.label == "Details")
        .expect("Banner Details button must exist")
        .rect;
    click(&mut st, &mut state, 1280.0, 820.0, details_btn);
    assert!(st.ctx.update.modal_open);
    let skip_btn = state
        .a11y_tree
        .iter()
        .find(|n| n.label == "Skip this version")
        .expect("Modal must expose 'Skip this version'")
        .rect;
    click(&mut st, &mut state, 1280.0, 820.0, skip_btn);
    assert!(!st.ctx.update.modal_open);
    assert_eq!(st.ctx.settings.skipped_update_version, "9.9.9");
    assert!(
        !state.a11y_tree.iter().any(|n| n.label == "Update now"),
        "Skipped version must hide the Update Banner"
    );

    // 5. A newer release (9.10.0) automatically re-shows the Update Banner!
    st.set_available_update(Some(sample_release("9.10.0")));
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
    assert!(
        state.a11y_tree.iter().any(|n| n.label == "Update now"),
        "A newer release after a skipped version must show the Update Banner again"
    );

    // 6. Release without SHA256SUMS.txt gracefully falls back to "Download on GitHub".
    let mut no_sums = sample_release("9.11.0");
    no_sums.checksums_url = None;
    assert!(!no_sums.can_auto_install());
    st.set_available_update(Some(no_sums));
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
    assert!(
        state.a11y_tree.iter().any(|n| n.label == "Download on GitHub"),
        "Release without checksums must show safe 'Download on GitHub' CTA"
    );
}

#[test]
fn github_release_parser_and_json_validation() {
    let raw = r###"{
        "tag_name": "v9.8.7",
        "html_url": "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/tag/v9.8.7",
        "body": "## Highlights\n- **Faster startup** and cleaner `Simple` layout.\n",
        "assets": [
            {"name": "ModelDive-9.8.7-macos-universal.dmg", "browser_download_url": "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.8.7/ModelDive-9.8.7-macos-universal.dmg", "size": 42000000},
            {"name": "ModelDive-9.8.7-windows-x64.msi", "browser_download_url": "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.8.7/ModelDive-9.8.7-windows-x64.msi", "size": 38000000},
            {"name": "ModelDive-9.8.7-x86_64.AppImage", "browser_download_url": "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.8.7/ModelDive-9.8.7-x86_64.AppImage", "size": 36000000},
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.8.7/SHA256SUMS.txt"}
        ]
    }"###;
    let rel = updater::parse_release_response(raw, "0.3.1").unwrap().expect("must detect newer version");
    assert_eq!(rel.version, "9.8.7");
    assert_eq!(rel.summary_line(), "Faster startup and cleaner Simple layout.");
    assert!(updater::parse_release_response(raw, "9.8.7").unwrap().is_none(), "same version must return None");
    assert!(updater::parse_release_response(raw, "10.0.0").unwrap().is_none(), "older release must return None");

    assert!(rel.signature_url.is_none() && !rel.can_auto_install(), "a release without a signature must not install itself");
    let signed = raw.replace(
        "\n        ]",
        ",\n            {\"name\": \"SHA256SUMS.txt.sig\", \"browser_download_url\": \"https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.8.7/SHA256SUMS.txt.sig\"}\n        ]",
    );
    let rel = updater::parse_release_response(&signed, "0.3.1").unwrap().unwrap();
    assert!(rel.signature_url.is_some());

    // JSON round-trip rejects tampered untrusted asset URLs.
    let mut j = rel.to_json();
    j.insert("asset_url", "https://evil.example/payload.dmg");
    let loaded = ReleaseInfo::from_json(&j).unwrap();
    assert!(loaded.asset_url.is_none(), "untrusted cached asset_url must be stripped");
    assert!(!loaded.can_auto_install());
}
