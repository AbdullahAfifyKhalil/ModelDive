# Production readiness notes

Written as an audit on 2026-11-25 and corrected on 2026-12-23. "Done" items have code and tests; the
rest are listed openly. Sections with a date in the title are measurements of that day's build.

## Crash reports and logging
- **Done.** `studio::crash::install()` (called first in `modeldive`'s `main`) installs a panic
  hook: each panic writes `<settings>/logs/crash-<unix>-<pid>.log` (version, OS/arch, thread,
  location, message, full backtrace), keeps the newest 20, prints the path, then runs the
  default hook. Nothing is uploaded. The bug-report template asks users to attach it.
- **Done.** `crash::log(level, text)` appends to `<settings>/logs/modeldive.log` (rolls to
  `.log.1` past 1 MB). Level from `MODELDIVE_LOG` = `error | warn` (default) `| info | debug | off`.
  Used for settings problems so far.
- **Done (2026-11-25).** `modeldive_core::log` (levels, `diag` for env-switched diagnostics) is
  routed to `crash::log` by `crash::install()`; the env-gated diagnostics in core (`MODELDIVE_HTTP_LOG`),
  engine (`MODELDIVE_ROME_DEBUG`) and studio (`MODELDIVE_BUSY_LOG`) use it. The audit found 60
  `eprintln!`, not hundreds: the rest are CLI output (kept on stderr on purpose), tests, the panic
  hook, ui-crate platform errors (ui has no dependency on core) and the window debug hooks.
- **Done (2026-11-27).** `views/live.rs` (`MODELDIVE_PROFILE`, `MODELDIVE_SCENE_OPS`) and
  `views/math.rs` (`MODELDIVE_MATH_FPS`) now log through `modeldive_core::log::diag` (written to
  `logs/modeldive.log` at debug level and echoed to stderr). All remaining `NoticeKind` call sites
  (`assistant`, `views/live.rs`, `views/creative6.rs`, `views/data.rs`, `views/f3d.rs`,
  `views/space3d_embed.rs`, `xr/mod.rs`) are now wired.
- **Done.** "Last session crashed" notice on the next launch (`shell/crash_notice.rs`,
  `crash::pending/dismiss/reveal`): names the local report, "Show crash report" reveals it in the
  file manager, "Dismiss" marks it seen (`logs/crash-seen`). Test `the_newest_unseen_report_is_pending_until_marked`.
  Not tried in a real window after a real crash.

## Settings
- **Done.** `settings.json` carries `settings_version` (now 1); `settings::migrate` brings older
  files forward (version 0 → 1 changes nothing); a newer file is read with unknown keys ignored.
- **Done.** An unreadable `settings.json` is renamed to `settings.json.bad-<unix>` and logged,
  instead of being silently overwritten with defaults on the next save (user data was lost before).
- **Done.** Saves are atomic: temp file, `fsync`, rename. Every loaded value is clamped.
- Secrets: Keychain on macOS when enabled, else 0600 files in `secrets/` (not atomic; a torn write
  only loses that one token).

## Untrusted input (panics, limits)
- Audit of `.unwrap()/.expect()/panic!` outside tests in `core` readers, codecs and datasets: all
  remaining ones are infallible (`try_into()` on slices of checked length; `expect` on state
  established at open time). The parsers return `Error` on bad input.
- **Fixed.** Capacity hints from file headers are now capped so a hostile size cannot request a
  huge allocation up front: Parquet LZ4 / Hadoop-LZ4 blocks and row groups, Arrow IPC buffers,
  HDF5 LZF (`core/src/datasets/{parquet,arrow}.rs`, `core/src/codec/hdf5.rs`). Snappy, inflate,
  msgpack, thrift, ncnn, xgboost already had caps.
- **Fuzzing (2026-11-25, hardening pass).** `core/tests/fuzz_readers.rs`: a deterministic
  mutation fuzzer (xorshift, fixed seed; `MODELDIVE_FUZZ_SECS`, default 30 s, `MODELDIVE_FUZZ_SEED`)
  over every file in `core/tests/fixtures` (with its sibling files), the studio's tiny
  safetensors and a hand-made Parquet file: truncation (anywhere / near the end), 1–8 bit flips
  (half in the first 4 KB), and length-field inflation (a small LE u32/u64 replaced by 2^30…2^63).
  Each case opens the file and touches tensors, metadata, config, graph and the first 64 values
  of four tensors, on a thread with a 10 s limit, under a counting global allocator. Fails on a
  panic, a hang, or one allocation request above 512 MB. First run: 66,046 cases, 170 problems;
  after the fixes 70,365 cases in 90 s, 0 problems. Fixed:
  - `Blob::read` sized its buffer before checking the range (zip `compressed` size → 4 GB request).
  - `inflate` reserved the header's stated size (gzip trailer, zip) — now ≤ 1032× the input.
  - Snappy reserved its stated length — now ≤ 32× the input.
  - Parquet: page value counts above 2^24 are refused (`page_values`); level/value/item vectors
    reserve at most 2^16 up front; DELTA_BINARY_PACKED `total`/block bounded; BYTE_STREAM_SPLIT
    checks the data length first; page offsets use saturating adds. Separate test with forged
    counts of 2^31−1 / 2^30 / 2^25 (≤ 64 MB peak request).
  - npz: a non-ASCII dtype code panicked on a char-boundary slice.
- **Open.** No global memory guard for reading values; directory formats (SavedModel,
  .mlpackage, Orbax) and the remote/hub readers are not fuzzed; coverage is not measured.

## Network, offline use, permissions
- Works offline: tests need no network. The app uses the network by itself for one thing: the
  update check, a request to the GitHub Releases API once a day, which can be switched off in
  Settings. Everything else follows an explicit action (Hub, Kaggle, biology databases, hosted
  assistant providers, upstream check). No telemetry.
- **Updates:** nothing is installed unless `SHA256SUMS.txt` carries a valid Ed25519 signature of the
  release key (`RELEASE_ED25519.pub`, compiled in) and the installer matches its SHA-256 there.
- Local API / MCP: `127.0.0.1` only, bearer tokens with scopes read / run / modify / files /
  network / admin, Origin check, rate/size/time limits, in-window confirmation (see
  "Auth and safety" in `native/docs/api_guide.md`).
- **Headset server** (`studio/src/xr/server.rs`) listens on `0.0.0.0` (HTTPS/WSS, LAN) plus
  `127.0.0.1`. A device pairs with the QR link or a 6-digit code (ten minutes, one use, replaced
  after five wrong tries); pairing tokens get **read + modify** only, so prompt runs and interventions from a
  headset are refused. User decision (2026-11-26): keep the current auto-approved headset room
  actions (`headset_approved`) and the `labels` WebSocket write under Modify scope.

## Accessibility
- **Done.** Tab / Shift-Tab moves keyboard focus between the text fields of the current screen
  (wrapping, text selected), in `ui::Ui::text_field` + `Ui::finish`; test
  `tab_moves_focus_between_text_fields`.
- **Done (2026-11-25).** Accessibility tree `ui::a11y` built every frame by the widgets (button,
  check box, slider with range, text field / secure field / text area, drop-down + its open list,
  segmented tabs as tab group + tabs, studio tables as list + rows, sidebar view list, status bar,
  Ask AI and playback controls via `Ui::a11y_control/a11y_item`). Unlabelled sliders/drop-downs take
  the last label drawn before them. Keyboard: Tab / Shift-Tab over every stop, Space/Enter activate,
  arrows/Home/End/PageUp/Down for sliders, tabs, drop-downs (and its open list), lists; Escape leaves
  a control; focus ring (`Theme::focus_ring`, ≥3:1 in both themes, tested) shown only for keyboard
  focus. macOS: NSAccessibility via `NSAccessibilityElement` subclass per node (role/subrole, label,
  value, min/max, frame, selected, enabled, focus, press/increment/decrement → `a11y::Action`),
  focus and value-change notifications. Tests: `ui/tests/a11y_tree.rs`, `mac.rs ax_tests`,
  `studio/tests/a11y.rs` (real views' trees). Window hook `a11y OUT` / `axpress LABEL` in
  `MODELDIVE_GESTURES` dumps the live view through the NSAccessibility protocol.
- **Done (2026-11-25, round two) — built and unit-tested, NOT run on Windows or Linux.**
  Windows: UI Automation provider `ui/src/uia_win.rs` answers `WM_GETOBJECT` (UiaRootObjectId)
  with hand-built COM objects (`IRawElementProviderSimple`, `…Fragment`, `…FragmentRoot`, Invoke,
  Toggle, Value (read-only), RangeValue, SelectionItem, Selection); focus-changed, property-changed
  (name, value, range value, toggle, selected, enabled) and structure-changed events after each
  frame while a client listens. The mapping (control types, properties, patterns, navigation,
  runtime ids, rects, events) is `ui/src/uia.rs`, unit-tested on every OS. Linux: AT-SPI2 over
  our own D-Bus client: `ui/src/dbus.rs` (marshalling in both byte orders, headers, framing, SASL
  EXTERNAL; tests byte-exact against the spec's examples and libdbus's Hello), `ui/src/atspi.rs`
  (application → frame → nodes; Accessible, Component, Action, Value, Text, Application,
  Properties; StateChanged focused/selected/checked, PropertyChange name/value, ChildrenChanged,
  Focus), `ui/src/atspi_linux.rs` (session bus → `org.a11y.Bus.GetAddress` → a11y bus → `Embed`,
  on a helper thread; socket polled with the X connection; `MODELDIVE_NO_ATSPI` turns it off).
  New roles Image / Table / Row / Group / StaticText; nodes for every `charts.rs` chart (summary +
  up to 500 data rows), Build canvas blocks (list; press selects), Data 3-D view (summary +
  selected / focused points, press focuses), top-bar model name and chips.
- **Tester checklist (Windows, Narrator and NVDA):** Inspect.exe / Accessibility Insights shows
  the tree under the window (buttons, tabs, sliders, check boxes, edits with names); Tab moves and
  the reader announces each control (focus event); Narrator / NVDA activate presses buttons,
  toggles check boxes, selects tabs and list items; slider value, min, max read and change with
  RangeValue (Accessibility Insights "Set value" moves one step); a check box's state is spoken
  after toggling; a secure field never reads its text; bounding rectangles line up at 100 % and
  200 % scale (Narrator's highlight box); charts read their summary (help text) and table rows;
  no crash or hang after closing the window with Narrator running. If nothing appears, check the
  IIDs in `uia_win.rs` against `UIAutomationCore.h` first, then `uiautomationcore.lib` linking.
- **Tester checklist (Linux, Orca on X11/XWayland):** `accerciser` lists "ModelDive" under the
  desktop with a frame and the nodes; Orca speaks focus moves on Tab, presses via Orca's
  activate, reads slider values and check states, reads text field contents (Text interface),
  reads chart summaries (description); `dbus-monitor` on the a11y bus shows StateChanged / Focus
  signals; startup is not delayed without a bus (helper thread); extents match on a HiDPI screen.
- **Not done / approximate.** Not checked by hand with Narrator, NVDA or VoiceOver (Orca: see
  above). UIA: no
  Text pattern (Value only), `IValueProvider::SetValue` refused (IsReadOnly = true), RangeValue
  `SetValue` moves one step toward the target, structure changes raised as ChildrenInvalidated on
  the root, drop-downs use Invoke (no ExpandCollapse). AT-SPI: no EditableText, Selection, Table or
  Hypertext interfaces; Cache.GetItems returns empty; text caret = end of text; no
  `org.a11y.Status.IsEnabled` check (registers whenever a bus exists); X11 only (no native
  Wayland). Chart data tables are rows of joined cells (no cell objects). Stage scenes other
  than Data 3-D and Live Scene have no nodes. External AX clients on macOS need the user to grant
  Accessibility permission (not requested).

## Workspace health (2026-11-25, stabilisation pass)
Numbers are for the tree as it stood at each step during concurrent feature development.

| Check | Result |
|---|---|
| `cargo build --release --workspace --all-targets` | ok, 0 warnings |
| `cargo test --release --workspace --no-fail-fast` | 55 suites, 590 passed, 0 failed |
| `cargo clippy --release --workspace --all-targets` | 1 warning: `views/creative6.rs:410` redundant closure (Creative F, in progress) |
| `cargo check --target x86_64-pc-windows-msvc` / `x86_64-unknown-linux-gnu` | ok, 0 warnings each |
| `analysis/tests/manifold.rs` `tsne_keeps_neighbours_like_sklearn` | 30/30 (was flaky: hash-ordered P sum; now BTreeMap + 10-NN purity check) |
| `cli/tests/catalog_guard.rs` | 5/5 |
| studio `lang::tests` | 5/5 passing across all 25 built-in languages |
| `scripts/check_all.sh` | release build, tests, clippy, and cross-checks passing |

## Measurements (Apple silicon, macOS, release build)
| What | Time | Peak RSS |
|---|---|---|
| `modeldive summary` on the tiny fixture (CLI start + read) | < 0.01 s (first run 0.99 s, cold disk) | 10 MB |
| `modeldive snapshot - Overview` (full studio, off-screen frame, no model) | 1.58 s wall / 0.38 s CPU | 113 MB |
| `modeldive snapshot tiny_lm Overview` | 1.57 s wall / 0.38 s CPU | 115 MB |
| Binary size | 41 MB (not stripped) | |
| Real window, no model, to first frame on screen (`MODELDIVE_STARTUP_PROBE=1`, warm, 3 runs) | 450–480 ms (0.35 s CPU) | 57 MB footprint / 134 MB peak RSS |
| Same, launched from the bundle `ModelDive.app/Contents/MacOS/modeldive` | 425–458 ms | 58–59 MB footprint |
| Bundle / dmg size (unstripped binary) | 48 MB / 23 MB | |
Cold start (empty disk cache) was not measured: purging the cache needs root. The probe on macOS
only (`shown_frame` is not wired on Windows/Linux). An idle window draws one frame and then stops
(nothing animating), so `MODELDIVE_STARTUP_PROBE=N>1` waits for the timeout; use 1.
No startup fixes were made this pass (no cheap win found in the time; 0.35 s CPU to first frame).

## Shipping
- `modeldive --version` → `modeldive VERSION (build STAMP, os-arch)`; `MODELDIVE_BUILD` at compile
  time sets the stamp ("dev" otherwise). The packaging scripts stamp the UTC date-time.
- macOS: `native/packaging/macos/build_app.sh [OUT]` → `ModelDive.app`, unsigned unless a signing
  identity is given, (Info.plist from
  `Info.plist.in`: bundle id `com.afify.modeldive`, icon drawn by `modeldive icon` → iconutil,
  document types for 21 model/data families at **Alternate** rank so it never takes over .bin,
  .pkl or .xml, microphone/camera usage strings) and `ModelDive-VERSION.dmg` (hdiutil UDZO with an
  /Applications link). Files opened from Finder arrive through `application:openURLs:` and take
  the drag-and-drop route. Run locally: see the measurements below.
- Windows: `packaging/windows/build_zip.ps1 [-Msi]` (zip; MSI from `modeldive.wxs`, WiX v4).
  Linux: `packaging/linux/build_linux.sh deb|appimage|both` (+ .desktop, shared-mime-info XML,
  hicolor icons). `release.yml` builds and
  checks all of them on GitHub's runners for every release.
- Zero external crates linked; MIT-licensed clean-room workspace (`hadamard_tables.rs` algebraic
  constructions, `quip.rs`, `merge.rs`, and formant-synthesised `assets/sample_speech.wav`),
  macOS bundle ID `com.afify.modeldive`, and procedural application icon.
- **Done.** The release `.dmg` and app are universal (arm64 + x86_64), signed with a Developer ID,
  notarized and stapled. In-app updates on all three systems. `SHA256SUMS.txt` is signed (Ed25519).
- **Not done.** Authenticode signing of the Windows `.exe` and `.msi` (SmartScreen can warn), privacy
  statement page, Linux on arm64.
- **Linux runtime needs:** glibc 2.35, X11 / xkbcommon, FreeType, HarfBuzz, fontconfig, OpenSSL's
  libraries, and the `curl` and `openssl` programs (the `.deb` declares them).

## Closing Pass Measurements & Platform Support (2026-11-27)
- **Linux platform:** native zero-crate Wayland client (`ui/src/wayland.rs` + `wayland_linux.rs`)
  with automatic X11 fallback (`MODELDIVE_X11=1`) and optional runtime `libharfbuzz.so.0` +
  FreeType + fontconfig multi-script shaping (`ui/src/text_linux.rs`, `shape.rs`). Cross-checked
  clean (`x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`, 0 warnings) with cross-platform
  wire/shaping unit tests. Since then run by hand on Ubuntu 24.04 (Wayland and X11) and Windows 11
  (README, Real-Hardware Matrix); CI runs headless X11, Wayland and Windows smoke tests.
- **24-view warm frame timings (`MODELDIVE_BENCH=15`, Apple Silicon macOS, 1440×900 @2×, Qwen2.5-1.5B-Instruct):**
  all 24 views stay well under the 16.67 ms (60 Hz) budget — 2-D views `1.09–4.25 ms` wall median,
  3-D Metal offscreen readback views `4.48–8.94 ms` wall median.
- **Awake-display real-window hardware `window_fps` (`CAMetalLayer`, `addPresentedHandler:`, direct, spinning, Qwen2.5-1.5B-Instruct):**
  `3-D world` **60.0 window_fps** (`120.4 drawn_fps`, CPU median `1.09 ms`, GPU `0.59 ms`),
  `Embedding space` (151,936 tokens) **101.5 window_fps** (`98.8 drawn_fps`, CPU `1.43 ms`, GPU `1.35 ms`, `first_frame_ms: 421.7 ms`),
  `Live` Scene (`"Hello"`, 520,210 dense points) **67.2 window_fps** (`65.1 drawn_fps`, CPU `2.19 ms`, GPU `6.55 ms`).
- **25-language visual sweep:** 184 snapshots across all 25 languages (`en` + 24 TSVs) × 7 views +
  empty/error/notice states visually audited (0 missing glyphs; top-bar `"Open…"`, Data prep
  `"Choose…"`, and RTL file-size formatting tightened).
