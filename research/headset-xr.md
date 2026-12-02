# Headset (XR) mode — research notes (ROADMAP 6k, 2026-11-24)

Decision (user): WebXR only, no native headset apps. One page served by the app, one scene protocol.

## Secure context
WebXR needs a secure context. Two ways without a public certificate:
- `http://localhost` is secure. Over a USB cable, `adb reverse tcp:P tcp:P` makes the Quest's / Android XR's `localhost:P` our port: no certificate, no warning. Needs developer mode once.
- Wi-Fi: HTTPS with a locally made certificate. We make a local CA once (kept) and a server certificate per address set (397 days, SANs = current IPs + `.local` name). The headset accepts the warning once per address; or installs `/ca.pem` where the OS lets user CAs be trusted (not reliable on Quest Browser — untested).
- TLS server: Secure Transport on macOS with `SecPKCS12Import` + `kSecImportToMemoryOnly` (macOS 15+; nothing goes into a keychain, no prompt); libssl via dlopen on Linux; none on Windows yet. Key generation by the system `openssl` (LibreSSL on macOS). Secure Transport is deprecated and TLS 1.2 max — fine for headset browsers today; Network.framework would be the long-term replacement.

## Discovery
- mDNS: macOS `DNSServiceRegister` (libSystem) announces `_modeldive._tcp` (verified with `dns-sd -B/-L`). Linux: minimal own responder (untested on a real Linux box). Windows: none.
- Headset browsers cannot browse DNS-SD; they can open `name.local` URLs on many systems. The QR code carries the IP address so pairing never depends on mDNS.

## Per-OS capability (detected at run time by the page: `isSessionSupported`, input sources)
| OS / browser | immersive-vr | immersive-ar | hands | controllers | gaze+pinch |
|---|---|---|---|---|---|
| Meta Horizon OS / Quest Browser | yes | yes (passthrough) | yes | yes | — |
| Android XR / Chrome | yes | yes | yes | yes | — |
| Pico OS / Pico Browser | yes | varies | yes | yes | — |
| visionOS / Safari | yes | no (2026) | joints where exposed | — | transient-pointer |
| PC VR (SteamVR/OpenXR) in Chromium | yes | no | runtime | yes | — |
| iOS / iPadOS Safari | no | no | — | — | AR Quick Look (USDZ) |
Table from public documentation as remembered; only the Mac browser 2-D path was exercised here.

## Vision Pro without native code
- VR: same page (transient-pointer = pinch where you look; targets inflated to ≥2 cm).
- Room view: `/scene.usdz` (one-time ticket) through AR Quick Look — a still copy, refetched on demand.
- If Safari ships `immersive-ar`, the "Enter passthrough AR" button appears by itself (feature detection).
- Not possible without native code today: a live, interactive model in the room on Vision Pro.

## RDMA / Thunderbolt
- Thunderbolt Bridge is an IP interface; it shows up as a link and is used like Wi-Fi.
- macOS 26.2+ has RDMA over Thunderbolt 5 (`rdma_ctl status`): reported only. Using it (Mac-to-Mac compute) is future work; headsets have no RDMA.

## Round two notes (2026-11-24)
- Panels are drawn into 512×384 canvas textures per node (cache, ≤ 48 drawn per frame, nearest first) instead of DOM overlays: Quest Browser has no `dom-overlay` in immersive-vr, so all in-headset UI is WebGL quads; the menu uses the same canvas → texture path with ray/plane hit testing.
- Text entry in VR: no DOM keyboard in an immersive session on Quest; prompts are typed on the 2-D page (or the app) and "Run again" replays the last one from the VR menu. Voice not done.
- Data budget: values are rounded to 3 significant digits; heatmaps ≤ 4,096 cells (block mean). Qwen2.5-1.5B (28 × 12) gives ~400 tower nodes + ≤ 1,500 stars + panels; deltas only carry changed nodes.
- What the engine's Live step keeps (studio `Look`): per-layer head maxima, top-4 positions per layer, lens, MoE choices, residual norms, recurrent lanes. Per-neuron activations and raw K/V are not kept, so the headset shows residual norms and KV sizes, not individual neurons or cache values.

## Round three notes (2026-11-25)
- Per-frame physics must not touch instance buffers: a small RGBA32F "node state" texture
  (offset xyz + scale w) read with `texelFetch` in the vertex shaders costs one `texSubImage2D`
  of a few KB per frame. For a quadratic Bezier with moving ends, the curve shifts by
  `mix(offsetA, offsetB, t)` exactly, so ribbons follow without re-tessellation.
- Measurement in a desktop browser pane is limited: a hidden/background pane throttles
  `requestAnimationFrame` (~1 fps), so fps there is meaningless; use `bench(n)` (gl.finish-timed
  submit) and per-frame CPU time, and measure real fps on the headset.
- Comfort vignette (locomotion tunnelling) as a full-viewport radial alpha quad per eye, eased by
  stick magnitude: standard practice from Quest comfort guidance; no depth or extra pass needed.
