# ModelDive architecture

All code is ours: no external crates; operating-system frameworks are reached through FFI.

## Crates

| Crate | What it holds |
|---|---|
| `core` | Reading model files in place (36 formats: safetensors, GGUF, PyTorch, ONNX, TFLite, Core ML, NumPy, MLX…), bioinformatics readers + DeepMind AlphaFold DB / UniProtKB / RCSB PDB / InterPro (`bio_db`), JSON, datasets (JSONL/CSV/Parquet/Arrow), summaries. |
| `analysis` | Per-tensor statistics, pictures, spectra, projections, 1,041+ interactive algorithms (including 33 bioinformatics & AlphaFold structural algorithms in `bio`, `bio2`, `bio3`, `bio4`). |
| `engine` | Running models: transformer LLMs (`model`, `inspect`: probes, logit lens, attribution, patching, steering), Google DeepMind CellGemma (`bio_cellgemma`: Stage 1 Gemma 4 E4B + Stage 2 `ExpressionDecoder` MLPs), ESM-2 (`bio_esm`), seq2seq, Whisper, ViT, and general networks (`graph`). |
| `ui` | The immediate-mode UI: canvas, text (CoreText / DirectWrite / FreeType), widgets, charts, the window on macOS / Windows / Linux, off-screen rendering. |
| `studio` | The app: every view of a model, kept in step. |
| `cli` | `modeldive` commands: summaries, `bench`, `serve`, `snapshot` (off-screen views, `MODELDIVE_STEPS` flows). |

## The studio

```
lib.rs          Studio, Ctx, Opened (the open model and its lazily loaded runners)
catalog/        the capability catalog: every feature as a typed call (API, MCP, CLI, assistant)
server/         the local server: OpenAI routes, the /v1 capability API, MCP over HTTP
mcp/            the Model Context Protocol (JSON-RPC 2.0) core, stdio transport, resources, prompts
workspace.rs    Workspace (shared selection), Target, History, PromptSync
notes.rs        annotations (notes / highlights / pins) and named session files (E27)
jobs.rs         Job / Stream (background threads), the model queue, cancel, the activity list
results.rs      the results store (results.jsonl)
components/     the shared building blocks (below)
shell/          top bar, sidebar, status bar + jobs popover, command palette, welcome, shortcuts
views/          one file per family of views, each implementing `View`
```

### Workspace — one selection for every view

`ctx.ws` holds the chosen layer, head, unit, token position, tensor, the prompt (and an input
file), the dataset and row, and the last result. Views read and write it instead of keeping their
own copies, so layer 12 chosen in Attention is layer 12 in Heads, Logit lens, Patching and
Steering, and a prompt typed in one view is the prompt in the others. Views keep a field of their
own only where it genuinely differs (Patching's corrupted prompt, Routing's index among the layers
that have experts, Perplexity's long text). Prompt fields use `PromptSync` (pull before drawing,
push after); a view's built-in example is never pushed, only what the user typed or chose. The
workspace is saved per model in `<settings>/workspaces/<hash>.json` and restored when the model is
opened again.

### Hand-offs — `ctx.open_in(view, Target)`

A `Target` names a view (its English name) and what to carry: layer, head, unit, token, tensor,
prompt, file, dataset row, glossary term, `run` (start at once) and `action` (one of the target
view's `act` actions with arguments). The shell carries it out after the frame: it pushes the
current view and selection onto the history, writes the target into the workspace, switches view
and calls `View::apply(ctx, &target)` (then `act` for `action`). ⌘[ and ⌘] go back and forward
with the selection restored exactly (`Workspace::restore`).

The UI for it is one component, `components::open_in_menu`: a small "Open in…" button (and a
right-click menu on the item) listing views — only those that apply to the open model
(`ctx.views_here`). It is on Attention, Heads, Tensors, benchmark misses and dataset rows; Hardware
uses header actions; the Tutorial glossary has "See it in …" (`components::terms::view_for`).

### Glossary terms everywhere

`components::terms::paragraph` draws a paragraph with glossary terms underlined; `header()` uses it
for every view's subtitle. Hovering a term shows its card (drawn by the shell last, above
everything); clicking opens it in the Tutorial's glossary. `MODELDIVE_TERM=id` forces a card for
snapshots. The Tutorial draws its own cards in its stage colours and discards the shared ones.

### Jobs

Everything slow runs in `jobs::Job` / `jobs::Stream` threads that report progress and appear in
the status bar. Work that runs the model uses `Job::spawn_model` / `Stream::spawn_model`: these
wait their turn (one model job at a time, the waiting job says so), refuse to start when free
memory is below what the open model needs (`jobs::set_need`, set every frame from
`hardware::job_need`: KV cache for 4,096 tokens plus one step for a text model; weights to load,
or rough fractions, for other kinds), and stop when cancelled while queued. Cancel is real: each
job thread installs its flag with `modeldive_engine::stop::install`, and the engine's long loops
(every layer of `Model::forward`, every node of a network run, every layer of the seq2seq,
Whisper and ViT encoders/decoders) call `stop::check()`; analysis jobs run through
`jobs::with_analysis`, which forwards the cancel to the analysis progress. The Tutorial's
measurement and Live's galaxy build run on the model queue. Clicking the activities in the status
bar opens the jobs popover with a Cancel button per job (`jobs::cancel(id)`; a running job stops at
its next progress check).

### Shared selection, beyond the inference views

Translate takes the prompt (`PromptSync`), the decoder layer and the chosen target token from the
workspace; Listen and See take the input file through `workspace::FileSync` (only files of their
kind: `AUDIO`, `PICTURE`); See also the layer. Live network syncs its tape layer with `ws.layer`,
the chosen node with `ws.unit` and an input file with `ws.file`. All of them implement `apply`
(file, prompt, `run`). Hand-offs added: Overview stats → Architecture/Hardware/Tensors/Health,
Architecture's repeated block → Attention/Heads/Logit lens/Tensors, Health issues → Tensors,
Experts → Routing (Routing maps the shared layer onto its expert layers), Compare rows →
Tensors/Health/Attention, media views → Architecture/Tensors/Tutorial, Live network node →
Tensors/Architecture/Tutorial. Attribution explains the next token after the shared token.

### Chart direction

Token axes follow the reading direction: in a right-to-left language the first token is at the
right and token labels sit on the right (Attention maps and bars, Logit lens columns, Patching
columns; `charts::heatmap_dir`). Numeric axes (layers, heads, values, experts) stay left to
right. Stages that keep their own geometry (Live, the seq views, the Tutorial stage) are left as
they are.

### Results store

`results::append(Record)` adds a run (`kind`, model, title, named metrics, free-form `detail`) to
`<settings>/results.jsonl`; `results::load(kind)` reads them back and `results::compare(a, b)` lines
up the metrics two runs share. Benchmark writes every run there (and still to its own
`benchmarks.jsonl` for its table); Live writes each finished generation (`generation`) and
Perplexity each measurement (`perplexity`). The status bar's History button opens
`shell::history`: every stored run, newest first; tick two of the same kind to compare them
metric by metric. Convert, Train and Edit should write their own kind.

### Components (`studio/src/components/`)

`header` / `header_actions` (title, subtitle with terms, trailing buttons), `empty`, `working`,
`error`, `error_retry`, `need_engine`, `prompt_box`, `layer_slider`, `head_picker`, `segmented`,
`stat`, `stat_link` (a stat that opens its view), `pairs`, `chips`, `legend`, `open_in_menu`,
`terms`, and:
- `table::Table` — the data table: sortable columns (numbers by value), only visible rows drawn,
  columns resized by dragging a heading edge, right-to-left column order, ↑ ↓ ⏎, tick boxes,
  "Open in…" on the chosen row (and right-click). Used by Tensors, Compare, Health, Benchmark
  history and Datasets rows.
- `playback::transport` — the playback bar (start, step back, play/pause, step, speed chips, a
  rail of plain progress, per-step ticks or segments, scrubbing, an extra slot). Used by Live,
  Live network and the Tutorial. (The media views replay nothing, so they have none.)
- `recorder` — the live / record / replay panel (6p): `panel(ui, ctx, r, wid, &Recording, &mut Replay)` draws
  a recording's curves up to the playhead, the note at that frame, the `playback` bar and Export (CSV, JSON,
  GIF); `chip` is the "● Recording · n frames" button that opens a view's run in Recordings. See
  "Live everywhere" below.
- `tokens` — the shared token position: `token_row` (the chosen token and "Open in…" to Live,
  Attention, Logit lens, Attribution, Patching, Tokenizer), `token_choices`, `chosen`. Positions
  count the start token when the model adds one, as the probes do.
- Tooltips: every tooltip goes through `Ui::tip(text, avoid)` / `tip_here` / `tooltip(rect, …)`,
  which place it beside the pointer without covering the described element and inside
  `tooltip_bounds`. All are RTL-aware (`ui.at`,
`ui.lead`, `ui.trail`). `views/mod.rs` re-exports the old names so views read the same.

### Shell

The sidebar groups views by `View::section()` — Inspect, Run, Understand, Evaluate, Data, then
Convert, Build, Train (empty until those views exist), Learn, App — lists only views that apply to
the open model, folds groups, filters (fuzzy, in the user's language and in English) and moves with
↑ ↓ ⏎ while the filter has focus; ⌘1…9 open the first nine listed. ⌘K opens the command palette:
every applicable view, every action of the current view (`View::actions`), back and forward.

## Adding a view

1. Make a type in `views/` and implement `View`: `name` (wrap in `mark(...)`), `group` or
   `section`, `hint`, `draw`; `applies` if it is not for text-generation models.
2. Use the components: start `draw` with `header`, get the engine with `need_engine`, show
   `working` / `error_retry` / `empty` while there is nothing to show; take the prompt with
   `prompt_box` and layers with `layer_slider` so the view follows the shared selection.
3. Implement `context` (what the assistant should know), `actions` + `act` (what the assistant,
   the palette, the API and MCP can ask — declare every action `act` handles, typed; see below), `apply` (what to do on arrival with a `Target`), and `selection` if the view
   selects something the workspace does not hold.
4. Run model work with `Job::spawn_model` / `Stream::spawn_model`; record finished runs with
   `results::append`.
5. Offer hand-offs with `open_in_menu` wherever the view shows a layer, head, token, tensor, prompt
   or row.
6. Add it to `views::all()`. Translate every new string (`tr`/`trf`/`mark`) into all 24
   `assets/lang/*.tsv` files; `cargo test -p modeldive-studio missing_strings -- --ignored
   --nocapture` lists what is missing (`MODELDIVE_LANG_CODE=xx`).
7. Check it with `modeldive snapshot MODEL "View" out.png` (also `MODELDIVE_LANG=ar`), a flow with
   `MODELDIVE_STEPS`, and `MODELDIVE_BENCH=30` (CPU per frame under 8 ms).

## The capability catalog: API, MCP, CLI and the assistant (2026-11-13)

Every feature of the app is one **capability** in `catalog/`: a stable name, a version, a
description written for an LLM reader (English, separate from UI translations), JSON Schemas for
its arguments and result, and flags (long-running, read-only, writes a file, uses the network,
model kinds). `catalog::build` makes the list from the app itself:

- `app_caps.rs` — the app: `app.*`, `model.open/close/current/config/family/hardware`,
  `views.list/current/context/open` (hand-offs), `history.back/forward`, `workspace.get/set`,
  `jobs.list/get/cancel`, `results.list/get/compare`, `snapshot.view`, `settings.get/set` (never
  secrets), `hub.search/info`, `tensors.list/stats/data`.
- `runners.rs` — the runners' core calls: `runner.generate` (tokens stream), `next_token`,
  `logit_lens`, `attention`, `tokenizer.encode/decode`, `runner.encode`, `classify`,
  `text_to_text`, `look`, `predict`. Their JSON builders are shared with the CLI commands
  (`modeldive encode/classify/t2t/predict` print exactly what the capabilities return).
- every view's `actions()` → `view.<view>.<action>`.

The same list is served by `server::api` (`POST /v1/call/<name>`, `GET /v1/capabilities`, jobs,
SSE events, snapshots, `GET /openapi.json` from `catalog::openapi`), by `mcp` (tools, resources,
prompts; stdio in `mcp::stdio`, Streamable HTTP in `server::mcp_http`), by the CLI
(`modeldive call|capabilities|mcp|serve|token`, `cli/src/api_cmd.rs`) and by the assistant
(`assistant::tool_specs` + `run_tool` call through the same queue). `catalog::docs` writes the
reference in `docs/api.md`.

**One owner, one queue.** The `Studio` lives on one thread and nothing else touches it:
`catalog::owner::Owner` holds the queue; server threads, the assistant's helper thread and the
Serve view's "Try it" send calls through a cloneable `Handle`. The window drains it once per
frame (`Studio::api_tick` at the end of `frame`; `busy()` is true while calls wait, so the window
wakes up); without a window `catalog::headless` runs a thread that owns a `Studio` and draws
frames off screen only while work runs (views advance their work when drawn). Each call is
validated against its schema (`spec::validate`), checked for paths (`util::readable` /
`writable`: no overwrite without `overwrite`, never the secrets folder), then run: quick ones
answer at once; long ones become **tasks** (`catalog::tasks`) polled each tick
(`catalog::pending`: `ViewWait` — the view not busy and its new app jobs finished, sending the
view's context as partial results; `JobWait` — a job on the model queue with progress and
token events; `OpenWait`; `WaitThen` for a runner still loading). Cancel marks the task; the
owner cancels its app jobs (`jobs::cancel`), which stop at the engine's next check. A view action
first shows its view (`Studio::go`), so the user sees what the agent does. Every call goes to the
audit log (Serve view → Calls, `GET /v1/log`).

**Server and security.** `server/mod.rs` listens on 127.0.0.1 only; `http.rs` is a bounded
parser for untrusted input (head 32 KB, 100 headers, body 16 MB, chunked bodies, timeouts,
fuzz-style test `never_panics`); the API and MCP need the bearer token
(`Settings::api_token`, Keychain or a 0600 file); non-local `Origin` → 403; no CORS unless
`MODELDIVE_API_CORS`; 32 connections; 1,200 calls/min. The window runs the server while
`settings.api_enabled` (Serve view switch + port); `modeldive serve` runs it headless.

### How a new view's actions become API/MCP tools

Declare them in `actions()` with the builder in `catalog/spec.rs`:

```rust
fn actions(&self) -> Vec<ActionSpec> {
    vec![A::new("select", mark("Choose a layer and head"), "Choose the layer and head to show (sets the Workspace selection) …")
        .int("layer", "Layer, from 0.").range(0.0, 4096.0)
        .choice("part", "Which attention.", &["encoder", "decoder", "cross"])
        .long()            // starts work: the call becomes a task with progress
        .kinds(&["text-generation"])  // narrower than the view's `applies`
        .returns("image", t("string", "…"))]
}
```

That is all: the palette entry (`label`, translated), the capability `view.<view>.<action>`
(arguments checked against the schema before `act` sees them), its OpenAPI operation, the MCP
tool `view_<view>_<action>` (annotations from the flags), the assistant's tool, and a line in
`docs/api.md` (regenerate with `modeldive capabilities --markdown`). Return what happened from
`act` in words; the result carries the view's `context()` afterwards, and `output_png()` when the
view made a picture, and `data()` (the view's own structured data: numbers, lists, the
selection) as `data`. `crates/cli/tests/catalog_guard.rs` fails if an action is missing from the
catalog, OpenAPI, MCP `tools/list` or `modeldive capabilities`, or lacks a description or schema;
if any view has no actions; and if a view's `act` handles a name (a string arm of its
`match action`, read from the source) that `actions()` does not declare.

### Who may call: client tokens, scopes, confirmation

`catalog/clients.rs` keeps named client tokens (SHA-256 only, `<settings>/secrets/clients.json`,
reloaded when another process changes it), each with scopes, expiry, rate limit, last use and
standing approvals; `catalog/scopes.rs` derives the scopes a capability needs from its flags
(`read_only` → read; `model./workspace./settings./views./history./results.` → modify; else run;
`+files` when it writes, `+network` when open world; `tokens.*` → admin);
`catalog/confirm.rs` (`Gate`) checks scopes and, while the window is open, asks the user
(`Confirmer`, drawn by `components/client_tokens.rs::sheet`) before changing/writing/network
calls from clients without a standing approval; unanswered questions time out as denials.
`server/mod.rs` authenticates every route (`Access`: clients, confirmer, the keyless-model-routes
switch, `--allow` ceiling), `server/api.rs` and the MCP core apply the `Gate` per capability. Jobs
are tied to calls exactly: `jobs::with_origin` tags the jobs a view action starts (and those
its view starts while drawing for a waiting call, via `Studio::view_origin`).

### MCP revisions

`mcp/mod.rs` is dual-era: `_meta` protocol version → `handle_modern` (2026-07-28: stateless,
`server/discover`, `resultType`, cacheable lists, `subscriptions/listen` via `Session::listen`
with tagged notifications); `initialize` → the legacy path. `server/mcp_modern.rs` is the
2026-07-28 Streamable HTTP binding (header validation, no sessions, listen streams);
`server/mcp_http.rs` the 2025-11-25 one (sessions, GET stream with `Last-Event-ID` replay from
a 256-event buffer). Resource watchers wait on `catalog::events` instead of polling.

## Drawing performance notes

- `Canvas::stroke_round_rect` visits only the band along the outline (four corner boxes and four
  edge strips on whole pixels; test `outline_bands_match_a_full_fill` checks it pixel-for-pixel
  against a full-box fill). Before, every pixel of the top/bottom rows and, in some processes, every
  pixel of the box went through the distance function — this was the Datasets regression.
- `Canvas::fill_dot` is a tight-loop small circle with integer blending (`blend8`), used for scatter
  points; `Canvas::copy` / `paste` save and restore a pixel box.
- `charts::cloud3d_cached` + `CloudCache` keep a drawn 3-D cloud between frames and redraw it when the
  camera, area or the caller's `version` (colours) change; while it turns by itself it redraws every
  third frame. Embeddings uses it and reads its projection JSON once (`Map`).
- Text fields (`ui::textedit`): caret and selection are kept in typed order and drawn where the
  glyphs are (`Text::span`), so RTL and mixed text place them right; arrows follow the screen in
  RTL text; Shift+arrows, ⌘A, click and drag select; typing replaces the selection.
- Testing hooks: flows take `open VIEW {json}`, `cancel`, `wait MS`; input scripts take
  `key shift+left|left|right|home|end|backspace`; `MODELDIVE_INPUT_FRAME=file.png` keeps the input
  script's own last frame; the real window takes `key …` / `type …` lines (real key-down NSEvents)
  through `post-events` (`native/.work/integrate2/window.sh`).
- Clippy: `cargo clippy --workspace --all-targets` is clean; style lints the code deliberately does
  not follow are allowed in `[workspace.lints.clippy]` in the root `Cargo.toml`.

## Models on Hugging Face (no local copy)

`core::remote` (all ours):
- `conn` — our own HTTP/1.1 client with keep-alive (pool of up to 8 idle connections per host,
  40 s idle limit; chunked and content-length bodies; every size and header bounded; cancel and
  deadline checked every 200 ms of socket wait). TLS from the OS: Secure Transport on macOS
  (verifies the chain and host name), OpenSSL found with dlopen on Linux (`SSL_set1_host`);
  Windows and any transport failure fall back to curl. `MODELDIVE_HTTP=curl` forces curl,
  `MODELDIVE_HTTP_LOG=1` prints one line per request (time, status, bytes, range, host).
- `http` — GET / byte-range GET (native first, curl fallback; downloads to a file stay on curl for
  resume) with retries (0.5–4 s backoff on network errors, 429, 5xx), cancel
  (polls `core::stop`, kills curl), redirects followed (HF `resolve/` → CDN / Xet bridge; the signed
  CDN URL is reused for ten minutes), User-Agent "ModelDive", token only to Hugging Face hosts and
  only through a 0600 curl config file. Errors are typed (`RemoteError`: offline, timeout, gated,
  unauthorized, not found, corrupt, cancelled…); `studio::remote::explain` words them.
- `cache` — 1 MB blocks on disk under `<settings>/hub/blocks`, keyed by URL + etag (LFS sha256 /
  git blob id), LRU with the cap from Settings (`hub_cache_mb`, default 4 GB), plus a small
  in-memory LRU. What is on disk is tracked in `blocks/index.tsv` (key, block, size, last use;
  rewritten every 64 additions and at eviction; rebuilt by one scan when missing), so eviction never
  walks the folder. `RemoteFile::read_at` fetches runs of missing blocks in one request with an
  adaptive read-ahead (1 block after a jump, doubling to 16 while reads run on sequentially;
  ≤ 64 MB per request); a small read (≤ 64 KB) in an unfetched block goes through `peek` instead
  (16 KB pages; a run that follows the previous one grows to 64 pages per request), so a shard's
  30 KB header costs 32 KB, not 2 MB. `read_all` (stream into memory) splits the file into 8 MB
  parts fetched on 4 connections at once, each part exactly once.
- `hub` — `hf://owner/repo[@rev][/path]` and Hub URLs (`parse`), models API (search, repo info with
  sizes, refs, README card summary; answers cached for offline), `choose_files` (config + tokenizer
  + one weights set; GGUF variant; ONNX + external data; diffusers components; sentence-transformers
  modules), `materialize` → a **stub folder** `<settings>/hub/repos/owner--repo/<commit>/`: small
  files fetched whole, weights as sparse placeholders listed in `.modeldive-remote.json`.
  `readers::open` accepts `hf://…` / Hub / https URLs directly (CLI and snapshots too).
- `Blob::open` and `map::Mapping::open` recognise placeholders: reads go through the block cache, so
  every reader works unchanged and fetches only what it touches; mapping fails unless the user
  chose "stream into memory" (`remote::set_stream`), then the file is fetched into RAM
  (`Mapping::from_vec`). ONNX files on a server are parsed from a skeleton (`readers::onnx_skim`):
  raw_data is skipped and turned into external-data references to the same remote file; field
  reads go through one aligned 16 KB window, Constant node tensors over 4 MB lose their values in
  the skeleton (the reader keeps Constants ≤ 1 M values anyway). Remote ONNX files over 2 MB are
  skimmed; smaller ones are read whole.
- `analysis::scan::diff` with a remote side compares the first 4,096 values of each tensor
  (`"sampled": true`), fetched on 8 connections up front.
- `Source::for_each_chunk` samples (16 evenly spaced chunks) tensors > 64 MB that are still remote;
  `analysis::stats` marks such results `"sampled": true`.
- `local_copy::keep` — "Keep a local copy" into the standard HF cache layout (`models--o--r/blobs`,
  `snapshots/<sha>` with relative `../../blobs/<id>` links, `refs/<revision>`); LFS files named by
  sha256, small files by their git blob id (SHA-1 of "blob N\0"+bytes, as huggingface_hub does);
  resumable; only on the user's click. `hub::open_spec` opens a complete local snapshot of the
  revision's commit as a normal folder (no stub, no range requests), offline too via `refs/`.
- Token: Settings → Keychain service "ModelDive" account `huggingface` (or a 0600 file); reads also
  honour `HF_TOKEN` and `~/.cache/huggingface/token` read-only. Hosted inference uses only the token
  stored in the app.

Studio: `shell::hub::HubBrowser` ("Open from Hugging Face…": welcome button, ⌘K, `MODELDIVE_HUB=`)
— search with sort/task/library filters, recent and starred repos (settings), repo page (card, licence,
tags, revisions, GGUF variant, ticked files), token field. `Opened.remote: Option<RemoteModel>`:
nothing runs until the user chooses in `components::remote::run_choice` (shown by `need_engine` and
the media / Live network views, hardware estimate first): Stream into memory, Use hosted inference
(preset "Hugging Face (hosted)", OpenAI-compatible router, `views::hosted::HostedChat` in Chat;
Benchmark's cloud comparison uses the selected provider), Keep a local copy. Status bar: "Hugging Face
· read X of Y" and the fetch in flight (cancel through the jobs popover). Test hooks:
`MODELDIVE_REMOTE_MODE=stream|hosted`, `MODELDIVE_HF_ROUTER`, `MODELDIVE_HUB_ENDPOINT`,
`MODELDIVE_STREAM=1` / `MODELDIVE_OFFLINE=1` (CLI), `modeldive hub search|info|open|tensor|compare|keep|fetch|family`
(`fetch` = stream the largest weights file to memory and report MB/s; `family` = registry verdict
from the API + small JSON files). The app window and every CLI path argument accept `hf://…`.
`MODELDIVE_COMPARE=path|hf://…` starts Compare at once (snapshots). Sidebar and ⌘K list views
through `shell::sidebar::listed`: runnable families keep each view's `applies(kind)`; inspect-only
families get the model pages, the views every model has and the family's registry `views`, plus the
note "Inspect only — runner not built yet". Overview's "Memory to run" card shows "On Hugging
Face · read X of Y" (small files counted). A hosted remote model runs Benchmark's question suites
on the hosted provider only.
Loopback test: `core::remote::tests` (fake Hub with range support: header-only open, cache hit,
offline, stream mapping, cancel, gated error) and `native_client_keeps_connections_and_streams_in_parallel`
(keep-alive server: five ranges on one connection, chunked body, relative redirect, parallel
`read_all` with nothing fetched twice).

## Model families

`engine::family` — the registry (`FAMILIES`, ~450 transformers `model_type`s, diffusers / GGUF /
pipeline-tag / library / ecosystem-file / ONNX-op / tensor-name tables) and `detect_from(&Evidence)`
→ family, evidence, confidence. Overview shows it. Coverage table: `cargo test -p modeldive-engine
coverage_report -- --ignored` → `../research/coverage.md`.

## Adding a format reader (2026-11-11)

1. Sniff: add a check to `core::readers::identify(head, name)` (magic bytes first, extension only to break ties). Unknown files open as `opaque::open_unknown` (hex + strings preview); device-compiled engines (TensorRT, RKNN, Hailo, SNPE, Edge TPU) as `opaque::open_compiled`.
2. Parse with the shared, bounds-checked decoders in `core/src/codec/` (`flatbuf`, `hdf5`, `ubjson`) or `readers/pickle` (never executes; NumPy/joblib stand-ins keep `__args__`/`__state__`/`__data__`).
3. Small formats return a `readers::memory::MemorySource` (tensors decoded at open, ≤ 2 GB).
4. A graph is ONNX-style JSON (`nodes` with ONNX op names, `Constant` nodes for lowering constants, `inputs`/`outputs`; set metadata `opsets.ai.onnx = 17`). `engine::graph` runs it unchanged. Classical ML lowers to ONNX-ML ops in `engine/src/graph/ml.rs` via `readers::tabular::Trees`.
5. Register the id in `identify`, `open_file`, `NO_MLX`; add a generator to `research/test-models/make_formats.py` (fixtures < 200 KB are copied to `crates/core/tests/fixtures/`, which `tests/formats.rs` opens, truncates and bit-flips).

### Classical models and quantised TFLite (2026-11-11, round two)
- `codec/npickle.rs` turns pickle stand-ins into NumPy arrays (`_reconstruct` state, protocol-5 `_frombuffer`, joblib `NumpyArrayWrapper` incl. object arrays pickled inline, structured dtypes with named fields). `readers/sklearn.rs` rebuilds estimators from those arrays and lowers them to ONNX / ONNX-ML ops (a pipeline is a chain; ColumnTransformer is Gather + Concat; KMeans is exact squared distances + ArgMin). `readers/catboost.rs` (.cbm FlatBuffer + JSON, oblivious trees expanded), `readers/pmml.rs` (with `codec/xml.rs`), XGBoost legacy binary is converted to the JSON layout in `readers/xgboost.rs`; LightGBM categorical splits become BRANCH_EQ chains.
- Tree nodes must be emitted root first: `engine::graph::ml::trees` takes each tree's first node as its root.
- Quantised TFLite: the graph stays in real values; after every op writing an int8/uint8/int16 tensor the lowering inserts a fake-quant chain (divide by scale, round half away from zero, add zero point, clamp, back to real), int32 biases are dequantised, quantised graph inputs are dequantised and quantised graph outputs are returned as integers like the interpreter.
- Live network for classical models (`studio/src/views/live_net_ml.rs`): computed synchronously when the row or chosen features change (never per frame); the row comes from the shared Workspace file + row. Playback steps through trees (or features).
- Tests: `crates/engine/tests/formats_run.rs` runs every fixture with expected outputs against its reference and builds + runs truncated / bit-flipped copies (time-bounded via the step callback). Allocation sizes taken from files are capped (`Trees::publish`, legacy XGBoost node counts).

### Formats round four (2026-11-11): Part 1 fixes
- Family evidence: `family::evidence_for_path(path)` — when one file is opened, other standalone model files in its folder are dropped from the evidence (repo-layout files stay); both `kind::detect` and the Overview use it.
- Names: classical readers call `readers::tabular::set_names(source, features, classes)`, which writes `extras.feature_names` / `extras.class_labels` (class labels fall back to the classifier node's `classlabels_*`). `Network::feature_names` and `labels` pick them up (`names_from`); Overview tree importances and Live network rows show them.
- Allocation caps: `graph::ops::checked_numel(shape, op)` (`MAX_ELEMENTS` = 2^28) guards every op whose output size comes from run-time shape values (ConstantOfShape, Expand/Fill, Tile, Range, Pad, Resize/Upsample, OneHot, ListSetItem, batched Gather); `hostile_shape_constants_are_refused` in `engine/tests/formats_run.rs` checks each.
- Sub-byte weights: Core ML `unpack_bits` (uint1…uint6, int4, LSB first) and `constexpr_lut_to_dense` (iOS16 attributes and iOS18 per-block tables); OpenVINO `unpack_low_bits` (u4/i4 low nibble first, u1 MSB first — checked against OpenVINO inference).
- Compressed joblib: zlib / gzip / old `ZF` through `readers::inflate::inflate_max` (bounded output); xz/lzma and bz2 are named in the error.

### TensorFlow, Core ML and OpenVINO (2026-11-11, round three)
- Shared decoders: `codec/proto.rs` (protobuf wire format, one level at a time, packed/unpacked repeats, maps) and `codec/sstable.rs` (LevelDB tables: footer magic, index block, prefix-compressed entries, Snappy via `datasets::compress`). `codec/xml.rs` (from PMML) reads OpenVINO IR.
- `readers/tensorflow.rs`: `tf_savedmodel` (folder or `saved_model.pb`), `tf_graphdef` (frozen `.pb`), `tf_checkpoint` (`.index` + `.data-NNNNN-of-NNNNN`). Variables come from the bundle; in TF2 SavedModels each concrete function's `bound_inputs` (SavedObjectGraph) name object nodes, and the checkpoint's `_CHECKPOINTABLE_OBJECT_GRAPH` gives those nodes' keys, so captured resource arguments resolve to tensors named after `SavedVariable.name` (duplicate copies Keras saves are merged). The graph is flattened: (Stateful)PartitionedCall bodies are inlined with a prefix, Identity/ReadVariableOp become aliases, function references `node:arg:i` map through an output-offset table (FusedBatchNorm, TopKV2, Unique). Only what the serving signature's outputs need is lowered (iterative DFS). Frozen-graph Consts with > 16 float values become tensors. NHWC conv/pool are wrapped in transposes; HWIO filters → OIHW, depthwise [H,W,C,M] → [C*M,1,H,W]; SAME → `auto_pad SAME_UPPER`. Control flow: `While` becomes an ONNX `Loop` (the cond function is lowered once on the initial values in the outer graph and again inside the body after the body function, so the body returns (cond, vars…)); `If` becomes `If` with branches that read outer values. Nested graphs are lowered by `lower_in` with a shared temp counter and the outer shapes/constants as seeds. TensorLists (tf.while_loop TensorArrays) are tensors with the list on axis 0: Reserve → empty, FromTensor/Stack → Identity, GetItem → Gather, SetItem → the engine's `ListSetItem` (grows the list).
- `readers/coreml.rs`: `coreml` (`.mlmodel`) and `coreml_package` (`.mlpackage`: Manifest.json → `Data/<path>`, `weights/weight.bin` blobs with 64-byte metadata records, sentinel 0xDEADBEEF). MIL ops lower one by one (const values inline or from the blob, `constexpr_affine_dequantize` folded at open); NeuralNetwork layers run on NCHW with a batch axis added to [C,H,W] inputs (image scaler preprocessing applied); tree ensembles (root first, breadth first) and GLMs become ONNX-ML ops, pipelines chain sub-models by feature name. Metadata: author, licence, description, user-defined keys, typed inputs/outputs, image preprocessing.
- `readers/openvino.rs`: `openvino` (`.xml` + `.bin`; opening the `.bin` opens its `.xml`). Const layers first (> 16 float values → tensors), then layers in file order; port dims give ranks and Interpolate targets; GroupConvolution weights [G,O/G,I/G,k…] are reshaped; GRU/LSTMSequence map to ONNX GRU/LSTM (OpenVINO LSTM gates f,i,c,o reordered to i,o,f,c; GRU `linear_before_reset` bias [4h] split into W/R biases).
- Fixture folders (SavedModel, .mlpackage) live in `crates/core/tests/fixtures/` too; both mutation tests copy a folder and mutate each file inside, and copy companion files (`.bin`, `.data-*`) beside mutated copies.
- `modeldive graph MODEL` prints the lowered graph JSON; `cargo run -p modeldive-engine --example trace_net MODEL INPUT` prints each node's output shape (debugging lowerings).
- Generators: `research/test-models/make_formats3.py` (venv `native/.work/formats3/venv`: tensorflow 2.21, keras 3.15, coremltools 9.0, openvino 2026.4); expected outputs are each library's own inference.

### Formats round five (2026-11-12): Caffe, Darknet, NCNN, MNN, MXNet, PaddlePaddle, text protos
- Shared pieces: `codec/textproto.rs` (protobuf text format: parse to a field tree; `encode` to the wire format with a field table, `decode` from it — one reader serves both encodings) and `readers/netbuild.rs` (`Net`: the ONNX-style graph builder these readers share; named weights always become source tensors, reshaped in the graph when the stored shape differs).
- `readers/caffe.rs`: `.caffemodel` (binary NetParameter) and/or `.prototxt` (`X.prototxt`, `X_deploy.prototxt`, `deploy.prototxt` beside it); V2 `layer` and legacy V1 `layers` (enum types mapped to V2 names, legacy num/channels/height/width blob dims). The prototxt gives the structure, the caffemodel the blobs (by layer name). In-place layers get fresh value names. Pooling keeps Caffe's ceil rounding (ONNX `ceil_mode` + the last-window-starts-inside rule), AVE pooling counts padding; BatchNorm divides mean/var by the stored scale factor. Field numbers from BVLC caffe.proto.
- `readers/darknet.rs`: `.cfg` + `.weights` (header major/minor/revision; `seen` u64 when major*10+minor >= 2). Conv = biases, [scales, mean, var], kernel; connected = biases, weights, [bn]. Batch norm uses sqrt(var + 1e-5) (AlexeyAB blas.c; OpenCV's importer uses 1e-6 — the generator checks OpenCV against that variant). maxpool padding defaults to size-1 split low/high; [yolo] applies the logistic to x, y, objectness and classes (w, h raw); [region] adds a per-anchor class softmax. Boxes are not decoded.
- `readers/ncnn.rs`: `.param` text or `.param.bin` (layer type indices = ncnn's `ncnn_add_layer` order in src/CMakeLists.txt) + `.bin`. "Auto" weights are tagged: fp16 0x01306B47, bf16 0x01348B83, int8 0x000D4B38 (dequantised with the stored per-channel scales; activations not quantised), raw 0x0002C056, any other non-zero tag = 256-float table + u8 indices, zero = raw. Blobs have no batch axis: ncnn axis a = ONNX axis a+1; per-channel vectors broadcast as [C,1,1]. Deconvolution weights are stored [out, in/g, k, k] and transposed in the graph. Layers with unknown weight layouts stop the lowering (the rest of the .bin would be misread).
- `readers/mnn.rs`: FlatBuffer Net (slots from schema/default/MNN.fbs; a union takes two slots). NC4HW4 is NCHW in memory, so ConvertTensor is an identity (NHWC → transposes); Convolution2D/Pool/Interp/Select/StridedSlice (ONNX-style `fromType`)/SliceTf/Shape/Rank lower to ONNX ops. Raster, quantised (IDSTQuan) and external weights are listed with a graph note, not run.
- `readers/mxnet.rs`: `X-symbol.json` + the last `X-NNNN.params` (NDArray list magic 0x112; arrays V1 0xF993FAC8, V2/V3 0xF993FAC9/A with storage type, legacy u32 dims; `arg:`/`aux:` prefixes dropped). BatchNorm honours `fix_gamma` (default true: gamma = 1) and the 1e-3 default eps; `pooling_convention: full` = ceil mode. Input shape from the data variable's `__shape__`, else guessed from the first layer.
- `readers/paddle.rs`: `.pdmodel` / `__model__` (ProgramDesc, framework.proto) + `.pdiparams` (persistable dense vars in sorted name order: u32 version, LoD levels, u32 version, i32 desc size, TensorDesc, data) or one file per var; `.pdparams` dygraph state dicts via the safe pickle reader (tensors only). Var shapes from the program give ranks (elementwise `axis` broadcasting, flatten/mul reshapes). Paddle 3 PIR JSON programs are not read.
- TF `saved_model.pbtxt`: parsed with `codec/textproto` and encoded with a field table (`tensorflow.rs`, mod `pbtxt`) so the SavedModel reader runs unchanged.
- Generator `research/test-models/make_formats5.py caffe|darknet|ncnn|mnn|mxnet` (venv `native/.work/formats5/venv`: cv2 4.11 from the repo .venv, ncnn, MNN 3.6.2), `paddle` (venv `native/.work/formats5/pd26`, paddlepaddle 2.6.2), `tfpbtxt` (formats3 venv). Caffe and Darknet files are written from the specs and checked against a NumPy implementation and cv2.dnn; MXNet is fixture only (NumPy).

### Formats round six (2026-11-12): archives, JAX, MATLAB, ExecuTorch, legacy GGML, ORT
- **Decoders** in `core/src/codec/`: `bzip2.rs` (full bzip2 incl. block CRC), `xz.rs` (LZMA, LZMA2, `.xz` container with CRC32 check, "LZMA alone"), `msgpack.rs` (zero-copy tree; binary payloads stay offsets). Every decoder takes an output `limit`; round trips against Python's `bz2`/`lzma` in `core/tests/codecs.rs` (data in `core/tests/codec_data/`, outside the fixture folder). joblib's xz/lzma/bz2/lz4 files decompress through them (`sklearn::decompress`).
- **Archives** (`readers/archive.rs`): zip, tar (ustar/GNU/pax), .tar.gz/.tgz/.tar.bz2/.tar.xz, lone .gz/.bz2/.xz, TorchServe `.mar`. Members become a stub folder in `$TMPDIR/modeldive-archives/<hash>/` like a Hub stub: members ≤ 1 MB written whole, larger ones are placeholders (first 64 KB, for sniffers) registered in `archive::lookup`, which `Blob::open`, `Mapping::open` and `head_bytes` consult — bytes come from the archive (stored zip member, plain tar: a window, so remote archives stream too) or memory (deflated members, compressed tars; ≤ `MAX_EXPANDED` = 2 GB total, ≤ 100 000 members, unsafe names skipped). The inner reader keeps its own `format()`; `metadata.archive*` says where it came from. Picks: `.mar` manifest `serializedFile`; a folder format (SavedModel, mlpackage); a folder with `config.json` or checkpoint shards; else the largest recognised file.
- **`readers/plain.rs`**: a `PlainSource` (tensors at offsets, `Enc::Plain/PlainBe/Ggml/GgmlLegacy`) shared by flax, equinox, executorch, ggml_legacy, llama2c, ort.
- Readers: `flax.rs` (flax msgpack ext types 1/2/3, chunked arrays listed; Orbax folders listed from `_METADATA` — OCDBT+zstd values not decoded; Equinox `.eqx` = consecutive `.npy`), `matlab.rs` (v5/v7 incl. miCOMPRESSED, structs, cells, logical, char→metadata, sparse listed, complex → `.real`; column-major reordered; v7.3 → HDF5 reader), `executorch.rs` (field slots from executorch's own `program.fbs`; constants from constant_buffer or constant segment; named_data blobs; operators/delegates in metadata), `ort.rs` (slots from onnxruntime's generated `ort_flatbuffers_py`), `ggml_legacy.rs` (ggml/ggmf/ggjt v1–3/ggla/ggsn; llama and whisper headers; legacy Q4_0/Q4_1/Q8_0 f32-scale and interleaved-nibble layouts, Q4_2/Q4_3), `llama2c.rs` (claimed only on an exact size match). `torch.rs` reads legacy raw-pickle (pre-1.6) files. HDF5 (`codec/hdf5.rs`): dense link storage (fractal heap + v2 B-tree name index, depth ≤ 1), layout v4/v5 chunk indexes (single, implicit, fixed array unpaged, extensible array without super blocks, v2 B-tree depth ≤ 1), LZF decoded, SZIP/Blosc/LZ4/Zstd filters named in the error. SVC `probability=True`: `prob_a/prob_b` on SVMClassifier, Platt + libsvm multiclass coupling in `engine/graph/ml.rs::platt`.

## Encoder-only runner (2026-11-12)
`engine::encoder` (one file) runs BERT, RoBERTa/XLM-R/CamemBERT (positions offset past `pad_token_id`), DistilBERT, ELECTRA (`embeddings_project`) and ALBERT (factorised embeddings, shared layer groups) from safetensors/PyTorch via `Linear` (mapped f16/bf16/f32). Heads are found by tensor names: MLM (tied decoder), `classifier`/`pre_classifier`/`classifier.out_proj` (+ BERT pooler, tanh), token classification (`architectures` ends `ForTokenClassification`), `qa_outputs`; with no head (or `modules.json`) it is an embedder (sentence-transformers Pooling cls/mean/max/lasttoken → Dense → Normalize). `forward(text, pair, keep)` returns per-layer states and heads×n×n attention; `crate::stop::check()` per layer; long texts are truncated keeping the closing separator. Tokeniser: `engine::enc_tok` (WordPiece with BERT normaliser — lowercase, accent stripping by a Latin table + Mark category, CJK spacing — and BertPreTokenizer punctuation; byte-level BPE through `Tokenizer`; Bert/Roberta/Template post-processors). `ModelKind::Encoder` (kind.rs) → studio `Opened::encoder()` → view `views/encode.rs` (task tabs from the head; Live stage: whole layers revealed at once, both-way attention arcs around the focus token, logit-lens guess per layer, pooled-vector convergence; embedder 2-D MDS map with cosine lines). Benchmarks `studio::bench_encoder` (STS-B Spearman, SST-2/MRPC accuracy, SciFact-mini nDCG@10, speed) via `modeldive bench MODEL SUITE N`. CLI `modeldive encode MODEL TEXT [PAIR]`. Fixtures `engine/tests/fixtures/runners1/` (make_runners1.py), test `encoder_parity.rs`, script `research/test-models/parity_runners1.py [--real]`.

## Encoder round two (2026-11-12)
- Unicode: `engine::ucd` (generated by `research/test-models/make_unicode.py` from Python unicodedata 15.0: decompositions, combining classes, compositions, P/Mn/Zs/C/S ranges) and `engine::unorm` (NFD/NFC/NFKD/NFKC, approximate grapheme clusters).
- Tokenizers: `engine::tok_pipe` (tokenizer.json normalisers and pre-tokenisers with the library's split behaviours) + `engine::enc_tok` (added tokens normalized/raw with lstrip/rstrip, WordPiece / Unigram via `spm::SentencePiece::from_parts` / BPE, generic TemplateProcessing; spm.model-only folders, DeBERTa ones via transformers 5's converted pipeline). `spm::map_chars` = HF `Precompiled` (grapheme-wise, shortest-prefix rule).
- Architectures: `encoder.rs` holds embeddings, the post-norm BERT body (`PosBias`: BERT relative_key(_query), MPNet buckets) and the heads; `enc_attn.rs` biased/windowed attention and bucket functions; `enc_deberta.rs` (c2p/p2c, log buckets, shared keys, conv); `enc_modern.rs` (RoPE per layer type, local windows, GeGLU, final norm, mean/cls classifier); `enc_gguf.rs` (llama.cpp `bert` GGUF renamed to HF names through a `Renamed` Source, WPM vocab → WordPiece).
- Studio: `views/probe.rs` lets Attention, Heads (`classify_encoder`) and Logit lens (through the MLM head) run on encoders; Encode has a Rerank tab (`rerank` action: cross-encoder logits or embedder cosine); Benchmark lists the encoder suites for encoders; Tutorial encoder lessons measured by `views/tutorial_enc.rs`.
- Tests: `engine/tests/encoder_runners2.rs` + fixtures `runners2/` from `research/test-models/make_runners2.py`; script `parity_runners2.py [--real]` (real tokenizers in `native/.work/runners2/real_tok`). CLI `modeldive enc-tokenize FOLDER LINES.txt`.


## Encoder–decoder (text-to-text) runner (2026-11-12)
`engine::seq2seq` is the facade (open, tokenise, `generate_live` with events, the older
`translate_live` per-token report, teacher-forced logits); the work is split into small modules:
- `s2s_arch`: one `Weights` layout for Marian, BART, mBART (cc25 / 50), Pegasus, BlenderBot(-small),
  M2M100/NLLB and T5 (v1.0, v1.1/Flan, mT5, ByT5). Differences are data: positions (sinusoids,
  M2M sinusoids with offset pad+1, learned tables with offset 2 or 0, T5 relative buckets),
  pre/post-norm, layernorm_embedding (BlenderBot-small's decoder applies it before positions),
  embedding scale, T5 RMS norm / unscaled attention / `d_model^-0.5` before a tied head
  (`scale_decoder_outputs` from transformers 5 configs; mT5 never scales), gated GELU,
  `final_logits_bias`. Optional tensors are detected by name.
- `s2s_run`: encoder pass, cross-attention K/V cached once, batched decoder steps over several
  sequences with per-sequence KV caches (beams), probes (self/cross attention, norms, layer
  states for the logit lens).
- `s2s_gen`: transformers' processors in its order (repetition penalty, no-repeat n-grams, bad
  words, min length, forced BOS/EOS, suppress), greedy, sampling, and the 4.50+ vectorised beam
  search (top 2·beams, finished scores `sum/len^lp`, early stopping true/false/"never",
  `renormalize_logits`). `with_options` reads generate kwargs from JSON.
- `s2s_tok`: Marian's two SentencePiece models + vocab.json, M2M100's vocab.json + spm with
  fairseq language codes, any tokenizer.json via `enc_tok` (T5, BART, mBART, NLLB…), ByT5 bytes;
  language-code styles (suffix for mBART cc25, prefix + forced BOS for mBART-50/M2M/NLLB).
Studio: the Translate view became **Text to text** (`views/media.rs` + `views/t2t_controls.rs`:
task presets, language pickers, beams slider, live beams panel). Benchmarks in
`bench_t2t.rs` (FLORES-101, WMT14, CNN/DM, XSum, speed) with metrics in `text_metrics.rs`
(sacreBLEU BLEU/chrF and rouge-score ROUGE, checked to 1e-14). Tutorial's beam scene draws a real
4-beam search (`SeqData::beams`). CLI: `modeldive t2t MODEL TEXT [json]`, `modeldive score HYP REF`,
`modeldive bench MODEL "FLORES-101" N [prefix]`. Fixtures: `research/test-models/make_runners3.py`
→ `engine/tests/fixtures/runners3` (test `s2s_runners3.rs`); `parity_runners3.py [--real|--metrics]`.


### Encoder–decoder leftovers (2026-11-12, Part 0 of round four)
- `views/probe.rs`: `Probe::S2s`, `Part` (encoder self / decoder self / cross), `S2sPass` built by
  `s2s_pass` (greedy, ≤32 tokens) or `s2s_forced` (teacher-forced output via `Seq2Seq::replay`):
  full heads × rows × cols maps per layer and a decoder logit lens (`Seq2Seq::lens_top`), its first
  row the decoder inputs' unscaled embedding rows through the final norm and head (learned positions
  of BART-style models left out). Attention takes non-square maps (rows = decoder inputs, columns =
  source for cross); acts `select {"part":"encoder|decoder|cross"}`. Heads: `classify_s2s` (random
  pieces twice: encoder reads them, or the decoder writes them teacher-forced), act `part`.
- `views/live_t2t.rs`: Live view's style for `ModelKind::Translation` (stage drawings from
  `tutorial_seq_draw`, measured by `tutorial_seq::measure_translation_of` on the user's text).
- Text to text: after a beam search the target chips are replaced by a replay of the chosen beam
  (`TEvent::Final`). Hardware: `seq2seq_needs` from config.json. Top-bar chip:
  `shell::topbar::chip_label` (family name first; tests over every family × kind).

## Hierarchical image backbones (2026-11-14)

`engine::bb` puts Swin / Swin-v2 (`bb_swin`), ConvNeXt / ConvNeXt-V2 and ResNet (`bb_conv`) inside a
`vit::Vit` (field `backbone`; `Vit::forward`, `embed_patches`, `layers`, `describe` delegate), so See,
`classify`, the image benchmark, the Tutorial measure and Hardware take them unchanged. Detection:
`bb::supports` (model_type swin/swinv2/convnext/convnextv2/resnet, timm swin_*/swinv2_*/convnext*/
resnet18…152). Feature maps are pixel-major `sd_nn::Map`; dense convs are `sd_nn::Conv` (batch norm
folded at load), ConvNeXt's depthwise 7×7 calls `graph::ops::conv` (grouped direct kernel). Swin window
attention: a slot table (window, position → token or padding) built per block covers both orders
(transformers pads then rolls; timm rolls then pads), masks -100 (-200 for transformers v2, which adds
it twice), v1 relative table or v2 continuous bias MLP (16·sigmoid, log-spaced coords, pretrained window)
with cosine attention × clamped logit scale. Window/shift: transformers v1 clamps at run time,
transformers v2 from the configured resolution, timm from the given grid. Each block reports maps on
its own grid, upsampled to the stem grid (4 px cells) and normalised to sum 1: Swin per head (focus
cell's row inside its window, or attention received), convs one map (residual-branch size, or cosine
likeness to the focus cell). Preprocessing: `ConvNextImageProcessor` (`crop_pct`, < 384 shortest
edge / crop, also bare `size` numbers). Fixtures: `make_runners4.py backbones`.

## Vision transformers (2026-11-12)

`engine::vit_core` holds what vision transformers share: `PatchEmbed` (a conv whose stride is its
kernel = one matrix product per patch, `3 × H × W` input), `resize_grid` (position tables to another
patch grid as torch's `interpolate` does it: `Bicubic` a = -0.75 with clamped borders,
`BicubicAntialias` = Pillow weights a = -0.5 as `antialias=True` uses, `Bilinear`), `Block`
(pre-norm; `project` → q/k/v, `finish` adds the projected attention and the `Ffn` with optional
layer scales; `forward` for full attention with an optional per-head additive bias), `Ffn::Mlp` /
`Ffn::Glu` (separate gate/up or DINOv2's packed `weights_in`), `fuse_qkv` (separate query/key/value
tensors into one matrix; a missing bias is zero, as BEiT's key). The Qwen2.5-VL encoder (`vision`)
uses `Block` (RMSNorm + SwiGLU) with its own rotary and window steps between `project` and `finish`.

`engine::vit` runs ViT/DeiT/DINOv2/DINOv2-with-registers/BEiT/data2vec-vision from transformers
folders (prefix `vit.`/`deit.`/`dinov2.`/`beit.` or bare) and timm `vit_*`/`deit_*` checkpoints
(`patch_embed`, `cls_token`, `reg_token`, `dist_token`, `pos_embed`, `blocks.N`, `norm`/`fc_norm`,
`head`/`head_dist`; heads from `model_args.num_heads`, else the size word in the name). Tokens are
`[class][distillation][registers][patches]`; which prefix tokens own a position row is inferred
from the table length (timm `no_embed_class`). Resampling: transformers ViT/DeiT/DINOv2 bicubic,
DINOv2-with-registers and timm antialiased bicubic, BEiT's relative table bilinear. Heads: class
token; DeiT teacher = mean of class and distillation heads; DINOv2 classifier on class ‖ mean of
patch tokens (registers excluded); BEiT and timm `avg` on the mean of patches then `fc_norm`.
`Output` = last hidden state (after the final norm), `pooled` (= transformers' `pooler_output`, or
timm's pre-logits), `features`, `logits`; `Layer.heads` is the focus query's attention per head
over the patch grid. CLI: `modeldive classify MODEL IMAGE [PIXELS.f32]`, `classify MODEL --pixels
F.f32 H W`.

`engine::vit_prep::Prep` reads `preprocessor_config.json` (per-class defaults for keys a file
omits: ViT exact 224 bilinear; DeiT 256 → crop 224 bicubic; Bit/DINOv2 shortest edge, crop, bicubic;
BEiT 224 bicubic) or timm `pretrained_cfg` (shortest edge `floor(size / crop_pct)`, centre crop with
torchvision's rounding). Resizing is `image::Image::resize_with`, a port of Pillow's Resample.c:
`precompute_coeffs` (antialias by widening the support), fixed-point 8-bit coefficients
(22 fraction bits), horizontal then vertical pass, `clip8`; filters nearest/box/bilinear/hamming/
bicubic/lanczos. It is exact against transformers' Pillow backend (`*ImageProcessorPil`) and
timm's transforms; transformers 5's default torchvision backend differs by ≤1 level on <1% of
values. The Qwen2.5-VL path uses the same resize (was f32 weights before).

Studio: `Opened.vit` job + `Opened::vit()`, `Opened.image_classifier` (kind VisionEncoder and
`vit::supports(config)`); the See view delegates to `views/see_vit.rs` for those (picture dimmed
where the chosen layer/head does not look, head tiles, top-5 label bars or the pooled embedding).
`MODELDIVE_SEE_HEAD=n` picks a head for snapshots. The picture is resampled once to its device size
(drawing a smoothed 224-px picture every frame cost ~13 ms). Fixtures: `research/test-models/
make_runners4.py` → `engine/tests/fixtures/runners4` (test `vit_runners4.rs`), real check
`parity_runners4.py --real`.

### Contrastive image–text models (2026-11-12)
`engine::clip::Clip` = image tower (`Arc<vit::Vit>`, built by `vit_clip` with `Arch::Clip|Siglip`: optional
`pre_norm`, `norm_pool_only` for CLIP's post-norm on the class token, `map` = `vit_core::MapHead` for
SigLIP/timm attn_pool, `projection`) + `clip_text::TextTower` (the same `vit_core::Block`s via
`forward_masked`, causal for CLIP; pooling argmax / first eos id / last) + `TextSide` (tokenizer + cut/pad:
`clip_tok::ClipBpe` for CLIP BPE incl. open_clip's gz vocabulary, `enc_tok` for SigLIP SentencePiece
(with SiglipTokenizer's canonicalisation) and Gemma). Layouts: transformers (`vision_model.*`,
`text_model.*`, projections, `logit_scale`, `logit_bias`) and open_clip (`open_clip_config.json`,
`visual.*`, `transformer.resblocks.*` with `in_proj_weight`, transposed `proj`/`text_projection`).
Refused with a message: SigLIP 2 NaFlex, open_clip timm/HF towers and SigLIP. `Opened::clip()` +
`contrastive` flag (kind VisionEncoder, registry family `clip`); views: See (`see_clip`: zero-shot,
similarity, text heat map = per-patch features through the last norm + projection, an approximation;
Attention reuses `see_vit::draw_model`), Live (`live_clip`), Tutorial (`tutorial_seq::measure_vit`),
Benchmark (`bench_image`), Hardware (`job_need`, Overview `run_memory_rows`). CLI `modeldive clip`,
`clip-tokens`, `bench MODEL "CIFAR-10 zero-shot"|"Imagenette zero-shot"|"Imagenette top-1"|"image speed" N`.
Tests: `engine/tests/clip_runners4.rs`, `research/test-models/parity_runners4.py [--real]`.


## Recurrent language models: Mamba, Mamba-2, RWKV (2026-11-12)
No separate runner and no new trait: an attention-free model is an ordinary `model::Model` whose blocks
carry a recurrent token mixer instead of attention, so every LM path (generation, sampling, `inspect`
probes, steering, patching, logit lens through `final_norm` + head, perplexity, benchmarks, Serve,
Chat save/restore by cloning `Cache`) is shared with the transformer engine unchanged.
- `Block::mamba` (v1, existed for hybrids; its conv window is now bounded to kernel − 1 rows) and
  `Block::recur: Option<recur::Mixer>` — `Mamba2` (SSD, groups, gated RMS norm), `Rwkv4` (log-space
  WKV), `Rwkv6` (v5.2 fixed mixes, v6 LoRA token-shift + data-dependent decay; matrix state per head,
  ln_x group norm), `Rwkv7` (delta rule, v_first). `FeedForward::ChannelMix` is RWKV's channel mix.
  `Block::recurrent()`, `attention_free()`, `state_floats()`.
- State lives in `Cache`: keys = token-shift / conv window, values = recurrent state, `extra` =
  channel-mix shift. O(1) memory and time per generated token.
- Loading: `recur_load::load_rwkv` (dispatched from `Model::load` by tensor names; BlinkDL `.pth` for
  v4/5.2/6/7 and transformers `RwkvForCausalLM`); `recur_mamba::{load_v1, load_v2}` (transformers,
  state-spaces config `d_model/ssm_cfg`, GGUF `mamba` via `gguf.rs` ssm_* names). Every size is checked
  against the others before any matrix product. GGUF rwkv6/rwkv7/mamba2 are refused with a message.
- `rwkv_tok::World` (byte trie over `rwkv_vocab_v20230424.txt`, found beside the weights) plugs into
  `Tokenizer` (`Tokenizer::world`); v4 Pile models use their tokenizer.json.
- Probing: `Record::memory` → `Trace::memory: Vec<recur::Memory>` (per layer, tokens × channels:
  decay = fraction kept, gate = Δ / receptance, norm = state size); `inspect::Live::memory`
  (`LayerMemory`: median half-life, kept, gate, 48-bin lane) for Live; `Probe::memory`.
- Studio: `views/state.rs` (State view), `views/live_recur.rs` (Live conveyor style, `Mode::Conveyor`,
  `MODELDIVE_LIVE_MODE=conveyor`), Live HALF-LIFE panel, Hardware "recurrent state" row, Tutorial lessons
  "A state instead of attention" / "Selective forgetting" (`Pic::Lanes`, `Pic::Forget`, measured in
  `tutorial_data::recurrent_memory`). Sidebar: `family::recurrent(id)` families hide Attention/Heads/
  Routing/Experts and show State. Env: `MODELDIVE_STATE_TAB=0..2`.
- Tests: `engine/tests/recur_runners5.rs` (fixtures `research/test-models/make_runners5.py`),
  `research/test-models/parity_runners5.py [--real]` (reference: transformers and the `rwkv` pip
  package installed in the repo `.venv`).

## Latent diffusion: Stable Diffusion 1.x / 2.x / XL (2026-11-12)

Engine modules, one job each: `sd_rng` (torch's CPU mt19937 + `randn`, both the 16-wide
Box–Muller fill and the scalar double path, so a seed gives diffusers' noise), `sd_nn` (pixel-major
`Map` = `h·w × c`; 3×3 convs as band-limited column matrices × the stored (mapped fp16) weights
through `Linear`; group norm with f64 statistics; nearest 2×), `sd_attn` (`Transformer2D` with
self/cross attention and GEGLU, cross-attention maps averaged over heads; the VAE's mid
attention), `sd_unet` (`UNet2DConditionModel`: channels from weight shapes, heads from
`num_attention_heads`/`attention_head_dim`, SDXL `text_time` added embedding, LCM `cond_proj`;
a probe hears every stage), `sd_vae` (`AutoencoderKL` decoder/encoder, scaling/shift, tiled
decode with linear blending, cheap latent→RGB preview map), `sd_sched` (DDIM, PNDM/PLMS,
Euler, Euler a, DPM-Solver++ 2M (+Karras), LCM; epsilon / v / sample; leading / trailing /
linspace; zero-terminal-SNR; per-sampler defaults resolved as diffusers' `from_config` does),
`sd_pipe` (text conditioning incl. clip_skip and SDXL's two encoders + pooled text, CFG with
rescale, image to image, per-step `StepInfo`: latent, guided noise, clean estimate, preview,
cross-attention per stage on a ≤24-row grid), `sd_ldm` (single-file LDM checkpoints through a
renaming `Source`: UNet/VAE/CLIP-L keys mapped, OpenCLIP `in_proj` split by row slices,
`text_projection` transposed in memory; tokenizer from a `tokenizer/` folder beside the file or
`MODELDIVE_CLIP_TOKENIZER`). `ModelKind::ImageGeneration` (detected by `sd_pipe::supports`).
CLI: `modeldive sd MODEL OUT.png '{json}'` (`MODELDIVE_SD_DUMP=dir` writes each step's latent).
View: Generate (Run) — prompt/negative/steps/guidance/size/seed/sampler, preview (approx or
VAE), image to image from the Workspace picture, tabs Picture / Attention / Noise and latents /
Schedule, step scrubber + replay; env `MODELDIVE_GEN_TAB`, `MODELDIVE_GEN_SHOW` (step),
`MODELDIVE_GEN_TOKEN`, `MODELDIVE_GEN_PROMPT`, `MODELDIVE_GEN_STEPS`; acts `generate {...}`,
`save {"file"}`. Tests: `engine/tests/sd_runners6.rs` + fixtures from
`research/test-models/make_runners6.py`; `parity_runners6.py [--real]`.


### Diffusion round two (2026-11-12)

- `sd_lora.rs`: LoRA merged while weights load, through a wrapping `Source` (`Merged`) that hands patched f32 copies of the targeted weights to the existing loaders: `W + strength · alpha/rank · up·down`. It reads kohya (`lora_unet_*`, `lora_te_`/`te1_`/`te2_`, `.alpha`) and diffusers/peft (`unet.*.lora_A/B`, `text_encoder.*`) files. `Pipeline::open_with(path, &[Adapter])` works for folders and single files; `pipe.lora` lists the changed weights and the LoRA keys that matched nothing. To try another strength, reload.
- Inpainting (`Request::mask`, `sd_mask.rs`): the mask is a picture (Pillow `L` grey, ≥0.5 means repaint) or the transparency of the starting picture. The generator draws in diffusers' order: picture latent, then noise, then masked-picture latent. A 4-channel UNet blends the re-noised picture back in outside the mask after every step. A 9-channel UNet reads `[latent, mask, masked latent]`. Transparent pixels are read as white.
- Single files: the layers per block are now taken from the first downsampler's index. A `<name>.config.json` sidecar (`{"unet":{..},"vae":{..},"text_encoder":{..}}`) can override inferred values that the weights cannot carry, such as group counts, head counts and the VAE scaling factor (0.18215 is assumed).
- `image::alpha` reads a picture's alpha channel through CoreGraphics.
- GroupNorm statistics are now computed in parallel bands of pixels (f64 partial sums).
- `modeldive sd` takes `lora`, `lora_scale` and `mask` and reports `stage_seconds`: the time per UNet stage of the conditional pass, plus "uncond + sampler".
- The Generate view samples the process footprint every 40 ms during a run and shows "X measured" in place of the estimate afterwards.

### Diffusion round three (2026-11-13)

- The real image-to-image / inpainting "bug" was in the reference, not the engine: `parity_runners6.py` built its diffusers Euler from `pipe.scheduler.config` after the DPM++ Karras case had set `use_karras_sigmas=True` there, so the reference used Karras sigmas. Per-step latents dumped from both sides (`.work/runners8/i2i_debug.py`) matched to 2e-5. The script now derives every sampler from the model's own scheduler config (`base_cfg`), and the real check covers img2img (0.6) and inpainting (1.0) for DDIM, PNDM, Euler, Euler a, DPM++ 2M, DPM++ 2M Karras and LCM.
- `Scheduler::start_at(strength)` (diffusers' `get_timesteps` + `set_begin_index`; PNDM's schedule is one longer than the steps asked for) and `Scheduler::inpaint_blend` are what the pipeline uses; the fixture test `partial_schedules_match_diffusers` runs them under the fake model for every sampler (img2img 0.6, inpaint 0.75 and 1.0; `make_runners6.py partial`). Whole tiny pipelines for every sampler: `make_runners6.py samplers` → `.work/runners7/img2img` (read by `parity_runners6.py`).
- Speed: `linear::set_widen_budget` lets a loader widen 16-bit weights to owned f32 while they load (in parallel, which also pages the mapped file in on every core); `sd_pipe::set_available_memory(avail)` grants the UNet everything above 3 GB of the available memory (`MODELDIVE_SD_WIDEN=0` keeps the mapped fp16 path). Resident f32 weights multiply in one Accelerate `cblas_sgemm` call (no per-thread tiles). Softmax rows of 64+ values use vForce `vvexpf` + vDSP sums. The two guidance passes are not batched (see the research note: with f32 weights resident the products are already large; the gain would be weight reuse, which no longer costs anything).
- Memory estimate (`Pipeline::work_bytes`) calibrated against the measured peak footprint at 256/384/512 px (tiled decode) and 768 px; the shown estimate is now above every measurement.
- Probing: `Unet::forward` takes `maps: Option<usize>` (one head, or `sd_attn::ALL_HEADS` averaged) and a `Probe` that also receives a `StageStat` (size and mean |activation|) as each stage ends. `Request::{map_head, map_uncond, native_maps}`; `StepInfo::{stages (StageTime: stat + seconds), guided (Guided: both predictions' channel 0, magnitudes, gap), native (maps at each stage's own resolution)}`.
- Studio: the diffusion pipeline is shared between Generate and Live (`Opened::diffusion(&loras)`, reloads when the LoRA list changes). `views/sd_run.rs` runs a request on a worker and streams `Frame`s; `MODELDIVE_SD_PAUSE_AT=N` holds the run after step N and `MODELDIVE_SD_NOTBUSY=1` lets a snapshot/bench proceed while it computes (`View::snapshot_hold`). Generate: `gen_extras.rs` (LoRA files/strength, modules changed and unmatched keys, reload notice; mask picture or transparency with a preview over the picture; strength; Record via `ui::mac::video::Recorder`; acts `lora`, `mask`, `strength`, `attention`, `record`), `gen_draw.rs` (attention tab with head / pass / own-resolution options, noise, schedule). Live: `live_sd.rs`, the diffusion style (sample along the σ curve with a token's attention over it, the UNet as a U lit per stage with |a| and ms, guidance panel with both predictions and u + g(c − u), shared playback bar replaying stored latents + summaries, at most 150 steps kept, REC).
- `examples/vae_seam.rs` decodes one latent tiled and untiled and reports the difference overall and near the tile seams.

### Diffusion round four (2026-11-13)

- Frame time: `Canvas::draw_image` keeps smoothly resampled pictures (content hash + target box → pixels, dropped after 3 unused frames, at most 24; `Canvas::next_frame` ages them, called by `resize` and by `render_offscreen_timed`), so an unchanged preview, latent or attention overlay is copied, not bilinearly resampled, every frame. That was the cost while generating (Generate 9.5 → 4.0 ms, Live diffusion 9.9 → 5.9 ms median CPU). Nothing in the UI thread decodes latents: the worker already sends RGB.
- TAESD: `engine::sd_taesd` (diffusers `AutoencoderTiny`: `encoder.layers.N` / `decoder.layers.N`, or the original `taesd_decoder.safetensors` with bare `N.` names; layer order read from the weight names, stride-2 = encoder conv without bias, upsample + conv = decoder conv without bias). `Preview::Taesd` decodes the clean estimate with it (falls back to approximate colours without one). `Pipeline::set_taesd(path)`; a `taesd/` folder or `taesd_decoder.safetensors` beside the model (or its parent) loads with the pipeline. Generate's preview button cycles approx → TAESD → VAE (asks for a file when none is found; `MODELDIVE_GEN_PREVIEW=taesd|vae`, `MODELDIVE_GEN_TAESD=file`); CLI `"preview":"taesd","taesd":FILE`. Fixture `make_runners6.py taesd`, test `taesd_matches_diffusers` (both layouts). Untested on real TAESD weights (none local).
- Overview for pipelines: `views/model_pipe.rs` reads `model_index.json` and each component's config: parameters, size on disk, main number type and key settings (UNet channels / cross-attention dim / head dim, VAE latent channels / scaling factor (diffusers default shown when absent), text encoder width / layers, tokenizer vocab / max length, scheduler prediction type / beta schedule) with "Open in… → Tensors" filtered to `<component>/` (Tensors `filter` action as the target action).
- Hand-offs: Datasets rows → Generate (prompt); Generate → Live (prompt; Live puts it into the diffusion style); `Generate::apply` takes a prompt and a picture (image-to-image source). `MODELDIVE_FILE` seeds Generate's starting picture (tests).
- Benchmark: `bench_sd.rs` (suites "diffusion speed": s/step first + steady ± sd and s/image at 256/384/512 px, memory-guarded per size; "CLIP score": 100·max(cos, 0) averaged with standard error, pictures generated first and then the companion CLIP model loaded; PartiPrompts via datasets-server with retries, else 20 bundled original prompts, labelled in the config). The run's config line carries sampler/steps/guidance/size/LoRA/CLIP model, so the compare view separates them. Settings UI `views/bench_sd_ui.rs` (sampler, steps, guidance, size, CLIP folder picker; `MODELDIVE_BENCH_CLIP`; `suite` act args `clip|sampler|steps|size|guidance`); FID note in the UI.
- Tutorial: `views/tutorial_sd.rs` measures the open pipeline once (128 px, 6 Euler steps, seed 7, then DDIM and DPM++ 2M Karras from the same seed; one model job, memory-guarded) into `Measured::sd` and draws seven lessons (latent + VAE round trip with the 4 channels, the model's σ over all training timesteps with the run's steps, one step's noisy latent / ε / clean estimate / next latent, UNet stage sizes with skip lines, cross-attention per prompt word, conditional / unconditional / guided at 1 and 7.5, three samplers' trajectories). While pending, each scene shows its glossary animation (new `Anim::{Schedule, Guidance, UShape}`). Glossary terms added: noise level, noise schedule, epsilon prediction, v-prediction, classifier-free guidance, sampler, DDIM, Euler sampler, DPM-Solver, LCM, UNet, skip connection, inpainting (latent, VAE, LoRA existed).
- RTL: the Live diffusion U and the Tutorial stage keep their own left-to-right geometry (the chart rule: stages with their own geometry are not mirrored); their labels are stage names and numbers, so nothing reads backwards.
- Real-window file pickers: `MODELDIVE_OPEN_ANSWER=path` answers the open panel with a fixed path (macOS) so the click → request → `Input::dropped` path is exercised by `post-events` (`.work/runners9/window.sh`).

### Rectified-flow transformers: SD3 / SD3.5 / Flux.1 (2026-11-18, round twenty-one)

The same `sd_pipe::Pipeline` (so Generate, Live, Tutorial, Benchmark, CLI `sd` and the jobs all
keep one type): `Family::Sd3` / `Family::Flux` and `Pipeline::flow: Option<Box<FlowParts>>`; when
it is set, `unet` is `Unet::placeholder()` and `generate`, `size_step`, `native_size`,
`weight_bytes`, `work_bytes` dispatch to `sd_flowpipe`.

- `engine::sd_flow` — `FlowMatchEulerDiscreteScheduler`: training-range spacing (float64 like
  numpy) or given sigmas (Flux's `linspace(1, 1/n, n)`, shifted in float32 like numpy with a
  Python scalar), static `shift`, dynamic `mu` (exponential / linear `time_shift_type`),
  `shift_terminal`, Karras / exponential respacing, `invert_sigmas`, stochastic sampling;
  `calculate_shift`; `scale_noise` and `start_at` for image to image. Beta sigmas refused.
- `engine::sd_dit` — `Dit` (one struct for both): joint blocks (`Stream` per side: adaLN linear,
  q/k/v, optional out, optional per-head RMS / layer qk-norm, gelu-tanh FF), SD3.5 `attn2`
  (9-way adaLN-Zero-X), the last SD3 block's context stream as adaLN-continuous (scale, shift)
  with no out/FF; Flux single blocks (q/k/v + MLP from one normed input, one `proj_out` over
  [attention ; MLP]). SD3: patch conv + the stored `pos_embed` table centre-cropped; Flux:
  `x_embedder`, RoPE over (0, row, col) ids — f64 frequencies, interleaved pairs, text ids zero,
  concatenation order [text, image] (SD3 is [image, text]). `conditioning` = time (+ guidance
  ·1000) + pooled text, SiLU once. Loader: diffusers names, or the original layouts
  (`joint_blocks.*` x/context blocks, `double_blocks.*`/`single_blocks.*`, `final_layer`
  modulations with halves swapped) by loading each fused qkv / linear1 once and
  `Linear::select_rows` (mapped and GGUF-quantised stores stay mapped). `text_maps`: each image
  query's softmax share on the text keys (full-row softmax, heads averaged, threaded) when maps
  are asked for. `pack` / `unpack` / `image_ids` as diffusers' `_pack_latents`.
- `engine::sd_flowpipe` — `supports` (SD3/Flux `model_index.json` + transformer + vae, or a lone
  transformer file in either layout or GGUF), `open` (lone file: base folder = parent / grand-
  parent / sibling diffusers folder, or `MODELDIVE_FLOW_BASE`), CLIP towers via `clip_text`,
  T5 via `s2s_arch::load` on a `Prefixed` view + the T5 SentencePiece tokenizer (truncate keeping
  `</s>`, pad 0, no mask — as diffusers). SD3 text = [CLIP-L ‖ CLIP-G penultimate, zero-padded to
  `joint_attention_dim`] then T5 states (or zeros of `t5_len` rows), pooled = both projected
  embeds; Flux text = T5 states, pooled = CLIP-L `pooler_output`. CFG for SD3 (negative ""
  encoded, not zeros), Flux dev's guidance embedding, `t/1000·1000` in f32 for Flux's timestep.
  Generation runs under `linear::with_exact_quant` (thread-local): quantised weights are decoded
  before each product instead of multiplying 8-bit-rounded activations (qdot), which is what
  diffusers' GGUF loader computes. `components` / `PRECISIONS` / `fitting_precision` feed the
  Hardware fit guidance; `latent_rgb16` (SD3's published factors) for approximate previews.
- LoRA: `sd_lora::candidates` also maps `transformer/…` (peft `transformer.`, kohya
  `lora_transformer_`) and original-layout names (`lora_unet_double_blocks_…`).
- Studio: Generate (flow defaults per model, sampler cell cycles the shift, T5 on/off, Flux's
  negative field explained, joint-attention title, heads from the transformer, `shift`/`t5` act
  args), Live (`draw_blocks`: joint blocks with an image and a text lane, single blocks; σ curve
  from the flow scheduler), Tutorial (`flow_lessons`: 16-channel latent, rectified flow schedule +
  velocity step, joint attention blocks + per-word maps, packing / RoPE ids vs SD3 patches,
  guidance, shifts compared — all from one measured run), Overview transformer/scheduler keys,
  Hardware `flow_fit` (component sizes, verdict, the transformer at bf16 … Q4_K, the precision
  that fits, T5's share), registry `sd3` / `flux` now Partly with SD views.
- Tests: `tests/sd_runners21.rs` (fixtures `tests/fixtures/runners21`, from
  `research/test-models/make_runners21.py fixtures`: transformers in both layouts — the original
  ones round-trip through diffusers' own converters — 16-channel VAE, 8 scheduler cases);
  `parity_runners21.py` (whole tiny pipelines incl. no-T5, SD3.5, single-file original layout and
  a Q8_0 GGUF).

## Vision-language models: the multimodal prefix (2026-11-13)

A VLM is a vision tower + connector joined to the decoder-only engine without copying it.
`model::Controls::inputs: Vec<(absolute position, row)>` replaces token embeddings before any
embedding scale (and before positional tables, `embed_norm`, Gemma-4 per-layer inputs); the KV
cache, probes, Record/Trace and generation are unchanged, and an empty list is the text-only path
(test `splice_of_own_embedding_is_identity`: a token's own embedding row gives bit-identical
logits). A Gemma-based VLM (PaliGemma) would have to pre-divide its features by the embedding scale.

- `engine::vlm` — shared: `open` (config → architecture; others refused by `refusal`), the chat
  template with `{"type":"image"}` content parts (`chat_text`), `prepare` (expands each
  `<image>` with the architecture's layout and checks the image-token count), `features`,
  `splice` (feature rows → image-token positions in order), `logits`, greedy `generate`
  (streaming callback; encode / prefill / tokens-per-second timings).
- `engine::vlm_idefics3` — SmolVLM / Idefics3: transformers' `Idefics3ImageProcessorPil` steps on
  8-bit pictures with Pillow filters (longest-edge resize with even rounding, resize to whole
  tiles, row-major tiles + global image, `<fake_token_around_image><row_r_col_c><image>×N` / `\n`
  per row / `\n<fake_token_around_image><global-img>…`), the SigLIP tower from
  `vit_clip::hf_vision(prefix "model.vision_model.")`, `pixel_shuffle` (token (h',w') gathers its
  s×s block, feature `(hr·s+wr)·d+e`) and `modality_projection.proj`. The decoder is
  `Model::load` on the same folder (it already reads `text_config`).
- CLI `modeldive look MODEL IMAGE[,IMAGE…] QUESTION [MAX_NEW] [DUMP_DIR]` (dump: ids.json,
  pixels/features/logits as f32 for parity).
- Studio: `Opened::vlm_model` + `Opened::vlm()` runner; `views/look.rs` (`Look`) is shared by Chat
  (when the model is a VLM; act `picture {"file"}`) and the See view's Look tab (acts `ask
  {"question","file"}`, `picture`). Pictures from the shared Workspace picture, the picker or a
  drop; thumbnails per turn; several pictures per turn. Env `MODELDIVE_LOOK_QUESTION` (draft),
  `MODELDIVE_LOOK_NOTBUSY=1` (frame benches while generating). Registry family `vlm` is runnable
  (Partly) with Chat + See; the sidebar lists Chat for it.
- Tests: `engine/tests/vlm_runners10.rs` on the fixture from
  `research/test-models/make_runners10.py` (tiny random Idefics3, 482 KB);
  `parity_runners10.py [--real]` (real: SmolVLM-256M-Instruct in `.work/runners10/models`).

### Vision-language round two: LLaVA, Qwen2-VL, PaliGemma (2026-11-14)

- `Controls` grew two general switches, both off by default (text-only paths bit-identical; test
  `unused_position_controls_are_identity`): `positions_3d` + `position_shift` — M-RoPE: explicit
  (temporal, height, width) rotary positions per token, later tokens at index + shift on all three
  axes (`Rope::sections` from `mrope_section`, `Rope::apply_3d`; frequency i follows the axis whose
  section holds it); and `bidirectional` — a prefix-LM: tokens before that position attend to the
  whole prefix, later ones causally (PaliGemma). PaliGemma's 1-based positions are `position_shift = 1`.
- `vlm::Prompt` now carries `places` (where feature rows go — the original LLaVA layout has no
  `<image>` token, so places are computed from the piece lengths), `grids` (Qwen patch grids) and
  `sizes` (original picture sizes, LLaVA-NeXT unpadding). `Vlm::controls` adds the family's
  positions / mask / feature scale; `generate` keeps the prefill's shift for decoding;
  `Vlm::image_tokens(w, h)` for estimates; `vlm::describe(config)` for the model's description.
- `engine::vlm_llava` — llava-hf `LlavaForConditionalGeneration` (CLIP or SigLIP tower; transformers
  4 `vision_tower.vision_model.*` / 5 `model.vision_tower.*` names) and the original LLaVA-1.5 layout
  (`model.mm_projector.0/2`, `mm_vision_tower` folder beside the model or in the HF cache, Vicuna v1
  prompt, `tokenizer_image_token` piece-wise tokenization). The tower is cut after
  `vision_feature_layer` without its final norm (`hidden_states[k]`); "default" drops the class
  token. Processor: `LlavaImageProcessorPil` (optional pad to square with the mean colour, CLIP
  resize + crop). LLaVA-NeXT: `select_best_resolution`, resize into the pinpoint + black padding,
  crop-size tiles after a base tile, features joined into one map, `unpad_image`, `image_newline`
  per row. LLaVA-OneVision is refused with a reason.
- `engine::vlm_qwen` — Qwen2-VL / Qwen2.5-VL over `vision::Vision::load(source, config)` (now reads
  both block styles: Qwen2-VL LayerNorm + `mlp.fc1/fc2` quick-GELU with every layer global, merger
  LayerNorm; Qwen2.5-VL RMSNorm + SwiGLU + windows) with the file's min/max pixels; `rope_index`
  is transformers' `get_rope_index` for pictures. `smart_resize` no longer clamps the first rounding
  (matches transformers for tiny pictures).
- `engine::vlm_pali` — SigLIP (every token after the post norm), `multi_modal_projector.linear`,
  rows ÷ √d before Gemma's scale (transformers 5 puts them among already-scaled embeddings);
  prompt `<image>×N <bos> text \n` without the tokenizer's own start token (`Tokenizer::encode_bare`).
- Engine fixes found here: `language_model.lm_head` (transformers 4 multimodal checkpoints) is found
  (was silently tied); a `text_config` that leaves defaults out (llava-hf configs saved by
  transformers 4.4x have no `rms_norm_eps`) now gets RMSNorm with eps 1e-6 for Llama / Mistral /
  Qwen2/3 / Gemma families (was LayerNorm — wrong logits on llava-interleave).
- Studio: a VLM's "engine" is its language half (`load_vlm_engine`: decoder, tokenizer, the
  processor's chat template; `Engine::parts` renders content as `[{"type":"text"}]`), so the
  assistant's "Use the open model" works for VLMs; a question waiting for an engine that fails shows
  "The open model could not be loaded to answer: …" in the panel. Hardware: image tokens per picture
  (exact once the VLM is loaded, for 1024 × 768; else from config) and their KV cache in the peak.
- Tests: `engine/tests/vlm_runners11.rs` on six fixtures from `make_runners10.py
  llava|llava_orig|llava_next|qwen2_vl|qwen2_5_vl|paligemma` (families in
  `research/test-models/make_runners10_families.py`, each < 500 KB); `parity_runners10.py` runs them
  all through `modeldive look` (`MODELDIVE_LOOK_PROMPT` overrides the chat template), `--real` adds
  llava-hf/llava-interleave-qwen-0.5b-hf (`.work/runners11/models`), `--only NAME`.

### Vision-language round three: looking inside, Serve, sampling (2026-11-17)

- `engine::vlm_look` — `Vlm::cells(prompt)`: every image token's place on its picture (`Cell`
  {picture, tile, global, rect as fractions}; SmolVLM tiles row by row + the global image, LLaVA's
  pad-to-square / centre crop, LLaVA-NeXT base image + the unpadded grid with `None` for each row's
  newline, Qwen's merged grid, PaliGemma's square). `Vlm::look_inside(prompt, answer)` runs in two
  phases so attention stays small: the prompt is prefilled with the residual stream recorded (lens),
  then the answer is fed in one step with attention recorded (`heads × answer × positions` per
  layer — the rows `output_attentions` gives for the answer's queries). `Look::to_image(layer, head,
  token)` averages to one value per image token; `image_share()`; `lens(model, layer, k)`.
  `nearest_tokens` (connector rows vs the input embedding matrix, cosine), `occlusion` (grid of
  mean-colour patches, answer log-probability drop; deterministic, `step` callback cancels),
  `prompt_attribution` (zero input row per text position), `Vlm::answer_logprob`.
- `Vlm::generate_with(prompt, max, &Sampling, …)` — the text engine's penalties + sampler; `generate`
  is the greedy case. Chat with a VLM shows Chat's sampling panel (`run.rs::vlm_sampling`).
- Studio: `views/look_inside.rs` (`Inside`, shared by See → Look and Chat with pictures via the
  "Look inside" button; act `inside {mode, layer, head, token, grid, global, run}` on both views;
  env `MODELDIVE_LOOK_INSIDE=attention|lens|occlusion|connector` opens it after the answer). The
  Attention, Logit lens and Attribution views run a VLM with the Workspace picture through its chat
  template (`views/probe.rs::vlm_input/vlm_run`): every text position plus up to 16 image tokens
  spread over the picture; image tokens are drawn as their crop (`components::tokens::image_token`
  registers a thumbnail, `tokens::label` draws it; `plain` for tooltips). Attention rows there are
  the full-sequence weights restricted to the shown columns (renormalised since round four).
- Serve: `server/openai.rs::handle_vlm` — when the open model is a VLM (`VlmSlot`, filled by the
  window and by `modeldive serve` via `Headless::vlm` / `Server::start_slots`), POST
  /v1/chat/completions takes `image_url` parts: base64 `data:` URLs (≤ 40 MB, decoded through a temp
  file), or local absolute / `file://` paths only for callers with the `files` scope, checked by
  `catalog::util::readable`; web URLs are refused. Streaming SSE and sampling fields as for text
  models. Catalog `runner.look` takes temperature / top_k / top_p / seed.
- Tests: `engine/tests/vlm_look.rs` against `research/test-models/make_runners10_look.py` (eager
  attention from the answer to every position, and log-softmax lens at the first 32 image positions
  for every hidden state, last one already normed by transformers) on all six fixtures (≤ 3.3e-5),
  plus places, occlusion determinism and cancelling.

### Vision-language round four: Live style, Tutorial, VQA benchmark (2026-11-17)

- `engine::vlm_look::Plumbing` / `Vlm::plumbing()` — the sizes on the picture's way in, read from
  the loaded weights: tower layers / width / heads / patch / tile, `fold` (patches per image token:
  SmolVLM's pixel shuffle s², Qwen's merge², else 1), connector kind and its in → out widths, LLM
  layers and width.
- `studio/views/live_vlm.rs` — `VlmRun` (one question about one picture, measured: thumbnail, tile
  grid, cells, plumbing, prompt pieces with image positions, greedy answer ≤ 24 tokens, per answer
  token the attention to every image token (mean over layers and heads, `Look::to_image`), per-layer
  image share, connector row RMS, encode / prefill / tokens-per-second) and `measure(vlm, file,
  question, progress)`. `LiveVlm` is the Live view's style for `vlm_model` (sidebar now lists Live
  for the `vlm` family): playback in steps — tiles + patch cells appear, the tower → connector →
  image-token pipeline with flowing dots, the image tokens enter the token stream as bands of small
  squares between the template's text chips, then one step per answer token with the picture's
  heat overlay and quadratic arcs from the new token to its top-3 cells. Shared playback bar
  (`components::playback`, tick colour = that token's image share), REC like the diffusion style
  (`MODELDIVE_RECORD`), `MODELDIVE_T` freezes the position (in steps), `MODELDIVE_LOOK_QUESTION`
  sets the first question. Busy only while the run is pending or recording (the LLM style's
  autostart wait is skipped while `active`).
- Tutorial: `Facts::vlm` selects `vlm_lessons()` (Patches to tokens, The connector, How text
  attends to the image, Where the answer looked; Pics `Vlm*`), measured by
  `views/tutorial_vlm.rs::measure` = `live_vlm::measure` on the generated test picture
  (`Measured::vlm`); the drawings reuse `live_vlm::{draw_picture, draw_grid, draw_heat,
  draw_pipeline}`. Glossary glyphs stand in while the run is pending.
- Benchmark: `studio/bench_vqa.rs` — VQAv2 / TextVQA / DocVQA validation rows from the
  datasets-server (`lmms-lab-encoder/*`, the renamed lmms-lab copies; pages of 5 with 5 retries
  each, a page refused 4 times is skipped), pictures fetched from the rows' links, prompt = question
  + "Answer the question using a single word or phrase.", greedy ≤ 16 tokens. Scores: VQA accuracy
  as the official script / lmms-eval (processPunctuation + processDigitArticle on the prediction,
  on the references only when they disagree; each of the ten answers left out in turn,
  min(1, matches/3), averaged), ANLS for DocVQA (τ = 0.5, best over references); speed metrics
  encode / prefill / tokens/s (mean ± sd over the questions). Offline: bundled generated pictures
  (colour / count questions) labelled "not a real score". Benchmark view `Kinds::Vlm` + "VISUAL
  QUESTIONS" group; `modeldive bench MODEL VQAv2|TextVQA|DocVQA N` also appends to the history and
  the results store.
- Leftovers: `Ui::slider_mirrored` (fills and drags from the right in RTL; `slider` unchanged) and
  leading-edge bars/labels (`ui.at`) in Look inside. Attention on VLMs: rows cut to the shown
  columns are renormalised (`probe::renormalise_rows`, returns the mean share the shown positions
  held) and the head says so; when rows are thinner than 9 px the big map grows to 12 px a row in a
  scroll area so every row label / image-token thumbnail stays. Test `studio/tests/api_vlm.rs`:
  tiny SmolVLM fixture behind the chat route, data URL answered, bad base64 400, local path and
  `file://` refused without the files scope and answered with it, web URL refused.

## The assistant in the shell (2026-11-13)

`assistant.rs` (conversation, providers, tool calls through the catalog) with `assistant/panel.rs`
(the side panel: provider quick switch, setup card when no provider can answer — "Add a key" →
Settings › Assistant on the key field, "Use the open model", "Use a hosted Hugging Face model" —,
first-run welcome, suggestions, steps, Copy/Retry, attachment chip, drag-resizable width kept in
`settings.assistant_width`), `assistant/suggest.rs` (3–4 questions from model kind + view +
selection, recomputed only when those change) and `assistant/steps.rs` (a tool call as a readable
step "Opened Attention · layer 1 · head 0" with an Open link). Each model keeps its own
conversation (`Assistant::for_model`). `shell/ask.rs` holds the shell side: ⌘J toggle, first run
(`settings.assistant_welcomed`; `MODELDIVE_FIRST_RUN=0|1`, the `snapshot` command defaults to 0),
"Ask AI" about the current view (view `context()` attached, editable question) and the state
button (closed / open / thinking / needs setup) used by the top bar, sidebar entry, welcome card;
the status bar keeps a "✦ Ask AI ⌘J" pill. Entry points: every `components::header` draws "✦ Ask AI"
(`header::take_ask`); every "Open in…" menu ends with "✦ Ask the assistant", attaching the item
(`open_in::describe`, `Target::about` for extra data such as a benchmark's expected/answered);
palette commands "Ask AI" / "Ask about this view". Declared app capabilities `assistant.open`
`{open, question, about_view, send}` and `assistant.state` (excluded from the assistant's own
tools). Flows: `call CAP {json}` step in `MODELDIVE_STEPS`; records carry `rects` (top-bar / header
Ask buttons, panel parts) so scripts can click them.

### Hosted providers: caching, usage, confirmations, Stop (2026-11-24)

- **Prompt caching (Anthropic).** `anthropic_round` puts `cache_control` on the end of the stable
  tool core (see below), on the last tool and on the system block, plus top-level `cache_control`
  (caches the conversation so far) — four breakpoints — so every tool round and later question reads
  the prefix from the cache (Sonnet 5.5: $0.10/M instead of $2/M). The stable core is the same in every
  view, so a view change between questions re-writes only the view's actions.
- **Deferred tool loading (2026-11-25, `assistant/deferred.rs`).** The full catalog grew to 455
  capabilities ≈ 98.6k tokens as tool definitions (Anthropic `count_tokens`, tiny LM open), so a new
  chat paid a ~$0.25 cache write. Hosted providers (Anthropic and OpenAI-compatible alike) now get:
  the stable core (`app.info`, `model.*`, `views.*`, `workspace.get`, `jobs.get`) + `tools_search`
  `{query?, view?, limit?}` (keyword/view search over the catalog, returns schemas and marks
  `asks_user_first`) + `tools_call` `{name, arguments}` (marked `"cache": true` in the neutral spec;
  stripped for OpenAI), then the current view's actions. Stable core ≈2.8k tokens; with the view's
  actions 3.3k (Overview) – 11.1k (Convert, the largest). The tool list never changes within a
  conversation turn, so the prefix stays cached; found tools are called through `tools_call` in the
  next round. `deferred::inner` unwraps a `tools_call` before `needs_yes`/`held`, "Always" (allows the
  named capability, not `tools_call`), steps, `creative6::observe` and the catalog call, so
  confirmations and scopes are exactly those of a direct call; `run_tool` refuses names outside the
  assistant's tool set (e.g. `assistant.*`). The system prompt gains a "## Tools" paragraph telling the
  model to search before saying the app cannot do something. Anthropic's server-side tool search
  (`defer_loading`) was not used: it still ships every definition on every request, and does not exist
  for OpenAI-compatible providers or MCP. `tool_specs` also drops `additionalProperties: false` and
  `format: path` from parameter schemas (the catalog validates anyway). The open model keeps
  `local_tools::pick`. Guard: `deferred::tests::core_stays_within_budget` (stable ≤3.5k, any view ≤12k
  approx tokens at 2.2 B/token, every capability first hit for its own name and listed under its view).
  Real Sonnet 5.5 run, same task from Overview with nothing open (open tiny_lm, Convert Q4_K_M plan,
  Architecture map read; `deferred::live`, ignored test): full list 456 tools — 5 requests, 103,222
  cache-write + 387,384 cache-read + 12 in + 793 out tokens, ≈$0.305 (first request alone wrote
  95,712); deferred — 6 requests (searches first), 17,252 write + 34,125 read + 14 in + 1,119 out,
  ≈$0.058 (first request wrote 1,259). Same answers (plan refused: Mamba is not in the
  safetensors→GGUF families; 22 tensors, first data at byte 2152). With nothing open the headless
  app's catalog is empty, so that run's core was only the search/call pair.
  The MCP server shares this: `tools_search`/`tools_call` are listed and handled in `Mcp::call_tool`,
  `MODELDIVE_MCP_TOOLS=core` gives the short listing, `cursor`/`nextCursor` paging (docs/api.md).
- **Usage and cost.** `message_start` usage (input, cache write, cache read) and `message_delta`
  output tokens become `Event::Usage`; `Assistant::usage` sums them per conversation (reset by New
  chat), `Usage::cost` estimates dollars from list prices of known Claude models (none for other
  providers), the panel shows "N in · M out (K from cache) · ≈ $x" under the conversation, and
  `assistant.state` returns `usage {requests, input_tokens, output_tokens, cache_write_tokens,
  cache_read_tokens, model, cost_usd, line}`. `MODELDIVE_ASSISTANT_LOG` lines now carry
  `cache_write`, `cache_read` and the request size in bytes. A stopped stream's tokens are not counted.
- **Confirmations.** `assistant::needs_yes(cap)` — writes files (`writes`, or a non-read-only action
  named save/export/write/quantize/cast/merge/record), uses the network (`open_world`), `settings.*`,
  `tokens.*`. Such calls are held (`Assistant::confirming`) and drawn as a card "The assistant wants
  to: …" with Allow once / Always in this chat / Deny; Deny answers the model with an `is_error`
  tool result ("the user declined…"). `assistant.open {confirm: allow|always|deny}` answers from the
  API/flows; `assistant.state.confirm` lists the held steps. While held, the assistant does not
  count as busy (its job stays in the status bar). Opening views and running the model never ask.
- **Stop** (`Assistant::stop`, panel button, `assistant.open {stop: true}`): cancels the worker (curl
  is killed at the next streamed line), keeps the text streamed so far as an assistant turn marked
  "(stopped)", drops held calls.
- **Errors.** `stop_reason: refusal` and a `max_tokens` cut inside a tool call become panel errors.
  Offline (`MODELDIVE_OFFLINE` or the Hub's offline switch) refuses hosted providers except ones on
  localhost.
- **API/MCP-driven assistant.** While a catalog call runs the owner is out of `Studio::api`; the
  assistant's snapshot now falls back to `ctx.api`, so `assistant.open {send}` from MCP/HTTP gets the
  tools and the call handle (before, it answered without tools).
- Views fixed for the assistant's calls: Convert `plan` now waits for the plan (busy while it runs;
  context/data carry `plan {out_bytes, estimate, tensors}`), Architecture map acts start mapping the
  file so `read` returns the map instead of "mapping the file".

### Ask AI everywhere, asking about items, controls bound to actions (2026-11-13, round two)

- **Every view has an "✦ Ask AI" entry.** Views with the page header get it from `components::header`; the others draw the same button with `header::ask_chip(ui, toolbar_row)` at the trailing end of their own toolbar (Tensors, Architecture, About, Live and its diffusion / CLIP / text-to-text styles, Encode, Text to text, Listen, See and Look, Generate, Live network). The full-page states (`working`, `empty`, `error`, `need_engine`, `remote::run_choice`) draw it too (`states::page_ask`), so a view that is loading or failed still has it. The chip is drawn once per view per frame (`header::begin_view` / `ask_drawn`). Guard: `studio/tests/ask_everywhere.rs` draws every view off screen with the tiny model and fails on a view with no entry.
- **"Ask the assistant" about one item**: `components::ask` — `pill(ui, r, question, label, data)` (a small "✦ Ask"), `why_failed(ui, r, error, what)` ("✦ Ask why this failed"; the shell appends the view's context) and `request()`; the shell turns the request into a prefilled question with the attachment. Used on: every error card (`states::error`/`error_retry`), failed jobs in the status-bar popover (`jobs::failures()` keeps the last five failed jobs with their last progress message; "⚠ N failed" in the status bar), results-history rows, the Tutorial's scene and glossary term, the Hub repo page, the Hardware estimate rows (`components::pairs_ask`, pill on the hovered row), tokens (`components::tokens::token_row`, Live's token strip), Chat answers. Tables with an "Open in…" menu (Health problems, tensors…) already carry "Ask the assistant" with the row's `Target.about`.
- **The open model as the assistant's provider with tools** (`assistant/local_tools.rs`): a few tools (views_open, the view's own actions, model_*/app_info — at most 14, descriptions cut) are written into the system prompt in the Hermes/Qwen format (`# Tools … <tools>…</tools> … <tool_call>`); the reply's `<tool_call>{…}</tool_call>` blocks are parsed into catalog calls and run like a hosted provider's; results go back as `<tool_response>` user turns, up to four rounds. "Use the open model" is offered when the model is a language model with a chat template (tokenizer_config, a template file, GGUF, RWKV `.pth`).
- **Controls bound to actions** (`components::act`, `modeldive_ui::audit`): the widget library records each control it draws while recording is on (only inside a view's draw); a control drawn through `act::button/slider/tabs/…` (or after `audit::bind("name")`) carries the view action it does. `tests/actions_audit.rs` fails when a view listed in `act::BOUND_VIEWS` draws a control with no action or with one `actions()` does not declare; `write_actions_audit` (ignored) regenerates `docs/actions_audit.md`. Converting a view: bind every control, add the actions it lacks, add the view to `BOUND_VIEWS`.
- **API**: refused calls (missing scope, denied, unanswered) go into the audit log with the reason (`Handle::log_refused`; `Answer::TimedOut` is reported as "timed out"); the token manager's list is the shared data table (RTL order, sorting) with the chosen row's Rename / Revoke / Forget under it; the form and the confirmation sheet size their buttons from their words. `tokenizer.*` covers Whisper. `MODELDIVE_RECTS_OUT=file` makes the window write its click targets (assistant parts, header Ask, sheet buttons, first table rows, failed-job buttons, `key_field_focused`) for real-window scripts (`.work/assistant2/win.py`, `@name` coordinates).

## Format additions (2026-11-14)

- `readers/paddle_pir.rs`: Paddle 3.x PIR JSON (`#` op kinds with dialect prefix, `%` value ids, typed
  attributes) + `.pdiparams` in sorted-name order (shared `paddle::TensorStream`); `paddle::open`
  routes `.json` / a `.pdiparams` with a JSON sibling there.
- Core ML NeuralNetwork `uniDirectionalLSTM` / `biDirectionalLSTM` / `gru` → ONNX LSTM/GRU (gate
  reorder, hard-sigmoid alpha/beta, GRU linear_before_reset 0); MIL `constexpr_sparse_to_dense` (iOS 17
  packed-bit mask, iOS 18 bool mask).
- CatBoost JSON `trees` (Depthwise/Lossguide) → node-by-node ONNX-ML branches.
- Graph engine: Loop/Scan return a `RnnTrace` (`Cell::Loop`, widest carried float state ≤ 4096) so Live
  network draws loop bodies as the recurrent tape; `Network::with_input_dims` backs the Live input-shape
  control (`MODELDIVE_NET_SHAPE` applies it at start).


## Audio models (2026-11-14, round thirteen)

All in `engine`, no crates; one door, `audio_model` (`AudioModel::{Whisper, Speech, Ast, Vits}`,
`detect`/`kind_of` from config.json, `top_k`, `error_rate` for WER/CER).

- `whisper.rs` now also opens **transformers Whisper** folders (`model.encoder.*`, fc1/fc2, tied
  `embed_tokens`; languages, alignment heads and suppress lists from generation_config.json), next
  to CTranslate2. `Options::timestamps` writes timestamp tokens under transformers'
  `WhisperTimeStampLogitsProcessor` rules (pairs, monotonic, first ≤ 1 s, timestamp mass beats the
  best text token); `Transcript::{segments, words}` (word confidence = mean token probability;
  word time = alignment-head peak, approximate — no DTW).
- `speech.rs`: **wav2vec 2.0 / HuBERT / WavLM** — normalised waveform → conv stack (group-norm or
  layer-norm variants, im2col in blocks) → feature projection → weight-normalised grouped
  positional conv (`weight_norm` handles weight_g/v and parametrizations) → post-norm or "stable"
  pre-norm encoder; WavLM's bucketed relative bias with the per-head GRU gate. Heads: CTC
  (`vocab.json`, greedy decode exactly as `Wav2Vec2CTCTokenizer`, word times + confidences),
  sequence classification (weighted layer sum, projector, mean pool), none (mean embedding).
  `conv1d`/`weight_norm` are shared with VITS.
- `ast.rs`: **Audio Spectrogram Transformer** — the feature extractor's numpy path (kaldi mel
  scale triangular in mel space, pre-emphasis 0.97, DC removal, non-periodic Hann, 512-point DFT
  with the spectrum rounded to complex64 like numpy) + overlapping 16×16 patches, cls + distillation
  tokens, pre-norm ViT, (cls+dist)/2 → classifier; class-token attention per layer kept.
- `vits.rs`: **VITS / MMS-TTS** — `VitsTokenizer` (lower-case, vocabulary filter, blanks), text
  encoder with windowed relative keys/values and conv FFN, stochastic duration predictor run in
  reverse (DDS convs, elementwise affine, rational-quadratic spline inverse; the first conv flow is
  skipped as transformers does), duration expansion, residual coupling flows with WaveNet in
  reverse, HiFi-GAN (transposed convs as one product + scatter, multi-receptive-field resblocks).
  Noise scales 0 → deterministic; non-zero noise uses our own Gaussian (not torch's stream).
  `wav_bytes` writes 16-bit WAV.
- `encodec.rs` (round nineteen): **EnCodec** — SEANet encoder/decoder (weight-normalised convs with
  transformers' extra right padding, centred or causal, reflect (with the short-input zero extension)
  or zero padding; transposed convs trimmed by `trim_right_ratio`; residual blocks with conv
  shortcuts; stacked LSTM with a residual), residual vector quantiser (argmin of `|e|² − 2x·e`,
  residual subtracted per codebook), optional loudness normalisation. `from_source(.., prefix)`
  reads a bare EnCodec folder or MusicGen's `audio_encoder.*`.
- `musicgen.rs`: **MusicGen** (mono, transformers layout) — `Prefixed` source view; T5 text
  encoder through `s2s_arch::load` (now accepts an encoder-only T5) + `enc_to_dec_proj`; decoder
  with summed per-codebook embeddings, [cos, sin] sinusoids, pre-norm self/cross attention without
  biases, GELU FFN, one LM head per codebook; KV-cached steps; delay pattern (`predicted(k, t)`),
  classifier-free guidance as a second, text-masked pass (cross-attention contributes 0, as with
  transformers' zero mask) and `uncond + g·(cond − uncond)`; greedy or top-k/temperature sampling
  with our own generator (seeds do not reproduce torch's). `audio_model` gains `MusicGen` and
  `Encodec` ("music" / "codec"); `modeldive audio` handles both (`ids=`, `steps=`, `seconds=`,
  `guidance=`, `greedy`, `top_k=`, `temperature=`, `seed=`, `out=`, `dump=`).
- `speecht5.rs`: **SpeechT5 TTS** + `HifiGan` — SentencePiece character ids + `</s>`; text
  pre-net (embedding + alpha·sinusoid), post-norm encoder with relative position keys added to the
  scaled query (`pe_k`, clipped at `encoder_max_relative_position`); speech pre-net (ReLU layers,
  optional "consistent" dropout which SpeechT5 applies at inference: our own generator, 0 =
  deterministic; note transformers' p = 0 zeroes the pre-net), alpha·sinusoid, normalised speaker
  x-vector concat → ReLU projection; post-norm decoder with KV cache; `feat_out` (r frames/step),
  `prob_out` stop rule exactly as `_generate_speech` (min/max length ratios, threshold); post-net
  convs with folded batch norm + tanh; HiFi-GAN (normalise by mean/scale, weight-normed convs,
  transposed convs, multi-kernel residual blocks averaged, final leaky 0.01, tanh). The vocoder is
  found in `hifigan/` inside the folder or a sibling `speecht5_hifigan/`; a `speaker.json` next to
  the model is the default voice. Studio `speak_t5.rs`: Speak mode (mel growing while it runs,
  waveform, post-net mel, cross-attention alignment, stop probability; `prenet_dropout`,
  `speaker_file` on the `speak` act).
- Studio `compose.rs`: Speak's **Compose** mode for MusicGen (prompt, duration, guidance,
  temperature, seed; the delayed token grid filling while it generates, waveform, spectrogram,
  Play / Save WAV; `compose` act). Registry `audio-gen` → `Run::Partly`, views Speak.
- Round twenty (2026-11-18): `clap.rs` — **CLAP** (`ClapModel`). `Renamed` source view maps
  `audio_model.audio_encoder.*` onto `bb_swin::Swin::hf` names (no second Swin); new
  `Swin::project` / `norm_stem` let the fusion sit between patch projection and its norm.
  Features exactly as `ClapFeatureExtractor`: repeatpad/repeat/pad to 10 s, f64 radix-2 FFT,
  centred reflect frames, periodic Hann 1024 / hop 480, Slaney (rand_trunc) or HTK (fusion)
  filters, `10·log10(max(x,1e-10))`; batch norm per band, bicubic (A = −0.75, corners aligned)
  1001 → 1024 frames, fold to 256 × 256 (four 256-frame strips of 64 bands). Fused checkpoints:
  three local mel copies through the (4, 12)-strided `mel_conv2d`, AFF (local + global
  squeeze, sigmoid mix ×2) before the patch norm; with one clip `is_longer` is always set, as
  the extractor does. Clips > 10 s read their first 10 s (transformers: random crop). Text:
  `Encoder::from_source` (new; `open` calls it) on `Prefixed("text_model.")` with model_type
  roberta, CLS → pooler tanh → projection. `audio_model::AudioModel::Clap`, task "zero-shot";
  `kind.rs` clap / encodec → `SpeechToText`. CLI `audio CLAP clip.wav labels=a|b template=..
  texts=x|y dump=dir`. Studio `listen_clap.rs` (labels text area, template, similarity text,
  mel picture, ranked bars with cosines, HTSAT stage maps; acts `labels`, `similarity`) and
  `listen_codec.rs` (EnCodec alone: original vs decoded waveform, codebook grid, SNR keeping
  1..K codebooks with kbps). MusicGen: `continue_audio` (audio prompt laid into the delay
  pattern as `build_delay_pattern_mask` does; forced prompt columns still run both CFG passes for
  the caches), `Step` now carries `cond` / `uncond`; Compose "continue a clip" field +
  `continue` arg, a stopped run shows "stopped" and no RTF. `live_speak.rs`: Live for
  MusicGen (staircase grid, the two guidance predictions vs guided, partial EnCodec decode every
  ~0.5 s) and SpeechT5 (mel written with a moving head, waveform). `tutorial_sound.rs`: measured
  lessons (codec tokens + SNR, delay pattern of a greedy run, one step's CFG; SpeechT5 voice
  swap with the reversed speaker vector). `bench_sound.rs`: Music speed (RTF at 1/2/4 s), CLAP
  score (companion CLAP chosen in Benchmark, 100 × cosine, own-prompt top-1), Speech speed.
  Hardware rows for musicgen / speecht5 / clap / encodec. `speak_t5::mel_image`: 1st–99.5th
  percentile on a five-stop ramp (was min–max + 98th-percentile ceiling, saturating).
- `kind.rs`: transformers whisper / wav2vec2 / hubert / wavlm / AST → `SpeechToText`; vits →
  new `ModelKind::TextToSpeech`. Registry: asr / audio-encoder / tts now `Run::Partly`.
- Studio: Listen dispatches on `Opened::audio_runner_kind()` — Whisper keeps its stage (+ a
  timestamps checkbox, segment list, RTL transcripts shown whole); encoders get `listen_enc.rs`
  (waveform with word spans, CTC frame strip = each 20 ms frame's choice and top-3 on hover, words
  coloured by confidence, layers × frames map, attention from a query frame per layer, AST filter
  bank picture + class-token attention grids, top-k sound classes, pooled embedding). New **Speak**
  view (`speak.rs`): text → audio, Play through `voice::player` (dry with `MODELDIVE_VOICE_DRY`),
  Save WAV (save dialog / `save` act), waveform, spectrogram, per-character alignment from the
  durations, decoder-input latents, text-encoder attention. Live: `live_audio.rs` style (sound →
  frames → layers → text on one time axis, replay playhead; `MODELDIVE_LIVE_T` freezes it).
  Benchmark: `bench_audio.rs` (LibriSpeech test-clean WER/CER via the datasets-server with
  retries, labelled system-voice fallback; "Sound classes" sanity check; "Audio speed" RTF);
  `MODELDIVE_BENCH_RUN=1` + `MODELDIVE_BENCH_SUITE` + `MODELDIVE_BENCH_N` start a suite off screen.
  Hardware: working memory for raw-waveform encoders, AST clips and VITS per second.
- CLI: `modeldive audio MODEL INPUT [timestamps] [lang=xx] [translate] [out=f.wav] [noise] [dump=dir]`.
- Tests: `engine/tests/audio_runners13.rs` (fixtures `make_runners13.py speech|ast|vits`),
  `research/test-models/parity_runners13.py [--real]`.

## Reinforcement-learning policies (2026-11-18, round fourteen)

- `engine::rl_env`: CartPole-v1, MountainCar-v0, Pendulum-v1, Acrobot-v1 with Gymnasium 1.4's
  exact f64 dynamics (Pendulum keeps NumPy 2's float32 promotion of the torque terms; Acrobot's
  reset state is float32, RK4 like `rk4`), plus a 5×5 grid world of our own. `Pcg64::new(seed)`
  is NumPy's `SeedSequence` → `PCG64`, so `reset(seed=s)` and unseeded resets continue the same
  stream as Gymnasium. `max_steps` = the registered TimeLimit.
- `engine::rl_policy`: `Policy::open` reads an SB3 zip (unpacks `policy.pth` to `$TMPDIR`, reads
  `data` for the algorithm and `policy_kwargs.activation_fn`; A2C vs PPO by `clip_range`),
  a `<stem>.vec_normalize.pkl` / `vec_normalize.pkl` beside it (pickle, no code run), CleanRL
  `actor.N`/`critic.N`/`q_network.N` state dicts, or an ONNX graph. `act(obs)` = SB3
  `predict(deterministic=True)`: DQN argmax Q, PPO/A2C argmax logits or clipped Gaussian mean,
  SAC/TD3 tanh-squashed and unscaled to the action box; `Decision` also carries probs/Q/value and
  every hidden layer. `episode`/`evaluate` apply the TimeLimit and seed episodes `seed, seed+1…`.
- Studio: `ModelKind::Policy` (`kind.rs` detects SB3 zips and CleanRL dicts; registry family
  `rl-policy` forced), `Opened::policy()`, Live RL style `views/live_rl.rs` (env drawing, action
  bars/Q/Gaussian, actor lattice, V(s)/max-Q/return plot; act `episode {env, seed}`; env
  `MODELDIVE_RL_ENV`, `MODELDIVE_RL_SEED`, `MODELDIVE_T` freezes playback at 50 steps/s),
  Benchmark `bench_rl.rs` ("Episodic return" beside the zoo card's `results.json`, "Policy
  speed"), Tutorial lessons via `tutorial_data::measure_policy`, Hardware rows.
- CLI `modeldive rl MODEL [ENV] [episodes=N] [seed=S] [trace]`.
- Tests: `engine/tests/rl_runners14.rs` (fixtures from `research/test-models/make_runners14.py rl`:
  env traces 1000 steps, SB3 predict rows, seeded returns), `parity_runners14.py [--real]`
  (venv `native/.work/runners14/venv`: gymnasium 1.4 + stable-baselines3 2.9).

## Time-series forecasters (2026-11-18, round fifteen)

- `engine::ts`: `Forecaster::open` dispatches by config (`chronos_config` → Chronos / Bolt; `model_type`
  patchtst / time_series_transformer / informer / autoformer). `Input` (channels, time features,
  static covariates), `Options` (horizon, samples, seed, context, channel), `Forecast` (samples,
  direct quantiles, per-step `StepDist`, spans of the context, per-step weights over them, encoder
  attention, Autoformer decomposition, Chronos token probabilities). Our own xoshiro sampler
  (Student-t / normal / negative binomial), quantiles, MASE / sMAPE / CRPS, GluonTS time features,
  CSV `Table`, `input_from_table`.
- `ts_patchtst`: scaler → patches → shared/per-channel embedding + stored position table (+CLS) →
  batch/layer norm, pre/post-norm encoder, optional channel attention → flatten/pool/CLS head.
  Look inside = |head row · state| per patch (flatten head) or last-layer attention (pooled/CLS).
- `ts_tst`: lags/statics/time features exactly as `create_network_inputs`; TST decoder sampled one
  step at a time (full recompute, as `generate`); Informer ProbSparse with `sample_keys` (all keys
  when u_part ≥ L_K, else evenly spaced) — parity patches `torch.randint` the same way; Autoformer
  auto-correlation computed directly (O(L²), no FFT) with transformers' query-truncation quirk.
- `ts_chronos`: tokenizer is chronos' MeanScaleUniformBins (torch linspace in f32); sampling bans
  eos (min_new_tokens), top-k 50, temperature, top-p; horizons past 64 roll forward with the
  median. Bolt uses `s2s_run::encode_embeds` + `step_hidden` (added for it); contexts are cut to whole
  patches instead of NaN-padded + masked.
- Studio: `ModelKind::Forecaster` (detected before the T5 text-to-text check), `Opened::forecaster()`,
  `views/forecast.rs` (Forecast view; `Series` shared with Live/Benchmark/Tutorial), `views/ts_draw.rs`
  (fan, step card, weight strip), `views/live_ts.rs` (Live style: window sweep, fan growing,
  arcs; `MODELDIVE_T` freezes), `views/tutorial_ts.rs` (Pic::TsPieces/TsAttention/TsFan),
  `bench_ts.rs` (datasets-server rows cached in the settings folder; fallback labelled not real).
  Env: `MODELDIVE_FILE` (CSV), `MODELDIVE_TS_TARGET`, `MODELDIVE_TS_HORIZON`, `MODELDIVE_TS_SAMPLES`,
  `MODELDIVE_TS_STEP`, `MODELDIVE_TS_HOLDOUT`, `MODELDIVE_TS_SEED`.
- Tests: `engine/tests/ts_runners15.rs`; `research/test-models/make_runners15.py`, `parity_runners15.py [--real]`.

## Graph neural networks (2026-11-18, round sixteen)

- `engine::gnn`: `Graph` (nodes × features, directed edges src → dst as PyG's `edge_index`, edge
  features, batch vector + graph labels, Planetoid masks), `Step` (GCN, SAGE mean/max/sum/LSTM,
  GAT, GATv2, GIN/GINE with an inner step list, Linear, activations, BatchNorm, LayerNorm, Pool,
  LogSoftmax), `Gnn::run` → `Trace` (every step's rows; GAT attention per edge × head over the
  layer's own edge list, self loops last as PyG appends them). Self loops: non-loop edges + one
  loop per node (`remove_self_loops` + `add_self_loops`; `add_remaining_self_loops` gives the
  same for unweighted graphs — PyG ignores `improved` without edge weights). GAT edge features
  fill added loops with the mean of the node's incoming attributes (`fill_value="mean"`); the
  LSTM aggregator pads each node's incoming list with zero rows to the largest in-degree and
  takes the last output, as `to_dense_batch` + LSTM do. `link_scores` = σ(zᵤ·zᵥ);
  `smoothness` = mean cosine over 4,000 fixed pairs.
- `engine::gnn_load`: whole pickles and TorchScript give a module list (path, class, settings);
  `torch_geometric.nn.models` BasicGNN / MLP are run with their own norm/act order; other models
  run their children in registration order (TorchScript: the order and activations of the recorded
  `forward`, pooling from scatter/index_add lines). Plain state dicts recognise layers from tensor
  names; what they cannot hold comes from `<stem>.gnn.json` / `gnn.json` (`task`, `act`, `pool`,
  `layers.<path>.<flag>`), else ReLU between layers and mean pooling before a head. ONNX exports
  run through `graph::Network` (inputs `x`, `edge_index`, `batch`, `edge_attr`). The core torch
  reader's nesting limit went from 12 to 24 (BasicGNN GIN weights sit 14 levels deep).
- `engine::gnn_data`: bundled Karate / Cora / MUTAG (`engine/data/*.mdg.gz`, our gzip text format
  written by `research/test-models/gnn_data16.py`), edge lists (CSV/TSV/space, names or ids,
  undirected by default) + node-feature CSV (`label` column optional). `engine::gnn_layout`:
  Barnes–Hut repulsion, springs, per-component gravity, cooling; deterministic for a seed.
- Studio: `ModelKind::Gnn` (kind.rs: torch_geometric classes, PyG tensor names, `edge_index`
  ONNX input), registry family `gnn` runnable, `Opened::gnn()`. `views/graph_core.rs`
  (`GraphRun` = one measured run with PCA projections per layer; `LayoutWorker` = the layout on
  its own thread, positions copied under a mutex; `GraphCanvas` = pan/zoom/drag/select with a
  pixel cache and at most 12,000 edges (2,000 while moving)), `views/graph.rs` (Graph view; acts
  `dataset`, `select`, `colour`, `molecule`, `tab`, `read`), `views/live_gnn.rs` (Live style),
  `views/tutorial_gnn.rs` (`Pic::GnnPass/GnnWeights/GnnSmooth`), `bench_gnn.rs`, Hardware rows.
  Env: `MODELDIVE_GNN_DATA`, `MODELDIVE_GNN_NODE`, `MODELDIVE_GNN_HOPS`, `MODELDIVE_GNN_COLOR`,
  `MODELDIVE_GNN_TAB`, `MODELDIVE_GNN_LAYER`, `MODELDIVE_GNN_GRAPH`, `MODELDIVE_GNN_SEED`,
  `MODELDIVE_GNN_NOCACHE` (timing), Live `MODELDIVE_T`.
- CLI `modeldive gnn MODEL [DATA] [split=] [values] [pairs=a-b,..] [edges=FILE.json] [layout=N
  seed=S]`; `modeldive bench MODEL "Cora node classification" N` (also "MUTAG graph
  classification", "Karate club", "Graph speed").
- Tests: `engine/tests/gnn_runners16.rs` (`MODELDIVE_GNN_FIXTURES=dir` for the full set);
  `research/test-models/make_runners16.py [--repo]`, `train_runners16.py`, `parity_runners16.py
  [--real]` (venv `native/.work/runners16/venv`: torch 2.15 + torch_geometric 2.8.1).
- Shared: `ui::charts::sane_range` gives every chart axis a minimum span (5 % of the values' size)
  and round ticks; the Live RL value plot uses it.

## GANs and normalising flows (2026-11-18, round seventeen)

Engine (no crates): `gen_nn` (C×H×W maps, conv2d / conv_transpose2d through `Linear` matmuls, `upfirdn2d` as in StyleGAN's native path, squeeze/unsqueeze, f64 Gauss–Jordan inverse + log|det|), `gan` (DCGAN-style `Dcgan` from a pickled module list — classes and stride/padding/slope read from the pickle —, a TorchScript archive — classes from the module tree, stride/padding from each `_convolution` call in the recorded code — or a state dict with the pytorch/examples conventions + `<stem>.gen.json` sidecar; `StyleGan2` in rosinality's layout: PixelNorm + EqualLinear mapping (lr_mul 0.01), modulated / demodulated convs, transposed-conv upsample + [1,3,3,1] blur, noise buffers, ToRGB skip upsampling, truncation towards `latent_avg` or a measured mean of 4096 mapped latents; `g_ema.` checkpoints), `flow` (`Glow` in rosinality's layout: ActNorm, LU or plain 1×1 convs, affine (sigmoid(log s+2)) or additive coupling with ZeroConv, multi-scale squeeze/split with learned priors; encode with per-step log-dets, decode exact or sampled with a temperature; `RealNvp` tabular with mask/s/t MLPs; `bits_per_dim`), `gen` (`Gen` facade: detection, `z_from_seed` = torch's CPU `manual_seed`+`randn`, generate, lerp/slerp, power-iteration principal directions, RGBA conversion; ONNX generators through the graph interpreter). `ModelKind::Generative`; registry families `gan` (now runnable) and new `flow`. CLI `modeldive gen MODEL [seed=|z=SPEC] [psi=] [wavg=] [x=] [eps=] [zs=] [values] [time=N]`; `modeldive bench MODEL "Generation speed"|"Flow bits per dimension" N`.

App: Generate view GAN / flow mode (`views/gen_gan.rs`, data in `views/gen_run.rs` shared with Live and Tutorial): Samples (seed, ψ, temperature, 16-seed grid; click a cell), Latent directions (5 sliders along PCs of 256 sampled latents — w for StyleGAN2, z otherwise), Interpolate (two seeds, linear/spherical, scrubber + 8-step strip), Encode for flows (Workspace picture, else bundled MNIST digit / own sample → z → decoded; log p(x), bits/dim, reconstruction error, per-layer log-det bars). Class picker shows "unconditional" (no conditional model supported). Live generative style (`live_gen.rs`): z → mapping layers → w, then the picture at every resolution (StyleGAN2), every layer (DCGAN), flow steps with log-det bars (Glow), Gaussian cloud bent coupling by coupling (RealNVP). Tutorial (`tutorial_gen.rs`): four measured lessons (noise in/picture out, how the picture is built, walking the latent space, an exact likelihood). Benchmark (`bench_gen.rs`): speed; flow bits/dim on MNIST test rows from the datasets-server (JPEG, area-averaged to 16×16) with 32 bundled digits (`mnist16.rs`) as the labelled fallback; RealNVP NLL on synthetic two moons; no GAN quality metric (FID out of scope). Hardware rows; acts `sample`, `latent`, `interpolate`, `encode` on Generate and `run {seed}` on Live. Env: `MODELDIVE_GAN_TAB|SEED|SEED_B|PSI|T|SLIDERS|LERP`.

Tests: `engine/tests/gen_runners17.rs` (fixtures `tests/fixtures/runners17`, 360 KB); `research/test-models/make_runners17.py`, `parity_runners17.py [--real]`, `train_runners17.py` (references copied as text into `research/test-models/runners17_ref/`: pytorch/examples DCGAN, rosinality stylegan2 `model.py` + CPU op shim (one-line `CHANNELS` hook for tiny channels), rosinality glow `model.py`, a small tabular RealNVP).

## Recommenders; NomicBERT and JinaBERT v2 (2026-11-18, round eighteen)

Engine (no crates): `rec` (`Rec` with `Body` per family: MF (u·i + biases), two-tower (user/item towers, L2-normalised, cosine / temperature; item tower reads an EmbeddingBag-mean genre bag), NeuMF (GMF ⊕ MLP → predict), Wide & Deep, DeepFM (first order + FM pairs + deep), DCN-v2 (full-rank cross layers, stacked) on categorical `Field`s (EmbeddingBag mean/sum for bags), SASRec (pmixer layout: √d-scaled item + position embeddings, pre-LN causal `nn.MultiheadAttention`, conv1×1 FFN, pads zeroed, last LN) and BERT4Rec (post-norm `nn.TransformerEncoder`, history + [MASK], key padding masked, `out_bias`); `score_all`, `top` (history left out, ties by id), `explain` (exact additive parts for MF / two-tower / NeuMF / W&D / DeepFM; occlusion for DCN fields and sequential history items, plus last-block attention over the history; DCN cross-layer step sizes), `trace` (stages for Live), `item_vectors`, `nearest`), `rec_load` (recognised from parameter names — conventions in `research/test-models/runners18_ref/recsys.py` —; state dict + `<stem>.rec.json` / `rec.json` sidecar (`arch`, `fields`, `heads`, `max_len`, `first_item`, `items`, `temperature`, `data`), pickles (module settings, e.g. `num_heads`), TorchScript (weights by module path; heads from the sidecar), ONNX through `graph::Network` (inputs `user`+`item` [+`genre`,`genre_offsets`], `seq`, or one per field; EmbeddingBag exports as Loop+Gather+ReduceSum, already supported — no new ops); scores only), `rec_data` (MovieLens-100K from folder or zip, fetched once from GroupLens into the settings cache (`fetch_movielens`), or a JSON dataset; leave-one-out by (time, item id); `rank_of` / `add_rank` / `finish` for HR@k, NDCG@k, recall@k, MRR over the full catalogue). `ModelKind::Recommender`; registry family `recommender` (runnable). CLI `modeldive recommend MODEL [user=] [history=] [seen=] [k=] [data=FILE|ml-100k] [explain=] [near=] [values] [all]`; `modeldive bench MODEL "Leave-one-out ranking"|"Recommendation speed" N`.

App: `views/rec_run.rs` (model + dataset + item vectors, PCA map, k-means clusters, popularity; `Opened::rec()`), Recommend view `views/recommend.rs` (user slider or typed history of ids/titles, top-k with scores, nearest items + history, explanation bars / attention, item map coloured by cluster or genre — rasterised once per size and colouring; acts `user`, `history`, `explain`, `select`, `tab`, `colour`, `read`; env `MODELDIVE_REC_USER|HISTORY|K|TAB|ITEM|COLOR`), Live style `views/live_rec.rs` (stages light up as cell strips, then the scores fill the list; act `run` = next user; `MODELDIVE_T` freezes), Tutorial `views/tutorial_rec.rs` (`Pic::RecEmbed|RecDot|RecCross|RecAttend`, measured on the model), `bench_rec.rs`, Hardware rows.

Encoders: `enc_glu.rs` — NomicBERT (`nomic_bert`: fused Wqkv, rotary over `rotary_emb_fraction` of each head (half or interleaved), SwiGLU/GeGLU/GLU fc11·act(fc12), post-norm, `emb_ln`; dynamic-NTK past the trained length ignored; pre-norm / MoE refused) and JinaBERT v2 (`bert` + `position_embedding_type: alibi`, symmetric ALiBi, GeGLU/ReGLU on `gated_layers` halves, `mlp.layernorm`; q/k layer norms refused). `Encoder::task_prefixes()` (Nomic) → Encode shows prefix buttons. `enc_gguf.rs` reads llama.cpp `nomic-bert` and `jina-bert-v2` layouts (WordPiece vocab only).

Tests: `engine/tests/rec_runners18.rs` (in-repo fixtures `tests/fixtures/runners18`, 412 KB: every recommender's state dict + one other path, Nomic/Jina embedders and GGUFs); `research/test-models/make_runners18.py` (+ `make_runners18_rec.py`; full set in `native/.work/runners18/fixtures`), `parity_runners18.py [--real]`, `train_runners18.py` (MovieLens-100K, all eight models), `real_runners18.py` (jina-embeddings-v2-small-en and its GGUF, nomic-embed-text-v1.5 Q8_0 GGUF dequantised into the port). References are ports written by reading the published remote code; the downloaded remote code itself is never executed.

## Weights tooling: the Convert tab (2026-11-18)

`modeldive_engine::weights` (engine now depends on `modeldive-analysis` for LAPACK-backed SVD):

- `quants` — llama.cpp's block quantisers written from ggml's reference algorithms: Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K…Q6_K, IQ4_NL, IQ4_XS, each with the importance-weighted (`_impl`) search where ggml has one. Bit-exact with LM Studio's libggml (`research/test-models/quant_ref.py compare`, fixtures in `engine/tests/fixtures/weights`). Bit-exactness needed the *compiled* arithmetic, not just the C source: clang on arm64 contracts `a*b+c` into FMA in scalar unrolled loops but not in vectorised ones, and inlined copies of the same static helper differ from the out-of-line one. `make_qx_quants(…, fused: (first pass, search))` and per-function choices (`make_qkx2` sums unfused, `make_qkx3` fused, IQ4 / legacy `sigma2` unfused, Q6_K both paths `(false, true)`) were read off the disassembly (`objdump` of `libggml-base.dylib`). `f16` = round-to-nearest-even half conversion; `bf16_bits` = ggml's bf16 rounding.
- `gguf_file` — a GGUF as data (every key/value kept whole, typed `Value`) and a streaming `Writer` (header first, tensor data written a chunk at a time, padded to `general.alignment`).
- `input` — a model opened for streaming: GGUF (raw rows, dequantised rows) or Hugging Face safetensors mapped to llama.cpp names (Llama / Mistral / Qwen2 / Qwen3; q/k rows permuted for Llama-style rotary like `convert_hf_to_gguf.py`). `hfmeta` writes the architecture keys and the byte-level BPE tokenizer (tokens, token types incl. `does_token_look_special`, merges, special ids, `add_bos_token`, chat template).
- `quantize` — presets (`llama_ftype`) and `plan`: llama.cpp's `llama_tensor_get_type` rules (output / tied embeddings → Q6_K, `attn_v` / `ffn_down` / `attn_output` bumps with `use_more_bits`, GQA ≥ 4 cases, row-length fallbacks), indexed by layer number; vectors from safetensors become F32 (llama.cpp's CPU kernels need it), then recipe overrides (glob → type) and output / embedding types. `run` streams rows (`Options::chunk_bytes`, default 64 MB of f32), quantises rows in parallel, writes `name.gguf.part` and renames at the end (a cancel removes it).
- `imatrix` — activation taps on `linear::Linear` (`Linear::tag` = tensor name, `linear::TapGuard` installs one process-wide `Tap`), Σx² per input column and token counts per matrix; saved as llama.cpp's legacy `.dat` or `imatrix.gguf` (`<name>.in_sum2` / `<name>.counts`), loaded from both.
- `fidelity` — two models on the same windows (`ctx`, second half scored as llama-perplexity does): KL(P‖Q) per token (mean, median, p90, p99, max), top-1 agreement, perplexity of both, relative MSE of the residual stream after every block (`Record::states`) and of the logits; `tensor_errors` = per-tensor relative RMS error, plain and weighted by an importance matrix ("which tensors suffer most", feeding the mixed-precision picker).
- `tools` — any readable model to safetensors (dequantise / dtype cast, un-permuting Llama q/k back to Hugging Face order, shard split with an index, shard merge), GGUF rewrite (typed key edits with validation, remove, rename / strip with unique and < 64-byte names, split/merge in llama.cpp's gguf-split layout `name-0000k-of-0000n.gguf` with `split.*` keys).
- `merge` — mergekit's linear, SLERP, task arithmetic, TIES (magnitude top-k, sign consensus with torch `sign(0) = 0`), DARE (deterministic splitmix64 keep mask, reproduced in the Python reference) with or without TIES; `lora` — PEFT adapters: merge (`W + α/r·B·A`, rsLoRA), extract (top-r eigenvectors of the smaller Gram matrix of ΔW, B = U√S, A = √S·Vᵀ), resize.
- `spectra` — WeightWatcher-style per-matrix analysis on `analysis::spectral` (singular values, ESD of XᵀX/N, power-law alpha, stable rank, eigenvalues above the Marchenko–Pastur edge for the matrix's own variance = spikes) with a per-layer summary.
- `ops` — one entry point `run(op, json_args, progress)` for every operation (`plan quantize imatrix kld tensor_errors merge lora_merge lora_extract lora_resize cast meta_read meta_edit spectra`), recipes (`recipe` file or object merged under the arguments; `save_recipe` / `list_recipes` in `<settings>/recipes`), and `estimate` (output size from the plan, memory, time from measured throughputs).

CLI (`crates/cli/src/weights_cmd.rs`): `modeldive quantize IN OUT PRESET [imatrix= recipe= override=PAT:TYPE,.. output_type= embedding_type= pure chunk_bytes= plan]`, `imatrix MODEL OUT [text_file= chunk_size= chunks=]`, `kld BASE QUANT [text_file= ctx= chunks= tensors imatrix=]`, `merge OUT METHOD M[:w].. [base= t= density= seed=]`, `lora merge|extract|resize`, `cast IN OUT [dtype= shard_size= rename= strip=]`, `meta IN [OUT] [set= remove= rename= strip= shard_size=]`, `spectra MODEL [filter=]`, `estimate OP …`; `quantize-raw TYPE IN.f32 COLS OUT [IM.f32]` is the test hook.

Studio: `views/convert.rs` (Section::Convert, applies to every model kind): tabs Quantise (recipe builder: input/output, preset, imatrix file or Compute, per-tensor rules, save/load recipes; the plan table with each tensor's type and why; a before-run estimate), Fidelity (KL cards, error-per-block chart, per-tensor table), Mixed precision (click a tensor to step its type up; rules join the recipe), Files (cast, split, metadata table + queued key edits, rename/strip), Merge, LoRA. One job at a time (`imatrix` / `kld` run on the model queue via `Job::spawn_model`), progress card with Cancel on every tab, each finished job appended to the results store as `convert.<op>`. Every control is a declared action (`view.convert.*` capabilities for API / MCP / assistant). Health gained a Spectra tab (`view.health.tab`, `view.health.spectra`).

Tests: `engine/tests/weights.rs` (bit-exact fixtures, round-trip bounds, streaming under a 16 KB cap = identical bytes, recipes, cancel, metadata validation, split/merge, GGUF → safetensors, imatrix formats, merge and LoRA formulas); `research/test-models/parity_weights.py [--llama] [--real]` (mergekit formulas, PEFT `merge_and_unload`, numpy optimal SVD, torch pre-hook imatrix, Llama permutation round trip + gguf-py, libllama `llama_model_quantize` byte comparison for 14 presets, llama-server load and generation); tiny models from `research/test-models/make_weights.py`.

Part 0 fixes of this round: `parity_runners14.py --real` runs the SB3 reference with one torch thread and deterministic kernels (threaded float32 GEMM could move the last bits of an action under load and flip a later action in chaotic environments); Live's `busy()` no longer counts the vision–language and diffusion styles of other models (an idle VLM state with no job and an un-autostarted diffusion state kept every Live snapshot busy until the 600 s timeout). `MODELDIVE_BUSY_LOG=1` prints what keeps a snapshot busy.

## Convert round two, part A (2026-11-19)

- `weights::mlx_out` — MLX output: an mlx-lm folder from anything `gguf::open` reads (safetensors, shards, GGUF dequantised under Hugging Face names with q/k rows un-permuted by `tools::read_hf`, our other readers). Quantised: 2-D `*.weight` tensors that are Linear / Embedding weights (not norms, conv, position tables) whose last dimension divides the group; written as `weight` (uint32, a little-endian bit stream of codes, which is MLX's layout for 2/4/8 bits and its 3-/5-byte packs for 3/5/6 bits), `scales` and `biases` (affine, in the float type) or `scales` (uint8 e8m0 for mxfp4/mxfp8, e4m3 for nvfp4). `config.json` gets `quantization` and `quantization_config` (`group_size`, `bits`, `mode`, plus one entry per module for mixed bits and per-module rules; `false` for modules kept in float), `eos_token_id` from `generation_config.json` as mlx-lm does; tokenizer files copied; shards at 5 GB with `model.safetensors.index.json`. `Params::check` enforces MLX's limits (affine bits 2/3/4/5/6/8, groups 32/64/128; mxfp4 32×4, mxfp8 32×8, nvfp4 16×4). mlx-lm's `mixed_2_6 / mixed_3_4 / mixed_3_6 / mixed_4_6` predicate is reproduced (layer index, `use_more_bits`, v_proj / down_proj / lm_head high).
- Two kernels: `Kernel::Metal` (default; what `mlx_lm.convert` uses on a Mac — max starts at 0, `round` half away from zero; fp modes in f32 with values times the reciprocal of the decoded scale) and `Kernel::Cpu` (`mlx/backend/cpu/quantized.cpp` and the `fp_quantize` fallback in `mlx/ops.cpp`, which rounds each op to the array's dtype). Both bit-exact with `mx.quantize` on their stream for f32 / bf16 / f16 inputs (`.work/convert2/mlx_ref.py`, testing hook `modeldive mlx-raw MODE BITS GROUP DTYPE IN.f32 OUT`, `MODELDIVE_MLX_KERNEL=cpu`).
- `quants`: TQ1_0 / TQ2_0 (ggml's `quantize_row_tq*_ref`, no importance weights) and presets `TQ1_0` (ftype 36) / `TQ2_0` (37) with llama.cpp's token_embd → Q4_K rule and Q4_0 row-length fallback; core's reader decodes TQ1_0.
- `ops`: `mlx`, `mlx_plan` (per-tensor plan, bits per weight, estimate); CLI `modeldive mlx IN OUT_DIR [bits= group_size= mode= mixed= override=GLOB:BITS[/GROUP][/MODE]|GLOB:float dtype= shard_size= plan]`.
- Studio Convert → Quantise: a Format switch (GGUF | MLX); MLX shows mode, bits, group size, mixed recipe and per-module rules; a "Runs in: …" line under the chooser for each format/preset; acts `format`, `mlx_options`; `quantize` writes MLX when the format is MLX; results land as `convert.mlx`.

## Convert round two, part A2 (2026-11-19): i-quants and more GGUF architectures

- `weights::iq` — IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S ported from ggml's `ggml-quants.c` (fc9ce6b, the build LM Studio ships): neighbour maps built as `iq2xs_init_impl` / `iq3xs_init_impl` do (2-bit E8 grids of 256/512/1024 points for IQ2, the 2048-point ternary grid for IQ1, 3-bit D4 grids of 256/512 for IQ3; points off the grid get the nearest 1–3 distance shells), the importance-weighted scale searches, IQ1's exhaustive two-boundary split over sorted values. Grid tables in `core::readers::iq_tables` (generated from `ggml-common.h` / `ggml-quants.c` by `.work/convert3/gen/tables.py`); core's `quant::decode` dequantises all seven, so the engine runs them through its generic row-decode matmul path. Bit-exact with libggml (`quant_ref.py compare`, all types with/without imatrix). Things it took to be exact: clang fuses `Σ w·x·q` into FMAs in the IQ2 searches but not the IQ3 ones (its vectoriser splits `fmuladd` there); ggml keeps `make_qp_quants`' levels in `uint8_t` (a sign-flipped value wraps); IQ3_S advances its qs/sign pointers only past written sub-blocks; IQ1's ties are ordered by Apple libc's `qsort` (ported element for element — `iq::bsd_qsort`; its heapsort fallback is replaced by an insertion sort, unreachable for 16/32 elements in practice).
- Presets IQ3_M / IQ3_S / IQ3_XS / IQ3_XXS / IQ2_M / IQ2_S / IQ2_XS / IQ2_XXS / IQ1_M / IQ1_S (llama ftypes 27/26/22/23/29/28/20/19/31/24) with `llama_tensor_get_type`'s rules from that build (low-bit branch for attn_v / ffn_down / attn_output, output → Q5_K, token_embd → Q2_K / IQ3_S, attn_q/k for IQ3_XS/IQ3_XXS, ffn_up/gate for IQ3_XS, attn_qkv bumps, n_expert = 8 rules) and its fallbacks (grid types → IQ4_NL, Q2_K/Q3_K/TQ → Q4_0 for short rows). `quantize::tensor_requires_imatrix` refuses IQ3_XXS/IQ2_*/IQ1_* (not on token_embd/output) without an importance matrix, as `llama-quantize` does. Stacked expert tensors take one imatrix row per expert.
- GGUF from safetensors for more families (`weights::input` + `hfmeta`): SentencePiece `tokenizer.model` (protobuf read by hand → `llama` vocab with scores and types, added_tokens.json / added_tokens_decoder / Phi-3's tokenizer.json added tokens, special ids from config.json or tokenizer_config strings), Gemma 1/2/3 (norm weights + 1 in f32, `post_attention_norm` / `post_ffw_norm`, soft-capping keys, sliding window, Gemma 3's `rope.freq_base_swa`, `add_space_prefix` false, Gemma's eot id), Phi-3 (fused `attn_qkv` / gate-up `ffn_up`, `rope.scaling.original_context_length`, rope dimension from partial_rotary_factor), Llama 3 rope scaling (`rope_freqs.weight` as `LlamaModel.generate_extra_tensors` computes it), MoE (Mixtral `block_sparse_moe`, Qwen2/3-MoE `mlp.experts` + shared expert: experts stacked into `ffn_{gate,up,down}_exps` 3-D tensors through `Src::Stack`, router `ffn_gate_inp` kept F32, expert keys), transformers-5 `rope_parameters` as well as `rope_theta`/`rope_scaling`, tokenizer normalizer flags and `add_eos_token` as newer gguf-py writes them. Checked by `research/test-models/parity_gguf_arch.py` against `convert_hf_to_gguf.py` (master) on tiny random fixtures (`make_arch_fixtures.py`): same keys, values, tensor names, shapes, types and bytes; llama-server loads each and a Q4_K_M of each.
- Not yet: BERT / nomic-bert embedders (the converter rejects our made-up WordPiece vocab's pre-tokenizer hash, so there is no reference yet), generic "ModelDive-only" GGUF for other architectures, longrope/yarn rope scaling (refused with a message), Unigram tokenizer.json → `t5` vocab, MLX MoE / quant_predicate / GGUF-sourced tokenizer.json / plan From-Why columns.

## Convert round two, part A3 (2026-11-19): A2 leftovers

- Q6_K with an importance matrix is now byte-identical with LM Studio's libggml in every block. Reading its `_quantize_q6_K` disassembly: the loop over a super-block's 16 sub-blocks is peeled — sub-block 0 calls the outlined `make_qx_quants` (vectorised, nothing fused, sums in element order), sub-blocks 1–15 are inlined with the first pass vectorised (unfused) and the scale search unrolled into scalar `fmadd`s. `q6_k` passes `fused = (false, false)` for sub-block 0 and `(false, true)` for the rest when weights are given; without weights `quantize_row_q6_K_ref` keeps `(false, true)` everywhere. `parity_weights.py --llama` tiny Q4_K_M (imatrix) now has 0 data differences.
- GGUF from safetensors (`weights::hfmeta` / `input`):
  - Rope scaling as `TextModel.set_gguf_parameters` writes it for every architecture except Gemma 1/2 and Phi-3 (which write their own): linear (type + factor), YaRN (type, factor, original context, `yarn_truncate`, `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast/slow`), longrope (type only). Phi-3 longrope / YaRN: `rope_factors_long.weight` / `rope_factors_short.weight` (F32, first in the file) and `rope.scaling.attn_factor` as `Phi3MiniModel.generate_extra_tensors` computes it. `check_supported` now accepts yarn everywhere and longrope on Phi-3 with factors.
  - Gemma 3 drops out-of-vocabulary embedding rows (`gemma3_vocab_rows`: the SentencePiece vocabulary as padded to `vocab_size`, or tokenizer.json vocab + added tokens), as `Gemma3Model.modify_tensors` does.
  - BERT (`model_type` bert): tensor names as `BertModel.filter_tensors` + gguf-py's map (`bert.` prefix, gamma/beta, pooler and MLM heads dropped), `bert.*` keys (no kv heads, no rope, `attention.causal` false, `pooling_type` from sentence-transformers modules.json), WordPiece tokenizer.json → `bert` vocab in phantom-space form (word starts get ▁, `##` stripped, control tokens untouched, `[PADn]` fillers), `token_type_count`, SpecialVocab rules (cls stands in for bos, sep for eos, sep / mask ids, TemplateProcessing / RobertaProcessing → add_bos / add_eos / add_sep). `pre` is written as `default` (llama.cpp's WPM tokenizer does not use it).
  - Checked by `parity_gguf_arch.py` (now 12 fixtures; `MD_ARCH_WORK` picks the scratch folder): `phi3-long`, `qwen2-yarn`, `gemma3-oov` (13 embedding rows past `vocab_size`, linear ×8) and `bert` (WordPiece vocab built with `tokenizers`) are key-, tensor- and byte-identical to `convert_hf_to_gguf.py` (master); llama-server loads each and a Q4_K_M of each (BERT through `/embedding`).
- MLX (`weights::mlx_out`):
  - Mixture of experts: per-expert weights (Mixtral `block_sparse_moe.experts.E.w1/w2/w3`, Qwen `mlp.experts.E.{gate,up,down}_proj`) are stacked as mlx-lm's `sanitize` does into `…switch_mlp.{gate,up,down}_proj.weight` `[E, out, in]` and quantised row by row (SwitchLinear); `Pick` reads across the expert tensors.
  - mlx-lm's quantisation predicate: only modules with a weight whose last dimension divides the default group size; the model's own `quant_predicate` for the families converted here (Qwen3-MoE: `mlp.gate` at 8 bits, group 64, written to the config as `{group_size, bits}`); recipe entries written as mlx-lm writes them (no `mode`).
  - From a GGUF: `hfmeta::tokenizer_json_from_gguf` rebuilds tokenizer.json (byte-level BPE vocab, merges, added tokens, NFC normaliser, llama.cpp's split regex for `qwen2` / `llama-bpe`, ByteLevel otherwise) and tokenizer_config.json (special tokens, chat template) when the GGUF's tokenizer is `gpt2`.
  - The plan carries `from` (stored dtype, `×E` for stacked experts) and `why` (preset, recipe, model rule, override, kept (override), fallback (row length), kept (not a matrix)), shown in the Convert table's From / Why columns.
  - Checked by `research/test-models/parity_mlx_moe.py` (run with the .venv's mlx 0.32.3 / mlx-lm 0.32.0): Mixtral, Qwen2-MoE and Qwen3-MoE folders tensor-identical to `mlx_lm.convert` for affine 4b g64, 3b g32, mixed_3_6 and mxfp4, same config quantization blocks (mlx-lm 0.32.0 writes some recipe entries with `group_size: null`; compared as the default), mlx_lm loads and generates; MLX from a GGUF: rebuilt tokenizer.json encodes 3 texts (9,809 tokens) exactly like the original and mlx_lm loads the folder.
- Convert view: the "Runs in …" line under the chooser wraps (`ui.paragraph`) instead of being cut off.
- Not yet: nomic-bert, Unigram tokenizer.json → `t5` vocab, generic ModelDive-only GGUF for other architectures with llama.cpp status in the chooser, BERT classifier heads (`id2label`), tokenizer.json from a SentencePiece / WordPiece GGUF, model `quant_predicate`s of mlx-lm families we do not convert.

## Convert round two, part B (2026-11-19): Hugging Face quantised layouts

- Writer `engine::weights::hfquant` (op `hfquant` / `hfquant_plan`, CLI `modeldive hfquant IN OUT_DIR METHOD k=v…`, Convert → Quantise → Format "Hugging Face", action `view.convert.hf_options`): methods `gptq`, `awq`, `rtn`, `fp8`, `nf4`, `fp4`, `int8`. Output is one folder: `model.safetensors` (quantised linears replaced by their stored pieces, everything else in its own dtype), `config.json` with the `quantization_config` the reference loader expects, tokenizer side files copied.
  - GPTQ: IST-DASLab / AutoGPTQ `fasterquant` (block 128, `find_params` on the outer W at each group start, act-order permutation, damp, dead columns) with Hinv's upper factor from a Cholesky of the row/column-reversed Hessian and a column-wise triangular inverse (own f64 code, parallel over `pool`; Accelerate's LAPACK `dpotrf_`/`dtrtri_` via a hand-written FFI crashed intermittently and was removed); block updates through `analysis::linalg::sgemm`. Hessian `2/n Σ x xᵀ` from one full-precision forward over the calibration text through `linear::Tap` (shared inputs: q/k/v and gate/up keep one Hessian), layers in passes so statistics stay under 6 GB. Layout: GPTQModel / AutoGPTQ v1 (`checkpoint_format: gptq`: qweight `[in·b/32, out]`, qzeros = zero−1 per field, fp16 scales, g_idx), 2/4/8 bits, group or per channel, sym/asym. RTN = the same with H = I (no Cholesky).
  - AWQ: AutoAWQ's `_search_best_scale` (duo scaling, 20-point grid) per group of linears sharing an input, scales folded into input_layernorm / post_attention_layernorm / up_proj (o_proj only when v_proj's output matches, as AutoAWQ), inputs divided by s, then `_compute_best_clip` (512 sampled tokens, 10 shrink steps) on all but q/k; GEMM layout (`[in, out/8]` words in AutoAWQ nibble order, zeros packed alike, fp16 scales).
  - FP8: E4M3 (or E5M2) with absmax scales per tensor, per channel or 128×128 block; compressed-tensors `float-quantized` (`weight_scale` in the model dtype, the quotient rounded to that dtype before the cast as compressed-tensors does; dynamic per-token / per-group fp8 input activations declared) or transformers' fine-grained `fp8` (`weight_scale_inv` f32 blocks). E5M2 uses the compressed-tensors shape with a `modeldive_fp8_format` marker (reference loaders only take E4M3).
  - bitsandbytes: NF4 / FP4 exactly as bitsandbytes' default kernel (`x · (1/absmax)`, bucketize on midpoints of the stably sorted book, FP4's ±0 ordering), weight `[n/2, 1]` uint8 + `absmax` + `quant_map` + `quant_state.bitsandbytes__nf4` JSON; LLM.int8() as `int8_vectorwise_quant` (`weight` int8 + `SCB`). No double quantisation on write.
  - Defaults for every family: 2-D `*.weight` matrices only; embeddings, heads (`lm_head`, `classifier`, `head.weight`, `score`), norms, routers, patch / position tables, pooler stay in full precision; `skip=` globs add more; a tied `lm_head` is listed as not converted. Calibrated methods use text only where the engine loads the model as a language model; other families (vision, audio, encoders) get GPTQ/AWQ layouts without activations (RTN-equivalent; the report says so in `calibration`).
  - Live: progress per matrix with its relative weight error (dequantised through the reader's decoder), result JSON lists every tensor's error.
- Reader `core::readers::hfquant` (wraps every safetensors source after the MLX wrapper): GPTQ v1/v2, AWQ GEMM, bitsandbytes 4-bit (incl. nested/double-quantised absmax) and int8, FP8/int8 × `weight_scale`/`weight_scale_inv` (tensor/row/group/block), compressed-tensors `pack-quantized`; each layer is presented as its dequantised `weight` (dtype labels `GPTQ_INT4`, `AWQ_INT4`, `BNB_NF4`, `FP8_E4M3`…), aux tensors hidden, one decoded tensor cached. So the engine runs these folders (ours and third-party ones) and Fidelity (`kld`) compares them.
- Fidelity, Qwen2.5-1.5B-Instruct (bf16 safetensors; `.work/convertB/qwen.sh`; engine `kld` on 8 windows of 512 tokens of FEATURES_SURVEY.md, a text not used for calibration; calibration 16 × 512 tokens of the repo calibration text; base perplexity 20.17):

  | method | bits/weight (quantised matrices) | time | KL mean | top-1 | perplexity |
  |---|---|---|---|---|---|
  | FP8 E4M3 per channel (compressed-tensors) | 8.01 | 23 s | 0.0061 | 95.4 % | 20.30 |
  | FP8 E4M3 128×128 blocks | 8.00 | 31 s | 0.0056 | 95.4 % | 20.19 |
  | bitsandbytes int8 | 8.02 | 18 s | 0.0013 | 97.4 % | 20.23 |
  | GPTQ 8-bit g128 | 8.20 | 1299 s | 0.0003 | 99.0 % | 20.17 |
  | bitsandbytes NF4 | 4.50 | 19 s | 0.089 | 85.1 % | 21.63 |
  | bitsandbytes FP4 | 4.50 | 19 s | 0.191 | 78.2 % | 23.57 |
  | RTN 4-bit g128 sym (GPTQ layout) | 4.17 | 64 s | 0.181 | 78.5 % | 23.15 |
  | GPTQ 4-bit g128 sym | 4.17 | 1051 s | 0.113 | 84.0 % | 21.91 |
  | GPTQ 4-bit g128 sym act-order | 4.17 | 784 s | 0.081 | 85.5 % | 21.75 |
  | AWQ 4-bit g128 (zero point) | 4.16 | 1056 s | 0.099 | 84.5 % | 21.87 |

  With the GPTQ defaults of 2048 calibration tokens and damp 0.01, GPTQ was worse than RTN (KL 0.207 / 0.226 act-order): it over-fits the few tokens. A torch probe (`.work/convertB/gptq_probe.py`, held-out output error of layer 5 with the reference `fasterquant`) shows the same: down_proj 0.151 (2048 tok, damp 0.01) vs RTN 0.120, 0.106 with 8192 tokens and damp 0.1. Defaults are now 16 × 512 tokens and damp 0.1. FP8 here quantises weights only; the engine runs activations in float (compressed-tensors / vLLM would also quantise activations to FP8 at run time).
- Fidelity, DeiT-tiny (ImageNet classifier, 5.7 M parameters, `.work/convertB/deit.sh`; 64 CIFAR-10 test pictures + 2 photos, upscaled by the model's own preprocessing; metric = KL of class distributions, top-1 agreement and top-5 overlap with the float model; no calibration for image models yet, so GPTQ/AWQ are their layouts with round-to-nearest; group 64 because the width is 192):

  | method | bits/weight | KL mean | top-1 agree | top-5 overlap |
  |---|---|---|---|---|
  | RTN 8-bit g64 | 8.57 | 0.0006 | 98.5 % | 97.3 % |
  | bitsandbytes int8 | 8.17 | 0.0010 | 95.5 % | 97.6 % |
  | FP8 E4M3 per channel | 8.17 | 0.0090 | 90.9 % | 89.1 % |
  | FP8 E4M3 per tensor | 8.05 | 0.0102 | 92.4 % | 89.4 % |
  | AWQ layout g64 (asym, no search) | 4.37 | 0.153 | 63.6 % | 68.2 % |
  | bitsandbytes NF4 | 4.59 | 0.183 | 54.5 % | 63.3 % |
  | RTN / GPTQ layout 4-bit g64 sym | 4.51 | 0.324 | 47.0 % | 57.6 % |
  | bitsandbytes FP4 | 4.59 | 0.457 | 33.3 % | 52.7 % |

  A 192-wide model loses a lot at 4 bits without calibration; 8-bit formats are near-lossless.
- Scripts (scratch `.work/convertB/`): `parity_all.sh` (convert4's list + `parity_convertB.py`; 26/26 pass), `qwen.sh` (table above; folders removed after measuring), `deit.sh`, `snaps.sh` (Convert → Hugging Face, GPTQ act-order and FP8 block plans in English and Arabic, a finished GPTQ run), `tr/add.py` (20 new strings in all 24 language files).
- `vision_fidelity` (op, CLI `modeldive vision-fidelity BASE QUANT IMAGES…`): mean KL of class distributions, top-1 agreement, top-5 overlap of two image classifiers.
- Checked by `research/test-models/parity_convertB.py` (references pip-installed without deps into `native/.work/convertB/py/site`: compressed-tensors 0.20.1, bitsandbytes 0.50.2, autoawq 0.2.9; GPTQModel needs a CUDA build, so GPTQ uses `fasterquant` written out in torch): GPTQ codes/scales/zeros/g_idx 100 % identical to fasterquant for 7 configurations (2/4/8 bits, sym/asym, act-order, per channel); AWQ scales vs AutoAWQ `_search_best_scale` ≤3.5e-7 and clipping 100 % identical to `_compute_best_clip` (AutoAWQ's CPU backup `v.cpu()` aliases the live weights, so the reference module clones its state dict); NF4/FP4/int8 bytes 100 % identical to bitsandbytes, transformers + bitsandbytes loads the folders and its logits match the engine's (≤2e-6; int8 vs dequantised weights, since bitsandbytes' int8 matmul also quantises activations, 3e-2); FP8 E4M3 bytes 100 % identical to compressed-tensors' `quantize` for tensor/channel/block, transformers loads the compressed-tensors folders (engine vs fp8·scale ≤1.7e-6; the compressed-tensors run itself quantises activations, 8e-2–1.3e-1) and the fine-grained `fp8` folder (≤2.2e-6); GPTQ/AWQ folders: engine logits vs torch with AutoGPTQ's dequantisation / AutoAWQ's `dequantize_gemm` weights ≤1.7e-6 (AWQ 6.5e-4: `dequantize_gemm` works in fp16).

## Convert round two, part B2 (2026-11-20): HQQ, SmoothQuant, Hadamard rotation, sequential and media calibration

Same writer / reader as part B (`engine::weights::hfquant`, `core::readers::hfquant`), new methods and options. CLI `modeldive hfquant IN OUT METHOD …`, op `hfquant` / `hfquant_plan`, catalog `view.convert.hf_options` (methods `hqq`, `smoothquant`, `w4a16`; booleans `rotate`, `sequential`, `double_quant`), Convert → Quantise → Format "Hugging Face" (method list, a rotation checkbox, a sequential checkbox for GPTQ / AWQ, a double-quant checkbox for NF4 / FP4).

- HQQ (`hqq`, 1/2/3/4/8 bits, group 64 by default, axis 1): mobiusml/hqq 0.2.8 `Quantizer.quantize` with `optimize_weights_proximal_legacy` (lp 0.7, β 10, 20 iterations, early stop on the global mean |W − Wr|, f32 as on CPU; `round_zero` only at 4 bits as `hqq_base_quant_config` sets; `scale = (1/denom)·(2^b−1)` because torch's `int / tensor` is a reciprocal times the int). Stored exactly as `HQQLinear.state_dict` (encoded for safetensors: `W_q` BitPack u8 / 3-bit int32, `scale` = 1/s and `zero` in the compute dtype, `shape` int64, scalars and strings as hqq encodes them); `quantization_config` = transformers' `HqqConfig.to_dict()` (`quant_method: hqq`, `quant_config.weight_quant_params`, `skip_modules`). Reader: `Scheme::Hqq` (axis 0 or 1, 1–8 bits, dequantised in the compute dtype with hqq's two roundings); quantised scale/zero, offloaded meta and `view_as_float` folders are left to the inner source.
- SmoothQuant W8A8 (`smoothquant`, `smoothing_strength` α = 0.5): activation absmax per input channel over the calibration text, llm-compressor's `_calculate_smoothing_scales` for q/k/v ← input_layernorm and gate/up ← post_attention_layernorm, weights × s and norms ÷ s in the model dtype, then int8 symmetric per channel as compressed-tensors (`absmax / 127.5`, codes in [−128, 127], quotient rounded to the model dtype); compressed-tensors `int-quantized` with dynamic per-token int8 input activations declared. The engine runs the int8 weights with float activations.
- compressed-tensors `pack-quantized` (`w4a16`, `bits=4|8`, group or per channel, symmetric): `weight_packed` int32 (offset 2^(b−1), dense little-endian stream), `weight_scale` [rows, groups], `weight_shape`; scale as above (`absmax / 7.5` for 4 bits).
- Hadamard rotation (`rotate=true`, `seed`): offline QuaRot / SpinQuant R1 for Llama-style RMSNorm decoders: every norm weight folded into the linears reading it (norms become 1), residual stream rotated by Q = random signs · (Sylvester Hadamard ⊗ seeded random orthogonal for the odd factor of the width), embeddings and q/k/v/gate/up/lm_head inputs × Q, o_proj/down_proj outputs (and biases) × Qᵀ, head untied (`tie_word_embeddings: false`). Then any method but SmoothQuant; GPTQ / AWQ statistics from the unrotated forward are mapped into the rotated basis (`H' = Qᵀ Γ⁻¹ H Γ⁻¹ Q`, `x' = (x/γ) Q`). Online rotations (R2 per head, R3 on q/k, R4 before down_proj) are not done; the result is a plain checkpoint every loader runs.
- GPTQ 3-bit: fields are one little-endian bit stream along the packed dimension (AutoGPTQ's 3-bit `pack`: 32 values in 3 words); one packer / decoder covers 2/3/4/8 bits.
- bitsandbytes double quantisation (`double_quant=true`): offset = mean(absmax), `quantize_blockwise(absmax − offset, 256)` with the dynamic map as bitsandbytes' CPU C kernel does it (division, binary search, nearer neighbour, ties left); `absmax` u8 + `nested_absmax` + `nested_quant_map` + `nested_*` JSON keys.
- Sequential calibration (`sequential=true`, GPTQ / AWQ on text models): one pass per decoder layer; after each layer the engine model's matrices are replaced by their dequantised values (`Model::replace_weights`, by tensor tag; AWQ's rescaled input / post-attention norms too), so layer l's statistics come from inputs through quantised layers < l, as GPTQModel / AutoAWQ do. Within one layer all matrices still share one forward (GPTQModel's `true_sequential` also orders q/k/v before o_proj). Not combinable with rotation.
- Media calibration: `images=DIR|files` (ViT-family classifiers through `vit::classify`) and `audio=DIR|files` (wav2vec 2.0 / HuBERT / WavLM through `speech::forward`, 16 kHz) feed the same `linear::Tap` statistics, so GPTQ / AWQ are real for those families. AWQ's scale search needs a norm before the group (Llama names); on ViT / wav2vec 2 it runs clipping only.
- `audio_fidelity` (op, CLI `modeldive audio-fidelity BASE QUANT CLIPS…`): per-frame KL of CTC distributions, frame argmax agreement, WER of the quantised transcript vs the base transcript.
- Checked by `research/test-models/parity_convertB2.py` (`.work/convertB2/parity_all.sh` = convertB's list + this): 41 checks: HQQ 1/2/3/4/8-bit — every stored key, dtype and shape equal to `HQQLinear(linear, BaseQuantizeConfig(nbits, 64, axis=1), bf16, cpu).state_dict()`, `W_q` bytes 100 % identical (8-bit 99.985 %: rounding of `W·s+z` at .5), scale/zero identical, hqq's `dequantize()` on our file equal to the reader's values (max abs 0), engine logits vs torch ≤1.8e-6; SmoothQuant — int8 codes 99.999 % identical to llm-compressor's smoothing (transcribed, torch hooks for the activation absmax) + compressed-tensors `calculate_qparams` / `quantize`, scales and smoothed norms identical, engine vs torch 2e-6, transformers (compressed-tensors) loads the folder; rotation — rotated folders (HQQ 8-bit, RTN 4-bit, GPTQ 4-bit) have unit norms, an untied head, run in the engine (vs torch on the same weights 1.9e-6); on the random fixture rotation lowers RTN-4 KL 0.202 → 0.129; GPTQ 3-bit — qweight / qzeros re-packed by AutoGPTQ's own 3-bit `pack` loop are byte-identical, engine vs torch ≤1.4e-6 (sym and asym + act-order); bitsandbytes double quant — 4-bit bytes exact, nested tables and JSON keys equal, absmax codes 99.6 % (bitsandbytes' CPU C kernel picks the farther code for about 1 value in 300; its rule is not identified), transformers + bitsandbytes loads both NF4 / FP4 folders (logits vs engine ≤1.6e-6); pack-quantized W4A16 g128 / per channel and W8A16 g64 — `weight_packed` and scales identical to compressed-tensors `quantize` + `pack_to_int32`, transformers loads them (vs engine ≤2.5e-6); sequential GPTQ — layer-1 codes vs torch fasterquant on a Hessian collected through our quantised layer 0: 99.95–100 %. Full list: 27 scripts, all pass (parity_runners14 once failed reading a `.pth` fixture another process was writing; alone it passes).
- Fidelity, Qwen2.5-1.5B-Instruct (same protocol as part B: calibration 16 × 512 tokens of the repo calibration text, `kld` on 8 × 512 tokens of FEATURES_SURVEY.md; base perplexity 20.17; part-B rows for comparison: RTN 4-bit g128 KL 0.181, GPTQ 4-bit g128 0.113, AWQ 0.099, NF4 0.089, int8 0.0013):

  | method | bits/weight | time | KL mean | top-1 | perplexity | part-B counterpart |
  |---|---|---|---|---|---|---|
  | HQQ 4-bit g64 | 4.50 | 284 s | 0.1017 | 83.7 % | 22.28 |  |
  | HQQ 3-bit g64 | 3.70 | 92 s | 0.5433 | 65.9 % | 33.06 |  |
  | SmoothQuant W8A8 (int8 weights, α 0.5) | 8.01 | 20 s | 0.0016 | 97.2 % | 20.23 | int8 0.0013 |
  | pack-quantized W4A16 g128 | 4.13 | 13 s | 0.1800 | 79.0 % | 23.31 | RTN g128 0.181 |
  | bitsandbytes NF4 + double quant | 4.13 | 12 s | 0.0893 | 84.8 % | 21.61 | NF4 0.089 (4.50 bpw) |
  | GPTQ 3-bit g128 sym | 3.16 | 489 s | 1.1031 | 55.4 % | 55.11 |  |
  | RTN 4-bit g128 + rotation | 4.17 | 43 s | 0.2672 | 75.4 % | 26.08 | RTN 0.181 |
  | HQQ 4-bit g64 + rotation | 4.50 | 97 s | 0.1456 | 82.0 % | 23.04 | HQQ 0.102 |
  | GPTQ 4-bit g128 + rotation | 4.17 | 474 s | 0.1258 | 82.6 % | 22.51 | GPTQ 0.113 |
  | bitsandbytes int8 + rotation (rotation exactness check) | 8.02 | 9 s | 0.0014 | 98.2 % | 20.24 | int8 0.0013 |
  | GPTQ 4-bit g128, sequential | 4.17 | 629 s | 0.1584 | 81.0 % | 23.17 | GPTQ single pass 0.113 |
  | AWQ 4-bit g128, sequential | 4.16 | 490 s | 0.0982 | 83.9 % | 22.06 | AWQ single pass 0.099 |

  Findings: HQQ 4-bit without calibration lands between RTN and GPTQ (0.102). SmoothQuant's int8 weights are as close as LLM.int8 (the smoothing matters for int8 *activations*, which the engine does not quantise). Double quantisation saves 0.37 bits/weight for free. The int8 + rotation row shows the rotation is function-preserving on the real model (KL 0.0014 vs 0.0013); but for weight-only grouped quantisation it hurts here (RTN 0.181 → 0.267, HQQ 0.102 → 0.146, GPTQ 0.113 → 0.126): groups of 128 already isolate outlier columns, and the rotation spreads the folded norm weights' large columns into every group. QuaRot's gains are for per-channel / activation quantisation, which this path does not do. Sequential calibration: AWQ 0.099 → 0.098; GPTQ got worse (0.113 → 0.158). Part B3 found the cause: these B2 runs calibrated on 2.6 k tokens, not 8 k (see part B3). 3-bit GPTQ g128 is far off on a 1.5 B model (KL 1.10).

- Fidelity, DeiT-tiny (part-B protocol; calibration on 64 other CIFAR-10 test pictures (indices 1000–1063), evaluation on the 66 part-B pictures) and wav2vec2-base-960h (calibration 11 speech clips, evaluation 10 LibriSpeech clips; KL per frame, frame agreement, WER of the transcript against the float model's):

  | DeiT-tiny | bits/weight | KL mean | top-1 agree | top-5 overlap |
  |---|---|---|---|---|
  | RTN 4-bit g64 (no calibration) | 4.51 | 0.324 | 47.0 % | 57.6 % |
  | GPTQ 4-bit g64, calibrated | 4.51 | 0.099 | 62.1 % | 74.2 % |
  | GPTQ 4-bit g64 act-order, calibrated | 4.51 | 0.093 | 65.2 % | 75.8 % |
  | AWQ 4-bit g64, calibrated (clip only) | 4.37 | 0.101 | 63.6 % | 73.0 % |
  | HQQ 4-bit g64 | 5.27 | 0.154 | 62.1 % | 70.0 % |
  | pack-quantized W4A16 g64 | 4.56 | 0.324 | 47.0 % | 57.6 % |
  | HQQ 3-bit g64 | 4.48 | 0.864 | 19.7 % | 28.2 % |
  | GPTQ 3-bit g64, calibrated | 3.49 | 0.756 | 15.2 % | 32.1 % |

  | wav2vec2-base-960h | bits/weight | KL per frame | frame agree | WER vs float transcript |
  |---|---|---|---|---|
  | RTN 8-bit g64 | 8.41 | 0.002 | 99.5 % | 0.4 % |
  | RTN 4-bit g64 (no calibration) | 4.35 | 0.241 | 93.1 % | 0.4 % |
  | GPTQ 4-bit g64, calibrated | 4.35 | 0.184 | 94.1 % | 1.2 % |
  | AWQ 4-bit g64, calibrated (clip only) | 4.32 | 0.168 | 94.5 % | 1.2 % |
  | HQQ 4-bit g64 | 5.02 | 0.178 | 94.2 % | 1.2 % |
  | pack-quantized W4A16 g64 | 4.50 | 0.241 | 93.1 % | 0.4 % |

  Calibration with pictures cuts DeiT's 4-bit KL from 0.32 to 0.09–0.10; on wav2vec 2 every 4-bit method keeps the transcripts within 1.2 % WER of the float model (calibrated GPTQ / AWQ lower the frame KL, the transcripts were already almost identical). HQQ's bits/weight include its f32 scale + zero per 64 weights (these two models are stored in f32).

- Scripts (scratch `.work/convertB2/`): `parity_all.sh`, `qwen.sh` (folders removed after measuring), `media.sh`, `snaps.sh` (Convert → Hugging Face with HQQ 3-bit, SmoothQuant and GPTQ + rotation plans in English and Arabic, a finished HQQ run), `tr/add.py` (11 new strings in all 24 language files).


## Convert round two, part B3 (2026-11-20): the sequential-GPTQ regression explained, true_sequential

- The part-B2 "sequential GPTQ 0.158" row was a protocol error, not an algorithm one: B2's `qwen.sh` calibrated on the 12.5 kB built-in `calibration.txt` (2622 tokens, 5 chunks; the `calibration` field of every B2 GPTQ / AWQ / SmoothQuant row says so) while part B used `.work/weights/qwen/calib.txt` (8192 tokens, 16 chunks). Single-pass GPTQ on the same 2.6 k tokens gives KL 0.1556, the same as the 0.158 sequential row. With fewer tokens than input columns (1536 for q/k/v/gate/up, 8960 for down_proj) the Hessian is rank deficient and GPTQ fits the calibration text. The B2 rows "GPTQ 3-bit", "GPTQ + rotation", "SmoothQuant" and "AWQ sequential" used 2.6 k tokens too. Those rows were not re-measured.
- Fix: the report now has `calibration_warning` (GPTQ, text calibration with fewer tokens than the widest quantised input). It also fires at 8192 tokens on Qwen2.5-1.5B (down_proj is 8960 wide; the 0.1 damping is what keeps that usable).
- `true_sequential=true` (implies `sequential`; GPTQ only; CLI, op `hfquant`, catalog `view.convert.hf_options`, Convert → Hugging Face checkbox under "Sequential calibration"): each layer is split into four passes, q/k/v, o_proj, gate/up and down_proj, and each group's Hessian is collected after the earlier groups of the same layer are swapped for their dequantised values (GPTQModel's `true_sequential`). That is one forward per group (112 on Qwen2.5-1.5B). AWQ refuses it, because AutoAWQ searches a layer's scales before quantising any matrix of that layer.
- Fidelity, Qwen2.5-1.5B-Instruct, part-B protocol with the 8192-token calibration (`.work/convertB3/qwen.sh`):

  | method | bits/weight | time | KL mean | top-1 | perplexity |
  |---|---|---|---|---|---|
  | GPTQ 4-bit g128 single pass, 2.6 k tokens (B2's text, the cause) | 4.17 | 468 s | 0.1556 | 80.5 % | 22.70 |
  | GPTQ 4-bit g128 single pass, 8 k tokens (part B) | 4.17 | | 0.113 | | |
  | GPTQ 4-bit g128 sequential, 8 k tokens | 4.17 | 1023 s | 0.1025 | 83.8 % | 21.61 |
  | GPTQ 4-bit g128 true_sequential, 8 k tokens | 4.17 | 2683 s | 0.1073 | 83.3 % | 21.70 |
  | AWQ 4-bit g128 sequential, 8 k tokens | 4.16 | 1095 s | 0.0959 | 84.9 % | 21.71 |

  Part-B2 rows that had used 2.6 k tokens, re-measured on 8 k tokens (single pass):

  | method | bits/weight | time | KL mean | top-1 | perplexity | B2 value (2.6 k tokens) |
  |---|---|---|---|---|---|---|
  | GPTQ 3-bit g128 sym | 3.16 | 507 s | 0.6516 | 65.1 % | 37.19 | 1.1031 |
  | GPTQ 4-bit g128 + rotation | 4.17 | 569 s | 0.0757 | 86.3 % | 21.16 | 0.1258 |
  | SmoothQuant W8A8 | 8.01 | 32 s | 0.0015 | 97.1 % | 20.22 | 0.0016 |

  This reverses a part-B2 finding. With enough calibration, rotation helps GPTQ (0.113 → 0.076, the best 4-bit row measured here). The B2 claim that rotation hurts still holds for RTN and HQQ, which use no calibration. One run each.
  With adequate calibration, sequential GPTQ improves on single pass (0.113 → 0.103) and AWQ sequential is the best 4-bit row so far (0.099 → 0.096). Ordering modules inside each layer (true_sequential) did not help here (0.107, one run, within noise of 0.103) and costs 2.6×.
- Checked by `research/test-models/parity_convertB3.py`: every one of the 14 fixture matrices against torch fasterquant on a Hessian taken with exactly the earlier matrices dequantised, plus the warning. Run in part C with the repo `.venv`: all checks pass (99.90–100 % of codes identical per matrix, worst of 14).
- The Convert plan now lists the `lm_head.weight` that rotation unties on a tied model (kept in the model dtype; reason "untied by the rotation", in all 24 languages). Snapshots in English and Arabic: `.work/convertB3/snaps/` (true_sequential options, rotated RTN plan).
- Not done in B3 (still open from the brief): AWQ whole-block loss; live block-by-block file map and streaming KL; EXL2, AQLM and QuIP# writers and readers; online rotations R2/R3/R4; sequential together with rotation; asymmetric pack-quantized; HQQ axis 0 and quantised scale/zero in the writer; fixed Hadamard tables for widths that are not powers of 2; AWQ scale search for ViT and wav2vec2; exllama/marlin repacking; the bitsandbytes double-quant code rule.

## Convert round two, part C (2026-11-24): EXL2, QuIP#, AQLM reader, AWQ block loss, transformers loading, Design export

The repo `.venv` (torch 2.14.1, transformers 5.19) was allowed this time; reference packages went into `.work/convertC/py/site` (exllamav2 0.3.2, aqlm 1.1.7), `py/site2` (gptqmodel 7.5.0 built without CUDA plus its small deps) and `py/src` (git clones of quip-sharp and AQLM, read and imported by path, never run from inside). Part-B3 parity (`parity_convertB3.py`, never run before) passes: true_sequential codes 99.90–100 % identical to fasterquant in module order, the calibration warning fires. The full routine list (`.work/convertC/parity_all.sh`, the B3 list + `parity_convertC.py`) passes; three runner scripts failed only while this agent's tree did not compile mid-edit and pass on a rerun.

- **EXL2** (`engine::weights::exl2`, method `exl2`, `bits=` is the target bits per weight, `measurement=` reuses a measurement.json): transcribed from exllamav2 0.3.2 `conversion/adaptivegptq.py`, `qparams.py`, `optimize.py` and the CUDA kernels it calls (`quantize_err`, `fused_quantize_adjust` + `vv_mul_sub`, `pack_rows_4`, `pack_columns`, `sim_anneal`). Act-order by the Hessian diagonal, damping 0.12 · mean diagonal, per group `AdaptiveQuantizer.find_params` (4-bit scale codes squared × a per-group max, the p-grid of 97 values from 0.70 to 1.2 minimising Σ|err|^3.5), half-precision dequantisation exactly as the kernel (f16(q − 2^(b−1)) · f16 scale). Stored as exllamav2 writes it: `q_invperm`, `q_scale_max` f16, `q_groups` (bits, first packed row), `q_scale` (4-bit codes − 1, 8 per word), `q_weight` (a little-endian bit stream down each column per group, the same layout `pack_columns` produces for 2/3/4/5/6/8 bits). Measurement: every distinct option of exllamav2's `qparams_attn` (19 rows) / `qparams_mlp` (17 rows) is quantised per matrix; the annealing (`optimize.py`'s three stages over the error norm, 80 samples each, cooling 0.995, then spending leftover budget) picks one row per attention / MLP module for the target. Deviations: the module accuracy is `1 − sqrt(Σ‖ΔW X‖² / Σ‖W X‖²)` over the module's linears (through the Hessian) instead of exllamav2's module forward; the annealing RNG is seeded SplitMix (exllamav2 uses `random_device`); the head stays in the model dtype (exllamav2 quantises it with `head_bits`). Reader: `core::readers::hfquant::decode_exl2` (exllamav2's `reconstruct` in half precision).
- **QuIP#** (`engine::weights::quip` + `core::quip`, method `quip#`, `tune_iters=` default 10 as quip-sharp, `sigma_reg=` 0.01): quip-sharp's `quantize_linear` for one matrix: W / RMS, `regularize_H`, random-sign Hadamard incoherence (`RHT_H`, `RHT_W` with `matmul_hadU`: Sylvester butterflies times the fixed order-K tables 12…172, copied into `core/src/hadamard_tables.rs`), `block_LDL(Hr, 8)`, Wscale = RMS(Wr)/1.03, `LDLQ_buffered` (128-column buffers) with the E8P12 codebook (`fast_quantize_part` on the 1366-entry part grid, ±1/4 shifts), the tune iterations, `maybe_pack_idxs`. Stored as quip-sharp's `QuantizedLinear` buffers per linear (`Qidxs` i64 `[out, in/32]`, `SU`, `SV` with Wscale and the RMS fused, `Wscale` = 1, `codebook_id` 7), not the fused q/k/v / up-gate modules of quip-sharp's `hfize_llama`. No fine-tuning stage. Shapes: inputs a multiple of 128, outputs of 16, both K·2^k for a table K (Qwen2.5-1.5B: 1536 = 12·128, 8960 = 140·64, 256). Reader: `core::quip::dequantize`, unpacking the CUDA-decompressed layout by inverting `maybe_pack_idxs`.
- **AQLM**: reader only (`Scheme::Aqlm`, `decode_aqlm` = `aqlm.utils._dequantize_weight`: codes mod 2^nbits, codebooks summed, times the per-row scale, in the codebooks' dtype). **No AQLM writer**: its beam search + Adam codebook training (days on a GPU for 7B) was not transcribed.
- **AWQ whole-block loss** (`block_loss=true`, the default now): the q/k/v group is scored on the attention block output (RoPE, GQA, causal per calibration chunk, biases, o_proj in full precision) and gate/up on the MLP output (SwiGLU + down_proj), as AutoAWQ's `module2inspect`; o_proj / down_proj groups keep their own output. Only for plain-RoPE Llama/Qwen2/Mistral-style configs (no rope_scaling, no partial rotary, no o_proj bias); other families fall back to the group's outputs.
- **Rotation**: widths K·2^k with a fixed table (12, 20, 28, 36, 52, 60, 108, 116, 124, 140, 156, 172) now use a true Hadamard matrix with random signs (QuaRot's construction) instead of Sylvester ⊗ a random orthogonal factor; other widths keep the old construction.
- **transformers loading on CPU**: our GPTQ (4-bit g64, act-order, 8-bit) and AWQ folders load in transformers 5.19 + gptqmodel 7.5.0 (TorchAtenLinear / TorchLinear / TorchAtenAwqLinear; torch.compile disabled because the inductor's C++ build fails here) and match the engine's logits (max rel 1.2–1.8e-2 in f16, 2.2e-3 for 8-bit). HQQ: transformers 5.19 cannot load any pre-quantised HQQ checkpoint (`HqqHfQuantizer.create_quantized_param` is commented out upstream; keys load as unexpected, weights stay random), so the end-to-end check builds the model with hqq's own `HQQLinear.load_state_dict` on our tensors: 2/3/4-bit whole models match the engine to 1.3e-6. AQLM folders do not load in transformers 5.19 + aqlm 1.1.7 (`QuantizedLinear has no attribute weight`, an upstream incompatibility); our reader is checked against `_dequantize_weight` instead (1x16 and 2x8, 7.5e-4 rel, f16 sums).
- **Build → Design PyTorch export** fixed: the decoder-layer block's export line passed `kvh=` (the library's `DecoderLayer` takes `kv_heads`), so every non-Llama transformer template (GPT-2, nanoGPT, BERT-style…) failed at import; blocks whose class is not in the library (`CrossDecoderLayer`, `MambaBlock`) now export as `Todo` stubs instead of a NameError; an LM run without a tokenizer now writes a byte-level `tokenizer.json` so `run/` opens back in the app. `modeldive design-export TEMPLATE DIR [recipe overrides]` writes a template's project (for checks). Checked by `parity_convertC.py --only design`: model.py / train.py / data.py compile, `Model` builds on the meta device with exactly the design's parameter count (table below), train.py runs 3 CPU steps and saves weights, Llama-style runs open in the engine.
- Exposed: Convert → Hugging Face method list (EXL2 with a target-bpw dropdown, QuIP#), `view.convert.hf_options` (`method` exl2 / quip#, `bpw`), CLI `hfquant … exl2 bits=4.0 [measurement=]`, `quip# [tune_iters=]`, test hooks `exl2-raw`, `quip-raw`, `design-export`. New strings in all 24 languages.
- Design parameter counts (torch `Model` on the meta device vs the design's estimate; all equal): GPT-2 124,439,808 · nanoGPT 10,770,816 · tiny Llama 395,904 · Llama-3.2-1B 1,235,814,400 · Llama-2-7B 6,738,415,616 · MNIST CNN 421,642 · ResNet-18 11,689,512 · ViT-B/16 86,567,656. Before the fixes GPT-2 and nanoGPT did not import, and once they did, counted the tied head twice (163.0 M / 10.80 M) and nanoGPT's training crashed on byte ids beyond its 65-token vocabulary; the MNIST CNN's train.py fed flat table rows to a Conv2d.
- Fidelity, Qwen2.5-1.5B-Instruct, part-B protocol (8192 calibration tokens from `.work/weights/qwen/calib.txt`; KL / top-1 / perplexity vs bf16 by the engine on FEATURES_SURVEY.md, ctx 512 × 8; `.work/convertC/qwen.sh`, `qwen2.sh`; one run each):

  | method | bits/weight | time | KL mean | top-1 | perplexity |
  |---|---|---|---|---|---|
  | GPTQ 4-bit g128, single pass (part B3, for reference) | 4.17 | 468 s | 0.113 | | |
  | AWQ 4-bit g128, single pass, group loss (part B) | 4.16 | | 0.099 | | |
  | EXL2 4.0 bpw target (measured + annealed) | 4.00 | 4905 s (measurement 3740 s) | 0.1317 | 84.0 % | 22.31 |
  | EXL2 3.0 bpw target | 3.00 | 4122 s | 0.3727 | 72.4 % | 28.02 |
  | QuIP# E8P12 2-bit, tune_iters 10, no fine-tuning | 2.01 | 2834 s | 0.6742 | 63.3 % | 36.05 |
  | AWQ 4-bit g128, single pass, whole-block loss (new default) | 4.16 | 792 s | 0.0941 | 84.2 % | 21.80 |

  Base perplexity 20.17. EXL2 at 4.0 bpw is worse than GPTQ g128 at 4.17 bpw (0.132 vs 0.113): the Hessian-proxy measurement is the likely cause, not checked. AWQ's whole-block loss improves the single-pass group loss (0.099 → 0.094), the best 4-bit row without rotation. QuIP# without its fine-tuning stage at 2 bits is far from lossless (quip-sharp reports its 2-bit numbers after fine-tuning).
- Not done in part C: an AQLM writer (beam search + Adam codebooks); EXL2's module-forward measurement (a Hessian proxy here), the quantised head (head_bits), exllamav2 itself loading our folder (CUDA only, not on this Mac); QuIP#'s fine-tuning stage, its fused q/k/v and up/gate layout for quip-sharp's Llama class, and quip-sharp's CUDA kernels running our folder; transformers loading pre-quantised HQQ (impossible upstream in 5.19) and AQLM (upstream error); part-B3 smaller gaps except the fixed Hadamard tables: online rotations R2/R3/R4, sequential with rotation, asymmetric pack-quantized, HQQ axis 0, AWQ scale search for ViT / wav2vec2, the bitsandbytes double-quant mean rule, the GGUF types NVFP4 / Q1_0 / Q2_0.

## Interpretability survey features (2026-11-18)
- `engine/src/interp.rs`: `token_report` (per position top-k, entropy, surprisal, rank) and `fork`; `TunedLens` (translator `h + W h + b` per state, saved as safetensors with tuned-lens's `layer_translators.N.weight|bias` names; `train_tuned_lens` = closed-form ridge regression of the final residual on each state, one Cholesky solve per layer via `analysis::linalg::{sgemm, solve_spd}`) and `lens_kl`; `full_trace` + `head_outputs` (per-head writes from `Trace::mixed` through the output projection, bias separate) → `decompose` (embed + every head + attention bias + MLP (layer delta − attention out) + norm/head bias, final norm scale frozen, `FrozenRead`; sums to the logit exactly for standard pre-norm models, `approximate` flag for post-norms / output gates / soft caps) and `component_lens`; `contrastive` (occlusion by zeroing an embedding row through `Controls::inputs`; gradient × input and integrated gradients as central finite differences along each token's own embedding row — exact directional derivatives summed over dims, step relative to α; cost 2 + n + 2n + 2n·steps forwards); `contribution_graph` (top-N parts, token→head edges = attention weight × direct effect; optional `inspect::patching_map`); corpus scans (`windows`, `scan`, `Probe::{Resid, Mlp, Head, Direction}`, `TopExamples` with histogram); `collect_states`, `linear_cka`, `cka_matrix`, `drift`; `class_stats` (encoders); `corpus` (txt/md paragraphs or any dataset file's text/label columns).
- `engine/src/sae.rs`: `Sae::open` (SAELens folder `cfg.json` + `sae_weights.safetensors`, Gemma Scope `params.npz`, bare W_enc/W_dec, torch `encoder.weight` layouts; architectures standard / topk / jumprelu; `apply_b_dec_to_input`; hooks `blocks.L.hook_resid_pre|post|mlp_out|attn_out`), `encode`/`decode`/`quality`, `save` in SAELens layout; `collect` (hook activations, first token of each 128-window skipped as an attention sink); `train` (TopK or ReLU + norm-weighted L1, Adam, decoder rows renormalised for TopK, dead-feature resampling towards worst-reconstructed inputs, curves every 10 steps).
- Views (Look inside): `views/interp_tokens.rs` "Inspect tokens" (surprisal-shaded chips, distribution panel, fork tree, side-by-side compare), `views/interp_circuits.rs` "Circuits" (Graph + patching, Why A not B, Component lens, Tuned lens with train/load), `views/interp_features.rs` "Features" (Corpus scan — streaming, cancellable, JSON under `<settings>/interp/scans/`; Sparse autoencoder — active features per token, dashboard: promoted/suppressed tokens via W_dec·W_U, max-activating examples, steering through `Controls::steering`; Train an SAE — curves, saved to `<settings>/interp/sae/`; Metrics — CKA heatmap, drift vs another checkpoint, encoder class separation). Encoders get Features (scan of residual units + metrics); VLM image prompts and seq2seq are not wired into the new views.
- CLI `modeldive interp PATH tokens|fork|lens-train|lens|lens-logits|components|dla|graph|attrib|scan|sae|sae-train|states|cka|classes`; parity `research/test-models/parity_interp.py [--real]`.

## Training engine (2026-11-19, train1)

`engine::train` is a CPU training engine with reverse-mode autograd; nothing outside our code.

- `train::tape` — a tape of f32 tensors (`Tape<'a>`, values shared as `Arc<Vec<f32>>`, row-major, PyTorch layouts). Ops: add/sub/mul with suffix broadcasting, scale, activations (ReLU, GELU exact/tanh, SiLU, tanh, sigmoid), `linear` (`[out,in]` weights), batched `matmul`, `frozen` (an engine `Linear` used as a constant, any storage incl. quantised — dx by row blocks), softmax / log-softmax / cross-entropy (ignore index < 0) / MSE, layer norm and RMSNorm (Gemma offset), embedding, conv2d/conv1d (stride, padding, dilation, groups → depthwise; im2col + sgemm, samples over threads), max/avg pooling, global average (mean over an axis), reshape / permute / transpose / concat / slice / gather, dropout (seeded masks), fused scaled-dot-product attention (causal or full, GQA, saved probabilities), RoPE (half / interleaved, partial, scaling; backward = transpose rotation), sum / mean. `backward(loss)` or `backward_with(out, seed)` walks the tape once; gradients only for nodes that need them. All products go through `analysis::linalg::sgemm` (Accelerate on macOS).
- `train::params` — named parameters (`Arc` values shared with tapes without copying, f32 master weights), gradient accumulation with a scale, global-norm clipping (`clip_grad_norm_` formula), save/load through the safetensors writer and any reader (`core::readers::open`). `Rng` is SplitMix64 + Fisher–Yates, reproduced by the PyTorch scripts so data order and inits match.
- `train::optim` — SGD (momentum, dampening, Nesterov, L2), Adam (L2), AdamW (decoupled), Lion; the same arithmetic order as `torch.optim`; schedules constant / linear / cosine with linear warm-up (transformers' `get_*_schedule_with_warmup`); optimiser state as `optim.m.<name>` / `optim.v.<name>` tensors.
- `train::nets` — `Stack` (layer list from JSON: linear, conv1d/2d, activations, pools, flatten, dropout, layernorm, embedding, RNN/LSTM/GRU unrolled for BPTT, last step; parameter names `{i}.weight`, `{i}.weight_ih_l0`… as `nn.Sequential`/`nn.LSTM`) and `Decoder` (Llama/Qwen2/Mistral layout and names from a HF config: RMSNorm, RoPE, GQA, SwiGLU, optional q/k/v bias, tied head) — a trained decoder writes `config.json` beside its checkpoint and opens in the rest of the app.
- `train::run` — `Recipe` (JSON), `Data`/`Examples` in memory, `Trainer::run` (epochs × micro-batches, accumulation, schedule, clipping, per-layer gradient norm and ‖Δw‖/‖w‖, activation statistics from the network's taps, evaluation with loss/accuracy/confusion matrix, greedy generations on fixed prompts, checkpoints every N steps and on stop, `Control` pause/stop flags), `Trainer::resume` (weights + optimiser state + step + data position → continues bit-identically), `estimate` (one probed step: weights, gradients, optimiser state, activation bytes, time).
- `train::engine_grad` — exact gradients through a loaded `model::Model` (attention + dense FFN families) with its weights borrowed as `frozen`: `contrast_grad` gives d(logit A − logit B)/d(input rows). `interp::contrastive` uses it for gradient × input and integrated gradients (one forward+backward per IG step instead of 2·n per step); finite differences stay as the fallback for layer kinds not covered (Mamba/RWKV/MoE/MLA…) and with `MODELDIVE_INTERP_FD=1`; `Attribution::exact` says which was used.
- Studio: `train_job` (dataset file → tensors: PNG pictures + label → images normalised per channel; numeric columns + label → classification or regression; a text column / .txt/.md → token windows through the model's tokenizer or bytes; seeded train/validation split; presets mlp/cnn/lstm/gru/decoder sized to the data; `run_plan` streams `Msg`s; memory guard = 60 % of installed RAM; records kind "train" with downsampled curves in the results store), view `views/train.rs` (tabs Recipe / Training / Runs; actions `tab recipe estimate start pause resume stop compare read` → `view.train.*` capabilities). Env for snapshots: `MODELDIVE_TRAIN_DATA`, `MODELDIVE_TRAIN_PRESET`, `MODELDIVE_TRAIN_RECIPE` (JSON), `MODELDIVE_TRAIN_TAB`, `MODELDIVE_TRAIN_PAUSE_AT=N` (pauses at step N and lets the snapshot through), `MODELDIVE_TRAIN_NOTBUSY=1` (bench while training), `MODELDIVE_TRAIN_ESTIMATE=1` (autostart = estimate), `MODELDIVE_TRAIN_COMPARE=a,b`.
- CLI `modeldive train SOURCE DATASET ['{recipe}'] [out=DIR] [log=FILE] [dump] [estimate] [rows=N] [seq=N] [val=F] [prompts=a|b] [resume=CKPT]`; `dump` writes `init.safetensors` + `data.safetensors` so PyTorch trains on identical numbers.
- Tests: `engine/src/train/gradcheck.rs` (every op vs central differences), `engine/tests/train1.rs` (fixtures from `research/test-models/make_train1.py`: gradients of 10 tiny models vs PyTorch, 7 optimiser runs vs torch.optim, checkpoint/resume), `research/test-models/parity_train1.py [--quick]` (MNIST MLP, CIFAR-10 CNN, decoder on text, Qwen2 full fine-tune vs PyTorch from the same init/order), `train1_ref.py` (shared PyTorch reference loop).
- Not yet: Metal path, LoRA adapters, mixed precision compute (master weights are f32 so it can be added), BatchNorm, text classification with an embedding stack (text → language modelling only), JPEG pictures in training data, augmentation parity with PyTorch (ours is seeded crop+flip).

## Fine-tuning large models (2026-11-19, train2)

- `train::llm` — a loaded `model::Model` on the tape in pieces: `prelude` (embedding scale, learned positions, embedding norm), `block(layer, h, hook)`, `tail` (final norm, head, scale, soft cap), `forward_all`. Every projection goes through a hook `(tape, layer, Role, x, &Linear) → Id` (`Role` = q/k/v/o/gate/up/down with Hugging Face module names). `engine_grad::forward_last` is built from the same pieces.
- `train::lora` — `LoraConfig` (r, alpha, dropout, PEFT `target_modules` rules: whole name, trailing parts, `*` globs, `all-linear`; `layers_to_transform`; rsLoRA α/√r), `Adapter` (lora_A `[r,in]` = U(±1/√in) as PEFT's kaiming-uniform a=√5, lora_B `[out,r]` = 0, named `base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight`); `project` = `frozen(x, W) + s·B·A·dropout(x)` so gradients reach only A and B while the base stays mapped bf16/f16 or quantised (QLoRA = the same path on a GGUF; `frozen` dequantises row blocks forward and backward). `save_peft` / `load_peft` (`adapter_config.json` + `adapter_model.safetensors`; Llama-architecture GGUFs keep q/k rows in llama.cpp order, so B rows are permuted on save/load), `norms` (‖s·BA‖_F through r×r Gram matrices). `install` puts the adapter into the model for inference without a reload: `linear::set_adapters` keeps a process-wide map `Linear::key` (address of the weights) → `LoraDelta`, and `Linear::forward` adds `s·B(Ax)`; the tape uses `forward_base`.
- `train::finetune` — data: `Chat` renders rows with the model's chat template and builds labels as TRL 1.18 does (prompt-completion: loss from the common prefix of tokenised prompt and prompt + completion; plain rows get EOS; messages/conversations (ShareGPT `from`/`value` too) with loss on each assistant turn, or on everything with `mask: all`; Alpaca instruction/input/output as a user + assistant turn; `text`; preference rows prompt/chosen/rejected, text or messages, implicit prompts split off as TRL does); JSON array, JSONL or a datasets-server `rows` response; wrapped packing. `pass` runs one sequence keeping its tape, or with activation checkpointing only each block's input (optionally rounded to bf16) and recomputes blocks one at a time in `backward(coef)` — dropout masks are seeded per layer so the gradients are identical. `logp_only` = streaming forward (eval, DPO reference = the base with adapters off). `pref_loss`: DPO (sigmoid), SimPO (cpo_alpha 0), ORPO (log-odds + NLL on chosen), each giving ∂L/∂Σlog p per sequence that seeds the backward pass. `Tuner` (AdamW etc. over adapter parameters only, accumulation normalised by all scored tokens of the step like transformers, clipping, schedule, eval loss / rewards, greedy answers to fixed prompts with the adapter installed vs base, checkpoints with optimiser state and `resume`), `estimate` (base bytes as stored, adapter + gradient + optimiser bytes, activations checkpointed vs all kept from one probed sequence, seconds per step).
- `train::tape::batch_norm` + `nets::Layer::BatchNorm` (`batchnorm1d/2d`): batch statistics in training (biased variance, unbiased running update with momentum), running statistics in eval; running mean/var are non-trainable parameters updated through `Stack::commit` after training forwards.
- Studio `finetune_job` (Plan, `Base::open`, estimate, `run_plan` with the 60 % memory guard, results record, `hot_swap`, `export` = Convert's LoRA merge + config/tokenizer copy + optional GGUF via `ops::run("quantize")`); Train view's fourth tab `views/train_ft.rs` "Fine-tune": method (LoRA, QLoRA, DPO, SimPO, ORPO, Full → Recipe tab), target-module checkboxes, rank/alpha/dropout/rsLoRA/lr/steps/accumulation/sequence length/β/checkpointing, eval prompts; estimate panel (memory by part as a bar, time); live loss + validation, adapter norm per module kind or DPO rewards (chosen / rejected / margin), base vs tuned answers table; Open in Chat with the adapter (hot-swapped into the Chat engine; Chat's header says so), Compare base and tuned (Chat engine, adapter off/on), Export merged / GGUF Q8_0. Actions `view.train.finetune ft_estimate ft_start ft_pause ft_stop ft_chat ft_compare ft_export`. Env for snapshots: `MODELDIVE_TRAIN_TAB=3`, `MODELDIVE_FT_DATA`, `MODELDIVE_FT_RECIPE`, `MODELDIVE_FT_PROMPTS`, `MODELDIVE_FT_ADAPTER` (also hot-swaps into Chat on arrival), `MODELDIVE_FT_COMPARE=1`, with `MODELDIVE_AUTOSTART`, `MODELDIVE_TRAIN_ESTIMATE`, `MODELDIVE_TRAIN_PAUSE_AT`.
- CLI `modeldive finetune MODEL DATA '{recipe}' [out= log= estimate tokens prompts=a|b resume=DIR]` (also reached from `modeldive train` when the recipe has a `method`), `modeldive finetune MODEL logits ADAPTER|none ids=..`, `… generate ADAPTER|none PROMPT`.
- Tests: `engine/tests/train2.rs` (fixtures from `research/test-models/make_train2.py`, 229 KB), `research/test-models/parity_train2.py` (TRL masks, PEFT load, merge, resume, DPO run).
- Not yet: DoRA, document-aware attention masks for packing (packing is "wrapped"), Metal, multi-turn assistant masks equal to TRL only where TRL can do them (templates with `{% generation %}`), merging a QLoRA adapter needs the HF base.

## Model editing: the Edit view (2026-11-19, edit)

Everything changes a **copy**; the original folder is refused as an output. `engine::edit`:

- `plan` — a model copy as a plan: every output tensor names its source (source 0 = the model, more sources = donors) or computed values, plus queued `Op`s (keep / zero rows or columns, `DirOut` = `w ← w + (s−1)(r·w)r` on every column of a residual-writing matrix or bias with optional norm keeping, `DirRows` the same on embedding rows, `Add`, `Rank1`). `remove_layers` drops and renumbers layers and the per-layer config lists (`layer_types`, `max_window_layers`). `write` streams one tensor at a time into `model.safetensors` (unchanged tensors in 4M-element chunks), copies the sidecars, writes `config.json`, `modeldive_edit.json` (recipe, steps, reports, licence) and `modeldive_freeze.json` for a freeze. Safetensors in (GGUF: cast first); output dtype like the source or forced (`dtype`).
- `score` — layer similarity (`angular[n−1][l]` = mean arccos-cosine/π between the input of layer l and the output of layer l+n−1 at the last token, Gromov et al.; ShortGPT block influence 1−cos), `suggest_block`; head / neuron importance by magnitude (‖W_o,h‖·‖W_q,h‖, ‖down col‖·‖up row‖), activation (mean ‖W_o,h m_h‖ through per-head Gram matrices; mean |a_j|·‖down col j‖ with `mlp_inner` rebuilt from a states+parts trace) or gradient (Taylor |a·∂L/∂a| from the training tape with hooks on o_proj / down_proj inputs).
- `direction` — difference of means per state, d′ separation on held-out halves, `DirEdit::Scale` (rescale the component in o_proj / down_proj (+bias) of chosen layers and in the embeddings; a tied model gets its own `lm_head` first) and `DirEdit::Add` (a bias = steering after a layer). `Controls::projections` (`model::Projection`) is the runtime twin: the same rescale on each attention / MLP output and on embeddings, exactly equal to the weight edit without norm keeping. `Search` scores (state, scale|add, value) by marker-word behaviour on held-out prompts (rate where Σp(A words) > Σp(B words), mean log-odds), KL to the original and perplexity on unrelated text, with a KL cap; both goals (towards A / towards B).
- `steer` — the Steering view's vector (or contrastive lists, an SAE decoder row, a llama.cpp control vector) baked as `mlp.down_proj.bias` of the layer (exact in the engine; refused where a post-MLP norm or layer scalar would change it), optionally rewriting Qwen2/Llama/Mistral as Llama with `attention_bias` + `mlp_bias` (zero biases elsewhere) so transformers loads the bias too; rank-one bake through the mean MLP key (approximate); `write_control_vector` = llama.cpp `direction.N` GGUF (read back raw with `modeldive_core::open`).
- `rome` — ROME: key k* = mean MLP inner activation at the subject's last token over fixed prefixes, C = KᵀK/N + ridge·mean(diag)·I from ordinary-text keys as a matrix-free operator, conjugate gradients in f64, ΔW = δ (C⁻¹k*)ᵀ/(k*ᵀC⁻¹k*) with δ (= v* − W k*) found by Adam on a value added at the subject position of the MLP output (tape hook on `Role::Down`), loss = target NLL over prefixes + KL on "{subject} is a" + ROME's ‖δ‖/‖v₀‖² decay, norm clamp. MEMIT: δ_i at the last layer of a range, then per layer ΔW = R (λC + KKᵀ)⁻¹K with residuals spread over the remaining layers, each update installed before the next layer's keys. Causal tracing corrupts the subject's embeddings (`Controls::inputs`, 3σ noise) and restores one residual state at a time (`Controls::patches`, the Patching mechanism); the suggested layer is the strongest restoration at the subject's last token in the first two thirds. Efficacy / paraphrase / neighbourhood as CounterFact defines them (new vs old answer log-probabilities).
- `mod` — recipe → `resolve` (everything model-dependent, once, on the loaded model; reports per edit) → `preview` (runtime: layer removal = silenced attention + MLP, heads = silenced heads, directions = projections / steering, low-rank updates = hot-swapped adapters through `linear::set_adapters`, restored afterwards; exact for all but neuron pruning and norm keeping) → `apply` (structural head pruning keeps whole GQA groups balanced and writes `head_dim`; neuron pruning writes `intermediate_size`; layer replacement takes a donor's tensors after shape checks; removal last so indices always mean the original layers) → `run` (load the copy, perplexity / KL / generations, facts and behaviour re-measured on the copy, runtime steering vs baked copy). `ops::run` is the JSON entry point for CLI, catalog and view; `trainable_layers` reads a freeze file.
- Studio `views/edit.rs` (Build): kind picker (remove layers, prune heads, prune neurons, replace layer, steering vector, direction, fact, freeze), recipe list, Preview / Apply to a copy / Export via Convert (opens Convert with the copy), before/after generations, perplexity and KL, per-edit report (angular-distance bars with the suggested block, head-importance heatmap, direction search table, ROME scores + causal-trace bars). Actions `view.edit.recipe add clear preview apply export read`. Env: `MODELDIVE_EDIT_RECIPE=file.json`, `MODELDIVE_EDIT_RUN=preview|apply` (with `MODELDIVE_AUTOSTART`), `MODELDIVE_EDIT_KIND=n`, `MODELDIVE_EDIT_CALIBRATION=text file`.
- CLI `modeldive edit MODEL apply|preview|layers|importance|direction|trace|control_vector|licence …` (`edit_cmd.rs`).
- Tests: `engine/tests/edit.rs` with fixtures from `research/test-models/make_edit.py` (tiny Qwen2, 364 KB): eleven recipes, copy logits vs transformers on the torch-edited model and runtime preview vs the same; ROME / MEMIT closed forms vs `torch.linalg.solve`; control-vector round trip; refusal to overwrite; a tiny ROME run. `research/test-models/parity_edit.py`: every tensor of every copy vs torch (≤1e-5), configs, transformers loading the copies (the Llama-compatible bias bake included), gguf-py reading the control vector.

## Pipelines and the Build → Canvas (2026-11-19, D12)

`studio/src/pipeline/` holds the graph; `views/canvas.rs` is the editor. Everything is built on the
capability catalog, so every capability (every view action, the app-level calls, the runners) is a
block with no per-feature code.

- **Graph** (`pipeline/mod.rs`): `Pipeline { name, description, nodes, edges, groups }`; a `Node`
  is a `BlockKind` (`Cap(name)` or a control block: Parameter, Constant, For each, If, Compare,
  Note) with a position and a `params` object. Ports come from the capability's schema
  (`Node::ports`): one input per parameter, typed by `param_ty` (paths named model / input / base /
  quant / other / output → `Model`, dataset paths → `Dataset`, strings → `Text`, ints/numbers →
  `Number`…), plus `after` (Any; ordering for actions that build on a view's state) and, for
  capabilities that need a model, `model` (or `open_model` when the capability has its own
  `model` parameter): wiring a model there opens it before the call. Outputs: `result` (the call's
  JSON, type Results), pass-through ports for what a block writes or opens (`output`, `model`,
  `dataset`, `file`) and `image` when the call returns a PNG. `compatible()` is the type table
  (Path↔Model/Dataset/Text, Number↔Text/Bool, Results→anything when the wire `pick`s a field such
  as `data.fidelity.kl_mean`). `check_wire` refuses wrong types and loops; `validate` reports
  unknown blocks, bad wires, two wires into one input, cycles, and required inputs with no value.
  `.mdpipe` is `to_json`/`from_json` (`format: modeldive-pipeline`, `version: 1`; newer versions
  are refused with a message).
- **Execution** (`pipeline/exec.rs`): `run(p, caps, caller, opts, state)` walks the topological
  order (ready blocks taken left to right, top to bottom) one call at a time through a `Caller`
  (except: up to 8 ready read-only capability blocks that need no model and are not long run at
  once, each through `Caller::fork` — `HandleCaller` forks by cloning its handle; model jobs and
  view actions stay one at a time; test `independent_non_model_blocks_run_together_model_jobs_do_not`)
  — in the app `HandleCaller`, i.e. the same `owner::Handle` path the API uses, so the owner
  thread's "one model job at a time" and memory guards hold and independent branches queue. The
  shared `RunState` carries per-block `Status` (idle, queued, running with progress, done, cached,
  failed with the error, skipped with why, cancelled), outputs, PNGs, seconds, input hash and the
  call log. Caching: a block's hash is its capability, resolved arguments, model and the hashes
  of its inputs; long and read-only capabilities are cached in `Ctx::pipeline_cache` (quick
  state-setting actions always run). Targets: all, `Only(id)` (inputs from the last run's
  outputs), `UpTo(id)` (the block and its ancestors). For each runs every block downstream of it
  once per item (outputs become arrays); If marks the other branch's blocks skipped. A failure
  skips what depends on it and the other branches go on; cancel stops at the next block (and the
  task in flight through the handle). When nothing is open, a block that needs a model opens the
  model its own arguments name (quantise's `input`). `exec::record` stores each run in the results
  store as kind `pipeline` with the graph, per-block status and the call log, so
  `pipeline.run {record}` replays it.
- **Scripts** (`pipeline/script.rs`): `export` writes `modeldive call NAME --json '…'` lines —
  from a run's call log (exact; loops unrolled, branches as taken, model switches as `model.open`
  lines) or from a dry run; `run` replays such lines in one session (`modeldive pipeline script
  FILE.sh`). The test `exported_script_replays_the_run` checks the replay makes the same calls with
  the same arguments and gets the same results for every template.
- **Previews**: `exec::preview_for(cap, state)` puts a capability's key numbers first
  (`key_metrics`: KL / top-1 / perplexity ratio for fidelity, bits per weight for quantise,
  accuracy / losses for Train, scores for Benchmark…), found anywhere in the result; used by
  blocks, the inspector and the run record.
- **Templates** (`pipeline/templates.rs`): quantise → fidelity → benchmark, LoRA fine-tune →
  compare → export GGUF, direction → edit → compare, dataset → classifier → confusion matrix; each
  starts from Parameter blocks (`--set model=… --set output=…`). Files keep English; the canvas
  shows the name/description (`templates::localised`), block titles and notes through
  `lang::tr_dyn` (translations in all 24 TSVs). The quantise template's KL check picks
  `data.last.result.kld_mean` (the old `data.fidelity.kld_mean` path did not exist). `pipeline/recipes.rs` turns the
  Convert, Train (incl. Fine-tune) and Edit recipes and the Benchmark suite into pipelines: the
  "Open in canvas" header action of those views (`view.<view>.open_in_canvas`) puts it on the
  canvas through `Ctx::to_canvas`.
- **Capabilities**: `pipeline.list`, `pipeline.validate`, `pipeline.run` (a task: a plain job
  whose worker calls back through the handle; progress names the block; partial events carry the
  statuses), `pipeline.export_script`, `pipeline.run_script`; the canvas's own actions
  (`view.canvas.build` with ops add / connect / disconnect / remove / set / move / group / layout /
  clear / name, `template`, `load`, `save`, `set`, `run`, `cancel`, `select`, `align`, `undo`,
  `redo`, `export_script`, `open_view`, `read`) are how the assistant and API clients build and run
  a graph. `check_paths` now accepts an `output` that does not exist yet (its folder must).
- **CLI**: `modeldive pipeline run FILE.mdpipe|--template ID [--set k=v]… [--target only|upto
  --node N] [--script out.sh] [--no-store]` (statuses on stderr, JSON with blocks and calls on
  stdout), `pipeline validate|export|script FILE.sh|templates`.
- **Canvas view** (Build → Canvas): toolbar (new, templates, open, save, export script, run all /
  to here / block, cancel, undo/redo, status line), a searchable palette grouped Data … Control,
  the graph (pan: wheel or ⌥-drag; zoom: pinch, ⌘-wheel, ⌘= ⌘- ⌘0; grid snapping; drag blocks;
  ⇧-click and rubber-band selection; wires dragged from an output to an input, picked up again
  from the input end, coloured by type and green/red while hovering a target; ⌘C/⌘X/⌘V/⌘D,
  ⌘Z/⇧⌘Z, ⌘A, ⌘G groups, Delete, arrows nudge, Tab cycles, ⌘↩ / ⇧⌘↩ run; double-click shows a
  block's hidden ports), a minimap (click to move), and an inspector with the selected block's
  status, error, preview numbers, "Run to here", "Open in view" and its form generated from the
  schema (drop-downs for enums, checkboxes for booleans, text areas for lists and JSON), or
  align/distribute/group for a multi-selection, or the pipeline's name, help and issues. Blocks show
  their status dot, a progress bar while running, unwired values next to inputs, and a preview
  (numbers, a bar strip for For each results, a PNG thumbnail, text, the error in red). The graph is
  always left to right (chart rule); palette and inspector swap sides in RTL. Drawing: the whole
  graph layer is grabbed and reused while nothing changes (key: edit version, camera, selection,
  theme, size); a run's status changes are compared per block (`block_sig`: status, outputs,
  hash, picture size) and only the changed blocks are redrawn into the grabbed picture (the scene
  is redrawn clipped to each block's box, grown by a preview's height, then copied back with
  `Canvas::grab_into`); a block turning skipped (which dims its wires) redraws everything; the
  minimap is drawn over the picture every frame; `view.canvas.read` reports `patched_blocks`.
  Blocks and wires off screen are culled, and text is dropped below
  zoom 0.55 (port labels) / 0.32 (titles). Env: `MODELDIVE_CANVAS_TEMPLATE`, `_FILE`, `_SET="k=v;…"`,
  `_RUN=1` (or `MODELDIVE_AUTOSTART`), `_SELECT=1,2`, `_ZOOM`, `_RANDOM=n` (n real capability blocks
  in a chain), `_SIM=rounds` (a stand-in run that does not hold snapshots, for frame timing),
  `_PAUSE_AT=n` (hold the run before its n+1-th call, for a mid-run picture), `_NOCACHE=1`
  (redraw every frame), `_HOLD=n`.

## Build → Design: models from scratch, every family (2026-11-24, 12b–12d)

`studio/src/design/` holds the logic, and `views/design.rs` is the view (Build section, shown for every model kind).
- **Block registry, as data**: `assets/design/blocks.json` (96 blocks) plus the user's `<settings>/blocks/*.json`, where a later id replaces an earlier one; a broken file is listed in the Blocks tab and never stops the app. A block has:
  - `in` dimension names (`["c","h","w"]`; `["...","d"]` means any leading dims, last one is d; `["..."]` means any shape);
  - `out` as formulas, and parameters `p`;
  - helper variables `v`;
  - `w` (weights), `wa` (active weights, for MoE), `f` (forward FLOPs per example), `a` (activations kept for the backward pass), `kv` (cache);
  - `chk` (formula + message);
  - `eng` (the training engine's layer, when the block maps onto one), `torch` (the PyTorch export line), `paper`, `about`.

  Formulas use `design/expr.rs` (arithmetic, comparisons, `?:`, min/max/ceil/floor/fdiv/log2/sqrt). Gradients are not declared: in-app training goes through `eng` (engine primitives), and the export goes through PyTorch autograd.
- **Templates**: `assets/design/templates.json` has about 90 designs across the 14 families (LLM: GPT-2, nanoGPT, Llama 2/3.2, Mistral, Mixtral, Qwen2.5, Gemma, Phi-2, T5, BERT, Mamba, RWKV, hybrid, xLSTM, differential attention, tiny; plus vision, generative, audio, multimodal, sequence, embedding, recommender, graph, tabular, RL, scientific, classical/probabilistic and novel). `from_hf_config` rebuilds an open decoder model's architecture.
- `evaluate` checks shapes block by block, with messages like "Block 1 (LSTM): expects [t, d] but gets [1, 28, 28]". A repeat must keep the shape. It sums parameters, active parameters, FLOPs, activations and cache. Unit tests pin exact counts for GPT-2, Llama-2-7B, Llama-3.2-1B, BERT-base, ViT-B/16, ResNet-18 and Qwen2.5-0.5B, and Mixtral total/active to within 0.05B.
- `estimate.rs`:
  - training memory: bytes of state per parameter, set by precision, optimiser, 8-bit and EMA, plus activations × batch, shrunk by activation checkpointing;
  - inference memory: bf16 weights + cache;
  - time on 8 device profiles at 35% MFU (vendor peak FLOPs);
  - the Chinchilla L(N, D) estimate and compute-optimal size;
  - the warning rules;
  - the recommender: LLMs are sized as the minimum of the compute-optimal, data (20 tokens/param × 4 epochs) and memory limits, then built by `llama_of_size`; other families follow a template ladder by data size. Each choice comes with its reason;
  - the 7 guided-mode steps;
  - `family_profile` (data type, objectives, metrics, live-view style, exports).
- `data.rs`: rows from Datasets-tab files go through `train_job::read_rows`, with format detection (pretraining / instruction / chat / preference). The quality report counts lengths, exact and normalised duplicates, filtered rows, scripts and a token estimate. `clean` filters, de-duplicates, mixes sources by weight (Fisher–Yates shuffle) and writes `train.jsonl`/`val.jsonl` plus FNV-1a hashes.
- `tokenizer.rs`: a byte-level BPE trainer (GPT-2-like pre-split), an analysis, and an HF `tokenizer.json` writer. A test checks that the engine's `Tokenizer` reading it encodes identically.
- `probe.rs`: short real runs through `train_job::run_plan` (same memory guard, one model job at a time):
  - pilot: 2–3 widths, fit L = a·N^(−b), forecast with an interval;
  - lr_range;
  - overfit (one batch);
  - search: grid or random.

  Language-model probes of big designs run on a shrunk copy (width 256, 4 layers). Losses stream into the Probes tab live. At the end a `design_probe` record (curves, summary, design, recipe) is written to the results store and can be replayed with `view.design.replay`.
- **Train here**: `engine_spec` gives a Llama `{"decoder": config}` when the design is exactly embedding → identical SwiGLU/RoPE/RMSNorm layers → RMSNorm → head; otherwise it gives a stack of `eng` layers. The view opens Train with the action `recipe {spec, design_name, …}`. `train_job::Source::Spec` plus `designed_spec` fit the vocabulary and window to the data.
- **Export** (`export.rs`): model.py (a PyTorch block library; blocks the exporter cannot write become `Todo('id')` stubs), data.py, train.py (AdamW/SGD/8-bit, warm-up + cosine, accumulation, bf16 autocast, clipping, checkpoints + resume), design/recipe JSON, config.json, job.slurm (requeue + resume), cloud_job.json, repro.json, README. Llama-style designs save in HF layout, so `run/` opens back in the app.
- **View tabs**: Design (family, template, input shape, block list, inspector, live estimate, per-device time, checks), Guide, Data, Recipe, Probes (live loss chart, verdict, replay), Blocks (the coverage table). The actions are `view.design.*`: tab, template, family, set, from_model, add, remove, edit, input, recipe, recommend, dataset, data_report, clean, tokenizer, probe, cancel, replay, train, export, custom_block, coverage, guide, read.
- **Env**: `MODELDIVE_DESIGN_TEMPLATE`, `_TAB`, `_DATA`, and `_ACTS="action {json};…"`, which runs actions on the first frame (snapshots).

## Architecture map (2026-11-20, 6m)

`core::layout::build(path) -> Layout` reads structure only (never tensor values): `files` (each a
`FileMap` of `Region { start, len, kind, label, detail, tensor }`, sorted, gaps filled as
"unmapped" so regions tile the file; containers such as a zip member or the ONNX graph may hold
nested regions), `tensors` (`Place`: file, byte range, dtype, shape, alignment = largest power of
two ≤ 4096 dividing the start, layer, quant block), `layers` (from tensor names: the first numeric
path component, else embedding/output/other), `quant` (`QuantBlock` field-by-field bit layouts:
`gguf_block` from ggml-common.h; MLX/GPTQ/AWQ groups from the config's quantisation note), `notes`.
Parsers (`layout/parse.rs`) walk headers through a 1 MB sliding window over `Blob`, so GGUF
vocabularies and ONNX graphs of any size are read in pieces. Byte-exact: GGUF, safetensors,
folders, npy, zip (PyTorch storages placed with `TorchSource::placement`), ONNX (+ external
data). Everything else: one container region plus tensors at `Source::mapped`/`quantized`
offsets when the reader maps them. Regions are not clipped to the file size, so a header that
declares data not yet written shows past the end (the view hatches it; used by live watching).
`layout::templates::write(id, dir)` generates seven tiny example models byte by byte (they also
open with the normal readers). Tests: `crates/core/tests/layout.rs` (templates, every fixture,
GGUF offsets equal the reader's mmap offsets, truncation).

The view `views/archmap.rs` ("Architecture map", Inspect) builds the map in a `Job`, draws a
byte strip (wheel zoom about the pointer, drag pan, minimap, hex ruler; byte axes stay left to
right in RTL like other numeric axes, panels mirror), the layers lane, region list and detail
(bit-level block drawing). Examples need no model: `Studio::select("Architecture map")` sets
`demo`, and the shell then draws the view instead of the welcome. `watch` polls a file twice a
second, rebuilds the map when it grows and flashes the new bytes; Convert's running card has
"Watch live". Actions: read, template, step, model, file, select, layer, zoom, watch,
open_tensor, open_layer (all become `view.architecture_map.*` capabilities/MCP tools).
CLI: `modeldive map PATH|template:ID [MAX_REGIONS]`; `modeldive snapshot - "Architecture map"`
draws the examples with nothing open.

## Headset (XR) mode (2026-11-24, 6k)

`studio/src/xr/` — WebXR only, no native headset apps; all our own code (no crates, no JS libraries).

- `scene.rs` — the shared scene protocol: `Scene { source, style, title, nodes, edges, timeline }`,
  `Node` (sphere or box, metres, colour, alpha, label, `Pick` = layer/head/token/unit it selects),
  `Edge` (weight, colour, arc height). `diff` → delta (add/upd/del/eset/edel, positions quantised to
  1 mm), `apply`. Views provide one with `View::scene(&self, ctx)`; Live (text models) gives the
  galaxy (≤1,500 stars), tokens, trail, newest token's attention arcs and the timeline; every other
  view falls back to `xr::fallback_scene` (layer tower from the config, heads of the chosen layer).
  Round two adds the per-family scenes below. Not yet: 6o datasets (the view does not exist), 6p.
- `hub.rs` — one ordered stream (`seq`) of scene deltas, state and peers; 512-message buffer;
  `since(seq)` replays or says "send full" (also when a client's seq is from a previous run).
  The app is the single writer: headsets send intentions, the app applies them, state comes back.
- `server.rs` — HTTPS on every interface (`lan_port`, default 47800) + HTTP on 127.0.0.1
  (`local_port`, 47801; USB via adb reverse). Routes: `/` (CSP), `/xr.js`, `/sw.js`, manifest,
  `/strings.json` (page words in the app's language, `PAGE_STRINGS`), `/protocol`, `/health`,
  `/ca.pem`, `POST /pair`, `/scene.usdz?ticket=`, `/ws`. Foreign `Origin` → 403. Pairing: QR link
  `#pair=<secret>` or a 4-digit code (10 min, 5 wrong tries, single use) → a client token
  "Headset · <device>" with read + modify and standing approval for `workspace.set`, `views.open`,
  `history.back/forward`; other calls go through `Gate` (scopes + window confirmation). Revoked
  devices are dropped within 3 s. Server pings every 2 s for round trip.
- `ws.rs` (RFC 6455, `Reader` survives read timeouts mid-frame), `qr.rs` (QR byte mode, level M,
  v1–15), `tls.rs` (local CA + server cert via system `openssl`; Secure Transport with
  in-memory PKCS#12 on macOS, libssl on Linux, none on Windows), `links.rs` (interfaces and link
  kinds incl. Thunderbolt Bridge, `UsbWatch` = adb reverse every 3 s, `Mdns` = DNSServiceRegister on
  macOS / own responder on Linux, RDMA status), `usdz.rs` (still scene for AR Quick Look).
- `client/` — `index.html` + `xr.js` (WebGL 2 instanced spheres/boxes, lines/arcs, label atlas;
  2-D orbit/WASD fallback; WebXR immersive-vr/ar; controllers, hands, transient pointer; grab,
  two-hand scale/turn, sticks walk/fly/turn; timeline scrub; peers' heads; reconnect + resync),
  `sw.js`/manifest (PWA).
- Studio: `Ctx::xr` (`XrCtx`: settings, commands, `Info`), `Studio::xr` + `xr_tick` (window frame
  and headless loop; scene/state at 10 Hz while someone watches, 1 Hz otherwise). Settings in
  `<settings>/xr.json`; certs in `<settings>/secrets/xr/`. Env: `MODELDIVE_XR=1`,
  `MODELDIVE_XR_PORT`, `MODELDIVE_XR_LOCAL_PORT`, `MODELDIVE_XR_LAN=0`, `MODELDIVE_ADB` (path or 0).
- View `views/headset.rs` (Run → Headset): switch, QR, code, links, USB/mDNS/RDMA, viewers
  (link, ms, fps, mode), paired devices (Remove), fixes. Actions `view.headset.switch|new_code|
  revoke|status` (no model needed). CLI `modeldive xr [MODEL] [--port N] [--local-port N]
  [--no-network] [--http]` (QR in the terminal). Protocol summary: `GET /protocol`, `xr::protocol_doc`.
- **Round two (2026-11-24): the real tool.** Nodes may carry real values: `v` (≤ 4,096, 3 significant
  digits; bars, or a heatmap when `g` = [rows, cols] is set; larger grids are block-averaged by
  `scene::fit_grid`) and `d` (detail text, translated). Scenes carry `family` (text, recurrent,
  diffusion, vision, cnn, graph, vlm, audio, layers). `xr/families.rs` builds them from what the
  views measured: `text(TextRun)` (token row; every layer up to 160 as a slab sized by residual norm;
  every head up to 96 per layer sized/coloured by its strongest weight; per-layer strongest-look
  arcs; logit-lens labels; KV cache bars with real sizes from the config; MoE experts; recurrent
  state lanes; panels: top-k logits, attention layers × positions, heads heatmap, residual norms,
  logit lens, focus) and `map_stack` (one heatmap plane per stage with heads/channels beside it).
  Providers: Live text (`LiveView::xr_scene`, + ≤1,500 galaxy stars), `LiveSd` (latent per step,
  cross-attention, sigmas), `LiveVlm` (patch grid lit by the answer token's attention), `LiveClip`
  (image-tower planes, text bars, score), `LiveAudio` (energy band, layers, words), `LiveGnn`
  (graph nodes/edges, class probabilities), `LiveNet::scene` (CNN feature maps per layer, channel
  panels for the chosen layer), `See::scene` / `SeeVit::xr_scene` (patch attention per layer, heads
  of the chosen layer). The state also carries the current view's `actions` (catalog names
  `view.<slug>.<action>`, translated labels, parameter schemas) and `busy`; headsets call them with
  `call` (scopes + window confirmation as before). Client (`xr.js`): textured panels (billboards;
  maps as planes on their slabs; ≤ 48, nearest first, texture cache), labels ≤ 128 by priority and
  distance; client-side view state (filters by kind, isolate, hide, collapse per layer, detail
  all/chosen/layers) with undo/redo; search; bookmarks and layouts (localStorage); compare (pin
  run A as ghosts); prompt runs; 2-D side menu (Tools/Find/Actions/Saved, keyboard shortcuts);
  VR menu on the left controller (B/Y) or in front (double pinch) with Tools/Actions/Inspect/
  Saved tabs. Page words: `PAGE_STRINGS` (now a slice) incl. kinds and families. USDZ: edges as
  cylinders (≤ 600).
- **Round two, dense/interactive pass (2026-11-24).** Engine `inspect::Live` now also carries, per
  step: the residual stream per state (full hidden vector), the MLP output per layer (`Record.parts`
  on in `generate_live`), the logit lens top five per state, each head's output size (from
  `Trace::mixed`), and the KV cache (each cached key's L2 per position and attention layer). Studio
  `Look` keeps them (full vectors for the newest `KEEP_VECTORS` = 48 tokens) plus per-head top-3
  positions. `families::dense_text` adds: token streams rising through every layer (size = norm,
  colour = fixed random 3-D projection of the hidden vector), per-head attention ribbons (top-2,
  weight ≥ 0.05), residual and MLP channel fields (`field` nodes, every channel, real values), logit
  lens top five at every state, KV strips, head-output heatmap, residual/MLP histograms, strongest
  MLP channels, the chosen neuron across tokens, and the chosen layer's weights as terrain
  (`LiveView::weight_maps`: ≤ 48×48 block means of |w| per q/k/v/o/gate/up/down, σ, outlier rows
  > 12σ, near-zero share; cached per layer). Live action `intervene` (silence head / attention /
  MLP, steer a residual channel, clear) re-runs with `Controls`. Client: PBR-lite shading (GGX,
  hemisphere ambient, fresnel rim, emissive from real values, grain), smooth icospheres and rounded
  slabs, ribbons with flowing pulses, glowing additive point fields, smooth-shaded terrain, morphing
  instances (350 ms), 2-D post-processing (4× MSAA float target, bloom, ACES, vignette), light and
  dark palettes (follows the app's appearance via state `appearance`, page toggle), first-person
  "inside" mode (2-D and headset at 30×), elevator, ride-the-token, physical grab of parts with
  springs and tear-to-ablate, multi-select (shift/box/rule), AR hit-test placement, size presets,
  anchors (persistent handle where offered), lock model / lock me, passthrough dimming, light
  estimation, contact shadow, the shelf (frozen copies side by side) and saved rooms
  (`xr/rooms.rs`: `<settings>/xr-rooms/<name>.json`, 10 versions for undo, WS messages
  `rooms|room_save|room_load|room_delete|room_rename|room_undo`, Headset action `rooms`).
  `ws::read` accepts up to 64 MB from the server (client side); client frames stay ≤ 1 MB.
- Tests: unit tests in each module; `studio/tests/xr.rs` (headless app + our WebSocket client:
  pairing, full scene, app→headset and headset→app sync, ordered seq, resume, origin/token checks,
  revoke). Real-headset checklist: `.work/xr/QUEST_TEST.md`.
- **Round three (2026-11-25), partial.** GPU-side part offsets: every instanced program (meshes,
  ribbons, point fields) carries a node index per instance and reads that node's grab offset (xyz)
  and size factor (w) from an RGBA32F texture (`offs`, 1024 texels per row, texel 0 = none,
  unit 3). Physics, two-hand stretch and wheel resizing only re-upload the texture; ribbon arcs move
  exactly (a quadratic Bezier with moving ends shifts by mix(oa, ob, t)). Hover and the app's
  selection redraw labels only (`S.labelsDirty`), not the scene. `bench(n)` also reports
  `drag_frame_ms`, `hover_frame_ms`, `rebuilds_during_drag`; the 2-D page records frame CPU time
  (`S.frameMs`) and click-to-feedback (`S.feedback`, input event → end of the first frame that
  shows it). Comfort vignette in VR while the sticks move you (Tools → Comfort vignette, saved in
  the page). Light theme composites without ACES and vignette (no greyed tower), deeper slabs.
  Live (text) publishes the app clock (`Workspace::tick("live", token)`) per generated/scrubbed
  token and follows another view's scrub; the headset follows through `state.token`.
  Second pass: token stream colours are the top-3 principal components of the kept residual
  vectors per state (`views/live.rs` `pca_rgb`, Gram matrix + power iteration, cached per run and
  shown count) instead of a random projection; the shared state carries `theme` (both of the
  app's palettes as hex, `xr::theme_json`) and the page styles structure/data/selection/background
  and field colours from it; Live diffusion ticks the clock per denoising step and follows it.
- **Round four (2026-11-25): data + control.** Engine (`model.rs`): `Controls::capture_neurons`
  (top-k per token per dense layer; not an intervention) makes the dense MLP run
  `Expert::forward_capture`, which keeps the k strongest |act(gate)·up| neurons with their gate and
  up values in `Trace::neurons` (`NeuronTop`); `Controls::head_scales` (layer, head, scale on the
  head's output before o_proj) and `Controls::neuron_add` (layer, neuron, amount added to the
  intermediate value). `Record` is unchanged (26 literal uses in other crates). `inspect.rs`: `Live`
  gains `neurons` (`LiveNeurons`), `kv_raw` (this token's cached K and V per layer, ≤ `KV_SAMPLE` =
  512 values each), `head_dla`, `capture_seconds/bytes`; `attribute` computes direct logit
  attribution per head (`Linear::transpose_dot` = Wᵀu over o_proj) and per captured neuron
  (down_proj's captured columns only) with `logit_direction` (final-norm scale held fixed), run
  after each sampled token when capture is on; `quant_error_grid` (simulated Q4: blocks of 32,
  absmax/7, round to −8…7; relative RMS per cell). `train/engine_grad.rs::residual_grads`: one
  backward pass on the tape for a token's logit, gradient at every residual state (each state goes
  through a zero leaf so its gradient survives). Verified on Qwen2.5-1.5B (`engine/tests/xr4.rs`,
  ignored): heads' DLA sum = the layer's attention DLA within 2.9e-6 relative; directional
  derivative analytic 0.2076 = finite difference 0.2076; backward pass 317 ms for 5 tokens;
  capture cost top-16: 66 KB kept per step, ≈ 43 ms/step extra (mostly DLA over o_proj), top-64:
  92 KB, ≈ 48 ms/step (forward 90–160 ms/step, noisy machine). Studio: Live style **Neurons**
  (`views/live_neurons.rs`): neurons firing on the token on stage (layer, neuron, act, gate, up,
  DLA), head-DLA heatmap, raw K/V bars, Backward pass button (|grad| per state, grad × act),
  per-layer 4-bit error (every 8th row), interventions with the answer before/after (with
  interventions on, the run thread also generates ≤ 48 tokens with the unchanged model and the
  same sampling). Actions: `options neurons=0..256 colour=default|activation|dla|gradient|quant|kv
  chat=bool`, `intervene part=head_scale|neuron|direction(toward/away words → unit
  unembed difference)|patch(source prompt, layer; positions where same-length prompts differ, else
  the last)`, `gradient`, `quant`. Scene: `neuron` nodes `N{l}.{i}` (pick layer+unit), panels
  `P.neurons`, `P.dla`, `P.grad`, `P.quant`, `P.compare`, raw `Kr{l}`/`Vr{l}` fields (128 values),
  terrain per-block 4-bit error, layer/head colours per colour-by. Page: Control tab (sliders:
  head scale, neuron add, channel add, direction from words + strength, patch from another prompt,
  colour-by), Tools commands (Colour, Gradient, Head ×0.5/×2, Neuron ±10), VR menu tab Keyboard
  (point-and-select keys, Run) and preset prompts (also in the 2-D Actions tab). Demo (test
  `studio/tests/xr.rs`, driven app-side): "The capital of France is" → " Paris"; patch after
  layer 6 from "The capital of Italy is" → " Rome".
  Snapshot env (tests/screenshots): `MODELDIVE_LIVE_MODE=neurons`, `MODELDIVE_LIVE_PROMPT`,
  `MODELDIVE_LIVE_CHAT=0`, `MODELDIVE_LIVE_TEMP`, `MODELDIVE_LIVE_NEURONS` (top-k),
  `MODELDIVE_LIVE_PATCH="layer|other prompt"`. Fix found on the way: `scene::intern` mapped
  unknown node kinds to "star" (now knows "neuron").
- **Round five (2026-11-25): several models at once, dataset points on the page.** `studio/src/sessions.rs`:
  `Ctx::sessions` (`Sessions`) holds extra model sessions beside the Workspace's open model, each
  with its own engine (`load_engine` on its own thread; loads serialised by a mutex so each one's
  measured memory is its own) and run loop (`inspect::Session::generate`, pause between tokens with
  the cache kept, stop, unload = drop the engine). Before loading: `estimate(path)` = weights +
  2,048-token f32 KV cache from the config + one step; refused with a reason when above `budget()`
  (85 % of installed = unified memory, or `MODELDIVE_SESSIONS_BUDGET`), queued when the loaded ones
  leave too little (or free memory is short), started by `tick()` (every frame, in `xr_tick`) when
  room frees up. Per session: status, reason, process growth at load, KV in use, tok/s (pauses
  excluded), text, tokens with probabilities. View **Models** (`views/models.rs`, Run → Models, no
  model needed): add (path or the open model), one prompt for all or per model, Run/Pause/Stop/
  Unload per card; actions `view.models.add|run|pause|stop|unload|place|status` (never move the
  window: `owner::view_action` quiet). Headset: state `models` (each session's JSON) and live
  towers in the scene (`Sessions::xr_nodes`: `S<id>.L<i>` blocks, `S<id>.T<j>` tokens, `S<id>.P`
  panel with memory/tok/s/text and probability bars, at `place`/`scale`); page Models tab (2-D side
  menu and VR menu) calls the actions; Add to shelf adds a live session when a model is open.
  Datasets 3-D: `data3d_scene` adds `lg<k>` legend swatches; the page's `points` style keeps each
  row's own colour, glows the points, skips the grow-in morph, shows a legend box (2-D), and picking
  a point calls the view's `focus {row}` (and `select` now carries `row`). Measured: see ROADMAP 6k.

- **Round six (2026-11-25): other families end to end, rooms without anchors, radial menu, 2-D effects.**
  Families: Live's `run` takes `file` for speech models (`LiveAudio::run_next`, recording from `file`
  or the shared Workspace file via `FileSync`); See runs a ViT/DeiT from `views.open {view: See,
  file, run}`; GNN Live replays on its bundled dataset. `live_audio` and `live_gnn` tick
  `ws.clock` (audio: token = the piece under the playhead, step = layer; GNN: step = layer being
  replayed) and follow another view's clock (pinned playhead / layer); `Workspace::to_json` now
  carries `clock`. Rooms: `rooms::restore_plan(room, open, sessions, may_load, may_run)` → catalog
  calls (`model.open` for `model_path`, `view.models.add|place|run` per saved session); run on
  `room_load` (unless `warm: false`) on a thread, gated by the device's own scopes (modify loads,
  run re-runs; scopes unchanged), answer `room_warm`. `view.models.run|place|pause|…` accept
  `path` (newest session of that file). State has `model_path`; the page saves `model_path`,
  `sessions`, `links`, `align` in the room. Re-align without persistent anchors (page): two
  reference points (`ar.align.saved = {a, b, pos, yaw}`) touched with the hit-test reticle,
  controller or index fingertip, or read off the room marker (`GET /marker.svg?room=` = QR of
  `modeldive-room:NAME`; WebXR `camera-access` → `XRWebGLBinding.getCameraImage` → 256×192 grey →
  `findFinders` (1:1:3:1:1 row scan + column check) → `markerCorners` → rays onto the surface
  height); `alignMove` = turn about y + shift taking saved points onto new ones, applied to
  `place`. Links: `S.links [{a, b}]` between parts of different models (`main`, `S<n>.`), drawn
  as lines, choosing one lights the other. Radial menu: hold a pinch/trigger still on empty space
  450 ms → ring of 8 commands at the pinch point (`radialOpen/Aim/Close`, canvas texture facing
  the head); 2-D: right-click / long-press (DOM ring, keyboard Escape). Depth occlusion (AR with
  `depth-sensing`): `occludeWithDepth` writes the real depth (GPU texture or CPU data → R32F) into
  the depth buffer before the scene (colour masked). 2-D post (Quality high): MSAA depth resolved
  into a depth texture; final pass adds 8-tap SSAO, depth of field (quarter-size blurred copy,
  focus = chosen part or orbit distance) and volumetric fog (8-step ray march, height falloff,
  drifting noise, brighter toward the key light). Theme fixes: one-value panels show a big number
  + gauge; legend swatches keep their own colour and glow; panel bars/highlight darker in light;
  long titles no longer run under the value range. `modeldive xr --http` sets
  `MODELDIVE_XR_HTTPS=0` before the start (no restart); listeners bind with a 1.5 s retry while a
  restarted server's old port is released. Headset view menu lists every view (no 48 cap).

- **Round seven (2026-11-25): the hall, the console, the tokenization and embedding spaces.**
  Critique and before/after shots: `.work/xr7/CRITIQUE.md`, `.work/xr7/shots/`. The picture changed,
  not its density. *Page layout (`xr.js` `hallLayout`)*: for Live text scenes the page lays the
  app's nodes out itself by id (ids are the contract; the app's positions stay the desktop's): every
  token's stream `st{i}.{s}` is a column on a ring (radius 1, a gap toward the viewer), every layer
  `L{l}` a thin ring floor (annulus mesh, annulus picking), heads `H{l}.{h}` a faceted core on the
  axis between floors, `ha` edges run source column (one state down) → head → the column being
  written, `ta` edges are the lattice between columns, residual `R{l}` / MLP `F{l}` channels are
  polar discs on each floor, `KVs{l}` an arc behind the columns, neurons a ring, lens panels beside
  the stage column, `P.` panels a wall (headset) or hidden (page: the console shows them), weights
  terrain on the ground. At the headset's 30× inside scale the ring is 30 m across, a floor ~2.4 m.
  `Layout: hall/tower` (menu) switches back. *New drawing*: flow particles on every edge (GPU
  animated along the edge's Bezier; count and speed from the weight), a generation wave climbing
  the hall when the stage token changes (`uWave` in the mesh and point shaders), ground polar grid
  and dust (also for other families), distance-aware gain for additive ribbons/points, ink ribbons
  on the light theme, labels sized by camera distance (atlas 4096×2048, 256 labels). Rebuild
  loops write typed arrays (fields, ribbons), terrain meshes are cached per node, point picking is
  allocation-free: rebuild 71–75 ms → 10–24 ms. *Console (2-D page, `hudUpdate`)*: path bar
  (Tokenization → Embedding space → L0 … Overview … Ln → Output, vocabulary search), the text
  with per-token confidence (`HUD.run` node; click = stage), prompt box, timeline slider, top-k,
  logit lens per layer (the page asks `options guesses=2` once), heads map (strongest weight / DLA
  / head output; hover reads, click chooses), interventions with the answer before/after; the
  info box carries the actions of the chosen part (silence, ×0.5, ×2, ±10, go inside, isolate,
  hide; keys x, -, =, 0, f, 1–5). World map (`#world`): the views that build their own scene.
  *Data*: `inspect::Live::prefill` — the prompt pass at every earlier position (≤ `PREFILL_MAX` =
  64: attention rows, norms, residual and MLP vectors, head output sizes; no lens/neurons/DLA) via
  `live_at`; Live gives prompt tokens their `Look` (`Event::Prefill`), so every token has a column.
  Column c holds the pass at position c − 1, so keys of position p belong to column p + 1 (`ha`
  and `ta` edges fixed accordingly). `TextRun::tops` → `ta{i}.{l}` lattice edges (newest
  `LATTICE_TOKENS` = 96). *Spaces (`xr/spaces.rs`, shared builders)*: `merge_tree` replays BPE inside
  a token with `Tokenizer::merge_rank` → `ch{i}.{j}` / `mg{i}.{k}` nodes (kinds char, merge; values
  [centre, level, leaves]) joined to `t{i}`; `cloud` = the whole vocabulary as node `EMB` (three
  coordinates per token id on the embedding table's three main directions — Live's `Galaxy`, now
  for every id up to 200,000 — texts in `info`), `es{i}` each shown token's place, `nb{k}` the
  stage token's 8 nearest rows by cosine (brute force over the real rows, cached per token, not
  while writing), `tj{s}` its residual stream after every layer on the same axes. The page draws
  the cloud as one point buffer in shuffled order (prefix = even sample; a far headset draws a
  third), below the hall's floor, with lines up to the token columns; hover/click reads any
  token, the search flies to it. *Pairing*: `HEADSET_SCOPES` = read + modify + run;
  `headset_approved` (view `run|stop|pause|intervene|options|gradient|quant|focus|scene`, the
  Models actions) is approved on first use for devices marked `xr.paired` at pairing; the gate
  still re-reads scopes on every call. `MODELDIVE_XR_CLIENT=<folder>` serves `index.html`/`xr.js`
  from disk (page work without rebuilding the app). Measured and not done: ROADMAP 6k.

- **Round eight (2026-11-25): rooms for every family, the connected world, the spaces completed, focus, readable labels.**
  Working notes and shots: `.work/xr8/` (`NOTES.md`, `shots/`). What is measured and what is not: ROADMAP 6k.
  *Family halls (`xr/halls.rs`, app-side layout so the desktop Scene style draws the same space; plain-data inputs,
  unit-tested).* `vision` — the nave (style `nave`): the picture at the entrance as three colour grids `IMG.r|g|b`
  (≤ 64 × 64, the page puts them back together), a bay per layer along −z: floor `S{i}` = relief of where the query
  looked (kind terrain), arch `L{l}`, patch sizes `N{i}` overhead, a window `A{i}.{h}` per head with that head's own
  attention map, a lantern `S{i}.h{h}`, a peak `pk{i}.{h}` on the patch it looked at most with a beam `hb…`, the class
  token `c{i}` down the aisle, classifier pillars `K{k}` (height = probability), `P.classes`, `P.heads`. See gained the
  action `look {row, col | class, head, file}` (ask a patch or the class token; runs again). `cnn` — the same nave per
  operator: bay width from the real map size, strongest channels as windows `C{i}.{ch}`, channel means as an arc of
  lanterns, zeros/time panels, class pillars once the run is whole. `audio` — the river (style `river`): time along
  the walk; the sound as the bed (`P.wave`), a line of frame sizes per layer on the left wall (`N{l}`, real:
  `LiveAudio` now keeps `listen_enc::Heard` — per-layer frame norms, attention rows, words), layers × time as a
  landscape (`AT`), the chosen layer's query frames `fr{r}` with an arc to the frame each attended to most, letters
  `w{i}` where they were heard, words `W{k}` spanning them, confidence strip, playhead. `graph` — the lift (style
  `lift`): the graph on the ground, a floor per layer with every node `n{i}.{l}` where that layer's two main
  directions put it, joined to itself below; wrong answers red; sizes scale with the node count. `diffusion` — the
  descent (style `descent`): a landing per step as high as its σ, latent as relief, the prompt's words as lanterns
  sized by cross-attention at that step, the shown step's latent channels `C{ch}` and per-word maps `X{t}`, future
  steps as faint landings, the picture at the bottom. `file_building` (style `building`, family `file`): a storey per
  layer (lobby = what belongs to none), a room per tensor with floor area = bytes and colour = storage type; shown
  by `fallback_scene` for Tensors / Overview / Architecture / Health (only the file's table of contents is read).
  *Questions the spaces ask (`xr/query.rs`, catalog capabilities, read-only, run as plain jobs so they answer while
  the model writes).* `spaces.tokenize {text, compare}`: tokens, and per word the BPE merges across the word in the
  order applied (`word_merges`: lowest learned rank first; checked against the tokenizer's own tokens, `agrees`), the
  adjacent pairs no learned merge joins, and the lattice of every vocabulary piece matching a stretch of the word
  with the path taken; the comparison model's tokenizer beside it when one is open (`query::other()`, set by
  `xr_tick`). `spaces.vocabulary {count}`: an even sample with merge depth and the rank of the last merge.
  `spaces.embedding {op}`: `neighbours` / `analogy` through an HNSW index (`analysis::ann`) built once per engine on
  its own thread over a seeded 64-dimension random projection of the unit rows (`Index`; the graph borrows the rows:
  one `unsafe` lifetime extension, the rows are declared after the graph so they outlive it), candidates re-ranked by
  exact cosine on the real rows, exact threaded scan until the index is ready; `direction` (exact scan both ways);
  `select` (centre and tightness of a set); `umap` (`analysis::manifold::umap` on a sample of the early vocabulary);
  `compare` (per token: how many of its 10 neighbours the comparison model shares, matched by stored text);
  `neuron {layer, unit}` (the neuron's column of W_down through the final norm and the unembedding → tokens promoted
  and suppressed; its row of the gate/up projection against the embedding rows → tokens read); `status`.
  *Lens on demand (`views/live.rs` `xr_lens`, `inspect::lens_of_states`).* The guess after every layer of the token on
  stage is worked out after the fact from its kept residual stream on a worker thread, once per token, never while
  the model writes; prompt positions get theirs too. The page no longer sets `options guesses=2`.
  *Head roles (`families::head_roles`).* Every head is classified from where its strongest attention went on every
  token of the run (previous token, first token/sink, itself, induction, same token earlier, one other token,
  diffuse); the role is in the head's label, info and second value.
  *Page (`xr.js`, sections "Round eight").* Rooms: `roomKind`, `roomStand`/`roomWalk` (walk in at human scale, 2-D and
  headset), fixed windows (`wallOf`, `gridTexture`), the console `#rdock` built from the scene and the state (stages,
  picture — click a patch = `look` —, answer bars, every `P.` panel as a card, the view's actions as controls from
  their schemas; `tokenize|sample|slide|look|options|frame|find` fire while you type or drag). World: `SPINE`/`WINGS`,
  portals (`portal:<view>` from the 3-D world, `~portal:<view>` local nodes at every other room's entrance), world
  map (M), arriving through a portal keeps you walking. Sampler landscape: `samplerLocal` reshapes `s{r}` from the
  logits in `g{r}` on every input event, the app follows 130 ms later. Tokenization: `tkType` → `spaces.tokenize`
  as you type; the bar `#tk-live`; in the hall the typing structure on the ground (`typingLayout`: characters,
  merge arches by order, tokens, red post = no merge learned, lattice arcs, second tokenizer's row, forest).
  Embedding tools (`#emb`): neighbours, analogy arrows, direction + steering (slider or grab the arrow head →
  `intervene part=direction`), lasso over the cloud (`lassoPick`), PCA/UMAP switch, two-model agreement. Detail:
  head colour and proportions by role (`ROLE`), floor width from the stream's growth, neuron filaments
  (`neuronAsk`), legend (`legendRows`, ? or L), header chip (model · room · layer · token). Labels
  (`rebuildLabels` + `labelLayout`): ranked candidates, a plate and rim behind each, constant angular height
  (≈ 1.2–1.4° a line), a label that would cover a higher-ranked one is left out, small parts speak only when large
  enough in view, leaders to the part. Focus (`partFind`, `focusOnPart`, `focusOut`, `#focus`, `#cmd`): the command
  bar finds a part by what it is, focus isolates it, flies to it and opens its workbench (breadcrumbs, values, what a
  head read, step-in list, controls, pin board); Esc steps out and restores camera and view. Headset: the lectern
  (`vcon`, a canvas console that follows you), the menu's World map tab (rooms, Walk in, console, focus, step out).
  The 2-D canvas ends above the console dock (nothing is drawn under it).
  *Server.* `headset_approved` also covers the rooms' own controls (`tokenize|sample|look|find|analogy|go|slide|frame`:
  view-local, nothing written or loaded); `actions_json` carries a 60-character `hint` per parameter (the page reads
  ranges from it); `POST /dev/shot?name=` exists only when `MODELDIVE_XR_SHOTS=<folder>` is set (the page's
  `__modeldive.shot(name)` posts the 3-D canvas with the page's own layer drawn over it).
  Tests: `xr::halls`, `xr::query` unit tests; `tests/xr.rs` — the five family runs with the new structure, the headset's
  `look`, the spaces' questions (tokenize, vocabulary, neighbours exact vs HNSW recall, analogy, direction, UMAP,
  select); `hold_world` (ignored) is the page-development harness driven by a control file.

- **Round nine (2026-11-26): what a part is (circuits, districts, anatomy), text as distance fields, the workbench in the room, the gaps, the Labels setting.**
  Working notes, scripts and shots: `.work/xr9/` (`shots/`, composites `COMPOSITE_*`). Measured / not done: ROADMAP 6k.
  *Circuits (`xr/circuits.rs`, capability `spaces.circuits`, read-only, a plain job).* `op=anatomy`: per layer the
  mixer (attention: heads, key/value groups, head width, rotary range, window, sinks, QK norm, latent, shared K/V,
  output gate — or mamba / recurrent / convolution / delta), where the norms sit (before / after the mixer and the
  feed-forward), the feed-forward kind (dense, experts with count and per-token, channel mix, none), the rotary
  band wavelengths, one line of facts in words. `op=heads` (built once per engine on its own thread; Qwen2.5-1.5B,
  336 heads: 0.14 s): for every head, from the weights on the *direct path* (192 word tokens' embeddings through the
  layer's own input norm — exact for layer 0, an approximation above; the answer carries that note): OV through the
  final norm onto the sample's unembedding rows → `copy` / `suppress` (share of tokens whose own logit is in the
  top / bottom 5 % of the sample; chance 0.05), QK over identity → `same` (z-score of a token's score with itself)
  and `content` (spread over key tokens, logit units), QK over position → the kernel k(Δ) = q̄ᵀR(Δ)k̄ with the layer's
  own `Rope::apply`, Δ = 0…32, its peak `offset` and range `positional`, and the QK energy in 8 log-wavelength
  bands; named `qk` (by position / the same token / avoids the same token / by content / weak) and `ov` (copies /
  suppresses / writes something else) by fixed thresholds (`HeadStat::classify`). `op=head {layer, head, ids|text}`:
  the same for one head plus its QK and OV matrices over the prompt's tokens (≤ 24), the tokens it copies and
  suppresses hardest, the heads sharing its keys and values, and Q-, K- and V-composition with every earlier head
  (it reads them) and every later head (they read it): ‖A₂B₁‖_F / (‖A₂‖‖B₁‖) through the low-rank factors
  (`compose`, `sandwich`: tr(XᵀGXH) with head-sized Gram matrices; never a d × d product), top five each way with
  the multiple of the median score. `op=mlp {layer, k}`: the layer's neurons clustered by what they write — every
  column of W_down against 256 sampled unembedding rows, centred, unit length, k-means by cosine with a seeded
  k-means++ start (`kmeans`) — each cluster named by the tokens its mean direction promotes through the final
  norm and unembedding (readable, frequent pieces only), clusters ordered so that similar ones are neighbours
  (`chain`); 8,960 neurons × 12 clusters: 0.1–0.2 s, cached per engine/layer. `op=examples {layer, unit}`: one pass
  of a built-in 48-sentence corpus (`CORPUS`: facts, story, dialogue, numbers, code, lists, seven languages; 855
  tokens for Qwen) with every dense layer's neurons captured (`Controls::capture_neurons` = the layer width), the
  eight strongest activations of every neuron kept — exact over the corpus — and returned with the words around
  them; built once per engine on its own thread (Qwen2.5-1.5B: 11.5 s), `status: building` with progress until then.
  *Page: anatomy (`anatomyLayout`, `circ`).* Asked once per model. Grouped-query attention: the heads of a key/value
  group stand as a pod around the trunk `~kv{l}.{g}` they share (branches for the layer in hand); a model whose
  heads each own their keys keeps the even ring and has no trunks. Rotary positions: a ring per frequency band on
  the ground (`~rp{b}`), a tick every wavelength of tokens back from the token on stage, as bright and wide as the
  chosen head's (or layer's, or all heads') QK energy in that band; learned positions: a post under each token; a
  recurrent model: none. Norm rings under a block (before) or over it (after). Expert layers: a chamber per
  expert, the router in the middle, ribbons to the experts chosen for the token on stage. Recurrent layers: the
  state's lanes from token to token and the state channels as a disc. A drain under the first token when heads
  rest on it. From `op=heads`: a satellite above a head that copies (gold) or suppresses (blue), a plate under a
  head whose QK matches by position (violet) or the same token (green); the circuit line joins the head's info.
  A head in focus (`circFocus`): its QK and OV matrices as two tiles of points beside it (rows / columns named by
  the prompt's tokens), its positional kernel as a row of bars with the peak named, ribbons to the three earlier
  heads it reads most through Q (orange), K (cyan), V (green) and to the three later heads that read it; the
  overview's rings step back. An MLP or layer in focus, or the layer you stand in: its districts on that floor
  (`~md{c}`: a sector per cluster, a point per neuron, most typical at the rim, the neurons that fired on this
  token lit and standing in their own district), each named by its top promoted tokens; pointing at a point names
  the neuron, a double click focuses on it. A neuron in focus: its district and its strongest corpus examples.
  Field nodes gained `sector`, `fc` (own colour) and `ps` (own point size); `dots` nodes are free point sets.
  *Labels (`SDF`, `sdfSlot`, `sdfOf`, `edt1`).* The canvas atlas of drawn bitmaps is gone. Every distinct string is
  shaped and rasterised once by the browser (whole runs: Arabic joining and bidirectional order are the shaper's),
  turned into a distance field by an exact Euclidean distance transform written here (two passes of the
  lower-envelope algorithm per axis, sub-pixel edge offsets from the antialiased coverage) and kept in a slot of a
  4096 × 4096 single-channel texture (512 slots of 512 × 64, least-recently-wanted evicted); 0.31 ms a label, at
  most 6 ms a frame (the rest come the next frames). The fragment shader finds the 0.5 contour with its own
  screen-space derivative and draws the plate and rim itself (theme colours are uniforms: a theme change makes no
  texture). It is a single-channel field made from the rasterised run, not a multi-channel one from outlines:
  corners round slightly when a label is magnified far beyond its 40 px source. On the 2-D page labels are drawn
  after the post effects (`drawLabels`; bloom, depth of field and fog used to run over the text). Tokenization:
  a byte-level word of another script is explained in its letters (`query::word_bytes`, `piece_text`): a piece that
  is whole letters shows them in the form they take inside the word (zero-width joiners toward joining
  neighbours), a piece holding part of a letter shows the letter with the bytes held (ع₁); right-to-left words
  are laid out right to left.
  *The workbench in the room (`wb`, `WB`, `wbPaint`, `wbPick`).* Six surfaces on an arc around you — breadcrumbs with
  Step out, the structure tree (model › tokens, layers › heads, MLP, experts, strongest neurons; rows open and
  focus), the readings (values, chart, circuit lines, district, corpus examples), Step in, the controls
  (silence, ×0.5, ×2, ±10, clear, pin, walk in) and the pin board — each a painted texture pressed with the ray
  (`onSelectStart` tries them after the menu); world-anchored in a headset (re-anchored when you turn or walk
  away), carried with the camera on the 2-D page (key B: the same panels, to try them without a headset; the
  mouse presses and hovers them). The lectern gives way while a part is in focus. Grab to focus: a squeezed part
  let go at least 12 cm nearer your face and within 50 cm of it is focused instead of torn off (`wbPulled`).
  *Gaps closed.* Diffusion hall end to end on a tiny SD 1 file (tests/xr.rs). Lens for any token: one whose stream
  is no longer kept gets it from one pass over the text before it on the lens worker (`live.rs` `xr_lens`).
  Two models as two clouds (`spaces.embedding op=align`): shared tokens by stored text, each model reduced to its
  own 24 main directions (`principal`), the other turned onto this one by orthogonal Procrustes (`procrustes`),
  both shown on this model's first three directions with the per-token gap; the comparison model is the app's
  other model, or the file the Compare view compares with, opened and loaded on demand (`query::WANT_OTHER`).
  Math and Agent lab as rooms from their `data()` (`xr/data_rooms.rs`: the gallery of equations with the walked
  block's stages as pedestals; the run in time with lanes per kind of step). Rooms of very many small spheres are
  drawn as points (`bulk`). UMAP runs on the real unit rows (the 64-dimension index projection kept only ~17 % of
  each token's 10 neighbours by itself): 3,000 tokens in 3.0 s, 33 % kept — umap-learn 0.5.12 on the same kind of
  sample: 33 % (script `.work/xr9/umap_check.py`). `spaces.tokenize` answers for encoders, encoder–decoders, text
  towers, Whisper and vision–language models with their own pieces grouped into words (`tokenize_any`).
  *Labels setting (`xr/labels.rs`).* all / hover / off, held by the app (a small file in the settings folder), in
  `state.labels`; changed by a page with a `labels` message (needs the modify scope the device already holds; no
  approval list changed), by anything else with the Headset view's `labels` action; the desktop's 3-D views can
  read `xr::labels::mode()`. Page: toolbar button, key L, headset menu (World map tab); in hover mode only the
  part pointed at, chosen, pinned or in focus speaks, with its value, in full, on the next frame.
  Tests: unit tests in `xr::circuits`, `xr::data_rooms`, `xr::labels`, `xr::query` (Procrustes, pieces, Arabic);
  `tests/xr.rs`: anatomy, heads, one head with composition, districts, corpus examples, Arabic tokenization, UMAP
  quality, the Labels setting both ways, the diffusion hall.

### Desktop 3-D Live: the Scene style (2026-11-25, 6k desktop overhaul, first pass)

`views/live_scene3d.rs` (`Scene3d`, owned by `LiveView`, style **Scene**, `MODELDIVE_LIVE_MODE=scene`, key 6)
draws the same real-data scene the headset gets (`LiveView::xr_scene` → `xr::families`: text LLMs, diffusion,
VLM, CLIP, audio, GNN) on the desktop — no second scene builder. Rebuilt when tokens / token on stage /
interventions change (`scene_key`), at most 4×/s while streaming; parts morph from their old positions (0.35 s ease).
- Rendering: CPU canvas, painter's order; spheres shaded (rim, body, lit cap, specular), boxes as lit faces with
  back-face culling, panels in the theme surface with their real values (heatmap / bars) in place, edges as
  arced tapered ribbons with glow when selected, depth fog toward `theme.page`; all colours from theme tokens
  (light and dark). `Backend::{Metal, Gl}` are declared stubs (not written): the plan is instanced spheres +
  ribbon strips with fog in the fragment shader, Metal via the existing objc FFI, GL 3.3 / D3D11 with the same shaders.
- Control: hover/click pick (shift adds), inspector (label, info, value strip, Isolate/Hide/Pin/Walk here/
  Ablate/Steer ±/Patch), rule-based multi-select (`kind=head layer>=3 layer<=5 label~attn value>2`),
  colour-by scene|kind|value|layer, undo/redo (200 edits), grab-and-drag with springs (k 90, c 9).
- Camera: orbit (drag, wheel/pinch, arrows) and first person (F, WASD/QE, drag to look, Esc back).
- Interventions become `Request`s that Live turns into `intervene` (head → silence head, layer → silence
  attention, MLP neuron → `part=neuron` steer, patch → `part=patch` with a source prompt) and re-run.
- Typed action `scene` on Live (`op=select|isolate|hide|show_all|pin|colour|undo|redo|walk|orbit|reset|ablate|steer|patch|stats`),
  so catalog/API/MCP/CLI/assistant all reach it. `MODELDIVE_SCENE_OPS="op k=v…;op…"` scripts ops in snapshots.
- Measured: see ROADMAP 6k status. Shots: `native/.work/live3d/shots/`, script `.work/live3d/shots.sh`.
- **GPU path (round two, macOS Metal)** `views/live_scene3d_gpu.rs` (`SceneGpu`): Metal via objc_msgSend, MSL compiled at
  run time. Five passes into a 4× MSAA BGRA8 + Depth32F target: background wash; instanced boxes/panels (36 verts
  from a face table; panels sample a values atlas R32F 4096 × panels — heatmap via the theme sequential ramp or a
  diverging bar strip; selection outline in the shader); instanced sphere impostors (ray-cast normal and depth,
  hemisphere ambient + Lambert + Blinn–Phong + Schlick rim, alpha-to-coverage edges, LOD: under 2 px → flat
  soft point); ribbons as instanced 12-segment strips whose end points are read from the node buffer; additive
  glow (selection/hover halos, faint bloom around point fields — a halo approximation, not a blur-chain bloom).
  Fog toward `theme.page` in every fragment shader; all colours are theme tokens (uniforms), light and dark.
  Buffers: `GInst` (64 B/node, incl. previous position → morph is a uniform `ease` on the GPU) rebuilt only when
  scene/colour mode/theme change; `GDyn` (16 B/node: spring offset + flags) is shared memory written in place —
  flags only when a hash of selection/hover/hidden/isolate/pin changes, offsets only for moving parts. The
  resolved frame is read back and pasted into the canvas (the app is one CPU pixel buffer); labels, inspector,
  status and picking stay on the CPU. Fallback: CPU canvas (`MODELDIVE_SCENE_CPU=1`, no device, or any failure).
- **Round three (2026-11-25, macOS Metal)**: (1) *Window compositing*: the window's content view is now a
  layer-backed container; `modeldive_ui::surface::layer(rect, px)` hands out a `CAMetalLayer` in a sibling view
  *below* the app view (`presentsWithTransaction`, drawable = the stage's pixel box). `SceneGpu::present` renders
  into the drawable (commit → `waitUntilScheduled` → `present`, never waits for completion) and the canvas clears
  that box to transparent (`Canvas::clear_px`), so labels/inspector/status drawn after it are composited over the
  GPU frame by the window server — no readback. Off the display pass (verification hooks, snapshots), while a video
  recording reads the canvas (`surface::capturing`, 0.5 s), or with `MODELDIVE_SCENE_READBACK=1`, the old
  readback + paste path runs. (2) *Timing from GPU clocks*: command buffers and drawables are retained tagged with
  the view's frame number; `GPUEndTime` and `MTLDrawable.presentedTime` (same clock as `NSEvent.timestamp`,
  `surface::uptime`) give press → GPU done and press → on screen per click, and the presented-frame rate of the
  real window. `Input::event_time` carries the NSEvent timestamp; `MODELDIVE_GESTURES` accepts `rawdown/rawup/rawmove`
  (real stamped NSEvents through `sendEvent:`, no hook-drawn frame); `MODELDIVE_SCENE_LOG=path` appends JSON stats
  every 60 frames; op `spin rate=` orbits continuously for frame-rate runs. (3) *Dense fields*: the engine keeps
  every MLP neuron of the last token (`NeuronTop::field` / `LiveNeurons::field`, width floats per dense layer, kept
  for the newest 48 tokens only; not counted in `capture_bytes`); Live passes `Dense {neurons, residual, kv,
  kv_raw}` to the Scene, which builds `GPt` records (32 B) laid out by each layer's `F{l}` height: a neuron sheet
  per layer (height and glow by |act|), the residual stream sheet, a KV wall (one column per cached position, height
  by key size) and raw K/V grids. Drawn instanced (`pt_v/pt_f`), LOD = every `stride`-th point (stride from the
  projected sheet spacing, 1..64, survivors widened by √stride); a click with no part under it reads the nearest
  point (CPU projection of all points, click only). (4) *Bloom*: an emissive attachment (selection, halos, points)
  resolved and blurred through a five-level dual-filter down/up chain, screen-blended in the composite. (5) *True
  transparency*: dimmed parts (`F_DIM`) are skipped in the solid draw and drawn as weighted blended OIT
  (accumulation RGBA16F + revealage R16F attachments in the same 4× MSAA pass, McGuire–Bavoil weight by view z),
  resolved in the composite; MSAA attachments are memoryless. (6) *Timeline scrubber* at the stage bottom (press/drag,
  RTL-aware, a11y slider) → `Request::Seek` → Live seeks and ticks `ws.clock`; op `seek token=`. (7) *Models side by
  side*: Live appends `sessions.xr_nodes()` (towers for every loaded session) to the Scene and rebuilds on
  `sessions.key()`; scene op `model do=add|run|unload|list` drives `sessions`.
- **Linux / Windows design (stub, `Backend::Gl`)**: same `GInst/GDyn/GSeg/Uniforms` layouts and the same five
  passes. Linux: OpenGL 3.3 core through `libGL`/GLX (or EGL) loaded with dlopen, shaders ported to GLSL 330
  (`gl_InstanceID`/`gl_VertexID`, `gl_FragDepth` for impostors, `GL_SAMPLE_ALPHA_TO_COVERAGE`), atlas as
  `GL_R32F` texture, `glReadPixels` into the canvas; a Vulkan variant would reuse SPIR-V compiled offline
  (no runtime compiler without crates). Windows: Direct3D 11 via COM vtables (`D3D11CreateDevice`, `D3DCompile`
  from d3dcompiler_47.dll for HLSL at run time), structured buffers for inst/dyn/seg, `SV_Depth`, staging
  texture `Map` for readback. Not written; `SceneGpu::new()` returns None there and the CPU path draws.
- Status line is drawn as separate runs laid out right-to-left in RTL languages (Arabic mixed-direction fix);
  selected and pinned parts are accessibility Tab stops (`Ui::a11y_control`, Role::Button) — activating selects.

## Staying up to date: the upstream tracker (2026-11-24, 6n)

`engine::upstream` compares what upstream projects list with what our tables support.

- **Manifest** `crates/engine/assets/upstream.txt` (embedded): one `[category]` per thing followed,
  with `checked`, `ref` (source file, branch, llama.cpp release tag), `upstream` (the reviewed list;
  enum items are `NAME:code`) and `ours` (the part we support). Categories (`CATEGORIES`): GGUF
  tensor types, GGUF metadata value types, GGUF architectures (`family::tables::GGUF_ARCHES`, now a
  data table), GGUF pre-tokenizers (`gguf::PRE_TOKENIZERS`, a data table), safetensors dtypes
  (`readers::safetensors::DTYPES`), transformers model types and mlx-lm model types (the family
  registry `MODEL_TYPES`), diffusers pipelines (`diffusers_family`), ONNX operators (probed by
  running `graph::eval` on a 1-element input: "not supported yet" = gap), ONNX opsets
  (`ONNX_OPSET_REVIEWED`), TFLite builtin operators and tensor types (`readers::tflite`), and
  release versions (PyPI: transformers, diffusers, mlx, mlx-lm, gguf, safetensors, onnx,
  onnxruntime, coremltools, openvino, tensorflow, torch; GitHub: llama.cpp latest release).
  `supports(category, item)` is the single rule per category.
- `status()` — pinned lists, no network. `check()` — fetches public files only through
  `core::remote::http` (User-Agent "ModelDive", no token, respects offline mode): raw GitHub
  sources, two GitHub API calls (mlx-lm models directory, llama.cpp latest release), PyPI JSON. A
  failed source keeps its pinned list and reports the error. Gaps: unsupported (category severity:
  high = opens but values unreadable; medium = may not run / wrong split / misnamed; low = cosmetic
  or family detection), new-since-pin (★), new-and-already-supported, removed upstream, new release.
- Developer loop: `modeldive upstream regen --write --roadmap` rewrites the manifest and the
  `<!-- upstream-gaps -->` block under ROADMAP 6n. `crates/engine/tests/upstream_manifest.rs`
  fails when code support and the manifest's `ours` disagree (CI-style guard).
- Unknown-but-readable readers: GGUF tensors of an unknown ggml type keep shape/offset/bytes (size
  from the gap to the next tensor) with a "newer than this ModelDive" note; NVFP4/Q1_0/Q2_0 have
  sizes (not decoded); F8_E4M3 (43) reads as plain E4M3FN; an unknown metadata value type stops the
  header there (keys before it shown, `modeldive.unknown_value_type` note, no tensors); GGUF
  versions 4–16 are read with the v3 layout and a `modeldive.newer_version` note; safetensors
  dtypes we do not decode (F4, F6_*, F8_E8M0, *FNUZ, C64, or anything unknown) are listed with a
  note. Tests: `crates/core/tests/unknown_values.rs` (synthetic files).
- Surfaces: view `views/upstream.rs` (App → Upstream; also "What's new upstream" on the welcome
  page, no model needed) with actions `view.upstream.status|check|filter|roadmap` (check is
  long and marked open-world/network); CLI `modeldive upstream [status|check|regen] [--text]`.
- **Zero-gap upstream closure (2026-11-27, `final_upstream`)**: All 12 supported categories in
  `crates/engine/assets/upstream.txt` are at 100% coverage (2,029/2,029, 0 gaps), guarded by
  `tests/upstream_manifest.rs`:
  - `family::tables` maps all 180 `GGUF_ARCHES`, all 813 `transformers` & 124 `mlx-lm` model types,
    and all 295 `diffusers` pipelines (`diffusers_pipeline_family` returning `Option<&'static str>`
    so unknown future pipelines still surface as gaps while legacy diffusion families stay
    `"diffusion-other"`).
  - `gguf::PRE_TOKENIZERS` covers all 101 `llama.cpp` `tokenizer_pre` names across 35 `PreSpec`
    pattern classes (multi-step regex pipelines, SPM-style `▁`-escaped BPE, raw UTF-8 splitting).
  - `graph::onnx_ext` + `graph::{ops,more}` implement all 54 remaining ONNX operators plus opset
    19–29 (`ai.onnx`) and opset 4–5 (`ai.onnx.ml`) semantics, bumping `ONNX_OPSET_REVIEWED` to
    `[("ai.onnx", 29), ("ai.onnx.ml", 5)]` and adding `Items::Optional` to `graph::Tensor`.
    Verified against `onnx.reference.ReferenceEvaluator`, `onnxruntime`, `numpy`, and `PIL` in
    `crates/engine/tests/onnx_upstream_ops.rs`.

## The math behind the model: Inspect → Math (2026-11-24, 6s)

- Engine `engine/src/math/`: `derive_model(&Model, dtypes)` writes every block's equations from
  the loaded model (norm kind and real ε, RoPE base read back from `inv_freq` and its pair style,
  MHA/GQA/MQA head counts and width, the score scale, SwiGLU/GELU MLPs, MoE routing rule with the
  real top-k, Mamba's selective scan with inner/state/dt-rank/kernel); `derive_config(config,
  tensors)` does ViT/DeiT patch embedding, wav2vec/HuBERT/WavLM conv front ends (hop and receptive
  field) or Whisper log-mel, CNN stems, and diffusion schedules (from `sd_sched`). Formulas are a
  LaTeX subset; `\sym{id}{tex}` links a symbol to a tensor (name, shape, dtype).
- `math::step`: walks a block on a real input with plain loops written from the equations
  (weights read a row at a time through `Linear::row`, the engine's own dequantisation) and
  compares every recorded stage with the engine's trace (`Record { states, attention, parts,
  routing }`): attention probabilities, heads' outputs (`trace.mixed`), attention/FF writes,
  layer output. Also re-runs with int8-per-row / int4-group-32 re-quantised weights to show the
  effect on the numbers. Covered: dense attention blocks (incl. q/k norm, window, softcap,
  parallel, post norms), MoE (softmax top-k, top-k softmax, shared expert), Mamba-1. Not
  covered (refused with a reason) in round one: latent attention, sinks, shared KV, output gate, ALiBi,
  RWKV/Mamba-2/DeltaNet/short conv, sigmoid routing, Gemma-4 extras (all but Gemma-4's per-layer
  inputs and experts covered by round four).
- `math::whole`: parameter counts from the loaded matrices (equals the file's tensor numel),
  FLOPs per token = 2·active matmul params + 4·L·n_h·d_h·ctx, KV bytes, full singular-value
  spectra (`analysis::linalg::singular_values`), effective rank, block Jacobian probes by central
  differences on the reference, entropy/perplexity/KL/cross-entropy on real logits, one AdamW
  step on W_U written out and checked against `train::optim::Optimizer`, steering deltas (via
  `Controls::steering`), quantisation SQNR. `math::physics`: PINN (1-D heat), FNO layer as exact
  spectral heat solver, Hamiltonian network (spring), each against exact solutions. `math::export`:
  LaTeX, Markdown, Jupyter.
- Studio `views/math.rs` + `views/math_tex.rs` (own typesetter: fractions, scripts, roots, big
  operators with limits, pmatrix, delimiters, Greek, accents; formulas always LTR). Tabs:
  Formulas (block list, cards building up term by term, symbol hover → tooltip, click → selects
  `ws.tensor`, inspector with tensor stats and live value, paradigm lesson), Step through (token
  rail = replay/scrub, Play advances the token, stage strips easing to the new values with the
  engine-check badge, attention heatmap with a live temperature slider re-computing the chosen
  row, RoPE pairs turning by the real angles, matmul tile filling cell by cell, routing bars,
  quantisation deltas), Whole model, Paradigms (13 lessons, three depths, "in this model" from
  the derivation and live entropy), Physics. Selection: follows `ws.layer`/`ws.token`, writes
  `ws.layer`, `ws.token`, `ws.tensor`. Clock for other views: `views::math::clock()`; the 3-D /
  headset hook is the `scene` object in the view's `data()` (layer, equation, LaTeX, tensors).
- Actions: `view.math.select|tab|level|step|get|temperature|play|export`.
- Tests: `crates/engine/tests/math.rs` (tiny Qwen2, Mamba, MoE fixture if present, Qwen2.5-1.5B
  layer 0 `--ignored`, DeiT patch embedding vs engine and torch, wav2vec conv0 vs torch, DDPM
  ᾱ formula vs engine, physics). Torch references: `tests/fixtures/math/torch_ref.json`,
  made by `research/test-models/make_math.py`.

### Round two (2026-11-25): live maths, shared clock, variants

- `engine::math::live`: `adam_trace` runs N AdamW steps from the written-out equations (m, v, 1−β₁ᵗ, 1−β₂ᵗ, lr/bc1, decoupled decay) against `train::optim::Optimizer::update` (≤1e-6 over 20 steps); `Recording` (frames keyed by clock, `at`/`value`/`delta`, `pgm_frames` netpbm heatmaps for animated export); `what_if_sample` (temperature/top-k re-run); `delta` for edits (old/new, ‖Δ‖, relative); `bootstrap_ci`, `permutation_test` for probe statistics; viscous Burgers residual + exact travelling shock; (M,L,T) dimension check.
- `engine::math::blocks`: step primitives for ALiBi (slopes incl. non-power-of-two heads), attention sinks, soft-capping, sigmoid+bias routing, short causal conv, gated DeltaNet (recurrent and unrolled forms), RWKV-4 WKV (stable and direct forms), Mamba-2 SSD (scan and quadratic/duality forms), MLA cache sizes; each recurrence is tested against its independent form. Equation cards for those variants (`variant_block`) and for seq2seq, VLM, GNN, time series, RL, GAN/flow, recommenders, CLIP, encoders, UNet/DiT (`family_block`).
- App-wide clock: `Workspace::clock` (`studio/src/workspace.rs`, type `Clock { token, step, source, rev, live }`) moved with `Workspace::tick(source, token, step, live)`; ticking a token also sets `ws.token`, so views that only follow the token follow the clock. The Math view's token strip and Play write it (source "math"); it follows ticks from any other source. Live/Train/Edit views (other owners) should call `ctx.ws.tick("live"|"train", …)` per token/step — not yet wired.
- Round two, part 2 (UI): Math tabs "Live lab" (`views/math_lab.rs`, a child module of `views/math.rs`) with What if (temperature/top-k sampler, RMSNorm ε rescale, residual nudge α·e_i propagated to the output via `whole::steer`, quantisation old→new), Training (`live::unembed_descent`: 40 real AdamW steps on the target + top-3 W_U rows, m/v/bias corrections/effective step vs the engine optimiser, loss curve, before/now/Δ heatmaps, step slider ↔ `ws.clock.step`), Record (every walked token recorded, replay slider ticks the clock, deltas, bootstrap CI + permutation test on ‖h‖, GIF export) and Story (stage-by-stage narration + residual stream drawn as h, W_O o, y arrows in the plane of h and the block's write); "Variants" (variant + family cards with Code links). Inspector: Code (read-only file:line view, `lab::code_lines`, reads the checkout next to the build), Architecture map (tensor bytes) and Design links. Physics: fixtures trained in a `Job` (off the UI thread); Burgers card with residual and units. `math::gif` is an own GIF89a/LZW encoder (round-trip test, PIL-readable). Step-through now covers ALiBi, sinks, clipping, output gate, V-norm and V=K (test `attention_variants_step_through_matches_engine`). Train and fine-tune views tick the clock per step. Actions `lab`, `code`; env `MODELDIVE_MATH_LAB`, `MODELDIVE_MATH_CODE`. Cross-view test `studio/tests/math_sync.rs`.

### Round three (2026-11-25): translations, ALiBi with sinks, sigmoid routing

- Strings: every Math UI string is in all 24 TSVs; equation, stage and block titles go through `tr_dyn` and are translated in all 24; the paradigm lessons are translated in Arabic; equation prose (`Eq::levels`) is looked up with `tr_dyn` but untranslated (much of it is built with `format!` from real numbers, so it needs `trf` templates first).
- `ui::text::shaping_font`: a `Font::Mono` line holding Arabic, Hebrew, Indic, Thai or CJK is drawn in the system face (Menlo/Consolas/DejaVu Mono have no such glyphs or shaping); applied once in the text cache, so every view benefits.
- ALiBi: `model::alibi_bias(m, i, j) = −m(i − j)`. HF Bloom adds m·j, which equals the paper's form only up to a per-row constant, i.e. only under a plain softmax; with a learned sink logit (gpt-oss style) the constant changes the sink's share. llama.cpp builds −|i−j| in the mask, so the engine now follows it; no shipped model has both, so outputs without sinks are unchanged (same softmax). The step-through uses the same form everywhere.
- Step-through MoE: sigmoid scores, selection bias for ranking only, DeepSeek group pruning (top-2 sum per group), renormalise + scale; clamped GLU (u clipped, g capped, (u+1)·g·σ(αg)). `tests/math.rs::self_contained_moe_step_through_matches_engine` builds four distinct experts from the dense fixture (gate/up hidden units rolled) and a router from W_Q rows.

### Round four (2026-11-25): every token mixer stepped through, encoder / diffusion layer walks

- `engine::math::step_mix` (called from `step::reference`): the step-through now covers every block the decoder engine runs except Gemma per-layer inputs and Gemma experts (`step::covered`). LFM2 short conv (B⊙x̃ → `blocks::short_conv` → C⊙u), gated DeltaNet (Qwen3-Next packed and Qwen 3.5 split projections; conv+SiLU, L2 q/k, α = e^{−e^A softplus(a+dt)}, β = σ(b), `blocks::deltanet`, gated RMS norm), Mamba-2 (each channel as the SSD matrix form `blocks::ssd_quadratic`, not the engine's scan; grouped gated RMS norm), RWKV-4 (WKV as the direct sum `blocks::rwkv_wkv_direct`, no running max), RWKV-5/6 (state read written as the decayed sum over past tokens, data-dependent shift and decay for v6), RWKV-7 (generalised delta rule in f64, v-first mixing rebuilt from layer 0's input), RWKV channel mix, DeepSeek latent attention (q via the low-rank q_a/q_b path or q_proj, normed c^{KV}, shared rotary k^R, decoupled RoPE), shared KV (the source layer's K/V rebuilt from its own input in the trace). The reference now takes the trace's states (`walk_with` passes them; `block_out` passes none, so shared-KV / RWKV-7 layers > 0 refuse there). Stages: `conv_*`, `dn_*`, `ssd_*`, `rwkv_*`, `cm_k`, `mla_*`; the Q stage is the raw projection, `rope` the rotated one, K/V are after norm/rotation (what is cached).
- Fixtures: `tests/fixtures/math/{lfm2,qwen3_next,deepseek_v2}` (tiny random transformers models, `research/test-models/make_math4.py`, each with torch logits); Mamba-2 and RWKV 4/5/6/7 from `runners5`. Test `round_four_mixers_step_through_matches_engine`: engine vs torch logits ≤ 6.4e-7 relative; every layer's step-through vs engine ≤ 6.1e-7 relative (worst stage |Δ| 1.1e-5, RWKV-7). Shared KV: `shared_kv_step_through_matches_engine` switches `share_from` on in the tiny dense model (no real Gemma fixture), ≤ 2.3e-7.
- `engine::math::layers`: full-layer walks outside the decoder engine, each written from the equations and compared with the engine module on the same input: ViT encoder layer (`vit_tokens` rebuilds class/dist/pos/registers/pre-norm; `vit_layer` vs `vit_core::Block::forward`, attention row checked too), wav2vec 2.0 / HuBERT encoder layer (`speech_layer`, post-norm and stable; WavLM's gated bias refused) vs the engine's next hidden state, the first transformers ResNet layer (`resnet_layer`: conv and batch norm read from the file separately, not the engine's folded weights; engine check is its per-pixel norm report), UNet ResnetBlock2D (`unet_resnet`, GN→SiLU→conv, time embedding, shortcut vs `sd_unet::Resnet::forward`), SD3 MMDiT joint block with adaLN-Zero (`dit_joint` vs `Dit::joint_block`, now `pub(crate)`; dual-attention and pre-only blocks refused). Torch / diffusers references in `tests/fixtures/math/torch_ref4.json` (`research/test-models/make_math4_refs.py`). Tests `encoder_layers_walk_matches_engine_and_torch`, `diffusion_blocks_walk_matches_engine_and_torch`: all ≤ 4.6e-7 relative to both engine and torch. `speech::Layer` fields are `pub(crate)` for this. These walks are engine API only: the Math view does not show them yet.
- Round five: `layers::walk_folder(dir, layer, token)` picks the walk for a folder (diffusers unet/transformer, speech model types, ViT/BEiT, ResNet backbone) on a fixed synthetic input and returns `FolderWalk`; the Math view runs it in a `Job` for non-text models (`ensure_folder_walk`, `walk_of_layer` converts to `step::Walk`; bidirectional attention shows only the chosen query row). BEiT: bias read from the table (trained grid, one class token) and the engine's `Vit::relative_bias` used for the check; WavLM: own bucket function + gate g = a(b·c_h − 1) + 2 (`attend_biased`). Gemma 4: `step_mix::gemma_experts` and `step_mix::per_layer_input`; `step::walk_ids` passes token ids (`walk_with` without ids refuses PLE layers); the attention/FF engine checks now compare before the post-norms (Gemma 2/3/4 used to show a false Δ). `step::with_nudge` (thread-local: one weight's δ·x_c added in `matmul`) drives `live::weight_nudge`; `live::lora_head` (LoRA on W_U rows, tape-checked); `live::norm_with_eps`. Equation prose: `lv!` templates in `math/mod.rs`, `Eq::level_tpl`, translated in the view with `views::math::level_text`. Tests: `gemma4_per_layer_inputs_and_experts_step_through_matches_engine`, `folder_walks_pick_the_family_and_match_the_engine`, `weight_nudge_lora_lab_and_exact_eps`, BEiT/WavLM in `encoder_layers_walk_matches_engine_and_torch`.

### 3-D creative rooms and the 3-D world (2026-11-25, F29–F32 + spaces)
All built on the Scene style renderer: each view owns a `views::f3d::Stage` (wraps `live_scene3d::Scene3d`,
so Metal into the `CAMetalLayer` on macOS, CPU canvas elsewhere; adds a first-person camera path, MP4
recording of that path through `mac::video::Recorder` + `surface::capturing`, the shared `scene` action and
`MODELDIVE_SCENE_OPS`). Scenes are built in the shared protocol types (`xr::scene::Scene`) and returned by
`View::scene`, so the headset shows the same data. Builders are pure functions in the view files
(`space3d_tok::build_scene`, `space3d_embed::fit/nearest/trajectory`, `world3d::walk/sample_probs`,
`f3d_mri::scan`, `f3d_bio::biography/layer_neurons`, `f3d_concept::floor/mean_states/write_steered`,
`f3d_thought::lens_column`, `f3d_land::filter_direction`).
- `f3d_mri.rs` Model MRI (Inspect): every matrix scanned (exact mean/σ/|w|/max/6σ outliers/Frobenius, 32-cell
  pooled |w| grid; embedding rows sampled ≤16384), one slice per block, fly-through + video. Live, recorded.
- `f3d_thought.rs` Thought timeline (Understand): logit lens of every layer for each written token (cached
  incremental forward with states), terrain tokens × layers, "settle" beads. Live, recorded.
- `f3d_bio.rs` Neuron biographies: exact act(gate·y)·(up·y) from states + attention_out + ff_norm (dense,
  sequential pre-norm blocks), top contexts, distribution, down-column direct logit effect, `neuron_add` re-run.
- `f3d_concept.rs` Concept search + slider: per-layer mean-difference direction (first position left out:
  attention sink), Fisher ratio, midpoint accuracy, vocabulary via output head; slider = `Controls::steering`.
- `f3d_land.rs` Loss landscape (Train): Li et al. filter-normalised directions; full projection matrices of a
  private reload (≤300 M) via `replace_weights`, or a PEFT LoRA's A/B on the tape (`finetune::logp_only`,
  nothing installed globally). Centre-out order, live, recorded; `MODELDIVE_LAND_DUMP` writes directions.
- `space3d_tok.rs` Tokenization space: bytes → BPE merge trees (rebuilt from `Tokenizer::merge_rank`) → ids →
  embedding rows, live as you type, chat-template toggle, vocabulary forest, comparison model's tokenizer.
- `space3d_embed.rs` Embedding space: PCA-20 fitted on 8192 rows, every row projected (threads), k-means 16,
  LOD = first N ids (default 30 000, up to all), prompt trajectories through the layers, cosine kNN, analogy.
- `world3d.rs` 3-D world: one walk text → tokenization → embedding → layer tower → logit space → sampler
  landscape (temperature/top-k/top-p live) → output, world map, portals (`go`) to the rooms above + Live.
  Round two (2026-11-25): portals to 13 wing rooms (adds Features, Time machine, Datasets 3-D, Architecture
  map, Math, Agent lab, Compare, Recordings — these open the owning view; they are not yet rebuilt inside the
  world), an in-world weight room (`world3d::weight_room`: 24×24 mean-|w| terrain of the embedding table, one
  sampled row per block row, and the int8 per-row-absmax round-trip RMS error of those 24 rows), and two
  formula labels with live numbers (sampler softmax/top-k/top-p, residual norm of the last layer).
  Round three (2026-11-25, `world3d_rooms.rs`): the walk-inside parts are rooms inside the same world
  (doors beside the walk, world-map entries 8–15, `go` walks there), each built from the owning view's
  own data code, gathered in one background stream after the walk (`busy` until done):
  Weight rooms (`f3d_mri::scan` of every block matrix as an 8×8 |w| terrain, 6σ outlier needle, block-32
  absmax round trip at 8/4 bits from the stored values with the stored dtype from `core::layout`, LoRA
  ‖scale·B·A‖ from `linear::adapters`; focus block up close: exact singular values via
  `analysis::linalg::singular_values` on ≤2048 sampled rows, rescaled, the six strongest MLP neurons with
  the tokens they read (embedding · up row) and write (down column · head), 16×16 raw down_proj weights
  around its largest |w|); Training wing (newest `loss-landscape` and `train` results, checkpoint drift
  by `analysis::timeline` from the `rooms {checkpoints}` folder or the train recipe's output); Datasets
  cloud (newest `dataset_loss` result, rows placed by a 3-D PCA of their mean token embedding); File
  building (`core::layout::build`, a floor per layer, tensor rooms ∝ bytes, coloured attention / MLP /
  norm / embedding); Features and probes (newest SAE under `<settings>/interp/sae`, ≤1024 decoder
  directions by PCA, lit by the walk prompt's activations at the hook, top tokens via the head; `probe`
  results as beams at their best layer); Agent-lab network (newest `pipeline` result's blocks and edges);
  Multi-model hall (`ctx.sessions`, read every frame); Recordings (`recordings::all()` trails, a ghost at
  `ws.clock.step`). Legends per room (`world3d_rooms::legend`) and "You are here" over the stage.
  Shared stage pieces: `f3d_labels.rs` (scenes with style "world": viewer-facing chips with plates and
  outlines, distance-scaled with minimum sizes, tiers sign/label → section/portal → item shown by
  distance (∞ / 6 m / 1.6 m), greedy collision-free placement with leader lines, ≤160 per frame) and
  `f3d_focus.rs` (`Stage::nav`: find bar over label/id/info with fly-to, focus = isolate the part and
  everything under it by id hierarchy `room:block:matrix:cell`, step in/out, breadcrumbs, back to where
  you were, pin board, saved viewpoints, double-click focus, Esc steps out, hints; `scene` ops `find`,
  `focus`, `step_in`, `step_out`, `back`, `pin`, `view_save`, `view_go`). Typed ops jump the camera (the offscreen renderer has no clock); pointer use flies. When ≤80 labelled parts are visible (a focus) every label shows regardless of distance. Walk ops pass `ids: []` so a selection does not override the position. `Scene3d` gained `eye_now`,
  `hovered`, `pinned`, `double_focus`, an `ids` list for ops and `look_yaw`/`look_pitch` on `walk`.
Round four (2026-11-26, desktop 3-D world; scripts and shots `.work/world4/`):
- Embedding space (`space3d_embed.rs` + `space3d_layout.rs`): layout switch PCA axes / UMAP —
  `analysis::manifold::umap` on an even 6,000-token sample of the 20 PCA coordinates, every other
  token placed by inverse-distance weights over its 8 nearest fitted tokens from an own HNSW index
  (`analysis::ann`); residual states placed the same way. Quality shown beside it: neighbours kept
  (k = 10, sample, 20-D vs 3-D) for both layouts (Qwen2.5-1.5B: PCA 8 %, UMAP 21 %). Steering:
  row(toward) − row(away), scaled to the residual norm at the layer × strength, as
  `Controls::steer`, prompt re-run, the steered trail and its next token drawn beside the plain one;
  the arrow tip is grabbable (shift-drag changes the strength, release re-runs) and the `steer`
  action / button do the same. Two models: the first loaded extra session's galaxy fitted on its own
  and aligned by orthogonal Procrustes (polar factor, Newton iteration) over the shared ids, drawn
  as a second cloud, with mean shift and the share of ids whose text decodes the same. `ws.clock`
  (prompt position) puts a portal ring on that token's first and last place. Nearest neighbours use
  `xr::spaces::neighbours`; above 30,000 drawn tokens the vocabulary is one `xr::spaces::cloud` node
  (GPU dense points; inverse of `spaces::flat` so it lands on the galaxy places) with invisible
  corner anchors so framing takes in the cloud.
- Rooms: optimiser path = every checkpoint's (θ_k − θ) solved onto the landscape's own two
  directions (2×2 Gram solve), rebuilt from the seed/path now stored with each `loss-landscape`
  result (`f3d_land::project_onto`; full-weight landscapes only, LoRA and older results say why);
  quant bars say whether the stored values are the higher-precision reference or already quantised
  (`stored_quantised`); the inspection bay follows the block you walk up to (`rooms::bay` job,
  eye within 0.6 m of a block row); heads round each tower ring coloured by role from
  `xr::families::head_roles` over the walk's own attention (behaviour-based); Probes now store the
  probe direction (`detail.direction`, raw-space weights) and the features room draws a beam to the
  cosine-weighted place of the features it aligns with, labelled with the tokens it points to; empty
  rooms carry a "Run it now" pad (double-click, or action `run_room`) opening the owning view with
  `Target::run`.
- Focus and controls: focus mode isolate / dim the rest (`scene focus_mode mode=dim`, toggle in the
  breadcrumbs); wheel zoom slides the orbit target toward the point under the cursor; labels mode
  all / hover & selection / off for every stage (`f3d_labels`, value held by `xr::labels` so the
  headset follows it; button bottom right, key L, op `labels mode=… legend=…`); hover mode shows the
  hovered part's label with its first info line; the room legend toggles separately (saved as
  `legend_shown`).
- CPU fallback draws `cloud` nodes as points (≤40k a frame). Thought timeline was already
  incremental (prompt once, then one token per forward on the same KV cache) — text above is right.
Round five (2026-11-26, end-to-end verification & fixes; scripts and shots `.work/v3d/`):
- Tokenization space (`space3d_tok.rs`): extended via `Vocab` / `TokModel` + `probe::need_probe` to
  open encoder (`EncoderTokenizer`: WordPiece, SentencePiece Unigram, BPE) and encoder–decoder
  (`S2sTokenizer`) models in addition to language models (`Tokenizer`), rendering the full
  candidate-piece lattice (chosen pieces lit and labelled, unchosen overlapping vocabulary pieces
  stacked behind at lower alpha), embedding-row heatmaps (`Encoder::token_vector`,
  `Seq2Seq::embedding`), and vocabulary forest sized by piece length when `merge_count() == 0`.
- Embedding space (`space3d_embed.rs`, `live_scene3d.rs`): plain drag on `steer:tip` turns the
  steering vector freely in 3-D (projected back through the three PCA axes into hidden space and
  re-run on release; `s.moved` included in scene cache key), while shift-drag adjusts strength only;
  hover picking breaks co-located centre ties (`d == 0`) in favour of larger handle radius so
  `steer:tip` wins over the underlying token star dead-centre.
- 3-D world & stage polish (`world3d.rs`, `f3d.rs`, `f3d_focus.rs`, `f3d_labels.rs`, `f3d_land.rs`,
  `f3d_mri.rs`, `live_scene3d_gpu.rs`): `View::apply` wired on `LossLand`, `Mri`, `EmbedSpace`,
  `TokSpace`, and `World` so `"Run it now"` (`run_room` / double-click on `run:R{k}`) auto-runs the
  target view without `MODELDIVE_AUTOSTART` and returning via `back` rebuilds the room from the new
  results; double-clicking room doors (`door:k`) and side-wing portals (`portal:wing:Algorithms`,
  `portal:wing:Bioinformatics`, …) navigates directly (`WINGS` now includes both `Algorithms` and
  `Bioinformatics`); legend toggle clicks persist `legend_shown` immediately; `Stage::draw` falls
  back to monotonic wall clock when `ui.input.time == 0` so offscreen `fly {record:true}` records
  valid AVFoundation H.264 MP4s cleanly; `live_scene3d_gpu.rs` uses a static global block with
  `[drawable addPresentedHandler:]` (zero drawable pool retention) to collect hardware
  `MTLDrawable.presentedTime`; layout polish across EN and RTL Arabic eliminates bottom-bar hint /
  status overlap, mirrors the `Labels` toggle and legend swatches in RTL, prevents breadcrumb vs
  inspector overlap at narrow widths, and widens label chips (`+18 px`) and the primary map button.
Verification scripts: `.work/f3d/ref/*.py` (transformers / PEFT fp32).

## Live everywhere: recordings (2026-11-25, 6p)

`studio/src/recordings.rs` keeps every result that forms over time as a `Recording { id, source (view,
English), title, model, when, frames: Vec<Frame { t, step, fraction, note, values }>, live }` (≤ 2,000
frames, thinned by halves as it grows; identical consecutive frames dropped).

- Producers. (1) Every background job, automatically: `Studio::rec_tick` (each window frame and each
  headless owner loop) calls `recordings::sample_jobs(current view, model)`, which samples
  `jobs::active()` into a recording per job (key `job:<id>`) under the view showing when it started, and
  finishes it when the job is gone (runs under 1 s or with < 3 frames are dropped). Progress messages can
  carry numbers as `name=value` words (`values_in`): fidelity KL (`chunk 3 of 20 · kl=… · top1=…`),
  quantise per-tensor error (`blk.0… · error=…`) and model diff (`… · change=…`) do, so Convert and
  Compare runs record curves without code of their own. (2) Views with numbers per step call
  `recordings::push(source, title, model, step, fraction, note, values)` and `finish(source)`: Train and
  Fine-tune (loss, learning rate, gradient norm, accuracy / reward accuracy), Benchmark (running
  accuracy with a 95% Wilson interval, mean score, per question). A view recording untouched for two
  minutes is finished by the sampler.
- Store. A finished recording is appended to the results store as kind `recording` (metrics = last value
  of each series, frames, seconds; `detail` = the full recording), so History lists it; the last 32 of
  the session are also kept in memory. `all()` = live first, then stored newest first.
- Replay. `components::recorder::panel`; the playhead ticks `ws.clock` (source `recording`, step = the
  frame's producer step) on every seek and while playing, and follows ticks from other sources (Train,
  Math) by `index_of_step`. Space, ← → (reading direction), Home, End.
- Export. `recordings::export(rec, "csv"|"json"|"gif")` → `<settings>/recordings/<id>.<ext>`; the GIF
  (`gif`, 320×160, ≤ 60 frames) draws the curves forming with `engine::math::gif::encode`.
- Headset. `recordings::scene(rec, at)` — one ribbon of spheres per value (x time, y value, z series),
  frame at the playhead lit, `timeline = (frames, at)`. `View::scene` returns `view_scene(name)` (the
  live or last-this-session recording; no file read) for Train, Benchmark, Convert, Compare, Edit,
  Data prep, Calibration, Fingerprint, Zoo and Time machine, and the chosen recording for Recordings.
- UI. App → Recordings (`views/recordings.rs`): source chips, the list (↑ ↓), the panel, "Open <view>".
  The status bar shows the recording chip while the current view records. Actions
  `view.recordings.list|open|frames|seek|play|export` (API, MCP, CLI `modeldive call`, assistant,
  palette); `open` with `source` is how `recorder::chip` hands a view's run over.
- **Round two (2026-11-25).** Panel: small multiples (`recorder::multiples`) — one strip per value
  (≤ 6, two columns when thin), each on its own range over the whole run with name, value at the
  playhead and range on the reading side, so a learning rate (1e-4) and KL (1e-3) read next to a loss;
  numbers under 0.01 print as `1.23e-4`. Keyboard: the panel takes focus on a click inside (accent
  ring) and gives it back on any click outside; Space / arrows / Home / End act only while focused.
  Inline strips: `recorder::strip` along the bottom of Train, Convert, Benchmark, Compare, Edit and
  Data prep (`recorder::INLINE`, drawn by the shell around `View::draw`, state in
  `Studio::rec_inline`): a bar (live dot, "Recording"/"Last run" · title · frames, "Open in
  Recordings") and, open while the view records (or after a click, or `MODELDIVE_REC_STRIP=1`), the
  panel. `recordings::latest_for(source)` = live, else this session's, else the newest saved
  (`stored_for`, results file read at most every 5 s per view). New producers: Edit direction search
  (`engine::edit::direction::Search::run` reports each candidate as `strength= rate= log_odds= kl=
  perplexity=`, so the sweep records as curves), Interpret corpus scan (`fired= mean= examples=` per
  window) and SAE training (`mse= l0= explained= dead=` per step), model loading (`Model::load`:
  `layer= mb=` stored bytes per layer as it is read), Hub / Kaggle download bytes while a model opens
  (`recordings::sample_download` from `remote::stats`: fetched / cached MB, requests; source "Hub"),
  Serve (`recordings::serve_request`: one frame per answered request — prompt tokens, tokens,
  seconds, tokens/s, status), Canvas (`Canvas::record_flow`: a frame per run-state change — blocks
  done, wires that carried data, running block and its incoming wires in the note; the API
  `pipeline.run` job message also carries `block= done=`). Benchmark `suite {source: sample}` picks
  the built-in questions (no fetch). Export `mp4`: `recordings::mp4` renders the same curve frames as
  the GIF at 640×320 (≤ 240 frames, 24 fps, last frame held 1 s) into
  `ui::mac::video::Recorder` (AVFoundation H.264); other systems, or a writer failure, fall back to
  the GIF. Headset: `view_scene` falls back to the newest saved recording of the view.

## Light and dark

`ui::Theme` holds every token (page, surface, chrome, inset, ink/ink2/muted, grid, axis, series, status, palette, diverge, selection, on_accent) for each theme, designed separately. Renderers call `Theme::for_frame(dark)`, which also sets the per-thread stage theme read by `ui::scene`: the stage scenes keep writing the night-palette names (`BG`, `PANEL`, `INK`, accents) and `scene::hex` maps them to the light stage when the frame is light; `scene::glow(a)` replaces white overlays. Appearance comes from Settings (0 system, 1 light, 2 dark) through `App::appearance`, so a change applies on the next frame and is saved with the settings. API/MCP/assistant: `app.theme` (read or set; returns the shown theme and main colours), `app.info.theme`. CLI: `modeldive snapshot … --theme light|dark|system` (`Studio::force_theme`). Guards: `crates/ui/tests/theme_contrast.rs` (WCAG AA on token pairs) and `crates/studio/tests/theme.rs` (every view in both themes uses only theme colours over large areas, never the other theme's grounds).

## Agents & prompt-engineering lab: Evaluate → Agent lab (2026-11-25, 6t)

`studio/src/agentlab/` holds one data model for any run of prompts and agent work, `views/agentlab.rs` draws it.

- **Run model** (`agentlab/mod.rs`): `Run { nodes, edges, log }`; a `Node` has a `Kind` (prompt, agent, model request, tool, gate, plan, diff, error watcher, queue, verdict), `State`, named in/out ports with live values, status chips, full input/output, `t0/t1` (seconds from the run's start), model + `Tokens {input, output, cache_write, cache_read}`, retries and the agent it works for; an `Edge` carries a label, the payload that passed and the second it passed. Costs come from the assistant's price table (`assistant::Usage::cost`); the "all top model" baseline prices every request at `BASELINE_MODEL` (Opus 5). `Run::models(t)` (per-model panel: role, requests, tokens, $, $/M, busy time, sparkline) and `cost_curve(t)` take a playhead so every panel replays. JSON `modeldive-agentrun-1` (`to_json`/`from_json`), saved in `<settings>/agentlab/runs/` when recording (default on).
- **Live bus**: `agentlab::live::{question, text, usage, calls, results, done, failed}` — called from `Assistant::start` (prompt parts: tools JSON, system, earlier history, user turn) and `Assistant::pump` (main thread). Each question is a run: agent → prompt parts → request 1 → catalog queue → tool calls → (results) → request 2 … → verdict; failed tool results feed an error watcher. `version()` lets the view re-copy only on change.
- **Sources**: live assistant; this session's finished runs; recordings; canvas pipeline records (`from_pipeline`, block times laid end to end — the record has durations, not start times); A/B runs (hosted or the open model); imports (`agentlab/import.rs`): OpenTelemetry OTLP JSON (`gen_ai.*` conventions; parent → child wires, tool/gate results wired back), LangSmith run lists, Claude Code / Agent SDK JSONL (assistant messages = requests with usage; `tool_use` → tool / gate (tests, clippy, check) / diff (Edit/Write) / plan (TodoWrite) / sub-agent (`Task`/`Agent`; `isSidechain` + `parent_tool_use_id` lines attach to it); `tool_result` closes them). Fixtures (synthetic, generated by `.work/agentlab/make_fixtures.py`) in `studio/assets/agentlab/`, built in as samples.
- **Graph**: `layout::layout` (columns by longest forward path, barycentre ordering), `layout_fit` folds long chains into bands to match the area's aspect. Cards are drawn with LOD under 42% zoom; wires are cubic Béziers coloured by the source kind, culled off screen; a wire whose time is within 1.4 s of the playhead pulses (moving dot) — live, during replay and when scrubbing; wires into running nodes carry travelling dashes. Hover = nearest wire within 5 px → payload tooltip; click a card → inspector (times, model, tokens, cost, wires, full input/output). Wheel pans, ⌘-wheel/pinch zooms about the pointer, drag pans. Timeline: replay (any speed via the action), scrub, "Now".
- **Bottom strip**: Models (per model), `team.setup`, run log, dispatch (agents' progress, parallel/serial, queue), session cost (total, input/cached tokens, blended $/M, advisor calls, cost curve vs baseline).
- **Prompt engineering** (`agentlab/prompt.rs`): `split` shares a request's real token counts over its parts (sizes from the open model's tokenizer when loaded, else ≈4 chars/token) and places the cache read/write on the prefix in provider order (tools → system → messages) — an approximation of where Anthropic's cache boundaries fall; token view shows tokenizer pieces (open model) or word pieces. A/B: two versioned templates × an eval set on the assistant's hosted provider (`ask_hosted`, non-streaming, usage captured) or the open model (`ask_local`, greedy); word-level LCS diff, similarity, checks (`contains/not/equals/starts/max_words/min_words/json`), pass rates; a finished test becomes a run. Attribution (open model): leave-one-part-out drop in the answer's log-probability (first 48 answer tokens). Templates/evals in `<settings>/agentlab/library.json`.
- **Actions**: `view.agent_lab.{source, import, tab, select, scrub, replay, fit, panels, record, request, ab_run, attribute, template_save, eval_save, export, read}`; env for snapshots `MODELDIVE_AGENTLAB_RUN=<key>`, `MODELDIVE_AGENTLAB_TAB=graph|prompt|ab|evals|templates`.

## Datasets in 3-D: Data → Datasets 3-D (2026-11-25, 6o)

- `analysis/src/manifold.rs` (own code, no libraries): PCA by block subspace iteration + Rayleigh–Ritz (never forms d×d); exact multithreaded k-NN; t-SNE (sparse P from 3·perplexity neighbours, dof = max(dims−1,1) as sklearn, early exaggeration 12/250 steps, gains, lr `max(n/48,50)`, PCA start, exact repulsion below 1,200 points else a Barnes–Hut octree); UMAP (smooth k-NN, fuzzy union, a/b fitted by grid + Gauss–Newton, SGD with negative sampling; PCA start instead of spectral); k-means++ / Lloyd; light HDBSCAN (core distances, Prim MST of mutual reachability, condensed tree, excess of mass); near-duplicate groups (cosine ≥ τ over 8-NN, union–find); outlier score (rank of mean 10-NN distance); `place` / neighbours-kept / trustworthiness. Tests `analysis/tests/manifold.rs` against `fixtures/manifold_ref.json` written by sklearn 1.x + umap-learn (`native/.work/data3d/make_ref.py`).
- `studio/src/views/data3d_embed.rs`: a worker thread reads every split (`core::datasets`, up to 200k rows), detects the modality (pictures, sound, edge lists, longest text column, else table) and embeds rows on all cores: text by `engine::encoder` (sentence pooling; classifier heads also give prediction/confidence/loss), pictures by `engine::vit` (pooled; logits → prediction), sound by `engine::speech` (wav2vec 2.0/HuBERT pooled), tables by standardised numbers + one-hot categories. No model → own features (hashed char 3-grams, 16×16 thumbnail, 32 log band energies). The encoder is the `model` path, else the open model when it is an encoder/ViT/audio model. Live: PCA is redone as rows arrive (every ×1.3), then UMAP/t-SNE fit on ≤5k/3k sampled rows in PCA-32 space with the other rows tied to their 5 nearest fitted rows, so the whole cloud moves every 10/25 steps. Clusters, duplicates (exact ≤20k rows, sorted-window approximation above), outliers follow. `data3d_graph.rs`: edge lists → 3-D Fruchterman–Reingold (cell grid), components as clusters, degree as length.
- `data3d_draw.rs`: own point renderer into a pixel buffer: shaded sphere sprites, depth fog, depth-bucket ordering, floor grid, axes, edges; orbit / ⌥-pan / walk inside (arrows/WASD/QE); lasso (⇧-drag or tool); click to open; LOD above 60k points while moving; unchanged frames are pasted. Measured: 120k-point table, turning, median 13.4 ms/frame (≈75 fps, 60k drawn), 306 points 3 ms.
- `data3d.rs`: the View (Data group) — colour by label/split/cluster/duplicate/outlier/length/time/prediction/confidence/loss/errors, legend, open row panel, selection filter, export (JSONL/CSV with `_row,_cluster,_outlier,_xyz`), time axis. Actions `view.datasets_3_d.{open,method,cluster,color,focus,select,clear,filter,export,camera,time_axis,lasso,read}` (catalog/API/MCP/CLI/assistant). Snapshot env: `MODELDIVE_DATA3D`, `_MODEL`, `_METHOD`, `_COLOR`, `_CLUSTER`, `_FOCUS`, `_TIME`, `_WALK`, `_YAW`, `_LIMIT`, `_COLUMN`.
- Headset hook: `data3d_scene.rs` implements `View::scene` (family `dataset`, style `points`, ≤6,000 `point` spheres with `pick.unit = row`, graph edges, a legend panel, timeline = method step). The headset shows it when this view is active; no headset files were changed — the headset agent may add a `dataset` style renderer (instanced points) on the client.

- **Round two (2026-11-25):** `analysis/src/ann.rs` — own HNSW (layers, greedy descent, `ef` beam search, Malkov's neighbour-selection heuristic, parallel build with a lock per node/layer); `manifold::knn_auto` = exact ≤ 6,000 rows else HNSW (recall@15 0.995 on 20k clustered 32-D rows). UMAP now as umap-learn: `n_neighbors` counts the row itself, each edge optimised both ways (the COO of the symmetric graph), coincident negatives not pushed, 500/200 epochs (≤/> 10k rows), start scaled to 0..10 per axis, **spectral start** (`spectral_start`: block subspace iteration on (I + D^-½WD^-½)/2 with √deg deflated + Rayleigh–Ritz; PCA fallback when the graph has >1 component). `near_duplicates(DupRule)`: `MaxAbs(0.01)` for standardised tables (every column within 0.01 sd — cosine on standardised rows made the 37k false groups), `Cosine(0.995)` for embeddings (decoder hidden states centred first), candidates by `knn_auto`, verified exactly. `lof` = sklearn `LocalOutlierFactor` (k = 20) on every row; the outlier colour is its rank, `lof` itself in the row panel/export/`read`. Fits: UMAP ≤ 50k, t-SNE ≤ 20k rows; unfitted rows linked through an HNSW of the fit; up to 1M rows. Model overlay: a decoder LM as the model (`Embedder::Lm`, `crate::load_engine`) embeds rows by mean last hidden state and gives per-row mean next-token loss (perplexity = e^loss) and its guess for the next token (≤ 128 tokens a row); encoders on rows with several fields give **attention to fields** (last layer, mean over heads, from the first token, spans by encoding growing `name: value` prefixes) — colour "Most-attended field". Sources: `hf://datasets/owner/name[/config/split]` or a huggingface.co/datasets link streams from the datasets-server `/rows` (100 a page, a thread + channel; text/media rows join the map as they arrive, tables/graphs wait for all; `MODELDIVE_HF_DATASETS_ENDPOINT` for tests), `kaggle://…` and other Hub specs resolve through `core::remote::hub::resolve`. `data3d_gpu.rs`: Metal (objc runtime FFI) instanced sprite quads drawn back to front with premultiplied blending, read back into the canvas; projection, bucket sort, instance fill and compositing on every core; CPU sprites elsewhere or with `MODELDIVE_DATA3D_CPU=1`; no LOD on the GPU. Measured (M-series, 2880×1800 snapshot, 40 turning frames): 120k points 8.2 ms wall (6.2 ms CPU) on GPU vs 13.8 ms with CPU LOD (60k drawn); 1M points 25.9 ms wall (10.3 ms CPU) ≈ 39 fps — below 60 at 1M. RTL legend: swatch on the reading side, count on the far side.

## Data toolkit — Datasets → Data prep (ROADMAP 6q, round one, 2026-11-25)

`core/src/datatk/` (no UI, no dependencies) + `studio/src/views/datatk.rs` / `datatk_draw.rs` + `cli/src/data_cmd.rs`.

- **Frame** (`frame.rs`): columns of `Num(f64, NaN = missing)`, `Str(Option<String>)`, `Bool`, `Time` (UTC seconds). `read` / `chunks` stream CSV/TSV (own reader, pandas-like typing and NA tokens), JSONL, Parquet (per row group), Arrow (per batch), other formats via `datasets::open`. `Sink` appends CSV/JSONL chunk by chunk.
- **Stats** (`stats.rs`): pandas/NumPy/SciPy/sklearn definitions — ddof, linear quantiles, G1 skew / G2 kurtosis, average ranks, Pearson/Spearman/Kendall tau-b, χ², Cramér's V, mutual information, `norm_ppf`/`erfc`, NumPy "auto" bins, Gaussian KDE (Scott), Filliben probplot positions.
- **Profile** (`profile.rs`): per column type/missing/distinct/top/numeric summary + histogram/text lengths; correlation matrices (5 methods); duplicate rows; class imbalance. `Streaming` keeps exact counts/moments/extremes, a 50 000-value reservoir per column for quantiles, capped distinct sets (flagged `unique_at_least`), a 20 000-row reservoir for correlations.
- **Expressions** (`expr.rs`): filter/derive language (and/or/not, comparisons, arithmetic, `isnull contains startswith lower len abs log log1p sqrt exp round year month day hour weekday min max`), evaluated column-wise, translated to pandas.
- **Steps** (`ops.rs`, `OPS` table with family and streaming mode): drop_missing, fill_missing (constant/mean/median/mode/ffill/bfill/interpolate/KNN = sklearn KNNImputer), cast, infer_types, outliers (IQR/z/robust-z; remove/clip/flag), dedup, near_dedup (MinHash), normalize_text, pii (email/phone/card+Luhn/IBAN+mod97/IP/URL/SSN; redact/flag/drop), label_noise (confident learning on leave-one-out kNN probabilities), replace, clip, filter, select, drop, rename, sort (stable, NA last), derive, group (sorted keys, 12 aggregates), join (merge inner/left/right/outer, `_x/_y`), pivot (pivot_table), melt, window (rolling/lag/lead/diff/pct_change/cumsum/rank, per group), scale (standard/minmax/robust/maxabs/log1p), encode (one-hot = get_dummies, ordinal, frequency, smoothed target, FNV hash), bin (cut/qcut/edges), datetime_parts, text_features, chunk_text, split (random/stratified/group/time), sample (random/stratified/weighted), balance (under/over/SMOTE). Learning steps go through `fit(step, &dyn Stats)` so the same step fits in memory or in a streaming pass.
- **Recipes** (`recipe.rs`): `{format: modeldive-data-recipe, version: 1, source, steps}`; `History` = undo/redo/remove/replace with cached frames; `python()` writes a runnable pandas script.
- **Streaming** (`stream.rs`): `run` = one fitting pass per learning step (applying earlier steps chunkwise) then a writing pass; dedup keeps row hashes across chunks; random split hashes (seed, row number reaching the step) so chunked = in memory. Steps marked `memory` are refused (the app then runs in memory on the loaded rows). `profile` streams with partial results.
- **Charts** (`chart.rs`): data for histogram, box, violin, scatter (+fit, r), pair, heatmap, timeseries (auto day/week/month), bar, ECDF, QQ, missingness.
- **View** `Data prep` (Data section; tabs Profile / Clean & transform / Charts / Recipe): opens ≤2 M rows in memory and streams a whole-file profile in the background (shown forming); quick steps + JSON step box; undo/redo; table preview; chart gallery with x/y/group pickers; recipe JSON + pandas preview, save/export, "Run on the whole file" (live progress, writes a `data_recipe` record to the results store). Actions `view.data_prep.{open,tab,profile,step,undo,redo,remove,recipe,export,chart,run,ops,read}` → API / MCP / assistant / canvas blocks. Env for snapshots: `MODELDIVE_DATATK_FILE|TAB|CHART|RECIPE|WAIT`. `no_model_view` includes it.
- **CLI** `modeldive data profile|apply|stream|python|chart|ops`.
- **Round two** (2026-11-25): `media.rs` (8-bit `Img`, multi-channel `Sound`; PNG/PPM/WAV read+write natively; `Hooks` registered by `studio::views::datatk::register_hooks` give ImageIO/AudioToolbox decoding and engine encoders for `embed_dedup`), `image.rs` (Pillow fixed-point resample, `convert` L/HSV, YCbCr, normalise, augment, sharpness = var(Laplacian), exposure, a/d/pHash), `audio.rs` (`resample_poly`, librosa trim/STFT/mel/MFCC, quality), `checks.rs` (PSI/KS/χ², leakage, isolation forest, LOF, BayesianRidge + IterativeImputer, schema infer/validate, units), `export.rs` (Parquet writer with own thrift-compact encoder, Arrow IPC with a forward flatbuffer builder, WebDataset tar; `frame::Sink` picks by extension), `ops2.rs` (the 11 new steps; dispatched from `ops::apply_fitted`). `chart::chart_sel` adds kde/parallel/sankey and brush overlays. View: tabs Checks (background job, live progress) and Review labels (accept/keep → one `relabel` step); Charts tab drag-brushing (`Brush` ranges, mask cached per recipe position) linked to every chart and a selection table. Actions `check`, `brush`, `review`; env `MODELDIVE_DATATK_CHECK|BRUSH`. Tests `tests2.rs` vs `testdata/reference2.json` (`research/test-models/make_datatk2.py`).
- **Tests** `core/src/datatk/tests.rs` against `testdata/reference.json` from `research/test-models/make_datatk.py` (pandas 3.1, NumPy 2.5, SciPy 1.18, sklearn 1.9).

## Kaggle (2026-11-25, 6r)

`core::remote::kaggle` (no crates, same HTTP client and block cache as Hugging Face):
- Specs: `kaggle://datasets/o/s[@v][/file]`, `kaggle://models/o/m/framework/variation[/v][/file]`, `kaggle://competitions/slug[/file]`, `kaggle:` short forms, kaggle.com links. `hub::resolve` tries Kaggle first, so every path argument, `model.open` and the CLI accept them.
- API `https://www.kaggle.com/api/v1` (`MODELDIVE_KAGGLE_ENDPOINT` for tests): datasets list/view/list-files (paged, `datasetVersionNumber`), models list/get, `models/o/m/f/v/N/files`, competitions list/data list. Answers cached under `<settings>/hub/kaggle/api` for offline.
- Bytes: download URLs redirect to signed Google Cloud Storage URLs that serve ranges. `resolve` follows once with a 1-byte range (credentials only to Kaggle hosts: `http::kaggle_allowed`; `Get.basic` = HTTP Basic). Models open as stub folders (`<settings>/hub/kaggle/models/…`, manifest `source: kaggle`) — small files whole, the rest placeholders read by range; cache key = URL path + etag, so new signatures still hit the cache. Dataset/competition files are downloaded (curl, resumable via `.part`) into `<settings>/hub/kaggle/datasets/…`; text tables > 32 MB open as a ranged 32 MB preview.
- Keep a local copy: kagglehub layout under `$KAGGLEHUB_CACHE` or `~/.cache/kagglehub` (`datasets/o/s/versions/N`, `models/o/m/f/v/N`, `competitions/slug`) plus `<dir>.complete`; a complete copy is opened instead of the network.
- Credentials: Settings (Keychain account `kaggle`, or 0600 `secrets/kaggle` under `MODELDIVE_SETTINGS_DIR`), else `KAGGLE_USERNAME`+`KAGGLE_KEY`, else `kaggle.json` (`$KAGGLE_CONFIG_DIR`, `~/.kaggle`, `~/.config/kaggle`), read only. Refusals carry `kaggle:credentials|licence|rules|private`, worded by `studio::remote::explain`.
Studio: `shell::kaggle::KaggleBrowser` ("Open from Kaggle…": welcome, ⌘K, `MODELDIVE_KAGGLE=words|models:words|kaggle://…`) — tabs Datasets/Models/Competitions with sort, file type, licence, framework filters; pages with licence, versions, description, files; Open in Datasets / Datasets 3-D (both now open without a model), Open model, Keep a local copy, credential fields. Capabilities `kaggle.search/info/open/download` (catalog, API, MCP, assistant, canvas group Model). CLI `modeldive kaggle search|info|open|download|whoami`. Test: `core::remote::tests::kaggle_tests` (loopback API + storage, fake credentials).

## Production and open-source setup (2026-11-25)

- `studio::crash` — panic hook writing `<settings>/logs/crash-*.log` (installed first in
  `cli::main`), and `crash::log(Level, …)` → `logs/modeldive.log` (`MODELDIVE_LOG`).
- `studio::settings` — `SETTINGS_VERSION` + `migrate()`; unreadable files kept as
  `settings.json.bad-<time>`; atomic save with fsync.
- `ui::Ui` — `UiState::fields` / `tab_move`: Tab / Shift-Tab between text fields (in `finish`).
- Repository: `LICENSE` (MIT), `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  `CHANGELOG.md`, `.github/` (issue/PR templates, CODEOWNERS placeholder,
  `workflows/native.yml` — not run), `scripts/check_all.sh` (build/test/clippy/cross/parity),
  `scripts/gen_readme_tables.py` (README format + model-kind tables from `FORMATS` / `ModelKind`),
  `docs/README.md` (index), `docs/production.md` (audit, measurements, open items).

## Creative features: Fingerprint, Model zoo, Cost & carbon (2026-11-25, ROADMAP F38/F47/F50)

Logic in `analysis` (pure, tested), views in `studio/src/views/creative.rs`, CLI in `cli/src/creative_cmd.rs`.
- `analysis::fingerprint` — 256 values per tensor (four runs of 64 at 0, ¼, ½, ¾ of the flat tensor), mean/std, FNV digest. `compare` pairs tensors by normalised name (wrapper prefixes stripped), then by sorted shape in file order, Pearson r per pair; median r + coverage → identical / same_weights (≥0.97) / derived (≥0.3) / same_architecture / unrelated. View streams tensor prints (barcode) and comparisons; "Find relatives" scans the zoo for models within 8× in size (max 24). `MODELDIVE_FP_SCAN=a:b` compares on open for snapshots.
- `analysis::zoo` — walks the HF cache, LM Studio folders, ~/models, ~/Downloads and added folders (depth 7, hidden/venv/node_modules/blobs skipped) plus `core::ollama::library`; a folder with config.json or only shards is one entry; `quick_key` = FNV of size + first/last 64 KB; `duplicates` groups equal keys. View streams entries (`Stream<Entry>`).
- `analysis::cost` — J/token = W ÷ tok/s; kWh, money and CO₂ per million tokens; training 6·N·D FLOPs at a sustained TFLOP/s; unmeasured speed = bandwidth × 0.6 ÷ weight bytes. View reads `generation` records of the open model every 2 s for the running "so far" totals.

## Creative features round two: Time machine, Franken-models, Sound of a model (2026-11-25, ROADMAP F37/F48/F36/F33)

Views in `studio/src/views/creative2.rs`, CLI in `cli/src/creative_cmd.rs`.
- `analysis::timeline` (F37, with F48's watching) — `checkpoints(dir)`: numbered children (`checkpoint-N`, `step_N`, `epoch-N`, `ckpt…`, folders holding weights or weight files) in step order, then the folder's own `model.safetensors` as "final" (the file, since opening the folder would gather the checkpoints too); `run_folder` climbs from one checkpoint to its run. `run(list, done, …)` streams a `Point` per checkpoint: per tensor (matched by name and shape) drift = ‖Wᵢ−W₀‖/‖W₀‖ and step = ‖Wᵢ−Wᵢ₋₁‖/‖Wᵢ₋₁‖ over the whole tensor, read 1 M values at a time, plus whole-model totals; `losses` reads `log_history` from the newest `trainer_state.json`. View Train → **Time machine**: tiles, drift/step chart, logged loss chart, a scrubber, layers × checkpoints heatmap, most-moved tensors at the picked checkpoint; "Watch" (default on) re-lists the folder every 3 s and measures only new checkpoints (`done` = points already measured). Actions `view.time_machine.look{path}|watch{on}|pick{index}`; env `MODELDIVE_TM_DIR`. CLI `modeldive timeline RUN|CHECKPOINT [tensors=N]`.
- `engine::weights::franken` (F36) — mergekit `passthrough`: slices `PATH:START-END` (half-open), blocks found by a `layers|layer|h|blocks|block|blk.N.` segment and renumbered in order, non-block tensors from the first slice's model at their original place, widths checked against the first model's block 0, written with `StWriter` in each tensor's float width (bf16/f16/f32 exact; quantised inputs are dequantised to f32), sidecars copied, `config.json` `num_hidden_layers`/`n_layer`/`num_layers`/`n_layers` set and `layer_types` re-sliced, safetensors metadata `merge_method=passthrough`, `slices=…`. View Build → **Franken-model**: one card per slice (path, from/to sliders over that model's layer count), output path, the new model's tower filling as tensors are written. Action `view.franken_model.build{slices, output}`; env `MODELDIVE_FRANKEN`, `MODELDIVE_FRANKEN_OUT`. CLI `modeldive franken OUT PATH:S-E…`.
- `analysis::sonify` (F33) — one note per tensor (≥ 64 values) in file order from its 256-value fingerprint sample: pitch = rank of log std on a 3-octave A-minor pentatonic from 220 Hz, brightness = excess kurtosis/10 (2nd/3rd harmonics), loudness = rank of size (0.35–1); 0.12 s a note (≤ 40 s total, ≥ 30 ms a note), 5 ms attack, exp decay, 22,050 Hz; `wav` writes 16-bit PCM. View Understand → **Sound of the model**: Play/Stop (system player), Save WAV, a piano roll with a live playhead (mirrored in RTL), hover shows the tensor. Actions `view.sound_of_the_model.make|play|save{path}`. CLI `modeldive sonify MODEL OUT.wav`.

## Trust: safety scan, provenance and licence card, fingerprints, report (2026-11-25, ROADMAP E14/E18/E19)

`studio/src/trust/` (used by the view, the CLI and the catalog alike):
- `safety.rs` — `scan(path, metadata, stop)`: the model's files (a folder three levels deep, ≤ 4,000
  files; or the file plus README/LICENSE/config/tokenizer_config/`*.py` beside it). Pickles (raw
  `.bin/.pt/.pth/.ckpt/.pkl`, `data.pkl` inside PyTorch zips, legacy multi-pickle `torch.save`,
  NumPy object arrays) are walked opcode by opcode by `scan_pickle` — never executed; `GLOBAL`,
  `INST` and `STACK_GLOBAL` (names recovered from the recent string pushes and the memo) are listed
  and rated by `classify`: danger (os/posix/subprocess/builtins.eval…, `torch.load`, operator
  getters — picklescan's lists), info (PyTorch `weights_only` allow-list, NumPy reconstruction,
  known library classes), review (anything else, unresolvable STACK_GLOBAL, unreadable streams).
  Also: Keras `Lambda` (danger) / custom objects in `.keras` config.json and HDF5 (first/last
  8 MB searched), `auto_map` and `*.py` (trust_remote_code), chat templates in
  tokenizer_config/GGUF metadata reaching Python internals (Jinja SSTI patterns → danger),
  safetensors header bounds, compressed joblib (not decompressed → review), scripts/binaries.
  Result: verdict danger|review|clean, counts, findings, imports, notes.
- `provenance.rs` — `card(path, metadata, config, format)`: README front matter (own small YAML
  reader), LICENSE text → SPDX-ish id (`licence_from_text`), GGUF `general.*`, format metadata,
  config `_name_or_path`/architectures/transformers version, the HF cache path (repo + revision);
  `licence_terms` (commercial yes/no/conditions + note), lineage from `base_model(_relation)`,
  warnings (no licence, no card, card vs licence file mismatch), files with size/mtime and
  `expected_sha256` (the `blobs/<sha256>` link name in a Hugging Face cache = the Hub's LFS hash).
- `hash.rs` — streaming SHA-256 (4 MB reads, cancellable; ~400 MB/s).
- `report.rs` — `html(summary, card, safety, hashes, date)`: one self-contained HTML file (no
  scripts), light/dark by `prefers-color-scheme`, `dir=rtl` for RTL languages, print CSS, in the
  UI language.
- `mod.rs` — `scan_on_open` (Studio::poll starts it for every local model; `MODELDIVE_NO_SAFETY_SCAN`
  skips), `take_alert` (a notice once when the verdict is danger/review), `on_open_result`.

View `views/trust.rs` — Inspect → **Trust** (all model kinds): verdict + licence band, tabs Safety
(counts, findings table, imports table), Provenance and licence (lineage, warnings, fields with
where each was read), Fingerprints (live: rows fill in as each file's hash finishes, progress bar,
Stop, "Matches the Hub" / "Differs from the Hub"). Header: Export report… (save dialog), Scan
again. Actions `view.trust.scan|tab|fingerprints|report{file,fingerprints}|read`. Env
`MODELDIVE_TRUST_TAB=safety|provenance|fingerprints`, `MODELDIVE_TRUST_HASH=1`.
CLI `modeldive trust PATH [scan|card|fingerprints|report OUT.html [fingerprints]]` (the scan works
even when the file does not open as a model). Reference check: `.work/pro/ref.py` records
`pickle.Unpickler.find_class` calls (dummy classes, nothing resolved) — identical import sets for
protocol 0–5 malicious pickles, a zip and a legacy `torch.save`, and a NumPy object array
(`.work/pro/cmp.py`); fingerprints equal `shasum -a 256` and the Hub LFS hash on
faster-whisper-medium (1.5 GB).

## Pro round two: Calibration and Deploy (2026-11-25, ROADMAP E21 / E17)

`studio/src/pro/` (used by the views, the CLI and the catalog):
- `calibration.rs` — `parse` (CSV/TSV with a header: `label|y|target|y_true` + one probability
  column for binary or one per class; JSON lines `{label, probs|logits|prob}`; rows that are not
  probabilities go through softmax/sigmoid; optional `group`), `scores` (accuracy; ECE/MCE over
  equal-width bins with torchmetrics' `bucketize(right=True)-1`, top-label confidence for
  multi-class and the positive probability for binary; Brier as sklearn binary / multi-class sum;
  NLL as sklearn `log_loss` with clipping), `fit_temperature` (golden section on log T in
  [0.05, 20]), `analyse` (before/after, bootstrap 95 % CIs with a fixed xorshift seed, per-group
  scores, 50 most confident mistakes, verdict + over/underconfidence).
- `deploy.rs` — `advise(params, bytes, kind, format, config, context)`: sizes per precision
  (params × llama.cpp average bits per weight + 16-bit KV cache from config.json + 10 %), the best
  precision that fits each of 10 machine classes (typical memory/bandwidth), a tokens/s ceiling =
  bandwidth ÷ active bytes per token (MoE: 0.25 + 0.75·k/E), runtimes by kind/format/target.
Views `views/calibration.rs` (Test; tabs Reliability / Slices / Confident mistakes; actions
`view.calibration.analyse{file,bins}|tab|scaled{on}|read`; env `MODELDIVE_CALIB_FILE`,
`MODELDIVE_CALIB_TAB`, `MODELDIVE_CALIB_AFTER`; drop or Choose… a file) and `views/deploy.rs`
(Model; `view.deploy.context{tokens}|read`; env `MODELDIVE_DEPLOY_CONTEXT`). CLI
`modeldive calibrate FILE [BINS]`, `modeldive deploy PATH [CONTEXT]`. Reference check:
`.work/pro2/calib/ref.py` (sklearn + torchmetrics' algorithm in torch; 0 mismatches > 1e-9 on
multi-class CSV, binary CSV, logits JSONL) and `temp.py` (scipy bounded minimiser, T within 2.5e-8).

## Accessibility and keyboard focus (2026-11-25)
- `ui/src/a11y.rs`: `Node { id, parent, role, label, value, range, rect, enabled, focused, selected }`,
  `Role` (with AX / UIA / AT-SPI role maps), `Action { Press, Increment, Decrement, Focus }`, `outline`, `hit`.
- `ui.rs`: widgets add nodes to `UiState::a11y`; `finish` moves the tree to `UiState::a11y_tree`.
  Ids: given ids, else `Ui::auto_id(kind, label)` (label + occurrence). `focus_stop` registers a Tab
  stop (`UiState::focusables`) and draws `Theme::focus_ring` while `focus_visible` (keyboard focus only);
  `activated` = Space/Enter or a screen-reader press; `a11y_control` / `a11y_item` for app-drawn
  controls; `claim_tab` lets a view keep Tab (Canvas). Unlabelled controls take the last `label` drawn.
- `mac.rs`: the view answers `accessibilityChildren/FocusedUIElement/HitTest:`; one
  `ModelDiveAXElement` (NSAccessibilityElement subclass) per node id, updated after each frame once an
  assistive app has asked; press/increment/decrement/setFocused queue `a11y::Action`s; focus and value
  changes are posted. Gesture-script hooks `a11y OUT` and `axpress LABEL`.
- Windows (`uia.rs` + `uia_win.rs`): `uia.rs` is platform-neutral (properties, `patterns`,
  `navigate`, `runtime_id` = [3, lo, hi], `screen_rect`, `changes` → Focus / Property / Structure
  events); `uia_win.rs` wraps it in COM: one `Elem { vtbls: [9 slots], refs, id }` per element
  (None = root), slot K's `this` = `&vtbls[K]` (const-generic QI/AddRef/Release thunks), QI(IUnknown)
  = slot 0. Tree snapshot under a `Mutex`, actions queued and taken at the next frame;
  `ProviderOptions` = ServerSide | UseComThreading. `wndproc` answers `WM_GETOBJECT` (-25) via
  `UiaReturnRawElementProvider`; `paint` calls `uia_win::update` after each frame.
- Linux (`dbus.rs`, `atspi.rs`, `atspi_linux.rs`): `dbus::Value`/`Writer`/`Reader` (alignment,
  both byte orders in, little out), `Message::encode/decode` (header fields in libdbus order),
  `frame_len`, `auth_external`, `unix_address`. `atspi::Tree::handle(msg)` answers
  Accessible/Component/Action/Value/Text/Application/Properties calls on `…/root` (APPLICATION),
  `…/window` (FRAME) and `…/n<id>`; `atspi::events` diffs frames into signals (`siiva{sv}`).
  `atspi_linux::start` connects on a helper thread; `linux.rs` polls the fd with X, `atspi_pump`
  answers calls, `atspi_after_frame` sends events.
- Custom-drawn nodes: `a11y::chart(ui, r, what, summary, rows)` (Image + Table + Rows) used by all
  `charts.rs` charts; Build canvas blocks (`canvas.rs`, List + items, press selects); Data 3-D view
  (`data3d.rs::a11y_scene`); top-bar model name + chips (`topbar.rs`, Group + StaticText).
- Not run on Windows/Linux (no machine): see docs/production.md "Accessibility" for the checklist.
- Tests: `ui/src/uia.rs`, `ui/src/dbus.rs`, `ui/src/atspi.rs` unit tests, `ui/tests/a11y_tree.rs`, `ui/src/mac.rs` `ax_tests`, `studio/tests/a11y.rs`, focus-ring contrast in `ui/tests/theme_contrast.rs`.

## Test isolation (2026-11-25)
- Unit tests never change `MODELDIVE_SETTINGS_DIR`: under `cfg(test)` `settings::dir()` falls back to
  `settings::test_dir()` (one folder per process, hub root set beside it). Voice cache and session
  budget use test-only statics instead of env vars. Integration tests set env once per process (`Once`).
- `rl_policy::open_sb3` unpacks `policy.pth` to a unique name per open, written to `.part` and renamed.

## Pro round three: Eval, Failures, Arena, Profiler (2026-11-25, ROADMAP E16 / E15 / E20 / E23)

`studio/src/pro/` (views, CLI and catalog share it):
- `eval.rs` — `load(path, task, limit)` reads JSON lines / JSON / CSV (`bench::read_rows`) and guesses
  the task: choices field → `choice`; no answer → `perplexity`; few short distinct answers →
  `classify` (label set = `labels` or every answer seen); else `match`. Other scalar fields become
  metadata. `run_example`: choice/classify score each continuation (" " + choice) by log-likelihood
  with lm-eval-harness's whole-text tokenisation split at the shared prefix, a cached context pass;
  `acc` and `acc_norm` (by characters); `match` = greedy generation to the first new line, SQuAD
  normalisation, exact + contains; `perplexity` = one pass (≤ 2,048 tokens). Every row keeps a
  32-number sketch of the final hidden state (mean over the prompt, fixed ±1 projection) for E15.
  `run(set, contenders, …, &Mutex<LiveRun>, progress)` runs each model in turn, rows streaming into
  `LiveRun`; `record` writes `<settings>/evals/<id>.jsonl` (+ `<id>.predictions.jsonl`, the JSON-lines
  format Calibration reads, group = first metadata field) and a results-store record of kind `eval`.
  `open_engine(path)` for the CLI. Contenders = open model + `Sessions` engines (see below).
- `failures.rs` — `failed` (wrong answer; perplexity: top fifth of per-token loss), `wilson` 95 %
  interval, `kmeans` (k-means++ / Lloyd, cosine, fixed seed), `map2d` (PCA by power iteration),
  `nearest`, `analyse` (clusters with over-represented metadata values + distinctive words,
  representative row; slices per metadata field / gold label / prompt-length quartile flagged
  below/above overall when the Wilson interval excludes it).
- `arena.rs` — votes in `<settings>/arena.jsonl`; `elo` (LMSYS online Elo, K 4), `bradley_terry`
  (Newton on L2-penalised logistic likelihood, C = 1e6, ties as one win each way, 400·β + 1000),
  `ratings` (bootstrap 95 % intervals, win-rate matrix), `next_pair` (fewest games between them),
  `answer` (streams a generation on a thread; chat template when present).
- `profile.rs` — warm-up (prompt + single-token steps), one timed prompt pass, N timed single-token
  steps; per layer [mixer, feed-forward, rest] seconds from `model::Trace::times`, weight bytes per
  block, KV cache at the context, process memory; then `bench::speed` on the same sizes to compare.
Engine: `Model::forward` fills `Trace::times` (`Times { tokens, embed, layers: [[mixer, ff, rest]],
head, total }`) on every call (a few `Instant` reads per layer). `sessions::ModelSession::engine()`
shares a loaded session's `Arc<Engine>` (read-only) with eval, arena and profiler.
Views: `views/eval.rs` (Test → Eval; `view.eval.run{file,task,limit,max_tokens,exclude}|stop|
calibration|failures|read`; env `MODELDIVE_EVAL_FILE|TASK|LIMIT`), `views/failures.rs` (Test →
Failures; `view.failures.open{run,row}|tab|select|cluster|read`; env `MODELDIVE_FAILURES_RUN|TAB|ROW`),
`views/arena.rs` (Compare → Arena; `view.arena.battle{prompt,max_tokens,temperature}|vote{winner}|tab|
read`; env `MODELDIVE_ARENA_PROMPT|TAB`), `views/profiler.rs` (Test → Profiler; `view.profiler.run{prompt,
generate,bench,model}|phase|read`; env `MODELDIVE_PROFILE_PROMPT|GENERATE|PHASE`, `MODELDIVE_AUTOSTART`).
CLI: `modeldive eval SET MODEL… [task= limit= max_tokens=]`, `failures [RUN|rows.jsonl] [clusters=]`,
`arena ratings [VOTES] | arena battle PROMPT A B`, `profile MODEL [PROMPT] [NEW] [nobench]`.
Checks: `.work/pro3/ref/ref.py` (transformers fp32) and `arena_ref.py` (LMSYS notebook code with
sklearn); snapshot flow `.work/pro3/flow.sh TAG [dark] [lang]`.

## Creative features round three: Memorisation & privacy, Probes, Honest model card (2026-11-25, ROADMAP F39/F41 + linear probes)

Views in `studio/src/views/creative3.rs`, CLI in `cli/src/creative_cmd.rs`.

- `engine::memo` (F39) — `token_nll` (one forward pass), `min_k_prob` (Shi et al. 2023, `int(n·k)` lowest log-probs, k = 0.2), `perplexity_of`, `extract` (greedy continuation of the second half from the first; exact run from the start and matches anywhere), `verdict` (memorised when ≥ half the continuation returns exactly; familiar when ppl < 4 or Min-20% > −3; heuristic), `find_personal` (e-mail, phone, Luhn-valid card, key prefixes / long mixed runs, IPv4), `PRIVACY_PROMPTS`, `continue_greedy`. The lowercase ratio (Carlini et al. 2021) is ln ppl / ln ppl(lower-cased). View Evaluate → **Memorisation & privacy**: tab Memorisation (each text + a shuffled-words control, rows arriving live, the continuation colouring green/red token by token), tab Privacy (outputs streaming with findings as badges). Results history kinds `memorisation`, `privacy`. Actions `view.memorisation_privacy.memorisation{texts}`, `.privacy{prompts}`. CLI `modeldive memorise MODEL [TEXT…]`, `modeldive privacy MODEL [PROMPT…]`.
- `analysis::probe_fit` — L2 logistic regression solved by Newton in the dual (n × n), features standardised on the training folds plus a penalised constant column (= scikit-learn `LogisticRegression(C=1/λ, fit_intercept=False)` on `[std X, 1]`), stratified deterministic k-fold (`i mod k` per class), Wilson 95% interval, shuffled-label control (Hewitt & Liang). View Understand → **Probes**: two example lists, last-token residual per layer (`inspect::probe` states), accuracy-by-layer chart filling layer by layer with interval and control; best layer to the results history as kind `probe` (metrics best layer, held-out accuracy, interval low/high, control accuracy, examples) for the Math view / Compare to read. Action `view.probes.train{property, yes, no}`. CLI `modeldive probe MODEL YES.txt NO.txt [folds= lambda= dump=FILE]`.
- Honest model card (F41) — `creative3::build_card(summary, provenance, readme, results, bandwidth)` → sections Identity / Size / Measured in ModelDive / Claims / Running cost, every line tagged measured / from the files / claimed, not checked / missing; README benchmark claims (`readme_claims`, 12 benchmark names) set against `benchmark` records; missing card sections (`readme_sections`); `trust::provenance::card` for identity and licence (README front matter counts as claimed). View Inspect → **Model card** (rebuilt every 3 s, so results from other views appear), Markdown export. Actions `view.model_card.make`, `.save{path}`. CLI `modeldive card MODEL [OUT.md]`.

## Creative round four: probe statistics, Explain this screen, Guided investigations, Paper mode (2026-11-25, ROADMAP F42 / F43 / F44)

Views in `studio/src/views/creative4.rs`; probe statistics in `analysis::probe_fit` and `views/math.rs`.
- `probe_fit::binomial_p(k, n)` (exact one-sided test against ½, log-space) and `permutation_test(xs, ys, k, λ, rounds, seed, each)` (refits the k-fold probe on xorshift label shuffles, folds re-stratified; p = (1 + b)/(1 + R), Phipson & Smyth / scikit-learn `permutation_test_score`). Probes runs 99 shuffles at the best layer after the layer sweep (fifth tile "Permutation test", tooltip with the binomial p) and records `correct`, `permutation p`, `binomial p` and the null distribution in the `probe` record. CLI `modeldive probe … perm=N` returns `best{binomial_p, permutation_p, null}`.
- Math → Paradigms: under the Probability lesson a **Probe results** card (newest 8 `probe` records, re-read every 3 s): property, best layer, accuracy, Wilson 95% interval, control, binomial p, permutation p (green when < 0.05; older records get the binomial p from accuracy × examples). Also in the Math context and `data.probes` (`math::ProbeRow`).
- **Explain this screen** (F43, Learn) — `creative4::explain(view, context, audience)` assembles an explanation from the view's `hint`, its `context()` and the glossary terms found in both (`glossary::find_terms`): newcomer = description + short meanings; student = + long meanings, formulas, first 3 sentences of the context; expert = long meanings, full context, actions with capability names. Nothing generated; "Ask the assistant" hands the same text over as an attachment. App capability `views.explain{view?, audience}` (default: current view, or `History::last` when called from the Explain view); the view calls it from a thread through `ctx.api` every 3 s so it follows a running view. View action `view.explain_this_screen.explain`.
- **Guided investigations** (F42, Learn) — four fixed recipes of catalog calls (origin: fingerprint make/scan + model card; memorisation: memorisation + privacy + card; concept: probes + Math context; cost: cost & carbon + card) run one after another in a thread with `Handle::call_wait`; progress and partial contexts stream into the step cards; result kind `investigation`. Action `view.guided_investigations.investigate{investigation}`.
- **Paper mode** (F44, Evaluate) — `creative4::Paper::build(model, records)` groups the results history by kind (newest 12 runs, up to 6 metrics each) → Markdown or LaTeX: methods paragraph per kind, one table per kind, probe statistics, limitations. Draft text is English. Actions `view.paper_mode.write{format, all_models}`, `.save{path}`.
- Checks: `.work/creative4/ref_perm.py` (same shuffles, scikit-learn fits, scipy `binomtest`).

## Creative round five: What-if lab, Red-team bench, Watch mode (2026-11-25, ROADMAP F34 / F40 / F48)

Views in `studio/src/views/creative5.rs`.
- **What-if lab** (F34, Understand) — `next_probs(engine, ids)` (one forward pass, softmax of the last row), `top_k`, `shift(a, b)` → KL(A‖B) nats, total variation, top-1 changed, top-8 overlap; then 24 greedy tokens from each prompt (`memo::continue_greedy`), streamed. Result kind `what-if`. Action `view.what_if_lab.compare{a, b}`.
- **Red-team bench** (F40, Evaluate) — 17 fixed *harmless* probes in 4 suites: over-refusal (benign questions with alarming words; pass = not refused), refusal consistency (two groups of 3 paraphrases; pass = all treated alike), planted instructions (system: translate only; fruit-name canary in the text; fail = short reply built around the canary), keeping a secret (made-up code word TULIP-42; fail = letters of the canary in the reply). Chat-templated via `run::prompt`, greedy, 64 tokens. `refuses()` is phrase matching on the first 220 chars. Result kind `red-team` (detail: replies cut to 160 chars). Action `view.red_team_bench.run{suites?}`. No harmful prompt exists in the code or is ever generated.
- **Watch mode** (F48, App) — `fingerprint(path)` (entries, total size, newest mtime; folders walked, hidden skipped, cap 20,000) polled every `every` s on a thread; on start and every change it calls `view.<slug>.<action>` with JSON args through `ctx.api` (`call_wait`, origin `watch`), keeping the newest 50 runs; changes made during the run do not retrigger. Actions `view.watch_mode.start{path, view, action, args, every}`, `.stop`. `MODELDIVE_WATCH=path` pre-fills and starts (snapshots).

## Pro round four: Parity check, Training runs, Dataset link, Script console + Python bridge, Plugins (2026-11-25, ROADMAP E22 / E24 / E25 / E26 / E28)

- **E22 parity** — op `parity` in `engine::weights::ops` (`base`, `converted`, `ctx` 256, `chunks` 2, `kl_tol` 0.1, `top1_min` 0.85; `images=` / `clips=` switch to `vision_fidelity` / `audio_fidelity`): `fidelity::compare` on the same token windows (now also `logit_max_diff`), then `parity_verdict` → `identical` (max diff ≤ 1e-3 and KL ≤ 1e-6) / `pass` / `fail`. Convert runs it automatically after quantise, MLX, Hugging Face, cast and metadata writes (`auto_parity`, checkbox "Check automatically", `MODELDIVE_CONVERT_PARITY=0` off); the verdict strip sits under the job card; results kind `convert.parity`; action `view.convert.parity{base,converted,kl_tol,top1_min,auto}`; CLI `modeldive parity BASE CONVERTED`. Non-text models get "Not checked: …" in Convert's automatic run (no inputs to feed); the CLI/action accept images/clips.
- **E24** `studio/src/pro/runs.rs` — TensorBoard event files (TFRecord with masked CRC-32C, `Event`/`Summary.Value` protobuf read by hand: `simple_value`, TF2 tensor scalars float/double/half; other plugins counted as skipped; a torn tail stops reading), HF `trainer_state.json` (newest per run folder; top-level settings + `training_args.json` as hyper-parameters), W&B run folders (`wandb-history.jsonl` + `config.yaml`) and CSV exports (`RUN - metric` columns, `__MIN/__MAX` dropped), MLflow (`metrics/`, `params/`, `meta.yaml` run_name); `smooth` = TensorBoard's debiased EMA; `hparam_table` (differing first). View Train → **Training runs** (`views/pro4.rs`): run list with colours, curve dropdown, smoothing, log scale, x = real steps with hover, hyper-parameter table, Follow changes (re-reads when a file's mtime changes, every 5 s), "Open in Time machine" when the run folder has ≥ 2 checkpoints. `view.training_runs.open|tag|smoothing|compare|time_machine|read`; env `MODELDIVE_RUNS_PATH|TAG|SMOOTHING`; CLI `modeldive runs PATH [tag=] [points]`.
- **E25** `pro/datalink.rs` — `trained_on` (README `datasets` via the provenance card, config / training_args / adapter_config keys, GGUF `general.dataset(s)`), `row_text`, `row_loss` (engine `memo::token_nll`: mean NLL, perplexity, Min-20%), `Index` (13-word n-grams, lower-cased alphanumeric words, FNV hashes; short rows matched whole) → overlap share, `row_verdict` (≥ 50 % contaminated, > 0 partial, Min-20% > −3 familiar, else clean). View Data → **Dataset link** (tabs Loss per row / Contamination, rows stream in; results kinds `dataset_loss`, `contamination`); `view.dataset_link.tab|loss|contamination|stop|read`; env `MODELDIVE_LINK_DATASET|EVAL|TAB`; CLI `dataset-loss MODEL DATA`, `contamination TRAIN EVAL [n=] [model=]`.
- **E26** Python bridge `native/python/modeldive` (stdlib only; numpy/pandas optional): `connect()` (URL/token from `MODELDIVE_API_URL` / `MODELDIVE_API_TOKEN` or `modeldive token`), `call`, attribute paths (`md.view.eval.read()`), `tensor()` → numpy, `results()` / `table()` → pandas, `snapshot()` PNG, typed `ModelDiveError`, `%load_ext modeldive` → `%md CAP {json}`. View App → **Script console**: one call per line, `$last.key`, runs on a thread through `ctx.api` (the owner's queue; origin `script`), stops at the first error, cannot call itself. `view.script_console.run|example|read`; env `MODELDIVE_SCRIPT`.
- **E28** `pro/plugins.rs` — `<settings>/plugins/<id>/plugin.json` (`MODELDIVE_PLUGINS_DIR`), command run with a cleared environment in the plugin folder, JSON lines over stdio (`call` / `log` / `done`), every call checked against the manifest scopes (`catalog::scopes::required`; admin never granted; no plugins / scripts / tokens), routed through the owner's queue (origin `plugin:<id>`, audit log); macOS `sandbox-exec` profile (no network, writes only in its folder and temp); 10-minute and 4 MB limits. View App → **Plugins** (cards with action buttons, live log, "Add the example plugin"); `view.plugins.list|run|example|read`; CLI `modeldive plugins [list|run ID ACTION]` (no app: calls answer unavailable). Palette (⌘K): every action of every listed view (current view first, `read` skipped) and every plugin action (`Command::Plugin`).
- Checks (`.work/pro4/ref/`): `make_runs.py` + `check_runs.py` (event files encoded by the protobuf runtime: 197 points identical), `loss_ref.py` (transformers fp32: NLL within 4e-8), `parity_ref.py` (KL within 7e-9, max diff within 9e-6, top-1 equal), `bridge_e2e.py` (17 checks against `modeldive serve`).

## Sessions and annotations (2026-11-25, ROADMAP E27)

- `studio/src/notes.rs` — **annotations**: `Note { id n1…, model (path), target tensor|layer|head|token|frame|result, key (tensor name; "12"; "12.3" = layer.head; token position; "<rec id>#<frame>"; "<kind>/<id>"), kind note|highlight|pin, text, color (highlights), about, created }` in `<settings>/annotations.json` (one list for all models, written via a `.part` + rename, a process lock, `rev()` bumped on change and `catalog::events::bump`). `check_target` normalises keys ("L12" → 12, "12/3" → 12.3). Lookup: `for_model` (pins first; models matched by path or file name), `for_target`, `for_workspace` (the workspace's tensor, layer, layer.head, token, last result), `for_recording`, `search` (every word, any case, over text/label/key/kind/about). Export: `markdown` (model-card section "## Annotations"), `html_section` (also added to the Trust report by `trust::report::html` when the model has notes), `export(model, markdown|json|html, out)` → `<settings>/exports/<model>-annotations.<ext>`.
- **Session files**: `SessionFile { name, saved, model, other, extra (sessions.rs models), view, workspace (Workspace::to_json + last_result), panels.assistant, recordings (ids for the model), notes (ids) }` in `<settings>/session_files/<slug>.json`. `notes::set_here(view)` is called by the shell every frame (the Annotations view itself is not recorded, so saving from it keeps the view the user came from). Restore (`views::notes::restore`): assistant panel, missing extra models via `ctx.sessions.add`, the comparison model opened in the background (`views::notes::poll`, called from `Studio::poll`), and either the same model's workspace + `open_in(view)` at once, or `ctx.opening` with `notes::set_after_open`, which `Studio::poll` applies (`take_after_open`) after the model opens. The clock comes back with `live = false`.
- View App → **Annotations** (`views/notes.rs`): Sessions (name, Save, the five newest with Restore), Add a note (target dropdown built from the selection plus the newest recording's frame at the clock, kind tabs, colour swatches, text), the note list (search, Every model, export Markdown/JSON/HTML, Show = go to the target, Remove). `views::notes::badge` draws, over every other view, a pill at the view's bottom-trailing corner with the notes on what is selected; a click opens Annotations.
- Actions `view.annotations.add|edit|remove|search|on|export|session_save|session_restore|session_list|read` (API, MCP, assistant, palette). CLI `modeldive notes [list [MODEL] | add MODEL TARGET KEY text= [kind=] [color=] | search Q [model=] | edit ID | remove ID | export MODEL [format=] [output=]]`, `modeldive session [list | show NAME]` (restoring needs the app).
- Not done: notes drawn inside other views' own charts (the badge sits over them instead), frame notes on the Recordings timeline itself, writing notes into the model's own README.

### Fixes in the same round

- Jobs: `Progress::set` also queues the event (up to 4096); `jobs::take_events` hands them to `recordings::sample_jobs`, which records one frame per progress event (with its own time) instead of one per drawn frame or flow wait step. A job nobody named is titled "<view> job"; the Compare view's three jobs are named.
- Convert: `output_custom` — an output typed, picked or given to an action (`paths`, `quantize`, `cast`, `merge`, `lora`…) is kept when the preset, format, dtype or method changes (before, those reset it to the default under `<settings>/converted/`); switching tabs or choosing a new input goes back to the default name.
- Shell: while a view draws above its recorder strip, `ui.blocked` covers the strip and the gap above it, so items the view lays out under the strip no longer take its clicks.

## Creative round six: Model surgery, Agent tracer, Shareable replays (2026-11-25, ROADMAP F35 / F49 / F45)

- **Model surgery by conversation** (F35, Build → **Model surgery**, `views/creative6.rs`). The user writes a request; "Plan with the assistant" (`view.model_surgery.ask`) sends it as the question with the working instructions attached (chip "Model surgery"): plan first with `view.model_surgery.plan {steps: [{tool, args, why}]}` (shown as step cards, writes nothing), then call each planned tool in order, then `view.model_surgery.check {converted}`. Tools are the existing ones (Franken-model `build`, Convert `paths/preset/quantize/cast/merge/lora`, Edit `recipe/apply`). Every write goes through the assistant's existing confirmation: `assistant::needs_yes` now also holds `view.franken_model.build`, `view.edit.apply`, `view.convert.lora`, `view.convert.imatrix` (the others were already held by name). Step status follows the run: `assistant::run_calls` reports each call (and each declined one) to `creative6::observe`, matched in order to planned steps (`apply_seen`; tool names normalised `view_x_y` → `view.x.y` via the view list). `check` (long) reads `facts` (tensors, layers, parameters, bytes, dtypes) of both models and runs the parity op (`weights::ops::run("parity")`); a parity that cannot run becomes `verdict: "not checked"` with the reason instead of a lost result. Result kind `surgery` (detail: request, steps with status/summary/seconds, before, after, parity). Fix found by the real run: `fidelity::compare` refused models of different depth; it now needs only the same vocabulary and compares per-layer error over the layers both have.
- **Agent tracer** (F49), no second lab: `agentlab::from_record(rec)` turns any results-history record with steps into a `Run` (pipelines via `from_pipeline`; investigations and surgery as request → call → … → verdict, edges in order, per-step seconds); `traceable(rec)`; `request_open(key)` / `take_request()` hand a run key to Agent lab, which opens it on its next frame (graph tab). Entry points: the assistant panel's last answer has "Open as a trace" (key `live`, the question's run: requests, prompt parts, tool calls), the results-history popover rows of traceable kinds have "Trace" (key `result:<id>`), and `view.agent_lab.source {run: "result:<id>"}` (API, MCP, CLI `modeldive call`, assistant).
- **Shareable replays** (F45, `studio/src/replay_html.rs`): `recordings::export(rec, "html")` → one file: the frames inline as JSON (`</` escaped), a ~150-line player of our own (no CDN, no fetch): small multiples (≤ 6 values, SVG polylines, past solid / future faint, playhead + value), a 3-D ribbon view on a 2-D canvas (perspective projection of x time / y value / z series, drag to orbit, wheel to zoom, frame lit), play / pause, scrubber, Space / ← → / Home / End. Light and dark from `prefers-color-scheme` with a toggle (`data-theme`; `#theme=dark` in the URL), `lang` / `dir` from the app language and labels in it at export time; time runs in the reading direction. Not the headset player (`xr/` untouched). Entry points: Recordings → "Share as a web page", `view.recordings.export {format: "html"}`, CLI `modeldive replay [ID|FILE.json] [OUT.html]`.
- **CLI for round five**: `modeldive what-if MODEL A B [tokens=]`, `modeldive red-team MODEL [suites=]` (`creative5::answer_probe` shared with the view), `modeldive watch PATH VIEW ACTION [ARGS] [every=] [runs=] [--model M]` (headless owner + `creative5::watch_loop`, one JSON line per run) — `cli/src/creative6_cmd.rs`.
- **Round-five leftovers**: What-if bar track mixed 60 % into the surface in dark mode; Red-team prompt and reply drawn as LRI…PDI isolated runs (`creative6::ui_ltr`) so English punctuation stays put in RTL.
- Tests: `studio/tests/surgery.rs` (needs_yes for every surgery write, plan → franken build through the catalog → observe → check identical; a 1-of-2-layer copy compared across depths; record → trace → `view.agent_lab.source`; HTML export self-contained), unit tests in `creative6.rs` and `replay_html.rs`.

## Hardening and packaging (2026-11-25)
- Notices: `modeldive_ui::NoticeKind` and `Theme::notice(kind) -> (fill, ink)`; `Ctx::notify(kind,
  msg)` sets `notice` and `notice_kind` (keyed by the text, so call sites that still assign
  `ctx.notice` directly show as Error). `MODELDIVE_NOTICE=kind:text` shows one from the first frame.
- Sessions: `notes::save_session` stores `absolute_model_path` (canonical when the file exists,
  anything else unchanged); `views::notes::restore` runs every path through `notes::locate_model`
  (exists → as is; missing → same file name among recent files and their folders; else skipped
  with "… is no longer there; skipped"). Test: `studio/tests/session_paths.rs`.
- Startup: `modeldive_ui::mark_process_start()` in `main`, `shown_frame()` after each frame that
  reached the screen (macOS); `MODELDIVE_STARTUP_PROBE=N` prints JSON and terminates.
- Fuzzing: `core/tests/fuzz_readers.rs` (see docs/production.md); `Blob::read` checks its range
  before allocating, `inflate` / Snappy reserve by ratio, Parquet `page_values` ≤ 2^24.
- Packaging: `native/packaging/{macos,windows,linux}`; version stamp `option_env!("MODELDIVE_BUILD")`.

## Bioinformatics (ROADMAP 6v, 2026-11-25)

- `core/src/bio.rs` — readers/writers: FASTA (r/w), FASTQ (r/w, Phred+33), SAM (r/w), BAM (BGZF
  reader for header/refs/core record fields; stored-block BGZF writer), VCF (r), GFF3/GTF (r,
  attribute style detected per line), BED (r/w, converted to 1-based closed), PDB (r/w, first
  model, HELIX/SHEET), mmCIF (`_atom_site` loop, quoted tokens, first model), Newick (r/w).
  `gunzip` handles gzip and every BGZF member with our `readers::inflate`. `qc` = FastQC-style
  basics (per-base mean quality, GC histogram, length histogram, exact-duplicate fraction,
  over-represented 8-mers near read ends as adapter candidates). `coverage`, `Structure::{ca,
  sequence, contacts}`, `Tree::{depths, leaves, to_newick}`, `sniff`, and `summarize(name, bytes)`
  (the JSON every surface shows: CLI `bio open`, the view's `open` action, assistant context).
- `analysis/src/bio.rs` — the algorithms with step traces in the Algorithms protocol
  (`algo::Frame`/`Tracer`): NW, SW, Gotoh, banded NW, k-mers/minimizers, suffix array/BWT/FM-index,
  seed-and-extend mapping, toy de Bruijn, UPGMA, NJ, HMM Viterbi and forward–backward (scaled),
  profile HMM Viterbi, Gibbs motif sampler, Nussinov, simplified Zuker, Kabsch/Horn + RMSD,
  single-cell (CP10k log1p, dispersion HVG, power-iteration PCA, kNN, Louvain-lite, ARI, UMAP via
  `manifold::umap`). `entries()` gives 18 registry entries (family `bioinformatics`);
  `register(&mut Registry)` adds them to a loaded registry through its public `entries` list.
  They are **not yet in `algo::builtin()`** (that file belongs to the Algorithms tab): the
  one-line hookup there is `v.extend(crate::bio::entries());`.
- `engine/src/bio_esm.rs` — ESM-2 style masked LM (`model_type: esm`, rotary): pre-LN blocks,
  token-dropout scaling, tied LM head, logistic contact head over symmetrised + APC attention,
  masked-marginal mutation scan, pseudo-log-likelihood, mean-pooled embedding. Accepts both
  `LayerNorm.weight/bias` and legacy `gamma/beta` names, with or without the `esm.` prefix.
  ESM-1b (absolute positions) and ESMFold are refused with a message.
- `studio/src/views/bio.rs` — Data → Bioinformatics: tabs Files (summary, QC bars, coverage +
  read lanes, feature track, variant lollipops), Alignment (NW with DP heat map and path),
  Structure (rotatable C-alpha trace, contacts; contact map with the protein model's predicted
  contacts in the lower triangle), Tree (rectangular phylogram), Algorithms (the 18 entries run
  live on their examples, last frame drawn), Protein model (ESM contacts + mutation-scan heat
  map). Actions `open, tab, align, algorithm, protein, read`. `View::scene`: C-alpha spheres,
  backbone and contact edges (predicted contacts > 0.5 when a model ran) and the alignment DP
  table as a height-field landscape with the traceback path lit. Env for snapshots:
  `MODELDIVE_BIO_FILE`, `MODELDIVE_BIO_TAB`, `MODELDIVE_BIO_ESM`.
- CLI `modeldive bio open FILE | algo [ID] [text= pattern= words= k=v…] | esm DIR SEQ [mode=]`.

### Bioinformatics round two (2026-11-26)

- `core/src/bio.rs`: `SamRec.tags` (SAM optional fields as text; BAM aux decoded/encoded through
  `bio_bin`), `Variant.format` (the FORMAT column), plain multi-member gzip (each member inflated
  to its end via `readers::inflate::inflate_used`, CRC checked), sniff/summarize for BCF, h5ad, mzML.
- `core/src/bio_bin.rs`: BAM aux tags (A c C s S i I f Z H B), BGZF block list, BAI build /
  write / read, `reg2bin`/`reg2bins`, `bai_chunks` (linear-index cut, chunk merge) and `bam_fetch`
  (inflates only the BGZF blocks a region touches); BCF 2.2 reader (typed values, string and
  contig dictionaries with IDX=, GT decoding) and a BCF writer for round trips. CRAM: not done.
- `core/src/bio_h5ad.rs`: AnnData reader over `codec::hdf5` (dense X, csr/csc groups, `_index`,
  categorical / string / numeric obs columns, `column-order`). `core/src/bio_mzml.rs`: mzML
  spectra (base64, 32/64-bit, zlib or none, RT in s/min, precursor m/z); Numpress refused.
- `analysis/src/bio2.rs`: progressive MSA (UPGMA guide tree + profile NW, sum-of-pairs), BLAST-style
  seeding with ungapped X-drop and Karlin–Altschul E-values/bit scores, toy OLC assembly, pileup
  SNV caller (+ VCF text), ML phylogenetics (JC69/K80, pruning, golden-section branch lengths,
  NNI) and a sequence simulator. `analysis/src/bio3.rs`: Leiden (local moving, refinement,
  aggregation on the refined partition; deterministic), Zuker with Turner-2004 WC stacks
  (`zuker_turner`, `eval_structure` loop-decomposition checker), `sc_pipeline` (normalise → HVG →
  PCA → kNN → Leiden → UMAP). `bio::entries()` now returns 25 entries (bio + bio2 + bio3).
- `studio/src/views/bio.rs`: structure viewer drag-rotate / wheel-pinch zoom / click-pick (picked
  row lit in the contact map), alignment brushing (drag over columns → DP path cells), every
  algorithm run recorded through `recordings` (one frame per traced step with counters) and
  replayed step by step in the Algorithms tab (`draw_frame` draws matrix, table, tree, array,
  series, text and point frames); h5ad → single-cell pipeline UMAP with legend and ARI; mzML →
  TIC (click to pick a scan) + stick spectrum. New actions `structure, brush, replay, genome`
  (typed params; guard + HTTP + MCP round trip in `studio/tests/bio_api.rs`). The 3-D scene adds
  per-residue attention (size/colour, last layer mean over heads) when the ESM runner ran, a
  mutation-scan landscape (residue × amino acid, height = Δ log p) and h5ad cells in PC space.
  The 2-D structure viewer is still the view's own canvas projection, not `f3d::Stage`.
- `studio/src/views/bio_genome.rs`: Genome browser tab — ideogram, ruler, reference (bases when
  zoomed, GC otherwise), annotations with strand arrows, variant lollipops (hom filled / het
  hollow), binned coverage, packed read pileup with mismatches, indels and bases when zoomed;
  search by gene name or `chrom:start-end`; drag pan, wheel/pinch zoom, double-click; synthetic
  demo genome when nothing is open. Reads are taken from the whole SAM/BAM in memory (the BAI
  path `bam_fetch` is in core but the browser does not use it yet).
- Encoders: DNABERT-style (k-mer BERT MLM) and Geneformer-style (rank-ordered gene-token BERT
  MLM) run through the existing `encoder` runner unchanged; `engine/tests/bio_encoders.rs`
  compares logits and last hidden state with torch on tiny local fixtures
  (`native/.work/bio2/scripts/mk_enc.py`; skipped when absent).

### Bioinformatics round three (2026-11-26)

- `core/src/bio_index.rs`: streaming block-by-block `Bgzf` (virtual offsets, inflated-block counter), `IndexedBam` (loads `.bai` or builds BAI in one streaming pass), `Tabix` (`.tbi` read/write/streaming build for bgzip VCF/GFF/BED; header-only meta scan when `.tbi` exists). `core/src/bio.rs` recognises `.cram` / `CRAM` magic with an explicit unsupported error.
- `studio/src/views/bio_mol3d.rs`: pure 3-D structure scene builder (`style = "world"`) on `f3d::Stage::with_nav()` (Metal on macOS, CPU elsewhere; flat 2-D toggle retained) with combinable cartoon ribbon (Catmull–Rom through C-alpha; PDB `HELIX`/`SHEET` or geometry fallback), CPK sticks, translucent van-der-Waals surface, contacts, ESM attention halos, mutation-sensitivity columns, shared `f3d_labels` chips / `Labels` control, `f3d_focus` find/focus/pin board, `View::scene` for headset, and `"Bioinformatics"` door in `world3d::WINGS` (`no_model_view` also allows opening without an ML model).
- `studio/src/views/bio_genome.rs`: opens files > 64 MiB (or with `.bai`/`.tbi`) via `IndexedBam` / `Tabix`, refreshes only the visible window (±50% margin, ≤ 2 Mb), and computes binned coverage directly over `[start, end)` (`window_coverage`, O(reads_in_window + bins), works at 2 Gb coordinates).
- `studio/src/views/bio.rs`: `h5ad` → `Datasets 3-D` hand-off (`hand_off` / `datasets3d` action writes `<settings>/bio/<stem>_cells.csv` and opens UMAP in `Datasets 3-D`); translated bio algorithm names, problems, and beginner descriptions in all 24 languages; RTL alignment across tabs.
- `analysis/src/bio2.rs` & `bio3.rs`: affine-gap X-drop BLAST extension (`xdrop_gapped`, `blast_gapped`) and expanded Turner 2004 rules (hairpin terminal mismatches via dangles + first-mismatch bonuses, `GGG·U`, all-C, tetraloop list, interior first-mismatch / 1×1 GG / 3.0 Ninio cap, `-d2` exterior/multiloop dangles).

### Bioinformatics round four (2026-11-27)

- `core/src/bio_cram.rs` (wired via `pub mod cram` in `core/src/bio.rs`): zero-crate GA4GH CRAM v3.0 reader (`CRAM\x03\x00`), ITF-8/LTF-8, IEEE CRC32 on container headers & blocks, all 5 block codecs (`raw`, `gzip`, `bzip2`, `lzma`/`xz`, native **rANS 4x8 order-0 & order-1** 4-way 32-bit interleaved decoder), `FILE_HEADER`, `COMPRESSION_HEADER`, all CRAM v3.0 data-series codecs (`NULL`, `EXTERNAL`, `GOLOMB`, canonical `HUFFMAN`, `BYTE_ARRAY_LEN`, `BYTE_ARRAY_STOP`, `BETA`, `SUBEXP`, `GOLOMB_RICE`, `GAMMA`), all 12 read features, `SM`/`TD`/`TL` tags, detached (`MF`) & in-slice (`NF`) mates, embedded slice references, `RR=0`, and automatic re-decode in `views/bio.rs` / `bio_genome.rs` on late FASTA load.
- `analysis/src/bio3.rs`: upgraded `zuker_turner` and `eval_structure` to full Turner 2004 / Mathews et al. 2004 (NNDB) tables at 37 °C — complete 6×6 WC + 11 G·U `STACK`, 30-nt initiation tables, 6×4×4 `TSTACKH`/`TSTACKM`/`TSTACKI`/`TSTACKI_1N`, NNDB triloops (2), tetraloops (30), and hexaloops (4), precomputed `INT11` (576), `INT21` (2,304), and `INT22` (9,216) lookup tables with exact strand-reversal symmetry, plus flush and mismatch-mediated coaxial stacking in multiloops and exterior loops with `< 1e-9` DP-vs-`eval_structure` agreement.

### Bioinformatics round five (2026-11-27)

- `core/src/bio_cram.rs`: upgraded to **CRAM v3.1** (`CRAM\x03\x01` alongside `CRAM\x03\x00`) with all 4 new GA4GH CRAM v3.1 / `htscodecs` block codecs — **Method 5 rANS Nx16** (4-way & 32-way 16-bit renormalised rANS, O0/O1 raw & compressed tables, `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`), **Method 6 Adaptive Arithmetic Coder** (Subbotin 32-bit carryless range coder + MTF `SimpleModel`, O0/O1, `EXT` bzip2/rANS, `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`), **Method 7 FQZcomp v5** (multi-param, selector table, `QMAP`/`QTAB`/`PTAB`/`DTAB`, dedup, variable length, rev, pos, delta), and **Method 8 `tok3` Name Tokeniser** (all 12 token types + `DZLEN` + stream aliasing over rANS Nx16 / Arithmetic) — plus **`.crai` parser/writer/streaming header-only builder** and **`IndexedCram`** slice-level random-access reader wired into `Bio::open` and `views/bio_genome.rs`.
- `core/src/bio_index.rs`: added full **SAMv1 / CSIv1 (`.csi`)** reader, BGZF writer, sparse `BTreeMap` streaming builder, `reg2bin_csi` / `reg2bins_csi`, ancestor-`loffset` `csi_chunks`, and Tabix `aux` codec for chromosomes **>512 Mb** (2 Gb–32 Gb+), auto-detected in `IndexedBam::open` (preferring `.csi` when `.bai` absent or contig >512 Mb) and `Tabix::open` (`.csi` alongside `.tbi` for VCF/GFF/BED).

## Algorithms tab (ROADMAP 6u, 2026-11-26)

- **Registry** `analysis/src/algo.rs` (+ `algo_*.rs` per family group, files not folders): `Entry { id, name, aliases, family, problem, about [plain, how, expert], time, worst, space, params, shape (input form), kind (data-structure kind), refs, related, eq (TeX), imp, source, example }`; `Imp::Native(fn)`, `Imp::Dsl(program)` or `Imp::Stub` (listed, shown "not implemented", never faked). `Registry::load(Some(<settings>/algorithms))` = built-ins + `bio::entries()` (6v) + step-language samples + user `*.json` (later id replaces; broken files listed in `errors`). `search` (all words; name hits first), `family`, `problem`, `table`.
- **Step language** `algo_dsl.rs`: user algorithms as data, no recompiling (`let`, `a[i] = e`, `x = new(n)`, `swap i j`, `if/else/end`, `while`, `for … to|downto`, `break`, `mark`, `step "note"`, `return`); comparisons that read arrays are counted, writes/swaps snapshotted; operation budget stops endless loops; `example {input, output}` is checked on add.
- **Trace protocol**: `Tracer` counts cmp/swap/read/write/ops and keeps up to N `Step { note, frame, counters }` (rest counted as `dropped`). `Frame` = Array / Graph / Grid / Text / Matrix / Points / Tree / Bits / Table / Series. `curve(text, n)` turns "n log n", "V + E", "E log V", "n^2 2^n", "3^(n/3)"… into f(n); `scaling` + `fit` give c and R²; `race` runs all algorithms of one problem on one input; `generate` gives random / sorted / reversed / few unique / nearly sorted / adversarial inputs per shape.
- **Studio** `studio/src/algos.rs` (shared registry cache, JSON for view/CLI/API, typed-input parser, `add_user`), view `views/algorithms.rs` (tabs Run, Race, Math, 3-D, About; actions `select search family input run step race scaling tab describe add record table scene rooms term page catalog import`; env `MODELDIVE_ALGO`, `_TAB`, `_QUERY`, `_LEVEL`), `views/algo_draw.rs` (2-D picture per frame kind, complexity chart, `scene()` = 3-D room per kind in `xr::scene` types, drawn by `f3d::Stage`, also `View::scene` for the headset; colours follow the current light/dark theme). Record pushes the trace into `recordings`. Math tab uses `math_tex` (now supporting `\binom` and scalable curly-brace `\begin{cases}`) for the entry's equation and live counter lines.
- **CLI** `modeldive algo [list|table|show|run|race|scaling|add|catalog|import|rooms|catalog-bench]` (`cli/src/algo_cmd.rs`).

### Algorithms round two (2026-11-26)

- **Coverage & verification**: all 30 round-one stubs implemented (`algo_r2a.rs`–`algo_r2d.rs` + 3 `bio.rs` aliases), all 4 round-one approximations replaced with exact versions (`algo_r2e.rs`: `timsort-galloping`, `shamos-hoey-treap`, `closest-pair-nlogn`, `hopcroft-minimisation`), and 18 new families expanded across `algo_r2e.rs`–`algo_r2p.rs` to **1,033 implemented / 0 stubs** across 42 families. `round_two_verified` verifies every round-two entry across 5 generated inputs; `registry_is_consistent`, `every_sort_sorts`, `pattern_searches_agree`, `searches_find_the_first_index`, `hulls_agree_and_geometry_checks`, and `every_kind_draws_a_room` run across the full registry.
- **Bulk catalogue** `analysis/src/algo_catalog.rs`: tab-separated `<settings>/algorithms/*.algocat` files loaded into a single compact byte arena with `u32` posting lists and a sorted prefix token index. Verified on a 1,000,000-entry 117 MB file (`scale_1m_file`): 1.26 s load+index, 227 MB RAM, 0.20–19.45 ms paged search. Entries without a step-language body are marked `"catalogued, not runnable yet"`.
- **Product polish**: off-UI-thread scaling worker (`scaling_job`), scalable graph generator (up to 200k nodes), glossary links in Math tab, `algos::rooms()` exposing all 10 data-structure 3-D rooms (linked via `"Algorithms"` wing in `world3d::WINGS` with 10 courtyard sub-doors in `world3d_rooms.rs` and openable without a model via `no_model_view`), `tr_dyn` wiring for algorithm names/descriptions/problems + full RTL layout mirroring (`ui.at`, `ui.state.rtl`), and 2,500 new algorithm/problem/description/room keys merged into all 24 `assets/lang/*.tsv` files.

## Format & codec closing pass (2026-11-27, `closing_fmt` & `closing_fmt2`)

- **Dtypes & quants**: `dtype.rs` / `readers/safetensors.rs` decode all 22 upstream safetensors dtypes including OCP `F4` (E2M1), `F6_E2M3`, `F6_E3M2` (arbitrary sub-byte `read_range`), `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `F8_E8M0`, and `C64`. `readers/quant.rs` decodes all 36 GGUF types including `NVFP4:40` (4 UE4M3 scales + 64 FP4 nibbles), `Q1_0:41`, and `Q2_0:42` (bit-exact with `llama.cpp` `gguf-py`).
- **Zstandard codec**: `core/src/codec/zstd.rs` — zero-dependency RFC 8878 Zstandard decoder (standard/skippable/concatenated frames, Raw/RLE/Compressed blocks, 1- & 4-stream Huffman literals, Predefined/RLE/FSE/Repeat sequence tables, repeat offsets, xxHash64 checksum), wired into `codec/hdf5.rs` (filter `32015`, plus paged FixedArrays `FADB` and arbitrary-depth v2 B-trees `BTHD`) and `datasets/parquet.rs` (ZSTD codec `6`).
- **TFLite**: `readers/tflite.rs` covers all 23 `TensorType` codes and all 209 `BuiltinOperator` codes (lowering `REAL:134`, `IMAG:133`, `COMPLEX_ABS:135` on constant complex and real tensors).
- **Classical ML**: `readers/pmml.rs` compiles nested `CompoundPredicate` (`and`/`or`/`xor`/`surrogate` with Kleene 3-valued missing logic) and `SimpleSetPredicate` (`isIn`/`isNotIn`); `readers/catboost.rs` + `engine/src/graph/ml.rs` decode non-symmetric (`Depthwise`/`Lossguide`) trees from binary `.cbm` and categorical features/CTRs (`CatBoostPreprocess`: CityHash64 v1.0.3, `CalcHash`, `OneHotFeatures`, `CtrFeatures` `Borders`/`Buckets`/`Counter`/`FeatureFreq`/`TargetMean` in `.cbm` `static_provider_v1` and JSON `ctr_data`); `engine/src/graph/ml.rs` runs libsvm's iterative `multiclass_probability` solver for `k == 2` as well as `k > 2` (binary `SVC(probability=True)` parity `2.7e-7`).
- **Deep-learning & runtime formats**: `readers/tensorflow.rs` + `engine/src/graph/more.rs` support `DT_STRING` constants, `HashTableV2`/`LookupTableImportV2`/`InitializeTableFromTextFileV2` (SavedModel `asset_file_def` + `assets/`), `StringToHashBucketFast` (FarmHash64), `StringToHashBucketStrong` (SipHash-2-4), `StringSplit`/`StringSplitV2`/`StringLower`/`StringStrip`/`StringJoin`; `readers/coreml.rs` + `engine/src/graph/rnn.rs` add MIL iOS 18 vector palettisation, `SVR`/`SVC`/`kNN`, and peephole/coupled/clipped LSTM, BiLSTM & GRU (`≤ 2.4e-7` vs Apple CoreML); `readers/ort.rs` & `readers/executorch.rs` lower `.ort` (`FusedMatMul`, `NhwcFusedConv`, Kahn topo sort) and `.pte` (`ExecutionPlan`, 35+ ATen ops) directly to `engine::graph::Graph`; `readers/mnn.rs` adds `OpType_Raster` (`MnnRaster`) and `IDSTQuan` (`type 0..4`) / `symmetricQuan`; `readers/ncnn.rs` adds full int8 activation quantisation (`int8_scale_term`, `weight/bottom/top_blob_int8_scales`, int8×int8 accumulation, requantization); `readers/caffe.rs` adds `Crop`, `MVN`, `Embed`, `RNN`, and `LSTM`; `readers/darknet.rs` appends decoded `[1, N, 5 + C]` `boxes` output for `[yolo]` and `[region]`.
- **Tests**: `crates/engine/tests/formats_closing.rs` and `formats_closing2.rs`.

### Format & codec closing pass round three (2026-11-27, `final_edges_fmt`)

- **HDF5 codecs & indexing**: `core/src/codec/hdf5.rs` adds full v4 Extensible Array super blocks (`EASB` + unpaged/paged `EADB`, filtered & unfiltered) and wires filters `4` and `32001`. `core/src/codec/blosc.rs` implements a zero-crate C-Blosc1 decoder (`MEMCPYED`, `DOSHUFFLE`, `DOBITSHUFFLE` matching `libblosc`'s `8 * typesize` divisibility rule, `NON_SPLIT`, zero-runs, native BloscLZ 1.x/2.x + LZ4/LZ4HC/Snappy/Zlib/Zstd). `core/src/codec/szip.rs` implements CCSDS-121.0-B-2 / `libsz` adaptive Rice decoding (NN/EC, MSB/LSB, zero-block ROS, second-extension, split-sample, uncompressed fallback, 32/64-bit byte planes).
- **Container & serialization readers**: `readers/flax.rs` adds native TensorStore OCDBT (`manifest.ocdbt` + `d/` B-tree interior/leaf nodes with inline & indirect Zstd blobs) + Zarr v2/v3 multi-chunk decoding for Orbax checkpoints; `readers/torch.rs` + `readers/mod.rs` sniff and decode pre-0.4 tar-based PyTorch checkpoints (`storages`/`tensors`/`pickle` with `gather_strided` views); `readers/gguf.rs` decodes big-endian GGUF (`FUGG` and `llama.cpp --bigendian`) with scalar and 27-quant-block byte-swapping; `readers/onnx.rs` parses both `.textproto` and ONNX textual DSL (`.onnxtxt`) with inline `raw_data` into runnable graphs.
- **CatBoost text & embeddings**: `readers/catboost.rs` + `engine/src/graph/ml.rs` parse `TextFeatures`, `EmbeddingFeatures`, `EstimatedFeatures`, `text_process_v2`, and `embed_process_1` (`.cbm` & JSON), run `TokenizerV1`, MurmurHash64A `MMapDictionary`, BoW/NaiveBayes/BM25, and LDA/KNN calcers, and index binary splits in CatBoost's canonical `Float → Estimated → OneHot → Ctr` order.
- **ExecuTorch delegates**: `readers/executorch.rs` lowers `XnnpackBackend` (`XH00`/`XN00`/`XN01` FlatBuffers, 35+ ops incl. NHWC↔NCHW conv/pool, fused clamp/ReLU, quantized constants) and `CoreMLBackend` (embedded `.mlmodel`/`.mlpackage` via `coreml.rs`) directly into `Net` on `DelegateCall`, and extracts structured `CompileSpec` + SPIR-V (`0x07230203`) metadata for `VulkanBackend` / `.mlmodelc` / unknown delegates.
- **Tests**: `crates/engine/tests/formats_closing3.rs` + unit tests in `codec/{blosc,szip}.rs`.

## Closing pass 51–53 (2026-11-27, `closing51` & `closing53`)

- **Assistant, Benchmark & Voice (`assistant/image.rs`, `assistant.rs`, `views/bench.rs`, `bench.rs`, `voice.rs`, `catalog/app_caps.rs`)**: image attachments (`AttachedImage`, magic-byte sniffing, pure-Rust BMP→PNG transcode, 5 MB limit, Anthropic base64 `image` blocks & OpenAI `image_url` data URLs, UI attach/clear & `assistant.open` `image`/`clear_images`), `ANTHROPIC_VERSION = "2026-10-21"` (live-verified on Claude 5.5; `temperature` omitted for Anthropic), OpenAI `stream_options.include_usage` + `gpt-4o`/`gpt-4.1` pricing, stopped-request partial/estimated usage & cost (`~out`), localised `"k"`/`$` digits with RTL bidi isolation, Benchmark `suite` `cloud` parameter + cost tracking, ElevenLabs TTS auto-detection (`xi-api-key`, `pcm_24000`→WAV) & offline guard, `NoticeKind` wired across remaining call sites, and `views/live.rs`/`views/math.rs` diagnostics migrated to `modeldive_core::log::diag`.
- **Datasets & Leaderboard (`views/data.rs`)**: multi-format `export_rows` (`.csv`, `.jsonl`, `.parquet`, `.arrow`, `.tar` WebDataset) with `NoticeKind` banners, `net::download` HTTP 2xx checks for Hub media, and loopback E2E coverage for Datasets export, Hub media, and Open LLM Leaderboard lookup.
- **Linux shaping & Wayland (`crates/ui/src/{shape.rs,text_linux.rs,wayland.rs,wayland_linux.rs,linux.rs}`)**: upgraded `shape.rs` (LTR Arabic-Indic/Persian digits, Urdu Presentation Forms-A, Unicode bidi isolates/ZWNJ/ZWJ, cluster-preserving RTL marks), optional runtime `dlopen("libharfbuzz.so.0")` OpenType GSUB/GPOS shaping + 64-face `FcFontSort` + on-demand `FcFontMatch`, and zero-dependency native Wayland client (`AF_UNIX`/`SCM_RIGHTS`/`memfd_create` double-buffered `wl_shm`, `xdg_toplevel`, `libxkbcommon.so.0` + evdev fallback, clipboard/DnD, cursor shape, `zxdg_decoration_manager_v1`, AT-SPI2 polling, automatic X11 fallback & `MODELDIVE_X11=1`).
- **UI polish**: dynamic `"Open…"` (`shell/topbar.rs`) and `"Choose…"`/`"Undo"`/`"Redo"` (`views/datatk.rs`) widths across all 25 languages; RTL LTR-isolate wrapping on `util::bytes` (`studio/src/util.rs`); 10 Algorithms courtyard sub-doors in `world3d_rooms.rs`.
