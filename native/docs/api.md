# ModelDive API and MCP

Every feature of the app is a **capability** in one catalog: a stable name (`model.open`,
`view.attention.select`, `jobs.cancel`, …), a version, typed JSON Schemas for its arguments and
result, a description written for a language-model reader, and flags (long-running, read-only,
writes a file, uses the network, model kinds it applies to). The catalog is generated from the
app itself — each view's `actions()` plus the app-level features — and the same list is served
four ways:

| surface | how |
|---|---|
| HTTP API | `POST /v1/call/<name>` on the local server (`modeldive serve`, or the window with the server on) |
| MCP | tools `<name with _ for .>` over stdio (`modeldive mcp`) or Streamable HTTP (`/mcp`) |
| command line | `modeldive call <name> --json '{…}' [--model PATH]`, `modeldive capabilities` |
| in-app assistant | its tool list is the catalog (tools that apply to the open model) |

`modeldive capabilities --json` (or `GET /v1/capabilities`) lists everything; `GET /openapi.json`
is an OpenAPI 3.1 document generated from the catalog.

## Running the server

- In the window: **Serve** view → *Turn on* (port 8765 by default; also Settings → Privacy & data → *Local API and MCP*, with the token's Copy button). The server acts on the live
  window: what an API client or agent changes (open a model, select a layer, run Attention) shows
  in the UI, and what you do in the UI is what the next call sees.
- Without a window: `modeldive serve [MODEL] [PORT]` (prints the endpoints on stderr) — a
  headless copy of the app that draws its views off screen only while work runs.
- MCP over stdio: `modeldive mcp [--model PATH]` — its own headless copy of the app; nothing but
  JSON-RPC is written to stdout, logs go to stderr.

The server listens on **127.0.0.1 only**. One port carries three things: the OpenAI-compatible
routes (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/detokenize`),
the capability API (`/v1/...`, `/openapi.json`) and MCP (`/mcp`). Every route but `/health`
needs a client token.

## Auth and safety

- **Client tokens.** Every route needs `Authorization: Bearer <token>` (OpenAI clients send their
  API key this way). Make one token per client — Settings → *API clients*, the Serve view's
  *Tokens* tab, `modeldive token create NAME --scopes read,run [--expires DAYS] [--rate N]`, or
  the `tokens.create` capability (admin scope). A token is shown once; only its SHA-256 is kept
  (`<settings>/secrets/clients.json`, 0600). Tokens can be renamed, re-scoped, revoked (they stop
  at once) and given an expiry; each has its own rate limit (calls per minute, default 600) and
  a last-used time. The app's own token (`modeldive token`, Keychain or
  `<settings>/secrets/api-token`) is the builtin client with every scope.
- **Scopes**, derived from each capability's catalog flags (so a new capability is covered when
  it is declared): `read` (read-only capabilities, resources, the capability list), `run` (view
  actions, runners, jobs, and the OpenAI routes), `modify` (`model.*`, `workspace.*`,
  `settings.*`, `views.*`, `history.*`, `results.*` that change state), `files` (also needed by
  anything that writes a file), `network` (also needed by anything that reaches the internet:
  the Hub, hosted inference), `admin` (`tokens.*` and `GET /v1/log`). A missing scope is 403
  `forbidden` over HTTP and a tool error (`isError`, code `forbidden`) over MCP.
- **Confirmation in the window.** When the window is open, a call from a client token that
  changes state, writes a file or reaches the network — and is not covered by a standing
  approval — shows a sheet in the window (which client, what, the arguments): *Allow once*,
  *Always allow* (this client, this capability) or *Deny*. Unanswered within 60 s
  (`MODELDIVE_CONFIRM_SECONDS`) it is denied (403 `denied` / tool error). The window keeps
  working meanwhile. The app token and local transports (stdio MCP, the CLI) are not asked.
- **Headless** (`modeldive serve`) never prompts: scopes alone decide. `--allow read,run` caps what
  any token may do on that server (the app token included); `modeldive mcp --allow …` limits
  the stdio server the same way.
- **Model routes without a key**: Settings → API clients / Serve → OpenAI, "Allow the model
  routes without a key on this computer" (`api_open_model_routes`, `serve --open-model-routes`);
  off by default. Only the OpenAI-compatible routes open up; the API and MCP still need tokens.
- Requests with an `Origin` header that is not this computer are refused (403), against DNS
  rebinding. No CORS headers are sent; `MODELDIVE_API_CORS=<origin>` allows exactly one origin.
- Limits: request head 32 KB, 100 headers, body 16 MB (413 beyond), 15 s to send a request,
  32 connections at once, 1,200 calls a minute (429 beyond). Every argument is checked against
  the capability's schema (unknown keys, types, ranges, enums) before the app sees it.
- Files: paths to read must exist (anything the app could open from its own open panel; never
  the app's private settings or secrets folder). Only capabilities marked *writes a file*
  (`snapshot.view` with `save_to`, `view.generate.save`) write, only to an absolute path the
  caller gives, and they refuse to replace an existing file unless `"overwrite": true`.
- No capability returns keys or tokens (`settings.get` leaves them out; `settings.set` cannot
  change them).
- Every call is logged with the client that made it (`http [name (id)]`, `mcp:<client> [name
  (id)]`), what, arguments shortened, status, time: the Serve view's *Calls* tab and
  `GET /v1/log` (admin scope).

## Calling

```sh
TOKEN=$(modeldive token create notebook --scopes read,run,modify | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
curl -s -X POST http://127.0.0.1:8765/v1/call/model.open -H "Authorization: Bearer $TOKEN" \
     -d '{"path": "hf://HuggingFaceTB/SmolLM2-135M-Instruct"}'
curl -s -X POST http://127.0.0.1:8765/v1/call/view.attention.select -H "Authorization: Bearer $TOKEN" \
     -d '{"layer": 3, "head": 5}'
curl -s http://127.0.0.1:8765/v1/snapshot/Attention.png?theme=dark -H "Authorization: Bearer $TOKEN" -o attention.png
```

The body is the arguments object; the response is the result object (pictures inline as base64
`image`, or raw from `/v1/snapshot/<view>.png`). Errors are typed:
`{"error": {"code": "invalid_arguments", "message": "…"}}` with codes `not_found` (404),
`invalid_arguments` (400), `no_model` / `not_applicable` / `busy` (409), `refused` /
`forbidden` (missing scope) / `denied` (the user said no in the window) (403),
`rate_limited` (429), `timeout` (504), `unavailable` (503), `cancelled`, `failed` (500).

### Jobs

Long capabilities (marked long-running) become **tasks**:

- By default the call waits for the result (up to `?timeout=` seconds, default 600).
- `?wait=0` answers `202 {"task": "t12", ...}` at once.
- `Accept: text/event-stream` streams the task: `progress` events (`{"progress": 0..1,
  "message"}`), `partial` (the view's context as it changes), `token` (text as it is written),
  `done`, then `result` (or `error`).
- `GET /v1/jobs` lists app jobs and API tasks; `GET /v1/jobs/t12` reads one;
  `GET /v1/jobs/t12/events` follows it (SSE, `?after=N` or `Last-Event-ID` resumes);
  `DELETE /v1/jobs/t12` cancels it (model work stops at its next check).

One model job runs at a time (the app's model queue); others wait their turn.

## MCP

Implemented from the specification, **revisions 2026-07-28 and 2025-11-25** (2025-06-18 and
2025-03-26 are accepted when a client asks for them). The server is dual-era: a request that
carries `_meta["io.modelcontextprotocol/protocolVersion"]` is served statelessly by 2026-07-28;
an `initialize` selects the legacy revisions for that session (HTTP) or process (stdio).

### Tool listing: full, short, paged, searchable (both revisions)

- `tools/list` lists every tool that applies to the open model (as before) plus two more:
  **`tools_search`** `{query?, view?, limit?}` returns matching tools with their input schemas
  (words matched against names, views, titles and descriptions; `view` alone lists that view's
  actions), and **`tools_call`** `{name, arguments}` runs any tool by name — the same scope gate,
  window confirmation and argument checks as calling it directly.
- **Short listing**: `MODELDIVE_MCP_TOOLS=core` on the server, or
  `_meta["io.modeldive/tools"] = "core"` on a `tools/list` request, lists only the core (≈20
  tools: `app_info`, `model_*`, `views_*`, `workspace_get`, `jobs_get`, plus the two above),
  about 3k tokens instead of ~99k for clients that pay for every listed tool. Every tool stays
  callable by its own name too.
- **Paging** (standard `cursor` / `nextCursor`): `MODELDIVE_MCP_PAGE_SIZE=N` pages the listing;
  a request that sends a `cursor` gets pages of N (100 when unset). With neither, the listing is
  one page, so clients that never page see everything as before.

### 2026-07-28 (stateless)

- No `initialize`: every request carries its version, `clientInfo` and `clientCapabilities` in
  `_meta`; an unknown version is `-32022 UnsupportedProtocolVersion` with `data.supported`
  (HTTP 400). `server/discover` returns `supportedVersions`, capabilities, instructions and
  `_meta["io.modelcontextprotocol/serverInfo"]`.
- Every result has `resultType: "complete"` and the server's identity in `_meta`; list and read
  results carry `ttlMs` and `cacheScope: "private"`. Resource not found is `-32602`.
- No `ping`, `logging/setLevel`, `resources/subscribe`: log messages flow only for a request
  that sets `_meta["io.modelcontextprotocol/logLevel"]`, on that request's stream.
- Streamable HTTP: no sessions (`MCP-Session-Id` is neither minted nor needed), no GET stream,
  no resumability (the revision removed `Last-Event-ID`). Every POST must send
  `MCP-Protocol-Version`, `Mcp-Method` and, for `tools/call` / `resources/read` / `prompts/get`,
  `Mcp-Name` (the `=?base64?…?=` form is decoded); a mismatch or a missing header is 400
  `-32020 HeaderMismatch`; an unknown method is 404 `-32601`. Closing a request's SSE stream
  cancels it (stdio: `notifications/cancelled`).
- `subscriptions/listen` (`notifications`: `toolsListChanged`, `resourcesListChanged`,
  `resourceSubscriptions`; `promptsListChanged` is not acknowledged — prompts never change)
  holds its response stream open: `notifications/subscriptions/acknowledged` first, then the
  change notifications, each tagged `_meta["io.modelcontextprotocol/subscriptionId"]`.
- Not implemented: the tasks extension, MRTR (`input_required`; no capability needs input
  from the client mid-call), `x-mcp-header`.
- **Authorization.** The revision's OAuth 2.1 flow (protected-resource metadata, an
  authorization server, client registration, `iss` checks) is for remote servers whose users
  sign in elsewhere. This server listens on 127.0.0.1 only and its user is the person at the
  computer, who makes tokens in the app: there is no authorization server to send a client to,
  and running one locally would add a browser round trip without adding a party to trust. The
  spec allows other credentials outside its HTTP authorization flow (and stdio uses none), so
  static, scoped, revocable bearer tokens are the mode here; a 401 carries
  `WWW-Authenticate: Bearer realm="modeldive"` and no `resource_metadata`, so OAuth clients
  stop instead of looking for an authorization server.

### 2025-11-25 (legacy)


- Lifecycle: `initialize` (capabilities: tools with `listChanged`, resources with `subscribe` and
  `listChanged`, prompts, logging), `notifications/initialized`, `ping`.
- Tools: the catalog's capabilities that apply to the open model, with input and output schemas
  and annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`).
  `tools/call` returns `structuredContent`, the same JSON as text, and an image block for
  snapshots and generated pictures; failures are tool errors (`isError: true`) the model can
  read. `notifications/tools/list_changed` is sent when the open model changes which tools
  apply. Tool names are the capability names with `_` for `.` (portable to every LLM API).
- Progress and cancellation: a `progressToken` in `_meta` gets `notifications/progress` from the
  task (fraction of 100, or a growing count with the latest text for token streams);
  `notifications/cancelled` cancels the task and no response is sent.
- Resources: `modeldive://model/overview`, `/config`, `/family`, `/tensors`,
  `modeldive://workspace`, `modeldive://results`, `modeldive://jobs`, and per view
  `modeldive://view/<view>/context` (text) and `modeldive://snapshot/<view>.png`; templates for
  those plus `modeldive://tensor/{name}` and `modeldive://results/{id}`. `resources/subscribe`
  sends `notifications/resources/updated` when a resource changes (checked when a call ran, a
  task ended or the Workspace changed, and every 5 s for other changes).
- Prompts: `explain_model`, `find_head_role`, `compare_checkpoints`, `benchmark_and_summarise`.
- Logging: after `logging/setLevel`, each tool call is reported as `notifications/message`.
- Streamable HTTP at `/mcp`: `initialize` returns an `MCP-Session-Id`; later requests must send
  it (400 without, 404 for an ended one); `GET /mcp` is the session's notification stream;
  `DELETE /mcp` ends it; an unsupported `MCP-Protocol-Version` header is 400. Requests that may
  report progress answer as an SSE stream (primed with an event id), others as JSON. The GET
  stream numbers its events `g-N` per session and keeps the last 256: a reconnect with
  `Last-Event-ID: g-N` replays what came after (a gap older than the buffer is reported as a
  warning message). A session belongs to the client token that made it.

### Client setup

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "modeldive": { "command": "/path/to/modeldive", "args": ["mcp"] } } }
```

Claude Code: `claude mcp add modeldive -- /path/to/modeldive mcp` (its own headless app), or to
share the window's session:
`claude mcp add --transport http modeldive http://127.0.0.1:8765/mcp --header "Authorization: Bearer <token>"`.

Other clients: Streamable HTTP URL `http://127.0.0.1:8765/mcp` with the bearer header, or the
stdio command. The Serve view's *Clients* tab shows these with the real path and a Copy button.

## How a view's actions become capabilities

A view lists its actions in `View::actions()` as typed `ActionSpec`s (`catalog/spec.rs`):

```rust
A::new("select", mark("Choose a layer, head …"), "Choose the layer and head to show …")
    .int("layer", "Layer, from 0.").range(0.0, 4096.0)
    .choice("part", "Which attention.", &["encoder", "decoder", "cross"])
```

That one declaration is the command palette entry, the capability `view.attention.select`, its
OpenAPI operation, the MCP tool `view_attention_select` and an assistant tool; `act()` still
receives the arguments as JSON (already checked against the schema). A test
(`crates/cli/tests/catalog_guard.rs`) fails if a view action is missing from any surface or
lacks a description or schema.

## Capability reference

Generated from the catalog (`modeldive capabilities --markdown`). Each capability is `POST /v1/call/<name>` over HTTP, the MCP tool `<name with _ for .>`, and `modeldive call <name>`.

### app

#### `app.info` — About the app

What is running: app version, the catalog version, whether a model is open and which, whether this is the window or a headless server.

*read-only, works with no model open*

#### `app.sleep` — Wait (test job)

A job that only waits, reporting progress every 50 ms: for checking a client's progress display and cancellation.

*long-running (a job with progress), read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `ms` | integer (1–600000) |  | How long (default 2000). |

### model

#### `model.open` — Open a model

Open a model: a file or folder (any format the app reads: safetensors, GGUF, ONNX, PyTorch, TF, Core ML…), an archive (zip, tar…, with an optional member inside it), or a Hugging Face model as hf://owner/repo[@rev][/file] (weights stay remote). The open model is what every view and runner works on; it replaces the one open now.

*long-running (a job with progress), works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | File, folder, archive, or hf:// spec. |
| `member` | string |  | Inside an archive: the member (path in the archive) to open. |

#### `model.close` — Close the model

Close the open model (nothing is open afterwards).

#### `model.current` — The open model

The open model's overview: name, path, what runs it, and the summary (architecture, parameter count, layers, heads, vocabulary, file format, quantisation).

*read-only*

#### `model.config` — Model config

The open model's configuration (config.json or the format's metadata).

*read-only*

#### `model.family` — Model family

Which model family the open model belongs to (Llama, Qwen, BERT, ViT, Stable Diffusion…), with the evidence for and against.

*read-only*

#### `model.hardware` — Hardware estimate

Memory the open model needs: weights, what running it adds (KV cache, activations), what a model job needs free now, and this computer's memory.

*read-only*

### views

#### `views.list` — List views

The app's views: name, section, hint, whether each applies to the open model, and its actions (capability names).

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `all` | boolean |  | Include views that do not apply to the open model. |

#### `views.current` — Current view

Which view is showing, with what it shows (its context).

*read-only, works with no model open*

#### `views.context` — Read a view

What a view is showing, in words and numbers (what the assistant reads), without switching to it.

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `view` | string | yes | View name, e.g. Attention, Logit lens, Tensors. |

#### `views.open` — Open a view

Switch to a view and carry a selection there (the app's hand-off, 'Open in…'): the fields are written into the Workspace; run starts the view's work at once.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string | yes | View name. |
| `layer` | integer (0–1000000) |  | Layer, from 0. |
| `head` | integer (0–1000000) |  | Head, from 0. |
| `unit` | integer (0–1000000000) |  | Unit (neuron, channel, node), from 0. |
| `token` | integer (0–10000000) |  | Token position, from 0. |
| `tensor` | string |  | Tensor name. |
| `prompt` | string |  | The prompt every view shares. |
| `file` | path |  | An input file (picture, audio, CSV) the views share. |
| `dataset` | string |  | Dataset path or id. |
| `row` | integer (0–1000000000000) |  | Dataset row. |
| `term` | string |  | A glossary term id (Tutorial). |
| `run` | boolean |  | Start the view's work at once. |

### history

#### `history.back` — Back

Go back to the previous view and selection (⌘[).

*works with no model open*

#### `history.forward` — Forward

Go forward again (⌘]).

*works with no model open*

### workspace

#### `workspace.get` — Read the Workspace

The shared selection every view uses: layer, head, unit, token, tensor, prompt, input file, dataset and row, last result.

*read-only, works with no model open*

#### `workspace.set` — Set the Workspace

Change the shared selection (only the fields given). Views follow it: layer 3 here is layer 3 in Attention, Heads, Logit lens…

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer (0–1000000) |  | Layer, from 0. |
| `head` | integer (0–1000000) |  | Head, from 0. |
| `unit` | integer (0–1000000000) |  | Unit (neuron, channel, node), from 0. |
| `token` | integer (0–10000000) |  | Token position, from 0. |
| `tensor` | string |  | Tensor name. |
| `prompt` | string |  | The prompt every view shares. |
| `file` | path |  | An input file (picture, audio, CSV) the views share. |
| `dataset` | string |  | Dataset path or id. |
| `row` | integer (0–1000000000000) |  | Dataset row. |

### jobs

#### `jobs.list` — List jobs

Background work: the app's jobs (model loading, runs, benchmarks) with progress, and the API's tasks.

*read-only, works with no model open*

#### `jobs.get` — Read a job

One API task: status, progress, message, and its result once done.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Task id (t12) or app job id. |

#### `jobs.cancel` — Cancel a job

Cancel an API task (t12) or an app job by id; a running model job stops at its next check.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Task id (t12) or app job id. |

### results

#### `results.list` — List results

Stored runs (benchmarks, generations, perplexity, …), newest first.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `kind` | string |  | Only this kind (benchmark, generation, perplexity…). |
| `limit` | integer (1–1000) |  | How many (default 50). |

#### `results.get` — Read a result

One stored run by id.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | The record id. |

#### `results.compare` — Compare results

Line up the metrics two stored runs share: both values and the change.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `a` | string | yes | First record id. |
| `b` | string | yes | Second record id. |

### snapshot

#### `snapshot.view` — Snapshot a view

A picture (PNG) of any view as the app draws it, at a size, theme and language you choose; optionally saved to a file. The current view is restored afterwards.

*read-only, writes a file, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string |  | View name (default: the current one). |
| `width` | integer (320–3840) |  | Width in points (default 1280). |
| `height` | integer (240–2400) |  | Height in points (default 800). |
| `scale` | integer (1–2) |  | Pixels per point, 1 or 2 (default 1). |
| `theme` | one of `light`, `dark` |  | Light or dark (default: the app's). |
| `language` | string |  | Interface language code (en, ar, fr, ja…); default the app's. |
| `settle_ms` | integer (0–600000) |  | Wait up to this long for the view's work to finish first (default 0; in the window a busy view makes the call a task that waits for it). The result says settled, or status still_running with the running job ids. |
| `save_to` | path |  | Also write the PNG here (absolute path). |
| `overwrite` | boolean |  | Replace an existing file at save_to. |

### assistant

#### `assistant.open` — Open the assistant

Show or hide the window's assistant panel; optionally put a question in its input (editable), attach the current view's context (what its "Ask AI" button does), and send it.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `open` | boolean |  | Show (default) or hide the panel. |
| `question` | string |  | A question to put in the input. |
| `about_view` | boolean |  | Attach the current view's context, as the view header's Ask AI does. |
| `send` | boolean |  | Send the question at once. |
| `stop` | boolean |  | Stop the answer being written, as the panel's Stop button does. |
| `confirm` | one of `allow`, `always`, `deny` |  | Answer the assistant's held tool calls (those that write files, use the network or change settings), as its Allow / Always / Deny buttons do. |

#### `assistant.state` — Assistant state

The assistant panel as the user sees it: open or not, its button's state (Closed, Open, Thinking, NeedsSetup), provider and model, suggested questions, the input and attachment, and the conversation with each tool call as a step.

*read-only, works with no model open*

### settings

#### `settings.get` — Read settings

The app's settings (appearance, threads, sampling defaults, language, API server…). Keys and tokens are never included.

*read-only, works with no model open*

#### `settings.set` — Change a setting

Change one setting (not keys or tokens). Keys: appearance (0 system, 1 light, 2 dark), threads, temperature, max_tokens, live_pace, live_guesses, record_fps, record_scale, record_folder, assistant_tools, assistant_sees_view, recent_limit, language, western_digits, hub_cache_mb, api_enabled, api_port.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `key` | one of `appearance`, `threads`, `temperature`, `max_tokens`, `live_pace`, `live_guesses`, `record_fps`, `record_scale`, `record_folder`, `assistant_tools`, `assistant_sees_view`, `recent_limit`, `language`, `western_digits`, `hub_cache_mb`, `api_enabled`, `api_port` | yes | The setting. |
| `value` | JSON | yes | Its new value. |

### hub

#### `hub.search` — Search the Hub

Search Hugging Face models by words, optionally by task (pipeline tag) and library.

*long-running (a job with progress), read-only, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `query` | string | yes | Words to search for. |
| `task` | string |  | Pipeline tag, e.g. text-generation. |
| `library` | string |  | Library, e.g. transformers, gguf. |
| `sort` | one of `downloads`, `likes`, `trendingScore`, `lastModified` |  | Order. |
| `limit` | integer (1–100) |  | How many (default 20). |

#### `hub.info` — Hub repository

A Hugging Face model repository: files with sizes, tags, library, licence, gated or not, downloads, likes.

*long-running (a job with progress), read-only, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `repo` | string | yes | owner/name. |
| `revision` | string |  | Branch, tag or commit (default main). |

### tensors

#### `tensors.list` — List tensors

The open model's weight tensors: name, shape, storage type, element count.

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `filter` | string |  | Only names containing this. |
| `offset` | integer (0–10000000) |  | Skip this many. |
| `limit` | integer (1–5000) |  | How many (default 100). |

#### `tensors.stats` — Tensor statistics

Statistics of one weight tensor: mean, standard deviation, min, max, zeros, norm, outliers, histogram.

*long-running (a job with progress), read-only*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The tensor's name. |

#### `tensors.data` — Tensor values

Values of one weight tensor (as 32-bit floats, dequantised), a range in its flattened order.

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The tensor's name. |
| `start` | integer (0–1000000000000000) |  | First element (default 0). |
| `count` | integer (1–65536) |  | How many (default 64, at most 65536). |

### runner

#### `runner.generate` — Generate text

Run the open language model on a prompt and return what it writes (greedy unless a temperature is given), with how sure it was of each token. Tokens stream as events.

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string | yes | The prompt. |
| `max_tokens` | integer (1–4096) |  | Most tokens to write (default 60). |
| `chat` | boolean |  | Wrap the prompt in the model's chat template (default true). |
| `temperature` | number (0–5) |  | Sampling temperature (0 = greedy, the default). |
| `seed` | integer (0–9000000000000000) |  | Random seed for sampling. |

#### `runner.next_token` — Next-token guesses

The open language model's most likely next tokens after a text, with probabilities.

*long-running (a job with progress), read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text so far. |
| `top` | integer (1–100) |  | How many (default 10). |

#### `runner.logit_lens` — Logit lens

What each layer would predict as the next token after a text (the logit lens), to see where the answer forms.

*long-running (a job with progress), read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text so far. |
| `top` | integer (1–20) |  | Guesses per layer (default 3). |

#### `runner.attention` — Attention summary

For the last token of a text, which earlier tokens each layer attends to most (averaged over heads).

*long-running (a job with progress), read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |
| `layers` | string |  | 'all', a list such as '0,5,10', or empty for every few layers. |

### tokenizer

#### `tokenizer.encode` — Tokenize

Split a text into the open model's tokens: language models, encoders, encoder–decoders, CLIP/SigLIP text towers, vision–language models and Whisper.

*long-running (a job with progress), read-only* For: text-generation, text-encoder, text-to-text, speech-to-text, vision, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |
| `special` | boolean |  | Include the start/end tokens the model adds (default false). |

#### `tokenizer.decode` — Detokenize

Turn token ids back into text with the open model's tokenizer (any kind that has one).

*long-running (a job with progress), read-only* For: text-generation, text-encoder, text-to-text, speech-to-text, vision, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `ids` | JSON |  | Token ids (a list of integers). |

### runner

#### `runner.encode` — Encode text

Run the open encoder model (BERT family) on a text, or a pair: embeddings, fill-mask guesses, class probabilities, tagged spans or an answer span, by the model's task.

*long-running (a job with progress), read-only* For: text-encoder.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |
| `pair` | string |  | A second text (pair tasks). |

#### `runner.classify` — Classify a picture

Classify a picture with the open image classifier (ViT, DeiT, DINOv2, BEiT): the top labels with probabilities.

*long-running (a job with progress), read-only* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The picture. |

#### `runner.text_to_text` — Text to text

Run the open encoder–decoder model (Marian, T5, BART, mBART, Pegasus, NLLB…) on a text: translate, summarise or answer. Options are transformers' generate arguments (num_beams, max_new_tokens, src_lang, tgt_lang, …).

*long-running (a job with progress), read-only* For: text-to-text.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The input text. |
| `options` | JSON |  | Generate options as a JSON object. |

#### `runner.look` — Ask about a picture

Ask the open vision–language model (SmolVLM, LLaVA, Qwen2-VL, PaliGemma) a question about a picture; greedy unless a temperature is given. Tokens stream as events.

*long-running (a job with progress), read-only* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The picture. |
| `question` | string | yes | The question. |
| `max_tokens` | integer (1–1024) |  | Most tokens to write (default 64). |
| `temperature` | number (0–5) |  | Sampling temperature (0 = greedy, the default). |
| `top_k` | integer (0–1000) |  | Keep the k most likely tokens (0 = off). |
| `top_p` | number (0.01–1) |  | Nucleus probability (default 1). |
| `seed` | integer (0–9000000000000000) |  | Random seed for sampling. |

#### `runner.predict` — Predict on rows

Run the open network (tabular models: scikit-learn, XGBoost, LightGBM, CatBoost, ONNX-ML, small MLPs) on rows of numbers. Each row is one example.

*long-running (a job with progress), read-only* For: network.

| argument | type | required | description |
|---|---|---|---|
| `rows` | JSON |  | Rows: a list of lists of numbers. |
| `file` | path |  | Or a CSV file of rows (a header line is skipped). |

### tokens

#### `tokens.list` — List client tokens

The client tokens (never the tokens themselves, which are kept hashed): name, scopes, expiry, last use, revoked or not.

*read-only, works with no model open*

#### `tokens.create` — Make a client token

Make a named client token with scopes (read, run, modify, files, network, admin), an optional expiry in days and a rate limit. The token is in the result once and never again.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | A name for the client (1 to 80 characters). |
| `scopes` | list of strings |  | Scopes: any of read, run, modify, files, network, admin (default read, run). |
| `expires_days` | number (0.001–3650) |  | Expire after this many days (default never). |
| `rate_per_minute` | integer (1–100000) |  | Calls per minute allowed (default 600). |

#### `tokens.rename` — Rename a client token

Give a client token a new name.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | The client id (c…). |
| `name` | string | yes | The new name. |

#### `tokens.scopes` — Change a token's scopes

Replace a client token's scopes.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | The client id. |
| `scopes` | list of strings | yes | The new scopes. |

#### `tokens.revoke` — Revoke a client token

Revoke a client token: it stops working at once.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | The client id. |

### pipeline

#### `pipeline.list` — List pipelines

The built-in pipeline templates (id, title, description) and the pipelines saved from the canvas (name, path).

*read-only, works with no model open*

#### `pipeline.validate` — Check a pipeline

Check a pipeline without running it: unknown blocks, wires of the wrong type, loops, inputs with no value. Returns the issues and the order the blocks would run in.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A pipeline file (.mdpipe). |
| `template` | one of `quantise_fidelity_bench`, `finetune_lora_export`, `direction_edit_compare`, `dataset_classifier` |  | A built-in template instead of a file. |
| `pipeline` | JSON |  | The pipeline itself, as JSON (the .mdpipe format), instead of a file. |
| `record` | string |  | Replay the pipeline stored with this results-store record (a pipeline run). |
| `set` | JSON |  | Values for Parameter blocks by name, e.g. {"model": "/models/qwen"}. |

#### `pipeline.run` — Run a pipeline

Run a pipeline (a file, a template, inline JSON, or one stored with a past run) as a graph: blocks in dependency order, one call at a time through the catalog (one model job at a time), unchanged blocks from the cache. Progress names the block running; the result has each block's status, error and outputs. The run is stored in the results store with the graph, so it can be replayed (record).

*long-running (a job with progress), works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A pipeline file (.mdpipe). |
| `template` | one of `quantise_fidelity_bench`, `finetune_lora_export`, `direction_edit_compare`, `dataset_classifier` |  | A built-in template instead of a file. |
| `pipeline` | JSON |  | The pipeline itself, as JSON (the .mdpipe format), instead of a file. |
| `record` | string |  | Replay the pipeline stored with this results-store record (a pipeline run). |
| `set` | JSON |  | Values for Parameter blocks by name, e.g. {"model": "/models/qwen"}. |
| `target` | one of `all`, `only`, `upto` |  | all (default), only (one block, inputs from this session's last run) or upto (a block and what it depends on). |
| `node` | integer (0–1000000000) |  | The block id for target only / upto. |
| `store` | boolean |  | Keep the run in the results store (default true). |

#### `pipeline.export_script` — Export a pipeline as a script

Export a pipeline as a shell script of `modeldive call` lines: the calls of a stored run (record) exactly, or a dry run of the graph. Optionally written to a file.

*writes a file, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A pipeline file (.mdpipe). |
| `template` | one of `quantise_fidelity_bench`, `finetune_lora_export`, `direction_edit_compare`, `dataset_classifier` |  | A built-in template instead of a file. |
| `pipeline` | JSON |  | The pipeline itself, as JSON (the .mdpipe format), instead of a file. |
| `record` | string |  | Replay the pipeline stored with this results-store record (a pipeline run). |
| `set` | JSON |  | Values for Parameter blocks by name, e.g. {"model": "/models/qwen"}. |
| `save_to` | path |  | Also write the script here. |
| `overwrite` | boolean |  | Replace an existing file. |

#### `pipeline.run_script` — Run a pipeline script

Run a script of `modeldive call` lines (as pipeline.export_script writes) in this app session, in order, stopping at the first failure.

*long-running (a job with progress), works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | The script file. |
| `text` | string |  | The script itself, instead of a file. |

### view

#### `view.overview.read` — Read the overview

The open model's summary as the Overview shows it: name, path, size on disk, kind, architecture, parameters, number types, its settings. (View "Overview": What this file is: size, number types, kind of model and its settings.)

*read-only*

#### `view.overview.settings` — Show all settings

Show every setting of the model's config in the Overview (or only the first 14). (View "Overview": What this file is: size, number types, kind of model and its settings.)

| argument | type | required | description |
|---|---|---|---|
| `all` | boolean | yes | Show all. |

#### `view.overview.term` — Explain a term

Open the Tutorial's glossary card for a term the Overview links (e.g. attention, quantization). (View "Overview": What this file is: size, number types, kind of model and its settings.)

| argument | type | required | description |
|---|---|---|---|
| `term` | string | yes | The glossary term id. |

#### `view.overview.live` — Watch it run

Open Live network, which runs the model step by step (for networks). (View "Overview": What this file is: size, number types, kind of model and its settings.)

#### `view.tensors.select` — Select a tensor

Select a weight tensor (sets the Workspace tensor). (View "Tensors": Every weight matrix: its shape and type, its values, a picture of it and its spectrum.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The tensor's full name. |

#### `view.tensors.filter` — Filter the tensors

Filter the tensor list by a substring of the name. (View "Tensors": Every weight matrix: its shape and type, its values, a picture of it and its spectrum.)

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | Substring (empty shows all). |

#### `view.tensors.tab` — Show values, picture or spectrum

Show one tab of the chosen tensor: its value statistics, a picture of the matrix, or its singular-value spectrum. (View "Tensors": Every weight matrix: its shape and type, its values, a picture of it and its spectrum.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | integer (0–2) | yes | 0 values, 1 picture, 2 spectrum. |

#### `view.architecture.read` — Read the architecture

The model's family, its sizes (dimensions), the stack from input to output and the techniques it uses, as data. (View "Architecture": How the model is built: its family, sizes, the order of its parts and the techniques it uses.)

*read-only*

#### `view.architecture.open` — Open a layer elsewhere

Take a layer of the repeated block to a view that looks inside it. (View "Architecture": How the model is built: its family, sizes, the order of its parts and the techniques it uses.)

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer (0–1000000) | yes | Layer, from 0. |
| `view` | one of `Attention`, `Heads`, `Logit lens`, `Tensors` | yes | Where. |

#### `view.architecture_map.read` — Read the map

The architecture map of what is shown (the open model, an example, or a watched file) as data: every file's regions with byte offsets, tensors with their place and alignment, layers, quantisation block layouts. (View "Architecture map": How the model is stored on disk, byte by byte.)

*read-only, works with no model open*

#### `view.architecture_map.template` — Show an example format

Show a generated tiny example model in one format, with its guided walkthrough (works with no model open). step: 1-based walkthrough step. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | one of `gguf`, `safetensors`, `hf_gptq`, `mlx`, `pytorch`, `onnx`, `npy` | yes | Which example. |
| `step` | integer |  | Walkthrough step (1-based). |

#### `view.architecture_map.step` — Go to a walkthrough step

Go to a step of the example's walkthrough (1-based); selects and zooms to the region it explains. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `step` | integer (1–20) | yes | 1-based step. |

#### `view.architecture_map.model` — Show the open model's map

Go back from an example or a watched file to the map of the open model. (View "Architecture map": How the model is stored on disk, byte by byte.)

#### `view.architecture_map.file` — Choose a file of the model

Choose which file of a multi-file model the strip shows, by index (0-based) or by name. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `file` | JSON | yes | Index or name. |

#### `view.architecture_map.select` — Select a region or tensor

Select a region and zoom to it: by tensor name (any file), or by kind and label prefix in the chosen file, or by byte offset in the chosen file. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string |  | Tensor name. |
| `kind` | one of `magic`, `header`, `metadata`, `tokenizer`, `table`, `padding`, `tensor`, `index`, `config`, `graph`, `container`, `other` |  | Region kind. |
| `label` | string |  | Label prefix (with kind). |
| `offset` | integer |  | A byte offset in the chosen file. |

#### `view.architecture_map.layer` — Select a layer

Highlight the tensors of one logical layer, by its key (e.g. blk.3, model.layers.3, embedding, output) or by number. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `layer` | JSON | yes | Key or number. |

#### `view.architecture_map.zoom` — Zoom the byte strip

Zoom the strip: factor (1 = whole file) and optionally centre it on a byte offset. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `factor` | number (1–1000000000000) | yes | Zoom factor, 1 or more. |
| `offset` | integer |  | Byte to centre on. |

#### `view.architecture_map.watch` — Watch a file being written

Follow a file live as a conversion writes it: the map is rebuilt as it grows, newly written bytes light up, declared but unwritten regions are hatched. An empty path stops watching. (View "Architecture map": How the model is stored on disk, byte by byte.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | The file to watch. |

#### `view.architecture_map.open_tensor` — Open the chosen tensor in Tensors

Open the selected (or named) tensor in the Tensors view (open model only). (View "Architecture map": How the model is stored on disk, byte by byte.)

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string |  | Tensor name (default: the selected region's). |

#### `view.architecture_map.open_layer` — Open the chosen layer in Architecture

Open the selected layer in the Architecture view (open model only). (View "Architecture map": How the model is stored on disk, byte by byte.)

#### `view.health.check` — Check every tensor

Read every weight tensor once: broken values (NaN/Inf), empty or dead tensors, extreme outliers, and measures per layer. (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

*long-running (a job with progress)*

#### `view.health.metric` — Chart a measure

Chart one measure through the layers: std (spread), abs_mean (mean size), max (largest), excess_kurtosis (tails) or l2_norm (length). (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

| argument | type | required | description |
|---|---|---|---|
| `metric` | one of `std`, `abs_mean`, `max`, `excess_kurtosis`, `l2_norm` | yes | The measure. |

#### `view.health.read` — Read the report

The health report as data (problems and the charted measure per role and layer). (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

*read-only*

#### `view.health.open` — Open a tensor in Tensors

Open a tensor named in the report in the Tensors view. (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string | yes | The tensor's name. |

#### `view.health.tab` — Show report or spectra

Switch the Health view between the tensor report and the weight spectra (WeightWatcher-style). (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `report`, `spectra` | yes | report or spectra. |

#### `view.health.spectra` — Compute weight spectra

Singular-value spectra of every weight matrix: power-law alpha of the eigenvalue tail, stable rank, eigenvalues outside the Marchenko–Pastur bulk (spikes), per layer. (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

*long-running (a job with progress)*

#### `view.experts.compare` — Compare the experts

Find the experts and compare them layer by layer (cosine similarity of their weights). (View "Experts": For mixture-of-experts models: where the experts are and how alike they are.)

*long-running (a job with progress)*

#### `view.experts.layer` — Choose a layer

Show one layer's expert × expert similarity and each expert's distinctness. (View "Experts": For mixture-of-experts models: where the experts are and how alike they are.)

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000) | yes | Index into the MoE layers (0 = the first MoE layer). |

#### `view.experts.read` — Read the experts

The experts found and how alike they are, as data. (View "Experts": For mixture-of-experts models: where the experts are and how alike they are.)

*read-only*

#### `view.experts.open` — Open the layer elsewhere

Open the chosen layer in Routing or Tensors. (View "Experts": For mixture-of-experts models: where the experts are and how alike they are.)

| argument | type | required | description |
|---|---|---|---|
| `view` | one of `Routing`, `Tensors` | yes | Where. |

#### `view.embeddings.table` — Choose the embedding table

Show the rows of another embedding table (a 2-D weight tensor whose rows are tokens or classes) and project them again. (View "Embeddings": Every token as a point: tokens the model treats alike sit close together.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The tensor's name (see tensors.list). |

#### `view.embeddings.find` — Find a token in the map

Find a token by its text, focus it and list its nearest tokens (cosine similarity of the embedding rows). (View "Embeddings": Every token as a point: tokens the model treats alike sit close together.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The token text (exact match first, then contains). |

#### `view.embeddings.focus` — Focus a row

Focus one row of the embedding table by its index and list its nearest rows. (View "Embeddings": Every token as a point: tokens the model treats alike sit close together.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `row` | integer (0–1000000000) | yes | Row index (token id). |

#### `view.embeddings.layout` — 3D or flat

Draw the map in 3D (drag to turn) or flat (the first two directions). (View "Embeddings": Every token as a point: tokens the model treats alike sit close together.)

| argument | type | required | description |
|---|---|---|---|
| `layout` | one of `3d`, `flat` | yes | The layout. |

#### `view.embeddings.read` — Read the map

The projection's summary, the focus and its neighbours, as data. (View "Embeddings": Every token as a point: tokens the model treats alike sit close together.)

*read-only*

#### `view.tokenizer.encode` — Cut text into tokens

Put text in the Tokenizer view and cut it into the model's tokens; the result lists every token's id and text piece. (View "Tokenizer": How text is cut into the pieces the model reads.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |

#### `view.tokenizer.select` — Select a token

Select one token of the text (the selection is shared: Attention, Logit lens… follow it). (View "Tokenizer": How text is cut into the pieces the model reads.)

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000000) | yes | Token index in the text, from 0 (start tokens not counted). |

#### `view.tokenizer.ids` — Token ids

The token ids of the text shown (what Copy ids copies). (View "Tokenizer": How text is cut into the pieces the model reads.)

*read-only*

#### `view.tutorial.glossary` — Show the glossary

Show the Tutorial's glossary of terms. (View "Tutorial": An animated course about the open model, built from its own numbers, with a glossary of every term.)

#### `view.tutorial.open_lesson` — Open a lesson

Open a Tutorial lesson by title (or part of it) or by number, and play it. (View "Tutorial": An animated course about the open model, built from its own numbers, with a glossary of every term.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Lesson title, part of it, or its number from 1. |

#### `view.tutorial.open_term` — Open a glossary term

Show one glossary term's card. (View "Tutorial": An animated course about the open model, built from its own numbers, with a glossary of every term.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The term's id or name, e.g. attention or logit lens. |

#### `view.live.run` — Run the prompt live

Run a prompt in the Live view so the user can watch the model work, token by token (or step by step for diffusion and contrastive models). (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

*long-running (a job with progress)* For: text-generation, text-to-text, speech-to-text, vision, image-generation, rl-policy, time-series, graph, generative, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The prompt. |
| `seed` | integer (0–9000000000000000) |  | GAN and flow models: the seed whose sample to replay. |

#### `view.live.options` — Set Live's options

Language models in Live: the sampling temperature and how many layers' guesses (logit lens) to show — 0 off, 1 some, 2 every layer. Applies to the next run. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, vision, image-generation, rl-policy, time-series, graph, generative, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `temperature` | number |  | 0 to 1.5. |
| `guesses` | integer (0–2) |  | 0 off, 1 some, 2 every layer. |

#### `view.live.stop` — Stop the run

Stop the Live run in progress. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, vision, image-generation, rl-policy, time-series, graph, generative, not-runnable.

#### `view.live.forecast` — Replay a forecast live

Time-series forecasters: forecast the series (a CSV or the built-in example) and replay it step by step — the context window sweeping over the pieces, the fan growing, attention arcs. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, vision, image-generation, rl-policy, time-series, graph, generative, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `seed` | integer |  | Sampling seed. |
| `file` | path |  | A CSV to forecast (optional). |

#### `view.live.episode` — Run an episode

RL policies: run one seeded episode in a built-in environment (CartPole-v1, MountainCar-v0, Pendulum-v1, Acrobot-v1, GridWorld-5x5) and replay it. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, vision, image-generation, rl-policy, time-series, graph, generative, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `env` | string |  | Environment id; default: the one the policy fits. |
| `seed` | integer |  | Reset seed (Gymnasium-exact). |

#### `view.encode.run` — Encode

Run the open encoder model (BERT-style: embeddings, fill-mask, classification, tagging, answers) on a text; the result's context lists what it found. (View "Encode": Fill in masked words, classify, tag, answer or compare sentences, and watch all tokens refine together layer by layer.)

*long-running (a job with progress)* For: text-encoder.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |
| `other` | string |  | A second text for pair tasks (similarity, cross-encoders, a question's context). |

#### `view.encode.tab` — Choose a task tab

Show one of the Encode tabs. (View "Encode": Fill in masked words, classify, tag, answer or compare sentences, and watch all tokens refine together layer by layer.)

** For: text-encoder.

| argument | type | required | description |
|---|---|---|---|
| `tab` | string | yes | Tab name or its start: Embed, Similar, Fill mask, Classify, Tag, Rerank. |

#### `view.encode.rerank` — Rerank candidates for a query

Score candidate passages against a query and order them (rerankers and embedders). (View "Encode": Fill in masked words, classify, tag, answer or compare sentences, and watch all tokens refine together layer by layer.)

*long-running (a job with progress)* For: text-encoder.

| argument | type | required | description |
|---|---|---|---|
| `query` | string | yes | The query. |
| `candidates` | list of strings | yes | The passages to rank. |

#### `view.text_to_text.run` — Run the text-to-text model

Encoder-decoder models (Marian, T5, BART, NLLB…): translate, summarise or answer a text; the context then holds the output. (View "Text to text": Translate, summarise or prompt an encoder-decoder model and watch the decoder read the source: beams, cross-attention, layer guesses and confidence.)

*long-running (a job with progress)* For: text-to-text.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string | yes | The input text. |
| `beams` | integer (1–8) |  | Beam search width. |
| `task` | one of `translate`, `summarise`, `summarize`, `prompt` |  | What to do with the text. |

#### `view.listen.transcribe` — Transcribe a recording

Transcribe (or translate into English) an audio file and watch the model hear it; the result has the text, the language and each token's time and confidence. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

*long-running (a job with progress)* For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | The audio file (wav, mp3, m4a, aiff…; default: the one in the view). |
| `translate` | boolean |  | Translate into English instead of transcribing. |

#### `view.listen.file` — Choose the recording

Put an audio file in the Listen view without starting. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

** For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The audio file. |

#### `view.listen.translate` — Translate into English

Switch between transcribing and translating into English. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

** For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Translate. |

#### `view.listen.timestamps` — Write timestamps

Whisper: write timestamp tokens, so the transcript comes in timed segments. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

** For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Timestamps. |

#### `view.listen.frame` — Follow a frame

wav2vec 2.0 / HuBERT / WavLM: show the attention from the frame nearest this time. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

** For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `seconds` | number | yes | Time in the recording, in seconds. |

#### `view.listen.labels` — Set the zero-shot labels

CLAP: the labels to classify the recording into (and the template each is read through), scored now if a recording was heard. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

*long-running (a job with progress)* For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `labels` | string |  | Labels, one per line (or separated by \|). |
| `template` | string |  | The sentence each label goes into, {} standing for the label (default "This is a sound of {}."). |

#### `view.listen.similarity` — Compare a text with the recording

CLAP: the cosine between the recording's embedding and any text's. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

*long-running (a job with progress)* For: speech-to-text.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |

#### `view.listen.stop` — Stop listening

Stop the transcription running in the view. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

** For: speech-to-text.

#### `view.listen.read` — Read the transcript

The transcript, language and timed tokens, as data. (View "Listen": Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found.)

*read-only* For: speech-to-text.

#### `view.speak.speak` — Speak the text

Synthesise speech from text with the open text-to-speech model (VITS / MMS-TTS, or SpeechT5 with a speaker x-vector). Zero noise by default, so the same text always gives the same sound. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | What to say (default: the text in the view). |
| `natural` | boolean |  | Use the model's own noise scales (a more natural, varied voice). |
| `rate` | number (0.25–4) |  | Speaking rate (1 = the model's own). |
| `seed` | integer |  | Noise seed when natural (VITS) or the pre-net dropout seed (SpeechT5). |
| `prenet_dropout` | boolean |  | SpeechT5: keep the pre-net dropout at inference (as released; off = fully deterministic). |
| `speaker_file` | path |  | SpeechT5: a speaker x-vector (JSON array, .npy or raw f32); default the one next to the model. |

#### `view.speak.play` — Play the speech

Play (or stop) the last synthesis with the system player. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

#### `view.speak.save` — Save as WAV

Write the last synthesis to a 16-bit WAV file. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | Where to write it (.wav). |

#### `view.speak.read` — Read the speech

The last synthesis: ids, each character's time span and the audio length. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*read-only*

#### `view.speak.compose` — Compose music

MusicGen: generate music from a text prompt (T5 text encoder, a decoder over EnCodec codebooks with the delay pattern, classifier-free guidance, top-k sampling). The token grid fills while it runs; then play or save it. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | Describe the music (default: the prompt in the view). |
| `seconds` | number (0.5–30) |  | Length of the clip in seconds. |
| `guidance` | number (1–10) |  | Classifier-free guidance scale (1 = off; MusicGen's default 3). |
| `temperature` | number (0.1–2) |  | Sampling temperature. |
| `top_k` | integer |  | Sample among the k most likely tokens (250 by default). |
| `seed` | integer |  | Sampling seed (ModelDive's own generator). |
| `greedy` | boolean |  | Always take the most likely token (no sampling). |

#### `view.forecast.forecast` — Forecast the series

Forecast the loaded series (a CSV, or the built-in example) with the open time-series model. Samples paths for probabilistic models; quantiles 5/10/50/90/95. (View "Forecast": Forecast a time series from a CSV: a quantile fan over the history, each step's distribution, and what the model read.)

** For: time-series.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | A CSV to load first (optional). |
| `target` | string |  | Target column name (default: the last numeric column). |
| `time` | string |  | Time column name (default: the first column of dates). |
| `horizon` | integer |  | Steps ahead (default: the model's prediction length). |
| `samples` | integer |  | Sample paths (1–1000). |
| `seed` | integer |  | Sampling seed. |
| `context` | integer |  | Use at most this many past steps (0 = the model's own). |
| `holdout` | boolean |  | Hold back the last `horizon` values and draw them as truth (a back-test). |

#### `view.forecast.step` — Select a forecast step

Select the forecast step whose distribution and attention Look inside shows. (View "Forecast": Forecast a time series from a CSV: a quantile fan over the history, each step's distribution, and what the model read.)

** For: time-series.

| argument | type | required | description |
|---|---|---|---|
| `step` | integer | yes | Step, 1-based. |

#### `view.forecast.export` — Export the forecast as CSV

Write step, time, mean, median and the 5/10/90/95 quantiles to a CSV file. (View "Forecast": Forecast a time series from a CSV: a quantile fan over the history, each step's distribution, and what the model read.)

** For: time-series.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | Where to write it (.csv). |

#### `view.forecast.read` — Read the forecast

The last forecast: quantiles per step and what the model read. (View "Forecast": Forecast a time series from a CSV: a quantile fan over the history, each step's distribution, and what the model read.)

*read-only* For: time-series.

#### `view.graph.dataset` — Run on a dataset

Run the open graph neural network on a bundled dataset (karate, cora, mutag) or an edge-list CSV/TSV file (node features from <stem>.features.csv beside it). (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

** For: graph.

| argument | type | required | description |
|---|---|---|---|
| `name` | string |  | karate, cora or mutag. |
| `file` | path |  | An edge list (source,target per line). |

#### `view.graph.select` — Select a node

Select a node: its prediction, confidence, neighbourhood and attention. (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

** For: graph.

| argument | type | required | description |
|---|---|---|---|
| `node` | integer | yes | Node index (in the shown graph). |
| `hops` | integer |  | Neighbourhood radius, 0–4. |

#### `view.graph.colour` — Colour the nodes

Colour nodes by prediction, true label, right/wrong, confidence or embedding (with the layer). (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

** For: graph.

| argument | type | required | description |
|---|---|---|---|
| `by` | string | yes | prediction \| label \| correct \| confidence \| embedding |
| `layer` | integer |  | Which layer's embedding (0 = input features). |

#### `view.graph.molecule` — Show one graph of the dataset

Graph classification (MUTAG): show graph number `index` and its prediction. (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

** For: graph.

| argument | type | required | description |
|---|---|---|---|
| `index` | integer | yes | 0-based graph index. |

#### `view.graph.tab` — Show a side panel

Side panel: node, attention or embedding. (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

** For: graph.

| argument | type | required | description |
|---|---|---|---|
| `tab` | string | yes | node \| attention \| embedding |

#### `view.graph.read` — Read the graph results

The last run: accuracy, the selected node's prediction and neighbourhood. (View "Graph": Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map.)

*read-only* For: graph.

#### `view.recommend.user` — Recommend for a user

Show the top items for a user id of the dataset (their history comes from the data). (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `id` | integer | yes | User id. |
| `k` | integer |  | How many items (1–50). |

#### `view.recommend.history` — Recommend after a history

Recommend after a typed item history: item ids or (parts of) titles, comma-separated, oldest first. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `items` | string | yes | e.g. "Star Wars, Fargo, 50". |
| `k` | integer |  | How many items (1–50). |

#### `view.recommend.explain` — Explain a score

Take one item's score apart (latent dimensions, fields, field pairs, cross layers, attention over the history). (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `item` | integer |  | Item id (default: the best item). |

#### `view.recommend.select` — Select an item

Select an item: its nearest items and its place on the map. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `item` | integer | yes | Item id. |

#### `view.recommend.tab` — Show a side panel

Side panel: top (nearest items and history), explain, or map. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | string | yes | top \| explain \| map |

#### `view.recommend.colour` — Colour the item map

Colour the item map by k-means cluster or first genre. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

| argument | type | required | description |
|---|---|---|---|
| `by` | string | yes | cluster \| genre |

#### `view.recommend.read` — Read the recommendations

The last answer: top items with scores, the explanation, the nearest items. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

*read-only*

#### `view.see.zeroshot` — Zero-shot labels

CLIP/SigLIP models: the probability of each label for a picture. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

*long-running (a job with progress)* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `labels` | list of strings |  | Candidate labels. |
| `template` | string |  | Prompt template, e.g. "a photo of a {}." |
| `file` | path |  | The picture. |

#### `view.see.similarity` — Picture–text similarity

CLIP/SigLIP models: cosine similarity between pictures and texts. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

*long-running (a job with progress)* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `pictures` | list of strings |  | Picture paths. |
| `texts` | list of strings |  | Texts. |

#### `view.see.heatmap` — Heat map

CLIP/SigLIP models: where in a picture a text matches (patch–text similarity, approximate). (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

*long-running (a job with progress)* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `query` | string |  | The text. |
| `prompt` | string |  | Same as query. |
| `file` | path |  | The picture. |

#### `view.see.attention` — Picture attention

CLIP/SigLIP models: the image tower's patch attention for a picture. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

*long-running (a job with progress)* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | The picture. |

#### `view.see.ask` — Ask about the picture

Vision-language models: ask a question about a picture; the answer streams into the view's context. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

*long-running (a job with progress)* For: vision.

| argument | type | required | description |
|---|---|---|---|
| `question` | string |  | The question. |
| `file` | path |  | The picture. |

#### `view.see.inside` — Look inside the answer

Vision-language models: look inside the last answer — attention from the answer to the picture, the logit lens on image tokens, occlusion attribution (a background job) or the connector's nearest words. Only the fields given change. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

** For: vision.

| argument | type | required | description |
|---|---|---|---|
| `mode` | string |  | attention, lens, occlusion or connector. |
| `layer` | integer |  | Layer (-1 = all layers for attention; 0 = input rows for the lens). |
| `head` | integer |  | Head (-1 = all heads). |
| `token` | integer |  | Answer token (-1 = all). |
| `grid` | integer |  | Occlusion grid, 2 to 16. |
| `global` | boolean |  | Show the global image's tokens (SmolVLM tiles, LLaVA-NeXT). |
| `run` | boolean |  | Occlusion: start the run (default true). |

#### `view.see.picture` — Attach a picture

Vision-language models: attach a picture to the next question. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

** For: vision.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | The picture. |

#### `view.generate.generate` — Generate a picture

Generate a picture with the open diffusion model from a text prompt (any argument left out keeps the view's current setting). Takes seconds to minutes; the result includes the picture as PNG. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

*long-running (a job with progress)* For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | What to draw. |
| `negative` | string |  | What to avoid (negative prompt). |
| `steps` | integer (1–150) |  | Sampling steps. |
| `guidance` | number (0–30) |  | Classifier-free guidance scale. |
| `seed` | integer (0–9000000000000000) |  | Random seed (same seed and settings give the same picture). |
| `size` | integer (64–2048) |  | Width and height in pixels. |
| `scheduler` | string |  | Sampler short name: euler, euler_a, heun, dpm2, dpmpp_2m, dpmpp_2m_karras, ddim, pndm, lms, unipc (SD3 / Flux always use the flow-matching Euler sampler). |
| `shift` | number (0–20) |  | SD3 / Flux: the flow scheduler's shift (0 = the model's own). |
| `t5` | boolean |  | SD3 / Flux: use the T5 text encoder (false leaves it out: zero states). |
| `tab` | integer (0–8) |  | Tab to show afterwards (0 schedule, 1 attention, 2 steps, 3 latents, 4 extras). |
| `lora` | JSON |  | As the lora action's arguments. |
| `mask` | JSON |  | As the mask action's arguments. |
| `strength` | JSON |  | As the strength action's arguments. |
| `attention` | JSON |  | As the attention action's arguments. |
| `record` | JSON |  | Record the picture forming (any value). |

#### `view.generate.tab` — Schedule

Show another tab, sampling step or prompt token of the last picture without generating again. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `tab` | integer (0–8) |  | Tab index (0 schedule, 1 attention, 2 steps, 3 latents, 4 extras). |
| `step` | integer (0–1000) |  | Sampling step to show. |
| `token` | integer (0–77) |  | Prompt token whose cross-attention to show. |

#### `view.generate.save` — Save the picture

Save the current picture as a PNG file at the given path. An existing file is only replaced when overwrite is true. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

*writes a file* For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | Where to write the PNG. |
| `overwrite` | boolean |  | Replace an existing file. |

#### `view.generate.lora` — Merge LoRA adapters

Merge LoRA adapters into the pipeline; it reloads with them before the next picture. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | One adapter (.safetensors). |
| `files` | JSON |  | Several adapters: paths, or [path, strength] pairs. |
| `strength` | number (-4–4) |  | Strength for the adapters given (or all, when none are given). |
| `clear` | boolean |  | Remove the adapters merged so far first. |

#### `view.generate.mask` — Inpaint inside a mask

Inpainting: regenerate only inside a mask over the starting picture (the Workspace file). (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | Mask picture (white = repaint). |
| `alpha` | boolean |  | Use the starting picture's transparent area as the mask. |
| `none` | boolean |  | No mask. |
| `picture` | path |  | Starting picture (sets the Workspace file). |
| `strength` | number (0.05–1) |  | How much to change inside the mask. |

#### `view.generate.strength` — Image to image strength

Image to image: start from a picture and change it this much (0.05 keeps almost all of it, 1 redraws it). (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `value` | number (0.05–1) | yes | Strength. |
| `picture` | path |  | Starting picture (sets the Workspace file). |
| `img2img` | boolean |  | Turn image-to-image on (default) or off. |

#### `view.generate.attention` — Cross-attention options

Options for the cross-attention maps of the next picture. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `head` | integer (-1–64) |  | Head to show (0-based) or -1 for the mean of all heads. |
| `pass` | one of `cond`, `uncond` |  | Which guidance pass. |
| `native` | boolean |  | Show the maps at their native resolution. |
| `token` | integer (0–77) |  | Prompt token to show. |

#### `view.generate.record` — Record the picture forming

Start or stop recording a video of the picture forming (it also stops when the picture is done). (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

#### `view.generate.sample` — Sample from the GAN or flow

GAN / normalising flow models: show the picture for a seed (torch.manual_seed(seed); torch.randn(1, nz)) and a grid of the next 15 seeds. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `seed` | integer (0–9000000000000000) |  | Random seed. |
| `psi` | number (0–1) |  | StyleGAN2 truncation ψ (1 = none). |
| `temperature` | number (0–1.5) |  | Flow sampling temperature. |

#### `view.generate.latent` — Move along latent directions

GAN / flow models: move the seed's latent along its first five principal directions (from 256 sampled latents; w space for StyleGAN2), in standard deviations. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `values` | JSON |  | Up to five numbers, one per direction. |
| `direction` | integer (0–4) |  | One direction (0-4) to set. |
| `value` | number (-3–3) |  | Its value in standard deviations. |

#### `view.generate.interpolate` — Interpolate between two seeds

GAN / flow models: interpolate between the latents of two seeds, linearly or spherically, and show the point t. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

| argument | type | required | description |
|---|---|---|---|
| `from` | integer (0–9000000000000000) |  | First seed. |
| `to` | integer (0–9000000000000000) |  | Second seed. |
| `t` | number (0–1) |  | Where between them (0-1). |
| `mode` | one of `linear`, `spherical` |  | Interpolation. |

#### `view.generate.encode` — Encode a picture with the flow

Normalising flows: encode the Workspace picture (else a bundled MNIST digit or the model's own sample) to its latent and back, with log p(x), bits per dimension and each layer's log-determinant. (View "Generate": Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to.)

** For: image-generation, generative.

#### `view.live_network.run` — Run the network

General networks (CNN, RNN, MLP, tabular models): run the network on an input file (picture, audio, CSV) or the built-in example and show it layer by layer. (View "Live network": Run any network on your input and watch every layer fire, drawn in the style of its family.)

*long-running (a job with progress)* For: network.

| argument | type | required | description |
|---|---|---|---|
| `input` | string |  | Input file path or text (default: the built-in example). |
| `text` | string |  | Same as input. |
| `path` | string |  | Same as input. |

#### `view.chat.send` — Send the message

Send a chat message to the open model and wait for its reply (the context then holds the conversation). (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The message (default: what is typed in the box). |

#### `view.chat.clear` — Clear the conversation

Clear the chat conversation. (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

** For: text-generation, not-runnable.

#### `view.chat.picture` — Attach a picture

Vision-language models: attach a picture to the next message. (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

** For: vision.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The picture. |

#### `view.chat.inside` — Look inside the answer

Vision-language models: look inside the last answer — attention from the answer to the picture, the logit lens on image tokens, occlusion attribution (a background job) or the connector's nearest words. Only the fields given change. (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

** For: vision.

| argument | type | required | description |
|---|---|---|---|
| `mode` | string |  | attention, lens, occlusion or connector. |
| `layer` | integer |  | Layer (-1 = all layers for attention; 0 = input rows for the lens). |
| `head` | integer |  | Head (-1 = all heads). |
| `token` | integer |  | Answer token (-1 = all). |
| `grid` | integer |  | Occlusion grid, 2 to 16. |
| `global` | boolean |  | Show the global image's tokens (SmolVLM tiles, LLaVA-NeXT). |
| `run` | boolean |  | Occlusion: start the run (default true). |

#### `view.chat.settings` — Set the sampling

Change Chat's side panel: sampling (temperature, top-k, top-p, min-p, repetition penalty, seed), the longest answer, colouring by confidence, thinking first and the system message. Only the fields given change. (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `temperature` | number |  | 0 to 2. |
| `top_k` | integer |  | 0 (off) to 200. |
| `top_p` | number |  | 0.05 to 1. |
| `min_p` | number |  | 0 to 0.5. |
| `repetition_penalty` | number |  | 1 to 2. |
| `max_tokens` | integer |  | 16 to 4096. |
| `seed` | integer |  | 1 to 65535. |
| `confidence` | boolean |  | Colour tokens by confidence. |
| `thinking` | boolean |  | Let the model think first (templates that support it). |
| `system` | string |  | The system message. |

#### `view.chat.stop` — Stop the answer

Stop the answer being written. (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

** For: text-generation, not-runnable.

#### `view.chat.read` — Read the conversation

The conversation so far as text (what Copy puts on the clipboard for one answer). (View "Chat": Talk to the model, with every sampling control, and see how sure it was of each token.)

*read-only* For: text-generation, not-runnable.

#### `view.perplexity.measure` — Measure perplexity

Score a text: the model's perplexity over it and each token's surprise (the result goes to the results history). (View "Perplexity": How surprised the model is by a text, token by token (lower is better).)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text to score (default: the text in the view). |

#### `view.perplexity.text` — Set the text

Put a text in the Perplexity view without scoring it. (View "Perplexity": How surprised the model is by a text, token by token (lower is better).)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |

#### `view.perplexity.read` — Read the score

The last score and each token's surprise, as data. (View "Perplexity": How surprised the model is by a text, token by token (lower is better).)

*read-only* For: text-generation, not-runnable.

#### `view.serve.tab` — Show a Serve tab

Show one Serve tab: capabilities, calls (the audit log), clients (configuration snippets), tokens (client tokens) or openai. (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `capabilities`, `calls`, `clients`, `tokens`, `openai` | yes | The tab. |

#### `view.serve.keyless` — Model routes without a key

Allow (or stop allowing) the OpenAI-compatible model routes to answer from this computer without a client token. Off by default. (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Allow without a key. |

#### `view.serve.show_token` — Show or hide the app token

Show or hide the app's own token in the Serve view. (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Show it. |

#### `view.serve.filter` — Filter capabilities

Filter the Serve view's capability list by words. (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | Words to look for (empty: all). |

#### `view.serve.try` — Try a capability

Fill the Serve view's Try it form with a capability and its arguments, and run it there (the result shows in the view). (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `capability` | string | yes | The capability name. |
| `arguments` | JSON |  | Its arguments (a JSON object). |
| `filter` | string |  | Filter the capability list. |

#### `view.serve.switch` — Turn the server on or off

Turn the local server (OpenAI routes, HTTP API, MCP) on or off, optionally on another port. (View "Serve": Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | On or off. |
| `port` | integer (1024–65535) |  | The port. |

#### `view.headset.switch` — Turn headset mode on or off

Turn headset mode on or off: the app serves its WebXR page on the local network (HTTPS) and on this computer (HTTP, also over a USB cable with adb reverse), announces itself over mDNS, and streams the current view's 3-D scene and the selection to every paired headset or browser. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | On or off. |
| `lan_port` | integer (1024–65535) |  | Network (HTTPS) port. |
| `local_port` | integer (1024–65535) |  | This computer / USB (HTTP) port. |
| `https` | boolean |  | Serve the network side over HTTPS with a locally made certificate (WebXR needs a secure context). |
| `network` | boolean |  | Listen on the local network at all (off: this computer and USB only). |

#### `view.headset.new_code` — Make a new pairing code

Make a new pairing code and QR link (the old one stops working). Codes also expire after ten minutes and after five wrong tries. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

#### `view.headset.revoke` — Remove a paired headset

Remove a paired headset: its token is revoked and it is disconnected within seconds. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `device` | string | yes | The device id (from the view's data: running.paired_devices[].id). |

#### `view.headset.status` — Headset status

Headset mode in words and data: links (URLs per network interface, USB devices and forwarding, mDNS, RDMA), the pairing code, connected viewers with link, latency and frame rate, and paired devices. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*read-only, works with no model open*

#### `view.hardware.context` — Set the context length

Set the context length the memory estimate uses (KV cache grows with it). (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

| argument | type | required | description |
|---|---|---|---|
| `tokens` | integer (512–131072) | yes | Context length in tokens (512 to 131072, rounded to 512). |

#### `view.hardware.read` — Read the estimate

This computer and what the open model needs from it (memory before and while running, the speed limit from bandwidth), as data. (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

*read-only*

#### `view.hardware.measure_speed` — Measure the speed

Go to Benchmark with the Speed suite chosen, to measure what the estimate predicts. (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

#### `view.hardware.per_tensor` — See the memory per tensor

Go to Tensors, where the weights are broken down tensor by tensor. (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

#### `view.inspect_tokens.run` — Read a text token by token

Read a text (and, unless continue is false, let the model write 24 more tokens greedily); every position gets its top next-token probabilities, entropy and surprisal. Starts a new fork tree. (View "Inspect tokens": How sure the model was at every token, and what it would have written instead: fork from any position.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the Workspace prompt). |
| `continue` | boolean |  | Let the model continue the text (default true). |

#### `view.inspect_tokens.fork` — Fork at a position with another token

Replace the token at a position of the shown branch with another token and let the model continue greedily; the fork is added to the tree and shown. (View "Inspect tokens": How sure the model was at every token, and what it would have written instead: fork from any position.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `position` | integer (1–100000) |  | Position in the shown branch, from 1 (the token that will be replaced). |
| `token` | string |  | The replacement token's text (its first token is used); default: the model's second choice there. |

#### `view.inspect_tokens.select` — Show a branch of the fork tree

Show one branch of the fork tree, optionally compared side by side with another. (View "Inspect tokens": How sure the model was at every token, and what it would have written instead: fork from any position.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `branch` | integer (0–10000) |  | Branch number, from 0 (the root). |
| `compare` | integer (0–10000) |  | Branch to compare with (optional). |

#### `view.logit_lens.run` — Run the logit lens again

Run the logit lens on a prompt: what each layer would predict as the next token. The context then lists the guesses by layer. (View "Logit lens": What the model would answer if it stopped at each layer: watch the answer form.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the Workspace prompt). |

#### `view.attention.run` — Record attention again

Record every attention head on a prompt; the context then describes the chosen layer's heads. (View "Attention": Which earlier tokens every head looks at, layer by layer.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the Workspace prompt). |

#### `view.attention.select` — Choose a layer, head and (encoder–decoder models) part: encoder, decoder or cross

Choose the layer and head to show (sets the Workspace selection), and for encoder-decoder models which attention: encoder, decoder or cross. (View "Attention": Which earlier tokens every head looks at, layer by layer.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer (0–4096) |  | Layer, from 0. |
| `head` | integer (0–4096) |  | Head, from 0. |
| `part` | one of `encoder`, `decoder`, `cross` |  | Which attention of an encoder-decoder model. |

#### `view.state.run` — Read the state again

Recurrent models (Mamba, RWKV): read every layer's state over a prompt; the context lists memory half-lives. (View "State": The recurrent state per layer over the prompt: which channels remember longest.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |

#### `view.state.layer` — Choose the layer

Choose the layer whose state the State view shows (the shared layer). (View "State": The recurrent state per layer over the prompt: which channels remember longest.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer | yes | Layer number, from 0. |

#### `view.state.tab` — Show size, decay or gate

Show one State tab: state size, memory decay (half-lives) or gates. (View "State": The recurrent state per layer over the prompt: which channels remember longest.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `tab` | integer (0–2) | yes | 0 size, 1 decay, 2 gate. |

#### `view.attribution.run` — Explain the next token again

Attribute the next token (or a given target token) to the input tokens. (View "Attribution": Which layers push the next token up or down (direct logit attribution).)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |
| `token` | string |  | The target token to explain (default: the model's top guess). |

#### `view.heads.part` — Probe the encoder or the decoder (encoder–decoder models)

Encoder-decoder models: probe the heads of the encoder or of the decoder. (View "Heads": Find previous-token, induction, duplicate-token and attention-sink heads.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `part` | one of `encoder`, `decoder` | yes | Which stack. |

#### `view.routing.run` — Route the prompt again

Mixture-of-experts models: route a prompt and show which experts each token goes to. (View "Routing": For mixture-of-experts models: which experts each token is sent to.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |

#### `view.patching.run` — Patch every layer and position

Activation patching: copy activations from a clean prompt into a corrupted one, layer by layer and position by position, to find where the answer is decided. (View "Patching": Find where a fact lives: copy one layer at one position from a clean run into a corrupted one.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `clean` | string |  | The clean prompt. |
| `corrupt` | string |  | The corrupted prompt (same number of tokens). |
| `answer` | string |  | The right answer token. |
| `wrong` | string |  | The wrong answer token. |

#### `view.steering.run` — Write both

Steering: set the words to steer towards and away from, and the prompt; the view then writes with and without the steering vector. (View "Steering": Nudge the model with a direction taken from two contrasting prompts, and compare its writing.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `towards` | string |  | Text to steer towards. |
| `away` | string |  | Text to steer away from. |
| `prompt` | string |  | The prompt to continue. |

#### `view.circuits.graph` — Build the contribution graph

Split the next token's logit into what every head and MLP wrote (direct logit attribution, final norm scale frozen; the parts sum to the logit) and draw the strongest as a graph from input tokens; optionally patch the residual stream from a corrupted prompt of the same length at every layer and position. (View "Circuits": Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the shown prompt). |
| `corrupt` | string |  | A corrupted prompt with the same number of tokens (optional). |

#### `view.circuits.attribute` — Attribute A versus B to the input tokens

Why the model prefers token A over token B after a prompt: attribution of logit(A) − logit(B) to each input token by occlusion (zeroing the embedding), gradient × input and integrated gradients (8 steps; back-propagated through the model, with finite differences of whole forward passes for layer kinds back-propagation does not cover yet). (View "Circuits": Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the shown prompt). |
| `a` | string |  | Token A as text (default: the model's top choice). |
| `b` | string |  | Token B as text (default: its second choice). |

#### `view.circuits.components` — Read what each head and MLP writes

The component lens: the tokens each attention head and the MLP of a layer push up at the last position, read through the final norm and the output head. (View "Circuits": Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the shown prompt). |
| `layer` | integer (0–4096) |  | Layer, from 0 (default: the Workspace layer). |

#### `view.circuits.lens` — Compare the tuned lens with the plain logit lens

Per layer at the last position, the plain logit lens's top guess and the tuned lens's, and each one's KL divergence from the model's final distribution (lower is closer). Uses the tuned lens trained for this model, if any. (View "Circuits": Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the shown prompt). |

#### `view.circuits.train_lens` — Train a tuned lens on the corpus

Fit a tuned lens (one affine translator per layer, ridge regression of the final residual state on each layer's, up to 2048 tokens of the chosen dataset or the built-in sample text) and save it for this model. (View "Circuits": Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens.)

** For: text-generation, not-runnable.

#### `view.features.scan` — Scan the corpus for max-activating examples

Run a residual-stream unit, an MLP output unit, a head (size of its output) or a loaded SAE feature over the corpus (the Workspace dataset or text file, else a built-in sample) and list the 12 windows where it is strongest, each token shaded by its activation. Streams; results are stored as JSON in the settings folder. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `probe` | one of `residual`, `mlp`, `head`, `sae` |  | What to measure. |
| `layer` | integer (0–4096) |  | Layer, from 0 (default: the Workspace layer). |
| `unit` | integer (0–1000000) |  | Unit (dimension) for residual / mlp, head for head, feature for sae. |

#### `view.features.stop` — Stop the corpus scan

Stop a running corpus scan; the examples found so far stay. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

#### `view.features.load_sae` — Load a sparse autoencoder

Load an SAE: a SAELens folder (cfg.json + sae_weights.safetensors), a Gemma Scope params.npz, or one trained here. Its hook point (e.g. blocks.12.hook_resid_post) says where it reads the model. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The SAE folder or file. |

#### `view.features.sae_run` — Show active SAE features per token

Run the loaded SAE on a prompt: the strongest features at each token, and the reconstruction's MSE, L0 and explained variance. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

*long-running (a job with progress)* For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text (default: the shown one). |

#### `view.features.feature` — Open a feature's dashboard

Show an SAE feature: the tokens its decoder direction promotes and suppresses, and scan the corpus for its max-activating examples. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `feature` | integer (0–10000000) | yes | Feature index, from 0. |

#### `view.features.steer` — Generate with a feature added

Generate 24 tokens greedily with and without the chosen feature's decoder direction added to the residual stream at the SAE's hook (strength × direction at every position). (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `strength` | number (-200–200) |  | How much of the direction to add (default 8; negative removes it). |

#### `view.features.train_sae` — Train a sparse autoencoder

Collect up to 20,000 residual-stream activations after the Workspace layer from the corpus and train an SAE (TopK, or ReLU with an L1 penalty) with Adam and dead-feature resampling; the MSE, L0, explained-variance and dead-feature curves stream in, and the SAE is saved in SAELens's layout and loaded. (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `features` | integer (16–65536) |  | Number of features (default 2048). |
| `k` | integer (1–4096) |  | TopK's k (default 32); ignored with relu. |
| `relu` | boolean |  | ReLU with an L1 penalty instead of TopK. |
| `steps` | integer (10–100000) |  | Training steps (default 600). |

#### `view.features.metrics` — Compute CKA, drift and class statistics

Linear CKA between every pair of layers on the corpus; with another checkpoint of the same shape, representation drift per layer (CKA, cosine and norm change); for encoders, per-class statistics (separation of the classes per layer). (View "Features": What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `other` | path |  | Another checkpoint to compare with (optional). |

#### `view.compare.with` — Compare with a model

Compare the open model tensor by tensor with a second model (a fine-tune, merge or another checkpoint): a file, folder or hf://owner/repo. (View "Compare": Put two models side by side: which tensors changed, by how much, and which are the same.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The second model. |

#### `view.compare.filter` — Filter tensors

Only list tensors whose names contain these words. (View "Compare": Put two models side by side: which tensors changed, by how much, and which are the same.)

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | Words (empty: all). |

#### `view.compare.read` — Read the comparison

The comparison's counts and the changed tensors, as data. (View "Compare": Put two models side by side: which tensors changed, by how much, and which are the same.)

*read-only*

#### `view.compare.open` — Open a tensor elsewhere

Open one compared tensor in Tensors, Health or (for a layer) Attention. (View "Compare": Put two models side by side: which tensors changed, by how much, and which are the same.)

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string | yes | The tensor's name. |
| `view` | one of `Tensors`, `Health`, `Attention` |  | Where to open it. |

#### `view.how_it_learns.tab` — Words or code

Show how a model like this one learns in plain words, or the code to train or fine-tune it. (View "How it learns": How a model like this one is trained, in plain words, and the code to train or fine-tune it.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `words`, `code` | yes | Which. |

#### `view.how_it_learns.read` — Read the explanation

The explanation and the training code (what has been worked out), as data. (View "How it learns": How a model like this one is trained, in plain words, and the code to train or fine-tune it.)

*read-only*

#### `view.benchmark.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

#### `view.benchmark.suite` — Choose a test

Choose a benchmark suite for the open model (names as listed in the view, e.g. ARC-Easy, MMLU, speed, perplexity, STS-B, FLORES-101, diffusion speed, CLIP score). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The suite. |
| `n` | integer (1–5000) |  | How many samples. |
| `file` | path |  | A local file of questions. |
| `clip` | path |  | Diffusion CLIP score: the CLIP model folder. |
| `sampler` | string |  | Diffusion: sampler short name. |
| `steps` | integer (1–50) |  | Diffusion: steps. |
| `size` | integer (64–1024) |  | Diffusion: picture size. |
| `guidance` | number (0–20) |  | Diffusion: guidance. |
| `clap` | path |  | MusicGen CLAP score: the companion CLAP model folder. |
| `seconds` | number (0.5–10) |  | MusicGen CLAP score: seconds per clip. |

#### `view.benchmark.start` — Start the test

Start the chosen benchmark and wait for its result (written to the results store). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

*long-running (a job with progress)*

#### `view.datasets.open` — Open a dataset

Open a dataset file or folder (CSV, JSON lines, Parquet, Arrow…) or a Hugging Face dataset id, and profile it. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*long-running (a job with progress), uses the network*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A local file or folder. |
| `hub` | string |  | A Hugging Face dataset id such as allenai/ai2_arc. |

#### `view.datasets.filter` — Filter the rows

Show only rows containing a text. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text (empty shows all). |

#### `view.convert.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

#### `view.convert.tab` — Show a Convert tab

Switch the Convert view to one of its tabs: quantise, fidelity, mixed (per-tensor precision), files (cast, split, metadata, rename), merge, lora. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `quantise`, `fidelity`, `mixed`, `files`, `merge`, `lora` | yes | The tab. |

#### `view.convert.paths` — Set input and output

Set the input model (safetensors file or folder, or a GGUF) and the output path used by the Convert view's next job. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `input` | path |  | Input model path. |
| `output` | path |  | Output path (a .gguf file for quantising; a folder or .safetensors for casts and merges). |

#### `view.convert.format` — Choose the output format

Choose what the Quantise tab writes: GGUF (llama.cpp) or MLX (an mlx-lm folder: config.json with a quantization block, packed uint32 weights with scales and biases, tokenizer files). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `gguf`, `mlx`, `hugging face` | yes | gguf, mlx or hugging face (GPTQ / AWQ / FP8 / bitsandbytes folders). |

#### `view.convert.hf_options` — Set the Hugging Face quantisation options

Hugging Face quantised folders: method (gptq, awq, rtn, fp8, nf4, fp4, int8, hqq, smoothquant, w4a16), bits (2, 4, 8 for gptq/rtn; 1, 2, 3, 4, 8 for hqq), group_size (32, 64, 128, -1 = per channel), fp8 (channel, tensor, block, block-hf, e5m2), sym, desc_act. Selects the Hugging Face format. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `gptq`, `awq`, `rtn`, `fp8`, `nf4`, `fp4`, `int8`, `hqq`, `smoothquant`, `w4a16` |  | Quantisation method. |
| `bits` | one of `1`, `2`, `3`, `4`, `8` |  | Bits (GPTQ / RTN / HQQ). |
| `group_size` | one of `32`, `64`, `128`, `-1` |  | Group size. |
| `fp8` | one of `channel`, `tensor`, `block`, `block-hf`, `e5m2` |  | FP8 scales / layout. |
| `sym` | boolean |  | Symmetric (GPTQ). |
| `desc_act` | boolean |  | Act-order (GPTQ). |
| `rotate` | boolean |  | Hadamard rotation first (Llama-style decoders; not with smoothquant). |
| `double_quant` | boolean |  | bitsandbytes 4-bit: double-quantise the absmax. |
| `sequential` | boolean |  | GPTQ / AWQ: calibrate layer by layer on the quantised earlier layers. |
| `true_sequential` | boolean |  | GPTQ: also order q/k/v, o_proj, gate/up, down_proj inside each layer (implies sequential). |

#### `view.convert.mlx_options` — Set the MLX options

MLX output: mode (affine, mxfp4, mxfp8, nvfp4), bits (2, 3, 4, 5, 6, 8; affine), group_size (32, 64, 128; affine), mixed (mlx-lm's mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, or empty), and an optional per-module rule: pattern (glob on Hugging Face module names) with type (bits or float; empty removes it). Selects the MLX format. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `mode` | one of `affine`, `mxfp4`, `mxfp8`, `nvfp4` |  | Quantisation mode. |
| `bits` | one of `2`, `3`, `4`, `5`, `6`, `8` |  | Bits per weight (affine). |
| `group_size` | one of `32`, `64`, `128` |  | Values per scale (affine). |
| `mixed` | one of ``, `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6` |  | mlx-lm mixed recipe, or empty. |
| `pattern` | string |  | Module glob for a rule, e.g. model.layers.*.mlp.down_proj. |
| `type` | string |  | 2, 3, 4, 5, 6, 8 or float; empty removes the rule. |

#### `view.convert.preset` — Choose a quantisation preset

Choose the llama.cpp quantisation preset (file type) for the next quantisation: Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q3_K_M, Q3_K_S, Q2_K, IQ4_NL, IQ4_XS, IQ3_M, IQ3_S, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, TQ2_0, TQ1_0, F16 or BF16 (IQ1/IQ2 and IQ3_XXS need an importance matrix). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `preset` | one of `Q8_0`, `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_M`, `Q4_K_S`, `Q3_K_M`, `Q3_K_S`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_M`, `IQ3_S`, `IQ3_XS`, `IQ3_XXS`, `IQ2_M`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `TQ2_0`, `TQ1_0`, `F16`, `BF16` | yes | The preset. |

#### `view.convert.override` — Set a tensor's type

Add a per-tensor rule to the recipe: tensors whose GGUF name matches the pattern (glob with *, e.g. blk.*.ffn_down.weight) get this type. An empty type removes the rule. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `pattern` | string | yes | Glob on GGUF tensor names. |
| `type` | string |  | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q5_0, Q4_0, TQ2_0 or TQ1_0; empty to remove. |

#### `view.convert.imatrix_file` — Use an importance matrix

Use an importance matrix file (llama.cpp .dat or imatrix.gguf) in the next quantisation; empty for none. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | The imatrix file. |

#### `view.convert.save_recipe` — Save the recipe

Save the current recipe (preset, importance matrix, per-tensor rules) under a name to reuse it later. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The recipe's name. |

#### `view.convert.load_recipe` — Load a recipe

Load a saved recipe by name into the Convert view. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The recipe's name. |

#### `view.convert.plan` — Plan the quantisation

Work out each tensor's type (llama.cpp's rules plus the recipe), the output size, memory and time, without writing anything. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress), read-only*

#### `view.convert.quantize` — Quantise

Quantise the input model with the current recipe — to GGUF, or to an MLX folder when the format is MLX (streamed; cancellable). The result lands in the results store. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `input` | path |  | Input model (defaults to the view's input). |
| `output` | path |  | Output .gguf (defaults to the view's output). |
| `preset` | one of `Q8_0`, `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_M`, `Q4_K_S`, `Q3_K_M`, `Q3_K_S`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_M`, `IQ3_S`, `IQ3_XS`, `IQ3_XXS`, `IQ2_M`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `TQ2_0`, `TQ1_0`, `F16`, `BF16` |  | Preset (defaults to the view's). |

#### `view.convert.imatrix` — Compute an importance matrix

Run the model over a calibration text and save llama.cpp's importance matrix (sum of squared activations per input column of every weight matrix). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `text_file` | path |  | Calibration text (default: a built-in text). |
| `chunks` | integer (0–100000) |  | Chunks of chunk_size tokens to use (0 = all). |
| `chunk_size` | integer (16–32768) |  | Tokens per chunk (default 512). |
| `output` | path |  | Output .dat or .gguf (default beside the converted files). |

#### `view.convert.fidelity` — Measure quantisation fidelity

Compare the quantised model with the original on a text: KL divergence of next-token distributions (mean, median, p90, p99, max), top-1 agreement, perplexity of both, error after every block, and which tensors suffer most. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `base` | path |  | The original model. |
| `quant` | path |  | The quantised model. |
| `text_file` | path |  | Evaluation text (default: a built-in text). |
| `chunks` | integer (0–100000) |  | Windows of ctx tokens (0 = all). |
| `ctx` | integer (16–32768) |  | Window length (default 512). |

#### `view.convert.mixed_type` — Change a tensor's precision

In the mixed-precision table, set one tensor's type (adds an exact-name rule to the recipe). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string | yes | GGUF tensor name. |
| `type` | one of `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q5_0`, `Q4_0`, `TQ2_0`, `TQ1_0` | yes | The type. |

#### `view.convert.file_op` — Choose a file operation

Choose the Files operation: cast (dequantise / change dtype to safetensors or GGUF F16/BF16/F32), split (shards), metadata (edit keys), rename (rename or strip tensors). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `cast`, `split`, `metadata`, `rename` | yes | The operation. |

#### `view.convert.cast` — Cast or dequantise

Write the input as safetensors (or GGUF if the output ends in .gguf) in a dtype; GGUF quantised tensors are dequantised. Also merges shards (give a sharded folder) and splits (shard_size). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `dtype` | one of `bf16`, `f16`, `f32` |  | bf16, f16 or f32. |
| `shard_size` | string |  | Largest output file, e.g. 2G (empty = one file). |
| `output` | path |  | Output path. |

#### `view.convert.read_meta` — Read the metadata

Read the input's metadata: GGUF keys with their types, or safetensors __metadata__. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress), read-only*

#### `view.convert.set_meta` — Edit a metadata key

Queue a metadata change for the next write: set a key (typed like the existing key for GGUF) or remove it (remove = true). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `key` | string | yes | The key. |
| `value` | string |  | The new value as text. |
| `remove` | boolean |  | Remove the key instead. |

#### `view.convert.write_meta` — Write the edited file

Write a copy of the input with the queued metadata changes, renames (from:to,…) and stripped tensors (globs), validated first. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `rename` | string |  | Renames as old:new pairs separated by commas (globs allowed). |
| `strip` | string |  | Globs of tensors to drop, separated by commas. |
| `shard_size` | string |  | Split into files of at most this size (GGUF gguf-split layout). |

#### `view.convert.merge` — Merge models

Merge models of the same architecture: linear, slerp (two models, t), task_arithmetic, ties (density), dare_ties or dare_linear (density, seed). Writes safetensors. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `linear`, `slerp`, `task_arithmetic`, `ties`, `dare_ties`, `dare_linear` |  | Merge method. |
| `models` | string |  | Model paths, comma separated, each optionally path:weight. |
| `base` | path |  | Base model (task arithmetic, TIES, DARE). |
| `t` | number (0–1) |  | SLERP position (0 = first model, 1 = second). |
| `density` | number (0–1) |  | Share of each task vector kept (TIES/DARE). |

#### `view.convert.lora` — LoRA tools

LoRA adapters (PEFT format): merge one into a model, extract one from a fine-tune (SVD of the difference at a rank), or change an adapter's rank. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `mode` | one of `merge`, `extract`, `resize` | yes | merge, extract or resize. |
| `model` | path |  | merge: base model; extract: base model; resize: the adapter. |
| `other` | path |  | merge: the adapter; extract: the fine-tuned model. |
| `rank` | integer (1–4096) |  | Rank for extract / resize. |
| `output` | path |  | Output folder. |

#### `view.convert.cancel` — Cancel the conversion

Stop the running Convert job (the partial output is removed). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

#### `view.convert.read` — Read the Convert state

The Convert view's state, the last result and the last fidelity report, as data. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*read-only*

#### `view.edit.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

** For: text-generation.

#### `view.edit.recipe` — Set the edit recipe

Replace the Edit view's recipe. edits is a list of {kind, …}: remove_layers {layers | count}, prune_heads / prune_neurons {by: magnitude|activation|gradient, keep | ratio, mode: structural|zero}, shrink {heads, intermediate, by}, replace_layer {layer, from, from_layer}, steer {towards, away, layer, strength, mode: bias|rank1, llama_compatible}, direction {a, b, markers_a, markers_b, goal: a|b, state, op: scale|add, value, keep_norm, max_kl}, rome {prompt with {}, subject, target, true_target, paraphrases, neighbours, layer}, memit {requests, layers}, freeze / unfreeze {layers}. prompts are compared before and after. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

** For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `edits` | JSON | yes | The list of edits. |
| `prompts` | string |  | Prompts to compare, separated by \|. |
| `output` | path |  | Folder for the edited copy (default: next to the model). |

#### `view.edit.add` — Add an edit

Append one edit ({kind, …} as in recipe) to the recipe. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

** For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `edit` | JSON | yes | The edit. |

#### `view.edit.clear` — Clear the recipe

Remove every edit from the recipe. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

** For: text-generation.

#### `view.edit.preview` — Preview the edits

Work out the recipe on the open model and show its effect at runtime, without writing a copy: generations before / after, perplexity and KL, and what each edit found (layer similarity, importance, direction search, causal trace and fact scores). One model job at a time. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

*long-running (a job with progress), read-only* For: text-generation.

#### `view.edit.apply` — Apply to a copy

Write the edited model to a new folder (never over the original; streamed a tensor at a time), then load it and compare with the original (perplexity, KL, generations). The model's licence is shown in the report. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `output` | path |  | Folder for the copy. |

#### `view.edit.export` — Export the copy

Open the written copy in Convert (quantise to GGUF, cast, shard). (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

** For: text-generation.

#### `view.edit.read` — Read the Edit state

The recipe and the last preview or apply result, as data. (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

*read-only* For: text-generation.

#### `view.design.tab` — Show a Design tab

Switch to design, guide, data, recipe, probes or blocks. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `design`, `guide`, `data`, `recipe`, `probes`, `blocks` | yes | The tab. |

#### `view.design.template` — Start from a template

Replace the design with a registry template (ids from view.design.read → or the Blocks tab; e.g. gpt2, llama2_7b, mistral_7b, t5_small, bert_base, mamba_130m, rwkv_169m, resnet18, vit_b16, unet_seg, ddpm_unet, dit_s2, whisper_tiny, clip_b32, gcn_cora, xgb, ppo, kan). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Template id. |

#### `view.design.family` — Pick a model family

Switch family and load its first template. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `family` | one of `llm`, `vision`, `generative`, `audio`, `multimodal`, `sequence`, `embedding`, `recsys`, `graph`, `tabular`, `rl`, `science`, `classical`, `novel` | yes | Family. |

#### `view.design.set` — Set the whole design

Replace the design: {name, family, objective, input: [shape], blocks: [{id, params: {...}, repeat}]}. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `design` | JSON | yes | The design JSON. |

#### `view.design.from_model` — Start from the open model

Read the open model's config.json and rebuild its architecture as blocks (decoder-only transformers). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

#### `view.design.add` — Add a block

Insert a registry block (id) at position at (default: after the selected block) with params and repeat. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Block id. |
| `at` | integer |  | Position (0-based). |
| `params` | JSON |  | Parameters. |
| `repeat` | integer |  | Repetitions. |

#### `view.design.remove` — Remove a block

Remove block number block (0-based). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `block` | integer | yes | Block index. |

#### `view.design.edit` — Change a block

Set a block's parameter (param, value), several (params) or repeat. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `block` | integer |  | Block index. |
| `param` | string |  | Parameter name. |
| `value` | number |  | Value. |
| `params` | JSON |  | Several parameters. |
| `repeat` | integer |  | Repetitions. |

#### `view.design.input` — Set the input shape

The input shape: [tokens] for text, [c, h, w] for pictures, [samples] for audio, [t, features] for series, [nodes, features] for graphs. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `shape` | JSON | yes | List of sizes (or "3x224x224"). |

#### `view.design.recipe` — Set the recipe

Change recipe keys: stage, objective, optimizer, lr, schedule, warmup, batch, accumulation, steps, precision, clip, weight_decay, dropout, init, curriculum, checkpointing, optimizer_8bit, ema, checkpoint_every, eval_every, seed, dataset_tokens, dataset_examples, device, hours. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `values` | JSON | yes | Object of recipe keys. |

#### `view.design.recommend` — Recommend a design

Propose architecture + recipe from the goal, with reasons: family, dataset_tokens (text) or dataset_examples, device (cpu, m2, m3max, rtx3060, rtx4090, a100, h100, 8xh100), hours, vocab, context. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `goal` | JSON |  | The goal object. |

#### `view.design.dataset` — Choose the dataset

The data file for probes, data tools and training (Parquet, CSV, JSON/JSONL, text). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Dataset file. |

#### `view.design.data_report` — Data quality report

Documents, lengths, exact/near duplicates, filtered rows, formats (pretraining/instruction/chat/preference), scripts, token estimate. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*long-running (a job with progress), read-only*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Dataset file (default: the chosen one). |
| `min_chars` | integer |  | Shortest kept document. |
| `max_chars` | integer |  | Longest kept document. |

#### `view.design.clean` — Clean, deduplicate and mix

Filter, de-duplicate, mix with other sources by weight and write train.jsonl / val.jsonl. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `mix` | JSON |  | Extra sources [{path, weight}]. |
| `out` | path |  | Output folder. |
| `min_chars` | integer |  | Shortest kept document. |
| `max_chars` | integer |  | Longest kept document. |
| `dedup` | boolean |  | Remove duplicates. |
| `val_fraction` | number |  | Validation share. |

#### `view.design.tokenizer` — Train a tokeniser

Train a byte-level BPE tokeniser on the dataset, write tokenizer.json (Hugging Face format) and analyse it (bytes per token, tokens per word, use). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `vocab` | integer |  | Vocabulary size (260–16384). |
| `out` | path |  | Output folder. |

#### `view.design.probe` — Run probe trainings

Short real training runs on the dataset, streamed live and recorded: pilot (2–3 scales, power-law fit, forecast with interval), lr_range, overfit (one batch), search (grid/random over lrs × batches). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `kind` | one of `pilot`, `lr_range`, `overfit`, `search` | yes | Probe kind. |
| `steps` | integer |  | Steps per run. |
| `lrs` | JSON |  | Learning rates. |
| `batches` | JSON |  | Batch sizes. |
| `mode` | one of `grid`, `random` |  | Search mode. |
| `trials` | integer |  | Random trials. |

#### `view.design.cancel` — Cancel the probes

Stop the running probe runs. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

#### `view.design.replay` — Replay a recorded probe

Show a probe from the results store (index from the oldest, 0). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `index` | integer | yes | Record index. |

#### `view.design.train` — Train here

Hand the design (if every block maps to the training engine) and the recipe to the Train view for a live run. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

#### `view.design.export` — Export the project

Write a ready-to-run PyTorch project (model.py, data.py, train.py, configs, SLURM script, cloud job spec, reproducibility bundle). (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `folder` | path |  | Output folder. |

#### `view.design.custom_block` — Add a custom block

Add a block definition (registry format: id, title, in, out, p, v, w, f, a, kv, chk, eng, torch, paper) saved to <settings>/blocks/custom.json. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `block` | JSON | yes | The block definition. |

#### `view.design.coverage` — List every technique

The registry coverage table: id, category, families, paper, trains_here, pytorch_export. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*read-only*

#### `view.design.guide` — Go to a guide step

Guided mode: goal, template, architecture, data, recipe, check, run. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

| argument | type | required | description |
|---|---|---|---|
| `step` | one of `goal`, `template`, `architecture`, `data`, `recipe`, `check`, `run` | yes | Step. |

#### `view.design.read` — Read the Design state

Everything the view shows, as data. (View "Design": Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export.)

*read-only*

#### `view.canvas.build` — Build the pipeline

Change the canvas's graph with a list of operations, in order: {op: add, block (a capability name such as view.convert.quantize, or control.parameter / control.constant / control.for_each / control.if / control.compare / control.note), params {…}, title, x, y} (the result lists the new ids); {op: connect, from, out (default result), to, in (default after: run after), pick (a field path such as data.ppl)}; {op: disconnect, to, in}; {op: remove, ids}; {op: set, id, params, title}; {op: move, id, x, y}; {op: group, ids, title}; {op: layout}; {op: clear}; {op: name, name}. Wires are checked: types must fit and no loops. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `ops` | JSON | yes | The operations. |

#### `view.canvas.template` — Start from a template

Replace the canvas with a built-in template. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `id` | one of `quantise_fidelity_bench`, `finetune_lora_export`, `direction_edit_compare`, `dataset_classifier` | yes | The template. |

#### `view.canvas.load` — Open a pipeline

Open a .mdpipe file on the canvas. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The file. |

#### `view.canvas.save` — Save the pipeline

Save the canvas's pipeline as a .mdpipe file (default: the pipelines folder in the settings folder, under its name). (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Where (optional). |
| `overwrite` | boolean |  | Replace an existing file. |

#### `view.canvas.set` — Set a parameter

Give a Parameter block (by name) a value for the next runs. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The Parameter block's name. |
| `value` | JSON | yes | Its value. |

#### `view.canvas.run` — Run the pipeline

Run the canvas's graph: all blocks, one (only, inputs from the last run) or a block and everything it depends on (upto). Waits until the run ends; each block's status, error and outputs are in the result. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `target` | one of `all`, `only`, `upto` |  | all (default), only or upto. |
| `node` | integer (0–1000000000) |  | The block for only / upto. |

#### `view.canvas.cancel` — Cancel the run

Stop the running pipeline (the block running stops at its next check). (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

#### `view.canvas.select` — Select blocks

Select blocks by id (the inspector shows the first). (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `ids` | list of strings |  | Block ids. |

#### `view.canvas.align` — Align the selection

Align or distribute the selected blocks. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `how` | one of `left`, `right`, `top`, `bottom`, `distribute_h`, `distribute_v` | yes | How. |

#### `view.canvas.undo` — Undo

Undo the last change to the graph. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

#### `view.canvas.redo` — Redo

Redo the change undone last. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

#### `view.canvas.export_script` — Export as a script

Write the pipeline as a shell script of modeldive call lines (the last run's calls exactly, or a dry run). (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Where (default: the pipelines folder). |

#### `view.canvas.open_view` — Open a block's view

Go to the view that shows a block's result. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

| argument | type | required | description |
|---|---|---|---|
| `node` | integer (0–1000000000) | yes | The block id. |

#### `view.canvas.read` — Read the canvas

The canvas's pipeline, statuses, issues and last run. (View "Canvas": Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.)

*read-only*

#### `view.train.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

#### `view.train.tab` — Show a Train tab

Switch the Train view to recipe, training (the live run) or runs (compare past runs). (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `recipe`, `training`, `runs`, `finetune` | yes | The tab. |

#### `view.train.recipe` — Set the training recipe

Set what to train and how: model (mlp, cnn, lstm, gru, decoder, or open = full fine-tune of the open Llama-family model), dataset (a file from the Datasets tab: Parquet/CSV/JSONL with a picture or numeric columns and a label, or text), optimizer (adamw, adam, sgd, lion), schedule (cosine, linear, constant), lr, warmup, batch, epochs, accumulation, clip, weight_decay, momentum, seed, max_steps, seq_len, rows, resume (a checkpoint). (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `model` | string |  | mlp, cnn, lstm, gru, decoder or open. |
| `dataset` | path |  | Dataset file. |
| `optimizer` | one of `adamw`, `adam`, `sgd`, `lion` |  | Optimiser. |
| `schedule` | one of `cosine`, `linear`, `constant` |  | Learning-rate schedule after warm-up. |
| `lr` | number |  | Peak learning rate. |
| `warmup` | integer |  | Warm-up steps. |
| `batch` | integer |  | Examples per micro-batch. |
| `epochs` | integer |  | Passes over the training split. |
| `accumulation` | integer |  | Micro-batches per optimiser step. |
| `clip` | number |  | Global gradient-norm clip (0 = off). |
| `weight_decay` | number |  | Weight decay. |
| `momentum` | number |  | SGD momentum (Nesterov when > 0). |
| `seed` | integer |  | Seed for the data order and initial weights. |
| `max_steps` | integer |  | Stop after this many optimiser steps. |
| `seq_len` | integer |  | Tokens per window for text. |
| `rows` | integer |  | Rows to read from the dataset. |
| `resume` | path |  | A checkpoint to continue. |
| `spec` | JSON |  | A network designed in Build → Design: {"decoder": Llama config} or {"input": shape, "layers": [engine layers]} (view.design.train sends it). |
| `design_name` | string |  | Name shown for the designed network. |

#### `view.train.estimate` — Estimate the run

Probe one training step with the recipe: parameters, memory (weights, gradients, optimiser state, activations), time per step and for the whole run. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress), read-only*

#### `view.train.start` — Start training

Start the run with the current recipe (cancellable, one model job at a time, memory-guarded). The run is recorded in the results store when it ends. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress)*

#### `view.train.pause` — Pause training

Pause the running training after the current micro-batch. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

#### `view.train.resume` — Resume training

Continue a paused training run. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

#### `view.train.stop` — Stop training

Stop the run; a checkpoint of the weights and optimiser state is written. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

#### `view.train.compare` — Compare two runs

Show two recorded training runs side by side (loss curves and metrics). Indices count from the oldest run (0). (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `a` | integer | yes | First run index. |
| `b` | integer |  | Second run index. |

#### `view.train.finetune` — Set the fine-tuning recipe

Set up a fine-tune of the open language model (Fine-tune tab): method (lora, qlora = LoRA on a quantised GGUF base, dpo, simpo, orpo, or full = the Recipe tab's full fine-tune), dataset (JSON/JSONL rows: messages / conversations, prompt + completion, instruction + output (Alpaca), text, or prompt + chosen + rejected for preference methods), r, lora_alpha, lora_dropout, target_modules (q_proj k_proj v_proj o_proj gate_proj up_proj down_proj), use_rslora, lr, steps, accum, seq_len, beta (DPO β / ORPO λ / SimPO β), checkpointing, prompts (eval prompts answered by base and tuned). (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `lora`, `qlora`, `dpo`, `simpo`, `orpo`, `full` |  | Fine-tuning method. |
| `dataset` | path |  | Dataset file. |
| `r` | integer |  | LoRA rank. |
| `lora_alpha` | number |  | LoRA alpha (scale α/r, or α/√r with rsLoRA). |
| `lora_dropout` | number |  | Dropout on the adapter input. |
| `target_modules` | string |  | Comma-separated module names (or all-linear). |
| `use_rslora` | boolean |  | Rank-stabilised scaling α/√r. |
| `lr` | number |  | Peak learning rate. |
| `steps` | integer |  | Optimiser steps. |
| `accum` | integer |  | Sequences per optimiser step (gradient accumulation). |
| `seq_len` | integer |  | Longest sequence in tokens (longer rows are cut). |
| `beta` | number |  | DPO β, SimPO β or ORPO λ. |
| `checkpointing` | boolean |  | Activation checkpointing per block (recompute in the backward pass). |
| `prompts` | string |  | Eval prompts separated by \|. |

#### `view.train.ft_estimate` — Estimate the fine-tune

Probe one fine-tuning step: base weight memory, adapter parameters, gradients and optimiser state for the adapters only, activations with and without checkpointing, time per step and for the run. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress), read-only*

#### `view.train.ft_start` — Start fine-tuning

Start the fine-tune of the open model (one model job at a time, refused above 60% of RAM). Writes a PEFT adapter folder (adapter_config.json + adapter_model.safetensors) and checkpoints. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress)*

#### `view.train.ft_pause` — Pause fine-tuning

Pause (pause=true) or continue (pause=false) the running fine-tune. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `pause` | boolean |  | Pause or continue. |

#### `view.train.ft_stop` — Stop fine-tuning

Stop the fine-tune; the adapter so far is saved. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

#### `view.train.ft_chat` — Chat with the adapter

Hot-swap the run's adapter (or a PEFT adapter folder) into the loaded model, without reloading it, and open Chat. adapter=none removes it. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `adapter` | path |  | A PEFT adapter folder, or none. |

#### `view.train.ft_compare` — Compare base and tuned

Answer the eval prompts with the base model and with the adapter, side by side. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress), read-only*

#### `view.train.ft_export` — Export the fine-tuned model

Merge the adapter into the base model (safetensors, Convert's LoRA merge), and optionally write a GGUF of it. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `gguf` | one of `none`, `Q8_0`, `Q6_K`, `Q4_K_M`, `F16` |  | GGUF preset, or none. |

#### `view.train.read` — Read the Train state

The Train view's recipe, live run state, samples, checkpoints and estimate, as data. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

*read-only*

#### `view.upstream.status` — Upstream gaps

What upstream projects list that ModelDive does not support, by category with severity (high: a file opens but values cannot be read; medium: it opens but may not run or is misnamed; low: cosmetic or family detection; info: new releases). From the last check, or from the pinned manifest when nothing was checked. No network. (View "Upstream": What is new upstream (llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX, TFLite) and what ModelDive does not support yet.)

*read-only, works with no model open*

#### `view.upstream.check` — Check upstream now

Read the current lists from public upstream sources (raw GitHub files of llama.cpp, safetensors, transformers, diffusers, ONNX and TensorFlow; the GitHub API for mlx-lm's model directory and llama.cpp's latest release; PyPI JSON for versions) and diff them with what ModelDive supports. Sends nothing about the user or the model; only runs when called. Uses the network. (View "Upstream": What is new upstream (llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX, TFLite) and what ModelDive does not support yet.)

*long-running (a job with progress), uses the network, works with no model open*

#### `view.upstream.filter` — Filter upstream gaps

Show only gaps of one severity and/or one category in the view (data.gaps is not filtered; use the filter in data to read it). (View "Upstream": What is new upstream (llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX, TFLite) and what ModelDive does not support yet.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `severity` | one of `all`, `high`, `medium`, `low`, `info` |  | Severity to show. |
| `category` | one of `all`, `gguf_types`, `gguf_value_types`, `gguf_archs`, `gguf_pre_tokenizers`, `safetensors_dtypes`, `transformers_model_types`, `mlx_lm_models`, `diffusers_pipelines`, `onnx_ops`, `onnx_opset`, `tflite_ops`, `tflite_types`, `releases` |  | Category id. |

#### `view.upstream.roadmap` — Upstream gaps as ROADMAP entries

The gap list as ROADMAP.md lines (the block `modeldive upstream regen --roadmap` writes under 6n). (View "Upstream": What is new upstream (llama.cpp, safetensors, transformers, mlx-lm, diffusers, ONNX, TFLite) and what ModelDive does not support yet.)

*read-only, works with no model open*

#### `view.settings.section` — Show a settings section

Show one section of Settings: general, engine, live, assistant, clients (API client tokens) or privacy. (View "Settings": Appearance, the engine, live view and recording, the assistant's providers and keys.)

| argument | type | required | description |
|---|---|---|---|
| `section` | one of `general`, `engine`, `live`, `assistant`, `clients`, `privacy` | yes | The section. |

#### `view.settings.keyless` — Model routes without a key

Allow (or stop allowing) the OpenAI-compatible model routes to answer from this computer without a client token. Off by default. (View "Settings": Appearance, the engine, live view and recording, the assistant's providers and keys.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Allow without a key. |

#### `view.settings.server` — Turn the local API on or off

Turn the local API and MCP server on or off (as Settings → Privacy & data does). (View "Settings": Appearance, the engine, live view and recording, the assistant's providers and keys.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | On or off. |

#### `view.settings.reset` — Reset settings

Put every setting back to its default (keys, tokens and client tokens are not touched). (View "Settings": Appearance, the engine, live view and recording, the assistant's providers and keys.)

#### `view.settings.read` — Read the settings

Every setting shown (not keys or tokens), as data. (View "Settings": Appearance, the engine, live view and recording, the assistant's providers and keys.)

*read-only*

#### `view.about.read` — About the app

The app's name, version and maker, as the About page shows them. (View "About": What ModelDive is, its version, and who makes it.)

*read-only*

