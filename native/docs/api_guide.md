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
routes (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/tokenize`, `/detokenize`),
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
  the Hub, hosted inference), `admin` (`tokens.*`, `GET /v1/log`, and what opens the app to others: the server and keyless
  settings, `view.settings.reset`, `view.serve.show_token`, turning headset mode on or off and
  removing a headset). A missing scope is 403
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
- Limits: request head 32 KB, 100 headers, body 16 MB (413 beyond), 5 s to send the head and 30 s for the body,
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
