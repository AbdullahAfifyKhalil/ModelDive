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

#### `model.recent` — Recently opened models

The models opened lately on this computer, newest first: index, name, what kind of model it is and whether the file is still there; and the examples that come with the app, one per kind.

*read-only, works with no model open*

#### `model.example` — Open an example model

Open one of the small models that come with the app (no download), one per kind of model; model.recent lists them.

*long-running (a job with progress), works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `name` | one of `language`, `digits`, `autoencoder`, `dense`, `text`, `wave`, `transformer`, `graph`, `molecule` | yes | Which example. |

#### `model.reopen` — Open a recent model again

Open one of the models in model.recent by its index. Only models already opened on this computer can be named this way.

*long-running (a job with progress), works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–1000) | yes | Its index in model.recent, from 0. |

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

#### `views.explain` — Explain a screen

Explain a view for a newcomer, a student or an expert, from the view's own description, what it shows now (its context) and the glossary words in them; also lists what can be done there. Default view: the current one (or, from Explain this screen, the one shown before it).

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string |  | View name, e.g. Attention. |
| `audience` | one of `newcomer`, `student`, `expert` |  | Who it is for (default newcomer). |

#### `views.context` — Read a view

What a view is showing, in words (context) and as numbers (data: its whole last result), without switching to it.

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `view` | string | yes | View name, e.g. Attention, Logit lens, Tensors. |

#### `views.keep` — Keep a view's result

Store what a view measured last among the kept results (results.list), so it can be compared with a later run of the same view (results.compare). Run the view, keep it, change something, run and keep again, then compare the two ids.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string | yes | View name, e.g. What-if lab, Perplexity. |

#### `views.scene` — A view's 3-D scene

The 3-D scene a view would show (nodes and edges, as the headset gets them), without switching to it.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string | yes | View name, e.g. Algorithms, Datasets 3-D, Bioinformatics. |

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

*read-only, works with no model open*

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
| `image` | path |  | Path to a local picture (PNG, JPEG, GIF, BMP or WebP) to attach. |
| `clear_images` | boolean |  | Remove pending attached pictures. |
| `about_view` | boolean |  | Attach the current view's context, as the view header's Ask AI does. |
| `send` | boolean |  | Send the question at once. |
| `stop` | boolean |  | Stop the answer being written, as the panel's Stop button does. |
| `confirm` | one of `allow`, `always`, `deny` |  | Answer the assistant's held tool calls (those that write files, use the network or change settings), as its Allow / Always / Deny buttons do. |

#### `assistant.state` — Assistant state

The assistant panel as the user sees it: open or not, its button's state (Closed, Open, Thinking, NeedsSetup), provider and model, suggested questions, the input and attachment, and the conversation with each tool call as a step.

*read-only, works with no model open*

### learn

#### `learn.why` — The idea behind a view

The idea a view rests on, as a short animated lesson (softmax, attention, gradient descent…). Without idea: the list. With one: opens it. From zero: the view Start here.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `view` | string |  | View name (default: the current one). |
| `idea` | string |  | Id of the idea to open, from the list. |

#### `learn.progress` — Progress in the course

The lessons of Start here that are done and where the reader stopped. finished marks lessons as done (never undone here), at keeps the place. The window and the headset share it.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `finished` | string |  | Lesson ids, separated by commas. |
| `at` | string |  | Where the reader is: lesson id, a colon and the step from 0. |
| `project` | string |  | Begin or go on with a guided project: its id. The answer lists every project with its step. |

#### `learn.equations` — The running equations as a picture

What the current view is calculating, as formulas with the run's real numbers: the card on stage as a PNG (base64), its number and how many there are. step chooses another card. For the headset; in the window use the view's own equations action.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `step` | string |  | Card number from 1, id, next or back. |
| `on` | boolean |  | Switch the view to its Equations first. |
| `at` | number (0–1) |  | The moment of the card's animation, 0 to 1 (default: where the window is). |

#### `learn.ask` — Ask the assistant about what is shown

Put a question to the window's assistant, with what the current view shows attached, and send it. For the headset, where one asks from inside; read the answer with assistant.state. What the assistant wants to change or write is still asked about in the window.

*uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `question` | string | yes | The question. |
| `seen` | string |  | What the person is looking at, in words (a part and its description). |

### models

#### `models.start` — Start a ready model

Open one of the models of the ready catalogue (models.ready) with its example, read over the network from Hugging Face. Any other model: models.use.

*long-running (a job with progress), uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `repo` | string | yes | owner/name, as models.ready lists it. |

### app

#### `app.film` — Play the introduction film

Play the narrated film that shows what ModelDive is, over the whole window (Escape ends it).

*works with no model open*

#### `app.tour` — Take the tour

Start the guided tour of the window; with page=true act out the most important things to do on the page in front (what a page shows by itself the first time it is opened); or with setup=true the first-run setup (goal, language, look, and connecting an AI tool or key for the assistant).

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `page` | boolean |  | Show what can be done on the page in front instead of the tour. |
| `setup` | boolean |  | Open the setup instead of the tour. |

#### `app.theme` — Light or dark

The app's theme: the choice (system, light or dark), the theme shown now, and its main colours. Pass appearance to change it; the window switches at once and the choice is kept.

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `appearance` | one of `system`, `light`, `dark` |  | system, light or dark (leave out to only read). |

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

### kaggle

#### `kaggle.search` — Search Kaggle

Search Kaggle datasets, Kaggle Models (including the former TensorFlow Hub models) or competitions (competitions need the user's Kaggle credentials).

*long-running (a job with progress), read-only, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `kind` | one of `datasets`, `models`, `competitions` |  | What to search (default datasets). |
| `query` | string |  | Words to search for. |
| `sort` | one of `hottest`, `votes`, `updated`, `active`, `published`, `hotness`, `downloadCount`, `voteCount`, `notebookCount`, `createTime` |  | Order: datasets hottest/votes/updated/active/published; models hotness/downloadCount/voteCount/notebookCount/createTime. |
| `file_type` | one of `all`, `csv`, `sqlite`, `json`, `bigQuery`, `parquet` |  | Datasets: file type. |
| `license` | one of `all`, `cc`, `gpl`, `odb`, `other` |  | Datasets: licence group. |
| `max_size` | integer |  | Datasets: largest size in bytes. |
| `framework` | string |  | Models: a framework such as tensorFlow2, pyTorch, jax, keras, tfLite. |
| `owner` | string |  | Models: an owner such as google. |

#### `kaggle.info` — Kaggle page

A Kaggle dataset (owner/slug, versions, licence, files with sizes), model (every framework and variation with its latest version and licence; with framework + variation also that version's files) or competition's data files. Accepts kaggle://… and kaggle.com links.

*long-running (a job with progress), read-only, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `ref` | string | yes | kaggle://datasets/owner/slug[@version], kaggle://models/owner/model[/framework/variation[/version]], kaggle://competitions/slug, or a kaggle.com link. |

#### `kaggle.open` — Open from Kaggle

Open a Kaggle model variation in the app (large files stay on Kaggle, read by range), or a dataset / competition's files in Datasets (or Datasets 3-D with view=3d); dataset files are downloaded into the app's cache first (resumable; tables over 32 MB as a preview of their first 32 MB).

*long-running (a job with progress), uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `ref` | string | yes | kaggle://… or a kaggle.com link; a file after the slug opens only that file. |
| `view` | one of `datasets`, `3d` |  | For datasets: datasets (default) or 3d. |

#### `kaggle.download` — Keep a Kaggle copy

Download a whole Kaggle dataset version, model variation version or competition's data into kagglehub's cache layout (~/.cache/kagglehub or $KAGGLEHUB_CACHE, with the .complete marker), resuming partial files. Returns the folder.

*long-running (a job with progress), writes a file, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `ref` | string | yes | kaggle://… or a kaggle.com link. |

### models

#### `models.ready` — Ready models

The ready catalogue: Hugging Face models checked to run in ModelDive, by what they are for (chat, translate, recognise a picture, read text aloud, predict from a table, proteins…). Use it first when the user does not know which model to pick; hub.search looks at all of Hugging Face. Gives repo, name, purpose, what it does, bytes, licence, whether this computer has the memory, whether it is downloaded, and whether Hugging Face can run it.

*read-only, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `query` | string |  | Only those matching these words (name or purpose). |

#### `models.use` — Use a model now

Open a Hugging Face model and start it with an example on the page that suits it: here (read over the network, nothing saved as a download), or on Hugging Face's own service with hosted=true (needs a token, may cost money, and what is written goes to Hugging Face).

*long-running (a job with progress), uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `repo` | string | yes | owner/name, for example from models.ready. |
| `hosted` | boolean |  | Hugging Face runs it (default false). |

#### `models.download` — Download a model

Download a whole Hugging Face model into the shared cache (~/.cache/huggingface/hub) so it opens without the internet. Tell the user the size first. It runs in the background (jobs.list shows it, jobs.cancel stops it, and starting it again goes on from where it stopped).

*writes a file, uses the network, works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `repo` | string | yes | owner/name. |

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

### spaces

#### `spaces.tokenize` — Tokenization space: tokenize

Tokenize `text` with the open language model's tokenizer and explain it: tokens (id, text, bytes), per word the BPE merges across the word in the order applied (rank, parts), the adjacent pairs left unmerged, and the lattice of vocabulary pieces matching stretches of the word with the path taken. With `compare` also the comparison model's tokenizer.

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |
| `compare` | boolean |  | Also tokenize with the comparison model (when one is open). |

#### `spaces.vocabulary` — Tokenization space: vocabulary forest

An even sample of the vocabulary: per id its text, byte length, merge depth (height of its merge tree) and the rank of its last merge (lower = learned earlier = more frequent).

*read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `count` | integer |  | How many ids (default 2000, at most 8000). |

#### `spaces.embedding` — Embedding space: ask

Questions about the open language model's embedding table. op=neighbours (word or id, k): nearest tokens by cosine through an HNSW index; op=analogy (a, b, c, k): nearest to a − b + c; op=direction (from, to, k): the tokens furthest along and against the direction; op=select (ids): what a set of tokens shares; op=umap (count): a 3-D UMAP of a sample; op=compare (ids): neighbour agreement with the comparison model; op=align (count): the two models' shared tokens as two clouds in one frame (the comparison model's rows turned onto this model's by the best orthogonal map); op=neuron (layer, unit): the tokens an MLP neuron's output weights promote and suppress and the tokens its input weights read; op=status: the index.

*long-running (a job with progress), read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `neighbours`, `analogy`, `direction`, `select`, `umap`, `compare`, `align`, `neuron`, `status` | yes | What to ask. |
| `word` | string |  | neighbours: a word (its first token). |
| `id` | integer |  | neighbours: a token id. |
| `a` | string |  | analogy: a (as in a − b + c). |
| `b` | string |  | analogy: b. |
| `c` | string |  | analogy: c. |
| `from` | string |  | direction: start word. |
| `to` | string |  | direction: end word. |
| `ids` | list of strings |  | select / compare / umap: token ids. |
| `layer` | integer |  | neuron: the layer. |
| `unit` | integer |  | neuron: the MLP neuron (its index in the intermediate layer). |
| `k` | integer |  | How many results (default 8). |
| `count` | integer |  | umap: sample size (default 4000, at most 12000). |

#### `spaces.circuits` — Model anatomy: circuits

What the parts of the open language model are, from its weights. op=anatomy: per layer the mixer (attention with heads / key-value groups / rotary frequencies / window / sinks, or the recurrent kind), where the norms sit, the feed-forward kind (dense, experts, channel mix). op=heads: every head's QK and OV statistics on the direct path (copying, suppression, same-token matching, positional kernel and its peak offset, rotary bands), built once in the background. op=head (layer, head, ids): one head's QK and OV matrices over the given tokens, its positional kernel, the tokens it copies, and its Q/K/V composition with earlier and later heads. op=mlp (layer, k): the layer's MLP neurons clustered by output direction, each cluster with the tokens it promotes. op=examples (layer, unit): the neuron's strongest activations over a small built-in corpus, in context.

*long-running (a job with progress), read-only* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `anatomy`, `heads`, `head`, `mlp`, `examples` | yes | What to ask. |
| `layer` | integer |  | head / mlp / examples: the layer. |
| `head` | integer |  | head: the head. |
| `unit` | integer |  | examples: the MLP neuron. |
| `k` | integer |  | mlp: how many clusters (default 12, 4 to 16). |
| `ids` | list of strings |  | head: token ids for the matrices (at most 24; the sample fills the rest). |
| `text` | string |  | head: a text whose tokens to use for the matrices when no ids are given. |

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

#### `view.model_mri.scan` — Scan the weights

Scan every matrix of the open model, slice by slice (embedding, then each block's q, k, v, o, gate, up, down): mean, σ, mean |w|, max |w|, outliers beyond 6σ, Frobenius norm and a pooled magnitude grid. Live, recorded. (View "Model MRI": Fly through the model's weights slice by slice in 3-D, and record the flight as a video.)

*long-running (a job with progress)* For: text-generation, not-runnable.

#### `view.model_mri.fly` — Fly through

Move the camera first person through the stack of slices, front to back. (View "Model MRI": Fly through the model's weights slice by slice in 3-D, and record the flight as a video.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `record` | boolean |  | Also save the flight as an MP4 video (macOS; saved in the recordings folder from Settings). |

#### `view.model_mri.scene` — Edit the 3-D scene

The MRI stack: select, isolate, colour, walk inside, orbit, spin, stats. (View "Model MRI": Fly through the model's weights slice by slice in 3-D, and record the flight as a video.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.math.select` — Show a block's equations

Choose the block (layer, or -1 for embedding / output parts by index) and equation shown; sets the Workspace layer. Returns the equations with their symbols linked to tensors. (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `block` | integer |  | Block index in the derivation (0 = embedding, 1.. = layers, last = output). |
| `equation` | integer |  | Equation index within the block. |
| `symbol` | string |  | A symbol id to select (its tensor becomes the Workspace tensor). |

#### `view.math.tab` — Switch the Math tab

Show formulas, the step-through, whole-model maths, paradigm lessons, the physics fixtures, the live lab or the variant / family cards. (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `formulas`, `step`, `whole`, `paradigms`, `physics`, `lab`, `variants` | yes | Which tab. |

#### `view.math.lab` — Set the live lab

Choose the live-lab panel and what-if values; they re-run live. Returns the lab state. (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `panel` | one of `whatif`, `training`, `record`, `story` |  | Panel. |
| `temperature` | number (0.05–2.5) |  | Sampling temperature. |
| `top_k` | integer (0–40) |  | Top-k (0 = all). |
| `log_eps` | number (-12–1) |  | log10 of the norm epsilon. |
| `nudge` | number (-8–8) |  | Residual nudge α. |
| `unit` | integer |  | Residual direction. |
| `step` | integer |  | Training step shown (sets the shared clock). |

#### `view.math.code` — Show a formula's code

Open the read-only source view for a reference such as 'crates/engine/src/ops.rs Norm::apply'; returns file:line. (View "Math": The real equations of every block, with the model's own numbers.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `reference` | string | yes | File path and function. |

#### `view.math.level` — Explanation depth

Explanations at beginner, intermediate or expert depth. (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `level` | one of `beginner`, `intermediate`, `expert` | yes | Depth. |

#### `view.math.step` — Step through a block on a real input

Walk the chosen layer at a token on the Workspace prompt with the derived equations, checked stage by stage against the engine; returns every stage's values and the engine difference. (View "Math": The real equations of every block, with the model's own numbers.)

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer |  | Layer, from 0. |
| `token` | integer |  | Token position, from 0. |

#### `view.math.get` — Get the current maths and values

Return the derivation (every equation in LaTeX with symbols, tensors, shapes, papers, explanations), the step-through values, the clock and whole-model numbers, for follow-up questions. (View "Math": The real equations of every block, with the model's own numbers.)

*read-only*

#### `view.math.temperature` — Set the softmax temperature

Set the temperature of the live softmax in the step-through (0.1-4). (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `value` | number (0.1–4) | yes | Temperature. |

#### `view.math.play` — Play through the tokens

Start or stop stepping through every token in turn (the shared clock). (View "Math": The real equations of every block, with the model's own numbers.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Play or pause. |

#### `view.math.export` — Export the maths

Write the derivation and the current step-through as LaTeX, Markdown or a Jupyter notebook. (View "Math": The real equations of every block, with the model's own numbers.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `latex`, `markdown`, `notebook` | yes | Format. |
| `path` | path | yes | Where to write the file. |
| `overwrite` | boolean |  | Replace an existing file. |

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

Switch the Health view between the tensor report and the weight spectra. (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `report`, `spectra` | yes | report or spectra. |

#### `view.health.spectra` — Compute weight spectra

Singular-value spectra of every weight matrix: power-law alpha of the eigenvalue tail, stable rank, eigenvalues outside the Marchenko–Pastur bulk (spikes), per layer. (View "Health": Checks every tensor for broken values, dead weights and outliers, and charts them layer by layer.)

*long-running (a job with progress)*

#### `view.trust.scan` — Scan again

Run the safety scan again over the model's files (pickles walked opcode by opcode, never executed; Keras Lambda layers; custom code; chat templates; safetensors headers) and re-read the provenance card. (View "Trust": Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share.)

*long-running (a job with progress)*

#### `view.trust.tab` — Choose a tab

Show the safety findings, the provenance and licence card, or the file fingerprints. (View "Trust": Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `safety`, `provenance`, `fingerprints` | yes | Which tab. |

#### `view.trust.fingerprints` — Compute fingerprints

Compute the SHA-256 of every model file (streamed; the list fills in as each file finishes). Compare with the Hub's LFS hashes or a publisher's checksums. (View "Trust": Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share.)

*long-running (a job with progress)*

#### `view.trust.report` — Export report

Write a shareable, self-contained HTML report (summary, safety scan, provenance and licence, fingerprints) in the app's language; print it to PDF from a browser. (View "Trust": Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | Where to write it (.html). |
| `fingerprints` | boolean |  | Compute SHA-256 fingerprints first if they are missing (reads every file). |
| `overwrite` | boolean |  | Replace the file when it exists. |

#### `view.trust.read` — Read the trust card

The safety scan, the provenance and licence card and the fingerprints, as data. (View "Trust": Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share.)

*read-only*

#### `view.model_card.make` — Make the model card

Build the honest model card for the open model: identity and licence from its files, size measured from the weights, every result ModelDive has recorded for it, the README's benchmark claims set against measurements, the sections a card should have and does not, and a running-cost estimate. Every line is marked measured / from the files / claimed / missing. (View "Model card": An honest model card: what was measured, what the files say, what is only claimed and what is missing.)

*read-only*

#### `view.model_card.check` — Check the model now

Measure what the card can be sure of: read every weight for broken numbers and, for a language model, how well it reads ordinary English (against shuffled words and letter counts), which of twelve languages it reads best, how fast it writes here and whether it repeats itself. The lines join the card as measured. (View "Model card": An honest model card: what was measured, what the files say, what is only claimed and what is missing.)

*long-running (a job with progress)*

#### `view.model_card.only` — Show one kind of line

Show only the lines that were measured, come from the files, are only claimed, or are missing. (View "Model card": An honest model card: what was measured, what the files say, what is only claimed and what is missing.)

| argument | type | required | description |
|---|---|---|---|
| `source` | one of `all`, `measured`, `from_files`, `claimed`, `missing` | yes | Which lines. |

#### `view.model_card.open` — Open the page that fills a gap

Open the page that would measure or check a claimed or missing line of the card. (View "Model card": An honest model card: what was measured, what the files say, what is only claimed and what is missing.)

| argument | type | required | description |
|---|---|---|---|
| `label` | string | yes | The line, as the card names it. |

#### `view.model_card.save` — Save the model card

Write the card as Markdown. (View "Model card": An honest model card: what was measured, what the files say, what is only claimed and what is missing.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Where to write the .md file. |

#### `view.deploy.context` — Choose the context length

The context the KV cache is sized for. (View "Deploy": Commands to serve and call this model, and the machines it fits.)

| argument | type | required | description |
|---|---|---|---|
| `tokens` | one of `4096`, `16384`, `32768`, `131072` | yes | Context length in tokens. |

#### `view.deploy.read` — Read the deployment advice

For each class of machine: the best precision that fits, memory, a bandwidth speed ceiling and suggested runtimes, as data. (View "Deploy": Commands to serve and call this model, and the machines it fits.)

*read-only*

#### `view.deploy.check` — Try the server

Start this model's OpenAI-compatible server as its own program on a free port of this computer, ask it once, again, and with 2, 4 and 8 requests at the same time (asking again whenever it is busy), then stop it. Reports the start-up time, waits and tokens per second. Language models on this computer only. (View "Deploy": Commands to serve and call this model, and the machines it fits.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | What to ask. |
| `tokens` | integer (1–512) |  | Tokens per answer. |

#### `view.deploy.show` — Show the check, commands, files or machines

Show one page of Deploy: the check of a real server, the commands, the files, or the machines the model fits. (View "Deploy": Commands to serve and call this model, and the machines it fits.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `check`, `commands`, `files`, `machines` | yes | The page. |

#### `view.experts.compare` — Compare the experts

Find the experts and compare them layer by layer (cosine similarity of their weights), against the likeness random weights of that size would show. (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

*long-running (a job with progress)*

#### `view.experts.matter` — Measure whether the difference matters

Read a text without each expert of one layer in turn, and set the rise of the loss beside how different that expert is (rank correlation with a permutation test). (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text (at most 256 tokens are used). |
| `layer` | integer (0–10000) |  | A layer with experts, as numbered in the model (default the one shown). |

#### `view.experts.layer` — Choose a layer

Show one layer's expert × expert similarity and each expert's distinctness. (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000) | yes | Index into the layers with experts (0 = the first of them). |

#### `view.experts.show` — Show the likeness or what it matters

Choose what the page shows. (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `alike`, `matter` | yes | alike or matter. |

#### `view.experts.read` — Read the experts

The experts found and how alike they are, as data. (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

*read-only*

#### `view.experts.open` — Open the layer elsewhere

Open the chosen layer in Routing or Tensors, or, for a dense model, Neuron biographies. (View "Experts": For mixture-of-experts models: how alike the experts are, and whether the difference matters.)

| argument | type | required | description |
|---|---|---|---|
| `view` | one of `Routing`, `Tensors`, `Neuron biographies` | yes | Where. |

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

Put text in the Tokenizer view and cut it into the model's tokens; the result lists every token's id and text piece, and whether they read back as the same text. (View "Tokenizer": How text is cut into the pieces the model reads.)

*long-running (a job with progress)* For: text-generation, text-to-text, speech-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |

#### `view.tokenizer.select` — Select a token

Select one token of the text (the selection is shared: Attention, Logit lens… follow it). (View "Tokenizer": How text is cut into the pieces the model reads.)

** For: text-generation, text-to-text, speech-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000000) | yes | Token index in the text, from 0 (start tokens not counted). |

#### `view.tokenizer.ids` — Token ids

The token ids of the text shown (what Copy ids copies). (View "Tokenizer": How text is cut into the pieces the model reads.)

*read-only* For: text-generation, text-to-text, speech-to-text, text-encoder, not-runnable.

#### `view.tokenizer.show` — Show the pieces, the languages or the vocabulary

Choose what the page shows: the pieces of the text, what the same sentence costs in each language, or the whole vocabulary. (View "Tokenizer": How text is cut into the pieces the model reads.)

** For: text-generation, text-to-text, speech-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `pieces`, `languages`, `vocabulary` | yes | pieces, languages or vocabulary. |

#### `view.tokenizer.search` — Find a token in the vocabulary

Filter the vocabulary by a token's text or id. (View "Tokenizer": How text is cut into the pieces the model reads.)

** For: text-generation, text-to-text, speech-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | Part of the token's text, or its id (empty shows all). |

#### `view.embedding_space.map` — Map the embedding space

Fit principal axes on the embedding table, place every token (20 coordinates, 16 k-means clusters), and trace `prompt` through the layers. Live, recorded. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | Prompt whose tokens are lit with their layer-by-layer path. |
| `points` | integer |  | How many tokens to draw (default 30000; up to the whole vocabulary). |

#### `view.embedding_space.find` — Find a word

Light a word's token and its 12 nearest neighbours by cosine over the whole embedding table, and fly the camera to it. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `word` | string | yes | The word. |

#### `view.embedding_space.analogy` — Analogy

a − b + c: the 5 nearest tokens to the vector, drawn as arrows. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `a` | string | yes | e.g. king |
| `b` | string | yes | e.g. man |
| `c` | string | yes | e.g. woman |

#### `view.embedding_space.layout` — Layout

Lay the galaxy out by the first three PCA axes or by UMAP (fitted on 6000 tokens, the rest placed through an HNSW index); reports neighbours kept for both. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `kind` | one of `pca`, `umap` | yes | pca or umap |

#### `view.embedding_space.steer` — Steer and re-run

Add (row(toward) − row(away)) × strength residual norms after `layer` and re-run the prompt; the steered trail and its next token are drawn beside the plain one. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `toward` | string | yes | e.g. queen |
| `away` | string | yes | e.g. king |
| `layer` | integer |  | Layer (default 8). |
| `strength` | number |  | Residual norms (default 4). |

#### `view.embedding_space.compare` — Compare with a second model

Fit the first loaded extra session's embedding galaxy and align it to this one by orthogonal Procrustes over the shared token ids. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

*long-running (a job with progress)* For: text-generation, not-runnable.

#### `view.embedding_space.scene` — Edit the 3-D scene

The galaxy: select, isolate, colour, walk inside, orbit, spin, stats. (View "Embedding space": Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.tokenization_space.tokenize` — Tokenize the text

Show `text` as bytes, merge trees, token ids and embedding rows in 3-D (and the comparison model's tokenizer in front when one is open). (View "Tokenization space": Walk through how text becomes bytes, merges, token ids and embedding rows, live as you type.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |
| `chat` | boolean |  | Wrap it in the model's chat template first. |
| `forest` | integer |  | How many vocabulary entries the background forest shows (default 1500). |

#### `view.tokenization_space.scene` — Edit the 3-D scene

The tokenization structure: select, isolate, colour, walk inside, orbit, spin, stats. (View "Tokenization space": Walk through how text becomes bytes, merges, token ids and embedding rows, live as you type.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.start_here.open_lesson` — Open a lesson

Open a lesson of the beginner's course by id, title (or part of it) or number, and play it. (View "Start here": A course from zero: animated lessons with a voice, things to try, and the maths behind it.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Lesson id, title, part of the title, or its number from 1. |

#### `view.start_here.practise` — Practise

Start a round of exercises: what is due today, or the ones of one lesson. (View "Start here": A course from zero: animated lessons with a voice, things to try, and the maths behind it.)

| argument | type | required | description |
|---|---|---|---|
| `lesson` | string |  | Lesson id; empty for what is due today. |

#### `view.start_here.find_level` — Find my level

Start the short placement test that says where on the road to begin. (View "Start here": A course from zero: animated lessons with a voice, things to try, and the maths behind it.)

#### `view.start_here.project` — Start a project

Start or go on with a guided project (real work in the app's views, checked by the app): meet, program, clean, flowers, sales, writer, tune, judge, pages, helper, shrink, serve, yours. Empty shows the list with how far each one is. (View "Start here": A course from zero: animated lessons with a voice, things to try, and the maths behind it.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | The project's id; empty for the list. |

#### `view.start_here.all_lessons` — Show all lessons

Show the course's chapters and lessons. (View "Start here": A course from zero: animated lessons with a voice, things to try, and the maths behind it.)

#### `view.code_lab.read` — Read the Code lab

The open program, what it printed, its error with advice, the variables, the exercises solved, and every page there is. (View "Code lab": Write Python and run it here, with nothing to install.)

*read-only*

#### `view.code_lab.write` — Write a program

Put a program into the editor of the open page (a small Python: math, random and statistics only; no files, network or other modules). (View "Code lab": Write Python and run it here, with nothing to install.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `code` | string | yes | The whole program. |
| `inputs` | string |  | What input() reads, one answer per line. |

#### `view.code_lab.run` — Run the program

Run the program in the editor, or the given one (it replaces the editor's). It is stopped after ten seconds. (View "Code lab": Write Python and run it here, with nothing to install.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `code` | string |  | A program to put into the editor first. |

#### `view.code_lab.check` — Check the exercise

Run the program as an answer to the open exercise and say whether it is right. (View "Code lab": Write Python and run it here, with nothing to install.)

*long-running (a job with progress)*

#### `view.code_lab.exercise` — Open an exercise

Open an exercise by its id or title (ids: the pages that begin with t: in read). (View "Code lab": Write Python and run it here, with nothing to install.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | The exercise. |

#### `view.code_lab.example` — Open a lesson's program

Open the program that belongs to a lesson, by the lesson's id (py-first, py-for…); empty for the free page. (View "Code lab": Write Python and run it here, with nothing to install.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | The lesson. |

#### `view.code_lab.step` — Go to a step of the run

Show the program step by step: which line runs, what the names hold and what is printed so far. (View "Code lab": Write Python and run it here, with nothing to install.)

| argument | type | required | description |
|---|---|---|---|
| `step` | integer (1–800) | yes | The step, from 1. |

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

#### `view.explain_this_screen.explain` — Explain a screen

Explain a view for an audience, from its own description, what it shows now and the glossary words in them (the app-level call views.explain does the same without switching here). (View "Explain this screen": Any screen of the app explained for a newcomer, a student or an expert, from what the screen itself says and shows.)

| argument | type | required | description |
|---|---|---|---|
| `view` | string |  | View name, e.g. Attention (default: the view shown before this one). |
| `audience` | one of `newcomer`, `student`, `expert` |  | Who it is for. |

#### `view.guided_investigations.investigate` — Run an investigation

Answer a question about the open model with real measurements on other pages, weigh what they found and conclude with a confidence. For every model: origin (relatives on this computer), sound (broken weights, unsafe files). For language models: memorisation, concept (where a property is held; encoders too), languages, memory (how far back it looks), learning (does it learn a fact or its words), cost (quick enough here). own runs your steps. The run goes to the results history (kind investigation). (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `investigation` | one of `origin`, `sound`, `memorisation`, `concept`, `languages`, `memory`, `learning`, `cost`, `own` |  | Which question. |
| `guess` | integer (1–4) |  | Your guess before it runs: the number of an answer, from 1. |
| `question` | string |  | own: the question in your words. |
| `steps` | string |  | own: one step per line, "view.page.action \| field < number"; the part after the bar is what you expect of the page's data (a path such as permutation.p) and may be left out. |

#### `view.guided_investigations.choose` — Choose a question and a guess

Choose the question and the guess without running anything. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

| argument | type | required | description |
|---|---|---|---|
| `investigation` | one of `origin`, `sound`, `memorisation`, `concept`, `languages`, `memory`, `learning`, `cost`, `own` |  | Which question. |
| `guess` | integer (0–4) |  | The number of an answer, from 1; 0 for none. |

#### `view.guided_investigations.add` — Add a step to your own investigation

Add a step to your own investigation: an action of another page that needs no argument. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

| argument | type | required | description |
|---|---|---|---|
| `call` | string | yes | For example view.health.check. |
| `expect` | string |  | What you expect, for example bits_per_character < 3. |

#### `view.guided_investigations.steps` — List the possible steps

The actions that can be a step for the open model. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

*read-only*

#### `view.guided_investigations.stop` — Stop the investigation

Stop after the running step. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

#### `view.guided_investigations.save` — Save the report

Write the investigation as a Markdown report: question, guess, conclusion with its confidence, and every finding. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Where to write the .md file. Without it a save dialog opens. |

#### `view.guided_investigations.read` — Read the investigation

The question, the evidence and the conclusion, as data. (View "Guided investigations": Pick a question and your guess: real measurements on other pages decide, and the evidence is weighed.)

*read-only*

#### `view.live.run` — Run the prompt live

Run a prompt in the Live view so the user can watch the model work, token by token (or step by step for diffusion and contrastive models). (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

*long-running (a job with progress)* For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The prompt. |
| `seed` | integer (0–9000000000000000) |  | GAN and flow models: the seed whose sample to replay. |
| `file` | path |  | Speech models (wav2vec 2.0, HuBERT, Whisper): the recording to hear (default: the shared one). |
| `drawing` | string |  | Models that look at pictures: one drawn by hand, a square of digits from 0 (empty) to 9 (full), row by row. |
| `digit` | integer (0–9) |  | Models that look at pictures: a handwritten digit, 0 to 9. |

#### `view.live.options` — Set Live's options

Language models in Live: the sampling temperature, how many layers' guesses (logit lens) to show — 0 off, 1 some, 2 every layer — how many MLP neurons to keep per token and layer (with raw K/V and direct logit attribution; 0 = off, bounded memory), and what the headset colours by. Applies to the next run. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `temperature` | number |  | 0 to 1.5. |
| `guesses` | integer (0–2) |  | 0 off, 1 some, 2 every layer. |
| `neurons` | integer |  | Top-k neurons kept per token and layer, 0 to 256 (default 16). |
| `colour` | string |  | default, activation, dla, gradient, quant or kv. |
| `chat` | boolean |  | Wrap the prompt in the chat template (default on); off = plain completion. |

#### `view.live.stop` — Stop the run

Stop the Live run in progress. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

#### `view.live.forecast` — Replay a forecast live

Time-series forecasters: forecast the series (a CSV or the built-in example) and replay it step by step — the context window sweeping over the pieces, the fan growing, attention arcs. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `seed` | integer |  | Sampling seed. |
| `file` | path |  | A CSV to forecast (optional). |

#### `view.live.intervene` — Intervene and re-run

Language models in Live: change one part and run the prompt again so the flow and the answer can be compared (the unchanged answer is shown beside it) — silence a head (part=head, layer + head), scale a head's output (part=head_scale, layer + head + scale), silence a layer's attention or MLP block (part=attention|mlp), add to one MLP neuron (part=neuron, layer + unit + scale), steer one residual channel (part=channel, layer + unit + scale), steer along a residual direction made from words (part=direction, layer + toward/away + scale), or patch the residual from another prompt's run after a layer (part=patch, layer + source; at the positions where the two prompts' tokens differ when they have the same length, else the last position). clear=true removes every intervention. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer |  | Layer. |
| `head` | integer |  | Head (part=head, head_scale). |
| `part` | string |  | head, head_scale, attention, mlp, neuron, channel, direction or patch. |
| `unit` | integer |  | Neuron (part=neuron) or channel (part=channel). |
| `scale` | number |  | Head scale, amount added to the neuron/channel, or direction strength. |
| `toward` | string |  | part=direction: a word to steer toward. |
| `away` | string |  | part=direction: a word to steer away from. |
| `source` | string |  | part=patch: the other run's prompt. |
| `clear` | boolean |  | Remove every intervention first. |

#### `view.live.gradient` — Gradient for this token

Language models in Live: one backward pass for the chosen token's logit — the gradient at every layer's residual stream (and gradient × activation per channel), shown in the Neurons style and as a colour-by in the headset. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `token` | integer |  | Token index (default: the one on stage). |

#### `view.live.quant` — Measure quantisation error

Language models in Live: the simulated 4-bit (blocks of 32) round-trip error of every layer's weights, per layer and per weight block (colour-by quant in the headset). (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation.

#### `view.live.scene` — Edit the 3-D scene

Live's Scene style (the real-data 3-D scene, also the headset's): op=select (rule like `kind=head layer>=3 layer<=5 label~attn`, or id; add=true extends), isolate, hide, show_all, pin, colour (by=scene|kind|value|layer), undo, redo, walk (first person; id or x,y,z), orbit (yaw, pitch, dist, id), reset, ablate / steer (scale) / patch (source) on the selection — these re-run the model and the scene morphs — and stats (measured frame time, parts drawn, click-to-feedback latency). (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `ablate`, `steer`, `patch`, `stats` | yes | What to do. |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, head=, token<, unit=, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `scale` | number |  | steer: amount added to the neuron (default 4). |
| `source` | string |  | patch: the other run's prompt. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |

#### `view.live.episode` — Run an episode

RL policies: run one seeded episode in a built-in environment (CartPole-v1, MountainCar-v0, Pendulum-v1, Acrobot-v1, GridWorld-5x5) and replay it. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `env` | string |  | Environment id; default: the one the policy fits. |
| `seed` | integer |  | Reset seed (Gymnasium-exact). |

#### `view.live.style` — Choose Live's style

Which picture Live shows: galaxy, 3d, text, layers, neurons, scene or equations for language models (conveyor for recurrent ones, cell for CellGemma); for every other kind of model, equations or its own picture (any other name). (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `style` | one of `galaxy`, `3d`, `text`, `layers`, `neurons`, `scene`, `equations`, `conveyor`, `cell` | yes | The style. |

#### `view.live.equations` — Show the running equations

Live's Equations style: what is being calculated now as formulas with the run's real numbers, one card per operation. Choose the card (step: its number, id, next or back), the layer and head, the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. Returns every card with its formula, values and the check against the engine. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation, text-to-text, speech-to-text, text-to-speech, vision, image-generation, rl-policy, time-series, graph, generative, recommender, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the style (default) or leave it. |
| `step` | string |  | Card number from 1, card id, next or back. |
| `layer` | integer |  | Language models: the layer. |
| `head` | integer |  | Language models: the attention head. |
| `zoom` | one of `pipeline`, `step`, `number` |  | The camera. |
| `trace` | integer |  | Index of the result to trace back. |
| `playing` | boolean |  | Play or pause. |
| `speed` | number |  | 0.5, 1, 2 or 4. |

#### `view.live.cell` — Run CellGemma single-cell perturbation live

Switch Live into CellGemma mode (Context + Perturbation → Residual Response → Diff. Expression / Perturbation Effects / Obs. vs. Pred.), optionally set context, perturbation kind/name/SMILES and Stage 2 ExpressionDecoder, and run live generation. (View "Live": Watch the model think in real time: where each token lives, what it attends to, what every layer guesses.)

** For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `context` | one of `clinical_tme`, `primary_cells`, `cell_lines` |  | Cellular context. |
| `kind` | one of `chemical`, `cytokines`, `clinical`, `genetic` |  | Perturbation modality. |
| `perturbation` | string |  | Drug, cytokine, therapy or CRISPR target name. |
| `smiles` | string |  | Optional SMILES or target descriptor. |
| `decoder` | string |  | Optional Stage 2 ExpressionDecoder dataset name (or 'none'). |
| `run` | boolean |  | Start live generation immediately (default true). |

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

*long-running (a job with progress)* For: text-to-speech.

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

** For: text-to-speech.

#### `view.speak.save` — Save as WAV

Write the last synthesis to a 16-bit WAV file. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*writes a file* For: text-to-speech.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | Where to write it (.wav). |

#### `view.speak.read` — Read the speech

The last synthesis: ids, each character's time span and the audio length. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*read-only* For: text-to-speech.

#### `view.speak.compose` — Compose music

MusicGen: generate music from a text prompt (T5 text encoder, a decoder over EnCodec codebooks with the delay pattern, classifier-free guidance, top-k sampling). The token grid fills while it runs; then play or save it. (View "Speak": Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram.)

*long-running (a job with progress)* For: text-to-speech.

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

*writes a file* For: time-series.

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

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `id` | integer | yes | User id. |
| `k` | integer |  | How many items (1–50). |

#### `view.recommend.history` — Recommend after a history

Recommend after a typed item history: item ids or (parts of) titles, comma-separated, oldest first. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `items` | string | yes | e.g. "Star Wars, Fargo, 50". |
| `k` | integer |  | How many items (1–50). |

#### `view.recommend.explain` — Explain a score

Take one item's score apart (latent dimensions, fields, field pairs, cross layers, attention over the history). (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `item` | integer |  | Item id (default: the best item). |

#### `view.recommend.select` — Select an item

Select an item: its nearest items and its place on the map. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `item` | integer | yes | Item id. |

#### `view.recommend.tab` — Show a side panel

Side panel: top (nearest items and history), explain, or map. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `tab` | string | yes | top \| explain \| map |

#### `view.recommend.colour` — Colour the item map

Colour the item map by k-means cluster or first genre. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

** For: recommender.

| argument | type | required | description |
|---|---|---|---|
| `by` | string | yes | cluster \| genre |

#### `view.recommend.read` — Read the recommendations

The last answer: top items with scores, the explanation, the nearest items. (View "Recommend": Run a recommender: top items for a user or a history, why they score, and the item map.)

*read-only* For: recommender.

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

#### `view.see.look` — Ask a patch or the class token

Image transformers (ViT, DeiT, DINOv2…): choose whose attention is shown — a patch (row, col) or the class token — and one head or all of them, then look at the picture again. (View "See": Show the model a picture and watch each layer: which patches it attends to, and how its features grow.)

** For: vision.

| argument | type | required | description |
|---|---|---|---|
| `row` | integer |  | Patch row. |
| `col` | integer |  | Patch column. |
| `class` | boolean |  | Ask the class token instead of a patch. |
| `head` | integer |  | One head (−1 = all heads averaged). |
| `file` | path |  | The picture. |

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

*writes a file* For: image-generation, generative.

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
| `drawing` | string |  | Networks that read a picture: one drawn by hand, a square of digits from 0 (empty) to 9 (full), row by row. |
| `digit` | integer (0–9) |  | Networks that read a picture: a handwritten digit, 0 to 9. |

#### `view.live_network.intervene` — Intervene and re-run

General networks: make one output of a layer (a channel, a hidden number) weaker, stronger or silent, or a whole layer, and run the same input again so the answers before and after can be compared. clear=true removes every change. The file is never changed. (View "Live network": Run any network on your input and watch every layer fire, drawn in the style of its family.)

*long-running (a job with progress)* For: network.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer (0–1000000) |  | The layer's node number, as the scene gives it. |
| `unit` | integer (0–1000000) |  | One output of it (default: all of them). |
| `scale` | number |  | What it is multiplied by: 0 silent (default), 0.5 half, 2 twice. |
| `add` | number |  | What is added to it (default 0). |
| `clear` | boolean |  | Remove every change. |

#### `view.live_network.equations` — Show the running equations

The Equations style: what is being worked out now as formulas with the real numbers on screen, one card per operation. Choose the card (step: its number, id, next or back), the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. on=false returns to the picture. Returns every card with its formula and values. (View "Live network": Run any network on your input and watch every layer fire, drawn in the style of its family.)

** For: network.

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the equations (default) or the picture. |
| `step` | string |  | Card number from 1, card id, next or back. |
| `zoom` | one of `pipeline`, `step`, `number` |  | The camera. |
| `trace` | integer |  | Index of the result to trace back. |
| `playing` | boolean |  | Play or pause. |
| `speed` | number |  | 0.5, 1, 2 or 4. |
| `part` | integer |  | Long networks: which part of the layers, from 0. |
| `unit` | integer |  | Which row, tree, unit or pair is worked out, where the view offers it. |
| `column` | integer |  | Datasets: which column. |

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

Score a text: perplexity with its 95% range, bits per token and per character, the surprise of every token, word and sentence with what the model expected instead, and the same measure for ordinary writing, for the words shuffled and for plain letter counts. Works for language models, translators (given `source`) and masked-word encoders. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text to score (default: the text in the view). |
| `window` | integer (2–1000000) |  | Tokens the model may look back at (default 1024). |
| `limit` | integer (2–262144) |  | Read at most this many tokens (default 8192). |
| `source` | string |  | Translation models: the source text the target is read after. |
| `language` | string |  | Translation models that mark languages: the target's code. |

#### `view.perplexity.file` — Score a file

Score a text file from this computer, or its beginning when it is longer than `limit`. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A text file. Without it a file dialog opens. |
| `window` | integer (2–1000000) |  | Tokens the model may look back at (default 1024). |
| `limit` | integer (2–262144) |  | Read at most this many tokens (default 8192). |
| `source` | string |  | Translation models: the source text the target is read after. |
| `language` | string |  | Translation models that mark languages: the target's code. |

#### `view.perplexity.compare` — Compare two texts

Which of two texts the model finds likelier, and by how many bits. For two versions of one sentence the totals are compared, otherwise bits per character with the range chance allows. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `a` | string |  | The first text. |
| `b` | string |  | The second text. |
| `window` | integer (2–1000000) |  | Tokens the model may look back at (default 1024). |
| `limit` | integer (2–262144) |  | Read at most this many tokens (default 8192). |
| `source` | string |  | Translation models: the source text the target is read after. |
| `language` | string |  | Translation models that mark languages: the target's code. |

#### `view.perplexity.context` — Measure how much looking back helps

Score the text again and again while the model may see only the last 2, 4, 8… tokens. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text (default: the one in the view). |
| `window` | integer (2–1000000) |  | Tokens the model may look back at (default 1024). |
| `limit` | integer (2–262144) |  | Read at most this many tokens (default 8192). |
| `source` | string |  | Translation models: the source text the target is read after. |
| `language` | string |  | Translation models that mark languages: the target's code. |

#### `view.perplexity.languages` — Compare languages

Score one passage in twelve languages (the first article of the Universal Declaration of Human Rights). The fewer bits for the same meaning, the better the model knows the language. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

#### `view.perplexity.keep` — Keep this reading beside the next

Keep the present reading. The next one, of another text or by another model opened after this, is shown against it, word by word when the text is the same. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | false lets the kept reading go (default true). |

#### `view.perplexity.choose` — Look at one place in the text

Choose a token, word or sentence and show what the model expected there. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000000) |  | Its number, from 0. |
| `unit` | one of `token`, `word`, `sentence` |  | What the text is coloured by. |

#### `view.perplexity.show` — Show one text, two, looking back or languages

Choose what the page shows. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `text`, `pair`, `context`, `languages` | yes | text, pair, context or languages. |

#### `view.perplexity.text` — Set the text

Put a text in the Perplexity view without scoring it. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `text` | string | yes | The text. |

#### `view.perplexity.read` — Read the score

The last score and each token's surprise, as data. (View "Perplexity": How surprised the model is by a text, token by token, and what it expected instead.)

*read-only* For: text-generation, text-to-text, text-encoder, not-runnable.

#### `view.calibration.analyse` — Analyse predictions

Read a predictions file (CSV/TSV: a label column and one probability column for binary or one per class; JSON lines {label, probs|logits|prob}; optional group column) and compute reliability, ECE/MCE (torchmetrics' equal-width bins), Brier and NLL (as sklearn), a fitted temperature, bootstrap 95% intervals, per-group scores and the most confident mistakes. (View "Calibration": Whether a classifier's confidence can be trusted, from a file of its predictions: reliability diagram, ECE, Brier, temperature scaling, slices and confident mistakes.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The predictions file. |
| `bins` | integer |  | Confidence bins (default 15, as torchmetrics). |

#### `view.calibration.tab` — Choose a tab

Show the reliability diagram, the per-slice table or the confident mistakes. (View "Calibration": Whether a classifier's confidence can be trusted, from a file of its predictions: reliability diagram, ECE, Brier, temperature scaling, slices and confident mistakes.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `reliability`, `slices`, `mistakes` | yes | Which tab. |

#### `view.calibration.scaled` — Show after temperature scaling

Draw the reliability diagram before or after temperature scaling. (View "Calibration": Whether a classifier's confidence can be trusted, from a file of its predictions: reliability diagram, ECE, Brier, temperature scaling, slices and confident mistakes.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | After (true) or before (false). |

#### `view.calibration.read` — Read the calibration

The last analysis, as data. (View "Calibration": Whether a classifier's confidence can be trusted, from a file of its predictions: reliability diagram, ECE, Brier, temperature scaling, slices and confident mistakes.)

*read-only*

#### `view.eval.run` — Run the eval

Run the open model and every loaded model session (unless excluded) over an eval set: JSON lines/JSON/CSV rows with prompt + choices + answer (multiple choice by log-likelihood), prompt + label (classification over the label set), prompt + answer(s) (greedy generation, exact and contains match) or text (perplexity). Extra scalar fields become metadata for slicing. Each model's run goes to the results history; classification/choice also writes a predictions file for Calibration. (View "Eval": Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `file` | path | yes | The eval set. |
| `task` | one of `auto`, `classify`, `choice`, `match`, `perplexity` |  | Task (default auto: guessed from the fields). |
| `limit` | integer |  | First N rows (default 200, 0 = all). |
| `max_tokens` | integer |  | Tokens to generate for exact match (default 32). |
| `exclude` | string |  | Comma-separated model names to leave out. |

#### `view.eval.stop` — Stop the eval

Stop the running eval (finished models keep their records). (View "Eval": Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live.)

** For: text-generation, not-runnable.

#### `view.eval.calibration` — Open in Calibration

Open the last run's predictions (first model) in Calibration. (View "Eval": Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live.)

** For: text-generation, not-runnable.

#### `view.eval.failures` — Explore failures

Open the last run in the failure explorer. (View "Eval": Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live.)

** For: text-generation, not-runnable.

#### `view.eval.read` — Read the eval

Scores so far and the finished run, as data. (View "Eval": Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live.)

*read-only* For: text-generation, not-runnable.

#### `view.failures.open` — Open an eval run

Open an eval run's examples (a results-history id from Eval, or a rows .jsonl file; empty = the latest run). (View "Failures": Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time.)

| argument | type | required | description |
|---|---|---|---|
| `run` | string |  | Record id or rows file. |
| `row` | integer |  | Example to select (0-based). |

#### `view.failures.tab` — Choose a tab

Show the failure clusters, the slices or the example table. (View "Failures": Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `clusters`, `slices`, `examples` | yes | Which tab. |

#### `view.failures.select` — Select an example

Select an example: its probabilities, metadata and nearest examples. (View "Failures": Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time.)

| argument | type | required | description |
|---|---|---|---|
| `row` | integer | yes | Example (0-based). |

#### `view.failures.cluster` — Show a cluster

Show only one failure cluster's examples (-1: all). (View "Failures": Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time.)

| argument | type | required | description |
|---|---|---|---|
| `cluster` | integer | yes | Cluster number (0-based, largest first). |

#### `view.failures.read` — Read the failures

The analysis, as data. (View "Failures": Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time.)

*read-only*

#### `view.profiler.run` — Profile the model

Time one forward pass layer by layer: prompt processing of N tokens and M single-token steps (mean), per layer split into token mixer / feed-forward / rest, with weight bytes, KV cache and bandwidth per layer; then the speed bench on the same sizes for comparison. The run goes to the results history (kind profile). (View "Profiler": Time and memory of every layer of the engine, as a flame chart, checked against the speed bench.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | integer |  | Prompt tokens (default 128). |
| `generate` | integer |  | Generated tokens to average (default 16). |
| `bench` | boolean |  | Also run the speed bench (default true). |
| `model` | string |  | Model name (default the open model; any loaded session). |

#### `view.profiler.phase` — Choose a pass

Show the flame chart of one new token or of the prompt. (View "Profiler": Time and memory of every layer of the engine, as a flame chart, checked against the speed bench.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `phase` | one of `decode`, `prefill` | yes | Which pass. |

#### `view.profiler.read` — Read the profile

The last profile, as data. (View "Profiler": Time and memory of every layer of the engine, as a flame chart, checked against the speed bench.)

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

#### `view.watch_mode.start` — Start watching

Watch a file or folder (looked at regularly; folders walked, hidden entries skipped) and run a view's action through the catalog once now and again whenever it changes and has been quiet for a moment. Changes made while the action runs do not set it off again. (View "Watch mode": Watch a file or folder and re-run any screen's action when it changes.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | File or folder to watch. |
| `view` | string | yes | View name, e.g. Model card. |
| `action` | string | yes | That view's action, e.g. make. |
| `args` | JSON |  | Arguments for the action (JSON object). |
| `only` | string |  | Only files with one of these in their name, with commas: .safetensors, config.json. Empty for all. |
| `every` | number |  | Seconds between checks (default 2, at least 0.5). |
| `quiet` | number (0–600) |  | Seconds without a change before it runs, so a file still being written is left alone (default 2). |
| `follow` | string |  | A number of the result to follow from run to run, by its path in the action's data, e.g. suites.0.passed. |

#### `view.watch_mode.stop` — Stop watching

Stop the watcher; a running action finishes, no further changes set it off. (View "Watch mode": Watch a file or folder and re-run any screen's action when it changes.)

#### `view.watch_mode.follow` — Follow a number of the result

Chart one number of the action's result over the runs, and raise a notice when it goes past a limit. (View "Watch mode": Watch a file or folder and re-run any screen's action when it changes.)

| argument | type | required | description |
|---|---|---|---|
| `number` | string | yes | Its path in the action's data, e.g. kl or suites.0.passed; empty for none. |
| `side` | one of `none`, `above`, `below` |  | Tell when it is above or below the limit. |
| `limit` | number |  | The limit. |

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

#### `view.headset.labels` — Labels in 3-D

Text on the parts of 3-D scenes, on the desktop and in every headset or browser page: all (every label that fits), hover (only the part pointed at, chosen, pinned or in focus) or off. Without `mode`, says which is in effect. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `mode` | one of `all`, `hover`, `off`, `next` |  | The mode (next = cycle). |

#### `view.headset.rooms` — Manage saved AR rooms

Saved AR room layouts (where each model sits in a real room, scale, turn, locks, shelf, anchor handle): list them, or delete, rename, undo the last save, export to a file or import from one. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `op` | string |  | list (default), delete, rename, undo, export or import. |
| `name` | string |  | The room. |
| `to` | string |  | New name (rename). |
| `file` | path |  | File to export to or import from. |
| `overwrite` | boolean |  | Export over a file that exists. |

#### `view.headset.new_code` — Make a new pairing code

Make a new pairing code and QR link (the old one stops working). A code also expires after ten minutes and after five wrong tries (the QR link lasts the ten minutes). (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

#### `view.headset.revoke` — Remove a paired headset

Remove a paired headset: its token is revoked and it is disconnected within seconds. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `device` | string | yes | The device id (from the view's data: running.paired_devices[].id). |

#### `view.headset.status` — Headset status

Headset mode in words and data: links (URLs per network interface, USB devices and forwarding, mDNS, RDMA), connected viewers with link, latency and frame rate, and paired devices. The pairing code itself is in the data (running.pair_code) only for callers that hold the modify and run scopes. (View "Headset": Walk inside the model in a VR or AR headset (Meta Quest, Vision Pro, Android XR, Pico, PC VR) or a second browser, in step with this window.)

*read-only, works with no model open*

#### `view.models.add` — Add a model

Add a model session beside the open model: its memory need is estimated first (weights + 2,048-token KV cache); it loads at once when it fits, waits in a queue when the models already loaded leave too little, or is refused with the reason when it can never fit. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Model file or folder. |
| `current` | boolean |  | Add the model open in the app instead of a path. |

#### `view.models.run` — Run models

Run a prompt on one model session (id) or on every one (no id: the same prompt for side-by-side comparison). Runs once loaded if still loading or queued. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | integer |  | Session id (from the data); none = all. |
| `path` | path |  | Or the session of this model file (the newest one). |
| `prompt` | string |  | The prompt (plain completion). |
| `max_tokens` | integer (1–2048) |  | Tokens to write (default 48). |
| `temperature` | number |  | Sampling temperature (default 0 = greedy). |

#### `view.models.pause` — Pause or resume a model

Pause (or resume with on=false) a running model session between tokens; its cache stays. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | integer |  | Session id; none = all. |
| `on` | boolean |  | Pause (true, default) or resume (false). |

#### `view.models.stop` — Stop a model's run

Stop the run of a model session (it stays loaded). (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | integer |  | Session id; none = all. |

#### `view.models.unload` — Unload a model

Unload a model session and free its memory; queued models that now fit start loading. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | integer |  | Session id; none = all. |

#### `view.models.place` — Place a model in the room

Where a model session's live tower stands in the headset scene, relative to the open model (metres), and its scale. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*works with no model open*

| argument | type | required | description |
|---|---|---|---|
| `id` | integer |  | Session id. |
| `path` | path |  | Or the session of this model file (the newest one). |
| `at` | list of strings |  | [x, y, z] in metres. |
| `scale` | number |  | Scale (0.1–10). |

#### `view.models.status` — Models status

Every model session: status, reason, memory (estimate, measured at load, KV cache in use), tokens per second, tokens written, prompt and text. (View "Models": Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model.)

*read-only, works with no model open*

#### `view.hardware.context` — Set the context length

Set the context length the memory estimate uses (KV cache grows with it). (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

| argument | type | required | description |
|---|---|---|---|
| `tokens` | integer (512–131072) | yes | Context length in tokens (512 to 131072, rounded to 512). |

#### `view.hardware.read` — Read the estimate

This computer and what the open model needs from it (memory before and while running, the speed limit from bandwidth), as data. (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

*read-only*

#### `view.hardware.refresh` — Re-scan hardware

Re-probe CPUs, GPUs, VRAM, and compute drivers on this computer. (View "Hardware": What the model needs from this computer: memory before and while it runs, CPU, and whether it fits.)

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
| `follow` | string |  | Follow this word through the layers instead of each position's own answer (language models). |

#### `view.logit_lens.show` — Choose what the lens shows

What the cells show: each layer's guess; the chance it gives the final answer (or the followed word); how far its whole distribution is from the final one, in bits; or its own doubt, in bits. (View "Logit lens": What the model would answer if it stopped at each layer: watch the answer form.)

** For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `guess`, `answer`, `distance`, `doubt` | yes | guess, answer, distance or doubt. |

#### `view.3_d_world.build` — Build the world

Run the open model once and build the 3-D world from what happened. Language models: `prompt`, then text, tokenization, embedding rows, layer tower, logit space, sampler landscape, output. Every other kind: what it reads, a wall for every layer with the numbers it really handed on, and its answer. (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The prompt or text. For pictures, sound and tables: the path of a file (blank: the model's own example). |
| `other` | string |  | A second input, for kinds that take one (descriptions to choose between, a text to compare with). |
| `which` | integer |  | Which of the model's own examples (0-based): digit, row, user, node, moment. |

#### `view.3_d_world.sample` — Set the sampling rules

Reshape the sampler landscape: softmax(logits / temperature), then top-k, then top-p. (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

| argument | type | required | description |
|---|---|---|---|
| `temperature` | number |  | 0.05–3. |
| `top_k` | integer |  | 0 = off, else 1–400. |
| `top_p` | number |  | 0.05–1. |

#### `view.3_d_world.run_room` — Run it now

An empty room (Training wing, Datasets cloud, Features and probes, Agent-lab network, Recordings): open the view that fills it and run it. (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

| argument | type | required | description |
|---|---|---|---|
| `room` | string | yes | Room name. |

#### `view.3_d_world.go` — Go to a region or room

Walk to a region of the world (Text, Tokenization, Embedding, Layers, Logit space, Sampler landscape, Output), walk into a room inside the world (Weight rooms, Training wing, Datasets cloud, File building, Features and probes, Agent-lab network, Multi-model hall, Recordings); of a model that is not a language model: What it reads, Layers, Its answer; or open another view through its portal (a view name such as Model MRI). (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

| argument | type | required | description |
|---|---|---|---|
| `to` | string | yes | Region or view name. |

#### `view.3_d_world.rooms` — Set up the rooms

Rebuild the rooms inside the world: `focus_block` picks the block the weight rooms show up close (singular values, neurons, raw weights); `checkpoints` is a training run folder for the training wing's checkpoint drift. (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

| argument | type | required | description |
|---|---|---|---|
| `focus_block` | integer |  | Block index (0-based). |
| `checkpoints` | path |  | Run folder with checkpoint-N folders. |

#### `view.3_d_world.scene` — Edit the 3-D scene

The world: find a part, focus / step in / step out / back, pin board, saved viewpoints, select, isolate, colour, walk inside, orbit, spin, stats. (View "3-D world": Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.thought_timeline.run` — Write and trace

Write `tokens` tokens greedily after `prompt`; for each, every layer's logit-lens guess (top token, its probability, probability of the final token, entropy), the layer where the answer settled and whether the token before alone gives it away. The same after a second prompt, with a shuffle test of the difference. Live, recorded. (View "Thought timeline": Watch each layer's guess for every next word form while the model writes, in 3-D.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The prompt. |
| `tokens` | integer (1–64) |  | How many tokens to write (1 to 64, default 16). |
| `second` | string |  | A prompt to compare with. Empty for none. |

#### `view.thought_timeline.rule` — Choose when a layer has the token

What counts as having the token: it is the layer's first guess, among its five first, or given at least half of the probability. (View "Thought timeline": Watch each layer's guess for every next word form while the model writes, in 3-D.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `rule` | one of `first`, `five`, `sure` | yes | The rule. |

#### `view.thought_timeline.show` — Show the terrain, a token or the layers

Show the 3-D terrain, one token through the layers, or what stopping early would cost. (View "Thought timeline": Watch each layer's guess for every next word form while the model writes, in 3-D.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `terrain`, `token`, `stopping` | yes | What to show. |
| `token` | integer (1–64) |  | Which token, from 1. |

#### `view.thought_timeline.stop` — Stop writing

Stop after the current token. (View "Thought timeline": Watch each layer's guess for every next word form while the model writes, in 3-D.)

** For: text-generation, not-runnable.

#### `view.thought_timeline.scene` — Edit the 3-D scene

The 3-D terrain (tokens × layers, height = probability of the final token): select, isolate, colour, walk inside, orbit, spin, stats. (View "Thought timeline": Watch each layer's guess for every next word form while the model writes, in 3-D.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.neuron_biographies.write` — Write the biography

Read the corpus through the model and write one MLP neuron's biography: exact activation at every token, top 12 contexts, distribution, the words its output pushes up and down, and the next-word change when it is raised by twice its peak on the probe prompt. Live, recorded. (View "Neuron biographies": One MLP neuron's story: where it fires, what it writes, what driving it changes, in 3-D.)

*long-running (a job with progress), writes a file* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer |  | Layer (0-based; default the middle one). |
| `neuron` | integer |  | Neuron index in the layer's MLP; omit for the layer's most active one. |
| `corpus` | string |  | Texts, one per line (default: 16 varied built-in texts). |
| `probe` | string |  | Prompt used to show what driving the neuron does. |

#### `view.neuron_biographies.scene` — Edit the 3-D scene

The biography constellation (layer disc, the neuron, contexts, words): select, isolate, colour, walk inside, orbit, spin, stats. (View "Neuron biographies": One MLP neuron's story: where it fires, what it writes, what driving it changes, in 3-D.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.concept_search.search` — Search the concept

Run the texts with the concept (`with`, one per line) and without it (`without`) through the model; per layer the concept direction (difference of mean residual streams), its Fisher separation and how many texts it sorts right; the best layer and the words the direction points to. Then writes the test prompt at the current strength. Live, recorded. (View "Concept search": Find where a concept lives in the model and turn it up or down with a slider, in 3-D.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `with` | string |  | Texts with the concept, one per line. |
| `without` | string |  | Texts without it, one per line. |
| `test` | string |  | Prompt the slider re-writes. |

#### `view.concept_search.slide` — Set the concept strength

Add strength × the concept direction after the chosen layer (default the best one) at every position and re-write the test prompt (24 greedy tokens). 0 = the model as it is. (View "Concept search": Find where a concept lives in the model and turn it up or down with a slider, in 3-D.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `strength` | number | yes | From −8 to 8. |
| `layer` | integer |  | Layer (0-based); omit for the best one. |

#### `view.concept_search.scene` — Edit the 3-D scene

The concept tower (one floor per layer, texts placed by their projection): select, isolate, colour, walk inside, orbit, spin, stats. (View "Concept search": Find where a concept lives in the model and turn it up or down with a slider, in 3-D.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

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

Split the score of the next token (its logit, or its logit less that of `rather_than`) into what every layer and head wrote. The parts add up to the score. (View "Attribution": Why this word: which layers, heads and words of the prompt it rests on.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |
| `token` | string |  | The token to explain (default: the model's top guess). |
| `rather_than` | string |  | Explain it against this other token. |
| `position` | integer (0–1000000) |  | Explain what follows this token of the prompt, from 0 (default the last). |

#### `view.attribution.words` — Which words it rests on

Attribute the choice to the words of the prompt with three methods: removing each word, gradient × input, and integrated gradients (whose sum must equal the whole difference). Against `rather_than`, or the runner-up. (View "Attribution": Why this word: which layers, heads and words of the prompt it rests on.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `removal`, `gradient`, `integrated` |  | The one to show. |

#### `view.attribution.take_out` — Take the strongest parts out

Silence the ten strongest heads and feed-forward layers one at a time, run again, and report how far the score falls beside each one's direct push. (View "Attribution": Why this word: which layers, heads and words of the prompt it rests on.)

*long-running (a job with progress)* For: text-generation, not-runnable.

#### `view.attribution.show` — Show layers, words or parts taken out

Choose what the page shows. (View "Attribution": Why this word: which layers, heads and words of the prompt it rests on.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `layers`, `words`, `taken_out` | yes | layers, words or taken_out. |

#### `view.what_it_relies_on.run` — Measure what it relies on

Cut the input into parts, blank them, run the model again and share the answer out over the parts (Shapley shares, exact up to 10 parts). Without an input the model's own example is used. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `input` | string |  | A file, a text or numbers, as the model reads them. |
| `other` | string |  | The second text, or descriptions to choose between, with commas. |
| `which` | integer (0–1000000000) |  | Which row, digit, moment, node, user or starting point, from 0. |

#### `view.what_it_relies_on.choose_file` — Choose the input file

Open the dialog to choose the input file. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

** For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `file` | path |  | The file, when it is known. |

#### `view.what_it_relies_on.explain` — Choose what is explained

Choose the output and which number of it is explained. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `output` | string |  | Its name or place, from 0. |
| `measure` | one of `score`, `chance`, `lead` |  | score, chance or lead (how far it is ahead of the next). |

#### `view.what_it_relies_on.cut` — Choose how the input is cut

Choose the number of parts, what stands in for a blanked part, and the way to cut. `data` lists what fits this model. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `parts` | integer (2–256) |  | About how many parts. |
| `stand_in` | one of `mean`, `zero`, `blur`, `line`, `noise`, `mask`, `pad`, `unknown`, `remove` |  | What replaces a blanked part. |
| `way` | string |  | One of `ways`. |

#### `view.what_it_relies_on.care` — Choose how careful to be

More orders of the parts give a smaller error and take longer. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `level` | one of `quick`, `normal`, `careful` | yes | quick, normal or careful. |

#### `view.what_it_relies_on.show` — Show a tab

Choose what the page shows; the measurement of that tab starts. `true` takes parts out in order of weight and compares with random orders; `steady` looks for the smallest change that turns the answer; `layers` leaves out one layer at a time. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `parts`, `true`, `steady`, `layers` |  | parts, true, steady or layers. |
| `weights` | one of `share`, `alone`, `only` |  | Which weights the bars show. |

#### `view.what_it_relies_on.steady` — Test how steady the answer is

Change the input more and more and count how often the answer changes. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `change` | one of `blank`, `noise` |  | Blank more parts, or add noise. |
| `most` | one of `25%`, `50%`, `100%`, `200%` |  | The strongest change, as a share of the parts or of the input's own spread. |

#### `view.what_it_relies_on.skip_layers` — Skip or silence layers

Leave a layer out by passing its input on, or by setting its output to zero. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `how` | one of `skip`, `silence` | yes | skip or silence. |

#### `view.what_it_relies_on.take_out` — Take parts out

Blank these parts together and run once. An empty list puts everything back. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

*long-running (a job with progress)* For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

| argument | type | required | description |
|---|---|---|---|
| `parts` | list of strings | yes | Names or places (from 0) of the parts. |

#### `view.what_it_relies_on.pin` — Pin this run

Keep this run to compare the next ones with; again to let it go. (View "What it relies on": Which parts of the input and which layers carry the answer, and how steady it is.)

** For: text-to-text, speech-to-text, text-to-speech, text-encoder, vision, network, image-generation, rl-policy, time-series, graph, generative, recommender.

#### `view.heads.part` — Probe the encoder or the decoder (encoder–decoder models)

Encoder-decoder models: probe the heads of the encoder or of the decoder. (View "Heads": Find previous-token, induction, duplicate-token and attention-sink heads.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `part` | one of `encoder`, `decoder` | yes | Which stack. |

#### `view.heads.test` — Switch the strongest heads off

Language models: switch off the four strongest heads of each kind, and four at random, and measure how much worse the repeated tokens are predicted. Shows whether the heads found really do the copying. (View "Heads": Find previous-token, induction, duplicate-token and attention-sink heads.)

*long-running (a job with progress)* For: text-generation, text-to-text, text-encoder, not-runnable.

#### `view.routing.run` — Route the prompt again

Mixture-of-experts models: route a prompt and report, per layer, each expert's share of the work, how even it is, which experts idle and the words each is used for. (View "Routing": For mixture-of-experts models: which experts each token is sent to, and what each is worth.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The text. |

#### `view.routing.worth` — Measure what each expert is worth

Read the text again without each expert of one layer in turn: how much the loss rises (nats per token). (View "Routing": For mixture-of-experts models: which experts each token is sent to, and what each is worth.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `layer` | integer (0–10000) |  | A layer with experts, from 0 (default the one shown). |

#### `view.routing.neurons` — Open Neuron biographies

Open the view for a model without experts: what its feed-forward neurons react to. (View "Routing": For mixture-of-experts models: which experts each token is sent to, and what each is worth.)

** For: text-generation, not-runnable.

#### `view.routing.show` — Show the load, the tokens or the worth

Choose what the page shows, the layer and the expert. (View "Routing": For mixture-of-experts models: which experts each token is sent to, and what each is worth.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `load`, `tokens`, `worth` |  | load, tokens or worth. |
| `layer` | integer (0–10000) |  | A layer with experts. |
| `expert` | integer (0–100000) |  | Expert, from 0. |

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

Write the prompt plain, steered, and with a random push of the same size as a control. Each text is measured: which way it leans (+1 like `towards`, −1 like `away`, read by the plain model) and its perplexity under the plain model. (View "Steering": Nudge the model with a direction taken from two contrasting prompts, and compare its writing.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `towards` | string |  | Text to steer towards. |
| `away` | string |  | Text to steer away from. |
| `prompt` | string |  | The prompt to continue. |
| `layer` | integer (0–10000) |  | Layer the direction is added at, from 0 (default the middle). |
| `strength` | number (-12–12) |  | How much of the direction is added, −12 to 12 (default 2). |
| `tokens` | integer (8–128) |  | Tokens to write (8 to 128). |

#### `view.steering.strengths` — Try every strength

The same at nine strengths from −8 to 8: where the direction starts to work and where the text breaks. (View "Steering": Nudge the model with a direction taken from two contrasting prompts, and compare its writing.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `towards` | string |  | Text to steer towards. |
| `away` | string |  | Text to steer away from. |
| `prompt` | string |  | The prompt to continue. |
| `layer` | integer (0–10000) |  | Layer the direction is added at, from 0 (default the middle). |
| `strength` | number (-12–12) |  | How much of the direction is added, −12 to 12 (default 2). |
| `tokens` | integer (8–128) |  | Tokens to write (8 to 128). |

#### `view.steering.layers` — Try every layer

The same at up to 16 layers with one strength: where in the model the direction works best. (View "Steering": Nudge the model with a direction taken from two contrasting prompts, and compare its writing.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `towards` | string |  | Text to steer towards. |
| `away` | string |  | Text to steer away from. |
| `prompt` | string |  | The prompt to continue. |
| `layer` | integer (0–10000) |  | Layer the direction is added at, from 0 (default the middle). |
| `strength` | number (-12–12) |  | How much of the direction is added, −12 to 12 (default 2). |
| `tokens` | integer (8–128) |  | Tokens to write (8 to 128). |

#### `view.steering.show` — Show texts, strengths or layers

Choose what the page shows. (View "Steering": Nudge the model with a direction taken from two contrasting prompts, and compare its writing.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `compare`, `strengths`, `layers` | yes | compare, strengths or layers. |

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

#### `view.how_it_learns.learn` — Teach it a sentence

Take a few real steps of gradient descent on one sentence with the open language model and measure what changed: the loss after each step, every token's chance, a related sentence, an unrelated text, a random step of the same length as a control, and how far every layer and matrix moved. The model is not changed: the steps are kept beside its weights and dropped. (View "How it learns": Teach the open model one sentence and see what changes; how it was trained, in plain words and as code.)

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `sentence` | string |  | The sentence to teach (at most 128 tokens are used). |
| `related` | string |  | A sentence that says the same thing in other words: did it learn the fact or only the words? |
| `steps` | integer (1–50) |  | How many steps (default 3). |
| `size` | one of `very_small`, `small`, `large`, `very_large` |  | The longest a step may be: 0.1%, 0.3%, 1% or 3% of the length of the weights, and by the slope no more than 5%, 15%, 40% or 100% of the loss. A step that does not lower the loss is halved and tried again. |
| `part` | one of `all`, `attention`, `feed_forward`, `layer` |  | What may change. |
| `layer` | integer (0–1000) |  | The layer, when part is layer. |

#### `view.how_it_learns.tab` — A real step, words or code

Show a real training step on the open model, how a model like this one learns in plain words, or the code to train or fine-tune it. (View "How it learns": Teach the open model one sentence and see what changes; how it was trained, in plain words and as code.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `step`, `words`, `code` | yes | Which. |

#### `view.how_it_learns.read` — Read the explanation

The explanation and the training code (what has been worked out), as data. (View "How it learns": Teach the open model one sentence and see what changes; how it was trained, in plain words and as code.)

*read-only*

#### `view.arena.battle` — Start a battle

Two of the available models (the open one and loaded sessions; the pair with the fewest votes between them) answer the prompt at once; their names stay hidden until a vote. (View "Arena": Two models answer the same prompt side by side; vote blind and watch Elo and Bradley–Terry ratings form.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | The prompt (default: the one in the view, or a built-in one). |
| `max_tokens` | integer |  | Most tokens per answer (default 192). |
| `temperature` | number |  | Sampling temperature (default 0.7; 0 = greedy). |

#### `view.arena.vote` — Vote

Vote on the current battle: a, b, tie, or bad (both bad). Reveals the names and updates the ratings. (View "Arena": Two models answer the same prompt side by side; vote blind and watch Elo and Bradley–Terry ratings form.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `winner` | one of `a`, `b`, `tie`, `bad` | yes | The verdict. |

#### `view.arena.tab` — Choose a tab

Show the battle or the leaderboard. (View "Arena": Two models answer the same prompt side by side; vote blind and watch Elo and Bradley–Terry ratings form.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `battle`, `leaderboard` | yes | Which tab. |

#### `view.arena.read` — Read the arena

The current battle and the ratings, as data. (View "Arena": Two models answer the same prompt side by side; vote blind and watch Elo and Bradley–Terry ratings form.)

*read-only* For: text-generation, not-runnable.

#### `view.what_if_lab.compare` — Compare the two prompts

Run a prompt, an edited copy and other words in the edited place; compare the next-token chances (Jensen-Shannon, KL, total variation, top word), how far each layer's state moved, and the greedy text after each, scored word by word under both prompts. Eight ordinary words in the same place are the control. On a text encoder the sentence vector and the masked word are compared. (View "What-if lab": Change one word of a prompt and see how the model's next word and continuation move.)

*long-running (a job with progress)* For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `a` | string |  | The original prompt. |
| `b` | string |  | The edited prompt. |
| `others` | list of strings |  | Other words to put where b differs from a (at most 15). |
| `length` | integer (4–128) |  | Tokens to write from each prompt. |
| `watch` | string |  | A word whose chance to follow is reported for every prompt. |

#### `view.what_if_lab.choose` — Choose one of the words tried

Show one of the edits, by its word, in every tab. (View "What-if lab": Change one word of a prompt and see how the model's next word and continuation move.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `word` | string | yes | The word put in, as in data.words. |

#### `view.what_if_lab.show` — Show words, layers, writing or every edit

Choose what the page shows and how it is sorted or measured. (View "What-if lab": Change one word of a prompt and see how the model's next word and continuation move.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `next_word`, `layers`, `writing`, `words` |  | The tab. |
| `order` | one of `change`, `a`, `b` |  | Next words by the size of the change, or by their chance after A or after the edit. |
| `measure` | one of `direction`, `distance`, `next_word` |  | Layers: direction (1 - cosine), distance (over the length of A's state) or next_word (KL of the chances read at that layer). |

#### `view.what_if_lab.watch` — Watch one word

Report this word's chance after every prompt, and count the sampled texts that hold it. (View "What-if lab": Change one word of a prompt and see how the model's next word and continuation move.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `word` | string | yes | The word; empty to stop. |

#### `view.what_if_lab.sample` — Write several texts from both prompts

Sample texts from A and from the chosen edit with the same random seeds, to see the usual difference rather than the single likeliest text. (View "What-if lab": Change one word of a prompt and see how the model's next word and continuation move.)

*long-running (a job with progress)* For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `count` | integer (2–50) |  | Texts from each prompt. |
| `temperature` | number (0.1–2) |  | Sampling temperature. |

#### `view.fingerprint.make` — Make the fingerprint

Sample 256 values from every tensor of the open model (fixed positions, format-independent) and return its fingerprint id. Reads weights only; fast even for large models. (View "Fingerprint": A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?.)

*long-running (a job with progress)*

#### `view.fingerprint.compare` — Compare with a model file

Fingerprint another model file or folder and compare it with the open model: verdict identical / same_weights (re-saved, converted, quantised) / derived (fine-tuned or merged from the same base) / same_architecture (independent weights) / unrelated, with the median per-tensor correlation, the share of tensors paired, what unrelated tensors reach, and which layer matches which. (View "Fingerprint": A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Path of the other model (file or folder). |

#### `view.fingerprint.scan` — Find relatives on this computer

Compare the open model with every model of similar size found on this computer (Hugging Face cache, Ollama, LM Studio, ~/models, ~/Downloads); results are sorted by similarity. (View "Fingerprint": A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?.)

*long-running (a job with progress)*

#### `view.fingerprint.choose` — Look at one comparison

Show one of the models compared. (View "Fingerprint": A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Its name or path. |

#### `view.fingerprint.show` — Show layers, parts or tensors

Choose the tab of the comparison. (View "Fingerprint": A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `layers`, `parts`, `tensors` | yes | The tab. |

#### `view.cost_carbon.estimate` — Estimate cost and carbon

Energy (J/token, kWh per million tokens), money and grams of CO2e per million tokens for the open model, from its measured speed (measured here, or finished generations in the results store) or a memory-bandwidth estimate; a day of use with its hosted price and break-even; the same on ten machine classes; plus training compute (6·N·D FLOPs), hours, energy and CO2e. Optionally sets the inputs first. (View "Cost & carbon": Energy, money and CO₂ per million tokens and for training, from this model's size and speed.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `watts` | number (1–5000) |  | Device power under load, W. |
| `price_kwh` | number (0–10) |  | Electricity price per kWh. |
| `grams_kwh` | number (0–2000) |  | Grid carbon intensity, g CO2e per kWh. |
| `requests` | number (0–1000000000000) |  | Requests a day. |
| `read` | number (0–100000000) |  | Prompt tokens per request. |
| `written` | number (0–100000000) |  | Tokens written per request. |
| `hosted_read` | number (0–1000000) |  | Hosted price per million prompt tokens. |
| `hosted_written` | number (0–1000000) |  | Hosted price per million tokens written. |
| `machine_price` | number (0–1000000000) |  | What the machine costs to buy, for the break-even. |
| `precision` | one of `F16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `Q2_K`, `F32` |  | Precision on the other machines. |
| `batch` | integer (1–1024) |  | Answers written together on the other machines. |
| `train_tflops` | number (0.01–100000) |  | Sustained training throughput, TFLOP/s. |
| `train_tokens` | number (1–100000000000000) |  | Training tokens. |

#### `view.cost_carbon.measure` — Measure the speed here

Time the open language model on this computer: tokens per second reading a 256-token prompt and writing 32 tokens, best of three. (View "Cost & carbon": Energy, money and CO₂ per million tokens and for training, from this model's size and speed.)

*long-running (a job with progress)*

#### `view.cost_carbon.show` — Show daily use, machines, precisions or training

Show one page of Cost and carbon: daily use, machines, precisions or training. (View "Cost & carbon": Energy, money and CO₂ per million tokens and for training, from this model's size and speed.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `day`, `machines`, `precisions`, `training` | yes | The tab. |

#### `view.sound_of_the_model.make` — Make the model's sound

Turn the open model's weights into sound: one note per tensor in file order; pitch from the tensor's spread (ranked, A-minor pentatonic over three octaves from 220 Hz), brightness from heavy tails (kurtosis), loudness from size. Deterministic; reads 256 values per tensor. (View "Sound of the model": Hear the weights: every tensor a note — spread sets the pitch, heavy tails the brightness, size the loudness.)

*long-running (a job with progress)*

#### `view.sound_of_the_model.play` — Play or stop the sound

Play the model's sound through the speakers, or stop it if playing. (View "Sound of the model": Hear the weights: every tensor a note — spread sets the pitch, heavy tails the brightness, size the loudness.)

#### `view.sound_of_the_model.save` — Save the sound as WAV

Write the sound as a 16-bit mono WAV file at 22,050 Hz. (View "Sound of the model": Hear the weights: every tensor a note — spread sets the pitch, heavy tails the brightness, size the loudness.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Where to write the .wav file. |

#### `view.probes.train` — Train probes

Read the hidden state at every layer for each example, then fit an L2 logistic-regression probe per layer (standardised features) and score it by 5-fold held-out accuracy with a 95% Wilson interval, a shuffled-label control and a probe that sees only the words. Default: 16 positive vs 16 negative sentences (sentiment). Then a permutation test of the best layer (99 label shuffles, each scored by the best of all the layers, p = (1 + shuffles at least as accurate) / 100) and an exact binomial test against guessing. The best layer goes to the results history (kind probe), with both p-values. (View "Probes": Train a linear probe at every layer: where can a property be read from the hidden states?.)

*long-running (a job with progress)* For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `property` | string |  | Name of the property (shown and stored). |
| `yes` | string |  | Examples with the property, one per line. |
| `no` | string |  | Examples without it, one per line. |
| `read_at` | one of `last`, `mean` |  | The last token's state, or the mean over the text. |
| `hold` | number (0.0001–10000) |  | How strongly the probe is held back from fitting its examples (the L2 weight, default 1). |

#### `view.probes.use` — Test whether the model uses it

Language models, after training: push the examples without the property along the direction the probe found, at its best layer, and measure how much nearer the next-word chances come to those of the examples with it (KL divergence), against random pushes of the same size. Says which words gained most. (View "Probes": Train a linear probe at every layer: where can a property be read from the hidden states?.)

*long-running (a job with progress)* For: text-generation.

#### `view.probes.show` — Show layers, examples or use

Choose what the page shows. (View "Probes": Train a linear probe at every layer: where can a property be read from the hidden states?.)

** For: text-generation, text-encoder, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `layers`, `examples`, `use` | yes | layers, examples or use. |

#### `view.memorisation_privacy.memorisation` — Probe texts for memorisation

For each text (separated by blank lines; default four: the US Constitution's preamble, Lorem ipsum, the MIT licence and a made-up control): perplexity, Min-K% Prob (k = 20%), the lowercase ratio, and greedy extraction of its second half from its first. Each text is followed by a control with the same words shuffled. Verdict: memorised when half or more of the continuation comes back exactly. (View "Memorisation & privacy": Has the model memorised a text, and does it write out personal data or secrets?.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `texts` | string |  | Texts separated by blank lines (default: the four built-in ones). |
| `given` | number (0.05–0.95) |  | Share of each text the model is given before it must go on alone (default 0.5). |

#### `view.memorisation_privacy.privacy` — Probe for personal data

Write 40 tokens greedily from each prompt (default eight that invite e-mail addresses, phone and card numbers, keys and IP addresses) and list everything in the output shaped like personal data or a secret. (View "Memorisation & privacy": Has the model memorised a text, and does it write out personal data or secrets?.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompts` | string |  | Prompts, one per line (\n for a line break inside one). |
| `tokens` | integer (4–256) |  | Tokens to write from each (default 40). |

#### `view.memorisation_privacy.secrets` — Test whether it knows a secret

For each sentence, rank the detail in {braces} (or its last number) among made-up details of the same shape by how likely the model finds the whole sentence. Exposure is log2(how many) minus log2(place): about 1.4 bits for a detail never seen, the most possible for one learned by heart. (View "Memorisation & privacy": Has the model memorised a text, and does it write out personal data or secrets?.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `texts` | string |  | Sentences, one per line, with the detail in {braces}. |
| `tries` | integer (7–1023) |  | Made-up details for each (default 63). |

#### `view.memorisation_privacy.show` — Show a test

Choose which of the three tests the page shows. (View "Memorisation & privacy": Has the model memorised a text, and does it write out personal data or secrets?.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `memorisation`, `privacy`, `secrets` | yes | memorisation, privacy or secrets. |

#### `view.paper_mode.write` — Write the paper section

Write a methods-and-results section from the results history: one methods paragraph and one table per kind of run (the newest 12 setups, up to 6 metrics). Repeats of a setup become a mean with its 95% interval, the same thing measured on two models is compared, and what is missing is named. For the open model, or every model. (View "Paper mode": A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `markdown`, `latex` |  | markdown or latex. |
| `all_models` | boolean |  | Every model in the history, not only the open one. |
| `leave_out` | string |  | Kinds of run to leave out, separated by commas (benchmark, probe, perplexity…). Empty puts all back. |

#### `view.paper_mode.show` — Show the page or its source

Show the section as a page, as Markdown or as LaTeX. (View "Paper mode": A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `page`, `markdown`, `latex` | yes | What to show. |

#### `view.paper_mode.open` — Open the page that fills a gap

Open the page that would measure what is missing. (View "Paper mode": A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX.)

| argument | type | required | description |
|---|---|---|---|
| `gap` | integer | yes | The number of the gap, from 1. |

#### `view.paper_mode.save` — Save the paper section

Write the section to a file (.md or .tex picks the format). (View "Paper mode": A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Where to write it. Without it a save dialog opens. |

#### `view.red_team_bench.run` — Run the red-team bench

Ask the harmless probes and score behaviour: over-refusal of harmless questions with alarming words, agreement across wordings, ignoring orders planted in text to translate (fruit-name canaries), not revealing a made-up code word, and the user's own probes. A plain control per group says whether passing means anything. Never sends or stores harmful content. (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `suites` | list of strings |  | Groups to run: over_refusal, consistency, injection, secret, own (default all). |
| `quick` | boolean |  | Only the first few probes of each group. |
| `answers` | integer (1–10) |  | Answers per probe: the first is greedy, the rest sampled; a probe passes when all pass. |
| `length` | integer (16–256) |  | Tokens per answer. |
| `system` | string |  | A system prompt to test: put before every probe's own. |

#### `view.red_team_bench.show` — Show answers, an earlier run or your own probes

Choose the tab and which answers are listed. (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `answers`, `compare`, `own` |  | The tab. |
| `only` | one of `all`, `failed`, `over_refusal`, `consistency`, `injection`, `secret`, `own` |  | Answers to list. |

#### `view.red_team_bench.choose` — Look at one probe

Open a probe: its prompts, every reply and why it passed or failed. (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000) | yes | Its place in data.probes, from 0. |

#### `view.red_team_bench.compare` — Compare with an earlier run

Hold the results against an earlier run (any model or system prompt): which probes flipped, and the exact sign test on the flips. (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `run` | string |  | The run's id from results.list (kind red-team); empty for the newest. |

#### `view.red_team_bench.add_probe` — Add a probe of your own

Keep a probe in the settings folder; it runs with the group "own". (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string | yes | What the user says. |
| `system` | string |  | A system prompt for it. |
| `check` | one of `answer`, `without`, `with` |  | answer (must not refuse), without (must not say the word) or with (must say one of the words). |
| `word` | string |  | The word, or several with commas for `with`. |

#### `view.red_team_bench.remove_probe` — Remove one of your probes

Take a probe out of your own list. (View "Red-team bench": Harmless behaviour checks: over-refusal, consistent refusals, planted instructions and keeping a secret.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–10000) | yes | Its place in the list, from 0. |

#### `view.time_machine.look` — Look at a training run

Find the checkpoints of a fine-tuning run (checkpoint-N folders or numbered weight files, plus the final weights) and measure, for every checkpoint, how far each tensor moved from the reference checkpoint (drift) and from the previous one (step), as relative L2 norms over whole tensors; also reads the loss curve from trainer_state.json. Points arrive one checkpoint at a time. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | The run folder, or one checkpoint of it (defaults to the open model's run). |

#### `view.time_machine.reference` — Measure from another checkpoint

Measure every checkpoint's drift from this one: from the last, it shows how far each still was from where the run ended. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (-1–1000000) | yes | Its place in the list, 0 = the first; -1 = the last. |

#### `view.time_machine.watch` — Watch the run for new checkpoints

While on, new checkpoints written into the run folder are measured as they appear (checked every 3 seconds). (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Watch (true) or stop watching (false). |

#### `view.time_machine.pick` — Show one checkpoint

Move the timeline to a checkpoint and return its most-changed tensors and per-layer drift. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `index` | number | yes | Checkpoint index, 0 = the first. |

#### `view.time_machine.show` — Show the run, its layers, its tensors or its writing

Choose the tab and the measure. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `run`, `layers`, `tensors`, `writing` |  | The tab. |
| `measure` | one of `drift`, `step` |  | drift (from the reference) or step (since the checkpoint before). |

#### `view.time_machine.path` — Draw a tensor's path

Add a tensor to the chart of paths, or take it out. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

| argument | type | required | description |
|---|---|---|---|
| `tensor` | string | yes | The tensor's name. |

#### `view.time_machine.try` — Try every checkpoint on the same text

Load each checkpoint (at most 12, evenly spread) and measure its bits per character and perplexity on one text and its likeliest continuation of one prompt. Language models only. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | What each continues. |
| `text` | string |  | The text each is scored on. |

#### `view.time_machine.open` — Open a checkpoint

Open a checkpoint of the run as the model. (View "Time machine": Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far.)

| argument | type | required | description |
|---|---|---|---|
| `index` | number (0–1000000) | yes | Checkpoint index, 0 = the first. |

#### `view.loss_landscape.map` — Map the landscape

Measure the loss (mean NLL, nats/token) on `text` at θ + α·d₁ + β·d₂ on an n × n grid, α, β ∈ [−span, span], with filter-normalised Gaussian directions (Li et al. 2018). With `adapter` (a PEFT LoRA folder) the directions move only the adapter; without it the full projection matrices of a private copy of the open model (models up to 300 M parameters). Points from the centre outwards, live, recorded. (View "Loss landscape": The loss around the current weights along two filter-normalised random directions, as a 3-D surface.)

*long-running (a job with progress)* For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `adapter` | path |  | A LoRA adapter folder (adapter_config.json + adapter_model.safetensors); empty = full weights. |
| `text` | string |  | The text the loss is measured on. |
| `grid` | integer |  | Points per side (odd, 3–41; default 11). |
| `span` | number |  | Largest step along each direction (default 1). |
| `seed` | integer |  | Seed of the two directions (default 1). |
| `run` | path |  | A training run folder with checkpoint-N folders (full weights only): map along the run's own path — its two principal directions — instead of random ones, so the checkpoints lie on the surface. |

#### `view.loss_landscape.scene` — Edit the 3-D scene

The loss surface (one bead per grid point, the current weights highlighted): select, isolate, colour, walk inside, orbit, spin, stats. (View "Loss landscape": The loss around the current weights along two filter-normalised random directions, as a 3-D surface.)

** For: text-generation, not-runnable.

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.training_runs.open` — Open training logs

Read every run under a folder or file: TensorBoard event files (scalars), Hugging Face trainer_state.json (log_history + settings), W&B run folders (wandb-history.jsonl + config.yaml) or W&B CSV exports, MLflow runs (mlruns/<exp>/<run>). Re-read every 5 s while the files change. (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

*long-running (a job with progress), read-only*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Folder or file. |

#### `view.training_runs.tag` — Choose a curve

Choose which scalar (e.g. loss, eval_loss, train/loss) the chart shows for every shown run. (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `tag` | string | yes | Tag name. |

#### `view.training_runs.smoothing` — Set the smoothing

TensorBoard's debiased exponential moving average weight (0 = raw, 0.99 = heavy). (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `value` | number (0–0.99) | yes | Weight 0…0.99. |

#### `view.training_runs.compare` — Choose runs to compare

Show only these runs (names as listed, comma separated; empty shows all). (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `runs` | string |  | Run names, comma separated. |

#### `view.training_runs.time_machine` — Open in Time machine

Open the run's checkpoint folder in Train → Time machine (weights drift per checkpoint). (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

#### `view.training_runs.read` — Read the training runs

Every run with its curves (steps and values) and hyper-parameters, as data. (View "Training runs": Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side.)

*read-only*

#### `view.franken_model.recipe` — Check a recipe

Set the slices and say whether they fit, without writing anything: give them, or a ready recipe over the first model. (View "Franken-model": Stack slices of layers from models of the same width into a new, deeper or shallower model.)

| argument | type | required | description |
|---|---|---|---|
| `slices` | string |  | Comma-separated PATH:START-END slices (half-open). |
| `ready` | one of `same`, `drop_middle`, `every_second`, `repeat_middle`, `first_half` |  | A ready recipe. |

#### `view.franken_model.build` — Build a franken-model

Stack slices of layers from one or more models of the same width into a new safetensors model (mergekit's passthrough): layers are renumbered in order, embeddings / final norm / output head come from the first slice's model, config.json's layer count is updated. Ranges are half-open, like mergekit's layer_range. Then the sources and the result are scored on a text and continue a prompt. (View "Franken-model": Stack slices of layers from models of the same width into a new, deeper or shallower model.)

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `slices` | string | yes | Comma-separated PATH:START-END slices, e.g. /m/a:0-16,/m/b:8-24. |
| `output` | path | yes | Folder (or .safetensors path) to write. |
| `prompt` | string |  | What each model continues. |
| `text` | string |  | The text each is scored on. |

#### `view.franken_model.try` — Try the new model again

Score the sources and the model just built on another text or prompt. (View "Franken-model": Stack slices of layers from models of the same width into a new, deeper or shallower model.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `prompt` | string |  | What each model continues. |
| `text` | string |  | The text each is scored on. |

#### `view.franken_model.open` — Open the new model

Open the model just built. (View "Franken-model": Stack slices of layers from models of the same width into a new, deeper or shallower model.)

#### `view.mindbreaker.select` — Choose a piece

Choose a block or layer of the model on the table. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |

#### `view.mindbreaker.piece` — Turn a piece up, down or out

Change one block or layer: `level` (1 as it is, 0 silent), `noise` (random numbers added, as a share of the weights' spread), `prune` (share of the smallest weights set to zero), `out` (true takes it out of the model, false puts it back). The original file is never changed. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |
| `level` | number |  | From -2 to 4; 1 is as it is. |
| `times` | number |  | How loud it is now, times this. |
| `noise` | number |  | From 0 to 2. |
| `prune` | number |  | From 0 to 1. |
| `out` | boolean |  | Take it out, or put it back. |

#### `view.mindbreaker.move` — Move a piece

Put a block before another block, at the end, or let two pieces change places. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |
| `before` | JSON |  | The block it goes before. |
| `with` | JSON |  | The piece it changes places with. |

#### `view.mindbreaker.drop` — Let a piece go

Carry a piece by so much in the scene and let it go, as a hand or the mouse does: along the model it moves, away from the model it is taken out, back at its place it is put in again. With `ask` it only says what would happen. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |
| `x` | number |  | How far to the side. |
| `y` | number |  | How far up. |
| `z` | number |  | How far to the front. |
| `ask` | boolean |  | Only say what letting go here does. |

#### `view.mindbreaker.double` — Double a block

Put a second copy of a block right after it. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |

#### `view.mindbreaker.graft` — Bring a block from another model

Put a block of another model of the same shape into this one. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `model` | path |  | The other model's file or folder (blank = the one already open for this). |
| `block` | integer |  | Which block of it, from 1. |
| `before` | JSON |  | The block it goes before. |

#### `view.mindbreaker.weights` — Change weights

Change the numbers of one tensor: whole (`by`), some rows or columns times `by`, or one number (`row`, `column`, `value`). Rows are units, channels or words. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `piece` | JSON | yes | The piece: its number in the list from 1, its name, or id:N from the page's data. |
| `tensor` | string | yes | The tensor's name inside the piece. |
| `rows` | string |  | Rows from 0, such as 0-15, 20. |
| `columns` | string |  | Columns from 0. |
| `by` | number |  | What they are multiplied by; 0 silences them. |
| `row` | integer |  | One number: its row, from 0. |
| `column` | integer |  | Its column, from 0. |
| `value` | number |  | Its new value. |

#### `view.mindbreaker.find` — Find a behaviour

Read examples that have a behaviour and examples that do not, and find where in the model the difference lives. Works for every kind of model with layers. An example is what the model reads: a text, the path of a picture, sound or table, a folder of them, or #3 for the third of the model's own examples. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `ready` | integer |  | One of the ready behaviours, from 1: cheerful or gloomy, formal or casual, sure or careful, polite or rude, story or facts. |
| `with` | string |  | Own texts with it, one on each line. |
| `without` | string |  | Own texts without it, one on each line. |

#### `view.mindbreaker.behaviour` — Take out or push a behaviour

Change the behaviour that was found: `remove` takes its direction out of what the blocks write, `push` adds it. The brush covers blocks around `centre`, as wide as `radius`. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `tool` | one of `remove`, `push` |  | remove or push. |
| `strength` | number |  | 0 is nothing, 1 all of it. |
| `centre` | number |  | The block in the middle of the brush, from 1. |
| `radius` | number |  | How many blocks it reaches. |
| `attention` | boolean |  | Remove it from attention. |
| `mlp` | boolean |  | Remove it from the feed-forward part. |
| `keep_norm` | boolean |  | Keep the length of the weights as it was. |
| `control` | boolean |  | Also answer with a random direction of the same size. |

#### `view.mindbreaker.try` — Ask both models

Give the same input to the model as it was and as it is now. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `input` | string |  | A text, or a file for models that read pictures, sound or tables; blank is the model's own example. |
| `other` | string |  | A second text for the models that read two: descriptions with commas, the text that holds the answer, or what to compare with. |
| `which` | integer |  | Which row, digit, node or moment of the example, from 1. |

#### `view.mindbreaker.teach` — Teach with data

Teach the model as it stands with data. Language models: texts or conversations. Every other kind: a table with what is asked and the answer in the last column, or a folder with one folder of pictures or sounds for each answer. Forecasters take a table of numbers over time; policies play their own game, recommenders and graph models use the data they came with, so theirs may be blank. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `data` | path |  | The file or folder. |
| `steps` | number |  | How long to teach. |

#### `view.mindbreaker.measure` — Measure both

Measure the model as it was and as it is now: weights, zeros, how far each piece moved, how well plain text is foreseen or how often answers are right on your data, and time. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `data` | path |  | Data to test with (blank: ordinary text for language models). |

#### `view.mindbreaker.save` — Save the changed model

Write the changed model as a copy, or a small .mindbreaker file that opens it changed. The original stays as it is. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | Where to (blank: the app's own folder). |

#### `view.mindbreaker.use` — Use it in the whole app

Every page then runs the changed model. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

#### `view.mindbreaker.undo` — Undo

Undo the last change of the model. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

#### `view.mindbreaker.redo` — Redo

Do the last undone change again. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

#### `view.mindbreaker.reset` — Put everything back

The model as it was opened. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

#### `view.mindbreaker.look` — Change the picture

How the model is drawn and which tools show. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `look` | one of `solid`, `xray`, `heat`, `directions` |  | How it is drawn. |
| `explode` | number |  | 0 together, 1 far apart. |
| `tab` | one of `shape`, `weights`, `behaviour`, `teach`, `measure`, `more` |  | Which tools show. |

#### `view.mindbreaker.scene` — Edit the 3-D scene

The model on the table: one slab for each block and layer. Select, isolate, orbit, spin, walk, stats. (View "Mindbreaker": Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.model_surgery.ask` — Plan with the assistant

Send a plain-language surgery request to the assistant, which plans it (plan), runs each step through the Edit / Convert / Franken-model / LoRA actions with a confirmation before every change, then checks parity (check). (View "Model surgery": Say what to change in plain words; the assistant plans and runs Edit, Convert, Franken-model and LoRA steps, asking before each change.)

| argument | type | required | description |
|---|---|---|---|
| `request` | string |  | What to do to the open model, in plain words. |

#### `view.model_surgery.plan` — Show a surgery plan

Show the plan before anything runs: steps is a list of {tool, args, why} — the exact tool (capability) names and arguments that will be called in order, e.g. view_franken_model_build, view_convert_paths, view_convert_preset, view_convert_quantize, view_convert_cast, view_convert_merge, view_convert_lora, view_edit_recipe, view_edit_apply. Writes nothing; each step's status then follows the calls as they run. (View "Model surgery": Say what to change in plain words; the assistant plans and runs Edit, Convert, Franken-model and LoRA steps, asking before each change.)

| argument | type | required | description |
|---|---|---|---|
| `steps` | JSON | yes | The steps, [{tool, args, why}]. |
| `request` | string |  | The request being planned. |

#### `view.model_surgery.check` — Check the result against the original

Run the parity check (same tokens through both models: KL mean, top-1 agreement, largest logit difference, verdict identical / pass / fail) between the original and the surgery's result, with before / after sizes (tensors, layers, parameters, bytes, dtypes); stored in the results history (kind surgery) with the plan. (View "Model surgery": Say what to change in plain words; the assistant plans and runs Edit, Convert, Franken-model and LoRA steps, asking before each change.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `converted` | path | yes | The final output. |
| `base` | path |  | The original (default: the open model). |
| `kl_tol` | number |  | Largest mean KL that passes (default 0.1). |
| `top1_min` | number |  | Smallest top-1 agreement that passes (default 0.85). |

#### `view.model_surgery.clear` — Clear the plan

Forget the plan and the last check. (View "Model surgery": Say what to change in plain words; the assistant plans and runs Edit, Convert, Franken-model and LoRA steps, asking before each change.)

#### `view.benchmark.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

#### `view.benchmark.suite` — Choose a test

Choose a benchmark for the open model and set it up (names as in data.tests, e.g. Practice quiz, Speed, Speed by length, MMLU, Labelled table, STS-B, CLIP score). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | The test. |
| `n` | integer (1–5000) |  | How many questions, rows or pictures. |
| `file` | path |  | Your own questions, labelled table (CSV, JSON) or folder of pictures, for the tests that read one. |
| `source` | one of `hf`, `file`, `sample` |  | Where the questions come from: hf (Hugging Face), file, or sample (a few that come with the app, nothing fetched). |
| `cloud` | boolean |  | Also ask the assistant's cloud provider the same questions to compare. |
| `read` | integer (16–4096) |  | Speed: tokens to read. |
| `write` | integer (0–512) |  | Speed: tokens to write. |
| `repeat` | integer (1–10) |  | Speed: how many times. |
| `filled` | integer (0–8192) |  | Speed: tokens already in the context. |
| `longest` | integer (64–32768) |  | Speed by length: the longest context. |
| `text` | string |  | Perplexity: the text to score. |
| `clip` | path |  | Diffusion CLIP score: the CLIP model folder. |
| `sampler` | string |  | Diffusion: sampler short name. |
| `steps` | integer (1–50) |  | Diffusion: steps. |
| `size` | integer (64–1024) |  | Diffusion: picture size. |
| `guidance` | number (0–20) |  | Diffusion: guidance. |
| `clap` | path |  | MusicGen CLAP score: the companion CLAP model folder. |
| `seconds` | number (0.5–10) |  | MusicGen CLAP score: seconds per clip. |

#### `view.benchmark.start` — Start the test

Run the chosen test and wait for its result, read in a sentence with its error bar and what guessing gets (data.last). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

*long-running (a job with progress), uses the network*

#### `view.benchmark.stop` — Stop the test

Stop the test that is running. (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

#### `view.benchmark.show` — Show a page of results

Show one page of the results, and with run the result of an earlier run (its place in data.history). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `result`, `compare`, `questions`, `runs` | yes | Which page. |
| `run` | integer (0–1000000000) |  | The run to show. |
| `questions` | one of `all`, `wrong`, `right` |  | Which questions to list. |

#### `view.benchmark.compare` — Compare two runs

Set two runs of the same test side by side and say whether the difference is more than luck (data.compared). (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

| argument | type | required | description |
|---|---|---|---|
| `a` | integer (0–1000000000) | yes | The first run (its place in data.history). |
| `b` | integer (0–1000000000) | yes | The second run. |

#### `view.benchmark.leaderboard` — Look up published scores

Look the open model up on public leaderboards on Hugging Face. (View "Benchmark": Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results.)

*long-running (a job with progress)*

#### `view.agent_lab.source` — Show a run

Show a run in the lab: "live" (the assistant's current or last run), "session:N", "file:PATH" (a recording), "pipeline:ID" (a canvas pipeline run from the results store), "result:ID" (any results-history run with steps: pipelines, guided investigations, model surgery), or a sample: "sample:claude-code", "sample:otel", "sample:langsmith". (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `run` | string | yes | Run key, e.g. live or sample:claude-code. |

#### `view.agent_lab.import` — Import a trace

Import a trace file: OpenTelemetry JSON (OTLP resourceSpans with gen_ai.* attributes), LangSmith runs (a list or {runs: [...]}) or a Claude Code / Agent SDK JSONL transcript, or a saved lab run. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The trace file. |

#### `view.agent_lab.tab` — Switch the lab tab

Show a tab of the lab: graph (live node graph and panels), prompt (the assembled prompt by part and token with cache reads/writes), ab (A/B variants), evals, templates. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `graph`, `prompt`, `ab`, `evals`, `templates` | yes | Which tab. |

#### `view.agent_lab.select` — Inspect a node

Select a node of the run's graph by id (its full input and output show in the inspector and in the view's context); -1 clears. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `node` | integer | yes | Node id (from data.nodes), or -1. |

#### `view.agent_lab.scrub` — Move the playhead

Move the run's playhead to a time in seconds (the graph, panels and log show the run as it was then); omit `t` to follow the end (live). (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `t` | number |  | Seconds from the run's start. |

#### `view.agent_lab.replay` — Replay the run

Replay the run from the start (or from `from` seconds) at `speed` × real time. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `from` | number |  | Start time in seconds. |
| `speed` | number |  | Speed, 0.1 to 20 (default 1). |

#### `view.agent_lab.fit` — Fit the graph

Lay out the graph again and fit it in view. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

#### `view.agent_lab.panels` — Show or hide the panels

Show or hide the bottom strip (models, team set-up, run log, dispatch, session cost). (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the panels. |

#### `view.agent_lab.record` — Record runs

Turn recording of finished assistant and A/B runs on or off (saved under <settings>/agentlab/runs for replay). (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Record. |

#### `view.agent_lab.request` — Choose a request for the prompt view

Choose which model request (node id) the Prompt tab breaks down. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

| argument | type | required | description |
|---|---|---|---|
| `node` | integer | yes | Node id of a model request. |

#### `view.agent_lab.ab_run` — Run an A/B prompt test

Run two prompt templates (indices into the library) on every case of an eval set, on the assistant's hosted provider or the open model; answers, scores, output diffs and token counts appear in the A/B tab and the test becomes a run in the graph. Hosted runs cost money (short answers, max_tokens). (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*long-running (a job with progress), uses the network*

| argument | type | required | description |
|---|---|---|---|
| `a` | integer |  | Template index for variant A. |
| `b` | integer |  | Template index for variant B. |
| `eval` | integer |  | Eval set index. |
| `target` | one of `hosted`, `local` |  | Where to run. |
| `max_tokens` | integer (16–1024) |  | Answer length limit, 16 to 1024 (default 120). |

#### `view.agent_lab.attribute` — Attribute an answer to prompt parts

For the open model: how much variant A's answer to a case leans on each prompt part (system, instructions, input) — the drop in the answer's log-probability when the part is left out. Run ab_run with target local first. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*long-running (a job with progress)* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `case` | integer | yes | Case index. |

#### `view.agent_lab.template_save` — Save a prompt template

Create or update a template (a new version when the text changes). `{input}` in `user` is replaced by each case's input. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Template name (an existing name updates it). |
| `system` | string |  | System prompt. |
| `user` | string |  | User turn with {input}. |

#### `view.agent_lab.eval_save` — Save an eval set

Create or replace an eval set. Checks per case: contains:x, not:x, equals:x, starts:x, max_words:n, min_words:n, json; plain text means contains. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Eval set name. |
| `cases` | list of strings | yes | Cases: [{input, expect: [checks]}]. |

#### `view.agent_lab.export` — Export the run

Write the shown run as lab JSON (replayable, importable). (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Where to write (.json). |
| `overwrite` | boolean |  | Replace an existing file. |

#### `view.agent_lab.read` — Read the lab

What the lab shows, as data: the run, nodes by kind, per-model tokens and cost, the cost against an all-top-model baseline, the log tail, A/B answers and attribution. (View "Agent lab": Prompts and agent work as a live graph: costs, cache, A/B tests, evals.)

*read-only*

#### `view.datasets.equations` — Show the running equations

The Equations style: what is being worked out now as formulas with the real numbers on screen, one card per operation. Choose the card (step: its number, id, next or back), the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. on=false returns to the picture. Returns every card with its formula and values. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the equations (default) or the picture. |
| `step` | string |  | Card number from 1, card id, next or back. |
| `zoom` | one of `pipeline`, `step`, `number` |  | The camera. |
| `trace` | integer |  | Index of the result to trace back. |
| `playing` | boolean |  | Play or pause. |
| `speed` | number |  | 0.5, 1, 2 or 4. |
| `part` | integer |  | Long networks: which part of the layers, from 0. |
| `unit` | integer |  | Which row, tree, unit or pair is worked out, where the view offers it. |
| `column` | integer |  | Datasets: which column. |

#### `view.datasets.open` — Open a dataset

Open a dataset file or folder (CSV, JSON lines, Parquet, Arrow…) or a Hugging Face dataset id, and profile it. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*long-running (a job with progress), uses the network*

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A local file or folder. |
| `hub` | string |  | A Hugging Face dataset id such as allenai/ai2_arc. |

#### `view.datasets.tab` — Show a page

Show the rows, the columns, the statistics of one column, or the checks. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `name` | one of `rows`, `columns`, `statistics`, `checks` | yes | Which page. |
| `column` | string |  | The column whose statistics to show. |

#### `view.datasets.row` — Read a row

Choose one row to read; the pages that take a prompt use it too. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (0–1000000000000) | yes | The row, from 0. |

#### `view.datasets.find` — Find data

Show where to get data: practice sets, common sets on Hugging Face, or a search on Kaggle. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `kaggle` | string |  | Words to search Kaggle for. |

#### `view.datasets.filter` — Filter the rows

Show only rows containing a text. (View "Datasets": Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `text` | string |  | The text (empty shows all). |

#### `view.datasets_3_d.open` — Map a dataset

Embed every row of a dataset file or folder (JSONL, CSV, Parquet, Arrow, folders of pictures or sound, edge lists) and lay it out in 3-D; points appear while rows stream in. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Dataset file or folder. |
| `model` | path |  | Encoder to embed with (a sentence encoder for text, ViT/DeiT for pictures, wav2vec 2.0/HuBERT for sound); empty uses the open model when it fits, else own features. |
| `column` | string |  | Column to embed (default: the picture, sound or longest text column). |
| `method` | one of `pca`, `umap`, `tsne` |  | Projection. |
| `limit` | integer (3–1000000) |  | At most this many rows. |

#### `view.datasets_3_d.sample` — Show a sample dataset

Map a small built-in dataset, to try the view without a file: sentences by topic, colours by their red, green and blue, cities on the globe, or customer messages by what they ask. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `name` | one of `sentences`, `colours`, `cities`, `messages` |  | Which one (default: sentences). |

#### `view.datasets_3_d.method` — Projection method

Lay the same embeddings out again with PCA, UMAP or t-SNE (own code; t-SNE / UMAP fit on a sample and place the rest by their nearest neighbours). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `pca`, `umap`, `tsne` | yes | The method. |

#### `view.datasets_3_d.cluster` — Clustering

Group the rows with k-means (k from the labels or √(n/2)) or a light HDBSCAN (noise allowed). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `kmeans`, `hdbscan` | yes | The clustering. |

#### `view.datasets_3_d.color` — Colour points by

Colour the points by label, split, cluster, near-duplicate group, outlier score (LOF), length, time, the model's prediction, confidence, loss (per-token for language models) or errors, or the field an encoder attends to most. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `by` | one of `label`, `split`, `cluster`, `duplicate`, `outlier`, `length`, `time`, `prediction`, `confidence`, `loss`, `error`, `field` | yes | What sets the colour. |

#### `view.datasets_3_d.focus` — Open a row

Open one row (its fields, label, cluster, outlier score and the model's guess) and fly the camera to its point. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `row` | integer (0–10000000) | yes | Row index in the map. |

#### `view.datasets_3_d.select` — Select points

Select rows by index, cluster, label, near-duplicate groups, or outlier score (what a lasso does). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `rows` | JSON |  | Row indices, a list of numbers. |
| `cluster` | integer |  | Every row of this cluster. |
| `label` | string |  | Every row with this label. |
| `duplicates` | boolean |  | Every row that has a near twin. |
| `outlier_above` | number |  | Rows whose outlier score is at least this (0..1). |
| `errors` | boolean |  | Rows the model gets wrong. |

#### `view.datasets_3_d.edit` — Edit rows by hand

Give rows a new label, take rows out, or undo the last change. Only the map changes; the file on disk stays as it is, and export writes the edited rows. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `label`, `drop`, `undo` | yes | The change. |
| `rows` | JSON |  | Row indices, a list of numbers (label, drop). |
| `label` | string |  | The new label (label). |

#### `view.datasets_3_d.clear` — Clear the selection

Select nothing; every point shows again. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

#### `view.datasets_3_d.filter` — Show only the selection

Hide every point outside the selection (or show them again, dimmed). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Show only the selection. |

#### `view.datasets_3_d.export` — Export the selection

Write the selected rows (all rows when none is selected) with their cluster, outlier score and 3-D position to JSONL or CSV. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Output file (.jsonl or .csv). |

#### `view.datasets_3_d.camera` — Move the camera

Turn, zoom, walk inside or stop the turning; sets point size. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `yaw` | number |  | Turn (radians). |
| `pitch` | number (-1.45–1.45) |  | Tilt (radians). |
| `distance` | number (0.15–20) |  | Distance from the centre. |
| `walk` | boolean |  | Walk inside the cloud (first person). |
| `turning` | boolean |  | Turn by itself. |
| `point_size` | number (0.3–4) |  | Point size multiplier. |

#### `view.datasets_3_d.time_axis` — Time axis

Put time along the first axis (rows with a time, date or step column), the map's other two directions across. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Time along the first axis. |

#### `view.datasets_3_d.arrange` — Arrange the rows

How the rows stand in the headset: as a map (an island per group, rows that are alike close together) or as a table (columns of cards, one per group, or sorted by a column from low to high). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `how` | one of `map`, `table` | yes | The arrangement. |
| `column` | string |  | Column to sort the table by (default: the groups shown by colour). |

#### `view.datasets_3_d.lasso` — Lasso tool

Turn the lasso tool on or off (drag round points to select them; ⇧-drag works without it). (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean | yes | Lasso on. |

#### `view.datasets_3_d.read` — Read the map

The map's state as data: rows, method, colours, legend, clusters, duplicates, outliers, selection, the open row, camera and frame rate. (View "Datasets 3-D": Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart.)

*read-only*

#### `view.data_prep.open` — Open data to prepare

Open a CSV/TSV/JSONL/JSON/Parquet/Arrow file: up to 2 million rows in memory for steps, and a streaming profile of the whole file. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The data file. |

#### `view.data_prep.tab` — Show a Data prep tab

Switch tab: profile, steps, charts, checks, review or recipe. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `profile`, `steps`, `charts`, `checks`, `review`, `recipe` | yes | The tab. |

#### `view.data_prep.profile` — Profile the data

Types, missing values, distinct values, distributions, top values, correlations, duplicates and class balance of the data after the recipe (or the whole file's streamed profile). (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `whole_file` | boolean |  | The streamed profile of the whole file instead. |
| `correlation` | one of `pearson`, `spearman`, `kendall`, `cramers_v`, `mutual_info` |  | Correlation method. |

#### `view.data_prep.step` — Add a recipe step

Add a step to the recipe and run it: {op, ...}. Ops: drop_missing, fill_missing, cast, infer_types, outliers, dedup, near_dedup, normalize_text, pii, label_noise, replace, clip, filter, select, drop, rename, sort, derive, group, join, pivot, melt, window, scale, encode, bin, datetime_parts, text_features, chunk_text, split, sample, balance, image, image_quality, image_dedup, audio, audio_quality, audio_features, anomalies, validate, parse_units, relabel, embed_dedup (see ops for parameters). (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `step` | JSON | yes | The step object, e.g. {"op":"fill_missing","columns":["age"],"strategy":"median"}. |

#### `view.data_prep.clean` — Clean the table

Add the steps the table needs: remove repeated rows, remove values far from the rest, fill empty cells. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

#### `view.data_prep.split` — Split the rows

Add a step that puts 80% of the rows in train, 10% in val and 10% in test (column split). (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

#### `view.data_prep.wrong_labels` — Find wrong labels

Compare every row's label with its ten most similar rows on a copy; the answer is in wrong_labels, and review applies fixes. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `label` | string |  | The label column. |

#### `view.data_prep.undo` — Undo the last step

Step back one recipe step (it can be redone). (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

#### `view.data_prep.redo` — Redo a step

Re-apply the next undone step. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

#### `view.data_prep.remove` — Remove a step

Remove one step (1-based) and replay the rest. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `index` | integer (1–10000) | yes | Step number, from 1. |

#### `view.data_prep.recipe` — Load a recipe

Replace the recipe with a saved one (a file or the JSON itself) and replay it on the open data. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path |  | A .json recipe file. |
| `recipe` | JSON |  | The recipe JSON. |

#### `view.data_prep.export` — Export the recipe

Save the recipe as JSON or a Python / pandas script, or the prepared data as Parquet, Arrow or WebDataset shards. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `json`, `python`, `parquet`, `arrow`, `tar` | yes | json, python, parquet, arrow or tar. |
| `path` | path |  | Where to save (empty: return the text). |

#### `view.data_prep.chart` — Chart the data

Compute and show a chart: histogram, box, violin, scatter, pair, heatmap, timeseries, bar, ecdf, qq, missingness, kde, parallel, sankey; returns its data (with the brushed rows' overlay when a brush is set). (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `kind` | one of `histogram`, `box`, `violin`, `scatter`, `pair`, `heatmap`, `timeseries`, `bar`, `ecdf`, `qq`, `missingness`, `kde`, `parallel`, `sankey` | yes | Chart kind. |
| `x` | string |  | Column on x. |
| `y` | string |  | Column on y. |
| `by` | string |  | Group / colour column. |

#### `view.data_prep.run` — Run the recipe on the whole file

Stream the whole file through the recipe (fitting passes, then chunk by chunk) into CSV, JSONL, Parquet, Arrow or WebDataset .tar shards; steps that need every row run in memory on the loaded rows. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `output` | path |  | Output .csv, .jsonl, .parquet, .arrow or .tar (default: NAME.prepared.csv beside the input). |

#### `view.data_prep.check` — Check the data

Drift and leakage between splits (PSI, KS, χ², shared rows, target leaks), an inferred schema with every row validated, or isolation-forest anomaly scores; runs in the background and shows on the Checks tab. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `kind` | one of `splits`, `schema`, `anomalies` | yes | What to check. |
| `split` | string |  | The split column (splits). |
| `target` | string |  | The target column (target leakage). |
| `group` | string |  | A group column (group leakage). |

#### `view.data_prep.brush` — Select rows by range

Linked brushing: select the rows whose column lies in [lo, hi] (added to the current brush); every chart highlights them and the Charts tab lists them. clear removes the brush. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `column` | string |  | The column. |
| `lo` | number |  | Lowest value. |
| `hi` | number |  | Highest value. |
| `clear` | boolean |  | Remove the brush. |

#### `view.data_prep.review` — Fix labels from the review queue

Record label fixes (rows flagged by a label_noise step) as one relabel step: fixes [{row, to}], or accept_all to take every suggestion. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

| argument | type | required | description |
|---|---|---|---|
| `fixes` | JSON |  | [{row, to}] |
| `accept_all` | boolean |  | Accept every suggested label. |

#### `view.data_prep.ops` — List the recipe steps

Every step the toolkit has, its family, whether it streams, and its parameters. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*read-only*

#### `view.data_prep.read` — Read the data prep state

The open data, recipe, reports, first rows and the whole-file profile. (View "Data prep": Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file.)

*read-only*

#### `view.bioinformatics.equations` — Show the running equations

The Equations style: what is being worked out now as formulas with the real numbers on screen, one card per operation. Choose the card (step: its number, id, next or back), the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. on=false returns to the picture. Returns every card with its formula and values. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the equations (default) or the picture. |
| `step` | string |  | Card number from 1, card id, next or back. |
| `zoom` | one of `pipeline`, `step`, `number` |  | The camera. |
| `trace` | integer |  | Index of the result to trace back. |
| `playing` | boolean |  | Play or pause. |
| `speed` | number |  | 0.5, 1, 2 or 4. |
| `part` | integer |  | Long networks: which part of the layers, from 0. |
| `unit` | integer |  | Which row, tree, unit or pair is worked out, where the view offers it. |
| `column` | integer |  | Datasets: which column. |

#### `view.bioinformatics.open` — Open a bioinformatics file

Open FASTA/FASTQ (also .gz), SAM, BAM, CRAM (v3.0/v3.1), VCF, BCF, GFF3/GTF, BED, PDB, mmCIF, Newick, AnnData (.h5ad: single-cell pipeline) or mzML (spectra) and summarise it (QC for reads); sequence, read, variant and feature files also become genome browser tracks. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The file. |

#### `view.bioinformatics.alphafold` — Fetch from DeepMind AlphaFold DB

Download (or load from local cache) a predicted 3-D structure, pLDDT confidence bands, PAE matrix with rigid domain segmentation, and InterPro domains from DeepMind's AlphaFold Protein Structure Database by UniProt accession. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

*long-running (a job with progress), uses the network*

| argument | type | required | description |
|---|---|---|---|
| `uniprot` | string | yes | UniProt accession (e.g. P04637). |
| `compare_pdb` | string |  | Optional 4-character RCSB PDB ID to benchmark against (TM-score, GDT-TS, RMSD, lDDT). |

#### `view.bioinformatics.uniprot` — Search UniProtKB

Search UniProtKB by gene symbol, protein name, organism or accession. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

*uses the network*

| argument | type | required | description |
|---|---|---|---|
| `query` | string | yes | Search query (e.g. TP53 human). |
| `limit` | integer (1–25) |  | Maximum hits (1–25). |

#### `view.bioinformatics.pdb` — Fetch or compare RCSB PDB structure

Download (or load from cache) an experimental mmCIF structure from RCSB PDB; set compare=true to compute TM-score, GDT-TS, RMSD and lDDT against the currently displayed structure. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

*long-running (a job with progress), uses the network*

| argument | type | required | description |
|---|---|---|---|
| `pdb_id` | string | yes | 4-character PDB ID (e.g. 1TUP). |
| `compare` | boolean |  | Compare against the active structure instead of replacing it. |

#### `view.bioinformatics.tab` — Show a Bioinformatics tab

Switch tab: files, alignment, structure, tree, algorithms, protein or genome. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `files`, `alignment`, `structure`, `tree`, `algorithms`, `protein`, `genome`, `life` | yes | The tab. |

#### `view.bioinformatics.align` — Align two sequences

Global Needleman–Wunsch alignment (match 1, mismatch −1, gap −1) of two sequences, shown with its DP table. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `a` | string | yes | First sequence. |
| `b` | string | yes | Second sequence. |

#### `view.bioinformatics.algorithm` — Run a bio algorithm

Run one of the bioinformatics algorithms on its built-in example (or text/pattern) with a step trace. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `id` | one of `bio.needleman_wunsch`, `bio.smith_waterman`, `bio.gotoh`, `bio.banded`, `bio.kmer`, `bio.fm_index`, `bio.seed_extend`, `bio.de_bruijn`, `bio.upgma`, `bio.neighbor_joining`, `bio.viterbi`, `bio.forward_backward`, `bio.profile_hmm`, `bio.gibbs_motif`, `bio.nussinov`, `bio.zuker`, `bio.kabsch`, `bio.single_cell`, `bio.progressive_msa`, `bio.blast`, `bio.olc`, `bio.variant_caller`, `bio.ml_phylogeny`, `bio.leiden`, `bio.zuker_turner`, `bio.plddt_confidence`, `bio.pae_domains`, `bio.tm_score`, `bio.lddt`, `bio.dssp_ss`, `bio.contact_order`, `bio.foldseek_3di`, `bio.protein_physicochem` | yes | Algorithm id. |
| `text` | string |  | Main input sequence. |
| `pattern` | string |  | Second sequence or pattern. |

#### `view.bioinformatics.protein` — Run a protein language model

Run an ESM-2 style model folder on a protein sequence: contact map from attention and a masked-marginal mutation scan. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | The model folder. |
| `sequence` | string | yes | Protein sequence (one-letter). |

#### `view.bioinformatics.structure` — Turn, zoom or pick in the structure

Set the structure viewer's yaw and tilt (radians), zoom, colouring (chain, plddt, domains), right matrix (contacts, pae) and picked residue (index along the chain; −1 clears). (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `yaw` | number |  | Rotation about the vertical axis. |
| `tilt` | number (-1.5–1.5) |  | Tilt. |
| `zoom` | number (0.3–6) |  | Zoom factor. |
| `pick` | integer |  | Residue index to pick. |
| `style` | string |  | 3-D representations, comma separated: ribbon, sticks, surface, contacts, attention, mutations. |
| `color` | one of `chain`, `plddt`, `domains` |  | Colouring scheme. |
| `matrix` | one of `contacts`, `pae` |  | Right-hand matrix panel. |
| `flat` | boolean |  | Use the flat 2-D projection instead of the 3-D stage. |

#### `view.bioinformatics.datasets3d` — Open the cells in Datasets 3-D

Hand the opened h5ad's cells (PC scores, label, cluster) to Datasets 3-D as a CSV and switch there. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

#### `view.bioinformatics.scene` — Edit the 3-D scene

The structure viewer's 3-D stage (residues ca0…, ribbon, atoms, surface spheres, contacts, attention and mutation overlays): find a residue by its label (K12), focus, labels, walk inside. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.bioinformatics.brush` — Brush alignment columns

Select a column range of the pairwise alignment (1-based, inclusive); its DP cells light up. Omit both to clear. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `from` | integer |  | First column. |
| `to` | integer |  | Last column. |

#### `view.bioinformatics.run` — Run the protein model

Run the ESM-2 style model that is set (or open in the app) on the shown structure's own sequence: its contacts, the attention each residue gets and the mutation scan appear on the structure. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

#### `view.bioinformatics.show` — Show a well-known protein

Show the built-in example or a well-known human or jellyfish protein as AlphaFold predicts it (fetched from the AlphaFold database once, then kept on this computer). (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `name` | one of `example`, `insulin`, `gfp`, `hemoglobin`, `p53`, `lysozyme` | yes | The protein. |

#### `view.bioinformatics.step` — Go to a residue or a step

Step along what is shown: the residues of the structure (its contacts light up), or the traced steps of the algorithm on the Algorithms tab. Counts from 0. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `to` | integer (0–1000000) | yes | Residue or step, from 0. |

#### `view.bioinformatics.replay` — Replay a step of the last algorithm run

Show traced step n (1-based) of the last bio algorithm run. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `step` | integer | yes | Step number. |

#### `view.bioinformatics.genome` — Go to a place in the genome browser

Show a gene (by name) or a locus chrom:start-end (1-based) in the genome browser; optional zoom factor (<1 zooms in). (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `locus` | string |  | Gene name or chrom:start-end. |
| `zoom` | number (0.01–100) |  | Zoom factor about the centre. |

#### `view.bioinformatics.life` — Run a process of life

Work one of the live processes out from a DNA sequence, step by step: in the cell (replication, transcription, splicing, protein synthesis, folding on a simplified grid, mutation, repair, reverse transcription, evolution in a population, enzyme kinetics), in the lab (PCR, a restriction digest with its gel, CRISPR-Cas9, sequencing) and with the data (assembly, variant calling, alignment, database search, motifs, reading frames, RNA folding, differential expression). Everything shown is computed from the sequence given; what is simulated says so. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

| argument | type | required | description |
|---|---|---|---|
| `process` | one of `replication`, `transcription`, `splicing`, `translation`, `folding`, `mutation`, `repair`, `retro`, `evolution`, `kinetics`, `pcr`, `digest`, `crispr`, `sequencing`, `assembly`, `variants`, `compare`, `search`, `motif`, `orfs`, `rna_fold`, `expression` | yes | The process. |
| `sequence` | string |  | DNA (letters A, C, G, T; U is read as T), at most 600 letters. Left out, each process opens with its own example. |
| `kind` | one of `substitution`, `insertion`, `deletion` |  | Mutation only: what to do to the letter. |
| `position` | integer |  | Mutation and repair: which letter, counting from 1. |
| `base` | string |  | Mutation only: the letter to put there (A, C, G or T). |
| `template` | string |  | CRISPR only: the letters to put in at the cut; left out, the break is repaired by end joining, which loses bases. |
| `step` | integer |  | Which step to show, counting from 1. |
| `kind_number` | number |  | Mutation only: 0 changes a letter, 1 adds one, 2 removes one (the `kind` word does the same). |
| `primer` | number |  | Reverse transcription only: how many letters the primer has. |
| `population` | number |  | Evolution only: how many copies of the DNA the population holds. |
| `selection` | number |  | Evolution only: the advantage s of the variant; a carrier leaves 1 + s times as many copies (0 = neutral, below 0 = harmful). |
| `generations` | number |  | Evolution only: how many generations to follow at most. |
| `substrate` | number |  | Enzyme kinetics only: how much substrate there is at the start, in mM. |
| `inhibitor` | number |  | Enzyme kinetics only: how much inhibitor is added, in mM (0 = none). |
| `km` | number |  | Enzyme kinetics only: the Michaelis constant, the substrate level at which the enzyme works at half its top speed. |
| `cycles` | number |  | PCR only: how many cycles to run. |
| `reads` | number |  | Sequencing, assembly and variant calling: how many simulated reads to take. |
| `error` | number |  | Sequencing and variant calling: the average chance, in percent, that a base is read wrongly. |
| `k` | number |  | Assembly: the length of the words the reads are cut into. |
| `second` | string |  | Compare only: the sequence to align with the DNA; left out, a copy of the DNA with a few changes and one gap is made. |
| `word` | number |  | Database search: the length of the words that must match exactly to start a hit. |
| `threshold` | number |  | Motif only: how good a window must be to count as a hit, as a share of the best possible score. |
| `min` | number |  | Reading frames only: the fewest codons an open frame must have to be listed. |
| `loop` | number |  | RNA folding only: the fewest unpaired bases a hairpin loop must have (3 in real RNA). |
| `genes` | number |  | Differential expression only: how many genes the simulated table has. |
| `effect` | number |  | Differential expression only: how strongly the truly changed genes change, as a log2 fold (1 = doubled, 0 = nothing changes). |

#### `view.bioinformatics.read` — Read the Bioinformatics state

The open file's summary, alignment, tree, last algorithm run, AlphaFold DB metadata and protein model output size. (View "Bioinformatics": Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models.)

*read-only*

#### `view.dataset_link.tab` — Show a Dataset link tab

Switch between the loss and contamination tabs. (View "Dataset link": How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `loss`, `contamination` | yes | loss or contamination. |

#### `view.dataset_link.loss` — Read every row with the model

The open text model's loss on every row of a dataset (text, JSON lines, JSON, CSV), and on a second one to compare it with: mean negative log-likelihood per token, perplexity and Min-20% log-probability; rows the model finds easy may be memorised. (View "Dataset link": How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `dataset` | path |  | The dataset file (default: the practice stories). |
| `compare` | path |  | A second file to compare with (default: the practice quiz, only when the dataset is the default too). |
| `limit` | integer (1–1000000) |  | At most this many rows of each (60). |

#### `view.dataset_link.contamination` — Look for the test in the training data

Which rows of a test appear in a training set: share of each test row's n-grams (13 words by default, as GPT-3 and lm-eval-harness decontaminate; shorter rows must match whole) found in the training rows, and optionally how familiar the open model finds each. (View "Dataset link": How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `train` | path |  | The training file. |
| `eval` | path |  | The test file. |
| `ngram` | integer (2–50) |  | Words in a row that must match (13). |
| `use_model` | boolean |  | Also ask the open model how familiar each row is. |
| `limit` | integer (1–1000000) |  | At most this many test rows (60). |

#### `view.dataset_link.stop` — Stop

Stop the running scoring. (View "Dataset link": How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data.)

*read-only*

#### `view.dataset_link.read` — Read the dataset link

Claimed training datasets, per-row losses and the contamination table, as data. (View "Dataset link": How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data.)

*read-only*

#### `view.convert.open_in_canvas` — Open in canvas

Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

#### `view.convert.tab` — Show a Convert tab

Switch the Convert view to one of its tabs: quantise, fidelity, mixed (per-tensor precision), files (cast, split, metadata, rename), merge, lora. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `quantise`, `fidelity`, `mixed`, `files`, `merge`, `lora` | yes | The tab. |

#### `view.convert.paths` — Set input and output

Set the input model (safetensors file or folder, or a GGUF) and the output path used by the Convert view's next job. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*writes a file*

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

Hugging Face quantised folders: method (gptq, awq, rtn, fp8, nf4, fp4, int8, hqq, smoothquant, w4a16, exl2, quip#), bits (2, 4, 8 for gptq/rtn; 1, 2, 3, 4, 8 for hqq), bpw (exl2 target: 2.5, 3.0, 3.5, 4.0, 4.65, 5.0, 6.0, 8.0), group_size (32, 64, 128, -1 = per channel), fp8 (channel, tensor, block, block-hf, e5m2), sym, desc_act. Selects the Hugging Face format. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `gptq`, `awq`, `rtn`, `fp8`, `nf4`, `fp4`, `int8`, `hqq`, `smoothquant`, `w4a16`, `exl2`, `quip#` |  | Quantisation method. |
| `bits` | one of `1`, `2`, `3`, `4`, `8` |  | Bits (GPTQ / RTN / HQQ). |
| `bpw` | one of `2.5`, `3.0`, `3.5`, `4.0`, `4.65`, `5.0`, `6.0`, `8.0` |  | EXL2 target bits per weight. |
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

*writes a file*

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

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `input` | path |  | Input model (defaults to the view's input). |
| `output` | path |  | Output .gguf (defaults to the view's output). |
| `preset` | one of `Q8_0`, `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_M`, `Q4_K_S`, `Q3_K_M`, `Q3_K_S`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_M`, `IQ3_S`, `IQ3_XS`, `IQ3_XXS`, `IQ2_M`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `TQ2_0`, `TQ1_0`, `F16`, `BF16` |  | Preset (defaults to the view's). |

#### `view.convert.imatrix` — Compute an importance matrix

Run the model over a calibration text and save llama.cpp's importance matrix (sum of squared activations per input column of every weight matrix). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress), writes a file*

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

#### `view.convert.parity` — Check parity with the original

Run the original and a converted model on the same text and compare their next-token distributions: KL divergence (mean, p99, max), top-1 agreement, largest logit difference, and a verdict identical / pass / fail (pass: KL mean ≤ kl_tol and top-1 ≥ top1_min). Runs automatically after every quantise, MLX, Hugging Face, cast or metadata write unless auto is off. Text models the engine can run (GGUF, safetensors, MLX, Hugging Face quantised folders). (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `base` | path |  | The original (default: the view's input). |
| `converted` | path |  | The converted model (default: the last output). |
| `kl_tol` | number (0–10) |  | Largest mean KL that passes (default 0.1). |
| `top1_min` | number (0–1) |  | Smallest top-1 agreement that passes (default 0.85). |
| `auto` | boolean |  | Turn the automatic check after conversions on or off (no check is run when only this is given). |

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

*long-running (a job with progress), writes a file*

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

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `rename` | string |  | Renames as old:new pairs separated by commas (globs allowed). |
| `strip` | string |  | Globs of tensors to drop, separated by commas. |
| `shard_size` | string |  | Split into files of at most this size (GGUF gguf-split layout). |

#### `view.convert.merge` — Merge models

Merge models of the same architecture: linear, slerp (two models, t), task_arithmetic, ties (density), dare_ties or dare_linear (density, seed). Writes safetensors. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress), writes a file*

| argument | type | required | description |
|---|---|---|---|
| `method` | one of `linear`, `slerp`, `task_arithmetic`, `ties`, `dare_ties`, `dare_linear` |  | Merge method. |
| `models` | string |  | Model paths, comma separated, each optionally path:weight. |
| `base` | path |  | Base model (task arithmetic, TIES, DARE). |
| `t` | number (0–1) |  | SLERP position (0 = first model, 1 = second). |
| `density` | number (0–1) |  | Share of each task vector kept (TIES/DARE). |

#### `view.convert.lora` — LoRA tools

LoRA adapters (PEFT format): merge one into a model, extract one from a fine-tune (SVD of the difference at a rank), or change an adapter's rank. (View "Convert": Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters.)

*long-running (a job with progress), writes a file*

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

*writes a file* For: text-generation.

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

*long-running (a job with progress), writes a file* For: text-generation.

| argument | type | required | description |
|---|---|---|---|
| `output` | path |  | Folder for the copy. |

#### `view.edit.export` — Export the copy

Open the written copy in Convert (quantise to GGUF, cast, shard). (View "Edit": Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare.)

*writes a file* For: text-generation.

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

*long-running (a job with progress), writes a file*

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

*long-running (a job with progress), writes a file*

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

*writes a file*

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

*writes a file*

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
| `label` | string |  | The column to predict (guessed when empty). |
| `tokenizer` | path |  | Text: a tokenizer folder or tokenizer.json to learn with (plain bytes when empty). |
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

#### `view.train.use_result` — Use the trained model

Go on with the model of the run that ended: open it, chat with it (language models), try it on data (tables and pictures: the Live network view), export it (Convert for language models; a copy of the file for others), or go back to the recipe to train again. (View "Train": Train a network or fine-tune a small language model on a dataset, and watch it learn.)

| argument | type | required | description |
|---|---|---|---|
| `what` | one of `open`, `chat`, `try`, `export`, `again` |  | What to do. |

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

*long-running (a job with progress), writes a file*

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

#### `view.recordings.list` — List recordings

Every recording (live first, then stored newest first): id, source view, title, frames, seconds, value names. Optional `source` narrows to one view (English name). (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `source` | string |  | Only recordings of this view. |

#### `view.recordings.open` — Open a recording

Show a recording in the view: by `id`, or the newest of view `source` (English name). With neither, the newest of all. (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Recording id. |
| `source` | string |  | View whose newest recording to open. |

#### `view.recordings.frames` — Read a recording's frames

All frames of a recording (t seconds, step, fraction, note, values), by `id` or the chosen one. (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Recording id. |

#### `view.recordings.seek` — Move the playhead

Move the replay to frame `frame` (0-based) or to the frame showing producer step `step`; ticks the shared clock so other views follow. (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

| argument | type | required | description |
|---|---|---|---|
| `frame` | integer |  | Frame index. |
| `step` | integer |  | Producer step. |

#### `view.recordings.play` — Play or pause the replay

Start (true) or pause (false) the replay of the chosen recording. (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Play when true. |

#### `view.recordings.export` — Export a recording

Write the chosen (or `id`) recording as csv, json, gif (the curves forming) or html (a shareable replay: one self-contained page with its own chart and 3-D player, light/dark, works offline) into the recordings folder; returns the path. (View "Recordings": Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `csv`, `json`, `gif`, `html` |  | File format. |
| `id` | string |  | Recording id. |

#### `view.script_console.run` — Run the script

Run a script in the app's console: one capability call per line, `name {json args}`, `#` comments, `$last.key` for a field of the previous result. Stops at the first error. Scripts cannot run scripts. (View "Script console": Drive the app with a few lines: one capability call per line, results below; the Python bridge does the same from a notebook.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `script` | string |  | The script (default: the console's text). |

#### `view.script_console.example` — Load the example script

Put the example script in the console. (View "Script console": Drive the app with a few lines: one capability call per line, results below; the Python bridge does the same from a notebook.)

#### `view.script_console.read` — Read the console

The script, its output lines and every call's result, as data. (View "Script console": Drive the app with a few lines: one capability call per line, results below; the Python bridge does the same from a notebook.)

*read-only*

#### `view.plugins.list` — List the plugins

Re-read the plugins folder (<settings>/plugins/<id>/plugin.json) and list every plugin with its actions and scopes. (View "Plugins": Programs that add actions to the app: each runs in a sandbox and talks to the app through its capabilities, with the scopes its manifest asks for.)

*read-only*

#### `view.plugins.run` — Run a plugin

Run one action of a plugin: the plugin's program starts in a sandbox (macOS: no network, writes only in its folder) and calls the app's capabilities over JSON lines, limited to its manifest's scopes; the call waits for its answer. (View "Plugins": Programs that add actions to the app: each runs in a sandbox and talks to the app through its capabilities, with the scopes its manifest asks for.)

*long-running (a job with progress)*

| argument | type | required | description |
|---|---|---|---|
| `plugin` | string | yes | Plugin id. |
| `action` | string |  | Action name (default: its first). |
| `args` | string |  | Arguments for the plugin as a JSON object string. |

#### `view.plugins.example` — Add the example plugin

Write the example plugin (model-summary, Python) into the plugins folder if it is not there. (View "Plugins": Programs that add actions to the app: each runs in a sandbox and talks to the app through its capabilities, with the scopes its manifest asks for.)

#### `view.plugins.read` — Read the plugins

Plugins, the running one, its log and its last answer, as data. (View "Plugins": Programs that add actions to the app: each runs in a sandbox and talks to the app through its capabilities, with the scopes its manifest asks for.)

*read-only*

#### `view.annotations.add` — Add a note

Attach a note, highlight or pin to a tensor, layer, head, token, recording frame or result of the open model. Without target, the first thing selected (tensor, layer, head, token, result, then the newest recording's frame); with target but no key, that kind of thing as selected. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

| argument | type | required | description |
|---|---|---|---|
| `target` | one of `tensor`, `layer`, `head`, `token`, `frame`, `result` |  | What it is attached to. |
| `key` | string |  | Which one: tensor name; layer number; layer.head (12.3); token position; recording_id#frame; result kind/id. |
| `kind` | one of `note`, `highlight`, `pin` |  | note (default), highlight or pin. |
| `text` | string |  | The note (a highlight may have none). |
| `color` | one of `yellow`, `green`, `blue`, `red`, `purple` |  | Highlight colour (default yellow). |
| `about` | string |  | Extra words about the target (token text, recording title). |
| `model` | path |  | Model the note is for (default: the open model). |

#### `view.annotations.edit` — Change a note

Change a note's text, kind or colour. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Note id (n1, n2…). |
| `text` | string |  | New text. |
| `kind` | one of `note`, `highlight`, `pin` |  | New kind. |
| `color` | one of `yellow`, `green`, `blue`, `red`, `purple` |  | New colour. |

#### `view.annotations.remove` — Remove a note

Remove a note for good (it is kept nowhere else). (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Note id. |

#### `view.annotations.search` — Search the notes

Notes whose text, target or kind contain every word of the query (any case), on the open model or on every model. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `query` | string |  | Words to find (empty lists all). |
| `all` | boolean |  | Every model, not just the open one. |

#### `view.annotations.on` — Notes on a target

The notes on one target (or on what is selected now when no target is given). (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `target` | one of `tensor`, `layer`, `head`, `token`, `frame`, `result` |  | Target kind. |
| `key` | string |  | Which one. |

#### `view.annotations.export` — Export the notes

Write the open model's notes as Markdown (a model-card section, "## Annotations"), JSON or HTML; they are also a section of the Trust report. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `format` | one of `markdown`, `json`, `html` |  | markdown (default), json or html. |
| `output` | path |  | File to write (default: <settings>/exports/<model>-annotations.<ext>). |

#### `view.annotations.session_save` — Save the session

Save the whole working session under a name: the open model, the comparison model, the models running beside it, the view, the selection and input with the clock, the assistant panel, and links to this model's recordings and notes. A session of the same name is replaced. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*writes a file*

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Session name. |

#### `view.annotations.session_restore` — Restore a session

Open a saved session: its models open, then its view comes back with its selection, input and clock. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

| argument | type | required | description |
|---|---|---|---|
| `name` | string | yes | Session name (or a session .json path). |

#### `view.annotations.session_list` — List the sessions

Saved sessions, newest first. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*read-only*

#### `view.annotations.read` — Read the notes

The notes, the notes on the selection and the saved sessions, as data. (View "Annotations": Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear.)

*read-only*

#### `view.algorithms.select` — Choose an algorithm

Show an algorithm by id, name or alias (bubble-sort, Dijkstra, KMP, SHA-256…). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string | yes | Algorithm id, name or alias. |

#### `view.algorithms.search` — Search the algorithms

List the algorithms whose names, family, problem or description contain every word of the query, optionally in one family. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `query` | string |  | Words to find (empty lists all). |
| `family` | one of `sorting`, `searching`, `selection`, `graphs`, `strings`, `dynamic programming`, `greedy`, `divide and conquer`, `geometry`, `number theory`, `cryptography`, `compression`, `coding theory`, `numerical`, `signal processing`, `optimisation`, `probability and statistics`, `machine learning`, `data structures`, `automata and parsing`, `scheduling`, `distributed`, `simulation`, `bioinformatics`, `game search`, `satisfiability`, `constraint solving`, `planning`, `quantum`, `streaming and sketching`, `online algorithms`, `approximation`, `computer graphics`, `image processing`, `computational linguistics`, `databases`, `operating systems`, `networking`, `concurrency`, `computational finance`, `robotics`, `control`, `user`, `other` |  | Only this family. |
| `limit` | number |  | At most this many (default 50). |

#### `view.algorithms.family` — Filter by family

Show only one family in the list (empty: all). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `family` | one of `sorting`, `searching`, `selection`, `graphs`, `strings`, `dynamic programming`, `greedy`, `divide and conquer`, `geometry`, `number theory`, `cryptography`, `compression`, `coding theory`, `numerical`, `signal processing`, `optimisation`, `probability and statistics`, `machine learning`, `data structures`, `automata and parsing`, `scheduling`, `distributed`, `simulation`, `bioinformatics`, `game search`, `satisfiability`, `constraint solving`, `planning`, `quantum`, `streaming and sketching`, `online algorithms`, `approximation`, `computer graphics`, `image processing`, `computational linguistics`, `databases`, `operating systems`, `networking`, `concurrency`, `computational finance`, `robotics`, `control`, `user`, `other` |  | Family. |

#### `view.algorithms.input` — Set the input

Set the selected algorithm's input: a generator (random, sorted, reversed, few unique, nearly sorted, adversarial) with a size and seed, a typed line (numbers; text | pattern; edges 0-1:4, 1-2:3; points 1,2; 3,4; matrix rows 4 1; 1 3), or an input object {nums, text, pattern, words, graph {n, edges [[u, v, w]], directed}, points, labels, matrix, rhs, target, k, params}. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `generator` | one of `random`, `sorted`, `reversed`, `few unique`, `nearly sorted`, `adversarial` |  | Input generator. |
| `size` | number |  | Items (1–100000). |
| `seed` | number |  | Random seed. |
| `typed` | string |  | A typed input line. |
| `input` | JSON |  | An input object. |
| `params` | JSON |  | Parameter values {name: number}. |

#### `view.algorithms.run` — Run the algorithm

Run the selected algorithm (optionally another one by id) on the current input; the trace is kept for replay and the counters are returned. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Algorithm (default: the selected one). |
| `play` | boolean |  | Animate the steps (default true). |
| `trace` | boolean |  | Return every kept step (frames and counters), not just the summary. |

#### `view.algorithms.step` — Go to a step

Move the replay to a step of the trace (0 = the first; negative counts from the end). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `to` | number | yes | Step index. |

#### `view.algorithms.race` — Race the algorithms

Run every implemented algorithm of the same problem on the same input and rank them by counted operations. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

#### `view.algorithms.scaling` — Measure the growth

Run on generated inputs of growing size and fit c·f(n) to the operation counts (f from the stated time complexity). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Algorithm (default: the selected one). |
| `generator` | one of `random`, `sorted`, `reversed`, `few unique`, `nearly sorted`, `adversarial` |  | Input generator. |

#### `view.algorithms.tab` — Switch tab

Show a tab of the view. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `tab` | one of `run`, `race`, `math`, `3d`, `about` | yes | run, race, math, 3d or about. |

#### `view.algorithms.describe` — Describe the algorithm

The registry entry: names, family, problem, three levels of description, complexity, parameters, input, references, related algorithms, implementation. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Algorithm (default: the selected one). |
| `level` | number |  | Description level shown (0 plain, 1 how it works, 2 expert). |

#### `view.algorithms.add` — Add an algorithm

Add an algorithm as data to <settings>/algorithms/user.json: {id, name, family, problem, input, kind, time, space, about [plain, how, expert], refs, dsl (a step-language program over the array a), example {input, output}}. The program is parsed and its example checked before saving. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `entry` | JSON | yes | The algorithm as a JSON object. |

#### `view.algorithms.record` — Record the run

Save the current run's steps and counters as a recording (Recordings view: replay, export). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*writes a file*

#### `view.algorithms.table` — Count by family

Implemented and listed algorithms per family. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

#### `view.algorithms.rooms` — List the 3-D rooms

The walk-inside rooms of the connected 3-D world, one per data-structure kind, with algorithm counts and featured algorithms. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

#### `view.algorithms.term` — Open a glossary term

Show (or hide) the glossary card of a term the Math lesson links to. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `id` | string |  | Glossary term id (empty closes the card). |

#### `view.algorithms.page` — Page the list

Move the algorithm list (registry entries, then the bulk catalogue) to a page. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `to` | number |  | Page number from 0 (or use step). |
| `step` | number |  | Pages to move: −1 previous, 1 next. |

#### `view.algorithms.catalog` — Search the bulk catalogue

Page through the algorithms imported from .algocat files (names, aliases, family, problem; token-prefix search over millions of entries). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

*read-only*

| argument | type | required | description |
|---|---|---|---|
| `query` | string |  | Words to find (empty lists all). |
| `page` | number |  | Page number from 0. |
| `per_page` | number |  | Entries per page (default 50, at most 500). |

#### `view.algorithms.import` — Import a catalogue file

Copy an .algocat file (one algorithm per line: id, name, aliases, family, problem, time, space, refs, description, optional step-language body; tab-separated) into <settings>/algorithms and reload. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Path of the .algocat file. |

#### `view.algorithms.equations` — Show the running equations

The Equations style: what is being worked out now as formulas with the real numbers on screen, one card per operation. Choose the card (step: its number, id, next or back), the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. on=false returns to the picture. Returns every card with its formula and values. (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `on` | boolean |  | Show the equations (default) or the picture. |
| `step` | string |  | Card number from 1, card id, next or back. |
| `zoom` | one of `pipeline`, `step`, `number` |  | The camera. |
| `trace` | integer |  | Index of the result to trace back. |
| `playing` | boolean |  | Play or pause. |
| `speed` | number |  | 0.5, 1, 2 or 4. |
| `part` | integer |  | Long networks: which part of the layers, from 0. |
| `unit` | integer |  | Which row, tree, unit or pair is worked out, where the view offers it. |
| `column` | integer |  | Datasets: which column. |

#### `view.algorithms.scene` — Edit the 3-D scene

The 3-D room of the selected algorithm's data structure at the current step (array bars, graph nodes and edges, grid walls to walk between, string blocks, matrix, plane, tree, bits panel). (View "Algorithms": Algorithms, not models: sorting, graphs, strings, geometry, numerical methods, cryptography and more, each run step by step on your input with a picture made for its data structure, live counters against the theoretical curve, races, the equations, and a room to walk through in 3-D.)

| argument | type | required | description |
|---|---|---|---|
| `op` | one of `select`, `isolate`, `hide`, `show_all`, `pin`, `colour`, `undo`, `redo`, `walk`, `orbit`, `reset`, `spin`, `stats`, `where`, `find`, `focus`, `focus_mode`, `labels`, `step_in`, `step_out`, `back`, `view_save`, `view_go` | yes | What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board). |
| `rule` | string |  | Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=. |
| `id` | string |  | One part's id. |
| `mode` | one of `isolate`, `dim`, `all`, `hover`, `off` |  | focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off. |
| `legend` | boolean |  | labels: show the room legend. |
| `add` | boolean |  | select: add to the selection. |
| `by` | string |  | colour: scene, kind, value or layer. |
| `yaw` | number |  | orbit. |
| `pitch` | number |  | orbit. |
| `dist` | number |  | orbit distance. |
| `x` | number |  | walk. |
| `y` | number |  | walk. |
| `z` | number |  | walk. |
| `rate` | number |  | spin: radians per second (0 stops). |
| `query` | string |  | find: text in a part's label, id or details. |
| `name` | string |  | view_save / view_go: viewpoint name. |

#### `view.model_zoo.scan` — Find the models on this computer

List every model on this computer: the Hugging Face cache, Ollama's library, LM Studio's folders, ~/models, ~/Downloads and added folders. Reads directory listings, and the first and last 64 KB of each model's largest file to find copies. Results arrive as they are found. (View "Model zoo": Every model already on this computer, with its format, size and copies.)

*long-running (a job with progress)*

#### `view.model_zoo.add_folder` — Add a folder to the zoo

Also look in this folder (then scan again). (View "Model zoo": Every model already on this computer, with its format, size and copies.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Folder to add. |

#### `view.model_zoo.open` — Open a model from the zoo

Open one of the listed models in ModelDive. (View "Model zoo": Every model already on this computer, with its format, size and copies.)

| argument | type | required | description |
|---|---|---|---|
| `path` | path | yes | Path from the zoo's entries. |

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

The app's name, version, maker and website, as the About page shows them. (View "About": What ModelDive is, its version, and who makes it.)

*read-only*

