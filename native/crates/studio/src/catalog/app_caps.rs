//! App-level capabilities: the model, views, Workspace, history, jobs, results, snapshots,
//! settings, the Hub and tensors. Each is listed once (`specs`) and carried out on the owner
//! thread (`call`).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::owner::Outcome;
use super::pending::{JobWait, OpenWait};
use super::spec::{array_of, object, t, ActionSpec};
use super::{CallError, Capability, Value, ViewInfo, VERSION};
use crate::{Opened, Studio};
use modeldive_core::remote::kaggle;

struct App {
    spec: ActionSpec,
    needs_model: bool,
    open_world: bool,
    writes: bool,
}

fn app(spec: ActionSpec) -> App {
    App { spec, needs_model: false, open_world: false, writes: false }
}
fn model(spec: ActionSpec) -> App {
    App { spec, needs_model: true, open_world: false, writes: false }
}

const SETTINGS_KEYS: &[&str] = &["appearance", "threads", "temperature", "max_tokens", "live_pace", "live_guesses", "record_fps", "record_scale", "record_folder", "assistant_tools", "assistant_sees_view", "recent_limit", "language", "western_digits", "hub_cache_mb", "api_enabled", "api_port"];

fn specs(views: &[ViewInfo]) -> Vec<App> {
    let _ = views;
    let ws_fields = |a: ActionSpec| {
        a.int("layer", "Layer, from 0.").range(0.0, 1.0e6).int("head", "Head, from 0.").range(0.0, 1.0e6).int("unit", "Unit (neuron, channel, node), from 0.").range(0.0, 1.0e9).int("token", "Token position, from 0.").range(0.0, 1.0e7).str("tensor", "Tensor name.").str("prompt", "The prompt every view shares.").path("file", "An input file (picture, audio, CSV) the views share.").str("dataset", "Dataset path or id.").int("row", "Dataset row.").range(0.0, 1.0e12)
    };
    let model_out = object(&[("name", t("string", "Model name.")), ("path", t("string", "Where it was opened from.")), ("kind", t("string", "What runs it (slug).")), ("summary", t("object", "Architecture, sizes, format, quantisation…"))]);
    vec![
        app(ActionSpec::new("app.info", "About the app", "What is running: app version, the catalog version, whether a model is open and which, whether this is the window or a headless server.").read_only()),
        app(ActionSpec::new("app.sleep", "Wait (test job)", "A job that only waits, reporting progress every 50 ms: for checking a client's progress display and cancellation.").int("ms", "How long (default 2000).").range(1.0, 600000.0).long().read_only()),
        app(ActionSpec::new("model.open", "Open a model", "Open a model: a file or folder (any format the app reads: safetensors, GGUF, ONNX, PyTorch, TF, Core ML…), an archive (zip, tar…, with an optional member inside it), or a Hugging Face model as hf://owner/repo[@rev][/file] (weights stay remote). The open model is what every view and runner works on; it replaces the one open now.")
            .path("path", "File, folder, archive, or hf:// spec.").req().str("member", "Inside an archive: the member (path in the archive) to open.").long().returns("model", model_out.clone())),
        app(ActionSpec::new("model.recent", "Recently opened models", "The models opened lately on this computer, newest first: index, name, what kind of model it is and whether the file is still there; and the examples that come with the app, one per kind.").read_only()),
        app(ActionSpec::new("model.example", "Open an example model", "Open one of the small models that come with the app (no download), one per kind of model; model.recent lists them.").choice("name", "Which example.", EXAMPLE_IDS).req().long().returns("model", model_out.clone())),
        app(ActionSpec::new("model.reopen", "Open a recent model again", "Open one of the models in model.recent by its index. Only models already opened on this computer can be named this way.").int("index", "Its index in model.recent, from 0.").req().range(0.0, 1000.0).long().returns("model", model_out.clone())),
        model(ActionSpec::new("model.close", "Close the model", "Close the open model (nothing is open afterwards).")),
        model(ActionSpec::new("model.current", "The open model", "The open model's overview: name, path, what runs it, and the summary (architecture, parameter count, layers, heads, vocabulary, file format, quantisation).").read_only().returns("summary", t("object", ""))),
        model(ActionSpec::new("model.config", "Model config", "The open model's configuration (config.json or the format's metadata).").read_only()),
        model(ActionSpec::new("model.family", "Model family", "Which model family the open model belongs to (Llama, Qwen, BERT, ViT, Stable Diffusion…), with the evidence for and against.").read_only()),
        model(ActionSpec::new("model.hardware", "Hardware estimate", "Memory the open model needs: weights, what running it adds (KV cache, activations), what a model job needs free now, and this computer's memory.").read_only()),
        app(ActionSpec::new("views.list", "List views", "The app's views: name, section, hint, whether each applies to the open model, and its actions (capability names).").bool("all", "Include views that do not apply to the open model.").read_only()),
        app(ActionSpec::new("views.current", "Current view", "Which view is showing, with what it shows (its context).").read_only()),
        app(ActionSpec::new("views.explain", "Explain a screen", "Explain a view for a newcomer, a student or an expert, from the view's own description, what it shows now (its context) and the glossary words in them; also lists what can be done there. Default view: the current one (or, from Explain this screen, the one shown before it).").str("view", "View name, e.g. Attention.").choice("audience", "Who it is for (default newcomer).", &crate::views::creative4::AUDIENCE_KEYS).read_only()),
        model(ActionSpec::new("views.context", "Read a view", "What a view is showing, in words (context) and as numbers (data: its whole last result), without switching to it.").str("view", "View name, e.g. Attention, Logit lens, Tensors.").req().read_only()),
        app(ActionSpec::new("views.keep", "Keep a view's result", "Store what a view measured last among the kept results (results.list), so it can be compared with a later run of the same view (results.compare). Run the view, keep it, change something, run and keep again, then compare the two ids.").str("view", "View name, e.g. What-if lab, Perplexity.").req().returns("id", t("string", "The record's id."))),
        app(ActionSpec::new("views.scene", "A view's 3-D scene", "The 3-D scene a view would show (nodes and edges, as the headset gets them), without switching to it.").str("view", "View name, e.g. Algorithms, Datasets 3-D, Bioinformatics.").req().read_only()),
        app(ws_fields(ActionSpec::new("views.open", "Open a view", "Switch to a view and carry a selection there (the app's hand-off, 'Open in…'): the fields are written into the Workspace; run starts the view's work at once.").str("view", "View name.").req()).str("term", "A glossary term id (Tutorial).").bool("run", "Start the view's work at once.")),
        app(ActionSpec::new("history.back", "Back", "Go back to the previous view and selection (⌘[).")),
        app(ActionSpec::new("history.forward", "Forward", "Go forward again (⌘]).")),
        app(ActionSpec::new("workspace.get", "Read the Workspace", "The shared selection every view uses: layer, head, unit, token, tensor, prompt, input file, dataset and row, last result.").read_only()),
        app(ws_fields(ActionSpec::new("workspace.set", "Set the Workspace", "Change the shared selection (only the fields given). Views follow it: layer 3 here is layer 3 in Attention, Heads, Logit lens…"))),
        app(ActionSpec::new("jobs.list", "List jobs", "Background work: the app's jobs (model loading, runs, benchmarks) with progress, and the API's tasks.").read_only()),
        app(ActionSpec::new("jobs.get", "Read a job", "One API task: status, progress, message, and its result once done.").str("id", "Task id (t12) or app job id.").req().read_only()),
        app(ActionSpec::new("jobs.cancel", "Cancel a job", "Cancel an API task (t12) or an app job by id; a running model job stops at its next check.").str("id", "Task id (t12) or app job id.").req()),
        app(ActionSpec::new("results.list", "List results", "Stored runs (benchmarks, generations, perplexity, …), newest first.").str("kind", "Only this kind (benchmark, generation, perplexity…).").int("limit", "How many (default 50).").range(1.0, 1000.0).read_only().returns("results", array_of(t("object", "A record: kind, id, model, when, title, metrics, detail."), ""))),
        app(ActionSpec::new("results.get", "Read a result", "One stored run by id.").str("id", "The record id.").req().read_only()),
        app(ActionSpec::new("results.compare", "Compare results", "Line up the metrics two stored runs share: both values and the change.").str("a", "First record id.").req().str("b", "Second record id.").req().read_only()),
        App {
            spec: ActionSpec::new("snapshot.view", "Snapshot a view", "A picture (PNG) of any view as the app draws it, at a size, theme and language you choose; optionally saved to a file. The current view is restored afterwards.")
                .str("view", "View name (default: the current one).").int("width", "Width in points (default 1280).").range(320.0, 3840.0).int("height", "Height in points (default 800).").range(240.0, 2400.0).int("scale", "Pixels per point, 1 or 2 (default 1).").range(1.0, 2.0)
                .choice("theme", "Light or dark (default: the app's).", &["light", "dark"]).str("language", "Interface language code (en, ar, fr, ja…); default the app's.").int("settle_ms", "Wait up to this long for the view's work to finish first (default 0; in the window a busy view makes the call a task that waits for it). The result says settled, or status still_running with the running job ids.").range(0.0, 600000.0)
                .path("save_to", "Also write the PNG here (absolute path).").bool("overwrite", "Replace an existing file at save_to.").read_only()
                .returns("image", t("string", "The PNG, base64 (MCP: an image content block; HTTP: GET /v1/snapshot/{view}.png gives raw bytes).")),
            needs_model: false,
            open_world: false,
            writes: false,
        },
        app(ActionSpec::new("assistant.open", "Open the assistant", "Show or hide the window's assistant panel; optionally put a question in its input (editable), attach the current view's context (what its \"Ask AI\" button does), and send it.")
            .bool("open", "Show (default) or hide the panel.").str("question", "A question to put in the input.").path("image", "Path to a local picture (PNG, JPEG, GIF, BMP or WebP) to attach.").bool("clear_images", "Remove pending attached pictures.").bool("about_view", "Attach the current view's context, as the view header's Ask AI does.").bool("send", "Send the question at once.").bool("stop", "Stop the answer being written, as the panel's Stop button does.").choice("confirm", "Answer the assistant's held tool calls (those that write files, use the network or change settings), as its Allow / Always / Deny buttons do.", &["allow", "always", "deny"])),
        app(ActionSpec::new("assistant.state", "Assistant state", "The assistant panel as the user sees it: open or not, its button's state (Closed, Open, Thinking, NeedsSetup), provider and model, suggested questions, the input and attachment, and the conversation with each tool call as a step.").read_only()),
        app(ActionSpec::new("learn.why", "The idea behind a view", "The idea a view rests on, as a short animated lesson (softmax, attention, gradient descent…). Without idea: the list. With one: opens it. From zero: the view Start here.").str("view", "View name (default: the current one).").str("idea", "Id of the idea to open, from the list.")),
        app(ActionSpec::new("learn.progress", "Progress in the course", "The lessons of Start here that are done and where the reader stopped. finished marks lessons as done (never undone here), at keeps the place. The window and the headset share it.").str("finished", "Lesson ids, separated by commas.").str("at", "Where the reader is: lesson id, a colon and the step from 0.").str("project", "Begin or go on with a guided project: its id. The answer lists every project with its step.")),
        app(ActionSpec::new("learn.equations", "The running equations as a picture", "What the current view is calculating, as formulas with the run's real numbers: the card on stage as a PNG (base64), its number and how many there are. step chooses another card. For the headset; in the window use the view's own equations action.").str("step", "Card number from 1, id, next or back.").bool("on", "Switch the view to its Equations first.").num("at", "The moment of the card's animation, 0 to 1 (default: where the window is).").range(0.0, 1.0)),
        App { spec: ActionSpec::new("learn.ask", "Ask the assistant about what is shown", "Put a question to the window's assistant, with what the current view shows attached, and send it. For the headset, where one asks from inside; read the answer with assistant.state. What the assistant wants to change or write is still asked about in the window.").str("question", "The question.").req().str("seen", "What the person is looking at, in words (a part and its description)."), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("models.start", "Start a ready model", "Open one of the models of the ready catalogue (models.ready) with its example, read over the network from Hugging Face. Any other model: models.use.").str("repo", "owner/name, as models.ready lists it.").req().long(), needs_model: false, open_world: true, writes: false },
        app(ActionSpec::new("app.film", "Play the introduction film", "Play the narrated film that shows what ModelDive is, over the whole window (Escape ends it).")),
        app(ActionSpec::new("app.tour", "Take the tour", "Start the guided tour of the window; with page=true act out the most important things to do on the page in front (what a page shows by itself the first time it is opened); or with setup=true the first-run setup (goal, language, look, and connecting an AI tool or key for the assistant).").bool("page", "Show what can be done on the page in front instead of the tour.").bool("setup", "Open the setup instead of the tour.")),
        app(ActionSpec::new("app.theme", "Light or dark", "The app's theme: the choice (system, light or dark), the theme shown now, and its main colours. Pass appearance to change it; the window switches at once and the choice is kept.")
            .choice("appearance", "system, light or dark (leave out to only read).", &["system", "light", "dark"])),
        app(ActionSpec::new("settings.get", "Read settings", "The app's settings (appearance, threads, sampling defaults, language, API server…). Keys and tokens are never included.").read_only()),
        app(ActionSpec::new("settings.set", "Change a setting", "Change one setting (not keys or tokens). Keys: appearance (0 system, 1 light, 2 dark), threads, temperature, max_tokens, live_pace, live_guesses, record_fps, record_scale, record_folder, assistant_tools, assistant_sees_view, recent_limit, language, western_digits, hub_cache_mb, api_enabled, api_port.")
            .choice("key", "The setting.", SETTINGS_KEYS).req().any("value", "Its new value.").req()),
        App { spec: ActionSpec::new("kaggle.search", "Search Kaggle", "Search Kaggle datasets, Kaggle Models (including the former TensorFlow Hub models) or competitions (competitions need the user's Kaggle credentials).").choice("kind", "What to search (default datasets).", &["datasets", "models", "competitions"]).str("query", "Words to search for.").choice("sort", "Order: datasets hottest/votes/updated/active/published; models hotness/downloadCount/voteCount/notebookCount/createTime.", &["hottest", "votes", "updated", "active", "published", "hotness", "downloadCount", "voteCount", "notebookCount", "createTime"]).choice("file_type", "Datasets: file type.", &kaggle::FILE_TYPES).choice("license", "Datasets: licence group.", &kaggle::LICENCES).int("max_size", "Datasets: largest size in bytes.").str("framework", "Models: a framework such as tensorFlow2, pyTorch, jax, keras, tfLite.").str("owner", "Models: an owner such as google.").long().read_only(), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("kaggle.info", "Kaggle page", "A Kaggle dataset (owner/slug, versions, licence, files with sizes), model (every framework and variation with its latest version and licence; with framework + variation also that version's files) or competition's data files. Accepts kaggle://… and kaggle.com links.").str("ref", "kaggle://datasets/owner/slug[@version], kaggle://models/owner/model[/framework/variation[/version]], kaggle://competitions/slug, or a kaggle.com link.").req().long().read_only(), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("kaggle.open", "Open from Kaggle", "Open a Kaggle model variation in the app (large files stay on Kaggle, read by range), or a dataset / competition's files in Datasets (or Datasets 3-D with view=3d); dataset files are downloaded into the app's cache first (resumable; tables over 32 MB as a preview of their first 32 MB).").str("ref", "kaggle://… or a kaggle.com link; a file after the slug opens only that file.").req().choice("view", "For datasets: datasets (default) or 3d.", &["datasets", "3d"]).long(), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("kaggle.download", "Keep a Kaggle copy", "Download a whole Kaggle dataset version, model variation version or competition's data into kagglehub's cache layout (~/.cache/kagglehub or $KAGGLEHUB_CACHE, with the .complete marker), resuming partial files. Returns the folder.").str("ref", "kaggle://… or a kaggle.com link.").req().long(), needs_model: false, open_world: true, writes: true },
        App { spec: ActionSpec::new("models.ready", "Ready models", "The ready catalogue: Hugging Face models checked to run in ModelDive, by what they are for (chat, translate, recognise a picture, read text aloud, predict from a table, proteins…). Use it first when the user does not know which model to pick; hub.search looks at all of Hugging Face. Gives repo, name, purpose, what it does, bytes, licence, whether this computer has the memory, whether it is downloaded, and whether Hugging Face can run it.").str("query", "Only those matching these words (name or purpose).").read_only(), needs_model: false, open_world: false, writes: false },
        App { spec: ActionSpec::new("models.use", "Use a model now", "Open a Hugging Face model and start it with an example on the page that suits it: here (read over the network, nothing saved as a download), or on Hugging Face's own service with hosted=true (needs a token, may cost money, and what is written goes to Hugging Face).").str("repo", "owner/name, for example from models.ready.").req().bool("hosted", "Hugging Face runs it (default false).").long(), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("models.download", "Download a model", "Download a whole Hugging Face model into the shared cache (~/.cache/huggingface/hub) so it opens without the internet. Tell the user the size first. It runs in the background (jobs.list shows it, jobs.cancel stops it, and starting it again goes on from where it stopped).").str("repo", "owner/name.").req(), needs_model: false, open_world: true, writes: true },
        App { spec: ActionSpec::new("hub.search", "Search the Hub", "Search Hugging Face models by words, optionally by task (pipeline tag) and library.").str("query", "Words to search for.").req().str("task", "Pipeline tag, e.g. text-generation.").str("library", "Library, e.g. transformers, gguf.").choice("sort", "Order.", &["downloads", "likes", "trendingScore", "lastModified"]).int("limit", "How many (default 20).").range(1.0, 100.0).long().read_only(), needs_model: false, open_world: true, writes: false },
        App { spec: ActionSpec::new("hub.info", "Hub repository", "A Hugging Face model repository: files with sizes, tags, library, licence, gated or not, downloads, likes.").str("repo", "owner/name.").req().str("revision", "Branch, tag or commit (default main).").long().read_only(), needs_model: false, open_world: true, writes: false },
        model(ActionSpec::new("tensors.list", "List tensors", "The open model's weight tensors: name, shape, storage type, element count.").str("filter", "Only names containing this.").int("offset", "Skip this many.").range(0.0, 1.0e7).int("limit", "How many (default 100).").range(1.0, 5000.0).read_only()),
        model(ActionSpec::new("tensors.stats", "Tensor statistics", "Statistics of one weight tensor: mean, standard deviation, min, max, zeros, norm, outliers, histogram.").str("name", "The tensor's name.").req().long().read_only()),
        model(ActionSpec::new("tensors.data", "Tensor values", "Values of one weight tensor (as 32-bit floats, dequantised), a range in its flattened order.").str("name", "The tensor's name.").req().int("start", "First element (default 0).").range(0.0, 1.0e15).int("count", "How many (default 64, at most 65536).").range(1.0, 65536.0).read_only()),
    ]
}

pub fn capabilities(views: &[ViewInfo]) -> Vec<Capability> {
    specs(views)
        .into_iter()
        .map(|a| Capability {
            name: a.spec.name.to_string(),
            version: VERSION,
            title: a.spec.label.to_string(),
            description: a.spec.description.to_string(),
            output: object(&a.spec.result),
            params: a.spec.params,
            long: a.spec.long,
            read_only: a.spec.read_only,
            open_world: a.open_world,
            writes: a.writes,
            needs_model: a.needs_model, model_optional: false,
            kinds: a.spec.kinds.to_vec(),
            view: None,
        })
        .collect()
}

pub fn model_json(m: &Opened) -> Json {
    obj! { "name" => m.name(), "path" => m.path.display().to_string(), "kind" => super::spec::kind_slug(m.kind), "kind_description" => m.kind_description.clone(), "summary" => m.summary.clone() }
}

fn s(args: &Json, k: &str) -> Option<String> {
    args.get(k).and_then(Json::as_str).map(String::from)
}
fn u(args: &Json, k: &str) -> Option<usize> {
    args.get(k).and_then(Json::as_f64).filter(|v| *v >= 0.0).map(|v| v as usize)
}

fn target_from(args: &Json, view: &str) -> crate::workspace::Target {
    crate::workspace::Target { view: view.to_string(), layer: u(args, "layer"), head: u(args, "head"), unit: u(args, "unit"), token: u(args, "token"), tensor: s(args, "tensor"), prompt: s(args, "prompt"), file: s(args, "file"), dataset: s(args, "dataset"), row: u(args, "row"), term: s(args, "term"), run: args.get("run").and_then(Json::as_bool).unwrap_or(false), action: None, about: None }
}

fn done(j: Json) -> Result<Outcome, CallError> {
    Ok(Outcome::Done(Value::json(j)))
}

fn the_model(st: &Studio) -> Result<&Opened, CallError> {
    st.ctx.model.as_ref().ok_or_else(|| CallError::new("no_model", "no model is open"))
}

pub fn call(st: &mut Studio, name: &str, args: &Json) -> Option<Result<Outcome, CallError>> {
    Some(match name {
        "app.info" => done(obj! {
            "app" => "ModelDive", "version" => env!("CARGO_PKG_VERSION"), "catalog_version" => VERSION, "mode" => if st.headless { "headless" } else { "window" },
            "model" => st.ctx.model.as_ref().map(model_json).unwrap_or(Json::Null), "view" => st.current(), "language" => crate::lang::code(),
            "theme" => if st.ctx.settings.appearance == 0 { if modeldive_ui::scene::shown_dark() { "dark" } else { "light" } } else if st.ctx.settings.appearance == 2 { "dark" } else { "light" },
        }),
        "app.sleep" => {
            let ms = u(args, "ms").unwrap_or(2000).clamp(1, 600_000) as u64;
            Ok(Outcome::Pending(Box::new(JobWait::plain("API: wait", move |p, sink| {
                let started = Instant::now();
                let mut n = 0;
                while started.elapsed() < Duration::from_millis(ms) {
                    if p.cancelled() {
                        return Err("cancelled".into());
                    }
                    let k = started.elapsed().as_secs_f32() * 1000.0 / ms as f32;
                    p.set(k.min(1.0), format!("{:.0} of {ms} ms", k * ms as f32));
                    if n % 10 == 0 {
                        if let Ok(mut s) = sink.lock() {
                            s.push(obj! { "type" => "partial", "elapsed_ms" => started.elapsed().as_millis() as u64 });
                        }
                    }
                    n += 1;
                    std::thread::sleep(Duration::from_millis(50.min(ms)));
                }
                Ok(Value::json(obj! { "slept_ms" => ms }))
            }))))
        }
        "model.open" => (|| {
            let path = s(args, "path").unwrap_or_default();
            let path = match s(args, "member") {
                Some(member) if !member.is_empty() => {
                    if member.contains('\0') {
                        return Err(CallError::bad("the member name is not valid"));
                    }
                    let rel = std::path::Path::new(&member);
                    if rel.components().any(|c| matches!(c, std::path::Component::RootDir | std::path::Component::Prefix(_) | std::path::Component::ParentDir)) {
                        return Err(CallError::bad("the member name must be a relative path inside the archive"));
                    }
                    let src = modeldive_core::open(std::path::Path::new(&path)).map_err(|e| CallError::failed(e.to_string()))?;
                    let folder = src.folder();
                    let inner = folder.join(rel);
                    if !inner.exists() {
                        return Err(CallError::new("not_found", format!("no member {member} in {path}")));
                    }
                    let folder_canon = folder.canonicalize().map_err(|e| CallError::failed(e.to_string()))?;
                    let inner_canon = inner.canonicalize().map_err(|e| CallError::failed(e.to_string()))?;
                    if !inner_canon.starts_with(&folder_canon) {
                        return Err(CallError::new("refused", "the member points outside the archive"));
                    }
                    let inner_str = inner_canon.to_str().ok_or_else(|| CallError::bad("the member path is not valid UTF-8"))?;
                    super::util::readable(inner_str)?;
                    inner_canon.display().to_string()
                }
                _ => path,
            };
            st.ctx.notice = None;
            st.ctx.opening = Some(crate::open(PathBuf::from(&path)));
            Ok(Outcome::Pending(Box::new(OpenWait { path })))
        })(),
        "model.recent" => {
            let list = st.ctx.recent.iter().enumerate().filter(|(_, p)| crate::examples::of(p).is_none()).map(|(i, p)| {
                let path = std::path::Path::new(p);
                let name = path.file_name().map_or_else(|| p.clone(), |n| n.to_string_lossy().into_owned());
                let here = p.contains("://") || path.exists();
                let kind = if here && !p.contains("://") { model_kind(p) } else { String::new() };
                obj! { "index" => i, "name" => name, "kind" => kind, "here" => here }
            });
            let now = st.ctx.model.as_ref().map(|m| m.path.display().to_string()).unwrap_or_default();
            let on = crate::examples::of(&now).map(|e| e.id);
            let examples = crate::examples::EXAMPLES.iter().map(|e| obj! { "id" => e.id, "name" => e.name, "kind" => crate::lang::tr_dyn(e.kind), "about" => crate::lang::tr_dyn(e.about), "open" => on == Some(e.id) });
            done(obj! { "models" => Json::Array(list.collect()), "examples" => Json::Array(examples.collect()), "open" => now })
        }
        "model.reopen" => {
            let i = args.get("index").and_then(Json::as_i64).unwrap_or(-1);
            match usize::try_from(i).ok().and_then(|i| st.ctx.recent.get(i).cloned()) {
                Some(path) => {
                    st.ctx.notice = None;
                    st.ctx.opening = Some(crate::open(PathBuf::from(&path)));
                    Ok(Outcome::Pending(Box::new(OpenWait { path })))
                }
                None => Err(CallError::new("not_found", "no recent model with that index; see model.recent")),
            }
        }
        "model.example" => (|| {
            let e = crate::examples::find(args.get("name").and_then(Json::as_str).unwrap_or("")).ok_or_else(|| CallError::new("not_found", "no example with that name; see model.recent"))?;
            let path = crate::examples::ensure(e).map_err(CallError::failed)?;
            st.ctx.notice = None;
            st.ctx.opening = Some(crate::open(path.clone()));
            Ok(Outcome::Pending(Box::new(OpenWait { path: path.display().to_string() })))
        })(),
        "model.close" => {
            st.close_model();
            done(obj! { "closed" => true })
        }
        "model.current" => the_model(st).map(|m| Outcome::Done(Value::json(model_json(m)))),
        "model.config" => the_model(st).map(|m| Outcome::Done(Value::json(obj! { "config" => m.source.config(), "metadata" => m.source.metadata() }))),
        "model.family" => the_model(st).map(|m| Outcome::Done(Value::json(m.family.to_json()))),
        "model.hardware" => the_model(st).map(|m| {
            let rows: Vec<Json> = crate::views::hardware::run_memory_rows(m.kind, m.contrastive, &m.summary).into_iter().map(|(k, v)| obj! { "what" => k, "size" => v }).collect();
            Outcome::Done(Value::json(obj! {
                "weights_bytes" => m.summary.get("bytes").cloned().unwrap_or(Json::Null), "running_adds" => Json::Array(rows), "job_needs_free_bytes" => crate::views::hardware::job_need(m),
                "memory_installed" => modeldive_ui::sys::memory_installed().map(Json::from).unwrap_or(Json::Null), "memory_available" => modeldive_ui::sys::memory_available().map(Json::from).unwrap_or(Json::Null),
            }))
        }),
        "views.list" => {
            let all = args.get("all").and_then(Json::as_bool).unwrap_or(false);
            let here = &st.ctx.views_here;
            let open = st.ctx.model.is_some();
            let list: Vec<Json> = st
                .views
                .iter()
                .filter(|v| all || !open || here.contains(&v.name()))
                .map(|v| obj! { "name" => v.name(), "section" => v.section().title(), "hint" => v.hint(), "applies" => !open || here.contains(&v.name()), "actions" => Json::Array(v.actions().iter().map(|a| Json::from(format!("view.{}.{}", super::slug(v.name()), a.name))).collect()) })
                .collect();
            done(obj! { "current" => st.current(), "views" => Json::Array(list) })
        }
        "views.current" => done(obj! { "view" => st.current(), "context" => st.view_context(st.current()) }),
        "views.explain" => {
            let here = st.current();
            let has_model = st.ctx.model.is_some();
            let v = s(args, "view").unwrap_or_else(|| {
                if here == "Explain this screen" {
                    st.history
                        .last()
                        .map(|t| t.view.as_str())
                        .filter(|&vn| {
                            vn != here
                                && st.views.iter().any(|x| x.name() == vn && (has_model || x.works_without_model()))
                        })
                        .map(String::from)
                        .unwrap_or_else(|| if has_model { "Overview".into() } else { "Tutorial".into() })
                } else {
                    here.to_string()
                }
            });
            let audience = s(args, "audience").and_then(|a| crate::views::creative4::AUDIENCE_KEYS.iter().position(|k| a.eq_ignore_ascii_case(k))).unwrap_or(0);
            match st.views.iter().find(|x| x.name().eq_ignore_ascii_case(&v)) {
                Some(view) => done(crate::views::creative4::explain(view.as_ref(), &view.context(&st.ctx), audience).to_json()),
                None => Err(CallError::new("not_found", format!("no view named {v}"))),
            }
        }
        "views.context" => {
            let v = s(args, "view").unwrap_or_default();
            match st.views.iter().find(|x| x.name().eq_ignore_ascii_case(&v)) {
                Some(view) => done(obj! { "view" => view.name(), "context" => view.context(&st.ctx), "data" => view.data(&st.ctx) }),
                None => Err(CallError::new("not_found", format!("no view named {v}"))),
            }
        }
        "views.keep" => {
            let v = s(args, "view").unwrap_or_default();
            let Some(name) = st.views.iter().map(|x| x.name()).find(|x| x.eq_ignore_ascii_case(&v)) else { return Some(Err(CallError::new("not_found", format!("no view named {v}")))) };
            match crate::components::results::keep(st, name) {
                Some(id) => done(obj! { "id" => id, "view" => name }),
                None => Err(CallError::new("nothing_yet", format!("{name} has measured nothing yet, or the results file could not be written"))),
            }
        }
        "views.scene" => {
            let want = s(args, "view").unwrap_or_default();
            let Some(i) = st.views.iter().position(|v| v.name().eq_ignore_ascii_case(&want)) else {
                return Some(Err(CallError::new("not_found", format!("no view named {want}"))));
            };
            if st.views[i].scene(&st.ctx).is_none() && st.views[i].name() == "Algorithms" {
                // Nothing has run there yet: run the chosen algorithm on its own input.
                let _ = st.views[i].act(&mut st.ctx, "run", &obj! { "play" => false });
            }
            let scene = st.views[i].scene(&st.ctx).map(|x| x.to_json()).unwrap_or(Json::Null);
            done(obj! { "view" => st.views[i].name(), "scene" => scene })
        }
        "views.open" => {
            let v = s(args, "view").unwrap_or_default();
            match st.views.iter().find(|x| x.name().eq_ignore_ascii_case(&v)).map(|x| x.name()) {
                Some(name) => {
                    st.go(target_from(args, name));
                    done(obj! { "view" => st.current(), "workspace" => st.ctx.ws.to_json() })
                }
                None => Err(CallError::new("not_found", format!("no view named {v}"))),
            }
        }
        "history.back" => {
            let moved = st.back();
            done(obj! { "moved" => moved, "view" => st.current() })
        }
        "history.forward" => {
            let moved = st.forward();
            done(obj! { "moved" => moved, "view" => st.current() })
        }
        "workspace.get" => done(st.ctx.ws.to_json()),
        "workspace.set" => {
            let t = target_from(args, "");
            let ws = &mut st.ctx.ws;
            ws.layer = t.layer.or(ws.layer);
            ws.head = t.head.or(ws.head);
            ws.unit = t.unit.or(ws.unit);
            ws.token = t.token.or(ws.token);
            if t.tensor.is_some() {
                ws.tensor = t.tensor;
            }
            if let Some(p) = &t.prompt {
                ws.set_prompt(p);
            }
            if t.file.is_some() {
                ws.file = t.file;
            }
            if t.dataset.is_some() {
                ws.dataset = t.dataset;
            }
            ws.row = t.row.or(ws.row);
            done(ws.to_json())
        }
        "jobs.list" => {
            let caller = super::owner::current_context().and_then(|c| c.caller);
            let jobs: Vec<Json> = crate::jobs::active().iter().map(|a| obj! { "id" => a.id.to_string(), "label" => a.label.clone(), "progress" => a.fraction as f64, "message" => a.message.clone(), "seconds" => a.seconds }).collect();
            let tasks: Vec<Json> = st
                .ctx
                .api
                .clone()
                .map(|h| h.tasks.list().iter().rev().filter(|t| t.can_access(caller.as_ref())).map(|t| t.to_json()).collect())
                .unwrap_or_default();
            done(obj! { "jobs" => Json::Array(jobs), "tasks" => Json::Array(tasks) })
        }
        "jobs.get" => {
            let caller = super::owner::current_context().and_then(|c| c.caller);
            let id = s(args, "id").unwrap_or_default();
            let task = if id.starts_with('t') { super::tasks::parse_id(&id).and_then(|i| st.ctx.api.clone().and_then(|h| h.tasks.get(i))) } else { None };
            match task {
                Some(t) => {
                    if !t.can_access(caller.as_ref()) {
                        Err(CallError::new("forbidden", format!("task {id} belongs to another client")))
                    } else {
                        done(t.to_json())
                    }
                }
                None => match crate::jobs::active().into_iter().find(|a| a.id.to_string() == id) {
                    Some(a) => done(obj! { "id" => a.id.to_string(), "label" => a.label, "progress" => a.fraction as f64, "message" => a.message, "status" => "running" }),
                    None => Err(CallError::new("not_found", format!("no job {id}"))),
                },
            }
        }
        "jobs.cancel" => {
            let caller = super::owner::current_context().and_then(|c| c.caller);
            let id = s(args, "id").unwrap_or_default();
            if id.starts_with('t') {
                let parsed = super::tasks::parse_id(&id);
                let task = parsed.and_then(|i| st.ctx.api.clone().and_then(|h| h.tasks.get(i)));
                if let Some(t) = &task {
                    if !t.can_access(caller.as_ref()) {
                        return Some(Err(CallError::new("forbidden", format!("task {id} belongs to another client"))));
                    }
                }
                let ok = parsed.is_some_and(|i| st.ctx.api.clone().is_some_and(|h| h.tasks.cancel(i)));
                if ok {
                    done(obj! { "cancelled" => id })
                } else {
                    Err(CallError::new("not_found", format!("no running task {id}")))
                }
            } else {
                match id.parse::<u64>().ok().filter(|i| crate::jobs::active().iter().any(|a| a.id == *i)) {
                    Some(i) => {
                        crate::jobs::cancel(i);
                        done(obj! { "cancelled" => id })
                    }
                    None => Err(CallError::new("not_found", format!("no running job {id}"))),
                }
            }
        }
        "results.list" => {
            let mut all = crate::results::load(&s(args, "kind").unwrap_or_default());
            all.reverse();
            all.truncate(u(args, "limit").unwrap_or(50).clamp(1, 1000));
            done(obj! { "results" => Json::Array(all.iter().map(|r| r.to_json()).collect()) })
        }
        "results.get" => {
            let id = s(args, "id").unwrap_or_default();
            match crate::results::load("").into_iter().find(|r| r.id == id) {
                Some(r) => done(r.to_json()),
                None => Err(CallError::new("not_found", format!("no result {id}"))),
            }
        }
        "results.compare" => {
            let all = crate::results::load("");
            let find = |k: &str| s(args, k).and_then(|id| all.iter().find(|r| r.id == id).cloned()).ok_or_else(|| CallError::new("not_found", format!("no result {}", s(args, k).unwrap_or_default())));
            match (find("a"), find("b")) {
                (Ok(a), Ok(b)) => done(obj! { "a" => a.id.clone(), "b" => b.id.clone(), "metrics" => Json::Array(crate::results::compare(&a, &b).into_iter().map(|(k, x, y, d)| obj! { "name" => k, "a" => x, "b" => y, "change" => d }).collect()) }),
                (Err(e), _) | (_, Err(e)) => Err(e),
            }
        }
        "snapshot.view" => {
            // In the window a busy view is not waited for inside one frame: the call becomes a
            // task that takes the picture once the view settles (or the time is up).
            let want = u(args, "settle_ms").unwrap_or(0).min(600_000) as u64;
            let name = s(args, "view").unwrap_or_else(|| st.current().to_string());
            let busy = st.views.iter().find(|v| v.name().eq_ignore_ascii_case(&name)).is_some_and(|v| v.busy());
            if !st.headless && want > 0 && busy {
                Ok(Outcome::Pending(Box::new(SnapshotWait { args: args.clone(), view: name, until: Instant::now() + Duration::from_millis(want) })))
            } else {
                snapshot(st, args).map(Outcome::Done)
            }
        }
        "settings.get" => done(settings_json(&st.ctx.settings)),
        "assistant.open" => {
            if let Some(a) = s(args, "confirm") {
                if matches!(a.as_str(), "allow" | "always") {
                    let caller = super::owner::current_context().and_then(|c| c.caller);
                    let origin = super::owner::current_origin();
                    let external_origin = origin.starts_with("http") || origin.starts_with("mcp") || origin.starts_with("headset") || origin.starts_with("plugin:");
                    if caller.as_ref().is_some_and(|c| !c.trusted) || (caller.is_none() && external_origin) {
                        return Some(Err(CallError::new("forbidden", "external callers cannot approve assistant tool confirmations; confirm in the ModelDive window")));
                    }
                }
            }
            let open = args.get("open").and_then(Json::as_bool).unwrap_or(true);
            if open {
                st.show_assistant();
            } else {
                st.ctx.settings.assistant_open = false;
            }
            if open {
                if args.get("about_view").and_then(Json::as_bool).unwrap_or(false) {
                    st.ask_about_view();
                }
                if args.get("stop").and_then(Json::as_bool).unwrap_or(false) {
                    st.assistant.stop();
                }
                if let Some(a) = s(args, "confirm") {
                    let snap = st.snapshot();
                    st.assistant.confirm(&a, snap);
                }
                if args.get("clear_images").and_then(Json::as_bool).unwrap_or(false) {
                    st.assistant.clear_images();
                }
                if let Some(img) = s(args, "image") {
                    let p = match super::util::readable(&img) {
                        Ok(p) => p,
                        Err(e) => return Some(Err(e)),
                    };
                    if let Err(e) = st.assistant.attach_image(&p) {
                        return Some(Err(CallError::failed(e)));
                    }
                }
                if let Some(q) = s(args, "question") {
                    let attach = st.ctx.ask_draft.take().and_then(|d| d.1);
                    if args.get("send").and_then(Json::as_bool).unwrap_or(false) {
                        st.assistant_send(&q, attach);
                    } else {
                        st.ctx.ask_draft = Some((q, attach));
                    }
                }
            }
            done(st.assistant_state())
        }
        "assistant.state" => done(st.assistant_state()),
        "app.theme" => {
            if let Some(a) = s(args, "appearance") {
                let i = match a.as_str() { "light" => 1, "dark" => 2, "system" => 0, _ => return Some(Err(CallError::bad("appearance is system, light or dark"))) };
                if let Err(e) = set_setting(st, "appearance", &Json::from(i as f64)) {
                    return Some(Err(e));
                }
            }
            done(theme_json(st))
        }
        "settings.set" => set_setting(st, &s(args, "key").unwrap_or_default(), args.get("value").unwrap_or(&Json::Null)).map(|_| Outcome::Done(Value::json(settings_json(&st.ctx.settings)))),
        "kaggle.search" | "kaggle.info" | "kaggle.download" => {
            let (a, name) = (args.clone(), name.to_string());
            Ok(Outcome::Pending(Box::new(JobWait::plain("API: Kaggle", move |p, _| kaggle_call(&name, &a, p)))))
        }
        "kaggle.open" => (|| {
            let r = s(args, "ref").unwrap_or_default();
            let spec = kaggle::parse(&r).ok_or_else(|| CallError::bad("not a Kaggle reference (kaggle://… or a kaggle.com link)"))?;
            st.ctx.settings.kaggle_opened(&spec.uri());
            if spec.kind == kaggle::Kind::Model {
                st.ctx.notice = None;
                st.ctx.opening = Some(crate::open(PathBuf::from(spec.uri())));
                return Ok(Outcome::Pending(Box::new(OpenWait { path: spec.uri() })));
            }
            let three_d = s(args, "view").as_deref() == Some("3d");
            let job = crate::jobs::Job::spawn(move |p| kaggle::open_spec(&spec, &|k, f| p.set(k, f.to_string())).map_err(|e| crate::remote::explain(&e))).named("API: Kaggle");
            Ok(Outcome::Pending(Box::new(KaggleDataWait { job, three_d })))
        })(),
        "learn.why" => (|| {
            let view = s(args, "view").filter(|v| !v.is_empty()).unwrap_or_else(|| st.current().to_string());
            let Some(name) = st.views.iter().map(|v| v.name()).find(|n| n.eq_ignore_ascii_case(&view)) else {
                return Err(CallError::new("not_found", format!("no view called {view}")));
            };
            let behind = crate::components::why::behind(name);
            match s(args, "idea").filter(|i| !i.is_empty()) {
                None => Ok(Outcome::Done(Value::json(obj! { "view" => name, "ideas" => Json::Array(behind.iter().map(|i| Json::from(*i)).collect()), "all" => Json::Array(crate::foundations::IDS.iter().map(|i| Json::from(*i)).collect()) }))),
                Some(idea) if crate::views::course::find(&idea).is_some() => {
                    crate::foundations::request(&idea, crate::foundations::Evidence { view: name.into(), ..Default::default() });
                    Ok(Outcome::Done(Value::json(obj! { "opened" => idea })))
                }
                Some(idea) => Err(CallError::bad(format!("no idea called {idea}; call without one for the list"))),
            }
        })(),
        "learn.ask" => (|| {
            let question = s(args, "question").unwrap_or_default().trim().chars().take(600).collect::<String>();
            if question.is_empty() {
                return Err(CallError::bad("the question is empty"));
            }
            st.show_assistant();
            st.ask_about_view();
            let mut attach = st.ctx.ask_draft.take().and_then(|d| d.1);
            if let Some(seen) = s(args, "seen").filter(|t| !t.trim().is_empty()) {
                let seen = format!("Seen from inside a headset now: {}", seen.chars().take(1200).collect::<String>());
                attach = Some(match attach {
                    Some((title, text)) => (title, format!("{seen}\n\n{text}")),
                    None => (st.current().to_string(), seen),
                });
            }
            st.assistant_send(&question, attach);
            Ok(Outcome::Done(Value::json(st.assistant_state())))
        })(),
        "learn.progress" => {
            let finished = s(args, "finished").unwrap_or_default();
            done(crate::views::course::progress(&mut st.ctx.settings, &finished, s(args, "at").as_deref(), &s(args, "project").unwrap_or_default()))
        }
        "learn.equations" => (|| {
            let view = st.current();
            if s(args, "step").is_some() || args.get("on").and_then(Json::as_bool) == Some(true) {
                st.act(view, "equations", args);
            }
            let flow = &mut st.ctx.eq.flow;
            if flow.stages.is_empty() {
                return Ok(Outcome::Done(Value::json(obj! { "count" => 0 })));
            }
            let (w, h, k) = (820.0, 500.0, 1.2);
            let mut canvas = modeldive_ui::Canvas::new((w * k) as usize, (h * k) as usize, k);
            let (mut text, mut state, theme, input) = (modeldive_ui::Text::new(), modeldive_ui::UiState::default(), modeldive_ui::Theme::dark(), modeldive_ui::Input { mouse: (-100.0, -100.0), ..Default::default() });
            let at = flow.at();
            {
                let ui = &mut modeldive_ui::Ui { canvas: &mut canvas, text: &mut text, input: &input, theme: &theme, state: &mut state, blocked: None };
                let r = modeldive_ui::canvas::Rect::new(0.0, 0.0, w, h);
                ui.canvas.fill_rect(r, theme.page);
                flow.draw_still(ui, r.inset(12.0), view, args.get("at").and_then(Json::as_f64).map(|v| v as f32));
            }
            let png = modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h);
            done(obj! { "count" => flow.stages.len(), "step" => at + 1, "title" => flow.stages[at].title.clone(), "plain" => flow.stages[at].plain.clone(), "png" => modeldive_analysis::scan::base64(&png) })
        })(),
        "models.start" => (|| {
            let repo = s(args, "repo").unwrap_or_default();
            let Some(e) = crate::ready::find(&repo) else {
                return Err(CallError::new("not_found", "that model is not in the ready catalogue (models.ready)"));
            };
            st.ctx.notice = None;
            st.use_model(e.repo, false);
            Ok(Outcome::Pending(Box::new(OpenWait { path: format!("hf://{}", e.repo) })))
        })(),
        "app.film" => {
            crate::shell::film::request_play();
            done(obj! { "playing" => true })
        }
        "app.tour" => {
            let setup = args.get("setup").and_then(Json::as_bool).unwrap_or(false);
            let page = args.get("page").and_then(Json::as_bool).unwrap_or(false);
            if setup {
                crate::shell::onboarding::request_open()
            } else if page {
                crate::shell::guide::request()
            } else {
                crate::shell::tour::request_open()
            }
            done(obj! { "opened" => if setup { "setup" } else if page { "page" } else { "tour" } })
        }
        "models.ready" => {
            let ram = modeldive_ui::sys::memory_installed().unwrap_or(0);
            let kept = crate::shell::ready_page::kept_in(&modeldive_core::remote::local_copy::hub_cache());
            let rows = crate::ready::search(&s(args, "query").unwrap_or_default());
            Ok(Outcome::Done(Value::json(obj! { "models" => Json::Array(rows.into_iter().map(|(purpose, e)| obj! {
                "repo" => e.repo, "name" => e.name, "purpose" => purpose, "what" => e.what, "bytes" => e.bytes, "licence" => e.licence, "gated" => e.gated,
                "fits" => ram == 0 || e.bytes as f64 <= ram as f64 * 0.85, "downloaded" => kept.iter().any(|k| k.repo.eq_ignore_ascii_case(e.repo)), "hosted" => e.hosted.is_some(),
            }).collect()) })))
        }
        "models.use" | "models.download" => (|| {
            let repo = s(args, "repo").unwrap_or_default();
            let spec = modeldive_core::remote::hub::parse(&repo).filter(|p| p.path.is_none()).ok_or_else(|| CallError::bad("repo must be owner/name"))?;
            if name == "models.download" {
                st.hub.ready.start_download(&spec.repo, None);
                return Ok(Outcome::Done(Value::json(obj! { "downloading" => spec.repo })));
            }
            let hosted = args.get("hosted").and_then(Json::as_bool).unwrap_or(false);
            if hosted && modeldive_core::remote::token().is_none() {
                return Err(CallError::failed("running on Hugging Face needs a token: the user adds one on the page Models from Hugging Face"));
            }
            st.ctx.notice = None;
            st.use_model(&spec.repo, hosted);
            Ok(Outcome::Pending(Box::new(OpenWait { path: format!("hf://{}", spec.repo) })))
        })(),
        "hub.search" => {
            let a = args.clone();
            Ok(Outcome::Pending(Box::new(JobWait::plain("API: Hub search", move |_, _| {
                let hits = modeldive_core::remote::hub::search(&s(&a, "query").unwrap_or_default(), s(&a, "task").as_deref(), s(&a, "library").as_deref(), &s(&a, "sort").unwrap_or_else(|| "downloads".into()), u(&a, "limit").unwrap_or(20)).map_err(|e| crate::remote::explain(&e))?;
                Ok(Value::json(obj! { "models" => Json::Array(hits.iter().map(|h| obj! { "id" => h.id.clone(), "task" => h.pipeline_tag.clone(), "library" => h.library.clone(), "downloads" => h.downloads, "likes" => h.likes, "gated" => h.gated }).collect()) }))
            }))))
        }
        "hub.info" => {
            let a = args.clone();
            Ok(Outcome::Pending(Box::new(JobWait::plain("API: Hub info", move |_, _| {
                let info = modeldive_core::remote::hub::repo_info(&s(&a, "repo").unwrap_or_default(), &s(&a, "revision").unwrap_or_else(|| "main".into())).map_err(|e| crate::remote::explain(&e))?;
                Ok(Value::json(obj! {
                    "id" => info.id, "revision" => info.revision, "sha" => info.sha, "task" => info.pipeline_tag, "library" => info.library, "tags" => info.tags, "license" => info.license, "gated" => info.gated, "private" => info.private,
                    "downloads" => info.downloads, "likes" => info.likes, "files" => Json::Array(info.files.iter().map(|f| obj! { "path" => f.path.clone(), "size" => f.size }).collect()), "from_cache" => info.from_cache,
                }))
            }))))
        }
        "tensors.list" => the_model(st).map(|m| {
            let filter = s(args, "filter").unwrap_or_default();
            let all = m.source.tensors();
            let matching: Vec<&modeldive_core::TensorInfo> = all.iter().filter(|t| filter.is_empty() || t.name.contains(&filter)).collect();
            let list: Vec<Json> = matching.iter().skip(u(args, "offset").unwrap_or(0)).take(u(args, "limit").unwrap_or(100).clamp(1, 5000)).map(|t| obj! { "name" => t.name.clone(), "shape" => t.shape.clone(), "dtype" => t.dtype.clone(), "numel" => t.numel() }).collect();
            Outcome::Done(Value::json(obj! { "total" => all.len(), "matching" => matching.len(), "tensors" => Json::Array(list) }))
        }),
        "tensors.stats" => the_model(st).map(|m| {
            let (src, name) = (m.source.clone(), s(args, "name").unwrap_or_default());
            Outcome::Pending(Box::new(JobWait::plain("API: tensor statistics", move |_, _| modeldive_analysis::stats::analyze(src.as_ref(), &name).map(Value::json).map_err(|e| e.to_string()))))
        }),
        "tensors.data" => the_model(st).and_then(|m| {
            let name = s(args, "name").unwrap_or_default();
            let info = m.source.info(&name).map_err(|_| CallError::new("not_found", format!("no tensor {name}")))?;
            let numel = info.numel();
            let start = (args.get("start").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as u64).min(numel);
            let count = (u(args, "count").unwrap_or(64).clamp(1, 65536) as u64).min(numel - start);
            let values = m.source.read_range(&name, start, count).map_err(|e| CallError::failed(e.to_string()))?;
            let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
            let (lo, hi) = finite.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            let mean = finite.iter().map(|v| *v as f64).sum::<f64>() / finite.len().max(1) as f64;
            Ok(Outcome::Done(Value::json(obj! { "name" => name, "shape" => info.shape.clone(), "dtype" => info.dtype.clone(), "numel" => numel, "start" => start, "values" => values, "range_stats" => obj! { "min" => lo as f64, "max" => hi as f64, "mean" => mean, "non_finite" => count as usize - finite.len() } })))
        }),
        _ => return None,
    })
}

fn settings_json(s: &crate::settings::Settings) -> Json {
    let mut j = s.to_json();
    // Providers carry no keys in the JSON; say only whether the API server is on.
    j.insert("api_enabled", s.api_enabled);
    j.insert("api_port", s.api_port as i64);
    j
}

/// The theme as the API, the assistant and the headset page see it.
pub fn theme_json(st: &Studio) -> Json {
    let choice = st.ctx.settings.appearance;
    let dark = match choice { 1 => false, 2 => true, _ => modeldive_ui::scene::shown_dark() };
    let t = if dark { modeldive_ui::Theme::dark() } else { modeldive_ui::Theme::light() };
    let hex = |c: modeldive_ui::Color| format!("#{:02x}{:02x}{:02x}", (c.r * 255.0).round() as u8, (c.g * 255.0).round() as u8, (c.b * 255.0).round() as u8);
    obj! {
        "appearance" => ["system", "light", "dark"][choice.min(2)], "shown" => if dark { "dark" } else { "light" },
        "colors" => obj! { "page" => hex(t.page), "surface" => hex(t.surface), "ink" => hex(t.ink), "ink2" => hex(t.ink2), "muted" => hex(t.muted), "accent" => hex(t.series), "good" => hex(t.good), "warning" => hex(t.warning), "critical" => hex(t.critical),
            "stage" => hex(modeldive_ui::scene::palette(dark)[0]), "panel" => hex(modeldive_ui::scene::palette(dark)[1]) },
        "palette" => Json::Array(t.palette.iter().map(|&c| Json::from(hex(c))).collect()),
    }
}

fn set_setting(st: &mut Studio, key: &str, v: &Json) -> Result<(), CallError> {
    if super::scopes::ADMIN_SETTINGS_KEYS.contains(&key) {
        if let Some(caller) = super::owner::current_context().and_then(|c| c.caller) {
            if !caller.trusted && !caller.scopes.contains(&super::scopes::Scope::Admin) {
                return Err(CallError::new("forbidden", format!("changing setting \"{key}\" requires the admin scope")));
            }
        }
    }
    let s = &mut st.ctx.settings;
    let num = || v.as_f64().ok_or_else(|| CallError::bad(format!("{key} needs a number")));
    let flag = || v.as_bool().ok_or_else(|| CallError::bad(format!("{key} needs true or false")));
    match key {
        "appearance" => s.appearance = (num()? as usize).min(2),
        "threads" => s.threads = num()?.clamp(0.0, 512.0) as usize,
        "temperature" => s.temperature = num()?.clamp(0.0, 2.0) as f32,
        "max_tokens" => s.max_tokens = num()?.clamp(1.0, 32768.0) as usize,
        "live_pace" => s.live_pace = num()?.clamp(0.0, 6.0) as usize,
        "live_guesses" => s.live_guesses = num()?.clamp(0.0, 2.0) as usize,
        "record_fps" => s.record_fps = num()?.clamp(10.0, 60.0) as usize,
        "record_scale" => s.record_scale = num()?.clamp(0.0, 1.0) as usize,
        "record_folder" => s.record_folder = super::util::readable_dir(v.as_str().ok_or_else(|| CallError::bad("record_folder needs a folder path"))?)?.display().to_string(),
        "assistant_tools" => s.assistant_tools = flag()?,
        "assistant_sees_view" => s.assistant_sees_view = flag()?,
        "recent_limit" => s.recent_limit = num()?.clamp(1.0, 50.0) as usize,
        "language" => {
            let code = v.as_str().ok_or_else(|| CallError::bad("language needs a code"))?;
            if crate::lang::find(code).is_none() {
                return Err(CallError::bad(format!("unknown language {code}")));
            }
            s.language = code.to_string();
            crate::lang::set(code);
        }
        "western_digits" => {
            s.western_digits = flag()?;
            crate::lang::set_western_digits(s.western_digits);
        }
        "hub_cache_mb" => {
            s.hub_cache_mb = num()?.clamp(0.0, 1.0e6) as usize;
            s.apply_hub();
        }
        "api_enabled" => s.api_enabled = flag()?,
        "api_port" => s.api_port = num()?.clamp(1024.0, 65535.0) as u16,
        _ => return Err(CallError::bad(format!("{key} cannot be set through the API"))),
    }
    Ok(())
}

/// Draw a view off screen and return the PNG; the current view, theme and language come back.
/// A window snapshot waiting for its view to settle.
struct SnapshotWait {
    args: Json,
    view: String,
    until: Instant,
}

impl super::pending::Pending for SnapshotWait {
    fn poll(&mut self, st: &mut Studio, cx: &super::pending::TaskCtx) -> super::pending::Poll {
        let busy = st.views.iter().find(|v| v.name().eq_ignore_ascii_case(&self.view)).is_some_and(|v| v.busy());
        if busy && Instant::now() < self.until {
            cx.progress(0.0, "waiting for the view to finish its work");
            return super::pending::Poll::Wait;
        }
        let mut a = self.args.clone();
        a.insert("settle_ms", 0);
        super::pending::Poll::Done(snapshot(st, &a).map(|mut v| {
            v.json.insert("settled", !busy);
            if busy {
                v.json.insert("status", "still_running");
            }
            v
        }))
    }
}

fn snapshot(st: &mut Studio, args: &Json) -> Result<Value, CallError> {
    let view = match s(args, "view") {
        Some(v) => st.views.iter().find(|x| x.name().eq_ignore_ascii_case(&v)).map(|x| x.name()).ok_or_else(|| CallError::new("not_found", format!("no view named {v}")))?,
        None => st.current(),
    };
    let w = u(args, "width").unwrap_or(1280).clamp(320, 3840) as f32;
    let h = u(args, "height").unwrap_or(800).clamp(240, 2400) as f32;
    let scale = u(args, "scale").unwrap_or(1).clamp(1, 2) as f32;
    let dark = match s(args, "theme").as_deref() {
        Some("dark") => true,
        Some("light") => false,
        _ => st.ctx.settings.appearance == 2,
    };
    let settle = Duration::from_millis(u(args, "settle_ms").unwrap_or(0).min(if st.headless { 60000 } else { 2000 }) as u64);
    let save = s(args, "save_to");
    let section = st.section;
    let lang_before = crate::lang::code();
    if let Some(l) = s(args, "language") {
        crate::lang::set(&l);
    }
    st.select(view);
    st.in_snapshot = true;
    // The picture shows what the window shows, but not secrets worth more than the caller has.
    st.ctx.hide = crate::opened::Hide { pairing: !super::owner::may_see(&[super::scopes::Scope::Modify, super::scopes::Scope::Run]), tokens: !super::owner::may_see(&super::scopes::ALL) };
    st.snapshot_dark = Some(dark);
    let started = Instant::now();
    modeldive_ui::render_offscreen(st, w, h, scale, dark, &[]);
    let mut canvas = modeldive_ui::render_offscreen(st, w, h, scale, dark, &[]);
    while started.elapsed() < settle && modeldive_ui::App::busy(st) {
        std::thread::sleep(Duration::from_millis(100));
        canvas = modeldive_ui::render_offscreen(st, w, h, scale, dark, &[]);
    }
    let still = modeldive_ui::App::busy(st);
    st.in_snapshot = false;
    st.snapshot_dark = None;
    st.ctx.hide = Default::default();
    st.section = section;
    crate::lang::set(lang_before);
    let png = modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h);
    if let Some(p) = &save {
        let overwrite = args.get("overwrite").and_then(Json::as_bool).unwrap_or(false);
        let p = super::util::writable(p, overwrite)?;
        super::util::write_file_checked(&p, &png, overwrite)?;
    }
    let jobs: Vec<Json> = crate::jobs::active().iter().map(|j| Json::from(j.id as i64)).collect();
    let mut json = obj! { "view" => view, "width" => canvas.w, "height" => canvas.h, "bytes" => png.len(), "saved_to" => save, "settled" => !still };
    if still {
        json.insert("status", "still_running");
        json.insert("jobs", Json::Array(jobs));
    }
    Ok(Value { json, png: Some(png) })
}

/// Fetches a Kaggle dataset's files, then opens them in Datasets or Datasets 3-D.
struct KaggleDataWait {
    job: crate::jobs::Job<PathBuf>,
    three_d: bool,
}

impl super::pending::Pending for KaggleDataWait {
    fn poll(&mut self, studio: &mut Studio, cx: &super::pending::TaskCtx) -> super::pending::Poll {
        use super::pending::Poll;
        if self.job.running() {
            let (f, m) = self.job.progress.get();
            cx.progress(f, &m);
            return Poll::Wait;
        }
        match self.job.result.take() {
            Some(Ok(path)) => {
                let view = if self.three_d { "Datasets 3-D" } else { "Datasets" };
                let p = path.display().to_string();
                if let Some(i) = studio.views.iter().position(|v| v.name() == view) {
                    studio.views[i].act(&mut studio.ctx, "open", &obj! { "path" => p.clone() });
                }
                studio.kaggle.open = false;
                studio.hub.open = false;
                studio.select(view);
                Poll::Done(Ok(Value::json(obj! { "path" => p, "view" => view })))
            }
            Some(Err(e)) => Poll::Done(Err(CallError::failed(e))),
            None => Poll::Done(Err(CallError::failed("the job ended without a result"))),
        }
    }
    fn cancel(&mut self, _studio: &mut Studio) {
        self.job.cancel();
    }
}

fn files_json(files: &[kaggle::KFile]) -> Json {
    Json::Array(files.iter().map(|f| obj! { "path" => f.path.clone(), "size" => f.size }).collect())
}

/// kaggle.search / kaggle.info / kaggle.download (off the UI thread).
fn kaggle_call(name: &str, a: &Json, p: &crate::jobs::Progress) -> Result<Value, String> {
    let st = |k: &str| a.get(k).and_then(Json::as_str).map(str::to_string);
    let ex = |e: modeldive_core::remote::RemoteError| crate::remote::explain(&e);
    match name {
        "kaggle.search" => {
            let q = st("query").unwrap_or_default();
            let j = match st("kind").as_deref().unwrap_or("datasets") {
                "models" => {
                    let hits = kaggle::search_models(&q, &st("sort").unwrap_or_else(|| "hotness".into()), &st("owner").unwrap_or_default(), &st("framework").unwrap_or_default(), 50).map_err(ex)?;
                    obj! { "models" => Json::Array(hits.iter().map(|h| obj! { "ref" => format!("kaggle://models/{}", h.handle), "title" => h.title.clone(), "author" => h.author.clone(), "frameworks" => h.frameworks.clone(), "variations" => h.variations, "votes" => h.votes }).collect()) }
                }
                "competitions" => {
                    let hits = kaggle::search_competitions(&q).map_err(ex)?;
                    obj! { "competitions" => Json::Array(hits.iter().map(|h| obj! { "ref" => format!("kaggle://competitions/{}", h.slug), "title" => h.title.clone(), "category" => h.category.clone(), "deadline" => h.deadline.clone(), "reward" => h.reward.clone(), "entered" => h.entered }).collect()) }
                }
                _ => {
                    let max = a.get("max_size").and_then(Json::as_f64).map(|v| v.max(0.0) as u64);
                    let hits = kaggle::search_datasets(&q, &st("sort").unwrap_or_else(|| "hottest".into()), &st("file_type").unwrap_or_else(|| "all".into()), &st("license").unwrap_or_else(|| "all".into()), None, max, 1).map_err(ex)?;
                    obj! { "datasets" => Json::Array(hits.iter().map(|h| obj! { "ref" => format!("kaggle://datasets/{}", h.handle), "title" => h.title.clone(), "size" => h.size, "license" => h.license.clone(), "updated" => h.updated.clone(), "votes" => h.votes, "downloads" => h.downloads, "version" => h.version }).collect()) }
                }
            };
            Ok(Value::json(j))
        }
        "kaggle.info" => {
            let r = st("ref").unwrap_or_default();
            let model_handle = r.trim_start_matches("kaggle://models/").trim_start_matches("kaggle:models/");
            if (r.starts_with("kaggle://models/") || r.starts_with("kaggle:models/")) && model_handle.split('/').count() == 2 {
                let m = kaggle::model_info(model_handle).map_err(ex)?;
                return Ok(Value::json(kaggle_model_json(&m, None)));
            }
            let spec = kaggle::parse(&r).ok_or("not a Kaggle reference (kaggle://… or a kaggle.com link)")?;
            p.set(0.3, "Kaggle".to_string());
            let j = match spec.kind {
                kaggle::Kind::Dataset => {
                    let d = kaggle::dataset_info(&spec.handle, spec.version).map_err(ex)?;
                    obj! { "ref" => format!("kaggle://datasets/{}", d.handle), "title" => d.title, "subtitle" => d.subtitle, "license" => d.license, "size" => d.size, "version" => d.version, "current_version" => d.current,
                        "versions" => Json::Array(d.versions.iter().map(|v| obj! { "version" => v.0, "date" => v.1.clone(), "notes" => v.2.clone() }).collect()), "files" => files_json(&d.files), "tags" => d.tags, "downloads" => d.downloads, "votes" => d.votes, "description" => d.description.chars().take(4000).collect::<String>(), "from_cache" => d.from_cache }
                }
                kaggle::Kind::Model => {
                    let m = kaggle::model_info(&spec.handle).map_err(ex)?;
                    let inst = m.instances.iter().find(|i| i.framework.eq_ignore_ascii_case(&spec.framework) && i.variation == spec.variation).cloned();
                    let files = match &inst {
                        Some(i) => Some(kaggle::instance_files(&spec.handle, &i.framework, &i.variation, spec.version.unwrap_or(i.version).max(1)).map_err(ex)?),
                        None => None,
                    };
                    kaggle_model_json(&m, files.as_deref())
                }
                kaggle::Kind::Competition => obj! { "ref" => spec.uri(), "files" => files_json(&kaggle::competition_files(&spec.handle).map_err(ex)?) },
            };
            Ok(Value::json(j))
        }
        _ => {
            let r = st("ref").unwrap_or_default();
            let spec = kaggle::parse(&r).ok_or("not a Kaggle reference (kaggle://… or a kaggle.com link)")?;
            let mut spec = kaggle::Spec { path: None, ..spec };
            let step = |d: u64, t: u64, f: &str| p.set(d as f32 / t.max(1) as f32, f.to_string());
            let (version, files) = match spec.kind {
                kaggle::Kind::Dataset => {
                    let d = kaggle::dataset_info(&spec.handle, spec.version).map_err(ex)?;
                    (d.version, d.files)
                }
                kaggle::Kind::Model => {
                    let m = kaggle::model_info(&spec.handle).map_err(ex)?;
                    let i = m.instances.iter().find(|i| i.framework.eq_ignore_ascii_case(&spec.framework) && i.variation == spec.variation).ok_or("no such framework / variation")?;
                    let v = spec.version.unwrap_or(i.version).max(1);
                    let fw = i.framework.clone();
                    let files = kaggle::instance_files(&spec.handle, &fw, &i.variation, v).map_err(ex)?;
                    spec.framework = fw;
                    (v, files)
                }
                kaggle::Kind::Competition => (0, kaggle::competition_files(&spec.handle).map_err(ex)?),
            };
            let dir = kaggle::keep(&spec, version, &files, &step).map_err(ex)?;
            Ok(Value::json(obj! { "folder" => dir.display().to_string(), "files" => files.len(), "bytes" => files.iter().map(|f| f.size).sum::<u64>() }))
        }
    }
}

fn kaggle_model_json(m: &kaggle::ModelInfo, files: Option<&[kaggle::KFile]>) -> Json {
    let mut j = obj! { "ref" => format!("kaggle://models/{}", m.handle), "title" => m.title.clone(), "subtitle" => m.subtitle.clone(), "author" => m.author.clone(), "votes" => m.votes, "tags" => m.tags.clone(),
        "variations" => Json::Array(m.instances.iter().map(|i| obj! { "ref" => format!("kaggle://models/{}/{}/{}/{}", m.handle, i.framework, i.variation, i.version), "framework" => i.framework.clone(), "variation" => i.variation.clone(), "version" => i.version, "license" => i.license.clone(), "size" => i.size, "fine_tunable" => i.fine_tunable }).collect()),
        "description" => m.description.chars().take(4000).collect::<String>(), "from_cache" => m.from_cache };
    if let Some(f) = files {
        j.insert("files", files_json(f));
    }
    j
}

/// The names `model.example` takes (the ids of `examples::EXAMPLES`; a test keeps them the same).
const EXAMPLE_IDS: &[&str] = &["language", "digits", "autoencoder", "dense", "text", "wave", "transformer", "graph", "molecule"];

/// What kind of model a file is, in the app's language. Read from its small files once, then kept.
fn model_kind(path: &str) -> String {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static KNOWN: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let known = KNOWN.get_or_init(Default::default);
    let had = known.lock().unwrap_or_else(|e| e.into_inner()).get(path).copied();
    let title = had.unwrap_or_else(|| {
        let t = modeldive_engine::kind::detect(std::path::Path::new(path)).kind.title();
        known.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_string(), t);
        t
    });
    crate::lang::tr_dyn(title)
}

#[cfg(test)]
mod example_tests {
    #[test]
    fn the_names_are_the_examples() {
        assert_eq!(super::EXAMPLE_IDS, crate::examples::EXAMPLES.iter().map(|e| e.id).collect::<Vec<_>>());
    }
}
