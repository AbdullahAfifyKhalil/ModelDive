//! Deployment advisor (ROADMAP E17): for a model, which precision fits which kind of machine,
//! how fast it would roughly answer there, and what to run it with.
//!
//! Sizes: parameters × bits per weight of each precision (llama.cpp's averages for the K-quants:
//! Q8_0 8.5, Q6_K 6.56, Q5_K_M 5.69, Q4_K_M 4.89, Q3_K_M 3.91, Q2_K 3.35), plus the KV cache for
//! the chosen context at 16 bits and 10 % for the runtime. Speed: a decoder reads every active
//! weight once per token, so tokens/s ≲ memory bandwidth / bytes per token (the same limit the
//! Hardware view uses); real numbers land at 50–80 % of it. Targets carry typical memory and
//! bandwidth from vendor sheets; they are classes, not benchmarks of a particular machine.

use modeldive_core::{obj, Json};
use crate::lang::mark;
use crate::ModelKind;

pub struct Target {
    pub id: &'static str,
    pub name: &'static str,
    /// Memory a model may use (GB): VRAM, or the share of unified / system memory left after the OS.
    pub memory_gb: f64,
    pub bandwidth_gb_s: f64,
    pub gpu: bool,
}

pub const TARGETS: [Target; 10] = [
    Target { id: "phone", name: "Phone (8 GB)", memory_gb: 3.5, bandwidth_gb_s: 60.0, gpu: false },
    Target { id: "laptop16", name: "Laptop, 16 GB, CPU only", memory_gb: 10.0, bandwidth_gb_s: 80.0, gpu: false },
    Target { id: "mac16", name: "Mac, 16 GB unified", memory_gb: 11.0, bandwidth_gb_s: 120.0, gpu: true },
    Target { id: "mac64", name: "Mac, 64 GB unified (Max)", memory_gb: 48.0, bandwidth_gb_s: 400.0, gpu: true },
    Target { id: "mac192", name: "Mac, 192 GB unified (Ultra)", memory_gb: 150.0, bandwidth_gb_s: 800.0, gpu: true },
    Target { id: "gpu8", name: "GPU, 8 GB", memory_gb: 7.2, bandwidth_gb_s: 300.0, gpu: true },
    Target { id: "gpu24", name: "GPU, 24 GB", memory_gb: 22.5, bandwidth_gb_s: 1000.0, gpu: true },
    Target { id: "gpu48", name: "GPU, 48 GB", memory_gb: 46.0, bandwidth_gb_s: 860.0, gpu: true },
    Target { id: "gpu80", name: "GPU, 80 GB (data centre)", memory_gb: 78.0, bandwidth_gb_s: 3350.0, gpu: true },
    Target { id: "server", name: "CPU server, 512 GB", memory_gb: 480.0, bandwidth_gb_s: 300.0, gpu: false },
];

/// (name, bits per weight), best first.
pub const PRECISIONS: [(&str, f64); 8] = [("F16", 16.0), ("Q8_0", 8.5), ("Q6_K", 6.5625), ("Q5_K_M", 5.69), ("Q4_K_M", 4.89), ("Q3_K_M", 3.91), ("Q2_K", 3.35), ("F32", 32.0)];

fn num(c: &Json, keys: &[&str]) -> f64 {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_f64)).unwrap_or(0.0)
}

fn model_type(c: &Json) -> String {
    c.get("model_type").and_then(Json::as_str).unwrap_or_default().to_ascii_lowercase()
}

/// Mamba, RWKV and other networks that carry a state of fixed size and have no attention at all.
fn recurrent(c: &Json) -> bool {
    let t = model_type(c);
    ["mamba", "falcon_mamba", "mamba2", "rwkv", "xlstm", "retnet"].iter().any(|r| t == *r || t.starts_with("rwkv"))
}

/// Bytes at 16 bits a recurrent model carries from token to token, whatever the length (0 for others).
pub fn state_bytes(config: &Json) -> f64 {
    let c = config.get("text_config").unwrap_or(config);
    if !recurrent(c) {
        return 0.0;
    }
    let layers = num(c, &["num_hidden_layers", "n_layer", "num_layers"]);
    let hidden = num(c, &["hidden_size", "d_model", "n_embd"]);
    if model_type(c).starts_with("mamba") || model_type(c) == "falcon_mamba" {
        let or = |v: f64, d: f64| if v > 0.0 { v } else { d };
        let inner = or(num(c, &["intermediate_size", "d_inner"]), or(num(c, &["expand"]), 2.0) * hidden);
        let state = or(num(c, &["state_size", "d_state"]), if model_type(c) == "mamba2" { 128.0 } else { 16.0 });
        return 2.0 * layers * inner * (state + or(num(c, &["conv_kernel", "d_conv"]), 4.0));
    }
    // RWKV-4 keeps five vectors a layer; the later ones two and a matrix for each head.
    let head = num(c, &["head_size", "num_attention_heads"]);
    2.0 * layers * hidden * if head > 0.0 && model_type(c) != "rwkv" { 2.0 + head } else { 5.0 }
}

/// How many layers have attention (hybrids such as Jamba say which).
fn attention_layers(c: &Json, layers: f64) -> f64 {
    if let Some(t) = c.get("layer_types").and_then(Json::as_array).filter(|t| !t.is_empty()) {
        return t.iter().filter(|t| t.as_str().is_some_and(|t| t.contains("attention"))).count() as f64;
    }
    match num(c, &["attn_layer_period"]) {
        p if p > 0.0 => (layers / p).ceil(),
        _ => layers,
    }
}

/// KV-cache bytes per token at 16 bits, from config.json (0 when it has no attention layers).
pub fn kv_per_token(config: &Json) -> f64 {
    let c = config.get("text_config").cloned().unwrap_or_else(|| config.clone());
    if recurrent(&c) {
        return 0.0;
    }
    let layers = attention_layers(&c, num(&c, &["num_hidden_layers", "n_layer", "num_layers"]));
    let heads = num(&c, &["num_attention_heads", "n_head"]).max(1.0);
    let kv = c.get("num_key_value_heads").and_then(Json::as_f64).unwrap_or(heads);
    let hd = c.get("head_dim").and_then(Json::as_f64).unwrap_or(num(&c, &["hidden_size", "n_embd", "d_model"]) / heads);
    2.0 * layers * kv * hd * 2.0
}

/// The share of weights read per token: all for dense models, the active experts for MoE.
fn active_share(config: &Json) -> f64 {
    let c = config.get("text_config").cloned().unwrap_or_else(|| config.clone());
    let e = num(&c, &["num_local_experts", "num_experts", "n_routed_experts"]);
    let k = num(&c, &["num_experts_per_tok", "num_experts_per_token", "moe_top_k"]);
    if e > 0.0 && k > 0.0 {
        0.25 + 0.75 * k / e
    } else {
        1.0
    }
}

fn runtimes(kind: ModelKind, format: &str, t: &Target) -> &'static str {
    let gguf = format.eq_ignore_ascii_case("gguf");
    match kind {
        ModelKind::TextGeneration => match (t.id, gguf) {
            ("phone", _) => "llama.cpp (Android / iOS), MLC LLM",
            (id, _) if id.starts_with("mac") => "llama.cpp / Ollama / LM Studio (GGUF) or MLX",
            ("gpu24" | "gpu48" | "gpu80", false) => "vLLM, SGLang or TGI (safetensors, AWQ / GPTQ / FP8)",
            (_, _) if t.gpu => "llama.cpp with GPU offload, Ollama, ExLlamaV2",
            _ => "llama.cpp / Ollama (GGUF, CPU)",
        },
        ModelKind::ImageGeneration => if t.id.starts_with("mac") { "Core ML (ml-stable-diffusion), MLX, diffusers (MPS)" } else if t.gpu { "diffusers, ComfyUI" } else { "stable-diffusion.cpp, OpenVINO" },
        ModelKind::SpeechToText => if t.id == "phone" { "whisper.cpp, WhisperKit" } else { "whisper.cpp, faster-whisper (CTranslate2)" },
        _ => if t.id == "phone" { "ONNX Runtime Mobile, Core ML, TensorFlow Lite" } else if t.gpu { "ONNX Runtime (CUDA / CoreML), TensorRT" } else { "ONNX Runtime, OpenVINO" },
    }
}

/// The advice for a model with `params` parameters and `bytes` on disk.
pub fn advise(params: f64, bytes: f64, kind: ModelKind, format: &str, config: &Json, context: f64) -> Json {
    let params = if params > 0.0 { params } else { bytes / 2.0 };
    let state = state_bytes(config);
    let cache = kv_per_token(config) * context;
    let kv = cache + state;
    let share = active_share(config);
    let decoder = matches!(kind, ModelKind::TextGeneration) || kv > 0.0;
    let sizes: Vec<Json> = PRECISIONS.iter().map(|(n, b)| obj! { "precision" => *n, "bits" => *b, "weights" => params * b / 8.0, "total" => (params * b / 8.0 + kv) * 1.1 }).collect();
    let mut rows = vec![];
    for t in &TARGETS {
        let budget = t.memory_gb * 1e9;
        // The best precision that fits, F32 only for small non-decoders.
        let pick = PRECISIONS.iter().take(7).find(|(_, b)| (params * b / 8.0 + kv) * 1.1 <= budget);
        let row = match pick {
            Some((name, b)) => {
                let w = params * b / 8.0;
                let total = (w + kv) * 1.1;
                let tps = t.bandwidth_gb_s * 1e9 / (w * share).max(1.0);
                let quality = match *name {
                    "F16" | "Q8_0" => "lossless",
                    "Q6_K" | "Q5_K_M" => "near",
                    "Q4_K_M" => "small",
                    _ => "noticeable",
                };
                obj! { "target" => t.id, "name" => t.name, "fits" => true, "precision" => *name, "memory" => total, "headroom" => budget - total, "tokens_per_second" => if decoder { Json::from(tps) } else { Json::Null }, "quality" => quality, "runtime" => runtimes(kind, format, t) }
            }
            None => obj! { "target" => t.id, "name" => t.name, "fits" => false, "precision" => Json::Null, "memory" => (params * 3.35 / 8.0 + kv) * 1.1, "headroom" => budget - (params * 3.35 / 8.0 + kv) * 1.1, "tokens_per_second" => Json::Null, "quality" => "", "runtime" => "" },
        };
        rows.push(row);
    }
    let best = rows.iter().find(|r| r.get("fits").and_then(Json::as_bool) == Some(true) && matches!(r.get("quality").and_then(Json::as_str), Some("lossless" | "near"))).and_then(|r| r.get("target").and_then(Json::as_str)).unwrap_or("").to_string();
    obj! { "params" => params, "bytes" => bytes, "format" => format, "kind" => kind.title(), "context" => context, "kv_cache" => cache, "state" => state, "active_share" => share, "decoder" => decoder, "sizes" => Json::Array(sizes), "targets" => Json::Array(rows), "smallest_good" => best }
}

/// A command ready to copy: what it does (English, for `tr_dyn`) and the text itself.
pub struct Command {
    pub title: &'static str,
    pub note: &'static str,
    pub text: String,
}

/// A path or word for a command line of this system: PowerShell on Windows, else a Unix shell.
fn quote(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-:\\".contains(c)) && (cfg!(windows) || !s.contains('\\')) {
        s.to_string()
    } else if cfg!(windows) {
        format!("'{}'", s.replace('\'', "''"))
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// A program to start: PowerShell runs a quoted path only after `&`.
fn program(s: &str) -> String {
    let q = quote(s);
    if cfg!(windows) && q.starts_with('\'') { format!("& {q}") } else { q }
}

/// The families `modeldive quantize` writes as GGUF.
const TO_GGUF: [&str; 4] = ["llama", "mistral", "qwen2", "qwen3"];

/// The ways to use the open model outside this window, computed for it. `rows` is true for a
/// network that takes a table of numbers.
pub fn commands(path: &std::path::Path, name: &str, kind: ModelKind, config: &Json, params: f64, rows: bool, exe: &str, port: u16) -> Vec<Command> {
    let p = path.to_string_lossy();
    if p.starts_with("hf://") || p.starts_with("kaggle://") {
        return Vec::new();
    }
    let (exe, file) = (program(exe), quote(&p));
    let mut out = Vec::new();
    if rows {
        out.push(Command { title: mark("Predict for a table"), note: mark("Every row of the CSV file gets an answer, printed as JSON. The file's header names the columns."), text: format!("{exe} predict {file} rows.csv") });
        return out;
    }
    if kind != ModelKind::TextGeneration {
        out.push(Command { title: mark("Serve on this computer"), note: mark("The app's HTTP API and MCP for this model, until Ctrl-C. --show-token prints the key that callers send."), text: format!("{exe} serve {file} {port} --show-token") });
        return out;
    }
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = obj! { "model" => name, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => "Hello!" }]), "max_tokens" => 64 };
    out.push(Command { title: mark("1. Serve on this computer"), note: mark("An OpenAI-compatible server on this computer only, without a key, until Ctrl-C."), text: format!("{exe} serve {file} {port} --open-model-routes") });
    out.push(Command {
        title: mark("2. Ask it from the command line"),
        note: mark("In another terminal, while the server runs."),
        text: if cfg!(windows) { format!("(Invoke-RestMethod {url} -Method Post `\n  -ContentType application/json `\n  -Body {}).choices[0].message.content", quote(&body.to_compact())) } else { format!("curl -s {url} \\\n  -H 'Content-Type: application/json' \\\n  -d {}", quote(&body.to_compact())) },
    });
    out.push(Command {
        title: mark("3. Ask it from Python"),
        note: mark("Python's own library is enough; nothing to install."),
        text: format!(
            "import json, urllib.request\n\nbody = {{\"model\": {}, \"max_tokens\": 64,\n        \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}\nrequest = urllib.request.Request(\n    \"{url}\",\n    data=json.dumps(body).encode(),\n    headers={{\"Content-Type\": \"application/json\"}})\nwith urllib.request.urlopen(request) as answer:\n    print(json.load(answer)[\"choices\"][0][\"message\"][\"content\"])",
            Json::from(name).to_compact()
        ),
    });
    // llama.cpp and Ollama read GGUF: the file itself, or one made from it first.
    let is_gguf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let gguf = if is_gguf {
        path.to_path_buf()
    } else if TO_GGUF.contains(&model_type(config).as_str()) {
        let preset = if params < 1e9 { "Q8_0" } else { "Q4_K_M" };
        let to = path.with_file_name(format!("{}-{preset}.gguf", file_word(name)));
        out.push(Command { title: mark("Make a GGUF file"), note: mark("One file with the weights and the tokeniser, which the programs below read."), text: format!("{exe} quantize {file} {} {preset}", quote(&to.to_string_lossy())) });
        to
    } else {
        return out;
    };
    let g = quote(&gguf.to_string_lossy());
    let tag = file_word(name).to_ascii_lowercase();
    out.push(Command { title: mark("Run it with llama.cpp"), note: mark("If llama.cpp is installed: its own server, with a chat page at the address it prints."), text: format!("llama-server -m {g} --port 8080") });
    let modelfile = format!("FROM {}", gguf.to_string_lossy());
    let text = if cfg!(windows) { format!("Set-Content Modelfile {} -Encoding utf8\nollama create {tag} -f Modelfile\nollama run {tag}", quote(&modelfile)) } else { format!("printf '%s\\n' {} > Modelfile\nollama create {tag} -f Modelfile\nollama run {tag}", quote(&modelfile)) };
    out.push(Command { title: mark("Run it with Ollama"), note: mark("If Ollama is installed: a Modelfile that names the file, then the model under its own name."), text });
    out
}

/// The families vLLM serves from safetensors among those this app knows by `model_type`.
const IN_VLLM: [&str; 11] = ["llama", "mistral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "gemma2", "gemma3_text", "phi3", "olmo2"];

/// Text inside an XML element.
fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// A word of a systemd `ExecStart` line: quoted, with its own `%` and `$` doubled.
fn unit_word(s: &str) -> String {
    let s = s.replace('%', "%%").replace('$', "$$");
    if s.chars().any(|c| c.is_whitespace() || "\"'\\;".contains(c)) { format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")) } else { s }
}

/// Files that keep the model running somewhere else: as a container, or as a service that starts
/// with the computer. Empty for models read from the internet.
pub fn files(path: &std::path::Path, name: &str, kind: ModelKind, config: &Json, exe: &str, port: u16) -> Vec<Command> {
    let p = path.to_string_lossy();
    if p.starts_with("hf://") || p.starts_with("kaggle://") {
        return Vec::new();
    }
    let mut out = Vec::new();
    let tag = file_word(name).to_ascii_lowercase();
    let is_gguf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let family = model_type(config);
    if kind == ModelKind::TextGeneration {
        if is_gguf || TO_GGUF.contains(&family.as_str()) {
            let file = if is_gguf { path.file_name().unwrap_or_default().to_string_lossy().into_owned() } else { format!("{}.gguf", file_word(name)) };
            // COPY's JSON form takes names with spaces.
            let from = Json::Array(vec![Json::from(file.as_str()), Json::from("/models/model.gguf")]).to_compact();
            out.push(Command {
                title: mark("Dockerfile, with llama.cpp"),
                note: mark("Put it beside the GGUF file. It runs on any computer with Docker, on the processor alone."),
                text: format!("# docker build -t {tag} .\n# docker run -p 8080:8080 {tag}\nFROM ghcr.io/ggml-org/llama.cpp:server\nCOPY {from}\nEXPOSE 8080\nCMD [\"-m\", \"/models/model.gguf\", \"--host\", \"0.0.0.0\", \"--port\", \"8080\"]"),
            });
        }
        if path.is_dir() && IN_VLLM.contains(&family.as_str()) {
            out.push(Command {
                title: mark("Docker, with vLLM on an NVIDIA card"),
                note: mark("For many users at once. The model's folder is lent to the container, not copied."),
                text: format!("docker run --gpus all --ipc=host -p 8000:8000 {next}\n  -v {} {next}\n  vllm/vllm-openai:latest {next}\n  --model /model --served-model-name {tag}", quote(&format!("{p}:/model:ro")), next = if cfg!(windows) { '`' } else { '\\' }),
            });
        }
    }
    let open = if kind == ModelKind::TextGeneration { " --open-model-routes" } else { "" };
    out.push(Command {
        title: mark("A service on Linux (systemd)"),
        note: mark("Save it as the file named in its first line. It starts when you log in and again if it fails."),
        text: format!("# ~/.config/systemd/user/{tag}.service\n# systemctl --user enable --now {tag}\n[Unit]\nDescription={}\n\n[Service]\nExecStart={} serve {} {port}{open}\nRestart=on-failure\n\n[Install]\nWantedBy=default.target", name.replace(['\n', '%'], " "), unit_word(exe), unit_word(&p)),
    });
    let mut args = vec![exe.to_string(), "serve".into(), p.to_string(), port.to_string()];
    if !open.is_empty() {
        args.push(open.trim().into());
    }
    let args: String = args.iter().map(|a| format!("    <string>{}</string>\n", xml(a))).collect();
    out.push(Command {
        title: mark("A service on a Mac (launchd)"),
        note: mark("Save it as the file named in its comment, then run the command beside it. It starts when you log in."),
        text: format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- ~/Library/LaunchAgents/local.{tag}.plist\n     launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.{tag}.plist -->\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n  <key>Label</key>\n  <string>local.{tag}</string>\n  <key>ProgramArguments</key>\n  <array>\n{args}  </array>\n  <key>RunAtLoad</key>\n  <true/>\n  <key>KeepAlive</key>\n  <true/>\n</dict>\n</plist>"),
    });
    out
}

/// Programs that ask the running server, in the languages people write.
pub fn clients(name: &str, kind: ModelKind, port: u16) -> Vec<Command> {
    if kind != ModelKind::TextGeneration {
        return Vec::new();
    }
    let (base, model) = (format!("http://127.0.0.1:{port}/v1"), Json::from(name).to_compact());
    vec![
        Command {
            title: mark("Python, with the openai package"),
            note: mark("The text appears as it is written. Programs made for OpenAI's API need only the new address."),
            text: format!("from openai import OpenAI\n\nclient = OpenAI(base_url=\"{base}\", api_key=\"none\", max_retries=8)\nstream = client.chat.completions.create(\n    model={model}, max_tokens=200, stream=True,\n    messages=[{{\"role\": \"user\", \"content\": \"Hello!\"}}])\nfor part in stream:\n    if part.choices:\n        print(part.choices[0].delta.content or \"\", end=\"\", flush=True)"),
        },
        Command {
            title: mark("JavaScript, with Node"),
            note: mark("Nothing to install. A page in a browser asks its own server, which asks this one."),
            text: format!("const answer = await fetch(\"{base}/chat/completions\", {{\n  method: \"POST\",\n  headers: {{ \"Content-Type\": \"application/json\" }},\n  body: JSON.stringify({{\n    model: {model}, max_tokens: 200,\n    messages: [{{ role: \"user\", content: \"Hello!\" }}],\n  }}),\n}});\nif (!answer.ok) throw new Error(await answer.text());\nconsole.log((await answer.json()).choices[0].message.content);"),
        },
    ]
}

/// A model's name as part of a file name.
fn file_word(name: &str) -> String {
    let w: String = name.trim_end_matches(".gguf").trim_end_matches(".safetensors").chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '-' }).collect();
    let w = w.trim_matches(|c: char| "._-".contains(c)).to_string();
    if w.is_empty() { "model".into() } else { w }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recurrent_model_has_a_state_and_no_kv_cache() {
        let m = Json::parse(r#"{"model_type":"mamba","num_hidden_layers":24,"hidden_size":768,"state_size":16,"expand":2,"conv_kernel":4}"#).unwrap();
        let a = advise(130e6, 260e6, ModelKind::TextGeneration, "safetensors", &m, 4096.0);
        assert_eq!(a.get("kv_cache").and_then(Json::as_f64), Some(0.0));
        assert_eq!(a.get("state").and_then(Json::as_f64), Some(2.0 * 24.0 * 1536.0 * 20.0));
        let j = Json::parse(r#"{"model_type":"jamba","num_hidden_layers":32,"attn_layer_period":8,"num_attention_heads":32,"num_key_value_heads":1,"hidden_size":4096}"#).unwrap();
        assert_eq!(kv_per_token(&j), 4.0 * 128.0 * 4.0);
    }

    #[cfg(unix)]
    #[test]
    fn commands_fit_the_model() {
        let cfg = Json::parse(r#"{"model_type":"llama"}"#).unwrap();
        let c = commands(std::path::Path::new("/m/my model"), "my model", ModelKind::TextGeneration, &cfg, 1e6, false, "modeldive", 8765);
        assert_eq!(c[0].text, "modeldive serve '/m/my model' 8765 --open-model-routes");
        assert!(c.iter().any(|c| c.text == "modeldive quantize '/m/my model' /m/my-model-Q8_0.gguf Q8_0"));
        assert!(c.last().unwrap().text.contains("'FROM /m/my-model-Q8_0.gguf'"));
        // A GGUF needs no conversion, and what GGUF cannot hold is not promised.
        let c = commands(std::path::Path::new("/m/a.gguf"), "a", ModelKind::TextGeneration, &cfg, 1e6, false, "modeldive", 8765);
        assert!(c.iter().all(|c| !c.text.contains("quantize")) && c.iter().any(|c| c.text.starts_with("llama-server -m /m/a.gguf")));
        let mamba = Json::parse(r#"{"model_type":"mamba"}"#).unwrap();
        assert_eq!(commands(std::path::Path::new("/m/x"), "x", ModelKind::TextGeneration, &mamba, 1e6, false, "modeldive", 8765).len(), 3);
        let c = commands(std::path::Path::new("/m/t.safetensors"), "t", ModelKind::Encoder, &cfg, 1e3, true, "modeldive", 8765);
        assert_eq!(c.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), ["modeldive predict /m/t.safetensors rows.csv"]);
    }

    #[test]
    fn files_hold_the_model_and_survive_odd_names() {
        let cfg = Json::parse(r#"{"model_type":"llama"}"#).unwrap();
        let of = |p: &str, name: &str, kind| files(std::path::Path::new(p), name, kind, &cfg, "/opt/model dive", 8765);
        let f = of("/m/a & b 100%.gguf", "a & b", ModelKind::TextGeneration);
        let text = |k: &str| f.iter().find(|c| c.title.contains(k)).unwrap().text.clone();
        assert!(text("Dockerfile").contains(r#"COPY ["a & b 100%.gguf","/models/model.gguf"]"#));
        assert!(text("systemd").contains(r#"ExecStart="/opt/model dive" serve "/m/a & b 100%%.gguf" 8765 --open-model-routes"#));
        assert!(text("launchd").contains("<string>/m/a &amp; b 100%.gguf</string>"));
        // What llama.cpp and vLLM do not serve is not offered.
        assert!(of("/m/x.onnx", "x", ModelKind::VisionEncoder).iter().all(|c| !c.title.contains("Docker") && !c.text.contains("--open-model-routes")));
        assert!(clients("x", ModelKind::Encoder, 1).is_empty() && clients("x", ModelKind::TextGeneration, 1).len() == 2);
    }

    #[test]
    fn seven_b_llama() {
        let cfg = Json::parse(r#"{"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"hidden_size":4096}"#).unwrap();
        // 32 layers × 8 heads × 128 × 2 (K,V) × 2 bytes = 131 072 bytes per token.
        assert_eq!(kv_per_token(&cfg), 131072.0);
        let a = advise(7e9, 14e9, ModelKind::TextGeneration, "safetensors", &cfg, 4096.0);
        let t = a.get("targets").unwrap().as_array().unwrap();
        let get = |id: &str| t.iter().find(|r| r.get("target").and_then(Json::as_str) == Some(id)).unwrap().clone();
        assert_eq!(get("gpu24").get("precision").and_then(Json::as_str), Some("F16"));
        assert_eq!(get("gpu8").get("precision").and_then(Json::as_str), Some("Q6_K"));
        assert_eq!(get("phone").get("fits").and_then(Json::as_bool), Some(false));
    }
}
