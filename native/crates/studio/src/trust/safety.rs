//! Safety scan: what in a model's files could run code when someone loads it with the usual
//! Python tools. ModelDive itself never runs any of it (its pickle reader never resolves a
//! global); this is about the people and programs the files go to next.
//!
//! - Pickles (PyTorch `.bin/.pt/.pth/.ckpt` — raw or inside the zip — `.pkl`, joblib, NumPy
//!   object arrays) are walked opcode by opcode, never executed. Every import (`GLOBAL`,
//!   `INST`, `STACK_GLOBAL`) is listed and rated: dangerous (os, subprocess, builtins.eval …),
//!   library (classes of a known library: they run that library's code), or unknown (review).
//!   The rating follows picklescan's lists and PyTorch's `weights_only` allow-list.
//! - Keras Lambda layers (Python bytecode in the model), custom code (`*.py`, `auto_map`),
//!   chat templates that reach for Python internals, scripts and binaries in the folder.
//! - Safetensors headers are checked to stay inside the file.

use modeldive_core::{obj, Json};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Severity {
    Info,
    Review,
    Danger,
}

impl Severity {
    pub fn word(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Review => "review",
            Severity::Danger => "danger",
        }
    }
}

/// How an import found in a pickle is rated.
pub fn classify(module: &str, name: &str) -> Severity {
    let top = module.split('.').next().unwrap_or("");
    const DANGER_MODULES: &[&str] = &[
        "os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "pty", "webbrowser", "httplib", "http", "requests", "aiohttp", "urllib", "urllib2", "ctypes", "importlib", "code", "codeop", "commands", "pickle", "_pickle", "cPickle", "dill",
        "marshal", "multiprocessing", "asyncio", "signal", "bdb", "pdb", "timeit", "cProfile", "profile", "trace", "pydoc", "ftplib", "smtplib", "telnetlib", "tempfile", "glob", "pathlib", "io", "_io", "types", "inspect", "threading", "_thread", "venv", "pip", "setuptools", "distutils", "zipimport",
    ];
    const DANGER_BUILTINS: &[&str] = &["eval", "exec", "execfile", "compile", "open", "getattr", "setattr", "delattr", "__import__", "globals", "locals", "vars", "input", "breakpoint", "apply", "file", "memoryview", "help", "exit", "quit"];
    if DANGER_MODULES.contains(&top) {
        return Severity::Danger;
    }
    if matches!(module, "builtins" | "__builtin__" | "__builtins__") {
        return if DANGER_BUILTINS.contains(&name) { Severity::Danger } else { Severity::Info };
    }
    let full = format!("{module}.{name}");
    const DANGER_NAMES: &[&str] = &[
        "torch.load", "torch.hub.load", "torch.hub.load_state_dict_from_url", "torch.storage._load_from_bytes", "torch.jit.load", "torch._C._jit_load", "torch.serialization.load", "numpy.load", "numpy.testing._private.utils.runstring", "numpy.lib.npyio.load",
        "operator.attrgetter", "operator.methodcaller", "operator.itemgetter", "functools.reduce", "functools.partial", "_operator.attrgetter", "_operator.methodcaller", "joblib.load", "keras.models.load_model", "tensorflow.io.read_file", "tensorflow.io.write_file",
    ];
    if DANGER_NAMES.contains(&full.as_str()) {
        return Severity::Danger;
    }
    // What PyTorch's weights_only unpickler and NumPy's reconstruction use: plain data.
    let safe = full.starts_with("torch._utils._rebuild_")
        || full.starts_with("torch._tensor._rebuild_")
        || (module == "torch" && (name.ends_with("Storage") || name == "Size" || name == "device" || name == "dtype" || is_torch_dtype(name)))
        || matches!(module, "torch.storage" | "torch.serialization") && matches!(name, "UntypedStorage" | "TypedStorage" | "_get_layout")
        || matches!(full.as_str(), "torch.nn.parameter.Parameter" | "torch.nn.parameter.Buffer" | "collections.OrderedDict" | "collections.defaultdict" | "collections.Counter" | "collections.deque" | "_codecs.encode" | "argparse.Namespace" | "datetime.datetime" | "datetime.date" | "datetime.timedelta" | "copy_reg._reconstructor" | "copyreg._reconstructor" | "fractions.Fraction" | "decimal.Decimal" | "uuid.UUID" | "enum.Enum")
        || matches!(module, "numpy.core.multiarray" | "numpy._core.multiarray") && matches!(name, "_reconstruct" | "scalar")
        || matches!(full.as_str(), "numpy.ndarray" | "numpy.dtype" | "numpy.core.numeric._frombuffer" | "numpy._core.numeric._frombuffer")
        || module == "numpy" && is_numpy_type(name)
        || module.starts_with("numpy.dtypes")
        || module == "torch._utils" && name == "_rebuild_parameter";
    if safe {
        return Severity::Info;
    }
    const LIBRARIES: &[&str] = &["torch", "numpy", "sklearn", "scipy", "pandas", "xgboost", "lightgbm", "catboost", "joblib", "transformers", "tokenizers", "sentencepiece", "timm", "torchvision", "torchaudio", "diffusers", "peft", "accelerate", "lightning", "pytorch_lightning", "fairseq", "omegaconf", "typing", "_collections_abc", "collections", "statsmodels", "tensorflow", "keras", "jax", "flax", "optax", "ultralytics", "gensim", "spacy", "fastai", "einops", "re", "_sre", "math", "random", "_random"];
    if LIBRARIES.contains(&top) {
        return Severity::Info;
    }
    Severity::Review
}

fn is_torch_dtype(name: &str) -> bool {
    matches!(name, "float32" | "float" | "float64" | "double" | "float16" | "half" | "bfloat16" | "int8" | "uint8" | "int16" | "short" | "int32" | "int" | "int64" | "long" | "bool" | "complex64" | "complex128" | "float8_e4m3fn" | "float8_e5m2" | "qint8" | "quint8" | "qint32" | "uint16" | "uint32" | "uint64")
}

fn is_numpy_type(name: &str) -> bool {
    matches!(name, "dtype" | "ndarray" | "float16" | "float32" | "float64" | "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64" | "bool_" | "complex64" | "complex128" | "str_" | "bytes_" | "object_")
}

/// One import seen in a pickle.
#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub count: usize,
}

/// What walking a pickle stream found.
#[derive(Default, Debug)]
pub struct PickleScan {
    pub imports: Vec<Import>,
    /// Calls made while loading (REDUCE, BUILD, INST, OBJ, NEWOBJ …).
    pub calls: usize,
    pub pickles: usize,
    pub protocol: u8,
    /// Set when the stream could not be walked to its end.
    pub error: Option<String>,
}

impl PickleScan {
    fn add(&mut self, module: &str, name: &str) {
        match self.imports.iter_mut().find(|i| i.module == module && i.name == name) {
            Some(i) => i.count += 1,
            None => self.imports.push(Import { module: module.into(), name: name.into(), count: 1 }),
        }
    }
}

/// Walk the pickle(s) in `bytes` from `start`: every opcode, none executed. After a STOP it goes
/// on while another pickle follows (legacy `torch.save` writes several in a row, then raw data).
pub fn scan_pickle(bytes: &[u8], start: usize) -> PickleScan {
    let mut out = PickleScan::default();
    let mut pos = start;
    // Strings recently pushed (for STACK_GLOBAL) and the memo (strings only).
    let mut strings: Vec<Option<String>> = Vec::new();
    let mut memo: std::collections::HashMap<u64, Option<String>> = std::collections::HashMap::new();
    let line = |pos: &mut usize| -> Option<String> {
        let rest = bytes.get(*pos..)?;
        let n = rest.iter().position(|&b| b == b'\n')?;
        let s = String::from_utf8_lossy(&rest[..n]).trim_end_matches('\r').to_string();
        *pos += n + 1;
        Some(s)
    };
    let take = |pos: &mut usize, n: u64| -> Option<&[u8]> {
        let end = pos.checked_add(usize::try_from(n).ok()?)?;
        let s = bytes.get(*pos..end)?;
        *pos = end;
        Some(s)
    };
    let le = |s: &[u8]| -> u64 { s.iter().rev().fold(0u64, |a, &b| (a << 8) | b as u64) };
    loop {
        let Some(&op) = bytes.get(pos) else {
            if out.pickles == 0 {
                out.error = Some("the pickle ends early".into());
            }
            return out;
        };
        pos += 1;
        let mut pushed: Option<Option<String>> = None;
        let ok: Option<()> = (|| {
            match op {
                b'.' => {
                    out.pickles += 1;
                }
                // No argument.
                b'(' | b'0' | b'1' | b'2' | b'N' | b'a' | b'e' | b'd' | b'}' | b']' | b')' | b'l' | b's' | b'u' | b't' | 0x85 | 0x86 | 0x87 | 0x88 | 0x89 | 0x8f | 0x90 | 0x91 | 0x97 | 0x98 | b'Q' => {}
                b'R' | b'b' | b'o' | 0x81 | 0x92 => out.calls += 1,
                0x94 => {
                    let k = memo.len() as u64;
                    memo.insert(k, strings.last().cloned().flatten());
                }
                0x93 => {
                    let n = strings.len();
                    let name = strings.get(n.wrapping_sub(1)).cloned().flatten();
                    let module = strings.get(n.wrapping_sub(2)).cloned().flatten();
                    match (module, name) {
                        (Some(m), Some(nm)) => out.add(&m, &nm),
                        _ => out.add("?", "? (STACK_GLOBAL with names built at load time)"),
                    }
                }
                b'c' => {
                    let m = line(&mut pos)?;
                    let n = line(&mut pos)?;
                    out.add(&m, &n);
                }
                b'i' => {
                    let m = line(&mut pos)?;
                    let n = line(&mut pos)?;
                    out.add(&m, &n);
                    out.calls += 1;
                }
                b'I' | b'L' | b'F' | b'P' => {
                    line(&mut pos)?;
                }
                b'S' => {
                    let s = line(&mut pos)?;
                    pushed = Some(Some(s.trim_matches(|c| c == '\'' || c == '"').to_string()));
                }
                b'V' => pushed = Some(Some(line(&mut pos)?)),
                b'g' => {
                    let k: u64 = line(&mut pos)?.trim().parse().ok()?;
                    pushed = Some(memo.get(&k).cloned().flatten());
                }
                b'p' => {
                    let k: u64 = line(&mut pos)?.trim().parse().ok()?;
                    memo.insert(k, strings.last().cloned().flatten());
                }
                b'J' => {
                    take(&mut pos, 4)?;
                }
                b'K' | 0x82 => {
                    take(&mut pos, 1)?;
                }
                b'M' | 0x83 => {
                    take(&mut pos, 2)?;
                }
                0x84 => {
                    take(&mut pos, 4)?;
                }
                b'G' | 0x95 => {
                    take(&mut pos, 8)?;
                }
                0x80 => {
                    out.protocol = out.protocol.max(*take(&mut pos, 1)?.first()?);
                }
                b'h' => {
                    let k = le(take(&mut pos, 1)?);
                    pushed = Some(memo.get(&k).cloned().flatten());
                }
                b'j' => {
                    let k = le(take(&mut pos, 4)?);
                    pushed = Some(memo.get(&k).cloned().flatten());
                }
                b'q' => {
                    let k = le(take(&mut pos, 1)?);
                    memo.insert(k, strings.last().cloned().flatten());
                }
                b'r' => {
                    let k = le(take(&mut pos, 4)?);
                    memo.insert(k, strings.last().cloned().flatten());
                }
                b'T' | b'X' | b'B' | 0x8b => {
                    let n = le(take(&mut pos, 4)?);
                    let s = take(&mut pos, n)?;
                    if matches!(op, b'T' | b'X') {
                        pushed = Some(Some(String::from_utf8_lossy(s).into_owned()));
                    }
                }
                b'U' | b'C' | 0x8c | 0x8a => {
                    let n = le(take(&mut pos, 1)?);
                    let s = take(&mut pos, n)?;
                    if matches!(op, b'U' | 0x8c) {
                        pushed = Some(Some(String::from_utf8_lossy(s).into_owned()));
                    }
                }
                0x8d | 0x8e | 0x96 => {
                    let n = le(take(&mut pos, 8)?);
                    let s = take(&mut pos, n)?;
                    if op == 0x8d {
                        pushed = Some(Some(String::from_utf8_lossy(s).into_owned()));
                    }
                }
                _ => return None,
            }
            Some(())
        })();
        if ok.is_none() {
            out.error = Some(format!("unknown or cut opcode 0x{op:02x} at byte {}", pos - 1));
            return out;
        }
        // Anything that is not a string push ends a run of strings for STACK_GLOBAL, except the
        // memo writes that sit between them.
        match pushed {
            Some(s) => strings.push(s),
            None if matches!(op, 0x94 | b'p' | b'q' | b'r' | 0x95 | 0x80) => {}
            None => strings.push(None),
        }
        if strings.len() > 64 {
            strings.drain(..32);
        }
        if op == b'.' {
            // Another pickle follows only if it starts with PROTO.
            if bytes.get(pos) != Some(&0x80) {
                return out;
            }
        }
    }
}

/// One finding.
pub struct Finding {
    pub severity: Severity,
    pub file: String,
    pub kind: &'static str,
    pub what: String,
}

fn rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).ok().filter(|r| !r.as_os_str().is_empty()).unwrap_or(p).display().to_string()
}

/// The files a scan looks at: the folder's files (three levels, at most 4,000), or the file and
/// the small metadata files next to it.
pub fn files_of(path: &Path) -> (PathBuf, Vec<PathBuf>) {
    let mut out = Vec::new();
    if path.is_dir() {
        fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                if out.len() >= 4000 {
                    return;
                }
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with('.') {
                    continue;
                }
                if p.is_dir() {
                    if depth < 3 {
                        walk(&p, depth + 1, out);
                    }
                } else {
                    out.push(p);
                }
            }
        }
        walk(path, 0, &mut out);
        return (path.to_path_buf(), out);
    }
    let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    out.push(path.to_path_buf());
    if let Ok(rd) = std::fs::read_dir(&root) {
        let siblings: Vec<PathBuf> = rd.flatten().map(|e| e.path()).take(301).collect();
        if siblings.len() <= 300 {
            for p in siblings {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
                if p != path && p.is_file() && (name == "config.json" || name == "tokenizer_config.json" || name.ends_with(".py") || name.starts_with("readme") || name.starts_with("license") || name.starts_with("licence") || name == "notice") {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    (root, out)
}

const PICKLE_EXT: &[&str] = &["pkl", "pickle", "joblib", "bin", "pt", "pth", "ckpt", "dat", "sav", "model", "p", "pk", "tar"];
const SCRIPT_EXT: &[&str] = &["sh", "bash", "zsh", "bat", "cmd", "ps1", "exe", "dll", "so", "dylib", "jar", "js", "rb", "pl", "vbs", "msi", "app", "command"];

/// Scan a model's files. `extra` is the opened model's own metadata (GGUF chat templates live
/// there). `stop` is polled between files.
pub fn scan(path: &Path, extra: Option<&Json>, stop: &dyn Fn() -> bool) -> Json {
    let (root, files) = files_of(path);
    let mut findings: Vec<Finding> = Vec::new();
    let mut imports: Vec<Json> = Vec::new();
    let mut scanned = 0usize;
    let mut pickles = 0usize;
    let mut notes: Vec<String> = Vec::new();
    for p in &files {
        if stop() {
            notes.push("stopped before every file was read".into());
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        let lower = name.to_lowercase();
        let ext = lower.rsplit('.').next().filter(|e| *e != lower).unwrap_or("").to_string();
        let file = rel(&root, p);
        let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        scanned += 1;
        let mut add_pickle = |findings: &mut Vec<Finding>, imports: &mut Vec<Json>, where_: &str, scan: PickleScan| {
            pickles += 1;
            let mut worst = Severity::Info;
            for i in &scan.imports {
                let sev = if i.module == "?" { Severity::Review } else { classify(&i.module, &i.name) };
                worst = worst.max(sev);
                imports.push(obj! { "file" => where_.to_string(), "module" => i.module.clone(), "name" => i.name.clone(), "count" => i.count as i64, "severity" => sev.word() });
                if sev == Severity::Danger {
                    findings.push(Finding { severity: sev, file: where_.to_string(), kind: "pickle", what: format!("imports {}.{} — loading this file with pickle/torch.load runs it", i.module, i.name) });
                }
            }
            let unknown: Vec<String> = scan.imports.iter().filter(|i| i.module == "?" || classify(&i.module, &i.name) == Severity::Review).map(|i| format!("{}.{}", i.module, i.name)).collect();
            if !unknown.is_empty() {
                findings.push(Finding { severity: Severity::Review, file: where_.to_string(), kind: "pickle", what: format!("imports code that is not on the known-safe lists: {}", unknown.iter().take(6).cloned().collect::<Vec<_>>().join(", ")) });
            }
            if let Some(e) = &scan.error {
                findings.push(Finding { severity: Severity::Review, file: where_.to_string(), kind: "pickle", what: format!("could not be read to the end ({e}); what follows was not checked") });
            }
            if worst == Severity::Info && scan.error.is_none() {
                findings.push(Finding { severity: Severity::Info, file: where_.to_string(), kind: "pickle", what: format!("pickle with {} imports, all plain data or known library classes ({} calls while loading); torch.load(weights_only=True) would accept the torch ones", scan.imports.len(), scan.calls) });
            }
        };
        let head = read_head(p, 16);
        if head.starts_with(b"PK\x03\x04") {
            // Zips: PyTorch checkpoints (…/data.pkl), .keras (config.json), .npz.
            if let Ok(blob) = modeldive_core::blob::Blob::open(p) {
                if let Ok(zip) = modeldive_core::readers::zip::Zip::open(&blob) {
                    for e in &zip.entries {
                        let en = e.name.to_lowercase();
                        if en.ends_with(".pkl") || en.ends_with("/data") && ext == "pt" {
                            match e.read_all(&blob) {
                                Ok(bytes) => add_pickle(&mut findings, &mut imports, &format!("{file} › {}", e.name), scan_pickle(&bytes, 0)),
                                Err(err) => findings.push(Finding { severity: Severity::Review, file: file.clone(), kind: "pickle", what: format!("{} could not be read: {err}", e.name) }),
                            }
                        } else if en.ends_with(".npy") {
                            if let Ok(bytes) = e.read_all(&blob) {
                                npy(&bytes, &format!("{file} › {}", e.name), &mut findings, &mut |f, i, w, s| add_pickle(f, i, w, s), &mut imports);
                            }
                        } else if ext == "keras" && en == "config.json" {
                            if let Ok(bytes) = e.read_all(&blob) {
                                keras_lambda(&String::from_utf8_lossy(&bytes), &file, &mut findings);
                            }
                        } else if en.ends_with(".py") {
                            findings.push(Finding { severity: Severity::Review, file: format!("{file} › {}", e.name), kind: "code", what: "Python source inside the archive".into() });
                        }
                    }
                }
            }
        } else if head.first() == Some(&0x80) && (PICKLE_EXT.contains(&ext.as_str()) || ext.is_empty()) || matches!(ext.as_str(), "pkl" | "pickle") && !head.is_empty() {
            let bytes = read_head(p, 256 << 20);
            let mut s = scan_pickle(&bytes, 0);
            if bytes.len() as u64 == 256 << 20 && s.error.is_some() && size > bytes.len() as u64 {
                s.error = None;
                notes.push(format!("{file}: only the first 256 MB were read"));
            }
            add_pickle(&mut findings, &mut imports, &file, s);
        } else if ext == "joblib" && (head.starts_with(b"ZF") || head.first() == Some(&0x78) || head.starts_with(&[0x1f, 0x8b]) || head.starts_with(&[0xfd, b'7', b'z']) || head.starts_with(b"BZh")) {
            findings.push(Finding { severity: Severity::Review, file: file.clone(), kind: "pickle", what: "compressed joblib pickle: it was not decompressed, so its imports were not checked; joblib.load runs whatever it imports".into() });
        } else if head.starts_with(b"\x93NUMPY") {
            let bytes = read_head(p, 64 << 20);
            npy(&bytes, &file, &mut findings, &mut |f, i, w, s| add_pickle(f, i, w, s), &mut imports);
        } else if ext == "safetensors" {
            safetensors_header(p, size, &file, &mut findings);
        } else if matches!(ext.as_str(), "h5" | "hdf5" | "keras") && head.starts_with(b"\x89HDF") {
            // The Keras model config is a JSON string attribute; look for it near both ends.
            let mut text = String::from_utf8_lossy(&read_head(p, 8 << 20)).into_owned();
            if size > 16 << 20 {
                text.push_str(&String::from_utf8_lossy(&read_at(p, size - (8 << 20), 8 << 20)));
                notes.push(format!("{file}: the first and last 8 MB were searched for Keras layer configs"));
            }
            keras_lambda(&text, &file, &mut findings);
        } else if ext == "py" {
            findings.push(Finding { severity: Severity::Review, file: file.clone(), kind: "code", what: "Python code shipped with the model: transformers runs it when loading with trust_remote_code=True".into() });
        } else if SCRIPT_EXT.contains(&ext.as_str()) || head.starts_with(b"\x7fELF") || head.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]) || head.starts_with(&[0xca, 0xfe, 0xba, 0xbe]) || head.starts_with(b"MZ") {
            findings.push(Finding { severity: Severity::Review, file: file.clone(), kind: "executable", what: "a script or program in the model folder (not needed to load weights)".into() });
        } else if lower == "config.json" || lower == "tokenizer_config.json" || lower.ends_with(".jinja") || lower == "chat_template.json" {
            let text = String::from_utf8_lossy(&read_head(p, 8 << 20)).into_owned();
            if let Ok(j) = Json::parse(&text) {
                if let Some(map) = j.get("auto_map") {
                    let targets: Vec<String> = map.as_object().map(|o| o.iter().map(|(k, v)| format!("{k} → {}", v.as_str().map(String::from).unwrap_or_else(|| v.to_compact()))).collect()).unwrap_or_default();
                    findings.push(Finding { severity: Severity::Review, file: file.clone(), kind: "code", what: format!("auto_map points at custom code ({}): loading with trust_remote_code=True runs it", targets.join("; ")) });
                }
                templates(&j, &file, &mut findings);
            } else if lower.ends_with(".jinja") {
                template_check(&text, &file, &mut findings);
            }
        }
    }
    if let Some(meta) = extra {
        templates(meta, "metadata", &mut findings);
    }
    findings.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.file.cmp(&b.file)));
    let worst = findings.iter().map(|f| f.severity).max().unwrap_or(Severity::Info);
    let verdict = match worst {
        Severity::Danger => "danger",
        Severity::Review => "review",
        Severity::Info => "clean",
    };
    let count = |s: Severity| findings.iter().filter(|f| f.severity == s).count() as i64;
    obj! {
        "verdict" => verdict,
        "path" => path.display().to_string(),
        "files_scanned" => scanned as i64,
        "pickles" => pickles as i64,
        "danger" => count(Severity::Danger), "review" => count(Severity::Review), "info" => count(Severity::Info),
        "findings" => Json::Array(findings.iter().map(|f| obj! { "severity" => f.severity.word(), "file" => f.file.clone(), "kind" => f.kind, "what" => f.what.clone() }).collect()),
        "imports" => Json::Array(imports),
        "notes" => Json::Array(notes.into_iter().map(Json::from).collect()),
    }
}

fn read_head(p: &Path, n: usize) -> Vec<u8> {
    read_at(p, 0, n)
}

fn read_at(p: &Path, at: u64, n: usize) -> Vec<u8> {
    use std::io::{Read, Seek};
    let Ok(mut f) = std::fs::File::open(p) else { return Vec::new() };
    if f.seek(std::io::SeekFrom::Start(at)).is_err() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let _ = f.take(n as u64).read_to_end(&mut out);
    out
}

type AddPickle<'a> = dyn FnMut(&mut Vec<Finding>, &mut Vec<Json>, &str, PickleScan) + 'a;

fn npy(bytes: &[u8], file: &str, findings: &mut Vec<Finding>, add: &mut AddPickle, imports: &mut Vec<Json>) {
    if bytes.len() < 10 {
        return;
    }
    let major = bytes[6];
    let (hlen, start) = if major == 1 { (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10) } else if bytes.len() >= 12 { (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12) } else { return };
    let header = String::from_utf8_lossy(bytes.get(start..start + hlen).unwrap_or(&[]));
    if header.contains("'|O'") || header.contains("\"|O\"") {
        findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "pickle", what: "NumPy object array: its values are a pickle (numpy.load needs allow_pickle=True)".into() });
        add(findings, imports, file, scan_pickle(bytes, start + hlen));
    }
}

fn keras_lambda(text: &str, file: &str, findings: &mut Vec<Finding>) {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    for layer in ["Lambda", "TFOpLambda"] {
        if compact.contains(&format!("\"class_name\":\"{layer}\"")) {
            let sev = if layer == "Lambda" { Severity::Danger } else { Severity::Info };
            let what = if layer == "Lambda" { "Keras Lambda layer: it holds Python bytecode that runs when the model is loaded (safe_mode=False) or called".to_string() } else { "Keras TFOpLambda layers (TensorFlow ops by name, no Python code)".to_string() };
            findings.push(Finding { severity: sev, file: file.into(), kind: "keras", what });
        }
    }
    if compact.contains("\"registered_name\":") && compact.contains("\"module\":\"") {
        let custom = compact.split("\"module\":\"").skip(1).filter_map(|s| s.split('"').next()).filter(|m| !m.starts_with("keras") && !m.starts_with("tensorflow") && !m.is_empty()).map(String::from).collect::<std::collections::BTreeSet<_>>();
        if !custom.is_empty() {
            findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "keras", what: format!("custom Keras objects from {}: loading imports that code", custom.into_iter().take(5).collect::<Vec<_>>().join(", ")) });
        }
    }
}

fn templates(j: &Json, file: &str, findings: &mut Vec<Finding>) {
    fn walk(j: &Json, key: &str, out: &mut Vec<String>) {
        match j {
            Json::Str(s) if key.contains("chat_template") => out.push(s.clone()),
            Json::Array(a) => a.iter().for_each(|v| walk(v, key, out)),
            Json::Object(o) => o.iter().for_each(|(k, v)| walk(v, if key.contains("chat_template") { key } else { k }, out)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk(j, "", &mut found);
    for t in found {
        template_check(&t, file, findings);
    }
}

fn template_check(t: &str, file: &str, findings: &mut Vec<Finding>) {
    const BAD: &[&str] = &["__class__", "__globals__", "__subclasses__", "__builtins__", "__import__", "__mro__", "__base__", "__init__", "popen", "os.system", "subprocess", "eval(", "exec(", "self._TemplateReference", "cycler.", "joiner.", "namespace.__", "lipsum"];
    let hits: Vec<&str> = BAD.iter().copied().filter(|b| t.contains(b)).collect();
    if hits.is_empty() {
        findings.push(Finding { severity: Severity::Info, file: file.into(), kind: "template", what: format!("chat template ({} characters) with no reach into Python internals", t.chars().count()) });
    } else {
        findings.push(Finding { severity: Severity::Danger, file: file.into(), kind: "template", what: format!("chat template reaches into Python internals ({}): a sandbox escape in Jinja runtimes", hits.join(", ")) });
    }
}

fn safetensors_header(p: &Path, size: u64, file: &str, findings: &mut Vec<Finding>) {
    let head = read_head(p, 8);
    if head.len() < 8 {
        findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "format", what: "safetensors file shorter than its header".into() });
        return;
    }
    let n = u64::from_le_bytes(head[..8].try_into().unwrap());
    if n > 100 << 20 || n + 8 > size {
        findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "format", what: format!("safetensors header length {n} does not fit the file ({size} bytes)") });
        return;
    }
    let text = String::from_utf8_lossy(&read_at(p, 8, n as usize)).into_owned();
    let Ok(j) = Json::parse(&text) else {
        findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "format", what: "safetensors header is not valid JSON".into() });
        return;
    };
    let data = size - 8 - n;
    let mut bad = 0;
    let mut tensors = 0;
    for (k, v) in j.as_object().unwrap_or(&[]) {
        if k == "__metadata__" {
            continue;
        }
        tensors += 1;
        let offs: Vec<u64> = v.get("data_offsets").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|x| x.max(0) as u64).collect()).unwrap_or_default();
        if offs.len() != 2 || offs[0] > offs[1] || offs[1] > data {
            bad += 1;
        }
    }
    if bad > 0 {
        findings.push(Finding { severity: Severity::Review, file: file.into(), kind: "format", what: format!("{bad} of {tensors} tensors point outside the file's data") });
    } else {
        findings.push(Finding { severity: Severity::Info, file: file.into(), kind: "format", what: format!("safetensors: data only, {tensors} tensors inside the file") });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_imports() {
        assert_eq!(classify("posix", "system"), Severity::Danger);
        assert_eq!(classify("builtins", "eval"), Severity::Danger);
        assert_eq!(classify("builtins", "set"), Severity::Info);
        assert_eq!(classify("torch._utils", "_rebuild_tensor_v2"), Severity::Info);
        assert_eq!(classify("torch", "FloatStorage"), Severity::Info);
        assert_eq!(classify("mypackage.evil", "Thing"), Severity::Review);
    }

    #[test]
    fn finds_globals_in_both_encodings() {
        // protocol 2: GLOBAL 'os system', protocol 4: STACK_GLOBAL with memoised strings.
        let p2 = b"\x80\x02cposix\nsystem\nq\x00X\x02\x00\x00\x00idq\x01\x85q\x02Rq\x03.";
        let s = scan_pickle(p2, 0);
        assert_eq!(s.imports[0].module, "posix");
        assert_eq!(s.calls, 1);
        let p4 = b"\x80\x04\x95\x1c\x00\x00\x00\x00\x00\x00\x00\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x94\x8c\x011\x94\x85\x94R\x94.";
        let s = scan_pickle(p4, 0);
        assert!(s.error.is_none(), "{:?}", s.error);
        assert_eq!((s.imports[0].module.as_str(), s.imports[0].name.as_str()), ("builtins", "eval"));
    }
}
