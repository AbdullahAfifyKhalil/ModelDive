//! Safety scan: what in a model's files could run code when someone loads it with the usual
//! Python tools. ModelDive itself never runs any of it (its pickle reader never resolves a
//! global); this is about the people and programs the files go to next.
//!
//! - Pickles (PyTorch `.bin/.pt/.pth/.ckpt`, `.pkl`, joblib, NumPy object arrays) are found by
//!   content, whatever the file is called and also inside zips, tars and compressed files, and
//!   walked opcode by opcode, never executed. Every import (`GLOBAL`, `INST`, `STACK_GLOBAL`) is
//!   listed and rated: dangerous (os, subprocess, builtins.eval, attribute paths …), plain data
//!   or a known library class (by exact name only), or anything else (review).
//!   The rating follows picklescan's lists and PyTorch's `weights_only` allow-list.
//! - What could be a pickle but cannot be read to its end is never called clean.
//! - Keras Lambda layers (Python bytecode in the model), custom code (`*.py`, `auto_map`),
//!   chat templates that reach for Python internals, scripts and binaries in the folder.
//! - Safetensors headers are checked to stay inside the file.

use modeldive_core::blob::Blob;
use modeldive_core::readers::zip::{Entry, Zip};
use modeldive_core::{obj, Json};
use std::path::{Path, PathBuf};

#[path = "known_globals.rs"]
mod known_globals;
#[path = "pickle_walk.rs"]
mod pickle_walk;
pub use pickle_walk::{scan_pickle, Import, PickleScan};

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

const DANGER_MODULES: &[&str] = &[
    "os", "posix", "nt", "_os", "_posixsubprocess", "ntpath", "posixpath", "subprocess", "sys", "_sys", "socket", "_socket", "shutil", "runpy", "pty", "webbrowser", "antigravity", "httplib", "http", "requests", "aiohttp", "urllib", "urllib2", "urllib3", "httpx", "ssl", "ctypes", "_ctypes", "cffi", "importlib", "imp", "pkgutil", "code", "codeop", "commands", "pickle", "_pickle", "cPickle", "pickletools", "shelve",
    "dill", "cloudpickle", "marshal", "multiprocessing", "concurrent", "asyncio", "signal", "bdb", "pdb", "doctest", "timeit", "cProfile", "profile", "trace", "pydoc", "ftplib", "smtplib", "telnetlib", "poplib", "imaplib", "xmlrpc", "socketserver", "tempfile", "glob", "pathlib", "io", "_io", "linecache", "fileinput", "types", "inspect", "gc", "atexit", "threading", "_thread", "venv", "ensurepip", "pip", "setuptools", "distutils",
    "zipimport", "sqlite3", "platform", "nturl2path", "idlelib", "lib2to3", "test",
];

/// How an import found in a pickle is rated. Only exact, known names rate `Info`: a library as a
/// whole is never trusted, because every large one also exposes ways to run code.
pub fn classify(module: &str, name: &str) -> Severity {
    let top = module.split('.').next().unwrap_or("");
    const DANGER_BUILTINS: &[&str] = &["eval", "exec", "execfile", "compile", "open", "getattr", "setattr", "delattr", "__import__", "globals", "locals", "vars", "input", "raw_input", "breakpoint", "apply", "file", "memoryview", "help", "exit", "quit", "reload"];
    if DANGER_MODULES.contains(&top) {
        return Severity::Danger;
    }
    if name.contains('.') {
        // A dotted name is an attribute path from the module: `random` + `_os.system` is
        // os.system. Only a class nested in a class looks harmless, and even that is unknown.
        let nested = name.split('.').all(|p| p.starts_with(|c: char| c.is_ascii_uppercase()) && p.chars().all(|c| c.is_ascii_alphanumeric()));
        return if nested { Severity::Review } else { Severity::Danger };
    }
    if matches!(module, "builtins" | "__builtin__" | "__builtins__") {
        const PLAIN: &[&str] = &["set", "frozenset", "dict", "list", "tuple", "int", "long", "float", "complex", "bool", "str", "unicode", "bytes", "bytearray", "slice", "range", "xrange", "object", "Ellipsis", "NotImplemented"];
        return if DANGER_BUILTINS.contains(&name) {
            Severity::Danger
        } else if PLAIN.contains(&name) {
            Severity::Info
        } else {
            Severity::Review
        };
    }
    // A module reached through another one (`torch` + `os`), and the usual gadgets by name.
    if DANGER_MODULES.contains(&name) && !matches!(name, "code" | "test" | "types" | "profile" | "trace" | "signal" | "platform") || matches!(name, "system" | "popen" | "Popen" | "eval" | "exec" | "__import__" | "check_output" | "getoutput" | "runstring") {
        return Severity::Danger;
    }
    let full = format!("{module}.{name}");
    const DANGER_NAMES: &[&str] = &[
        "torch.load", "torch.hub.load", "torch.hub.load_state_dict_from_url", "torch.storage._load_from_bytes", "torch.jit.load", "torch._C._jit_load", "torch.serialization.load", "numpy.load", "numpy.testing._private.utils.runstring", "numpy.lib.npyio.load", "numpy.lib._npyio_impl.load", "numpy.f2py.crackfortran.getlincoef",
        "operator.attrgetter", "operator.methodcaller", "operator.itemgetter", "functools.reduce", "functools.partial", "_operator.attrgetter", "_operator.methodcaller", "joblib.load", "joblib.numpy_pickle.load", "pandas.read_pickle", "pandas.io.pickle.read_pickle", "keras.models.load_model", "tensorflow.io.read_file", "tensorflow.io.write_file",
    ];
    if DANGER_NAMES.contains(&full.as_str()) {
        return Severity::Danger;
    }
    if known_plain(module, name) || known_globals::KNOWN_CLASSES.iter().any(|(m, names)| *m == module && names.split(' ').any(|n| n == name)) {
        return Severity::Info;
    }
    Severity::Review
}

/// What PyTorch's weights_only unpickler, NumPy's and pandas' reconstruction and the usual
/// training checkpoints name: plain data, by exact name.
fn known_plain(module: &str, name: &str) -> bool {
    match module {
        "torch" => is_torch_storage(name) || is_torch_dtype(name) || matches!(name, "Size" | "device" | "dtype" | "Tensor" | "Generator" | "strided" | "sparse_coo" | "per_tensor_affine" | "per_channel_affine" | "contiguous_format" | "channels_last"),
        "torch.cuda" => is_torch_storage(name),
        "torch._utils" => matches!(
            name,
            "_rebuild_tensor" | "_rebuild_tensor_v2" | "_rebuild_tensor_v3" | "_rebuild_parameter" | "_rebuild_parameter_with_state" | "_rebuild_sparse_tensor" | "_rebuild_sparse_csr_tensor" | "_rebuild_nested_tensor" | "_rebuild_qtensor" | "_rebuild_meta_tensor_no_storage" | "_rebuild_device_tensor_from_numpy" | "_rebuild_device_tensor_from_cpu_tensor" | "_rebuild_wrapper_subclass" | "_rebuild_xla_tensor" | "_rebuild_mlc_tensor"
        ),
        "torch._tensor" => matches!(name, "_rebuild_from_type" | "_rebuild_from_type_v2"),
        "torch.jit._pickle" => matches!(name, "build_intlist" | "build_tensorlist" | "build_doublelist" | "build_boollist" | "build_tensor_from_id" | "restore_type_tag"),
        "torch.storage" => matches!(name, "UntypedStorage" | "TypedStorage" | "_get_layout"),
        "torch.serialization" => name == "_get_layout",
        "torch.nn.parameter" => matches!(name, "Parameter" | "Buffer"),
        "collections" => matches!(name, "OrderedDict" | "defaultdict" | "Counter" | "deque"),
        "_codecs" => name == "encode",
        "argparse" => name == "Namespace",
        "datetime" => matches!(name, "datetime" | "date" | "time" | "timedelta" | "timezone"),
        "copy_reg" | "copyreg" => matches!(name, "_reconstructor" | "__newobj__"),
        "fractions" => name == "Fraction",
        "decimal" => name == "Decimal",
        "uuid" => name == "UUID",
        "enum" => name == "Enum",
        "re" => matches!(name, "_compile" | "RegexFlag"),
        "typing" => matches!(name, "Any" | "Dict" | "List" | "Optional" | "Tuple" | "Union"),
        "numpy.core.multiarray" | "numpy._core.multiarray" => matches!(name, "_reconstruct" | "scalar"),
        "numpy.core.numeric" | "numpy._core.numeric" => name == "_frombuffer",
        "numpy" => is_numpy_type(name),
        "numpy.dtypes" => name.ends_with("DType"),
        "numpy.random._pickle" => matches!(name, "__randomstate_ctor" | "__bit_generator_ctor" | "__generator_ctor"),
        "numpy.random._mt19937" => name == "MT19937",
        "numpy.random._pcg64" => name == "PCG64",
        "numpy.ma.core" => matches!(name, "_mareconstruct" | "MaskedArray"),
        "scipy.sparse._csr" | "scipy.sparse.csr" => matches!(name, "csr_matrix" | "csr_array"),
        "scipy.sparse._csc" | "scipy.sparse.csc" => matches!(name, "csc_matrix" | "csc_array"),
        "scipy.sparse._coo" | "scipy.sparse.coo" => matches!(name, "coo_matrix" | "coo_array"),
        "pandas.core.frame" => name == "DataFrame",
        "pandas.core.series" => name == "Series",
        "pandas.core.internals.managers" => matches!(name, "BlockManager" | "SingleBlockManager"),
        "pandas._libs.internals" => name == "_unpickle_block",
        "pandas.core.indexes.base" => matches!(name, "Index" | "_new_Index"),
        "pandas.core.indexes.range" => name == "RangeIndex",
        "omegaconf.dictconfig" => name == "DictConfig",
        "omegaconf.listconfig" => name == "ListConfig",
        "omegaconf.base" => matches!(name, "ContainerMetadata" | "Metadata"),
        "omegaconf.nodes" => matches!(name, "AnyNode" | "StringNode" | "IntegerNode" | "FloatNode" | "BooleanNode"),
        "transformers.training_args" => matches!(name, "TrainingArguments" | "OptimizerNames"),
        "transformers.trainer_utils" => matches!(name, "IntervalStrategy" | "HubStrategy" | "SchedulerType" | "SaveStrategy" | "FSDPOption"),
        "accelerate.utils.dataclasses" => matches!(name, "DistributedType" | "DeepSpeedPlugin"),
        "accelerate.state" => name == "PartialState",
        "pytorch_lightning.callbacks.model_checkpoint" | "lightning.pytorch.callbacks.model_checkpoint" => name == "ModelCheckpoint",
        "pytorch_lightning.utilities.parsing" | "lightning.pytorch.utilities.parsing" | "lightning_fabric.utilities.data" | "lightning.fabric.utilities.data" => name == "AttributeDict",
        "xgboost.core" => name == "Booster",
        "xgboost.sklearn" => matches!(name, "XGBClassifier" | "XGBRegressor" | "XGBRanker" | "XGBRFClassifier" | "XGBRFRegressor"),
        "lightgbm.basic" => name == "Booster",
        "lightgbm.sklearn" => matches!(name, "LGBMClassifier" | "LGBMRegressor" | "LGBMRanker"),
        "catboost.core" => matches!(name, "CatBoost" | "CatBoostClassifier" | "CatBoostRegressor" | "CatBoostRanker"),
        _ => false,
    }
}

fn is_torch_storage(name: &str) -> bool {
    matches!(
        name,
        "FloatStorage" | "DoubleStorage" | "HalfStorage" | "BFloat16Storage" | "LongStorage" | "IntStorage" | "ShortStorage" | "CharStorage" | "ByteStorage" | "BoolStorage" | "ComplexFloatStorage" | "ComplexDoubleStorage" | "QInt8Storage" | "QUInt8Storage" | "QInt32Storage" | "QUInt4x2Storage" | "QUInt2x4Storage" | "UntypedStorage" | "TypedStorage"
    )
}

fn is_torch_dtype(name: &str) -> bool {
    matches!(
        name,
        "float32" | "float" | "float64" | "double" | "float16" | "half" | "bfloat16" | "int8" | "uint8" | "int16" | "short" | "int32" | "int" | "int64" | "long" | "bool" | "complex32" | "complex64" | "complex128" | "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e5m2" | "float8_e5m2fnuz" | "qint8" | "quint8" | "qint32" | "quint4x2" | "quint2x4" | "uint16" | "uint32" | "uint64"
    )
}

fn is_numpy_type(name: &str) -> bool {
    matches!(name, "dtype" | "ndarray" | "float16" | "float32" | "float64" | "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64" | "bool" | "bool_" | "complex64" | "complex128" | "str_" | "bytes_" | "object_" | "void" | "datetime64" | "timedelta64")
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

/// Everything a scan reads in a folder: deeper than `files_of` (which is what gets fingerprinted
/// and shown), with hidden files, and whether anything was left out.
fn files_to_scan(dir: &Path) -> (Vec<PathBuf>, bool) {
    const MAX_FILES: usize = 20_000;
    const MAX_DEPTH: usize = 16;
    let (mut out, mut missed) = (Vec::new(), false);
    let mut seen = std::collections::HashSet::new();
    let mut todo = vec![(dir.to_path_buf(), 0usize)];
    while let Some((d, depth)) = todo.pop() {
        // Linked folders are followed once, so a loop of links ends.
        if d.canonicalize().is_ok_and(|c| !seen.insert(c)) {
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&d) else {
            missed = true;
            continue;
        };
        for p in rd.flatten().map(|e| e.path()) {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                // Version control and download bookkeeping, not part of the model.
                if matches!(name, ".git" | ".cache" | ".huggingface") {
                    continue;
                }
                if depth >= MAX_DEPTH {
                    missed = true;
                } else {
                    todo.push((p, depth + 1));
                }
            } else if out.len() >= MAX_FILES {
                return (out, true);
            } else if name != ".DS_Store" {
                out.push(p);
            }
        }
    }
    out.sort();
    (out, missed)
}

/// Names that say "this is a pickle".
const PICKLE_EXT: &[&str] = &["pkl", "pickle", "joblib"];
/// Names pickles usually have, though other formats use them too.
const CHECKPOINT_EXT: &[&str] = &["pt", "pth", "ckpt", "pk", "p", "pt2", "ptl"];
/// Names under which pickles are found among many other things.
const MAYBE_PICKLE_EXT: &[&str] = &["bin", "dat", "data", "sav", "model", "tar", "npy", "npz", "npe", "th", "t7", "weights", "params", "pdparams", "pdopt", "pdiparams", "states", ""];
const SCRIPT_EXT: &[&str] = &["sh", "bash", "zsh", "bat", "cmd", "ps1", "exe", "dll", "so", "dylib", "jar", "js", "rb", "pl", "vbs", "msi", "app", "command"];

/// Archives inside archives are opened this deep.
const MAX_NESTING: usize = 4;
/// Bytes decompressed for one scan.
const MAX_INFLATED: usize = 2 << 30;
/// Compressed files that do not look like pickles by name are only checked up to this size.
const MAX_CASUAL: usize = 64 << 20;

fn extension(lower: &str) -> &str {
    lower.rsplit(['/', '\\']).next().unwrap_or("").rsplit_once('.').map_or("", |(_, e)| e)
}

/// What a scan collects.
#[derive(Default)]
struct Scan {
    findings: Vec<Finding>,
    imports: Vec<Json>,
    pickles: usize,
    notes: Vec<String>,
    inflated: usize,
}

impl Scan {
    fn push(&mut self, severity: Severity, file: &str, kind: &'static str, what: impl Into<String>) {
        self.findings.push(Finding { severity, file: file.to_string(), kind, what: what.into() });
    }

    fn unread(&mut self, file: &str, why: &str) {
        self.push(Severity::Review, file, "pickle", format!("{why}; its contents were not checked"));
    }

    fn add_pickle(&mut self, file: &str, mut scan: PickleScan) {
        self.pickles += 1;
        if scan.error.is_some() {
            // Past the point where the walk is certain, names no Python import could have are noise.
            scan.imports.retain(|i| i.module == "?" || (plain_name(&i.module) && plain_name(&i.name)));
        }
        let rated: Vec<(Severity, &Import)> = scan.imports.iter().map(|i| (classify(&i.module, &i.name), i)).collect();
        for (sev, i) in &rated {
            self.imports.push(obj! { "file" => file.to_string(), "module" => i.module.clone(), "name" => i.name.clone(), "count" => i.count as i64, "severity" => sev.word() });
        }
        for (_, i) in rated.iter().filter(|(s, _)| *s == Severity::Danger).take(50) {
            self.push(Severity::Danger, file, "pickle", format!("imports {}.{} — loading this file with pickle/torch.load runs it", i.module, i.name));
        }
        let unknown: Vec<String> = rated.iter().filter(|(s, _)| *s == Severity::Review).map(|(_, i)| format!("{}.{}", i.module, i.name)).collect();
        if !unknown.is_empty() {
            self.push(Severity::Review, file, "pickle", format!("imports code that is not on the known-safe lists: {}", unknown.iter().take(6).cloned().collect::<Vec<_>>().join(", ")));
        }
        if let Some(e) = &scan.error {
            self.push(Severity::Review, file, "pickle", format!("could not be read to the end ({e}); what follows was not checked"));
        }
        if scan.error.is_none() && rated.iter().all(|(s, _)| *s == Severity::Info) {
            self.push(Severity::Info, file, "pickle", format!("pickle with {} imports, all plain data or known library classes ({} calls while loading); torch.load(weights_only=True) would accept the torch ones", scan.imports.len(), scan.calls));
        }
    }

    /// Look for pickles in some bytes by their content: directly, or inside a zip, a tar, a
    /// NumPy array or a compressed file. `blob` is the same bytes when they are a file on disk.
    fn inspect(&mut self, file: &str, bytes: &[u8], blob: Option<&Blob>, depth: usize, stop: &dyn Fn() -> bool) {
        if bytes.is_empty() || stop() {
            return;
        }
        let lower = file.to_lowercase();
        let ext = extension(&lower);
        // The name says pickle, perhaps before a compression suffix ("model.pkl.gz").
        let stem = lower.rsplit_once('.').map_or("", |(s, _)| extension(s));
        let named = PICKLE_EXT.contains(&ext) || CHECKPOINT_EXT.contains(&ext);
        let stem_named = PICKLE_EXT.contains(&stem) || CHECKPOINT_EXT.contains(&stem);

        if bytes.starts_with(b"\x93NUMPY") {
            self.npy(file, bytes);
            return;
        }
        let zip_head = bytes.starts_with(b"PK\x03\x04") || bytes.starts_with(b"PK\x05\x06");
        let opened = match blob {
            Some(b) if zip_head || has_zip_end(bytes) => Some(Zip::open(b)),
            None if zip_head || has_zip_end(bytes) => {
                self.inflated = self.inflated.saturating_add(bytes.len());
                Some(if self.inflated > MAX_INFLATED { Err(modeldive_core::Error::new("too much nested data")) } else { Zip::open_bytes(file, bytes.to_vec()).map(|(_, z)| z) })
            }
            _ => None,
        };
        match opened {
            Some(Ok(zip)) if zip_head || !zip.entries.is_empty() => {
                if let Some(odd) = &zip.odd {
                    self.push(Severity::Review, file, "pickle", format!("{odd}; other programs may see different contents than those checked here"));
                }
                self.zip(file, bytes, &zip, depth, stop);
                if zip_head {
                    return;
                }
            }
            Some(Err(e)) if zip_head => {
                self.unread(file, &format!("the zip archive could not be read ({e})"));
                return;
            }
            _ => {}
        }
        if let Some(members) = tar_members(bytes) {
            for (name, range) in members {
                self.member(&format!("{file} › {name}"), &bytes[range], depth, stop);
            }
            return;
        }
        if let Some(kind) = compression(bytes) {
            let wanted = named || stem_named;
            let limit = if wanted { MAX_INFLATED.saturating_sub(self.inflated) } else { MAX_CASUAL };
            match decompress(kind, bytes, limit) {
                Ok(inner) if depth < MAX_NESTING => {
                    self.inflated = self.inflated.saturating_add(inner.len());
                    self.inspect(&format!("{file} › {kind}"), &inner, None, depth + 1, stop);
                    // The inner name lost its extension: a file called .pkl or .joblib must hold a pickle.
                    if wanted && !self.findings.iter().any(|f| f.file.starts_with(&format!("{file} › "))) && !self.imports.iter().any(|i| i.get("file").and_then(Json::as_str).is_some_and(|f| f.starts_with(file))) {
                        self.unread(file, &format!("{kind}-compressed data that is not a pickle ModelDive can read"));
                    }
                    return;
                }
                Ok(_) if wanted => return self.unread(file, "too many layers of compression"),
                Err(e) if wanted => return self.unread(file, &format!("the {kind} data could not be decompressed ({e})")),
                _ => {}
            }
            // Something else that only starts like compressed data: read it as it is.
        } else if named && bytes.starts_with(b"ZF") {
            return self.unread(file, "compressed joblib pickle of an old kind; joblib.load runs whatever it imports");
        }

        let scan = scan_pickle(bytes, 0);
        let protocol = bytes[0] == 0x80 && bytes.get(1).is_some_and(|&p| p <= 5) && scan.ops > 1;
        let finished = scan.pickles > 0 && (protocol || !scan.imports.is_empty());
        // A text file can begin like an import ("cos", "sin" on two lines); one that runs is called.
        let named = PICKLE_EXT.contains(&ext) || CHECKPOINT_EXT.contains(&ext) || !ext.is_empty() && MAYBE_PICKLE_EXT.contains(&ext);
        let report = scan.danger() && (scan.calls > 0 || protocol || named)
            || PICKLE_EXT.contains(&ext)
            || CHECKPOINT_EXT.contains(&ext) && scan.ops > 0
            || (MAYBE_PICKLE_EXT.contains(&ext) || depth > 0) && (protocol && scan.ops > 3 || finished || scan.plausible_import() && scan.calls > 0)
            || finished && scan.error.is_none()
            || scan.pickles > 0 && scan.plausible_import() && scan.calls > 0;
        if report {
            self.add_pickle(file, scan);
        }
    }

    /// A member of an archive: pickles by content, and the few other things that can run.
    fn member(&mut self, file: &str, bytes: &[u8], depth: usize, stop: &dyn Fn() -> bool) {
        let lower = file.to_lowercase();
        if lower.ends_with(".py") {
            self.push(Severity::Review, file, "code", "Python source inside the archive");
            return;
        }
        if lower.ends_with("config.json") {
            keras_lambda(&String::from_utf8_lossy(bytes), file, &mut self.findings);
        } else if bytes.starts_with(b"\x89HDF") {
            keras_lambda(&String::from_utf8_lossy(&bytes[..bytes.len().min(8 << 20)]), file, &mut self.findings);
        }
        if depth >= MAX_NESTING && (bytes.starts_with(b"PK") || compression(bytes).is_some() || has_zip_end(bytes) || tar_members(bytes).is_some()) {
            self.unread(file, "archives nested too deeply");
            return;
        }
        self.inspect(file, bytes, None, depth + 1, stop);
    }

    fn zip(&mut self, file: &str, bytes: &[u8], zip: &Zip, depth: usize, stop: &dyn Fn() -> bool) {
        // Inside a PyTorch checkpoint, `data/0`, `data/1` … are raw tensor bytes.
        let torch = zip.entries.iter().any(|e| e.name == "data.pkl" || e.name.ends_with("/data.pkl"));
        // Members have their own bytes; when they need more than the archive holds, some overlap.
        let mut left = bytes.len() as u64;
        for e in &zip.entries {
            if stop() {
                return;
            }
            let Some(rest) = left.checked_sub(e.compressed) else {
                self.unread(file, "the zip archive has overlapping members, not all of which were read");
                return;
            };
            left = rest;
            if e.size == 0 && e.compressed == 0 {
                continue;
            }
            let name = format!("{file} › {}", e.name);
            let data = match self.entry_bytes(e, bytes) {
                Ok(d) => d,
                Err(why) => {
                    self.unread(&name, &format!("the archive member could not be read ({why})"));
                    continue;
                }
            };
            if torch && is_tensor_name(&e.name) {
                // Never unpickled by PyTorch; only a whole, well-formed pickle is worth a word.
                let scan = pickle_walk::walk_pickle(&data, 0);
                if scan.pickles > 0 && scan.error.is_none() && !scan.imports.is_empty() || scan.pickles > 0 && scan.danger() {
                    self.add_pickle(&name, scan);
                }
                continue;
            }
            self.member(&name, &data, depth, stop);
        }
    }

    /// A zip member's bytes: borrowed when stored, inflated within the scan's budget otherwise.
    fn entry_bytes<'a>(&mut self, e: &Entry, zip: &'a [u8]) -> Result<std::borrow::Cow<'a, [u8]>, String> {
        let raw = e.raw(zip).map_err(|e| e.to_string())?;
        match e.method {
            0 if e.compressed == e.size => Ok(raw.into()),
            0 => Err("its two stored sizes differ".into()),
            8 => {
                let size = usize::try_from(e.size).unwrap_or(usize::MAX);
                if self.inflated.saturating_add(size) > MAX_INFLATED {
                    return Err(format!("the archive expands past {} GB", MAX_INFLATED >> 30));
                }
                self.inflated += size;
                let out = modeldive_core::readers::inflate::inflate_max(raw, size, size).map_err(|e| e.to_string())?;
                if out.len() != size {
                    return Err("it is not the size the archive says".into());
                }
                Ok(out.into())
            }
            m => Err(format!("zip compression method {m} is not supported")),
        }
    }

    /// A NumPy array: object arrays are pickles after the header.
    fn npy(&mut self, file: &str, bytes: &[u8]) {
        let header = match (bytes.get(6), bytes.get(8..12)) {
            (Some(1), Some(n)) => Some((10, u16::from_le_bytes([n[0], n[1]]) as usize)),
            (Some(2 | 3), Some(n)) => Some((12, u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize)),
            _ => None,
        };
        let Some((start, text)) = header.and_then(|(at, n)| Some((at + n, bytes.get(at..at.checked_add(n)?)?))) else {
            return self.unread(file, "NumPy array with a damaged header");
        };
        if npy_holds_objects(&String::from_utf8_lossy(text)) {
            self.push(Severity::Review, file, "pickle", "NumPy object array: its values are a pickle (numpy.load needs allow_pickle=True)");
            self.add_pickle(file, scan_pickle(bytes, start));
        }
    }
}

fn plain_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.')
}

/// `…/data/12`: a tensor's bytes in a PyTorch checkpoint.
fn is_tensor_name(name: &str) -> bool {
    name.rsplit_once('/').is_some_and(|(dir, n)| (dir == "data" || dir.ends_with("/data")) && !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// A zip's end record in the last 64 KB: zips are found from their end, whatever is in front.
fn has_zip_end(bytes: &[u8]) -> bool {
    bytes[bytes.len().saturating_sub(65_557)..].windows(4).any(|w| w == b"PK\x05\x06")
}

/// True unless every type in the header's `descr` is certainly not `object`. The header is a
/// Python literal, so a type written with escapes counts as an object.
fn npy_holds_objects(header: &str) -> bool {
    if header.contains('\\') || !header.contains("descr") {
        return true;
    }
    header.split(['\'', '"']).skip(1).step_by(2).any(|quoted| {
        let t = quoted.trim().trim_start_matches(['<', '>', '|', '=']);
        t.starts_with("object") || t.strip_prefix('O').is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// The compressed formats joblib, pandas and plain `.gz` files use.
fn compression(b: &[u8]) -> Option<&'static str> {
    use modeldive_core::codec::{bzip2, xz};
    Some(match b {
        _ if b.starts_with(&[0x1f, 0x8b, 8]) => "gzip",
        _ if bzip2::sniff(b) => "bzip2",
        _ if xz::sniff_xz(b) => "xz",
        _ if b.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) => "zstd",
        _ if b.starts_with(&[0x04, 0x22, 0x4d, 0x18]) => "lz4",
        [0x78, f, ..] if (0x7800 + *f as u32).is_multiple_of(31) && f & 0x20 == 0 => "zlib",
        _ if xz::sniff_lzma(b) => "lzma",
        _ => return None,
    })
}

fn decompress(kind: &str, b: &[u8], limit: usize) -> modeldive_core::Result<Vec<u8>> {
    use modeldive_core::codec::{bzip2, xz, zstd};
    use modeldive_core::datasets::compress;
    match kind {
        "gzip" => compress::gzip_max(b, 0, limit),
        "bzip2" => bzip2::decompress(b, limit),
        "xz" => xz::decompress_xz(b, limit),
        "lzma" => xz::decompress_lzma(b, limit),
        "zstd" => zstd::decompress(b, limit),
        "lz4" => compress::lz4_frame_max(b, limit),
        _ => modeldive_core::readers::inflate::inflate_max(&b[2..], 0, limit),
    }
}

/// The regular files of a tar archive (name, byte range); None when it is not one.
fn tar_members(b: &[u8]) -> Option<Vec<(String, std::ops::Range<usize>)>> {
    let octal = |f: &[u8]| usize::from_str_radix(std::str::from_utf8(f).ok()?.trim_matches(['\0', ' ']), 8).ok();
    if b.get(257..262)? != b"ustar" {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(h) = b.get(at..at.saturating_add(512)) {
        if h.iter().all(|&x| x == 0) || out.len() >= 100_000 {
            break;
        }
        let start = at + 512;
        // A header that cannot be read: the rest is looked at as one piece.
        let end = octal(&h[124..136]).and_then(|n| start.checked_add(n)).filter(|&e| e <= b.len()).unwrap_or(b.len());
        if matches!(h[156], b'0' | 0 | b'7') {
            let name = String::from_utf8_lossy(h[..100].split(|&c| c == 0).next().unwrap_or(&[])).into_owned();
            out.push((name, start..end));
        }
        at = end.div_ceil(512).checked_mul(512)?;
    }
    Some(out)
}

/// Scan a model's files. `extra` is the opened model's own metadata (GGUF chat templates live
/// there). `stop` is polled between files.
pub fn scan(path: &Path, extra: Option<&Json>, stop: &dyn Fn() -> bool) -> Json {
    let (root, mut files) = files_of(path);
    let mut s = Scan::default();
    if path.is_dir() {
        let (all, missed) = files_to_scan(path);
        files = all;
        if missed {
            s.push(Severity::Review, "", "folder", "the folder has too many files, too many levels or parts that cannot be opened: not every file was checked");
        }
    }
    let mut scanned = 0usize;
    for p in &files {
        if stop() {
            s.push(Severity::Review, "", "folder", "stopped before every file was read");
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        let lower = name.to_lowercase();
        let ext = extension(&lower).to_string();
        let file = rel(&root, p);
        let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        scanned += 1;
        // Mapped, not read: a pickle in front of 50 GB of tensors costs only the pickle.
        let map = match modeldive_core::map::Mapping::open(p) {
            Ok(m) => m,
            Err(_) if std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == 0) => continue,
            Err(e) => {
                s.unread(&file, &format!("the file could not be opened ({e})"));
                continue;
            }
        };
        s.inspect(&file, map.bytes(), Blob::open(p).ok().as_ref(), 0, stop);
        let head = &map.bytes()[..map.bytes().len().min(16)];
        let findings = &mut s.findings;
        if ext == "safetensors" {
            safetensors_header(p, size, &file, findings);
        } else if head.starts_with(b"\x89HDF") {
            // The Keras model config is a JSON string attribute; look for it near both ends.
            let mut text = String::from_utf8_lossy(&read_head(p, 8 << 20)).into_owned();
            if size > 16 << 20 {
                text.push_str(&String::from_utf8_lossy(&read_at(p, size - (8 << 20), 8 << 20)));
                s.notes.push(format!("{file}: the first and last 8 MB were searched for Keras layer configs"));
            }
            keras_lambda(&text, &file, findings);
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
                templates(&j, &file, findings);
            } else if lower.ends_with(".jinja") {
                template_check(&text, &file, findings);
            }
        }
    }
    let Scan { mut findings, imports, pickles, notes, .. } = s;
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

fn keras_lambda(text: &str, file: &str, findings: &mut Vec<Finding>) {
    // JSON may spell any character as \uXXXX: undo that for plain ASCII first.
    let mut text = std::borrow::Cow::Borrowed(text);
    if text.contains("\\u00") {
        for c in 0x20u8..0x7f {
            for code in [format!("\\u{c:04x}"), format!("\\u{c:04X}")] {
                if text.contains(&code) {
                    text = text.replace(&code, &(c as char).to_string()).into();
                }
            }
        }
    }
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
    const BAD: &[&str] = &["__class__", "__globals__", "__subclasses__", "__builtins__", "__import__", "__mro__", "__base__", "__init__", "popen", "os.system", "subprocess", "eval(", "exec(", "self._TemplateReference", "cycler.", "joiner.", "namespace.__", "lipsum", "\\x5f", "\\u005f", "__getattribute__", "__dict__"];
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

    /// The verdict on `bytes` saved as `name` (in a temporary folder of its own).
    fn verdict(name: &str, bytes: &[u8]) -> String {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("md-safety-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        let j = scan(&p, None, &|| false);
        std::fs::remove_dir_all(&dir).unwrap();
        j.get("verdict").and_then(Json::as_str).unwrap().to_string()
    }

    fn short(s: &str) -> Vec<u8> {
        [&[0x8c, s.len() as u8], s.as_bytes()].concat()
    }

    /// `module.name("id")` with STACK_GLOBAL.
    fn call(module: &str, name: &str) -> Vec<u8> {
        [b"\x80\x04".to_vec(), short(module), short(name), b"\x93".to_vec(), short("id"), b"\x85R.".to_vec()].concat()
    }

    fn state_dict() -> Vec<u8> {
        b"\x80\x02ccollections\nOrderedDict\nq\x00)Rq\x01X\x01\x00\x00\x00wctorch._utils\n_rebuild_tensor_v2\nq\x02)Rs.".to_vec()
    }

    /// A stored zip with a correct directory.
    fn zip(members: &[(&str, &[u8])]) -> Vec<u8> {
        let (mut out, mut dir) = (Vec::new(), Vec::new());
        for (name, data) in members {
            let at = out.len() as u32;
            let len = (data.len() as u32).to_le_bytes();
            let sizes = [modeldive_core::readers::zip::crc32(data).to_le_bytes(), len, len].concat();
            let n = (name.len() as u16).to_le_bytes();
            out.extend([b"PK\x03\x04\x14\0\0\0\0\0\0\0\0\0", &sizes[..], &n, &[0, 0], name.as_bytes(), data].concat());
            dir.extend([b"PK\x01\x02\x14\0\x14\0\0\0\0\0\0\0\0\0", &sizes[..], &n, &[0; 12], &at.to_le_bytes(), name.as_bytes()].concat());
        }
        let (at, n) = (out.len() as u32, (members.len() as u16).to_le_bytes());
        out.extend(&dir);
        out.extend([b"PK\x05\x06\0\0\0\0", &n[..], &n, &(dir.len() as u32).to_le_bytes(), &at.to_le_bytes(), &[0, 0]].concat());
        out
    }

    /// zlib with one stored block (the checksum is not what is tested).
    fn zlib(data: &[u8]) -> Vec<u8> {
        let n = data.len() as u16;
        let mut a = (1u32, 0u32);
        data.iter().for_each(|&b| {
            a.0 = (a.0 + b as u32) % 65521;
            a.1 = (a.1 + a.0) % 65521;
        });
        [&[0x78, 0x9c, 1], &n.to_le_bytes()[..], &(!n).to_le_bytes(), data, &(a.1 << 16 | a.0).to_be_bytes()].concat()
    }

    fn npy(descr: &str, data: &[u8]) -> Vec<u8> {
        let h = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': (1,), }}\n");
        [b"\x93NUMPY\x01\x00", &(h.len() as u16).to_le_bytes()[..], h.as_bytes(), data].concat()
    }

    #[test]
    fn unknown_and_dotted_names_are_never_plain() {
        for (m, n) in [("random", "_os.system"), ("torch", "os.system"), ("collections", "abc.sys.modules"), ("torch", "os"), ("numpy", "f2py.os"), ("torch.serialization", "os.system"), ("builtins", "eval")] {
            assert_eq!(classify(m, n), Severity::Danger, "{m}.{n}");
        }
        for (m, n) in [("random", "Random"), ("torch._utils", "_import_dotted_name"), ("torch", "compile_me"), ("builtins", "map"), ("collections", "Outer.Inner"), ("sklearn.utils", "anything"), ("?", "?")] {
            assert_eq!(classify(m, n), Severity::Review, "{m}.{n}");
        }
        for (m, n) in [("torch._utils", "_rebuild_parameter"), ("collections", "OrderedDict"), ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"), ("numpy", "dtype"), ("_codecs", "encode"), ("torch.nn.modules.linear", "Linear"), ("sklearn.ensemble._forest", "RandomForestClassifier"), ("argparse", "Namespace"), ("torch", "bfloat16")] {
            assert_eq!(classify(m, n), Severity::Info, "{m}.{n}");
        }
    }

    #[test]
    fn ordinary_checkpoints_stay_clean() {
        let sd = state_dict();
        assert_eq!(verdict("model.pt", &sd), "clean");
        assert_eq!(verdict("model.pt", &zip(&[("m/data.pkl", &sd), ("m/byteorder", b"little"), ("m/data/0", &[0x80, 2, 0x43, 9, 9]), ("m/version", b"3\n")])), "clean");
        // Before PyTorch 1.6: five pickles, then tensor data that is no pickle.
        let magic = b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19.\x80\x02M\xe9\x03.\x80\x02}q\x00.";
        let old = [&magic[..], &sd, b"\x80\x02]q\x00.", &[1, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xfe, 0x3f, 0x80]].concat();
        assert_eq!(verdict("old.pt", &old), "clean");
        assert_eq!(verdict("a.npy", &npy("'<f4'", &[0; 4])), "clean");
        assert_eq!(verdict("a.npy", &npy("[('Ox', '<f4')]", &[0; 4])), "clean");
        assert_eq!(verdict("z.joblib", &zlib(&sd)), "clean");
        // Text and unrelated binaries under a loose name.
        assert_eq!(verdict("vocab.bin", b"(hello world\nsome text\n"), "clean");
        assert_eq!(verdict("tokens.bin", &[7u8; 4096]), "clean");
    }

    #[test]
    fn hidden_code_is_found() {
        let evil = call("random", "_os.system");
        let second = [&b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19."[..], b"cposix\nsystem\n(S'id'\ntR."].concat();
        let inner = zip(&[("deep.dat", &evil)]);
        let memo = [b"\x80\x04".to_vec(), short("posix"), b"\x940".to_vec(), short("system"), b"\x940h\x00h\x01\x93)R.".to_vec()].concat();
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("dotted.pt", evil.clone()),
            ("proto0.bin", b"cposix\nsystem\np0\n(S'id'\np1\ntp2\nRp3\n.".to_vec()),
            ("inst.ckpt", b"(S'id'\niposix\nsystem\n.".to_vec()),
            ("obj.pkl", b"(cposix\nsystem\nS'id'\no.".to_vec()),
            ("second.pt", second),
            ("padded.pkl", [&b"N.\0\0\0"[..], &evil].concat()),
            ("escaped.pkl", b"\x80\x04S'po\\x73ix'\nV\\u0073ystem\n\x93)R.".to_vec()),
            ("memo.pkl", memo),
            ("obj.npy", npy("'O'", &evil)),
            ("field.npy", npy("[('a', '|O8')]", &evil)),
            ("npz.npz", zip(&[("a.npy", &npy("'O'", &evil))])),
            ("inside.pt", zip(&[("archive/data.pkl", &state_dict()), ("extra.bin", &evil)])),
            ("nested.zip", zip(&[("a.zip", &inner)])),
            ("weights.safetensors", evil.clone()),
            ("noext", evil.clone()),
            ("zlib.joblib", zlib(&evil)),
            // An opcode that does not exist, then the payload.
            ("broken.pt", b"\x80\x02\xffcposix\nsystem\n(S'id'\ntR.".to_vec()),
        ];
        for (name, bytes) in &cases {
            assert_eq!(verdict(name, bytes), "danger", "{name}");
        }
    }

    #[test]
    fn what_cannot_be_read_is_not_clean() {
        let sd = state_dict();
        let mut lost = zip(&[("m/data.pkl", &sd)]);
        let n = lost.len();
        lost[n - 22..].fill(0);
        let nested = (0..6).fold(zip(&[("x.pkl", &sd[..])]), |z, _| zip(&[("n.zip", &z)]));
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("cut.pkl", sd[..sd.len() - 3].to_vec()),
            ("cut.pt", sd[..sd.len() - 3].to_vec()),
            ("tail.pkl", [&sd[..], b"\xff\xff"].concat()),
            ("ext.pkl", b"\x80\x02\x82\x05)R.".to_vec()),
            ("built.pkl", b"\x80\x04]]\x93.".to_vec()),
            ("unknown.pkl", call("mypackage", "Thing")),
            ("lost.pt", lost),
            ("nested.zip", nested),
            ("gz.pkl", b"\x1f\x8b\x08\0\0\0\0\0\0\0garbage".to_vec()),
            ("notapickle.pkl", b"hello".to_vec()),
            ("header.npy", b"\x93NUMPY\x01\x00\xff\xff{".to_vec()),
        ];
        for (name, bytes) in &cases {
            assert_eq!(verdict(name, bytes), "review", "{name}");
        }
    }

    #[test]
    fn escaped_lambda_layers_and_deep_folders() {
        let mut f = Vec::new();
        keras_lambda("{\"class_name\": \"\\u004cambda\"}", "config.json", &mut f);
        assert!(!f.is_empty());
        let dir = std::env::temp_dir().join(format!("md-safety-deep-{}", std::process::id()));
        let deep = dir.join("a/b/c/d/.e");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join("x.pkl"), call("os", "system")).unwrap();
        let j = scan(&dir, None, &|| false);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(j.get("verdict").and_then(Json::as_str), Some("danger"));
    }

    #[test]
    fn lists_of_words_are_not_pickles() {
        for text in [
            ".gitattributes\nLICENSE\nchat_template.json\nconfig.json\ngeneration_config.json\nmerges.txt\n",
            "macos\nlinux\nwindows\n",
            "cos\nsin\ntan\n",
            "supported: (macos\nlinux)\nios\nandroid\nRust code\nos\nsys\n",
        ] {
            for name in ["files.txt", "README.md", "LICENSE"] {
                assert_eq!(verdict(name, text.as_bytes()), "clean", "{name}: {text}");
            }
        }
        // A pickle inside something else, under a name that says nothing.
        let inside = [&b"MZ self-extracting"[..], &call("posix", "system")].concat();
        assert_eq!(verdict("setup.dat", &inside), "danger");
        // The same spelling where it does run, after something unreadable: with arguments, with a
        // value saved earlier, and with the older opcodes.
        for code in ["cposix\nsystem\n(Vid\ntR.", "cposix\nsystem\ng7\nR.", "(Vid\niposix\nsystem\n.", "(cposix\nsystem\nVid\no."] {
            let bytes = [&b"\x80\x04N.\xff\xfe raw "[..], code.as_bytes()].concat();
            assert_eq!(verdict("a.pkl", &bytes), "danger", "{code}");
            assert_eq!(verdict("notes.txt", code.as_bytes()), if code.contains("g7") { "clean" } else { "danger" }, "{code}");
        }
    }

    #[test]
    fn archives_nested_without_end_are_not_followed() {
        let tar = |inner: &[u8]| {
            let mut h = vec![0u8; 512];
            h[..4].copy_from_slice(b"a.pt");
            h[100..107].copy_from_slice(b"0000644");
            h[124..135].copy_from_slice(format!("{:011o}", inner.len()).as_bytes());
            h[148..156].fill(b' ');
            h[156] = b'0';
            h[257..263].copy_from_slice(b"ustar\0");
            let sum: u32 = h.iter().map(|&b| b as u32).sum();
            h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
            h.extend(inner);
            h.resize(h.len().next_multiple_of(512) + 1024, 0);
            h
        };
        let evil = call("posix", "system");
        assert_eq!(verdict("a.tar", &tar(&tar(&evil))), "danger");
        // Each layer adds 1.5 KB; followed all the way, this is 3000 calls inside each other.
        let mut deep = evil.clone();
        for _ in 0..3000 {
            deep = tar(&deep);
        }
        let started = std::time::Instant::now();
        assert_ne!(verdict("a.tar", &deep), "clean");
        assert!(started.elapsed().as_secs() < 60);
    }
}
