//! PyTorch checkpoints (.pt / .pth / .bin / .ckpt), read without PyTorch and without running them.
//!
//! A checkpoint is a zip holding a pickle plus one raw file per tensor storage. The pickle is read by
//! our inert pickle reader; tensors are recognised in what it records, and their bytes are read
//! straight out of the zip.

use std::path::{Path, PathBuf};

use super::common::sibling_config;
use super::pickle::{self, Value};
use super::zip::{is_zip, Entry, Zip};
use crate::blob::Blob;
use crate::source::check_range;
use crate::{bail, obj, Error, Json, Result, Source, Storage, TensorInfo};

const WRAPPER_KEYS: [&str; 7] = ["state_dict", "model", "model_state_dict", "module", "net", "params", "weights"];
const MAX_DEPTH: usize = 24;

fn storage(kind: &str) -> Option<Storage> {
    Some(match kind {
        "FloatStorage" | "float32" | "float" => Storage::F32,
        "DoubleStorage" | "float64" | "double" => Storage::F64,
        "HalfStorage" | "float16" | "half" => Storage::F16,
        "BFloat16Storage" | "bfloat16" => Storage::BF16,
        "ComplexFloatStorage" | "complex64" | "cfloat" => Storage::C64,
        "ComplexDoubleStorage" | "complex128" | "cdouble" => Storage::C128,
        "Float8_e4m3fnStorage" | "float8_e4m3fn" => Storage::F8E4M3,
        "Float8_e5m2Storage" | "float8_e5m2" => Storage::F8E5M2,
        "Float8_e4m3fnuzStorage" | "float8_e4m3fnuz" => Storage::F8E4M3FNUZ,
        "Float8_e5m2fnuzStorage" | "float8_e5m2fnuz" => Storage::F8E5M2FNUZ,
        "Float8_e8m0fnuStorage" | "float8_e8m0fnu" => Storage::F8E8M0,
        "LongStorage" | "int64" | "long" => Storage::I64,
        "IntStorage" | "int32" | "int" => Storage::I32,
        "ShortStorage" | "int16" | "short" => Storage::I16,
        "CharStorage" | "int8" => Storage::I8,
        "ByteStorage" | "uint8" => Storage::U8,
        "UInt16Storage" | "uint16" => Storage::U16,
        "UInt32Storage" | "uint32" => Storage::U32,
        "UInt64Storage" | "uint64" => Storage::U64,
        "BoolStorage" | "bool" => Storage::Bool,
        "QInt8Storage" | "qint8" => Storage::I8,
        "QUInt8Storage" | "quint8" => Storage::U8,
        "QInt32Storage" | "qint32" => Storage::I32,
        _ => return None,
    })
}

#[derive(Debug, Clone)]
struct TensorRef {
    storage_kind: String,
    key: String,
    offset: u64,
    shape: Vec<u64>,
    stride: Vec<u64>,
    /// Optional per-tensor affine quantization `(scale, zero_point)` from `_rebuild_qtensor`.
    qparams: Option<(f32, f32)>,
}

/// Extract `(storage_kind, key)` from a PyTorch storage argument (either a direct Persistent ID
/// or a PyTorch 2.0+ `TypedStorage` wrapper around `UntypedStorage`).
fn extract_storage(val: &Value) -> Option<(String, String)> {
    let mut seen = std::collections::HashSet::new();
    extract_storage_inner(val, 0, &mut seen)
}

fn extract_storage_inner(val: &Value, depth: usize, seen: &mut std::collections::HashSet<usize>) -> Option<(String, String)> {
    if depth >= 64 {
        return None;
    }
    match val {
        Value::Persistent(pid) => {
            let pid = pid.items()?;
            let storage_kind = match pid.get(1)? {
                Value::Global(_, name) => name.clone(),
                Value::Str(s) => s.clone(),
                _ => "UnknownStorage".into(),
            };
            let key = match pid.get(2)? {
                Value::Str(s) => s.clone(),
                Value::Int(i) => i.to_string(),
                _ => return None,
            };
            Some((storage_kind, key))
        }
        Value::Call(_, args) => {
            let (mut kind, key) = args.first().and_then(|a| extract_storage_inner(a, depth + 1, seen))?;
            if kind == "UntypedStorage" {
                if let Some(dt) = args.get(1).and_then(dtype_from_value) {
                    kind = dt;
                }
            }
            Some((kind, key))
        }
        Value::Dict(entries) => {
            let ptr = std::rc::Rc::as_ptr(entries) as usize;
            if !seen.insert(ptr) {
                return None;
            }
            let args = {
                let e = entries.borrow();
                e.iter().find(|(k, _)| k.as_str() == Some(pickle::ARGS_KEY)).and_then(|(_, v)| v.items())?
            };
            let res = args.first().and_then(|a| extract_storage_inner(a, depth + 1, seen)).map(|(mut kind, key)| {
                if kind == "UntypedStorage" {
                    if let Some(dt) = args.get(1).and_then(dtype_from_value) {
                        kind = dt;
                    }
                }
                (kind, key)
            });
            seen.remove(&ptr);
            res
        }
        _ => None,
    }
}

fn dtype_from_value(v: &Value) -> Option<String> {
    match v {
        Value::Global(_, name) => Some(name.clone()),
        Value::Str(s) => Some(s.strip_prefix("torch.").unwrap_or(s).to_string()),
        _ => None,
    }
}

/// If `value` is a recorded tensor rebuild, the tensor it describes.
fn tensor_ref(value: &Value) -> Option<TensorRef> {
    tensor_ref_inner(value, 0)
}

fn tensor_ref_inner(value: &Value, depth: usize) -> Option<TensorRef> {
    if depth >= 32 {
        return None;
    }
    let Value::Call(callable, args) = value else { return None };
    let Value::Global(module, name) = callable.as_ref() else { return None };
    if module != "torch._utils" {
        return None;
    }
    let (args, is_v3, is_qtensor) = match name.as_str() {
        "_rebuild_tensor_v2" | "_rebuild_tensor" => (args.clone(), false, false),
        "_rebuild_tensor_v3" => (args.clone(), true, false),
        "_rebuild_qtensor" => (args.clone(), false, true),
        // A tensor subclass: (function, type, function arguments, state).
        "_rebuild_from_type_v2" => return args.get(2).and_then(Value::items).and_then(|inner| tensor_ref_inner(&Value::Call(Box::new(args[0].clone()), inner), depth + 1)),
        _ => return None,
    };
    let (mut storage_kind, key) = extract_storage(args.first()?)?;
    if storage_kind == "UntypedStorage" {
        // `_rebuild_tensor_v3(..., dtype)` carries the dtype at arg 6 (or arg 4 for some wrappers).
        let dtype_hint = if is_v3 {
            args.get(6).and_then(dtype_from_value)
        } else {
            args.get(6).or_else(|| args.get(4)).and_then(dtype_from_value)
        };
        if let Some(dt) = dtype_hint {
            storage_kind = dt;
        }
    }
    let offset = u64::try_from(args.get(1)?.as_int()?).ok()?;
    let shape: Vec<u64> = args.get(2)?.items()?.iter().map(|v| u64::try_from(v.as_int()?).ok()).collect::<Option<_>>()?;
    let stride: Vec<u64> = args.get(3)?.items()?.iter().map(|v| u64::try_from(v.as_int()?).ok()).collect::<Option<_>>()?;
    if stride.len() != shape.len() {
        return None;
    }
    let qparams = if is_qtensor {
        args.get(4).and_then(Value::items).and_then(|qp| {
            let scale = match qp.get(1)? {
                Value::Float(f) => *f as f32,
                Value::Int(i) => *i as f32,
                _ => return None,
            };
            let zp = match qp.get(2)? {
                Value::Int(i) => *i as f32,
                Value::Float(f) => *f as f32,
                _ => return None,
            };
            Some((scale, zp))
        })
    } else {
        None
    };
    Some(TensorRef { storage_kind, key, offset, shape, stride, qparams })
}

fn key_text(key: &Value) -> String {
    match key {
        Value::Str(s) => s.clone(),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Float(f) => f.to_string(),
        Value::None => "None".into(),
        Value::Global(m, n) => format!("{m}.{n}"),
        Value::List(_) => "[…]".into(),
        Value::Dict(_) => "{…}".into(),
        Value::Tuple(_) => "(…)".into(),
        Value::Bytes(b) => format!("bytes({})", b.len()),
        Value::Call(..) => "call(…)".into(),
        Value::Persistent(_) => "persistent".into(),
        Value::Mark => "mark".into(),
    }
}

/// A pickled module's tensor names as a state dict would spell them: the `_modules`,
/// `_parameters` and `_buffers` levels of `nn.Module.__dict__` dropped.
fn module_name(name: &str) -> String {
    name.split('.').filter(|p| !matches!(*p, "_modules" | "_parameters" | "_buffers")).collect::<Vec<_>>().join(".")
}

/// A small value as JSON (numbers, strings, flags and tuples of them), for module settings.
fn scalar_json(v: &Value) -> Option<Json> {
    scalar_json_depth(v, 0)
}

fn scalar_json_depth(v: &Value, depth: usize) -> Option<Json> {
    if depth >= MAX_DEPTH {
        return None;
    }
    Some(match v {
        Value::Int(i) => Json::Int(*i),
        Value::Float(f) => Json::Float(*f),
        Value::Bool(b) => Json::Bool(*b),
        Value::Str(s) if s.len() < 200 => Json::from(s.as_str()),
        Value::None => Json::Null,
        Value::Tuple(items) if items.len() <= 8 => Json::Array(items.iter().map(|x| scalar_json_depth(x, depth + 1)).collect::<Option<_>>()?),
        Value::List(items) if items.borrow().len() <= 8 => Json::Array(items.borrow().iter().map(|x| scalar_json_depth(x, depth + 1)).collect::<Option<_>>()?),
        _ => return None,
    })
}

/// The modules of a whole pickled `nn.Module` (what `torch.save(model)` writes), in the order they
/// were registered: their path, class and settings (kernel_size, stride, negative_slope…).
fn module_tree(value: &Value, path: &str, out: &mut Vec<Json>, depth: usize) {
    let Value::Dict(entries) = value else { return };
    let entries = entries.borrow();
    let get = |k: &str| entries.iter().find(|(key, _)| key.as_str() == Some(k)).map(|(_, v)| v);
    let (Some(Value::Str(class)), Some(children)) = (get(pickle::CLASS_KEY), get("_modules")) else { return };
    let mut settings = Json::object();
    for (k, v) in entries.iter() {
        let Some(k) = k.as_str() else { continue };
        if k.starts_with('_') || k == "training" {
            continue;
        }
        if let Some(j) = scalar_json(v) {
            settings.insert(k, j);
        }
    }
    let kids: Vec<(String, Value)> = match children {
        Value::Dict(c) => c.borrow().iter().map(|(k, v)| (key_text(k), v.clone())).collect(),
        _ => Vec::new(),
    };
    out.push(obj! { "path" => path, "class" => class.as_str(), "settings" => settings, "leaf" => kids.is_empty() });
    if depth >= MAX_DEPTH {
        return;
    }
    for (k, v) in kids {
        module_tree(&v, &if path.is_empty() { k.clone() } else { format!("{path}.{k}") }, out, depth + 1);
    }
}

/// A TorchScript module object as JSON: its class, small attributes, and submodules nested by
/// attribute name (tensors are left out; they are listed by name in the tensors).
fn script_tree(value: &Value, depth: usize) -> Json {
    let mut o = Json::object();
    let Value::Dict(entries) = value else { return o };
    for (k, v) in entries.borrow().iter() {
        let key = key_text(k);
        match v {
            Value::Dict(d) if depth < MAX_DEPTH && d.borrow().iter().any(|(k, _)| k.as_str() == Some(pickle::CLASS_KEY)) => {
                o.insert(key, script_tree(v, depth + 1));
            }
            _ => {
                if let Some(j) = scalar_json(v) {
                    o.insert(key, j);
                }
            }
        }
    }
    o
}

fn flatten(
    value: &Value,
    prefix: &str,
    out: &mut Vec<(String, TensorRef)>,
    depth: usize,
    tar_tensors: &std::collections::HashMap<String, TensorRef>,
) {
    if let Some(r) = tensor_ref(value) {
        out.push((if prefix.is_empty() { "tensor".into() } else { prefix.to_string() }, r));
        return;
    }
    if let Value::Persistent(pid) = value {
        let key = match pid.as_ref() {
            Value::Str(s) => Some(s.clone()),
            Value::Int(i) => Some(i.to_string()),
            _ => None,
        };
        if let Some(r) = key.and_then(|k| tar_tensors.get(&k)).cloned() {
            out.push((if prefix.is_empty() { "tensor".into() } else { prefix.to_string() }, r));
            return;
        }
    }
    if depth >= MAX_DEPTH {
        return;
    }
    let join = |k: &str| if prefix.is_empty() { k.to_string() } else { format!("{prefix}.{k}") };
    match value {
        Value::Dict(entries) => {
            for (k, v) in entries.borrow().iter() {
                flatten(v, &join(&key_text(k)), out, depth + 1, tar_tensors);
            }
        }
        Value::List(items) => {
            for (i, v) in items.borrow().iter().enumerate() {
                flatten(v, &join(&i.to_string()), out, depth + 1, tar_tensors);
            }
        }
        Value::Tuple(items) => {
            for (i, v) in items.iter().enumerate() {
                flatten(v, &join(&i.to_string()), out, depth + 1, tar_tensors);
            }
        }
        _ => {}
    }
}

pub struct TorchSource {
    path: PathBuf,
    blob: Blob,
    prefix: String,
    zip: Zip,
    /// Legacy (pre-1.6 raw-pickle or pre-0.4 tar) files: storage key → byte offset of its data.
    legacy: Option<std::collections::HashMap<String, u64>>,
    tensors: Vec<TensorInfo>,
    refs: Vec<TensorRef>,
    metadata: Json,
    config: Json,
}

impl TorchSource {
    pub fn is_checkpoint(path: &Path) -> bool {
        Blob::open(path).map(|b| is_zip(&b) || is_legacy_tar_blob(&b)).unwrap_or(false)
    }

    /// True if `path` is a pre-0.4 tar-based PyTorch checkpoint (tar with `storages`, `tensors`, `pickle`).
    pub fn is_tar_checkpoint(path: &Path) -> bool {
        Blob::open(path).map(|b| is_legacy_tar_blob(&b)).unwrap_or(false)
    }

    /// Fast header sniff for pre-0.4 PyTorch tar archives (used by `readers::identify`).
    pub fn sniff_tar(head: &[u8]) -> bool {
        if head.len() < 512 || &head[257..262] != b"ustar" || !tar_checksum_ok(&head[..512]) {
            return false;
        }
        let raw = tar_cstr(&head[..100]);
        let name = raw.trim_start_matches("./");
        matches!(name, "storages" | "tensors" | "pickle" | "sys_info")
            || head[156] == b'x' && (name.ends_with("/storages") || name.ends_with("/tensors") || name.ends_with("/pickle") || name.ends_with("/sys_info"))
    }

    pub fn open(path: &Path) -> Result<TorchSource> {
        let blob = Blob::open(path)?;
        let name = blob.name();
        enum Kind {
            Zip(Zip, String),
            RawLegacy(Vec<String>, u64),
            TarLegacy(std::collections::HashMap<String, u64>, std::collections::HashMap<String, TensorRef>),
        }
        let (root, kind) = if is_zip(&blob) {
            let zip = Zip::open(&blob)?;
            let Some(pickle_entry) = zip.entries.iter().find(|e| e.name == "data.pkl" || e.name.ends_with("/data.pkl")) else {
                bail!("{name} does not look like a PyTorch checkpoint");
            };
            let prefix = pickle_entry.name[..pickle_entry.name.len() - "data.pkl".len()].to_string();
            let root = pickle::load(&pickle_entry.read_all(&blob)?).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?;
            (root, Kind::Zip(zip, prefix))
        } else if let Some(tar) = scan_tar_entries(&blob)? {
            let (root, storage_offsets, tar_tensors) = legacy_tar(&blob, &tar)?;
            (root, Kind::TarLegacy(storage_offsets, tar_tensors))
        } else {
            let (root, (keys, after)) = legacy_pickles(&blob)?;
            (root, Kind::RawLegacy(keys, after))
        };

        let empty_tar = std::collections::HashMap::new();
        let tar_tensors_ref = match &kind {
            Kind::TarLegacy(_, tt) => tt,
            _ => &empty_tar,
        };
        let mut found = Vec::new();
        flatten(&root, "", &mut found, 0, tar_tensors_ref);
        // A whole pickled model: its tensors named as in its state dict, and its module tree kept.
        let mut modules = Vec::new();
        let model = match &root {
            Value::Dict(e) if e.borrow().iter().any(|(k, _)| k.as_str() == Some("_modules")) => Some(root.clone()),
            Value::Dict(e) => e.borrow().iter().find(|(k, v)| WRAPPER_KEYS.contains(&key_text(k).as_str()) && matches!(v, Value::Dict(d) if d.borrow().iter().any(|(k, _)| k.as_str() == Some("_modules")))).map(|(_, v)| v.clone()),
            _ => None,
        };
        if let Some(m) = &model {
            module_tree(m, "", &mut modules, 0);
        }
        if found.iter().any(|(n, _)| n.contains("_parameters.") || n.contains("_buffers.")) {
            for (n, _) in found.iter_mut() {
                *n = module_name(n);
            }
        }
        let tops: std::collections::BTreeSet<&str> = found.iter().map(|(n, _)| n.split('.').next().unwrap_or("")).collect();
        if tops.len() == 1 {
            let top = tops.iter().next().unwrap().to_string();
            if WRAPPER_KEYS.contains(&top.as_str()) {
                for (n, _) in found.iter_mut() {
                    if n.len() > top.len() + 1 {
                        *n = n[top.len() + 1..].to_string();
                    }
                }
            }
        }

        let mut metadata = Json::object();
        if let Value::Dict(entries) = &root {
            for (k, v) in entries.borrow().iter() {
                let key = key_text(k);
                if key == pickle::CLASS_KEY {
                    metadata.insert("model_class", scalar_json(v).unwrap_or(Json::Null));
                    continue;
                }
                let value = match v {
                    Value::Str(s) => Json::from(s.as_str()),
                    Value::Int(i) => Json::Int(*i),
                    Value::Float(f) => Json::Float(*f),
                    Value::Bool(b) => Json::Bool(*b),
                    // A dict of settings saved beside the weights ({"hparams": {"activation": "gelu"}}).
                    Value::Dict(d) if !key.starts_with('_') && model.is_none() => {
                        let mut o = Json::object();
                        for (k2, v2) in d.borrow().iter() {
                            if let Some(j) = scalar_json(v2) {
                                o.insert(key_text(k2), j);
                            }
                        }
                        if o.as_object().is_none_or(|e| e.is_empty()) {
                            continue;
                        }
                        o
                    }
                    _ => continue,
                };
                metadata.insert(key, value);
            }
        }
        let (zip, prefix, legacy) = match kind {
            Kind::Zip(zip, prefix) => (zip, prefix, None),
            Kind::RawLegacy(keys, at) => {
                metadata.insert("serialization", "legacy (pre-1.6 raw pickle)");
                (Zip { entries: Vec::new(), odd: None }, String::new(), Some(legacy_offsets(&blob, &keys, at, &found)?))
            }
            Kind::TarLegacy(offsets, _) => {
                metadata.insert("serialization", "legacy tar (pre-0.4 PyTorch)");
                (Zip { entries: Vec::new(), odd: None }, String::new(), Some(offsets))
            }
        };
        // A TorchScript archive (torch.jit.save): the recorded forward code, file by file.
        let code_dir = format!("{prefix}code/");
        let mut code = Json::object();
        for e in zip.entries.iter().filter(|e| e.name.starts_with(&code_dir) && e.name.ends_with(".py")) {
            if let Ok(bytes) = e.read_all(&blob) {
                if bytes.len() < 4 << 20 {
                    code.insert(&e.name[code_dir.len()..], Json::from(String::from_utf8_lossy(&bytes).as_ref()));
                }
            }
        }
        if code.as_object().is_some_and(|o| !o.is_empty()) {
            metadata.insert("torchscript_code", code);
            metadata.insert("torchscript_modules", script_tree(&root, 0));
        }
        if !modules.is_empty() {
            metadata.insert("modules", Json::Array(modules));
        }
        let mut tensors = Vec::with_capacity(found.len());
        let mut refs = Vec::with_capacity(found.len());
        for (tensor, r) in found {
            let numel = r.shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
            let info = match (storage(&r.storage_kind), numel) {
                (Some(s), Some(n)) if n.checked_mul(s.size() as u64).is_some() => TensorInfo::new(tensor, r.shape.clone(), s.name(), n * s.size() as u64),
                (Some(s), _) => TensorInfo::new(tensor, r.shape.clone(), s.name(), 0).unreadable("Tensor shape overflows size limit"),
                (None, _) => TensorInfo::new(tensor, r.shape.clone(), r.storage_kind.clone(), 0)
                    .unreadable(format!("Unsupported storage type {}", r.storage_kind)),
            };
            tensors.push(info);
            refs.push(r);
        }
        Ok(TorchSource { config: sibling_config(path), path: path.to_path_buf(), blob, prefix, zip, legacy, tensors, refs, metadata })
    }

    /// Where a tensor's first byte is in the file and its storage key, when its storage is kept
    /// uncompressed (the architecture map uses it).
    pub fn placement(&self, name: &str) -> Option<(u64, String)> {
        let index = self.tensors.iter().position(|t| t.name == name)?;
        let r = &self.refs[index];
        let size = storage(&r.storage_kind)?.size() as u64;
        if let Some(map) = &self.legacy {
            return Some((map.get(&r.key)? + r.offset * size, r.key.clone()));
        }
        let entry = self.storage_entry(&r.key).ok().filter(|e| e.method == 0)?;
        Some((entry.data_offset(&self.blob).ok()? + r.offset * size, r.key.clone()))
    }

    fn storage_entry(&self, key: &str) -> Result<&Entry> {
        self.zip
            .find(&format!("{}data/{key}", self.prefix))
            .ok_or_else(|| Error::new(format!("Storage {key} is missing from {}", self.blob.name())))
    }
}

impl Source for TorchSource {
    fn format(&self) -> String {
        "pytorch".into()
    }
    fn path(&self) -> &Path {
        &self.path
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.metadata.clone()
    }
    fn config(&self) -> Json {
        self.config.clone()
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        let info = &self.tensors[index];
        check_range(info, start, count)?;
        let r = &self.refs[index];
        let s = storage(&r.storage_kind).ok_or_else(|| Error::new(format!("Unsupported storage type {}", r.storage_kind)))?;
        let apply_q = |mut v: Vec<f32>| -> Vec<f32> {
            if let Some((scale, zp)) = r.qparams {
                for x in &mut v {
                    *x = (*x - zp) * scale;
                }
            }
            v
        };
        let size = s.size() as u64;
        if r.stride.len() != r.shape.len() {
            bail!("Tensor {name} has mismatched shape and stride lengths");
        }
        let byte_offset = r.offset.checked_mul(size).ok_or_else(|| Error::new(format!("Storage offset overflow for {name}")))?;
        let extent = strided_extent(&r.shape, &r.stride).ok_or_else(|| Error::new(format!("Tensor {name} stride overflows")))?;
        let extent_bytes = extent.checked_mul(size).and_then(|b| usize::try_from(b).ok()).ok_or_else(|| Error::new(format!("Tensor {name} extent overflows")))?;
        if let Some(map) = &self.legacy {
            let at = *map.get(&r.key).ok_or_else(|| Error::new(format!("Storage {} is missing from {}", r.key, self.blob.name())))?;
            let start_off = at.checked_add(byte_offset).ok_or_else(|| Error::new(format!("Storage offset overflow for {name}")))?;
            let contiguous = r.shape.is_empty() || r.stride == contiguous_strides(&r.shape);
            if contiguous {
                return super::common::read_plain(&self.blob, start_off, s, start, count).map(apply_q);
            }
            let raw = self.blob.read(start_off, extent_bytes)?;
            let mut values = Vec::new();
            s.decode(&raw, &mut values)?;
            return gather_strided(&values, &r.shape, &r.stride, start, count).map(apply_q);
        }
        let entry = self.storage_entry(&r.key)?;
        let contiguous = contiguous_strides(&r.shape);
        let is_contiguous = r.shape.is_empty() || r.stride == contiguous;
        let base: Option<u64> = if entry.method == 0 {
            Some(entry.data_offset(&self.blob)?.checked_add(byte_offset).ok_or_else(|| Error::new(format!("Storage offset overflow for {name}")))?)
        } else {
            None
        };

        if is_contiguous {
            if let Some(base) = base {
                return super::common::read_plain(&self.blob, base, s, start, count).map(apply_q);
            }
        }
        // Compressed, or a strided view: gather the elements the view touches.
        let raw = match base {
            Some(base) => self.blob.read(base, extent_bytes)?,
            None => {
                let all = entry.read_all(&self.blob)?;
                let from = usize::try_from(byte_offset).map_err(|_| Error::new(format!("Storage offset overflow for {name}")))?;
                let end = from.checked_add(extent_bytes).ok_or_else(|| Error::new(format!("Storage range overflow for {name}")))?;
                all.get(from..end).ok_or_else(|| Error::new(format!("Storage for {name} is truncated")))?.to_vec()
            }
        };
        let mut values = Vec::new();
        s.decode(&raw, &mut values)?;
        if is_contiguous {
            let a = start as usize;
            let b = a.checked_add(count as usize).ok_or_else(|| Error::new(format!("Range overflow for {name}")))?;
            return Ok(apply_q(values.get(a..b).ok_or_else(|| Error::new(format!("Storage for {name} is truncated")))?.to_vec()));
        }
        gather_strided(&values, &r.shape, &r.stride, start, count).map(apply_q)
    }
}

fn strided_extent(shape: &[u64], stride: &[u64]) -> Option<u64> {
    let mut sum = 1u64;
    for (&n, &st) in shape.iter().zip(stride) {
        let term = n.saturating_sub(1).checked_mul(st)?;
        sum = sum.checked_add(term)?;
    }
    Some(sum)
}

fn gather_strided(values: &[f32], shape: &[u64], stride: &[u64], start: u64, count: u64) -> Result<Vec<f32>> {
    if shape.len() != stride.len() || shape.contains(&0) {
        bail!("Invalid strided tensor shape or stride");
    }
    let mut out = Vec::with_capacity((count as usize).min(1 << 24));
    for flat in start..start.saturating_add(count) {
        let mut rest = flat;
        let mut offset = 0u64;
        for d in (0..shape.len()).rev() {
            let term = (rest % shape[d]).checked_mul(stride[d]).ok_or_else(|| Error::new("Strided tensor offset overflow"))?;
            offset = offset.checked_add(term).ok_or_else(|| Error::new("Strided tensor offset overflow"))?;
            rest /= shape[d];
        }
        let idx = usize::try_from(offset).ok().and_then(|i| values.get(i).copied()).ok_or_else(|| Error::new("Strided tensor offset out of bounds"))?;
        out.push(idx);
    }
    Ok(out)
}

fn contiguous_strides(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1u64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

const LEGACY_MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

/// A legacy raw-pickle file: magic, protocol, sys_info, the object, then the storage key list.
/// Returns the object and (storage keys, byte offset where the storages begin).
fn legacy_pickles(blob: &Blob) -> Result<(Value, (Vec<String>, u64))> {
    let name = blob.name();
    if blob.len() > super::memory::MAX_MEMORY_FILE {
        bail!("{name} is a legacy (pre-1.6) PyTorch file too large to read; re-save it with a current PyTorch");
    }
    // The pickles sit at the front; read up to 64 MB of them.
    let head = blob.read(0, blob.len().min(64 << 20) as usize)?;
    let not_legacy = || Error::new(format!("{name} is neither a zip-format, legacy raw-pickle, nor pre-0.4 tar PyTorch checkpoint"));
    if head.first() != Some(&0x80) {
        return Err(not_legacy());
    }
    // The magic number pickle: PROTO, LONG1 of 10 bytes, STOP.
    if head.len() < 15 || head[2] != 0x8a || head[3] != 10 || head[4..14] != LEGACY_MAGIC || head[14] != b'.' {
        return Err(not_legacy());
    }
    let p1 = 15;
    let (_protocol, p2) = pickle::load_at(&head, p1, 0)?;
    let (_sys, p3) = pickle::load_at(&head, p2, 0)?;
    let (root, p4) = pickle::load_at(&head, p3, 0)?;
    let (keys, p5) = pickle::load_at(&head, p4, 0)?;
    let keys: Vec<String> = keys.items().unwrap_or_default().iter().map(|k| k.as_str().map_or_else(|| k.as_int().unwrap_or(0).to_string(), str::to_string)).collect();
    Ok((root, (keys, p5 as u64)))
}

/// Walk the storages after the pickles: each is an 8-byte element count then its bytes.
fn legacy_offsets(blob: &Blob, keys: &[String], mut at: u64, found: &[(String, TensorRef)]) -> Result<std::collections::HashMap<String, u64>> {
    let mut out = std::collections::HashMap::new();
    for key in keys {
        let size = found.iter().find(|(_, r)| &r.key == key).and_then(|(_, r)| storage(&r.storage_kind)).map(|s| s.size() as u64);
        let Some(size) = size else { break };
        let n = u64::from_le_bytes(blob.read(at, 8)?.try_into().map_err(|_| Error::new("bad storage size"))?);
        at += 8;
        out.insert(key.clone(), at);
        at = n.checked_mul(size).and_then(|b| at.checked_add(b)).filter(|&e| e <= blob.len()).ok_or_else(|| Error::new(format!("{}: storage {key} runs past the end of the file", blob.name())))?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Legacy pre-0.4 tar-based PyTorch checkpoint reader (`storages`, `tensors`, `pickle`)
// ---------------------------------------------------------------------------

fn tar_octal(field: &[u8]) -> Option<u64> {
    if field.first().is_some_and(|b| b & 0x80 != 0) {
        let mut v = 0u64;
        for &b in &field[1..] {
            v = v.checked_mul(256)?.checked_add(b as u64)?;
        }
        return Some(v);
    }
    let s = String::from_utf8_lossy(field);
    let t = s.trim_matches(|c: char| c == '\0' || c == ' ');
    if t.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(t, 8).ok()
}

fn tar_checksum_ok(h: &[u8]) -> bool {
    if h.len() < 512 {
        return false;
    }
    let stored = tar_octal(&h[148..156]);
    let sum: u64 = h[..512].iter().enumerate().map(|(i, &b)| if (148..156).contains(&i) { 32 } else { b as u64 }).sum();
    stored == Some(sum)
}

fn tar_cstr(b: &[u8]) -> String {
    String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[])).into_owned()
}

/// Scan tar headers in `blob` without reading payload data. Returns `Some(entries)` if `blob` is
/// a valid tar containing all three pre-0.4 PyTorch entries (`storages`, `tensors`, `pickle`).
fn scan_tar_entries(blob: &Blob) -> Result<Option<std::collections::HashMap<String, (u64, u64)>>> {
    if blob.len() < 1024 {
        return Ok(None);
    }
    let first = blob.read(0, 512)?;
    if &first[257..262] != b"ustar" || !tar_checksum_ok(&first) {
        return Ok(None);
    }
    let mut entries = std::collections::HashMap::new();
    let mut at = 0u64;
    let mut long_name: Option<String> = None;
    let mut count = 0usize;
    while at + 512 <= blob.len() && count < 10_000 {
        let h = blob.read(at, 512)?;
        if h.iter().all(|&b| b == 0) {
            break;
        }
        if !tar_checksum_ok(&h) {
            return Ok(None);
        }
        let Some(size) = tar_octal(&h[124..136]) else { return Ok(None) };
        let data = at + 512;
        if data.checked_add(size).is_none_or(|e| e > blob.len()) {
            return Ok(None);
        }
        let kind = h[156];
        let mut name = tar_cstr(&h[..100]);
        let prefix = tar_cstr(&h[345..500]);
        if &h[257..262] == b"ustar" && !prefix.is_empty() {
            name = format!("{prefix}/{name}");
        }
        match kind {
            b'L' if size < 1 << 16 => long_name = Some(tar_cstr(&blob.read(data, size as usize)?)),
            b'x' if size < 1 << 20 => {
                let text = String::from_utf8_lossy(&blob.read(data, size as usize)?).into_owned();
                for rec in text.lines() {
                    if let Some(p) = rec.split_once(' ').and_then(|(_, kv)| kv.strip_prefix("path=")) {
                        long_name = Some(p.to_string());
                    }
                }
            }
            b'0' | 0 | b'7' => {
                let raw_name = long_name.take().unwrap_or(name);
                let clean = raw_name.trim_start_matches("./").to_string();
                entries.insert(clean, (data, size));
            }
            _ => long_name = None,
        }
        at = data + size.div_ceil(512) * 512;
        count += 1;
    }
    if entries.contains_key("storages") && entries.contains_key("tensors") && entries.contains_key("pickle") {
        Ok(Some(entries))
    } else {
        Ok(None)
    }
}

fn is_legacy_tar_blob(blob: &Blob) -> bool {
    scan_tar_entries(blob).ok().flatten().is_some()
}

fn value_id_string(v: &Value) -> Option<String> {
    match v {
        Value::Int(i) => Some(i.to_string()),
        Value::Str(s) => Some(s.clone()),
        _ => None,
    }
}

/// Read one pickle starting at file offset `at` (within `end`), returning `(value, next_file_offset)`.
fn load_pickle_from_blob(blob: &Blob, at: u64, end: u64) -> Result<(Value, u64)> {
    let avail = end.saturating_sub(at);
    let mut step = avail.min(64 << 10) as usize;
    loop {
        let buf = blob.read(at, step)?;
        match pickle::load_at(&buf, 0, 0) {
            Ok((v, consumed)) => return Ok((v, at + consumed as u64)),
            Err(_) if (step as u64) < avail && step < (64 << 20) => {
                step = (step * 4).min(avail as usize).min(64 << 20);
            }
            Err(e) => return Err(e),
        }
    }
}

/// Parse a pre-0.4 tar PyTorch checkpoint: `storages`, `tensors`, and `pickle`.
fn legacy_tar(
    blob: &Blob,
    entries: &std::collections::HashMap<String, (u64, u64)>,
) -> Result<(Value, std::collections::HashMap<String, u64>, std::collections::HashMap<String, TensorRef>)> {
    let name = blob.name();
    let &(st_off, st_len) = entries.get("storages").ok_or_else(|| Error::new(format!("{name}: missing storages entry")))?;
    let &(tn_off, tn_len) = entries.get("tensors").ok_or_else(|| Error::new(format!("{name}: missing tensors entry")))?;
    let &(pk_off, pk_len) = entries.get("pickle").ok_or_else(|| Error::new(format!("{name}: missing pickle entry")))?;
    if pk_len > super::memory::MAX_MEMORY_FILE || tn_len > super::memory::MAX_MEMORY_FILE {
        bail!("{name}: pre-0.4 PyTorch metadata entry is too large");
    }

    // 1. Parse `storages`: num_storages, then for each: pickle (key, location, storage_type) +
    //    8-byte LE element count + raw element bytes; finally pickle storage_views list.
    let st_end = st_off + st_len;
    let (num_st_val, mut pos) = load_pickle_from_blob(blob, st_off, st_end)?;
    let num_storages = num_st_val.as_int().ok_or_else(|| Error::new(format!("{name}: bad num_storages")))?.max(0) as usize;
    if (num_storages as u64) > st_len / 8 + 1 {
        bail!("{name}: impossible num_storages ({num_storages})");
    }
    // storage_id -> (storage_kind_name, file_offset_of_bytes)
    let mut storage_meta: std::collections::HashMap<String, (String, u64)> = std::collections::HashMap::with_capacity(num_storages.min(1 << 16));
    let mut storage_offsets: std::collections::HashMap<String, u64> = std::collections::HashMap::with_capacity(num_storages.min(1 << 16));
    for _ in 0..num_storages {
        let (args_val, next_pos) = load_pickle_from_blob(blob, pos, st_end)?;
        pos = next_pos;
        let args = args_val.items().ok_or_else(|| Error::new(format!("{name}: bad storage header tuple")))?;
        let key = args.first().and_then(value_id_string).ok_or_else(|| Error::new(format!("{name}: bad storage key")))?;
        let storage_kind = match args.get(2) {
            Some(Value::Global(_, n)) => n.clone(),
            Some(Value::Str(s)) => s.clone(),
            _ => "UnknownStorage".into(),
        };
        let elem_size = storage(&storage_kind).map_or(1u64, |s| s.size() as u64);
        if pos + 8 > st_end {
            bail!("{name}: truncated storage {key} size");
        }
        let numel = u64::from_le_bytes(blob.read(pos, 8)?.try_into().unwrap());
        pos += 8;
        let data_off = pos;
        let byte_len = numel.checked_mul(elem_size).ok_or_else(|| Error::new(format!("{name}: storage {key} size overflow")))?;
        if data_off.checked_add(byte_len).is_none_or(|e| e > st_end) {
            bail!("{name}: storage {key} runs past end of tar entry");
        }
        storage_meta.insert(key.clone(), (storage_kind, data_off));
        storage_offsets.insert(key, data_off);
        pos = data_off + byte_len;
    }
    if pos < st_end {
        if let Ok((views_val, _)) = load_pickle_from_blob(blob, pos, st_end) {
            for view in views_val.items().unwrap_or_default() {
                if let Some(parts) = view.items() {
                    if parts.len() >= 4 {
                        let target = value_id_string(&parts[0]);
                        let root_id = value_id_string(&parts[1]);
                        let offset_elems = parts[2].as_int().unwrap_or(0).max(0) as u64;
                        if let (Some(tk), Some(rk)) = (target, root_id) {
                            if let Some((skind, roff)) = storage_meta.get(&rk).cloned() {
                                let esz = storage(&skind).map_or(1u64, |s| s.size() as u64);
                                let voff = roff.saturating_add(offset_elems.saturating_mul(esz));
                                storage_meta.insert(tk.clone(), (skind, voff));
                                storage_offsets.insert(tk, voff);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Parse `tensors`: num_tensors, then for each: pickle (key, storage_id, tensor_type) +
    //    <i ndim + 4 pad bytes + <ndim*q shape + <ndim*q stride + <q storage_offset.
    let tn_bytes = blob.read(tn_off, tn_len as usize)?;
    let (num_tn_val, mut tpos) = pickle::load_at(&tn_bytes, 0, 0)?;
    let num_tensors = num_tn_val.as_int().ok_or_else(|| Error::new(format!("{name}: bad num_tensors")))?.max(0) as usize;
    if (num_tensors as u64) > tn_len / 8 + 1 {
        bail!("{name}: impossible num_tensors ({num_tensors})");
    }
    let mut tar_tensors = std::collections::HashMap::with_capacity(num_tensors.min(1 << 16));
    for _ in 0..num_tensors {
        let (args_val, next_pos) = pickle::load_at(&tn_bytes, tpos, 0)?;
        tpos = next_pos;
        let args = args_val.items().ok_or_else(|| Error::new(format!("{name}: bad tensor header tuple")))?;
        let tkey = args.first().and_then(value_id_string).ok_or_else(|| Error::new(format!("{name}: bad tensor key")))?;
        let skey = args.get(1).and_then(value_id_string).ok_or_else(|| Error::new(format!("{name}: bad tensor storage_id")))?;
        if tpos + 8 > tn_bytes.len() {
            bail!("{name}: truncated tensor {tkey} ndim");
        }
        let ndim = i32::from_le_bytes(tn_bytes[tpos..tpos + 4].try_into().unwrap()).max(0) as usize;
        tpos += 8; // 4-byte ndim + 4 legacy padding bytes
        if ndim > 64 || tpos + (2 * ndim + 1) * 8 > tn_bytes.len() {
            bail!("{name}: corrupt tensor {tkey} dims (ndim={ndim})");
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(i64::from_le_bytes(tn_bytes[tpos..tpos + 8].try_into().unwrap()).max(0) as u64);
            tpos += 8;
        }
        let mut stride = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            stride.push(i64::from_le_bytes(tn_bytes[tpos..tpos + 8].try_into().unwrap()).max(0) as u64);
            tpos += 8;
        }
        let offset = i64::from_le_bytes(tn_bytes[tpos..tpos + 8].try_into().unwrap()).max(0) as u64;
        tpos += 8;
        let storage_kind = storage_meta.get(&skey).map(|(k, _)| k.clone()).unwrap_or_else(|| "UnknownStorage".into());
        tar_tensors.insert(tkey, TensorRef { storage_kind, key: skey, offset, shape, stride, qparams: None });
    }

    // 3. Parse `pickle`: Python object graph referencing tensor IDs via PERSID/BINPERSID.
    let pk_bytes = blob.read(pk_off, pk_len as usize)?;
    let root = pickle::load(&pk_bytes).map_err(|e| Error::new(format!("Could not parse {name} pickle: {e}")))?;
    Ok((root, storage_offsets, tar_tensors))
}
