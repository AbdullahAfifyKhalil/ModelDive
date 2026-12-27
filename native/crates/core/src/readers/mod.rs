//! The format readers, and choosing the right one for a path.

pub mod archive;
pub mod caffe;
pub mod catboost;
pub mod coreml;
pub mod common;
pub mod ctranslate2;
pub mod darknet;
pub mod directory;
pub mod ggml_legacy;
pub mod executorch;
pub mod flax;
pub mod gguf;
pub mod hfquant;
pub mod inflate;
pub mod keras;
pub mod lightgbm;
pub mod llama2c;
pub mod matlab;
pub mod memory;
pub mod mlx;
pub mod mnn;
pub mod mxnet;
pub mod ncnn;
pub mod netbuild;
pub mod npy;
pub mod npz;
pub mod opaque;
pub mod paddle;
pub mod paddle_pir;
pub mod tflite;
pub mod onnx;
pub mod onnx_skim;
pub mod openvino;
pub mod ort;
pub mod pickle;
pub mod plain;
pub mod pmml;
#[rustfmt::skip]
pub mod iq_tables;
pub mod quant;
pub mod safetensors;
pub mod sklearn;
pub mod tabular;
pub mod tensorflow;
pub mod torch;
pub mod xgboost;
pub mod zip;

use std::path::Path;

use crate::{bail, Error, Result, Source};

/// The formats ModelDive reads: (id, title, file extensions).
pub const FORMATS: [(&str, &str, &[&str]); 36] = [
    ("safetensors", "Safetensors", &["safetensors"]),
    ("gguf", "GGUF (llama.cpp)", &["gguf"]),
    ("onnx", "ONNX", &["onnx", "onnxtxt", "textproto"]),
    ("pytorch", "PyTorch checkpoint", &["pt", "pth", "ckpt", "bin"]),
    ("npz", "NumPy archive", &["npz"]),
    ("ctranslate2", "CTranslate2 model (faster-whisper, OPUS-MT)", &["bin"]),
    ("tflite", "TensorFlow Lite", &["tflite"]),
    ("npy", "NumPy array", &["npy"]),
    ("hdf5", "HDF5 weights (Keras .h5, generic)", &["h5", "hdf5"]),
    ("keras", "Keras 3 model", &["keras"]),
    ("xgboost", "XGBoost model", &["json", "ubj"]),
    ("lightgbm", "LightGBM text model", &["txt"]),
    ("tf_savedmodel", "TensorFlow SavedModel", &["pb"]),
    ("tf_graphdef", "TensorFlow frozen graph", &["pb"]),
    ("tf_checkpoint", "TensorFlow checkpoint", &["index"]),
    ("coreml", "Core ML model", &["mlmodel"]),
    ("coreml_package", "Core ML package (ML Program)", &["mlpackage"]),
    ("openvino", "OpenVINO IR", &["xml"]),
    ("caffe", "Caffe model", &["caffemodel", "prototxt"]),
    ("darknet", "Darknet (YOLO) cfg + weights", &["cfg", "weights"]),
    ("ncnn", "NCNN param + bin", &["param", "bin"]),
    ("mxnet", "MXNet symbol + params", &["json", "params"]),
    ("paddle", "PaddlePaddle model (.pdmodel or 3.x PIR .json, + .pdiparams; .pdparams)", &["pdmodel", "pdiparams", "pdparams"]),
    ("mnn", "MNN model", &["mnn"]),
    ("ggml", "Legacy GGML (ggml/ggmf/ggjt/ggla, pre-GGUF llama.cpp and whisper.cpp)", &["bin", "ggml"]),
    ("flax", "Flax / JAX checkpoint (flax_model.msgpack)", &["msgpack"]),
    ("llama2c", "llama2.c checkpoint (stories*.bin)", &["bin"]),
    ("ort", "ONNX Runtime .ort model", &["ort"]),
    ("executorch", "ExecuTorch program (.pte)", &["pte"]),
    ("matlab", "MATLAB .mat (v5/v7; v7.3 opens as HDF5)", &["mat"]),
    ("equinox", "Equinox serialised leaves (.eqx)", &["eqx"]),
    ("orbax", "Orbax checkpoint folder (OCDBT / TensorStore)", &[]),
    ("archive_zip", "Model inside a zip archive", &["zip"]),
    ("archive_tar", "Model inside a tar archive (.tar, .tar.gz, .tar.bz2, .tar.xz)", &["tar", "tgz", "gz", "bz2", "xz"]),
    ("archive_mar", "TorchServe model archive", &["mar"]),
    ("directory", "Model folder (transformers / diffusers / MLX layout)", &[]),
];

/// What the first bytes of a file (and its name) say it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Identified {
    /// A format ModelDive reads, by id.
    Known(&'static str),
    /// A binary compiled for one device: (format id, vendor).
    Compiled(&'static str, &'static str),
    /// Nothing recognisable.
    Unknown,
}

/// The one content sniffer: magic numbers and structure first, the file name only to break ties.
pub fn identify(head: &[u8], name: &str) -> Identified {
    let lower = name.to_lowercase();
    let ext = lower.rsplit_once('.').map_or("", |(_, e)| e);
    if torch::TorchSource::sniff_tar(head) {
        return Identified::Known("pytorch");
    }
    if let Some(kind) = archive::sniff(head, name) {
        return Identified::Known(match kind {
            "zip" => "archive_zip",
            "mar" => "archive_mar",
            "tar" => "archive_tar",
            "gz" => "archive_gz",
            "bz2" => "archive_bz2",
            _ => "archive_xz",
        });
    }
    if let Some((id, vendor)) = opaque::vendor(head, name) {
        return Identified::Compiled(id, vendor);
    }
    if paddle::sniff_program(head) && (ext == "pdmodel" || lower.ends_with("__model__")) || ext == "pdiparams" && head.len() >= 16 && head[..4] == [0; 4] || ext == "pdparams" && head.first() == Some(&0x80) || ext == "json" && paddle_pir::sniff(head) {
        return Identified::Known("paddle");
    }
    if ort::sniff(head) {
        return Identified::Known("ort");
    }
    if executorch::sniff(head) {
        return Identified::Known("executorch");
    }
    if matlab::sniff(head) {
        return Identified::Known("matlab");
    }
    if matlab::sniff_v73(head) {
        return Identified::Known("matlab");
    }
    if flax::sniff_eqx(head, name) {
        return Identified::Known("equinox");
    }
    if flax::sniff(head, name) {
        return Identified::Known("flax");
    }
    if ggml_legacy::sniff(head) {
        return Identified::Known("ggml");
    }
    if head.starts_with(b"GGUF") || head.starts_with(b"FUGG") {
        return Identified::Known("gguf");
    }
    if npy::is_npy(head) {
        return Identified::Known("npy");
    }
    if tflite::is_tflite(head) {
        return Identified::Known("tflite");
    }
    if mxnet::sniff_params(head) || mxnet::sniff_symbol(head) {
        return Identified::Known("mxnet");
    }
    if xgboost::sniff(head) {
        return Identified::Known("xgboost");
    }
    if pmml::sniff(head) {
        return Identified::Known("pmml");
    }
    if catboost::sniff(head) {
        return Identified::Known("catboost");
    }
    if tensorflow::is_index(head, ext) || (lower.contains(".data-") && lower.contains("-of-") && lower.contains("ckpt")) {
        return Identified::Known("tf_checkpoint");
    }
    if openvino::sniff(head, ext) {
        return Identified::Known("openvino");
    }
    if caffe::sniff_binary(head) && matches!(ext, "caffemodel" | "binaryproto" | "") || caffe::sniff_text(head) {
        return Identified::Known("caffe");
    }
    if darknet::sniff_cfg(head) || ext == "weights" && darknet::sniff_weights(head) {
        return Identified::Known("darknet");
    }
    if ncnn::sniff_text(head) || ncnn::sniff_binary(head) && lower.ends_with(".param.bin") {
        return Identified::Known("ncnn");
    }
    if mnn::sniff(head, ext) {
        return Identified::Known("mnn");
    }
    if ext == "pb" {
        return Identified::Known(if lower.ends_with("saved_model.pb") { "tf_savedmodel" } else { "tf_graphdef" });
    }
    if ext == "mlmodel" && coreml::sniff(head) {
        return Identified::Known("coreml");
    }
    if lightgbm::sniff(head) {
        return Identified::Known("lightgbm");
    }
    if crate::codec::hdf5::is_hdf5(head) {
        return Identified::Known("hdf5");
    }
    if head.starts_with(b"PK\x03\x04") {
        let first_name = if head.len() >= 30 {
            let nlen = u16::from_le_bytes([head[26], head[27]]) as usize;
            head.get(30..30 + nlen).and_then(|s| std::str::from_utf8(s).ok()).unwrap_or("")
        } else {
            ""
        };
        if matches!(ext, "npz") || (ext.is_empty() && first_name.ends_with(".npy")) {
            return Identified::Known("npz");
        }
        if matches!(ext, "keras") {
            return Identified::Known("keras");
        }
        let looks_torch = first_name == "data.pkl"
            || first_name == "version"
            || first_name == "byteorder"
            || first_name.ends_with("/data.pkl")
            || first_name.ends_with("/version")
            || first_name.ends_with("/byteorder")
            || first_name.ends_with("/constants.pkl")
            || first_name.contains("/data/");
        if looks_torch || matches!(ext, "pt" | "pth" | "ckpt" | "bin" | "pkl" | "model" | "weights" | "") {
            return Identified::Known("pytorch");
        }
        return Identified::Unknown;
    }
    if head.len() >= 9 && head[8] == b'{' && u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8])) < (100 << 20) {
        return Identified::Known("safetensors");
    }
    if sklearn::sniff(head, ext) {
        return Identified::Known("sklearn");
    }
    if head.first() == Some(&0x80) && matches!(ext, "pt" | "pth" | "ckpt" | "bin") {
        return Identified::Known("pytorch");
    }
    if onnx::sniff_text(head, ext) {
        return Identified::Known("onnx");
    }
    if head.first() == Some(&0x08) && ext == "onnx" {
        return Identified::Known("onnx");
    }
    match ext {
        "onnx" | "onnxtxt" => Identified::Known("onnx"),
        "safetensors" => Identified::Known("safetensors"),
        "gguf" => Identified::Known("gguf"),
        "pt" | "pth" | "ckpt" => Identified::Known("pytorch"),
        _ => Identified::Unknown,
    }
}

fn head_bytes(path: &Path, n: u64) -> Vec<u8> {
    use std::io::Read;
    if let Some(m) = archive::lookup(path) {
        let mut buf = vec![0u8; m.len().min(n) as usize];
        return if m.read_at(0, &mut buf).is_ok() { buf } else { Vec::new() };
    }
    // A placeholder's bytes are on the server; on disk it is all zeros.
    if let Some(m) = crate::remote::lookup(path) {
        let mut buf = vec![0u8; m.size.min(n) as usize];
        return if m.try_read_at(0, &mut buf).is_ok() { buf } else { Vec::new() };
    }
    let mut buf = Vec::new();
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.take(n).read_to_end(&mut buf);
    }
    buf
}

/// Which format a file is in, if it is a model file at all.
pub fn file_format(path: &Path) -> Option<&'static str> {
    if !path.is_file() {
        return None;
    }
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let by_extension = match extension.as_str() {
        "safetensors" => Some("safetensors"),
        "gguf" => Some("gguf"),
        "onnx" | "onnxtxt" => Some("onnx"),
        "pt" | "pth" | "ckpt" => Some("pytorch"),
        "tar" if torch::TorchSource::is_tar_checkpoint(path) => Some("pytorch"),
        // ".bin" is used for many unrelated things; only claim real checkpoints.
        "bin" if torch::TorchSource::is_checkpoint(path) => Some("pytorch"),
        "bin" if openvino::xml_for_bin(path).is_some() => Some("openvino"),
        "bin" if ncnn::is_ncnn_bin(path) => Some("ncnn"),
        "bin" if llama2c::matches(path) => Some("llama2c"),
        "bin" => ctranslate2::CTranslate2Source::is_ctranslate2(path).then_some("ctranslate2"),
        "npz" => Some("npz"),
        // Ollama stores GGUF files under a content hash with no extension.
        "" if gguf::GgufSource::is_gguf(path) => Some("gguf"),
        // The Hugging Face cache keeps files under content hashes too (model.bin links to one).
        "" => ctranslate2::CTranslate2Source::is_ctranslate2(path).then_some("ctranslate2"),
        _ => None,
    };
    if by_extension.is_some() {
        return by_extension;
    }
    // Inside an opened repository the display name is the repository's, without an extension.
    let name = if path.starts_with(crate::remote::root()) { path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() } else { crate::source::display_name(path) };
    match identify(&head_bytes(path, 4096), &name) {
        Identified::Known(id) => Some(id),
        _ => None,
    }
}

pub(crate) fn open_file(path: &Path, format: &str) -> Result<Box<dyn Source>> {
    Ok(match format {
        "safetensors" => Box::new(safetensors::SafetensorsSource::open(path)?),
        "gguf" => Box::new(gguf::GgufSource::open(path)?),
        "onnx" => Box::new(onnx::OnnxSource::open(path)?),
        "pytorch" => Box::new(torch::TorchSource::open(path)?),
        "npz" => Box::new(npz::NpzSource::open(path)?),
        "ctranslate2" => Box::new(ctranslate2::CTranslate2Source::open(path)?),
        "tflite" => Box::new(tflite::open(path)?),
        "npy" => Box::new(npy::open(path)?),
        "hdf5" | "keras_h5" => Box::new(keras::open_h5(path)?),
        "keras" => Box::new(keras::open_keras(path)?),
        "xgboost" => Box::new(xgboost::open(path)?),
        "lightgbm" => Box::new(lightgbm::open(path)?),
        "sklearn" => Box::new(sklearn::open(path)?),
        "catboost" => Box::new(catboost::open(path)?),
        "pmml" => Box::new(pmml::open(path)?),
        "tf_savedmodel" => Box::new(tensorflow::open_saved_model(path)?),
        "tf_graphdef" => Box::new(tensorflow::open_graph_def(path)?),
        "tf_checkpoint" => Box::new(tensorflow::open_checkpoint(path)?),
        "coreml" => Box::new(coreml::open(path)?),
        "coreml_package" => Box::new(coreml::open_package(path)?),
        "openvino" => Box::new(openvino::open(path)?),
        "caffe" => Box::new(caffe::open(path)?),
        "darknet" => Box::new(darknet::open(path)?),
        "ncnn" => Box::new(ncnn::open(path)?),
        "mxnet" => Box::new(mxnet::open(path)?),
        "paddle" => Box::new(paddle::open(path)?),
        "mnn" => Box::new(mnn::open(path)?),
        "ggml" => Box::new(ggml_legacy::open(path)?),
        "flax" => Box::new(flax::open(path)?),
        "matlab" => Box::new(matlab::open(path)?),
        "executorch" => Box::new(executorch::open(path)?),
        "ort" => Box::new(ort::open(path)?),
        "llama2c" => Box::new(llama2c::open(path)?),
        "equinox" => Box::new(flax::open_eqx(path)?),
        "orbax" => Box::new(flax::open_orbax(path)?),
        a if a.starts_with("archive_") => archive::open(path, &a["archive_".len()..])?,
        other => bail!("Unknown format {other}"),
    })
}

/// Formats that never carry MLX quantisation.
const NO_MLX: [&str; 30] = ["llama2c", "ort", "executorch", "matlab", "equinox", "flax", "orbax", "ggml", "mnn", "paddle", "mxnet", "caffe", "darknet", "ncnn", "tflite", "npy", "hdf5", "keras", "unknown", "xgboost", "lightgbm", "sklearn", "catboost", "pmml", "tf_savedmodel", "tf_graphdef", "tf_checkpoint", "coreml", "coreml_package", "openvino"];

/// Open a model file or folder with the reader that recognises it.
pub fn open(path: &Path) -> Result<Box<dyn Source>> {
    // Changes being tried on this model stand in front of its reader.
    if let Some(e) = crate::edited::active() {
        let source = crate::edited::with(None, || open(path))?;
        return crate::edited::wrap(source, &e);
    }
    // `hf://owner/repo`, a Hub URL or an https file: open its stub folder (weights stay remote).
    if let Some(remote) = crate::remote::hub::resolve(&path.to_string_lossy(), &|_, _| {}) {
        let stub = remote?;
        return open(&stub);
    }
    let path = expand_home(path);
    if !path.exists() {
        bail!("Path does not exist: {}", path.display());
    }
    let path = strip_win_verbatim(path.canonicalize().unwrap_or(path));
    // An ONNX external-data file (`model.onnx.data`): open the model it belongs to.
    if let Some(model) = path.to_str().and_then(|p| p.strip_suffix(".data")).filter(|p| p.ends_with(".onnx")).map(std::path::PathBuf::from) {
        if model.is_file() {
            return open(&model);
        }
    }
    let source: Box<dyn Source> = if let Some(format) = folder_format(&path) {
        open_file(&path, format)?
    } else if path.is_dir() {
        Box::new(directory::DirectorySource::open(&path)?)
    } else {
        let Some(format) = file_format(&path) else {
            // Not a format ModelDive reads: a compiled engine or an unknown file still opens, with
            // what can be shown about it (vendor, strings, a hex preview) instead of an error.
            let source: Box<dyn Source> = match identify(&head_bytes(&path, 4096), &crate::source::display_name(&path)) {
                Identified::Compiled(id, vendor) => Box::new(opaque::open_compiled(&path, id, vendor)?),
                _ => Box::new(opaque::open_unknown(&path)?),
            };
            return Ok(source);
        };
        open_file(&path, format).map_err(|e| if e.0.contains(&crate::source::display_name(&path)) { e } else { Error::new(format!("Could not read {}: {e}", crate::source::display_name(&path))) })?
    };
    Ok(match source.format().as_str() {
        // MLX quantisation lives in safetensors and npz files.
        "gguf" | "onnx" | "pytorch" | "ctranslate2" => source,
        f if NO_MLX.contains(&f) => source,
        _ => hfquant::wrap(mlx::wrap(source)),
    })
}

/// Folders that are one model in a format of their own (SavedModel, .mlpackage).
pub fn folder_format(path: &Path) -> Option<&'static str> {
    if !path.is_dir() {
        return None;
    }
    if tensorflow::saved_model_dir(path).is_some() {
        return Some("tf_savedmodel");
    }
    if coreml::is_package(path) {
        return Some("coreml_package");
    }
    if flax::is_orbax(path) {
        return Some("orbax");
    }
    None
}

fn expand_home(path: &Path) -> std::path::PathBuf {
    let text = path.to_string_lossy();
    match (text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => path.to_path_buf(),
    }
}

/// Strip the Windows verbatim extended-length prefix (`\\?\C:\...` -> `C:\...`,
/// `\\?\UNC\host\share` -> `\\host\share`) returned by `std::fs::canonicalize`.
pub(crate) fn strip_win_verbatim(path: std::path::PathBuf) -> std::path::PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
            return std::path::PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return std::path::PathBuf::from(rest);
        }
    }
    path
}
