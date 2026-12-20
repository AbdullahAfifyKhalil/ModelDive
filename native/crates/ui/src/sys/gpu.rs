//! Cross-platform GPU / VRAM detection (Metal/IOKit, NVML, CUDA, DXGI, DRM).

#[allow(unused_imports)]
use super::*;

/// Live GPU / VRAM telemetry across macOS (Metal), Linux (NVML / CUDA / nvidia-smi / DRM / PCI),
/// Detected GPU accelerator summary across macOS (Metal/IOKit), Linux (NVML/CUDA/DRM/KFD/nvidia-smi),
/// and Windows (NVML/CUDA/nvidia-smi/DXGI).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    /// Vendor display label (`"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`, etc.).
    pub vendor: String,
    /// Recommended GPU working-set limit (Apple Silicon unified memory) or dedicated VRAM total.
    pub vram_total: u64,
    /// Current GPU allocation (Apple Silicon Metal allocated bytes) or VRAM in use.
    pub vram_used: Option<u64>,
    pub unified: bool,
    /// Typical VRAM bandwidth in GB/s for known GPUs (`None` if unknown).
    pub bandwidth_gb_s: Option<f64>,
    /// Number of GPU compute cores (e.g. 20 Apple GPU cores, 16384 CUDA cores, 96 AMD CUs, 32 Xe-cores).
    pub cores: Option<u32>,
    /// Display unit for `cores` (`"GPU cores"`, `"CUDA cores"`, `"CUs"`, `"Xe-cores"`, `"SMs"`).
    pub core_unit: &'static str,
    /// Shader clusters / Streaming Multiprocessors (e.g. 2 mGPU clusters on Apple M4 Pro, 128 SMs on RTX 4090).
    pub clusters: Option<u32>,
    /// Dedicated Tensor / Matrix cores (e.g. 512 Tensor Cores on RTX 4090).
    pub tensor_cores: Option<u32>,
    /// Live GPU device utilization percentage `0.0..=100.0` when reported by the OS/driver.
    pub utilization_pct: Option<f32>,
    /// Architecture / generation tag (e.g. `"Apple Gen 16 · Metal"`, `"Ada Lovelace · SM 8.9"`, `"RDNA 3"`).
    pub arch: Option<String>,
}

impl GpuInfo {
    pub fn is_nvidia(&self) -> bool {
        self.vendor.eq_ignore_ascii_case("nvidia") || self.name.to_ascii_lowercase().contains("nvidia") || self.name.to_ascii_lowercase().contains("geforce") || self.name.to_ascii_lowercase().contains("quadro") || self.name.to_ascii_lowercase().contains("tesla")
    }

    /// Compact core summary label (e.g. `"20 GPU cores"`, `"16,384 CUDA cores"`, `"96 CUs"`).
    pub fn core_summary(&self) -> Option<String> {
        let n = self.cores?;
        let unit = if self.core_unit.is_empty() { "GPU cores" } else { self.core_unit };
        Some(format!("{} {unit}", fmt_commas(n)))
    }
}

pub(super) fn fmt_commas(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        let rem = s.len() - i;
        if i > 0 && rem.is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Official NVIDIA CUDA cores per SM, Tensor Cores per SM, and architecture label by Compute Capability.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn cuda_cores_per_sm(major: i32, minor: i32) -> (u32, u32, &'static str) {
    match (major, minor) {
        (5, _) => (128, 0, "Maxwell"),
        (6, 0) => (64, 0, "Pascal"),
        (6, _) => (128, 0, "Pascal"),
        (7, 0) | (7, 2) => (64, 8, "Volta"),
        (7, 5) => (64, 8, "Turing"),
        (8, 0) => (64, 4, "Ampere"),
        (8, 6) | (8, 7) => (128, 4, "Ampere"),
        (8, 9) => (128, 4, "Ada Lovelace"),
        (9, _) => (128, 4, "Hopper"),
        (10, _) | (12, _) => (128, 4, "Blackwell"),
        _ => (128, 4, "CUDA"),
    }
}

/// Fallback GPU core / cluster / Tensor core / architecture table for well-known desktop & datacenter
/// GPUs when the OS driver (e.g. DXGI or `nvidia-smi` without CUDA) does not directly report core counts.
pub(crate) fn infer_gpu_specs(name: &str) -> (Option<u32>, &'static str, Option<u32>, Option<u32>, Option<&'static str>) {
    let low = name.to_ascii_lowercase();
    if has_token(&low, "laptop") || has_token(&low, "mobile") || has_token(&low, "max-q") {
        // Laptop SKUs differ in SM counts from desktop cards — only infer architecture tag safely.
        let arch = if low.contains("rtx 50") {
            Some("Blackwell")
        } else if low.contains("rtx 40") {
            Some("Ada Lovelace")
        } else if low.contains("rtx 30") {
            Some("Ampere")
        } else if low.contains("rtx 20") {
            Some("Turing")
        } else {
            None
        };
        return (None, "GPU cores", None, None, arch);
    }
    // (pattern, cores, unit, clusters/SMs, tensor_cores, arch)
    const TABLE: &[(&str, u32, &str, Option<u32>, Option<u32>, &str)] = &[
        // NVIDIA Blackwell / Hopper / Ada / Ampere / Turing
        ("b200", 18432, "CUDA cores", Some(144), Some(576), "Blackwell"),
        ("h200", 16896, "CUDA cores", Some(132), Some(528), "Hopper"),
        ("h100", 16896, "CUDA cores", Some(132), Some(528), "Hopper"),
        ("a100", 6912, "CUDA cores", Some(108), Some(432), "Ampere"),
        ("l40s", 18176, "CUDA cores", Some(142), Some(568), "Ada Lovelace"),
        ("l40", 18176, "CUDA cores", Some(142), Some(568), "Ada Lovelace"),
        ("l4", 7424, "CUDA cores", Some(58), Some(232), "Ada Lovelace"),
        ("t4", 2560, "CUDA cores", Some(40), Some(320), "Turing"),
        ("rtx 5090", 21760, "CUDA cores", Some(170), Some(680), "Blackwell"),
        ("rtx 5080", 10752, "CUDA cores", Some(84), Some(336), "Blackwell"),
        ("rtx 5070 ti", 8960, "CUDA cores", Some(70), Some(280), "Blackwell"),
        ("rtx 5070", 6144, "CUDA cores", Some(48), Some(192), "Blackwell"),
        ("rtx 4090", 16384, "CUDA cores", Some(128), Some(512), "Ada Lovelace"),
        ("rtx 4080 super", 10240, "CUDA cores", Some(80), Some(320), "Ada Lovelace"),
        ("rtx 4080", 9728, "CUDA cores", Some(76), Some(304), "Ada Lovelace"),
        ("rtx 4070 ti super", 8448, "CUDA cores", Some(66), Some(264), "Ada Lovelace"),
        ("rtx 4070 ti", 7680, "CUDA cores", Some(60), Some(240), "Ada Lovelace"),
        ("rtx 4070 super", 7168, "CUDA cores", Some(56), Some(224), "Ada Lovelace"),
        ("rtx 4070", 5888, "CUDA cores", Some(46), Some(184), "Ada Lovelace"),
        ("rtx 4060 ti", 4352, "CUDA cores", Some(34), Some(136), "Ada Lovelace"),
        ("rtx 4060", 3072, "CUDA cores", Some(24), Some(96), "Ada Lovelace"),
        ("rtx 3090 ti", 10752, "CUDA cores", Some(84), Some(336), "Ampere"),
        ("rtx 3090", 10496, "CUDA cores", Some(82), Some(328), "Ampere"),
        ("rtx 3080 ti", 10240, "CUDA cores", Some(80), Some(320), "Ampere"),
        ("rtx 3080", 8704, "CUDA cores", Some(68), Some(272), "Ampere"),
        ("rtx 3070 ti", 6144, "CUDA cores", Some(48), Some(192), "Ampere"),
        ("rtx 3070", 5888, "CUDA cores", Some(46), Some(184), "Ampere"),
        ("rtx 3060 ti", 4864, "CUDA cores", Some(38), Some(152), "Ampere"),
        ("rtx 3060", 3584, "CUDA cores", Some(28), Some(112), "Ampere"),
        // AMD Radeon & Instinct (Compute Units + AI Matrix Accelerators)
        ("mi300x", 304, "CUs", Some(8), Some(1216), "CDNA 3"),
        ("mi300", 228, "CUs", Some(6), Some(912), "CDNA 3"),
        ("rx 9070 xt", 64, "CUs", None, Some(128), "RDNA 4"),
        ("rx 9070", 56, "CUs", None, Some(112), "RDNA 4"),
        ("rx 7900 xtx", 96, "CUs", None, Some(192), "RDNA 3"),
        ("rx 7900 xt", 84, "CUs", None, Some(168), "RDNA 3"),
        ("rx 7900 gre", 80, "CUs", None, Some(160), "RDNA 3"),
        ("rx 7800 xt", 60, "CUs", None, Some(120), "RDNA 3"),
        ("rx 7700 xt", 54, "CUs", None, Some(108), "RDNA 3"),
        ("rx 7600", 32, "CUs", None, Some(64), "RDNA 3"),
        ("rx 6950 xt", 80, "CUs", None, None, "RDNA 2"),
        ("rx 6900 xt", 80, "CUs", None, None, "RDNA 2"),
        ("rx 6800", 60, "CUs", None, None, "RDNA 2"),
        ("rx 6700 xt", 40, "CUs", None, None, "RDNA 2"),
        ("780m", 12, "CUs", None, None, "RDNA 3 iGPU"),
        ("890m", 16, "CUs", None, None, "RDNA 3.5 iGPU"),
        // Intel Arc (Xe-cores + XMX matrix engines)
        ("arc b580", 20, "Xe2-cores", None, Some(160), "Battlemage Xe2"),
        ("arc b570", 18, "Xe2-cores", None, Some(144), "Battlemage Xe2"),
        ("arc a770", 32, "Xe-cores", None, Some(512), "Alchemist Xe"),
        ("arc a750", 28, "Xe-cores", None, Some(448), "Alchemist Xe"),
        ("arc a580", 24, "Xe-cores", None, Some(384), "Alchemist Xe"),
        ("arc a380", 8, "Xe-cores", None, Some(128), "Alchemist Xe"),
    ];
    for &(pat, cores, unit, clusters, tensor, arch) in TABLE {
        if has_token(&low, pat) {
            return (Some(cores), unit, clusters, tensor, Some(arch));
        }
    }
    (None, "GPU cores", None, None, None)
}

pub(super) fn infer_vendor(name: &str) -> &'static str {
    let low = name.to_ascii_lowercase();
    if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx ") || low.contains("gtx ") || low.contains("quadro") || low.contains("tesla") || low.contains("orin") {
        "NVIDIA"
    } else if low.contains("amd") || low.contains("radeon") || low.contains("instinct") {
        "AMD"
    } else if low.contains("intel") || low.contains("arc ") || low.contains("iris") || low.contains("uhd graphics") {
        "Intel"
    } else if low.contains("apple") {
        "Apple"
    } else if low.contains("qualcomm") || low.contains("adreno") {
        "Qualcomm"
    } else {
        ""
    }
}

/// Whole-token substring match (bounded by non-alphanumeric chars or string edges) so `"t4"`
/// never matches `"t400"` and `"a10"` never matches `"a1000"`.
pub(super) fn has_token(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let idx = start + pos;
        let left_ok = idx == 0 || !hb[idx - 1].is_ascii_alphanumeric();
        let right_ok = idx + nb >= hb.len() || !hb[idx + nb].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Rough memory bandwidth (GB/s) for widely used discrete & workstation desktop/datacenter GPUs.
pub fn gpu_bandwidth_gb_s(name: &str) -> Option<f64> {
    let low = name.to_ascii_lowercase();
    // Mobile / Laptop SKUs use narrower buses & lower clocks than their desktop namesakes.
    if has_token(&low, "laptop") || has_token(&low, "mobile") || has_token(&low, "max-q") {
        return None;
    }
    const TABLE: &[(&str, f64)] = &[
        // NVIDIA Blackwell & Hopper / Ada / Ampere / Turing
        ("b200", 8000.0), ("b100", 8000.0), ("h200", 4800.0), ("h100", 3350.0),
        ("a100", 2039.0), ("l40s", 864.0), ("l40", 864.0), ("l4", 300.0), ("a6000", 768.0), ("a5000", 768.0), ("a4000", 448.0), ("a10g", 600.0), ("a10", 600.0), ("t4", 300.0),
        ("rtx 5090", 1792.0), ("rtx 5080", 960.0), ("rtx 5070 ti", 896.0), ("rtx 5070", 672.0), ("rtx 5060", 448.0),
        ("rtx 4090", 1008.0), ("rtx 4080 super", 736.0), ("rtx 4080", 717.0), ("rtx 4070 ti super", 672.0), ("rtx 4070 ti", 504.0), ("rtx 4070 super", 504.0), ("rtx 4070", 504.0), ("rtx 4060 ti", 288.0), ("rtx 4060", 272.0),
        ("rtx 3090 ti", 1008.0), ("rtx 3090", 936.0), ("rtx 3080 ti", 912.0), ("rtx 3080", 760.0), ("rtx 3070 ti", 608.0), ("rtx 3070", 448.0), ("rtx 3060 ti", 448.0), ("rtx 3060", 360.0), ("rtx 3050", 224.0),
        ("rtx 2080 ti", 616.0), ("rtx 2080", 448.0), ("rtx 2070", 448.0), ("rtx 2060", 336.0), ("gtx 1660", 336.0), ("gtx 1080 ti", 484.0), ("gtx 1080", 320.0),
        // AMD Radeon & Instinct
        ("mi300", 5300.0), ("mi250", 3277.0), ("rx 9070 xt", 640.0), ("rx 9070", 640.0),
        ("rx 7900 xtx", 960.0), ("rx 7900 xt", 800.0), ("rx 7900 gre", 576.0), ("rx 7800 xt", 624.0), ("rx 7700 xt", 432.0), ("rx 7600", 288.0),
        ("rx 6950 xt", 576.0), ("rx 6900 xt", 512.0), ("rx 6800", 512.0), ("rx 6700 xt", 384.0),
        // Intel Arc
        ("arc b580", 456.0), ("arc b570", 380.0), ("arc a770", 560.0), ("arc a750", 512.0), ("arc a580", 512.0), ("arc a380", 186.0),
    ];
    TABLE.iter().find(|(pat, _)| has_token(&low, pat)).map(|(_, bw)| *bw)
}

/// Parse all lines from `nvidia-smi --query-gpu=name,memory.total,memory.used[,utilization.gpu] --format=csv,noheader,nounits`.
/// Handles multi-GPU setups and `[N/A]` / `[Not Supported]` memory fields without dropping the card.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuInfo> {
    let mut out = Vec::new();
    for raw in stdout.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(',').map(str::trim);
        let Some(name) = parts.next().filter(|s| !s.is_empty()) else { continue };
        let parse_num = |s: Option<&str>| -> Option<u64> {
            let v = s?.trim();
            if v.is_empty() || v.starts_with('[') || v.eq_ignore_ascii_case("n/a") {
                return None;
            }
            v.parse::<u64>().ok().or_else(|| v.parse::<f64>().ok().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.round() as u64))
        };
        let total_mib = parse_num(parts.next()).unwrap_or(0);
        let used_mib = parse_num(parts.next());
        let util_pct = parse_num(parts.next()).map(|u| (u as f32).clamp(0.0, 100.0));
        let name_s = name.to_string();
        let bw = gpu_bandwidth_gb_s(&name_s);
        let (cores, core_unit, clusters, tensor_cores, arch) = infer_gpu_specs(&name_s);
        out.push(GpuInfo {
            name: name_s,
            vendor: "NVIDIA".into(),
            vram_total: total_mib.saturating_mul(1024 * 1024),
            vram_used: used_mib.map(|u| u.saturating_mul(1024 * 1024)),
            unified: false,
            bandwidth_gb_s: bw,
            cores,
            core_unit,
            clusters,
            tensor_cores,
            utilization_pct: util_pct,
            arch: arch.map(str::to_string),
        });
    }
    out
}

/// Deduplicate multi-source GPU discoveries while preserving distinct identical cards from the
/// same source (e.g. dual RTX 4090 workstations), and rank discrete / NVIDIA / highest-VRAM GPUs
/// first so an integrated GPU (e.g. 512 MB AMD/Intel iGPU) never shadows a discrete NVIDIA card.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn merge_gpu_sources(sources: Vec<Vec<GpuInfo>>) -> Vec<GpuInfo> {
    let is_generic = |s: &str| matches!(s, "gpu" | "nvidia gpu" | "amd radeon gpu" | "intel graphics");
    let strip_vendor = |s: &str| -> String {
        let mut t = s.to_ascii_lowercase().replace("(r)", "").replace("(tm)", "");
        t = t.split_whitespace().collect::<Vec<_>>().join(" ");
        for pref in ["nvidia ", "amd ", "intel ", "qualcomm "] {
            if let Some(rest) = t.strip_prefix(pref) {
                t = rest.to_string();
                break;
            }
        }
        t
    };
    let same_gpu = |m: &GpuInfo, g: &GpuInfo| -> bool {
        let m_norm = m.name.to_ascii_lowercase();
        let g_norm = g.name.to_ascii_lowercase();
        if m_norm == g_norm {
            return true;
        }
        if !m.vendor.is_empty() && m.vendor.eq_ignore_ascii_case(&g.vendor) && (is_generic(&m_norm) || is_generic(&g_norm)) {
            return true;
        }
        // Match e.g. "NVIDIA GeForce RTX 4070" with "GeForce RTX 4070" without falsely merging
        // distinct SKUs like "RTX 4070" and "RTX 4070 Ti" or "RX 7900 XT" and "RX 7900 XTX".
        let ms = strip_vendor(&m.name);
        let gs = strip_vendor(&g.name);
        ms == gs && (m.vram_total == 0 || g.vram_total == 0 || m.vram_total.abs_diff(g.vram_total) <= (512u64 << 20))
    };

    let mut merged: Vec<GpuInfo> = Vec::new();
    for src in sources {
        let mut matched = vec![false; merged.len()];
        for g in src {
            let same_idx = merged.iter().enumerate().position(|(i, m)| !matched[i] && same_gpu(m, &g));
            if let Some(idx) = same_idx {
                matched[idx] = true;
                let m = &mut merged[idx];
                let m_gen = is_generic(&m.name.to_ascii_lowercase());
                let g_gen = is_generic(&g.name.to_ascii_lowercase());
                if (m_gen && !g_gen) || (!g_gen && g.name.len() > m.name.len()) {
                    m.name = g.name;
                }
                if m.vendor.is_empty() {
                    m.vendor = g.vendor;
                }
                if g.vram_total > m.vram_total {
                    m.vram_total = g.vram_total;
                }
                if m.vram_used.is_none() && g.vram_used.is_some() {
                    m.vram_used = g.vram_used;
                }
                if m.unified && !g.unified {
                    m.unified = false;
                }
                if m.bandwidth_gb_s.is_none() {
                    m.bandwidth_gb_s = g.bandwidth_gb_s.or_else(|| gpu_bandwidth_gb_s(&m.name));
                }
                if m.cores.is_none() && g.cores.is_some() {
                    m.cores = g.cores;
                    m.core_unit = g.core_unit;
                }
                if m.clusters.is_none() && g.clusters.is_some() {
                    m.clusters = g.clusters;
                }
                if m.tensor_cores.is_none() && g.tensor_cores.is_some() {
                    m.tensor_cores = g.tensor_cores;
                }
                if m.utilization_pct.is_none() && g.utilization_pct.is_some() {
                    m.utilization_pct = g.utilization_pct;
                }
                if m.arch.is_none() && g.arch.is_some() {
                    m.arch = g.arch;
                }
                if m.cores.is_none() || m.arch.is_none() {
                    let (ic, iu, icl, itc, ia) = infer_gpu_specs(&m.name);
                    if m.cores.is_none() && ic.is_some() {
                        m.cores = ic;
                        m.core_unit = iu;
                    }
                    if m.clusters.is_none() {
                        m.clusters = icl;
                    }
                    if m.tensor_cores.is_none() {
                        m.tensor_cores = itc;
                    }
                    if m.arch.is_none() {
                        m.arch = ia.map(str::to_string);
                    }
                }
            } else {
                merged.push(g);
                matched.push(true);
            }
        }
    }
    merged.sort_by(|a, b| {
        let score = |g: &GpuInfo| -> (u8, u8, u64) {
            let discrete = u8::from(!g.unified);
            let nvidia = u8::from(g.is_nvidia());
            (discrete, nvidia, g.vram_total)
        };
        score(b).cmp(&score(a))
    });
    merged
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) mod bg_gpu {
    use super::{cuda_cores_per_sm, gpu_bandwidth_gb_s, infer_gpu_specs, infer_vendor, merge_gpu_sources, parse_nvidia_smi_csv, GpuInfo};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    struct State {
        gpus: Vec<GpuInfo>,
        last_probe: Option<Instant>,
    }

    static CACHE: OnceLock<Mutex<State>> = OnceLock::new();
    static PROBING: AtomicBool = AtomicBool::new(false);

    fn cache() -> &'static Mutex<State> {
        CACHE.get_or_init(|| Mutex::new(State { gpus: Vec::new(), last_probe: None }))
    }

    // ---- Dynamic library helpers (zero dependencies, cross-OS Linux & Windows) ----

    #[cfg(target_os = "linux")]
    unsafe fn dl_open(path: &CStr) -> *mut c_void {
        extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        }
        const RTLD_LAZY: c_int = 1;
        const RTLD_LOCAL: c_int = 0;
        dlopen(path.as_ptr(), RTLD_LAZY | RTLD_LOCAL)
    }

    #[cfg(target_os = "linux")]
    unsafe fn dl_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        if handle.is_null() {
            return None;
        }
        let ptr = dlsym(handle, name.as_ptr());
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }

    #[cfg(target_os = "linux")]
    unsafe fn dl_close(handle: *mut c_void) {
        extern "C" {
            fn dlclose(handle: *mut c_void) -> c_int;
        }
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_open(path: &CStr) -> *mut c_void {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        }
        LoadLibraryA(path.as_ptr())
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_close(handle: *mut c_void) {
        #[link(name = "kernel32")]
        extern "system" {
            fn FreeLibrary(module: *mut c_void) -> i32;
        }
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
        }
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
        }
        if handle.is_null() {
            return None;
        }
        let ptr = GetProcAddress(handle, name.as_ptr() as *const u8);
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*const c_void, T>(&ptr))
    }

    // ---- Source 1: Direct NVML (nvml.dll / libnvidia-ml.so.1) — zero subprocesses! ----

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    struct NvmlUtilization {
        gpu: u32,
        memory: u32,
    }

    #[derive(Clone, Copy)]
    struct NvmlApi {
        get_count: unsafe extern "C" fn(*mut u32) -> c_int,
        get_handle: unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int,
        get_name: unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> c_int,
        get_mem: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
        get_util: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int>,
    }
    unsafe impl Send for NvmlApi {}
    unsafe impl Sync for NvmlApi {}

    static NVML_API: OnceLock<Mutex<Option<NvmlApi>>> = OnceLock::new();

    fn nvml_api() -> Option<NvmlApi> {
        let lock = NVML_API.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if let Some(api) = *guard {
            return Some(api);
        }
        let loaded = unsafe {
            #[cfg(target_os = "windows")]
            const PATHS: &[&str] = &[
                "nvml.dll",
                "C:\\Windows\\System32\\nvml.dll",
                "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll",
            ];
            #[cfg(target_os = "linux")]
            const PATHS: &[&str] = &[
                "libnvidia-ml.so.1",
                "libnvidia-ml.so",
                "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
                "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
                "/usr/lib64/libnvidia-ml.so.1",
                "/usr/lib/libnvidia-ml.so.1",
                "/usr/lib/wsl/lib/libnvidia-ml.so.1",
                "/run/opengl-driver/lib/libnvidia-ml.so.1",
            ];
            let mut handle = std::ptr::null_mut();
            for p in PATHS {
                if let Ok(cs) = CString::new(*p) {
                    let h = dl_open(&cs);
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
            }
            if handle.is_null() {
                None
            } else {
                let syms = (
                    dl_sym::<unsafe extern "C" fn() -> c_int>(handle, c"nvmlInit_v2").or_else(|| dl_sym(handle, c"nvmlInit")),
                    dl_sym(handle, c"nvmlDeviceGetCount_v2").or_else(|| dl_sym(handle, c"nvmlDeviceGetCount")),
                    dl_sym(handle, c"nvmlDeviceGetHandleByIndex_v2").or_else(|| dl_sym(handle, c"nvmlDeviceGetHandleByIndex")),
                    dl_sym(handle, c"nvmlDeviceGetName"),
                    dl_sym(handle, c"nvmlDeviceGetMemoryInfo"),
                );
                let get_util = dl_sym(handle, c"nvmlDeviceGetUtilizationRates");
                match syms {
                    (Some(init), Some(get_count), Some(get_handle), Some(get_name), Some(get_mem)) if init() == 0 => {
                        Some(NvmlApi { get_count, get_handle, get_name, get_mem, get_util })
                    }
                    _ => {
                        dl_close(handle);
                        None
                    }
                }
            }
        };
        if let Some(api) = loaded {
            *guard = Some(api);
        }
        loaded
    }

    fn nvml_gpus() -> Vec<GpuInfo> {
        let Some(api) = nvml_api() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        unsafe {
            let mut count = 0u32;
            if (api.get_count)(&mut count) != 0 || count == 0 {
                return out;
            }
            for i in 0..count.min(32) {
                let mut dev = std::ptr::null_mut();
                if (api.get_handle)(i, &mut dev) != 0 || dev.is_null() {
                    continue;
                }
                let mut buf = [0u8; 128];
                let name = if (api.get_name)(dev, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) == 0 {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                    if s.is_empty() { "NVIDIA GPU".into() } else { s }
                } else {
                    "NVIDIA GPU".into()
                };
                let mut mem = NvmlMemory { total: 0, free: 0, used: 0 };
                let (vram_total, vram_used) = if (api.get_mem)(dev, &mut mem) == 0 {
                    (mem.total, Some(mem.used))
                } else {
                    (0, None)
                };
                let utilization_pct = api.get_util.and_then(|f| {
                    let mut u = NvmlUtilization { gpu: 0, memory: 0 };
                    (f(dev, &mut u) == 0).then(|| (u.gpu as f32).clamp(0.0, 100.0))
                });
                let bw = gpu_bandwidth_gb_s(&name);
                let (cores, core_unit, clusters, tensor_cores, arch) = infer_gpu_specs(&name);
                out.push(GpuInfo {
                    name,
                    vendor: "NVIDIA".into(),
                    vram_total,
                    vram_used,
                    unified: false,
                    bandwidth_gb_s: bw,
                    cores,
                    core_unit,
                    clusters,
                    tensor_cores,
                    utilization_pct,
                    arch: arch.map(str::to_string),
                });
            }
        }
        out
    }

    // ---- Source 2: Direct NVIDIA CUDA Driver API (nvcuda.dll / libcuda.so.1) ----

    #[derive(Clone, Copy)]
    struct CudaDriverApi {
        get_count: unsafe extern "system" fn(*mut c_int) -> c_int,
        get_dev: unsafe extern "system" fn(*mut c_int, c_int) -> c_int,
        get_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int,
        total_mem: unsafe extern "system" fn(*mut usize, c_int) -> c_int,
        get_attr: Option<unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int>,
    }
    unsafe impl Send for CudaDriverApi {}
    unsafe impl Sync for CudaDriverApi {}

    static CUDA_API: OnceLock<Mutex<Option<CudaDriverApi>>> = OnceLock::new();

    fn cuda_driver_api() -> Option<CudaDriverApi> {
        let lock = CUDA_API.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if let Some(api) = *guard {
            return Some(api);
        }
        let loaded = unsafe {
            #[cfg(target_os = "windows")]
            const PATHS: &[&str] = &["nvcuda.dll", "C:\\Windows\\System32\\nvcuda.dll"];
            #[cfg(target_os = "linux")]
            const PATHS: &[&str] = &[
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
                "/usr/lib64/libcuda.so.1",
                "/usr/lib/libcuda.so.1",
                "/usr/lib/wsl/lib/libcuda.so.1",
                "/run/opengl-driver/lib/libcuda.so.1",
            ];
            let mut handle = std::ptr::null_mut();
            for p in PATHS {
                if let Ok(cs) = CString::new(*p) {
                    let h = dl_open(&cs);
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
            }
            if handle.is_null() {
                None
            } else {
                let syms = (
                    dl_sym::<unsafe extern "system" fn(u32) -> c_int>(handle, c"cuInit"),
                    dl_sym(handle, c"cuDeviceGetCount"),
                    dl_sym(handle, c"cuDeviceGet"),
                    dl_sym(handle, c"cuDeviceGetName"),
                    dl_sym(handle, c"cuDeviceTotalMem_v2").or_else(|| dl_sym(handle, c"cuDeviceTotalMem")),
                );
                let get_attr = dl_sym(handle, c"cuDeviceGetAttribute");
                match syms {
                    (Some(init), Some(get_count), Some(get_dev), Some(get_name), Some(total_mem)) if init(0) == 0 => {
                        Some(CudaDriverApi { get_count, get_dev, get_name, total_mem, get_attr })
                    }
                    _ => {
                        dl_close(handle);
                        None
                    }
                }
            }
        };
        if let Some(api) = loaded {
            *guard = Some(api);
        }
        loaded
    }

    fn cuda_driver_gpus() -> Vec<GpuInfo> {
        let Some(api) = cuda_driver_api() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        unsafe {
            let mut count = 0i32;
            if (api.get_count)(&mut count) != 0 || count <= 0 {
                return out;
            }
            for i in 0..count.min(32) {
                let mut dev = 0i32;
                if (api.get_dev)(&mut dev, i) != 0 {
                    continue;
                }
                let mut buf = [0u8; 128];
                let name = if (api.get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) == 0 {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                    if s.is_empty() { "NVIDIA GPU".into() } else { s }
                } else {
                    "NVIDIA GPU".into()
                };
                let mut bytes = 0usize;
                let vram_total = if (api.total_mem)(&mut bytes, dev) == 0 { bytes as u64 } else { 0 };
                let bw = gpu_bandwidth_gb_s(&name);
                // Query exact SM count and Compute Capability via cuDeviceGetAttribute.
                const CU_ATTR_SM_COUNT: c_int = 16;
                const CU_ATTR_CC_MAJOR: c_int = 75;
                const CU_ATTR_CC_MINOR: c_int = 76;
                let (mut cores, mut core_unit, mut clusters, mut tensor_cores, mut arch) = {
                    let (ic, iu, icl, itc, ia) = infer_gpu_specs(&name);
                    (ic, iu, icl, itc, ia.map(str::to_string))
                };
                if let Some(get_attr) = api.get_attr {
                    let (mut sm, mut maj, mut min) = (0i32, 0i32, 0i32);
                    let has_sm = get_attr(&mut sm, CU_ATTR_SM_COUNT, dev) == 0 && sm > 0;
                    let has_cc = get_attr(&mut maj, CU_ATTR_CC_MAJOR, dev) == 0 && get_attr(&mut min, CU_ATTR_CC_MINOR, dev) == 0 && maj > 0;
                    if has_sm && has_cc {
                        let (cpsm, tpsm, aname) = cuda_cores_per_sm(maj, min);
                        let sm_u = sm as u32;
                        cores = Some(sm_u.saturating_mul(cpsm));
                        core_unit = "CUDA cores";
                        clusters = Some(sm_u);
                        tensor_cores = (tpsm > 0).then(|| sm_u.saturating_mul(tpsm));
                        arch = Some(format!("{aname} (SM {maj}.{min})"));
                    } else if has_sm {
                        clusters = Some(sm as u32);
                    }
                }
                out.push(GpuInfo {
                    name,
                    vendor: "NVIDIA".into(),
                    vram_total,
                    vram_used: None,
                    unified: false,
                    bandwidth_gb_s: bw,
                    cores,
                    core_unit,
                    clusters,
                    tensor_cores,
                    utilization_pct: None,
                    arch,
                });
            }
        }
        out
    }

    // ---- Source 3: nvidia-smi across all standard Windows & Linux installation paths ----

    fn nvidia_smi_gpus() -> Vec<GpuInfo> {
        #[cfg(target_os = "windows")]
        const CANDIDATES: &[&str] = &[
            "C:\\Windows\\System32\\nvidia-smi.exe",
            "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe",
            "nvidia-smi.exe",
        ];
        #[cfg(target_os = "linux")]
        const CANDIDATES: &[&str] = &[
            "/usr/bin/nvidia-smi",
            "/usr/local/bin/nvidia-smi",
            "/usr/lib/wsl/lib/nvidia-smi",
            "/run/opengl-driver/bin/nvidia-smi",
            "/opt/nvidia/bin/nvidia-smi",
            "nvidia-smi",
        ];
        for bin in CANDIDATES {
            let is_path = bin.contains('/') || bin.contains('\\');
            if is_path && !Path::new(bin).is_file() {
                continue;
            }
            let mut cmd = std::process::Command::new(bin);
            cmd.args(["--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]);
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    let gpus = parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout));
                    if !gpus.is_empty() {
                        return gpus;
                    }
                }
            }
        }
        Vec::new()
    }

    // ---- Source 4 (Windows): Direct DXGI (dxgi.dll) — sees ALL NVIDIA, AMD, Intel, Qualcomm GPUs ----

    #[cfg(target_os = "windows")]
    fn dxgi_gpus() -> Vec<GpuInfo> {
        #[repr(C)]
        struct Guid {
            d1: u32,
            d2: u16,
            d3: u16,
            d4: [u8; 8],
        }
        #[repr(C)]
        struct DxgiAdapterDesc1 {
            description: [u16; 128],
            vendor_id: u32,
            device_id: u32,
            sub_sys_id: u32,
            revision: u32,
            dedicated_video_memory: usize,
            dedicated_system_memory: usize,
            shared_system_memory: usize,
            adapter_luid_low: u32,
            adapter_luid_high: i32,
            flags: u32,
        }
        type CreateFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;

        static CREATE_FACTORY: OnceLock<Option<CreateFactory1Fn>> = OnceLock::new();
        let Some(create_factory) = *CREATE_FACTORY.get_or_init(|| unsafe {
            let h = dl_open(c"dxgi.dll");
            dl_sym(h, c"CreateDXGIFactory1")
        }) else {
            return Vec::new();
        };

        const IID_IDXGIFACTORY1: Guid = Guid {
            d1: 0x770a_ae78,
            d2: 0xf26f,
            d3: 0x4dba,
            d4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
        };
        const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

        let mut out = Vec::new();
        unsafe {
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
                return out;
            }
            let f_vtbl = *(factory as *const *const *const c_void);
            let f_release: ReleaseFn = std::mem::transmute(*f_vtbl.add(2));
            let f_enum1: EnumAdapters1Fn = std::mem::transmute(*f_vtbl.add(12));
            for i in 0..16u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if f_enum1(factory, i, &mut adapter) < 0 || adapter.is_null() {
                    break;
                }
                let a_vtbl = *(adapter as *const *const *const c_void);
                let a_release: ReleaseFn = std::mem::transmute(*a_vtbl.add(2));
                let a_desc1: GetDesc1Fn = std::mem::transmute(*a_vtbl.add(10));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if a_desc1(adapter, &mut desc) >= 0 {
                    let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 || desc.vendor_id == 0x1414;
                    if !is_sw {
                        let end = desc.description.iter().position(|&w| w == 0).unwrap_or(desc.description.len());
                        let name = String::from_utf16_lossy(&desc.description[..end]).trim().to_string();
                        if !name.is_empty() && !name.to_ascii_lowercase().contains("basic render driver") {
                            let vendor = match desc.vendor_id {
                                0x10DE => "NVIDIA",
                                0x1002 | 0x1022 => "AMD",
                                0x8086 => "Intel",
                                0x5143 | 0x4D4F => "Qualcomm",
                                _ => infer_vendor(&name),
                            };
                            let dedicated = desc.dedicated_video_memory as u64;
                            let shared = desc.shared_system_memory as u64;
                            let unified = dedicated < (512u64 << 20);
                            let vram_total = if unified { dedicated.max(shared) } else { dedicated };
                            let bw = gpu_bandwidth_gb_s(&name);
                            let (cores, core_unit, clusters, tensor_cores, arch) = infer_gpu_specs(&name);
                            out.push(GpuInfo {
                                name,
                                vendor: vendor.to_string(),
                                vram_total,
                                vram_used: None,
                                unified,
                                bandwidth_gb_s: bw,
                                cores,
                                core_unit,
                                clusters,
                                tensor_cores,
                                utilization_pct: None,
                                arch: arch.map(str::to_string),
                            });
                        }
                    }
                }
                a_release(adapter);
            }
            f_release(factory);
        }
        out
    }

    // ---- Source 4 (Linux): /proc/driver/nvidia + /sys/class/drm + lspci fallback ----

    #[cfg(target_os = "linux")]
    fn proc_nvidia_gpus() -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir("/proc/driver/nvidia/gpus") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let Ok(text) = std::fs::read_to_string(entry.path().join("information")) else { continue };
            if let Some(model) = text.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim().eq_ignore_ascii_case("Model").then(|| v.trim().to_string())
            }) {
                if !model.is_empty() {
                    let bw = gpu_bandwidth_gb_s(&model);
                    let (cores, core_unit, clusters, tensor_cores, arch) = infer_gpu_specs(&model);
                    out.push(GpuInfo {
                        name: model,
                        vendor: "NVIDIA".into(),
                        vram_total: 0,
                        vram_used: None,
                        unified: false,
                        bandwidth_gb_s: bw,
                        cores,
                        core_unit,
                        clusters,
                        tensor_cores,
                        utilization_pct: None,
                        arch: arch.map(str::to_string),
                    });
                }
            }
        }
        out
    }

    #[cfg(target_os = "linux")]
    fn pci_vendor_name(hex: &str) -> &'static str {
        match hex.trim().to_ascii_lowercase().as_str() {
            "0x10de" => "NVIDIA",
            "0x1002" | "0x1022" => "AMD",
            "0x8086" => "Intel",
            _ => "",
        }
    }

    #[cfg(target_os = "linux")]
    fn lspci_name_for_slot(slot: &str) -> Option<String> {
        use std::collections::HashMap;
        static SLOT_CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
        let cache = SLOT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(map) = cache.lock() {
            if let Some(hit) = map.get(slot) {
                return hit.clone();
            }
        }
        let short = slot.strip_prefix("0000:").unwrap_or(slot);
        let parsed = std::process::Command::new("lspci").args(["-s", short]).output().ok().and_then(|out| {
            if !out.status.success() {
                return None;
            }
            let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
            let after_class = line.split_once(": ")?.1.trim();
            let clean = after_class.split(" (rev ").next().unwrap_or(after_class).trim();
            (!clean.is_empty()).then(|| clean.to_string())
        });
        if let Ok(mut map) = cache.lock() {
            map.insert(slot.to_string(), parsed.clone());
        }
        parsed
    }

    #[cfg(target_os = "linux")]
    fn amd_kfd_cu_counts() -> Vec<u32> {
        let Ok(entries) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else {
            return Vec::new();
        };
        let mut nodes: Vec<(u32, u32)> = Vec::new();
        for entry in entries.flatten() {
            let idx = entry.file_name().to_str().and_then(|s| s.parse::<u32>().ok()).unwrap_or(u32::MAX);
            let Ok(props) = std::fs::read_to_string(entry.path().join("properties")) else { continue };
            let (mut simd, mut simd_per_cu) = (0u32, 0u32);
            for line in props.lines() {
                let mut sp = line.split_whitespace();
                match (sp.next(), sp.next().and_then(|v| v.parse::<u32>().ok())) {
                    (Some("simd_count"), Some(v)) => simd = v,
                    (Some("simd_per_cu"), Some(v)) => simd_per_cu = v,
                    _ => {}
                }
            }
            if simd > 0 && simd_per_cu > 0 {
                nodes.push((idx, simd / simd_per_cu));
            }
        }
        nodes.sort_by_key(|(i, _)| *i);
        nodes.into_iter().map(|(_, cu)| cu).collect()
    }

    #[cfg(target_os = "linux")]
    fn drm_sysfs_gpus() -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
            return Vec::new();
        };
        let kfd_cus = amd_kfd_cu_counts();
        let mut amd_idx = 0usize;
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else { continue };
            // Only top-level card devices (`card0`, `card1`, …), skip connectors (`card0-DP-1`).
            let Some(rest) = s.strip_prefix("card") else { continue };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let dev = entry.path().join("device");
            let vendor_hex = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
            let vendor = pci_vendor_name(&vendor_hex);
            let vram_total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok());
            let utilization_pct = std::fs::read_to_string(dev.join("gpu_busy_percent"))
                .ok()
                .and_then(|t| t.trim().parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 100.0));
            if vendor.is_empty() && vram_total == 0 {
                continue;
            }
            let slot = std::fs::read_link(&dev)
                .ok()
                .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string));
            let name = std::fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .or_else(|| slot.as_deref().and_then(lspci_name_for_slot))
                .unwrap_or_else(|| match vendor {
                    "NVIDIA" => "NVIDIA GPU".into(),
                    "AMD" => "AMD Radeon GPU".into(),
                    "Intel" => "Intel Graphics".into(),
                    _ => "GPU".into(),
                });
            let vendor_final = if vendor.is_empty() { infer_vendor(&name) } else { vendor };
            let low = name.to_ascii_lowercase();
            // Intel iGPUs (`i915`/`xe`) don't expose `mem_info_vram_total`, and small AMD/Intel
            // carveouts (<512 MiB) are integrated GPUs rather than discrete VRAM cards.
            let unified = if vendor_final == "NVIDIA" {
                false
            } else if vram_total == 0 {
                match vendor_final {
                    "Intel" => !low.contains("arc"),
                    "AMD" => !low.contains("rx ") && !low.contains("instinct") && !low.contains("pro w"),
                    _ => false,
                }
            } else {
                vram_total < (512u64 << 20)
            };
            let bw = gpu_bandwidth_gb_s(&name);
            let (mut cores, mut core_unit, clusters, tensor_cores, arch) = infer_gpu_specs(&name);
            if vendor_final == "AMD" {
                if let Some(&cu) = kfd_cus.get(amd_idx) {
                    cores = Some(cu);
                    core_unit = "CUs";
                }
                amd_idx += 1;
            }
            out.push(GpuInfo {
                name,
                vendor: vendor_final.to_string(),
                vram_total,
                vram_used,
                unified,
                bandwidth_gb_s: bw,
                cores,
                core_unit,
                clusters,
                tensor_cores,
                utilization_pct,
                arch: arch.map(str::to_string),
            });
        }
        out
    }

    fn probe_all() -> Vec<GpuInfo> {
        let mut sources: Vec<Vec<GpuInfo>> = Vec::new();
        // 1. Direct NVML (fast, zero-subprocess, live VRAM used & GPU utilization for all NVIDIA cards).
        let nvml = nvml_gpus();
        let has_nvidia_live = !nvml.is_empty();
        let mut need_cuda = nvml.iter().any(|g| g.vram_total == 0 || g.cores.is_none() || g.clusters.is_none());
        if has_nvidia_live {
            sources.push(nvml);
        }
        // 2. If NVML wasn't available, try `nvidia-smi`; also query CUDA Driver API for exact
        //    SM count, CUDA core count, Tensor Core count, and Compute Capability.
        if !has_nvidia_live {
            let smi = nvidia_smi_gpus();
            if !smi.is_empty() {
                need_cuda = smi.iter().any(|g| g.vram_total == 0 || g.cores.is_none() || g.clusters.is_none());
                sources.push(smi);
            } else {
                need_cuda = true;
            }
        }
        if need_cuda {
            let cuda = cuda_driver_gpus();
            if !cuda.is_empty() {
                sources.push(cuda);
            }
        }
        // 3. OS-wide GPU enumeration (catches AMD, Intel, Qualcomm, and NVIDIA cards even when
        //    NVML / nvidia-smi aren't reachable).
        #[cfg(target_os = "windows")]
        {
            let dxgi = dxgi_gpus();
            if !dxgi.is_empty() {
                sources.push(dxgi);
            }
        }
        #[cfg(target_os = "linux")]
        {
            let has_nvidia = sources.iter().flatten().any(|g| g.is_nvidia());
            if !has_nvidia {
                let proc_nv = proc_nvidia_gpus();
                if !proc_nv.is_empty() {
                    sources.push(proc_nv);
                }
            }
            let drm = drm_sysfs_gpus();
            if !drm.is_empty() {
                sources.push(drm);
            }
        }
        merge_gpu_sources(sources)
    }

    pub fn trigger_refresh() {
        if PROBING.swap(true, Ordering::AcqRel) {
            return;
        }
        let spawned = std::thread::Builder::new().name("gpu-probe".into()).spawn(move || {
            let gpus = probe_all();
            if let Ok(mut st) = cache().lock() {
                st.gpus = gpus;
                st.last_probe = Some(Instant::now());
            }
            PROBING.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            PROBING.store(false, Ordering::Release);
        }
    }

    pub fn all() -> Vec<GpuInfo> {
        let (cached, stale) = match cache().lock() {
            Ok(st) => {
                let interval = if !st.gpus.is_empty() { Duration::from_secs(2) } else { Duration::from_secs(15) };
                let stale = match st.last_probe {
                    None => true,
                    Some(t) => t.elapsed() >= interval,
                };
                (st.gpus.clone(), stale)
            }
            Err(_) => (Vec::new(), false),
        };
        if stale {
            trigger_refresh();
        }
        cached
    }

    pub fn info() -> Option<GpuInfo> {
        all().into_iter().next()
    }
}

#[cfg(target_os = "macos")]
pub(super) mod mac_iokit {
    use std::ffi::{c_char, c_void, CStr, CString};

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingServices(main_port: u32, matching: *mut c_void, existing: *mut u32) -> i32;
        fn IOIteratorNext(iterator: u32) -> u32;
        fn IORegistryEntryCreateCFProperties(entry: u32, properties: *mut *mut c_void, allocator: *const c_void, options: u32) -> i32;
        fn IOObjectRelease(object: u32) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithCString(alloc: *const c_void, cstr: *const c_char, encoding: u32) -> *const c_void;
        fn CFStringGetCString(the_string: *const c_void, buffer: *mut c_char, buffer_size: isize, encoding: u32) -> u8;
        fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> u8;
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFRelease(cf: *const c_void);
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT64_TYPE: isize = 4;

    pub unsafe fn cf_dict_get(dict: *const c_void, key: &CStr) -> *const c_void {
        if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
            return std::ptr::null();
        }
        let k = CFStringCreateWithCString(std::ptr::null(), key.as_ptr(), K_CF_STRING_ENCODING_UTF8);
        if k.is_null() {
            return std::ptr::null();
        }
        let val = CFDictionaryGetValue(dict, k);
        CFRelease(k);
        val
    }

    pub unsafe fn cf_dict_i64(dict: *const c_void, key: &CStr) -> Option<i64> {
        let v = cf_dict_get(dict, key);
        if v.is_null() || CFGetTypeID(v) != CFNumberGetTypeID() {
            return None;
        }
        let mut out: i64 = 0;
        if CFNumberGetValue(v, K_CF_NUMBER_SINT64_TYPE, &mut out as *mut i64 as *mut c_void) != 0 {
            Some(out)
        } else {
            None
        }
    }

    pub unsafe fn cf_dict_str(dict: *const c_void, key: &CStr) -> Option<String> {
        let v = cf_dict_get(dict, key);
        if v.is_null() || CFGetTypeID(v) != CFStringGetTypeID() {
            return None;
        }
        let mut buf = [0u8; 256];
        if CFStringGetCString(v, buf.as_mut_ptr() as *mut c_char, buf.len() as isize, K_CF_STRING_ENCODING_UTF8) != 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            Some(String::from_utf8_lossy(&buf[..end]).into_owned())
        } else {
            None
        }
    }

    pub fn for_each_service<F: FnMut(*const c_void)>(class_name: &str, mut f: F) {
        let Ok(cname) = CString::new(class_name) else { return };
        unsafe {
            let matching = IOServiceMatching(cname.as_ptr());
            if matching.is_null() {
                return;
            }
            let mut iter: u32 = 0;
            // IOServiceGetMatchingServices consumes one reference to `matching`.
            if IOServiceGetMatchingServices(0, matching, &mut iter) != 0 {
                return;
            }
            loop {
                let entry = IOIteratorNext(iter);
                if entry == 0 {
                    break;
                }
                let mut props: *mut c_void = std::ptr::null_mut();
                if IORegistryEntryCreateCFProperties(entry, &mut props, std::ptr::null(), 0) == 0 && !props.is_null() {
                    f(props as *const c_void);
                    CFRelease(props as *const c_void);
                }
                let _ = IOObjectRelease(entry);
            }
            let _ = IOObjectRelease(iter);
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) mod mac_gpu {
    use super::mac_iokit;
    use std::ffi::{c_char, c_void, CStr};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
        fn MTLCopyAllDevices() -> *mut c_void;
    }
    #[link(name = "objc")]
    extern "C" {
        fn sel_registerName(name: *const c_char) -> *const c_void;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(p: *mut c_void);
    }

    #[derive(Default, Clone)]
    struct AgxMeta {
        model: String,
        cores: Option<u32>,
        clusters: Option<u32>,
        gpu_gen: Option<u32>,
    }

    fn probe_agx_iokit() -> Vec<AgxMeta> {
        let parse = |props: *const c_void| -> Option<AgxMeta> {
            unsafe {
                let model = mac_iokit::cf_dict_str(props, c"model").unwrap_or_default();
                let mut cores = mac_iokit::cf_dict_i64(props, c"gpu-core-count").and_then(|v| (v > 0).then_some(v as u32));
                let mut clusters = None;
                let mut gpu_gen = None;
                let cfg = mac_iokit::cf_dict_get(props, c"GPUConfigurationVariable");
                if !cfg.is_null() {
                    if cores.is_none() {
                        cores = mac_iokit::cf_dict_i64(cfg, c"num_cores").and_then(|v| (v > 0).then_some(v as u32));
                    }
                    clusters = mac_iokit::cf_dict_i64(cfg, c"num_mgpus").and_then(|v| (v > 0).then_some(v as u32));
                    gpu_gen = mac_iokit::cf_dict_i64(cfg, c"gpu_gen").and_then(|v| (v > 0).then_some(v as u32));
                }
                (!model.is_empty() || cores.is_some()).then_some(AgxMeta { model, cores, clusters, gpu_gen })
            }
        };
        let mut out = Vec::new();
        mac_iokit::for_each_service("AGXAccelerator", |p| {
            if let Some(m) = parse(p) {
                out.push(m);
            }
        });
        if out.is_empty() {
            mac_iokit::for_each_service("IOAccelerator", |p| {
                if let Some(m) = parse(p) {
                    out.push(m);
                }
            });
        }
        out
    }

    fn live_utilization_pct() -> Option<f32> {
        let mut util: Option<f32> = None;
        mac_iokit::for_each_service("AGXAccelerator", |props| unsafe {
            if util.is_some() {
                return;
            }
            let perf = mac_iokit::cf_dict_get(props, c"PerformanceStatistics");
            if !perf.is_null() {
                util = mac_iokit::cf_dict_i64(perf, c"Device Utilization %")
                    .or_else(|| mac_iokit::cf_dict_i64(perf, c"Renderer Utilization %"))
                    .map(|v| (v as f32).clamp(0.0, 100.0));
            }
        });
        util
    }

    struct CachedGpu {
        dev: usize,
        name: String,
        vendor: String,
        vram_total: u64,
        unified: bool,
        bandwidth_gb_s: Option<f64>,
        cores: Option<u32>,
        core_unit: &'static str,
        clusters: Option<u32>,
        tensor_cores: Option<u32>,
        arch: Option<String>,
        sel_alloc: usize,
    }

    static GPUS: OnceLock<Mutex<Option<Vec<CachedGpu>>>> = OnceLock::new();
    static WARMING: AtomicBool = AtomicBool::new(false);

    fn cache() -> &'static Mutex<Option<Vec<CachedGpu>>> {
        GPUS.get_or_init(|| Mutex::new(None))
    }

    unsafe fn inspect_device(dev: *mut c_void, mach_bw: Option<f64>, agx: &[AgxMeta]) -> CachedGpu {
        let send_id: unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let send_u64: unsafe extern "C" fn(*mut c_void, *const c_void) -> u64 = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let send_bool: unsafe extern "C" fn(*mut c_void, *const c_void) -> bool = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let send_cstr: unsafe extern "C" fn(*mut c_void, *const c_void) -> *const c_char = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let ns_name = send_id(dev, sel_registerName(c"name".as_ptr()));
        let name = if ns_name.is_null() {
            "Apple GPU".to_string()
        } else {
            let cptr = send_cstr(ns_name, sel_registerName(c"UTF8String".as_ptr()));
            if cptr.is_null() {
                "Apple GPU".to_string()
            } else {
                CStr::from_ptr(cptr).to_string_lossy().into_owned()
            }
        };
        let vram_total = send_u64(dev, sel_registerName(c"recommendedMaxWorkingSetSize".as_ptr()));
        let unified = send_bool(dev, sel_registerName(c"hasUnifiedMemory".as_ptr()));
        let sel_alloc = sel_registerName(c"currentAllocatedSize".as_ptr()) as usize;
        let inferred = super::infer_vendor(&name);
        let vendor = if inferred.is_empty() { "Apple".to_string() } else { inferred.to_string() };
        let bandwidth_gb_s = if unified {
            mach_bw.or_else(|| super::gpu_bandwidth_gb_s(&name))
        } else {
            super::gpu_bandwidth_gb_s(&name)
        };
        let matched = agx.iter().find(|a| !a.model.is_empty() && a.model.eq_ignore_ascii_case(&name)).or_else(|| {
            vendor.eq_ignore_ascii_case("apple").then(|| agx.first()).flatten()
        });
        let (mut cores, mut core_unit, mut clusters, tensor_cores, mut arch) = {
            let (ic, iu, icl, itc, ia) = super::infer_gpu_specs(&name);
            (ic, iu, icl, itc, ia.map(str::to_string))
        };
        if let Some(m) = matched {
            if m.cores.is_some() {
                cores = m.cores;
                core_unit = "GPU cores";
            }
            if m.clusters.is_some() {
                clusters = m.clusters;
            }
            if let Some(gen) = m.gpu_gen {
                arch = Some(format!("Apple GPU Gen {gen} · Metal"));
            } else if vendor.eq_ignore_ascii_case("apple") && arch.is_none() {
                arch = Some("Apple GPU · Metal".into());
            }
        }
        CachedGpu {
            dev: dev as usize,
            name,
            vendor,
            vram_total,
            unified,
            bandwidth_gb_s,
            cores,
            core_unit,
            clusters,
            tensor_cores,
            arch,
            sel_alloc,
        }
    }

    fn probe_devices() -> Vec<CachedGpu> {
        let mach_bw = super::machine().bandwidth;
        let agx = probe_agx_iokit();
        let mut out = Vec::new();
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let send_usize: unsafe extern "C" fn(*mut c_void, *const c_void) -> usize = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_obj_at: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_void: unsafe extern "C" fn(*mut c_void, *const c_void) = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_id: unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let sel_retain = sel_registerName(c"retain".as_ptr());
            let sel_release = sel_registerName(c"release".as_ptr());

            let arr = MTLCopyAllDevices();
            if !arr.is_null() {
                let count = send_usize(arr, sel_registerName(c"count".as_ptr()));
                let sel_at = sel_registerName(c"objectAtIndex:".as_ptr());
                for i in 0..count.min(16) {
                    let dev = send_obj_at(arr, sel_at, i);
                    if !dev.is_null() {
                        let _ = send_id(dev, sel_retain);
                        out.push(inspect_device(dev, mach_bw, &agx));
                    }
                }
                send_void(arr, sel_release);
            }
            if out.is_empty() {
                let dev = MTLCreateSystemDefaultDevice();
                if !dev.is_null() {
                    out.push(inspect_device(dev, mach_bw, &agx));
                }
            }
            objc_autoreleasePoolPop(pool);
        }
        // Rank discrete / highest-VRAM GPUs first (relevant on Intel Macs with eGPU / dGPU).
        out.sort_by(|a, b| (u8::from(!b.unified), b.vram_total).cmp(&(u8::from(!a.unified), a.vram_total)));
        out
    }

    pub fn refresh() {
        if WARMING.swap(true, Ordering::AcqRel) {
            return;
        }
        let spawned = std::thread::Builder::new().name("gpu-probe".into()).spawn(|| {
            let devs = probe_devices();
            if let Ok(mut guard) = cache().lock() {
                // Release previously retained MTLDevice handles on refresh.
                if let Some(old) = guard.replace(devs) {
                    unsafe {
                        let send_void: unsafe extern "C" fn(*mut c_void, *const c_void) = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                        let sel_release = sel_registerName(c"release".as_ptr());
                        for g in old {
                            send_void(g.dev as *mut c_void, sel_release);
                        }
                    }
                }
            }
            WARMING.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            WARMING.store(false, Ordering::Release);
        }
    }

    pub fn prewarm() {
        if cache().lock().ok().is_some_and(|g| g.is_some()) {
            return;
        }
        refresh();
    }

    pub fn all() -> Vec<super::GpuInfo> {
        let Ok(guard) = cache().lock() else {
            return Vec::new();
        };
        let Some(devs) = guard.as_ref() else {
            drop(guard);
            prewarm();
            return Vec::new();
        };
        let live_util = live_utilization_pct();
        devs.iter()
            .enumerate()
            .map(|(idx, g)| {
                let vram_used = unsafe {
                    let send_u64: unsafe extern "C" fn(*mut c_void, *const c_void) -> u64 = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                    Some(send_u64(g.dev as *mut c_void, g.sel_alloc as *const c_void))
                };
                super::GpuInfo {
                    name: g.name.clone(),
                    vendor: g.vendor.clone(),
                    vram_total: g.vram_total,
                    vram_used,
                    unified: g.unified,
                    bandwidth_gb_s: g.bandwidth_gb_s,
                    cores: g.cores,
                    core_unit: g.core_unit,
                    clusters: g.clusters,
                    tensor_cores: g.tensor_cores,
                    utilization_pct: if idx == 0 { live_util } else { None },
                    arch: g.arch.clone(),
                }
            })
            .collect()
    }

    pub fn info() -> Option<super::GpuInfo> {
        all().into_iter().next()
    }
}

