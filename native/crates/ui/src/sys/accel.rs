//! Dedicated AI accelerator detection (Apple ANE, Intel/AMD/Qualcomm NPU, Google TPU/Coral).

#[allow(unused_imports)]
use super::*;

// =================================================================================================
// DEDICATED AI ACCELERATORS: APPLE NEURAL ENGINE (ANE), NPUs (Intel/AMD/Qualcomm/Rockchip) & TPUs
// (Google Cloud TPU v2–v6e Trillium + Google Coral Edge TPU) — ZERO EXTERNAL CRATES, ALL OSes
// =================================================================================================

/// Category of non-GPU dedicated AI compute accelerator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorKind {
    /// Apple Silicon Neural Engine (ANE).
    NeuralEngine,
    /// Neural Processing Unit (Intel AI Boost, AMD Ryzen AI XDNA, Qualcomm Hexagon, Rockchip RKNN, Habana Gaudi).
    Npu,
    /// Tensor Processing Unit (Google Cloud TPU v2/v3/v4/v5e/v5p/v6e Trillium or Google Coral Edge TPU).
    Tpu,
}

impl AcceleratorKind {
    pub fn label(self) -> &'static str {
        match self {
            AcceleratorKind::NeuralEngine => "Neural Engine",
            AcceleratorKind::Npu => "NPU",
            AcceleratorKind::Tpu => "TPU",
        }
    }

    pub fn short_badge(self) -> &'static str {
        match self {
            AcceleratorKind::NeuralEngine => "ANE",
            AcceleratorKind::Npu => "NPU",
            AcceleratorKind::Tpu => "TPU",
        }
    }
}

/// A detected Neural Engine, NPU, or TPU accelerator on this computer.
#[derive(Debug, Clone, PartialEq)]
pub struct AiAccelerator {
    pub kind: AcceleratorKind,
    pub name: String,
    pub vendor: String,
    /// Core / TensorCore / Tile / MXU count (e.g. 16 ANE cores, 4 TPU TensorCores, 8 XDNA tiles).
    pub cores: Option<u32>,
    pub core_unit: &'static str,
    /// Peak throughput in TOPS (INT8 for ANE/NPU/EdgeTPU) or TFLOPS (BF16 for Cloud TPU).
    pub peak_tops: Option<f32>,
    /// Throughput unit (`"TOPS"` or `"TFLOPS BF16"`).
    pub tops_unit: &'static str,
    /// Supported native matrix precisions (e.g. `"INT8 · FP16"`, `"BF16 · FP8 · INT8"`).
    pub precision: String,
    /// Dedicated HBM / on-device memory in bytes (e.g. Cloud TPU HBM); `None` when sharing system RAM.
    pub memory_bytes: Option<u64>,
    /// Dedicated HBM bandwidth in GB/s (Cloud TPUs).
    pub bandwidth_gb_s: Option<f64>,
    /// Native runtime/backend stack (e.g. `"CoreML · ANE"`, `"OpenVINO · DirectML"`, `"PJRT · XLA · libtpu"`).
    pub backend: String,
    /// Number of physical devices/chips aggregated into this entry (e.g. `4` on a `v5litepod-4` TPU VM).
    pub device_count: u32,
    pub ready: bool,
    pub arch: Option<String>,
}

/// Build an Apple Neural Engine summary from IOKit `H1xANELoadBalancer` metadata (`bundle_id` + `num_anes`).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn classify_apple_ane(bundle_id: &str, num_anes: u32, chip: &str) -> AiAccelerator {
    let n = num_anes.max(1);
    let low_chip = chip.to_ascii_lowercase();
    // Extract H-generation from `com.apple.driver.AppleH16ANEInterface` (H13=M1, H14=M2, H15=M3, H16=M4, H17=M5).
    let h_gen: Option<u32> = bundle_id
        .find("AppleH")
        .and_then(|pos| {
            let rest = &bundle_id[pos + 6..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        });
    let (gen_tag, tops_per_ane) = match h_gen {
        Some(13) => ("Apple H13", 11.0f32),
        Some(14) => ("Apple H14", 15.8),
        Some(15) => ("Apple H15", 18.0),
        Some(16) => ("Apple H16", 38.0),
        Some(g) if g >= 17 => ("Apple H17+", 45.0),
        _ => {
            if low_chip.contains("m5") {
                ("Apple M5 ANE", 45.0)
            } else if low_chip.contains("m4") {
                ("Apple H16", 38.0)
            } else if low_chip.contains("m3") {
                ("Apple H15", 18.0)
            } else if low_chip.contains("m2") {
                ("Apple H14", 15.8)
            } else {
                ("Apple H13", 11.0)
            }
        }
    };
    let cores_total = 16u32.saturating_mul(n);
    AiAccelerator {
        kind: AcceleratorKind::NeuralEngine,
        name: "Apple Neural Engine".into(),
        vendor: "Apple".into(),
        cores: Some(cores_total),
        core_unit: "ANE cores",
        peak_tops: Some(tops_per_ane * n as f32),
        tops_unit: "TOPS",
        precision: "INT8 · FP16".into(),
        memory_bytes: None,
        bandwidth_gb_s: None,
        backend: "CoreML · ANE".into(),
        device_count: n,
        ready: true,
        arch: Some(gen_tag.into()),
    }
}

/// Classify a PCI (vendor_id, device_id) pair into a Cloud TPU, Coral Edge TPU, or NPU.
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos", test))]
pub(crate) fn classify_pci_accelerator(vendor: u16, device: u16) -> Option<AiAccelerator> {
    match (vendor, device) {
        // ---- Google Cloud TPUs (PCI vendor 0x1ae0) ----
        (0x1ae0, 0x0027) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Cloud TPU v2/v3".into(),
            vendor: "Google".into(),
            cores: Some(2),
            core_unit: "TensorCores",
            peak_tops: Some(123.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · FP32".into(),
            memory_bytes: Some(16u64 << 30),
            bandwidth_gb_s: Some(900.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 1,
            ready: true,
            arch: Some("TPU v2/v3".into()),
        }),
        (0x1ae0, 0x005e) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Cloud TPU v4".into(),
            vendor: "Google".into(),
            cores: Some(2),
            core_unit: "TensorCores",
            peak_tops: Some(275.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · INT8 · FP32".into(),
            memory_bytes: Some(32u64 << 30),
            bandwidth_gb_s: Some(1200.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 1,
            ready: true,
            arch: Some("TPU v4".into()),
        }),
        (0x1ae0, 0x0063) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Cloud TPU v5e".into(),
            vendor: "Google".into(),
            cores: Some(1),
            core_unit: "TensorCores",
            peak_tops: Some(197.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · INT8 · INT4".into(),
            memory_bytes: Some(16u64 << 30),
            bandwidth_gb_s: Some(819.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 1,
            ready: true,
            arch: Some("TPU v5e".into()),
        }),
        (0x1ae0, 0x0062) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Cloud TPU v5p".into(),
            vendor: "Google".into(),
            cores: Some(2),
            core_unit: "TensorCores",
            peak_tops: Some(459.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · INT8 · FP32".into(),
            memory_bytes: Some(95u64 << 30),
            bandwidth_gb_s: Some(2765.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 1,
            ready: true,
            arch: Some("TPU v5p".into()),
        }),
        (0x1ae0, 0x006f) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Cloud TPU v6e (Trillium)".into(),
            vendor: "Google".into(),
            cores: Some(1),
            core_unit: "TensorCores",
            peak_tops: Some(918.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · FP8 · INT8 · INT4".into(),
            memory_bytes: Some(32u64 << 30),
            bandwidth_gb_s: Some(1640.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 1,
            ready: true,
            arch: Some("TPU v6e Trillium".into()),
        }),
        // ---- Google Coral Edge TPU (PCIe / M.2: Global Unichip 0x1ac1:0x089a) ----
        (0x1ac1, 0x089a) => Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Coral Edge TPU (PCIe)".into(),
            vendor: "Google".into(),
            cores: Some(1),
            core_unit: "MXU",
            peak_tops: Some(4.0),
            tops_unit: "TOPS",
            precision: "INT8".into(),
            memory_bytes: Some(8u64 << 20),
            bandwidth_gb_s: None,
            backend: "EdgeTPU · Apex PCIe".into(),
            device_count: 1,
            ready: true,
            arch: Some("Edge TPU".into()),
        }),
        // ---- Intel AI Boost NPU (Core Ultra Meteor/Arrow/Lunar/Panther Lake) ----
        (0x8086, 0x7d1d) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel AI Boost NPU".into(),
            vendor: "Intel".into(),
            cores: Some(2),
            core_unit: "NPU tiles",
            peak_tops: Some(11.0),
            tops_unit: "TOPS",
            precision: "INT8 · FP16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "OpenVINO · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("NPU 3720 (Meteor Lake)".into()),
        }),
        (0x8086, 0xad1d) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel AI Boost NPU".into(),
            vendor: "Intel".into(),
            cores: Some(2),
            core_unit: "NPU tiles",
            peak_tops: Some(13.0),
            tops_unit: "TOPS",
            precision: "INT8 · FP16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "OpenVINO · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("NPU 3720 (Arrow Lake)".into()),
        }),
        (0x8086, 0x643e) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel AI Boost NPU 4".into(),
            vendor: "Intel".into(),
            cores: Some(6),
            core_unit: "NPU tiles",
            peak_tops: Some(48.0),
            tops_unit: "TOPS",
            precision: "INT8 · FP16 · BF16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "OpenVINO · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("NPU 4000 (Lunar Lake)".into()),
        }),
        (0x8086, 0xb03e) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel AI Boost NPU 5".into(),
            vendor: "Intel".into(),
            cores: Some(6),
            core_unit: "NPU tiles",
            peak_tops: Some(50.0),
            tops_unit: "TOPS",
            precision: "INT8 · FP16 · FP8".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "OpenVINO · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("NPU 5000 (Panther Lake)".into()),
        }),
        // ---- AMD Ryzen AI XDNA / XDNA 2 NPU ----
        (0x1022, 0x1502) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "AMD Ryzen AI XDNA NPU".into(),
            vendor: "AMD".into(),
            cores: Some(20),
            core_unit: "AIE tiles",
            peak_tops: Some(16.0),
            tops_unit: "TOPS",
            precision: "INT8 · BF16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "Ryzen AI · DirectML · XDNA".into(),
            device_count: 1,
            ready: true,
            arch: Some("AMD XDNA 1".into()),
        }),
        (0x1022, 0x17f0) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "AMD Ryzen AI XDNA 2 NPU".into(),
            vendor: "AMD".into(),
            cores: Some(32),
            core_unit: "AIE tiles",
            peak_tops: Some(50.0),
            tops_unit: "TOPS",
            precision: "INT8 · Block FP16 · BF16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "Ryzen AI · DirectML · XDNA".into(),
            device_count: 1,
            ready: true,
            arch: Some("AMD XDNA 2".into()),
        }),
        // ---- Intel Gaudi AI Accelerator ----
        (0x1da3, _) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel Gaudi AI Accelerator".into(),
            vendor: "Intel".into(),
            cores: Some(24),
            core_unit: "TPC cores",
            peak_tops: None,
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · FP8 · FP16".into(),
            memory_bytes: Some(96u64 << 30),
            bandwidth_gb_s: Some(2450.0),
            backend: "SynapseAI · Habana".into(),
            device_count: 1,
            ready: true,
            arch: Some("Gaudi".into()),
        }),
        // ---- Qualcomm Cloud AI 100 ----
        (0x17cb, 0xa100) => Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Qualcomm Cloud AI 100".into(),
            vendor: "Qualcomm".into(),
            cores: Some(16),
            core_unit: "AI cores",
            peak_tops: Some(400.0),
            tops_unit: "TOPS",
            precision: "INT8 · FP16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "QAIC · QNN".into(),
            device_count: 1,
            ready: true,
            arch: Some("Cloud AI 100".into()),
        }),
        _ => None,
    }
}

/// Classify a USB (vendor_id, product_id) pair (Google Coral USB Accelerator).
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos", test))]
pub(crate) fn classify_usb_accelerator(vendor: u16, product: u16) -> Option<AiAccelerator> {
    if matches!((vendor, product), (0x1a6e, 0x089a) | (0x18d1, 0x9302)) {
        Some(AiAccelerator {
            kind: AcceleratorKind::Tpu,
            name: "Google Coral USB Edge TPU".into(),
            vendor: "Google".into(),
            cores: Some(1),
            core_unit: "MXU",
            peak_tops: Some(4.0),
            tops_unit: "TOPS",
            precision: "INT8".into(),
            memory_bytes: Some(8u64 << 20),
            bandwidth_gb_s: None,
            backend: "EdgeTPU · USB".into(),
            device_count: 1,
            ready: true,
            arch: Some("Edge TPU USB".into()),
        })
    } else {
        None
    }
}

/// Parse Cloud TPU environment hints (`TPU_ACCELERATOR_TYPE` like `"v5litepod-4"` or `"v6e-8"`)
/// when PCI sysfs is hidden inside a container or VM sandbox.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cloud_tpu_env(accel_type: &str, chips_hint: Option<u32>) -> Option<AiAccelerator> {
    let low = accel_type.trim().to_ascii_lowercase();
    if low.is_empty() {
        return None;
    }
    let dev_id = if low.starts_with("v6e") || low.contains("trillium") {
        0x006f
    } else if low.starts_with("v5p") {
        0x0062
    } else if low.starts_with("v5lite") || low.starts_with("v5e") {
        0x0063
    } else if low.starts_with("v4") {
        0x005e
    } else if low.starts_with("v3") || low.starts_with("v2") {
        0x0027
    } else {
        return None;
    };
    let mut a = classify_pci_accelerator(0x1ae0, dev_id)?;
    let parsed_n = low.rsplit_once('-').and_then(|(_, n)| n.parse::<u32>().ok()).filter(|&n| n > 0);
    let chips = chips_hint.or(parsed_n).unwrap_or(1).min(64);
    if chips > 1 {
        a.device_count = chips;
        a.cores = a.cores.map(|c| c.saturating_mul(chips));
        a.peak_tops = a.peak_tops.map(|t| t * chips as f32);
        a.memory_bytes = a.memory_bytes.map(|m| m.saturating_mul(chips as u64));
        a.bandwidth_gb_s = a.bandwidth_gb_s.map(|b| b * chips as f64);
    }
    Some(a)
}

/// Classify a Windows PnP hardware ID & description string into an NPU or TPU.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn classify_pnp_accelerator(hwid: &str, desc: &str) -> Option<AiAccelerator> {
    let up = hwid.to_ascii_uppercase();
    let low_desc = desc.to_ascii_lowercase();
    // 1. Exact PCI VEN_xxxx&DEV_xxxx match.
    if let (Some(vi), Some(di)) = (up.find("VEN_"), up.find("DEV_")) {
        let vh = up.get(vi + 4..vi + 8).and_then(|s| u16::from_str_radix(s, 16).ok());
        let dh = up.get(di + 4..di + 8).and_then(|s| u16::from_str_radix(s, 16).ok());
        if let (Some(v), Some(d)) = (vh, dh) {
            if let Some(a) = classify_pci_accelerator(v, d) {
                return Some(a);
            }
        }
    }
    // 2. Exact USB VID_xxxx&PID_xxxx match (Coral USB Edge TPU).
    if let (Some(vi), Some(pi)) = (up.find("VID_"), up.find("PID_")) {
        let vh = up.get(vi + 4..vi + 8).and_then(|s| u16::from_str_radix(s, 16).ok());
        let ph = up.get(pi + 4..pi + 8).and_then(|s| u16::from_str_radix(s, 16).ok());
        if let (Some(v), Some(p)) = (vh, ph) {
            if let Some(a) = classify_usb_accelerator(v, p) {
                return Some(a);
            }
        }
    }
    // 3. Qualcomm Hexagon NPU / generic Windows ComputeAccelerator NPUs by description.
    if low_desc.contains("hexagon") && (low_desc.contains("npu") || low_desc.contains("neural") || low_desc.contains("compute") || up.contains("QCOM")) {
        return Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: if desc.trim().is_empty() { "Qualcomm Hexagon NPU".into() } else { desc.trim().to_string() },
            vendor: "Qualcomm".into(),
            cores: Some(4),
            core_unit: "HVX/HMX units",
            peak_tops: Some(45.0),
            tops_unit: "TOPS",
            precision: "INT4 · INT8 · FP16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "QNN · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("Hexagon NPU".into()),
        });
    }
    if low_desc.contains("intel(r) ai boost") || low_desc.contains("intel ai boost") {
        return Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "Intel AI Boost NPU".into(),
            vendor: "Intel".into(),
            cores: Some(2),
            core_unit: "NPU tiles",
            peak_tops: None,
            tops_unit: "TOPS",
            precision: "INT8 · FP16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "OpenVINO · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("Intel NPU".into()),
        });
    }
    if low_desc.contains("amd ipu") || (low_desc.contains("ryzen") && low_desc.contains("npu")) || low_desc.contains("npu compute accelerator") {
        return Some(AiAccelerator {
            kind: AcceleratorKind::Npu,
            name: "AMD Ryzen AI NPU".into(),
            vendor: "AMD".into(),
            cores: None,
            core_unit: "AIE tiles",
            peak_tops: None,
            tops_unit: "TOPS",
            precision: "INT8 · BF16".into(),
            memory_bytes: None,
            bandwidth_gb_s: None,
            backend: "Ryzen AI · DirectML".into(),
            device_count: 1,
            ready: true,
            arch: Some("AMD XDNA".into()),
        });
    }
    None
}

/// Merge identical multi-chip accelerators (e.g. 4× Google Cloud TPU v5e chips on one VM)
/// into a single aggregated accelerator entry summing chips, TensorCores, TOPS, HBM, and bandwidth.
pub(crate) fn aggregate_accelerators(items: Vec<AiAccelerator>) -> Vec<AiAccelerator> {
    let mut out: Vec<AiAccelerator> = Vec::new();
    for item in items {
        if let Some(existing) = out.iter_mut().find(|a| a.kind == item.kind && a.name == item.name && a.vendor == item.vendor) {
            existing.device_count = existing.device_count.saturating_add(item.device_count);
            if let (Some(a), Some(b)) = (existing.cores, item.cores) {
                existing.cores = Some(a.saturating_add(b));
            }
            if let (Some(a), Some(b)) = (existing.peak_tops, item.peak_tops) {
                existing.peak_tops = Some(a + b);
            }
            if let (Some(a), Some(b)) = (existing.memory_bytes, item.memory_bytes) {
                existing.memory_bytes = Some(a.saturating_add(b));
            }
            if let (Some(a), Some(b)) = (existing.bandwidth_gb_s, item.bandwidth_gb_s) {
                existing.bandwidth_gb_s = Some(a + b);
            }
            existing.ready |= item.ready;
        } else {
            out.push(item);
        }
    }
    out.sort_by_key(|a| match a.kind {
        AcceleratorKind::Tpu => 0u8,
        AcceleratorKind::NeuralEngine => 1,
        AcceleratorKind::Npu => 2,
    });
    out
}

pub(super) mod ai_accel {
    use super::{aggregate_accelerators, AiAccelerator};
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<Option<Vec<AiAccelerator>>>> = OnceLock::new();

    fn cache() -> &'static Mutex<Option<Vec<AiAccelerator>>> {
        CACHE.get_or_init(|| Mutex::new(None))
    }

    #[cfg(target_os = "macos")]
    fn probe_os() -> Vec<AiAccelerator> {
        use super::{classify_apple_ane, classify_pci_accelerator, classify_usb_accelerator, mac_iokit};
        let mut raw = Vec::new();
        let chip = super::machine().chip;
        // 1. Apple Neural Engine via IOKit `H1xANELoadBalancer`.
        let mut found_ane = false;
        mac_iokit::for_each_service("H1xANELoadBalancer", |props| unsafe {
            if found_ane {
                return;
            }
            let bundle = mac_iokit::cf_dict_str(props, c"CFBundleIdentifier").unwrap_or_default();
            let dev_props = mac_iokit::cf_dict_get(props, c"DeviceProperties");
            let num_anes = if !dev_props.is_null() {
                mac_iokit::cf_dict_i64(dev_props, c"ANEDevicePropertyNumANEs").and_then(|v| (v > 0).then_some(v as u32)).unwrap_or(1)
            } else {
                1
            };
            raw.push(classify_apple_ane(&bundle, num_anes, &chip));
            found_ane = true;
        });
        // 2. USB Coral Edge TPU (`IOUSBHostDevice`).
        mac_iokit::for_each_service("IOUSBHostDevice", |props| unsafe {
            if let (Some(v), Some(p)) = (mac_iokit::cf_dict_i64(props, c"idVendor"), mac_iokit::cf_dict_i64(props, c"idProduct")) {
                if let Some(acc) = classify_usb_accelerator(v as u16, p as u16) {
                    raw.push(acc);
                }
            }
        });
        // 3. PCIe Coral Edge TPU (`IOPCIDevice`).
        mac_iokit::for_each_service("IOPCIDevice", |props| unsafe {
            if let (Some(v), Some(d)) = (mac_iokit::cf_dict_i64(props, c"vendor-id"), mac_iokit::cf_dict_i64(props, c"device-id")) {
                if let Some(acc) = classify_pci_accelerator(v as u16, d as u16) {
                    raw.push(acc);
                }
            }
        });
        aggregate_accelerators(raw)
    }

    #[cfg(target_os = "linux")]
    fn probe_os() -> Vec<AiAccelerator> {
        use super::{classify_pci_accelerator, classify_usb_accelerator, parse_cloud_tpu_env, AcceleratorKind};
        let mut raw = Vec::new();
        let parse_hex16 = |p: std::path::PathBuf| -> Option<u16> {
            let s = std::fs::read_to_string(p).ok()?;
            let t = s.trim().trim_start_matches("0x").trim_start_matches("0X");
            u16::from_str_radix(t, 16).ok()
        };
        // 1. PCI devices: Cloud TPUs (0x1ae0), Coral PCIe (0x1ac1), Intel NPU, AMD XDNA, Gaudi, QAIC.
        if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
            for entry in entries.flatten() {
                let p = entry.path();
                if let (Some(v), Some(d)) = (parse_hex16(p.join("vendor")), parse_hex16(p.join("device"))) {
                    if let Some(acc) = classify_pci_accelerator(v, d) {
                        raw.push(acc);
                    }
                }
            }
        }
        // 2. USB devices: Coral USB Edge TPU.
        if let Ok(entries) = std::fs::read_dir("/sys/bus/usb/devices") {
            for entry in entries.flatten() {
                let p = entry.path();
                if let (Some(v), Some(prod)) = (parse_hex16(p.join("idVendor")), parse_hex16(p.join("idProduct"))) {
                    if let Some(acc) = classify_usb_accelerator(v, prod) {
                        raw.push(acc);
                    }
                }
            }
        }
        // 3. Linux `/sys/class/accel` fallback for NPUs not matched by PCI ID above.
        let has_npu = raw.iter().any(|a| a.kind == AcceleratorKind::Npu);
        if !has_npu {
            if let Ok(entries) = std::fs::read_dir("/sys/class/accel") {
                for entry in entries.flatten() {
                    let uev = std::fs::read_to_string(entry.path().join("device/uevent")).unwrap_or_default().to_ascii_lowercase();
                    if uev.contains("intel_vpu") || uev.contains("ivpu") {
                        raw.push(AiAccelerator {
                            kind: AcceleratorKind::Npu,
                            name: "Intel AI Boost NPU".into(),
                            vendor: "Intel".into(),
                            cores: None,
                            core_unit: "NPU tiles",
                            peak_tops: None,
                            tops_unit: "TOPS",
                            precision: "INT8 · FP16".into(),
                            memory_bytes: None,
                            bandwidth_gb_s: None,
                            backend: "OpenVINO · Linux accel".into(),
                            device_count: 1,
                            ready: true,
                            arch: Some("Intel VPU".into()),
                        });
                    } else if uev.contains("amdxdna") {
                        raw.push(AiAccelerator {
                            kind: AcceleratorKind::Npu,
                            name: "AMD Ryzen AI XDNA NPU".into(),
                            vendor: "AMD".into(),
                            cores: None,
                            core_unit: "AIE tiles",
                            peak_tops: None,
                            tops_unit: "TOPS",
                            precision: "INT8 · BF16".into(),
                            memory_bytes: None,
                            bandwidth_gb_s: None,
                            backend: "XDNA · Linux accel".into(),
                            device_count: 1,
                            ready: true,
                            arch: Some("AMD XDNA".into()),
                        });
                    }
                }
            }
        }
        // 4. Rockchip RKNN NPU (`/dev/rknpu`).
        if std::path::Path::new("/dev/rknpu").exists() {
            raw.push(AiAccelerator {
                kind: AcceleratorKind::Npu,
                name: "Rockchip RKNN NPU".into(),
                vendor: "Rockchip".into(),
                cores: Some(3),
                core_unit: "NPU cores",
                peak_tops: Some(6.0),
                tops_unit: "TOPS",
                precision: "INT4 · INT8 · FP16".into(),
                memory_bytes: None,
                bandwidth_gb_s: None,
                backend: "RKNN · /dev/rknpu".into(),
                device_count: 1,
                ready: true,
                arch: Some("RKNN".into()),
            });
        }
        // 5. Cloud TPU container/VM environment fallback when PCI sysfs is masked.
        if !raw.iter().any(|a| a.kind == AcceleratorKind::Tpu) {
            if let Ok(t) = std::env::var("TPU_ACCELERATOR_TYPE") {
                let chips = std::env::var("TPU_CHIPS_PER_HOST_BOUNDS").ok().and_then(|s| {
                    let prod: u32 = s.split(',').filter_map(|p| p.trim().parse::<u32>().ok()).product();
                    (prod > 0).then_some(prod)
                });
                if let Some(acc) = parse_cloud_tpu_env(&t, chips) {
                    raw.push(acc);
                }
            } else if std::path::Path::new("/dev/apex_0").exists() {
                if let Some(acc) = classify_pci_accelerator(0x1ac1, 0x089a) {
                    raw.push(acc);
                }
            }
        }
        aggregate_accelerators(raw)
    }

    #[cfg(target_os = "windows")]
    fn probe_os() -> Vec<AiAccelerator> {
        use super::classify_pnp_accelerator;
        use std::ffi::c_void;

        #[repr(C)]
        struct SpDevinfoData {
            cb_size: u32,
            class_guid: [u8; 16],
            dev_inst: u32,
            reserved: usize,
        }

        #[link(name = "setupapi")]
        extern "system" {
            fn SetupDiGetClassDevsW(class_guid: *const c_void, enumerator: *const u16, hwnd_parent: *mut c_void, flags: u32) -> *mut c_void;
            fn SetupDiEnumDeviceInfo(dev_info_set: *mut c_void, member_index: u32, dev_info_data: *mut SpDevinfoData) -> i32;
            fn SetupDiGetDeviceRegistryPropertyW(
                dev_info_set: *mut c_void,
                dev_info_data: *mut SpDevinfoData,
                property: u32,
                property_reg_data_type: *mut u32,
                property_buffer: *mut u8,
                property_buffer_size: u32,
                required_size: *mut u32,
            ) -> i32;
            fn SetupDiDestroyDeviceInfoList(dev_info_set: *mut c_void) -> i32;
        }

        const DIGCF_PRESENT: u32 = 0x0000_0002;
        const DIGCF_ALLCLASSES: u32 = 0x0000_0004;
        const SPDRP_DEVICEDESC: u32 = 0x0000_0000;
        const SPDRP_HARDWAREID: u32 = 0x0000_0001;
        let invalid_handle = (-1isize) as *mut c_void;

        let mut raw = Vec::new();
        unsafe {
            let hset = SetupDiGetClassDevsW(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), DIGCF_PRESENT | DIGCF_ALLCLASSES);
            if hset.is_null() || hset == invalid_handle {
                return raw;
            }
            let mut idx = 0u32;
            let mut hwid_buf = vec![0u16; 512];
            let mut desc_buf = vec![0u16; 256];
            loop {
                let mut info = SpDevinfoData { cb_size: std::mem::size_of::<SpDevinfoData>() as u32, class_guid: [0; 16], dev_inst: 0, reserved: 0 };
                if SetupDiEnumDeviceInfo(hset, idx, &mut info) == 0 {
                    break;
                }
                idx += 1;
                if idx > 4096 {
                    break;
                }
                let mut reg_ty = 0u32;
                let mut req = 0u32;
                let has_hwid = SetupDiGetDeviceRegistryPropertyW(
                    hset,
                    &mut info,
                    SPDRP_HARDWAREID,
                    &mut reg_ty,
                    hwid_buf.as_mut_ptr() as *mut u8,
                    (hwid_buf.len() * 2) as u32,
                    &mut req,
                ) != 0;
                let hwid = if has_hwid {
                    let words = ((req as usize) / 2).min(hwid_buf.len());
                    String::from_utf16_lossy(&hwid_buf[..words]).replace('\0', " ")
                } else {
                    String::new()
                };
                let mut desc_req = 0u32;
                let has_desc = SetupDiGetDeviceRegistryPropertyW(
                    hset,
                    &mut info,
                    SPDRP_DEVICEDESC,
                    &mut reg_ty,
                    desc_buf.as_mut_ptr() as *mut u8,
                    (desc_buf.len() * 2) as u32,
                    &mut desc_req,
                ) != 0;
                let desc = if has_desc {
                    let words = ((desc_req as usize) / 2).min(desc_buf.len());
                    let end = desc_buf[..words].iter().position(|&w| w == 0).unwrap_or(words);
                    String::from_utf16_lossy(&desc_buf[..end])
                } else {
                    String::new()
                };
                if let Some(acc) = classify_pnp_accelerator(&hwid, &desc) {
                    raw.push(acc);
                }
            }
            let _ = SetupDiDestroyDeviceInfoList(hset);
        }
        aggregate_accelerators(raw)
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    fn probe_os() -> Vec<AiAccelerator> {
        Vec::new()
    }

    pub fn refresh() {
        let probed = probe_os();
        if let Ok(mut guard) = cache().lock() {
            *guard = Some(probed);
        }
    }

    pub fn all() -> Vec<AiAccelerator> {
        if let Ok(guard) = cache().lock() {
            if let Some(v) = guard.as_ref() {
                return v.clone();
            }
        }
        let probed = probe_os();
        if let Ok(mut guard) = cache().lock() {
            *guard = Some(probed.clone());
        }
        probed
    }
}

/// Start one-time GPU & accelerator discovery off the main thread so Frame 1 never stalls waiting
/// for `MTLCopyAllDevices()`, NVML, DXGI, or `nvidia-smi`.
pub fn prewarm_gpu() {
    #[cfg(target_os = "macos")]
    mac_gpu::prewarm();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    bg_gpu::trigger_refresh();
}

/// Force a re-probe of all GPUs, Neural Engines, NPUs, and TPUs (useful after waking a hybrid dGPU
/// or attaching an eGPU / USB Coral Edge TPU).
pub fn refresh_gpu() {
    #[cfg(target_os = "macos")]
    mac_gpu::refresh();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    bg_gpu::trigger_refresh();
    ai_accel::refresh();
}

/// Query all detected Neural Engines (Apple ANE), NPUs (Intel AI Boost, AMD Ryzen AI XDNA,
/// Qualcomm Hexagon, Rockchip), and TPUs (Google Cloud TPU v2–v6e, Coral Edge TPU).
pub fn ai_accelerators() -> Vec<AiAccelerator> {
    ai_accel::all()
}

/// Query the primary GPU name and VRAM capacity / live allocation without blocking the UI thread.
/// On hybrid-graphics laptops (e.g. Intel/AMD iGPU + NVIDIA dGPU), discrete / NVIDIA cards rank first.
pub fn gpu_info() -> Option<GpuInfo> {
    #[cfg(target_os = "macos")]
    {
        mac_gpu::info()
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        bg_gpu::info()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Query all detected GPUs sorted with discrete / NVIDIA / highest-VRAM cards first.
pub fn all_gpus() -> Vec<GpuInfo> {
    #[cfg(target_os = "macos")]
    {
        mac_gpu::all()
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        bg_gpu::all()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

