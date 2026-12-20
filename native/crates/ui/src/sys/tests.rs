    use super::*;

    #[test]
    fn reveal_target_validation_rejects_dangerous_inputs() {
        assert_eq!(
            validate_reveal_target("https://afify.co/modeldive"),
            Some(RevealTarget::Url("https://afify.co/modeldive".into()))
        );
        assert_eq!(
            validate_reveal_target("http://localhost:8080/health"),
            Some(RevealTarget::Url("http://localhost:8080/health".into()))
        );
        assert_eq!(validate_reveal_target("file:///etc/passwd"), None);
        assert_eq!(validate_reveal_target("smb://evil/share"), None);
        assert_eq!(validate_reveal_target("javascript:alert(1)"), None);
        assert_eq!(validate_reveal_target("ms-msdt:/id"), None);
        assert_eq!(validate_reveal_target("\\\\evil\\share\\a"), None);
        assert_eq!(validate_reveal_target("//evil/share/a"), None);
        assert_eq!(validate_reveal_target(""), None);
        assert_eq!(validate_reveal_target("/tmp/foo\nbar"), None);
        assert_eq!(validate_reveal_target("/tmp/foo\0bar"), None);
        assert_eq!(
            validate_reveal_target("-leading-dash.txt"),
            Some(RevealTarget::Local("./-leading-dash.txt".into()))
        );
        assert_eq!(
            validate_reveal_target("C:\\Users\\demo\\file.gguf"),
            Some(RevealTarget::Local("C:\\Users\\demo\\file.gguf".into()))
        );
    }

    #[test]
    fn nvidia_smi_csv_parses_multi_gpu_and_na_fields() {
        let sample = "\
NVIDIA GeForce RTX 4090, 24564, 1024\n\
NVIDIA GeForce RTX 3060 Laptop GPU, 6144, [N/A]\n\
NVIDIA Orin, [Not Supported], [N/A]\n";
        let gpus = parse_nvidia_smi_csv(sample);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vendor, "NVIDIA");
        assert_eq!(gpus[0].vram_total, 24564 * 1024 * 1024);
        assert_eq!(gpus[0].vram_used, Some(1024 * 1024 * 1024));
        assert_eq!(gpus[0].bandwidth_gb_s, Some(1008.0));
        assert!(gpus[0].is_nvidia());

        assert_eq!(gpus[1].name, "NVIDIA GeForce RTX 3060 Laptop GPU");
        assert_eq!(gpus[1].vram_total, 6144 * 1024 * 1024);
        assert_eq!(gpus[1].vram_used, None);

        // Even when nvidia-smi reports [Not Supported] for memory, the GPU must still be kept.
        assert_eq!(gpus[2].name, "NVIDIA Orin");
        assert_eq!(gpus[2].vram_total, 0);
        assert_eq!(gpus[2].vram_used, None);
    }

    #[test]
    fn hybrid_graphics_ranks_discrete_nvidia_above_igpu_and_merges_generic_drm() {
        let nvml_src = vec![GpuInfo {
            name: "NVIDIA GeForce RTX 4070 Laptop GPU".into(),
            vendor: "NVIDIA".into(),
            vram_total: 8 << 30,
            vram_used: Some(1 << 30),
            unified: false,
            bandwidth_gb_s: Some(504.0),
            cores: Some(4608),
            core_unit: "CUDA cores",
            clusters: Some(36),
            tensor_cores: Some(144),
            utilization_pct: Some(28.0),
            arch: Some("Ada Lovelace (SM 8.9)".into()),
        }];
        let drm_src = vec![
            GpuInfo {
                name: "AMD Radeon 780M Graphics".into(),
                vendor: "AMD".into(),
                vram_total: 512 << 20,
                vram_used: Some(128 << 20),
                unified: true,
                bandwidth_gb_s: None,
                cores: Some(12),
                core_unit: "CUs",
                clusters: None,
                tensor_cores: None,
                utilization_pct: None,
                arch: Some("RDNA 3 iGPU".into()),
            },
            GpuInfo {
                name: "NVIDIA GPU".into(),
                vendor: "NVIDIA".into(),
                vram_total: 0,
                vram_used: None,
                unified: false,
                bandwidth_gb_s: None,
                cores: None,
                core_unit: "GPU cores",
                clusters: None,
                tensor_cores: None,
                utilization_pct: None,
                arch: None,
            },
        ];
        let merged = merge_gpu_sources(vec![drm_src, nvml_src]);
        assert_eq!(merged.len(), 2, "generic NVIDIA DRM node must merge into the NVML RTX entry");
        assert_eq!(merged[0].name, "NVIDIA GeForce RTX 4070 Laptop GPU");
        assert_eq!(merged[0].vram_total, 8 << 30);
        assert_eq!(merged[0].vram_used, Some(1 << 30));
        assert_eq!(merged[0].cores, Some(4608));
        assert_eq!(merged[0].clusters, Some(36));
        assert_eq!(merged[0].utilization_pct, Some(28.0));
        assert_eq!(merged[1].name, "AMD Radeon 780M Graphics");
        assert!(merged[1].unified);
    }

    #[test]
    fn dual_identical_gpus_preserved_across_sources() {
        let mk = |used: Option<u64>| GpuInfo {
            name: "NVIDIA GeForce RTX 4090".into(),
            vendor: "NVIDIA".into(),
            vram_total: 24 << 30,
            vram_used: used,
            unified: false,
            bandwidth_gb_s: Some(1008.0),
            cores: Some(16384),
            core_unit: "CUDA cores",
            clusters: Some(128),
            tensor_cores: Some(512),
            utilization_pct: None,
            arch: Some("Ada Lovelace".into()),
        };
        let nvml = vec![mk(Some(2 << 30)), mk(Some(4 << 30))];
        let dxgi = vec![mk(None), mk(None)];
        let merged = merge_gpu_sources(vec![nvml, dxgi]);
        assert_eq!(merged.len(), 2, "two physical identical GPUs must stay 2 entries");
        assert_eq!(merged[0].vram_used, Some(2 << 30));
        assert_eq!(merged[1].vram_used, Some(4 << 30));
    }

    #[test]
    fn accelerator_classifiers_cover_ane_npus_and_cloud_edge_tpus() {
        // Apple Neural Engine (M4 Pro H16 & Ultra 2x ANE)
        let m4_ane = classify_apple_ane("com.apple.driver.AppleH16ANEInterface", 1, "Apple M4 Pro");
        assert_eq!(m4_ane.kind, AcceleratorKind::NeuralEngine);
        assert_eq!(m4_ane.cores, Some(16));
        assert_eq!(m4_ane.peak_tops, Some(38.0));
        let ultra_ane = classify_apple_ane("com.apple.driver.AppleH15ANEInterface", 2, "Apple M3 Ultra");
        assert_eq!(ultra_ane.cores, Some(32));
        assert_eq!(ultra_ane.peak_tops, Some(36.0));

        // Google Cloud TPU v5e & v6e Trillium multi-chip aggregation
        let v5e_4 = aggregate_accelerators(vec![
            classify_pci_accelerator(0x1ae0, 0x0063).unwrap(),
            classify_pci_accelerator(0x1ae0, 0x0063).unwrap(),
            classify_pci_accelerator(0x1ae0, 0x0063).unwrap(),
            classify_pci_accelerator(0x1ae0, 0x0063).unwrap(),
        ]);
        assert_eq!(v5e_4.len(), 1);
        assert_eq!(v5e_4[0].kind, AcceleratorKind::Tpu);
        assert_eq!(v5e_4[0].device_count, 4);
        assert_eq!(v5e_4[0].cores, Some(4));
        assert_eq!(v5e_4[0].memory_bytes, Some(64u64 << 30));

        let v6e_env = parse_cloud_tpu_env("v6e-8", None).unwrap();
        assert_eq!(v6e_env.device_count, 8);
        assert_eq!(v6e_env.memory_bytes, Some(256u64 << 30));
        assert!(v6e_env.name.contains("Trillium"));

        // Coral Edge TPU (USB & PCIe)
        assert_eq!(classify_usb_accelerator(0x18d1, 0x9302).unwrap().kind, AcceleratorKind::Tpu);
        assert_eq!(classify_pci_accelerator(0x1ac1, 0x089a).unwrap().kind, AcceleratorKind::Tpu);

        // Windows PnP NPUs (Intel AI Boost, AMD Ryzen AI XDNA 2, Qualcomm Hexagon)
        assert_eq!(classify_pnp_accelerator("PCI\\VEN_8086&DEV_643E&SUBSYS_0000", "Intel(R) AI Boost").unwrap().peak_tops, Some(48.0));
        assert_eq!(classify_pnp_accelerator("PCI\\VEN_1022&DEV_17F0&SUBSYS_0000", "AMD NPU").unwrap().peak_tops, Some(50.0));
        assert_eq!(classify_pnp_accelerator("ACPI\\QCOM0A01", "Qualcomm Hexagon NPU").unwrap().kind, AcceleratorKind::Npu);

        // NVIDIA CUDA SM -> CUDA/Tensor core derivation
        assert_eq!(cuda_cores_per_sm(8, 9), (128, 4, "Ada Lovelace"));
        assert_eq!(cuda_cores_per_sm(9, 0), (128, 4, "Hopper"));
        assert_eq!(cuda_cores_per_sm(12, 0), (128, 4, "Blackwell"));

        // On bare-metal Apple Silicon macOS host (not virtualized CI VMs lacking ANE passthrough),
        // verify the real Neural Engine is detected.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let accs = ai_accelerators();
            let ane = accs.iter().find(|a| a.kind == AcceleratorKind::NeuralEngine);
            if let Some(a) = ane {
                assert!(a.cores.unwrap_or(0) >= 16);
            } else if std::env::var_os("CI").is_none() {
                panic!("Apple Silicon host must detect Apple Neural Engine");
            }
        }
    }

    #[test]
    fn machine_reports_real_hardware() {
        let m = machine();
        assert!(!m.chip.is_empty());
        assert!(m.cores >= 1);
        assert!(m.physical_cores >= 1);
        assert_eq!(m.core_list.len(), m.physical_cores);
        assert!(m.memory > 0);
        let mut sampler = CpuLoadSampler::default();
        let _ = sampler.sample(); // seeds baseline without panicking
    }

    #[test]
    fn per_core_classifiers_handle_homogeneous_and_hybrid_topologies() {
        assert_eq!(parse_cpulist("0-3,8,10-12"), vec![0, 1, 2, 3, 8, 10, 11, 12]);
        // Homogeneous Ryzen/Xeon
        assert_eq!(
            classify_efficiency_classes(&[0, 0, 0, 0]),
            vec![CoreKind::Standard; 4]
        );
        // 2-tier hybrid (Intel 13th/14th gen or Apple M-series)
        assert_eq!(
            classify_efficiency_classes(&[1, 1, 0, 0]),
            vec![CoreKind::Performance, CoreKind::Performance, CoreKind::Efficiency, CoreKind::Efficiency]
        );
        // 3-tier hybrid (Intel Core Ultra P / E / LP-E)
        assert_eq!(
            classify_efficiency_classes(&[2, 1, 0]),
            vec![CoreKind::Performance, CoreKind::Efficiency, CoreKind::LowPower]
        );
        // Linux Intel PMU masks
        assert_eq!(
            classify_linux_core_tiers(&[0, 2, 4, 6], &[None; 4], &[None; 4], &[0, 2], &[4], &[6]),
            vec![CoreKind::Performance, CoreKind::Performance, CoreKind::Efficiency, CoreKind::LowPower]
        );
        // Linux ARM big.LITTLE cpu_capacity
        assert_eq!(
            classify_linux_core_tiers(
                &[0, 1, 2, 3],
                &[Some(1024), Some(1024), Some(512), Some(380)],
                &[None; 4],
                &[],
                &[],
                &[],
            ),
            vec![CoreKind::Performance, CoreKind::Performance, CoreKind::Efficiency, CoreKind::LowPower]
        );
    }
