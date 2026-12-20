    use super::{effective_usable_gb, evaluate_tier, recommended_local_tiers, short_gpu_name, TierFit, MODEL_TIERS};
    use modeldive_ui::sys::{GpuInfo, Machine};

    #[test]
    fn short_gpu_name_compacts_common_vendors() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4090"), "RTX 4090");
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4070 Laptop GPU"), "RTX 4070 Laptop");
        assert_eq!(short_gpu_name("AMD Radeon RX 7900 XTX"), "RX 7900 XTX");
        assert_eq!(short_gpu_name("Intel(R) Arc(TM) A770 Graphics"), "Arc A770");
        assert_eq!(short_gpu_name("Apple M3 Max"), "Apple M3 Max");
    }

    #[test]
    fn capacity_tiers_reflect_unified_and_small_machines() {
        let m4_pro = Machine {
            chip: "Apple M4 Pro".into(),
            cores: 14,
            physical_cores: 14,
            performance_cores: 10,
            efficiency_cores: 4,
            low_power_cores: 0,
            core_list: Vec::new(),
            os_name: "macOS",
            arch: "ARM64",
            memory: 48u64 << 30,
            bandwidth: Some(273.0),
        };
        let gpu = GpuInfo {
            name: "Apple M4 Pro".into(),
            vendor: "Apple".into(),
            vram_total: 37u64 << 30,
            vram_used: Some(0),
            unified: true,
            bandwidth_gb_s: Some(273.0),
            cores: Some(20),
            core_unit: "GPU cores",
            clusters: Some(2),
            tensor_cores: None,
            utilization_pct: Some(12.0),
            arch: Some("Apple GPU Gen 16 · Metal".into()),
        };
        let usable = effective_usable_gb(&m4_pro, Some(&gpu), &[], false);
        assert!((usable - 37.0).abs() < 0.1);
        let (fit_8b, spd_8b) = evaluate_tier(&MODEL_TIERS[1], usable, 48.0, Some(273.0));
        assert_eq!(fit_8b, TierFit::Instant);
        assert!(spd_8b.is_some_and(|v| v > 30.0 && v < 60.0));
        let (fit_32b, _) = evaluate_tier(&MODEL_TIERS[3], usable, 48.0, Some(273.0));
        assert_eq!(fit_32b, TierFit::Smooth);
        let (fit_70b, _) = evaluate_tier(&MODEL_TIERS[4], usable, 48.0, Some(273.0));
        assert_eq!(fit_70b, TierFit::Tight);

        let laptop_8gb = Machine {
            chip: "Entry CPU".into(),
            cores: 8,
            physical_cores: 8,
            performance_cores: 4,
            efficiency_cores: 4,
            low_power_cores: 0,
            core_list: Vec::new(),
            os_name: "Linux",
            arch: "x86_64",
            memory: 8u64 << 30,
            bandwidth: Some(60.0),
        };
        let u8 = effective_usable_gb(&laptop_8gb, None, &[], false);
        let (fit_70b_small, spd_70b_small) = evaluate_tier(&MODEL_TIERS[4], u8, 8.0, Some(60.0));
        assert_eq!(fit_70b_small, TierFit::Exceeds);
        assert!(spd_70b_small.is_none());
        let (rec_llm, _) = recommended_local_tiers(u8);
        assert!(rec_llm.contains("3B"));

        // Verify Cloud TPU HBM capacity is factored into usable accelerator memory.
        let tpu_v5e_4 = modeldive_ui::sys::AiAccelerator {
            kind: modeldive_ui::sys::AcceleratorKind::Tpu,
            name: "Google Cloud TPU v5e".into(),
            vendor: "Google".into(),
            cores: Some(4),
            core_unit: "TensorCores",
            peak_tops: Some(788.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · INT8".into(),
            memory_bytes: Some(64u64 << 30),
            bandwidth_gb_s: Some(3276.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 4,
            ready: true,
            arch: Some("TPU v5e".into()),
        };
        let u_tpu = effective_usable_gb(&laptop_8gb, None, &[tpu_v5e_4], false);
        assert!((u_tpu - 58.88).abs() < 0.2);
    }
