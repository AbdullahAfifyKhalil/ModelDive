//! Hardware view rendering (KPI cards, GPU/NPU core grids, and readiness matrix).

use super::*;

impl View for Hardware {
    fn name(&self) -> &'static str {
        mark("Hardware")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("What the model needs from this computer: memory before and while it runs, CPU, and whether it fits")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let used = sys::memory_in_use().unwrap_or(0);
        let avail = sys::memory_available().unwrap_or(0);
        let bw = self.effective_bandwidth().unwrap_or(0.0);
        let mut s = format!("Hardware view. {} with {} cores ({} performance, {} efficiency), {} memory; ModelDive uses {} now, {} available, bandwidth about {} GB/s, compute backend {}. ", self.machine.chip, self.machine.cores, self.machine.performance_cores, self.machine.efficiency_cores, util::bytes(self.machine.memory as f64), util::bytes(used as f64), util::bytes(avail as f64), bw, modeldive_engine::gpu::backend_name());
        if !self.gpus.is_empty() {
            let list: Vec<String> = self.gpus.iter().map(|g| {
                let mut parts = Vec::new();
                if let Some(cs) = g.core_summary() {
                    parts.push(cs);
                }
                if g.vram_total > 0 {
                    parts.push(util::mem_bytes(g.vram_total as f64));
                }
                if parts.is_empty() {
                    g.name.clone()
                } else {
                    format!("{} ({})", g.name, parts.join(", "))
                }
            }).collect();
            s.push_str(&format!("Detected GPUs: {}. ", list.join(", ")));
        }
        if !self.accelerators.is_empty() {
            let list: Vec<String> = self.accelerators.iter().map(|a| {
                let mut parts = Vec::new();
                if let Some(c) = a.cores {
                    parts.push(format!("{c} {}", a.core_unit));
                }
                if let Some(t) = a.peak_tops {
                    parts.push(format!("{t:.0} {}", a.tops_unit));
                }
                if let Some(m) = a.memory_bytes {
                    parts.push(format!("{} HBM", util::mem_bytes(m as f64)));
                }
                if parts.is_empty() {
                    a.name.clone()
                } else {
                    format!("{} ({})", a.name, parts.join(", "))
                }
            }).collect();
            s.push_str(&format!("Neural / NPU / TPU accelerators: {}. ", list.join(", ")));
        }
        if let Some((maj, min)) = self.cuda_driver {
            s.push_str(&format!("NVIDIA CUDA driver {maj}.{min} detected. "));
        }
        if let Some(m) = &ctx.model {
            let n = needs(&m.summary, None);
            s.push_str(&format!("The open model's weights are {} on disk. ", util::bytes(n.weights_disk as f64)));
        }
        s
    }

    fn actions(&self) -> Vec<crate::views::ActionSpec> {
        use crate::views::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "machine {chip, cores, performance_cores, efficiency_cores, memory, bandwidth_gb_s}, gpu, gpus, compute_backend, cuda_driver, memory_in_use, memory_available, pressure, cpu_percent, and for the open model: context, weights_disk, resident, kv_cache, state, step, peak, bytes_per_token, tokens_per_second_limit, layers, verdict (fits, slow, too_big).");
        vec![
            A::new("context", mark("Set the context length"), "Set the context length the memory estimate uses (KV cache grows with it).").int("tokens", "Context length in tokens (512 to 131072, rounded to 512).").req().range(512.0, 131072.0).returns("data", data.clone()),
            A::new("read", mark("Read the estimate"), "This computer and what the open model needs from it (memory before and while running, the speed limit from bandwidth), as data.").read_only().returns("data", data.clone()),
            A::new("refresh", mark("Re-scan hardware"), "Re-probe CPUs, GPUs, VRAM, and compute drivers on this computer.").returns("data", data),
            A::new("measure_speed", mark("Measure the speed"), "Go to Benchmark with the Speed suite chosen, to measure what the estimate predicts."),
            A::new("per_tensor", mark("See the memory per tensor"), "Go to Tensors, where the weights are broken down tensor by tensor."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "context" => {
                let n = args.get("tokens").and_then(Json::as_f64)?.clamp(512.0, 131072.0);
                self.context = ((n / 512.0).round() * 512.0) as f32;
                Some(format!("context {} tokens", self.context as u64))
            }
            "read" => Some("read".into()),
            "refresh" => {
                self.refresh_devices();
                Some(format!("re-scanned hardware ({} GPU(s))", self.gpus.len()))
            }
            "measure_speed" => {
                ctx.open_in("Benchmark", crate::workspace::Target::new().action("suite", modeldive_core::obj! { "name" => "Speed" }));
                Some("opening Benchmark (Speed)".into())
            }
            "per_tensor" => {
                ctx.open_in("Tensors", crate::workspace::Target::new());
                Some("opening Tensors".into())
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let used = sys::memory_in_use().unwrap_or(0);
        let avail = sys::memory_available().unwrap_or(0);
        let bw = self.effective_bandwidth();
        let gpus_json = Json::Array(self.gpus.iter().map(gpu_json).collect());
        let primary_gpu = self.gpu.as_ref().map(gpu_json).unwrap_or(Json::Null);
        let accels_json = Json::Array(self.accelerators.iter().map(accelerator_json).collect());
        let cuda_drv = self.cuda_driver.map(|(maj, min)| format!("{maj}.{min}"));
        let cores_json = Json::Array(
            self.machine
                .core_list
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    obj! {
                        "id" => c.id as i64,
                        "type" => c.kind.label(),
                        "badge" => c.kind.badge(),
                        "cluster" => c.cluster as i64,
                        "logical_threads" => c.logical_threads as i64,
                        "max_mhz" => c.max_mhz.map(|v| v as i64),
                        "l2_kb" => c.l2_kb.map(|v| v as i64),
                        "load_pct" => self.core_loads.get(i).map(|&v| v as f64),
                    }
                })
                .collect(),
        );
        let mut j = obj! {
            "machine" => obj! {
                "chip" => self.machine.chip.clone(),
                "os" => self.machine.os_name,
                "arch" => self.machine.arch,
                "cores" => self.machine.cores as i64,
                "physical_cores" => self.machine.physical_cores as i64,
                "performance_cores" => self.machine.performance_cores as i64,
                "efficiency_cores" => self.machine.efficiency_cores as i64,
                "low_power_cores" => self.machine.low_power_cores as i64,
                "core_list" => cores_json,
                "memory" => self.machine.memory as i64,
                "bandwidth_gb_s" => bw,
            },
            "gpu" => primary_gpu,
            "gpus" => gpus_json,
            "accelerators" => accels_json,
            "tpu_supported" => true,
            "tpu_runtime_available" => modeldive_engine::gpu::tpu_runtime_available(),
            "npu_runtime_available" => modeldive_engine::gpu::npu_runtime_available(),
            "compute_backend" => modeldive_engine::gpu::backend_name(),
            "cuda_driver" => cuda_drv,
            "memory_in_use" => used as i64, "memory_available" => avail as i64, "pressure" => ["normal", "warning", "critical"][(sys::memory_pressure() as usize).min(2)],
            "cpu_percent" => self.cpu.last().map(|v| *v as f64), "context" => self.context as i64,
        };
        if let Some(m) = &ctx.model {
            let engine = m.engine.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok());
            let mut n = needs(&m.summary, engine);
            if m.kind == ModelKind::Translation {
                if let Some(s) = seq2seq_needs(&m.source.config(), n.weights_disk) {
                    n = s;
                }
            }
            let kv = n.kv_per_token * self.context as u64;
            let verdict = if n.weights_disk as f64 > self.machine.memory as f64 * 0.95 { "too_big" } else if n.weights_disk + kv > avail { "slow" } else { "fits" };
            j.insert("model", obj! {
                "weights_disk" => n.weights_disk as i64, "resident" => n.resident as i64, "kv_cache" => kv as i64, "kv_per_token" => n.kv_per_token as i64, "state" => n.state as i64, "step" => n.step as i64,
                "peak" => (n.resident + kv + n.step + n.state + used) as i64, "bytes_per_token" => n.bytes_per_token as i64,
                "tokens_per_second_limit" => bw.map(|b| b * 1e9 / n.bytes_per_token.max(1) as f64), "layers" => n.layers as i64, "verdict" => verdict, "note" => n.note.clone(),
            });
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let pal = hw_palette(t.dark);
        // Pick up background GPU discovery immediately when it lands without waiting for the 0.5 s tick.
        if self.gpu.is_none() {
            let fresh = sys::all_gpus();
            if !fresh.is_empty() {
                self.gpu = fresh.first().cloned();
                self.gpus = fresh;
            }
        }
        // Sample twice a second (and wake on a 0.5 s timer instead of spinning at 120 Hz while idle).
        let now = self.clock.elapsed().as_secs_f64();
        if self.last_tick < 0.0 || now - self.last_tick >= 0.5 {
            let dt = if self.last_tick < 0.0 { 0.5 } else { (now - self.last_tick).max(1e-3) };
            self.last_tick = now;
            let cpu = sys::cpu_seconds();
            self.cpu.push(((cpu - self.last_cpu) / dt / self.machine.cores.max(1) as f64 * 100.0).clamp(0.0, 100.0) as f32);
            self.last_cpu = cpu;
            self.used = sys::memory_in_use().unwrap_or(0);
            self.avail = sys::memory_available().unwrap_or(0);
            self.pressure = sys::memory_pressure();
            self.memory.push(self.used as f32 / (1u64 << 30) as f32);
            self.gpus = sys::all_gpus();
            self.gpu = self.gpus.first().cloned();
            let vram_gb = self.gpu.as_ref().and_then(|g| g.vram_used).unwrap_or(0) as f32 / (1u64 << 30) as f32;
            self.vram.push(vram_gb);
            let logical_loads = self.core_sampler.sample();
            if !logical_loads.is_empty() {
                let mut per_phys = Vec::with_capacity(self.machine.core_list.len());
                let mut cursor = 0usize;
                for c in &self.machine.core_list {
                    let tcnt = (c.logical_threads as usize).max(1);
                    let end = (cursor + tcnt).min(logical_loads.len());
                    if cursor < end {
                        let sum: f32 = logical_loads[cursor..end].iter().sum();
                        per_phys.push((sum / (end - cursor) as f32).clamp(0.0, 100.0));
                        cursor = end;
                    } else if let Some(&v) = logical_loads.get(c.id) {
                        per_phys.push(v.clamp(0.0, 100.0));
                    } else {
                        per_phys.push(0.0);
                    }
                }
                self.core_loads = per_phys;
            }
            if self.memory.len() > HISTORY {
                self.memory.remove(0);
                self.cpu.remove(0);
                self.vram.remove(0);
            }
        }
        ui.wake_in(if self.gpu.is_none() { 0.25 } else { 0.5 });
        let has_model = ctx.model.is_some();
        let actions: Vec<String> = if has_model {
            vec![tr("Measure the speed"), tr("See the memory per tensor")]
        } else {
            Vec::new()
        };
        let binds: &[&'static str] = if has_model { &["measure_speed", "per_tensor"] } else { &[] };
        let (r, clicked) = crate::components::header::header_bound(
            ui,
            r,
            &tr("Hardware"),
            &tr("Live system telemetry, GPU accelerators, memory bandwidth, and local AI model capacity on this computer."),
            &actions,
            binds,
        );
        // The estimate here is checked by measuring (Benchmark) or broken down (Tensors).
        match clicked {
            Some(0) => ctx.open_in("Benchmark", crate::workspace::Target::new().action("suite", modeldive_core::obj! { "name" => "Speed" })),
            Some(1) => ctx.open_in("Tensors", crate::workspace::Target::new()),
            _ => {}
        }
        let used = self.used;
        let avail = self.avail;
        let pressure = (self.pressure as usize).min(2);
        let bw_display = self.effective_bandwidth().or_else(|| self.gpu.as_ref().and_then(|g| g.bandwidth_gb_s));
        let backend = modeldive_engine::gpu::backend_name();
        let cuda_active = modeldive_engine::gpu::cuda_available();
        let metal_active = cfg!(target_os = "macos") && backend.contains("Metal");
        let gpu_accel_active = metal_active || cuda_active;
        // What the open model takes, from its file (the footprint card below has the exact parts).
        let model_take = ctx.model.as_ref().map(|m| (m.name(), needs(&m.summary, None).resident));
        let mut do_refresh = false;
        let mut do_demo = false;
        let mut do_open = false;
        let mut do_zoo = false;

        ui.scroll(id("hw-scroll"), r, |ui, r| {
            // Reserve a clean gutter on the scrollbar edge so trailing labels never touch the thumb in LTR or RTL.
            let r = if ui.state.rtl { r.pad(12.0, 0.0, 0.0, 0.0) } else { r.pad(0.0, 0.0, 12.0, 0.0) };
            let mut y = r.y;

            // The machine itself comes first; the figures follow under it.
            let stage_h = (r.w * 0.42).clamp(300.0, 480.0);
            let resting = crate::components::stagecraft::one_sentence(&[tr("There is room for a model"), tr("Other apps use most of the memory. Close some before a big model."), tr("Memory is nearly full. Choose a smaller model, or a 4-bit one.")][pressure]);
            self.machine_picture(ui, Rect::new(r.x, y, r.w, stage_h), model_take.clone(), bw_display, &resting);
            y += stage_h + 10.0;

            // =========================================================================
            // 1. SIX PRO HARDWARE KPI CARDS (3×2 on desktop/compact, 2×3 on narrow)
            // =========================================================================
            let kpi_cols = if r.w >= 640.0 { 3 } else { 2 };
            let kpi_rows = if kpi_cols == 3 { 2 } else { 3 };
            let kpi_h = 78.0;
            let kpi_gap = 9.0;
            let mut kpi_rects: Vec<Rect> = Vec::with_capacity(6);
            for row_i in 0..kpi_rows {
                let row_r = Rect::new(r.x, y + row_i as f32 * (kpi_h + kpi_gap), r.w, kpi_h);
                kpi_rects.extend(row_r.columns(kpi_cols, kpi_gap));
            }

            // Card 0: Processor / Chip
            let arch_lbl = os_arch_label();
            let apple_unified = self.machine.chip.contains("Apple")
                || self.gpu.as_ref().is_some_and(|g| g.vendor.eq_ignore_ascii_case("Apple"));
            let chip_sub = if self.gpu.as_ref().is_some_and(|g| g.unified) {
                if apple_unified {
                    tr("Unified SoC · Shared CPU/GPU memory")
                } else {
                    String::from("Integrated GPU · Shared RAM")
                }
            } else if gpu_accel_active {
                tr("Hardware-accelerated compute active")
            } else {
                tr("Multi-core SIMD CPU compute")
            };
            draw_kpi_card(
                ui,
                kpi_rects[0],
                HwIcon::Chip,
                pal.blue,
                None,
                &tr("PROCESSOR"),
                Some((arch_lbl, pal.blue)),
                &self.machine.chip,
                t.ink,
                format!("{} ({})", self.machine.chip, arch_lbl),
                |ui, foot| {
                    ui.label(foot, &chip_sub, 11.0, Font::Regular, t.muted);
                },
            );

            // Card 1: CPU Cores Topology
            let p_cores = self.machine.performance_cores;
            let e_cores = self.machine.efficiency_cores;
            let lp_cores = self.machine.low_power_cores;
            let phys_cores = self.machine.physical_cores;
            let core_pill = if lp_cores > 0 {
                format!("{p_cores}P+{e_cores}E+{lp_cores}LP")
            } else if e_cores > 0 {
                format!("{p_cores}P + {e_cores}E")
            } else if self.machine.cores > phys_cores {
                format!("{phys_cores}C / {}T", self.machine.cores)
            } else {
                tr("Symmetric")
            };
            let core_val = if self.machine.cores > phys_cores {
                trf("{} cores ({}T)", &[&phys_cores, &self.machine.cores])
            } else {
                trf("{} cores", &[&phys_cores])
            };
            draw_kpi_card(
                ui,
                kpi_rects[1],
                HwIcon::Cores,
                pal.cyan,
                None,
                &tr("CPU CORES"),
                Some((&core_pill, pal.cyan)),
                &core_val,
                t.ink,
                if lp_cores > 0 {
                    trf("{} physical cores ({}P + {}E + {}LP) · {} threads", &[&phys_cores, &p_cores, &e_cores, &lp_cores, &self.machine.cores])
                } else if e_cores > 0 {
                    trf("{} physical cores ({} performance + {} efficiency) · {} threads", &[&phys_cores, &p_cores, &e_cores, &self.machine.cores])
                } else {
                    trf("{} physical cores · {} logical threads", &[&phys_cores, &self.machine.cores])
                },
                |ui, foot| {
                    // Mini visual core topology blocks colored by tier (P blue, E emerald, LP amber, Std cyan).
                    let total_blocks = self.machine.core_list.len().clamp(1, 24);
                    let lbl = if e_cores > 0 || lp_cores > 0 {
                        tr("Hybrid cores")
                    } else if self.machine.cores > phys_cores {
                        tr("SMT layout")
                    } else {
                        tr("All cores")
                    };
                    let lw = ui.text_width(&lbl, 10.5, Font::Regular) + 6.0;
                    let bar_w = (foot.w - lw - 8.0).max(40.0);
                    let gap = 2.0;
                    let bw = ((bar_w - gap * (total_blocks.saturating_sub(1)) as f32) / total_blocks as f32).clamp(3.0, 12.0);
                    let step = (self.machine.core_list.len() as f32 / total_blocks as f32).max(1.0);
                    for i in 0..total_blocks {
                        let bx = i as f32 * (bw + gap);
                        if bx + bw > bar_w + 0.5 {
                            break;
                        }
                        let src_i = ((i as f32 * step).floor() as usize).min(self.machine.core_list.len().saturating_sub(1));
                        let col = match self.machine.core_list.get(src_i).map(|c| c.kind).unwrap_or(sys::CoreKind::Standard) {
                            sys::CoreKind::Performance => pal.blue,
                            sys::CoreKind::Efficiency => pal.emerald,
                            sys::CoreKind::LowPower => pal.amber,
                            sys::CoreKind::Standard => pal.cyan,
                        };
                        let br = ui.at(foot, bx, bw, foot.y + 5.0, 9.0);
                        ui.canvas.fill_round_rect(br, 2.0, col);
                    }
                    ui.label_right(ui.at(foot, foot.w - lw, lw, foot.y + 2.0, 16.0), &lbl, 10.5, Font::Regular, t.muted);
                },
            );

            // Card 2: System Memory (RAM)
            let total_mem = self.machine.memory.max(1);
            let used_sys = total_mem.saturating_sub(avail);
            let used_pct = (used_sys as f32 / total_mem as f32).clamp(0.0, 1.0);
            let app_frac = (used as f32 / total_mem as f32).clamp(0.0, 1.0);
            let other_frac = (used_pct - app_frac).max(0.0);
            let free_pill = trf("{} free", &[&util::mem_bytes(avail as f64)]);
            let mem_val = util::mem_bytes(self.machine.memory as f64);
            let ram_col = if pressure == 2 { pal.rose } else if pressure == 1 { pal.amber } else { pal.emerald };
            draw_kpi_card(
                ui,
                kpi_rects[2],
                HwIcon::Memory,
                pal.emerald,
                None,
                &tr("SYSTEM MEMORY"),
                Some((&free_pill, ram_col)),
                &mem_val,
                t.ink,
                trf("{} installed · {} used · {} available right now", &[&mem_val, &util::mem_bytes(used_sys as f64), &util::mem_bytes(avail as f64)]),
                |ui, foot| {
                    let pct_lbl = format!("{:.0}%", used_pct * 100.0);
                    let pw = ui.text_width(&pct_lbl, 10.5, Font::Mono) + 6.0;
                    let bar = ui.at(foot, 0.0, (foot.w - pw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                    ui.canvas.fill_round_rect(bar, 3.5, t.track);
                    let ow = bar.w * other_frac;
                    let aw = bar.w * app_frac;
                    if ow >= 1.5 {
                        let seg = ui.at(bar, 0.0, ow, bar.y, bar.h);
                        ui.canvas.fill_round_rect(seg, 3.5f32.min(ow * 0.5), ram_col.with_alpha(0.62));
                    }
                    if aw >= 1.5 {
                        let seg = ui.at(bar, ow, aw.min(bar.w - ow), bar.y, bar.h);
                        ui.canvas.fill_round_rect(seg, 3.5f32.min(seg.w * 0.5), pal.blue);
                    }
                    ui.label_right(ui.at(foot, foot.w - pw, pw, foot.y + 2.0, 16.0), &pct_lbl, 10.5, Font::Mono, t.ink2);
                },
            );

            // Card 3: GPU & VRAM (with GPU Core Count pill & live GPU utilization!)
            if let Some(gpu) = &self.gpu {
                let short = short_gpu_name(&gpu.name);
                let core_badge = gpu.core_summary().unwrap_or_else(|| short.clone());
                let kind_cap = if gpu.unified {
                    if gpu.vendor.eq_ignore_ascii_case("Apple") || self.machine.chip.contains("Apple") {
                        tr("GPU · UNIFIED")
                    } else {
                        String::from("GPU · INTEGRATED")
                    }
                } else {
                    tr("GPU · DEDICATED")
                };
                let gpu_val = if gpu.vram_total > 0 { util::mem_bytes(gpu.vram_total as f64) } else { short.clone() };
                let vram_used = gpu.vram_used.unwrap_or(0);
                let vram_frac = if gpu.vram_total > 0 { (vram_used as f32 / gpu.vram_total as f32).clamp(0.0, 1.0) } else { 0.0 };
                let util_frac = gpu.utilization_pct.map(|u| (u / 100.0).clamp(0.0, 1.0));
                let vcol = gpu_vendor_color(gpu, pal);
                let mut tip_parts = vec![gpu.name.clone()];
                if let Some(cs) = gpu.core_summary() {
                    tip_parts.push(cs);
                }
                if let Some(tc) = gpu.tensor_cores {
                    tip_parts.push(format!("{tc} Tensor cores"));
                }
                if let Some(arch) = &gpu.arch {
                    tip_parts.push(arch.clone());
                }
                if gpu.vram_total > 0 {
                    tip_parts.push(format!("{} ({})", util::mem_bytes(gpu.vram_total as f64), if gpu.unified { tr("Unified memory") } else { tr("Dedicated VRAM") }));
                }
                let tip = tip_parts.join(" · ");
                draw_kpi_card(
                    ui,
                    kpi_rects[3],
                    HwIcon::Gpu,
                    vcol,
                    None,
                    &kind_cap,
                    Some((&core_badge, vcol)),
                    &gpu_val,
                    t.ink,
                    tip,
                    |ui, foot| {
                        let used_txt = match (gpu.utilization_pct, vram_used > 0) {
                            (Some(u), true) => format!("{u:.0}% · {}", format_live_mem(vram_used)),
                            (Some(u), false) => format!("{u:.0}% GPU"),
                            (None, true) => trf("{} active", &[&format_live_mem(vram_used)]),
                            (None, false) if gpu_accel_active => tr("Ready"),
                            (None, false) => tr("Idle"),
                        };
                        let uw = ui.text_width(&used_txt, 10.5, Font::Mono) + 6.0;
                        let bar = ui.at(foot, 0.0, (foot.w - uw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                        let meter_f = util_frac.unwrap_or(vram_frac).max(if gpu_accel_active { 0.03 } else { 0.0 });
                        draw_meter(ui, bar, meter_f, vcol, t.track);
                        ui.label_right(ui.at(foot, foot.w - uw, uw, foot.y + 2.0, 16.0), &used_txt, 10.5, Font::Mono, t.ink2);
                    },
                );
            } else {
                draw_kpi_card(
                    ui,
                    kpi_rects[3],
                    HwIcon::Gpu,
                    pal.slate,
                    None,
                    &tr("GPU ACCELERATOR"),
                    Some((&tr("CPU only"), pal.slate)),
                    &tr("Not detected"),
                    t.ink2,
                    tr("No discrete or integrated GPU detected; inference runs on CPU SIMD."),
                    |ui, foot| {
                        ui.label(foot, &tr("Click Refresh below to re-probe GPUs"), 11.0, Font::Regular, t.muted);
                    },
                );
            }

            // Card 4: Memory Bandwidth
            let bw_val = bw_display.map(|b| format!("~{b:.0} GB/s")).unwrap_or_else(|| tr("Unknown"));
            let (bw_tier, bw_frac) = match bw_display {
                Some(b) if b >= 500.0 => (tr("Very fast"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) if b >= 200.0 => (tr("Fast"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) if b >= 80.0 => (tr("Usual"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) => (tr("Slow"), ((b.ln() - 3.4) / 3.8).clamp(0.12, 1.0) as f32),
                None => (String::new(), 0.0),
            };
            draw_kpi_card(
                ui,
                kpi_rects[4],
                HwIcon::Bandwidth,
                pal.amber,
                None,
                &tr("MEMORY BANDWIDTH"),
                Some((&bw_tier, pal.amber)),
                &bw_val,
                t.ink,
                tr("Peak memory bandwidth sets the upper bound for token generation speed (tok/s) in local LLMs."),
                |ui, foot| {
                    let note = tr("LLM tok/s ceiling");
                    let nw = ui.text_width(&note, 10.5, Font::Regular) + 6.0;
                    let bar = ui.at(foot, 0.0, (foot.w - nw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                    draw_meter(ui, bar, bw_frac, pal.amber, t.track);
                    ui.label_right(ui.at(foot, foot.w - nw, nw, foot.y + 2.0, 16.0), &note, 10.5, Font::Regular, t.muted);
                },
            );

            // Card 5: Memory Pressure / Health (semantically colored!)
            let (p_col, p_lbl, p_pill, p_desc) = match pressure {
                0 => (pal.emerald, tr("Normal"), tr("Healthy"), tr("There is room for a model")),
                1 => (pal.amber, tr("Tight"), tr("Busy"), tr("Other apps use most of the memory. Close some before a big model.")),
                _ => (pal.rose, tr("Critical"), tr("High"), tr("Memory is nearly full. Choose a smaller model, or a 4-bit one.")),
            };
            let p_border = if pressure > 0 { Some(p_col.with_alpha(if t.dark { 0.55 } else { 0.45 })) } else { None };
            draw_kpi_card(
                ui,
                kpi_rects[5],
                HwIcon::Health,
                p_col,
                p_border,
                &tr("MEMORY HEALTH"),
                Some((&p_pill, p_col)),
                &p_lbl,
                p_col,
                p_desc.clone(),
                |ui, foot| {
                    ui.label(foot, &p_desc, 11.0, Font::Regular, t.ink2);
                },
            );

            y += kpi_rows as f32 * (kpi_h + kpi_gap) + 2.0;

            // =========================================================================
            // 3. COMPUTE ENGINE & ACCELERATORS PANEL (GPUs, Neural Engine, NPUs & TPUs)
            // =========================================================================
            let gpu_count = self.gpus.len().min(4);
            let accel_count = self.accelerators.len().min(4);
            let has_tpu = self.accelerators.iter().any(|a| a.kind == sys::AcceleratorKind::Tpu);
            let show_tpu_slot = !has_tpu;
            let show_nvidia_tip = !cfg!(target_os = "macos") && !cuda_active && self.gpus.iter().any(|g| g.is_nvidia());
            let show_cpu_fallback = self.gpus.is_empty() && self.last_tick >= 0.5;
            let gpu_card_h = 58.0;
            let accel_card_h = 58.0;
            let tpu_slot_h = 40.0;
            let mut panel_h = 12.0 + 28.0 + 6.0 + 24.0 + 9.0; // top pad + header + gap + capability strip + gap
            let mut cards_added = 0usize;
            if gpu_count > 0 {
                panel_h += gpu_count as f32 * (gpu_card_h + 7.0);
                cards_added += gpu_count;
            } else if show_cpu_fallback {
                panel_h += 48.0;
                cards_added += 1;
            }
            if accel_count > 0 {
                panel_h += accel_count as f32 * (accel_card_h + 7.0);
                cards_added += accel_count;
            }
            if show_tpu_slot {
                panel_h += tpu_slot_h + 7.0;
                cards_added += 1;
            }
            if cards_added > 0 {
                panel_h -= 7.0;
            }
            if show_nvidia_tip {
                panel_h += 52.0;
            }
            panel_h += 12.0;

            let eng_panel = Rect::new(r.x, y, r.w, panel_h);
            ui.canvas.fill_round_rect(eng_panel, 10.0, t.surface);
            ui.canvas.stroke_round_rect(eng_panel, 10.0, 1.0, t.border);

            let pad = 12.0;
            let inner = eng_panel.pad(14.0, pad, 14.0, pad);
            let mut ey = inner.y;

            // Header row: icon + title + status pill + Refresh button (preserving `"refresh"` binding!).
            let refresh_lbl = tr("Refresh");
            let refresh_w = ui.button_width(&refresh_lbl).max(78.0);
            let refresh_r = ui.at(inner, inner.w - refresh_w, refresh_w, ey + 1.0, 26.0);
            if crate::components::act::button(ui, "refresh", refresh_r, &refresh_lbl, ButtonKind::Normal) {
                do_refresh = true;
            }
            let lead_avail = (inner.w - refresh_w - 12.0).max(80.0);
            let e_ic = ui.at(inner, 0.0, 26.0, ey + 1.0, 26.0);
            draw_hw_icon_tile(ui.canvas, e_ic, HwIcon::Engine, pal.blue, t.dark);
            let eng_title = tr("Compute Engine & Accelerators");
            let title_w = (ui.text_width(&eng_title, 13.5, Font::Bold) + 8.0).min((lead_avail - 34.0).max(40.0));
            ui.label(ui.at(inner, 34.0, title_w, ey + 5.0, 18.0), &eng_title, 13.5, Font::Bold, t.ink);

            let status_txt = if has_tpu {
                tr("TPU and GPU in use")
            } else if gpu_accel_active && !self.accelerators.is_empty() {
                tr("GPU in use")
            } else if gpu_accel_active {
                tr("GPU in use")
            } else {
                tr("CPU in use")
            };
            let status_col = if gpu_accel_active || has_tpu { pal.emerald } else { pal.slate };
            let status_w = ui.text_width(&status_txt, 10.5, Font::Medium) + 20.0;
            if 34.0 + title_w + 8.0 + status_w <= lead_avail {
                let sr = ui.at(inner, 34.0 + title_w + 6.0, status_w, ey + 4.0, 20.0);
                draw_pill(
                    ui,
                    sr,
                    &status_txt,
                    status_col,
                    status_col.with_alpha(if t.dark { 0.17 } else { 0.11 }),
                    Some(status_col.with_alpha(0.30)),
                    10.5,
                    Font::Medium,
                );
            }
            ey += 34.0;

            // Single-line scrollable capability chips (`hstrip` — never wraps to 2 lines!).
            let mut cap_chips: Vec<(String, Color, bool)> = Vec::new();
            for part in backend.split('+').map(str::trim).filter(|s| !s.is_empty()) {
                let active_dot = gpu_accel_active || part.contains("NEON") || part.contains("AVX") || part.contains("Accelerate");
                let col = if part.contains("Metal") || part.contains("CUDA") {
                    pal.emerald
                } else if part.contains("Accelerate") || part.contains("AMX") {
                    pal.blue
                } else {
                    pal.cyan
                };
                cap_chips.push((part.to_string(), col, active_dot));
            }
            for acc in &self.accelerators {
                let lbl = match (acc.cores, acc.peak_tops) {
                    (Some(c), Some(tp)) => format!("{} ({c}c · {tp:.0} {})", acc.kind.label(), acc.tops_unit),
                    (Some(c), None) => format!("{} ({c}c)", acc.kind.label()),
                    _ => acc.kind.label().to_string(),
                };
                let col = match acc.kind {
                    sys::AcceleratorKind::Tpu => pal.amber,
                    sys::AcceleratorKind::NeuralEngine => pal.violet,
                    sys::AcceleratorKind::Npu => pal.cyan,
                };
                cap_chips.push((lbl, col, acc.ready));
            }
            if let Some((maj, min)) = self.cuda_driver {
                cap_chips.push((format!("CUDA {maj}.{min} Driver"), if cuda_active { pal.emerald } else { pal.amber }, cuda_active));
            }
            cap_chips.push((os_arch_label().to_string(), pal.slate, false));
            cap_chips.push((tr("Q4_K · Q8_0 · FP16 · BF16"), pal.violet, false));

            let chip_widths: Vec<f32> = cap_chips
                .iter()
                .map(|(txt, _, has_dot)| ui.text_width(txt, 11.0, Font::Medium) + if *has_dot { 24.0 } else { 16.0 })
                .collect();
            let total_chips_w: f32 = chip_widths.iter().sum::<f32>() + (chip_widths.len().saturating_sub(1)) as f32 * 6.0;
            let strip_r = Rect::new(inner.x, ey, inner.w, 24.0);
            crate::components::hstrip(ui, id("hw-caps-strip"), strip_r, total_chips_w, t.surface, |ui, view_r, off| {
                let mut cx = -off;
                for ((txt, col, has_dot), cw) in cap_chips.iter().zip(chip_widths.iter()) {
                    let cr = ui.at(view_r, cx, *cw, view_r.y + 1.0, 22.0);
                    ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                    ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                    if *has_dot {
                        let dot_r = ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0);
                        ui.canvas.fill_round_rect(dot_r, 3.0, *col);
                        ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                    } else {
                        ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                    }
                    cx += *cw + 6.0;
                }
            });
            ey += 32.0;

            // Detected GPUs as framed accelerator sub-cards (with GPU Core Count, Clusters, Tensor Cores & Live Load!).
            if gpu_count > 0 {
                let multi = self.gpus.len() > 1;
                for (idx, g) in self.gpus.iter().take(4).enumerate() {
                    let gc = Rect::new(inner.x, ey, inner.w, gpu_card_h);
                    let hov = ui.hover(gc);
                    ui.canvas.fill_round_rect(gc, 8.0, t.chrome);
                    ui.canvas.stroke_round_rect(gc, 8.0, 1.0, if hov { t.axis } else { t.border.with_alpha(0.75) });

                    let active_card = (idx == 0 && metal_active) || (g.is_nvidia() && cuda_active);
                    let vcol = gpu_vendor_color(g, pal);
                    let tile_r = ui.at(gc, 10.0, 36.0, gc.y + 11.0, 36.0);
                    draw_hw_icon_tile(ui.canvas, tile_r, HwIcon::Gpu, vcol, t.dark);

                    let show_meter = gc.w >= 600.0 && g.vram_total > 0;
                    let meter_w = if show_meter { 206.0 } else { 0.0 };
                    let mid_x = 58.0;
                    let mid_w = (gc.w - mid_x - meter_w - if show_meter { 22.0 } else { 12.0 }).max(100.0);

                    // Top line inside GPU card: Name + Active badge + GPU Core badge + optional Primary + Memory Type.
                    let mut ox = mid_x;
                    let name_w = (ui.text_width(&g.name, 13.0, Font::Bold) + 8.0).min(mid_w);
                    ui.label(ui.at(gc, ox, name_w, gc.y + 10.0, 19.0), &g.name, 13.0, Font::Bold, t.ink);
                    ox += name_w + 4.0;

                    let act_lbl = if active_card { tr("Active") } else { tr("Detected") };
                    let act_col = if active_card { pal.emerald } else { pal.slate };
                    let act_w = ui.text_width(&act_lbl, 10.0, Font::Medium) + 14.0;
                    if ox + act_w <= mid_x + mid_w {
                        let ar = ui.at(gc, ox, act_w, gc.y + 10.0, 18.0);
                        draw_pill(ui, ar, &act_lbl, act_col, act_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(act_col.with_alpha(0.30)), 10.0, Font::Medium);
                        ox += act_w + 6.0;
                    }
                    if let Some(core_lbl) = g.core_summary() {
                        let cw = ui.text_width(&core_lbl, 10.0, Font::Bold) + 14.0;
                        if ox + cw <= mid_x + mid_w {
                            let cr = ui.at(gc, ox, cw, gc.y + 10.0, 18.0);
                            draw_pill(ui, cr, &core_lbl, vcol, vcol.with_alpha(if t.dark { 0.20 } else { 0.11 }), Some(vcol.with_alpha(0.32)), 10.0, Font::Bold);
                            ox += cw + 6.0;
                        }
                    }
                    if multi && idx == 0 {
                        let pri = tr("Primary");
                        let pw = ui.text_width(&pri, 10.0, Font::Medium) + 14.0;
                        if ox + pw <= mid_x + mid_w {
                            let pr = ui.at(gc, ox, pw, gc.y + 10.0, 18.0);
                            draw_pill(ui, pr, &pri, pal.blue, pal.blue.with_alpha(0.12), Some(pal.blue.with_alpha(0.28)), 10.0, Font::Medium);
                            ox += pw + 6.0;
                        }
                    }
                    let mem_kind = if g.unified {
                        if g.vendor.eq_ignore_ascii_case("Apple") || self.machine.chip.contains("Apple") {
                            tr("Unified Memory")
                        } else {
                            String::from("Shared RAM")
                        }
                    } else {
                        tr("Dedicated VRAM")
                    };
                    let kw = ui.text_width(&mem_kind, 10.0, Font::Medium) + 14.0;
                    if ox + kw <= mid_x + mid_w {
                        let kr = ui.at(gc, ox, kw, gc.y + 10.0, 18.0);
                        draw_pill(ui, kr, &mem_kind, t.ink2, t.surface, Some(t.border), 10.0, Font::Medium);
                    }

                    // Bottom line inside GPU card: technical spec metadata (Vendor · Arch · Clusters/Tensor · VRAM · Bandwidth).
                    let mut meta_parts: Vec<String> = Vec::new();
                    if !g.vendor.is_empty() {
                        meta_parts.push(g.vendor.clone());
                    }
                    if let Some(arch) = &g.arch {
                        meta_parts.push(arch.clone());
                    }
                    if let Some(cl) = g.clusters {
                        let cl_lbl = if g.is_nvidia() { format!("{cl} SMs") } else { format!("{cl} clusters") };
                        meta_parts.push(cl_lbl);
                    }
                    if let Some(tc) = g.tensor_cores {
                        meta_parts.push(format!("{tc} Tensor cores"));
                    }
                    if g.vram_total > 0 {
                        match g.vram_used {
                            Some(u) if u > 0 => meta_parts.push(format!("{} / {}", format_live_mem(u), util::mem_bytes(g.vram_total as f64))),
                            _ => meta_parts.push(util::mem_bytes(g.vram_total as f64)),
                        }
                    }
                    if let Some(gb_s) = g.bandwidth_gb_s {
                        meta_parts.push(format!("~{gb_s:.0} GB/s"));
                    }
                    let meta = meta_parts.join("  ·  ");
                    ui.label(ui.at(gc, mid_x, mid_w, gc.y + 34.0, 17.0), &meta, 11.0, Font::Mono, t.ink2);

                    // Right-side Live GPU Utilization + VRAM gauge meter.
                    if show_meter {
                        let mx = gc.w - meter_w - 12.0;
                        let u_bytes = g.vram_used.unwrap_or(0);
                        let frac = (u_bytes as f32 / g.vram_total.max(1) as f32).clamp(0.0, 1.0);
                        let (top_lbl, top_val, bar_f) = if let Some(u_pct) = g.utilization_pct {
                            (tr("GPU load"), format!("{u_pct:.0}%"), (u_pct / 100.0).clamp(0.0, 1.0))
                        } else {
                            let pct_s = if u_bytes == 0 {
                                "0%".into()
                            } else if frac < 0.01 {
                                "< 1%".into()
                            } else {
                                format!("{:.0}%", frac * 100.0)
                            };
                            (tr("VRAM allocation"), pct_s, frac.max(if u_bytes > 0 { 0.02 } else { 0.0 }))
                        };
                        ui.label(ui.at(gc, mx, meter_w * 0.65, gc.y + 8.0, 15.0), &top_lbl, 10.5, Font::Medium, t.muted);
                        ui.label_right(ui.at(gc, mx + meter_w * 0.65, meter_w * 0.35, gc.y + 8.0, 15.0), &top_val, 10.5, Font::Mono, vcol);
                        let bar = ui.at(gc, mx, meter_w, gc.y + 26.0, 7.0);
                        draw_meter(ui, bar, bar_f, vcol, t.track);
                        let free_v = g.vram_total.saturating_sub(u_bytes);
                        ui.label(ui.at(gc, mx, meter_w, gc.y + 37.0, 14.0), &trf("{} available", &[&util::mem_bytes(free_v as f64)]), 10.5, Font::Mono, t.muted);
                    }

                    if hov {
                        ui.tooltip(gc, format!("{} · {}", g.name, meta));
                    }
                    ey += gpu_card_h + 7.0;
                }
            } else if show_cpu_fallback {
                let fb = Rect::new(inner.x, ey, inner.w, 42.0);
                ui.canvas.fill_round_rect(fb, 8.0, t.chrome);
                ui.canvas.stroke_round_rect(fb, 8.0, 1.0, t.border.with_alpha(0.75));
                ui.label(ui.at(fb, 12.0, (fb.w - 24.0).max(60.0), fb.y + 12.0, 18.0), &tr("No dedicated GPU detected — running on multi-core CPU SIMD."), 12.0, Font::Regular, t.ink2);
                ey += 48.0;
            }

            // Detected Dedicated AI Accelerators (Apple Neural Engine, NPUs, Cloud/Edge TPUs).
            for acc in self.accelerators.iter().take(4) {
                let ac = Rect::new(inner.x, ey, inner.w, accel_card_h);
                let hov = ui.hover(ac);
                let (acol, aicon) = match acc.kind {
                    sys::AcceleratorKind::Tpu => (pal.amber, HwIcon::Tpu),
                    sys::AcceleratorKind::NeuralEngine => (pal.violet, HwIcon::Neural),
                    sys::AcceleratorKind::Npu => (pal.cyan, HwIcon::Neural),
                };
                ui.canvas.fill_round_rect(ac, 8.0, t.chrome);
                ui.canvas.stroke_round_rect(ac, 8.0, 1.0, if hov { acol.with_alpha(0.75) } else { acol.with_alpha(if t.dark { 0.30 } else { 0.24 }) });

                let tile_r = ui.at(ac, 10.0, 36.0, ac.y + 11.0, 36.0);
                draw_hw_icon_tile(ui.canvas, tile_r, aicon, acol, t.dark);

                let show_right = ac.w >= 600.0;
                let right_w = if show_right { 206.0 } else { 0.0 };
                let mid_x = 58.0;
                let mid_w = (ac.w - mid_x - right_w - if show_right { 22.0 } else { 12.0 }).max(100.0);

                // Top line: Name + Ready pill + Core count pill + Peak TOPS pill.
                let mut ox = mid_x;
                let title_str = if acc.device_count > 1 {
                    format!("{}× {}", acc.device_count, acc.name)
                } else {
                    acc.name.clone()
                };
                let nw = (ui.text_width(&title_str, 13.0, Font::Bold) + 8.0).min(mid_w);
                ui.label(ui.at(ac, ox, nw, ac.y + 10.0, 19.0), &title_str, 13.0, Font::Bold, t.ink);
                ox += nw + 4.0;

                let st_lbl = if acc.ready { tr("Ready") } else { tr("Detected") };
                let st_col = if acc.ready { pal.emerald } else { pal.slate };
                let st_w = ui.text_width(&st_lbl, 10.0, Font::Medium) + 14.0;
                if ox + st_w <= mid_x + mid_w {
                    draw_pill(ui, ui.at(ac, ox, st_w, ac.y + 10.0, 18.0), &st_lbl, st_col, st_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(st_col.with_alpha(0.30)), 10.0, Font::Medium);
                    ox += st_w + 6.0;
                }
                if let Some(c) = acc.cores {
                    let clbl = format!("{c} {}", acc.core_unit);
                    let cw = ui.text_width(&clbl, 10.0, Font::Bold) + 14.0;
                    if ox + cw <= mid_x + mid_w {
                        draw_pill(ui, ui.at(ac, ox, cw, ac.y + 10.0, 18.0), &clbl, acol, acol.with_alpha(if t.dark { 0.20 } else { 0.11 }), Some(acol.with_alpha(0.32)), 10.0, Font::Bold);
                        ox += cw + 6.0;
                    }
                }
                if let Some(tp) = acc.peak_tops {
                    let tlbl = if tp >= 100.0 || (tp.fract()).abs() < 0.05 {
                        format!("{tp:.0} {}", acc.tops_unit)
                    } else {
                        format!("{tp:.1} {}", acc.tops_unit)
                    };
                    let tw = ui.text_width(&tlbl, 10.0, Font::Bold) + 14.0;
                    if ox + tw <= mid_x + mid_w {
                        draw_pill(ui, ui.at(ac, ox, tw, ac.y + 10.0, 18.0), &tlbl, pal.amber, pal.amber.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(pal.amber.with_alpha(0.32)), 10.0, Font::Bold);
                    }
                }

                // Bottom spec line: Vendor · Arch · Precision · HBM/Bandwidth · Backend.
                let mut parts = vec![acc.vendor.clone()];
                if let Some(arch) = &acc.arch {
                    parts.push(arch.clone());
                }
                if !acc.precision.is_empty() {
                    parts.push(acc.precision.clone());
                }
                if let Some(mem) = acc.memory_bytes {
                    parts.push(format!("{} HBM", util::mem_bytes(mem as f64)));
                }
                if let Some(bw) = acc.bandwidth_gb_s {
                    parts.push(format!("~{bw:.0} GB/s"));
                }
                parts.push(acc.backend.clone());
                let meta = parts.join("  ·  ");
                ui.label(ui.at(ac, mid_x, mid_w, ac.y + 34.0, 17.0), &meta, 11.0, Font::Mono, t.ink2);

                // Right-side visual Neural/TPU core array bar or HBM readout.
                if show_right {
                    let mx = ac.w - right_w - 12.0;
                    let top_l = match acc.kind {
                        sys::AcceleratorKind::Tpu => tr("TPU Matrix Array"),
                        sys::AcceleratorKind::NeuralEngine => tr("Neural Engine Array"),
                        sys::AcceleratorKind::Npu => tr("NPU Compute Array"),
                    };
                    let top_v = acc.peak_tops.map(|tp| format!("{tp:.0} {}", acc.tops_unit)).unwrap_or_else(|| acc.kind.short_badge().into());
                    ui.label(ui.at(ac, mx, right_w * 0.58, ac.y + 8.0, 15.0), &top_l, 10.5, Font::Medium, t.muted);
                    ui.label_right(ui.at(ac, mx + right_w * 0.58, right_w * 0.42, ac.y + 8.0, 15.0), &top_v, 10.5, Font::Mono, acol);
                    let blocks = acc.cores.unwrap_or(8).clamp(1, 24) as usize;
                    let gap = 2.0;
                    let bw = ((right_w - gap * (blocks.saturating_sub(1)) as f32) / blocks as f32).clamp(3.0, 14.0);
                    for bi in 0..blocks {
                        let bx = mx + bi as f32 * (bw + gap);
                        if bx + bw > mx + right_w + 0.5 {
                            break;
                        }
                        let br = ui.at(ac, bx, bw, ac.y + 26.0, 8.0);
                        ui.canvas.fill_round_rect(br, 2.0, acol.with_alpha(if bi % 2 == 0 { 0.88 } else { 0.55 }));
                    }
                    let sub_r = if let Some(mem) = acc.memory_bytes {
                        format!("{} HBM · {}", util::mem_bytes(mem as f64), acc.precision)
                    } else {
                        format!("{} · {}", tr("Shared memory"), acc.precision)
                    };
                    ui.label(ui.at(ac, mx, right_w, ac.y + 38.0, 14.0), &sub_r, 10.0, Font::Mono, t.muted);
                }

                if hov {
                    ui.tooltip(ac, format!("{title_str} · {meta}"));
                }
                ey += accel_card_h + 7.0;
            }

            // Compact TPU Accelerator Slot strip when no physical TPU is currently attached.
            if show_tpu_slot {
                let ts = Rect::new(inner.x, ey, inner.w, tpu_slot_h);
                ui.canvas.fill_round_rect(ts, 8.0, t.chrome.with_alpha(0.70));
                ui.canvas.stroke_round_rect(ts, 8.0, 1.0, t.border.with_alpha(0.65));
                let tic = ui.at(ts, 10.0, 24.0, ts.y + 8.0, 24.0);
                draw_hw_icon_tile(ui.canvas, tic, HwIcon::Tpu, pal.amber, t.dark);
                let mut tx = 42.0;
                let t_name = tr("TPU (Tensor Processing Unit)");
                let tnw = ui.text_width(&t_name, 12.0, Font::Bold) + 6.0;
                ui.label(ui.at(ts, tx, tnw, ts.y + 11.0, 18.0), &t_name, 12.0, Font::Bold, t.ink);
                tx += tnw + 4.0;
                let t_st = if modeldive_engine::gpu::tpu_runtime_available() { tr("Runtime Ready") } else { tr("None attached") };
                let t_sc = if modeldive_engine::gpu::tpu_runtime_available() { pal.emerald } else { pal.slate };
                let tsw = ui.text_width(&t_st, 10.0, Font::Medium) + 14.0;
                if tx + tsw <= ts.w - 12.0 {
                    draw_pill(ui, ui.at(ts, tx, tsw, ts.y + 11.0, 18.0), &t_st, t_sc, t_sc.with_alpha(if t.dark { 0.16 } else { 0.10 }), Some(t_sc.with_alpha(0.28)), 10.0, Font::Medium);
                    tx += tsw + 10.0;
                }
                if ts.w - tx > 120.0 {
                    let t_note = tr("Auto-detects Google Cloud TPU v2–v6e Trillium (PJRT / libtpu) & Coral Edge TPU (PCIe / USB)");
                    ui.label(ui.at(ts, tx, (ts.w - tx - 12.0).max(40.0), ts.y + 12.0, 16.0), &t_note, 11.0, Font::Regular, t.muted);
                }
                ey += tpu_slot_h + 7.0;
            }

            if show_nvidia_tip {
                let tip_r = Rect::new(inner.x, ey + 2.0, inner.w, 46.0);
                ui.canvas.fill_round_rect(tip_r, 8.0, pal.amber.with_alpha(if t.dark { 0.14 } else { 0.09 }));
                ui.canvas.stroke_round_rect(tip_r, 8.0, 1.0, pal.amber.with_alpha(0.35));
                let tip = match self.cuda_driver {
                    Some((maj, min)) => trf("NVIDIA driver detected (CUDA {}), but CUDA cuBLAS libraries were not found. Install the NVIDIA CUDA Toolkit to enable GPU acceleration.", &[&format!("{maj}.{min}")]),
                    None => tr("NVIDIA GPU detected, but the NVIDIA CUDA driver was not found. Install the NVIDIA driver and CUDA Toolkit to enable GPU acceleration."),
                };
                ui.paragraph(ui.at(tip_r, 12.0, (tip_r.w - 24.0).max(60.0), tip_r.y + 8.0, 34.0), &tip, 11.5, Font::Regular, pal.amber);
            }

            y = eng_panel.bottom() + 10.0;

            // =========================================================================
            // 3.5. PER-CORE CPU ARCHITECTURE & LIVE UTILIZATION GRID (ALL OSes & CPUs)
            // =========================================================================
            if !self.machine.core_list.is_empty() {
                let total_cores = self.machine.core_list.len();
                let show_n = total_cores.min(64);
                let cell_min_w = if show_n > 24 { 82.0 } else { 112.0 };
                let core_gap = 7.0;
                let inner_w = (r.w - 28.0).max(160.0);
                let cols = (((inner_w + core_gap) / (cell_min_w + core_gap)).floor() as usize).clamp(2, 12);
                let rows = show_n.div_ceil(cols);
                let cell_h = if show_n > 24 { 46.0 } else { 56.0 };
                let extra_note_h = if total_cores > show_n { 22.0 } else { 0.0 };
                let grid_h = rows as f32 * cell_h + rows.saturating_sub(1) as f32 * core_gap;
                let core_panel_h = 12.0 + 28.0 + 6.0 + 24.0 + 10.0 + grid_h + extra_note_h + 12.0;

                let core_panel = Rect::new(r.x, y, r.w, core_panel_h);
                ui.canvas.fill_round_rect(core_panel, 10.0, t.surface);
                ui.canvas.stroke_round_rect(core_panel, 10.0, 1.0, t.border);

                let cp = core_panel.pad(14.0, 12.0, 14.0, 12.0);
                let mut cy = cp.y;

                // Header row: icon + title + OS/Arch badge on trailing side.
                let c_ic = ui.at(cp, 0.0, 26.0, cy + 1.0, 26.0);
                draw_hw_icon_tile(ui.canvas, c_ic, HwIcon::Cores, pal.cyan, t.dark);
                let os_pill = format!("{} · {}", self.machine.os_name, self.machine.arch);
                let os_pw = ui.text_width(&os_pill, 10.5, Font::Mono) + 16.0;
                draw_pill(
                    ui,
                    ui.at(cp, cp.w - os_pw, os_pw, cy + 4.0, 20.0),
                    &os_pill,
                    t.ink2,
                    t.chrome,
                    Some(t.border),
                    10.5,
                    Font::Mono,
                );
                let c_title = tr("CPU Cores & Topology");
                let c_tw = (ui.text_width(&c_title, 13.5, Font::Bold) + 8.0).min((cp.w - os_pw - 42.0).max(60.0));
                ui.label(ui.at(cp, 34.0, c_tw, cy + 5.0, 18.0), &c_title, 13.5, Font::Bold, t.ink);
                let topo_sub = if self.machine.cores > self.machine.physical_cores {
                    trf("{} physical · {} logical threads", &[&self.machine.physical_cores, &self.machine.cores])
                } else {
                    trf("{} physical cores", &[&self.machine.physical_cores])
                };
                let sub_w = ui.text_width(&topo_sub, 11.0, Font::Regular) + 8.0;
                if 34.0 + c_tw + 8.0 + sub_w <= cp.w - os_pw - 8.0 {
                    ui.label(ui.at(cp, 34.0 + c_tw + 6.0, sub_w, cy + 6.0, 16.0), &topo_sub, 11.0, Font::Regular, t.muted);
                }
                cy += 34.0;

                // Single-line scrollable tier legend strip (`hstrip` — never wraps to 2 lines!).
                let std_cnt = self.machine.core_list.iter().filter(|c| c.kind == sys::CoreKind::Standard).count();
                let clusters: usize = self
                    .machine
                    .core_list
                    .iter()
                    .map(|c| c.cluster)
                    .fold(Vec::new(), |mut acc, cl| {
                        if !acc.contains(&cl) {
                            acc.push(cl);
                        }
                        acc
                    })
                    .len();
                let mut tier_chips: Vec<(String, Color, bool)> = Vec::new();
                if self.machine.performance_cores > 0 && self.machine.core_list.iter().any(|c| c.kind == sys::CoreKind::Performance) {
                    tier_chips.push((trf("{} Performance (P)", &[&self.machine.performance_cores]), pal.blue, true));
                }
                if self.machine.efficiency_cores > 0 {
                    tier_chips.push((trf("{} Efficiency (E)", &[&self.machine.efficiency_cores]), pal.emerald, true));
                }
                if self.machine.low_power_cores > 0 {
                    tier_chips.push((trf("{} Low-Power (LP)", &[&self.machine.low_power_cores]), pal.amber, true));
                }
                if std_cnt > 0 {
                    tier_chips.push((trf("{} Standard (C)", &[&std_cnt]), pal.cyan, true));
                }
                if clusters > 1 {
                    tier_chips.push((trf("{} clusters", &[&clusters]), pal.violet, false));
                }
                if self.machine.cores > self.machine.physical_cores {
                    tier_chips.push((tr("SMT / Hyper-Threading"), pal.slate, false));
                }
                if let Some(l2) = self.machine.core_list.iter().filter_map(|c| c.l2_kb).max() {
                    let l2_s = if l2 >= 1024 { format!("L2 {} MB", l2 / 1024) } else { format!("L2 {l2} KB") };
                    tier_chips.push((l2_s, pal.slate, false));
                }
                let t_widths: Vec<f32> = tier_chips
                    .iter()
                    .map(|(txt, _, dot)| ui.text_width(txt, 11.0, Font::Medium) + if *dot { 24.0 } else { 16.0 })
                    .collect();
                let t_total_w: f32 = t_widths.iter().sum::<f32>() + (t_widths.len().saturating_sub(1)) as f32 * 6.0;
                let t_strip = Rect::new(cp.x, cy, cp.w, 24.0);
                crate::components::hstrip(ui, id("hw-core-tiers"), t_strip, t_total_w, t.surface, |ui, view_r, off| {
                    let mut cx = -off;
                    for ((txt, col, has_dot), cw) in tier_chips.iter().zip(t_widths.iter()) {
                        let cr = ui.at(view_r, cx, *cw, view_r.y + 1.0, 22.0);
                        ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                        ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                        if *has_dot {
                            let dot_r = ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0);
                            ui.canvas.fill_round_rect(dot_r, 3.0, *col);
                            ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                        } else {
                            ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                        }
                        cx += *cw + 6.0;
                    }
                });
                cy += 34.0;

                // Per-core mini cards grid.
                let cell_w = ((cp.w - core_gap * (cols.saturating_sub(1)) as f32) / cols as f32).max(60.0);
                let compact_cell = cell_w < 104.0 || cell_h < 50.0;
                for (idx, core) in self.machine.core_list.iter().take(show_n).enumerate() {
                    let row_i = idx / cols;
                    let col_i = idx % cols;
                    let cell = ui.at(cp, col_i as f32 * (cell_w + core_gap), cell_w, cy + row_i as f32 * (cell_h + core_gap), cell_h);
                    let hov = ui.hover(cell);
                    let col = match core.kind {
                        sys::CoreKind::Performance => pal.blue,
                        sys::CoreKind::Efficiency => pal.emerald,
                        sys::CoreKind::LowPower => pal.amber,
                        sys::CoreKind::Standard => pal.cyan,
                    };
                    let load = self.core_loads.get(idx).copied();
                    let load_frac = load.map(|v| (v / 100.0).clamp(0.0, 1.0)).unwrap_or(0.0);

                    ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                    ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { col.with_alpha(0.75) } else { col.with_alpha(if t.dark { 0.28 } else { 0.24 }) });

                    // How busy the core is, as a level that rises and falls inside its tile.
                    let level_col = if load.is_some_and(|v| v >= 85.0) { pal.amber } else { col };
                    let level_h = (cell.h - 2.0) * load_frac;
                    if level_h > 0.5 {
                        ui.canvas.push_clip(Rect::new(cell.x, cell.bottom() - 1.0 - level_h, cell.w, level_h));
                        ui.canvas.fill_round_rect(cell.inset(1.0), 6.0, level_col.with_alpha(if t.dark { 0.30 } else { 0.20 }));
                        ui.canvas.pop_clip();
                    }

                    let pad_c = cell.pad(8.0, 6.0, 7.0, 6.0);
                    // Top row: Core index + type badge (`P` / `E` / `LP` / `C`).
                    let badge = core.kind.badge();
                    let bw = (ui.text_width(badge, 10.0, Font::Bold) + 10.0).max(20.0);
                    let br = ui.at(pad_c, pad_c.w - bw, bw, pad_c.y, 16.0);
                    draw_pill(ui, br, badge, col, col.with_alpha(if t.dark { 0.20 } else { 0.13 }), Some(col.with_alpha(0.32)), 10.0, Font::Bold);
                    let cname = if compact_cell { format!("C{}", core.id) } else { trf("Core {}", &[&core.id]) };
                    ui.label(ui.at(pad_c, 0.0, (pad_c.w - bw - 4.0).max(24.0), pad_c.y, 16.0), &cname, 11.5, Font::Bold, t.ink);

                    // Middle row: type/clock/threads label + live load %.
                    let spec = if compact_cell {
                        if core.logical_threads > 1 {
                            format!("{}T", core.logical_threads)
                        } else if let Some(mhz) = core.max_mhz {
                            format!("{:.1}G", mhz as f32 / 1000.0)
                        } else {
                            tr(core.kind.label())
                        }
                    } else if let Some(mhz) = core.max_mhz {
                        if core.logical_threads > 1 {
                            format!("{:.1} GHz · {}T", mhz as f32 / 1000.0, core.logical_threads)
                        } else {
                            format!("{:.1} GHz", mhz as f32 / 1000.0)
                        }
                    } else if core.logical_threads > 1 {
                        format!("{} · {}T", tr(core.kind.label()), core.logical_threads)
                    } else {
                        // The badge already names the kind; pointing at the tile says the rest.
                        String::new()
                    };
                    let pct_s = load.map(|v| format!("{v:.0}%")).unwrap_or_else(|| "—".into());
                    let pw = ui.text_width(&pct_s, 13.0, Font::Bold) + 4.0;
                    let low_y = pad_c.bottom() - 17.0;
                    if !spec.is_empty() {
                        ui.label(ui.at(pad_c, 0.0, (pad_c.w - pw - 4.0).max(24.0), low_y + 2.0, 14.0), &spec, 10.0, Font::Regular, t.muted);
                    }
                    ui.label_right(ui.at(pad_c, pad_c.w - pw, pw, low_y, 16.0), &crate::lang::quantity(&pct_s), 13.0, Font::Bold, if load.is_some_and(|v| v >= 80.0) { pal.amber } else { t.ink });

                    if hov {
                        let mut parts = vec![
                            trf("Core {} · {} core", &[&core.id, &tr(core.kind.label())]),
                            trf("Cluster {}", &[&core.cluster]),
                            trf("{} thread(s)", &[&core.logical_threads]),
                        ];
                        if let Some(mhz) = core.max_mhz {
                            parts.push(format!("{:.2} GHz max", mhz as f32 / 1000.0));
                        }
                        if let Some(l2) = core.l2_kb {
                            parts.push(if l2 >= 1024 { format!("L2 {} MB", l2 / 1024) } else { format!("L2 {l2} KB") });
                        }
                        if let Some(v) = load {
                            parts.push(format!("{v:.1}% active"));
                        }
                        ui.tooltip(cell, parts.join(" · "));
                    }
                }

                if total_cores > show_n {
                    ui.label(
                        Rect::new(cp.x, cy + grid_h + 6.0, cp.w, 16.0),
                        &trf("Showing first {} of {} physical cores.", &[&show_n, &total_cores]),
                        11.0,
                        Font::Regular,
                        t.muted,
                    );
                }

                y = core_panel.bottom() + 10.0;
            }

            // =========================================================================
            // 3.6. GPU CORES & NEURAL / NPU / TPU CORE TOPOLOGY GRIDS
            // =========================================================================
            let gpu_grid_info = self.gpu.as_ref().and_then(|g| {
                // Visual tile count: show exact GPU cores / CUs / Xe-cores (or SMs on high-CUDA cards), capped at 32 tiles.
                let (total_units, tile_prefix, unit_label) = if g.is_nvidia() {
                    if let Some(sm) = g.clusters {
                        (sm, "SM", "SMs")
                    } else {
                        let c = g.cores?;
                        (c.min(32), "GPU", g.core_unit)
                    }
                } else {
                    let c = g.cores?;
                    (c, if g.core_unit.contains("CU") { "CU" } else if g.core_unit.contains("Xe") { "Xe" } else { "GPU" }, g.core_unit)
                };
                Some((g, total_units, tile_prefix, unit_label))
            });
            let primary_accel = self.accelerators.first();
            if gpu_grid_info.is_some() || primary_accel.is_some() {
                let inner_w = (r.w - 28.0).max(160.0);
                let g_gap = 6.0;
                let g_cell_h = 44.0;

                // Pre-calculate heights for GPU core grid + Neural/NPU/TPU core array grid.
                let (gpu_rows, gpu_cols, gpu_tiles, gpu_group_sz) = if let Some((_, total_u, _, _)) = gpu_grid_info {
                    let tiles = (total_u as usize).clamp(1, 32);
                    let group_sz = (total_u as usize).div_ceil(tiles).max(1);
                    let cols = (((inner_w + g_gap) / (86.0 + g_gap)).floor() as usize).clamp(2, 10).min(tiles.max(2));
                    let rows = tiles.div_ceil(cols);
                    (rows, cols, tiles, group_sz)
                } else {
                    (0, 1, 0, 1)
                };
                let (acc_rows, acc_cols, acc_tiles) = if let Some(acc) = primary_accel {
                    let tiles = acc.cores.unwrap_or(8).clamp(1, 32) as usize;
                    let cols = (((inner_w + g_gap) / (86.0 + g_gap)).floor() as usize).clamp(2, 10).min(tiles.max(2));
                    let rows = tiles.div_ceil(cols);
                    (rows, cols, tiles)
                } else {
                    (0, 1, 0)
                };

                let mut acc_panel_h = 12.0 + 12.0;
                if gpu_rows > 0 {
                    acc_panel_h += 28.0 + 6.0 + 24.0 + 8.0 + gpu_rows as f32 * g_cell_h + gpu_rows.saturating_sub(1) as f32 * g_gap;
                }
                if gpu_rows > 0 && acc_rows > 0 {
                    acc_panel_h += 18.0; // divider + breathing room
                }
                if acc_rows > 0 {
                    acc_panel_h += 28.0 + 6.0 + 24.0 + 8.0 + acc_rows as f32 * g_cell_h + acc_rows.saturating_sub(1) as f32 * g_gap;
                }

                let acc_panel = Rect::new(r.x, y, r.w, acc_panel_h);
                ui.canvas.fill_round_rect(acc_panel, 10.0, t.surface);
                ui.canvas.stroke_round_rect(acc_panel, 10.0, 1.0, t.border);
                let ap = acc_panel.pad(14.0, 12.0, 14.0, 12.0);
                let mut ay = ap.y;

                // --- Sub-block A: GPU Compute Cores Grid ---
                if let Some((g, total_u, tile_prefix, unit_label)) = gpu_grid_info {
                    let vcol = gpu_vendor_color(g, pal);
                    let g_ic = ui.at(ap, 0.0, 26.0, ay + 1.0, 26.0);
                    draw_hw_icon_tile(ui.canvas, g_ic, HwIcon::Gpu, vcol, t.dark);
                    let arch_pill = g.arch.clone().unwrap_or_else(|| g.vendor.clone());
                    let apw = ui.text_width(&arch_pill, 10.5, Font::Mono) + 16.0;
                    draw_pill(ui, ui.at(ap, ap.w - apw, apw, ay + 4.0, 20.0), &arch_pill, vcol, vcol.with_alpha(if t.dark { 0.16 } else { 0.09 }), Some(vcol.with_alpha(0.30)), 10.5, Font::Mono);
                    let g_title = tr("GPU Compute Cores");
                    let g_tw = (ui.text_width(&g_title, 13.5, Font::Bold) + 8.0).min((ap.w - apw - 42.0).max(60.0));
                    ui.label(ui.at(ap, 34.0, g_tw, ay + 5.0, 18.0), &g_title, 13.5, Font::Bold, t.ink);
                    if let Some(cs) = g.core_summary() {
                        let sub = if let Some(u) = g.utilization_pct { format!("{cs} · {u:.0}% active") } else { cs };
                        let sw = ui.text_width(&sub, 11.0, Font::Regular) + 8.0;
                        if 34.0 + g_tw + 8.0 + sw <= ap.w - apw - 8.0 {
                            ui.label(ui.at(ap, 34.0 + g_tw + 6.0, sw, ay + 6.0, 16.0), &sub, 11.0, Font::Regular, t.muted);
                        }
                    }
                    ay += 34.0;

                    // Single-line GPU topology chips (`hstrip`).
                    let mut g_chips: Vec<(String, Color, bool)> = Vec::new();
                    if let Some(cs) = g.core_summary() {
                        g_chips.push((cs, vcol, true));
                    }
                    if let Some(cl) = g.clusters {
                        let cl_s = if g.is_nvidia() { format!("{cl} SMs") } else { trf("{} shader clusters", &[&cl]) };
                        g_chips.push((cl_s, pal.blue, false));
                    }
                    if let Some(tc) = g.tensor_cores {
                        g_chips.push((format!("{tc} Tensor cores"), pal.amber, true));
                    }
                    if let Some(u) = g.utilization_pct {
                        g_chips.push((format!("Live load {u:.0}%"), if u >= 80.0 { pal.amber } else { pal.emerald }, true));
                    }
                    if let Some(bw) = g.bandwidth_gb_s {
                        g_chips.push((format!("~{bw:.0} GB/s"), pal.slate, false));
                    }
                    let g_ws: Vec<f32> = g_chips.iter().map(|(s, _, d)| ui.text_width(s, 11.0, Font::Medium) + if *d { 24.0 } else { 16.0 }).collect();
                    let g_tot: f32 = g_ws.iter().sum::<f32>() + (g_ws.len().saturating_sub(1)) as f32 * 6.0;
                    crate::components::hstrip(ui, id("hw-gpu-core-chips"), Rect::new(ap.x, ay, ap.w, 24.0), g_tot, t.surface, |ui, vr, off| {
                        let mut cx = -off;
                        for ((txt, col, dot), cw) in g_chips.iter().zip(g_ws.iter()) {
                            let cr = ui.at(vr, cx, *cw, vr.y + 1.0, 22.0);
                            ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                            ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                            if *dot {
                                ui.canvas.fill_round_rect(ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0), 3.0, *col);
                                ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                            } else {
                                ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                            }
                            cx += *cw + 6.0;
                        }
                    });
                    ay += 32.0;

                    let cw = ((ap.w - g_gap * (gpu_cols.saturating_sub(1)) as f32) / gpu_cols as f32).max(64.0);
                    let n_clusters = g.clusters.unwrap_or(1).max(1) as usize;
                    let per_cluster = gpu_tiles.div_ceil(n_clusters).max(1);
                    let util_f = g.utilization_pct.map(|u| (u / 100.0).clamp(0.0, 1.0));
                    for ti in 0..gpu_tiles {
                        let ri = ti / gpu_cols;
                        let ci = ti % gpu_cols;
                        let cell = ui.at(ap, ci as f32 * (cw + g_gap), cw, ay + ri as f32 * (g_cell_h + g_gap), g_cell_h);
                        let hov = ui.hover(cell);
                        let cl_idx = ti / per_cluster;
                        let ccol = if cl_idx % 2 == 0 { vcol } else { vcol.mix(pal.blue, 0.42) };
                        ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                        ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { ccol.with_alpha(0.80) } else { ccol.with_alpha(if t.dark { 0.28 } else { 0.22 }) });
                        ui.canvas.fill_round_rect(ui.at(cell, 0.0, 3.0, cell.y + 5.0, cell.h - 10.0), 1.5, ccol.with_alpha(0.85));

                        let pc = cell.pad(8.0, 5.0, 7.0, 5.0);
                        let lbl = if gpu_group_sz > 1 {
                            let a = ti * gpu_group_sz;
                            let b = ((ti + 1) * gpu_group_sz - 1).min(total_u.saturating_sub(1) as usize);
                            format!("{tile_prefix} {a}-{b}")
                        } else {
                            format!("{tile_prefix} {ti}")
                        };
                        let badge = if n_clusters > 1 { format!("G{cl_idx}") } else { "G".into() };
                        let bw = (ui.text_width(&badge, 9.5, Font::Bold) + 8.0).max(18.0);
                        draw_pill(ui, ui.at(pc, pc.w - bw, bw, pc.y, 15.0), &badge, ccol, ccol.with_alpha(if t.dark { 0.20 } else { 0.12 }), None, 9.5, Font::Bold);
                        ui.label(ui.at(pc, 0.0, (pc.w - bw - 3.0).max(24.0), pc.y, 15.0), &lbl, 11.0, Font::Bold, t.ink);

                        let bar = Rect::new(pc.x, pc.bottom() - 5.0, pc.w, 5.0);
                        draw_meter(ui, bar, util_f.unwrap_or(if gpu_accel_active { 0.16 } else { 0.0 }), ccol, t.track);
                        let sub_l = if let Some(u) = g.utilization_pct {
                            format!("{u:.0}%")
                        } else if n_clusters > 1 {
                            format!("Cluster {cl_idx}")
                        } else {
                            unit_label.to_string()
                        };
                        ui.label(ui.at(pc, 0.0, pc.w, pc.y + 16.0, 13.0), &sub_l, 9.5, Font::Mono, t.muted);

                        if hov {
                            ui.tooltip(cell, format!("{} · {} · {} ({})", g.name, lbl, if n_clusters > 1 { format!("Cluster {cl_idx}") } else { unit_label.into() }, g.arch.as_deref().unwrap_or(&g.vendor)));
                        }
                    }
                    ay += gpu_rows as f32 * g_cell_h + gpu_rows.saturating_sub(1) as f32 * g_gap;
                }

                if gpu_rows > 0 && acc_rows > 0 {
                    ay += 9.0;
                    ui.canvas.fill_rect(Rect::new(ap.x, ay, ap.w, 1.0), t.border.with_alpha(0.65));
                    ay += 9.0;
                }

                // --- Sub-block B: Neural Engine / NPU / TPU Core Array Grid ---
                if let Some(acc) = primary_accel {
                    let (acol, aicon, prefix, badge_txt) = match acc.kind {
                        sys::AcceleratorKind::Tpu => (pal.amber, HwIcon::Tpu, "TPU", "MXU"),
                        sys::AcceleratorKind::NeuralEngine => (pal.violet, HwIcon::Neural, "ANE", "NE"),
                        sys::AcceleratorKind::Npu => (pal.cyan, HwIcon::Neural, "NPU", "AI"),
                    };
                    let a_ic = ui.at(ap, 0.0, 26.0, ay + 1.0, 26.0);
                    draw_hw_icon_tile(ui.canvas, a_ic, aicon, acol, t.dark);
                    let a_pill = acc.arch.clone().unwrap_or_else(|| acc.backend.clone());
                    let apw = ui.text_width(&a_pill, 10.5, Font::Mono) + 16.0;
                    draw_pill(ui, ui.at(ap, ap.w - apw, apw, ay + 4.0, 20.0), &a_pill, acol, acol.with_alpha(if t.dark { 0.16 } else { 0.09 }), Some(acol.with_alpha(0.30)), 10.5, Font::Mono);
                    let a_title = format!("{} Cores", acc.name);
                    let a_tw = (ui.text_width(&a_title, 13.5, Font::Bold) + 8.0).min((ap.w - apw - 42.0).max(60.0));
                    ui.label(ui.at(ap, 34.0, a_tw, ay + 5.0, 18.0), &a_title, 13.5, Font::Bold, t.ink);
                    let a_sub = match (acc.cores, acc.peak_tops) {
                        (Some(c), Some(tp)) => format!("{c} {} · {tp:.0} {}", acc.core_unit, acc.tops_unit),
                        (Some(c), None) => format!("{c} {}", acc.core_unit),
                        _ => acc.precision.clone(),
                    };
                    let sw = ui.text_width(&a_sub, 11.0, Font::Regular) + 8.0;
                    if 34.0 + a_tw + 8.0 + sw <= ap.w - apw - 8.0 {
                        ui.label(ui.at(ap, 34.0 + a_tw + 6.0, sw, ay + 6.0, 16.0), &a_sub, 11.0, Font::Regular, t.muted);
                    }
                    ay += 34.0;

                    // Single-line accelerator legend chips (`hstrip`).
                    let mut a_chips: Vec<(String, Color, bool)> = Vec::new();
                    if let Some(c) = acc.cores {
                        a_chips.push((format!("{c} {}", acc.core_unit), acol, true));
                    }
                    if let Some(tp) = acc.peak_tops {
                        a_chips.push((format!("{tp:.0} {}", acc.tops_unit), pal.amber, true));
                    }
                    if !acc.precision.is_empty() {
                        a_chips.push((acc.precision.clone(), pal.emerald, false));
                    }
                    if let Some(mem) = acc.memory_bytes {
                        a_chips.push((format!("{} HBM", util::mem_bytes(mem as f64)), pal.blue, false));
                    }
                    a_chips.push((acc.backend.clone(), pal.slate, false));
                    let a_ws: Vec<f32> = a_chips.iter().map(|(s, _, d)| ui.text_width(s, 11.0, Font::Medium) + if *d { 24.0 } else { 16.0 }).collect();
                    let a_tot: f32 = a_ws.iter().sum::<f32>() + (a_ws.len().saturating_sub(1)) as f32 * 6.0;
                    crate::components::hstrip(ui, id("hw-accel-core-chips"), Rect::new(ap.x, ay, ap.w, 24.0), a_tot, t.surface, |ui, vr, off| {
                        let mut cx = -off;
                        for ((txt, col, dot), cw) in a_chips.iter().zip(a_ws.iter()) {
                            let cr = ui.at(vr, cx, *cw, vr.y + 1.0, 22.0);
                            ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                            ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                            if *dot {
                                ui.canvas.fill_round_rect(ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0), 3.0, *col);
                                ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                            } else {
                                ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                            }
                            cx += *cw + 6.0;
                        }
                    });
                    ay += 32.0;

                    let cw = ((ap.w - g_gap * (acc_cols.saturating_sub(1)) as f32) / acc_cols as f32).max(64.0);
                    for ti in 0..acc_tiles {
                        let ri = ti / acc_cols;
                        let ci = ti % acc_cols;
                        let cell = ui.at(ap, ci as f32 * (cw + g_gap), cw, ay + ri as f32 * (g_cell_h + g_gap), g_cell_h);
                        let hov = ui.hover(cell);
                        ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                        ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { acol.with_alpha(0.80) } else { acol.with_alpha(if t.dark { 0.28 } else { 0.22 }) });
                        ui.canvas.fill_round_rect(ui.at(cell, 0.0, 3.0, cell.y + 5.0, cell.h - 10.0), 1.5, acol.with_alpha(0.85));

                        let pc = cell.pad(8.0, 5.0, 7.0, 5.0);
                        let lbl = format!("{prefix} {ti}");
                        let bw = (ui.text_width(badge_txt, 9.5, Font::Bold) + 8.0).max(22.0);
                        draw_pill(ui, ui.at(pc, pc.w - bw, bw, pc.y, 15.0), badge_txt, acol, acol.with_alpha(if t.dark { 0.20 } else { 0.12 }), None, 9.5, Font::Bold);
                        ui.label(ui.at(pc, 0.0, (pc.w - bw - 3.0).max(24.0), pc.y, 15.0), &lbl, 11.0, Font::Bold, t.ink);
                        let per_tops = acc.peak_tops.map(|tp| format!("{:.1} {}", tp / acc_tiles.max(1) as f32, if acc.tops_unit.contains("TFLOPS") { "TF" } else { "T" })).unwrap_or_else(|| tr("Ready"));
                        ui.label(ui.at(pc, 0.0, pc.w, pc.y + 16.0, 13.0), &per_tops, 9.5, Font::Mono, t.muted);
                        let bar = Rect::new(pc.x, pc.bottom() - 5.0, pc.w, 5.0);
                        draw_meter(ui, bar, if acc.ready { 0.22 } else { 0.0 }, acol, t.track);

                        if hov {
                            ui.tooltip(cell, format!("{} · {lbl} · {} · {}", acc.name, acc.precision, acc.backend));
                        }
                    }
                }

                y = acc_panel.bottom() + 10.0;
            }

            // =========================================================================
            // 2. LIVE TELEMETRY SPARKLINE CARDS (2 or 3 framed cards)
            // =========================================================================
            let has_gpu = self.gpu.as_ref().is_some_and(|g| g.vram_total > 0);
            let n_charts = if has_gpu { 3 } else { 2 };
            let chart_h = 124.0;
            let chart_rects = if r.w >= 640.0 {
                Rect::new(r.x, y, r.w, chart_h).columns(n_charts, 9.0)
            } else {
                (0..n_charts).map(|i| Rect::new(r.x, y + i as f32 * (chart_h + 9.0), r.w, chart_h)).collect()
            };
            let compact_charts = chart_rects[0].w < 260.0;
            let ram_top = (self.machine.memory as f32 / (1u64 << 30) as f32).max(1.0);
            let vram_top = self.gpu.as_ref().map(|g| (g.vram_total as f32 / (1u64 << 30) as f32).max(1.0)).unwrap_or(1.0);
            let mem_peak = self.memory.iter().copied().fold(0.0f32, f32::max);
            let cpu_peak = self.cpu.iter().copied().fold(0.0f32, f32::max);
            let vram_peak = self.vram.iter().copied().fold(0.0f32, f32::max);
            let live_cpu = self.cpu.last().copied().unwrap_or(0.0);
            let live_vram_bytes = self.gpu.as_ref().and_then(|g| g.vram_used).unwrap_or(0);

            let mem_peak_str = if mem_peak < 0.1 && used > 0 {
                format_live_mem(used.max((mem_peak * (1u64 << 30) as f32) as u64))
            } else {
                format!("{mem_peak:.2} GB")
            };
            let cpu_peak_str = format!("{cpu_peak:.1}");
            let mem_title = if compact_charts { tr("App memory") } else { tr("ModelDive memory") };
            let cpu_title = if compact_charts { tr("App CPU") } else { tr("ModelDive CPU") };
            let cpu_foot = if compact_charts {
                format!("{}c · {} s", self.machine.cores, HISTORY / 2)
            } else {
                trf("{} cores · {} s", &[&self.machine.cores, &(HISTORY / 2)])
            };

            draw_telemetry_card(
                ui,
                chart_rects[0],
                HwIcon::Memory,
                pal.blue,
                &mem_title,
                &format_live_mem(used),
                &self.memory,
                ram_top,
                &format!("{ram_top:.0} GB"),
                &trf("Peak {}", &[&mem_peak_str]),
                &trf("last {} s", &[&(HISTORY / 2)]),
            );
            draw_telemetry_card(
                ui,
                chart_rects[1],
                HwIcon::Activity,
                pal.cyan,
                &cpu_title,
                &format!("{live_cpu:.1} %"),
                &self.cpu,
                100.0,
                "100%",
                &trf("Peak {}%", &[&cpu_peak_str]),
                &cpu_foot,
            );
            if has_gpu {
                let vram_title = if compact_charts { tr("GPU VRAM") } else { tr("GPU / VRAM active") };
                let vram_cap_lbl = format!("Cap {}", util::mem_bytes(self.gpu.as_ref().map(|g| g.vram_total).unwrap_or(0) as f64));
                let vram_peak_lbl = if vram_peak < 0.05 && live_vram_bytes > 0 {
                    trf("Peak {}", &[&format_live_mem(live_vram_bytes)])
                } else {
                    trf("Peak {} GB", &[&format!("{vram_peak:.2}")])
                };
                draw_telemetry_card(
                    ui,
                    chart_rects[2],
                    HwIcon::Gpu,
                    pal.violet,
                    &vram_title,
                    &format_live_mem(live_vram_bytes),
                    &self.vram,
                    vram_top,
                    &format!("{vram_top:.0} GB"),
                    &vram_peak_lbl,
                    &vram_cap_lbl,
                );
            }
            let charts_total_h = if r.w >= 640.0 { chart_h } else { n_charts as f32 * (chart_h + 9.0) - 9.0 };
            y += charts_total_h + 10.0;

            // =========================================================================
            // 4A. NO MODEL OPEN → LOCAL AI MODEL CAPACITY & SYSTEM READINESS DASHBOARD
            // =========================================================================
            let Some(m) = ctx.model.as_mut() else {
                const GIB: f64 = (1u64 << 30) as f64;
                let total_ram_gb = (self.machine.memory as f64 / GIB).max(1.0);
                let usable_gb = effective_usable_gb(&self.machine, self.gpu.as_ref(), &self.accelerators, cuda_active);
                let stacked = r.w < 780.0;
                let cap_h = 340.0;
                let ready_h = 340.0;
                let (left_r, right_r) = if stacked {
                    (Rect::new(r.x, y, r.w, cap_h), Rect::new(r.x, y + cap_h + 10.0, r.w, ready_h))
                } else {
                    let lw = (r.w * 0.58 - 5.0).max(340.0);
                    let rw = (r.w - lw - 10.0).max(260.0);
                    (ui.at(r, 0.0, lw, y, cap_h), ui.at(r, lw + 10.0, rw, y, ready_h))
                };

                // --- Left Card: Local AI Model Capacity Matrix ---
                ui.canvas.fill_round_rect(left_r, 10.0, t.surface);
                ui.canvas.stroke_round_rect(left_r, 10.0, 1.0, t.border);
                let lp = left_r.pad(14.0, 14.0, 14.0, 14.0);
                let l_ic = ui.at(lp, 0.0, 26.0, lp.y, 26.0);
                draw_hw_icon_tile(ui.canvas, l_ic, HwIcon::Layers, pal.violet, t.dark);
                let budget_pill = trf("{} GB usable", &[&format!("{usable_gb:.1}")]);
                let bpw = ui.text_width(&budget_pill, 10.5, Font::Mono) + 14.0;
                let bpr = ui.at(lp, lp.w - bpw, bpw, lp.y + 3.0, 20.0);
                draw_pill(ui, bpr, &budget_pill, pal.violet, pal.violet.with_alpha(if t.dark { 0.17 } else { 0.10 }), Some(pal.violet.with_alpha(0.28)), 10.5, Font::Mono);
                ui.label(ui.at(lp, 34.0, (lp.w - 38.0 - bpw).max(60.0), lp.y + 4.0, 18.0), &tr("Local AI Model Capacity"), 13.5, Font::Bold, t.ink);
                ui.label(ui.at(lp, 0.0, lp.w, lp.y + 31.0, 16.0), &tr("Estimated 4-bit (Q4_K_M) fit & generation speed at 4K context on this machine."), 11.5, Font::Regular, t.muted);

                let mut ty = lp.y + 54.0;
                let row_h = 44.0;
                for (i, tier) in MODEL_TIERS.iter().enumerate() {
                    let row = Rect::new(lp.x, ty, lp.w, row_h);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 7.0, t.wash.with_alpha(0.65));
                    }
                    let (fit, tok_s) = evaluate_tier(tier, usable_gb, total_ram_gb, bw_display);
                    let (fit_lbl, fit_col) = match fit {
                        TierFit::Instant => (tr("Fast"), pal.emerald),
                        TierFit::Smooth => (tr("Smooth"), pal.emerald),
                        TierFit::Tight => (tr("Tight"), pal.amber),
                        TierFit::Exceeds => (tr("Exceeds"), pal.rose),
                    };

                    // Tier badge on leading edge.
                    let tb = ui.at(row, 4.0, 68.0, row.y + 6.0, 20.0);
                    draw_pill(ui, tb, tier.label, t.ink, t.chrome, Some(t.border), 11.0, Font::Bold);

                    // Verdict pill on trailing edge.
                    let vw = 68.0;
                    let vr = ui.at(row, row.w - vw - 4.0, vw, row.y + 6.0, 20.0);
                    draw_pill(
                        ui,
                        vr,
                        &fit_lbl,
                        fit_col,
                        fit_col.with_alpha(if t.dark { 0.18 } else { 0.11 }),
                        Some(fit_col.with_alpha(0.30)),
                        10.5,
                        Font::Medium,
                    );

                    // Speed readout next to verdict pill.
                    let spd_s = tok_s.map(|v| format!("~{v:.0} tok/s")).unwrap_or_else(|| "—".into());
                    let sw = 76.0;
                    ui.label_right(ui.at(row, row.w - vw - sw - 10.0, sw, row.y + 7.0, 18.0), &spd_s, 11.5, Font::Mono, if fit == TierFit::Exceeds { t.muted } else { t.ink });

                    // Center: model size + examples + proportional footprint bar.
                    let mid_x = 80.0;
                    let mid_w = (row.w - mid_x - vw - sw - 18.0).max(60.0);
                    let info = format!("~{:.1} GB · {}", tier.total_gb, tier.examples);
                    ui.label(ui.at(row, mid_x, mid_w, row.y + 5.0, 16.0), &info, 11.5, Font::Regular, t.ink2);
                    let bar_frac = (tier.total_gb / usable_gb.max(1.0)).clamp(0.03, 1.0) as f32;
                    let bar = ui.at(row, mid_x, mid_w, row.y + 26.0, 6.0);
                    draw_meter(ui, bar, bar_frac, fit_col, t.track);

                    if hov {
                        let tip = match tok_s {
                            Some(v) => format!("{} ({}) · ~{:.1} GB total · ~{:.0} tok/s ({})", tier.label, tier.examples, tier.total_gb, v, fit_lbl),
                            None => format!("{} ({}) · ~{:.1} GB total ({})", tier.label, tier.examples, tier.total_gb, fit_lbl),
                        };
                        ui.tooltip(row, tip);
                    }
                    if i + 1 < MODEL_TIERS.len() {
                        ui.canvas.line(lp.x + 4.0, row.bottom() + 1.0, lp.right() - 4.0, row.bottom() + 1.0, 1.0, t.grid.with_alpha(0.7));
                    }
                    ty += row_h + 2.0;
                }

                ui.label(
                    ui.at(lp, 0.0, lp.w, left_r.bottom() - 26.0, 15.0),
                    &tr("Weights stream from disk via mmap, so even oversized models can open slowly."),
                    10.5,
                    Font::Regular,
                    t.muted,
                );

                // --- Right Card: System Readiness & Quick Start ---
                ui.canvas.fill_round_rect(right_r, 10.0, t.surface);
                ui.canvas.stroke_round_rect(right_r, 10.0, 1.0, t.border);
                let rp = right_r.pad(14.0, 14.0, 14.0, 14.0);
                let r_ic = ui.at(rp, 0.0, 26.0, rp.y, 26.0);
                draw_hw_icon_tile(ui.canvas, r_ic, HwIcon::Rocket, pal.emerald, t.dark);
                ui.label(ui.at(rp, 34.0, (rp.w - 36.0).max(60.0), rp.y + 4.0, 18.0), &tr("System Readiness"), 13.5, Font::Bold, t.ink);

                // Live System RAM Allocation Bar.
                let mut ry = rp.y + 36.0;
                ui.label(ui.at(rp, 0.0, rp.w * 0.65, ry, 16.0), &tr("Live RAM breakdown"), 11.5, Font::Medium, t.ink2);
                ui.label_right(ui.at(rp, rp.w * 0.65, rp.w * 0.35, ry, 16.0), &util::mem_bytes(self.machine.memory as f64), 11.0, Font::Mono, t.muted);
                ry += 20.0;

                let rbar = Rect::new(rp.x, ry, rp.w, 12.0);
                ui.canvas.fill_round_rect(rbar, 6.0, t.track);
                let mem_f = self.machine.memory.max(1) as f32;
                let others_b = self.machine.memory.saturating_sub(avail).saturating_sub(used);
                let seg_other_w = (others_b as f32 / mem_f * rbar.w).clamp(0.0, rbar.w);
                let seg_app_w = (used as f32 / mem_f * rbar.w).clamp(0.0, rbar.w - seg_other_w);
                let seg_free_w = (rbar.w - seg_other_w - seg_app_w).max(0.0);
                if seg_other_w >= 1.5 {
                    let s = ui.at(rbar, 0.0, seg_other_w, rbar.y, rbar.h);
                    ui.canvas.fill_round_rect(s, 6.0f32.min(s.w * 0.5), pal.slate.with_alpha(0.55));
                    ui.tooltip(s, format!("{}: {}", tr("Other apps & OS"), util::mem_bytes(others_b as f64)));
                }
                if seg_app_w >= 1.5 {
                    let s = ui.at(rbar, seg_other_w, seg_app_w, rbar.y, rbar.h);
                    ui.canvas.fill_rect(s, pal.blue);
                    ui.tooltip(s, format!("{}: {}", tr("ModelDive"), util::mem_bytes(used as f64)));
                }
                if seg_free_w >= 1.5 {
                    let s = ui.at(rbar, seg_other_w + seg_app_w, seg_free_w, rbar.y, rbar.h);
                    ui.canvas.fill_round_rect(s, 6.0f32.min(s.w * 0.5), pal.emerald.with_alpha(0.35));
                    ui.tooltip(s, format!("{}: {}", tr("Free now"), util::mem_bytes(avail as f64)));
                }
                ry += 18.0;

                // Compact 3-item RAM legend.
                for (col, lbl, bytes_v) in [
                    (pal.slate.with_alpha(0.75), tr("Other apps & OS"), others_b),
                    (pal.blue, tr("ModelDive now"), used),
                    (pal.emerald, tr("Available now"), avail),
                ] {
                    ui.canvas.fill_round_rect(ui.at(rp, 0.0, 8.0, ry + 4.0, 8.0), 2.5, col);
                    ui.label(ui.at(rp, 14.0, rp.w * 0.58, ry, 16.0), &lbl, 11.5, Font::Regular, t.ink2);
                    ui.label_right(ui.at(rp, rp.w * 0.58 + 14.0, (rp.w * 0.42 - 14.0).max(40.0), ry, 16.0), &util::mem_bytes(bytes_v as f64), 11.5, Font::Mono, t.ink);
                    ry += 18.0;
                }
                ry += 6.0;

                // Hardware Sweet-Spot Callouts.
                let (rec_llm, rec_lora) = recommended_local_tiers(usable_gb);
                for (lbl, val, col) in [(tr("Sweet-spot LLM"), tr(rec_llm), pal.blue), (tr("Local fine-tuning"), tr(rec_lora), pal.violet)] {
                    let row = Rect::new(rp.x, ry, rp.w, 26.0);
                    ui.canvas.fill_round_rect(row, 6.0, t.chrome);
                    let lw = (rp.w * 0.42).min(130.0);
                    ui.label(ui.at(row, 10.0, lw, row.y + 5.0, 16.0), &lbl, 11.0, Font::Medium, t.muted);
                    ui.label_right(ui.at(row, lw + 12.0, (row.w - lw - 22.0).max(50.0), row.y + 5.0, 16.0), &val, 11.0, Font::Bold, col);
                    ry += 30.0;
                }
                ry += 6.0;

                // Live Model Profiler CTA Well.
                let cta_h = (rp.bottom() - ry).max(106.0);
                let cta = Rect::new(rp.x, ry, rp.w, cta_h);
                ui.canvas.fill_round_rect(cta, 8.0, pal.blue.with_alpha(if t.dark { 0.12 } else { 0.06 }));
                ui.canvas.stroke_round_rect(cta, 8.0, 1.0, pal.blue.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                let cp = cta.pad(11.0, 9.0, 11.0, 9.0);
                ui.label(ui.at(cp, 0.0, cp.w, cp.y, 18.0), &tr("Profile a real model on this hardware"), 12.5, Font::Bold, t.ink);
                let msg_h = ui.paragraph(
                    ui.at(cp, 0.0, cp.w, cp.y + 20.0, 34.0),
                    &tr("See exact KV cache, disk-mapped weights, and live context scaling."),
                    11.0,
                    Font::Regular,
                    t.ink2,
                );
                let by = (cp.y + 24.0 + msg_h).min(cp.bottom() - 30.0);
                let demo_l = crate::lang::tr_s("Try Demo Model (Instant)");
                let open_l = tr("Open…");
                let zoo_l = tr("Model Zoo");
                let dw = (ui.button_width(demo_l) + 4.0).min(cp.w);
                let ow = ui.button_width(&open_l);
                let zw = ui.button_width(&zoo_l);
                if dw + ow + zw + 12.0 <= cp.w {
                    if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                        do_demo = true;
                    }
                    if ui.button(ui.at(cp, dw + 6.0, ow, by, 28.0), &open_l, ButtonKind::Normal) {
                        do_open = true;
                    }
                    if ui.button(ui.at(cp, dw + ow + 12.0, zw, by, 28.0), &zoo_l, ButtonKind::Normal) {
                        do_zoo = true;
                    }
                } else if dw + ow + 6.0 <= cp.w {
                    if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                        do_demo = true;
                    }
                    if ui.button(ui.at(cp, dw + 6.0, ow, by, 28.0), &open_l, ButtonKind::Normal) {
                        do_open = true;
                    }
                } else if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                    do_demo = true;
                }

                return left_r.bottom().max(right_r.bottom()) - r.y + 18.0;
            };

            // =========================================================================
            // 4B. MODEL OPEN → FRAMED PRO MODEL FOOTPRINT & ALLOCATION STUDIO
            // =========================================================================
            let engine = m.engine.as_mut().and_then(|j| j.ok().cloned());
            let mut n = needs(&m.summary, engine.as_ref());
            if m.kind == ModelKind::Translation {
                if let Some(s) = seq2seq_needs(&m.source.config(), n.weights_disk) {
                    n = s;
                }
            }
            // Vision-language models: a picture becomes image tokens in the context.
            let image = if m.vlm_model {
                let cfg = m.source.config();
                if n.kv_per_token == 0 {
                    n.kv_per_token = text_kv_per_token(&cfg);
                }
                let exact = m.vlm.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|v| v.image_tokens(1024, 768));
                exact.or_else(|| image_tokens_from_config(&cfg)).map(|k| (k, exact.is_some()))
            } else {
                None
            };
            let kind = m.kind;
            if kind == ModelKind::ImageGeneration && m.kind_description.starts_with("Rectified-flow") {
                let parts = modeldive_engine::sd_flowpipe::components(m.source.as_ref());
                let name = m.name();
                let fh = flow_fit(ui, Rect::new(r.x, y, r.w, 540.0), &name, &parts, self.machine.memory, avail);
                return (y + fh) - r.y + 16.0;
            }

            let ctx_len = self.context as u64;
            let kv = n.kv_per_token * ctx_len;
            let image_kv = image.map_or(0, |(k, _)| k as u64 * n.kv_per_token);
            let model_need = n.resident + kv + image_kv + n.step + n.state;
            let total = model_need + used;
            let (fit_msg, fit_short, fit_col) = if n.weights_disk as f64 > self.machine.memory as f64 * 0.95 {
                (
                    mark("Larger than this computer's memory: it will run from disk, slowly, and may stall the system."),
                    mark("Exceeds RAM"),
                    pal.rose,
                )
            } else if n.weights_disk + kv + image_kv > avail {
                (
                    mark("Does not fit in the memory free right now: parts will be read from disk as they are needed, so expect it to be slower."),
                    mark("Disk-assisted"),
                    pal.amber,
                )
            } else {
                (mark("Fits in memory with room to spare."), mark("Fits comfortably"), pal.emerald)
            };

            // Framed Model Verdict Banner.
            let banner = Rect::new(r.x, y, r.w, 62.0);
            ui.canvas.fill_round_rect(banner, 10.0, t.surface);
            ui.canvas.stroke_round_rect(banner, 10.0, 1.0, fit_col.with_alpha(if t.dark { 0.45 } else { 0.35 }));
            let b_ic = ui.at(banner, 14.0, 34.0, banner.y + 14.0, 34.0);
            draw_hw_icon_tile(ui.canvas, b_ic, HwIcon::Layers, fit_col, t.dark);
            let badge_s = tr(fit_short);
            let bw_p = ui.text_width(&badge_s, 11.0, Font::Bold) + 18.0;
            let bp_r = ui.at(banner, banner.w - bw_p - 14.0, bw_p, banner.y + 18.0, 24.0);
            draw_pill(ui, bp_r, &badge_s, fit_col, fit_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(fit_col.with_alpha(0.32)), 11.0, Font::Bold);
            let b_txt_w = (banner.w - 58.0 - bw_p - 24.0).max(80.0);
            ui.label(ui.at(banner, 58.0, b_txt_w, banner.y + 11.0, 20.0), &format!("{} · {}", m.name(), crate::lang::tr_dyn(kind.title())), 14.5, Font::Bold, t.ink);
            ui.label(ui.at(banner, 58.0, b_txt_w, banner.y + 34.0, 18.0), &n.note, 11.5, Font::Regular, t.ink2);
            y += 74.0;

            let memory_row = if n.state > 0 && n.kv_per_token == 0 {
                (trf("Recurrent state at {} tokens of context", &[&ctx_len]), trf("{} (the same at any length)", &[&util::bytes(n.state as f64)]))
            } else {
                (
                    trf("KV cache at {} tokens of context", &[&ctx_len]),
                    if n.kv_per_token > 0 {
                        trf("{} ({} per token)", &[&util::bytes(kv as f64), &util::bytes(n.kv_per_token as f64)])
                    } else {
                        "—".into()
                    },
                )
            };
            let mut rows: Vec<(String, String)> = vec![
                (tr("Weights on disk"), util::bytes(n.weights_disk as f64)),
                (tr("Held in memory when loaded"), util::bytes(n.resident as f64)),
                memory_row,
                (tr("Working memory per step"), if n.step > 0 { util::bytes(n.step as f64) } else { "—".into() }),
                (tr("Peak while running (estimate)"), util::bytes(total as f64)),
                (tr("Bytes read per generated token"), util::bytes(n.bytes_per_token as f64)),
                (
                    tr("Generation speed limit from bandwidth"),
                    self.effective_bandwidth().map(|b| format!("~{:.0} tok/s", b * 1e9 / n.bytes_per_token.max(1) as f64)).unwrap_or("—".into()),
                ),
            ];
            if let Some((k, exact)) = image {
                let label = if exact { tr("Image tokens for a 1024 × 768 picture") } else { tr("Image tokens per picture (from the config, at least)") };
                rows.insert(3, (label, trf("{} tokens · {} of KV cache, on top of the context", &[&util::count(k as f64), &util::bytes(image_kv as f64)])));
            }
            let model_name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let stacked = r.w < 720.0;
            let left_h = rows.len() as f32 * 28.0 + 160.0;
            let right_h = left_h.max(250.0);
            let (table_card, side_card) = if stacked {
                (Rect::new(r.x, y, r.w, left_h), Rect::new(r.x, y + left_h + 12.0, r.w, 240.0))
            } else {
                let lw = (r.w * 0.58 - 6.0).max(340.0).min(r.w - 250.0);
                let rw = (r.w - lw - 12.0).max(240.0);
                (ui.at(r, 0.0, lw, y, left_h), ui.at(r, lw + 12.0, rw, y, right_h))
            };

            // Left Card: Memory & Speed Breakdown + Context Slider.
            ui.canvas.fill_round_rect(table_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(table_card, 10.0, 1.0, t.border);
            let tp = table_card.pad(14.0, 14.0, 14.0, 14.0);
            ui.label(ui.at(tp, 0.0, tp.w, tp.y, 18.0), &tr("Memory & Speed Breakdown"), 13.0, Font::Bold, t.ink);
            let pairs_r = Rect::new(tp.x, tp.y + 26.0, tp.w, tp.h - 26.0);
            let h = crate::components::pairs_ask(
                ui,
                pairs_r,
                &rows,
                &format!("Hardware view: memory and speed estimate for running {model_name} on this computer ({}, {} cores, {} memory)", self.machine.chip, self.machine.cores, util::bytes(self.machine.memory as f64)),
            );
            let sy = pairs_r.y + h + 12.0;
            ui.canvas.line(tp.x, sy - 6.0, tp.right(), sy - 6.0, 1.0, t.grid);
            let context = tr("Context");
            let cw = ui.text_width(&context, 12.0, Font::Medium) + 10.0;
            let val_s = trf("{} tokens", &[&(self.context as u64)]);
            let val_w = (ui.text_width(&val_s, 11.5, Font::Mono) + 14.0).max(86.0);
            let sl_w = (tp.w - cw - val_w - 14.0).clamp(80.0, 260.0);
            ui.label(ui.at(tp, 0.0, cw, sy + 2.0, 22.0), &context, 12.0, Font::Medium, t.ink2);
            crate::components::act::slider(ui, "context", id("hw-ctx"), ui.at(tp, cw, sl_w, sy + 1.0, 24.0), &mut self.context, 512.0, 131072.0);
            self.context = (self.context / 512.0).round() * 512.0;
            let vr = ui.at(tp, cw + sl_w + 8.0, val_w, sy + 2.0, 22.0);
            draw_pill(ui, vr, &val_s, pal.blue, pal.blue.with_alpha(if t.dark { 0.16 } else { 0.10 }), Some(pal.blue.with_alpha(0.28)), 11.0, Font::Mono);

            // Quick context preset chips (2K / 4K / 8K / 32K) on one clean line.
            let py = sy + 30.0;
            let mut px = 0.0f32;
            for (lbl, tok) in [("2K", 2048.0f32), ("4K", 4096.0), ("8K", 8192.0), ("32K", 32768.0)] {
                let active_p = (self.context - tok).abs() < 256.0;
                let pw = 38.0;
                if px + pw <= tp.w {
                    let pr = ui.at(tp, px, pw, py, 20.0);
                    let hov = ui.hover(pr);
                    let bg = if active_p {
                        pal.blue.with_alpha(if t.dark { 0.24 } else { 0.14 })
                    } else if hov {
                        t.wash
                    } else {
                        t.chrome
                    };
                    draw_pill(ui, pr, lbl, if active_p { pal.blue } else { t.ink2 }, bg, Some(if active_p { pal.blue.with_alpha(0.45) } else { t.border }), 10.5, Font::Mono);
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(pr) {
                        self.context = tok;
                    }
                    px += pw + 6.0;
                }
            }
            let fit_h = ui.paragraph(ui.at(tp, 0.0, (tp.w - 4.0).max(120.0), py + 28.0, 56.0), &tr(fit_msg), 12.0, Font::Medium, fit_col);
            let table_end = (py + 28.0 + fit_h + 14.0).max(table_card.bottom());

            // Right Card: Live Memory Allocation Breakdown.
            ui.canvas.fill_round_rect(side_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(side_card, 10.0, 1.0, t.border);
            let sp = side_card.pad(14.0, 14.0, 14.0, 14.0);
            ui.label(ui.at(sp, 0.0, sp.w, sp.y, 20.0), &tr("Memory, if the model runs now"), 13.0, Font::Bold, t.ink);
            let bar = ui.at(sp, 0.0, sp.w, sp.y + 30.0, 20.0);
            ui.canvas.fill_round_rect(bar, 6.0, t.track);
            let total_mem = self.machine.memory.max(1) as f32;
            let others = self.machine.memory.saturating_sub(avail).saturating_sub(used) as f32;
            let model_f = model_need as f32;
            let mut off_x = 0.0f32;
            ui.canvas.push_clip(bar);
            for (bytes, col, label) in [
                (others, pal.slate.with_alpha(0.60), mark("other apps and system")),
                (used as f32, pal.blue, mark("ModelDive now")),
                (model_f, pal.violet, mark("the model's needs")),
            ] {
                let w = (bytes / total_mem * bar.w).min(bar.w - off_x).max(0.0);
                let seg = ui.at(bar, off_x, w, bar.y, bar.h);
                if w >= 0.5 {
                    ui.canvas.fill_rect(seg, col);
                    ui.tooltip(seg, format!("{}: {}", tr(label), util::bytes(bytes as f64)));
                }
                off_x += w;
            }
            ui.canvas.pop_clip();
            ui.canvas.stroke_round_rect(bar, 6.0, 1.0, t.border.with_alpha(0.65));

            let mut ly = bar.bottom() + 14.0;
            for (col, label, bytes) in [
                (pal.slate.with_alpha(0.75), mark("other apps and system"), others),
                (pal.blue, mark("ModelDive now"), used as f32),
                (pal.violet, mark("the model's needs"), model_f),
                (pal.emerald.with_alpha(0.55), mark("free"), (total_mem - others - used as f32 - model_f).max(0.0)),
            ] {
                ui.canvas.fill_round_rect(ui.at(sp, 0.0, 10.0, ly + 4.0, 10.0), 3.0, col);
                ui.label(ui.at(sp, 16.0, (sp.w * 0.62 - 16.0).max(50.0), ly, 18.0), &tr(label), 12.0, Font::Regular, t.ink2);
                ui.label_right(ui.at(sp, sp.w * 0.62, sp.w * 0.38, ly, 18.0), &util::bytes(bytes as f64), 12.0, Font::Mono, t.ink);
                ly += 22.0;
            }
            if n.layers > 0 {
                let lbox = Rect::new(sp.x, ly + 8.0, sp.w, 30.0);
                ui.canvas.fill_round_rect(lbox, 7.0, t.chrome);
                ui.label(ui.at(lbox, 10.0, (lbox.w - 20.0).max(60.0), lbox.y + 7.0, 16.0), &trf("{} layers · each step touches every one", &[&n.layers]), 11.5, Font::Regular, t.ink2);
                ly = lbox.bottom() + 12.0;
            }
            table_end.max(ly).max(side_card.bottom()) - r.y + 18.0
        });
        if do_refresh {
            self.refresh_devices();
        }
        if do_demo {
            match crate::demo_model::ensure() {
                Ok(dir) => ctx.opening = Some(crate::open(dir)),
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
            }
        }
        if do_open {
            modeldive_ui::request_open(true);
        }
        if do_zoo {
            ctx.open_in("Model zoo", crate::workspace::Target::new());
        }
    }
}

/// SD3 / Flux: what each part needs and, when the pipeline does not fit, which precision of the
/// transformer would (bf16 → GGUF Q8_0 … Q4_K), with the T5 encoder's share shown apart.
pub(super) fn flow_fit(ui: &mut Ui, r: Rect, name: &str, parts: &[modeldive_engine::sd_flowpipe::Component], memory: u64, avail: u64) -> f32 {
    let t = ui.theme.clone();
    let pal = hw_palette(t.dark);
    let card = Rect::new(r.x, r.y, r.w, r.h);
    ui.canvas.fill_round_rect(card, 10.0, t.surface);
    ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
    let p = card.pad(14.0, 14.0, 14.0, 14.0);
    let ic = ui.at(p, 0.0, 26.0, p.y, 26.0);
    draw_hw_icon_tile(ui.canvas, ic, HwIcon::Layers, pal.violet, t.dark);
    ui.label(ui.at(p, 34.0, (p.w - 36.0).max(80.0), p.y + 3.0, 22.0), &trf("{} · diffusion transformer", &[&name]), 14.5, Font::Bold, t.ink);
    let mut y = p.y + 34.0;
    let transformer = parts.iter().find(|c| c.name.starts_with("transformer"));
    let t5 = parts.iter().find(|c| c.name.starts_with("text_encoder") && c.params > 1_000_000_000);
    let others: u64 = parts.iter().filter(|c| !c.name.starts_with("transformer")).map(|c| c.bytes).sum();
    // Working memory at 1024 px: a few copies of the 4,096-token joint sequence and the VAE decode.
    let work: u64 = 3 << 30;
    let mut rows: Vec<(String, String)> = parts.iter().map(|c| (c.name.clone(), trf("{} parameters · {}", &[&util::count(c.params as f64), &util::bytes(c.bytes as f64)]))).collect();
    if transformer.is_none() {
        rows.push((tr("text encoders and VAE"), tr("from the diffusers folder beside the file")));
    }
    rows.push((tr("Working memory at 1024 px (estimate)"), util::bytes(work as f64)));
    let total = parts.iter().map(|c| c.bytes).sum::<u64>() + work;
    rows.push((tr("Peak while running (estimate)"), util::bytes(total as f64)));
    let h = crate::components::pairs_ask(ui, Rect::new(p.x, y, (p.w * 0.62).min(p.w).max(320.0), p.h), &rows, &format!("Hardware view: memory needs of the diffusion transformer {name}"));
    y += h + 14.0;
    let (verdict, col) = if total <= avail {
        (tr("Fits in the memory free right now."), pal.emerald)
    } else if total as f64 <= memory as f64 * 0.9 {
        (tr("Fits in this computer's memory, but not in what is free now (slow until other apps close)."), pal.amber)
    } else {
        (tr("Won't fit in this computer's memory at this precision."), pal.rose)
    };
    ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 40.0), &verdict, 12.5, Font::Medium, col);
    y += 38.0;
    let Some(tr_) = transformer else { return (y - r.y) + 16.0 };
    // The transformer at each precision, with everything else as stored.
    ui.label(ui.at(p, 0.0, p.w, y, 18.0), &tr("The transformer at other precisions"), 12.5, Font::Bold, t.ink);
    y += 24.0;
    let rest = others + work;
    let budget = (memory as f64 * 0.9) as u64;
    for (prec, b) in modeldive_engine::sd_flowpipe::PRECISIONS {
        let size = (tr_.params as f64 * b) as u64;
        let need = size + rest;
        let (mark_, c) = if need <= avail { ("✓", pal.emerald) } else if need <= budget { ("~", pal.amber) } else { ("✗", pal.rose) };
        ui.label(ui.at(p, 0.0, 26.0, y, 18.0), mark_, 12.5, Font::Bold, c);
        ui.label(ui.at(p, 26.0, 140.0, y, 18.0), prec, 12.0, Font::Mono, t.ink);
        ui.label(ui.at(p, 166.0, (p.w - 166.0).max(80.0), y, 18.0), &trf("transformer {} · whole run {}", &[&util::bytes(size as f64), &util::bytes(need as f64)]), 12.0, Font::Regular, t.ink2);
        y += 20.0;
    }
    y += 8.0;
    // The largest precision that fits in the memory free now (else in the whole memory), with
    // T5 if it can stay, without it if only that helps.
    let fit = |rest: u64, room: u64| modeldive_engine::sd_flowpipe::fitting_precision(tr_.params, rest, room);
    let t5_bytes = t5.map_or(0, |c| c.bytes);
    let hint = if total <= avail {
        tr("Fits as stored; a GGUF would only save memory.")
    } else if let Some((prec, size)) = fit(rest, avail) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&prec, &util::bytes(size as f64)])
    } else if let Some((prec, size)) = (t5_bytes > 0).then(|| fit(rest.saturating_sub(t5_bytes), avail)).flatten() {
        trf("To fit in the memory free now: a {} GGUF transformer ({}) and T5 left out.", &[&prec, &util::bytes(size as f64)])
    } else if let Some((prec, size)) = fit(rest, budget) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&prec, &util::bytes(size as f64)])
    } else {
        tr("Even a 4-bit transformer does not fit.")
    };
    ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 40.0), &hint, 12.5, Font::Regular, t.ink2);
    y += 38.0;
    if let Some(t5) = t5 {
        y += ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 60.0), &trf("The T5 encoder alone is {}; Generate can leave it out (zero states).", &[&util::bytes(t5.bytes as f64)]), 12.5, Font::Regular, t.ink2) + 8.0;
    }
    (y - r.y) + 14.0
}


impl Hardware {
    /// The machine as one picture: the chip as a floor plan (each processor core a cell as bright
    /// as it is busy, the graphics cores a grid, the accelerators beside them) inside the block
    /// of memory, which fills with what is in use, what this app holds and what the open model
    /// takes; dots run between memory and chip as fast as the memory bandwidth. Only what the
    /// computer reports is drawn. Pointing at a part says its facts under the picture; a click
    /// keeps them there.
    fn machine_picture(&mut self, ui: &mut Ui, stage: Rect, model: Option<(String, u64)>, bw: Option<f64>, resting: &str) {
        let t = ui.theme.clone();
        let pal = hw_palette(t.dark);
        crate::components::stagecraft::ground(ui, stage);
        let now = ui.input.time as f32;
        let total = self.machine.memory;
        let avail = self.avail.min(total);
        let mine = self.used.min(total.saturating_sub(avail));
        let others = total.saturating_sub(avail).saturating_sub(mine);
        // Up to four figures over the picture.
        let mut figures = vec![(format!("{} · {}", tr("Memory"), util::mem_bytes(total as f64)), None, String::new()), (trf("{} free", &[&util::mem_bytes(avail as f64)]), Some(pal.emerald), String::new())];
        if let Some(b) = bw {
            figures.push((crate::lang::quantity(&format!("~{b:.0} GB/s")), Some(pal.amber), tr("MEMORY BANDWIDTH")));
        }
        if let Some((name, need)) = &model {
            figures.push((format!("{name} · {}", util::mem_bytes(*need as f64)), Some(pal.violet), tr("The open model")));
        }
        crate::components::stagecraft::chips(ui, stage, 12.0, &figures);
        let cap_h = 50.0;
        let mem = Rect::new(stage.x + 14.0, stage.y + 42.0, stage.w - 28.0, (stage.h - 56.0 - cap_h).max(120.0));
        let chip_w = (mem.w * 0.58).clamp(180.0f32.min(mem.w - 60.0), (mem.w - 110.0).max(180.0f32.min(mem.w - 60.0)));
        let chip_h = (mem.h * 0.66).max(mem.h - 110.0).min(mem.h - 44.0);
        let chip = Rect::new(mem.x + (mem.w - chip_w) / 2.0, mem.y + (mem.h - chip_h) / 2.0, chip_w, chip_h);
        // Every part that can be pointed at: its number, where it is, what it says.
        let mut parts: Vec<(usize, Rect, String)> = Vec::new();

        // The memory: cells all round the chip, filled from the bottom.
        let s = 15.0f32;
        let cols = ((mem.w + 3.0) / s).floor().max(1.0) as usize;
        let rows = ((mem.h + 3.0) / s).floor().max(1.0) as usize;
        let (ox, oy) = (mem.x + (mem.w - cols as f32 * s + 3.0) / 2.0, mem.y + (mem.h - rows as f32 * s + 3.0) / 2.0);
        let keep = Rect::new(chip.x - 22.0, chip.y - 22.0, chip.w + 44.0, chip.h + 44.0);
        let mut cells: Vec<Rect> = Vec::new();
        for j in (0..rows).rev() {
            for i in 0..cols {
                let c = Rect::new(ox + i as f32 * s, oy + j as f32 * s, s - 3.0, s - 3.0);
                if c.right() < keep.x || c.x > keep.right() || c.bottom() < keep.y || c.y > keep.bottom() {
                    cells.push(c);
                }
            }
        }
        let n = cells.len().max(1);
        let share = |b: u64| if total == 0 { 0 } else { ((b as f64 / total as f64) * n as f64).round() as usize };
        let (n_others, n_mine) = (share(others), if mine > 0 && total > 0 { share(mine).max(1) } else { 0 });
        let n_model = model.as_ref().map_or(0, |(_, need)| if *need > 0 && total > 0 { share(*need).max(1) } else { 0 });
        for (k, c) in cells.iter().enumerate() {
            if k < n_others {
                ui.canvas.fill_round_rect(*c, 3.0, pal.slate.with_alpha(0.55));
            } else if k < n_others + n_mine {
                ui.canvas.fill_round_rect(*c, 3.0, pal.blue.with_alpha(0.85));
            } else if k < n_others + n_mine + n_model {
                // What the open model takes of the free part: it shimmers.
                let a = 0.45 + 0.3 * (now * 2.2 + k as f32 * 0.6).sin();
                ui.canvas.fill_round_rect(*c, 3.0, pal.violet.with_alpha(if now > 0.0 { a } else { 0.6 }));
            } else {
                ui.canvas.fill_round_rect(*c, 3.0, t.track.with_alpha(0.75));
            }
        }
        if total > 0 {
            let in_use = format!("{} · {} {} · {}", tr("Memory"), util::mem_bytes(total.saturating_sub(avail) as f64), tr("in use"), trf("{} free", &[&util::mem_bytes(avail as f64)]));
            parts.push((3000, mem, in_use));
        }

        // The ways between memory and chip, and what travels on them.
        let ways: Vec<((f32, f32), (f32, f32))> = (1..=3)
            .flat_map(|k| {
                let (u, v) = (chip.x + chip.w * k as f32 / 4.0, chip.y + chip.h * k as f32 / 4.0);
                [((u, keep.y), (u, chip.y)), ((u, keep.bottom()), (u, chip.bottom())), ((keep.x, v), (chip.x, v)), ((keep.right(), v), (chip.right(), v))]
            })
            .collect();
        for (k, (a, b)) in ways.iter().enumerate() {
            ui.canvas.line(a.0, a.1, b.0, b.1, 2.0, pal.amber.with_alpha(0.35));
            if let Some(b_gbs) = bw.filter(|_| now > 0.0) {
                let speed = (b_gbs as f32 / 90.0).clamp(0.4, 4.0);
                let u = (now * speed + k as f32 * 0.29).fract();
                // Half of them carry towards the chip, half back.
                let u = if k % 2 == 0 { u } else { 1.0 - u };
                ui.canvas.fill_circle(a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u, 2.8, pal.amber);
                ui.state.animating = true;
            }
        }

        // The chip.
        ui.canvas.fill_round_rect(chip, 12.0, t.surface);
        ui.canvas.stroke_round_rect(chip, 12.0, 1.5, t.border);
        ui.label(Rect::new(chip.x + 12.0, chip.y + 6.0, chip.w - 24.0, 18.0), &self.machine.chip, 12.0, Font::Bold, t.ink);
        let plan = Rect::new(chip.x + 10.0, chip.y + 28.0, chip.w - 20.0, chip.h - 38.0);
        let gpu = self.gpu.clone();
        let accs = self.accelerators.clone();
        let (w_cpu, w_gpu, w_acc): (f32, f32, f32) = (if self.machine.core_list.is_empty() { 0.0 } else { 0.44 }, if gpu.is_some() { 0.36 } else { 0.0 }, if accs.is_empty() { 0.0 } else { 0.2 });
        let sum = (w_cpu + w_gpu + w_acc).max(0.01);
        let gap = 8.0;
        let mut x = plan.x;
        let mut section = |w: f32| {
            let r = Rect::new(x, plan.y, (plan.w + gap) * w / sum - gap, plan.h);
            x += r.w + gap;
            r
        };
        // A grid of `count` cells in `r`; returns the cell rectangles.
        let grid = |r: Rect, count: usize| -> Vec<Rect> {
            let count = count.max(1);
            let cols = ((count as f32 * r.w / r.h.max(1.0)).sqrt().ceil() as usize).clamp(1, count);
            let rows = count.div_ceil(cols);
            let (cw, ch) = (r.w / cols as f32, r.h / rows as f32);
            (0..count).map(|k| Rect::new(r.x + (k % cols) as f32 * cw + 1.5, r.y + (k / cols) as f32 * ch + 1.5, cw - 3.0, ch - 3.0)).collect()
        };
        if w_cpu > 0.0 {
            let sec = section(w_cpu);
            let cores = self.machine.core_list.clone();
            for (k, (core, cell)) in cores.iter().zip(grid(Rect::new(sec.x, sec.y, sec.w, sec.h - 16.0), cores.len())).enumerate() {
                let col = match core.kind {
                    sys::CoreKind::Performance => pal.blue,
                    sys::CoreKind::Efficiency => pal.emerald,
                    sys::CoreKind::LowPower => pal.amber,
                    sys::CoreKind::Standard => pal.cyan,
                };
                // The smaller kinds of core are drawn smaller.
                let cell = if matches!(core.kind, sys::CoreKind::Efficiency | sys::CoreKind::LowPower) { cell.inset(cell.w.min(cell.h) * 0.12) } else { cell };
                let load = self.core_loads.get(k).copied();
                let lit = load.map_or(0.0, |v| (v / 100.0).clamp(0.0, 1.0));
                ui.canvas.fill_round_rect(cell, 5.0, col.with_alpha(0.16 + 0.84 * lit));
                ui.canvas.stroke_round_rect(cell, 5.0, 1.0, col.with_alpha(0.6));
                if cell.w >= 22.0 && cell.h >= 18.0 {
                    ui.label_center(cell, core.kind.badge(), 10.0, Font::Bold, if lit > 0.55 { t.on_accent } else { t.ink2 });
                }
                let mut facts = vec![trf("Core {} · {} core", &[&core.id, &tr(core.kind.label())]), trf("Cluster {}", &[&core.cluster]), trf("{} thread(s)", &[&core.logical_threads])];
                if let Some(mhz) = core.max_mhz {
                    facts.push(format!("{:.2} GHz max", mhz as f32 / 1000.0));
                }
                if let Some(v) = load {
                    facts.push(format!("{v:.1}% active"));
                }
                parts.push((k, cell, facts.join(" · ")));
            }
            ui.label_center(Rect::new(sec.x, sec.bottom() - 14.0, sec.w, 14.0), &format!("CPU · {}", trf("{} cores", &[&cores.len()])), 10.0, Font::Mono, t.muted);
        }
        if let Some(g) = &gpu {
            let sec = section(w_gpu);
            let body = Rect::new(sec.x, sec.y, sec.w, sec.h - 16.0);
            ui.canvas.fill_round_rect(body, 6.0, pal.violet.with_alpha(0.07));
            let lit = g.utilization_pct.map(|u| (u / 100.0).clamp(0.0, 1.0));
            // One cell for each core while they can be told apart; more than that is one field.
            if let Some(count) = g.cores.filter(|c| *c >= 1 && *c <= 128) {
                for (k, cell) in grid(body.inset(3.0), count as usize).into_iter().enumerate() {
                    let a = match lit {
                        Some(u) => 0.16 + 0.84 * u * (0.75 + 0.25 * (now * 3.0 + k as f32 * 1.3).sin()),
                        None => 0.22,
                    };
                    ui.canvas.fill_round_rect(cell, 3.0, pal.violet.with_alpha(a.clamp(0.1, 1.0)));
                }
            } else {
                ui.canvas.fill_round_rect(body.inset(4.0), 5.0, pal.violet.with_alpha(0.16 + 0.84 * lit.unwrap_or(0.1)));
            }
            let mut facts = vec![g.name.clone()];
            if let Some(c) = g.cores {
                facts.push(format!("{c} {}", g.core_unit));
            }
            if let Some(u) = g.utilization_pct {
                facts.push(format!("{} {u:.0}%", tr("GPU load")));
            }
            if g.vram_total > 0 {
                facts.push(match g.vram_used {
                    Some(v) => format!("{} / {}", util::mem_bytes(v as f64), util::mem_bytes(g.vram_total as f64)),
                    None => util::mem_bytes(g.vram_total as f64),
                });
            }
            parts.push((1000, body, facts.join(" · ")));
            let label = match g.cores {
                Some(c) => format!("GPU · {c}"),
                None => "GPU".to_string(),
            };
            ui.label_center(Rect::new(sec.x, sec.bottom() - 14.0, sec.w, 14.0), &crate::lang::digits(&label), 10.0, Font::Mono, t.muted);
        }
        if !accs.is_empty() {
            let sec = section(w_acc);
            let each = (sec.h + 6.0) / accs.len() as f32 - 6.0;
            for (k, a) in accs.iter().enumerate() {
                let slot = Rect::new(sec.x, sec.y + k as f32 * (each + 6.0), sec.w, each);
                let body = Rect::new(slot.x, slot.y, slot.w, (slot.h - 16.0).max(8.0));
                let col = if a.ready { pal.amber } else { pal.slate };
                ui.canvas.fill_round_rect(body, 6.0, col.with_alpha(0.08));
                match a.cores.filter(|c| *c >= 1 && *c <= 64) {
                    Some(count) => {
                        for cell in grid(body.inset(3.0), count as usize) {
                            ui.canvas.fill_round_rect(cell, 3.0, col.with_alpha(0.3));
                        }
                    }
                    None => ui.canvas.fill_round_rect(body.inset(4.0), 5.0, col.with_alpha(0.22)),
                }
                let mut facts = vec![a.name.clone()];
                if let Some(c) = a.cores {
                    facts.push(format!("{c} {}", a.core_unit));
                }
                if let Some(p) = a.peak_tops {
                    facts.push(format!("{p:.0} {}", a.tops_unit));
                }
                if !a.precision.is_empty() {
                    facts.push(a.precision.clone());
                }
                parts.push((2000 + k, body, facts.join(" · ")));
                ui.label_center(Rect::new(slot.x, slot.bottom() - 14.0, slot.w, 14.0), a.kind.short_badge(), 10.0, Font::Mono, t.muted);
            }
        }

        // What is pointed at speaks; a click keeps it speaking. The memory lies under the rest,
        // so the smallest part under the pointer wins.
        let pointed = parts.iter().filter(|p| ui.hover(p.1)).min_by(|a, b| (a.1.w * a.1.h).total_cmp(&(b.1.w * b.1.h))).map(|p| p.0);
        if ui.clicked(mem) {
            self.pick = if self.pick == pointed { None } else { pointed };
        }
        let shown = pointed.or(self.pick);
        let say = match shown.and_then(|id| parts.iter().find(|p| p.0 == id)) {
            Some((id, r, text)) => {
                if *id != 3000 {
                    ui.canvas.stroke_round_rect(Rect::new(r.x - 2.0, r.y - 2.0, r.w + 4.0, r.h + 4.0), 6.0, 1.8, t.ink);
                }
                crate::lang::quantity(text)
            }
            None => resting.to_string(),
        };
        if pointed.is_some() {
            ui.set_cursor(Cursor::Hand);
        }
        crate::components::stagecraft::caption(ui, stage, &say, &say, 8.0);
    }
}
