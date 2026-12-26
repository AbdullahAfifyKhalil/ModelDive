//! Estimates for a design and a recipe: memory to train and to run, time per device, the
//! Chinchilla scaling-law loss for language models, the recommender (goal + data + hardware +
//! time → architecture and recipe, with reasons), and the rule checks that warn about mistakes.

use modeldive_core::{obj, Json};

use super::{evaluate, num, Design, Inst, Registry, Report};

/// A device for estimates: peak dense TFLOP/s in fp32 and bf16/fp16, memory in GB. Peak
/// numbers are the vendors' (no sparsity); real runs reach a fraction (`MFU`).
pub struct Device {
    pub id: &'static str,
    pub name: &'static str,
    pub fp32: f64,
    pub bf16: f64,
    pub mem_gb: f64,
}

pub const DEVICES: [Device; 8] = [
    Device { id: "cpu", name: "CPU (8 cores, SIMD)", fp32: 0.5, bf16: 0.5, mem_gb: 16.0 },
    Device { id: "m2", name: "Apple M2 (GPU, 10-core)", fp32: 3.6, bf16: 3.6, mem_gb: 16.0 },
    Device { id: "m3max", name: "Apple M3 Max (GPU, 40-core)", fp32: 16.4, bf16: 16.4, mem_gb: 64.0 },
    Device { id: "rtx3060", name: "NVIDIA RTX 3060 12 GB", fp32: 12.7, bf16: 25.0, mem_gb: 12.0 },
    Device { id: "rtx4090", name: "NVIDIA RTX 4090 24 GB", fp32: 82.6, bf16: 165.0, mem_gb: 24.0 },
    Device { id: "a100", name: "NVIDIA A100 80 GB", fp32: 19.5, bf16: 312.0, mem_gb: 80.0 },
    Device { id: "h100", name: "NVIDIA H100 SXM 80 GB", fp32: 67.0, bf16: 989.0, mem_gb: 80.0 },
    Device { id: "8xh100", name: "8× H100 (one node, data-parallel)", fp32: 536.0, bf16: 7912.0, mem_gb: 640.0 },
];

/// Model FLOP utilisation assumed for the estimates.
pub const MFU: f64 = 0.35;

pub fn device(id: &str) -> &'static Device {
    DEVICES.iter().find(|d| d.id == id).unwrap_or(&DEVICES[0])
}

/// The training recipe with defaults filled in (the keys the Recipe tab edits).
pub fn recipe_defaults(design: &Design) -> Json {
    let lm = design.objective == "causal_lm" || design.objective == "masked_lm" || design.objective == "seq2seq";
    obj! {
        "stage" => "pretrain", "objective" => design.objective.as_str(), "optimizer" => "adamw", "lr" => if lm { 3e-4 } else { 1e-3 }, "schedule" => "cosine",
        "warmup" => if lm { 100 } else { 20 }, "batch" => if lm { 16 } else { 64 }, "accumulation" => 1, "steps" => 1000, "precision" => "bf16",
        "clip" => 1.0, "weight_decay" => if lm { 0.1 } else { 0.01 }, "dropout" => 0.0, "init" => "normal_0.02", "curriculum" => "none",
        "checkpointing" => false, "optimizer_8bit" => false, "ema" => false, "checkpoint_every" => 500, "eval_every" => 100, "seed" => 0,
        "dataset_tokens" => 10_000_000i64, "dataset_examples" => 50_000i64, "device" => "m2", "hours" => 8.0,
    }
}

pub const STAGES: [&str; 9] = ["pretrain", "continued_pretrain", "instruction", "chat", "tool_use", "preference", "distillation", "multimodal_alignment", "lora"];
pub const INITS: [&str; 5] = ["normal_0.02", "scaled_init (GPT-2)", "xavier", "kaiming", "mitchell (OLMo)"];
pub const CURRICULA: [&str; 3] = ["none", "short_to_long", "easy_to_hard"];

fn f(r: &Json, k: &str, d: f64) -> f64 {
    r.get(k).and_then(Json::as_f64).unwrap_or(d)
}
fn b(r: &Json, k: &str) -> bool {
    r.get(k).and_then(Json::as_bool).unwrap_or(false)
}

/// Bytes per parameter of training state: weights, gradients, optimiser moments.
pub fn state_bytes(recipe: &Json) -> f64 {
    let mixed = recipe.get("precision").and_then(Json::as_str) != Some("fp32");
    let opt = recipe.get("optimizer").and_then(Json::as_str).unwrap_or("adamw");
    let moments = match opt {
        "sgd" => 4.0,
        "lion" => 4.0,
        _ if b(recipe, "optimizer_8bit") => 2.0,
        _ => 8.0,
    };
    // fp32 master weights + fp32 grads + moments (+ a bf16 working copy when mixed).
    4.0 + 4.0 + moments + if mixed { 2.0 } else { 0.0 } + if b(recipe, "ema") { 4.0 } else { 0.0 }
}

/// Memory, compute and time for a design trained with a recipe.
pub fn costs(design: &Design, report: &Report, recipe: &Json) -> Json {
    let batch = f(recipe, "batch", 16.0) * 1.0;
    let mixed = recipe.get("precision").and_then(Json::as_str) != Some("fp32");
    let act_bytes = if mixed { 2.0 } else { 4.0 };
    let layers: f64 = report.blocks.iter().map(|b| b.repeat as f64).sum::<f64>().max(1.0);
    let ckpt = if b(recipe, "checkpointing") { (1.0 / layers.sqrt()).max(0.05) * 2.0 } else { 1.0 };
    let weights_state = report.params * state_bytes(recipe);
    let activations = report.acts * batch * act_bytes * ckpt.min(1.0);
    let train_mem = weights_state + activations;
    let infer_mem = report.params * 2.0 + report.cache * 2.0;
    let steps = f(recipe, "steps", 1000.0);
    let examples = steps * batch * f(recipe, "accumulation", 1.0);
    let tokens = examples * design.tokens_per_example();
    // Forward + backward ≈ 3× forward; checkpointing re-runs the forward.
    let step_flops = report.flops * 3.0 * if b(recipe, "checkpointing") { 4.0 / 3.0 } else { 1.0 };
    let total = step_flops * examples;
    let per_device: Vec<Json> = DEVICES
        .iter()
        .map(|d| {
            let peak = if mixed { d.bf16 } else { d.fp32 } * 1e12;
            let secs = total / (peak * MFU);
            obj! { "device" => d.id, "name" => d.name, "seconds" => secs, "fits_training" => train_mem <= d.mem_gb * 1e9 * 0.9, "fits_inference" => infer_mem <= d.mem_gb * 1e9 * 0.9,
                   "tokens_per_second" => if secs > 0.0 { tokens / secs } else { 0.0 } }
        })
        .collect();
    obj! {
        "params" => num(report.params), "train_memory_bytes" => train_mem, "weights_and_optimizer_bytes" => weights_state, "activation_bytes" => activations,
        "inference_memory_bytes_bf16" => infer_mem, "train_flops" => total, "examples" => examples, "tokens" => tokens, "per_device" => Json::Array(per_device),
        "mfu_assumed" => MFU,
    }
}

/// Chinchilla (Hoffmann et al. 2022, approach 3): L(N, D) = E + A/N^α + B/D^β, in nats per
/// token on their data. A guide to the shape of the trade-off, not a promise for other data or
/// tokenisers.
pub fn chinchilla_loss(n: f64, d: f64) -> f64 {
    1.69 + 406.4 / n.max(1.0).powf(0.34) + 410.7 / d.max(1.0).powf(0.28)
}

/// The models and data the law was fitted on begin here (the paper: 70M parameters, 5B tokens);
/// far below it the formula gives large losses that no small model has.
const LAW_FROM: (f64, f64) = (5e7, 1e9);

/// The compute-optimal size for a FLOP budget (≈ 20 tokens per parameter, C ≈ 6 N D).
pub fn compute_optimal(c: f64) -> (f64, f64) {
    let n = (c / 120.0).sqrt();
    (n, 20.0 * n)
}

pub fn scaling(design: &Design, report: &Report, recipe: &Json) -> Json {
    if !matches!(design.objective.as_str(), "causal_lm") {
        return obj! { "applies" => false, "why" => "The scaling-law estimate is for causal language models; use pilot runs (Probes) to calibrate other families." };
    }
    let n = report.params;
    let c = costs(design, report, recipe);
    let d = c.get("tokens").and_then(Json::as_f64).unwrap_or(0.0);
    if n < LAW_FROM.0 || d < LAW_FROM.1 {
        return obj! { "applies" => false, "params" => num(n), "tokens" => d, "why" => "The Chinchilla law was fitted on models of 70 million parameters and more, and on billions of tokens; this run is far below that, so it would guess wrong. Use pilot runs (Probes) to forecast the loss." };
    }
    let data = f(recipe, "dataset_tokens", d);
    let epochs = if data > 0.0 { d / data } else { 0.0 };
    let (n_opt, d_opt) = compute_optimal(6.0 * n * d);
    obj! { "applies" => true, "law" => "Chinchilla L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28", "params" => num(n), "tokens" => d, "expected_loss" => chinchilla_loss(n, d),
           "loss_at_compute_optimal" => chinchilla_loss(n_opt, d_opt), "compute_optimal_params" => n_opt, "compute_optimal_tokens" => d_opt, "epochs_over_data" => epochs,
           "note" => "Nats per token on the paper's data; repeated epochs give less than fresh tokens (Muennighoff et al. 2023: up to ~4 epochs are nearly as good)." }
}

/// The rule checks: each warning has an id, a severity and a message (English, for the
/// assistant and the API; the view translates the fixed ones).
pub fn warnings(design: &Design, report: &Report, recipe: &Json) -> Vec<(String, &'static str, String)> {
    let mut w: Vec<(String, &'static str, String)> = Vec::new();
    let mut add = |id: &str, sev: &'static str, msg: String| w.push((id.to_string(), sev, msg));
    for e in &report.errors {
        add("shape", "error", e.clone());
    }
    if !report.ok() {
        return w;
    }
    let n = report.params;
    let lr = f(recipe, "lr", 3e-4);
    let opt = recipe.get("optimizer").and_then(Json::as_str).unwrap_or("adamw");
    let c = costs(design, report, recipe);
    let dev = device(recipe.get("device").and_then(Json::as_str).unwrap_or("m2"));
    let train_mem = c.get("train_memory_bytes").and_then(Json::as_f64).unwrap_or(0.0);
    let lm = design.objective == "causal_lm" || design.objective == "masked_lm" || design.objective == "seq2seq";
    if lm {
        let data = f(recipe, "dataset_tokens", 0.0);
        if data > 0.0 && data < 20.0 * n {
            add("too_big_for_data", "warn", format!("{:.0}M parameters want about {:.1}B tokens (≈20 per parameter, Chinchilla); the data has {:.1}M. Expect overfitting after a few epochs: use a smaller model or more data.", n / 1e6, 20.0 * n / 1e9, data / 1e6));
        }
        let tokens = c.get("tokens").and_then(Json::as_f64).unwrap_or(0.0);
        if data > 0.0 && tokens > 4.0 * data {
            add("many_epochs", "warn", format!("The run reads the data {:.1} times; past ~4 epochs fresh tokens are worth much more (Muennighoff et al. 2023).", tokens / data));
        }
        let max_lr = if n > 1e9 { 3e-4 } else if n > 1e8 { 6e-4 } else { 3e-3 };
        if opt != "sgd" && lr > max_lr * 1.5 {
            add("lr_high", "warn", format!("Learning rate {lr:e} is high for {:.0}M parameters (typical peak ≤ {max_lr:e} with AdamW); loss spikes and divergence are likely. Run the learning-rate range test.", n / 1e6));
        }
        if f(recipe, "warmup", 0.0) < 1.0 {
            add("no_warmup", "warn", "Transformers trained with Adam usually need a warm-up (a few hundred steps) to avoid early divergence.".into());
        }
        let tok_batch = f(recipe, "batch", 1.0) * f(recipe, "accumulation", 1.0) * design.tokens_per_example();
        if n > 1e8 && tok_batch < 65_536.0 {
            add("small_batch", "info", format!("{tok_batch:.0} tokens per optimiser step is small for this size; 0.25M–4M tokens per step is common. Raise accumulation."));
        }
        if let Some(v) = design.blocks.iter().position(|b| b.id == "embedding").and_then(|i| design.param(i, "vocab", &Registry::builtin_cached())) {
            if v as i64 % 64 != 0 {
                add("vocab_align", "info", format!("A vocabulary of {v} is not a multiple of 64; padding it (nanoGPT pads 50257 → 50304) speeds up the output layer."));
            }
        }
    } else {
        let ex = f(recipe, "dataset_examples", 0.0);
        if ex > 0.0 && n > 2000.0 * ex && design.family != "generative" {
            add("too_big_for_data", "warn", format!("{:.1}M parameters for {ex:.0} examples: strong overfitting risk. Augment, regularise (dropout, weight decay), pretrain, or use a smaller model.", n / 1e6));
        }
        if opt != "sgd" && lr > 1e-2 {
            add("lr_high", "warn", format!("Learning rate {lr:e} is high for Adam-family optimisers (1e-4…3e-3 is usual)."));
        }
        if design.blocks.iter().any(|b| b.id == "batchnorm2d") && f(recipe, "batch", 64.0) < 8.0 {
            add("bn_small_batch", "warn", "BatchNorm with fewer than 8 examples per batch gives noisy statistics; use GroupNorm or a bigger batch.".into());
        }
    }
    if train_mem > dev.mem_gb * 1e9 * 0.9 {
        add("memory", "warn", format!("Training needs about {:.1} GB, more than {} has ({:.0} GB). Turn on activation checkpointing, lower the batch (raise accumulation), use an 8-bit optimiser or LoRA, or export the project for a bigger machine.", train_mem / 1e9, dev.name, dev.mem_gb));
    }
    let infer = c.get("inference_memory_bytes_bf16").and_then(Json::as_f64).unwrap_or(0.0);
    if report.cache > 0.0 && report.cache * 2.0 > 0.5 * infer && infer > 1e9 {
        add("context_memory", "info", format!("At full context the cache ({:.1} GB per sequence) is a large share of inference memory; GQA/MQA or a sliding window shrink it.", report.cache * 2.0 / 1e9));
    }
    for (i, blk) in design.blocks.iter().enumerate() {
        if blk.id == "decoder_layer" || blk.id == "encoder_layer" {
            let reg = Registry::builtin_cached();
            let d = report.blocks.get(i).and_then(|r| r.shape_in.last().copied()).unwrap_or(0.0);
            let heads = design.param(i, "heads", &reg).unwrap_or(1.0);
            let hd = design.param(i, "head_dim", &reg).filter(|h| *h > 0.0).unwrap_or(d / heads);
            if hd > 0.0 && ![32.0, 64.0, 80.0, 96.0, 128.0, 256.0].contains(&hd) {
                add("head_dim", "info", format!("Block {}: head size {hd} is unusual; fused attention kernels are fastest at 64 or 128.", i + 1));
            }
        }
    }
    w
}

impl Registry {
    /// The built-in registry, parsed once.
    pub fn builtin_cached() -> Registry {
        static R: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
        R.get_or_init(Registry::builtin).clone()
    }
}

/// A Llama-style decoder of about `n` parameters (aspect ratio d ≈ 64·layers, head size 64,
/// GQA 4:1 from 8 heads, SwiGLU at 8/3·d rounded to 64).
pub fn llama_of_size(n: f64, vocab: f64, ctx: f64) -> Design {
    let r64 = |x: f64| ((x / 64.0).round() * 64.0).max(64.0);
    // Non-embedding params ≈ 12·L·d² with d = 64L → L = (N / 49152)^(1/3); embeddings counted after.
    let mut layers = ((n / 49152.0).powf(1.0 / 3.0)).round().max(2.0);
    let mut d = r64(64.0 * layers);
    // Shrink when the embedding table alone takes the budget.
    while layers > 2.0 && 12.0 * layers * d * d + vocab * d > n * 1.15 {
        layers -= 1.0;
        d = r64(64.0 * layers);
    }
    let heads = (d / 64.0).max(1.0);
    let kv = if heads >= 8.0 { heads / 4.0 } else { heads };
    let ff = r64(8.0 / 3.0 * d);
    let mut e = Inst::new("embedding");
    e.set("vocab", vocab);
    e.set("dim", d);
    let mut l = Inst::new("decoder_layer");
    l.set("heads", heads);
    l.set("kv_heads", kv);
    l.set("ff", ff);
    l.repeat = layers as usize;
    let mut h = Inst::new("lm_head");
    h.set("vocab", vocab);
    h.set("tied", 1.0);
    Design { name: format!("llama-{:.0}m", n / 1e6), family: "llm".into(), objective: "causal_lm".into(), input: vec![ctx], blocks: vec![e, l, Inst::new("rmsnorm"), h] }
}

/// The recommender: from a goal (family), the data size, the device and the time budget, an
/// architecture and recipe with the reasons for each choice.
pub fn recommend(goal: &Json, reg: &Registry) -> (Design, Json, Vec<String>) {
    let fam = goal.get("family").and_then(Json::as_str).unwrap_or("llm");
    let dev = device(goal.get("device").and_then(Json::as_str).unwrap_or("m2"));
    let hours = f(goal, "hours", 8.0).max(0.01);
    let mut why = Vec::new();
    let budget = dev.bf16 * 1e12 * MFU * hours * 3600.0;
    if fam == "llm" {
        let tokens = f(goal, "dataset_tokens", 10e6).max(1e4);
        let vocab = f(goal, "vocab", 32000.0);
        let ctx = f(goal, "context", 1024.0);
        let (n_c, _) = compute_optimal(budget);
        let n_d = tokens / 20.0 * 4.0; // up to ~4 epochs are nearly as good as fresh data
        // Memory: 18 B/param of state, leave half the device for activations.
        let n_m = dev.mem_gb * 1e9 * 0.5 / 18.0;
        let n = n_c.min(n_d).min(n_m).max(2e5);
        why.push(format!("Compute: {} for {hours} h at {:.0}% utilisation ≈ {budget:.2e} FLOPs → compute-optimal ≈ {:.1}M parameters (Chinchilla, ≈20 tokens each).", dev.name, MFU * 100.0, n_c / 1e6));
        why.push(format!("Data: {:.1}M tokens support ≈ {:.1}M parameters at 20 tokens each over up to 4 epochs.", tokens / 1e6, n_d / 1e6));
        why.push(format!("Memory: {:.0} GB holds training state for ≈ {:.0}M parameters (18 bytes each, half the memory left for activations).", dev.mem_gb, n_m / 1e6));
        let limit = if n == n_c { "compute" } else if n == n_d { "data" } else if n == n_m { "memory" } else { "a floor of 0.2M" };
        why.push(format!("Chosen size ≈ {:.1}M parameters, limited by {limit}.", n / 1e6));
        let design = llama_of_size(n, vocab, ctx);
        let r = evaluate(&design, reg);
        why.push("Llama-style blocks (RoPE, RMSNorm pre-norm, SwiGLU, GQA): the best-tested recipe at every scale; trains here and exports to Hugging Face format.".into());
        let lr = if r.params > 1e9 { 2e-4 } else if r.params > 1e8 { 6e-4 } else { 1e-3 };
        let steps_tokens = (budget / (6.0 * r.params)).min(tokens * 4.0);
        let batch_tokens = if r.params > 1e8 { 524_288.0 } else { 65_536.0 };
        let batch = 8.0_f64.min((batch_tokens / ctx).max(1.0));
        let accumulation = ((batch_tokens / ctx) / batch).round().max(1.0);
        let steps = (steps_tokens / (batch * accumulation * ctx)).round().max(10.0);
        why.push(format!("AdamW at a peak learning rate of {lr:e} (smaller models tolerate larger rates), cosine decay to 10%, warm-up {} steps, weight decay 0.1, clip 1.0.", (steps * 0.02).round().max(10.0)));
        why.push(format!("≈{:.0}k tokens per optimiser step ({batch} × {accumulation} accumulation × {ctx} context), {steps} steps ≈ {:.1}M tokens.", batch * accumulation * ctx / 1e3, steps * batch * accumulation * ctx / 1e6));
        let mut recipe = recipe_defaults(&design);
        for (k, v) in [("lr", lr), ("batch", batch), ("accumulation", accumulation), ("steps", steps), ("warmup", (steps * 0.02).round().max(10.0)), ("dataset_tokens", tokens), ("hours", hours)] {
            recipe.insert(k, num(v));
        }
        recipe.insert("device", dev.id);
        return (design, recipe, why);
    }
    let ex = f(goal, "dataset_examples", 50_000.0).max(1.0);
    let pick = |ids: &[(&'static str, f64)]| -> &'static str { ids.iter().find(|(_, lim)| ex <= *lim).map(|(id, _)| *id).unwrap_or(ids[ids.len() - 1].0) };
    let (id, rule) = match fam {
        "vision" => (pick(&[("mnist_cnn", 70_000.0), ("resnet18", 1_500_000.0), ("convnext_t", 1e18)]), "small sets → a small CNN; up to ImageNet size → ResNet-18 (strong inductive bias, BatchNorm); beyond → ConvNeXt (ViTs want even more data or pretraining)"),
        "generative" => (pick(&[("dcgan", 30_000.0), ("ddpm_unet", 1_000_000.0), ("dit_s2", 1e18)]), "few images → a GAN is cheapest to train; mid-size → a pixel UNet diffusion model; large → a latent DiT"),
        "audio" => (pick(&[("audio_cls", 20_000.0), ("ctc_asr", 500_000.0), ("whisper_tiny", 1e18)]), "few clips → a classifier; transcribed hours → CTC; large paired data → an encoder-decoder"),
        "multimodal" => (pick(&[("clip_b32", 5_000_000.0), ("vlm_small", 1e18)]), "pairs → contrastive (CLIP); instruction data on top of pretrained towers → a VLM"),
        "sequence" => (pick(&[("lstm_forecast", 10_000.0), ("tcn", 200_000.0), ("patchtst", 1e18)]), "short histories → LSTM; more → TCN; long multivariate series → PatchTST"),
        "embedding" => (pick(&[("minilm", 1_000_000.0), ("dual_encoder", 1e18)]), "a small bidirectional encoder with mean pooling and in-batch negatives; larger data → a dual encoder"),
        "recsys" => (pick(&[("mf", 200_000.0), ("two_tower", 10_000_000.0), ("sasrec", 1e18)]), "ratings → matrix factorisation; features and many items → two towers; sessions → sequential (SASRec)"),
        "graph" => (pick(&[("gcn_cora", 10_000.0), ("gat_cora", 100_000.0), ("gin_mol", 1e18)]), "node classification on one graph → GCN/GAT; many small graphs → GIN"),
        "tabular" => (pick(&[("logreg", 1_000.0), ("xgb", 1_000_000.0), ("tab_mlp", 1e18)]), "tiny tables → a linear model; most tables → gradient-boosted trees (still the strongest default); very large → an MLP"),
        "rl" => ("ppo", "PPO is the robust default for discrete and continuous control; DQN for small discrete, SAC for sample-efficient continuous"),
        "science" => (pick(&[("pinn", 10_000.0), ("egnn_mol", 1_000_000.0), ("protein_lm", 1e18)]), "equations with few points → PINN; molecules → equivariant GNN; sequences → a protein LM"),
        "classical" => (pick(&[("hmm_tagger", 10_000.0), ("bilstm_crf", 1e18)]), "few labelled sequences → an HMM; more → LSTM-CRF"),
        _ => ("kan", "KANs are interpretable for small scientific regressions; spiking/liquid/hyper/energy models are for their specific settings"),
    };
    let t = reg.template(id).or_else(|| reg.templates_of(fam).into_iter().next()).cloned();
    let design = t.map(|t| t.design).unwrap_or_default();
    why.push(format!("{ex:.0} examples → template \"{id}\": {rule}."));
    let r = evaluate(&design, reg);
    why.push(format!("{:.2}M parameters, {:.1} parameters per example.", r.params / 1e6, r.params / ex));
    let mut recipe = recipe_defaults(&design);
    let batch = if ex < 2000.0 { 16.0 } else { 64.0 };
    let epochs = if ex < 10_000.0 { 30.0 } else if ex < 200_000.0 { 10.0 } else { 3.0 };
    let steps = (ex / batch * epochs).round().max(50.0);
    recipe.insert("batch", num(batch));
    recipe.insert("steps", num(steps));
    recipe.insert("dataset_examples", num(ex));
    recipe.insert("device", dev.id);
    recipe.insert("hours", hours);
    if ex < 10_000.0 {
        recipe.insert("dropout", 0.2);
        why.push("Small data: dropout 0.2 and weight decay; augmentation for pictures and audio.".into());
    }
    why.push(format!("AdamW 1e-3, cosine, batch {batch}, about {epochs} epochs ({steps} steps)."));
    (design, recipe, why)
}

/// The steps of guided mode.
pub const GUIDE: [(&str, &str); 7] = [
    ("goal", crate::lang::mark("Goal: pick the family and say how much data, which machine and how many hours you have; Recommend proposes a design.")),
    ("template", crate::lang::mark("Template: start from a known architecture (or the open model's) and adjust it.")),
    ("architecture", crate::lang::mark("Architecture: change blocks and their settings; shapes, parameters and memory update as you type.")),
    ("data", crate::lang::mark("Data: choose a dataset, check its quality report, clean and deduplicate it, train a tokeniser.")),
    ("recipe", crate::lang::mark("Recipe: objective, stage, optimiser, schedule, batch, precision and checkpoints; warnings flag risky choices.")),
    ("check", crate::lang::mark("Check: overfit one batch, run the learning-rate range test and pilot runs to calibrate the forecast.")),
    ("run", crate::lang::mark("Run: train here with the live view, or export a ready-to-run project for a bigger machine.")),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_sizes_land_near_the_target() {
        let reg = Registry::builtin();
        for (n, vocab) in [(1e6, 256.0), (2e7, 32000.0), (1.2e8, 32000.0), (1e9, 32000.0)] {
            let d = llama_of_size(n, vocab, 1024.0);
            let r = evaluate(&d, &reg);
            assert!(r.ok(), "{:?}", r.errors);
            assert!(r.params > n * 0.3 && r.params < n * 2.5, "{n}: {}", r.params);
        }
    }

    #[test]
    fn recommender_respects_data_and_explains() {
        let reg = Registry::builtin();
        let goal = obj! { "family" => "llm", "dataset_tokens" => 5e6, "device" => "h100", "hours" => 24.0 };
        let (d, recipe, why) = recommend(&goal, &reg);
        let r = evaluate(&d, &reg);
        // Data-limited: 5M tokens → ≈1M parameters (×4 epochs / 20), not the H100's billions.
        assert!(r.params < 4e7, "{}", r.params);
        assert!(why.iter().any(|w| w.contains("limited by data")), "{why:?}");
        assert!(recipe.get("lr").and_then(Json::as_f64).unwrap() > 0.0);
        let (d, _, why) = recommend(&obj! { "family" => "tabular", "dataset_examples" => 50_000 }, &reg);
        assert_eq!(d.blocks[0].id, "gbdt");
        assert!(why[0].contains("gradient-boosted"));
    }

    #[test]
    fn warnings_catch_common_mistakes() {
        let reg = Registry::builtin();
        let d = reg.template("llama2_7b").unwrap().design.clone();
        let r = evaluate(&d, &reg);
        let mut recipe = recipe_defaults(&d);
        recipe.insert("lr", 3e-3);
        recipe.insert("warmup", 0);
        recipe.insert("batch", 4);
        recipe.insert("dataset_tokens", 1e8);
        let ids: Vec<String> = warnings(&d, &r, &recipe).into_iter().map(|w| w.0).collect();
        for want in ["too_big_for_data", "lr_high", "no_warmup", "memory", "small_batch"] {
            assert!(ids.iter().any(|i| i == want), "{want} missing from {ids:?}");
        }
        // Chinchilla: 70B on 1.4T tokens ≈ 1.94 nats.
        assert!((chinchilla_loss(70e9, 1.4e12) - 1.94).abs() < 0.03);
    }
}
