//! Reinforcement-learning policies: Stable-Baselines3 `.zip` files (PPO, A2C, DQN, SAC, TD3 MLP
//! policies: `policy.pth` + the `data` JSON), CleanRL-style torch state dicts (`actor.N` /
//! `critic.N` / `network.N` / `q_network.N`), and ONNX-exported policies (any graph the engine
//! runs, observation in, logits/action out). `act` gives SB3's `predict(obs, deterministic=True)`.

use std::path::{Path, PathBuf};

use modeldive_core::blob::Blob;
use modeldive_core::readers::zip::Zip;
use modeldive_core::{bail, Error, Json, Result, Source};

use crate::linear::vector;
use crate::rl_env::{Action, EnvKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    Ppo,
    A2c,
    Dqn,
    Sac,
    Td3,
    CleanRl,
    Onnx,
}

impl Algo {
    pub fn title(self) -> &'static str {
        match self {
            Algo::Ppo => "PPO",
            Algo::A2c => "A2C",
            Algo::Dqn => "DQN",
            Algo::Sac => "SAC",
            Algo::Td3 => "TD3",
            Algo::CleanRl => "CleanRL",
            Algo::Onnx => "ONNX policy",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Tanh,
    Relu,
    Elu,
    LeakyRelu,
}

impl Act {
    fn apply(self, x: &mut [f32]) {
        for v in x {
            *v = match self {
                Act::Tanh => v.tanh(),
                Act::Relu => v.max(0.0),
                Act::Elu => {
                    if *v > 0.0 {
                        *v
                    } else {
                        v.exp_m1()
                    }
                }
                Act::LeakyRelu => {
                    if *v > 0.0 {
                        *v
                    } else {
                        0.01 * *v
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dense {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub inp: usize,
    pub out: usize,
}

impl Dense {
    fn load(src: &dyn Source, prefix: &str) -> Result<Dense> {
        let wn = format!("{prefix}.weight");
        let info = src.info(&wn)?;
        if info.shape.len() != 2 {
            bail!("{wn} is not a matrix");
        }
        let (out, inp) = (info.shape[0] as usize, info.shape[1] as usize);
        let w = vector(src, &wn)?;
        let bn = format!("{prefix}.bias");
        let b = if src.tensors().iter().any(|t| t.name == bn) { vector(src, &bn)? } else { vec![0.0; out] };
        Ok(Dense { w, b, inp, out })
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        if self.out == 0 || self.inp == 0 || self.w.len() < self.out.saturating_mul(self.inp) {
            return vec![0.0; self.out];
        }
        (0..self.out)
            .map(|o| {
                let row = &self.w[o * self.inp..(o + 1) * self.inp];
                // f64 accumulation keeps us within 1e-6 of torch.
                self.b.get(o).copied().unwrap_or(0.0) + row.iter().zip(x).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32
            })
            .collect()
    }
}

/// A stack of Linear layers with an activation between them (and optionally after the last).
#[derive(Clone, Debug, Default)]
pub struct Mlp {
    pub layers: Vec<Dense>,
}

impl Mlp {
    /// Layers `prefix.0`, `prefix.2`, … (any numeric child holding a `.weight` matrix).
    fn load(src: &dyn Source, prefix: &str) -> Result<Mlp> {
        let mut idx: Vec<usize> = src
            .tensors()
            .iter()
            .filter_map(|t| t.name.strip_prefix(&format!("{prefix}."))?.strip_suffix(".weight")?.parse().ok())
            .filter(|_| true)
            .collect();
        idx.sort_unstable();
        idx.dedup();
        let layers = idx.iter().map(|i| Dense::load(src, &format!("{prefix}.{i}"))).collect::<Result<Vec<_>>>()?;
        Ok(Mlp { layers })
    }

    /// Run; returns every layer's activations (after the activation) and the output.
    pub fn run(&self, x: &[f32], act: Act, act_last: bool, trace: &mut Vec<Vec<f32>>) -> Vec<f32> {
        let mut h = x.to_vec();
        let n = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(&h);
            if i + 1 < n || act_last {
                act.apply(&mut h);
            }
            if i + 1 < n + usize::from(act_last) && crate::rely::skipped(i) {
                h.fill(0.0);
            }
            if i + 1 < n + usize::from(act_last) {
                crate::inner::layer(i, &mut h, l.out);
            }
            trace.push(h.clone());
        }
        h
    }

    pub fn widths(&self) -> Vec<usize> {
        let mut w: Vec<usize> = self.layers.first().map(|l| vec![l.inp]).unwrap_or_default();
        w.extend(self.layers.iter().map(|l| l.out));
        w
    }
}

/// What a policy computes for one observation.
#[derive(Clone, Debug, Default)]
pub struct Decision {
    pub action: Vec<f32>,
    /// Discrete: softmax probabilities (actor-critic) or Q-values (DQN).
    pub probs: Vec<f32>,
    pub q: Vec<f32>,
    pub value: Option<f32>,
    /// Continuous: the Gaussian mean (before squashing) and std.
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    /// Hidden activations of the actor, layer by layer (for the Live lattice).
    pub hidden: Vec<Vec<f32>>,
}

impl Decision {
    pub fn env_action(&self, discrete: bool) -> Action {
        if discrete {
            Action::Discrete(self.action.first().copied().unwrap_or(0.0) as usize)
        } else {
            Action::Continuous(self.action.first().copied().unwrap_or(0.0))
        }
    }
}

pub struct Policy {
    pub algo: Algo,
    pub act: Act,
    /// Actor / Q network (features → latent); `head` maps the latent to the action.
    pub actor: Mlp,
    pub head: Option<Dense>,
    pub critic: Option<Mlp>,
    pub value_head: Option<Dense>,
    pub log_std: Option<Vec<f32>>,
    pub sac_log_std: Option<Dense>,
    pub obs_dim: usize,
    /// Discrete action count, or 0 for continuous.
    pub n_actions: usize,
    pub act_dim: usize,
    pub env: Option<EnvKind>,
    pub bounds: (f32, f32),
    pub squash: bool,
    pub onnx: Option<Box<crate::graph::Network>>,
    /// SB3 VecNormalize observation statistics: mean, var, clip, epsilon.
    pub norm: Option<(Vec<f64>, Vec<f64>, f64, f64)>,
    pub note: String,
    pub path: PathBuf,
    pub data: Json,
}

fn temp_dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("modeldive-rl-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn data_json(zip: &Zip, blob: &Blob) -> Json {
    zip.find("data").and_then(|e| e.read_all(blob).ok()).and_then(|b| Json::parse(&String::from_utf8_lossy(&b)).ok()).unwrap_or_else(Json::object)
}

/// Whether a file looks like an RL policy (SB3 zip, or a state dict with RL names).
pub fn is_policy_zip(path: &Path) -> bool {
    let Ok(blob) = Blob::open(path) else { return false };
    let Ok(zip) = Zip::open(&blob) else { return false };
    zip.find("policy.pth").is_some() && zip.find("data").is_some()
}

fn activation_from(data: &Json, algo: Algo) -> Act {
    let default = if matches!(algo, Algo::Ppo | Algo::A2c | Algo::CleanRl) { Act::Tanh } else { Act::Relu };
    let Some(kw) = data.get("policy_kwargs") else { return default };
    let text = kw.get("activation_fn").map(|a| {
        let ser = a.get(":serialized:").and_then(Json::as_str).and_then(modeldive_core::datasets::unbase64).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        format!("{ser} {}", a.as_str().unwrap_or(""))
    });
    match text {
        Some(t) if t.contains("LeakyReLU") => Act::LeakyRelu,
        Some(t) if t.contains("ReLU") => Act::Relu,
        Some(t) if t.contains("ELU") => Act::Elu,
        Some(t) if t.contains("Tanh") => Act::Tanh,
        _ => default,
    }
}

fn algo_from(data: &Json, src: &dyn Source) -> Algo {
    let module = data.get("policy_class").and_then(|p| p.get("__module__")).and_then(Json::as_str).unwrap_or("");
    let has = |p: &str| src.tensors().iter().any(|t| t.name.starts_with(p));
    if module.contains(".dqn.") || has("q_net.") {
        Algo::Dqn
    } else if module.contains(".sac.") || has("actor.latent_pi.") {
        Algo::Sac
    } else if module.contains(".td3.") || module.contains(".ddpg.") || has("actor.mu.0.") {
        Algo::Td3
    } else if data.get("n_steps").is_some() && data.get("clip_range").is_none() {
        Algo::A2c
    } else {
        Algo::Ppo
    }
}

impl Policy {
    pub fn open(path: &Path) -> Result<Policy> {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".onnx") {
            return Policy::open_onnx(path);
        }
        if is_policy_zip(path) {
            return Policy::open_sb3(path);
        }
        let src = modeldive_core::open(path)?;
        Policy::from_state_dict(src.as_ref(), Json::object(), Algo::CleanRl, path)
    }

    fn open_sb3(path: &Path) -> Result<Policy> {
        let blob = Blob::open(path)?;
        let zip = Zip::open(&blob)?;
        let data = data_json(&zip, &blob);
        let pth = zip.find("policy.pth").ok_or_else(|| Error::new("This Stable-Baselines3 file has no policy.pth"))?.read_all(&blob)?;
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        // One file per open (two opens of the same policy at once used to rewrite the file under
        // the other's reader), written to a side name and renamed so a reader never sees half.
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = temp_dir().join(format!("{stem}-{}-{n}.pth", pth.len()));
        let part = tmp.with_extension("pth.part");
        struct TempFile(PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                std::fs::remove_file(&self.0).ok();
            }
        }
        if let Err(e) = std::fs::write(&part, &pth).and_then(|_| std::fs::rename(&part, &tmp)) {
            std::fs::remove_file(&part).ok();
            std::fs::remove_file(&tmp).ok();
            return Err(Error::new(format!("Could not unpack policy.pth: {e}")));
        }
        let _cleanup = TempFile(tmp.clone());
        // Changes being tried belong to the zip; its policy is read from a side file.
        let src = modeldive_core::edited::here(modeldive_core::edited::with(None, || modeldive_core::open(&tmp))?)?;
        let algo = algo_from(&data, src.as_ref());
        let mut p = Policy::from_state_dict(src.as_ref(), data, algo, path)?;
        drop(src);
        p.norm = load_vec_normalize(path);
        if p.norm.is_some() {
            p.note = "Observations normalised with the VecNormalize statistics beside the file.".into();
        }
        Ok(p)
    }

    fn open_onnx(path: &Path) -> Result<Policy> {
        let src = modeldive_core::open(path)?;
        let net = crate::graph::Network::from_source(src.as_ref())?;
        let obs_dim = net.inputs.first().and_then(|i| i.dims.last().copied().flatten()).unwrap_or(0);
        let mut p = Policy::empty(Algo::Onnx, path);
        p.obs_dim = obs_dim;
        p.env = EnvKind::from_name(&path.to_string_lossy()).or_else(|| EnvKind::ALL.into_iter().find(|e| e.obs_dim() == obs_dim));
        let probe = run_f32(&net, &vec![0.0; obs_dim.max(1)], &[1, obs_dim.max(1)])?;
        let outs = probe.first().map(|o| o.len()).unwrap_or(1);
        match p.env.and_then(EnvKind::actions) {
            Some(n) if n == outs => p.n_actions = n,
            None if p.env.is_some() => {
                p.act_dim = outs;
                p.bounds = p.env.map(EnvKind::action_bounds).unwrap_or((-1.0, 1.0));
            }
            _ => p.n_actions = outs,
        }
        p.onnx = Some(Box::new(net));
        p.note = "ONNX graph: the first output is read as logits/Q-values (discrete) or the action (continuous).".into();
        Ok(p)
    }

    fn empty(algo: Algo, path: &Path) -> Policy {
        Policy {
            algo,
            act: Act::Tanh,
            actor: Mlp::default(),
            head: None,
            critic: None,
            value_head: None,
            log_std: None,
            sac_log_std: None,
            obs_dim: 0,
            n_actions: 0,
            act_dim: 1,
            env: None,
            bounds: (-1.0, 1.0),
            squash: false,
            onnx: None,
            norm: None,
            note: String::new(),
            path: path.to_path_buf(),
            data: Json::object(),
        }
    }

    pub fn from_state_dict(src: &dyn Source, data: Json, algo: Algo, path: &Path) -> Result<Policy> {
        let has = |n: &str| src.tensors().iter().any(|t| t.name == n);
        let mut p = Policy::empty(algo, path);
        p.act = activation_from(&data, algo);
        match algo {
            Algo::Ppo | Algo::A2c => {
                p.actor = Mlp::load(src, "mlp_extractor.policy_net")?;
                p.critic = Some(Mlp::load(src, "mlp_extractor.value_net")?);
                p.head = Some(Dense::load(src, "action_net")?);
                p.value_head = Dense::load(src, "value_net").ok();
                if has("log_std") {
                    p.log_std = Some(vector(src, "log_std")?);
                }
            }
            Algo::Dqn => {
                p.actor = Mlp::load(src, "q_net.q_net")?;
            }
            Algo::Sac => {
                p.actor = Mlp::load(src, "actor.latent_pi")?;
                p.head = Some(Dense::load(src, "actor.mu")?);
                p.sac_log_std = Dense::load(src, "actor.log_std").ok();
                p.squash = true;
            }
            Algo::Td3 => {
                p.actor = Mlp::load(src, "actor.mu")?;
                p.squash = true;
            }
            Algo::CleanRl | Algo::Onnx => {
                // CleanRL: PPO `actor.N` + `critic.N`, DQN `network.N` / `q_network.N`.
                let prefix = ["actor", "q_network", "network", "policy", "pi", "model"].into_iter().find(|pre| src.tensors().iter().any(|t| t.name.starts_with(&format!("{pre}.0.")))).ok_or_else(|| Error::new("No policy network found (expected SB3 names or CleanRL actor.N / network.N)."))?;
                p.actor = Mlp::load(src, prefix)?;
                if prefix != "actor" {
                    p.act = Act::Relu;
                    p.algo = Algo::CleanRl;
                }
                if src.tensors().iter().any(|t| t.name.starts_with("critic.0.")) {
                    p.critic = Some(Mlp::load(src, "critic")?);
                }
                if has("actor_logstd") {
                    p.log_std = Some(vector(src, "actor_logstd")?);
                }
            }
        }
        let Some(first) = p.actor.layers.first() else { bail!("The policy network has no layers.") };
        p.obs_dim = first.inp;
        let out = p.head.as_ref().map(|h| h.out).unwrap_or_else(|| p.actor.layers.last().map(|l| l.out).unwrap_or(1));
        let continuous = p.log_std.is_some() || matches!(p.algo, Algo::Sac | Algo::Td3);
        if continuous {
            p.act_dim = out;
        } else {
            p.n_actions = out;
        }
        let name = path.to_string_lossy();
        p.env = EnvKind::from_name(&name).filter(|e| e.obs_dim() == p.obs_dim).or_else(|| EnvKind::ALL.into_iter().find(|e| e.obs_dim() == p.obs_dim && e.actions().unwrap_or(0) == p.n_actions));
        p.bounds = match p.env {
            Some(e) if e.actions().is_none() => e.action_bounds(),
            _ => (-1.0, 1.0),
        };
        p.data = data;
        Ok(p)
    }

    pub fn discrete(&self) -> bool {
        self.n_actions > 0
    }

    pub fn describe(&self) -> String {
        let w: Vec<String> = self.actor.widths().iter().map(|w| w.to_string()).collect();
        format!(
            "{} policy · obs {} → {} · {} · {}",
            self.algo.title(),
            self.obs_dim,
            if self.discrete() { format!("{} actions", self.n_actions) } else { format!("{}-d continuous", self.act_dim) },
            if w.is_empty() { "graph".into() } else { format!("MLP {}", w.join("×")) },
            self.env.map(EnvKind::id).unwrap_or("no matching built-in environment")
        )
    }

    fn unscale(&self, a: f32) -> f32 {
        let (lo, hi) = self.bounds;
        lo + 0.5 * (a + 1.0) * (hi - lo)
    }

    /// SB3 `predict(obs, deterministic=True)` plus what the Live view draws.
    pub fn act(&self, obs: &[f32]) -> Result<Decision> {
        if obs.len() != self.obs_dim {
            bail!("The policy expects {} observation values, got {}", self.obs_dim, obs.len());
        }
        let normed: Vec<f32>;
        let obs = match &self.norm {
            Some((mean, var, clip, eps)) if mean.len() >= obs.len() && var.len() >= obs.len() => {
                let lim = clip.abs();
                normed = obs
                    .iter()
                    .enumerate()
                    .map(|(i, &o)| ((o as f64 - mean[i]) / (var[i].max(0.0) + eps.max(1e-12)).sqrt()).clamp(-lim, lim) as f32)
                    .collect();
                &normed[..]
            }
            _ => obs,
        };
        let mut d = Decision::default();
        if let Some(net) = &self.onnx {
            let outs = run_f32(net, obs, &[1, obs.len()])?;
            let o = outs.into_iter().next().unwrap_or_default();
            if self.discrete() {
                d.action = vec![argmax(&o) as f32];
                d.probs = softmax(&o);
            } else {
                d.action = o.iter().map(|v| v.clamp(self.bounds.0, self.bounds.1)).collect();
            }
            return Ok(d);
        }
        let mut trace = Vec::new();
        match self.algo {
            Algo::Dqn => {
                let q = self.actor.run(obs, self.act, false, &mut trace);
                d.action = vec![argmax(&q) as f32];
                d.q = q;
            }
            Algo::Td3 => {
                let mu = self.actor.run(obs, self.act, false, &mut trace);
                d.mean = mu.clone();
                d.action = mu.iter().map(|v| self.unscale(v.tanh())).collect();
            }
            Algo::Sac => {
                let lat = self.actor.run(obs, self.act, true, &mut trace);
                let head = self.head.as_ref().ok_or_else(|| Error::new("SAC actor has no mu"))?;
                let mu = head.forward(&lat);
                if let Some(ls) = &self.sac_log_std {
                    d.std = ls.forward(&lat).iter().map(|v| v.clamp(-20.0, 2.0).exp()).collect();
                }
                d.mean = mu.clone();
                d.action = mu.iter().map(|v| self.unscale(v.tanh())).collect();
            }
            _ => {
                let has_head = self.head.is_some();
                let lat = self.actor.run(obs, self.act, has_head, &mut trace);
                let out = match &self.head {
                    Some(h) => h.forward(&lat),
                    None => lat,
                };
                if self.discrete() {
                    d.action = vec![argmax(&out) as f32];
                    d.probs = softmax(&out);
                } else {
                    d.mean = out.clone();
                    d.std = self.log_std.as_ref().map(|l| l.iter().map(|v| v.exp()).collect()).unwrap_or_default();
                    // SB3 clips (not squashes) PPO/A2C actions to the box.
                    d.action = out.iter().map(|v| v.clamp(self.bounds.0, self.bounds.1)).collect();
                }
                if let Some(c) = &self.critic {
                    let mut t = Vec::new();
                    let has_vh = self.value_head.is_some();
                    let v = c.run(obs, self.act, has_vh, &mut t);
                    d.value = match &self.value_head {
                        Some(h) => h.forward(&v).first().copied(),
                        None => v.first().copied(),
                    };
                }
            }
        }
        d.hidden = trace;
        Ok(d)
    }
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn softmax(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let m = v.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return vec![1.0 / v.len() as f32; v.len()];
    }
    let e: Vec<f32> = v.iter().map(|&x| if x.is_finite() { (x - m).exp() } else { 0.0 }).collect();
    let s: f32 = e.iter().sum();
    if s <= 0.0 || !s.is_finite() {
        return vec![1.0 / v.len() as f32; v.len()];
    }
    e.iter().map(|x| x / s).collect()
}

/// One recorded step of an episode.
#[derive(Clone, Debug)]
pub struct Frame {
    pub obs: Vec<f32>,
    pub state: [f64; 4],
    pub decision: Decision,
    pub reward: f64,
    pub ret: f64,
}

/// Run one episode (TimeLimit applied) from `reset(seed)`.
pub fn episode(policy: &Policy, env: EnvKind, seed: u64) -> Result<Vec<Frame>> {
    let mut e = crate::rl_env::Env::new(env, seed);
    let mut obs = e.obs();
    let mut frames = Vec::new();
    let mut ret = 0.0;
    loop {
        let d = policy.act(&obs)?;
        let state = e.state;
        let out = e.step(d.env_action(policy.discrete()));
        ret += out.reward;
        frames.push(Frame { obs: obs.clone(), state, decision: d, reward: out.reward, ret });
        obs = out.obs;
        if out.terminated || out.truncated {
            break;
        }
    }
    Ok(frames)
}

/// Mean episodic return over `n` episodes seeded `seed, seed+1, …` (SB3 evaluate_policy-style).
pub fn evaluate(policy: &Policy, env: EnvKind, seed: u64, n: usize) -> Result<Vec<f64>> {
    (0..n).map(|i| episode(policy, env, seed + i as u64).map(|f| f.last().map(|f| f.ret).unwrap_or(0.0))).collect()
}

fn run_f32(net: &crate::graph::Network, x: &[f32], shape: &[usize]) -> Result<Vec<Vec<f32>>> {
    let name = net.inputs.first().map(|p| p.name.clone()).ok_or_else(|| Error::new("The graph has no input"))?;
    let out = net.run(vec![(name, crate::graph::Tensor::new(shape.to_vec(), x.to_vec()))], &mut |_| crate::inspect::Flow::Continue)?;
    Ok(net.outputs.iter().filter_map(|o| out.get(&o.name).map(|t| t.data.clone())).collect())
}

/// `vec_normalize.pkl` (or `<stem>.vec_normalize.pkl`) beside an SB3 zip: observation statistics.
fn load_vec_normalize(path: &Path) -> Option<(Vec<f64>, Vec<f64>, f64, f64)> {
    use modeldive_core::codec::npickle;
    use modeldive_core::readers::pickle::{self, lookup};
    let dir = path.parent()?;
    let stem = path.file_stem()?.to_string_lossy().into_owned();
    let file = [dir.join(format!("{stem}.vec_normalize.pkl")), dir.join("vec_normalize.pkl")].into_iter().find(|p| p.is_file())?;
    let field = |v: &pickle::Value, k: &str| lookup(v, k).or_else(|| lookup(&lookup(v, pickle::STATE_KEY)?, k));
    let v = pickle::load(&std::fs::read(file).ok()?).ok()?;
    if field(&v, "norm_obs").is_some_and(|n| matches!(n, pickle::Value::Bool(false))) {
        return None;
    }
    let rms = field(&v, "obs_rms")?;
    let mean = npickle::array(&field(&rms, "mean")?)?.values;
    let var = npickle::array(&field(&rms, "var")?)?.values;
    let clip = field(&v, "clip_obs").and_then(|c| npickle::number(&c)).unwrap_or(10.0);
    let eps = field(&v, "epsilon").and_then(|c| npickle::number(&c)).unwrap_or(1e-8);
    (mean.len() == var.len()).then_some((mean, var, clip, eps))
}
