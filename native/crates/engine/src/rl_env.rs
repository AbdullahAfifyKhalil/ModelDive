//! Built-in control environments with Gymnasium's exact dynamics (CartPole-v1, MountainCar-v0,
//! Pendulum-v1, Acrobot-v1) plus a small grid world, and NumPy's `SeedSequence` + `PCG64` so a
//! `reset(seed=s)` starts from the same state Gymnasium does. Everything is f64 like NumPy;
//! observations are rounded to f32 as Gymnasium returns them.

use std::f64::consts::PI;

/// NumPy's `SeedSequence(seed)` → `PCG64` (as `np.random.default_rng(seed)` builds it).
#[derive(Clone, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

fn seed_sequence(seed: u64, n_words: usize) -> Vec<u32> {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_L: u32 = 0xca01_f9dd;
    const MIX_R: u32 = 0x4973_f715;
    let mut entropy = vec![seed as u32];
    if seed >> 32 != 0 {
        entropy.push((seed >> 32) as u32);
    }
    let mut hc = INIT_A;
    let hashmix = |v: u32, hc: &mut u32| {
        let mut v = v ^ *hc;
        *hc = hc.wrapping_mul(MULT_A);
        v = v.wrapping_mul(*hc);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hc);
    }
    for s in 0..4 {
        for d in 0..4 {
            if s != d {
                let h = hashmix(pool[s], &mut hc);
                pool[d] = mix(pool[d], h);
            }
        }
    }
    for &e in entropy.iter().skip(4) {
        for d in 0..4 {
            let h = hashmix(e, &mut hc);
            pool[d] = mix(pool[d], h);
        }
    }
    let mut hb = INIT_B;
    (0..n_words)
        .map(|i| {
            let mut v = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hb);
            v ^ (v >> 16)
        })
        .collect()
}

impl Pcg64 {
    pub fn new(seed: u64) -> Pcg64 {
        let w = seed_sequence(seed, 8);
        let u = |i: usize| (w[2 * i] as u64) | ((w[2 * i + 1] as u64) << 32);
        let s = ((u(0) as u128) << 64) | u(1) as u128;
        let i = ((u(2) as u128) << 64) | u(3) as u128;
        let mut r = Pcg64 { state: 0, inc: (i << 1) | 1 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvKind {
    CartPole,
    MountainCar,
    Pendulum,
    Acrobot,
    GridWorld,
}

impl EnvKind {
    pub const ALL: [EnvKind; 5] = [EnvKind::CartPole, EnvKind::MountainCar, EnvKind::Pendulum, EnvKind::Acrobot, EnvKind::GridWorld];

    pub fn id(self) -> &'static str {
        match self {
            EnvKind::CartPole => "CartPole-v1",
            EnvKind::MountainCar => "MountainCar-v0",
            EnvKind::Pendulum => "Pendulum-v1",
            EnvKind::Acrobot => "Acrobot-v1",
            EnvKind::GridWorld => "GridWorld-5x5",
        }
    }

    pub fn parse(s: &str) -> Option<EnvKind> {
        let l = s.to_ascii_lowercase().replace(['-', '_'], "");
        EnvKind::ALL.into_iter().find(|e| {
            let id = e.id().to_ascii_lowercase().replace(['-', '_'], "");
            l == id || id.starts_with(&l)
        })
    }

    pub fn obs_dim(self) -> usize {
        match self {
            EnvKind::CartPole => 4,
            EnvKind::MountainCar => 2,
            EnvKind::Pendulum => 3,
            EnvKind::Acrobot => 6,
            EnvKind::GridWorld => 2,
        }
    }

    /// Discrete action count, or `None` for a continuous action (Pendulum's torque).
    pub fn actions(self) -> Option<usize> {
        match self {
            EnvKind::CartPole => Some(2),
            EnvKind::MountainCar | EnvKind::Acrobot => Some(3),
            EnvKind::Pendulum => None,
            EnvKind::GridWorld => Some(4),
        }
    }

    /// Continuous action bounds.
    pub fn action_bounds(self) -> (f32, f32) {
        if self == EnvKind::Pendulum {
            (-2.0, 2.0)
        } else {
            (0.0, 0.0)
        }
    }

    /// Gymnasium's TimeLimit for the registered id.
    pub fn max_steps(self) -> usize {
        match self {
            EnvKind::CartPole | EnvKind::Acrobot => 500,
            EnvKind::MountainCar | EnvKind::Pendulum => 200,
            EnvKind::GridWorld => 50,
        }
    }

    pub fn action_names(self) -> &'static [&'static str] {
        match self {
            EnvKind::CartPole => &["push left", "push right"],
            EnvKind::MountainCar => &["left", "none", "right"],
            EnvKind::Acrobot => &["-1 torque", "0", "+1 torque"],
            EnvKind::GridWorld => &["up", "right", "down", "left"],
            EnvKind::Pendulum => &["torque"],
        }
    }

    /// Guess the environment from a file or repo name (`sb3/ppo-CartPole-v1`).
    pub fn from_name(name: &str) -> Option<EnvKind> {
        let l = name.to_ascii_lowercase();
        [("cartpole", EnvKind::CartPole), ("mountaincar", EnvKind::MountainCar), ("pendulum", EnvKind::Pendulum), ("acrobot", EnvKind::Acrobot), ("grid", EnvKind::GridWorld)]
            .into_iter()
            .find(|(k, _)| l.replace(['-', '_'], "").contains(k))
            .map(|(_, e)| e)
    }
}

/// One action: an index for discrete spaces, a value for continuous ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Discrete(usize),
    Continuous(f32),
}

#[derive(Clone, Debug)]
pub struct Env {
    pub kind: EnvKind,
    pub state: [f64; 4],
    pub rng: Pcg64,
    pub steps: usize,
    pub last_torque: f32,
}

#[derive(Clone, Debug)]
pub struct StepOut {
    pub obs: Vec<f32>,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
}

fn wrap(mut x: f64, m: f64, mx: f64) -> f64 {
    let d = mx - m;
    while x > mx {
        x -= d;
    }
    while x < m {
        x += d;
    }
    x
}

fn angle_normalize(x: f64) -> f64 {
    // Python's % is floored.
    let a = x + PI;
    let m = a - (2.0 * PI) * (a / (2.0 * PI)).floor();
    m - PI
}

impl Env {
    pub fn new(kind: EnvKind, seed: u64) -> Env {
        let mut e = Env { kind, state: [0.0; 4], rng: Pcg64::new(seed), steps: 0, last_torque: 0.0 };
        e.reset_inner();
        e
    }

    /// `reset(seed=s)`: new generator.
    pub fn reset_seed(&mut self, seed: u64) -> Vec<f32> {
        self.rng = Pcg64::new(seed);
        self.reset_inner();
        self.obs()
    }

    /// `reset()` without a seed: continue the generator.
    pub fn reset(&mut self) -> Vec<f32> {
        self.reset_inner();
        self.obs()
    }

    fn reset_inner(&mut self) {
        self.steps = 0;
        self.last_torque = 0.0;
        let r = &mut self.rng;
        self.state = match self.kind {
            EnvKind::CartPole => [r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05)],
            EnvKind::MountainCar => [r.uniform(-0.6, -0.4), 0.0, 0.0, 0.0],
            EnvKind::Pendulum => [r.uniform(-PI, PI), r.uniform(-1.0, 1.0), 0.0, 0.0],
            // Acrobot keeps its reset state as float32.
            EnvKind::Acrobot => [0; 4].map(|_| r.uniform(-0.1, 0.1) as f32 as f64),
            EnvKind::GridWorld => [0.0, 0.0, 0.0, 0.0],
        };
    }

    pub fn obs(&self) -> Vec<f32> {
        let s = &self.state;
        match self.kind {
            EnvKind::CartPole => s.iter().map(|&v| v as f32).collect(),
            EnvKind::MountainCar => vec![s[0] as f32, s[1] as f32],
            EnvKind::Pendulum => vec![s[0].cos() as f32, s[0].sin() as f32, s[1] as f32],
            EnvKind::Acrobot => vec![s[0].cos() as f32, s[0].sin() as f32, s[1].cos() as f32, s[1].sin() as f32, s[2] as f32, s[3] as f32],
            EnvKind::GridWorld => vec![s[0] as f32, s[1] as f32],
        }
    }

    /// One step without Gymnasium's TimeLimit (`truncated` is set by the step count).
    pub fn step(&mut self, action: Action) -> StepOut {
        let (reward, terminated) = match self.kind {
            EnvKind::CartPole => self.cartpole(action),
            EnvKind::MountainCar => self.mountain_car(action),
            EnvKind::Pendulum => self.pendulum(action),
            EnvKind::Acrobot => self.acrobot(action),
            EnvKind::GridWorld => self.grid(action),
        };
        self.steps += 1;
        StepOut { obs: self.obs(), reward, terminated, truncated: !terminated && self.steps >= self.kind.max_steps() }
    }

    fn discrete(a: Action) -> usize {
        match a {
            Action::Discrete(i) => i,
            Action::Continuous(v) => v.max(0.0).round() as usize,
        }
    }

    fn cartpole(&mut self, a: Action) -> (f64, bool) {
        let (g, mc, mp, l, fm, tau) = (9.8, 1.0, 0.1, 0.5, 10.0, 0.02);
        let total = mp + mc;
        let pml = mp * l;
        let [x, xd, th, thd] = self.state;
        let force = if Self::discrete(a) == 1 { fm } else { -fm };
        let (c, s) = (th.cos(), th.sin());
        let temp = (force + pml * (thd * thd) * s) / total;
        let thacc = (g * s - c * temp) / (l * (4.0 / 3.0 - mp * (c * c) / total));
        let xacc = temp - pml * thacc * c / total;
        self.state = [x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc];
        let lim = 12.0 * 2.0 * PI / 360.0;
        let [x, _, th, _] = self.state;
        (1.0, !(-2.4..=2.4).contains(&x) || th < -lim || th > lim)
    }

    fn mountain_car(&mut self, a: Action) -> (f64, bool) {
        let [mut p, mut v, ..] = self.state;
        v += (Self::discrete(a) as f64 - 1.0) * 0.001 + (3.0 * p).cos() * (-0.0025);
        v = v.clamp(-0.07, 0.07);
        p += v;
        p = p.clamp(-1.2, 0.6);
        if p == -1.2 && v < 0.0 {
            v = 0.0;
        }
        self.state = [p, v, 0.0, 0.0];
        (-1.0, p >= 0.5 && v >= 0.0)
    }

    fn pendulum(&mut self, a: Action) -> (f64, bool) {
        let u = match a {
            Action::Continuous(v) => v,
            Action::Discrete(i) => i as f32,
        }
        .clamp(-2.0, 2.0);
        self.last_torque = u;
        let [th, thd, ..] = self.state;
        let (g, m, l, dt) = (10.0, 1.0, 1.0, 0.05);
        // NumPy 2 keeps float32 for float32 scalar × Python float.
        let u2 = (u * u) as f64;
        let costs = angle_normalize(th).powi(2) + 0.1 * thd * thd + (0.001f32 * u2 as f32) as f64;
        let torque_term = (3.0f32 / (m as f32 * (l as f32).powi(2)) * u) as f64;
        let newthd = (thd + (3.0 * g / (2.0 * l) * th.sin() + torque_term) * dt).clamp(-8.0, 8.0);
        self.state = [th + newthd * dt, newthd, 0.0, 0.0];
        (-costs, false)
    }

    fn acrobot_dsdt(s: &[f64; 5]) -> [f64; 5] {
        let (m1, m2, l1, lc1, lc2, i1, i2, g) = (1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 9.8);
        let a = s[4];
        let (t1, t2, d1t, d2t) = (s[0], s[1], s[2], s[3]);
        let d1 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * t2.cos()) + i1 + i2;
        let d2 = m2 * (lc2 * lc2 + l1 * lc2 * t2.cos()) + i2;
        let phi2 = m2 * lc2 * g * (t1 + t2 - PI / 2.0).cos();
        let phi1 = -m2 * l1 * lc2 * d2t * d2t * t2.sin() - 2.0 * m2 * l1 * lc2 * d2t * d1t * t2.sin() + (m1 * lc1 + m2 * l1) * g * (t1 - PI / 2.0).cos() + phi2;
        let dd2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * d1t * d1t * t2.sin() - phi2) / (m2 * lc2 * lc2 + i2 - d2 * d2 / d1);
        let dd1 = -(d2 * dd2 + phi1) / d1;
        [d1t, d2t, dd1, dd2, 0.0]
    }

    fn acrobot(&mut self, a: Action) -> (f64, bool) {
        let torque = [-1.0, 0.0, 1.0][Self::discrete(a).min(2)];
        let y0 = [self.state[0], self.state[1], self.state[2], self.state[3], torque];
        let dt = 0.2;
        let add = |y: &[f64; 5], k: &[f64; 5], h: f64| -> [f64; 5] { std::array::from_fn(|i| y[i] + h * k[i]) };
        let k1 = Self::acrobot_dsdt(&y0);
        let k2 = Self::acrobot_dsdt(&add(&y0, &k1, dt / 2.0));
        let k3 = Self::acrobot_dsdt(&add(&y0, &k2, dt / 2.0));
        let k4 = Self::acrobot_dsdt(&add(&y0, &k3, dt));
        let ns: [f64; 4] = std::array::from_fn(|i| y0[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        self.state = [wrap(ns[0], -PI, PI), wrap(ns[1], -PI, PI), ns[2].clamp(-4.0 * PI, 4.0 * PI), ns[3].clamp(-9.0 * PI, 9.0 * PI)];
        let s = self.state;
        let term = -s[0].cos() - (s[1] + s[0]).cos() > 1.0;
        (if term { 0.0 } else { -1.0 }, term)
    }

    /// 5×5 grid, start (0,0), goal (4,4), walls at (1,1),(2,3),(3,1); reward +1 at the goal, −0.01 per step.
    fn grid(&mut self, a: Action) -> (f64, bool) {
        let (x, y) = (self.state[0] as i32, self.state[1] as i32);
        let (dx, dy) = [(0, -1), (1, 0), (0, 1), (-1, 0)][Self::discrete(a).min(3)];
        let (nx, ny) = (x + dx, y + dy);
        if (0..5).contains(&nx) && (0..5).contains(&ny) && !GRID_WALLS.contains(&(nx, ny)) {
            self.state[0] = nx as f64;
            self.state[1] = ny as f64;
        }
        let goal = self.state[0] == 4.0 && self.state[1] == 4.0;
        (if goal { 1.0 } else { -0.01 }, goal)
    }
}

pub const GRID_WALLS: [(i32, i32); 3] = [(1, 1), (2, 3), (3, 1)];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg64_matches_numpy_default_rng() {
        // np.random.default_rng(42).random(), default_rng(0).random()
        assert_eq!(Pcg64::new(42).next_f64(), 0.7739560485559633);
        assert_eq!(Pcg64::new(0).next_f64(), 0.6369616873214543);
    }
}
