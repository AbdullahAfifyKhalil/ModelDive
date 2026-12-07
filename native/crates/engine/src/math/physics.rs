//! Physics-informed models and analytical baselines built and run locally (no downloads):
//! - A **trained PINN** (multi-unit tanh MLP optimized via Adam) for the 1-D heat equation.
//! - An **analytical FNO spectral heat baseline** (fixed exact semigroup multipliers `R_k = exp(-α (2πk)² Δt)`, `W = 0`, `σ = id` — not a trained neural operator).
//! - A **closed-form quadratic Hamiltonian baseline** (`H = ½ zᵀ A z`, `A` solved by OLS on true spring derivatives — not a multi-layer neural network).
//!
//! Each has its governing equation, its live residual or conserved quantity, and a reference solution to compare with.

use super::{Block, Derivation, EqB, Family, Paradigm};

/// Diffusivity of the heat fixtures.
pub const ALPHA: f64 = 0.1;

/// u(x,t) = Σ_j a_j tanh(w_j x + v_j t + b_j) + c, with its exact derivatives.
#[derive(Debug, Clone)]
pub struct Pinn {
    /// [a, w, v, b] per unit, then c.
    pub p: Vec<f64>,
    pub units: usize,
    /// Loss after each logged step (every 50).
    pub losses: Vec<f64>,
}

impl Pinn {
    fn unit(&self, j: usize) -> (f64, f64, f64, f64) {
        (self.p[4 * j], self.p[4 * j + 1], self.p[4 * j + 2], self.p[4 * j + 3])
    }
    /// (u, u_t, u_x, u_xx).
    pub fn eval(&self, x: f64, t: f64) -> (f64, f64, f64, f64) {
        eval(&self.p, self.units, x, t)
    }
    /// The PDE residual r = u_t − α u_xx.
    pub fn residual(&self, x: f64, t: f64) -> f64 {
        let (_, ut, _, uxx) = self.eval(x, t);
        ut - ALPHA * uxx
    }
    pub fn param(&self, j: usize) -> [f64; 4] {
        let (a, w, v, b) = self.unit(j);
        [a, w, v, b]
    }
}

fn eval(p: &[f64], units: usize, x: f64, t: f64) -> (f64, f64, f64, f64) {
    let mut out = (p[4 * units], 0.0, 0.0, 0.0);
    for j in 0..units {
        let (a, w, v, b) = (p[4 * j], p[4 * j + 1], p[4 * j + 2], p[4 * j + 3]);
        let s = (w * x + v * t + b).tanh();
        let d1 = 1.0 - s * s;
        let d2 = -2.0 * s * d1;
        out.0 += a * s;
        out.1 += a * v * d1;
        out.2 += a * w * d1;
        out.3 += a * w * w * d2;
    }
    out
}

/// The exact solution the PINN should learn: u₀ = sin(πx) on [0, 1], zero at both ends.
pub fn heat_exact(x: f64, t: f64) -> f64 {
    (-ALPHA * std::f64::consts::PI.powi(2) * t).exp() * (std::f64::consts::PI * x).sin()
}

fn pinn_loss(p: &[f64], units: usize) -> (f64, f64, f64, f64) {
    let (mut pde, mut ic, mut bc) = (0.0, 0.0, 0.0);
    let n = 12;
    for i in 0..n {
        for k in 0..n {
            let (x, t) = ((i as f64 + 0.5) / n as f64, (k as f64 + 0.5) / n as f64);
            let (_, ut, _, uxx) = eval(p, units, x, t);
            pde += (ut - ALPHA * uxx).powi(2);
        }
        let x = (i as f64 + 0.5) / n as f64;
        ic += (eval(p, units, x, 0.0).0 - heat_exact(x, 0.0)).powi(2);
        let t = i as f64 / n as f64;
        bc += eval(p, units, 0.0, t).0.powi(2) + eval(p, units, 1.0, t).0.powi(2);
    }
    let (pde, ic, bc) = (pde / (n * n) as f64, ic / n as f64, bc / (2 * n) as f64);
    (pde + 10.0 * ic + 10.0 * bc, pde, ic, bc)
}

/// Train the PINN with Adam (gradients by central differences on its parameters).
pub fn train_pinn(units: usize, steps: usize) -> Pinn {
    let mut rng = crate::train::params::Rng::new(11);
    let mut p: Vec<f64> = (0..4 * units).map(|_| rng.normal() as f64 * 1.5).collect();
    p.push(0.0);
    let (mut m, mut v) = (vec![0.0; p.len()], vec![0.0; p.len()]);
    let (lr, b1, b2, eps) = (0.02, 0.9, 0.999, 1e-8);
    let mut losses = Vec::new();
    for s in 1..=steps {
        let mut g = vec![0.0; p.len()];
        for i in 0..p.len() {
            let h = 1e-5;
            let old = p[i];
            p[i] = old + h;
            let up = pinn_loss(&p, units).0;
            p[i] = old - h;
            let dn = pinn_loss(&p, units).0;
            p[i] = old;
            g[i] = (up - dn) / (2.0 * h);
        }
        for i in 0..p.len() {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let (mh, vh) = (m[i] / (1.0 - b1.powi(s as i32)), v[i] / (1.0 - b2.powi(s as i32)));
            p[i] -= lr * mh / (vh.sqrt() + eps);
        }
        if s % 50 == 0 || s == 1 {
            losses.push(pinn_loss(&p, units).0);
        }
    }
    Pinn { p, units, losses }
}

/// (total, pde, initial, boundary) loss terms.
pub fn pinn_terms(p: &Pinn) -> (f64, f64, f64, f64) {
    pinn_loss(&p.p, p.units)
}

/// Discrete Fourier transform of a real signal: (re, im) for modes 0..n.
pub fn dft(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    (0..n)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                re += v * a.cos();
                im += v * a.sin();
            }
            (re, im)
        })
        .collect()
}

pub fn idft(f: &[(f64, f64)]) -> Vec<f64> {
    let n = f.len();
    (0..n)
        .map(|j| {
            f.iter().enumerate().map(|(k, (re, im))| {
                let a = 2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                re * a.cos() - im * a.sin()
            }).sum::<f64>() / n as f64
        })
        .collect()
}

/// A 1-D Fourier layer v' = σ(W v + F⁻¹(R_k · F v)) keeping `modes` modes; here W = 0, σ = id
/// and R_k = exp(−α (2πk/L)² Δt), which makes it the exact heat propagator on a periodic domain.
#[derive(Debug, Clone)]
pub struct Fno {
    pub n: usize,
    pub modes: usize,
    pub dt: f64,
    pub r: Vec<f64>,
}

impl Fno {
    pub fn heat(n: usize, modes: usize, dt: f64) -> Fno {
        let r = (0..modes).map(|k| (-ALPHA * (2.0 * std::f64::consts::PI * k as f64).powi(2) * dt).exp()).collect();
        Fno { n, modes, dt, r }
    }
    pub fn step(&self, v: &[f64]) -> Vec<f64> {
        let f = dft(v);
        let n = f.len();
        let mut g = vec![(0.0, 0.0); n];
        for k in 0..self.modes.min(n / 2 + 1) {
            g[k] = (f[k].0 * self.r[k], f[k].1 * self.r[k]);
            if k > 0 {
                g[n - k] = (f[n - k].0 * self.r[k], f[n - k].1 * self.r[k]);
            }
        }
        idft(&g)
    }
}

/// Initial condition on the periodic grid and its exact solution: sin(2πx) + ½ sin(6πx).
pub fn fno_exact(x: f64, t: f64) -> f64 {
    let pi = std::f64::consts::PI;
    (-ALPHA * (2.0 * pi).powi(2) * t).exp() * (2.0 * pi * x).sin() + 0.5 * (-ALPHA * (6.0 * pi).powi(2) * t).exp() * (6.0 * pi * x).sin()
}

/// Roll the FNO out `steps` times on an `n`-point grid; returns the max error against the exact
/// solution after each step, and the mass Σu (conserved by the heat equation).
pub fn fno_rollout(f: &Fno, steps: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let xs: Vec<f64> = (0..f.n).map(|j| j as f64 / f.n as f64).collect();
    let mut u: Vec<f64> = xs.iter().map(|&x| fno_exact(x, 0.0) + 0.2).collect();
    let (mut errs, mut mass) = (Vec::new(), vec![u.iter().sum::<f64>() / f.n as f64]);
    for s in 1..=steps {
        u = f.step(&u);
        let t = s as f64 * f.dt;
        errs.push(xs.iter().zip(&u).map(|(&x, v)| (v - fno_exact(x, t) - 0.2).abs()).fold(0.0, f64::max));
        mass.push(u.iter().sum::<f64>() / f.n as f64);
    }
    (errs, mass, u)
}

/// H(q, p) = ½ zᵀ A z, z = (q, p), with A fitted from observed derivatives of a spring
/// (mass m, stiffness k) by least squares on Hamilton's equations q̇ = ∂H/∂p, ṗ = −∂H/∂q.
#[derive(Debug, Clone)]
pub struct Hnn {
    /// [a_qq, a_qp, a_pp].
    pub a: [f64; 3],
    pub mass: f64,
    pub k: f64,
}

impl Hnn {
    pub fn fit(mass: f64, k: f64) -> Hnn {
        // Observations from the true flow: q̇ = p/m, ṗ = −k q. ∂H/∂p = a_qp q + a_pp p; ∂H/∂q = a_qq q + a_qp p.
        let mut rng = crate::train::params::Rng::new(3);
        let (mut s_qq, mut s_pp, mut s_qp, mut r1q, mut r1p, mut r2q, mut r2p) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for _ in 0..64 {
            let (q, p) = (rng.normal() as f64, rng.normal() as f64);
            let (qd, pd) = (p / mass, -k * q);
            s_qq += q * q;
            s_pp += p * p;
            s_qp += q * p;
            r1q += q * qd;
            r1p += p * qd;
            r2q += q * -pd;
            r2p += p * -pd;
        }
        // Solve [s_qq s_qp; s_qp s_pp] [x; y] = r for q̇ (gives a_qp, a_pp) and for −ṗ (a_qq, a_qp').
        let det = s_qq * s_pp - s_qp * s_qp;
        let solve = |rq: f64, rp: f64| ((s_pp * rq - s_qp * rp) / det, (s_qq * rp - s_qp * rq) / det);
        let (qp1, pp) = solve(r1q, r1p);
        let (qq, qp2) = solve(r2q, r2p);
        Hnn { a: [qq, 0.5 * (qp1 + qp2), pp], mass, k }
    }
    pub fn h(&self, q: f64, p: f64) -> f64 {
        0.5 * (self.a[0] * q * q + 2.0 * self.a[1] * q * p + self.a[2] * p * p)
    }
    pub fn grad(&self, q: f64, p: f64) -> (f64, f64) {
        (self.a[0] * q + self.a[1] * p, self.a[1] * q + self.a[2] * p)
    }
    /// Roll out with leapfrog (symplectic) and explicit Euler; returns the energy (true H) per step
    /// for each, and the leapfrog trajectory.
    pub fn rollout(&self, q0: f64, p0: f64, dt: f64, steps: usize) -> (Vec<f64>, Vec<f64>, Vec<(f64, f64)>) {
        let energy = |q: f64, p: f64| p * p / (2.0 * self.mass) + 0.5 * self.k * q * q;
        let (mut q, mut p) = (q0, p0);
        let (mut eq, mut ep) = (q0, p0);
        let (mut lf, mut eu, mut traj) = (vec![energy(q, p)], vec![energy(eq, ep)], vec![(q, p)]);
        for _ in 0..steps {
            p -= 0.5 * dt * self.grad(q, p).0;
            q += dt * self.grad(q, p).1;
            p -= 0.5 * dt * self.grad(q, p).0;
            let (gq, gp) = self.grad(eq, ep);
            eq += dt * gp;
            ep -= dt * gq;
            lf.push(energy(q, p));
            eu.push(energy(eq, ep));
            traj.push((q, p));
        }
        (lf, eu, traj)
    }
}

/// The physics fixtures' equations.
pub fn derive() -> Derivation {
    let pinn = vec![
        EqB::new("heat", "Heat equation (governing PDE)", format!("\\frac{{\\partial u}}{{\\partial t}} = \\sym{{alpha}}{{\\alpha}} \\frac{{\\partial^2 u}}{{\\partial x^2}},\\quad x \\in [0,1],\\ u(0,t)=u(1,t)=0,\\ u(x,0)=\\sin(\\pi x),\\ \\alpha={ALPHA}"), Paradigm::Thermo)
            .sym("alpha", "\\alpha", None, "thermal diffusivity (m²/s)", Paradigm::Thermo)
            .paper("Raissi, Perdikaris & Karniadakis 2019, Physics-informed neural networks", "https://doi.org/10.1016/j.jcp.2018.10.045")
            .levels("Heat flows from hot to cold; the curve flattens over time.".into(), "Fourier's law q = −k∂u/∂x plus conservation of energy gives a diffusion equation; units: [α] = L²/T.".into(), "The solution is a sum of modes e^{−απ²n²t} sin(nπx); high modes decay fastest (parabolic smoothing).".into())
            .code("crates/engine/src/math/physics.rs heat_exact").done(),
        EqB::new("pinn_loss", "PINN loss", "\\mathcal{L}(\\theta) = \\frac{1}{N_r}\\sum \\left(\\partial_t u_\\theta - \\alpha\\,\\partial_{xx} u_\\theta\\right)^2 + \\lambda_0 \\sum (u_\\theta(x,0)-u_0)^2 + \\lambda_b \\sum u_\\theta(\\{0,1\\},t)^2".into(), Paradigm::Calculus)
            .sym("theta", "\\theta", None, "the network's weights (a, w, v, b per tanh unit)", Paradigm::Calculus)
            .paper("Raissi et al. 2019", "https://doi.org/10.1016/j.jcp.2018.10.045")
            .levels("The network is punished wherever it breaks the heat law, the starting curve or the cold ends.".into(), "Derivatives of the network are exact: ∂_t u = Σ a v (1−s²), ∂_xx u = Σ a w² (−2s(1−s²)).".into(), "Minimising the residual norm is a least-squares collocation method; λ weights trade PDE vs boundary fidelity.".into())
            .code("crates/engine/src/math/physics.rs pinn_loss").done(),
    ];
    let fno = vec![EqB::new("fno", "Fourier operator layer (analytical spectral heat baseline)", "v' = \\sigma\\left(W v + \\mathcal{F}^{-1}\\left(\\sym{R}{R_k} \\cdot \\mathcal{F}v\\right)\\right),\\quad R_k = e^{-\\alpha (2\\pi k)^2 \\Delta t}".into(), Paradigm::Signal)
        .sym("R", "R_k", None, "analytical heat-semigroup multipliers (fixed closed-form baseline, not gradient-trained)", Paradigm::Signal)
        .paper("Li et al. 2020, Fourier Neural Operator", "https://arxiv.org/abs/2010.08895")
        .levels("The signal is split into waves, each wave is scaled by the exact analytical decay factor, and they are added back.".into(), "This analytical baseline sets W = 0, σ = id, and fixes R_k to the exact heat propagator rather than training neural weights.".into(), "With R_k = e^{−α(2πk)²Δt}, W = 0, σ = id, the layer is the exact semigroup of the heat equation: a spectral solver baseline. Mass (mode 0) is conserved since R_0 = 1.".into())
        .code("crates/engine/src/math/physics.rs Fno::step").done()];
    let hnn = vec![EqB::new("hamilton", "Hamiltonian quadratic baseline (closed-form OLS fit)", "\\dot q = \\frac{\\partial H}{\\partial p},\\quad \\dot p = -\\frac{\\partial H}{\\partial q},\\quad H = \\tfrac{1}{2} z^{\\top} \\sym{A}{A} z".into(), Paradigm::Mechanics)
        .sym("A", "A", None, "2×2 quadratic form fitted by closed-form least squares (analytical baseline, not an MLP)", Paradigm::Mechanics)
        .paper("Greydanus, Dzamba & Yosinski 2019, Hamiltonian Neural Networks", "https://arxiv.org/abs/1906.01563")
        .levels("A quadratic energy H = ½ zᵀ A z is fitted directly by least squares; motion follows its slopes, so energy stays bounded.".into(), "This analytical baseline fits a 2×2 symmetric matrix A via closed-form OLS on Hamilton's equations (rather than training a multi-layer MLP) to demonstrate symplectic vs Euler integration.".into(), "Noether: time-translation symmetry of H ⇔ energy conservation. Symplectic maps preserve phase-space volume (Liouville).".into())
        .code("crates/engine/src/math/physics.rs Hnn").done()];
    Derivation { family: Family::Physics, title: "Physics fixtures: trained PINN (heat) + analytical FNO & quadratic HNN baselines".into(), facts: vec![("alpha".into(), format!("{ALPHA}"))], blocks: vec![Block { index: None, title: "PINN (trained)".into(), eqs: pinn }, Block { index: None, title: "FNO (analytical baseline)".into(), eqs: fno }, Block { index: None, title: "HNN (quadratic OLS baseline)".into(), eqs: hnn }] }
}
