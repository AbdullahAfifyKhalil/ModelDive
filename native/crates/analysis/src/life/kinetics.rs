//! Enzyme kinetics after Michaelis and Menten: v = Vmax·[S] / (Km + [S]). The rate at the chosen
//! substrate level, the half-speed point, saturation, the time course of substrate turning into
//! product (the same equation integrated with the classical Runge–Kutta method), a competitive
//! and an uncompetitive inhibitor, and the Lineweaver–Burk line with its intercepts. The DNA only
//! names the enzyme's size: kinetic constants cannot be read from a sequence and are the settings.

use super::{mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::{self, Run};
use modeldive_core::obj;

pub struct Kinetics;

const PARAMS: &[Param] = &[
    Param::number("substrate", mark("Substrate (mM)"), "Enzyme kinetics only: how much substrate there is at the start, in mM.", 5.0, 0.1, 50.0),
    Param::number("inhibitor", mark("Inhibitor (mM)"), "Enzyme kinetics only: how much inhibitor is added, in mM (0 = none).", 2.0, 0.0, 20.0),
    Param::number("km", mark("Km (mM)"), "Enzyme kinetics only: the Michaelis constant, the substrate level at which the enzyme works at half its top speed.", 2.0, 0.1, 20.0),
];

/// The top speed of this model's enzyme, in mM per minute (fixed).
pub const VMAX: f64 = 1.0;
/// How tightly the inhibitor binds, in mM (fixed).
pub const KI: f64 = 2.0;
/// How many molecules the picture shows for all substrate and product together.
const MOLECULES: usize = 40;
const SUBSTRATE: [u8; 3] = [100, 170, 250];
const PRODUCT: [u8; 3] = [120, 210, 130];
const INHIBITOR: [u8; 3] = [240, 110, 110];
const GREY: [u8; 3] = [150, 156, 170];

/// The Michaelis–Menten rate.
pub fn rate(s: f64, vmax: f64, km: f64) -> f64 {
    if s <= 0.0 { 0.0 } else { vmax * s / (km + s) }
}

/// What a competitive inhibitor does: (apparent Vmax, apparent Km). It fights for the same site,
/// so Km grows by 1 + [I]/Ki and Vmax stays.
pub fn competitive(vmax: f64, km: f64, i: f64, ki: f64) -> (f64, f64) {
    (vmax, km * (1.0 + i / ki))
}

/// What an uncompetitive inhibitor does: it binds only the enzyme–substrate pair, so both Vmax
/// and Km shrink by 1 + [I]/Ki.
pub fn uncompetitive(vmax: f64, km: f64, i: f64, ki: f64) -> (f64, f64) {
    let a = 1.0 + i / ki;
    (vmax / a, km / a)
}

/// Substrate left after each of `n` equal time steps up to `total`, from d[S]/dt = −v([S]),
/// integrated with the classical fourth-order Runge–Kutta method (20 small steps per time step).
pub fn time_course(s0: f64, vmax: f64, km: f64, total: f64, n: usize) -> Vec<f64> {
    let f = |s: f64| -rate(s, vmax, km);
    let h = total / (n.max(1) * 20) as f64;
    let mut s = s0;
    let mut out = vec![s0];
    for _ in 0..n {
        for _ in 0..20 {
            let k1 = f(s);
            let k2 = f(s + h * k1 / 2.0);
            let k3 = f(s + h * k2 / 2.0);
            let k4 = f(s + h * k3);
            s = (s + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).max(0.0);
        }
        out.push(s);
    }
    out
}

/// How long until 95% of the substrate is used, from the integrated equation
/// Vmax·t = Km·ln(S0/S) + (S0 − S).
pub fn time_to_95(s0: f64, vmax: f64, km: f64) -> f64 {
    (km * 20f64.ln() + 0.95 * s0) / vmax
}

/// The straight line through the points (1/[S], 1/v): (slope, where it crosses the y axis, where
/// it crosses the x axis), by least squares.
pub fn lineweaver_burk(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points.iter().fold((0.0, 0.0), |(a, b), &(s, v)| (a + 1.0 / s, b + 1.0 / v));
    let (mx, my) = (sx / n, sy / n);
    let (num, den) = points.iter().fold((0.0, 0.0), |(a, b), &(s, v)| (a + (1.0 / s - mx) * (1.0 / v - my), b + (1.0 / s - mx).powi(2)));
    let slope = if den > 0.0 { num / den } else { 0.0 };
    let y0 = my - slope * mx;
    (slope, y0, if slope != 0.0 { -y0 / slope } else { 0.0 })
}

struct Scene {
    s0: f64,
    inhibitor: f64,
    spots: Vec<[f32; 4]>,
}

impl Scene {
    fn new(s0: f64, inhibitor: f64) -> Scene {
        let mut rng = Rng::new(41);
        let mut u = || rng.unit() as f32;
        // Each molecule has one place as substrate (left) and one as product (right).
        let spots = (0..MOLECULES + 20).map(|_| [-0.9 + u() * 0.6, -0.5 + u(), 0.3 + u() * 0.35, -0.5 + u()]).collect();
        Scene { s0, inhibitor, spots }
    }

    /// The picture with `s` mM of substrate left; `with_inhibitor` draws the inhibitor too, one molecule of it in the site.
    fn draw(&self, s: f64, with_inhibitor: bool, v: f64) -> Vec<Shape> {
        let p = (self.s0 - s).max(0.0);
        let made = ((p / self.s0) * MOLECULES as f64).round() as usize;
        let mut out = vec![
            Shape::enzyme("enzyme", 0.0, 0.0, 0.2, [200, 170, 240]).label("enzyme").info("The enzyme. Substrate fits into its active site, is changed there, and leaves as product; the enzyme itself is not used up."),
            Shape::text("rate", 0.0, 0.85, format!("v = {v:.3} mM/min")).info("How fast product is made right now, by the Michaelis–Menten equation."),
        ];
        for (i, q) in self.spots.iter().take(MOLECULES).enumerate() {
            out.push(if i < made {
                Shape::dot(format!("m{i}"), q[2], q[3], 0.025, PRODUCT).info(format!("Product. Each dot stands for {:.3} mM.", self.s0 / MOLECULES as f64))
            } else if i == made && s > 0.0 {
                Shape::dot(format!("m{i}"), -0.08, 0.05, 0.025, SUBSTRATE).z(0.12).info("A substrate molecule sitting in the active site.")
            } else {
                Shape::dot(format!("m{i}"), q[0], q[1], 0.025, SUBSTRATE).info(format!("Substrate. Each dot stands for {:.3} mM.", self.s0 / MOLECULES as f64))
            });
        }
        if with_inhibitor {
            let dots = if self.inhibitor > 0.0 { (self.inhibitor.round() as usize).clamp(1, 20) } else { 0 };
            for (i, q) in self.spots.iter().skip(MOLECULES).take(dots).enumerate() {
                out.push(if i == 0 {
                    Shape::dot("i0", 0.08, 0.06, 0.028, INHIBITOR).z(0.14).info("An inhibitor molecule in the active site: while it sits there, no substrate gets in.")
                } else {
                    Shape::dot(format!("i{i}"), -0.25 + (q[0] + 0.9) * 0.9, 0.55 + (q[1] + 0.5) * 0.25, 0.022, INHIBITOR).info("Inhibitor: one dot for each mM, rounded.")
                });
            }
        }
        let bar = |id: &str, x: f32, c: f64, color: [u8; 3], name: &str| {
            let h = (c / self.s0).clamp(0.0, 1.0) as f32 * 0.5;
            Shape::block(id, x, -0.95 + h / 2.0, 0.05, h / 2.0 + 0.004, color).label(format!("{name} {c:.2}")).info(format!("{name}: {c:.3} mM. The bar is as tall as its share of the {:.2} mM at the start.", self.s0))
        };
        out.push(bar("barS", -0.2, s, SUBSTRATE, "[S]"));
        out.push(bar("barP", 0.2, p, PRODUCT, "[P]"));
        out
    }
}

/// The saturation curve with and without the inhibitor, marked at `s`.
fn saturation(km: f64, inhibitor: f64, s0: f64, s: f64) -> Chart {
    let top = (4.0 * km).max(1.2 * s0);
    let (_, kc) = competitive(VMAX, km, inhibitor, KI);
    let curve = |k: f64| (0..=60).map(|i| top * i as f64 / 60.0).map(|x| (x, rate(x, VMAX, k))).collect::<Vec<_>>();
    let mut lines = vec![("no inhibitor".to_string(), SUBSTRATE, curve(km))];
    if inhibitor > 0.0 {
        lines.push(("competitive inhibitor".to_string(), INHIBITOR, curve(kc)));
    }
    Chart { title: "Rate against substrate".into(), x: "[S] (mM)".into(), y: "v (mM/min)".into(), lines, points: vec![(km, VMAX / 2.0, GREY), (s, rate(s, VMAX, km), SUBSTRATE)], mark: Some(s) }
}

impl Process for Kinetics {
    fn key(&self) -> &'static str {
        "kinetics"
    }
    fn name(&self) -> &'static str {
        mark("Enzyme kinetics")
    }
    fn about(&self) -> &'static str {
        mark("How fast an enzyme turns substrate into product: the Michaelis–Menten curve, the time course, and what an inhibitor does to both.")
    }
    fn group(&self) -> Group {
        Group::Cell
    }
    fn example(&self) -> &'static str {
        "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTTCCGATCCTGGTTGAACTGGATGGTGATGTTAACGGTCACAAATTCAGCGTTTAA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let s0 = params.number(self, "substrate").clamp(0.1, 50.0);
        let inh = params.number(self, "inhibitor").clamp(0.0, 20.0);
        let km = params.number(self, "km").clamp(0.1, 20.0);
        let scene = Scene::new(s0, inh);
        let v0 = rate(s0, VMAX, km);
        let mut steps = Vec::new();

        let (_, protein, _) = bio5::translate_orf(dna);
        let aa = protein.chars().count();
        let size = if aa == 0 {
            format!("This DNA ({} letters) is too short to spell a protein; three letters make one amino acid. The kinetics below are shown all the same.", dna.len())
        } else {
            format!("Translated, this DNA gives a chain of {aa} amino acids, about {:.1} kDa at the average of 110 Da each.", aa as f64 * 0.11)
        };
        steps.push(
            step("enzyme", format!("{size} That is all the sequence tells us here: how fast an enzyme works cannot be read from its letters. Km = {km:.2} mM is your setting; Vmax = {VMAX:.1} mM/min and Ki = {KI:.1} mM are fixed in this model."))
                .a(dna)
                .b(protein.clone())
                .nums(vec![aa as f64])
                .sketch(scene.draw(s0, false, v0)),
        );
        steps.push(
            step("binding", format!("Substrate meets the enzyme, sits in the active site, is changed and leaves as product: E + S ⇌ ES → E + P. Out of this comes the Michaelis–Menten equation, v = Vmax·[S] / (Km + [S]). We start with [S] = {s0:.2} mM."))
                .nums(vec![s0])
                .sketch(scene.draw(s0, false, v0))
                .chart(saturation(km, 0.0, s0, s0)),
        );
        steps.push(
            step("rate", format!("At [S] = {s0:.2} mM the rate is {VMAX:.1} × {s0:.2} / ({km:.2} + {s0:.2}) = {v0:.3} mM/min, which is {:.0}% of the top speed.", v0 / VMAX * 100.0))
                .nums(vec![s0, v0])
                .sketch(scene.draw(s0, false, v0))
                .chart(saturation(km, 0.0, s0, s0)),
        );
        let half = rate(km, VMAX, km);
        steps.push(
            step("half", format!("Km is the substrate level at which half the enzyme molecules are busy. Put [S] = Km = {km:.2} mM into the equation and the rate is {half:.3} mM/min, exactly half of Vmax. A small Km means the enzyme is already quick with little substrate."))
                .nums(vec![km, half])
                .sketch(scene.draw(s0, false, half))
                .chart(saturation(km, 0.0, s0, km)),
        );
        let many = rate(10.0 * km, VMAX, km);
        steps.push(
            step("saturation", format!("More substrate helps less and less. At ten times Km ({:.1} mM) the rate is {many:.3} mM/min, {:.1}% of Vmax, and at a hundred times Km it is {:.1}%. Every enzyme molecule is busy: it is saturated, and Vmax is never quite reached.", 10.0 * km, many / VMAX * 100.0, rate(100.0 * km, VMAX, km) / VMAX * 100.0))
                .nums(vec![10.0 * km, many])
                .sketch(scene.draw(s0, false, many))
                .chart(saturation(km, 0.0, s0, (10.0 * km).min((4.0 * km).max(1.2 * s0)))),
        );

        // The time course: the same equation, integrated.
        let total = time_to_95(s0, VMAX, km);
        let course = time_course(s0, VMAX, km, total, 6);
        for (i, &s) in course.iter().enumerate().skip(1) {
            let (t, v) = (total * i as f64 / 6.0, rate(s, VMAX, km));
            let note = match i {
                1 => format!("Now let the reaction run. The equation gives the rate at every moment, and as substrate is used up the rate falls; stepping through time with the Runge–Kutta method, after {t:.2} min [S] = {s:.3} mM and [P] = {:.3} mM. The rate is now {v:.3} mM/min.", s0 - s),
                6 => format!("After {t:.2} min [S] = {s:.3} mM and [P] = {:.3} mM: {:.1}% of the substrate has become product. The exact answer from the integrated equation is 95%. The last part is slow, because little substrate means a low rate ({v:.3} mM/min).", s0 - s, (s0 - s) / s0 * 100.0),
                _ => format!("After {t:.2} min [S] = {s:.3} mM and [P] = {:.3} mM. The rate has fallen to {v:.3} mM/min.", s0 - s),
            };
            let mut c = saturation(km, 0.0, s0, s);
            c.title = "Rate against substrate (the dot slides down as substrate is used)".into();
            steps.push(step("time", note).nums(vec![t, s, s0 - s, v]).sketch(scene.draw(s, false, v)).chart(c));
        }

        // The inhibitors. With none set, show what [I] = Ki would do.
        let i_shown = if inh > 0.0 { inh } else { KI };
        let lead = if inh > 0.0 { format!("Now add {inh:.2} mM of a competitive inhibitor") } else { format!("The inhibitor is set to 0, so nothing is blocked. Had we added {KI:.1} mM (= Ki) of a competitive inhibitor") };
        let (vc, kc) = competitive(VMAX, km, i_shown, KI);
        let v_comp = rate(s0, vc, kc);
        let t_comp = time_to_95(s0, vc, kc);
        steps.push(
            step("competitive", format!("{lead}: a molecule that fits the same site and keeps substrate out. Km looks {:.2} times larger, Km·(1 + [I]/Ki) = {kc:.2} mM, while Vmax stays {vc:.1}: enough substrate still wins the site back. At [S] = {s0:.2} mM the rate drops from {v0:.3} to {v_comp:.3} mM/min, and using 95% of the substrate takes {t_comp:.2} min instead of {total:.2}.", 1.0 + i_shown / KI))
                .nums(vec![kc, v_comp, t_comp])
                .sketch(scene.draw(s0, true, v_comp))
                .chart(saturation(km, i_shown, s0, s0)),
        );
        let (vu, ku) = uncompetitive(VMAX, km, i_shown, KI);
        let v_unc = rate(s0, vu, ku);
        let mut contrast = saturation(km, i_shown, s0, s0);
        let top = (4.0 * km).max(1.2 * s0);
        contrast.lines.push(("uncompetitive inhibitor".into(), [250, 200, 90], (0..=60).map(|i| top * i as f64 / 60.0).map(|x| (x, rate(x, vu, ku))).collect()));
        steps.push(
            step("uncompetitive", format!("For contrast, an uncompetitive inhibitor at the same {i_shown:.2} mM binds only once substrate is already in place and locks it there. Both numbers shrink by the same factor: Vmax to {vu:.3} mM/min and Km to {ku:.3} mM. The rate at [S] = {s0:.2} mM would be {v_unc:.3} mM/min, and no amount of substrate gets it past the lower Vmax."))
                .nums(vec![vu, ku, v_unc])
                .sketch(scene.draw(s0, true, v_unc))
                .chart(contrast),
        );

        // Lineweaver–Burk: 1/v against 1/[S] is a straight line.
        let levels: Vec<f64> = [0.25, 0.5, 1.0, 2.0, 4.0].iter().map(|f| f * km).collect();
        let plain: Vec<(f64, f64)> = levels.iter().map(|&s| (s, rate(s, VMAX, km))).collect();
        let blocked: Vec<(f64, f64)> = levels.iter().map(|&s| (s, rate(s, vc, kc))).collect();
        let (slope, y0, x0) = lineweaver_burk(&plain);
        let (slope_i, y0_i, x0_i) = lineweaver_burk(&blocked);
        let line = |slope: f64, y0: f64, x0: f64| vec![(x0, 0.0), (0.0, y0), (4.0 / km, y0 + slope * 4.0 / km)];
        let lb = Chart {
            title: "Lineweaver–Burk: 1/v against 1/[S]".into(),
            x: "1/[S] (1/mM)".into(),
            y: "1/v (min/mM)".into(),
            lines: vec![("no inhibitor".into(), SUBSTRATE, line(slope, y0, x0)), ("competitive inhibitor".into(), INHIBITOR, line(slope_i, y0_i, x0_i))],
            points: plain.iter().map(|&(s, v)| (1.0 / s, 1.0 / v, SUBSTRATE)).chain(blocked.iter().map(|&(s, v)| (1.0 / s, 1.0 / v, INHIBITOR))).collect(),
            mark: Some(1.0 / s0),
        };
        steps.push(
            step("lineweaver", format!("Turn both sides of the equation upside down and it becomes a straight line: 1/v = (Km/Vmax)·(1/[S]) + 1/Vmax. A line through five computed rates has slope {slope:.3}, crosses the y axis at {y0:.3} (= 1/Vmax) and the x axis at {x0:.3} (= −1/Km). With the competitive inhibitor the line is steeper ({slope_i:.3}) and crosses x at {x0_i:.3}, but meets the y axis at the same {y0_i:.3}: same Vmax, larger Km."))
                .nums(vec![slope, y0, x0, slope_i, y0_i, x0_i])
                .sketch(scene.draw(s0, true, v_comp))
                .chart(lb),
        );
        steps.push(
            step("result", format!("In short: Km = {km:.2} mM and Vmax = {VMAX:.1} mM/min give {v0:.3} mM/min at {s0:.2} mM of substrate and use 95% of it in {total:.2} min. A competitive inhibitor raises Km to {kc:.2} mM; an uncompetitive one lowers Vmax to {vu:.3} mM/min. These are the equations of the textbook, computed; no real enzyme was measured."))
                .nums(vec![v0, total])
                .sketch(scene.draw(course[6], false, rate(course[6], VMAX, km)))
                .chart(saturation(km, i_shown, s0, s0)),
        );

        let out = obj! {
            "protein_length" => aa,
            "substrate_mm" => s0,
            "inhibitor_mm" => inh,
            "km_mm" => km,
            "vmax_mm_per_min" => VMAX,
            "ki_mm" => KI,
            "rate" => v0,
            "minutes_to_95_percent" => total,
            "substrate_over_time" => course.clone(),
            "inhibitor_shown_mm" => i_shown,
            "competitive_km" => kc,
            "competitive_rate" => v_comp,
            "uncompetitive_vmax" => vu,
            "uncompetitive_km" => ku,
            "uncompetitive_rate" => v_unc,
            "lineweaver_slope" => slope,
            "lineweaver_y_intercept" => y0,
            "lineweaver_x_intercept" => x0,
        };
        Run { process: "kinetics".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_speed_at_km_and_saturation() {
        assert_eq!(rate(3.0, 8.0, 3.0), 4.0);
        assert_eq!(rate(0.0, 8.0, 3.0), 0.0);
        // At 9·Km the rate is 9/10 of Vmax.
        assert!((rate(27.0, 8.0, 3.0) - 7.2).abs() < 1e-12);
    }

    #[test]
    fn inhibitors_change_what_the_textbook_says() {
        // Competitive at [I] = Ki: Km doubles, Vmax stays.
        assert_eq!(competitive(1.0, 2.0, KI, KI), (1.0, 4.0));
        assert_eq!(competitive(1.0, 2.0, 0.0, KI), (1.0, 2.0));
        // Uncompetitive at [I] = Ki: both halve, so Vmax/Km is unchanged.
        assert_eq!(uncompetitive(1.0, 2.0, KI, KI), (0.5, 1.0));
        // Lots of substrate beats a competitive inhibitor but not an uncompetitive one.
        let (vc, kc) = competitive(1.0, 2.0, 4.0, 2.0);
        let (vu, ku) = uncompetitive(1.0, 2.0, 4.0, 2.0);
        assert!(rate(1e6, vc, kc) > 0.999 && rate(1e6, vu, ku) < 0.334);
    }

    #[test]
    fn the_time_course_obeys_the_integrated_equation() {
        // Vmax·t = Km·ln(S0/S) + (S0 − S) at every point.
        let (s0, vmax, km) = (5.0, 1.0, 2.0);
        let total = time_to_95(s0, vmax, km);
        let c = time_course(s0, vmax, km, total, 6);
        assert_eq!(c.len(), 7);
        for (i, &s) in c.iter().enumerate().skip(1) {
            let t = total * i as f64 / 6.0;
            assert!((km * (s0 / s).ln() + (s0 - s) - vmax * t).abs() < 1e-6, "step {i}");
        }
        assert!((c[6] - 0.05 * s0).abs() < 1e-6, "{}", c[6]);
        assert!(c.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn lineweaver_burk_gives_back_the_constants() {
        let (vmax, km) = (4.0, 2.5);
        let pts: Vec<(f64, f64)> = [0.5, 1.0, 2.0, 5.0, 10.0].iter().map(|&s| (s, rate(s, vmax, km))).collect();
        let (slope, y0, x0) = lineweaver_burk(&pts);
        assert!((slope - km / vmax).abs() < 1e-9 && (y0 - 1.0 / vmax).abs() < 1e-9 && (x0 + 1.0 / km).abs() < 1e-9);
    }

    #[test]
    fn the_run_reports_the_same_numbers() {
        let mut p = Params::default();
        p.set_number("substrate", 2.0);
        p.set_number("km", 2.0);
        p.set_number("inhibitor", 2.0);
        let r = Kinetics.run(Kinetics.example(), &p);
        assert_eq!(r.out.get("rate").and_then(modeldive_core::Json::as_f64), Some(0.5));
        assert_eq!(r.out.get("competitive_km").and_then(modeldive_core::Json::as_f64), Some(4.0));
        assert_eq!(r.out.get("protein_length").and_then(modeldive_core::Json::as_f64), Some(29.0));
        assert!(r.steps.len() >= 6 && r.steps.len() <= 40);
        // Molecules are conserved in the picture: 40 dots of substrate and product in every step.
        for s in &r.steps {
            assert_eq!(s.sketch.iter().filter(|x| matches!(x, Shape::Dot { id, .. } if id.starts_with('m'))).count(), MOLECULES);
        }
    }
}
