//! Equations of algorithms whose run records its result in one go: modular arithmetic, puzzles
//! with a closed form, and the first formulas of option pricing.

use modeldive_analysis::algo::Frame;

use super::algos::Now;
use super::algos_own::small;
use super::ex::{self, at, n, Ex};
use super::Stage;
use crate::lang::{tr, trf};

/// The remainder, never negative.
fn rest(a: Ex, m: Ex) -> Ex {
    ex::fun("\\operatorname{rest}", |v| v[0].rem_euclid(v[1]), vec![a, m])
}

/// base^exponent mod m by squaring, exact for the sizes the algorithms take (m below 2^26).
fn power(v: &[f64]) -> f64 {
    let (mut b, mut e, m, mut r) = (v[0].rem_euclid(v[2]), v[1] as u64, v[2], 1.0f64);
    while e > 0 {
        if e & 1 == 1 {
            r = (r * b) % m;
        }
        b = (b * b) % m;
        e >>= 1;
    }
    r % m
}

fn powmod(b: Ex, e: Ex, m: Ex) -> Ex {
    ex::fun("\\operatorname{powmod}", power, vec![b, e, m])
}

/// A cell of the step's table, by its row's place.
fn cell(now: &Now, k: usize) -> Option<f64> {
    match &now.step.frame {
        Frame::Table { rows, .. } => rows.get(k)?.1.trim().parse().ok(),
        _ => None,
    }
}

pub(super) fn stages(now: &Now) -> Vec<Stage> {
    let made = match now.x.id.as_str() {
        "rsa-toy" => rsa(now),
        "diffie-hellman-toy" => exchange(now),
        "elgamal-toy" => elgamal(now),
        "mod-inverse" => inverse(now),
        "crt" => remainders(now),
        "josephus" => circle(now),
        "luhn" => luhn(now),
        "tower-of-hanoi" => hanoi(now),
        "option-greeks" => greeks(now),
        _ => None,
    };
    made.unwrap_or_default()
}

fn rsa(now: &Now) -> Option<Vec<Stage>> {
    let (p, q, e) = (now.input.p("p", 61.0).trunc(), now.input.p("q", 53.0).trunc(), now.input.p("e", 17.0).trunc());
    let [nn, phi, _, d, m, c, back] = std::array::from_fn(|k| cell(now, k).unwrap_or(f64::NAN));
    if !(nn < 67108864.0) {
        return None;
    }
    Some(vec![
        small(now, "own-modulus", tr("Multiply two secret primes"), tr("The product is public. Finding the two primes again is the hard part, and the whole safety of the method."), "n = p\\, q", "numbers", vec![("p", tr("the first prime"), p), ("q", tr("the second prime"), q)], ("n", tr("the public number"), nn), ex::mul(vec![at("p", p, 0, 0), at("q", q, 1, 0)])),
        small(now, "own-key", tr("Two keys that undo each other"), tr("The secret key is chosen so that both keys multiplied leave a remainder of 1."), "1 = e\\, d \\bmod \\varphi", "numbers", vec![("e", tr("the public key"), e), ("d", tr("the secret key"), d), ("\\varphi", tr("one less than each prime, multiplied"), phi)], ("r", tr("the remainder"), 1.0), rest(ex::mul(vec![at("e", e, 0, 0), at("d", d, 1, 0)]), at("\\varphi", phi, 2, 0))),
        small(now, "own-lock", tr("Lock the message"), tr("Raise the message to the public key and keep only the remainder. Anyone can do this."), "c = m^e \\bmod n", "functions-graphs", vec![("m", tr("the message as a number"), m), ("e", tr("the public key"), e), ("n", tr("the public number"), nn)], ("c", tr("the locked message"), c), powmod(at("m", m, 0, 0), at("e", e, 1, 0), at("n", nn, 2, 0))),
        small(now, "own-open", tr("Open it again"), tr("Raising the locked message to the secret key brings the message back."), "m = c^d \\bmod n", "functions-graphs", vec![("c", tr("the locked message"), c), ("d", tr("the secret key"), d), ("n", tr("the public number"), nn)], ("m", tr("the message again"), back), powmod(at("c", c, 0, 0), at("d", d, 1, 0), at("n", nn, 2, 0))),
    ])
}

fn exchange(now: &Now) -> Option<Vec<Stage>> {
    let [p, g, a, b] = [("p", 23.0), ("g", 5.0), ("a", 6.0), ("b", 15.0)].map(|(k, d)| now.input.p(k, d).trunc());
    let [pa, pb, sa, sb] = std::array::from_fn(|k| cell(now, k).unwrap_or(f64::NAN));
    if !(p < 67108864.0) {
        return None;
    }
    let step = |id: &str, title: String, plain: String, f: &str, base: (&'static str, String, f64), key: (&'static str, String, f64), out: (&'static str, String, f64)| {
        let e = powmod(at(base.0, base.2, 0, 0), at(key.0, key.2, 1, 0), at("p", p, 2, 0));
        small(now, id, title, plain, f, "functions-graphs", vec![base, key, ("p", tr("the public prime"), p)], out, e)
    };
    let (sent, same) = (tr("Everyone may see this number. Working back from it to the secret takes far too long for large primes."), tr("Each side raises what it received to its own secret. Both arrive at the same number, which was never sent."));
    Some(vec![
        step("own-send-a", tr("The first side hides its secret"), sent.clone(), "A = g^a \\bmod p", ("g", tr("the public base"), g), ("a", tr("the first secret"), a), ("A", tr("what is sent"), pa)),
        step("own-send-b", tr("The second side hides its secret"), sent, "B = g^b \\bmod p", ("g", tr("the public base"), g), ("b", tr("the second secret"), b), ("B", tr("what is sent"), pb)),
        step("own-key-a", tr("The first side makes the key"), same.clone(), "K = B^a \\bmod p", ("B", tr("what was received"), pb), ("a", tr("the first secret"), a), ("K", tr("the shared key"), sa)),
        step("own-key-b", tr("The second side makes the same key"), same, "K = A^b \\bmod p", ("A", tr("what was received"), pa), ("b", tr("the second secret"), b), ("K", tr("the shared key"), sb)),
    ])
}

fn elgamal(now: &Now) -> Option<Vec<Stage>> {
    let (p, g, x, k) = (now.input.p("p", 467.0).trunc(), now.input.p("g", 2.0).trunc(), now.input.p("x", 127.0).trunc(), now.input.p("k", 213.0).trunc());
    let (y, c1) = (cell(now, 0)?, cell(now, 1)?);
    if !(p < 67108864.0) {
        return None;
    }
    let prime = || ("p", tr("the public prime"), p);
    Some(vec![
        small(now, "own-public", tr("The public key"), tr("Raise the public base to the secret key and keep only the remainder."), "y = g^x \\bmod p", "functions-graphs", vec![("g", tr("the public base"), g), ("x", tr("the secret key"), x), prime()], ("y", tr("the public key"), y), powmod(at("g", g, 0, 0), at("x", x, 1, 0), at("p", p, 2, 0))),
        small(now, "own-hint", tr("A hint that goes with the message"), tr("For every message a fresh random number is hidden the same way."), "c_1 = g^k \\bmod p", "functions-graphs", vec![("g", tr("the public base"), g), ("k", tr("the random number"), k), prime()], ("c_1", tr("the first half of what is sent"), c1), powmod(at("g", g, 0, 0), at("k", k, 1, 0), at("p", p, 2, 0))),
    ])
}

fn inverse(now: &Now) -> Option<Vec<Stage>> {
    let (a, m) = (now.input.p("a", 3.0).trunc(), now.input.p("m", 11.0).trunc());
    if !(1.0..=1e6).contains(&m) {
        return None;
    }
    let x = (1..=m as u64).map(|x| x as f64).find(|x| (a * x).rem_euclid(m) == 1.0)?;
    Some(vec![small(now, "own-inverse", tr("The number that undoes a multiplication"), tr("Multiply the two and divide by the modulus: 1 is left over. So multiplying by one undoes multiplying by the other."), "1 = a\\, x \\bmod m", "numbers", vec![("a", tr("the number"), a), ("x", tr("its inverse"), x), ("m", tr("the modulus"), m)], ("r", tr("the remainder"), 1.0), rest(ex::mul(vec![at("a", a, 0, 0), at("x", x, 1, 0)]), at("m", m, 2, 0)))])
}

fn remainders(now: &Now) -> Option<Vec<Stage>> {
    let x = cell(now, 0)?;
    let v = if now.input.nums.len() >= 2 { now.input.nums.iter().map(|x| x.trunc()).collect() } else { vec![2.0, 3.0, 3.0, 5.0, 2.0, 7.0] };
    // The conditions met so far: one more with every step.
    Some(v.chunks(2).filter(|p| p.len() == 2 && p[1] > 0.0).take((now.k + 1).min(4)).enumerate().map(|(i, p)| {
        small(now, &format!("own-rest{i}"), trf("Divided by {}, what is left over?", &[&p[1]]), tr("The number found so far leaves the wanted remainder for every condition used up to this step."), "r = x \\bmod m", "numbers", vec![("x", tr("the number found so far"), x), ("m", tr("this condition's divisor"), p[1])], ("r", tr("the remainder that was asked for"), p[0].rem_euclid(p[1])), rest(at("x", x, 0, 0), at("m", p[1], 1, 0)))
    }).collect())
}

fn circle(now: &Now) -> Option<Vec<Stage>> {
    let (m, k, r) = (now.input.p("n", 7.0).trunc(), now.input.p("k", 3.0).trunc().max(1.0), cell(now, 0)?);
    if !(2.0..=1e6).contains(&m) {
        return None;
    }
    let before = (2..m as u64).fold(0.0, |r, m| (r + k) % m as f64);
    Some(vec![small(now, "own-circle", tr("From a circle of one fewer"), tr("Solve the circle with one person fewer, then turn its answer on by the count. Starting from one person, this climbs up to the full circle."), "s_n = (s_{n-1} + k) \\bmod n", "recurrence", vec![("s", trf("the survivor's place among {}", &[&(m - 1.0)]), before), ("k", tr("the count"), k), ("n", tr("people in the circle"), m)], ("s_n", tr("the survivor's place, counted from 0"), r), rest(ex::add(vec![at("s", before, 0, 0), at("k", k, 1, 0)]), at("n", m, 2, 0)))])
}

fn luhn(now: &Now) -> Option<Vec<Stage>> {
    let d: Vec<f64> = now.input.text.chars().filter_map(|c| c.to_digit(10)).map(f64::from).collect();
    let v: Vec<f64> = d.iter().rev().enumerate().map(|(k, d)| if k % 2 == 1 { if d * 2.0 > 9.0 { d * 2.0 - 9.0 } else { d * 2.0 } } else { *d }).collect();
    let s: f64 = v.iter().sum();
    let last = *d.last()?;
    Some(vec![small(now, "own-check", if s % 10.0 == 0.0 { tr("The number passes") } else { tr("The number has a mistake") }, tr("From the right, every second digit is doubled, and 9 is taken off if that is above 9. The sum of all must end in 0. The last digit is chosen for that."), "r = (s + d) \\bmod 10", "numbers", vec![("s", tr("the sum of all but the last digit"), s - last), ("d", tr("the last digit"), last)], ("r", tr("0 when the number is right"), s % 10.0), rest(ex::add(vec![at("s", s - last, 0, 0), at("d", last, 1, 0)]), n(10.0)))])
}

fn hanoi(now: &Now) -> Option<Vec<Stage>> {
    let k = now.input.p("disks", 5.0).trunc().min(20.0);
    let all = 2f64.powf(k) - 1.0;
    let small_ = 2f64.powf(k - 1.0) - 1.0;
    (now.total as f64 == all).then(|| vec![small(now, "own-moves", tr("Move the smaller tower twice"), tr("To move the largest disk, everything above it must first go aside, and afterwards come back on top. So every disk more than doubles the work."), "T_n = 2\\, T_{n-1} + 1", "recurrence", vec![("T", trf("moves for {} disks", &[&(k - 1.0)]), small_)], ("T_n", trf("moves for {} disks", &[&k]), all), ex::add(vec![ex::mul(vec![n(2.0), at("T", small_, 0, 0)]), n(1.0)]))])
}

fn greeks(now: &Now) -> Option<Vec<Stage>> {
    let [s, k, r, v, t] = [("spot", 100.0), ("strike", 105.0), ("rate", 0.03), ("volatility", 0.25), ("years", 1.0)].map(|(k, d)| now.input.p(k, d));
    if v <= 0.0 || t <= 0.0 {
        return None;
    }
    let d = ((s / k).ln() + (r + v * v / 2.0) * t) / (v * t.sqrt());
    let h = (-d * d / 2.0).exp() / std::f64::consts::TAU.sqrt();
    // The table writes "gamma (checked by differences)".
    let gamma = match &now.step.frame {
        Frame::Table { rows, .. } => super::algos::numbers(&rows.get(1)?.1).first().copied()?,
        _ => return None,
    };
    let (sig, time) = (|| ("\\sigma", tr("how much the price swings in a year"), v), || ("t", tr("years left"), t));
    Some(vec![
        small(now, "own-reach", tr("How far is the price from the strike?"), tr("The distance is counted in typical swings up to the end date. Above zero, the option is more likely than not to pay."), "d = \\frac{\\ln\\frac{S}{K} + (r + \\frac{\\sigma^2}{2})\\, t}{\\sigma \\sqrt{t}}", "distributions", vec![("S", tr("the price now"), s), ("K", tr("the strike price"), k), ("r", tr("the interest rate"), r), sig(), time()], ("d", tr("the distance in swings"), d), ex::div(ex::add(vec![ex::ln(ex::div(at("S", s, 0, 0), at("K", k, 1, 0))), ex::mul(vec![ex::add(vec![at("r", r, 2, 0), ex::div(ex::sq(at("\\sigma", v, 3, 0)), n(2.0))]), at("t", t, 4, 0)])]), ex::mul(vec![at("\\sigma", v, 3, 0), ex::sqrt(at("t", t, 4, 0))]))),
        small(now, "own-bell", tr("The height of the bell curve there"), tr("The curve is highest in the middle, so options near the strike react most."), "h = \\frac{1}{\\sqrt{2\\pi}} e^{-d^2/2}", "distributions", vec![("d", tr("the distance in swings"), d)], ("h", tr("the height"), h), ex::div(ex::exp(ex::sub(n(0.0), ex::div(ex::sq(at("d", d, 0, 0)), n(2.0)))), ex::sqrt(n(std::f64::consts::TAU)))),
        small(now, "own-gamma", tr("How fast the hedge must change"), tr("Gamma tells how much the option's sensitivity moves when the price moves by one."), "\\Gamma = \\frac{h}{S\\, \\sigma \\sqrt{t}}", "derivative", vec![("h", tr("the height"), h), ("S", tr("the price now"), s), sig(), time()], ("\\Gamma", tr("gamma"), gamma), ex::div(at("h", h, 0, 0), ex::mul(vec![at("S", s, 1, 0), at("\\sigma", v, 2, 0), ex::sqrt(at("t", t, 3, 0))]))),
    ])
}
