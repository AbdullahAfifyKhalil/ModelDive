//! Number theory, numerical methods (roots, integration, ODEs, linear algebra, eigenvalues,
//! FFT, interpolation) and signal processing.

use super::{e, nums_json, Entry, Frame, Input, Kind, Mat, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

fn tab(t: &mut Tracer, note: impl FnOnce() -> String, rows: &[(&str, String)]) {
    t.lazy(note, || Frame::Table { rows: rows.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(), hi: vec![] });
}

fn u(i: &Input, k: &str, d: f64) -> u64 {
    i.p(k, d).abs().round() as u64
}

pub fn mulmod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

pub fn powmod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1 % m;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, b, m);
        }
        b = mulmod(b, b, m);
        e >>= 1;
    }
    r
}

pub fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn euclid(i: &Input, t: &mut Tracer) -> Res {
    let (mut a, mut b) = (u(i, "a", 1071.0), u(i, "b", 462.0));
    while b != 0 {
        t.op(1);
        tab(t, || format!("{a} = {} · {b} + {}", a / b, a % b), &[("a", a.to_string()), ("b", b.to_string())]);
        (a, b) = (b, a % b);
    }
    Ok(obj! { "gcd" => a })
}

fn stein(i: &Input, t: &mut Tracer) -> Res {
    let (mut a, mut b) = (u(i, "a", 1071.0), u(i, "b", 462.0));
    if a == 0 || b == 0 {
        return Ok(obj! { "gcd" => a | b });
    }
    let k = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        t.op(1);
        tab(t, || "odd parts".into(), &[("a", a.to_string()), ("b", b.to_string())]);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            break;
        }
    }
    Ok(obj! { "gcd" => a << k })
}

pub fn ext_gcd(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = ext_gcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

fn ext_euclid(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = (u(i, "a", 240.0) as i128, u(i, "b", 46.0) as i128);
    let (mut r0, mut r1, mut s0, mut s1, mut t0, mut t1) = (a, b, 1i128, 0i128, 0i128, 1i128);
    while r1 != 0 {
        let q = r0 / r1;
        t.op(1);
        (r0, r1) = (r1, r0 - q * r1);
        (s0, s1) = (s1, s0 - q * s1);
        (t0, t1) = (t1, t0 - q * t1);
        tab(t, || format!("q = {q}"), &[("r", r0.to_string()), ("s", s0.to_string()), ("t", t0.to_string())]);
    }
    Ok(obj! { "gcd" => r0 as i64, "x" => s0 as i64, "y" => t0 as i64 })
}

fn mod_inverse(i: &Input, t: &mut Tracer) -> Res {
    let (a, m) = (u(i, "a", 3.0) as i128, u(i, "m", 11.0) as i128);
    let (g, x, _) = ext_gcd(a, m);
    t.op(1);
    if g != 1 {
        return Ok(obj! { "inverse" => Json::Null, "note" => "a and m are not coprime" });
    }
    Ok(obj! { "inverse" => ((x % m + m) % m) as i64 })
}

fn modexp(i: &Input, t: &mut Tracer) -> Res {
    let (b0, e0, m) = (u(i, "base", 4.0), u(i, "exp", 13.0), u(i, "mod", 497.0).max(1));
    let (mut b, mut e, mut r) = (b0 % m, e0, 1 % m);
    while e > 0 {
        t.op(1);
        if e & 1 == 1 {
            r = mulmod(r, b, m);
        }
        tab(t, || format!("bit {}", e & 1), &[("result", r.to_string()), ("square", b.to_string()), ("exponent left", e.to_string())]);
        b = mulmod(b, b, m);
        e >>= 1;
    }
    Ok(obj! { "result" => r })
}

fn primes_frame(t: &mut Tracer, note: impl FnOnce() -> String, comp: &[bool], hi: usize) {
    let w = (comp.len() as f64).sqrt().ceil() as usize;
    let w = w.max(1);
    t.lazy(note, || Frame::Grid { w, h: comp.len().div_ceil(w), v: comp.iter().map(|&c| if c { 1.0 } else { 0.0 }).collect(), hi: vec![hi] });
}

fn sieve_limit(i: &Input) -> Result<usize, String> {
    let n = u(i, "limit", 100.0) as usize;
    if n > 50_000_000 {
        return Err("limit too large".into());
    }
    Ok(n)
}

fn eratosthenes(i: &Input, t: &mut Tracer) -> Res {
    let n = sieve_limit(i)?;
    let mut comp = vec![false; n + 1];
    comp[0] = true;
    if n >= 1 {
        comp[1] = true;
    }
    let mut p = 2;
    while p * p <= n {
        if !comp[p] {
            let mut m = p * p;
            while m <= n {
                t.write();
                comp[m] = true;
                m += p;
            }
            primes_frame(t, || format!("cross out multiples of {p}"), &comp, p);
        }
        p += 1;
    }
    let pr: Vec<usize> = (2..=n).filter(|&k| !comp[k]).collect();
    Ok(obj! { "count" => pr.len(), "primes" => Json::Array(pr.iter().take(200).map(|&x| x.into()).collect()) })
}

fn linear_sieve(i: &Input, t: &mut Tracer) -> Res {
    let n = sieve_limit(i)?;
    let mut lp = vec![0usize; n + 1];
    let mut pr = Vec::new();
    for k in 2..=n {
        if lp[k] == 0 {
            lp[k] = k;
            pr.push(k);
        }
        for &p in &pr {
            if p > lp[k] || p * k > n {
                break;
            }
            t.write();
            lp[p * k] = p;
        }
        if k % 16 == 0 {
            let comp: Vec<bool> = (0..=n).map(|x| x < 2 || (lp[x] != 0 && lp[x] != x)).collect();
            primes_frame(t, || format!("up to {k}"), &comp, k);
        }
    }
    Ok(obj! { "count" => pr.len(), "primes" => Json::Array(pr.iter().take(200).map(|&x| x.into()).collect()) })
}

fn segmented_sieve(i: &Input, t: &mut Tracer) -> Res {
    let n = sieve_limit(i)?;
    let r = (n as f64).sqrt() as usize + 1;
    let mut small = vec![true; r + 1];
    let mut base = Vec::new();
    for k in 2..=r {
        if small[k] {
            base.push(k);
            let mut m = k * k;
            while m <= r {
                small[m] = false;
                m += k;
            }
        }
    }
    let seg = r.max(32);
    let mut count = 0;
    let mut first = Vec::new();
    let mut lo = 2;
    while lo <= n {
        let hi = (lo + seg - 1).min(n);
        let mut comp = vec![false; hi - lo + 1];
        for &p in &base {
            let mut m = (lo.div_ceil(p)).max(p) * p;
            while m <= hi {
                t.write();
                comp[m - lo] = true;
                m += p;
            }
        }
        for k in 0..comp.len() {
            if !comp[k] {
                count += 1;
                if first.len() < 200 {
                    first.push(lo + k);
                }
            }
        }
        primes_frame(t, || format!("segment {lo}..{hi}"), &comp, 0);
        lo = hi + 1;
    }
    Ok(obj! { "count" => count, "primes" => Json::Array(first.into_iter().map(Json::from).collect()) })
}

fn factor_trial(i: &Input, t: &mut Tracer) -> Res {
    let mut n = u(i, "n", 360.0).max(1);
    let mut f = Vec::new();
    let mut d = 2u64;
    while d * d <= n {
        t.op(1);
        while n % d == 0 {
            f.push(d);
            n /= d;
            tab(t, || format!("divide by {d}"), &[("left", n.to_string()), ("factors", format!("{f:?}"))]);
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        f.push(n);
    }
    Ok(obj! { "factors" => Json::Array(f.into_iter().map(Json::from).collect()) })
}

pub fn miller_rabin_u64(n: u64, t: &mut Tracer) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return n == p;
        }
    }
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    // These bases are deterministic for every 64-bit n.
    'w: for a in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        let mut x = powmod(a, d, n);
        t.op(1);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mulmod(x, x, n);
            t.op(1);
            if x == n - 1 {
                continue 'w;
            }
        }
        return false;
    }
    true
}

fn miller_rabin(i: &Input, t: &mut Tracer) -> Res {
    let n = u(i, "n", 561.0);
    let p = miller_rabin_u64(n, t);
    tab(t, || format!("{n} is {}", if p { "prime" } else { "composite" }), &[("n", n.to_string())]);
    Ok(obj! { "prime" => p })
}

fn fermat(i: &Input, t: &mut Tracer) -> Res {
    let n = u(i, "n", 561.0);
    if n < 4 {
        return Ok(obj! { "probably_prime" => n == 2 || n == 3 });
    }
    let mut ok = true;
    for a in [2u64, 3, 5, 7, 11] {
        if a >= n {
            break;
        }
        t.op(1);
        let r = powmod(a, n - 1, n);
        tab(t, || format!("{a}^(n−1) mod n = {r}"), &[("a", a.to_string()), ("result", r.to_string())]);
        if r != 1 {
            ok = false;
            break;
        }
    }
    Ok(obj! { "probably_prime" => ok, "note" => "Carmichael numbers (561, 1105…) fool the bases coprime to them" })
}

fn pollard_rho(i: &Input, t: &mut Tracer) -> Res {
    let n = u(i, "n", 8051.0);
    if n < 4 || miller_rabin_u64(n, &mut Tracer::quiet()) {
        return Ok(obj! { "factor" => n });
    }
    if n % 2 == 0 {
        return Ok(obj! { "factor" => 2 });
    }
    for c in 1..50u64 {
        let f = |x: u64| (mulmod(x, x, n) + c) % n;
        let (mut x, mut y, mut d) = (2u64, 2u64, 1u64);
        while d == 1 {
            x = f(x);
            y = f(f(y));
            d = gcd(x.abs_diff(y), n);
            t.op(1);
            tab(t, || "tortoise and hare".into(), &[("x", x.to_string()), ("y", y.to_string()), ("gcd", d.to_string())]);
        }
        if d != n {
            return Ok(obj! { "factor" => d });
        }
    }
    Err("no factor found".into())
}

fn crt(i: &Input, t: &mut Tracer) -> Res {
    // x ≡ r_k (mod m_k) from the numbers: pairs (r, m).
    let v: Vec<i128> = if i.nums.len() >= 2 { i.nums.iter().map(|&x| x as i128).collect() } else { vec![2, 3, 3, 5, 2, 7] };
    let (mut x, mut m) = (0i128, 1i128);
    for p in v.chunks(2) {
        if p.len() < 2 || p[1] <= 0 {
            continue;
        }
        let (r, mk) = (p[0].rem_euclid(p[1]), p[1]);
        let (g, a, _) = ext_gcd(m, mk);
        t.op(1);
        if (r - x) % g != 0 {
            return Ok(obj! { "solution" => Json::Null, "note" => "inconsistent congruences" });
        }
        let l = m / g * mk;
        x = (x + (r - x) / g * a % (mk / g) * m).rem_euclid(l);
        m = l;
        tab(t, || format!("x ≡ {x} (mod {m})"), &[("x", x.to_string()), ("modulus", m.to_string())]);
    }
    Ok(obj! { "solution" => x as i64, "modulus" => m as i64 })
}

fn totient(i: &Input, t: &mut Tracer) -> Res {
    let mut n = u(i, "n", 36.0).max(1);
    let mut r = n;
    let mut p = 2;
    while p * p <= n {
        t.op(1);
        if n % p == 0 {
            while n % p == 0 {
                n /= p;
            }
            r -= r / p;
            tab(t, || format!("prime factor {p}"), &[("φ so far", r.to_string())]);
        }
        p += 1;
    }
    if n > 1 {
        r -= r / n;
    }
    Ok(obj! { "phi" => r })
}

fn lucas_lehmer(i: &Input, t: &mut Tracer) -> Res {
    let p = u(i, "p", 13.0);
    if !(2..=61).contains(&p) {
        return Err("p from 2 to 61".into());
    }
    if p == 2 {
        return Ok(obj! { "mersenne_prime" => true });
    }
    let m = (1u64 << p) - 1;
    let mut s = 4u64;
    for k in 0..p - 2 {
        s = (mulmod(s, s, m) + m - 2) % m;
        t.op(1);
        tab(t, || format!("s_{}", k + 1), &[("s", s.to_string())]);
    }
    Ok(obj! { "mersenne_prime" => s == 0, "m" => m })
}

fn bsgs(i: &Input, t: &mut Tracer) -> Res {
    // Smallest x with g^x ≡ h (mod p).
    let (g, h, p) = (u(i, "g", 2.0), u(i, "h", 22.0), u(i, "p", 29.0).max(2));
    let m = (p as f64).sqrt().ceil() as u64;
    let mut table = std::collections::HashMap::new();
    let mut e = 1 % p;
    for j in 0..m {
        table.entry(e).or_insert(j);
        e = mulmod(e, g, p);
        t.op(1);
    }
    let gm = powmod(g, m, p);
    let inv = ext_gcd(gm as i128, p as i128);
    if inv.0 != 1 {
        return Err("g^m has no inverse mod p".into());
    }
    let f = ((inv.1 % p as i128 + p as i128) % p as i128) as u64;
    let mut y = h % p;
    for k in 0..=m {
        t.op(1);
        tab(t, || format!("giant step {k}"), &[("h·g^(−km)", y.to_string())]);
        if let Some(&j) = table.get(&y) {
            return Ok(obj! { "x" => k * m + j });
        }
        y = mulmod(y, f, p);
    }
    Ok(obj! { "x" => Json::Null })
}

fn tonelli(i: &Input, t: &mut Tracer) -> Res {
    let (n, p) = (u(i, "n", 10.0), u(i, "p", 13.0));
    if p < 3 || !miller_rabin_u64(p, &mut Tracer::quiet()) {
        return Err("p must be an odd prime".into());
    }
    let n = n % p;
    if n == 0 {
        return Ok(obj! { "root" => 0 });
    }
    if powmod(n, (p - 1) / 2, p) != 1 {
        return Ok(obj! { "root" => Json::Null, "note" => "not a quadratic residue" });
    }
    let (mut q, mut s) = (p - 1, 0);
    while q % 2 == 0 {
        q /= 2;
        s += 1;
    }
    let mut z = 2;
    while powmod(z, (p - 1) / 2, p) != p - 1 {
        z += 1;
    }
    let (mut m, mut c, mut tt, mut r) = (s, powmod(z, q, p), powmod(n, q, p), powmod(n, q.div_ceil(2), p));
    while tt != 1 {
        let mut k = 0;
        let mut x = tt;
        while x != 1 {
            x = mulmod(x, x, p);
            k += 1;
        }
        let b = powmod(c, 1 << (m - k - 1), p);
        m = k;
        c = mulmod(b, b, p);
        tt = mulmod(tt, c, p);
        r = mulmod(r, b, p);
        t.op(1);
        tab(t, || "step".into(), &[("r", r.to_string()), ("t", tt.to_string())]);
    }
    Ok(obj! { "root" => r.min(p - r) })
}

fn isqrt(i: &Input, t: &mut Tracer) -> Res {
    let n = u(i, "n", 1_000_000_007.0);
    if n < 2 {
        return Ok(obj! { "sqrt" => n });
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
        t.op(1);
        tab(t, || "Newton step".into(), &[("x", x.to_string())]);
    }
    Ok(obj! { "sqrt" => x })
}

fn fib_doubling(i: &Input, t: &mut Tracer) -> Res {
    let n = u(i, "n", 90.0);
    if n > 186 {
        return Err("F(n) overflows 128 bits past 186".into());
    }
    let (mut a, mut b) = (0u128, 1u128);
    for k in (0..64 - n.leading_zeros()).rev() {
        let c = a * (2 * b - a);
        let d = a * a + b * b;
        t.op(1);
        (a, b) = if n >> k & 1 == 1 { (d, c + d) } else { (c, d) };
        tab(t, || format!("bit {k}"), &[("F(m)", a.to_string()), ("F(m+1)", b.to_string())]);
    }
    Ok(obj! { "fib" => a.to_string() })
}

fn josephus(i: &Input, t: &mut Tracer) -> Res {
    let (n, k) = (u(i, "n", 7.0).max(1), u(i, "k", 3.0).max(1));
    let mut r = 0u64;
    for m in 2..=n {
        r = (r + k) % m;
        t.op(1);
    }
    tab(t, || "survivor".into(), &[("position", r.to_string())]);
    Ok(obj! { "survivor" => r })
}

fn binomial(i: &Input, t: &mut Tracer) -> Res {
    let (n, k) = (u(i, "n", 10.0) as usize, u(i, "k", 3.0) as usize);
    if n > 66 {
        return Err("n up to 66".into());
    }
    let mut row = vec![1u64];
    for r in 1..=n {
        let mut nr = vec![1u64; r + 1];
        for c in 1..r {
            nr[c] = row[c - 1] + row[c];
            t.op(1);
        }
        row = nr;
        t.lazy(|| format!("row {r}"), || Frame::arr(&row.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    }
    Ok(obj! { "binomial" => if k <= n { row[k] } else { 0 } })
}

fn base_convert(i: &Input, t: &mut Tracer) -> Res {
    let (mut n, b) = (u(i, "n", 255.0), u(i, "base", 2.0).clamp(2, 36));
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut s = Vec::new();
    if n == 0 {
        s.push(b'0');
    }
    while n > 0 {
        s.push(digits[(n % b) as usize]);
        n /= b;
        t.op(1);
        tab(t, || "divide by the base".into(), &[("left", n.to_string()), ("digits", String::from_utf8_lossy(&s).chars().rev().collect())]);
    }
    s.reverse();
    Ok(obj! { "digits" => String::from_utf8_lossy(&s).to_string() })
}

fn cont_frac(i: &Input, t: &mut Tracer) -> Res {
    let x = i.p("x", std::f64::consts::PI);
    let mut y = x;
    let mut terms = Vec::new();
    let (mut h0, mut h1, mut k0, mut k1) = (0.0, 1.0, 1.0, 0.0);
    for _ in 0..12 {
        let a = y.floor();
        terms.push(a);
        (h0, h1) = (h1, a * h1 + h0);
        (k0, k1) = (k1, a * k1 + k0);
        t.op(1);
        tab(t, || format!("convergent {h1}/{k1}"), &[("term", a.to_string()), ("error", format!("{:.3e}", (h1 / k1 - x).abs()))]);
        if (y - a).abs() < 1e-12 || (h1 / k1 - x).abs() < 1e-15 {
            break;
        }
        y = 1.0 / (y - a);
    }
    let _ = (h0, k0);
    Ok(obj! { "terms" => nums_json(&terms), "convergent" => Json::Array(vec![h1.into(), k1.into()]) })
}

// ---------- numerical ----------

/// The test functions numerical methods run on (parameter `f`).
pub const FUNCS: [&str; 4] = ["x³ − 2x − 5", "cos x − x", "eˣ − 3", "x² − 2"];

pub fn func(k: usize, x: f64) -> (f64, f64, f64) {
    match k {
        1 => (x.cos() - x, -x.sin() - 1.0, -x.cos()),
        2 => (x.exp() - 3.0, x.exp(), x.exp()),
        3 => (x * x - 2.0, 2.0 * x, 2.0),
        _ => (x * x * x - 2.0 * x - 5.0, 3.0 * x * x - 2.0, 6.0 * x),
    }
}

fn curve_of(k: usize, a: f64, b: f64) -> Vec<[f64; 2]> {
    (0..=80).map(|j| {
        let x = a + (b - a) * j as f64 / 80.0;
        [x, func(k, x).0]
    }).collect()
}

fn fk(i: &Input) -> usize {
    (i.p("f", 0.0) as usize).min(FUNCS.len() - 1)
}

fn root_out(x: f64, it: usize, k: usize) -> Res {
    Ok(obj! { "root" => x, "iterations" => it, "f" => FUNCS[k], "residual" => func(k, x).0.abs() })
}

fn bisection(i: &Input, t: &mut Tracer) -> Res {
    let k = fk(i);
    let (mut a, mut b) = (i.p("a", 0.0), i.p("b", 3.0));
    let c0 = curve_of(k, a, b);
    if func(k, a).0 * func(k, b).0 > 0.0 {
        return Err("f(a) and f(b) must have opposite signs".into());
    }
    let mut it = 0;
    while b - a > 1e-12 && it < 200 {
        let m = 0.5 * (a + b);
        t.op(1);
        it += 1;
        t.lazy(|| format!("[{a:.6}, {b:.6}]"), || Frame::Series { xy: c0.clone(), marks: vec![[a, 0.0], [b, 0.0], [m, func(k, m).0]] });
        if func(k, a).0 * func(k, m).0 <= 0.0 {
            b = m;
        } else {
            a = m;
        }
    }
    root_out(0.5 * (a + b), it, k)
}

fn newton(i: &Input, t: &mut Tracer) -> Res {
    let k = fk(i);
    let mut x = i.p("x0", 2.0);
    let c0 = curve_of(k, x - 2.0, x + 2.0);
    for it in 0..100 {
        let (f, d, _) = func(k, x);
        t.op(1);
        t.lazy(|| format!("x = {x:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[x, f], [x - f / d, 0.0]] });
        if d == 0.0 {
            return Err("zero derivative".into());
        }
        let nx = x - f / d;
        if (nx - x).abs() < 1e-14 {
            return root_out(nx, it + 1, k);
        }
        x = nx;
    }
    root_out(x, 100, k)
}

fn secant(i: &Input, t: &mut Tracer) -> Res {
    let k = fk(i);
    let (mut a, mut b) = (i.p("a", 1.0), i.p("b", 3.0));
    let c0 = curve_of(k, a - 1.0, b + 1.0);
    for it in 0..100 {
        let (fa, fb) = (func(k, a).0, func(k, b).0);
        t.op(1);
        t.lazy(|| format!("x = {b:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[a, fa], [b, fb]] });
        if fb == fa {
            return root_out(b, it, k);
        }
        let c = b - fb * (b - a) / (fb - fa);
        if (c - b).abs() < 1e-14 {
            return root_out(c, it + 1, k);
        }
        a = b;
        b = c;
    }
    root_out(b, 100, k)
}

fn regula_falsi(i: &Input, t: &mut Tracer) -> Res {
    // Illinois variant (halves the stuck end's value).
    let k = fk(i);
    let (mut a, mut b) = (i.p("a", 0.0), i.p("b", 3.0));
    let (mut fa, mut fb) = (func(k, a).0, func(k, b).0);
    if fa * fb > 0.0 {
        return Err("f(a) and f(b) must have opposite signs".into());
    }
    let c0 = curve_of(k, a, b);
    let mut side = 0;
    let mut c = a;
    for it in 0..200 {
        c = (a * fb - b * fa) / (fb - fa);
        let fc = func(k, c).0;
        t.op(1);
        t.lazy(|| format!("x = {c:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[a, fa], [b, fb], [c, fc]] });
        if fc.abs() < 1e-14 || (b - a).abs() < 1e-14 {
            return root_out(c, it + 1, k);
        }
        if fc * fb > 0.0 {
            b = c;
            fb = fc;
            if side == -1 {
                fa /= 2.0;
            }
            side = -1;
        } else {
            a = c;
            fa = fc;
            if side == 1 {
                fb /= 2.0;
            }
            side = 1;
        }
    }
    root_out(c, 200, k)
}

fn halley(i: &Input, t: &mut Tracer) -> Res {
    let k = fk(i);
    let mut x = i.p("x0", 2.0);
    let c0 = curve_of(k, x - 2.0, x + 2.0);
    for it in 0..100 {
        let (f, d, d2) = func(k, x);
        t.op(1);
        t.lazy(|| format!("x = {x:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[x, f]] });
        let nx = x - 2.0 * f * d / (2.0 * d * d - f * d2);
        if (nx - x).abs() < 1e-14 {
            return root_out(nx, it + 1, k);
        }
        x = nx;
    }
    root_out(x, 100, k)
}

fn fixed_point(i: &Input, t: &mut Tracer) -> Res {
    // x = cos x (the root of f #1).
    let mut x = i.p("x0", 1.0);
    let c0: Vec<[f64; 2]> = (0..=60).map(|j| [j as f64 / 40.0, (j as f64 / 40.0).cos()]).collect();
    for it in 0..500 {
        let nx = x.cos();
        t.op(1);
        t.lazy(|| format!("x = {x:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[x, nx]] });
        if (nx - x).abs() < 1e-14 {
            return Ok(obj! { "root" => nx, "iterations" => it + 1 });
        }
        x = nx;
    }
    Ok(obj! { "root" => x, "iterations" => 500 })
}

fn brent(i: &Input, t: &mut Tracer) -> Res {
    // Brent's method (inverse quadratic interpolation, secant, bisection).
    let k = fk(i);
    let (mut a, mut b) = (i.p("a", 0.0), i.p("b", 3.0));
    let (mut fa, mut fb) = (func(k, a).0, func(k, b).0);
    if fa * fb > 0.0 {
        return Err("f(a) and f(b) must have opposite signs".into());
    }
    let c0 = curve_of(k, a, b);
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let (mut c, mut fc, mut mflag, mut d) = (a, fa, true, 0.0);
    for it in 0..200 {
        if fb.abs() < 1e-15 || (b - a).abs() < 1e-15 {
            return root_out(b, it, k);
        }
        let mut s = if fa != fc && fb != fc {
            a * fb * fc / ((fa - fb) * (fa - fc)) + b * fa * fc / ((fb - fa) * (fb - fc)) + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            b - fb * (b - a) / (fb - fa)
        };
        let lo = (3.0 * a + b) / 4.0;
        let between = if lo < b { s > lo && s < b } else { s > b && s < lo };
        if !between || (mflag && (s - b).abs() >= (b - c).abs() / 2.0) || (!mflag && (s - b).abs() >= (c - d).abs() / 2.0) {
            s = (a + b) / 2.0;
            mflag = true;
        } else {
            mflag = false;
        }
        let fs = func(k, s).0;
        t.op(1);
        t.lazy(|| format!("x = {s:.12}"), || Frame::Series { xy: c0.clone(), marks: vec![[a, fa], [b, fb], [s, fs]] });
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    root_out(b, 200, k)
}

/// Integrands (parameter `f`): with exact integrals on [a, b].
pub const INTEGRANDS: [&str; 3] = ["sin x", "eˣ", "1/(1+x²)"];

pub fn integrand(k: usize, x: f64) -> f64 {
    match k {
        1 => x.exp(),
        2 => 1.0 / (1.0 + x * x),
        _ => x.sin(),
    }
}

pub fn exact_integral(k: usize, a: f64, b: f64) -> f64 {
    match k {
        1 => b.exp() - a.exp(),
        2 => b.atan() - a.atan(),
        _ => a.cos() - b.cos(),
    }
}

fn ik(i: &Input) -> (usize, f64, f64) {
    ((i.p("f", 0.0) as usize).min(2), i.p("a", 0.0), i.p("b", std::f64::consts::PI))
}

fn int_curve(k: usize, a: f64, b: f64) -> Vec<[f64; 2]> {
    (0..=80).map(|j| {
        let x = a + (b - a) * j as f64 / 80.0;
        [x, integrand(k, x)]
    }).collect()
}

fn int_out(k: usize, a: f64, b: f64, v: f64, evals: usize) -> Res {
    Ok(obj! { "integral" => v, "exact" => exact_integral(k, a, b), "error" => (v - exact_integral(k, a, b)).abs(), "evaluations" => evals, "f" => INTEGRANDS[k] })
}

fn trapezoid(i: &Input, t: &mut Tracer) -> Res {
    let (k, a, b) = ik(i);
    let n = (i.p("n", 32.0) as usize).max(1);
    let h = (b - a) / n as f64;
    let mut s = 0.5 * (integrand(k, a) + integrand(k, b));
    let c0 = int_curve(k, a, b);
    let mut marks = Vec::new();
    for j in 1..n {
        let x = a + j as f64 * h;
        s += integrand(k, x);
        t.op(1);
        marks.push([x, integrand(k, x)]);
        t.lazy(|| format!("{j} of {n} panels"), || Frame::Series { xy: c0.clone(), marks: marks.clone() });
    }
    int_out(k, a, b, s * h, n + 1)
}

fn simpson(i: &Input, t: &mut Tracer) -> Res {
    let (k, a, b) = ik(i);
    let n = ((i.p("n", 32.0) as usize).max(2) + 1) / 2 * 2;
    let h = (b - a) / n as f64;
    let mut s = integrand(k, a) + integrand(k, b);
    let c0 = int_curve(k, a, b);
    let mut marks = Vec::new();
    for j in 1..n {
        let x = a + j as f64 * h;
        s += integrand(k, x) * if j % 2 == 1 { 4.0 } else { 2.0 };
        t.op(1);
        marks.push([x, integrand(k, x)]);
        t.lazy(|| format!("point {j}"), || Frame::Series { xy: c0.clone(), marks: marks.clone() });
    }
    int_out(k, a, b, s * h / 3.0, n + 1)
}

fn romberg(i: &Input, t: &mut Tracer) -> Res {
    let (k, a, b) = ik(i);
    let levels = (i.p("levels", 8.0) as usize).clamp(1, 20);
    let mut r = vec![vec![0.0; levels]; levels];
    r[0][0] = 0.5 * (b - a) * (integrand(k, a) + integrand(k, b));
    let mut evals = 2;
    for n in 1..levels {
        let h = (b - a) / (1u64 << n) as f64;
        let mut s = 0.0;
        for j in 0..(1u64 << (n - 1)) {
            s += integrand(k, a + (2 * j + 1) as f64 * h);
            evals += 1;
            t.op(1);
        }
        r[n][0] = 0.5 * r[n - 1][0] + h * s;
        for m in 1..=n {
            r[n][m] = r[n][m - 1] + (r[n][m - 1] - r[n - 1][m - 1]) / (4f64.powi(m as i32) - 1.0);
        }
        let flat: Vec<f64> = r.iter().flatten().copied().collect();
        t.lazy(|| format!("level {n}"), || Frame::Matrix { m: Mat { r: levels, c: levels, v: flat }, hi: vec![(n, n)] });
    }
    int_out(k, a, b, r[levels - 1][levels - 1], evals)
}

fn gauss_legendre(i: &Input, t: &mut Tracer) -> Res {
    // 5-point rule on `n` sub-intervals.
    let (k, a, b) = ik(i);
    let n = (i.p("n", 2.0) as usize).max(1);
    let x = [0.0, -0.538_469_310_105_683_1, 0.538_469_310_105_683_1, -0.906_179_845_938_664, 0.906_179_845_938_664];
    let w = [0.568_888_888_888_888_9, 0.478_628_670_499_366_5, 0.478_628_670_499_366_5, 0.236_926_885_056_189_1, 0.236_926_885_056_189_1];
    let h = (b - a) / n as f64;
    let c0 = int_curve(k, a, b);
    let mut s = 0.0;
    let mut marks = Vec::new();
    for j in 0..n {
        let (lo, hi) = (a + j as f64 * h, a + (j + 1) as f64 * h);
        for q in 0..5 {
            let xx = 0.5 * (hi - lo) * x[q] + 0.5 * (hi + lo);
            s += 0.5 * (hi - lo) * w[q] * integrand(k, xx);
            t.op(1);
            marks.push([xx, integrand(k, xx)]);
        }
        t.lazy(|| format!("interval {j}"), || Frame::Series { xy: c0.clone(), marks: marks.clone() });
    }
    int_out(k, a, b, s, 5 * n)
}

fn adaptive_simpson(i: &Input, t: &mut Tracer) -> Res {
    let (k, a, b) = ik(i);
    let tol = i.p("tol", 1e-10);
    let c0 = int_curve(k, a, b);
    let mut marks = Vec::new();
    fn simp(k: usize, a: f64, b: f64) -> f64 {
        (b - a) / 6.0 * (integrand(k, a) + 4.0 * integrand(k, 0.5 * (a + b)) + integrand(k, b))
    }
    fn rec(k: usize, a: f64, b: f64, whole: f64, tol: f64, depth: usize, t: &mut Tracer, marks: &mut Vec<[f64; 2]>, c0: &[[f64; 2]]) -> f64 {
        let m = 0.5 * (a + b);
        let (l, r) = (simp(k, a, m), simp(k, m, b));
        t.op(1);
        marks.push([m, integrand(k, m)]);
        t.lazy(|| format!("[{a:.4}, {b:.4}]"), || Frame::Series { xy: c0.to_vec(), marks: marks.clone() });
        if depth > 40 || (l + r - whole).abs() <= 15.0 * tol {
            l + r + (l + r - whole) / 15.0
        } else {
            rec(k, a, m, l, tol / 2.0, depth + 1, t, marks, c0) + rec(k, m, b, r, tol / 2.0, depth + 1, t, marks, c0)
        }
    }
    let v = rec(k, a, b, simp(k, a, b), tol, 0, t, &mut marks, &c0);
    let ev = marks.len() * 2 + 3;
    int_out(k, a, b, v, ev)
}

fn monte_carlo_int(i: &Input, t: &mut Tracer) -> Res {
    let (k, a, b) = ik(i);
    let n = (i.p("n", 10000.0) as usize).max(1);
    let mut r = super::Rng(i.seed ^ 77);
    let c0 = int_curve(k, a, b);
    let mut s = 0.0;
    let mut marks = Vec::new();
    for j in 0..n {
        let x = a + (b - a) * r.f();
        s += integrand(k, x);
        t.op(1);
        if marks.len() < 300 {
            marks.push([x, integrand(k, x)]);
        }
        if j % (n / 50).max(1) == 0 {
            let est = s / (j + 1) as f64 * (b - a);
            t.lazy(|| format!("{} samples: {est:.6}", j + 1), || Frame::Series { xy: c0.clone(), marks: marks.clone() });
        }
    }
    let mut o = int_out(k, a, b, s / n as f64 * (b - a), n)?;
    o.insert("note", "random: error shrinks like 1/√n");
    Ok(o)
}

/// y' = λ y (parameter lambda) from y(0) = 1 on [0, T].
fn ode(i: &Input, t: &mut Tracer, name: &str, step: fn(f64, f64, f64, &dyn Fn(f64, f64) -> f64) -> f64) -> Res {
    let lam = i.p("lambda", -1.0);
    let tt = i.p("T", 2.0);
    let n = (i.p("steps", 20.0) as usize).max(1);
    let h = tt / n as f64;
    let f = move |_t: f64, y: f64| lam * y;
    let exact: Vec<[f64; 2]> = (0..=80).map(|j| {
        let x = tt * j as f64 / 80.0;
        [x, (lam * x).exp()]
    }).collect();
    let mut y = 1.0;
    let mut pts = vec![[0.0, 1.0]];
    for k in 0..n {
        let x = k as f64 * h;
        y = step(x, y, h, &f);
        t.op(1);
        pts.push([x + h, y]);
        t.lazy(|| format!("{name}: t = {:.3}, y = {y:.6}", x + h), || Frame::Series { xy: exact.clone(), marks: pts.clone() });
    }
    Ok(obj! { "y" => y, "exact" => (lam * tt).exp(), "error" => (y - (lam * tt).exp()).abs() })
}

fn euler_m(i: &Input, t: &mut Tracer) -> Res {
    ode(i, t, "Euler", |x, y, h, f| y + h * f(x, y))
}
fn heun(i: &Input, t: &mut Tracer) -> Res {
    ode(i, t, "Heun", |x, y, h, f| {
        let k1 = f(x, y);
        let k2 = f(x + h, y + h * k1);
        y + h * 0.5 * (k1 + k2)
    })
}
fn midpoint(i: &Input, t: &mut Tracer) -> Res {
    ode(i, t, "midpoint", |x, y, h, f| y + h * f(x + h / 2.0, y + h / 2.0 * f(x, y)))
}
fn rk4(i: &Input, t: &mut Tracer) -> Res {
    ode(i, t, "RK4", |x, y, h, f| {
        let k1 = f(x, y);
        let k2 = f(x + h / 2.0, y + h / 2.0 * k1);
        let k3 = f(x + h / 2.0, y + h / 2.0 * k2);
        let k4 = f(x + h, y + h * k3);
        y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    })
}
fn backward_euler(i: &Input, t: &mut Tracer) -> Res {
    // Implicit: y_{n+1} = y_n + h λ y_{n+1}, solved exactly for the linear test equation.
    let lam = i.p("lambda", -1.0);
    let _ = lam;
    ode(i, t, "backward Euler", |x, y, h, f| {
        // f is linear in y: λ = f(x, 1).
        let l = f(x, 1.0);
        y / (1.0 - h * l)
    })
}

fn rkf45(i: &Input, t: &mut Tracer) -> Res {
    // Runge–Kutta–Fehlberg with step control.
    let lam = i.p("lambda", -1.0);
    let tt = i.p("T", 2.0);
    let tol = i.p("tol", 1e-8);
    let f = |y: f64| lam * y;
    let (mut x, mut y, mut h) = (0.0f64, 1.0f64, 0.1f64);
    let exact: Vec<[f64; 2]> = (0..=80).map(|j| [tt * j as f64 / 80.0, (lam * tt * j as f64 / 80.0).exp()]).collect();
    let mut pts = vec![[0.0, 1.0]];
    let mut steps = 0;
    while x < tt - 1e-15 && steps < 100_000 {
        h = h.min(tt - x);
        let k1 = h * f(y);
        let k2 = h * f(y + k1 / 4.0);
        let k3 = h * f(y + 3.0 / 32.0 * k1 + 9.0 / 32.0 * k2);
        let k4 = h * f(y + 1932.0 / 2197.0 * k1 - 7200.0 / 2197.0 * k2 + 7296.0 / 2197.0 * k3);
        let k5 = h * f(y + 439.0 / 216.0 * k1 - 8.0 * k2 + 3680.0 / 513.0 * k3 - 845.0 / 4104.0 * k4);
        let k6 = h * f(y - 8.0 / 27.0 * k1 + 2.0 * k2 - 3544.0 / 2565.0 * k3 + 1859.0 / 4104.0 * k4 - 11.0 / 40.0 * k5);
        let y4 = y + 25.0 / 216.0 * k1 + 1408.0 / 2565.0 * k3 + 2197.0 / 4104.0 * k4 - k5 / 5.0;
        let y5 = y + 16.0 / 135.0 * k1 + 6656.0 / 12825.0 * k3 + 28561.0 / 56430.0 * k4 - 9.0 / 50.0 * k5 + 2.0 / 55.0 * k6;
        let err = (y5 - y4).abs();
        t.op(6);
        steps += 1;
        if err <= tol || h < 1e-12 {
            x += h;
            y = y5;
            pts.push([x, y]);
            t.lazy(|| format!("accepted h = {h:.4}"), || Frame::Series { xy: exact.clone(), marks: pts.clone() });
        }
        h *= (0.84 * (tol / err.max(1e-300)).powf(0.25)).clamp(0.1, 4.0);
    }
    Ok(obj! { "y" => y, "exact" => (lam * tt).exp(), "error" => (y - (lam * tt).exp()).abs(), "steps" => pts.len() - 1 })
}

// ---------- linear algebra ----------

fn ab(i: &Input) -> Result<(Mat, Vec<f64>), String> {
    let a = i.mat.clone();
    if a.r == 0 || a.r != a.c {
        return Err("needs a square matrix".into());
    }
    let mut b = i.rhs.clone();
    b.resize(a.r, 1.0);
    Ok((a, b))
}

fn mstep(t: &mut Tracer, note: impl FnOnce() -> String, a: &Mat, hi: (usize, usize)) {
    t.lazy(note, || Frame::Matrix { m: a.clone(), hi: vec![hi] });
}

fn residual(i: &Input, x: &[f64]) -> f64 {
    let n = i.mat.r;
    let mut b = i.rhs.clone();
    b.resize(n, 1.0);
    (0..n).map(|r| ((0..n).map(|c| i.mat.at(r, c) * x[c]).sum::<f64>() - b[r]).powi(2)).sum::<f64>().sqrt()
}

fn sol(i: &Input, x: Vec<f64>, it: Option<usize>) -> Res {
    let mut o = obj! { "x" => nums_json(&x), "residual" => residual(i, &x) };
    if let Some(k) = it {
        o.insert("iterations", k);
    }
    Ok(o)
}

fn gauss(i: &Input, t: &mut Tracer) -> Res {
    let (mut a, mut b) = ab(i)?;
    let n = a.r;
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| a.at(x, c).abs().total_cmp(&a.at(y, c).abs())).unwrap();
        t.cmp();
        if a.at(p, c).abs() < 1e-300 {
            return Err("the matrix is singular".into());
        }
        for k in 0..n {
            let tmp = a.at(c, k);
            a.set(c, k, a.at(p, k));
            a.set(p, k, tmp);
        }
        b.swap(c, p);
        for r in c + 1..n {
            let f = a.at(r, c) / a.at(c, c);
            for k in c..n {
                a.set(r, k, a.at(r, k) - f * a.at(c, k));
                t.op(1);
            }
            b[r] -= f * b[c];
        }
        mstep(t, || format!("eliminate column {c}"), &a, (c, c));
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a.at(r, k) * x[k]).sum();
        x[r] = (b[r] - s) / a.at(r, r);
        t.op(n as u64);
    }
    sol(i, x, None)
}

pub fn lu(a: &Mat, t: &mut Tracer) -> Result<(Mat, Vec<usize>), String> {
    let n = a.r;
    let mut m = a.clone();
    let mut p: Vec<usize> = (0..n).collect();
    for c in 0..n {
        let q = (c..n).max_by(|&x, &y| m.at(x, c).abs().total_cmp(&m.at(y, c).abs())).unwrap();
        if m.at(q, c).abs() < 1e-300 {
            return Err("the matrix is singular".into());
        }
        if q != c {
            for k in 0..n {
                let tmp = m.at(c, k);
                m.set(c, k, m.at(q, k));
                m.set(q, k, tmp);
            }
            p.swap(c, q);
        }
        for r in c + 1..n {
            let f = m.at(r, c) / m.at(c, c);
            m.set(r, c, f);
            for k in c + 1..n {
                m.set(r, k, m.at(r, k) - f * m.at(c, k));
                t.op(1);
            }
        }
        mstep(t, || format!("column {c}: L below, U on and above the diagonal"), &m, (c, c));
    }
    Ok((m, p))
}

fn lu_solve(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = ab(i)?;
    let n = a.r;
    let (m, p) = lu(&a, t)?;
    let mut y = vec![0.0; n];
    for r in 0..n {
        y[r] = b[p[r]] - (0..r).map(|k| m.at(r, k) * y[k]).sum::<f64>();
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        x[r] = (y[r] - (r + 1..n).map(|k| m.at(r, k) * x[k]).sum::<f64>()) / m.at(r, r);
    }
    t.op((n * n) as u64);
    sol(i, x, None)
}

fn determinant(i: &Input, t: &mut Tracer) -> Res {
    let (a, _) = ab(i)?;
    let n = a.r;
    match lu(&a, t) {
        Ok((m, p)) => {
            let mut d: f64 = (0..n).map(|k| m.at(k, k)).product();
            // Sign of the permutation.
            let mut seen = vec![false; n];
            for s in 0..n {
                if !seen[s] {
                    let mut len = 0;
                    let mut x = s;
                    while !seen[x] {
                        seen[x] = true;
                        x = p[x];
                        len += 1;
                    }
                    if len % 2 == 0 {
                        d = -d;
                    }
                }
            }
            Ok(obj! { "det" => d })
        }
        Err(_) => Ok(obj! { "det" => 0.0 }),
    }
}

fn gauss_jordan_inverse(i: &Input, t: &mut Tracer) -> Res {
    let (a, _) = ab(i)?;
    let n = a.r;
    let mut m = Mat::new(n, 2 * n);
    for r in 0..n {
        for c in 0..n {
            m.set(r, c, a.at(r, c));
        }
        m.set(r, n + r, 1.0);
    }
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| m.at(x, c).abs().total_cmp(&m.at(y, c).abs())).unwrap();
        if m.at(p, c).abs() < 1e-300 {
            return Err("the matrix is singular".into());
        }
        for k in 0..2 * n {
            let tmp = m.at(c, k);
            m.set(c, k, m.at(p, k));
            m.set(p, k, tmp);
        }
        let d = m.at(c, c);
        for k in 0..2 * n {
            m.set(c, k, m.at(c, k) / d);
        }
        for r in 0..n {
            if r != c {
                let f = m.at(r, c);
                for k in 0..2 * n {
                    m.set(r, k, m.at(r, k) - f * m.at(c, k));
                    t.op(1);
                }
            }
        }
        mstep(t, || format!("pivot {c}"), &m, (c, c));
    }
    let inv: Vec<Json> = (0..n).map(|r| nums_json(&(0..n).map(|c| m.at(r, n + c)).collect::<Vec<_>>())).collect();
    Ok(obj! { "inverse" => Json::Array(inv) })
}

fn cholesky(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = ab(i)?;
    let n = a.r;
    let mut l = Mat::new(n, n);
    for r in 0..n {
        for c in 0..=r {
            let s: f64 = (0..c).map(|k| l.at(r, k) * l.at(c, k)).sum();
            t.op(c as u64 + 1);
            if r == c {
                let d = a.at(r, r) - s;
                if d <= 0.0 {
                    return Err("the matrix is not positive definite".into());
                }
                l.set(r, c, d.sqrt());
            } else {
                l.set(r, c, (a.at(r, c) - s) / l.at(c, c));
            }
        }
        mstep(t, || format!("row {r} of L"), &l, (r, r));
    }
    let mut y = vec![0.0; n];
    for r in 0..n {
        y[r] = (b[r] - (0..r).map(|k| l.at(r, k) * y[k]).sum::<f64>()) / l.at(r, r);
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        x[r] = (y[r] - (r + 1..n).map(|k| l.at(k, r) * x[k]).sum::<f64>()) / l.at(r, r);
    }
    sol(i, x, None)
}

pub fn qr_mgs(a: &Mat, t: &mut Tracer) -> (Mat, Mat) {
    let (m, n) = (a.r, a.c);
    let mut q = a.clone();
    let mut r = Mat::new(n, n);
    for k in 0..n {
        let nrm = (0..m).map(|i| q.at(i, k).powi(2)).sum::<f64>().sqrt();
        r.set(k, k, nrm);
        for i in 0..m {
            q.set(i, k, if nrm > 0.0 { q.at(i, k) / nrm } else { 0.0 });
        }
        for j in k + 1..n {
            let d: f64 = (0..m).map(|i| q.at(i, k) * q.at(i, j)).sum();
            r.set(k, j, d);
            for i in 0..m {
                q.set(i, j, q.at(i, j) - d * q.at(i, k));
                t.op(1);
            }
        }
        mstep(t, || format!("column {k} orthonormalised"), &q, (0, k));
    }
    (q, r)
}

fn qr_solve(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = ab(i)?;
    let n = a.r;
    let (q, r) = qr_mgs(&a, t);
    let qtb: Vec<f64> = (0..n).map(|k| (0..n).map(|i| q.at(i, k) * b[i]).sum()).collect();
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        x[k] = (qtb[k] - (k + 1..n).map(|j| r.at(k, j) * x[j]).sum::<f64>()) / r.at(k, k);
    }
    sol(i, x, None)
}

fn iterate(i: &Input, t: &mut Tracer, name: &str, kind: u8) -> Res {
    let (a, b) = ab(i)?;
    let n = a.r;
    let w = i.p("omega", 1.25);
    let mut x = vec![0.0; n];
    for it in 0..10_000 {
        let old = x.clone();
        for r in 0..n {
            let s: f64 = (0..n).filter(|&c| c != r).map(|c| a.at(r, c) * if kind == 0 { old[c] } else { x[c] }).sum();
            t.op(n as u64);
            let gs = (b[r] - s) / a.at(r, r);
            x[r] = if kind == 2 { (1.0 - w) * x[r] + w * gs } else { gs };
        }
        let d: f64 = x.iter().zip(&old).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        t.lazy(|| format!("{name} sweep {}: change {d:.2e}", it + 1), || Frame::arr(&x, &[], &[]));
        if d < 1e-13 {
            return sol(i, x, Some(it + 1));
        }
        if !d.is_finite() {
            return Err("diverged (the matrix is not diagonally dominant enough)".into());
        }
    }
    sol(i, x, Some(10_000))
}

fn jacobi_it(i: &Input, t: &mut Tracer) -> Res {
    iterate(i, t, "Jacobi", 0)
}
fn gauss_seidel(i: &Input, t: &mut Tracer) -> Res {
    iterate(i, t, "Gauss–Seidel", 1)
}
fn sor(i: &Input, t: &mut Tracer) -> Res {
    iterate(i, t, "SOR", 2)
}

fn conj_grad(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = ab(i)?;
    let n = a.r;
    let mv = |v: &[f64], t: &mut Tracer| -> Vec<f64> {
        t.op((n * n) as u64);
        (0..n).map(|r| (0..n).map(|c| a.at(r, c) * v[c]).sum()).collect()
    };
    let mut x = vec![0.0; n];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rs: f64 = r.iter().map(|v| v * v).sum();
    for it in 0..10 * n {
        if rs.sqrt() < 1e-13 {
            return sol(i, x, Some(it));
        }
        let ap = mv(&p, t);
        let alpha = rs / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>();
        for k in 0..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let nr: f64 = r.iter().map(|v| v * v).sum();
        for k in 0..n {
            p[k] = r[k] + nr / rs * p[k];
        }
        rs = nr;
        t.lazy(|| format!("iteration {}: |r| = {:.2e}", it + 1, rs.sqrt()), || Frame::arr(&x, &[], &[]));
    }
    sol(i, x, Some(10 * n))
}

fn thomas(i: &Input, t: &mut Tracer) -> Res {
    // Tridiagonal part of the matrix.
    let (a, b) = ab(i)?;
    let n = a.r;
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    for k in 0..n {
        let lo = if k > 0 { a.at(k, k - 1) } else { 0.0 };
        let up = if k + 1 < n { a.at(k, k + 1) } else { 0.0 };
        let den = a.at(k, k) - lo * if k > 0 { c[k - 1] } else { 0.0 };
        c[k] = up / den;
        d[k] = (b[k] - lo * if k > 0 { d[k - 1] } else { 0.0 }) / den;
        t.op(1);
        t.lazy(|| format!("forward sweep {k}"), || Frame::arr(&d, &[k], &[]));
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        x[k] = d[k] - if k + 1 < n { c[k] * x[k + 1] } else { 0.0 };
    }
    // Residual against the tridiagonal part.
    let res = (0..n).map(|r| {
        let s: f64 = (r.saturating_sub(1)..(r + 2).min(n)).map(|c| a.at(r, c) * x[c]).sum();
        (s - b[r]).powi(2)
    }).sum::<f64>().sqrt();
    Ok(obj! { "x" => nums_json(&x), "residual_tridiagonal" => res })
}

fn power_iteration(i: &Input, t: &mut Tracer) -> Res {
    let (a, _) = ab(i)?;
    let n = a.r;
    let mut v = vec![1.0; n];
    let mut lam = 0.0;
    for it in 0..5000 {
        let w: Vec<f64> = (0..n).map(|r| (0..n).map(|c| a.at(r, c) * v[c]).sum()).collect();
        t.op((n * n) as u64);
        let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nl = v.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>();
        v = w.iter().map(|x| x / nrm).collect();
        t.lazy(|| format!("iteration {}: λ ≈ {nl:.10}", it + 1), || Frame::arr(&v, &[], &[]));
        if (nl - lam).abs() < 1e-13 * nl.abs().max(1.0) {
            return Ok(obj! { "eigenvalue" => nl, "vector" => nums_json(&v), "iterations" => it + 1 });
        }
        lam = nl;
    }
    Ok(obj! { "eigenvalue" => lam, "vector" => nums_json(&v), "iterations" => 5000 })
}

fn inverse_iteration(i: &Input, t: &mut Tracer) -> Res {
    // Smallest-magnitude eigenvalue (shift 0) via LU solves.
    let (a, _) = ab(i)?;
    let n = a.r;
    let (m, p) = lu(&a, t)?;
    let solve = |b: &[f64]| {
        let mut y = vec![0.0; n];
        for r in 0..n {
            y[r] = b[p[r]] - (0..r).map(|k| m.at(r, k) * y[k]).sum::<f64>();
        }
        let mut x = vec![0.0; n];
        for r in (0..n).rev() {
            x[r] = (y[r] - (r + 1..n).map(|k| m.at(r, k) * x[k]).sum::<f64>()) / m.at(r, r);
        }
        x
    };
    let mut v = vec![1.0; n];
    let mut lam = 0.0;
    for it in 0..5000 {
        let w = solve(&v);
        t.op((n * n) as u64);
        let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        v = w.iter().map(|x| x / nrm).collect();
        let av: Vec<f64> = (0..n).map(|r| (0..n).map(|c| a.at(r, c) * v[c]).sum()).collect();
        let nl: f64 = v.iter().zip(&av).map(|(a, b)| a * b).sum();
        t.lazy(|| format!("iteration {}: λ ≈ {nl:.10}", it + 1), || Frame::arr(&v, &[], &[]));
        if (nl - lam).abs() < 1e-13 * nl.abs().max(1.0) {
            return Ok(obj! { "eigenvalue" => nl, "iterations" => it + 1 });
        }
        lam = nl;
    }
    Ok(obj! { "eigenvalue" => lam, "iterations" => 5000 })
}

pub fn jacobi_eigen(a: &Mat, t: &mut Tracer) -> Vec<f64> {
    let n = a.r;
    let mut m = a.clone();
    for sweep in 0..100 {
        let off: f64 = (0..n).flat_map(|r| (0..n).filter(move |&c| c != r).map(move |c| (r, c))).map(|(r, c)| m.at(r, c).powi(2)).sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if m.at(p, q).abs() < 1e-300 {
                    continue;
                }
                let th = (m.at(q, q) - m.at(p, p)) / (2.0 * m.at(p, q));
                let tt = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let tt = if th == 0.0 { 1.0 } else { tt };
                let c = 1.0 / (tt * tt + 1.0).sqrt();
                let s = tt * c;
                for k in 0..n {
                    let (mkp, mkq) = (m.at(k, p), m.at(k, q));
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let (mpk, mqk) = (m.at(p, k), m.at(q, k));
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                t.op(4 * n as u64);
            }
        }
        mstep(t, || format!("sweep {}: off-diagonal {off:.2e}", sweep + 1), &m, (0, 0));
    }
    let mut ev: Vec<f64> = (0..n).map(|k| m.at(k, k)).collect();
    ev.sort_by(|a, b| b.total_cmp(a));
    ev
}

fn jacobi_eig(i: &Input, t: &mut Tracer) -> Res {
    let (a, _) = ab(i)?;
    if (0..a.r).any(|r| (0..a.r).any(|c| (a.at(r, c) - a.at(c, r)).abs() > 1e-12)) {
        return Err("the Jacobi eigenvalue method needs a symmetric matrix".into());
    }
    let ev = jacobi_eigen(&a, t);
    Ok(obj! { "eigenvalues" => nums_json(&ev) })
}

fn rayleigh(i: &Input, t: &mut Tracer) -> Res {
    let (a, _) = ab(i)?;
    let n = a.r;
    let mut v: Vec<f64> = (0..n).map(|k| 1.0 + k as f64 * 0.1).collect();
    let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= nv);
    let rq = |v: &[f64]| -> f64 { (0..n).map(|r| v[r] * (0..n).map(|c| a.at(r, c) * v[c]).sum::<f64>()).sum() };
    let mut mu = rq(&v);
    for it in 0..100 {
        let mut s = a.clone();
        for k in 0..n {
            s.set(k, k, s.at(k, k) - mu);
        }
        let w = match lu(&s, &mut Tracer::quiet()) {
            Ok((m, p)) => {
                let mut y = vec![0.0; n];
                for r in 0..n {
                    y[r] = v[p[r]] - (0..r).map(|k| m.at(r, k) * y[k]).sum::<f64>();
                }
                let mut x = vec![0.0; n];
                for r in (0..n).rev() {
                    x[r] = (y[r] - (r + 1..n).map(|k| m.at(r, k) * x[k]).sum::<f64>()) / m.at(r, r);
                }
                x
            }
            Err(_) => return Ok(obj! { "eigenvalue" => mu, "iterations" => it }),
        };
        t.op((n * n * n) as u64);
        let nw = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !nw.is_finite() {
            return Ok(obj! { "eigenvalue" => mu, "iterations" => it });
        }
        v = w.iter().map(|x| x / nw).collect();
        let nm = rq(&v);
        t.lazy(|| format!("μ = {nm:.14}"), || Frame::arr(&v, &[], &[]));
        if (nm - mu).abs() < 1e-14 * nm.abs().max(1.0) {
            return Ok(obj! { "eigenvalue" => nm, "iterations" => it + 1 });
        }
        mu = nm;
    }
    Ok(obj! { "eigenvalue" => mu, "iterations" => 100 })
}

// ---------- FFT and signals ----------

pub fn fft_in(re: &mut [f64], im: &mut [f64], inv: bool, t: &mut Tracer) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * std::f64::consts::PI / len as f64 * if inv { 1.0 } else { -1.0 };
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
                t.op(1);
            }
        }
        let mag: Vec<f64> = re.iter().zip(im.iter()).map(|(a, b)| (a * a + b * b).sqrt()).collect();
        t.lazy(|| format!("butterflies of size {len}"), || Frame::arr(&mag, &[], &[]));
        len <<= 1;
    }
    if inv {
        for k in 0..n {
            re[k] /= n as f64;
            im[k] /= n as f64;
        }
    }
}

fn signal(i: &Input) -> Vec<f64> {
    if i.nums.is_empty() {
        (0..32).map(|k| (k as f64 * 0.4).sin()).collect()
    } else {
        i.nums.clone()
    }
}

fn spectrum_out(re: &[f64], im: &[f64]) -> Res {
    Ok(obj! { "re" => nums_json(re), "im" => nums_json(im), "magnitude" => nums_json(&re.iter().zip(im).map(|(a, b)| (a * a + b * b).sqrt()).collect::<Vec<_>>()) })
}

fn fft(i: &Input, t: &mut Tracer) -> Res {
    let mut re = signal(i);
    let n = re.len().next_power_of_two();
    re.resize(n, 0.0);
    let mut im = vec![0.0; n];
    fft_in(&mut re, &mut im, false, t);
    spectrum_out(&re, &im)
}

fn dft(i: &Input, t: &mut Tracer) -> Res {
    let mut x = signal(i);
    let n = x.len().next_power_of_two();
    x.resize(n, 0.0);
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for k in 0..n {
        for j in 0..n {
            let a = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
            re[k] += x[j] * a.cos();
            im[k] += x[j] * a.sin();
            t.op(1);
        }
        let mag: Vec<f64> = re.iter().zip(&im).map(|(a, b)| (a * a + b * b).sqrt()).collect();
        t.lazy(|| format!("frequency {k}"), || Frame::arr(&mag, &[k], &[]));
    }
    spectrum_out(&re, &im)
}

fn ifft_round(i: &Input, t: &mut Tracer) -> Res {
    let mut re = signal(i);
    let n0 = re.len();
    let n = n0.next_power_of_two();
    re.resize(n, 0.0);
    let orig = re.clone();
    let mut im = vec![0.0; n];
    fft_in(&mut re, &mut im, false, t);
    fft_in(&mut re, &mut im, true, t);
    let err = re.iter().zip(&orig).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    Ok(obj! { "max_error" => err, "signal" => nums_json(&re[..n0]) })
}

fn convolution(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let h: Vec<f64> = if i.rhs.is_empty() { vec![0.25, 0.5, 0.25] } else { i.rhs.clone() };
    let mut y = vec![0.0; x.len() + h.len() - 1];
    for n in 0..y.len() {
        for k in 0..h.len() {
            if n >= k && n - k < x.len() {
                y[n] += h[k] * x[n - k];
                t.op(1);
            }
        }
        t.lazy(|| format!("output {n}"), || Frame::arr(&y, &[n], &[]));
    }
    Ok(obj! { "y" => nums_json(&y) })
}

fn fft_convolution(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let h: Vec<f64> = if i.rhs.is_empty() { vec![0.25, 0.5, 0.25] } else { i.rhs.clone() };
    let m = x.len() + h.len() - 1;
    let n = m.next_power_of_two();
    let (mut ar, mut ai) = (x.clone(), vec![0.0; n]);
    ar.resize(n, 0.0);
    let (mut br, mut bi) = (h.clone(), vec![0.0; n]);
    br.resize(n, 0.0);
    fft_in(&mut ar, &mut ai, false, t);
    fft_in(&mut br, &mut bi, false, t);
    let mut cr: Vec<f64> = (0..n).map(|k| ar[k] * br[k] - ai[k] * bi[k]).collect();
    let mut ci: Vec<f64> = (0..n).map(|k| ar[k] * bi[k] + ai[k] * br[k]).collect();
    fft_in(&mut cr, &mut ci, true, t);
    Ok(obj! { "y" => nums_json(&cr[..m]) })
}

fn moving_average(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let w = (i.p("window", 4.0) as usize).max(1);
    let mut y = Vec::new();
    let mut s = 0.0;
    for k in 0..x.len() {
        s += x[k];
        if k >= w {
            s -= x[k - w];
        }
        t.op(2);
        y.push(s / (k + 1).min(w) as f64);
        t.lazy(|| format!("sample {k}"), || Frame::arr(&y, &[k], &[]));
    }
    Ok(obj! { "y" => nums_json(&y) })
}

fn ema(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let a = i.p("alpha", 0.3);
    let mut y = Vec::new();
    let mut s = x.first().copied().unwrap_or(0.0);
    for (k, &v) in x.iter().enumerate() {
        s = a * v + (1.0 - a) * s;
        t.op(1);
        y.push(s);
        t.lazy(|| format!("sample {k}"), || Frame::arr(&y, &[k], &[]));
    }
    Ok(obj! { "y" => nums_json(&y) })
}

fn fir_lowpass(i: &Input, t: &mut Tracer) -> Res {
    // Windowed-sinc low-pass (Hamming window), applied by direct convolution.
    let x = signal(i);
    let fc = i.p("cutoff", 0.1);
    let taps = (i.p("taps", 21.0) as usize) | 1;
    let m = (taps - 1) as f64;
    let mut h: Vec<f64> = (0..taps).map(|k| {
        let n = k as f64 - m / 2.0;
        let s = if n == 0.0 { 2.0 * fc } else { (2.0 * std::f64::consts::PI * fc * n).sin() / (std::f64::consts::PI * n) };
        s * (0.54 - 0.46 * (2.0 * std::f64::consts::PI * k as f64 / m).cos())
    }).collect();
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= sum);
    let mut y = vec![0.0; x.len()];
    for n in 0..x.len() {
        for k in 0..taps {
            if n >= k {
                y[n] += h[k] * x[n - k];
                t.op(1);
            }
        }
        t.lazy(|| format!("sample {n}"), || Frame::arr(&y, &[n], &[]));
    }
    Ok(obj! { "y" => nums_json(&y), "taps" => nums_json(&h) })
}

fn biquad(i: &Input, t: &mut Tracer) -> Res {
    // RBJ low-pass biquad (direct form I).
    let x = signal(i);
    let f0 = i.p("cutoff", 0.1);
    let q = i.p("q", std::f64::consts::FRAC_1_SQRT_2);
    let w0 = 2.0 * std::f64::consts::PI * f0;
    let al = w0.sin() / (2.0 * q);
    let (b0, b1, b2) = ((1.0 - w0.cos()) / 2.0, 1.0 - w0.cos(), (1.0 - w0.cos()) / 2.0);
    let (a0, a1, a2) = (1.0 + al, -2.0 * w0.cos(), 1.0 - al);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    let mut y = Vec::new();
    for (k, &v) in x.iter().enumerate() {
        let o = (b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
        x2 = x1;
        x1 = v;
        y2 = y1;
        y1 = o;
        t.op(5);
        y.push(o);
        t.lazy(|| format!("sample {k}"), || Frame::arr(&y, &[k], &[]));
    }
    Ok(obj! { "y" => nums_json(&y), "dc_gain" => (b0 + b1 + b2) / (a0 + a1 + a2) })
}

fn goertzel(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let n = x.len();
    let k = i.p("bin", 2.0);
    let w = 2.0 * std::f64::consts::PI * k / n as f64;
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for (j, &v) in x.iter().enumerate() {
        let s = v + c * s1 - s2;
        s2 = s1;
        s1 = s;
        t.op(1);
        t.lazy(|| format!("sample {j}"), || Frame::Table { rows: vec![("s1".into(), format!("{s1:.6}")), ("s2".into(), format!("{s2:.6}"))], hi: vec![] });
    }
    let re = s1 - s2 * w.cos();
    let im = s2 * w.sin();
    Ok(obj! { "magnitude" => (re * re + im * im).sqrt() })
}

fn autocorr(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n.max(1) as f64;
    let var: f64 = x.iter().map(|v| (v - mean).powi(2)).sum();
    let mut r = Vec::new();
    for lag in 0..n.min(64) {
        let s: f64 = (0..n - lag).map(|k| (x[k] - mean) * (x[k + lag] - mean)).sum();
        t.op((n - lag) as u64);
        r.push(if var > 0.0 { s / var } else { 0.0 });
        t.lazy(|| format!("lag {lag}"), || Frame::arr(&r, &[lag], &[]));
    }
    Ok(obj! { "acf" => nums_json(&r) })
}

fn median_filter(i: &Input, t: &mut Tracer) -> Res {
    let x = signal(i);
    let w = (i.p("window", 3.0) as usize) | 1;
    let h = w / 2;
    let mut y = Vec::new();
    for k in 0..x.len() {
        let mut win: Vec<f64> = x[k.saturating_sub(h)..(k + h + 1).min(x.len())].to_vec();
        win.sort_by(f64::total_cmp);
        t.op(win.len() as u64);
        y.push(win[win.len() / 2]);
        t.lazy(|| format!("sample {k}"), || Frame::arr(&y, &[k], &[]));
    }
    Ok(obj! { "y" => nums_json(&y) })
}

fn haar(i: &Input, t: &mut Tracer) -> Res {
    let mut x = signal(i);
    let n = x.len().next_power_of_two();
    x.resize(n, 0.0);
    let orig = x.clone();
    let mut len = n;
    while len > 1 {
        let mut tmp = x.clone();
        for k in 0..len / 2 {
            tmp[k] = (x[2 * k] + x[2 * k + 1]) / std::f64::consts::SQRT_2;
            tmp[len / 2 + k] = (x[2 * k] - x[2 * k + 1]) / std::f64::consts::SQRT_2;
            t.op(2);
        }
        x = tmp;
        t.lazy(|| format!("level of length {len}"), || Frame::arr(&x, &[], &(0..len / 2).collect::<Vec<_>>()));
        len /= 2;
    }
    // Inverse to check.
    let mut y = x.clone();
    let mut len = 2;
    while len <= n {
        let mut tmp = y.clone();
        for k in 0..len / 2 {
            tmp[2 * k] = (y[k] + y[len / 2 + k]) / std::f64::consts::SQRT_2;
            tmp[2 * k + 1] = (y[k] - y[len / 2 + k]) / std::f64::consts::SQRT_2;
        }
        y = tmp;
        len *= 2;
    }
    let err = y.iter().zip(&orig).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    Ok(obj! { "coefficients" => nums_json(&x), "inverse_error" => err })
}

// ---------- interpolation ----------

fn nodes(i: &Input) -> Vec<[f64; 2]> {
    if i.pts.len() >= 2 {
        let mut p = i.pts.clone();
        p.sort_by(|a, b| a[0].total_cmp(&b[0]));
        p.dedup_by(|a, b| a[0] == b[0]);
        p
    } else {
        (0..6).map(|k| [k as f64, (k as f64).sin()]).collect()
    }
}

fn interp_curve(p: &[[f64; 2]], f: &dyn Fn(f64) -> f64) -> Vec<[f64; 2]> {
    let (a, b) = (p[0][0], p[p.len() - 1][0]);
    (0..=100).map(|j| {
        let x = a + (b - a) * j as f64 / 100.0;
        [x, f(x)]
    }).collect()
}

fn lagrange(i: &Input, t: &mut Tracer) -> Res {
    let p = nodes(i);
    let f = |x: f64| -> f64 {
        p.iter().enumerate().map(|(j, pj)| pj[1] * p.iter().enumerate().filter(|&(k, _)| k != j).map(|(_, pk)| (x - pk[0]) / (pj[0] - pk[0])).product::<f64>()).sum()
    };
    t.op((p.len() * p.len()) as u64);
    let xq = i.p("x", 2.5);
    t.step("interpolating polynomial", Frame::Series { xy: interp_curve(&p, &f), marks: p.clone() });
    Ok(obj! { "value" => f(xq), "x" => xq })
}

fn newton_dd(i: &Input, t: &mut Tracer) -> Res {
    let p = nodes(i);
    let n = p.len();
    let mut c: Vec<f64> = p.iter().map(|q| q[1]).collect();
    for j in 1..n {
        for k in (j..n).rev() {
            c[k] = (c[k] - c[k - 1]) / (p[k][0] - p[k - j][0]);
            t.op(1);
        }
        t.lazy(|| format!("divided differences of order {j}"), || Frame::arr(&c, &[j], &[]));
    }
    let f = |x: f64| {
        let mut v = c[n - 1];
        for k in (0..n - 1).rev() {
            v = v * (x - p[k][0]) + c[k];
        }
        v
    };
    let xq = i.p("x", 2.5);
    t.step("Newton form", Frame::Series { xy: interp_curve(&p, &f), marks: p.clone() });
    Ok(obj! { "value" => f(xq), "coefficients" => nums_json(&c) })
}

fn cubic_spline(i: &Input, t: &mut Tracer) -> Res {
    // Natural cubic spline: tridiagonal system for second derivatives.
    let p = nodes(i);
    let n = p.len();
    let h: Vec<f64> = (0..n - 1).map(|k| p[k + 1][0] - p[k][0]).collect();
    let mut m = vec![0.0; n];
    if n > 2 {
        let k = n - 2;
        let mut diag = vec![0.0; k];
        let mut rhs = vec![0.0; k];
        for j in 0..k {
            diag[j] = 2.0 * (h[j] + h[j + 1]);
            rhs[j] = 6.0 * ((p[j + 2][1] - p[j + 1][1]) / h[j + 1] - (p[j + 1][1] - p[j][1]) / h[j]);
        }
        for j in 1..k {
            let w = h[j] / diag[j - 1];
            diag[j] -= w * h[j];
            rhs[j] -= w * rhs[j - 1];
            t.op(1);
        }
        m[k] = rhs[k - 1] / diag[k - 1];
        for j in (0..k - 1).rev() {
            m[j + 1] = (rhs[j] - h[j + 1] * m[j + 2]) / diag[j];
        }
    }
    let f = |x: f64| {
        let j = (0..n - 1).find(|&j| x <= p[j + 1][0]).unwrap_or(n - 2);
        let (a, b) = (p[j + 1][0] - x, x - p[j][0]);
        m[j] * a.powi(3) / (6.0 * h[j]) + m[j + 1] * b.powi(3) / (6.0 * h[j]) + (p[j][1] / h[j] - m[j] * h[j] / 6.0) * a + (p[j + 1][1] / h[j] - m[j + 1] * h[j] / 6.0) * b
    };
    let xq = i.p("x", 2.5);
    t.step("natural cubic spline", Frame::Series { xy: interp_curve(&p, &f), marks: p.clone() });
    Ok(obj! { "value" => f(xq), "second_derivatives" => nums_json(&m) })
}

fn polyfit(i: &Input, t: &mut Tracer) -> Res {
    // Least squares by normal equations (degree parameter).
    let p = if i.pts.len() >= 2 { i.pts.clone() } else { nodes(i) };
    let d = (i.p("degree", 2.0) as usize).min(p.len().saturating_sub(1)).min(8);
    let m = d + 1;
    let mut a = Mat::new(m, m);
    let mut b = vec![0.0; m];
    for q in &p {
        for r in 0..m {
            b[r] += q[1] * q[0].powi(r as i32);
            for c in 0..m {
                a.set(r, c, a.at(r, c) + q[0].powi((r + c) as i32));
                t.op(1);
            }
        }
    }
    let inp = Input { mat: a, rhs: b, ..Default::default() };
    let s = gauss(&inp, t)?;
    let coef: Vec<f64> = s.get("x").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
    let f = |x: f64| coef.iter().rev().fold(0.0, |acc, c| acc * x + c);
    let mut sorted = p.clone();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
    t.step("least-squares fit", Frame::Series { xy: interp_curve(&sorted, &f), marks: p.clone() });
    let rss: f64 = p.iter().map(|q| (f(q[0]) - q[1]).powi(2)).sum();
    Ok(obj! { "coefficients" => nums_json(&coef), "rss" => rss })
}

fn horner(i: &Input, t: &mut Tracer) -> Res {
    let c = if i.nums.is_empty() { vec![2.0, -6.0, 2.0, -1.0] } else { i.nums.clone() };
    let x = i.p("x", 3.0);
    let mut v = 0.0;
    for (k, &a) in c.iter().enumerate() {
        v = v * x + a;
        t.op(2);
        t.lazy(|| format!("after coefficient {k}: {v}"), || Frame::arr(&c, &[k], &[]));
    }
    Ok(obj! { "value" => v })
}

pub fn entries() -> Vec<Entry> {
    let nt = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "number theory", problem, Kind::Table, Shape::Params, time, "1", fun);
    let sv = |id: &str, name: &str, time: &str, space: &str, fun| e(id, name, "number theory", "primes up to n", Kind::Grid, Shape::Params, time, space, fun).param("limit", 100.0, 2.0, 10_000_000.0, "largest number");
    let rt = |id: &str, name: &str, time: &str, fun| e(id, name, "numerical", "root finding", Kind::Series, Shape::Params, time, "1", fun).param("f", 0.0, 0.0, 3.0, "function: 0 x³−2x−5, 1 cos x − x, 2 eˣ−3, 3 x²−2");
    let ig = |id: &str, name: &str, time: &str, fun| e(id, name, "numerical", "integration", Kind::Series, Shape::Params, time, "1", fun).param("f", 0.0, 0.0, 2.0, "integrand: 0 sin x, 1 eˣ, 2 1/(1+x²)").param("a", 0.0, -10.0, 10.0, "from").param("b", std::f64::consts::PI, -10.0, 10.0, "to");
    let od = |id: &str, name: &str, fun| e(id, name, "numerical", "ODE", Kind::Series, Shape::Params, "n", "1", fun).param("lambda", -1.0, -50.0, 5.0, "y' = λy").param("T", 2.0, 0.1, 20.0, "end time").param("steps", 20.0, 1.0, 10000.0, "steps");
    let la = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "numerical", problem, Kind::Matrix, Shape::Matrix, time, "n^2", fun);
    let sg = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "signal processing", problem, Kind::Array, Shape::Matrix, time, "n", fun);
    let ip = |id: &str, name: &str, time: &str, fun| e(id, name, "numerical", "interpolation", Kind::Series, Shape::Points, time, "n", fun);
    vec![
        nt("euclid-gcd", "Euclid's algorithm (gcd)", "greatest common divisor", "log n", euclid).param("a", 1071.0, 0.0, 1e15, "a").param("b", 462.0, 0.0, 1e15, "b").about("The largest number dividing both: replace the pair (a, b) by (b, a mod b) until b is 0. | Remainder sequence. | O(log min(a, b)) steps (Lamé: worst on consecutive Fibonacci numbers).").refs("Euclid, Elements VII.2 (c. 300 BC); Lamé, 1844").related("binary-gcd,extended-euclid").eq(r"\gcd(a,b)=\gcd(b,\,a\bmod b)"),
        nt("binary-gcd", "Binary gcd (Stein)", "greatest common divisor", "log n", stein).param("a", 1071.0, 0.0, 1e15, "a").param("b", 462.0, 0.0, 1e15, "b").about("gcd with only halving, subtraction and comparison. | Strip common powers of two, subtract odd parts. | O(log² n) bit operations.").refs("Stein, J. Comp. Physics 1, 1967").related("euclid-gcd"),
        nt("extended-euclid", "Extended Euclid", "Bézout coefficients", "log n", ext_euclid).param("a", 240.0, 0.0, 1e15, "a").param("b", 46.0, 0.0, 1e15, "b").about("Finds x, y with a·x + b·y = gcd(a, b). | Carries coefficients along the remainder sequence. | O(log n).").refs("Knuth, TAOCP vol. 2, §4.5.2").related("euclid-gcd,mod-inverse").eq(r"ax+by=\gcd(a,b)"),
        nt("mod-inverse", "Modular inverse", "modular inverse", "log n", mod_inverse).param("a", 3.0, 0.0, 1e15, "a").param("m", 11.0, 1.0, 1e15, "modulus").about("The number that undoes multiplication by a modulo m. | Extended Euclid. | Exists iff gcd(a, m) = 1.").refs("Knuth, TAOCP vol. 2").related("extended-euclid"),
        nt("modexp", "Modular exponentiation (square and multiply)", "modular power", "log n", modexp).param("base", 4.0, 0.0, 1e15, "base").param("exp", 13.0, 0.0, 1e18, "exponent").param("mod", 497.0, 1.0, 1e18, "modulus").about("Computes bᵉ mod m with about log₂ e squarings. | Scan the exponent's bits from the right. | O(log e) multiplications.").refs("Knuth, TAOCP vol. 2, §4.6.3; al-Kashi").related("miller-rabin,rsa-toy").eq(r"b^{e}=\prod_{i:e_i=1}b^{2^i}"),
        sv("sieve-eratosthenes", "Sieve of Eratosthenes", "n log log n", "n", eratosthenes).about("Lists primes by crossing out multiples of each prime, starting at its square. | Boolean array. | O(n log log n).").refs("Nicomachus, Introduction to Arithmetic (c. 100 AD)").related("linear-sieve,segmented-sieve").eq(r"\sum_{p\le\sqrt n}\frac{n}{p}=O(n\log\log n)"),
        sv("linear-sieve", "Linear sieve (Euler)", "n", "n", linear_sieve).about("A sieve that crosses out each composite exactly once, by its smallest prime factor. | Least-prime-factor array. | Θ(n).").refs("Gries & Misra, CACM 21(12), 1978").related("sieve-eratosthenes"),
        sv("segmented-sieve", "Segmented sieve", "n log log n", "sqrt n", segmented_sieve).about("Sieves in blocks of about √n numbers, so memory stays small. | Base primes up to √n, then each segment. | O(n log log n) time, O(√n) memory.").refs("Bays & Hudson, BIT 17, 1977").related("sieve-eratosthenes"),
        nt("trial-division", "Trial division factorisation", "factorisation", "sqrt n", factor_trial).param("n", 360.0, 1.0, 1e15, "number").about("Breaks a number into primes by trying divisors 2, 3, 5, 7, … up to √n. | Divide out each factor fully. | O(√n).").refs("Fibonacci, Liber Abaci, 1202").related("pollard-rho"),
        nt("miller-rabin", "Miller–Rabin primality (deterministic 64-bit)", "primality", "log^3 n", miller_rabin).param("n", 561.0, 0.0, 1.8e19, "number").about("Tests primality by checking square roots of 1 modulo n. | Bases 2..37 make it exact for every 64-bit n. | O(k log³ n).").refs("Miller, JCSS 13, 1976; Rabin, J. Number Theory 12, 1980").related("fermat-test,modexp"),
        nt("fermat-test", "Fermat primality test", "primality (probable)", "log^3 n", fermat).param("n", 561.0, 0.0, 1.8e19, "number").about("If aⁿ⁻¹ mod n is not 1, n is certainly composite. | Bases 2, 3, 5, 7, 11. | Fooled by Carmichael numbers.").refs("Fermat's little theorem, 1640").related("miller-rabin"),
        nt("pollard-rho", "Pollard's rho factorisation", "factorisation", "n^0.25", pollard_rho).param("n", 8051.0, 4.0, 1.8e19, "number").about("Finds a factor by walking a pseudo-random sequence until two values collide modulo a factor. | Floyd cycle detection on x² + c, gcd with n. | Expected O(n^{1/4}).").refs("Pollard, BIT 15, 1975").related("trial-division,floyd-cycle"),
        e("crt", "Chinese remainder theorem", "number theory", "simultaneous congruences", Kind::Table, Shape::Nums, "k log n", "1", crt).about("Finds x from its remainders by several moduli. | Merge congruences pairwise with extended Euclid (non-coprime allowed). Numbers are pairs (r, m). | O(k log M).").refs("Sunzi Suanjing (3rd–5th c.); Gauss, Disquisitiones, 1801").related("extended-euclid"),
        nt("euler-totient", "Euler's totient", "totient", "sqrt n", totient).param("n", 36.0, 1.0, 1e15, "number").about("How many numbers up to n share no factor with n. | φ(n) = n ∏ (1 − 1/p) over prime factors. | O(√n).").refs("Euler, 1763").related("trial-division").eq(r"\varphi(n)=n\prod_{p\mid n}\left(1-\frac1p\right)"),
        nt("lucas-lehmer", "Lucas–Lehmer test", "Mersenne primality", "p^2", lucas_lehmer).param("p", 13.0, 2.0, 61.0, "exponent").about("Decides whether 2ᵖ − 1 is prime with the sequence s → s² − 2. | p − 2 squarings modulo M_p. | How record primes are found (GIMPS).").refs("Lucas, 1878; Lehmer, 1930").related("miller-rabin"),
        nt("baby-step-giant-step", "Baby-step giant-step", "discrete logarithm", "sqrt n", bsgs).param("g", 2.0, 1.0, 1e12, "base").param("h", 22.0, 0.0, 1e12, "target").param("p", 29.0, 2.0, 1e12, "modulus").about("Solves gˣ ≡ h (mod p) by meeting in the middle. | Table of g^j, then steps of g^(−m). | O(√p) time and memory.").refs("Shanks, 1971").related("modexp,diffie-hellman-toy"),
        nt("tonelli-shanks", "Tonelli–Shanks", "modular square root", "log^2 p", tonelli).param("n", 10.0, 0.0, 1e12, "number").param("p", 13.0, 3.0, 1e12, "odd prime").about("Square roots modulo a prime. | Factor p − 1 = Q·2^S, then fix the 2-power part. | O(log² p).").refs("Tonelli, 1891; Shanks, 1973").related("modexp"),
        nt("integer-sqrt", "Integer square root (Newton)", "integer square root", "log n", isqrt).param("n", 1_000_000_007.0, 0.0, 1.8e19, "number").about("⌊√n⌋ using only integer arithmetic. | Newton's iteration x ← (x + n/x)/2 from above. | O(log n) iterations, quadratic convergence.").refs("Heron of Alexandria; Crandall & Pomerance").related("newton").eq(r"x_{k+1}=\left\lfloor\frac{x_k+\lfloor n/x_k\rfloor}{2}\right\rfloor"),
        nt("fibonacci-doubling", "Fibonacci by fast doubling", "Fibonacci number", "log n", fib_doubling).param("n", 90.0, 0.0, 186.0, "index").about("The n-th Fibonacci number with about log n steps. | F(2k) = F(k)(2F(k+1) − F(k)), F(2k+1) = F(k)² + F(k+1)². | O(log n) multiplications.").refs("Knuth, TAOCP vol. 1 §1.2.8").related("fibonacci-memo").eq(r"F_{2k}=F_k(2F_{k+1}-F_k),\quad F_{2k+1}=F_k^2+F_{k+1}^2"),
        nt("josephus", "Josephus problem", "Josephus survivor", "n", josephus).param("n", 7.0, 1.0, 1e9, "people").param("k", 3.0, 1.0, 1e9, "step").about("People in a circle; every k-th leaves. Who is last? | J(m) = (J(m−1) + k) mod m. | Θ(n).").refs("Josephus (1st c.); Graham, Knuth & Patashnik, Concrete Mathematics").related("euclid-gcd"),
        nt("pascal-binomial", "Binomial coefficients (Pascal)", "binomial coefficient", "n^2", binomial).param("n", 10.0, 0.0, 66.0, "n").param("k", 3.0, 0.0, 66.0, "k").about("C(n, k) from Pascal's triangle: each entry is the sum of the two above. | Row by row. | Θ(n²) additions, exact up to n = 66.").refs("Pascal, 1654; Yang Hui, 1261").related("catalan-dp").eq(r"\binom{n}{k}=\binom{n-1}{k-1}+\binom{n-1}{k}"),
        nt("base-conversion", "Base conversion", "base conversion", "log n", base_convert).param("n", 255.0, 0.0, 1.8e19, "number").param("base", 2.0, 2.0, 36.0, "base").about("Writes a number in another base by repeated division. | Remainders are the digits, last first. | O(log_b n).").refs("Knuth, TAOCP vol. 2, §4.4").related("modexp"),
        nt("continued-fraction", "Continued fraction expansion", "rational approximation", "k", cont_frac).param("x", std::f64::consts::PI, -1e6, 1e6, "number").about("Best fractions approaching a number: π ≈ 22/7, 355/113. | Repeated floor and reciprocal; convergents by recurrence. | Each convergent is a best approximation.").refs("Euler, 1737; Khinchin, Continued Fractions").related("euclid-gcd"),
        rt("bisection", "Bisection method", "log n", bisection).param("a", 0.0, -100.0, 100.0, "left end").param("b", 3.0, -100.0, 100.0, "right end").about("Finds where a curve crosses zero by halving an interval that brackets the crossing. | Keep the half where the sign changes. | One bit per step: ⌈log₂((b−a)/ε)⌉ iterations.").refs("Burden & Faires, Numerical Analysis §2.1").related("regula-falsi,brent,newton").eq(r"|x_k-x^*|\le\frac{b-a}{2^{k}}"),
        rt("newton", "Newton's method", "log log n", newton).param("x0", 2.0, -100.0, 100.0, "start").about("Slides down the tangent line to where it hits zero, again and again. | x ← x − f(x)/f'(x). | Quadratic convergence near a simple root.").refs("Newton, 1669; Raphson, 1690").related("secant,halley,integer-sqrt").eq(r"x_{k+1}=x_k-\frac{f(x_k)}{f'(x_k)}"),
        rt("secant", "Secant method", "log log n", secant).param("a", 1.0, -100.0, 100.0, "first point").param("b", 3.0, -100.0, 100.0, "second point").about("Newton's method with the slope taken from the last two points. | No derivative needed. | Superlinear, order φ ≈ 1.618.").refs("Burden & Faires §2.3").related("newton,regula-falsi"),
        rt("regula-falsi", "Regula falsi (Illinois)", "log n", regula_falsi).param("a", 0.0, -100.0, 100.0, "left").param("b", 3.0, -100.0, 100.0, "right").about("Bracketing like bisection but cutting where the chord crosses zero. | Illinois tweak halves a stuck end. | Superlinear in practice, always bracketed.").refs("Dowell & Jarratt, BIT 11, 1971").related("bisection,secant"),
        rt("halley", "Halley's method", "log log n", halley).param("x0", 2.0, -100.0, 100.0, "start").about("Newton's method with curvature: cubic convergence. | Uses f, f', f''. | Order 3.").refs("Halley, 1694").related("newton"),
        e("fixed-point-iteration", "Fixed-point iteration (x = cos x)", "numerical", "fixed point", Kind::Series, Shape::Params, "log n", "1", fixed_point).param("x0", 1.0, -10.0, 10.0, "start").about("Presses cos on a calculator over and over: it settles at 0.739… | x ← g(x). | Linear convergence when |g'(x*)| < 1 (Banach).").refs("Banach, 1922; Dottie number").related("newton"),
        rt("brent", "Brent's method", "log n", brent).param("a", 0.0, -100.0, 100.0, "left").param("b", 3.0, -100.0, 100.0, "right").about("A safe and fast root finder mixing bisection, secant and inverse quadratic steps. | Falls back to bisection when a fast step misbehaves. | Guaranteed convergence; superlinear usually.").refs("Brent, Algorithms for Minimization without Derivatives, 1973").related("bisection,secant"),
        ig("trapezoid", "Trapezoidal rule", "n", trapezoid).param("n", 32.0, 1.0, 1e6, "panels").about("Area under a curve by trapezoids. | Composite rule with n panels. | Error O(h²).").refs("Burden & Faires §4.4").related("simpson,romberg").eq(r"\int_a^bf\approx h\left[\tfrac{f_0+f_n}{2}+\sum_{k=1}^{n-1}f_k\right]"),
        ig("simpson", "Simpson's rule", "n", simpson).param("n", 32.0, 2.0, 1e6, "panels (even)").about("Area by fitting parabolas through point triples. | Weights 1, 4, 2, 4, …, 1. | Error O(h⁴).").refs("Simpson, 1743").related("trapezoid,adaptive-simpson").eq(r"\int_a^bf\approx\frac h3\left[f_0+4f_1+2f_2+\dots+f_n\right]"),
        ig("romberg", "Romberg integration", "2^n", romberg).param("levels", 8.0, 1.0, 20.0, "levels").about("Trapezoid results at halving steps combined to cancel errors. | Richardson extrapolation table. | Error O(h^{2k}) at level k for smooth f.").refs("Romberg, 1955").related("trapezoid"),
        ig("gauss-legendre", "Gauss–Legendre quadrature (5 points)", "n", gauss_legendre).param("n", 2.0, 1.0, 1e5, "sub-intervals").about("Samples the curve at specially chosen points so 5 samples integrate degree-9 polynomials exactly. | Roots of P₅, weights from the Legendre polynomial. | Exact for degree ≤ 2k − 1.").refs("Gauss, 1814").related("simpson"),
        ig("adaptive-simpson", "Adaptive Simpson", "n", adaptive_simpson).param("tol", 1e-10, 1e-14, 1.0, "tolerance").about("Simpson's rule that splits only where the curve is hard. | Compare one panel with two halves; recurse. | Error controlled by the tolerance.").refs("Kuncir, CACM 5, 1962; Lyness, 1969").related("simpson"),
        ig("monte-carlo-integration", "Monte Carlo integration", "n", monte_carlo_int).param("n", 10000.0, 1.0, 1e7, "samples").about("Area as the average height at random points. | Uniform samples. | Error O(1/√n) regardless of dimension.").refs("Metropolis & Ulam, JASA 44, 1949").related("simpson,monte-carlo-pi"),
        od("euler-method", "Euler's method", euler_m).about("Steps along the slope: next = now + h·slope. | y_{n+1} = y_n + h f(t_n, y_n) on y' = λy. | First order: global error O(h).").refs("Euler, Institutiones Calculi Integralis, 1768").related("rk4,heun,backward-euler").eq(r"y_{n+1}=y_n+h\,f(t_n,y_n)"),
        od("heun", "Heun's method", heun).about("Euler step, then average the slopes at both ends. | Explicit trapezoidal rule. | Second order.").refs("Heun, 1900").related("euler-method,rk4"),
        od("midpoint-method", "Midpoint method", midpoint).about("Uses the slope halfway through the step. | RK2. | Second order.").refs("Runge, 1895").related("heun"),
        od("rk4", "Runge–Kutta 4", rk4).about("The classic workhorse: four slope samples per step. | k1..k4 weighted 1, 2, 2, 1. | Fourth order: error O(h⁴).").refs("Kutta, 1901").related("euler-method,rkf45").eq(r"y_{n+1}=y_n+\frac h6(k_1+2k_2+2k_3+k_4)"),
        od("backward-euler", "Backward (implicit) Euler", backward_euler).about("Uses the slope at the end of the step: stable for stiff problems. | Solves y_{n+1} = y_n + h λ y_{n+1}. | A-stable, first order.").refs("Hairer & Wanner, Solving ODEs II").related("euler-method"),
        e("rkf45", "Runge–Kutta–Fehlberg 4(5)", "numerical", "ODE", Kind::Series, Shape::Params, "n", "1", rkf45).param("lambda", -1.0, -50.0, 5.0, "y' = λy").param("T", 2.0, 0.1, 20.0, "end time").param("tol", 1e-8, 1e-14, 1e-2, "tolerance").about("RK with two estimates per step that picks the step size itself. | Embedded 4th/5th order pair. | Steps adapt to the tolerance.").refs("Fehlberg, NASA TR R-315, 1969").related("rk4"),
        la("gaussian-elimination", "Gaussian elimination (partial pivoting)", "linear system", "n^3", gauss).about("Solves equations by subtracting rows to make zeros below the diagonal, then back-substituting. | Partial pivoting for stability. | (2/3)n³ flops.").refs("Gauss, 1809; Golub & Van Loan §3.2").related("lu-decomposition,gauss-jordan-inverse,qr-decomposition").eq(r"A\mathbf x=\mathbf b\;\Rightarrow\;U\mathbf x=\mathbf c"),
        la("lu-decomposition", "LU decomposition", "linear system", "n^3", lu_solve).about("Splits a matrix into lower × upper triangles, so many right-hand sides solve fast. | Doolittle with partial pivoting PA = LU. | (2/3)n³ once, n² per solve.").refs("Banachiewicz, 1938; Turing, 1948").related("gaussian-elimination,cholesky").eq(r"PA=LU"),
        la("cholesky", "Cholesky decomposition", "linear system (SPD)", "n^3", cholesky).about("A = L Lᵀ for symmetric positive-definite matrices: half the work of LU. | Row by row square roots. | (1/3)n³ flops.").refs("Cholesky (Benoît, 1924)").related("lu-decomposition,conjugate-gradient").eq(r"A=LL^{\top}"),
        la("qr-decomposition", "QR (modified Gram–Schmidt)", "linear system", "n^3", qr_solve).about("Turns columns into perpendicular unit vectors (Q) and records how (R). | Modified Gram–Schmidt, then R x = Qᵀ b. | 2n³ flops; the basis of least squares.").refs("Schmidt, 1907; Björck, BIT 7, 1967").related("gaussian-elimination").eq(r"A=QR,\;Q^\top Q=I"),
        la("jacobi-iteration", "Jacobi iteration", "linear system", "k n^2", jacobi_it).about("Guesses all unknowns, then improves each from the others' old values. | Converges for diagonally dominant matrices. | O(n²) per sweep.").refs("Jacobi, 1845").related("gauss-seidel,sor"),
        la("gauss-seidel", "Gauss–Seidel", "linear system", "k n^2", gauss_seidel).about("Like Jacobi but uses new values as soon as they are known. | Usually twice as fast as Jacobi. | O(n²) per sweep.").refs("Seidel, 1874").related("jacobi-iteration,sor"),
        la("sor", "Successive over-relaxation", "linear system", "k n^2", sor).param("omega", 1.25, 0.1, 1.99, "relaxation factor ω").about("Gauss–Seidel that overshoots by a factor ω to converge faster. | x ← (1−ω)x + ω·GS(x). | Converges for SPD matrices with 0 < ω < 2.").refs("Young, 1950").related("gauss-seidel"),
        la("conjugate-gradient", "Conjugate gradient", "linear system (SPD)", "k n^2", conj_grad).about("Solves symmetric positive-definite systems by moving along mutually conjugate directions. | Exact in n steps in exact arithmetic. | Convergence depends on √κ.").refs("Hestenes & Stiefel, J. Res. NBS 49, 1952").related("cholesky,gradient-descent").eq(r"\alpha_k=\frac{r_k^\top r_k}{p_k^\top Ap_k}"),
        la("thomas-tridiagonal", "Thomas algorithm (tridiagonal)", "tridiagonal system", "n", thomas).about("Solves systems where each equation has only three neighbours. | Forward sweep, back substitution (uses the tridiagonal part). | Θ(n).").refs("Thomas, 1949").related("gaussian-elimination,cubic-spline"),
        la("determinant-lu", "Determinant via LU", "determinant", "n^3", determinant).about("The volume factor of a matrix from the product of U's diagonal. | Sign from the row swaps. | O(n³).").refs("Golub & Van Loan").related("lu-decomposition"),
        la("gauss-jordan-inverse", "Matrix inverse (Gauss–Jordan)", "matrix inverse", "n^3", gauss_jordan_inverse).about("Turns [A | I] into [I | A⁻¹] with row operations. | Full elimination above and below. | n³ flops.").refs("Jordan, 1888").related("gaussian-elimination"),
        la("power-iteration", "Power iteration", "eigenvalues", "k n^2", power_iteration).about("Multiplying by the matrix again and again lines a vector up with the dominant eigenvector. | Normalise each step; Rayleigh quotient. | Converges at rate |λ₂/λ₁|.").refs("von Mises & Pollaczek-Geiringer, 1929").related("inverse-iteration,pagerank,jacobi-eigenvalue").eq(r"v_{k+1}=\frac{Av_k}{\|Av_k\|}"),
        la("inverse-iteration", "Inverse iteration", "eigenvalues", "n^3 + k n^2", inverse_iteration).about("Power iteration with A⁻¹: finds the smallest eigenvalue. | One LU, then solves. | Rate |λ_min/λ_next|.").refs("Wielandt, 1944").related("power-iteration,rayleigh-quotient"),
        la("jacobi-eigenvalue", "Jacobi eigenvalue method", "eigenvalues", "n^3", jacobi_eig).about("Rotates a symmetric matrix bit by bit until it is diagonal. | Cyclic Givens rotations. | Quadratic convergence; all eigenvalues.").refs("Jacobi, 1846").related("power-iteration"),
        la("rayleigh-quotient", "Rayleigh quotient iteration", "eigenvalues", "k n^3", rayleigh).about("Inverse iteration whose shift is updated to the current estimate. | Cubic convergence for symmetric matrices. | One LU per step.").refs("Rayleigh, 1877; Parlett, 1974").related("inverse-iteration"),
        sg("fft", "Fast Fourier transform (radix-2)", "Fourier transform", "n log n", fft).about("Splits a signal into frequencies fast by reusing half-size transforms. | Iterative Cooley–Tukey, bit reversal, butterflies. | Θ(n log n).").refs("Cooley & Tukey, Math. Comp. 19, 1965; Gauss, 1805").related("dft,inverse-fft,fft-convolution").eq(r"X_k=E_k+e^{-2\pi ik/n}O_k"),
        sg("dft", "Discrete Fourier transform (direct)", "Fourier transform", "n^2", dft).about("Each frequency as a full sum over the signal. | Direct definition. | Θ(n²).").refs("Fourier, 1822").related("fft").eq(r"X_k=\sum_{j=0}^{n-1}x_je^{-2\pi ijk/n}"),
        sg("inverse-fft", "Inverse FFT round trip", "Fourier transform", "n log n", ifft_round).about("Transforms to frequencies and back; the signal returns. | Conjugate twiddles and 1/n. | Error at machine precision.").refs("Cooley & Tukey, 1965").related("fft"),
        sg("convolution", "Direct convolution", "convolution", "n m", convolution).about("Slides a small filter along a signal, multiplying and adding. | y[n] = Σ h[k] x[n−k]. | Θ(nm).").refs("Oppenheim & Schafer").related("fft-convolution,fir-lowpass"),
        sg("fft-convolution", "Convolution by FFT", "convolution", "n log n", fft_convolution).about("Convolution done as multiplication of spectra. | Zero-pad, FFT, multiply, inverse FFT. | Θ(n log n).").refs("Stockham, 1966").related("convolution,fft"),
        sg("moving-average", "Moving average", "smoothing", "n", moving_average).param("window", 4.0, 1.0, 1000.0, "window").about("Smooths a signal by averaging the last few samples. | Running sum. | Θ(n).").refs("folklore").related("ema,median-filter"),
        sg("ema", "Exponential moving average", "smoothing", "n", ema).param("alpha", 0.3, 0.0, 1.0, "smoothing α").about("Smooths by mixing each new sample with the running value. | s ← αx + (1−α)s. | One multiply per sample.").refs("Brown, 1956").related("moving-average"),
        sg("fir-lowpass", "FIR low-pass (windowed sinc)", "filtering", "n m", fir_lowpass).param("cutoff", 0.1, 0.001, 0.5, "cutoff (cycles/sample)").param("taps", 21.0, 3.0, 255.0, "taps").about("Keeps slow changes, removes fast ones, with a finite filter. | Sinc × Hamming window, unit DC gain. | Linear phase.").refs("Smith, The Scientist and Engineer's Guide to DSP, ch. 16").related("convolution,biquad"),
        sg("biquad", "Biquad IIR low-pass", "filtering", "n", biquad).param("cutoff", 0.1, 0.001, 0.49, "cutoff").param("q", std::f64::consts::FRAC_1_SQRT_2, 0.1, 10.0, "Q").about("A two-pole filter with feedback: cheap and sharp. | RBJ cookbook low-pass, direct form I. | Unit DC gain.").refs("Bristow-Johnson, Audio EQ Cookbook").related("fir-lowpass"),
        sg("goertzel", "Goertzel algorithm", "single frequency", "n", goertzel).param("bin", 2.0, 0.0, 1000.0, "frequency bin").about("The strength of one frequency without a full FFT (touch-tone decoders). | Second-order recursion. | Θ(n) per bin.").refs("Goertzel, AMM 65, 1958").related("dft"),
        sg("autocorrelation", "Autocorrelation", "autocorrelation", "n^2", autocorr).about("How similar a signal is to itself shifted: reveals periods. | Normalised by the variance. | O(n·lags).").refs("Box & Jenkins").related("fft"),
        sg("median-filter", "Median filter", "denoising", "n w log w", median_filter).param("window", 3.0, 1.0, 101.0, "window").about("Replaces each sample by the median of its neighbours: removes spikes, keeps edges. | Sorted window. | O(n w log w).").refs("Tukey, 1974").related("moving-average"),
        sg("haar-wavelet", "Haar wavelet transform", "wavelet transform", "n", haar).about("Splits a signal into averages and differences at every scale. | Orthonormal Haar steps; inverse to check. | Θ(n).").refs("Haar, 1910; Mallat, 1989").related("fft"),
        ip("lagrange-interpolation", "Lagrange interpolation", "n^2", lagrange).param("x", 2.5, -1e6, 1e6, "query point").about("The one polynomial through all given points. | Sum of basis polynomials. | O(n²) per evaluation; Runge oscillation on equispaced nodes.").refs("Lagrange, 1795; Waring, 1779").related("newton-divided-differences,cubic-spline").eq(r"p(x)=\sum_j y_j\prod_{k\ne j}\frac{x-x_k}{x_j-x_k}"),
        ip("newton-divided-differences", "Newton divided differences", "n^2", newton_dd).param("x", 2.5, -1e6, 1e6, "query point").about("The interpolating polynomial built one point at a time. | Divided-difference table, nested evaluation. | O(n²) build, O(n) evaluate.").refs("Newton, Principia III, 1687").related("lagrange-interpolation,horner"),
        ip("cubic-spline", "Natural cubic spline", "n", cubic_spline).param("x", 2.5, -1e6, 1e6, "query point").about("A smooth curve of cubic pieces through the points, like a bent ruler. | Tridiagonal system for the second derivatives (zero at the ends). | Θ(n).").refs("Schoenberg, 1946; de Boor, A Practical Guide to Splines").related("thomas-tridiagonal,lagrange-interpolation"),
        ip("least-squares-polyfit", "Least-squares polynomial fit", "n d^2", polyfit).param("degree", 2.0, 0.0, 8.0, "degree").about("The polynomial of a given degree closest to noisy points. | Normal equations solved by Gaussian elimination. | O(n d² + d³).").refs("Legendre, 1805; Gauss, 1809").related("linear-regression,gaussian-elimination").eq(r"\min_c\sum_i\left(y_i-\sum_kc_kx_i^k\right)^2"),
        e("horner", "Horner's method", "numerical", "polynomial evaluation", Kind::Array, Shape::Nums, "n", "1", horner).param("x", 3.0, -1e6, 1e6, "x").about("Evaluates a polynomial with one multiply and one add per coefficient. | Coefficients from the highest power. | n multiplications (optimal).").refs("Horner, 1819; Qin Jiushao, 1247").related("newton-divided-differences").eq(r"p(x)=(\dots((a_nx+a_{n-1})x+a_{n-2})\dots)x+a_0"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Mat, Registry, Rng};
    use modeldive_core::Json;

    fn num(r: &Registry, id: &str, i: &Input, k: &str) -> f64 {
        run(r.get(id).unwrap_or_else(|| panic!("{id}")), i, 0).out.unwrap_or_else(|e| panic!("{id}: {e}")).get(k).and_then(Json::as_f64).unwrap_or_else(|| panic!("{id}.{k}"))
    }

    #[test]
    fn number_theory() {
        let r = Registry::load(None);
        let p = |kv: &[(&str, f64)]| {
            let mut i = Input::default();
            for (k, v) in kv {
                i = i.with(k, *v);
            }
            i
        };
        let mut g = Rng(1);
        for _ in 0..200 {
            let (a, b) = (g.below(1_000_000) as f64, g.below(1_000_000) as f64);
            let want = super::gcd(a as u64, b as u64) as f64;
            assert_eq!(num(&r, "euclid-gcd", &p(&[("a", a), ("b", b)]), "gcd"), want);
            assert_eq!(num(&r, "binary-gcd", &p(&[("a", a), ("b", b)]), "gcd"), want);
            let o = run(r.get("extended-euclid").unwrap(), &p(&[("a", a), ("b", b)]), 0).out.unwrap();
            let (x, y) = (o.get("x").and_then(Json::as_f64).unwrap(), o.get("y").and_then(Json::as_f64).unwrap());
            assert_eq!(a * x + b * y, want);
        }
        assert_eq!(num(&r, "mod-inverse", &p(&[("a", 3.0), ("m", 11.0)]), "inverse"), 4.0);
        assert_eq!(num(&r, "modexp", &p(&[("base", 4.0), ("exp", 13.0), ("mod", 497.0)]), "result"), 445.0);
        let primes_below_100 = 25.0;
        for id in ["sieve-eratosthenes", "linear-sieve", "segmented-sieve"] {
            assert_eq!(num(&r, id, &p(&[("limit", 100.0)]), "count"), primes_below_100, "{id}");
            assert_eq!(num(&r, id, &p(&[("limit", 1_000_000.0)]), "count"), 78498.0, "{id}");
        }
        for n in 0u64..3000 {
            let prime = n >= 2 && (2..n).take_while(|d| d * d <= n).all(|d| n % d != 0);
            assert_eq!(run(r.get("miller-rabin").unwrap(), &p(&[("n", n as f64)]), 0).out.unwrap().get("prime").and_then(Json::as_bool), Some(prime), "{n}");
        }
        // Large known primes / composites.
        assert!(super::miller_rabin_u64(18_446_744_073_709_551_557, &mut super::Tracer::quiet()));
        assert!(!super::miller_rabin_u64(3_215_031_751, &mut super::Tracer::quiet()));
        assert_eq!(run(r.get("fermat-test").unwrap(), &p(&[("n", 561.0)]), 0).out.unwrap().get("probably_prime").and_then(Json::as_bool), Some(false));
        let f = num(&r, "pollard-rho", &p(&[("n", 8051.0)]), "factor");
        assert!(f == 83.0 || f == 97.0);
        assert_eq!(run(r.get("trial-division").unwrap(), &p(&[("n", 360.0)]), 0).out.unwrap().get("factors").unwrap().to_compact(), "[2,2,2,3,3,5]");
        let mut c = Input::nums(&[2.0, 3.0, 3.0, 5.0, 2.0, 7.0]);
        c.params.clear();
        assert_eq!(num(&r, "crt", &c, "solution"), 23.0);
        assert_eq!(num(&r, "euler-totient", &p(&[("n", 36.0)]), "phi"), 12.0);
        for (q, prime) in [(3.0, true), (11.0, false), (13.0, true), (31.0, true), (61.0, true), (59.0, false)] {
            assert_eq!(run(r.get("lucas-lehmer").unwrap(), &p(&[("p", q)]), 0).out.unwrap().get("mersenne_prime").and_then(Json::as_bool), Some(prime), "{q}");
        }
        let x = num(&r, "baby-step-giant-step", &p(&[("g", 2.0), ("h", 22.0), ("p", 29.0)]), "x");
        assert_eq!(super::powmod(2, x as u64, 29), 22);
        let s = num(&r, "tonelli-shanks", &p(&[("n", 10.0), ("p", 13.0)]), "root");
        assert_eq!((s * s) as u64 % 13, 10);
        assert_eq!(num(&r, "integer-sqrt", &p(&[("n", 1e18)]), "sqrt"), 1e9);
        assert_eq!(run(r.get("fibonacci-doubling").unwrap(), &p(&[("n", 90.0)]), 0).out.unwrap().get("fib").and_then(Json::as_str), Some("2880067194370816120"));
        assert_eq!(num(&r, "josephus", &p(&[("n", 7.0), ("k", 3.0)]), "survivor"), 3.0);
        assert_eq!(num(&r, "pascal-binomial", &p(&[("n", 10.0), ("k", 3.0)]), "binomial"), 120.0);
        assert_eq!(run(r.get("base-conversion").unwrap(), &p(&[("n", 255.0), ("base", 16.0)]), 0).out.unwrap().get("digits").and_then(Json::as_str), Some("ff"));
        let cf = run(r.get("continued-fraction").unwrap(), &p(&[("x", std::f64::consts::PI)]), 0).out.unwrap();
        let terms: Vec<f64> = cf.get("terms").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert_eq!(&terms[..5], &[3.0, 7.0, 15.0, 1.0, 292.0]);
    }

    #[test]
    fn roots_integrals_odes() {
        let r = Registry::load(None);
        let roots = [2.0945514815423265, 0.7390851332151607, 3f64.ln(), 2f64.sqrt()];
        for (k, want) in roots.iter().enumerate() {
            for id in ["bisection", "newton", "secant", "regula-falsi", "halley", "brent"] {
                let mut i = Input::default().with("f", k as f64);
                if k == 1 {
                    i = i.with("x0", 1.0).with("a", 0.0).with("b", 1.0);
                }
                if k == 2 {
                    i = i.with("a", 0.0).with("b", 2.0).with("x0", 1.0);
                }
                if k == 3 {
                    i = i.with("a", 0.0).with("b", 2.0).with("x0", 1.0);
                }
                let got = num(&r, id, &i, "root");
                assert!((got - want).abs() < 1e-9, "{id} f{k}: {got} vs {want}");
            }
        }
        assert!((num(&r, "fixed-point-iteration", &Input::default(), "root") - 0.7390851332151607).abs() < 1e-12);
        for id in ["trapezoid", "simpson", "romberg", "gauss-legendre", "adaptive-simpson", "monte-carlo-integration"] {
            for k in 0..3 {
                let i = Input::default().with("f", k as f64).with("a", 0.0).with("b", 2.0);
                let err = num(&r, id, &i, "error");
                let tol = match id {
                    "trapezoid" => 1e-2,
                    "monte-carlo-integration" => 5e-2,
                    "simpson" => 1e-5,
                    _ => 1e-8,
                };
                assert!(err < tol, "{id} f{k}: error {err}");
            }
        }
        // Convergence orders: halving h divides the error by about 2 (Euler) or 16 (RK4).
        let e = |id: &str, n: f64| num(&r, id, &Input::default().with("steps", n), "error");
        let ratio = e("euler-method", 40.0) / e("euler-method", 80.0);
        assert!((ratio - 2.0).abs() < 0.1, "Euler order {ratio}");
        let ratio = e("heun", 40.0) / e("heun", 80.0);
        assert!((ratio - 4.0).abs() < 0.3, "Heun order {ratio}");
        let ratio = e("rk4", 10.0) / e("rk4", 20.0);
        assert!((ratio - 16.0).abs() < 1.5, "RK4 order {ratio}");
        assert!(e("midpoint-method", 80.0) < 1e-4);
        assert!(e("backward-euler", 80.0) < 1e-2);
        assert!(num(&r, "rkf45", &Input::default(), "error") < 1e-6);
        // Stiff: explicit Euler blows up, implicit stays bounded.
        let stiff = Input::default().with("lambda", -50.0).with("steps", 20.0);
        assert!(num(&r, "euler-method", &stiff, "y").abs() > 1.0);
        assert!(num(&r, "backward-euler", &stiff, "y").abs() < 1e-3);
    }

    #[test]
    fn linear_algebra_and_signals() {
        let r = Registry::load(None);
        for n in [2usize, 3, 5, 10, 25] {
            let i = generate(r.get("gaussian-elimination").unwrap(), "random", n, n as u64);
            for id in ["gaussian-elimination", "lu-decomposition", "cholesky", "qr-decomposition", "jacobi-iteration", "gauss-seidel", "sor", "conjugate-gradient"] {
                let res = num(&r, id, &i, "residual");
                assert!(res < 1e-8, "{id} n={n}: residual {res}");
            }
            // Eigenvalues: Jacobi's largest = power iteration; smallest = inverse iteration.
            let ev: Vec<f64> = run(r.get("jacobi-eigenvalue").unwrap(), &i, 0).out.unwrap().get("eigenvalues").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
            assert!((num(&r, "power-iteration", &i, "eigenvalue") - ev[0]).abs() < 1e-6, "power n={n}");
            assert!((num(&r, "inverse-iteration", &i, "eigenvalue") - ev[n - 1]).abs() < 1e-6, "inverse n={n}");
            let rq = num(&r, "rayleigh-quotient", &i, "eigenvalue");
            assert!(ev.iter().any(|&l| (l - rq).abs() < 1e-8), "rayleigh {rq} not in {ev:?}");
            // Trace = sum of eigenvalues; det = product.
            let tr: f64 = (0..n).map(|k| i.mat.at(k, k)).sum();
            assert!((ev.iter().sum::<f64>() - tr).abs() < 1e-8);
            let det = num(&r, "determinant-lu", &i, "det");
            assert!((det - ev.iter().product::<f64>()).abs() < 1e-6 * det.abs().max(1.0));
            // A·A⁻¹ = I.
            let inv: Vec<Vec<f64>> = run(r.get("gauss-jordan-inverse").unwrap(), &i, 0).out.unwrap().get("inverse").and_then(Json::as_array).unwrap().iter().map(|row| row.as_array().unwrap().iter().filter_map(Json::as_f64).collect()).collect();
            for a in 0..n {
                for b in 0..n {
                    let s: f64 = (0..n).map(|k| i.mat.at(a, k) * inv[k][b]).sum();
                    assert!((s - if a == b { 1.0 } else { 0.0 }).abs() < 1e-9);
                }
            }
        }
        let i = Input { mat: Mat { r: 2, c: 2, v: vec![1.0, 2.0, 3.0, 4.0] }, ..Default::default() };
        assert!((num(&r, "determinant-lu", &i, "det") + 2.0).abs() < 1e-12);
        // Tridiagonal.
        let mut t = Mat::new(4, 4);
        for k in 0..4 {
            t.set(k, k, 4.0);
            if k > 0 {
                t.set(k, k - 1, 1.0);
                t.set(k - 1, k, 1.0);
            }
        }
        let i = Input { mat: t, rhs: vec![5.0, 6.0, 6.0, 5.0], ..Default::default() };
        let x: Vec<f64> = run(r.get("thomas-tridiagonal").unwrap(), &i, 0).out.unwrap().get("x").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-12));
        // FFT = DFT; convolution two ways; Haar inverts.
        let sig: Vec<f64> = (0..64).map(|k| (k as f64 * 0.3).sin() + 0.5 * (k as f64 * 1.1).cos()).collect();
        let i = Input { nums: sig.clone(), rhs: vec![0.2, -0.5, 1.0, 0.3], ..Default::default() };
        let a = run(r.get("fft").unwrap(), &i, 0).out.unwrap();
        let b = run(r.get("dft").unwrap(), &i, 0).out.unwrap();
        for k in ["re", "im"] {
            let x: Vec<f64> = a.get(k).and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
            let y: Vec<f64> = b.get(k).and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
            assert!(x.iter().zip(&y).all(|(p, q)| (p - q).abs() < 1e-9));
        }
        assert!(num(&r, "inverse-fft", &i, "max_error") < 1e-12);
        let c1: Vec<f64> = run(r.get("convolution").unwrap(), &i, 0).out.unwrap().get("y").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        let c2: Vec<f64> = run(r.get("fft-convolution").unwrap(), &i, 0).out.unwrap().get("y").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert_eq!(c1.len(), c2.len());
        assert!(c1.iter().zip(&c2).all(|(p, q)| (p - q).abs() < 1e-9));
        assert!(num(&r, "haar-wavelet", &i, "inverse_error") < 1e-12);
        assert!((num(&r, "biquad", &i, "dc_gain") - 1.0).abs() < 1e-12);
        // Goertzel equals the DFT magnitude at that bin.
        let mags: Vec<f64> = b.get("magnitude").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert!((num(&r, "goertzel", &i.clone().with("bin", 3.0), "magnitude") - mags[3]).abs() < 1e-9);
        // Interpolation is exact on a cubic; spline passes through nodes.
        let pts: Vec<[f64; 2]> = (0..5).map(|k| [k as f64, (k * k * k) as f64 - 2.0 * k as f64]).collect();
        let i = Input::pts(&pts).with("x", 2.5);
        let want = 2.5f64.powi(3) - 5.0;
        assert!((num(&r, "lagrange-interpolation", &i, "value") - want).abs() < 1e-9);
        assert!((num(&r, "newton-divided-differences", &i, "value") - want).abs() < 1e-9);
        assert!((num(&r, "cubic-spline", &i.clone().with("x", 3.0), "value") - 21.0).abs() < 1e-9);
        let fit = run(r.get("least-squares-polyfit").unwrap(), &Input::pts(&pts).with("degree", 3.0), 0).out.unwrap();
        assert!(fit.get("rss").and_then(Json::as_f64).unwrap() < 1e-12);
        assert_eq!(num(&r, "horner", &Input::nums(&[2.0, -6.0, 2.0, -1.0]).with("x", 3.0), "value"), 5.0);
        let ma: Vec<f64> = run(r.get("moving-average").unwrap(), &Input::nums(&[1.0, 2.0, 3.0, 4.0, 5.0]).with("window", 2.0), 0).out.unwrap().get("y").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert_eq!(ma, vec![1.0, 1.5, 2.5, 3.5, 4.5]);
        let md: Vec<f64> = run(r.get("median-filter").unwrap(), &Input::nums(&[1.0, 9.0, 1.0, 1.0, 1.0]), 0).out.unwrap().get("y").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        assert_eq!(md, vec![9.0, 1.0, 1.0, 1.0, 1.0]);
    }
}
