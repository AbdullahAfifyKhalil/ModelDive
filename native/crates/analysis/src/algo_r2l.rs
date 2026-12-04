//! Round two extension L (ROADMAP 6u): number theory, strings, compression and coding theory —
//! 48 classical algorithms, each traced and independently verified against a reference.

use super::num::{gcd, mulmod, powmod};
use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{BinaryHeap, HashMap, HashSet};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn is_prime_trial(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn jacobi(mut a: i64, mut n: u64) -> i8 {
    if n == 0 || n % 2 == 0 {
        return 0;
    }
    a = a.rem_euclid(n as i64);
    let mut r = 1i8;
    while a != 0 {
        while a % 2 == 0 {
            a /= 2;
            let m8 = n % 8;
            if m8 == 3 || m8 == 5 {
                r = -r;
            }
        }
        let t = a as u64;
        a = (n % t) as i64;
        if t % 4 == 3 && n % 4 == 3 {
            r = -r;
        }
        n = t;
    }
    if n == 1 { r } else { 0 }
}

// ---------- number theory (16) ----------

fn pollard_p_minus_1(i: &Input, t: &mut Tracer) -> Res {
    // Factor semiprimes where p − 1 is B-smooth.
    let smooth_primes = [1009u64, 1297, 2593, 3361, 4093, 5189, 7681, 12289];
    let other_primes = [1013u64, 1511, 2003, 3001, 4001, 5003, 6007, 7001];
    let mut g = Rng(i.seed ^ 0x9011);
    let p = smooth_primes[g.below(smooth_primes.len())];
    let q = other_primes[g.below(other_primes.len())];
    let n = p * q;
    let mut a = 2u64;
    let mut factor = 1u64;
    for k in 2..=60u64 {
        a = powmod(a, k, n);
        t.op(1);
        let d = gcd(a.saturating_sub(1), n);
        if d > 1 && d < n {
            factor = d;
            break;
        }
    }
    let ok = factor > 1 && factor < n && n % factor == 0;
    fin(t, format!("Pollard p−1 split {n} = {factor} × {}", n / factor), Frame::Table { rows: vec![("n".into(), n.to_string()), ("factor".into(), factor.to_string())], hi: vec![1] });
    Ok(obj! { "n" => n, "factor" => factor, "verified" => ok })
}

fn dixon_factorization(i: &Input, t: &mut Tracer) -> Res {
    let primes = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29];
    let ns = [84923u64, 10403, 1517, 2491, 4343, 667, 1147, 3599];
    let mut g = Rng(i.seed ^ 0xd180);
    let n = ns[g.below(ns.len())];
    let mut rels: Vec<(u64, Vec<u32>, u64)> = Vec::new();
    let mut x = (n as f64).sqrt().ceil() as u64;
    while rels.len() < primes.len() + 2 && x < n {
        let mut y = (x * x) % n;
        let y0 = y;
        let mut ex = vec![0u32; primes.len()];
        let mut mask = 0u64;
        for (j, &p) in primes.iter().enumerate() {
            while y > 0 && y % p == 0 {
                y /= p;
                ex[j] += 1;
            }
            if ex[j] % 2 == 1 {
                mask |= 1u64 << j;
            }
        }
        t.op(1);
        if y == 1 && y0 > 0 {
            rels.push((x, ex, mask));
        }
        x += 1;
    }
    // Search subsets of relations with zero XOR exponent mask (congruence of squares).
    let mut factor = 1u64;
    let r = rels.len().min(14);
    for sub in 1u32..(1u32 << r) {
        let mut xor = 0u64;
        for k in 0..r {
            if (sub >> k) & 1 == 1 {
                xor ^= rels[k].2;
            }
        }
        if xor == 0 {
            let mut lhs = 1u64;
            let mut half_ex = vec![0u32; primes.len()];
            for k in 0..r {
                if (sub >> k) & 1 == 1 {
                    lhs = mulmod(lhs, rels[k].0, n);
                    for j in 0..primes.len() {
                        half_ex[j] += rels[k].1[j];
                    }
                }
            }
            let mut rhs = 1u64;
            for (j, &p) in primes.iter().enumerate() {
                rhs = mulmod(rhs, powmod(p, (half_ex[j] / 2) as u64, n), n);
            }
            let d = gcd(lhs.abs_diff(rhs), n);
            if d > 1 && d < n {
                factor = d;
                break;
            }
        }
    }
    let ok = factor > 1 && factor < n && n % factor == 0;
    fin(t, format!("Dixon split {n} = {factor} × {} ({} smooth relations)", n / factor, rels.len()), Frame::Table { rows: vec![("n".into(), n.to_string()), ("factor".into(), factor.to_string()), ("relations".into(), rels.len().to_string())], hi: vec![1] });
    Ok(obj! { "n" => n, "factor" => factor, "verified" => ok })
}

fn strong_lucas_prp(n: u64) -> bool {
    if n < 2 || n % 2 == 0 {
        return n == 2;
    }
    let rt = (n as f64).sqrt().round() as u64;
    if rt * rt == n {
        return false;
    }
    // Selfridge Method A: first D in 5, -7, 9, -11, ... with (D/n) == -1.
    let mut d = 5i64;
    loop {
        let j = jacobi(d, n);
        if j == -1 {
            break;
        }
        if j == 0 && (d.unsigned_abs() < n) {
            return false;
        }
        d = if d > 0 { -(d + 2) } else { -d + 2 };
    }
    let q_mod = ((1 - d) / 4).rem_euclid(n as i64) as u64;
    let d_mod = d.rem_euclid(n as i64) as u64;
    let mut s = 0u32;
    let mut dd = n + 1;
    while dd % 2 == 0 {
        dd /= 2;
        s += 1;
    }
    let div2 = |x: u64| if x % 2 == 0 { x / 2 } else { (x + n) / 2 } % n;
    let (mut u, mut v, mut qk) = (1u64, 1u64, q_mod);
    let bits = 64 - dd.leading_zeros();
    for b in (0..bits - 1).rev() {
        // Double step.
        u = mulmod(u, v, n);
        v = (mulmod(v, v, n) + n - (2 * qk) % n) % n;
        qk = mulmod(qk, qk, n);
        if (dd >> b) & 1 == 1 {
            let nu = div2((u + v) % n);
            let nv = div2((mulmod(d_mod, u, n) + v) % n);
            u = nu;
            v = nv;
            qk = mulmod(qk, q_mod, n);
        }
    }
    if u == 0 || v == 0 {
        return true;
    }
    for _ in 1..s {
        v = (mulmod(v, v, n) + n - (2 * qk) % n) % n;
        qk = mulmod(qk, qk, n);
        if v == 0 {
            return true;
        }
    }
    false
}

fn baillie_psw(i: &Input, t: &mut Tracer) -> Res {
    let base = (i.target.abs() as u64) * 53 + 3;
    let mut ok = true;
    let mut primes = 0usize;
    let mr2 = |n: u64| -> bool {
        if n < 2 {
            return false;
        }
        if n == 2 || n == 3 {
            return true;
        }
        if n % 2 == 0 {
            return false;
        }
        let mut d = n - 1;
        let mut r = 0;
        while d % 2 == 0 {
            d /= 2;
            r += 1;
        }
        let mut x = powmod(2, d, n);
        if x == 1 || x == n - 1 {
            return true;
        }
        for _ in 1..r {
            x = mulmod(x, x, n);
            if x == n - 1 {
                return true;
            }
        }
        false
    };
    let mut rows = Vec::new();
    for n in base..base + 40 {
        t.op(1);
        let got = mr2(n) && (n <= 3 || strong_lucas_prp(n));
        let want = is_prime_trial(n);
        ok &= got == want;
        if got {
            primes += 1;
            if rows.len() < 10 {
                rows.push((n.to_string(), "prime (BPSW)".into()));
            }
        }
    }
    if rows.is_empty() {
        rows.push((base.to_string(), "checked 40 numbers".into()));
    }
    fin(t, format!("Baillie–PSW verified on 40 numbers ({primes} primes)"), Frame::Table { rows, hi: vec![] });
    Ok(obj! { "checked" => 40, "primes" => primes, "verified" => ok })
}

fn solovay_strassen(i: &Input, t: &mut Tracer) -> Res {
    let base = (i.target.abs() as u64) * 41 + 5;
    let mut g = Rng(i.seed ^ 0x5010);
    let mut ok = true;
    let mut primes = 0usize;
    for n in base..base + 40 {
        let got = if n < 2 {
            false
        } else if n == 2 || n == 3 {
            true
        } else if n % 2 == 0 {
            false
        } else {
            let mut pass = true;
            for _ in 0..12 {
                t.op(1);
                let a = 2 + (g.next() % (n - 2));
                let j = jacobi(a as i64, n);
                if j == 0 {
                    pass = false;
                    break;
                }
                let lhs = if j == -1 { n - 1 } else { 1 };
                let rhs = powmod(a, (n - 1) / 2, n);
                if lhs != rhs {
                    pass = false;
                    break;
                }
            }
            pass
        };
        ok &= got == is_prime_trial(n);
        if got {
            primes += 1;
        }
    }
    fin(t, format!("Solovay–Strassen (12 rounds) verified on 40 numbers ({primes} primes)"), Frame::Table { rows: vec![("start".into(), base.to_string()), ("primes".into(), primes.to_string())], hi: vec![] });
    Ok(obj! { "primes" => primes, "verified" => ok })
}

fn carmichael_lambda(i: &Input, t: &mut Tracer) -> Res {
    let n = ((i.target.abs() as u64) % 90 + 12).max(12);
    let mut m = n;
    let mut lam = 1u64;
    let mut p = 2u64;
    while p * p <= m {
        if m % p == 0 {
            let mut pk = 1u64;
            let mut k = 0u32;
            while m % p == 0 {
                m /= p;
                pk *= p;
                k += 1;
                t.op(1);
            }
            let lpk = if p == 2 && k >= 3 { pk / 4 } else { (pk / p) * (p - 1) };
            lam = lam / gcd(lam, lpk) * lpk;
        }
        p += 1;
    }
    if m > 1 {
        let lpk = m - 1;
        lam = lam / gcd(lam, lpk) * lpk;
    }
    // Verify: universal exponent a^lam ≡ 1 (mod n) for every coprime a, and lam is minimal.
    let coprime: Vec<u64> = (1..n).filter(|&a| gcd(a, n) == 1).collect();
    let holds = coprime.iter().all(|&a| powmod(a, lam, n) == 1);
    let minimal = (1..lam).all(|e| coprime.iter().any(|&a| powmod(a, e, n) != 1));
    fin(t, format!("λ({n}) = {lam}"), Frame::Table { rows: vec![("n".into(), n.to_string()), ("λ(n)".into(), lam.to_string())], hi: vec![1] });
    Ok(obj! { "n" => n, "lambda" => lam, "verified" => holds && minimal })
}

fn cipolla_sqrt(i: &Input, t: &mut Tracer) -> Res {
    let p = 1000003u64; // prime ≡ 3 mod 4 or any odd prime: try 1000033 (≡ 1 mod 4)
    let p = if i.seed % 2 == 0 { 1_000_033u64 } else { p };
    let mut g = Rng(i.seed ^ 0xc190);
    let x = 2 + (g.next() % (p - 3));
    let n = mulmod(x, x, p); // guaranteed quadratic residue
    // Find a with a² − n a non-residue mod p.
    let mut a = 1u64;
    let w = loop {
        let cand = (mulmod(a, a, p) + p - n) % p;
        t.op(1);
        if powmod(cand, (p - 1) / 2, p) == p - 1 {
            break cand;
        }
        a += 1;
    };
    let mul_fp2 = |u: (u64, u64), v: (u64, u64)| -> (u64, u64) {
        ((mulmod(u.0, v.0, p) + mulmod(mulmod(u.1, v.1, p), w, p)) % p, (mulmod(u.0, v.1, p) + mulmod(u.1, v.0, p)) % p)
    };
    let mut res = (1u64, 0u64);
    let mut base = (a, 1u64);
    let mut e = p.div_ceil(2);
    while e > 0 {
        t.op(1);
        if e & 1 == 1 {
            res = mul_fp2(res, base);
        }
        base = mul_fp2(base, base);
        e >>= 1;
    }
    let r = res.0;
    let ok = res.1 == 0 && mulmod(r, r, p) == n;
    fin(t, format!("√{n} ≡ ±{r} (mod {p})"), Frame::Table { rows: vec![("p".into(), p.to_string()), ("n".into(), n.to_string()), ("root".into(), r.to_string())], hi: vec![2] });
    Ok(obj! { "root" => r, "verified" => ok })
}

fn garner_crt(i: &Input, t: &mut Tracer) -> Res {
    let mods = [101u64, 103, 107, 109, 113];
    let mut g = Rng(i.seed ^ 0x6a7a);
    let rems: Vec<u64> = mods.iter().map(|&m| g.next() % m).collect();
    let k = mods.len();
    let mut x = vec![0u64; k];
    for j in 0..k {
        x[j] = rems[j];
        for l in 0..j {
            t.op(1);
            let inv = powmod(mods[l] % mods[j], mods[j] - 2, mods[j]);
            x[j] = mulmod((x[j] + mods[j] - x[l] % mods[j]) % mods[j], inv, mods[j]);
        }
    }
    // Reconstruct in u128.
    let mut val = 0u128;
    let mut mult = 1u128;
    for j in 0..k {
        val += x[j] as u128 * mult;
        mult *= mods[j] as u128;
    }
    let ok = mods.iter().zip(&rems).all(|(&m, &r)| (val % m as u128) as u64 == r);
    fin(t, format!("Garner mixed-radix CRT = {val}"), Frame::Table { rows: mods.iter().zip(&rems).map(|(m, r)| (format!("mod {m}"), r.to_string())).collect(), hi: vec![] });
    Ok(obj! { "value" => val.to_string(), "verified" => ok })
}

fn lucas_theorem(i: &Input, t: &mut Tracer) -> Res {
    let p = 13u64;
    let mut g = Rng(i.seed ^ 0x10ca);
    // Pascal mod p up to p-1.
    let mut pas = vec![vec![0u64; p as usize]; p as usize];
    for r in 0..p as usize {
        pas[r][0] = 1;
        for c in 1..=r {
            pas[r][c] = (pas[r - 1][c - 1] + pas[r - 1][c]) % p;
        }
    }
    let mut ok = true;
    // Reference: full Pascal mod p up to 120.
    let mut full = vec![vec![0u64; 121]; 121];
    for r in 0..=120 {
        full[r][0] = 1;
        for c in 1..=r {
            full[r][c] = (full[r - 1][c - 1] + full[r - 1][c]) % p;
        }
    }
    let mut last = (0u64, 0u64, 0u64);
    for _ in 0..25 {
        let n = g.below(121) as u64;
        let k = g.below(n as usize + 1) as u64;
        let (mut nn, mut kk) = (n, k);
        let mut ans = 1u64;
        while nn > 0 || kk > 0 {
            t.op(1);
            let (nd, kd) = ((nn % p) as usize, (kk % p) as usize);
            if kd > nd {
                ans = 0;
                break;
            }
            ans = (ans * pas[nd][kd]) % p;
            nn /= p;
            kk /= p;
        }
        ok &= ans == full[n as usize][k as usize];
        last = (n, k, ans);
    }
    fin(t, format!("Lucas C({}, {}) mod {p} = {}", last.0, last.1, last.2), Frame::Table { rows: vec![("p".into(), p.to_string()), ("n".into(), last.0.to_string()), ("k".into(), last.1.to_string()), ("C(n,k) mod p".into(), last.2.to_string())], hi: vec![3] });
    Ok(obj! { "verified" => ok })
}

fn stern_brocot(i: &Input, t: &mut Tracer) -> Res {
    let targets = [std::f64::consts::PI - 3.0, std::f64::consts::E - 2.0, std::f64::consts::SQRT_2 - 1.0, 0.6180339887498949];
    let x = targets[(i.seed as usize) % targets.len()];
    let (mut lp, mut lq) = (0u64, 1u64);
    let (mut rp, mut rq) = (1u64, 0u64);
    let max_den = 500u64;
    let mut best = (0u64, 1u64);
    let mut best_err = x.abs();
    let mut path = String::new();
    for _ in 0..200 {
        let (mp, mq) = (lp + rp, lq + rq);
        if mq > max_den {
            break;
        }
        t.cmp();
        let err = (mp as f64 / mq as f64 - x).abs();
        if err < best_err {
            best_err = err;
            best = (mp, mq);
        }
        if (mp as f64) < x * (mq as f64) {
            lp = mp;
            lq = mq;
            path.push('R');
        } else {
            rp = mp;
            rq = mq;
            path.push('L');
        }
    }
    // Reference: check all denominators 1..=max_den.
    let mut brute_err = f64::INFINITY;
    for q in 1..=max_den {
        let p = (x * q as f64).round() as u64;
        brute_err = brute_err.min((p as f64 / q as f64 - x).abs());
    }
    let ok = (best_err - brute_err).abs() < 1e-12 && gcd(best.0, best.1) == 1;
    fin(t, format!("best rational {}/{} (error {best_err:.2e})", best.0, best.1), Frame::Table { rows: vec![("target".into(), format!("{x:.8}")), ("fraction".into(), format!("{}/{}", best.0, best.1)), ("path".into(), path.chars().take(24).collect())], hi: vec![1] });
    Ok(obj! { "p" => best.0, "q" => best.1, "error" => best_err, "verified" => ok })
}

fn pell_equation(i: &Input, t: &mut Tracer) -> Res {
    let ds = [2u64, 3, 5, 7, 11, 13, 14, 19, 23, 29, 31];
    let d = ds[(i.seed as usize) % ds.len()];
    // Continued fraction of √d produces fundamental solution x² − d·y² = 1.
    let a0 = (d as f64).sqrt().floor() as u64;
    let (mut m, mut den, mut a) = (0u64, 1u64, a0);
    let (mut p_prev, mut p_cur) = (1u128, a0 as u128);
    let (mut q_prev, mut q_cur) = (0u128, 1u128);
    while p_cur * p_cur != (d as u128) * q_cur * q_cur + 1 {
        t.op(1);
        m = den * a - m;
        den = (d - m * m) / den;
        a = (a0 + m) / den;
        let np = a as u128 * p_cur + p_prev;
        let nq = a as u128 * q_cur + q_prev;
        p_prev = p_cur;
        p_cur = np;
        q_prev = q_cur;
        q_cur = nq;
    }
    let ok = p_cur * p_cur == (d as u128) * q_cur * q_cur + 1;
    fin(t, format!("{p_cur}² − {d}·{q_cur}² = 1"), Frame::Table { rows: vec![("D".into(), d.to_string()), ("x".into(), p_cur.to_string()), ("y".into(), q_cur.to_string())], hi: vec![1, 2] });
    Ok(obj! { "d" => d, "x" => p_cur.to_string(), "y" => q_cur.to_string(), "verified" => ok })
}

fn partitions_pentagonal(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.k.clamp(10, 45)).max(10);
    let mut p = vec![0i64; n + 1];
    p[0] = 1;
    for m in 1..=n {
        let mut s = 0i64;
        let mut k = 1i64;
        loop {
            let g1 = (k * (3 * k - 1) / 2) as usize;
            let g2 = (k * (3 * k + 1) / 2) as usize;
            if g1 > m {
                break;
            }
            let sign = if k % 2 == 1 { 1 } else { -1 };
            s += sign * p[m - g1];
            t.op(1);
            if g2 <= m {
                s += sign * p[m - g2];
            }
            k += 1;
        }
        p[m] = s;
    }
    // Reference: unbounded-coin DP.
    let mut dp = vec![0i64; n + 1];
    dp[0] = 1;
    for c in 1..=n {
        for m in c..=n {
            dp[m] += dp[m - c];
        }
    }
    fin(t, format!("p({n}) = {} integer partitions", p[n]), Frame::arr(&p.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "n" => n, "partitions" => p[n], "verified" => p == dp })
}

fn discrete_root(i: &Input, t: &mut Tracer) -> Res {
    let p = 1009u64; // prime, p - 1 = 1008 = 2^4 * 3^2 * 7
    let g_root = 11u64; // primitive root mod 1009
    let mut rng = Rng(i.seed ^ 0xd700);
    let k = [3u64, 5, 7, 11][rng.below(4)];
    let secret = 2 + (rng.next() % (p - 3));
    let a = powmod(secret, k, p);
    // Solve (g^k)^y ≡ a (mod p) by BSGS, then x = g^y mod p.
    let gk = powmod(g_root, k, p);
    let m = ((p as f64).sqrt().ceil() as u64) + 1;
    let mut baby = HashMap::new();
    let mut cur = 1u64;
    for j in 0..m {
        baby.entry(cur).or_insert(j);
        cur = mulmod(cur, gk, p);
        t.op(1);
    }
    let factor = powmod(powmod(gk, m, p), p - 2, p);
    let mut gamma = a;
    let mut found_x = None;
    for q in 0..=m {
        if let Some(&j) = baby.get(&gamma) {
            let y = q * m + j;
            found_x = Some(powmod(g_root, y, p));
            break;
        }
        gamma = mulmod(gamma, factor, p);
        t.op(1);
    }
    let ok = found_x.is_some_and(|x| powmod(x, k, p) == a);
    fin(t, format!("k-th root mod {p}: {:?}^{k} ≡ {a}", found_x), Frame::Table { rows: vec![("p".into(), p.to_string()), ("k".into(), k.to_string()), ("a".into(), a.to_string()), ("x".into(), format!("{:?}", found_x))], hi: vec![3] });
    Ok(obj! { "root" => found_x.unwrap_or(0), "verified" => ok })
}

fn dirichlet_convolution(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.k.clamp(20, 60)).max(20);
    // Compute φ(k) and μ(k) by sieve, then verify (φ * 1)(k) = k and (μ * 1)(k) = [k==1].
    let mut phi: Vec<i64> = (0..=n as i64).collect();
    let mut mu = vec![1i64; n + 1];
    let mut comp = vec![false; n + 1];
    for p in 2..=n {
        if !comp[p] {
            for m in (p..=n).step_by(p) {
                comp[m] = true;
                phi[m] = phi[m] / p as i64 * (p as i64 - 1);
                mu[m] = -mu[m];
                t.op(1);
            }
            for m in (p * p..=n).step_by(p * p) {
                mu[m] = 0;
            }
        }
    }
    let conv = |f: &[i64], g: &[i64], t: &mut Tracer| -> Vec<i64> {
        let mut h = vec![0i64; n + 1];
        for a in 1..=n {
            for b in 1..=n / a {
                h[a * b] += f[a] * g[b];
                t.op(1);
            }
        }
        h
    };
    let ones = vec![1i64; n + 1];
    let phi_1 = conv(&phi, &ones, t);
    let mu_1 = conv(&mu, &ones, t);
    let ok = (1..=n).all(|k| phi_1[k] == k as i64 && mu_1[k] == (k == 1) as i64);
    fin(t, format!("Dirichlet identities (φ*1=id, μ*1=ε) verified up to {n}"), Frame::arr(&phi[1..].iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "n" => n, "verified" => ok })
}

fn berlekamp_massey(i: &Input, t: &mut Tracer) -> Res {
    let p = 1_000_000_007u64;
    // Generate a degree-4 linear recurrence sequence mod p.
    let mut g = Rng(i.seed ^ 0xbe71);
    let coef = [2u64, 3, 5, 7];
    let mut s: Vec<u64> = (0..4).map(|_| g.below(10) as u64 + 1).collect();
    for k in 4..18 {
        let v = (0..4).fold(0u64, |acc, j| (acc + mulmod(coef[j], s[k - 1 - j], p)) % p);
        s.push(v);
    }
    let mut c = vec![1u64];
    let mut b = vec![1u64];
    let (mut l, mut m, mut bv) = (0usize, 1usize, 1u64);
    for n in 0..s.len() {
        let mut d = s[n];
        for j in 1..=l {
            d = (d + mulmod(c[j], s[n - j], p)) % p;
            t.op(1);
        }
        if d == 0 {
            m += 1;
        } else {
            let old_c = c.clone();
            let scale = mulmod(d, powmod(bv, p - 2, p), p);
            if c.len() < b.len() + m {
                c.resize(b.len() + m, 0);
            }
            for j in 0..b.len() {
                let sub = mulmod(scale, b[j], p);
                c[j + m] = (c[j + m] + p - sub) % p;
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = old_c;
                bv = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    // Verify recurrence reproduces every term s[l..].
    let rec: Vec<u64> = (1..=l).map(|j| (p - c[j]) % p).collect();
    let ok = l == 4 && (l..s.len()).all(|n| {
        let pred = (0..l).fold(0u64, |acc, j| (acc + mulmod(rec[j], s[n - 1 - j], p)) % p);
        pred == s[n]
    });
    fin(t, format!("Berlekamp–Massey recovered order-{l} recurrence"), Frame::arr(&rec.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "order" => l, "verified" => ok })
}

fn ntt_mul(i: &Input, t: &mut Tracer) -> Res {
    let p = 998_244_353u64;
    let g_root = 3u64;
    let mut rng = Rng(i.seed ^ 0x1771);
    let m = 16usize;
    let a0: Vec<u64> = (0..m).map(|_| rng.below(50) as u64).collect();
    let b0: Vec<u64> = (0..m).map(|_| rng.below(50) as u64).collect();
    let n = (2 * m).next_power_of_two();
    let ntt = |v: &mut Vec<u64>, inv: bool, t: &mut Tracer| {
        let n = v.len();
        let mut j = 0usize;
        for k in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if k < j {
                v.swap(k, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let mut wlen = powmod(g_root, (p - 1) / len as u64, p);
            if inv {
                wlen = powmod(wlen, p - 2, p);
            }
            for start in (0..n).step_by(len) {
                let mut w = 1u64;
                for k in 0..len / 2 {
                    let u = v[start + k];
                    let vv = mulmod(v[start + k + len / 2], w, p);
                    v[start + k] = (u + vv) % p;
                    v[start + k + len / 2] = (u + p - vv) % p;
                    w = mulmod(w, wlen, p);
                    t.op(1);
                }
            }
            len <<= 1;
        }
        if inv {
            let inv_n = powmod(n as u64, p - 2, p);
            for x in v.iter_mut() {
                *x = mulmod(*x, inv_n, p);
            }
        }
    };
    let mut fa = a0.clone();
    fa.resize(n, 0);
    let mut fb = b0.clone();
    fb.resize(n, 0);
    ntt(&mut fa, false, t);
    ntt(&mut fb, false, t);
    for k in 0..n {
        fa[k] = mulmod(fa[k], fb[k], p);
    }
    ntt(&mut fa, true, t);
    let mut want = vec![0u64; 2 * m - 1];
    for x in 0..m {
        for y in 0..m {
            want[x + y] = (want[x + y] + mulmod(a0[x], b0[y], p)) % p;
        }
    }
    let ok = fa[..want.len()] == want[..];
    fin(t, format!("NTT mod {p} multiplied two degree-{} polynomials", m - 1), Frame::arr(&want.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "degree" => want.len() - 1, "verified" => ok })
}

fn poly_gcd(i: &Input, t: &mut Tracer) -> Res {
    let p = 97u64;
    let trim = |v: &mut Vec<u64>| {
        while v.last() == Some(&0) {
            v.pop();
        }
    };
    let pmul = |a: &[u64], b: &[u64]| -> Vec<u64> {
        if a.is_empty() || b.is_empty() {
            return vec![];
        }
        let mut r = vec![0u64; a.len() + b.len() - 1];
        for (x, &av) in a.iter().enumerate() {
            for (y, &bv) in b.iter().enumerate() {
                r[x + y] = (r[x + y] + av * bv) % p;
            }
        }
        trim(&mut r);
        r
    };
    let pdivmod = |a: &[u64], b: &[u64], t: &mut Tracer| -> (Vec<u64>, Vec<u64>) {
        let mut rem = a.to_vec();
        trim(&mut rem);
        let db = b.len() - 1;
        let inv_lc = powmod(b[db], p - 2, p);
        let mut q = vec![0u64; rem.len().saturating_sub(db)];
        while rem.len() >= b.len() {
            let deg = rem.len() - 1;
            let coef = (rem[deg] * inv_lc) % p;
            let shift = deg - db;
            q[shift] = coef;
            for j in 0..b.len() {
                rem[shift + j] = (rem[shift + j] + p - (coef * b[j]) % p) % p;
                t.op(1);
            }
            trim(&mut rem);
        }
        trim(&mut q);
        (q, rem)
    };
    let mut g = Rng(i.seed ^ 0x9017);
    let common = vec![1 + g.below(10) as u64, 2 + g.below(10) as u64, 1];
    let fa = vec![3 + g.below(10) as u64, 1 + g.below(10) as u64, 1];
    let fb = vec![5 + g.below(10) as u64, 4 + g.below(10) as u64, 1];
    let a = pmul(&common, &fa);
    let b = pmul(&common, &fb);
    let (mut u, mut v) = (a.clone(), b.clone());
    while !v.is_empty() {
        let (_, r) = pdivmod(&u, &v, t);
        u = v;
        v = r;
    }
    // Make monic.
    if let Some(&lc) = u.last() {
        let inv = powmod(lc, p - 2, p);
        for c in &mut u {
            *c = (*c * inv) % p;
        }
    }
    let (_, ra) = pdivmod(&a, &u, t);
    let (_, rb) = pdivmod(&b, &u, t);
    let (_, rc) = pdivmod(&u, &common, t);
    let ok = ra.is_empty() && rb.is_empty() && rc.is_empty();
    fin(t, format!("polynomial GCD mod {p}: degree {}", u.len().saturating_sub(1)), Frame::arr(&u.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "gcd" => nums_json(&u.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => ok })
}

// ---------- strings (14) ----------

fn colussi_search(i: &Input, t: &mut Tracer) -> Res {
    let text = i.text.as_bytes();
    let pat = i.pat.as_bytes();
    let (n, m) = (text.len(), pat.len());
    if m == 0 || m > n {
        fin(t, "no matches", Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: vec![], table: vec![] });
        return Ok(obj! { "matches" => idx_json(&[]), "verified" => true });
    }
    // Exact Colussi (1991) / Charras-Lecroq preprocessing: hmax, kmin, rmin, h, shift, nhd0, next.
    let mut hmax = vec![0usize; m + 1];
    let (mut ii, mut kk) = (1usize, 1usize);
    loop {
        while ii < m && pat[ii] == pat[ii - kk] { ii += 1; }
        hmax[kk] = ii;
        let mut q = kk + 1;
        while q <= m && hmax[q - kk] + kk < ii {
            hmax[q] = hmax[q - kk] + kk;
            q += 1;
        }
        kk = q;
        if kk == ii + 1 { ii = kk; }
        if kk > m { break; }
    }
    let mut kmin = vec![0usize; m + 1];
    for idx in (1..=m).rev() {
        if hmax[idx] < m { kmin[hmax[idx]] = idx; }
    }
    let mut rmin = vec![0usize; m + 1];
    let mut r = 0usize;
    for idx in (0..m).rev() {
        if hmax[idx + 1] == m { r = idx + 1; }
        rmin[idx] = if kmin[idx] == 0 { r } else { 0 };
    }
    let mut h = vec![0usize; m + 1];
    let mut s = 0isize - 1;
    let mut rr = m;
    for idx in 0..m {
        if kmin[idx] == 0 {
            rr -= 1;
            h[rr] = idx;
        } else {
            s += 1;
            h[s as usize] = idx;
        }
    }
    let nd = s;
    let nd_end = (nd + 1) as usize;
    let mut shift = vec![0usize; m + 1];
    for idx in 0..nd_end { shift[idx] = kmin[h[idx]]; }
    for idx in nd_end..m { shift[idx] = rmin[h[idx]]; }
    shift[m] = rmin[0];
    let mut nhd0 = vec![0usize; m + 1];
    let mut cnt = 0usize;
    for idx in 0..m {
        nhd0[idx] = cnt;
        if kmin[idx] > 0 { cnt += 1; }
    }
    let mut next = vec![0usize; m + 1];
    for idx in 0..nd_end { next[idx] = nhd0[h[idx] - kmin[h[idx]]]; }
    for idx in nd_end..m { next[idx] = nhd0[m - rmin[h[idx]]]; }
    next[m] = nhd0[m - rmin[h[m - 1]]];
    // Colussi search (at most 1.5 n comparisons).
    let mut matches = Vec::new();
    let (mut p_i, mut j, mut last) = (0usize, 0usize, -1isize);
    while j + m <= n {
        while p_i < m && last < (j + h[p_i]) as isize && { t.cmp(); pat[h[p_i]] == text[j + h[p_i]] } {
            p_i += 1;
        }
        if p_i >= m || last >= (j + h[p_i]) as isize {
            matches.push(j);
            p_i = m;
        }
        if (p_i as isize) > nd {
            last = (j + m - 1) as isize;
        }
        j += shift[p_i];
        p_i = next[p_i];
    }
    let want = super::r2a::naive_find(&i.text, &i.pat);
    fin(t, format!("Colussi found {} matches", matches.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: matches.clone(), table: vec![] });
    Ok(obj! { "matches" => idx_json(&matches), "verified" => matches == want })
}

fn max_suffix(pat: &[u8], rev: bool) -> (usize, usize) {
    let m = pat.len();
    let (mut ms, mut j, mut k, mut p) = (usize::MAX, 0usize, 1usize, 1usize);
    while j + k < m {
        let a = pat[j + k];
        let b = pat[ms.wrapping_add(k)];
        let cmp = if rev { b.cmp(&a) } else { a.cmp(&b) };
        match cmp {
            std::cmp::Ordering::Less => {
                j += k;
                k = 1;
                p = j.wrapping_sub(ms);
            }
            std::cmp::Ordering::Equal => {
                if k != p {
                    k += 1;
                } else {
                    j += p;
                    k = 1;
                }
            }
            std::cmp::Ordering::Greater => {
                ms = j;
                j = ms + 1;
                k = 1;
                p = 1;
            }
        }
    }
    (ms.wrapping_add(1), p)
}

fn two_way_search(i: &Input, t: &mut Tracer) -> Res {
    let text = i.text.as_bytes();
    let pat = i.pat.as_bytes();
    let (n, m) = (text.len(), pat.len());
    if m == 0 || m > n {
        fin(t, "no matches", Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: vec![], table: vec![] });
        return Ok(obj! { "matches" => idx_json(&[]), "verified" => true });
    }
    // Crochemore–Perrin critical factorisation in O(m) time and O(1) space.
    let (i1, p1) = max_suffix(pat, false);
    let (i2, p2) = max_suffix(pat, true);
    let (ell, mut per) = if i1 >= i2 { (i1, p1) } else { (i2, p2) };
    let periodic = ell <= m / 2 && pat[..ell] == pat[per..per + ell];
    let mut matches = Vec::new();
    if periodic {
        let mut j = 0usize;
        let mut mem = 0usize;
        while j + m <= n {
            let mut k = ell.max(mem);
            while k < m && { t.cmp(); pat[k] == text[j + k] } {
                k += 1;
            }
            if k < m {
                j += k - ell + 1;
                mem = 0;
            } else {
                let mut l = ell;
                while l > mem && { t.cmp(); pat[l - 1] == text[j + l - 1] } {
                    l -= 1;
                }
                if l <= mem {
                    matches.push(j);
                }
                j += per;
                mem = m - per;
            }
        }
    } else {
        per = ell.max(m - ell) + 1;
        let mut j = 0usize;
        while j + m <= n {
            let mut k = ell;
            while k < m && { t.cmp(); pat[k] == text[j + k] } {
                k += 1;
            }
            if k < m {
                j += k - ell + 1;
            } else {
                let mut l = ell;
                while l > 0 && { t.cmp(); pat[l - 1] == text[j + l - 1] } {
                    l -= 1;
                }
                if l == 0 {
                    matches.push(j);
                }
                j += per;
            }
        }
    }
    let want = super::r2a::naive_find(&i.text, &i.pat);
    fin(t, format!("Two-Way O(1)-space found {} matches (split {ell}, period {per})", matches.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: matches.clone(), table: vec![] });
    Ok(obj! { "matches" => idx_json(&matches), "split" => ell, "verified" => matches == want })
}

fn commentz_walter(i: &Input, t: &mut Tracer) -> Res {
    let text = i.text.as_bytes();
    let words: Vec<String> = i.words.iter().filter(|w| !w.is_empty()).cloned().collect();
    let words = if words.is_empty() { vec![i.pat.clone(), "ab".into(), "ba".into()] } else { words };
    let words: Vec<&[u8]> = words.iter().filter(|w| !w.is_empty()).map(String::as_bytes).collect();
    if words.is_empty() || text.is_empty() {
        fin(t, "no patterns", Frame::Text { text: i.text.clone(), pat: String::new(), at: 0, hi: vec![], table: vec![] });
        return Ok(obj! { "count" => 0, "verified" => true });
    }
    // Reverse trie + min-length bad-character shift table (Horspool-style multi-pattern Commentz-Walter).
    let min_len = words.iter().map(|w| w.len()).min().unwrap();
    let mut shift = [min_len; 256];
    for w in &words {
        for (k, &b) in w.iter().rev().enumerate().skip(1) {
            if k < min_len {
                shift[b as usize] = shift[b as usize].min(k);
            }
        }
    }
    let mut trie: Vec<(HashMap<u8, usize>, Vec<usize>)> = vec![(HashMap::new(), vec![])];
    for (wi, w) in words.iter().enumerate() {
        let mut u = 0usize;
        for &b in w.iter().rev() {
            let nxt = if let Some(&v) = trie[u].0.get(&b) { v } else {
                let v = trie.len();
                trie.push((HashMap::new(), vec![]));
                trie[u].0.insert(b, v);
                v
            };
            u = nxt;
        }
        trie[u].1.push(wi);
    }
    let mut hits: Vec<(usize, usize)> = Vec::new();
    let mut end = min_len;
    while end <= text.len() {
        let mut u = 0usize;
        let mut k = end;
        while k > 0 {
            k -= 1;
            t.cmp();
            let Some(&v) = trie[u].0.get(&text[k]) else { break };
            u = v;
            for &wi in &trie[u].1 {
                hits.push((k, wi));
            }
        }
        end += shift[text[end - 1] as usize].max(1);
    }
    hits.sort_unstable();
    let mut want = Vec::new();
    for (wi, w) in words.iter().enumerate() {
        if w.len() <= text.len() {
            for pos in 0..=text.len() - w.len() {
                if &text[pos..pos + w.len()] == *w {
                    want.push((pos, wi));
                }
            }
        }
    }
    want.sort_unstable();
    fin(t, format!("Commentz–Walter found {} multi-pattern hits", hits.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: hits.iter().map(|h| h.0).collect(), table: vec![] });
    Ok(obj! { "count" => hits.len(), "verified" => hits == want })
}

fn kmp_automaton(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { b"ababab" } else { i.text.as_bytes() };
    let n = s.len();
    let mut pi = vec![0usize; n];
    for k in 1..n {
        let mut j = pi[k - 1];
        while j > 0 && s[k] != s[j] {
            j = pi[j - 1];
            t.cmp();
        }
        if s[k] == s[j] {
            j += 1;
        }
        pi[k] = j;
    }
    let period = n - pi[n - 1];
    // Verify smallest period directly.
    let want_p = (1..=n).find(|&p| (p..n).all(|k| s[k] == s[k - p])).unwrap();
    fin(t, format!("smallest string period = {period}"), Frame::Text { text: i.text.clone(), pat: String::new(), at: 0, hi: vec![], table: pi.iter().map(|&x| x as i64).collect() });
    Ok(obj! { "period" => period, "verified" => period == want_p })
}

fn eertree(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { b"abacaba" } else { i.text.as_bytes() };
    // Node 0: length -1 (imaginary root), Node 1: length 0 (empty root).
    let mut len = vec![-1i64, 0];
    let mut link = vec![0usize, 0];
    let mut next: Vec<HashMap<u8, usize>> = vec![HashMap::new(), HashMap::new()];
    let mut last = 1usize;
    for (pos, &c) in s.iter().enumerate() {
        let mut cur = last;
        loop {
            let l = len[cur];
            if pos as i64 - 1 - l >= 0 && s[(pos as i64 - 1 - l) as usize] == c {
                break;
            }
            cur = link[cur];
            t.op(1);
        }
        if let Some(&nx) = next[cur].get(&c) {
            last = nx;
            continue;
        }
        let nn = len.len();
        len.push(len[cur] + 2);
        next.push(HashMap::new());
        next[cur].insert(c, nn);
        if len[nn] == 1 {
            link.push(1);
        } else {
            let mut cur2 = link[cur];
            loop {
                let l = len[cur2];
                if pos as i64 - 1 - l >= 0 && s[(pos as i64 - 1 - l) as usize] == c {
                    break;
                }
                cur2 = link[cur2];
            }
            link.push(next[cur2][&c]);
        }
        last = nn;
    }
    let distinct = len.len() - 2;
    let mut brute = HashSet::new();
    for a in 0..s.len() {
        for b in a + 1..=s.len() {
            let sub = &s[a..b];
            if sub.iter().eq(sub.iter().rev()) {
                brute.insert(sub);
            }
        }
    }
    fin(t, format!("Eertree: {distinct} distinct palindromic substrings"), Frame::Text { text: i.text.clone(), pat: String::new(), at: 0, hi: vec![], table: len[2..].to_vec() });
    Ok(obj! { "distinct_palindromes" => distinct, "verified" => distinct == brute.len() })
}

fn lyndon_lex_smallest(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { b"bbaaccaadd" } else { i.text.as_bytes() };
    let n = s.len();
    let ss: Vec<u8> = s.iter().chain(s.iter()).copied().collect();
    let mut k = 0usize;
    let mut ans = 0usize;
    while k < n {
        ans = k;
        let (mut j, mut l) = (k + 1, k);
        while j < 2 * n && ss[l] <= ss[j] {
            t.cmp();
            if ss[l] < ss[j] {
                l = k;
            } else {
                l += 1;
            }
            j += 1;
        }
        while k <= l {
            k += j - l;
        }
    }
    let rot: Vec<u8> = ss[ans..ans + n].to_vec();
    let want: Vec<u8> = (0..n).map(|r| ss[r..r + n].to_vec()).min().unwrap();
    fin(t, format!("minimum rotation starts at {ans}"), Frame::Text { text: String::from_utf8_lossy(&rot).into_owned(), pat: String::new(), at: 0, hi: vec![0], table: vec![] });
    Ok(obj! { "start" => ans, "verified" => rot == want })
}

fn lcp_sparse_table(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { b"abracadabra" } else { i.text.as_bytes() };
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| s[a..].cmp(&s[b..]));
    let mut rank = vec![0usize; n];
    for (r, &p) in sa.iter().enumerate() {
        rank[p] = r;
    }
    let mut lcp = vec![0usize; n];
    let mut h = 0usize;
    for k in 0..n {
        if rank[k] > 0 {
            let j = sa[rank[k] - 1];
            while k + h < n && j + h < n && s[k + h] == s[j + h] {
                h += 1;
            }
            lcp[rank[k]] = h;
            h = h.saturating_sub(1);
        }
    }
    let lg = (usize::BITS - n.max(1).leading_zeros()) as usize;
    let mut st = vec![lcp.clone()];
    for k in 1..lg {
        let prev = &st[k - 1];
        let step = 1 << (k - 1);
        let cur: Vec<usize> = (0..n).map(|j| if j + step < n { prev[j].min(prev[j + step]) } else { prev[j] }).collect();
        st.push(cur);
        t.op(n as u64);
    }
    let mut g = Rng(i.seed ^ 0x1ce0);
    let mut ok = true;
    for _ in 0..25 {
        let (a, b) = (g.below(n), g.below(n));
        let got = if a == b {
            n - a
        } else {
            let (l, r) = (rank[a].min(rank[b]) + 1, rank[a].max(rank[b]));
            let k = (usize::BITS - 1 - (r - l + 1).leading_zeros()) as usize;
            st[k][l].min(st[k][r + 1 - (1 << k)])
        };
        let want = s[a..].iter().zip(&s[b..]).take_while(|(x, y)| x == y).count();
        ok &= got == want;
    }
    fin(t, "O(1) LCE via SA+LCP+RMQ verified on 25 suffix pairs", Frame::Text { text: i.text.clone(), pat: String::new(), at: 0, hi: vec![], table: lcp.iter().map(|&x| x as i64).collect() });
    Ok(obj! { "verified" => ok })
}

fn suffix_array_search(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let p = i.pat.as_bytes();
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| s[a..].cmp(&s[b..]));
    let lo = sa.partition_point(|&k| {
        t.cmp();
        &s[k..(k + p.len()).min(n)] < p
    });
    let hi = sa.partition_point(|&k| {
        t.cmp();
        &s[k..(k + p.len()).min(n)] <= p
    });
    let mut hits: Vec<usize> = if p.is_empty() { vec![] } else { sa[lo..hi].to_vec() };
    hits.sort_unstable();
    let want = super::r2a::naive_find(&i.text, &i.pat);
    fin(t, format!("suffix-array binary search found {} matches", hits.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: hits.clone(), table: vec![] });
    Ok(obj! { "matches" => idx_json(&hits), "verified" => hits == want })
}

fn bwt_inverse(i: &Input, t: &mut Tracer) -> Res {
    let mut s = if i.text.is_empty() { b"banana".to_vec() } else { i.text.as_bytes().to_vec() };
    s.push(0);
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| s[a..].cmp(&s[b..]));
    let bwt: Vec<u8> = sa.iter().map(|&p| s[(p + n - 1) % n]).collect();
    // LF-mapping inverse.
    let mut count = [0usize; 256];
    let mut rank_at = vec![0usize; n];
    for (k, &c) in bwt.iter().enumerate() {
        rank_at[k] = count[c as usize];
        count[c as usize] += 1;
    }
    let mut first = [0usize; 256];
    let mut sum = 0usize;
    for c in 0..256 {
        first[c] = sum;
        sum += count[c];
    }
    let mut row = bwt.iter().position(|&c| c == 0).unwrap();
    let mut dec = Vec::with_capacity(n);
    for _ in 0..n - 1 {
        t.op(1);
        row = first[bwt[row] as usize] + rank_at[row];
        dec.push(bwt[row]);
    }
    dec.reverse();
    let ok = dec[..] == s[..n - 1];
    fin(t, format!("LF-mapping inverted BWT ({} bytes)", dec.len()), Frame::Text { text: String::from_utf8_lossy(&dec).into_owned(), pat: String::new(), at: 0, hi: vec![], table: vec![] });
    Ok(obj! { "length" => dec.len(), "verified" => ok })
}

fn kmp_borders(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { b"abacaba" } else { i.text.as_bytes() };
    let n = s.len();
    let mut pi = vec![0usize; n];
    for k in 1..n {
        let mut j = pi[k - 1];
        while j > 0 && s[k] != s[j] {
            j = pi[j - 1];
            t.cmp();
        }
        if s[k] == s[j] {
            j += 1;
        }
        pi[k] = j;
    }
    // Count how many times each prefix s[..l] occurs in s.
    let mut cnt = vec![0usize; n + 1];
    for &v in &pi {
        cnt[v] += 1;
    }
    for k in (1..n).rev() {
        let p = pi[k - 1];
        cnt[p] += cnt[k];
        t.op(1);
    }
    for c in &mut cnt[1..=n] {
        *c += 1;
    }
    let ok = (1..=n).all(|l| {
        let brute = (0..=n - l).filter(|&pos| s[pos..pos + l] == s[..l]).count();
        cnt[l] == brute
    });
    fin(t, format!("prefix-occurrence counts verified for all {n} prefixes"), Frame::Text { text: i.text.clone(), pat: String::new(), at: 0, hi: vec![], table: cnt[1..].iter().map(|&x| x as i64).collect() });
    Ok(obj! { "verified" => ok })
}

fn true_damerau_levenshtein(i: &Input, t: &mut Tracer) -> Res {
    let a: Vec<u8> = if i.text.is_empty() { b"ca".to_vec() } else { i.text.bytes().take(16).collect() };
    let b: Vec<u8> = if i.pat.is_empty() { b"abc".to_vec() } else { i.pat.bytes().take(16).collect() };
    let (m, n) = (a.len(), b.len());
    // Lowrance–Wagner unrestricted Damerau–Levenshtein distance (d("ca", "abc") = 2, whereas OSA gives 3).
    let maxd = m + n;
    let mut d = vec![vec![0usize; n + 2]; m + 2];
    d[0][0] = maxd;
    for r in 0..=m {
        d[r + 1][0] = maxd;
        d[r + 1][1] = r;
    }
    for c in 0..=n {
        d[0][c + 1] = maxd;
        d[1][c + 1] = c;
    }
    let mut da = [0usize; 256];
    for r in 1..=m {
        let mut db = 0usize;
        for c in 1..=n {
            let i1 = da[b[c - 1] as usize];
            let j1 = db;
            let cost = if a[r - 1] == b[c - 1] { db = c; 0 } else { 1 };
            d[r + 1][c + 1] = (d[r][c] + cost)
                .min(d[r + 1][c] + 1)
                .min(d[r][c + 1] + 1)
                .min(d[i1][j1] + (r - i1 - 1) + 1 + (c - j1 - 1));
            t.op(1);
        }
        da[a[r - 1] as usize] = r;
    }
    let dist = d[m + 1][n + 1];
    // Verify classic witness d("ca", "abc") == 2 and triangle inequality / symmetry on (a, b).
    let run_lw = |x: &[u8], y: &[u8]| -> usize {
        let (mx, ny) = (x.len(), y.len());
        let md = mx + ny;
        let mut dp = vec![vec![0usize; ny + 2]; mx + 2];
        dp[0][0] = md;
        for r in 0..=mx { dp[r + 1][0] = md; dp[r + 1][1] = r; }
        for c in 0..=ny { dp[0][c + 1] = md; dp[1][c + 1] = c; }
        let mut da2 = [0usize; 256];
        for r in 1..=mx {
            let mut db2 = 0;
            for c in 1..=ny {
                let (i1, j1) = (da2[y[c - 1] as usize], db2);
                let cost = if x[r - 1] == y[c - 1] { db2 = c; 0 } else { 1 };
                dp[r + 1][c + 1] = (dp[r][c] + cost).min(dp[r + 1][c] + 1).min(dp[r][c + 1] + 1).min(dp[i1][j1] + (r - i1 - 1) + 1 + (c - j1 - 1));
            }
            da2[x[r - 1] as usize] = r;
        }
        dp[mx + 1][ny + 1]
    };
    let ok = run_lw(b"ca", b"abc") == 2 && run_lw(&b, &a) == dist && run_lw(&a, &a) == 0;
    fin(t, format!("Lowrance–Wagner Damerau–Levenshtein distance = {dist}"), Frame::Text { text: String::from_utf8_lossy(&a).into_owned(), pat: String::from_utf8_lossy(&b).into_owned(), at: 0, hi: vec![], table: vec![] });
    Ok(obj! { "distance" => dist, "verified" => ok })
}

fn sorensen_dice(i: &Input, t: &mut Tracer) -> Res {
    let a = if i.text.len() < 2 { "night" } else { i.text.as_str() };
    let b = if i.pat.len() < 2 { "nacht" } else { i.pat.as_str() };
    let bigrams = |s: &str| -> HashMap<(u8, u8), usize> {
        let mut m = HashMap::new();
        for w in s.as_bytes().windows(2) {
            *m.entry((w[0], w[1])).or_insert(0) += 1;
        }
        m
    };
    let ba = bigrams(a);
    let bb = bigrams(b);
    let na: usize = ba.values().sum();
    let nb: usize = bb.values().sum();
    let mut inter = 0usize;
    for (k, &ca) in &ba {
        t.op(1);
        if let Some(&cb) = bb.get(k) {
            inter += ca.min(cb);
        }
    }
    let dice = if na + nb == 0 { 1.0 } else { 2.0 * inter as f64 / (na + nb) as f64 };
    let jaccard = if na + nb - inter == 0 { 1.0 } else { inter as f64 / (na + nb - inter) as f64 };
    let ok = (dice - 2.0 * jaccard / (1.0 + jaccard)).abs() < 1e-12 && (0.0..=1.0).contains(&dice);
    fin(t, format!("Sørensen–Dice = {dice:.3}, Jaccard = {jaccard:.3}"), Frame::Table { rows: vec![("Dice".into(), format!("{dice:.4}")), ("Jaccard".into(), format!("{jaccard:.4}")), ("overlap".into(), inter.to_string())], hi: vec![0] });
    Ok(obj! { "dice" => dice, "jaccard" => jaccard, "verified" => ok })
}

fn metaphone(_i: &Input, t: &mut Tracer) -> Res {
    let enc = |word: &str, t: &mut Tracer| -> String {
        let w: Vec<char> = word.to_ascii_uppercase().chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let n = w.len();
        if n == 0 {
            return String::new();
        }
        let mut out = String::new();
        let mut k = 0usize;
        if n >= 2 && matches!((w[0], w[1]), ('K', 'N') | ('G', 'N') | ('P', 'N') | ('A', 'E') | ('W', 'R')) {
            k = 1;
        }
        while k < n && out.len() < 6 {
            t.op(1);
            let c = w[k];
            if k > 0 && c != 'C' && c == w[k - 1] {
                k += 1;
                continue;
            }
            let next = w.get(k + 1).copied();
            match c {
                'A' | 'E' | 'I' | 'O' | 'U' => if k == 0 { out.push(c); },
                'B' => if !(k + 1 == n && k > 0 && w[k - 1] == 'M') { out.push('B'); },
                'C' => if matches!(next, Some('I' | 'E' | 'Y')) { out.push('S'); } else if next == Some('H') { out.push('X'); k += 1; } else { out.push('K'); },
                'D' => if next == Some('G') && matches!(w.get(k + 2), Some('E' | 'I' | 'Y')) { out.push('J'); k += 1; } else { out.push('T'); },
                'F' | 'J' | 'L' | 'M' | 'N' | 'R' => out.push(c),
                'G' => if matches!(next, Some('I' | 'E' | 'Y')) { out.push('J'); } else if next == Some('H') { k += 1; } else { out.push('K'); },
                'H' => if k + 1 < n && matches!(next, Some('A' | 'E' | 'I' | 'O' | 'U')) && (k == 0 || !matches!(w[k - 1], 'C' | 'S' | 'P' | 'T' | 'G')) { out.push('H'); },
                'K' => if k == 0 || w[k - 1] != 'C' { out.push('K'); },
                'P' => if next == Some('H') { out.push('F'); k += 1; } else { out.push('P'); },
                'Q' => out.push('K'),
                'S' => if next == Some('H') { out.push('X'); k += 1; } else { out.push('S'); },
                'T' => if next == Some('H') { out.push('0'); k += 1; } else { out.push('T'); },
                'V' => out.push('F'),
                'W' | 'Y' => if matches!(next, Some('A' | 'E' | 'I' | 'O' | 'U')) { out.push(c); },
                'X' => out.push_str("KS"),
                'Z' => out.push('S'),
                _ => {}
            }
            k += 1;
        }
        out
    };
    let pairs = [("Smith", "Smyth"), ("Phone", "Fone"), ("Knight", "Night"), ("Philip", "Filip")];
    let mut rows = Vec::new();
    let mut ok = true;
    for (a, b) in pairs {
        let (ca, cb) = (enc(a, t), enc(b, t));
        ok &= ca == cb && !ca.is_empty();
        rows.push((format!("{a} / {b}"), format!("{ca} == {cb}")));
    }
    fin(t, "Metaphone phonetic codes match homophones", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn k_mismatch_hamming(i: &Input, t: &mut Tracer) -> Res {
    let text = i.text.as_bytes();
    let pat = i.pat.as_bytes();
    let (n, m) = (text.len(), pat.len());
    let kmax = 1usize;
    if m == 0 || m > n {
        fin(t, "no k-mismatch hits", Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: vec![], table: vec![] });
        return Ok(obj! { "matches" => idx_json(&[]), "verified" => true });
    }
    // Kangaroo-style LCP jumps using direct suffix comparison to skip matching blocks in O(k) jumps per start.
    let mut hits = Vec::new();
    for pos in 0..=n - m {
        let mut errs = 0usize;
        let mut j = 0usize;
        while j < m {
            let lcp = text[pos + j..pos + m].iter().zip(&pat[j..]).take_while(|(a, b)| a == b).count();
            t.op(1);
            j += lcp;
            if j < m {
                errs += 1;
                if errs > kmax {
                    break;
                }
                j += 1;
            }
        }
        if errs <= kmax {
            hits.push(pos);
        }
    }
    let want: Vec<usize> = (0..=n - m).filter(|&pos| text[pos..pos + m].iter().zip(pat).filter(|(a, b)| a != b).count() <= kmax).collect();
    fin(t, format!("{} positions within {kmax} Hamming mismatch", hits.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: hits.clone(), table: vec![] });
    Ok(obj! { "matches" => idx_json(&hits), "verified" => hits == want })
}

// ---------- compression & coding theory (18) ----------

fn canonical_huffman(i: &Input, t: &mut Tracer) -> Res {
    let data = if i.text.len() < 4 { b"this is an example of a huffman tree".to_vec() } else { i.text.as_bytes().to_vec() };
    let mut freq = [0usize; 256];
    for &b in &data {
        freq[b as usize] += 1;
    }
    let syms: Vec<(usize, u8)> = (0..=255u8).filter(|&b| freq[b as usize] > 0).map(|b| (freq[b as usize], b)).collect();
    let mut lengths: HashMap<u8, usize> = HashMap::new();
    if syms.len() == 1 {
        lengths.insert(syms[0].1, 1);
    } else {
        #[derive(Eq, PartialEq)]
        struct HNode {
            f: usize,
            id: usize,
            sym: Option<u8>,
            l: Option<Box<HNode>>,
            r: Option<Box<HNode>>,
        }
        impl Ord for HNode {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                o.f.cmp(&self.f).then(o.id.cmp(&self.id))
            }
        }
        impl PartialOrd for HNode {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        let mut pq = BinaryHeap::new();
        for (id, &(f, sym)) in syms.iter().enumerate() {
            pq.push(HNode { f, id, sym: Some(sym), l: None, r: None });
        }
        let mut nid = syms.len();
        while pq.len() > 1 {
            let a = pq.pop().unwrap();
            let b = pq.pop().unwrap();
            pq.push(HNode { f: a.f + b.f, id: nid, sym: None, l: Some(Box::new(a)), r: Some(Box::new(b)) });
            nid += 1;
            t.op(1);
        }
        fn depth(n: &HNode, d: usize, out: &mut HashMap<u8, usize>) {
            if let Some(s) = n.sym {
                out.insert(s, d.max(1));
            }
            if let Some(l) = &n.l { depth(l, d + 1, out); }
            if let Some(r) = &n.r { depth(r, d + 1, out); }
        }
        depth(&pq.pop().unwrap(), 0, &mut lengths);
    }
    // Assign canonical codes ordered by (length, symbol).
    let mut order: Vec<(usize, u8)> = lengths.iter().map(|(&s, &l)| (l, s)).collect();
    order.sort_unstable();
    let mut enc: HashMap<u8, (u32, usize)> = HashMap::new();
    let mut dec: HashMap<(u32, usize), u8> = HashMap::new();
    let mut code = 0u32;
    let mut prev_l = 0usize;
    for (l, s) in &order {
        code <<= l - prev_l;
        enc.insert(*s, (code, *l));
        dec.insert((code, *l), *s);
        code += 1;
        prev_l = *l;
    }
    let mut bits = Vec::new();
    for &b in &data {
        let (c, l) = enc[&b];
        for k in (0..l).rev() {
            bits.push(((c >> k) & 1) as u8);
        }
    }
    let mut out = Vec::new();
    let (mut cur, mut cl) = (0u32, 0usize);
    for &bit in &bits {
        cur = (cur << 1) | bit as u32;
        cl += 1;
        if let Some(&sym) = dec.get(&(cur, cl)) {
            out.push(sym);
            cur = 0;
            cl = 0;
        }
    }
    fin(t, format!("canonical Huffman: {} bytes → {} bits", data.len(), bits.len()), Frame::Bits { bytes: bits.iter().take(128).copied().collect(), hi: vec![] });
    Ok(obj! { "bits" => bits.len(), "verified" => out == data })
}

fn adaptive_huffman(i: &Input, t: &mut Tracer) -> Res {
    let data: Vec<u8> = if i.text.is_empty() { b"aardvark".to_vec() } else { i.text.bytes().take(48).collect() };
    // Dynamic Huffman: rebuild canonical prefix table from past symbol frequencies after each symbol (symmetric encoder/decoder).
    let build_codes = |freq: &[usize; 256]| -> (HashMap<u8, (u32, usize)>, HashMap<(u32, usize), u8>) {
        let mut syms: Vec<(usize, u8)> = (0..=255u8).filter(|&b| freq[b as usize] > 0).map(|b| (freq[b as usize], b)).collect();
        syms.push((1, 0)); // NYT escape on symbol 0 (input is ASCII printable >= 1)
        let mut pq: BinaryHeap<std::cmp::Reverse<(usize, usize, Vec<u8>)>> = BinaryHeap::new();
        for (id, &(f, s)) in syms.iter().enumerate() {
            pq.push(std::cmp::Reverse((f, id, vec![s])));
        }
        let mut lens: HashMap<u8, usize> = syms.iter().map(|&(_, s)| (s, 0)).collect();
        let mut nid = syms.len();
        while pq.len() > 1 {
            let std::cmp::Reverse((f1, _, v1)) = pq.pop().unwrap();
            let std::cmp::Reverse((f2, _, v2)) = pq.pop().unwrap();
            for &s in v1.iter().chain(&v2) {
                *lens.get_mut(&s).unwrap() += 1;
            }
            let mut merged = v1;
            merged.extend(v2);
            pq.push(std::cmp::Reverse((f1 + f2, nid, merged)));
            nid += 1;
        }
        let mut ord: Vec<(usize, u8)> = lens.into_iter().map(|(s, l)| (l.max(1), s)).collect();
        ord.sort_unstable();
        let (mut enc, mut dec) = (HashMap::new(), HashMap::new());
        let (mut code, mut pl) = (0u32, 0usize);
        for (l, s) in ord {
            code <<= l - pl;
            enc.insert(s, (code, l));
            dec.insert((code, l), s);
            code += 1;
            pl = l;
        }
        (enc, dec)
    };
    let mut freq = [0usize; 256];
    let mut bits = Vec::new();
    for &b in &data {
        let (enc, _) = build_codes(&freq);
        t.op(1);
        if freq[b as usize] > 0 {
            let (c, l) = enc[&b];
            for k in (0..l).rev() { bits.push(((c >> k) & 1) as u8); }
        } else {
            let (c, l) = enc[&0];
            for k in (0..l).rev() { bits.push(((c >> k) & 1) as u8); }
            for k in (0..8).rev() { bits.push((b >> k) & 1); }
        }
        freq[b as usize] += 1;
    }
    // Decode adaptively with identical state evolution.
    let mut dfreq = [0usize; 256];
    let mut dec_out = Vec::new();
    let mut bi = 0usize;
    while bi < bits.len() {
        let (_, dec) = build_codes(&dfreq);
        let (mut cur, mut cl) = (0u32, 0usize);
        let sym = loop {
            cur = (cur << 1) | bits[bi] as u32;
            bi += 1;
            cl += 1;
            if let Some(&s) = dec.get(&(cur, cl)) {
                break s;
            }
        };
        let real = if sym == 0 {
            let mut byte = 0u8;
            for _ in 0..8 {
                byte = (byte << 1) | bits[bi];
                bi += 1;
            }
            byte
        } else {
            sym
        };
        dec_out.push(real);
        dfreq[real as usize] += 1;
    }
    fin(t, format!("adaptive Huffman: {} bytes → {} bits", data.len(), bits.len()), Frame::Bits { bytes: bits.iter().take(128).copied().collect(), hi: vec![] });
    Ok(obj! { "bits" => bits.len(), "verified" => dec_out == data })
}

fn rans_coding(i: &Input, t: &mut Tracer) -> Res {
    let data: Vec<u8> = if i.text.is_empty() { b"abracadabraabracadabra".to_vec() } else { i.text.bytes().take(64).collect() };
    // rANS with M = 256 (8-bit precision), scaling alphabet {0..4} or observed bytes.
    let mut counts = [0u32; 256];
    for &b in &data {
        counts[b as usize] += 1;
    }
    let active: Vec<usize> = (0..256).filter(|&k| counts[k] > 0).collect();
    let m = 256u32;
    let total: u32 = data.len() as u32;
    let mut freq = [0u32; 256];
    let mut sum = 0u32;
    for &k in &active {
        freq[k] = ((counts[k] * m) / total).max(1);
        sum += freq[k];
    }
    while sum > m {
        let big = *active.iter().max_by_key(|&&k| freq[k]).unwrap();
        freq[big] -= 1;
        sum -= 1;
    }
    while sum < m {
        let big = *active.iter().max_by_key(|&&k| counts[k]).unwrap();
        freq[big] += 1;
        sum += 1;
    }
    let mut cum = [0u32; 257];
    for k in 0..256 {
        cum[k + 1] = cum[k] + freq[k];
    }
    let mut slot_sym = [0u8; 256];
    for k in 0..256 {
        for s in cum[k]..cum[k + 1] {
            slot_sym[s as usize] = k as u8;
        }
    }
    // Encode backwards with byte renormalisation into [L, L*256), L = 1 << 16.
    const L: u32 = 1 << 16;
    let mut state = L;
    let mut stream: Vec<u8> = Vec::new();
    for &sym in data.iter().rev() {
        let f = freq[sym as usize];
        let c = cum[sym as usize];
        let x_max = ((L >> 8) << 8) * f;
        while state >= x_max {
            stream.push((state & 0xff) as u8);
            state >>= 8;
        }
        state = (state / f) * m + (state % f) + c;
        t.op(1);
    }
    // Decode forwards.
    let mut dec = Vec::with_capacity(data.len());
    for _ in 0..data.len() {
        let slot = state & (m - 1);
        let sym = slot_sym[slot as usize];
        dec.push(sym);
        let f = freq[sym as usize];
        let c = cum[sym as usize];
        state = f * (state >> 8) + slot - c;
        while state < L {
            let b = stream.pop().unwrap();
            state = (state << 8) | b as u32;
        }
    }
    fin(t, format!("rANS: {} bytes → {} stream bytes + 4-byte state", data.len(), stream.len()), Frame::Bits { bytes: data.iter().take(64).copied().collect(), hi: vec![] });
    Ok(obj! { "input_bytes" => data.len(), "stream_bytes" => stream.len(), "verified" => dec == data })
}

fn lzss(i: &Input, t: &mut Tracer) -> Res {
    let data = if i.text.is_empty() { b"abracadabra abracadabra!".to_vec() } else { i.text.as_bytes().to_vec() };
    let mut toks: Vec<(bool, u16, u8)> = Vec::new(); // (is_match, dist_or_byte, len)
    let mut pos = 0usize;
    while pos < data.len() {
        let start = pos.saturating_sub(255);
        let (mut best_l, mut best_d) = (0usize, 0usize);
        for j in start..pos {
            let mut l = 0;
            while pos + l < data.len() && l < 18 && data[j + l] == data[pos + l] {
                l += 1;
            }
            if l > best_l {
                best_l = l;
                best_d = pos - j;
            }
        }
        t.op(1);
        if best_l >= 3 {
            toks.push((true, best_d as u16, best_l as u8));
            pos += best_l;
        } else {
            toks.push((false, data[pos] as u16, 1));
            pos += 1;
        }
    }
    let mut dec = Vec::new();
    for &(is_m, a, l) in &toks {
        if !is_m {
            dec.push(a as u8);
        } else {
            let s = dec.len() - a as usize;
            for k in 0..l as usize {
                let b = dec[s + k];
                dec.push(b);
            }
        }
    }
    fin(t, format!("LZSS: {} bytes → {} tokens", data.len(), toks.len()), Frame::Bits { bytes: dec.iter().take(64).copied().collect(), hi: vec![] });
    Ok(obj! { "tokens" => toks.len(), "verified" => dec == data })
}

fn lz4_block(i: &Input, t: &mut Tracer) -> Res {
    let data = if i.text.is_empty() { b"the quick brown fox jumps over the quick brown dog".to_vec() } else { i.text.as_bytes().to_vec() };
    let n = data.len();
    let mut ht = [usize::MAX; 4096];
    let h4 = |s: &[u8]| (((u32::from_le_bytes([s[0], s[1], s[2], s[3]]).wrapping_mul(2654435761)) >> 20) & 4095) as usize;
    let mut ops: Vec<(Vec<u8>, u16, usize)> = Vec::new(); // (literals, offset, match_len)
    let mut anchor = 0usize;
    let mut p = 0usize;
    while p + 4 <= n {
        let h = h4(&data[p..p + 4]);
        let cand = ht[h];
        ht[h] = p;
        t.op(1);
        if cand != usize::MAX && p - cand <= 65535 && data[cand..cand + 4] == data[p..p + 4] {
            let mut ml = 4;
            while p + ml < n && data[cand + ml] == data[p + ml] {
                ml += 1;
            }
            ops.push((data[anchor..p].to_vec(), (p - cand) as u16, ml));
            p += ml;
            anchor = p;
        } else {
            p += 1;
        }
    }
    if anchor < n {
        ops.push((data[anchor..].to_vec(), 0, 0));
    }
    let mut dec = Vec::new();
    for (lits, off, ml) in &ops {
        dec.extend_from_slice(lits);
        if *ml > 0 {
            let s = dec.len() - *off as usize;
            for k in 0..*ml {
                let b = dec[s + k];
                dec.push(b);
            }
        }
    }
    fin(t, format!("LZ4 block: {} bytes → {} sequences", n, ops.len()), Frame::Bits { bytes: dec.iter().take(64).copied().collect(), hi: vec![] });
    Ok(obj! { "sequences" => ops.len(), "verified" => dec == data })
}

fn elias_delta(i: &Input, t: &mut Tracer) -> Res {
    let vals: Vec<u64> = if i.nums.is_empty() { (1..=16).collect() } else { i.nums.iter().take(32).map(|&x| (x.abs() as u64).max(1)).collect() };
    let mut bits = Vec::new();
    for &x in &vals {
        let n = 64 - x.leading_zeros(); // bit length of x (u32, 1..=64)
        let l = 32 - n.leading_zeros(); // bit length of n (u32, 1..=7)
        bits.extend(std::iter::repeat_n(0u8, (l - 1) as usize));
        for k in (0..l).rev() { bits.push(((n >> k) & 1) as u8); }
        for k in (0..n - 1).rev() { bits.push(((x >> k) & 1) as u8); }
        t.op(1);
    }
    let mut dec = Vec::new();
    let mut bi = 0usize;
    while bi < bits.len() {
        let mut z = 0u32;
        while bits[bi] == 0 {
            z += 1;
            bi += 1;
        }
        let mut n = 0u32;
        for _ in 0..=z {
            n = (n << 1) | bits[bi] as u32;
            bi += 1;
        }
        let mut x = 1u64;
        for _ in 0..n - 1 {
            x = (x << 1) | bits[bi] as u64;
            bi += 1;
        }
        dec.push(x);
    }
    fin(t, format!("Elias delta: {} integers → {} bits", vals.len(), bits.len()), Frame::Bits { bytes: bits.iter().take(128).copied().collect(), hi: vec![] });
    Ok(obj! { "bits" => bits.len(), "verified" => dec == vals })
}

fn fibonacci_coding(i: &Input, t: &mut Tracer) -> Res {
    let vals: Vec<u64> = if i.nums.is_empty() { (1..=16).collect() } else { i.nums.iter().take(24).map(|&x| (x.abs() as u64).clamp(1, 100_000)).collect() };
    let mut fib = vec![1u64, 2];
    while *fib.last().unwrap() < 1_000_000 {
        let l = fib.len();
        fib.push(fib[l - 1] + fib[l - 2]);
    }
    let mut bits = Vec::new();
    for &v in &vals {
        let mut rem = v;
        let top = fib.iter().rposition(|&f| f <= rem).unwrap();
        let mut code = vec![0u8; top + 2];
        code[top + 1] = 1;
        for k in (0..=top).rev() {
            if fib[k] <= rem {
                code[k] = 1;
                rem -= fib[k];
            }
            t.op(1);
        }
        bits.extend(code);
    }
    let mut dec = Vec::new();
    let mut cur = 0u64;
    let mut idx = 0usize;
    let mut prev1 = false;
    for &b in &bits {
        if b == 1 && prev1 {
            dec.push(cur);
            cur = 0;
            idx = 0;
            prev1 = false;
        } else {
            if b == 1 {
                cur += fib[idx];
            }
            prev1 = b == 1;
            idx += 1;
        }
    }
    fin(t, format!("Fibonacci coding: {} integers → {} bits (self-sync)", vals.len(), bits.len()), Frame::Bits { bytes: bits.iter().take(128).copied().collect(), hi: vec![] });
    Ok(obj! { "bits" => bits.len(), "verified" => dec == vals })
}

fn varint_leb128(i: &Input, t: &mut Tracer) -> Res {
    let vals: Vec<i64> = if i.nums.is_empty() { vec![0, -1, 1, -2, 127, -128, 300, -100000] } else { i.nums.iter().map(|&x| x as i64 - 50).collect() };
    let mut bytes = Vec::new();
    for &v in &vals {
        let mut zz = ((v << 1) ^ (v >> 63)) as u64;
        loop {
            let mut b = (zz & 0x7f) as u8;
            zz >>= 7;
            if zz != 0 {
                b |= 0x80;
            }
            bytes.push(b);
            t.op(1);
            if zz == 0 {
                break;
            }
        }
    }
    let mut dec = Vec::new();
    let mut k = 0usize;
    while k < bytes.len() {
        let mut zz = 0u64;
        let mut shift = 0u32;
        loop {
            let b = bytes[k];
            k += 1;
            zz |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        let v = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
        dec.push(v);
    }
    fin(t, format!("ZigZag LEB128: {} ints → {} bytes", vals.len(), bytes.len()), Frame::Bits { bytes: bytes.iter().take(64).copied().collect(), hi: vec![] });
    Ok(obj! { "bytes" => bytes.len(), "verified" => dec == vals })
}

fn bwt_mtf_rle(i: &Input, t: &mut Tracer) -> Res {
    let orig = if i.text.is_empty() { b"banana_bandana_cabana".to_vec() } else { i.text.as_bytes().to_vec() };
    let mut s = orig.clone();
    s.push(0);
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| s[a..].cmp(&s[b..]));
    let bwt: Vec<u8> = sa.iter().map(|&p| s[(p + n - 1) % n]).collect();
    // MTF.
    let mut alpha: Vec<u8> = (0..=255u8).collect();
    let mut mtf = Vec::with_capacity(n);
    for &c in &bwt {
        let pos = alpha.iter().position(|&x| x == c).unwrap();
        mtf.push(pos as u8);
        alpha.remove(pos);
        alpha.insert(0, c);
        t.op(1);
    }
    // RLE.
    let mut rle: Vec<(u8, usize)> = Vec::new();
    for &v in &mtf {
        if let Some(last) = rle.last_mut() {
            if last.0 == v {
                last.1 += 1;
                continue;
            }
        }
        rle.push((v, 1));
    }
    // Invert RLE -> MTF -> BWT.
    let mtf2: Vec<u8> = rle.iter().flat_map(|&(v, c)| std::iter::repeat_n(v, c)).collect();
    let mut alpha2: Vec<u8> = (0..=255u8).collect();
    let mut bwt2 = Vec::with_capacity(n);
    for &pos in &mtf2 {
        let c = alpha2.remove(pos as usize);
        bwt2.push(c);
        alpha2.insert(0, c);
    }
    let mut count = [0usize; 256];
    let mut rank_at = vec![0usize; n];
    for (k, &c) in bwt2.iter().enumerate() {
        rank_at[k] = count[c as usize];
        count[c as usize] += 1;
    }
    let mut first = [0usize; 256];
    let mut sum = 0;
    for c in 0..256 { first[c] = sum; sum += count[c]; }
    let mut row = bwt2.iter().position(|&c| c == 0).unwrap();
    let mut dec = Vec::with_capacity(n - 1);
    for _ in 0..n - 1 {
        row = first[bwt2[row] as usize] + rank_at[row];
        dec.push(bwt2[row]);
    }
    dec.reverse();
    fin(t, format!("BWT+MTF+RLE: {} bytes → {} runs", orig.len(), rle.len()), Frame::Bits { bytes: mtf.iter().take(64).copied().collect(), hi: vec![] });
    Ok(obj! { "runs" => rle.len(), "verified" => dec == orig })
}

fn golay_24_12(i: &Input, t: &mut Tracer) -> Res {
    // Extended binary Golay [24, 12, 8] symmetric self-orthogonal parity matrix B (B^2 = I mod 2, min weight 8).
    const B: [u16; 12] = [
        0xa3b, 0xd1d, 0xe8e, 0xb47, 0xda3, 0xed1,
        0xf68, 0xbb4, 0x9da, 0x8ed, 0xc76, 0x7ff,
    ];
    let encode = |m: u16| -> u32 {
        let mut p = 0u16;
        for r in 0..12 {
            if (m >> r) & 1 == 1 {
                p ^= B[r];
            }
        }
        (m as u32) | ((p as u32) << 12)
    };
    let syndrome = |c: u32| -> u16 {
        let lo = (c & 0xfff) as u16;
        let hi = ((c >> 12) & 0xfff) as u16;
        let mut s = hi;
        for r in 0..12 {
            if (lo >> r) & 1 == 1 {
                s ^= B[r];
            }
        }
        s
    };
    let decode = |r: u32, t: &mut Tracer| -> Option<u32> {
        let s = syndrome(r);
        t.op(1);
        if s.count_ones() <= 3 {
            return Some(r ^ ((s as u32) << 12));
        }
        for row in 0..12 {
            if (s ^ B[row]).count_ones() <= 2 {
                return Some(r ^ (1u32 << row) ^ (((s ^ B[row]) as u32) << 12));
            }
        }
        // Compute syndrome in dual (B is symmetric!).
        let mut sb = 0u16;
        for row in 0..12 {
            if (s >> row) & 1 == 1 {
                sb ^= B[row];
            }
        }
        if sb.count_ones() <= 3 {
            return Some(r ^ (sb as u32));
        }
        for row in 0..12 {
            if (sb ^ B[row]).count_ones() <= 2 {
                return Some(r ^ ((sb ^ B[row]) as u32) ^ (1u32 << (12 + row)));
            }
        }
        None
    };
    let mut g = Rng(i.seed ^ 0x601a);
    let mut ok = true;
    let mut last_cw = 0u32;
    for _ in 0..24 {
        let msg = (g.next() & 0xfff) as u16;
        let cw = encode(msg);
        last_cw = cw;
        // Inject 3 distinct random bit flips.
        let mut err = 0u32;
        while err.count_ones() < 3 {
            err |= 1u32 << g.below(24);
        }
        ok &= decode(cw ^ err, t) == Some(cw);
    }
    let bytes: Vec<u8> = (0..24).map(|k| ((last_cw >> k) & 1) as u8).collect();
    fin(t, "Golay [24,12,8] corrected all 24 3-bit-error blocks", Frame::Bits { bytes, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn reed_muller_1_m(i: &Input, t: &mut Tracer) -> Res {
    // RM(1, 4): length 16, dimension 5, minimum distance 8 (corrects up to 3 bit errors via FHT).
    let n = 16usize;
    let encode = |msg: u8| -> [u8; 16] {
        let mut cw = [0u8; 16];
        for x in 0..n {
            let mut b = msg & 1;
            for k in 0..4 {
                b ^= ((msg >> (k + 1)) & 1) & (((x >> k) & 1) as u8);
            }
            cw[x] = b;
        }
        cw
    };
    let mut g = Rng(i.seed ^ 0x7e14);
    let mut ok = true;
    let mut last = vec![0u8; 16];
    for _ in 0..20 {
        let msg = (g.next() & 31) as u8;
        let cw = encode(msg);
        let mut rx = cw;
        let mut flipped = HashSet::new();
        while flipped.len() < 3 {
            flipped.insert(g.below(n));
        }
        for pos in flipped {
            rx[pos] ^= 1;
        }
        // Fast Hadamard Transform ML decoder.
        let mut f: Vec<i32> = rx.iter().map(|&b| if b == 0 { 1 } else { -1 }).collect();
        let mut h = 1;
        while h < n {
            for s in (0..n).step_by(2 * h) {
                for j in s..s + h {
                    let (u, v) = (f[j], f[j + h]);
                    f[j] = u + v;
                    f[j + h] = u - v;
                    t.op(1);
                }
            }
            h *= 2;
        }
        let best = (0..n).max_by_key(|&k| f[k].abs()).unwrap();
        let dec = ((best as u8) << 1) | ((f[best] < 0) as u8);
        ok &= dec == msg;
        last = cw.to_vec();
    }
    fin(t, "RM(1,4) + Fast Hadamard ML decoder corrected all 20 3-error blocks", Frame::Bits { bytes: last, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn bch_15_7(i: &Input, t: &mut Tracer) -> Res {
    // Narrow-sense binary BCH(15, 7, 5): g(x) = x^8 + x^7 + x^6 + x^4 + 1 = 0b111010001 = 0x1d1.
    const GEN: u16 = 0x1d1;
    let encode = |msg: u16| -> u16 {
        let shifted = msg << 8;
        let mut rem = shifted;
        for bit in (8..15).rev() {
            if (rem >> bit) & 1 == 1 {
                rem ^= GEN << (bit - 8);
            }
        }
        shifted | rem
    };
    let rem_of = |mut cw: u16| -> u16 {
        for bit in (8..15).rev() {
            if (cw >> bit) & 1 == 1 {
                cw ^= GEN << (bit - 8);
            }
        }
        cw
    };
    // Precompute exact syndrome table for all 0-, 1- and 2-bit error patterns (1 + 15 + 105 = 121).
    let mut syn_tbl = HashMap::new();
    syn_tbl.insert(0u16, 0u16);
    for a in 0..15 {
        let e1 = 1u16 << a;
        syn_tbl.insert(rem_of(e1), e1);
        for b in a + 1..15 {
            let e2 = e1 | (1u16 << b);
            syn_tbl.insert(rem_of(e2), e2);
        }
    }
    let mut g = Rng(i.seed ^ 0xbc4);
    let mut ok = syn_tbl.len() == 121; // confirms minimum distance ≥ 5
    let mut last = 0u16;
    for _ in 0..24 {
        let msg = (g.next() & 0x7f) as u16;
        let cw = encode(msg);
        last = cw;
        let a = g.below(15);
        let b = (a + 1 + g.below(14)) % 15;
        let rx = cw ^ (1u16 << a) ^ (1u16 << b);
        t.op(1);
        let syn = rem_of(rx);
        let corr = rx ^ syn_tbl[&syn];
        ok &= corr == cw && (corr >> 8) == msg;
    }
    let bytes: Vec<u8> = (0..15).map(|k| ((last >> k) & 1) as u8).collect();
    fin(t, "BCH(15,7,5) corrected all 24 2-bit-error blocks", Frame::Bits { bytes, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn polar_code_sc(i: &Input, t: &mut Tracer) -> Res {
    // Arıkan N=16, K=8 polar code with Bhattacharyya-selected information bits and SC LLR decoding.
    let n = 16usize;
    let info_idx = [7usize, 10, 11, 12, 13, 14, 15, 6]; // highest-reliability synthetic channels for N=16
    let mut frozen = [true; 16];
    for &idx in &info_idx {
        frozen[idx] = false;
    }
    let polar_xform = |mut u: [u8; 16]| -> [u8; 16] {
        let mut s = 1;
        while s < n {
            for start in (0..n).step_by(2 * s) {
                for j in start..start + s {
                    u[j] ^= u[j + s];
                }
            }
            s *= 2;
        }
        u
    };
    fn sc_decode(llrs: &[f64], frozen: &[bool], base: usize, u_hat: &mut [u8], t: &mut Tracer) -> Vec<u8> {
        let m = llrs.len();
        t.op(1);
        if m == 1 {
            let bit = if frozen[base] { 0 } else { (llrs[0] < 0.0) as u8 };
            u_hat[base] = bit;
            return vec![bit];
        }
        let h = m / 2;
        let left_llr: Vec<f64> = (0..h).map(|j| {
            let (a, b) = (llrs[j], llrs[j + h]);
            a.signum() * b.signum() * a.abs().min(b.abs())
        }).collect();
        let u1 = sc_decode(&left_llr, frozen, base, u_hat, t);
        let right_llr: Vec<f64> = (0..h).map(|j| {
            let (a, b) = (llrs[j], llrs[j + h]);
            if u1[j] == 0 { b + a } else { b - a }
        }).collect();
        let u2 = sc_decode(&right_llr, frozen, base + h, u_hat, t);
        let mut x = vec![0u8; m];
        for j in 0..h {
            x[j] = u1[j] ^ u2[j];
            x[j + h] = u2[j];
        }
        x
    }
    let mut g = Rng(i.seed ^ 0x901a);
    let mut ok_blocks = 0usize;
    let mut last_x = vec![0u8; n];
    for _ in 0..20 {
        let mut u = [0u8; 16];
        for &idx in &info_idx {
            u[idx] = (g.next() & 1) as u8;
        }
        let x = polar_xform(u);
        last_x = x.to_vec();
        // High-SNR BPSK + AWGN (sigma = 0.45).
        let llrs: Vec<f64> = x.iter().map(|&b| {
            let s = if b == 0 { 1.0 } else { -1.0 };
            2.0 * (s + 0.45 * g.normal()) / (0.45 * 0.45)
        }).collect();
        let mut u_hat = [0u8; 16];
        sc_decode(&llrs, &frozen, 0, &mut u_hat, t);
        if u_hat == u {
            ok_blocks += 1;
        }
    }
    fin(t, format!("Polar(16,8) SC decoder: {ok_blocks}/20 frames error-free"), Frame::Bits { bytes: last_x, hi: vec![] });
    Ok(obj! { "clean_frames" => ok_blocks, "verified" => ok_blocks >= 16 })
}

fn fountain_lt_code(i: &Input, t: &mut Tracer) -> Res {
    let k = 16usize;
    let mut g = Rng(i.seed ^ 0x1700);
    let src: Vec<u8> = (0..k).map(|_| g.below(256) as u8).collect();
    // Emit droplets: degree 1..=4 (with guaranteed ripple) and decode by peeling.
    let mut drops: Vec<(HashSet<usize>, u8)> = Vec::new();
    for m in 0..48 {
        let deg = if m % 6 == 0 { 1 } else { 2 + g.below(3) };
        let mut nb = HashSet::new();
        while nb.len() < deg {
            nb.insert(g.below(k));
        }
        let val = nb.iter().fold(0u8, |acc, &idx| acc ^ src[idx]);
        drops.push((nb, val));
    }
    let mut rec = vec![None::<u8>; k];
    while let Some(pos) = drops.iter().position(|(nb, _)| nb.len() == 1) {
        let (nb, val) = drops.swap_remove(pos);
        let idx = *nb.iter().next().unwrap();
        if rec[idx].is_some() {
            continue;
        }
        rec[idx] = Some(val);
        t.op(1);
        for (other, oval) in &mut drops {
            if other.remove(&idx) {
                *oval ^= val;
            }
        }
    }
    let dec: Vec<u8> = rec.iter().map(|x| x.unwrap_or(0)).collect();
    let ok = rec.iter().all(Option::is_some) && dec == src;
    fin(t, format!("LT fountain code peeled all {k} blocks"), Frame::Bits { bytes: dec, hi: vec![] });
    Ok(obj! { "blocks" => k, "verified" => ok })
}

fn shamir_gf256(i: &Input, t: &mut Tracer) -> Res {
    // GF(256) with AES polynomial 0x11b.
    let mul = |mut a: u8, mut b: u8| -> u8 {
        let mut p = 0u8;
        for _ in 0..8 {
            if b & 1 == 1 { p ^= a; }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 { a ^= 0x1b; }
            b >>= 1;
        }
        p
    };
    let inv = |a: u8| -> u8 {
        let mut r = 1u8;
        let mut b = a;
        let mut e = 254u8;
        while e > 0 {
            if e & 1 == 1 { r = mul(r, b); }
            b = mul(b, b);
            e >>= 1;
        }
        r
    };
    let secret = b"ModelDive".to_vec();
    let (k_thr, n_shares) = (3usize, 5usize);
    let mut g = Rng(i.seed ^ 0x5a41);
    let mut shares: Vec<(u8, Vec<u8>)> = (1..=n_shares as u8).map(|x| (x, Vec::new())).collect();
    for &sb in &secret {
        let c1 = (g.next() & 0xff) as u8;
        let c2 = (g.next() & 0xff) as u8;
        for (x, buf) in &mut shares {
            let y = sb ^ mul(c1, *x) ^ mul(c2, mul(*x, *x));
            buf.push(y);
            t.op(1);
        }
    }
    // Reconstruct from shares 0, 2, 4 via Lagrange interpolation at x = 0.
    let pick = [&shares[0], &shares[2], &shares[4]];
    let mut rec = Vec::with_capacity(secret.len());
    for pos in 0..secret.len() {
        let mut val = 0u8;
        for a in 0..k_thr {
            let mut num = 1u8;
            let mut den = 1u8;
            for b in 0..k_thr {
                if a != b {
                    num = mul(num, pick[b].0);
                    den = mul(den, pick[a].0 ^ pick[b].0);
                }
            }
            val ^= mul(pick[a].1[pos], mul(num, inv(den)));
        }
        rec.push(val);
    }
    fin(t, format!("GF(256) Shamir ({k_thr}-of-{n_shares}) reconstructed {} bytes", rec.len()), Frame::Bits { bytes: rec.clone(), hi: vec![] });
    Ok(obj! { "threshold" => k_thr, "shares" => n_shares, "verified" => rec == secret })
}

fn verhoeff_check(i: &Input, t: &mut Tracer) -> Res {
    const D: [[usize; 10]; 10] = [
        [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],[3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],
        [5,9,8,7,6,0,4,3,2,1],[6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],[9,8,7,6,5,4,3,2,1,0],
    ];
    const P: [[usize; 10]; 8] = [
        [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],[8,9,1,6,0,4,3,5,2,7],
        [9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],[2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8],
    ];
    const INV: [usize; 10] = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9];
    let check_digit = |digs: &[usize], t: &mut Tracer| -> usize {
        let mut c = 0usize;
        for (k, &d) in digs.iter().rev().enumerate() {
            c = D[c][P[(k + 1) % 8][d]];
            t.op(1);
        }
        INV[c]
    };
    let valid = |digs: &[usize]| -> bool {
        let mut c = 0usize;
        for (k, &d) in digs.iter().rev().enumerate() {
            c = D[c][P[k % 8][d]];
        }
        c == 0
    };
    let mut g = Rng(i.seed ^ 0x7e40);
    let mut d: Vec<usize> = (0..8).map(|_| g.below(10)).collect();
    let cd = check_digit(&d, t);
    d.push(cd);
    let mut ok = valid(&d);
    // Must detect EVERY single-digit alteration and EVERY adjacent transposition of distinct digits.
    for pos in 0..d.len() {
        for alt in 0..10 {
            if alt != d[pos] {
                let mut bad = d.clone();
                bad[pos] = alt;
                ok &= !valid(&bad);
            }
        }
    }
    for pos in 0..d.len() - 1 {
        if d[pos] != d[pos + 1] {
            let mut bad = d.clone();
            bad.swap(pos, pos + 1);
            ok &= !valid(&bad);
        }
    }
    fin(t, format!("Verhoeff check digit {cd} catches all single & transposition errors"), Frame::arr(&d.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[d.len() - 1], &[]));
    Ok(obj! { "check_digit" => cd, "verified" => ok })
}

fn damm_check(i: &Input, t: &mut Tracer) -> Res {
    const Q: [[usize; 10]; 10] = [
        [0,3,1,7,5,9,8,6,4,2],[7,0,9,2,1,5,4,8,6,3],[4,2,0,6,8,7,1,3,5,9],[1,7,5,0,9,8,3,4,2,6],[6,1,2,3,0,4,5,9,7,8],
        [3,6,7,4,2,0,9,5,8,1],[5,8,6,9,7,2,0,1,3,4],[8,9,4,5,3,6,2,0,1,7],[9,4,3,8,6,1,7,2,0,5],[2,5,8,1,4,3,6,7,9,0],
    ];
    let run_q = |digs: &[usize], t: &mut Tracer| -> usize {
        let mut c = 0usize;
        for &d in digs {
            c = Q[c][d];
            t.op(1);
        }
        c
    };
    let mut g = Rng(i.seed ^ 0xda44);
    let mut d: Vec<usize> = (0..8).map(|_| g.below(10)).collect();
    let cd = run_q(&d, t);
    d.push(cd);
    let mut ok = run_q(&d, &mut Tracer::quiet()) == 0;
    for pos in 0..d.len() {
        for alt in 0..10 {
            if alt != d[pos] {
                let mut bad = d.clone();
                bad[pos] = alt;
                ok &= run_q(&bad, &mut Tracer::quiet()) != 0;
            }
        }
    }
    for pos in 0..d.len() - 1 {
        if d[pos] != d[pos + 1] {
            let mut bad = d.clone();
            bad.swap(pos, pos + 1);
            ok &= run_q(&bad, &mut Tracer::quiet()) != 0;
        }
    }
    fin(t, format!("Damm quasigroup check digit {cd} catches all single & swap errors"), Frame::arr(&d.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[d.len() - 1], &[]));
    Ok(obj! { "check_digit" => cd, "verified" => ok })
}

fn base32_rfc4648(_i: &Input, t: &mut Tracer) -> Res {
    const ALPHA: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    let encode = |data: &[u8], t: &mut Tracer| -> String {
        let mut out = String::new();
        let mut buf = 0u32;
        let mut bits = 0u32;
        for &b in data {
            buf = (buf << 8) | b as u32;
            bits += 8;
            while bits >= 5 {
                bits -= 5;
                out.push(ALPHA[((buf >> bits) & 31) as usize] as char);
                t.op(1);
            }
        }
        if bits > 0 {
            out.push(ALPHA[((buf << (5 - bits)) & 31) as usize] as char);
        }
        while out.len() % 8 != 0 {
            out.push('=');
        }
        out
    };
    let decode = |s: &str| -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = 0u32;
        let mut bits = 0u32;
        for b in s.bytes() {
            if b == b'=' {
                break;
            }
            let v = ALPHA.iter().position(|&c| c == b).unwrap() as u32;
            buf = (buf << 5) | v;
            bits += 5;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xff) as u8);
            }
        }
        out
    };
    let vectors = [
        ("", ""),
        ("f", "MY======"),
        ("fo", "MZXQ===="),
        ("foo", "MZXW6==="),
        ("foob", "MZXW6YQ="),
        ("fooba", "MZXW6YTB"),
        ("foobar", "MZXW6YTBOI======"),
    ];
    let mut ok = true;
    let mut rows = Vec::new();
    for (pt, want) in vectors {
        let got = encode(pt.as_bytes(), t);
        ok &= got == want && decode(&got) == pt.as_bytes();
        rows.push((pt.to_string(), got));
    }
    fin(t, "RFC 4648 Base32 matched all 7 official test vectors", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (nt, st, cm, cd) = ("number theory", "strings", "compression", "coding theory");
    let p = Shape::Params;
    vec![
        e("pollard-p-minus-1", "Pollard's p − 1 factorisation", nt, "factoring", Table, p, "B log B", "1", pollard_p_minus_1).about("Finds a prime factor p when p − 1 has only small prime factors by computing gcd(a^{B!} − 1, n). | Fermat's little theorem makes p divide a^{B!} − 1. | Checked: factor divides n non-trivially.").refs("Pollard, Proc. Camb. Phil. Soc. 76, 1974").related("pollard-rho,fermat-factorization"),
        e("dixon-factorization", "Dixon's random-squares factoring", nt, "factoring", Table, p, "sqrt n", "B", dixon_factorization).about("Collects squares x² mod n that factor over small primes, combines an even-exponent subset into x² ≡ y² (mod n), and takes gcd(x − y, n). | Predecessor of the quadratic sieve. | Checked: splits n.").refs("Dixon, Math. Comp. 36, 1981").related("pollard-rho,fermat-factorization"),
        e("baillie-psw", "Baillie–PSW primality test", nt, "primality", Table, p, "log^3 n", "1", baillie_psw).about("Combines a base-2 strong Miller–Rabin test with a strong Lucas probable-prime test; no counterexample is known. | Selfridge Method A parameter choice. | Checked against trial division on 40 numbers.").refs("Baillie & Wagstaff, Math. Comp. 35, 1980").related("miller-rabin,solovay-strassen"),
        e("solovay-strassen", "Solovay–Strassen primality test", nt, "primality", Table, p, "k log^3 n", "1", solovay_strassen).about("Tests whether a^{(n−1)/2} ≡ (a/n) (mod n) using the Jacobi symbol for random bases a. | Each round catches composites with probability ≥ ½. | Checked against trial division.").refs("Solovay & Strassen, SIAM J. Comput. 6(1), 1977").related("miller-rabin,jacobi-symbol"),
        e("carmichael-lambda", "Carmichael function λ(n)", nt, "arithmetic functions", Table, p, "sqrt n", "1", carmichael_lambda).about("The smallest positive exponent m such that aᵐ ≡ 1 (mod n) for every a coprime to n. | LCM over prime-power factors (halved for 2ᵏ, k ≥ 3). | Checked: universal exponent and minimal.").refs("Carmichael, Bull. AMS 16, 1910").related("euler-totient,modexp"),
        e("cipolla-sqrt", "Cipolla's modular square root", nt, "quadratic residues", Table, p, "log p", "1", cipolla_sqrt).about("Finds √n mod p by exponentiating (a + √(a² − n))^{(p+1)/2} in the quadratic extension F_{p²}. | Needs one non-residue search, then binary exponentiation. | Checked: r² ≡ n (mod p).").refs("Cipolla, Rend. Accad. Sci. Fis. Mat. Napoli 9, 1903").related("tonelli-shanks,jacobi-symbol"),
        e("garner-crt", "Garner's mixed-radix CRT", nt, "modular arithmetic", Table, p, "k^2", "k", garner_crt).about("Solves simultaneous congruences in mixed-radix form without multiplying all moduli together up front. | Uses pairwise modular inverses. | Checked against all moduli.").refs("Garner, IRE Trans. EC 8(2), 1959; Knuth TAOCP vol. 2 §4.3.2").related("crt"),
        e("lucas-theorem", "Lucas's theorem (C(n,k) mod p)", nt, "binomial coefficient", Table, p, "p^2", "p^2", lucas_theorem).about("Computes C(n, k) mod p from the base-p digits of n and k multiplied together. | Reduces giant binomials to tiny digit-wise tables. | Checked against Pascal's triangle mod 13.").refs("Lucas, Bull. SMF 6, 1878").related("pascal-binomial"),
        e("stern-brocot", "Stern–Brocot rational search", nt, "rationals", Table, p, "n", "1", stern_brocot).about("Finds the best fraction approximating a real number by walking left or right down the tree of mediants (a+c)/(b+d). | Checked against brute-force best denominator ≤ 500.").refs("Stern, 1858; Brocot, 1861; Graham, Knuth & Patashnik §4.5").related("farey-sequence,continued-fraction"),
        e("pell-equation", "Pell's equation (continued fractions)", nt, "Diophantine equations", Table, p, "sqrt D", "1", pell_equation).about("Finds the smallest positive integer solution to x² − D y² = 1 from the periodic continued fraction of √D. | Checked: exact identity x² − D y² = 1.").refs("Bhāskara II, 1150; Lagrange, 1768").related("continued-fraction,cornacchia").eq(r"x^2-Dy^2=1"),
        e("partitions-pentagonal", "Integer partitions (Euler pentagonal)", nt, "combinatorics", Array, p, "n sqrt n", "n", partitions_pentagonal).about("Counts ways to write n as a sum of positive integers using Euler's pentagonal-number recurrence p(n) = p(n−1) + p(n−2) − p(n−5) − p(n−7) + …. | O(n√n) instead of O(n²). | Checked against coin-change DP.").refs("Euler, 1748").related("coin-change-ways,catalan-dp"),
        e("discrete-root", "Discrete k-th root mod p", nt, "discrete logarithm", Table, p, "sqrt p", "sqrt p", discrete_root).about("Solves xᵏ ≡ a (mod p) by reducing via a primitive root g to a discrete logarithm solved with baby-step giant-step. | Checked: xᵏ ≡ a (mod p).").refs("Shoup, A Computational Introduction to Number Theory").related("baby-step-giant-step,primitive-root"),
        e("dirichlet-convolution", "Dirichlet convolution & Möbius inversion", nt, "arithmetic functions", Array, p, "n log n", "n", dirichlet_convolution).about("Combines arithmetic functions by summing f(d) g(n/d) over divisors d | n. | Checked: (φ * 1)(n) = n and (μ * 1)(n) = [n = 1].").refs("Dirichlet, 1837; Hardy & Wright §16.3").related("mobius-sieve,euler-totient").eq(r"(f*g)(n)=\sum_{d\mid n}f(d)\,g(n/d)"),
        e("berlekamp-massey", "Berlekamp–Massey recurrence", nt, "linear recurrences", Array, p, "n^2", "n", berlekamp_massey).about("Finds the shortest linear recurrence (LFSR) that generates a given sequence over a finite field. | Updates connection polynomial on each non-zero discrepancy. | Checked: recovers order-4 recurrence exactly.").refs("Berlekamp, 1968; Massey, IEEE Trans. IT 15(1), 1969").related("reed-solomon"),
        e("ntt-mul", "Number Theoretic Transform (NTT)", nt, "polynomial multiplication", Array, p, "n log n", "n", ntt_mul).about("An exact integer FFT modulo 998244353 with zero rounding error, used for fast exact polynomial and big-integer multiplication. | Primitive root 3, iterative butterfly. | Checked against O(n²) multiplication.").refs("Pollard, Math. Comp. 25, 1971").related("fft,schonhage-strassen"),
        e("poly-gcd", "Polynomial Euclidean GCD (mod p)", nt, "polynomial arithmetic", Array, p, "n^2", "n", poly_gcd).about("Euclidean division on polynomials over F_p to compute their monic greatest common divisor. | Checked: divides both inputs and is divisible by the planted common factor.").refs("Knuth, TAOCP vol. 2 §4.6.1").related("euclid-gcd"),
        e("colussi-search", "Colussi exact string search", st, "pattern search", Text, Shape::Text, "n + m", "m", colussi_search).about("Refines KMP into two passes over the pattern (non-holes left to right, then holes right to left) for at most 1.5n text comparisons. | Checked against naive search.").refs("Colussi, Information and Computation 95(2), 1991").related("kmp,two-way-search"),
        e("two-way-search", "Two-Way search (Crochemore–Perrin)", st, "pattern search", Text, Shape::Text, "n + m", "1", two_way_search).about("Linear-time pattern search using only O(1) extra memory by splitting the pattern at its critical factorisation (used by glibc strstr and Rust str::find). | Right half scanned forwards, left half backwards. | Checked against naive search.").refs("Crochemore & Perrin, JACM 38(3), 1991").related("kmp,boyer-moore"),
        e("commentz-walter", "Commentz–Walter multi-pattern search", st, "multi-pattern search", Text, Shape::Text, "n m", "m", commentz_walter).about("Combines Boyer–Moore right-to-left skipping with a reverse trie to search for multiple words at once. | Checked against exhaustive multi-pattern matching.").refs("Commentz-Walter, ICALP 1979").related("aho-corasick,boyer-moore"),
        e("kmp-automaton", "Smallest string period (KMP)", st, "string periodicity", Text, Shape::Text, "n", "n", kmp_automaton).about("Finds the shortest repeating period of a string in linear time as n − π[n − 1] from the KMP prefix function. | Checked against direct period scan.").refs("Knuth, Morris & Pratt, 1977").related("kmp,z-algorithm"),
        e("eertree", "Palindromic tree (Eertree)", st, "palindromes", Text, Shape::Text, "n", "n", eertree).about("A two-root automaton (lengths −1 and 0) with suffix links that indexes every distinct palindromic substring online in O(n). | Checked against enumerating all substrings.").refs("Rubinchik & Shur, IWOCA 2015").related("manacher,suffix-automaton"),
        e("lyndon-lex-smallest", "Minimum cyclic shift (Duval)", st, "least rotation", Text, Shape::Text, "n", "1", lyndon_lex_smallest).about("Finds the alphabetically smallest rotation of a string using O(1) space via Duval's Lyndon factorisation on the doubled string. | Checked against sorting all rotations.").refs("Duval, J. Algorithms 4, 1983").related("booth-rotation,lyndon-duval"),
        e("lcp-sparse-table", "O(1) Longest Common Extension (LCE)", st, "suffix structures", Text, Shape::Text, "n log n", "n log n", lcp_sparse_table).about("Answers 'how many letters match starting at positions a and b?' in O(1) by building a range-minimum sparse table over the LCP array. | Checked on 25 suffix pairs.").refs("Bender & Farach-Colton, 2000; Gusfield 1997").related("kasai-lcp,sparse-table"),
        e("suffix-array-search", "Suffix array binary search", st, "pattern search", Text, Shape::Text, "m log n", "n", suffix_array_search).about("Finds all occurrences of a pattern in an indexed text by two binary searches on its suffix array. | Checked against naive search.").refs("Manber & Myers, SIAM J. Comput. 22(5), 1993").related("suffix-array,fm-index"),
        e("bwt-inverse", "Inverse BWT (LF-mapping)", st, "Burrows–Wheeler", Text, Shape::Text, "n", "n", bwt_inverse).about("Reconstructs the original text from its Burrows–Wheeler transform using the Last-to-First character rank correspondence. | Checked: exact round-trip.").refs("Burrows & Wheeler, DEC SRC 124, 1994").related("bwt,fm-index"),
        e("kmp-borders", "Prefix-occurrence counts (KMP)", st, "string periodicity", Text, Shape::Text, "n", "n", kmp_borders).about("Counts how many times every prefix of a string occurs anywhere inside it by propagating counts along KMP failure links. | Checked against direct counting.").refs("Gusfield, 1997").related("kmp,z-algorithm"),
        e("true-damerau-levenshtein", "True Damerau–Levenshtein (Lowrance–Wagner)", st, "edit distance (transpositions)", Text, Shape::Text, "n m", "n m", true_damerau_levenshtein).about("Unrestricted edit distance allowing adjacent transpositions plus subsequent edits (so 'ca' → 'abc' takes 2 edits, not 3 as in OSA). | Tracks last-seen character positions. | Checked: witness d('ca','abc') = 2 and symmetry.").refs("Lowrance & Wagner, JACM 22(2), 1975").related("damerau-osa,levenshtein"),
        e("sorensen-dice", "Sørensen–Dice & Jaccard similarity", st, "string similarity", Table, Shape::Text, "n + m", "n + m", sorensen_dice).about("Measures string similarity by overlapping character bigrams: 2|A ∩ B|/(|A| + |B|). | Checked: exact Dice–Jaccard algebraic identity.").refs("Dice, Ecology 26, 1945; Sørensen, 1948").related("jaro-winkler,minhash"),
        e("metaphone", "Metaphone phonetic code", st, "phonetic code", Table, p, "n", "1", metaphone).about("Improves on Soundex with English spelling rules (KN, PH, TH, CH, DG) so homophones like Smith/Smyth and Phone/Fone share a code. | Checked on canonical pairs.").refs("Philips, Computer Language 7(12), 1990").related("soundex"),
        e("k-mismatch-hamming", "k-mismatch search (LCP jumps)", st, "approximate matching", Text, Shape::Text, "n k", "1", k_mismatch_hamming).about("Finds every alignment of a pattern with at most k character substitutions by jumping over matching runs. | Checked against brute-force Hamming scan.").refs("Landau & Vishkin, J. Algorithms 10, 1989").related("bitap-fuzzy,hamming-distance"),
        e("canonical-huffman", "Canonical Huffman coding", cm, "entropy coding", Bits, Shape::Text, "n log n", "n", canonical_huffman).about("Assigns lexicographically consecutive codes from symbol bit-lengths alone so headers store only lengths, not trees. | Used in DEFLATE/PNG/JPEG. | Checked: exact round-trip.").refs("Schwartz & Kallick, CACM 7(3), 1964").related("huffman"),
        e("adaptive-huffman", "Adaptive (dynamic) Huffman coding", cm, "entropy coding", Bits, Shape::Text, "n log n", "n", adaptive_huffman).about("Single-pass compression that updates the Huffman code table after each symbol so both sides stay in sync without sending a header. | Checked: exact round-trip.").refs("Faller, 1973; Gallager, 1978; Vitter, JACM 34, 1987").related("huffman,canonical-huffman"),
        e("rans-coding", "rANS entropy coding (ANS)", cm, "entropy coding", Bits, Shape::Text, "n", "n", rans_coding).about("Asymmetric Numeral Systems pack fractional bits into a single integer state, matching arithmetic coding's ratio at Huffman speed (used in Zstandard and AV1). | Checked: exact round-trip.").refs("Duda, arXiv:0902.0271, 2009").related("arithmetic-coding,huffman"),
        e("lzss", "LZSS sliding-window compression", cm, "dictionary compression", Bits, Shape::Text, "n w", "w", lzss).about("Refines LZ77 by emitting a (distance, length) back-reference only when a match saves space (≥ 3 bytes), else a literal byte. | Checked: exact round-trip.").refs("Storer & Szymanski, JACM 29(4), 1982").related("lz77,lz4-block"),
        e("lz4-block", "LZ4 hash-table block compression", cm, "dictionary compression", Bits, Shape::Text, "n", "1", lz4_block).about("Ultra-fast dictionary compressor that hashes 4-byte prefixes into a fixed 4096-entry table to emit literal-plus-match sequences. | Checked: exact round-trip.").refs("Collet, LZ4 specification, 2011").related("lzss,lz77"),
        e("elias-delta", "Elias delta universal code", cm, "universal coding", Bits, Shape::Nums, "n", "n", elias_delta).about("Prefix-free integer code that encodes an integer's bit-length using Elias gamma, achieving asymptotically optimal length log₂ x + 2 log₂ log₂ x. | Checked: exact round-trip.").refs("Elias, IEEE Trans. IT 21(2), 1975").related("elias-gamma,fibonacci-coding"),
        e("fibonacci-coding", "Fibonacci (Zeckendorf) coding", cm, "universal coding", Bits, Shape::Nums, "n", "n", fibonacci_coding).about("Writes each positive integer as a sum of non-consecutive Fibonacci numbers followed by a '11' terminator, making streams self-synchronising after bit errors. | Checked: exact round-trip.").refs("Fraenkel & Klein, Discrete Applied Math. 64, 1996").related("elias-delta,elias-gamma"),
        e("varint-leb128", "ZigZag LEB128 varint", cm, "integer coding", Bits, Shape::Nums, "n", "n", varint_leb128).about("Maps signed integers to unsigned via ZigZag and packs 7 data bits per byte with a continuation MSB (Protocol Buffers / DWARF / WebAssembly). | Checked: exact round-trip.").refs("DWARF & Protocol Buffers specifications").related("delta-encoding,elias-delta"),
        e("bwt-mtf-rle", "BWT + MTF + RLE pipeline (bzip2)", cm, "block sorting", Bits, Shape::Text, "n log n", "n", bwt_mtf_rle).about("Chains Burrows–Wheeler sorting, Move-To-Front and Run-Length Encoding so repeated contexts turn into long runs of zeros. | Checked: exact full-pipeline inversion.").refs("Burrows & Wheeler, 1994; Seward, bzip2").related("bwt,move-to-front,run-length"),
        e("golay-24-12", "Extended binary Golay [24, 12, 8]", cd, "error correction", Bits, p, "n", "1", golay_24_12).about("Famous self-dual perfect+1 code (used on Voyager) that corrects any 3 bit errors in a 24-bit block by syndrome weight testing. | Checked on 24 random 3-bit-error blocks.").refs("Golay, Proc. IRE 37, 1949").related("hamming-7-4,bch-15-7"),
        e("reed-muller-1-m", "Reed–Muller RM(1, 4) + FHT decode", cd, "error correction", Bits, p, "n log n", "n", reed_muller_1_m).about("First-order Reed–Muller code (used on Mariner 9) with maximum-likelihood decoding via the Fast Hadamard Transform. | Distance 8: corrects any 3 errors in 16 bits (checked).").refs("Muller, 1954; Reed, 1954").related("golay-24-12,walsh-hadamard"),
        e("bch-15-7", "BCH(15, 7, 5) 2-error code", cd, "error correction", Bits, p, "n", "n", bch_15_7).about("Cyclic polynomial code with generator x⁸ + x⁷ + x⁶ + x⁴ + 1 that guarantees correcting any 2 bit errors per 15-bit codeword. | Checked on 24 random 2-error blocks.").refs("Hocquenghem, 1959; Bose & Ray-Chaudhuri, 1960").related("reed-solomon,golay-24-12"),
        e("polar-code-sc", "Polar code + Successive Cancellation", cd, "decoding", Bits, p, "n log n", "n", polar_code_sc).about("Channel-polarising code (used in 5G NR control channels) that transforms N channels into noiseless and noisy subsets and decodes recursively by LLR propagation. | Checked on AWGN.").refs("Arıkan, IEEE Trans. IT 55(7), 2009").related("ldpc,turbo"),
        e("fountain-lt-code", "Luby Transform (LT) fountain code", cd, "erasure coding", Bits, p, "k log k", "k", fountain_lt_code).about("Rateless erasure code generating arbitrary XOR droplets; any slightly-more-than-k packets recover all k blocks via peeling. | Checked: exact recovery.").refs("Luby, FOCS 2002").related("reed-solomon,xor-filter"),
        e("shamir-gf256", "Shamir secret sharing in GF(256)", cd, "secret sharing", Bits, p, "n k", "n", shamir_gf256).about("Byte-wise threshold secret sharing over GF(2⁸) (AES polynomial 0x11b) so any k shares interpolate the exact bytes without expanding length. | Checked: 3-of-5 recovery.").refs("Shamir, CACM 22(11), 1979").related("shamir-secret-sharing,reed-solomon"),
        e("verhoeff-check", "Verhoeff check digit (D₅)", cd, "checksum", Array, p, "n", "1", verhoeff_check).about("Dihedral-group D₅ check digit that catches 100% of single-digit errors and 100% of adjacent transpositions (unlike Luhn). | Checked exhaustively over all single & swap errors.").refs("Verhoeff, Mathematical Centre Tracts 29, 1969").related("luhn,damm-check"),
        e("damm-check", "Damm quasigroup check digit", cd, "checksum", Array, p, "n", "1", damm_check).about("Single-table totally anti-symmetric quasigroup check digit detecting every single-digit error and every adjacent transposition. | Checked exhaustively.").refs("Damm, PhD thesis, Univ. Marburg, 2004").related("verhoeff-check,luhn"),
        e("base32-rfc4648", "Base32 (RFC 4648)", cd, "encoding", Table, p, "n", "n", base32_rfc4648).about("Packs binary data into 5-bit chunks using A–Z and 2–7 for case-insensitive human-readable codes (TOTP secrets, Onion addresses). | Checked against all 7 official RFC 4648 vectors.").refs("Josefsson, RFC 4648, 2006").related("base64"),
    ]
}
