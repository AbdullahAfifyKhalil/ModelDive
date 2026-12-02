//! Pure algebraic Hadamard matrix constructions for non-power-of-two base orders:
//! 12, 20, 28, 36, 52, 60, 108, 116, 124, 140, 156, and 172.
//!
//! Every matrix $H_K \in \{+1, -1\}^{K \times K}$ satisfies $H_K H_K^T = K I_K$ and is generated
//! directly in Rust from classical mathematical theorems with zero external lookup tables:
//!
//! - **Paley Type I (Paley, 1933)** over $\mathbb{F}_p$ ($p \equiv 3 \pmod 4$):
//!   orders 12 ($p = 11$), 20 ($p = 19$), 60 ($p = 59$), 108 ($p = 107$), 140 ($p = 139$).
//! - **Paley Type II (Paley, 1933)** over $\mathbb{F}_q$ ($q \equiv 1 \pmod 4$):
//!   orders 28 ($p = 13$), 36 ($p = 17$), 52 ($q = 5^2$, $\mathbb{F}_5[x]/(x^2 - 2)$),
//!   124 ($p = 61$).
//! - **Williamson (1944)** symmetric circulant quaternion array ($H_{4m}$):
//!   order 116 ($m = 29$) and order 172 ($m = 43$, constructed from the 7 cyclotomic orbits of
//!   the order-6 multiplicative subgroup $\langle 6, -1 \rangle \subset \mathbb{F}_{43}^\times$).
//! - **Cooper–Wallis (1972) / Baumert–Hall (1965)** order-12 Goethals–Seidel array composed with
//!   Williamson (1944) symmetric circulants of order 13: order 156 ($12 \times 13$).

/// Supported non-power-of-two base Hadamard orders, in descending order.
pub const ORDERS: &[usize] = &[172, 156, 140, 124, 116, 108, 60, 52, 36, 28, 20, 12];

/// Build the $K \times K$ row-major Hadamard matrix with entries $\pm 1.0$ for any supported order.
pub fn build(order: usize) -> Option<Vec<f32>> {
    let mat = match order {
        12 => paley_type1_prime(11),
        20 => paley_type1_prime(19),
        28 => paley_type2_prime(13),
        36 => paley_type2_prime(17),
        52 => paley_type2_gf25(),
        60 => paley_type1_prime(59),
        108 => paley_type1_prime(107),
        116 => williamson_116(),
        124 => paley_type2_prime(61),
        140 => paley_type1_prime(139),
        156 => cooper_wallis_156(),
        172 => williamson_172(),
        _ => return None,
    };
    Some(mat.into_iter().map(|v| v as f32).collect())
}

/// Modular exponentiation $a^e \bmod m$.
fn mod_pow(mut a: usize, mut e: usize, m: usize) -> usize {
    let mut r = 1usize;
    a %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = (r * a) % m;
        }
        a = (a * a) % m;
        e >>= 1;
    }
    r
}

/// Legendre symbol $\left(\frac{a}{p}\right) \in \{-1, 0, +1\}$ for odd prime $p$.
fn legendre(a: usize, p: usize) -> i8 {
    let r = a % p;
    if r == 0 {
        0
    } else if mod_pow(r, (p - 1) / 2, p) == 1 {
        1
    } else {
        -1
    }
}

/// Paley Type I construction (1933) for prime $p \equiv 3 \pmod 4$, yielding order $n = p + 1$.
///
/// $$H_{p+1} = \begin{pmatrix} 1 & \mathbf{1}^T \\ -\mathbf{1} & Q + I \end{pmatrix}, \quad Q_{i,j} = \left(\frac{j - i}{p}\right).$$
fn paley_type1_prime(p: usize) -> Vec<i8> {
    let n = p + 1;
    let mut h = vec![0i8; n * n];
    h[0] = 1;
    for j in 1..n {
        h[j] = 1;
        h[j * n] = -1;
    }
    for i in 0..p {
        for j in 0..p {
            let diff = (j + p - i) % p;
            h[(i + 1) * n + (j + 1)] = if i == j { 1 } else { legendre(diff, p) };
        }
    }
    h
}

/// Expand a symmetric $(q+1) \times (q+1)$ conference matrix $C$ ($C^2 = q I$) into $H_{2(q+1)}$.
fn paley_type2_from_conference(c: &[i8], m: usize) -> Vec<i8> {
    let n = 2 * m;
    let mut h = vec![0i8; n * n];
    for i in 0..m {
        for j in 0..m {
            let (a, b, d, e) = match c[i * m + j] {
                0 => (1, -1, -1, -1),
                1 => (1, 1, 1, -1),
                _ => (-1, -1, -1, 1),
            };
            h[(2 * i) * n + (2 * j)] = a;
            h[(2 * i) * n + (2 * j + 1)] = b;
            h[(2 * i + 1) * n + (2 * j)] = d;
            h[(2 * i + 1) * n + (2 * j + 1)] = e;
        }
    }
    h
}

/// Paley Type II construction (1933) for prime $p \equiv 1 \pmod 4$, yielding order $2(p + 1)$.
fn paley_type2_prime(p: usize) -> Vec<i8> {
    let m = p + 1;
    let mut c = vec![0i8; m * m];
    for j in 1..m {
        c[j] = 1;
        c[j * m] = 1;
    }
    for i in 0..p {
        for j in 0..p {
            c[(i + 1) * m + (j + 1)] = legendre((j + p - i) % p, p);
        }
    }
    paley_type2_from_conference(&c, m)
}

/// Paley Type II construction (1933) over $\mathbb{F}_{25} \cong \mathbb{F}_5[x]/(x^2 - 2)$,
/// yielding order $2(25 + 1) = 52$.
fn paley_type2_gf25() -> Vec<i8> {
    const Q: usize = 25;
    let mut is_square = [false; Q];
    for a in 0..5 {
        for b in 0..5 {
            if a == 0 && b == 0 {
                continue;
            }
            // (a + b*x)^2 = (a^2 + 2*b^2) + (2*a*b)*x in F_5[x]/(x^2 - 2).
            let r0 = (a * a + 2 * b * b) % 5;
            let r1 = (2 * a * b) % 5;
            is_square[r0 * 5 + r1] = true;
        }
    }
    let m = Q + 1;
    let mut c = vec![0i8; m * m];
    for j in 1..m {
        c[j] = 1;
        c[j * m] = 1;
    }
    for i in 0..Q {
        let (ia, ib) = (i / 5, i % 5);
        for j in 0..Q {
            let (ja, jb) = (j / 5, j % 5);
            let (da, db) = ((ja + 5 - ia) % 5, (jb + 5 - ib) % 5);
            c[(i + 1) * m + (j + 1)] = if da == 0 && db == 0 {
                0
            } else if is_square[da * 5 + db] {
                1
            } else {
                -1
            };
        }
    }
    paley_type2_from_conference(&c, m)
}

/// Expand a bitmask for indices $1 \dots (m-1)/2$ into a symmetric length-$m$ sequence with $s_0 = +1$.
fn symmetric_row(m: usize, half_mask: u32) -> Vec<i8> {
    let half = (m - 1) / 2;
    let mut row = vec![1i8; m];
    for k in 0..half {
        let sign = if (half_mask >> k) & 1 == 1 { 1 } else { -1 };
        row[1 + k] = sign;
        row[m - 1 - k] = sign;
    }
    row
}

/// Williamson (1944) quaternion array from four symmetric circulant first rows of length $m$.
fn williamson_array(rows: [&[i8]; 4]) -> Vec<i8> {
    let m = rows[0].len();
    let n = 4 * m;
    let mut h = vec![0i8; n * n];
    // Quaternion block layout: (block_index, sign).
    const LAYOUT: [[(usize, i8); 4]; 4] = [
        [(0, 1), (1, 1), (2, 1), (3, 1)],
        [(1, -1), (0, 1), (3, -1), (2, 1)],
        [(2, -1), (3, 1), (0, 1), (1, -1)],
        [(3, -1), (2, -1), (1, 1), (0, 1)],
    ];
    for br in 0..4 {
        for bc in 0..4 {
            let (idx, sgn) = LAYOUT[br][bc];
            let r = rows[idx];
            for i in 0..m {
                for j in 0..m {
                    h[(br * m + i) * n + (bc * m + j)] = sgn * r[(j + m - i) % m];
                }
            }
        }
    }
    h
}

/// Order 116 ($4 \times 29$): Williamson (1944) symmetric circulants with row sums $(9, 5, -3, 1)$
/// satisfying $9^2 + 5^2 + (-3)^2 + 1^2 = 116$.
fn williamson_116() -> Vec<i8> {
    // 14-bit half-row masks (bit k = sign of index k+1, mirrored to 28-k; index 0 is +1).
    let a = symmetric_row(29, 0b10_1110_0101_1011);
    let b = symmetric_row(29, 0b01_1001_1111_0100);
    let c = symmetric_row(29, 0b00_0010_1011_0011);
    let d = symmetric_row(29, 0b00_1010_1110_0011);
    williamson_array([&a, &b, &c, &d])
}

/// Order 156 ($12 \times 13$): Cooper–Wallis (1972) / Baumert–Hall (1965) order-12 Goethals–Seidel
/// array using length-3 Turyn T-sequences $T_1=(1,0,0), T_2=(0,1,0), T_3=(0,0,1), T_4=(0,0,0)$
/// composed with Williamson (1944) symmetric circulants of order 13 ($5^2 + 3^2 + 3^2 + 3^2 = 52$).
fn cooper_wallis_156() -> Vec<i8> {
    const M: usize = 13;
    const T: usize = 3;
    const B: usize = T * M; // 39
    const N: usize = 4 * B; // 156

    // Symmetric Williamson rows of length 13 (6-bit half-row masks, index 0 = +1).
    let w = [
        symmetric_row(M, 0b01_1010),
        symmetric_row(M, 0b10_1001),
        symmetric_row(M, 0b00_0001),
        symmetric_row(M, 0b00_1101),
    ];

    // Four 39×39 block-circulant matrices X, Y, Z, W:
    //   X =  T1⊗A + T2⊗B + T3⊗C,   Y = -T1⊗B + T2⊗A + T3⊗D,
    //   Z = -T1⊗C - T2⊗D + T3⊗A,   W = -T1⊗D + T2⊗C - T3⊗B.
    const COEFF: [[(usize, i8); 3]; 4] = [
        [(0, 1), (1, 1), (2, 1)],   // X
        [(1, -1), (0, 1), (3, 1)],  // Y
        [(2, -1), (3, -1), (0, 1)], // Z
        [(3, -1), (2, 1), (1, -1)], // W
    ];
    let mut blocks = vec![vec![0i8; B * B]; 4];
    for (bi, spec) in COEFF.iter().enumerate() {
        for tr in 0..T {
            for tc in 0..T {
                let shift = (tc + T - tr) % T;
                let (wi, sgn) = spec[shift];
                let row = &w[wi];
                for i in 0..M {
                    for j in 0..M {
                        blocks[bi][(tr * M + i) * B + (tc * M + j)] = sgn * row[(j + M - i) % M];
                    }
                }
            }
        }
    }

    // Back-diagonal reversal R = R_3 ⊗ I_13 on the 3 block-rows (column index tc → 2 - tc).
    let entry = |bi: usize, r: usize, c: usize, transpose: bool, apply_r: bool| -> i8 {
        let c_eff = if apply_r {
            let (tc, j) = (c / M, c % M);
            (T - 1 - tc) * M + j
        } else {
            c
        };
        if transpose { blocks[bi][c_eff * B + r] } else { blocks[bi][r * B + c_eff] }
    };

    // Goethals–Seidel (1967) array:
    //   [  X,    Y R,   Z R,   W R ]
    //   [ -Y R,  X,    -WᵀR,   ZᵀR ]
    //   [ -Z R,  WᵀR,   X,    -YᵀR ]
    //   [ -W R, -ZᵀR,   YᵀR,   X   ]
    const GS: [[(usize, i8, bool, bool); 4]; 4] = [
        [(0, 1, false, false), (1, 1, false, true), (2, 1, false, true), (3, 1, false, true)],
        [(1, -1, false, true), (0, 1, false, false), (3, -1, true, true), (2, 1, true, true)],
        [(2, -1, false, true), (3, 1, true, true), (0, 1, false, false), (1, -1, true, true)],
        [(3, -1, false, true), (2, -1, true, true), (1, 1, true, true), (0, 1, false, false)],
    ];
    let mut h = vec![0i8; N * N];
    for br in 0..4 {
        for bc in 0..4 {
            let (bi, sgn, tr, rev) = GS[br][bc];
            for r in 0..B {
                for c in 0..B {
                    h[(br * B + r) * N + (bc * B + c)] = sgn * entry(bi, r, c, tr, rev);
                }
            }
        }
    }
    h
}

/// Order 172 ($4 \times 43$): Williamson (1944) symmetric circulants constructed algebraically
/// over the 7 cyclotomic orbits of the order-6 subgroup $\langle 6, -1 \rangle \subset \mathbb{F}_{43}^\times$.
fn williamson_172() -> Vec<i8> {
    const M: usize = 43;
    // Order-6 subgroup of F_43*: {1, 6, 36, 42, 37, 7} (since 6^3 = 216 ≡ 1 mod 43).
    const SUB: [usize; 6] = [1, 6, 36, 42, 37, 7];
    let mut orbit_of = [usize::MAX; M];
    let mut orbit_count = 0usize;
    for x in 1..M {
        if orbit_of[x] != usize::MAX {
            continue;
        }
        for &g in &SUB {
            orbit_of[(x * g) % M] = orbit_count;
        }
        orbit_count += 1;
    }
    debug_assert_eq!(orbit_count, 7);

    // 7-bit orbit sign patterns for A, B, C, D (bit k = +1 if set, -1 if clear; index 0 = +1).
    const ORBIT_SIGNS: [[i8; 7]; 4] = [
        [1, -1, 1, -1, 1, -1, 1],
        [-1, 1, 1, -1, -1, 1, 1],
        [1, 1, 1, 1, -1, -1, -1],
        [1, 1, -1, -1, -1, -1, 1],
    ];
    let mut rows = [[1i8; M]; 4];
    for (r, signs) in rows.iter_mut().zip(&ORBIT_SIGNS) {
        for x in 1..M {
            r[x] = signs[orbit_of[x]];
        }
    }
    williamson_array([&rows[0], &rows[1], &rows[2], &rows[3]])
}
