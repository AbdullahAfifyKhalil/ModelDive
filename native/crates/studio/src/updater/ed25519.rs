//! Ed25519 signature checking (RFC 8032), for the release signature the updater relies on.
//!
//! Verification only, so nothing here is secret and nothing needs constant time. It is strict:
//! `S` must be below the group order, points must use their one canonical encoding, and points of
//! small order are refused, so a signature has exactly one valid form.

/// FIPS 180-4 round constants for SHA-512.
#[rustfmt::skip]
const K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

const H0: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];

fn sha512(parts: &[&[u8]]) -> [u8; 64] {
    let mut data = parts.concat();
    let bits = data.len() as u128 * 8;
    data.push(0x80);
    data.resize((data.len() + 16).next_multiple_of(128), 0);
    let end = data.len();
    data[end - 16..].copy_from_slice(&bits.to_be_bytes());
    let mut h = H0;
    for block in data.chunks_exact(128) {
        let mut w = [0u64; 80];
        for (i, c) in block.chunks_exact(8).enumerate() {
            w[i] = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let t1 = hh.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (s, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *s = s.wrapping_add(v);
        }
    }
    let mut out = [0u8; 64];
    for (o, v) in out.chunks_exact_mut(8).zip(h) {
        o.copy_from_slice(&v.to_be_bytes());
    }
    out
}

const MASK: u64 = (1 << 51) - 1;

/// An element of GF(2^255 - 19) as five 51-bit limbs, least significant first. Every operation
/// returns limbs below 2^52, which keeps the 128-bit products of `mul` far from overflowing.
#[derive(Clone, Copy)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Fe = Fe([0; 5]);
    const ONE: Fe = Fe([1, 0, 0, 0, 0]);

    fn small(v: u64) -> Fe {
        Fe([v, 0, 0, 0, 0])
    }

    fn carry(mut l: [u64; 5]) -> Fe {
        for _ in 0..2 {
            for i in 0..4 {
                l[i + 1] += l[i] >> 51;
                l[i] &= MASK;
            }
            l[0] += 19 * (l[4] >> 51);
            l[4] &= MASK;
        }
        Fe(l)
    }

    fn add(self, o: Fe) -> Fe {
        Fe::carry(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }

    fn sub(self, o: Fe) -> Fe {
        // 4p is added first so no limb goes below zero.
        const P4: [u64; 5] = [4 * (MASK - 18), 4 * MASK, 4 * MASK, 4 * MASK, 4 * MASK];
        Fe::carry(std::array::from_fn(|i| self.0[i] + P4[i] - o.0[i]))
    }

    fn mul(self, o: Fe) -> Fe {
        let mut t = [0u128; 5];
        for i in 0..5 {
            for j in 0..5 {
                // 2^255 = 19, so what lands past the top limb wraps round times 19.
                let wrap = if i + j >= 5 { 19 } else { 1 };
                t[(i + j) % 5] += self.0[i] as u128 * o.0[j] as u128 * wrap;
            }
        }
        for i in 0..4 {
            t[i + 1] += t[i] >> 51;
            t[i] &= MASK as u128;
        }
        t[0] += 19 * (t[4] >> 51);
        t[4] &= MASK as u128;
        t[1] += t[0] >> 51;
        t[0] &= MASK as u128;
        Fe::carry(t.map(|v| v as u64))
    }

    /// `self` to the power 2^top - `below` (`below` small and positive).
    fn pow(self, top: u32, below: u8) -> Fe {
        // 2^top - below written out in binary, little end first.
        let mut e = [0xffu8; 32];
        e[0] = (256 - below as u16) as u8;
        (0..top).rev().fold(Fe::ONE, |r, i| {
            let r = r.mul(r);
            if e[i as usize / 8] >> (i % 8) & 1 == 1 {
                r.mul(self)
            } else {
                r
            }
        })
    }

    /// The inverse, as the power p - 2 (zero stays zero).
    fn invert(self) -> Fe {
        self.pow(255, 21)
    }

    /// The canonical little-endian encoding.
    fn bytes(self) -> [u8; 32] {
        let mut l = Fe::carry(self.0).0;
        // Below 2^255 now; adding 19 overflows exactly when the value is p or more.
        let mut c = 19;
        for v in l {
            c = (v + c) >> 51;
        }
        l[0] += 19 * c;
        for i in 0..4 {
            l[i + 1] += l[i] >> 51;
            l[i] &= MASK;
        }
        l[4] &= MASK;
        let mut out = [0u8; 32];
        for bit in 0..255 {
            out[bit / 8] |= ((l[bit / 51] >> (bit % 51) & 1) as u8) << (bit % 8);
        }
        out
    }

    /// Reads the low 255 bits; `None` unless they are the canonical encoding (below p).
    fn from_bytes(b: &[u8; 32]) -> Option<Fe> {
        let mut l = [0u64; 5];
        for bit in 0..255 {
            l[bit / 51] |= ((b[bit / 8] >> (bit % 8) & 1) as u64) << (bit % 51);
        }
        let mut low = *b;
        low[31] &= 0x7f;
        (Fe(l).bytes() == low).then_some(Fe(l))
    }

    fn is(self, o: Fe) -> bool {
        self.bytes() == o.bytes()
    }

    fn odd(self) -> bool {
        self.bytes()[0] & 1 == 1
    }
}

/// The curve constant d = -121665 / 121666.
fn curve_d() -> Fe {
    Fe::ZERO.sub(Fe::small(121665)).mul(Fe::small(121666).invert())
}

/// A curve point in extended coordinates (x = X/Z, y = Y/Z, xy = T/Z).
#[derive(Clone, Copy)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl Point {
    const IDENTITY: Point = Point { x: Fe::ZERO, y: Fe::ONE, z: Fe::ONE, t: Fe::ZERO };

    /// RFC 8032 section 5.1.3: `None` for anything but the canonical encoding of a curve point.
    fn decode(b: &[u8; 32], d: Fe) -> Option<Point> {
        let y = Fe::from_bytes(b)?;
        let sign = b[31] >> 7 == 1;
        let yy = y.mul(y);
        let (u, v) = (yy.sub(Fe::ONE), yy.mul(d).add(Fe::ONE));
        // The square root of u/v is u v^3 (u v^7)^((p-5)/8), or that times the root of -1.
        let v3 = v.mul(v).mul(v);
        let mut x = u.mul(v3).mul(u.mul(v3).mul(v3).mul(v).pow(252, 3));
        let vxx = v.mul(x).mul(x);
        if !vxx.is(u) {
            if !vxx.is(Fe::ZERO.sub(u)) {
                return None;
            }
            // 2^((p-1)/4): p - 1 is 4 (2^253 - 5).
            x = x.mul(Fe::small(2).pow(253, 5));
        }
        if x.is(Fe::ZERO) && sign {
            return None;
        }
        if x.odd() != sign {
            x = Fe::ZERO.sub(x);
        }
        Some(Point { x, y, z: Fe::ONE, t: x.mul(y) })
    }

    fn encode(self) -> [u8; 32] {
        let zi = self.z.invert();
        let mut out = self.y.mul(zi).bytes();
        out[31] |= (self.x.mul(zi).odd() as u8) << 7;
        out
    }

    /// The complete addition law of RFC 8032 section 5.1.4, also right for doubling.
    fn add(self, o: Point, d: Fe) -> Point {
        let a = self.y.sub(self.x).mul(o.y.sub(o.x));
        let b = self.y.add(self.x).mul(o.y.add(o.x));
        let c = self.t.mul(o.t).mul(d.add(d));
        let zz = self.z.mul(o.z);
        let zz = zz.add(zz);
        let (e, f, g, h) = (b.sub(a), zz.sub(c), zz.add(c), b.add(a));
        Point { x: e.mul(f), y: g.mul(h), z: f.mul(g), t: e.mul(h) }
    }

    fn negate(self) -> Point {
        Point { x: Fe::ZERO.sub(self.x), t: Fe::ZERO.sub(self.t), ..self }
    }

    /// `self` times a little-endian scalar.
    fn times(self, k: &[u8; 32], d: Fe) -> Point {
        (0..256).rev().fold(Point::IDENTITY, |r, i| {
            let r = r.add(r, d);
            if k[i / 8] >> (i % 8) & 1 == 1 {
                r.add(self, d)
            } else {
                r
            }
        })
    }

    /// One of the eight points whose order divides the cofactor.
    fn small_order(self, d: Fe) -> bool {
        let eight = (0..3).fold(self, |p, _| p.add(p, d));
        eight.x.is(Fe::ZERO) && eight.y.is(eight.z)
    }
}

/// The group order L = 2^252 + 27742317777372353535851937790883648493, as little-endian words.
const ORDER: [u64; 4] = [0x5812631a5cf5d3ed, 0x14def9dea2f79cd6, 0, 1 << 60];

fn below_order(v: &[u64; 4]) -> bool {
    v.iter().rev().lt(ORDER.iter().rev())
}

fn words(b: &[u8; 32]) -> [u64; 4] {
    std::array::from_fn(|i| (0..8).fold(0, |w, j| w | (b[i * 8 + j] as u64) << (j * 8)))
}

/// A 512-bit little-endian number modulo L.
fn reduce(b: &[u8; 64]) -> [u8; 32] {
    let mut r = [0u64; 4];
    for bit in (0..512).rev() {
        // r stays below L < 2^253, so doubling it cannot overflow.
        for i in (1..4).rev() {
            r[i] = r[i] << 1 | r[i - 1] >> 63;
        }
        r[0] = r[0] << 1 | (b[bit / 8] >> (bit % 8) & 1) as u64;
        if !below_order(&r) {
            let mut borrow = false;
            for (v, o) in r.iter_mut().zip(ORDER) {
                let (a, b1) = v.overflowing_sub(o);
                let (a, b2) = a.overflowing_sub(borrow as u64);
                (*v, borrow) = (a, b1 || b2);
            }
        }
    }
    let mut out = [0u8; 32];
    for (o, v) in out.chunks_exact_mut(8).zip(r) {
        o.copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// True when `signature` (64 bytes: R then S) is the Ed25519 signature of `message` by `public`.
pub fn verify(public: &[u8; 32], message: &[u8], signature: &[u8]) -> bool {
    let Ok(sig) = <&[u8; 64]>::try_from(signature) else { return false };
    let (mut r, mut s) = ([0u8; 32], [0u8; 32]);
    r.copy_from_slice(&sig[..32]);
    s.copy_from_slice(&sig[32..]);
    if !below_order(&words(&s)) {
        return false;
    }
    let d = curve_d();
    let (Some(a), Some(r_point)) = (Point::decode(public, d), Point::decode(&r, d)) else { return false };
    if a.small_order(d) || r_point.small_order(d) {
        return false;
    }
    // The base point: y = 4/5 with x even.
    let Some(base) = Point::decode(&Fe::small(4).mul(Fe::small(5).invert()).bytes(), d) else { return false };
    let k = reduce(&sha512(&[&r, public, message]));
    base.times(&s, d).add(a.negate().times(&k, d), d).encode() == r
}

/// The raw key inside a PEM `PUBLIC KEY` block holding an Ed25519 key (RFC 8410).
pub fn public_key_from_pem(pem: &str) -> Option<[u8; 32]> {
    const PREFIX: [u8; 12] = [0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00];
    let body = pem.split_once("-----BEGIN PUBLIC KEY-----")?.1.split_once("-----END PUBLIC KEY-----")?.0;
    let (mut out, mut acc, mut bits) = (Vec::with_capacity(44), 0u32, 0);
    for c in body.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out.strip_prefix(&PREFIX)?.try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap()).collect()
    }

    fn key(s: &str) -> [u8; 32] {
        unhex(s).try_into().unwrap()
    }

    /// RFC 8032 section 7.1: TEST 1, 2, 3 and SHA(abc) as public key, message, signature.
    const RFC: [(&str, &str, &str); 4] = [
        ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "", "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
        ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72", "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
        ("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82", "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
        ("ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf", "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f", "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"),
    ];

    #[test]
    fn sha512_matches_fips_vectors_at_every_padding_edge() {
        let hex = |b: &[u8]| b.iter().map(|v| format!("{v:02x}")).collect::<String>();
        assert_eq!(hex(&sha512(&[b""])), "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
        assert_eq!(hex(&sha512(&[b"a", b"bc"])), "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
        // Digest of the digests of 0..=260 zero bytes: covers each block-boundary case.
        let all: Vec<u8> = (0..=260).flat_map(|n| sha512(&[&vec![0u8; n]])).collect();
        assert_eq!(hex(&sha512(&[&all])), "405ea1cac553a53e8eaf1611ad83466300ceda556606d9bf35c706888ca415e3750adfcdb9deca5e49be52216bde989693f57df0387e63b5776101ebd0c147e8");
    }

    #[test]
    fn accepts_the_rfc_8032_vectors_and_nothing_changed() {
        for (public, msg, sig) in RFC {
            let (public, msg, sig) = (key(public), unhex(msg), unhex(sig));
            assert!(verify(&public, &msg, &sig));
            let mut longer = msg.clone();
            longer.push(0);
            assert!(!verify(&public, &longer, &sig));
            assert!(!verify(&public, &msg, &sig[..63]));
            assert!(!verify(&public, &msg, &[&sig[..], &[0]].concat()));
            assert!(!verify(&public, &msg, &[]));
            for i in [0, 31, 32, 63] {
                let mut bad = sig.clone();
                bad[i] ^= 1;
                assert!(!verify(&public, &msg, &bad), "flipped byte {i}");
            }
            let mut other = public;
            other[0] ^= 1;
            assert!(!verify(&other, &msg, &sig));
        }
        assert!(!verify(&key(RFC[0].0), b"", &unhex(RFC[1].2)));
    }

    #[test]
    fn refuses_a_second_encoding_of_the_same_signature() {
        // S + L passes the curve equation, so only the range check refuses it.
        let (public, msg, mut sig) = (key(RFC[1].0), unhex(RFC[1].1), unhex(RFC[1].2));
        let order: Vec<u8> = ORDER.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut carry = 0u16;
        for (b, o) in sig[32..].iter_mut().zip(order) {
            let v = *b as u16 + o as u16 + carry;
            (*b, carry) = (v as u8, v >> 8);
        }
        assert_eq!(carry, 0);
        assert!(!verify(&public, &msg, &sig));
        assert!(!below_order(&ORDER));
    }

    #[test]
    fn refuses_small_order_and_non_canonical_points() {
        let d = curve_d();
        let mut one = [0u8; 32];
        one[0] = 1;
        // With the identity as the key, R = identity and S = 0 "sign" every message.
        let mut forged = [0u8; 64];
        forged[0] = 1;
        assert!(Point::decode(&one, d).unwrap().small_order(d));
        assert!(!verify(&one, b"anything", &forged));
        // y = 0 (order 4), y = -1 (order 2) and a point of order 8.
        let minus_one = Fe::ZERO.sub(Fe::ONE).bytes();
        for p in [[0u8; 32], minus_one, key("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a")] {
            assert!(Point::decode(&p, d).unwrap().small_order(d));
            assert!(!verify(&p, b"anything", &forged));
        }
        // y = p + 1 is the identity again, and x = 0 with the sign bit set is no encoding at all.
        let mut p_plus_1 = [0xffu8; 32];
        (p_plus_1[0], p_plus_1[31]) = (0xee, 0x7f);
        assert!(Point::decode(&p_plus_1, d).is_none());
        one[31] = 0x80;
        assert!(Point::decode(&one, d).is_none());
        // y = 2 is not on the curve.
        let mut two = [0u8; 32];
        two[0] = 2;
        assert!(Point::decode(&two, d).is_none());
        let base = Point::decode(&key("5866666666666666666666666666666666666666666666666666666666666666"), d).unwrap();
        assert!(!base.small_order(d));
    }

    #[test]
    fn reads_only_ed25519_public_keys_from_pem() {
        let pem = "-----BEGIN PUBLIC KEY-----\r\nMCowBQYDK2VwAyEAiswLiu1YL4dfTcWAtF1iPyxdnvxV+4uV8C4ugfZm9eY=\r\n-----END PUBLIC KEY-----\r\n";
        assert_eq!(public_key_from_pem(pem), Some(key("8acc0b8aed582f875f4dc580b45d623f2c5d9efc55fb8b95f02e2e81f666f5e6")));
        assert!(public_key_from_pem(&pem.replace("MCow", "MCox")).is_none());
        assert!(public_key_from_pem(&pem.replace("Zm9eY=", "")).is_none());
        assert!(public_key_from_pem("").is_none());
    }
}
