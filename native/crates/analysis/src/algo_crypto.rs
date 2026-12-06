//! Cryptography primitives (educational: hashes, ciphers, toy public-key schemes), compression
//! and coding theory. None of this is meant to protect real data.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn bits(t: &mut Tracer, note: impl FnOnce() -> String, b: &[u8], hi: &[usize]) {
    t.lazy(note, || Frame::Bits { bytes: b.to_vec(), hi: hi.to_vec() });
}

fn msg(i: &Input) -> Vec<u8> {
    i.text.as_bytes().to_vec()
}

// ---------- hashes ----------

pub fn sha256(m: &[u8], t: &mut Tracer) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut p = m.to_vec();
    let bl = (m.len() as u64).wrapping_mul(8);
    p.push(0x80);
    while p.len() % 64 != 56 {
        p.push(0);
    }
    p.extend_from_slice(&bl.to_be_bytes());
    for (bi, ch) in p.chunks(64).enumerate() {
        let mut w = [0u32; 64];
        for k in 0..16 {
            w[k] = u32::from_be_bytes([ch[4 * k], ch[4 * k + 1], ch[4 * k + 2], ch[4 * k + 3]]);
        }
        for k in 16..64 {
            let s0 = w[k - 15].rotate_right(7) ^ w[k - 15].rotate_right(18) ^ (w[k - 15] >> 3);
            let s1 = w[k - 2].rotate_right(17) ^ w[k - 2].rotate_right(19) ^ (w[k - 2] >> 10);
            w[k] = w[k - 16].wrapping_add(s0).wrapping_add(w[k - 7]).wrapping_add(s1);
        }
        let mut s = h;
        for k in 0..64 {
            let s1 = s[4].rotate_right(6) ^ s[4].rotate_right(11) ^ s[4].rotate_right(25);
            let ch = (s[4] & s[5]) ^ (!s[4] & s[6]);
            let t1 = s[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[k]).wrapping_add(w[k]);
            let s0 = s[0].rotate_right(2) ^ s[0].rotate_right(13) ^ s[0].rotate_right(22);
            let maj = (s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]);
            let t2 = s0.wrapping_add(maj);
            s = [t1.wrapping_add(t2), s[0], s[1], s[2], s[3].wrapping_add(t1), s[4], s[5], s[6]];
            t.op(1);
            if k % 8 == 7 {
                let b: Vec<u8> = s.iter().flat_map(|x| x.to_be_bytes()).collect();
                bits(t, || format!("block {bi}, round {}", k + 1), &b, &[]);
            }
        }
        for k in 0..8 {
            h[k] = h[k].wrapping_add(s[k]);
        }
    }
    let mut out = [0u8; 32];
    for k in 0..8 {
        out[4 * k..4 * k + 4].copy_from_slice(&h[k].to_be_bytes());
    }
    out
}

fn sha256_e(i: &Input, t: &mut Tracer) -> Res {
    let d = sha256(&msg(i), t);
    bits(t, || "digest".into(), &d, &[]);
    Ok(obj! { "hex" => hex(&d) })
}

fn sha1(i: &Input, t: &mut Tracer) -> Res {
    let m = msg(i);
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut p = m.clone();
    let bl = (m.len() as u64).wrapping_mul(8);
    p.push(0x80);
    while p.len() % 64 != 56 {
        p.push(0);
    }
    p.extend_from_slice(&bl.to_be_bytes());
    for ch in p.chunks(64) {
        let mut w = [0u32; 80];
        for k in 0..16 {
            w[k] = u32::from_be_bytes([ch[4 * k], ch[4 * k + 1], ch[4 * k + 2], ch[4 * k + 3]]);
        }
        for k in 16..80 {
            w[k] = (w[k - 3] ^ w[k - 8] ^ w[k - 14] ^ w[k - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut ee) = (h[0], h[1], h[2], h[3], h[4]);
        for k in 0..80 {
            let (f, kk) = match k {
                0..=19 => ((b & c) | (!b & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let tmp = a.rotate_left(5).wrapping_add(f).wrapping_add(ee).wrapping_add(kk).wrapping_add(w[k]);
            ee = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = tmp;
            t.op(1);
            if k % 10 == 9 {
                let st: Vec<u8> = [a, b, c, d, ee].iter().flat_map(|x| x.to_be_bytes()).collect();
                bits(t, || format!("round {}", k + 1), &st, &[]);
            }
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, ee]) {
            *x = x.wrapping_add(y);
        }
    }
    let d: Vec<u8> = h.iter().flat_map(|x| x.to_be_bytes()).collect();
    Ok(obj! { "hex" => hex(&d) })
}

fn md5(i: &Input, t: &mut Tracer) -> Res {
    let m = msg(i);
    let s: [u32; 64] = [7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21];
    let k: Vec<u32> = (0..64).map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32).collect();
    let mut h: [u32; 4] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut p = m.clone();
    let bl = (m.len() as u64).wrapping_mul(8);
    p.push(0x80);
    while p.len() % 64 != 56 {
        p.push(0);
    }
    p.extend_from_slice(&bl.to_le_bytes());
    for ch in p.chunks(64) {
        let w: Vec<u32> = (0..16).map(|j| u32::from_le_bytes([ch[4 * j], ch[4 * j + 1], ch[4 * j + 2], ch[4 * j + 3]])).collect();
        let (mut a, mut b, mut c, mut d) = (h[0], h[1], h[2], h[3]);
        for j in 0..64 {
            let (f, g) = match j {
                0..=15 => ((b & c) | (!b & d), j),
                16..=31 => ((d & b) | (!d & c), (5 * j + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * j + 5) % 16),
                _ => (c ^ (b | !d), (7 * j) % 16),
            };
            let f2 = f.wrapping_add(a).wrapping_add(k[j]).wrapping_add(w[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f2.rotate_left(s[j]));
            t.op(1);
            if j % 16 == 15 {
                let st: Vec<u8> = [a, b, c, d].iter().flat_map(|x| x.to_le_bytes()).collect();
                bits(t, || format!("round {}", j / 16 + 1), &st, &[]);
            }
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d]) {
            *x = x.wrapping_add(y);
        }
    }
    let d: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(obj! { "hex" => hex(&d) })
}

fn hmac_sha256(i: &Input, t: &mut Tracer) -> Res {
    let key = if i.pat.is_empty() { b"key".to_vec() } else { i.pat.as_bytes().to_vec() };
    let mut k = if key.len() > 64 { sha256(&key, t).to_vec() } else { key };
    k.resize(64, 0);
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    let mut inner = ipad;
    inner.extend_from_slice(&msg(i));
    let ih = sha256(&inner, t);
    let mut outer = opad;
    outer.extend_from_slice(&ih);
    let d = sha256(&outer, t);
    bits(t, || "tag".into(), &d, &[]);
    Ok(obj! { "hex" => hex(&d) })
}

fn fnv1a(i: &Input, t: &mut Tracer) -> Res {
    let mut h: u32 = 0x811c9dc5;
    for (k, &b) in msg(i).iter().enumerate() {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
        t.op(1);
        bits(t, || format!("byte {k}"), &h.to_be_bytes(), &[]);
    }
    Ok(obj! { "hex" => format!("{h:08x}") })
}

fn djb2(i: &Input, t: &mut Tracer) -> Res {
    let mut h: u32 = 5381;
    for &b in &msg(i) {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
        t.op(1);
        bits(t, || "h = 33h + c".into(), &h.to_be_bytes(), &[]);
    }
    Ok(obj! { "hash" => h })
}

fn murmur3(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let seed = i.p("seed", 0.0) as u32;
    let (c1, c2) = (0xcc9e2d51u32, 0x1b873593u32);
    let mut h = seed;
    let nb = d.len() / 4;
    for k in 0..nb {
        let mut x = u32::from_le_bytes([d[4 * k], d[4 * k + 1], d[4 * k + 2], d[4 * k + 3]]);
        x = x.wrapping_mul(c1).rotate_left(15).wrapping_mul(c2);
        h ^= x;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);
        t.op(1);
        bits(t, || format!("block {k}"), &h.to_be_bytes(), &[]);
    }
    let tail = &d[nb * 4..];
    let mut x = 0u32;
    for (k, &b) in tail.iter().enumerate() {
        x ^= (b as u32) << (8 * k);
    }
    if !tail.is_empty() {
        x = x.wrapping_mul(c1).rotate_left(15).wrapping_mul(c2);
        h ^= x;
    }
    h ^= d.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    Ok(obj! { "hex" => format!("{h:08x}") })
}

pub fn crc32(d: &[u8], t: &mut Tracer) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in d {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            t.op(1);
        }
        bits(t, || "after a byte".into(), &(!c).to_be_bytes(), &[]);
    }
    !c
}

fn crc32_e(i: &Input, t: &mut Tracer) -> Res {
    Ok(obj! { "hex" => format!("{:08x}", crc32(&msg(i), t)) })
}

fn crc16(i: &Input, t: &mut Tracer) -> Res {
    // CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF.
    let mut c = 0xFFFFu16;
    for &b in &msg(i) {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
            t.op(1);
        }
        bits(t, || "after a byte".into(), &c.to_be_bytes(), &[]);
    }
    Ok(obj! { "hex" => format!("{c:04x}") })
}

fn crc8(i: &Input, t: &mut Tracer) -> Res {
    // CRC-8 (poly 0x07, init 0).
    let mut c = 0u8;
    for &b in &msg(i) {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
            t.op(1);
        }
        bits(t, || "after a byte".into(), &[c], &[]);
    }
    Ok(obj! { "hex" => format!("{c:02x}") })
}

fn adler32(i: &Input, t: &mut Tracer) -> Res {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &msg(i) {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
        t.op(2);
        bits(t, || format!("a = {a}, b = {b}"), &((b << 16) | a).to_be_bytes(), &[]);
    }
    Ok(obj! { "hex" => format!("{:08x}", (b << 16) | a) })
}

fn fletcher16(i: &Input, t: &mut Tracer) -> Res {
    let (mut a, mut b) = (0u16, 0u16);
    for &x in &msg(i) {
        a = (a + x as u16) % 255;
        b = (b + a) % 255;
        t.op(2);
        bits(t, || "sums".into(), &[b as u8, a as u8], &[]);
    }
    Ok(obj! { "hex" => format!("{:04x}", (b << 8) | a) })
}

const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let mut out = String::new();
    for ch in d.chunks(3) {
        let n = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            out.push(if k <= ch.len() { B64[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
        }
        t.op(4);
        bits(t, || out.clone(), ch, &[]);
    }
    // Decode back.
    let mut back = Vec::new();
    let vals: Vec<u32> = out.bytes().filter(|&c| c != b'=').map(|c| B64.iter().position(|&x| x == c).unwrap() as u32).collect();
    for ch in vals.chunks(4) {
        let mut n = 0u32;
        for (k, &v) in ch.iter().enumerate() {
            n |= v << (18 - 6 * k);
        }
        for k in 0..ch.len().saturating_sub(1) {
            back.push((n >> (16 - 8 * k)) as u8);
        }
    }
    Ok(obj! { "encoded" => out.as_str(), "round_trip" => back == d })
}

// ---------- ciphers ----------

fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

/// The AES S-box from its definition (inverse in GF(2⁸), then the affine map).
pub fn aes_sbox() -> [u8; 256] {
    let mut s = [0u8; 256];
    for x in 0..256usize {
        let inv = if x == 0 { 0 } else { (1..=255u8).find(|&y| gmul(x as u8, y) == 1).unwrap() };
        let mut v = inv;
        let mut r = inv;
        for _ in 0..4 {
            v = v.rotate_left(1);
            r ^= v;
        }
        s[x] = r ^ 0x63;
    }
    s
}

pub fn aes128_encrypt(key: &[u8; 16], block: &[u8; 16], t: &mut Tracer) -> [u8; 16] {
    let sb = aes_sbox();
    let mut w = [[0u8; 4]; 44];
    for k in 0..4 {
        w[k] = [key[4 * k], key[4 * k + 1], key[4 * k + 2], key[4 * k + 3]];
    }
    let mut rcon = 1u8;
    for k in 4..44 {
        let mut tmp = w[k - 1];
        if k % 4 == 0 {
            tmp = [sb[tmp[1] as usize] ^ rcon, sb[tmp[2] as usize], sb[tmp[3] as usize], sb[tmp[0] as usize]];
            rcon = gmul(rcon, 2);
        }
        for j in 0..4 {
            w[k][j] = w[k - 4][j] ^ tmp[j];
        }
    }
    let mut s = *block;
    let add = |s: &mut [u8; 16], r: usize| {
        for c in 0..4 {
            for j in 0..4 {
                s[4 * c + j] ^= w[4 * r + c][j];
            }
        }
    };
    add(&mut s, 0);
    for round in 1..=10 {
        for b in s.iter_mut() {
            *b = sb[*b as usize];
        }
        // ShiftRows (state is column-major: s[4c + r]).
        let old = s;
        for c in 0..4 {
            for r in 0..4 {
                s[4 * c + r] = old[4 * ((c + r) % 4) + r];
            }
        }
        if round != 10 {
            for c in 0..4 {
                let a = [s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]];
                s[4 * c] = gmul(a[0], 2) ^ gmul(a[1], 3) ^ a[2] ^ a[3];
                s[4 * c + 1] = a[0] ^ gmul(a[1], 2) ^ gmul(a[2], 3) ^ a[3];
                s[4 * c + 2] = a[0] ^ a[1] ^ gmul(a[2], 2) ^ gmul(a[3], 3);
                s[4 * c + 3] = gmul(a[0], 3) ^ a[1] ^ a[2] ^ gmul(a[3], 2);
            }
        }
        add(&mut s, round);
        t.op(16);
        bits(t, || format!("after round {round}"), &s, &[]);
    }
    s
}

fn aes(i: &Input, t: &mut Tracer) -> Res {
    let mut key = [0u8; 16];
    let mut blk = [0u8; 16];
    for k in 0..16 {
        key[k] = k as u8;
        blk[k] = (k as u8) * 0x11;
    }
    if !i.text.is_empty() {
        blk = [0u8; 16];
        for (k, b) in i.text.bytes().take(16).enumerate() {
            blk[k] = b;
        }
    }
    bits(t, || "plaintext block".into(), &blk, &[]);
    let c = aes128_encrypt(&key, &blk, t);
    Ok(obj! { "hex" => hex(&c), "key" => hex(&key) })
}

pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12], t: &mut Tracer) -> [u8; 64] {
    let mut s = [0u32; 16];
    s[0..4].copy_from_slice(&[0x61707865, 0x3320646e, 0x79622d32, 0x6b206574]);
    for k in 0..8 {
        s[4 + k] = u32::from_le_bytes([key[4 * k], key[4 * k + 1], key[4 * k + 2], key[4 * k + 3]]);
    }
    s[12] = counter;
    for k in 0..3 {
        s[13 + k] = u32::from_le_bytes([nonce[4 * k], nonce[4 * k + 1], nonce[4 * k + 2], nonce[4 * k + 3]]);
    }
    let init = s;
    let qr = |s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize| {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(7);
    };
    for r in 0..10 {
        qr(&mut s, 0, 4, 8, 12);
        qr(&mut s, 1, 5, 9, 13);
        qr(&mut s, 2, 6, 10, 14);
        qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15);
        qr(&mut s, 1, 6, 11, 12);
        qr(&mut s, 2, 7, 8, 13);
        qr(&mut s, 3, 4, 9, 14);
        t.op(8);
        let b: Vec<u8> = s.iter().flat_map(|x| x.to_le_bytes()).collect();
        bits(t, || format!("double round {}", r + 1), &b, &[]);
    }
    let mut out = [0u8; 64];
    for k in 0..16 {
        out[4 * k..4 * k + 4].copy_from_slice(&s[k].wrapping_add(init[k]).to_le_bytes());
    }
    out
}

fn chacha(i: &Input, t: &mut Tracer) -> Res {
    let mut key = [0u8; 32];
    for k in 0..32 {
        key[k] = k as u8;
    }
    let nonce = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
    let ks = chacha20_block(&key, i.p("counter", 1.0) as u32, &nonce, t);
    let m = msg(i);
    let c: Vec<u8> = m.iter().zip(ks.iter().cycle()).map(|(a, b)| a ^ b).collect();
    Ok(obj! { "keystream" => hex(&ks), "ciphertext" => hex(&c) })
}

fn rc4(i: &Input, t: &mut Tracer) -> Res {
    let key = if i.pat.is_empty() { b"Key".to_vec() } else { i.pat.as_bytes().to_vec() };
    let mut s: Vec<u8> = (0..=255).collect();
    let mut j = 0usize;
    for k in 0..256 {
        j = (j + s[k] as usize + key[k % key.len()] as usize) % 256;
        s.swap(k, j);
        t.swap();
    }
    bits(t, || "key schedule done".into(), &s, &[]);
    let (mut a, mut b) = (0usize, 0usize);
    let mut out = Vec::new();
    for &x in &msg(i) {
        a = (a + 1) % 256;
        b = (b + s[a] as usize) % 256;
        s.swap(a, b);
        out.push(x ^ s[(s[a] as usize + s[b] as usize) % 256]);
        t.op(1);
        bits(t, || "output byte".into(), &s, &[a, b]);
    }
    Ok(obj! { "hex" => hex(&out), "note" => "RC4 is broken; shown for study only" })
}

fn tea(i: &Input, t: &mut Tracer) -> Res {
    let k = [0x0123_4567u32, 0x89ab_cdef, 0xfedc_ba98, 0x7654_3210];
    let m = msg(i);
    let mut v = [0u32; 2];
    for (n, b) in m.iter().take(8).enumerate() {
        v[n / 4] |= (*b as u32) << (8 * (3 - n % 4));
    }
    let orig = v;
    let delta = 0x9E37_79B9u32;
    let mut sum = 0u32;
    for r in 0..32 {
        sum = sum.wrapping_add(delta);
        v[0] = v[0].wrapping_add(((v[1] << 4).wrapping_add(k[0])) ^ (v[1].wrapping_add(sum)) ^ ((v[1] >> 5).wrapping_add(k[1])));
        v[1] = v[1].wrapping_add(((v[0] << 4).wrapping_add(k[2])) ^ (v[0].wrapping_add(sum)) ^ ((v[0] >> 5).wrapping_add(k[3])));
        t.op(1);
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_be_bytes()).collect();
        bits(t, || format!("cycle {}", r + 1), &b, &[]);
    }
    let c = v;
    // Decrypt.
    let mut sum = delta.wrapping_mul(32);
    for _ in 0..32 {
        v[1] = v[1].wrapping_sub(((v[0] << 4).wrapping_add(k[2])) ^ (v[0].wrapping_add(sum)) ^ ((v[0] >> 5).wrapping_add(k[3])));
        v[0] = v[0].wrapping_sub(((v[1] << 4).wrapping_add(k[0])) ^ (v[1].wrapping_add(sum)) ^ ((v[1] >> 5).wrapping_add(k[1])));
        sum = sum.wrapping_sub(delta);
    }
    Ok(obj! { "hex" => format!("{:08x}{:08x}", c[0], c[1]), "round_trip" => v == orig })
}

fn caesar(i: &Input, t: &mut Tracer) -> Res {
    let k = i.p("shift", 3.0) as i64;
    let f = |c: char, k: i64| match c {
        'a'..='z' => (((c as i64 - 97 + k).rem_euclid(26)) as u8 + 97) as char,
        'A'..='Z' => (((c as i64 - 65 + k).rem_euclid(26)) as u8 + 65) as char,
        _ => c,
    };
    let out: String = i.text.chars().map(|c| f(c, k)).collect();
    t.op(i.text.len() as u64);
    bits(t, || out.clone(), out.as_bytes(), &[]);
    let back: String = out.chars().map(|c| f(c, -k)).collect();
    Ok(obj! { "ciphertext" => out.as_str(), "round_trip" => back == i.text })
}

fn vigenere(i: &Input, t: &mut Tracer) -> Res {
    let key: Vec<i64> = if i.pat.is_empty() { "LEMON".bytes().map(|b| (b.to_ascii_uppercase() - b'A') as i64).collect() } else { i.pat.bytes().filter(|b| b.is_ascii_alphabetic()).map(|b| (b.to_ascii_uppercase() - b'A') as i64).collect() };
    if key.is_empty() {
        return Err("the key needs letters".into());
    }
    let mut j = 0;
    let enc = |c: char, sign: i64, j: &mut usize| -> char {
        if c.is_ascii_alphabetic() {
            let base = if c.is_ascii_uppercase() { 65 } else { 97 };
            let r = (((c as i64 - base + sign * key[*j % key.len()]).rem_euclid(26)) as u8 + base as u8) as char;
            *j += 1;
            r
        } else {
            c
        }
    };
    let out: String = i.text.chars().map(|c| enc(c, 1, &mut j)).collect();
    t.op(i.text.len() as u64);
    bits(t, || out.clone(), out.as_bytes(), &[]);
    let mut j2 = 0;
    let back: String = out.chars().map(|c| enc(c, -1, &mut j2)).collect();
    Ok(obj! { "ciphertext" => out.as_str(), "round_trip" => back == i.text })
}

fn rsa(i: &Input, t: &mut Tracer) -> Res {
    use super::num::{ext_gcd, gcd, powmod};
    let (p, q, ee) = (i.p("p", 61.0) as u64, i.p("q", 53.0) as u64, i.p("e", 17.0) as u64);
    let n = p * q;
    let phi = (p - 1) * (q - 1);
    if gcd(ee, phi) != 1 {
        return Err("e must be coprime to (p−1)(q−1)".into());
    }
    let d = ((ext_gcd(ee as i128, phi as i128).1 % phi as i128 + phi as i128) % phi as i128) as u64;
    let m = i.p("m", 65.0) as u64 % n;
    let c = powmod(m, ee, n);
    let back = powmod(c, d, n);
    t.op(64);
    t.lazy(|| "keys".into(), || Frame::Table { rows: vec![("n".into(), n.to_string()), ("φ(n)".into(), phi.to_string()), ("e".into(), ee.to_string()), ("d".into(), d.to_string()), ("m".into(), m.to_string()), ("c = mᵉ mod n".into(), c.to_string()), ("cᵈ mod n".into(), back.to_string())], hi: vec![5] });
    Ok(obj! { "n" => n, "d" => d, "ciphertext" => c, "decrypted" => back })
}

fn dh(i: &Input, t: &mut Tracer) -> Res {
    use super::num::powmod;
    let (p, g, a, b) = (i.p("p", 23.0) as u64, i.p("g", 5.0) as u64, i.p("a", 6.0) as u64, i.p("b", 15.0) as u64);
    let (pa, pb) = (powmod(g, a, p), powmod(g, b, p));
    let (sa, sb) = (powmod(pb, a, p), powmod(pa, b, p));
    t.op(4);
    t.lazy(|| "exchange".into(), || Frame::Table { rows: vec![("A = gᵃ".into(), pa.to_string()), ("B = gᵇ".into(), pb.to_string()), ("Bᵃ".into(), sa.to_string()), ("Aᵇ".into(), sb.to_string())], hi: vec![2, 3] });
    Ok(obj! { "shared_a" => sa, "shared_b" => sb })
}

fn elgamal(i: &Input, t: &mut Tracer) -> Res {
    use super::num::{ext_gcd, powmod};
    let (p, g, x) = (i.p("p", 467.0) as u64, i.p("g", 2.0) as u64, i.p("x", 127.0) as u64);
    let y = powmod(g, x, p);
    let (m, k) = (i.p("m", 100.0) as u64 % p, i.p("k", 213.0) as u64);
    let (c1, c2) = (powmod(g, k, p), super::num::mulmod(m, powmod(y, k, p), p));
    let s = powmod(c1, x, p);
    let inv = ((ext_gcd(s as i128, p as i128).1 % p as i128 + p as i128) % p as i128) as u64;
    let back = super::num::mulmod(c2, inv, p);
    t.op(5);
    t.lazy(|| "ciphertext".into(), || Frame::Table { rows: vec![("y = gˣ".into(), y.to_string()), ("c1".into(), c1.to_string()), ("c2".into(), c2.to_string()), ("decrypted".into(), back.to_string())], hi: vec![3] });
    Ok(obj! { "c1" => c1, "c2" => c2, "decrypted" => back })
}

fn shamir(i: &Input, t: &mut Tracer) -> Res {
    use super::num::{ext_gcd, mulmod, powmod};
    let p = 2_147_483_647u64;
    let secret = i.p("secret", 1234.0) as u64 % p;
    let (k, n) = (i.p("k", 3.0) as usize, i.p("n", 5.0) as usize);
    if k == 0 || k > n {
        return Err("needs 1 ≤ k ≤ n".into());
    }
    let mut r = super::Rng(i.seed ^ 0x5ec);
    let coef: Vec<u64> = std::iter::once(secret).chain((1..k).map(|_| r.next() % p)).collect();
    let shares: Vec<(u64, u64)> = (1..=n as u64).map(|x| (x, coef.iter().rev().fold(0, |acc, &c| (mulmod(acc, x, p) + c) % p))).collect();
    t.op((n * k) as u64);
    t.lazy(|| "shares".into(), || Frame::Table { rows: shares.iter().map(|(x, y)| (format!("share {x}"), y.to_string())).collect(), hi: vec![] });
    // Recover from the last k shares by Lagrange at 0.
    let use_: Vec<(u64, u64)> = shares[n - k..].to_vec();
    let mut s = 0u64;
    for (j, &(xj, yj)) in use_.iter().enumerate() {
        let (mut num, mut den) = (1u64, 1u64);
        for (m, &(xm, _)) in use_.iter().enumerate() {
            if m != j {
                num = mulmod(num, p - xm, p);
                den = mulmod(den, (xj + p - xm) % p, p);
            }
        }
        let inv = ((ext_gcd(den as i128, p as i128).1 % p as i128 + p as i128) % p as i128) as u64;
        s = (s + mulmod(yj, mulmod(num, inv, p), p)) % p;
    }
    let _ = powmod;
    Ok(obj! { "recovered" => s, "shares" => Json::Array(shares.iter().map(|(x, y)| Json::Array(vec![(*x).into(), (*y).into()])).collect()) })
}

// ---------- compression ----------

/// Huffman code lengths and the tree (for the frame).
pub fn huffman_codes(freq: &[(u8, usize)], t: &mut Tracer) -> (Vec<(u8, String)>, Vec<(String, Option<usize>)>) {
    if freq.len() == 1 {
        return (vec![(freq[0].0, "0".into())], vec![(format!("{}:{}", freq[0].0 as char, freq[0].1), None)]);
    }
    // nodes: (weight, symbol or none, left, right)
    let mut nodes: Vec<(usize, Option<u8>, usize, usize)> = freq.iter().map(|&(s, f)| (f, Some(s), usize::MAX, usize::MAX)).collect();
    let mut live: Vec<usize> = (0..nodes.len()).collect();
    while live.len() > 1 {
        live.sort_by_key(|&k| (std::cmp::Reverse(nodes[k].0), std::cmp::Reverse(k)));
        let a = live.pop().unwrap();
        let b = live.pop().unwrap();
        t.cmp();
        nodes.push((nodes[a].0 + nodes[b].0, None, a, b));
        live.push(nodes.len() - 1);
        let mut parent = vec![None; nodes.len()];
        for (k, n) in nodes.iter().enumerate() {
            if n.2 != usize::MAX {
                parent[n.2] = Some(k);
                parent[n.3] = Some(k);
            }
        }
        let tree: Vec<(String, Option<usize>)> = nodes.iter().enumerate().map(|(k, n)| (match n.1 { Some(s) => format!("'{}' {}", s as char, n.0), None => n.0.to_string() }, parent[k])).collect();
        t.lazy(|| format!("merge {} and {}", nodes[a].0, nodes[b].0), || Frame::Tree { nodes: tree, hi: vec![nodes.len() - 1] });
    }
    let mut codes = Vec::new();
    let mut st = vec![(live[0], String::new())];
    while let Some((k, c)) = st.pop() {
        let n = nodes[k];
        if let Some(s) = n.1 {
            codes.push((s, c));
        } else {
            st.push((n.2, c.clone() + "0"));
            st.push((n.3, c + "1"));
        }
    }
    codes.sort();
    let mut parent = vec![None; nodes.len()];
    for (k, n) in nodes.iter().enumerate() {
        if n.2 != usize::MAX {
            parent[n.2] = Some(k);
            parent[n.3] = Some(k);
        }
    }
    let tree = nodes.iter().enumerate().map(|(k, n)| (match n.1 { Some(s) => format!("'{}' {}", s as char, n.0), None => n.0.to_string() }, parent[k])).collect();
    (codes, tree)
}

fn freqs(d: &[u8]) -> Vec<(u8, usize)> {
    let mut f = [0usize; 256];
    for &b in d {
        f[b as usize] += 1;
    }
    (0..256).filter(|&k| f[k] > 0).map(|k| (k as u8, f[k])).collect()
}

fn entropy_bits(d: &[u8]) -> f64 {
    let n = d.len() as f64;
    freqs(d).iter().map(|&(_, c)| -(c as f64) * (c as f64 / n).log2()).sum()
}

fn decode_prefix(bits: &str, codes: &[(u8, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in bits.chars() {
        cur.push(ch);
        if let Some((s, _)) = codes.iter().find(|(_, c)| *c == cur) {
            out.push(*s);
            cur.clear();
        }
    }
    out
}

fn huffman(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    if d.is_empty() {
        return Err("empty text".into());
    }
    let (codes, _) = huffman_codes(&freqs(&d), t);
    let enc: String = d.iter().map(|b| codes.iter().find(|c| c.0 == *b).unwrap().1.clone()).collect();
    let back = decode_prefix(&enc, &codes);
    Ok(obj! { "bits" => enc.len(), "entropy_bits" => entropy_bits(&d), "round_trip" => back == d, "codes" => Json::Object(codes.iter().map(|(s, c)| ((*s as char).to_string(), Json::from(c.as_str()))).collect()) })
}

fn shannon_fano(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    if d.is_empty() {
        return Err("empty text".into());
    }
    let mut f = freqs(&d);
    f.sort_by_key(|x| std::cmp::Reverse(x.1));
    let mut codes: Vec<(u8, String)> = f.iter().map(|x| (x.0, String::new())).collect();
    fn split(f: &[(u8, usize)], codes: &mut [(u8, String)], t: &mut Tracer) {
        if f.len() <= 1 {
            return;
        }
        let total: usize = f.iter().map(|x| x.1).sum();
        let mut acc = 0;
        let mut cut = 1;
        let mut best = usize::MAX;
        for k in 1..f.len() {
            acc += f[k - 1].1;
            t.op(1);
            let diff = acc.abs_diff(total - acc);
            if diff < best {
                best = diff;
                cut = k;
            }
        }
        for c in codes[..cut].iter_mut() {
            c.1.push('0');
        }
        for c in codes[cut..].iter_mut() {
            c.1.push('1');
        }
        let (a, b) = codes.split_at_mut(cut);
        split(&f[..cut], a, t);
        split(&f[cut..], b, t);
    }
    if f.len() == 1 {
        codes[0].1 = "0".into();
    }
    split(&f, &mut codes, t);
    let enc: String = d.iter().map(|b| codes.iter().find(|c| c.0 == *b).unwrap().1.clone()).collect();
    bits(t, || "codes assigned".into(), &d, &[]);
    let back = decode_prefix(&enc, &codes);
    Ok(obj! { "bits" => enc.len(), "entropy_bits" => entropy_bits(&d), "round_trip" => back == d })
}

fn lz77(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let win = i.p("window", 255.0) as usize;
    let mut out: Vec<(usize, usize, Option<u8>)> = Vec::new();
    let mut k = 0;
    while k < d.len() {
        let (mut bo, mut bl) = (0, 0);
        for s in k.saturating_sub(win)..k {
            let mut l = 0;
            while k + l < d.len() && d[s + l] == d[k + l] && l < 255 {
                t.cmp();
                l += 1;
            }
            if l > bl {
                bl = l;
                bo = k - s;
            }
        }
        let next = d.get(k + bl).copied();
        out.push((bo, bl, next));
        bits(t, || format!("(offset {bo}, length {bl}, next {:?})", next.map(|c| c as char)), &d, &(k..k + bl).collect::<Vec<_>>());
        k += bl + 1;
    }
    let mut back: Vec<u8> = Vec::new();
    for &(o, l, c) in &out {
        let s = back.len() - o;
        for j in 0..l {
            back.push(back[s + j]);
        }
        if let Some(c) = c {
            back.push(c);
        }
    }
    Ok(obj! { "tokens" => out.len(), "round_trip" => back == d })
}

fn lz78(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let mut dict: std::collections::HashMap<Vec<u8>, usize> = std::collections::HashMap::new();
    let mut out: Vec<(usize, Option<u8>)> = Vec::new();
    let mut cur = Vec::new();
    for &c in &d {
        let mut nxt = cur.clone();
        nxt.push(c);
        t.op(1);
        if dict.contains_key(&nxt) {
            cur = nxt;
        } else {
            out.push((dict.get(&cur).copied().unwrap_or(0), Some(c)));
            dict.insert(nxt, dict.len() + 1);
            cur.clear();
            t.lazy(|| format!("{} phrases", dict.len()), || Frame::Table { rows: dict.iter().take(40).map(|(k, v)| (v.to_string(), String::from_utf8_lossy(k).to_string())).collect(), hi: vec![] });
        }
    }
    if !cur.is_empty() {
        out.push((dict[&cur], None));
    }
    let mut phrases: Vec<Vec<u8>> = vec![Vec::new()];
    let mut back = Vec::new();
    for &(k, c) in &out {
        let mut p = phrases[k].clone();
        if let Some(c) = c {
            p.push(c);
        }
        back.extend_from_slice(&p);
        phrases.push(p);
    }
    Ok(obj! { "tokens" => out.len(), "round_trip" => back == d })
}

fn lzw(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let mut dict: std::collections::HashMap<Vec<u8>, u32> = (0..=255u32).map(|k| (vec![k as u8], k)).collect();
    let mut out = Vec::new();
    let mut w: Vec<u8> = Vec::new();
    for &c in &d {
        let mut wc = w.clone();
        wc.push(c);
        t.op(1);
        if dict.contains_key(&wc) {
            w = wc;
        } else {
            out.push(dict[&w]);
            dict.insert(wc, dict.len() as u32);
            w = vec![c];
            t.lazy(|| format!("emit code {}", out.last().unwrap()), || Frame::arr(&out.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[out.len() - 1], &[]));
        }
    }
    if !w.is_empty() {
        out.push(dict[&w]);
    }
    // Decode.
    let mut inv: Vec<Vec<u8>> = (0..=255u8).map(|k| vec![k]).collect();
    let mut back = Vec::new();
    let mut prev: Option<Vec<u8>> = None;
    for &c in &out {
        let entry = if (c as usize) < inv.len() {
            inv[c as usize].clone()
        } else {
            let mut p = prev.clone().unwrap();
            p.push(p[0]);
            p
        };
        back.extend_from_slice(&entry);
        if let Some(mut p) = prev {
            p.push(entry[0]);
            inv.push(p);
        }
        prev = Some(entry);
    }
    Ok(obj! { "codes" => out.len(), "round_trip" => back == d, "ratio" => out.len() as f64 * 12.0 / (8.0 * d.len().max(1) as f64) })
}

fn arithmetic(i: &Input, t: &mut Tracer) -> Res {
    // 32-bit integer arithmetic coder with a static model (Witten, Neal & Cleary 1987).
    let d = msg(i);
    if d.is_empty() {
        return Err("empty text".into());
    }
    let f = freqs(&d);
    let mut cum = vec![0u64];
    for x in &f {
        cum.push(cum.last().unwrap() + x.1 as u64);
    }
    let total = *cum.last().unwrap();
    let sym = |b: u8| f.iter().position(|x| x.0 == b).unwrap();
    const TOP: u64 = 0xFFFF_FFFF;
    const HALF: u64 = 0x8000_0000;
    const Q1: u64 = 0x4000_0000;
    const Q3: u64 = 0xC000_0000;
    let (mut lo, mut hi, mut pending) = (0u64, TOP, 0u32);
    let mut out: Vec<bool> = Vec::new();
    let emit = |b: bool, pending: &mut u32, out: &mut Vec<bool>| {
        out.push(b);
        for _ in 0..*pending {
            out.push(!b);
        }
        *pending = 0;
    };
    for &b in &d {
        let s = sym(b);
        let range = hi - lo + 1;
        hi = lo + range * cum[s + 1] / total - 1;
        lo += range * cum[s] / total;
        loop {
            t.op(1);
            if hi < HALF {
                emit(false, &mut pending, &mut out);
            } else if lo >= HALF {
                emit(true, &mut pending, &mut out);
                lo -= HALF;
                hi -= HALF;
            } else if lo >= Q1 && hi < Q3 {
                pending += 1;
                lo -= Q1;
                hi -= Q1;
            } else {
                break;
            }
            lo *= 2;
            hi = hi * 2 + 1;
        }
        t.lazy(|| format!("interval [{lo:08x}, {hi:08x}]"), || Frame::Series { xy: vec![[0.0, lo as f64 / TOP as f64], [1.0, hi as f64 / TOP as f64]], marks: vec![] });
    }
    pending += 1;
    emit(lo >= Q1, &mut pending, &mut out);
    // Decode.
    let bit = |k: usize| out.get(k).copied().unwrap_or(false) as u64;
    let (mut lo, mut hi) = (0u64, TOP);
    let mut v = 0u64;
    let mut pos = 0;
    for _ in 0..32 {
        v = v * 2 + bit(pos);
        pos += 1;
    }
    let mut back = Vec::new();
    for _ in 0..d.len() {
        let range = hi - lo + 1;
        let c = ((v - lo + 1) * total - 1) / range;
        let s = (0..f.len()).find(|&k| cum[k + 1] > c).unwrap();
        back.push(f[s].0);
        hi = lo + range * cum[s + 1] / total - 1;
        lo += range * cum[s] / total;
        loop {
            if hi < HALF {
            } else if lo >= HALF {
                lo -= HALF;
                hi -= HALF;
                v -= HALF;
            } else if lo >= Q1 && hi < Q3 {
                lo -= Q1;
                hi -= Q1;
                v -= Q1;
            } else {
                break;
            }
            lo *= 2;
            hi = hi * 2 + 1;
            v = v * 2 + bit(pos);
            pos += 1;
        }
    }
    Ok(obj! { "bits" => out.len(), "entropy_bits" => entropy_bits(&d), "round_trip" => back == d })
}

pub fn bwt(d: &[u8], t: &mut Tracer) -> (Vec<u8>, usize) {
    // Rotations sorted directly (O(n² log n)); the suffix-array route is in the strings family.
    let n = d.len();
    let mut rot: Vec<usize> = (0..n).collect();
    rot.sort_by(|&a, &b| {
        t.cmp();
        (0..n).map(|k| d[(a + k) % n]).cmp((0..n).map(|k| d[(b + k) % n]))
    });
    let last: Vec<u8> = rot.iter().map(|&r| d[(r + n - 1) % n]).collect();
    let idx = rot.iter().position(|&r| r == 0).unwrap_or(0);
    (last, idx)
}

fn bwt_e(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    if d.is_empty() || d.len() > 5000 {
        return Err("text of 1 to 5000 characters".into());
    }
    let (l, idx) = bwt(&d, t);
    bits(t, || "last column".into(), &l, &[idx]);
    // Inverse by LF mapping.
    let n = l.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&k| (l[k], k));
    let mut back = vec![0u8; n];
    let mut p = order[idx];
    for k in 0..n {
        back[k] = l[p];
        p = order[p];
        t.op(1);
    }
    Ok(obj! { "bwt" => String::from_utf8_lossy(&l).to_string(), "index" => idx, "round_trip" => back == d })
}

fn mtf(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let mut alpha: Vec<u8> = (0..=255).collect();
    let mut out = Vec::new();
    for &c in &d {
        let k = alpha.iter().position(|&x| x == c).unwrap();
        t.op(k as u64 + 1);
        out.push(k);
        alpha.remove(k);
        alpha.insert(0, c);
        t.lazy(|| format!("'{}' → {k}", c as char), || Frame::arr(&out.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[out.len() - 1], &[]));
    }
    let mut alpha: Vec<u8> = (0..=255).collect();
    let back: Vec<u8> = out.iter().map(|&k| {
        let c = alpha.remove(k);
        alpha.insert(0, c);
        c
    }).collect();
    Ok(obj! { "codes" => idx_json(&out), "round_trip" => back == d })
}

fn delta_enc(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let mut out = Vec::new();
    let mut prev = 0.0;
    for &x in v {
        out.push(x - prev);
        prev = x;
        t.op(1);
        t.lazy(|| "difference".into(), || Frame::arr(&out, &[out.len() - 1], &[]));
    }
    let back: Vec<f64> = out.iter().scan(0.0, |s, &d| {
        *s += d;
        Some(*s)
    }).collect();
    Ok(obj! { "deltas" => nums_json(&out), "round_trip" => back == *v })
}

fn elias_gamma(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<u64> = i.nums.iter().map(|&x| x.abs() as u64 + 1).collect();
    let mut s = String::new();
    for &x in &v {
        let b = 64 - x.leading_zeros();
        s.push_str(&"0".repeat(b as usize - 1));
        s.push_str(&format!("{x:b}"));
        t.op(b as u64);
    }
    let mut back = Vec::new();
    let c: Vec<char> = s.chars().collect();
    let mut k = 0;
    while k < c.len() {
        let mut z = 0;
        while c[k] == '0' {
            z += 1;
            k += 1;
        }
        let val = u64::from_str_radix(&c[k..k + z + 1].iter().collect::<String>(), 2).unwrap();
        back.push(val);
        k += z + 1;
    }
    bits(t, || "code".into(), s.as_bytes(), &[]);
    Ok(obj! { "bits" => s.len(), "round_trip" => back == v, "note" => "codes |x| + 1" })
}

fn golomb_rice(i: &Input, t: &mut Tracer) -> Res {
    let k = i.p("k", 2.0) as u32;
    let v: Vec<u64> = i.nums.iter().map(|&x| x.abs() as u64).collect();
    let mut s = String::new();
    for &x in &v {
        let q = x >> k;
        s.push_str(&"1".repeat(q as usize));
        s.push('0');
        if k > 0 {
            s.push_str(&format!("{:0w$b}", x & ((1 << k) - 1), w = k as usize));
        }
        t.op(q + 1);
    }
    let c: Vec<char> = s.chars().collect();
    let mut back = Vec::new();
    let mut p = 0;
    while p < c.len() {
        let mut q = 0;
        while c[p] == '1' {
            q += 1;
            p += 1;
        }
        p += 1;
        let r = if k > 0 { u64::from_str_radix(&c[p..p + k as usize].iter().collect::<String>(), 2).unwrap() } else { 0 };
        p += k as usize;
        back.push((q << k) | r);
    }
    bits(t, || "code".into(), s.as_bytes(), &[]);
    Ok(obj! { "bits" => s.len(), "round_trip" => back == v })
}

// ---------- coding theory ----------

fn hamming74(i: &Input, t: &mut Tracer) -> Res {
    // Encode each nibble, flip one bit per codeword at `flip` (−1 = none), decode by syndrome.
    let d = msg(i);
    let flip = i.p("flip", 2.0) as i64;
    let mut out = Vec::new();
    let mut fixed = 0;
    for &b in &d {
        let mut dec = 0u8;
        for half in [b >> 4, b & 15] {
            let (d1, d2, d3, d4) = (half >> 3 & 1, half >> 2 & 1, half >> 1 & 1, half & 1);
            let (p1, p2, p3) = (d1 ^ d2 ^ d4, d1 ^ d3 ^ d4, d2 ^ d3 ^ d4);
            let mut cw = [p1, p2, d1, p3, d2, d3, d4];
            if (0..7).contains(&flip) {
                cw[flip as usize] ^= 1;
            }
            let s = (cw[0] ^ cw[2] ^ cw[4] ^ cw[6]) | (cw[1] ^ cw[2] ^ cw[5] ^ cw[6]) << 1 | (cw[3] ^ cw[4] ^ cw[5] ^ cw[6]) << 2;
            t.op(7);
            if s != 0 {
                cw[s as usize - 1] ^= 1;
                fixed += 1;
            }
            bits(t, || format!("codeword, syndrome {s}"), &cw, &[s.saturating_sub(1) as usize]);
            dec = dec << 4 | (cw[2] << 3 | cw[4] << 2 | cw[5] << 1 | cw[6]);
        }
        out.push(dec);
    }
    Ok(obj! { "corrected" => fixed, "decoded_ok" => out == d })
}

fn parity(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let ones: u32 = d.iter().map(|b| b.count_ones()).sum();
    t.op(d.len() as u64);
    bits(t, || format!("{ones} one bits"), &d, &[]);
    Ok(obj! { "even_parity_bit" => ones % 2 })
}

fn gray(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("bits", 4.0) as u32).min(16);
    let codes: Vec<u32> = (0..(1u32 << n)).map(|x| x ^ (x >> 1)).collect();
    t.op(codes.len() as u64);
    let ok = codes.windows(2).all(|w| (w[0] ^ w[1]).count_ones() == 1);
    let back: Vec<u32> = codes.iter().map(|&g| {
        let mut b = g;
        let mut s = g >> 1;
        while s != 0 {
            b ^= s;
            s >>= 1;
        }
        b
    }).collect();
    t.lazy(|| "Gray codes".into(), || Frame::arr(&codes.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "one_bit_steps" => ok, "decodes_back" => back == (0..(1u32 << n)).collect::<Vec<_>>(), "codes" => Json::Array(codes.iter().take(64).map(|&c| format!("{c:0w$b}", w = n as usize).into()).collect()) })
}

fn luhn(i: &Input, t: &mut Tracer) -> Res {
    let digits: Vec<u32> = i.text.chars().filter_map(|c| c.to_digit(10)).collect();
    let mut s = 0;
    for (k, &d) in digits.iter().rev().enumerate() {
        let v = if k % 2 == 1 { let x = d * 2; if x > 9 { x - 9 } else { x } } else { d };
        s += v;
        t.op(1);
    }
    t.lazy(|| format!("sum {s}"), || Frame::arr(&digits.iter().map(|&d| d as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "valid" => !digits.is_empty() && s % 10 == 0 })
}

fn manchester(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let mut s = String::new();
    for &b in &d {
        for k in (0..8).rev() {
            s.push_str(if b >> k & 1 == 1 { "10" } else { "01" });
        }
        t.op(8);
    }
    let c: Vec<char> = s.chars().collect();
    let back: Vec<u8> = c.chunks(16).map(|ch| ch.chunks(2).fold(0u8, |acc, p| acc << 1 | (p[0] == '1') as u8)).collect();
    bits(t, || "line code".into(), s.as_bytes(), &[]);
    Ok(obj! { "symbols" => s.len(), "round_trip" => back == d })
}

/// Rate-1/2 convolutional code (K = 3, generators 7 and 5 octal) and hard-decision Viterbi.
fn conv_encode(bits_in: &[u8]) -> Vec<u8> {
    let mut st = 0u8;
    let mut out = Vec::new();
    for &b in bits_in.iter().chain([0u8, 0].iter()) {
        let r = (b << 2) | st;
        out.push((r >> 2 ^ r >> 1 ^ r) & 1);
        out.push((r >> 2 ^ r) & 1);
        st = r >> 1;
    }
    out
}

fn viterbi_conv(i: &Input, t: &mut Tracer) -> Res {
    let d = msg(i);
    let inb: Vec<u8> = d.iter().flat_map(|b| (0..8).rev().map(move |k| b >> k & 1)).collect();
    let mut code = conv_encode(&inb);
    // Flip every `every`-th received bit.
    let every = i.p("every", 13.0) as usize;
    let mut flipped = 0;
    if every > 0 {
        for k in (5..code.len()).step_by(every.max(1)) {
            code[k] ^= 1;
            flipped += 1;
        }
    }
    let steps = code.len() / 2;
    let inf = u32::MAX / 2;
    let mut pm = [0u32, inf, inf, inf];
    let mut hist: Vec<[u8; 4]> = Vec::new();
    for s in 0..steps {
        let (r0, r1) = (code[2 * s], code[2 * s + 1]);
        let mut np = [inf; 4];
        let mut from = [0u8; 4];
        for st in 0..4u8 {
            if pm[st as usize] >= inf {
                continue;
            }
            for b in 0..2u8 {
                let r = (b << 2) | st;
                let (o0, o1) = ((r >> 2 ^ r >> 1 ^ r) & 1, (r >> 2 ^ r) & 1);
                let ns = r >> 1;
                let m = pm[st as usize] + (o0 != r0) as u32 + (o1 != r1) as u32;
                t.cmp();
                if m < np[ns as usize] {
                    np[ns as usize] = m;
                    from[ns as usize] = st;
                }
            }
        }
        pm = np;
        hist.push(from);
        t.lazy(|| format!("step {s}"), || Frame::arr(&pm.iter().map(|&x| if x >= inf { -1.0 } else { x as f64 }).collect::<Vec<_>>(), &[], &[]));
    }
    let mut st = 0u8;
    let mut dec = vec![0u8; steps];
    for s in (0..steps).rev() {
        let prev = hist[s][st as usize];
        dec[s] = st >> 1;
        st = prev;
    }
    dec.truncate(inb.len());
    Ok(obj! { "flipped" => flipped, "decoded_ok" => dec == inb, "path_metric" => pm[0] })
}

// GF(256) with x⁸ + x⁴ + x³ + x² + 1 (0x11d), generator 2.
struct Gf {
    exp: [u8; 512],
    log: [u8; 256],
}
impl Gf {
    fn new() -> Gf {
        let mut g = Gf { exp: [0; 512], log: [0; 256] };
        let mut x: u16 = 1;
        for k in 0..255 {
            g.exp[k] = x as u8;
            g.log[x as usize] = k as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11d;
            }
        }
        for k in 255..512 {
            g.exp[k] = g.exp[k - 255];
        }
        g
    }
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }
    fn inv(&self, a: u8) -> u8 {
        self.exp[255 - self.log[a as usize] as usize]
    }
    fn pow(&self, a: u8, p: usize) -> u8 {
        if a == 0 {
            0
        } else {
            self.exp[(self.log[a as usize] as usize * p) % 255]
        }
    }
    /// Big-endian polynomial evaluation (Horner).
    fn eval(&self, p: &[u8], x: u8) -> u8 {
        p.iter().fold(0, |acc, &c| self.mul(acc, x) ^ c)
    }
}

pub fn rs_encode(m: &[u8], nsym: usize) -> Vec<u8> {
    let g = Gf::new();
    let mut gen = vec![1u8];
    for k in 0..nsym {
        let mut ng = vec![0u8; gen.len() + 1];
        for (j, &c) in gen.iter().enumerate() {
            ng[j] ^= c;
            ng[j + 1] ^= g.mul(c, g.exp[k]);
        }
        gen = ng;
    }
    let mut out = m.to_vec();
    out.resize(m.len() + nsym, 0);
    for k in 0..m.len() {
        let c = out[k];
        if c != 0 {
            for j in 1..gen.len() {
                out[k + j] ^= g.mul(gen[j], c);
            }
        }
    }
    out[..m.len()].copy_from_slice(m);
    out
}

/// Errors-only decoding: syndromes, Berlekamp–Massey, Chien search, then the error values from
/// the syndrome equations (a small linear system over GF(256)).
pub fn rs_decode(r: &[u8], nsym: usize, t: &mut Tracer) -> Result<Vec<u8>, String> {
    let g = Gf::new();
    let n = r.len();
    let synd: Vec<u8> = (0..nsym).map(|k| g.eval(r, g.exp[k])).collect();
    t.op((n * nsym) as u64);
    bits(t, || "syndromes".into(), &synd, &[]);
    if synd.iter().all(|&s| s == 0) {
        return Ok(r[..n - nsym].to_vec());
    }
    let mut el = vec![1u8];
    let mut old = vec![1u8];
    for k in 0..nsym {
        let mut delta = synd[k];
        for j in 1..el.len() {
            delta ^= g.mul(el[el.len() - 1 - j], synd[k - j]);
        }
        old.push(0);
        if delta != 0 {
            if old.len() > el.len() {
                let nl: Vec<u8> = old.iter().map(|&c| g.mul(c, delta)).collect();
                old = el.iter().map(|&c| g.mul(c, g.inv(delta))).collect();
                el = nl;
            }
            let sc: Vec<u8> = old.iter().map(|&c| g.mul(c, delta)).collect();
            // Right-aligned addition.
            let len = el.len().max(sc.len());
            let mut s = vec![0u8; len];
            for (j, &c) in el.iter().enumerate() {
                s[len - el.len() + j] ^= c;
            }
            for (j, &c) in sc.iter().enumerate() {
                s[len - sc.len() + j] ^= c;
            }
            el = s;
        }
        t.op(el.len() as u64);
    }
    while el.first() == Some(&0) {
        el.remove(0);
    }
    let errs = el.len() - 1;
    if errs * 2 > nsym {
        return Err("too many errors to correct".into());
    }
    let pos: Vec<usize> = (0..n).filter(|&p| g.eval(&el, g.inv(g.exp[(n - 1 - p) % 255])) == 0).collect();
    t.op(n as u64);
    if pos.len() != errs {
        return Err("could not locate the errors".into());
    }
    // Solve Σ_k Y_k X_k^i = S_i for i < errs.
    let xs: Vec<u8> = pos.iter().map(|&p| g.exp[(n - 1 - p) % 255]).collect();
    let v = errs;
    let mut a: Vec<Vec<u8>> = (0..v).map(|i| {
        let mut row: Vec<u8> = xs.iter().map(|&x| g.pow(x, i)).collect();
        row.push(synd[i]);
        row
    }).collect();
    for c in 0..v {
        let p = (c..v).find(|&rr| a[rr][c] != 0).ok_or("singular error system")?;
        a.swap(c, p);
        let iv = g.inv(a[c][c]);
        for j in 0..=v {
            a[c][j] = g.mul(a[c][j], iv);
        }
        for rr in 0..v {
            if rr != c && a[rr][c] != 0 {
                let f = a[rr][c];
                for j in 0..=v {
                    let s = g.mul(f, a[c][j]);
                    a[rr][j] ^= s;
                }
            }
        }
    }
    let mut out = r.to_vec();
    for (k, &p) in pos.iter().enumerate() {
        out[p] ^= a[k][v];
    }
    bits(t, || format!("corrected {} bytes", pos.len()), &out, &pos);
    if (0..nsym).any(|k| g.eval(&out, g.exp[k]) != 0) {
        return Err("decoding failed".into());
    }
    Ok(out[..n - nsym].to_vec())
}

fn reed_solomon(i: &Input, t: &mut Tracer) -> Res {
    let m = msg(i);
    let nsym = (i.p("parity", 8.0) as usize).clamp(2, 64);
    if m.len() + nsym > 255 {
        return Err("message + parity must fit in 255 bytes".into());
    }
    let cw = rs_encode(&m, nsym);
    bits(t, || "codeword".into(), &cw, &(m.len()..cw.len()).collect::<Vec<_>>());
    let errs = (i.p("errors", 3.0) as usize).min(cw.len());
    let mut r = cw.clone();
    let mut rng = super::Rng(i.seed ^ 0x125);
    let mut hit = Vec::new();
    while hit.len() < errs {
        let p = rng.below(r.len());
        if !hit.contains(&p) {
            r[p] ^= (1 + rng.below(255)) as u8;
            hit.push(p);
        }
    }
    bits(t, || format!("{errs} bytes damaged"), &r, &hit);
    let dec = rs_decode(&r, nsym, t);
    Ok(obj! { "parity" => nsym, "errors" => errs, "decoded_ok" => dec.as_deref() == Ok(&m[..]), "error" => dec.err().map(Json::from).unwrap_or(Json::Null) })
}

pub fn entries() -> Vec<Entry> {
    let h = |id: &str, name: &str, problem: &str, fun| e(id, name, "cryptography", problem, Kind::Bits, Shape::Text, "n", "1", fun);
    let c = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "compression", problem, Kind::Bits, Shape::Text, time, "n", fun);
    let d = |id: &str, name: &str, problem: &str, fun| e(id, name, "coding theory", problem, Kind::Bits, Shape::Text, "n", "n", fun);
    let toy = |id: &str, name: &str, fun| e(id, name, "cryptography", "public-key (toy)", Kind::Table, Shape::Params, "log n", "1", fun);
    vec![
        h("sha-256", "SHA-256", "hash", sha256_e).about("A fingerprint of any data: 256 bits that change completely if one letter changes. | Merkle–Damgård over 512-bit blocks, 64 rounds of the compression function. | FIPS 180-4; collision resistance ~2¹²⁸.").refs("FIPS 180-4 (NIST, 2015)").related("sha-1,hmac-sha256,md5").eq(r"T_1=h+\Sigma_1(e)+\mathrm{Ch}(e,f,g)+K_t+W_t"),
        h("sha-1", "SHA-1", "hash", sha1).about("A 160-bit fingerprint, now broken for collisions (SHAttered, 2017). | 80 rounds over 512-bit blocks. | Do not use for security.").refs("FIPS 180-1, 1995; Stevens et al., 2017").related("sha-256"),
        h("md5", "MD5", "hash", md5).about("A 128-bit fingerprint, broken for collisions since 2004. | Four rounds of 16 operations, constants from sin. | For checksums only.").refs("Rivest, RFC 1321, 1992").related("sha-256"),
        h("hmac-sha256", "HMAC-SHA256", "message authentication", hmac_sha256).about("A tag that proves a message came from someone who knows the key (key = the pattern). | H((K ⊕ opad) ‖ H((K ⊕ ipad) ‖ m)). | RFC 2104.").refs("Bellare, Canetti & Krawczyk, CRYPTO 1996; RFC 2104").related("sha-256").eq(r"\mathrm{HMAC}(K,m)=H\big((K\oplus\mathrm{opad})\,\|\,H((K\oplus\mathrm{ipad})\,\|\,m)\big)"),
        h("fnv-1a", "FNV-1a hash", "non-cryptographic hash", fnv1a).about("A tiny fast hash: xor in a byte, multiply by a prime. | 32-bit offset basis 2166136261, prime 16777619. | Good for hash tables, not for security.").refs("Fowler, Noll & Vo, 1991").related("djb2,murmur3"),
        h("djb2", "djb2 hash", "non-cryptographic hash", djb2).about("h = 33·h + c, starting from 5381. | Bernstein's string hash. | Fast, weak.").refs("Bernstein, comp.lang.c, 1991").related("fnv-1a"),
        h("murmur3", "MurmurHash3 (x86, 32-bit)", "non-cryptographic hash", murmur3).param("seed", 0.0, 0.0, 4e9, "seed").about("A fast hash with good mixing for hash tables. | Multiply–rotate blocks, then a final avalanche. | Not cryptographic.").refs("Appleby, 2011").related("fnv-1a"),
        h("aes-128", "AES-128 (one block)", "block cipher", aes).about("The standard cipher: scrambles 16 bytes with a 16-byte key in 10 rounds. | SubBytes (S-box built from GF(2⁸) inverses), ShiftRows, MixColumns, AddRoundKey; key 00..0f. | FIPS-197.").refs("FIPS-197 (NIST, 2001); Daemen & Rijmen").related("chacha20").eq(r"S(x)=A\,x^{-1}\oplus\mathtt{0x63}"),
        h("chacha20", "ChaCha20 block", "stream cipher", chacha).param("counter", 1.0, 0.0, 4e9, "block counter").about("A stream cipher of additions, rotations and xors: no tables, fast in software. | 20 rounds of quarter-rounds over a 4×4 word state. | RFC 8439 key and nonce.").refs("Bernstein, 2008; RFC 8439").related("aes-128,rc4"),
        h("rc4", "RC4", "stream cipher (broken)", rc4).about("An old stream cipher: shuffle 256 bytes with the key, then output a keystream. | KSA + PRGA. | Broken (biases); for study only.").refs("Rivest, 1987; Fluhrer, Mantin & Shamir, 2001").related("chacha20"),
        h("tea", "TEA (Tiny Encryption Algorithm)", "block cipher", tea).about("A block cipher that fits in a few lines. | 32 Feistel cycles with δ = 0x9E3779B9. | Has related-key weaknesses.").refs("Wheeler & Needham, FSE 1994").related("aes-128"),
        h("caesar", "Caesar cipher", "classical cipher", caesar).param("shift", 3.0, -25.0, 25.0, "shift").about("Shifts every letter by a fixed number. | Mod 26 on letters. | Broken by trying all 25 shifts.").refs("Suetonius, Life of Julius Caesar").related("vigenere"),
        h("vigenere", "Vigenère cipher", "classical cipher", vigenere).about("A Caesar shift that changes with each letter of a keyword (the pattern). | Repeated key. | Broken by Kasiski examination.").refs("Bellaso, 1553; Kasiski, 1863").related("caesar"),
        toy("rsa-toy", "RSA (toy numbers)", rsa).param("p", 61.0, 2.0, 1e9, "prime p").param("q", 53.0, 2.0, 1e9, "prime q").param("e", 17.0, 3.0, 1e9, "public exponent").param("m", 65.0, 0.0, 1e18, "message").about("Public-key encryption: anyone can lock with (n, e), only the holder of d can unlock. | d = e⁻¹ mod φ(n); c = mᵉ, m = cᵈ mod n. | Toy sizes; real RSA needs 2048+ bits and padding.").refs("Rivest, Shamir & Adleman, CACM 21(2), 1978").related("modexp,extended-euclid").eq(r"m^{ed}\equiv m\pmod n"),
        toy("diffie-hellman-toy", "Diffie–Hellman (toy numbers)", dh).param("p", 23.0, 3.0, 1e9, "prime").param("g", 5.0, 2.0, 1e9, "generator").param("a", 6.0, 1.0, 1e9, "Alice's secret").param("b", 15.0, 1.0, 1e9, "Bob's secret").about("Two people agree on a secret over an open line. | Each sends gˢ; both compute g^{ab}. | Security rests on discrete logs.").refs("Diffie & Hellman, IEEE TIT 22(6), 1976").related("baby-step-giant-step,modexp"),
        toy("elgamal-toy", "ElGamal (toy numbers)", elgamal).param("p", 467.0, 3.0, 1e9, "prime").param("g", 2.0, 2.0, 1e9, "generator").param("x", 127.0, 1.0, 1e9, "private key").param("m", 100.0, 0.0, 1e9, "message").param("k", 213.0, 1.0, 1e9, "ephemeral").about("Diffie–Hellman turned into encryption. | (gᵏ, m·yᵏ). | Randomised; toy sizes.").refs("ElGamal, IEEE TIT 31, 1985").related("diffie-hellman-toy"),
        toy("shamir-secret-sharing", "Shamir secret sharing", shamir).param("secret", 1234.0, 0.0, 2e9, "secret").param("k", 3.0, 1.0, 20.0, "threshold").param("n", 5.0, 1.0, 50.0, "shares").about("Splits a secret into n shares so any k recover it and fewer reveal nothing. | Random polynomial of degree k−1, Lagrange at 0, mod 2³¹ − 1. | Information-theoretic security.").refs("Shamir, CACM 22(11), 1979").related("lagrange-interpolation"),
        c("huffman", "Huffman coding", "prefix code", "n log n", huffman).about("Short codes for common letters, long codes for rare ones. | Repeatedly merge the two lightest trees. | Optimal prefix code: within 1 bit per symbol of the entropy.").refs("Huffman, Proc. IRE 40(9), 1952").related("shannon-fano,arithmetic-coding").eq(r"H\le\bar L<H+1,\quad H=-\sum_ip_i\log_2p_i"),
        c("shannon-fano", "Shannon–Fano coding", "prefix code", "n log n", shannon_fano).about("Splits the symbols into two halves of equal weight, again and again. | Top-down; not always optimal. | Within 2 bits of the entropy.").refs("Shannon, 1948; Fano, 1949").related("huffman"),
        c("lz77", "LZ77", "dictionary compression", "n w", lz77).param("window", 255.0, 1.0, 65535.0, "window").about("Replaces repeats by (go back, copy length) pointers. | Sliding window, longest match, then the next character. | The basis of DEFLATE (zip, gzip, PNG).").refs("Ziv & Lempel, IEEE TIT 23(3), 1977").related("lz78,lzw").eq(""),
        c("lz78", "LZ78", "dictionary compression", "n", lz78).about("Builds a phrase dictionary: each token is (known phrase, new character). | Trie of phrases. | Asymptotically optimal for stationary sources.").refs("Ziv & Lempel, IEEE TIT 24(5), 1978").related("lzw"),
        c("lzw", "LZW", "dictionary compression", "n", lzw).about("LZ78 without explicit characters: codes for ever longer phrases. | Dictionary starts with all bytes; the decoder rebuilds it. | Used in GIF and Unix compress.").refs("Welch, IEEE Computer 17(6), 1984").related("lz78"),
        c("arithmetic-coding", "Arithmetic coding", "entropy coding", "n", arithmetic).about("Encodes the whole message as one number inside nested intervals. | 32-bit integer coder with underflow handling, static model. | Within a few bits of the entropy in total.").refs("Witten, Neal & Cleary, CACM 30(6), 1987; Rissanen, 1976").related("huffman"),
        c("bwt", "Burrows–Wheeler transform", "transform", "n^2 log n", bwt_e).about("Reorders text so equal letters cluster, and can be undone. | Last column of sorted rotations; inverse by LF mapping. | The core of bzip2; O(n) with suffix arrays.").refs("Burrows & Wheeler, DEC SRC 124, 1994").related("move-to-front,suffix-array"),
        c("move-to-front", "Move-to-front", "transform", "n", mtf).about("Turns recent letters into small numbers. | Index in a list, then move that letter to the front. | Follows the BWT in bzip2.").refs("Bentley, Sleator, Tarjan & Wei, CACM 29, 1986").related("bwt"),
        e("delta-encoding", "Delta encoding", "compression", "transform", Kind::Array, Shape::Nums, "n", "n", delta_enc).about("Stores differences between neighbours instead of the values. | x_k − x_{k−1}. | Small numbers for smooth data.").refs("folklore").related("golomb-rice"),
        e("elias-gamma", "Elias gamma code", "compression", "integer code", Kind::Bits, Shape::Nums, "n log n", "n", elias_gamma).about("A code for positive integers: zeros for the length, then the binary digits. | 2⌊log₂ x⌋ + 1 bits. | Universal code.").refs("Elias, IEEE TIT 21(2), 1975").related("golomb-rice"),
        e("golomb-rice", "Golomb–Rice code", "compression", "integer code", Kind::Bits, Shape::Nums, "n", "n", golomb_rice).param("k", 2.0, 0.0, 30.0, "Rice parameter").about("Quotient in unary, remainder in k bits: good for geometric data. | Divisor 2ᵏ. | Used in FLAC and lossless JPEG.").refs("Golomb, 1966; Rice, 1979").related("elias-gamma,delta-encoding"),
        d("hamming-7-4", "Hamming(7,4)", "error correction", hamming74).param("flip", 2.0, -1.0, 6.0, "bit to damage in every codeword (−1 none)").about("Adds three check bits to every four so any single flipped bit is fixed. | Syndrome names the wrong position. | Distance 3: corrects 1 error.").refs("Hamming, BSTJ 29(2), 1950").related("reed-solomon,parity-bit,hamming-distance").eq(r"s=Hr^{\top}"),
        d("parity-bit", "Parity bit", "error detection", parity).about("One extra bit makes the count of ones even, catching any single flip. | XOR of all bits. | Detects odd numbers of errors.").refs("folklore").related("hamming-7-4"),
        d("crc-32", "CRC-32", "error detection", crc32_e).about("A checksum from polynomial division over bits (zip, PNG, Ethernet). | Reflected polynomial 0xEDB88320. | Detects all burst errors up to 32 bits.").refs("Peterson & Brown, Proc. IRE 49, 1961; ISO 3309").related("crc-16,crc-8,adler-32"),
        d("crc-16", "CRC-16/CCITT-FALSE", "error detection", crc16).about("A 16-bit CRC (polynomial 0x1021, start 0xFFFF). | Bitwise MSB-first. | Used in X.25, Bluetooth variants.").refs("ITU-T V.41").related("crc-32"),
        d("crc-8", "CRC-8", "error detection", crc8).about("An 8-bit CRC (polynomial 0x07). | Bitwise MSB-first, init 0. | ATM HEC / SMBus.").refs("ITU-T I.432.1").related("crc-32"),
        d("adler-32", "Adler-32", "checksum", adler32).about("Two running sums modulo 65521 (zlib). | a = 1 + Σ bytes, b = Σ a. | Faster but weaker than CRC-32.").refs("Adler, RFC 1950, 1996").related("fletcher-16,crc-32"),
        d("fletcher-16", "Fletcher-16", "checksum", fletcher16).about("Two running sums modulo 255. | Position-dependent unlike a plain sum. | Detects most single-bit errors.").refs("Fletcher, IEEE Trans. Comm. 30, 1982").related("adler-32"),
        d("base64", "Base64", "binary-to-text", base64).about("Writes bytes with 64 safe characters (email, data URLs). | 3 bytes → 4 characters, '=' padding. | RFC 4648.").refs("RFC 4648").related("manchester"),
        e("gray-code", "Gray code", "coding theory", "Gray code", Kind::Array, Shape::Params, "2^n", "2^n", gray).param("bits", 4.0, 1.0, 16.0, "bits").about("Counts so that only one bit changes between neighbours. | g = b ⊕ (b >> 1). | Used in rotary encoders and Karnaugh maps.").refs("Gray, US patent 2632058, 1953").related("hamming-distance"),
        d("luhn", "Luhn checksum", "check digit", luhn).about("The check digit on credit cards: double every second digit from the right. | Sum mod 10. | Catches single errors and most swaps.").refs("Luhn, US patent 2950048, 1960").related("crc-8"),
        d("manchester", "Manchester code", "line code", manchester).about("Sends each bit as a transition so the clock can be recovered. | 1 → 10, 0 → 01. | Ethernet 10BASE-T.").refs("IEEE 802.3").related("gray-code"),
        d("viterbi-convolutional", "Convolutional code + Viterbi decoding", "error correction", viterbi_conv).param("every", 13.0, 0.0, 1000.0, "flip every n-th received bit (0 none)").about("Encodes bits by their history and decodes the most likely path through a trellis. | Rate 1/2, K = 3 (7, 5 octal), hard-decision Hamming metric. | Free distance 5.").refs("Viterbi, IEEE TIT 13(2), 1967; Elias, 1955").related("hmm-viterbi,hamming-7-4"),
        d("reed-solomon", "Reed–Solomon (GF(256))", "error correction", reed_solomon).param("parity", 8.0, 2.0, 64.0, "parity bytes").param("errors", 3.0, 0.0, 40.0, "bytes to damage").about("Adds parity bytes so damaged bytes can be repaired (CDs, QR codes). | Systematic encoding; Berlekamp–Massey, Chien search, error values from the syndrome equations. | Corrects up to parity/2 byte errors.").refs("Reed & Solomon, J. SIAM 8(2), 1960; Berlekamp, 1968; Massey, 1969").related("hamming-7-4,crc-32"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{run, Input, Registry, Rng, Tracer};
    use modeldive_core::Json;

    fn s(r: &Registry, id: &str, i: &Input, k: &str) -> String {
        let o = run(r.get(id).unwrap(), i, 0).out.unwrap_or_else(|e| panic!("{id}: {e}"));
        match o.get(k) {
            Some(Json::Str(x)) => x.clone(),
            Some(j) => j.to_compact(),
            None => panic!("{id}.{k}"),
        }
    }

    #[test]
    fn hashes_match_known_vectors() {
        let r = Registry::load(None);
        let t = |x: &str| Input::text(x, "");
        assert_eq!(s(&r, "sha-256", &t("abc"), "hex"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(s(&r, "sha-256", &t(""), "hex"), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(s(&r, "sha-256", &t(&"a".repeat(1000)), "hex"), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
        assert_eq!(s(&r, "sha-1", &t("abc"), "hex"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(s(&r, "md5", &t("abc"), "hex"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(s(&r, "md5", &t(""), "hex"), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(s(&r, "hmac-sha256", &Input::text("The quick brown fox jumps over the lazy dog", "key"), "hex"), "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8");
        assert_eq!(s(&r, "crc-32", &t("123456789"), "hex"), "cbf43926");
        assert_eq!(s(&r, "crc-16", &t("123456789"), "hex"), "29b1");
        assert_eq!(s(&r, "crc-8", &t("123456789"), "hex"), "f4");
        assert_eq!(s(&r, "adler-32", &t("Wikipedia"), "hex"), "11e60398");
        assert_eq!(s(&r, "fletcher-16", &t("abcde"), "hex"), "c8f0");
        assert_eq!(s(&r, "fnv-1a", &t("a"), "hex"), "e40c292c");
        assert_eq!(s(&r, "fnv-1a", &t("foobar"), "hex"), "bf9cf968");
        assert_eq!(s(&r, "murmur3", &t("The quick brown fox jumps over the lazy dog"), "hex"), "2e4ff723");
        assert_eq!(s(&r, "murmur3", &t(""), "hex"), "00000000");
        assert_eq!(s(&r, "base64", &t("Many hands make light work."), "encoded"), "TWFueSBoYW5kcyBtYWtlIGxpZ2h0IHdvcmsu");
        assert_eq!(s(&r, "base64", &t("ab"), "encoded"), "YWI=");
    }

    #[test]
    fn ciphers_match_known_vectors() {
        let r = Registry::load(None);
        // FIPS-197 appendix C.1 (key 000102…0f, plaintext 00112233…ff).
        assert_eq!(s(&r, "aes-128", &Input::default(), "hex"), "69c4e0d86a7b0430d8cdb78070b4c55a");
        assert_eq!(super::aes_sbox()[0x53], 0xed);
        // RFC 8439 §2.3.2.
        assert!(s(&r, "chacha20", &Input::default(), "keystream").starts_with("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"));
        assert_eq!(s(&r, "rc4", &Input::text("Plaintext", "Key"), "hex"), "bbf316e8d940af0ad3");
        assert_eq!(s(&r, "rc4", &Input::text("Attack at dawn", "Secret"), "hex"), "45a01f645fc35b383552544b9bf5");
        assert_eq!(s(&r, "tea", &Input::text("ModelDiv", ""), "round_trip"), "true");
        assert_eq!(s(&r, "caesar", &Input::text("Hello, World", ""), "ciphertext"), "Khoor, Zruog");
        assert_eq!(s(&r, "vigenere", &Input::text("ATTACKATDAWN", "LEMON"), "ciphertext"), "LXFOPVEFRNHR");
        assert_eq!(s(&r, "rsa-toy", &Input::default(), "ciphertext"), "2790");
        assert_eq!(s(&r, "rsa-toy", &Input::default(), "decrypted"), "65");
        assert_eq!(s(&r, "diffie-hellman-toy", &Input::default(), "shared_a"), "2");
        assert_eq!(s(&r, "diffie-hellman-toy", &Input::default(), "shared_b"), "2");
        assert_eq!(s(&r, "elgamal-toy", &Input::default(), "decrypted"), "100");
        assert_eq!(s(&r, "shamir-secret-sharing", &Input::default(), "recovered"), "1234");
    }

    #[test]
    fn compression_and_codes_round_trip() {
        let r = Registry::load(None);
        let mut g = Rng(4);
        for n in [1usize, 2, 5, 40, 300] {
            for alpha in [1usize, 2, 4, 26] {
                let text: String = (0..n).map(|_| (b'a' + g.below(alpha) as u8) as char).collect();
                let i = Input::text(&text, "");
                for id in ["huffman", "shannon-fano", "lz77", "lz78", "lzw", "arithmetic-coding", "bwt", "move-to-front", "run-length", "base64", "manchester"] {
                    assert_eq!(s(&r, id, &i, "round_trip"), "true", "{id} on {text:?}");
                }
                let o = run(r.get("huffman").unwrap(), &i, 0).out.unwrap();
                let (b, h) = (o.get("bits").and_then(Json::as_f64).unwrap(), o.get("entropy_bits").and_then(Json::as_f64).unwrap());
                assert!(b >= h - 1e-9 && b < h + n as f64 + 1e-9);
                let sf = run(r.get("shannon-fano").unwrap(), &i, 0).out.unwrap().get("bits").and_then(Json::as_f64).unwrap();
                assert!(sf >= b, "Huffman is optimal");
                let a = run(r.get("arithmetic-coding").unwrap(), &i, 0).out.unwrap().get("bits").and_then(Json::as_f64).unwrap();
                assert!(a <= h + 3.0 + 1e-9, "arithmetic {a} vs entropy {h}");
                for id in ["hamming-7-4", "viterbi-convolutional", "reed-solomon"] {
                    if id == "reed-solomon" && n + 8 > 255 {
                        continue;
                    }
                    assert_eq!(s(&r, id, &i, "decoded_ok"), "true", "{id}");
                }
            }
        }
        assert_eq!(s(&r, "bwt", &Input::text("banana", ""), "bwt"), "nnbaaa");
        let nums = Input::nums(&[5.0, 7.0, 7.0, 10.0, 3.0, 0.0, 100.0]);
        for id in ["delta-encoding", "elias-gamma", "golomb-rice"] {
            assert_eq!(s(&r, id, &nums, "round_trip"), "true", "{id}");
        }
        assert_eq!(s(&r, "gray-code", &Input::default(), "one_bit_steps"), "true");
        assert_eq!(s(&r, "gray-code", &Input::default(), "decodes_back"), "true");
        assert_eq!(s(&r, "luhn", &Input::text("79927398713", ""), "valid"), "true");
        assert_eq!(s(&r, "luhn", &Input::text("79927398710", ""), "valid"), "false");
        assert_eq!(s(&r, "parity-bit", &Input::text("a", ""), "even_parity_bit"), "1");
        // Reed–Solomon: every pattern up to parity/2 errors decodes; more is reported, never wrong.
        for seed in 0..40u64 {
            let mut i = Input::text("Reed-Solomon codes repair damage", "").with("parity", 10.0).with("errors", (seed % 6) as f64);
            i.seed = seed;
            let o = run(r.get("reed-solomon").unwrap(), &i, 0).out.unwrap();
            if seed % 6 <= 5 {
                assert_eq!(o.get("decoded_ok").and_then(Json::as_bool), Some(true), "seed {seed}: {}", o.to_compact());
            }
        }
        let i = Input::text("x", "").with("parity", 4.0).with("errors", 4.0);
        assert_eq!(run(r.get("reed-solomon").unwrap(), &i, 0).out.unwrap().get("decoded_ok").and_then(Json::as_bool), Some(false));
        let _ = Tracer::quiet();
    }
}
