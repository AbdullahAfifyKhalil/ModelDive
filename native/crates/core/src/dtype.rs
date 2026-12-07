//! How plain (unquantised) numbers are stored, and turning them into f32.

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    F64,
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    F8E4M3FNUZ,
    F8E5M2FNUZ,
    F8E8M0,
    C64,
    C128,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl Storage {
    pub fn size(self) -> usize {
        use Storage::*;
        match self {
            C128 => 16,
            F64 | C64 | I64 | U64 => 8,
            F32 | I32 | U32 => 4,
            F16 | BF16 | I16 | U16 => 2,
            F8E4M3 | F8E5M2 | F8E4M3FNUZ | F8E5M2FNUZ | F8E8M0 | I8 | U8 | Bool => 1,
        }
    }

    /// The name shown to the user, the same as NumPy would use.
    pub fn name(self) -> &'static str {
        use Storage::*;
        match self {
            F64 => "float64",
            F32 => "float32",
            F16 => "float16",
            BF16 => "bfloat16",
            F8E4M3 => "float8_e4m3",
            F8E5M2 => "float8_e5m2",
            F8E4M3FNUZ => "float8_e4m3fnuz",
            F8E5M2FNUZ => "float8_e5m2fnuz",
            F8E8M0 => "float8_e8m0",
            C64 => "complex64",
            C128 => "complex128",
            I64 => "int64",
            I32 => "int32",
            I16 => "int16",
            I8 => "int8",
            U64 => "uint64",
            U32 => "uint32",
            U16 => "uint16",
            U8 => "uint8",
            Bool => "bool",
        }
    }

    pub fn from_name(name: &str) -> Option<Storage> {
        use Storage::*;
        Some(match name {
            "float64" => F64,
            "float32" => F32,
            "float16" => F16,
            "bfloat16" => BF16,
            "float8_e4m3" | "float8_e4m3fn" => F8E4M3,
            "float8_e5m2" => F8E5M2,
            "float8_e4m3fnuz" => F8E4M3FNUZ,
            "float8_e5m2fnuz" => F8E5M2FNUZ,
            "float8_e8m0" | "float8_e8m0fnu" => F8E8M0,
            "complex64" => C64,
            "complex128" => C128,
            "int64" => I64,
            "int32" => I32,
            "int16" => I16,
            "int8" => I8,
            "uint64" => U64,
            "uint32" => U32,
            "uint16" => U16,
            "uint8" => U8,
            "bool" => Bool,
            _ => return None,
        })
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            Storage::F64
                | Storage::F32
                | Storage::F16
                | Storage::BF16
                | Storage::F8E4M3
                | Storage::F8E5M2
                | Storage::F8E4M3FNUZ
                | Storage::F8E5M2FNUZ
                | Storage::F8E8M0
                | Storage::C64
                | Storage::C128
        )
    }

    /// Append the values in little-endian `bytes` to `out` as f32.
    pub fn decode(self, bytes: &[u8], out: &mut Vec<f32>) -> Result<()> {
        use Storage::*;
        let size = self.size();
        if !bytes.len().is_multiple_of(size) {
            return Err(Error::new("Tensor data is not a whole number of elements"));
        }
        out.reserve(bytes.len() / size);
        macro_rules! each {
            ($t:ty, $conv:expr) => {
                for chunk in bytes.chunks_exact(size) {
                    let v = <$t>::from_le_bytes(chunk.try_into().unwrap());
                    out.push($conv(v));
                }
            };
        }
        match self {
            F64 => each!(f64, |v: f64| v as f32),
            F32 => each!(f32, |v: f32| v),
            F16 => each!(u16, f16_to_f32),
            BF16 => each!(u16, bf16_to_f32),
            F8E4M3 => out.extend(bytes.iter().map(|&b| f8e4m3_to_f32(b))),
            F8E5M2 => out.extend(bytes.iter().map(|&b| f16_to_f32((b as u16) << 8))),
            F8E4M3FNUZ => out.extend(bytes.iter().map(|&b| f8e4m3fnuz_to_f32(b))),
            F8E5M2FNUZ => out.extend(bytes.iter().map(|&b| f8e5m2fnuz_to_f32(b))),
            F8E8M0 => out.extend(bytes.iter().map(|&b| f8e8m0_to_f32(b))),
            C64 => {
                // Interleaved [re: f32, im: f32]; scalar view decodes the real part.
                for chunk in bytes.chunks_exact(8) {
                    out.push(f32::from_le_bytes(chunk[0..4].try_into().unwrap()));
                }
            }
            C128 => {
                // Interleaved [re: f64, im: f64]; scalar view decodes the real part.
                for chunk in bytes.chunks_exact(16) {
                    out.push(f64::from_le_bytes(chunk[0..8].try_into().unwrap()) as f32);
                }
            }
            I64 => each!(i64, |v: i64| v as f32),
            I32 => each!(i32, |v: i32| v as f32),
            I16 => each!(i16, |v: i16| v as f32),
            I8 => out.extend(bytes.iter().map(|&b| b as i8 as f32)),
            U64 => each!(u64, |v: u64| v as f32),
            U32 => each!(u32, |v: u32| v as f32),
            U16 => each!(u16, |v: u16| v as f32),
            U8 => out.extend(bytes.iter().map(|&b| b as f32)),
            Bool => out.extend(bytes.iter().map(|&b| (b != 0) as u8 as f32)),
        }
        Ok(())
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    // Round to nearest, ties to even.
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1u32 << shift) - 1);
        let mut v = m >> shift;
        if rest > half || (rest == half && v & 1 == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && v & 1 == 1) {
        v += 1;
    }
    sign | v as u16
}

/// Decode `count` unsigned 2-bit integers packed 4 per byte LSB-first (ONNX UINT2).
pub fn decode_uint2_packed(raw: &[u8], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = raw.get(i / 4).copied().unwrap_or(0);
        let q = (b >> ((i % 4) * 2)) & 0x03;
        out.push(q as f32);
    }
    out
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x3FF) as u32;
    let out = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: renormalise.
            let shift = mantissa.leading_zeros() - 21;
            let m = (mantissa << shift) & 0x3FF;
            let e = 127 - 15 - shift + 1;
            sign | (e << 23) | (m << 13)
        }
        (0x1F, 0) => sign | 0x7F80_0000,
        (0x1F, _) => sign | 0x7FC0_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(out)
}

/// The OCP "fn" variant used by PyTorch: no infinities, one NaN pattern per sign.
#[inline]
pub fn f8e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((byte >> 3) & 0x0F) as i32;
    let mantissa = (byte & 0x07) as f32;
    if exponent == 0x0F && byte & 0x07 == 0x07 {
        return f32::NAN;
    }
    if exponent == 0 {
        sign * mantissa / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    }
}

/// IEEE FP8 E5M2: 1 sign, 5 exponent (bias 15), 2 mantissa (upper byte of IEEE binary16).
#[inline]
pub fn f8e5m2_to_f32(byte: u8) -> f32 {
    f16_to_f32((byte as u16) << 8)
}

/// IEEE/AMD FP8 E4M3FNUZ: bias 8, no infinities, no negative zero; 0x80 is NaN.
#[inline]
pub fn f8e4m3fnuz_to_f32(byte: u8) -> f32 {
    if byte == 0x80 {
        return f32::NAN;
    }
    if byte == 0 {
        return 0.0;
    }
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((byte >> 3) & 0x0F) as i32;
    let mantissa = (byte & 0x07) as f32;
    if exponent == 0 {
        sign * (mantissa / 8.0) * 2f32.powi(-7)
    } else {
        sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 8)
    }
}

/// IEEE/AMD FP8 E5M2FNUZ: bias 16, no infinities, no negative zero; 0x80 is NaN.
#[inline]
pub fn f8e5m2fnuz_to_f32(byte: u8) -> f32 {
    if byte == 0x80 {
        return f32::NAN;
    }
    if byte == 0 {
        return 0.0;
    }
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((byte >> 2) & 0x1F) as i32;
    let mantissa = (byte & 0x03) as f32;
    if exponent == 0 {
        sign * (mantissa / 4.0) * 2f32.powi(-15)
    } else {
        sign * (1.0 + mantissa / 4.0) * 2f32.powi(exponent - 16)
    }
}

/// OCP MX 8-bit unsigned scale exponent (E8M0FNU): 2^(e - 127) for 0..=254, NaN for 255.
#[inline]
pub fn f8e8m0_to_f32(byte: u8) -> f32 {
    match byte {
        0xFF => f32::NAN,
        0 => f32::from_bits(0x0040_0000), // 2^-127 (subnormal in f32)
        e => f32::from_bits((e as u32) << 23),
    }
}

/// OCP MX FP4 E2M1FN: 1 sign, 2 exponent (bias 1), 1 mantissa; no infinities or NaN.
#[inline]
pub fn f4e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    LUT[(nibble & 0x0F) as usize]
}

/// OCP MX FP6 E2M3FN: 1 sign, 2 exponent (bias 1), 3 mantissa; no infinities or NaN.
#[inline]
pub fn f6e2m3_to_f32(bits: u8) -> f32 {
    let b = bits & 0x3F;
    let sign = if b & 0x20 != 0 { -1.0 } else { 1.0 };
    let exponent = ((b >> 3) & 0x03) as i32;
    let mantissa = (b & 0x07) as f32;
    if exponent == 0 {
        sign * (mantissa * 0.125)
    } else {
        sign * (1.0 + mantissa * 0.125) * 2f32.powi(exponent - 1)
    }
}

/// OCP MX FP6 E3M2FN: 1 sign, 3 exponent (bias 3), 2 mantissa; no infinities or NaN.
#[inline]
pub fn f6e3m2_to_f32(bits: u8) -> f32 {
    let b = bits & 0x3F;
    let sign = if b & 0x20 != 0 { -1.0 } else { 1.0 };
    let exponent = ((b >> 2) & 0x07) as i32;
    let mantissa = (b & 0x03) as f32;
    if exponent == 0 {
        sign * (mantissa * 0.0625)
    } else {
        sign * (1.0 + mantissa * 0.25) * 2f32.powi(exponent - 3)
    }
}

/// Decode `count` packed 4-bit FP4 E2M1 elements (low nibble first) starting at `start_nibble`
/// within `bytes`.
pub fn decode_f4_packed(bytes: &[u8], start_nibble: usize, count: usize, out: &mut Vec<f32>) {
    let max_nibs = bytes.len().saturating_mul(2).saturating_sub(start_nibble);
    let n = count.min(max_nibs);
    out.reserve(n);
    for k in 0..n {
        let idx = start_nibble + k;
        let b = bytes[idx / 2];
        let nib = if idx & 1 == 0 { b & 0x0F } else { b >> 4 };
        out.push(f4e2m1_to_f32(nib));
    }
}

/// Decode `count` packed 6-bit FP6 elements (LSB-first bitstream, 4 values per 3 bytes) starting
/// at bit offset `start_bit` within `bytes`.
pub fn decode_f6_packed(bytes: &[u8], start_bit: usize, count: usize, e2m3: bool, out: &mut Vec<f32>) {
    let total_bits = bytes.len().saturating_mul(8);
    let max_vals = total_bits.saturating_sub(start_bit) / 6;
    let n = count.min(max_vals);
    out.reserve(n);
    for k in 0..n {
        let bit = start_bit + k * 6;
        let at = bit / 8;
        let sh = bit % 8;
        let lo = bytes[at] as u16;
        let hi = bytes.get(at + 1).copied().unwrap_or(0) as u16;
        let code = (((lo | (hi << 8)) >> sh) & 0x3F) as u8;
        out.push(if e2m3 { f6e2m3_to_f32(code) } else { f6e3m2_to_f32(code) });
    }
}

/// Decode `numel` packed 4-bit integer elements (low nibble first: even index in bits 0..4,
/// odd index in bits 4..8), signed two's complement (`[-8, 7]`) or unsigned (`[0, 15]`).
pub fn decode_int4_packed(bytes: &[u8], numel: usize, signed: bool) -> Vec<f32> {
    if bytes.len() != numel.div_ceil(2) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(numel);
    for i in 0..numel {
        let b = bytes[i / 2];
        let nib = if i & 1 == 0 { b & 0x0F } else { b >> 4 };
        let v = if signed { (((nib << 4) as i8) >> 4) as f32 } else { nib as f32 };
        out.push(v);
    }
    out
}

/// Decode `numel` packed signed 2-bit integer elements (LSB-first, 4 values per byte, `[-2, 1]`).
pub fn decode_int2_packed(bytes: &[u8], numel: usize) -> Vec<f32> {
    if bytes.len() != numel.div_ceil(4) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(numel);
    for i in 0..numel {
        let b = bytes[i / 4];
        let sh = (i % 4) * 2;
        let q = (b >> sh) & 0x03;
        out.push((((q << 6) as i8) >> 6) as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f8e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8e4m3_to_f32(0x7E), 448.0);
    }

    #[test]
    fn ocp_fp8_fp6_fp4_and_complex() {
        // F8_E4M3FNUZ: bias 8, 0x00 = +0, 0x80 = NaN, 0x01 = 2^-10, 0x40 = 1.0, 0x7F = 240.0, 0xFF = -240.0
        assert_eq!(f8e4m3fnuz_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert!(f8e4m3fnuz_to_f32(0x80).is_nan());
        assert_eq!(f8e4m3fnuz_to_f32(0x01), 2f32.powi(-10));
        assert_eq!(f8e4m3fnuz_to_f32(0x38), 0.5);
        assert_eq!(f8e4m3fnuz_to_f32(0x40), 1.0);
        assert_eq!(f8e4m3fnuz_to_f32(0x7F), 240.0);
        assert_eq!(f8e4m3fnuz_to_f32(0xFE), -224.0);
        assert_eq!(f8e4m3fnuz_to_f32(0xFF), -240.0);

        // F8_E5M2FNUZ: bias 16, 0x00 = +0, 0x80 = NaN, 0x01 = 2^-17, 0x40 = 1.0, 0x7F = 57344.0, 0xFF = -57344.0
        assert_eq!(f8e5m2fnuz_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert!(f8e5m2fnuz_to_f32(0x80).is_nan());
        assert_eq!(f8e5m2fnuz_to_f32(0x01), 2f32.powi(-17));
        assert_eq!(f8e5m2fnuz_to_f32(0x38), 0.25);
        assert_eq!(f8e5m2fnuz_to_f32(0x40), 1.0);
        assert_eq!(f8e5m2fnuz_to_f32(0x7F), 57344.0);
        assert_eq!(f8e5m2fnuz_to_f32(0xFE), -49152.0);
        assert_eq!(f8e5m2fnuz_to_f32(0xFF), -57344.0);

        // F8_E8M0: 2^(e - 127), 0xFF = NaN
        assert_eq!(f8e8m0_to_f32(0x00), 2f32.powi(-127));
        assert_eq!(f8e8m0_to_f32(0x01), 2f32.powi(-126));
        assert_eq!(f8e8m0_to_f32(0x7F), 1.0);
        assert_eq!(f8e8m0_to_f32(0x80), 2.0);
        assert_eq!(f8e8m0_to_f32(0xFE), 2f32.powi(127));
        assert!(f8e8m0_to_f32(0xFF).is_nan());

        // F4 E2M1FN: low nibble first
        let mut out = Vec::new();
        decode_f4_packed(&[0x21, 0x97], 0, 4, &mut out);
        assert_eq!(out, vec![0.5, 1.0, 6.0, -0.5]);
        out.clear();
        decode_f4_packed(&[0x21, 0x97], 1, 2, &mut out);
        assert_eq!(out, vec![1.0, 6.0]);

        // F6 E2M3FN & E3M2FN: 4 values in 3 bytes LSB-first
        assert_eq!(f6e2m3_to_f32(0), 0.0);
        assert_eq!(f6e2m3_to_f32(1), 0.125);
        assert_eq!(f6e2m3_to_f32(31), 7.5);
        assert_eq!(f6e2m3_to_f32(63), -7.5);
        assert_eq!(f6e3m2_to_f32(0), 0.0);
        assert_eq!(f6e3m2_to_f32(1), 0.0625);
        assert_eq!(f6e3m2_to_f32(31), 28.0);
        assert_eq!(f6e3m2_to_f32(63), -28.0);

        // Pack 4 codes [1, 8, 31, 63] into 24 bits LSB-first:
        let word: u32 = 1 | (8 << 6) | (31 << 12) | (63 << 18);
        let packed = [word as u8, (word >> 8) as u8, (word >> 16) as u8];
        out.clear();
        decode_f6_packed(&packed, 0, 4, true, &mut out);
        assert_eq!(out, vec![0.125, 1.0, 7.5, -7.5]);
        out.clear();
        decode_f6_packed(&packed, 6, 2, false, &mut out);
        assert_eq!(out, vec![0.5, 28.0]);

        // Complex64 / Complex128 storage decode (real parts)
        let mut c64 = Vec::new();
        c64.extend_from_slice(&1.5f32.to_le_bytes());
        c64.extend_from_slice(&2.5f32.to_le_bytes());
        c64.extend_from_slice(&(-3.0f32).to_le_bytes());
        c64.extend_from_slice(&4.0f32.to_le_bytes());
        out.clear();
        Storage::C64.decode(&c64, &mut out).unwrap();
        assert_eq!(out, vec![1.5, -3.0]);

        let mut c128 = Vec::new();
        c128.extend_from_slice(&(-2.25f64).to_le_bytes());
        c128.extend_from_slice(&9.5f64.to_le_bytes());
        out.clear();
        Storage::C128.decode(&c128, &mut out).unwrap();
        assert_eq!(out, vec![-2.25]);

        // Sub-byte integers (TFLite INT4, UINT4, INT2)
        assert_eq!(decode_int4_packed(&[0xF7, 0x08], 3, true), vec![7.0, -1.0, -8.0]);
        assert_eq!(decode_int4_packed(&[0xF7, 0x08], 3, false), vec![7.0, 15.0, 8.0]);
        // 0b11_10_01_00 -> [0, 1, -2, -1]
        assert_eq!(decode_int2_packed(&[0xE4], 4), vec![0.0, 1.0, -2.0, -1.0]);
    }
}
