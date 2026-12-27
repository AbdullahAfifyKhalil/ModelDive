//! Weight matrices kept in their stored precision, and multiplying by them.
//!
//! 16-bit weights stay 16-bit in memory (half the size of f32). They are widened to f32 a tile of
//! rows at a time, across all cores, just before use.

use modeldive_core::{bail, Result, Source};

pub enum Store {
    F32(Vec<f32>),
    /// Raw 16-bit patterns; `true` for bfloat16, `false` for IEEE half.
    Half(Vec<u16>, bool),
    /// 16-bit patterns read straight from the memory-mapped file.
    Mapped(modeldive_core::map::Mapped, bool),
    /// f32 values read straight from the memory-mapped file.
    Mapped32(modeldive_core::map::Mapped),
    /// llama.cpp blocks (Q4_K, Q8_0, ...), kept quantised and decoded a row at a time when used.
    Quant(Blocks, u32),
}

pub enum Blocks {
    Mapped(modeldive_core::map::Mapped),
    Owned(Vec<u8>),
}

impl Blocks {
    fn bytes(&self) -> &[u8] {
        match self {
            Blocks::Mapped(m) => m.bytes(),
            Blocks::Owned(v) => v,
        }
    }
}

/// The values of a matrix, wherever they are kept.
enum View<'a> {
    F32(&'a [f32]),
    Half(&'a [u16], bool),
    /// Blocks, type id, bytes per row.
    Quant(&'a [u8], u32, usize),
}

thread_local! {
    static EXACT_QUANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with quantised weights decoded to f32 before every product on this thread (no
/// 8-bit activation rounding): the arithmetic diffusers' GGUF loader does, at some speed cost
/// for short inputs.
pub fn with_exact_quant<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            EXACT_QUANT.with(|e| e.set(self.0));
        }
    }
    let _guard = Reset(EXACT_QUANT.with(|e| e.replace(true)));
    f()
}

fn quant_dot(type_id: u32) -> bool {
    crate::qdot::supported(type_id) && !EXACT_QUANT.with(|e| e.get())
}

/// Decode `n` quantised rows starting at row `r` into `out`.
fn decode_rows(data: &[u8], type_id: u32, row_bytes: usize, r: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32]) {
    scratch.clear();
    modeldive_core::readers::quant::decode(type_id, &data[r * row_bytes..(r + n) * row_bytes], scratch);
    out[..scratch.len()].copy_from_slice(scratch);
}

fn as_f32(bytes: &[u8]) -> Option<&[f32]> {
    // SAFETY: every pattern of four bytes is an f32; a file that is laid out unevenly is copied.
    let (head, middle, tail) = unsafe { bytes.align_to::<f32>() };
    (head.is_empty() && tail.is_empty() && cfg!(target_endian = "little")).then_some(middle)
}

/// Matrices of at least this many f32 values stay in their file; smaller ones are copied, so that
/// a small model never holds on to it.
const STAYS: u64 = 1 << 20;

fn as_u16(bytes: &[u8]) -> Option<&[u16]> {
    // Safetensors data is laid out on even byte offsets, so this holds for every real file.
    let (head, middle, tail) = unsafe { bytes.align_to::<u16>() };
    (head.is_empty() && tail.is_empty() && cfg!(target_endian = "little")).then_some(middle)
}

pub struct Linear {
    pub rows: usize,
    pub cols: usize,
    store: Store,
    pub bias: Option<Vec<f32>>,
    /// The tensor this matrix was loaded from (for activation taps such as importance matrices).
    pub tag: Option<std::sync::Arc<str>>,
    /// Lazily uploaded persistent GPU buffer (Metal resident weight cache, freed on Drop).
    gpu: std::sync::OnceLock<Option<crate::gpu::ResidentWeights>>,
}

/// An activation tap: called with (tensor name, input rows, token count) before every product
/// of a named matrix while installed (importance-matrix collection).
pub type Tap = dyn Fn(&str, &[f32], usize) + Send + Sync;

/// A low-rank update on top of a matrix at inference: `y += scale · B · (A · x)`, with `a` as
/// `[r, cols]` and `b` as `[rows, r]` (PEFT's lora_A / lora_B).
#[derive(Debug, Clone)]
pub struct LoraDelta {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub r: usize,
    pub scale: f32,
}

impl LoraDelta {
    fn apply(&self, x: &[f32], tokens: usize, cols: usize, rows: usize, y: &mut [f32]) {
        let r = self.r;
        if self.a.len() != r * cols || self.b.len() != rows * r {
            return;
        }
        let mut mid = vec![0f32; tokens * r];
        modeldive_analysis::linalg::sgemm(false, true, tokens, r, cols, 1.0, x, &self.a, 0.0, &mut mid);
        modeldive_analysis::linalg::sgemm(false, true, tokens, rows, r, self.scale, &mid, &self.b, 1.0, y);
    }
}

static LORA_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
type Adapters = std::collections::HashMap<usize, std::sync::Arc<LoraDelta>>;
static LORA: std::sync::RwLock<Option<std::sync::Arc<Adapters>>> = std::sync::RwLock::new(None);

/// Installs (or with None removes) the process-wide hot-swapped adapters, keyed by
/// `Linear::key`. Takes effect on the next product; no model reload.
pub fn set_adapters(map: Option<Adapters>) {
    let on = map.as_ref().is_some_and(|m| !m.is_empty());
    *LORA.write().unwrap_or_else(|e| e.into_inner()) = map.map(std::sync::Arc::new);
    LORA_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The installed adapters (to restore them after a temporary swap).
pub fn adapters() -> Option<Adapters> {
    LORA.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|m| (**m).clone())
}

static TAP_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TAP: std::sync::RwLock<Option<std::sync::Arc<Tap>>> = std::sync::RwLock::new(None);

/// Installs a tap until dropped (one at a time, process-wide).
pub struct TapGuard;

impl TapGuard {
    pub fn install(tap: std::sync::Arc<Tap>) -> TapGuard {
        *TAP.write().unwrap_or_else(|e| e.into_inner()) = Some(tap);
        TAP_ON.store(true, std::sync::atomic::Ordering::SeqCst);
        TapGuard
    }
}

impl Drop for TapGuard {
    fn drop(&mut self) {
        TAP_ON.store(false, std::sync::atomic::Ordering::SeqCst);
        *TAP.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

const TILE: usize = 128;

/// Bytes of 16-bit weights that may still be widened to owned f32 as they load (0 = keep them
/// 16-bit / mapped). A loader that knows it has the memory (Stable Diffusion's UNet) sets it
/// around its load; every widened matrix takes its f32 size from it.
static WIDEN_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set the widening budget; returns the previous one (restore it after the load).
pub fn set_widen_budget(bytes: u64) -> u64 {
    WIDEN_BUDGET.swap(bytes, std::sync::atomic::Ordering::SeqCst)
}

pub fn widen_budget() -> u64 {
    WIDEN_BUDGET.load(std::sync::atomic::Ordering::SeqCst)
}

fn take_widen(bytes: u64) -> bool {
    use std::sync::atomic::Ordering;
    WIDEN_BUDGET.try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(bytes)).is_ok()
}

/// 16-bit patterns to owned f32, in parallel (reading a mapped file this way also pages it in
/// on every core at once).
fn widen_owned(half: &[u16], bf16: bool) -> Vec<f32> {
    let mut out = vec![0f32; half.len()];
    let chunk = 1 << 16;
    let dst = SharedOut(out.as_mut_ptr());
    crate::pool::run(half.len().div_ceil(chunk), |b| {
        let dst = &dst;
        let (a, e) = (b * chunk, ((b + 1) * chunk).min(half.len()));
        // Each task writes its own chunk.
        let o = unsafe { std::slice::from_raw_parts_mut(dst.0.add(a), e - a) };
        widen(&half[a..e], bf16, o);
    });
    out
}
/// Up to this many tokens, weights are read straight from their stored form (no widening pass):
/// one token at a time is limited by how fast memory can be read, and this reads the least.
const FUSED_TOKENS: usize = 4;

#[inline]
pub(crate) fn dot_f32(x: &[f32], w: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_f32_neon(x, w);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let n = x.len().min(w.len());
        return unsafe { dot_f32_avx2_ptr(x.as_ptr(), w.as_ptr(), n) };
    }
    #[allow(unreachable_code)]
    dot_f32_plain(x, w)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len().min(w.len());
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i + 16 <= n {
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(wp.add(i)));
        a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), vld1q_f32(wp.add(i + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), vld1q_f32(wp.add(i + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), vld1q_f32(wp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(wp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        sum += *xp.add(i) * *wp.add(i);
        i += 1;
    }
    sum
}

#[inline]
#[allow(dead_code)]
fn dot_f32_plain(x: &[f32], w: &[f32]) -> f32 {
    let n = x.len().min(w.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * w[c * 8 + l];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..n {
        sum += x[k] * w[k];
    }
    sum
}

/// IEEE half to f32: fast path for finite normal/subnormal values and exact IEEE handling for
/// Inf/NaN (exponent `0x1F`).
#[inline(always)]
fn half_fast(h: u16) -> f32 {
    if (h & 0x7C00) == 0x7C00 {
        let sign = ((h & 0x8000) as u32) << 16;
        let frac = ((h & 0x03FF) as u32) << 13;
        return f32::from_bits(sign | 0x7F80_0000 | frac);
    }
    let magnitude = f32::from_bits(((h & 0x7FFF) as u32) << 13) * f32::from_bits(0x7780_0000); // × 2^112
    f32::from_bits(magnitude.to_bits() | (((h & 0x8000) as u32) << 16))
}

#[inline]
fn dot_f16(x: &[f32], w: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_f16_neon(x, w);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        return unsafe { dot_f16_avx2(x, w) };
    }
    #[allow(unreachable_code)]
    dot_f16_plain(x, w)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16x4_to_f32x4_neon(w4: std::arch::aarch64::uint16x4_t) -> std::arch::aarch64::float32x4_t {
    let out: std::arch::aarch64::float32x4_t;
    // Every aarch64 CPU converts half to single in one instruction; its intrinsic
    // (`vcvt_f32_f16`) is not in every toolchain we build with.
    std::arch::asm!("fcvtl {o:v}.4s, {i:v}.4h", o = out(vreg) out, i = in(vreg) w4, options(pure, nomem, nostack, preserves_flags));
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f16_neon(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len().min(w.len());
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i + 16 <= n {
        let w0 = vld1q_u16(wp.add(i));
        let w1 = vld1q_u16(wp.add(i + 8));
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), f16x4_to_f32x4_neon(vget_low_u16(w0)));
        a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), f16x4_to_f32x4_neon(vget_high_u16(w0)));
        a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), f16x4_to_f32x4_neon(vget_low_u16(w1)));
        a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), f16x4_to_f32x4_neon(vget_high_u16(w1)));
        i += 16;
    }
    while i + 4 <= n {
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), f16x4_to_f32x4_neon(vld1_u16(wp.add(i))));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        sum += *xp.add(i) * half_fast(*wp.add(i));
        i += 1;
    }
    sum
}

#[inline]
#[allow(dead_code)]
fn dot_f16_plain(x: &[f32], w: &[u16]) -> f32 {
    let n = x.len().min(w.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * half_fast(w[c * 8 + l]);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..n {
        sum += x[k] * half_fast(w[k]);
    }
    sum
}

#[inline]
fn dot_bf16(x: &[f32], w: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_bf16_neon(x, w);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { dot_bf16_avx2(x, w) };
    }
    #[allow(unreachable_code)]
    dot_bf16_plain(x, w)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_bf16_neon(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len().min(w.len());
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i + 16 <= n {
        // bfloat16 is the top half of an f32: widening with a 16-bit shift gives the f32 exactly.
        let w0 = vld1q_u16(wp.add(i));
        let w1 = vld1q_u16(wp.add(i + 8));
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w0))));
        a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w0)));
        a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w1))));
        a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w1)));
        i += 16;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        sum += *xp.add(i) * f32::from_bits((*wp.add(i) as u32) << 16);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, shuf);
    let shuf = _mm_movehl_ps(shuf, s);
    _mm_cvtss_f32(_mm_add_ss(s, shuf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2_ptr(ap: *const f32, bp: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), a1);
        i += 16;
    }
    if i + 8 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(a0, a1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let w1 = _mm_loadu_si128(wp.add(i + 8) as *const __m128i);
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(w0)));
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(w1)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), f0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), f1, a1);
        i += 16;
    }
    if i + 8 <= n {
        let w0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(w0)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), f0, a0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(a0, a1));
    while i < n {
        sum += *xp.add(i) * f32::from_bits((*wp.add(i) as u32) << 16);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let w1 = _mm_loadu_si128(wp.add(i + 8) as *const __m128i);
        let f0 = _mm256_cvtph_ps(w0);
        let f1 = _mm256_cvtph_ps(w1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), f0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), f1, a1);
        i += 16;
    }
    if i + 8 <= n {
        let w0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let f0 = _mm256_cvtph_ps(w0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), f0, a0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(a0, a1));
    while i < n {
        sum += *xp.add(i) * half_fast(*wp.add(i));
        i += 1;
    }
    sum
}

#[inline]
#[allow(dead_code)]
fn dot_bf16_plain(x: &[f32], w: &[u16]) -> f32 {
    let n = x.len().min(w.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * f32::from_bits((w[c * 8 + l] as u32) << 16);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..n {
        sum += x[k] * f32::from_bits((w[k] as u32) << 16);
    }
    sum
}

/// Cache-blocked AVX2+FMA 4×3 register-tiled SGEMM computing `out[m×n] = x[m×k] · w[n×k]ᵀ`.
/// Uses 12 accumulator YMMs + 3 B-row YMMs + 1 A-row YMM = 16 / 16 YMM registers (zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_avx2(x: &[f32], m: usize, w: &[f32], n: usize, k: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const MC: usize = 64;
    const NC: usize = 60;
    const KC: usize = 256;

    out[..m * n].fill(0.0);
    let (xp, wp, op) = (x.as_ptr(), w.as_ptr(), out.as_mut_ptr());

    let mut k0 = 0;
    while k0 < k {
        let ke = (k0 + KC).min(k);
        let klen = ke - k0;
        let kvec = klen & !7;
        let mut j0 = 0;
        while j0 < n {
            let je = (j0 + NC).min(n);
            let mut i0 = 0;
            while i0 < m {
                let ie = (i0 + MC).min(m);
                let mut i = i0;
                while i + 4 <= ie {
                    let a0 = xp.add(i * k + k0);
                    let a1 = xp.add((i + 1) * k + k0);
                    let a2 = xp.add((i + 2) * k + k0);
                    let a3 = xp.add((i + 3) * k + k0);
                    let mut j = j0;
                    while j + 3 <= je {
                        let b0 = wp.add(j * k + k0);
                        let b1 = wp.add((j + 1) * k + k0);
                        let b2 = wp.add((j + 2) * k + k0);

                        let (mut c00, mut c01, mut c02) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                        let (mut c10, mut c11, mut c12) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                        let (mut c20, mut c21, mut c22) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                        let (mut c30, mut c31, mut c32) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());

                        let mut p = 0;
                        while p < kvec {
                            let vb0 = _mm256_loadu_ps(b0.add(p));
                            let vb1 = _mm256_loadu_ps(b1.add(p));
                            let vb2 = _mm256_loadu_ps(b2.add(p));

                            let va0 = _mm256_loadu_ps(a0.add(p));
                            c00 = _mm256_fmadd_ps(va0, vb0, c00);
                            c01 = _mm256_fmadd_ps(va0, vb1, c01);
                            c02 = _mm256_fmadd_ps(va0, vb2, c02);

                            let va1 = _mm256_loadu_ps(a1.add(p));
                            c10 = _mm256_fmadd_ps(va1, vb0, c10);
                            c11 = _mm256_fmadd_ps(va1, vb1, c11);
                            c12 = _mm256_fmadd_ps(va1, vb2, c12);

                            let va2 = _mm256_loadu_ps(a2.add(p));
                            c20 = _mm256_fmadd_ps(va2, vb0, c20);
                            c21 = _mm256_fmadd_ps(va2, vb1, c21);
                            c22 = _mm256_fmadd_ps(va2, vb2, c22);

                            let va3 = _mm256_loadu_ps(a3.add(p));
                            c30 = _mm256_fmadd_ps(va3, vb0, c30);
                            c31 = _mm256_fmadd_ps(va3, vb1, c31);
                            c32 = _mm256_fmadd_ps(va3, vb2, c32);

                            p += 8;
                        }

                        let r0 = op.add(i * n + j);
                        let r1 = op.add((i + 1) * n + j);
                        let r2 = op.add((i + 2) * n + j);
                        let r3 = op.add((i + 3) * n + j);
                        *r0 += hsum256_ps(c00);
                        *r0.add(1) += hsum256_ps(c01);
                        *r0.add(2) += hsum256_ps(c02);
                        *r1 += hsum256_ps(c10);
                        *r1.add(1) += hsum256_ps(c11);
                        *r1.add(2) += hsum256_ps(c12);
                        *r2 += hsum256_ps(c20);
                        *r2.add(1) += hsum256_ps(c21);
                        *r2.add(2) += hsum256_ps(c22);
                        *r3 += hsum256_ps(c30);
                        *r3.add(1) += hsum256_ps(c31);
                        *r3.add(2) += hsum256_ps(c32);

                        while p < klen {
                            let sa0 = *a0.add(p);
                            let sa1 = *a1.add(p);
                            let sa2 = *a2.add(p);
                            let sa3 = *a3.add(p);
                            let sb0 = *b0.add(p);
                            let sb1 = *b1.add(p);
                            let sb2 = *b2.add(p);
                            *r0 += sa0 * sb0;
                            *r0.add(1) += sa0 * sb1;
                            *r0.add(2) += sa0 * sb2;
                            *r1 += sa1 * sb0;
                            *r1.add(1) += sa1 * sb1;
                            *r1.add(2) += sa1 * sb2;
                            *r2 += sa2 * sb0;
                            *r2.add(1) += sa2 * sb1;
                            *r2.add(2) += sa2 * sb2;
                            *r3 += sa3 * sb0;
                            *r3.add(1) += sa3 * sb1;
                            *r3.add(2) += sa3 * sb2;
                            p += 1;
                        }
                        j += 3;
                    }
                    while j < je {
                        let bj = wp.add(j * k + k0);
                        *op.add(i * n + j) += dot_f32_avx2_ptr(a0, bj, klen);
                        *op.add((i + 1) * n + j) += dot_f32_avx2_ptr(a1, bj, klen);
                        *op.add((i + 2) * n + j) += dot_f32_avx2_ptr(a2, bj, klen);
                        *op.add((i + 3) * n + j) += dot_f32_avx2_ptr(a3, bj, klen);
                        j += 1;
                    }
                    i += 4;
                }
                while i < ie {
                    let ai = xp.add(i * k + k0);
                    for j in j0..je {
                        let bj = wp.add(j * k + k0);
                        *op.add(i * n + j) += dot_f32_avx2_ptr(ai, bj, klen);
                    }
                    i += 1;
                }
                i0 = ie;
            }
            j0 = je;
        }
        k0 = ke;
    }
}

/// Cache-blocked CPU SGEMM fallback computing `out[m×n] = x[m×k] · w[n×k]ᵀ` (uses NEON on aarch64).
fn sgemm_nt_blocked_scalar(x: &[f32], m: usize, w: &[f32], n: usize, k: usize, out: &mut [f32]) {
    const MC: usize = 32;
    const NC: usize = 32;
    const KC: usize = 128;

    out[..m * n].fill(0.0);
    let mut k0 = 0;
    while k0 < k {
        let ke = (k0 + KC).min(k);
        let mut j0 = 0;
        while j0 < n {
            let je = (j0 + NC).min(n);
            let mut i0 = 0;
            while i0 < m {
                let ie = (i0 + MC).min(m);
                for i in i0..ie {
                    let xt = &x[i * k + k0..i * k + ke];
                    let out_row = &mut out[i * n..i * n + je];
                    for j in j0..je {
                        out_row[j] += dot_f32(xt, &w[j * k + k0..j * k + ke]);
                    }
                }
                i0 = ie;
            }
            j0 = je;
        }
        k0 = ke;
    }
}

/// A pointer that tasks write disjoint parts of.
struct SharedOut(*mut f32);
unsafe impl Sync for SharedOut {}

pub fn threads() -> usize {
    crate::pool::threads()
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32,
        ldc: i32,
    );
}

/// CPU-only tile product `out[t][r] = Σ_k x[t][k] · w[r][k]` for a tile of `rows` weight rows.
/// Deliberately never calls `gpu::sgemm_nt` so parallel worker threads never contend on a global
/// GPU mutex or stall on per-tile `waitUntilCompleted` barriers.
fn tile_product_cpu(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let x_req = tokens.checked_mul(cols).expect("tile_product x dimensions overflow");
    let w_req = rows.checked_mul(cols).expect("tile_product w dimensions overflow");
    let o_req = tokens.checked_mul(rows).expect("tile_product out dimensions overflow");
    assert!(x.len() >= x_req && w.len() >= w_req && out.len() >= o_req);
    if tokens == 0 || rows == 0 {
        return;
    }
    if cols == 0 {
        out[..o_req].fill(0.0);
        return;
    }
    #[cfg(target_os = "macos")]
    if tokens <= i32::MAX as usize && rows <= i32::MAX as usize && cols <= i32::MAX as usize {
        unsafe {
            // Row-major: x is tokens × cols, w is rows × cols, out is tokens × rows.
            cblas_sgemm(101, 111, 112, tokens as i32, rows as i32, cols as i32, 1.0, x.as_ptr(), cols as i32, w.as_ptr(), cols as i32, 0.0, out.as_mut_ptr(), rows as i32);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            sgemm_nt_avx2(x, tokens, w, rows, cols, out);
        }
        return;
    }
    sgemm_nt_blocked_scalar(x, tokens, w, rows, cols, out);
}

/// Full-layer product `out[t][r] = Σ_k x[t][k] · w[r][k]`: tries GPU/BLAS once on one thread,
/// falling back to CPU BLAS/SIMD.
fn tile_product(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let x_req = tokens.checked_mul(cols).expect("tile_product x dimensions overflow");
    let w_req = rows.checked_mul(cols).expect("tile_product w dimensions overflow");
    let o_req = tokens.checked_mul(rows).expect("tile_product out dimensions overflow");
    assert!(x.len() >= x_req && w.len() >= w_req && out.len() >= o_req);
    if tokens == 0 || rows == 0 {
        return;
    }
    if cols == 0 {
        out[..o_req].fill(0.0);
        return;
    }
    if crate::gpu::sgemm_nt(tokens, rows, cols, x, w, out) {
        return;
    }
    #[cfg(not(target_os = "macos"))]
    {
        modeldive_analysis::linalg::sgemm(false, true, tokens, rows, cols, 1.0, x, w, 0.0, out);
    }
    #[cfg(target_os = "macos")]
    tile_product_cpu(x, tokens, w, rows, cols, out);
}

impl Linear {
    fn view(&self) -> View<'_> {
        match &self.store {
            Store::F32(v) => View::F32(v),
            Store::Half(v, bf) => View::Half(v, *bf),
            Store::Mapped32(m) => View::F32(as_f32(m.bytes()).expect("aligned when mapped")),
            Store::Mapped(m, bf) => View::Half(as_u16(m.bytes()).expect("aligned when mapped"), *bf),
            Store::Quant(b, t) => View::Quant(b.bytes(), *t, self.row_bytes(*t)),
        }
    }

    fn row_bytes(&self, type_id: u32) -> usize {
        let (per, bytes) = modeldive_core::readers::quant::block_layout(type_id).expect("quantised type");
        self.cols / per * bytes
    }

    /// Quantised blocks of rows `first..first + rows`, when the source keeps them that way.
    fn try_quant(source: &dyn Source, name: &str, first: u64, rows: u64, cols: u64) -> Option<Store> {
        let (type_id, whole) = source.quantized(name)?;
        let (per, bytes) = modeldive_core::readers::quant::block_layout(type_id)?;
        if !cols.is_multiple_of(per as u64) {
            return None;
        }
        let row_bytes = usize::try_from((cols / per as u64).checked_mul(bytes as u64)?).ok()?;
        let first_bytes = usize::try_from(first).ok()?.checked_mul(row_bytes)?;
        let offset = whole.offset.checked_add(first_bytes)?;
        let len = usize::try_from(rows).ok()?.checked_mul(row_bytes)?;
        let end = offset.checked_add(len)?;
        let whole_end = whole.offset.checked_add(whole.len)?;
        (end <= whole_end).then(|| Store::Quant(Blocks::Mapped(modeldive_core::map::Mapped { mapping: whole.mapping, offset, len }), type_id))
    }

    /// 16-bit weights mapped from the file, when the format allows it.
    fn try_map(source: &dyn Source, name: &str, start: u64, count: u64, bf16: bool) -> Option<Store> {
        if std::env::var_os("MODELDIVE_NO_MAP").is_some() {
            return None;
        }
        let whole = source.mapped(name)?;
        let start_bytes = usize::try_from(start.checked_mul(2)?).ok()?;
        let offset = whole.offset.checked_add(start_bytes)?;
        let len = usize::try_from(count.checked_mul(2)?).ok()?;
        let end = offset.checked_add(len)?;
        let whole_end = whole.offset.checked_add(whole.len)?;
        if end > whole_end {
            return None;
        }
        let part = modeldive_core::map::Mapped { mapping: whole.mapping, offset, len };
        as_u16(part.bytes())?;
        Some(Store::Mapped(part, bf16))
    }

    /// f32 values: read straight from the file when they are many and lie there as they are, so
    /// that a model opened again with one weight changed shares all the others. Windows does not
    /// let a file be replaced while it is mapped, so there they are always copied.
    fn full(source: &dyn Source, name: &str, start: u64, count: u64) -> Result<Store> {
        let info = source.info(name)?;
        if cfg!(unix) && count >= STAYS && info.dtype == "float32" && std::env::var_os("MODELDIVE_NO_MAP").is_none() {
            if let Some(whole) = source.mapped(name).filter(|m| m.len as u64 == info.numel() * 4 && start + count <= info.numel()) {
                let part = modeldive_core::map::Mapped { mapping: whole.mapping, offset: whole.offset + start as usize * 4, len: count as usize * 4 };
                if as_f32(part.bytes()).is_some() {
                    return Ok(Store::Mapped32(part));
                }
            }
        }
        Ok(Store::F32(source.read_range(name, start, count)?))
    }

    /// The tensor `name` from a model, as a weight matrix (rows = outputs).
    pub fn load(source: &dyn Source, name: &str, bias: Option<&str>) -> Result<Linear> {
        let info = source.info(name)?;
        let (rows, cols) = info.matrix_shape();
        let store = match info.dtype.as_str() {
            _ if source.quantized(name).is_some() && Linear::try_quant(source, name, 0, rows, cols).is_some() => Linear::try_quant(source, name, 0, rows, cols).unwrap(),
            "bfloat16" | "float16" => match Linear::try_map(source, name, 0, rows * cols, info.dtype == "bfloat16") {
                Some(Store::Mapped(m, bf)) if take_widen(rows * cols * 4) => match as_u16(m.bytes()) {
                    Some(h) => Store::F32(widen_owned(h, bf)),
                    None => Store::Mapped(m, bf),
                },
                Some(store) => store,
                None if take_widen(rows * cols * 4) => {
                    let bytes = source.read_bytes(name, 0, rows * cols)?;
                    let half: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    Store::F32(widen_owned(&half, info.dtype == "bfloat16"))
                }
                None => {
                    let bytes = source.read_bytes(name, 0, rows * cols)?;
                    let half = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    Store::Half(half, info.dtype == "bfloat16")
                }
            },
            _ => Linear::full(source, name, 0, rows * cols)?,
        };
        let bias = match bias {
            Some(b) if source.info(b).is_ok() => Some(source.read_range(b, 0, rows)?),
            _ => None,
        };
        Ok(Linear { rows: rows as usize, cols: cols as usize, store, bias, tag: Some(name.into()), gpu: std::sync::OnceLock::new() })
    }

    fn forward_fused(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let (rows, cols) = (self.rows, self.cols);
        let mut y = vec![0f32; tokens * rows];
        let block = 64;
        let blocks = rows.div_ceil(block);
        let mut transposed = vec![0f32; rows * tokens];
        let out = SharedOut(transposed.as_mut_ptr());
        let quant_x: Vec<crate::qdot::QuantX> = match self.view() {
            View::Quant(_, t, _) if quant_dot(t) => (0..tokens).map(|t| crate::qdot::QuantX::new(&x[t * cols..(t + 1) * cols])).collect(),
            _ => Vec::new(),
        };
        let quant_x = &quant_x;
        crate::pool::run(blocks, |b| {
            let out = &out;
            let first = b * block;
            let view = self.view();
            let mut half_row = vec![0f32; if matches!(view, View::Half(_, false) | View::Quant(..)) { cols } else { 0 }];
            let mut scratch = Vec::new();
            for r in first..(first + block).min(rows) {
                for t in 0..tokens {
                    let xt = &x[t * cols..(t + 1) * cols];
                    let value = match &view {
                        View::F32(v) => dot_f32(xt, &v[r * cols..(r + 1) * cols]),
                        View::Half(v, true) => dot_bf16(xt, &v[r * cols..(r + 1) * cols]),
                        View::Half(v, false) => dot_f16(xt, &v[r * cols..(r + 1) * cols]),
                        View::Quant(data, type_id, row_bytes) if !quant_x.is_empty() => {
                            crate::qdot::dot(*type_id, &data[r * row_bytes..(r + 1) * row_bytes], &quant_x[t]).unwrap()
                        }
                        View::Quant(data, type_id, row_bytes) => {
                            if t == 0 {
                                decode_rows(data, *type_id, *row_bytes, r, 1, &mut scratch, &mut half_row);
                            }
                            dot_f32(xt, &half_row)
                        }
                    };
                    // Each (r, t) slot is written by exactly one task.
                    unsafe { *out.0.add(r * tokens + t) = value };
                }
            }
        });
        for r in 0..rows {
            for t in 0..tokens {
                y[t * rows + r] = transposed[r * tokens + t];
            }
        }
        if let Some(b) = &self.bias {
            for t in 0..tokens {
                for (v, bb) in y[t * rows..(t + 1) * rows].iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        y
    }

    /// One matrix of a tensor that stacks several (experts × rows × cols), or the whole tensor if
    /// `part` is None. With `transposed`, the stored matrix is (inputs × outputs) and is turned round.
    pub fn load_part(source: &dyn Source, name: &str, part: Option<u64>, transposed: bool) -> Result<Linear> {
        let info = source.info(name)?;
        let (rows, cols) = match (part, info.shape.len()) {
            (Some(_), n) if n >= 3 => (info.shape[n - 2], info.shape[n - 1]),
            _ => info.matrix_shape(),
        };
        let tag: Option<std::sync::Arc<str>> = Some(match part {
            Some(e) => std::sync::Arc::from(format!("{name}#{e}")),
            None => std::sync::Arc::from(name),
        });
        let start = part.unwrap_or(0) * rows * cols;
        let half = matches!(info.dtype.as_str(), "bfloat16" | "float16");
        if !transposed {
            if let Some(store) = Linear::try_quant(source, name, part.unwrap_or(0) * rows, rows, cols) {
                return Ok(Linear { rows: rows as usize, cols: cols as usize, store, bias: None, tag, gpu: std::sync::OnceLock::new() });
            }
        }
        let mapped = if half && !transposed { Linear::try_map(source, name, start, rows * cols, info.dtype == "bfloat16") } else { None };
        let mut store = if let Some(m) = mapped {
            m
        } else if half {
            let bytes = source.read_bytes(name, start, rows * cols)?;
            Store::Half(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), info.dtype == "bfloat16")
        } else if transposed {
            Store::F32(source.read_range(name, start, rows * cols)?)
        } else {
            Linear::full(source, name, start, rows * cols)?
        };
        let (rows, cols) = (rows as usize, cols as usize);
        if !transposed {
            return Ok(Linear { rows, cols, store, bias: None, tag, gpu: std::sync::OnceLock::new() });
        }
        fn turn<T: Copy + Default>(v: &[T], rows: usize, cols: usize) -> Vec<T> {
            let mut out = vec![T::default(); v.len()];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = v[r * cols + c];
                }
            }
            out
        }
        store = match store {
            Store::F32(v) => Store::F32(turn(&v, rows, cols)),
            Store::Half(v, bf) => Store::Half(turn(&v, rows, cols), bf),
            Store::Mapped(..) | Store::Mapped32(_) | Store::Quant(..) => unreachable!("transposed weights are copied"),
        };
        Ok(Linear { rows: cols, cols: rows, store, bias: None, tag, gpu: std::sync::OnceLock::new() })
    }

    /// A new matrix made of the given (start, length) row ranges, in order.
    pub fn select_rows(&self, ranges: &[(usize, usize)]) -> Linear {
        let cols = self.cols;
        let rows: usize = ranges.iter().map(|r| r.1).sum();
        // One unbroken run of a mapped matrix stays mapped; anything else is copied.
        let contiguous = ranges.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0);
        let store = match (&self.store, contiguous && !ranges.is_empty()) {
            (Store::Mapped(m, bf), true) => {
                let offset = m.offset + ranges[0].0 * cols * 2;
                Store::Mapped(modeldive_core::map::Mapped { mapping: m.mapping.clone(), offset, len: rows * cols * 2 }, *bf)
            }
            (Store::Mapped32(m), true) => {
                let offset = m.offset + ranges[0].0 * cols * 4;
                Store::Mapped32(modeldive_core::map::Mapped { mapping: m.mapping.clone(), offset, len: rows * cols * 4 })
            }
            (Store::Quant(b, t), _) => {
                let rb = self.row_bytes(*t);
                let data = b.bytes();
                if contiguous && !ranges.is_empty() {
                    if let Blocks::Mapped(m) = b {
                        let offset = m.offset + ranges[0].0 * rb;
                        return Linear { rows, cols, store: Store::Quant(Blocks::Mapped(modeldive_core::map::Mapped { mapping: m.mapping.clone(), offset, len: rows * rb }), *t), bias: self.bias.as_ref().map(|bb| ranges.iter().flat_map(|&(s, n)| bb[s..s + n].iter().copied()).collect()), tag: self.tag.clone(), gpu: std::sync::OnceLock::new() };
                    }
                }
                Store::Quant(Blocks::Owned(ranges.iter().flat_map(|&(s, n)| data[s * rb..(s + n) * rb].iter().copied()).collect()), *t)
            }
            _ => match self.view() {
                View::F32(v) => Store::F32(ranges.iter().flat_map(|&(s, n)| v[s * cols..(s + n) * cols].iter().copied()).collect()),
                View::Half(v, bf) => Store::Half(ranges.iter().flat_map(|&(s, n)| v[s * cols..(s + n) * cols].iter().copied()).collect(), bf),
                View::Quant(..) => unreachable!(),
            },
        };
        let bias = self.bias.as_ref().map(|b| ranges.iter().flat_map(|&(s, n)| b[s..s + n].iter().copied()).collect());
        Linear { rows, cols, store, bias, tag: self.tag.clone(), gpu: std::sync::OnceLock::new() }
    }

    pub fn with_bias(mut self, bias: Option<Vec<f32>>) -> Linear {
        self.bias = bias;
        self
    }

    /// Replace the matrix by `data` (rows × cols, f32), keeping bias and tag (sequential
    /// quantisation feeds later layers the dequantised earlier ones).
    pub fn set_f32(&mut self, data: Vec<f32>) {
        assert_eq!(data.len(), self.rows * self.cols);
        self.store = Store::F32(data);
        // The uploaded copy holds the old values: forget it, the next product uploads again.
        self.gpu = std::sync::OnceLock::new();
    }

    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>) -> Linear {
        let expected = rows.checked_mul(cols).expect("Linear dimensions overflow");
        assert_eq!(data.len(), expected, "Linear::from_f32 data length {} does not match {} × {}", data.len(), rows, cols);
        Linear { rows, cols, store: Store::F32(data), bias: None, tag: None, gpu: std::sync::OnceLock::new() }
    }

    /// A matrix from its stored bytes (little-endian floats, or the blocks of ggml type `type_id`).
    #[doc(hidden)]
    pub fn from_stored(rows: usize, cols: usize, bytes: Vec<u8>, kind: crate::gpu::WeightKind, type_id: Option<u32>) -> Linear {
        use crate::gpu::WeightKind as K;
        assert_eq!(kind.row_bytes(cols).map(|b| b * rows), Some(bytes.len()));
        let half = |bf| Store::Half(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), bf);
        let store = match kind {
            K::F32 => Store::F32(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            K::F16 => half(false),
            K::BF16 => half(true),
            _ => Store::Quant(Blocks::Owned(bytes), type_id.expect("quantised kinds have a type")),
        };
        Linear { rows, cols, store, bias: None, tag: None, gpu: std::sync::OnceLock::new() }
    }

    /// Bytes held in memory (mapped weights count nothing until read).
    pub fn resident(&self) -> usize {
        match &self.store {
            Store::Mapped(..) | Store::Mapped32(_) | Store::Quant(Blocks::Mapped(_), _) => 0,
            _ => self.bytes(),
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.store {
            Store::F32(v) => v.len() * 4,
            Store::Half(v, _) => v.len() * 2,
            Store::Mapped(m, _) | Store::Mapped32(m) => m.len,
            Store::Quant(b, _) => b.bytes().len(),
        }
    }

    /// `Wᵀu` for the input columns `cols` (None = every column): how much each input column of
    /// this matrix moves its output along `u` (direct logit attribution of heads and neurons).
    /// 16-bit and f32 weights read only the chosen columns; quantised ones decode every row.
    pub fn transpose_dot(&self, u: &[f32], cols: Option<&[usize]>) -> Vec<f32> {
        let n = self.cols;
        let all: Vec<usize>;
        let cols = match cols {
            Some(c) => c,
            None => {
                all = (0..n).collect();
                &all
            }
        };
        let mut out = vec![0f32; cols.len()];
        let rows = self.rows.min(u.len());
        match self.view() {
            View::F32(v) => {
                for (r, &ur) in u.iter().enumerate().take(rows) {
                    let row = &v[r * n..(r + 1) * n];
                    for (o, &c) in out.iter_mut().zip(cols) {
                        *o += row[c] * ur;
                    }
                }
            }
            View::Half(v, bf) => {
                let mut one = [0f32; 1];
                let mut wide = vec![0f32; if cols.len() * 4 > n { n } else { 0 }];
                for (r, &ur) in u.iter().enumerate().take(rows) {
                    let row = &v[r * n..(r + 1) * n];
                    if !wide.is_empty() {
                        widen(row, bf, &mut wide);
                        for (o, &c) in out.iter_mut().zip(cols) {
                            *o += wide[c] * ur;
                        }
                        continue;
                    }
                    for (o, &c) in out.iter_mut().zip(cols) {
                        widen(&row[c..c + 1], bf, &mut one);
                        *o += one[0] * ur;
                    }
                }
            }
            View::Quant(..) => {
                let mut row = vec![0f32; n];
                for (r, &ur) in u.iter().enumerate().take(rows) {
                    self.row(r, &mut row);
                    for (o, &c) in out.iter_mut().zip(cols) {
                        *o += row[c] * ur;
                    }
                }
            }
        }
        out
    }

    /// One row of the matrix as f32 (an embedding lookup).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        self.rows_into(r, 1, &mut Vec::new(), out);
    }

    /// Decodes `count` contiguous rows starting at `r0` into `out[..count * self.cols]`,
    /// reusing `scratch` so quantized blocks do not allocate per row.
    pub fn rows_into(&self, r0: usize, count: usize, scratch: &mut Vec<f32>, out: &mut [f32]) {
        if count == 0 {
            return;
        }
        let cols = self.cols;
        let n = count * cols;
        match self.view() {
            View::F32(v) => out[..n].copy_from_slice(&v[r0 * cols..r0 * cols + n]),
            View::Half(v, bf) => widen(&v[r0 * cols..r0 * cols + n], bf, &mut out[..n]),
            View::Quant(data, t, rb) => decode_rows(data, t, rb, r0, count, scratch, &mut out[..n]),
        }
    }

    /// Identity of the weights in memory (stable while the model is loaded): the key of a
    /// hot-swapped adapter.
    pub fn key(&self) -> usize {
        match self.view() {
            View::F32(v) => v.as_ptr() as usize,
            View::Half(v, _) => v.as_ptr() as usize,
            View::Quant(d, _, _) => d.as_ptr() as usize,
        }
    }

    /// `y = x · Wᵀ (+ b)`, plus a hot-swapped low-rank adapter when one is installed for this
    /// matrix (`set_adapters`).
    pub fn forward(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let mut y = self.forward_base(x, tokens);
        if LORA_ON.load(std::sync::atomic::Ordering::Relaxed) {
            let delta = LORA.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&self.key()).cloned());
            if let Some(d) = delta {
                d.apply(x, tokens, self.cols, self.rows, &mut y);
            }
        }
        y
    }

    /// `y = x · Wᵀ (+ b)` for `tokens` input vectors laid out one after another (no adapter).
    pub fn forward_base(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let (rows, cols) = (self.rows, self.cols);
        let x_req = tokens.checked_mul(cols).expect("Linear input dimensions overflow");
        let y_req = tokens.checked_mul(rows).expect("Linear output dimensions overflow");
        assert_eq!(x.len(), x_req, "input does not fit the matrix ({} rows × {} cols, {} tokens)", rows, cols, tokens);
        if TAP_ON.load(std::sync::atomic::Ordering::Relaxed) {
            if let (Some(tag), Some(tap)) = (&self.tag, TAP.read().unwrap_or_else(|e| e.into_inner()).clone()) {
                tap(tag, x, tokens);
            }
        }
        if tokens == 0 || rows == 0 {
            return Vec::new();
        }
        if cols == 0 {
            let mut y = vec![0f32; y_req];
            if let Some(b) = &self.bias {
                for t in 0..tokens {
                    for (v, bb) in y[t * rows..(t + 1) * rows].iter_mut().zip(b) {
                        *v += bb;
                    }
                }
            }
            return y;
        }
        if let Some(y) = self.forward_gpu(x, tokens) {
            return y;
        }
        self.forward_cpu(x, tokens)
    }

    fn add_bias(&self, y: &mut [f32]) {
        if let Some(b) = &self.bias {
            for row in y.chunks_exact_mut(self.rows) {
                for (v, bb) in row.iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
    }

    /// The GPU kernel for the way this matrix is stored, if there is one.
    fn weight_kind(&self) -> Option<crate::gpu::WeightKind> {
        use crate::gpu::WeightKind as K;
        let kind = match &self.store {
            Store::F32(_) | Store::Mapped32(_) => K::F32,
            Store::Half(_, true) | Store::Mapped(_, true) => K::BF16,
            Store::Half(_, false) | Store::Mapped(_, false) => K::F16,
            Store::Quant(_, t) => K::from_ggml(*t)?,
        };
        kind.row_bytes(self.cols).map(|_| kind)
    }

    /// The product on the copy of the weights kept on the GPU (uploaded on first use), where that
    /// is supported and wanted (`gpu::worth_offloading`). None: use the CPU.
    fn forward_gpu(&self, x: &[f32], tokens: usize) -> Option<Vec<f32>> {
        let kind = self.weight_kind()?;
        if !crate::gpu::worth_offloading(kind, self.rows, self.cols) || crate::pool::in_parallel() {
            return None;
        }
        let resident = self.gpu.get_or_init(|| {
            let bytes: &[u8] = match self.view() {
                // SAFETY: plain numbers seen as their bytes, for the life of the borrow.
                View::F32(w) => unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) },
                View::Half(w, _) => unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 2) },
                View::Quant(data, _, _) => data,
            };
            crate::gpu::upload_weights(bytes, kind)
        });
        let mut y = vec![0f32; tokens * self.rows];
        if !crate::gpu::matmul_resident(tokens, self.rows, self.cols, x, resident.as_ref()?, &mut y) {
            return None;
        }
        self.add_bias(&mut y);
        Some(y)
    }

    /// The product without the resident GPU copy (large f32 batches may still go through
    /// MPS / cuBLAS). Sizes are the caller's to check; public for `examples/gpu_placement.rs`.
    #[doc(hidden)]
    pub fn forward_cpu(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let (rows, cols) = (self.rows, self.cols);
        let y_req = tokens * rows;
        let direct = match self.view() {
            View::Quant(_, t, _) if quant_dot(t) => 32,
            _ => FUSED_TOKENS,
        };
        if tokens <= direct {
            return self.forward_fused(x, tokens);
        }
        if let View::F32(w) = self.view() {
            // Resident f32 weights: one GPU / BLAS / tiled-SIMD call for the whole product.
            let mut y = vec![0f32; y_req];
            tile_product(x, tokens, w, rows, cols, &mut y);
            if let Some(b) = &self.bias {
                for t in 0..tokens {
                    for (v, bb) in y[t * rows..(t + 1) * rows].iter_mut().zip(b) {
                        *v += bb;
                    }
                }
            }
            return y;
        }
        let mut y = vec![0f32; y_req];
        let tiles = rows.div_ceil(TILE);
        let workers = threads().clamp(1, tiles);
        let per_worker = tiles.div_ceil(workers);
        let y_ptr = SharedOut(y.as_mut_ptr());
        crate::pool::run(workers, |w| {
            let y_ptr = &y_ptr;
            let first_tile = w * per_worker;
            let last_tile = ((w + 1) * per_worker).min(tiles);
            let first_row = first_tile * TILE;
            let last_row = (last_tile * TILE).min(rows);
            if first_row >= last_row {
                return;
            }
            let mut wide = vec![0f32; TILE * cols];
            let mut tile_out = vec![0f32; tokens * TILE];
            let mut scratch = Vec::new();
            let mut r = first_row;
            while r < last_row {
                let n = TILE.min(last_row - r);
                let w_rows: &[f32] = match self.view() {
                    View::F32(v) => &v[r * cols..(r + n) * cols],
                    View::Half(v, bf) => {
                        widen(&v[r * cols..(r + n) * cols], bf, &mut wide[..n * cols]);
                        &wide[..n * cols]
                    }
                    View::Quant(data, t, rb) => {
                        decode_rows(data, t, rb, r, n, &mut scratch, &mut wide[..n * cols]);
                        &wide[..n * cols]
                    }
                };
                tile_product_cpu(x, tokens, w_rows, n, cols, &mut tile_out[..tokens * n]);
                for t in 0..tokens {
                    // SAFETY: each worker owns disjoint row range `first_row..last_row` across all `t`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(tile_out.as_ptr().add(t * n), y_ptr.0.add(t * rows + r), n);
                    }
                }
                r += n;
            }
        });
        if let Some(b) = &self.bias {
            for t in 0..tokens {
                for (v, bb) in y[t * rows..(t + 1) * rows].iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        y
    }
}

pub fn widen(half: &[u16], bf16: bool, out: &mut [f32]) {
    if bf16 {
        for (o, &h) in out.iter_mut().zip(half) {
            *o = f32::from_bits((h as u32) << 16);
        }
    } else {
        for (o, &h) in out.iter_mut().zip(half) {
            *o = half_fast(h);
        }
    }
}

/// A vector parameter (a norm's weight, a bias) as f32.
pub fn vector(source: &dyn Source, name: &str) -> Result<Vec<f32>> {
    let info = source.info(name)?;
    if info.numel() > 1 << 26 {
        bail!("{name} is too large to be a vector");
    }
    source.read_range(name, 0, info.numel())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_f32(len: usize, mut seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.push(((seed >> 33) as u32 % 2000) as f32 / 1000.0 - 1.0);
        }
        out
    }

    fn f32_to_bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
            return sign | mant as u16;
        }
        sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn ref_matmul(x: &[f32], m: usize, w: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += x[i * k + p] as f64 * w[j * k + p] as f64;
                }
                out[i * n + j] = acc as f32;
            }
        }
        out
    }

    #[test]
    fn simd_dots_match_scalar_reference() {
        for &n in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 257] {
            let x = prng_f32(n, 0x1001 + n as u64);
            let wf = prng_f32(n, 0x2002 + n as u64);
            let wb: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
            let wh: Vec<u16> = wf.iter().map(|&v| f32_to_f16(v)).collect();

            let tol = 1e-4 * (n as f32).sqrt().max(1.0);
            assert!((dot_f32(&x, &wf) - dot_f32_plain(&x, &wf)).abs() <= tol, "dot_f32 n={n}");
            assert!((dot_bf16(&x, &wb) - dot_bf16_plain(&x, &wb)).abs() <= tol, "dot_bf16 n={n}");
            assert!((dot_f16(&x, &wh) - dot_f16_plain(&x, &wh)).abs() <= tol, "dot_f16 n={n}");
        }
    }

    #[test]
    fn tile_product_and_blocked_scalar_match_reference() {
        let shapes = [(1, 1, 1), (3, 5, 7), (7, 11, 19), (13, 29, 263), (65, 67, 131)];
        for (m, n, k) in shapes {
            let x = prng_f32(m * k, 0x3333 + (m * n) as u64);
            let w = prng_f32(n * k, 0x4444 + (n * k) as u64);
            let want = ref_matmul(&x, m, &w, n, k);

            let mut got_tile = vec![0.0f32; m * n];
            tile_product(&x, m, &w, n, k, &mut got_tile);

            let mut got_blocked = vec![0.0f32; m * n];
            sgemm_nt_blocked_scalar(&x, m, &w, n, k, &mut got_blocked);

            #[cfg(target_arch = "x86_64")]
            let got_avx2 = if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let mut buf = vec![0.0f32; m * n];
                unsafe { sgemm_nt_avx2(&x, m, &w, n, k, &mut buf) };
                Some(buf)
            } else {
                None
            };

            let tol = 1e-3;
            for idx in 0..m * n {
                assert!(
                    (got_tile[idx] - want[idx]).abs() <= tol,
                    "tile_product mismatch at ({m}x{n}x{k})[{idx}]: {} vs {}",
                    got_tile[idx],
                    want[idx]
                );
                assert!(
                    (got_blocked[idx] - want[idx]).abs() <= tol,
                    "blocked_scalar mismatch at ({m}x{n}x{k})[{idx}]: {} vs {}",
                    got_blocked[idx],
                    want[idx]
                );
                #[cfg(target_arch = "x86_64")]
                if let Some(ref avx) = got_avx2 {
                    assert!(
                        (avx[idx] - want[idx]).abs() <= tol,
                        "sgemm_nt_avx2 mismatch at ({m}x{n}x{k})[{idx}]: {} vs {}",
                        avx[idx],
                        want[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn linear_forward_fused_and_batched_match_reference() {
        let (rows, cols) = (73, 139);
        let w = prng_f32(rows * cols, 0x5555);
        let bias = prng_f32(rows, 0x6666);
        let lin = Linear::from_f32(rows, cols, w.clone()).with_bias(Some(bias.clone()));
        for &tokens in &[1usize, 3, 9, 17] {
            let x = prng_f32(tokens * cols, 0x7777 + tokens as u64);
            let got = lin.forward(&x, tokens);
            let mut want = ref_matmul(&x, tokens, &w, rows, cols);
            for t in 0..tokens {
                for r in 0..rows {
                    want[t * rows + r] += bias[r];
                }
            }
            for (i, (&g, &e)) in got.iter().zip(&want).enumerate() {
                assert!((g - e).abs() <= 1e-3, "tokens={tokens} idx={i}: {g} vs {e}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn many_full_values_stay_in_their_file() {
        let d = std::env::temp_dir().join(format!("linear-stays-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("m.safetensors");
        let v: Vec<f32> = (0..1025 * 1024).map(|i| ((i % 1000 * 919) % 1000) as f32 / 500.0 - 1.0).collect();
        let head = format!("{{\"w\":{{\"dtype\":\"F32\",\"shape\":[1025,1024],\"data_offsets\":[0,{}]}}}}", v.len() * 4);
        let head = format!("{head:<width$}", width = head.len().next_multiple_of(8));
        let mut b = (head.len() as u64).to_le_bytes().to_vec();
        b.extend(head.as_bytes());
        b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        std::fs::write(&f, b).unwrap();
        let src = modeldive_core::open(&f).unwrap();
        let (here, there) = (Linear::from_f32(1025, 1024, v), Linear::load(src.as_ref(), "w", None).unwrap());
        assert_eq!((there.resident(), there.bytes()), (0, 1025 * 1024 * 4));
        let x: Vec<f32> = (0..1024).map(|i| (i as f32).sin()).collect();
        assert_eq!(here.forward(&x, 1), there.forward(&x, 1));
        let part = there.select_rows(&[(3, 5)]);
        assert_eq!((part.resident(), part.forward(&x, 1)), (0, here.select_rows(&[(3, 5)]).forward(&x, 1)));
        std::fs::remove_dir_all(&d).ok();
    }
}
