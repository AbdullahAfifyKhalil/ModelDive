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
fn dot_f32(x: &[f32], w: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let chunks = x.len() / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * w[c * 8 + l];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..x.len() {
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
    let mut acc = [0f32; 8];
    let chunks = x.len() / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * half_fast(w[c * 8 + l]);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..x.len() {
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

#[inline]
#[allow(dead_code)]
fn dot_bf16_plain(x: &[f32], w: &[u16]) -> f32 {
    let mut acc = [0f32; 8];
    let chunks = x.len() / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * f32::from_bits((w[c * 8 + l] as u32) << 16);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for k in chunks * 8..x.len() {
        sum += x[k] * f32::from_bits((w[k] as u32) << 16);
    }
    sum
}

/// A pointer that tasks write disjoint parts of.
struct SharedOut(*mut f32);
unsafe impl Sync for SharedOut {}

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32,
        ldc: i32,
    );
}

/// `out[t][r] = Σ_k x[t][k] · w[r][k]` for a tile of `rows` weight rows (row-major, `cols` wide).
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
    #[cfg(target_os = "macos")]
    if tokens <= i32::MAX as usize && rows <= i32::MAX as usize && cols <= i32::MAX as usize {
        unsafe {
            // Row-major: x is tokens × cols, w is rows × cols, out is tokens × rows.
            cblas_sgemm(101, 111, 112, tokens as i32, rows as i32, cols as i32, 1.0, x.as_ptr(), cols as i32, w.as_ptr(), cols as i32, 0.0, out.as_mut_ptr(), rows as i32);
        }
        return;
    }
    for t in 0..tokens {
        let xt = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            out[t * rows + r] = xt.iter().zip(&w[r * cols..(r + 1) * cols]).map(|(a, b)| a * b).sum();
        }
    }
}

impl Linear {
    fn view(&self) -> View<'_> {
        match &self.store {
            Store::F32(v) => View::F32(v),
            Store::Half(v, bf) => View::Half(v, *bf),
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
        let row_bytes = (cols / per as u64 * bytes as u64) as usize;
        let offset = whole.offset + first as usize * row_bytes;
        let len = rows as usize * row_bytes;
        (offset + len <= whole.offset + whole.len).then(|| Store::Quant(Blocks::Mapped(modeldive_core::map::Mapped { mapping: whole.mapping, offset, len }), type_id))
    }

    /// 16-bit weights mapped from the file, when the format allows it.
    fn try_map(source: &dyn Source, name: &str, start: u64, count: u64, bf16: bool) -> Option<Store> {
        if std::env::var_os("MODELDIVE_NO_MAP").is_some() {
            return None;
        }
        let whole = source.mapped(name)?;
        let offset = whole.offset + (start * 2) as usize;
        let len = (count * 2) as usize;
        if offset + len > whole.offset + whole.len {
            return None;
        }
        let part = modeldive_core::map::Mapped { mapping: whole.mapping, offset, len };
        as_u16(part.bytes())?;
        Some(Store::Mapped(part, bf16))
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
            _ => Store::F32(source.read_range(name, 0, rows * cols)?),
        };
        let bias = match bias {
            Some(b) if source.info(b).is_ok() => Some(source.read_range(b, 0, rows)?),
            _ => None,
        };
        Ok(Linear { rows: rows as usize, cols: cols as usize, store, bias, tag: Some(name.into()) })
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
        let start = part.unwrap_or(0) * rows * cols;
        let half = matches!(info.dtype.as_str(), "bfloat16" | "float16");
        if !transposed {
            if let Some(store) = Linear::try_quant(source, name, part.unwrap_or(0) * rows, rows, cols) {
                return Ok(Linear { rows: rows as usize, cols: cols as usize, store, bias: None, tag: Some(name.into()) });
            }
        }
        let mapped = if half && !transposed { Linear::try_map(source, name, start, rows * cols, info.dtype == "bfloat16") } else { None };
        let mut store = if let Some(m) = mapped {
            m
        } else if half {
            let bytes = source.read_bytes(name, start, rows * cols)?;
            Store::Half(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), info.dtype == "bfloat16")
        } else {
            Store::F32(source.read_range(name, start, rows * cols)?)
        };
        let (rows, cols) = (rows as usize, cols as usize);
        if !transposed {
            return Ok(Linear { rows, cols, store, bias: None, tag: Some(name.into()) });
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
            Store::Mapped(..) | Store::Quant(..) => unreachable!("transposed weights are copied"),
        };
        Ok(Linear { rows: cols, cols: rows, store, bias: None, tag: Some(name.into()) })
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
            (Store::Quant(b, t), _) => {
                let rb = self.row_bytes(*t);
                let data = b.bytes();
                if contiguous && !ranges.is_empty() {
                    if let Blocks::Mapped(m) = b {
                        let offset = m.offset + ranges[0].0 * rb;
                        return Linear { rows, cols, store: Store::Quant(Blocks::Mapped(modeldive_core::map::Mapped { mapping: m.mapping.clone(), offset, len: rows * rb }), *t), bias: self.bias.as_ref().map(|bb| ranges.iter().flat_map(|&(s, n)| bb[s..s + n].iter().copied()).collect()), tag: self.tag.clone() };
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
        Linear { rows, cols, store, bias, tag: self.tag.clone() }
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
    }

    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>) -> Linear {
        let expected = rows.checked_mul(cols).expect("Linear dimensions overflow");
        assert_eq!(data.len(), expected, "Linear::from_f32 data length {} does not match {} × {}", data.len(), rows, cols);
        Linear { rows, cols, store: Store::F32(data), bias: None, tag: None }
    }

    /// Bytes held in memory (mapped weights count nothing until read).
    pub fn resident(&self) -> usize {
        match &self.store {
            Store::Mapped(..) | Store::Quant(Blocks::Mapped(_), _) => 0,
            _ => self.bytes(),
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.store {
            Store::F32(v) => v.len() * 4,
            Store::Half(v, _) => v.len() * 2,
            Store::Mapped(m, _) => m.len,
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
        let cols = self.cols;
        match self.view() {
            View::F32(v) => out.copy_from_slice(&v[r * cols..(r + 1) * cols]),
            View::Half(v, bf) => widen(&v[r * cols..(r + 1) * cols], bf, out),
            View::Quant(data, t, rb) => decode_rows(data, t, rb, r, 1, &mut Vec::new(), out),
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
            let delta = LORA.read().unwrap().as_ref().and_then(|m| m.get(&self.key()).cloned());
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
            if let (Some(tag), Some(tap)) = (&self.tag, TAP.read().unwrap().clone()) {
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
        let direct = match self.view() {
            View::Quant(_, t, _) if quant_dot(t) => 32,
            _ => FUSED_TOKENS,
        };
        if tokens <= direct {
            return self.forward_fused(x, tokens);
        }
        #[cfg(target_os = "macos")]
        if let View::F32(w) = self.view() {
            // Resident f32 weights: one Accelerate call for the whole product (it splits the work
            // across the cores itself, on the matrix units where there are some).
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
        // Each worker produces whole tiles into its own buffer; results are scattered afterwards.
        let per_worker = tiles.div_ceil(workers);
        let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    s.spawn(move || {
                        let first_tile = w * per_worker;
                        let last_tile = ((w + 1) * per_worker).min(tiles);
                        let first_row = first_tile * TILE;
                        let last_row = (last_tile * TILE).min(rows);
                        if first_row >= last_row {
                            return (first_row, Vec::new());
                        }
                        let count = last_row - first_row;
                        let mut out = vec![0f32; tokens * count];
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
                            tile_product(x, tokens, w_rows, n, cols, &mut tile_out[..tokens * n]);
                            for t in 0..tokens {
                                out[t * count + (r - first_row)..t * count + (r - first_row) + n].copy_from_slice(&tile_out[t * n..(t + 1) * n]);
                            }
                            r += n;
                        }
                        (first_row, out)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (first_row, out) in parts {
            if out.is_empty() {
                continue;
            }
            let count = out.len() / tokens;
            for t in 0..tokens {
                y[t * rows + first_row..t * rows + first_row + count].copy_from_slice(&out[t * count..(t + 1) * count]);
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
