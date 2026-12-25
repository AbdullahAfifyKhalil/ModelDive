//! NumPy arrays as they appear inside pickles that were read without executing anything
//! (`readers::pickle`): `ndarray` rebuilt by `_reconstruct` + state, protocol-5 `_frombuffer`,
//! joblib's `NumpyArrayWrapper` with the raw bytes after it, and NumPy scalars. Structured dtypes
//! (scikit-learn's tree node records) keep their field names and offsets.
//!
//! Untrusted input: sizes are checked against the bytes present, nothing is trusted to fit.

use crate::readers::pickle::{lookup, Value, ARGS_KEY, CLASS_KEY, DATA_KEY, STATE_KEY};

/// One field of a structured dtype: name, element descr ("<f8"), byte offset.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub descr: String,
    pub offset: usize,
}

/// A decoded array: numbers as f64 (plain dtypes), the raw records (structured), or objects.
#[derive(Debug, Clone, Default)]
pub struct Array {
    pub shape: Vec<usize>,
    pub descr: String,
    pub values: Vec<f64>,
    pub objects: Vec<Value>,
    pub fields: Vec<Field>,
    pub raw: Vec<u8>,
    pub itemsize: usize,
}

impl Array {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// A field of a structured array, one value per record.
    pub fn field(&self, name: &str) -> Option<Vec<f64>> {
        let f = self.fields.iter().find(|f| f.name == name)?;
        let size = elem_size(&f.descr)?;
        if self.itemsize == 0 || f.offset + size > self.itemsize {
            return None;
        }
        let n = self.raw.len() / self.itemsize;
        (0..n).map(|r| scalar(&f.descr, self.raw.get(r * self.itemsize + f.offset..r * self.itemsize + f.offset + size)?)).collect()
    }
}

fn class_of(v: &Value) -> String {
    lookup(v, CLASS_KEY).and_then(|c| c.as_str().map(str::to_string)).unwrap_or_default()
}

/// Bytes per element of a plain descr ("<f8" -> 8, "|b1" -> 1, "?" -> 1).
fn elem_size(d: &str) -> Option<usize> {
    let t = d.trim_start_matches(['<', '>', '|', '=']);
    if t == "?" {
        return Some(1);
    }
    let digits: String = t.chars().skip(1).take_while(char::is_ascii_digit).collect();
    digits.parse().ok().filter(|&n: &usize| (1..=16).contains(&n))
}

/// One number from its bytes.
fn scalar(d: &str, b: &[u8]) -> Option<f64> {
    let big = d.starts_with('>');
    let t = d.trim_start_matches(['<', '>', '|', '=']);
    let kind = t.chars().next()?;
    let n = b.len();
    let mut buf = [0u8; 8];
    if n > 8 {
        return None;
    }
    if big {
        for (i, &x) in b.iter().rev().enumerate() {
            buf[i] = x;
        }
    } else {
        buf[..n].copy_from_slice(b);
    }
    Some(match (kind, n) {
        ('f', 8) => f64::from_le_bytes(buf),
        ('f', 4) => f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64,
        ('f', 2) => crate::dtype::f16_to_f32(u16::from_le_bytes([buf[0], buf[1]])) as f64,
        ('i', 8) => i64::from_le_bytes(buf) as f64,
        ('i', 4) => i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64,
        ('i', 2) => i16::from_le_bytes([buf[0], buf[1]]) as f64,
        ('i', 1) => buf[0] as i8 as f64,
        ('u', 8) => u64::from_le_bytes(buf) as f64,
        ('u', 4) => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64,
        ('u', 2) => u16::from_le_bytes([buf[0], buf[1]]) as f64,
        ('u', 1) | ('b', 1) | ('?', 1) => buf[0] as f64,
        _ => return None,
    })
}

const MAX_DEPTH: usize = 64;

fn value_ptr(v: &Value) -> Option<usize> {
    match v {
        Value::Dict(d) => Some(std::rc::Rc::as_ptr(d) as usize),
        Value::List(l) => Some(std::rc::Rc::as_ptr(l) as usize),
        _ => None,
    }
}

/// A `numpy.dtype` stand-in: (descr, fields, itemsize).
pub fn dtype(v: &Value) -> Option<(String, Vec<Field>, usize)> {
    let mut seen = std::collections::HashSet::new();
    dtype_inner(v, 0, &mut seen)
}

fn dtype_inner(v: &Value, depth: usize, seen: &mut std::collections::HashSet<usize>) -> Option<(String, Vec<Field>, usize)> {
    if depth > MAX_DEPTH {
        return None;
    }
    let ptr = value_ptr(v);
    if let Some(p) = ptr {
        if !seen.insert(p) {
            return None;
        }
    }
    let res = (|| {
        let args = lookup(v, ARGS_KEY)?.items()?;
        let base = args.first()?.as_str()?.to_string();
        let state = lookup(v, STATE_KEY).and_then(|s| s.items()).unwrap_or_default();
        let order = state.get(1).and_then(|o| o.as_str()).unwrap_or("<").to_string();
        let mut fields = Vec::new();
        if let (Some(names), Some(Value::Dict(map))) = (state.get(3).and_then(Value::items), state.get(4)) {
            for name in names.iter().filter_map(Value::as_str) {
                let entry = map.borrow().iter().find(|(k, _)| k.as_str() == Some(name)).map(|(_, v)| v.clone());
                let Some(parts) = entry.and_then(|e| e.items()) else { continue };
                let Some((d, _, _)) = parts.first().and_then(|f| dtype_inner(f, depth + 1, seen)) else { continue };
                let offset = parts.get(1).and_then(Value::as_int).unwrap_or(-1);
                if offset >= 0 {
                    fields.push(Field { name: name.to_string(), descr: d, offset: offset as usize });
                }
            }
        }
        let itemsize = state.get(5).and_then(Value::as_int).filter(|&s| s > 0).map(|s| s as usize);
        let descr = if base.starts_with(['<', '>', '|', '=']) || base == "O" || base.starts_with('V') { base.clone() } else { format!("{order}{base}") };
        let itemsize = itemsize.or_else(|| if let Some(n) = base.strip_prefix('V') { n.parse().ok() } else { elem_size(&descr) }).unwrap_or(0);
        Some((descr, fields, itemsize))
    })();
    if let Some(p) = ptr {
        seen.remove(&p);
    }
    res
}

fn shape_of(v: &Value) -> Option<Vec<usize>> {
    let items = match v {
        Value::Int(i) => return usize::try_from(*i).ok().map(|n| vec![n]),
        other => other.items()?,
    };
    if items.len() > 64 {
        return None;
    }
    items.iter().map(|d| usize::try_from(d.as_int()?).ok()).collect()
}

fn build(shape: Vec<usize>, (descr, fields, itemsize): (String, Vec<Field>, usize), data: &Value, fortran: bool) -> Option<Array> {
    let count = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    let mut a = Array { shape, descr: descr.clone(), fields, itemsize, ..Default::default() };
    if descr.contains('O') {
        a.objects = data.items()?;
        return (a.objects.len() == count).then_some(a);
    }
    let bytes: &[u8] = match data {
        Value::Bytes(b) => b,
        Value::Str(s) => s.as_bytes(),
        _ => return None,
    };
    let need = count.checked_mul(itemsize)?;
    if itemsize == 0 || bytes.len() < need {
        return None;
    }
    if !a.fields.is_empty() || descr.starts_with('V') {
        a.raw = bytes[..need].to_vec();
        return Some(a);
    }
    // Text of a fixed width: UTF-32 ('U') or bytes ('S'), padded with zeros. Kept as strings.
    let kind = descr.trim_start_matches(['<', '>', '|', '=']).chars().next();
    if matches!(kind, Some('U' | 'S')) && a.shape.len() < 2 {
        let big = descr.starts_with('>');
        a.objects = bytes[..need].chunks(itemsize).map(|c| {
            let text: String = if kind == Some('S') {
                String::from_utf8_lossy(c).into_owned()
            } else {
                c.chunks_exact(4).map(|b| [b[0], b[1], b[2], b[3]]).filter_map(|b| char::from_u32(if big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })).collect()
            };
            Value::Str(text.trim_end_matches('\0').to_string())
        }).collect();
        return Some(a);
    }
    let mut values: Vec<f64> = bytes[..need].chunks(itemsize).map(|c| scalar(&descr, c)).collect::<Option<_>>()?;
    if fortran && a.shape.len() >= 2 && count > 0 {
        // Column-major (Fortran) on disk for arbitrary N-D arrays: transpose to row-major (C order).
        let rank = a.shape.len();
        let mut f_strides = vec![1usize; rank];
        for d in 1..rank {
            f_strides[d] = f_strides[d - 1].checked_mul(a.shape[d - 1])?;
        }
        let mut t = vec![0.0; values.len()];
        let mut coords = vec![0usize; rank];
        for dst in &mut t {
            let mut fi = 0usize;
            for d in 0..rank {
                fi += coords[d] * f_strides[d];
            }
            *dst = values[fi];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < a.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        values = t;
    }
    a.values = values;
    Some(a)
}

/// The array a pickled value stands for, if it is one (numbers, records or objects).
pub fn array(v: &Value) -> Option<Array> {
    let mut seen = std::collections::HashSet::new();
    array_inner(v, 0, &mut seen)
}

fn array_inner(v: &Value, depth: usize, seen: &mut std::collections::HashSet<usize>) -> Option<Array> {
    if depth > MAX_DEPTH {
        return None;
    }
    let ptr = value_ptr(v);
    if let Some(p) = ptr {
        if !seen.insert(p) {
            return None;
        }
    }
    let res = (|| {
        let class = class_of(v);
        if class.ends_with("multiarray._reconstruct") {
            let st = lookup(v, STATE_KEY)?.items()?;
            let (shape, dt, fortran, data) = (st.get(1)?, st.get(2)?, st.get(3)?, st.get(4)?);
            return build(shape_of(shape)?, dtype(dt)?, data, matches!(fortran, Value::Bool(true)) || fortran.as_int() == Some(1));
        }
        if class.ends_with("numeric._frombuffer") {
            let args = lookup(v, ARGS_KEY)?.items()?;
            let data = match args.first()? {
                Value::Bytes(_) => args[0].clone(),
                other => lookup(other, ARGS_KEY).and_then(|a| a.items()).and_then(|a| a.into_iter().next()).unwrap_or(Value::None),
            };
            let fortran = args.get(3).and_then(Value::as_str) == Some("F");
            return build(shape_of(args.get(2)?)?, dtype(args.get(1)?)?, &data, fortran);
        }
        if class == "joblib.numpy_pickle.NumpyArrayWrapper" {
            let shape = shape_of(&lookup(v, "shape")?)?;
            let dt = dtype(&lookup(v, "dtype")?)?;
            let fortran = lookup(v, "order").and_then(|o| o.as_str().map(|s| s == "F")).unwrap_or(false);
            // Object arrays are pickled inline right after the wrapper (stored under STATE_KEY or as
            // the next value): only number arrays carry DATA_KEY bytes.
            let data = lookup(v, DATA_KEY)?;
            if !matches!(data, Value::Bytes(_)) {
                // An object array, pickled whole after the wrapper.
                return array_inner(&data, depth + 1, seen).filter(|a| a.shape == shape);
            }
            return build(shape, dt, &data, fortran);
        }
        None
    })();
    if let Some(p) = ptr {
        seen.remove(&p);
    }
    res
}

/// A plain number: an int/float, a NumPy scalar, or a one-element array.
pub fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => {
            if class_of(v).ends_with("multiarray.scalar") {
                let args = lookup(v, ARGS_KEY)?.items()?;
                let (descr, _, size) = dtype(args.first()?)?;
                let bytes = match args.get(1)? {
                    Value::Bytes(b) => b.clone(),
                    Value::Str(s) => s.as_bytes().to_vec(),
                    _ => return None,
                };
                return scalar(&descr, bytes.get(..size)?);
            }
            array(v).filter(|a| a.values.len() == 1).map(|a| a.values[0])
        }
    }
}
