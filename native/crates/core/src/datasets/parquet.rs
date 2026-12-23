//! Parquet files, read row group by row group so a file of any size opens at once.
//!
//! Footer → Thrift metadata → row groups → column chunks → pages. Values are decoded from PLAIN,
//! the dictionary encodings, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and
//! RLE (booleans); pages may be uncompressed, Snappy, gzip or LZ4. Nested columns (lists, structs,
//! maps) are put back together from their repetition and definition levels.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::budget::Budget;
use super::compress;
use super::thrift::{self, Value};
use crate::{bail, Json, Result};

/// One node of the schema tree.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    /// Physical type for leaves (0 bool, 1 i32, 2 i64, 3 i96, 4 f32, 5 f64, 6 bytes, 7 fixed).
    pub physical: Option<i64>,
    pub type_length: usize,
    /// 0 required, 1 optional, 2 repeated.
    pub repetition: i64,
    pub converted: Option<i64>,
    pub logical: Option<i16>,
    pub scale: i32,
    pub children: Vec<Node>,
    /// Maximum definition and repetition level at this node.
    pub def: u16,
    pub rep: u16,
}

impl Node {
    fn leaves<'a>(&'a self, out: &mut Vec<&'a Node>) {
        if self.children.is_empty() {
            out.push(self);
        }
        for c in &self.children {
            c.leaves(out);
        }
    }
    /// A readable type name for the schema table.
    pub fn type_name(&self) -> String {
        if !self.children.is_empty() {
            return match self.converted {
                Some(3) => "list".into(),
                Some(1) | Some(2) => "map".into(),
                _ => "struct".into(),
            };
        }
        let base = match (self.physical, self.converted, self.logical) {
            (Some(6), Some(0), _) | (Some(6), _, Some(1)) => "string",
            (Some(6), Some(19), _) | (Some(6), _, Some(12)) => "json",
            (Some(6), _, _) | (Some(7), _, _) => "bytes",
            (Some(0), _, _) => "bool",
            (Some(1), Some(6), _) | (Some(1), _, Some(6)) => "date",
            (Some(1), _, _) => "int32",
            (Some(2), Some(9..=10), _) | (Some(2), _, Some(8)) => "timestamp",
            (Some(2), _, _) => "int64",
            (Some(3), _, _) => "int96",
            (Some(4), _, _) => "float",
            (Some(5), _, _) => "double",
            _ => "?",
        };
        if self.converted == Some(5) || self.logical == Some(5) {
            return "decimal".into();
        }
        base.into()
    }
}

#[derive(Debug, Clone)]
pub struct Column {
    pub path: Vec<String>,
    pub codec: i64,
    pub num_values: i64,
    pub data_page_offset: i64,
    pub dictionary_page_offset: Option<i64>,
    pub total_compressed: i64,
}

#[derive(Debug, Clone)]
pub struct RowGroup {
    pub columns: Vec<Column>,
    pub num_rows: i64,
    pub total_bytes: i64,
}

pub struct ParquetFile {
    file: File,
    pub path: std::path::PathBuf,
    pub size: u64,
    pub schema: Node,
    pub num_rows: i64,
    pub row_groups: Vec<RowGroup>,
    pub created_by: String,
    pub key_values: Vec<(String, String)>,
}

fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    if offset.checked_add(len as u64).is_none_or(|end| file.metadata().is_ok_and(|m| end > m.len())) {
        bail!("The Parquet file ends early");
    }
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf).map_err(|_| crate::Error::new("The Parquet file ends early"))?;
    Ok(buf)
}

fn schema_node(items: &[Value], pos: &mut usize, def: u16, rep: u16, depth: usize) -> Result<Node> {
    if depth > 64 {
        bail!("Parquet schema is nested too deeply");
    }
    let Some(e) = items.get(*pos) else { bail!("Parquet schema ends early") };
    *pos += 1;
    let repetition = e.int(3).unwrap_or(0);
    let (mut d, mut r) = (def, rep);
    if repetition == 1 {
        d = d.saturating_add(1);
    } else if repetition == 2 {
        d = d.saturating_add(1);
        r = r.saturating_add(1);
    }
    let logical = e.field(10).and_then(|l| match l {
        Value::Struct(f) => f.first().map(|(id, _)| *id),
        _ => None,
    });
    let scale = e.int(7).or_else(|| e.field(10).and_then(|l| l.field(5)).and_then(|d| d.int(1))).unwrap_or(0) as i32;
    let type_length = e.int(2).unwrap_or(0);
    if type_length < 0 {
        bail!("Parquet schema has negative type_length");
    }
    let mut node = Node {
        name: e.str(4).unwrap_or_default(),
        physical: e.int(1),
        type_length: type_length as usize,
        repetition,
        converted: e.int(6),
        logical,
        scale,
        children: Vec::new(),
        def: d,
        rep: r,
    };
    let n = e.int(5).unwrap_or(0).max(0) as usize;
    for _ in 0..n {
        let c = schema_node(items, pos, d, r, depth + 1)?;
        node.children.push(c);
    }
    if n > 0 {
        node.physical = None;
    }
    Ok(node)
}

impl ParquetFile {
    pub fn open(path: &Path) -> Result<ParquetFile> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        if size < 12 {
            bail!("Too small to be a Parquet file");
        }
        let tail = read_at(&mut file, size - 8, 8)?;
        if &tail[4..] != b"PAR1" {
            bail!("Not a Parquet file (no PAR1 footer)");
        }
        let meta_len = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
        if meta_len > (256 << 20) || meta_len.saturating_add(12) > size {
            bail!("The Parquet footer is larger than the file");
        }
        let meta = read_at(&mut file, size - 8 - meta_len, meta_len as usize)?;
        let fm = thrift::Reader::new(&meta).read_struct()?;
        let elements = fm.list(2);
        if elements.is_empty() {
            bail!("The Parquet file has no schema");
        }
        let mut pos = 0;
        let schema = schema_node(elements, &mut pos, 0, 0, 0)?;
        let mut row_groups = Vec::new();
        for rg in fm.list(4) {
            let num_rows = rg.int(3).unwrap_or(0);
            if num_rows < 0 {
                bail!("Parquet row group has negative row count");
            }
            let mut columns = Vec::new();
            for cc in rg.list(1) {
                let Some(md) = cc.field(3) else { bail!("A column chunk has no metadata (encrypted or external files are not supported)") };
                columns.push(Column {
                    path: md.list(3).iter().filter_map(|p| if let Value::Bytes(b) = p { Some(String::from_utf8_lossy(b).into_owned()) } else { None }).collect(),
                    codec: md.int(4).unwrap_or(0),
                    num_values: md.int(5).unwrap_or(0),
                    data_page_offset: md.int(9).unwrap_or(0),
                    dictionary_page_offset: md.int(11),
                    total_compressed: md.int(7).unwrap_or(0),
                });
            }
            row_groups.push(RowGroup { columns, num_rows, total_bytes: rg.int(2).unwrap_or(0) });
        }
        let num_rows = fm.int(3).unwrap_or(0);
        if num_rows < 0 {
            bail!("Parquet file has negative row count");
        }
        let key_values = fm.list(5).iter().filter_map(|kv| Some((kv.str(1)?, kv.str(2).unwrap_or_default()))).collect();
        Ok(ParquetFile { file, path: path.to_path_buf(), size, schema, num_rows, row_groups, created_by: fm.str(6).unwrap_or_default(), key_values })
    }

    /// Read every row of one row group.
    pub fn read_row_group(&mut self, index: usize) -> Result<Vec<Json>> {
        let Some(rg) = self.row_groups.get(index).cloned() else { bail!("No row group {index}") };
        if rg.num_rows < 0 || rg.num_rows > 50_000_000 {
            bail!("Parquet row group has invalid row count {}", rg.num_rows);
        }
        let n = rg.num_rows as usize;
        let stored = rg.columns.iter().fold(0u64, |a, c| a.saturating_add(c.total_compressed.max(0) as u64)).min(self.size);
        // Rows and values are counted before they are built: a page of a few bytes can declare
        // millions of nulls, so the row count alone says little about the size.
        let (mut row_budget, mut budget) = (Budget::new(stored), Budget::new(stored));
        if self.schema.children.is_empty() {
            // A table without columns still has rows.
            row_budget.take(n, Budget::CELL)?;
            return Ok(vec![Json::object(); n]);
        }
        let mut leaves = Vec::new();
        self.schema.leaves(&mut leaves);
        row_budget.take(n, Budget::CELL.saturating_mul(leaves.len()))?;
        let mut columns: Vec<Vec<Json>> = Vec::new();
        // The columns of a row, and which of them each leaf belongs to.
        let mut names: Vec<String> = Vec::new();
        let mut slots = Vec::with_capacity(leaves.len());
        let mut slot_of = std::collections::HashMap::new();
        for (leaf_i, leaf) in leaves.iter().enumerate() {
            let path = leaf_path(&self.schema, leaf_i);
            let col = rg.columns.iter().find(|c| c.path.iter().map(String::as_str).eq(path.iter().map(|n| n.name.as_str()))).or_else(|| rg.columns.get(leaf_i));
            let (Some(col), Some(top)) = (col, path.first()) else { bail!("Column {} is missing from the row group", leaf.name) };
            let items = read_chunk(&mut self.file, col, leaf, self.size, &mut budget)?;
            columns.push(assemble_rows(&path, &items, n));
            slots.push(*slot_of.entry(top.name.clone()).or_insert_with(|| {
                names.push(top.name.clone());
                names.len() - 1
            }));
        }
        row_budget.take(n, names.iter().map(String::len).sum())?;
        let mut rows = Vec::with_capacity(n.min(1 << 20));
        for i in 0..n {
            let mut row: Vec<(String, Json)> = names.iter().map(|k| (k.clone(), Json::Null)).collect();
            for (col, &slot) in columns.iter_mut().zip(&slots) {
                let v = std::mem::take(&mut col[i]);
                let prev = std::mem::take(&mut row[slot].1);
                row[slot].1 = merge(prev, v);
            }
            rows.push(Json::Object(row));
        }
        Ok(rows)
    }

    pub fn leaf_count(&self) -> usize {
        let mut v = Vec::new();
        self.schema.leaves(&mut v);
        v.len()
    }
}

/// The nodes from the root's child down to the `i`th leaf (root excluded).
fn leaf_path(root: &Node, i: usize) -> Vec<Node> {
    fn walk(node: &Node, i: &mut usize, stack: &mut Vec<Node>, out: &mut Option<Vec<Node>>) {
        if out.is_some() {
            return;
        }
        stack.push(node.clone());
        if node.children.is_empty() {
            if *i == 0 {
                *out = Some(stack.clone());
            }
            *i = i.wrapping_sub(1);
        } else {
            for c in &node.children {
                walk(c, i, stack, out);
            }
        }
        stack.pop();
    }
    let mut i = i;
    let mut out = None;
    let mut stack = Vec::new();
    for c in &root.children {
        walk(c, &mut i, &mut stack, &mut out);
    }
    out.unwrap_or_default()
}

/// Two partial rows built from different leaves of the same record, combined.
fn merge(a: Json, b: Json) -> Json {
    match (a, b) {
        (Json::Object(mut x), Json::Object(y)) => {
            for (k, v) in y {
                match x.iter().position(|(kk, _)| *kk == k) {
                    Some(i) => {
                        let prev = std::mem::take(&mut x[i].1);
                        x[i].1 = merge(prev, v);
                    }
                    None => x.push((k, v)),
                }
            }
            Json::Object(x)
        }
        (Json::Array(x), Json::Array(y)) => Json::Array(x.into_iter().zip(y).map(|(p, q)| merge(p, q)).collect()),
        (Json::Null, y) => y,
        (x, _) => x,
    }
}

/// One decoded value with its levels.
struct Item {
    rep: u16,
    def: u16,
    value: Json,
}

fn is_list(node: &Node) -> bool {
    node.converted == Some(3) || node.logical == Some(3) || (node.children.len() == 1 && node.children[0].repetition == 2 && matches!(node.children[0].name.as_str(), "list" | "array" | "bag") && node.children[0].children.len() == 1)
}

fn is_map(node: &Node) -> bool {
    node.converted == Some(1) || node.converted == Some(2) || node.logical == Some(2)
}

/// Put one leaf's values back into nested rows.
fn assemble_rows(path: &[Node], items: &[Item], num_rows: usize) -> Vec<Json> {
    let mut rows = Vec::with_capacity(num_rows);
    let mut start = 0;
    for i in 1..=items.len() {
        if i == items.len() || items[i].rep == 0 {
            rows.push(assemble(path, 0, &items[start..i]));
            start = i;
        }
    }
    while rows.len() < num_rows {
        rows.push(Json::Null);
    }
    rows
}

fn assemble(path: &[Node], k: usize, items: &[Item]) -> Json {
    let node = &path[k];
    let first_def = items.first().map(|it| it.def).unwrap_or(0);
    let is_leaf = k + 1 == path.len();
    // Lists: a (group, repeated group, element) triple collapses to one array.
    let list_wrap = !is_leaf && is_list(node) && k + 2 < path.len();
    let map_wrap = !is_leaf && is_map(node) && k + 2 < path.len();
    if node.repetition == 2 {
        if first_def < node.def {
            return if items.len() == 1 && first_def + 1 == node.def { Json::Array(Vec::new()) } else { Json::Null };
        }
        let mut elems = Vec::new();
        let mut start = 0;
        for i in 1..=items.len() {
            if i == items.len() || items[i].rep <= node.rep {
                let group = &items[start..i];
                elems.push(if is_leaf { leaf_value(node, &group[0]) } else { Json::Object(vec![(path[k + 1].name.clone(), assemble(path, k + 1, group))]) });
                start = i;
            }
        }
        return Json::Array(elems);
    }
    if node.repetition == 1 && first_def < node.def {
        return Json::Null;
    }
    if is_leaf {
        return leaf_value(node, &items[0]);
    }
    if list_wrap || map_wrap {
        // Skip the repeated middle group and build the elements directly.
        let mid = &path[k + 1];
        if first_def < mid.def {
            return if first_def + 1 == mid.def { Json::Array(Vec::new()) } else { Json::Null };
        }
        let mut elems = Vec::new();
        let mut start = 0;
        for i in 1..=items.len() {
            if i == items.len() || items[i].rep <= mid.rep {
                let group = &items[start..i];
                let inner = assemble(path, k + 2, group);
                elems.push(if map_wrap { Json::Object(vec![(path[k + 2].name.clone(), inner)]) } else { inner });
                start = i;
            }
        }
        return Json::Array(elems);
    }
    Json::Object(vec![(path[k + 1].name.clone(), assemble(path, k + 1, items))])
}

fn leaf_value(node: &Node, item: &Item) -> Json {
    if item.def < node.def {
        Json::Null
    } else {
        item.value.clone()
    }
}

// ---------------------------------------------------------------------------------------------
// Pages

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let Some(&b) = self.data.get(self.pos) else { bail!("Page data ends early") };
            self.pos += 1;
            out |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
        }
        bail!("Bad varint in page")
    }
    fn zigzag(&mut self) -> Result<i64> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let Some(b) = self.data.get(self.pos..self.pos.saturating_add(n)) else { bail!("Page data ends early") };
        self.pos += n;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn rest(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }
}

/// Unpack `count` values of `width` bits, least significant bit first.
fn unpack(data: &[u8], width: u32, count: usize, out: &mut Vec<u64>) -> Result<usize> {
    let mut bit = 0usize;
    let mask = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
    for _ in 0..count {
        let byte = bit / 8;
        let shift = bit % 8;
        let mut v = 0u64;
        let mut got = 0;
        let mut i = 0;
        while got < width + shift as u32 {
            let Some(&b) = data.get(byte + i) else { bail!("Bit-packed values end early") };
            v |= (b as u64) << (8 * i);
            got += 8;
            i += 1;
            if i >= 8 {
                break;
            }
        }
        out.push((v >> shift) & mask);
        bit += width as usize;
    }
    Ok(bit.div_ceil(8))
}

/// The most values one page may declare. Real writers cut pages at about 1 MB / 20,000 rows;
/// this bound keeps a forged header (an i32 count up to 2^31) from sizing level vectors at
/// gigabytes before any data is seen.
const MAX_PAGE_VALUES: usize = 1 << 24;

/// The page's declared value count, refused above `MAX_PAGE_VALUES`.
fn page_values(n: i64) -> Result<usize> {
    let n = n.max(0) as usize;
    if n > MAX_PAGE_VALUES {
        bail!("A Parquet page declares {n} values (more than {MAX_PAGE_VALUES}); the file looks damaged");
    }
    Ok(n)
}

/// The RLE / bit-packed hybrid used for levels and dictionary indices.
fn rle_hybrid(data: &[u8], width: u32, count: usize) -> Result<Vec<u64>> {
    let mut out = Vec::with_capacity(count.min(1 << 16));
    if width == 0 {
        out.resize(count, 0);
        return Ok(out);
    }
    if width > 32 {
        bail!("Bad bit width {width} in a Parquet page");
    }
    let mut b = Bits { data, pos: 0 };
    while out.len() < count {
        if b.pos >= data.len() {
            break;
        }
        let header = b.varint()?;
        if header & 1 == 0 {
            let run = (header >> 1) as usize;
            let bytes = width.div_ceil(8) as usize;
            let raw = b.take(bytes)?;
            let v = raw.iter().rev().fold(0u64, |acc, &x| acc << 8 | x as u64);
            let n = run.min(count - out.len());
            out.extend(std::iter::repeat_n(v, n));
        } else {
            let groups = (header >> 1) as usize;
            let n = groups.saturating_mul(8).min(count - out.len());
            let used = unpack(b.rest(), width, n, &mut out)?;
            b.pos = b.pos.saturating_add(groups.saturating_mul(width as usize).max(used));
        }
    }
    out.resize(count, 0);
    Ok(out)
}

fn bit_width(max: u16) -> u32 {
    if max == 0 {
        0
    } else {
        16 - max.leading_zeros()
    }
}

fn delta_binary_packed(b: &mut Bits, want: usize) -> Result<Vec<i64>> {
    let block = b.varint()? as usize;
    let miniblocks = b.varint()? as usize;
    let total = b.varint()? as usize;
    let first = b.zigzag()?;
    if total > MAX_PAGE_VALUES || block > 1 << 16 {
        bail!("Bad DELTA_BINARY_PACKED header");
    }
    let mut out = Vec::with_capacity(total.min(1 << 16));
    if total == 0 {
        return Ok(out);
    }
    out.push(first);
    if miniblocks == 0 || !block.is_multiple_of(miniblocks) {
        bail!("Bad DELTA_BINARY_PACKED header");
    }
    let per = block / miniblocks;
    let mut prev = first;
    while out.len() < total {
        let min_delta = b.zigzag()?;
        let widths = b.take(miniblocks)?.to_vec();
        for &w in &widths {
            if out.len() >= total {
                // Remaining miniblocks of the last block are padding.
                b.pos += (w as usize * per).div_ceil(8);
                continue;
            }
            let mut vals = Vec::with_capacity(per);
            let bytes = (w as usize * per).div_ceil(8);
            let raw = b.take(bytes)?;
            unpack(raw, w as u32, per, &mut vals)?;
            for v in vals {
                if out.len() >= total {
                    break;
                }
                prev = prev.wrapping_add(min_delta).wrapping_add(v as i64);
                out.push(prev);
            }
        }
    }
    let _ = want;
    Ok(out)
}

fn delta_length_byte_array(b: &mut Bits, count: usize) -> Result<Vec<Vec<u8>>> {
    let lengths = delta_binary_packed(b, count)?;
    let mut out = Vec::with_capacity(lengths.len());
    for l in lengths {
        out.push(b.take(l.max(0) as usize)?.to_vec());
    }
    Ok(out)
}

fn delta_byte_array(b: &mut Bits, count: usize, budget: &mut Budget) -> Result<Vec<Vec<u8>>> {
    let prefixes = delta_binary_packed(b, count)?;
    let suffixes = delta_length_byte_array(b, count)?;
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(count.min(1 << 16));
    for (i, s) in suffixes.into_iter().enumerate() {
        let p = prefixes.get(i).copied().unwrap_or(0).max(0) as usize;
        budget.take(1, p.min(out.last().map_or(0, Vec::len)) + s.len())?;
        let mut v: Vec<u8> = out.last().map(|prev| prev[..p.min(prev.len())].to_vec()).unwrap_or_default();
        v.extend(s);
        out.push(v);
    }
    Ok(out)
}

fn bytes_value(node: &Node, raw: &[u8]) -> Json {
    let text_like = matches!(node.converted, Some(0) | Some(4) | Some(19)) || matches!(node.logical, Some(1) | Some(4) | Some(12));
    if node.converted == Some(5) || node.logical == Some(5) {
        // Decimal: big-endian two's complement.
        let mut v: i128 = if raw.first().is_some_and(|b| b & 0x80 != 0) { -1 } else { 0 };
        for &b in raw.iter().take(16) {
            v = v << 8 | b as i128;
        }
        return Json::Float(v as f64 / 10f64.powi(node.scale));
    }
    if text_like {
        return Json::Str(String::from_utf8_lossy(raw).into_owned());
    }
    match std::str::from_utf8(raw) {
        Ok(s) if !s.contains('\0') => Json::Str(s.to_string()),
        _ => super::binary(raw),
    }
}

fn int_value(node: &Node, v: i64) -> Json {
    match (node.converted, node.logical) {
        (Some(5), _) | (_, Some(5)) => Json::Float(v as f64 / 10f64.powi(node.scale)),
        (Some(6), _) | (_, Some(6)) => Json::Str(super::date_string(v)),
        _ => Json::Int(v),
    }
}

/// Decode `count` plain values.
fn plain(node: &Node, b: &mut Bits, count: usize) -> Result<Vec<Json>> {
    let mut out = Vec::with_capacity(count.min(1 << 16));
    match node.physical {
        Some(0) => {
            let bytes = count.div_ceil(8);
            let raw = b.take(bytes)?;
            for i in 0..count {
                out.push(Json::Bool(raw[i / 8] >> (i % 8) & 1 == 1));
            }
        }
        Some(1) => {
            for _ in 0..count {
                let r = b.take(4)?;
                let v = i32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                out.push(int_value(node, v as i64));
            }
        }
        Some(2) => {
            for _ in 0..count {
                let r = b.take(8)?;
                out.push(int_value(node, i64::from_le_bytes(r.try_into().unwrap())));
            }
        }
        Some(3) => {
            for _ in 0..count {
                let r = b.take(12)?;
                let nanos = i64::from_le_bytes(r[..8].try_into().unwrap());
                let day = i32::from_le_bytes(r[8..].try_into().unwrap());
                out.push(Json::Str(super::date_string(day as i64 - 2_440_588) + &format!("T{}", nanos / 1_000_000_000 % 86_400)));
            }
        }
        Some(4) => {
            for _ in 0..count {
                let r = b.take(4)?;
                out.push(Json::Float(f32::from_le_bytes([r[0], r[1], r[2], r[3]]) as f64));
            }
        }
        Some(5) => {
            for _ in 0..count {
                let r = b.take(8)?;
                out.push(Json::Float(f64::from_le_bytes(r.try_into().unwrap())));
            }
        }
        Some(6) => {
            for _ in 0..count {
                let n = b.u32()? as usize;
                let raw = b.take(n)?;
                out.push(bytes_value(node, raw));
            }
        }
        Some(7) => {
            for _ in 0..count {
                let raw = b.take(node.type_length)?;
                out.push(bytes_value(node, raw));
            }
        }
        _ => bail!("Unknown physical type"),
    }
    Ok(out)
}

/// Decode `count` values with the given encoding.
fn decode_values(node: &Node, encoding: i64, data: &[u8], count: usize, dict: Option<&[Json]>, budget: &mut Budget) -> Result<Vec<Json>> {
    let mut b = Bits { data, pos: 0 };
    match encoding {
        0 => plain(node, &mut b, count),
        2 | 8 => {
            let Some(dict) = dict else { bail!("A dictionary-encoded page has no dictionary") };
            let width = *b.take(1)?.first().unwrap() as u32;
            let idx = rle_hybrid(b.rest(), width, count)?;
            idx.iter()
                .map(|&i| {
                    let v = dict.get(i as usize).ok_or_else(|| crate::Error::new("Dictionary index out of range"))?;
                    if let Json::Str(s) = v {
                        budget.take(1, s.len())?;
                    }
                    Ok(v.clone())
                })
                .collect()
        }
        3 => {
            // RLE for booleans: 4-byte length first.
            let _len = b.u32()?;
            Ok(rle_hybrid(b.rest(), 1, count)?.into_iter().map(|v| Json::Bool(v == 1)).collect())
        }
        5 => Ok(delta_binary_packed(&mut b, count)?.into_iter().map(|v| int_value(node, v)).collect()),
        6 => Ok(delta_length_byte_array(&mut b, count)?.iter().map(|v| bytes_value(node, v)).collect()),
        7 => Ok(delta_byte_array(&mut b, count, budget)?.iter().map(|v| bytes_value(node, v)).collect()),
        9 => {
            // BYTE_STREAM_SPLIT: k streams of one byte each.
            let k = match node.physical {
                Some(4) => 4,
                Some(5) => 8,
                Some(1) => 4,
                Some(2) => 8,
                _ => node.type_length,
            };
            if data.len() < count.saturating_mul(k) {
                bail!("Split stream ends early");
            }
            let mut joined = Vec::with_capacity(count * k);
            for i in 0..count {
                for s in 0..k {
                    joined.push(*data.get(s * count + i).ok_or_else(|| crate::Error::new("Split stream ends early"))?);
                }
            }
            plain(node, &mut Bits { data: &joined, pos: 0 }, count)
        }
        4 => bail!("The deprecated BIT_PACKED encoding is not supported"),
        e => bail!("Unknown Parquet encoding {e}"),
    }
}

fn decompress(codec: i64, data: &[u8], expected: usize) -> Result<Vec<u8>> {
    match codec {
        0 => Ok(data.to_vec()),
        1 => compress::snappy(data),
        2 => compress::gzip(data, expected),
        5 => {
            // Hadoop LZ4: blocks of (big-endian uncompressed size, compressed size, data).
            let mut out = Vec::with_capacity(expected.min(1 << 28));
            let mut pos = 0;
            while pos + 8 <= data.len() {
                let _un = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                let n = u32::from_be_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
                pos += 8;
                let Some(block) = data.get(pos..pos + n) else { bail!("LZ4 block ends early") };
                compress::lz4_block(block, &mut out)?;
                pos += n;
            }
            Ok(out)
        }
        7 => {
            let mut out = Vec::with_capacity(expected.min(1 << 28));
            compress::lz4_block(data, &mut out)?;
            Ok(out)
        }
        6 => crate::codec::zstd::decompress(data, expected.saturating_add(64).min(1 << 28)),
        4 => bail!("Brotli-compressed Parquet files are not supported"),
        3 => bail!("LZO-compressed Parquet files are not supported"),
        c => bail!("Unknown compression {c}"),
    }
}

/// Read every page of a column chunk and decode its levels and values.
fn read_chunk(file: &mut File, col: &Column, leaf: &Node, file_size: u64, budget: &mut Budget) -> Result<Vec<Item>> {
    let start = match col.dictionary_page_offset {
        Some(d) if d > 0 && d < col.data_page_offset => d,
        _ => col.data_page_offset,
    } as u64;
    let len = (col.total_compressed.max(0) as u64).min(file_size.saturating_sub(start)) as usize;
    let buf = read_at(file, start, len)?;
    let mut pos = 0;
    let mut dict: Option<Vec<Json>> = None;
    let mut items = Vec::with_capacity((col.num_values.max(0) as usize).min(1 << 16));
    let mut seen = 0i64;
    while seen < col.num_values && pos < buf.len() {
        let mut r = thrift::Reader::new(&buf[pos..]);
        let header = r.read_struct()?;
        pos += r.pos;
        let kind = header.int(1).unwrap_or(0);
        let uncompressed = header.int(2).unwrap_or(0).max(0) as usize;
        let compressed = header.int(3).unwrap_or(0).max(0) as usize;
        let Some(page) = buf.get(pos..pos.saturating_add(compressed)) else { bail!("A page runs past the end of its column") };
        pos += compressed;
        match kind {
            2 => {
                let h = header.field(7).ok_or_else(|| crate::Error::new("Dictionary page without a header"))?;
                let n = page_values(h.int(1).unwrap_or(0))?;
                let data = decompress(col.codec, page, uncompressed)?;
                dict = Some(decode_values(leaf, 0, &data, n, None, budget)?);
            }
            0 => {
                let h = header.field(5).ok_or_else(|| crate::Error::new("Data page without a header"))?;
                let n = page_values(h.int(1).unwrap_or(0))?;
                budget.take(n, Budget::CELL)?;
                let encoding = h.int(2).unwrap_or(0);
                let data = decompress(col.codec, page, uncompressed)?;
                let mut b = Bits { data: &data, pos: 0 };
                let reps = if leaf.rep > 0 {
                    let l = b.u32()? as usize;
                    rle_hybrid(b.take(l)?, bit_width(leaf.rep), n)?
                } else {
                    vec![0; n]
                };
                let defs = if leaf.def > 0 {
                    let l = b.u32()? as usize;
                    rle_hybrid(b.take(l)?, bit_width(leaf.def), n)?
                } else {
                    vec![0; n]
                };
                let present = defs.iter().filter(|&&d| d as u16 == leaf.def).count();
                let values = decode_values(leaf, encoding, b.rest(), present, dict.as_deref(), budget)?;
                push_items(&mut items, leaf, &reps, &defs, values);
                seen += n as i64;
            }
            3 => {
                let h = header.field(8).ok_or_else(|| crate::Error::new("Data page v2 without a header"))?;
                let n = page_values(h.int(1).unwrap_or(0))?;
                budget.take(n, Budget::CELL)?;
                let nulls = h.int(2).unwrap_or(0).max(0) as usize;
                let encoding = h.int(4).unwrap_or(0);
                let def_len = h.int(5).unwrap_or(0).max(0) as usize;
                let rep_len = h.int(6).unwrap_or(0).max(0) as usize;
                let is_compressed = h.int(7).unwrap_or(1) != 0;
                let Some(levels) = page.get(..rep_len.saturating_add(def_len)) else { bail!("Page levels end early") };
                let reps = if leaf.rep > 0 { rle_hybrid(&levels[..rep_len], bit_width(leaf.rep), n)? } else { vec![0; n] };
                let defs = if leaf.def > 0 { rle_hybrid(&levels[rep_len..], bit_width(leaf.def), n)? } else { vec![0; n] };
                let body = &page[rep_len + def_len..];
                let data = if is_compressed && col.codec != 0 { decompress(col.codec, body, uncompressed.saturating_sub(rep_len + def_len))? } else { body.to_vec() };
                let present = if leaf.def > 0 { defs.iter().filter(|&&d| d as u16 == leaf.def).count() } else { n - nulls.min(n) };
                let values = decode_values(leaf, encoding, &data, present, dict.as_deref(), budget)?;
                push_items(&mut items, leaf, &reps, &defs, values);
                seen += n as i64;
            }
            _ => {}
        }
    }
    Ok(items)
}

fn push_items(items: &mut Vec<Item>, leaf: &Node, reps: &[u64], defs: &[u64], values: Vec<Json>) {
    let mut vi = values.into_iter();
    for (r, d) in reps.iter().zip(defs) {
        let value = if *d as u16 == leaf.def { vi.next().unwrap_or(Json::Null) } else { Json::Null };
        items.push(Item { rep: *r as u16, def: *d as u16, value });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_bits() {
        // 3-bit values 1,2,3,4 LSB first: 001 010 011 100 → bits: 0b10_011_010_001 → bytes 0x51, 0x04? compute:
        // value bits in order: 1=001 (bits0-2), 2=010 (3-5), 3=011 (6-8), 4=100 (9-11)
        // byte0 = bits 0..7 = 1 | 2<<3 | (3&1)<<6 = 1 + 16 + 64 = 81 = 0x51; byte1 = (3>>1) | 4<<1 = 1 + 8 = 9
        let mut out = Vec::new();
        unpack(&[0xD1, 0x08], 3, 4, &mut out).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4]);
    }

    #[test]
    fn rle_runs_and_packs() {
        // RLE run: header (3<<1)=6, value 7 (width 3 → 1 byte); then bit-packed group: header (1<<1)|1 = 3, 8 values of 3 bits.
        let data = [6, 7, 3, 0xD1, 0x08, 0];
        let v = rle_hybrid(&data, 3, 7).unwrap();
        assert_eq!(v, vec![7, 7, 7, 1, 2, 3, 4]);
    }

    #[test]
    fn delta_binary_packed_small() {
        // block 128, 4 miniblocks, 3 values, first = 10, min delta 1, widths [1,0,0,0], values deltas 1,2 → 10, 11, 13 encoded as (d - min) = 0, 1
        let mut data = vec![128, 1, 4, 3, 20, 2, 1, 0, 0, 0];
        // 32 values of 1 bit each = 4 bytes; values: 0, 1 → bits 0b10
        data.extend([0b10, 0, 0, 0]);
        let mut b = Bits { data: &data, pos: 0 };
        let v = delta_binary_packed(&mut b, 3).unwrap();
        assert_eq!(v, vec![10, 11, 13]);
    }

    /// A tiny Parquet file written by hand: one required int32 column "n" with PLAIN values 1, 2, 3.
    fn tiny_parquet() -> Vec<u8> {
        let mut f = b"PAR1".to_vec();
        let page_start = f.len();
        // Data page header: type 0, sizes 12/12, DataPageHeader{num_values 3, encoding 0, def enc 3, rep enc 3}.
        let header = [0x15, 0x00, 0x15, 0x18, 0x15, 0x18, 0x2c, 0x15, 0x06, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00];
        f.extend(header);
        for v in [1i32, 2, 3] {
            f.extend(v.to_le_bytes());
        }
        let chunk_len = f.len() - page_start;
        // FileMetaData
        let mut m = Vec::new();
        m.extend([0x15, 0x02]); // version 1
        // schema: list of 2 structs
        m.extend([0x19, 0x2c]);
        // root: name "root"(4), num_children 1 (5)
        m.extend([0x48, 0x04]);
        m.extend(b"root");
        m.extend([0x15, 0x02, 0x00]);
        // leaf: type INT32 (1=0), repetition required(3=0), name "n"(4)
        m.extend([0x15, 0x02, 0x25, 0x00, 0x18, 0x01, b'n', 0x00]);
        // num_rows 3
        m.extend([0x16, 0x06]);
        // row_groups: list of 1 struct
        m.extend([0x19, 0x1c]);
        //   columns: list of 1 ColumnChunk
        m.extend([0x19, 0x1c]);
        //     file_offset (2) = page_start, meta_data (3)
        m.extend([0x26]);
        m.extend(zig(page_start as i64));
        m.extend([0x1c]);
        //       type(1)=0, encodings(2)=[0], path(3)=["n"], codec(4)=0, num_values(5)=3, uncompressed(6), compressed(7), data_page_offset(9)
        m.extend([0x15, 0x02, 0x19, 0x15, 0x00, 0x19, 0x18, 0x01, b'n', 0x15, 0x00, 0x16, 0x06, 0x16]);
        m.extend(zig(chunk_len as i64));
        m.extend([0x16]);
        m.extend(zig(chunk_len as i64));
        m.extend([0x26]);
        m.extend(zig(page_start as i64));
        m.extend([0x00, 0x00]); // end ColumnMetaData, end ColumnChunk
        //   total_byte_size(2), num_rows(3)
        m.extend([0x16]);
        m.extend(zig(chunk_len as i64));
        m.extend([0x16, 0x06, 0x00]); // end RowGroup
        m.extend([0x00]); // end FileMetaData
        let len = m.len() as u32;
        f.extend(m);
        f.extend(len.to_le_bytes());
        f.extend(b"PAR1");
        f
    }

    fn zig(v: i64) -> Vec<u8> {
        let mut z = ((v << 1) ^ (v >> 63)) as u64;
        let mut out = Vec::new();
        loop {
            let b = (z & 0x7f) as u8;
            z >>= 7;
            if z == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    #[test]
    fn reads_a_hand_made_file() {
        let dir = std::env::temp_dir().join("modeldive-parquet-test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.parquet");
        std::fs::write(&p, tiny_parquet()).unwrap();
        let mut f = ParquetFile::open(&p).unwrap();
        assert_eq!(f.num_rows, 3);
        assert_eq!(f.row_groups.len(), 1);
        assert_eq!(f.schema.children[0].name, "n");
        let rows = f.read_row_group(0).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2].get("n").and_then(Json::as_i64), Some(3));
    }

    fn node(name: &str, repetition: i64, def: u16, children: Vec<Node>) -> Node {
        Node { name: name.into(), physical: children.is_empty().then_some(1), type_length: 0, repetition, converted: None, logical: None, scale: 0, children, def, rep: 0 }
    }

    /// The hand-made file with another schema and one data page (header and body) for each column.
    fn with_columns(schema: Node, num_rows: i64, pages: &[Vec<u8>], name: &str) -> ParquetFile {
        let p = std::env::temp_dir().join(format!("modeldive-parquet-{}-{name}", std::process::id()));
        let mut f = Vec::new();
        let mut columns = Vec::new();
        for (page, c) in pages.iter().zip(&schema.children) {
            columns.push(Column { path: vec![c.name.clone()], codec: 0, num_values: num_rows, data_page_offset: f.len() as i64, dictionary_page_offset: None, total_compressed: page.len() as i64 });
            f.extend(page);
        }
        std::fs::write(&p, &f).unwrap();
        let file = File::open(&p).unwrap();
        std::fs::remove_file(&p).ok();
        ParquetFile { file, size: f.len() as u64, path: p, schema, num_rows, row_groups: vec![RowGroup { columns, num_rows, total_bytes: 0 }], created_by: String::new(), key_values: Vec::new() }
    }

    /// A page of `n` nulls: one RLE run of definition level 0.
    fn null_page(n: i64) -> Vec<u8> {
        let mut run = Vec::new();
        let mut v = (n as u64) << 1;
        while v > 0x7f {
            run.push(v as u8 | 0x80);
            v >>= 7;
        }
        run.extend([v as u8, 0]);
        let body = [&(run.len() as u32).to_le_bytes()[..], &run].concat();
        let size = zig(body.len() as i64);
        [&[0x15, 0x00, 0x15][..], &size, &[0x15], &size, &[0x2c, 0x15], &zig(n), &[0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00], &body].concat()
    }

    #[test]
    fn millions_of_nulls_are_bounded_and_ordinary_ones_read() {
        let schema = |n: usize| node("root", 0, 0, (0..n).map(|i| node(&format!("c{i}"), 1, 1, vec![])).collect());
        let mut small = with_columns(schema(3), 1000, &vec![null_page(1000); 3], "small");
        let rows = small.read_row_group(0).unwrap();
        assert_eq!((rows.len(), rows[999].to_compact().as_str()), (1000, r#"{"c0":null,"c1":null,"c2":null}"#));
        // 40 columns of 10 million nulls: a few hundred bytes for 50 GB of rows.
        let mut big = with_columns(schema(40), 10_000_000, &vec![null_page(10_000_000); 40], "big");
        assert!(big.read_row_group(0).unwrap_err().to_string().contains("expands"));
        // One row, but pages that go on declaring values.
        let mut long = with_columns(schema(1), 1, &[null_page(16_000_000).repeat(20)], "long");
        long.row_groups[0].columns[0].num_values = i64::MAX;
        assert!(long.read_row_group(0).unwrap_err().to_string().contains("expands"));
    }

    #[test]
    fn a_table_without_columns_has_empty_rows() {
        let mut f = with_columns(node("root", 0, 0, vec![]), 2, &[], "none");
        assert_eq!(f.read_row_group(0).unwrap(), vec![Json::object(); 2]);
    }

    #[test]
    fn huge_run_headers_do_not_overflow() {
        // A bit-packed header of 2^62 groups, then one group's bytes.
        let data = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0xD1, 0x08, 0];
        assert_eq!(rle_hybrid(&data, 3, 4).unwrap(), vec![1, 2, 3, 4]);
        assert!(rle_hybrid(&data, 200, 4).is_err());
        assert!(Bits { data: &data, pos: 3 }.take(usize::MAX).is_err());
    }
}
