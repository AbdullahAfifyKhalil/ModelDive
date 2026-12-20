//! AnnData (`.h5ad`) reader on top of the HDF5 reader (`codec::hdf5`), following the AnnData
//! on-disk spec: `X` as a dense 2-D dataset or a `csr_matrix` / `csc_matrix` group (data,
//! indices, indptr, `shape` attribute); `obs` / `var` dataframes with `_index` and columns that
//! are string or numeric datasets or `categorical` groups (categories + codes). Layers, obsm,
//! uns and raw are listed but not loaded.

use std::collections::HashMap;

use crate::codec::hdf5::{File, Object, Value};
use crate::{obj, Json};

const MAX_DENSE_ELEMS: usize = 64_000_000;
const MAX_DIM: usize = 4_000_000;

#[derive(Debug, Clone, Default)]
pub struct AnnData {
    pub obs_names: Vec<String>,
    pub var_names: Vec<String>,
    /// Cells × genes, dense.
    pub x: Vec<Vec<f32>>,
    /// obs columns as text (categoricals decoded; numbers formatted).
    pub obs: Vec<(String, Vec<String>)>,
    /// Top-level entries other than X / obs / var (e.g. layers, obsm, uns).
    pub other: Vec<String>,
    pub sparse: Option<String>,
}

fn attr_text(o: &Object, k: &str) -> Option<String> {
    o.attr(k).and_then(Value::text)
}

fn decode_cat_codes(f: &File, codes_obj: &Object, cats: &[String]) -> Result<Vec<String>, String> {
    let e = |x: crate::Error| x.to_string();
    let codes = match f.dataset_i64(codes_obj) {
        Ok(v) => v,
        Err(_) => f.dataset_values(codes_obj).map_err(e)?.into_iter().map(|v| v as i64).collect(),
    };
    Ok(codes
        .iter()
        .map(|&c| {
            if c < 0 {
                "NA".into()
            } else {
                cats.get(c as usize).cloned().unwrap_or_default()
            }
        })
        .collect())
}

fn column(f: &File, o: &Object, n: usize, legacy_cats: Option<&[String]>) -> Result<Vec<String>, String> {
    column_inner(f, o, n, legacy_cats, 0)
}

fn column_inner(f: &File, o: &Object, n: usize, legacy_cats: Option<&[String]>, depth: usize) -> Result<Vec<String>, String> {
    if depth >= 8 {
        return Err("categorical nesting depth limit exceeded".into());
    }
    let e = |x: crate::Error| x.to_string();
    if o.is_dataset() {
        if let Some(cats) = legacy_cats {
            return decode_cat_codes(f, o, cats);
        }
        let is_str = o.dtype.as_ref().is_some_and(|d| d.class == 3 || (d.class == 9 && d.vlen_string));
        return if is_str {
            f.dataset_strings(o).map_err(e)
        } else {
            Ok(f.dataset_values(o).map_err(e)?.iter().map(|v| format!("{v}")).collect())
        };
    }
    if attr_text(o, "encoding-type").as_deref() == Some("categorical") {
        let kids = f.children(o).map_err(e)?;
        let get = |name: &str| kids.iter().find(|k| k.0 == name).map(|k| f.object(k.1)).transpose().map_err(e);
        let cats = get("categories")?.ok_or("categorical without categories")?;
        let codes = get("codes")?.ok_or("categorical without codes")?;
        let cats = column_inner(f, &cats, 0, None, depth + 1)?;
        return decode_cat_codes(f, &codes, &cats);
    }
    if n > MAX_DIM {
        return Err(format!("column length {n} exceeds limit"));
    }
    Ok(vec![String::new(); n])
}

/// Read an `.h5ad` file.
pub fn read_h5ad(bytes: &[u8]) -> Result<AnnData, String> {
    let e = |x: crate::Error| x.to_string();
    let f = File::open(bytes).map_err(e)?;
    let root = f.object(f.root()).map_err(e)?;
    let top = f.children(&root).map_err(e)?;
    let mut a = AnnData::default();
    let find = |name: &str| top.iter().find(|t| t.0 == name).map(|t| t.1);
    // obs / var.
    for (which, dst) in [("obs", 0), ("var", 1)] {
        let Some(addr) = find(which) else { continue };
        let g = f.object(addr).map_err(e)?;
        let kids = f.children(&g).map_err(e)?;
        // Legacy AnnData (<0.8) stores category vocabularies under `<df>/__categories/<col>`.
        let mut legacy_cats: HashMap<String, Vec<String>> = HashMap::new();
        if let Some(cat_entry) = kids.iter().find(|k| k.0 == "__categories") {
            if let Ok(cat_grp) = f.object(cat_entry.1) {
                if let Ok(cat_kids) = f.children(&cat_grp) {
                    for (cname, caddr) in cat_kids {
                        if let Ok(co) = f.object(caddr) {
                            if let Ok(vals) = column(&f, &co, 0, None) {
                                legacy_cats.insert(cname, vals);
                            }
                        }
                    }
                }
            }
        }
        let idx_name = attr_text(&g, "_index").unwrap_or_else(|| "_index".into());
        let names = match kids.iter().find(|k| k.0 == idx_name) {
            Some(k) => column(&f, &f.object(k.1).map_err(e)?, 0, legacy_cats.get(&idx_name).map(Vec::as_slice))?,
            None => vec![],
        };
        if dst == 0 {
            let order: Vec<String> = g.attr("column-order").map(Value::strings).unwrap_or_default();
            let cols: Vec<String> = if order.is_empty() {
                kids.iter().map(|k| k.0.clone()).filter(|k| *k != idx_name && k != "__categories").collect()
            } else {
                order
            };
            for c in cols {
                if let Some(k) = kids.iter().find(|k| k.0 == c) {
                    let v = column(&f, &f.object(k.1).map_err(e)?, names.len(), legacy_cats.get(&c).map(Vec::as_slice))?;
                    a.obs.push((c, v));
                }
            }
            a.obs_names = names;
        } else {
            a.var_names = names;
        }
    }
    // X.
    let xa = find("X").ok_or("no X matrix")?;
    let xo = f.object(xa).map_err(e)?;
    if xo.is_dataset() {
        let shape = xo.shape.clone().unwrap_or_default();
        if shape.len() != 2 {
            return Err(format!("X has {} dimensions, expected 2", shape.len()));
        }
        let r = usize::try_from(shape[0]).map_err(|_| "X row count overflow")?;
        let c = usize::try_from(shape[1]).map_err(|_| "X column count overflow")?;
        let total = r.checked_mul(c).ok_or("X dimensions overflow")?;
        if r > MAX_DIM || c > MAX_DIM || total > MAX_DENSE_ELEMS {
            return Err(format!("dense X ({r} × {c}) exceeds maximum size ({MAX_DENSE_ELEMS} elements)"));
        }
        let v = f.dataset_values(&xo).map_err(e)?;
        if v.len() < total {
            return Err(format!("dense X has {} values, expected {total}", v.len()));
        }
        a.x = (0..r).map(|i| v[i * c..(i + 1) * c].to_vec()).collect();
    } else {
        let enc = attr_text(&xo, "encoding-type").or_else(|| attr_text(&xo, "h5sparse_format").map(|s| format!("{s}_matrix"))).unwrap_or_default();
        let (r, c) = match xo.attr("shape") {
            Some(Value::Numbers(v)) if v.len() == 2 => {
                if !v[0].is_finite() || !v[1].is_finite() || v[0] < 0.0 || v[1] < 0.0 || v[0] > MAX_DIM as f64 || v[1] > MAX_DIM as f64 {
                    return Err("sparse X shape is out of range".into());
                }
                (v[0] as usize, v[1] as usize)
            }
            _ => return Err("sparse X without a valid 2-D shape attribute".into()),
        };
        let total = r.checked_mul(c).ok_or("sparse X dimensions overflow")?;
        if total > MAX_DENSE_ELEMS {
            return Err(format!("sparse X ({r} × {c}) exceeds dense limit ({MAX_DENSE_ELEMS} elements)"));
        }
        let csr = enc.starts_with("csr");
        if !csr && !enc.starts_with("csc") {
            return Err(format!("unsupported X encoding {enc:?}"));
        }
        let kids = f.children(&xo).map_err(e)?;
        let find_child = |n: &str| -> Result<Object, String> {
            let k = kids.iter().find(|k| k.0 == n).ok_or_else(|| format!("sparse X without {n}"))?;
            f.object(k.1).map_err(e)
        };
        let data = f.dataset_values(&find_child("data")?).map_err(e)?;
        // Read indices and indptr as exact 64-bit integers (f32 loses precision past 2^24).
        let ind = f.dataset_i64(&find_child("indices")?).map_err(e)?;
        let ptr = f.dataset_i64(&find_child("indptr")?).map_err(e)?;
        if data.len() != ind.len() {
            return Err(format!("sparse X data ({}) and indices ({}) length mismatch", data.len(), ind.len()));
        }
        let (major_dim, minor_dim) = if csr { (r, c) } else { (c, r) };
        if ptr.len() < major_dim.saturating_add(1) && !ptr.is_empty() && major_dim > 0 {
            return Err(format!("sparse X indptr has {} entries, expected at least {}", ptr.len(), major_dim + 1));
        }
        a.x = vec![vec![0.0; c]; r];
        for (major, w) in ptr.windows(2).take(major_dim).enumerate() {
            if w[0] < 0 || w[1] < w[0] {
                return Err(format!("sparse X indptr invalid range {}..{} at major {major}", w[0], w[1]));
            }
            let start = usize::try_from(w[0]).map_err(|_| "sparse X indptr overflow")?;
            let end = usize::try_from(w[1]).map_err(|_| "sparse X indptr overflow")?;
            if end > ind.len() || end > data.len() {
                return Err(format!("sparse X indptr {end} exceeds nnz {}", ind.len()));
            }
            for k in start..end {
                let raw_minor = ind[k];
                if raw_minor < 0 {
                    return Err(format!("sparse X negative index {raw_minor}"));
                }
                let minor = raw_minor as usize;
                if minor < minor_dim {
                    let (i, j) = if csr { (major, minor) } else { (minor, major) };
                    a.x[i][j] = data[k];
                }
            }
        }
        a.sparse = Some(enc);
    }
    a.other = top.iter().map(|t| t.0.clone()).filter(|n| !matches!(n.as_str(), "X" | "obs" | "var")).collect();
    let (r, c) = (a.x.len(), a.x.first().map(Vec::len).unwrap_or(0));
    if a.obs_names.is_empty() {
        a.obs_names = (0..r).map(|i| i.to_string()).collect();
    }
    if a.var_names.is_empty() {
        a.var_names = (0..c).map(|j| j.to_string()).collect();
    }
    if a.obs_names.len() != r || a.var_names.len() != c {
        return Err(format!("obs/var sizes ({}, {}) do not match X ({r} × {c})", a.obs_names.len(), a.var_names.len()));
    }
    Ok(a)
}

impl AnnData {
    pub fn summary(&self) -> Json {
        obj! { "format" => "AnnData (h5ad)", "cells" => self.x.len(), "genes" => self.var_names.len(), "sparse" => self.sparse.clone().map(Json::from).unwrap_or(Json::Null),
            "obs_columns" => Json::Array(self.obs.iter().map(|c| Json::from(c.0.clone())).collect()), "other" => Json::Array(self.other.iter().map(|c| Json::from(c.clone())).collect()) }
    }
    /// The first categorical-looking obs column (few distinct values), as integer labels.
    pub fn labels(&self) -> Option<(String, Vec<String>, Vec<usize>)> {
        for (name, v) in &self.obs {
            let mut cats: Vec<String> = v.clone();
            cats.sort();
            cats.dedup();
            if cats.len() >= 2 && cats.len() <= 50 && cats.len() < v.len() / 2 {
                let lab = v.iter().map(|x| cats.iter().position(|c| c == x).unwrap_or(0)).collect();
                return Some((name.clone(), cats, lab));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// h5py-written files (`native/.work/bio2/scripts/mk_h5ad.py`); skipped when absent.
    #[test]
    fn h5ad_dense_and_sparse() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio2/fix");
        let Ok(exp) = std::fs::read_to_string(dir.join("pbmc.expected.json")) else {
            eprintln!("skipping: no h5ad fixtures");
            return;
        };
        let exp = Json::parse(&exp).unwrap();
        for f in ["pbmc_dense.h5ad", "pbmc_csr.h5ad", "pbmc_csr_latest.h5ad"] {
            let a = read_h5ad(&std::fs::read(dir.join(f)).unwrap()).unwrap_or_else(|e| panic!("{f}: {e}"));
            assert_eq!((a.x.len(), a.var_names.len()), (90, 40), "{f}");
            let sum: f64 = a.x.iter().flatten().map(|&v| v as f64).sum();
            assert_eq!(sum, exp.get("sum").and_then(Json::as_f64).unwrap(), "{f}");
            let row0: Vec<f32> = exp.get("row0").and_then(Json::as_array).unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            assert_eq!(a.x[0], row0, "{f}");
            assert_eq!(a.obs_names[0], "cell000");
            assert_eq!(a.var_names[39], "gene39");
            let (col, cats, lab) = a.labels().unwrap();
            assert_eq!(col, "cell_type");
            let want: Vec<String> = exp.get("labels").and_then(Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            assert_eq!(lab.iter().map(|&l| cats[l].clone()).collect::<Vec<_>>(), want, "{f}");
            assert_eq!(a.obs.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), vec!["cell_type", "n_counts"]);
        }
    }
}
