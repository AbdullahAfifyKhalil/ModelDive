//! The rows of a matrix laid out in three dimensions, nearest rows, and what a single row means.
//!
//! For an embedding table each row is one token, so this is the model's embedding space: tokens the
//! model treats alike land close together.

use modeldive_core::tokens::{for_rows, Readable};
use modeldive_core::{bail, obj, Json, Result, Source, TensorInfo};

use crate::linalg::{eigh, Matrix};
use crate::Progress;

const MAX_POINTS: usize = 40_000;
const MAX_GRAM_SIDE: u64 = 4096;
const MAX_DENSE_ELEMENTS: u64 = 200_000_000;
const CHUNK_ELEMENTS: u64 = 1 << 22;
const PLOT_POINTS: usize = 1024;
const TOKENS_SHOWN: usize = 12;
const EMBEDDING_HINTS: [&str; 6] = ["embed_tokens", "wte", "token_embd", "word_embeddings", "tok_embeddings", "embed"];

/// Visit the rows of a matrix in chunks: (first row, rows × cols values).
fn chunks(source: &dyn Source, name: &str, visit: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let step = (CHUNK_ELEMENTS / cols).max(1);
    let mut start = 0;
    while start < rows {
        let count = step.min(rows - start);
        visit(start as usize, &source.read_rows(name, start, count)?)?;
        start += count;
    }
    Ok(())
}

/// The mean row, the top `count` principal directions (as rows), and every direction's variance.
pub fn principal_axes(source: &dyn Source, name: &str, count: usize) -> Result<(Vec<f64>, Matrix, Vec<f64>)> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    if cols > MAX_GRAM_SIDE && rows > MAX_GRAM_SIDE {
        bail!("A {rows} × {cols} matrix is too large to project.");
    }
    let (r, c) = (rows as usize, cols as usize);
    let mut mean = vec![0f64; c];
    let mut finite = true;
    chunks(source, name, &mut |_, block| {
        finite &= block.iter().all(|v| v.is_finite());
        for row in block.chunks(c) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += v as f64;
            }
        }
        Ok(())
    })?;
    if !finite {
        bail!("The tensor contains NaN or Inf values.");
    }
    for m in mean.iter_mut() {
        *m /= rows as f64;
    }
    let denominator = (r.saturating_sub(1)).max(1) as f64;
    if cols <= MAX_GRAM_SIDE {
        // Covariance of the columns, accumulated without holding the matrix in memory.
        let mut gram = vec![0f64; c * c];
        chunks(source, name, &mut |_, block| {
            let n = block.len() / c;
            let centred: Vec<f32> = block.chunks(c).flat_map(|row| row.iter().zip(&mean).map(|(&v, &m)| (v as f64 - m) as f32)).collect();
            crate::linalg::accumulate_gram(&centred, n, c, true, &mut gram);
            Ok(())
        })?;
        for g in gram.iter_mut() {
            *g /= denominator;
        }
        let (variance, vectors) = eigh(&Matrix { rows: c, cols: c, data: gram }, true);
        let vectors = vectors.unwrap();
        let count = count.min(c);
        let mut axes = Matrix::zeros(count, c);
        axes.data.copy_from_slice(&vectors.data[..count * c]);
        return Ok((mean, axes, variance.into_iter().map(|v| v.max(0.0)).collect()));
    }
    // Few rows, very wide: work with the rows' Gram matrix instead and map back.
    if rows * cols > MAX_DENSE_ELEMENTS {
        bail!("A {rows} × {cols} matrix is too large to project.");
    }
    let values = source.read_range(name, 0, rows * cols)?;
    let centred: Vec<f64> = values.chunks(c).flat_map(|row| row.iter().zip(&mean).map(|(&v, &m)| v as f64 - m)).collect();
    let mut gram = Matrix::zeros(r, r);
    for i in 0..r {
        for j in i..r {
            let dot: f64 = centred[i * c..(i + 1) * c].iter().zip(&centred[j * c..(j + 1) * c]).map(|(x, y)| x * y).sum::<f64>() / denominator;
            gram.data[i * r + j] = dot;
            gram.data[j * r + i] = dot;
        }
    }
    let (variance, left) = eigh(&gram, true);
    let left = left.unwrap();
    let count = count.min(r);
    let mut axes = Matrix::zeros(count, c);
    for k in 0..count {
        let scale = (variance[k].max(1e-30) * denominator).sqrt();
        for i in 0..r {
            let weight = left.at(k, i) / scale;
            for j in 0..c {
                axes.data[k * c + j] += centred[i * c + j] * weight;
            }
        }
    }
    Ok((mean, axes, variance.into_iter().map(|v| v.max(0.0)).collect()))
}

/// Cosine similarity of every row to `target`, measured in the full space.
fn similarities(source: &dyn Source, name: &str, target: &[f64]) -> Result<Vec<f64>> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let target_norm = target.iter().map(|x| x * x).sum::<f64>().sqrt();
    let target_norm = if target_norm > 0.0 { target_norm } else { 1.0 };
    let mut out = vec![0f64; rows as usize];
    chunks(source, name, &mut |start, block| {
        for (i, row) in block.chunks(cols as usize).enumerate() {
            let (mut dot, mut norm) = (0f64, 0f64);
            for (&v, &t) in row.iter().zip(target) {
                dot += v as f64 * t;
                norm += (v as f64).powi(2);
            }
            let norm = norm.sqrt();
            out[start + i] = dot / (if norm > 0.0 { norm } else { 1.0 } * target_norm);
        }
        Ok(())
    })?;
    Ok(out)
}

/// The rows most similar to `row` by cosine similarity.
pub fn nearest_rows(source: &dyn Source, name: &str, row: u64, count: usize) -> Result<Vec<(usize, f64)>> {
    let (rows, _) = source.info(name)?.matrix_shape();
    if row >= rows {
        bail!("There is no row {row}.");
    }
    let target: Vec<f64> = source.read_rows(name, row, 1)?.into_iter().map(|v| v as f64).collect();
    let mut similarity = similarities(source, name, &target)?;
    similarity[row as usize] = f64::NEG_INFINITY;
    let mut order: Vec<usize> = (0..similarity.len()).collect();
    let count = count.min(order.len().saturating_sub(1));
    if count == 0 || order.is_empty() {
        return Ok(vec![]);
    }
    order.select_nth_unstable_by(count - 1, |&a, &b| similarity[b].total_cmp(&similarity[a]));
    let mut top: Vec<usize> = order[..count].to_vec();
    top.sort_by(|&a, &b| similarity[b].total_cmp(&similarity[a]));
    Ok(top.into_iter().map(|i| (i, similarity[i])).collect())
}

/// Token text for each row, when the matrix has one row per vocabulary entry.
pub fn row_labels(tokens: Option<&[String]>, rows: usize) -> Option<Vec<String>> {
    let readable = Readable::default();
    for_rows(tokens, rows).map(|t| t.iter().map(|s| readable.show(s)).collect())
}

/// Tensors with one row per token: the embedding table and its relatives, best guess first.
pub fn vocabulary_tables<'a>(source: &'a dyn Source, tokens: Option<&[String]>) -> Vec<&'a TensorInfo> {
    let mut tables: Vec<&TensorInfo> = source
        .tensors()
        .iter()
        .filter(|t| t.shape.len() == 2 && t.readable && for_rows(tokens, t.shape[0] as usize).is_some())
        .collect();
    tables.sort_by_key(|t| {
        let low = t.name.to_lowercase();
        (EMBEDDING_HINTS.iter().position(|h| low.contains(h)).unwrap_or(EMBEDDING_HINTS.len()), t.name.len())
    });
    tables
}

fn ranked(scores: &[f64], tokens: &[String], largest: bool) -> Json {
    let readable = Readable::default();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        let o = scores[a].partial_cmp(&scores[b]).unwrap_or(std::cmp::Ordering::Equal);
        if largest {
            o.reverse()
        } else {
            o
        }
    });
    Json::Array(
        order
            .into_iter()
            .take(TOKENS_SHOWN)
            .map(|i| obj! { "row" => i, "token" => tokens.get(i).map(|t| readable.show(t)).unwrap_or_default(), "score" => scores[i] })
            .collect(),
    )
}

/// One row of a matrix: its numbers, and what it stands for in terms of the model's tokens.
pub fn row_detail(source: &dyn Source, tokens: Option<&[String]>, name: &str, row: u64) -> Result<Json> {
    let info = source.info(name)?;
    if !info.readable {
        bail!("{}", info.note.clone().unwrap_or_else(|| format!("{name} cannot be read.")));
    }
    let (rows, cols) = info.matrix_shape();
    if row >= rows {
        bail!("There is no row {row}.");
    }
    let vector: Vec<f64> = source.read_rows(name, row, 1)?.into_iter().map(|v| v as f64).collect();
    let n = vector.len();
    if n == 0 {
        bail!("Row {row} is empty.");
    }
    // A long row is reduced to the largest-magnitude value in each stretch, so spikes survive.
    let stride = n.div_ceil(PLOT_POINTS).max(1);
    let plotted: Vec<f64> = vector
        .chunks(stride)
        .map(|c| c.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap_or(0.0))
        .map(|v| (v * 1e6).round_ties_even() / 1e6)
        .collect();
    let mut strongest: Vec<usize> = (0..n).collect();
    strongest.sort_by(|&a, &b| vector[b].abs().total_cmp(&vector[a].abs()));
    let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mean = vector.iter().sum::<f64>() / n as f64;
    let std = (vector.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let mut result = obj! {
        "tensor" => name,
        "row" => row,
        "length" => cols,
        "stride" => stride,
        "values" => plotted,
        "norm" => norm,
        "mean" => mean,
        "std" => std,
        "min" => vector.iter().copied().fold(f64::INFINITY, f64::min),
        "max" => vector.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "strongest" => Json::Array(strongest.iter().take(8).map(|&i| obj! { "column" => i, "value" => vector[i] }).collect()),
        "meaning" => obj! { "kind" => "none" },
        "has_vocabulary" => tokens.is_some_and(|t| !t.is_empty()),
    };
    if let Some(named) = for_rows(tokens, rows as usize) {
        result.insert("meaning", obj! { "kind" => "token", "token" => Readable::default().show(&named[row as usize]), "id" => row });
        return Ok(result);
    }
    let tables = vocabulary_tables(source, tokens);
    let direction = tables.iter().find(|t| t.shape[1] == cols);
    let dimension = tables.iter().find(|t| t.shape[1] == rows);
    if let (Some(table), true) = (direction, norm > 0.0) {
        // Cosine similarity between this row and every token's embedding.
        let scores = similarities(source, &table.name, &vector)?;
        let names = for_rows(tokens, scores.len()).unwrap_or_default();
        result.insert(
            "meaning",
            obj! { "kind" => "direction", "table" => table.name.clone(), "toward" => ranked(&scores, &names, true), "away" => ranked(&scores, &names, false) },
        );
    } else if let Some(table) = dimension {
        // This row is dimension number `row` of the embedding space: read that column of the table.
        let (trows, tcols) = table.matrix_shape();
        let mut scores = Vec::with_capacity(trows as usize);
        chunks(source, &table.name, &mut |_, block| {
            scores.extend(block.chunks(tcols as usize).map(|r| r[row as usize] as f64));
            Ok(())
        })?;
        let names = for_rows(tokens, scores.len()).unwrap_or_default();
        result.insert(
            "meaning",
            obj! { "kind" => "dimension", "table" => table.name.clone(), "toward" => ranked(&scores, &names, true), "away" => ranked(&scores, &names, false) },
        );
    }
    Ok(result)
}

/// Project the rows of a matrix to three dimensions with PCA.
pub fn project(source: &dyn Source, tokens: Option<&[String]>, name: &str, progress: &Progress) -> Result<Json> {
    let info = source.info(name)?;
    if !info.readable {
        bail!("{}", info.note.clone().unwrap_or_else(|| format!("{name} cannot be read.")));
    }
    let (rows, cols) = info.matrix_shape();
    if rows < 4 || cols < 3 {
        bail!("A projection needs a matrix with at least 4 rows and 3 columns.");
    }
    progress.update(0.05, "Finding the principal directions")?;
    let count = 3.min(cols as usize).min(rows as usize - 1);
    let (mean, axes, variance) = principal_axes(source, name, count)?;
    let index: Vec<usize> = if rows as usize <= MAX_POINTS {
        (0..rows as usize).collect()
    } else {
        let mut idx: Vec<usize> = (0..MAX_POINTS).map(|i| (i as f64 * (rows - 1) as f64 / (MAX_POINTS - 1) as f64) as usize).collect();
        idx.dedup();
        idx
    };
    progress.update(0.5, "Projecting rows")?;
    let c = cols as usize;
    let (mut x, mut y, mut z, mut norms) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let round = |v: f64| (v * 1e4).round_ties_even() / 1e4;
    let wanted: std::collections::HashSet<usize> = index.iter().copied().collect();
    chunks(source, name, &mut |start, block| {
        for (i, row) in block.chunks(c).enumerate() {
            if !wanted.contains(&(start + i)) {
                continue;
            }
            let mut coords = [0f64; 3];
            for (k, coord) in coords.iter_mut().enumerate().take(count) {
                *coord = row.iter().zip(&mean).zip(axes.row(k)).map(|((&v, &m), &a)| (v as f64 - m) * a).sum();
            }
            x.push(round(coords[0]));
            y.push(round(coords[1]));
            z.push(round(coords[2]));
            norms.push(round(row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()));
        }
        Ok(())
    })?;
    let total: f64 = variance.iter().sum::<f64>();
    let total = if total > 0.0 { total } else { 1.0 };
    let labels = row_labels(tokens, rows as usize);
    Ok(obj! {
        "tensor" => name,
        "method" => "pca",
        "rows" => rows,
        "cols" => cols,
        "shown" => index.len(),
        "explained" => variance.iter().take(3).map(|v| v / total).collect::<Vec<f64>>(),
        "labelled" => labels.is_some(),
        "index" => index.clone(),
        "x" => x,
        "y" => y,
        "z" => z,
        "norm" => norms,
        "label" => labels.map(|l| index.iter().map(|&i| Json::from(l[i].as_str())).collect::<Vec<_>>()),
    })
}
