//! A small 2-D picture of a tensor, for drawing as a heatmap.

use modeldive_core::{obj, Json, Result, Source};

const SIDE: usize = 128;

fn block_starts(length: usize, side: usize) -> Vec<usize> {
    let step = length.div_ceil(side).max(1);
    (0..length).step_by(step).collect()
}

/// Reduce a matrix to at most `side × side` blocks holding the mean |value| of each.
/// Signed weights average out to nothing, which is why blocks show magnitude.
pub fn mean_abs_blocks(source: &dyn Source, name: &str, side: usize) -> Result<(usize, usize, Vec<f64>)> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let (rows, cols) = (rows as usize, cols as usize);
    let row_starts = block_starts(rows, side);
    let col_starts = block_starts(cols, side);
    let mut values = vec![0f64; row_starts.len() * col_starts.len()];
    for (i, &start) in row_starts.iter().enumerate() {
        let stop = row_starts.get(i + 1).copied().unwrap_or(rows);
        let block = source.read_rows(name, start as u64, (stop - start) as u64)?;
        let mut column_means = vec![0f64; cols];
        for r in 0..stop - start {
            for (c, mean) in column_means.iter_mut().enumerate() {
                *mean += (block[r * cols + c] as f64).abs();
            }
        }
        let n = (stop - start) as f64;
        for (j, &cs) in col_starts.iter().enumerate() {
            let ce = col_starts.get(j + 1).copied().unwrap_or(cols);
            let sum: f64 = column_means[cs..ce].iter().sum();
            values[i * col_starts.len() + j] = sum / n / (ce - cs) as f64;
        }
    }
    Ok((row_starts.len(), col_starts.len(), values))
}

/// The "Heatmap" analysis: values for small matrices, block magnitudes for large ones.
pub fn analyze(source: &dyn Source, name: &str) -> Result<Json> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let (rows, cols) = (rows as usize, cols as usize);
    let (mode, out_rows, out_cols, values) = if rows <= SIDE && cols <= SIDE {
        let v = source.read_range(name, 0, (rows * cols) as u64)?;
        ("values", rows, cols, v.into_iter().map(|x| x as f64).collect::<Vec<_>>())
    } else {
        let (r, c, v) = mean_abs_blocks(source, name, SIDE)?;
        ("mean_abs", r, c, v)
    };
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let round = |v: f64| (v * 1e6).round_ties_even() / 1e6;
    Ok(obj! {
        "mode" => mode,
        "rows" => out_rows,
        "cols" => out_cols,
        "source_rows" => rows,
        "source_cols" => cols,
        "min" => finite.iter().copied().reduce(f64::min),
        "max" => finite.iter().copied().reduce(f64::max),
        "values" => values.into_iter().map(round).collect::<Vec<f64>>(),
    })
}
