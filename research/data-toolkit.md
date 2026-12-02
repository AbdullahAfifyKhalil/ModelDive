# Data toolkit, round one (ROADMAP 6q) — 2026-11-25

Native data processing in `native/crates/core/src/datatk/` (see ARCHITECTURE.md "Data toolkit").

## Reference checks
`research/test-models/make_datatk.py` (repo .venv: pandas 3.1.1, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1) writes a 240-row fixture and reference values. `cargo test -p modeldive-core datatk`: 15 tests pass. Agreement: describe/skew/kurt ≤1e-10 rel., Pearson/Spearman/Kendall ≤1e-10, Cramér's V and MI ≤1e-12, fillna mean/median/ffill/interpolate exact, KNNImputer(k=3) ≤1e-10, IQR outlier count, StandardScaler/MinMax/Robust ≤1e-10, get_dummies column order, OrdinalEncoder, pd.cut/qcut labels, groupby (mean/count/size/nunique/std/median), merge left/inner/outer, pivot_table, melt, rolling/grouped rolling/rank/pct_change/cumsum, two filter expressions, stable multi-key sort, np.histogram auto bins, probplot, gaussian_kde, norm.ppf, stratified split per-class counts = sklearn train_test_split.
The exported pandas script of a 9-step recipe reproduced the native result to 1e-15.

## 1.5 M-row run (synthetic local CSV, 75.8 MB, 8 columns; `native/.work/datatk/make_big.py`)
Apple Silicon, release build, wall / peak RSS:
- in-memory profile: 3.2 s (read 0.73 s) / 942 MB
- streamed whole-file profile: 1.2 s / 92 MB (Parquet copy, 12 row groups: 3.5 s / 232 MB)
- streamed 8-step recipe (filter, mean fill, PII redact, standardise, one-hot, date parts, dedup, split; 4 passes): 5.3 s / 260 MB → 1 431 179 rows
- same recipe as the exported pandas script: 5.2 s / 739 MB; outputs identical (max |diff| 4e-13) except the random split (different RNG; shares 0.800/0.100/0.100 both).

## Limits / approximations
Streamed quantiles (median fill, robust scaling, IQR, qcut) come from a 100 000-value sample; streamed distinct counts cap at 200 000; Kendall on ≤3 000 rows; KNN impute ≤50 000 rows, label noise ≤20 000 rows (O(n²)); NFKC covers common compatibility forms only; PII scanners are heuristics (Python export uses regex approximations); split/sample/balance draws differ from NumPy's RNG; target encoding is an m-estimate (not sklearn's cross-fitted TargetEncoder); near-dup export uses exact Jaccard instead of MinHash LSH.

# Round two — 2026-11-25

`research/test-models/make_datatk2.py` (Pillow 12.3, SciPy 1.18, scikit-learn 1.9; librosa and imagehash are not installed, so their algorithms are re-implemented in NumPy/scipy.fft from their source definitions) → `testdata/reference2.json`; `cargo test -p modeldive-core datatk` = 30 tests pass (15 new).
- Pillow `resize`: bit-exact (max diff 0) for nearest/box/bilinear/hamming/bicubic/lanczos at 3 sizes; `convert("L")` exact; HSV and YCbCr within 1 level. Our PNG reader decodes Pillow's compressed RGB/RGBA PNGs exactly.
- Sharpness = `ndimage.laplace(...).var()` ≤1e-9 rel.; a/d/pHash equal imagehash's algorithm.
- `resample_poly` (22050→16000, 3/2) ≤1e-5 of peak (f32 samples); trim bounds exact; Slaney mel filters ≤1e-9; mel frame and MFCC ≤1e-6 of the frame's max vs the NumPy librosa re-implementation (not librosa itself).
- KS D ≤1e-12, asymptotic p = `kstwobign.sf` ≤1e-10 (scipy's default exact/`kstwo` p-values are not reproduced); χ² contingency incl. Yates, χ² sf ≤1e-10; PSI exact.
- LOF = sklearn `negative_outlier_factor_` ≤1e-9; isolation forest uses our RNG: Spearman vs sklearn > 0.9, planted outliers ≥7/8 in top 8. IterativeImputer (BayesianRidge, 10 rounds) max diff < 1e-6.
- Parquet (2 row groups) and Arrow (2 batches) files read by pyarrow 26 with equal values and types (double/string/bool/timestamp[us, UTC]); WebDataset shards are valid ustar.
Limits: decoding non-PNG/PPM/WAV needs macOS (engine); embedding dedup not run against a real encoder here; isolation forest not draw-identical to sklearn; LOF/label noise O(n²) ≤20 000 rows; parse_units has a fixed unit table.
