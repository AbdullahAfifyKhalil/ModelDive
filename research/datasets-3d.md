# Datasets in 3-D (6o), 2026-11-25

Reference checks (300 blob points, 10-D, `native/crates/analysis/tests/manifold.rs`, sklearn 1.x / umap-learn from repo .venv):
- PCA: explained ratios within 1e-4, components |cos| > 0.9999, projections within 1e-3 (up to sign).
- k-means: inertia 2914.642 vs sklearn 2914.642; ARI with truth > 0.99.
- HDBSCAN (min_cluster_size 10, min_samples 5): ARI 1.0000 with sklearn labels.
- t-SNE 3-D: trustworthiness@10 0.976 (exact) / 0.980 (Barnes–Hut) vs sklearn 0.979. Two bugs found on the way: P was 2× (pairs counted once) and the 3-D kernel needs dof = 2 like sklearn.
- UMAP 3-D: trustworthiness 0.959 vs umap-learn 0.965; a/b 1.5766/0.8946 vs 1.5769/0.8951.
Design choices: neighbour methods fit on a sample (≤3k t-SNE, ≤5k UMAP) in PCA-32 space, the rest tied to 5 nearest fitted rows so every step moves the whole cloud (live); PCA start for UMAP instead of spectral; outlier = rank of mean 10-NN distance to fitted rows; near-duplicates cosine ≥ 0.995.

## Round two (2026-11-25), checks in `native/crates/analysis/tests/manifold.rs` + `fixtures/manifold_ref2.json` (`native/.work/data3d2/make_ref2.py`: 2,040 rows, 16-D, six blobs + 40 uniform outliers)
- LOF (k = 20) vs sklearn `LocalOutlierFactor`: worst relative difference 3.5e-7; the 40 planted outliers are the top 40.
- HNSW (M 16, ef_c 100, ef 64): recall@15 0.9952 on 20,000 clustered 32-D rows (0.49 s build+query; exact 0.56 s at that size — HNSW pays off above ~50k).
- UMAP: three differences from umap-learn found and fixed — `n_neighbors` includes the row itself, the optimiser walks each edge in both directions (both COO entries), the start is scaled to 0..10 per axis; plus default epochs 500/200 and no push for coincident negatives. Trustworthiness@10 now 0.9648 vs umap-learn 0.9648 (300 rows) and 0.9497 vs 0.9503 (spectral, mean of 3 seeds, 2,040 rows). Spectral vs PCA start made <0.002 difference on these sets.
- Near-duplicates on a standardised table: cosine ≥ 0.995 is the wrong test (rows near the mean and scaled rows look identical); per-column tolerance 0.01 sd found exactly the 100 planted pairs in 30,100 rows; the 120k table now has 0 groups (round one: 37k rows flagged).
- Rendering: Metal instanced sprites, 120k points 8.2 ms/frame (CPU LOD path 13.8 ms drawing half), 1M points 25.9 ms (≈39 fps).
