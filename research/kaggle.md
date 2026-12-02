# Kaggle integration (2026-11-25)

Endpoints checked live without credentials (generic User-Agent), 2026-11-25:
- Work: `GET /api/v1/datasets/list?search=&sortBy=&filetype=&license=&page=`, `/datasets/view/{o}/{s}`, `/datasets/list/{o}/{s}[?datasetVersionNumber=]`, `/datasets/metadata/{o}/{s}`, `/datasets/download/{o}/{s}/{file}` (302 to signed storage.googleapis.com URL, 3-day expiry, 206 ranges with etag), `/models/list?search=&sortBy=&owner=&pageSize=`, `/models/{o}/{m}/get`, `/models/{o}/{m}/{f}/{v}/{N}/files`, `/models/…/{N}/download/{path}` (302 to per-file storage; without `/{path}` → `bundle/archive.tar.gz`).
- Refused without credentials: `/competitions/list` and `/competitions/data/list/{c}` (401 Unauthenticated); gated model files e.g. Gemma (403 "Permission denied").
- `models/list` has no framework filter (400 "Invalid field 'framework'"); filtered client-side.
Downloaded for real: Iris.csv (5 KB), mobilenet-v2 035-128 saved_model.pb + variables.index (~1.3 MB); variables data opened header-only (0 bytes fetched).
Needs the user's key to test: competitions (rules accepted / not), licence-accepted models, private datasets, authenticated downloads against kaggle.com (mock-tested only).
