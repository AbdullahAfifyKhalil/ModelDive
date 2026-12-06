## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Verification

- [ ] `scripts/check_all.sh` passes (README tables synced, 0 warnings in release build, all tests pass, clippy clean, cross-checks pass)
- [ ] `scripts/check_all.sh --parity` run for numeric / kernel / reader changes
- [ ] Verified in both Light and Dark themes (and RTL if UI layout changed)

## Checklist

- [ ] **Zero external crates**: `native/Cargo.lock` contains only workspace crates
- [ ] **Pure MIT cleanliness**: no GPL, LGPL, or CC-BY-NC code, tables, or third-party voice/media assets
- [ ] **No panics on untrusted input**: file/network parsing returns `modeldive_core::Error`
- [ ] **Catalog consistency**: new view actions use `ActionSpec` (verified by `cli/tests/catalog_guard.rs`)
- [ ] **Translations**: new UI strings added to `native/crates/studio/assets/lang/*.tsv`
- [ ] **Docs**: `native/ARCHITECTURE.md`, `native/README.md`, or `CHANGELOG.md` updated where applicable
