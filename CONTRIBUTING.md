# Contributing to ModelDive

Thank you for your interest in contributing to ModelDive!

ModelDive's native application lives in `native/` and is built with a **strict zero-external-crate
philosophy**: every format reader, numerical kernel, neural runner, widget, 3-D stage, HTTP server,
and MCP server is implemented directly inside the workspace (`native/Cargo.lock` lists only the
workspace's own crates). Please preserve this guarantee—pull requests that introduce third-party
crate dependencies cannot be merged.

## Development Setup

1. Install a stable Rust toolchain via [rustup.rs](https://rustup.rs). Nothing else is required to
   compile or run the full native test suite.
   - On **Linux**, install X11 development headers (`libx11-dev` on Debian/Ubuntu, `libX11-devel` on
     Fedora).
2. *(Optional, for parity suites only)* Python 3.10+ with `torch`, `transformers`, and `numpy`
   (`native/tools/parity*.py` verify numeric output against reference libraries).

## Running Local Checks

One command verifies everything before you open a pull request:

```sh
scripts/check_all.sh            # README tables, release build (0 warnings), tests, clippy, cross-checks
scripts/check_all.sh --parity   # plus numeric parity suites against Python reference libraries
scripts/check_all.sh --quick    # fast debug build + tests while iterating
```

All unit and integration tests run **completely offline** using tiny generated fixtures under
`native/crates/*/tests/fixtures`.

## Navigating the Codebase

Read [`native/ARCHITECTURE.md`](native/ARCHITECTURE.md) first. It documents the six workspace
crates (`core`, `analysis`, `engine`, `ui`, `studio`, `cli`) and gives step-by-step guides for:

- **Adding a model format reader** (`native/crates/core/src/readers/`) — remember to run
  `python3 -I scripts/gen_readme_tables.py` if you add an entry to `FORMATS`.
- **Adding a model architecture or runner** (`native/crates/engine/src/family/` and `engine/src/`).
- **Adding an ONNX / graph operator** (`native/crates/engine/src/graph/`).
- **Adding an interactive view or action** (`native/crates/studio/src/views/`) — declare every user
  action with `ActionSpec` so it automatically joins the HTTP API, MCP server, CLI, and Assistant
  (`cli/tests/catalog_guard.rs` enforces this).
- **Adding an interactive algorithm** (`native/crates/studio/src/views/`).
- **Adding or improving a translation** (`native/crates/studio/assets/lang/*.tsv`).

## Pull Request Standards

- **Clean compilation**: zero compiler warnings, `cargo clippy --workspace --release --all-targets -- -D warnings` clean, and `cargo fmt` applied.
- **No panics on untrusted input**: never use `unwrap()`, `expect()`, or `panic!` on paths parsing
  user files or network payloads; return `modeldive_core::Error` so the UI and API report it cleanly.
- **Pure MIT cleanliness**: every new algorithm, table, or asset must be original work or cleanly
  derived from published academic papers / open specifications / MIT-compatible sources. Never copy
  GPL, LGPL, or non-commercial (CC-BY-NC) code or tables.
- **Light, dark, and RTL support**: new UI views must look crisp in both light and dark themes (WCAG
  AA text contrast $\ge 4.5:1$) and route on-screen strings through the translation tables.
- **Offline tests & numeric parity**: new parsers get malformed-input tests; numeric kernels that
  mirror a reference implementation get a parity test.

## Translations

Each language lives in a single tab-separated file (`key<TAB>translation`) under
`native/crates/studio/assets/lang/`. To add a language or improve an existing translation:

1. Copy an existing `.tsv` file (or edit the target language file).
2. Translate the second column while keeping placeholders such as `{0}` unchanged.
3. Open a pull request (or use the *Translation* issue form).

## Good First Issues

Looking for a place to start?
- Check open `[ ]` items in [`native/ROADMAP.md`](native/ROADMAP.md).
- Browse issues labelled `good first issue` on [GitHub](https://github.com/AbdullahAfifyKhalil/ModelDive/issues).
- Open an issue first to discuss large architectural changes before writing lots of code.

## Supporting ModelDive

Not able to write code right now? You can also help ModelDive grow by starring the repository,
sharing it with your team or lab, reporting issues, contributing translations, or backing
development via [GitHub Sponsors](https://github.com/sponsors/AbdullahAfifyKhalil) (see
[`SPONSORS.md`](SPONSORS.md)).

## Licence

By contributing to ModelDive, you agree that your contributions are licensed under the **MIT
License** (see [`LICENSE`](LICENSE)).
