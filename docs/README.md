# ModelDive Documentation

## Using ModelDive

- [Project Overview](../README.md) — flagship feature tour, screenshots, and quick start.
- [Native App Guide](../native/README.md) — supported formats (auto-generated), runnable model
  kinds, platform requirements, and CLI usage.
- [HTTP API, MCP & CLI Guide](../native/docs/api_guide.md) and the
  [generated capability reference](../native/docs/api.md).
- [View Controls & Actions Audit](../native/docs/actions_audit.md) (generated).
- [Production Readiness Notes](production.md) — crash reports, logs, settings, safety limits,
  offline use, permissions, accessibility, and measured startup / memory profiles.
- [License](../LICENSE) — MIT License.

## Contributing & Architecture

- [Contributing Guide](../CONTRIBUTING.md), [Code of Conduct](../CODE_OF_CONDUCT.md),
  [Security Policy](../SECURITY.md), [Sponsoring ModelDive](../SPONSORS.md), and
  [Changelog](../CHANGELOG.md).
- [Architecture](../native/ARCHITECTURE.md) — workspace crate map and guides for adding views,
  format readers, runners, operators, languages, and Build blocks.
- **Local Verification**: `scripts/check_all.sh` (`--quick`, `--no-cross`); CI workflows in
  `.github/workflows/native.yml` and `.github/workflows/release.yml`.
- **Table Sync**: `python3 -I scripts/gen_readme_tables.py` regenerates the format and model-kind
  tables in `native/README.md`.
