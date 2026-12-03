# Restructure cleanup status

The old cleanup inventory described the pre-layered repository and is
superseded by the current package layout. Runtime code lives under
`src/accompaniment/`; web assets are in `web/`; Colab notebooks are in
`notebooks/`. The current architecture and run procedures are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/RUNNING.md](docs/RUNNING.md).

Phase 9 removes compatibility-only modules and wrapper scripts only after
checking imports in tests, scripts, notebooks, and current documentation.
Research implementations and their installed CLI entry points remain.
