# Changelog

## [Unreleased]

### Milestone plan

- M01 — Native kernel foundation (**complete**): C kernels, native build script, Rust FFI, and parity coverage.
- M02 — Hysteresis state machine (**complete**): EWMA and consecutive-step promotion/demotion behavior.
- M03 — Bounded tile arenas (**complete**): reusable, capacity-limited storage is integrated into per-tile scheduler execution.
- M04 — Tiled execution scheduler (**complete**): partitioning, routing, and edge tiles.
- M05 — Telemetry model (**complete**): per-tile histories and versioned `.qlog` read/write support.
- M06 — Rust public API (**complete**): structured runtime errors, safe `MatrixView`, and compatible slice-based execution API.
- M07 — PyO3 extension (**complete**): feature-gated `quantdrift._native` module with NumPy `float32` matrix bindings and runtime counters.
- M08 — Python adapter (**complete**): stateful `QuantDriftRuntime`, NumPy validation, and `tiled_matmul` convenience API.
- M09 — Trace format (**complete**): Python trace reader/writer and native runtime `save_trace` support for versioned `.qlog` records.
- M10 — CLI foundation (**complete**): `run`, `step`, `init`, and `license` commands with documented exit codes and `.npy`/`.npz` workload support.
- M11 — Diagnostics: inspect, map, and export commands.
- M12 — Verification workflow: FP32 reference comparisons and error budgets.
- M13 — Memory accounting: RSS and arena high-water measurements.
- M14 — Benchmark suite: reproducible precision and outlier comparisons.
- M15 — Promotion budget: deterministic FP32 admission control.
- M16 — Numerical hardening: invalid-value and overflow defenses.
- M17 — Performance pass: cache layout and profiling regression checks.
- M18 — Packaging and examples: wheels, examples, and installation docs.
- M19 — CI and release checks: automated multi-layer validation.
- M20 — 1.0 readiness: compatibility, release, and maintenance policy.

### Added

- Implemented the first native C kernel layer: FP32 matmul, INT8 matmul with dequantization scales, FP32-to-INT8 quantization, and residual statistics.
- Added Rust FFI declarations, native build wiring, runtime configuration validation, tile state hysteresis, bounded arena primitive, and tiled matmul runtime.
- Added initial Rust tests for hysteresis, arena bounds/reuse, and C/Rust numerical parity.
