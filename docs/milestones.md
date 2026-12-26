# QuantDrift Milestones

This roadmap is the source of truth for project scope. A milestone is complete only when its code, tests, and documentation are present.

| # | Milestone | Deliverable | Status |
|---:|---|---|---|
| 1 | Native kernel foundation | C INT8/FP32 matmul, quantization, residual statistics, Rust build wiring, and parity tests | **Complete** |
| 2 | Hysteresis state machine | Per-tile EWMA, promotion/demotion streaks, threshold validation, and transition tests | **Complete** |
| 3 | Bounded tile arenas | Reusable INT8/FP32 storage with capacity accounting and allocation tests | **Complete** |
| 4 | Tiled execution scheduler | Matrix partitioning, tile routing, edge-tile handling, and scheduler tests | **Complete** |
| 5 | Telemetry model | Step metrics, error histories, transition counters, and serialization format | **Complete** |
| 6 | Rust public API | Stable configuration, runtime errors, safe matrix views, and API documentation | **Complete** |
| 7 | PyO3 extension | Native `quantdrift._native` module with NumPy-safe bindings | **Complete** |
| 8 | Python adapter | High-level tiled matmul API, presets, validation, and Python tests | **Complete** |
| 9 | Trace format | Versioned `.qlog` records for states, errors, and arena usage | **Complete** |
| 10 | CLI foundation | `run`, `step`, `init`, and `license` commands with consistent exit codes | **Complete** |
| 11 | Diagnostics | `inspect`, `map`, and `export` commands for trace analysis | Planned |
| 12 | Verification workflow | FP32 reference comparison, error budgets, and failure reporting | Planned |
| 13 | Memory accounting | RSS sampling, arena high-water marks, and low-memory warnings | Planned |
| 14 | Benchmark suite | Repeatable FP32/INT8/QuantDrift matmul and outlier benchmarks | Planned |
| 15 | Promotion budget | Enforced maximum FP32 tile ratio with deterministic admission policy | Planned |
| 16 | Numerical hardening | Zero/NaN/large-value handling, overflow guards, and adversarial tests | Planned |
| 17 | Performance pass | Cache-aware layouts, compiler flags, profiling notes, and regression thresholds | Planned |
| 18 | Packaging and examples | Maturin wheels, runnable examples, and clean install documentation | Planned |
| 19 | CI and release checks | Linux build matrix, C/Rust/Python tests, formatting, linting, and license checks | Planned |
| 20 | 1.0 readiness | Compatibility policy, complete docs, release checklist, and stable 1.0 artifact | Planned |

## Milestone policy

Each milestone should land as a focused change. Documentation and `CHANGELOG.md` must be updated in the same change.
