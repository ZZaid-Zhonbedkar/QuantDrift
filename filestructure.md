# QuantDrift — Repository & File Structure (`filestr.md`)

A complete layout of the **QuantDrift** project, organized cleanly for a hybrid **C + Rust + Python** runtime targeting low-memory, CPU-only systems (4 GB RAM, Xubuntu) under **GNU GPLv3**.

---

## Directory Tree

```text
quantdrift/
├── LICENSE                       # Full GNU GPLv3 license text
├── README.md                     # Project overview, design, and status
├── filestructure.md                    # This file (repository layout & guide)
├── CHANGELOG.md                  # Version history and notable changes
├── .gitignore                    # Ignore target/, .venv/, *.so, __pycache__/
│
├── Cargo.toml                    # Rust crate manifest & dependencies (pyo3, cc)
├── Cargo.lock                    # Locked Rust dependency graph
├── build.rs                      # Compiles kernel/*.c into the Rust crate via `cc`
├── pyproject.toml                # Maturin PEP 518 build config for Python bindings
│
├── assets/                       # Branding & documentation media
│   └── logo.png                  # QuantDrift logo
│
├── kernel/                       # Pure C numerical kernels (no hardware/OS deps)
│   ├── qdrift_kernel.h           # C ABI header shared with Rust FFI
│   ├── qdrift_kernel.c           # Core dispatch, alignment helpers, tile entry points
│   ├── quant_i8.c                # INT8 row/tile quantization & int32 accumulator matmul
│   ├── matmul_f32.c              # FP32 fallback matmul for promoted tiles
│   ├── residual.c                # Fast L2 / max-abs residual error calculators
│   └── test_kernel.c             # Standalone C unit test (compiles with gcc)
│
├── src/                          # Rust core runtime & state management
│   ├── lib.rs                    # Thin PyO3 module entry point & Python exports
│   ├── ffi.rs                    # Unsafe FFI bindings to kernel/qdrift_kernel.h
│   ├── types.rs                  # PrecisionTier, TileId, ErrorStats, RuntimeConfig
│   ├── arena.rs                  # Bounded INT8 and FP32 pre-allocated tile arenas
│   ├── state.rs                  # Per-tile hysteresis promotion/demotion state machine
│   ├── scheduler.rs              # Tile partitioning, routing, and execution loop
│   └── telemetry.rs              # Lightweight in-memory metrics (promotions, drift, RSS)
│
├── tests/                        # Rust integration tests (run via `cargo test`)
│   ├── test_arena.rs             # Bounds checking, reuse, and alignment tests
│   ├── test_hysteresis.rs        # Verify promotion/demotion streak rules (no flickering)
│   └── test_ffi_parity.rs        # Compare C kernel output against naive Rust reference
│
├── python/                       # Python package & evaluation layer
│   └── quantdrift/
│       ├── __init__.py           # Public Python API wrapper
│       ├── runtime.py            # High-level helpers for NumPy arrays & config presets
│       ├── adapter_numpy.py      # Drop-in tiled linear/matmul wrapper for NumPy
│       └── visualizer.py         # Prints ASCII/terminal heatmaps of promoted tiles
│
├── benchmarks/                   # CPU-only benchmarks (4 GB RAM safe)
│   ├── bench_matmul.py           # Uniform FP32 vs. Uniform INT8 vs. QuantDrift
│   ├── bench_outlier.py          # Synthetic outlier-channel drift stress test
│   └── bench_memory.py           # Tracks peak RSS memory & tile promotion ratio
│
├── examples/                     # Minimal runnable demos
│   ├── 01_basic_tile.py          # Single tiled matmul with default hysteresis config
│   └── 02_drift_recovery.py      # Shows a tile promoting to FP32, then demoting back
│
└── docs/                         # Technical notes & specifications
    ├── architecture.md           # Deep dive on two-tier execution & memory layout
    ├── hysteresis_math.md        # EWMA residual formulas & threshold tuning guide
    └── gpl_compliance.md         # Notes on GNU GPLv3 linking & source distribution
