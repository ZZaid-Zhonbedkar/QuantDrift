# QuantDrift
<img src = "assets/Quantdrift-logo.png">

**QuantDrift** is a pure-software, two-tier precision execution runtime for running AI and tensor workloads on low-memory, CPU-only machines.

It replaces uniform, all-or-nothing quantization with **adaptive, tile-level precision escalation**. Most of your workload runs in compact `INT8` to keep RAM usage and CPU cache pressure low, while the runtime continuously monitors local numerical error and promotes only the specific tiles or channels that actually need `FP32` precision—then demotes them back once the error settles.

---

## The Problem

Running neural networks or matrix-heavy AI workloads on constrained hardware (such as a 4 GB RAM laptop with no GPU) forces a harsh trade-off:

* **Full precision (`FP32`)** preserves accuracy, but bloats memory bandwidth, fills CPU caches quickly, and pushes small systems into swap.
* **Uniform low-bit quantization (`INT8` / `INT4`)** saves memory and speeds up CPU math, but degrades accuracy uniformly—even though numerical sensitivity is rarely uniform across a layer or tensor. A single outlier channel or shifting activation distribution can ruin an entire output while the other 95% of the tensor behaves cleanly in low precision.

---

## How QuantDrift Works

QuantDrift sits beneath your model or tensor pipeline as a lightweight execution layer. It splits matrix and tensor operations into **fixed-size tiles** and runs a closed-loop precision manager on every pass:

1. **Default Low-Precision Path (`INT8`)**  
   Every tile starts in quantized `INT8` using fast `int32` accumulators. This keeps the working set small enough to stay inside CPU cache and well within a strict RAM budget.

2. **Continuous Residual Monitoring**  
   QuantDrift tracks the local quantization error per tile (using smoothed residual norms against a configurable error budget) rather than assuming a static offline calibration will hold forever.

3. **Selective Promotion with Hysteresis**  
   When a tile's smoothed error crosses an upper threshold (`epsilon_high`) for a configured number of consecutive steps (`k`), only that tile is promoted to `FP32`. When its error falls back below a lower recovery threshold (`epsilon_low`) for `m` consecutive steps, it is demoted back to `INT8`. Hysteresis prevents tiles from rapidly flickering between precision tiers and wasting compute.

4. **Bounded Memory Arenas**  
   `INT8` and `FP32` tile buffers live in separate, pre-allocated arenas so memory growth remains predictable and fragmentation is avoided on long-running sessions.

---

## Design Philosophy

* **Strictly software:** Zero hardware dependencies, zero firmware, and zero device-specific plugins. Built solely for standard user-space CPUs.
* **Low-resource first:** Engineered to operate comfortably inside a 4 GB RAM desktop environment without GPUs, swap thrashing, or heavy runtime overhead.
* **Hybrid architecture:** Low-level C kernels handle tight, cache-friendly inner math loops; Rust manages safe memory arenas, tile state, and hysteresis transitions; Python provides a clean frontend for testing, benchmarking, and integration with NumPy or CPU-based ML workflows.
* **Composable, not monolithic:** Designed as a focused runtime building block that can plug into larger software AI systems wherever memory efficiency and numerical stability both matter.

---

## Roadmap

The implementation roadmap is maintained in [docs/milestones.md](docs/milestones.md). Milestone 1 is complete: the native kernel foundation, Rust FFI, tiled runtime skeleton, and initial tests are now present. The Python bridge and CLI are scheduled for later milestones after the core execution semantics stabilize.

## Status

QuantDrift is in active early development. The current checkout has a working C/Rust core foundation; packaging, Python integration, telemetry persistence, and CLI features remain under the milestone plan.

---

## License

QuantDrift is free and open-source software licensed under the **GNU General Public License v3.0 (GNU GPLv3)**.  
You are free to use, study, share, and modify this software under the terms of the GPLv3. Any redistributed binaries or derivative works must remain open source under the same license and include the corresponding source code and license notices.
