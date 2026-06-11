# ForthCUDA-SensorAnalytics

**GPU-accelerated batch statistics for industrial sensor streams, orchestrated from Forth.**

## Overview

Industrial IoT and manufacturing monitoring systems produce high-frequency sensor
streams—temperature, pressure, vibration—at rates that overwhelm single-threaded
CPU aggregation. Domain engineers value Forth for its interactive, stack-based
scripting: metrics and control logic can be prototyped without recompilation
cycles. However, computing batch statistics over millions of readings on the CPU
introduces unacceptable latency in near-real-time pipelines.

This project demonstrates a practical hybrid solution. Forth remains the
high-level orchestration and scripting layer while NVIDIA CUDA delivers the
parallel throughput required for production-scale batch statistics. A single
C-compatible API function hides all GPU resource management, giving the Forth
layer a clean, safe interface to GPU-accelerated computation.

## Architecture

```
┌──────────────────────────────────────┐
│  Forth scripting layer (GForth)      │
│  sensor_analytics.fs                 │
│    ↓ C-library FFI                   │
├──────────────────────────────────────┤
│  C interface: compute_mean_and_std() │
│  libcudafirth.so                     │
│    ↓ kernel launches                 │
├──────────────────────────────────────┤
│  CUDA kernels                        │
│  • reduce_sum_kernel  (shared-mem    │
│    parallel reduction + atomicAdd)   │
│  • square_kernel (grid-stride loop)  │
└──────────────────────────────────────┘
```

The Forth script allocates a sensor data buffer, fills it with simulated
temperature readings, and calls `compute_mean_and_std` through GForth's
`c-library` FFI. The C interface performs all `cudaMalloc`, `cudaMemcpy`,
kernel launches, and cleanup internally—no device pointers are ever exposed
to the Forth layer.

## CUDA Techniques Demonstrated

| Technique | Where |
|---|---|
| Shared-memory parallel reduction | `reduce_sum_kernel` — per-block tree reduction in shared memory, final accumulation via `atomicAdd` |
| Grid-stride loops | Both kernels — handles arbitrary input sizes independent of grid dimensions |
| Coalesced global memory access | `square_kernel` — consecutive threads access consecutive addresses |
| Kernel launch overhead management | Single API call batches four kernel launches, amortizing host↔device transfer cost |
| Robust resource cleanup | `compute_mean_and_std` uses goto-based cleanup to free GPU memory on any error path |

## Prerequisites

- Linux (tested on Ubuntu 20.04+)
- NVIDIA CUDA Toolkit 10.0+ (runtime and `nvcc`)
- An NVIDIA GPU with compute capability ≥ 6.0
- GForth 0.7.3+

## Build

```bash
make
```

To target a specific GPU architecture (default: `sm_60`):

```bash
make CUDA_ARCH=sm_75
```

## Run

```bash
LD_LIBRARY_PATH=. gforth forth/sensor_analytics.fs
```

## Expected Output

```
=== ForthCUDA-SensorAnalytics ===
Industrial Sensor Batch Statistics Demo

Sensor readings : 2097152
Simulated range : ~25.0 °C baseline with ±5 °C noise

--- GPU-accelerated (CUDA) ---
Mean temperature : 25.0002 °C
Std deviation    : 2.8870 °C
GPU elapsed      : 18 ms

--- CPU reference (pure Forth) ---
Mean temperature : 25.0002 °C
Std deviation    : 2.8870 °C
CPU elapsed      : 1247 ms

Speedup: ~69x
```

*(Exact values and timings depend on hardware. The GPU path typically shows
one to two orders of magnitude speedup over the pure-Forth CPU loop on
datasets of this size.)*

## Integration Notes

In a production monitoring pipeline, this component would sit between the
data acquisition layer (e.g., MQTT broker ingesting sensor packets) and
the alerting/visualization layer. The Forth scripting interface allows
process engineers to interactively adjust batch sizes, add derived metrics,
or chain additional analytics words without touching C or CUDA code. The
shared library can equally be called from C, Python (via ctypes), or any
other FFI-capable language in the pipeline.

## Skills Demonstrated

| Job Requirement | Demonstrated Here |
|---|---|
| **CUDA architecture** | Shared-memory reduction, grid-stride loops, coalesced access, atomicAdd, kernel launch configuration, device memory lifecycle |
| **Forth syntax & FFI** | GForth `c-library` / `c-function` binding, stack-effect documentation, idiomatic Forth control flow, `utime`-based benchmarking |
| **Hybrid system design** | Clean C API boundary isolating GPU complexity from the scripting layer |
| **Performance engineering** | Quantitative CPU vs. GPU comparison on a realistic workload size |

## License

MIT
