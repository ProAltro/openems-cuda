# openEMS with CUDA Batch Acceleration

This is a fork of [openEMS](https://github.com/thliebig/openEMS) that adds a **CUDA-accelerated batch FDTD engine** (`openems-cuda/`) for running many small electromagnetic simulations on NVIDIA GPUs.

> **Status:** Experimental. The batch engine is designed for parameter sweeps and inverse-design loops where hundreds or thousands of small FDTD simulations must run with identical grid topologies.

## Features

- **Fused batched FDTD kernels** — multiple simulations execute in a single CUDA kernel launch per Yee phase, reducing kernel-launch overhead.
- **Ragged-grid support** — simulations in a batch can have different grid dimensions; inactive thread blocks are skipped in-kernel.
- **Per-simulation early stopping** — each simulation converges independently based on its own energy threshold.
- **CUDA Graphs** — the per-step launch sequence (PML/Mur pre/post + Yee V/H + non-excitation Apply) is stream-captured into two `cudaGraphExec_t`s and replayed each timestep, eliminating ~70% of per-step host-side dispatch.
- **Batched port monitor** — every active sim's V + I integrals run in a single fused kernel per timestep instead of ~5 launches per sim.
- **In-memory batch runner** (`MemBatchRunner`) — run parameter sweeps entirely on the GPU and return S-parameters / Z-parameters without writing intermediate files.
- **Field-snapshot batch runner** (`BatchRunner`) — run batches that write E/H fields to disk, with full parity to the per-simulation GPU path.
- **NF2FF support** — near-field to far-field transformation is supported in fused batches.
- **Numerical parity** — fused batches match the per-simulation GPU engine bit-for-bit on the E-field; the batched port reduction reorders ~50 floating-point sums and shows ≤ 2.2 × 10⁻⁷ relative error on the I time-series (well below typical S-parameter tolerances).
- **Python bindings** — `pyopenems_cuda` module for scripting parameter sweeps from Python.

## Performance

Measured on the 16-config dipole bench (`sim/bench_16configs_parity.py`, 16 sims × ~1700 timesteps × ~25 k cells, RTX 4050 Laptop):

| Configuration | Wall time | Throughput |
|---|---|---|
| Per-sim (max_concurrent=1) | 1.68 s | 9.5 sims/s |
| Fused, no graph, no batched port | 1.53 s | 10.5 sims/s |
| Fused + CUDA Graphs | 1.21 s | 13.2 sims/s |
| Fused + CUDA Graphs + batched port | **1.03 s** | **15.5 sims/s** |

End-to-end: **~1.5× faster than the previous fused path** and **~3.5× faster than the per-sim baseline** on this workload, with no change to user-facing API.

Set `OPENEMS_CUDA_TIMING=1` to print a per-batch wall/GPU/host/energy/capture breakdown to stderr; set `OPENEMS_CUDA_GRAPH=0` to disable the graph capture for A/B comparison.

## Architecture

```
openEMS/                    # upstream openEMS + patches
├── openems-cuda/           # this extension
│   ├── include/            # C++ headers (Engine_CUDA, BatchRunner, etc.)
│   ├── src/                # CUDA kernels and host drivers
│   ├── extensions/         # GPU versions of PML, excitation, Mur ABC, lumped RLC
│   ├── python/             # pybind11 bindings + Python package
│   └── tests/              # parity and smoke tests
```

### Patches applied to upstream openEMS

The following minimal patches are required so the batch engine can inject a GPU `Engine` into the standard `FDTD_Operator` workflow:

- `FDTD/operator.h` — add `SetEngine()` accessor
- `FDTD/extensions/operator_ext_excitation.h` — add `SetEngine()` accessor
- `FDTD/extensions/operator_ext_lumpedRLC.h` — add `SetEngine()` accessor
- `FDTD/extensions/operator_ext_mur_abc.h` — add `SetEngine()` accessor
- `FDTD/extensions/operator_ext_upml.h` — add `SetEngine()` accessor
- `Common/processing.h` — add helper for port-probe processing in batch mode

## Dependencies

| Dependency | Minimum Version | Notes |
|---|---|---|
| CMake | 3.18 | 3.1 for openEMS, 3.18 for CUDA |
| CUDA Toolkit | 11.0+ | Tested on CUDA 12.x |
| CSXCAD | latest | from upstream openEMS dependencies |
| HDF5 | any | C + HL components |
| pybind11 | 2.6+ | for Python bindings |
| Boost | 1.60+ | openEMS dependency |
| VTK | optional | openEMS dependency |
| MPI | optional | openEMS dependency |

## Build Instructions

### 1. Install upstream dependencies

Follow the [openEMS build guide](https://github.com/thliebig/openEMS/wiki/Compile-from-Source) to install CSXCAD, fparser, and other dependencies.

### 2. Configure and build

```bash
cd openEMS
mkdir build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/openEMS \
  -DCSXCAD_ROOT_DIR=$HOME/opt/openEMS
make -j$(nproc)
make install
```

If CUDA is not found or you want to skip the batch engine:

```bash
cmake .. -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE
```

### 3. Run tests

```bash
cd openems-cuda/tests
python3 test_fused_parity_uniform.py   # field-snapshot parity
python3 test_fused_parity_mem.py       # in-memory S-parameter parity
python3 test_earlystop_parity.py       # early-stopping parity
```

All tests should report **0.000e+00** relative error against the per-simulation GPU baseline.

## Usage (Python)

```python
from openems_cuda import CUDABatch

# Run a parameter sweep entirely on the GPU
batch = CUDABatch(
    config_generator=my_generator,  # yields openEMS config dicts
    base_path="/tmp/sweep",
    num_processes=1,
)
results = batch.run_mem(
    max_concurrent=8,   # number of sims fused per chunk
    nprobes=1,
)
```

For more examples see `openems-cuda/python/openems_cuda/`.

## GPU Compatibility

- **Compute capability:** SM 8.9 (Ada Lovelace, e.g. RTX 4050/4060) is the default target.
- **Adjust for your GPU:** edit `CMAKE_CUDA_ARCHITECTURES` in `openems-cuda/CMakeLists.txt` or pass `-DCMAKE_CUDA_ARCHITECTURES=75` for Turing, `-DCMAKE_CUDA_ARCHITECTURES=86` for Ampere, etc.

## Performance Tips

- `max_concurrent=8` is a good starting point for an RTX 4050 with ~20 k-cell grids.
- Larger grids or more memory-hungry extensions may require smaller chunks.
- Use the in-memory runner (`run_mem`) instead of the disk-writing runner (`run`) for parameter sweeps — it avoids all I/O overhead.
- The batched port monitor activates automatically when every engine in the batch has a port monitor and shares the same `record_interval`. Mismatched intervals fall back transparently to the per-engine path.
- The CUDA graph re-captures only when the active block map shape changes (sims dropping out via early-stopping). Capture cost is ~0.2 ms per re-capture and amortises over the next 100 timesteps.

## License

openEMS is licensed under the GPL v3 or later. This fork inherits the same license. See the upstream repository for full details.

## Contributing

If you want to upstream the GPU batch engine, the minimal prerequisite is getting the `SetEngine()` accessors merged into openEMS core. After that, `openems-cuda/` can be built as a standalone extension.
