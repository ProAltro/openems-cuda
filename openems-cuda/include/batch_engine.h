#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>

// ── CUDA error checking macro ────────────────────────────────────────────────
#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            throw std::runtime_error(cudaGetErrorString(_e));                   \
        }                                                                       \
    } while (0)
#endif

// ── Device-side batch state types ────────────────────────────────────────────
// These are POD so they can be passed to kernels by value (constant memory)
// or copied host→device with cudaMemcpyAsync.

struct BlockTask {
    uint32_t sim_idx;
    uint32_t tile_x, tile_y, tile_z;
};

struct BatchSimSlot {
    float*   volt[3];   // d_volt for components 0..2
    float*   curr[3];
    const float* vv[3]; // operator coeffs (read-only)
    const float* vi[3];
    const float* ii[3];
    const float* iv[3];

    uint32_t Nx, Ny, Nz;
    uint32_t numTS;
    uint8_t  active;       // 0 = converged / disabled
    uint8_t  _pad[3];      // explicit alignment to 4 bytes
};

struct BatchState {
    BatchSimSlot* sims;        // device array, length num_sims
    BlockTask*    block_map;   // device array, length total_blocks
    uint32_t      num_sims;
    uint32_t      total_blocks;
};

// ── Host-side companion that owns device memory ──────────────────────────────

struct BatchStateHost {
    // Device-resident structs
    BatchState  dev;
    BatchSimSlot* host_slots = nullptr;   // pinned host mirror of dev.sims
    BlockTask*    host_block_map = nullptr; // pinned host buffer for block_map

    // Pinned host buffer for per-sim energy (Phase 4)
    float* h_per_sim_energy_pinned = nullptr;
    float* d_per_sim_energy = nullptr;

    // CUDA event for energy-readback sync point
    cudaEvent_t energy_evt = nullptr;

    // Bookkeeping for early stopping (Phase 4)
    std::vector<float> peak_energy;
    std::vector<float> last_energy;
    std::vector<unsigned int> peak_step;
    std::vector<unsigned int> converged_step;
    std::vector<unsigned int> last_check_ts;
    std::vector<bool> converged;
    std::vector<float> thresholds;
    bool all_converged = false;

    // Capacity tracking for block_map (so we can grow without realloc every time)
    uint32_t block_map_capacity = 0;

    // Constructor / destructor manage cudaMalloc / cudaFree.
    explicit BatchStateHost(uint32_t num_sims);
    ~BatchStateHost();

    // Helpers
    void alloc_block_map(uint32_t total_blocks);
    void upload_slots_async(cudaStream_t stream);
    void upload_block_map_async(cudaStream_t stream);
    void set_all_active();
};

// ── Launcher helpers (exposed so runners can build custom loops) ─────────────
void launch_update_voltages_batch(const BatchState& bs, cudaStream_t stream);
void launch_update_currents_batch(const BatchState& bs, cudaStream_t stream);
void launch_energy_reduce_batch(const BatchState& bs, float* d_out, cudaStream_t stream);
bool update_active_flags_host(BatchStateHost& bsh, unsigned int current_ts);
void build_block_map_uniform(BatchStateHost& bsh,
                             uint32_t Nx, uint32_t Ny, uint32_t Nz,
                             cudaStream_t stream);
void build_block_map_ragged(BatchStateHost& bsh, cudaStream_t stream = 0);

// ── Public entry point ───────────────────────────────────────────────────────
//
// Runs a fused batch for nsteps.  The stream is the shared stream on which
// all batched kernels are launched.
//
// Phase 1: simple loop, no extensions, no early stopping.
// Phase 3+: extensions (PML, port monitor) integrated.
// Phase 4+: per-sim early stopping via energy monitor.
bool run_batch_fused(BatchStateHost& bsh, uint32_t nsteps, cudaStream_t stream);

class Engine_CUDA;

// Extended driver that also calls per-sim extension methods and port recording.
bool run_batch_fused_engines(BatchStateHost& bsh,
                             const std::vector<Engine_CUDA*>& engines,
                             uint32_t nsteps, cudaStream_t stream);
