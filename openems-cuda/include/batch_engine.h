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

// ── Batched port monitor ─────────────────────────────────────────────────────
// Replaces the per-engine `for (engines) port_monitor->Record()` loop (which
// launches ~5 kernels per engine per timestep) with a single fused launch
// that walks every active sim's port geometry and writes one V+I sample to
// each sim's own time-series buffer.

struct BatchPortSlot {
    const unsigned int* d_volt_pos;     // [5*n_volt] = {i,j,k,comp,sign}
    const unsigned int* d_curr_edges;   // [5*n_curr]
    const float* volt_field;            // sim's d_volt[0]
    const float* curr_field;            // sim's d_curr[0]
    float*       d_volt_ts;             // sim's V time series
    float*       d_curr_ts;             // sim's I time series
    uint32_t n_volt;
    uint32_t n_curr;
    uint32_t Nx, Ny, Nz;
    uint8_t  active;
    uint8_t  _pad[3];
};

struct BatchPortState {
    BatchPortSlot* sims;        // device array, length num_sims
    uint32_t       num_sims;
    uint32_t       sample_idx;  // next slot in each sim's d_volt_ts/d_curr_ts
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
    std::vector<unsigned int> min_stop_ts;
    std::vector<bool> converged;
    std::vector<float> thresholds;
    bool all_converged = false;

    // Capacity tracking for block_map (so we can grow without realloc every time)
    uint32_t block_map_capacity = 0;

    // ── Timing accumulators (filled when OPENEMS_CUDA_TIMING=1) ──────────────
    bool     timing_enabled        = false;
    double   t_total_ms            = 0.0;   // wall time inside run_batch_fused_engines
    double   t_chunks_gpu_ms       = 0.0;   // sum of GPU-side per-chunk inner loop
    double   t_energy_reduce_ms    = 0.0;   // GPU energy-reduce + sync per chunk
    double   t_host_overhead_ms    = 0.0;   // host work between chunks (active flag updates etc.)
    double   t_capture_ms          = 0.0;   // time spent stream-capturing graphs
    uint32_t n_chunks              = 0;
    uint32_t n_steps_executed      = 0;
    uint32_t n_graph_captures      = 0;
    uint32_t n_graph_launches      = 0;
    uint32_t n_fallback_steps      = 0;     // steps run without graph (capture disabled or extensions changed)

    // ── Batched port monitor state ───────────────────────────────────────────
    // Built once before the inner loop runs, then used in place of the
    // per-engine Record() loop.  When `port_batch_valid` is false, the runner
    // falls back to the original per-engine path (e.g. when port_interval
    // differs across sims).
    BatchPortState  port_batch_dev{nullptr, 0, 0};
    BatchPortSlot*  port_batch_host_pinned = nullptr;   // pinned mirror
    bool            port_batch_valid = false;
    std::vector<class CUDAPortMonitor*> port_batch_monitors;  // for AdvanceSampleCount
    std::vector<uint32_t> port_batch_sim_indices;  // port slot -> sim slot

    // ── CUDA Graph state (per-step launch sequence, split around excitation) ─
    // Graph A: everything that produces the new E-field except excitation
    //          (PML/Mur pre-V, Yee V, PML/Mur post-V, non-exc Apply2Voltages).
    // Graph C: everything that produces the new H-field except excitation
    //          (PML pre-C, Yee H, PML post-C, non-exc Apply2Current).
    // Excitation runs as plain async launches between A and C, and after C,
    // because its kernel arg list embeds numTS literally.
    cudaGraph_t       graph_A          = nullptr;
    cudaGraph_t       graph_C          = nullptr;
    cudaGraphExec_t   graph_A_exec     = nullptr;
    cudaGraphExec_t   graph_C_exec     = nullptr;
    bool              graph_dirty      = true;   // needs (re)capture before next use
    bool              graph_enabled    = true;   // can be turned off via env

    // Constructor / destructor manage cudaMalloc / cudaFree.
    explicit BatchStateHost(uint32_t num_sims);
    ~BatchStateHost();

    // Helpers
    void alloc_block_map(uint32_t total_blocks);
    void upload_slots_async(cudaStream_t stream);
    void upload_block_map_async(cudaStream_t stream);
    void set_all_active();

    // Drop the cached graph so the next chunk re-captures (call after any
    // change to active flags, block_map shape, or engine extension chain).
    void invalidate_graph();
    void destroy_graph();

    // Print one-line breakdown to stderr.  No-op if timing_enabled=false.
    void print_timing_summary() const;
};

// ── Launcher helpers (exposed so runners can build custom loops) ─────────────
void launch_update_voltages_batch(const BatchState& bs, cudaStream_t stream);
void launch_update_currents_batch(const BatchState& bs, cudaStream_t stream);
void launch_energy_reduce_batch(const BatchState& bs, float* d_out, cudaStream_t stream);

// One launch: every active sim records one V + one I sample at sample_idx.
void launch_port_record_batch(const BatchPortState& bps, cudaStream_t stream);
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
