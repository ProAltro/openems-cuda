#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <cuda_runtime.h>

#include "engine_cuda.h"

class Operator;

// Holds GPU-side field snapshots after a simulation completes.
struct FieldSnapshot
{
    std::string sim_label;
    unsigned int nsteps_run;
    // Raw volt/curr data downloaded from GPU (N-I-J-K layout).
    std::vector<float> volt;
    std::vector<float> curr;
    uint32_t N, Nx, Ny, Nz;
};

// Internal bookkeeping per queued simulation.
struct SimJob
{
    Engine_CUDA*  engine  = nullptr;
    unsigned int  nsteps  = 0;
    cudaEvent_t   done    = nullptr;
    std::string   label;
};

// Runs multiple Engine_CUDA instances concurrently using one CUDA stream per
// simulation.  Inspired by PyTorch's stream-based async execution model.
//
// Usage:
//   BatchRunner runner(gpu_id=0);
//   runner.add(engine1, nsteps1);
//   runner.add(engine2, nsteps2);
//   runner.dispatch_all();
//   runner.wait_all();
//   auto results = runner.collect();
//
// For large batches, call run_chunked(max_concurrent) which chunks the jobs
// automatically to stay within VRAM limits.
class BatchRunner
{
public:
    explicit BatchRunner(int gpu_id = 0);
    ~BatchRunner();

    // Add a pre-built Engine_CUDA to the queue.
    // engine ownership is NOT transferred; caller must keep Operator alive.
    void add(Engine_CUDA* engine, unsigned int nsteps,
             const std::string& label = "");

    // Launch all queued jobs asynchronously on their streams.
    void dispatch_all();

    // Block until every stream's done event fires.
    void wait_all();

    // Convenience: dispatch_all() + wait_all() + collect() in chunks of
    // max_concurrent simulations.  Appropriate for batches larger than
    // VRAM can hold simultaneously.
    std::vector<FieldSnapshot> run_chunked(int max_concurrent = 4);

    // Download field data from all engines (call after wait_all).
    std::vector<FieldSnapshot> collect();

    // Clear all jobs (does not delete engines).
    void clear();

    int gpu_id() const { return m_gpu_id; }

private:
    int m_gpu_id;
    std::vector<SimJob> m_jobs;

    // Fused mega-kernel path (Phase 1+).
    std::vector<FieldSnapshot> run_chunked_fused(size_t start, size_t end,
                                                  uint32_t nsteps,
                                                  uint32_t Nx, uint32_t Ny, uint32_t Nz);
};
