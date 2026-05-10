#pragma once

#include <vector>
#include <string>
#include <cuda_runtime.h>

#include "openems_cuda.h"

// PyTorch-style batch runner for in-memory simulations.
//
// Usage:
//   MemBatchRunner runner(gpu_id=0);
//   for (auto& sim : simulations) {
//       sim.setup("sim.xml");
//       runner.add(&sim, port_nr=1, interval=1);
//   }
//   auto results = runner.run_chunked(max_concurrent=4);
//
// Each simulation gets its own CUDA stream.  All simulations in a chunk are
// prepared sequentially (CPU-only), then dispatched asynchronously (kernels
// queue on their streams concurrently), then waited on via cudaEvent_t, and
// finally collected sequentially (small V/I arrays downloaded from GPU).
class MemBatchRunner
{
public:
    explicit MemBatchRunner(int gpu_id = 0);
    ~MemBatchRunner();

    // Queue a simulation.  The caller must have called sim.setup() already.
    void add(openEMS_CUDA* sim, unsigned int port_nr,
             unsigned int record_interval = 1,
             const std::string& label = "");

    // Run all queued simulations in chunks of max_concurrent.
    // Returns results in submission order.
    std::vector<openEMS_CUDA::MemSimResult> run_chunked(int max_concurrent = 4);

    // Clear queued jobs (does not delete simulations).
    void clear();

    int gpu_id() const { return m_gpu_id; }

private:
    struct Job
    {
        openEMS_CUDA* sim;
        unsigned int  port_nr;
        unsigned int  record_interval;
        std::string   label;
        cudaEvent_t   done = nullptr;
    };

    int m_gpu_id;
    std::vector<Job> m_jobs;
};
