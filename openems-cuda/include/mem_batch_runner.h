#pragma once

#include <vector>
#include <string>
#include <cuda_runtime.h>

#include "openems_cuda.h"

// PyTorch-style batch runner for in-memory simulations with
// multi-port recording and optional NF2FF.
//
// Usage:
//   MemBatchRunner runner(gpu_id=0);
//   for (auto& sim : simulations) {
//       sim.setup("sim.xml");
//       runner.add(&sim, {1, 2, 3});  // ports 1, 2, 3
//   }
//   // Optionally enable NF2FF on all sims
//   runner.set_nf2ff_for_all({10e9}, theta_deg, phi_deg);
//   auto results = runner.run_chunked(max_concurrent=4);
//   // results[i] is a MultiPortMemResult with all port data + nf2ff
class MemBatchRunner
{
public:
    explicit MemBatchRunner(int gpu_id = 0);
    ~MemBatchRunner();

    // Queue a simulation with multiple ports.
    // The caller must have called sim.setup() already.
    void add(openEMS_CUDA* sim,
             const std::vector<unsigned int>& port_nrs,
             unsigned int record_interval = 1,
             const std::string& label = "");

    // Enable NF2FF for all queued simulations.
    // freq: target frequencies (Hz).
    // theta_deg, phi_deg: observation angles (degrees).
    // This sets up the nf2ff monitors before each simulation is prepared,
    // so the nf2ff box must be present in the simulation XML.
    // If not called, no NF2FF results are computed.
    void set_nf2ff_all(const std::vector<float>& freq,
                       const std::vector<float>& theta_deg,
                       const std::vector<float>& phi_deg);

    // Run all queued simulations in chunks of max_concurrent.
    // Returns results in submission order.
    std::vector<openEMS_CUDA::MultiPortMemResult> run_chunked(int max_concurrent = 4);

    // Clear queued jobs (does not delete simulations).
    void clear();

    int gpu_id() const { return m_gpu_id; }

private:
    struct Job
    {
        openEMS_CUDA* sim;
        std::vector<unsigned int> port_nrs;
        unsigned int  record_interval;
        std::string   label;
        cudaEvent_t   done = nullptr;
    };

    int m_gpu_id;
    std::vector<Job> m_jobs;

    // Optional NF2FF configuration (applied to all jobs in set_nf2ff_all)
    bool m_nf2ff_enabled = false;
    std::vector<float> m_nf2ff_freq;
    std::vector<float> m_nf2ff_theta;
    std::vector<float> m_nf2ff_phi;
};
