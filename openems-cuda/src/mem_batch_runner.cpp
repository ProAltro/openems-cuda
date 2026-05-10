#include "mem_batch_runner.h"
#include "engine_cuda.h"
#include "batch_engine.h"
#include "cuda_energy_monitor.h"

#include <iostream>
#include <algorithm>

MemBatchRunner::MemBatchRunner(int gpu_id)
    : m_gpu_id(gpu_id)
{
    cudaSetDevice(gpu_id);
}

MemBatchRunner::~MemBatchRunner()
{
    for (auto& job : m_jobs)
        if (job.done) cudaEventDestroy(job.done);
}

void MemBatchRunner::add(openEMS_CUDA* sim, unsigned int port_nr,
                         unsigned int record_interval,
                         const std::string& label)
{
    Job job;
    job.sim             = sim;
    job.port_nr         = port_nr;
    job.record_interval = record_interval;
    job.label           = label.empty() ? ("sim_" + std::to_string(m_jobs.size())) : label;

    cudaSetDevice(m_gpu_id);
    cudaEventCreate(&job.done);

    m_jobs.push_back(job);
}

std::vector<openEMS_CUDA::MemSimResult> MemBatchRunner::run_chunked(int max_concurrent)
{
    std::vector<openEMS_CUDA::MemSimResult> all_results;
    all_results.reserve(m_jobs.size());

    size_t total = m_jobs.size();
    for (size_t start = 0; start < total; start += (size_t)max_concurrent)
    {
        size_t end = std::min(start + (size_t)max_concurrent, total);
        size_t chunk_size = end - start;

        // Track which jobs in this chunk failed prepare
        std::vector<bool> failed(chunk_size, false);

        // ── Phase 1: Prepare (CPU-only, sequential) ────────────────────────
        for (size_t k = start; k < end; ++k)
        {
            auto& job = m_jobs[k];
            if (!job.sim->prepare_mem_auto(job.port_nr, job.record_interval))
            {
                std::cerr << "[MemBatchRunner] prepare_mem_auto failed for "
                          << job.label << "\n";
                failed[k - start] = true;
                openEMS_CUDA::MemSimResult empty;
                empty.label = job.label;
                all_results.push_back(std::move(empty));
            }
        }

        // ── Decide fused vs per-sim ────────────────────────────────────────
        bool use_fused = false;
        uint32_t max_nsteps = 0;
        std::vector<uint32_t> original_nsteps;
        original_nsteps.reserve(chunk_size);
        {
            size_t active = 0;
            for (size_t k = start; k < end; ++k)
            {
                if (failed[k - start]) continue;
                uint32_t ns = m_jobs[k].sim->get_nsteps();
                original_nsteps.push_back(ns);
                max_nsteps = std::max(max_nsteps, ns);
                ++active;
            }
            use_fused = active >= 2;
        }

        if (use_fused)
        {
            cudaStream_t stream = m_jobs[start].sim->engine()->GetStream();
            cudaSetDevice(m_gpu_id);

            // Count active sims
            uint32_t active_count = 0;
            for (size_t k = start; k < end; ++k)
                if (!failed[k - start]) ++active_count;

            BatchStateHost bsh(active_count);

            // Map chunk index -> engine and populate slots
            std::vector<Engine_CUDA*> engines;
            engines.reserve(active_count);
            for (size_t k = start; k < end; ++k)
            {
                if (failed[k - start]) continue;
                Engine_CUDA* eng = m_jobs[k].sim->engine();
                engines.push_back(eng);
                size_t idx = engines.size() - 1;
                bsh.host_slots[idx].Nx = eng->GetNx();
                bsh.host_slots[idx].Ny = eng->GetNy();
                bsh.host_slots[idx].Nz = eng->GetNz();
                bsh.host_slots[idx].active = 1;
                bsh.host_slots[idx].numTS = 0;
                for (int n = 0; n < 3; ++n)
                {
                    bsh.host_slots[idx].volt[n] = eng->GetVoltDevPtr(n);
                    bsh.host_slots[idx].curr[n] = eng->GetCurrDevPtr(n);
                    bsh.host_slots[idx].vv[n]   = eng->GetVVDevPtr(n);
                    bsh.host_slots[idx].vi[n]   = eng->GetVIDevPtr(n);
                    bsh.host_slots[idx].ii[n]   = eng->GetIIDevPtr(n);
                    bsh.host_slots[idx].iv[n]   = eng->GetIVDevPtr(n);
                }
                CUDAEnergyMonitor* em = eng->GetEnergyMonitor();
                bsh.thresholds[idx] = em ? em->GetThreshold() : 1e-5f;
            }

            // Build ragged block map (works for uniform too)
            build_block_map_ragged(bsh, stream);
            bsh.upload_slots_async(stream);
            cudaStreamSynchronize(stream);

            // Redirect all engines to shared stream
            for (auto* eng : engines)
                eng->SetStreamForBatch(stream);

            run_batch_fused_engines(bsh, engines, max_nsteps, stream);

            // Restore streams and update converged / non-converged sims
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                engines[idx]->RestoreStream();
                if (bsh.converged[idx])
                    engines[idx]->SetNumberOfTimesteps(bsh.converged_step[idx]);
                else
                    engines[idx]->SetNumberOfTimesteps(original_nsteps[idx]);
            }

            // Finalize each sim
            for (size_t k = start; k < end; ++k)
            {
                if (failed[k - start]) continue;
                auto& job = m_jobs[k];
                openEMS_CUDA::MemSimResult res = job.sim->finalize_mem();
                res.label = job.label;
                all_results.push_back(std::move(res));
            }
            continue;
        }

        // ── Fallback: per-sim path ─────────────────────────────────────────
        cudaSetDevice(m_gpu_id);
        for (size_t k = start; k < end; ++k)
        {
            if (failed[k - start]) continue;
            auto& job = m_jobs[k];
            job.sim->execute_async();
            cudaEventRecord(job.done, job.sim->engine()->GetStream());
        }

        // Wait for chunk to complete
        for (size_t k = start; k < end; ++k)
        {
            if (failed[k - start]) continue;
            cudaEventSynchronize(m_jobs[k].done);
        }

        // Collect
        for (size_t k = start; k < end; ++k)
        {
            if (failed[k - start]) continue;
            auto& job = m_jobs[k];
            openEMS_CUDA::MemSimResult res = job.sim->finalize_mem();
            res.label = job.label;
            all_results.push_back(std::move(res));
        }
    }

    return all_results;
}

void MemBatchRunner::clear()
{
    for (auto& job : m_jobs)
        if (job.done) cudaEventDestroy(job.done);
    m_jobs.clear();
}
