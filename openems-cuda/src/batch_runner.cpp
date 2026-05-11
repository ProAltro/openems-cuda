#include "batch_runner.h"
#include "batch_engine.h"
#include "cuda_energy_monitor.h"

#include <stdexcept>
#include <algorithm>
#include <iostream>

BatchRunner::BatchRunner(int gpu_id)
    : m_gpu_id(gpu_id)
{
    cudaSetDevice(gpu_id);
}

BatchRunner::~BatchRunner()
{
    for (auto& job : m_jobs)
        if (job.done) cudaEventDestroy(job.done);
}

void BatchRunner::add(Engine_CUDA* engine, unsigned int nsteps,
                      const std::string& label)
{
    SimJob job;
    job.engine = engine;
    job.nsteps = nsteps;
    job.label  = label.empty() ? ("sim_" + std::to_string(m_jobs.size())) : label;

    cudaSetDevice(m_gpu_id);
    cudaEventCreate(&job.done);

    m_jobs.push_back(job);
}

void BatchRunner::dispatch_all()
{
    cudaSetDevice(m_gpu_id);
    for (auto& job : m_jobs)
    {
        // IterateTS queues kernels on the engine's dedicated stream —
        // control returns to the host immediately.
        job.engine->IterateTS(job.nsteps);

        // Record an event so we can wait for this specific stream.
        cudaEventRecord(job.done, job.engine->GetStream());
    }
}

void BatchRunner::wait_all()
{
    for (auto& job : m_jobs)
        cudaEventSynchronize(job.done);
}

std::vector<FieldSnapshot> BatchRunner::collect()
{
    std::vector<FieldSnapshot> out;
    out.reserve(m_jobs.size());

    for (auto& job : m_jobs)
    {
        Engine_CUDA* eng = job.engine;
        eng->DownloadFields();   // GPU → CPU (synchronous per engine stream)

        FieldSnapshot snap;
        snap.sim_label  = job.label;
        snap.nsteps_run = eng->GetNumberOfTimesteps();
        snap.N  = 3;
        snap.Nx = eng->GetNx();
        snap.Ny = eng->GetNy();
        snap.Nz = eng->GetNz();

        size_t n_elem = (size_t)3 * snap.Nx * snap.Ny * snap.Nz;
        snap.volt.resize(n_elem);
        snap.curr.resize(n_elem);

        // Copy from the CPU mirror arrays (populated by DownloadFields)
        for (uint32_t n = 0; n < 3; ++n)
            for (uint32_t i = 0; i < snap.Nx; ++i)
                for (uint32_t j = 0; j < snap.Ny; ++j)
                    for (uint32_t k = 0; k < snap.Nz; ++k)
                    {
                        size_t flat = (size_t)n * snap.Nx * snap.Ny * snap.Nz
                                    + (size_t)i * snap.Ny * snap.Nz
                                    + (size_t)j * snap.Nz + k;
                        snap.volt[flat] = eng->GetVolt(n, i, j, k);
                        snap.curr[flat] = eng->GetCurr(n, i, j, k);
                    }

        out.push_back(std::move(snap));
    }
    return out;
}

std::vector<FieldSnapshot> BatchRunner::run_chunked_fused(size_t start, size_t end,
                                                          uint32_t nsteps,
                                                          uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    std::vector<FieldSnapshot> results;
    results.reserve(end - start);

    size_t chunk_size = end - start;
    if (chunk_size == 0) return results;

    // Use the first engine's stream as the shared stream.
    cudaStream_t stream = m_jobs[start].engine->GetStream();
    cudaSetDevice(m_gpu_id);

    BatchStateHost bsh(static_cast<uint32_t>(chunk_size));

    // Populate slots with device pointers and per-sim thresholds.
    for (size_t k = start; k < end; ++k)
    {
        size_t idx = k - start;
        Engine_CUDA* eng = m_jobs[k].engine;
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
        bsh.min_stop_ts[idx] = em ? em->GetMinStopTimestep() : 0u;
    }

    // Build block map (uniform for Phase 1; ragged for Phase 2+).
    bool uniform = true;
    for (size_t k = start + 1; k < end; ++k)
    {
        if (m_jobs[k].engine->GetNx() != Nx ||
            m_jobs[k].engine->GetNy() != Ny ||
            m_jobs[k].engine->GetNz() != Nz)
        {
            uniform = false;
            break;
        }
    }

    if (uniform)
    {
        build_block_map_uniform(bsh, Nx, Ny, Nz, stream);
    }
    else
    {
        uint32_t total_blocks = 0;
        for (uint32_t s = 0; s < chunk_size; ++s)
        {
            uint32_t nx = bsh.host_slots[s].Nx;
            uint32_t ny = bsh.host_slots[s].Ny;
            uint32_t nz = bsh.host_slots[s].Nz;
            uint32_t bx = (nx + 7) / 8;
            uint32_t by = (ny + 7) / 8;
            uint32_t bz = (nz + 7) / 8;
            total_blocks += bx * by * bz;
        }
        bsh.alloc_block_map(total_blocks);
        uint32_t map_idx = 0;
        for (uint32_t s = 0; s < chunk_size; ++s)
        {
            uint32_t nx = bsh.host_slots[s].Nx;
            uint32_t ny = bsh.host_slots[s].Ny;
            uint32_t nz = bsh.host_slots[s].Nz;
            uint32_t bx = (nx + 7) / 8;
            uint32_t by = (ny + 7) / 8;
            uint32_t bz = (nz + 7) / 8;
            for (uint32_t tz = 0; tz < bz; ++tz)
                for (uint32_t ty = 0; ty < by; ++ty)
                    for (uint32_t tx = 0; tx < bx; ++tx)
                        bsh.host_block_map[map_idx++] = BlockTask{s, tx, ty, tz};
        }
        bsh.upload_block_map_async(stream);
    }

    // Upload slots to device.
    bsh.upload_slots_async(stream);
    cudaStreamSynchronize(stream);

    // Redirect all engines and their extensions to the shared stream.
    for (size_t k = start; k < end; ++k)
        m_jobs[k].engine->SetStreamForBatch(stream);

    std::vector<Engine_CUDA*> engines;
    engines.reserve(chunk_size);
    for (size_t k = start; k < end; ++k)
        engines.push_back(m_jobs[k].engine);

    run_batch_fused_engines(bsh, engines, nsteps, stream);

    // Restore original streams.
    for (size_t k = start; k < end; ++k)
        m_jobs[k].engine->RestoreStream();

    // Update converged sims to their actual stop step;
    // non-converged sims stay at the intended nsteps.
    for (size_t s = 0; s < chunk_size; ++s)
    {
        if (bsh.converged[s])
            engines[s]->SetNumberOfTimesteps(bsh.converged_step[s]);
        else
            engines[s]->SetNumberOfTimesteps(nsteps);
    }

    // Collect results.
    for (size_t k = start; k < end; ++k)
    {
        Engine_CUDA* eng = m_jobs[k].engine;
        eng->DownloadFields();

        FieldSnapshot snap;
        snap.sim_label  = m_jobs[k].label;
        snap.nsteps_run = eng->GetNumberOfTimesteps();
        snap.N  = 3;
        snap.Nx = eng->GetNx();
        snap.Ny = eng->GetNy();
        snap.Nz = eng->GetNz();

        size_t n_elem = (size_t)3 * snap.Nx * snap.Ny * snap.Nz;
        snap.volt.resize(n_elem);
        snap.curr.resize(n_elem);

        for (size_t fi = 0; fi < n_elem; ++fi)
        {
            snap.volt[fi] = eng->GetVolt(
                fi / (snap.Nx * snap.Ny * snap.Nz),
                (fi / (snap.Ny * snap.Nz)) % snap.Nx,
                (fi / snap.Nz) % snap.Ny,
                fi % snap.Nz);
            snap.curr[fi] = eng->GetCurr(
                fi / (snap.Nx * snap.Ny * snap.Nz),
                (fi / (snap.Ny * snap.Nz)) % snap.Nx,
                (fi / snap.Nz) % snap.Ny,
                fi % snap.Nz);
        }

        results.push_back(std::move(snap));
    }

    return results;
}

std::vector<FieldSnapshot> BatchRunner::run_chunked(int max_concurrent)
{
    std::vector<FieldSnapshot> all_results;
    all_results.reserve(m_jobs.size());

    size_t total = m_jobs.size();
    for (size_t start = 0; start < total; start += (size_t)max_concurrent)
    {
        size_t end = std::min(start + (size_t)max_concurrent, total);

        // Decide whether to use the fused path for this chunk.
        bool can_fuse = (end - start) >= 2;
        uint32_t common_nsteps = 0;
        uint32_t common_Nx = 0, common_Ny = 0, common_Nz = 0;

        if (can_fuse)
        {
            common_nsteps = m_jobs[start].nsteps;
            common_Nx = m_jobs[start].engine->GetNx();
            common_Ny = m_jobs[start].engine->GetNy();
            common_Nz = m_jobs[start].engine->GetNz();

            for (size_t k = start; k < end; ++k)
            {
                if (m_jobs[k].nsteps != common_nsteps)
                {
                    can_fuse = false;
                    break;
                }
                // Grid uniformity is handled inside run_chunked_fused.
            }
        }

        if (can_fuse)
        {
            auto chunk_results = run_chunked_fused(start, end, common_nsteps,
                                                    common_Nx, common_Ny, common_Nz);
            all_results.insert(all_results.end(),
                               std::make_move_iterator(chunk_results.begin()),
                               std::make_move_iterator(chunk_results.end()));
            continue;
        }

        // ── Fallback: per-sim path ──────────────────────────────────────────
        cudaSetDevice(m_gpu_id);
        for (size_t k = start; k < end; ++k)
        {
            auto& job = m_jobs[k];
            job.engine->IterateTS(job.nsteps);
            cudaEventRecord(job.done, job.engine->GetStream());
        }

        // Wait for chunk to complete
        for (size_t k = start; k < end; ++k)
            cudaEventSynchronize(m_jobs[k].done);

        // Collect this chunk's results
        for (size_t k = start; k < end; ++k)
        {
            Engine_CUDA* eng = m_jobs[k].engine;
            eng->DownloadFields();

            FieldSnapshot snap;
            snap.sim_label  = m_jobs[k].label;
            snap.nsteps_run = eng->GetNumberOfTimesteps();
            snap.N  = 3;
            snap.Nx = eng->GetNx();
            snap.Ny = eng->GetNy();
            snap.Nz = eng->GetNz();

            size_t n_elem = (size_t)3 * snap.Nx * snap.Ny * snap.Nz;
            snap.volt.resize(n_elem);
            snap.curr.resize(n_elem);

            for (size_t fi = 0; fi < n_elem; ++fi)
            {
                snap.volt[fi] = eng->GetVolt(
                    fi / (snap.Nx * snap.Ny * snap.Nz),
                    (fi / (snap.Ny * snap.Nz)) % snap.Nx,
                    (fi / snap.Nz) % snap.Ny,
                    fi % snap.Nz);
                snap.curr[fi] = eng->GetCurr(
                    fi / (snap.Nx * snap.Ny * snap.Nz),
                    (fi / (snap.Ny * snap.Nz)) % snap.Nx,
                    (fi / snap.Nz) % snap.Ny,
                    fi % snap.Nz);
            }

            all_results.push_back(std::move(snap));
        }
    }
    return all_results;
}

void BatchRunner::clear()
{
    for (auto& job : m_jobs)
        if (job.done) cudaEventDestroy(job.done);
    m_jobs.clear();
}
