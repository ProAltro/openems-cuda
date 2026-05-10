#include "batch_engine.h"
#include "engine_cuda.h"
#include "cuda_port_monitor.h"
#include "cuda_nf2ff.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>

// ── Phase-1 fused kernels (identical-size, no extensions) ────────────────────

__global__ void update_voltages_batch_kernel(BatchState bs)
{
    // Each block handles one tile of one sim.
    BlockTask t = bs.block_map[blockIdx.x];
    BatchSimSlot s = bs.sims[t.sim_idx];
    if (!s.active) return;

    const uint32_t i = t.tile_x * 8 + threadIdx.x;
    const uint32_t j = t.tile_y * 8 + threadIdx.y;
    const uint32_t k = t.tile_z * 8 + threadIdx.z;
    if (i >= s.Nx || j >= s.Ny || k >= s.Nz) return;

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t idx  = (size_t)i * Njk + (size_t)j * s.Nz + k;

    const int si = (i > 0) ? 1 : 0;
    const int sj = (j > 0) ? 1 : 0;
    const int sk = (k > 0) ? 1 : 0;

    // Neighbour indices for current components.
    // curr[n] is a flat array; offsets within component n:
    //   (i,j,k)        -> idx
    //   (i,j-sj,k)     -> idx - sj * s.Nz
    //   (i,j,k-sk)     -> idx - sk
    const size_t off_y = (size_t)sj * s.Nz;
    const size_t off_z = sk;

    // Ex update: curl Hy,Hz around x-edge
    s.volt[0][idx] = __ldg(&s.vv[0][idx]) * s.volt[0][idx]
        + __ldg(&s.vi[0][idx]) * (
              s.curr[2][idx]
            - s.curr[2][idx - off_y]
            - s.curr[1][idx]
            + s.curr[1][idx - off_z]);

    // Ey update: curl Hx,Hz around y-edge
    s.volt[1][idx] = __ldg(&s.vv[1][idx]) * s.volt[1][idx]
        + __ldg(&s.vi[1][idx]) * (
              s.curr[0][idx]
            - s.curr[0][idx - off_z]
            - s.curr[2][idx]
            + s.curr[2][idx - (size_t)si * Njk]);

    // Ez update: curl Hx,Hy around z-edge
    s.volt[2][idx] = __ldg(&s.vv[2][idx]) * s.volt[2][idx]
        + __ldg(&s.vi[2][idx]) * (
              s.curr[1][idx]
            - s.curr[1][idx - (size_t)si * Njk]
            - s.curr[0][idx]
            + s.curr[0][idx - off_y]);
}

__global__ void update_currents_batch_kernel(BatchState bs)
{
    BlockTask t = bs.block_map[blockIdx.x];
    BatchSimSlot s = bs.sims[t.sim_idx];
    if (!s.active) return;

    const uint32_t i = t.tile_x * 8 + threadIdx.x;
    const uint32_t j = t.tile_y * 8 + threadIdx.y;
    const uint32_t k = t.tile_z * 8 + threadIdx.z;
    // current update: [0, Nx-1) x [0, Ny-1) x [0, Nz-1)
    if (i >= s.Nx - 1 || j >= s.Ny - 1 || k >= s.Nz - 1) return;

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t idx  = (size_t)i * Njk + (size_t)j * s.Nz + k;

    // Hx update: curl Ey,Ez around x-face
    s.curr[0][idx] = __ldg(&s.ii[0][idx]) * s.curr[0][idx]
        + __ldg(&s.iv[0][idx]) * (
              s.volt[2][idx]
            - s.volt[2][idx + s.Nz]
            - s.volt[1][idx]
            + s.volt[1][idx + 1]);

    // Hy update: curl Ex,Ez around y-face
    s.curr[1][idx] = __ldg(&s.ii[1][idx]) * s.curr[1][idx]
        + __ldg(&s.iv[1][idx]) * (
              s.volt[0][idx]
            - s.volt[0][idx + 1]
            - s.volt[2][idx]
            + s.volt[2][idx + Njk]);

    // Hz update: curl Ex,Ey around z-face
    //   dEx/dy -> volt[0][i, j+1, k] - volt[0][i, j, k]   => idx + Nz
    //   dEy/dx -> volt[1][i+1, j, k] - volt[1][i, j, k]   => idx + Njk
    s.curr[2][idx] = __ldg(&s.ii[2][idx]) * s.curr[2][idx]
        + __ldg(&s.iv[2][idx]) * (
              s.volt[1][idx]
            - s.volt[1][idx + Njk]
            - s.volt[0][idx]
            + s.volt[0][idx + s.Nz]);
}

// ── BatchStateHost helpers ───────────────────────────────────────────────────

BatchStateHost::BatchStateHost(uint32_t num_sims)
{
    dev.num_sims = num_sims;
    dev.total_blocks = 0;

    CUDA_CHECK(cudaMalloc(&dev.sims, num_sims * sizeof(BatchSimSlot)));
    CUDA_CHECK(cudaMallocHost(&host_slots, num_sims * sizeof(BatchSimSlot)));
    memset(host_slots, 0, num_sims * sizeof(BatchSimSlot));

    peak_energy.assign(num_sims, 0.0f);
    last_energy.assign(num_sims, 0.0f);
    peak_step.assign(num_sims, 0u);
    converged_step.assign(num_sims, 0u);
    last_check_ts.assign(num_sims, 0u);
    converged.assign(num_sims, false);
    thresholds.assign(num_sims, 1e-5f);

    CUDA_CHECK(cudaMalloc(&d_per_sim_energy, num_sims * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_per_sim_energy_pinned, num_sims * sizeof(float)));
    CUDA_CHECK(cudaEventCreateWithFlags(&energy_evt, cudaEventDisableTiming));
}

BatchStateHost::~BatchStateHost()
{
    if (dev.sims)          { cudaFree(dev.sims); dev.sims = nullptr; }
    if (dev.block_map)     { cudaFree(dev.block_map); dev.block_map = nullptr; }
    if (host_slots)        { cudaFreeHost(host_slots); host_slots = nullptr; }
    if (host_block_map)    { cudaFreeHost(host_block_map); host_block_map = nullptr; }
    if (d_per_sim_energy)  { cudaFree(d_per_sim_energy); d_per_sim_energy = nullptr; }
    if (h_per_sim_energy_pinned) { cudaFreeHost(h_per_sim_energy_pinned); h_per_sim_energy_pinned = nullptr; }
    if (energy_evt)        { cudaEventDestroy(energy_evt); energy_evt = nullptr; }
}

void BatchStateHost::alloc_block_map(uint32_t total_blocks)
{
    if (total_blocks <= block_map_capacity) {
        dev.total_blocks = total_blocks;
        return;
    }
    if (dev.block_map) {
        cudaFree(dev.block_map);
        dev.block_map = nullptr;
    }
    if (host_block_map) {
        cudaFreeHost(host_block_map);
        host_block_map = nullptr;
    }
    block_map_capacity = total_blocks;
    dev.total_blocks = total_blocks;
    CUDA_CHECK(cudaMalloc(&dev.block_map, total_blocks * sizeof(BlockTask)));
    CUDA_CHECK(cudaMallocHost(&host_block_map, total_blocks * sizeof(BlockTask)));
}

void BatchStateHost::upload_slots_async(cudaStream_t stream)
{
    CUDA_CHECK(cudaMemcpyAsync(dev.sims, host_slots,
                               dev.num_sims * sizeof(BatchSimSlot),
                               cudaMemcpyHostToDevice, stream));
}

void BatchStateHost::upload_block_map_async(cudaStream_t stream)
{
    CUDA_CHECK(cudaMemcpyAsync(dev.block_map, host_block_map,
                               dev.total_blocks * sizeof(BlockTask),
                               cudaMemcpyHostToDevice, stream));
}

void BatchStateHost::set_all_active()
{
    for (uint32_t s = 0; s < dev.num_sims; ++s)
        host_slots[s].active = 1;
}

// ── Block-map builders ───────────────────────────────────────────────────────

void build_block_map_uniform(BatchStateHost& bsh,
                             uint32_t Nx, uint32_t Ny, uint32_t Nz,
                             cudaStream_t stream)
{
    uint32_t num_sims = bsh.dev.num_sims;
    uint32_t bx = (Nx + 7) / 8;
    uint32_t by = (Ny + 7) / 8;
    uint32_t bz = (Nz + 7) / 8;
    uint32_t blocks_per_sim = bx * by * bz;
    uint32_t total = blocks_per_sim * num_sims;

    bsh.alloc_block_map(total);

    uint32_t idx = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        for (uint32_t tz = 0; tz < bz; ++tz)
            for (uint32_t ty = 0; ty < by; ++ty)
                for (uint32_t tx = 0; tx < bx; ++tx)
                {
                    bsh.host_block_map[idx++] = BlockTask{s, tx, ty, tz};
                }
    }
    bsh.upload_block_map_async(stream);
}

void build_block_map_ragged(BatchStateHost& bsh, cudaStream_t stream)
{
    uint32_t num_sims = bsh.dev.num_sims;
    uint32_t total = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        if (!bsh.host_slots[s].active) continue;
        uint32_t bx = (bsh.host_slots[s].Nx + 7) / 8;
        uint32_t by = (bsh.host_slots[s].Ny + 7) / 8;
        uint32_t bz = (bsh.host_slots[s].Nz + 7) / 8;
        total += bx * by * bz;
    }

    bsh.alloc_block_map(total);

    uint32_t idx = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        if (!bsh.host_slots[s].active) continue;
        uint32_t Nx = bsh.host_slots[s].Nx;
        uint32_t Ny = bsh.host_slots[s].Ny;
        uint32_t Nz = bsh.host_slots[s].Nz;
        uint32_t bx = (Nx + 7) / 8;
        uint32_t by = (Ny + 7) / 8;
        uint32_t bz = (Nz + 7) / 8;
        for (uint32_t tz = 0; tz < bz; ++tz)
            for (uint32_t ty = 0; ty < by; ++ty)
                for (uint32_t tx = 0; tx < bx; ++tx)
                {
                    bsh.host_block_map[idx++] = BlockTask{s, tx, ty, tz};
                }
    }
    bsh.upload_block_map_async(stream);
}

// ── Launch wrappers ───────────────────────────────────────────────────────────

void launch_update_voltages_batch(const BatchState& bs, cudaStream_t stream)
{
    dim3 block(8, 8, 8);
    update_voltages_batch_kernel<<<bs.total_blocks, block, 0, stream>>>(bs);
}

void launch_update_currents_batch(const BatchState& bs, cudaStream_t stream)
{
    dim3 block(8, 8, 8);
    update_currents_batch_kernel<<<bs.total_blocks, block, 0, stream>>>(bs);
}

// ── Energy reduction kernel (Phase 4) ────────────────────────────────────────

__global__ void energy_reduce_batch_kernel(BatchState bs, float* out_per_sim)
{
    // One block per sim.
    uint32_t sim_idx = blockIdx.x;
    if (sim_idx >= bs.num_sims) return;
    BatchSimSlot s = bs.sims[sim_idx];
    if (!s.active) {
        if (threadIdx.x == 0) out_per_sim[sim_idx] = 0.0f;
        return;
    }

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t Nijk = (size_t)s.Nx * Njk;
    const size_t n_total = Nijk * 3;

    float local_sum = 0.0f;
    for (size_t idx = threadIdx.x; idx < n_total; idx += blockDim.x)
    {
        uint32_t n = (uint32_t)(idx / Nijk);
        size_t rem = idx % Nijk;
        uint32_t x = (uint32_t)(rem / Njk);
        size_t rem2 = rem % Njk;
        uint32_t y = (uint32_t)(rem2 / s.Nz);
        uint32_t z = (uint32_t)(rem2 % s.Nz);

        if (x >= s.Nx - 1 || y >= s.Ny - 1 || z >= s.Nz - 1)
            continue;

        float e = s.volt[n][rem];
        float h = s.curr[n][rem];
        // __EPS0__ and __MUE0__ are not directly visible here; use literal values
        // from openEMS constants (epsilon0 = 8.854187817e-12, mu0 = 1.2566370614e-6)
        local_sum += 8.854187817e-12f * e * e + 1.2566370614e-6f * h * h;
    }

    // Warp shuffle reduction within block
    unsigned int mask = 0xFFFFFFFFU;
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        local_sum += __shfl_down_sync(mask, local_sum, offset);

    __shared__ float block_sum;
    if (threadIdx.x == 0) block_sum = 0.0f;
    __syncthreads();

    if (threadIdx.x % warpSize == 0)
        atomicAdd(&block_sum, local_sum);
    __syncthreads();

    if (threadIdx.x == 0)
        out_per_sim[sim_idx] = block_sum;
}

void launch_energy_reduce_batch(const BatchState& bs,
                                float* d_out,
                                cudaStream_t stream)
{
    uint32_t grid = bs.num_sims; // one block per sim
    uint32_t block = 256;
    energy_reduce_batch_kernel<<<grid, block, 0, stream>>>(bs, d_out);
}

// ── Host-side active-flag update ─────────────────────────────────────────────

bool update_active_flags_host(BatchStateHost& bsh, unsigned int current_ts)
{
    bool any_change = false;
    bsh.all_converged = true;
    for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
    {
        if (bsh.converged[s]) continue;
        bsh.all_converged = false;

        float energy = bsh.h_per_sim_energy_pinned[s];
        bsh.last_energy[s] = energy;

        if (energy > bsh.peak_energy[s])
        {
            bsh.peak_energy[s] = energy;
            bsh.peak_step[s] = current_ts;
            continue;
        }

        if (bsh.peak_energy[s] > 0.0f &&
            current_ts > bsh.peak_step[s] + 100 &&
            energy / bsh.peak_energy[s] < bsh.thresholds[s])
        {
            bsh.converged[s] = true;
            bsh.converged_step[s] = current_ts;
            bsh.host_slots[s].active = 0;
            any_change = true;
            // std::cerr << "[BatchStateHost] sim " << s << " converged at step " << current_ts << "\n";
        }
    }
    return any_change;
}

// ── Main time-stepping driver ────────────────────────────────────────────────

bool run_batch_fused(BatchStateHost& bsh, uint32_t nsteps, cudaStream_t stream)
{
    // Ensure slots and block_map are on device before launching.
    bsh.upload_slots_async(stream);
    // If block_map hasn't been uploaded yet, caller should have done it.
    // We upload here to be safe (extra memcpy is harmless if already up-to-date).
    if (bsh.host_block_map)
        bsh.upload_block_map_async(stream);

    uint32_t check_interval = 100;
    for (uint32_t s0 = 0; s0 < nsteps; s0 += check_interval)
    {
        uint32_t this_chunk = std::min(check_interval, nsteps - s0);
        for (uint32_t i = 0; i < this_chunk; ++i)
        {
            launch_update_voltages_batch(bsh.dev, stream);
            launch_update_currents_batch(bsh.dev, stream);
        }

        // Phase-4 energy check (batch-wide sync)
        launch_energy_reduce_batch(bsh.dev, bsh.d_per_sim_energy, stream);
        CUDA_CHECK(cudaMemcpyAsync(bsh.h_per_sim_energy_pinned,
                                   bsh.d_per_sim_energy,
                                   bsh.dev.num_sims * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(bsh.energy_evt, stream));
        CUDA_CHECK(cudaEventSynchronize(bsh.energy_evt));

        bool any_change = update_active_flags_host(bsh, s0 + this_chunk);
        if (any_change)
        {
            // Copy updated active flags to device
            for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
            {
                if (!bsh.converged[s]) continue;
                CUDA_CHECK(cudaMemcpyAsync(&bsh.dev.sims[s].active,
                                           &bsh.host_slots[s].active,
                                           sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
            }

            // Optional block-map compaction: rebuild if >=25% inactive blocks
            // Count inactive blocks in current host_block_map
            uint32_t inactive_blocks = 0;
            for (uint32_t b = 0; b < bsh.dev.total_blocks; ++b)
            {
                uint32_t sim_idx = bsh.host_block_map[b].sim_idx;
                if (sim_idx < bsh.dev.num_sims && !bsh.host_slots[sim_idx].active)
                    ++inactive_blocks;
            }
            if (bsh.dev.total_blocks > 0 &&
                inactive_blocks >= bsh.dev.total_blocks / 4)
            {
                build_block_map_ragged(bsh, stream);
            }
        }

        if (bsh.all_converged)
            break;
    }

    // Update numTS on host side
    for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
    {
        // The actual number of steps run may be less if early-stopped.
        // For now, set to the requested nsteps ( caller can override from converged info)
        bsh.host_slots[s].numTS = nsteps;
    }

    return true;
}

// ── Extended driver with per-sim extensions and port recording ─────────────────

bool run_batch_fused_engines(BatchStateHost& bsh,
                             const std::vector<Engine_CUDA*>& engines,
                             uint32_t nsteps, cudaStream_t stream)
{
    bsh.upload_slots_async(stream);
    if (bsh.host_block_map)
        bsh.upload_block_map_async(stream);
    cudaStreamSynchronize(stream);

    uint32_t check_interval = 100;
    for (uint32_t s0 = 0; s0 < nsteps; s0 += check_interval)
    {
        uint32_t this_chunk = std::min(check_interval, nsteps - s0);
        for (uint32_t i = 0; i < this_chunk; ++i)
        {
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                if (bsh.converged[idx]) continue;
                engines[idx]->DoPreVoltageUpdates();
            }
            launch_update_voltages_batch(bsh.dev, stream);
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                if (bsh.converged[idx]) continue;
                engines[idx]->DoPostVoltageUpdates();
                engines[idx]->Apply2Voltages();
            }
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                if (bsh.converged[idx]) continue;
                engines[idx]->DoPreCurrentUpdates();
            }
            launch_update_currents_batch(bsh.dev, stream);
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                if (bsh.converged[idx]) continue;
                engines[idx]->DoPostCurrentUpdates();
                engines[idx]->Apply2Current();
            }
            for (size_t idx = 0; idx < engines.size(); ++idx)
            {
                if (bsh.converged[idx]) continue;
                unsigned int ts = engines[idx]->GetNumberOfTimesteps() + 1;
                engines[idx]->SetNumberOfTimesteps(ts);
                if (engines[idx]->GetPortMonitor() && (ts % engines[idx]->GetPortInterval() == 0))
                    engines[idx]->GetPortMonitor()->Record(ts);
                if (engines[idx]->GetNF2FF() && (ts % engines[idx]->GetNF2FFInterval() == 0))
                    engines[idx]->GetNF2FF()->AccumulateFields(ts);
            }
        }

        // Batch-wide energy reduction (Phase 4)
        launch_energy_reduce_batch(bsh.dev, bsh.d_per_sim_energy, stream);
        CUDA_CHECK(cudaMemcpyAsync(bsh.h_per_sim_energy_pinned,
                                   bsh.d_per_sim_energy,
                                   bsh.dev.num_sims * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(bsh.energy_evt, stream));
        CUDA_CHECK(cudaEventSynchronize(bsh.energy_evt));

        bool any_change = update_active_flags_host(bsh, s0 + this_chunk);
        if (any_change)
        {
            for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
            {
                if (!bsh.converged[s]) continue;
                CUDA_CHECK(cudaMemcpyAsync(&bsh.dev.sims[s].active,
                                           &bsh.host_slots[s].active,
                                           sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            uint32_t inactive_blocks = 0;
            for (uint32_t b = 0; b < bsh.dev.total_blocks; ++b)
            {
                uint32_t sim_idx = bsh.host_block_map[b].sim_idx;
                if (sim_idx < bsh.dev.num_sims && !bsh.host_slots[sim_idx].active)
                    ++inactive_blocks;
            }
            if (bsh.dev.total_blocks > 0 &&
                inactive_blocks >= bsh.dev.total_blocks / 4)
            {
                build_block_map_ragged(bsh, stream);
            }
        }

        if (bsh.all_converged)
            break;
    }

    cudaStreamSynchronize(stream);
    return true;
}
