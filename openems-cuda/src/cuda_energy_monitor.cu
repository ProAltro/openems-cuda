#include "cuda_energy_monitor.h"
#include "engine_cuda.h"
#include "tools/constants.h"

#include <iostream>
#include <cmath>

// ── Energy reduction kernel ──────────────────────────────────────────────────
//
// Computes sum of E² + H² over all cells.  Each thread handles multiple
// elements via grid-stride loop for full occupancy.

__global__ void energy_reduction_kernel(
    const float* __restrict__ volt,   // [3][Nx][Ny][Nz]
    const float* __restrict__ curr,   // [3][Nx][Ny][Nz]
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float* __restrict__ out_sum)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n_total = (size_t)3 * Nx * Ny * Nz;

    float local_sum = 0.0f;
    for (size_t idx = tid; idx < n_total; idx += blockDim.x * gridDim.x)
    {
        // Decompose linear index into (n, x, y, z) to match CPU domain.
        // CPU CalcFastEnergy() skips the last cell in each direction:
        //   x in [0, Nx-2], y in [0, Ny-2], z in [0, Nz-2]
        uint32_t n = (uint32_t)(idx / (Nx * Ny * Nz));
        size_t rem = idx % (Nx * Ny * Nz);
        uint32_t x = (uint32_t)(rem / (Ny * Nz));
        rem = rem % (Ny * Nz);
        uint32_t y = (uint32_t)(rem / Nz);
        uint32_t z = (uint32_t)(rem % Nz);

        if (x >= Nx - 1 || y >= Ny - 1 || z >= Nz - 1)
            continue;

        float e = volt[idx];
        float h = curr[idx];
        local_sum += __EPS0__ * e * e + __MUE0__ * h * h;
    }

    // Warp shuffle reduction
    unsigned int mask = 0xFFFFFFFFU;
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        local_sum += __shfl_down_sync(mask, local_sum, offset);

    if (threadIdx.x % warpSize == 0)
        atomicAdd(out_sum, local_sum);
}

// ── CUDAEnergyMonitor implementation ─────────────────────────────────────────

CUDAEnergyMonitor::CUDAEnergyMonitor(Engine_CUDA* eng, float threshold_db,
                                     unsigned int check_interval)
    : m_eng(eng), m_stream(eng->GetStream()),
      m_threshold(std::pow(10.0f, threshold_db / 10.0f)),
      m_check_interval(check_interval)
{
    cudaMalloc(&d_energy_sum, sizeof(float));
    // No persistent field buffer needed — we read directly from field arrays
}

CUDAEnergyMonitor::~CUDAEnergyMonitor()
{
    cudaFree(d_energy_sum);
    cudaFree(d_field_buf);
}

void CUDAEnergyMonitor::Reset()
{
    m_peak_energy = 0.0f;
    m_last_energy = 0.0f;
    m_converged = false;
    m_converged_step = 0;
    m_last_check_ts = 0;
    m_peak_step = 0;
}

void CUDAEnergyMonitor::ComputeEnergy()
{
    uint32_t Nx = m_eng->GetNx();
    uint32_t Ny = m_eng->GetNy();
    uint32_t Nz = m_eng->GetNz();
    size_t n_elem = (size_t)3 * Nx * Ny * Nz;

    cudaMemsetAsync(d_energy_sum, 0, sizeof(float), m_stream);

    // Launch with enough blocks for full occupancy
    int block_size = 256;
    int grid_size = (int)((n_elem + block_size - 1) / block_size);
    if (grid_size < 64) grid_size = 64;  // ensure enough parallelism

    energy_reduction_kernel<<<grid_size, block_size, 0, m_stream>>>(
        m_eng->GetVoltDevPtr(), m_eng->GetCurrDevPtr(),
        Nx, Ny, Nz, d_energy_sum);

}

bool CUDAEnergyMonitor::CheckConvergence(unsigned int current_ts)
{
    if (m_converged) return true;
    if (current_ts < m_last_check_ts + m_check_interval) return false;
    m_last_check_ts = current_ts;

    ComputeEnergy();

    // Copy result to CPU (synchronous on stream)
    float energy = 0.0f;
    cudaMemcpyAsync(&energy, d_energy_sum, sizeof(float),
                    cudaMemcpyDeviceToHost, m_stream);
    cudaStreamSynchronize(m_stream);

    m_last_energy = energy;

    // If energy is still increasing, update the peak and do NOT converge.
    // This prevents premature convergence before the excitation pulse
    // has fully entered the domain.
    if (energy > m_peak_energy)
    {
        m_peak_energy = energy;
        m_peak_step = current_ts;
        return false;
    }

    if (current_ts < m_min_stop_ts)
        return false;

    // Only allow convergence if:
    // 1. We have a non-zero peak energy
    // 2. The energy has been decreasing for at least one check interval
    //    after the peak (so we don't catch a local minimum before the peak)
    // 3. The current energy is below the threshold fraction of the peak
    if (m_peak_energy > 0.0f &&
        current_ts > m_peak_step + m_check_interval &&
        energy / m_peak_energy < m_threshold)
    {
        m_converged = true;
        m_converged_step = current_ts;
        return true;
    }

    return false;
}
