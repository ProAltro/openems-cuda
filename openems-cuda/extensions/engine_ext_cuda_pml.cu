#include "engine_ext_cuda_pml.h"
#include "engine_cuda.h"

#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/extensions/engine_extension.h"

#include <stdexcept>
#include <cstring>

// ── UPML CUDA kernels ─────────────────────────────────────────────────────────
//
// Each kernel operates on the PML sub-region.
// Thread (li, lj, lk) maps to local PML coordinates:
//   global pos = (li + startX, lj + startY, lk + startZ)
//
// PML coefficients use PML-local indexing (lx, ly, lz).
// Global field arrays (volt, curr) use global (Nx, Ny, Nz) strides.

// N-I-J-K flat index for a grid of dimensions (N=3, Nx, Ny, Nz)
__device__ __forceinline__
size_t global_idx(uint32_t n, uint32_t i, uint32_t j, uint32_t k,
                  uint32_t Ny, uint32_t Nz, uint32_t Nx)
{
    return (size_t)n * Nx * Ny * Nz
         + (size_t)i * Ny * Nz
         + (size_t)j * Nz
         + (size_t)k;
}

__device__ __forceinline__
size_t pml_idx(uint32_t n, uint32_t li, uint32_t lj, uint32_t lk,
               uint32_t pNy, uint32_t pNz, uint32_t pNx)
{
    return (size_t)n * pNx * pNy * pNz
         + (size_t)li * pNy * pNz
         + (size_t)lj * pNz
         + (size_t)lk;
}

// ── DoPreVoltageUpdates kernel ────────────────────────────────────────────────
// Mirrors engine_ext_upml.cpp:DoPreVoltageUpdatesImpl
// Swap volt[global_pos] with volt_flux[local_pos] through a 3-register dance:
//   new_flux   = vv[loc] * volt[pos] - vvfo[loc] * flux[loc]
//   volt[pos]  = flux[loc]    (volt now holds the OLD flux for the Yee update)
//   flux[loc]  = new_flux
__global__ void pml_pre_voltage_kernel(
    float*       volt,            // global E-field array
    float*       volt_flux,       // PML flux array (PML-local)
    const float* vv,              // PML coefficients (PML-local)
    const float* vvfo,
    uint32_t sx, uint32_t sy, uint32_t sz,   // PML start in global coords
    uint32_t pNx, uint32_t pNy, uint32_t pNz, // PML region size
    uint32_t gNx, uint32_t gNy, uint32_t gNz) // global grid size
{
    const uint32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lj = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t lk = blockIdx.z * blockDim.z + threadIdx.z;
    if (li >= pNx || lj >= pNy || lk >= pNz) return;

    const uint32_t gi = li + sx, gj = lj + sy, gk = lk + sz;

    for (uint32_t n = 0; n < 3; ++n)
    {
        size_t gidx = global_idx(n, gi, gj, gk, gNy, gNz, gNx);
        size_t pidx = pml_idx  (n, li, lj, lk, pNy, pNz, pNx);

        float f_help = __ldg(&vv[pidx]) * volt[gidx]
                     - __ldg(&vvfo[pidx]) * volt_flux[pidx];
        volt[gidx]      = volt_flux[pidx];
        volt_flux[pidx] = f_help;
    }
}

// ── DoPostVoltageUpdates kernel ───────────────────────────────────────────────
// Mirrors engine_ext_upml.cpp:DoPostVoltageUpdatesImpl
// After the Yee update ran on the modified volt[] values, combine with vvfn:
//   old_flux         = flux[loc]
//   flux[loc]        = volt[pos]          (store the Yee result as new flux)
//   volt[pos]        = old_flux + vvfn * flux[loc]
__global__ void pml_post_voltage_kernel(
    float*       volt,
    float*       volt_flux,
    const float* vvfn,
    uint32_t sx, uint32_t sy, uint32_t sz,
    uint32_t pNx, uint32_t pNy, uint32_t pNz,
    uint32_t gNx, uint32_t gNy, uint32_t gNz)
{
    const uint32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lj = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t lk = blockIdx.z * blockDim.z + threadIdx.z;
    if (li >= pNx || lj >= pNy || lk >= pNz) return;

    const uint32_t gi = li + sx, gj = lj + sy, gk = lk + sz;

    for (uint32_t n = 0; n < 3; ++n)
    {
        size_t gidx = global_idx(n, gi, gj, gk, gNy, gNz, gNx);
        size_t pidx = pml_idx  (n, li, lj, lk, pNy, pNz, pNx);

        float f_help    = volt_flux[pidx];
        volt_flux[pidx] = volt[gidx];
        volt[gidx]      = f_help + __ldg(&vvfn[pidx]) * volt_flux[pidx];
    }
}

// ── DoPreCurrentUpdates kernel ────────────────────────────────────────────────
__global__ void pml_pre_current_kernel(
    float*       curr,
    float*       curr_flux,
    const float* ii,
    const float* iifo,
    uint32_t sx, uint32_t sy, uint32_t sz,
    uint32_t pNx, uint32_t pNy, uint32_t pNz,
    uint32_t gNx, uint32_t gNy, uint32_t gNz)
{
    const uint32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lj = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t lk = blockIdx.z * blockDim.z + threadIdx.z;
    if (li >= pNx || lj >= pNy || lk >= pNz) return;

    const uint32_t gi = li + sx, gj = lj + sy, gk = lk + sz;

    for (uint32_t n = 0; n < 3; ++n)
    {
        size_t gidx = global_idx(n, gi, gj, gk, gNy, gNz, gNx);
        size_t pidx = pml_idx  (n, li, lj, lk, pNy, pNz, pNx);

        float f_help = __ldg(&ii[pidx]) * curr[gidx]
                     - __ldg(&iifo[pidx]) * curr_flux[pidx];
        curr[gidx]      = curr_flux[pidx];
        curr_flux[pidx] = f_help;
    }
}

// ── DoPostCurrentUpdates kernel ───────────────────────────────────────────────
__global__ void pml_post_current_kernel(
    float*       curr,
    float*       curr_flux,
    const float* iifn,
    uint32_t sx, uint32_t sy, uint32_t sz,
    uint32_t pNx, uint32_t pNy, uint32_t pNz,
    uint32_t gNx, uint32_t gNy, uint32_t gNz)
{
    const uint32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lj = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t lk = blockIdx.z * blockDim.z + threadIdx.z;
    if (li >= pNx || lj >= pNy || lk >= pNz) return;

    const uint32_t gi = li + sx, gj = lj + sy, gk = lk + sz;

    for (uint32_t n = 0; n < 3; ++n)
    {
        size_t gidx = global_idx(n, gi, gj, gk, gNy, gNz, gNx);
        size_t pidx = pml_idx  (n, li, lj, lk, pNy, pNz, pNx);

        float f_help    = curr_flux[pidx];
        curr_flux[pidx] = curr[gidx];
        curr[gidx]      = f_help + __ldg(&iifn[pidx]) * curr_flux[pidx];
    }
}

// ── Engine_Ext_CUDA_PML implementation ───────────────────────────────────────

Engine_Ext_CUDA_PML::Engine_Ext_CUDA_PML(
    Operator_Ext_UPML* op_upml, Engine_CUDA* eng_cuda)
    : Engine_Extension(op_upml),
      m_Op_UPML(op_upml),
      m_EngCUDA(eng_cuda)
{
    m_Priority = ENG_EXT_PRIO_UPML;
    m_stream   = eng_cuda->GetStream();

    m_startX = op_upml->m_StartPos[0];
    m_startY = op_upml->m_StartPos[1];
    m_startZ = op_upml->m_StartPos[2];
    m_numX   = op_upml->m_numLines[0];
    m_numY   = op_upml->m_numLines[1];
    m_numZ   = op_upml->m_numLines[2];

    m_Nx = eng_cuda->GetNx();
    m_Ny = eng_cuda->GetNy();
    m_Nz = eng_cuda->GetNz();

    // Upload PML operator coefficients to GPU
    d_vv.alloc(3, m_numX, m_numY, m_numZ);
    d_vv.upload(op_upml->vv, m_stream);

    d_vvfo.alloc(3, m_numX, m_numY, m_numZ);
    d_vvfo.upload(op_upml->vvfo, m_stream);

    d_vvfn.alloc(3, m_numX, m_numY, m_numZ);
    d_vvfn.upload(op_upml->vvfn, m_stream);

    d_ii.alloc(3, m_numX, m_numY, m_numZ);
    d_ii.upload(op_upml->ii, m_stream);

    d_iifo.alloc(3, m_numX, m_numY, m_numZ);
    d_iifo.upload(op_upml->iifo, m_stream);

    d_iifn.alloc(3, m_numX, m_numY, m_numZ);
    d_iifn.upload(op_upml->iifn, m_stream);

    // Allocate GPU flux arrays (zero-initialised by CudaArray::alloc)
    d_volt_flux.alloc(3, m_numX, m_numY, m_numZ);
    d_curr_flux.alloc(3, m_numX, m_numY, m_numZ);

    // Pre-compute kernel launch dims for the PML region
    m_block = dim3(8, 8, 8);
    m_grid  = dim3((m_numX + 7) / 8, (m_numY + 7) / 8, (m_numZ + 7) / 8);
}

Engine_Ext_CUDA_PML::~Engine_Ext_CUDA_PML() = default;

void Engine_Ext_CUDA_PML::DoPreVoltageUpdates()
{
    pml_pre_voltage_kernel<<<m_grid, m_block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(), d_volt_flux.data(),
        d_vv.data(), d_vvfo.data(),
        m_startX, m_startY, m_startZ,
        m_numX, m_numY, m_numZ,
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_PML::DoPostVoltageUpdates()
{
    pml_post_voltage_kernel<<<m_grid, m_block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(), d_volt_flux.data(),
        d_vvfn.data(),
        m_startX, m_startY, m_startZ,
        m_numX, m_numY, m_numZ,
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_PML::DoPreCurrentUpdates()
{
    pml_pre_current_kernel<<<m_grid, m_block, 0, m_stream>>>(
        m_EngCUDA->GetCurrDevPtr(), d_curr_flux.data(),
        d_ii.data(), d_iifo.data(),
        m_startX, m_startY, m_startZ,
        m_numX, m_numY, m_numZ,
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_PML::DoPostCurrentUpdates()
{
    pml_post_current_kernel<<<m_grid, m_block, 0, m_stream>>>(
        m_EngCUDA->GetCurrDevPtr(), d_curr_flux.data(),
        d_iifn.data(),
        m_startX, m_startY, m_startZ,
        m_numX, m_numY, m_numZ,
        m_Nx, m_Ny, m_Nz);
}
