#include "engine_ext_cuda_lumpedrlc.h"
#include "engine_cuda.h"

#include <cstring>
#include <stdexcept>

// ── CUDA kernel ──────────────────────────────────────────────────────────────

__global__ void lumpedrlc_apply_voltages_kernel(
    float* __restrict__       volt,
    const unsigned int* __restrict__   pos0,
    const unsigned int* __restrict__   pos1,
    const unsigned int* __restrict__   pos2,
    const int* __restrict__ dir,
    const float* __restrict__ vdn2,
    const float* __restrict__ jn1,
    const float* __restrict__ jn2,
    const float* __restrict__ il,
    const float* __restrict__ vv2,
    const float* __restrict__ vj1,
    const float* __restrict__ vj2,
    const float* __restrict__ vvd,
    const float* __restrict__ ib0,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    float* __restrict__ vdn0_out,
    float* __restrict__ jn0_out,
    unsigned int count,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    const unsigned int n = dir[tid];
    const unsigned int i = pos0[tid];
    const unsigned int j = pos1[tid];
    const unsigned int k = pos2[tid];

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    const size_t flat = (size_t)n * Nijk + (size_t)i * Njk + (size_t)j * Nz + k;

    // Read current engine voltage
    float vd0 = volt[flat];

    // Compute updated node voltage
    vd0 = vvd[tid] * (
              vd0
            - il[tid]
            + vv2[tid] * vdn2[tid]
            + vj1[tid] * jn1[tid]
            + vj2[tid] * jn2[tid]);

    // Update J[0]
    float j0 = ib0[tid] * (vd0 - vdn2[tid])
             - (ib0[tid] * b1[tid]) * jn1[tid]
             - (ib0[tid] * b2[tid]) * jn2[tid];

    // Write back to engine
    volt[flat] = vd0;

    // Store history for host
    vdn0_out[tid] = vd0;
    jn0_out[tid]  = j0;
}

// ── Helper ───────────────────────────────────────────────────────────────────

template <typename T>
static T* upload_array(const T* src, size_t n, cudaStream_t s = 0)
{
    if (!src || n == 0) return nullptr;
    T* d_ptr;
    cudaMalloc(&d_ptr, n * sizeof(T));
    cudaMemcpyAsync(d_ptr, src, n * sizeof(T), cudaMemcpyHostToDevice, s);
    return d_ptr;
}

// ── Engine_Ext_CUDA_LumpedRLC implementation ─────────────────────────────────

Engine_Ext_CUDA_LumpedRLC::Engine_Ext_CUDA_LumpedRLC(
    Operator_Ext_LumpedRLC* op_ext, Engine_CUDA* eng_cuda)
    : Engine_Extension(op_ext),
      m_Op_Ext_RLC(op_ext),
      m_EngCUDA(eng_cuda),
      m_stream(eng_cuda->GetStream())
{
    m_count = op_ext->RLC_count;
    m_Nx = eng_cuda->GetNx();
    m_Ny = eng_cuda->GetNy();
    m_Nz = eng_cuda->GetNz();

    // Allocate CPU history (same as CPU extension)
    v_Vdn = new FDTD_FLOAT*[3];
    v_Jn  = new FDTD_FLOAT*[3];

    if (m_count > 0)
    {
        v_Il = new FDTD_FLOAT[m_count];
        for (unsigned int p = 0; p < m_count; ++p)
            v_Il[p] = 0.0f;

        for (unsigned int k = 0; k < 3; ++k)
        {
            v_Vdn[k] = new FDTD_FLOAT[m_count];
            v_Jn[k]  = new FDTD_FLOAT[m_count];
            for (unsigned int p = 0; p < m_count; ++p)
            {
                v_Vdn[k][p] = 0.0f;
                v_Jn[k][p]  = 0.0f;
            }
        }
    }

    if (m_count == 0) return;

    // Upload coefficients
    d_vv2 = upload_array(op_ext->v_RLC_vv2, m_count);
    d_vj1 = upload_array(op_ext->v_RLC_vj1, m_count);
    d_vj2 = upload_array(op_ext->v_RLC_vj2, m_count);
    d_vvd = upload_array(op_ext->v_RLC_vvd, m_count);
    d_ib0 = upload_array(op_ext->v_RLC_ib0, m_count);
    d_b1  = upload_array(op_ext->v_RLC_b1,  m_count);
    d_b2  = upload_array(op_ext->v_RLC_b2,  m_count);
    d_i2v = upload_array(op_ext->v_RLC_i2v, m_count);
    d_ilv = upload_array(op_ext->v_RLC_ilv, m_count);

    // Upload positions
    d_pos[0] = upload_array(op_ext->v_RLC_pos[0], m_count);
    d_pos[1] = upload_array(op_ext->v_RLC_pos[1], m_count);
    d_pos[2] = upload_array(op_ext->v_RLC_pos[2], m_count);
    d_dir    = upload_array(op_ext->v_RLC_dir,    m_count);

    // Allocate device scratch for history
    cudaMalloc(&d_vdn2, m_count * sizeof(float));
    cudaMalloc(&d_jn1,  m_count * sizeof(float));
    cudaMalloc(&d_jn2,  m_count * sizeof(float));
    cudaMalloc(&d_il,   m_count * sizeof(float));

    cudaMalloc(&d_vdn0_out, m_count * sizeof(float));
    cudaMalloc(&d_jn0_out,  m_count * sizeof(float));
}

Engine_Ext_CUDA_LumpedRLC::~Engine_Ext_CUDA_LumpedRLC()
{
    auto free_if = [](void* p) { if (p) cudaFree(p); };
    free_if(d_vv2); free_if(d_vj1); free_if(d_vj2); free_if(d_vvd);
    free_if(d_ib0); free_if(d_b1);  free_if(d_b2);
    free_if(d_i2v); free_if(d_ilv);
    free_if(d_pos[0]); free_if(d_pos[1]); free_if(d_pos[2]);
    free_if(d_dir);
    free_if(d_vdn2); free_if(d_jn1); free_if(d_jn2); free_if(d_il);
    free_if(d_vdn0_out); free_if(d_jn0_out);

    if (m_count > 0)
    {
        delete[] v_Il;
        for (unsigned int k = 0; k < 3; ++k)
        {
            delete[] v_Vdn[k];
            delete[] v_Jn[k];
        }
    }
    delete[] v_Vdn;
    delete[] v_Jn;
}

void Engine_Ext_CUDA_LumpedRLC::DoPreVoltageUpdates()
{
    if (m_count == 0) return;

    // Shift Vd containers (same as CPU)
    FDTD_FLOAT* v_temp = v_Vdn[2];
    v_Vdn[2] = v_Vdn[1];
    v_Vdn[1] = v_Vdn[0];
    v_Vdn[0] = v_temp;

    // Update parallel inductor current
    for (unsigned int p = 0; p < m_count; ++p)
        v_Il[p] += (m_Op_Ext_RLC->v_RLC_i2v[p]) * (m_Op_Ext_RLC->v_RLC_ilv[p]) * v_Vdn[1][p];
}

void Engine_Ext_CUDA_LumpedRLC::Apply2Voltages()
{
    if (m_count == 0) return;

    // Shift J containers (same as CPU)
    FDTD_FLOAT* v_temp = v_Jn[2];
    v_Jn[2] = v_Jn[1];
    v_Jn[1] = v_Jn[0];
    v_Jn[0] = v_temp;

    // Upload history needed by the kernel
    cudaMemcpyAsync(d_vdn2, v_Vdn[2], m_count * sizeof(float), cudaMemcpyHostToDevice, m_stream);
    cudaMemcpyAsync(d_jn1,  v_Jn[1],  m_count * sizeof(float), cudaMemcpyHostToDevice, m_stream);
    cudaMemcpyAsync(d_jn2,  v_Jn[2],  m_count * sizeof(float), cudaMemcpyHostToDevice, m_stream);
    cudaMemcpyAsync(d_il,   v_Il,     m_count * sizeof(float), cudaMemcpyHostToDevice, m_stream);

    dim3 block(256);
    dim3 grid((m_count + 255) / 256);

    lumpedrlc_apply_voltages_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_pos[0], d_pos[1], d_pos[2], d_dir,
        d_vdn2, d_jn1, d_jn2, d_il,
        d_vv2, d_vj1, d_vj2, d_vvd,
        d_ib0, d_b1, d_b2,
        d_vdn0_out, d_jn0_out,
        m_count,
        m_Nx, m_Ny, m_Nz);

    // Download updated history
    cudaMemcpyAsync(v_Vdn[0], d_vdn0_out, m_count * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
    cudaMemcpyAsync(v_Jn[0],  d_jn0_out,  m_count * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
    cudaStreamSynchronize(m_stream);
}
