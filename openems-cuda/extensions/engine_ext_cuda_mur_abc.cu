#include "engine_ext_cuda_mur_abc.h"
#include "engine_cuda.h"
#include "FDTD/extensions/operator_ext_excitation.h"

#include <algorithm>
#include <stdexcept>

// ── CUDA kernels ─────────────────────────────────────────────────────────────

__global__ void mur_pre_voltage_kernel(
    const float* __restrict__ volt,
    float* __restrict__       volt_nyP,
    float* __restrict__       volt_nyPP,
    const float* __restrict__ coeff_nyP,
    const float* __restrict__ coeff_nyPP,
    int ny, int nyP, int nyPP,
    unsigned int lineNr, int lineNrShift,
    unsigned int numLines0, unsigned int numLines1,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= numLines0 || j >= numLines1) return;

    const size_t idx2D = (size_t)i * numLines1 + j;

    unsigned int pos[]      = {0, 0, 0};
    unsigned int pos_shift[] = {0, 0, 0};
    pos[ny]      = lineNr;
    pos_shift[ny] = lineNrShift;
    pos[nyP]      = i;  pos_shift[nyP] = i;
    pos[nyPP]     = j;  pos_shift[nyPP] = j;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto flat = [Njk, Nijk, Nz](int n, unsigned int x, unsigned int y, unsigned int z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    // nyP component
    size_t f      = flat(nyP, pos[0],      pos[1],      pos[2]);
    size_t f_shift = flat(nyP, pos_shift[0], pos_shift[1], pos_shift[2]);
    volt_nyP[idx2D] = volt[f_shift] - coeff_nyP[idx2D] * volt[f];

    // nyPP component
    f      = flat(nyPP, pos[0],      pos[1],      pos[2]);
    f_shift = flat(nyPP, pos_shift[0], pos_shift[1], pos_shift[2]);
    volt_nyPP[idx2D] = volt[f_shift] - coeff_nyPP[idx2D] * volt[f];
}

__global__ void mur_post_voltage_kernel(
    const float* __restrict__ volt,
    float* __restrict__       volt_nyP,
    float* __restrict__       volt_nyPP,
    const float* __restrict__ coeff_nyP,
    const float* __restrict__ coeff_nyPP,
    int ny, int nyP, int nyPP,
    int lineNrShift,
    unsigned int numLines0, unsigned int numLines1,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= numLines0 || j >= numLines1) return;

    const size_t idx2D = (size_t)i * numLines1 + j;

    unsigned int pos_shift[] = {0, 0, 0};
    pos_shift[ny] = lineNrShift;
    pos_shift[nyP] = i;
    pos_shift[nyPP] = j;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto flat = [Njk, Nijk, Nz](int n, unsigned int x, unsigned int y, unsigned int z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    size_t f_shift = flat(nyP, pos_shift[0], pos_shift[1], pos_shift[2]);
    volt_nyP[idx2D] += coeff_nyP[idx2D] * volt[f_shift];

    f_shift = flat(nyPP, pos_shift[0], pos_shift[1], pos_shift[2]);
    volt_nyPP[idx2D] += coeff_nyPP[idx2D] * volt[f_shift];
}

__global__ void mur_apply_voltages_kernel(
    float* __restrict__       volt,
    const float* __restrict__ volt_nyP,
    const float* __restrict__ volt_nyPP,
    int ny, int nyP, int nyPP,
    unsigned int lineNr,
    unsigned int numLines0, unsigned int numLines1,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= numLines0 || j >= numLines1) return;

    const size_t idx2D = (size_t)i * numLines1 + j;

    unsigned int pos[] = {0, 0, 0};
    pos[ny]  = lineNr;
    pos[nyP] = i;
    pos[nyPP] = j;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto flat = [Njk, Nijk, Nz](int n, unsigned int x, unsigned int y, unsigned int z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    size_t f = flat(nyP, pos[0], pos[1], pos[2]);
    volt[f] = volt_nyP[idx2D];

    f = flat(nyPP, pos[0], pos[1], pos[2]);
    volt[f] = volt_nyPP[idx2D];
}

// ── Engine_Ext_CUDA_Mur_ABC implementation ───────────────────────────────────

Engine_Ext_CUDA_Mur_ABC::Engine_Ext_CUDA_Mur_ABC(
    Operator_Ext_Mur_ABC* op_ext, Engine_CUDA* eng_cuda)
    : Engine_Extension(op_ext),
      m_Op_mur(op_ext),
      m_EngCUDA(eng_cuda),
      m_stream(eng_cuda->GetStream())
{
    m_ny          = op_ext->m_ny;
    m_nyP         = op_ext->m_nyP;
    m_nyPP        = op_ext->m_nyPP;
    m_LineNr      = op_ext->m_LineNr;
    m_LineNr_Shift= op_ext->m_LineNr_Shift;
    m_numLines[0] = op_ext->m_numLines[0];
    m_numLines[1] = op_ext->m_numLines[1];
    m_start_TS    = 0;

    m_Nx = eng_cuda->GetNx();
    m_Ny = eng_cuda->GetNy();
    m_Nz = eng_cuda->GetNz();

    m_face_size = (size_t)m_numLines[0] * m_numLines[1];

    // Upload Mur coefficients to GPU
    const ArrayLib::ArrayIJ<FDTD_FLOAT>& coeff_nyP  = op_ext->m_Mur_Coeff_nyP;
    const ArrayLib::ArrayIJ<FDTD_FLOAT>& coeff_nyPP = op_ext->m_Mur_Coeff_nyPP;

    cudaMalloc(&d_coeff_nyP,  m_face_size * sizeof(float));
    cudaMalloc(&d_coeff_nyPP, m_face_size * sizeof(float));
    cudaMemcpy(d_coeff_nyP,  coeff_nyP.data(),  m_face_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_coeff_nyPP, coeff_nyPP.data(), m_face_size * sizeof(float), cudaMemcpyHostToDevice);

    // Allocate GPU scratch arrays (zero-initialised)
    cudaMalloc(&d_volt_nyP,  m_face_size * sizeof(float));
    cudaMalloc(&d_volt_nyPP, m_face_size * sizeof(float));
    cudaMemset(d_volt_nyP,  0, m_face_size * sizeof(float));
    cudaMemset(d_volt_nyPP, 0, m_face_size * sizeof(float));

    // Compute m_start_TS (same logic as CPU constructor)
    Operator_Ext_Excitation* Exc_ext = m_Op_mur->m_Op->GetExcitationExtension();
    if (Exc_ext)
    {
        int maxDelay = -1;
        for (unsigned int n = 0; n < Exc_ext->GetVoltCount(); ++n)
        {
            if (((Exc_ext->Volt_dir[n] == m_nyP) || (Exc_ext->Volt_dir[n] == m_nyPP))
                && (Exc_ext->Volt_index[m_ny][n] == m_LineNr))
            {
                if ((int)Exc_ext->Volt_delay[n] > maxDelay)
                    maxDelay = (int)Exc_ext->Volt_delay[n];
            }
        }
        if (maxDelay >= 0)
        {
            m_start_TS = maxDelay + m_Op_mur->m_Op->GetExcitationSignal()->GetLength() + 10;
        }
    }
}

Engine_Ext_CUDA_Mur_ABC::~Engine_Ext_CUDA_Mur_ABC()
{
    cudaFree(d_coeff_nyP);
    cudaFree(d_coeff_nyPP);
    cudaFree(d_volt_nyP);
    cudaFree(d_volt_nyPP);
}

void Engine_Ext_CUDA_Mur_ABC::DoPreVoltageUpdates()
{
    if ((int)m_EngCUDA->GetNumberOfTimesteps() < m_start_TS) return;
    if (m_face_size == 0) return;

    dim3 block(16, 16);
    dim3 grid((m_numLines[0] + 15) / 16, (m_numLines[1] + 15) / 16);

    mur_pre_voltage_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_volt_nyP, d_volt_nyPP,
        d_coeff_nyP, d_coeff_nyPP,
        m_ny, m_nyP, m_nyPP,
        m_LineNr, m_LineNr_Shift,
        m_numLines[0], m_numLines[1],
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_Mur_ABC::DoPostVoltageUpdates()
{
    if ((int)m_EngCUDA->GetNumberOfTimesteps() < m_start_TS) return;
    if (m_face_size == 0) return;

    dim3 block(16, 16);
    dim3 grid((m_numLines[0] + 15) / 16, (m_numLines[1] + 15) / 16);

    mur_post_voltage_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_volt_nyP, d_volt_nyPP,
        d_coeff_nyP, d_coeff_nyPP,
        m_ny, m_nyP, m_nyPP,
        m_LineNr_Shift,
        m_numLines[0], m_numLines[1],
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_Mur_ABC::Apply2Voltages()
{
    if ((int)m_EngCUDA->GetNumberOfTimesteps() < m_start_TS) return;
    if (m_face_size == 0) return;

    dim3 block(16, 16);
    dim3 grid((m_numLines[0] + 15) / 16, (m_numLines[1] + 15) / 16);

    mur_apply_voltages_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_volt_nyP, d_volt_nyPP,
        m_ny, m_nyP, m_nyPP,
        m_LineNr,
        m_numLines[0], m_numLines[1],
        m_Nx, m_Ny, m_Nz);
}
