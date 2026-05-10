#include "cuda_nf2ff.h"
#include "engine_cuda.h"

#include <cmath>
#include <cuda_runtime.h>
#include <iostream>

// ── Constants ────────────────────────────────────────────────────────────────

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Use openEMS constants.h values (already defined as double)
// __C0__ = 299792458
// __Z0__ = 376.730313461

// Face normals: -x, +x, -y, +y, -z, +z
__constant__ int d_face_nx[6] = {-1, 1, 0, 0, 0, 0};
__constant__ int d_face_ny[6] = { 0, 0,-1, 1, 0, 0};
__constant__ int d_face_nz[6] = { 0, 0, 0, 0,-1, 1};

// Host copies for CPU post-processing
static const int h_face_nx[6] = {-1, 1, 0, 0, 0, 0};
static const int h_face_ny[6] = { 0, 0,-1, 1, 0, 0};
static const int h_face_nz[6] = { 0, 0, 0, 0,-1, 1};

// ── DFT accumulation kernel ──────────────────────────────────────────────────
//
// Each thread handles one surface cell.  Reads the 3 E-components and
// 3 H-components at that cell and accumulates them into per-frequency
// DFT buffers.
//
// Layout: d_E_dft[cell * n_freq * 3 + freq*3 + comp]  (float2 = {re, im})

__global__ void nf2ff_accumulate_kernel(
    const float* __restrict__ volt,
    const float* __restrict__ curr,
    const unsigned int* __restrict__ surf_pos,
    const unsigned int* __restrict__ surf_face,
    size_t n_surf,
    float2* __restrict__ E_dft,
    float2* __restrict__ H_dft,
    const float* __restrict__ freq,
    size_t n_freq,
    float dt,
    unsigned int numTS,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surf) return;

    unsigned int i = surf_pos[3 * tid + 0];
    unsigned int j = surf_pos[3 * tid + 1];
    unsigned int k = surf_pos[3 * tid + 2];
    // int face = surf_face[tid];  // not needed for field read

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto flat = [Njk, Nijk, Nz](int n, unsigned int x, unsigned int y, unsigned int z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    float E[3], H[3];
    E[0] = volt[flat(0, i, j, k)];
    E[1] = volt[flat(1, i, j, k)];
    E[2] = volt[flat(2, i, j, k)];
    H[0] = curr[flat(0, i, j, k)];
    H[1] = curr[flat(1, i, j, k)];
    H[2] = curr[flat(2, i, j, k)];

    float t = numTS * dt;
    size_t base = tid * n_freq * 3;

    for (size_t f = 0; f < n_freq; ++f)
    {
        float omega = 2.0f * M_PI * freq[f];
        float c = cosf(omega * t);
        float s = sinf(omega * t);

        #pragma unroll
        for (int comp = 0; comp < 3; ++comp)
        {
            size_t idx = base + f * 3 + comp;
            float2 e = E_dft[idx];
            float2 h = H_dft[idx];
            e.x += E[comp] * c;
            e.y -= E[comp] * s;   // exp(-j*omega*t) = cos - j*sin
            h.x += H[comp] * c;
            h.y -= H[comp] * s;
            E_dft[idx] = e;
            H_dft[idx] = h;
        }
    }
}

// ── Helper: surface geometry builder ─────────────────────────────────────────

static void build_surface_geometry(
    const unsigned int start[3],
    const unsigned int stop[3],
    const float* lines[3],
    std::vector<unsigned int>& pos_out,
    std::vector<unsigned int>& face_out,
    std::vector<float>& area_out)
{
    // Face order: -x, +x, -y, +y, -z, +z
    for (int face = 0; face < 6; ++face)
    {
        int dir = face / 2;
        int sign = (face % 2 == 0) ? -1 : 1;

        unsigned int fixed = (sign < 0) ? start[dir] : stop[dir];

        int d1 = (dir + 1) % 3;
        int d2 = (dir + 2) % 3;

        for (unsigned int i1 = start[d1]; i1 <= stop[d1]; ++i1)
        {
            for (unsigned int i2 = start[d2]; i2 <= stop[d2]; ++i2)
            {
                unsigned int p[3];
                p[dir] = fixed;
                p[d1] = i1;
                p[d2] = i2;
                pos_out.push_back(p[0]);
                pos_out.push_back(p[1]);
                pos_out.push_back(p[2]);
                face_out.push_back(face);

                // Area = edge_length_d1 * edge_length_d2
                float e1, e2;
                if (i1 == start[d1])
                    e1 = 0.5f * fabs(lines[d1][i1 + 1] - lines[d1][i1]);
                else if (i1 == stop[d1])
                    e1 = 0.5f * fabs(lines[d1][i1] - lines[d1][i1 - 1]);
                else
                    e1 = 0.5f * fabs(lines[d1][i1 + 1] - lines[d1][i1 - 1]);

                if (i2 == start[d2])
                    e2 = 0.5f * fabs(lines[d2][i2 + 1] - lines[d2][i2]);
                else if (i2 == stop[d2])
                    e2 = 0.5f * fabs(lines[d2][i2] - lines[d2][i2 - 1]);
                else
                    e2 = 0.5f * fabs(lines[d2][i2 + 1] - lines[d2][i2 - 1]);

                area_out.push_back(e1 * e2);
            }
        }
    }
}

// ── CUDANF2FF implementation ─────────────────────────────────────────────────

CUDANF2FF::CUDANF2FF(Engine_CUDA* eng,
                     const unsigned int box_start[3],
                     const unsigned int box_stop[3],
                     const std::vector<float>& freq,
                     const std::vector<float>& theta_deg,
                     const std::vector<float>& phi_deg,
                     float dt,
                     const float* grid_lines[3])
    : m_eng(eng), m_stream(eng->GetStream()), m_n_freq(freq.size()),
      m_n_theta(theta_deg.size()), m_n_phi(phi_deg.size()), m_dt(dt),
      m_freq(freq), m_theta(theta_deg), m_phi(phi_deg)
{
    for (int d = 0; d < 3; ++d)
    {
        m_start[d] = box_start[d];
        m_stop[d] = box_stop[d];
    }

    // Build surface geometry on host
    std::vector<unsigned int> h_pos;
    std::vector<unsigned int> h_face;
    std::vector<float> h_area;
    build_surface_geometry(m_start, m_stop, grid_lines, h_pos, h_face, h_area);

    m_n_surf_cells = h_face.size();

    // Upload to GPU
    cudaMalloc(&d_surf_pos, h_pos.size() * sizeof(unsigned int));
    cudaMalloc(&d_surf_face, h_face.size() * sizeof(unsigned int));
    cudaMalloc(&d_surf_area, h_area.size() * sizeof(float));
    cudaMemcpy(d_surf_pos, h_pos.data(), h_pos.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_surf_face, h_face.data(), h_face.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_surf_area, h_area.data(), h_area.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Upload frequencies
    cudaMalloc(&d_freq, m_n_freq * sizeof(float));
    cudaMemcpy(d_freq, m_freq.data(), m_n_freq * sizeof(float), cudaMemcpyHostToDevice);

    // Allocate DFT accumulators (initialized to zero)
    size_t dft_size = m_n_surf_cells * m_n_freq * 3;
    cudaMalloc(&d_E_dft, dft_size * sizeof(float2));
    cudaMalloc(&d_H_dft, dft_size * sizeof(float2));
    cudaMemset(d_E_dft, 0, dft_size * sizeof(float2));
    cudaMemset(d_H_dft, 0, dft_size * sizeof(float2));

    // Pre-compute sin/cos tables for theta/phi on host
    h_sin_theta.resize(m_n_theta);
    h_cos_theta.resize(m_n_theta);
    h_sin_phi.resize(m_n_phi);
    h_cos_phi.resize(m_n_phi);
    for (size_t i = 0; i < m_n_theta; ++i)
    {
        h_sin_theta[i] = sinf(m_theta[i] * M_PI / 180.0f);
        h_cos_theta[i] = cosf(m_theta[i] * M_PI / 180.0f);
    }
    for (size_t i = 0; i < m_n_phi; ++i)
    {
        h_sin_phi[i] = sinf(m_phi[i] * M_PI / 180.0f);
        h_cos_phi[i] = cosf(m_phi[i] * M_PI / 180.0f);
    }

    // Compute box centre
    for (int d = 0; d < 3; ++d)
        m_center[d] = 0.5f * (grid_lines[d][m_start[d]] + grid_lines[d][m_stop[d]]);

}

CUDANF2FF::~CUDANF2FF()
{
    cudaFree(d_E_dft);
    cudaFree(d_H_dft);
    cudaFree(d_surf_pos);
    cudaFree(d_surf_face);
    cudaFree(d_surf_area);
    cudaFree(d_freq);
}

void CUDANF2FF::AccumulateFields(unsigned int numTS)
{
    if (m_n_surf_cells == 0 || m_n_freq == 0) return;

    uint32_t Nx = m_eng->GetNx();
    uint32_t Ny = m_eng->GetNy();
    uint32_t Nz = m_eng->GetNz();

    unsigned int block = 256;
    unsigned int grid = (unsigned int)((m_n_surf_cells + block - 1) / block);

    nf2ff_accumulate_kernel<<<grid, block, 0, m_stream>>>(
        m_eng->GetVoltDevPtr(),
        m_eng->GetCurrDevPtr(),
        d_surf_pos, d_surf_face,
        m_n_surf_cells,
        d_E_dft, d_H_dft,
        d_freq, m_n_freq,
        m_dt, numTS,
        Nx, Ny, Nz);
}

void CUDANF2FF::ComputeFarField()
{
    if (m_n_surf_cells == 0 || m_n_freq == 0)
    {
        m_E_theta.resize(m_n_freq * m_n_theta * m_n_phi, {0.0, 0.0});
        m_E_phi.resize(m_n_freq * m_n_theta * m_n_phi, {0.0, 0.0});
        m_E_total.resize(m_n_freq * m_n_theta * m_n_phi, 0.0);
        return;
    }

    // Synchronize to ensure all accumulation kernels are done
    cudaStreamSynchronize(m_stream);

    // Download DFT accumulators to host
    size_t dft_size = m_n_surf_cells * m_n_freq * 3;
    std::vector<float2> h_E_dft(dft_size);
    std::vector<float2> h_H_dft(dft_size);
    cudaMemcpy(h_E_dft.data(), d_E_dft, dft_size * sizeof(float2), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_H_dft.data(), d_H_dft, dft_size * sizeof(float2), cudaMemcpyDeviceToHost);

    // Download surface geometry (already on host except area)
    std::vector<unsigned int> h_pos(3 * m_n_surf_cells);
    std::vector<unsigned int> h_face(m_n_surf_cells);
    std::vector<float> h_area(m_n_surf_cells);
    cudaMemcpy(h_pos.data(), d_surf_pos, 3 * m_n_surf_cells * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_face.data(), d_surf_face, m_n_surf_cells * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_area.data(), d_surf_area, m_n_surf_cells * sizeof(float), cudaMemcpyDeviceToHost);

    // Resize output
    m_E_theta.resize(m_n_freq * m_n_theta * m_n_phi, {0.0, 0.0});
    m_E_phi.resize(m_n_freq * m_n_theta * m_n_phi, {0.0, 0.0});
    m_E_total.resize(m_n_freq * m_n_theta * m_n_phi, 0.0);
    m_P_rad.resize(m_n_freq * m_n_theta * m_n_phi, 0.0);
    m_radPower.resize(m_n_freq, 0.0);
    m_maxDir.resize(m_n_freq, 0.0);

    using std::complex;

    // For each frequency, compute radiation integral
    for (size_t f = 0; f < m_n_freq; ++f)
    {
        float freq_hz = m_freq[f];
        float k = 2.0f * M_PI * freq_hz / __C0__;
        complex<double> factor(0.0, (double)k / (4.0 * M_PI));
        // exp(-j*k*r) with r=1
        factor *= std::exp(complex<double>(0.0, -k));
        double Z0 = __Z0__;

        // Accumulators for Nt, Np, Lt, Lp per (theta, phi)
        std::vector<complex<double>> Nt(m_n_theta * m_n_phi, 0.0);
        std::vector<complex<double>> Np(m_n_theta * m_n_phi, 0.0);
        std::vector<complex<double>> Lt(m_n_theta * m_n_phi, 0.0);
        std::vector<complex<double>> Lp(m_n_theta * m_n_phi, 0.0);

        // Radiated power surface integral
        double radPower = 0.0;

        // Loop over surface cells
        for (size_t cid = 0; cid < m_n_surf_cells; ++cid)
        {
            int face = h_face[cid];
            double nx = (double)h_face_nx[face];
            double ny = (double)h_face_ny[face];
            double nz = (double)h_face_nz[face];

            // Reconstruct complex E and H for this cell at this frequency
            size_t base = cid * m_n_freq * 3 + f * 3;
            complex<double> Ex(h_E_dft[base + 0].x, h_E_dft[base + 0].y);
            complex<double> Ey(h_E_dft[base + 1].x, h_E_dft[base + 1].y);
            complex<double> Ez(h_E_dft[base + 2].x, h_E_dft[base + 2].y);
            complex<double> Hx(h_H_dft[base + 0].x, h_H_dft[base + 0].y);
            complex<double> Hy(h_H_dft[base + 1].x, h_H_dft[base + 1].y);
            complex<double> Hz(h_H_dft[base + 2].x, h_H_dft[base + 2].y);

            // Equivalent surface currents
            // Js = n × H
            complex<double> Jsx = ny * Hz - nz * Hy;
            complex<double> Jsy = nz * Hx - nx * Hz;
            complex<double> Jsz = nx * Hy - ny * Hx;

            // Ms = E × n  (which is -n × E)
            complex<double> Msx = Ey * nz - Ez * ny;
            complex<double> Msy = Ez * nx - Ex * nz;
            complex<double> Msz = Ex * ny - Ey * nx;

            // Surface power contribution
            // P = 0.5 * Re( (E × H*) · n ) * area
            complex<double> cross_x = Ey * std::conj(Hz) - Ez * std::conj(Hy);
            complex<double> cross_y = Ez * std::conj(Hx) - Ex * std::conj(Hz);
            complex<double> cross_z = Ex * std::conj(Hy) - Ey * std::conj(Hx);
            double P = 0.5 * std::real(nx * cross_x + ny * cross_y + nz * cross_z) * h_area[cid];
            radPower += P;

            // Cell position
            float px = h_pos[3 * cid + 0] - m_center[0];
            float py = h_pos[3 * cid + 1] - m_center[1];
            float pz = h_pos[3 * cid + 2] - m_center[2];

            // Radiation integral over angles
            for (size_t tn = 0; tn < m_n_theta; ++tn)
            {
                double sinT = (double)h_sin_theta[tn];
                double cosT = (double)h_cos_theta[tn];
                for (size_t pn = 0; pn < m_n_phi; ++pn)
                {
                    double sinP = (double)h_sin_phi[pn];
                    double cosP = (double)h_cos_phi[pn];

                    double r_cos_psi = (double)px * sinT * cosP + (double)py * sinT * sinP + (double)pz * cosT;
                    complex<double> exp_jkr = std::exp(complex<double>(0.0, (double)k * r_cos_psi));
                    double area = h_area[cid];

                    size_t ap = tn * m_n_phi + pn;
                    Nt[ap] += area * exp_jkr * (Jsx * cosT * cosP + Jsy * cosT * sinP - Jsz * sinT);
                    Np[ap] += area * exp_jkr * (Jsy * cosP - Jsx * sinP);
                    Lt[ap] += area * exp_jkr * (Msx * cosT * cosP + Msy * cosT * sinP - Msz * sinT);
                    Lp[ap] += area * exp_jkr * (Msy * cosP - Msx * sinP);
                }
            }
        }

        // Compute far-field E
        double P_max = 0.0;
        for (size_t tn = 0; tn < m_n_theta; ++tn)
        {
            for (size_t pn = 0; pn < m_n_phi; ++pn)
            {
                size_t ap = tn * m_n_phi + pn;
                size_t out_idx = f * m_n_theta * m_n_phi + ap;

                complex<double> Etheta = -factor * (Lp[ap] + Z0 * Nt[ap]);
                complex<double> Ephi   =  factor * (Lt[ap] - Z0 * Np[ap]);

                m_E_theta[out_idx] = Etheta;
                m_E_phi[out_idx]   = Ephi;
                m_E_total[out_idx] = std::abs(Etheta) + std::abs(Ephi);  // approximate
                m_P_rad[out_idx]   = std::norm(Etheta) + std::norm(Ephi);
                if (m_P_rad[out_idx] > P_max)
                    P_max = m_P_rad[out_idx];
            }
        }

        m_radPower[f] = radPower;
        if (radPower > 0)
            m_maxDir[f] = P_max * (4.0 * M_PI / radPower);  // directivity (r=1 cancels)
        else
            m_maxDir[f] = 0.0;
    }
}

const std::vector<double>& CUDANF2FF::GetPRad() const
{
    return m_P_rad;
}

const std::vector<double>& CUDANF2FF::GetRadPower() const
{
    return m_radPower;
}

const std::vector<double>& CUDANF2FF::GetMaxDirectivity() const
{
    return m_maxDir;
}
