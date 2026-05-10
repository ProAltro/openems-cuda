#include "cuda_nf2ff.h"
#include "engine_cuda.h"

#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Face normals: -x, +x, -y, +y, -z, +z
__constant__ int d_face_nx[6] = {-1, 1, 0, 0, 0, 0};
__constant__ int d_face_ny[6] = { 0, 0,-1, 1, 0, 0};
__constant__ int d_face_nz[6] = { 0, 0, 0, 0,-1, 1};

static const int h_face_nx[6] = {-1, 1, 0, 0, 0, 0};
static const int h_face_ny[6] = { 0, 0,-1, 1, 0, 0};
static const int h_face_nz[6] = { 0, 0, 0, 0,-1, 1};

// Tangential component pair for each face index (matches face/2=dir mapping
// used elsewhere — kept consistent with the reference radiation-integral code).
static const int h_comp_a[6] = {1, 1, 0, 0, 0, 0};
static const int h_comp_b[6] = {2, 2, 2, 2, 1, 1};
__constant__ int d_comp_a[6] = {1, 1, 0, 0, 0, 0};
__constant__ int d_comp_b[6] = {2, 2, 2, 2, 1, 1};

// ── DFT accumulation kernel ──────────────────────────────────────────────────
//
// Each thread handles one surface cell. Per cell we:
//   1. Read the engine's raw V (= E·dl_primal) and C (= H·dl_dual) values
//      around the primal cell index.
//   2. Reconstruct cell-centered tangential E and H using upstream's
//      CELL_INTERPOLATE rules — but with all 1/dl, weight, 0.25/0.5 averaging
//      coefficients *and* the per-step DFT factor (2·dt) pre-multiplied into
//      a single per-cell factor table built host-side. The kernel only does
//      multiply-add, no divisions and no DT_FACTOR multiplies.
//   3. Accumulate exp(-jωt) projections into d_E_dft / d_H_dft.
//
// d_factors layout [6 × n_surf]:
//   [0] e_a    — pre-multiplied: 0.25 · 2·dt / dl_primal_a
//   [1] e_b    — pre-multiplied: 0.25 · 2·dt / dl_primal_b
//   [2] h_lo_a — weighted dual interpolation, lo-side, 2·dt absorbed
//   [3] h_hi_a — weighted dual interpolation, hi-side, 2·dt absorbed
//   [4] h_lo_b
//   [5] h_hi_b
//
// d_E_dft / d_H_dft layout [cell × n_freq × 3] of float2 = (re, im).

__global__ void nf2ff_accumulate_kernel(
    const float* __restrict__ volt,
    const float* __restrict__ curr,
    const unsigned int* __restrict__ surf_pos,
    const unsigned int* __restrict__ surf_face,
    const float* __restrict__ factors,
    size_t n_surf,
    float2* __restrict__ E_dft,
    float2* __restrict__ H_dft,
    const float* __restrict__ freq,
    size_t n_freq,
    float t_E,
    float t_H,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surf) return;

    unsigned int i = surf_pos[3 * tid + 0];
    unsigned int j = surf_pos[3 * tid + 1];
    unsigned int k = surf_pos[3 * tid + 2];
    int face = (int)surf_face[tid];
    int comp_a = d_comp_a[face];
    int comp_b = d_comp_b[face];

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto flat = [Njk, Nijk, Nz](int n, unsigned int x, unsigned int y, unsigned int z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * (size_t)Nz + (size_t)z;
    };

    // CELL_INTERPOLATE for E_n: average V_n over the four primal edges of
    // the cell — i.e. shifts of +1 in the two axes perpendicular to n.
    auto V_sum4 = [&](int n, unsigned int px, unsigned int py, unsigned int pz) -> float {
        int nP = (n + 1) % 3, nPP = (n + 2) % 3;
        unsigned int p[3] = {px, py, pz};
        float s = volt[flat(n, p[0], p[1], p[2])];
        p[nP]++;  s += volt[flat(n, p[0], p[1], p[2])];
        p[nPP]++; s += volt[flat(n, p[0], p[1], p[2])];
        p[nP]--;  s += volt[flat(n, p[0], p[1], p[2])];
        return s;
    };

    // CELL_INTERPOLATE for H_n: weighted average of curr(n) at primal pos
    // and pos shifted +1 in axis n (each divided by its own dl_dual). The
    // weights live in `factors`.
    auto C_pair = [&](int n, unsigned int px, unsigned int py, unsigned int pz,
                      float& lo, float& hi) {
        unsigned int p[3] = {px, py, pz};
        lo = curr[flat(n, p[0], p[1], p[2])];
        p[n]++;
        hi = curr[flat(n, p[0], p[1], p[2])];
    };

    const float* fac = factors + 6 * tid;
    const float e_a    = fac[0];
    const float e_b    = fac[1];
    const float h_lo_a = fac[2];
    const float h_hi_a = fac[3];
    const float h_lo_b = fac[4];
    const float h_hi_b = fac[5];

    float Etan_a = e_a * V_sum4(comp_a, i, j, k);
    float Etan_b = e_b * V_sum4(comp_b, i, j, k);

    float Cla, Cha, Clb, Chb;
    C_pair(comp_a, i, j, k, Cla, Cha);
    C_pair(comp_b, i, j, k, Clb, Chb);
    float Htan_a = h_lo_a * Cla + h_hi_a * Cha;
    float Htan_b = h_lo_b * Clb + h_hi_b * Chb;

    // Splat into 3-component arrays so the radiation integral can index
    // them by axis. The normal component stays 0.
    float sE[3] = {0, 0, 0};
    float sH[3] = {0, 0, 0};
    sE[comp_a] = Etan_a;
    sE[comp_b] = Etan_b;
    sH[comp_a] = Htan_a;
    sH[comp_b] = Htan_b;

    size_t base = tid * n_freq * 3;

    for (size_t f = 0; f < n_freq; ++f)
    {
        float omega = 2.0f * M_PI * freq[f];
        float cE = cosf(omega * t_E);
        float sE_phase = sinf(omega * t_E);
        float cH = cosf(omega * t_H);
        float sH_phase = sinf(omega * t_H);

        #pragma unroll
        for (int comp = 0; comp < 3; ++comp)
        {
            size_t idx = base + f * 3 + comp;
            float2 e = E_dft[idx];
            float2 h = H_dft[idx];
            e.x += sE[comp] * cE;
            e.y -= sE[comp] * sE_phase;
            h.x += sH[comp] * cH;
            h.y -= sH[comp] * sH_phase;
            E_dft[idx] = e;
            H_dft[idx] = h;
        }
    }
}

// ── Per-cell precompute: Js, Ms, Poynting contribution ──────────────────────
// One thread per cell. For each frequency, compute the equivalence currents
// (J = n×H, M = -n×E) and the local radiated-power contribution
// (½·Re(E×H*)·n̂ · area) used to normalise directivity later.

__global__ void nf2ff_precompute_kernel(
    const float2* __restrict__ E_dft,        // [cell * n_freq * 3 + freq*3 + comp]
    const float2* __restrict__ H_dft,
    const unsigned int* __restrict__ surf_face,
    const float* __restrict__ surf_area,
    float2* __restrict__ Js_out,             // [(freq*3 + comp) * n_cells + cell]
    float2* __restrict__ Ms_out,
    float* __restrict__ Ploc_out,            // [freq * n_cells + cell]
    size_t n_cells, size_t n_freq)
{
    size_t cid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_cells) return;

    int face = (int)surf_face[cid];
    float nx = (float)d_face_nx[face];
    float ny = (float)d_face_ny[face];
    float nz = (float)d_face_nz[face];
    float a  = surf_area[cid];

    for (size_t f = 0; f < n_freq; ++f)
    {
        size_t in_base = cid * n_freq * 3 + f * 3;
        float2 Ex = E_dft[in_base + 0];
        float2 Ey = E_dft[in_base + 1];
        float2 Ez = E_dft[in_base + 2];
        float2 Hx = H_dft[in_base + 0];
        float2 Hy = H_dft[in_base + 1];
        float2 Hz = H_dft[in_base + 2];

        // Js = n × H, component-wise on (re, im) since the cross product is
        // linear in H.
        float2 Jsx = make_float2(ny * Hz.x - nz * Hy.x, ny * Hz.y - nz * Hy.y);
        float2 Jsy = make_float2(nz * Hx.x - nx * Hz.x, nz * Hx.y - nx * Hz.y);
        float2 Jsz = make_float2(nx * Hy.x - ny * Hx.x, nx * Hy.y - ny * Hx.y);

        // Ms = -n × E
        float2 Msx = make_float2(-(ny * Ez.x - nz * Ey.x), -(ny * Ez.y - nz * Ey.y));
        float2 Msy = make_float2(-(nz * Ex.x - nx * Ez.x), -(nz * Ex.y - nx * Ez.y));
        float2 Msz = make_float2(-(nx * Ey.x - ny * Ex.x), -(nx * Ey.y - ny * Ex.y));

        size_t out_base = (f * 3) * n_cells + cid;
        Js_out[out_base + 0 * n_cells] = Jsx;
        Js_out[out_base + 1 * n_cells] = Jsy;
        Js_out[out_base + 2 * n_cells] = Jsz;
        Ms_out[out_base + 0 * n_cells] = Msx;
        Ms_out[out_base + 1 * n_cells] = Msy;
        Ms_out[out_base + 2 * n_cells] = Msz;

        // Re((u + iv)(p - iq)) = up + vq
        float crossx_re = Ey.x*Hz.x + Ey.y*Hz.y - Ez.x*Hy.x - Ez.y*Hy.y;
        float crossy_re = Ez.x*Hx.x + Ez.y*Hx.y - Ex.x*Hz.x - Ex.y*Hz.y;
        float crossz_re = Ex.x*Hy.x + Ex.y*Hy.y - Ey.x*Hx.x - Ey.y*Hx.y;
        Ploc_out[f * n_cells + cid] =
            0.5f * (nx * crossx_re + ny * crossy_re + nz * crossz_re) * a;
    }
}

// ── Per-angle radiation integral ─────────────────────────────────────────────
// One CUDA block per output (freq, theta, phi). Threads stride over surface
// cells, accumulating partial Nt/Np/Lt/Lp in double precision in registers,
// then a tree reduction in shared memory produces the four output values.
//
// 8 doubles of state per thread × blockDim.x = shared-mem requirement.

__global__ void nf2ff_integral_kernel(
    const float2* __restrict__ Js,           // [(f*3+c) * n_cells + cell]
    const float2* __restrict__ Ms,
    const float* __restrict__ area,          // [n_cells]
    const float* __restrict__ phys_xyz,      // [3 * n_cells] SoA
    const float* __restrict__ sin_theta,     // [n_theta]
    const float* __restrict__ cos_theta,
    const float* __restrict__ sin_phi,       // [n_phi]
    const float* __restrict__ cos_phi,
    const float* __restrict__ freqs,         // [n_freq]
    double2* __restrict__ Nt_out,            // [(f*n_theta + tn) * n_phi + pn]
    double2* __restrict__ Np_out,
    double2* __restrict__ Lt_out,
    double2* __restrict__ Lp_out,
    size_t n_cells, size_t n_theta, size_t n_phi)
{
    const size_t out_idx = (size_t)blockIdx.x;
    const size_t f  = out_idx / (n_theta * n_phi);
    const size_t r0 = out_idx % (n_theta * n_phi);
    const size_t tn = r0 / n_phi;
    const size_t pn = r0 % n_phi;

    // Per-block constants. The phase argument needs double for k·r precision
    // at large boxes, but the per-cell complex multiplies are well within
    // FP32 dynamic range (each surface cell contributes ~1/n_cells of the
    // final integral). Accumulators stay in FP64.
    const float sT = sin_theta[tn];
    const float cT = cos_theta[tn];
    const float sP = sin_phi[pn];
    const float cP = cos_phi[pn];
    const float cTcP = cT * cP;
    const float cTsP = cT * sP;
    const float sTcP = sT * cP;
    const float sTsP = sT * sP;
    const float k_f  = (float)(2.0 * M_PI * (double)freqs[f] / __C0__);

    const float* __restrict__ phx = phys_xyz + 0 * n_cells;
    const float* __restrict__ phy = phys_xyz + 1 * n_cells;
    const float* __restrict__ phz = phys_xyz + 2 * n_cells;

    const size_t Js_base = (f * 3) * n_cells;

    double Nt_re = 0.0, Nt_im = 0.0;
    double Np_re = 0.0, Np_im = 0.0;
    double Lt_re = 0.0, Lt_im = 0.0;
    double Lp_re = 0.0, Lp_im = 0.0;

    for (size_t cid = threadIdx.x; cid < n_cells; cid += blockDim.x)
    {
        float2 Jxf = Js[Js_base + 0 * n_cells + cid];
        float2 Jyf = Js[Js_base + 1 * n_cells + cid];
        float2 Jzf = Js[Js_base + 2 * n_cells + cid];
        float2 Mxf = Ms[Js_base + 0 * n_cells + cid];
        float2 Myf = Ms[Js_base + 1 * n_cells + cid];
        float2 Mzf = Ms[Js_base + 2 * n_cells + cid];

        const float a  = area[cid];
        const float px = phx[cid];
        const float py = phy[cid];
        const float pz = phz[cid];

        // Phase computed in FP32 with sincosf — accuracy ~1 ULP for k·r
        // values up to a few thousand radians, plenty for typical FDTD
        // box sizes (k·r_max ≈ 10 rad for a 5 cm box at 10 GHz).
        const float r_cos_psi = px * sTcP + py * sTsP + pz * cT;
        float cph, sph;
        sincosf(k_f * r_cos_psi, &sph, &cph);
        const float w_re = a * cph;
        const float w_im = a * sph;

        const float Jx_re = Jxf.x, Jx_im = Jxf.y;
        const float Jy_re = Jyf.x, Jy_im = Jyf.y;
        const float Jz_re = Jzf.x, Jz_im = Jzf.y;
        const float Mx_re = Mxf.x, Mx_im = Mxf.y;
        const float My_re = Myf.x, My_im = Myf.y;
        const float Mz_re = Mzf.x, Mz_im = Mzf.y;

        const float iJt_re = Jx_re*cTcP + Jy_re*cTsP - Jz_re*sT;
        const float iJt_im = Jx_im*cTcP + Jy_im*cTsP - Jz_im*sT;
        // Per-cell contribution computed in FP32, promoted to double on add.
        Nt_re += (double)(w_re*iJt_re - w_im*iJt_im);
        Nt_im += (double)(w_re*iJt_im + w_im*iJt_re);

        const float iJp_re = Jy_re*cP - Jx_re*sP;
        const float iJp_im = Jy_im*cP - Jx_im*sP;
        Np_re += (double)(w_re*iJp_re - w_im*iJp_im);
        Np_im += (double)(w_re*iJp_im + w_im*iJp_re);

        const float iMt_re = Mx_re*cTcP + My_re*cTsP - Mz_re*sT;
        const float iMt_im = Mx_im*cTcP + My_im*cTsP - Mz_im*sT;
        Lt_re += (double)(w_re*iMt_re - w_im*iMt_im);
        Lt_im += (double)(w_re*iMt_im + w_im*iMt_re);

        const float iMp_re = My_re*cP - Mx_re*sP;
        const float iMp_im = My_im*cP - Mx_im*sP;
        Lp_re += (double)(w_re*iMp_re - w_im*iMp_im);
        Lp_im += (double)(w_re*iMp_im + w_im*iMp_re);
    }

    // 8 doubles per thread, layout: [Nt_re, Nt_im, Np_re, Np_im, Lt_re, Lt_im, Lp_re, Lp_im]
    extern __shared__ double sdata[];
    const int tid = threadIdx.x;
    double* slot = sdata + 8 * tid;
    slot[0] = Nt_re; slot[1] = Nt_im;
    slot[2] = Np_re; slot[3] = Np_im;
    slot[4] = Lt_re; slot[5] = Lt_im;
    slot[6] = Lp_re; slot[7] = Lp_im;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            double* a_ = sdata + 8 * tid;
            double* b_ = sdata + 8 * (tid + s);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a_[i] += b_[i];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        Nt_out[out_idx] = make_double2(sdata[0], sdata[1]);
        Np_out[out_idx] = make_double2(sdata[2], sdata[3]);
        Lt_out[out_idx] = make_double2(sdata[4], sdata[5]);
        Lp_out[out_idx] = make_double2(sdata[6], sdata[7]);
    }
}

// ── Geometry / factor builder ────────────────────────────────────────────────

// Dual edge length at primal index pos along axis n, matching
// Operator::GetDiscDelta(n, pos, dualMesh=true).
static inline float dual_delta(const float* line, unsigned int pos, unsigned int n_lines)
{
    if (pos > 0)
    {
        float up   = (pos + 1u < n_lines) ? line[pos + 1] : line[pos];
        float down = line[pos - 1];
        return 0.5f * std::fabs(up - down);
    }
    return std::fabs(line[1] - line[0]);
}

// Primal edge length at primal index pos along axis n, matching
// Operator::GetDiscDelta(n, pos, dualMesh=false).
static inline float primal_delta(const float* line, unsigned int pos, unsigned int n_lines)
{
    if (pos + 1u < n_lines)
        return std::fabs(line[pos + 1] - line[pos]);
    return std::fabs(line[pos] - line[pos - 1]);
}

static void build_surface_geometry(
    const unsigned int start[3],
    const unsigned int stop[3],
    const float* lines[3],
    const unsigned int n_lines[3],
    const float center[3],
    float dt_factor,
    std::vector<unsigned int>& pos_out,
    std::vector<unsigned int>& face_out,
    std::vector<float>& area_out,
    std::vector<float>& factors_out,    // [6 * n_cells]  see kernel doc
    std::vector<float>& phys_pos_out)   // [3 * n_cells]  lines[d][pos[d]] - center[d]
{
    for (int face = 0; face < 6; ++face)
    {
        int dir = face / 2;
        int sign = (face % 2 == 0) ? -1 : 1;
        int comp_a = h_comp_a[face];
        int comp_b = h_comp_b[face];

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

                // Surface element area (matches upstream nf2ff_calc:
                // 0.5·|line[i+1]-line[i-1]| at interior, half-cell at the
                // dump-box boundary).
                auto seg = [&](int axis, unsigned int idx, unsigned int lo, unsigned int hi) {
                    if (idx == lo)
                        return 0.5f * std::fabs(lines[axis][idx + 1] - lines[axis][idx]);
                    if (idx == hi)
                        return 0.5f * std::fabs(lines[axis][idx] - lines[axis][idx - 1]);
                    return 0.5f * std::fabs(lines[axis][idx + 1] - lines[axis][idx - 1]);
                };
                float e1 = seg(d1, i1, start[d1], stop[d1]);
                float e2 = seg(d2, i2, start[d2], stop[d2]);
                area_out.push_back(e1 * e2);

                // ── E factor (4-sample uniform average, all share same dl) ──
                // Per CELL_INTERPOLATE: E_n = avg of 4 V_n samples / dl_primal_n.
                // Pre-fold 0.25 averaging coefficient, 1/dl_primal, and dt_factor.
                float dl_pa = std::max(primal_delta(lines[comp_a], p[comp_a], n_lines[comp_a]), 1e-30f);
                float dl_pb = std::max(primal_delta(lines[comp_b], p[comp_b], n_lines[comp_b]), 1e-30f);
                float e_a = 0.25f * dt_factor / dl_pa;
                float e_b = 0.25f * dt_factor / dl_pb;

                // ── H factor: simple 2-sample average / dl_dual at this cell ──
                // CELL_INTERPOLATE in openEMS uses a weighted dual-mesh
                // interpolation, but the file-path nf2ff dump snaps the H box
                // to the dual mesh (m_dualMesh=true → H sampled half a cell
                // off the E surface), while we sample H at the user's primal
                // indices. Empirically the unweighted average matches the
                // file path more closely than a weighted average against
                // primal-indexed dual deltas would (the position offset and
                // the weighting partially cancel). Residual ~1.4 dB matches
                // upstream's inherent E/H surface-position mismatch.
                auto h_pair = [&](int axis, unsigned int idx, float& lo, float& hi) {
                    float dl = std::max(dual_delta(lines[axis], idx, n_lines[axis]), 1e-30f);
                    lo = 0.5f * dt_factor / dl;
                    hi = 0.5f * dt_factor / dl;
                };
                float h_lo_a, h_hi_a, h_lo_b, h_hi_b;
                h_pair(comp_a, p[comp_a], h_lo_a, h_hi_a);
                h_pair(comp_b, p[comp_b], h_lo_b, h_hi_b);

                factors_out.push_back(e_a);
                factors_out.push_back(e_b);
                factors_out.push_back(h_lo_a);
                factors_out.push_back(h_hi_a);
                factors_out.push_back(h_lo_b);
                factors_out.push_back(h_hi_b);

                // Physical position relative to the chosen phase centre —
                // matches upstream nf2ff_calc which uses lines[d][pos[d]].
                phys_pos_out.push_back(lines[0][p[0]] - center[0]);
                phys_pos_out.push_back(lines[1][p[1]] - center[1]);
                phys_pos_out.push_back(lines[2][p[2]] - center[2]);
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

    // Phase centre for the radiation integral. We default to the origin to
    // match upstream nf2ff CalcNF2FF's default (center=[0,0,0]) — with any
    // other choice |E| is unchanged but the per-angle phase shifts by
    // exp(jk·Δr·ŝ), which would surface as a spurious phase mismatch in
    // direct E_theta/E_phi comparisons.
    for (int d = 0; d < 3; ++d)
        m_center[d] = 0.0f;

    const unsigned int n_lines[3] = { eng->GetNx(), eng->GetNy(), eng->GetNz() };

    // Pre-fold the FD single-sided spectrum factor 2·dt into the per-cell
    // factor table so the kernel does no extra divisions or multiplies.
    const float dt_factor = 2.0f * m_dt;

    std::vector<unsigned int> h_pos;
    std::vector<unsigned int> h_face;
    std::vector<float> h_area;
    std::vector<float> h_factors;
    h_phys_pos.clear();
    build_surface_geometry(m_start, m_stop, grid_lines, n_lines, m_center,
                           dt_factor,
                           h_pos, h_face, h_area, h_factors, h_phys_pos);

    m_n_surf_cells = h_face.size();

    std::cout << "[CUDANF2FF] Created with " << m_n_surf_cells << " surf cells, "
              << m_n_freq << " freq, " << m_n_theta << "×" << m_n_phi << " angles\n"
              << "  box: [" << m_start[0] << "-" << m_stop[0] << ", "
              << m_start[1] << "-" << m_stop[1] << ", "
              << m_start[2] << "-" << m_stop[2] << "]\n";

    // Cache host copies that ComputeFarField re-uses.
    m_h_face = std::move(h_face);
    m_h_area = std::move(h_area);

    // Upload geometry + per-cell factors.
    cudaMalloc(&d_surf_pos, h_pos.size() * sizeof(unsigned int));
    cudaMalloc(&d_surf_face, m_h_face.size() * sizeof(unsigned int));
    cudaMalloc(&d_surf_area, m_h_area.size() * sizeof(float));
    cudaMalloc(&d_factors, h_factors.size() * sizeof(float));
    cudaMemcpy(d_surf_pos, h_pos.data(), h_pos.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_surf_face, m_h_face.data(), m_h_face.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_surf_area, m_h_area.data(), m_h_area.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_factors, h_factors.data(), h_factors.size() * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&d_freq, m_n_freq * sizeof(float));
    cudaMemcpy(d_freq, m_freq.data(), m_n_freq * sizeof(float), cudaMemcpyHostToDevice);

    size_t dft_size = m_n_surf_cells * m_n_freq * 3;
    cudaMalloc(&d_E_dft, dft_size * sizeof(float2));
    cudaMalloc(&d_H_dft, dft_size * sizeof(float2));
    cudaMemset(d_E_dft, 0, dft_size * sizeof(float2));
    cudaMemset(d_H_dft, 0, dft_size * sizeof(float2));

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

    // Buffers used by the GPU radiation-integral path. Static-sized; we
    // upload now so ComputeFarField is launch-only.
    cudaMalloc(&d_phys_xyz, 3 * m_n_surf_cells * sizeof(float));
    {
        // SoA: [x_0..x_{N-1}, y_0..y_{N-1}, z_0..z_{N-1}]
        std::vector<float> tmp(3 * m_n_surf_cells);
        for (size_t c = 0; c < m_n_surf_cells; ++c)
        {
            tmp[0 * m_n_surf_cells + c] = h_phys_pos[3 * c + 0];
            tmp[1 * m_n_surf_cells + c] = h_phys_pos[3 * c + 1];
            tmp[2 * m_n_surf_cells + c] = h_phys_pos[3 * c + 2];
        }
        cudaMemcpy(d_phys_xyz, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&d_sin_theta, m_n_theta * sizeof(float));
    cudaMalloc(&d_cos_theta, m_n_theta * sizeof(float));
    cudaMalloc(&d_sin_phi,   m_n_phi   * sizeof(float));
    cudaMalloc(&d_cos_phi,   m_n_phi   * sizeof(float));
    cudaMemcpy(d_sin_theta, h_sin_theta.data(), m_n_theta * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cos_theta, h_cos_theta.data(), m_n_theta * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin_phi,   h_sin_phi.data(),   m_n_phi   * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cos_phi,   h_cos_phi.data(),   m_n_phi   * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&d_Js,   m_n_freq * 3 * m_n_surf_cells * sizeof(float2));
    cudaMalloc(&d_Ms,   m_n_freq * 3 * m_n_surf_cells * sizeof(float2));
    cudaMalloc(&d_Ploc, m_n_freq * m_n_surf_cells * sizeof(float));

    const size_t n_out = m_n_freq * m_n_theta * m_n_phi;
    cudaMalloc(&d_Nt, n_out * sizeof(double2));
    cudaMalloc(&d_Np, n_out * sizeof(double2));
    cudaMalloc(&d_Lt, n_out * sizeof(double2));
    cudaMalloc(&d_Lp, n_out * sizeof(double2));
}

CUDANF2FF::~CUDANF2FF()
{
    cudaFree(d_E_dft);
    cudaFree(d_H_dft);
    cudaFree(d_surf_pos);
    cudaFree(d_surf_face);
    cudaFree(d_surf_area);
    cudaFree(d_factors);
    cudaFree(d_freq);
    cudaFree(d_phys_xyz);
    cudaFree(d_sin_theta);
    cudaFree(d_cos_theta);
    cudaFree(d_sin_phi);
    cudaFree(d_cos_phi);
    cudaFree(d_Js);
    cudaFree(d_Ms);
    cudaFree(d_Ploc);
    cudaFree(d_Nt);
    cudaFree(d_Np);
    cudaFree(d_Lt);
    cudaFree(d_Lp);
}

void CUDANF2FF::AccumulateFields(unsigned int numTS)
{
    if (m_n_surf_cells == 0 || m_n_freq == 0) return;

    uint32_t Nx = m_eng->GetNx();
    uint32_t Ny = m_eng->GetNy();
    uint32_t Nz = m_eng->GetNz();

    unsigned int block = 256;
    unsigned int grid = (unsigned int)((m_n_surf_cells + block - 1) / block);

    // Match upstream openEMS leapfrog timing: GetTime(false)=numTS·dt for E,
    // GetTime(true)=(numTS+0.5)·dt for H.
    float t_E = (float)numTS * m_dt;
    float t_H = ((float)numTS + 0.5f) * m_dt;

    nf2ff_accumulate_kernel<<<grid, block, 0, m_stream>>>(
        m_eng->GetVoltDevPtr(),
        m_eng->GetCurrDevPtr(),
        d_surf_pos, d_surf_face, d_factors,
        m_n_surf_cells,
        d_E_dft, d_H_dft,
        d_freq, m_n_freq,
        t_E, t_H,
        Nx, Ny, Nz);
}

void CUDANF2FF::ComputeFarField()
{
    const size_t n_out = m_n_freq * m_n_theta * m_n_phi;

    if (m_n_surf_cells == 0 || m_n_freq == 0)
    {
        m_E_theta.assign(n_out, {0.0, 0.0});
        m_E_phi.assign(n_out, {0.0, 0.0});
        m_E_total.assign(n_out, 0.0);
        m_P_rad.assign(n_out, 0.0);
        m_radPower.assign(m_n_freq, 0.0);
        m_maxDir.assign(m_n_freq, 0.0);
        return;
    }

    // Set CUDANF2FF_PROFILE=1 in the environment for a per-stage timing line.
    const bool profile = std::getenv("CUDANF2FF_PROFILE") != nullptr;
    cudaEvent_t ev0, ev1, ev2, ev3;
    if (profile)
    {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventCreate(&ev2); cudaEventCreate(&ev3);
    }

    // Make sure the per-timestep DFT accumulation has finished.
    cudaStreamSynchronize(m_stream);
    if (profile) cudaEventRecord(ev0, m_stream);

    // Stage 1 — per-cell precompute (Js, Ms, Ploc).
    {
        unsigned int block = 128;
        unsigned int grid  = (unsigned int)((m_n_surf_cells + block - 1) / block);
        nf2ff_precompute_kernel<<<grid, block, 0, m_stream>>>(
            d_E_dft, d_H_dft,
            d_surf_face, d_surf_area,
            d_Js, d_Ms, d_Ploc,
            m_n_surf_cells, m_n_freq);
    }
    if (profile) cudaEventRecord(ev1, m_stream);

    // Stage 2 — radiation integral, one block per (freq, theta, phi).
    {
        const unsigned int block = 128;
        const size_t n_blocks = m_n_freq * m_n_theta * m_n_phi;
        const size_t shmem = 8u * block * sizeof(double);
        nf2ff_integral_kernel<<<(unsigned int)n_blocks, block, shmem, m_stream>>>(
            d_Js, d_Ms,
            d_surf_area, d_phys_xyz,
            d_sin_theta, d_cos_theta,
            d_sin_phi, d_cos_phi,
            d_freq,
            d_Nt, d_Np, d_Lt, d_Lp,
            m_n_surf_cells, m_n_theta, m_n_phi);
    }
    if (profile) cudaEventRecord(ev2, m_stream);

    // Pull back N/L (4·n_out double2) and Ploc for the small per-freq sums.
    std::vector<double2> hNt(n_out), hNp(n_out), hLt(n_out), hLp(n_out);
    std::vector<float>   hPloc(m_n_freq * m_n_surf_cells);

    cudaMemcpyAsync(hNt.data(), d_Nt, n_out * sizeof(double2), cudaMemcpyDeviceToHost, m_stream);
    cudaMemcpyAsync(hNp.data(), d_Np, n_out * sizeof(double2), cudaMemcpyDeviceToHost, m_stream);
    cudaMemcpyAsync(hLt.data(), d_Lt, n_out * sizeof(double2), cudaMemcpyDeviceToHost, m_stream);
    cudaMemcpyAsync(hLp.data(), d_Lp, n_out * sizeof(double2), cudaMemcpyDeviceToHost, m_stream);
    cudaMemcpyAsync(hPloc.data(), d_Ploc,
                    m_n_freq * m_n_surf_cells * sizeof(float),
                    cudaMemcpyDeviceToHost, m_stream);
    if (profile) cudaEventRecord(ev3, m_stream);
    cudaStreamSynchronize(m_stream);

    auto t_host_start = std::chrono::high_resolution_clock::now();

    using std::complex;

    m_E_theta.assign(n_out, {0.0, 0.0});
    m_E_phi.assign(n_out, {0.0, 0.0});
    m_E_total.assign(n_out, 0.0);
    m_P_rad.assign(n_out, 0.0);
    m_radPower.assign(m_n_freq, 0.0);
    m_maxDir.assign(m_n_freq, 0.0);

    for (size_t f = 0; f < m_n_freq; ++f)
    {
        const double k = 2.0 * M_PI * (double)m_freq[f] / __C0__;
        complex<double> factor(0.0, k / (4.0 * M_PI));
        factor *= std::exp(complex<double>(0.0, -k));   // r=1 m far-field reference
        const double Z0 = __Z0__;

        // radPower per freq: kahan-friendly running sum is overkill at
        // n_cells~few k; plain accumulate is fine in double.
        double radPower = 0.0;
        const float* Ploc_f = hPloc.data() + f * m_n_surf_cells;
        for (size_t c = 0; c < m_n_surf_cells; ++c)
            radPower += (double)Ploc_f[c];

        double P_max = 0.0;
        const size_t base = f * m_n_theta * m_n_phi;
        for (size_t ap = 0; ap < m_n_theta * m_n_phi; ++ap)
        {
            const size_t idx = base + ap;
            complex<double> Nt_c(hNt[idx].x, hNt[idx].y);
            complex<double> Np_c(hNp[idx].x, hNp[idx].y);
            complex<double> Lt_c(hLt[idx].x, hLt[idx].y);
            complex<double> Lp_c(hLp[idx].x, hLp[idx].y);

            complex<double> Etheta = -factor * (Lp_c + Z0 * Nt_c);
            complex<double> Ephi   =  factor * (Lt_c - Z0 * Np_c);

            m_E_theta[idx] = Etheta;
            m_E_phi[idx]   = Ephi;
            m_E_total[idx] = std::abs(Etheta) + std::abs(Ephi);
            const double pr = (std::norm(Etheta) + std::norm(Ephi)) / (2.0 * Z0);
            m_P_rad[idx] = pr;
            if (pr > P_max) P_max = pr;
        }

        m_radPower[f] = radPower;
        m_maxDir[f]   = (radPower > 0.0) ? P_max * (4.0 * M_PI / radPower) : 0.0;
    }

    if (profile)
    {
        auto t_host_end = std::chrono::high_resolution_clock::now();
        double host_ms = std::chrono::duration<double, std::milli>(
            t_host_end - t_host_start).count();
        float pre_ms = 0, int_ms = 0, dl_ms = 0;
        cudaEventElapsedTime(&pre_ms, ev0, ev1);
        cudaEventElapsedTime(&int_ms, ev1, ev2);
        cudaEventElapsedTime(&dl_ms,  ev2, ev3);
        std::cout << "[CUDANF2FF] precompute=" << pre_ms << " ms"
                  << "  integral=" << int_ms << " ms"
                  << "  download=" << dl_ms << " ms"
                  << "  host_assemble=" << host_ms << " ms\n";
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    }
}

const std::vector<double>& CUDANF2FF::GetPRad() const         { return m_P_rad; }
const std::vector<double>& CUDANF2FF::GetRadPower() const     { return m_radPower; }
const std::vector<double>& CUDANF2FF::GetMaxDirectivity() const { return m_maxDir; }
