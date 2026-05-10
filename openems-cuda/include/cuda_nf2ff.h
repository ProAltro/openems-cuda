#pragma once

#include <cuda_runtime.h>
#include <vector>
#include <complex>

class Engine_CUDA;

// GPU-native NF2FF (near-to-far-field) calculator.
//
// Two-stage implementation:
//   1. During FDTD time-stepping: AccumulateFields() runs a GPU kernel that
//      reads surface E/H and accumulates per-frequency DFT coefficients.
//   2. After simulation: ComputeFarField() downloads the DFT buffers and
//      evaluates the radiation integral on the CPU (single-threaded; fast
//      enough for modest angle grids).
//
// Usage (inside Engine_CUDA::IterateTS or a custom loop):
//   CUDANF2FF nf2ff(engine, box_start, box_stop, freq, theta, phi, dt, lines);
//   for each timestep:
//       nf2ff.AccumulateFields(numTS);
//   nf2ff.ComputeFarField();
//   auto E_theta = nf2ff.GetETheta();     // complex<double>[n_freq][n_theta][n_phi]
//
class CUDANF2FF
{
public:
    // box_start/stop: integer cell indices [0..Nx-1] etc.
    // freq: target frequency(ies) in Hz
    // theta_deg, phi_deg: observation angles in degrees
    // dt: FDTD timestep in seconds
    // grid_lines[3]: actual mesh line coordinates for each direction
    CUDANF2FF(Engine_CUDA* eng,
              const unsigned int box_start[3],
              const unsigned int box_stop[3],
              const std::vector<float>& freq,
              const std::vector<float>& theta_deg,
              const std::vector<float>& phi_deg,
              float dt,
              const float* grid_lines[3]);

    ~CUDANF2FF();

    // Accumulate E/H surface fields into DFT buffers.
    // Should be called every timestep (or at the processing interval).
    void AccumulateFields(unsigned int numTS);

    // Compute far-field pattern from accumulated DFT coefficients.
    // Synchronous — downloads results to host.
    void ComputeFarField();

    // Results: flat index = freq * n_theta * n_phi + theta * n_phi + phi
    const std::vector<std::complex<double>>& GetETheta() const { return m_E_theta; }
    const std::vector<std::complex<double>>& GetEPhi()   const { return m_E_phi; }
    const std::vector<double>& GetETotal() const { return m_E_total; }
    const std::vector<double>& GetPRad() const;
    const std::vector<double>& GetRadPower() const;
    const std::vector<double>& GetMaxDirectivity() const;

    size_t GetNumFreq() const { return m_n_freq; }
    size_t GetNumTheta() const { return m_n_theta; }
    size_t GetNumPhi() const { return m_n_phi; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

protected:
    Engine_CUDA* m_eng;
    cudaStream_t m_stream;

    unsigned int m_start[3];
    unsigned int m_stop[3];
    float m_center[3];

    size_t m_n_freq;
    size_t m_n_theta;
    size_t m_n_phi;
    float m_dt;

    // Host frequency / angle vectors
    std::vector<float> m_freq;
    std::vector<float> m_theta;
    std::vector<float> m_phi;

    // Host trig tables
    std::vector<float> h_sin_theta;
    std::vector<float> h_cos_theta;
    std::vector<float> h_sin_phi;
    std::vector<float> h_cos_phi;

    // Device DFT accumulators (flat: cell * n_freq * 3 + freq*3 + comp)
    float2* d_E_dft = nullptr;
    float2* d_H_dft = nullptr;

    // Device surface geometry
    unsigned int* d_surf_pos = nullptr;   // [3][n_surf_cells]
    unsigned int* d_surf_face = nullptr;  // [n_surf_cells]  face 0..5
    float*        d_surf_area = nullptr;  // [n_surf_cells]
    float*        d_freq = nullptr;       // [n_freq]
    size_t m_n_surf_cells = 0;

    // Host results after ComputeFarField()
    std::vector<std::complex<double>> m_E_theta;
    std::vector<std::complex<double>> m_E_phi;
    std::vector<double> m_E_total;
    std::vector<double> m_P_rad;
    std::vector<double> m_radPower;
    std::vector<double> m_maxDir;
};
