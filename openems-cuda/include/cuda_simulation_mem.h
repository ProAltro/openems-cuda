#pragma once

#include <string>
#include <vector>
#include <complex>

#include "openems_cuda.h"
#include "cuda_port_monitor.h"

// In-memory GPU simulation that returns results directly.
// No file I/O, no probe files, no HDF5 dumps.
//
// Usage:
//   CUDASimulationMem sim(gpu_id);
//   sim.setup(xml_file);
//   sim.run();                         // FDTD on GPU
//   auto [v, i] = sim.get_port_ts();   // voltage / current time series
//   auto [Ex, Ey, Ez, Hx, Hy, Hz] = sim.get_fields();
//
class CUDASimulationMem
{
public:
    explicit CUDASimulationMem(int gpu_id = 0);
    ~CUDASimulationMem();

    bool setup(const std::string& xml_file);
    void run();

    // Port time series (after run())
    std::vector<float> get_port_voltage() const;
    std::vector<float> get_port_current() const;

    // Final field arrays (host memory, N-I-J-K layout)
    // Returns 3*N cells each. Nullptr if not downloaded.
    const float* get_E_field() const;
    const float* get_H_field() const;

    unsigned int get_Nx() const;
    unsigned int get_Ny() const;
    unsigned int get_Nz() const;
    float get_timestep() const;
    unsigned int get_numTS() const;

    bool has_port() const { return m_port_monitor != nullptr; }

protected:
    int m_gpu_id;
    openEMS_CUDA* m_fdtd = nullptr;
    Engine_CUDA* m_engine = nullptr;
    CUDAPortMonitor* m_port_monitor = nullptr;

    // Final field snapshot downloaded to host
    std::vector<float> m_E_host;
    std::vector<float> m_H_host;
    bool m_fields_downloaded = false;

    void download_fields();
};
