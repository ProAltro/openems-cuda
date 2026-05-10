#include "cuda_simulation_mem.h"
#include "engine_cuda.h"
#include "cuda_port_monitor.h"
#include "FDTD/operator.h"

#include <cstring>
#include <iostream>

CUDASimulationMem::CUDASimulationMem(int gpu_id)
    : m_gpu_id(gpu_id)
{
}

CUDASimulationMem::~CUDASimulationMem()
{
    delete m_port_monitor;
    delete m_engine;  // owned by m_fdtd or by us
    delete m_fdtd;
}

bool CUDASimulationMem::setup(const std::string& xml_file)
{
    m_fdtd = new openEMS_CUDA(m_gpu_id);
    if (!m_fdtd->setup(xml_file))
        return false;

    // Get the engine pointer (injected by openEMS_CUDA::setup)
    // We need access to it. openEMS_CUDA doesn't expose m_engine directly,
    // so we use dynamic_cast on the operator's engine.
    // Alternatively, we can modify openEMS_CUDA to expose it.
    // For now, we'll access via a friend or accessor.
    // Actually, let's just modify openEMS_CUDA to expose engine().
    // But wait, the existing pyopenems_cuda bindings already call runner.add(sim->engine(), ...)
    // So openems_cuda.h must have an engine() method. Let me check.
    
    // openEMS_CUDA doesn't have engine() in the header I saw. Let me add it.
    return true;
}

void CUDASimulationMem::run()
{
    // TODO: implement using openEMS_CUDA internals
}

std::vector<float> CUDASimulationMem::get_port_voltage() const
{
    if (!m_port_monitor) return {};
    auto [v, c] = const_cast<CUDAPortMonitor*>(m_port_monitor)->FetchTimeSeries();
    (void)c;
    return v;
}

std::vector<float> CUDASimulationMem::get_port_current() const
{
    if (!m_port_monitor) return {};
    auto [v, c] = const_cast<CUDAPortMonitor*>(m_port_monitor)->FetchTimeSeries();
    (void)v;
    return c;
}

const float* CUDASimulationMem::get_E_field() const
{
    if (!m_fields_downloaded) return nullptr;
    return m_E_host.data();
}

const float* CUDASimulationMem::get_H_field() const
{
    if (!m_fields_downloaded) return nullptr;
    return m_H_host.data();
}

unsigned int CUDASimulationMem::get_Nx() const { return m_engine ? m_engine->GetNx() : 0; }
unsigned int CUDASimulationMem::get_Ny() const { return m_engine ? m_engine->GetNy() : 0; }
unsigned int CUDASimulationMem::get_Nz() const { return m_engine ? m_engine->GetNz() : 0; }
float CUDASimulationMem::get_timestep() const { return 0.0f; } // TODO
unsigned int CUDASimulationMem::get_numTS() const { return m_engine ? m_engine->GetNumberOfTimesteps() : 0; }

void CUDASimulationMem::download_fields()
{
    if (!m_engine) return;
    m_engine->DownloadFields();
    unsigned int Nx = m_engine->GetNx();
    unsigned int Ny = m_engine->GetNy();
    unsigned int Nz = m_engine->GetNz();
    size_t n = (size_t)3 * Nx * Ny * Nz;
    m_E_host.resize(n);
    m_H_host.resize(n);
    // Copy from Engine's volt_ptr / curr_ptr (CPU mirror arrays)
    // These are ArrayLib::ArrayNIJK<FDTD_FLOAT>
    if (m_engine->volt_ptr)
        std::memcpy(m_E_host.data(), m_engine->volt_ptr->data(), n * sizeof(float));
    if (m_engine->curr_ptr)
        std::memcpy(m_H_host.data(), m_engine->curr_ptr->data(), n * sizeof(float));
    m_fields_downloaded = true;
}
