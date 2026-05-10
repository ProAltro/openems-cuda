#pragma once

#include <cuda_runtime.h>
#include "FDTD/extensions/engine_extension.h"
#include "cuda_array.cuh"

class Operator_Ext_UPML;
class Engine_CUDA;

// GPU implementation of the uniaxial PML (UPML) engine extension.
//
// The UPML uses a split-field formulation with auxiliary flux variables.
// All auxiliary arrays live on GPU so there is no PCIe traffic between
// voltage/current update steps.
//
// The algorithm is identical to Engine_Ext_UPML (engine_ext_upml.cpp)
// but parallelised: one CUDA thread per PML cell.
//
// Four stages per timestep, matching the CPU version:
//   DoPreVoltageUpdates()   — swap E-field with flux
//   [main Yee E-update]
//   DoPostVoltageUpdates()  — apply vvfn correction to E-field
//   DoPreCurrentUpdates()   — swap H-field with flux
//   [main Yee H-update]
//   DoPostCurrentUpdates()  — apply iifn correction to H-field
class Engine_Ext_CUDA_PML : public Engine_Extension
{
public:
    Engine_Ext_CUDA_PML(Operator_Ext_UPML* op_upml, Engine_CUDA* eng_cuda);
    virtual ~Engine_Ext_CUDA_PML();

    using Engine_Extension::DoPreVoltageUpdates;
    using Engine_Extension::DoPostVoltageUpdates;
    using Engine_Extension::DoPreCurrentUpdates;
    using Engine_Extension::DoPostCurrentUpdates;

    virtual void DoPreVoltageUpdates()  override;
    virtual void DoPostVoltageUpdates() override;
    virtual void DoPreCurrentUpdates()  override;
    virtual void DoPostCurrentUpdates() override;

    virtual std::string GetExtensionName() const override
    { return "CUDA UPML Extension"; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

private:
    Operator_Ext_UPML* m_Op_UPML;
    Engine_CUDA*        m_EngCUDA;

    // PML region geometry (local coords, size = m_numLines)
    uint32_t m_startX, m_startY, m_startZ;
    uint32_t m_numX,   m_numY,   m_numZ;

    // Full grid size (needed to index into d_volt / d_curr)
    uint32_t m_Nx, m_Ny, m_Nz;

    // GPU copies of the PML operator coefficients (PML-region sized)
    CudaArray<float> d_vv, d_vvfo, d_vvfn;   // voltage coefficients
    CudaArray<float> d_ii, d_iifo, d_iifn;   // current coefficients

    // GPU auxiliary (flux) arrays (PML-region sized)
    CudaArray<float> d_volt_flux;
    CudaArray<float> d_curr_flux;

    cudaStream_t m_stream;

    dim3 m_block, m_grid;
};
