#pragma once

#include <cuda_runtime.h>
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/extensions/operator_ext_mur_abc.h"

class Engine_CUDA;

// GPU-native Mur ABC extension.
// Mirrors Engine_Ext_Mur_ABC but operates directly on GPU field arrays.
class Engine_Ext_CUDA_Mur_ABC : public Engine_Extension
{
public:
    Engine_Ext_CUDA_Mur_ABC(Operator_Ext_Mur_ABC* op_ext, Engine_CUDA* eng_cuda);
    virtual ~Engine_Ext_CUDA_Mur_ABC();

    virtual void DoPreVoltageUpdates()  override;
    virtual void DoPostVoltageUpdates() override;
    virtual void Apply2Voltages()       override;

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

protected:
    Operator_Ext_Mur_ABC* m_Op_mur;
    Engine_CUDA*          m_EngCUDA;
    cudaStream_t          m_stream;

    int       m_ny, m_nyP, m_nyPP;
    unsigned int m_LineNr;
    int       m_LineNr_Shift;
    unsigned int m_numLines[2];
    int       m_start_TS;

    // GPU coefficient arrays (2-D, row-major)
    float* d_coeff_nyP  = nullptr;
    float* d_coeff_nyPP = nullptr;

    // GPU scratch arrays for boundary voltages
    float* d_volt_nyP  = nullptr;
    float* d_volt_nyPP = nullptr;

    uint32_t m_Nx, m_Ny, m_Nz;
    size_t   m_face_size = 0;  // numLines[0] * numLines[1]
};
