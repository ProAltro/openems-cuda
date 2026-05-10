#pragma once

#include <cuda_runtime.h>
#include <functional>
#include "FDTD/engine.h"
#include "cuda_array.cuh"

class CUDAPortMonitor;
class CUDANF2FF;
class CUDAEnergyMonitor;

// GPU-resident FDTD engine.
//
// Inherits from Engine so it plugs into the existing openEMS operator /
// extension / processing infrastructure unchanged.
//
// Lifetime:
//   Engine_CUDA* eng = Engine_CUDA::New(op, gpu_id, stream);
//   eng->IterateTS(nsteps);         // fully async, stays on GPU
//   cudaStreamSynchronize(stream);  // caller decides when to sync
//   eng->DownloadFields();          // pull volt/curr back to CPU if needed
//   delete eng;
//
class Engine_CUDA : public Engine
{
public:
    // Factory — mirrors Engine::New signature.
    // stream=0 uses the default CUDA stream; pass a non-zero stream for
    // concurrent batch execution.
    static Engine_CUDA* New(const Operator* op,
                            int gpu_id    = 0,
                            cudaStream_t stream = 0);

    virtual ~Engine_CUDA();

    // ── Engine interface overrides ───────────────────────────────────────
    virtual void Init()  override;
    virtual void Reset() override;

    // Runs iterTS full Yee + extension steps entirely on the GPU.
    // Kernels are queued on m_stream and return immediately to the host.
    virtual bool IterateTS(unsigned int iterTS) override;

    // Async variant: skips inner cudaStreamSynchronize calls.
    // ONLY safe when ALL extensions are GPU-native (no CPU fallback).
    // The caller MUST cudaStreamSynchronize(m_stream) before reading results.
    bool IterateTS_Async(unsigned int iterTS);

    // ── Field accessors (for processing / extension fallback) ────────────
    // These do synchronous single-element GPU↔CPU transfers; use sparingly.
    virtual FDTD_FLOAT GetVolt(unsigned int n, unsigned int x,
                               unsigned int y, unsigned int z) const override;
    virtual void       SetVolt(unsigned int n, unsigned int x,
                               unsigned int y, unsigned int z,
                               FDTD_FLOAT value) override;
    virtual FDTD_FLOAT GetCurr(unsigned int n, unsigned int x,
                               unsigned int y, unsigned int z) const override;
    virtual void       SetCurr(unsigned int n, unsigned int x,
                               unsigned int y, unsigned int z,
                               FDTD_FLOAT value) override;

    // Array-version field accessors (shared with Engine; routed to GPU).
    virtual FDTD_FLOAT GetVolt(unsigned int n, const unsigned int pos[3]) const override;
    virtual void       SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v) override;
    virtual FDTD_FLOAT GetCurr(unsigned int n, const unsigned int pos[3]) const override;
    virtual void       SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v) override;

    // ── GPU helpers (used by CUDA extensions) ────────────────────────────
    cudaStream_t GetStream()    const { return m_stream;  }
    int          GetGpuId()     const { return m_gpu_id;  }

    // Raw device pointers to the field arrays (N-I-J-K layout).
    FDTD_FLOAT* GetVoltDevPtr() const { return d_volt.data(); }
    FDTD_FLOAT* GetCurrDevPtr() const { return d_curr.data(); }

    // Raw device pointers to operator coefficients.
    const FDTD_FLOAT* GetVVDevPtr() const { return d_vv.data(); }
    const FDTD_FLOAT* GetVIDevPtr() const { return d_vi.data(); }
    const FDTD_FLOAT* GetIIDevPtr() const { return d_ii.data(); }
    const FDTD_FLOAT* GetIVDevPtr() const { return d_iv.data(); }

    // Per-component accessors (useful for fused batch engine).
    // CudaArray stores one contiguous allocation; component n starts at offset n*Nx*Ny*Nz.
    FDTD_FLOAT* GetVoltDevPtr(int n) const { return d_volt.data() + d_volt.idx(n, 0, 0, 0); }
    FDTD_FLOAT* GetCurrDevPtr(int n) const { return d_curr.data() + d_curr.idx(n, 0, 0, 0); }
    const FDTD_FLOAT* GetVVDevPtr(int n) const { return d_vv.data() + d_vv.idx(n, 0, 0, 0); }
    const FDTD_FLOAT* GetVIDevPtr(int n) const { return d_vi.data() + d_vi.idx(n, 0, 0, 0); }
    const FDTD_FLOAT* GetIIDevPtr(int n) const { return d_ii.data() + d_ii.idx(n, 0, 0, 0); }
    const FDTD_FLOAT* GetIVDevPtr(int n) const { return d_iv.data() + d_iv.idx(n, 0, 0, 0); }

    uint32_t GetNx() const { return (uint32_t)numLines[0]; }
    uint32_t GetNy() const { return (uint32_t)numLines[1]; }
    uint32_t GetNz() const { return (uint32_t)numLines[2]; }

    // Allow the fused batch runner to update the timestep counter.
    void SetNumberOfTimesteps(unsigned int ts) { numTS = ts; }

    // Temporarily redirect all extension kernels to a shared stream (fused batch).
    void SetStreamForBatch(cudaStream_t stream);
    void RestoreStream();

    // Copy fields from GPU → CPU volt_ptr / curr_ptr (inherited ArrayNIJK).
    // Synchronous on the engine stream.
    void DownloadFields();

    // Register a port monitor to be called during IterateTS.
    // Set nullptr to disable.
    void SetPortMonitor(CUDAPortMonitor* mon, unsigned int record_interval = 1);
    CUDAPortMonitor* GetPortMonitor() const { return m_port_monitor; }
    unsigned int GetPortInterval() const { return m_port_interval; }

    // Register an NF2FF monitor to be called during IterateTS.
    // Set nullptr to disable.
    void SetNF2FF(CUDANF2FF* nf2ff, unsigned int interval = 1);

    // Access the NF2FF monitor and its interval.
    CUDANF2FF* GetNF2FF() const { return m_nf2ff; }
    bool HasNF2FF() const { return m_nf2ff != nullptr; }
    unsigned int GetNF2FFInterval() const { return m_nf2ff_interval; }

    // Register a timestep callback (called every interval steps).
    void SetTimestepCallback(std::function<void(unsigned int)> cb, unsigned int interval = 1);

    // Register an energy monitor for early stopping.
    void SetEnergyMonitor(CUDAEnergyMonitor* mon);
    CUDAEnergyMonitor* GetEnergyMonitor() const { return m_energy_monitor; }

protected:
    Engine_CUDA(const Operator* op, int gpu_id, cudaStream_t stream);

    // Override to create CUDA-aware extension objects (PML, excitation).
    virtual void InitExtensions() override;

    // Core Yee update dispatchers — launch CUDA kernels on m_stream.
    virtual void UpdateVoltages(unsigned int startX, unsigned int numX) override;
    virtual void UpdateCurrents(unsigned int startX, unsigned int numX) override;

    int          m_gpu_id;
    cudaStream_t m_stream;
    cudaStream_t m_orig_stream = 0;  // saved by SetStreamForBatch
    bool         m_owns_stream;  // true if we created the stream ourselves

    // GPU-resident field arrays (live on GPU for the entire simulation).
    CudaArray<FDTD_FLOAT> d_volt;
    CudaArray<FDTD_FLOAT> d_curr;

    // Operator coefficients — uploaded once at Init(), never modified.
    CudaArray<FDTD_FLOAT> d_vv;
    CudaArray<FDTD_FLOAT> d_vi;
    CudaArray<FDTD_FLOAT> d_ii;
    CudaArray<FDTD_FLOAT> d_iv;

    // In-memory monitoring (optional — skips file I/O)
    CUDAPortMonitor* m_port_monitor = nullptr;
    unsigned int     m_port_interval = 1;
    CUDANF2FF*       m_nf2ff = nullptr;
    unsigned int     m_nf2ff_interval = 1;
    std::function<void(unsigned int)> m_ts_callback;
    unsigned int     m_ts_callback_interval = 1;
    CUDAEnergyMonitor* m_energy_monitor = nullptr;
};
