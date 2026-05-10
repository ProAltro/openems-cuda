#include "engine_cuda.h"
#include <cstdlib>
#include <iostream>
#include "FDTD/operator.h"
#include "FDTD/extensions/operator_extension.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/extensions/operator_ext_excitation.h"

// CUDA extensions (defined in extensions/)
#include "engine_ext_cuda_pml.h"
#include "engine_ext_cuda_exc.h"
#include "engine_ext_cuda_mur_abc.h"
#include "engine_ext_cuda_lumpedrlc.h"
#include "cuda_port_monitor.h"
#include "cuda_nf2ff.h"
#include "cuda_energy_monitor.h"

using std::cout;
using std::endl;

// ── helper macro ─────────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            throw std::runtime_error(cudaGetErrorString(_e));                   \
        }                                                                       \
    } while (0)

// ── Yee kernel: voltage update ───────────────────────────────────────────────
//
// One thread per (i,j,k) cell.  Updates all three E-field components.
// Read-only arrays (vv, vi, curr) use __ldg() for L1 texture cache.
//
// Boundary handling: the original CPU code uses shift[n] = pos[n], which
// equals 0 at the domain edge and 1 elsewhere — preventing out-of-bounds
// access.  We replicate this with si/sj/sk integer flags.
__global__ void update_voltages_kernel(
    float* __restrict__       volt,
    const float* __restrict__ curr,
    const float* __restrict__ vv,
    const float* __restrict__ vi,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= Nx || j >= Ny || k >= Nz) return;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    // Flat index helper (N-I-J-K layout)
    auto I = [Njk, Nijk, Nz](uint32_t n, uint32_t x, uint32_t y, uint32_t z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    const int si = (i > 0) ? 1 : 0;
    const int sj = (j > 0) ? 1 : 0;
    const int sk = (k > 0) ? 1 : 0;

    // Ex update: curl Hy,Hz around x-edge
    volt[I(0,i,j,k)] = __ldg(&vv[I(0,i,j,k)]) * volt[I(0,i,j,k)]
        + __ldg(&vi[I(0,i,j,k)]) * (
              curr[I(2, i, j,    k   )]
            - curr[I(2, i, j-sj, k   )]
            - curr[I(1, i, j,    k   )]
            + curr[I(1, i, j,    k-sk)]);

    // Ey update: curl Hx,Hz around y-edge
    volt[I(1,i,j,k)] = __ldg(&vv[I(1,i,j,k)]) * volt[I(1,i,j,k)]
        + __ldg(&vi[I(1,i,j,k)]) * (
              curr[I(0, i,    j, k   )]
            - curr[I(0, i,    j, k-sk)]
            - curr[I(2, i,    j, k   )]
            + curr[I(2, i-si, j, k   )]);

    // Ez update: curl Hx,Hy around z-edge
    volt[I(2,i,j,k)] = __ldg(&vv[I(2,i,j,k)]) * volt[I(2,i,j,k)]
        + __ldg(&vi[I(2,i,j,k)]) * (
              curr[I(1, i,    j,    k)]
            - curr[I(1, i-si, j,    k)]
            - curr[I(0, i,    j,    k)]
            + curr[I(0, i,    j-sj, k)]);
}

// ── Yee kernel: current update ───────────────────────────────────────────────
//
// Current update does not touch the last cell in each direction (the original
// code iterates [0..Nx-1) × [0..Ny-1) × [0..Nz-1)).  We guard with
// (i < Nx-1 && j < Ny-1 && k < Nz-1).
__global__ void update_currents_kernel(
    float* __restrict__       curr,
    const float* __restrict__ volt,
    const float* __restrict__ ii,
    const float* __restrict__ iv,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t i = blockIdx.z * blockDim.z + threadIdx.z;
    // current update: [0, Nx-1) x [0, Ny-1) x [0, Nz-1)
    if (i >= Nx - 1 || j >= Ny - 1 || k >= Nz - 1) return;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto I = [Njk, Nijk, Nz](uint32_t n, uint32_t x, uint32_t y, uint32_t z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    // Hx update: curl Ey,Ez around x-face
    curr[I(0,i,j,k)] = __ldg(&ii[I(0,i,j,k)]) * curr[I(0,i,j,k)]
        + __ldg(&iv[I(0,i,j,k)]) * (
              volt[I(2, i, j,   k  )]
            - volt[I(2, i, j+1, k  )]
            - volt[I(1, i, j,   k  )]
            + volt[I(1, i, j,   k+1)]);

    // Hy update: curl Ex,Ez around y-face
    curr[I(1,i,j,k)] = __ldg(&ii[I(1,i,j,k)]) * curr[I(1,i,j,k)]
        + __ldg(&iv[I(1,i,j,k)]) * (
              volt[I(0, i,   j, k  )]
            - volt[I(0, i,   j, k+1)]
            - volt[I(2, i,   j, k  )]
            + volt[I(2, i+1, j, k  )]);

    // Hz update: curl Ex,Ey around z-face
    curr[I(2,i,j,k)] = __ldg(&ii[I(2,i,j,k)]) * curr[I(2,i,j,k)]
        + __ldg(&iv[I(2,i,j,k)]) * (
              volt[I(1, i,   j,   k)]
            - volt[I(1, i+1, j,   k)]
            - volt[I(0, i,   j,   k)]
            + volt[I(0, i,   j+1, k)]);
}

// ── Engine_CUDA implementation ────────────────────────────────────────────────

Engine_CUDA* Engine_CUDA::New(const Operator* op, int gpu_id, cudaStream_t stream)
{
    cout << "Create CUDA FDTD engine (GPU " << gpu_id << ")" << endl;
    Engine_CUDA* e = new Engine_CUDA(op, gpu_id, stream);
    e->Init();
    return e;
}

Engine_CUDA::Engine_CUDA(const Operator* op, int gpu_id, cudaStream_t stream)
    : Engine(op), m_gpu_id(gpu_id), m_stream(stream), m_owns_stream(false)
{
    // BASIC tells Engine_Extension_Dispatcher to call Apply2VoltagesImpl<Engine>()
    // which uses virtual GetVolt()/SetVolt() calls — our overrides copy GPU↔CPU.
    m_type = BASIC;
}

Engine_CUDA::~Engine_CUDA()
{
    Reset();
}

void Engine_CUDA::Init()
{
    CUDA_CHECK(cudaSetDevice(m_gpu_id));

    // Create a dedicated stream if the caller didn't provide one
    if (m_stream == 0) {
        CUDA_CHECK(cudaStreamCreate(&m_stream));
        m_owns_stream = true;
    }

    numTS = 0;

    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];

    // Allocate CPU-side mirror arrays (for DownloadFields and processing probes).
    // volt_ptr and curr_ptr are inherited from Engine; we allocate them here
    // instead of calling Engine::Init() to avoid creating CPU extensions.
    volt_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("volt", numLines);
    curr_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("curr", numLines);

    // Allocate GPU field arrays (initialised to zero by CudaArray::alloc)
    d_volt.alloc(3, Nx, Ny, Nz);
    d_curr.alloc(3, Nx, Ny, Nz);

    // Upload operator coefficients to GPU.
    // Operator_SSE_Compressed stores coefficients in a compressed format and
    // leaves vv_ptr/vi_ptr/ii_ptr/iv_ptr as NULL.  Use the virtual GetVV/GetVI/
    // GetII/GetIV accessors to materialise a dense ArrayNIJK copy, then upload.
    if (Op->vv_ptr && Op->vi_ptr && Op->ii_ptr && Op->iv_ptr) {
        // Fast path: dense arrays already exist (plain Operator or Operator_sse)
        d_vv.alloc(3, Nx, Ny, Nz);  d_vv.upload(*Op->vv_ptr, m_stream);
        d_vi.alloc(3, Nx, Ny, Nz);  d_vi.upload(*Op->vi_ptr, m_stream);
        d_ii.alloc(3, Nx, Ny, Nz);  d_ii.upload(*Op->ii_ptr, m_stream);
        d_iv.alloc(3, Nx, Ny, Nz);  d_iv.upload(*Op->iv_ptr, m_stream);
    } else {
        // Slow path: extract via virtual accessors (handles compressed operators)
        auto build = [&](CudaArray<FDTD_FLOAT>& dst,
                         FDTD_FLOAT (Operator::*getter)(unsigned int, unsigned int, unsigned int, unsigned int) const) {
            ArrayLib::ArrayNIJK<FDTD_FLOAT> tmp("coeff", numLines);
            for (uint32_t n = 0; n < 3; ++n)
                for (uint32_t x = 0; x < Nx; ++x)
                    for (uint32_t y = 0; y < Ny; ++y)
                        for (uint32_t z = 0; z < Nz; ++z)
                            tmp(n, x, y, z) = (Op->*getter)(n, x, y, z);
            dst.alloc(3, Nx, Ny, Nz);
            dst.upload(tmp, m_stream);
        };
        build(d_vv, &Operator::GetVV);
        build(d_vi, &Operator::GetVI);
        build(d_ii, &Operator::GetII);
        build(d_iv, &Operator::GetIV);
    }
    // Build extension chain (CUDA-aware variants where available)
    InitExtensions();
    SortExtensionByPriority();
}

void Engine_CUDA::InitExtensions()
{
    // Walk operator extensions and create matching GPU engine extensions.
    // Known types get CUDA implementations; unknown types fall back to CPU
    // (requiring a field sync each call — safe but slow).
    for (size_t n = 0; n < Op->GetNumberOfExtentions(); ++n)
    {
        Operator_Extension* op_ext = Op->GetExtension(n);

        Engine_Extension* eng_ext = nullptr;

        if (auto* upml = dynamic_cast<Operator_Ext_UPML*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_PML(upml, this);
        }
        else if (auto* exc = dynamic_cast<Operator_Ext_Excitation*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_Exc(exc, this);
        }
        else if (auto* mur = dynamic_cast<Operator_Ext_Mur_ABC*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_Mur_ABC(mur, this);
        }
        else if (auto* rlc = dynamic_cast<Operator_Ext_LumpedRLC*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_LumpedRLC(rlc, this);
        }
        else
        {
            // CPU fallback: use the operator extension's own factory.
            eng_ext = op_ext->CreateEngineExtention();
        }

        if (eng_ext)
        {
            eng_ext->SetEngine(this);
            m_Eng_exts.push_back(eng_ext);
        }
    }
}

void Engine_CUDA::SetPortMonitor(CUDAPortMonitor* mon, unsigned int record_interval)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    m_port_monitors.clear();
    if (mon)
        m_port_monitors.push_back(mon);
    m_port_interval = std::max(1u, record_interval);
}

void Engine_CUDA::AddPortMonitor(CUDAPortMonitor* mon, unsigned int record_interval)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    if (mon)
        m_port_monitors.push_back(mon);
    m_port_interval = std::max(1u, record_interval);
}

void Engine_CUDA::ClearPortMonitors()
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    m_port_monitors.clear();
}

void Engine_CUDA::BuildFusedPortMonitor(size_t expected_steps)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    if (expected_steps == 0 || m_port_monitors.empty()) return;
    m_fused_port_mon = new FusedMultiPortMonitor(this, m_port_monitors, expected_steps);
}

void Engine_CUDA::SetNF2FF(CUDANF2FF* nf2ff, unsigned int interval)
{
    m_nf2ff = nf2ff;
    m_nf2ff_interval = std::max(1u, interval);
}

void Engine_CUDA::SetTimestepCallback(std::function<void(unsigned int)> cb, unsigned int interval)
{
    m_ts_callback = std::move(cb);
    m_ts_callback_interval = std::max(1u, interval);
}

void Engine_CUDA::SetEnergyMonitor(CUDAEnergyMonitor* mon)
{
    m_energy_monitor = mon;
}

void Engine_CUDA::SetStreamForBatch(cudaStream_t stream)
{
    m_orig_stream = m_stream;
    m_stream = stream;
    for (auto* ext : m_Eng_exts)
    {
        if (auto* pml = dynamic_cast<Engine_Ext_CUDA_PML*>(ext))
            pml->SetStream(stream);
        else if (auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(ext))
            exc->SetStream(stream);
        else if (auto* mur = dynamic_cast<Engine_Ext_CUDA_Mur_ABC*>(ext))
            mur->SetStream(stream);
        else if (auto* rlc = dynamic_cast<Engine_Ext_CUDA_LumpedRLC*>(ext))
            rlc->SetStream(stream);
    }
    for (auto* pm : m_port_monitors) pm->SetStream(stream);
    if (m_fused_port_mon) m_fused_port_mon->SetStream(stream);
    if (m_nf2ff)        m_nf2ff->SetStream(stream);
    if (m_energy_monitor) m_energy_monitor->SetStream(stream);
}

void Engine_CUDA::RestoreStream()
{
    if (m_orig_stream == 0) return;
    m_stream = m_orig_stream;
    m_orig_stream = 0;
    for (auto* ext : m_Eng_exts)
    {
        if (auto* pml = dynamic_cast<Engine_Ext_CUDA_PML*>(ext))
            pml->SetStream(m_stream);
        else if (auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(ext))
            exc->SetStream(m_stream);
        else if (auto* mur = dynamic_cast<Engine_Ext_CUDA_Mur_ABC*>(ext))
            mur->SetStream(m_stream);
        else if (auto* rlc = dynamic_cast<Engine_Ext_CUDA_LumpedRLC*>(ext))
            rlc->SetStream(m_stream);
    }
    for (auto* pm : m_port_monitors) pm->SetStream(m_stream);
    if (m_fused_port_mon) m_fused_port_mon->SetStream(m_stream);
    if (m_nf2ff)        m_nf2ff->SetStream(m_stream);
    if (m_energy_monitor) m_energy_monitor->SetStream(m_stream);
}

void Engine_CUDA::Reset()
{
    if (m_gpu_id >= 0) cudaSetDevice(m_gpu_id);

    delete m_fused_port_mon;
    m_fused_port_mon = nullptr;

    d_volt.free();
    d_curr.free();
    d_vv.free(); d_vi.free();
    d_ii.free(); d_iv.free();

    if (m_owns_stream && m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = 0;
        m_owns_stream = false;
    }

    ClearExtensions();
}

// ── Yee update dispatchers ────────────────────────────────────────────────────

void Engine_CUDA::UpdateVoltages(unsigned int /*startX*/, unsigned int /*numX*/)
{
    // Launch over the full grid; the kernel handles boundary guards internally.
    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];
    // N-I-J-K layout has K contiguous, so map threadIdx.x to k for coalesced
    // warp loads/stores.  The previous x->i mapping forced warp lanes to stride
    // by Ny*Nz floats through memory.
    dim3 block(32, 4, 2);
    dim3 grid((Nz + block.x - 1) / block.x,
              (Ny + block.y - 1) / block.y,
              (Nx + block.z - 1) / block.z);

    update_voltages_kernel<<<grid, block, 0, m_stream>>>(
        d_volt.data(), d_curr.data(),
        d_vv.data(),   d_vi.data(),
        Nx, Ny, Nz);
}

void Engine_CUDA::UpdateCurrents(unsigned int /*startX*/, unsigned int /*numX*/)
{
    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];
    dim3 block(32, 4, 2);
    dim3 grid((Nz + block.x - 1) / block.x,
              (Ny + block.y - 1) / block.y,
              (Nx + block.z - 1) / block.z);

    update_currents_kernel<<<grid, block, 0, m_stream>>>(
        d_curr.data(), d_volt.data(),
        d_ii.data(),   d_iv.data(),
        Nx, Ny, Nz);
}

// ── Main time-stepping loop ───────────────────────────────────────────────────
//
// Mirrors Engine::IterateTS but keeps everything async on m_stream.
// The caller must cudaStreamSynchronize if it needs to read results.
bool Engine_CUDA::IterateTS(unsigned int iterTS)
{
    cudaSetDevice(m_gpu_id);
    for (unsigned int iter = 0; iter < iterTS; ++iter)
    {
        DoPreVoltageUpdates();
        UpdateVoltages(0, numLines[0]);
        DoPostVoltageUpdates();
        // Sync before CPU extensions (e.g. MUR) call GetVolt()/SetVolt().
        // DoPostVoltageUpdates() may also queue GPU work on m_stream — sync covers that too.
        cudaStreamSynchronize(m_stream);
        Apply2Voltages();

        DoPreCurrentUpdates();
        UpdateCurrents(0, numLines[0] - 1);
        DoPostCurrentUpdates();
        cudaStreamSynchronize(m_stream);
        Apply2Current();

        ++numTS;

        // In-memory monitoring (no file I/O) — fused path if available.
        if (numTS % m_port_interval == 0) {
            if (m_fused_port_mon) {
                m_fused_port_mon->Record(numTS);
            } else {
                for (auto* pm : m_port_monitors)
                    pm->Record(numTS);
            }
        }

        if (m_nf2ff && (numTS % m_nf2ff_interval == 0))
            m_nf2ff->AccumulateFields(numTS);

        if (m_ts_callback && (numTS % m_ts_callback_interval == 0))
            m_ts_callback(numTS);
    }
    return true;
}

bool Engine_CUDA::IterateTS_Async(unsigned int iterTS)
{
    cudaSetDevice(m_gpu_id);

    // Optional per-stage timing. Set ENGINE_CUDA_PROFILE=1 to enable.
    // Records cudaEvents around each kernel category and accumulates the
    // elapsed time. Adds a few µs of latency per timestep for the events
    // themselves — fine for diagnostic runs.
    const bool prof = std::getenv("ENGINE_CUDA_PROFILE") != nullptr;
    cudaEvent_t e0=nullptr, e1=nullptr, e2=nullptr, e3=nullptr,
                e4=nullptr, e5=nullptr, e6=nullptr;
    float t_v_update=0, t_v_ext=0, t_c_update=0, t_c_ext=0,
          t_port=0, t_nf=0, t_em=0;
    if (prof)
    {
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5);
        cudaEventCreate(&e6);
    }
    auto add = [&](float& acc, cudaEvent_t a, cudaEvent_t b) {
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        acc += ms;
    };

    for (unsigned int iter = 0; iter < iterTS; ++iter)
    {
        if (prof) cudaEventRecord(e0, m_stream);
        DoPreVoltageUpdates();
        UpdateVoltages(0, numLines[0]);
        DoPostVoltageUpdates();
        if (prof) cudaEventRecord(e1, m_stream);
        Apply2Voltages();
        if (prof) cudaEventRecord(e2, m_stream);

        DoPreCurrentUpdates();
        UpdateCurrents(0, numLines[0] - 1);
        DoPostCurrentUpdates();
        if (prof) cudaEventRecord(e3, m_stream);
        Apply2Current();
        if (prof) cudaEventRecord(e4, m_stream);

        ++numTS;

        if (numTS % m_port_interval == 0) {
            if (m_fused_port_mon) {
                m_fused_port_mon->Record(numTS);
            } else {
                for (auto* pm : m_port_monitors)
                    pm->Record(numTS);
            }
        }
        if (prof) cudaEventRecord(e5, m_stream);

        if (m_nf2ff && (numTS % m_nf2ff_interval == 0))
            m_nf2ff->AccumulateFields(numTS);
        if (prof) cudaEventRecord(e6, m_stream);

        if (m_ts_callback && (numTS % m_ts_callback_interval == 0))
            m_ts_callback(numTS);

        bool converged = false;
        if (m_energy_monitor && m_energy_monitor->CheckConvergence(numTS))
            converged = true;

        if (prof) {
            // CheckConvergence already syncs the stream internally, so
            // the events are guaranteed valid by here. Synchronize the
            // last event explicitly for the no-energy-monitor case.
            if (!m_energy_monitor) cudaEventSynchronize(e6);
            add(t_v_update, e0, e1);
            add(t_v_ext,    e1, e2);
            add(t_c_update, e2, e3);
            add(t_c_ext,    e3, e4);
            add(t_port,     e4, e5);
            add(t_nf,       e5, e6);
        }

        if (converged) break;
    }

    if (prof)
    {
        std::cout << "[Engine_CUDA] " << numTS << " timesteps:"
                  << "  V_update="    << t_v_update << " ms"
                  << "  V_ext="       << t_v_ext    << " ms"
                  << "  C_update="    << t_c_update << " ms"
                  << "  C_ext="       << t_c_ext    << " ms"
                  << "  port="        << t_port     << " ms"
                  << "  nf2ff_acc="   << t_nf       << " ms\n";
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5);
        cudaEventDestroy(e6);
    }

    return true;
}

// ── Field download ────────────────────────────────────────────────────────────

void Engine_CUDA::DownloadFields()
{
    // Ensure CPU arrays exist (they do — inherited from Engine::Init via volt_ptr)
    if (!volt_ptr || !curr_ptr) return;
    cudaSetDevice(m_gpu_id);
    d_volt.download(*volt_ptr, m_stream);
    d_curr.download(*curr_ptr, m_stream);
    cudaStreamSynchronize(m_stream);
}

// ── Single-element field accessors ───────────────────────────────────────────
// These do synchronous per-element GPU↔CPU transfers.
// Used by processing probes and CPU-fallback extensions — infrequent.

FDTD_FLOAT Engine_CUDA::GetVolt(unsigned int n, unsigned int x,
                                 unsigned int y, unsigned int z) const
{
    if (m_field_cache && volt_ptr) {
        return (*volt_ptr)(n, x, y, z);
    }
    FDTD_FLOAT v;
    size_t flat = d_volt.idx(n, x, y, z);
    cudaMemcpy(&v, d_volt.data() + flat, sizeof(FDTD_FLOAT),
               cudaMemcpyDeviceToHost);
    return v;
}

void Engine_CUDA::SetVolt(unsigned int n, unsigned int x,
                           unsigned int y, unsigned int z, FDTD_FLOAT value)
{
    size_t flat = d_volt.idx(n, x, y, z);
    cudaMemcpy(d_volt.data() + flat, &value, sizeof(FDTD_FLOAT),
               cudaMemcpyHostToDevice);
}

FDTD_FLOAT Engine_CUDA::GetCurr(unsigned int n, unsigned int x,
                                 unsigned int y, unsigned int z) const
{
    if (m_field_cache && curr_ptr) {
        return (*curr_ptr)(n, x, y, z);
    }
    FDTD_FLOAT v;
    size_t flat = d_curr.idx(n, x, y, z);
    cudaMemcpy(&v, d_curr.data() + flat, sizeof(FDTD_FLOAT),
               cudaMemcpyDeviceToHost);
    return v;
}

void Engine_CUDA::SetCurr(unsigned int n, unsigned int x,
                           unsigned int y, unsigned int z, FDTD_FLOAT value)
{
    size_t flat = d_curr.idx(n, x, y, z);
    cudaMemcpy(d_curr.data() + flat, &value, sizeof(FDTD_FLOAT),
               cudaMemcpyHostToDevice);
}

FDTD_FLOAT Engine_CUDA::GetVolt(unsigned int n, const unsigned int pos[3]) const
{
    return GetVolt(n, pos[0], pos[1], pos[2]);
}
void Engine_CUDA::SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v)
{
    SetVolt(n, pos[0], pos[1], pos[2], v);
}
FDTD_FLOAT Engine_CUDA::GetCurr(unsigned int n, const unsigned int pos[3]) const
{
    return GetCurr(n, pos[0], pos[1], pos[2]);
}
void Engine_CUDA::SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v)
{
    SetCurr(n, pos[0], pos[1], pos[2], v);
}
