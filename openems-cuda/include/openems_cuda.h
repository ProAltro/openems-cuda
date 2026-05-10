#pragma once

#include <string>
#include <vector>
#include <complex>
#include <cuda_runtime.h>

class openEMS;
class Engine_CUDA;
class CUDAPortMonitor;
class CUDANF2FF;
class CUDAEnergyMonitor;

// openEMS_CUDA: thin driver that replaces the default CPU engine with
// Engine_CUDA after the normal openEMS setup runs.
//
// Usage (C++):
//   openEMS_CUDA sim(gpu_id=0);
//   sim.setup("/path/to/sim.xml");
//   sim.run();
//
// Usage (Python via CUDABatch / CUDASimulation):
//   batch = CUDABatch(device='cuda:0')
//   batch.add('sim.xml')
//   results = batch.run()
class openEMS_CUDA
{
public:
    explicit openEMS_CUDA(int gpu_id = 0);
    ~openEMS_CUDA();

    // Parse XML + build operator + inject CUDA engine.
    bool setup(const std::string& xml_file);

    // Run the full time-stepping loop (synchronous).
    void run();

    // In-memory run: no file I/O.
    // Records port voltage/current on GPU and returns time series.
    // port_start/stop: integer cell indices.
    // port_dir: 0=x, 1=y, 2=z.
    // Returns true on success.
    bool run_mem(const unsigned int port_start[3],
                 const unsigned int port_stop[3],
                 unsigned int port_dir,
                 unsigned int record_interval = 1);

    // Auto-detect port geometry from the processing array and run in-memory.
    // Finds the voltage/current probes named port_ut_{port_nr} and
    // port_it_{port_nr}, extracts snapped start/stop/weights, and calls run_mem.
    bool run_mem_auto(unsigned int port_nr, unsigned int record_interval = 1);

    // ── PyTorch-style async pipeline (prepare → execute_async → finalize) ──
    //
    // These three methods split run_mem_auto() into non-blocking phases so
    // multiple simulations can execute concurrently on different CUDA streams.
    //
    //   sim.prepare_mem_auto(port_nr, interval);   // CPU-only setup
    //   sim.execute_async();                        // non-blocking launch
    //   // ... do other work / launch other sims ...
    //   auto res = sim.finalize_mem();              // sync + download
    //
    // prepare_mem_auto  : auto-detect port, create monitor, InitAll, PreProcess.
    // execute_async     : launch IterateTS_Async(NrTS) on the engine stream.
    // finalize_mem      : stream sync, fetch V/I, detach monitor.

    bool prepare_mem_auto(unsigned int port_nr, unsigned int record_interval = 1);
    bool execute_async();

    struct MemSimResult
    {
        std::vector<float> voltage;
        std::vector<float> current;
        float dt;
        unsigned int nsteps;
        std::string label;
    };
    MemSimResult finalize_mem();

    // Get port time series after run_mem() / run_mem_auto().
    std::vector<float> get_port_voltage() const;
    std::vector<float> get_port_current() const;

    // Run NF2FF: in-memory near-to-far-field transformation.
    // box_start/stop: integer cell indices defining the NF2FF surface box.
    // freq: target frequencies (Hz).
    // theta_deg, phi_deg: observation angles (degrees).
    // Returns true on success.
    bool run_nf2ff(const unsigned int box_start[3],
                   const unsigned int box_stop[3],
                   const std::vector<float>& freq,
                   const std::vector<float>& theta_deg,
                   const std::vector<float>& phi_deg);

    // Get NF2FF results after run_nf2ff().
    // Flat index: freq * n_theta * n_phi + theta * n_phi + phi
    const std::vector<std::complex<double>>& get_nf2ff_E_theta() const;
    const std::vector<std::complex<double>>& get_nf2ff_E_phi() const;
    const std::vector<double>& get_nf2ff_P_rad() const;
    const std::vector<double>& get_nf2ff_rad_power() const;
    const std::vector<double>& get_nf2ff_max_dir() const;

    // Max timesteps (read from XML via openEMS::NrTS after setup).
    unsigned int get_nsteps() const;

    // Access the underlying Engine_CUDA for field extraction.
    Engine_CUDA* engine() const { return m_engine; }

    // Timestep (seconds).
    float get_timestep() const;

private:
    int          m_gpu_id;
    openEMS*     m_fdtd   = nullptr;   // openEMS_accessor subclass
    Engine_CUDA* m_engine = nullptr;   // owned by m_fdtd
    CUDAPortMonitor* m_port_monitor = nullptr;
    CUDANF2FF*       m_nf2ff = nullptr;
    CUDAEnergyMonitor* m_energy_monitor = nullptr;

    // Replace the CPU engine in m_fdtd with Engine_CUDA and update all
    // Engine_Interface_FDTD objects in the processing chain.
    bool inject_cuda_engine();
};
