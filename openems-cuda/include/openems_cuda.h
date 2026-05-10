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
// Multi-port batch usage (C++):
//   openEMS_CUDA sim(gpu_id=0);
//   sim.setup("/path/to/sim.xml");
//   sim.prepare_mem_multiport({1, 2, 3});  // ports 1, 2, 3
//   sim.set_nf2ff_auto(freq, theta, phi);  // auto-detect nf2ff box
//   sim.execute_async();
//   auto res = sim.finalize_mem_multiport();  // returns all port V/I + nf2ff
class openEMS_CUDA
{
public:
    explicit openEMS_CUDA(int gpu_id = 0);
    ~openEMS_CUDA();

    // Parse XML + build operator + inject CUDA engine.
    bool setup(const std::string& xml_file);

    // Run the full time-stepping loop (synchronous).
    void run();

    // ── Legacy single-port in-memory API ──────────────────────────────────

    // In-memory run: no file I/O.  Records ONE port's voltage/current.
    bool run_mem(const unsigned int port_start[3],
                 const unsigned int port_stop[3],
                 unsigned int port_dir,
                 unsigned int record_interval = 1);

    // Auto-detect ONE port from processing array and run in-memory.
    bool run_mem_auto(unsigned int port_nr, unsigned int record_interval = 1);

    // ── Legacy async (prepare → execute → finalize) for ONE port ─────────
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

    std::vector<float> get_port_voltage() const;
    std::vector<float> get_port_current() const;

    // ── Multi-port + NF2FF async API ─────────────────────────────────────

    // Auto-detect multiple ports and create monitors for each.
    bool prepare_mem_multiport(const std::vector<unsigned int>& port_nrs,
                                unsigned int record_interval = 1);

    // Auto-detect NF2FF box from the processing array and attach to engine.
    bool set_nf2ff_auto(const std::vector<float>& freq,
                        const std::vector<float>& theta_deg,
                        const std::vector<float>& phi_deg);

    // Extended result: multi-port V/I + optional NF2FF results.
    struct MultiPortMemResult
    {
        std::vector<std::vector<float>> port_voltages;
        std::vector<std::vector<float>> port_currents;
        std::vector<unsigned int>       port_numbers;
        float dt;
        unsigned int nsteps;
        std::string label;

        std::vector<std::complex<double>> nf2ff_E_theta;
        std::vector<std::complex<double>> nf2ff_E_phi;
        std::vector<double> nf2ff_P_rad;
        std::vector<double> nf2ff_rad_power;
        std::vector<double> nf2ff_max_dir;
        size_t nf2ff_n_theta = 0;
        size_t nf2ff_n_phi   = 0;
        size_t nf2ff_n_freq  = 0;
    };

    // Finalize multi-port in-memory recording.
    MultiPortMemResult finalize_mem_multiport();

    // Run the simulation with file-I/O processing (writes probe/nf2ff files).
    bool run_with_processing();

    // Get NF2FF results (per-component accessors, for use after finalize).
    const std::vector<std::complex<double>>& get_nf2ff_E_theta() const;
    const std::vector<std::complex<double>>& get_nf2ff_E_phi() const;
    const std::vector<double>& get_nf2ff_P_rad() const;
    const std::vector<double>& get_nf2ff_rad_power() const;
    const std::vector<double>& get_nf2ff_max_dir() const;

    // ── Standalone NF2FF (runs the simulation itself) ────────────────────
    bool run_nf2ff(const unsigned int box_start[3],
                   const unsigned int box_stop[3],
                   const std::vector<float>& freq,
                   const std::vector<float>& theta_deg,
                   const std::vector<float>& phi_deg);

    // Max timesteps (read from XML via openEMS::NrTS after setup).
    unsigned int get_nsteps() const;

    // Access the underlying Engine_CUDA for field extraction.
    Engine_CUDA* engine() const { return m_engine; }

    // Timestep (seconds).
    float get_timestep() const;

    // Actual timesteps executed after run().
    unsigned int get_actual_nsteps() const { return m_actual_nsteps; }

private:
    int          m_gpu_id;
    openEMS*     m_fdtd   = nullptr;   // openEMS_accessor subclass
    Engine_CUDA* m_engine = nullptr;   // owned by m_fdtd

    // Single-port monitor (used by legacy API)
    CUDAPortMonitor* m_port_monitor = nullptr;

    // Multi-port monitors (used by prepare_mem_multiport)
    std::vector<CUDAPortMonitor*> m_port_monitors;
    std::vector<unsigned int>     m_monitored_port_numbers;

    CUDANF2FF*       m_nf2ff = nullptr;
    CUDAEnergyMonitor* m_energy_monitor = nullptr;

    // Actual timesteps executed during the last run.
    unsigned int m_actual_nsteps = 0;

    // Internal helpers
    bool inject_cuda_engine();

    // Find a voltage probe in the processing array by port number.
    // Returns the snapped start/stop cell indices and probe weights.
    struct PortProbeInfo {
        bool found = false;
        unsigned int start[3]{};
        unsigned int stop[3]{};
        int port_dir = -1;
        float volt_weight = -1.0f;
        float curr_weight = 1.0f;
        unsigned int curr_start[3]{};
        unsigned int curr_stop[3]{};
        bool has_curr_geometry = false;
    };
    PortProbeInfo find_port_probes(unsigned int port_nr) const;

    // Detect nf2ff box extent from the nf2ff dump coordinates in
    // the processing array.  Returns true if found.
    bool find_nf2ff_box(unsigned int box_start[3],
                        unsigned int box_stop[3]) const;

    // Helper to get grid lines from the operator.
    // Fills line_buf[d][i] with the i-th mesh line coordinate for direction d,
    // and n_out[d] with the number of lines.
    // line_buf must hold at least 3 * 128 floats.
    void get_grid_lines(float line_buf[3][128],
                        unsigned int n_out[3]) const;
};
