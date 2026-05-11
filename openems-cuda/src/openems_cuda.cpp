#include "openems_cuda.h"
#include "engine_cuda.h"
#include "cuda_port_monitor.h"
#include "cuda_nf2ff.h"
#include "cuda_energy_monitor.h"

#include "openems.h"
#include "FDTD/engine.h"
#include "FDTD/operator.h"
#include "FDTD/engine_interface_fdtd.h"
#include "Common/processing.h"
#include "Common/processfields.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <sys/time.h>

// Subclass of openEMS to access its protected members.
class openEMS_accessor : public openEMS
{
public:
    using openEMS::FDTD_Eng;
    using openEMS::FDTD_Op;
    using openEMS::PA;
    using openEMS::NrTS;
    using openEMS::endCrit;
};

namespace {
constexpr unsigned int kEnergyCheckInterval = 100;

unsigned int conservative_min_stop_ts(openEMS* fdtd)
{
    auto* acc = static_cast<openEMS_accessor*>(fdtd);
    if (!acc || !acc->FDTD_Op || !acc->FDTD_Op->GetExcitationSignal())
        return 0;

    unsigned int excite_len = acc->FDTD_Op->GetExcitationSignal()->GetLength();
    if (excite_len == 0)
        return 0;

    return std::min(excite_len + kEnergyCheckInterval, acc->NrTS);
}

CUDAEnergyMonitor* make_energy_monitor(Engine_CUDA* engine, openEMS* fdtd)
{
    auto* acc = static_cast<openEMS_accessor*>(fdtd);
    if (!acc || acc->endCrit <= 0.0)
        return nullptr;

    float threshold_db = 10.0f * std::log10((float)acc->endCrit);
    auto* monitor = new CUDAEnergyMonitor(engine, threshold_db, kEnergyCheckInterval);
    monitor->SetMinStopTimestep(conservative_min_stop_ts(fdtd));
    return monitor;
}
}

// ── openEMS_CUDA ──────────────────────────────────────────────────────────────

openEMS_CUDA::openEMS_CUDA(int gpu_id)
    : m_gpu_id(gpu_id)
{
}

openEMS_CUDA::~openEMS_CUDA()
{
    delete m_energy_monitor;
    delete m_nf2ff;
    delete m_port_monitor;
    for (auto* pm : m_port_monitors)
        delete pm;
    m_port_monitors.clear();
    delete m_fdtd;
}

bool openEMS_CUDA::setup(const std::string& xml_file)
{
    m_fdtd = new openEMS_accessor();

    if (!m_fdtd->ParseFDTDSetup(xml_file)) {
        std::cerr << "openEMS_CUDA::setup -- ParseFDTDSetup failed\n";
        return false;
    }

    int err = m_fdtd->SetupFDTD();
    if (err != 0) {
        std::cerr << "openEMS_CUDA::setup -- SetupFDTD failed (code " << err << ")\n";
        return false;
    }

    return inject_cuda_engine();
}

bool openEMS_CUDA::inject_cuda_engine()
{
    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);

    Operator* op = acc->FDTD_Op;
    if (!op) {
        std::cerr << "openEMS_CUDA: no operator after SetupFDTD\n";
        return false;
    }

    delete acc->FDTD_Eng;
    acc->FDTD_Eng = nullptr;

    m_engine = Engine_CUDA::New(op, m_gpu_id);

    op->SetEngine(m_engine);

    if (acc->PA) {
        for (size_t i = 0; i < acc->PA->GetNumberOfProcessings(); ++i) {
            Processing* proc = acc->PA->GetProcessing(i);
            if (!proc) continue;
            Engine_Interface_Base* iface = proc->GetEngineInterface();
            if (!iface) continue;
            auto* fdtd_if = dynamic_cast<Engine_Interface_FDTD*>(iface);
            if (fdtd_if) {
                fdtd_if->Engine_Interface_FDTD::SetFDTDEngine(m_engine);
            }
        }
    }

    acc->FDTD_Eng = m_engine;
    return true;
}

void openEMS_CUDA::run()
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::run called before setup");

    auto* acc  = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;
    unsigned int NrTS   = acc->NrTS;

    // Set up energy monitor for early stopping
    delete m_energy_monitor;
    m_energy_monitor = make_energy_monitor(m_engine, m_fdtd);
    m_engine->SetEnergyMonitor(m_energy_monitor);

    pa->InitAll();
    pa->PreProcess();

    int step = pa->Process();
    if (step <= 0 || step > (int)NrTS) step = (int)NrTS;

    timeval t0, t1;
    gettimeofday(&t0, nullptr);
    timeval tprev = t0;

    while (m_engine->GetNumberOfTimesteps() < NrTS)
    {
        unsigned int remaining = NrTS - m_engine->GetNumberOfTimesteps();
        unsigned int do_steps  = (unsigned int)std::min((unsigned int)step, remaining);
        m_engine->IterateTS(do_steps);

        step = pa->Process();
        unsigned int currTS = m_engine->GetNumberOfTimesteps();
        if (step <= 0 || step > (int)(NrTS - currTS))
            step = (int)(NrTS - currTS);

        // Early stopping via energy monitor
        if (m_energy_monitor && m_energy_monitor->CheckConvergence(currTS))
        {
            if (currTS < NrTS) {
                m_engine->SetNumberOfTimesteps(currTS);
                std::cout << "  Early stop at timestep " << currTS
                          << " (energy ratio " << (m_energy_monitor->GetLastEnergy()
                                                     / m_energy_monitor->GetPeakEnergy())
                          << " < " << m_energy_monitor->GetThreshold() << ")\n";
            }
            break;
        }

        gettimeofday(&t1, nullptr);
        double dt = (t1.tv_sec - tprev.tv_sec) + (t1.tv_usec - tprev.tv_usec) * 1e-6;
        if (dt > 4.0)
        {
            double t_run = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
            double speed = acc->FDTD_Op->GetNumberCells() * (double)currTS / t_run;
            std::cout << "  Timestep: " << currTS << " / " << NrTS
                      << "  Speed: " << speed * 1e-6 << " MCells/s\n";
            tprev = t1;
        }
    }

    pa->PostProcess();

    // Detach but keep alive for reporting nsteps
    m_engine->SetEnergyMonitor(nullptr);

    m_actual_nsteps = m_engine->GetNumberOfTimesteps();

    gettimeofday(&t1, nullptr);
    double t_total = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
    double ncells  = acc->FDTD_Op->GetNumberCells();
    unsigned int final_ts = m_engine->GetNumberOfTimesteps();
    std::cout << "Time for " << final_ts
              << " iterations with " << (unsigned int)ncells
              << " cells : " << t_total << " sec\n";
    std::cout << "Speed: " << ncells * final_ts / t_total * 1e-6
              << " MCells/s\n";
}

unsigned int openEMS_CUDA::get_nsteps() const
{
    if (!m_fdtd) return 0;
    return static_cast<openEMS_accessor*>(m_fdtd)->NrTS;
}

float openEMS_CUDA::get_timestep() const
{
    if (!m_fdtd) return 0.0f;
    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    return (float)(acc->FDTD_Op->GetTimestep());
}

// ── Grid lines helper ────────────────────────────────────────────────────────

void openEMS_CUDA::get_grid_lines(float line_buf[3][128],
                                   unsigned int n_out[3]) const
{
    if (!m_fdtd) return;
    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    Operator* op = acc->FDTD_Op;
    float delta = op->GetGridDelta();

    for (int d = 0; d < 3; ++d) {
        // GetNumberOfLines returns number of cells.
        // GetDiscLine has (cells + 1) entries (grid line positions).
        unsigned int n_cells = op->GetNumberOfLines(d);
        unsigned int n_lines = n_cells + 1;
        if (n_lines > 128) n_lines = 128;
        n_out[d] = n_lines;
        for (unsigned int i = 0; i < n_lines; ++i)
            line_buf[d][i] = op->GetDiscLine(d, i) * delta;
    }
}

// ── Port probe finder ────────────────────────────────────────────────────────

openEMS_CUDA::PortProbeInfo openEMS_CUDA::find_port_probes(unsigned int port_nr) const
{
    PortProbeInfo info;
    if (!m_fdtd) return info;
    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;
    if (!pa) return info;

    std::string volt_name = "port_ut_" + std::to_string(port_nr);
    std::string curr_name = "port_it_" + std::to_string(port_nr);

    Processing* volt_proc = nullptr;
    Processing* curr_proc = nullptr;

    for (size_t i = 0; i < pa->GetNumberOfProcessings(); ++i) {
        Processing* proc = pa->GetProcessing(i);
        if (!proc) continue;
        std::string name = proc->GetName();
        if (name == volt_name)
            volt_proc = proc;
        else if (name == curr_name)
            curr_proc = proc;
    }

    if (!volt_proc) {
        std::cerr << "openEMS_CUDA: voltage probe '" << volt_name << "' not found\n";
        return info;
    }

    volt_proc->GetStartStop(info.start, info.stop);

    int port_dir = -1;
    for (int d = 0; d < 3; ++d) {
        if (info.start[d] != info.stop[d]) {
            if (port_dir >= 0) return info;  // non-1D box
            port_dir = d;
        }
    }
    if (port_dir < 0) return info;

    info.port_dir = port_dir;
    info.volt_weight = (float)volt_proc->GetWeight();
    info.curr_weight = curr_proc ? (float)curr_proc->GetWeight() : 1.0f;

    if (curr_proc) {
        curr_proc->GetStartStop(info.curr_start, info.curr_stop);
        info.has_curr_geometry = true;
    }

    info.found = true;
    return info;
}

// ── NF2FF box finder ─────────────────────────────────────────────────────────

bool openEMS_CUDA::find_nf2ff_box(unsigned int box_start[3],
                                   unsigned int box_stop[3]) const
{
    if (!m_fdtd) return false;
    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;
    if (!pa) return false;

    // Look for dumps named "nf2ff_E_*" and take the union of their boxes
    bool found_any = false;
    for (int d = 0; d < 3; ++d) {
        box_start[d] = (unsigned int)-1;
        box_stop[d]  = 0;
    }

    for (size_t i = 0; i < pa->GetNumberOfProcessings(); ++i) {
        Processing* proc = pa->GetProcessing(i);
        if (!proc) continue;
        std::string name = proc->GetName();
        // Names are like "nf2ff_E_0", "nf2ff_E_1", ..., "nf2ff_H_0", ...
        if (name.find("nf2ff_") != 0) continue;
        // Skip H files (E and H share the same box; E is enough)
        if (name.find("_E_") == std::string::npos) continue;

        unsigned int s[3], e[3];
        proc->GetStartStop(s, e);
        for (int d = 0; d < 3; ++d) {
            if (s[d] < box_start[d]) box_start[d] = s[d];
            if (e[d] > box_stop[d])  box_stop[d]  = e[d];
        }
        found_any = true;
    }

    return found_any;
}

// ── Legacy single-port run_mem ────────────────────────────────────────────────

bool openEMS_CUDA::run_mem(const unsigned int port_start[3],
                            const unsigned int port_stop[3],
                            unsigned int port_dir,
                            unsigned int record_interval)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::run_mem called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    unsigned int NrTS = acc->NrTS;

    std::cout << "Running FDTD engine (CUDA, in-memory)...\n"; std::cout.flush();

    ProcessingArray* pa = acc->PA;
    pa->InitAll();
    pa->PreProcess();

    delete m_port_monitor;
    m_port_monitor = new CUDAPortMonitor(m_engine, port_start, port_stop, port_dir,
                                           -1.0f, 1.0f);
    m_engine->SetPortMonitor(m_port_monitor, record_interval);

    timeval t0, t1;
    gettimeofday(&t0, nullptr);

    m_engine->IterateTS(NrTS);
    cudaStreamSynchronize(m_engine->GetStream());

    gettimeofday(&t1, nullptr);
    double t_total = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
    double ncells  = acc->FDTD_Op->GetNumberCells();

    m_engine->SetPortMonitor(nullptr, 1);
    return true;
}

// ── Legacy single-port auto API ──────────────────────────────────────────────

bool openEMS_CUDA::run_mem_auto(unsigned int port_nr, unsigned int record_interval)
{
    if (!prepare_mem_auto(port_nr, record_interval))
        return false;
    if (!execute_async())
        return false;
    finalize_mem();
    return true;
}

bool openEMS_CUDA::prepare_mem_auto(unsigned int port_nr, unsigned int record_interval)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::prepare_mem_auto called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;

    auto probe = find_port_probes(port_nr);
    if (!probe.found) return false;

    delete m_port_monitor;
    m_port_monitor = nullptr;

    if (probe.has_curr_geometry) {
        m_port_monitor = new CUDAPortMonitor(m_engine, probe.start, probe.stop,
                                              (unsigned int)probe.port_dir,
                                              probe.volt_weight, probe.curr_weight,
                                              probe.curr_start, probe.curr_stop);
    } else {
        m_port_monitor = new CUDAPortMonitor(m_engine, probe.start, probe.stop,
                                              (unsigned int)probe.port_dir,
                                              probe.volt_weight, probe.curr_weight);
    }
    m_engine->SetPortMonitor(m_port_monitor, record_interval);

    delete m_energy_monitor;
    m_energy_monitor = make_energy_monitor(m_engine, m_fdtd);
    m_engine->SetEnergyMonitor(m_energy_monitor);

    pa->InitAll();
    pa->PreProcess();
    return true;
}

bool openEMS_CUDA::execute_async()
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::execute_async called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    unsigned int NrTS = acc->NrTS;
    m_engine->IterateTS_Async(NrTS);
    return true;
}

openEMS_CUDA::MemSimResult openEMS_CUDA::finalize_mem()
{
    if (!m_engine)
        throw std::runtime_error("openEMS_CUDA::finalize_mem called before setup");

    cudaStreamSynchronize(m_engine->GetStream());

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    unsigned int nsteps = m_engine->GetNumberOfTimesteps();

    MemSimResult res;
    res.dt     = get_timestep();
    res.nsteps = nsteps;

    if (m_port_monitor) {
        auto [v, c] = m_port_monitor->FetchTimeSeries();
        res.voltage = std::move(v);
        res.current = std::move(c);
    }

    m_engine->SetPortMonitor(nullptr, 1);
    m_engine->SetEnergyMonitor(nullptr);
    delete m_energy_monitor;
    m_energy_monitor = nullptr;
    return res;
}

std::vector<float> openEMS_CUDA::get_port_voltage() const
{
    if (!m_port_monitor) return {};
    auto [v, c] = const_cast<CUDAPortMonitor*>(m_port_monitor)->FetchTimeSeries();
    (void)c;
    return v;
}

std::vector<float> openEMS_CUDA::get_port_current() const
{
    if (!m_port_monitor) return {};
    auto [v, c] = const_cast<CUDAPortMonitor*>(m_port_monitor)->FetchTimeSeries();
    (void)v;
    return c;
}

// ── Multi-port + NF2FF API ───────────────────────────────────────────────────

bool openEMS_CUDA::prepare_mem_multiport(const std::vector<unsigned int>& port_nrs,
                                          unsigned int record_interval)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::prepare_mem_multiport called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;

    // Clean up any previous single-port monitor
    delete m_port_monitor;
    m_port_monitor = nullptr;

    // Clean up previous multi-port monitors
    for (auto* pm : m_port_monitors)
        delete pm;
    m_port_monitors.clear();
    m_monitored_port_numbers.clear();

    // Create a monitor for each port
    for (unsigned int pn : port_nrs) {
        auto probe = find_port_probes(pn);
        if (!probe.found) {
            std::cerr << "openEMS_CUDA: port " << pn << " not found, skipping\n";
            continue;
        }

        CUDAPortMonitor* pm;
        if (probe.has_curr_geometry) {
            pm = new CUDAPortMonitor(m_engine, probe.start, probe.stop,
                                      (unsigned int)probe.port_dir,
                                      probe.volt_weight, probe.curr_weight,
                                      probe.curr_start, probe.curr_stop);
        } else {
            pm = new CUDAPortMonitor(m_engine, probe.start, probe.stop,
                                      (unsigned int)probe.port_dir,
                                      probe.volt_weight, probe.curr_weight);
        }
        m_port_monitors.push_back(pm);
        m_monitored_port_numbers.push_back(pn);
    }

    if (m_port_monitors.empty()) {
        std::cerr << "openEMS_CUDA: no valid ports found\n";
        return false;
    }

    // Register ALL port monitors on the engine (the engine's IterateTS
    // loop now records all of them).  Clear any old monitors first.
    m_engine->ClearPortMonitors();
    for (auto* pm : m_port_monitors)
        m_engine->AddPortMonitor(pm, record_interval);

    // Fuse all per-port Records into 2 kernel launches per timestep —
    // pre-grows each port's buffer to NrTS so writes never realloc.
    // Capacity slightly oversized (record_interval=1 worst case).
    m_engine->BuildFusedPortMonitor((size_t)acc->NrTS / record_interval + 16);

    // Energy monitor for early stopping
    delete m_energy_monitor;
    m_energy_monitor = make_energy_monitor(m_engine, m_fdtd);
    m_engine->SetEnergyMonitor(m_energy_monitor);

    pa->InitAll();
    pa->PreProcess();
    return true;
}

bool openEMS_CUDA::set_nf2ff_auto(const std::vector<float>& freq,
                                   const std::vector<float>& theta_deg,
                                   const std::vector<float>& phi_deg)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::set_nf2ff_auto called before setup");

    unsigned int box_start[3], box_stop[3];
    if (!find_nf2ff_box(box_start, box_stop)) {
        std::cerr << "openEMS_CUDA: nf2ff box not found in processing array\n";
        return false;
    }
    std::cout << "[CUDANF2FF] box: start=[" << box_start[0] << "," << box_start[1] << "," << box_start[2]
              << "] stop=[" << box_stop[0] << "," << box_stop[1] << "," << box_stop[2] << "]\n";

    // Count cells per face
    unsigned int face_cells[6];
    for (int d = 0; d < 3; ++d) {
        int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
        unsigned int ny = box_stop[d1] - box_start[d1] + 1;
        unsigned int nz = box_stop[d2] - box_start[d2] + 1;
        face_cells[2*d]   = ny * nz;  // -d face
        face_cells[2*d+1] = ny * nz;  // +d face
    }
    unsigned int total = 0;
    for (int f = 0; f < 6; ++f) total += face_cells[f];
    std::cout << "[CUDANF2FF] " << total << " surface cells (";
    for (int f = 0; f < 6; ++f) std::cout << face_cells[f] << (f<5?",":"");
    std::cout << ")\n";

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    Operator* op = acc->FDTD_Op;

    float line_buf[3][128];
    unsigned int n_lines[3];
    get_grid_lines(line_buf, n_lines);
    const float* lines[3] = {line_buf[0], line_buf[1], line_buf[2]};

    delete m_nf2ff;
    m_nf2ff = new CUDANF2FF(m_engine, box_start, box_stop,
                              freq, theta_deg, phi_deg,
                              (float)op->GetTimestep(), lines);
    m_engine->SetNF2FF(m_nf2ff, 1);
    return true;
}

openEMS_CUDA::MultiPortMemResult openEMS_CUDA::finalize_mem_multiport()
{
    MultiPortMemResult res;
    if (!m_engine) return res;

    cudaStreamSynchronize(m_engine->GetStream());

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    res.nsteps = m_engine->GetNumberOfTimesteps();
    res.dt     = get_timestep();

    // Fetch all port time series
    for (size_t i = 0; i < m_port_monitors.size(); ++i) {
        auto [v, c] = m_port_monitors[i]->FetchTimeSeries();
        res.port_voltages.push_back(std::move(v));
        res.port_currents.push_back(std::move(c));
        if (i < m_monitored_port_numbers.size())
            res.port_numbers.push_back(m_monitored_port_numbers[i]);
    }

    // Detach monitors
    m_engine->SetPortMonitor(nullptr, 1);
    m_engine->SetEnergyMonitor(nullptr);
    delete m_energy_monitor;
    m_energy_monitor = nullptr;
    for (auto* pm : m_port_monitors)
        delete pm;
    m_port_monitors.clear();
    m_monitored_port_numbers.clear();

    // Compute far field if nf2ff was set up
    if (m_nf2ff) {
        m_nf2ff->ComputeFarField();

        res.nf2ff_E_theta  = m_nf2ff->GetETheta();
        res.nf2ff_E_phi    = m_nf2ff->GetEPhi();
        res.nf2ff_P_rad    = m_nf2ff->GetPRad();
        res.nf2ff_rad_power = m_nf2ff->GetRadPower();
        res.nf2ff_max_dir  = m_nf2ff->GetMaxDirectivity();
        res.nf2ff_n_theta  = m_nf2ff->GetNumTheta();
        res.nf2ff_n_phi    = m_nf2ff->GetNumPhi();
        res.nf2ff_n_freq   = m_nf2ff->GetNumFreq();
    }

    return res;
}

// ── NF2FF accessors ──────────────────────────────────────────────────────────

const std::vector<std::complex<double>>& openEMS_CUDA::get_nf2ff_E_theta() const
{
    static const std::vector<std::complex<double>> empty;
    if (!m_nf2ff) return empty;
    return m_nf2ff->GetETheta();
}

const std::vector<std::complex<double>>& openEMS_CUDA::get_nf2ff_E_phi() const
{
    static const std::vector<std::complex<double>> empty;
    if (!m_nf2ff) return empty;
    return m_nf2ff->GetEPhi();
}

const std::vector<double>& openEMS_CUDA::get_nf2ff_P_rad() const
{
    static const std::vector<double> empty;
    if (!m_nf2ff) return empty;
    return m_nf2ff->GetPRad();
}

const std::vector<double>& openEMS_CUDA::get_nf2ff_rad_power() const
{
    static const std::vector<double> empty;
    if (!m_nf2ff) return empty;
    return m_nf2ff->GetRadPower();
}

const std::vector<double>& openEMS_CUDA::get_nf2ff_max_dir() const
{
    static const std::vector<double> empty;
    if (!m_nf2ff) return empty;
    return m_nf2ff->GetMaxDirectivity();
}

// ── run_with_processing (hybrid: GPU FDTD + standard file-I/O processing) ──

bool openEMS_CUDA::run_with_processing()
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::run_with_processing called before setup");

    auto* acc  = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;
    unsigned int NrTS   = acc->NrTS;
    unsigned int port_interval = 1;

    // If multi-port monitors were not prepared, set up single-port for port 1
    if (m_port_monitors.empty()) {
        auto probe = find_port_probes(1);
        if (probe.found) {
            auto* pm = new CUDAPortMonitor(m_engine, probe.start, probe.stop,
                                            (unsigned int)probe.port_dir,
                                            probe.volt_weight, probe.curr_weight);
            m_port_monitors.push_back(pm);
            m_monitored_port_numbers.push_back(1);
        }
    }

    // Register all port monitors on the engine
    m_engine->ClearPortMonitors();
    for (auto* pm : m_port_monitors)
        m_engine->AddPortMonitor(pm, port_interval);

    // Energy monitor for early stopping
    delete m_energy_monitor;
    m_energy_monitor = make_energy_monitor(m_engine, m_fdtd);
    m_engine->SetEnergyMonitor(m_energy_monitor);

    pa->InitAll();
    pa->PreProcess();

    int step = pa->Process();
    if (step <= 0 || step > (int)NrTS) step = (int)NrTS;

    timeval t0, t1;
    gettimeofday(&t0, nullptr);
    timeval tprev = t0;

    // Chunked async execution: run IterateTS_Async for `step` timesteps,
    // sync once, then call pa->Process().  This avoids per-timestep sync
    // overhead while keeping the standard processing pipeline.
    while (m_engine->GetNumberOfTimesteps() < NrTS)
    {
        unsigned int remaining = NrTS - m_engine->GetNumberOfTimesteps();
        unsigned int do_steps  = (unsigned int)std::min((unsigned int)step, remaining);
        m_engine->IterateTS_Async(do_steps);

        // Sync once after the chunk
        cudaStreamSynchronize(m_engine->GetStream());

        // Download fields to CPU and enable cache for processing pipeline
        m_engine->DownloadFields();
        m_engine->SetFieldCache(true);

        step = pa->Process();

        // Disable cache for next chunk (next DownloadFields will update)
        m_engine->SetFieldCache(false);
        unsigned int currTS = m_engine->GetNumberOfTimesteps();
        if (step <= 0 || step > (int)(NrTS - currTS))
            step = (int)(NrTS - currTS);

        // Early stopping
        if (m_energy_monitor && m_energy_monitor->CheckConvergence(currTS))
        {
            if (currTS < NrTS) {
                m_engine->SetNumberOfTimesteps(currTS);
            }
            break;
        }

        gettimeofday(&t1, nullptr);
        double dt = (t1.tv_sec - tprev.tv_sec) + (t1.tv_usec - tprev.tv_usec) * 1e-6;
        if (dt > 4.0)
        {
            double t_run = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
            double speed = acc->FDTD_Op->GetNumberCells() * (double)currTS / t_run;
            std::cout << "  Timestep: " << currTS << " / " << NrTS
                      << "  Speed: " << speed * 1e-6 << " MCells/s\n";
            tprev = t1;
        }
    }

    // Ensure all GPU work completes before PostProcess
    cudaStreamSynchronize(m_engine->GetStream());
    m_engine->DownloadFields();
    m_engine->SetFieldCache(true);
    pa->PostProcess();
    m_engine->SetFieldCache(false);

    m_actual_nsteps = m_engine->GetNumberOfTimesteps();

    m_engine->SetEnergyMonitor(nullptr);
    m_engine->ClearPortMonitors();

    return true;
}

// ── Standalone NF2FF (runs simulation) ──────────────────────────────────────

bool openEMS_CUDA::run_nf2ff(const unsigned int box_start[3],
                              const unsigned int box_stop[3],
                              const std::vector<float>& freq,
                              const std::vector<float>& theta_deg,
                              const std::vector<float>& phi_deg)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::run_nf2ff called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    unsigned int NrTS = acc->NrTS;
    Operator* op = acc->FDTD_Op;

    float line_buf[3][128];
    unsigned int n_lines[3];
    get_grid_lines(line_buf, n_lines);
    const float* lines[3] = {line_buf[0], line_buf[1], line_buf[2]};

    delete m_nf2ff;
    m_nf2ff = new CUDANF2FF(m_engine, box_start, box_stop,
                              freq, theta_deg, phi_deg,
                              (float)op->GetTimestep(), lines);
    m_engine->SetNF2FF(m_nf2ff, 1);

    std::cout << "Running FDTD engine (CUDA) with NF2FF...\n";

    timeval t0, t1;
    gettimeofday(&t0, nullptr);

    m_engine->IterateTS_Async(NrTS);
    cudaStreamSynchronize(m_engine->GetStream());

    m_nf2ff->ComputeFarField();

    gettimeofday(&t1, nullptr);
    double t_total = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
    double ncells  = op->GetNumberCells();
    std::cout << "Time for " << m_engine->GetNumberOfTimesteps()
              << " iterations with " << (unsigned int)ncells
              << " cells : " << t_total << " sec\n";

    m_engine->SetNF2FF(nullptr, 1);
    return true;
}
