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

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <sys/time.h>

// Subclass of openEMS to access its protected members (FDTD_Eng, FDTD_Op, PA).
// No virtual methods are overridden — this is a pure accessor.
class openEMS_accessor : public openEMS
{
public:
    using openEMS::FDTD_Eng;
    using openEMS::FDTD_Op;
    using openEMS::PA;
    using openEMS::NrTS;
    using openEMS::endCrit;
};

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
    // m_fdtd owns FDTD_Eng (which is m_engine) and deletes it on destruction.
    delete m_fdtd;
    // m_engine pointer is now dangling — do not use it after this.
}

bool openEMS_CUDA::setup(const std::string& xml_file)
{
    m_fdtd = new openEMS_accessor();

    // Phase 1: Parse XML (reads geometry, FDTD settings, excitation config)
    if (!m_fdtd->ParseFDTDSetup(xml_file)) {
        std::cerr << "openEMS_CUDA::setup — ParseFDTDSetup failed\n";
        return false;
    }

    // Phase 2: Build operator, CPU engine, and processing chain.
    //   On return, FDTD_Eng is a CPU Engine, and all Engine_Interface_FDTD
    //   objects in PA cache that CPU engine pointer.
    int err = m_fdtd->SetupFDTD();
    if (err != 0) {
        std::cerr << "openEMS_CUDA::setup — SetupFDTD failed (code " << err << ")\n";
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

    // Delete the CPU engine created by SetupFDTD.
    delete acc->FDTD_Eng;
    acc->FDTD_Eng = nullptr;

    // Create Engine_CUDA from the same operator.
    // Engine_CUDA::InitExtensions() creates CUDA-aware extension objects.
    m_engine = Engine_CUDA::New(op, m_gpu_id);

    // Update the operator's m_Engine so NewEngineInterface() calls (e.g.
    // the one inside RunFDTD itself) will return m_engine.
    // Requires the SetEngine() method we added to Operator.h.
    op->SetEngine(m_engine);

    // Walk through the pre-built processing array (created by SetupProcessing)
    // and update each Engine_Interface_FDTD to point to the CUDA engine.
    // Without this, processing probes would call GetVolt() on the deleted CPU engine.
    if (acc->PA) {
        for (size_t i = 0; i < acc->PA->GetNumberOfProcessings(); ++i) {
            Processing* proc = acc->PA->GetProcessing(i);
            if (!proc) continue;
            Engine_Interface_Base* iface = proc->GetEngineInterface();
            if (!iface) continue;
            auto* fdtd_if = dynamic_cast<Engine_Interface_FDTD*>(iface);
            if (fdtd_if) {
                // Use static dispatch to bypass vtable: the installed libopenEMS.so
                // was compiled with extra CUDA virtual methods (CalcFieldGPU,
                // CalcGPUEnergy) that shift vtable indices relative to our headers.
                // Qualified call goes directly to our header's inline body {m_Eng=eng}.
                fdtd_if->Engine_Interface_FDTD::SetFDTDEngine(m_engine);
            }
        }
    }

    // Hand ownership to the openEMS object so its destructor cleans up.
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

    // We do NOT call RunFDTD() because it calls NewEngineInterface() which
    // creates Engine_Interface_SSE_FDTD — that constructor does a dynamic_cast
    // to Engine_sse* and exits if the engine is not SSE.  Instead we replicate
    // the essential loop: InitAll → PreProcess → [IterateTS + Process]* → PostProcess.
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

    gettimeofday(&t1, nullptr);
    double t_total = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
    double ncells  = acc->FDTD_Op->GetNumberCells();
    std::cout << "Time for " << m_engine->GetNumberOfTimesteps()
              << " iterations with " << (unsigned int)ncells
              << " cells : " << t_total << " sec\n";
    std::cout << "Speed: " << ncells * m_engine->GetNumberOfTimesteps() / t_total * 1e-6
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

    // Init processing chain (matches run()) — some processing objects may
    // need Init/PreProcess for correct operation even if we skip Process().
    pa->InitAll();
    pa->PreProcess();

    // Create port monitor and attach to engine.
    // openEMS lumped-port probes use weight=-1 for voltage and
    // weight=direction (+/-1) for current.  Hard-coded here for now;
    // TODO: extract actual weights from the Processing objects.
    delete m_port_monitor;
    m_port_monitor = new CUDAPortMonitor(m_engine, port_start, port_stop, port_dir,
                                          /*volt_weight=*/-1.0f, /*curr_weight=*/1.0f);
    m_engine->SetPortMonitor(m_port_monitor, record_interval);

    timeval t0, t1;
    gettimeofday(&t0, nullptr);

    // Main loop: iterate timesteps. No pa->Process() → no probe file I/O.
    m_engine->IterateTS(NrTS);
    cudaStreamSynchronize(m_engine->GetStream());

    gettimeofday(&t1, nullptr);
    double t_total = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) * 1e-6;
    double ncells  = acc->FDTD_Op->GetNumberCells();
    std::cout << "Time for " << m_engine->GetNumberOfTimesteps()
              << " iterations with " << (unsigned int)ncells
              << " cells : " << t_total << " sec\n";
    std::cout << "Speed: " << ncells * m_engine->GetNumberOfTimesteps() / t_total * 1e-6
              << " MCells/s\n";

    // Detach monitor
    m_engine->SetPortMonitor(nullptr, 1);
    return true;
}

// ── Internal helpers for run_mem_auto / prepare+execute+finalize ────────────

static bool find_port_probes(ProcessingArray* pa, unsigned int port_nr,
                             Processing** out_volt, Processing** out_curr,
                             unsigned int out_start[3], unsigned int out_stop[3],
                             int* out_dir, float* out_vw, float* out_cw)
{
    std::string volt_name = "port_ut_" + std::to_string(port_nr);
    std::string curr_name = "port_it_" + std::to_string(port_nr);

    Processing* volt_proc = nullptr;
    Processing* curr_proc = nullptr;

    for (size_t i = 0; i < pa->GetNumberOfProcessings(); ++i)
    {
        Processing* proc = pa->GetProcessing(i);
        if (!proc) continue;
        std::string name = proc->GetName();
        if (name == volt_name)
            volt_proc = proc;
        else if (name == curr_name)
            curr_proc = proc;
    }

    if (!volt_proc)
    {
        std::cerr << "openEMS_CUDA::run_mem_auto: voltage probe '" << volt_name
                  << "' not found in processing array\n";
        return false;
    }

    volt_proc->GetStartStop(out_start, out_stop);

    int port_dir = -1;
    for (int d = 0; d < 3; ++d)
    {
        if (out_start[d] != out_stop[d])
        {
            if (port_dir >= 0)
            {
                std::cerr << "openEMS_CUDA::run_mem_auto: voltage probe box is not 1D "
                             "(start != stop in multiple directions)\n";
                return false;
            }
            port_dir = d;
        }
    }
    if (port_dir < 0)
    {
        std::cerr << "openEMS_CUDA::run_mem_auto: voltage probe box has zero length\n";
        return false;
    }

    *out_volt = volt_proc;
    *out_curr = curr_proc;
    *out_dir  = port_dir;
    *out_vw   = (float)volt_proc->GetWeight();
    *out_cw   = curr_proc ? (float)curr_proc->GetWeight() : 1.0f;
    return true;
}

// ── run_mem_auto (kept for backward compat; delegates to 3-phase API) ───────

bool openEMS_CUDA::run_mem_auto(unsigned int port_nr, unsigned int record_interval)
{
    if (!prepare_mem_auto(port_nr, record_interval))
        return false;
    if (!execute_async())
        return false;
    finalize_mem();
    return true;
}

// ── Three-phase async API ───────────────────────────────────────────────────

bool openEMS_CUDA::prepare_mem_auto(unsigned int port_nr, unsigned int record_interval)
{
    if (!m_fdtd || !m_engine)
        throw std::runtime_error("openEMS_CUDA::prepare_mem_auto called before setup");

    auto* acc = static_cast<openEMS_accessor*>(m_fdtd);
    ProcessingArray* pa = acc->PA;

    unsigned int start[3], stop[3];
    int port_dir;
    float volt_weight, curr_weight;
    Processing* volt_proc = nullptr;
    Processing* curr_proc = nullptr;

    if (!find_port_probes(pa, port_nr, &volt_proc, &curr_proc,
                          start, stop, &port_dir, &volt_weight, &curr_weight))
        return false;

    delete m_port_monitor;
    unsigned int curr_start[3], curr_stop[3];
    if (curr_proc)
    {
        curr_proc->GetStartStop(curr_start, curr_stop);
        m_port_monitor = new CUDAPortMonitor(m_engine, start, stop, (unsigned int)port_dir,
                                              volt_weight, curr_weight,
                                              curr_start, curr_stop);
    }
    else
    {
        m_port_monitor = new CUDAPortMonitor(m_engine, start, stop, (unsigned int)port_dir,
                                              volt_weight, curr_weight);
    }
    m_engine->SetPortMonitor(m_port_monitor, record_interval);

    // Create energy monitor for early stopping (mirrors CPU end-criteria).
    delete m_energy_monitor;
    m_energy_monitor = nullptr;
    if (acc->endCrit > 0.0)
    {
        float threshold_db = 10.0f * std::log10((float)acc->endCrit);
        m_energy_monitor = new CUDAEnergyMonitor(m_engine, threshold_db, /*check_interval=*/100);
        m_engine->SetEnergyMonitor(m_energy_monitor);
    }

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
    double ncells = acc->FDTD_Op->GetNumberCells();
    unsigned int nsteps = m_engine->GetNumberOfTimesteps();

    MemSimResult res;
    res.dt     = get_timestep();
    res.nsteps = nsteps;

    if (m_port_monitor)
    {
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

    // Extract grid lines from operator for area computation
    Operator* op = acc->FDTD_Op;
    float delta = op->GetGridDelta();
    const float* lines[3];
    float line_buf[3][128];  // sufficient for typical meshes
    for (int d = 0; d < 3; ++d)
    {
        unsigned int n = op->GetNumberOfLines(d);
        if (n > 128) n = 128;
        for (unsigned int i = 0; i < n; ++i)
            line_buf[d][i] = op->GetDiscLine(d, i) * delta;
        lines[d] = line_buf[d];
    }

    delete m_nf2ff;
    m_nf2ff = new CUDANF2FF(m_engine, box_start, box_stop,
                            freq, theta_deg, phi_deg,
                            (float)op->GetTimestep(), lines);
    m_engine->SetNF2FF(m_nf2ff, 1);

    // Optional: also run port monitor if one exists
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
