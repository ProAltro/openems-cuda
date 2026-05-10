#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "openems_cuda.h"
#include "engine_cuda.h"
#include "batch_runner.h"
#include "mem_batch_runner.h"

namespace py = pybind11;

// Batch runner that manages the lifetime of openEMS_CUDA simulation objects.
struct PyBatchRunner
{
    explicit PyBatchRunner(int gpu_id = 0)
        : runner(gpu_id), m_gpu_id(gpu_id) {}

    void add(const std::string& xml_path, const std::string& label = "")
    {
        auto* sim = new openEMS_CUDA(m_gpu_id);
        if (!sim->setup(xml_path))
            throw std::runtime_error("Failed to set up simulation: " + xml_path);

        unsigned int nsteps = sim->get_nsteps();
        owned_sims.push_back(sim);
        runner.add(sim->engine(), nsteps,
                   label.empty() ? xml_path : label);
    }

    std::vector<FieldSnapshot> run(int max_concurrent = 4)
    {
        return runner.run_chunked(max_concurrent);
    }

    int          m_gpu_id;
    BatchRunner  runner;
    std::vector<openEMS_CUDA*> owned_sims;
    ~PyBatchRunner() { for (auto* s : owned_sims) delete s; }
};

PYBIND11_MODULE(pyopenems_cuda, m)
{
    m.doc() = "CUDA-accelerated OpenEMS FDTD engine with batch simulation";

    // ── FieldSnapshot ─────────────────────────────────────────────────────
    py::class_<FieldSnapshot>(m, "FieldSnapshot")
        .def_readonly("sim_label",  &FieldSnapshot::sim_label)
        .def_readonly("nsteps_run", &FieldSnapshot::nsteps_run)
        .def_readonly("N",  &FieldSnapshot::N)
        .def_readonly("Nx", &FieldSnapshot::Nx)
        .def_readonly("Ny", &FieldSnapshot::Ny)
        .def_readonly("Nz", &FieldSnapshot::Nz)
        .def("volt_array", [](const FieldSnapshot& s) {
            return py::array_t<float>(
                {(py::ssize_t)s.N, (py::ssize_t)s.Nx,
                 (py::ssize_t)s.Ny, (py::ssize_t)s.Nz},
                s.volt.data());
        }, "E-field as numpy array [3, Nx, Ny, Nz]")
        .def("curr_array", [](const FieldSnapshot& s) {
            return py::array_t<float>(
                {(py::ssize_t)s.N, (py::ssize_t)s.Nx,
                 (py::ssize_t)s.Ny, (py::ssize_t)s.Nz},
                s.curr.data());
        }, "H-field as numpy array [3, Nx, Ny, Nz]");

    // ── MemSimResult ──────────────────────────────────────────────────────
    py::class_<openEMS_CUDA::MemSimResult>(m, "MemSimResult")
        .def_readonly("voltage", &openEMS_CUDA::MemSimResult::voltage,
                      "Port voltage time series.")
        .def_readonly("current", &openEMS_CUDA::MemSimResult::current,
                      "Port current time series.")
        .def_readonly("dt", &openEMS_CUDA::MemSimResult::dt,
                      "FDTD timestep in seconds.")
        .def_readonly("nsteps", &openEMS_CUDA::MemSimResult::nsteps,
                      "Number of timesteps executed.")
        .def_readonly("label", &openEMS_CUDA::MemSimResult::label,
                      "Simulation label.");

    // ── CUDASimulation ────────────────────────────────────────────────────
    py::class_<openEMS_CUDA>(m, "CUDASimulation")
        .def(py::init<int>(), py::arg("gpu_id") = 0,
             "Create a single-simulation CUDA runner.")
        .def("setup", &openEMS_CUDA::setup, py::arg("xml_file"),
             "Parse XML and build the CUDA engine.")
        .def("run",   &openEMS_CUDA::run,
             "Run all timesteps synchronously (writes probe files).")
         .def("run_mem", [](openEMS_CUDA& self,
                            std::array<unsigned int, 3> start,
                            std::array<unsigned int, 3> stop,
                            unsigned int port_dir,
                            unsigned int record_interval) {
            return self.run_mem(start.data(), stop.data(), port_dir, record_interval);
        }, py::arg("port_start"), py::arg("port_stop"), py::arg("port_dir"),
           py::arg("record_interval") = 1,
           "In-memory run: no file I/O. Records port V/I on GPU.")
        .def("run_mem_auto", &openEMS_CUDA::run_mem_auto,
             py::arg("port_nr"), py::arg("record_interval") = 1,
             "Auto-detect port geometry from processing array and run in-memory.")
        .def("prepare_mem_auto", &openEMS_CUDA::prepare_mem_auto,
             py::arg("port_nr"), py::arg("record_interval") = 1,
             "CPU-only setup: auto-detect port, create monitor, InitAll, PreProcess.")
        .def("execute_async", &openEMS_CUDA::execute_async,
             "Non-blocking launch of IterateTS_Async on the engine stream.")
        .def("finalize_mem", &openEMS_CUDA::finalize_mem,
             "Sync stream, download V/I, detach monitor. Returns MemSimResult.")
        .def("get_port_voltage", &openEMS_CUDA::get_port_voltage,
             "Return port voltage time series (after run_mem).")
         .def("get_port_current", &openEMS_CUDA::get_port_current,
              "Return port current time series (after run_mem).")
         .def("run_nf2ff", [](openEMS_CUDA& self,
                              std::array<unsigned int, 3> box_start,
                              std::array<unsigned int, 3> box_stop,
                              std::vector<float> freq,
                              std::vector<float> theta_deg,
                              std::vector<float> phi_deg) {
              return self.run_nf2ff(box_start.data(), box_stop.data(), freq, theta_deg, phi_deg);
         }, py::arg("box_start"), py::arg("box_stop"), py::arg("freq"),
            py::arg("theta_deg"), py::arg("phi_deg"),
            "Run NF2FF: near-to-far-field transformation on GPU.")
         .def("get_nf2ff_E_theta", &openEMS_CUDA::get_nf2ff_E_theta,
              "Return NF2FF E_theta complex array [n_freq][n_theta][n_phi].")
         .def("get_nf2ff_E_phi", &openEMS_CUDA::get_nf2ff_E_phi,
              "Return NF2FF E_phi complex array [n_freq][n_theta][n_phi].")
         .def("get_nf2ff_P_rad", &openEMS_CUDA::get_nf2ff_P_rad,
              "Return NF2FF radiated power density [n_freq][n_theta][n_phi].")
         .def("get_nf2ff_rad_power", &openEMS_CUDA::get_nf2ff_rad_power,
              "Return total radiated power per frequency [n_freq].")
         .def("get_nf2ff_max_dir", &openEMS_CUDA::get_nf2ff_max_dir,
              "Return maximum directivity per frequency [n_freq].")
         .def("get_nsteps", &openEMS_CUDA::get_nsteps,
              "Max number of timesteps.")
         .def("get_timestep", &openEMS_CUDA::get_timestep,
              "FDTD timestep in seconds.");

    // ── BatchRunner (field snapshots) ─────────────────────────────────────
    py::class_<PyBatchRunner>(m, "BatchRunner")
        .def(py::init<int>(), py::arg("gpu_id") = 0)
        .def_readonly("gpu_id", &PyBatchRunner::m_gpu_id)
        .def("add", &PyBatchRunner::add,
             py::arg("xml_path"), py::arg("label") = "",
             "Queue a simulation from an XML file.")
        .def("run", &PyBatchRunner::run,
             py::arg("max_concurrent") = 4,
             "Launch all queued simulations and return field snapshots.");

    // ── MemBatchRunner (in-memory V/I, PyTorch-style) ─────────────────────
    struct PyMemBatchRunner
    {
        explicit PyMemBatchRunner(int gpu_id = 0)
            : runner(gpu_id), m_gpu_id(gpu_id) {}

        void add(openEMS_CUDA* sim, unsigned int port_nr,
                 unsigned int record_interval = 1,
                 const std::string& label = "")
        {
            runner.add(sim, port_nr, record_interval, label);
        }

        std::vector<openEMS_CUDA::MemSimResult> run(int max_concurrent = 4)
        {
            return runner.run_chunked(max_concurrent);
        }

        void clear()
        {
            runner.clear();
        }

        int m_gpu_id;
        MemBatchRunner runner;
    };

    py::class_<PyMemBatchRunner>(m, "MemBatchRunner")
        .def(py::init<int>(), py::arg("gpu_id") = 0)
        .def_readonly("gpu_id", &PyMemBatchRunner::m_gpu_id)
        .def("add", &PyMemBatchRunner::add,
             py::arg("sim"), py::arg("port_nr"),
             py::arg("record_interval") = 1,
             py::arg("label") = "",
             "Queue a prepared CUDASimulation for in-memory batch execution.")
        .def("run", &PyMemBatchRunner::run,
             py::arg("max_concurrent") = 4,
             "Run all queued simulations in chunks and return MemSimResult list.")
        .def("clear", &PyMemBatchRunner::clear,
             "Remove all queued simulations.");
}
