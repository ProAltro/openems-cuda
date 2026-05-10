"""
CUDASimulation — single GPU simulation, drop-in replacement for openEMS.Run().
"""
from __future__ import annotations

import numpy as np

try:
    import pyopenems_cuda as _backend
except ImportError as e:
    raise ImportError(
        "pyopenems_cuda C++ extension not found.  "
        "Build with CMake first:\n"
        "  cd openems-cuda && cmake -B build && cmake --build build"
    ) from e


class CUDASimulation:
    """
    Single FDTD simulation running entirely on the GPU.

    Parameters
    ----------
    device : str
        CUDA device string, e.g. 'cuda:0'.

    Example
    -------
    >>> sim = CUDASimulation(device='cuda:0')
    >>> sim.setup('my_sim.xml')
    >>> sim.run()
    """

    def __init__(self, device: str = "cuda:0"):
        gpu_id = int(device.split(":")[-1]) if ":" in device else 0
        self._sim = _backend.CUDASimulation(gpu_id)

    def setup(self, xml_file: str) -> "CUDASimulation":
        """Parse XML, build operator, inject CUDA engine."""
        ok = self._sim.setup(xml_file)
        if not ok:
            raise RuntimeError(f"CUDA simulation setup failed for {xml_file!r}")
        return self

    def run(self) -> "CUDASimulation":
        """Run all timesteps synchronously. Returns self for chaining."""
        self._sim.run()
        return self

    def run_mem(self, port_start, port_stop, port_dir, record_interval=1) -> "CUDASimulation":
        """In-memory run: no file I/O. Records port voltage/current on GPU.

        Parameters
        ----------
        port_start : tuple[int, int, int]
            Port start cell indices.
        port_stop : tuple[int, int, int]
            Port stop cell indices (inclusive).
        port_dir : int
            Port direction: 0=x, 1=y, 2=z.
        record_interval : int
            Record port every N timesteps.
        """
        self._sim.run_mem(port_start, port_stop, port_dir, record_interval)
        return self

    def run_mem_auto(self, port_nr=1, record_interval=1) -> "CUDASimulation":
        """Auto-detect port geometry from XML and run in-memory.

        This finds the voltage/current probes created by AddLumpedPort
        (named port_ut_{port_nr} / port_it_{port_nr}), reads their snapped
        mesh indices and weights, and runs without any file I/O.

        Parameters
        ----------
        port_nr : int
            Port number as defined in the XML (default 1).
        record_interval : int
            Record port every N timesteps.
        """
        self._sim.run_mem_auto(port_nr, record_interval)
        return self

    def prepare_mem_auto(self, port_nr=1, record_interval=1) -> "CUDASimulation":
        """Phase 1 of 3-phase async API: CPU-only setup.

        Auto-detects port geometry, creates monitors, calls InitAll and
        PreProcess. Must be followed by execute_async() then finalize_mem().
        """
        self._sim.prepare_mem_auto(port_nr, record_interval)
        return self

    def execute_async(self) -> "CUDASimulation":
        """Phase 2 of 3-phase async API: non-blocking GPU launch.

        Launches IterateTS_Async on the engine's CUDA stream. Returns
        immediately to the host.
        """
        self._sim.execute_async()
        return self

    def finalize_mem(self) -> dict:
        """Phase 3 of 3-phase async API: sync and download results.

        Returns a dict with keys: voltage, current, dt, nsteps, label.
        """
        res = self._sim.finalize_mem()
        return {
            "voltage": res.voltage,
            "current": res.current,
            "dt": res.dt,
            "nsteps": res.nsteps,
            "label": res.label,
        }

    def get_port_voltage(self) -> list[float]:
        """Return port voltage time series (after run_mem)."""
        return self._sim.get_port_voltage()

    def get_port_current(self) -> list[float]:
        """Return port current time series (after run_mem)."""
        return self._sim.get_port_current()

    def calc_port(self, R: float, freqs, signal_type: str = "pulse") -> dict:
        """Calculate S11, Zin and other port parameters from in-memory data.

        Parameters
        ----------
        R : float
            Port reference impedance (Ohms).
        freqs : array_like
            Frequencies to evaluate (Hz).
        signal_type : str
            'pulse' or 'periodic'.

        Returns
        -------
        dict with keys: s11, zin, uf_tot, if_tot, uf_inc, if_inc, uf_ref,
        if_ref, P_inc, P_ref, P_acc.
        """
        from openems_cuda.port import calc_lumped_port
        volt = np.array(self.get_port_voltage())
        curr = np.array(self.get_port_current())
        return calc_lumped_port(volt, curr, self.dt, R, freqs, signal_type)

    def run_nf2ff(self, box_start, box_stop, freq, theta_deg, phi_deg) -> "CUDASimulation":
        """Run NF2FF: near-to-far-field transformation on GPU.

        Parameters
        ----------
        box_start : tuple[int, int, int]
            NF2FF box start cell indices.
        box_stop : tuple[int, int, int]
            NF2FF box stop cell indices (inclusive).
        freq : array_like
            Target frequencies (Hz).
        theta_deg : array_like
            Theta observation angles (degrees).
        phi_deg : array_like
            Phi observation angles (degrees).
        """
        self._sim.run_nf2ff(box_start, box_stop, freq, theta_deg, phi_deg)
        return self

    def get_nf2ff_E_theta(self) -> np.ndarray:
        """Return NF2FF E_theta complex array [n_freq][n_theta][n_phi]."""
        return np.array(self._sim.get_nf2ff_E_theta(), dtype=complex)

    def get_nf2ff_E_phi(self) -> np.ndarray:
        """Return NF2FF E_phi complex array [n_freq][n_theta][n_phi]."""
        return np.array(self._sim.get_nf2ff_E_phi(), dtype=complex)

    def get_nf2ff_P_rad(self) -> np.ndarray:
        """Return NF2FF radiated power density [n_freq][n_theta][n_phi]."""
        return np.array(self._sim.get_nf2ff_P_rad())

    def get_nf2ff_rad_power(self) -> np.ndarray:
        """Return total radiated power per frequency [n_freq]."""
        return np.array(self._sim.get_nf2ff_rad_power())

    def get_nf2ff_max_dir(self) -> np.ndarray:
        """Return maximum directivity per frequency [n_freq]."""
        return np.array(self._sim.get_nf2ff_max_dir())

    @property
    def nsteps(self) -> int:
        """Max number of timesteps."""
        return self._sim.get_nsteps()

    @property
    def dt(self) -> float:
        """FDTD timestep in seconds."""
        return self._sim.get_timestep()
