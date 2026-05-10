"""
CUDASimulation — single GPU simulation, drop-in replacement for openEMS.Run().

Supports both single-port and multi-port in-memory recording, as well as
on-GPU NF2FF computation.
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

    Example (file I/O with multiple ports + NF2FF):
    ------------------------------------------------
    >>> sim = CUDASimulation(device='cuda:0')
    >>> sim.setup('my_sim.xml')
    >>> sim.run()
    >>> # After run(), probe files and NF2FF dumps are in sim_path

    Example (in-memory multi-port + NF2FF):
    -----------------------------------------
    >>> sim = CUDASimulation(device='cuda:0')
    >>> sim.setup('sim.xml')
    >>> sim.prepare_mem_multiport([1, 2, 3])
    >>> sim.set_nf2ff_auto([10e9], np.arange(0, 181, 5), np.arange(0, 360, 5))
    >>> sim.execute_async()
    >>> result = sim.finalize_mem_multiport()
    >>> for n, v, i in zip(result.port_numbers, result.port_voltages, result.port_currents):
    ...     print(f"Port {n}: {len(v)} samples")
    >>> E_theta = result.nf2ff_E_theta.reshape((result.nf2ff_n_freq, result.nf2ff_n_theta, result.nf2ff_n_phi))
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

    # ── Legacy single-port in-memory API ────────────────────────────────

    def run_mem(self, port_start, port_stop, port_dir, record_interval=1) -> "CUDASimulation":
        """In-memory run: no file I/O. Records ONE port V/I on GPU."""
        self._sim.run_mem(port_start, port_stop, port_dir, record_interval)
        return self

    def run_mem_auto(self, port_nr=1, record_interval=1) -> "CUDASimulation":
        """Auto-detect port geometry from XML and run in-memory (single port)."""
        self._sim.run_mem_auto(port_nr, record_interval)
        return self

    def prepare_mem_auto(self, port_nr=1, record_interval=1) -> "CUDASimulation":
        """CPU-only setup for one port."""
        self._sim.prepare_mem_auto(port_nr, record_interval)
        return self

    def execute_async(self) -> "CUDASimulation":
        """Non-blocking GPU launch of IterateTS_Async."""
        self._sim.execute_async()
        return self

    def finalize_mem(self) -> dict:
        """Sync and download single-port results."""
        res = self._sim.finalize_mem()
        return {
            "voltage": np.array(res.voltage),
            "current": np.array(res.current),
            "dt": res.dt,
            "nsteps": res.nsteps,
            "label": res.label,
        }

    # ── Multi-port + NF2FF API ──────────────────────────────────────────

    def prepare_mem_multiport(
        self,
        port_nrs: list[int],
        record_interval: int = 1,
    ) -> "CUDASimulation":
        """Set up in-memory monitors for multiple ports.

        Parameters
        ----------
        port_nrs : list of int
            Port numbers to monitor.
        record_interval : int
            Record all ports every N timesteps.
        """
        self._sim.prepare_mem_multiport(port_nrs, record_interval)
        return self

    def set_nf2ff_auto(
        self,
        freq: list[float],
        theta_deg: np.ndarray | list[float],
        phi_deg: np.ndarray | list[float],
    ) -> "CUDASimulation":
        """Auto-detect NF2FF box from the processing array and attach to engine.

        Call this after ``prepare_mem_multiport`` (or standalone)
        before ``execute_async``.

        Parameters
        ----------
        freq : list of float
            Target frequencies (Hz).
        theta_deg : array_like
            Theta observation angles (degrees).
        phi_deg : array_like
            Phi observation angles (degrees).
        """
        self._sim.set_nf2ff_auto(
            list(freq),
            list(theta_deg),
            list(phi_deg),
        )
        return self

    def finalize_mem_multiport(self) -> "MultiPortMemResult":
        """Sync stream, download multi-port V/I + NF2FF results.

        Returns
        -------
        MultiPortMemResult
        """
        raw = self._sim.finalize_mem_multiport()

        # Wrap NF2FF arrays into numpy if they're non-empty
        nf2ff_shape = (raw.nf2ff_n_freq, raw.nf2ff_n_theta, raw.nf2ff_n_phi)
        E_theta = np.array(raw.nf2ff_E_theta, dtype=complex).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])
        E_phi   = np.array(raw.nf2ff_E_phi, dtype=complex).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])
        P_rad   = np.array(raw.nf2ff_P_rad).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])

        return MultiPortMemResult(
            port_voltages=[np.array(v) for v in raw.port_voltages],
            port_currents=[np.array(c) for c in raw.port_currents],
            port_numbers=list(raw.port_numbers),
            dt=raw.dt,
            nsteps=raw.nsteps,
            label=raw.label,
            nf2ff_E_theta=E_theta,
            nf2ff_E_phi=E_phi,
            nf2ff_P_rad=P_rad,
            nf2ff_rad_power=np.array(raw.nf2ff_rad_power),
            nf2ff_max_dir=np.array(raw.nf2ff_max_dir),
        )

    # ── Legacy single-port accessors ────────────────────────────────────

    def get_port_voltage(self) -> list[float]:
        """Return port voltage time series (after run_mem)."""
        return self._sim.get_port_voltage()

    def get_port_current(self) -> list[float]:
        """Return port current time series (after run_mem)."""
        return self._sim.get_port_current()

    def calc_port(self, R: float, freqs, signal_type: str = "pulse") -> dict:
        """Calculate S11, Zin from in-memory port data."""
        from openems_cuda.port import calc_lumped_port
        volt = np.array(self.get_port_voltage())
        curr = np.array(self.get_port_current())
        return calc_lumped_port(volt, curr, self.dt, R, freqs, signal_type)

    # ── Legacy NF2FF ────────────────────────────────────────────────────

    def run_nf2ff(self, box_start, box_stop, freq, theta_deg, phi_deg) -> "CUDASimulation":
        """Run NF2FF: near-to-far-field transformation on GPU (blocks)."""
        self._sim.run_nf2ff(box_start, box_stop, freq, theta_deg, phi_deg)
        return self

    def get_nf2ff_E_theta(self) -> np.ndarray:
        return np.array(self._sim.get_nf2ff_E_theta(), dtype=complex)

    def get_nf2ff_E_phi(self) -> np.ndarray:
        return np.array(self._sim.get_nf2ff_E_phi(), dtype=complex)

    def get_nf2ff_P_rad(self) -> np.ndarray:
        return np.array(self._sim.get_nf2ff_P_rad())

    def get_nf2ff_rad_power(self) -> np.ndarray:
        return np.array(self._sim.get_nf2ff_rad_power())

    def get_nf2ff_max_dir(self) -> np.ndarray:
        return np.array(self._sim.get_nf2ff_max_dir())

    # ── Properties ──────────────────────────────────────────────────────

    # ── Hybrid run (GPU FDTD + standard file-I/O processing) ─────────────

    def run_with_processing(self) -> "CUDASimulation":
        """Run FDTD on GPU with standard file-I/O processing.

        This calls ``pa->Process()`` during the simulation just like the
        standard openEMS ``Run()``, writing probe files and NF2FF HDF5
        dumps to the simulation directory.  Use after ``setup()``.

        After this call, use the standard ``port.CalcPort()`` and
        ``nf2ff.CalcNF2FF()`` for post-processing, OR call
        ``finalize_mem_multiport()`` for in-memory multi-port V/I.
        """
        self._sim.run_with_processing()
        return self

    @property
    def nsteps(self) -> int:
        return self._sim.get_nsteps()

    @property
    def actual_nsteps(self) -> int:
        """Actual timesteps executed (after run())."""
        return self._sim.get_actual_nsteps()

    @property
    def dt(self) -> float:
        return self._sim.get_timestep()


class MultiPortMemResult:
    """In-memory multi-port + NF2FF result from a GPU simulation.

    Attributes (all read-only, set by constructor):
        port_voltages : list of np.ndarray
        port_currents : list of np.ndarray
        port_numbers  : list of int
        dt : float
        nsteps : int
        label : str
        nf2ff_E_theta : np.ndarray
        nf2ff_E_phi : np.ndarray
        nf2ff_P_rad : np.ndarray
        nf2ff_rad_power : np.ndarray
        nf2ff_max_dir : np.ndarray
    """

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)

    def __repr__(self):
        n_ports = len(self.port_numbers) if hasattr(self, 'port_numbers') else 0
        return (f"MultiPortMemResult(label={getattr(self, 'label', '')!r}, "
                f"n_ports={n_ports}, nsteps={getattr(self, 'nsteps', 0)}, "
                f"has_nf2ff={hasattr(self, 'nf2ff_E_theta') and self.nf2ff_E_theta.size > 0})")
