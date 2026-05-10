"""
CUDABatch — PyTorch-style batch simulation runner with multi-port + NF2FF.

Each simulation runs on a dedicated CUDA stream; the GPU scheduler
interleaves kernel execution concurrently up to max_concurrent at a time.

Usage (in-memory multi-port + NF2FF):
--------------------------------------
    from openems_cuda import CUDABatch, CUDASimulation

    batch = CUDABatch(device='cuda:0')
    sims = [CUDASimulation(device='cuda:0') for _ in configs]
    for sim, cfg in zip(sims, configs):
        sim.setup(cfg['xml'])
        batch.add_mem(sim, port_nrs=[1, 2, 3],
                      label=cfg.get('label', ''))

    # Enable NF2FF for all sims
    batch.set_nf2ff_all(freq=[10e9],
                        theta_deg=np.arange(0, 181, 5),
                        phi_deg=np.arange(0, 360, 5))

    results = batch.run_mem(max_concurrent=4, freqs=[10e9], R=50.0)

    for r in results:
        for n, v, i in zip(r.port_numbers, r.port_voltages, r.port_currents):
            print(f"Port {n}: V={len(v)} I={len(i)}")
        if hasattr(r, 'nf2ff_E_theta') and r.nf2ff_E_theta.size > 0:
            print(f"NF2FF: {r.nf2ff_E_theta.shape}")
"""
from __future__ import annotations

import os
from typing import Union, List, Dict, Any

import numpy as np

try:
    import pyopenems_cuda as _backend
except ImportError as e:
    raise ImportError(
        "pyopenems_cuda C++ extension not found.  "
        "Build with CMake first:\n"
        "  cd openems-cuda && cmake -B build && cmake --build build"
    ) from e

from openems_cuda.simulation import MultiPortMemResult, CUDASimulation

SimConfig = Union[str, dict]


class SimResult:
    """Wraps a FieldSnapshot returned from the field-snapshot batch runner."""

    def __init__(self, snapshot):
        self._snap = snapshot

    @property
    def label(self) -> str:
        return self._snap.sim_label

    @property
    def nsteps(self) -> int:
        return self._snap.nsteps_run

    def volt(self):
        """E-field components as numpy array of shape [3, Nx, Ny, Nz]."""
        return self._snap.volt_array()

    def curr(self):
        """H-field components as numpy array of shape [3, Nx, Ny, Nz]."""
        return self._snap.curr_array()

    def __repr__(self):
        s = self._snap
        return (f"SimResult(label={s.sim_label!r}, nsteps={s.nsteps_run}, "
                f"grid=({s.Nx}, {s.Ny}, {s.Nz}))")


class CUDABatch:
    """
    Batch FDTD runner using one CUDA stream per simulation.

    Parameters
    ----------
    device : str
        CUDA device string, e.g. 'cuda:0' (default) or 'cuda:1'.

    Examples
    --------
    Field snapshots:
    >>> batch = CUDABatch(device='cuda:0')
    >>> for xml in xml_files:
    ...     batch.add(xml)
    >>> results = batch.run(max_concurrent=4)

    In-memory multi-port + NF2FF:
    >>> batch = CUDABatch(device='cuda:0')
    >>> sims = [CUDASimulation('cuda:0') for _ in range(10)]
    >>> for sim in sims:
    ...     sim.setup('sim.xml')
    ...     batch.add_mem(sim, port_nrs=[1, 2])
    >>> batch.set_nf2ff_all([10e9], np.arange(0, 181, 5), np.arange(0, 360, 5))
    >>> results = batch.run_mem(max_concurrent=4)
    >>> for r in results:
    ...     for n, v in zip(r.port_numbers, r.port_voltages):
    ...         print(f"Port {n}: {len(v)} samples")
    """

    def __init__(self, device: str = "cuda:0"):
        gpu_id = int(device.split(":")[-1]) if ":" in device else 0
        self._field_runner = _backend.BatchRunner(gpu_id)
        self._mem_runner = _backend.MemBatchRunner(gpu_id)
        self._field_count = 0
        self._mem_count = 0
        self._mem_sims = []
        self._nf2ff_enabled = False
        self._nf2ff_freq = []
        self._nf2ff_theta = []
        self._nf2ff_phi = []

    # ── Field-snapshot API (existing) ───────────────────────────────────

    def add(self, config: SimConfig) -> "CUDABatch":
        """Queue a simulation for field-snapshot batch execution."""
        if isinstance(config, str):
            xml = config
            label = os.path.basename(xml)
        else:
            xml = config["xml"]
            label = config.get("label", os.path.basename(xml))

        self._field_runner.add(xml, label)
        self._field_count += 1
        return self

    def run(self, max_concurrent: int = 4) -> List[SimResult]:
        """Launch all queued field-snapshot simulations."""
        snapshots = self._field_runner.run(max_concurrent)
        return [SimResult(s) for s in snapshots]

    # ── In-memory multi-port API ───────────────────────────────────────

    def add_mem(
        self,
        sim,
        port_nrs: Union[int, List[int]] = 1,
        record_interval: int = 1,
        label: str = "",
    ) -> "CUDABatch":
        """Queue a CUDASimulation for in-memory multi-port batch execution.

        Parameters
        ----------
        sim : CUDASimulation
            Simulation that has already had setup() called.
        port_nrs : int or list of int
            Port number(s) to monitor.  Pass a single int for single-port,
            or a list for multi-port.
        record_interval : int
            Record ports every N timesteps.
        label : str
            Optional label for the result.
        """
        if isinstance(port_nrs, int):
            port_nrs = [port_nrs]
        self._mem_runner.add(sim._sim, port_nrs, record_interval, label)
        self._mem_sims.append(sim)
        self._mem_count += 1
        return self

    def set_nf2ff_all(
        self,
        freq: List[float],
        theta_deg: np.ndarray | List[float],
        phi_deg: np.ndarray | List[float],
    ) -> "CUDABatch":
        """Enable NF2FF for all queued simulations.

        Parameters
        ----------
        freq : list of float
            Target frequencies (Hz).
        theta_deg : array_like
            Theta observation angles (degrees).
        phi_deg : array_like
            Phi observation angles (degrees).
        """
        self._nf2ff_enabled = True
        self._nf2ff_freq = list(freq)
        self._nf2ff_theta = list(theta_deg)
        self._nf2ff_phi = list(phi_deg)

        self._mem_runner.set_nf2ff_all(
            self._nf2ff_freq,
            self._nf2ff_theta,
            self._nf2ff_phi,
        )
        return self

    def run_mem(
        self,
        max_concurrent: int = 4,
        freqs=None,
        R: float = 50.0,
        signal_type: str = "pulse",
    ) -> List[MultiPortMemResult]:
        """Launch all queued in-memory simulations and block until done.

        Parameters
        ----------
        max_concurrent : int
            Maximum simultaneous simulations on the GPU.
        freqs : array_like or None
            Frequencies to evaluate S11/Zin (Hz).  If None, raw V/I is
            returned (and also any NF2FF results).
        R : float
            Port reference impedance for S11 calculation.
        signal_type : str
            'pulse' or 'periodic'.

        Returns
        -------
        list of MultiPortMemResult
        """
        from openems_cuda.port import calc_lumped_port

        raw_results = self._mem_runner.run(max_concurrent)

        out = []
        for raw in raw_results:
            # Wrap C++ MultiPortMemResult into Python MultiPortMemResult
            nf2ff_shape = (raw.nf2ff_n_freq, raw.nf2ff_n_theta, raw.nf2ff_n_phi)
            E_theta = np.array(raw.nf2ff_E_theta, dtype=complex).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])
            E_phi   = np.array(raw.nf2ff_E_phi, dtype=complex).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])
            P_rad   = np.array(raw.nf2ff_P_rad).reshape(nf2ff_shape) if raw.nf2ff_n_freq > 0 else np.array([])

            entry = MultiPortMemResult(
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

            # Optionally compute S11/Zin from the first port
            if freqs is not None and len(entry.port_voltages) > 0 and len(entry.port_voltages[0]) > 0:
                port_data = calc_lumped_port(
                    entry.port_voltages[0],
                    entry.port_currents[0],
                    entry.dt, R, freqs, signal_type
                )
                # Attach port data as extra attributes
                for k, v in port_data.items():
                    object.__setattr__(entry, k, v)

            out.append(entry)

        return out

    def clear(self) -> "CUDABatch":
        """Remove all queued simulations from both runners."""
        gpu_id = self._field_runner.gpu_id
        self._field_runner = _backend.BatchRunner(gpu_id)
        self._mem_runner = _backend.MemBatchRunner(gpu_id)
        self._field_count = 0
        self._mem_count = 0
        self._mem_sims.clear()
        self._nf2ff_enabled = False
        return self

    def __len__(self) -> int:
        return self._field_count + self._mem_count

    def __repr__(self) -> str:
        return (f"CUDABatch({self._field_count} field + {self._mem_count} mem "
                f"simulations queued, nf2ff={'on' if self._nf2ff_enabled else 'off'})")
