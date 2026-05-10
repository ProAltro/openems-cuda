"""
CUDABatch — PyTorch-style batch simulation runner.

Each simulation runs on a dedicated CUDA stream; the GPU scheduler
interleaves kernel execution concurrently up to max_concurrent at a time.

Usage (field snapshots — existing API):
-----------------------------------------
    from openems_cuda import CUDABatch

    batch = CUDABatch(device='cuda:0')
    for cfg in param_sweep:
        batch.add(cfg)               # cfg is XML path or {'xml': path, 'label': ...}
    results = batch.run(max_concurrent=4)

    for r in results:
        volt = r.volt()              # numpy array [3, Nx, Ny, Nz]
        curr = r.curr()

Usage (in-memory port V/I — new API):
--------------------------------------
    from openems_cuda import CUDABatch

    batch = CUDABatch(device='cuda:0')
    sims = [CUDASimulation(device='cuda:0') for _ in configs]
    for sim, cfg in zip(sims, configs):
        sim.setup(cfg['xml'])
        batch.add_mem(sim, port_nr=1, label=cfg.get('label', ''))
    results = batch.run_mem(max_concurrent=4, freqs=[1e9, 2e9])

    for r in results:
        print(r['s11'])   # S11 at requested frequencies
        print(r['zin'])   # Input impedance
"""
from __future__ import annotations

import os
from typing import Union, List, Dict, Any

try:
    import pyopenems_cuda as _backend
except ImportError as e:
    raise ImportError(
        "pyopenems_cuda C++ extension not found.  "
        "Build with CMake first:\n"
        "  cd openems-cuda && cmake -B build && cmake --build build"
    ) from e

SimConfig = Union[str, dict]


class SimResult:
    """Wraps a FieldSnapshot returned from the CUDA batch runner."""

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

    Example (field snapshots):
    --------------------------
    >>> batch = CUDABatch(device='cuda:0')
    >>> for xml in xml_files:
    ...     batch.add(xml)
    >>> results = batch.run(max_concurrent=4)

    Example (in-memory port V/I):
    -----------------------------
    >>> from openems_cuda import CUDASimulation
    >>> batch = CUDABatch(device='cuda:0')
    >>> sims = [CUDASimulation('cuda:0') for _ in range(10)]
    >>> for sim in sims:
    ...     sim.setup('sim.xml')
    ...     batch.add_mem(sim, port_nr=1)
    >>> results = batch.run_mem(max_concurrent=4, freqs=[1e9], R=50.0)
    """

    def __init__(self, device: str = "cuda:0"):
        gpu_id = int(device.split(":")[-1]) if ":" in device else 0
        self._field_runner = _backend.BatchRunner(gpu_id)
        self._mem_runner = _backend.MemBatchRunner(gpu_id)
        self._field_count = 0
        self._mem_count = 0
        self._mem_sims = []  # keep refs alive

    # ── Field-snapshot API (existing) ───────────────────────────────────────

    def add(self, config: SimConfig) -> "CUDABatch":
        """
        Queue a simulation for field-snapshot batch execution.

        Parameters
        ----------
        config : str | dict
            - str  : path to the XML file.
            - dict : {'xml': path, 'label': optional_name}
        """
        if isinstance(config, str):
            xml   = config
            label = os.path.basename(xml)
        else:
            xml   = config["xml"]
            label = config.get("label", os.path.basename(xml))

        self._field_runner.add(xml, label)
        self._field_count += 1
        return self

    def run(self, max_concurrent: int = 4) -> List[SimResult]:
        """
        Launch all queued field-snapshot simulations and block until done.

        Returns
        -------
        list[SimResult]
            One result per simulation, in submission order.
        """
        snapshots = self._field_runner.run(max_concurrent)
        return [SimResult(s) for s in snapshots]

    # ── In-memory API (new, PyTorch-style) ──────────────────────────────────

    def add_mem(self, sim, port_nr: int = 1, record_interval: int = 1,
                label: str = "") -> "CUDABatch":
        """
        Queue a CUDASimulation for in-memory batch execution.

        Parameters
        ----------
        sim : CUDASimulation
            A simulation that has already had setup() called.
        port_nr : int
            Port number to monitor (default 1).
        record_interval : int
            Record port every N timesteps.
        label : str
            Optional label for the result.
        """
        self._mem_runner.add(sim._sim, port_nr, record_interval, label)
        self._mem_sims.append(sim)  # keep Python ref alive
        self._mem_count += 1
        return self

    def run_mem(self, max_concurrent: int = 4, freqs=None, R: float = 50.0,
                signal_type: str = "pulse") -> List[Dict[str, Any]]:
        """
        Launch all queued in-memory simulations and block until done.

        Parameters
        ----------
        max_concurrent : int
            Maximum simultaneous simulations on the GPU.
        freqs : array_like or None
            Frequencies to evaluate S11/Zin (Hz).  If None, raw V/I is returned.
        R : float
            Port reference impedance for S11 calculation.
        signal_type : str
            'pulse' or 'periodic'.

        Returns
        -------
        list[dict]
            Each dict contains:
            - 'voltage', 'current' : numpy arrays [N_samples]
            - 'dt', 'nsteps', 'label'
            - If freqs is given: 's11', 'zin', 'uf_tot', 'if_tot', etc.
        """
        import numpy as np
        from openems_cuda.port import calc_lumped_port

        raw_results = self._mem_runner.run(max_concurrent)

        out = []
        for res in raw_results:
            entry = {
                "voltage": np.array(res.voltage),
                "current": np.array(res.current),
                "dt": res.dt,
                "nsteps": res.nsteps,
                "label": res.label,
            }
            if freqs is not None and len(res.voltage) > 0:
                port_data = calc_lumped_port(
                    entry["voltage"], entry["current"],
                    res.dt, R, freqs, signal_type
                )
                entry.update(port_data)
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
        return self

    def __len__(self) -> int:
        return self._field_count + self._mem_count

    def __repr__(self) -> str:
        return f"CUDABatch({self._field_count} field + {self._mem_count} mem simulations queued)"
