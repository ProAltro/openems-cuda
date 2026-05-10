#!/usr/bin/env python3
"""
test_fused_parity_uniform.py — Phase 1 verification.

Runs 4 identical simulations via the per-sim path (max_concurrent=1)
and via the fused path (max_concurrent=4), then compares field snapshots.
"""
import os, sys, shutil, tempfile
from pathlib import Path
import numpy as np

_root = Path(__file__).resolve().parent.parent.parent
for p in [
    str(_root / ".venv/lib/python3.13/site-packages"),
    str(_root / "openems-cuda/build"),
    str(_root / "openems-cuda/python"),
    str(_root),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

from openems_cuda import CUDASimulation
import pyopenems_cuda as _backend

# Use the same XML as verify.py
_verify_dir = Path(__file__).resolve().parent.parent / "verify_tmp"
_xml_path = (_verify_dir / "sim_setup.xml").resolve()

if not _xml_path.exists():
    print(f"XML not found: {_xml_path}")
    print("Run verify.py first to generate the XML.")
    sys.exit(1)

N_SIMS = 4

def run_per_sim():
    """Force max_concurrent=1 to use the per-sim engine."""
    runner = _backend.BatchRunner(0)
    for i in range(N_SIMS):
        runner.add(str(_xml_path), label=f"sim_{i}")
    return runner.run(max_concurrent=1)

def run_fused():
    """max_concurrent=4 triggers the fused path."""
    runner = _backend.BatchRunner(0)
    for i in range(N_SIMS):
        runner.add(str(_xml_path), label=f"sim_{i}")
    return runner.run(max_concurrent=4)

def main():
    print("Running per-sim reference...")
    ref = run_per_sim()
    print("Running fused batch...")
    fused = run_fused()

    assert len(ref) == N_SIMS
    assert len(fused) == N_SIMS

    max_rel = 0.0
    for i in range(N_SIMS):
        r = ref[i]
        f = fused[i]
        assert r.Nx == f.Nx and r.Ny == f.Ny and r.Nz == f.Nz
        n_elem = r.N * r.Nx * r.Ny * r.Nz

        volt_ref = np.array(r.volt_array()).flatten()
        volt_fus = np.array(f.volt_array()).flatten()
        curr_ref = np.array(r.curr_array()).flatten()
        curr_fus = np.array(f.curr_array()).flatten()

        peak_v = float(np.max(np.abs(volt_ref)))
        peak_c = float(np.max(np.abs(curr_ref)))

        diff_v = np.max(np.abs(volt_ref - volt_fus))
        diff_c = np.max(np.abs(curr_ref - curr_fus))

        print(f"  sim {i}: ref volt max={peak_v:.3e}, fused volt max={float(np.max(np.abs(volt_fus))):.3e}")
        print(f"  sim {i}: ref curr max={peak_c:.3e}, fused curr max={float(np.max(np.abs(curr_fus))):.3e}")
        print(f"  sim {i}: diff_v={diff_v:.3e}, diff_c={diff_c:.3e}")

        rel_v = diff_v / (peak_v + 1e-30) if peak_v > 0 else diff_v
        rel_c = diff_c / (peak_c + 1e-30) if peak_c > 0 else diff_c
        max_rel = max(max_rel, rel_v, rel_c)

        print(f"  sim {i}: volt rel={rel_v:.3e}, curr rel={rel_c:.3e}")

    print(f"\nMax relative error across all sims: {max_rel:.3e}")
    threshold = 1e-5
    if max_rel < threshold:
        print(f"PASS — max_rel < {threshold}")
    else:
        print(f"FAIL — max_rel >= {threshold}")
        sys.exit(1)

if __name__ == "__main__":
    main()
