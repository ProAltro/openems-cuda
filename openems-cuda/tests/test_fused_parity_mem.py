#!/usr/bin/env python3
"""
test_fused_parity_mem.py — Verify fused MemBatchRunner against per-sim path.

Runs 4 identical in-memory simulations via the per-sim path (max_concurrent=1)
and via the fused path (max_concurrent=4), then compares port V/I.
"""
import os, sys, shutil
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

from openems_cuda import CUDASimulation, CUDABatch

_xml_path = Path(__file__).resolve().parent.parent / "verify_tmp" / "sim_setup.xml"
if not _xml_path.exists():
    print(f"XML not found: {_xml_path}")
    print("Run verify.py first to generate the XML.")
    sys.exit(1)

N_SIMS = 4

def run_per_sim():
    batch = CUDABatch(device="cuda:0")
    sims = []
    for i in range(N_SIMS):
        sim = CUDASimulation(device="cuda:0")
        sim.setup(str(_xml_path))
        batch.add_mem(sim, port_nr=1, record_interval=1, label=f"sim_{i}")
        sims.append(sim)
    return batch.run_mem(max_concurrent=1)

def run_fused():
    batch = CUDABatch(device="cuda:0")
    sims = []
    for i in range(N_SIMS):
        sim = CUDASimulation(device="cuda:0")
        sim.setup(str(_xml_path))
        batch.add_mem(sim, port_nr=1, record_interval=1, label=f"sim_{i}")
        sims.append(sim)
    return batch.run_mem(max_concurrent=4)

def main():
    print("Running per-sim reference...")
    ref = run_per_sim()
    print("Running fused batch...")
    fused = run_fused()

    assert len(ref) == N_SIMS
    assert len(fused) == N_SIMS

    max_rel_v = 0.0
    max_rel_i = 0.0
    for i in range(N_SIMS):
        r = ref[i]
        f = fused[i]
        assert r["nsteps"] == f["nsteps"], f"nsteps mismatch: {r['nsteps']} vs {f['nsteps']}"

        v_ref = r["voltage"]
        v_fus = f["voltage"]
        i_ref = r["current"]
        i_fus = f["current"]

        peak_v = float(np.max(np.abs(v_ref)))
        peak_i = float(np.max(np.abs(i_ref)))

        diff_v = np.max(np.abs(v_ref - v_fus))
        diff_i = np.max(np.abs(i_ref - i_fus))

        rel_v = diff_v / (peak_v + 1e-30) if peak_v > 0 else diff_v
        rel_i = diff_i / (peak_i + 1e-30) if peak_i > 0 else diff_i
        max_rel_v = max(max_rel_v, rel_v)
        max_rel_i = max(max_rel_i, rel_i)

        print(f"  sim {i}: nsteps={r['nsteps']}, volt rel={rel_v:.3e}, curr rel={rel_i:.3e}")
        if rel_v > 1e-5:
            print(f"    ref volt[:5] = {v_ref[:5]}")
            print(f"    fus volt[:5] = {v_fus[:5]}")

    print(f"\nMax relative error: volt={max_rel_v:.3e}, curr={max_rel_i:.3e}")
    threshold = 1e-5
    if max_rel_v < threshold and max_rel_i < threshold:
        print(f"PASS — both < {threshold}")
    else:
        print(f"FAIL — max_rel >= {threshold}")
        sys.exit(1)

if __name__ == "__main__":
    main()
