#!/usr/bin/env python3
"""Quick test: per-sim GPU vs fused GPU with early stopping enabled."""
import os, sys, tempfile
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
from sim.constants import END_CRITERIA_DB, MAX_TIMESTEPS, WAVELENGTH_M, Z_REF
from sim.geometries import DipoleParams, build_dipole
from sim.mesh import build_dipole_mesh
from sim.dataset import tier1_dipole_configs
from CSXCAD import ContinuousStructure
from openEMS.openEMS import openEMS
from openEMS.physical_constants import C0

F0 = C0 / WAVELENGTH_M
FC = F0 * 0.15

cfgs = tier1_dipole_configs(n_configs=1, wavelength=WAVELENGTH_M)
cfg = cfgs[0]
d = cfg.spacing_lambda * WAVELENGTH_M
arm = cfg.arm_length_lambda * WAVELENGTH_M
radius = cfg.wire_radius_lambda * WAVELENGTH_M
positions = [(-d / 2, 0.0), (+d / 2, 0.0)]

xmls = []
for active_idx in range(2):
    ax, ay = positions[active_idx]
    active = DipoleParams(arm_length=arm, wire_radius=radius, pos_x=ax, pos_y=ay)
    passive_list = [
        DipoleParams(arm_length=arm, wire_radius=radius, pos_x=px, pos_y=py)
        for j, (px, py) in enumerate(positions) if j != active_idx
    ]

    csx = ContinuousStructure()
    fdtd = openEMS(NrTS=MAX_TIMESTEPS, EndCriteria=10 ** (END_CRITERIA_DB / 10))
    fdtd.SetCSX(csx)
    fdtd.SetGaussExcite(F0, FC)
    fdtd.SetBoundaryCond(["MUR"] * 6)
    build_dipole_mesh(csx, active, passive_list, wavelength=WAVELENGTH_M)
    port_start, port_stop = build_dipole(csx, active, wavelength=WAVELENGTH_M, pec_name="dipole_active")
    grid = csx.GetGrid()
    for coord, axis in [(port_start[0], 'x'), (port_stop[0], 'x'),
                        (port_start[1], 'y'), (port_stop[1], 'y'),
                        (port_start[2], 'z'), (port_stop[2], 'z')]:
        grid.AddLine(axis, coord)
    fdtd.AddLumpedPort(1, Z_REF, port_start, port_stop, "x", 1.0, priority=5, edges2grid='yz')
    for i, p in enumerate(passive_list):
        build_dipole(csx, p, wavelength=WAVELENGTH_M, pec_name=f"dipole_passive_{i}")

    tmp = Path(tempfile.mktemp(suffix=".xml"))
    csx.Write2XML(str(tmp))
    csx_text = tmp.read_text()
    tmp.unlink()
    if csx_text.startswith("<?xml"):
        csx_text = csx_text[csx_text.index("?>") + 2:].strip()

    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
        "<openEMS>\n"
        f'  <FDTD NumberOfTimesteps="{MAX_TIMESTEPS}" endCriteria="{10 ** (END_CRITERIA_DB / 10):.6e}"'
        '  OverSampling="173" TimeStepMethod="3">\n'
        f'    <Excitation Type="0" f0="{F0:.6e}" fc="{FC:.6e}"/>\n'
        '    <BoundaryCond xmin="MUR" xmax="MUR" ymin="MUR"'
        '    ymax="MUR" zmin="MUR" zmax="MUR"/>\n'
        "  </FDTD>\n"
        f"  {csx_text}\n"
        "</openEMS>\n"
    )
    xmls.append(xml)

def run(max_concurrent):
    batch = CUDABatch(device="cuda:0")
    sims = []
    for i in range(4):
        sim = CUDASimulation(device="cuda:0")
        xml_path = Path(tempfile.mktemp(suffix=".xml"))
        xml_path.write_text(xmls[i % 2])
        sim.setup(str(xml_path))
        batch.add_mem(sim, port_nr=1, record_interval=1, label=f"sim_{i}")
        sims.append(sim)
    return batch.run_mem(max_concurrent=max_concurrent)

print("Running per-sim (max_concurrent=1)...")
ref = run(1)
print("Running fused (max_concurrent=4)...")
fused = run(4)

for i in range(4):
    r = ref[i]
    f = fused[i]
    print(f"  sim {i}: ref_nsteps={r['nsteps']} fus_nsteps={f['nsteps']}")
    v_ref = np.array(r["voltage"])
    v_fus = np.array(f["voltage"])
    i_ref = np.array(r["current"])
    i_fus = np.array(f["current"])
    print(f"    shapes: v_ref={v_ref.shape} v_fus={v_fus.shape}")
    peak_v = float(np.max(np.abs(v_ref)))
    peak_i = float(np.max(np.abs(i_ref)))
    diff_v = np.max(np.abs(v_ref - v_fus))
    diff_i = np.max(np.abs(i_ref - i_fus))
    rel_v = diff_v / (peak_v + 1e-30) if peak_v > 0 else diff_v
    rel_i = diff_i / (peak_i + 1e-30) if peak_i > 0 else diff_i
    print(f"    volt_rel={rel_v:.3e} curr_rel={rel_i:.3e}")
    if rel_v > 1e-5 or rel_i > 1e-5:
        print("    MISMATCH!")
