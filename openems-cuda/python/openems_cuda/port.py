"""
port.py — Pure-numpy port parameter calculator (replicates openEMS CalcPort).

Works with time-domain voltage/current arrays obtained from
CUDASimulation.run_mem() / run_mem_auto() without any file I/O.
"""
from __future__ import annotations

import numpy as np


def dft_time2freq(t: np.ndarray, val: np.ndarray, freq: np.ndarray, signal_type: str = "pulse"):
    """
    Discrete Fourier transform matching openEMS.utilities.DFT_time2freq.

    Parameters
    ----------
    t : 1-D array
        Time samples (seconds).
    val : 1-D array
        Time-domain signal.
    freq : 1-D array
        Target frequencies (Hz).
    signal_type : str
        'pulse' (default) or 'periodic'.

    Returns
    -------
    f_val : complex 1-D array
        Single-sided spectrum at the requested frequencies.
    """
    assert len(t) == len(val)
    assert len(freq) > 0
    f_val = np.zeros(len(freq), dtype=complex)
    for n_f, f in enumerate(freq):
        f_val[n_f] = np.sum(val * np.exp(-1j * 2.0 * np.pi * f * t))

    if signal_type == "pulse":
        f_val *= t[1] - t[0]
    elif signal_type == "periodic":
        f_val /= len(t)
    else:
        raise ValueError(f'Unknown signal type: "{signal_type}"')

    return 2.0 * f_val


def calc_lumped_port(
    volt_td: np.ndarray,
    curr_td: np.ndarray,
    dt: float,
    R: float,
    freqs: np.ndarray,
    signal_type: str = "pulse",
):
    """
    Calculate S11, Zin and other lumped-port parameters from time-domain data.

    Parameters
    ----------
    volt_td : array_like
        Port voltage time series (V).
    curr_td : array_like
        Port current time series (A).  For a line port this may be all zeros.
    dt : float
        FDTD timestep in seconds.
    R : float
        Port reference impedance in Ohms.
    freqs : array_like
        Frequencies at which to evaluate (Hz).
    signal_type : str
        'pulse' or 'periodic' — passed to DFT.

    Returns
    -------
    dict with keys:
        s11   : np.ndarray (complex) — reflection coefficient
        zin   : np.ndarray (complex) — input impedance
        uf_tot: np.ndarray (complex) — total voltage (freq domain)
        if_tot: np.ndarray (complex) — total current (freq domain)
        uf_inc: np.ndarray (complex) — incident voltage
        if_inc: np.ndarray (complex) — incident current
        uf_ref: np.ndarray (complex) — reflected voltage
        if_ref: np.ndarray (complex) — reflected current
        P_inc : np.ndarray (float)   — incident power
        P_ref : np.ndarray (float)   — reflected power
        P_acc : np.ndarray (float)   — accepted power
    """
    volt_td = np.asarray(volt_td)
    curr_td = np.asarray(curr_td)
    freqs = np.asarray(freqs)

    t = np.arange(len(volt_td)) * dt

    uf_tot = dft_time2freq(t, volt_td, freqs, signal_type)
    if_tot = dft_time2freq(t, curr_td, freqs, signal_type)

    # Incident / reflected decomposition (transmission-line analogy)
    uf_inc = 0.5 * (uf_tot + if_tot * R)
    if_inc = 0.5 * (if_tot + uf_tot / R)
    uf_ref = uf_tot - uf_inc
    if_ref = if_inc - if_tot

    # Avoid division by zero where uf_inc or if_tot are negligible
    with np.errstate(divide='ignore', invalid='ignore'):
        s11 = np.where(np.abs(uf_inc) > 1e-30, uf_ref / uf_inc, np.nan + 0j)
        zin = np.where(np.abs(if_tot) > 1e-30, uf_tot / if_tot, np.nan + 0j)

    P_inc = 0.5 * np.real(uf_inc * np.conj(if_inc))
    P_ref = 0.5 * np.real(uf_ref * np.conj(if_ref))
    P_acc = 0.5 * np.real(uf_tot * np.conj(if_tot))

    return {
        "s11": s11,
        "zin": zin,
        "uf_tot": uf_tot,
        "if_tot": if_tot,
        "uf_inc": uf_inc,
        "if_inc": if_inc,
        "uf_ref": uf_ref,
        "if_ref": if_ref,
        "P_inc": P_inc,
        "P_ref": P_ref,
        "P_acc": P_acc,
    }
