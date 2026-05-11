"""
port.py — Pure-numpy port parameter calculator (replicates openEMS CalcPort).

Works with time-domain voltage/current arrays obtained from
CUDASimulation.run_mem() / run_mem_auto() without any file I/O.
"""
from __future__ import annotations

import numpy as np


def dft_time2freq_batch(
    dt: float,
    vals: np.ndarray,
    freq: np.ndarray,
    signal_type: str = "pulse",
    time_offset: float = 0.0,
):
    """
    Vectorized DFT matching openEMS.utilities.DFT_time2freq.

    Parameters
    ----------
    dt : float
        Time step in seconds.
    vals : array_like
        Time-domain signals with shape ``(n_ports, n_samples)`` or ``(n_samples,)``.
    freq : 1-D array
        Target frequencies (Hz).
    signal_type : str
        'pulse' (default) or 'periodic'.
    time_offset : float
        Offset added to every sample time before the DFT. openEMS current
        probes are sampled on the magnetic half-step.

    Returns
    -------
    np.ndarray
        Spectrum with shape ``(n_ports, n_freqs)``.
    """
    vals = np.asarray(vals)
    freq = np.asarray(freq)
    if vals.ndim == 1:
        vals = vals[np.newaxis, :]
    if vals.ndim != 2:
        raise ValueError("vals must be 1-D or 2-D")
    if len(freq) == 0:
        raise ValueError("freq must be non-empty")

    n_samples = vals.shape[1]
    t = np.arange(n_samples, dtype=np.float64) * dt + float(time_offset)
    phase = np.exp(-1j * 2.0 * np.pi * freq[:, np.newaxis] * t[np.newaxis, :])
    f_val = np.asarray(vals, dtype=np.complex128) @ phase.T

    if signal_type == "pulse":
        f_val *= dt
    elif signal_type == "periodic":
        f_val /= n_samples
    else:
        raise ValueError(f'Unknown signal type: "{signal_type}"')

    return 2.0 * f_val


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
    dt = t[1] - t[0]
    return dft_time2freq_batch(dt, np.asarray(val), freq, signal_type, time_offset=float(t[0]))[0]


def calc_lumped_port_batch(
    volt_td: np.ndarray,
    curr_td: np.ndarray,
    dt: float,
    R: float,
    freqs: np.ndarray,
    signal_type: str = "pulse",
    current_time_offset: float | None = None,
):
    """
    Calculate port parameters for one or more lumped ports at once.

    ``volt_td`` and ``curr_td`` may be shaped ``(n_ports, n_samples)`` or
    ``(n_samples,)``. Returned arrays are shaped ``(n_ports, n_freqs)``.

    openEMS voltage probes are sampled at integer electric-field timesteps,
    while current probes are sampled at the magnetic half-step. File-based
    ``CalcPort`` preserves this through the time column in ``port_it_*``; the
    in-memory monitor only returns values, so apply the same half-step offset
    here by default.
    """
    volt_td = np.asarray(volt_td)
    curr_td = np.asarray(curr_td)
    freqs = np.asarray(freqs)

    if volt_td.ndim == 1:
        volt_td = volt_td[np.newaxis, :]
    if curr_td.ndim == 1:
        curr_td = curr_td[np.newaxis, :]
    if volt_td.shape != curr_td.shape:
        raise ValueError("volt_td and curr_td must have the same shape")

    if current_time_offset is None:
        current_time_offset = 0.5 * dt

    uf_tot = dft_time2freq_batch(dt, volt_td, freqs, signal_type)
    if_tot = dft_time2freq_batch(
        dt, curr_td, freqs, signal_type, time_offset=current_time_offset
    )

    uf_inc = 0.5 * (uf_tot + if_tot * R)
    if_inc = 0.5 * (if_tot + uf_tot / R)
    uf_ref = uf_tot - uf_inc
    if_ref = if_inc - if_tot

    with np.errstate(divide="ignore", invalid="ignore"):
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


def calc_lumped_port(
    volt_td: np.ndarray,
    curr_td: np.ndarray,
    dt: float,
    R: float,
    freqs: np.ndarray,
    signal_type: str = "pulse",
    current_time_offset: float | None = None,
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
    data = calc_lumped_port_batch(
        volt_td, curr_td, dt, R, freqs, signal_type, current_time_offset
    )
    return {k: v[0] for k, v in data.items()}
