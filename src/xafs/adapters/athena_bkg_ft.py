# -*- coding: utf-8 -*-
"""athena_bkg_ft.py -- #4 Background subtraction, #5 Rbkg optimization, and #6 Fourier transform (pure extraction from athena.py).

Pure structural split: function bodies match the original athena.py verbatim with no logic changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from larch import Group
from larch.xafs import autobk
from xraydb import (material_mu, material_mu_components, mu_elam, xray_edge,
                    xray_line)

import xafs_io
from xafs_core import (K2, BackFourierTransform, ChiK, FourierTransform,
                       NormalizedScan, RawScan, XAFSConfigError, XAFSDataError)


def wave_number(energy, e0: float) -> np.ndarray:
    """[Implements: EQ-01]
    Compute the photoelectron wavenumber k.

    Equation:
        k = sqrt(2·m_e·(E - E0) / ħ²) = sqrt(K2 · (E - E0)) ≈ 0.5123 · sqrt(E - E0)

    Units: E in eV, k in Å⁻¹. Returns 0 for E < E0.
    """
    return np.sqrt(np.maximum(K2 * (np.asarray(energy) - e0), 0.0))


def extract_chi_k(norm: NormalizedScan, rbkg: float = 1.2, kweight: int = 2,
                  chi_std=None, k_std=None, clamp_lo: float | None = None,
                  clamp_hi: float | None = None) -> ChiK:
    """Subtract the atomic background μ₀(k) to extract the EXAFS oscillation χ(k).

    Equation:
        μ_norm(k) = χ(k) + μ₀(k),   χ = F⁻¹{ R > Rbkg } F[μ_norm]

    Rbkg is typically 0.5-0.7 times the first-shell apparent peak position: larger Rbkg reduces R < 1 Å leakage but can attenuate real first-shell signal. Delegates to larch's standard AUTOBK implementation rather than a custom filter for numerical stability.

    Optional B10-1 prior and clamp controls (default off for backward compatibility):
        chi_std / k_std: Standard spectrum prior protecting genuine low-R components.
        clamp_lo / clamp_hi: End-point spline clamping weights in [0, 1].
        If the installed larch version lacks these kwargs, degrades explicitly to un-priored AUTOBK and leaves ``ChiK.chi_std_used = False``.
    """
    def _run(extra: dict):
        g = Group(energy=np.asarray(norm.energy, dtype=float),
                  mu=np.asarray(norm.mu_norm, dtype=float))
        g.norm = np.asarray(norm.mu_norm, dtype=float)
        g.e0 = float(norm.e0)
        g.edge_step = 1.0
        autobk(g, rbkg=rbkg, kweight=kweight, e0=norm.e0, **extra)
        return g

    extra: dict = {}
    priors_requested = any(v is not None for v in
                           (chi_std, k_std, clamp_lo, clamp_hi))
    if chi_std is not None or k_std is not None:
        if chi_std is None or k_std is None:
            raise XAFSConfigError(
                "S5", "chi_std and k_std must be supplied together (a prior spectrum needs its own k axis)")
        chi_std_arr = np.asarray(chi_std, dtype=float)
        k_std_arr = np.asarray(k_std, dtype=float)
        if chi_std_arr.ndim != 1 or k_std_arr.ndim != 1:
            raise XAFSConfigError("S5", "chi_std/k_std must be 1D arrays")
        if chi_std_arr.size != k_std_arr.size or chi_std_arr.size < 4:
            raise XAFSConfigError(
                "S5", f"chi_std/k_std lengths differ or are too short: "
                      f"{chi_std_arr.size} vs {k_std_arr.size}")
        if not (np.all(np.isfinite(chi_std_arr))
                and np.all(np.isfinite(k_std_arr))):
            raise XAFSConfigError("S5", "chi_std/k_std contain non-finite values")
        extra["chi_std"] = chi_std_arr
        extra["k_std"] = k_std_arr
    if clamp_lo is not None:
        extra["clamp_lo"] = float(clamp_lo)
    if clamp_hi is not None:
        extra["clamp_hi"] = float(clamp_hi)

    degraded = False
    try:
        g = _run(extra)
    except TypeError:
        if not priors_requested:
            raise

        degraded = True
        g = _run({})

    return ChiK(k=np.asarray(g.k), chi=np.asarray(g.chi),
                background=np.asarray(g.bkg), mu_norm=np.asarray(g.norm),
                rbkg=float(rbkg),
                chi_std_used=bool("chi_std" in extra and not degraded),
                clamp_lo=(float(clamp_lo) if clamp_lo is not None
                          and not degraded else None),
                clamp_hi=(float(clamp_hi) if clamp_hi is not None
                          and not degraded else None))


def high_k_snr(chi_k: ChiK, sigma_mu=None, edge_step: float | None = None,
               kweight: int = 2) -> dict:
    """B9-2: Estimate high-k signal-to-noise ratio and reliable k_max from μ(E) noise.

    Converts noise via ``σ_χ(k) = σ_μ / |edge_step|`` (scalar or point-wise array) and computes the signal envelope using a rolling RMS of χ(k) (window ≈ 0.8 Å⁻¹). The first point where ``snr_k < 2`` for 3 consecutive samples defines ``k_snr2``.

    Degrades honestly when ``sigma_mu`` is absent by returning ``snr_k=None`` and ``k_snr2=None`` with an explanatory ``reason``.
    """
    k = np.asarray(chi_k.k, dtype=float)
    chi = np.asarray(chi_k.chi, dtype=float)
    out = {"snr_k": None, "k_snr2": None, "reliable_kmax": None,
           "sigma_chi": None, "reason": "", "window_A": None}
    if sigma_mu is None:
        out["reason"] = ("sigma_mu not provided: cannot estimate mu(E) noise, "
                         "no SNR criterion generated")
        return out
    if edge_step is None:
        edge_step = 1.0
        out["reason"] = ("edge_step not provided: interpreting normalized spectrum as edge_step=1 "
                         "sigma_mu")
    edge_step = float(edge_step)
    if not np.isfinite(edge_step) or abs(edge_step) < 1e-12:
        raise XAFSConfigError(
            "S5", f"edge_step={edge_step:.4g} cannot be used for noise conversion")
    sig = np.asarray(sigma_mu, dtype=float)
    if sig.ndim == 0:
        sigma_chi = np.full_like(k, float(sig) / abs(edge_step))
    elif sig.ndim == 1 and sig.size == k.size:
        sigma_chi = sig / abs(edge_step)
    else:
        raise XAFSConfigError(
            "S5", f"sigma_mu must be scalar or length {k.size} matching k, "
                  f"received shape={sig.shape}; energy-grid resampling is not guessed")
    if not np.all(np.isfinite(sigma_chi)) or np.any(sigma_chi < 0):
        raise XAFSConfigError("S5", "sigma_mu must be finite and non-negative")



    if np.all(sigma_chi == 0):
        out["sigma_chi"] = 0.0
        out["reason"] = ("Zero noise (sigma_mu=0): SNR=signal/0 undefined; no criterion generated "
                         "(noiseless data or identical scans)")
        return out
    out["sigma_chi"] = float(np.median(sigma_chi))

    dk = float(np.median(np.diff(k))) if k.size > 1 else 0.05
    if not np.isfinite(dk) or dk <= 0:
        raise XAFSConfigError("S5", "k grid is non-monotonic; cannot compute rolling SNR")
    nwin = int(round(0.8 / dk))
    nwin = max(3, nwin if nwin % 2 == 1 else nwin + 1)
    nwin = min(nwin, k.size if k.size % 2 == 1 else k.size - 1)
    if nwin < 3:
        raise XAFSConfigError("S5", f"Too few k points {k.size} (need >=4)")
    out["window_A"] = float(nwin * dk)
    half = nwin // 2
    padded = np.pad(chi, half, mode="edge")
    local_ms = np.array([
        np.mean(padded[i:i + nwin] ** 2) for i in range(k.size)])
    envelope = np.sqrt(np.maximum(local_ms, 0.0))


    with np.errstate(divide="ignore", invalid="ignore"):
        snr = envelope / sigma_chi
    out["snr_k"] = snr

    below = snr < 2.0
    k_snr2 = None
    for i in range(max(0, below.size - 2)):
        if below[i] and below[i + 1] and below[i + 2]:
            k_snr2 = float(k[i])
            break
    out["k_snr2"] = k_snr2
    out["reliable_kmax"] = (k_snr2 if k_snr2 is not None
                            else float(k.max()))
    if k_snr2 is None and not out["reason"]:
        out["reason"] = "Rolling SNR is >=2 across the full k range"
    return out


def estimate_single_scan_kmax(chi_k: ChiK, edge_step: float | None = None,
                              kweight: int = 2) -> dict:
    """Estimate white noise and reliable k_max for a single scan lacking multi-scan σ_μ using high-k second differences.

    On a Δk ≈ 0.05 Å⁻¹ grid, physical EXAFS oscillations (R ≤ 6 Å) span ≥ 10 points per cycle, so the second difference Δ²χ = χ_{i+1} - 2χ_i + χ_{i-1} suppresses slow signal while satisfying std(Δ²χ) = √6 · σ_χ for white noise. Delegates to ``high_k_snr`` to determine ``k_snr2``.
    """
    k = np.asarray(chi_k.k, dtype=float)
    chi = np.asarray(chi_k.chi, dtype=float)
    out = {
        "method": "single_scan_2nd_diff",
        "sigma_chi_est": None,
        "k_snr2": None,
        "reliable_kmax": None,
        "tail_rise_ratio": None,
        "tail_hf_ratio": None,
        "reason": "",
    }
    if k.size < 20 or chi.size != k.size:
        out["reason"] = "Too few k points to estimate single-scan high-k noise"
        return out
    m_tail = k >= 7.5
    if int(np.sum(m_tail)) < 12:
        m_tail = k >= max(4.0, 0.5 * float(np.nanmax(k)))
    if int(np.sum(m_tail)) < 12:
        out["reason"] = "Fewer than 12 valid high-k points; skipping single-scan noise estimate"
        return out

    d2 = np.diff(chi[m_tail], 2)
    med = float(np.median(d2))
    mad = float(np.median(np.abs(d2 - med)))
    sigma_chi_est = mad / (0.67448975 * float(np.sqrt(6.0)))
    out["sigma_chi_est"] = float(sigma_chi_est)
    if sigma_chi_est <= 0.0:
        out["reason"] = "Zero high-frequency second-difference noise (very smooth/noiseless data)"
        return out

    step = abs(float(edge_step)) if edge_step is not None and abs(float(edge_step)) > 1e-12 else 1.0
    snr = high_k_snr(chi_k, sigma_mu=sigma_chi_est * step, edge_step=step, kweight=kweight)
    out["k_snr2"] = snr.get("k_snr2")
    out["reliable_kmax"] = snr.get("reliable_kmax")
    out["reason"] = snr.get("reason") or "Single-scan high-k second-difference SNR estimate complete"

    m_mid = (k >= 4.5) & (k <= 7.5)
    k_hi = min(float(np.nanmax(k)) - 0.15, 12.5)
    m_end = (k >= max(8.5, k_hi - 2.0)) & (k <= k_hi)
    if np.any(m_mid) and np.any(m_end):
        kw_chi_end = (k[m_end] ** kweight) * chi[m_end]
        rms_mid = float(np.sqrt(np.mean(((k[m_mid] ** kweight) * chi[m_mid]) ** 2)))
        rms_end = float(np.sqrt(np.mean(kw_chi_end ** 2)))
        if rms_mid > 0:
            out["tail_rise_ratio"] = float(rms_end / rms_mid)
        if int(np.sum(m_end)) >= 6 and rms_end > 0:
            d2_end = np.diff(kw_chi_end, 2)
            out["tail_hf_ratio"] = float(np.std(d2_end) / (np.sqrt(6.0) * rms_end))
    return out


def measure_shell_metrics(chi_k: ChiK, kmin=3.0, kmax=12.0, kweight=2):
    """Measure first-shell and low-R leakage metrics from a single Fourier transform.

    Returns:
        Dict with ``r1`` (first-peak position, Å), ``amplitude`` (first-peak height), ``leakage`` (max |χ(R)| for R < 0.8 Å), and ``ratio`` (leakage / amplitude).
    """
    ft = ft_to_r_space(chi_k.k, chi_k.chi, None, kmin, kmax, kweight)
    mag = ft.magnitude



    shell = (ft.r > 1.0) & (ft.r < 2.6)
    r1 = float(ft.r[shell][np.argmax(mag[shell])]) if shell.any() else np.nan
    amplitude = float(mag[shell].max()) if shell.any() else 0.0

    low = ft.r < 0.8
    leakage = float(mag[low].max()) if low.any() else 0.0
    return {"r1": r1, "amplitude": amplitude, "leakage": leakage,
            "ratio": leakage / amplitude if amplitude > 0 else np.inf}


def optimize_rbkg(norm: NormalizedScan, rbkg_range=(0.7, 1.6), n_grid=10,
                  kmin=3.0, kmax=12.0, kweight=2, leak_veto=0.20):
    """Optimize Rbkg over a candidate grid using a multiplicative score.

    Criterion:
        score = (1 - low_R_leakage_ratio) · (main_peak_amplitude / max_grid_amplitude)
        veto: candidates with low_R_leakage_ratio > 0.20 are rejected.

    Avoids simple peak-height maximization, which behaves non-monotonically across Rbkg and can select values with excessive low-R leakage.

    Returns:
        Tuple ``(best_dict, full_table)``.
    """
    table = []
    for rbkg in np.linspace(rbkg_range[0], rbkg_range[1], n_grid):
        chi_k = extract_chi_k(norm, rbkg=rbkg, kweight=kweight)
        metrics = measure_shell_metrics(chi_k, kmin, kmax, kweight)
        table.append({"rbkg": float(rbkg), **metrics})

    amp_max = max(row["amplitude"] for row in table) or 1.0
    for row in table:
        row["score"] = (1.0 - min(row["ratio"], 1.0)) * (row["amplitude"] / amp_max)
        row["veto"] = bool(row["ratio"] > leak_veto)

    valid = [row for row in table if not row["veto"]]
    if valid:
        s_max = max(r["score"] for r in valid)




        tied = [r for r in valid if r["score"] >= 0.95 * s_max]
        best = min(tied, key=lambda r: r["rbkg"])
    else:
        best = min(table, key=lambda r: r["ratio"])


    scores = [row["score"] for row in table]
    valid_fraction = len(valid) / len(table)
    roughness = float(np.median(np.abs(np.diff(scores))) / (max(scores) or 1.0)) if len(scores) > 1 else 0.0
    top2 = sorted((r["score"] for r in valid), reverse=True)[:2]
    margin = float((top2[0] - top2[1]) / top2[0]) if len(top2) > 1 and top2[0] > 0 else 0.0

    if valid_fraction >= 0.6 and roughness < 0.10 and margin > 0.05:
        confidence = "high"
    elif valid_fraction >= 0.4 and roughness < 0.20:
        confidence = "medium"
    else:
        confidence = "low"

    r1_val = float(best.get("r1", np.nan))
    shell1_ratio = (float(best["rbkg"]) / r1_val
                    if (np.isfinite(r1_val) and r1_val > 0.0) else float("nan"))
    safe_hint = None
    safe_row = None
    if valid and np.isfinite(r1_val) and r1_val > 0.0:
        safe_cap = max(0.95, 0.72 * r1_val)
        safe_cands = [r for r in valid if r["rbkg"] <= safe_cap]
        if safe_cands:
            safe_band = [r for r in safe_cands if r["rbkg"] >= 0.65 * r1_val]
            pool = safe_band or safe_cands
            s_safe_max = max(r["score"] for r in pool)
            tied_safe = [r for r in pool if r["score"] >= 0.95 * s_safe_max]
            safe_row = min(tied_safe, key=lambda r: r["rbkg"])
            safe_hint = float(safe_row["rbkg"])

    intrusion_risk = bool(
        safe_row is not None
        and np.isfinite(shell1_ratio)
        and float(best["rbkg"]) >= 1.25
        and shell1_ratio >= 0.78
        and float(best["rbkg"]) - float(safe_row["rbkg"]) >= 0.20
    )
    intrusion_warning = (
        f"Rbkg={best['rbkg']:.2f} A exceeds the usual <=1.20 A limit and approaches first shell r1={r1_val:.2f} A "
        f"({shell1_ratio:.0%}); may intrude on the first-shell left foot; compare safe_rbkg={safe_hint:.2f} A"
        if intrusion_risk else None
    )

    best.update({
        "confidence": confidence,
        "confidence_metrics": {"valid_fraction": round(valid_fraction, 2),
                               "roughness": round(roughness, 3),
                               "margin": round(margin, 3)},
        "shell1_ratio": round(shell1_ratio, 3) if np.isfinite(shell1_ratio) else None,
        "safe_rbkg_hint": safe_hint,
        "intrusion_risk": intrusion_risk,
        "intrusion_warning": intrusion_warning,
    })
    return best, table


# ================================================================

# ================================================================

def back_ft_to_q_space(r, chi_r, rmin=1.0, rmax=2.3, dr=0.1) -> BackFourierTransform:
    """Compute the R-window back-Fourier transform χ(R) -> χ(q) via larch.xftr.

    Isolates shells within [rmin, rmax] using a Hanning window (transition width ``dr``) and transforms back to wavenumber space (0-30 Å⁻¹, step 0.05 Å⁻¹):

        χ(q) = ∫_{rmin}^{rmax} χ(R) · W_R(R) · e^{+2iqR} dR
    """
    r = np.asarray(r, dtype=float)
    chi_r = np.asarray(chi_r, dtype=complex)
    if r.shape != chi_r.shape:
        raise XAFSConfigError(
            "S5", f"back-FT input lengths differ: r={r.shape}, chi_r={chi_r.shape}")
    mask = (r >= rmin) & (r <= rmax)
    if int(mask.sum()) < 5:
        raise XAFSConfigError(
            "S5", f"Only {int(mask.sum())} points in back-FT R interval [{rmin},{rmax}]")
    from larch.xafs import xftr

    g = Group(r=r, chir=chi_r)
    xftr(g, rmin=float(rmin), rmax=float(rmax), dr=float(dr),
         window="hanning")
    q = np.asarray(g.q, dtype=float)
    chi_q = (np.asarray(g.chiq_re, dtype=float)
             + 1j * np.asarray(g.chiq_im, dtype=float))
    if q.shape != chi_q.shape:



        if q.size > chi_q.size and q.ndim == 1 and chi_q.ndim == 1:
            q = q[:chi_q.size]
        else:
            raise XAFSConfigError("S5", "back-FT output q and chi(q) lengths differ")
    return BackFourierTransform(
        q=q, chi_q=chi_q, rmin=float(rmin), rmax=float(rmax),
        dr=float(dr), r_window=np.asarray(g.rwin, dtype=float))


def ft_to_r_space(k, chi, r=None, kmin=3.0, kmax=12.0, kweight=2, dk=1.0,
                  rmax_out: float | None = None,
                  phase_correct=None) -> FourierTransform:

    """[Implements: EQ-03]
    Forward Fourier transform χ(k) -> χ(R) via larch.xftf.

    Equation:
        χ(R) = ∫_{kmin}^{kmax} k^n · χ(k) · W(k) · e^{-2ikR} dk

    Note:
        The phase factor must be e^{-2ikR} (matching larch.xftf), not e^{-2πikR}, which compresses the R axis by a factor of π.

    B11-1 phase correction:
        Passing ``phase_correct`` (total FEFF phase shift φ_tot(k), same length as k) multiplies χ(k) by exp(-iφ_tot) prior to transformation, shifting peak positions from apparent R toward true Reff using linearity of xftf. Defaults to None for bit-identical legacy output.

    Returns:
        FourierTransform containing complex χ(R) (real, imaginary, and magnitude).
    """
    k = np.asarray(k, dtype=float)
    chi = np.asarray(chi, dtype=float)
    if k.ndim != 1 or chi.shape != k.shape:
        raise XAFSConfigError(
            "S5", f"FT input k/chi dimensions or lengths differ: k={k.shape}, chi={chi.shape}")
    if not (np.all(np.isfinite(k)) and np.all(np.isfinite(chi))):
        raise XAFSDataError("S5", "FT input k or chi contains non-finite values (NaN/Inf)")

    mask = (k >= kmin) & (k <= kmax)
    if mask.sum() < 8:
        raise XAFSConfigError("S5", f"Only {mask.sum()} points in k interval [{kmin},{kmax}]")






    from larch import Group
    from larch.xafs import xftf

    xftf_kw = dict(kmin=kmin, kmax=kmax, kweight=kweight, dk=dk,
                   window="hanning")


    if rmax_out is not None:
        xftf_kw["rmax_out"] = float(rmax_out)

    def _one(y):
        g = Group(k=np.asarray(k), chi=np.asarray(y))
        xftf(g, **xftf_kw)
        return (np.asarray(g.chir_re) + 1j * np.asarray(g.chir_im),
                np.asarray(g.r))

    if phase_correct is None:
        chi_r, r_native = _one(chi)
    else:
        phi = np.asarray(phase_correct, dtype=float)
        if phi.ndim != 1 or phi.size != k.size:
            raise XAFSConfigError(
                "S5", f"phase_correct must match k length ({k.size}), "
                      f"received shape={phi.shape}")
        if not np.all(np.isfinite(phi)):
            raise XAFSConfigError("S5", "phase_correct contains non-finite values")
        rotated = chi * np.exp(-1j * phi)      # Re + i·Im
        ft_re, r_native = _one(np.real(rotated))
        ft_im, r_im = _one(np.imag(rotated))
        if r_im.shape != r_native.shape:
            raise XAFSConfigError("S5", "R grids differ for phase-corrected FT")
        # FT(re + i·im) = FT(re) + i·FT(im)
        chi_r = ft_re + 1j * ft_im

    return FourierTransform(r=r_native, chi_r=chi_r, kmin=float(kmin),
                            kmax=float(kmax), kweight=int(kweight), dk=float(dk))
