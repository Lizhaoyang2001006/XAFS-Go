# -*- coding: utf-8 -*-
"""athena_norm.py -- #2 E0 determination and #3 normalization, MBACK, XANES features, and peak deconvolution (pure extraction from athena.py).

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


def find_e0_derivative_max(energy, mu, lo, hi, smooth_eV: float = 2.0) -> float:
    """Find the energy at the maximum of the first derivative dμ/dE.

    Equation:
        E0 = argmax_E (dμ/dE),   E ∈ [lo, hi]

    Resamples onto a uniform 0.1 eV grid before differentiating and smooths with ``uniform_filter1d(mode="nearest")``. Avoids ``np.convolve(mode="same")``, whose zero padding creates artificial derivative spikes at the window boundaries.
    """
    from scipy.ndimage import uniform_filter1d

    grid = np.arange(lo, hi, 0.1)
    resampled = np.interp(grid, energy, mu)
    size = max(int(round(smooth_eV / 0.1)), 1)
    if size > 1:
        resampled = uniform_filter1d(resampled, size=size, mode="nearest")
    derivative = np.gradient(resampled, grid)
    return float(grid[int(np.argmax(derivative))])


def find_e0_half_height(energy, mu, e0_guess: float, window_eV: float = 80.0) -> float:
    """Find the energy where the normalized absorption μ_norm equals 0.5 (half-height E0).

    Equation:
        μ_norm(E0) = 0.5,   μ_norm = (μ - y_pre) / Δμ

    Requires prior normalization because raw μ depends on sample thickness and dilution. Resolves circularity via a two-stage procedure: normalize first with the derivative-peak E0, then locate the half-height crossing.
    """
    from larch.xafs import pre_edge

    provisional = Group(energy=energy, mu=mu)
    pre_edge(provisional, e0=e0_guess, pre1=-150, pre2=-30,
             norm1=150, norm2=600, nnorm=2)

    mask = ((provisional.energy >= e0_guess - window_eV)
            & (provisional.energy <= e0_guess + window_eV))
    e = np.asarray(provisional.energy)[mask]
    y = np.asarray(provisional.norm)[mask]
    if len(e) < 4:
        return float(e0_guess)

    diff = y - 0.5
    crossings = np.where((diff[:-1] < 0) & (diff[1:] >= 0))[0]
    if len(crossings) == 0:
        return float(e0_guess)
    i = int(crossings[0])
    return float(e[i] + (0.5 - y[i]) * (e[i + 1] - e[i]) / (y[i + 1] - y[i]))


def classify_reference_channel(scan) -> dict:
    """Determine whether a reference channel can independently calibrate energy from acquisition topology.

    Standard tandem transmission topology:
        I0 -> sample -> It -> reference foil -> Ir
        μ_sample(E) = ln(I0/It),   μ_ref(E) = ln(It/Ir)

    Independence is judged strictly from hardware/header metadata rather than circular edge-shift heuristics:
        1. Both It and Ir must be present (without It, Ir measures the sample itself).
        2. Ir must not be a constant scalar multiple of It (indicating no intervening foil).
        3. Explicit metadata declaring identical sample and reference absorbers marks it non-independent.

    Returns:
        Dict with keys ``present``, ``topology``, ``independent``, ``mu_ref``, ``reason``, and ``ref_element``.
    """
    meta = scan.meta or {}
    out = {"present": scan.iref is not None, "topology": "absent",
           "independent": False, "mu_ref": None,
           "reason": "no reference channel (Ir)",
           "ref_element": meta.get("reference_element")}
    if scan.iref is None:
        return out
    if scan.it is None:
        out["topology"] = "two_chamber_no_it"
        out["reason"] = ("Only I0/Ir without It: Ir is the sample transmission detector, "
                         "so ln(I0/Ir) is sample mu, not an independent reference foil")
        return out

    it = np.asarray(scan.it, dtype=float)
    iref = np.asarray(scan.iref, dtype=float)
    out["topology"] = "series_3ch"
    if meta.get("reference_same_absorber"):
        out["reason"] = "Header marks reference and sample as the same absorber; not an independent reference"
        return out
    if np.any(it <= 0) or np.any(iref <= 0):
        out["reason"] = "It/Ir contains non-positive values; cannot compute reference absorption ln(It/Ir)"
        return out
    ratio = iref / it
    rel_var = float(np.ptp(ratio) / max(abs(float(np.median(ratio))), 1e-12))
    if rel_var < 1e-6:
        out["reason"] = "Ir and It are proportional (no foil absorption variation); reference channel is not independent"
        return out

    out["mu_ref"] = np.log(it / iref)
    out["independent"] = True
    out["reason"] = ("Series three-chamber topology I0->sample->It->reference foil->Ir, "
                     "mu_ref=ln(It/Ir) isolates reference-foil absorption")
    return out


def determine_e0(scan, method: str = "derivative", manual_e0: float | None = None,
                 guess: float | None = None) -> dict:
    """Determine the sample absorption-edge energy E0 alongside the reference channel edge energy for cross-checking.

    Methods:
        "derivative": First-derivative maximum (default).
        "half_height": Normalized μ_norm = 0.5 crossing.
        "manual": User-supplied energy with range validation.

    Returns:
        Dict containing ``e0_sample`` (k-axis zero), ``e0_reference`` (drift check only, never shifts k-axis), and ``e0_derivative_peak``.
    """
    if scan.mu is None:
        raise XAFSDataError("S2", "Missing mu(E); cannot determine E0")
    energy = np.asarray(scan.energy)
    mu = np.asarray(scan.mu)

    nominal = guess or scan.meta.get("e0_nominal")
    if nominal is None:
        raise XAFSConfigError(
            "S2", "Cannot determine edge-search window: no e0_nominal header and no absorber "
                  "(absorber lookup) or edge-energy guess; element information is required for S2")
    lo, hi = nominal - 30, nominal + 50

    out = {"e0_nominal": scan.meta.get("e0_nominal"), "e0_guess": nominal}
    e0_deriv = find_e0_derivative_max(energy, mu, lo, hi)
    out["e0_derivative_peak"] = e0_deriv

    method = (method or "derivative").lower()
    if method == "manual":
        if manual_e0 is None:
            raise XAFSConfigError("S2", "method='manual' but manual_e0 was not supplied")
        if not (energy.min() <= manual_e0 <= energy.max()):
            raise XAFSConfigError(
                "S2", f"manual_e0={manual_e0} is outside data range "
                      f"{energy.min():.0f}–{energy.max():.0f}")
        out["e0_sample"] = float(manual_e0)
        out["e0_method"] = "manual"
    elif method == "half_height":
        out["e0_sample"] = find_e0_half_height(energy, mu, e0_deriv)
        out["e0_method"] = "half_height"
    elif method == "derivative":
        out["e0_sample"] = e0_deriv
        out["e0_method"] = "derivative"
    else:
        raise XAFSConfigError(
            "S2", f"Unknown method={method}; choices: derivative / half_height / manual")

    if scan.iref is not None:
        ref = classify_reference_channel(scan)
        out["reference_topology"] = ref["topology"]
        out["reference_independent"] = ref["independent"]
        if ref["ref_element"] is not None:
            out["reference_element"] = ref["ref_element"]
        if ref["independent"]:

            e0_ref = find_e0_derivative_max(energy, ref["mu_ref"], lo, hi)
            out["e0_reference"] = e0_ref
            out["chemical_shift"] = out["e0_sample"] - e0_ref
        else:
            out["e0_reference"] = None
            out["reference_warning"] = ref["reason"]
    return out


# ================================================================

# ================================================================

def fit_linear_pre_edge(energy, mu, e0: float, pre_window=(-150, -30)):
    """Fit a linear pre-edge baseline y_pre(E) = a·E + b via least squares over [E0 + pre_lo, E0 + pre_hi].

    Returns ``(a, b, y_pre_array)``.
    """
    mask = ((energy >= e0 + pre_window[0]) & (energy <= e0 + pre_window[1]))
    if mask.sum() < 4:
        raise XAFSDataError(
            "S3", f"Only {int(mask.sum())} pre-edge points; insufficient for linear fitting; "
                  f"widen pre_window or check data start")
    slope, intercept = np.polyfit(energy[mask], mu[mask], 1)
    return float(slope), float(intercept), slope * energy + intercept


def compute_edge_step(energy, mu, pre_line, e0: float, post_window=(150, 600)) -> float:
    """Compute the absorption edge step Δμ as the median of μ(E) - y_pre(E) over [E0 + post_lo, E0 + post_hi]. Uses the median to reduce sensitivity to residual EXAFS oscillations."""
    mask = ((energy >= e0 + post_window[0]) & (energy <= e0 + post_window[1]))
    if mask.sum() < 4:
        raise XAFSDataError(
            "S3", f"Only {int(mask.sum())} post-edge points; cannot determine edge step")
    return float(np.median(mu[mask] - pre_line[mask]))


def normalize_absorption(scan, e0: float, pre_window=(-150, -30),
                         post_window=(150, 600), engine: str = "larch") -> NormalizedScan:
    """Normalize the absorption spectrum: μ_norm(E) = (μ(E) - y_pre(E)) / Δμ.

    Removes pre-edge thickness/matrix absorption and scales the edge step to unity so spectra of different concentrations can be compared directly.
    """
    energy = np.asarray(scan.energy)
    mu = np.asarray(scan.mu)

    if engine == "larch":



        from larch.xafs import pre_edge
        g = Group(energy=energy, mu=mu)
        pre_edge(g, e0=e0, pre1=pre_window[0], pre2=pre_window[1],
                 norm1=post_window[0], norm2=post_window[1], nnorm=2)
        if (g.edge_step is None or not np.isfinite(float(g.edge_step))
                or float(g.edge_step) <= 0):
            raise XAFSDataError(
                "S3", f"larch pre_edge returned Delta mu = {g.edge_step!r} <= 0 or non-finite; "
                      f"edge-step direction is abnormal; check data or use engine='native'")
        plateau_mask = ((energy > e0 + 200)
                        & (energy < e0 + min(post_window[1], 600)))
        plateau = (float(np.mean(np.asarray(g.norm)[plateau_mask]))
                   if np.any(plateau_mask) else float("nan"))



        flat = np.asarray(getattr(g, "flat", g.norm), dtype=float).copy()
        flat = _renormalize_flat_plateau(energy, flat, e0)
        return NormalizedScan(energy=np.asarray(g.energy), mu=np.asarray(g.mu),
                              mu_norm=np.asarray(g.norm),
                              pre_edge_line=np.asarray(g.pre_edge),
                              edge_step=float(g.edge_step),
                              plateau=plateau, e0=float(e0),
                              flattened=flat)

    _, _, pre_line = fit_linear_pre_edge(energy, mu, e0, pre_window)
    edge_step = compute_edge_step(energy, mu, pre_line, e0, post_window)
    if edge_step <= 0:
        raise XAFSDataError("S3", f"Delta mu = {edge_step:.4g} <= 0; edge-step direction is abnormal")
    mu_norm = (mu - pre_line) / edge_step

    plateau_mask = (energy > e0 + 200) & (energy < e0 + min(post_window[1], 600))
    plateau = float(np.mean(mu_norm[plateau_mask])) if plateau_mask.any() else np.nan

    flat = _flatten_post_edge(energy, mu_norm, e0, post_window)
    return NormalizedScan(energy=energy, mu=mu, mu_norm=mu_norm,
                          pre_edge_line=pre_line, edge_step=edge_step,
                          plateau=plateau, e0=float(e0), flattened=flat)


def normalize_mback(scan, e0: float, elem: str, edge: str = "K",
                    pre_window=(-200, -30), post_window=(60, 150),
                    fit_order: int = 2) -> NormalizedScan:
    """B10-1: Cromer-Liberman (MBACK) normalization for short post-edge windows (60-150 eV).

    Standard polynomial post-edge extrapolation can bias the plateau by > 10% on short windows. MBACK scales the spectrum against a theoretical cross section μ_th from ``xraydb.mu_elam`` plus a low-order baseline:

        μ_meas(E) ≈ a·μ_th(E) + b0 + b1·(E - E0) + ...
        μ_norm(E) = (μ_meas(E) - B(E)) / (a·Δμ_th),   Δμ_th = μ_th(E0+50) - μ_th(E0-50)

    Validation:
        - Requires ≥ 3 points in both pre-edge and post-edge windows (else ``XAFSDataError``).
        - Rejects ``a <= 0`` or ``a·Δμ_th <= 0`` (inverted edge polarity).

    Args:
        fit_order: Baseline polynomial order (1 = constant, 2 = linear, default 2).
    """
    energy = np.asarray(scan.energy, dtype=float)
    mu = np.asarray(scan.mu, dtype=float)
    if energy.ndim != 1 or energy.shape != mu.shape:
        raise XAFSDataError(
            "S3", f"MBACK input lengths differ: E={energy.shape}, mu={mu.shape}")
    if not (np.all(np.isfinite(energy)) and np.all(np.isfinite(mu))):
        raise XAFSDataError("S3", "MBACK input energy or mu contains non-finite values (NaN/Inf)")
    e0 = float(e0)
    elem = str(elem)
    mu_th = np.asarray(mu_elam(elem, energy), dtype=float)
    if energy.size < 8 or not np.all(np.isfinite(mu_th)):
        raise XAFSDataError("S3", f"MBACK theoretical cross sections unavailable for element {elem}")

    pre = ((energy >= e0 + float(pre_window[0]))
           & (energy <= e0 + float(pre_window[1])))
    post = ((energy >= e0 + float(post_window[0]))
            & (energy <= e0 + float(post_window[1])))
    if int(pre.sum()) < 3 or int(post.sum()) < 3:
        raise XAFSDataError(
            "S3", f"Insufficient MBACK window points: pre-edge {int(pre.sum())}, "
                  f"post-edge {int(post.sum())} (each requires >=3)")

    mask = pre | post
    x = energy[mask] - e0
    order = max(1, int(fit_order))

    cols = [mu_th[mask]] + [x ** p for p in range(order)]
    design = np.column_stack(cols)
    coef, _, rank, _ = np.linalg.lstsq(design, mu[mask], rcond=None)
    if rank < design.shape[1]:
        raise XAFSDataError(
            "S3", f"MBACK design matrix is rank-deficient (rank={rank}/{design.shape[1]}); "
                  f"theoretical cross sections and polynomial are collinear in the window")
    a = float(coef[0])
    base_coef = np.asarray(coef[1:], dtype=float)
    baseline = np.zeros_like(energy)
    for p, c in enumerate(base_coef):
        baseline += c * (energy - e0) ** p

    if not np.isfinite(a) or a <= 0:
        raise XAFSDataError(
            "S3", f"MBACK amplitude factor a={a:.4g} <= 0: measured spectrum and {elem} theoretical cross sections "
                  f"have inconsistent edge-step direction; normalization refused")

    jump_pair = np.asarray(mu_elam(elem, np.array([e0 + 50.0, e0 - 50.0])),
                           dtype=float)
    jump = float(jump_pair[0] - jump_pair[1])
    edge_step = a * jump
    if not np.isfinite(edge_step) or edge_step <= 0:
        raise XAFSDataError(
            "S3", f"MBACK edge step a*Delta mu_th={edge_step:.4g} <= 0; normalization refused")

    mu_norm = (mu - baseline) / edge_step
    plateau_mask = ((energy >= e0 + float(post_window[0]))
                    & (energy <= e0 + float(post_window[1])))
    plateau = (float(np.mean(mu_norm[plateau_mask]))
               if plateau_mask.any() else float("nan"))
    flat = _flatten_post_edge(
        energy, mu_norm, e0,
        (float(post_window[0]), max(float(post_window[1]), 300.0)))
    mback = {
        "a": a,
        "b": float(base_coef[0]) if base_coef.size else 0.0,
        "baseline_coeffs": [float(c) for c in base_coef],
        "theory_edge_step": float(jump),
        "edge_step": float(edge_step),
        "post_window": [float(post_window[0]), float(post_window[1])],
        "pre_window": [float(pre_window[0]), float(pre_window[1])],
        "element": elem,
        "edge": str(edge),
        "fit_order": order,
    }
    return NormalizedScan(energy=energy, mu=mu, mu_norm=mu_norm,
                          pre_edge_line=baseline, edge_step=float(edge_step),
                          plateau=plateau, e0=e0, flattened=flat,
                          engine="mback", mback=mback)


def _renormalize_flat_plateau(energy, flat, e0: float):
    """Rescale the post-edge plateau center of a flattened spectrum to 1.0 without altering E < E0."""
    energy = np.asarray(energy, dtype=float)
    out = np.asarray(flat, dtype=float).copy()
    sel = energy >= e0
    for lo, hi in ((100.0, 400.0), (30.0, 600.0)):
        mask = (energy >= e0 + lo) & (energy <= e0 + hi)
        if int(mask.sum()) >= 5:
            scale = float(np.mean(out[mask]))
            if np.isfinite(scale) and scale > 1e-6:
                out[sel] = out[sel] / scale
            break
    return out


def _flatten_post_edge(energy, mu_norm, e0: float,
                       post_window=(150, 600)):
    """Native flattening branch: subtract a quadratic post-edge polynomial from μ_norm for E ≥ E0 (leaving E < E0 unchanged) and normalize the plateau to 1.0. Fitting μ_norm rather than raw μ keeps the E0 extrapolation consistent with Athena's flattened convention."""
    energy = np.asarray(energy, dtype=float)
    mu_norm = np.asarray(mu_norm, dtype=float)
    out = mu_norm.copy()
    sel = energy >= e0
    mask = ((energy >= e0 + post_window[0])
            & (energy <= e0 + post_window[1]))
    if int(mask.sum()) >= 5:
        coef = np.polyfit(energy[mask], mu_norm[mask], 2)
        post = np.polyval(coef, energy)
        base = float(np.polyval(coef, e0))
        out[sel] = mu_norm[sel] - (post[sel] - base)
    return _renormalize_flat_plateau(energy, out, e0)


def fit_whiteline_area(norm: NormalizedScan,
                       window: tuple[float, float] = (-6.0, 40.0)) -> dict:
    """B9-2: Extract the net white-line area by fitting an arctangent edge step plus a Pseudo-Voigt peak.

    Model:
        μ(E) = b0 + b1(E - E0) + h·[1/2 + arctan((E - E0)/w)/π] + PV(E; A, E_wl, γ, η)

    Here ``A`` is the integrated net white-line area in eV (for edge-step-normalized μ_norm; multiply by ``edge_step`` to recover raw μ·eV). Returns ``reliable=False`` with zero area if fewer than 8 points lie in the window or fitting fails.
    """
    from scipy.optimize import least_squares

    energy = np.asarray(norm.energy, dtype=float)
    y_all = (np.asarray(norm.flattened, dtype=float)
             if norm.flattened is not None
             else np.asarray(norm.mu_norm, dtype=float))
    e0 = float(norm.e0)
    emin, emax = e0 + float(window[0]), e0 + float(window[1])
    sel = (energy >= emin) & (energy <= emax)
    E, y = energy[sel], y_all[sel]
    out = {
        "white_line_area": 0.0,
        "white_line_area_norm": 0.0,
        "whiteline_peak_height": 0.0,
        "white_line_energy": None,
        "r_factor": None,
        "reliable": False,
        "window_eV": [float(emin), float(emax)],
        "note": "",
    }
    if E.size < 8:
        out["note"] = f"White-line window has only {E.size} points (<8); safely downgraded"
        return out

    y_max = float(np.max(y))
    y_min = float(np.min(y))
    span = max(y_max - y_min, 1e-9)
    edge0 = float(np.median(y[:max(3, E.size // 10)]))

    tail = float(np.median(y[-max(3, E.size // 10):]))
    h0 = max(tail - edge0, 0.05 * span)
    i_max = int(np.argmax(y))
    A0 = max(0.2 * span * 3.0, 1e-6)
    x0 = np.array([edge0, 0.0, h0, 1.5, A0, float(E[i_max]), 1.5, 0.5])

    def _model(p):
        b0, b1, h, w, A, ec, gam, eta = p
        step = h * (0.5 + np.arctan((E - e0) / max(w, 1e-6)) / np.pi)
        return (b0 + b1 * (E - e0) + step
                + _pseudo_voigt_area(E, A, ec, gam, eta))

    lb = [-np.inf, -np.inf, 0.0, 0.2, 0.0, e0 - 8.0, 0.3, 0.0]
    ub = [np.inf, np.inf, 3.0 * span, 15.0, 50.0 * span * max(emax - emin, 1.0),
          e0 + 20.0, 10.0, 1.0]
    try:
        sol = least_squares(lambda p: _model(p) - y, np.clip(x0, lb, ub),
                            bounds=(lb, ub), max_nfev=40000)
        p = np.asarray(sol.x, dtype=float)
        resid = _model(p) - y
    except Exception as exc:
        out["note"] = f"White-line fit failed: {exc}"
        return out

    b0, b1, h, w, A, ec, gam, eta = [float(v) for v in p]
    if not (np.all(np.isfinite(p)) and A >= 0 and h >= 0):
        out["note"] = "White-line fit produced nonphysical parameters (negative/non-finite area or step)"
        return out
    pv_at_center = float(_pseudo_voigt_area(
        np.array([ec]), A, ec, gam, eta)[0])
    denom = float(np.sum((y - np.mean(y)) ** 2))
    out.update({
        "white_line_area": float(A * float(norm.edge_step)),
        "white_line_area_norm": float(A),
        "whiteline_peak_height": pv_at_center,
        "white_line_energy": ec,
        "r_factor": (float(np.sum(resid ** 2) / denom)
                     if denom > 0 else None),
        "reliable": True,
        "note": "",
        "edge_step_fit": h,
        "edge_width_eV": w,
    })
    return out


def extract_xanes_features(norm: NormalizedScan,
                           e0_nominal: float | None = None,
                           edge: str = "K",
                           absorber: str | None = None) -> dict:
    """B2-1: Extract quantitative XANES descriptors and rising-edge derivative-doublet (shoulder) diagnostics.

    Prefers ``norm.flattened``, falling back to ``mu_norm``. All windows are anchored to the sample E0 and returned as JSON-serializable scalars.

    Shoulder / doublet criterion:
        1. Compute the smoothed first derivative on the rising edge E ∈ [E0 - 5, E_WL] with μ_flat ∈ [0.15, 0.85].
        2. Detect ≥ 2 local maxima separated by ≥ 1.5 eV with secondary peak ≥ 0.35x primary.
        3. Flag ``e0_jump_risk=True`` if secondary ≥ 0.70x primary (indicating E0 may jump 3-6 eV between inflection points).
    """
    energy = np.asarray(norm.energy, dtype=float)
    e0 = float(norm.e0)
    mu_flat = norm.flattened if norm.flattened is not None else norm.mu_norm
    mu_flat = np.asarray(mu_flat, dtype=float)
    if energy.shape != mu_flat.shape:
        raise XAFSConfigError(
            "S3", f"XANES feature extraction lengths differ: E={energy.shape}, mu={mu_flat.shape}")

    out = {
        "e_half_height": None,
        "half_height_shift": None,
        "white_line_energy": None,
        "white_line_height": None,
        "pre_edge_peak_energy": None,
        "pre_edge_peak_height": 0.0,
        "pre_edge_area": 0.0,
        "pre_edge_centroid": None,
        "pre_edge_voigt_area": 0.0,
        "pre_edge_n_peaks": 0,
        "pre_edge_voigt_r_factor": None,
        "neck_shoulder_present": False,
        "neck_shoulder_energy": None,
        "derivative_split_eV": 0.0,
        "e0_jump_risk": False,
        "derivative_peaks_eV": [],
        "derivative_peak_heights": [],
    }


    wl_mask = (energy >= e0 - 2.0) & (energy <= e0 + 30.0)
    if wl_mask.any():
        idx = int(np.argmax(mu_flat[wl_mask]))
        out["white_line_energy"] = float(energy[wl_mask][idx])
        out["white_line_height"] = float(mu_flat[wl_mask][idx])


    hh_mask = (energy >= e0 - 15.0) & (energy <= e0 + 20.0)
    E_h, mu_h = energy[hh_mask], mu_flat[hh_mask]
    above = np.flatnonzero(mu_h >= 0.5)
    if above.size:
        j = int(above[0])
        if j == 0:
            e_half = float(E_h[0])
        else:
            y0, y1 = float(mu_h[j - 1]), float(mu_h[j])
            if abs(y1 - y0) < 1e-12:
                e_half = float(E_h[j])
            else:
                frac = (0.5 - y0) / (y1 - y0)
                e_half = float(E_h[j - 1] + frac * (E_h[j] - E_h[j - 1]))
        out["e_half_height"] = e_half
        if e0_nominal is not None:
            out["half_height_shift"] = float(e_half - e0_nominal)

    edge_type = str(edge or "K").strip().upper()
    out["edge_type"] = edge_type
    if absorber is not None:
        out["absorber"] = str(absorber)
    is_l_edge = edge_type.startswith("L")

    if is_l_edge:


        wl = fit_whiteline_area(norm)
        for key in [k for k in out if k.startswith("pre_edge_")]:
            out.pop(key, None)
        out.update({
            "white_line_area": float(wl.get("white_line_area") or 0.0),
            "white_line_area_norm": float(wl.get("white_line_area_norm") or 0.0),
            "whiteline_peak_height": float(wl.get("whiteline_peak_height") or 0.0),
            "white_line_fit_r_factor": wl.get("r_factor"),
            "white_line_fit_reliable": bool(wl.get("reliable")),
            "white_line_fit_note": wl.get("note", ""),
        })
        if wl.get("white_line_energy") is not None:
            out["white_line_energy"] = float(wl["white_line_energy"])
            out["white_line_height"] = float(
                wl.get("whiteline_peak_height") or out["white_line_height"] or 0.0)
        return out


    pre_mask = (energy >= e0 - 12.0) & (energy <= e0 - 2.0)
    if int(pre_mask.sum()) >= 3:
        Ep, mp = energy[pre_mask], mu_flat[pre_mask]
        if Ep[-1] > Ep[0]:
            baseline = mp[0] + (mp[-1] - mp[0]) * (Ep - Ep[0]) / (Ep[-1] - Ep[0])
        else:
            baseline = np.zeros_like(mp)
        resid = mp - baseline
        k = int(np.argmax(resid))
        out["pre_edge_peak_energy"] = float(Ep[k])
        out["pre_edge_peak_height"] = float(max(0.0, resid[k]))
        positive = np.maximum(resid, 0.0)
        trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        out["pre_edge_area"] = float(max(0.0, trapz(positive, Ep)))


    try:
        vor = fit_pre_edge_peaks(norm)
    except (XAFSError, ValueError, FloatingPointError):
        vor = None
    if vor and vor.get("n_peaks", 0) >= 1 \
            and vor.get("centroid_energy") is not None:
        out["pre_edge_centroid"] = float(vor["centroid_energy"])
        out["pre_edge_voigt_area"] = float(vor["total_area"])
        out["pre_edge_n_peaks"] = int(vor["n_peaks"])
        out["pre_edge_voigt_r_factor"] = vor.get("r_factor")
    else:

        out["pre_edge_centroid"] = out["pre_edge_peak_energy"]


    wl_e = out["white_line_energy"]
    rise_hi = float(wl_e) if wl_e is not None else e0 + 30.0
    rise_mask = ((energy >= e0 - 5.0) & (energy <= rise_hi)
                 & (mu_flat >= 0.15) & (mu_flat <= 0.85))
    Er, mr = energy[rise_mask], mu_flat[rise_mask]
    if len(Er) >= 7:

        order = np.argsort(Er)
        Er, mr = Er[order], mr[order]
        Er, uniq_idx = np.unique(Er, return_index=True)
        mr = mr[uniq_idx]
        dE = float(np.median(np.diff(Er))) if len(Er) > 1 else 0.0
        if np.isfinite(dE) and dE > 0:
            D1 = np.gradient(mr, Er)
            from scipy.signal import find_peaks, savgol_filter
            npts = int(round(1.5 / dE))
            npts = max(5, npts)
            if npts % 2 == 0:
                npts += 1
            if npts > len(Er):
                npts = len(Er) if len(Er) % 2 == 1 else len(Er) - 1
            if npts >= 5 and npts > 3:
                D1 = savgol_filter(D1, npts, 3)
            peaks, _ = find_peaks(D1, distance=max(1, int(1.5 / dE)))
            if len(peaks):
                heights = D1[peaks]
                main_h = float(np.max(heights))
                if main_h > 0:
                    sig = [int(p) for p, h in zip(peaks, heights)
                           if float(h) >= 0.35 * main_h]
                    out["derivative_peaks_eV"] = [
                        float(Er[p]) for p in sorted(sig, key=lambda q: Er[q])]
                    out["derivative_peak_heights"] = [
                        float(D1[p]) for p in sorted(sig, key=lambda q: Er[q])]
                    if len(sig) >= 2:
                        top = sorted(sig, key=lambda p: D1[p],
                                     reverse=True)[:2]
                        e_sorted = sorted(float(Er[p]) for p in top)
                        h_sorted = sorted(float(D1[p]) for p in top)
                        split = e_sorted[1] - e_sorted[0]
                        if split >= 1.5:
                            out["neck_shoulder_present"] = True
                            out["neck_shoulder_energy"] = e_sorted[0]
                            out["derivative_split_eV"] = float(split)
                            hmax = max(h_sorted)
                            out["e0_jump_risk"] = bool(
                                hmax > 0 and min(h_sorted) >= 0.70 * hmax)
    return out


# ================================================================

# ================================================================

def _pseudo_voigt_area(E, A: float, E_c: float, gamma: float,
                       eta: float) -> np.ndarray:
    """Evaluate an area-normalized Pseudo-Voigt profile (A is integrated area, units y·eV)."""
    E = np.asarray(E, dtype=float)
    x = E - float(E_c)
    lor = (float(gamma) / np.pi) / (x ** 2 + float(gamma) ** 2)
    gau = (np.sqrt(np.log(2.0)) / (float(gamma) * np.sqrt(np.pi))
           * np.exp(-np.log(2.0) * (x / float(gamma)) ** 2))
    return float(A) * (float(eta) * lor + (1.0 - float(eta)) * gau)


def fit_pre_edge_peaks(
        norm: NormalizedScan,
        window: tuple[float, float] = (-14.0, -2.0),
        max_peaks: int = 2,
) -> dict:
    """Subtract the main-edge Lorentzian tail baseline and deconvolve pre-edge peaks with Pseudo-Voigt functions (Wilke centroid method).

    Baseline model (fitted strictly on 1.5 eV boundary bands at each end of the window to avoid absorbing the peaks):
        B(E) = a + b·(E - E0) + c / ((E - (E0 + 2))² + 3²),   c ≥ 0

    Two-peak acceptance criterion:
        RSS₂ < 0.70 · RSS₁, peak separation ≥ 0.8 eV, and minor peak area ≥ 10% of the major peak.

    Returns:
        Dict with ``centroid_energy``, ``total_area``, ``n_peaks``, ``peaks``, ``r_factor``, ``baseline``, ``residual``, and ``reliable``. Area-weighted centroid E_c = Σ A_k E_k / Σ A_k; falls back to the largest peak center with ``reliable=False`` if total area is zero.
    """
    from scipy.optimize import least_squares

    energy = np.asarray(norm.energy, dtype=float)
    y_all = (np.asarray(norm.flattened, dtype=float)
             if norm.flattened is not None
             else np.asarray(norm.mu_norm, dtype=float))
    e0 = float(norm.e0)
    emin, emax = e0 + float(window[0]), e0 + float(window[1])
    if emax <= emin:
        raise XAFSConfigError(
            "S3", f"Invalid pre-edge window: [{window[0]}, {window[1]}] eV")
    sel = (energy >= emin) & (energy <= emax)
    E = energy[sel]
    y = y_all[sel]
    out = {
        "centroid_energy": None, "total_area": 0.0, "n_peaks": 0,
        "peaks": [], "r_factor": None, "baseline": None, "residual": None,
        "reliable": False, "window_eV": [float(emin), float(emax)],
        "note": "",
    }
    if E.size < 6:
        out["note"] = f"Pre-edge window has only {E.size} points (<6); safely downgraded"
        return out


    band = (((E >= emin) & (E <= min(emin + 1.5, emax)))
            | ((E >= max(emax - 1.5, emin)) & (E <= emax)))
    Eb, yb = E[band], y[band]
    e_edge_tail = e0 + 2.0
    gamma0 = 3.0

    def _baseline(p, x):
        return p[0] + p[1] * (x - e0) + p[2] / ((x - e_edge_tail) ** 2
                                                + gamma0 ** 2)

    if Eb.size >= 4:
        x0 = np.array([float(np.median(yb)), 0.0, 0.0])
        try:
            bl = least_squares(
                lambda p: _baseline(p, Eb) - yb, x0,
                bounds=([-np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf]),
                max_nfev=20000)
            base = _baseline(bl.x, E)
            if not np.all(np.isfinite(base)):
                raise ValueError("baseline non-finite")
        except Exception:
            coef = np.polyfit(Eb, yb, 1)
            base = np.polyval(coef, E)
    else:
        coef = np.polyfit(E, y, 1)
        base = np.polyval(coef, E)
    y_net = np.maximum(y - base, 0.0)
    out["baseline"] = base
    if float(np.max(y_net)) <= 1e-12:
        out["note"] = "No pre-edge peak signal after baseline subtraction"
        return out

    dE = float(np.median(np.diff(E))) if E.size > 1 else 0.0
    if not np.isfinite(dE) or dE <= 0:
        out["note"] = "Energy grid is non-monotonic; cannot fit peaks"
        return out

    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ec_lo, ec_hi = emin + 0.5, emax - 0.5
    a_max = max(float(_trapz(y_net, E)) * 5.0, 1e-6)

    def _fit_n(n_peaks, starts):
        best = None
        for x0 in starts:
            def fun(p):
                model = np.zeros_like(E)
                for k in range(n_peaks):
                    off = 4 * k
                    model = model + _pseudo_voigt_area(
                        E, p[off], p[off + 1], p[off + 2], p[off + 3])
                return model - y_net
            lb, ub = [], []
            for _ in range(n_peaks):
                lb.extend([0.0, ec_lo, 0.4, 0.0])
                ub.extend([a_max, ec_hi, 2.5, 1.0])
            try:
                sol = least_squares(fun, np.clip(x0, lb, ub),
                                    bounds=(lb, ub), max_nfev=40000)
            except Exception:
                continue
            rss = float(np.sum(sol.fun ** 2))
            if best is None or rss < best[0]:
                best = (rss, np.asarray(sol.x, dtype=float))
        return best


    i_max = int(np.argmax(y_net))
    area_total = float(_trapz(y_net, E))
    gamma_init = 1.0
    x1 = [area_total, float(E[i_max]), gamma_init, 0.5]
    fit1 = _fit_n(1, [x1])
    if fit1 is None:
        out["note"] = "Single-peak fit did not converge"
        return out
    rss1, p1 = fit1

    best_n, best_p, best_rss = 1, p1, rss1
    if max_peaks >= 2:

        from scipy.signal import find_peaks
        peak_idx, _ = find_peaks(y_net, prominence=1e-12)
        c_main = float(p1[1])
        cand = [int(i) for i in peak_idx
                if abs(float(E[int(i)]) - c_main) >= 0.8]
        if cand:
            c_second = float(E[max(cand, key=lambda i: y_net[i])])
        else:
            far = np.abs(E - c_main) >= 0.8
            c_second = (float(E[far][int(np.argmax(y_net[far]))])
                        if np.any(far) else c_main + 1.0)
        h_main = float(np.interp(c_main, E, y_net))
        h_second = float(np.interp(c_second, E, y_net))
        frac = h_second / (h_main + h_second) if (h_main + h_second) > 0 else 0.5
        area_second = area_total * max(0.05, min(0.95, frac))
        area_main = max(area_total - area_second, 1e-9)
        starts = [
            [area_main, c_main, 1.0, 0.5, area_second, c_second, 1.0, 0.5],
            [area_second, c_second, 1.0, 0.5, area_main, c_main, 1.0, 0.5],
            [area_main * 0.7, c_main, 0.8, 0.5,
             area_second * 1.3, c_second, 1.2, 0.5],
        ]
        fit2 = _fit_n(2, starts)
        if fit2 is not None:
            rss2, p2 = fit2
            centers = [float(p2[1]), float(p2[5])]
            areas = [abs(float(p2[0])), abs(float(p2[4]))]
            sep = abs(centers[0] - centers[1])
            ratio = min(areas) / max(max(areas), 1e-12)
            if rss2 < 0.70 * rss1 and sep >= 0.8 and ratio >= 0.10:
                best_n, best_p, best_rss = 2, p2, rss2

    peaks = []
    for k in range(best_n):
        off = 4 * k
        peaks.append({"area": float(abs(best_p[off])),
                      "center": float(best_p[off + 1]),
                      "hwhm": float(best_p[off + 2]),
                      "eta": float(best_p[off + 3])})
    peaks.sort(key=lambda p: p["center"])
    model = np.zeros_like(E)
    for p in peaks:
        model = model + _pseudo_voigt_area(
            E, p["area"], p["center"], p["hwhm"], p["eta"])
    denom_rss = float(np.sum(y_net ** 2))
    total_area = float(sum(p["area"] for p in peaks))
    if total_area > 0:
        centroid = float(sum(p["area"] * p["center"] for p in peaks)
                         / total_area)
        reliable = True
        note = ""
    else:
        centroid = float(peaks[0]["center"]) if peaks else None
        reliable = False
        note = "Total fitted peak area is zero; centroid falls back to maximum-peak centre"
    out.update({
        "centroid_energy": centroid,
        "total_area": total_area,
        "n_peaks": int(best_n),
        "peaks": peaks,
        "r_factor": (float(best_rss / denom_rss)
                     if denom_rss > 0 else None),
        "model": model,
        "residual": y_net - model,
        "reliable": bool(reliable),
        "note": note,
    })
    return out
