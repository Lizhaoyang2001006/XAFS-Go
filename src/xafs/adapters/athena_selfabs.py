# -*- coding: utf-8 -*-
"""athena_selfabs.py -- #4.5 Booth self-absorption correction and XANES Tröger inversion (pure extraction from athena.py).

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


def _booth_mu_terms(formula: str, elem: str, edge: str, line: str, e0: float,
                    k, density: float):
    """Compute smooth mass/linear absorption coefficients (μm⁻¹) and fluorescence energy for the Booth formula.

    Returns ``(mu_t, mu_a, mu_f, e_fluor, comp)`` converted to μm⁻¹ (so α·d is dimensionless for thickness d in μm):
        - ``mu_t``: total photoabsorption coefficient.
        - ``mu_a``: absorber photoabsorption with pre-edge baseline subtracted (matching Athena/Demeter).
        - ``mu_f``: total absorption at the fluorescence line energy.

    Energy is anchored to the tabulated edge energy from xraydb (k²/K2 + E_edge + 0.1) rather than the sample E0, preventing negative μ_a when self-absorption depresses the apparent E0.
    """
    try:
        e_fluor = float(xray_line(elem, line).energy)
        e_edge = float(xray_edge(elem, edge).energy)
        energy = np.asarray(k, dtype=float) ** 2 / K2 + e_edge + 0.1
        comp = material_mu_components(formula, energy, density=density,
                                      kind="photo")
        comp_below = material_mu_components(formula, e_edge - 200.0,
                                            density=density, kind="photo")
        mu_f_cm = float(material_mu(formula, e_fluor, density=density,
                                    kind="total"))
    except Exception as exc:
        raise XAFSConfigError(
            "S4.5", f"Cannot calculate cross section for {formula} / {elem} {edge} {line}: "
                    f"{exc}") from exc
    if elem not in comp["elements"]:
        raise XAFSConfigError(
            "S4.5", f"Formula {formula} does not contain absorber {elem}; "
                    f"correction requires total sample composition, not only the active phase")

    mass = float(comp["mass"])
    mu_t_cm = np.zeros_like(energy, dtype=float)
    for el in comp["elements"]:
        stoich, atomic_mass, mu_mass = comp[el]
        mu_t_cm += (density * float(stoich) * float(atomic_mass)
                    * np.asarray(mu_mass, dtype=float) / mass)
    stoich_a, mass_a, mu_a_mass = comp[elem]
    mu_a_cm = (density * float(stoich_a) * float(mass_a)
               * np.asarray(mu_a_mass, dtype=float) / mass)
    stoich_b, mass_b, mu_b_mass = comp_below[elem]
    mu_a_below_cm = (density * float(stoich_b) * float(mass_b)
                     * float(mu_b_mass) / float(comp_below["mass"]))
    mu_a_cm = mu_a_cm - mu_a_below_cm
    if np.any(mu_a_cm <= 0):
        raise XAFSConfigError(
            "S4.5", f"{elem} pre-edge-subtracted mu_a <= 0; check E0/edge energy")
    return mu_t_cm * 1e-4, mu_a_cm * 1e-4, mu_f_cm * 1e-4, e_fluor, comp


def booth_self_absorption(chi_k: ChiK, formula: str, elem: str, edge: str,
                          line: str, e0: float, thickness_um: float,
                          density: float, anginp: float = 45.0,
                          angout: float = 45.0) -> tuple[ChiK, dict]:
    """[Implements: EQ-05] Apply fluorescence self-absorption correction in k space (Booth & Bridges, Phys. Scr. 2005, Eq. 4).

    Physics:
        Self-absorption attenuates measured fluorescence χ_exp in a k-dependent manner via:
            I_f ∝ μ_a(E) / [μ_T(E) + g·μ_f] · [1 - exp(-(μ_T/sinφ + μ_f/sinθ) d)]
        Inverts this closed-form relation to yield χ_corr(k) from χ_exp(k), μ_T, μ_a, μ_f, d, φ, and θ.

    Required inputs:
        formula: Total sample stoichiometry including matrix/diluent (e.g., Fe3O4).
        elem: Absorbing element symbol.
        edge, line: Absorption edge and fluorescence line (e.g., K/Ka, L3/La).
        thickness_um: Sample thickness in μm (thick limit exceeded beyond information depth).
        density: Effective pellet/sample density in g/cm³ (geometric, not crystallographic).
        anginp / angout: Incident and exit angles relative to the sample surface (degrees).

    Assumptions and boundaries:
        - Assumes a uniform flat sample; heterogeneity or particle effects distort effective d and ρ.
        - Uses smooth xraydb cross sections with pre-edge-subtracted μ_a anchored at E_edge + 0.1 eV.
        - Modifies amplitude only (preserves phase); returns a new ChiK without mutating inputs.
        - Does not undo self-absorption-induced E0 shifts; calibrate energy scale independently beforehand.
        - Reports ``correction_factor`` and ``reliable`` in info; unreliable parameters invalidate quantitative correction.
    """
    formula = (formula or "").strip()
    if not formula:
        raise XAFSConfigError("S4.5", "Booth self-absorption correction requires total sample formula")
    if not (thickness_um > 0):
        raise XAFSConfigError("S4.5", f"Thickness must be >0 micrometres; received {thickness_um}")
    if not (density > 0):
        raise XAFSConfigError("S4.5", f"Density must be >0 g/cm3; received {density}")
    for name, ang in (("anginp", anginp), ("angout", angout)):
        if not (0.0 < ang <= 90.0):
            raise XAFSConfigError(
                "S4.5", f"{name}={ang} degrees must be within (0, 90] relative to sample surface; "
                        f"90 degrees = normal incidence/exit)")

    mu_t, mu_a, mu_f, e_fluor, comp = _booth_mu_terms(
        formula, elem, edge, line, e0, chi_k.k, density)
    sin_phi = np.sin(np.deg2rad(anginp))
    sin_theta = np.sin(np.deg2rad(angout))
    g = sin_phi / sin_theta
    alpha = mu_t + g * mu_f
    if np.any(alpha <= 0):
        raise XAFSDataError("S4.5", "Booth correction alpha=mu_T+g*mu_f is non-positive; "
                                    "check formula/fluorescence line/energy range")
    arg = alpha * float(thickness_um) / sin_phi
    exp_neg = np.exp(-np.clip(arg, 0.0, 700.0))
    gamma = 1.0 - exp_neg
    beta = mu_a * float(thickness_um) * alpha / sin_phi * exp_neg

    chi_exp = np.asarray(chi_k.chi, dtype=float)
    chi_corr = np.array(chi_exp, dtype=float, copy=True)
    thin = arg < 1e-6


    thick = arg > 20.0
    mid = ~(thin | thick)


    if np.any(mid):
        b = beta[mid]
        a = alpha[mid]
        ma = mu_a[mid]
        gm = gamma[mid]
        ce = chi_exp[mid]
        term = gm * (a - ma * (ce + 1.0)) + b
        disc = term ** 2 + 4.0 * a * b * gm * ce
        disc = np.clip(disc, 0.0, None)
        chi_corr[mid] = (-term + np.sqrt(disc)) / (2.0 * b)


    clipped = 0
    if np.any(thick):
        denom = 1.0 - (mu_a[thick] / alpha[thick]) * (chi_exp[thick] + 1.0)
        ok = denom > 1e-6
        clipped = int(np.count_nonzero(~ok))
        chi_corr[thick] = np.where(ok, chi_exp[thick] / np.where(ok, denom, 1.0),
                                   chi_exp[thick])

    finite = np.all(np.isfinite(chi_corr))
    ratio = np.where(np.abs(chi_exp) > 1e-8, chi_corr / chi_exp, np.nan)
    ratio_finite = ratio[np.isfinite(ratio)]
    e_edge_tab = float(xray_edge(elem, edge).energy)
    e0_offset = float(e0) - e_edge_tab
    e0_warning = None
    if abs(e0_offset) > 3.0:
        e0_warning = (f"E0={e0:.2f} eV differs from tabulated {edge} edge {e_edge_tab:.2f} eV "
                      f"by {e0_offset:+.2f} eV; self-absorption may shift E0, "
                      f"calibrate with a reference foil/known edge energy before fitting")
    info = {
        "method": "Booth & Bridges 2005 Eq.4 (k-space)",
        "corrected": True,
        "formula": formula, "elem": elem, "edge": edge, "line": line,
        "thickness_um": float(thickness_um), "density": float(density),
        "anginp": float(anginp), "angout": float(angout), "g": float(g),
        "fluor_energy_eV": float(e_fluor),
        "energy_anchor_eV": e_edge_tab + 0.1,
        "e0_offset_eV": e0_offset,
        "mu_a_baseline": "subtracted (E_edge-200 eV)",
        "mu_f_cm": float(mu_f * 1e4),
        "mu_t_cm_range": [float(np.min(mu_t) * 1e4),
                          float(np.max(mu_t) * 1e4)],
        "mu_a_cm_range": [float(np.min(mu_a) * 1e4),
                          float(np.max(mu_a) * 1e4)],
        "correction_factor_median": (float(np.nanmedian(ratio_finite))
                                     if ratio_finite.size else None),
        "correction_factor_range": ([float(np.nanmin(ratio_finite)),
                                     float(np.nanmax(ratio_finite))]
                                    if ratio_finite.size else None),
        "thin_limit_points": int(np.count_nonzero(thin)),
        "thick_limit_points": int(np.count_nonzero(thick)),
        "thick_limit_clipped": clipped,
        "reliable": bool(finite and clipped == 0),
        "warning": e0_warning,
        "note": ("Booth thick/arbitrary-thickness approximation; requires a uniform sample and accurate total formula, "
                 "thickness, effective density, and angles. Changes amplitude only, not phase or E0 "
                 "(self-absorption lowers E0; calibrate with a reference foil before fitting); formula "
                 "errors enter the correction factor directly; corrected N is not free of systematic error"
                 "results."),
    }
    return ChiK(k=np.asarray(chi_k.k), chi=chi_corr,
                background=chi_k.background, mu_norm=chi_k.mu_norm,
                rbkg=chi_k.rbkg), info


def fluo_xanes_self_absorption(
        norm: NormalizedScan,
        formula: str, elem: str, edge: str, line: str,
        thickness_um: float, density: float,
        anginp: float = 45.0, angout: float = 45.0,
) -> tuple[NormalizedScan, dict]:
    """Invert fluorescence self-absorption in the XANES energy domain via the Tröger / FLUO formula (isolated from EXAFS Booth correction).

    Equations:
        μ_exp(E) = (α + 1)·μ_true(E) / (α + μ_true(E))
        μ_true(E) = α·μ_exp(E) / (α + 1 - μ_exp(E))
        α = [μ_bg(E_ref) + g·μ_f] / μ_a(E_ref),   E_ref = E0 + 50 eV,   g = sinθ_in / sinθ_out

    Modifies only NormalizedScan XANES arrays (``mu_norm`` / ``flattened``) and never alters ``ChiK``, preventing high-energy EXAFS noise amplification. Applies only to E ≥ E0 - 15 eV with μ_exp > 0, clamps denominator D = α + 1 - μ_exp ≥ 0.25·(α + 1) (setting ``reliable=False`` if triggered), and returns a new object without mutating the input.
    """
    formula = (formula or "").strip()
    if not formula:
        raise XAFSConfigError("S4.5", "XANES fluorescence self-absorption correction requires total sample formula")
    if not (thickness_um > 0):
        raise XAFSConfigError("S4.5", f"Thickness must be >0 micrometres; received {thickness_um}")
    if not (density > 0):
        raise XAFSConfigError("S4.5", f"Density must be >0 g/cm3; received {density}")
    for name, ang in (("anginp", anginp), ("angout", angout)):
        if not (0.0 < ang <= 90.0):
            raise XAFSConfigError(
                "S4.5", f"{name}={ang} degrees must be within (0, 90]")

    energy = np.asarray(norm.energy, dtype=float)
    e0 = float(norm.e0)
    e_edge_tab = float(xray_edge(elem, edge).energy)
    e_ref = e0 + 50.0

    k_ref = np.sqrt(max(K2 * (e_ref - (e_edge_tab + 0.1)), 0.0))
    mu_t, mu_a, mu_f, e_fluor, comp = _booth_mu_terms(
        formula, elem, edge, line, e0, np.asarray([k_ref], dtype=float),
        density)
    sin_phi = np.sin(np.deg2rad(anginp))
    sin_theta = np.sin(np.deg2rad(angout))
    g = sin_phi / sin_theta
    mu_bg = float(mu_t[0] - mu_a[0])
    alpha = (mu_bg + g * float(mu_f)) / float(mu_a[0])
    if not np.isfinite(alpha) or alpha <= 0:
        raise XAFSDataError(
            "S4.5", f"Troger alpha={alpha!r} is non-positive/non-finite; check formula/fluorescence line/edge")




    mu_a0 = float(mu_a[0])
    tau = float(thickness_um) * mu_a0 / sin_phi
    beta_ref = tau * (alpha + 1.0)
    c_norm = -np.expm1(-min(beta_ref, 700.0))      # C = 1−exp(−τ(α+1))
    floor = 0.25 * (alpha + 1.0)
    applied = (energy >= e0 - 15.0)
    if beta_ref < 1e-6:
        regime = "thin"
    elif beta_ref > 20.0:
        regime = "thick"
    else:
        regime = "mid"

    def _invert_thick(y):

        out = np.array(y, dtype=float, copy=True)
        y = np.asarray(y, dtype=float)
        mask = applied & (y > 0)
        if not np.any(mask):
            return out, True, 0
        denom = alpha + 1.0 - y[mask]
        n_clamped = int(np.count_nonzero(denom < floor))
        denom = np.maximum(denom, floor)
        out[mask] = alpha * y[mask] / denom
        return out, n_clamped == 0, n_clamped

    def _finite_x(k_val, brentq):



        a_tau = alpha * tau
        w_lo = a_tau

        def g(w):
            return (w - a_tau) / w * (-np.expm1(-w)) - k_val

        w_hi = w_lo * 2.0
        for _ in range(200):
            if g(w_hi) > 0.0:
                break
            w_hi *= 2.0
        else:
            return float("nan")
        w = brentq(g, w_lo, w_hi, xtol=1e-13, rtol=1e-13)
        return w / tau - alpha

    def _invert_finite(y):
        from scipy.optimize import brentq
        out = np.array(y, dtype=float, copy=True)
        y = np.asarray(y, dtype=float)
        mask = applied & (y > 0)
        if not np.any(mask):
            return out, True, 0
        ym = y[mask]
        k_arr = ym * c_norm / (alpha + 1.0)

        n_clamped = int(np.count_nonzero(k_arr > 0.75))
        k_arr = np.minimum(k_arr, 0.75)
        out[mask] = np.array([_finite_x(float(k), brentq) for k in k_arr])
        return out, n_clamped == 0, n_clamped

    if regime == "thin":

        mu_corr = np.array(norm.mu_norm, dtype=float, copy=True)
        flat_corr = (None if norm.flattened is None
                     else np.array(norm.flattened, dtype=float, copy=True))
        ok_mu = ok_flat = True
        clamp_mu = clamp_flat = 0
    else:
        _invert = _invert_thick if regime == "thick" else _invert_finite
        mu_corr, ok_mu, clamp_mu = _invert(norm.mu_norm)
        if norm.flattened is not None:
            flat_corr, ok_flat, clamp_flat = _invert(norm.flattened)
        else:
            flat_corr, ok_flat, clamp_flat = None, True, 0

    finite = bool(np.all(np.isfinite(mu_corr))
                  and (flat_corr is None or np.all(np.isfinite(flat_corr))))
    reliable = bool(ok_mu and ok_flat and finite
                    and (clamp_mu + clamp_flat) == 0)
    info = {
        "method": ("Tröger/FLUO inverse (XANES energy domain)"
                   if regime == "thick" else
                   "Tröger/FLUO finite-thickness inverse (XANES energy domain)"
                   if regime == "mid" else
                   "Tröger/FLUO thin limit (no self-absorption correction)"),
        "corrected": True,
        "xanes_corrected": True,
        "exafs_modified": False,
        "formula": formula, "elem": elem, "edge": edge, "line": line,
        "thickness_um": float(thickness_um), "density": float(density),
        "anginp": float(anginp), "angout": float(angout), "g": float(g),
        "energy_ref_eV": float(e_ref),
        "fluor_energy_eV": float(e_fluor),
        "alpha": float(alpha),
        "optical_thickness_tau": float(tau),
        "beta_ref": float(beta_ref),
        "thickness_regime": regime,
        "thin_limit_no_correction": bool(regime == "thin"),
        "denominator_floor": float(floor),
        "clamped_points": int(clamp_mu + clamp_flat),
        "applied_from_eV": float(e0 - 15.0),
        "reliable": reliable,
        "warning": (None if reliable else
                    "Troger denominator was clamped: white-line spike too strong or alpha unreliable; "
                    "corrected white-line/LCF weights are not free of systematic error"),
        "note": ("Corrects XANES only; EXAFS chi(k) requires the independent Booth correction. "
                 "Correction depends on optical thickness tau=d*mu_a/sin(phi): thin/medium/thick "
                 "(beta_ref=tau(alpha+1); <1e-6 thin sample uncorrected, >20 thick closed-form Troger, "
                 "finite thickness in between solved numerically). tau comes from real thickness/density/cross section; "
                 "never use fluorescence edge_step as optical thickness. If total formula/thickness/effective density/ "
                 "angles are unreliable, alpha and the inversion are unreliable."),
    }
    corrected = NormalizedScan(
        energy=np.array(energy, copy=True),
        mu=np.array(norm.mu, dtype=float, copy=True),
        mu_norm=mu_corr,
        pre_edge_line=np.array(norm.pre_edge_line, dtype=float, copy=True),
        edge_step=float(norm.edge_step),
        plateau=float(norm.plateau),
        e0=e0,
        flattened=(None if flat_corr is None
                   else np.asarray(flat_corr, dtype=float)))
    return corrected, info
