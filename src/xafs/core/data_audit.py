# -*- coding: utf-8 -*-
"""data_audit.py -- XAFS preprocessing and calibration self-audit to catch silent errors.

Runs after S1-S5 reduction (Layer 4 ``core/``) without altering baseline numbers (Red Line 5), checking six common hidden faults:
    1. Unapplied ``bkg_eshift`` calibration offset in Athena ``.prj`` files.
    2. Inverted (``edge_step <= 0``) or unusually small absorption edge step.
    3. Stuck or nearly duplicated energy-grid points (``ΔE < 0.02 eV``).
    4. Normalized post-edge plateau outside or near boundaries.
    5. ``optimize_rbkg`` first-shell intrusion risk (``rbkg / r1 >= 0.78`` with inflated amplitude).
    6. High-k noise truncation recommendations (covering both multi-scan σ_μ and single-scan second-difference estimates).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _check_entry(check_id: str, severity: str, message: str,
                 plot_message: str | None = None, **extra) -> dict[str, Any]:
    item = {
        "id": check_id,
        "severity": severity,
        "message": message,
        "plot_message": plot_message or message,
    }
    if extra:
        item.update(extra)
    return item


def audit_preprocessing(res: Any, kmax_used: float | None = None) -> dict[str, Any]:
    """Execute end-to-end physical and signal self-audits on an S1-S6 ``PipelineResult``."""
    checks: list[dict[str, Any]] = []
    scans = list(getattr(res, "scans", None) or [])
    merged = getattr(res, "merged", None)
    norm = getattr(res, "norm", None)
    rbkg = getattr(res, "rbkg", None) or {}
    ft = getattr(res, "ft", None)
    snr = getattr(res, "snr", None) or {}
    alignment = getattr(res, "alignment", None)
    if alignment is None:
        alignment = ((getattr(merged, "meta", None) or {}).get("alignment")
                     if merged is not None else None)


    if isinstance(alignment, dict) and alignment.get("requested"):
        if alignment.get("ok") is not True or alignment.get("status") not in ("passed", "ok"):
            detail = str(alignment.get("reason") or alignment.get("note")
                         or alignment.get("status") or "unknown reason")
            checks.append(_check_entry(
                "alignment_unreliable", "fail",
                f"Requested energy alignment failed or was unstable: {detail}; unaligned merged spectra must not be used for quantitative CN",
                plot_message=f"Energy alignment failed: {detail}",
            ))
        elif alignment.get("mode") == "external_ref_foil":
            checks.append(_check_entry(
                "alignment_external_ref_foil", "warn",
                f"Using independent reference foil {alignment.get('reference_file') or ''} "
                f"rigid shift Delta E={alignment.get('shift_eV')} eV (non-simultaneous reference channel; "
                "per-scan monochromator drift is not removed and must be disclosed)",
                plot_message=(f"External ref foil shift {alignment.get('shift_eV')} eV "
                              "(non-simultaneous)"),
            ))

    if kmax_used is None and ft is not None:
        kmax_used = getattr(ft, "kmax", None)
    kmax_eff = float(kmax_used) if kmax_used is not None and np.isfinite(float(kmax_used)) else None


    unapplied_eshifts = []
    for idx, sc in enumerate(scans):
        meta = getattr(sc, "meta", None) or {}
        esh = meta.get("eshift")
        if esh is not None and abs(float(esh)) > 1e-3 and not meta.get("eshift_applied", False):
            lbl = meta.get("label") or meta.get("path") or f"scan_{idx}"
            unapplied_eshifts.append(f"{lbl} ({float(esh):+.3f} eV)")
    if unapplied_eshifts:
        checks.append(_check_entry(
            "prj_eshift_unapplied", "warn",
            "Athena .prj records an energy shift that was not applied: " + ", ".join(unapplied_eshifts)
            + "(verify energy-scale alignment before comparing samples/LCF)",
            plot_message=".prj eshift unapplied: " + ", ".join(unapplied_eshifts),
        ))


    if norm is not None:
        step = float(getattr(norm, "edge_step", np.nan))
        if np.isfinite(step) and step <= 0.0:
            checks.append(_check_entry(
                "step_polarity", "fail",
                f"Edge step Delta mu0={step:.4g} <= 0: possible transmission/fluorescence mode or I0/It channel reversal",
                plot_message=f"Edge step dmu0={step:.4g} <= 0 (check polarity)",
            ))
        elif np.isfinite(step) and step < 0.05:
            checks.append(_check_entry(
                "low_edge_step", "warn",
                f"Low edge step (Delta mu0={step:.4f} < 0.05): ultra-dilute sample; review high-k noise truncation carefully",
                plot_message=f"Low edge step dmu0={step:.4f} < 0.05 (dilute)",
            ))


        plat = float(getattr(norm, "plateau", np.nan))
        e0_val = float(getattr(norm, "e0", np.nan))
        e_arr = np.asarray(getattr(norm, "energy", []), dtype=float)
        if not np.isfinite(plat):
            checks.append(_check_entry(
                "normalization_plateau", "fail",
                f"Post-edge normalization plateau missing or non-finite (plateau={plat!r}); cannot verify",
                plot_message=f"Plateau={plat!r} is non-finite",
            ))
        else:
            if not (0.85 <= plat <= 1.15):
                checks.append(_check_entry(
                    "normalization_plateau", "fail",
                    f"Post-edge normalization plateau {plat:.3f} outside [0.85, 1.15]",
                    plot_message=f"Plateau={plat:.3f} outside [0.85, 1.15]",
                ))
            elif plat > 1.09 or plat < 0.90:
                span = float(np.nanmax(e_arr) - e0_val) if (e_arr.size and np.isfinite(e0_val)) else 0.0
                hint = ("; sufficient trailing data exist, consider post_window=(150, 780)"
                        if span >= 780.0 else "")
                checks.append(_check_entry(
                    "normalization_plateau_edge", "warn",
                    f"Post-edge plateau={plat:.3f} near the [0.85, 1.15] gate boundary{hint}",
                    plot_message=f"Plateau={plat:.3f} near [0.85, 1.15] edge",
                ))


    if merged is not None and getattr(merged, "energy", None) is not None:
        e_m = np.asarray(merged.energy, dtype=float)
        if e_m.size >= 5:
            de = np.diff(e_m)
            n_tiny = int(np.sum((de >= 0.0) & (de < 0.02)))
            if n_tiny >= 2:
                checks.append(_check_entry(
                    "energy_tiny_steps", "warn",
                    f"Energy axis has {n_tiny} tiny steps (Delta E<0.02 eV) that may affect derivative E0/smoothing",
                    plot_message=f"Energy grid has {n_tiny} tiny steps (<0.02 eV)",
                ))


    safe_rbkg_hint = rbkg.get("safe_rbkg_hint")
    if rbkg.get("intrusion_risk") and rbkg.get("intrusion_warning"):
        hint_s = f" -> try {float(safe_rbkg_hint):.2f}" if safe_rbkg_hint is not None else ""
        r_val = rbkg.get("rbkg")
        checks.append(_check_entry(
            "rbkg_first_shell_intrusion", "warn",
            str(rbkg["intrusion_warning"]),
            plot_message=f"Rbkg={float(r_val):.2f} near shell-1{hint_s}" if r_val is not None else "Rbkg near shell-1",
            safe_rbkg_hint=safe_rbkg_hint,
        ))


    k_snr2 = snr.get("k_snr2")
    snr_source = "multi_scan_sigma_mu"
    single_est = snr.get("single_scan_estimate") or {}
    if k_snr2 is None and single_est.get("k_snr2") is not None:
        k_snr2 = single_est.get("k_snr2")
        snr_source = "single_scan_2nd_diff"

    rec_kmax = None
    if k_snr2 is not None and kmax_eff is not None and float(k_snr2) < kmax_eff - 0.3:
        rec_kmax = float(np.floor(float(k_snr2) * 2.0) / 2.0)
        checks.append(_check_entry(
            "high_k_noise_cutoff", "warn",
            f"High-k SNR falls below 2 near k={float(k_snr2):.1f} A^-1 ({snr_source}),"
            f"below the current fit/FT limit kmax={kmax_eff:.1f}; consider tightening to kmax<={rec_kmax:.1f} Å⁻¹",
            plot_message=f"High-k SNR<2 at k={float(k_snr2):.1f} (use kmax<={rec_kmax:.1f})",
            recommended_kmax=rec_kmax,
            k_snr2=float(k_snr2),
            snr_source=snr_source,
        ))
    elif single_est.get("tail_rise_ratio") is not None and float(single_est["tail_rise_ratio"]) >= 0.90:
        tail_hf = single_est.get("tail_hf_ratio")
        rel_kmax = single_est.get("reliable_kmax")
        noisy_hf = (tail_hf is None or float(tail_hf) >= 0.20)
        low_rel = (rel_kmax is None or float(rel_kmax) < 13.0)
        if noisy_hf and low_rel and (kmax_eff is None or kmax_eff > 10.5):
            checks.append(_check_entry(
                "high_k_tail_amplification", "warn",
                f"Tail k^w chi(k) amplitude rises instead of decaying (tail/mid={float(single_est['tail_rise_ratio']):.2f}),"
                "beware high-k fluorescence noise; review a cut-off near 10.5 A^-1",
                plot_message=f"High-k tail rise ({float(single_est['tail_rise_ratio']):.2f}); check kmax<=10.5",
                recommended_kmax=10.5,
            ))

    fails = [c["message"] for c in checks if c["severity"] == "fail"]
    warnings = [c["message"] for c in checks if c["severity"] == "warn"]
    plot_fails = [c["plot_message"] for c in checks if c["severity"] == "fail"]
    plot_warnings = [c["plot_message"] for c in checks if c["severity"] == "warn"]
    status = "fail" if fails else ("warn" if warnings else "ok")
    return {
        "status": status,
        "checks": checks,
        "fails": fails,
        "warnings": warnings,
        "plot_fails": plot_fails,
        "plot_warnings": plot_warnings,
        "recommended_kmax": rec_kmax,
        "safe_rbkg_hint": float(safe_rbkg_hint) if safe_rbkg_hint is not None else None,
    }
