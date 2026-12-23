# -*- coding: utf-8 -*-
"""athena_merge.py -- #1 Multi-scan merging, energy alignment, deglitching, and outlier rejection (pure extraction from athena.py).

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


from athena_norm import determine_e0, normalize_absorption  # noqa: E402,F401


def align_by_reference(scans, edge_energy: float, tolerance: float = 0.2):
    """Shift scans rigidly to a common energy scale using the reference-foil edge shift.

    Equation:
        ΔE_i = E_ref_standard - E_ref_measured,i
        E_corrected = E + ΔE_i   (rigid shift, no interpolation)

    Sample and reference share the exact same ΔE. The reference channel must be verified as physically independent via acquisition topology (tandem three-chamber with both It and Ir, μ_ref = ln(It/Ir)); non-independent references are rejected rather than shifted heuristically.

    Returns:
        Tuple ``(aligned_scans, info_dict)``.
    """
    e0_refs_collected = []
    for i, scan in enumerate(scans):


        info = determine_e0(scan, guess=edge_energy)
        if info.get("e0_reference") is None:
            reason = info.get("reference_warning") or "no independent reference channel (Ir)"
            raise XAFSDataError(
                "S2", f"Scan {i+1} reference channel cannot be used for energy alignment: {reason}")
        e0_refs_collected.append(info["e0_reference"])

    e0_ref = np.asarray(e0_refs_collected)
    shifts = edge_energy - e0_ref

    aligned = []
    for scan, dE in zip(scans, shifts):
        moved = RawScan(
            energy=np.asarray(scan.energy) + dE,
            i0=scan.i0, it=scan.it, ifluor=scan.ifluor, iref=scan.iref,
            dtime=scan.dtime, mu=scan.mu, sigma_mu=scan.sigma_mu,
            meta=dict(scan.meta))
        moved._measurement_identity = xafs_io.capture_measurement_identity(scan)
        moved.meta["align_shift_eV"] = float(dE)
        aligned.append(moved)

    e0_after = np.array([determine_e0(s, guess=edge_energy)["e0_sample"]
                         for s in aligned])
    residual = float(np.std(e0_after))
    return aligned, {
        "e0_reference_per_scan": np.round(e0_ref, 3).tolist(),
        "shifts_eV": np.round(shifts, 3).tolist(),
        "e0_sample_after": np.round(e0_after, 3).tolist(),
        "residual_std_eV": round(residual, 3),
        "ok": bool(residual < tolerance),
        "note": f"Post-alignment sample edge-position standard deviation {residual:.3f} eV",
    }


def align_by_external_foil(
    scans,
    ref_scan: RawScan,
    edge_energy: float,
    *,
    max_shift_eV: float = 50.0,
    tolerance: float = 0.2,
    ref_source: str = "",
    ref_sha256: str = "",
    post_window=(150, 600),
):
    """Calibrate the sample energy scale using an independently measured external reference foil.

    Equation:
        ΔE = E_edge_tabulated - E0_foil_measured
        E_sample_corrected = E_sample + ΔE   (rigid shift, no interpolation)

    Unlike a simultaneous tandem reference channel, an external foil cannot track scan-by-scan monochromator drift; sets ``non_simultaneous_warning=True`` and rejects shifts exceeding ``max_shift_eV`` or non-finite foil E0.
    """
    edge_val = float(edge_energy)
    if not np.isfinite(edge_val) or edge_val <= 0.0:
        raise XAFSConfigError("S1.5", f"Invalid reference edge energy edge_energy={edge_energy!r}")
    if ref_scan is None or ref_scan.mu is None or len(ref_scan) < 5:
        raise XAFSDataError("S1.5", "External reference-foil spectrum missing or too few points; cannot calibrate")



    re_arr = np.asarray(ref_scan.energy, dtype=float)
    rmu_arr = np.asarray(ref_scan.mu, dtype=float)
    finite = np.isfinite(re_arr) & np.isfinite(rmu_arr)
    re_arr, rmu_arr = re_arr[finite], rmu_arr[finite]
    if re_arr.size < 5:
        raise XAFSDataError("S1.5", "Insufficient valid external reference-foil points; cannot calibrate")
    ord_r = np.argsort(re_arr)
    re_arr, rmu_arr = re_arr[ord_r], rmu_arr[ord_r]
    uniq_mask = np.r_[True, np.diff(re_arr) > 0.0]
    re_arr, rmu_arr = re_arr[uniq_mask], rmu_arr[uniq_mask]
    if re_arr.size < 5:
        raise XAFSDataError("S1.5", "Insufficient unique energy points in external reference foil; cannot calibrate")
    dmu = np.gradient(rmu_arr, re_arr)
    inner = slice(2, -2) if re_arr.size > 6 else slice(None)
    ref_e0_global = float(re_arr[inner][int(np.nanargmax(dmu[inner]))])
    ref_e0_info = determine_e0(ref_scan, method="derivative", guess=edge_val)
    ref_e0 = float(ref_e0_info.get("e0_sample", np.nan))
    if not np.isfinite(ref_e0_global) or not np.isfinite(ref_e0):
        raise XAFSDataError("S1.5", "External reference-foil derivative E0 is non-finite; cannot calibrate")
    if abs(ref_e0_global - edge_val) > float(max_shift_eV):
        raise XAFSDataError(
            "S1.5",
            f"External reference-foil main edge at {ref_e0_global:.2f} eV differs from nominal {edge_val:.2f} eV "
            f"by Delta E={edge_val - ref_e0_global:+.2f} eV, beyond limit +/-{float(max_shift_eV):.1f} eV"
            "(possible element/edge mismatch or unit error)")
    if abs(ref_e0_global - ref_e0) > 10.0:
        raise XAFSDataError(
            "S1.5",
            f"External reference-foil full-spectrum derivative peak ({ref_e0_global:.2f} eV) and nominal-window peak "
            f"({ref_e0:.2f} eV) disagree; cannot confirm edge identity")

    shift_eV = edge_val - ref_e0
    if abs(shift_eV) > float(max_shift_eV):
        raise XAFSDataError(
            "S1.5",
            f"External reference-foil E0={ref_e0:.2f} eV differs from nominal {edge_val:.2f} eV "
            f"by Delta E={shift_eV:+.2f} eV, beyond limit +/-{float(max_shift_eV):.1f} eV"
            "(possible element/edge mismatch or unit error)")


    ref_plat = float("nan")
    try:
        eff_post = post_window
        post_span = float(np.max(ref_scan.energy)) - ref_e0
        if post_span < float(post_window[0]) + 10.0 and post_span >= 45.0:
            eff_post = (
                max(25.0, min(float(post_window[0]), 0.45 * post_span)),
                max(40.0, min(float(post_window[1]), 0.95 * post_span)),
            )
        ref_norm = normalize_absorption(ref_scan, ref_e0, post_window=eff_post)
        ref_plat = float(ref_norm.plateau)
    except Exception:  # noqa: BLE001
        ref_plat = float("nan")

    aligned = []
    for scan in scans:
        moved = RawScan(
            energy=np.asarray(scan.energy, dtype=float) + shift_eV,
            i0=scan.i0, it=scan.it, ifluor=scan.ifluor, iref=scan.iref,
            dtime=scan.dtime, mu=scan.mu, sigma_mu=scan.sigma_mu,
            meta=dict(scan.meta))
        moved._measurement_identity = xafs_io.capture_measurement_identity(scan)
        moved.meta["align_shift_eV"] = float(shift_eV)
        moved.meta["align_mode"] = "external_ref_foil"
        moved.meta["align_ref_file"] = str(ref_source)
        moved.meta["align_ref_sha256"] = str(ref_sha256)
        aligned.append(moved)

    e0_after = np.array([determine_e0(s, guess=edge_val)["e0_sample"]
                         for s in aligned], dtype=float)
    residual = float(np.std(e0_after)) if e0_after.size >= 2 else 0.0
    plat_ok = bool(np.isfinite(ref_plat) and 0.85 <= ref_plat <= 1.15)
    ok = bool(residual < tolerance)
    note = (
        f"External reference-foil rigid shift Delta E={shift_eV:+.3f} eV"
        f"(E0_foil={ref_e0:.2f} → {edge_val:.2f} eV);"
        + (f"multi-scan edge residual std={residual:.3f} eV; " if e0_after.size >= 2 else "")
        + "non-simultaneous reference channel; per-scan monochromator drift cannot be removed"
    )
    return aligned, {
        "mode": "external_ref_foil",
        "reference_file": str(ref_source),
        "reference_sha256": str(ref_sha256),
        "reference_e0_eV": round(ref_e0, 4),
        "tabulated_edge_eV": round(edge_val, 4),
        "shift_eV": round(shift_eV, 4),
        "shifts_eV": [round(shift_eV, 4)] * len(aligned),
        "e0_sample_after": np.round(e0_after, 3).tolist(),
        "residual_std_eV": round(residual, 4),
        "reference_plateau": (None if not np.isfinite(ref_plat) else round(ref_plat, 4)),
        "reference_plateau_ok": plat_ok,
        "non_simultaneous_warning": True,
        "ok": ok,
        "note": note,
    }


def merge_scans(scans, reject_outliers: bool = False,
                z_threshold: float = 3.5) -> RawScan:
    """Compute the arithmetic mean across scans with optional outlier rejection and pointwise standard deviation.

    Equations:
        μ̄(E) = (1/N) Σ_i μ_i(E)
        σ_μ(E) = std_i μ_i(E)   (ddof = 1, retained scans)

    Averages directly on identical energy grids; otherwise linearly interpolates onto a common grid (cubic splines are avoided to prevent ringing across the sharp absorption edge).

    Outlier criterion (B6-1, ``reject_outliers=True`` with ≥ 3 scans):
        d_i = RMS_E[μ_i(E) - median_j μ_j(E)]
        Reject when d_i > median(d) + z·max(1.4826·MAD(d), 1e-4) and d_i > 0.02·ptp(median spectrum).
    At least 2 scans closest to the median are always retained. Default ``reject_outliers=False`` keeps energy/mu bit-identical to legacy behavior while populating ``sigma_mu`` and ``meta["merge_info"]``.
    """
    if not scans:
        raise XAFSConfigError("S1.5", "No scans available to merge")
    if any(s.mu is None for s in scans):
        raise XAFSDataError("S1.5", "A scan is missing mu(E); cannot merge")

    grids_equal = all(
        len(s.energy) == len(scans[0].energy)
        and np.allclose(s.energy, scans[0].energy)
        for s in scans)

    if grids_equal:
        energy = np.asarray(scans[0].energy)
        mu_stack = np.array([s.mu for s in scans])
        interpolated = False
    else:
        lo = max(float(s.energy.min()) for s in scans)
        hi = min(float(s.energy.max()) for s in scans)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0.2:
            raise XAFSDataError("S1", f"Multi-scan energy intervals do not overlap or are too narrow ([{lo:.2f}, {hi:.2f}] eV); cannot merge")
        energy = np.arange(lo, hi, 0.2)
        mu_stack = np.array([np.interp(energy, s.energy, s.mu) for s in scans])
        interpolated = True

    n_scan = len(scans)

    mu_mean = mu_stack.mean(axis=0)


    deviations = np.zeros(n_scan, dtype=float)
    mu_median = None
    if n_scan >= 2:
        mu_median = np.median(mu_stack, axis=0)
        deviations = np.sqrt(np.mean((mu_stack - mu_median) ** 2, axis=1))

    kept = np.ones(n_scan, dtype=bool)
    rejected_indices: list[int] = []
    if reject_outliers and n_scan >= 3:
        d_med = float(np.median(deviations))
        mad = float(np.median(np.abs(deviations - d_med)))
        robust_sigma = max(1.4826 * mad, 1e-4)
        threshold = d_med + float(z_threshold) * robust_sigma
        ptp = float(np.ptp(mu_median)) if mu_median is not None else 0.0
        for i, d_i in enumerate(deviations):
            if d_i > threshold and d_i > 0.02 * ptp:
                kept[i] = False

        if int(kept.sum()) < 2:
            order = np.argsort(deviations)[:2]
            kept[:] = False
            kept[order] = True
        rejected_indices = [int(i) for i in np.flatnonzero(~kept)]
        if rejected_indices:
            mu_mean = mu_stack[kept].mean(axis=0)

    single = n_scan == 1
    rms = [float(np.sqrt(np.mean((m - mu_mean) ** 2))) for m in mu_stack]
    if int(kept.sum()) >= 2:
        sigma_mu = np.std(mu_stack[kept], axis=0, ddof=1)
        sigma_mu = np.asarray(sigma_mu, dtype=float)
    else:
        sigma_mu = None

    meta = dict(scans[int(np.flatnonzero(kept)[0])].meta)
    meta.update({
        "n_scans": n_scan,
        "grids_identical": bool(grids_equal),
        "interpolated": interpolated,
        "scan_rms": None if single else rms,
        "repeatability_note": "single scan; repeatability cannot be assessed" if single else None,
        "merge_info": {
            "n_input": n_scan,
            "n_kept": int(kept.sum()),
            "rejected_indices": rejected_indices,
            "scan_rms_deviations": [float(v) for v in deviations],
            "z_threshold": float(z_threshold),
            "reject_outliers": bool(reject_outliers),
        },
    })








    kept_idx = np.flatnonzero(kept)

    def _avg_channel(attr):
        vals = [getattr(scans[i], attr) for i in kept_idx]
        if any(v is None for v in vals):
            return None
        if grids_equal:
            stack = np.array([np.asarray(v, dtype=float) for v in vals])
        else:
            stack = np.array([
                np.interp(energy, np.asarray(scans[i].energy, dtype=float),
                          np.asarray(v, dtype=float))
                for i, v in zip(kept_idx, vals)])
        return stack.mean(axis=0)

    i0_m = _avg_channel("i0")
    it_m = _avg_channel("it")
    if_m = _avg_channel("ifluor")
    iref_m = _avg_channel("iref")

    modes = [str((s.meta or {}).get("mode")) for s in scans]
    mode_consistent = len(set(modes)) == 1
    meta["merge_channels"] = {
        "mode": meta.get("mode"),
        "mode_consistent": mode_consistent,
        "input_modes": modes,
        "averaged": [nm for nm, arr in (("i0", i0_m), ("it", it_m),
                                        ("ifluor", if_m), ("iref", iref_m))
                     if arr is not None],
        "mu_is_mean_of_per_scan_mu": True,


        "deadtime_applied_per_scan": any(
            bool((s.meta or {}).get("deadtime_corrected")) for s in scans),
        "note": ("Intensity channels are arithmetic means of kept scans on the common grid, for provenance/reference only; "
                 "mu is the mean of per-scan mu and must not be recomputed from averaged I0/It"),
    }
    if not mode_consistent:
        meta["merge_channels"]["warning"] = (
            f"Input scans have inconsistent measurement modes {modes}; physical meaning of merged mu is questionable")

    identities = [xafs_io.measurement_identity(scans[i]) for i in kept_idx]
    modes_used = {identity[0] for identity in identities}
    is_fluorescence = (identities[0][0] if len(modes_used) == 1 else None)
    basis = ("Preserving original scan identities: " + "; ".join(identity[1] for identity in identities))
    if len(modes_used) > 1:
        basis = "Original scan measurement identities are incompatible; " + basis
    meta["merge_channels"]["retained_indices"] = [int(i) for i in kept_idx]
    meta["measurement_identity"] = {
        "is_fluorescence": is_fluorescence, "basis": basis, "stage": "retained"}
    merged = RawScan(energy=energy, mu=mu_mean, i0=i0_m, it=it_m,
                     ifluor=if_m, iref=iref_m, dtime=None,
                     sigma_mu=sigma_mu, meta=meta)
    merged._measurement_identity = (is_fluorescence, basis)
    return merged


def _copy_raw_scan(scan: RawScan) -> RawScan:
    """Deep-copy the pointwise arrays of a RawScan without sharing mutable state."""
    identity = xafs_io.capture_measurement_identity(scan)
    copied = RawScan(
        energy=np.array(scan.energy, dtype=float, copy=True),
        i0=None if scan.i0 is None else np.array(scan.i0, dtype=float, copy=True),
        it=None if scan.it is None else np.array(scan.it, dtype=float, copy=True),
        ifluor=None if scan.ifluor is None else np.array(scan.ifluor,
                                                         dtype=float, copy=True),
        iref=None if scan.iref is None else np.array(scan.iref,
                                                     dtype=float, copy=True),
        dtime=None if scan.dtime is None else np.array(scan.dtime,
                                                       dtype=float, copy=True),
        mu=None if scan.mu is None else np.array(scan.mu, dtype=float, copy=True),
        sigma_mu=(None if scan.sigma_mu is None else
                  np.array(scan.sigma_mu, dtype=float, copy=True)),
        meta=dict(scan.meta or {}),
    )
    copied._measurement_identity = identity
    return copied


def apply_deadtime_correction(scan: RawScan) -> RawScan:
    """B2-3: Pointwise fluorescence detector dead-time correction (Athena ``dtime`` convention).

        dtime >= 1.0      -> multiplicative factor: I_corr = I_raw · dtime
        0 < dtime < 1.0   -> dead-time fraction:    I_corr = I_raw / (1 - dtime)
        dtime <= 0 / NaN  -> unchanged (factor = 1)

    Updates fluorescence intensity and recomputes μ = I_f^corr / I_0 (or scales μ directly when I_f is absent). Leaves transmission scans unmodified.
    """
    out = _copy_raw_scan(scan)
    mode = (scan.meta or {}).get("mode")
    if mode not in (None, "fluor"):


        out.meta["deadtime_corrected"] = False
        out.meta["deadtime_note"] = f"mode={mode}; non-fluorescence mode, skipping dead-time correction"
        return out
    if scan.dtime is None:
        if (scan.meta or {}).get("deadtime_corrected"):
            out.meta["deadtime_corrected"] = True
            out.meta["deadtime_note"] = "MCA channel-level dead time already corrected (no per-point dtime column)"
        else:
            out.meta["deadtime_corrected"] = False
            out.meta["deadtime_note"] = "no dtime column"
        return out
    d = np.asarray(scan.dtime, dtype=float)
    if d.ndim == 0:
        d = np.full(len(scan.energy), float(d))
    if d.shape != np.asarray(scan.energy).shape:
        if d.size == 1:
            d = np.full(len(scan.energy), float(d.ravel()[0]))
        else:
            raise XAFSConfigError(
                "S1.2", f"dtime length {d.shape} does not match energy {np.shape(scan.energy)}")
    factor = np.ones_like(d, dtype=float)
    mul = np.isfinite(d) & (d >= 1.0)
    frac = np.isfinite(d) & (d > 0.0) & (d < 1.0)
    factor[mul] = d[mul]
    factor[frac] = 1.0 / (1.0 - d[frac])
    n_bad = int(np.sum(~(mul | frac)))
    n_eff = int(np.sum(mul | frac))

    if scan.ifluor is not None:
        out.ifluor = np.asarray(scan.ifluor, dtype=float) * factor
        if scan.i0 is not None:
            i0 = np.asarray(scan.i0, dtype=float)
            out.mu = out.ifluor / np.where(i0 != 0, i0, np.nan)
        elif scan.mu is not None:
            out.mu = np.asarray(scan.mu, dtype=float) * factor
        else:
            raise XAFSConfigError(
                "S1.2", "Dead-time correction requires I0 (to recompute mu=If/I0) or existing mu")
    elif scan.mu is not None:
        out.mu = np.asarray(scan.mu, dtype=float) * factor
    else:
        raise XAFSConfigError(
            "S1.2", "Dead-time correction requires fluorescence If or precomputed mu")
    out.meta["deadtime_corrected"] = bool(n_eff > 0)
    out.meta["deadtime_note"] = (f"{n_eff}/{len(d)} points corrected"
                                 + (f"; {n_bad} points had no valid factor" if n_bad else ""))
    out.meta["deadtime_factor_range"] = (float(np.min(factor)),
                                         float(np.max(factor)))
    return out


def deglitch_ranges(scan: RawScan, ranges: list[tuple[float, float]]):
    """B2-3: Remove points inside explicit glitch energy ranges without interpolating synthetic data.

    Conservative safety gates (Athena convention):
        - Reject if removed fraction > 15%.
        - Reject if fewer than 5 points remain inside the edge core [E0 - 10, E0 + 10] eV.
        - If E0 is unknown (no ``e0_nominal`` in meta), skip the core-region check and log it.

    Returns:
        Tuple ``(new_scan, info)`` with n_total, n_removed, fraction, and ranges.
    """
    if not ranges:
        raise XAFSConfigError("S1.2", "deglitch interval list is empty")
    energy = np.asarray(scan.energy, dtype=float)
    if energy.ndim != 1 or energy.size == 0:
        raise XAFSConfigError("S1.2", "deglitch requires a non-empty 1D energy array")
    mask = np.zeros(energy.size, dtype=bool)
    norm_ranges = []
    for item in ranges:
        try:
            lo, hi = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise XAFSConfigError(
                "S1.2", f"Invalid deglitch interval format: {item!r} (expected (e_lo, e_hi))") from exc
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise XAFSConfigError("S1.2", f"deglitch interval contains non-finite values: {item!r}")
        if hi < lo:
            lo, hi = hi, lo
        norm_ranges.append((lo, hi))
        mask |= (energy >= lo) & (energy <= hi)

    n_total = int(energy.size)
    n_removed = int(mask.sum())
    fraction = float(n_removed / n_total) if n_total else 0.0
    if fraction > 0.15:
        raise XAFSConfigError(
            "S1.2", f"deglitch would remove {n_removed}/{n_total} = {fraction:.1%} "
                    f"of points (>15% safety limit); narrow intervals or check energy units")

    e0 = None
    if scan.meta:
        e0 = scan.meta.get("e0_nominal")
    core_remaining = None
    if e0 is not None and np.isfinite(float(e0)):
        core = (energy >= float(e0) - 10.0) & (energy <= float(e0) + 10.0)
        core_remaining = int(np.sum(core & ~mask))
        if int(core.sum()) >= 5 and core_remaining < 5:
            raise XAFSConfigError(
                "S1.2", f"deglitch would empty the absorption-edge core [{float(e0)-10:.1f},"
                        f"{float(e0)+10:.1f}] eV (only {core_remaining} points remain <5); "
                        f"E0 would be unreliable; refusing to execute")

    keep = ~mask
    out = _copy_raw_scan(scan)
    out.energy = energy[keep]
    for attr in ("i0", "it", "ifluor", "iref", "dtime", "mu", "sigma_mu"):
        arr = getattr(scan, attr)
        if arr is not None:
            arr = np.asarray(arr, dtype=float)
            if arr.shape == energy.shape:
                setattr(out, attr, arr[keep])
            else:
                setattr(out, attr, None)
    info = {
        "n_total": n_total,
        "n_removed": n_removed,
        "fraction": fraction,
        "ranges": norm_ranges,
        "edge_core_remaining": core_remaining,
        "e0_nominal": None if e0 is None else float(e0),
    }
    out.meta["deglitch"] = info
    return out, info


def despike_scan(scan: RawScan, kernel: int = 5,
                 threshold: float = 3.0) -> tuple[RawScan, dict]:
    """S1.2: Single-point spike removal via sliding median filter and MAD gate.

    Use only for isolated electronic spikes of width 1-2 samples. Wider features (e.g., 5-15 eV monochromator crystal glitches with width ≥ kernel//2 + 1) corrupt the sliding median and must be removed explicitly via ``deglitch_ranges``.
    """
    out = _copy_raw_scan(scan)
    mu = np.asarray(out.mu, dtype=float).copy()
    half = max(1, int(kernel) // 2)
    win = 2 * half + 1
    padded = np.pad(mu, half, mode="edge")
    med = np.array([np.median(padded[i:i + win]) for i in range(len(mu))])
    resid = np.abs(mu - med)
    mad = float(np.median(resid)) + 1e-12
    spike_mask = resid > float(threshold) * mad
    n_spike = int(spike_mask.sum())
    if n_spike:
        mu[spike_mask] = med[spike_mask]
        out.mu = mu
    info = {"n_spikes": n_spike, "kernel": win, "threshold_mad": float(threshold)}
    out.meta["despike"] = info
    return out, info


def merge_mca_channels(channels, dtime=None, z_threshold: float = 3.5,
                       min_channels: int = 2):
    """B9-3: Reject bad channels and compute edge-step-weighted merge of multi-channel fluorescence (MCA) data.

    Steps:
        1. Apply dead-time correction per channel using ``apply_deadtime_correction``.
        2. Score each channel relative to the channel-wise median via robust z-score ``max|I - I_med| / (1.4826 · MAD)`` (sensitive to sparse Bragg spikes).
        3. Reject worst channels down to a minimum of ``min_channels``.
        4. Weight remaining channels by their approximate edge step (90th - 10th percentile), falling back to equal weights if all steps are zero.

    Returns:
        Tuple ``(summed, info)`` with ``rejected``, ``n_kept``, ``weights``, and ``scores``. Input ``channels`` has shape ``(n_energy, n_channel)``.
    """
    arr = np.asarray(channels, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise XAFSConfigError(
            "S1", f"MCA channels must be (n_energy, n_channel); received {arr.shape}")
    n_energy, n_ch = arr.shape
    if not np.all(np.isfinite(arr)):
        raise XAFSConfigError("S1", "MCA channels contain non-finite values")

    corr = arr.copy()
    dt = None
    if dtime is not None:
        dt = np.asarray(dtime, dtype=float)
        if dt.ndim == 1:
            if dt.size != n_ch:
                raise XAFSConfigError(
                    "S1", f"dtime length {dt.size} does not match channel count {n_ch}")
            factor = np.where(dt >= 1.0, dt,
                              np.where((dt > 0) & (dt < 1), 1.0 / (1.0 - dt), 1.0))
            corr = corr * factor[None, :]
        elif dt.shape == (n_energy, n_ch):
            factor = np.where(dt >= 1.0, dt,
                              np.where((dt > 0) & (dt < 1), 1.0 / (1.0 - dt), 1.0))
            corr = corr * factor
        else:
            raise XAFSConfigError(
                "S1", f"dtime must be (n_ch,) or (n_energy, n_ch); received {dt.shape}")

    med = np.median(corr, axis=1, keepdims=True)
    diff = corr - med
    mad = 1.4826 * np.median(np.abs(diff), axis=0)
    global_scale = float(np.median(mad[mad > 0])) if np.any(mad > 0) else 0.0
    if global_scale <= 0:
        global_scale = float(np.median(np.abs(diff))) or 1.0



    rms_z = np.sqrt(np.mean(diff ** 2, axis=0)) / global_scale
    max_z = np.max(np.abs(diff), axis=0) / global_scale
    n_out = np.sum(np.abs(diff) > float(z_threshold) * global_scale, axis=0)
    bad = (rms_z > float(z_threshold)) | (
        (max_z > 2.0 * float(z_threshold)) & (n_out >= 2))
    scores = rms_z

    order = [int(i) for i in np.argsort(scores)[::-1]]
    rejected: list[int] = []
    keep = list(range(n_ch))
    for idx in order:
        if len(keep) <= max(1, int(min_channels)):
            break
        if bad[idx]:
            rejected.append(int(idx))
            keep.remove(int(idx))
    rejected.sort()

    spans = (np.percentile(corr[:, keep], 90, axis=0)
             - np.percentile(corr[:, keep], 10, axis=0))
    spans = np.maximum(spans, 0.0)
    if float(np.sum(spans)) > 0:
        weights = spans / float(np.sum(spans))
    else:
        weights = np.full(len(keep), 1.0 / len(keep))
    summed = np.sum(corr[:, keep] * weights[None, :], axis=1)

    info = {
        "rejected": rejected,
        "n_kept": len(keep),
        "kept": keep,
        "weights": [float(w) for w in weights],
        "scores": [float(s) for s in scores],
        "max_z": [float(s) for s in max_z],
        "outlier_counts": [int(v) for v in n_out],
        "z_threshold": float(z_threshold),
        "deadtime_corrected": bool(dt is not None),
        "n_channels": int(n_ch),
    }
    return summed, info
