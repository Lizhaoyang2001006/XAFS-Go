# -*- coding: utf-8 -*-
"""fit_single.py -- self-absorption diagnostics, S0^2 evidence checks, L1 fallback, and S7 single-spectrum fitting (``fit_identified`` / ``run``) extracted from ``xafs_fit.py``.

Pure structural split: function bodies match the original ``xafs_fit.py`` line for line with zero behavioral changes.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

import artemis
import cn_table
from artemis_stats import fit_result_numeric_ok, nidp_scaled_error
import result_qualification
import structure_id
import structure_lib
import xafs_writer
from absorber import get_absorber
from structure_model import CNError, StructureModel, validate_formal
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError

from fit_conditional_cn import (  # noqa: E402
    build_formal_cn_block, run_conditional_cn,
)
from fit_protocol import (  # noqa: E402
    build_fit_protocol, protocol_mismatch_reasons,
    protocol_support_reasons,
)
from fit_multisite_cn import _site_motif_from_model  # noqa: E402
from fit_shell_plan import (  # noqa: E402
    CN_SYSTEMATIC_BUDGET, SELF_ABSORPTION_HIGH_EDGE_STEP,
    SELF_ABSORPTION_WARN_EDGE_STEP, _find_motif, _normalize_c3_paths,
    _s02_calibrated_flag, _t5_s02_hint, map_n0_to_plan,
    select_shell_paths,
)


def _plateau_gate(norm_obj) -> tuple[float, bool, bool]:
    """Validate post-edge normalization plateau eligibility; missing, non-finite, or out-of-range values are unverifiable and never pass by default."""
    if norm_obj is None:
        return float("nan"), False, True
    try:
        val = float(getattr(norm_obj, "plateau", float("nan")))
    except (TypeError, ValueError):
        val = float("nan")
    finite = bool(math.isfinite(val))
    return val, finite, bool((not finite) or not (0.85 <= val <= 1.15))


def _l1_metrics_finite(l1: dict) -> bool:
    if not isinstance(l1, dict):
        return False
    required = ("N", "R", "sigma2", "rf", "delta_e0",
                "n_independent", "n_variables")
    try:
        for key in required:
            value = l1.get(key)
            if value is None or not math.isfinite(float(value)):
                return False
        for key in ("N_err", "R_err", "c3", "c3_err"):
            value = l1.get(key)
            if value is not None and not math.isfinite(float(value)):
                return False
        return True
    except (TypeError, ValueError):
        return False


def _alignment_gate(res) -> tuple[bool, dict]:
    alignment = getattr(res, "alignment", None)
    if alignment is None:
        merged = getattr(res, "merged", None)
        alignment = ((getattr(merged, "meta", None) or {}).get("alignment")
                     if merged is not None else None)
    verdict = result_qualification.assess_alignment_qualification(alignment)
    return bool(verdict.get("blocking")), verdict


def _resolution_pair_is_constrained(
    pair: dict,
    labels: list[str],
    *,
    shared_sigma2=None,
    path_links=None,
    ms_links=None,
    isotropic_deltar: bool = False,
    constraints=None,
) -> bool:
    """Clear a near-degeneracy warning only when an explicit constraint genuinely links the two flagged paths."""
    names = [str(x) for x in labels]
    index = {name: i for i, name in enumerate(names)}
    if not names:
        return False
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        if not (0 <= i < len(names) and 0 <= j < len(names)):
            return
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    def union_all(indices) -> None:
        vals = [int(i) for i in indices if 0 <= int(i) < len(names)]
        for j in vals[1:]:
            union(vals[0], j)

    if isotropic_deltar:
        union_all(range(len(names)))
    if shared_sigma2 == "all":
        union_all(range(len(names)))
    elif isinstance(shared_sigma2, (list, tuple)):
        for group in shared_sigma2:
            if isinstance(group, (list, tuple, set)):
                union_all(group)
            else:
                union_all([group])
    for link in (path_links or []):
        if not isinstance(link, dict):
            continue
        coupled = (
            link.get("degen_ratio") is not None
            or bool(link.get("share_deltar", True))
            or bool(link.get("share_sigma2", True)))
        if coupled and "target" in link and "source" in link:
            union(int(link["target"]), int(link["source"]))
    for link in (ms_links or []):
        if (isinstance(link, dict) and "ms_path_index" in link
                and "parent_shell_index" in link):
            union(int(link["ms_path_index"]),
                  int(link["parent_shell_index"]))
    if constraints not in (None, "", [], ()):
        already = (isinstance(constraints, (list, tuple))
                   and all(isinstance(r, dict)
                           and ("target_index" in r or "path_index" in r)
                           for r in constraints))
        records = (list(constraints) if already else
                   artemis.normalize_constraints(constraints, names))
        for rec in records:
            if rec.get("kind") == "bounds":
                continue
            ti = rec.get("target_index")
            si = rec.get("source_index")
            if ti is None:
                ti = index.get(str(rec.get("target", "")))
            if si is None:
                si = index.get(str(rec.get("source", "")))
            if ti is not None and si is not None:
                union(int(ti), int(si))
    ia = index.get(str(pair.get("path_a", "")))
    ib = index.get(str(pair.get("path_b", "")))
    return (ia is not None and ib is not None and ia != ib
            and find(ia) == find(ib))


def classify_fluorescence_scan(res) -> tuple[bool | None, str]:
    import xafs_io

    merged = getattr(res, "merged", None)
    scans = getattr(res, "scans", None)
    if not scans:
        return xafs_io.measurement_identity(merged)
    rejected = set(((getattr(merged, "meta", None) or {})
                    .get("merge_info") or {}).get("rejected_indices") or [])
    identities = [xafs_io.measurement_identity(scan)
                  for i, scan in enumerate(scans) if i not in rejected]
    modes = {identity[0] for identity in identities}
    basis = "; ".join(identity[1] for identity in identities)
    if len(modes) != 1 or None in modes:
        return None, "Original scan measurement identity is unknown or incompatible; " + basis
    return identities[0][0], basis


def _self_absorption_diag(res) -> dict:
    """[Implements: EQ-05] Assess fluorescence self-absorption risk (diagnostic only; gates quantification without correcting spectra).

        Fluorescence intensity scales with absorption, but emitted photons are
        re-absorbed within the sample; higher concentration or thickness damps
        EXAFS amplitude and biases apparent CN low. Reliable correction requires
        sample composition, density, thickness, and geometry, so in fluorescence mode:
          - Δμ ≥ 1.0          -> ``risk="high"``, ``cn_gate=True`` (reject CN / phase fractions)
          - 0.3 ≤ Δμ < 1.0    -> ``risk="possible"``, warning only
          - Δμ < 0.3          -> ``risk="low"`` (dilute limit; typically negligible)
          - Undetectable mode -> ``risk="unknown"``, ``cn_gate=True`` (conservative reject)

        Only explicit transmission mode bypasses this gate; precomputed ``xmu`` files
        lacking channel metadata are not assumed to be transmission.

    """
    merged = getattr(res, "merged", None)
    meta = ((getattr(merged, "meta", None) or {})
            if merged is not None else {})
    mode = str(meta.get("mode") or "unknown")
    norm = getattr(res, "norm", None)
    edge_step = float(getattr(norm, "edge_step", float("nan")))
    is_fluor, basis = classify_fluorescence_scan(res)
    sa = getattr(res, "self_absorption", None)
    if is_fluor is None:
        return {"mode": mode, "edge_step": edge_step,
                "corrected": bool(sa and sa.get("corrected")),
                "risk": "unknown", "cn_gate": True, "mode_basis": basis,
                "note": (f"Cannot determine original detection mode ({basis}); "
                         "self-absorption correction labels cannot replace measurement identity; quantitative CN/phase fractions refused")}
    if sa and sa.get("corrected"):
        gate = not bool(sa.get("reliable", False))
        return {
            "mode": mode, "edge_step": edge_step, "corrected": True,
            "reliable": bool(sa.get("reliable", False)),
            "risk": ("corrected_unreliable" if gate else "corrected"),
            "cn_gate": gate,
            "method": sa.get("method"),
            "formula": sa.get("formula"),
            "thickness_um": sa.get("thickness_um"),
            "density": sa.get("density"),
            "anginp": sa.get("anginp"), "angout": sa.get("angout"),
            "line": sa.get("line"),
            "correction_factor_median": sa.get("correction_factor_median"),
            "note": ("Booth self-absorption correction applied; reliability depends on the accuracy of total formula, thickness, "
                     "effective density, and angles (" + str(sa.get("note", "")) + ")"
                     + ("; " + str(sa["warning"]) if sa.get("warning") else "")),
        }
    diag = {"mode": mode, "edge_step": edge_step, "corrected": False,
            "risk": "none", "cn_gate": False,
            "note": "Non-fluorescence mode; self-absorption not applicable"}
    diag["mode_basis"] = basis
    if is_fluor is False:
        if math.isfinite(edge_step):
            if edge_step >= 2.5:
                diag["transmission_thickness_risk"] = "high"
                diag["note"] = (
                    f"Non-fluorescence mode; no fluorescence self-absorption, but transmission edge step Delta mu={edge_step:.3f} ≥ 2.5, "
                    f"has significant thickness/pinhole and harmonic-leakage risk, which can suppress amplitude, N, and calibrated S0^2"
                )
            elif edge_step >= 1.5:
                diag["transmission_thickness_risk"] = "moderate"
                diag["note"] = (
                    f"Non-fluorescence mode; no fluorescence self-absorption, but transmission edge step Delta mu={edge_step:.3f} ≥ 1.5, "
                    f"watch for amplitude suppression from excessive thickness or pinholes"
                )
            else:
                diag["transmission_thickness_risk"] = "low"
        else:
            diag["transmission_thickness_risk"] = "unknown"
        return diag
    if not math.isfinite(edge_step):
        diag.update(risk="unknown", cn_gate=True,
                    note="Fluorescence mode but edge step is missing; cannot assess self-absorption and quantitative claims are refused")
    elif edge_step >= SELF_ABSORPTION_HIGH_EDGE_STEP:
        diag.update(risk="high", cn_gate=True,
                    note=(f"Fluorescence Delta mu={edge_step:.3f} ≥ "
                          f"{SELF_ABSORPTION_HIGH_EDGE_STEP:.1f}: "
                          "Concentrated/thick-sample self-absorption is significant; uncorrected amplitude and N are biased low, "
                          "requiring transmission data or external correction with known composition/thickness"))
    elif edge_step >= SELF_ABSORPTION_WARN_EDGE_STEP:
        diag.update(risk="possible",
                    note=(f"Fluorescence Delta mu={edge_step:.3f} is in the range potentially affected by self-absorption"
                          "; if N is systematically low, investigate this first"))
    else:
        diag.update(risk="low",
                    note="Dilute fluorescence sample; self-absorption is usually negligible")
    return diag


def _max_offdiag_correlation(fit) -> tuple[float, str | None, str | None]:
    """Return ``(|ρ|_max, var_i, var_j)``; returns ``(0, None, None)`` when no correlation matrix is available."""
    corr = getattr(fit, "correlation", None)
    names = getattr(fit, "parameter_names", None)
    if corr is None or names is None:
        return 0.0, None, None
    c = np.array(corr, dtype=float, copy=True)
    if c.ndim != 2 or c.size == 0:
        return 0.0, None, None
    np.fill_diagonal(c, 0.0)
    ij = np.unravel_index(np.argmax(np.abs(c)), c.shape)
    return abs(float(c[ij])), names[ij[0]], names[ij[1]]


def systematic_budget(fit, flags: dict | None = None,
                      self_abs: dict | None = None,
                      truncated_shells: int = 0,
                      fit_weights: bool = False) -> dict:
    """Estimate the CN systematic uncertainty budget (1σ, relative) for the actual conditions of the fit.

        Combines the baseline empirical anchor (0.30, ``CN_SYSTEMATIC_BUDGET``) in
        quadrature with attributable extra error terms:
          - Booth self-absorption corrected and reliable: +0.10 (residual composition/thickness/angle error)
          - Uncorrected fluorescence self-absorption in ``possible`` tier: +0.15 (unknown amplitude damping)
          - Maximum parameter correlation |ρ| ≥ 0.9: +0.10; 0.8-0.9: +0.05
          - Outer shells truncated by the N_idp budget: +0.05
          - σ² hitting the lower bound (shape mismatch): +0.10

        Explicitly reports attributable terms rather than treating 0.30 as universal.

    """
    flags = flags or {}
    self_abs = self_abs or {}
    base = float(CN_SYSTEMATIC_BUDGET["relative_1sigma"])
    extras: dict[str, float] = {}
    notes: list[str] = []

    if self_abs.get("corrected") and self_abs.get("reliable"):
        extras["self_absorption_residual"] = 0.10
        notes.append("Residual after Booth correction (formula/thickness/angle error)")
    elif (not self_abs.get("corrected")
          and self_abs.get("risk") == "possible"):
        extras["self_absorption_uncorrected"] = 0.15
        notes.append("Uncorrected fluorescence self-absorption may suppress amplitude")

    rho, ni, nj = _max_offdiag_correlation(fit)
    if rho >= 0.9:
        extras["parameter_correlation"] = 0.10
        notes.append(f"Strong parameter correlation |rho|={rho:.3f}"
                     + (f"({ni} vs {nj})" if ni else ""))
    elif rho >= 0.8:
        extras["parameter_correlation"] = 0.05
        notes.append(f"Parameter correlation |rho|={rho:.3f}"
                     + (f"({ni} vs {nj})" if ni else ""))

    if truncated_shells > 0:
        extras["truncated_shells"] = 0.05
        notes.append(f"{truncated_shells} distant shells truncated by N_idp")
    if flags.get("sigma2_at_bound"):
        extras["sigma2_at_bound"] = 0.10
        notes.append("sigma^2 hit the lower bound; model-shape mismatch")

    total = math.hypot(base, *extras.values())
    nidp_sf = getattr(fit, "nidp_scale_factor", None)
    return {
        "relative_1sigma": round(total, 4),
        "base_relative_1sigma": base,
        "extra_components": extras,
        "components": dict(CN_SYSTEMATIC_BUDGET["components"]),
        "max_parameter_correlation": round(rho, 4),
        "nidp_scale_factor": (None if nidp_sf is None else round(float(nidp_sf), 4)),
        "note": ("Base budget "
                 f"±{100 * base:.0f}% combined in quadrature with case-specific systematic terms"
                 + (": " + "; ".join(notes) if notes else " (no additional terms)")
                 + ". n_err remains formal uncertainty, not absolute accuracy."),
    }


def _first_shell_cn(fit_out) -> dict:
    """Read-only extraction of the first-shell CN summary from motif or L1 fit outputs without inference."""
    out = {"n_fit": None, "n0": None, "label": None, "reff": None,
           "cn_reliable": None, "mode": None}
    if not isinstance(fit_out, dict):
        return out
    out["mode"] = fit_out.get("mode")
    out["cn_reliable"] = fit_out.get("cn_reliable")
    if fit_out.get("mode") == "motif_weights":
        return out
    l1 = fit_out.get("l1")
    if fit_out.get("mode") == "l1_first_shell" and isinstance(l1, dict):
        out["n_fit"] = (float(l1["N"]) if l1.get("N") is not None else None)
        out["reff"] = (float(l1["R"]) if l1.get("R") is not None else None)
        out["label"] = "L1 first shell"
        return out
    fit_obj = fit_out.get("fit")
    paths = list(getattr(fit_obj, "paths", None) or [])
    if paths:
        p = paths[0]
        degen = getattr(p, "degeneracy", None)
        out["n_fit"] = float(degen) if degen is not None else None
        out["reff"] = float(getattr(p, "r", None)) \
            if getattr(p, "r", None) is not None else None
    shells = fit_out.get("shells") or []
    if shells:
        sh = shells[0]
        out["n0"] = (float(sh["degen"]) if sh.get("degen") is not None
                     else None)
        out["label"] = sh.get("label")
        if out["reff"] is None and sh.get("reff") is not None:
            out["reff"] = float(sh["reff"])
    return out


def xanes_exafs_cross_check(res, fit_out=None, *,
                            white_line=None,
                            white_line_window=(-6.0, 40.0),
                            thresholds: dict | None = None) -> dict:
    """Soft XANES-EXAFS cross-check comparing white line, edge step, and normalization against first-shell CN.

        Emits warnings only: never alters ``cn_reliable``, rejects CN, or writes
        formal tables. Because white-line intensity depends jointly on oxidation
        state, geometry, self-absorption, and multiple scattering, this function
        screens only conservative extremes and marks outputs with ``heuristic=True``
        and ``affects_cn_reliable=False``.

        Checks performed:
          1. Normalization plateau within [0.85, 1.15];
          2. Edge step non-positive, too weak, or too strong (raw μ jump);
          3. XANES derivative doublet risk (``e0_jump_risk``);
          4. White-line fit reliability and position offset relative to E0;
          5. K-edge extreme contradictions (high CN + very weak white line, or vice versa);
          6. Fluorescence self-absorption risk (when present in ``fit_out``).

        ``white_line`` may be injected precomputed to avoid redundant fitting.

    """
    th = {
        "plateau_range": (0.85, 1.15),
        "edge_step_min": 0.05,
        "edge_step_max": 5.0,
        "white_line_area_low": 0.5,
        "white_line_area_high": 12.0,
        "high_cn": 8.0,
        "low_cn": 1.5,
        "white_line_offset_range": (-8.0, 40.0),
    }
    if thresholds:
        th.update(thresholds)

    norm = getattr(res, "norm", None)
    xf = dict(getattr(res, "xanes_features", None) or {})
    fit_out = fit_out if fit_out is not None else getattr(res, "fit", None)
    absorber = getattr(res, "absorber_symbol", None)
    edge = "K"
    if absorber:
        try:
            edge = get_absorber(absorber).edge
        except (XAFSConfigError, KeyError):
            edge = str(xf.get("edge") or "K")
    else:
        edge = str(xf.get("edge") or "K")

    wl = white_line
    if wl is None:
        if norm is None:
            wl = {"available": False, "reliable": False,
                  "note": "No NormalizedScan; cannot fit white line"}
        else:
            try:
                import athena
                wl = athena.fit_whiteline_area(
                    norm, window=white_line_window)
                wl = dict(wl)
                wl["available"] = True
            except Exception as exc:
                wl = {"available": False, "reliable": False,
                      "note": f"White-line fit failed: {type(exc).__name__}: {exc}"}

    first = _first_shell_cn(fit_out)
    warnings: list[dict] = []
    checks: dict[str, dict] = {}

    def warn(code, message):
        warnings.append({"code": code, "message": message})


    plateau = float(getattr(norm, "plateau", float("nan"))) \
        if norm is not None else float("nan")
    p_lo, p_hi = th["plateau_range"]
    if not math.isfinite(plateau):
        checks["normalization_plateau"] = {
            "status": "unavailable", "value": None}
    elif p_lo <= plateau <= p_hi:
        checks["normalization_plateau"] = {
            "status": "ok", "value": round(plateau, 4)}
    else:
        checks["normalization_plateau"] = {
            "status": "warn", "value": round(plateau, 4)}
        warn("normalization_plateau_out_of_range",
             f"Post-edge plateau={plateau:.3f} is outside {p_lo:.2f}–{p_hi:.2f}; "
             f"EXAFS amplitude/CN and XANES white line may both be affected by normalization bias")


    estep = float(getattr(norm, "edge_step", float("nan"))) \
        if norm is not None else float("nan")
    if not math.isfinite(estep) or estep <= 0:
        checks["edge_step"] = {"status": "unavailable", "value": None}
    elif estep < th["edge_step_min"]:
        checks["edge_step"] = {"status": "warn", "value": round(estep, 4)}
        warn("edge_step_weak",
             f"Raw edge step={estep:.3g} too weak (threshold {th['edge_step_min']}): "
             f"sample too dilute/thin; EXAFS SNR and CN reliability decrease")
    elif estep > th["edge_step_max"]:
        checks["edge_step"] = {"status": "warn", "value": round(estep, 4)}
        warn("edge_step_strong",
             f"Raw edge step={estep:.3g} too strong (threshold {th['edge_step_max']}): "
             f"thick/concentrated self-absorption may suppress EXAFS amplitude")
    else:
        checks["edge_step"] = {"status": "ok", "value": round(estep, 4)}


    if xf.get("e0_jump_risk") is True:
        checks["e0_jump_risk"] = {"status": "warn"}
        warn("e0_jump_risk",
             "Double peak in the XANES rising-edge derivative: E0 may jump 3-6 eV between steps; "
             "review phase/amplitude interpretation")
    elif "e0_jump_risk" in xf:
        checks["e0_jump_risk"] = {"status": "ok"}
    else:
        checks["e0_jump_risk"] = {"status": "unavailable"}


    wl_reliable = bool(wl.get("reliable")) if isinstance(wl, dict) else False
    wl_area = (float(wl.get("white_line_area_norm") or 0.0)
               if isinstance(wl, dict) else None)
    wl_energy = (wl.get("white_line_energy")
                 if isinstance(wl, dict) else None)
    if not wl_reliable:
        checks["white_line_fit"] = {
            "status": "unavailable",
            "note": (wl or {}).get("note", "White-line fit unreliable")}
    else:
        checks["white_line_fit"] = {
            "status": "ok", "area_norm": round(wl_area, 4)}
        e0 = float(getattr(norm, "e0", float("nan"))) \
            if norm is not None else float("nan")
        if wl_energy is not None and math.isfinite(e0):
            offset = float(wl_energy) - e0
            lo, hi = th["white_line_offset_range"]
            if not (lo <= offset <= hi):
                checks["white_line_position"] = {
                    "status": "warn", "offset_eV": round(offset, 2)}
                warn("white_line_position_outlier",
                     f"White-line position E_wl-E0={offset:+.1f} eV is outside "
                     f"[{lo:+.0f}, {hi:+.0f} ] eV; check E0 choice/pre-edge background/"
                     f"valence assignment")
            else:
                checks["white_line_position"] = {
                    "status": "ok", "offset_eV": round(offset, 2)}


    n_fit = first.get("n_fit")
    if (str(edge).upper().startswith("K") and wl_reliable
            and n_fit is not None and first.get("cn_reliable") is not False):
        if n_fit >= th["high_cn"] and wl_area <= th["white_line_area_low"]:
            checks["cn_white_line_contrast"] = {
                "status": "warn", "n_fit": round(n_fit, 2),
                "white_line_area_norm": round(wl_area, 4)}
            warn("high_cn_low_white_line",
                 f"First-shell N about {n_fit:.1f} but net white-line area is only {wl_area:.2f} eV: "
                 f"Very weak white line with high CN requires checking normalization/self-absorption/multiphase mixing")
        elif n_fit <= th["low_cn"] and wl_area >= th["white_line_area_high"]:
            checks["cn_white_line_contrast"] = {
                "status": "warn", "n_fit": round(n_fit, 2),
                "white_line_area_norm": round(wl_area, 4)}
            warn("low_cn_high_white_line",
                 f"First-shell N about {n_fit:.1f} but net white-line area reaches {wl_area:.2f} eV: "
                 f"Strong white lines often include oxidized/multiple-scattering contributions; CN may be underestimated")
        else:
            checks["cn_white_line_contrast"] = {
                "status": "ok", "n_fit": round(n_fit, 2),
                "white_line_area_norm": round(wl_area, 4)}
    else:
        checks["cn_white_line_contrast"] = {"status": "unavailable"}


    self_abs = (fit_out.get("self_absorption")
                if isinstance(fit_out, dict) else None)
    if isinstance(self_abs, dict):
        risk = self_abs.get("risk")
        if risk in ("high", "unknown", "corrected_unreliable"):
            checks["self_absorption"] = {"status": "warn", "risk": risk}
            warn("self_absorption_risk",
                 self_abs.get("note") or f"Fluorescence self-absorption risk={risk}")
        else:
            checks["self_absorption"] = {"status": "ok", "risk": risk}
    else:
        checks["self_absorption"] = {"status": "unavailable"}


    if isinstance(fit_out, dict) and first.get("cn_reliable") is False:
        checks["cn_reliability"] = {
            "status": "info", "cn_reliable": False}
    elif isinstance(fit_out, dict):
        checks["cn_reliability"] = {
            "status": "ok", "cn_reliable": first.get("cn_reliable")}
    else:
        checks["cn_reliability"] = {"status": "unavailable"}

    status = ("warning" if warnings
              else ("ok" if any(c["status"] == "ok"
                                for c in checks.values()) else "unavailable"))
    return {
        "enabled": True,
        "heuristic": True,
        "affects_cn_reliable": False,
        "status": status,
        "absorber": absorber,
        "edge": edge,
        "first_shell": first,
        "white_line": wl,
        "checks": checks,
        "warnings": warnings,
        "n_warnings": len(warnings),
        "note": ("XANES-EXAFS soft check screens only conservative extremes; white-line intensity cannot "
                 "alone prove or disprove CN and does not change cn_reliable/formal-CN gates"),
    }


def rdf_table(fit) -> dict:
    """B9-1: Reconstruct non-Gaussian radial distribution functions g(R) from fitted C3/C4 cumulants.

        Computed only for paths where C3 or C4 was actually varied; standard Gaussian
        fits carry no skewness/kurtosis information. Returns:
            ``{"rows": [{"label", "r", "g_r"}, ...],
               "summary": [{"label", "r_mode", "r_mean", "skewness", "area", "c3", "c4"}, ...]}``

    """
    rows, summary = [], []
    for p in fit.paths:
        if p.c3 is None and p.c4 is None:
            continue
        r_grid = np.linspace(max(0.5, p.r - 0.8), p.r + 1.0, 401)
        rdf = artemis.reconstruct_pair_distribution(
            r_grid, n=float(p.degeneracy), r0=float(p.r),
            sigma2=float(p.sigma2), c3=float(p.c3 or 0.0),
            c4=float(p.c4 or 0.0))
        rows.append({"label": p.label, "r": rdf["r"], "g_r": rdf["g_r"]})
        summary.append({"label": p.label, "r_mode": rdf["r_mode"],
                        "r_mean": rdf["r_mean"],
                        "r_thermodynamic": rdf["r_thermodynamic"],
                        "skewness": rdf["skewness"],
                        "area": rdf["area"], "c3": p.c3, "c4": p.c4,
                        "gram_charlier_clipped": rdf["gram_charlier_clipped"],
                        "unimodal": rdf["unimodal"]})
    return {"rows": rows, "summary": summary}


def write_rdf_csv(path, rdf: dict):
    """Write the output of ``rdf_table`` to a long-form CSV (one block per path)."""
    import csv
    path = Path(path)
    with xafs_writer.csv_buffer(path, encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "r_A", "g_r", "r_mode", "r_mean",
                    "skewness", "area"])
        meta = {m["label"]: m for m in rdf.get("summary", [])}
        for block in rdf.get("rows", []):
            m = meta.get(block["label"], {})
            for riv, g in zip(block["r"], block["g_r"]):
                w.writerow([block["label"], f"{riv:.6f}", f"{g:.6e}",
                            m.get("r_mode"), m.get("r_mean"),
                            m.get("skewness"), m.get("area")])
    return path


def make_s02_evidence(payload: dict, *, certificate_file=None) -> dict:
    """Canonical payload hashes and on-disk certificate byte hashes are distinct."""
    import hashlib
    import json
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    evidence = {"payload": json.loads(serialized),
                "payload_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest()}
    if certificate_file is not None:
        path = Path(certificate_file).resolve()
        evidence.update(certificate_file=str(path),
                        certificate_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return evidence


def _formal_cn_meta(formal_cn: bool, structure_model: StructureModel | None,
                    status_override: str | None = None,
                    reason_override: str | None = None) -> dict:
    """Attach dual-track diagnostic/formal CN metadata to a fit output.

        P0a only rejects or defers; it never emits an ``n_fit`` point estimate:
        - ``formal_cn=False``: marks ``diagnostic_only``;
        - No model: ``no_cif``;
        - L1 fallback: ``l1_diagnostic_only``;
        - Eligible model: ``pending_consistency`` (later overwritten with ``ok`` or
          ``consistency_failed`` by ``build_formal_cn_block`` in P3);
        - Ineligible model: returns the rejection code from ``validate_formal``.

    """
    if not formal_cn:
        return {"diagnostic_only": True, "cn_status": "diagnostic_only"}
    if status_override:
        status = status_override
        reason = reason_override
    elif structure_model is None:
        status = "no_cif"
        reason = "No StructureModel was provided (no qualified structural source)"
    else:
        verdict = validate_formal(structure_model)
        if verdict["ok"]:
            status = "pending_consistency"
            reason = "P0a does not yet implement fixed-N consistency checking; formal CN starts at P3"
        else:
            status = verdict["code"] or "unverified_source"
            reason = verdict["reason"]
    return {
        "diagnostic_only": True,
        "cn_status": status,
        "formal_cn": {
            "status": status,
            "rows": [],
            "reject_reason": reason,
            "model": (structure_model.to_json()
                      if structure_model is not None else None),
        },
    }


def _attach_single_site_formal_cn(
    out: dict,
    res,
    *,
    absorber,
    s02_label: str,
    s02_evidence: dict | None = None,
    formal_cn: bool,
    structure_model: StructureModel | None,
    gate_result=None,
    rmin: float | None = None,
    rmax: float | None = None,
    include_ms: bool = False,
    isotropic_deltar: bool = False,
    hetero_cocupancy: bool = False,
    is_l1: bool = False,
    fit_protocol: dict | None = None,
    verbose: bool = True,
) -> None:
    """Attach single-site formal CN results decoupled from the diagnostic ``_structure_lib`` track.

        - Without ``structure_model`` on an L1 diagnostic fit: preserves ``l1_diagnostic_only`` (#76);
        - Without ``structure_model`` on a motif diagnostic fit: preserves ``no_cif`` (#75);
        - With a qualified ``structure_model`` and ``gate_result.ok``: builds the motif
          directly from the verified CIF via ``_site_motif_from_model`` ->
          ``select_shell_paths`` -> ``map_n0_to_plan`` -> ``run_conditional_cn`` ->
          ``build_formal_cn_block``.

    """
    out["s02_calibrated"] = _s02_calibrated_flag(absorber, s02_label, s02_evidence)
    if is_l1 and structure_model is None:
        out.update(_formal_cn_meta(
            formal_cn, None,
            status_override=("l1_diagnostic_only" if formal_cn else None),
            reason_override=("L1 synthetic clusters are diagnostic only and do not enter the formal CN table"
                             if formal_cn else None)))
        return

    out.update(_formal_cn_meta(formal_cn, structure_model))
    if not (formal_cn and structure_model is not None):
        return
    formal_block = out.get("formal_cn") or {}
    if formal_block.get("status") != "pending_consistency":
        return

    def _protocol_refusal(status: str, reason: str) -> None:
        out["formal_cn"] = {
            "status": status, "rows": [], "reject_reason": reason,
            "model": structure_model.to_json(),
            "fit_protocol": (dict(fit_protocol)
                             if isinstance(fit_protocol, dict) else None),
            "protocol_inherited": False,
        }
        out["cn_status"] = status
        out["diagnostic_only"] = True
        out["cn_claim_allowed"] = False

    unsupported = protocol_support_reasons(fit_protocol)
    if unsupported:
        _protocol_refusal(
            "protocol_not_inherited",
            "Formal-CN protocol inheritance failed; refusing to emit coordination numbers:" + "; ".join(unsupported))
        return
    assert isinstance(fit_protocol, dict)
    protocol_kws = tuple(int(v) for v in fit_protocol["kweights"])
    protocol_kmin = float(fit_protocol["kmin"])
    protocol_kmax = float(fit_protocol["kmax"])
    protocol_rmin = (float(fit_protocol["rmin"])
                     if fit_protocol.get("rmin_source") == "explicit" else None)
    protocol_rmax = (float(fit_protocol["rmax"])
                     if fit_protocol.get("rmax_source") == "explicit" else None)

    conditional_cn = None
    conditional_cn_error = ""
    n0_mapping = None
    formal_plan = None
    if gate_result is not None and getattr(gate_result, "ok", False):
        try:
            formal_motif = _site_motif_from_model(structure_model)
            formal_plan = select_shell_paths(
                formal_motif, edge=absorber.edge,
                rmin=protocol_rmin, rmax=protocol_rmax,
                kmin=protocol_kmin, kmax=protocol_kmax,
                include_ms=bool(fit_protocol["include_ms"]),
                isotropic_deltar=False, hetero_cocupancy=False)
            n0_mapping = map_n0_to_plan(
                formal_plan, gate_result.n0_shells,
                kmin=protocol_kmin, kmax=protocol_kmax)
            if n0_mapping["mapping_ok"]:
                conditional_cn = run_conditional_cn(
                    res, formal_plan, n0_mapping,
                    absorber_symbol=absorber.symbol, s02=absorber.s02,
                    kmin=protocol_kmin, kmax=protocol_kmax,
                    rmin=protocol_rmin, rmax=protocol_rmax,
                    kweight=protocol_kws,
                    shared_sigma2=("all" if fit_protocol.get("shared_sigma2_mode") == "all"
                                   else None),
                    verbose=verbose,
                    rmin_source=fit_protocol.get("rmin_source", "model_auto"),
                    rmax_source=fit_protocol.get("rmax_source", "model_auto"))
            else:
                conditional_cn_error = (
                    "N0 mapping failed: " + n0_mapping["mapping_reason"])
            if verbose and conditional_cn is not None:
                print(f"  [P3] Conditional CN: N/N0={conditional_cn['n_ratio']} "
                      f"({conditional_cn['n_status']}), "
                      f"consistency_passed={conditional_cn['consistency_passed']}")
        except (CNError, XAFSConfigError, XAFSDataError) as exc:
            conditional_cn_error = (
                "Conditional CN skipped: " + getattr(exc, "message", str(exc)))
            if verbose:
                print(f"  [P3] {conditional_cn_error}")
    else:
        conditional_cn_error = "Missing CIF gate result; conditional CN was not run"
        if verbose:
            print(f"  [P3] {conditional_cn_error}")

    if conditional_cn is not None:
        out["conditional_cn"] = conditional_cn
    if (conditional_cn is not None and n0_mapping is not None
            and formal_plan is not None):
        actual_protocol = conditional_cn.get("fit_protocol") or {}
        mismatches = protocol_mismatch_reasons(fit_protocol, actual_protocol)
        if mismatches:
            block = {
                "status": "protocol_mismatch", "rows": [],
                "reject_reason": ("Actual formal-CN fit did not inherit the main-fit protocol: "
                                  + "; ".join(mismatches)),
                "model": structure_model.to_json(),
                "fit_protocol": dict(fit_protocol),
                "conditional_protocol": dict(actual_protocol),
                "protocol_inherited": False,
            }
        else:
            block = build_formal_cn_block(
                conditional_cn=conditional_cn, plan=formal_plan,
                n0_mapping=n0_mapping,
                structure_model=structure_model,
                absorber=absorber,
                cn_systematics=out.get("cn_systematics"),
                s02_source=s02_label,
                s02_evidence=s02_evidence,
                data_sha256=(getattr(res, "data_sha256", "") or ""),
                cn_reliable=out.get("cn_reliable"),
                reliability_reasons=out.get("degradation_reasons"))
            block["fit_protocol"] = dict(fit_protocol)
            block["conditional_protocol"] = dict(actual_protocol)
            block["protocol_inherited"] = bool(block["status"] == "ok")
    else:
        block = {
            "status": "consistency_failed",
            "rows": [],
            "reject_reason": (conditional_cn_error or "Conditional CN was not run"),
            "model": structure_model.to_json(),
            "fit_protocol": dict(fit_protocol),
            "protocol_inherited": False,
        }
    out["formal_cn"] = block
    out["cn_status"] = block["status"]
    out["diagnostic_only"] = bool(
        block["status"] != "ok" or out.get("cn_reliable") is not True)


def fit_identified(res, motif_id: str | None = None,
                   absorber_symbol: str | None = None,
                   rmin: float | None = None, rmax: float | None = None,
                   allow_ambiguous: bool = False,
                   l1_ligand: str = "O", l1_geometry: str = "oct",
                   fit_weights: bool = False,
                   shared_sigma2: str | list | None = None,
                   kweights: tuple | list | None = None,
                   include_ms: bool = False,
                   vary_c3: bool | list | str = False,
                   vary_c4: bool | list | str = False,
                   isotropic_deltar: bool = False,
                   fit_space: str = "r",
                   bvs_restraint: dict | None = None,
                   catalytic_model=None,
                   hetero_cocupancy: bool = False,
                   constraints=None,
                   s02: float | None = None,
                   s02_source: str | None = None,
                   verbose: bool = True,
                   formal_cn: bool = False,
                   structure_model: StructureModel | None = None,
                   gate_result=None,
                   s02_evidence: dict | None = None) -> dict:
    """Run S7 EXAFS fitting on an identification result, falling back to L1 first-shell fitting when not ``confident``.

        ``fit_weights=True`` applies only to ``mixture`` (multi-site absorber) motifs:
        fixes crystallographic degeneracies per path and frees component weights
        (softmax summing to 1) together with ΔR/σ²/ΔE0 to report phase fractions.
        The exported N column then holds effective degeneracy ``N_crystal * w`` rather than CN.

        ``shared_sigma2`` mirrors Artemis path constraints so multiple paths share one
        σ² variable, reducing degrees of freedom and σ²-ΔR correlation:
            ``None``        Independent σ² per path (default)
            ``"all"``       One shared σ² across all paths
            ``[[0,1],[2]]`` Explicit grouping (paths 0 and 1 share σ²; path 2 is independent)
        Mutually exclusive with ``fit_weights``.

        ``kweights`` enables joint multi-k-weight fitting (e.g., ``(1, 2, 3)``); when
        ``None``, uses the single weight ``res.ft.kweight`` (default 2).

        ``fit_space`` (B11-3): ``"r"`` (default), ``"q"``, or ``"wt"``, forwarded to
        ``artemis.fit_r_space``. R-factors across different fit spaces are not directly comparable.
        ``bvs_restraint`` (B11-2): ``{"target", "sigma", "r0_table"?}`` soft bond-valence
        sum restraint; synthetic L1 clusters lack R0 semantics and explicitly reject
        rather than silently ignoring it.

    """
    absorber_symbol = absorber_symbol or getattr(res, "absorber_symbol", None)
    if not absorber_symbol:
        raise XAFSConfigError(
            "FIT", "Missing absorber: supply absorber_symbol or --absorber")
    absorber = (get_absorber(absorber_symbol) if s02 is None
                else structure_id.absorber_with_s02(absorber_symbol, s02))
    if absorber.s02 is None:
        raise XAFSConfigError(
            "FIT", f"{absorber.symbol} has no calibrated S0^2; quantitative CN refused; "
                   f"calibrate with a standard before updating absorber.py{_t5_s02_hint(absorber.symbol)}")
    s02_label = (s02_source if s02_source is not None else
                 ("--s02 runtime override" if s02 is not None
                  else "absorber.py"))
    if str(s02_label).startswith("s02_calibration:") and s02 is None:
        raise XAFSConfigError(
            "FIT", "T5 S0^2 source supplied but s02=None; refusing to record calibration provenance "
                   "without a numerical value")
    self_abs = _self_absorption_diag(res)


    catalytic_motif = None
    if catalytic_model is not None:
        catalytic_motif = structure_lib.parse_catalytic_cluster_spec(
            absorber.symbol, catalytic_model)
        if str(catalytic_motif.absorber).capitalize() != absorber.symbol.capitalize():
            raise XAFSConfigError(
                "FIT", f"Catalytic-model absorber {catalytic_motif.absorber!r} and "
                       f"--absorber {absorber.symbol!r} is inconsistent")

    sid = getattr(res, "structure", None)
    if catalytic_motif is not None:
        if sid is None:
            sid = {
                "status": "catalytic_model",
                "absorber": absorber.symbol,
                "ranked": [{"id": catalytic_motif.id,
                            "score": None, "de0": 0.0,
                            "kind": catalytic_motif.kind,
                            "nuclearity": catalytic_motif.nuclearity}],
                "indistinguishable": [],
                "uncovered_peaks": [],
                "coverage_ok": True,
                "confidence": {
                    "margin": None,
                    "note": "User supplied an explicit catalytic model; no library search was performed"},
                "warning": ("Using explicit --catalytic-model; identification status "
                            "does not represent library ranking; long-range structure is assumed by this model"),
            }
        if motif_id is None:
            motif_id = catalytic_motif.id
    else:
        if sid is None:
            sid = structure_id.identify_result(
                res, absorber_symbol=absorber_symbol,
                l1_ligand=l1_ligand, l1_geometry=l1_geometry,
                fit_rmin=rmin, fit_rmax=rmax, kweights=kweights,
                vary_c3=vary_c3, fit_space=fit_space, s02=s02,
                verbose=verbose)

    if catalytic_model is None and motif_id is None:
        status = sid.get("status")
        if status == "confident" or allow_ambiguous:
            motif_id = sid["ranked"][0]["id"]
        else:
            l1 = sid.get("l1_first_shell")
            if l1 is None:
                detail = sid.get("l1_error", "L1 fit was not generated")
                raise XAFSDataError(
                    "FIT", f"Identification status {status} cannot trigger automatic full fitting: {detail}")
            if bvs_restraint is not None:
                raise XAFSConfigError(
                    "FIT", "bvs_restraint requires ligands and reference bond lengths from a structural model; "
                           "identification is not confident, so BVS on an L1 synthetic cluster has no physical "
                           "meaning; refusing to silently ignore the constraint")

            l1_art = getattr(res, "_l1_fit_artifacts", None)
            kw_key = (tuple(int(w) for w in kweights)
                      if isinstance(kweights, (list, tuple)) else kweights)

            def _norm_c3(v):
                if v is None or v is False:
                    return False
                if v is True:
                    return True
                if isinstance(v, str):
                    key = v.strip().lower()
                    if key == "all":
                        return True
                    if key == "first":
                        return (0,)
                    return False
                if isinstance(v, (list, tuple, set)):
                    return tuple(sorted({int(i) for i in v})) or False
                return v

            want_sig = (absorber.symbol, str(l1_ligand).strip().capitalize(),
                        l1_geometry, rmin, rmax, kw_key,
                        _norm_c3(vary_c3), fit_space, s02)

            def _norm_sig(sig):
                if not sig or len(sig) != len(want_sig):
                    return sig
                return (
                    (str(sig[0]).strip().capitalize() if sig[0] else None),
                    str(sig[1]).strip().capitalize(),
                    sig[2], sig[3], sig[4], sig[5],
                    _norm_c3(sig[6]), sig[7], sig[8],
                )
            explicit_l1_override = (rmin is not None or rmax is not None
                                    or bool(kweights))
            l1_fit_obj = None
            l1_path_files: list[str] = list(l1.get("path_files") or [])
            if (isinstance(l1_art, dict) and l1_art.get("fit") is not None
                    and _norm_sig(l1_art.get("sig")) == want_sig):
                l1_fit_obj = l1_art["fit"]
                l1_path_files = list(l1_art.get("path_files") or l1_path_files)
            elif explicit_l1_override or (
                    isinstance(l1_art, dict)
                    and _norm_sig(l1_art.get("sig")) != want_sig):
                l1, l1_fit_obj, l1_path_files = structure_id._l1_first_shell_fit_full(
                    res, absorber_symbol=absorber.symbol,
                    ligand=l1_ligand, geometry=l1_geometry,
                    rmin=rmin, rmax=rmax, kweights=kweights,
                    vary_c3=vary_c3, fit_space=fit_space, s02=s02,
                    verbose=verbose)
                sid["l1_first_shell"] = l1
                res._l1_fit_artifacts = {
                    "fit": l1_fit_obj,
                    "path_files": l1_path_files,
                    "sig": want_sig,
                    "ligand": str(l1_ligand).strip().capitalize(),
                    "geometry": l1_geometry,
                }

            l1_c3_bound = bool(l1.get("c3_at_bound", False))
            norm_obj = getattr(res, "norm", None)
            plateau_val, plateau_finite, plateau_bad = _plateau_gate(norm_obj)
            alignment_bad, alignment_state = _alignment_gate(res)
            l1_rank_deficient = bool(
                l1.get("rank_deficient", False)
                or (l1_fit_obj is not None
                    and getattr(l1_fit_obj, "rank_deficient", False)))
            l1_optimizer_ok = bool(
                l1.get("optimizer_success", True) is not False
                and (l1_fit_obj is None
                     or getattr(l1_fit_obj, "optimizer_success", True)
                     is not False))
            l1_fit_finite = bool(
                _l1_metrics_finite(l1)
                and not bool(l1.get("nonfinite_parameters", False))
                and (l1_fit_obj is None
                     or fit_result_numeric_ok(l1_fit_obj)))



            l1_reliable = (not l1.get("overfit", False)
                           and not l1.get("rf_bad", True)
                           and not l1.get("delta_e0_bad", True)
                           and not l1.get("n_err_bad", False)
                           and not l1.get("sigma2_at_bound", False)
                           and not l1_rank_deficient
                           and l1_optimizer_ok
                           and l1_fit_finite
                           and not self_abs["cn_gate"]
                           and not l1_c3_bound
                           and not plateau_bad
                           and not alignment_bad)
            l1_flags = {"sigma2_at_bound":
                        bool(l1.get("sigma2_at_bound",
                                    float(l1.get("sigma2", 1.0)) <= 5e-4)),
                        "c3_at_bound": l1_c3_bound,
                        "plateau_bad": plateau_bad,
                        "plateau_finite": plateau_finite,
                        "rank_deficient": l1_rank_deficient,
                        "optimizer_failed": not l1_optimizer_ok,
                        "nonfinite_parameters": not l1_fit_finite,
                        "alignment_bad": alignment_bad}
            out = {"mode": "l1_first_shell", "status": status,
                   "coverage_ok": sid.get("coverage_ok"),
                   "cn_reliable": l1_reliable,
                   "s02": absorber.s02, "s02_source": s02_label,
                   "optimizer_success": l1_optimizer_ok,
                   "optimizer_status": l1.get("optimizer_status"),
                   "optimizer_message": l1.get("optimizer_message", ""),
                   "optimizer_nfev": l1.get("optimizer_nfev"),
                   "flags": {"c3_dropped_by_nidp":
                             bool(l1.get("c3_dropped_by_nidp", False)),
                             "c3_at_bound": l1_c3_bound,
                             "plateau_bad": plateau_bad,
                             "plateau_finite": plateau_finite,
                             "rank_deficient": l1_rank_deficient,
                             "optimizer_failed": not l1_optimizer_ok,
                             "nonfinite_parameters": not l1_fit_finite,
                             "alignment_bad": alignment_bad},
                   "structure": sid, "l1": l1,
                   "self_absorption": self_abs,
                   "alignment": alignment_state,
                   "alignment_bad": alignment_bad,
                   "cn_systematics": systematic_budget(
                       l1_fit_obj, flags=l1_flags, self_abs=self_abs),
                   "warning": l1.get(
                       "warning", "Only the first shell is reliable; long-range structure is unknown")}
            if l1_fit_obj is not None:
                l1_lig_sym = str(l1.get("ligand", l1_ligand)).strip().capitalize()
                l1_shells = [
                    {
                        "label": str(getattr(p, "label", "")
                                     or f"{absorber.symbol}-{l1_lig_sym}"),
                        "scatterer": l1_lig_sym,
                        "reff": round(float(getattr(p, "reff", p.r)), 4),
                        "reff_mean": round(float(getattr(p, "reff", p.r)), 4),
                        "degen": float(getattr(p, "degeneracy", 0.0)),
                        "n_members": 1,
                        "group": None,
                        "kind": "l1_synthetic",
                    }
                    for p in getattr(l1_fit_obj, "paths", [])
                ]
                out["fit"] = l1_fit_obj
                out["path_files"] = list(l1_path_files)
                out["rmin"] = float(l1.get("rmin", 1.0))
                out["rmax"] = float(l1.get("rmax", 2.3))
                out["shells"] = l1_shells
                out["fit_space"] = getattr(l1_fit_obj, "fit_space", fit_space)
            if self_abs["risk"] in ("high", "unknown",
                                    "corrected_unreliable"):
                prefix = ("Fluorescence self-absorption correction unreliable" if self_abs["corrected"]
                          else "Fluorescence self-absorption uncorrected")
                out["warning"] += ("; " + prefix + " ("
                                   + self_abs["note"] + ")")
            elif self_abs["risk"] == "possible":
                out["warning"] += ("; fluorescence self-absorption risk ("
                                   + self_abs["note"] + ")")
            if not l1_reliable:
                l1_reasons = []
                if l1.get("overfit", False):
                    l1_reasons.append("number of variables >= independent points")
                if l1_rank_deficient:
                    l1_reasons.append("parameter Jacobian is rank-deficient")
                if not l1_optimizer_ok:
                    l1_reasons.append("optimizer did not converge")
                if not l1_fit_finite:
                    l1_reasons.append("fit result contains non-finite parameters")
                if l1.get("rf_bad", True):
                    l1_reasons.append("R-factor exceeds threshold")
                if l1.get("delta_e0_bad", True):
                    l1_reasons.append("|Delta E0| exceeds threshold")
                if l1.get("n_err_bad", False):
                    l1_reasons.append("formal uncertainty of N is too large")
                if l1.get("sigma2_at_bound", False):
                    l1_reasons.append("sigma^2 hit the lower bound")
                if l1_c3_bound:
                    l1_reasons.append("C3 hit a bound")
                if self_abs["cn_gate"]:
                    l1_reasons.append("self-absorption gate failed")
                if plateau_bad:
                    l1_reasons.append("post-edge plateau missing, non-finite, or out of range")
                if alignment_bad:
                    l1_reasons.append("requested energy alignment failed or was unstable")
                out["warning"] += ("; CN unreliable (" + ", ".join(l1_reasons)
                                   + ")")
                out["degraded"] = True
                out["degradation_reasons"] = l1_reasons
                out["cn_claim_allowed"] = False
            if fit_weights:
                out["warning"] += ("; identification is not confident, "
                                   "--fit-weights not executed (returned L1 first shell)")
            l1_protocol = None
            if l1_fit_obj is not None:
                l1_protocol = build_fit_protocol(
                    absorber_symbol=absorber.symbol, edge=absorber.edge,
                    data_sha256=getattr(res, "data_sha256", "") or "",
                    fit=l1_fit_obj, include_ms=False,
                    isotropic_deltar=False, hetero_cocupancy=False,
                    active_c3=None, active_c4=None, shared_sigma2=False,
                    constraints_active=False, bvs_active=False,
                    weight_mode=False, ms_path_count=0,
                    rmin_source=("explicit" if rmin is not None else "model_auto"),
                    rmax_source=("explicit" if rmax is not None else "model_auto"))
            out["fit_protocol"] = l1_protocol
            _attach_single_site_formal_cn(
                out, res, absorber=absorber, s02_label=s02_label,
                s02_evidence=s02_evidence,
                formal_cn=formal_cn, structure_model=structure_model,
                gate_result=gate_result, rmin=rmin, rmax=rmax,
                include_ms=include_ms, isotropic_deltar=isotropic_deltar,
                hetero_cocupancy=hetero_cocupancy, is_l1=True,
                fit_protocol=l1_protocol, verbose=verbose)
            result_qualification.finalize_fit_qualification(out)
            return out

    motif = (catalytic_motif if catalytic_motif is not None
             else _find_motif(absorber.symbol, motif_id))
    if fit_weights and motif.kind != "mixture":
        raise XAFSConfigError(
            "FIT", f"{motif.id} is not a mixture (kind={motif.kind}), "
                   f"--fit-weights applies only to multi-site absorption mixtures")
    plan = select_shell_paths(motif, edge=absorber.edge,
                              rmin=rmin, rmax=rmax,
                              kmin=res.ft.kmin, kmax=res.ft.kmax,
                              group_by_component=fit_weights,
                              include_ms=include_ms,
                              isotropic_deltar=isotropic_deltar,
                              hetero_cocupancy=hetero_cocupancy)

    if verbose:
        print(f"  [S7] motif={motif.id}  R∈[{plan['rmin']:.2f},{plan['rmax']:.2f}] Å"
              f"  S₀²={absorber.s02}  N_idp={plan['n_independent']:.1f}")
        for sh in plan["shells"]:
            print(f"       {sh['label']:<10} Reff={sh['reff']:.3f} Å"
                  f"  N0={sh['degen']:.2f}  ({sh['n_members']} merged)")
        if plan["truncated"]:
            names = [t["label"] for t in plan["truncated"]]
            print(f"       WARNING information limit: at most {plan['max_paths_by_idp']} shells"
                  f" (3n+1 < N_idp); truncated {names}")

    weight_init = None
    if fit_weights:
        all_ids = list(range(len(motif.components)))
        missing = [i for i in all_ids if i not in plan["component_ids"]]
        if missing:
            names = [motif.components[i]["id"] for i in missing]
            raise XAFSConfigError(
                "FIT", "Weight fit is missing component paths: " + ", ".join(names)
                       + "; these components have no usable shell in the R window or were truncated by N_idp, "
                         "so phase fractions are unidentifiable. Increase --fit-rmax or reduce the number of shells")

        weight_init = [float(motif.components[i]["weight"])
                       for i in plan["component_ids"]]
        total_w = sum(weight_init)
        if total_w <= 0:
            raise XAFSConfigError("FIT", "Initial mixture weights must sum to a positive value")
        weight_init = [w / total_w for w in weight_init]


    sigma2_groups = None
    sigma2_group_names = None
    if shared_sigma2 is not None and not fit_weights:
        n_path = len(plan["files"])
        if shared_sigma2 == "all":
            sigma2_groups = [list(range(n_path))]
            sigma2_group_names = ["all_shells"]
        elif isinstance(shared_sigma2, list):

            for g in shared_sigma2:
                for pi in g:
                    if int(pi) < 0 or int(pi) >= n_path:
                        raise XAFSConfigError(
                            "FIT", f"shared_sigma2 path index {pi} is outside range 0-{n_path-1}")
            sigma2_groups = [list(map(int, g)) for g in shared_sigma2]
            sigma2_group_names = [f"s2grp{g}" for g in range(len(sigma2_groups))]
        else:
            raise XAFSConfigError(
                "FIT", f"shared_sigma2 must be 'all' or a list of path indices; received {shared_sigma2!r}")

    requested_c3 = _normalize_c3_paths(vary_c3, len(plan["files"]))
    requested_c4 = _normalize_c3_paths(vary_c4, len(plan["files"]))
    if fit_weights and requested_c3:
        raise XAFSConfigError(
            "FIT", "C3 and mixture phase-fraction fitting cannot be enabled together: "
                   "effective degeneracy N_crystal*w in weight mode is not a coordination number, "
                   "so C3 cannot be interpreted as neighbour-distribution skewness")
    if isotropic_deltar and fit_weights:
        raise XAFSConfigError(
            "FIT", "isotropic_deltar and mixture phase-fraction fitting cannot be enabled together: "
                   "a global alpha has no physical meaning when component lattices expand differently")

    def _fit_with_cumulants(c3_arg, c4_arg):
        return artemis.fit_r_space(
            res.chi_k, res.ft, plan["files"],
            rmin=plan["rmin"], rmax=plan["rmax"],
            kmin=res.ft.kmin, kmax=res.ft.kmax,
            kweight=(tuple(kweights) if kweights else res.ft.kweight),
            s02=absorber.s02, vary_delta_e0=True, vary_n=not fit_weights,
            vary_weights=fit_weights,
            vary_c3=(c3_arg if c3_arg is not None else False),
            vary_c4=(c4_arg if c4_arg is not None else False),
            isotropic_deltar=isotropic_deltar,
            path_degen=plan["degens"], path_labels=plan["labels"],
            path_scatterers=[str(sh.get("scatterer") or "")
                             for sh in plan["shells"]],
            path_groups=(plan["groups"] if fit_weights else None),
            path_group_names=(plan["group_names"] if fit_weights else None),
            weight_init=weight_init,
            sigma2_groups=sigma2_groups,
            sigma2_group_names=sigma2_group_names,
            ms_links=(plan["ms_links"] or None),
            path_links=(plan.get("path_links") or None),
            constraints=constraints,
            fit_space=fit_space,
            bvs_restraint=bvs_restraint)








    def _fit_try(c3_arg, c4_arg):
        try:
            return _fit_with_cumulants(c3_arg, c4_arg)
        except XAFSConfigError as exc:
            if "Stern" in str(exc):
                return None
            raise

    def _overfit(f):
        return f is None or f.n_variables >= f.n_independent

    c3_effective = requested_c3
    c4_effective = requested_c4
    c3_dropped_by_nidp = False
    c4_dropped_by_nidp = False
    fit = _fit_try(c3_effective, c4_effective)

    if c4_effective and _overfit(fit):
        c4_dropped_by_nidp = True
        if c4_effective is True or tuple(c4_effective) != (0,):
            c4_effective = [0]
            fit = _fit_try(c3_effective, c4_effective)
        if _overfit(fit):
            c4_effective = None
            fit = _fit_try(c3_effective, c4_effective)

    if c3_effective and _overfit(fit):
        c3_dropped_by_nidp = True
        if c3_effective is True or tuple(c3_effective) != (0,):
            c3_effective = [0]
            fit = _fit_try(c3_effective, c4_effective)
        if _overfit(fit):
            c3_effective = None
            fit = _fit_try(c3_effective, c4_effective)



    if fit is None:
        fit = _fit_with_cumulants(c3_effective, c4_effective)





    mm_bond_ftest = None
    dac_claim_motif = (catalytic_motif if catalytic_motif is not None
                       else motif)
    dac_claim = bool(
        not fit_weights and dac_claim_motif is not None
        and str(getattr(dac_claim_motif, "nuclearity", ""))
        in ("binuclear", "m2"))
    if dac_claim:
        source = getattr(dac_claim_motif, "source", None) or {}
        partner = str(source.get("partner") or "") or None
        if partner is None:
            for sh in plan["shells"]:
                el = str(sh.get("scatterer") or "")
                if el and el not in structure_lib._LIGAND_ELEMENTS:
                    partner = el
                    break
        mm_idx = [i for i, sh in enumerate(plan["shells"])
                  if partner is not None and sh["scatterer"] == partner]
        mm_set = set(mm_idx)
        keep = [i for i in range(len(plan["files"])) if i not in mm_set]
        if partner is not None and mm_idx and keep:
            try:
                simple_fit = artemis.fit_r_space(
                    res.chi_k, res.ft,
                    [plan["files"][i] for i in keep],
                    rmin=plan["rmin"], rmax=plan["rmax"],
                    kmin=res.ft.kmin, kmax=res.ft.kmax,
                    kweight=(tuple(kweights) if kweights
                             else res.ft.kweight),
                    s02=absorber.s02, vary_delta_e0=True, vary_n=True,
                    path_degen=[plan["degens"][i] for i in keep],
                    path_labels=[plan["labels"][i] for i in keep],
                    fit_space=fit_space)
                ftest = artemis.shell_f_test(simple_fit, fit)
                mm_path = fit.paths[mm_idx[0]]
                conf = ftest.get("confidence")
                p_value = (None if conf is None
                           else float(max(0.0, 1.0 - float(conf))))
                n_err = mm_path.n_err
                n_err_nidp = nidp_scaled_error(
                    n_err, getattr(fit, "nidp_scale_factor", None))
                significant = bool(
                    p_value is not None and p_value < 0.05
                    and n_err_nidp is not None
                    and float(mm_path.degeneracy) > n_err_nidp)
                mm_bond_ftest = {
                    "partner": partner,
                    "f_stat": (None if ftest.get("F") is None
                               else float(ftest["F"])),
                    "p_value": p_value,
                    "significant": significant,
                    "delta_r_factor": float(simple_fit.r_factor
                                            - fit.r_factor),
                    "n_mm": float(mm_path.degeneracy),
                    "n_mm_err": (None if n_err is None else float(n_err)),
                    "n_mm_err_nidp": n_err_nidp,
                    "r_mm": float(mm_path.r),
                    "dfn": int(ftest.get("dfn", 0)),
                    "dfd": float(ftest.get("dfd", 0.0)),
                    "method": ftest.get("method"),
                    "simple_r_factor": float(simple_fit.r_factor),
                }
            except XAFSError as exc:
                mm_bond_ftest = {
                    "partner": partner, "f_stat": None, "p_value": None,
                    "significant": False, "delta_r_factor": None,
                    "error": getattr(exc, "message", str(exc))}



    _sf_main = getattr(fit, "nidp_scale_factor", None)
    n_err_bad = any(
        p.n_err is not None
        and (nidp_scaled_error(p.n_err, _sf_main) > 4.0
             or nidp_scaled_error(p.n_err, _sf_main) > 0.5 * p.degeneracy)
        for p in fit.paths)



    sigma2_bound_bad = any(p.sigma2_at_bound for p in fit.paths)
    c3_bound_bad = any(p.c3_at_bound for p in fit.paths)
    c4_bound_bad = any(p.c4_at_bound for p in fit.paths)
    c3_active_shells = [p.label for p in fit.paths if p.c3 is not None]
    coverage_ok = bool(sid.get("coverage_ok", True))
    norm_obj = getattr(res, "norm", None)
    plateau_val, plateau_finite, plateau_bad = _plateau_gate(norm_obj)
    alignment_bad, alignment_state = _alignment_gate(res)
    optimizer_ok = bool(getattr(fit, "optimizer_success", True))
    fit_finite = fit_result_numeric_ok(fit)
    base_reliable_core = not (fit.overfit or fit.rank_deficient
                              or not optimizer_ok or not fit_finite
                              or fit.r_factor > 0.08
                              or abs(fit.delta_e0) >= 15.0 or n_err_bad
                              or sigma2_bound_bad or c3_bound_bad or c4_bound_bad
                              or not coverage_ok
                              or plateau_bad
                              or alignment_bad
                              or self_abs["cn_gate"])




    weight_at_bound = False
    weight_err_bad = False
    if fit_weights and fit.mixture_weights:
        weight_at_bound = any(w["weight"] <= 0.01 or w["weight"] >= 0.99
                              for w in fit.mixture_weights)
        weight_err_bad = any(
            (not math.isfinite(w["weight_err"]))
            or nidp_scaled_error(w["weight_err"], _sf_main) > 0.15
            or nidp_scaled_error(w["weight_err"], _sf_main) > 0.5 * w["weight"]
            for w in fit.mixture_weights)
    weight_degenerate = bool(plan["weight_degenerate_pairs"])
    weights_reliable = None
    cn_reliable = None
    split_shells = [
        {
            "label": sh.get("label"),
            "sigma2_geom": sh.get("sigma2_geom"),
            "split_span_A": sh.get("split_span_A"),
            "rep_reff_offset_A": sh.get("rep_reff_offset_A"),
            "reff_mean": sh.get("reff_mean"),
        }
        for sh in (plan.get("shells") or [])
        if float(sh.get("split_span_A") or 0.0) >= 0.08
    ]
    flags = {
        "overfit": bool(fit.overfit),
        "rank_deficient": bool(fit.rank_deficient),
        "optimizer_failed": bool(not optimizer_ok),
        "nonfinite_parameters": bool(not fit_finite),
        "r_factor_bad": bool(fit.r_factor > 0.08),
        "delta_e0_bad": bool(abs(fit.delta_e0) >= 15.0),
        "n_err_bad": bool(n_err_bad),
        "sigma2_at_bound": bool(sigma2_bound_bad),
        "coverage_bad": bool(not coverage_ok),
        "plateau_bad": bool(plateau_bad),
        "plateau_finite": bool(plateau_finite),
        "alignment_bad": bool(alignment_bad),

        "sigma2_bound_shells": [p.label for p in fit.paths
                                if p.sigma2_at_bound],
        "weight_at_bound": bool(weight_at_bound),
        "weight_err_bad": bool(weight_err_bad),
        "weight_degenerate": weight_degenerate,
        "weight_degenerate_pairs": plan["weight_degenerate_pairs"],
        "self_absorption_gate": bool(self_abs["cn_gate"]),
        "self_absorption_risk": self_abs["risk"],
        "transmission_thickness_risk": self_abs.get("transmission_thickness_risk"),
        "nidp_scale_factor": getattr(fit, "nidp_scale_factor", None),
        "shell_static_splitting": split_shells,
        "c3_requested": bool(requested_c3),
        "c3_dropped_by_nidp": bool(c3_dropped_by_nidp),
        "c3_at_bound": bool(c3_bound_bad),
        "c3_active_shells": c3_active_shells,
        "c3_bound_shells": [p.label for p in fit.paths if p.c3_at_bound],
        "c4_requested": bool(requested_c4),
        "c4_dropped_by_nidp": bool(c4_dropped_by_nidp),
        "c4_at_bound": bool(c4_bound_bad),
        "c4_active_shells": [p.label for p in fit.paths if p.c4 is not None],
        "c4_bound_shells": [p.label for p in fit.paths if p.c4_at_bound],
    }


    nanoparticle_size = None
    alloy_sro = None
    metal_shells = [sh for sh in plan["shells"] if sh.get("scatterer")]
    if (not fit_weights and metal_shells
            and len(metal_shells) == len(plan["shells"])
            and all(sh["scatterer"] == absorber.symbol
                    for sh in metal_shells)):
        lat = ("bcc" if motif.id in ("fe_bcc", "mo_bcc", "cr_bcc")
               else "hcp" if motif.id in ("co_hcp", "zn_hcp") else "fcc")
        n1_bulk = {"fcc": 12.0, "hcp": 12.0, "bcc": 8.0}[lat]
        if float(fit.paths[0].degeneracy) < 0.96 * n1_bulk:
            n2_val = None
            if (len(fit.paths) > 1
                    and plan["shells"][1]["scatterer"] == absorber.symbol):
                n2_val = float(fit.paths[1].degeneracy)
            est = artemis.estimate_nanoparticle_size(
                n1=float(fit.paths[0].degeneracy),
                r1=float(fit.paths[0].r),
                n1_err=(None if fit.paths[0].n_err is None
                        else float(nidp_scaled_error(fit.paths[0].n_err, _sf_main))),
                n2=n2_val, lattice=lat)
            if est.get("regime") != "bulk_limit":
                nanoparticle_size = est
    if (str(getattr(motif, "nuclearity", "")) == "alloy"
            and not fit_weights):
        partner = str((motif.source or {}).get("partner") or "")
        aa_paths, ab_paths = [], []
        for sh, p in zip(plan["shells"], fit.paths):
            if sh["scatterer"] == absorber.symbol:
                aa_paths.append(p)
            elif partner and sh["scatterer"] == partner:
                ab_paths.append(p)
        if partner and (aa_paths or ab_paths):
            n_aa = float(sum(p.degeneracy for p in aa_paths))
            n_ab = float(sum(p.degeneracy for p in ab_paths))

            def _quad_err(paths):
                errs = [nidp_scaled_error(p.n_err, _sf_main)
                        for p in paths if p.n_err is not None]
                if len(errs) != len(paths):
                    return None
                return float(np.sqrt(sum(float(e) ** 2 for e in errs)))

            alloy_sro = artemis.compute_cowley_sro(
                n_aa=n_aa, n_ab=n_ab,
                x_partner=float((motif.source or {}).get("x_partner", 0.5)),
                n_aa_err=_quad_err(aa_paths),
                n_ab_err=_quad_err(ab_paths))
            n_total = n_aa + n_ab
            if n_total < 11.5:
                r_vals = [(float(p.degeneracy), float(p.r))
                          for p in aa_paths + ab_paths]
                r_mean = (sum(n * r for n, r in r_vals) / n_total
                          if n_total > 0 else None)
                if r_mean is not None:
                    est = artemis.estimate_nanoparticle_size(
                        n1=n_total, r1=r_mean,
                        n1_err=_quad_err(aa_paths + ab_paths),
                        lattice=str((motif.source or {}).get(
                            "lattice", "fcc")))
                    if est.get("regime") != "bulk_limit":
                        nanoparticle_size = est


    res_shells = []
    for pi, p in enumerate(fit.paths):
        sh = plan["shells"][pi] if pi < len(plan["shells"]) else {}
        res_shells.append({"label": p.label,
                           "scatterer": sh.get("scatterer", ""),
                           "r": float(p.r)})
    resolution_check = artemis.check_shell_resolution_and_z_degeneracy(
        res_shells, kmin=res.ft.kmin, kmax=res.ft.kmax)
    flags["sub_rayleigh_z_degeneracy"] = bool(
        not resolution_check["resolvable"])




    shell_f_test = None
    if len(plan["shells"]) >= 2 and not fit_weights:
        try:
            simple_fit = artemis.fit_r_space(
                res.chi_k, res.ft, [plan["files"][0]],
                rmin=plan["rmin"], rmax=plan["rmax"],
                kmin=res.ft.kmin, kmax=res.ft.kmax,
                kweight=(tuple(kweights) if kweights else res.ft.kweight),
                s02=absorber.s02, vary_delta_e0=True, vary_n=True,
                path_degen=[plan["degens"][0]],
                path_labels=[plan["labels"][0]],
                path_scatterers=[plan["shells"][0].get("scatterer", "")],
                fit_space=fit_space)
            shell_f_test = artemis.shell_f_test(simple_fit, fit)
        except XAFSError as exc:
            shell_f_test = {"F": None, "confidence": None,
                            "significant": False, "valid": False,
                            "error": getattr(exc, "message", str(exc))}





    resolution_warnings = (resolution_check.get("pair_warnings") or [])
    resolution_labels = [p.label for p in fit.paths]
    unresolved_resolution_pairs = [
        pair for pair in resolution_warnings
        if not _resolution_pair_is_constrained(
            pair, resolution_labels, shared_sigma2=shared_sigma2,
            path_links=plan.get("path_links") or [],
            ms_links=plan.get("ms_links") or [],
            isotropic_deltar=bool(isotropic_deltar),
            constraints=constraints)
    ]
    resolution_bad = bool(
        resolution_warnings
        and (fit.rank_deficient or unresolved_resolution_pairs))

    has_outer_shells = bool(len(plan["shells"]) >= 2 and not fit_weights)
    outer_shell_supported = True
    if has_outer_shells:
        outer_shell_supported = bool(
            isinstance(shell_f_test, dict)
            and shell_f_test.get("valid") is True
            and shell_f_test.get("significant") is True)
    outer_shell_unsupported = bool(has_outer_shells and not outer_shell_supported)

    is_dac_claim = bool(dac_claim)
    mm_bond_unsupported = bool(
        is_dac_claim
        and not (isinstance(mm_bond_ftest, dict)
                 and mm_bond_ftest.get("significant") is True))

    base_reliable = bool(
        base_reliable_core and not resolution_bad
        and not outer_shell_unsupported and not mm_bond_unsupported)
    if fit_weights:
        weights_reliable = bool(
            base_reliable and not weight_at_bound
            and not weight_err_bad and not weight_degenerate)

    cn_reliable = bool(base_reliable and not fit_weights)
    flags.update({
        "resolution_bad": resolution_bad,
        "outer_shell_supported": (None if not has_outer_shells
                                   else outer_shell_supported),
        "outer_shell_unsupported": outer_shell_unsupported,
        "mm_bond_supported": (None if not is_dac_claim else not mm_bond_unsupported),
        "mm_bond_unsupported": mm_bond_unsupported,
        "shell_f_test_valid": (None if shell_f_test is None
                               else bool(shell_f_test.get("valid"))),
        "shell_f_test_significant": (None if shell_f_test is None
                                     else bool(shell_f_test.get("significant"))),
        "unresolved_resolution_pairs": [
            f"{w.get('path_a')} / {w.get('path_b')}"
            for w in unresolved_resolution_pairs],
    })

    main_protocol = build_fit_protocol(
        absorber_symbol=absorber.symbol, edge=absorber.edge,
        data_sha256=getattr(res, "data_sha256", "") or "",
        fit=fit, include_ms=bool(plan.get("ms_links")),
        isotropic_deltar=bool(isotropic_deltar
                              or getattr(fit, "lattice_strain", None) is not None),
        hetero_cocupancy=bool(hetero_cocupancy),
        active_c3=c3_active_shells,
        active_c4=[p.label for p in fit.paths if p.c4 is not None],
        shared_sigma2=sigma2_groups is not None,
        shared_sigma2_mode=("all" if shared_sigma2 == "all"
                            else ("groups" if sigma2_groups is not None else "none")),
        constraints_active=bool(constraints),
        bvs_active=bool(bvs_restraint is not None
                        or getattr(fit, "bvs", None) is not None),
        weight_mode=bool(fit_weights),
        ms_path_count=len(plan.get("ms_links") or []),
        rmin_source=("explicit" if rmin is not None else "model_auto"),
        rmax_source=("explicit" if rmax is not None else "model_auto"))
    out = {"mode": ("motif_weights" if fit_weights else "motif"),
           "fit_protocol": main_protocol,
           "status": sid.get("status"), "motif": motif.id,
           "optimizer_success": optimizer_ok,
           "optimizer_status": getattr(fit, "optimizer_status", None),
           "optimizer_message": str(getattr(fit, "optimizer_message", "") or ""),
           "optimizer_nfev": getattr(fit, "optimizer_nfev", None),
           "coverage_ok": sid.get("coverage_ok"), "cn_reliable": cn_reliable,
           "weights_reliable": weights_reliable,
           "mixture_weights": (
               [{"group": w["group"], "weight": float(w["weight"]),
                 "weight_err": nidp_scaled_error(w["weight_err"], _sf_main),
                 "weight_err_grid": float(w["weight_err"])}
                for w in fit.mixture_weights]
               if (fit_weights and fit.mixture_weights) else None),
           "flags": flags,
           "structure": sid, "rmin": plan["rmin"], "rmax": plan["rmax"],
           "s02": absorber.s02, "s02_source": s02_label,
           "shells": plan["shells"], "fit": fit,
           "fit_space": fit.fit_space,
           "aic": fit.aic, "bic": fit.bic,
           "bvs": fit.bvs, "bvs_target": fit.bvs_target,
           "bvs_chi2": fit.bvs_chi2,
           "truncated_shells": plan["truncated"],
           "ms_links": plan["ms_links"],
           "path_files": [str(f) for f in plan["files"]],
           "path_links": plan.get("path_links") or [],
           "hetero_cocupancy": bool(hetero_cocupancy),
           "hetero_shells": plan.get("hetero_shells") or [],
           "nanoparticle_size": nanoparticle_size,
           "alloy_sro": alloy_sro,
           "resolution_check": resolution_check,
           "mm_bond_ftest": mm_bond_ftest,
           "shell_f_test": shell_f_test,
           "c3_dropped_by_nidp": bool(c3_dropped_by_nidp),
           "c3_at_bound": bool(c3_bound_bad),
           "c4_at_bound": bool(c4_bound_bad),
           "self_absorption": self_abs,
           "alignment": alignment_state,
           "alignment_bad": alignment_bad,
           "cn_systematics": systematic_budget(
               fit, flags=flags, self_abs=self_abs,
               truncated_shells=len(plan["truncated"]),
               fit_weights=fit_weights)}
    if fit_weights and fit.mixture_weights:
        w_max_err = max(float(nidp_scaled_error(w["weight_err"], _sf_main))
                        for w in fit.mixture_weights)
        out["weights_systematics"] = {
            "relative_1sigma": round(math.hypot(0.20, w_max_err), 4),
            "components": {"component_model_binding": 0.20,
                           "fitted_weight_error": round(w_max_err, 4)},
            "note": ("Phase-fraction error combines fit formal error and structural-model binding error "
                     "(0.20) in quadrature; component fractions depend on model selection "
                     "and are not independent phase quantification."),
        }
    if sigma2_groups:
        out["sigma2_groups"] = sigma2_groups
        out["sigma2_group_names"] = sigma2_group_names
        out["sigma2_shared"] = True
    else:
        out["sigma2_shared"] = False
    if fit_weights:
        out["warning"] = ("Phase fractions are linear-combination weights of component chi (effective degeneracy "
                          "N_crystal*w); the N column is not CN, and component fractions depend on the structural model "
                          "and are not independent phase quantification")
    else:
        out["warning"] = ("Paths in the same shell are approximated by a representative path plus total degeneracy; "
                          "changing the representative path changes F(k)/phi(k) and introduces systematic error in N")
    if plan["truncated"]:
        out["warning"] += ("; limited by N_idp, automatic fitting truncated distant shells "
                           + ", ".join(t["label"] for t in plan["truncated"]))
    if flags["sub_rayleigh_z_degeneracy"]:
        if resolution_bad:
            out["warning"] += ("; shell spacing is below the Rayleigh limit and scatterer elements are nearly degenerate, "
                               "with no full-rank constraint to resolve it; CN conclusions are not authorized")
        else:
            out["warning"] += ("; sub-Rayleigh near-degeneracy was resolved by explicit constraints and a full-rank "
                               "Jacobian; identifiability is retained with the constraint declaration")
    if c3_dropped_by_nidp:
        out["warning"] += ("; after enabling C3 the number of free variables is >= N_idp, "
                           "so C3 was automatically downgraded/disabled as c3_dropped_by_nidp")
    if c4_bound_bad:
        out["warning"] += ("; C4 reached the +/-80% bound (+/-1.6e-4 A^4), "
                           "the non-Gaussian broadening term is absorbing mismatch; CN is unreliable")
    if isotropic_deltar and fit.r_factor > 0.08:
        out["warning"] += (f"; isotropic lattice constraint Rf={fit.r_factor:.4f} > 0.08: "
                           "shell displacements do not follow one alpha*Reff scaling; "
                           "do not use N from this constraint as a coordination-number conclusion")
    if not sid.get("coverage_ok", True):
        out["warning"] += ("; the best candidate leaves experimental peaks unexplained, "
                           "so the structural model may be incomplete and CN interpretation requires caution")
    if self_abs["risk"] in ("high", "unknown", "corrected_unreliable"):
        prefix = ("Fluorescence self-absorption correction unreliable" if self_abs["corrected"]
                  else "Fluorescence self-absorption uncorrected")
        out["warning"] += "; " + prefix + " (" + self_abs["note"] + ")"
    elif self_abs["risk"] == "possible":
        out["warning"] += "; fluorescence self-absorption risk (" + self_abs["note"] + ")"
    reasons = []
    if fit.overfit:
        reasons.append("number of variables >= independent points")
    if fit.rank_deficient:
        reasons.append("parameter Jacobian is rank-deficient (unidentifiable/strongly collinear)")
    if not optimizer_ok:
        detail = str(getattr(fit, "optimizer_message", "") or "unknown")
        reasons.append("Optimizer did not converge: " + detail)
    if not fit_finite:
        reasons.append("fit result contains non-finite parameters")
    if alignment_bad:
        reasons.append("Requested energy alignment failed or was unstable ("
                       + str(alignment_state.get("reason")
                             or alignment_state.get("status") or "unknown") + ")")
    if resolution_bad:
        reasons.append("Sub-Rayleigh/light-element Z near-degeneracy was not resolved; shells are not independently identifiable")
    if outer_shell_unsupported:
        if not isinstance(shell_f_test, dict) or shell_f_test.get("valid") is not True:
            reasons.append("Outer-shell Hamilton F-test is not executable")
        else:
            reasons.append("Outer-shell Hamilton F-test is not significant (below 95% confidence)")
    if mm_bond_unsupported:
        reasons.append("DAC metal-bond Hamilton F-test not detected/not executable")
    if fit.r_factor > 0.08:
        reasons.append(f"Rf={fit.r_factor:.3f}>0.08")
    if abs(fit.delta_e0) >= 15.0:
        reasons.append(f"|ΔE0|={abs(fit.delta_e0):.1f} eV≥15")
    if n_err_bad:
        reasons.append("formal uncertainty of N is too large")
    if sigma2_bound_bad:
        reasons.append("sigma^2 hit the lower bound (shape-mismatch evidence"
                       + (f": {', '.join(flags['sigma2_bound_shells'])}"
                          if flags["sigma2_bound_shells"] else "")
                       + ")")
    if c3_bound_bad:
        reasons.append("C3 hit the +/-0.01 A^3 bound (anharmonic term is absorbing phase mismatch"
                       + (f": {', '.join(flags['c3_bound_shells'])}"
                          if flags["c3_bound_shells"] else "") + ")")
    if c4_bound_bad:
        reasons.append("C4 hit a bound (fourth cumulant is absorbing shape mismatch)")
    if not coverage_ok:
        reasons.append("Coverage checklist failed/model incomplete")
    if plateau_bad:
        if not plateau_finite:
            reasons.append("Post-edge normalization plateau missing or non-finite; cannot verify")
        else:
            reasons.append(f"Post-edge normalization plateau={plateau_val:.3f} outside [0.85, 1.15]")
    if self_abs["cn_gate"]:
        if self_abs["corrected"]:
            reasons.append("Booth self-absorption correction unreliable (truncated/non-finite values)")
        else:
            reasons.append(f"Fluorescence self-absorption uncorrected (Delta mu="
                           f"{self_abs['edge_step']:.3g}, "
                           f"risk={self_abs['risk']})")
    if fit_weights:
        if weight_at_bound:
            reasons.append("Component weights hit a softmax bound")
        if weight_err_bad:
            reasons.append("Component-weight uncertainty is too large")
        if weight_degenerate:
            pairs = "; ".join(" vs ".join(p)
                              for p in plan["weight_degenerate_pairs"])
            reasons.append(f"Different components are indistinguishable in the same shell ({pairs})")
        if not weights_reliable:
            out["warning"] += ("; phase fractions unreliable (" + ", ".join(reasons)
                               + "); cannot support quantitative phase conclusions")
    elif not cn_reliable:
        out["warning"] += ("; CN unreliable (" + ", ".join(reasons)
                           + "); cannot be used directly for coordination-number conclusions")





        out["degraded"] = True
        out["degradation_reasons"] = list(reasons)
        out["quantitative_shells"] = (plan.get("shells") or [])[:1]
        out["cn_claim_allowed"] = False
        out["fit_quantitative"] = False
        out["fit_diagnostic_only"] = True
    if verbose:
        _e0_err_disp = nidp_scaled_error(fit.delta_e0_err, _sf_main)
        _alpha_err_disp = nidp_scaled_error(fit.lattice_strain_err, _sf_main)
        print(f"       ΔE0={fit.delta_e0:+.2f}±{_e0_err_disp:.2f} eV  "
              f"Rf={fit.r_factor:.4f}  vars={fit.n_variables}/"
              f"N_idp={fit.n_independent:.1f}"
              + ("" if fit.lattice_strain is None else
                 f"  α={fit.lattice_strain:+.5f}"
                 f"±{_alpha_err_disp:.5f}"))
        if fit_weights and fit.mixture_weights:
            print("       Phase fractions (linear chi weights summing to 1): ")
            for w in fit.mixture_weights:
                _w_err_disp = nidp_scaled_error(w["weight_err"], _sf_main)
                print(f"         {w['group']:<18} w={w['weight']:.4f}"
                      f"±{_w_err_disp:.4f}")
        ntag = "N_eff" if fit_weights else "N"
        for p in fit.paths:
            _n_err_disp = nidp_scaled_error(p.n_err, _sf_main)
            print(f"       {p.label:<10} {ntag}={p.degeneracy:.2f}"
                  f"±{_n_err_disp:.2f}" if _n_err_disp is not None else
                  f"       {p.label:<10} {ntag}={p.degeneracy:.2f}", end="")
            print(f"  R={p.r:.3f} Å  σ²={p.sigma2:.4f}"
                  + (f"  C3={p.c3:+.2e} Å³" if p.c3 is not None else "")
                  + (f"  C4={p.c4:+.2e} Å⁴" if p.c4 is not None else "")
                  + ("  WARNING sigma^2 at lower bound" if p.sigma2_at_bound else "")
                  + ("  WARNING C3 at bound" if p.c3_at_bound else "")
                  + ("  WARNING C4 at bound" if p.c4_at_bound else ""))
        if fit_weights and not weights_reliable:
            print(f"       WARNING phase fractions unreliable: {', '.join(reasons)}")
        elif not cn_reliable:
            print(f"       WARNING CN unreliable: {', '.join(reasons)}")
    if formal_cn and catalytic_model is not None:
        out["s02_calibrated"] = False
        out["diagnostic_only"] = True
        out["formal_cn"] = {
            "status": "hypothesis_model_only",
            "rows": [],
            "reject_reason": (
                "catalytic_model is a catalytic-site hypothesis without an experimental CIF; "
                "only diagnostic CN is emitted, never formal CN"
            ),
            "model": None,
        }
        out["cn_status"] = "hypothesis_model_only"
    else:
        _attach_single_site_formal_cn(
            out, res, absorber=absorber, s02_label=s02_label,
            s02_evidence=s02_evidence,
            formal_cn=formal_cn, structure_model=structure_model,
            gate_result=gate_result, rmin=rmin, rmax=rmax,
            include_ms=include_ms, isotropic_deltar=isotropic_deltar,
            hetero_cocupancy=hetero_cocupancy, is_l1=False,
            fit_protocol=main_protocol, verbose=verbose)
    result_qualification.finalize_fit_qualification(out)
    return out


def run(res, identify: bool = True, fit: bool = False,
        absorber_symbol: str | None = None, fit_motif: str | None = None,
        fit_rmin: float | None = None, fit_rmax: float | None = None,
        allow_ambiguous: bool = False, l1_ligand: str = "O",
        l1_geometry: str = "oct", fit_weights: bool = False,
        shared_sigma2: str | list | None = None,
        kweights: tuple | list | None = None,
        include_ms: bool = False,
        vary_c3: bool | list | str = False,
        vary_c4: bool | list | str = False,
        isotropic_deltar: bool = False,
        fit_space: str = "r",
        bvs_restraint: dict | None = None,
        catalytic_model=None,
        hetero_cocupancy: bool = False,
        constraints=None,
        s02: float | None = None,
        s02_source: str | None = None,
        verbose: bool = True,
        formal_cn: bool = False,
        structure_model: StructureModel | None = None,
        gate_result=None,
        xanes_cross_check: bool = False,
        s02_evidence: dict | None = None) -> dict:
    """Single entry point for S6.5 (and optional S7); populates ``res.structure`` and ``res.fit``.

        ``s02`` (B18-2) applies a runtime S0^2 override using a local ``AbsorberConfig``
        copy without mutating ``absorber.ABSORBERS``; uncalibrated elements require
        an explicit value. ``xanes_cross_check`` (T8) appends soft XANES-EXAFS
        warnings only and never alters fit results or ``cn_reliable``.

    """
    out: dict = {}
    if identify or fit:

        if catalytic_model is None:
            out["structure"] = structure_id.identify_result(
                res, absorber_symbol=absorber_symbol,
                l1_ligand=l1_ligand, l1_geometry=l1_geometry,
                fit_rmin=fit_rmin, fit_rmax=fit_rmax, kweights=kweights,
                vary_c3=vary_c3, fit_space=fit_space, s02=s02,
                verbose=verbose)
            res.structure = out["structure"]
    if fit:
        fit_out = fit_identified(
            res, motif_id=fit_motif, absorber_symbol=absorber_symbol,
            rmin=fit_rmin, rmax=fit_rmax,
            allow_ambiguous=allow_ambiguous,
            l1_ligand=l1_ligand, l1_geometry=l1_geometry,
            fit_weights=fit_weights,
            shared_sigma2=shared_sigma2, kweights=kweights,
            include_ms=include_ms, vary_c3=vary_c3, vary_c4=vary_c4,
            isotropic_deltar=isotropic_deltar,
            fit_space=fit_space, bvs_restraint=bvs_restraint,
            catalytic_model=catalytic_model,
            hetero_cocupancy=hetero_cocupancy,
            constraints=constraints,
            s02=s02,
            s02_source=s02_source,
            s02_evidence=s02_evidence,
            verbose=verbose,
            formal_cn=formal_cn,
            structure_model=structure_model,
            gate_result=gate_result)
        out["fit"] = fit_out
        res.fit = fit_out


        if "structure" not in out and isinstance(fit_out, dict):
            out["structure"] = fit_out.get("structure")
            res.structure = out["structure"]
        out["diagnostic_only"] = bool(
            (fit_out.get("qualification") or {}).get(
                "diagnostic_only", fit_out.get("diagnostic_only", True)))
        out["qualification"] = fit_out.get("qualification")
        out["cn_status"] = fit_out.get("cn_status", "diagnostic_only")
        if formal_cn:
            out["formal_cn"] = fit_out.get("formal_cn")
    elif formal_cn:
        out["formal_cn"] = {
            "status": "no_cif",
            "rows": [],
            "reject_reason": "S7 fit was not run (fit=False)",
            "model": (structure_model.to_json()
                      if structure_model is not None else None),
        }
        out["diagnostic_only"] = True
        out["cn_status"] = "no_cif"
    if xanes_cross_check:
        cc = xanes_exafs_cross_check(res, fit_out=out.get("fit"))
        out["xanes_cross_check"] = cc
        res.xanes_cross_check = cc
        if isinstance(out.get("fit"), dict):
            out["fit"]["xanes_cross_check"] = cc
        if verbose and cc["warnings"]:
            for w in cc["warnings"]:
                print(f"  [T8] ⚠ {w['code']}: {w['message']}")
    return out
