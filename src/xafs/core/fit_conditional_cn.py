# -*- coding: utf-8 -*-
"""fit_conditional_cn.py -- P3 conditional CN fitting, defect-model parsing, ``run_conditional_cn``, and ``build_formal_cn_block`` (pure extraction from xafs_fit.py).

Pure structural split: function bodies match the original xafs_fit.py verbatim with no logic changes.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

import artemis
import cn_table
import structure_id
import structure_lib
import xafs_writer
from absorber import get_absorber
from structure_model import CNError, StructureModel, validate_formal
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError

from fit_protocol import build_fit_protocol  # noqa: E402
from fit_shell_plan import (  # noqa: E402,F401
    CN_SYSTEMATIC_BUDGET, _num, _s02_calibrated_flag,
)


# ================================================================

# ================================================================
CN_RATIO_OK_LO, CN_RATIO_OK_HI = 0.7, 1.3
CN_RATIO_WARN_LO, CN_RATIO_WARN_HI = 0.6, 1.4


def _resolve_first_shell_idxs(plan_shells: list, path_links: list | None,
                              n_paths: int) -> list[int]:
    """Identify all first-shell path indices, including Rayleigh-grouped subshells linked via ``path_links``."""
    first_idxs: list[int] = []
    if plan_shells:
        ss_shells = [
            (i, float(s.get("reff", s.get("reff_mean", 0.0))))
            for i, s in enumerate(plan_shells)
            if s.get("kind") != "ms" and i < n_paths
        ]
        if ss_shells:
            min_r = min(r for _, r in ss_shells)
            first_idxs = [i for i, r in ss_shells if abs(r - min_r) < 1e-6]
    if not first_idxs and n_paths > 0:
        first_idxs = [0]

    first_set = set(first_idxs)
    changed = True
    while changed:
        changed = False
        for link in (path_links or []):
            if not isinstance(link, dict) or link.get("degen_ratio") is None:
                continue
            t = int(link.get("target", -1))
            s = int(link.get("source", -1))
            if not (0 <= t < n_paths and 0 <= s < n_paths):
                continue
            if (plan_shells and (
                    (t < len(plan_shells) and plan_shells[t].get("kind") == "ms")
                    or (s < len(plan_shells) and plan_shells[s].get("kind") == "ms"))):
                continue
            if (t in first_set) != (s in first_set):
                first_set.add(t)
                first_set.add(s)
                changed = True
    return sorted(first_set)


def _rewire_first_shell_links(path_links: list | None,
                              first_shell_idxs: list[int],
                              n0_per_path: list[float],
                              ref_idx: int) -> list[dict]:
    """Re-root all ``degen_ratio`` constraints among first-shell subshells cleanly to ``ref_idx`` without cycles."""
    first_set = set(first_shell_idxs)
    links: dict[int, dict] = {}
    for link in (path_links or []):
        t = int(link["target"])
        s = int(link["source"])
        if t in first_set and s in first_set and link.get("degen_ratio") is not None:
            continue
        links[t] = dict(link)
    for i in first_shell_idxs:
        if i == ref_idx:
            continue
        prev = links.get(i)
        ratio = (n0_per_path[i] / n0_per_path[ref_idx]
                 if n0_per_path[ref_idx] > 0 else 1.0)
        links[i] = {
            "target": i,
            "source": ref_idx,
            "degen_ratio": round(ratio, 6),
            "share_deltar": bool(prev.get("share_deltar", False)) if prev else False,
            "share_sigma2": bool(prev.get("share_sigma2", False)) if prev else False,
        }
    return list(links.values())


def build_conditional_fit_args(
        plan: dict, n0_mapping: dict, ref_idx: int | None = None) -> dict:
    """Build ``artemis.fit_r_space`` arguments for conditional CN fitting.

    Stage 1 (fixed N): ``vary_n=[]``, ``path_degen=n0_per_path`` (all shells fixed at N₀).
    Stage 2 (conditional CN): ``vary_n=[ref_idx]`` (refine only the primary first-shell path); remaining first-shell paths link via ``path_links.degen_ratio = N0_j / N0_ref``; higher shells stay fixed.

    Returns:
        Dict with ``fit_args``, ``ref_idx`` (largest-N₀ first-shell index), and ``n0_total``.
    """
    n0_per_path = n0_mapping["n0_per_path"]
    path_links = list(n0_mapping.get("path_links") or [])
    n_paths = len(n0_per_path)
    plan_shells = plan.get("shells", [])

    first_shell_idxs = _resolve_first_shell_idxs(
        plan_shells, path_links, n_paths)

    ref_idx = ref_idx if ref_idx is not None else \
        max(first_shell_idxs, key=lambda i: n0_per_path[i])
    ref_idx = int(ref_idx)
    if ref_idx < 0 or ref_idx >= n_paths:
        raise XAFSConfigError(
            "FIT", f"ref_idx {ref_idx} outside path range 0-{n_paths-1}")

    n0_total = sum(n0_per_path[i] for i in first_shell_idxs)
    rewired_links = _rewire_first_shell_links(
        path_links, first_shell_idxs, n0_per_path, ref_idx)

    fit_args = {
        "vary_n": [ref_idx],
        "path_degen": [round(v, 6) for v in n0_per_path],
        "path_links": rewired_links,
    }
    return {
        "fit_args": fit_args,
        "ref_idx": ref_idx,
        "n0_total": round(n0_total, 6),
        "first_shell_idxs": first_shell_idxs,
    }


def compute_n_ratio(fit_result: dict, n0_mapping: dict,
                    ref_idx: int | None = None) -> dict:
    """Compute N / N₀ from a fit result as ``(Σ first-shell fitted N) / (Σ first-shell N₀)``.

    Returns:
        Dict with ``n_ratio``, ``n_fit_total``, ``n0_total``, and ``n_status`` ("ok", "warning", "out_of_range", or "undef").
    """
    paths = fit_result.get("paths", [])
    n0_per_path = n0_mapping.get("n0_per_path", [])
    plan_shells = fit_result.get("shells", []) or \
        n0_mapping.get("plan_shells", [])

    if not paths or not n0_per_path:
        return {"n_ratio": None, "n_fit_total": None, "n0_total": None,
                "n_status": "undef"}


    first_idxs = _resolve_first_shell_idxs(
        plan_shells, n0_mapping.get("path_links"), len(paths))

    n_fit_total = 0.0
    n0_total = 0.0
    for i in first_idxs:
        if i < len(paths):
            n_fit_total += float(paths[i].degen or 0.0)
        if i < len(n0_per_path):
            n0_total += float(n0_per_path[i])

    if n0_total <= 0:
        return {"n_ratio": None, "n_fit_total": round(n_fit_total, 6),
                "n0_total": round(n0_total, 6), "n_status": "undef"}

    n_ratio = n_fit_total / n0_total
    status = check_n_ratio(n_ratio)

    return {
        "n_ratio": round(n_ratio, 6),
        "n_fit_total": round(n_fit_total, 6),
        "n0_total": round(n0_total, 6),
        "n_status": status,
    }


def check_n_ratio(n_ratio: float) -> str:
    """Check N / N₀ against P3 range gates:
        - [0.7, 1.3]: ``ok``
        - [0.6, 0.7) or (1.3, 1.4]: ``warning``
        - < 0.6 or > 1.4: ``out_of_range`` (requires a quantitative defect model, else rejected).
    """
    if n_ratio is None:
        return "undef"
    if n_ratio < CN_RATIO_WARN_LO or n_ratio > CN_RATIO_WARN_HI:
        return "out_of_range"
    if n_ratio < CN_RATIO_OK_LO or n_ratio > CN_RATIO_OK_HI:
        return "warning"
    return "ok"


# ================================================================

# ================================================================
def parse_defect_model(spec: str | dict) -> dict:
    """[Implements: EQ-06] Parse and normalize a defect model specification (dict or JSON string).

    Supported formats:
        - ``{"type": "nanoparticle", "diameter_nm": 2.5, "shape": "spherical", "lattice": "fcc"}``
        - ``{"type": "vacancy", "site": "O1", "fraction": 0.1}``
        - ``{"type": "custom", "expected_n_ratio": 0.75, "uncertainty": 0.10, "justification": "..."}``

    Returns:
        Normalized dict containing ``type``, ``expected_n_ratio``, ``uncertainty``, and ``model_dependent`` (bool).
    """
    if isinstance(spec, str):
        import json as _json
        try:
            spec = _json.loads(spec)
        except _json.JSONDecodeError as exc:
            raise XAFSConfigError(
                "FIT", f"Defect-model JSON parse failed: {exc}") from exc
    if not isinstance(spec, dict):
        raise XAFSConfigError(
            "FIT", "Defect model must be a JSON object or dict")

    mtype = str(spec.get("type", "")).lower()
    if mtype not in ("nanoparticle", "vacancy", "custom"):
        raise XAFSConfigError(
            "FIT", f"Unknown defect-model type: {mtype!r} (supports nanoparticle/vacancy/custom)")

    result = {"type": mtype, "model_dependent": True}

    if mtype == "nanoparticle":
        dia = spec.get("diameter_nm")
        lattice = str(spec.get("lattice", "")).lower()
        if dia is None:
            raise XAFSConfigError(
                "FIT", "nanoparticle defect model requires diameter_nm")
        try:
            dia_nm = float(dia)
        except (TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", f"nanoparticle diameter_nm={dia!r} must be numeric") from exc
        if not math.isfinite(dia_nm) or dia_nm <= 0.0:
            raise XAFSConfigError(
                "FIT", f"nanoparticle diameter_nm={dia!r} must be > 0 nm")
        if lattice not in ("fcc", "hcp", "bcc"):
            raise XAFSConfigError(
                "FIT", f"nanoparticle model supports only fcc/hcp/bcc; received {lattice!r}")
        shape = str(spec.get("shape", "spherical")).strip().lower()
        if shape not in ("spherical", "hemispherical"):
            raise XAFSConfigError(
                "FIT", f"nanoparticle shape={shape!r} supports only 'spherical' / 'hemispherical'")
        r1_raw = spec.get("r1_A", spec.get("r1"))
        if r1_raw is not None:
            try:
                r1_val = float(r1_raw)
            except (TypeError, ValueError) as exc:
                raise XAFSConfigError(
                    "FIT", f"nanoparticle r1_A={r1_raw!r} must be numeric") from exc
            if not math.isfinite(r1_val) or r1_val <= 0.0:
                raise XAFSConfigError(
                    "FIT", f"nanoparticle r1_A={r1_raw!r} must be > 0 A")
        elif spec.get("absorber") is not None:
            abs_sym = str(spec["absorber"]).strip().capitalize()
            rcov = artemis.COVALENT_RADII.get(abs_sym)
            if rcov is None:
                raise XAFSConfigError(
                    "FIT", f"nanoparticle absorber {spec['absorber']!r} is unknown; provide r1_A explicitly")
            r1_val = 2.0 * float(rcov)
        else:

            r1_val = 2.55

        d_a = dia_nm * 10.0
        d_eff_a = d_a / (2.0 ** (1.0 / 3.0)) if shape == "hemispherical" else d_a
        u = r1_val / d_eff_a
        if u >= 1.0:
            raise XAFSConfigError(
                "FIT", f"nanoparticle diameter d={dia_nm} nm ({d_eff_a:.2f} A) <= first-shell bond length "
                       f"r1={r1_val:.2f} A (u={u:.3f} >= 1); spherical-cutoff model is invalid")
        expected = 1.0 - 1.5 * u + 0.5 * u ** 3
        result["expected_n_ratio"] = round(max(0.0, expected), 6)
        result["uncertainty"] = float(spec.get("uncertainty", 0.10))
        result["diameter_nm"] = dia_nm
        result["lattice"] = lattice
        result["shape"] = shape
        result["r1_A"] = round(r1_val, 4)
        result["u_ratio"] = round(u, 6)

    elif mtype == "vacancy":
        site = spec.get("site")
        fraction = spec.get("fraction")
        if site is None or fraction is None:
            raise XAFSConfigError(
                "FIT", "vacancy defect model requires site and fraction")
        result["expected_n_ratio"] = round(1.0 - float(fraction), 6)
        result["uncertainty"] = float(spec.get("uncertainty", 0.10))
        result["site"] = str(site)
        result["fraction"] = float(fraction)

    else:  # custom
        ratio = spec.get("expected_n_ratio")
        uncertainty = spec.get("uncertainty")
        if ratio is None or uncertainty is None:
            raise XAFSConfigError(
                "FIT", "custom defect model requires expected_n_ratio and uncertainty")
        result["expected_n_ratio"] = float(ratio)
        result["uncertainty"] = float(uncertainty)
        result["justification"] = str(spec.get("justification", ""))

    return result


def check_defect_model(n_ratio: float, defect_model: dict) -> dict:
    """Check whether the observed N / N₀ falls within the expected uncertainty of the defect model.

    Returns:
        Dict with ``ok`` (bool), ``status`` ("defect_ok", "defect_model_mismatch", or "defect_model_missing"), and ``detail``.
    """
    if defect_model is None:
        return {"ok": False, "status": "defect_model_missing",
                "detail": "N/N0 out of range but no quantitative defect model supplied"}
    expected = defect_model.get("expected_n_ratio")
    uncertainty = defect_model.get("uncertainty", 0.10)
    if expected is None:
        return {"ok": False, "status": "defect_model_missing",
                "detail": "Defect model is missing expected_n_ratio"}
    if abs(n_ratio - expected) <= uncertainty:
        return {"ok": True, "status": "defect_ok",
                "detail": f"N/N0={n_ratio:.3f} is within model expectation {expected:.3f}+/-{uncertainty:.2f}"}
    return {"ok": False, "status": "defect_model_mismatch",
            "detail": f"N/N0={n_ratio:.3f} deviates from model expectation {expected:.3f}+/-{uncertainty:.2f}"}




# ================================================================

# ================================================================
def _conditional_fit_qualified(cond_fit: dict, cond_paths: list,
                               first_shell_idxs: list, *,
                               fixed_n: bool = False) -> tuple[bool, list]:
    """Independently qualify each fit's raw metrics; fixed N has no N error gate."""
    stage = "fixed-N" if fixed_n else "conditional-CN"
    reasons: list[str] = []
    cond_fit = cond_fit or {}
    rf = _num(cond_fit.get("r_factor"))
    de0 = _num(cond_fit.get("delta_e0"))
    nv = _num(cond_fit.get("n_variables"))
    nidp = _num(cond_fit.get("n_independent"))
    if cond_fit.get("rank_deficient") is True:
        reasons.append(f"{stage} Jacobian is rank-deficient")
    if rf is None or not (0.0 <= rf <= 0.08):
        reasons.append(f"{stage} Rf={rf} missing/invalid or > 0.08")
    if de0 is None or not (abs(de0) < 15.0):
        reasons.append(f"{stage} |Delta E0|={de0} missing/invalid or >= 15 eV")
    if (nv is None or nidp is None or isinstance(cond_fit.get("n_variables"), bool)
            or nv < 0 or not nv.is_integer() or not (nv < nidp)):
        reasons.append(f"{stage} N_var={nv} >= N_idp={nidp} or invalid degrees of freedom (overfit)")
    first = {int(i) for i in (first_shell_idxs or [])}
    if not cond_paths or not first or any(i < 0 or i >= len(cond_paths) for i in first):
        reasons.append(f"{stage} path/first-shell raw record missing or incomplete")
    for i, p in enumerate(cond_paths or []):
        label = p.get("label", i)
        nval = _num(p.get("N"))
        if not fixed_n and (nval is None or nval < 0):
            reasons.append(f"{stage} {label} N missing/non-finite/negative")
        drv = p.get("delta_r")
        if drv is not None and _num(drv) is None:
            reasons.append(f"{stage} {label} Delta R is non-finite")
        sigma2 = _num(p.get("sigma2"))
        if sigma2 is None or sigma2 <= 5e-4 or p.get("sigma2_at_bound") is True:
            reasons.append(f"{stage} {label} sigma^2 missing/invalid or at lower bound")
        if i in first and not fixed_n:
            ne = p.get("N_err")
            if ne is None:
                reasons.append(f"{stage} {label} first-shell N formal uncertainty missing")
            elif (_num(ne) is None or nval is None
                  or float(ne) < 0 or float(ne) > 4.0
                  or float(ne) > 0.5 * nval):
                reasons.append(f"{stage} {label} N formal uncertainty too large or invalid")
    return (not reasons), reasons


def run_conditional_cn(
    res, plan: dict, n0_mapping: dict,
    absorber_symbol: str, s02: float,
    ref_idx: int | None = None,
    kmin: float = 3.0, kmax: float = 12.0,
    rmin: float | None = None, rmax: float | None = None,
    kweight: int | tuple | list | None = None,
    shared_sigma2: str | None = None,
    rmin_source: str = "model_auto",
    rmax_source: str = "model_auto",
    verbose: bool = True
) -> dict:
    """P3 end-to-end conditional CN workflow: fixed-N fit -> conditional CN (single first-shell scale factor) -> free-N control -> Hamilton F-test consistency check.

    Args:
        res: S1-S6 ``PipelineResult`` containing ``chi_k`` and ``ft``.
        plan: Output of ``select_shell_paths`` (files, degens, labels, shells, rmin, rmax).
        n0_mapping: Output of ``map_n0_to_plan`` (n0_per_path, path_links, ...).
        absorber_symbol: Absorbing element symbol.
        s02: Calibrated S₀² value.
        ref_idx: First-shell reference path index (defaults to largest-N₀ first-shell path).
        kmin / kmax: FT k window.
        rmin / rmax: Fit R window (defaults to plan values).
        verbose: Whether to print progress.

    Returns:
        Dict containing ``conditional_cn`` with ``n_ratio``, ``n_fit_total``, ``n0_total``, ``n_status``, ``ref_idx``, ``first_shell_idxs``, ``fixed_n_fit``, ``conditional_n_fit``, ``free_n_fit``, ``hamilton_f_test``, ``consistency_passed``, ``fixed_n_paths``, and ``conditional_n_paths``.
    """
    n0_per_path = n0_mapping["n0_per_path"]
    path_links = list(n0_mapping.get("path_links") or [])
    n_paths = len(n0_per_path)
    plan_shells = plan.get("shells", [])
    fit_kweight = (res.ft.kweight if kweight is None else
                   (tuple(int(w) for w in kweight)
                    if isinstance(kweight, (list, tuple, set))
                    else int(kweight)))

    if rmin is None:
        rmin = float(plan.get("rmin", 1.0))
    if rmax is None:
        rmax = float(plan.get("rmax", 4.0))


    first_shell_idxs = _resolve_first_shell_idxs(
        plan_shells, path_links, n_paths)


    if ref_idx is None:
        ref_idx = max(first_shell_idxs, key=lambda i: n0_per_path[i])
    ref_idx = int(ref_idx)
    if ref_idx < 0 or ref_idx >= n_paths:
        raise XAFSConfigError(
            "FIT", f"ref_idx {ref_idx} outside path range 0-{n_paths-1}")

    n0_total = sum(float(n0_per_path[i]) for i in first_shell_idxs)
    if n0_total <= 0:
        raise XAFSConfigError(
            "FIT", f"First-shell N0 sum is {n0_total}; cannot compute N/N0")


    if verbose:
        print(f"  [P3-1] Fixed-N fit: n_paths={n_paths}, "
              f"vary_n=[], N fixed to N0")
    _ms_links = plan.get("ms_links") or None
    _iso_dr = bool(plan.get("isotropic_deltar", False))
    _s2_mode = ("all" if str(shared_sigma2 or "").strip().lower() == "all"
                else "none")
    _s2_groups = [list(range(n_paths))] if _s2_mode == "all" else None
    fit_fixed = artemis.fit_r_space(
        res.chi_k, res.ft, plan["files"],
        rmin=rmin, rmax=rmax,
        kmin=res.ft.kmin, kmax=res.ft.kmax,
        kweight=fit_kweight,
        s02=s02, vary_delta_e0=True, vary_n=[],
        path_degen=[round(v, 6) for v in n0_per_path],
        path_labels=plan["labels"],
        ms_links=_ms_links,
        isotropic_deltar=_iso_dr,
        sigma2_groups=_s2_groups,
        fit_space="r")


    rewired_links = _rewire_first_shell_links(
        path_links, first_shell_idxs, n0_per_path, ref_idx)

    if verbose:
        print(f"  [P3-2] Conditional-CN fit: vary_n=[{ref_idx}], "
              f"path_links={len(rewired_links)} (non-reference first-shell paths bound to reference)")
    fit_conditional = artemis.fit_r_space(
        res.chi_k, res.ft, plan["files"],
        rmin=rmin, rmax=rmax,
        kmin=res.ft.kmin, kmax=res.ft.kmax,
        kweight=fit_kweight,
        s02=s02, vary_delta_e0=True, vary_n=[ref_idx],
        path_degen=[round(v, 6) for v in n0_per_path],
        path_labels=plan["labels"],
        path_links=rewired_links,
        ms_links=_ms_links,
        isotropic_deltar=_iso_dr,
        sigma2_groups=_s2_groups,
        fit_space="r")


    if verbose:
        print(f"  [P3-3] Free-N control fit: vary_n=True, all N free")
    try:
        fit_free = artemis.fit_r_space(
            res.chi_k, res.ft, plan["files"],
            rmin=rmin, rmax=rmax,
            kmin=res.ft.kmin, kmax=res.ft.kmax,
            kweight=fit_kweight,
            s02=s02, vary_delta_e0=True, vary_n=True,
            path_degen=[round(v, 6) for v in n0_per_path],
            path_labels=plan["labels"],
            ms_links=_ms_links,
            isotropic_deltar=_iso_dr,
            sigma2_groups=_s2_groups,
            fit_space="r")
    except XAFSConfigError:
        fit_free = None


    n_fit_total = 0.0
    for i in first_shell_idxs:
        if i < len(fit_conditional.paths):
            n_fit_total += float(fit_conditional.paths[i].degeneracy or 0.0)

    n_ratio = n_fit_total / n0_total
    n_status = check_n_ratio(n_ratio)


    try:
        ftest = artemis.shell_f_test(fit_fixed, fit_conditional)
    except XAFSError as exc:
        ftest = {"F": None, "confidence": None, "significant": False,
                 "valid": False, "error": getattr(exc, "message", str(exc))}





    ftest_valid = bool(ftest.get("valid", False))
    ftest_significant = bool(ftest.get("significant", False))
    cond_qualified, cond_reasons = _conditional_fit_qualified(
        {"r_factor": float(fit_conditional.r_factor),
         "delta_e0": float(fit_conditional.delta_e0),
         "n_variables": int(fit_conditional.n_variables),
         "n_independent": float(fit_conditional.n_independent),
         "rank_deficient": bool(getattr(fit_conditional, "rank_deficient", False))},
        [{"label": p.label, "N": float(p.degeneracy),
          "N_err": artemis.nidp_scaled_error(
              p.n_err, getattr(fit_conditional, "nidp_scale_factor", None)),
          "sigma2": float(p.sigma2),
          "sigma2_at_bound": bool(getattr(p, "sigma2_at_bound", False))}
         for p in fit_conditional.paths],
        first_shell_idxs)
    fixed_qualified, fixed_reasons = _conditional_fit_qualified(
        {"r_factor": float(fit_fixed.r_factor),
         "delta_e0": float(fit_fixed.delta_e0),
         "n_variables": int(fit_fixed.n_variables),
         "n_independent": float(fit_fixed.n_independent),
         "rank_deficient": bool(getattr(fit_fixed, "rank_deficient", False))},
        [{"label": p.label, "sigma2": float(p.sigma2),
          "sigma2_at_bound": bool(getattr(p, "sigma2_at_bound", False))} for p in fit_fixed.paths],
        first_shell_idxs, fixed_n=True)
    consistency_passed = (
        n_status in ("ok", "warning")
        and ftest_valid
        and not ftest_significant
        and cond_qualified and fixed_qualified
    )

    if verbose:
        print(f"  [P3-4] N/N₀ = {n_ratio:.4f} ({n_status}), "
              f"F-test valid={ftest_valid} significant={ftest_significant}, "
              f"fixed_qualified={fixed_qualified}, conditional_qualified={cond_qualified}, "
              f"consistency_passed={consistency_passed}")

    actual_kws = tuple(int(v) for v in
                       (getattr(fit_conditional, "kweights", None) or ()))
    if not actual_kws:
        actual_kws = (tuple(int(v) for v in fit_kweight)
                      if isinstance(fit_kweight, (list, tuple, set))
                      else (int(fit_kweight),))
    kweight_value = (int(actual_kws[0]) if len(actual_kws) == 1
                     else ",".join(str(int(v)) for v in actual_kws))
    conditional_protocol = build_fit_protocol(
        absorber_symbol=absorber_symbol,
        edge=getattr(get_absorber(absorber_symbol), "edge", ""),
        data_sha256=getattr(res, "data_sha256", "") or "",
        fit=fit_conditional,
        include_ms=bool(plan.get("ms_links")),
        isotropic_deltar=False,
        hetero_cocupancy=False,
        active_c3=None, active_c4=None,
        shared_sigma2=(_s2_mode == "all"),
        shared_sigma2_mode=_s2_mode,
        constraints_active=False,
        bvs_active=False, weight_mode=False,
        ms_path_count=len(plan.get("ms_links") or []),
        rmin_source=rmin_source, rmax_source=rmax_source,
        kweights_override=actual_kws,
        fallback={"kmin": float(res.ft.kmin),
                  "kmax": float(res.ft.kmax),
                  "kweights": actual_kws, "fit_space": "r",
                  "rmin": float(rmin), "rmax": float(rmax),
                  "s02": float(s02), "paths": fit_conditional.paths,
                  "lattice_strain": None, "sigma2_groups": _s2_groups})

    return {
        "n_ratio": round(n_ratio, 6),
        "n_fit_total": round(n_fit_total, 6),
        "n0_total": round(n0_total, 6),
        "n_status": n_status,
        "ref_idx": ref_idx,
        "first_shell_idxs": first_shell_idxs,
        "fixed_n_fit": {
            "r_factor": float(fit_fixed.r_factor),
            "n_variables": int(fit_fixed.n_variables),
            "n_independent": float(fit_fixed.n_independent),
            "delta_e0": float(fit_fixed.delta_e0),
            "overfit": bool(fit_fixed.overfit),
        },
        "conditional_n_fit": {
            "r_factor": float(fit_conditional.r_factor),
            "n_variables": int(fit_conditional.n_variables),
            "n_independent": float(fit_conditional.n_independent),
            "delta_e0": float(fit_conditional.delta_e0),
            "overfit": bool(fit_conditional.overfit),
        },
        "free_n_fit": ({
            "r_factor": float(fit_free.r_factor),
            "n_variables": int(fit_free.n_variables),
            "n_independent": float(fit_free.n_independent),
            "delta_e0": float(fit_free.delta_e0),
            "overfit": bool(fit_free.overfit),
        } if fit_free is not None else {"skipped_due_to_n_idp": True}),
        "hamilton_f_test": {
            "F": ftest.get("F"),
            "confidence": ftest.get("confidence"),
            "significant": ftest_significant,
            "valid": ftest_valid,
            "p_value": (None if ftest.get("confidence") is None
                        else float(max(0.0, 1.0 - float(ftest.get("confidence"))))),
        },
        "consistency_passed": bool(consistency_passed),
        "qualification_reasons": fixed_reasons + cond_reasons,
        "kmin": float(res.ft.kmin),
        "kmax": float(res.ft.kmax),
        "kweight": kweight_value,
        "fit_protocol": conditional_protocol,
        "error_convention": "ifeffit_nidp_scaled",
        "fixed_n_paths": [
            {"label": p.label, "reff": float(p.r),
             "N": float(p.degeneracy),
             "N_err": artemis.nidp_scaled_error(
                 p.n_err, getattr(fit_fixed, "nidp_scale_factor", None)),
             "N_err_grid": (float(p.n_err) if p.n_err is not None else None),
             "delta_r": float(p.delta_r),
             "sigma2": float(p.sigma2)}
            for p in fit_fixed.paths
        ],
        "conditional_n_paths": [
            {"label": p.label, "reff": float(p.r),
             "N": float(p.degeneracy),
             "N_err": artemis.nidp_scaled_error(
                 p.n_err, getattr(fit_conditional, "nidp_scale_factor", None)),
             "N_err_grid": (float(p.n_err) if p.n_err is not None else None),
             "delta_r": float(p.delta_r),
             "sigma2": float(p.sigma2)}
            for p in fit_conditional.paths
        ],
    }


def build_formal_cn_block(
    *,
    conditional_cn: dict,
    plan: dict,
    n0_mapping: dict,
    structure_model: StructureModel,
    absorber,
    cn_systematics: dict | None = None,
    s02_source: str = "absorber.py",
    data_sha256: str = "",
    software_version: str = cn_table.SOFTWARE_VERSION,
    cn_reliable: bool | None = None,
    reliability_reasons: list[str] | None = None,
    s02_evidence: dict | None = None,
) -> dict:
    """Convert conditional CN results into a formal CN block with full §4.4 provenance.

    Hard precondition: if the primary fit has ``cn_reliable=False`` (Rf > 0.08, |ΔE₀| ≥ 15 eV, self-absorption cn_gate, bound-hitting parameters, or overfitting), formal CN rows are unconditionally rejected regardless of conditional-CN consistency.

    When ``consistency_passed=True``, emits ``status="ok"`` with one row per path (``n_status="fitted"`` for first shell, ``"fixed"`` for higher shells); otherwise emits ``status="consistency_failed"`` with ``rows=[]`` and auditable rejection reasons.
    """
    model = structure_model.to_json()
    if cn_reliable is False:
        detail = "; ".join(reliability_reasons or []) or "main-fit reliability gate failed"
        return {
            "status": "consistency_failed",
            "rows": [],
            "reject_reason": ("Main-fit CN gate rejected (" + detail
                              + "); formal CN table not emitted"),
            "model": model,
            "cn_reliable": False,
        }
    if not _s02_calibrated_flag(absorber, s02_source, s02_evidence):
        return {
            "status": "s02_uncalibrated", "rows": [],
            "reject_reason": ("S0^2 lacks calibrated provenance or element/value/certificate hash is inconsistent; "
                              "manual override is diagnostic only; formal CN table not emitted"),
            "s02_calibrated": False, "model": model,
        }
    cond_fit = conditional_cn.get("conditional_n_fit") or {}
    rf = float(cond_fit.get("r_factor", 1.0))
    overall_n_status = str(conditional_cn.get("n_status") or "")
    ftest = conditional_cn.get("hamilton_f_test") or {}
    paths = conditional_cn.get("conditional_n_paths") or []
    first_shell_idxs = list(conditional_cn.get("first_shell_idxs") or [])
    reasons = []
    if overall_n_status not in ("ok", "warning"):
        reasons.append(
            f"N/N₀={conditional_cn.get('n_ratio')} "
            f"({overall_n_status}) is out of range and no quantitative defect model was supplied")

    if not bool(ftest.get("valid", False)):
        reasons.append("Hamilton F-test is not executable (insufficient degrees of freedom/missing chi-square); "
                       "fixed-N consistency cannot be claimed")
    elif bool(ftest.get("significant")):
        p_value = ftest.get("p_value")
        reasons.append(
            "Free N significantly improves the fit (Hamilton F-test"
            + (f" p={float(p_value):.4g}" if p_value is not None else "")
            + "); fixed N is inconsistent")


    _qualified, fit_reasons = _conditional_fit_qualified(
        cond_fit, paths, first_shell_idxs)
    reasons.extend(fit_reasons)
    fixed_paths = conditional_cn.get("fixed_n_paths") or []
    _fixed_qualified, fixed_reasons = _conditional_fit_qualified(
        conditional_cn.get("fixed_n_fit") or {}, fixed_paths,
        first_shell_idxs, fixed_n=True)
    reasons.extend(fixed_reasons)
    expected_paths = len(plan.get("shells") or [])
    if len(fixed_paths) != expected_paths:
        reasons.append("Fixed-N path raw-record count disagrees with shell plan")
    if len(paths) != expected_paths:
        reasons.append("Conditional-CN path raw-record count disagrees with shell plan")


    if not conditional_cn.get("consistency_passed") or reasons:
        return {
            "status": "consistency_failed",
            "rows": [],
            "reject_reason": "; ".join(reasons) or "conditional-CN consistency failed",
            "model": model,
        }

    first_shell = {int(i) for i in first_shell_idxs}
    n0_per_path = list(n0_mapping.get("n0_per_path") or [])
    shells = plan.get("shells") or []
    systematics = (cn_systematics or {}).get("relative_1sigma")
    if systematics is None:
        systematics = float(CN_SYSTEMATIC_BUDGET["relative_1sigma"])
    row_gate = "passed" if overall_n_status == "ok" else "warning"
    row_flags = ("consistency_passed" if overall_n_status == "ok"
                 else "consistency_passed;n_ratio_warning")
    extra_assumptions = []
    kw_val = conditional_cn.get("kweight", "")
    if isinstance(kw_val, str) and "," in kw_val:
        extra_assumptions.append(f"multi_kweight={kw_val}")
    if (conditional_cn.get("fit_protocol") or {}).get("shared_sigma2_mode") == "all":
        extra_assumptions.append("shared_sigma2=all")
    assumptions = ";".join([
        "first_shell_single_scale_factor",
        "higher_shells_fixed_at_N0",
        "hamilton_f_test_nonsignificant",
        "data_sha256_over_input_files",
        *extra_assumptions,
    ])

    rows: list[dict] = []
    for i, shell in enumerate(shells):
        if i >= len(paths):
            break
        path = paths[i]
        fitted = i in first_shell
        n_fit = float(path.get("N") or 0.0)
        n0 = (float(n0_per_path[i]) if i < len(n0_per_path)
              else float(shell.get("degen") or 0.0))
        n_ratio = ((n_fit / n0) if fitted and n0 > 0
                   else (1.0 if not fitted else ""))
        row = {column: "" for column in cn_table.CN_TABLE_COLUMNS}
        row.update({
            "phase_id": structure_model.model_id,
            "model_level": structure_model.model_level,
            "source_type": structure_model.source_type,
            "source_ref": structure_model.source_ref,
            "source_cif_sha256": structure_model.source_cif_sha256,
            "absorber_site": structure_model.absorber_site,
            "shell_group": "first_shell" if fitted else "higher_shell",
            "shell_label": shell.get("label", ""),
            "scatterer": shell.get("scatterer", ""),
            "r_cif": float(shell.get("reff")
                           or shell.get("reff_mean") or 0.0),
            "n0": n0,
            "n0_members": shell.get("n_members", ""),
            "n_fit": n_fit,
            "n_status": "fitted" if fitted else "fixed",
            "n_ratio": n_ratio,
            "n_err_formal": (path.get("N_err") if fitted else ""),
            "n_err_systematic": (systematics if fitted else ""),
            "delta_r": path.get("delta_r", ""),
            "sigma2": path.get("sigma2", ""),
            "delta_e0": cond_fit.get("delta_e0", ""),
            "rf": rf,
            "s02": absorber.s02,
            "s02_source": s02_source,
            "s02_calibrated": _s02_calibrated_flag(absorber, s02_source, s02_evidence),
            "kmin": conditional_cn.get("kmin", ""),
            "kmax": conditional_cn.get("kmax", ""),
            "kweight": conditional_cn.get("kweight", ""),
            "rmin": plan.get("rmin", ""),
            "rmax": plan.get("rmax", ""),
            "n_idp": cond_fit.get("n_independent", ""),
            "n_variables": cond_fit.get("n_variables", ""),
            "cn_label": "cn_conditional",
            "gate_status": row_gate,
            "reject_reason": "",
            "flags": row_flags,
            "assumptions": assumptions,
            "data_sha256": data_sha256,
            "software_version": software_version,
        })
        rows.append(row)
    return {"status": "ok", "rows": rows, "reject_reason": None,
            "model": model,
            "cn_systematics": (dict(cn_systematics) if cn_systematics else {
                "relative_1sigma": systematics})}
