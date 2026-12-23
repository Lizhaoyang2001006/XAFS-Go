# -*- coding: utf-8 -*-
"""fit_multisite_cn.py -- P5-D multi-site formal CN (``--absorber-site all``; pure extraction from xafs_fit.py).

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

from fit_conditional_cn import (  # noqa: E402
    _conditional_fit_qualified, build_formal_cn_block, check_n_ratio,
)
from fit_protocol import (  # noqa: E402
    build_fit_protocol, protocol_mismatch_reasons, protocol_support_reasons,
)
from fit_shell_plan import (  # noqa: E402
    CN_SYSTEMATIC_BUDGET, _num, _s02_calibrated_flag, _t5_s02_hint,
    map_n0_to_plan, select_shell_paths,
)



# ================================================================
def _site_fractional(model: StructureModel) -> list[float]:
    """Extract fractional coordinates for an absorber site from ``StructureModel`` (falling back to parsing ``source_cif`` if ``asym_sites`` is absent)."""
    label = str(model.absorber_site or "")
    m = re.match(r"frac:\(([^,]+),([^,]+),([^)]+)\)", label)
    if m:
        return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    for site in (model.asym_sites or []):
        if str(site.get("label")) == label:
            return [float(site["x"]), float(site["y"]), float(site["z"])]
    if model.source_cif and Path(model.source_cif).is_file():
        import phase_pack
        parsed = phase_pack.parse_cif(model.source_cif)
        for site in parsed.get("sites", []):
            if str(site.get("label")) == label:
                fx, fy, fz = site["fract"]
                return [float(fx), float(fy), float(fz)]
    raise CNError(
        "absorber_site_missing",
        f"{model.model_id}: fractional coordinates not found for absorber site {label!r}")


def _site_motif_from_model(model: StructureModel) -> structure_lib.Motif:
    """Build a site-specific cluster motif from a CIF and absorber coordinates without writing to the production structure library."""
    if not model.source_cif:
        raise CNError("no_cif", f"{model.model_id}: missing source_cif")
    sites, occs = artemis.read_cif_sites(
        model.source_cif, absorber=model.absorber, rmax=6.0,
        absorber_fract=_site_fractional(model), with_occupancy=True)
    if not sites:
        raise CNError(
            "absorber_missing",
            f"{model.model_id}@{model.absorber_site}: no neighbours within rmax=6.0 A")


    safe_id = re.sub(r"[^A-Za-z0-9_.@-]+", "_",
                     f"{model.model_id}@{model.absorber_site}")
    return structure_lib.Motif(
        id=safe_id,
        absorber=model.absorber,
        kind="cluster",
        nuclearity="m1",
        source={"type": "cif_site", "ref": model.source_ref or ""},
        sites=sites,
        shell_expect=structure_lib.geometric_shells(sites, occs=occs),
        absorber_site=model.absorber_site,
        source_ref=model.source_ref,
        source_cif_sha256=model.source_cif_sha256,
        model_level=model.model_level,
        provenance_status=model.provenance_status,
    )


def _first_shell_stats(rows: list[dict]) -> dict:
    """Aggregate N₀, N_fit, uncertainty, and bond length across first-shell rows in a site's formal CN output."""
    first = [r for r in rows if r.get("shell_group") == "first_shell"]
    n0 = sum(_num(r.get("n0")) or 0.0 for r in first)
    n_fit = sum(_num(r.get("n_fit")) or 0.0 for r in first)
    errors = [e for e in (_num(r.get("n_err_formal")) for r in first)
              if e is not None]
    r_terms = [(float(r["r_cif"]), _num(r.get("n0")) or 0.0)
               for r in first if _num(r.get("r_cif")) is not None]
    sig_terms = [(_num(r.get("sigma2")), _num(r.get("n0")) or 0.0)
                 for r in first if _num(r.get("sigma2")) is not None]
    dr_terms = [(_num(r.get("delta_r")), _num(r.get("n0")) or 0.0)
                for r in first if _num(r.get("delta_r")) is not None]
    e0_terms = [(_num(r.get("delta_e0")), _num(r.get("n0")) or 0.0)
                for r in first if _num(r.get("delta_e0")) is not None]
    rf = [_num(r.get("rf")) for r in first]
    rf = [v for v in rf if v is not None]
    scatterers = sorted({str(r.get("scatterer") or "") for r in first
                         if r.get("scatterer")})
    return {
        "n0": n0,
        "n_fit": n_fit,
        "n_err": (math.sqrt(sum(e * e for e in errors))
                  if errors else None),
        "r_cif": (sum(r * n for r, n in r_terms) / n0 if n0 > 0
                  and r_terms else None),
        "sigma2": (sum(s * n for s, n in sig_terms) / n0 if n0 > 0
                   and sig_terms else None),
        "delta_r": (sum(v * n for v, n in dr_terms) / n0 if n0 > 0
                    and dr_terms else None),
        "delta_e0": (sum(v * n for v, n in e0_terms) / n0 if n0 > 0
                     and e0_terms else None),
        "rf": (max(rf) if rf else None),
        "scatterer": (scatterers[0] if len(scatterers) == 1 else "mixed"),
        "n_rows": len(first),
    }


MULTI_SITE_BASE_UNRELIABLE = (
    "Base fit quality failed (cn_reliable=False); multi-site CN claim refused")


def downgrade_multi_site_cn(multi: dict, *, reason: str | None = None) -> dict:
    """Idempotently downgrade multi-site formal CN results whenever the primary fit has ``cn_reliable=False``.

    Enforces Red Line 2 parity with single-site rejection: sets overall ``status`` to ``base_fit_unreliable`` (preserving ``prior_status``), downgrades any ``ok`` per-site entries, tags all rows with ``base_cn_unreliable``, and forces ``gate_status="failed"`` with empty numeric CN columns on ``ALL_WEIGHTED`` / ``weighted_average`` and any remaining CN-claiming rows.
    """
    if not isinstance(multi, dict):
        return multi
    prior_reason = str(multi.get("reject_reason") or "").strip()
    detail = reason or prior_reason or MULTI_SITE_BASE_UNRELIABLE
    if multi.get("status") != "base_fit_unreliable":
        multi["prior_status"] = multi.get("status")
        multi["status"] = "base_fit_unreliable"
    multi["cn_reliable"] = False
    multi["base_cn_reliable"] = False
    multi["degraded"] = True
    multi["reject_reason"] = detail
    prior_list = list(multi.get("degradation_reasons") or [])
    if detail not in prior_list:
        prior_list.insert(0, detail)
    multi["degradation_reasons"] = prior_list
    for record in multi.get("per_site") or []:
        if not isinstance(record, dict):
            continue
        record["base_cn_reliable"] = False
        if record.get("status") == "ok":
            record["status"] = "base_fit_unreliable"
            record["reject_reason"] = detail
    for row in multi.get("rows") or []:
        if not isinstance(row, dict):
            continue
        flags = str(row.get("flags") or "")
        if "base_cn_unreliable" not in flags.split(";"):
            row["flags"] = (flags + ";base_cn_unreliable").strip(";")
        is_summary = (row.get("n_status") == "weighted_average"
                      or row.get("absorber_site") == "ALL_WEIGHTED"
                      or row.get("shell_group") == "first_shell_weighted")
        claims_cn = (str(row.get("n_fit") or "").strip() != ""
                     and row.get("gate_status") in
                     ("passed", "warning", "", None))
        if is_summary or claims_cn:
            row["gate_status"] = "failed"
            prior = str(row.get("reject_reason") or "")
            if detail not in prior.split(";"):
                row["reject_reason"] = (prior + ";" + detail).strip(";")

            row["n_fit"] = ""
            row["n_ratio"] = ""
            row["n_status"] = "diagnostic"
            row["cn_label"] = "none"
    return multi


def _joint_multi_site_conditional_cn(
    res, site_plans: list[dict], site_mappings: list[dict],
    site_weights: list[float], site_labels: list[str],
    absorber_symbol: str, s02: float,
    kmin: float = 3.0, kmax: float = 12.0,
    verbose: bool = False,
    fit_protocol: dict | None = None,
) -> tuple[list[dict], dict]:
    """Joint multi-site conditional CN fitting for χ_obs = Σ w_i χ_i (review item 7).

    Replaces the legacy per-site independent fit (which forced each site to explain the entire amplitude, inflating N by ~1/w_i, and double-counted the global N_idp budget). Combines all sites' single-scattering paths into one joint model with fixed stoichiometric effective degeneracies ``w_i x N₀``, runs fixed-N -> conditional-CN (one scale factor per site), and performs a single global Hamilton F-test. Per-site CNs and errors are recovered by dividing by w_i. Raises ``XAFSConfigError`` if the joint model violates Stern dof gates.
    """
    n_sites = len(site_plans)
    joint_files, joint_labels, joint_shells = [], [], []
    joint_n0, joint_degen = [], []
    offsets, per_site_first, per_site_ref = [], [], []
    joint_links: dict[int, dict] = {}
    joint_ms_links: list[dict] = []
    off = 0
    for si in range(n_sites):
        plan, mapping = site_plans[si], site_mappings[si]
        w = float(site_weights[si])
        shells = plan["shells"]
        n0 = mapping["n0_per_path"]
        degens = plan["degens"]
        np_i = len(plan["files"])
        offsets.append(off)
        for pi in range(np_i):
            joint_files.append(plan["files"][pi])
            lab = f"{site_labels[si]}:{plan['labels'][pi]}"
            joint_labels.append(lab)
            sh = dict(shells[pi])
            sh["label"] = lab
            joint_shells.append(sh)
            joint_n0.append(float(n0[pi]) * w)
            joint_degen.append(float(degens[pi]) * w)

        reffs = [float(s.get("reff", s.get("reff_mean", 0.0)))
                 for s in shells]
        min_r = min(reffs)
        first_local = [pi for pi in range(np_i)
                       if abs(reffs[pi] - min_r) < 1e-6] or [0]
        ref_local = max(first_local, key=lambda pi: float(n0[pi]))
        first_global = [off + pi for pi in first_local]
        ref_global = off + ref_local
        per_site_first.append(first_global)
        per_site_ref.append(ref_global)


        for link in (mapping.get("path_links") or []):
            joint_links[off + int(link["target"])] = {
                "target": off + int(link["target"]),
                "source": off + int(link["source"]),
                "degen_ratio": link["degen_ratio"],
                "share_deltar": False, "share_sigma2": False}
        for pi in first_local:
            if pi == ref_local:
                continue
            tgt = off + pi
            ratio = (float(n0[pi]) / float(n0[ref_local])
                     if float(n0[ref_local]) > 0 else 1.0)
            joint_links[tgt] = {
                "target": tgt, "source": ref_global,
                "degen_ratio": round(ratio, 6),
                "share_deltar": False, "share_sigma2": False}
        for mlink in (plan.get("ms_links") or []):
            shifted = dict(mlink)
            shifted["ms_path_index"] = off + int(mlink["ms_path_index"])
            shifted["parent_shell_index"] = off + int(
                mlink["parent_shell_index"])
            joint_ms_links.append(shifted)
        off += np_i

    fit_kweight = (tuple(int(v) for v in fit_protocol["kweights"])
                   if isinstance(fit_protocol, dict)
                   else int(res.ft.kweight))
    _kw_tuple = (fit_kweight if isinstance(fit_kweight, tuple)
                 else (int(fit_kweight),))
    kweight_value = (int(_kw_tuple[0]) if len(_kw_tuple) == 1
                     else ",".join(str(int(v)) for v in _kw_tuple))
    _s2_mode = ("all" if (isinstance(fit_protocol, dict)
                          and fit_protocol.get("shared_sigma2_mode") == "all")
                else "none")
    _s2_groups = [list(range(len(joint_files)))] if _s2_mode == "all" else None
    rmin = min(float(p.get("rmin", 1.0)) for p in site_plans)
    rmax = max(float(p.get("rmax", 4.0)) for p in site_plans)
    degen0 = [round(v, 6) for v in joint_n0]
    links = list(joint_links.values())

    if verbose:
        print(f"  [P5-D joint] Joint model: {n_sites} sites / {len(joint_files)} "
              f"paths; stoichiometric weights fixed, per-site first-shell N={per_site_ref} freed")
    fit_fixed = artemis.fit_r_space(
        res.chi_k, res.ft, joint_files, rmin=rmin, rmax=rmax,
        kmin=res.ft.kmin, kmax=res.ft.kmax, kweight=fit_kweight,
        s02=s02, vary_delta_e0=True, vary_n=[],
        path_degen=degen0, path_labels=joint_labels,
        ms_links=(joint_ms_links or None),
        sigma2_groups=_s2_groups, fit_space="r")
    fit_cond = artemis.fit_r_space(
        res.chi_k, res.ft, joint_files, rmin=rmin, rmax=rmax,
        kmin=res.ft.kmin, kmax=res.ft.kmax, kweight=fit_kweight,
        s02=s02, vary_delta_e0=True, vary_n=list(per_site_ref),
        path_degen=degen0, path_labels=joint_labels,
        path_links=links,
        ms_links=(joint_ms_links or None),
        sigma2_groups=_s2_groups, fit_space="r")

    actual_protocol = build_fit_protocol(
        absorber_symbol=absorber_symbol,
        edge=get_absorber(absorber_symbol).edge,
        data_sha256=getattr(res, "data_sha256", "") or "",
        fit=fit_cond, include_ms=bool(joint_ms_links),
        isotropic_deltar=False, hetero_cocupancy=False,
        active_c3=None, active_c4=None,
        shared_sigma2=(_s2_mode == "all"),
        shared_sigma2_mode=_s2_mode,
        constraints_active=False, bvs_active=False, weight_mode=False,
        ms_path_count=len(joint_ms_links),
        kweights_override=_kw_tuple,
        rmin_source=(fit_protocol.get("rmin_source", "model_auto")
                     if isinstance(fit_protocol, dict) else "model_auto"),
        rmax_source=(fit_protocol.get("rmax_source", "model_auto")
                     if isinstance(fit_protocol, dict) else "model_auto"))
    if isinstance(fit_protocol, dict):
        mismatches = protocol_mismatch_reasons(fit_protocol, actual_protocol)
        if mismatches:
            raise CNError("protocol_mismatch", "; ".join(mismatches))

    try:
        ftest = artemis.shell_f_test(fit_fixed, fit_cond)
    except XAFSError as exc:
        ftest = {"F": None, "confidence": None, "significant": False,
                 "valid": False, "error": getattr(exc, "message", str(exc))}
    ftest_valid = bool(ftest.get("valid", False))
    ftest_significant = bool(ftest.get("significant", False))
    joint_ftest = {
        "F": ftest.get("F"), "confidence": ftest.get("confidence"),
        "significant": ftest_significant, "valid": ftest_valid,
        "p_value": (None if ftest.get("confidence") is None
                    else float(max(0.0, 1.0 - float(ftest.get("confidence"))))),
    }
    joint_fit_summary = {
        "r_factor": float(fit_cond.r_factor),
        "n_variables": int(fit_cond.n_variables),
        "n_independent": float(fit_cond.n_independent),
        "delta_e0": float(fit_cond.delta_e0),
        "overfit": bool(fit_cond.overfit),
        "rank_deficient": bool(fit_cond.rank_deficient),
    }

    def _slice_paths(fit, si):
        lo = offsets[si]
        hi = lo + len(site_plans[si]["files"])
        w = float(site_weights[si])
        out = []
        for p in fit.paths[lo:hi]:
            ne = (float(p.n_err) / w if p.n_err is not None and w > 0
                  else None)
            out.append({"label": p.label, "reff": float(p.r),
                        "N": float(p.degeneracy) / w if w > 0 else 0.0,
                        "N_err": ne, "delta_r": float(p.delta_r),
                        "sigma2": float(p.sigma2)})
        return out

    per_site: list[dict] = []
    for si in range(n_sites):
        w = float(site_weights[si])
        n0_local = list(site_mappings[si]["n0_per_path"])
        first_local = [g - offsets[si] for g in per_site_first[si]]
        cond_paths = _slice_paths(fit_cond, si)
        fixed_paths = _slice_paths(fit_fixed, si)
        n_fit_total = sum(cond_paths[pi]["N"] for pi in first_local
                          if pi < len(cond_paths))
        n0_total = sum(float(n0_local[pi]) for pi in first_local
                       if pi < len(n0_local))
        n_ratio = (n_fit_total / n0_total) if n0_total > 0 else None
        n_status = check_n_ratio(n_ratio)
        qualified, q_reasons = _conditional_fit_qualified(
            joint_fit_summary, cond_paths, first_local)
        fixed_qualified, fixed_reasons = _conditional_fit_qualified(
            {"r_factor": float(fit_fixed.r_factor),
             "n_variables": int(fit_fixed.n_variables),
             "n_independent": float(fit_fixed.n_independent),
             "delta_e0": float(fit_fixed.delta_e0)},
            fixed_paths, first_local, fixed_n=True)
        consistency = (n_status in ("ok", "warning") and ftest_valid
                       and not ftest_significant and qualified and fixed_qualified)
        per_site.append({
            "n_ratio": (round(n_ratio, 6) if n_ratio is not None else None),
            "n_fit_total": round(n_fit_total, 6),
            "n0_total": round(n0_total, 6),
            "n_status": n_status,
            "ref_idx": per_site_ref[si] - offsets[si],
            "first_shell_idxs": first_local,
            "fixed_n_fit": {
                "r_factor": float(fit_fixed.r_factor),
                "n_variables": int(fit_fixed.n_variables),
                "n_independent": float(fit_fixed.n_independent),
                "delta_e0": float(fit_fixed.delta_e0),
                "overfit": bool(fit_fixed.overfit)},
            "conditional_n_fit": dict(joint_fit_summary),
            "hamilton_f_test": dict(joint_ftest),
            "consistency_passed": bool(consistency),
            "qualification_reasons": fixed_reasons + q_reasons,
            "kmin": float(res.ft.kmin), "kmax": float(res.ft.kmax),
            "kweight": kweight_value,
            "fit_protocol": actual_protocol,
            "fixed_n_paths": fixed_paths,
            "conditional_n_paths": cond_paths,
            "joint_fit": True,
        })
    joint_meta = {
        "n_paths": len(joint_files), "n_sites": n_sites,
        "r_factor": float(fit_cond.r_factor),
        "n_variables": int(fit_cond.n_variables),
        "n_independent": float(fit_cond.n_independent),
        "hamilton_f_test": joint_ftest,
        "model": "joint_chi_obs_sum_w_i_chi_i",
        "fit_protocol": actual_protocol,
    }
    return per_site, joint_meta


def run_multi_site_formal_cn(
    res,
    *,
    site_models: list[StructureModel],
    gate_results,
    s02: float | None = None,
    s02_source: str | None = None,
    data_sha256: str = "",
    software_version: str = cn_table.SOFTWARE_VERSION,
    verbose: bool = False,
    site_cn_reliability: list[bool] | None = None,
    s02_evidence: dict | None = None,
    cn_systematics: dict | None = None,
    fit_protocol: dict | None = None,
) -> dict:
    """P5-D: Run joint conditional CN analysis across all inequivalent absorber sites (``--absorber-site all``).

    Models χ_obs = Σ w_i χ_i with fixed stoichiometric weights w_i and a single global Stern N_idp budget (effective degeneracies w_i x N₀, shared global Hamilton F-test, per-site CN recovered by dividing by w_i). If ``site_cn_reliability`` contains any ``False``, marks overall ``status="base_fit_unreliable"`` and suppresses all weighted-average and passed-gate CN claims.

    Output contract:
        - Records per-site gates and rows (tagged ``multi_site_member`` and ``site_weight``) plus ``joint_fit`` metadata.
        - Appends the stoichiometric summary row ``absorber_site="ALL_WEIGHTED"`` only when every site achieves ``status="ok"``.
        - If any site fails gating/N₀ mapping or the joint fit violates Stern limits, emits refusal rows for all sites and omits ``ALL_WEIGHTED``.
    """
    if not site_models:
        raise XAFSConfigError("FIT", "Multi-site formal CN is missing structural models")
    if len(site_models) != len(gate_results):
        raise XAFSConfigError(
            "FIT", f"Number of multi-site models ({len(site_models)}) != number of gate results"
                   f"({len(gate_results)})")
    absorber_symbol = site_models[0].absorber
    absorber = (get_absorber(absorber_symbol) if s02 is None
                else structure_id.absorber_with_s02(absorber_symbol, s02))
    if absorber.s02 is None:
        raise XAFSConfigError(
            "FIT", f"{absorber.symbol} has no calibrated S0^2; multi-site quantitative CN refused"
                   f"{_t5_s02_hint(absorber.symbol)}")

    if s02_source is None:
        s02_source = "--s02 runtime override" if s02 is not None else "absorber.py"
    n_sites = len(site_models)

    def _refusal_row(si: int, status: str, reason: str) -> dict:
        model = site_models[si]
        return cn_table.refusal_row(
            status, reason,
            phase_id=model.model_id,
            model_level=model.model_level,
            source_type=model.source_type,
            source_ref=model.source_ref,
            source_cif_sha256=model.source_cif_sha256,
            absorber_site=model.absorber_site,
            s02=absorber.s02,
            s02_source=s02_source,
            s02_calibrated=_s02_calibrated_flag(absorber, s02_source, s02_evidence),
        )

    if not isinstance(fit_protocol, dict) or not fit_protocol:
        reason = "Main-fit protocol is missing; cannot verify formal CN inherits the same statistical model"
        records = [{
            "absorber_site": m.absorber_site,
            "site_weight": getattr(g, "site_weight", None),
            "site_multiplicity": getattr(g, "site_multiplicity", None),
            "site_occupancy": getattr(g, "site_occupancy", None),
            "status": "protocol_not_inherited", "rows": 0,
            "reject_reason": reason,
        } for m, g in zip(site_models, gate_results)]
        return {
            "status": "protocol_not_inherited",
            "rows": [_refusal_row(si, "protocol_not_inherited", reason)
                     for si in range(n_sites)],
            "per_site": records,
            "multi_site": True,
            "joint_fit": {},
            "site_weights": {str(m.absorber_site): getattr(g, "site_weight", None)
                             for m, g in zip(site_models, gate_results)},
            "reject_reason": reason,
            "model": site_models[0].to_json(),
            "models": [m.to_json() for m in site_models],
            "fit_protocol": None,
            "protocol_inherited": False,
        }
    unsupported = protocol_support_reasons(fit_protocol, multi_site=True)
    if unsupported:
        reason = "Formal-CN protocol inheritance failed; refusing coordination numbers for all sites: " + "; ".join(unsupported)
        records = [{
            "absorber_site": m.absorber_site,
            "site_weight": getattr(g, "site_weight", None),
            "site_multiplicity": getattr(g, "site_multiplicity", None),
            "site_occupancy": getattr(g, "site_occupancy", None),
            "status": "protocol_not_inherited", "rows": 0,
            "reject_reason": reason,
        } for m, g in zip(site_models, gate_results)]
        return {
            "status": "protocol_not_inherited",
            "rows": [_refusal_row(si, "protocol_not_inherited", reason)
                     for si in range(n_sites)],
            "per_site": records,
            "multi_site": True,
            "joint_fit": {},
            "site_weights": {str(m.absorber_site): getattr(g, "site_weight", None)
                             for m, g in zip(site_models, gate_results)},
            "reject_reason": reason,
            "model": site_models[0].to_json(),
            "models": [m.to_json() for m in site_models],
            "fit_protocol": dict(fit_protocol),
            "protocol_inherited": False,
        }





    records: list[dict] = []
    site_plans: list[dict | None] = []
    site_mappings: list[dict | None] = []
    refusals: dict[int, tuple[str, str]] = {}
    valid_sites: list[int] = []
    for si, (model, gate) in enumerate(zip(site_models, gate_results)):
        record = {
            "absorber_site": model.absorber_site,
            "site_weight": getattr(gate, "site_weight", None),
            "site_multiplicity": getattr(gate, "site_multiplicity", None),
            "site_occupancy": getattr(gate, "site_occupancy", None),
            "status": "gate_failed",
            "rows": [],
        }
        records.append(record)
        site_plans.append(None)
        site_mappings.append(None)
        if not getattr(gate, "ok", False):
            record["gate_code"] = getattr(gate, "code", None)
            record["gate_reason"] = getattr(gate, "reason", "")
            refusals[si] = ("gate_failed",
                            getattr(gate, "reason", "") or "CIF gate rejected")
            continue
        try:
            motif = _site_motif_from_model(model)
            plan = select_shell_paths(
                motif, edge=absorber.edge,
                rmin=(float(fit_protocol["rmin"])
                      if fit_protocol.get("rmin_source") == "explicit"
                      else None),
                rmax=(float(fit_protocol["rmax"])
                      if fit_protocol.get("rmax_source") == "explicit"
                      else None),
                kmin=float(fit_protocol["kmin"]),
                kmax=float(fit_protocol["kmax"]),
                include_ms=bool(fit_protocol["include_ms"]),
                isotropic_deltar=False, hetero_cocupancy=False)
            n0_mapping = map_n0_to_plan(
                plan, gate.n0_shells,
                kmin=float(fit_protocol["kmin"]),
                kmax=float(fit_protocol["kmax"]))
            if not n0_mapping["mapping_ok"]:
                raise CNError("n0_mapping_failed", n0_mapping["mapping_reason"])
            site_plans[si] = plan
            site_mappings[si] = n0_mapping
            valid_sites.append(si)
        except (XAFSConfigError, XAFSDataError, CNError) as exc:
            refusals[si] = ("multi_site_error",
                            getattr(exc, "message", str(exc)))





    joint_conditionals: dict[int, dict] = {}
    joint_meta: dict = {}
    protocol_failure = ""
    if valid_sites and len(valid_sites) == n_sites:
        try:
            per_site_cond, joint_meta = _joint_multi_site_conditional_cn(
                res,
                site_plans=[site_plans[si] for si in valid_sites],
                site_mappings=[site_mappings[si] for si in valid_sites],
                site_weights=[float(getattr(gate_results[si], "site_weight",
                                            0.0) or 0.0)
                              for si in valid_sites],
                site_labels=[site_models[si].absorber_site
                             for si in valid_sites],
                absorber_symbol=absorber.symbol, s02=absorber.s02,
                kmin=float(fit_protocol["kmin"]),
                kmax=float(fit_protocol["kmax"]), verbose=verbose,
                fit_protocol=fit_protocol)
            for k, si in enumerate(valid_sites):
                joint_conditionals[si] = per_site_cond[k]
        except (XAFSConfigError, XAFSDataError, CNError) as exc:
            reason = getattr(exc, "message", str(exc))
            status = ("protocol_not_inherited"
                      if getattr(exc, "code", "") == "protocol_mismatch" or
                      "protocol_mismatch" in reason else "multi_site_error")
            if status == "protocol_not_inherited":
                protocol_failure = reason
            for si in valid_sites:
                refusals[si] = (status, reason)
            joint_conditionals = {}
    elif valid_sites:
        incomplete = ("Multi-site joint model incomplete: some sites failed gates/N0 mapping, "
                      "so chi_obs=sum(w_i chi_i) amplitude does not close; quantitative CN refused for all sites")
        for si in valid_sites:
            refusals[si] = ("multi_site_error", incomplete)


    rows: list[dict] = []
    per_site: list[dict] = []
    all_ok = True
    for si in range(n_sites):
        model = site_models[si]
        gate = gate_results[si]
        record = records[si]
        if si in refusals:
            status, reason = refusals[si]
            all_ok = False
            record["status"] = status
            record["reject_reason"] = reason
            rows.append(_refusal_row(si, status, reason))
            per_site.append(record)
            continue
        try:
            block = build_formal_cn_block(
                conditional_cn=joint_conditionals[si],
                plan=site_plans[si], n0_mapping=site_mappings[si],
                structure_model=model, absorber=absorber,
                cn_systematics=cn_systematics,
                s02_source=s02_source, s02_evidence=s02_evidence,
                data_sha256=data_sha256,
                software_version=software_version,
                cn_reliable=(
                    False if site_cn_reliability is not None
                    and (si >= len(site_cn_reliability)
                         or site_cn_reliability[si] is not True)
                    else (True if site_cn_reliability is not None
                          else None)))
        except (XAFSConfigError, XAFSDataError, CNError) as exc:
            all_ok = False
            reason = getattr(exc, "message", str(exc))
            record.update({"status": "error", "reject_reason": reason})
            rows.append(_refusal_row(si, "multi_site_error", reason))
            per_site.append(record)
            continue
        if block["status"] != "ok":
            all_ok = False
            record.update({
                "status": block["status"],
                "reject_reason": block.get("reject_reason"),
            })
            rows.append(_refusal_row(
                si, block["status"], block.get("reject_reason") or ""))
            per_site.append(record)
            continue

        weight = float(getattr(gate, "site_weight", 0.0) or 0.0)
        for row in block["rows"]:
            flags = row.get("flags") or ""
            row["flags"] = (
                flags + ";" if flags else ""
            ) + f"multi_site_member;site_weight={weight:.6f}"
            if (row.get("shell_group") == "first_shell"
                    and not row.get("n_err_systematic")
                    and isinstance(cn_systematics, dict)
                    and cn_systematics.get("relative_1sigma") is not None):
                row["n_err_systematic"] = cn_systematics["relative_1sigma"]
        rows.extend(block["rows"])
        stats = _first_shell_stats(block["rows"])
        record.update({
            "status": "ok",
            "site_weight": weight,
            "n0": stats["n0"],
            "n_fit": stats["n_fit"],
            "n_ratio": (stats["n_fit"] / stats["n0"]
                        if stats["n0"] > 0 else None),
            "rf": stats["rf"],
            "rows": len(block["rows"]),
        })
        per_site.append(record)

    result = {
        "status": "ok" if all_ok else "multi_site_failed",
        "rows": rows,
        "per_site": per_site,
        "multi_site": True,
        "joint_fit": joint_meta,
        "site_weights": {
            str(r["absorber_site"]): r.get("site_weight") for r in per_site},
        "reject_reason": (None if all_ok else
                          "At least one absorber site failed gates/conditional CN; "
                          "no stoichiometry-weighted summary is emitted"),
        "model": site_models[0].to_json(),
        "models": [m.to_json() for m in site_models],
        "fit_protocol": dict(fit_protocol),
        "protocol_inherited": bool(all_ok and not protocol_failure),
    }
    if protocol_failure:
        result["status"] = "protocol_not_inherited"
        result["reject_reason"] = ("Formal-CN protocol inheritance failed: "
                                    + protocol_failure)


    if (site_cn_reliability is None
            or len(site_cn_reliability) != n_sites
            or any(v is not True for v in site_cn_reliability)):
        downgrade_multi_site_cn(
            result,
            reason=("Main-fit CN reliability was not explicitly confirmed (site_cn_reliability missing, "
                    "wrong length, or not all True); multi-site formal CN refused"))



    if result["status"] != "ok":
        return result


    weights = [float(getattr(g, "site_weight", 0.0) or 0.0)
               for g in gate_results]
    site_stats = [_first_shell_stats(block_rows)
                  for block_rows in ([r for r in rows
                                      if r.get("absorber_site") == m.absorber_site]
                                     for m in site_models)]
    n0_total = sum(w * s["n0"] for w, s in zip(weights, site_stats))
    n_fit_total = sum(w * s["n_fit"] for w, s in zip(weights, site_stats))
    r_num = sum(w * s["n0"] * (s["r_cif"] or 0.0)
                for w, s in zip(weights, site_stats))
    sig_num = sum(w * s["n0"] * (s["sigma2"] or 0.0)
                  for w, s in zip(weights, site_stats))
    err_terms = [w * s["n_err"] for w, s in zip(weights, site_stats)
                 if s["n_err"] is not None]
    rf_vals = [s["rf"] for s in site_stats if s["rf"] is not None]
    first_rows = [r for r in rows if r.get("shell_group") == "first_shell"]
    scatterers = sorted({str(r.get("scatterer"))
                         for r in first_rows if r.get("scatterer")})
    dr_num = sum(w * s["n0"] * (s["delta_r"] or 0.0)
                 for w, s in zip(weights, site_stats))
    e0_num = sum(w * s["n0"] * (s["delta_e0"] or 0.0)
                 for w, s in zip(weights, site_stats))
    site_systematics = []
    for row in first_rows:
        sys_val = _num(row.get("n_err_systematic"))
        if sys_val is not None and sys_val > 0:
            site_systematics.append(float(sys_val))
    if isinstance(cn_systematics, dict) and cn_systematics.get("relative_1sigma") is not None:
        summary_systematic = float(cn_systematics["relative_1sigma"])
    elif site_systematics:
        summary_systematic = max(site_systematics)
    else:
        summary_systematic = float(CN_SYSTEMATIC_BUDGET["relative_1sigma"])

    summary = {column: "" for column in cn_table.CN_TABLE_COLUMNS}
    summary.update({
        "phase_id": site_models[0].model_id,
        "model_level": site_models[0].model_level,
        "source_type": site_models[0].source_type,
        "source_ref": site_models[0].source_ref,
        "source_cif_sha256": site_models[0].source_cif_sha256,
        "absorber_site": "ALL_WEIGHTED",
        "shell_group": "first_shell_weighted",
        "shell_label": "+".join(
            f"{m.absorber_site}({w:.3f})"
            for m, w in zip(site_models, weights)),
        "scatterer": (scatterers[0] if len(scatterers) == 1 else "mixed"),
        "r_cif": (r_num / n0_total if n0_total > 0 else ""),
        "n0": n0_total,
        "n0_members": sum(int(s["n_rows"]) for s in site_stats),
        "n_fit": n_fit_total,
        "n_status": "weighted_average",
        "n_ratio": (n_fit_total / n0_total if n0_total > 0 else ""),
        "n_err_formal": (math.sqrt(sum(e * e for e in err_terms))
                         if err_terms else ""),
        "n_err_systematic": summary_systematic,
        "delta_r": (dr_num / n0_total if n0_total > 0 else ""),
        "sigma2": (sig_num / n0_total if n0_total > 0 else ""),
        "delta_e0": (e0_num / n0_total if n0_total > 0 else ""),
        "rf": (max(rf_vals) if rf_vals else ""),
        "s02": absorber.s02,
        "s02_source": s02_source,
        "s02_calibrated": _s02_calibrated_flag(absorber, s02_source, s02_evidence),
        "kmin": min(_num(r.get("kmin")) or 0.0 for r in first_rows)
                if first_rows else "",
        "kmax": max(_num(r.get("kmax")) or 0.0 for r in first_rows)
                if first_rows else "",
        "kweight": first_rows[0].get("kweight", "") if first_rows else "",
        "rmin": min(_num(r.get("rmin")) or 0.0 for r in first_rows)
                if first_rows else "",
        "rmax": max(_num(r.get("rmax")) or 0.0 for r in first_rows)
                if first_rows else "",
        "n_idp": min(_num(r.get("n_idp")) or 0.0 for r in first_rows)
                 if first_rows else "",
        "n_variables": (int(_num(first_rows[0].get("n_variables")) or 0)
                        if first_rows else 0),
        "cn_label": "cn_conditional_multi_site",
        "gate_status": ("passed"
                        if all(r.get("gate_status") == "passed"
                               for r in first_rows) else "warning"),
        "reject_reason": "",
        "flags": "multi_site_weighted_summary",
        "assumptions": (
            "site_weight=m_i*occ_i_normalized;"
            "joint_chi_obs_sum_w_i_chi_i;"
            "fixed_stoichiometric_weights;"
            "per_site_first_shell_single_scale_factor;"
            "global_hamilton_f_test;"
            "first_shell_weighted_by_stoichiometry;"
            "no_partial_site_release"),
        "data_sha256": data_sha256,
        "software_version": software_version,
    })
    if cn_systematics:
        result["cn_systematics"] = dict(cn_systematics)
    rows.append(summary)
    if verbose:
        print(f"  [P5-D] All {len(site_models)} absorber sites passed; "
              f"weighted N0={n0_total:.4f}  N_fit={n_fit_total:.4f}")
    return result
