"""P6.4: Output provenance ledger -- parameters, gates, decision trace, and summary.

This module records metadata only; it performs no physics decisions and does not
alter ``cn_table.csv``, ``fit.json``, or any gate behavior. Core thresholds
remain owned by the physics modules; this ledger serializes what was used,
which gates fired, and why the conclusion was reached into auditable JSON blocks.

Design principles:
- Additive only: existing ``_meta.json`` fields are unchanged; new blocks are
  appended at the top level.
- Traceable sources: each parameter is tagged ``cli / config / default / auto``.
- Auditable gates: uniformly records ``threshold / observed / status / action``.
- Explainable decisions: logs key branches in S1 -> S7 -> formal CN order.
- Summarized outcomes: ``summary`` lists passed, warned, and failed gates.

Corresponds to contract #132 in ``regression_test.py``.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cif_gate
import structure_id
import xafs_config
import xafs_fit

# ---------------------------------------------------------------

# ---------------------------------------------------------------


PLATEAU_LO, PLATEAU_HI = 0.85, 1.15
RF_LIMIT = 0.08
DELTA_E0_LIMIT = 15.0
N_ERR_LIMIT = 4.0
N_ERR_FRACTION_LIMIT = 0.5
SELF_ABS_HIGH = xafs_fit.SELF_ABSORPTION_HIGH_EDGE_STEP
SELF_ABS_WARN = xafs_fit.SELF_ABSORPTION_WARN_EDGE_STEP
CIF_CN_NORMAL = (cif_gate.CN_NORMAL_LO, cif_gate.CN_NORMAL_HI)
CIF_CN_WARN_HI = cif_gate.CN_WARN_HI
CIF_BOND_SLACK = cif_gate.PAIR_BOND_SLACK
CIF_OCC_TOL = cif_gate.OCCUPANCY_TOL
SID_SCORE_LIMIT = structure_id.CONFIDENT_SCORE
SID_INDIST = structure_id.INDIST_TOL
SID_MARGIN = structure_id.CONFIDENT_MARGIN
CN_RATIO_OK = (xafs_fit.CN_RATIO_OK_LO, xafs_fit.CN_RATIO_OK_HI)
CN_RATIO_WARN = (xafs_fit.CN_RATIO_WARN_LO, xafs_fit.CN_RATIO_WARN_HI)

# ---------------------------------------------------------------

# ---------------------------------------------------------------

PARAM_META: dict[str, dict[str, Any]] = {

    "align": {"unit": "", "stage": "S1", "formal": False},
    "ref_foil": {"unit": "", "stage": "S1", "formal": True},
    "batch_dir": {"unit": "", "stage": "S1", "formal": False},
    "deadtime": {"unit": "", "stage": "S1", "formal": False},
    "deglitch": {"unit": "eV", "stage": "S1", "formal": False},
    "despike": {"unit": "", "stage": "S1", "formal": False},
    "prj_group": {"unit": "", "stage": "S1", "formal": False},
    "apply_eshift": {"unit": "", "stage": "S1", "formal": True},
    "reject_outlier_scans": {"unit": "", "stage": "S1", "formal": False},
    "multi_element": {"unit": "", "stage": "S1", "formal": False},
    "multi_element_s02": {"unit": "", "stage": "S1", "formal": True},

    "absorber": {"unit": "", "stage": "S2", "formal": True},
    "edge_energy": {"unit": "eV", "stage": "S2", "formal": True},
    "e0_method": {"unit": "", "stage": "S2", "formal": True},
    "manual_e0": {"unit": "eV", "stage": "S2", "formal": True},

    "post_window": {"unit": "eV", "stage": "S3", "formal": True},
    "strict": {"unit": "", "stage": "S3", "formal": True},
    "self_absorption_formula": {"unit": "", "stage": "S3", "formal": True},
    "self_absorption_thickness": {"unit": "μm", "stage": "S3", "formal": True},
    "self_absorption_density": {"unit": "g/cm³", "stage": "S3", "formal": True},
    "self_absorption_angles": {"unit": "deg", "stage": "S3", "formal": True},
    "self_absorption_line": {"unit": "", "stage": "S3", "formal": True},

    "rbkg": {"unit": "Å", "stage": "S4", "formal": True},
    "kmin": {"unit": "Å⁻¹", "stage": "S5", "formal": True},
    "kmax": {"unit": "Å⁻¹", "stage": "S5", "formal": True},
    "kweight": {"unit": "", "stage": "S5", "formal": True},
    "mback": {"unit": "", "stage": "S5", "formal": False},
    "chi_std": {"unit": "", "stage": "S5", "formal": False},
    "clamp_lo": {"unit": "", "stage": "S5", "formal": False},
    "clamp_hi": {"unit": "", "stage": "S5", "formal": False},

    "wt_sigma": {"unit": "Å", "stage": "S6", "formal": False},

    "identify": {"unit": "", "stage": "S6.5", "formal": False},
    "allow_ambiguous": {"unit": "", "stage": "S6.5", "formal": False},
    "fit_motif": {"unit": "", "stage": "S6.5", "formal": True},
    "l1_ligand": {"unit": "", "stage": "S6.5", "formal": False},
    "l1_geometry": {"unit": "", "stage": "S6.5", "formal": False},
    "catalytic_model": {"unit": "", "stage": "S6.5", "formal": False},
    "phase_cif": {"unit": "", "stage": "S6.5", "formal": True},
    "phase_id": {"unit": "", "stage": "S6.5", "formal": True},
    "phase": {"unit": "", "stage": "S6.5", "formal": True},
    "phase_index": {"unit": "", "stage": "S6.5", "formal": True},
    "phase_pack": {"unit": "", "stage": "S6.5", "formal": True},
    "absorber_site": {"unit": "", "stage": "S6.5", "formal": True},
    "offline": {"unit": "", "stage": "S6.5", "formal": True},
    "s02_from_t5": {"unit": "", "stage": "S6.5", "formal": True},

    "fit": {"unit": "", "stage": "S7", "formal": True},
    "fit_rmin": {"unit": "Å", "stage": "S7", "formal": True},
    "fit_rmax": {"unit": "Å", "stage": "S7", "formal": True},
    "fit_weights": {"unit": "", "stage": "S7", "formal": True},
    "fit_kweights": {"unit": "", "stage": "S7", "formal": True},
    "fit_space": {"unit": "", "stage": "S7", "formal": True},
    "include_ms": {"unit": "", "stage": "S7", "formal": True},
    "vary_c3": {"unit": "", "stage": "S7", "formal": True},
    "vary_c4": {"unit": "", "stage": "S7", "formal": True},
    "isotropic_deltar": {"unit": "", "stage": "S7", "formal": True},
    "shared_sigma2": {"unit": "", "stage": "S7", "formal": True},
    "constraints": {"unit": "", "stage": "S7", "formal": True},
    "bvs_target": {"unit": "", "stage": "S7", "formal": True},
    "bvs_sigma": {"unit": "", "stage": "S7", "formal": True},
    "bvs_b": {"unit": "Å", "stage": "S7", "formal": True},
    "bvs_restraint": {"unit": "", "stage": "S7", "formal": True},
    "e0": {"unit": "eV", "stage": "S2", "formal": True},
    "rbkg_confidence": {"unit": "", "stage": "S4", "formal": False},
    "rbkg_manual": {"unit": "", "stage": "S4", "formal": False},
    "s02_source": {"unit": "", "stage": "S7", "formal": True},
    "resolved_phase_id": {"unit": "", "stage": "S6.5", "formal": True},
    "resolved_phase_source": {"unit": "", "stage": "S6.5", "formal": True},
    "resolved_absorber_site": {"unit": "", "stage": "S6.5", "formal": True},
    "model_level": {"unit": "", "stage": "S6.5", "formal": True},
    "fit_mode": {"unit": "", "stage": "S7", "formal": True},
    "cn_status": {"unit": "", "stage": "S7", "formal": True},
    "cn_reliable": {"unit": "", "stage": "S7", "formal": True},
    "hetero_cocupancy": {"unit": "", "stage": "S7", "formal": True},
    "s02": {"unit": "", "stage": "S7", "formal": True},

    "xanes_cross_check": {"unit": "", "stage": "T8", "formal": False},
    "formal_cn": {"unit": "", "stage": "P3", "formal": True},
    "legacy_auto_fit": {"unit": "", "stage": "P3", "formal": True},
    "allow_unusual_coordination": {"unit": "", "stage": "P2a", "formal": True},
    "plot": {"unit": "", "stage": "output", "formal": False},
    "plot_formats": {"unit": "", "stage": "output", "formal": False},
    "plot_dpi": {"unit": "dpi", "stage": "output", "formal": False},
    "phase_correct": {"unit": "", "stage": "output", "formal": False},
    "chi2_contour": {"unit": "", "stage": "output", "formal": False},
    "lcf_standards": {"unit": "", "stage": "XANES", "formal": False},
    "outdir": {"unit": "", "stage": "output", "formal": False},
    "config": {"unit": "", "stage": "output", "formal": False},

    "demo": {"unit": "", "stage": "output", "formal": False},
    "edge": {"unit": "", "stage": "S2", "formal": False},
    "no_fit": {"unit": "", "stage": "S7", "formal": False},
    "no_html": {"unit": "", "stage": "output", "formal": False},
    "sample": {"unit": "", "stage": "output", "formal": False},
    "shells": {"unit": "", "stage": "output", "formal": False},
    "stem": {"unit": "", "stage": "output", "formal": False},
    "print_gates": {"unit": "", "stage": "output", "formal": False},
    "print_params": {"unit": "", "stage": "output", "formal": False},
}

_EXCLUDE_FROM_PARAMS = {"files", "_s02_is_config"}


def _jsonable(value: Any) -> Any:
    """Convert argparse, numpy, and ``Path`` values into JSON-serializable objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]

    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _status_from_bool(ok: bool, *, strict: bool = False) -> str:
    if ok:
        return "passed"
    return "failed" if strict else "warning"


def _action_from_status(status: str, *, strict: bool = False) -> str:
    if status == "passed":
        return "none"
    if status == "warning":
        return "downgraded_to_warning" if strict else "warning_only"
    if status == "failed":
        return "abort" if strict else "block_quantification"
    return "none"


def _cli_dests(parser, argv: list[str]) -> set[str]:
    """Infer which argparse ``dest`` names were supplied explicitly on the CLI (supports ``--x=y`` and ``-x``)."""
    if parser is None:
        return set()
    mapping: dict[str, str] = {}
    for action in getattr(parser, "_actions", []):
        for opt in getattr(action, "option_strings", []):
            mapping[opt] = action.dest
    dests: set[str] = set()
    for token in argv:
        if not token.startswith("-") or token == "-":
            continue
        opt = token.split("=", 1)[0]
        if opt in mapping:
            dests.add(mapping[opt])
    return dests


@dataclass
class Provenance:
    """Snapshot of effective parameters and their sources for a single run."""

    effective: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    argv: list[str] = field(default_factory=list)
    config_path: str | None = None
    config_keys: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)

    @classmethod
    def from_args(cls, args, config: dict | None, argv: list[str],
                  parser=None, inputs=None,
                  overrides: dict | None = None,
                  source_overrides: dict | None = None) -> "Provenance":
        effective: dict[str, Any] = {}
        for key, value in vars(args).items():
            if key in _EXCLUDE_FROM_PARAMS:
                continue
            effective[key] = _jsonable(value)

        cli_dests = _cli_dests(parser, argv)
        cfg_path = getattr(args, "config", None)


        config_keys: list[str] = []
        if cfg_path:
            try:
                raw_cfg = xafs_config._load_text(Path(str(cfg_path)))
                if isinstance(raw_cfg, dict):
                    config_keys = sorted(set(raw_cfg) & set(xafs_config.DEFAULTS))
            except Exception:
                config_keys = []
        sources: dict[str, str] = {}
        for key in effective:
            if key in cli_dests:
                sources[key] = "cli"
            elif key in config_keys:
                sources[key] = "config"
            else:
                sources[key] = "default"

        for key, value in (overrides or {}).items():
            effective[key] = _jsonable(value)
            sources.setdefault(key, "auto")
        for key, value in (source_overrides or {}).items():
            sources[key] = str(value)

        if inputs is None:
            inputs = getattr(args, "files", None) or []
        return cls(
            effective=effective,
            sources=sources,
            argv=[str(x) for x in argv],
            config_path=(str(cfg_path) if cfg_path else None),
            config_keys=config_keys,
            inputs=[str(x) for x in inputs],
        )

    def with_overrides(self, values: dict | None = None,
                       sources: dict | None = None) -> "Provenance":
        eff = dict(self.effective)
        src = dict(self.sources)
        for key, value in (values or {}).items():
            eff[key] = _jsonable(value)
            src.setdefault(key, "auto")
        for key, value in (sources or {}).items():
            src[key] = str(value)
        return replace(self, effective=eff, sources=src)

    def param_block(self, values: dict | None = None,
                    sources: dict | None = None) -> dict:
        prov = self.with_overrides(values, sources)
        return {
            "effective": prov.effective,
            "sources": prov.sources,
            "units": {k: PARAM_META.get(k, {}).get("unit", "")
                      for k in prov.effective},
            "stages": {k: PARAM_META.get(k, {}).get("stage", "")
                       for k in prov.effective},
            "affects_formal_cn": sorted(
                k for k in prov.effective
                if PARAM_META.get(k, {}).get("formal")),
            "cli_argv": prov.argv,
            "inputs": prov.inputs,
            "config_file": prov.config_path,
            "config_keys_applied": prov.config_keys,
        }


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _gate(status: str, *, threshold: Any = None, observed: Any = None,
          action: str = "none", **extra: Any) -> dict:
    payload = {
        "status": status,
        "threshold": threshold,
        "observed": observed,
        "action": action,
    }
    payload.update(extra)
    return payload


def _normalization_gate(norm, strict: bool) -> dict:
    plateau = _get(norm, "plateau")
    if plateau is None or not math.isfinite(float(plateau)):
        return _gate("not_available", threshold=[PLATEAU_LO, PLATEAU_HI],
                     observed=None, action="not_evaluated")
    plateau = float(plateau)
    ok = PLATEAU_LO <= plateau <= PLATEAU_HI
    status = _status_from_bool(ok, strict=strict)
    return _gate(
        status,
        threshold=[PLATEAU_LO, PLATEAU_HI],
        observed=round(plateau, 6),
        action=_action_from_status(status, strict=strict),
        strict=bool(strict),
        location="xafs_pipeline.py:196",
    )


def _self_absorption_gate(self_absorption) -> dict:
    sa = self_absorption or {}
    if not sa:
        return _gate("not_available", observed=None, action="not_evaluated")
    risk = str(sa.get("risk") or "unknown")
    cn_gate = bool(sa.get("cn_gate"))
    if risk in ("none", "low", "corrected"):
        status = "passed"
    elif risk == "possible":
        status = "warning"
    elif risk in ("high", "corrected_unreliable", "unknown"):
        status = "failed" if cn_gate else "warning"
    else:
        status = "warning"
    action = "cn_quantification_blocked" if cn_gate else (
        "warning_only" if status == "warning" else "none")
    return _gate(
        status,
        threshold={"high": SELF_ABS_HIGH, "warn": SELF_ABS_WARN},
        observed={
            "mode": sa.get("mode"),
            "edge_step": sa.get("edge_step"),
            "corrected": bool(sa.get("corrected")),
            "reliable": bool(sa.get("reliable")),
            "risk": risk,
            "correction_factor_median": sa.get("correction_factor_median"),
        },
        action=action,
        cn_gate=cn_gate,
        note=sa.get("note"),
        location="xafs_fit.py:60-116",
    )


def _structure_id_gate(structure) -> dict:
    if not structure:
        return _gate("not_applicable", observed=None, action="not_run")
    conf = structure.get("confidence") or {}
    sid_status = str(structure.get("status") or "unknown")
    if sid_status == "confident":
        status = "passed"
        action = "none"
    elif sid_status == "ambiguous":
        status = "warning"
        action = "require_user_disambiguation"
    elif sid_status == "partial":
        status = "warning"
        action = "model_incomplete"
    elif sid_status == "no_match":


        status = "warning"
        action = "library_miss_l1_fallback"
    else:
        status = "warning"
        action = "review_required"
    ranked = structure.get("ranked") or []
    return _gate(
        status,
        threshold={
            "score_limit": SID_SCORE_LIMIT,
            "indist_tol": SID_INDIST,
            "margin_limit": SID_MARGIN,
            "peak_width_min": structure_id.PEAK_WIDTH_MIN,
            "peak_prominence_min": structure_id.PEAK_PROM,
        },
        observed={
            "status": sid_status,
            "best_id": ranked[0].get("id") if ranked else None,
            "best_score": conf.get("best_score"),
            "second_score": conf.get("second_score"),
            "margin": conf.get("margin"),
            "coverage_ok": structure.get("coverage_ok"),
            "uncovered_peaks": structure.get("uncovered_peaks"),
            "indistinguishable": structure.get("indistinguishable"),
        },
        action=action,
        warning=structure.get("warning"),
        location="structure_id.py:338-356",
    )


def _cif_gate(gate_result, gate_results) -> dict:
    results = list(gate_results or [])
    if not results and gate_result is not None:
        results = [gate_result]
    if not results:
        return _gate("not_applicable", observed=None, action="not_run")
    ok = all(bool(_get(g, "ok", False)) for g in results)
    status = "passed" if ok else "failed"
    sites = []
    for g in results:
        sites.append({
            "absorber_site": _get(g, "absorber_site"),
            "ok": bool(_get(g, "ok", False)),
            "code": _get(g, "code"),
            "first_shell_cn": _get(g, "first_shell_cn"),
            "occupancy_source": _get(g, "occupancy_source"),
            "n0_shells": len(_get(g, "n0_shells", []) or []),
            "site_weight": _get(g, "site_weight"),
            "warnings": list(_get(g, "warnings", []) or []),
        })
    return _gate(
        status,
        threshold={
            "cn_normal": list(CIF_CN_NORMAL),
            "cn_warn_hi": CIF_CN_WARN_HI,
            "pair_bond_slack_A": CIF_BOND_SLACK,
            "occupancy_tol_A": CIF_OCC_TOL,
        },
        observed={"ok": ok, "sites": sites},
        action="none" if ok else "reject_formal_cn",
        location="cif_gate.py:616-660",
    )


def _fit_gate(fit_out) -> dict:
    if not fit_out or (fit_out.get("fit") is None and not fit_out.get("l1")):
        return _gate("not_applicable", observed=None,
                     action="not_run", location="xafs_fit.py:1500-1564")
    flags = fit_out.get("flags") or {}
    fit = fit_out.get("fit")
    l1 = fit_out.get("l1") or {}
    if fit is not None:
        paths = list(getattr(fit, "paths", []) or [])
        import artemis_stats
        _sf = getattr(fit, "nidp_scale_factor", None)
        n_err_bad = any(
            p.n_err is not None
            and (artemis_stats.nidp_scaled_error(p.n_err, _sf) > N_ERR_LIMIT
                 or artemis_stats.nidp_scaled_error(p.n_err, _sf)
                 > N_ERR_FRACTION_LIMIT * p.degeneracy)
            for p in paths)
        sigma2_bad = any(bool(getattr(p, "sigma2_at_bound", False))
                         for p in paths)
        c3_bad = any(bool(getattr(p, "c3_at_bound", False)) for p in paths)
        c4_bad = any(bool(getattr(p, "c4_at_bound", False)) for p in paths)
        r_factor = getattr(fit, "r_factor", None)
        delta_e0 = getattr(fit, "delta_e0", None)
        overfit = bool(getattr(fit, "overfit", False))
        rank_deficient = bool(getattr(fit, "rank_deficient", False))
        n_independent = getattr(fit, "n_independent", None)
        n_variables = getattr(fit, "n_variables", None)
    else:

        n_val = l1.get("N")
        n_err = (l1.get("N_err_nidp") if l1.get("N_err_nidp") is not None
                 else l1.get("N_err"))
        n_err_bad = bool(
            n_err is not None and (float(n_err) > N_ERR_LIMIT
                                   or (n_val is not None
                                       and float(n_err) > N_ERR_FRACTION_LIMIT
                                       * float(n_val))))
        sigma2_bad = False
        c3_bad = bool(l1.get("c3_at_bound", False))
        c4_bad = False
        r_factor = l1.get("rf")
        delta_e0 = l1.get("delta_e0")
        overfit = False
        rank_deficient = False
        n_independent = l1.get("n_independent")
        n_variables = l1.get("n_variables")
    coverage_ok = bool(fit_out.get("coverage_ok", True))
    sa_gate = bool(flags.get("self_absorption_gate"))

    failed: list[str] = []
    if r_factor is not None and float(r_factor) > RF_LIMIT:
        failed.append("r_factor")
    if delta_e0 is not None and abs(float(delta_e0)) >= DELTA_E0_LIMIT:
        failed.append("delta_e0")
    if n_err_bad:
        failed.append("n_err")
    if sigma2_bad:
        failed.append("sigma2_at_bound")
    if c3_bad:
        failed.append("c3_at_bound")
    if c4_bad:
        failed.append("c4_at_bound")
    if overfit:
        failed.append("overfit")
    if rank_deficient:
        failed.append("rank_deficient")
    if flags.get("optimizer_failed"):
        failed.append("optimizer")
    if flags.get("nonfinite_parameters"):
        failed.append("nonfinite_parameters")
    if not coverage_ok:
        failed.append("coverage")
    if sa_gate:
        failed.append("self_absorption")

    mode = str(fit_out.get("mode") or "")
    weights_mode = mode == "motif_weights"
    cn_reliable = fit_out.get("cn_reliable")
    weights_reliable = fit_out.get("weights_reliable")
    qual = (fit_out.get("qualification")
            if isinstance(fit_out.get("qualification"), dict) else {})
    if qual:
        claims = {
            "mode": mode or None,
            "qualification_level": qual.get("level"),
            "fit_health_ok": (qual.get("fit_health") or {}).get("ok"),
            "cn_applicable": qual.get("cn_applicable"),
            "cn_claim_allowed": qual.get("cn_claim_allowed"),
            "weights_applicable": (qual.get("weights") or {}).get("applicable"),
            "weights_claim_allowed": (qual.get("weights") or {}).get("claim_allowed"),
        }
    else:

        claims = {
            "mode": mode or None,
            "qualification_level": None,
            "fit_health_ok": not failed,
            "cn_applicable": not weights_mode,
            "cn_claim_allowed": None,
            "weights_applicable": weights_mode,
            "weights_claim_allowed": None,
        }

    qual_health_bad = bool(
        isinstance(qual, dict) and qual
        and (qual.get("fit_health") or {}).get("ok") is False)
    if failed or qual_health_bad:
        status = "failed"
    elif weights_mode:
        status = "passed" if weights_reliable is True else "warning"
    elif cn_reliable is True:
        status = "passed"
    else:
        status = "warning"

    if failed or qual_health_bad:
        action = ("weight_quantification_blocked" if weights_mode
                  else "cn_quantification_blocked")
    elif weights_mode:
        action = ("none" if weights_reliable is True
                  else "weight_quantification_blocked")
    elif cn_reliable is True:
        action = "none"
    elif cn_reliable is False:
        action = "cn_quantification_blocked"
    else:
        action = "review_required"

    return _gate(
        status,
        threshold={
            "r_factor": RF_LIMIT,
            "abs_delta_e0_eV": DELTA_E0_LIMIT,
            "n_err": N_ERR_LIMIT,
            "n_err_fraction_of_degeneracy": N_ERR_FRACTION_LIMIT,
        },
        observed={
            "mode": mode,
            "r_factor": r_factor,
            "delta_e0": delta_e0,
            "n_err_bad": n_err_bad,
            "sigma2_at_bound": sigma2_bad,
            "c3_at_bound": c3_bad,
            "c4_at_bound": c4_bad,
            "overfit": overfit,
            "optimizer_success": (getattr(fit, "optimizer_success", None)
                                  if fit is not None else None),
            "coverage_ok": coverage_ok,
            "self_absorption_gate": sa_gate,
            "cn_reliable": cn_reliable,
            "weights_reliable": weights_reliable,
            "cn_status": fit_out.get("cn_status"),
            "n_independent": n_independent,
            "n_variables": n_variables,
            "l1": (l1 if l1 else None),
        },
        action=action,
        failed_checks=failed,
        flags=flags,
        claims=claims,
        location="xafs_fit.py:1500-1564",
    )

def _formal_cn_gate(fit_out, formal_block) -> dict:
    if formal_block is None:
        return _gate("not_applicable", observed=None,
                     action="not_run", location="xafs_fit.py:2675-2714")
    status_in = str(formal_block.get("status") or "")
    cond = (fit_out or {}).get("conditional_cn") or {}
    cond_fit = cond.get("conditional_n_fit") or {}
    ftest = cond.get("hamilton_f_test") or {}
    n_status = cond.get("n_status")
    if status_in == "ok":
        if n_status == "ok":
            status = "passed"
            action = "none"
        elif n_status == "warning":
            status = "warning"
            action = "warning_emitted"
        else:
            status = "failed"
            action = "formal_cn_refused"
    elif status_in == "hypothesis_model_only":
        status = "not_applicable"
        action = "diagnostic_only"
    elif status_in == "no_cif":
        status = "failed"
        action = "formal_cn_refused"
    elif status_in in ("legacy_unverified", "multi_site_failed",
                       "base_fit_unreliable"):
        status = "failed"
        action = "formal_cn_refused"
    else:
        status = "failed"
        action = "formal_cn_refused"
    return _gate(
        status,
        threshold={
            "n_ratio_ok": list(CN_RATIO_OK),
            "n_ratio_warn": list(CN_RATIO_WARN),
            "conditional_rf": RF_LIMIT,
            "hamilton_significant": False,
        },
        observed={
            "formal_status": status_in,
            "n_ratio": cond.get("n_ratio"),
            "n_status": n_status,
            "conditional_rf": cond_fit.get("r_factor"),
            "hamilton_significant": ftest.get("significant"),
            "hamilton_p_value": ftest.get("p_value"),
            "consistency_passed": cond.get("consistency_passed"),
        },
        action=action,
        reject_reason=formal_block.get("reject_reason"),
        location="xafs_fit.py:2694-2714",
    )


def _xanes_cross_check_gate(cross_check) -> dict:
    if not cross_check:
        return _gate("not_applicable", observed=None, action="not_run")
    warnings = list(cross_check.get("warnings") or [])
    return _gate(
        "warning" if warnings else "passed",
        threshold={"warnings": 0},
        observed={"n_warnings": len(warnings),
                  "codes": [w.get("code") for w in warnings]},
        action="warning_only" if warnings else "none",
        warnings=warnings,
        location="xafs_fit.py:1912-1920",
    )


def build_gate_ledger(*, norm=None, strict: bool = True,
                      self_absorption=None, structure=None,
                      gate_result=None, gate_results=None,
                      fit_out=None, formal_block=None,
                      xanes_cross_check=None) -> dict:
    """Aggregate all gates triggered during the current run."""
    gates = {
        "normalization": _normalization_gate(norm, strict),
        "self_absorption": _self_absorption_gate(self_absorption),
        "structure_id": _structure_id_gate(structure),
        "cif": _cif_gate(gate_result, gate_results),
        "fit": _fit_gate(fit_out),
        "formal_cn": _formal_cn_gate(fit_out, formal_block),
        "xanes_cross_check": _xanes_cross_check_gate(xanes_cross_check),
    }
    gates["summary"] = _summarize_gates(gates)
    return gates


def _summarize_gates(gates: dict) -> dict:
    passed, warned, failed, not_applicable = [], [], [], []
    for name, payload in gates.items():
        if name == "summary" or not isinstance(payload, dict):
            continue
        status = payload.get("status")
        if status == "passed":
            passed.append(name)
        elif status == "warning":
            warned.append(name)
        elif status == "failed":
            failed.append(name)
        else:
            not_applicable.append(name)
    return {
        "passed": passed,
        "warned": warned,
        "failed": failed,
        "not_applicable": not_applicable,
    }


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def build_decision_trace(context: dict | None = None) -> list[dict]:
    """Record key branching decisions in S1 -> S7 -> formal CN order.

        ``context`` accepts primitive values only (numbers, strings, booleans) to
        keep large objects out of JSON output.

    """
    c = dict(context or {})
    rows: list[dict] = []

    def add(step: str, decision: str, detail: Any = None,
            status: str = "info") -> None:
        if detail is None:
            return
        rows.append({"step": step, "decision": decision,
                     "detail": _jsonable(detail), "status": status})

    n_scans = c.get("n_scans")
    if n_scans is not None:
        add("S1", "merged_scans",
            {"n_scans": n_scans,
             "n_rejected": c.get("n_rejected_scans", 0),
             "align": c.get("align")})
    if c.get("absorber") is not None or c.get("e0") is not None:
        add("S2", "absorber_and_e0",
            {"absorber": c.get("absorber"),
             "e0_method": c.get("e0_method"),
             "e0_eV": c.get("e0"),
             "edge_energy_eV": c.get("edge_energy")})
    if c.get("plateau") is not None:
        add("S3", "normalization",
            {"plateau": c.get("plateau"),
             "strict": c.get("strict"),
             "post_window_eV": c.get("post_window")},
            status=("passed" if PLATEAU_LO <= float(c["plateau"]) <= PLATEAU_HI
                    else ("failed" if c.get("strict") else "warning")))
    if c.get("rbkg") is not None:
        add("S4", "rbkg",
            {"rbkg_A": c.get("rbkg"),
             "confidence": c.get("rbkg_confidence"),
             "manual": c.get("rbkg_manual")})
    if c.get("kmin") is not None:
        add("S5", "ft_window",
            {"kmin": c.get("kmin"), "kmax": c.get("kmax"),
             "kweight": c.get("kweight"),
             "r_first_peak_A": c.get("r_first_peak")})
    if c.get("wt_sigma") is not None:
        add("S6", "wavelet",
            {"sigma": c.get("wt_sigma"),
             "r_peak_A": c.get("r_wt_peak"),
             "k_peak": c.get("k_wt_peak")})
    if c.get("structure_status") is not None:
        add("S6.5", "structure_identification",
            {"status": c.get("structure_status"),
             "top1": c.get("structure_top1"),
             "margin": c.get("structure_margin"),
             "coverage_ok": c.get("structure_coverage_ok")})
    if c.get("phase_id") is not None or c.get("phase_source") is not None:
        add("S6.5", "phase_resolution",
            {"phase_id": c.get("phase_id"),
             "source": c.get("phase_source"),
             "model_level": c.get("model_level"),
             "absorber_site": c.get("absorber_site")})
    if c.get("catalytic_model") is not None:
        add("S6.5", "catalytic_model",
            {"model": c.get("catalytic_model")})
    if c.get("fit_mode") is not None:
        add("S7", "fit",
            {"mode": c.get("fit_mode"),
             "motif": c.get("fit_motif"),
             "rmin_A": c.get("fit_rmin"),
             "rmax_A": c.get("fit_rmax"),
             "s02": c.get("s02"),
             "s02_source": c.get("s02_source")})
    if c.get("cn_reliable") is not None:
        add("S7", "cn_reliability",
            {"cn_reliable": c.get("cn_reliable"),
             "cn_status": c.get("cn_status"),
             "flags": c.get("fit_flags")},
            status=("passed" if c.get("cn_reliable") else "warning"))
    if c.get("formal_status") is not None:
        add("P3", "formal_cn",
            {"status": c.get("formal_status"),
             "reject_reason": c.get("formal_reject_reason"),
             "n_ratio": c.get("n_ratio")},
            status=("passed" if c.get("formal_status") == "ok"
                    else "warning" if c.get("formal_status") == "hypothesis_model_only"
                    else "failed"))
    if c.get("xanes_cross_check_warnings") is not None:
        add("T8", "xanes_cross_check",
            {"n_warnings": c.get("xanes_cross_check_warnings")},
            status=("warning" if c.get("xanes_cross_check_warnings") else "passed"))
    return rows


def build_summary(gates: dict, fit_out=None, formal_block=None) -> dict:
    summary = dict(gates.get("summary") or _summarize_gates(gates))
    qual = ((fit_out or {}).get("qualification")
            if isinstance(fit_out, dict) else None) or {}
    summary.update({
        "cn_reliable": (fit_out or {}).get("cn_reliable"),
        "cn_status": (fit_out or {}).get("cn_status"),
        "formal_cn_status": (formal_block or {}).get("status"),
        "formal_cn_reject_reason": (formal_block or {}).get("reject_reason"),
        "qualification_level": qual.get("level"),
        "cn_claim_allowed": qual.get("cn_claim_allowed"),
        "diagnostic_only": qual.get("diagnostic_only"),
        "qualification_reason": qual.get("summary"),
        "fit_health_ok": (qual.get("fit_health") or {}).get("ok"),
        "cn_applicable": qual.get("cn_applicable"),
        "weights_reliable": (fit_out or {}).get("weights_reliable"),
        "weights_claim_allowed": qual.get("weights_claim_allowed"),
    })
    return summary


def snapshot_artifacts(outdir) -> dict:
    """Record mtimes of existing artifacts under ``outdir`` as a pre-run baseline.

        Used by ``build_run_manifest`` to distinguish newly written/updated files
        from prior artifacts. Skips the ``.backup`` directory.

    """
    outdir = Path(outdir)
    snap = {}
    if outdir.is_dir():
        for f in outdir.rglob("*"):
            if not f.is_file() or ".backup" in f.parts:
                continue
            try:
                snap[f.relative_to(outdir).as_posix()] = f.stat().st_mtime
            except OSError:
                continue
    return snap


def build_run_manifest(outdir, baseline: dict, *, meta_name=None) -> dict:
    """List artifacts written or updated during the current run (mtime strictly newer than baseline or newly created).

        ``baseline`` comes from ``snapshot_artifacts`` at run start. Unchanged files
        share equal mtimes, so strict ``>`` excludes stale outputs. ``meta_name``
        (written afterward) is appended manually.

    """
    import datetime as _dt

    outdir = Path(outdir)
    artifacts = []
    if outdir.is_dir():
        for f in sorted(outdir.rglob("*")):
            if not f.is_file() or ".backup" in f.parts:
                continue
            rel = f.relative_to(outdir).as_posix()
            try:
                mt = f.stat().st_mtime
            except OSError:
                continue
            if rel not in baseline or mt > baseline[rel]:
                artifacts.append(rel)
    if meta_name and meta_name not in artifacts:
        artifacts.append(meta_name)
    return {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "artifacts": sorted(artifacts),
        "note": "Artefacts newly written/modified by this run; unlisted older files in the directory are historical remnants",
    }


def build_output_meta(prov: Provenance, *, norm=None, strict: bool = True,
                      self_absorption=None, structure=None,
                      gate_result=None, gate_results=None,
                      fit_out=None, formal_block=None,
                      xanes_cross_check=None,
                      overrides: dict | None = None,
                      source_overrides: dict | None = None,
                      decision_context: dict | None = None) -> dict:
    """Build the four top-level provenance blocks ready to merge into ``_meta.json``."""
    params = prov.param_block(overrides, source_overrides)
    gates = build_gate_ledger(
        norm=norm, strict=strict, self_absorption=self_absorption,
        structure=structure, gate_result=gate_result,
        gate_results=gate_results, fit_out=fit_out,
        formal_block=formal_block, xanes_cross_check=xanes_cross_check)
    return {
        "software": _software_info(),
        "params": params,
        "gates": gates,
        "decisions": build_decision_trace(decision_context),
        "summary": build_summary(gates, fit_out, formal_block),
    }


def _read_git_commit(git_dir: Path, ref_name: str) -> str | None:
    """Read loose or packed git refs, supporting git worktree ``commondir`` redirection."""
    bases = [git_dir]
    common_file = git_dir / "commondir"
    if common_file.is_file():
        try:
            common = Path(common_file.read_text(encoding="utf-8").strip())
            if not common.is_absolute():
                common = (git_dir / common).resolve()
            bases.append(common)
        except OSError:
            pass
    for base in bases:
        p = base / ref_name
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
        packed = base / "packed-refs"
        if packed.is_file():
            try:
                for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2 and parts[1].strip() == ref_name:
                        return parts[0].strip()
            except OSError:
                pass
    return None


def _software_info() -> dict[str, Any]:
    """Collect runtime, dependency versions, and git commit hash read-only without spawning subprocesses."""
    info: dict[str, Any] = {"python": sys.version.split()[0]}
    for mod_name in ("numpy", "scipy", "larch"):
        try:
            mod = __import__(mod_name)
            info[mod_name] = getattr(mod, "__version__", None)
        except Exception:  # noqa: BLE001
            info[mod_name] = None
    try:
        from importlib import metadata as _metadata
        for dist in ("matplotlib", "xraylarch", "xraydb", "gemmi",
                     "PyYAML", "requests"):
            try:
                info[dist] = _metadata.version(dist)
            except Exception:  # noqa: BLE001
                info[dist] = None
    except Exception:  # noqa: BLE001
        pass

    repo_root = Path(__file__).resolve().parents[3]
    git_path = repo_root / ".git"
    git_dir: Path | None = None
    if git_path.is_dir():
        git_dir = git_path
    elif git_path.is_file():
        try:
            raw = git_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw.lower().startswith("gitdir:"):
                cand = Path(raw.split(":", 1)[1].strip())
                if not cand.is_absolute():
                    cand = (repo_root / cand).resolve()
                if cand.is_dir():
                    git_dir = cand
        except (OSError, ValueError):
            pass
    if git_dir is not None:
        head = git_dir / "HEAD"
        if head.is_file():
            try:
                ref = head.read_text(encoding="utf-8", errors="replace").strip()
                if ref.startswith("ref: "):
                    ref_name = ref[5:].strip()
                    info["git_ref"] = ref_name
                    resolved = _read_git_commit(git_dir, ref_name)
                    if resolved:
                        ref = resolved
                info["git_commit"] = ref
            except OSError:
                pass
    info.setdefault("git_ref", None)
    info.setdefault("git_commit", None)
    return info


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _short(value: Any, limit: int = 52) -> str:
    try:
        text = json.dumps(_jsonable(value), ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        text = str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def format_params(params: dict) -> str:
    eff = params.get("effective") or {}
    src = params.get("sources") or {}
    units = params.get("units") or {}
    stages = params.get("stages") or {}
    lines = [
        "Effective parameters (CLI / config / default / automatic)",
        f"{'Parameter':<30} {'Value':<30} {'Source':<8} {'Unit':<8} Stage",
        "-" * 96,
    ]
    for key in sorted(eff):
        lines.append(
            f"{key:<30} {_short(eff[key], 28):<30} "
            f"{src.get(key, ''):<8} {units.get(key, ''):<8} "
            f"{stages.get(key, '')}")
    lines.append("-" * 96)
    lines.append(f"Input files: {params.get('inputs') or []}")
    lines.append(f"Config file: {params.get('config_file') or '(none)'}")
    lines.append(f"Config keys: {params.get('config_keys_applied') or []}")
    lines.append(f"Command line: {' '.join(params.get('cli_argv') or [])}")
    return "\n".join(lines)


def format_gates(gates: dict) -> str:
    lines = [
        "Confidence gate ledger (threshold / observed / status / action)",
        f"{'Gate':<22} {'Status':<14} {'Action':<28} Observed / threshold",
        "-" * 120,
    ]
    for name in ("normalization", "self_absorption", "structure_id", "cif",
                 "fit", "formal_cn", "xanes_cross_check"):
        payload = gates.get(name) or {}
        lines.append(
            f"{name:<22} {str(payload.get('status', '')):<14} "
            f"{str(payload.get('action', '')):<28} "
            f"{_short(payload.get('observed'), 40)}")
        if payload.get("threshold") is not None:
            lines.append(f"{'':<22} {'':<14} {'':<28} "
                         f"threshold {_short(payload.get('threshold'), 52)}")
        if payload.get("reject_reason"):
            lines.append(f"{'':<22} {'':<14} {'':<28} "
                         f"reject reason {_short(payload.get('reject_reason'), 52)}")
    summary = gates.get("summary") or {}
    lines.append("-" * 120)
    lines.append(f"Passed: {summary.get('passed') or []}")
    lines.append(f"Warnings: {summary.get('warned') or []}")
    lines.append(f"Failed: {summary.get('failed') or []}")
    lines.append(f"Not applicable: {summary.get('not_applicable') or []}")
    return "\n".join(lines)
