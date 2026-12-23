# -*- coding: utf-8 -*-
"""result_qualification.py -- unified result qualification and disclosure criteria.

Fit health, CN applicability/reliability, formal CN, motif weights, and LCF
weights are evaluated independently. This module assembles read-only
qualification records without refitting or modifying physical values.
"""
from __future__ import annotations

from typing import Any

SCHEMA = "xafs-result-qualification-v2"

LEVEL_NOT_RUN = "not_run"
LEVEL_FORMAL_OK = "formal_cn_qualified"
LEVEL_FORMAL_REJECTED = "formal_cn_rejected"
LEVEL_DIAGNOSTIC = "diagnostic_only"
LEVEL_DIAGNOSTIC_REJECTED = "diagnostic_rejected"
LEVEL_WEIGHTS_OK = "motif_weights_qualified"
LEVEL_WEIGHTS_REJECTED = "motif_weights_rejected"


def _unique(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _flag_reasons(flags: dict) -> list[str]:
    mapping = (
        ("overfit", "number of variables >= independent points"),
        ("rank_deficient", "parameter Jacobian is rank-deficient"),
        ("optimizer_failed", "optimizer did not converge"),
        ("nonfinite_parameters", "fit result contains non-finite parameters"),
        ("r_factor_bad", "R-factor exceeds threshold"),
        ("delta_e0_bad", "|Delta E0| exceeds threshold"),
        ("n_err_bad", "formal uncertainty of N is too large"),
        ("sigma2_at_bound", "sigma^2 hit the lower bound"),
        ("c3_at_bound", "C3 hit a bound"),
        ("c4_at_bound", "C4 hit a bound"),
        ("coverage_bad", "structure coverage failed"),
        ("self_absorption_gate", "fluorescence self-absorption gate failed"),
        ("plateau_bad", "post-edge normalization plateau missing, non-finite, or out of range"),
        ("alignment_bad", "requested energy alignment failed or was unstable"),
        ("resolution_bad", "sub-Rayleigh/light-element near-degeneracy was not resolved"),
        ("outer_shell_unsupported", "outer-shell Hamilton F-test does not support the shell"),
        ("mm_bond_unsupported", "metal-bond Hamilton F-test does not support the bond"),
    )
    return [text for key, text in mapping if flags.get(key)]


def _weight_reasons(flags: dict) -> list[str]:
    mapping = (
        ("weight_at_bound", "component weights hit a softmax bound"),
        ("weight_err_bad", "formal uncertainty of component weights is too large"),
        ("weight_degenerate", "scattering paths of different components are not distinguishable"),
    )
    return [text for key, text in mapping if flags.get(key)]


def _global_failure_reasons(fit_out: dict) -> list[str]:
    reasons: list[str] = []
    if fit_out.get("degraded") or fit_out.get("fit_diagnostic_only"):
        reasons.extend(str(x) for x in
                       (fit_out.get("degradation_reasons") or []))
        if not reasons:
            reasons.append("underlying fit was downgraded")
    if fit_out.get("alignment_bad"):
        al = _as_dict(fit_out.get("alignment"))
        reasons.append("Energy alignment failed or was unstable: " + str(
            al.get("reason") or al.get("note") or al.get("status") or "unknown"))
    reasons.extend(_flag_reasons(_as_dict(fit_out.get("flags"))))
    for obj in (fit_out, fit_out.get("fit"), fit_out.get("l1")):
        if isinstance(obj, dict):
            opt = obj.get("optimizer_success")
            msg = obj.get("optimizer_message")
        else:
            opt = getattr(obj, "optimizer_success", None)
            msg = getattr(obj, "optimizer_message", None)
        if opt is False:
            reasons.append("optimizer did not converge"
                           + (f": {msg}" if msg else ""))
    return _unique(reasons)


def assess_alignment_qualification(alignment: Any) -> dict:
    """Compress S1.5 alignment status into propagatable reliability fields."""
    a = _as_dict(alignment)
    requested = bool(a.get("requested"))
    ok = a.get("ok")
    status = str(a.get("status") or (
        "passed" if requested and ok is True
        else "reference_unavailable" if requested
        else "not_requested"
    ))
    bad = requested and (ok is not True or status not in ("passed", "ok"))
    return {
        "requested": requested,
        "performed": bool(a.get("performed")),
        "status": status,
        "ok": ok,
        "reliable": not bad,
        "blocking": bool(bad),
        "reason": str(a.get("reason") or a.get("note") or ""),
    }


def _not_run_qualification() -> dict:
    return {
        "schema": SCHEMA,
        "level": LEVEL_NOT_RUN,
        "cn_applicable": None,
        "cn_claim_allowed": False,
        "diagnostic_only": True,
        "fit_cn_reliable": None,
        "formal_cn_status": None,
        "formal_cn_reject_reason": None,
        "weights_claim_allowed": False,
        "weights_reliable": None,
        "fit_health": {"ok": None, "reasons": ["S7 fit was not run"]},
        "cn": {"applicable": None, "reliable": None,
               "claim_allowed": False, "reasons": ["S7 fit was not run"]},
        "formal_cn": {"present": False, "status": None,
                      "qualified": False, "claim_allowed": False,
                      "reasons": []},
        "weights": {"applicable": False, "reliable": None,
                    "claim_allowed": False, "reasons": []},
        "reasons": ["S7 fit was not run"],
        "summary": "S7 fit was not run; no CN conclusion is available.",
        "summary_en": "S7 fitting was not run; no CN claim is available.",
        "formal_cn_rows": 0,
    }


def assess_fit_qualification(fit_out: Any) -> dict:
    """Derive fit health, CN, formal CN, and motif-weight qualifications independently from underlying facts."""
    if not isinstance(fit_out, dict) or not fit_out:
        return _not_run_qualification()

    mode = str(fit_out.get("mode") or "")
    weights_applicable = mode == "motif_weights"
    cn_applicable = not weights_applicable
    raw_cn_reliable = fit_out.get("cn_reliable")
    raw_weights_reliable = (fit_out.get("weights_reliable")
                            if weights_applicable else None)
    flags = _as_dict(fit_out.get("flags"))
    global_reasons = _global_failure_reasons(fit_out)
    fit_health_ok = not global_reasons

    formal = fit_out.get("formal_cn")
    has_formal = isinstance(formal, dict)
    formal_status = formal.get("status") if has_formal else None
    formal_reason = formal.get("reject_reason") if has_formal else None

    cn_reasons: list[str] = []
    if cn_applicable:
        cn_reasons.extend(global_reasons)
        if raw_cn_reliable is False and not cn_reasons:
            cn_reasons.append("main fit has cn_reliable=False (see flags for details)")
        elif raw_cn_reliable is None:
            cn_reasons.append("main fit did not provide cn_reliable")
    cn_reliable_ok = bool(
        cn_applicable and raw_cn_reliable is True and not cn_reasons)

    formal_rows = formal.get("rows") if has_formal else None
    formal_reasons: list[str] = []
    if has_formal:
        formal_reasons.extend(cn_reasons)
        if formal_status == "ok":

            if formal.get("protocol_inherited") is not True:
                formal_reasons.append("formal_cn does not explicitly record protocol_inherited=True")
            if formal.get("cn_reliable") is False:
                formal_reasons.append("formal_cn itself records cn_reliable=False")
            if not isinstance(formal_rows, list) or not formal_rows:
                formal_reasons.append("formal_cn.status=ok but there are no formal rows")
            else:
                for idx, row in enumerate(formal_rows):
                    if not isinstance(row, dict):
                        formal_reasons.append(f"formal_cn row {idx + 1} is not an object")
                        break
                    gate = str(row.get("gate_status") or "").strip().lower()
                    n_fit = row.get("n_fit")
                    if gate not in ("passed", "warning"):
                        formal_reasons.append(
                            f"formal_cn row {idx + 1} has gate_status={gate!r} is not authorized")
                        break
                    if n_fit is None or str(n_fit).strip() == "":
                        formal_reasons.append(
                            f"formal_cn row {idx + 1} is missing n_fit")
                        break
        elif formal_reason:
            formal_reasons.append(str(formal_reason))
        formal_reasons = _unique(formal_reasons)
    formal_ok = bool(
        has_formal and formal_status == "ok"
        and isinstance(formal_rows, list) and formal_rows
        and cn_reliable_ok and not formal_reasons)

    weight_reasons: list[str] = []
    if weights_applicable:
        weight_reasons.extend(global_reasons)
        weight_reasons.extend(_weight_reasons(flags))
        if raw_weights_reliable is not True:
            weight_reasons.append("main fit weights_reliable is not True")
        weight_reasons = _unique(weight_reasons)
    weights_claim_allowed = bool(
        weights_applicable and raw_weights_reliable is True
        and not weight_reasons)

    legacy_formal_ok = bool(
        not has_formal and cn_reliable_ok
        and fit_out.get("cn_claim_allowed") is True
        and fit_out.get("diagnostic_only") is False
        and str(fit_out.get("cn_status") or "") in ("ok", "formal_cn"))
    cn_claim_allowed = bool(formal_ok or legacy_formal_ok)

    if weights_applicable:
        if weights_claim_allowed:
            level = LEVEL_WEIGHTS_OK
            reasons: list[str] = []
            summary = (
                "Phase-fraction weights passed the independent weight gate and may support weight claims; the N column is effective "
                "degeneracy N_eff, not coordination number (CN not applicable).")
            summary_en = (
                "Mixture weights passed their independent qualification gate; "
                "N is effective degeneracy N_eff, not a coordination number.")
        else:
            level = LEVEL_WEIGHTS_REJECTED
            reasons = weight_reasons or ["Weight-fit qualification failed"]
            summary = (
                "Phase-fraction weights failed the independent weight gate; values are diagnostic only and cannot support weight "
                "claims. Reason: " + "; ".join(reasons))
            summary_en = (
                "Mixture weights failed their independent qualification gate; "
                "values are diagnostic only and must not be reported as weights.")
        diagnostic_only = not weights_claim_allowed
    elif has_formal:
        if formal_ok:
            level = LEVEL_FORMAL_OK
            reasons = []
            summary = (
                "Formal coordination number passed structure-source, fit-reliability, and consistency gates and may support quantitative conclusions.")
            summary_en = (
                "Formal coordination numbers passed structure-source, fit-"
                "reliability, consistency, and inherited-protocol gates.")
        else:
            level = LEVEL_FORMAL_REJECTED
            reasons = formal_reasons or ["Formal CN qualification failed"]
            summary = (
                "Formal CN was rejected; fitted values are diagnostic only and cannot be reported as formal coordination numbers. "
                "Reason: " + "; ".join(reasons))
            summary_en = (
                "Formal coordination numbers were refused; values remain "
                "diagnostic only.")
        diagnostic_only = not formal_ok
    elif legacy_formal_ok:
        level = LEVEL_FORMAL_OK
        reasons = []
        summary = "Formal coordination number passed underlying reliability and explicit authorization flags and may support quantitative conclusions."
        summary_en = "Formal coordination numbers passed explicit qualification fields."
        diagnostic_only = False
    elif cn_reliable_ok:
        level = LEVEL_DIAGNOSTIC
        reasons = ["Formal-CN track not requested or not passed"]
        summary = (
            "Current result is a diagnostic fit only (no formal CN); values may be used as diagnostic reference "
            "and must not be written as formal coordination-number conclusions.")
        summary_en = (
            "Diagnostic-only fit; CN values are not authorized as formal claims.")
        diagnostic_only = True
    else:
        level = LEVEL_DIAGNOSTIC_REJECTED
        reasons = _unique(cn_reasons or global_reasons or ["CN qualification failed"])
        summary = (
            "Fit gates failed; only diagnostic values are retained and cannot support CN/quantitative conclusions. "
            "Reason: " + "; ".join(reasons))
        summary_en = (
            "Fit qualification failed; values are diagnostic only and must "
            "not be reported as CN or quantitative conclusions.")
        diagnostic_only = True

    return {
        "schema": SCHEMA,
        "level": level,
        "cn_applicable": bool(cn_applicable),
        "cn_claim_allowed": bool(cn_claim_allowed),
        "diagnostic_only": bool(diagnostic_only),
        "fit_cn_reliable": (None if raw_cn_reliable is None
                            else bool(raw_cn_reliable)),
        "formal_cn_status": formal_status,
        "formal_cn_reject_reason": formal_reason,
        "weights_claim_allowed": bool(weights_claim_allowed),
        "weights_reliable": raw_weights_reliable,
        "fit_health": {"ok": bool(fit_health_ok),
                       "reasons": list(global_reasons)},
        "cn": {"applicable": bool(cn_applicable),
               "reliable": (None if raw_cn_reliable is None
                            else bool(raw_cn_reliable)),
               "qualified": bool(cn_reliable_ok),
               "claim_allowed": bool(cn_claim_allowed),
               "reasons": list(cn_reasons)},
        "formal_cn": {"present": bool(has_formal),
                      "status": formal_status,
                      "qualified": bool(formal_ok),
                      "claim_allowed": bool(formal_ok or legacy_formal_ok),
                      "reasons": list(formal_reasons)},
        "weights": {"applicable": bool(weights_applicable),
                    "reliable": raw_weights_reliable,
                    "claim_allowed": bool(weights_claim_allowed),
                    "reasons": list(weight_reasons)},
        "reasons": list(reasons),
        "summary": summary,
        "summary_en": summary_en,
        "formal_cn_rows": len(formal.get("rows") or []) if has_formal else 0,
    }


def finalize_fit_qualification(fit_out: dict) -> dict:
    """Refresh unified qualification fields in place and sync derived display fields without mutating raw physical facts."""
    qual = assess_fit_qualification(fit_out)
    fit_out["qualification"] = qual
    fit_out["diagnostic_only"] = bool(qual["diagnostic_only"])
    fit_out["cn_claim_allowed"] = bool(qual["cn_claim_allowed"])
    fit_out["cn_applicable"] = qual["cn_applicable"]
    if qual["weights"]["applicable"]:
        fit_out["weights_claim_allowed"] = bool(
            qual["weights_claim_allowed"])
    return qual


def assess_lcf_qualification(lcf_res: Any) -> dict:
    """Build unified disclosure metadata for LCF optimization and end-member identifiability."""
    if not isinstance(lcf_res, dict) or not lcf_res:
        return {
            "schema": SCHEMA,
            "level": "not_run",
            "reliable": False,
            "diagnostic_only": True,
            "status": "not_run",
            "reject_reason": "LCF was not run",
        }
    best = _as_dict(lcf_res.get("best"))
    status = str(lcf_res.get("status") or best.get("status") or "")
    optimizer_success = lcf_res.get(
        "optimizer_success", best.get("optimizer_success"))
    identifiable = lcf_res.get(
        "identifiable", best.get("identifiable", False))
    if status == "ok" and optimizer_success is not True:
        status = "optimizer_failed"
    elif status == "ok" and identifiable is not True:
        status = "not_identifiable"
    reliable = bool(
        status == "ok" and optimizer_success is True and identifiable is True)
    if not status:
        if optimizer_success is not True:
            status = "optimizer_failed"
        elif identifiable is not True:
            status = "not_identifiable"
        else:
            status = "ok"
    reason = lcf_res.get("reject_reason") or best.get("reject_reason") or ""
    if status == "optimizer_failed" and not reason:
        reason = str(lcf_res.get("optimizer_message")
                     or best.get("optimizer_message") or "optimization did not converge")
    elif status in ("not_identifiable", "underdetermined") and not reason:
        reason = "end-member weights are unidentifiable or residual degrees of freedom are insufficient"
    return {
        "schema": SCHEMA,
        "level": "lcf_qualified" if reliable else "lcf_rejected",
        "reliable": reliable,
        "diagnostic_only": not reliable,
        "status": status,
        "optimizer_success": optimizer_success,
        "identifiable": bool(identifiable) if identifiable is not None else None,
        "reject_reason": str(reason),
    }
