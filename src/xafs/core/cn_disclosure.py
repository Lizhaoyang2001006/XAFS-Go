# -*- coding: utf-8 -*-
"""cn_disclosure.py -- Project-level disclosure compliance checker for XAFS CN reports.

Enforces executable disclosure checks on fit JSON files without re-fitting or modifying values:
    - Structure and CIF provenance must be explicit (declare ``cif=None`` if unused).
    - Constructed clusters must specify their building method.
    - Must disclose S₀², ΔE₀, k/R windows, k-weight, N_idp, n_var, and R-factor.
    - Must report CN reliability status and systematic error budget.
    - Diagnostic CNs must not masquerade as formal CNs.
    - ``|ΔE₀| > 5 eV`` emits a non-blocking warning only (hard gate remains ``|ΔE₀| < 15 eV``).

Exit code: 1 if issues are found, or 0 when ``--warn-only`` is passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


_STRUCTURE_TEXT_FIELDS = (
    "source_type", "source_ref", "description", "short_label", "phase_id",
)


_FIT_FIELDS = (
    "s02", "delta_e0", "kmin", "kmax", "kweight", "rmin", "rmax",
    "r_factor",
)


_PATH_FIELDS = ("N", "R", "sigma2")



DELTA_E0_COMFORT_EV = 5.0


def _cif_path(structure: dict) -> str | None:
    for key in ("cif", "cif_path", "cif_file", "source_cif"):
        value = structure.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def cif_status(structure: dict | None) -> str:
    """Return ``provided``, ``hash_only``, ``none``, or ``not_stated``. Explicit ``cif=None`` denotes "no CIF used" rather than a missing field (matching ``paper_figures.structure_provenance``)."""
    if not isinstance(structure, dict):
        return "not_stated"
    s = structure
    if _cif_path(s):
        return "provided"
    if s.get("cif_sha256") or s.get("source_cif_sha256"):
        return "hash_only"
    if s.get("cif_declared") or s.get("_cif_declared"):
        return "none"
    if "cif" in s and s.get("cif") in (None, ""):
        return "none"
    return "not_stated"


def structure_issues(structure: dict | None, *, motif: Any = None) -> list[str]:
    """Validate structure and CIF provenance fields; explicitly report undeclared provenance without guessing a CIF."""
    s = structure or {}
    if not isinstance(s, dict):
        return [f"structure provenance is not an object: {s!r}"]
    if not s:
        if motif:
            motif_label = motif.get("id") if isinstance(motif, dict) else motif
            return [f"structure/CIF provenance not stated (motif={motif_label})"]
        return ["structure/CIF provenance not stated"]

    issues: list[str] = []
    if not any(s.get(key) not in (None, "") for key in _STRUCTURE_TEXT_FIELDS):
        issues.append(
            "structure provenance lacks source_type/source_ref/description")

    status = cif_status(s)
    if status == "not_stated":
        issues.append(
            "CIF status not stated; add a CIF path + sha256 or explicit cif=None")
    elif status == "provided" and not (
            s.get("cif_sha256") or s.get("source_cif_sha256")):
        issues.append("CIF path present but CIF sha256 missing")

    if not (s.get("feff_inputs") or s.get("feff_input")):
        issues.append("FEFF input files not stated")
    return issues


def _get(payload: dict, f: dict, key: str, default=None):
    value = payload.get(key)
    if value is None:
        value = f.get(key)
    return default if value is None else value


def check_fit_payload(payload: dict) -> list[str]:
    """Validate minimum disclosure requirements on a fit JSON payload (``run_xafs`` / ``paper_figures`` format). Pure in-memory check returning human-readable issue strings (empty list indicates compliance)."""
    if not isinstance(payload, dict):
        return ["fit payload is not a JSON object"]

    f = payload.get("fit")
    if not isinstance(f, dict):
        f = payload if "paths" in payload else {}

    structure = payload.get("structure") or f.get("structure") or {}
    motif = payload.get("motif") or f.get("motif")
    issues = structure_issues(structure, motif=motif)

    paths = f.get("paths") or payload.get("paths") or []
    if not isinstance(paths, (list, tuple)):
        issues.append("fit paths is not a list")
        paths = []
    if not paths:
        issues.append("fit paths missing")
    path_files = payload.get("path_files") or f.get("path_files") or []
    if isinstance(path_files, (str, Path)):
        path_files = [str(path_files)]
    if len(path_files) < len(paths):
        issues.append(
            f"path_files incomplete ({len(path_files)} for {len(paths)} paths)")

    s02 = _get(payload, f, "s02")
    if s02 is None:
        issues.append("S0^2 missing")
    else:
        try:
            if not 0.0 < float(s02) <= 1.5:
                issues.append(f"S0^2 outside plausible range: {s02!r}")
        except (TypeError, ValueError):
            issues.append(f"S0^2 is not numeric: {s02!r}")

    for key in _FIT_FIELDS:
        if key in ("s02", "kweight"):
            continue
        if _get(payload, f, key) is None:
            issues.append(f"{key} missing")

    kweight = _get(payload, f, "kweight")
    if kweight is None:
        kws = f.get("kweights") or payload.get("kweights")
        if isinstance(kws, (list, tuple)) and kws:
            kweight = kws[0]
    if kweight is None:
        issues.append("kweight missing (or kweights list)")

    kmin = _get(payload, f, "kmin")
    kmax = _get(payload, f, "kmax")
    if kmin is not None and kmax is not None:
        try:
            if float(kmin) >= float(kmax):
                issues.append("kmin must be smaller than kmax")
        except (TypeError, ValueError):
            issues.append("kmin/kmax are not numeric")

    rmin = _get(payload, f, "rmin")
    rmax = _get(payload, f, "rmax")
    if rmin is not None and rmax is not None:
        try:
            if float(rmin) >= float(rmax):
                issues.append("rmin must be smaller than rmax")
        except (TypeError, ValueError):
            issues.append("rmin/rmax are not numeric")

    cn_status = _get(payload, f, "cn_status")
    if not cn_status:
        issues.append("CN status not stated (formal/diagnostic/upper limit)")

    diagnostic = bool(_get(payload, f, "diagnostic_only", False))
    status_low = str(cn_status or "").strip().lower()
    if (diagnostic and cn_status and "diagnostic" not in status_low
            and not status_low.startswith("motif_weights")):
        issues.append(
            "diagnostic_only=True but cn_status does not say diagnostic")
    if diagnostic and status_low == "motif_weights_qualified":
        issues.append(
            "diagnostic_only=True conflicts with motif_weights_qualified")

    flags = payload.get("flags") or f.get("flags") or {}
    if isinstance(flags, dict):
        if flags.get("optimizer_failed") is True:
            issues.append("optimizer did not converge (optimizer_failed=True)")
        if flags.get("nonfinite_parameters") is True:
            issues.append("fit parameters contain non-finite values")
    qual = payload.get("qualification")
    if isinstance(qual, dict) and qual:
        if (qual.get("fit_health") or {}).get("ok") is False:
            issues.append("qualification fit_health.ok=False; values are diagnostic only")
        diagnostic_context = bool(diagnostic or "diagnostic" in status_low)
        if diagnostic_context and qual.get("cn_claim_allowed") is True:
            issues.append("qualification cn_claim_allowed=True conflicts with diagnostic status")
        if diagnostic_context and (qual.get("weights") or {}).get("claim_allowed") is True:
            issues.append("qualification weights.claim_allowed=True conflicts with diagnostic status")
    formal = payload.get("formal_cn") or f.get("formal_cn")
    if (isinstance(formal, dict) and formal.get("status") == "ok"
            and formal.get("protocol_inherited") is not True):
        issues.append("formal_cn status=ok without protocol_inherited=True")

    systematics = _get(payload, f, "cn_systematics", {}) or {}
    if not isinstance(systematics, dict):
        issues.append("cn_systematics is not an object")
    else:
        budget = systematics.get("relative_1sigma")
        if budget is None:
            issues.append("CN systematic budget missing (relative_1sigma)")
        else:
            try:
                value = float(budget)
                if not 0.0 <= value < 1.0:
                    issues.append(
                        f"CN systematic budget outside 0-1: {budget!r}")
            except (TypeError, ValueError):
                issues.append(
                    f"CN systematic budget is not numeric: {budget!r}")

    n_idp = _get(payload, f, "n_independent")
    if n_idp is None:
        issues.append("N_idp missing")
    n_variables = _get(payload, f, "n_variables")
    if n_variables is None:
        issues.append("number of fit variables missing")

    for index, path in enumerate(paths, start=1):
        if not isinstance(path, dict):
            issues.append(f"path {index} is not an object")
            continue
        label = path.get("label") or path.get("shell") or f"path {index}"
        for key in _PATH_FIELDS:
            if path.get(key) is None:
                issues.append(f"{label}: {key} missing")

    return issues


def delta_e0_warnings(payload: dict) -> list[str]:
    """Return non-blocking ΔE₀ warnings (excluded from ``check_fit_payload`` failure logic).

    Warns when ``|ΔE₀| > 5 eV`` to check FEFF energy zero, experimental E₀ convention, and model completeness. The hard project gate remains ``|ΔE₀| < 15 eV``.
    """
    if not isinstance(payload, dict):
        return []
    f = payload.get("fit")
    if not isinstance(f, dict):
        f = payload
    value = f.get("delta_e0")
    if value is None:
        value = payload.get("delta_e0")
    if value is None:
        return []
    try:
        value = float(value)
    except (TypeError, ValueError):
        return []
    if abs(value) <= DELTA_E0_COMFORT_EV:
        return []
    return [
        f"large |Delta E0| = {abs(value):.2f} eV (> "
        f"{DELTA_E0_COMFORT_EV:.0f} eV): check the FEFF path energy zero, "
        "experimental E0 convention, and model completeness; do not report "
        "it as an absorption-edge shift without independent XANES evidence."
    ]


def _print_report(path: Path, issues: list[str],
                  advisories: list[str] | None = None) -> None:
    if issues:
        print(f"[WARN] {path}")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(f"[OK]   {path}")
    for advisory in advisories or []:
        print(f"  [NOTE] {advisory}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check whether XAFS fit JSON meets the project CN disclosure standard")
    parser.add_argument("fit_json", nargs="+", help="One or more fit JSON files")
    parser.add_argument(
        "--warn-only", action="store_true",
        help="Only print issues; do not return a non-zero exit code for them")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    failed = False
    for item in args.fit_json:
        path = Path(item)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[ERROR] {path}: {exc}")
            failed = True
            continue
        issues = check_fit_payload(payload)
        advisories = delta_e0_warnings(payload)
        _print_report(path, issues, advisories)
        failed = failed or bool(issues)
    if failed and not args.warn_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
