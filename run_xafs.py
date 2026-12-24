# -*- coding: utf-8 -*-
"""run_xafs.py - Command-line entry point: parse arguments, invoke xafs_pipeline, and write outputs.
=============================================================================================
This file does only three things: parse CLI arguments, call ``xafs_pipeline.process_sample``,
and write artifacts. **It contains no physics calculations**: numerics live in
``athena`` / ``artemis`` / ``larch_wt``, orchestration lives in ``xafs_pipeline``,
and structure-dissection plotting lives in ``xafs_plots`` / ``xafs_plot_special``.

Usage:
    python run_xafs.py <data files...> [--absorber Fe] [-o outdir] [--align]
                        [--identify] [--fit] [--fit-motif ID]
                        [--fit-rmin A] [--fit-rmax A] [--allow-ambiguous]
                        [--fit-weights]
                        [--l1-ligand O] [--l1-geometry oct]
                        [--strict/--no-strict] [--plot {none,structure,full,paper}]
    python run_xafs.py                     # runs built-in Fe standard example when no args are given

    --fit automatically performs multi-shell CN fitting when identification is confident;
    for partial/ambiguous/no_match it falls back to L1 first-shell fitting. Elements with
    uncalibrated S₀² are always rejected from CN quantification.

Processing chain (inside xafs_pipeline.process_sample):
    S1   xafs_io.read_scan           → RawScan
    S1.5 athena.merge_scans          → merged scan (optional align_by_reference)
    S2   athena.determine_e0         → E0
    S3   athena.normalize_absorption → NormalizedScan
    S4   athena.optimize_rbkg        → Rbkg
    S5   athena.extract_chi_k / ft_to_r_space → ChiK / FourierTransform
    S6   larch_wt.continuous_wavelet_transform → WaveletMap
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_DIR = PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: E402,F401

import absorber as absorber_mod  # noqa: E402
import artemis_stats  # noqa: E402
import cn_table  # noqa: E402
import cif_gate  # noqa: E402
import phase_resolver  # noqa: E402
import result_qualification  # noqa: E402
import xafs_config  # noqa: E402
import xafs_fit  # noqa: E402
import xafs_io  # noqa: E402
import xafs_lcf  # noqa: E402
import xafs_pipeline  # noqa: E402
import xafs_plot_special  # noqa: E402
import xafs_plots  # noqa: E402
import xafs_provenance  # noqa: E402
import xafs_writer  # noqa: E402
from xafs_core import XAFSConfigError  # noqa: E402

T5_CALIBRATION_DIR = PROJECT_ROOT / "data" / "s02_calibration"




if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _serialize_fit_obj(fit) -> dict:
    """Serialize a FitResult object into a JSON-safe summary dict (for *_fit.json)."""
    sf = getattr(fit, "nidp_scale_factor", None)

    def _sc(val):
        return artemis_stats.nidp_scaled_error(val, sf)

    def _sc_opt(val):
        return None if (val is None or sf is None) else artemis_stats.nidp_scaled_error(val, sf)

    mix_w = ([{"group": w["group"], "weight": float(w["weight"]),
               "weight_err": _sc(w["weight_err"]),
               "weight_err_grid": float(w["weight_err"])}
              for w in fit.mixture_weights]
             if fit.mixture_weights else None)
    return {
        "error_convention": "ifeffit_nidp_scaled",
        "delta_e0": fit.delta_e0,
        "delta_e0_err": _sc(fit.delta_e0_err),
        "delta_e0_err_nidp": _sc_opt(fit.delta_e0_err),
        "delta_e0_err_grid": fit.delta_e0_err,
        "r_factor": fit.r_factor, "n_independent": fit.n_independent,
        "n_variables": fit.n_variables, "overfit": fit.overfit,
        "optimizer_success": getattr(fit, "optimizer_success", None),
        "optimizer_status": getattr(fit, "optimizer_status", None),
        "optimizer_message": str(getattr(fit, "optimizer_message", "") or ""),
        "optimizer_nfev": getattr(fit, "optimizer_nfev", None),
        "nidp_scale_factor": sf,
        "rmin": fit.rmin, "rmax": fit.rmax,
        "kmin": fit.kmin, "kmax": fit.kmax, "s02": fit.s02,
        "kweights": list(fit.kweights or ()),
        "r_factors_by_kweight": (fit.r_factors_by_kweight or {}),
        "epsilon_r": fit.epsilon_r,
        "chi_square": fit.chi_square,
        "reduced_chi_square": fit.reduced_chi_square,
        "mixture_weights": mix_w,
        "parameter_names": fit.parameter_names,
        "correlation": ([[round(float(v), 5) for v in row]
                         for row in fit.correlation]
                        if fit.correlation is not None else None),
        "paths": [{"label": p.label,
                   "scatterer": str(getattr(p, "scatterer", "") or ""),
                   "reff": p.reff,
                   "N": p.degeneracy,
                   "N_err": _sc(p.n_err),
                   "N_err_nidp": _sc_opt(p.n_err),
                   "N_err_grid": p.n_err,
                   "R": p.r,
                   "R_err": _sc(p.delta_r_err),
                   "R_err_nidp": _sc_opt(p.delta_r_err),
                   "R_err_grid": p.delta_r_err,
                   "sigma2": p.sigma2,
                   "sigma2_err": _sc(p.sigma2_err),
                   "sigma2_err_nidp": _sc_opt(p.sigma2_err),
                   "sigma2_err_grid": p.sigma2_err,
                   "sigma2_at_bound": p.sigma2_at_bound}
                  for p in fit.paths],
    }


def _fit_outputs(fit_out, outdir: Path, stem: str) -> dict:
    """Write S7 fitting results to CSV and JSON files and return a summary dict for metadata."""
    mode = fit_out["mode"]
    qual = result_qualification.assess_fit_qualification(fit_out)
    meta = {k: v for k, v in fit_out.items() if k not in ("structure", "fit")}
    meta["qualification"] = qual
    meta["qualification_level"] = qual["level"]
    meta["cn_claim_allowed"] = qual["cn_claim_allowed"]
    meta["diagnostic_only"] = qual["diagnostic_only"]
    if mode == "l1_first_shell":
        l1 = fit_out["l1"]
        l1_n_err = (l1.get("N_err_nidp") if l1.get("N_err_nidp") is not None
                    else l1.get("N_err"))
        l1_s2_err = l1.get("sigma2_err")
        rows = [[l1.get("ligand", ""), l1.get("N"), l1_n_err,
                 l1.get("R"), l1.get("R_err"), l1.get("sigma2"),
                 "" if l1_s2_err is None else l1_s2_err,
                 l1.get("r0"), l1.get("delta_e0"), l1.get("rf"),
                 l1.get("n_independent"), l1.get("n_variables")]]
        scatterers = [l1.get("ligand", "")]
        if fit_out.get("fit") is not None:
            meta["fit"] = _serialize_fit_obj(fit_out["fit"])
    else:
        fit = fit_out["fit"]
        sf = getattr(fit, "nidp_scale_factor", None)
        rows = []
        scatterers = []
        for p in fit.paths:
            rows.append([p.label, p.degeneracy,
                         artemis_stats.nidp_scaled_error(p.n_err, sf),
                         p.r,
                         artemis_stats.nidp_scaled_error(p.delta_r_err, sf),
                         p.sigma2,
                         artemis_stats.nidp_scaled_error(p.sigma2_err, sf),
                         p.reff, fit.delta_e0,
                         fit.r_factor, fit.n_independent, fit.n_variables])
            scatterers.append(str(getattr(p, "scatterer", "") or ""))
        meta["fit"] = _serialize_fit_obj(fit)
    reason_txt = "; ".join(qual.get("reasons") or [])
    quantity_role = ("N_eff_not_CN" if mode == "motif_weights" else
                     ("formal_CN" if qual["cn_claim_allowed"]
                      else "diagnostic_not_CN"))
    for row, scatterer in zip(rows, scatterers):
        row.extend([
            scatterer, qual["level"], fit_out.get("cn_reliable"),
            fit_out.get("cn_status", ""), qual["diagnostic_only"],
            qual["cn_claim_allowed"], reason_txt, quantity_role,
            fit_out.get("weights_reliable"),
            qual["weights_claim_allowed"], qual["cn_applicable"],
        ])
    header = ["shell", "N", "N_err", "R_A", "R_err", "sigma2",
              "sigma2_err", "Reff_A", "delta_e0", "R_factor",
              "N_independent", "N_variables", "Scatterer",
              "qualification_level", "cn_reliable", "cn_status",
              "diagnostic_only", "cn_claim_allowed", "qualification_reason",
              "quantity_role", "weights_reliable", "weights_claim_allowed",
              "cn_applicable"]

    xafs_writer.safe_write_csv(
        outdir / f"{stem}_fit.csv", header,
        [["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)
          for v in row] for row in rows])
    xafs_io.write_json(outdir / f"{stem}_fit.json", meta)
    return meta


_ELEMENT_RE = re.compile(r"^[A-Za-z]{1,2}$")


def _normalize_element(value) -> str | None:
    """Normalize an element symbol and verify it exists in the absorber table; do not guess unknown symbols."""
    if not value:
        return None
    s = str(value).strip()
    if not _ELEMENT_RE.match(s):
        return None
    el = s[0].upper() + s[1:].lower()
    try:
        absorber_mod.get_absorber(el)
    except Exception:
        return None
    return el


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _project_rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(Path(path).resolve())


class _S02CalibrationSource(str):
    """String-compatible T5 source carrying evidence in the existing two-tuple."""

    def __new__(cls, source, evidence=None):
        obj = super().__new__(cls, source)
        obj.s02_evidence = evidence
        return obj


def load_t5_s02(element, root=None) -> tuple[float, str]:
    """Load S₀² from a standalone T5 calibration artifact and return a provenance string for formal tables.

        Accepts only ``status="calibrated"`` entries in ``data/s02_calibration/<element>/calibration.json``.
        Unpassed elements are explicitly rejected rather than silently falling back to the static
        table or a guessed value. Does not modify ``absorber.py`` (#60).
    """
    el = _normalize_element(element)
    if el is None:
        raise XAFSConfigError(
            "T5", f"Unknown absorber element {element!r}; cannot read T5 calibration artefact")
    root = Path(root) if root is not None else T5_CALIBRATION_DIR
    path = root / el / "calibration.json"
    if not path.is_file():
        raise XAFSConfigError(
            "T5", f"{el} has no T5 calibration artefact {_project_rel(path)}; "
                   f"run calibrate_t5.py first or supply --s02 explicitly")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise XAFSConfigError(
            "T5", f"Failed to read/parse {_project_rel(path)}: {exc}") from exc
    if str(payload.get("absorber", "")).capitalize() != el:
        raise XAFSConfigError(
            "T5", f"{_project_rel(path)} has absorber="
                   f"{payload.get('absorber')!r}, inconsistent with requested element {el!r}")
    status = payload.get("status")
    if status != "calibrated":
        reason = payload.get("reason") or "failed calibration gates"
        raise XAFSConfigError(
            "T5", f"{el} has T5 calibration status={status!r}; refusing automatic S0^2 injection: "
                   f"{reason}; supply --s02 explicitly or recalibrate")
    if payload.get("static_absorber_py_unchanged") is not True:
        raise XAFSConfigError(
            "T5", f"{_project_rel(path)} does not declare "
                   f"static_absorber_py_unchanged=True; refusing it as a T5 artefact")



    import calibrate_s02
    qualified, reasons = calibrate_s02.certificate_qualifies(payload)
    if not qualified:
        raise XAFSConfigError(
            "T5", f"{el} T5 certificate failed independent review against current calibration protocol; refusing to inject "
                   f"S0^2: " + "; ".join(reasons))
    try:
        s02 = float(payload.get("s02"))
    except (TypeError, ValueError) as exc:
        raise XAFSConfigError(
            "T5", f"{_project_rel(path)} has non-numeric s02={payload.get('s02')!r}") from exc
    if not (0.4 <= s02 <= 1.3):
        raise XAFSConfigError(
            "T5", f"{el} T5 s02={s02} is outside [0.4, 1.3]")
    calibration_sha = _sha256_file(path)
    source = (f"s02_calibration:{_project_rel(path)}"
              f"#sha256:{calibration_sha[:12]}")
    standard_sha = payload.get("standard_sha256")
    if standard_sha:
        source += f";standard_sha256:{str(standard_sha)[:12]}"
    return s02, _S02CalibrationSource(
        source, xafs_fit.make_s02_evidence(payload, certificate_file=path))


def _resolve_s02_for_paths(args, paths, absorber_hint=None):
    """Resolve S₀² in strict CLI precedence: explicit ``--s02`` > ``--chemical-state`` > ``--s02-from-t5`` > static table.

        Returns ``(s02, source)``; returns ``(None, None)`` when no override is supplied so
        ``xafs_fit`` uses the static table in ``absorber.py``.
    """
    _s02 = getattr(args, "s02", None)
    _s02_is_config = bool(getattr(args, "_s02_is_config", False))

    if _s02 is not None and not _s02_is_config:
        return float(_s02), "--s02 runtime override"
    state_spec = getattr(args, "chemical_state", None)
    if state_spec:
        hint = absorber_hint if absorber_hint is not None \
            else getattr(args, "absorber", None)
        if hint:
            element = _normalize_element(hint)
        else:
            element, _source = detect_absorber(
                paths[0], prj_group=getattr(args, "prj_group", None))
        if element is None:
            raise XAFSConfigError(
                "absorber", f"{xafs_io.scan_spec_label(paths[0])}: --chemical-state requested "
                             f"but absorber cannot be determined; supply --absorber explicitly")
        s02, source = absorber_mod.resolve_s02_spec(element, state_spec)
        if s02 is not None:
            return s02, source
    if not getattr(args, "s02_from_t5", False):

        if _s02 is not None and _s02_is_config:
            return float(_s02), "config:s02"
        return None, None
    hint = absorber_hint if absorber_hint is not None \
        else getattr(args, "absorber", None)
    if hint:


        element = _normalize_element(hint)
    else:
        element, _source = detect_absorber(
            paths[0], prj_group=getattr(args, "prj_group", None))
    if element is None:
        raise XAFSConfigError(
            "T5", f"{xafs_io.scan_spec_label(paths[0])}: --s02-from-t5 requested but absorber "
                   f"cannot be determined; supply --absorber explicitly")
    return load_t5_s02(element)


def detect_absorber(path, fallback: str | None = None, *,
                    prj_group: str | None = None) -> tuple[str | None, str]:
    """Automatically detect the absorbing element from XDI or plain-text headers.

        Precedence: XDI ``Element.symbol`` / plain-text ``Absorber:`` header >
        ``RawScan.meta['element']`` > CLI ``--absorber`` fallback.
        Returns ``(element, source)`` where ``source`` records provenance for reporting.
    """
    file_path, _spec_group = xafs_io.split_scan_spec(path)
    if file_path.suffix.lower() != ".prj":
        try:
            head = file_path.read_text(encoding="utf-8", errors="replace")[:8192]
        except OSError:
            head = ""
        patterns = [
            ("xdi_element", r"(?im)^\s*#\s*Element\.symbol\s*:\s*([A-Za-z]{1,2})\b"),
            ("xdi_element", r"(?im)^\s*#\s*Element\s*:\s*([A-Za-z]{1,2})\b"),
            ("header_absorber", r"(?im)^\s*#\s*Absorber\s*[:=]\s*([A-Za-z]{1,2})\b"),
        ]
        for source, pat in patterns:
            m = re.search(pat, head)
            if m:
                el = _normalize_element(m.group(1))
                if el:
                    return el, source
    try:
        scan = xafs_io.read_scan(path, prj_group=prj_group)
        sc_meta = scan.meta or {}
        el = _normalize_element(sc_meta.get("element") or sc_meta.get("absorber"))
        if el:
            return el, "scan_meta"
    except Exception:
        pass
    el = _normalize_element(fallback)
    if el:
        return el, "cli_fallback"
    return None, "not_found"


def _multi_row(element, path, res, outdir) -> dict:
    """Flatten a single-element PipelineResult into a multi-element summary row (no ranking or recommendation)."""
    structure = getattr(res, "structure", None) or {}
    fit = getattr(res, "fit", None) or {}
    qual = result_qualification.assess_fit_qualification(fit)
    ranked = structure.get("ranked") or []
    candidates = [{"id": r.get("id"), "score": r.get("score")}
                  for r in ranked[:3]]
    row = {
        "absorber": element,
        "file": str(path),
        "output_dir": str(outdir),
        "identify_status": structure.get("status"),
        "candidates": candidates,
        "fit_mode": fit.get("mode"),
        "fit_motif": fit.get("motif"),
        "cn_reliable": fit.get("cn_reliable"),
        "weights_reliable": fit.get("weights_reliable"),
        "cn_applicable": qual["cn_applicable"],
        "qualification_level": qual["level"],
        "cn_claim_allowed": qual["cn_claim_allowed"],
        "weights_claim_allowed": qual["weights_claim_allowed"],
        "diagnostic_only": qual["diagnostic_only"],
        "s02_source": fit.get("s02_source"),
        "s02": fit.get("s02"),
        "r_factor": None,
        "first_shell": None,
        "warnings": [],
        "xanes_cross_check": getattr(res, "xanes_cross_check", None),
        "status": "ok",
    }


    first = (xafs_fit._first_shell_cn(fit)
             if fit and qual["cn_applicable"] is not False else None)
    if first:
        row["first_shell"] = {
            "label": first.get("label"), "n_fit": first.get("n_fit"),
            "n0": first.get("n0"), "reff": first.get("reff"),
            "qualification_level": qual["level"],
            "claim_allowed": qual["cn_claim_allowed"],
            "diagnostic_only": qual["diagnostic_only"]}
    fit_obj = fit.get("fit") if isinstance(fit, dict) else None
    if fit_obj is not None:
        row["r_factor"] = getattr(fit_obj, "r_factor", None)
    for section in (structure, fit):
        if isinstance(section, dict) and section.get("warning"):
            row["warnings"].append(section["warning"])
    if row["xanes_cross_check"]:
        row["warnings"].extend(
            w["message"] for w in
            (row["xanes_cross_check"].get("warnings") or []))
    return row


def run_multi_element(files, outdir, *, fallback_absorber=None,
                      s02_map=None, run_one=None,
                      prj_group=None, verbose=True) -> dict:
    """T7: Detect the absorbing element per file, process each element independently, and emit a summary report.

        ``run_one(file, element, sub_outdir) -> PipelineResult`` is the injection point:
        production uses ``process_sample`` bound to CLI arguments, while regression tests
        inject a lightweight stub to avoid repeating FEFF runs.

        Results are presented side by side with no ``recommended``/``best_element`` field
        and no cross-element ranking; prioritizing elements in a multi-element sample is
        a scientific decision left to the user.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    s02_map = dict(s02_map or {})
    rows, errors = [], []
    seen = set()
    for f in files:
        element, source = detect_absorber(
            f, fallback_absorber, prj_group=prj_group)
        if element is None:
            errors.append({"file": str(f),
                          "error": "Cannot determine absorber: metadata missing and --absorber not supplied"})
            if verbose:
                print(f"  ERROR {xafs_io.scan_spec_label(f)}: cannot determine absorber")
            continue
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", xafs_io.scan_spec_stem(f))[:60]
        sub = outdir / f"{element}_{stem}"

        base, i = sub, 1
        while sub in seen:
            i += 1
            sub = Path(f"{base}_{i}")
        seen.add(sub)
        if verbose:
            print(f"[multi {len(rows) + len(errors) + 1}/{len(files)}] "
                  f"{element} <- {xafs_io.scan_spec_label(f)} ({source})")
        try:
            res = (run_one(f, element, sub) if run_one is not None
                   else process_sample([f], sub, absorber=element,
                                       s02=s02_map.get(element),
                                       prj_group=prj_group))
            row = _multi_row(element, f, res, sub)
            row["absorber_source"] = source
            row["s02_override"] = s02_map.get(element)
            rows.append(row)
        except Exception as exc:
            errors.append({"file": str(f), "absorber": element,
                           "error": f"{type(exc).__name__}: {exc}"})
            if verbose:
                print(f"  ERROR failed: {exc}")
    elements = sorted({r["absorber"] for r in rows})
    summary = {
        "mode": "multi_element",
        "n_files": len(files),
        "n_ok": len(rows),
        "n_failed": len(errors),
        "elements": elements,
        "recommended": None,
        "best_element": None,
        "recommendation_policy": (
            "none: No automatic Top-1 selection/recommendation; report elements side by side"),
        "s02_overrides": s02_map,
        "rows": rows,
        "errors": errors,
    }
    xafs_io.write_json(outdir / "multi_element_summary.json", summary)
    md = _multi_markdown(summary)
    xafs_writer.safe_write_text(outdir / "multi_element_summary.md", md,
                                encoding="utf-8")
    if verbose:
        print("-" * 66)
        print(f"Multi-element complete: success {len(rows)}/{len(files)}, "
              f"elements {', '.join(elements) if elements else '-'}")
        print(f"  → {outdir / 'multi_element_summary.json'}")
    return summary


def _multi_markdown(summary: dict) -> str:
    lines = [
        "# Multi-Element Joint Report (T7)",
        "",
        f"- Input files: {summary['n_files']}; succeeded: {summary['n_ok']}; "
        f"failed: {summary['n_failed']}",
        f"- Elements: {', '.join(summary['elements']) or '-'}",
        "- **No automatic Top-1 element or phase selection/recommendation**; results are reported side by side "
        "for the user to judge in the scientific context.",
        "",
        "| Element | File | ID status | Fit motif | First shell | N_fit | N0 | Rf | Qualification | Weights claimable | CN reliable | S0^2 source | Warnings |",
        "|------|------|----------|------------|--------|-------|----|----|----------|------------|---------|----------|------|",
    ]
    for r in summary["rows"]:
        fs = r.get("first_shell") or {}
        def fmt(v, nd=3):
            return "—" if v is None else f"{float(v):.{nd}f}"
        warns = "; ".join(r.get("warnings") or []) or "—"
        lines.append(
            f"| {r['absorber']} | {Path(r['file']).name} | "
            f"{r.get('identify_status') or '—'} | {r.get('fit_motif') or '—'} | "
            f"{fs.get('label') or '—'} | "
            f"{(fmt(fs.get('n_fit')) if fs.get('claim_allowed')
                else 'n/a (diagnostic)') if fs else '—'} | "
            f"{fmt(fs.get('n0'))} | {fmt(r.get('r_factor'), 4)} | "
            f"{r.get('qualification_level') or '—'} | "
            f"{r.get('weights_claim_allowed')} | "
            f"{r.get('cn_reliable')} | {r.get('s02_source') or '—'} | "
            f"{warns} |")
    if summary["errors"]:
        lines += ["", "## Failed files", ""]
        for e in summary["errors"]:
            lines.append(f"- `{e['file']}`: {e['error']}")
    lines += ["", "> Order follows input files and does not imply priority or recommendation." ]
    return "\n".join(lines) + "\n"


def bounded_kmax(requested: float, absorber: str | None, *,
                 verbose: bool = True) -> tuple[float, dict | None]:
    """Clamp ``--kmax`` to the absorber's physical/practical upper limit (P1.1).

        Using ``k = sqrt(0.2625(E−E0))``, L3-edge EXAFS is hard-truncated by the adjacent
        L2 edge (e.g., Ce: ΔE = 441 eV → k_max = 10.76 Å⁻¹). Previously ``--kmax`` defaulted
        to 12.0 Å⁻¹ while ignoring ``absorber.kmax_ceiling``. Placing this helper at the
        ``process_sample`` entry ensures consistent clamping across single-scan, batch, and
        multi-element runs.

        Returns ``(effective_kmax, clamp_record_or_None)``. Truncation is never silent:
        it is always printed and returned for ledger recording.
    """
    k = float(requested)
    if not absorber:
        return k, None
    try:
        cfg = absorber_mod.get_absorber(absorber)
        limit = absorber_mod.effective_kmax_limit(absorber)
        phys = absorber_mod.physical_kmax_limit(absorber)
    except absorber_mod.XAFSConfigError:

        return k, None
    if k <= limit:
        return k, None
    info = {"requested_kmax": k, "applied_kmax": float(limit),
            "static_ceiling": float(cfg.kmax_ceiling),
            "physical_limit": (None if phys is None else float(phys)),
            "absorber": str(cfg.symbol), "edge": str(cfg.edge)}
    if verbose:
        reason = (f"{cfg.edge}->{cfg.next_edge[0]} physical edge limit "
                  f"k={phys:.2f} Å⁻¹" if phys is not None else
                  "static kmax_ceiling (data-quality limit)")
        print(f"[P1.1] --kmax {k:.2f} → {limit:.2f} Å⁻¹ "
              f"({cfg.symbol} {reason}); excess range would include the next edge step "
              "in chi(k), so k_max was clipped automatically")
    return float(limit), info


def process_sample(paths, outdir, align: bool = False,
                   ref_foil: str | Path | None = None,
                   absorber: str | None = None,
                   edge_energy: float | None = None,
                   e0_method: str = "derivative", manual_e0: float | None = None,
                   rbkg: float | None = None, kmin: float = 3.0, kmax: float = 12.0,
                   kweight: int = 2, post_window=(150, 600),
                   wt_sigma: float = 1.5,
                   allow_unusual_coordination: bool = False,
                   strict: bool = True,
                   identify: bool = False,
                   fit: bool = False, fit_motif: str | None = None,
                   fit_rmin: float | None = None, fit_rmax: float | None = None,
                   allow_ambiguous: bool = False,
                   l1_ligand: str = "O", l1_geometry: str = "oct",
                   fit_weights: bool = False,
                   fit_kweights: tuple | None = None,
                   include_ms: bool = False,
                   despike: bool = False,
                   deglitch: list[tuple[float, float]] | None = None,
                   deadtime: bool = False,
                   reject_outlier_scans: bool = False,
                   lcf_standards: list[str] | None = None,
                   vary_c3: bool | list | None = None,
                   vary_c4: bool | list | None = None,
                   isotropic_deltar: bool = False,
                   shared_sigma2: str | list | None = None,
                   mback: bool = False,
                   chi_std=None, chi_std_k=None,
                   clamp_lo: float | None = None,
                   clamp_hi: float | None = None,
                   fit_space: str = "r",
                   bvs_restraint: dict | None = None,
                   catalytic_model=None,
                   hetero_cocupancy: bool = False,
                   constraints=None,
                   s02: float | None = None,
                   s02_source: str | None = None,
                   phase_correct: bool = False,
                   chi2_contour: bool = False,
                   self_absorption_formula: str | None = None,
                   self_absorption_thickness: float | None = None,
                   self_absorption_density: float | None = None,
                   self_absorption_angles: tuple = (45.0, 45.0),
                   self_absorption_line: str | None = None,
                   verbose: bool = True,
                   formal_cn: bool = False,
                   legacy_auto_fit: bool = False,
                   xanes_cross_check: bool = False,

          phase_cif: list[str] | None = None,
          phase_id: str | None = None,
          phase_spec: str | None = None,
          phase_index_path: str | Path | None = None,
          phase_pack_path: str | Path | None = None,
          absorber_site: str | None = None,
          offline: bool = False,
          provenance=None,
          print_gates: bool = False,
          print_params: bool = False,
          plot: str = "none",
          plot_formats: tuple[str, ...] = ("png",),
          plot_dpi: int = 300,
          s02_evidence: dict | None = None,
          prj_group: str | None = None,
          apply_eshift: bool = False):
    """Execute S1-S6 and write outputs, returning a PipelineResult.

        Rbkg is determined automatically by ``optimize_rbkg`` unless explicitly provided.
        When ``plot`` is in ``('structure', 'full', 'paper')``, exports core catalyst
        structure-dissection figures and ``summary.csv``. When ``identify=True``, invokes
        S6.5 structure identification through ``xafs_fit`` (the sole trigger into fitting).
    """
    if s02_evidence is None:
        s02_evidence = getattr(s02_source, "s02_evidence", None)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _artifact_baseline = xafs_provenance.snapshot_artifacts(outdir)


    kmax, kmax_clamp = bounded_kmax(kmax, absorber, verbose=verbose)

    result = xafs_pipeline.process_sample(
        paths, align=align, ref_foil=ref_foil, absorber=absorber, edge_energy=edge_energy,
        e0_method=e0_method, manual_e0=manual_e0, rbkg=rbkg,
        kmin=kmin, kmax=kmax, kweight=kweight,
        post_window=post_window, wt_sigma=wt_sigma, strict=strict,
        despike=despike, deglitch=deglitch, deadtime=deadtime,
        reject_outlier_scans=reject_outlier_scans,
        mback=mback, chi_std=chi_std, chi_std_k=chi_std_k,
        clamp_lo=clamp_lo, clamp_hi=clamp_hi,
        self_absorption_formula=self_absorption_formula,
        self_absorption_thickness=self_absorption_thickness,
        self_absorption_density=self_absorption_density,
        self_absorption_angles=self_absorption_angles,
        self_absorption_line=self_absorption_line,
        prj_group=prj_group, apply_eshift=apply_eshift,
        verbose=verbose)
    result.outdir = outdir
    result.stem = xafs_io.scan_spec_stem(paths[0])

    result.data_sha256 = cn_table.data_sha256(paths)

    eff_absorber = absorber or getattr(result, "absorber_symbol", None)
    if not eff_absorber and paths:
        eff_absorber, _ = detect_absorber(paths[0], prj_group=prj_group)



    if lcf_standards:
        std_norms = {}
        for std_path in lcf_standards:
            std_norm = xafs_pipeline.process_xanes_scan(
                [std_path], absorber=eff_absorber,
                edge_energy=(edge_energy or float(result.norm.e0)),
                e0_method=e0_method, post_window=post_window,
                mback=mback, despike=despike, deadtime=deadtime,
                apply_eshift=apply_eshift)
            lbl = xafs_io.scan_spec_label(std_path)
            if lbl in std_norms:
                idx = 2
                while f"{lbl}_{idx}" in std_norms:
                    idx += 1
                lbl = f"{lbl}_{idx}"
            std_norms[lbl] = std_norm
        lcf_res = xafs_lcf.lcf_from_scans(
            result.norm, std_norms, mode="xanes",
            energy_scale="absolute")
        result.lcf = lcf_res
        xafs_io.write_json(outdir / f"{result.stem}_lcf.json",
                           xafs_lcf.lcf_summary(lcf_res))
        if verbose:
            lcf_q = result_qualification.assess_lcf_qualification(lcf_res)
            if lcf_q["reliable"]:
                w = ", ".join(f"{k}={v:.3f}" for k, v in
                              lcf_res["weights"].items())
                lcf_txt = f"{w}   Rf={lcf_res['r_factor']:.2e}"
            else:
                lcf_txt = (f"diagnostic only / quantitative claim rejected ({lcf_q['status']}): "
                           + str(lcf_q.get("reject_reason") or ""))
            print(f"  [B2-2] XANES LCF: {lcf_txt}")
            if lcf_res.get("alignment_warning"):
                print(f"  ⚠ [B2-2] {lcf_res['alignment_warning']}")

    # P1b phase resolution: parse --phase-* into StructureModel (formal CN strict track)
    structure_model = None
    structure_models: list = []
    gate_result = None
    gate_results: list = []
    if formal_cn and (phase_cif or phase_id or phase_spec or phase_index_path):
        if not eff_absorber:
            raise XAFSConfigError(
                "FIT", "--formal-cn + --phase-* requires --absorber to specify absorber element")
        absorber = eff_absorber
        result.absorber_symbol = eff_absorber
        resolution = phase_resolver.resolve_phase(
            eff_absorber,
            phase_cif=phase_cif,
            phase_id=phase_id,
            phase_spec=phase_spec,
            phase_index_path=phase_index_path,
            phase_pack_path=phase_pack_path,
            absorber_site=absorber_site,
            offline=offline)
        if resolution.status == "ambiguous":
            raise XAFSConfigError(
                "FIT", f"Phase ambiguous: {resolution.reason}; "
                f"please use --phase-id to specify precisely or --absorber-site to disambiguate")
        if resolution.status == "offline_miss":
            raise XAFSConfigError(
                "FIT", f"Phase offline miss: {resolution.reason}; does not fall back to motif")
        structure_model = resolution.structure_model
        if structure_model is None:
            raise XAFSConfigError(
                "FIT", f"Phase resolution did not produce a usable structure model: {resolution.reason}")
        site_models = list(getattr(resolution, "site_models", []) or [])
        multi_site = len(site_models) > 1
        if multi_site:
            structure_models = site_models
            structure_model = site_models[0]
        if verbose:
            sel = resolution.selected
            print(f"  [P1b] phase resolved: {sel.source}:{sel.id} "
                  f"sha256={sel.cif_sha256[:12]}... site={resolution.absorber_site}")

        # P2a CIF gate: validate the resolved CIF and compute N0 shell grouping
        # (Rayleigh). The gate result carries n0_shells needed for P3 conditional CN.
        gate_kwargs = dict(
            kmin=kmin, kmax=kmax, rmax=6.0,
            allow_computed=False,
            allow_unusual_coordination=allow_unusual_coordination,
            is_computed=not resolution.selected.experimental)
        if multi_site:


            gate_results = cif_gate.gate_cif_all_sites(
                resolution.selected.cif_path, eff_absorber, **gate_kwargs)
            failed = [g for g in gate_results if not g.ok]
            if failed:
                labels = ", ".join(
                    f"{g.absorber_site or '?'}({g.code})" for g in failed)
                raise XAFSConfigError(
                    "FIT", f"CIF gate rejected multi-site: {labels} — "
                           f"{failed[0].reason}")
            gate_result = gate_results[0]
            for m, g in zip(structure_models, gate_results):
                m.occupancy_policy = g.occupancy_source
                m.n0_shells = list(g.n0_shells)
                m.warnings = list(g.warnings)
        else:
            gate_result = cif_gate.gate_cif(
                resolution.selected.cif_path, eff_absorber,
                absorber_site=resolution.absorber_site,
                **gate_kwargs)
            if not gate_result.ok:
                raise XAFSConfigError(
                    "FIT", f"CIF gate rejected: {gate_result.code} — {gate_result.reason}")
            if structure_model is not None:
                structure_model.occupancy_policy = gate_result.occupancy_source
                structure_model.n0_shells = list(gate_result.n0_shells)
                structure_model.warnings = list(gate_result.warnings)
        if verbose:
            if multi_site:
                weights = ", ".join(
                    f"{g.absorber_site}={g.site_weight:.3f}"
                    for g in gate_results)
                print(f"  [P2a] CIF gate passed for {len(gate_results)} sites: "
                      f"{weights}")
            else:
                print(f"  [P2a] CIF gate passed: occ_src={gate_result.occupancy_source}, "
                      f"first_shell_cn={gate_result.first_shell_cn}, "
                      f"n0_shells={len(gate_result.n0_shells)}")

    # S6.5/S7 only triggered via the fitting chain (entry -> xafs_fit -> structure_id, linear no cycle)
    multi_site_formal = bool(formal_cn and len(structure_models) > 1)
    if identify or fit or xanes_cross_check:
        xafs_fit.run(
            result, identify=identify or fit, fit=fit,
            absorber_symbol=absorber, fit_motif=fit_motif,
            fit_rmin=fit_rmin, fit_rmax=fit_rmax,
            allow_ambiguous=allow_ambiguous,
            l1_ligand=l1_ligand, l1_geometry=l1_geometry,
            fit_weights=fit_weights,
            shared_sigma2=shared_sigma2, kweights=fit_kweights,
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


            formal_cn=formal_cn and not multi_site_formal,
            structure_model=structure_model,
            gate_result=gate_result,
            xanes_cross_check=xanes_cross_check)



        if multi_site_formal and result.fit is not None:

            _fit_out = result.fit or {}
            _main_cn_rel = _fit_out.get("cn_reliable")
            if _main_cn_rel is False:
                _base_reject = xafs_fit.MULTI_SITE_BASE_UNRELIABLE
            elif _main_cn_rel is None:
                _base_reject = ("Main fit did not provide cn_reliable; conservatively "
                                "refusing multi-site CN claim")
            elif (bool(_fit_out.get("degraded"))
                  or (_fit_out.get("qualification") or {}).get(
                      "fit_health", {}).get("ok") is False):
                _base_reject = ("Main fit was downgraded or failed fit health; refusing multi-site CN claim")
            else:
                _base_reject = None
            _base_unreliable = _base_reject is not None
            multi = xafs_fit.run_multi_site_formal_cn(
                result,
                site_models=structure_models,
                gate_results=gate_results,
                s02=s02,
                s02_source=s02_source,
                s02_evidence=s02_evidence,
                data_sha256=result.data_sha256,
                site_cn_reliability=(
                    [False] * len(structure_models)
                    if _base_unreliable else [True] * len(structure_models)),
                cn_systematics=(_fit_out.get("cn_systematics")
                                if isinstance(_fit_out, dict) else None),
                fit_protocol=(_fit_out.get("fit_protocol")
                              if isinstance(_fit_out, dict) else None),
                verbose=verbose)
            if _base_unreliable:
                xafs_fit.downgrade_multi_site_cn(multi, reason=_base_reject)
            result.fit["formal_cn"] = multi
            result.fit["cn_status"] = multi.get("status", "multi_site_failed")
            result_qualification.finalize_fit_qualification(result.fit)


    stem, norm, chi_k, ft, wave_map = (result.stem, result.norm, result.chi_k,
                                       result.ft, result.wt)
    best, r1, r_wt = result.rbkg, result.r1, result.r_wt
    xafs_io.write_columns(
        outdir / f"{stem}_mu.dat",
        f"# {stem}   E0={norm.e0:.2f} eV   edge_step={norm.edge_step:.4f}",
        [norm.energy, norm.mu, norm.mu_norm]
        + ([result.merged.sigma_mu] if result.merged.sigma_mu is not None else []),
        ["E(eV)", "mu", "mu_norm"]
        + (["sigma_mu"] if result.merged.sigma_mu is not None else []))
    xafs_io.write_columns(
        outdir / f"{stem}_chi.dat",
        f"# Rbkg={best['rbkg']:.2f} A   kmin/kmax={kmin}/{kmax}   kweight={kweight}",
        [chi_k.k, chi_k.chi, chi_k.k ** kweight * chi_k.chi],
        ["k(A^-1)", "chi", f"k{kweight}chi"])
    xafs_io.write_columns(
        outdir / f"{stem}_ft.dat",
        f"# R(A)  FT kmin={kmin} kmax={kmax}",
        [ft.r, ft.real, ft.imag, ft.magnitude],
        ["R(A)", "Re", "Im", "|chi(R)|"])

    if getattr(result, "chi_q", None) is not None:
        bft = result.chi_q
        xafs_writer.safe_write_csv(
            outdir / f"{stem}_chiq.csv",
            ["q_inv_A", "chiq_re", "chiq_im", "chiq_mag"],
            [[f"{float(qv):.6g}", f"{float(rev):.6g}",
              f"{float(imv):.6g}", f"{float(magv):.6g}"]
             for qv, rev, imv, magv in zip(
                 bft.q, bft.real, bft.imag, bft.magnitude)],
            encoding="utf-8")
    wt_lines = [f"# CWT sigma={wave_map.sigma}  row=k, col=R\n",
                "# k \\ R  " + "  ".join(f"{v:.2f}" for v in wave_map.r) + "\n"]
    for i, kc in enumerate(wave_map.k_centers):
        wt_lines.append(
            f"{kc:.2f}  "
            + "  ".join(f"{v:.4f}" for v in wave_map.magnitude[i]) + "\n")
    xafs_writer.safe_write_text(outdir / f"{stem}_wt.dat", "".join(wt_lines),
                                encoding="utf-8")
    source_meta = dict(result.merged.meta or {})
    if getattr(result, "data_sha256", None):
        source_meta.setdefault("data_sha256", result.data_sha256)
    meta = {
        "source": source_meta,
        "absorber": result.absorber_symbol,
        "e0": result.e0,
        "normalization": {
            "edge_step": norm.edge_step, "plateau": norm.plateau,
            "plateau_ok": bool(0.85 <= norm.plateau <= 1.15),
            "strict": bool(strict)},
        "rbkg": {"selected": best["rbkg"], "confidence": best.get("confidence"),
                 "table": result.rbkg_table},
        "ft": {"kmin": kmin, "kmax": kmax, "kweight": kweight,
               "r_first_peak": r1},
        "wt": {"sigma": wave_map.sigma, "r_first_peak": r_wt,
               "k_at_peak": result.k_wt},
        "self_absorption": result.self_absorption,
    }

    if kmax_clamp is not None:
        meta["ft"]["kmax_clamp"] = kmax_clamp
    if result.structure:
        meta["structure_id"] = {
            "status": result.structure.get("status"),
            "confidence": result.structure.get("confidence"),

            "ranked": result.structure["ranked"],
            "top3": result.structure["ranked"][:3],
            "indistinguishable": result.structure["indistinguishable"],
            "uncovered_peaks": result.structure["uncovered_peaks"],
            "coverage_ok": result.structure.get("coverage_ok"),
        }
        if result.structure.get("warning"):
            meta["structure_id"]["warning"] = result.structure["warning"]
        if result.structure.get("l1_first_shell"):
            meta["structure_id"]["l1_first_shell"] = \
                result.structure["l1_first_shell"]
        if result.structure.get("l1_error"):
            meta["structure_id"]["l1_error"] = result.structure["l1_error"]

        xafs_io.write_json(
            outdir / f"{stem}_structure_id.json", meta["structure_id"])
    if result.fit:
        if formal_cn:
            formal = result.fit.get("formal_cn") or {}
            if legacy_auto_fit:
                formal["status"] = "legacy_unverified"
                formal["reject_reason"] = formal.get("reject_reason") or "legacy_auto_fit: legacy automatic fit is not eligible for the formal table"
                formal["legacy_auto_fit"] = True
            result.fit["formal_cn"] = formal
            result.fit["cn_status"] = formal.get("status", "no_cif")
            result_qualification.finalize_fit_qualification(result.fit)
        meta["fit"] = _fit_outputs(result.fit, outdir, stem)
        meta["qualification"] = result.fit.get("qualification")
        if formal_cn:
            formal = result.fit.get("formal_cn") or {}
            rows = list(formal.get("rows") or [])
            model = formal.get("model") or {}
            if not rows:
                reason = formal.get("reject_reason") or "No formal CN was generated"
                rows = [cn_table.refusal_row(
                    formal.get("status", "no_cif"), reason,
                    phase_id=model.get("model_id", ""),
                    model_level=model.get("model_level", ""),
                    source_type=model.get("source_type", ""),
                    source_ref=model.get("source_ref", ""),
                    source_cif_sha256=model.get("source_cif_sha256", ""),
                    absorber_site=model.get("absorber_site", ""),
                    s02=result.fit.get("s02", ""),
                    s02_source=result.fit.get("s02_source", s02_source),
                    s02_calibrated=result.fit.get("s02_calibrated", False),
                    kmin=kmin, kmax=kmax, kweight=kweight,
                    rmin=result.fit.get("rmin", ""),
                    rmax=result.fit.get("rmax", ""),
                )]
            cn_table.write_cn_table(outdir / "cn_table.csv", rows)
            meta["formal_cn"] = formal

        fit_obj = result.fit.get("fit")
        if fit_obj is not None:
            rdf_tab = xafs_fit.rdf_table(fit_obj)
            if rdf_tab["rows"]:
                xafs_fit.write_rdf_csv(outdir / f"{stem}_rdf.csv", rdf_tab)
                meta["rdf"] = rdf_tab["summary"]
    if result.xanes_cross_check:
        meta["xanes_cross_check"] = result.xanes_cross_check
    if getattr(result, "lcf", None):
        meta["lcf"] = xafs_lcf.lcf_summary(result.lcf)


    if provenance is not None:
        formal_block = ((result.fit or {}).get("formal_cn")
                        if formal_cn else None)
        fit_qual = result_qualification.assess_fit_qualification(result.fit)
        overrides = {
            "absorber": eff_absorber or result.absorber_symbol,
            "e0": getattr(norm, "e0", None),
            "rbkg": best["rbkg"],
            "rbkg_confidence": best.get("confidence"),
            "rbkg_manual": bool(rbkg is not None),
            "post_window": list(post_window),
            "s02": (result.fit or {}).get("s02", s02),
            "s02_source": (result.fit or {}).get("s02_source", s02_source),
            "formal_cn": bool(formal_cn),
            "identify": bool(identify),
            "fit": bool(fit),
            "resolved_phase_id": (structure_model.model_id
                                  if structure_model is not None else None),
            "resolved_phase_source": (structure_model.source_type
                                      if structure_model is not None else None),
            "resolved_absorber_site": (structure_model.absorber_site
                                       if structure_model is not None else None),
            "model_level": (structure_model.model_level
                            if structure_model is not None else None),
            "fit_mode": (result.fit or {}).get("mode"),
            "cn_status": (result.fit or {}).get("cn_status"),
            "cn_reliable": (result.fit or {}).get("cn_reliable"),
            "qualification_level": fit_qual["level"],
            "cn_claim_allowed": fit_qual["cn_claim_allowed"],
        }
        source_overrides = {
            "e0": "cli" if manual_e0 is not None else "auto",
            "rbkg": "cli" if rbkg is not None else "auto",
        }
        _prov_absorber = eff_absorber or result.absorber_symbol
        if s02_source and _prov_absorber:
            from dataclasses import replace
            source_absorber = absorber_mod.get_absorber(_prov_absorber)
            if s02 is not None:
                source_absorber = replace(source_absorber, s02=s02)
            source_overrides["s02"] = (
                "calibrated" if xafs_fit._s02_calibrated_flag(
                    source_absorber, s02_source, s02_evidence) else "runtime_override")
        elif s02_source:
            source_overrides["s02"] = "runtime_override"
        _merge_info = getattr(result, "merge_info", None) or {}
        decision_context = {
            "n_scans": len(result.scans) if result.scans else None,
            "n_rejected_scans": len(_merge_info.get("rejected_indices") or []),
            "align": bool(align),
            "absorber": eff_absorber or result.absorber_symbol,
            "e0_method": e0_method,
            "e0": getattr(norm, "e0", None),
            "edge_energy": edge_energy,
            "plateau": getattr(norm, "plateau", None),
            "strict": bool(strict),
            "post_window": list(post_window),
            "rbkg": best["rbkg"],
            "rbkg_confidence": best.get("confidence"),
            "rbkg_manual": bool(rbkg is not None),
            "kmin": kmin, "kmax": kmax, "kweight": kweight,
            "r_first_peak": r1,
            "wt_sigma": wave_map.sigma,
            "r_wt_peak": r_wt,
            "k_wt_peak": result.k_wt,
            "structure_status": (result.structure or {}).get("status"),
            "structure_top1": (((result.structure or {}).get("ranked")
                                or [{}])[0].get("id")),
            "structure_margin": (((result.structure or {}).get("confidence")
                                  or {}).get("margin")),
            "structure_coverage_ok": (result.structure or {}).get("coverage_ok"),
            "phase_id": (structure_model.model_id
                         if structure_model is not None else phase_id),
            "phase_source": (structure_model.source_type
                             if structure_model is not None else None),
            "model_level": (structure_model.model_level
                            if structure_model is not None else None),
            "absorber_site": (structure_model.absorber_site
                              if structure_model is not None else absorber_site),
            "catalytic_model": catalytic_model,
            "fit_mode": (result.fit or {}).get("mode"),
            "fit_motif": fit_motif,
            "fit_rmin": (result.fit or {}).get("rmin", fit_rmin),
            "fit_rmax": (result.fit or {}).get("rmax", fit_rmax),
            "s02": (result.fit or {}).get("s02", s02),
            "s02_source": (result.fit or {}).get("s02_source", s02_source),
            "cn_reliable": (result.fit or {}).get("cn_reliable"),
            "cn_status": (result.fit or {}).get("cn_status"),
            "qualification_level": fit_qual["level"],
            "cn_claim_allowed": fit_qual["cn_claim_allowed"],
            "fit_flags": (result.fit or {}).get("flags"),
            "formal_status": (formal_block or {}).get("status"),
            "formal_reject_reason": (formal_block or {}).get("reject_reason"),
            "n_ratio": (((result.fit or {}).get("conditional_cn")
                         or {}).get("n_ratio")),
            "xanes_cross_check_warnings": (
                len((result.xanes_cross_check or {}).get("warnings") or [])
                if result.xanes_cross_check else None),
        }
        block = xafs_provenance.build_output_meta(
            provenance,
            norm=norm, strict=strict,
            self_absorption=((result.fit or {}).get("self_absorption")
                             or result.self_absorption),
            structure=result.structure,
            gate_result=gate_result, gate_results=gate_results,
            fit_out=result.fit, formal_block=formal_block,
            xanes_cross_check=result.xanes_cross_check,
            overrides=overrides, source_overrides=source_overrides,
            decision_context=decision_context)
        meta.update(block)
        if print_params and verbose:
            print(xafs_provenance.format_params(block["params"]))
        if print_gates and verbose:
            print(xafs_provenance.format_gates(block["gates"]))



    xafs_io.write_json(outdir / f"{stem}_meta.json", meta)


    plot_mode = str(plot or "none").strip().lower()
    if plot_mode != "none":
        try:
            suite = xafs_plots.render_plot_suite(
                result, result.fit, outdir, stem,
                mode=plot_mode,
                formats=tuple(plot_formats),
                dpi=int(plot_dpi),
                chi2_contour=bool(chi2_contour),
                phase_correct_export=bool(phase_correct),
                verbose=verbose)
            if verbose:
                for p in suite.get("images") or []:
                    print(f"  → {p}")
                for p in suite.get("tables") or []:
                    print(f"  → {p}")
        except Exception as exc:
            meta["plot_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING plot generation failed: {exc}", file=sys.stderr)
    elif phase_correct or chi2_contour:
        payload = result.fit
        if payload is None and result.structure:
            payload = {"l1": result.structure.get("l1_first_shell"),
                       "absorber": result.absorber_symbol}
        if phase_correct:
            pc = xafs_plot_special.write_phase_corrected_diagnostics(
                result, payload, outdir, stem=result.stem)
            if verbose:
                print(f"  Phase correction: R_raw={pc['r_peak_raw']:.3f} -> "
                      f"R_true={pc['r_peak_corrected']:.3f} Å "
                      f"(fitted R={pc['r_fit']:.3f})")
        if chi2_contour:
            cc = xafs_plot_special.write_chi2_contour_diagnostics(
                result, payload, outdir, stem=result.stem)
            if verbose and cc is not None:
                print(f"  chi-square contour: min_chi2={cc['min_chi2']:.3f} "
                      f"→ {cc['png']}")




    meta["run_manifest"] = xafs_provenance.build_run_manifest(
        outdir, _artifact_baseline, meta_name=f"{stem}_meta.json")
    xafs_writer.safe_write_json(outdir / f"{stem}_meta.json", meta,
                                default=xafs_writer.json_default, protect=False)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Automated XAFS processing: mu(E) -> normalization -> chi(k) -> |chi(R)| -> wavelet")
    parser.add_argument("files", nargs="*", help="Raw data files (multiple scans allowed)")
    parser.add_argument("-o", "--outdir", default="./xafs_out", help="Output directory")
    parser.add_argument("--align", action="store_true", help="Align energy using the reference channel")
    parser.add_argument("--ref-foil", default=None,
                        help="Rigidly calibrate energy with a separately measured reference foil (supports .prj::Group)"
                             "(mutually exclusive with --align; does not remove per-scan monochromator drift)")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Whether to stop when the post-edge plateau is outside 0.85-1.15 (default: stop; "
                             "--no-strict downgrades to a warning for known thick samples/standards)")
    parser.add_argument("--plot", default="none",
                        choices=["none", "structure", "full", "paper"],
                        help="Unified structure-diagnostic plot mode: none=numeric/tables only (default); "
                             "structure=main structure figure + shell dissection + summary.csv; "
                             "full=adds candidate comparison and diagnostics; paper=publication figure")
    parser.add_argument("--plot-formats", default="png",
                        help="Comma-separated plot formats (default png; png,pdf supported)")
    parser.add_argument("--plot-dpi", type=int, default=300,
                        help="Image resolution in DPI (default 300)")
    parser.add_argument("--phase-correct", action="store_true",
                        help="B14-2 phase-corrected true-distance FT/WT diagnostic"
                             "(off by default; requires --identify or --fit)")
    parser.add_argument("--chi2-contour", action="store_true",
                        help="B14-2 first-shell (N, sigma^2) 2D chi-square confidence ellipse"
                             "(off by default; requires --fit)")
    parser.add_argument("--identify", action="store_true",
                        help="Run S6.5 structure identification (motif-library fingerprint matching)")
    parser.add_argument("--fit", action="store_true",
                        help="Run S7 fitting: multi-shell CN when confident, "
                             "L1 first shell when partial/ambiguous/no_match; "
                             "requires --absorber and a calibrated S0^2")
    parser.add_argument("--formal-cn", action="store_true",
                        help="P0a formal-CN track: write a rejection row to "
                             "cn_table.csv when no qualified source exists; diagnostic fit still runs (requires --fit)")
    parser.add_argument("--xanes-cross-check", action="store_true",
                        help="T8 joint XANES-EXAFS soft check: warn on white-line/edge-step/normalization "
                             "anomalies; warnings only, without changing cn_reliable/formal CN "
                             "(usable with --identify/--fit)")
    parser.add_argument("--legacy-auto-fit", action="store_true",
                        help="P4 legacy automatic fit: mark legacy_unverified and exclude from the formal CN table")
    parser.add_argument("--phase-cif", action="append", default=None,
                        help="P1b user-supplied real CIF path (repeatable, highest priority); "
                             "must parse with gemmi and must not be a generated CIF")
    parser.add_argument("--phase-id", default=None,
                        help="P1b exact database ID SOURCE:ID, for example COD:1100108; "
                             "local cache/phase pack first; fetcher allowed only on a miss when online")
    parser.add_argument("--phase", default=None,
                        help="P1b phase SPEC string, for example name=fcc Fe;formula=Fe;"
                             "spacegroup=Im-3m;cell=a=2.868,b=2.868,c=2.868,"
                             "alpha=90,beta=90,gamma=90; parsed only with split(';')/split('=',1), never eval/exec")
    parser.add_argument("--phase-index", default=None,
                        help="P1b local phase_index.json path (default _structure_lib/phase_index.json)")
    parser.add_argument("--phase-pack", default=None,
                        help="P1b phase-pack root (default _structure_lib/_phase_pack)")
    parser.add_argument("--absorber-site", default=None,
                        help="P1b absorber-site label, for example Fe1 or frac:(0,0,0); "
                             "multi-site phases are rejected when unspecified (absorber_site_ambiguous); "
                             "pass 'all' to run formal CN for every inequivalent absorber site "
                             "and emit a stoichiometry-weighted summary (P5-D)")
    parser.add_argument("--offline", action="store_true",
                        help="P1b offline mode: no network fetcher; a miss reports offline_miss and never falls back to a motif")
    parser.add_argument("--fit-motif", default=None,
                        help="Force S7 with the specified motif (skip identification ambiguity)")
    parser.add_argument("--catalytic-model", default=None,
                        help="B13-1 explicit catalytic-site model: 'sac:N4@2.00,axial=O@2.10,"
                             "C@2.90' or 'dac:Co@2.50,N4@2.00', or a JSON dictionary; "
                             "bypasses library search and runs S7 directly (requires --fit)")
    parser.add_argument("--s02", type=float, default=None,
                        help="B18-2 runtime S0^2 override (0.4-1.3): unlocks S6.5/S7 for elements "
                             "not calibrated in absorber.py (Au/Mo/Cr/Zn etc.) "
                             "without modifying the static calibration table")
    parser.add_argument("--s02-from-t5", action="store_true",
                        help="Read the independent T5 value from data/s02_calibration/<element>/calibration.json "
                             "only status=calibrated elements are accepted; failed elements are rejected; "
                             "explicit --s02/--multi-element-s02 takes precedence; "
                             "the static table is unchanged")
    parser.add_argument("--chemical-state", default=None,
                        help="Chemical-state S0^2 selector: 'metal' or 'Fe=metal'; "
                             "currently only metallic Fe has cross-calibration 0.6566 (default production value "
                             "remains 0.803); precedence: --s02/--multi-element-s02 "
                             "> --chemical-state > --s02-from-t5 > static table")
    parser.add_argument("--hetero-cocupancy", action="store_true",
                        help="B13-2 heteronuclear shared-occupancy refinement: split sites with "
                             "occ<1 in motif.cif_file into element-specific paths sharing Delta R/sigma^2 "
                             "(requires --fit and a CIF motif with occupancies)")
    parser.add_argument("--constraints", default=None,
                        help="B14-1 stoichiometric/geometric constraints: 'N(Fe-O)+N(Fe-Cl)=6.0', "
                             "'N(Fe-Cl)=1.5*N(Fe-O)', 'dR(Fe-Cl)=dR(Fe-O)+0.02', "
                             "'dR(Fe-Cl)=1.5*dR(Fe-O)' (proportional distance constraint), or an equivalent "
                             "JSON list of dictionaries; constrained N/Delta R are no longer free variables")
    parser.add_argument("--fit-rmin", type=float, default=None,
                        help="S7 lower R bound (automatic by path by default)")
    parser.add_argument("--fit-rmax", type=float, default=None,
                        help="S7 upper R bound (automatic by path by default)")
    parser.add_argument("--allow-ambiguous", action="store_true",
                        help="Fit Top-1 even when identification is ambiguous/partial "
                             "(default uses L1 only)")
    parser.add_argument("--fit-weights", action="store_true",
                        help="Mixture multi-site model: free component weights for phase-fraction fitting "
                             "(N becomes effective degeneracy N_crystal*w, not CN)")
    parser.add_argument("--l1-ligand", default="O",
                        help="L1 fallback first-shell ligand (default O, oxide-only; "
                             "specify S/N/C explicitly for sulfides/nitrides/M-N-C, "
                             "otherwise first-shell phase, R0, and CN are systematically biased)")
    parser.add_argument("--l1-geometry", default="oct", choices=["oct", "tet"],
                        help="L1 fallback first-shell geometry (default oct; do not use for square-planar "
                             "or M-N4 non-octahedral systems without explicit verification)")
    parser.add_argument("--absorber", default=None,
                        help="Absorber symbol (Fe/Co/Pt etc.); required for S6.5 identification and S0^2 lookup")
    parser.add_argument("--edge-energy", type=float, default=None,
                        help="Reference edge energy in eV; defaults from --absorber (needed for alignment)")
    parser.add_argument("--e0-method", default="derivative",
                        choices=["derivative", "half_height", "manual"])
    parser.add_argument("--manual-e0", type=float, default=None)
    parser.add_argument("--rbkg", type=float, default=None, help="Specify Rbkg and skip optimization")
    parser.add_argument("--post-window", default=None,
                        help="S3 post-edge normalization window (E-E0, eV): '150,600'; "
                             "default 150,600; config key post_window is also accepted")
    parser.add_argument("--allow-unusual-coordination", action="store_true",
                        help="CIF gate: allow unconventional bonds outside PAIR_BOND_REF +/- 0.08 A "
                             "(rejected by default; explicit opt-in required)")
    parser.add_argument("--print-gates", action="store_true",
                        help="P6.4 print the confidence-gate table after processing "
                             "(gate/threshold/observed/status/action); default writes only _meta.json")
    parser.add_argument("--print-params", action="store_true",
                        help="P6.4 print effective parameters and sources after processing "
                             "(cli/config/default/auto); default writes only _meta.json")
    parser.add_argument("--self-absorption-formula", default=None,
                        help="Total sample formula for fluorescence self-absorption correction (for example Fe3O4); "
                             "fluorescence mode only; thickness and density are also required")
    parser.add_argument("--self-absorption-thickness", type=float, default=None,
                        help="Sample thickness in micrometres; required for Booth correction")
    parser.add_argument("--self-absorption-density", type=float, default=None,
                        help="Effective density in g/cm3 (geometric density for pressed powder); required for Booth correction")
    parser.add_argument("--self-absorption-angles", default="45,45",
                        help="Incident,exit angles relative to the sample surface in degrees (default 45,45)")
    parser.add_argument("--self-absorption-line", default=None,
                        help="Fluorescence line (default K->Ka, L3->La; Kb/Lb1 etc. may be explicit)")
    parser.add_argument("--kmin", type=float, default=3.0)
    parser.add_argument("--kmax", type=float, default=12.0)
    parser.add_argument("--kweight", type=int, default=2)
    parser.add_argument("--shared-sigma2", default=None,
                        help="sigma^2 sharing groups (Artemis-style path constraint): 'all' shares one sigma^2; "
                             "or a JSON list such as '[[0,1],[2]]'; each path is independent by default")
    parser.add_argument("--fit-kweights", default=None,
                        help="Joint multi-k-weight fit (Artemis-style), for example '1,2,3'; "
                             "defaults to the single --kweight value (2)")
    parser.add_argument("--include-ms", action="store_true",
                        help="Include near-collinear multiple-scattering paths in S7 (nleg=3/4), with parameters "
                             "geometrically constrained by the parent shell and no new free variables (off by default)")
    parser.add_argument("--vary-c3", default=None,
                        choices=["first", "all"],
                        help="Free third cumulant C3 (anharmonicity): first=first shell only, "
                             "all=all shells; automatically downgraded/disabled when N_idp is insufficient")
    parser.add_argument("--vary-c4", default=None,
                        choices=["first", "all"],
                        help="Free fourth cumulant C4 (non-Gaussian broadening): first=first shell only, "
                             "all=all shells; automatically downgraded/disabled when N_idp is insufficient")
    parser.add_argument("--mback", action="store_true",
                        help="Use theoretical Cromer-Liberman cross sections for MBACK normalization, "
                             "suitable for short spectra with a 60-150 eV post-edge window")
    parser.add_argument("--chi-std", default=None,
                        help="AUTOBK prior standard-spectrum file (two columns k,chi(k)), "
                             "used to protect real low-R signal")
    parser.add_argument("--clamp-lo", type=float, default=None,
                        help="AUTOBK low-k clamping weight (0-1)")
    parser.add_argument("--clamp-hi", type=float, default=None,
                        help="AUTOBK high-k clamping weight (0-1)")
    parser.add_argument("--fit-space", default=None,
                        choices=["r", "q", "wt"],
                        help="S7 fit space: r=R space (default, historical convention) / "
                             "q=wavevector space from inverse FT of the R window / wt=2D wavelet space")
    parser.add_argument("--bvs-target", type=float, default=None,
                        help="Bond-valence-sum soft-restraint target, for example Fe3+=3.0; "
                             "adds one constraint row without adding a free variable")
    parser.add_argument("--bvs-sigma", type=float, default=0.1,
                        help="BVS soft-restraint standard error (default 0.1 valence units)")
    parser.add_argument("--bvs-b", type=float, default=0.37,
                        help="BVS bond-valence parameter b in A (default 0.37, Brown & Altermatt)")
    parser.add_argument("--isotropic-deltar", action="store_true",
                        help="Isotropic lattice-expansion constraint: combine multi-shell Delta R into one global "
                             "alpha (Delta R_i=alpha*Reff_i), saving M-1 free variables")
    parser.add_argument("--config", default=None,
                        help="Configuration file (.yaml/.json); CLI arguments override configuration")
    parser.add_argument("--despike", action="store_true",
                        help="Enable despiking between S1.5-S3 using a median window and sigma gate (off by default)")
    parser.add_argument("--deglitch", default=None,
                        help="Explicit energy intervals for glitch removal, for example '7250:7262,7410:7415'; "
                             "points are removed, not interpolated (off by default)")
    parser.add_argument("--deadtime", action="store_true",
                        help="Apply fluorescence-detector dead-time correction from the dtime column (off by default)")
    parser.add_argument("--reject-outlier-scans", action="store_true",
                        help="Reject outlier scans before merging using median-spectrum RMS+MAD, "
                             "keeping at least two scans (off by default; default mean is bitwise compatible)")
    parser.add_argument("--lcf-standards", default=None,
                        help="Comma-separated XANES LCF end-member files; outputs <stem>_lcf.json")
    parser.add_argument("--prj-group", default=None,
                        help="Athena .prj multi-scan group name (or use file.prj::Group directly)")
    parser.add_argument("--apply-eshift", action="store_true",
                        help="Apply the recorded bkg_eshift calibration when reading an Athena .prj (off by default)")
    parser.add_argument("--batch-dir", default=None,
                        help="Batch directory: process every matching data file in the directory, "
                             "isolating failures in batch_errors.json; mutually exclusive with files; "
                             "set output with -o (otherwise config batch.outdir)")
    parser.add_argument("--multi-element", action="store_true",
                        help="T7 multi-element mode: infer the absorber per file and process elements "
                             "independently, writing multi_element_summary.json/.md; "
                             "results are side by side with no automatic Top-1 selection/recommendation")
    parser.add_argument("--multi-element-s02", default=None,
                        help="T7 per-element runtime S0^2 overrides, for example 'Fe=0.803,"
                             "Co=0.7308' (unlisted elements use --s02/static table)")
    args = parser.parse_args()
    plot_formats = tuple(x.strip() for x in args.plot_formats.split(",")
                         if x.strip()) or ("png",)


    shared_sigma2 = None
    if args.shared_sigma2 is not None:
        s = args.shared_sigma2.strip()
        if s == "all":
            shared_sigma2 = "all"
        else:
            try:
                shared_sigma2 = json.loads(s)
                if not isinstance(shared_sigma2, list):
                    parser.error("--shared-sigma2 must be 'all' or a JSON list of path indices")
            except json.JSONDecodeError:
                parser.error("Invalid --shared-sigma2 format: use 'all' or a JSON list such as '[[0,1],[2]]'")

    try:
        fit_kweights = xafs_config.parse_kweights(args.fit_kweights)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        deglitch = xafs_config.parse_deglitch(args.deglitch)
    except ValueError as exc:
        parser.error(str(exc))
    if isinstance(args.lcf_standards, str) and args.lcf_standards.strip() \
            and not [s.strip() for s in args.lcf_standards.split(",")
                     if s.strip()]:
        parser.error("--lcf-standards requires at least one end-member file")


    config = xafs_config.load_config(args.config)
    _cli_defaults = {
        "kmin": 3.0, "kmax": 12.0, "kweight": 2,
        "strict": True, "rbkg": None, "wt_sigma": 1.5,
        "self_absorption_formula": None,
        "self_absorption_thickness": None,
        "self_absorption_density": None,
        "self_absorption_angles": "45,45",
        "self_absorption_line": None,
        "plot": "none",
        "plot_formats": "png",
        "plot_dpi": 300,
    }


    _cli_explicit = xafs_provenance._cli_dests(parser, sys.argv[1:])
    for _key, _default in _cli_defaults.items():
        if _key in _cli_explicit:
            continue
        if getattr(args, _key, None) == _default:
            if _key.startswith("self_absorption_"):
                _sub = _key[len("self_absorption_"):]
                _cfg_val = config.get("self_absorption", {}).get(_sub)
                if _key == "self_absorption_angles" and _cfg_val:
                    _cfg_val = ",".join(str(a) for a in _cfg_val)
            else:
                _cfg_val = config.get(_key)
            if _cfg_val is not None:
                setattr(args, _key, _cfg_val)
    if not args.despike and config.get("despike"):
        args.despike = True
    if not args.formal_cn and config.get("formal_cn"):
        args.formal_cn = True
    if args.catalytic_model is None and config.get("catalytic_model") is not None:
        args.catalytic_model = config["catalytic_model"]
    if args.s02 is None and config.get("s02") is not None:
        args.s02 = float(config["s02"])


        args._s02_is_config = True
    if args.constraints is None and config.get("constraints") is not None:
        args.constraints = config["constraints"]


    for _key in ("deadtime", "reject_outlier_scans", "include_ms",
                 "isotropic_deltar", "mback", "hetero_cocupancy",
                 "phase_correct", "chi2_contour",
                 "apply_eshift"):
        if not getattr(args, _key, False) and config.get(_key):
            setattr(args, _key, True)
    if args.prj_group is None and config.get("prj_group") is not None:
        args.prj_group = config["prj_group"]
    if args.ref_foil is None and config.get("ref_foil") is not None:
        args.ref_foil = config["ref_foil"]

    xafs_config.apply_p1b_config(args, config)
    if args.deglitch is None and config.get("deglitch") is not None:
        args.deglitch = config["deglitch"]
    if args.fit_kweights is None and config.get("fit_kweights") is not None:
        args.fit_kweights = config["fit_kweights"]
    if args.shared_sigma2 is None and config.get("shared_sigma2") is not None:
        args.shared_sigma2 = config["shared_sigma2"]
    if args.lcf_standards is None and config.get("lcf_standards") is not None:
        args.lcf_standards = config["lcf_standards"]
    if args.vary_c3 is None and config.get("vary_c3") is not None:
        args.vary_c3 = config["vary_c3"]
    if args.vary_c4 is None and config.get("vary_c4") is not None:
        args.vary_c4 = config["vary_c4"]
    if args.chi_std is None and config.get("chi_std") is not None:
        args.chi_std = config["chi_std"]
    if args.clamp_lo is None and config.get("clamp_lo") is not None:
        args.clamp_lo = config["clamp_lo"]
    if args.clamp_hi is None and config.get("clamp_hi") is not None:
        args.clamp_hi = config["clamp_hi"]
    if getattr(args, "wt_sigma", None) is None and config.get("wt_sigma") is not None:
        args.wt_sigma = config["wt_sigma"]
    if args.fit_space is None:
        args.fit_space = str(config.get("fit_space") or "r").strip().lower()
    if args.fit_space not in ("r", "q", "wt"):
        parser.error(f"--fit-space supports only r/q/wt; received {args.fit_space!r}")
    try:
        fit_kweights = xafs_config.parse_kweights(args.fit_kweights) \
            if not isinstance(args.fit_kweights, (list, tuple)) \
            else xafs_config._coerce_config_value("fit_kweights", args.fit_kweights)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        deglitch = xafs_config.parse_deglitch(args.deglitch) \
            if not isinstance(args.deglitch, (list, tuple)) \
            else xafs_config._coerce_config_value("deglitch", args.deglitch)
    except ValueError as exc:
        parser.error(str(exc))
    if isinstance(args.lcf_standards, str):
        lcf_standards = [s.strip() for s in args.lcf_standards.split(",")
                         if s.strip()] or None
    else:
        lcf_standards = args.lcf_standards
    if isinstance(args.shared_sigma2, str) and args.shared_sigma2.strip() == "all":
        shared_sigma2 = "all"
    elif isinstance(args.shared_sigma2, str) and args.shared_sigma2:
        try:
            shared_sigma2 = json.loads(args.shared_sigma2)
        except json.JSONDecodeError:
            parser.error("Invalid --shared-sigma2 format: use 'all' or a JSON list such as '[[0,1],[2]]'")
    else:
        shared_sigma2 = args.shared_sigma2
    vary_c3 = xafs_config.normalize_cumulant_switch(args.vary_c3)
    vary_c4 = xafs_config.normalize_cumulant_switch(args.vary_c4)


    post_window = (150.0, 600.0)
    if args.post_window is not None:
        try:
            _pw = xafs_config._coerce_config_value(
                "post_window", args.post_window)
        except (TypeError, ValueError):
            parser.error(f"--post-window requires two numbers; received {args.post_window!r}")
        if len(_pw) != 2 or not (0 < _pw[0] < _pw[1]):
            parser.error(
                f"--post-window requires 0 < lo < hi; received {args.post_window!r}")
        post_window = (float(_pw[0]), float(_pw[1]))
    _wt_sigma = getattr(args, "wt_sigma", None)
    wt_sigma = float(_wt_sigma) if _wt_sigma is not None else 1.5


    chi_std = chi_std_k = None
    if args.chi_std:
        std_path = Path(args.chi_std)
        if not std_path.is_file():
            parser.error(f"--chi-std file does not exist: {std_path}")
        try:
            std_arr = np.loadtxt(std_path, comments=("#", ";"), ndmin=2)
        except Exception as exc:
            parser.error(f"--chi-std read failed: {exc}")
        if std_arr.shape[1] < 2:
            parser.error("--chi-std requires at least two columns: k(A^-1), chi(k)")
        chi_std_k = np.asarray(std_arr[:, 0], dtype=float)
        chi_std = np.asarray(std_arr[:, 1], dtype=float)
        order = np.argsort(chi_std_k)
        chi_std_k, chi_std = chi_std_k[order], chi_std[order]
    for _name in ("clamp_lo", "clamp_hi"):
        _val = getattr(args, _name)
        if _val is not None and not (0.0 <= float(_val) <= 1.0):
            parser.error(f"--{_name.replace('_', '-')} must be between 0 and 1")


    bvs_restraint = config.get("bvs_restraint")
    if bvs_restraint is not None and not isinstance(bvs_restraint, dict):
        parser.error("bvs_restraint in configuration must be a dictionary "
                     "{target, sigma, r0_table?, b?}")
    if args.bvs_target is not None:
        if not np.isfinite(args.bvs_target):
            parser.error("--bvs-target must be finite")
        if not np.isfinite(args.bvs_sigma) or args.bvs_sigma <= 0:
            parser.error("--bvs-sigma must be > 0")
        if not np.isfinite(args.bvs_b) or args.bvs_b <= 0:
            parser.error("--bvs-b must be > 0")
        bvs_restraint = {"target": float(args.bvs_target),
                         "sigma": float(args.bvs_sigma),
                         "b": float(args.bvs_b),
                         "absorber": (args.absorber or
                                      (config.get("absorber") or "Fe"))}
    if bvs_restraint is not None and not args.fit:
        parser.error("BVS soft restraints apply only to S7 fitting; also supply --fit")

    if args.fit_weights and not args.fit:
        parser.error("--fit-weights requires --fit (otherwise S7 does not run)")
    if args.formal_cn and not args.fit:
        parser.error("--formal-cn requires --fit (formal CN depends on S7 results)")
    _phase_given = [_lbl for _val, _lbl in (
        (args.phase_cif, "--phase-cif"), (args.phase_id, "--phase-id"),
        (args.phase, "--phase"), (args.phase_index, "--phase-index"))
        if _val is not None]
    if _phase_given and not args.formal_cn:
        parser.error("The following options apply only to --formal-cn structure sources and "
                     "would otherwise be ignored; also supply --formal-cn: "
                     + ", ".join(_phase_given))
    if args.s02 is not None and not (0.4 <= args.s02 <= 1.3):
        parser.error("--s02 must be within [0.4, 1.3]")
    if args.s02_from_t5 and not (args.identify or args.fit):
        parser.error("--s02-from-t5 requires --identify or --fit (S0^2 applies only to the fitting chain)")
    for _flag, _label in (("catalytic_model", "--catalytic-model"),
                          ("hetero_cocupancy", "--hetero-cocupancy"),
                          ("constraints", "--constraints")):
        if getattr(args, _flag, None) and not args.fit:
            parser.error(f"{_label} requires --fit (otherwise S7 does not run)")
    constraints = args.constraints
    if isinstance(constraints, str):
        _c = constraints.strip()
        if _c.startswith("[") or _c.startswith("{"):
            try:
                constraints = json.loads(_c)
            except json.JSONDecodeError as exc:
                parser.error(f"--constraints JSON parse failed: {exc}")
        else:
            constraints = _c
    if args.phase_correct and not (args.identify or args.fit):
        parser.error("--phase-correct requires --identify or --fit (needs first-shell paths)")
    if args.chi2_contour and not args.fit:
        parser.error("--chi2-contour requires --fit (needs optimal S7 parameters)")
    try:
        sa_angles = tuple(float(x) for x in
                          args.self_absorption_angles.replace(" ", "").split(","))
    except ValueError:
        parser.error("--self-absorption-angles format is incident,exit in degrees, for example 45,45")
    if len(sa_angles) != 2:
        parser.error("--self-absorption-angles requires two angles: incident,exit")
    if args.self_absorption_formula:
        if (args.self_absorption_thickness is None
                or args.self_absorption_density is None):
            parser.error("Booth self-absorption correction requires --self-absorption-thickness "
                         "and --self-absorption-density")
    elif (args.self_absorption_thickness is not None
          or args.self_absorption_density is not None
          or args.self_absorption_line is not None):
        parser.error("Thickness/density/fluorescence line apply only with --self-absorption-formula")

    if args.batch_dir and args.files:
        parser.error("--batch-dir and files are mutually exclusive; choose one")
    if args.batch_dir:
        batch_dir = Path(args.batch_dir)
        if not batch_dir.is_dir():
            parser.error(f"--batch-dir is not a directory: {batch_dir}")
        pattern = config.get("batch", {}).get("pattern", "*.xdi")
        files = sorted(str(p) for p in batch_dir.glob(pattern))
        if not files:
            parser.error(f"No files matching {pattern} under --batch-dir {batch_dir}")
    elif args.files:
        files = args.files
    elif args.multi_element:
        parser.error("--multi-element requires files or --batch-dir")
    else:
        files = [str(Path(__file__).resolve().parent / "data" / "tutorial_data" /
                     "02_Fe_standards" / "Fe_lepidocrocite.000")]
        args.absorber = args.absorber or "Fe"


    prov = xafs_provenance.Provenance.from_args(
        args, config, sys.argv[1:], parser=parser, inputs=files,
        overrides={
            "post_window": list(post_window),
            "vary_c3": xafs_provenance._jsonable(vary_c3),
            "vary_c4": xafs_provenance._jsonable(vary_c4),
            "fit_kweights": xafs_provenance._jsonable(fit_kweights),
            "deglitch": xafs_provenance._jsonable(deglitch),
            "lcf_standards": xafs_provenance._jsonable(lcf_standards),
            "shared_sigma2": xafs_provenance._jsonable(shared_sigma2),
            "constraints": xafs_provenance._jsonable(constraints),
            "self_absorption_angles": list(sa_angles),
            "bvs_restraint": xafs_provenance._jsonable(bvs_restraint),
        },
        source_overrides={
            "bvs_restraint": ("config" if config.get("bvs_restraint")
                              else "cli" if args.bvs_target is not None
                              else "default"),
        })


    multi_s02 = {}
    if args.multi_element_s02:
        for part in args.multi_element_s02.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                parser.error("--multi-element-s02 format is 'Fe=0.803,Co=0.73'")
            key, val = part.split("=", 1)
            el = _normalize_element(key)
            if el is None:
                parser.error(f"--multi-element-s02 unknown element: {key!r}")
            try:
                v = float(val)
            except ValueError:
                parser.error(f"--multi-element-s02 {el} value is not numeric: {val!r}")
            if not (0.4 <= v <= 1.3):
                parser.error(f"--multi-element-s02 {el}={v} must be within [0.4, 1.3]")
            multi_s02[el] = v

    xafs_pipeline.configure_console()
    plot_formats = tuple(x.strip() for x in str(args.plot_formats).split(",")
                         if x.strip()) or ("png",)


    if args.multi_element:
        if not files:
            parser.error("--multi-element has no processable files")

        def _run_one_element(fpath, element, sub_out):

            s02_val = multi_s02.get(element)
            s02_src = (f"--multi-element-s02 ({element})"
                       if s02_val is not None else None)
            _s02_is_config = bool(getattr(args, "_s02_is_config", False))
            if s02_val is None and args.s02 is not None and not _s02_is_config:
                s02_val = args.s02
                s02_src = "--s02 runtime override"
            if s02_val is None and args.chemical_state:
                s02_val, s02_src = absorber_mod.resolve_s02_spec(
                    element, args.chemical_state)
            if s02_val is None and args.s02_from_t5:
                s02_val, s02_src = load_t5_s02(element)
            if s02_val is None and args.s02 is not None and _s02_is_config:
                s02_val = args.s02
                s02_src = "config:s02"
            return process_sample(
                [fpath], sub_out, align=args.align, ref_foil=args.ref_foil, absorber=element,
                edge_energy=args.edge_energy, e0_method=args.e0_method,
                manual_e0=args.manual_e0, rbkg=args.rbkg, kmin=args.kmin,
                kmax=args.kmax, kweight=args.kweight,
                post_window=post_window, wt_sigma=wt_sigma,
                allow_unusual_coordination=args.allow_unusual_coordination,
                strict=args.strict,
                identify=args.identify,
                fit=args.fit, fit_motif=args.fit_motif,
                fit_rmin=args.fit_rmin, fit_rmax=args.fit_rmax,
                allow_ambiguous=args.allow_ambiguous,
                l1_ligand=args.l1_ligand, l1_geometry=args.l1_geometry,
                fit_weights=args.fit_weights,
                fit_kweights=fit_kweights, include_ms=args.include_ms,
                despike=args.despike, deglitch=deglitch,
                deadtime=args.deadtime,
                reject_outlier_scans=args.reject_outlier_scans,
                lcf_standards=lcf_standards,
                vary_c3=vary_c3, vary_c4=vary_c4,
                isotropic_deltar=args.isotropic_deltar,
                shared_sigma2=shared_sigma2,
                mback=args.mback, chi_std=chi_std, chi_std_k=chi_std_k,
                clamp_lo=args.clamp_lo, clamp_hi=args.clamp_hi,
                fit_space=args.fit_space, bvs_restraint=bvs_restraint,
                catalytic_model=args.catalytic_model,
                hetero_cocupancy=args.hetero_cocupancy,
                constraints=constraints,
                s02=s02_val,
                s02_source=s02_src,
                phase_correct=args.phase_correct,
                chi2_contour=args.chi2_contour,
                self_absorption_formula=args.self_absorption_formula,
                self_absorption_thickness=args.self_absorption_thickness,
                self_absorption_density=args.self_absorption_density,
                self_absorption_angles=sa_angles,
                self_absorption_line=args.self_absorption_line,
                verbose=False,
                formal_cn=args.formal_cn,
                legacy_auto_fit=args.legacy_auto_fit,
                xanes_cross_check=args.xanes_cross_check,
                phase_cif=args.phase_cif,
                phase_id=args.phase_id,
                phase_spec=args.phase,
                phase_index_path=args.phase_index,
                phase_pack_path=args.phase_pack,
                absorber_site=args.absorber_site,
                offline=args.offline,
                provenance=prov,
                plot=args.plot,
                plot_formats=plot_formats,
                plot_dpi=int(args.plot_dpi),
                prj_group=args.prj_group,
                apply_eshift=args.apply_eshift)

        _multi_summary = run_multi_element(
            files, args.outdir, fallback_absorber=args.absorber,
            s02_map=multi_s02, run_one=_run_one_element,
            prj_group=args.prj_group)

        if _multi_summary.get("n_failed"):
            raise SystemExit(1)
        return

    is_batch = args.batch_dir is not None
    if is_batch:

        if args.outdir and args.outdir != parser.get_default("outdir"):
            batch_out = Path(args.outdir)
        else:
            batch_out = Path(config.get("batch", {}).get("outdir",
                                                         "xafs_out_batch"))
        batch_out.mkdir(parents=True, exist_ok=True)
        errors = []
        print("=" * 66)
        print(f"Batch processing {len(files)} files -> {batch_out}")
        print("=" * 66)
        used_stems: dict[str, int] = {}
        for i, fpath in enumerate(files, 1):
            stem = xafs_io.scan_spec_stem(fpath)
            cnt = used_stems.get(stem, 0) + 1
            used_stems[stem] = cnt
            sub_out = batch_out / (stem if cnt == 1 else f"{stem}__{cnt}")
            print(f"\n[{i}/{len(files)}] {xafs_io.scan_spec_label(fpath)}")
            try:
                file_s02, file_s02_src = _resolve_s02_for_paths(
                    args, [fpath], args.absorber)
                process_sample(
                    [fpath], sub_out, align=args.align, ref_foil=args.ref_foil, absorber=args.absorber,
                    edge_energy=args.edge_energy, e0_method=args.e0_method,
                    manual_e0=args.manual_e0, rbkg=args.rbkg, kmin=args.kmin,
                    kmax=args.kmax, kweight=args.kweight,
                    post_window=post_window, wt_sigma=wt_sigma,
                    allow_unusual_coordination=args.allow_unusual_coordination,
                    strict=args.strict,
                    identify=args.identify,
                    fit=args.fit, fit_motif=args.fit_motif,
                    fit_rmin=args.fit_rmin, fit_rmax=args.fit_rmax,
                    allow_ambiguous=args.allow_ambiguous,
                    l1_ligand=args.l1_ligand, l1_geometry=args.l1_geometry,
                    fit_weights=args.fit_weights,
                    fit_kweights=fit_kweights, include_ms=args.include_ms,
                    despike=args.despike, deglitch=deglitch,
                    deadtime=args.deadtime,
                    reject_outlier_scans=args.reject_outlier_scans,
                    lcf_standards=lcf_standards,
                    vary_c3=vary_c3,
                    vary_c4=vary_c4,
                    isotropic_deltar=args.isotropic_deltar,
                    shared_sigma2=shared_sigma2,
                    fit_space=args.fit_space,
                    bvs_restraint=bvs_restraint,
                    mback=args.mback, chi_std=chi_std, chi_std_k=chi_std_k,
                    clamp_lo=args.clamp_lo, clamp_hi=args.clamp_hi,
                    catalytic_model=args.catalytic_model,
                    hetero_cocupancy=args.hetero_cocupancy,
                    constraints=constraints,
                    s02=file_s02,
                    s02_source=file_s02_src,
                    phase_correct=args.phase_correct,
                    chi2_contour=args.chi2_contour,
                    self_absorption_formula=args.self_absorption_formula,
                    self_absorption_thickness=args.self_absorption_thickness,
                    self_absorption_density=args.self_absorption_density,
                    self_absorption_angles=sa_angles,
                    self_absorption_line=args.self_absorption_line,
                    verbose=False,
                    formal_cn=args.formal_cn,
                    legacy_auto_fit=args.legacy_auto_fit,
                    xanes_cross_check=args.xanes_cross_check,
                    phase_cif=args.phase_cif,
                    phase_id=args.phase_id,
                    phase_spec=args.phase,
                    phase_index_path=args.phase_index,
                    phase_pack_path=args.phase_pack,
                    absorber_site=args.absorber_site,
                    offline=args.offline,
                    provenance=prov,
                    plot=args.plot,
                    plot_formats=plot_formats,
                    plot_dpi=int(args.plot_dpi),
                    prj_group=args.prj_group,
                    apply_eshift=args.apply_eshift)
            except Exception as exc:
                errors.append({"file": fpath, "error": str(exc)})
                print(f"  ERROR failed: {exc}")

        err_file = batch_out / "batch_errors.json"
        xafs_io.write_json(err_file, errors)
        print("-" * 66)
        print(f"Complete: success {len(files) - len(errors)}/{len(files)}, "
              f"failed {len(errors)} -> {err_file}")

        if errors:
            raise SystemExit(1)
        return
    print("=" * 66)
    print(f"Processing {len(files)} files -> {args.outdir}")
    print("=" * 66)
    run_s02, run_s02_src = _resolve_s02_for_paths(args, files, args.absorber)
    result = process_sample(
        files, args.outdir, align=args.align, ref_foil=args.ref_foil, absorber=args.absorber,
        edge_energy=args.edge_energy, e0_method=args.e0_method,
        manual_e0=args.manual_e0, rbkg=args.rbkg, kmin=args.kmin,
        kmax=args.kmax, kweight=args.kweight,
        post_window=post_window, wt_sigma=wt_sigma,
        allow_unusual_coordination=args.allow_unusual_coordination,
        strict=args.strict,
        identify=args.identify, fit=args.fit,
        fit_motif=args.fit_motif, fit_rmin=args.fit_rmin,
        fit_rmax=args.fit_rmax, allow_ambiguous=args.allow_ambiguous,
        l1_ligand=args.l1_ligand, l1_geometry=args.l1_geometry,
        fit_weights=args.fit_weights,
        fit_kweights=fit_kweights, include_ms=args.include_ms,
        despike=args.despike, deglitch=deglitch, deadtime=args.deadtime,
        reject_outlier_scans=args.reject_outlier_scans,
        lcf_standards=lcf_standards, vary_c3=vary_c3, vary_c4=vary_c4,
        isotropic_deltar=args.isotropic_deltar,
        shared_sigma2=shared_sigma2,
        mback=args.mback, chi_std=chi_std, chi_std_k=chi_std_k,
        clamp_lo=args.clamp_lo, clamp_hi=args.clamp_hi,
        fit_space=args.fit_space, bvs_restraint=bvs_restraint,
        catalytic_model=args.catalytic_model,
        hetero_cocupancy=args.hetero_cocupancy,
        constraints=constraints,
        s02=run_s02,
        s02_source=run_s02_src,
        phase_correct=args.phase_correct,
        chi2_contour=args.chi2_contour,
        self_absorption_formula=args.self_absorption_formula,
        self_absorption_thickness=args.self_absorption_thickness,
        self_absorption_density=args.self_absorption_density,
        self_absorption_angles=sa_angles,
        self_absorption_line=args.self_absorption_line,
        formal_cn=args.formal_cn,
        legacy_auto_fit=args.legacy_auto_fit,
        xanes_cross_check=args.xanes_cross_check,
        phase_cif=args.phase_cif,
        phase_id=args.phase_id,
        phase_spec=args.phase,
        phase_index_path=args.phase_index,
        phase_pack_path=args.phase_pack,
        absorber_site=args.absorber_site,
        offline=args.offline,
        provenance=prov,
        print_gates=args.print_gates,
        print_params=args.print_params,
        plot=args.plot,
        plot_formats=plot_formats,
        plot_dpi=int(args.plot_dpi),
        prj_group=args.prj_group,
        apply_eshift=args.apply_eshift)

    print("-" * 66)
    for f in sorted(result.outdir.glob(f"{result.stem}*")):
        print(f"  {f.name:<34} {f.stat().st_size / 1024:>8.1f} KB")
    return result


if __name__ == "__main__":
    main()
