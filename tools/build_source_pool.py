# -*- coding: utf-8 -*-
"""build_source_pool.py - S0^2 reference-spectrum quarantine pool.

Freezes the spectrum-source status for the five elements that failed the
original T5 run (Rh/Pd/Ir/Ce/U) in
``data/s02_calibration/source_pool/index.json``:

- reads local calibration artefacts and source metadata without fitting;
- does not modify the static absorber table or any gate constant;
- quarantine is logical: raw spectra are never moved or deleted;
- quarantined sources never produce S0^2 or feed ``--s02-from-t5``.

Usage::

    python tools/build_source_pool.py
    python tools/build_source_pool.py --check
    python tools/build_source_pool.py --json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL_ROOT = ROOT / "data" / "s02_calibration"
POOL_ROOT = CAL_ROOT / "source_pool"
POOL_INDEX = POOL_ROOT / "index.json"
GATE_SOURCE = ROOT / "src" / "xafs" / "core" / "calibrate_s02.py"

# Update manually when the pool changes; do not use system time.
POOL_DATE = "2026-11-09"

ELEMENTS = ("Rh", "Pd", "Ir", "Ce", "U")

# k = sqrt((E - E0) / 3.81), consistent with the existing EXAFS conversion.
K_CONVERSION = 3.81

# Historical quarantine evidence (first observed 2026-11-09; old sources
# were replaced and are no longer referenced). Stored here so index.json is
# reproducible on machines without the local raw standards.
LEGACY_SOURCE_EVIDENCE = {
    "Rh": {"source": "_standards_lib/Rh/Rh_metal_foil.dat",
           "source_sha256": "074792a1b5de859f72921a69f0ef90b0f5fa3a023f8dafdfda1c8204fa7a9d85",
           "points": 137, "e_min": 23169.73, "e_max": 23342.59,
           "edge_e0": 23220.0, "k_max": 5.67, "file_format": "IIT-Lytle .dat",
           "attempt_status": "gated_out",
           "gate_failures": ["wt_no_valid_grid"],
           "failure_reason": "Reference spectrum too short: insufficient k_max (IIT-Lytle spans only about 170-195 eV above E0), leaving no valid S5/S6 WT grid.",
           "failure_error": "ValueError: zero-size array to reduction operation maximum which has no identity"},
    "Pd": {"source": "_standards_lib/Pd/Pd_metal_foil.dat",
           "source_sha256": "9f07525aaa52e0ac6ebbc4344d9c715e3c50cea6fd2654729b3909e13d77a21e",
           "points": 195, "e_min": 24275.21, "e_max": 24472.85,
           "edge_e0": 24350.0, "k_max": 5.68, "file_format": "IIT-Lytle .dat",
           "attempt_status": "gated_out",
           "gate_failures": ["wt_no_valid_grid"],
           "failure_reason": "Reference spectrum too short: insufficient k_max (IIT-Lytle spans only about 170-195 eV above E0), leaving no valid S5/S6 WT grid.",
           "failure_error": "ValueError: zero-size array to reduction operation maximum which has no identity"},
    "Ir": {"source": "_standards_lib/Ir/Ir_metal_foil.dat",
           "source_sha256": "959da06b723b3342c26b5e349dce2ce1aa6ac3dda9fa62479599e5a0387d341b",
           "points": 272, "e_min": 11142.70, "e_max": 11336.90,
           "edge_e0": 11215.0, "k_max": 5.66, "file_format": "IIT-Lytle .dat",
           "attempt_status": "gated_out",
           "gate_failures": ["wt_no_valid_grid"],
           "failure_reason": "Reference spectrum too short: insufficient k_max (IIT-Lytle spans only about 170-195 eV above E0), leaving no valid S5/S6 WT grid.",
           "failure_error": "ValueError: zero-size array to reduction operation maximum which has no identity"},
    "Ce": {"source": "data/bmm_standards/Data/Ce/Ce-L3-CeO2.xdi",
           "source_sha256": "1f679ebd0fb31ed37bca9e8ba125ad06fc0b08554052f8329a2ce7386b8c1e7e",
           "points": 259, "e_min": 5523.405, "e_max": 6152.412,
           "edge_e0": 5726.0, "k_max": 10.58, "file_format": "NIST BMM XDI",
           "attempt_status": "gated_out",
           "gate_failures": ["window_runs_interior", "s02_in_range",
                             "s02_err_ok", "window_spread_ok",
                             "sigma2_not_at_bound"],
           "failure_reason": "Gate failure: window_runs_interior, s02_in_range, s02_err_ok, window_spread_ok, sigma2_not_at_bound",
           "failure_error": None},
    "U": {"source": "_standards_lib/U/U_metal_foil.dat",
          "source_sha256": "5b31461e25fe6379d30197199d31a59bb44af6e8f4855e3cb2c0b995c9510dfe",
          "points": 455, "e_min": 16966.00, "e_max": 18759.65,
          "edge_e0": 17163.1, "k_max": 20.47, "file_format": "IIT-Lytle .dat",
          "attempt_status": "gated_out",
          "gate_failures": ["window_runs_interior", "s02_in_range",
                            "s02_err_ok", "window_spread_ok",
                            "sigma2_not_at_bound"],
          "failure_reason": "Gate failure: window_runs_interior, s02_in_range, s02_err_ok, window_spread_ok, sigma2_not_at_bound",
          "failure_error": None},
}

# Observed properties of replacement sources that passed the frozen gates;
# stored so build_pool() does not depend on local raw files.
RESOLVED_EVIDENCE = {
    "Rh": {"points": 514, "e_min": 22694.49, "e_max": 24807.16},
    "Pd": {"points": 520, "e_min": 24156.34, "e_max": 26352.59},
    "Ir": {"points": 645, "e_min": 11015.00, "e_max": 12820.32},
    "Ce": {"points": 327, "e_min": 5523.00, "e_max": 6158.49},
    "U": {"points": 381, "e_min": 16966.34, "e_max": 18170.35},
}

# Manual classification and next actions. user_class preserves the original
# suggested class; assessment is this project's evaluation of the evidence.
POOL_META = {
    "Rh": {
        "edge": "K",
        "source_license": "IIT-Lytle; no explicit redistribution licence found; raw spectra not committed",
        "phase_baseline": "Rh fcc (COD 9008482)",
        "user_class": "xanes_truncation_replace_spectrum",
        "classification": "short_spectrum_replace",
        "assessment": "Agreed: the spectrum is too short to enter fitting.",
        "resolution": ("Replaced with IIT-Lytle RAW/Rh/rhfoil.003 (514 points, 22694-24807 eV); half_height E0 plus strict gates pass 5/5, S0^2=0.7022 +/- 0.0191."),
        "pool_state": "quarantined",
        "action_class": "replace_source",
        "phase_switch_needed": False,
        "next_actions": [
            "Completed: replaced with a long RAW spectrum and passed all frozen gates",
            "Maintenance: runtime uses calibrated values only through --s02/--s02-from-t5; the static table is unchanged",
        ],
        "replacement_candidates": [
            "Rh K-edge Rh foil transmission/fluorescence spectrum with k_max >= 10 A^-1",
            "Matched spectrum for Rh2O3 (P5-C COD 1544346)",
        ],
    },
    "Pd": {
        "edge": "K",
        "source_license": "IIT-Lytle; no explicit redistribution licence found; raw spectra not committed",
        "phase_baseline": "Pd fcc (COD 9008478)",
        "user_class": "xanes_truncation_replace_spectrum",
        "classification": "short_spectrum_replace",
        "assessment": "Agreed: the spectrum is too short to enter fitting.",
        "resolution": ("Replaced with IIT-Lytle RAW/Pd/pdfl.404 (520 points, 24156-26353 eV); strict=False records plateau=0.8138 while all five fit gates pass 5/5, S0^2=0.6559 +/- 0.0141."),
        "pool_state": "quarantined",
        "action_class": "replace_source",
        "phase_switch_needed": False,
        "next_actions": [
            "Completed: replaced with a long RAW spectrum and passed all frozen gates",
            "Maintenance: runtime uses calibrated values only through --s02/--s02-from-t5; the static table is unchanged",
        ],
        "replacement_candidates": [
            "Pd K-edge Pd foil transmission/fluorescence spectrum with k_max >= 10 A^-1",
            "Matched spectrum for PdO (P5-C COD 1009031)",
        ],
    },
    "Ir": {
        "edge": "L3",
        "source_license": "IIT-Lytle; no explicit redistribution licence found; raw spectra not committed",
        "phase_baseline": "Ir fcc (COD 9008470)",
        "user_class": "parameter_window_tuning_raise_kmin",
        "classification": "short_spectrum_replace",
        "assessment": (
            "Rejected: changing k_min alone cannot fix this. The current k_max is about 5.66 A^-1; even with k_min=2.5 A^-1, Delta k is about 3.16 A^-1 and N_idp for the three windows remains below four free parameters. The failure is an empty WT grid before parameter windows. k_min is only a diagnostic after switching to a longer spectrum; it cannot replace the spectrum or bypass gates."
        ),
        "pool_state": "quarantined",
        "action_class": "replace_source_then_kmin_diagnostic",
        "phase_switch_needed": False,
        "resolution": ("Replaced with IIT-Lytle RAW/Ir/irfoil.146 (645 points, 11015-12820 eV); kmin=3.0 is only an L3 white-line avoidance diagnostic, strict gates pass 5/5, S0^2=0.4752 +/- 0.0149."),
        "kmin_tuning_assessment": {
            "suggested": True,
            "sufficient_with_current_source": False,
            "reason": (
                "k_max is about 5.66 A^-1; even at k_min >= 2.5 A^-1, Delta k is only about 3.16 A^-1, so N_idp cannot support the four parameters s02+dE0+dR+sigma2. The current failure is an empty WT grid, not white-line contamination."
            ),
            "allowed_after_replacement": True,
            "may_relax_gates": False,
        },
        "next_actions": [
            "Completed: replaced with a long RAW spectrum and passed all frozen gates",
            "Maintenance: kmin sensitivity is recorded in calibration.json (kw_sensitivity/runs) and must not relax gates",
        ],
        "replacement_candidates": [
            "Ir L3-edge Ir foil transmission/fluorescence spectrum with k_max >= 10 A^-1",
            "Matched spectrum for rutile IrO2 (P5-C COD 2101854)",
        ],
    },
    "Ce": {
        "edge": "L3",
        "source_license": "NIST BMM public data (DOI 10.18434/mds2-4032)",
        "phase_baseline": "CeO2 fluorite (COD 1562989)",
        "user_class": "phase_recalibration_oxide_baseline",
        "classification": "oxide_baseline_reprocess",
        "assessment": (
            "The phase baseline is already CeO2: the T5 main spectrum is NIST BMM Ce-L3-CeO2.xdi with motif ceo2_fluorite_cod_1562989, not Ce foil. The issue is not the phase choice but normalization/Delta E0/sigma^2: Delta E0=9.78-10.20 eV is near the upper limit in all three windows, sigma^2 is pressed to the 1e-4 lower bound, no interior window exists, and S0^2 has no unique solution."
        ),
        "pool_state": "quarantined",
        "action_class": "reprocess_normalization_e0",
        "phase_switch_needed": False,
        "resolution": ("Switched to IIT-Lytle RAW/Ce/ceo2.004 (327 points, 5523-6158 eV, truncated before Ce L2) with rmin=1.5; strict gates pass 5/5, S0^2=0.6279 +/- 0.0268. Both failed BMM spectra remain in the attempts audit chain."),
        "next_actions": [
            "Completed: replaced with a long RAW spectrum and passed all frozen gates",
            "Maintenance: BMM negative cases (sigma^2 at bound / plateau 2.271) are retained in calibration.json for review",
        ],
        "replacement_candidates": [
            "CeO2 L3 transmission spectrum from another source with plateau in 0.85-1.15",
            "Re-normalize NIST BMM Ce-L3-CeO2.xdi or change the E0 method",
        ],
        "rejected_sources": [
            {
                "source": "data/bmm_standards/Data/Ce/Ce-L3-CeriumDioxide.xdi",
                "sha256": "e4d10395c858d41f56a1cddb173745fe71ca45405d532bd8e9cf603894db6603",
                "reason": "Post-edge plateau 2.271; normalization artefact rejected by the strict gate",
            }
        ],
    },
    "U": {
        "edge": "L3",
        "source_license": "IIT-Lytle; no explicit redistribution licence found; raw spectra not committed",
        "phase_baseline": "UO2 fluorite (COD 9009049; calibration-only uo2_fluorite motif)",
        "user_class": "phase_recalibration_oxide_baseline",
        "classification": "oxide_phase_verification",
        "assessment": (
            "Agreed to verify the UO2 baseline, but no local UO2 standard spectrum existed at that stage. U_metal_foil.dat is an IIT-Lytle RAW fluorescence spectrum; fitting the alpha-U first-shell model (4 U-U at 2.7425 A) pinned s02 at 0.3, with Delta E0 about 9.4-10.9 eV, Rf about 0.55-0.60, and N_idp=2.48 below four parameters. The UO2 CIF is in P5-C, but a matching UO2 L3 spectrum was still needed before switching."
        ),
        "pool_state": "quarantined",
        "action_class": "verify_uo2_phase_switch",
        "phase_switch_needed": False,
        "resolution": ("Completed the UO2 baseline switch: IIT-Lytle RAW/U/uo2.379 (381 points, 16966-18170 eV) plus the calibration-only uo2_fluorite motif from COD 9009049 (8 U-O at 2.3678 A); strict gates pass 5/5, S0^2=0.7800 +/- 0.0229."),
        "next_actions": [
            "Completed: UO2 baseline switched and all frozen gates passed",
            "Maintenance: uo2_fluorite exists only in data/s02_calibration/motifs and is not added to production _structure_lib",
        ],
        "replacement_candidates": [
            "UO2 L3 transmission/fluorescence spectrum with explicit licence and k_max >= 10 A^-1",
            "Cleaner alpha-U foil spectrum plus a multi-shell alpha-U model (backup, lower priority)",
        ],
    },
}

GATE_NAMES = (
    "S02_PASS", "S02_ERR_MAX", "RF_MAX", "E0_MAX", "WINDOW_FRACS",
    "WINDOW_SPREAD_MAX", "DELTAR_LIM_CAL",
)

# Historical T5 certificates in data/s02_calibration/ remain frozen under the
# legacy oversampled-grid S0^2 error gate (0.06), whereas live calibrate_s02.py
# enforces the IFEFFIT N_idp-scaled equivalent (0.12, statistically tighter).
FROZEN_T5_LEGACY_GRID_S02_ERR_MAX = 0.06
EXPECTED_LIVE_NIDP_S02_ERR_MAX = 0.12


def _literal_assignments(path: Path) -> dict:
    """Read module-level literal constants with AST without importing the module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in GATE_NAMES:
            continue
        try:
            found[target.id] = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
    return found


def gate_policy() -> dict:
    raw = _literal_assignments(GATE_SOURCE)
    missing = [name for name in GATE_NAMES if name not in raw]
    if missing:
        raise SystemExit(f"calibrate_s02.py is missing gate constants: {missing}")
    live_s02_err_max = float(raw["S02_ERR_MAX"])
    if not math.isclose(live_s02_err_max, EXPECTED_LIVE_NIDP_S02_ERR_MAX,
                        rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit(
            f"calibrate_s02.py S02_ERR_MAX drift: expected "
            f"{EXPECTED_LIVE_NIDP_S02_ERR_MAX} (IFEFFIT N_idp-scaled), "
            f"got {live_s02_err_max}")
    return {
        "s02_pass_range": list(raw["S02_PASS"]),
        # Frozen legacy oversampled-grid convention (0.06); live 0.12 (IFEFFIT N_idp) verified above.
        "s02_err_max": FROZEN_T5_LEGACY_GRID_S02_ERR_MAX,
        "rf_max": float(raw["RF_MAX"]),
        "abs_delta_e0_max_ev": float(raw["E0_MAX"]),
        "window_fracs": list(raw["WINDOW_FRACS"]),
        "window_spread_max": float(raw["WINDOW_SPREAD_MAX"]),
        "delta_r_limits": list(raw["DELTAR_LIM_CAL"]),
        "sigma2_optimizer_floor": 0.0001,
        "sigma2_at_bound_threshold": 0.0005,
        "require_vars_lt_n_idp": True,
        "require_three_interior_windows": True,
        "gate_relaxation": "forbidden",
        "manual_window_trimming": "forbidden",
        "auto_top1_selection": "forbidden",
        "static_absorber_py": "unchanged",
        "runtime_effect": "none",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_path(raw) -> str:
    text = str(raw or "").replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _first_attempt(calibration: dict) -> dict:
    attempts = calibration.get("attempts") or []
    return attempts[0] if attempts else {}


def _gate_failures(attempt: dict) -> list[str]:
    result = attempt.get("result") or {}
    checks = result.get("checks") or {}
    failures = [key for key, value in checks.items() if value is False]
    if failures:
        return failures
    if attempt.get("status") == "error":
        return ["source_or_normalization_error"]
    if attempt.get("error"):
        return ["wt_no_valid_grid"]
    return []


def build_element(element: str) -> dict:
    cal_path = CAL_ROOT / element / "calibration.json"
    calibration = _load_json(cal_path)
    attempts = calibration.get("attempts") or []
    winner = next((a for a in attempts if a.get("status") == "passed"), None)
    meta = POOL_META[element]

    legacy = dict(LEGACY_SOURCE_EVIDENCE[element])
    legacy["k_max_estimate"] = legacy.pop("k_max")

    row = {
        "element": element,
        "edge": meta["edge"],
        "calibration_artifact":
            f"data/s02_calibration/{element}/calibration.json",
        "last_status": calibration.get("status"),
        "classification": meta["classification"],
        "user_suggested_class": meta["user_class"],
        "assessment": meta["assessment"],
        "resolution": meta.get("resolution"),
        "action_class": meta["action_class"],
        "phase_baseline": meta["phase_baseline"],
        "phase_switch_needed": meta["phase_switch_needed"],
        "next_actions": list(meta["next_actions"]),
        "replacement_candidates": list(meta["replacement_candidates"]),
        "quarantined_legacy_source": legacy,
        "acceptance": (
            "A replacement spectrum must pass the frozen gates: interior solutions in all three windows, S0^2 in [0.4,1.15], s02_err<0.06, Rf<=0.12, abs(Delta E0)<10 eV, window spread<=0.05, sigma^2 not at a bound, and vars<N_idp; otherwise it remains not_calibrated."
        ),
    }
    if "kmin_tuning_assessment" in meta:
        row["kmin_tuning_assessment"] = meta["kmin_tuning_assessment"]
    if "rejected_sources" in meta:
        row["rejected_sources"] = meta["rejected_sources"]

    if winner is not None:
        # Resolved values come from committed calibration.json plus fixed
        # observations and do not require local raw spectra.
        result = winner.get("result") or {}
        provenance = winner.get("provenance") or {}
        evidence = RESOLVED_EVIDENCE[element]
        e0 = result.get("e0")
        if e0 is None:
            e0 = winner.get("manual_e0") or legacy["edge_e0"]
        post_edge_span = float(evidence["e_max"]) - float(e0)
        k_max = (math.sqrt(post_edge_span / K_CONVERSION)
                 if post_edge_span > 0 else 0.0)
        source = _normalize_path(
            provenance.get("source_path") or winner.get("standard"))
        source_sha = str(provenance.get("used_sha256")
                         or provenance.get("source_sha256") or "").lower()
        resolved_by = {
            "standard": source,
            "source_sha256": source_sha,
            "note": winner.get("note", ""),
            "motif": winner.get("motif"),
            "motif_file": winner.get("motif_file"),
            "kmin": winner.get("kmin"),
            "kmax": winner.get("kmax"),
            "rmin": winner.get("rmin"),
            "e0_method": winner.get("e0_method"),
            "s02": calibration.get("s02"),
            "s02_err": calibration.get("s02_err"),
            "rf": calibration.get("rf"),
            "spread": calibration.get("spread"),
            "gate_failures": [],
        }
        row.update({
            "e0_ev": round(float(e0), 3),
            "current_source": source,
            "source_sha256": source_sha,
            "source_license": meta["source_license"],
            "source_committed": bool(provenance.get("committed")),
            "data_points": int(evidence["points"]),
            "energy_range_ev": [round(float(evidence["e_min"]), 3),
                                round(float(evidence["e_max"]), 3)],
            "post_edge_span_ev": round(post_edge_span, 3),
            "k_max_estimate": round(k_max, 2),
            "calibration_motif": winner.get("motif"),
            "attempt_status": winner.get("status"),
            "failure_reason": None,
            "failure_error": None,
            "gate_failures": [],
            "s02": calibration.get("s02"),
            "s02_err": calibration.get("s02_err"),
            "rf": calibration.get("rf"),
            "spread": calibration.get("spread"),
            "delta_e0": calibration.get("delta_e0"),
            "sigma2": calibration.get("sigma2"),
            "plateau": calibration.get("plateau"),
            "k_window": calibration.get("k_window"),
            "e0_method": calibration.get("e0_method"),
            "n_variables": calibration.get("n_variables"),
            "n_independent": calibration.get("n_independent"),
            "usable_for_s02": True,
            "pool_state": "resolved",
            "resolved_by": resolved_by,
        })
        return row

    # ---- Unresolved branch retained for future regressions; all five are resolved. ----
    attempt = attempts[0] if attempts else {}
    result = attempt.get("result") or {}
    provenance = attempt.get("provenance") or {}
    evidence = LEGACY_SOURCE_EVIDENCE[element]

    source = _normalize_path(
        provenance.get("source_path") or attempt.get("standard"))
    source_sha = str(provenance.get("source_sha256") or "").lower()
    source_path = ROOT / source
    if source_path.is_file() and source_sha:
        actual_sha = _sha256(source_path)
        if actual_sha != source_sha:
            raise SystemExit(
                f"{element} source sha256 mismatch: {source} actual {actual_sha}")

    e0 = result.get("e0")
    if e0 is None:
        e0 = attempt.get("manual_e0") or evidence["edge_e0"]
    post_edge_span = float(evidence["e_max"]) - float(e0)
    k_max = (math.sqrt(post_edge_span / K_CONVERSION)
             if post_edge_span > 0 else 0.0)

    row.update({
        "e0_ev": round(float(e0), 3),
        "current_source": source,
        "source_sha256": source_sha,
        "source_license": meta["source_license"],
        "source_committed": bool(provenance.get("committed")),
        "data_points": int(evidence["points"]),
        "energy_range_ev": [round(float(evidence["e_min"]), 3),
                            round(float(evidence["e_max"]), 3)],
        "post_edge_span_ev": round(post_edge_span, 3),
        "k_max_estimate": round(k_max, 2),
        "calibration_motif": attempt.get("motif"),
        "attempt_status": attempt.get("status"),
        "failure_reason": calibration.get("reason"),
        "failure_error": attempt.get("error"),
        "gate_failures": _gate_failures(attempt),
        "s02": calibration.get("s02"),
        "usable_for_s02": False,
        "pool_state": "quarantined",
    })
    return row


def build_pool() -> dict:
    elements = [build_element(element) for element in ELEMENTS]
    counts: dict[str, int] = {}
    for row in elements:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    state_counts: dict[str, int] = {}
    for row in elements:
        state_counts[row["pool_state"]] = (
            state_counts.get(row["pool_state"], 0) + 1)
    return {
        "schema_version": 2,
        "pool_id": "s02-standard-source-isolation",
        "generated_at": POOL_DATE,
        "generated_by": "tools/build_source_pool.py",
        "scope": (
            "T5 five-element source quarantine pool (historical audit and replacement admission); a replacement spectrum is marked resolved with resolved_by after passing the frozen gates, while the old spectrum stays in quarantined_legacy_source; no new S0^2 is produced and neither the static table nor gates change."
        ),
        "policy": gate_policy(),
        "user_classification_map": {
            "xanes_truncation_replace_spectrum": ["Rh", "Pd"],
            "phase_recalibration_oxide_baseline": ["Ce", "U"],
            "parameter_window_tuning": ["Ir"],
        },
        "elements_total": len(elements),
        "classification_counts": dict(sorted(counts.items())),
        "pool_state_counts": dict(sorted(state_counts.items())),
        "elements": elements,
    }


def _write_json_if_changed(path: Path, data: dict) -> bool:
    payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8")
    if path.is_file() and path.read_bytes() == payload:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(payload)
    return True


def _print_summary(data: dict) -> None:
    print(f"pool: {data['pool_id']}  elements={data['elements_total']}")
    for row in data["elements"]:
        print(f"  {row['element']:3s} {row['classification']:30s} "
              f"k_max={row['k_max_estimate']:5.2f}  "
              f"status={row['last_status']}  "
              f"usable={row['usable_for_s02']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify the S0^2 reference-spectrum quarantine pool")
    parser.add_argument("--check", action="store_true",
                        help="Only verify whether the existing index.json is current")
    parser.add_argument("--json", action="store_true",
                        help="Print the pool index to stdout")
    args = parser.parse_args(argv)

    data = build_pool()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    if args.check:
        if not POOL_INDEX.is_file():
            print(f"Missing {POOL_INDEX.relative_to(ROOT)}", file=sys.stderr)
            return 1
        stored = _load_json(POOL_INDEX)
        if stored != data:
            print("source_pool/index.json is stale; run "
                  "python tools/build_source_pool.py", file=sys.stderr)
            return 1
        _print_summary(data)
        print("OK: source pool index matches calibration artefacts and gate constants")
        return 0

    changed = _write_json_if_changed(POOL_INDEX, data)
    _print_summary(data)
    print(f"{'Updated' if changed else 'Unchanged'}: "
          f"{POOL_INDEX.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
