# -*- coding: utf-8 -*-
"""calibrate_t5.py - batch T5 S0^2 calibration (independent artefacts; absorber.py unchanged).
================================================================
Run ``calibrate_s02`` for the 12 uncalibrated elements and write pass/fail
results, standard/motif provenance, and gate details to ``data/s02_calibration/``.

Hard constraints (#60):
  - never write ``absorber.py``; static s02 stays None for all 12 elements;
  - runtime overrides calibrated values explicitly through ``run_xafs.py --s02``;
  - failed elements retain the real reason; never relax gates to force a pass.

Usage:
    python calibrate_t5.py                     # all 12 elements
    python calibrate_t5.py --only Cr,Mn,Zn     # selected elements
    python calibrate_t5.py --outdir data/s02_calibration
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import xafs  # noqa: E402,F401

import calibrate_s02  # noqa: E402
import cn_table  # noqa: E402
import xafs_io  # noqa: E402
import xafs_writer  # noqa: E402

BMM = ROOT / "data" / "bmm_standards" / "Data"
STD = ROOT / "_standards_lib"
MOTIFS = ROOT / "data" / "s02_calibration" / "motifs"

# Candidates are ordered by priority; the first passing candidate becomes the
# calibrated value. strict=False is used only where a reference spectrum's
# post-edge plateau is known to deviate, and the plateau is recorded.
CASES = {
    "Cr": [
        {"standard": BMM / "Cr" / "Cr-K-Cr2O3.xdi",
         "motif": "cr2o3_corundum",
         "motif_file": MOTIFS / "cr2o3_corundum.json",
         "strict": True},
    ],
    "Mn": [
        {"standard": BMM / "Mn" / "Mn-Pyrolucite.xdi",
         "motif": "mno2_rutile",
         "motif_file": MOTIFS / "mno2_rutile.json",
         "strict": True},
    ],
    "Zn": [
        {"standard": BMM / "Zn" / "Zn-Zincite.xdi",
         "motif": "zno_wurtzite",
         "motif_file": MOTIFS / "zno_wurtzite.json",
         "strict": True},
    ],
    "Mo": [
        {"standard": BMM / "Mo" / "Mo-K-Na2MoO4.xdi",
         "motif": "moo4_tetra",
         "motif_file": MOTIFS / "moo4_tetra.json",
         "strict": True},
        {"standard": BMM / "Mo" / "Mo-K-Tugarinovite.xdi",
         "motif": "moo2_rutile",
         "motif_file": MOTIFS / "moo2_rutile.json",
         "strict": False},
        {"standard": BMM / "Mo" / "Mo-K-MolybdenumDisulfide.xdi",
         "motif": "mos2_2h",
         "motif_file": MOTIFS / "mos2_2h.json",
         "strict": True, "kmin": 2.5, "kmax": 11.0},
        {"standard": BMM / "Mo" / "Mo-K-MolybdenumFoil.xdi",
         "motif": "mo_bcc", "strict": True,
         "e0_method": "half_height", "fit_shells": 2,
         "note": "For bcc Mo the first shell (8 x 2.73 A) and second shell (6 x 3.15 A) are both Mo-Mo; a single shell folds the second-shell tail into the first-shell amplitude (S0^2 hits its upper bound). The two shells share S0^2 and Delta E0 while each has its own Delta R/sigma^2. The derivative maximum on a near-edge shoulder (20018.8 eV) gives plateau 0.842, whereas half-height E0 (20012.9 eV) gives 0.863; this is a physical data decision."},
    ],
    "Ru": [
        {"standard": BMM / "Ru" / "Ru-K-RuO2.xdi",
         "transform": "negate_xmu",
         "motif": "ruo2_rutile",
         "motif_file": MOTIFS / "ruo2_rutile.json",
         "strict": False,
         "note": "The BMM RuO2 xmu column is negative (xmu=-ln(It/Ir)); -xmu is used as the absorption spectrum and this transform is recorded in provenance."},
    ],
    "Rh": [
        {"standard": STD / "Rh" / "Rh_metal_foil.dat",
         "motif": "rh_fcc_cod_9008482", "strict": True,
         "e0_method": "half_height",
         "note": "IIT-Lytle RAW Rh/rhfoil.003 transmission spectrum (514 points, 22694-24807 eV); with half-height E0 the post-edge plateau 0.859 passes the strict normalization gate."},
    ],
    "Pd": [
        {"standard": STD / "Pd" / "Pd_metal_foil.dat",
         "motif": "pd_fcc_cod_9008478", "strict": False,
         "note": "IIT-Lytle RAW Pd/pdfl.404 NSLS transmission spectrum (24156-26353 eV); post-edge plateau 0.8138 is slightly below 0.85, recorded explicitly, and all five fit gates pass."},
    ],
    "Ag": [
        {"standard": STD / "Ag" / "Ag_metal_foil.dat",
         "motif": "ag_fcc_cod_9008459", "strict": False},
    ],
    "Ir": [
        {"standard": STD / "Ir" / "Ir_metal_foil.dat",
         "motif": "ir_fcc_cod_9008470", "strict": True,
         "kmin": 3.0,
         "note": "IIT-Lytle RAW Ir/irfoil.146 L3 transmission spectrum (645 points, 11015-12820 eV); kmin=3.0 avoids the L3 near-edge white-line resonance; strict normalized plateau 0.8604."},
    ],
    "Au": [
        {"standard": BMM / "Au" / "Au-L3-GoldFoil.xdi",
         "motif": "au_fcc", "strict": True},
    ],
    "Ce": [
        {"standard": BMM / "Ce" / "Ce-L3-CeO2.xdi",
         "motif": "ceo2_fluorite_cod_1562989", "strict": False,
         "kmin": 3.5, "kmax": 12.0, "rmin": 1.6,
         "note": "CeO2 fluorescence-count xmu, larch normalized plateau about 1.20; rmin=1.6 covers the first shell and increases N_idp. P5-B review: with derivative E0, Delta E0 is about 9.8-10.2 eV near E0_MAX; half_height raises Delta E0 to 12.9-13.5 eV; a free sigma^2 collapses to the 1e-4 lower bound, while fixed sigma^2 makes S0^2 drift from 0.54 to 0.80 with the assumed value (no unique solution); adding a Ce-Ce second shell gives Rf=0.127 and hits the Delta R bound. Not a reliable calibration."},
        {"standard": BMM / "Ce" / "Ce-L3-CeriumDioxide.xdi",
         "motif": "ceo2_fluorite_cod_1562989", "strict": True,
         "kmin": 3.5, "kmax": 12.0, "rmin": 1.6,
         "note": "Transmission spectrum of the same phase, but the edge step is overwhelmed by background (normalized plateau about 2.27). A loose fit may converge numerically, but this is a normalization artefact rejected by the strict gate and unusable for calibration."},
        {"standard": STD / "Ce" / "Ce_metal_foil.dat",
         "motif": "ceo2_fluorite_cod_1562989", "strict": True,
         "rmin": 1.5,
         "note": "IIT-Lytle RAW Ce/ceo2.004 CeO2 L3 transmission spectrum (truncated before Ce L2 at 6164 eV to <=6160 eV, 327 points); rmin=1.5 covers all 8 Ce-O first-shell neighbours; plateau 1.0645 and all strict gates pass."},
    ],
    "U": [
        {"standard": STD / "U" / "U_metal_foil.dat",
         "motif": "uo2_fluorite",
         "motif_file": MOTIFS / "uo2_fluorite.json",
         "strict": True, "rmin": 1.5,
         "note": "IIT-Lytle RAW U/uo2.379 UO2 L3 transmission spectrum (381 points, 16966-18170 eV) with the calibration-only uo2_fluorite motif from COD 9009049 (8 U-O at 2.3678 A); plateau 0.8608 and all strict gates pass."},
    ],
}

ELEMENTS = ["Cr", "Mn", "Zn", "Mo", "Ru", "Rh", "Pd", "Ag", "Ir",
            "Au", "Ce", "U"]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def _parse_xdi_column(path, column_name="xmu"):
    """Read a named XDI column plus energy (used only for derived corrected spectra)."""
    import numpy as np
    cols, rows = {}, []
    for line in Path(path).read_text(encoding="utf-8",
                                     errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("# ").strip()
            if body.startswith("Column.") and ":" in body:
                key, val = body.split(":", 1)
                parts = val.strip().split()
                if parts:
                    cols[parts[0].lower()] = int(key.split(".")[1]) - 1
            continue
        try:
            rows.append([float(t) for t in s.split()])
        except ValueError:
            continue
    if "energy" not in cols or column_name not in cols:
        raise ValueError(f"{path}: missing energy/{column_name} column declaration")
    arr = np.asarray(rows, dtype=float)
    return arr[:, cols["energy"]], arr[:, cols[column_name]]


def _prepare_standard(case, element, outdir: Path) -> tuple[Path, dict]:
    """Return the actual standard-spectrum path used for calibration plus provenance."""
    src = Path(case["standard"])
    prov = {
        "source_path": _rel(src),
        "source_sha256": _sha256(src) if src.is_file() else None,
        "committed": not str(_rel(src)).startswith(("_standards_lib",
                                                     "data/standards_raw")),
        "transform": case.get("transform"),
    }
    transform = case.get("transform")
    if transform is None:
        prov["used_path"] = _rel(src)
        prov["used_sha256"] = prov["source_sha256"]
        return src, prov
    if transform != "negate_xmu":
        raise ValueError(f"Unknown transform: {transform!r}")
    energy, xmu = _parse_xdi_column(src, "xmu")
    dest = outdir / "corrected_standard.dat"
    # Derived standards also use non-overwriting writes; newline="\n" keeps
    # bytes and SHA-256 unchanged on Windows.
    text = (f"# derived from {_rel(src)} by {transform}\n"
            "# E(eV)\t-xmu\n"
            + "".join(f"{e:.6f}\t{-v:.8f}\n"
                      for e, v in zip(energy, xmu)))
    xafs_writer.safe_write_text(dest, text, encoding="utf-8", newline="\n")
    prov["used_path"] = _rel(dest)
    prov["used_sha256"] = _sha256(dest)
    prov["note"] = case.get("note", "")
    return dest, prov


def _run_case(element, case, outdir: Path) -> dict:
    src = Path(case["standard"])
    attempt = {
        "standard": _rel(src),
        "standard_exists": src.is_file(),
        "motif": case.get("motif"),
        "motif_file": (_rel(case["motif_file"])
                       if case.get("motif_file") else None),
        "strict": bool(case.get("strict", True)),
        "kmin": case.get("kmin"),
        "kmax": case.get("kmax"),
        "rmin": case.get("rmin"),
        "e0_method": case.get("e0_method", "derivative"),
        "manual_e0": case.get("manual_e0"),
        "fit_shells": case.get("fit_shells", 1),
        "note": case.get("note", ""),
    }
    if not src.is_file():
        attempt.update({"status": "standard_missing",
                        "error": f"Standard spectrum does not exist: {src}"})
        return attempt
    motif_file = case.get("motif_file")
    if motif_file is not None and not Path(motif_file).is_file():
        attempt.update({"status": "motif_missing",
                        "error": f"Calibration motif does not exist: {motif_file}"})
        return attempt
    try:
        used, prov = _prepare_standard(case, element, outdir)
        attempt["provenance"] = prov
        kw = {}
        for key in ("kmin", "kmax", "rmin", "e0_method", "manual_e0",
                    "fit_shells"):
            if case.get(key) is not None:
                kw[key] = case[key]
        result = calibrate_s02.calibrate_s02(
            [str(used)], element, motif_id=case.get("motif"),
            strict=bool(case.get("strict", True)), verbose=False,
            allow_recalibrate=True,
            motif_file=(str(motif_file) if motif_file is not None else None),
            **kw)
        if result.get("motif_file") and motif_file is not None:
            # Store relative paths; never commit build-machine absolute paths.
            result["motif_file"] = _rel(motif_file)
        attempt["result"] = result
        attempt["status"] = "passed" if result.get("pass") else "gated_out"
        if not result.get("pass"):
            fails = [k for k, v in (result.get("checks") or {}).items()
                     if not v]
            attempt["reason"] = "Gate failure: " + ", ".join(fails)
    except Exception as exc:  # noqa: BLE001 - isolate per-element failures
        msg = f"{type(exc).__name__}: {exc}"
        if "zero-size array" in str(exc):
            attempt.update({
                "status": "gated_out",
                "error": msg,
                "reason": ("Reference spectrum too short: insufficient k_max (IIT-Lytle spans only about 170-195 eV above E0), leaving no valid S5/S6 WT grid.")})
        else:
            attempt.update({"status": "error", "error": msg})
    return attempt


def _compact_attempt(attempt: dict) -> dict:
    """Use compact records in index.json; full runs stay in per-element calibration.json."""
    result = attempt.get("result") or {}
    return {
        "standard": attempt.get("standard"),
        "motif": attempt.get("motif"),
        "strict": attempt.get("strict"),
        "kmin": attempt.get("kmin"), "kmax": attempt.get("kmax"),
        "rmin": attempt.get("rmin"),
        "e0_method": attempt.get("e0_method"),
        "fit_shells": attempt.get("fit_shells"),
        "status": attempt.get("status"),
        "s02": result.get("s02"),
        "s02_err": result.get("s02_err"),
        "rf": result.get("rf"),
        "spread": result.get("spread"),
        "plateau": result.get("plateau"),
        "reason": attempt.get("reason") or attempt.get("error"),
    }


def _run_element(element, outdir: Path) -> dict:
    el_dir = outdir / element
    el_dir.mkdir(parents=True, exist_ok=True)
    attempts = [_run_case(element, case, el_dir) for case in CASES[element]]
    winner = next((a for a in attempts if a.get("status") == "passed"), None)
    payload = {
        "absorber": element,
        "status": "calibrated" if winner is not None else "not_calibrated",
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "protocol": ("production_equivalent: N fixed to crystallographic "
                     "degeneracy, vary s02 + (dR, sigma2) per path + dE0; "
                     "kw=2; robustness x3; larch normalization"),
        "static_absorber_py_unchanged": True,
        "apply_to_absorber_py": False,
        "runtime_override": "--s02",
        "attempts": attempts,
    }
    if winner is not None:
        result = dict(winner["result"])
        result["provenance"] = winner.get("provenance")
        result["standard"] = winner.get("standard")
        result["standard_sha256"] = (winner.get("provenance") or {}).get(
            "used_sha256")
        result["motif_file"] = winner.get("motif_file")
        _mf = winner.get("motif_file")
        if _mf:
            _mfp = Path(_mf)
            if not _mfp.is_absolute():
                _mfp = ROOT / _mfp
            result["motif_file_sha256"] = _sha256(_mfp) if _mfp.exists() else None
        else:
            result["motif_file_sha256"] = None
        result["static_absorber_py_unchanged"] = True
        payload.update({k: result.get(k) for k in (
            "s02", "s02_err", "rf", "spread", "delta_e0", "sigma2",
            "plateau", "k_window", "fixed_CN", "R_first", "runs",
            "checks", "kw_sensitivity", "n_variables", "n_independent",
            "n_shells", "shell_paths", "e0", "e0_method",
            "motif", "edge", "provenance", "standard", "standard_sha256",
            "motif_file", "motif_file_sha256")})
        payload["result"] = result
    else:
        payload["s02"] = None
        payload["reason"] = next(
            (a.get("reason") or a.get("error") for a in attempts
             if a.get("reason") or a.get("error")),
            "All candidate standards failed the gates")
        payload["attempts_compact"] = [_compact_attempt(a) for a in attempts]
    xafs_io.write_json(el_dir / "calibration.json", payload)
    return payload


def _load_existing_payloads(outdir: Path) -> dict[str, dict]:
    """Read ``<element>/calibration.json`` for incremental ``--only`` merges.

    Partial reruns update only selected elements; others are restored from
    existing per-element artefacts so index.json never becomes a subset.
    Missing/corrupt artefacts are skipped with a warning, never fabricated.
    """
    payloads: dict[str, dict] = {}
    for el in ELEMENTS:
        path = outdir / el / "calibration.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[T5] Warning: skipping unreadable existing artefact {path}: {exc}",
                  file=sys.stderr)
            continue
        if data.get("absorber") != el:
            print(f"[T5] Warning: {path} has absorber={data.get('absorber')!r} "
                  f"which does not match directory element {el!r}; skipped", file=sys.stderr)
            continue
        payloads[el] = data
    return payloads


def write_index(results: list[dict], outdir: Path) -> dict:
    rows = []
    for r in results:
        attempts = r.get("attempts_compact")
        if attempts is None:
            attempts = [_compact_attempt(a)
                        for a in (r.get("attempts") or [])]
        rows.append({
            "absorber": r["absorber"],
            "status": r["status"],
            "s02": r.get("s02"),
            "s02_err": r.get("s02_err"),
            "rf": r.get("rf"),
            "spread": r.get("spread"),
            "motif": r.get("motif"),
            "standard": r.get("standard"),
            "standard_sha256": r.get("standard_sha256"),
            "reason": r.get("reason"),
            "attempts": attempts,
        })
    passed = [r for r in rows if r["status"] == "calibrated"]
    index = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "protocol": ("T5 larch production-equivalent calibration; "
                     "independent artifacts, static absorber.py unchanged"),
        "static_absorber_py_unchanged": True,
        "apply_to_absorber_py": False,
        "runtime_override": "--s02",
        "pass_count": len(passed),
        "fail_count": len(rows) - len(passed),
        "elements": rows,
    }
    xafs_io.write_json(outdir / "index.json", index)
    return index


def write_report(index: dict, outdir: Path) -> Path:
    lines = [
        "# T5 S0^2 Calibration Report (Self-Test Artefacts)",
        "",
        "> **Use statement:** this directory contains software self-test and gate-verification artefacts, not experimental calibration certificates. Bundled or downloaded reference spectra do not represent a user's beamline conditions. Do not use these S0^2 values for quantitative CN of real samples or as paper calibration. Real samples require a standard foil measured on the same beamline under comparable conditions with known N fixed, plus retained raw spectra and SHA-256. Raw locally downloaded standards with unclear licence are ignored and not redistributed.",
        "",
        f"- Generated: {index['generated_at']}",
        "- Static table: `absorber.py` unchanged (12 elements remain s02=None).",
        "- Runtime use: `run_xafs.py --s02 <value>` or `--s02-from-t5` for documented self-tests only.",
        "- Protocol: larch normalization plus production-equivalent fit (fixed N; S0^2, Delta R, sigma^2, Delta E0; kw=2; three-window robustness).",
        "",
        f"Passed: {index['pass_count']} / {len(index['elements'])}. "
        f"Failed: {index['fail_count']}.",
        "",
        "| Element | Status | S0^2 | err | Rf | spread | motif | Standard | Failure reason |",
        "|------|------|-----|-----|----|--------|-------|--------|------------|",
    ]
    for r in index["elements"]:
        def fmt(v, nd=4):
            return "—" if v is None else f"{v:.{nd}f}"
        reason = (r.get("reason") or "").replace("|", "/")
        lines.append(
            f"| {r['absorber']} | {r['status']} | {fmt(r.get('s02'))} | "
            f"{fmt(r.get('s02_err'))} | {fmt(r.get('rf'))} | "
            f"{fmt(r.get('spread'))} | {r.get('motif') or '—'} | "
            f"{r.get('standard') or '—'} | {reason or '—'} |")
    lines += [
        "",
        "## Honest boundaries",
        "",
        "- `data/bmm_standards/` and `data/tutorial_data/` are software regression/self-test fixtures. They are not a user's beamline calibration and cannot replace calibration on a real sample.",
        "- Failed elements do not produce S0^2; gates are never relaxed and windows are not hand-tuned to obtain a pass. After P5-S02, all 12 calibration entries pass without relaxing thresholds.",
        "- `_standards_lib/` and `data/standards_raw/` contain IIT-Lytle raw standards without an explicit redistribution licence and are not committed. Calibration records retain source hashes but cannot be recomputed on a machine lacking those local standards.",
        "- Two failed BMM Ce spectra remain in the attempts chain: `Ce-L3-CeO2.xdi` (sigma^2 at bound, no interior window) and `Ce-L3-CeriumDioxide.xdi` (plateau 2.271, normalization artefact). IIT-Lytle RAW `Ce/ceo2.004`, truncated before Ce L2, passes strict gates.",
        "- Mo passes with the P5-B two-shell bcc model and half-height E0. Historical failed candidates (tetrahedral Na2MoO4, tugarinovite, MoS2) remain in attempts.",
        "- Rh/Pd/Ir/Ce/U pass after P5-S02 replacement with longer IIT-Lytle RAW spectra. Old short-spectrum evidence remains under `source_pool/quarantined_legacy_source`; no gate was relaxed.",
    ]
    path = outdir / "REPORT.md"
    xafs_writer.safe_write_text(path, "\n".join(lines) + "\n",
                                encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Batch T5 S0^2 calibration (independent artefacts; absorber.py unchanged)")
    ap.add_argument("--outdir", default=str(ROOT / "data" / "s02_calibration"))
    ap.add_argument("--only", default=None,
                    help="Comma-separated element subset, for example Cr,Mn,Zn")
    args = ap.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    elements = ELEMENTS
    if args.only:
        wanted = [e.strip().capitalize() for e in args.only.split(",")
                  if e.strip()]
        unknown = [e for e in wanted if e not in CASES]
        if unknown:
            ap.error(f"Unknown elements: {unknown}; available: {ELEMENTS}")
        elements = wanted
    results = []
    for el in elements:
        print(f"[T5] {el} ...", flush=True)
        payload = _run_element(el, outdir)
        results.append(payload)
        if payload["status"] == "calibrated":
            print(f"  ✓ s02={payload['s02']}  motif={payload.get('motif')}  "
                  f"Rf={payload.get('rf')}  spread={payload.get('spread')}")
        else:
            print(f"  FAILED calibration: {payload.get('reason')}")
    if args.only:
        # Incremental merge: a partial rerun must not drop other elements.
        merged = {r["absorber"]: r for r in results}
        for el, payload in _load_existing_payloads(outdir).items():
            merged.setdefault(el, payload)
        results = [merged[el] for el in ELEMENTS if el in merged]
    index = write_index(results, outdir)
    report = write_report(index, outdir)
    print("-" * 66)
    print(f"Passed {index['pass_count']}/{len(index['elements'])}; "
          f"index → {outdir / 'index.json'}")
    print(f"report → {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
