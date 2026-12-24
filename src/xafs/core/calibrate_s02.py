# -*- coding: utf-8 -*-
"""calibrate_s02.py -- Calibrate S₀² from metal foil reference standards (new-element onboarding step 2).

Physics:
    Because χ(k) scales as S₀²·N·F(k)·..., fixing N to the known crystallographic degeneracy of a reference foil and refining S₀² (with ΔR, σ², and global ΔE₀) determines the pipeline-relative amplitude reduction factor S₀².

Boundaries and gates:
    - S₀² is specific to this pipeline's normalization/path conventions and is not universally transferable across pipelines.
    - Pass gates: S₀² ∈ [0.4, 1.15], s02_err < 0.12 (IFEFFIT N_idp-scaled formal uncertainty), Rf ≤ 0.12, |ΔE₀| < 10 eV, n_var < N_idp per window, and cross-window S₀² spread ≤ 0.05 across 3 windows.
    - k-weight sensitivity (kw = 1, 3) is recorded diagnostically only; kw = 2 is the production standard.
    - Crystal phase (hcp/fcc/bcc) is an assumption overridable via --motif. Existing calibrated values in absorber.py are protected unless --force is passed.

Default foil motif mapping: Fe->fe_bcc, Co->co_hcp, Ni->ni_fcc, Cu->cu_fcc, Pt->pt_fcc.
"""
from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path

import numpy as np

import absorber as absorber_mod
import artemis
import structure_lib
import xafs_fit
import xafs_io
import xafs_pipeline
from xafs_core import XAFSError, XAFSConfigError, XAFSDataError


S02_PASS = (0.4, 1.15)
S02_ERR_MAX = 0.12
RF_MAX = 0.12
E0_MAX = 10.0

WINDOW_FRACS = (0.12, 0.18, 0.26)
WINDOW_SPREAD_MAX = 0.05
DELTAR_LIM_CAL = (-0.03, 0.03)

DEFAULT_MOTIF = {
    "Fe": "fe_bcc", "Co": "co_hcp", "Ni": "ni_fcc", "Cu": "cu_fcc",
    "Pt": "pt_fcc", "Au": "au_fcc", "Mo": "mo_bcc", "Cr": "cr_bcc",
    "Zn": "zn_hcp",
}




T5_STATIC_LOCKED = frozenset({
    "Cr", "Mn", "Zn", "Mo", "Ru", "Rh", "Pd", "Ag", "Ir", "Au", "Ce", "U",
})


def load_motif_json(path, absorber_symbol: str) -> structure_lib.Motif:
    """Load a calibration-only motif JSON without modifying ``_structure_lib``.

    The JSON must include expanded ``sites`` so ``ensure_feff`` uses those coordinates directly without generating CIF files into the production motif library. ``shell_expect`` is optional but recommended for manual first-shell verification.
    """
    import json
    p = Path(path)
    if not p.is_file():
        raise XAFSDataError("CAL", f"Calibration motif file does not exist: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise XAFSDataError("CAL", f"{p}: JSON parse failed: {exc}") from exc
    motif = structure_lib.Motif.from_json(payload)
    if motif.absorber.capitalize() != absorber_symbol.capitalize():
        raise XAFSDataError(
            "CAL", f"{p}: motif absorber={motif.absorber!r} and "
                   f"--absorber={absorber_symbol!r} are inconsistent")
    if not motif.sites:
        raise XAFSDataError(
            "CAL", f"{p}: calibration-only motif must contain expanded sites; "
                   f"expand_full cannot be called in the calibration path (it writes production _cif)")
    return motif


def _resolve_motif(cfg, motif_id: str | None, motif_file=None):
    """Resolve the calibration motif in priority order: motif_file > explicit --motif > DEFAULT_MOTIF > library lookup.

    Separates error messages for an empty library vs a missing entry to guide new-element onboarding.
    """
    if motif_file is not None:
        motif = load_motif_json(motif_file, cfg.symbol)
        if motif_id is not None and motif.id != motif_id:
            raise XAFSDataError(
                "CAL", f"--motif={motif_id!r} and --motif-file "
                       f"id={motif.id!r} are inconsistent")
        return motif
    mid = motif_id or DEFAULT_MOTIF.get(cfg.symbol)
    library = structure_lib.load_library(cfg.symbol)
    if not library:
        raise XAFSDataError(
            "CAL", f"{cfg.symbol} motif library is empty (_structure_lib/"
                   f"{cfg.symbol}/ missing); register a metal-foil seed motif first "
                   f"(first shell N=12, fcc/hcp/bcc); see "
                   f"Fe/Co/Ni/Cu examples in _structure_lib/build_seed.py")
    motif = next((m for m in library if m.id == mid), None)
    if motif is None:
        raise XAFSDataError(
            "CAL", f"{cfg.symbol} has no motif {mid!r} (library: "
                   f"{[m.id for m in library]}); metal-foil calibration needs a seed motif "
                   f"for this phase (first shell N=12, fcc/hcp/bcc), or "
                   f"specify --motif explicitly")
    return motif


def calibrate_s02(files, absorber_symbol: str, motif_id: str | None = None,
                  kmin: float | None = None, kmax: float | None = None,
                  s02_start: float = 0.85, strict: bool = True,
                  verbose: bool = True,
                  allow_recalibrate: bool = False,
                  motif_file=None, rmin: float | None = None,
                  e0_method: str = "derivative",
                  manual_e0: float | None = None,
                  fit_shells: int = 1) -> dict:
    """Calibrate S₀² from reference foil data without modifying absorber.py (see ``apply_s02`` to write back).

    Args:
        motif_file: Calibration-only motif JSON with expanded sites (e.g., oxide/compound standards, isolated from _structure_lib).
        rmin: Explicit lower R-window bound when close first shells (e.g., CeO₂) need more independent points.
        e0_method / manual_e0: E₀ determination method passed through to S2 (e.g., ``half_height`` when bcc shoulders distort the derivative peak).
        fit_shells: Number of shells co-fitted (default 1; set 2 for bcc metals whose closely spaced first and second shells share S₀²/ΔE₀).
    """
    cfg = absorber_mod.get_absorber(absorber_symbol)
    if cfg.s02 is not None and not allow_recalibrate:
        raise XAFSConfigError(
            "CAL", f"{cfg.symbol} already has calibrated value {cfg.s02}; recalibration is explicit "
                   f"and requires --force or editing absorber.py before rerunning")
    res = xafs_pipeline.process_sample(list(files), absorber=cfg.symbol,
                                       strict=strict, verbose=verbose,
                                       e0_method=e0_method,
                                       manual_e0=manual_e0)
    kmin = res.ft.kmin if kmin is None else kmin
    kmax_limit = float(absorber_mod.effective_kmax_limit(cfg.symbol))
    kmax_req = kmax_limit if kmax is None else float(kmax)
    kmax = min(float(res.ft.kmax), kmax_req, kmax_limit)

    motif = _resolve_motif(cfg, motif_id, motif_file=motif_file)

    plan = xafs_fit.select_shell_paths(
        motif, edge=cfg.edge, kmin=kmin, kmax=kmax, rmin=rmin)
    if len(plan["shells"]) < 1:
        raise XAFSDataError("CAL", f"{motif.id}: no first-shell paths")
    n_shells = max(1, int(fit_shells))
    if n_shells > len(plan["files"]):
        raise XAFSDataError(
            "CAL", f"{motif.id}: requested {n_shells} shells, but information/path budget allows only "
                   f"{len(plan['files'])} shells")
    first = plan["shells"][0]
    fit_files = plan["files"][:n_shells]
    fit_degens = plan["degens"][:n_shells]
    fit_labels = plan["labels"][:n_shells]
    upper_reff = plan["shells"][n_shells - 1]["reff"]






    runs = []
    for frac in WINDOW_FRACS:
        r_fit = (plan["rmin"], upper_reff + frac)
        fit = artemis.fit_r_space(
            res.chi_k, res.ft, fit_files,
            rmin=r_fit[0], rmax=r_fit[1], kmin=kmin, kmax=kmax,
            kweight=res.ft.kweight,
            s02=s02_start, vary_delta_e0=True, vary_n=False, vary_s02=True,
            deltar_lim=DELTAR_LIM_CAL,
            path_degen=fit_degens, path_labels=fit_labels)
        p0 = fit.paths[0]
        s02_err_std = artemis.nidp_scaled_error(
            fit.s02_err, getattr(fit, "nidp_scale_factor", None))
        s2_at_bound = any(bool(getattr(p, "sigma2_at_bound", False))
                          for p in fit.paths)
        run = {"r_window": [round(r_fit[0], 3), round(r_fit[1], 3)],
               "s02": round(float(fit.s02), 4),
               "s02_err": round(float(s02_err_std), 4),
               "s02_err_grid": round(float(fit.s02_err), 4),
               "nidp_scale_factor": (None if getattr(fit, "nidp_scale_factor", None) is None
                                     else round(float(fit.nidp_scale_factor), 4)),
               "rf": round(float(fit.r_factor), 4),
               "delta_e0": round(float(fit.delta_e0), 2),
               "sigma2": round(float(p0.sigma2), 4),
               "delta_r": round(float(p0.delta_r), 4),
               "sigma2_at_bound": s2_at_bound,
               "paths": [{"label": p.label,
                          "degen": round(float(p.degeneracy), 1),
                          "sigma2": round(float(p.sigma2), 4),
                          "delta_r": round(float(p.delta_r), 4),
                          "sigma2_at_bound": bool(
                              getattr(p, "sigma2_at_bound", False))}
                         for p in fit.paths],
               "interior": (s02_err_std is not None and
                            S02_PASS[0] < float(fit.s02) < S02_PASS[1] and
                            float(s02_err_std) < S02_ERR_MAX and
                            float(fit.r_factor) <= RF_MAX and
                            abs(float(fit.delta_e0)) < E0_MAX and
                            not s2_at_bound and
                            fit.n_variables < fit.n_independent)}
        runs.append(run)

    good = [r for r in runs if r["interior"]]
    s02_values = [r["s02"] for r in good]
    spread = (max(s02_values) - min(s02_values)) if len(s02_values) >= 2 \
        else float("nan")
    s02_final = (float(np.median(s02_values)) if s02_values else None)
    s02_err_final = max(r["s02_err"] for r in good) if good else None
    rf_final = max(r["rf"] for r in good) if good else None



    kw_diag = {}
    for kw_probe in (1, 3):
        try:
            r_fit = (plan["rmin"], upper_reff + 0.18)
            f_kw = artemis.fit_r_space(
                res.chi_k, res.ft, fit_files,
                rmin=r_fit[0], rmax=r_fit[1], kmin=kmin, kmax=kmax,
                kweight=kw_probe, s02=s02_start,
                vary_delta_e0=True, vary_n=False, vary_s02=True,
                deltar_lim=DELTAR_LIM_CAL,
                path_degen=fit_degens, path_labels=fit_labels)
            kw_diag[str(kw_probe)] = {
                "s02": round(float(f_kw.s02), 4),
                "rf": round(float(f_kw.r_factor), 4),
                "delta_e0": round(float(f_kw.delta_e0), 2)}
        except XAFSError as exc:
            kw_diag[str(kw_probe)] = {"error": str(exc)}


    k_arr = np.asarray(getattr(res.chi_k, "k", []), dtype=float)
    k_arr = k_arr[np.isfinite(k_arr)]
    if k_arr.size:
        k_support_min = float(np.min(k_arr))
        k_support_max = float(np.max(k_arr))
        kmin_eff = max(float(kmin), k_support_min)
        kmax_eff = min(float(kmax), k_support_max)
    else:
        kmin_eff, kmax_eff = float(kmin), float(kmax)
    n_idp_ref = artemis.independent_points(kmin_eff, kmax_eff, plan["rmin"],
                                           upper_reff + 0.18)

    out = {
        "absorber": cfg.symbol, "edge": cfg.edge, "motif": motif.id,
        "motif_file": (str(motif_file) if motif_file is not None else None),
        "fixed_CN": first["degen"], "R_first": first["reff"],
        "n_shells": n_shells,
        "shell_paths": [{"label": s["label"], "scatterer": s["scatterer"],
                         "reff": s["reff"], "degen": s["degen"]}
                        for s in plan["shells"][:n_shells]],
        "e0_method": res.e0.get("e0_method"),
        "e0": round(float(res.e0.get("e0_sample")), 4),
        "k_window": [round(kmin, 3), round(kmax, 3)],
        "protocol": (f"production_equivalent: {n_shells}-shell, N fixed to "
                     f"crystallographic degeneracy, vary s02 + "
                     f"(dR, sigma2) per path + dE0; kw=2; robustness x3"),
        "error_convention": "ifeffit_nidp_scaled",
        "runs": runs,
        "s02": (round(s02_final, 4) if s02_final is not None else None),
        "s02_err": (round(s02_err_final, 4) if s02_err_final is not None
                    else None),
        "rf": (round(rf_final, 4) if rf_final is not None else None),
        "spread": round(spread, 4) if spread == spread else None,
        "delta_e0": good[-1]["delta_e0"] if good else None,
        "sigma2": good[-1]["sigma2"] if good else None,
        "n_variables": 2 + 2 * n_shells, "n_independent": round(float(n_idp_ref), 2),
        "plateau": round(float(res.norm.plateau), 4),
        "rbkg_choice": res.rbkg.get("rbkg"),
        "kw_sensitivity": kw_diag,
    }
    checks = {
        "window_runs_interior": len(good) == len(WINDOW_FRACS),
        "s02_in_range": out["s02"] is not None
                        and S02_PASS[0] <= out["s02"] <= S02_PASS[1],
        "s02_err_ok": out["s02_err"] is not None
                      and out["s02_err"] < S02_ERR_MAX,
        "window_spread_ok": (out["spread"] is not None
                             and out["spread"] <= WINDOW_SPREAD_MAX),
        "sigma2_not_at_bound": not any(r["sigma2_at_bound"] for r in runs),
    }
    out["checks"] = checks
    out["pass"] = all(checks.values())
    if verbose:
        print(f"  [CAL] {motif.id} first-shell N={first['degen']:.0f} fixed, "
              f"production-equivalent fit x{len(WINDOW_FRACS)} windows, k in [{kmin:.1f},{kmax:.1f}]")
        for r in runs:
            tag = "✓" if r["interior"] else "✗"
            print(f"        {tag} rmax={r['r_window'][1]:.2f}: "
                  f"s02={r['s02']:.4f}±{r['s02_err']:.4f} rf={r['rf']:.4f} "
                  f"ΔE₀={r['delta_e0']:+.2f} σ²={r['sigma2']:.4f} ΔR={r['delta_r']:+.4f}")
        print(f"        median S0^2 = {out['s02']} +/- current {out['s02_err']} (maximum)"
              f"  window spread {out['spread']}")
        for kprobe, d in kw_diag.items():
            if "error" in d:
                print(f"        kw={kprobe}: {d['error']}")
            else:
                print(f"        kw={kprobe}: s02={d['s02']} rf={d['rf']} "
                      f"Delta E0={d['delta_e0']:+.1f} (diagnostic)")
        for k, v in checks.items():
            print(f"        {'✓' if v else '✗'} {k}")
        print("       ", "Calibration passed" if out["pass"] else "Calibration failed; absorber.py not modified")
    return out


def certificate_qualifies(payload: dict) -> tuple[bool, list[str]]:
    """Independently re-verify whether a T5 calibration certificate satisfies current protocol gates.

    Does not trust cached ``status``/``pass``/``checks``/``interior`` booleans in the file. Instead, recomputes per-run interior flags, all five checks, and aggregated S₀² directly from the raw recorded metrics using current calibration constants (RF_MAX=0.12, E0_MAX=10.0, S02_PASS=(0.4, 1.15), WINDOW_SPREAD_MAX=0.05; distinct from production fit gates).

    Returns:
        Tuple ``(qualified: bool, failure_reasons: list[str])``.
    """
    from math import isfinite

    def finite(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            return isfinite(value)
        except OverflowError:
            return False

    def window(value):
        return (isinstance(value, list) and len(value) == 2
                and all(finite(x) for x in value) and 0 <= value[0] < value[1])

    reasons: list[str] = []
    if not isinstance(payload, dict):
        return False, ["certificate is not a dictionary"]
    if not isinstance(payload.get("absorber"), str) or not payload["absorber"].strip():
        return False, ["certificate lacks a valid absorber element identifier"]
    if not isinstance(payload.get("edge"), str) or not payload["edge"].strip():
        return False, ["certificate lacks a valid absorption-edge identifier"]
    if not isinstance(payload.get("protocol"), str) or not payload["protocol"].strip():
        return False, ["certificate lacks a protocol description"]
    e0_method = payload.get("e0_method")
    if e0_method is not None and e0_method not in ("derivative", "half_height", "manual"):
        return False, [f"certificate e0_method={e0_method!r} is invalid"]
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) != len(WINDOW_FRACS):
        n = len(runs) if isinstance(runs, list) else "not a list"
        return False, [f"runs count={n} != protocol window count {len(WINDOW_FRACS)}"]
    if not all(isinstance(r, dict) for r in runs):
        return False, ["run raw record is not a dictionary"]
    kw = payload.get("k_window")
    if not window(kw):
        return False, ["k_window missing/non-finite/non-increasing"]
    n_shells = payload.get("n_shells")
    if isinstance(n_shells, bool) or not isinstance(n_shells, int) or n_shells <= 0:
        return False, ["n_shells must be a positive integer"]
    nvar = 2 * n_shells + 2
    recorded_nvar = payload.get("n_variables")
    if (not finite(recorded_nvar) or recorded_nvar <= 0
            or recorded_nvar != int(recorded_nvar) or recorded_nvar != nvar):
        return False, [f"n_variables disagrees with protocol 2*n_shells+2={nvar}"]
    shells = payload.get("shell_paths")
    if not isinstance(shells, list) or len(shells) != n_shells:
        return False, ["shell_paths count disagrees with n_shells"]
    labels = set()
    previous_reff = 0.0
    for i, shell in enumerate(shells):
        if (not isinstance(shell, dict)
                or not isinstance(shell.get("label"), str) or not shell["label"].strip()
                or not isinstance(shell.get("scatterer"), str) or not shell["scatterer"].strip()
                or not finite(shell.get("reff")) or shell["reff"] <= previous_reff
                or not finite(shell.get("degen")) or shell["degen"] <= 0
                or shell["label"] in labels):
            return False, [f"shell_paths[{i}] identity/geometry/degeneracy invalid"]
        labels.add(shell["label"])
        previous_reff = shell["reff"]
    if not finite(payload.get("n_independent")) or payload["n_independent"] <= 0:
        reasons.append("n_independent missing/non-finite/non-positive")
    first_rw = runs[0].get("r_window")
    if not window(first_rw):
        return False, ["run0 r_window invalid"]
    r_lower = round(first_rw[0], 3)



    good = []
    for i, r in enumerate(runs):
        if (not all(finite(r.get(key)) for key in
                    ("s02", "s02_err", "rf", "delta_e0", "sigma2", "delta_r"))
                or any(r[key] < 0 for key in ("s02_err", "rf", "sigma2"))
                or not isinstance(r.get("sigma2_at_bound"), bool)):
            reasons.append(f"run{i} raw indicator missing/non-finite/invalid negative")
            continue
        s02, err, rf, de0 = (float(r[key]) for key in
                             ("s02", "s02_err", "rf", "delta_e0"))
        rw = r.get("r_window")
        if not window(rw):
            reasons.append(f"run{i} r_window invalid")
            continue

        expected_rw = [r_lower, round(shells[-1]["reff"] + WINDOW_FRACS[i], 3)]
        if [round(x, 3) for x in rw] != expected_rw:
            reasons.append(f"run{i} r_window={rw} disagrees with protocol window {expected_rw}")
            continue
        paths = r.get("paths")
        if not isinstance(paths, list) or len(paths) != n_shells:
            reasons.append(f"run{i} paths count disagrees with n_shells")
            continue
        valid_paths = True
        for j, (path, shell) in enumerate(zip(paths, shells)):
            if (not isinstance(path, dict) or path.get("label") != shell["label"]
                    or not finite(path.get("degen"))
                    or path["degen"] != round(float(shell["degen"]), 1)
                    or not finite(path.get("sigma2")) or path["sigma2"] <= 5e-4
                    or not finite(path.get("delta_r"))
                    or not isinstance(path.get("sigma2_at_bound"), bool)):
                reasons.append(f"run{i} paths[{j}] identity/degeneracy/raw indicator invalid")
                valid_paths = False
        if not valid_paths:
            continue
        if any(r[key] != paths[0][key] for key in ("sigma2", "delta_r")):
            reasons.append(f"run{i} first-shell raw indicator disagrees with paths[0]")
            continue
        s2b = r["sigma2_at_bound"] or any(p["sigma2_at_bound"] for p in paths)
        nidp = artemis.independent_points(kw[0], kw[1], rw[0], rw[1])
        if (S02_PASS[0] < s02 < S02_PASS[1] and err < S02_ERR_MAX
                and rf <= RF_MAX and abs(de0) < E0_MAX and not s2b
                and finite(nidp) and nvar < nidp):
            good.append(r)
        else:
            reasons.append(
                f"run{i} failed current interior gate (s02={s02}, err={err}, "
                f"rf={rf}, Delta E0={de0}, sigma^2_at_bound={s2b}, "
                f"Nvar={nvar}, Nidp={nidp:.2f})")



    if good:
        vals = [float(r["s02"]) for r in good]
        s02_med = round(float(np.median(vals)), 4)
        err_max = round(max(float(r["s02_err"]) for r in good), 4)
        rf_max = round(max(float(r["rf"]) for r in good), 4)
        spread = round(max(vals) - min(vals), 4) if len(vals) >= 2 else None
        de0_last = good[-1]["delta_e0"]
        sigma2_last = good[-1]["sigma2"]
    else:
        s02_med = err_max = rf_max = spread = de0_last = sigma2_last = None

    checks = {
        "window_runs_interior": len(good) == len(WINDOW_FRACS),
        "s02_in_range": (s02_med is not None
                         and S02_PASS[0] <= s02_med <= S02_PASS[1]),
        "s02_err_ok": err_max is not None and err_max < S02_ERR_MAX,
        "window_spread_ok": (spread is not None
                             and spread <= WINDOW_SPREAD_MAX),
        "sigma2_not_at_bound": not any(bool(r.get("sigma2_at_bound"))
                                       for r in runs),
    }
    for name, ok in checks.items():
        if not ok:
            reasons.append(f"current check {name} failed")



    for key, redis in (("s02", s02_med), ("s02_err", err_max),
                       ("rf", rf_max), ("spread", spread),
                       ("delta_e0", de0_last), ("sigma2", sigma2_last)):
        stored = payload.get(key)
        if redis is None:
            if stored is not None:
                reasons.append(f"aggregate {key} should be None but is {stored!r}")
            continue
        if (not finite(stored)
                or (key in ("s02_err", "rf", "spread", "sigma2") and stored < 0)):
            reasons.append(f"aggregate {key} missing/non-finite/invalid negative")
            continue
        sv = float(stored)
        if round(sv, 4) != round(float(redis), 4):
            reasons.append(
                f"aggregate {key}={sv} disagrees with per-run recomputation {redis} (edited/corrupt)")

    return (not reasons), reasons


def apply_s02(absorber_symbol: str, value: float, *, note: str = "",
              override: bool = False) -> Path:
    """Write a calibrated S₀² value into the corresponding element row of ``ABSORBERS`` in absorber.py.

    By default replaces only a ``None`` placeholder and appends a provenance comment; ``override=True`` (CLI --force) permits overwriting an existing value. Refuses to write unless an anchored regex matches exactly one row in expected AbsorberConfig format.
    """
    import re
    cap = absorber_symbol.capitalize()


    src = (absorber_mod.__spec__.origin if absorber_mod.__spec__ is not None
           else absorber_mod.__file__)
    path = Path(src)
    key = f'"{cap}": AbsorberConfig('
    slot = re.compile(
        rf'^(\s*"{cap}": AbsorberConfig\("[^"]*",\s*[-+]?\d+,\s*"[^"]*",'
        rf'\s*[-+]?[\d.]+(?:[eE][-+]?\d+)?,\s*)'
        rf'(None|[-+]?[\d.]+(?:[eE][-+]?\d+)?)(,.*)$')
    comment = (f"    # calibration: {note}\n" if note else "")
    hit = 0
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not line.strip().startswith(key):
            continue
        m = slot.match(line)
        if m is not None and (m.group(2) == "None" or override):


            lines[i] = slot.sub(rf"\g<1>{value:.4f}\g<3>", line)
        else:
            raise XAFSConfigError(
                "CAL", f"absorber.py already has a calibrated value for {absorber_symbol}: "
                       f"{m.group(2) if m else '?'}; overwrite requires explicit override "
                       f"(CLI --force); first verify whether the old value was wrong")
        if comment:
            lines.insert(i + 1, comment)
        hit += 1
    if hit != 1:
        raise XAFSConfigError(
            "CAL", f"Element {absorber_symbol} matched {hit} lines in absorber.py (expected 1); "
                   f"not written; edit manually")
    path.write_text("".join(lines), encoding="utf-8")
    import importlib
    importlib.reload(absorber_mod)
    absorber_mod.get_absorber(absorber_symbol)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Metal-foil S0^2 calibration: fixed N, free S0^2 and Delta E0 in R-space fit")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--absorber", required=True)
    ap.add_argument("--motif", default=None,
                    help="Seed motif for the standard phase (default fcc/hcp/bcc metal mapping)")
    ap.add_argument("--motif-file", default=None,
                    help="Calibration-only motif JSON (must contain expanded sites; "
                         "not written to production _structure_lib)")
    ap.add_argument("--kmin", type=float, default=None)
    ap.add_argument("--kmax", type=float, default=None)
    ap.add_argument("--rmin", type=float, default=None,
                    help="Lower fit R bound (automatic from first shell by default; "
                         "widen explicitly when the first shell is very close to increase N_idp)")
    ap.add_argument("--e0-method", default="derivative",
                    choices=("derivative", "half_height", "manual"),
                    help="E0 method; use half_height when thick samples/near-edge shoulders lower the plateau "
                         "half_height (default derivative)")
    ap.add_argument("--manual-e0", type=float, default=None,
                    help="E0 in eV when --e0-method manual")
    ap.add_argument("--fit-shells", type=int, default=1,
                    help="Number of shells fitted together (default 1; bcc metals may use 2 so "
                         "first/second shells share S0^2/Delta E0)")
    ap.add_argument("--s02-start", type=float, default=0.85)
    ap.add_argument("--strict", dest="strict", action="store_true", default=True)
    ap.add_argument("--no-strict", dest="strict", action="store_false")
    ap.add_argument("--apply", action="store_true",
                    help="Write absorber.py after passing gates (default prints suggested value only)")
    ap.add_argument("--force", action="store_true",
                    help="Allow recalibration/overwrite of an existing absorber.py value (explicit decision)")
    ap.add_argument("-o", "--outdir", default=None)
    args = ap.parse_args(argv)

    res = calibrate_s02(args.files, args.absorber, motif_id=args.motif,
                        kmin=args.kmin, kmax=args.kmax,
                        s02_start=args.s02_start, strict=args.strict,
                        allow_recalibrate=args.force,
                        motif_file=args.motif_file, rmin=args.rmin,
                        e0_method=args.e0_method,
                        manual_e0=args.manual_e0,
                        fit_shells=args.fit_shells)
    if args.outdir:
        xafs_io.write_json(Path(args.outdir) / "calibration.json", res)
        print(f"  → {Path(args.outdir) / 'calibration.json'}")
    if not res["pass"]:
        raise SystemExit(1)
    if args.apply:
        cap = args.absorber.capitalize()
        if cap in T5_STATIC_LOCKED:
            raise SystemExit(
                f"  --apply refused: {cap} is one of the 12 elements locked by #60; "
                f"static s02 must remain None.\n"
                f"  Calibration was written to independent artefacts; at runtime use "
                f"run_xafs.py --s02 {res['s02']} or --s02-from-t5 "
                f"to override explicitly.")
        note = (f"{args.absorber} standard {res['motif']} N={res['fixed_CN']:.0f}, "
                f"Rf={res['rf']}, {_dt.date.today().isoformat()}")
        p = apply_s02(args.absorber, res["s02"], note=note,
                      override=args.force)
        print(f"  absorber.py updated -> {p}")
    else:
        print(f"  Suggestion: set s02 for {args.absorber} in absorber.py to "
              f"{res['s02']} (--apply can write it; the 12 elements locked by #60 "
              f"must use independent artefacts/runtime --s02)")


if __name__ == "__main__":
    main()
