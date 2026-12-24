# -*- coding: utf-8 -*-
"""structure_id.py -- S6.5 structural identification (fingerprint matching and coverage inventory)
==========================================================================================
Answers "which library motif does the experimental χ(R) resemble?" between S5/S6 and CN fitting.

Method (complex χ(R) matching rather than empirical phase shifts):
    each motif -> FEFF theoretical χ(k) (natural degeneracy, s02, nleg ≤ 4)
    -> σ² × ΔE0 grid -> FT with the exact experimental window
    -> complex residual: score = min_α ‖χe(R) - α·χt(R)‖² / ‖χe(R)‖²
       for R in [rmin, rmax], where complex α absorbs global amplitude and phase.
    Lower scores indicate better matches; candidates within ``INDIST_TOL`` of
    the best score are reported as tied rather than overstating uniqueness.

Coverage inventory (mechanism 2):
    Each significant experimental |χ(R)| peak (height ≥ 15% of window max,
    prominence ≥ 2%, FWHM ≥ 0.08 Å) must match a theoretical peak of the best
    candidate (|ΔR| ≤ 0.15 Å); otherwise it is recorded in ``uncovered_peaks``
    indicating an incomplete hypothesis space. Prominence and width thresholds
    suppress low-R background ripples and single-point noise spikes (e.g., Fe foil
    1.595 Å bump at 15.6% height / 1.6% prominence; merged Co 1.626 Å spike
    with FWHM ≈ 0.05 Å). For ``mixture`` motifs, interference can displace or
    suppress component peaks in the composite spectrum (e.g., magnetite tet
    Fe-Fe@3.48 drops to 14.7%), so coverage checks the union of composite and
    individual component spectra.

Honest limitations:
    - Fingerprinting ranks candidates; it does not confirm crystal structures.
      Full per-candidate fitting is still required for final CN claims.
    - ``partial`` indicates unexplained significant peaks (multi-site, mixed
      phase, or missing library motif) and restricts fitting to L1 first shell.
    - ``mixture`` motifs share S0^2 / σ² / ΔE0 across sites; inter-site σ²
      differences introduce systematic error in quantitative fitting.
    - Cluster motifs include multiple scattering (``nleg ≤ 4``) rather than
      truncating to ``nleg == 2``.
    - Weakly crystalline or amorphous samples (e.g., ferrihydrite) fall back
      to first-shell fitting only.

Self-test: ``python structure_id.py`` (verifies lepidocrocite ranks first on ``lepidocrocite.000``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import artemis
import athena
import structure_lib
from artemis_stats import fit_result_numeric_ok, nidp_scaled_error
from absorber import get_absorber
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError

INDIST_TOL = 0.05
PEAK_H = 0.15
PEAK_MATCH = 0.15
PEAK_WIDTH_MIN = 0.08

PEAK_PROM = 0.02

PEAK_EDGE = 0.10

FIT_R = (1.0, 4.0)
E0_GRID = tuple(range(-8, 10, 2))
SIGMA2_GRID = (0.003, 0.006, 0.009)
CONFIDENT_SCORE = 0.16
CONFIDENT_MARGIN = 0.03


L1_TRIGGER = CONFIDENT_SCORE


C_K2E = 0.2625         # k²[Å⁻²] = C · (E−E0)[eV]

S02_MIN = 0.4
S02_MAX = 1.3


def validate_s02_override(s02) -> float:
    """Validate a runtime S0^2 override in [0.4, 1.3] without modifying the static ``absorber.py`` table."""
    try:
        val = float(s02)
    except (TypeError, ValueError) as exc:
        raise XAFSConfigError(
            "structure_id", f"s02={s02!r} must be numeric") from exc
    if not np.isfinite(val) or not (S02_MIN <= val <= S02_MAX):
        raise XAFSConfigError(
            "structure_id",
            f"s02={s02!r} is outside valid range [{S02_MIN}, {S02_MAX}]")
    return val


def absorber_with_s02(symbol: str, s02) -> object:
    """Return a copy of ``AbsorberConfig`` with a runtime S0^2 override via ``dataclasses.replace``."""
    import dataclasses
    return dataclasses.replace(
        get_absorber(symbol), s02=validate_s02_override(s02))


def theory_chi(motif, k, absorber, sigma2=0.003):
    """Compute FEFF theoretical χ(k) for a motif (including MS with ``nleg ≤ 4``, natural degeneracy, summed once).

        For ``kind="mixture"``, evaluates χ = Σ(weight * χ_site), assuming shared
        S0^2 / σ² / ΔE0 across sites (sufficient for fingerprint ranking; inter-site
        σ² differences contribute systematic error during quantitative fitting).

        Note: larch FEFF path objects expose scattering leg count as ``nleg`` rather
        than ``legs``; this function prefers ``nleg`` while remaining compatible with
        legacy objects exposing only ``legs``.

    """
    from larch.xafs import feffpath
    comps = getattr(motif, "components", None)
    if comps:
        lib = {m.id: m for m in structure_lib.load_library(motif.absorber)}
        total = None
        for comp in comps:
            chi_c = theory_chi(lib[comp["id"]], k, absorber, sigma2=sigma2)
            w = float(comp["weight"])
            total = w * chi_c if total is None else total + w * chi_c
        return total
    cache = structure_lib.ensure_feff(motif, edge=absorber.edge)






    occ_scale = None
    if motif.kind == "crystal" and (
            motif.cif_path is not None
            or any(float(s.get("occ", 1.0)) < 0.999
                   for s in (motif.asym_sites or []))):
        occ_scale = artemis.cif_shell_occupancy_scale(
            structure_lib._cif_path(motif), motif.absorber, rmax=6.0,
            absorber_fract=getattr(motif, "absorber_fract", None))
    paths = []
    for f in sorted(cache.glob("feff*.dat")):
        p = feffpath(str(f), s02=absorber.s02 or 1.0, sigma2=sigma2,
                     e0=0.0, deltar=0.0)
        nleg = getattr(p, "nleg", getattr(p, "legs", 2))
        if nleg <= 4 and getattr(p, "degen", 1) >= 1 \
                and getattr(p, "reff", 0) <= 5.5:
            if occ_scale and nleg == 2:
                geom = getattr(p, "geom", None) or []
                scatterer = geom[-1][0] if geom else None
                if scatterer is not None:
                    matches = [occ for (dist, el, occ) in occ_scale
                               if el == scatterer
                               and abs(dist - float(p.reff)) <= 0.05]
                    if matches:
                        occ_mean = float(np.mean(matches))
                        if abs(occ_mean - 1.0) > 1e-12:
                            p.degen = float(p.degen) * occ_mean
            p._calc_chi()
            paths.append(p)
    if not paths:
        raise XAFSDataError("structure_id", f"{motif.id}: no valid paths in cache")
    return artemis.exafs_model_k(paths, k)


def shift_e0(k, chi, de0):
    """Simulate a ΔE0 shift by resampling χ(k) onto k'² = k² + C_K2E * ΔE0.

        Some larch versions ignore the ``e0`` attribute on bare ``feffpath`` objects
        inside ``_calc_chi()``. Resampling the summed χ(k) directly reproduces the
        physical k-grid shift independently of larch internals and avoids per-path
        recomputation.

    """
    ks = np.sqrt(np.clip(k * k + C_K2E * de0, 0.0, None))
    return np.interp(ks, k, chi, left=0.0, right=0.0)


def _peaks(r, mag, mask, height_frac=PEAK_H,
           width_min: float = PEAK_WIDTH_MIN,
           prom_frac: float = PEAK_PROM,
           edge_margin: float = PEAK_EDGE):
    """Detect significant peaks inside the R window using height, prominence, edge-margin, and width filters.

        - Height ≥ ``height_frac * max`` rejects minor ripples;
        - Prominence ≥ ``prom_frac * max`` rejects low-R background shoulders riding
          on strong peaks (e.g., Fe foil 1.595 Å bump with 15.6% height, 1.6% prominence);
        - Distance from window edges ≥ ``edge_margin`` rejects FT truncation artifacts
          (e.g., vivianite 3.958 Å at the 4.0 Å edge);
        - FWHM ≥ ``width_min`` rejects single-point noise spikes (e.g., merged Co
          1.626 Å spike with FWHM ≈ 0.05 Å).

    """
    from scipy.signal import find_peaks, peak_prominences, peak_widths
    m = mag.copy()
    m[~mask] = 0.0
    if m.max() <= 0:
        return np.array([])
    peak_max = float(m.max())
    idx, _ = find_peaks(m, height=height_frac * peak_max)
    if not len(idx):
        return np.array([])
    prom = peak_prominences(mag, idx)[0]
    idx = idx[prom >= prom_frac * peak_max]
    if not len(idx):
        return np.array([])
    r_lo = float(np.min(r[mask])) + edge_margin
    r_hi = float(np.max(r[mask])) - edge_margin
    idx = idx[(r[idx] >= r_lo) & (r[idx] <= r_hi)]
    if not len(idx):
        return np.array([])
    if len(r) > 1:
        dr = float(np.median(np.diff(r)))


        widths = peak_widths(mag, idx, rel_height=0.5)[0] * dr
        idx = idx[widths >= width_min]
    return r[idx]


def shape_score(exp_mag, th_mag, mask):
    """Compute normalized squared residual under optimal scalar amplitude scaling (shape only, ignoring absolute intensity)."""
    e, t = exp_mag[mask], th_mag[mask]
    alpha = float(np.dot(e, t) / np.dot(t, t)) if np.dot(t, t) > 0 else 0.0
    den = float(np.dot(e, e))
    return float(np.sum((e - alpha * t) ** 2)) / den if den > 0 else np.inf


def complex_score(exp_chi_r, th_chi_r, mask):
    """Compute relative residual of complex χ(R), comparing amplitude and phase simultaneously.

        Permits one global complex scale factor α (absorbing overall amplitude and
        phase) with no pointwise phase adjustment, discriminating candidates with
        similar radial distances but distinct scattering phases or coordinations
        (e.g., magnetite vs. green-rust phases).

    """
    e, t = exp_chi_r[mask], th_chi_r[mask]
    den = float(np.vdot(e, e).real)
    if den <= 0:
        return np.inf
    t2 = float(np.vdot(t, t).real)
    if t2 <= 0:
        return np.inf
    alpha = np.vdot(t, e) / t2
    residual = e - alpha * t
    return float(np.vdot(residual, residual).real / den)


def identify(ft, k, absorber_symbol: str | None = None, kmin: float = 3.0,
             kmax: float = 12.0, kweight: int = 2, fit_r=FIT_R,
             verbose: bool = True, s02: float | None = None) -> dict:
    """Run full-library fingerprint matching against an experimental ``FourierTransform``.

        ``k`` must come from the same χ(k) grid as ``ft`` so theoretical spectra are
        transformed over identical windows and grids.

        ``s02`` (B18-2) supplies a runtime S0^2 override (0.4-1.3) to unlock
        uncalibrated elements explicitly without mutating ``absorber.ABSORBERS``.

        Returns dict with keys:
            ``ranked``            Candidates sorted by ascending score.
            ``indistinguishable`` Candidates tied within ``INDIST_TOL`` of best score.
            ``uncovered_peaks``   Experimental peaks (Å) unexplained by the best
                                  candidate (for mixtures, checked against the union
                                  of composite and component spectra).

    """
    if not absorber_symbol:
        raise XAFSConfigError(
            "structure_id", "Absorber not specified; S6.5 needs it to select the motif library and S0^2; "
                            "provide it through process_sample(absorber=...) or --absorber")
    absorber = (get_absorber(absorber_symbol) if s02 is None
                else absorber_with_s02(absorber_symbol, s02))
    if not absorber.calibrated:
        t5_cal = (Path(__file__).resolve().parents[3] / "data"
                  / "s02_calibration" / absorber.symbol / "calibration.json")
        t5_hint = (
            "(an independent T5 calibration exists; add --s02-from-t5 or pass --s02 explicitly)"
            if t5_cal.is_file() else "")
        raise XAFSDataError(
            "structure_id", f"{absorber.symbol} has no calibrated S0^2; "
                            f"identification cannot support quantitative CN; refusing to run{t5_hint}")
    library = structure_lib.load_library(absorber.symbol)
    if not library:
        raise XAFSDataError("structure_id",
                            f"_structure_lib/{absorber.symbol} is empty; build the library first")
    mask = (ft.r >= fit_r[0]) & (ft.r <= fit_r[1])
    exp_peaks = _peaks(ft.r, ft.magnitude, mask)

    ranked = []
    theory_cache = {}
    comp_cache = {}
    for motif in library:
        comps = getattr(motif, "components", None)
        if comps:
            lib = {m.id: m for m in structure_lib.load_library(motif.absorber)}
            comp_objs = [lib[c["id"]] for c in comps]
            weights = [float(c["weight"]) for c in comps]
        else:
            comp_objs, weights = None, None
        best = None
        best_mag = None
        for sigma2 in SIGMA2_GRID:
            chi_comps = ([theory_chi(m, k, absorber, sigma2=sigma2)
                          for m in comp_objs] if comp_objs else [])
            chi0 = (sum(w * chi for w, chi in zip(weights, chi_comps))
                    if comp_objs else theory_chi(motif, k, absorber,
                                                 sigma2=sigma2))
            for de0 in E0_GRID:
                chi = shift_e0(k, chi0, de0)
                th = athena.ft_to_r_space(k, chi, None, kmin, kmax, kweight)
                th_mag = np.interp(ft.r, th.r, th.magnitude)
                th_complex = (
                    np.interp(ft.r, th.r, th.chi_r.real)
                    + 1j * np.interp(ft.r, th.r, th.chi_r.imag))
                s = complex_score(ft.chi_r, th_complex, mask)
                s_mag = shape_score(ft.magnitude, th_mag, mask)
                if best is None or s < best["score"]:
                    best = {"score": s, "de0": de0, "sigma2": sigma2}
                if best_mag is None or s_mag < best_mag["score"]:


                    cmags = None
                    if comp_objs:
                        cmags = []
                        for chi0_c in chi_comps:
                            th_c = athena.ft_to_r_space(
                                k, shift_e0(k, chi0_c, de0), None,
                                kmin, kmax, kweight)
                            cmags.append(np.interp(ft.r, th_c.r,
                                                   th_c.magnitude))
                    best_mag = {"score": s_mag, "mag": th_mag, "comp": cmags}


        theory_cache[motif.id] = best_mag["mag"]
        comp_cache[motif.id] = best_mag.get("comp") or []
        ranked.append({"id": motif.id, "kind": motif.kind,
                       "nuclearity": motif.nuclearity,
                       "score": round(best["score"], 4),
                       "_raw_score": float(best["score"]),
                       "score_mag": round(best_mag["score"], 4),
                       "sigma2": best["sigma2"], "de0": best["de0"]})
    ranked.sort(key=lambda d: d["_raw_score"])

    best = ranked[0]
    best_raw = best["_raw_score"]
    second_raw = ranked[1]["_raw_score"] if len(ranked) > 1 else None
    for d in ranked:
        d.pop("_raw_score", None)


    indist = [d["id"] for d in ranked[1:]
              if d["score"] - best["score"] < INDIST_TOL]
    second = ranked[1]["score"] if len(ranked) > 1 else None


    margin = (float(second - best["score"]) if second is not None else None)
    margin_raw = (float(second_raw - best_raw) if second_raw is not None else None)

    th_peaks = _peaks(ft.r, theory_cache[best["id"]], mask)





    for cmag in (comp_cache.get(best["id"]) or []):
        th_peaks = np.unique(np.concatenate(
            [th_peaks, _peaks(ft.r, cmag, mask)]))
    uncovered = [round(float(p), 3) for p in exp_peaks
                 if not np.any(np.abs(th_peaks - p) <= PEAK_MATCH)]
    coverage_ok = not uncovered




    if best_raw > CONFIDENT_SCORE:
        status = "no_match"
    elif margin_raw is not None and margin_raw < CONFIDENT_MARGIN:
        status = "ambiguous"
    elif not coverage_ok:
        status = "partial"
    else:
        status = "confident"
    result = {"ranked": ranked, "indistinguishable": indist,
              "uncovered_peaks": uncovered, "coverage_ok": coverage_ok,
              "status": status,
              "confidence": {"best_score": best["score"],
                             "second_score": second,
                             "margin": margin,
                             "score_limit": CONFIDENT_SCORE,
                             "margin_limit": CONFIDENT_MARGIN},
              "meta": {"absorber": absorber.symbol,
                       "lib_version": structure_lib.LIB_VERSION,
                       "n_motifs": len(library),
                       "fit_r": list(fit_r), "kmin": kmin, "kmax": kmax,
                       "score": "complex chi(R), sigma2 grid",
                       "sigma2_grid": list(SIGMA2_GRID)}}
    if not coverage_ok:
        result["warning"] = (
            f"Best candidate leaves experimental peaks unexplained at {uncovered} A; model may be incomplete "
            f"(multi-site/mixed phase/missing library entry); confident is not structural proof")
    if verbose:
        print(f"  [S6.5] Structure identification ({len(library)} library entries, "
              f"R∈[{fit_r[0]},{fit_r[1]}] Å)")
        for d in ranked:
            tag = " ★" if d["id"] == best["id"] else (
                " ~" if d["id"] in indist else "")
            print(f"         {d['id']:<18} {d['nuclearity']:<8} "
                  f"score={d['score']:.3f}  ΔE0={d['de0']:+.0f} eV"
                  f"  σ²={d['sigma2']:.3f}{tag}")
        margin_txt = "n/a (only one candidate)" if margin is None else f"{margin:.3f}"
        print(f"         Decision: {status} (best={best['score']:.3f}, "
              f"margin={margin_txt})")
        if indist:
            print(f"         WARNING indistinguishable tie: {indist}")
        if uncovered:
            print(f"         WARNING unexplained experimental peaks at {uncovered} A -> hypothesis space incomplete; expand library")
    return result


def identify_result(res, absorber_symbol: str | None = None, **kw):
    """``PipelineResult`` entry point; uses explicit absorber element or falls back to ``res.absorber_symbol``.

        Identification statuses:
            ``confident`` Low best score, sufficient margin, and all significant peaks covered.
            ``partial``   Score/margin pass, but unexplained peaks remain (incomplete
                          model, multi-site, or mixed phase); unsafe for direct multi-shell CN.
            ``ambiguous`` Best and runner-up scores are too close to distinguish uniquely.
            ``no_match``  Best score exceeds the threshold; library likely lacks the phase.

        ``partial``, ``ambiguous``, and ``no_match`` automatically attempt an L1
        first-shell fit; ligand and geometry default to ``O`` / ``oct`` and may be
        overridden via ``l1_ligand`` / ``l1_geometry``.

    """
    l1_ligand = kw.pop("l1_ligand", "O")
    l1_geometry = kw.pop("l1_geometry", "oct")
    vary_c3 = kw.pop("vary_c3", False)
    fit_space = kw.pop("fit_space", "r")
    s02 = kw.pop("s02", None)
    fit_rmin = kw.pop("fit_rmin", None)
    fit_rmax = kw.pop("fit_rmax", None)
    kweights = kw.pop("kweights", None)
    absorber_symbol = absorber_symbol or getattr(res, "absorber_symbol", None)
    out = identify(res.ft, res.chi_k.k, absorber_symbol=absorber_symbol,
                   kmin=res.ft.kmin, kmax=res.ft.kmax,
                   kweight=res.ft.kweight, s02=s02, **kw)


    if out["status"] != "confident":





        out["l1_assumption"] = {
            "ligand": l1_ligand,
            "geometry": l1_geometry,
            "is_default_oxide": (l1_ligand == "O" and l1_geometry == "oct"),
            "note": ("O/oct applies only to oxides; for sulfides/nitrides/M-N-C/metals "
                     "use --l1-ligand and --l1-geometry to change ligand/geometry; "
                     "otherwise L1 first-shell phase, R0, and CN cannot support quantitative conclusions. "
                     "This field discloses the assumption only and does not mean the caller confirmed it"),
        }
        try:
            l1_out, l1_fit, l1_files = _l1_first_shell_fit_full(
                res, absorber_symbol=absorber_symbol,
                ligand=l1_ligand, geometry=l1_geometry,
                rmin=fit_rmin, rmax=fit_rmax, kweights=kweights,
                vary_c3=vary_c3, fit_space=fit_space, s02=s02,
                verbose=kw.get("verbose", True))
            out["l1_first_shell"] = l1_out
            kw_key = (tuple(int(w) for w in kweights)
                      if isinstance(kweights, (list, tuple)) else kweights)
            res._l1_fit_artifacts = {
                "fit": l1_fit,
                "path_files": l1_files,
                "sig": (absorber_symbol, l1_ligand, l1_geometry,
                        fit_rmin, fit_rmax, kw_key,
                        vary_c3, fit_space, s02),
                "ligand": l1_ligand,
                "geometry": l1_geometry,
            }
            margin = out["confidence"]["margin"]
            margin_txt = "n/a" if margin is None else f"{margin:.3f}"
            out["l1_note"] = (
                f"Identification status {out['status']} (best={out['ranked'][0]['score']:.3f}, "
                f"margin={margin_txt}): only the first shell is quantitative; long-range structure unknown")
        except XAFSError as exc:

            out["l1_error"] = str(exc)
    return out


# ================================================================

# ================================================================

_GEOM = {"oct": [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                 (0, 0, 1), (0, 0, -1)],
         "tet": [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]}


def _first_shell_peak(ft, rmin: float = 1.0, rmax: float = 2.6,
                      height_frac: float = 0.30,
                      absorber: str | None = None,
                      ligand: str | None = None,
                      phase_shift: float = 0.45) -> float:
    """Return the most likely first-shell peak position (uncorrected |χ(R)|) within the R window.

        Priority:
        1. Ligand-aware selection: estimate expected bond length from covalent radii
           minus phase shift and pick the nearest significant peak (height ≥ ``height_frac * max``),
           avoiding Fe-Fe second shells dominating Fe-O in oxides and low-R Pt L3 white-line
           artifacts (1.2-1.4 Å).
        2. Fallback to the lowest-R significant peak when radii are absent or no peak matches.
        3. Final fallback to ``argmax`` inside the window.

    """
    from scipy.signal import find_peaks
    m = (ft.r >= rmin) & (ft.r <= rmax)
    if not m.any():
        return float("nan")
    rr, mag = ft.r[m], ft.magnitude[m]
    idx, _ = find_peaks(mag, height=height_frac * float(mag.max()))
    if len(idx) and absorber and ligand:
        r_exp = artemis.expected_bond_length(absorber, ligand)
        if r_exp is not None:
            app_exp = r_exp - phase_shift
            return float(rr[idx[int(np.argmin(np.abs(rr[idx] - app_exp)))]])
    if len(idx):
        return float(rr[idx[0]])
    return float(rr[int(np.argmax(mag))])


def synthetic_shell_motif(absorber_symbol: str, ligand: str = "O",
                          geometry: str = "oct", r0: float = 2.0):
    """Construct a synthetic first-shell cluster with the absorber at the origin and ``n`` ligands (``oct=6`` / ``tet=4``)."""
    import math
    if geometry not in _GEOM:
        raise XAFSConfigError(
            "structure_id", f"Unknown L1 geometry {geometry!r}; choices {sorted(_GEOM)}")
    dirs = _GEOM[geometry]
    norm = math.sqrt(sum(v * v for v in dirs[0]))
    sites = [[r0 * d[0] / norm, r0 * d[1] / norm, r0 * d[2] / norm, ligand]
             for d in dirs]
    return structure_lib.Motif(
        id=f"_l1_{absorber_symbol}{ligand}_{geometry}_{r0:.2f}",
        absorber=absorber_symbol, kind="cluster", nuclearity="m1",
        source={"type": "synthetic", "purpose": "L1 first-shell fallback"},
        sites=sites)


def _l1_first_shell_fit_full(res, absorber_symbol: str | None = None,
                             ligand: str = "O", geometry: str = "oct",
                             r0: float | None = None,
                             rmin: float | None = None,
                             rmax: float | None = None,
                             kweights=None,
                             vary_c3: bool | list | str = False,
                             fit_space: str = "r",
                             s02: float | None = None,
                             verbose: bool = True):
    """Core implementation of the L1 first-shell fit returning ``(json_dict, FitResult, path_files)``."""
    absorber_symbol = absorber_symbol or getattr(res, "absorber_symbol", None)
    if not absorber_symbol:
        raise XAFSConfigError("structure_id",
                              "L1 first-shell fitting requires an absorber (--absorber) to obtain S0^2")
    absorber = (get_absorber(absorber_symbol) if s02 is None
                else absorber_with_s02(absorber_symbol, s02))
    if not absorber.calibrated:
        raise XAFSDataError(
            "structure_id", f"{absorber.symbol} has no calibrated S0^2; "
                            f"L1 first-shell fitting refused; calibrate first or pass --s02 explicitly")
    ligand = ligand.strip().capitalize()
    if ligand not in artemis.ATOMIC_NUMBER:
        raise XAFSConfigError(
            "structure_id", f"L1 ligand {ligand!r} is not in artemis.ATOMIC_NUMBER")
    if geometry not in _GEOM:
        raise XAFSConfigError(
            "structure_id", f"Unknown L1 geometry {geometry!r}; choices {sorted(_GEOM)}")
    if r0 is None:
        peak = _first_shell_peak(res.ft, absorber=absorber.symbol,
                                 ligand=ligand)
        if not np.isfinite(peak):
            peak = float(res.r1)
        r0 = float(peak) + 0.45
    motif = synthetic_shell_motif(absorber.symbol, ligand, geometry, r0)
    cache = structure_lib.ensure_feff(motif, edge=absorber.edge)
    rows = artemis.describe_paths(sorted(cache.glob("feff*.dat")), 40)
    ss = [r for r in rows if r["legs"] == 2 and abs(r["reff"] - r0) <= 0.35]
    if not ss:
        raise XAFSDataError("structure_id",
                            f"L1 cluster has no SS path within {r0:.2f}+/-0.35 A")
    datfiles = [cache / r["file"] for r in ss]
    path_labels = [
        (f"{absorber.symbol}-{ligand}" if len(datfiles) == 1
         else f"{absorber.symbol}-{ligand}_{i + 1}")
        for i in range(len(datfiles))
    ]

    rmin_fit = 1.0 if rmin is None else float(rmin)
    rmax_fit = (min(3.0, max(2.3, (r0 - 0.45) + 0.15))
                if rmax is None else float(rmax))
    if not (np.isfinite(rmin_fit) and np.isfinite(rmax_fit) and rmin_fit < rmax_fit):
        raise XAFSConfigError(
            "structure_id",
            f"Invalid L1 fit R window: rmin={rmin_fit} must be less than rmax={rmax_fit}")
    if kweights:
        kw_fit = (tuple(int(w) for w in kweights)
                  if isinstance(kweights, (list, tuple)) else int(kweights))
    else:
        kw_fit = res.ft.kweight
    if isinstance(vary_c3, str):
        key = vary_c3.strip().lower()
        c3_arg = ([0] if key == "first" else
                  (True if key == "all" else None))
    elif vary_c3 is True:
        c3_arg = True
    elif isinstance(vary_c3, (list, tuple, set)):
        c3_arg = sorted({int(i) for i in vary_c3}) or None
    else:
        c3_arg = None

    def _run_fit(c3):
        return artemis.fit_r_space(
            res.chi_k, res.ft, datfiles,
            rmin=rmin_fit, rmax=rmax_fit,
            kmin=res.ft.kmin, kmax=res.ft.kmax,
            kweight=kw_fit, s02=absorber.s02,
            vary_delta_e0=True, vary_n=True,
            vary_c3=(c3 if c3 is not None else False),
            path_labels=path_labels,
            path_scatterers=[ligand] * len(datfiles),
            fit_space=fit_space)



    def _run_fit_try(c3):
        try:
            return _run_fit(c3)
        except XAFSConfigError as exc:
            if "Stern" in str(exc):
                return None
            raise

    def _overfit(f):
        return f is None or f.n_variables >= f.n_independent

    fit = _run_fit_try(c3_arg)
    c3_dropped_by_nidp = False
    if c3_arg and _overfit(fit):
        c3_dropped_by_nidp = True
        if c3_arg is True or tuple(c3_arg) != (0,):
            fit = _run_fit_try([0])
        if _overfit(fit):
            fit = _run_fit_try(None)

    if fit is None:
        fit = _run_fit(None)



    n_total = float(sum(p.degeneracy for p in fit.paths))
    n_err = (float(np.sqrt(sum((p.n_err or 0.0) ** 2 for p in fit.paths)))
             if any(p.n_err is not None for p in fit.paths) else None)
    p_main = max(fit.paths, key=lambda p: p.degeneracy)
    _sf_l1 = getattr(fit, "nidp_scale_factor", None)
    n_err_nidp = nidp_scaled_error(n_err, _sf_l1)
    r_err_nidp = nidp_scaled_error(p_main.delta_r_err, _sf_l1)
    s2_err_nidp = nidp_scaled_error(p_main.sigma2_err, _sf_l1)
    e0_err_nidp = nidp_scaled_error(fit.delta_e0_err, _sf_l1)
    c3_err_nidp = nidp_scaled_error(p_main.c3_err, _sf_l1)
    kw_list = (list(int(w) for w in kw_fit)
               if isinstance(kw_fit, (list, tuple)) else [int(kw_fit)])
    path_files_str = [str(f) for f in datfiles]
    out = {"geometry": geometry, "ligand": ligand, "r0": round(r0, 4),
           "rmin": round(rmin_fit, 4), "rmax": round(rmax_fit, 4),
           "kweights": kw_list, "path_files": path_files_str,
           "N": round(n_total, 2),
           "N_err": round(n_err_nidp, 2) if n_err_nidp is not None else None,
           "N_err_grid": round(n_err, 2) if n_err is not None else None,
           "R": round(p_main.r, 4),
           "R_err": round(r_err_nidp, 4) if r_err_nidp is not None else None,
           "R_err_grid": round(p_main.delta_r_err, 4),
           "sigma2": round(p_main.sigma2, 4),
           "sigma2_err": (round(s2_err_nidp, 5)
                          if s2_err_nidp is not None else None),
           "rf": round(fit.r_factor, 4),
           "delta_e0": round(fit.delta_e0, 2),
           "delta_e0_err": (round(e0_err_nidp, 2)
                            if e0_err_nidp is not None else None),
           "c3": (None if p_main.c3 is None else float(p_main.c3)),
           "c3_err": (None if c3_err_nidp is None else float(c3_err_nidp)),
           "c3_at_bound": bool(any(p.c3_at_bound for p in fit.paths)),
           "c3_dropped_by_nidp": bool(c3_dropped_by_nidp),
           "n_paths": len(fit.paths), "n_independent": fit.n_independent,
           "n_variables": fit.n_variables,
           "optimizer_success": bool(getattr(fit, "optimizer_success", True)),
           "optimizer_status": getattr(fit, "optimizer_status", None),
           "optimizer_message": str(getattr(fit, "optimizer_message", "") or ""),
           "optimizer_nfev": getattr(fit, "optimizer_nfev", None),
           "nonfinite_parameters": not fit_result_numeric_ok(fit),


           "overfit": bool(fit.overfit),
           "rank_deficient": bool(fit.rank_deficient),
           "jac_rank": (None if getattr(fit, "jac_rank", None) is None
                        else int(fit.jac_rank)),
           "rf_bad": bool(fit.r_factor > 0.08),
           "delta_e0_bad": bool(abs(fit.delta_e0) >= 15.0),
           "sigma2_at_bound": bool(any(p.sigma2_at_bound for p in fit.paths)),
           "N_err_nidp": (None if n_err_nidp is None else round(n_err_nidp, 2)),
           "nidp_scale_factor": _sf_l1,
           "error_convention": "ifeffit_nidp_scaled",
           "n_err_bad": bool(any(
               p.n_err is not None
               and (nidp_scaled_error(p.n_err, _sf_l1) > 4.0
                    or nidp_scaled_error(p.n_err, _sf_l1) > 0.5 * p.degeneracy)
               for p in fit.paths)),
           "warning": (f"Only the first shell is reliable; long-range structure unknown (L1 fallback, "
                       f"assumed {absorber.symbol}-{ligand} {geometry})")}
    if abs(out["delta_e0"]) >= 14.5:
        out["warning"] += ("; Delta E0 is near the +/-15 eV boundary; "
                           "first-shell model/ligand hypothesis may be insufficient")
    if verbose:
        print(f"  [L1] Structure uncertain -> first-shell fit ({geometry} {ligand} synthetic cluster): "
              f"N={out['N']}±{out['N_err']}, R={out['R']} Å, "
              f"σ²={out['sigma2']}, Rf={out['rf']}")
        print(f"       ⚠ {out['warning']}")
    return out, fit, path_files_str


def l1_first_shell_fit(res, absorber_symbol: str | None = None,
                       ligand: str = "O", geometry: str = "oct",
                       r0: float | None = None,
                       rmin: float | None = None,
                       rmax: float | None = None,
                       kweights=None,
                       vary_c3: bool | list | str = False,
                       fit_space: str = "r",
                       s02: float | None = None,
                       verbose: bool = True) -> dict:
    """Structure-free first-shell fit optimizing N, R, σ², and ΔE0 on a synthetic SS cluster.

        Intended for weakly crystalline, amorphous, or out-of-library samples where
        only the first shell is reliable. Initial ``r0`` defaults to the ligand-aware
        first-shell apparent peak + 0.45 Å (coarse phase-shift estimate), refined via
        ΔR during fitting. The upper R-window bound adapts with the apparent peak
        (clamped to [2.3, 3.0] Å) so longer metal bonds are not truncated.

        ``ligand`` and ``geometry`` are explicit structural assumptions (default
        ``O`` / ``oct`` for typical oxides) retained in output metadata so L1 CN
        values are never mistaken for model-free coordination numbers.

    """
    out, _, _ = _l1_first_shell_fit_full(
        res, absorber_symbol=absorber_symbol, ligand=ligand,
        geometry=geometry, r0=r0, rmin=rmin, rmax=rmax,
        kweights=kweights, vary_c3=vary_c3, fit_space=fit_space,
        s02=s02, verbose=verbose)
    return out


def reference_element_k_peaks(
        absorber_symbol: str,
        elements: tuple[str, ...] = ("O", "Cl", "Fe"),
        r_bond: float = 2.10,
        sigma2: float = 0.005,
        kmin: float = 3.0,
        kmax: float = 12.0,
        kweight: int = 2,
        wt_sigma: float = 1.5,
        edge: str | None = None,
) -> dict[str, float]:
    """Compute theoretical wavelet-envelope k_peak reference markers for candidate scatterers (including σ² modulation).

        WT ``k_peak`` is not a fixed elemental fingerprint: it shifts with
        ``k^w * exp(-2σ²k²)`` and window truncation (e.g., disordered Fe-Fe with
        σ² ≈ 0.015 Å² can drop to 5-6 Å⁻¹, overlapping ordered Fe-O/Fe-Cl). This
        helper evaluates every candidate using the exact same ``(kmin, kmax, kweight,
        sigma, σ²)`` parameters.

        Generates an octahedral MO6 single-shell cluster per candidate, runs FEFF6
        (cached in ``structure_lib.CACHE_ROOT``), computes WT of the first SS path
        (s02=1, ΔR=0), locates the 2D peak in ``[r_bond - 1.0, r_bond + 0.6] Å``,
        and extracts its 1D slice ``k_peak``. ``larch_wt`` is imported lazily to
        avoid circular dependencies.

        Returns: ``{element: k_peak (Å⁻¹)}``.

    """
    from larch.xafs import feffpath

    import larch_wt
    from xafs_core import ChiK

    absorber = get_absorber(absorber_symbol)
    edge = edge or absorber.edge
    if edge not in artemis.HOLE_INDEX:
        raise XAFSConfigError(
            "WT", f"Unknown absorption edge {edge!r}; choices {sorted(artemis.HOLE_INDEX)}")
    if not (r_bond > 0):
        raise XAFSConfigError("WT", f"r_bond={r_bond} must be > 0 A")
    if not (sigma2 >= 0):
        raise XAFSConfigError("WT", f"sigma2={sigma2} cannot be negative")
    if not elements:
        return {}

    cache_root = structure_lib.CACHE_ROOT
    rmax_wt = max(4.0, float(r_bond) + 1.0)
    k_grid = np.arange(0.0, float(kmax) + 2.0 + 1e-9, 0.05)
    out: dict[str, float] = {}
    for element in elements:
        el = str(element).strip().capitalize()
        if el not in artemis.ATOMIC_NUMBER:
            raise XAFSConfigError(
                "WT", f"Unknown scatterer element {element!r}; not in artemis.ATOMIC_NUMBER")
        cache = cache_root / (
            f"wt_ref_{absorber.symbol}_{edge}_{el}_"
            f"{int(round(float(r_bond) * 100))}")
        if not list(cache.glob("feff*.dat")):
            sites = artemis.octahedron_sites(float(r_bond), symbol=el)
            inp = artemis.build_feff_input(
                sites, absorber=absorber.symbol, rmax=rmax_wt,
                title=f"wt_ref_{absorber.symbol}_{el}", edge=edge)
            artemis.run_feff6l(inp, cache)


        candidates = []
        for f in sorted(cache.glob("feff*.dat")):
            path = feffpath(str(f))
            if int(getattr(path, "nleg", 2)) != 2:
                continue
            candidates.append((abs(float(path.reff) - float(r_bond)), f))
        if not candidates:
            raise XAFSDataError(
                "WT", f"No nleg=2 path in FEFF cache for {el}@{r_bond:.2f} A")
        _, datfile = min(candidates, key=lambda item: item[0])
        path = artemis.load_feff_path(datfile)
        artemis.set_path_parameters(
            path, s02=1.0, delta_r=0.0, sigma2=float(sigma2),
            delta_e0=0.0)
        chi = np.interp(k_grid, np.asarray(path.k), np.asarray(path.chi))
        ck = ChiK(k=k_grid, chi=chi,
                  background=np.zeros_like(k_grid),
                  mu_norm=np.zeros_like(k_grid), rbkg=1.0)
        wt = larch_wt.continuous_wavelet_transform(
            ck, sigma=float(wt_sigma), kmin=float(kmin), kmax=float(kmax),
            kweight=int(kweight), rmax=rmax_wt, normalize=False)

        _, r_peak, _ = larch_wt.locate_shell(
            wt, max(0.5, float(r_bond) - 1.0), float(r_bond) + 0.6)
        profile = larch_wt.extract_k_profile(wt, r_peak, half_width=0.30)
        out[el] = float(profile["k_peak"])
    return out


if __name__ == "__main__":
    import xafs_pipeline
    root = Path(__file__).resolve().parents[3]
    data = root / "data" / "tutorial_data" / "02_Fe_standards" / "Fe_lepidocrocite.000"
    res = xafs_pipeline.process_sample([data], absorber="Fe", verbose=True)
    out = identify_result(res)
    top = out["ranked"][0]["id"]
    print(f"\nSelf-test: top1 = {top} (expected lepidocrocite)")
    if top != "lepidocrocite":
        sys.exit("Self-test failed: standard did not match its own motif")


    l1 = l1_first_shell_fit(res, geometry="oct", verbose=True)
    assert 4.5 < l1["N"] < 7.5, l1
    assert 1.90 < l1["R"] < 2.15, l1
    print("Self-test passed")
