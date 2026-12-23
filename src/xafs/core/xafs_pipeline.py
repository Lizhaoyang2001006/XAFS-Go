# -*- coding: utf-8 -*-
"""xafs_pipeline.py -- S1-S6 shared orchestration (single upstream for ``run_xafs`` and ``xafs_report``)
=================================================================================================
Chains read -> merge -> E0 -> normalize -> Rbkg -> χ(k) -> FT -> WT in one call.

    Input:  List of raw data file paths (one or more scans).
    Output: ``PipelineResult`` (``xafs_core``) holding stage dataclasses and scalars.
    Key decisions:
      - When alignment is requested but the reference channel is non-independent,
        missing, or exceeds residual limits: ``strict=True`` blocks by default;
        ``strict=False`` downgrades explicitly to unaligned merge and propagates
        alignment status into ``data_audit`` and CN qualification.
      - Post-edge plateau outside [0.85, 1.15] raises ``XAFSError`` (unreliable normalization).
      - An explicit ``rbkg`` bypasses grid optimization and computes shell metrics only.

Contains zero physics math (delegated to ``athena`` / ``larch_wt``) and writes
no files (persistence is handled by entry-point layers).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

import athena
import data_audit
import larch_wt
import xafs_io
from absorber import default_fluorescence_line, get_absorber
from xafs_core import K2, NormalizedScan, PipelineResult, XAFSDataError, XAFSError


def configure_console():
    """Switch stdout/stderr to UTF-8 to avoid GBK console crashes on symbols such as Å, Å⁻¹, and σ² on Chinese Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError, OSError):
                pass


def _prepare_s1_to_s3(
    paths,
    *,
    align: bool = False,
    ref_foil: str | Path | None = None,
    absorber: str | None = None,
    edge_energy: float | None = None,
    e0_method: str = "derivative",
    manual_e0: float | None = None,
    post_window=(150, 600),
    strict: bool = True,
    despike: bool = False,
    deglitch: list[tuple[float, float]] | None = None,
    deadtime: bool = False,
    reject_outlier_scans: bool = False,
    mback: bool = False,
    prj_group: str | None = None,
    apply_eshift: bool = False,
    adapt_short_post_window: bool = False,
    verbose: bool = True,
):
    """Execute S1 parse -> S1.2 deadtime/deglitch/despike -> S1.5 align & merge -> S2 E0 -> S3 normalize."""
    configure_console()
    paths = [str(p) for p in paths]
    abs_cfg = get_absorber(absorber) if absorber else None


    scans = xafs_io.read_scans(
        paths, prj_group=prj_group, apply_eshift=apply_eshift)
    for scan in scans:
        xafs_io.capture_measurement_identity(scan)
    if verbose:
        for scan, path in zip(scans, paths):
            fpath, grp = xafs_io.split_scan_spec(path)
            disp = f"{fpath.name}::{grp}" if grp else fpath.name
            print(f"  [S1] {disp:<28} "
                  f"{scan.meta['format_detected']:<6} "
                  f"mode={scan.meta['mode']:<6} n={len(scan):<5} "
                  f"E={scan.energy.min():.0f}-{scan.energy.max():.0f}")


    for scan in scans:
        mca = (scan.meta or {}).get("mca")
        if not mca or mca.get("channels") is None:
            continue
        summed, mca_info = athena.merge_mca_channels(
            mca["channels"], dtime=mca.get("dtime"))
        scan.ifluor = summed
        if scan.i0 is not None:
            scan.mu = summed / scan.i0
        else:
            scan.mu = summed

        scan.dtime = None
        scan.meta["mca_merge"] = mca_info
        scan.meta["deadtime_corrected"] = bool(mca_info["deadtime_corrected"])
        if verbose:
            print(f"  [S1.2] MCA: kept {mca_info['n_kept']}/"
                  f"{mca_info['n_channels']} channels; rejected {mca_info['rejected']}")


    if deadtime:
        corrected = []
        for scan in scans:
            scan = athena.apply_deadtime_correction(scan)
            corrected.append(scan)
            if verbose:
                print(f"  [S1.2] Dead-time correction: {scan.meta.get('deadtime_note', '')}"
                      + ("" if scan.meta.get("deadtime_corrected") else "(no valid factor; unchanged)"))
        scans = corrected
        if verbose and not any(s.meta.get("deadtime_corrected") for s in scans):
            print("       WARNING --deadtime requested, but no scan has a valid dtime factor")


    if deglitch:
        cleaned = []
        for scan in scans:
            scan, info = athena.deglitch_ranges(scan, deglitch)
            cleaned.append(scan)
            if verbose:
                print(f"  [S1.2] deglitch: removed {info['n_removed']}/{info['n_total']}"
                      f"  points ({info['fraction']:.1%}), intervals {info['ranges']}")
        scans = cleaned


    if despike:
        total_spikes = 0
        despiked_scans = []
        for scan in scans:
            scan_d, d_info = athena.despike_scan(scan, kernel=5, threshold=3.0)
            total_spikes += int(d_info["n_spikes"])
            despiked_scans.append(scan_d)
        scans = despiked_scans
        if verbose:
            print(f"  [S1.2] Despike: replaced {total_spikes}  outlier points"
                  + ("(window=5, threshold=3xMAD)" if total_spikes else ""))


    if align and ref_foil:
        raise XAFSDataError(
            "S1.5", "--align (in-scan reference channel) and --ref-foil (independent reference foil) "
                    "are mutually exclusive; specify only one energy-calibration method")
    alignment_info = {
        "requested": bool(align or ref_foil), "performed": False, "ok": None,
        "status": "not_requested", "mode": "none", "residual_std_eV": None,
        "reason": "", "note": "",
    }
    if ref_foil and scans:
        if edge_energy is None:
            if abs_cfg is None:
                raise XAFSError("S1.5", "Reference-foil calibration requires a reference edge energy: "
                                        "supply absorber (automatic lookup) or edge_energy")
            edge_energy = abs_cfg.e0_edge
        ref_spec = str(ref_foil)
        ref_path, _ = xafs_io.split_scan_spec(ref_spec)
        try:
            if not ref_path.is_file():
                raise XAFSDataError("S1.5", f"External reference-foil file does not exist: {ref_spec}")
            ref_sha = hashlib.sha256(ref_path.read_bytes()).hexdigest()
            ref_scans = xafs_io.read_scans([ref_spec], apply_eshift=apply_eshift)
            ref_merged = (ref_scans[0] if len(ref_scans) == 1
                          else athena.merge_scans(ref_scans))
            aligned_scans, raw_align = athena.align_by_external_foil(
                scans, ref_merged, edge_energy,
                ref_source=xafs_io.scan_spec_label(ref_spec),
                ref_sha256=ref_sha, post_window=post_window)
            raw_align = dict(raw_align or {})
            aligned_ok = bool(raw_align.get("ok", True))
            alignment_info = {
                **raw_align,
                "requested": True, "performed": True,
                "ok": aligned_ok,
                "status": "passed" if aligned_ok else "unstable",
                "reason": ("" if aligned_ok else str(
                    raw_align.get("note") or "Residual edge-position standard deviation after alignment exceeds tolerance")),
            }
            scans = aligned_scans
        except (XAFSDataError, OSError) as exc:
            alignment_info = {
                "requested": True, "performed": False, "ok": False,
                "mode": "external_ref_foil",
                "reference_file": xafs_io.scan_spec_label(ref_spec),
                "status": "reference_unavailable",
                "residual_std_eV": None,
                "reason": getattr(exc, "message", str(exc)),
                "note": "External reference foil unavailable; energy calibration was not performed",
            }
            msg = (f"External reference-foil calibration failed ({alignment_info['reason']}); "
                   "An uncalibrated energy scale must not be advertised as aligned")
            if strict:
                raise XAFSError("S1.5", msg + " (use --no-strict to explicitly accept downgrade)")
            if verbose:
                print("  [S1.5] ⚠ " + msg + " (strict=False: continuing downgraded and uncalibrated)")
        else:
            if not alignment_info["ok"]:
                msg = ("Multi-scan edge-position residual still exceeds tolerance after reference-foil calibration: "
                       + alignment_info["reason"])
                if strict:
                    raise XAFSError("S1.5", msg + "(use --no-strict to explicitly downgrade)")
                if verbose:
                    print("  [S1.5] ⚠ " + msg + "(strict=False: continue but disable CN qualification)")
            elif verbose:
                print(f"  [S1.5] External reference-foil calibration: {alignment_info.get('reference_file')}  "
                      f"ΔE={alignment_info.get('shift_eV'):+.3f} eV  "
                      f"(E0_foil={alignment_info.get('reference_e0_eV'):.2f} eV)")
                if alignment_info.get("reference_plateau_ok") is False:
                    print(f"       WARNING external reference-foil post-edge plateau={alignment_info.get('reference_plateau')!r}"
                          "(review reference-foil data quality)")
    elif align and scans:
        if edge_energy is None:
            if abs_cfg is None:
                raise XAFSError("S1.5", "Alignment requires a reference edge energy: "
                                        "supply absorber (automatic lookup) or edge_energy")
            edge_energy = abs_cfg.e0_edge
        try:
            aligned_scans, raw_align = athena.align_by_reference(scans, edge_energy)
            raw_align = dict(raw_align or {})
            aligned_ok = bool(raw_align.get("ok", True))
            alignment_info = {
                **raw_align,
                "requested": True, "performed": True,
                "ok": aligned_ok,
                "status": "passed" if aligned_ok else "unstable",
                "reason": ("" if aligned_ok else str(
                    raw_align.get("note") or "Residual edge-position standard deviation after alignment exceeds tolerance")),
            }
            scans = aligned_scans
        except XAFSDataError as exc:


            alignment_info = {
                "requested": True, "performed": False, "ok": False,
                "status": "reference_unavailable",
                "residual_std_eV": None,
                "reason": getattr(exc, "message", str(exc)),
                "note": "Reference channel unavailable; energy alignment was not performed",
            }
            msg = (f"Requested energy alignment failed ({alignment_info['reason']}); "
                   "Merging unaligned scans changes oscillation phase")
            if strict:
                raise XAFSError("S1.5", msg + " (use --no-strict to explicitly accept downgrade)")
            if verbose:
                print("  [S1.5] ⚠ " + msg + " (strict=False: downgraded direct merge)")
        else:
            if not alignment_info["ok"]:
                msg = ("Sample edge-position residual still exceeds tolerance after energy alignment: "
                       + alignment_info["reason"])
                if strict:
                    raise XAFSError("S1.5", msg + "(use --no-strict to explicitly downgrade)")
                if verbose:
                    print("  [S1.5] ⚠ " + msg + "(strict=False: continue but disable CN qualification)")
            elif verbose:
                print(f"  [S1.5] Energy alignment: Delta E={alignment_info.get('shifts_eV')}  "
                      f"{alignment_info.get('note', '')}")
    merged = athena.merge_scans(
        scans, reject_outliers=bool(reject_outlier_scans))
    merged.meta["alignment"] = dict(alignment_info)
    if verbose and reject_outlier_scans:
        info = (merged.meta or {}).get("merge_info") or {}
        print(f"  [S1.5] Multi-scan dissimilarity screen: kept {info.get('n_kept')}/"
              f"{info.get('n_input')}  scans; rejected indices "
              f"{info.get('rejected_indices')}")

    # ---- S2 E0 ----
    guess_e0 = abs_cfg.e0_edge if abs_cfg else edge_energy
    e0_info = athena.determine_e0(merged, method=e0_method, manual_e0=manual_e0,
                                  guess=guess_e0)
    if verbose:
        print(f"  [S2] E0 = {e0_info['e0_sample']:.2f} eV ({e0_info['e0_method']})"
              + (f"   reference {(e0_info.get('e0_reference') or float('nan')):.2f} eV"
                 if e0_info.get("e0_reference") else ""))
        if e0_info.get("reference_warning"):
            print(f"       ⚠ {e0_info['reference_warning']}")


    eff_post_window = post_window
    if adapt_short_post_window:
        post_span = float(np.max(merged.energy)) - float(e0_info["e0_sample"])
        if post_span < float(post_window[0]) + 10.0 and post_span >= 45.0:
            eff_post_window = (
                max(25.0, min(float(post_window[0]), 0.45 * post_span)),
                max(40.0, min(float(post_window[1]), 0.95 * post_span)),
            )

    edge_kind = (abs_cfg.edge if abs_cfg is not None else "K")
    if mback:
        if abs_cfg is None:
            raise XAFSError("S3", "MBACK normalization requires --absorber (theoretical cross sections are element-specific)")
        norm = athena.normalize_mback(merged, e0_info["e0_sample"],
                                      elem=abs_cfg.symbol, edge=edge_kind,
                                      post_window=eff_post_window)
    else:
        norm = athena.normalize_absorption(merged, e0_info["e0_sample"],
                                           post_window=eff_post_window)
    xanes_features = athena.extract_xanes_features(
        norm, edge=edge_kind, absorber=(abs_cfg.symbol if abs_cfg else None))
    if verbose:
        print(f"  [S3] edge_step = {norm.edge_step:.4f}   "
              f"Post-edge plateau = {norm.plateau:.4f}")
        if xanes_features.get("neck_shoulder_present"):
            print(f"       XANES shoulder peak {xanes_features['neck_shoulder_energy']:.1f} eV "
                  f"(derivative doublet spacing {xanes_features['derivative_split_eV']:.1f} eV"
                  + ("; risk of E0 jump" if xanes_features["e0_jump_risk"] else "") + ")")
    if not np.isfinite(norm.plateau):
        msg = (f"Post-edge normalization plateau missing or non-finite (plateau={norm.plateau!r}), "
               "Cannot verify normalization; downstream CN qualification must be rejected")
        if strict:
            raise XAFSError("S3", msg)
        if verbose:
            print(f"       ⚠ {msg} (strict=False: warning only, failure state propagates downstream)")
    elif not (0.85 <= norm.plateau <= 1.15):
        msg = (f"Post-edge plateau = {norm.plateau:.3f} (limits 0.85-1.15). "
               f"The low-Z matrix of dilute samples decays as E^-3 and cannot be removed by linear extrapolation; "
               f"FT positions and amplitudes must not be used. ")


        if strict:
            raise XAFSError(
                "S3", f"Normalization failed: {msg}"
                      "(for a known thick/dilute standard, --no-strict may downgrade this to a warning)")
        if verbose:
            print(f"       ⚠ {msg}(strict=False: warning only)")
    return abs_cfg, scans, merged, e0_info, norm, xanes_features


def process_xanes_scan(
    paths,
    *,
    absorber: str | None = None,
    edge_energy: float | None = None,
    e0_method: str = "derivative",
    manual_e0: float | None = None,
    post_window=(150, 600),
    despike: bool = False,
    deglitch: list[tuple[float, float]] | None = None,
    deadtime: bool = False,
    mback: bool = False,
    prj_group: str | None = None,
    apply_eshift: bool = False,
) -> NormalizedScan:
    """Run S1-S3 only and return a ``NormalizedScan`` (for short-scan XANES LCF end-members without EXAFS/WT)."""
    _, _, _, _, norm, _ = _prepare_s1_to_s3(
        paths, align=False, absorber=absorber, edge_energy=edge_energy,
        e0_method=e0_method, manual_e0=manual_e0, post_window=post_window,
        strict=False, despike=despike, deglitch=deglitch, deadtime=deadtime,
        reject_outlier_scans=False, mback=mback, prj_group=prj_group,
        apply_eshift=apply_eshift, adapt_short_post_window=True, verbose=False,
    )
    return norm


def process_sample(paths, align: bool = False,
                   ref_foil: str | Path | None = None,
                   absorber: str | None = None,
                   edge_energy: float | None = None,
                   e0_method: str = "derivative", manual_e0: float | None = None,
                   rbkg: float | None = None, kmin: float = 3.0,
                   kmax: float = 12.0, kweight: int = 2,
                   post_window=(150, 600), wt_sigma: float = 1.5,
                   strict: bool = True,
                   despike: bool = False,
                   deglitch: list[tuple[float, float]] | None = None,
                   deadtime: bool = False,
                   reject_outlier_scans: bool = False,
                   mback: bool = False,
                   chi_std=None, chi_std_k=None,
                   clamp_lo: float | None = None,
                   clamp_hi: float | None = None,
                   self_absorption_formula: str | None = None,
                   self_absorption_thickness: float | None = None,
                   self_absorption_density: float | None = None,
                   self_absorption_angles: tuple = (45.0, 45.0),
                   self_absorption_line: str | None = None,
                   prj_group: str | None = None,
                   apply_eshift: bool = False,
                   verbose: bool = True) -> PipelineResult:
    """Execute S1-S6 end-to-end (algorithm is element-agnostic). ``absorber`` configures only reference-edge alignment lookup, S2 edge search window, and ``res.absorber_symbol`` for the fitting chain."""
    abs_cfg, scans, merged, e0_info, norm, xanes_features = _prepare_s1_to_s3(
        paths, align=align, ref_foil=ref_foil, absorber=absorber, edge_energy=edge_energy,
        e0_method=e0_method, manual_e0=manual_e0, post_window=post_window,
        strict=strict, despike=despike, deglitch=deglitch, deadtime=deadtime,
        reject_outlier_scans=reject_outlier_scans, mback=mback,
        prj_group=prj_group, apply_eshift=apply_eshift,
        adapt_short_post_window=False, verbose=verbose,
    )

    # ---- S4 Rbkg ----
    if rbkg is None:
        best, table = athena.optimize_rbkg(norm, kmin=kmin, kmax=kmax,
                                           kweight=kweight)
    else:
        probe = athena.extract_chi_k(norm, rbkg=rbkg, kweight=kweight,
                                     chi_std=chi_std, k_std=chi_std_k,
                                     clamp_lo=clamp_lo, clamp_hi=clamp_hi)
        best = {"rbkg": float(rbkg),
                **athena.measure_shell_metrics(probe, kmin, kmax, kweight),
                "confidence": "manual"}
        table = []
    if verbose:
        print(f"  [S4] Rbkg = {best['rbkg']:.2f} A   confidence {best['confidence']}"
              + (f"  (valid candidates {best['confidence_metrics']['valid_fraction']:.0%},"
                 f" roughness {best['confidence_metrics']['roughness']:.3f})"
                 if "confidence_metrics" in best else ""))


    chi_k = athena.extract_chi_k(norm, rbkg=best["rbkg"], kweight=kweight,
                                 chi_std=chi_std, k_std=chi_std_k,
                                 clamp_lo=clamp_lo, clamp_hi=clamp_hi)


    sigma_mu_k = None
    if merged.sigma_mu is not None:
        e_at_k = float(norm.e0) + np.asarray(chi_k.k, dtype=float) ** 2 / K2
        sigma_mu_k = np.interp(e_at_k, np.asarray(norm.energy, dtype=float),
                               np.asarray(merged.sigma_mu, dtype=float))
    snr = athena.high_k_snr(chi_k, sigma_mu=sigma_mu_k,
                            edge_step=norm.edge_step, kweight=kweight)
    if snr.get("k_snr2") is None:
        snr["single_scan_estimate"] = athena.estimate_single_scan_kmax(
            chi_k, edge_step=norm.edge_step, kweight=kweight)
    if verbose and best.get("intrusion_warning"):
        print(f"       ⚠ {best['intrusion_warning']}")

    sa_info = None
    if self_absorption_formula:
        mode = str((merged.meta or {}).get("mode") or "unknown")
        fluorescence, identity_basis = xafs_io.measurement_identity(merged)
        if fluorescence is not True:
            raise XAFSError(
                "S4.5", f"Self-absorption correction applies only to fluorescence data; current mode={mode} "
                        f"({identity_basis}); transmission or ambiguous xmu "
                        f"cannot be inverted for fluorescence self-absorption")
        if abs_cfg is None:
            raise XAFSError(
                "S4.5", "Self-absorption correction requires the absorber (--absorber) to determine edge/fluorescence line")
        if (self_absorption_thickness is None
                or self_absorption_density is None):
            raise XAFSError(
                "S4.5", "Booth correction requires sample thickness (micrometres) and effective density (g/cm3); "
                        "both are mandatory and must not be assumed")
        line = self_absorption_line or default_fluorescence_line(abs_cfg.edge)
        chi_k, sa_info = athena.booth_self_absorption(
            chi_k, formula=self_absorption_formula, elem=abs_cfg.symbol,
            edge=abs_cfg.edge, line=line, e0=e0_info["e0_sample"],
            thickness_um=float(self_absorption_thickness),
            density=float(self_absorption_density),
            anginp=float(self_absorption_angles[0]),
            angout=float(self_absorption_angles[1]))


        norm_xanes, xa_info = athena.fluo_xanes_self_absorption(
            norm, formula=self_absorption_formula, elem=abs_cfg.symbol,
            edge=abs_cfg.edge, line=line,
            thickness_um=float(self_absorption_thickness),
            density=float(self_absorption_density),
            anginp=float(self_absorption_angles[0]),
            angout=float(self_absorption_angles[1]))
        sa_info["xanes_self_absorption"] = xa_info
        sa_info["xanes_corrected"] = True
        norm = norm_xanes
        xanes_features = athena.extract_xanes_features(
            norm, edge=(abs_cfg.edge if abs_cfg is not None else "K"),
            absorber=(abs_cfg.symbol if abs_cfg else None))
        if verbose:
            med_cf = sa_info.get("correction_factor_median")
            med_cf_str = f"{med_cf:.3f}" if med_cf is not None else "N/A"
            print(f"  [S4.5] Booth self-absorption correction: {sa_info['formula']}  "
                  f"d={sa_info['thickness_um']:g} μm  "
                  f"ρ={sa_info['density']:g} g/cm³  "
                  f"φ/θ={sa_info['anginp']:g}/{sa_info['angout']:g}°  "
                  f"median correction factor={med_cf_str}")
            wl = xanes_features.get("white_line_height")
            wl_str = f"{wl:.3f}" if wl is not None else "N/A"
            print(f"  [S4.5] XANES Troger inversion: alpha={xa_info['alpha']:.3f}  "
                  f"reliable={xa_info['reliable']}  "
                  f"white-line height {wl_str}")
            if not sa_info["reliable"]:
                print("       WARNING correction unreliable: "
                      + sa_info.get("note", "check formula/thickness/density/angles"))
            if sa_info.get("warning"):
                print("       ⚠ " + sa_info["warning"])
            if not xa_info["reliable"]:
                print("       ⚠ " + str(xa_info.get("warning")))
    ft = athena.ft_to_r_space(chi_k.k, chi_k.chi, None, kmin, kmax, kweight)


    shell = (ft.r > 1.0) & (ft.r < 2.6)
    r1 = float(ft.r[shell][np.argmax(ft.magnitude[shell])]) if shell.any() \
        else np.nan


    q_rmin = max(1.0, r1 - 0.5) if np.isfinite(r1) else 1.0
    q_rmax = min(3.4, r1 + 0.5) if np.isfinite(r1) else 2.6
    chi_q = athena.back_ft_to_q_space(ft.r, ft.chi_r, q_rmin, q_rmax)
    if verbose:
        print(f"  [S5] FT first peak = {r1:.3f} Å   k_max = {chi_k.k.max():.1f} Å⁻¹")






    wave_map = larch_wt.continuous_wavelet_transform(
        chi_k, sigma=wt_sigma, kmin=kmin, kmax=kmax,
        kweight=kweight)



    if np.isfinite(r1):
        k_wt, r_wt, _ = larch_wt.locate_shell_near(wave_map, r1)
    else:
        k_wt, r_wt, _ = larch_wt.locate_shell(wave_map, 1.0, 2.6)
    if verbose:
        print(f"  [S6] WT first peak = {r_wt:.3f} Å (k={k_wt:.1f})   "
              f"difference from FT {abs(r_wt - r1):.3f} Å")



    res_out = PipelineResult(scans=scans, merged=merged, e0=e0_info, norm=norm,
                             rbkg=best, chi_k=chi_k, ft=ft, wt=wave_map,
                             r1=r1, r_wt=r_wt, k_wt=k_wt, rbkg_table=table,
                             self_absorption=sa_info,
                             xanes_features=xanes_features,
                             snr=snr,
                             absorber_symbol=absorber,
                             chi_q=chi_q,
                             alignment=dict(
                                 (merged.meta or {}).get("alignment") or {}))
    audit = data_audit.audit_preprocessing(res_out, kmax_used=kmax)
    res_out.audit = audit
    if verbose and audit.get("warnings"):
        for w in audit["warnings"]:
            if not (best.get("intrusion_warning") and w == best["intrusion_warning"]):
                print(f"  [Audit] ⚠ {w}")
    return res_out
