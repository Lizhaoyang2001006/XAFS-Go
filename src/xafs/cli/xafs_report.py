# -*- coding: utf-8 -*-
"""xafs_report.py - Main entry point for catalyst structure-analysis reports and exports.
=================================================================================
Builds on ``athena``, ``artemis``, ``larch_wt``, and ``xafs_plots`` to emit a complete
output bundle under ``xafs_out/<report>/``:

  Figures (default ``--plot structure``, PNG 300 dpi)
    <stem>_structure_main.png     6-panel catalyst coordination overview (XANES, dμ/dE, k fit, R path decomposition, WT, gate card)
    <stem>_shell_dissection.png   3-panel shell discrimination and true bond-length check (multi-k-weight |FT|, phase-corrected R, WT profiles)
    <stem>_fit_table.png          CN fit parameter table (Table S style)
    <stem>_candidates_compare.png (only with ``--plot full`` when identification rankings exist)

  Tables (ready to use)
    <stem>_fit_table.csv    7-column frozen baseline fit table (utf-8-sig)
    <stem>_fit_table.md     Markdown fit table (for reports and manuscripts)
    <stem>_summary.csv      compact catalyst structure, physics, and gate summary table
    <stem>_indicators.csv   key physical indicators (name, value, unit, note)
    <stem>_report.html      single-file HTML report (inline images, gate summary at top)
    <stem>_meta.json        parameter, gate, decision, and structure-identification ledger
    <stem>_structure_id.json  ranked structural candidates (full list + top 3)

  Per-panel spectral exports (matching plotted panels)
    <stem>_mu.csv           E, μ(scan1..3), μ(merged)
    <stem>_xanes.csv        E, μ, pre-edge baseline, μ_norm, μ_flat
    <stem>_chik.csv         k, χ(k), k²χ(k)
    <stem>_chir.csv         R, Re χ(R), Im χ(R), |χ(R)|
    <stem>_chiq.csv         first-shell back-FT χ(q): q, Re, Im, |χ(q)|
    <stem>_wavelet.csv      W(R, k) matrix (rows=k, columns=R)

Dependency order: core ← io ← athena ← {artemis, larch_wt} ← {xafs_plot_special, xafs_plots} ← this module.

Usage:
    python xafs_report.py <files...> --absorber Fe [--edge K]
                          [--fit-motif ID] [--no-fit] [--plot {none,structure,full,paper}]
    python xafs_report.py            # no file arguments -> built-in demo
    python xafs_report.py --demo     # explicitly run built-in demo

Generic mode never hardcodes Fe ranges, shell labels, or a second standard: axes
scale automatically with E0 and k-window, and fit tables derive from S7 motif or L1
results. The built-in demo exists solely to verify layout.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as _dt
import html
import json
import sys
import threading
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: E402,F401
from xafs.paths import REPO_ROOT as ROOT  # noqa: E402

import artemis          # noqa: E402
import athena           # noqa: E402
import cn_table          # noqa: E402
import larch_wt         # noqa: E402
import result_qualification  # noqa: E402
import xafs_config      # noqa: E402
import xafs_fit         # noqa: E402
import xafs_io          # noqa: E402
import xafs_lcf         # noqa: E402
import xafs_pipeline    # noqa: E402
import xafs_plot_special  # noqa: E402
import xafs_plots       # noqa: E402
import xafs_provenance  # noqa: E402
import xafs_writer      # noqa: E402
import structure_id     # noqa: E402
from absorber import get_absorber, resolve_s02_spec    # noqa: E402
from xafs_core import XAFSConfigError, XAFSDataError  # noqa: E402


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DATA = ROOT / "data" / "tutorial_data"


S02 = get_absorber("Fe").s02
KMIN, KMAX = 3.0, 12.0
SCAN_COLORS = ("#a50026", "#f46d43", "#fdae61")

SHELLS = [("Fe–O", 1.0, 1.8), ("Fe–Fe(1)", 2.2, 3.2), ("Fe–Fe(2)", 3.3, 3.9)]


# ================================================================

# ================================================================

def process_scans(files, absorber: str = "Fe", strict: bool = False,
                  kmin: float = KMIN, kmax: float = KMAX,
                  kweight: int = 2,
                  e0_method: str = "derivative",
                  manual_e0: float | None = None,
                  rbkg: float | None = None,
                  post_window=(150.0, 600.0),
                  despike: bool = False,
                  deglitch: list[tuple[float, float]] | None = None,
                  deadtime: bool = False,
                  reject_outlier_scans: bool = False,
                  self_absorption_formula: str | None = None,
                  self_absorption_thickness: float | None = None,
                  self_absorption_density: float | None = None,
                  self_absorption_angles: tuple = (45.0, 45.0),
                  self_absorption_line: str | None = None,
                  mback: bool = False, chi_std=None, chi_std_k=None,
                  clamp_lo: float | None = None,
                  clamp_hi: float | None = None,
                  prj_group: str | None = None,
                  apply_eshift: bool = False,
                  ref_foil: str | Path | None = None) -> dict:
    """Read, align (with downgrade), merge, determine E0, normalize, optimize Rbkg, extract χ(k), FT, and WT.

        Orchestration delegates to ``xafs_pipeline.process_sample`` (shared with ``run_xafs``);
        this helper flattens ``PipelineResult`` into a plotting dictionary for this module.
    """




    import run_xafs
    kmax, kmax_clamp = run_xafs.bounded_kmax(kmax, absorber)
    res = xafs_pipeline.process_sample(
        files, align=(ref_foil is None), ref_foil=ref_foil, absorber=absorber,
        e0_method=e0_method, manual_e0=manual_e0, rbkg=rbkg,
        kmin=kmin, kmax=kmax, kweight=kweight,
        post_window=post_window,
        strict=strict, despike=despike, deglitch=deglitch,
        deadtime=deadtime,
        reject_outlier_scans=reject_outlier_scans,
        mback=mback, chi_std=chi_std, chi_std_k=chi_std_k,
        clamp_lo=clamp_lo, clamp_hi=clamp_hi,
        self_absorption_formula=self_absorption_formula,
        self_absorption_thickness=self_absorption_thickness,
        self_absorption_density=self_absorption_density,
        self_absorption_angles=self_absorption_angles,
        self_absorption_line=self_absorption_line,
        prj_group=prj_group,
        apply_eshift=apply_eshift)
    res.data_sha256 = cn_table.data_sha256(files)
    res.kmax_clamp = kmax_clamp
    return {"scans": res.scans, "merged": res.merged, "e0": res.e0["e0_sample"],
            "norm": res.norm, "rbkg": res.rbkg, "chi_k": res.chi_k,
            "ft": res.ft, "wt": res.wt, "r1": res.r1, "result": res,
            "xanes_features": res.xanes_features}


def white_line(st: dict):
    """Locate the white line (maximum of the normalized spectrum within E0 ± window); returns ``(energy, height)``."""
    e0, norm = st["e0"], st["norm"]
    m = (norm.energy >= e0 - 10) & (norm.energy <= e0 + 30)
    i = int(np.argmax(norm.mu_norm[m]))
    return float(norm.energy[m][i]), float(norm.mu_norm[m][i])


def feff_ss_paths(sites, rmax, workdir, title, ss_max=4.1,
                  absorber: str = "Fe", edge: str = "K"):
    """Generate (or reuse cached) FEFF paths and return single-scattering rows sorted by Reff."""
    workdir = Path(workdir)
    if not list(workdir.glob("feff*.dat")):
        inp = artemis.build_feff_input(sites, absorber=absorber, rmax=rmax,
                                       title=title, edge=edge)
        artemis.run_feff6l(inp, workdir)
    rows = artemis.describe_paths(sorted(workdir.glob("feff*.dat")), 40)
    return sorted((r for r in rows if r["legs"] == 2 and r["reff"] <= ss_max),
                  key=lambda r: r["reff"])


def pick_paths(workdir, expected):
    """Select representative paths for effective shells by ``(filename, expected Reff)``.

        Representative paths for merged shells (ΔReff < π/(2Δk) ≈ 0.26 Å) are frozen once
        validated against benchmarks: swapping paths within the same shell alters F(k)/φ(k)
        and drifts fitted N and R-factor (e.g., changing Fe-Fe(2) from 3.87 to 3.93 Å drifted
        N from 1.0 to 3.8). Reff values are validated explicitly so any FEFF cache drift fails
        during path selection rather than entering the fit.
    """
    workdir = Path(workdir)
    files, rows = [], []
    for fname, reff_want in expected:
        f = workdir / fname
        row = artemis.describe_paths([f], 1)[0]
        if abs(row["reff"] - reff_want) > 0.01:
            raise XAFSDataError(
                "FEFF", f"{fname} has Reff={row['reff']:.3f} A, "
                        f"which differs from reference {reff_want} A; FEFF cache may have been rebuilt; "
                        f"revalidate representative paths before updating the expected table")
        files.append(f)
        rows.append(row)
    return files, rows


# ================================================================

# ================================================================

def _style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "axes.linewidth": 1.0, "font.size": 11,
    })


# ================================================================

# ================================================================

def _fmt(p, sf=None):
    ne = artemis.nidp_scaled_error(p.n_err, sf)
    re_val = artemis.nidp_scaled_error(p.delta_r_err, sf)
    n = (f"{p.degeneracy:.1f}±{ne:.1f}" if ne is not None
         else f"{p.degeneracy:.0f}")
    return n, f"{p.r:.3f}±{re_val:.3f}"


def fit_table_rows(fits) -> list:
    """Convert ``fits: [(sample_name, [shell_names...], FitResult), ...]`` into table body rows."""
    rows = []
    for sample, shells, fit in fits:
        sf = getattr(fit, "nidp_scale_factor", None)
        e0_err = artemis.nidp_scaled_error(fit.delta_e0_err, sf)
        for i, p in enumerate(fit.paths):
            n, r = _fmt(p, sf)
            rows.append([
                sample if i == 0 else "",
                shells[i], n, r, f"{p.sigma2:.4f}",
                f"{fit.delta_e0:+.1f}±{e0_err:.1f}" if i == 0 else "",
                f"{fit.r_factor:.4f}" if i == 0 else "",
                "" if p.c3 is None else f"{p.c3:+.2e}",
            ])
    return rows


def fit_rows_from_output(sample: str, fit_out: dict | None, *,
                         gate_diagnostic: bool = True) -> list:
    """Convert S7 output (motif or L1) into fit table rows without requiring a second standard.

        Fail-closed by default: unauthorized CN/weight values display as ``n/a (gated)``.
        Pass ``gate_diagnostic=False`` only when reproducing historical numerical baselines.
    """
    if not fit_out:
        return []
    qual = result_qualification.assess_fit_qualification(fit_out)
    if not gate_diagnostic:
        gated = False
    elif fit_out.get("mode") == "motif_weights":
        gated = not bool(qual["weights_claim_allowed"])
    else:
        gated = not bool(qual["cn_claim_allowed"])
    if fit_out.get("mode") in ("motif", "motif_weights"):
        labels = [sh["label"] for sh in fit_out["shells"]]
        rows = fit_table_rows([(sample, labels, fit_out["fit"])])


        if gated:
            for row in rows:
                row[2] = "n/a (gated)"
        return rows
    l1 = fit_out["l1"]
    n = f"{l1['N']:.1f}"
    l1_n_err = (l1.get("N_err_nidp") if l1.get("N_err_nidp") is not None
                else l1.get("N_err"))
    if l1_n_err is not None:
        n += f"±{l1_n_err:.1f}"
    r = f"{l1['R']:.3f}"
    if l1.get("R_err") is not None:
        r += f"±{l1['R_err']:.3f}"
    if gated:
        n = "n/a (gated)"
    return [[sample, f"{l1.get('ligand', 'X')} first shell", n, r,
             f"{l1['sigma2']:.4f}", f"{l1['delta_e0']:+.1f}",
             f"{l1['rf']:.4f}",
             "" if l1.get("c3") is None else f"{float(l1['c3']):+.2e}"]]



FIT_HEADER = xafs_writer.FIT_HEADER


def plot_fit_table(rows: list, out: Path, stem: str, title: str,
                   s02: float = S02, kmin: float = KMIN,
                   kmax: float = KMAX, weights_mode: bool = False,
                   kweights=None, qualification_note: str | None = None):
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=18)
    headers = list(FIT_HEADER)
    if weights_mode:
        headers[2] = "N_eff"


    has_c3 = any(len(r) > 7 and str(r[7]).strip() for r in rows)
    if has_c3:
        headers.append("C3 (Å³)")
        table_rows = rows
        widths = [0.19, 0.21, 0.09, 0.13, 0.11, 0.11, 0.08, 0.10]
    else:
        table_rows = [r[:7] for r in rows]
        widths = [0.20, 0.23, 0.10, 0.14, 0.12, 0.12, 0.09]
    max_sample_len = max((len(str(r[0])) for r in rows), default=8)
    tbl = ax.table(cellText=table_rows, colLabels=headers, cellLoc="center",
                   loc="center", colWidths=widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5 if max_sample_len > 22 else 9.5 if max_sample_len > 15 else 10)
    tbl.scale(1, 1.9)
    group_first = {1}
    r = 1
    while r < len(rows):
        if rows[r][0]:
            group_first.add(r + 1)
        r += 1
    for (r, c), cell in tbl.get_celld().items():
        cell.set_linestyle(":")
        if r == 0 or r in group_first:
            cell.set_linestyle("-")
            cell.set_edgecolor("#444444")
        if r == 0:
            cell.set_facecolor("#f0f0f0")
            cell.set_text_props(fontweight="bold")
    if kweights is None:
        kw_txt = "2"
    elif isinstance(kweights, (list, tuple)):
        kw_txt = ", ".join(str(int(w)) for w in kweights) if kweights else "2"
    else:
        kw_txt = str(kweights)
    foot = ("$^a$CN: coordination numbers. $^b$R: bond distance. "
            "$^c\\sigma^2$: Debye-Waller factors. "
            "$^d\\Delta E_0$: the inner potential correction. "
            "R-factor: goodness of fit.\n"
            f"$S_0^2$ = {s02} fixed. Scattering paths from FEFF6; "
            "same-shell paths are represented by the highest-degeneracy "
            "path with summed N.\n"
            f"Fit ranges: $k$ = {kmin:g}–{kmax:g} Å$^{{-1}}$, "
            f"$k_{{\\rm weight}}$ = {kw_txt}; R range is shown per fit. "
            f"CN absolute systematic budget ≈ ±"
            f"{100 * xafs_fit.CN_SYSTEMATIC_BUDGET['relative_1sigma']:.0f}% "
            "(1σ); quoted errors are formal only.")
    if weights_mode:
        foot = ("$^a$N: effective degeneracy $N_{\\rm cryst}w$ "
                "(NOT coordination number). $^b$R: bond distance. "
                "$^c\\sigma^2$: Debye-Waller factors. "
                "$^d\\Delta E_0$: the inner potential correction. "
                "R-factor: goodness of fit.\n"
                f"$S_0^2$ = {s02} fixed. Mixture weights are linear "
                "combination fractions of component χ, not independent "
                "phase quantification. Scattering paths from FEFF6.\n"
                f"Fit ranges: $k$ = {kmin:g}–{kmax:g} Å$^{{-1}}$, "
                f"$k_{{\\rm weight}}$ = {kw_txt}; R range is shown per fit. "
                "Phase-fraction reliability is reported separately "
                "(weights_reliable).")
    if qualification_note:
        foot += "\nResult qualification: " + str(qualification_note)
    fig.text(0.02, 0.02, foot, fontsize=8.5, va="bottom")
    xafs_writer.safe_savefig(fig, out / f"{stem}_fit_table.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_fit_table(rows: list, out: Path, stem: str):
    """Export the fit parameter table CSV; formatting and overwrite protection delegate to ``xafs_writer``."""
    return xafs_writer.write_fit_table(rows, out, stem)


# ================================================================

# ================================================================

def export_indicators(st: dict, fit_l, fit_f, out: Path, stem: str,
                      sample: str = "lepidocrocite (γ-FeOOH)",
                      edge_label: str = "Fe K-edge", s02: float = S02,
                      shells=SHELLS, kmin: float = KMIN,
                      kmax: float = KMAX):
    wt, chi = st["wt"], st["chi_k"]
    wl_e, wl_h = white_line(st)
    shell_peaks = []
    for label, lo, hi in shells:
        k_p, r_p, _ = larch_wt.locate_shell(wt, lo, hi)
        shell_peaks.append((label, k_p, r_p))
    rows = [
        ("sample", sample, "", "Sample"),
        ("absorbing_edge", edge_label, "", "Absorption edge (prevents element misassignment)"),
        ("e0", f"{st['e0']:.2f}", "eV", "E0 by first-derivative peak, merged spectrum"),
        ("edge_step", f"{st['norm'].edge_step:.4f}", "Δμ", "Normalized edge step"),
        ("white_line", f"{wl_e:.1f} eV, height {wl_h:.2f}", "",
         "White-line position and normalized height"),
        ("post_edge_plateau", f"{st['norm'].plateau:.3f}", "",
         "Post-edge plateau (normalized should be about 1)"),
        ("rbkg", f"{st['rbkg']['rbkg']:.2f}", "Å",
         f"AUTOBK cut-off, confidence = {st['rbkg']['confidence']}"),
        ("k_data_range",
         f"{chi.k[chi.k > 2.0].min():.2f}–{chi.k.max():.2f}", "Å⁻¹",
         "Data k coverage (from k>2)"),
        ("k_window", f"{kmin:.0f}–{kmax:.0f}", "Å⁻¹",
         f"FT and fit window (kweight={int(getattr(st.get('ft') or getattr(st.get('result'), 'ft', None), 'kweight', 2))}, dk=1)"),
        ("ft_first_peak", f"{st['r1']:.3f}", "Å",
         "|chi(R)| first peak (not phase-corrected)"),
        ("phase_correction", "not applied", "",
         "Uncorrected R is about 0.4-0.5 A shorter than the true bond length"),
        ("s02", f"{s02}", "", "Amplitude factor fixed from a standard"),
        ("delta_e0",
         f"{fit_l.delta_e0:+.2f}±{artemis.nidp_scaled_error(fit_l.delta_e0_err, getattr(fit_l, 'nidp_scale_factor', None)):.2f}",
         "eV",
         "Inner-potential correction (acceptance |Delta E0| < 15 eV; IFEFFIT N_idp-scaled error)"),
        ("r_factor_primary", f"{fit_l.r_factor:.4f}", "",
         "Main-sample goodness of fit"),
        ("r_factor_calibration", f"{fit_f.r_factor:.4f}", "",
         "Standard goodness of fit"),
        ("fit_points_vs_vars",
         f"{fit_l.n_independent:.1f} vs {fit_l.n_variables}", "",
         "Independent points vs variables (must have vars < points)"),
        ("cn_systematic_budget",
         f"±{100 * xafs_fit.CN_SYSTEMATIC_BUDGET['relative_1sigma']:.0f}% (1σ)",
         "", xafs_fit.CN_SYSTEMATIC_BUDGET["note"]),
    ]
    _sf_ind = getattr(fit_l, "nidp_scale_factor", None)
    if _sf_ind is not None:
        rows.append(("nidp_scale_factor", f"{float(_sf_ind):.4f}", "",
                     "IFEFFIT N_idp formal-error scaling factor"))
    for label, k_p, r_p in shell_peaks:
        key = label.replace("–", "-").replace(" ", "_")
        rows.append((f"wt_{key}_peak", f"k={k_p:.1f}, R={r_p:.2f}",
                     "Å⁻¹, Å", f"Wavelet {label} strongest response position"))
    for i, p in enumerate(fit_l.paths):
        name = (shells[i][0] if i < len(shells) else p.label)
        n, r = _fmt(p, _sf_ind)
        _s2e = artemis.nidp_scaled_error(p.sigma2_err, _sf_ind)
        _s2_txt = (f"{p.sigma2:.4f}±{_s2e:.4f} Å²"
                   if _s2e is not None else f"{p.sigma2:.4f} Å²")
        rows.append((f"fit_{name}",
                     f"N={n}, R={r} Å, σ²={_s2_txt}", "",
                     "Shell fit values (N is fitted coordination number; IFEFFIT N_idp-scaled errors)"))
    if fit_l.correlation is not None and fit_l.parameter_names:
        c = np.array(fit_l.correlation, dtype=float, copy=True)
        np.fill_diagonal(c, 0.0)
        if c.size:
            ij = np.unravel_index(np.argmax(np.abs(c)), c.shape)
            val = abs(float(c[ij]))
            if val > 0:
                rows.append(
                    ("max_parameter_correlation",
                     f"{val:.3f} ({fit_l.parameter_names[ij[0]]} vs "
                     f"{fit_l.parameter_names[ij[1]]})", "",
                     "Strongest parameter correlation; above 0.9 error bars cannot be read independently"))
    xafs_writer.write_csv(out / f"{stem}_indicators.csv",
                          ["indicator", "value", "unit", "Description"], rows)
    return rows


def parse_shell_spec(spec: str | None) -> list:
    """Parse ``"Fe-O:1.0:1.8,Fe-Fe:2.2:3.2"`` into a list of shell windows."""
    if not spec:
        return []
    out = []
    for item in spec.split(","):
        parts = item.strip().split(":")
        if len(parts) != 3:
            raise XAFSDataError(
                "REPORT", f"--shells item {item!r} format must be label:lo:hi")
        label, lo, hi = parts[0].strip(), float(parts[1]), float(parts[2])
        if hi <= lo:
            raise XAFSDataError(
                "REPORT", f"--shells item {item!r} must have hi greater than lo")
        out.append((label, lo, hi))
    return out


def _pretty_shell_labels(labels) -> list:
    """Format machine labels such as ``Fe-O@2.04`` into plot labels like ``Fe-O`` or ``Fe-Fe(1)``."""
    counts = {}
    out = []
    for raw in labels:
        base = raw.split("@")[0]
        if "-" in base:
            absorber, el = base.split("-", 1)
        else:
            absorber, el = "", base
        counts[el] = counts.get(el, 0) + 1
        idx = counts[el]
        if el == absorber or idx > 1:
            out.append(f"{absorber}–{el}({idx})")
        else:
            out.append(f"{absorber}–{el}")
    return out






_REF_K_CACHE: dict = {}
_REF_K_CACHE_LOCK = threading.RLock()


def clear_ref_k_cache() -> None:
    """Explicitly invalidate the reference k-peak cache for tests or long-lived services."""
    with _REF_K_CACHE_LOCK:
        _REF_K_CACHE.clear()


def auto_ref_k_peaks(res, fit_obj, absorber_symbol: str):
    """B9-2: Automatically generate the WT elemental k_peak ruler (reusing FEFF cache at ``r_bond=2.2``, ``σ²=0.003``).

        Element set = scattering elements from fit paths ∪ {O, absorber}; cached per
        ``(absorber, edge, elements, k/WT parameters)``. Returns ``None`` when fit results or
        paths are absent rather than fabricating a ruler.
    """
    if fit_obj is None or not getattr(fit_obj, "paths", None):
        return None
    elements = []
    for path in fit_obj.paths:
        el = artemis._path_ligand(path, absorber_symbol)
        if el and el not in elements:
            elements.append(el)
    for el in ("O", absorber_symbol):
        if el and el not in elements:
            elements.append(el)
    wt = getattr(res, "wt", None)
    sigma = float(getattr(wt, "sigma", 1.5))
    key = (str(absorber_symbol), float(fit_obj.kmin), float(fit_obj.kmax),
           int(res.ft.kweight), round(sigma, 6), tuple(elements))
    with _REF_K_CACHE_LOCK:
        cached = _REF_K_CACHE.get(key)
    if cached is None:
        computed = structure_id.reference_element_k_peaks(
            absorber_symbol, elements=tuple(elements), r_bond=2.2,
            sigma2=0.003, kmin=float(fit_obj.kmin),
            kmax=float(fit_obj.kmax), kweight=int(res.ft.kweight),
            wt_sigma=sigma)
        with _REF_K_CACHE_LOCK:

            cached = _REF_K_CACHE.setdefault(key, computed)
    return cached


def shells_from_fit(fit_out: dict, absorber_symbol: str | None = None) -> list:
    """Derive FT annotation windows from S7 results (uncorrected FT peaks lie ~0.4-0.5 Å below fitted R)."""
    if not fit_out:
        return []
    if fit_out.get("mode") in ("motif", "motif_weights"):
        labels = _pretty_shell_labels(
            [sh["label"] for sh in fit_out["shells"]])
        shells = []
        for label, p in zip(labels, fit_out["fit"].paths):
            lo = max(0.0, p.r - 0.85)
            hi = max(lo + 0.20, p.r - 0.05)
            shells.append((label, lo, hi))
        return shells
    l1 = fit_out.get("l1") or {}
    if "R" in l1:
        lo = max(0.0, float(l1["R"]) - 0.85)
        hi = max(lo + 0.20, float(l1["R"]) - 0.05)
        ligand = l1.get("ligand", "X")
        label = (f"{absorber_symbol}–{ligand} (L1)"
                 if absorber_symbol else f"{ligand} first shell")
        return [(label, lo, hi)]
    return []


def fit_summary(fit_out: dict | None) -> dict:
    """Convert an S7 result containing ``FitResult`` into a JSON-serializable summary dict."""
    if not fit_out:
        return {"mode": "skipped"}
    summary = {k: v for k, v in fit_out.items()
               if k not in ("structure", "fit")}
    fit = fit_out.get("fit")
    if fit is not None:
        sf = getattr(fit, "nidp_scale_factor", None)

        def _sc(val):
            return artemis.nidp_scaled_error(val, sf)

        def _sc_opt(val):
            return None if (val is None or sf is None) else artemis.nidp_scaled_error(val, sf)

        mix_w = ([{"group": w["group"], "weight": float(w["weight"]),
                   "weight_err": _sc(w["weight_err"]),
                   "weight_err_grid": float(w["weight_err"])}
                  for w in fit.mixture_weights]
                 if fit.mixture_weights else None)
        summary["fit"] = {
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
            "fit_space": fit.fit_space,
            "aic": fit.aic, "bic": fit.bic,
            "bvs": fit.bvs, "bvs_target": fit.bvs_target,
            "bvs_chi2": fit.bvs_chi2,
            "kweights": list(fit.kweights or ()),
            "r_factors_by_kweight": (fit.r_factors_by_kweight or {}),
            "epsilon_r": fit.epsilon_r,
            "chi_square": fit.chi_square,
            "reduced_chi_square": fit.reduced_chi_square,
            "lattice_strain": fit.lattice_strain,
            "lattice_strain_err": _sc(fit.lattice_strain_err),
            "mixture_weights": mix_w,
            "parameter_names": fit.parameter_names,
            "correlation": (np.round(fit.correlation, 5).tolist()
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
                       "sigma2_at_bound": p.sigma2_at_bound,
                       "c3": p.c3,
                       "c3_err": _sc(p.c3_err),
                       "c3_at_bound": p.c3_at_bound,
                       "c4": p.c4,
                       "c4_err": _sc(p.c4_err),
                       "c4_at_bound": p.c4_at_bound}
                      for p in fit.paths],
        }
        rdf_tab = xafs_fit.rdf_table(fit)
        if rdf_tab["summary"]:
            summary["rdf"] = rdf_tab["summary"]
    return summary


def export_indicators_single(st: dict, fit_out: dict | None, out: Path,
                             stem: str, sample: str, edge_label: str,
                             s02: float | None, shells: list,
                             kmin: float = KMIN, kmax: float = KMAX):
    """Export the indicators table for an arbitrary sample without assuming a second standard fit."""
    chi = st["chi_k"]
    wl_e, wl_h = white_line(st)
    xf = st.get("xanes_features") or {}

    def _opt(key, fmt):
        value = xf.get(key)
        return "unavailable" if value is None else format(value, fmt)

    neck = ("present" if xf.get("neck_shoulder_present") else "absent")
    split = float(xf.get("derivative_split_eV") or 0.0)
    rows = [
        ("sample", sample, "", "Sample"),
        ("absorbing_edge", edge_label, "", "Absorption edge (prevents element misassignment)"),
        ("e0", f"{st['e0']:.2f}", "eV", "E0 by first-derivative peak, merged spectrum"),
        ("edge_step", f"{st['norm'].edge_step:.4f}", "Δμ", "Normalized edge step"),
        ("white_line", f"{wl_e:.1f} eV, height {wl_h:.2f}", "",
         "White-line position and normalized height"),
        ("e_half_height", _opt("e_half_height", ".2f"), "eV",
         "Flattened-spectrum half-height energy (0.5 crossing, linear interpolation)"),
        ("white_line_height", _opt("white_line_height", ".4f"), "",
         "Flattened-spectrum white-line height (maximum in [E0-2, E0+30])"),
        ("pre_edge_area", _opt("pre_edge_area", ".4f"), "eV",
         "Pre-edge peak area (endpoint-line baseline subtracted, >=0)"),
        ("pre_edge_centroid", _opt("pre_edge_centroid", ".2f"), "eV",
         "Pre-edge area-weighted centroid (Pseudo-Voigt decomposition, B6-3)"),
        ("pre_edge_n_peaks", str(xf.get("pre_edge_n_peaks") or 0), "",
         "Number of pre-edge components (1 or 2; fallback uses linear-baseline peak)"),
        ("pre_edge_voigt_r_factor", _opt("pre_edge_voigt_r_factor", ".4f"), "",
         "Pre-edge Pseudo-Voigt decomposition residual factor"),
        ("xanes_neck_shoulder", neck, "",
         f"Shoulder peak; derivative doublet spacing {split:.2f} eV"
         + ("(risk of E0 jump)" if xf.get("e0_jump_risk") else "")),
        ("e0_jump_risk", str(bool(xf.get("e0_jump_risk"))), "",
         "Derivative doublet peaks are nearly equal; E0 may jump 3-6 eV between steps"),
        ("post_edge_plateau", f"{st['norm'].plateau:.3f}", "",
         "Post-edge plateau (normalized should be about 1)"),
        ("rbkg", f"{st['rbkg']['rbkg']:.2f}", "Å",
         f"AUTOBK cut-off, confidence = {st['rbkg']['confidence']}"),
        ("k_data_range",
         f"{chi.k[chi.k > 2.0].min():.2f}–{chi.k.max():.2f}", "Å⁻¹",
         "Data k coverage (from k>2)"),
        ("k_window", f"{kmin:.0f}–{kmax:.0f}", "Å⁻¹",
         f"FT and fit window (kweight={int(getattr(st.get('ft') or getattr(st.get('result'), 'ft', None), 'kweight', 2))}, dk=1)"),
        ("ft_first_peak", f"{st['r1']:.3f}", "Å",
         "|chi(R)| first peak (not phase-corrected)"),
        ("phase_correction", "not applied", "",
         "Uncorrected R is about 0.4-0.5 A shorter than the true bond length"),
        ("s02", "unavailable" if s02 is None else f"{s02}", "",
         "Amplitude factor fixed from a standard"),
    ]
    kc = np.asarray(getattr(st["wt"], "k_centers", []), dtype=float)
    kc_min = float(np.nanmin(kc)) if kc.size else float("-inf")
    kc_max = float(np.nanmax(kc)) if kc.size else float("inf")
    try:
        wt_sanity = xafs_plot_special.assess_wt_shell_sanity(
            st.get("result") or st, fit_out)
    except Exception:  # noqa: BLE001
        wt_sanity = {}
    sanity_by_norm = {
        str(s["label"]).replace("–", "-"): s
        for s in (wt_sanity.get("shells") or [])
    }
    for label, lo, hi in shells:
        key = label.replace("–", "-").replace(" ", "_")
        sh_info = sanity_by_norm.get(label.replace("–", "-"))
        if sh_info is not None:
            k_p = float(sh_info["k_peak"])
            r_p = float(sh_info.get("r_peak", sh_info["r_anchor"]))
        else:
            k_p, r_p, _ = larch_wt.locate_shell(st["wt"], lo, hi)
        tags = []
        if k_p <= kc_min + 0.05:
            tags.append("edge! pinned to left boundary; do not use as elemental evidence")
        elif k_p >= kc_max - 0.05:
            tags.append("edge! pinned to right boundary; beware high-frequency noise")
        if sh_info and sh_info.get("masked_by_heavy"):
            kth = sh_info.get("k_peak_th")
            th_s = f"{float(kth):.1f}" if kth is not None and np.isfinite(kth) else "~5.2"
            tags.append(f"masked by {sh_info['masked_by']}; FEFF theory k about {th_s}; do not mistake for a heavy-scatterer peak")
        elif sh_info and sh_info.get("light_heavy_mismatch"):
            tags.append("light-on-heavy mismatch! Light shell falls in high-k region; possible missing heavy scatterer")
        edge_tag = f" [{'; '.join(tags)}]" if tags else ""
        rows.append((f"wt_{key}_peak", f"k={k_p:.1f}, R={r_p:.2f}",
                     "Å⁻¹, Å", f"Wavelet {label} strongest response position{edge_tag}"))
    if fit_out is None:
        rows.append(("fit", "skipped", "", "S7 not run (--no-fit)"))
    elif fit_out.get("mode") in ("motif", "motif_weights"):
        fit = fit_out["fit"]
        _sf = getattr(fit, "nidp_scale_factor", None)
        is_weights = fit_out.get("mode") == "motif_weights"
        rows.extend([
            ("delta_e0",
             f"{fit.delta_e0:+.2f}±{artemis.nidp_scaled_error(fit.delta_e0_err, _sf):.2f}",
             "eV",
             "Inner-potential correction (acceptance |Delta E0| < 15 eV; IFEFFIT N_idp-scaled error)"),
            ("r_factor", f"{fit.r_factor:.4f}", "", "Goodness of fit"),
            ("fit_space", fit.fit_space, "",
             "Fit space (r/q/wt; R-factor is not comparable across spaces)"),
            ("aic",
             "unavailable" if fit.aic is None else f"{fit.aic:.3f}", "",
             "AIC = n ln(RSS/n)+2k (comparable only within same data/space)"),
            ("bic",
             "unavailable" if fit.bic is None else f"{fit.bic:.3f}", "",
             "BIC = n ln(RSS/n)+k ln n (stronger penalty for extra parameters)"),
            ("bvs",
             "unavailable" if fit.bvs is None else f"{fit.bvs:.4f}", "vu",
             "Bond valence sum (emitted when soft restraint is enabled, target "
             + ("n/a" if fit.bvs_target is None else f"{fit.bvs_target:.3f}")
             + "); χ²_BVS="
             + ("n/a" if fit.bvs_chi2 is None else f"{fit.bvs_chi2:.4g}")),
            ("fit_points_vs_vars",
             f"{fit.n_independent:.1f} vs {fit.n_variables}", "",
             "Independent points vs variables (must have vars < points)"),
            ("epsilon_r",
             "unavailable" if fit.epsilon_r is None
             else f"{fit.epsilon_r:.4g}", "Å⁻²",
             "High-R [15,25] A noise estimate epsilon_R (IFEFFIT convention)"),
            ("reduced_chi_square",
             "unavailable" if fit.reduced_chi_square is None
             else f"{fit.reduced_chi_square:.4g}", "",
             "chi2_nu = chi2 / max(N_idp - N_var, 1); interpret with epsilon_R"),
        ])
        if _sf is not None:
            rows.append(
                ("nidp_scale_factor", f"{float(_sf):.4f}", "",
                 "IFEFFIT N_idp formal-error scaling factor"))
        sft = fit_out.get("shell_f_test")
        if sft:
            conf = sft.get("confidence")
            fval = sft.get("F")
            if conf is None:
                rows.append(
                    ("outer_shells_f_test_confidence", "unavailable", "",
                     "Nested-shell F-test not generated: " + str(sft.get("error", ""))))
            else:
                rows.append(
                    ("outer_shells_f_test_confidence", f"{conf:.4f}", "",
                     "Added-shell F-test confidence (>=0.95 and dfd>=1 is significant); "
                     f"F={float(fval):.4g}, dfn={sft.get('dfn')}, "
                     f"dfd={float(sft.get('dfd', 0.0)):.2f}, "
                     f"significant={bool(sft.get('significant'))}"))
        if is_weights:
            for w in (fit_out.get("mixture_weights") or []):
                w_err_disp = (float(w["weight_err"]) if "weight_err_grid" in w
                              else artemis.nidp_scaled_error(w["weight_err"], _sf))
                rows.append(
                    (f"phase_fraction_{w['group']}",
                     f"{w['weight']:.4f}±{w_err_disp:.4f}", "",
                     "Phase fractions (linear chi weights summing to 1; IFEFFIT N_idp-scaled formal errors)"))
        for p in fit.paths:
            n, r = _fmt(p, _sf)
            _s2e = artemis.nidp_scaled_error(p.sigma2_err, _sf)
            _s2_txt = (f"{p.sigma2:.4f}±{_s2e:.4f} Å²"
                       if _s2e is not None else f"{p.sigma2:.4f} Å²")
            if is_weights:
                rows.append((f"fit_{p.label}",
                             f"N_eff={n}, R={r} Å, σ²={_s2_txt}", "",
                             "Shell effective degeneracy N_crystal*w (not coordination number; IFEFFIT N_idp-scaled errors)"))
            else:
                _c3e = artemis.nidp_scaled_error(p.c3_err, _sf)
                c3_txt = ("" if p.c3 is None else
                          f", C3={p.c3:+.2e}±{(_c3e or 0.0):.1e} Å³")
                rows.append((f"fit_{p.label}",
                             f"N={n}, R={r} Å, σ²={_s2_txt}"
                             + c3_txt, "",
                             "Shell fit values (N is total shell coordination number; IFEFFIT N_idp-scaled errors)"
                             + ("; C3 is the anharmonic third cumulant" if p.c3 is not None
                                else "")))
        if fit.correlation is not None and fit.parameter_names:
            c = np.array(fit.correlation, dtype=float, copy=True)
            np.fill_diagonal(c, 0.0)
            if c.size:
                ij = np.unravel_index(np.argmax(np.abs(c)), c.shape)
                val = abs(float(c[ij]))
                if val > 0:
                    rows.append(
                        ("max_parameter_correlation",
                         f"{val:.3f} ({fit.parameter_names[ij[0]]} vs "
                         f"{fit.parameter_names[ij[1]]})", "",
                         "Strongest parameter correlation; above 0.9 error bars cannot be read independently"))
    else:
        l1 = fit_out["l1"]
        l1_n_err = (l1.get("N_err_nidp") if l1.get("N_err_nidp") is not None
                    else l1.get("N_err"))
        rows.extend([
            ("delta_e0", f"{l1['delta_e0']:+.2f}", "eV", "First-shell inner-potential correction"),
            ("r_factor", f"{l1['rf']:.4f}", "", "First-shell goodness of fit"),
            ("fit_points_vs_vars",
             f"{l1.get('n_independent', float('nan')):.1f} vs "
             f"{l1.get('n_variables', 0)}", "", "Independent points vs variables"),
            (f"fit_{l1.get('ligand', 'X')}_first_shell",
             f"N={l1['N']}±{l1_n_err}, R={l1['R']}±{l1['R_err']} Å, "
             f"σ²={l1['sigma2']:.4f} Å²"
             + ("" if l1.get("c3") is None else
                f", C3={float(l1['c3']):+.2e} Å³"), "",
             "L1 first-shell fit (long-range structure unknown; IFEFFIT N_idp-scaled errors)"),
        ])
    if fit_out:
        c3_drop = (fit_out.get("flags") or {}).get(
            "c3_dropped_by_nidp", fit_out.get("c3_dropped_by_nidp"))
        if c3_drop is not None:
            rows.append(
                ("c3_dropped_by_nidp", str(bool(c3_drop)), "",
                 "C3 automatically downgraded/disabled because free variables >= N_idp"))
    if fit_out:
        _fit_qual = result_qualification.assess_fit_qualification(fit_out)
        rows.extend([
            ("structure_status", str(fit_out.get("status", "")), "",
             "S6.5 decision: confident/partial/ambiguous/no_match"),
            ("coverage_ok", str(fit_out.get("coverage_ok")), "",
             "Whether best candidate explains all significant experimental peaks"),
            ("cn_reliable", str(fit_out.get("cn_reliable")), "",
             "Underlying fit-quality gates (Rf/overfit/Delta E0/N error etc.; not a final formal claim)"),
            ("result_qualification", _fit_qual["level"], "",
             _fit_qual["summary"]),
            ("cn_claim_allowed", str(_fit_qual["cn_claim_allowed"]), "",
             "True only when formal CN passes underlying and consistency gates"),
            ("diagnostic_only", str(_fit_qual["diagnostic_only"]), "",
             "True means values are diagnostic only and cannot be formal CN"),
            ("cn_applicable", str(_fit_qual["cn_applicable"]), "",
             "False means N in this mode is not CN (for example N_eff in motif_weights)"),
            ("weights_reliable", str(fit_out.get("weights_reliable")), "",
             "Reliability of motif_weights weights; independent of CN qualification"),
            ("weights_claim_allowed", str(_fit_qual["weights_claim_allowed"]), "",
             "Whether motif_weights can support weight conclusions"),
        ])
        sa = fit_out.get("self_absorption")
        if sa:
            if sa.get("corrected"):
                sa_note = (f"Booth correction: {sa.get('formula')} "
                           f"d={sa.get('thickness_um')} μm, "
                           f"ρ={sa.get('density')} g/cm³, "
                           f"φ/θ={sa.get('anginp')}/{sa.get('angout')}°, "
                           f"factor median={sa.get('correction_factor_median')}")
            else:
                sa_note = sa.get("note", "Fluorescence self-absorption risk screen (no quantitative correction)")
            rows.append(
                ("self_absorption",
                 f"mode={sa.get('mode')}, risk={sa.get('risk')}, "
                 f"corrected={sa.get('corrected')}", "", sa_note))
        if fit_out.get("mode") == "motif_weights":
            rows.append(
                ("weights_reliable", str(fit_out.get("weights_reliable")), "",
                 "Whether phase fractions support conclusions (Rf/overfit/Delta E0/weight bounds/error/component degeneracy)"))
    budget = ((fit_out or {}).get("cn_systematics")
              or xafs_fit.CN_SYSTEMATIC_BUDGET)
    rows.append(
        ("cn_systematic_budget",
         f"±{100 * budget['relative_1sigma']:.0f}% (1σ)",
         "", budget.get("note", "")))
    ws = (fit_out or {}).get("weights_systematics")
    if ws:
        rows.append(
            ("weight_systematic_budget",
             f"±{100 * ws['relative_1sigma']:.0f}% (1σ)", "",
             ws.get("note", "")))
    res_obj = st.get("result")
    if res_obj is not None:
        import data_audit
        audit_res = getattr(res_obj, "audit", None) or data_audit.audit_preprocessing(res_obj, kmax_used=kmax)
        audit_msgs = list(audit_res.get("fails") or []) + list(audit_res.get("warnings") or [])
        rows.append(
            ("data_quality_audit", audit_res.get("status", "ok"), "",
             "; ".join(audit_msgs) if audit_msgs else "S1-S5 preprocessing/scale/high-k noise/Rbkg self-audit passed"))
    xafs_writer.write_csv(out / f"{stem}_indicators.csv",
                          ["indicator", "value", "unit", "Description"], rows)
    return rows


# ================================================================

# ================================================================

def _write_num_csv(path, header, columns):
    xafs_writer.write_csv(
        path, header,
        [[f"{v:.6g}" for v in row] for row in zip(*columns)])


def export_panel_csvs(st: dict, out: Path, stem: str):
    scans, merged, norm = st["scans"], st["merged"], st["norm"]
    chi_k, ft, wt = st["chi_k"], st["ft"], st["wt"]


    E = np.asarray(merged.energy)
    cols = [E] + [np.interp(E, s.energy, s.mu) for s in scans] \
        + [np.asarray(merged.mu)]
    _write_num_csv(out / f"{stem}_mu.csv",
                   ["energy_eV"] + [f"mu_scan{i + 1}" for i in range(len(scans))]
                   + ["mu_merged"], cols)


    mu_flat = (norm.flattened if norm.flattened is not None
               else norm.mu_norm)
    _write_num_csv(out / f"{stem}_xanes.csv",
                   ["energy_eV", "mu", "pre_edge_line", "mu_norm", "mu_flat"],
                   [norm.energy, norm.mu, norm.pre_edge_line, norm.mu_norm,
                    mu_flat])

    # (c) k²χ(k)
    _write_num_csv(out / f"{stem}_chik.csv",
                   ["k_inv_A", "chi", "k2chi"],
                   [chi_k.k, chi_k.chi, chi_k.k ** 2 * chi_k.chi])

    # (d) χ(R)
    _write_num_csv(out / f"{stem}_chir.csv",
                   ["R_A", "chi_R_re", "chi_R_im", "magnitude"],
                   [ft.r, ft.chi_r.real, ft.chi_r.imag, ft.magnitude])


    r1 = float(st.get("r1", float("nan")))
    rmin = max(1.0, r1 - 0.5) if np.isfinite(r1) else 1.0
    rmax = min(3.4, r1 + 0.5) if np.isfinite(r1) else 2.6
    bft = athena.back_ft_to_q_space(ft.r, ft.chi_r, rmin, rmax)
    _write_num_csv(out / f"{stem}_chiq.csv",
                   ["q_inv_A", "chiq_re", "chiq_im", "chiq_mag"],
                   [bft.q, bft.real, bft.imag, bft.magnitude])




    xafs_writer.write_csv(
        out / f"{stem}_wavelet.csv",
        ["k\\R"] + [f"{r:.2f}" for r in wt.r],
        [[f"{kc:.2f}"] + [f"{wt.magnitude[i, j]:.4f}"
                          for j in range(len(wt.r))]
         for i, kc in enumerate(wt.k_centers)])


# ================================================================

# ================================================================

_HTML_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px; background: #f5f6f8; color: #1c2430;
       font: 14px/1.6 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }
main { max-width: 1120px; margin: 0 auto; background: #fff; padding: 32px 40px;
       border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
h1 { margin: 0 0 4px; font-size: 24px; }
h2 { margin: 34px 0 10px; font-size: 17px; border-bottom: 1px solid #e3e7ec;
     padding-bottom: 6px; }
.sub { color: #5a6675; margin: 0 0 20px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
         gap: 12px; margin: 18px 0 8px; }
.card { border: 1px solid #e3e7ec; border-radius: 8px; padding: 10px 12px;
        background: #fafbfc; }
.card .label { color: #68737f; font-size: 12px; }
.card .value { font-size: 17px; font-weight: 600; margin-top: 2px;
               overflow-wrap: anywhere; }
.card.good .value { color: #10764a; }
.card.warn .value { color: #9a6200; }
.card.bad  .value { color: #b3261e; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 4px; font-size: 13px; }
th, td { border: 1px solid #e1e5ea; padding: 6px 9px; text-align: left;
         vertical-align: top; }
th { background: #f0f3f6; font-weight: 600; }
tr.bad td { background: #fdecea; }
tr.warn td { background: #fff6e5; }
tr.bad td:first-child { box-shadow: inset 3px 0 #b3261e; }
tr.warn td:first-child { box-shadow: inset 3px 0 #c98a00; }
.badge { display: inline-block; padding: 2px 9px; border-radius: 999px;
         font-size: 12px; font-weight: 600; }
.badge.good { background: #e3f4ea; color: #10764a; }
.badge.warn { background: #fff1d6; color: #8a5800; }
.badge.bad  { background: #fde2df; color: #a41d16; }
.note { background: #f7f9fb; border-left: 4px solid #9fb3c8; padding: 10px 14px;
        border-radius: 0 6px 6px 0; margin: 10px 0; color: #34404e; }
.note.bad { border-color: #b3261e; background: #fdf3f2; }
figure { margin: 14px 0 20px; }
figure img { width: 100%; height: auto; border: 1px solid #e3e7ec;
             border-radius: 6px; background: #fff; }
figcaption { color: #5a6675; font-size: 12px; margin-top: 5px; }
details { border: 1px solid #e3e7ec; border-radius: 8px; padding: 8px 14px;
          margin: 10px 0; background: #fbfcfd; }
summary { cursor: pointer; font-weight: 600; color: #34404e; }
ul.files { columns: 2; font-size: 13px; }
ul.files a { color: #1b6ca8; text-decoration: none; }
ul.files a:hover { text-decoration: underline; }
footer { margin-top: 34px; padding-top: 12px; border-top: 1px solid #e3e7ec;
         color: #7a8490; font-size: 12px; }
"""


def _html_badge(text: str, level: str) -> str:
    return f'<span class="badge {level}">{html.escape(str(text))}</span>'


def _embed_image(path: Path, caption: str) -> str:
    """Inline a PNG as a base64 data URI so the HTML report is self-contained."""
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img alt="{html.escape(caption)}" '
            f'src="data:image/png;base64,{b64}">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


_FLAG_GOOD_WHEN_TRUE = {
    "plateau_finite", "outer_shell_supported", "mm_bond_supported",
    "shell_f_test_valid", "shell_f_test_significant",
}


def _indicator_row_class(key: str, value: str,
                         qualification: dict | None = None) -> str:
    """Assign visual attention highlighting in the report without substituting for physical gates."""
    key = key.lower()
    low = value.strip().lower()
    if key in ("cn_reliable", "weights_reliable"):
        if low in ("none", "", "n/a"):
            return ""
        return "good" if low == "true" else "bad"
    if key == "result_qualification":
        if low in ("formal_cn_qualified", "motif_weights_qualified"):
            return "good"
        if low in ("diagnostic_only", "not_run"):
            return "warn"
        return "bad"
    if key == "cn_applicable":
        return "" if low == "false" else ""
    if key == "cn_claim_allowed":
        if qualification and qualification.get("cn_applicable") is False:
            return ""
        return "good" if low == "true" else ("warn" if low == "false" else "")
    if key == "weights_claim_allowed":
        return "good" if low == "true" else ""
    if key == "diagnostic_only":
        return "warn" if low == "true" else "good"
    if key in _FLAG_GOOD_WHEN_TRUE:
        return "good" if low == "true" else ("bad" if low == "false" else "")
    if key in ("resolution_bad", "outer_shell_unsupported",
               "mm_bond_unsupported", "plateau_bad", "alignment_bad",
               "overfit", "rank_deficient", "self_absorption_gate",
               "optimizer_failed", "nonfinite_parameters"):
        return "bad" if low == "true" else ""
    if key == "max_parameter_correlation":
        try:
            rho = float(value.split()[0])
        except (ValueError, IndexError):
            return ""
        if rho >= 0.9:
            return "bad"
        return "warn" if rho >= 0.8 else ""
    if key == "r_factor":
        try:
            rf = float(value)
        except ValueError:
            return ""
        if rf > 0.08:
            return "bad"
        return "warn" if rf > 0.05 else "good"
    if key == "self_absorption":
        low = value.lower()
        if "corrected_unreliable" in low or "risk=high" in low:
            return "bad"
        return "warn" if "risk=possible" in low else ""
    return ""


def export_html_report(out: Path, stem: str, sample: str, edge_label: str,
                       indicator_rows: list, table_rows: list,
                       fit_out: dict | None,
                       extra_images: list | None = None) -> Path:
    """Bundle all structure-analysis figures and gate outcomes into a single self-contained HTML report.

        Design principles:
          - Images are embedded as base64 data URIs for standalone sharing.
          - Key indicators and gate conclusions appear at the top; strong correlations (|ρ| ≥ 0.8)
            and unreliable CN values are highlighted in red.
          - Intermediate S1-S8 debug plots and interactive window links are omitted to focus on
            catalyst structure analysis.
    """
    fit = (fit_out or {}).get("fit")
    flags = (fit_out or {}).get("flags") or {}
    self_abs = (fit_out or {}).get("self_absorption") or {}
    qual = result_qualification.assess_fit_qualification(fit_out)
    ind = {r[0]: (r[1], r[2], r[3]) for r in indicator_rows}


    status = (fit_out or {}).get("status", "—")
    status_level = ("good" if status == "confident"
                    else "warn" if status in ("partial", "ambiguous")
                    else "" if status == "demo"
                    else "bad" if fit_out else "")
    cn_claim = bool(qual["cn_claim_allowed"])
    cn_applicable = qual.get("cn_applicable")
    cn_label = "CN claim allowed" if cn_applicable is not False else "CN applicability"
    cn_value = (cn_claim if cn_applicable is not False
                else "Not applicable (motif_weights)")
    cn_level = (("good" if cn_claim else "bad")
                if cn_applicable is not False else "")
    qual_level = ("good" if qual["level"] in
                  ("formal_cn_qualified", "motif_weights_qualified")
                  else "warn" if qual["level"] in ("diagnostic_only", "not_run")
                  else "bad")
    rf = fit.r_factor if fit is not None else None
    rf_level = ("good" if rf is not None and rf <= 0.05
                else "warn" if rf is not None and rf <= 0.08
                else "bad" if rf is not None else "")
    corr_max, corr_pair = 0.0, ""
    if fit is not None and getattr(fit, "correlation", None) is not None \
            and getattr(fit, "parameter_names", None):
        c = np.array(fit.correlation, dtype=float, copy=True)
        np.fill_diagonal(c, 0.0)
        if c.size:
            ij = np.unravel_index(np.argmax(np.abs(c)), c.shape)
            corr_max = abs(float(c[ij]))
            corr_pair = (f"{fit.parameter_names[ij[0]]} vs "
                         f"{fit.parameter_names[ij[1]]}")
    corr_level = ("bad" if corr_max >= 0.9
                  else "warn" if corr_max >= 0.8 else "good")
    budget = ((fit_out or {}).get("cn_systematics")
              or xafs_fit.CN_SYSTEMATIC_BUDGET)
    budget_txt = f"±{100 * budget['relative_1sigma']:.0f}% (1σ)"

    sa_txt = (self_abs.get("risk", "—") if self_abs else "—")
    sa_level = ("bad" if sa_txt in ("high", "unknown", "corrected_unreliable")
                else "warn" if sa_txt == "possible" else "good")

    def card(label, value, level=""):
        return (f'<div class="card {level}"><div class="label">'
                f'{html.escape(label)}</div><div class="value">'
                f'{html.escape(str(value))}</div></div>')

    card_items = [
        card("Identification result", status, status_level),
        card("Result qualification", qual["level"], qual_level),
        card(cn_label, cn_value, cn_level),
    ]
    if qual.get("weights", {}).get("applicable"):
        w_allowed = bool(qual.get("weights_claim_allowed"))
        card_items.append(card(
            "Weights claim allowed", w_allowed, "good" if w_allowed else "bad"))
    card_items.extend([
        card("R-factor", "—" if rf is None else f"{rf:.4f}", rf_level),
        card("Maximum parameter correlation", (f"{corr_max:.3f}" if corr_max else "—"),
             corr_level),
        card("CN systematic-error budget", budget_txt),
        card("Self-absorption risk", sa_txt, sa_level),
    ])
    cards = "".join(card_items)


    summary_bits = []
    if fit_out:
        summary_bits.append(qual["summary"])
        if fit_out.get("mode") == "motif_weights":
            if qual.get("weights_claim_allowed"):
                summary_bits.append(
                    "Phase-fraction reliability gate passed; weights remain model-bound and are not independent phase quantification.")
            else:
                summary_bits.append("Phase fractions cannot support quantitative conclusions (diagnostic weights retained only).")
        if corr_max >= 0.8:
            summary_bits.append(
                f"Strong parameter correlation |rho|={corr_max:.3f} ({corr_pair}), "
                "Error bars cannot be interpreted as independent accuracies.")
        if self_abs.get("corrected"):
            summary_bits.append(
                f"Booth self-absorption correction applied ({self_abs.get('formula')}, "
                f"d={self_abs.get('thickness_um')} μm, "
                f"ρ={self_abs.get('density')} g/cm³).")
        elif self_abs.get("risk") in ("high", "possible", "unknown"):
            summary_bits.append(
                f"Fluorescence self-absorption risk = {self_abs.get('risk')}, "
                "Uncorrected; amplitude/N may be biased low.")
    else:
        summary_bits.append("S7 fitting was not run.")
    summary_html = "".join(
        f"<li>{html.escape(b)}</li>" for b in summary_bits)

    warning = (fit_out or {}).get("warning")
    warning_html = (f'<div class="note bad"><b>Warning:</b> '
                    f'{html.escape(str(warning))}</div>' if warning else "")


    ind_rows = []
    for key, value, unit, note in indicator_rows:
        cls = _indicator_row_class(key, str(value), qualification=qual)
        ind_rows.append(
            f"<tr class='{cls}'><td>{html.escape(str(key))}</td>"
            f"<td>{html.escape(str(value))}</td>"
            f"<td>{html.escape(str(unit))}</td>"
            f"<td>{html.escape(str(note))}</td></tr>")
    ind_table = (
        "<table><thead><tr><th>Indicator</th><th>Value</th><th>Unit</th>"
        "<th>Description</th></tr></thead><tbody>"
        + "".join(ind_rows) + "</tbody></table>")


    if table_rows:
        fit_table = (
            "<table><thead><tr>"
            + "".join(f"<th>{html.escape(h)}</th>" for h in FIT_HEADER)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(
                f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
                for row in table_rows)
            + "</tbody></table>")
    else:
        fit_table = '<div class="note">S7 fitting was not run; no fit-parameter table.</div>'

    # ---- flags ----
    flag_rows = []
    for key, val in flags.items():
        if isinstance(val, bool):
            good_when_true = str(key).lower() in _FLAG_GOOD_WHEN_TRUE
            bad = (not val) if good_when_true else val
            show = "Yes" if val else "No"
        elif isinstance(val, (list, tuple)):
            bad = bool(val)
            show = ", ".join(str(v) for v in val) if val else "None"
        else:
            bad = False
            show = str(val)
        cls = "bad" if bad else ""
        flag_rows.append(
            f"<tr class='{cls}'><td>{html.escape(key)}</td>"
            f"<td>{html.escape(show)}</td></tr>")
    flags_html = ("<table><thead><tr><th>Gate</th><th>Value</th></tr></thead>"
                  "<tbody>" + "".join(flag_rows) + "</tbody></table>"
                  if flag_rows else "")


    figs = []
    figs.append(_embed_image(
        out / f"{stem}_structure_main.png",
        "Figure 1: catalyst coordination-structure diagnostic (XANES, derivative, k-space fit/residuals, R-space path decomposition, Morlet WT, gate card)"))
    figs.append(_embed_image(
        out / f"{stem}_shell_dissection.png",
        "Figure 2: light/heavy shell discrimination and true-distance check (k1/k2/k3 |FT|, phase-corrected R, per-shell 1D WT profiles)"))
    figs.append(_embed_image(out / f"{stem}_fit_table.png",
                             "CN fit-parameter table (Table S style)"))
    for path, caption in (extra_images or []):
        figs.append(_embed_image(Path(path), caption))
    figs_html = "".join(f for f in figs if f)


    file_items = []
    if out.exists():
        for f in sorted(out.glob(f"{stem}*")):
            if f.suffix.lower() == ".html":
                continue
            file_items.append(
                f'<li><a href="{html.escape(f.name)}">'
                f'{html.escape(f.name)}</a></li>')
    files_html = (f'<ul class="files">{"".join(file_items)}</ul>'
                  if file_items else '<div class="note">No data files.</div>')

    generated = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(sample)} - XAFS Report</title>
<style>{_HTML_CSS}</style>
</head>
<body>
<main>
<h1>{html.escape(sample)}</h1>
<p class="sub">{html.escape(edge_label)} - generated at {generated} · stem = {html.escape(stem)}</p>

<div class="cards">{cards}</div>
{warning_html}

<h2>Conclusion summary</h2>
<ul>{summary_html}</ul>

<h2>Key indicators</h2>
{ind_table}

<h2>Fit-parameter table</h2>
{fit_table}

<h2>Gate flags</h2>
{flags_html or '<div class="note">No flags recorded.</div>'}

<h2>Structure diagnostic figures</h2>
{figs_html or '<div class="note">No figures were generated in this run.</div>'}

<h2>Data files</h2>
{files_html}

<footer>
Automated XAFS pipeline report. Formal and systematic errors are shown separately: n_err is least-squares 
formal error following the IFEFFIT N_idp-scaled convention; also read the CN systematic-error budget and flags. For uncalibrated elements, missing self-absorption 
parameters, or failed gates, this report does not issue claimable CN/phase fractions.
</footer>
</main>
</body>
</html>
"""
    path = out / f"{stem}_report.html"
    return xafs_writer.safe_write_text(path, doc, encoding="utf-8")


def demo_main():
    """Built-in demo: lepidocrocite + Fe foil calibration (layout verification only)."""
    xafs_pipeline.configure_console()
    out = ROOT / "xafs_out" / "lepido_report"
    out.mkdir(parents=True, exist_ok=True)
    stem = "Fe_lepidocrocite"
    sample = "lepidocrocite (γ-FeOOH)"
    edge_label = "Fe K-edge"
    s02 = S02
    shells = SHELLS

    print("== Data processing: lepidocrocite (3 scans) ==")
    st = process_scans([DATA / "02_Fe_standards" / f"Fe_lepidocrocite.{e}"
                        for e in ("000", "100", "200")])
    print(f"  E0={st['e0']:.2f} eV, edge_step={st['norm'].edge_step:.4f}, "
          f"Rbkg={st['rbkg']['rbkg']:.2f}, FT first peak={st['r1']:.3f} Å")


    print("== S6.5 Structure identification ==")
    sid = xafs_fit.run(st["result"])["structure"]
    xafs_io.write_json(out / f"{stem}_structure_id.json", sid)
    print(f"  → {out / f'{stem}_structure_id.json'}")

    print("== FEFF paths ==")
    sites = artemis.read_cif_sites(ROOT / "lepidocrocite.cif", absorber="Fe",
                                   rmax=5.0)
    l_ss = feff_ss_paths(sites, 5.0, ROOT / "_feff_cache" / "lepido",
                         "gamma-FeOOH lepidocrocite")
    assert [round(r["reff"], 3) for r in l_ss] == \
        [1.981, 2.072, 3.062, 3.072, 3.655, 3.739, 3.873, 3.934]



    l_files, _ = pick_paths(ROOT / "_feff_cache" / "lepido", [
        ("feff0002.dat", 2.072), ("feff0003.dat", 3.062),
        ("feff0013.dat", 3.873)])

    print("== Data processing: Fe foil (calibration, 3 scans) ==")
    st_foil = process_scans([DATA / "01_Fe_foil" / f"fe.{e}"
                             for e in ("060", "150", "300")])
    f_ss = feff_ss_paths(artemis.bcc_lattice_sites(2.866, 6.0), 6.0,
                         ROOT / "_feff_cache" / "foil", "Fe foil bcc",
                         ss_max=3.5)
    assert [round(r["reff"], 3) for r in f_ss] == [2.482, 2.866]
    f_files, _ = pick_paths(ROOT / "_feff_cache" / "foil", [
        ("feff0001.dat", 2.482), ("feff0002.dat", 2.866)])

    print("== R-space fit ==")
    fit_l = artemis.fit_r_space(st["chi_k"], st["ft"], l_files, 1.0, 3.9,
                                kmin=KMIN, kmax=KMAX, s02=S02, vary_n=True)
    fit_f = artemis.fit_r_space(st_foil["chi_k"], st_foil["ft"], f_files,
                                1.8, 3.1, kmin=KMIN, kmax=KMAX, s02=S02,
                                vary_n=True)
    for name, fit in (("lepidocrocite", fit_l), ("Fe foil", fit_f)):
        _sf_d = getattr(fit, "nidp_scale_factor", None)
        _e0e_d = artemis.nidp_scaled_error(fit.delta_e0_err, _sf_d)
        print(f"  {name}: ΔE0={fit.delta_e0:+.2f}±{_e0e_d:.2f} eV, "
              f"Rf={fit.r_factor:.4f}, vars={fit.n_variables} "
              f"(< N_idp={fit.n_independent:.1f})")
        for p in fit.paths:
            n, r = _fmt(p, _sf_d)
            print(f"    {p.label}: N={n}  R={r} Å  σ²={p.sigma2:.4f}")

    print("== Plotting and export ==")
    rows = fit_table_rows([
        ("Fe foil", ["Fe-Fe1", "Fe-Fe2"], fit_f),
        ("lepidocrocite", ["Fe-O", "Fe-Fe(1)", "Fe-Fe(2)"], fit_l),
    ])
    plot_fit_table(rows, out, stem,
                   f"Table S1. {edge_label} EXAFS curve-fitting parameters",
                   s02=s02, kmin=KMIN, kmax=KMAX,
                   kweights=getattr(fit_l, "kweights", None))
    export_fit_table(rows, out, stem)
    xafs_plot_special.write_fit_table_markdown(rows, out, stem)
    indicator_rows = export_indicators(st, fit_l, fit_f, out, stem,
                                       sample=sample, edge_label=edge_label,
                                       s02=s02, shells=shells)
    export_panel_csvs(st, out, stem)
    demo_fit_out = {
        "mode": "motif", "status": "demo", "cn_reliable": True,
        "fit": fit_l, "flags": {},
        "cn_systematics": xafs_fit.systematic_budget(fit_l),
        "warning": ("Demo mode: the table contains both the Fe foil standard and lepidocrocite "
                    "as independent fits; values are for layout checking only."),
    }
    suite = xafs_plots.render_plot_suite(
        st["result"], demo_fit_out, out, stem,
        mode="structure", formats=("png",), dpi=300,
        sample=sample, edge_label=edge_label, shells=shells,
        indicator_rows=indicator_rows, verbose=True)
    html_path = export_html_report(
        out, stem, sample=sample, edge_label=edge_label,
        indicator_rows=indicator_rows, table_rows=rows,
        fit_out=demo_fit_out, extra_images=suite.get("extra_images"))
    print(f"  → {html_path}")

    print(f"\nOutput directory {out}:")
    for f in sorted(out.glob(f"{stem}*")):
        print(f"  {f.name}")


def main(argv=None):
    """Generic report entry point for arbitrary elements/edges: S1-S7, structure figures, fit table, and CSVs.

        Falls back to ``demo_main`` when invoked without file arguments for quick environment checks.
    """
    xafs_pipeline.configure_console()
    parser = argparse.ArgumentParser(
        description="XAFS report: data reduction + S6.5 identification + S7 fitting + figures/export")
    parser.add_argument("files", nargs="*", help="Raw data files (multiple scans allowed)")
    parser.add_argument("--absorber", default=None,
                        help="Absorber element (Fe/Co/Ni/Pt etc.); required outside demo mode")
    parser.add_argument("--edge", default="K", choices=["K", "L1", "L2", "L3"],
                        help="Absorption-edge label; must match absorber.py configuration"
                             "(Pt defaults to L3)")
    parser.add_argument("-o", "--outdir", default=None,
                        help="Output directory (default xafs_out/<stem>)")
    parser.add_argument("--stem", default=None, help="Output filename prefix")
    parser.add_argument("--sample", default=None, help="Sample name shown on figures")
    parser.add_argument("--kmin", type=float, default=KMIN)
    parser.add_argument("--kmax", type=float, default=KMAX)
    parser.add_argument("--kweight", type=int, default=2,
                        help="k weight for FT and Rbkg (default 2)")
    parser.add_argument("--rbkg", type=float, default=None,
                        help="Explicit Rbkg in A; skip automatic optimization")
    parser.add_argument("--e0-method", default="derivative",
                        choices=["derivative", "half_height", "manual"],
                        help="S2 E0 method (default derivative)")
    parser.add_argument("--manual-e0", type=float, default=None,
                        help="Manual E0 in eV, used with --e0-method manual")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Post-edge plateau gate (default stop; --no-strict downgrades)")
    parser.add_argument("--self-absorption-formula", default=None,
                        help="Total sample formula for fluorescence self-absorption correction (for example Fe3O4); "
                             "fluorescence mode only; thickness and density are also required")
    parser.add_argument("--self-absorption-thickness", type=float, default=None,
                        help="Sample thickness in micrometres; required for Booth correction")
    parser.add_argument("--self-absorption-density", type=float, default=None,
                        help="Effective density in g/cm3; required for Booth correction")
    parser.add_argument("--self-absorption-angles", default="45,45",
                        help="Incident,exit angles relative to sample surface in degrees (default 45,45)")
    parser.add_argument("--self-absorption-line", default=None,
                        help="Fluorescence line (default K->Ka, L3->La; Kb/Lb1 etc. may be explicit)")
    parser.add_argument("--shells", default=None,
                        help="FT/WT annotation windows label:lo:hi,... (default derived from S7 fit)")
    parser.add_argument("--fit-motif", default=None,
                        help="Force a motif (skip identification ambiguity)")
    parser.add_argument("--catalytic-model", default=None,
                        help="B13-1 explicit catalytic-site model (SAC/DAC string or JSON dictionary)")
    parser.add_argument("--s02", type=float, default=None,
                        help="B18-2 runtime S0^2 override (0.4-1.3) for uncalibrated elements; "
                             "does not modify the absorber.py static table")
    parser.add_argument("--s02-from-t5", action="store_true",
                        help="P5 load independent S0^2 from data/s02_calibration/<El>/calibration.json "
                             "that passed frozen gates (explicit --s02 takes precedence)")
    parser.add_argument("--chemical-state", default=None,
                        help="Chemical-state S0^2 selector: 'metal' or 'Fe=metal'; "
                             "currently only metallic Fe has cross-calibration 0.6566 (default production value "
                             "remains 0.803); explicit --s02 takes precedence")
    parser.add_argument("--xanes-cross-check", action="store_true",
                        help="T8 joint XANES-EXAFS soft check: white-line/edge-step/normalization "
                             "anomalies produce warnings only and do not change cn_reliable/formal CN")
    parser.add_argument("--post-window", default=None,
                        help="S3 post-edge normalization window (E-E0, eV): '150,600'; "
                             "default 150,600")
    parser.add_argument("--allow-unusual-coordination", action="store_true",
                        help="CIF gate: allow bonds outside PAIR_BOND_REF +/- 0.08 A; "
                             "rejected by default")
    parser.add_argument("--print-gates", action="store_true",
                        help="P6.4 print confidence-gate table after report "
                             "(gate/threshold/observed/status/action)")
    parser.add_argument("--print-params", action="store_true",
                        help="P6.4 print effective parameters and sources after report"
                             "(cli/config/default/auto)")
    parser.add_argument("--phase-cif", action="append", default=None,
                        help="P1b user-supplied real CIF path (repeatable, highest priority)")
    parser.add_argument("--phase-id", default=None,
                        help="P1b exact database ID SOURCE:ID, for example COD:1100108")
    parser.add_argument("--phase", default=None,
                        help="P1b phase SPEC string")
    parser.add_argument("--phase-index", default=None,
                        help="P1b local phase_index.json path")
    parser.add_argument("--phase-pack", default=None,
                        help="P1b phase-pack root")
    parser.add_argument("--absorber-site", default=None,
                        help="P1b absorber-site label or 'all'")
    parser.add_argument("--offline", action="store_true",
                        help="P1b offline mode")
    parser.add_argument("--hetero-cocupancy", action="store_true",
                        help="B13-2 heteronuclear shared-occupancy refinement (requires CIF motif with occupancies)")
    parser.add_argument("--constraints", default=None,
                        help="B14-1 stoichiometric constraints ('N(A)+N(B)=C' or JSON list)")
    parser.add_argument("--fit-rmin", type=float, default=None)
    parser.add_argument("--fit-rmax", type=float, default=None)
    parser.add_argument("--allow-ambiguous", action="store_true",
                        help="Fit Top-1 fully even when identification is ambiguous/partial")
    parser.add_argument("--fit-weights", action="store_true",
                        help="Mixture multi-site model: free component weights for phase-fraction fitting "
                             "(N in output is effective degeneracy N_crystal*w)")
    parser.add_argument("--l1-ligand", default="O")
    parser.add_argument("--l1-geometry", default="oct", choices=["oct", "tet"])
    parser.add_argument("--no-fit", action="store_true",
                        help="Run only S1-S6.5; skip S7")
    parser.add_argument("--formal-cn", action="store_true",
                        help="P0a formal-CN track: write rejection rows to "
                             "cn_table.csv when no qualified source exists; diagnostic fit still runs")
    parser.add_argument("--plot", default="structure",
                        choices=["none", "structure", "full", "paper"],
                        help="Unified structure plot mode: none=tables/JSON only; "
                             "structure=main structure figure + shell dissection (default); "
                             "full=adds candidate comparison and diagnostics; paper=publication figure")
    parser.add_argument("--plot-formats", default="png",
                        help="Comma-separated image formats (default png; png,pdf supported)")
    parser.add_argument("--plot-dpi", type=int, default=300,
                        help="Image resolution in DPI (default 300)")
    parser.add_argument("--phase-correct", action="store_true",
                        help="Export separate phase-corrected distance comparison (already included in structure/full shell_dissection)")
    parser.add_argument("--chi2-contour", action="store_true",
                        help="Export 2D chi-square confidence ellipse and inline it in HTML")
    parser.add_argument("--no-html", action="store_true",
                        help="Do not generate single-file HTML report (default <stem>_report.html)")
    parser.add_argument("--demo", action="store_true",
                        help="Run built-in lepidocrocite + Fe foil demo")
    parser.add_argument("--config", default=None,
                        help="Configuration file (.yaml/.json); CLI arguments override configuration")
    parser.add_argument("--despike", action="store_true",
                        help="Enable despiking between S1.5-S3 using median window and sigma gate (off by default)")
    parser.add_argument("--deglitch", default=None,
                        help="Explicit energy intervals for glitch removal, for example '7250:7262,7410:7415'; "
                             "points are removed, not interpolated (off by default)")
    parser.add_argument("--deadtime", action="store_true",
                        help="Apply fluorescence-detector dead-time correction from dtime column (off by default)")
    parser.add_argument("--reject-outlier-scans", action="store_true",
                        help="Reject outlier scans before merging using median-spectrum RMS+MAD, "
                             "keeping at least two scans (off by default; default mean is bitwise compatible)")
    parser.add_argument("--lcf-standards", default=None,
                        help="Comma-separated XANES LCF end-member files; outputs <stem>_lcf.json")
    parser.add_argument("--prj-group", default=None,
                        help="Athena .prj multi-scan group name (or use file.prj::Group directly)")
    parser.add_argument("--apply-eshift", action="store_true",
                        help="Apply recorded bkg_eshift calibration when reading Athena .prj (off by default)")
    parser.add_argument("--ref-foil", default=None,
                        help="Rigidly calibrate energy with a separately measured reference foil (supports .prj::Group)"
                             "(replaces in-scan --align; does not remove per-scan monochromator drift)")
    parser.add_argument("--shared-sigma2", default=None,
                        help="sigma^2 sharing groups (Artemis-style): 'all' shares one sigma^2; "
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
    parser.add_argument("--isotropic-deltar", action="store_true",
                        help="Isotropic lattice-expansion constraint: combine multi-shell Delta R into one global "
                             "alpha (Delta R_i=alpha*Reff_i), saving M-1 free variables")
    parser.add_argument("--mback", action="store_true",
                        help="Theoretical-cross-section MBACK normalization (short post-edge window)")
    parser.add_argument("--chi-std", default=None,
                        help="AUTOBK prior standard-spectrum file (two columns k,chi(k))")
    parser.add_argument("--clamp-lo", type=float, default=None,
                        help="AUTOBK low-k clamping weight (0-1)")
    parser.add_argument("--clamp-hi", type=float, default=None,
                        help="AUTOBK high-k clamping weight (0-1)")
    parser.add_argument("--fit-space", default=None, choices=["r", "q", "wt"],
                        help="S7 fit space (default r; Rf is not comparable across q/wt)")
    parser.add_argument("--bvs-target", type=float, default=None,
                        help="BVS soft-restraint target valence (for example Fe3+=3.0)")
    parser.add_argument("--bvs-sigma", type=float, default=0.1,
                        help="BVS soft-restraint standard error (default 0.1)")
    parser.add_argument("--bvs-b", type=float, default=0.37,
                        help="BVS bond-valence parameter b in A (default 0.37)")
    args = parser.parse_args(argv)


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
        "kmin": KMIN, "kmax": KMAX, "kweight": 2,
        "rbkg": None, "strict": True,
        "self_absorption_formula": None,
        "self_absorption_thickness": None,
        "self_absorption_density": None,
        "self_absorption_angles": "45,45",
        "self_absorption_line": None,
        "plot": "structure",
        "plot_formats": "png",
        "plot_dpi": 300,
    }


    _cli_explicit = xafs_provenance._cli_dests(
        parser, list(argv) if argv is not None else sys.argv[1:])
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

    xafs_config.apply_p1b_config(args, config)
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
    try:
        fit_kweights = (xafs_config.parse_kweights(args.fit_kweights)
                        if not isinstance(args.fit_kweights, (list, tuple))
                        else tuple(args.fit_kweights))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        deglitch = (xafs_config.parse_deglitch(args.deglitch)
                    if not isinstance(args.deglitch, (list, tuple))
                    else xafs_config._coerce_config_value("deglitch", args.deglitch))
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
    if args.fit_space is None:
        args.fit_space = str(config.get("fit_space") or "r").strip().lower()
    if args.fit_space not in ("r", "q", "wt"):
        parser.error(f"--fit-space supports only r/q/wt; received {args.fit_space!r}")
    if args.chi_std is None and config.get("chi_std") is not None:
        args.chi_std = config["chi_std"]
    if args.clamp_lo is None and config.get("clamp_lo") is not None:
        args.clamp_lo = config["clamp_lo"]
    if args.clamp_hi is None and config.get("clamp_hi") is not None:
        args.clamp_hi = config["clamp_hi"]
    chi_std = chi_std_k = None
    if args.chi_std:
        std_path = Path(args.chi_std)
        if not std_path.is_file():
            parser.error(f"--chi-std file does not exist: {std_path}")
        try:
            std_arr = np.loadtxt(std_path, comments=("#", ";"), ndmin=2)
        except Exception as exc:  # noqa: BLE001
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
                         "absorber": args.absorber or "Fe"}
    if bvs_restraint is not None and not isinstance(bvs_restraint, dict):
        parser.error("bvs_restraint in configuration must be a dictionary")

    if args.fit_weights and args.no_fit:
        parser.error("--fit-weights requires S7 and cannot be used with --no-fit")
    if args.formal_cn and args.no_fit:
        parser.error("--formal-cn requires S7 and cannot be used with --no-fit")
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
    if args.no_fit:
        for _flag, _label in (("catalytic_model", "--catalytic-model"),
                              ("hetero_cocupancy", "--hetero-cocupancy"),
                              ("constraints", "--constraints"),
                              ("chi2_contour", "--chi2-contour")):
            if getattr(args, _flag, None):
                parser.error(f"{_label} requires S7 (cannot be used with --no-fit)")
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
    if args.demo or not args.files:
        return demo_main()
    if not args.absorber:
        parser.error("Non-demo mode requires --absorber (S6.5 needs it for motif library and S0^2)")
    abs_cfg = get_absorber(args.absorber)
    if args.edge != abs_cfg.edge:
        parser.error(
            f"--edge {args.edge} and absorber.py {abs_cfg.symbol} configuration "
            f"{abs_cfg.edge} disagree; configure the edge in absorber.py before running, "
            f"so the label and FEFF HOLE/edge energy cannot diverge")


    _argv = list(argv) if argv is not None else sys.argv[1:]
    prov = xafs_provenance.Provenance.from_args(
        args, config, _argv, parser=parser, inputs=args.files,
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

    stem = args.stem or xafs_io.scan_spec_stem(args.files[0])
    sample = args.sample or stem
    out = (Path(args.outdir) if args.outdir
           else ROOT / "xafs_out" / stem)
    out.mkdir(parents=True, exist_ok=True)
    _artifact_baseline = xafs_provenance.snapshot_artifacts(out)

    print(f"== Data processing: {sample} ({len(args.files)} files) ==")
    st = process_scans(args.files, absorber=args.absorber,
                       strict=args.strict, kmin=args.kmin, kmax=args.kmax,
                       kweight=args.kweight, e0_method=args.e0_method,
                       manual_e0=args.manual_e0, rbkg=args.rbkg,
                       post_window=post_window,
                       despike=args.despike, deglitch=deglitch,
                       deadtime=args.deadtime,
                       reject_outlier_scans=args.reject_outlier_scans,
                       mback=args.mback, chi_std=chi_std,
                       chi_std_k=chi_std_k,
                       clamp_lo=args.clamp_lo, clamp_hi=args.clamp_hi,
                       self_absorption_formula=args.self_absorption_formula,
                       self_absorption_thickness=args.self_absorption_thickness,
                       self_absorption_density=args.self_absorption_density,
                       self_absorption_angles=sa_angles,
                       self_absorption_line=args.self_absorption_line,
                       prj_group=args.prj_group,
                       apply_eshift=args.apply_eshift,
                       ref_foil=args.ref_foil)
    print(f"  E0={st['e0']:.2f} eV, edge_step={st['norm'].edge_step:.4f}, "
          f"Rbkg={st['rbkg']['rbkg']:.2f}, FT first peak={st['r1']:.3f} Å")

    eff_absorber = args.absorber or getattr(st["result"], "absorber_symbol", None)
    if not eff_absorber and args.files:
        import run_xafs
        eff_absorber, _ = run_xafs.detect_absorber(
            args.files[0], prj_group=args.prj_group)

    if lcf_standards:
        std_norms = {}
        for std_path in lcf_standards:
            std_norm = xafs_pipeline.process_xanes_scan(
                [std_path], absorber=eff_absorber,
                edge_energy=float(st["e0"]),
                e0_method=args.e0_method, post_window=post_window,
                mback=args.mback, despike=args.despike,
                deadtime=args.deadtime, apply_eshift=args.apply_eshift)
            lbl = xafs_io.scan_spec_label(std_path)
            if lbl in std_norms:
                idx = 2
                while f"{lbl}_{idx}" in std_norms:
                    idx += 1
                lbl = f"{lbl}_{idx}"
            std_norms[lbl] = std_norm
        lcf_res = xafs_lcf.lcf_from_scans(
            st["norm"], std_norms, mode="xanes", energy_scale="absolute")
        st["result"].lcf = lcf_res
        xafs_io.write_json(out / f"{stem}_lcf.json",
                           xafs_lcf.lcf_summary(lcf_res))
        lcf_q = result_qualification.assess_lcf_qualification(lcf_res)
        if lcf_q["reliable"]:
            w = ", ".join(f"{k}={v:.3f}" for k, v in lcf_res["weights"].items())
            lcf_txt = f"{w}   Rf={lcf_res['r_factor']:.2e}"
        else:
            lcf_txt = (f"diagnostic only / quantitative claim rejected ({lcf_q['status']}): "
                       + str(lcf_q.get("reject_reason") or ""))
        print(f"  [B2-2] XANES LCF: {lcf_txt}"
              f"  → {out / f'{stem}_lcf.json'}")
        if lcf_res.get("alignment_warning"):
            print(f"  ⚠ [B2-2] {lcf_res['alignment_warning']}")
    _s02_is_config = bool(getattr(args, "_s02_is_config", False))

    s02_val = args.s02 if not _s02_is_config else None
    s02_source = "--s02 runtime override" if s02_val is not None else None
    if s02_val is None and args.chemical_state:
        if not eff_absorber:
            raise XAFSConfigError(
                "FIT", "--chemical-state requested but absorber cannot be determined; "
                       "supply --absorber explicitly")
        s02_val, s02_source = resolve_s02_spec(eff_absorber,
                                               args.chemical_state)
    if s02_val is None and args.s02_from_t5:
        import run_xafs
        if not eff_absorber:
            raise XAFSConfigError(
                "T5", "--s02-from-t5 requested but absorber cannot be determined; supply --absorber explicitly")
        s02_val, s02_source = run_xafs.load_t5_s02(eff_absorber)
    if s02_val is None and _s02_is_config and args.s02 is not None:
        s02_val = args.s02
        s02_source = "config:s02"

    structure_model = None
    structure_models: list = []
    gate_result = None
    gate_results: list = []
    if args.formal_cn and (args.phase_cif or args.phase_id
                           or args.phase or args.phase_index):
        if not eff_absorber:
            raise XAFSConfigError(
                "FIT", "--formal-cn + --phase-* requires --absorber to specify absorber element")
        import cif_gate
        import phase_resolver
        resolution = phase_resolver.resolve_phase(
            eff_absorber,
            phase_cif=args.phase_cif,
            phase_id=args.phase_id,
            phase_spec=args.phase,
            phase_index_path=args.phase_index,
            phase_pack_path=args.phase_pack,
            absorber_site=args.absorber_site,
            offline=args.offline)
        if resolution.status != "resolved":
            raise XAFSConfigError(
                "FIT", f"--phase-* resolution failed ({resolution.status}): "
                       f"{resolution.reason}")
        structure_model = resolution.structure_model
        if structure_model is None:
            raise XAFSConfigError(
                "FIT", f"Phase resolution did not produce a usable structure model: "
                       f"{resolution.reason}")
        structure_models = list(resolution.site_models)
        multi_site = len(structure_models) > 1
        gate_kwargs = dict(
            kmin=args.kmin, kmax=args.kmax, rmax=6.0,
            allow_computed=False,
            allow_unusual_coordination=args.allow_unusual_coordination,
            is_computed=not resolution.selected.experimental)
        if multi_site:
            gate_results = cif_gate.gate_cif_all_sites(
                resolution.selected.cif_path, eff_absorber, **gate_kwargs)
            failed = [g for g in gate_results if not g.ok]
            if failed:
                raise XAFSConfigError(
                    "FIT", f"CIF gate rejected multi-site: {failed[0].reason}")
            gate_result = gate_results[0]
            for m, g in zip(structure_models, gate_results):
                m.occupancy_policy = g.occupancy_source
                m.n0_shells = list(g.n0_shells)
                m.warnings = list(g.warnings)
        else:
            gate_result = cif_gate.gate_cif(
                resolution.selected.cif_path, eff_absorber,
                absorber_site=resolution.absorber_site, **gate_kwargs)
            if not gate_result.ok:
                raise XAFSConfigError(
                    "FIT", f"CIF gate rejected: {gate_result.code} — "
                           f"{gate_result.reason}")
            if structure_model is not None:
                structure_model.occupancy_policy = gate_result.occupancy_source
                structure_model.n0_shells = list(gate_result.n0_shells)
                structure_model.warnings = list(gate_result.warnings)

    multi_site_formal = bool(args.formal_cn and len(structure_models) > 1)
    print("== S6.5 structure identification + S7 fitting ==")
    out_fit = xafs_fit.run(
        st["result"], identify=True, fit=not args.no_fit,
        absorber_symbol=eff_absorber, fit_motif=args.fit_motif,
        fit_rmin=args.fit_rmin, fit_rmax=args.fit_rmax,
        allow_ambiguous=args.allow_ambiguous,
        l1_ligand=args.l1_ligand, l1_geometry=args.l1_geometry,
        fit_weights=args.fit_weights,
        shared_sigma2=shared_sigma2, kweights=fit_kweights,
        include_ms=args.include_ms, vary_c3=vary_c3, vary_c4=vary_c4,
        isotropic_deltar=args.isotropic_deltar,
        fit_space=args.fit_space, bvs_restraint=bvs_restraint,
        catalytic_model=args.catalytic_model,
        hetero_cocupancy=args.hetero_cocupancy,
        constraints=constraints,
        s02=s02_val,
        s02_source=s02_source,
        s02_evidence=getattr(s02_source, "s02_evidence", None),
        formal_cn=args.formal_cn and not multi_site_formal,
        structure_model=structure_model,
        gate_result=gate_result,
        xanes_cross_check=args.xanes_cross_check,
        verbose=True)
    if multi_site_formal and out_fit.get("fit") is not None:



        _fit_out = out_fit.get("fit") or {}
        base_cn_reliable = _fit_out.get("cn_reliable")
        if base_cn_reliable is False:
            base_reject = xafs_fit.MULTI_SITE_BASE_UNRELIABLE
        elif base_cn_reliable is None:
            base_reject = ("Main fit did not provide cn_reliable; conservatively "
                           "refusing multi-site CN claim")
        elif (bool(_fit_out.get("degraded"))
              or (_fit_out.get("qualification") or {}).get(
                  "fit_health", {}).get("ok") is False):
            base_reject = "Main fit was downgraded or failed fit health; refusing multi-site CN claim"
        else:
            base_reject = None
        base_unreliable = base_reject is not None
        multi = xafs_fit.run_multi_site_formal_cn(
            st["result"],
            site_models=structure_models,
            gate_results=gate_results,
            s02=s02_val,
            s02_source=s02_source,
            s02_evidence=getattr(s02_source, "s02_evidence", None),
            data_sha256=(getattr(st["result"], "data_sha256", "") or ""),


            site_cn_reliability=(
                [False] * len(structure_models)
                if base_unreliable else [True] * len(structure_models)),
            cn_systematics=(_fit_out.get("cn_systematics")
                            if isinstance(_fit_out, dict) else None),
            fit_protocol=(_fit_out.get("fit_protocol")
                          if isinstance(_fit_out, dict) else None),
            verbose=True)


        if base_unreliable:
            xafs_fit.downgrade_multi_site_cn(multi, reason=base_reject)
        out_fit["fit"]["formal_cn"] = multi
        out_fit["fit"]["cn_status"] = multi.get("status", "multi_site_failed")
        result_qualification.finalize_fit_qualification(out_fit["fit"])
    sid = out_fit.get("structure")
    fout = out_fit.get("fit")
    xafs_io.write_json(out / f"{stem}_structure_id.json", sid)
    xafs_io.write_json(out / f"{stem}_fit.json", fit_summary(fout))
    if fout and fout.get("fit") is not None:
        rdf_tab = xafs_fit.rdf_table(fout["fit"])
        if rdf_tab["rows"]:
            xafs_fit.write_rdf_csv(out / f"{stem}_rdf.csv", rdf_tab)
            print(f"  → {out / f'{stem}_rdf.csv'} "
                  f"({len(rdf_tab['rows'])} non-Gaussian g(R))")
    print(f"  → {out / f'{stem}_structure_id.json'}")
    print(f"  → {out / f'{stem}_fit.json'}")

    s02 = (fout or {}).get(
        "s02", s02_val if s02_val is not None else abs_cfg.s02)
    formal_block = None
    if args.formal_cn:
        formal = (fout or {}).get("formal_cn") or {}
        formal_block = formal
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
                s02=s02 if s02 is not None else "",
                s02_source=(fout or {}).get("s02_source", s02_source),
                s02_calibrated=(fout or {}).get("s02_calibrated", False),
                kmin=args.kmin, kmax=args.kmax,
                kweight=int(st["result"].ft.kweight),
                rmin=(fout or {}).get("rmin", ""),
                rmax=(fout or {}).get("rmax", ""),
            )]
        cn_table.write_cn_table(out / "cn_table.csv", rows)
        print(f"  → {out / 'cn_table.csv'} "
              f"(formal CN status={formal.get('status', 'no_cif')})")


    resolved_model = structure_model
    fit_qualification = result_qualification.assess_fit_qualification(fout)
    overrides = {
        "absorber": eff_absorber,
        "e0": st["e0"],
        "rbkg": st["rbkg"]["rbkg"],
        "rbkg_confidence": st["rbkg"].get("confidence"),
        "rbkg_manual": bool(getattr(args, "rbkg", None) is not None),
        "post_window": list(post_window),
        "s02": (fout or {}).get("s02", s02_val),
        "s02_source": (fout or {}).get("s02_source", s02_source),
        "formal_cn": bool(args.formal_cn),
        "identify": True,
        "fit": not bool(args.no_fit),
        "resolved_phase_id": (resolved_model.model_id
                              if resolved_model is not None else None),
        "resolved_phase_source": (resolved_model.source_type
                                  if resolved_model is not None else None),
        "resolved_absorber_site": (resolved_model.absorber_site
                                   if resolved_model is not None else None),
        "model_level": (resolved_model.model_level
                        if resolved_model is not None else None),
        "fit_mode": (fout or {}).get("mode"),
        "cn_status": (fout or {}).get("cn_status"),
        "cn_reliable": (fout or {}).get("cn_reliable"),
        "qualification_level": fit_qualification["level"],
        "cn_claim_allowed": fit_qualification["cn_claim_allowed"],
    }
    source_overrides = {
        "e0": "cli" if args.manual_e0 is not None else "auto",
        "rbkg": ("cli" if getattr(args, "rbkg", None) is not None
                 else "auto"),
    }
    if s02_source:
        source_absorber = (get_absorber(eff_absorber) if s02_val is None else
                           structure_id.absorber_with_s02(eff_absorber, s02_val))
        source_overrides["s02"] = (
            "calibrated" if xafs_fit._s02_calibrated_flag(
                source_absorber, s02_source,
                getattr(s02_source, "s02_evidence", None)) else "runtime_override")
    eff_kmax = float(st["result"].ft.kmax)
    decision_context = {
        "n_scans": len(st["scans"]) if st.get("scans") else None,
        "absorber": eff_absorber,
        "e0_method": args.e0_method,
        "e0": st["e0"],
        "plateau": st["norm"].plateau,
        "strict": bool(args.strict),
        "post_window": list(post_window),
        "rbkg": st["rbkg"]["rbkg"],
        "rbkg_confidence": st["rbkg"].get("confidence"),
        "rbkg_manual": bool(getattr(args, "rbkg", None) is not None),
        "kmin": args.kmin, "kmax": eff_kmax,
        "kweight": int(st["result"].ft.kweight),
        "r_first_peak": st["r1"],
        "wt_sigma": st["wt"].sigma,
        "r_wt_peak": getattr(st["result"], "r_wt", None),
        "k_wt_peak": getattr(st["result"], "k_wt", None),
        "structure_status": (sid or {}).get("status"),
        "structure_top1": (((sid or {}).get("ranked") or [{}])[0].get("id")),
        "structure_margin": (((sid or {}).get("confidence")
                              or {}).get("margin")),
        "structure_coverage_ok": (sid or {}).get("coverage_ok"),
        "phase_id": (resolved_model.model_id
                     if resolved_model is not None else args.phase_id),
        "phase_source": (resolved_model.source_type
                         if resolved_model is not None else None),
        "model_level": (resolved_model.model_level
                        if resolved_model is not None else None),
        "absorber_site": (resolved_model.absorber_site
                          if resolved_model is not None else args.absorber_site),
        "catalytic_model": args.catalytic_model,
        "fit_mode": (fout or {}).get("mode"),
        "fit_motif": args.fit_motif,
        "fit_rmin": (fout or {}).get("rmin", args.fit_rmin),
        "fit_rmax": (fout or {}).get("rmax", args.fit_rmax),
        "s02": (fout or {}).get("s02", s02_val),
        "s02_source": (fout or {}).get("s02_source", s02_source),
        "cn_reliable": (fout or {}).get("cn_reliable"),
        "cn_status": (fout or {}).get("cn_status"),
        "qualification_level": fit_qualification["level"],
        "cn_claim_allowed": fit_qualification["cn_claim_allowed"],
        "fit_flags": (fout or {}).get("flags"),
        "formal_status": (formal_block or {}).get("status"),
        "formal_reject_reason": (formal_block or {}).get("reject_reason"),
        "n_ratio": (((fout or {}).get("conditional_cn")
                     or {}).get("n_ratio")),
        "xanes_cross_check_warnings": (
            len((getattr(st["result"], "xanes_cross_check", None)
                 or {}).get("warnings") or [])
            if getattr(st["result"], "xanes_cross_check", None) else None),
    }
    merged_meta = dict(getattr(st["merged"], "meta", None) or {})
    l1_block = (fout or {}).get("l1") or {}
    fit_obj_meta = (fout or {}).get("fit")
    report_meta = {
        "source": {
            **merged_meta,
            "files": [str(f) for f in args.files],
            "stem": stem,
            "mode": "report",
            "report_mode": merged_meta.get("mode"),
            "data_sha256": getattr(st["result"], "data_sha256", ""),
        },
        "absorber": eff_absorber,
        "edge": abs_cfg.edge,
        "e0": st["e0"],
        "normalization": {
            "edge_step": st["norm"].edge_step,
            "plateau": st["norm"].plateau,
            "plateau_ok": bool(0.85 <= st["norm"].plateau <= 1.15),
            "strict": bool(args.strict),
        },
        "rbkg": {
            "selected": st["rbkg"]["rbkg"],
            "confidence": st["rbkg"].get("confidence"),
            "table": getattr(st["result"], "rbkg_table", []) or [],
        },
        "ft": {
            "kmin": args.kmin, "kmax": st["result"].ft.kmax,
            "kweight": int(st["result"].ft.kweight),
            "r_first_peak": st["r1"],
        },
        "wt": {
            "sigma": st["wt"].sigma,
            "r_peak": getattr(st["result"], "r_wt", None),
            "k_peak": getattr(st["result"], "k_wt", None),
        },
        "self_absorption": ((fout or {}).get("self_absorption")
                            or st["result"].self_absorption),
        "structure_id": sid,
        "qualification": fit_qualification,
        "fit": {
            "mode": (fout or {}).get("mode"),
            "status": (fout or {}).get("status"),
            "cn_reliable": (fout or {}).get("cn_reliable"),
            "cn_status": (fout or {}).get("cn_status"),
            "qualification_level": fit_qualification["level"],
            "cn_claim_allowed": fit_qualification["cn_claim_allowed"],
            "diagnostic_only": fit_qualification["diagnostic_only"],

            "r_factor": (fit_obj_meta.r_factor
                         if fit_obj_meta is not None
                         else l1_block.get("rf")),
            "delta_e0": (fit_obj_meta.delta_e0
                         if fit_obj_meta is not None
                         else l1_block.get("delta_e0")),
        },
        "formal_cn": formal_block,
    }

    if st["result"].kmax_clamp is not None:
        report_meta["ft"]["kmax_clamp"] = st["result"].kmax_clamp
    if getattr(st["result"], "lcf", None):
        report_meta["lcf"] = xafs_lcf.lcf_summary(st["result"].lcf)
    report_meta.update(xafs_provenance.build_output_meta(
        prov,
        norm=st["norm"], strict=args.strict,
        self_absorption=((fout or {}).get("self_absorption")
                         or st["result"].self_absorption),
        structure=sid,
        gate_result=gate_result, gate_results=gate_results,
        fit_out=fout, formal_block=formal_block,
        xanes_cross_check=getattr(st["result"], "xanes_cross_check", None),
        overrides=overrides, source_overrides=source_overrides,
        decision_context=decision_context))


    xafs_io.write_json(out / f"{stem}_meta.json", report_meta)
    print(f"  → {out / f'{stem}_meta.json'} "
          f"(params/gates/decisions/summary)")
    if args.print_params:
        print(xafs_provenance.format_params(report_meta["params"]))
    if args.print_gates:
        print(xafs_provenance.format_gates(report_meta["gates"]))
    edge_label = f"{args.absorber} {abs_cfg.edge}-edge"
    explicit_shells = parse_shell_spec(args.shells)
    shells = explicit_shells or shells_from_fit(fout, absorber_symbol=args.absorber)
    if not shells:
        shells = [("first shell", 1.0, min(2.6, st["r1"] + 0.5))]

    print("== Plotting and export ==")
    rows = fit_rows_from_output(sample, fout, gate_diagnostic=True)
    weights_mode = bool(fout and fout.get("mode") == "motif_weights")
    fit_qualification = result_qualification.assess_fit_qualification(fout)
    if rows:
        title = f"Table S1. {sample}, {edge_label} EXAFS fit"
        if weights_mode:
            if fit_qualification["weights_claim_allowed"]:
                title += " — N_eff with qualified mixture weights (not CN)"
            else:
                title += " — N_eff rejected (diagnostic only; not CN)"
        elif fout and not fit_qualification["cn_claim_allowed"]:
            if fout.get("cn_reliable") is False:
                title += " — CN unreliable (see indicators)"
            else:
                title += f" — DIAGNOSTIC ONLY ({fit_qualification['level']})"
        _fit_obj = xafs_plot_special._fit_result(fout)
        plot_fit_table(
            rows, out, stem, title,
            s02=s02 if s02 is not None else float("nan"),
            kmin=args.kmin, kmax=eff_kmax,
            weights_mode=weights_mode,
            kweights=getattr(_fit_obj, "kweights", None),
            qualification_note=fit_qualification.get("summary_en"))
        export_fit_table(rows, out, stem)
        xafs_plot_special.write_fit_table_markdown(
            rows, out, stem, weights_mode=weights_mode)
    else:
        print("  (S7 not run or no fit result; skipping fit table)")
    indicator_rows = export_indicators_single(
        st, fout, out, stem, sample=sample,
        edge_label=edge_label, s02=s02,
        shells=shells, kmin=args.kmin, kmax=eff_kmax)
    export_panel_csvs(st, out, stem)

    plot_formats = tuple(x.strip() for x in str(args.plot_formats).split(",")
                         if x.strip()) or ("png",)
    extra_images = []
    if str(args.plot).lower() != "none":
        try:
            suite = xafs_plots.render_plot_suite(
                st["result"], fout, out, stem,
                mode=args.plot, formats=plot_formats, dpi=int(args.plot_dpi),
                sample=sample, edge_label=edge_label, shells=explicit_shells,
                chi2_contour=bool(args.chi2_contour),
                phase_correct_export=bool(args.phase_correct),
                indicator_rows=indicator_rows, verbose=True)
            extra_images.extend(suite.get("extra_images") or [])
            for p in suite.get("images") or []:
                print(f"  → {p}")
            for p in suite.get("tables") or []:
                print(f"  → {p}")
        except Exception as exc:
            report_meta["plot_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING plot generation failed: {exc}", file=sys.stderr)
    else:
        b14_payload = fout
        if b14_payload is None and sid:
            b14_payload = {"l1": sid.get("l1_first_shell"),
                           "absorber": args.absorber}
        if args.phase_correct:
            try:
                pc = xafs_plot_special.write_phase_corrected_diagnostics(
                    st["result"], b14_payload, out, stem=stem)
                extra_images.append(
                    (pc["png"], f"Phase-corrected true distance (apparent {pc['r_peak_raw']:.3f} Å → "
                                f"true {pc['r_peak_corrected']:.3f} Å)"))
            except XAFSConfigError as exc:
                print(f"  WARNING skipping phase correction: {exc.message}")
        if args.chi2_contour:
            cc = xafs_plot_special.write_chi2_contour_diagnostics(
                st["result"], b14_payload, out, stem=stem)
            if cc is not None:
                extra_images.append(
                    (cc["png"], f"2D chi-square confidence ellipse ({cc['x_name']}–{cc['y_name']},"
                                f"min χ²={cc['min_chi2']:.3f})"))

    if not args.no_html:
        html_path = export_html_report(
            out, stem, sample=sample, edge_label=edge_label,
            indicator_rows=indicator_rows, table_rows=rows,
            fit_out=fout, extra_images=extra_images)
        print(f"  → {html_path}")



    report_meta["run_manifest"] = xafs_provenance.build_run_manifest(
        out, _artifact_baseline, meta_name=f"{stem}_meta.json")
    xafs_writer.safe_write_json(out / f"{stem}_meta.json", report_meta,
                                default=xafs_writer.json_default, protect=False)

    print(f"\nOutput directory {out}:")
    for f in sorted(out.glob(f"{stem}*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
