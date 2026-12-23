# Structure Diagnostics, Figures, and Report Outputs

Physical gates and constants are governed by [AGENTS.md](../AGENTS.md) and [PHYSICS_SPEC.md](../PHYSICS_SPEC.md): R-factor <=0.08, abs(Delta E0)<15 eV (bound ±15 eV), Stern N_idp=2 Delta k Delta R/pi without +2, and one global Delta E0. Outputs are designed for local catalyst-structure diagnosis.

## 1. Entry points and switches

| Entry point | Default plot mode | Role |
|---|---|---|
| `run_xafs.py` | `none` | Batch/multi-element processing and fitting; select `--plot structure`, `full`, or `paper` for figures |
| `python -m xafs.cli.xafs_report` / `xafs_report.py` | `structure` | Complete S1-S7 report, diagnostic figures, fit table, and HTML |
| `paper_figures.py` | - | Redraw publication figures and CN tables from an existing `fit.json` |

Shared options:

| Option | Values/default | Meaning |
|---|---|---|
| `--plot` | `none`, `structure`, `full`, `paper` | Figure bundle |
| `--plot-formats` | default `png`; accepts `png,pdf` | Raster and/or vector export |
| `--plot-dpi` | default 300 | Raster resolution |
| `--phase-correct` | boolean | Export separate `<stem>_phase_corrected.png/.csv`; structure mode already includes a comparison panel |
| `--chi2-contour` | boolean | Export first-shell (N, sigma^2) Delta-chi^2 ellipses at 1/2/3 sigma |
| `--ref-foil` | path, including `.prj::Group` | Rigidly align the sample energy scale to a separately measured reference foil; mutually exclusive with `--align` |
| `--no-html` | `xafs_report.py` only | Disable the single-file HTML report |

## 2. Core figures

### Figure 1: `<stem>_structure_main.<ext>` (six panels)

This figure summarizes oxidation/electronic state, data quality, real-space shell assignments, and gate status.

- **(a) Normalized XANES and white line:** absorption edge and white-line position on E-E0.
- **(b) First derivative d mu_norm/dE:** pre-edge/shoulder structure.
- **(c) k^w chi(k) fit and residuals:** fitted k region and residual trace for checking high-k coverage.
- **(d) R-space fit and path-by-path decomposition:** experiment, total fit, real part, residual, and each fitted path's standalone |chi_i(R)| contribution.
- **(e) Morlet WT |W(R,k)|:** light scatterers appear at lower k and heavy scatterers at higher k. Theoretical ridge windows are anchored from fitted paths. If a light outer shell is masked by a nearby heavy-shell ridge, the guide is marked `[masked by ...; th k~...]`; an unexplained light-shell signal in the heavy region produces `[mismatch!]` and blocks PASS.
- **(f) Fitted structure and physical gates card:** sample, Top-1 structure, per-path R/sigma^2, R-factor, Delta E0, N_var/N_idp, S0^2 source, and gate warnings. Quantitative text is read from `result_qualification`. Formal CN is displayed only when `qualification.level="formal_cn_qualified"`, `cn_claim_allowed=True`, and no gate warning blocks it; otherwise paths show `N=DIAGNOSTIC ONLY (gated)`. Under `motif_weights`, N is labelled `N_eff`; passing weights show `WEIGHTS QUALIFIED` with "CN not applicable", and rejected weights show `WEIGHTS REJECTED` without exposing raw N_eff.

### Figure 2: `<stem>_shell_dissection.<ext>` (three panels)

- **(a) Multi-k-weight FT:** normalized k1/k2/k3 comparison. A heavy outer shell normally grows at higher k weight; persistent shrinkage warns against the heavy-scatterer hypothesis.
- **(b) Apparent R versus phase-corrected |chi(R)|:** phase correction restores apparent FT peaks (typically 0.3-0.5 A short) toward fitted bond lengths.
- **(c) Shell 1D WT k-profiles versus reference elements:** profiles are anchored within tight windows around each fitted FEFF path. A ridge at the transform boundary is marked `[edge!]`. A heavy outer shell (Z>=20) with k_peak <= light-first-shell k_peak+0.3 A^-1, boundary truncation, or sigma^2>0.010 A^2 produces a prominent warning badge.

### Figure 3: `<stem>_candidates_compare.<ext>`

Generated in `full` mode when structure candidates exist. R-space and k-space panels compare the experiment with top-ranked competing motifs.

### On-demand figures

- `<stem>_rdf_distribution.<ext>`: reconstructed pair distribution when C3/C4 varies; shows mode, mean, thermodynamic mean, and clipped/non-unimodal warnings.
- `<stem>_chi2_contour.<ext>`: first-shell (N, sigma^2) confidence ellipses for Delta-chi^2=2.30/6.18/11.83.
- `<stem>_paper.<ext>`: compact publication multi-panel figure with path-by-path R-space decomposition.

## 3. Tables and machine-readable records

| File | Format | Purpose |
|---|---|---|
| `<stem>_fit_table.csv` | UTF-8 BOM CSV | Preserves the frozen seven-column schema; unauthorized N is `n/a (gated)`; qualified `motif_weights` uses `N_eff` and a non-CN footnote |
| `<stem>_fit_table.md` / `.png` | Markdown/PNG | Same values in paper/table form; C3 column appears when fitted |
| `<stem>_summary.csv` | CSV | Structure top1/status, gates, S0^2 source, N_var/N_idp, WT k sanity, preprocessing audit, outer-shell F-test, static splitting |
| `<stem>_indicators.csv` | CSV | Full set of physical indicators |
| `<stem>_meta.json` | JSON | `params`, `gates`, `decisions`, `formal_cn`, `run_manifest`, and unified `qualification` |
| `<stem>_structure_id.json` | JSON | Full candidate ranking and coverage |
| `<stem>_report.html` | single-file HTML | Summary cards, gates, fit table, and inline structure figures |
| `<stem>_{mu,xanes,chik,chir,chiq,wavelet}.csv` | CSV | Data corresponding to plot panels |

Formal outputs use atomic writes in `src/xafs/io/xafs_writer.py` and back up existing files under `.backup/<timestamp>/` before replacement. Qualification fields have the same meaning across JSON, CSV, HTML, tables, and main figures; see [CN_REPORTING_STANDARD.md](./CN_REPORTING_STANDARD.md).

