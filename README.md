# XAFS Processing and Quantitative Analysis Pipeline

> **Purpose and bottom line**: XAFS-Go is a research workstation for XAFS/EXAFS processing, structure identification, and coordination-number analysis. It is deliberately strict: it will not hide bad data, relax physical gates, accept underconstrained fits, present an uncorrected Fourier-transform peak as a true bond length, or package an L1 first-shell fallback as a publishable quantitative PASS. The researcher remains responsible for energy calibration, choosing a physically justified structural hypothesis, reviewing audit warnings, and judging S0^2 and self-absorption systematic errors.
>
> **Qualification model**: fit health, CN reliability, formal CN, motif weights, and LCF weights are separate decisions. Read `qualification.level`, `cn_claim_allowed`, and `weights_claim_allowed`; every JSON, CSV, HTML, and PNG consumer uses the same result object. Reporting requirements and capability boundaries are in [docs/CN_REPORTING_STANDARD.md](./docs/CN_REPORTING_STANDARD.md) and [docs/CATALYSIS_CAPABILITY_AND_GATES.md](./docs/CATALYSIS_CAPABILITY_AND_GATES.md).

## Quick start

```bash
# Validated Python 3.13.5 environment
pip install -r requirements-lock.txt

# A: main pipeline (preprocessing audit + structure ID + quantitative CN fit + structure figures)
python run_xafs.py "data/tutorial_data/02_Fe_standards/Fe_lepidocrocite.000" --absorber Fe --fit --plot structure -o xafs_out/sample_Fe

# B: full report entry point (single-file HTML, seven-column paper fit table, full indicators)
python src/xafs/cli/xafs_report.py "data/tutorial_data/02_Fe_standards/Fe_lepidocrocite.000" --absorber Fe -o xafs_out/sample_Fe_report
```

When an output directory is reused, existing outputs are backed up under `.backup/<timestamp>/` before new files are written. Key outputs:

- `*_structure_main.png`: six-panel structure diagnostic (XANES, derivative, k-weighted chi fit/residuals, R-space fit and shell decomposition, Morlet WT, gate/audit summary).
- `*_shell_dissection.png`: shell-weight comparison and true bond-length verification.
- `*_summary.csv` and `*_meta.json`: structure assignment, WT health checks, preprocessing audit, and full provenance/gate ledger.
- `*_fit.csv` and `*_fit.json`: per-shell fitted parameters and covariance summary.
- `*_fit_table.csv`/`.md`/`.png`, `*_indicators.csv`, and `*_report.html`: seven-column frozen-baseline table, full physical-indicator table, and inline-image report.

## Documentation map

| Reader | Start here | Contents |
|---|---|---|
| Experimental scientists | [user_guid.md](./user_guid.md) | End-to-end operating guide, three-step traffic-light interpretation, troubleshooting, calibration, and paper-table guidance. |
| Complex catalysis | [docs/CATALYTIC_MOTIF_PIPELINE.md](./docs/CATALYTIC_MOTIF_PIPELINE.md) | Single-atom sites, supported interfaces, doped lattices, and non-Gaussian static disorder. |
| Physics and units | [PHYSICS_SPEC.md](./PHYSICS_SPEC.md) | Authoritative equations `[EQ-01]` to `[EQ-07]`, signs, units, Stern N_idp, and code anchors. |
| Speciation methodology | [docs/XAFS_SPECIATION_METHODOLOGY.md](./docs/XAFS_SPECIATION_METHODOLOGY.md) | XANES/LCF, multi-k weighting, WT, and nested Hamilton F-test logic. |
| Developers and AI agents | [AGENTS.md](./AGENTS.md) | Architecture constraints, locked constants, gate rules, and L0-L3 validation. |
| Provenance and licences | [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md), [DATA_LICENSES.md](./DATA_LICENSES.md), [CITATIONS.md](./CITATIONS.md), [CITATION.cff](./CITATION.cff) | Ownership, third-party data, citations, machine-readable citation metadata, and Zenodo preparation. |
| FDMNES integration | [docs/FDMNES.md](./docs/FDMNES.md) | What is and is not embedded, reference release 2026-11-05, official download URL, and usage. |

## Core design principles

1. **Physical gates against overfitting**
   - Stern independent-point budget: N_idp = 2 Δk ΔR / π using the IFEFFIT/larch/Artemis convention without adding 2. The hard rule is N_var < N_idp; higher shells beyond budget are truncated during path selection. N_var <= 2/3 N_idp is a strong advisory warning, not an automatic relaxation rule.
   - One global ΔE0 is shared by all shells in a multi-shell fit.
   - For concentrated samples with Δμ >= 1.0 and uncorrected self-absorption, quantitative CN is refused (`cn_reliable=False`).
2. **Non-periodic catalytic models**
   - Dynamic topology generation through `--catalytic-model "sac:N4@2.00,axial=O@2.10,C@2.90"`.
   - First-shell coordination deficit can estimate nanoparticle size (`nanoparticle_size`).
   - Mixed-site fits can use Softmax weights (`--fit-weights`) that stay positive and sum to one.
3. **True bond lengths are separated from apparent peaks**
   - Paper tables report FEFF phase-corrected R. Uncorrected Fourier-transform peaks are explicitly labelled as apparent and are typically 0.3-0.5 A shorter.

## Repository layout

```text
src/xafs/domain/    # absorber, core constants, configuration, structure model contracts
src/xafs/adapters/  # xraylarch, xraydb, FEFF, Athena/Artemis-compatible numerical adapters
src/xafs/io/        # readers/writers, CIF gate, phase resolver, provenance helpers
src/xafs/core/      # preprocessing pipeline, audit, structure ID, fitting, LCF, calibration
src/xafs/cli/       # report, plots, special plots, paper figures
scripts/            # standalone calibration, crawler, environment check, validation, FDMNES helper
tools/              # build-time phase index and source-pool tools
data/               # NIST BMM, Athena/Demeter tutorial fixtures, calibration outputs, raw COD CIFs
_structure_lib/     # project motifs and offline COD phase pack
docs/               # methods, reporting, review, archive, and provenance documents
tests/              # unit, analytical-probe, plotting, audit, and contract tests
```

## Verification

Follow the L0-L3 levels in [AGENTS.md](./AGENTS.md):

```bash
python -m unittest tests/test_physics_p01_p07.py tests/test_analytical_probes.py tests/test_plots_structure.py tests/test_data_audit.py
python run_ci.py
python scripts/validate_real_cn.py --outdir _real_cn_validation
```

## Known limitations

| Item | Current status | Consequence / requirement |
|---|---|---|
| Reference spectra | `data/bmm_standards/` is a NIST BMM public fixture (DOI 10.18434/mds2-4032). `data/tutorial_data/` is Demeter/Athena tutorial material. Raw IIT-Lytle spectra are excluded. | Fixtures are for self-tests only. They are not calibration for a user's sample. Recalibrate S0^2 on the same beamline and retain raw data and SHA-256. |
| Fe S0^2 = 0.803 | Locked as the oxide-state compromise anchor. Metallic Fe has a separate foil cross-check value of 0.6566. | Use `--chemical-state metal` for metallic Fe; otherwise CN can be biased high by about 22%. |
| Twelve uncalibrated elements | Cr, Mn, Zn, Mo, Ru, Rh, Pd, Ag, Ir, Au, Ce, U remain `s02=None, calibrated=False` in the static table. | Automatic CN quantification refuses to start until explicit `--s02`, `--chemical-state`, or `--s02-from-t5` is supplied. |
| T5 normalization boundary cases | Some calibration attempts use `strict=False` and retain the measured plateau value and hash. | Production processing remains `strict=True` by default. A user who opts out owns the normalization and downstream CN interpretation. |
| L-edge k_max | Ce L3 (5723 eV) to L2 (6164 eV) gives an upper k_max near 10.76 A^-1; the static ceiling is 10.2. | The pipeline clips requested k_max to the elemental ceiling and records the clip. |
| Cold-start dependencies | No FEFF binary is stored in the repository; fitting uses xraylarch's `feff6l()`. Caches are ignored. | Install dependencies and build caches as needed; some phase lookups require network access. |
| Constructed clusters | Early catalytic cluster builders can show edge truncation if the cut-off or supercell is too small. | This is a construction issue, not missing symmetry expansion by gemmi. Give sufficient cut-off and supercell size. |

All formal outputs are written through `xafs_writer.py`, which creates backups instead of silently overwriting and uses atomic writes with a lock. Offline build/crawler tools and temporary FEFF directories write directly because they do not produce formal sample reports.

## Licence and archive

Original code is MIT-licensed ([LICENSE](./LICENSE)); original documentation, tables, figures, and author-owned data are CC BY 4.0 ([DATA_LICENSES.md](./DATA_LICENSES.md)). Third-party data and software retain their own terms; read [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) before publishing or depositing the repository.

