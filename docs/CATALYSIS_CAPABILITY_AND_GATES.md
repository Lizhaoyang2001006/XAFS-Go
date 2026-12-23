# Catalysis XAFS Analysis: Capabilities, Outputs, Gates, and Parameter Ledger

## 1. Intended use

XAFS-Go is a reproducible local-structure analysis pipeline for catalysis and materials samples. It preprocesses raw XAS, audits data quality, identifies candidate structures, fits EXAFS/EXAFS-like models, and produces qualification-aware tables/figures. It does not replace XRD/TEM/XPS/DFT evidence or automatically guess sample chemistry.

## 2. Runtime flow and tracks

S1 reads and converts the spectrum, merges compatible scans, and audits/preprocesses artifacts. S2 locates E0. S3 normalizes. S4 models the isolated-atom background to extract chi(k). S5 Fourier-transforms. S6 computes WT diagnostics. S6.5 ranks candidate structures. S7 performs constrained R-space fitting and formal/conditional CN handling when prerequisites are met.

Two structural tracks exist:

- **Diagnostic motif track:** static/generated motifs for candidate ranking and self-tests. It does not become a formal source merely because a fit is good.
- **Verified phase track:** explicitly supplied CIF or local verified phase pack entry, with matching SHA-256, space-group/stoichiometry checks, absorber site, and inherited fit protocol.

## 3. Catalyst capability matrix

Supported: single-atom sites, supported interfaces, oxide/metal/foil phases in the verified pack, dopants, multi-site oxide weighting, constrained clusters, disorder/static-splitting diagnostics, XANES LCF, multi-element batching, and unit/consistency checks.

Not automatic: absorber/edge discovery, proof of a unique unknown interface, universal formal CN without a qualified structure, raw-data recalibration from a sample's own beamline without a measured standard, or first-principles XANES confirmation without actually running DFT/FDMNES.

## 4. Outputs

- `*_mu.csv`, `*_xanes.csv`, `*_chik.csv`, `*_chir.csv`, `*_chiq.csv`, `*_wavelet.csv`: traceable intermediate spectra for plots and downstream analysis.
- `*_structure_main.png`: six-panel XANES/derivative/k-fit/R-space fit and per-path contribution/WT/gate card.
- `*_shell_dissection.png`: multi-k comparison, phase-corrected distance check, and 1D WT profiles.
- `*_fit_table.csv/.md/.png`: fit values and uncertainties; CSV keeps the seven-column frozen schema, using `n/a (gated)` for unauthorized N and `N_eff` for qualified motif weights.
- `*_summary.csv` / `*_indicators.csv`: top structure/status, gates, S0^2 source, N_var/N_idp, WT health, preprocessing audit, outer-shell F-test, and static-splitting indicators.
- `*_meta.json`: parameters, gates, decision trace, formal-CN block, software/provenance manifest, and unified qualification.
- `*_structure_id.json`: full candidate scores and coverage/ambiguity result.
- `cn_table.csv`, `*_cn_table.md/.png`: formal conditional/multi-site CN disclosure and rejection rows when the formal track is requested.
- `*_report.html`: self-contained report with summary cards, gates, fit table, and figures.

All formal writes use atomic replacement and back up existing output under `.backup/<timestamp>/`.

## 5. Key indicators

| Indicator | Meaning | Typical caution |
|---|---|---|
| E0 / Delta E0 | Edge reference and fitted absorption-zero shift | Large shift can indicate wrong phase, Z, or E0 reference; hard gate abs(Delta E0)<15 eV (bound ±15 eV) |
| Edge step / plateau | Optical thickness/self-absorption/quality | Normalized plateau should lie in 0.85-1.15; uncorrected concentrated fluorescence blocks quantitative CN |
| R-factor | Weighted residual ratio | Hard gate <=0.08; it decreases with extra variables and alone cannot prove a shell |
| chi-square / Hamilton F-test | Whether added paths improve the statistical model | Require executable, valid and significant (>=95%) test before retaining an outer shell or metal bond |
| N, R, sigma^2 | Coordination number, phase-corrected distance, Debye-Waller factor | Correlated; non-finite, boundary-pinned, or nonphysical values block formal claims |
| N_idp / N_var | Stern information budget | `2 Delta k Delta R/pi`, no +2; hard `N_var<N_idp`, advisory `N_var<=(2/3)N_idp` |
| Correlation matrix | Parameter degeneracy | `abs(rho)>=0.90` is severe; N-sigma^2 degeneracy may require multi-k weights or L1 |
| WT k_peak sanity | Whether a shell minimum/maximum is interior and compatible with scatterer Z | Boundary `[edge!]`, light/heavy mismatch, high-disorder shifts require downgrade |
| Structure ID score/status | Candidate ranking evidence | `confident`, `partial`, `ambiguous`, `no_match`; never proof of structure |
| S0^2 provenance | Source of amplitude reduction factor | Fixed/calibrated; 12 locked elements cannot use guessed values |

## 6. Gate groups

- **Data quality/normalization:** non-empty finite arrays, edge visibility, plateau range, self-absorption, alignment/reference state.
- **Formal source:** real CIF/source ID, SHA-256, model level, occupancy/absorber-site validity.
- **CIF crystallography:** parseable cell/sites, symmetry/space group, stoichiometry, and site occupancy.
- **Structure identification:** score/margin thresholds and ambiguous/no-match behavior.
- **Fit reliability:** finite parameters, optimizer convergence, covariance/rank, R-factor, Delta E0, correlations, sigma^2 bounds, independent points, F-tests, WT sanity.
- **Conditional/formal CN:** qualified structure, S0^2 source, protocol inheritance, consistency, complete per-shell provenance, systematic budget.
- **S0^2/T5:** calibrated source and provenance; bundled T5 fixtures are self-tests only.
- **Degrade/reject:** failures return L1 diagnostic or explicit rejected rows, preserving reasons and raw audit values.

## 7. Parameter display and precedence

S0^2 precedence is explicit `--s02` > `--chemical-state` > `--s02-from-t5` > static `absorber.py`. The 12 uncalibrated elements remain `s02=None` until explicitly supplied. Fe oxide production value 0.803 is locked; metallic Fe needs `--chemical-state metal`.

`*_meta.json` records actual CLI/config parameters, source/phase/CIF provenance, gates and decisions, unified qualification, formal CN, and run manifest. Terminal summaries and output tables must agree with those records.

## 8. Typical workflows

```bash
# Single-atom Fe-N-C diagnostic
python run_xafs.py sample.xdi --absorber Fe --fit \
  --catalytic-model "sac:N4@2.00,axial=O@2.12,C@2.90" \
  --fit-rmin 1.0 --fit-rmax 3.2 -o xafs_out/FeNC

# Fe-ZSM-5 with fixed lattice constraints
python run_xafs.py sample.xdi --absorber Fe --fit \
  --catalytic-model "algo:host=ZSM-5,replace=Al,dopant=Fe,buckling=0.15,rcut=6.0" \
  -o xafs_out/FeZSM5

# Formal CN from a verified oxide CIF and explicit site
python run_xafs.py sample.xdi --absorber Ni --fit --formal-cn \
  --phase-cif model.cif --absorber-site Ni1 -o xafs_out/NiO

# Multi-site oxide
python run_xafs.py sample.xdi --absorber Co --fit --formal-cn \
  --phase-id COD:9005888 --absorber-site all -o xafs_out/Co3O4

# LCF and batching
python run_xafs.py sample.xdi --absorber Pt --lcf-standards a.xdi,b.xdi -o xafs_out/LCF
python run_xafs.py a.xdi b.xdi --multi-element -o xafs_out/batch
```

Examples are templates. Candidate motifs, constructed clusters, and explicit `--allow-ambiguous` fits are diagnostic unless independent structural provenance and all gates support formal CN.

## 9. Interpretation examples

- **Formal CN passes:** CIF and site verified, S0^2 calibrated, protocol inherited, fit health and outer-shell/WT/correlation gates pass, S0^2/systematic budget disclosed; report fitted phase-corrected R and per-shell N/uncertainty.
- **Formal CN rejected:** record the reason (for example protocol mismatch, bound sigma^2, weak F-test, self-absorption, missing CIF) and retain only diagnostic values.
- **SAC/DAC hypothesis:** report the assumed constructed model and explicitly state it is not a CIF-derived structure.
- **No-match structure:** fall back to L1 first-shell screening and disclose unexplained peaks.

## 10. Hard boundaries

No proof of a unique unknown structure from EXAFS alone; no formal CN without a qualified phase/S0^2/protocol; no relaxation of physical gates; no hiding rejected values; no DFT/FDMNES confirmation without executed calculations and archived inputs/results; no transfer of bundled reference-fixture calibration to a user's real sample.

## 11. Version and contracts

Unified qualification schema: `xafs-result-qualification-v2`. Contract checks are in `tests/`, `regression_test.py`, and `run_ci.py`; see [CN_REPORTING_STANDARD.md](./CN_REPORTING_STANDARD.md), [PHYSICS_SPEC.md](../PHYSICS_SPEC.md), and [FDMNES.md](./FDMNES.md).

