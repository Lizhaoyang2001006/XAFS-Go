# XAFS Data-Processing User Guide (Operational Edition)

> **One-line workflow:** prepare a spectrum, run the pipeline, read the fit table and figures, then decide whether the result is publishable. This guide is for researchers new to XAFS-Go. Equations are summarized in the appendix; authoritative definitions live in [PHYSICS_SPEC.md](./PHYSICS_SPEC.md). To export a PDF, open this Markdown in Typora, Obsidian, or VS Code and use the Markdown-PDF export command.

## 0. Scope

| Suitable | Not suitable |
|---|---|
| Raw XDI, XDAC, or column-text spectra | Long-range crystal-structure solution |
| Determining neighbour number N, distance R, and disorder sigma^2 around an absorber | Claiming results for an unknown element or edge without first establishing the chemistry |
| Using XRD, a CIF, or literature structure as a hypothesis; otherwise use the L1 first-shell fallback | Expecting the pipeline to guess the absorber; it refuses when the absorber is unspecified |
| Single-atom catalysts (first-shell M-N/C/O diagnostics) | Simultaneously freeing nearly indistinguishable M-C, M-N, and M-O paths; heavily overlapping shells; collinear multiple-scattering geometries fitted with single scattering only |

## 1. Three-minute quick start

### Step 1: prepare inputs

Know the raw spectrum format (XDI, XDAC, column text, or Athena `.prj::Group`), absorber and edge, approximate chemical state, and whether a candidate CIF/structure is available. If element or edge is unknown, stop and establish it from the experiment or literature.

### Step 2: run the pipeline

```bash
python run_xafs.py data/sample_Fe.xdi --absorber Fe --fit -o xafs_out/sample_Fe
```

Common variants:

| Task | Additions |
|---|---|
| Metallic bcc Fe, single-shell screening | `--fit-motif fe_bcc --chemical-state metal --fit-rmax 2.25` |
| Select a candidate structure | `--fit-motif goethite --allow-ambiguous` |
| Mixed phases or multiple-site weights | `--fit-weights` |
| Fluorescence Booth self-absorption correction | `--self-absorption-formula <formula> --self-absorption-thickness <um> --self-absorption-density <g/cm3>` |
| Select an Athena project group and apply `bkg_eshift` | `"project.prj::Group" --apply-eshift` or `--prj-group Group` |
| XANES linear-combination fit on absolute photon energy | `--lcf-standards std1.xdi,std2.xdi` |
| Publication six-panel structure figure | `--plot paper` or `PYTHONPATH=src python -m xafs.cli.paper_figures ...` |
| Multiple elements | `python run_xafs.py a.xdi b.xdi --multi-element -o xafs_out/batch` |

Outputs go to the requested directory; existing files are backed up before replacement.

### Step 3: inspect core outputs

| Output | Purpose | Inspect |
|---|---|---|
| `*_structure_main.png` | Six-panel structure diagnostic | XANES, derivative, k-weighted chi fit/residuals, R-space path decomposition, WT, gates |
| `*_shell_dissection.png` | Shell identity and true-distance check | k1/k2/k3 comparison, phase-corrected R, per-shell WT profiles |
| `*_fit_table.csv`, `.md`, `.png` | Quantitative fitted parameters | N, R, sigma^2, R-factor, uncertainties; paper-table source |
| `*_summary.csv`, `*_indicators.csv` | Gate and diagnostic summary | R-factor, Delta E0, S0^2 source, top structure, self-absorption state |

### Step 4: apply gates before publication

| Metric | Practical interpretation | Required action |
|---|---|---|
| R-factor | <0.05 excellent; 0.05-0.08 cautious yellow; hard gate is <=0.08 | Above 0.08 is rejected; simplify the model or fix data/E0 |
| abs(Delta E0) | <=5 eV good; 5-10 eV check; 10-15 eV high-risk; hard gate <15.0 eV (optimizer bound ±15.0 eV) | Reaching >=15.0 eV sets `delta_e0_bad` and rejects CN; investigate E0 or model |
| N uncertainty | For bulk standards, N should approach the ideal integer. For catalysts/nanomaterials, a finite uncertainty and physically bounded effective N are expected | Hard gate sets `n_err_bad` when `n_err > 1.0` or `n_err > 0.5 * N` (or negative N); fall back to L1 |
| Edge step Delta mu0 | Transmission optimum roughly 0.5-1.0; code classifies `< 1.5` low, `[1.5, 2.5)` moderate, `>= 2.5` high thickness/pinhole risk. Fluorescence usually 0.02-0.1: `>= 0.3` warns (`risk="possible"`), uncorrected `>= 1.0` forces `cn_gate=True` | Treat warnings as diagnostic; uncorrected fluorescence with `Delta mu >= 1.0` disables quantitative CN |
| sigma^2 | Room-temperature first-shell range typically 0.002-0.015 A^2 (higher values can physically occur at elevated temperature, in weak outer shells, in collinear 4-leg MS paths with `sigma^2_MS ~= 4 sigma^2_1`, or under strong static disorder) | `sigma^2 <= 0` or pinned at the lower bound (`<= 0.0005 A^2`, hard gate `sigma2_at_bound`) is nonphysical and disables CN. `sigma^2 > 0.020 A^2` in a room-temperature first shell raises a diagnostic plot alert (optimizer upper bound `0.04 A^2`) and warrants review or downgrade for static splitting, noise absorption, or non-Gaussian cumulants |
| Independent points | Advisory N_var <= (2/3) N_idp; hard rule N_var < N_idp | Truncate higher shells when the budget is exceeded |
| Parameter correlation | abs(rho) < 0.80 green; 0.80-0.90 yellow (+5% systematic budget and HTML warning); >= 0.90 red (+10% systematic budget and plot alert) | Fix or constrain a variable, or fall back to L1 |

#### Final eight checks

Do not release an outer-shell or quantitative coordination conclusion unless all checks pass:

1. **Energy scale and E0.** Confirm the reference foil/oxide and sample share an energy reference; compare derivative E0, half-height edge, and white-line positions. Do not mistake monochromator drift for chemical shift.
2. **High-k signal-to-noise and cut-off.** Inspect k > 10 A^-1 and the high-R noise indicator. Tighten `--kmax` when single-scan fluorescence noise dominates; do not let noise generate outer-shell peaks.
3. **WT k-space ordering and boundary truncation.**
   - Read `wt_k_sanity` and the `[edge!]` marker. A shell with k_peak at the left boundary (k_min + sigma) or right boundary is truncated and cannot identify an element.
   - For a light first shell (C/N/O, Z<20) and a heavy outer scatterer (Fe/Ni/Co/Ce/Pt), the heavy-shell WT ridge should normally sit at higher k. A heavy outer shell with k_peak <= light-first-shell k_peak + 0.3 A^-1 is flagged and cannot be advertised as WT-confirmed.
   - A light outer shell (Z<20, FEFF k_peak near 5 A^-1) must not be assigned to a high-k heavy-scatterer island (k >= 7.5 A^-1). When a neighbouring heavy shell such as Pt-Pt masks the same region, the plot marks `[masked by Pt-Pt; th k~5.0]`; if the model omits a plausible heavy scatterer, the red warning indicates a missing shell.
4. **k1/k2/k3 trend.** A real low/moderately disordered heavy outer shell normally grows relative to the first peak at higher k weight. Persistent shrinkage at k3 contradicts a robust heavy-shell assignment.
5. **High sigma^2 and Ramsauer-Townsend effects.** At sigma^2 >0.010 A^2, damping and heavy-atom backscattering minima can move the theoretical WT ridge from roughly 10 A^-1 toward 5-6 A^-1. Fixed-sigma^2 reference guides no longer apply; compare with the fitted sigma^2 and beware high-N/high-sigma^2 combinations absorbing noise.
6. **Outer-shell Hamilton F-test.** Require `outer_shells_f_test_confidence >= 0.95` and dfd >=1. A lower R-factor alone does not justify adding a shell.
7. **Bounds, correlations, and degrees of freedom.** Check R bounds, sigma^2 lower-bound gate (`> 0.0005 A^2`; review/degrade room-temperature first shells `> 0.020 A^2`), correlations (`< 0.90` alert, `< 0.80` green), one global Delta E0, `abs(Delta E0) < 15.0 eV`, and `N_var < N_idp` without the +2 convention.
8. **Qualification consistency.** Read `qualification.level` and the mode-specific flags. Formal CN requires `cn_claim_allowed=True`; `diagnostic_only`, `diagnostic_rejected`, or `formal_cn_rejected` cannot be presented as a formal result. In `motif_weights` mode, N is an effective degeneracy N_eff, not CN; `cn_applicable=False` and `cn_reliable=False` are expected. Use `weights_claim_allowed` and `WEIGHTS QUALIFIED` for weight claims. Rejected values must remain hidden or marked diagnostic in tables and figures.

## 2. Workflow from spectrum to paper table

```mermaid
graph TD
    A[Raw spectrum XDI/XDAC/text] -->|S1 read/despike| B[Clean mu(E)]
    B -->|S2 edge location| C[E0 eV]
    C -->|S3 normalization| D[mu_norm(E)]
    D -->|S4 background| E[chi(k)]
    E -->|S5 Fourier transform| F[chi(R) with fixed S0^2]
    F -->|S6 WT support| G[S6.5 structure ID]
    G -->|S7 R-space fit| H[N, R, sigma^2, R-factor, Delta E0]
```

| Stage | Action | Key caution |
|---|---|---|
| S1 | Identify format, compute mu(E), merge compatible scans, despike | Wrong I0/I1 mapping is a common error |
| S2 | Locate E0 | Align with a simultaneously measured reference foil when precision matters |
| S3 | Normalize pre-edge to zero and post-edge near one | Plateau should lie in 0.85-1.15 |
| S4 | Remove isolated-atom background | R_bkg must be below the first-shell rise. Default 1.0-1.1 A; for very short M=O/M=N bonds, consider 0.8-0.9 A, but check for low-R background leakage |
| S5 | Fourier transform | FT peaks are apparent distances and are typically 0.3-0.5 A short; never copy them into a paper as bond lengths |
| S6 | Morlet wavelet transform | Qualitative support only; resolution and cone-of-influence limits prevent quantitative use alone |
| S6.5 | Structure identification | Candidate ranking, not proof of structure |
| S7 | R-space fit | Obtain N, R, sigma^2, R-factor, Delta E0, and uncertainties |

## 3. Three-step interpretation

1. **Overall quality.** Read R-factor and Delta E0. Below R-factor 0.05 is excellent; 0.05-0.08 needs checking and is the hard upper region. abs(Delta E0)<=5 eV is strong, 5-10 eV merits review, and >10 eV should normally be downgraded (hard rejection triggers at `|Delta E0| >= 15.0 eV`; optimizer box bound `±15.0 eV`). Above the hard gates, reduce to L1 or fix the model/data.
2. **Physical N and sigma^2.** Bulk reference compounds should approach ideal integers. Highly dispersed catalysts can have non-integer effective N, but N must stay within a defensible physical upper bound and its uncertainty must be finite. Negative or unconstrained N triggers L1. `sigma^2 <= 0` or pinned at the lower bound (`<= 0.0005 A^2`, hard gate `sigma2_at_bound`) is nonphysical and automatically blocks CN regardless of R-factor. `sigma^2 > 0.020 A^2` in a room-temperature first shell is suspect (unless physically expected for elevated temperature, weak outer shells, or collinear 4-leg MS paths) and warrants review or downgrade for static splitting, noise absorption, or non-Gaussian cumulants. Strong N-sigma^2 correlation indicates degeneracy; use multi-k weights or retreat to L1.
3. **Bond length.** Paper tables use only fitted, FEFF phase-corrected R from `fit_table`, never the raw FT peak position.

## 4. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Ratio/median or channel error | Fluorescence mistaken for transmission or columns mapped incorrectly | Check headers and mode; use explicit self-absorption inputs for concentrated fluorescence |
| `N_idp <= n_varys` | Too many paths or narrow window | Reduce R window or variables |
| `no_match` | No suitable bulk motif | Fall back to L1 first shell |
| `ambiguous` | Top candidates too close | Use L1 or supply a justified `--fit-motif` |
| Negative N / huge uncertainty | Wrong S0^2/model or strong N-sigma^2-Delta E0 correlation | Fall back to L1; use multi-k joint fit |
| Overlapping M-C/M-N/M-O | Nearly identical backscattering | Do not freely fit all three; fit one effective M-(N/C/O) shell or use DFT constraints |

**Fluorescence self-absorption:** Booth correction needs formula, thickness, density, and angles. Without reliable inputs, CN may be biased low; disclose its semi-quantitative status, while phase-corrected distances may remain useful. The pipeline refuses quantitative CN when uncorrected Delta mu>=1.0.

**WT:** Never infer CN from WT intensity. Use WT only as qualitative support and respect the cone-of-influence and boundary flags.

**Delta E0 and R:** Strong correlation means a large Delta E0 can bias R. Values above 10 eV require strong scrutiny before publishing absolute distances.

## 5. End-to-end example: Fe foil calibration and an unknown Fe/TiO2 catalyst

### Calibrate S0^2 with fixed N

In EXAFS amplitude, N and S0^2 multiply. For S0^2 calibration, fix the crystallographic N and fit S0^2. For a bcc Fe foil first shell N=8:

```bash
PYTHONPATH=src python src/xafs/core/calibrate_s02.py data/Fe_foil.xdi --absorber Fe --motif fe_bcc -o xafs_out/Fe_foil_S02
```

A plausible illustrative result might be S0^2=0.80+/-0.02 with R near 2.486 A. If S0^2 falls below 0.70, check foil thickness/pinholes and first/second-shell truncation artifacts before using it. Do not transfer a metallic-foil S0^2 directly to oxides; use a literature/oxide-standard value or the locked Fe oxide value 0.803.

For QC, one may instead fix S0^2 and fit N on a foil: N near 8 and R near 2.48 A is a sanity check. The raw FT peaks are near 2.15 and 2.50 A for the first and second bcc Fe shells and are not bond lengths.

> These numerical values are illustrative. Use the actual fit table and uncertainties from your data.

### Unknown sample

If structure identification is confident, fit the multi-shell model with the appropriate S0^2:

```bash
python run_xafs.py data/unknown_Fe.xdi --absorber Fe --fit -o xafs_out/unknown_Fe
```

If identification is ambiguous/no-match, or the material is highly dispersed, fall back to the first shell:

```bash
python run_xafs.py data/unknown_Fe.xdi --absorber Fe --fit --fit-rmax 2.1 -o xafs_out/unknown_Fe_L1
```

If a candidate is justified externally:

```bash
python run_xafs.py data/unknown_Fe.xdi --absorber Fe --fit --fit-motif goethite --fit-rmax 3.2 --allow-ambiguous -o xafs_out/unknown_Fe_goethite
```

Inspect `*_structure_main.png`, `*_shell_dissection.png`, `*_fit_table.csv`, `*_summary.csv`, and `*_indicators.csv`. A table entry should include N and its uncertainty, phase-corrected R and uncertainty, sigma^2, and the shared global Delta E0. State k and R windows, S0^2 source, model, and whether the result is formal CN or diagnostic. Do not include failed gates in a paper table as accepted values.

## Appendix A: formulas

- k = sqrt(0.2624685 (E-E0)) A^-1.
- Transmission mu(E) = ln(I0/It) = -ln(It/I0).
- Normalization: mu_norm = (mu - mu_pre)/(edge step).
- chi(k) = (mu - mu0)/edge step.
- Fourier transform uses `exp(-i 2kR)`; modulus |chi(R)| is displayed. Uncorrected peaks are apparent distances.
- Multi-path EXAFS: sum_j [N_j S0^2 F_j(k)/(kR_j^2)] exp(-2 sigma_j^2 k^2) exp(-2R_j/lambda(k)) sin(2kR_j + phase_j(k)).
- R-factor = sum |chi_exp - chi_model|^2 / sum |chi_exp|^2 (complex R-space modulus).
- Reduced chi-square = chi^2/(N_idp-N_var); adding a shell must improve the statistical description, not only shave R-factor.
- Radial resolution is approximately pi/(2 Delta k).
- **Independent points:** N_idp = 2 Delta k Delta R / pi with **no +2**, consistent with [AGENTS.md](./AGENTS.md) and [PHYSICS_SPEC.md](./PHYSICS_SPEC.md). The hard rule is N_var<N_idp; N_var <= 2/3 N_idp is the advisory redundancy target.

| Symbol | Meaning | Determined by | Fitted? |
|---|---|---|---|
| N | Coordination number | Experiment | Yes |
| R | Phase-corrected bond length | Experiment | Yes |
| sigma^2 | Debye-Waller factor | Experiment | Yes |
| S0^2 | Amplitude reduction factor | Standard calibration | Fixed |
| Delta E0 | Absorption-zero shift | Experiment | One global variable across shells |
| R_bkg | Background spline scale | Pipeline optimization or user default | Adjustable |

## Appendix B: CLI quick reference

```bash
# Read, normalize, identify, fit, and draw structure diagnostics
python run_xafs.py sample.xdi --absorber Fe --fit --plot structure -o xafs_out/sample

# Full report
python src/xafs/cli/xafs_report.py sample.xdi --absorber Fe -o xafs_out/sample_report

# Explicit candidate and mixed-site weights
python run_xafs.py sample.xdi --absorber Fe --fit --fit-motif goethite --allow-ambiguous
python run_xafs.py sample.xdi --absorber Fe --fit --fit-weights

# Catalytic constructions
python run_xafs.py sample_Pt.xdi --absorber Pt --fit --catalytic-model "algo:host=TiO2,surface=cleave:111,anchor=Pt,site=bridge,rcut=5.0"
python run_xafs.py sample_Fe.xdi --absorber Fe --fit --catalytic-model "algo:host=ZSM-5,replace=Al,dopant=Fe,buckling=0.15,rcut=6.0"
python run_xafs.py sample_Co.xdi --absorber Co --fit --catalytic-model "algo:host=Co3O4,center=Co,disorder=0.06,rcut=4.5" --vary-c3 first
```

| Option | Meaning / guidance |
|---|---|
| `--absorber` | Required when not explicit in input metadata |
| `--e0-method` | `derivative`, `half_height`, or `manual` |
| `--fit-rmax` | Upper R window in fitted R space; choose to avoid unresolved outer shells |
| `--kmin`, `--kmax` | k window; common starting values 3 and 12 A^-1. For low loading/noisy data, reducing kmax lowers N_idp and increases overfitting risk |
| `--rbkg` | Background cut-off. Default 1.0-1.1 A; lower to 0.8-0.9 A only for genuine ultra-short bonds, and check background leakage |
| `--ref-foil` | External same-batch reference foil spectrum (including `.prj::Group`) for rigid energy calibration; records SHA-256 and sets `non_simultaneous_warning=True` |
| `--s02` | Explicit S0^2; highest precedence |
| `--chemical-state` | For example `metal` for metallic Fe |
| `--formal-cn --phase-cif` | Formal CN path with a verified experimental CIF; also `--phase-id` for the offline phase pack |
| `--prj-group`, `--apply-eshift` | Athena project group selection and optional energy shift application |
| `--lcf-standards` | Comma-separated XANES end-member files; outputs LCF JSON/PNG and summary fields |
| `--plot` | `none`, `structure`, `full`, or `paper` |
| `--self-absorption-*` | Booth fluorescence correction inputs; mode is inferred from headers/project metadata |
| `--fit-weights` | Softmax phase/site weights for compatible mixture motifs |
| `--allow-ambiguous` | Permit top candidate despite an ambiguous structure ID; use cautiously |
| `--s02-from-t5` | Apply a calibrated self-test value only for its documented element/mode; never for a real unknown sample |

## Appendix C: four questions before running

1. Which element and edge were measured?
2. What material is expected? Is there XRD, a refined CIF, or a literature model?
3. What is the chemical composition, loading, and support?
4. How was it synthesized and treated (atmosphere, temperature, washing)?

## Appendix D: S0^2 precedence and values

Precedence: explicit `--s02` > `--chemical-state` > `--s02-from-t5` > static `absorber.py`.

| Element | Value | Applicable system | Note |
|---|---:|---|---|
| Fe | 0.803 | Oxides/hydroxides | Locked production value |
| Fe | 0.6566 | Metallic Fe | Use `--chemical-state metal`; locked internal cross-check value for the bundled Fe-foil fixture — do not transfer to oxides |
| Co / Ni / Cu / Pt | 0.7308 / 0.7795 / 0.8670 / 0.8075 | Metal foils | Calibrated values |
| Other locked elements | none | Cr, Mn, Zn, Mo, Ru, Rh, Pd, Ag, Ir, Au, Ce, U | Supply explicit calibrated S0^2 or a valid chemical-state path; never fill an empirical guess |

For a freshly measured beamline foil, an S0^2 below 0.70 should trigger a thickness/pinhole/truncation review rather than being transferred across systems (`0.6566` above is specifically the locked internal cross-check value for the bundled Fe-foil fixture). The built-in reference and calibration data are software fixtures only; real samples require a same-beamline standard and retained raw data/hash.

> This is the user guide. Developer and architecture constraints are in [AGENTS.md](./AGENTS.md), [contributing.md](./contributing.md), and [PHYSICS_SPEC.md](./PHYSICS_SPEC.md).

