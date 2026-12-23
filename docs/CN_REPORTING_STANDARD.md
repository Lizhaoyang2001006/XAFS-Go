# CN Reporting and Structure/CIF Disclosure Standard

Version: 1.2 (2026-12-20)

This standard applies to every figure, table, CSV, JSON, paper draft, and Supporting Information file that reports a coordination number from an EXAFS fit. It is a project document under `docs/`; no example output directory is a dependency.

## 0. One-sentence rule

Every CN value must answer four questions: which structure/CIF was used, what fit parameters were used, what uncertainty and qualification level apply, and which systematic errors remain uncorrected. If any answer is missing, the value cannot be reported as a formal CN.

## 1. Required disclosure fields

| Field | Requirement |
|---|---|
| Structure source type | `source_type`: CIF, constructed cluster, motif, etc. |
| Structure reference | `source_ref`: CIF file/COD ID or construction rule |
| CIF path | Actual path when a CIF was used. Otherwise `cif=None` and output must say `CIF: none (no CIF used)` |
| CIF SHA-256 | Required whenever a CIF was used; binds the fit to the exact file |
| Absorber site | `absorber_site`: crystallographic label or fractional coordinate; for a constructed cluster, the central atom |
| Phase/model | `phase_id` and `model_level` (`crystal_cif`, `crystal_edited`, `cluster`, etc.) |
| FEFF inputs | Path and SHA-256 for every `feff.inp`; list all shells/paths |
| S0^2 | Value and source: static table, explicit `--s02`, chemical state, or T5 calibration |
| Delta E0 | Value and uncertainty when available |
| k window / weight | `kmin`, `kmax`, `kweight`, per panel and per fit |
| R window | `rmin`, `rmax` |
| Degrees of freedom | `N_idp`, number of fitted variables, R-factor |
| CN status | Per-shell status; one global label is insufficient |
| Systematic-error budget | `cn_systematics.relative_1sigma` and dominant components |

## 2. CN status levels

| Status | Meaning | Publication use |
|---|---|---|
| `formal` | Qualified structure/CIF, gates pass, shells distinguishable, no parameter pinned at a bound | May be reported with uncertainty and systematic budget |
| `diagnostic` | Constructed/candidate structure, second-shell/MS degeneracy, strong correlation, or existence-only evidence | Diagnostic only; never a formal CN |
| `upper limit` | Not detected or only bounded above | Write "< X" or "not detected"; never N=0 |
| `sigma^2 at bound` | sigma^2 pinned at a bound so N and sigma^2 cannot be separated | Degrade that shell; do not give an exact N |

Per-shell status must be visible. When `diagnostic_only=True`, all related shells must be diagnostic or lower. Degrade when a cluster was hand-constructed, a second-shell/MS decomposition is non-unique, N-sigma^2 correlation is strong, sigma^2 hits a bound, or self-absorption is uncorrected.

### 2.1 Separate qualification axes (v2)

Do not collapse everything into one status or `cn_reliable`. The unified qualification object from `result_qualification.py` (schema `xafs-result-qualification-v2`) has independent axes:

| Axis | Field | Question answered |
|---|---|---|
| Fit health | `fit_health.ok/reasons` | Convergence, finite parameters, matrix rank, residual/physical gates |
| CN applicability/reliability | `cn.applicable/reliable/qualified` | Whether N in the current mode is a CN and meets statistical/physical conditions |
| Formal CN | `formal_cn.qualified/claim_allowed` | Whether the value can enter formal `cn_table.csv` and paper text |
| Motif weights | `weights.applicable/reliable/claim_allowed` | Whether end-member weights are identifiable and usable as proportions |
| LCF weights | `assess_lcf_qualification()` | Whether the optimizer converged and the end-member matrix is identifiable |

Mode semantics:

- `motif_weights` N is an effective degeneracy, `N_eff=N_cryst*w`, not a coordination number. `cn_applicable=False`, `cn_reliable=False`, and `cn_claim_allowed=False` are expected. If weights are reliable and global gates pass, `level="motif_weights_qualified"`, `weights_claim_allowed=True`, and `diagnostic_only=False`. If weights fail, `level="motif_weights_rejected"`, `weights_claim_allowed=False`, and raw N_eff is gated from formal tables/figures.
- A routine diagnostic fit can have `cn_reliable=True` while `cn_claim_allowed=False` because no formal-CN protocol/qualification exists. Raw N must not enter quantitative columns of the fit table, main panel (f), HTML/CSV/Markdown, or summary; show `n/a (gated)` / `DIAGNOSTIC ONLY` with the reason.
- `meta.json.gates.fit` describes fit health and gates for the current mode; `meta.json.claims` reports each qualification axis without treating successful numerical fitting as permission to claim a CN.

### 2.2 Formal CN must inherit the main fit protocol

The main fit records `fit_protocol`. Before formal conditional CN rows are issued, verify data SHA-256, absorber/edge, k range, actual k weight, fit space, S0^2, MS flag, explicit user R windows, C3/C4, shared sigma^2, path constraints, BVS, isotropic constraints, shared occupancy, and weight mode.

The main fit must also bind a non-empty 64-hex `dataset_sha256`. A formal CN block must declare `protocol_inherited=True`; every row must have `gate_status` of `passed` or `warning` and a non-empty `n_fit`. Missing any condition rejects the formal row.

Currently inheritable conditional-CN protocols support R-space, single or multi-k weights (for example `kweights=(1,2,3)`), and `shared_sigma2_mode="all"` (sharing one Debye-Waller factor across all paths). Explicit path-group `shared_sigma2`, C3/C4, user path constraints, BVS soft restraints, isotropic `dR`, heteronuclear shared-occupancy branches, and `motif_weights` mode remain non-inheritable. MS and explicit R windows are inherited as recorded. If the main fit uses an unsupported setting, return `protocol_not_inherited` with the reason before issuing formal rows. If an actual conditional fit differs from the declared protocol, return `protocol_mismatch`. Both return `rows=[]`; do not substitute a different default fit.

If no explicit R window is supplied, the main fit and target CIF model each derive model-proportional shell windows. Record `rmin_source/rmax_source="model_auto"` and disclose the actual ranges. A model's automatic first-shell window must not truncate another phase. Explicit user R windows are inherited value by value.

### 2.3 Physical identifiability

- A sub-Rayleigh/light-element (Z) degeneracy warning is cleared only when an explicit constraint truly connects the warned path pair and the Jacobian is full rank. Empty constraints, unrelated path constraints, and unrelated shared sigma^2/path links do not exempt it.
- `nuclearity="m2"` library models and explicit binuclear DAC models use the same metal-bond rule: a runnable, significant Hamilton F-test and `N_M-M` larger than formal error. Otherwise set `mm_bond_unsupported=True` and disable quantitative CN.
- L1 `cn_reliable=True` describes only the synthetic first-shell fit. `coverage_ok=False` is a separate structure-coverage gate for unexplained experimental peaks; it fails `gates.fit` and blocks formal CN. L1 plus unexplained peaks is a local diagnostic, not a complete structure or formal CN.
- LCF requires explicit `optimizer_success=True`, residual degrees of freedom `n>n_free`, a full-rank end-member matrix, and condition number `kappa(S)<=1e4`. If optimizer status is absent, the system is underdetermined/rank-deficient, or the condition limit is exceeded, set weight errors to infinity and `identifiable=False`, and reject with `optimizer_failed`, `underdetermined`, or `not_identifiable`. Do not place end-member contributions, weights, or errors in quantitative summaries or legends.

### 2.4 Fail-closed reporting

`fit_rows_from_output` defaults to `gate_diagnostic=True`; disable it only for explicit recomputation of a historic numerical baseline. `paper_figures.load_fit` reevaluates qualification from facts for S7 `mode=motif/motif_weights/l1_first_shell` instead of trusting a stale or edited qualification field. Diagnostic CN values and N_eff must not enter paper CN tables. In `motif_weights`, tables/CSV/Markdown/legends say `N_eff (not CN)` and show `weights_claim_allowed`. Optimizer failures and non-finite parameters must appear consistently as diagnostic/rejected across HTML, PNG, CSV, Markdown, and JSON unless refitted successfully.

## 3. Structure and CIF disclosure

### 3.1 CIF-derived structures

Record COD ID, CIF path, SHA-256, and absorber site. The structure must pass `cif_gate.py`/phase-pack checks for space group, stoichiometry, and site validity. Changing the CIF, phase, or absorber site invalidates the previous CN fit; refit.

### 3.2 Constructed clusters

State the construction function and parameters, for example `artemis.sac_cluster_sites(1.98 A, N, CN=4, carbon_shell=True)`. Record `model_level="cluster"` and `provenance_status="constructed"`. State "not derived from a CIF phase" and do not imply crystallographic provenance. Unless an independent structural justification and all gates exist, constructed-cluster CN is diagnostic.

### 3.3 No CIF

Use `cif=None` explicitly and output `CIF: none (no CIF used)`. Do not omit the field or substitute the CIF of another phase. Without a qualified CIF/model, do not issue formal CN; keep diagnostic or rejected rows.

### 3.4 FEFF inputs

Record the path and SHA-256 of every `feff.inp`; list all shells and paths. Changing a FEFF input invalidates the previous CN provenance and requires refitting.

## 4. Fit parameters and errors

- Fix S0^2 and state its source. Do not free or replace S0^2 merely to make N look preferable.
- Separate formal covariance uncertainty from systematic budgets covering S0^2 propagation, shell merging, N-sigma^2-Delta E0 correlation, and normalization.
- Report N_idp and the variable count; values at or beyond N_idp are overfit and rejected.
- State k weight on every panel; FT peak heights at different weights are not directly comparable.
- Do not interpret features at R<R_bkg as structural peaks.
- For uncorrected self-absorption, report an absolute CN budget rather than a precise value.
- For second-shell/MS degeneracy, report existence or an upper limit rather than an exact N.

## 5. Runtime checks

```bash
python src/xafs/core/cn_disclosure.py path/to/fit.json
python src/xafs/core/cn_disclosure.py fit1.json fit2.json --warn-only
```

The checker is read-only: it does not refit, edit values, or guess a structure. Exit code 1 means a blocking disclosure gap; `--warn-only` prints without failing. `abs(Delta E0)>5 eV` produces a non-blocking `[NOTE]` that asks for review of the energy reference and model; the hard project gate remains `abs(Delta E0)<15 eV`.

In Python, `paper_figures.load_fit()`, `validate_cn_disclosure()`, and `validate_cn_advisories()` expose the same checks. For figure generation, `--strict-disclosure` makes a disclosure gap an error. `*_cn_table.md` writes a "Disclosure warnings" section; CSV ends with `disclosure_status`, `disclosure_issues`, and `disclosure_advisories`. Advisories are labelled non-blocking and do not change the status code.

## 6. Delivery checklist

- [ ] Fit JSON has a `structure` block or one supplied with `--structure-json`.
- [ ] CIF path plus SHA-256, or explicit `cif=None`.
- [ ] Constructed cluster method and every shell are described.
- [ ] All `feff.inp` paths and SHA-256 values are present.
- [ ] S0^2 value and source are present.
- [ ] Delta E0, kmin/kmax/kweight, rmin/rmax are present.
- [ ] N_idp, variable count, and R-factor are present.
- [ ] Per-shell CN status is present.
- [ ] CN systematic-error budget is present.
- [ ] Limitations (self-absorption, second-shell/MS degeneracy, k range) are stated.
- [ ] `src/xafs/core/cn_disclosure.py` returns 0, or the accepted `--warn-only` gaps are explicitly acknowledged.
- [ ] `qualification.level` matches the mode; `motif_weights` is not falsely rejected because `cn_reliable=False`.
- [ ] Formal CN contains `protocol_inherited=True`, `fit_protocol`, non-empty 64-hex `dataset_sha256`, and authorized `n_fit` rows.
- [ ] Optimizer success and finite parameters are established.
- [ ] Diagnostic/gated values are absent from formal tables, main panel (f), HTML cards, and quantitative summary columns.
- [ ] PNG, CSV, Markdown, and fit JSON agree.
- [ ] Figures were visually reviewed after generation.

## 7. Related modules

| Module | Responsibility |
|---|---|
| `cn_table.py` | Formal CN table schema, rejection rows, and authoritative CSV |
| `motif_provenance.py` | Motif source classification, CIF/SHA-256, and model level |
| `cif_gate.py` | CIF space-group, stoichiometry, and absorber-site gates |
| `paper_figures.py` | Paper figures, CN-table display, `validate_cn_disclosure()` |
| `src/xafs/core/cn_disclosure.py` | Standalone checker for this standard |
| `xafs_plots.py`, `xafs_plot_special.py` | Unified structure diagnostic figures and summary tables; not a substitute for formal CN |

## 8. Example (illustrative, not a bundled dependency)

A generic supported single-atom cluster may be constructed as M-O4 square planar at 2.00 A plus four support-cation neighbours at 3.10 A. With no CIF, output must say `CIF: none (no CIF used)`; CN rows are `diagnostic_only`; both `feff.inp` hashes are recorded. Historical example outputs are ignored and are not required by this standard.

