# AGENTS.md - Hard Constraints for Automated Agents and Development Review

> **Applies to:** AI agents, automated scripts, and core developers who write, refactor, or review this project.  
> **Core rule:** Physical conservation outranks fit residuals. Degrade honestly on anomalies; never relax a gate to hide failure; never break backward compatibility or the regression baseline.

## 1. Five non-negotiable rules

### Rule 1: The twelve locked element constants must not change

- Location: the static element table in `absorber.py` (exposed through the domain package).
- Locked elements: `Cr, Mn, Zn, Mo, Ru, Rh, Pd, Ag, Ir, Au, Ce, U`.
- Their static entries must remain `s02=None, calibrated=False`. Do not fill empirical defaults or weaken validation. The Fe oxide production value is locked at `0.803`.
- S0^2 precedence is: explicit CLI `--s02` > `--chemical-state` > `--s02-from-t5` > the static `absorber.py` table.

### Rule 2: Gate constants may not be relaxed; failed fits must degrade honestly

Do not relax:

- full-spectrum R-factor trust gate: `R-factor <= 0.08` (hard stop; never widen to 0.10 or above);
- absorption-zero shift gate: `|Delta E0| < 15.0 eV` (optimizer box bound `±15.0 eV`; hitting `>= 15.0 eV` triggers `delta_e0_bad`);
- structure identification: `CONFIDENT_SCORE = 0.16`, `CONFIDENT_MARGIN = 0.03`;
- post-edge normalized plateau: `[0.85, 1.15]`;
- fluorescence self-absorption rule: when concentrated-sample `Delta mu >= 1.0` is not self-absorption-corrected, trigger `cn_gate=True` and disable CN claims (`cn_reliable=False`);
- IFEFFIT `N_idp`-scaled formal-error gates (user-reviewed convention update from oversampled-grid errors):
  - CN formal uncertainty gate (`n_err_bad`): `n_err_nidp <= 0.5 * N` (>= 2-sigma statistical significance) with extreme-divergence cap `n_err_nidp <= 4.0` (replacing the legacy oversampled-grid absolute cap `1.0`);
  - S0^2 calibration formal uncertainty gate: `S02_ERR_MAX = 0.12` under IFEFFIT `N_idp` scaling (equivalent to ~0.022 in the legacy oversampled-grid convention — statistically tighter than the old `0.06` grid cap; committed `data/s02_calibration/` certificates remain frozen).

When a fit exceeds a physical range, mark it unreliable and retreat to the L1 first shell. Never change tolerances or gate constants to obtain a superficial pass.

### Rule 3: Degrees of freedom and independent points (Stern rule)

Check independent points before fitting:

```text
N_idp = 2 * Delta k * Delta R / pi
```

Use the IFEFFIT/larch/Artemis convention without adding 2. Adding 2 inflates independent points, admits overfitting, and breaks the standard-sample regression baseline. Do not add 2 anywhere in `artemis.independent_points` or any fit degrees-of-freedom calculation.

The advisory redundancy target is `N_var <= (2/3) N_idp`. The hard rule remains `N_var < N_idp`. In `select_shell_paths`, higher shells exceeding the budget must be truncated and recorded in `truncated`; do not remove truncation.

### Rule 4: One global Delta E0 across all shells

All paths in a multi-shell fit bind to one global Delta E0 (one independent variable). Do not free independent Delta E0 values per shell; doing so can create spurious coupling between photoelectron momentum and bond length.

### Rule 5: Zero regression and exact CI baseline

Any code change, refactor, or optimization must keep `run_ci.py` and `regression_test.py` green. Standard-sample fits and exported numerical indicators (for example lepidocrocite and Fe foil) must remain bitwise unchanged unless an explicitly reviewed contract change says otherwise. Preserve non-silent-overwrite protection for all output files.

## 2. Module boundaries

| Module | Responsibility | Change boundary |
|---|---|---|
| `run_xafs.py` | CLI parsing, pipeline dispatch, output destination | Add aliases/switches compatibly; do not change existing defaults. |
| `xafs_pipeline.py` | S1-S6 preprocessing orchestration | Keep deterministic data flow and validate every stage matrix for non-empty finite values. |
| `structure_id.py` | S6.5 fingerprint identification | Do not alter 0.16/0.03 thresholds; unexplained significant peaks must force a partial result. |
| `structure_lib.py` | Structure lookup and dynamic catalytic motifs | Isolate dynamic SAC/DAC/alloy caches by hash; do not pollute the static index. |
| `xafs_fit.py` | S7 fitting orchestration and physical diagnostics | Shell merge tolerance remains 0.20 A; weighted fits use Softmax; anomalous parameters must degrade. |
| `artemis.py` | Numerical fitting engine | Keep covariance, Jacobian inversion, and correlations stable; do not casually change damping. |
| `xafs_report.py` | Reports, HTML, fit parameter table | Separate FT apparent peaks from phase-corrected fitted R; preserve the seven-column `_fit_table.csv` baseline. |
| `xafs_plots.py`, `xafs_plot_special.py`, `paper_figures.py` | Structure diagnostics, special figures, summary/paper tables | Dispatch through `--plot {none,structure,full,paper}`; never alter or soften gate conclusions in displayed output. |

## 3. Pre-flight checklist

Before completing a code change or reporting to the user:

- [ ] The twelve locked static entries still have `s02=None`.
- [ ] No R-factor, Delta E0, structure-score, normalization, or self-absorption gate was relaxed.
- [ ] `N_idp` still uses `2 Delta k Delta R / pi` with no +2, and no fit has `N_var >= N_idp`.
- [ ] Failed fits degrade to L1 rather than concealing failure.
- [ ] Multi-shell fits retain one global Delta E0.
- [ ] `python run_ci.py` and `python regression_test.py` pass with no regression.
- [ ] Reports distinguish apparent FT peak positions from phase-corrected R.
- [ ] Real-sample conclusions follow the final eight-step checks in `user_guid.md`: energy scale, high-k noise, WT k-space ordering, boundary truncation, k1-k3 trend, outer-shell F-test at 95%, and gate cards.

## 4. White-box physics and repository layering

### Formula anchors

- Authoritative equations, signs, and units are in [PHYSICS_SPEC.md](./PHYSICS_SPEC.md), `[EQ-01]` through `[EQ-07]`.
- Functions implementing core physics must carry an `[Implements: EQ-XX]` docstring anchor. Variable names, units (eV, inverse angstrom, angstrom, square angstrom, radian), and constants must match the specification.
- After changing fitting, Fourier-transform, or degrees-of-freedom logic, test against [tests/test_analytical_probes.py](./tests/test_analytical_probes.py). Code self-consistency or fit quality alone is not proof of physical correctness.

### One-way dependencies and cache isolation

The layer order is:

1. `src/xafs/domain/`: `xafs_core.py`, `absorber.py`, `xafs_config.py`, `structure_model.py` (contracts and constants);
2. `src/xafs/adapters/`: `athena*.py`, `artemis*.py`, `larch_wt.py` (xraylarch/xraydb/FEFF isolation);
3. `src/xafs/io/`: readers/writers, `cif_gate.py`, phase pack/resolver, provenance helpers;
4. `src/xafs/core/`: pipeline, structure logic, catalytic builder, fitting, LCF, calibration, CN logic;
5. `src/xafs/cli/`: report and plotting entry points called by root `run_xafs.py`.

Lower layers must not import upper orchestration, CLI code, `scripts/`, or `tests/`. Resolve internal paths through `src/xafs/paths.py` (`REPO_ROOT`).

Do not append shadow `*_v2` implementations or zombie overrides. Replace physics logic in place. Keep experimental scripts in `sandbox/` and caches in `_feff_cache/` or `_structure_lib/_dynamic_cache/`; never commit them.

## 5. Execution rules

1. Ask only when an external file or environment variable is genuinely required. For local implementation choices, follow this file and `PHYSICS_SPEC.md`.
2. Make the smallest change that satisfies the task. Do not refactor unrelated code, comments, or imports.
3. After code changes, run the applicable validation and report only observed commands, outputs, and exit codes.
4. If two rounds of fixes do not resolve the same failing check, stop stacking patches and report the blocking stack and failure boundary.

## 6. L0-L3 validation levels

| Level | Focus | Command / scope | When |
|---|---|---|---|
| L0 | Compile and pure numerical invariants | `python -m py_compile` over `src/`, `scripts/`, `tests/` plus L0/L1 probes | After every code change |
| L1 | Focused physics, analytical, plotting, and audit tests | `python -m unittest tests/test_physics_p01_p07.py tests/test_analytical_probes.py tests/test_plots_structure.py tests/test_data_audit.py` | Before every commit |
| L2 | Full contract regression | `python regression_test.py` | Before merging module changes |
| L3 | Full CI and real-standard holdout | `python run_ci.py`, `python scripts/validate_real_cn.py --outdir _real_cn_validation` | Release/tag |

