# S0^2 Reference-Spectrum Source Pool

Date: 2026-11-09  
Scope: the five elements that originally failed T5: **Rh, Pd, Ir, Ce, U**  
Index: `data/s02_calibration/source_pool/index.json` (schema 2)  
Build/check: `python tools/build_source_pool.py [--check]`

## 1. Status

The five replacement sources are resolved: 5/5 `pool_state="resolved"`, `usable_for_s02=true`, and the T5 index passes 12/12. The index keeps schema-v1 quarantine history:

- `resolved_by`: new source path/hash, motif, window parameters, and gate result;
- `quarantined_legacy_source`: old source/hash, points, energy range, failed gates, and original error;
- `current_source` and `resolved_by.standard` refer to the active record.

Boundaries remain unchanged: the static absorber table still has only Fe/Co/Ni/Cu/Pt calibrated; the other 12 elements are `s02=None, calibrated=False`. T5 outputs are stored only under `data/s02_calibration/`; runtime use requires explicit `--s02` or `--s02-from-t5` for documented self-tests. Pool sources do not enter production `_structure_lib`. Raw IIT-Lytle files are not committed; the index reconstructs audit values from committed `calibration.json` and fixed observations without local raw spectra.

## 2. Frozen gates

These values come from module constants in `calibrate_s02.py` and remain frozen:

| Gate | Rule |
|---|---|
| S0^2 range | [0.4, 1.15] |
| S0^2 uncertainty | < 0.06 |
| R-factor | <= 0.12 |
| Delta E0 | abs(Delta E0) < 10 eV |
| Robustness windows | `WINDOW_FRACS=(0.12, 0.18, 0.26)`; all three must be interior |
| Cross-window spread | <= 0.05 |
| sigma^2 | Not at a bound; optimization lower bound 1e-4 A^2 and <=5e-4 A^2 counts as at-bound |
| Degrees of freedom | `n_variables < N_idp` in every window |
| Forbidden | Changing gates, hand-tuning windows, or auto-selecting Top-1 |

## 3. Resolved sources

| Element | Replacement source | Edge | Points | Energy range (eV) | S0^2 | err | Rf | Delta E0 (eV) | spread | plateau |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Rh | `IIT-Lytle RAW/Rh/rhfoil.003` | K | 514 | 22694-24807 | 0.7022 | 0.0191 | 0.0041 | -0.71 | 0.0037 | 0.8590 |
| Pd | `IIT-Lytle RAW/Pd/pdfl.404` | K | 520 | 24156-26353 | 0.6559 | 0.0141 | 0.0035 | +1.14 | 0.0133 | 0.8138 |
| Ir | `IIT-Lytle RAW/Ir/irfoil.146` | L3 | 645 | 11015-12820 | 0.4752 | 0.0149 | 0.0043 | +9.30 | 0.0068 | 0.8604 |
| Ce | `IIT-Lytle RAW/Ce/ceo2.004` (truncated before Ce L2) | L3 | 327 | 5523-6158 | 0.6279 | 0.0268 | 0.0223 | +5.94 | 0.0096 | 1.0645 |
| U | `IIT-Lytle RAW/U/uo2.379` + calibration-only COD 9009049 `uo2_fluorite` motif | L3 | 381 | 16966-18170 | 0.7800 | 0.0229 | 0.0137 | +2.86 | 0.0024 | 0.8608 |

Notes:

- Rh uses half-height E0 and strict normalization.
- Pd is an NSLS X11 transmission spectrum with column offsets I0=5172 and I1=5557; `strict=False` records plateau 0.8138 and all five fit gates pass.
- Ir is a step scan; the parser uses `-ln(I0/I1)` to recover an edge that rises after absorption. `kmin=3.0` only avoids the L3 near-edge white-line resonance.
- Ce is truncated to <=6160 eV before Ce L2 at 6164 eV. Two failed BMM spectra remain in `calibration.json.attempts`: `Ce-L3-CeO2.xdi` (`gated_out`) and `Ce-L3-CeriumDioxide.xdi` (plateau 2.271, normalization artefact).
- U uses the calibration-only `uo2_fluorite` motif under `data/s02_calibration/motifs/`; it is not added to production `_structure_lib`.

## 4. Quarantined legacy evidence

| Element | Old source | Old SHA-256 prefix | Failure | Old k_max estimate |
|---|---|---|---|---:|
| Rh | `_standards_lib/Rh/Rh_metal_foil.dat` (`r/rhfoil.a03`) | `074792a1b5de` | No valid WT grid | 5.67 A^-1 |
| Pd | `_standards_lib/Pd/Pd_metal_foil.dat` (`p/pdfoil.a71`) | `9f07525aaa52` | No valid WT grid | 5.68 A^-1 |
| Ir | `_standards_lib/Ir/Ir_metal_foil.dat` (`i/irfoie.a46`) | `959da06b723b` | No valid WT grid | 5.66 A^-1 |
| Ce | `data/bmm_standards/Data/Ce/Ce-L3-CeO2.xdi` | `1f679ebd0fb3` | Delta E0 and sigma^2 at bounds | 10.58 A^-1 |
| U | `_standards_lib/U/U_metal_foil.dat` (`U/umetal.351`) | `5b31461e25fe` | Alpha-U first-shell model unstable | 20.47 A^-1 |

Full hashes, points, energy ranges, `gate_failures`, and errors remain in each `quarantined_legacy_source` record. Quarantine is logical, not deletion.

## 5. Workflow and replacement acceptance

`quarantined` records the source and failed evidence; `candidate` admits a new spectrum without producing S0^2; failed candidates return to quarantine; passing candidates become `resolved` with `calibration.json` and `index.json`. Every change must pass `tools/build_source_pool.py --check`. Pool spectra never enter production `_structure_lib`; runtime reads only committed calibration records through `--s02-from-t5`.

A candidate must provide: experimental source with beamline/literature/DOI (no DFT/simulated spectra); explicit redistribution licence (otherwise local only); source SHA-256, energy range, points, E0, and edge; EXAFS k_max >=10 A^-1, preferably >=12 A^-1, with enough N_idp in all windows; spectrum/motif phase consistency; plateau 0.85-1.15 (or documented loose mode that still passes all five fit gates) and clean pre-edge; all gates unchanged; retention of failed attempts and history.

## 6. Invariants and forbidden actions

- Static absorber table: Fe/Co/Ni/Cu/Pt calibrated; 12 elements remain `s02=None, calibrated=False`.
- T5 results stay in `data/s02_calibration/`; runtime requires explicit `--s02` or `--s02-from-t5`.
- Never relax `S02_PASS`, `S02_ERR_MAX`, `RF_MAX`, `E0_MAX`, or `WINDOW_SPREAD_MAX`; never hand-trim windows or auto-select Top-1; never mark a quarantined source resolved.
- A failed `--check` means the index, calibration artefacts, or gate constants disagree; fix before continuing.

## 7. Related files

`data/s02_calibration/index.json` is the 12-element self-test index. Per-element `calibration.json` files contain attempts and resolved records. `scripts/calibrate_t5.py` contains five-element replacement cases; crawler/calibration code and calibration-only motifs are under `scripts/`, `src/xafs/core/`, and `data/s02_calibration/motifs/`. Provenance and licence boundaries are in [PROVENANCE.md](../PROVENANCE.md), [data/PROVENANCE.md](../../PROVENANCE.md), and [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md).

