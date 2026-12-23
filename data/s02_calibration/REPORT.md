# T5 S0^2 Calibration Report (Self-Test Artefacts)

> **Use statement:** this directory contains software self-test and gate-verification artefacts, not experimental calibration certificates. Bundled or downloaded reference spectra do not represent a user's beamline conditions. Do not use these S0^2 values for quantitative CN of real samples or as paper calibration. Real samples require a standard foil measured on the same beamline under comparable conditions with known N fixed, plus retained raw spectra and SHA-256. Raw locally downloaded standards with unclear licence are ignored and not redistributed.

- Generated: 2026-11-09T17:27:37
- Static table: `absorber.py` unchanged (12 elements remain `s02=None`).
- Runtime use: `run_xafs.py --s02 <value>` or `--s02-from-t5` for documented self-tests only.
- Protocol: larch normalization plus production-equivalent fit (fixed N; S0^2, Delta R, sigma^2, Delta E0; kw=2; three-window robustness).

Passed: 12/12. Failed: 0.

| Element | Status | S0^2 | err | Rf | spread | motif | Standard | Failure reason |
|---|---|---:|---:|---:|---:|---|---|---|
| Cr | calibrated | 0.6482 | 0.0198 | 0.0074 | 0.0053 | cr2o3_corundum | data/bmm_standards/Data/Cr/Cr-K-Cr2O3.xdi | - |
| Mn | calibrated | 0.4311 | 0.0313 | 0.0402 | 0.0213 | mno2_rutile | data/bmm_standards/Data/Mn/Mn-Pyrolucite.xdi | - |
| Zn | calibrated | 0.6071 | 0.0213 | 0.0090 | 0.0070 | zno_wurtzite | data/bmm_standards/Data/Zn/Zn-Zincite.xdi | - |
| Mo | calibrated | 0.8322 | 0.0334 | 0.0040 | 0.0017 | mo_bcc | data/bmm_standards/Data/Mo/Mo-K-MolybdenumFoil.xdi | - |
| Ru | calibrated | 0.7002 | 0.0275 | 0.0154 | 0.0123 | ruo2_rutile | data/bmm_standards/Data/Ru/Ru-K-RuO2.xdi (sign-corrected copy) | - |
| Rh | calibrated | 0.7022 | 0.0191 | 0.0041 | 0.0037 | rh_fcc_cod_9008482 | local IIT-Lytle RAW/Rh/rhfoil.003; working path `_standards_lib/Rh/Rh_metal_foil.dat` | - |
| Pd | calibrated | 0.6559 | 0.0141 | 0.0035 | 0.0133 | pd_fcc_cod_9008478 | local IIT-Lytle RAW/Pd/pdfl.404; working path `_standards_lib/Pd/Pd_metal_foil.dat` | - |
| Ag | calibrated | 0.7513 | 0.0115 | 0.0030 | 0.0141 | ag_fcc_cod_9008459 | local IIT-Lytle `_standards_lib/Ag/Ag_metal_foil.dat` | - |
| Ir | calibrated | 0.4752 | 0.0149 | 0.0043 | 0.0068 | ir_fcc_cod_9008470 | local IIT-Lytle RAW/Ir/irfoil.146; working path `_standards_lib/Ir/Ir_metal_foil.dat` | - |
| Au | calibrated | 0.8602 | 0.0060 | 0.0003 | 0.0073 | au_fcc | data/bmm_standards/Data/Au/Au-L3-GoldFoil.xdi | - |
| Ce | calibrated | 0.6279 | 0.0268 | 0.0223 | 0.0096 | ceo2_fluorite_cod_1562989 | local IIT-Lytle RAW/Ce/ceo2.004; working path `_standards_lib/Ce/Ce_metal_foil.dat` | - |
| U | calibrated | 0.7800 | 0.0229 | 0.0137 | 0.0024 | uo2_fluorite | local IIT-Lytle RAW/U/uo2.379; working path `_standards_lib/U/U_metal_foil.dat` | - |

## Honest boundaries

- `data/bmm_standards/` and `data/tutorial_data/` are software regression/self-test fixtures. They are not a user's beamline calibration and cannot replace calibration on a real sample.
- Failed elements do not produce S0^2; gates are never relaxed and windows are not hand-tuned to obtain a pass. After P5-S02, all 12 calibration entries pass without relaxing thresholds.
- `_standards_lib/` and `data/standards_raw/` contain IIT-Lytle raw standards without an explicit redistribution licence and are **not committed**. Calibration records retain source hashes but cannot be recomputed on a machine lacking those local standards.
- Two failed BMM Ce spectra remain in the attempts chain: `Ce-L3-CeO2.xdi` (sigma^2 at bound, no interior window) and `Ce-L3-CeriumDioxide.xdi` (plateau 2.271, normalization artefact). IIT-Lytle RAW `Ce/ceo2.004`, truncated before Ce L2, passes strict gates.
- Mo passes with the P5-B two-shell bcc model and half-height E0. Historical failed candidates (tetrahedral Na2MoO4, tugarinovite, MoS2) remain in attempts.
- Rh/Pd/Ir/Ce/U pass after P5-S02 replacement with longer IIT-Lytle RAW spectra. Old short-spectrum evidence remains under `source_pool/quarantined_legacy_source`; no gate was relaxed.
- Provenance and public-archive cautions for these mixed sources are documented in [PROVENANCE.md](./PROVENANCE.md) and [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

