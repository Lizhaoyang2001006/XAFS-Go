# Data and Structure-Library Provenance

This is the operational map for every top-level data area. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for licence terms and [CITATIONS.md](../CITATIONS.md) for references.

## Directory map

| Path | Origin | Present in Git? | Redistribution status |
|---|---|---|---|
| `data/bmm_standards/` | NIST BMM XAS reference collection, DOI 10.18434/mds2-4032 | Yes: 359 `.xdi` files + upstream `README.md` and `LICENSE` | NIST public-data terms in the shipped `LICENSE`; cite NIST dataset. |
| `data/tutorial_data/` | Minimal Athena/Demeter regression fixtures (`01_Fe_foil/`, `02_Fe_standards/`) | Yes: spectra, `.prj`, `Fe_foil_hands_on_guide.md`, `PROVENANCE.md` (`ex/` excluded in v2.1.0) | Upstream package licence; regression/demo fixtures only. |
| `data/cif_raw/` | 18 raw COD CIF downloads used by the motif builder | Yes | COD headers state public domain by contributors. |
| `_structure_lib/_phase_pack/COD/` | 44 deposited COD CIFs with per-entry metadata and SHA-256 | Yes: `manifest.json`, paired `.cif` and `.meta.json` | COD public-domain deposit; cite COD and original papers. |
| `_structure_lib/<Element>/` | 43 project-generated motif JSONs plus derived `_cif` files | Yes | Project-authored additions CC BY 4.0; some motifs derive from COD or literature parameters. |
| `data/s02_calibration/` | Project-generated T5 calibration outputs, motifs, index, and reports | Yes | Derived artefacts only; raw IIT-Lytle spectra excluded, source filenames/hashes disclosed. |
| `data/real_cn_validation.json` | Derived retrospective holdout results from NIST BMM spectra | Yes | Derived validation summary only; no raw user sample spectra. |
| `data/xafs_validation_baseline.json` | Derived baseline metrics from three `Fe_lepidocrocite` tutorial scans | Yes | Derived summary only; underlying scans are in `data/tutorial_data/`. |
| `_standards_lib/`, `data/standards_raw/`, `data/downloaded_standards/`, `data/user_standards/`, `data/experimental_raw/`, `data/raw/` | Local downloads or user spectra | No (ignored) | Do not include in Zenodo archive without a separate rights review. |

## NIST BMM spectra

The directory retains upstream `README.md`, `LICENSE`, and per-file XDI headers. Its README declares version 1.0.0 and gives DOI `10.18434/mds2-4032`; DataCite metadata on 2026-12-23 reported version 1.0.1. The repository contains 359 `.xdi` spectra, not 361; the other two files are `README.md` and `LICENSE`. Use these spectra only for software regression, demonstration, and self-tests.

## Athena/Demeter tutorial fixtures

The original directory name and the Fe-foil guide filename were translated to English when preparing the repository for an English release. The experimental files and upstream READMEs were not rewritten. `data/tutorial_data/01_Fe_foil/Fe_foil_hands_on_guide.md` is project-authored tutorial text; the accompanying `fe.*` spectra and `.prj` files are upstream tutorial fixtures.

The `Fe_lepidocrocite` scans are used by tests and software demos. They are not user beamtime data and do not establish beamline-specific S0^2 calibration. The larger 24 MB `ex/` directory (including HgDNA, PDFs, and images) was removed from the v2.1.0 release archive.

## Calibration data sources

`data/s02_calibration/` mixes two origins. The source field in each `calibration.json` and the table in `source_pool/index.json` should be read together; several `standard` strings use the local `_standards_lib/` path as a working path, while the notes and replacement records identify the actual IIT-Lytle raw filename.

| Absorber | Primary spectrum source | Raw spectrum in Git? | Committed derived/motif material |
|---|---|---|---|
| Cr | `data/bmm_standards/Data/Cr/Cr-K-Cr2O3.xdi` (NIST BMM) | Yes | `Cr/calibration.json`, motif `cr2o3_corundum` |
| Mn | `data/bmm_standards/Data/Mn/Mn-Pyrolucite.xdi` (NIST BMM) | Yes | `Mn/calibration.json`, motif `mno2_rutile` |
| Zn | `data/bmm_standards/Data/Zn/Zn-Zincite.xdi` (NIST BMM) | Yes | `Zn/calibration.json`, motif `zno_wurtzite` |
| Mo | `data/bmm_standards/Data/Mo/Mo-K-MolybdenumFoil.xdi` (NIST BMM) | Yes | `Mo/calibration.json`, motifs `mo_bcc`, `moo2_rutile`, `moo4_tetra`, `mos2_2h` |
| Ru | `data/bmm_standards/Data/Ru/Ru-K-RuO2.xdi` (NIST BMM); xmu sign negated into `Ru/corrected_standard.dat` | Yes, original and modified derivative | `Ru/calibration.json`, `Ru/corrected_standard.dat`, motif `ruo2_rutile` |
| Au | `data/bmm_standards/Data/Au/Au-L3-GoldFoil.xdi` (NIST BMM) | Yes | `Au/calibration.json` |
| Rh | IIT-Lytle RAW `Rh/rhfoil.003` | No | `Rh/calibration.json`; motif `rh_fcc_cod_9008482` |
| Pd | IIT-Lytle RAW `Pd/pdfl.404` | No | `Pd/calibration.json`; motif `pd_fcc_cod_9008478` |
| Ag | IIT-Lytle local standard `_standards_lib/Ag/Ag_metal_foil.dat` | No | `Ag/calibration.json`; motif `ag_fcc_cod_9008459` |
| Ir | IIT-Lytle RAW `Ir/irfoil.146` | No | `Ir/calibration.json`; motif `ir_fcc_cod_9008470` |
| Ce | IIT-Lytle RAW `Ce/ceo2.004`, truncated before Ce L2; failed BMM attempts retained in audit records | No | `Ce/calibration.json`; motif `ceo2_fluorite_cod_1562989` |
| U | IIT-Lytle RAW `U/uo2.379` plus COD 9009049 calibration-only `uo2_fluorite` motif | No | `U/calibration.json`; motif `uo2_fluorite` |

The raw IIT-Lytle database is at `http://ixs.iit.edu/data/Farrel_Lytle_data/`. Its directory pages and `AAAREADME` do not state an explicit redistribution licence. `Ru/corrected_standard.dat` is a BMM derivative; its header records the transformation (`negate_xmu`) and source path, consistent with the NIST request that modified data carry a change notice.

The calibration JSONs, reports, indexes, and calibration-only motif JSONs are project-generated artefacts. They are provided for software self-testing and gate verification, not as experimental certificates for a user's beamline or sample.

## Crystallography Open Database inventory

- `data/cif_raw/` contains 18 COD CIF files downloaded by the build tooling. Their headers and deposit metadata are preserved.
- `_structure_lib/_phase_pack/COD/` contains 44 COD entries. Each directory uses the COD ID and contains a SHA-256-named `.cif` plus `.meta.json`; `manifest.json` is the index.
- `_structure_lib/*/_cif/` contains derived structure representations generated from motif JSON; files with `_cod_` in their name point back to a COD-derived motif but should not be mistaken for the raw deposited CIF.
- The full ID list and embedded primary citations are in [docs/COD_ENTRIES.md](../docs/COD_ENTRIES.md).

## Built-in motif library ownership

`_structure_lib/provenance_report.json` reports 43 motifs: 32 `generated_only`, 2 `source_ref_only`, and 9 `constructed`. Of these, 17 are produced by `tools/cif_crawler.py` from COD raw data. The remaining entries are project-authored prototypes/clusters, including one manually marked COD reference (`goethite`), one reconstructed CIF-based entry (`lepidocrocite`), and 24 manual/composite/constructed entries.

| Element | Motif ID | Source type | Provenance status | Model level | Source reference / construction basis |
|---|---|---|---|---|---|
| Ag | `ag_fcc_cod_9008459` | `cif_crawler` | `generated_only` | prototype | COD:9008459 (through `data/cif_raw/Ag_COD_9008459.cif`) |
| Au | `au_fcc` | `manual` | `generated_only` | prototype | a = 4.0782 A, Fm-3m (#225), room-temperature Au foil |
| Ce | `ce_fcc_cod_9010987` | `cif_crawler` | `generated_only` | prototype | COD:9010987 |
| Ce | `ceo2_fluorite_cod_1562989` | `cif_crawler` | `generated_only` | prototype | COD:1562989 |
| Co | `co3o4_mixed` | `manual` | `constructed` | cluster | Co3O4 spinel 8a:16d = 1:2 site weighting (8a = COD 9005888; 16d = `co3o4_oct`) |
| Co | `co3o4_oct` | `manual` | `generated_only` | prototype | Fd-3m:2 (#227 origin 2), a = 8.084 A |
| Co | `co3o4_spinel_cod_9005888` | `cif_crawler` | `generated_only` | prototype | COD:9005888 |
| Co | `co_hcp` | `manual` | `generated_only` | prototype | alpha-Co (hcp), a = 2.507 A, c = 4.070 A, P6_3/mmc, Co@2c |
| Co | `con4_planar` | `constructed` | `constructed` | cluster | Planar Co-N4, M-N = 1.96 A; carbon shell at 2.88 A; constructed geometry, DFT-refinable |
| Co | `coo_rocksalt_cod_1533087` | `cif_crawler` | `generated_only` | prototype | COD:1533087 |
| Cr | `cr_bcc` | `manual` | `generated_only` | prototype | a = 2.8846 A, Im-3m (#229), room-temperature Cr foil |
| Cu | `cu2o_cuprite_cod_1010941` | `cif_crawler` | `generated_only` | prototype | COD:1010941 |
| Cu | `cu_fcc` | `manual` | `generated_only` | prototype | fcc Cu, a = 3.615 A, Fm-3m, Cu@4a |
| Cu | `cun4_planar` | `constructed` | `constructed` | cluster | Planar Cu-N4, M-N = 1.95 A; carbon shell at 2.88 A; constructed geometry, DFT-refinable |
| Cu | `cuo_tenorite_cod_1011148` | `cif_crawler` | `generated_only` | prototype | COD:1011148 |
| Fe | `fe2_mu_oxo` | `constructed` | `constructed` | cluster | Fe-O 1.77 A / angle 139 degrees, typical literature values for a dinuclear mu-oxo motif |
| Fe | `fe2n6_dual` | `constructed` | `constructed` | cluster | Fe-Fe approximately 2.45 A direct bond; approximate N arrangement requiring DFT refinement |
| Fe | `fe2o3_hematite_cod_1011240` | `cif_crawler` | `generated_only` | prototype | COD:1011240 |
| Fe | `fe3o4_magnetite_cod_1010369` | `cif_crawler` | `generated_only` | prototype | COD:1010369 |
| Fe | `fe_bcc` | `manual` | `generated_only` | prototype | a = 2.8664 A, Im-3m (#229) |
| Fe | `fen4_planar` | `constructed` | `constructed` | cluster | Typical Fe-N approximately 1.93 A for FePc/DFT motifs; replace with DFT-refined geometry when available |
| Fe | `goethite` | `cod` | `source_ref_only` | prototype | Yang et al., Acta Crystallographica E 62 (2006) i250, DOI 10.1107/S1600536806047258; Pnma, a = 4.5979, b = 9.9510, c = 3.0178 A |
| Fe | `hematite` | `manual` | `generated_only` | prototype | R-3c (#167), a = 5.0356 A, c = 13.7489 A |
| Fe | `lepidocrocite` | `cif` | `source_ref_only` | prototype | Reconstructed `lepidocrocite.cif`; primary reference Zhukhlistov (2001), DOI 10.1134/1.1405857 (legacy header note `"Guo & Barnard, PCCP 14 (2012) 3306"` unverified); metadata uses COD:9002763 as a reference hint only |
| Fe | `magnetite_mixed` | `composite` | `constructed` | cluster | 8a (1/3) + 16d (2/3) combined sites; weights follow site occupancy and stoichiometry |
| Fe | `magnetite_oct` | `manual` | `generated_only` | prototype | Fd-3m (#227) origin 2, a = 8.396 A |
| Fe | `magnetite_tet` | `manual` | `generated_only` | prototype | Fd-3m (#227) origin 2, a = 8.396 A |
| Fe | `wustite` | `manual` | `generated_only` | prototype | FeO rock salt, Fm-3m (#225), a = 4.310 A |
| Ir | `ir_fcc_cod_9008470` | `cif_crawler` | `generated_only` | prototype | COD:9008470 |
| Mn | `mn_alpha_mn_cod_9008589` | `cif_crawler` | `generated_only` | prototype | COD:9008589 |
| Mo | `mo_bcc` | `manual` | `generated_only` | prototype | a = 3.1470 A, Im-3m (#229), room-temperature Mo foil |
| Ni | `ni_fcc` | `manual` | `generated_only` | prototype | fcc Ni, a = 3.524 A, Fm-3m, Ni@4a |
| Ni | `nin4_planar` | `constructed` | `constructed` | cluster | Planar Ni-N4, M-N = 1.92 A; carbon shell at 2.85 A; constructed geometry, DFT-refinable |
| Ni | `nio_bunsenite_cod_1010093` | `cif_crawler` | `generated_only` | prototype | COD:1010093 |
| Ni | `nioh2_theophrastite_cod_1548811` | `cif_crawler` | `generated_only` | prototype | COD:1548811 |
| Pd | `pd_fcc_cod_9008478` | `cif_crawler` | `generated_only` | prototype | COD:9008478 |
| Pt | `pt_fcc` | `manual` | `generated_only` | prototype | a = 3.9231 A, Fm-3m (#225), room-temperature Pt foil |
| Pt | `ptcl4_square` | `constructed` | `constructed` | cluster | Square-planar [PtCl4]2-, Pt-Cl approximately 2.31 A; second-shell Cl approximately 3.45 A corresponds to nearest interchain neighbours in alpha-PtCl2; matched to `Pt-L3-PlatinumChloride.xdi` |
| Pt | `pto2_beta` | `manual` | `generated_only` | prototype | P-3m1 (#164), a = 3.100 A, c = 4.161 A |
| Rh | `rh_fcc_cod_9008482` | `cif_crawler` | `generated_only` | prototype | COD:9008482 |
| Ru | `ru_hcp_cod_9008513` | `cif_crawler` | `generated_only` | prototype | COD:9008513 |
| U | `u_alpha_u_cod_1527120` | `cif_crawler` | `generated_only` | prototype | COD:1527120 |
| Zn | `zn_hcp` | `manual` | `generated_only` | prototype | a = 2.6649 A, c = 4.9468 A, P63/mmc (#194), room-temperature Zn |

The manual and constructed entries are project-authored models from standard lattice constants or typical local geometries. They are useful for software self-tests and screening, but are not formal crystallographic source CIFs for quantitative CN claims. Only a matching source CIF with verified SHA-256 and the proper provenance status may be used as `verified_source_cif`.
