# XAFS-Go Data, Documentation, and Third-Party Content Licences

Version: 1.1 (2026-12-23)

This file states the licence boundary for material distributed with XAFS-Go. The full code licence is in [LICENSE](./LICENSE). Detailed per-source findings, software licences, and release cautions are in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md); citations are collected in [CITATIONS.md](./CITATIONS.md).

## 1. Project-original content

- **Source code and scripts** under `src/`, `scripts/`, `tools/`, `_structure_lib/build_seed.py`, the root entry-point scripts, and project-original tests are licensed under the MIT License.
- **Project-original documentation, diagrams, generated figures, and tables** are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) unless a file says otherwise.
- **Author-owned experimental and derived data** are released under CC BY 4.0 only where the author has explicitly included them in a public package. Suggested attribution: Zhaoyang Li (Lizhaoyang2001006), https://github.com/Lizhaoyang2001006/XAFS-Go, with the version, tag, or DOI.
- Project-generated motif/prototype annotations are project contributions to the extent copyright is held by the contributors. Upstream data incorporated into or referenced by a motif remain under their original status.
- Figures redrawn from paper data in external software such as Origin may be released with the paper's data package under CC BY 4.0 when the authors control those data; journal, collaborator, or beamline terms take precedence where applicable.

## 2. Third-party data, fixtures, and excluded local material

The following are not relicensed by XAFS-Go. Rights remain with the original providers, and the specific notices and citations must be retained.

| Path or category | Content and source | Repository handling | Use boundary |
|---|---|---|---|
| `data/bmm_standards/` | 359 NIST BMM XDI reference spectra plus upstream `README.md` and `LICENSE`; NIST BMM / NSLS-II, DOI 10.18434/mds2-4032 | Retained as regression/self-test fixtures with original headers, courtesy acknowledgements, and licence | NIST public-data terms; software testing only, not a user's beamline calibration |
| `data/tutorial_data/` | Minimal Athena/Demeter regression fixtures (`01_Fe_foil/`, `02_Fe_standards/`) associated with Bruce Ravel and contributors | Retained with upstream notes unchanged; 24 MB `ex/` collection (including HgDNA, PDFs, images) excluded from v2.1.0 | Upstream Demeter package licence and original-data rights; regression/demo fixtures only |
| `data/cif_raw/`, `_structure_lib/_phase_pack/` | 44 deposited Crystallography Open Database (COD) crystal structures, identified by COD ID and SHA-256 | Raw headers and metadata retained for structure identification and phase work | COD CIF headers state public domain by contributors; cite COD and the original papers; XAFS-Go does not relicense them |
| `_structure_lib/<Element>/` motifs and derived `_cif` files | Project-generated prototypes, clusters, and COD-derived motif representations | Shipped for identification, diagnostics, and documented tests | Only properly verified source CIFs may support formal CN; see [data/PROVENANCE.md](./data/PROVENANCE.md) |
| `lepidocrocite.cif` | Project-reconstructed structure derived from literature parameters; primary experimental reference is Zhukhlistov (2001), DOI `10.1134/1.1405857` | Shipped as project-derived data | CC BY 4.0 for project contributions; legacy header note `"Guo & Barnard, PCCP 14 (2012) 3306"` is unverified (see [CITATIONS.md](./CITATIONS.md)) |
| `data/s02_calibration/` | Project-generated T5 S0^2 self-test artefacts derived from NIST BMM and IIT-Lytle spectra plus project-built motifs | JSON, indexes, reports, motifs, and BMM-derived `Ru/corrected_standard.dat` retained; raw IIT-Lytle spectra excluded | Software/gate verification only; not experimental calibration certificates; provenance and SHA-256 disclosed in `data/s02_calibration/PROVENANCE.md` |
| `data/real_cn_validation.json`, `data/xafs_validation_baseline.json` | Project-generated validation summaries derived from NIST BMM and tutorial spectra | Derived results and hashes retained | Software validation only; upstream terms continue to apply to source spectra |
| `_standards_lib/`, `data/standards_raw/`, `data/downloaded_standards/`, `data/user_standards/`, `data/experimental_raw/`, `data/raw/` | Local downloaded raw standards (for example IIT-Lytle) or user experimental spectra | Excluded by `.gitignore`; not in Git or the public archive | Keep local unless explicit redistribution permission exists; record source URL/DOI and SHA-256 for local audit |
| FEFF, FDMNES, ORCA, CP2K, and other third-party software binaries, licence files, manuals, and temporary caches | External software | Not included in the repository or public data package | Follow each program's own licence and citation requirements; see [docs/FDMNES.md](./docs/FDMNES.md) |

## 3. Real experimental data and calibration statements

- Real experimental spectra supplied by users (for example measured metal foils, supported catalyst fluorescence spectra, or beamline project files) are not placed in the repository. Before formal archiving, the author decides whether each dataset is public, restricted, or available on reasonable request.
- `data/bmm_standards/`, `data/tutorial_data/`, and `data/s02_calibration/` are self-test or test-fixture material. They do not support conclusions about a user's real experimental sample and are not a substitute for calibrating on that sample's beamline and measurement conditions.
- For a real sample, S0^2 must be recalibrated from a standard foil measured on the same beamline under comparable conditions with a fixed known coordination number. Preserve the raw spectrum, processing command, and SHA-256. Do not directly apply the T5 self-test table to a real sample.
- When real-sample results are cited in a paper or data package, retain both the qualification status and refusal reasons. Diagnostic values, L1 partial results, and rejected fits must not be presented as formal coordination-number conclusions.

## 4. Archive preparation

Before depositing on Zenodo, follow the checklist in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md#8-pre-zenodo-release-checklist). A Zenodo DOI does not yet exist for this version at audit time.
