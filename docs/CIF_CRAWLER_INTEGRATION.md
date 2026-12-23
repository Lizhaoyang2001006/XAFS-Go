# CIF Crawler and Phase-Pack Integration

This document describes the build-time tools that collect crystallographic structures and standard spectra. They are not part of the runtime S1-S7 pipeline.

## Asset boundary

| Tool / module | Build-time or runtime role | Outputs | Required at sample runtime? |
|---|---|---|---|
| `scripts/cif_crawler.py` | Historical/general crawler for COD motifs and IIT-Lytle standard spectra | `data/cif_raw/`, `data/standards_raw/` (ignored), `data/cif_crawler_index.json`, `_structure_lib/<Element>/*.json`, local `_standards_lib/` (ignored) | No |
| `tools/cif_crawler.py` | Fixed-ID COD importer and phase-pack verifier | `_structure_lib/_phase_pack/`, `phase_index.json`, `phase_coverage.json` | No |
| `tools/build_phase_index.py` | Rebuilds phase index and coverage from the offline pack | `_structure_lib/phase_index.json`, `phase_coverage.json` | No |
| `tools/backfill_motif_provenance.py` | Classifies motif provenance and writes coverage reports | `provenance_report.json`, `motif_coverage.json` | No |
| `structure_lib.load_library()` / `phase_pack.py` | Runtime loader for the static library and offline pack | In-memory motif/model objects | Yes |

Runtime code does not import the crawler and does not use `data/cif_crawler_index.json` as a geometry source. Formal geometry comes only from the offline phase pack (SHA-256 verified CIF), an explicit user CIF, or a diagnostic motif that is not automatically promoted to a formal source.

## Current inventory

- `_structure_lib/_phase_pack/COD/`: 44 COD entries with paired SHA-256-named `.cif` and `.meta.json` files plus `manifest.json`. The entries cover the elements and common phases declared in `phase_coverage.json`.
- `data/cif_raw/`: 18 raw COD CIF downloads retained as build inputs. Files are identified by COD ID and source URL.
- `_structure_lib/<Element>/`: 43 motif JSONs. Seventeen are marked `cif_crawler/generated_only`; the rest are project-authored, manually referenced, or constructed. See [data/PROVENANCE.md](../data/PROVENANCE.md).
- `data/s02_calibration/`: committed JSON/report artefacts plus calibration motifs. Raw IIT-Lytle spectra under `_standards_lib/` and `data/standards_raw/` are ignored and not committed.

## Formal phase gate

The phase resolver enforces:

1. a stable COD/phase identifier;
2. an existing local CIF whose SHA-256 matches the manifest or request;
3. gemmi-readable unit cell and atomic sites;
4. expected space-group number and absorber-site validity;
5. explicit occupancy/absorber-site handling for multi-site structures;
6. `model_level` in the verified CIF levels and `provenance_status=verified_source_cif`.

When several absorber sites exist (for example Mn3O4 or U3O8), `--absorber-site` or a phase-pack site must be explicit. `--absorber-site all` performs per-site conditional CN and emits an `ALL_WEIGHTED` summary only when every site passes. No automatic first-site choice is used for formal CN.

## T5 calibration artifacts and licence boundary

The calibration records in `data/s02_calibration/` were generated from:

- NIST BMM spectra committed in `data/bmm_standards/` for Cr, Mn, Zn, Mo, Ru, and Au;
- IIT-Lytle Farrel Lytle Memorial Database spectra for Rh, Pd, Ag, Ir, Ce, and U, whose raw downloads are not committed because the public directory does not state an explicit redistribution licence.

The committed JSON files retain source path, SHA-256, gate outcomes, failed attempts, and resolution notes. They are software self-test artifacts, not experimental calibration certificates. Raw IIT-Lytle spectra are omitted from the release archive, and derived JSON provenance/SHA-256 hashes are disclosed for software self-testing only; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Build workflow

```bash
# Rebuild offline indices/reports from already committed pack data
python tools/build_phase_index.py
python tools/backfill_motif_provenance.py

# Build-time online fetching, only when network access and source terms allow it
python tools/cif_crawler.py --help
python scripts/cif_crawler.py --help
```

Generated caches are excluded from Git. Review source terms before downloading or redistributing raw spectra. The CIF raw inventory, COD citations, and motif classifications are maintained in [docs/COD_ENTRIES.md](./COD_ENTRIES.md) and [data/PROVENANCE.md](../data/PROVENANCE.md).

