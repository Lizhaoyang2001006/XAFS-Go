# Phase Pack Guide

`_structure_lib/_phase_pack/` is an offline, curated pack of real deposited CIFs for formal CN work. It is not a motif library or a mirror of COD/ICSD.

## Purpose

The phase pack makes formal structural provenance offline and reproducible:

- an explicit user CIF (`--phase-cif`) takes highest priority;
- a database identifier such as `COD:1100108` is resolved only from the local verified pack;
- each trusted entry contains the actual CIF, a SHA-256-named filename, and metadata with absorber sites;
- the runtime never performs online database lookups.

## Layout

```text
_structure_lib/_phase_pack/
  manifest.json
  COD/<id>/<sha256>.cif
  COD/<id>/<sha256>.meta.json
  user/<name>/<sha256>.cif        # optional local extension
  user/<name>/<sha256>.meta.json
```

The manifest schema is [phase_pack_manifest.schema.json](./phase_pack_manifest.schema.json). The current pack contains 44 COD entries; the citations and audit cautions are in [COD_ENTRIES.md](./COD_ENTRIES.md).

## Importing and validating entries

```bash
python tools/import_phase_pack.py --src <cif-or-directory> --pack _structure_lib/_phase_pack --source COD --offline
python tools/build_phase_index.py --pack _structure_lib/_phase_pack --out _structure_lib/phase_index.json --coverage _structure_lib/phase_coverage.json
```

Import checks:

- each CIF has matching metadata, or a source and ID are supplied explicitly;
- SHA-256 is computed from the actual bytes;
- gemmi parses cell, symmetry, and atomic sites;
- absorber elements and absorber-site labels exist and agree;
- importing the same `(source, id, sha256)` is idempotent;
- replacing a different hash for the same ID requires explicit `--replace`.

## Coverage and formal-CN boundary

`phase_index.json` indexes the verified entries and `phase_coverage.json` reports covered formulas/elements and missing common phases. At this commit:

- the pack contains 44 COD entries with paired CIF and metadata files;
- `phase_coverage.json` is the current machine-readable source of truth for element/formula coverage;
- motifs under `_structure_lib/<Element>/` are separate diagnostic/prototype structures and are not automatically formal sources;
- multi-site entries such as Mn3O4 and U3O8 require an explicit absorber site; `all` triggers per-site formal-CN assessment.

A formal CN row must resolve to a real CIF, matching SHA-256, valid symmetry/stoichiometry, an explicit absorber site, and an appropriate verified model level. If no such source exists, use `no_cif`/diagnostic results rather than promoting a constructed motif. See [CN_REPORTING_STANDARD.md](./CN_REPORTING_STANDARD.md), [data/PROVENANCE.md](../data/PROVENANCE.md), and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

