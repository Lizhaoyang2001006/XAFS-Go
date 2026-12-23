# -*- coding: utf-8 -*-
"""import_phase_pack.py - import local real CIFs into the phase pack (P1a).

Usage::

    python tools/import_phase_pack.py --src D:\\cifs\\seed \\
        --pack _structure_lib/_phase_pack --source COD --tags metal

- reads local files only and never downloads; ``--offline`` is an explicit declaration;
- imports one entry per ``*.cif``; optional ``<stem>.meta.json`` is read alongside it;
- ``--id`` / ``--meta`` apply only to single-file import;
- a different sha256 for the same ``(source, id)`` requires ``--replace``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import xafs  # noqa: E402,F401

import phase_pack                       # noqa: E402


def _gather(src: Path) -> list[Path]:
    if src.is_dir():
        return sorted(p for p in src.glob("*.cif") if p.is_file())
    if src.is_file():
        return [src]
    raise SystemExit(f"Source path does not exist: {src}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True,
                        help="Single CIF or directory containing *.cif")
    parser.add_argument("--pack", default=str(phase_pack.PACK_ROOT),
                        help="Phase-pack root directory")
    parser.add_argument("--source", default=None,
                        help="Source label (COD / AMCSD / user); metadata takes precedence")
    parser.add_argument("--id", default=None, help="Entry ID for single-file import")
    parser.add_argument("--meta", default=None,
                        help="meta.json path for single-file import")
    parser.add_argument("--model-level", default=None,
                        choices=phase_pack.VERIFIED_LEVELS)
    parser.add_argument("--tags", nargs="*", default=None,
                        help="Override/add tags, for example metal oxide")
    parser.add_argument("--notes", default=None)
    parser.add_argument("--replace", action="store_true",
                        help="Explicitly replace an existing file when sha256 differs for the same ID")
    parser.add_argument("--offline", action="store_true",
                        help="Declare offline mode; this script never uses the network")
    args = parser.parse_args(argv)

    src = Path(args.src)
    files = _gather(src)
    if not files:
        print(f"No CIF found: {src}", file=sys.stderr)
        return 2
    if len(files) > 1 and (args.id or args.meta):
        print("--id/--meta are valid only for single-file import", file=sys.stderr)
        return 2

    pack_root = Path(args.pack)
    meta = None
    if args.meta:
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))

    imported = 0
    for path in files:
        try:
            entry = phase_pack.import_cif(
                path, pack_root,
                source=args.source,
                id=args.id,
                meta=meta,
                model_level=args.model_level,
                tags=args.tags,
                notes=args.notes,
                replace=args.replace,
            )
        except phase_pack.PhasePackError as exc:
            print(f"[reject] {path.name}: {exc}", file=sys.stderr)
            return 1
        imported += 1
        print(f"[ok] {entry['source']}:{entry['id']} "
              f"sha256={entry['cif_sha256']} "
              f"elements={','.join(entry['absorber_elements'])} "
              f"sites={','.join(entry['absorber_sites'])}")

    manifest = phase_pack.load_manifest(pack_root)
    print(f"imported={imported} manifest_entries={len(manifest['entries'])}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
