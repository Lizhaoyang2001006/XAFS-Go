# -*- coding: utf-8 -*-
"""motif_provenance.py -- motif provenance tiering (P0b)

Formal CN reporting accepts only ``verified_source_cif``. This module performs
classification only; it does not compute N0 or alter diagnostic fitting paths.

Tiering rules (aligned with REVIEW_AND_REVISED_PLAN.md Section 12.6):

=====================  ====================  =================
Condition              provenance_status     model_level
=====================  ====================  =================
Real CIF+SHA-256+site  verified_source_cif   crystal_cif/edited
COD/AMCSD ID only      source_ref_only       prototype
On-the-fly CIF         generated_only        prototype
cluster/mixture        constructed           cluster
Other                  unverified            prototype/cluster
=====================  ====================  =================

Key constraint: ``_structure_lib/<element>/_cif/<id>.cif`` files are minimal
CIFs generated on the fly by ``_cif_path()`` and must NEVER be used as the
source of ``source_cif_sha256``. Only external real CIFs explicitly referenced
via ``Motif.cif_path`` qualify for promotion.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

PROVENANCE_STATUSES = (
    "verified_source_cif",
    "source_ref_only",
    "generated_only",
    "constructed",
    "unverified",
)

MODEL_LEVELS = (
    "crystal_cif",
    "crystal_edited",
    "prototype",
    "cluster",
)

OCCUPANCY_SOURCES = (
    "explicit",
    "implicit_1.0",
    "generated",
    "unknown",
)


PERSISTED_FIELDS = (
    "source_ref",
    "source_cif_sha256",
    "absorber_site",
    "occupancy_source",
    "model_level",
    "provenance_status",
    "edits",
)

CRYSTAL_SOURCE_TYPES = {
    "user_cif", "database_cif", "cod", "amcsd", "cif", "experimental_cif",
}
_CONSTRUCTED_TYPES = {
    "constructed", "substitution", "composite", "alloy", "sac", "dac",
    "cluster", "manual_model",
}
_DB_REF_RE = re.compile(r"\b(COD|AMCSD)\s*[-_:# ]?\s*(\d{4,})\b", re.I)
_GENERATED_MARKER = "generated_by: structure_lib._cif_path"


def sha256_file(path: str | Path) -> str:
    """Stream-compute the SHA-256 digest of a file without loading large CIFs into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_generated_cif(path: str | Path | None) -> bool:
    """Determine whether a CIF was generated on the fly by ``structure_lib._cif_path``.

        Two independent indicators, either of which suffices:

        1. The path resides under ``_structure_lib/<element>/_cif/``;
        2. The header contains the marker ``generated_by: structure_lib._cif_path``.

        The path check covers all in-library generated files; the marker check
        catches tagged generated files copied elsewhere. Formal gating does not
        rely on heuristic CIF content guessing.

    """
    if not path:
        return False
    p = Path(path)
    try:
        parts = [str(s).lower() for s in p.resolve().parts]
    except OSError:
        parts = [str(s).lower() for s in p.parts]
    if "_structure_lib" in parts:
        i = parts.index("_structure_lib")
        if i + 2 < len(parts) and parts[i + 2] == "_cif":
            return True
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:512]
    except OSError:
        return False
    return _GENERATED_MARKER in head


def _fmt(value) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def _source_ref(motif) -> str | None:
    """Extract a stable source identifier; accepts only COD/AMCSD IDs or an explicit ``source_ref``."""
    explicit = getattr(motif, "source_ref", None)
    if explicit:
        return str(explicit)
    src = dict(getattr(motif, "source", None) or {})
    src_type = str(src.get("type") or "").lower()
    for value in (src.get("ref"), src.get("id")):
        if value is None:
            continue
        m = _DB_REF_RE.search(str(value))
        if m:
            return f"{m.group(1).upper()}:{m.group(2)}"
    if src_type in ("cod", "amcsd") and src.get("id") is not None:
        return f"{src_type.upper()}:{src['id']}"
    return None


def absorber_site_label(motif) -> str | None:
    """Return the absorber site label, preferring explicit fields, then fractional coordinates, then a unique site."""
    explicit = getattr(motif, "absorber_site", None)
    if explicit:
        return str(explicit)
    frac = getattr(motif, "absorber_fract", None)
    if frac is not None and len(frac) == 3:
        return "frac:(" + ",".join(_fmt(v) for v in frac) + ")"
    if str(getattr(motif, "kind", "")) != "crystal":
        return None
    absorber = str(getattr(motif, "absorber", "") or "").capitalize()
    hits = [
        s for s in (getattr(motif, "asym_sites", None) or [])
        if str(s.get("el", "")).capitalize() == absorber
    ]
    if len(hits) == 1:
        s = hits[0]
        xyz = (s.get("x"), s.get("y"), s.get("z"))
        if all(v is not None for v in xyz):
            label = s.get("label") or s.get("wyckoff") or absorber
            return f"{label}@({_fmt(xyz[0])},{_fmt(xyz[1])},{_fmt(xyz[2])})"
    return None


def _cif_has_occupancy_tag(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "_atom_site_occupancy" in text


def _occupancy_source(motif, real_cif: Path | None) -> str:
    explicit = getattr(motif, "occupancy_source", None)
    if explicit:
        return str(explicit)
    if real_cif is not None:
        return ("explicit" if _cif_has_occupancy_tag(real_cif)
                else "implicit_1.0")
    occs = [
        float(s.get("occ", 1.0))
        for s in (getattr(motif, "asym_sites", None) or [])
        if isinstance(s, dict) and s.get("occ") is not None
    ]
    if any(o < 0.999 for o in occs):
        return "explicit"
    return "generated"


def classify_motif(motif) -> dict:
    """Classify a single motif and return JSON-serializable provenance fields plus internal ``_source_cif``.

        Pure function: writes no files and does not mutate the motif; repeated calls
        are deterministic.

    """
    src = dict(getattr(motif, "source", None) or {})
    src_type = str(src.get("type") or "").lower()
    kind = str(getattr(motif, "kind", "") or "")
    cif_path = getattr(motif, "cif_path", None)

    real_cif: Path | None = None
    has_generated_cif = False
    if cif_path:
        candidate = Path(cif_path)
        if candidate.is_file():
            if is_generated_cif(candidate):
                has_generated_cif = True
            else:
                real_cif = candidate

    sha = None
    sha_mismatch = False
    if real_cif is not None:
        actual_sha = sha256_file(real_cif)
        claimed_sha = getattr(motif, "source_cif_sha256", None)
        if claimed_sha and str(claimed_sha).lower() != actual_sha:
            sha_mismatch = True
        else:
            sha = actual_sha

    site = absorber_site_label(motif)
    source_ref = _source_ref(motif)
    occupancy_source = _occupancy_source(motif, real_cif)
    edits = list(getattr(motif, "edits", None) or [])

    if real_cif is not None and sha and site and not sha_mismatch:
        status = "verified_source_cif"
        current_level = getattr(motif, "model_level", None)
        if current_level in ("crystal_cif", "crystal_edited"):
            level = current_level
        elif edits:
            level = "crystal_edited"
        else:
            level = "crystal_cif"
    elif kind in ("cluster", "mixture") or src_type in _CONSTRUCTED_TYPES:
        status = "constructed"
        level = "cluster"
    elif real_cif is not None:

        status = "unverified"
        level = "prototype"
    elif source_ref:
        status = "source_ref_only"
        level = "prototype"
    elif kind == "crystal":
        status = "generated_only"
        level = "prototype"
    else:
        status = "unverified"
        level = "prototype"

    return {
        "_source_cif": str(real_cif) if real_cif is not None else None,
        "_has_generated_cif": has_generated_cif,
        "source_ref": source_ref,
        "source_cif_sha256": sha,
        "absorber_site": site,
        "occupancy_source": occupancy_source,
        "model_level": level,
        "provenance_status": status,
        "edits": edits,
    }
