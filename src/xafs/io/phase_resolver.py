# -*- coding: utf-8 -*-
"""phase_resolver.py -- P1b phase resolution and caching (formal CN structure resolver)
================================================================================
Resolves a user-specified phase (CIF file, exact database ID, SPEC string, or
local index) into a ``StructureModel`` (``verified_source_cif``) suitable for
formal CN calculation, caching actually used entries locally for reuse.

Resolution priority (strictly ordered; never auto-picks Top-1):

  1. User ``--phase-cif`` (repeatable) -- highest priority; user CIF always wins;
  2. Exact ``--phase-id SOURCE:ID`` -- local cache / phase pack first; invokes
     fetcher only on miss when online (CI defaults to ``fetcher=None``);
  3. Unique hit in local ``phase_index.json``;
  4. Unique hit from ``--phase SPEC``;
  5. Multiple candidates: return candidate list with 0 ``cn_table`` rows and
     ``cif_ambiguous`` rather than auto-selecting;
  6. Offline miss: raise ``offline_miss`` without falling back to motifs.

Security constraints:

  - ``--phase SPEC`` uses ``split(";")`` / ``split("=", 1)`` only; never
    ``eval`` / ``exec``.
  - ``cell`` must parse to 6 finite positive floats; invalid inputs raise
    ``XAFSConfigError``.
  - Cached entries have SHA-256 verified before reuse; mismatches trigger
    rejection and re-acquisition.
  - Network fetchers are dependency-injected; CI defaults to
    ``fetcher=None`` + ``--offline`` and tests use stubs with no real network I/O.
  - No full COD/ICSD mirroring; only actually used entries are cached.
  - Minimal CIFs generated on the fly by ``structure_lib._cif_path`` are rejected.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import absorber as absorber_mod
import phase_pack
from motif_provenance import is_generated_cif, sha256_file
from structure_model import StructureModel
from xafs_core import XAFSConfigError

from xafs.paths import REPO_ROOT as ROOT
DEFAULT_CACHE_ROOT = ROOT / "_structure_lib" / "_phase_cache"
DEFAULT_PACK_ROOT = ROOT / "_structure_lib" / "_phase_pack"
DEFAULT_INDEX_PATH = ROOT / "_structure_lib" / "phase_index.json"

ALLOWED_SPEC_KEYS = {"name", "formula", "spacegroup", "cell", "source", "id"}
NUMERIC_CELL_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")


def _normalize_element(symbol: str) -> str:
    """Normalize ``'Fe3+'`` / ``'FE'`` / ``'fe'`` to ``'Fe'``; unknown tokens fall back to capitalized form."""
    s = str(symbol).strip()
    m = re.match(r"([A-Z][a-z]?)", s)
    return m.group(1) if m else s.capitalize()


class PhaseResolutionError(XAFSConfigError):
    """Phase-resolution rejection error carrying a ``code`` attribute for tests and reports."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        self.detail = str(message)
        super().__init__("phase_resolver", f"{self.code}: {self.detail}")


class PhaseAmbiguousError(PhaseResolutionError):
    """Raised when multiple candidates match without auto-selection; callers populate the candidate table."""


class PhaseOfflineMiss(PhaseResolutionError):
    """Raised on an offline cache/pack miss without falling back to library motifs."""


# ---------------------------------------------------------------

# ---------------------------------------------------------------
@dataclass
class PhaseCandidate:
    """Candidate phase record bundling source metadata, CIF path, and formal-CN eligibility."""

    source: str
    id: str
    cif_path: str
    cif_sha256: str
    absorber_elements: list[str]
    absorber_sites: list[str]
    formula: str
    spacegroup: str
    cell: dict
    experimental: bool
    model_level: str
    from_cache: bool = False
    original_filename: str | None = None
    sites: list[dict] = field(default_factory=list)
    score: float | None = None


@dataclass
class PhaseResolution:
    """Result of resolving a phase specification."""

    absorber: str
    absorber_site: str | None
    selected: PhaseCandidate | None
    candidates: list[PhaseCandidate] = field(default_factory=list)
    status: str = "no_match"   # resolved / ambiguous / offline_miss / no_match
    structure_model: StructureModel | None = None
    site_models: list[StructureModel] = field(default_factory=list)
    reason: str = ""


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def parse_phase_spec(spec: str) -> dict:
    """Parse ``--phase SPEC`` into ``{name, formula, spacegroup, cell, source, id}`` (present keys only).

        Format example::

            name=fcc metal;formula=Fe;spacegroup=Im-3m;
            cell=a=2.868,b=2.868,c=2.868,alpha=90,beta=90,gamma=90;
            source=COD;id=1100108

        Uses string splitting (``split(";")`` / ``split("=", 1)``) only; never
        ``eval`` / ``exec``. ``cell`` must parse to 6 positive finite floats.

    """
    result: dict = {}
    for pair in str(spec).split(";"):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise PhaseResolutionError(
                "invalid_spec", f"SPEC fragment is missing '=': {pair!r}")
        key, value = pair.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if key not in ALLOWED_SPEC_KEYS:
            raise PhaseResolutionError(
                "invalid_spec_key", f"Key not allowed in SPEC: {key!r}")
        if key in result:
            raise PhaseResolutionError(
                "invalid_spec", f"Duplicate SPEC key: {key!r}")
        result[key] = value
    if "cell" in result:
        result["cell"] = _parse_cell(result["cell"])
    return result


def _parse_cell(cell_text: str) -> dict:
    text = str(cell_text).strip()
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 6:
        raise PhaseResolutionError(
            "invalid_cell",
            f"cell requires six numbers (a,b,c,alpha,beta,gamma); received {len(parts)}: {cell_text!r}")
    values = []
    for p in parts:

        if "=" in p:
            p = p.split("=", 1)[1].strip()
        try:
            values.append(float(p))
        except ValueError as exc:
            raise PhaseResolutionError(
                "invalid_cell", f"cell contains non-numeric text: {cell_text!r}") from exc
    for v in values:
        if not math.isfinite(v) or v <= 0:
            raise PhaseResolutionError(
                "invalid_cell", f"cell values must be positive and finite: {values}")
    return {k: v for k, v in zip(NUMERIC_CELL_KEYS, values)}


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _entry_to_candidate(base_dir: Path, entry: dict) -> PhaseCandidate:
    """Build a ``PhaseCandidate`` (absolute ``cif_path``) from a manifest entry and base directory.

        Handles both pack-relative paths (e.g., ``COD/.../sha.cif`` from
        ``manifest.json``) and repo-relative paths (e.g.,
        ``_structure_lib/_phase_pack/...`` from ``phase_index.json``).

    """
    cif_rel = Path(str(entry["cif_path"]))
    if cif_rel.is_absolute():
        cif_path = cif_rel.resolve()
    else:


        cif_path = (base_dir / cif_rel).resolve()
        if not cif_path.is_file():
            cif_path = (ROOT / cif_rel).resolve()
    if not cif_path.is_file():
        raise PhaseResolutionError("cif_missing", f"CIF does not exist: {cif_path}")
    if is_generated_cif(cif_path):
        raise PhaseResolutionError(
            "generated_cif_not_allowed",
            f"{cif_path.name}: generated CIFs cannot be formal sources")
    expected_sha = str(entry.get("cif_sha256") or "").lower()
    actual_sha = sha256_file(cif_path)
    if not expected_sha or actual_sha != expected_sha:
        raise PhaseResolutionError(
            "sha256_mismatch",
            f"{cif_path.name}: index sha256={expected_sha} differs from actual {actual_sha}")
    parsed = phase_pack.parse_cif(cif_path)
    return PhaseCandidate(
        source=str(entry["source"]),
        id=str(entry["id"]),
        cif_path=str(cif_path),
        cif_sha256=actual_sha,
        absorber_elements=list(entry["absorber_elements"]),
        absorber_sites=list(entry["absorber_sites"]),
        formula=str(entry["formula"]),
        spacegroup=str(entry["spacegroup"]),
        cell=dict(entry["cell"]),
        experimental=bool(entry.get("experimental", False)),
        model_level=str(entry["model_level"]),
        from_cache=False,
        original_filename=entry.get("original_filename"),
        sites=parsed["sites"],
    )


def _cif_to_candidate(cif_path: Path, source: str, motif_id: str) -> PhaseCandidate:
    """Build a ``PhaseCandidate`` from a single user-supplied CIF file (``source="user"``)."""
    if is_generated_cif(cif_path):
        raise PhaseResolutionError(
            "generated_cif_not_allowed",
            f"{cif_path.name}: generated CIFs cannot be formal sources")
    parsed = phase_pack.parse_cif(cif_path)
    sha = sha256_file(cif_path)
    return PhaseCandidate(
        source=source,
        id=motif_id,
        cif_path=str(cif_path.resolve()),
        cif_sha256=sha,
        absorber_elements=parsed["absorber_elements"],
        absorber_sites=list(parsed["default_absorber_sites"]),
        formula=parsed["formula"],
        spacegroup=parsed["spacegroup"],
        cell=parsed["cell"],
        experimental=True,
        model_level="crystal_cif",
        from_cache=False,
        original_filename=cif_path.name,
        sites=parsed["sites"],
    )


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _cache_dir(cache_root: Path, source: str, motif_id: str) -> Path:
    return cache_root / source / motif_id


def _cache_meta_path(cache_root: Path, source: str, motif_id: str,
                     sha256: str) -> Path:
    return _cache_dir(cache_root, source, motif_id) / f"{sha256}.meta.json"


def _cache_cif_path(cache_root: Path, source: str, motif_id: str,
                    sha256: str) -> Path:
    return _cache_dir(cache_root, source, motif_id) / f"{sha256}.cif"


def _cache_list(cache_root: Path, source: str, motif_id: str) -> list[tuple]:
    """List all usable entries in the cache directory as ``(sha256, entry, cif_path)`` tuples."""
    out = []
    d = _cache_dir(cache_root, source, motif_id)
    if not d.is_dir():
        return out
    for meta_path in sorted(d.glob("*.meta.json")):
        try:
            entry = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        cif_path = meta_path.with_name(
            meta_path.name[: -len(".meta.json")] + ".cif")
        if not cif_path.is_file():
            continue
        try:
            actual_sha = sha256_file(cif_path)
        except OSError:
            continue
        entry_sha = str(entry.get("cif_sha256", "")).lower()
        if not entry_sha or actual_sha != entry_sha:
            continue
        out.append((actual_sha, entry, cif_path.resolve()))
    return out


def _store_to_cache(cache_root: Path, source: str, motif_id: str,
                    src_cif: Path, sha256: str, entry: dict) -> None:
    """Store a verified CIF entry into the local cache idempotently."""
    d = _cache_dir(cache_root, source, motif_id)
    d.mkdir(parents=True, exist_ok=True)
    target_cif = _cache_cif_path(cache_root, source, motif_id, sha256)
    target_meta = _cache_meta_path(cache_root, source, motif_id, sha256)
    if not target_cif.exists():
        shutil.copy2(src_cif, target_cif)
    cache_entry = dict(entry)
    cache_entry["cif_path"] = target_cif.relative_to(
        cache_root).as_posix() if cache_root in target_cif.parents \
        else str(target_cif)
    cache_entry["cif_sha256"] = sha256
    cache_entry["added_by"] = "phase_resolver cache"
    phase_pack._write_json_if_changed(target_meta, cache_entry)


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _candidate_to_structure_model(
        candidate: PhaseCandidate, absorber: str,
        absorber_site: str | None) -> StructureModel:
    """Construct a ``StructureModel`` from a verified candidate via the strict chain.

        Single-absorber-site structures may be used automatically; multi-site
        structures require an explicit ``--absorber-site`` (no auto Top-1) to avoid
        conflating distinct sites such as tetrahedral and octahedral Fe in Fe3O4.

    """
    sites = list(candidate.absorber_sites or [])
    if absorber_site:
        raw_site = str(absorber_site).strip()
        m_frac = re.match(r"^frac:\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)$", raw_site)
        if m_frac and sites:
            try:
                coords = [float(m_frac.group(i)) for i in (1, 2, 3)]
            except ValueError as exc:
                raise PhaseResolutionError(
                    "absorber_site_missing",
                    f"Invalid fractional coordinates {absorber_site!r}") from exc
            if not all(math.isfinite(c) for c in coords):
                raise PhaseResolutionError(
                    "absorber_site_missing",
                    f"Invalid fractional coordinates {absorber_site!r}")
            site = raw_site
        else:
            canonical = {s.lower(): s for s in sites}.get(raw_site.lower())
            if canonical is None:
                raise PhaseResolutionError(
                    "absorber_site_missing",
                    f"{candidate.source}:{candidate.id} has no absorber site "
                    f"{absorber_site!r}; available sites: {sites}")
            site = canonical
    elif len(sites) == 1:
        site = sites[0]
    elif len(sites) > 1:
        raise PhaseResolutionError(
            "absorber_site_ambiguous",
            f"{candidate.source}:{candidate.id} has multiple absorber sites"
            f"({len(sites)}): {sites}; no automatic Top-1; "
            f"specify one explicitly with --absorber-site")
    else:
        raise PhaseResolutionError(
            "absorber_site_missing",
            f"{candidate.source}:{candidate.id} is missing absorber sites; "
            f"specify one explicitly with --absorber-site")

    source_type = "user_cif" if candidate.source == "user" else "database_cif"
    source_ref = f"{candidate.source}:{candidate.id}"


    asym_sites = []
    for s in candidate.sites:
        asym_sites.append({
            "label": s["label"],
            "el": s["element"],
            "x": s["fract"][0],
            "y": s["fract"][1],
            "z": s["fract"][2],
            "occ": s["occ"],
        })

    has_occ_tag = False
    if candidate.cif_path and Path(candidate.cif_path).is_file():
        has_occ_tag = "_atom_site_occupancy" in Path(
            candidate.cif_path).read_text(encoding="utf-8", errors="ignore")
    occ_policy = "explicit" if has_occ_tag else "implicit_1.0"

    model = StructureModel(
        model_id=f"{candidate.source}:{candidate.id}",
        absorber=absorber,
        absorber_site=site,
        model_level=candidate.model_level,
        source_type=source_type,
        source_ref=source_ref,
        source_cif=candidate.cif_path,
        source_cif_sha256=candidate.cif_sha256,
        cell=candidate.cell,
        spacegroup=candidate.spacegroup,
        asym_sites=asym_sites or None,
        cif_path=candidate.cif_path,
        occupancy_policy=occ_policy,
        edits=[],
        assumptions={
            "p1b": "phase_resolver resolved; verified_source_cif; "
                   "formal CN gate applies",
        },
        n0_shells=[],
        warnings=[],
        provenance_status="verified_source_cif",
    )
    return model


def _candidate_to_all_site_models(
        candidate: PhaseCandidate, absorber: str) -> list[StructureModel]:
    """P5-D: Expand a multi-site candidate into one model per inequivalent absorber site.

        Accepted only with explicit ``--absorber-site all``; omitting it still
        raises ``absorber_site_ambiguous`` with no automatic Top-1 selection.

    """
    sites = list(candidate.absorber_sites or [])
    if not sites:
        raise PhaseResolutionError(
            "absorber_site_missing",
            f"{candidate.source}:{candidate.id} is missing absorber sites; "
            f"cannot expand --absorber-site all")
    return [_candidate_to_structure_model(candidate, absorber, site_label)
            for site_label in sites]


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _spec_match_score(candidate: PhaseCandidate, spec: dict) -> float:
    """Score a candidate against SPEC fields (higher is better); return ``-1`` on mismatch."""
    score = 0.0
    matched = 0
    for key, value in spec.items():
        if key == "name":
            target = str(value).strip().lower()
            haystack = " ".join(filter(None, [
                candidate.formula, candidate.id, candidate.original_filename or ""
            ])).lower()
            if not target or target not in haystack:
                return -1.0
            matched += 1
            score += 1.0
            continue
        if key == "source":
            if str(candidate.source).lower() != str(value).lower():
                return -1.0
            matched += 1
            score += 1.0
        elif key == "id":
            if str(candidate.id) != str(value):
                return -1.0
            matched += 1
            score += 1.0
        elif key == "formula":
            if str(candidate.formula).lower() != str(value).lower():
                return -1.0
            matched += 1
            score += 1.0
        elif key == "spacegroup":
            if "".join(str(candidate.spacegroup).split()).lower() != \
                    "".join(str(value).split()).lower():
                return -1.0
            matched += 1
            score += 1.0
        elif key == "cell":
            if isinstance(value, dict):
                spec_cell = value
            else:
                try:
                    spec_cell = _parse_cell(str(value))
                except PhaseResolutionError:
                    return -1.0
            ok = True
            for k in NUMERIC_CELL_KEYS:
                cv = float(candidate.cell.get(k, 0) or 0)
                sv = float(spec_cell.get(k, 0) or 0)
                if sv <= 0 or abs(cv - sv) > max(1e-3, 1e-4 * abs(sv)):
                    ok = False
                    break
            if not ok:
                return -1.0
            matched += 1
            score += 1.0
    if matched == 0:
        return -1.0
    return score / len(spec)


def _filter_by_absorber(
        candidates: list[PhaseCandidate], absorber: str) -> list[PhaseCandidate]:
    """Retain only candidates whose absorber elements include ``absorber``."""
    return [c for c in candidates if absorber in c.absorber_elements]


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def resolve_phase(
    absorber: str,
    *,
    phase_cif: list[str] | None = None,
    phase_id: str | None = None,
    phase_spec: str | None = None,
    phase_index_path: str | Path | None = None,
    phase_pack_path: str | Path | None = None,
    absorber_site: str | None = None,
    offline: bool = False,
    fetcher=None,
) -> PhaseResolution:
    """Resolve a phase source and return a ``PhaseResolution``.

        ``fetcher`` is a dependency-injected callback ``fetcher(source, id) -> Path | None``
        returning a local CIF path or ``None`` on miss. CI defaults to ``None``.

    """
    absorber = _normalize_element(absorber)
    pack_root = Path(phase_pack_path or DEFAULT_PACK_ROOT)
    cache_root = DEFAULT_CACHE_ROOT
    index_path = Path(phase_index_path or DEFAULT_INDEX_PATH)

    candidates: list[PhaseCandidate] = []


    if phase_cif:
        # Stage 1: user CIF (highest priority)
        for cif_str in phase_cif:
            cif_path = Path(cif_str)
            if not cif_path.is_file():
                raise PhaseResolutionError(
                    "cif_missing", f"--phase-cif file not found: {cif_path}")
            candidates.append(_cif_to_candidate(cif_path, "user",
                                                cif_path.stem))

    elif phase_id:
        # Stage 2: exact ID SOURCE:ID
        m = re.match(r"^([^:]+):(.+)$", str(phase_id))
        if not m:
            raise PhaseResolutionError(
                "invalid_phase_id",
                f"--phase-id format should be SOURCE:ID, got {phase_id!r}")
        try:
            src = phase_pack._safe_component(m.group(1), "source")
            mid = phase_pack._safe_component(m.group(2), "id")
        except phase_pack.PhasePackError as exc:
            raise PhaseResolutionError("invalid_phase_id", exc.detail) from exc

        # 2a. local cache first
        cached = _cache_list(cache_root, src, mid)
        if cached:
            sha, entry, cif_path = cached[0]
            cand = _entry_to_candidate(
                Path(str(cif_path.parent)),
                {**entry, "cif_path": cif_path.name})
            cand.from_cache = True
            candidates.append(cand)
        else:
            # 2b. then phase pack
            if pack_root.is_dir():
                try:
                    manifest = phase_pack.load_manifest(pack_root)
                except PhaseResolutionError:
                    manifest = {"entries": []}
                pack_entries = [
                    e for e in manifest.get("entries", [])
                    if str(e.get("source", "")).lower() == src.lower()
                    and str(e.get("id", "")) == mid]
                if pack_entries:
                    entry = pack_entries[0]
                    result = phase_pack.validate_entry(pack_root, entry)
                    if not result["ok"]:
                        raise PhaseResolutionError(result["code"], result["reason"])
                    cif_path = (pack_root / entry["cif_path"]).resolve()
                    sha = str(entry["cif_sha256"]).lower()
                    _store_to_cache(cache_root, src, mid,
                                    cif_path, sha, entry)
                    candidates.append(_entry_to_candidate(
                        pack_root, entry))
            # 2c. still unmatched: allow fetcher (non-offline only)
            if not any(c.source == src and c.id == mid for c in candidates):
                if not offline and fetcher is not None:
                    try:
                        fetched = fetcher(src, mid)
                    except Exception:
                        fetched = None
                    if fetched:
                        fetched_path = Path(fetched)
                        if is_generated_cif(fetched_path):
                            raise PhaseResolutionError(
                                "generated_cif_not_allowed",
                                f"fetcher returned generated CIF: {fetched_path}")
                        parsed = phase_pack.parse_cif(fetched_path)
                        sha = sha256_file(fetched_path)
                        entry = {
                            "source": src, "id": mid,
                            "formula": parsed["formula"],
                            "spacegroup": parsed["spacegroup"],
                            "cell": parsed["cell"],
                            "absorber_sites": parsed["default_absorber_sites"],
                            "absorber_elements": parsed["absorber_elements"],
                            "cif_path": str(fetched_path),
                            "cif_sha256": sha,
                            "experimental": True,
                            "model_level": "crystal_cif",
                        }
                        _store_to_cache(cache_root, src, mid,
                                        fetched_path, sha, entry)
                        candidates.append(_cif_to_candidate(
                            fetched_path, src, mid))

    elif index_path.is_file() or phase_spec is not None:
        # Stage 3: local phase_index.json unique match;
        # Stage 4: --phase SPEC unique match.
        try:
            index_data = json.loads(
                index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if phase_spec is not None and not index_path.is_file():
                index_data = {}
            else:
                raise PhaseResolutionError(
                    "invalid_phase_index",
                    f"{index_path}: {exc}") from exc
        index_entries = index_data.get("entries", []) if isinstance(
            index_data, dict) else []
        raw_pack = (index_data.get("pack_root")
                    if isinstance(index_data, dict) else None)
        if raw_pack:
            pack_for_index = Path(str(raw_pack))
            if not pack_for_index.is_absolute():
                pack_for_index = ROOT / pack_for_index
        else:
            pack_for_index = pack_root

        if phase_spec is not None:
            # Stage 4: SPEC match (score, pick highest; tie => ambiguous)
            spec = parse_phase_spec(phase_spec)
            best: list[tuple[float, PhaseCandidate]] = []
            for entry in index_entries:
                if absorber not in entry.get("absorber_elements", []):
                    continue
                cand = _entry_to_candidate(pack_for_index, entry)
                score = _spec_match_score(cand, spec)
                if score >= 0:
                    best.append((score, cand))
            if best:
                best.sort(key=lambda x: x[0], reverse=True)
                top_score = best[0][0]
                candidates = [c for s, c in best if s == top_score]
        else:
            # Stage 3: match all entries by absorber element
            for entry in index_entries:
                if absorber in entry.get("absorber_elements", []):
                    candidates.append(_entry_to_candidate(
                        pack_for_index, entry))


    seen = set()
    uniq: list[PhaseCandidate] = []
    for c in candidates:
        key = (c.source, c.id, c.cif_sha256)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    candidates = uniq


    candidates = _filter_by_absorber(candidates, absorber)


    resolution = PhaseResolution(
        absorber=absorber,
        absorber_site=absorber_site,
        selected=None,
        candidates=candidates,
        status="no_match",
        reason="",
        structure_model=None,
    )

    if not candidates:
        resolution.status = "offline_miss" if offline else "no_match"
        resolution.reason = (
            f"No phase source found for absorber {absorber}"
            + (" (offline mode)" if offline else ""))
        return resolution

    if len(candidates) > 1:
        resolution.status = "ambiguous"
        resolution.reason = (
            f"Absorber {absorber} has {len(candidates)} phase candidates; "
            f"no automatic Top-1; specify --phase-id or disambiguate with --absorber-site")
        return resolution


    cand = candidates[0]
    resolution.selected = cand
    resolution.status = "resolved"
    resolution.reason = "unique match"


    if (cand.experimental is True
            and cand.model_level in ("crystal_cif", "crystal_edited")):
        try:
            if (absorber_site is not None
                    and str(absorber_site).strip().lower() == "all"):
                models = _candidate_to_all_site_models(cand, absorber)
                resolution.site_models = models
                resolution.structure_model = models[0]


                resolution.absorber_site = (
                    models[0].absorber_site if len(models) == 1 else "all")
            else:
                resolution.structure_model = _candidate_to_structure_model(
                    cand, absorber, absorber_site)
        except PhaseResolutionError as exc:



            resolution.site_models = []
            resolution.structure_model = None
            resolution.reason = exc.detail
    else:
        resolution.structure_model = None
        resolution.reason = (
            f"Candidate cannot be a formal source (experimental={cand.experimental}, "
            f"model_level={cand.model_level})")

    return resolution


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def resolve_structure_source(*args, **kwargs) -> PhaseResolution:
    """Public alias for ``resolve_phase``."""
    return resolve_phase(*args, **kwargs)
