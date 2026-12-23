# -*- coding: utf-8 -*-
"""cif_crawler.py - build-time CIF fetching and phase-pack import.

Design boundary
===============
This tool is build-time only: it adds real, traceable COD CIFs to
``_structure_lib/_phase_pack/``. It is not imported by ``run_xafs.py``,
so runtime analysis remains fully offline.

Hard constraints
----------------
1. Only fixed COD IDs in ``VERIFIED_TARGETS`` are accepted; no free-form
   formula search, automatic polymorph choice, or AFLOW/POSCAR fallback.
2. A download must pass all checks: gemmi parsing, target IT space-group
   number, element set/stoichiometry in ``_chemical_formula_sum``, at least
   one target absorber site, and it must not be a tiny generated CIF.
3. Raw CIF bytes are cached in ``data/cif_raw``, then imported through
   ``phase_pack.import_cif``; phase pack records the SHA-256.
4. Motif JSON and ``_structure_lib/<element>/`` are never modified.
5. ``--online`` must be explicit; the default reads only the local cache.

Usage
-----
::

    python tools/cif_crawler.py --list
    python tools/cif_crawler.py --t3 --online
    python tools/cif_crawler.py --t4 --online
    python tools/cif_crawler.py --p5c --online
    python tools/cif_crawler.py --all --online
    python tools/cif_crawler.py --target Fe2O3 --offline

Successful imports rebuild ``phase_index.json`` and ``phase_coverage.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import xafs  # noqa: E402,F401

import phase_pack                       # noqa: E402
from motif_provenance import is_generated_cif, sha256_file  # noqa: E402

COD_DOWNLOAD_URL = "https://www.crystallography.net/cod/{cod_id}.cif"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "Catalysis-CIF-Crawler/3.0 (+phase-pack build tool)"
)
DEFAULT_CACHE = ROOT / "data" / "cif_raw"
DEFAULT_REPORT = ROOT / "_structure_lib" / "cif_crawl_report.json"
_COD_ID_RE = re.compile(r"^\d{6,9}$")

# ======================================================================
# Fixed target map: COD IDs were downloaded and verified with gemmi.
# tier     task group (T3 catalytic oxides/hydroxides, T4 missing elements)
# phase    phase name written to tags/notes to avoid polymorph confusion
# formula  target formula used for cache naming and stoichiometry checks
# stoich   target stoichiometry for reporting
# spg_nums verified IT space-group numbers for the COD structure
# tags     manifest tags for human search; not used for automatic selection
# ======================================================================
VERIFIED_TARGETS = {
    # ---- T3: common catalytic oxides and hydroxides ----
    "Fe2O3": {
        "tier": "T3", "phase": "hematite", "absorber": "Fe",
        "formula": "Fe2O3", "stoich": {"Fe": 2, "O": 3},
        "cod_id": "1011240", "spg_nums": [167],
        "tags": ["oxide", "hematite", "catalyst"],
    },
    "Fe3O4": {
        "tier": "T3", "phase": "magnetite", "absorber": "Fe",
        "formula": "Fe3O4", "stoich": {"Fe": 3, "O": 4},
        "cod_id": "1010369", "spg_nums": [227],
        "tags": ["oxide", "magnetite", "spinel", "catalyst"],
    },
    "CoO": {
        "tier": "T3", "phase": "rocksalt", "absorber": "Co",
        "formula": "CoO", "stoich": {"Co": 1, "O": 1},
        "cod_id": "1533087", "spg_nums": [225],
        "tags": ["oxide", "rocksalt", "catalyst"],
    },
    "Co3O4": {
        "tier": "T3", "phase": "spinel", "absorber": "Co",
        "formula": "Co3O4", "stoich": {"Co": 3, "O": 4},
        "cod_id": "9005888", "spg_nums": [227],
        "tags": ["oxide", "spinel", "catalyst"],
    },
    "NiO": {
        "tier": "T3", "phase": "bunsenite", "absorber": "Ni",
        "formula": "NiO", "stoich": {"Ni": 1, "O": 1},
        "cod_id": "1010093", "spg_nums": [225],
        "tags": ["oxide", "bunsenite", "catalyst"],
    },
    "Ni(OH)2": {
        "tier": "T3", "phase": "theophrastite", "absorber": "Ni",
        "formula": "Ni(OH)2", "stoich": {"Ni": 1, "O": 2, "H": 2},
        "cod_id": "1548811", "spg_nums": [164],
        "tags": ["hydroxide", "theophrastite", "catalyst"],
    },
    "CuO": {
        "tier": "T3", "phase": "tenorite", "absorber": "Cu",
        "formula": "CuO", "stoich": {"Cu": 1, "O": 1},
        "cod_id": "1011148", "spg_nums": [15],
        "tags": ["oxide", "tenorite", "catalyst"],
    },
    "Cu2O": {
        "tier": "T3", "phase": "cuprite", "absorber": "Cu",
        "formula": "Cu2O", "stoich": {"Cu": 2, "O": 1},
        "cod_id": "1010941", "spg_nums": [224],
        "tags": ["oxide", "cuprite", "catalyst"],
    },
    "CeO2": {
        "tier": "T3", "phase": "fluorite", "absorber": "Ce",
        "formula": "CeO2", "stoich": {"Ce": 1, "O": 2},
        "cod_id": "1562989", "spg_nums": [225],
        "tags": ["oxide", "fluorite", "catalyst"],
    },
    # ---- T4: missing reference elements ----
    "Mn": {
        "tier": "T4", "phase": "alpha-Mn", "absorber": "Mn",
        "formula": "Mn", "stoich": {"Mn": 1},
        "cod_id": "9008589", "spg_nums": [217],
        "tags": ["metal", "alpha-Mn", "element_seed"],
    },
    "Ru": {
        "tier": "T4", "phase": "hcp", "absorber": "Ru",
        "formula": "Ru", "stoich": {"Ru": 1},
        "cod_id": "9008513", "spg_nums": [194],
        "tags": ["metal", "hcp", "element_seed"],
    },
    "Rh": {
        "tier": "T4", "phase": "fcc", "absorber": "Rh",
        "formula": "Rh", "stoich": {"Rh": 1},
        "cod_id": "9008482", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    "Pd": {
        "tier": "T4", "phase": "fcc", "absorber": "Pd",
        "formula": "Pd", "stoich": {"Pd": 1},
        "cod_id": "9008478", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    "Ag": {
        "tier": "T4", "phase": "fcc", "absorber": "Ag",
        "formula": "Ag", "stoich": {"Ag": 1},
        "cod_id": "9008459", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    "Ir": {
        "tier": "T4", "phase": "fcc", "absorber": "Ir",
        "formula": "Ir", "stoich": {"Ir": 1},
        "cod_id": "9008470", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    "Ce": {
        "tier": "T4", "phase": "fcc", "absorber": "Ce",
        "formula": "Ce", "stoich": {"Ce": 1},
        "cod_id": "9010987", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    "U": {
        "tier": "T4", "phase": "alpha-U", "absorber": "U",
        "formula": "U", "stoich": {"U": 1},
        "cod_id": "1527120", "spg_nums": [63],
        "tags": ["metal", "alpha-U", "element_seed"],
    },
    # ---- T4 continued: add Cr/Zn/Mo/Au so all 17 absorbers have a verified CIF ----
    "Cr": {
        "tier": "T4", "phase": "bcc", "absorber": "Cr",
        "formula": "Cr", "stoich": {"Cr": 1},
        "cod_id": "9008531", "spg_nums": [229],
        "tags": ["metal", "bcc", "element_seed"],
    },
    "Zn": {
        "tier": "T4", "phase": "hcp", "absorber": "Zn",
        "formula": "Zn", "stoich": {"Zn": 1},
        "cod_id": "9008522", "spg_nums": [194],
        "tags": ["metal", "hcp", "element_seed"],
    },
    "Mo": {
        "tier": "T4", "phase": "bcc", "absorber": "Mo",
        "formula": "Mo", "stoich": {"Mo": 1},
        "cod_id": "9008543", "spg_nums": [229],
        "tags": ["metal", "bcc", "element_seed"],
    },
    "Au": {
        "tier": "T4", "phase": "fcc", "absorber": "Au",
        "formula": "Au", "stoich": {"Au": 1},
        "cod_id": "9008463", "spg_nums": [225],
        "tags": ["metal", "fcc", "element_seed"],
    },
    # ---- P5-C: common oxide/hydroxide coverage with fixed COD IDs ----
    # Targets come from phase_pack.COMMON_PHASES missing_common_phases.
    # Prefer ambient-pressure/room-temperature experiments; exclude high-P,
    # high-T, or DFT entries. COD has no ambient PtO2, so high-pressure
    # beta-PtO2 is used and explicitly labelled.
    "FeO": {
        "tier": "P5C", "phase": "wuestite", "absorber": "Fe",
        "formula": "FeO", "stoich": {"Fe": 1, "O": 1},
        "cod_id": "1011169", "spg_nums": [225],
        "tags": ["oxide", "wuestite", "catalyst"],
    },
    "FeOOH": {
        "tier": "P5C", "phase": "goethite", "absorber": "Fe",
        "formula": "FeOOH", "stoich": {"Fe": 1, "O": 2, "H": 1},
        "cod_id": "9002158", "spg_nums": [62],
        "tags": ["hydroxide", "goethite", "catalyst"],
    },
    "PtO2": {
        "tier": "P5C", "phase": "beta-PtO2", "absorber": "Pt",
        "formula": "PtO2", "stoich": {"Pt": 1, "O": 2},
        "cod_id": "1008935", "spg_nums": [58],
        "tags": ["oxide", "platinum_dioxide", "beta", "catalyst"],
        "note": "COD has no ambient-pressure PtO2 structure; high-pressure beta-PtO2 is used (non-ambient phase).",
    },
    "Cr2O3": {
        "tier": "P5C", "phase": "eskolaite", "absorber": "Cr",
        "formula": "Cr2O3", "stoich": {"Cr": 2, "O": 3},
        "cod_id": "9014036", "spg_nums": [167],
        "tags": ["oxide", "eskolaite", "catalyst"],
    },
    "MnO": {
        "tier": "P5C", "phase": "manganosite", "absorber": "Mn",
        "formula": "MnO", "stoich": {"Mn": 1, "O": 1},
        "cod_id": "9006658", "spg_nums": [225],
        "tags": ["oxide", "manganosite", "catalyst"],
    },
    "MnO2": {
        "tier": "P5C", "phase": "pyrolusite", "absorber": "Mn",
        "formula": "MnO2", "stoich": {"Mn": 1, "O": 2},
        "cod_id": "9009081", "spg_nums": [136],
        "tags": ["oxide", "pyrolusite", "catalyst"],
    },
    "Mn3O4": {
        "tier": "P5C", "phase": "hausmannite", "absorber": "Mn",
        "formula": "Mn3O4", "stoich": {"Mn": 3, "O": 4},
        "cod_id": "1514120", "spg_nums": [141],
        "tags": ["oxide", "hausmannite", "spinel", "catalyst"],
    },
    "ZnO": {
        "tier": "P5C", "phase": "zincite", "absorber": "Zn",
        "formula": "ZnO", "stoich": {"Zn": 1, "O": 1},
        "cod_id": "9004178", "spg_nums": [186],
        "tags": ["oxide", "zincite", "catalyst"],
    },
    "MoO2": {
        "tier": "P5C", "phase": "tugarinovite", "absorber": "Mo",
        "formula": "MoO2", "stoich": {"Mo": 1, "O": 2},
        "cod_id": "9009090", "spg_nums": [14],
        "tags": ["oxide", "tugarinovite", "catalyst"],
    },
    "MoO3": {
        "tier": "P5C", "phase": "molybdite", "absorber": "Mo",
        "formula": "MoO3", "stoich": {"Mo": 1, "O": 3},
        "cod_id": "9009669", "spg_nums": [62],
        "tags": ["oxide", "molybdite", "catalyst"],
    },
    "RuO2": {
        "tier": "P5C", "phase": "rutile", "absorber": "Ru",
        "formula": "RuO2", "stoich": {"Ru": 1, "O": 2},
        "cod_id": "9007541", "spg_nums": [136],
        "tags": ["oxide", "rutile", "catalyst"],
    },
    "Rh2O3": {
        "tier": "P5C", "phase": "orthorhombic-II", "absorber": "Rh",
        "formula": "Rh2O3", "stoich": {"Rh": 2, "O": 3},
        "cod_id": "1544346", "spg_nums": [60],
        "tags": ["oxide", "corundum", "catalyst"],
    },
    "PdO": {
        "tier": "P5C", "phase": "palladinite", "absorber": "Pd",
        "formula": "PdO", "stoich": {"Pd": 1, "O": 1},
        "cod_id": "1009031", "spg_nums": [131],
        "tags": ["oxide", "palladinite", "catalyst"],
    },
    "Ag2O": {
        "tier": "P5C", "phase": "cuprite", "absorber": "Ag",
        "formula": "Ag2O", "stoich": {"Ag": 2, "O": 1},
        "cod_id": "1010486", "spg_nums": [224],
        "tags": ["oxide", "cuprite", "catalyst"],
    },
    "IrO2": {
        "tier": "P5C", "phase": "rutile", "absorber": "Ir",
        "formula": "IrO2", "stoich": {"Ir": 1, "O": 2},
        "cod_id": "2101854", "spg_nums": [136],
        "tags": ["oxide", "rutile", "catalyst"],
    },
    "Au2O3": {
        "tier": "P5C", "phase": "gold_oxide", "absorber": "Au",
        "formula": "Au2O3", "stoich": {"Au": 2, "O": 3},
        "cod_id": "2105390", "spg_nums": [43],
        "tags": ["oxide", "gold_oxide", "catalyst"],
    },
    "UO2": {
        "tier": "P5C", "phase": "uraninite", "absorber": "U",
        "formula": "UO2", "stoich": {"U": 1, "O": 2},
        "cod_id": "9009049", "spg_nums": [225],
        "tags": ["oxide", "uraninite", "catalyst"],
    },
    "U3O8": {
        "tier": "P5C", "phase": "alpha-U3O8", "absorber": "U",
        "formula": "U3O8", "stoich": {"U": 3, "O": 8},
        "cod_id": "2310519", "spg_nums": [21],
        "tags": ["oxide", "triuranium_octoxide", "catalyst"],
    },
}

# Backward-compatible names for reports/scripts.
TARGETS = VERIFIED_TARGETS


# ======================================================================
# Formula parsing
# ======================================================================
_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_formula(formula: str) -> dict[str, float]:
    """Parse a formula into ``{element: count}``, supporting parentheses and decimals.

    Examples: ``Fe2O3``, ``Fe2 O3``, ``Ni(OH)2``, ``Al0.34 Ca0.66``.
    """
    text = str(formula or "").strip()
    if not text or text.lower() in ("?", "none", "n/a"):
        return {}
    out: dict[str, float] = {}

    def add_group(chunk: str, multiplier: float = 1.0) -> None:
        i, n = 0, len(chunk)
        while i < n:
            ch = chunk[i]
            if ch == "(":
                depth, j = 1, i + 1
                while j < n and depth:
                    if chunk[j] == "(":
                        depth += 1
                    elif chunk[j] == ")":
                        depth -= 1
                    j += 1
                inner = chunk[i + 1:j - 1]
                m = re.match(r"\d*\.?\d*", chunk[j:])
                num = m.group(0) if m else ""
                add_group(inner, multiplier * (float(num) if num else 1.0))
                i = j + len(num)
            elif ch.isupper():
                m = _ELEMENT_RE.match(chunk, i)
                if not m:
                    i += 1
                    continue
                el = m.group(1).capitalize()
                num = m.group(2)
                out[el] = out.get(el, 0.0) + (
                    float(num) if num else 1.0) * multiplier
                i = m.end()
            else:
                i += 1

    add_group(text)
    return out


def formula_matches(expected: str, actual: str,
                    tolerance: float = 0.05) -> tuple[bool, str]:
    """Compare element sets and normalized stoichiometry; return ``(ok, detail)``."""
    tf = parse_formula(expected)
    cf = parse_formula(actual)
    if not tf:
        return False, f"Cannot parse target formula: {expected!r}"
    if not cf:
        return False, f"Cannot parse CIF formula: {actual!r}"
    if set(tf) != set(cf):
        return False, f"Element sets differ: target {sorted(tf)} vs CIF {sorted(cf)}"
    t_sum = sum(tf.values())
    c_sum = sum(cf.values())
    if t_sum <= 0 or c_sum <= 0:
        return False, "Formula total is zero"
    diffs = []
    for el in sorted(tf):
        target_ratio = tf[el] / t_sum
        actual_ratio = cf[el] / c_sum
        if abs(target_ratio - actual_ratio) > tolerance:
            diffs.append(
                f"{el}: target {target_ratio:.4f} vs CIF {actual_ratio:.4f}")
    if diffs:
        return False, "Stoichiometry mismatch: " + "; ".join(diffs)
    return True, "Stoichiometry matches"


# ======================================================================
# CIF physical validation
# ======================================================================
def _cif_text(value) -> str:
    """Strip outer CIF quotes while preserving internal Hall-symbol quotes."""
    if value is None:
        return ""
    try:
        import gemmi
        return str(gemmi.cif.as_string(value)).strip()
    except Exception:
        return str(value).strip()


def get_spg_number(block) -> int | None:
    """Read the IT space-group number from a CIF block, preferring IT number then H-M/Hall."""
    try:
        import gemmi
    except ImportError:
        return None

    for tag in ("_space_group_IT_number",
                "_symmetry_Int_Tables_number"):
        raw = block.find_value(tag)
        if raw is not None:
            try:
                return int(float(_cif_text(raw)))
            except (TypeError, ValueError):
                pass

    for tag in ("_space_group_name_H-M_alt",
                "_symmetry_space_group_name_H-M",
                "_space_group_name_H-M_ref"):
        name = _cif_text(block.find_value(tag))
        if name:
            sg = gemmi.find_spacegroup_by_name(name)
            if sg is not None:
                return int(sg.number)

    for tag in ("_space_group_name_Hall",
                "_symmetry_space_group_name_Hall"):
        hall = _cif_text(block.find_value(tag))
        if hall:
            sg = gemmi.find_spacegroup_by_name(hall)
            if sg is not None:
                return int(sg.number)
            for candidate in gemmi.spacegroup_table():
                if str(candidate.hall).strip().lower() == hall.lower():
                    return int(candidate.number)
    return None


def verify_cif(path: str | Path, name: str,
               tolerance: float = 0.05) -> dict:
    """Validate whether a CIF is a real source for the target phase.

    Returns ``{ok, code, reason, sha256, spg, formula, parsed}`` without
    raising, for batch reporting.
    """
    target = VERIFIED_TARGETS[name]
    path = Path(path)
    result = {
        "ok": False, "code": "", "reason": "", "sha256": "",
        "spg": None, "formula": "", "path": str(path), "parsed": None,
    }
    if not path.is_file():
        result.update(code="cif_missing", reason=f"CIF does not exist: {path}")
        return result
    if is_generated_cif(path):
        result.update(code="generated_cif_not_allowed",
                      reason=f"{path.name}: generated CIFs must not enter the phase pack")
        return result

    try:
        parsed = phase_pack.parse_cif(path)
    except phase_pack.PhasePackError as exc:
        result.update(code=exc.code, reason=exc.detail)
        return result

    try:
        import gemmi
        doc = gemmi.cif.read(str(path))
        block = doc.sole_block() if len(doc) == 1 else doc[0]
    except Exception as exc:
        result.update(code="cif_parse_failed", reason=f"{path.name}: {exc}")
        return result

    formula = _cif_text(block.find_value("_chemical_formula_sum"))
    if not formula:
        result.update(code="missing_formula_sum",
                      reason=f"{path.name}: missing _chemical_formula_sum; cannot verify stoichiometry")
        return result

    ok, detail = formula_matches(target["formula"], formula, tolerance)
    if not ok:
        result.update(code="composition_mismatch",
                      reason=f"{path.name}: {detail}")
        return result

    spg = get_spg_number(block)
    if spg is None:
        result.update(code="spg_unreadable",
                      reason=f"{path.name}: cannot read IT space-group number")
        return result
    if spg not in target["spg_nums"]:
        result.update(code="spg_mismatch",
                      reason=f"{path.name}: space group #{spg} is not in target "
                             f"{target['spg_nums']}")
        return result

    if target["absorber"] not in parsed["absorber_elements"]:
        result.update(code="absorber_missing",
                      reason=f"{path.name}: missing target absorber element "
                             f"{target['absorber']}")
        return result
    if not parsed["default_absorber_sites"]:
        result.update(code="absorber_site_missing",
                      reason=f"{path.name}: target absorber has no parseable site")
        return result

    result.update(
        ok=True, code="ok",
        reason=f"spg=#{spg} {detail} sites="
               f"{','.join(parsed['default_absorber_sites'])}",
        sha256=sha256_file(path), spg=spg, formula=formula, parsed=parsed,
    )
    return result


# ======================================================================
# Cache and download
# ======================================================================
def _cache_candidates(cache_dir: Path, name: str, cod_id: str) -> list[Path]:
    return [
        cache_dir / f"{name}_COD_{cod_id}.cif",
        cache_dir / f"COD_{cod_id}.cif",
    ]


def _quarantine(cache_dir: Path, path: Path) -> Path:
    """Move a failed cache file to ``_rejected/`` so offline runs stay clean."""
    rejected = cache_dir / "_rejected"
    rejected.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(path)[:12] if path.is_file() else "missing"
    target = rejected / f"{path.name}.{digest}.rejected"
    try:
        os.replace(path, target)
    except OSError:
        pass
    return target


def _download_cif(cod_id: str, dest: Path, *,
                  timeout: float = 30.0, retries: int = 3) -> tuple[bool, str]:
    """Download a raw COD CIF to ``dest`` atomically; return ``(ok, url/reason)``."""
    if not _COD_ID_RE.match(str(cod_id)):
        return False, f"Invalid COD ID: {cod_id!r}"
    url = COD_DOWNLOAD_URL.format(cod_id=cod_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    context = ssl.create_default_context()
    headers = {"User-Agent": USER_AGENT, "Accept": "chemical/x-cif,text/plain,*/*"}

    last_error = ""
    for attempt in range(1, max(1, retries) + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(
                    request, timeout=timeout, context=context) as response:
                data = response.read()
            if not data or b"data_" not in data:
                last_error = "Response is not a valid CIF (missing data_ block)"
            else:
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                return True, url
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code in (400, 403, 404):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        if attempt < retries:
            time.sleep(1.5 * attempt)
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False, f"{url}: {last_error}"


def acquire_target(name: str, *, cache_dir: Path, online: bool,
                   force: bool = False, timeout: float = 30.0,
                   retries: int = 3,
                   tolerance: float = 0.05) -> dict:
    """Fetch and validate a target CIF, reusing valid cache unless ``online`` is set."""
    target = VERIFIED_TARGETS[name]
    cod_id = target["cod_id"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    existing = next(
        (p for p in _cache_candidates(cache_dir, name, cod_id) if p.is_file()),
        None)
    if existing is not None and not force:
        check = verify_cif(existing, name, tolerance)
        if check["ok"]:
            return {
                "ok": True, "status": "cached", "path": existing,
                "source_url": COD_DOWNLOAD_URL.format(cod_id=cod_id),
                "check": check, "rejected": None,
            }
        if not online:
            return {
                "ok": False, "status": "cache_invalid", "path": existing,
                "source_url": COD_DOWNLOAD_URL.format(cod_id=cod_id),
                "check": check, "rejected": None,
                "reason": f"Cache validation failed: {check['code']} - {check['reason']}",
            }
        rejected = _quarantine(cache_dir, existing)
    else:
        rejected = None

    if not online:
        return {
            "ok": False, "status": "offline_miss", "path": None,
            "source_url": COD_DOWNLOAD_URL.format(cod_id=cod_id),
            "check": None, "rejected": rejected,
            "reason": f"Offline and no valid cache: {name} COD:{cod_id}",
        }

    final = cache_dir / f"{name}_COD_{cod_id}.cif"
    downloaded, detail = _download_cif(
        cod_id, final, timeout=timeout, retries=retries)
    if not downloaded:
        return {
            "ok": False, "status": "download_failed", "path": None,
            "source_url": COD_DOWNLOAD_URL.format(cod_id=cod_id),
            "check": None, "rejected": rejected, "reason": detail,
        }

    check = verify_cif(final, name, tolerance)
    if not check["ok"]:
        rejected = _quarantine(cache_dir, final)
        return {
            "ok": False, "status": "verify_failed", "path": final,
            "source_url": detail, "check": check, "rejected": rejected,
            "reason": f"{check['code']} — {check['reason']}",
        }
    return {
        "ok": True, "status": "downloaded", "path": final,
        "source_url": detail, "check": check, "rejected": rejected,
    }


# ======================================================================
# Phase-pack import
# ======================================================================
def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError):
        return path.resolve().as_posix()


def _existing_entry(pack_root: Path, cod_id: str) -> dict | None:
    manifest_path = pack_root / phase_pack.MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = phase_pack.load_manifest(pack_root)
    except phase_pack.PhasePackError:
        return None
    for entry in manifest.get("entries", []):
        if (str(entry.get("source", "")).lower() == "cod"
                and str(entry.get("id")) == str(cod_id)):
            return entry
    return None


def import_target(name: str, cif_path: Path, *, pack_root: Path,
                  source_url: str, replace: bool = False) -> dict:
    """Import a validated CIF into the phase pack without writing motifs."""
    target = VERIFIED_TARGETS[name]
    meta = {
        "source": "COD",
        "id": target["cod_id"],
        "formula": target["formula"],
        "experimental": True,
        "model_level": "crystal_cif",
        # Target names such as Fe2O3 go into tags for phase_coverage matching;
        # they do not drive automatic phase selection.
        "tags": list(dict.fromkeys([name] + list(target["tags"]))),
        "notes": (
            f"{target['tier']} {target['phase']}; "
            f"COD:{target['cod_id']}; source_url={source_url}"
            + (f"; {target['note']}" if target.get("note") else "")
        ),
    }
    return phase_pack.import_cif(
        cif_path, pack_root, meta=meta, replace=replace,
        added_by="tools/cif_crawler.py")


# ======================================================================
# CLI
# ======================================================================
def _select_targets(args) -> list[str]:
    selected: list[str] = []
    if args.all:
        selected.extend(VERIFIED_TARGETS)
    if args.t3:
        selected.extend(n for n, t in VERIFIED_TARGETS.items()
                        if t["tier"] == "T3")
    if args.t4:
        selected.extend(n for n, t in VERIFIED_TARGETS.items()
                        if t["tier"] == "T4")
    if getattr(args, "p5c", False):
        selected.extend(n for n, t in VERIFIED_TARGETS.items()
                        if t["tier"] == "P5C")
    if args.target:
        lowered = {n.lower(): n for n in VERIFIED_TARGETS}
        for raw in args.target:
            name = lowered.get(str(raw).strip().lower())
            if name is None:
                raise SystemExit(
                    f"Unknown target {raw!r}; available targets: "
                    f"{', '.join(sorted(VERIFIED_TARGETS))}")
            selected.append(name)
    # Deduplicate while preserving target-table order for stable reports.
    order = {name: i for i, name in enumerate(VERIFIED_TARGETS)}
    return sorted(dict.fromkeys(selected), key=lambda n: order[n])


def _print_list() -> None:
    print(f"{'NAME':10s} {'TIER':5s} {'ABS':4s} {'COD_ID':9s} "
          f"{'SPG':5s} PHASE")
    for name, target in VERIFIED_TARGETS.items():
        spg = ",".join(f"#{n}" for n in target["spg_nums"])
        print(f"{name:10s} {target['tier']:5s} {target['absorber']:4s} "
              f"{target['cod_id']:9s} {spg:5s} {target['phase']}")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, ensure_ascii=False, indent=2)
               + "\n").encode("utf-8")
    if path.is_file() and path.read_bytes() == payload:
        return
    # Normalize to LF for byte-identical build artefacts across platforms.
    with path.open("wb") as fh:
        fh.write(payload)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build-time COD CIF fetching and phase-pack import (runtime stays offline)")
    parser.add_argument("--target", action="append", default=None,
                        help="Target name, repeatable, for example --target Fe2O3")
    parser.add_argument("--t3", action="store_true", help="All T3 targets")
    parser.add_argument("--t4", action="store_true", help="All T4 targets")
    parser.add_argument("--p5c", action="store_true",
                        help="All P5-C common-phase targets")
    parser.add_argument("--all", action="store_true", help="All targets")
    parser.add_argument("--list", action="store_true", help="List targets and exit")
    parser.add_argument("--online", action="store_true",
                        help="Allow online downloads; default uses only local cache")
    parser.add_argument("--offline", action="store_true",
                        help="Explicitly declare offline mode (default; exclusive with --online)")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE),
                        help="Raw CIF cache directory (default data/cif_raw)")
    parser.add_argument("--pack", default=str(phase_pack.PACK_ROOT),
                        help="Phase-pack root directory")
    parser.add_argument("--report", default=str(DEFAULT_REPORT),
                        help="Build-time crawl report JSON path")
    parser.add_argument("--index", default=None,
                        help="phase_index.json output path (written only for the main pack by default)")
    parser.add_argument("--coverage", default=None,
                        help="phase_coverage.json output path (written only for the main pack by default)")
    parser.add_argument("--no-index", action="store_true",
                        help="Do not rebuild phase_index/phase_coverage (for tests)")
    parser.add_argument("--force", action="store_true",
                        help="Ignore cache and force download (requires --online)")
    parser.add_argument("--replace", action="store_true",
                        help="Explicitly replace phase-pack entry when sha256 differs for the same COD ID")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fetch/validate only; do not write the phase pack")
    parser.add_argument("--json", action="store_true",
                        help="Print report JSON to stdout")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="Per-download timeout in seconds (default 30)")
    parser.add_argument("--retries", type=int, default=3,
                        help="Download retry count (default 3)")
    parser.add_argument("--composition-tolerance", type=float, default=0.05,
                        help="Stoichiometry tolerance (default 0.05 = 5%%)")
    args = parser.parse_args(argv)

    if args.list:
        _print_list()
        return 0
    if args.online and args.offline:
        parser.error("--online and --offline cannot be used together")
    if args.force and not args.online:
        parser.error("--force requires --online")

    selected = _select_targets(args)
    if not selected:
        parser.error("Specify --target/--t3/--t4/--all, or use --list")

    cache_dir = Path(args.cache)
    pack_root = Path(args.pack)
    report_path = Path(args.report)
    is_default_pack = pack_root.resolve() == phase_pack.PACK_ROOT.resolve()
    index_path = (Path(args.index) if args.index
                  else (phase_pack.INDEX_PATH if is_default_pack else None))
    coverage_path = (Path(args.coverage) if args.coverage
                     else (phase_pack.COVERAGE_PATH
                           if is_default_pack else None))

    results: dict[str, dict] = {}
    failures = 0
    for name in selected:
        target = VERIFIED_TARGETS[name]
        acquired = acquire_target(
            name, cache_dir=cache_dir, online=args.online,
            force=args.force, timeout=args.timeout, retries=args.retries,
            tolerance=args.composition_tolerance)
        row = {
            "tier": target["tier"],
            "absorber": target["absorber"],
            "phase": target["phase"],
            "cod_id": target["cod_id"],
            "spg_nums": list(target["spg_nums"]),
            "status": acquired["status"],
            "source_url": acquired.get("source_url"),
            "cache_file": (_rel(acquired["path"])
                           if acquired.get("path") else None),
            "rejected_file": (_rel(acquired["rejected"])
                              if acquired.get("rejected") else None),
            "reason": acquired.get("reason", ""),
        }
        if acquired.get("check"):
            check = acquired["check"]
            row.update({
                "spg": check.get("spg"),
                "formula": check.get("formula"),
                "cif_sha256": check.get("sha256"),
                "absorber_sites": (check.get("parsed") or {}).get(
                    "default_absorber_sites", []),
            })

        if acquired["ok"] and not args.dry_run:
            existing = _existing_entry(pack_root, target["cod_id"])
            try:
                entry = import_target(
                    name, acquired["path"], pack_root=pack_root,
                    source_url=acquired["source_url"],
                    replace=args.replace)
            except phase_pack.PhasePackError as exc:
                row.update(status="import_failed",
                           reason=f"{exc.code}: {exc.detail}")
                failures += 1
            else:
                same = (existing is not None
                        and existing.get("cif_sha256") == entry["cif_sha256"])
                row.update(
                    status="already_present" if same else "imported",
                    pack_entry={
                        "source": entry["source"],
                        "id": entry["id"],
                        "cif_path": entry["cif_path"],
                        "cif_sha256": entry["cif_sha256"],
                    })
        elif acquired["ok"] and args.dry_run:
            row["status"] = "verified"
        else:
            failures += 1

        results[name] = row
        marker = "ok" if row["status"] in (
            "imported", "already_present", "verified", "cached") else "FAIL"
        print(f"[{marker}] {name:10s} COD:{target['cod_id']} "
              f"spg={row.get('spg')} status={row['status']} "
              f"sha={(row.get('cif_sha256') or '')[:12]}")
        if row.get("reason"):
            print(f"       {row['reason']}")

    if (not args.dry_run and not args.no_index
            and index_path is not None and coverage_path is not None
            and any(r["status"] in ("imported", "already_present")
                    for r in results.values())):
        try:
            index = phase_pack.build_index(pack_root, out_path=index_path)
            coverage = phase_pack.build_coverage(
                pack_root, index=index, out_path=coverage_path)
            print(f"[index] entries={index['summary']['entries']} "
                  f"verified={index['summary']['verified_cif']} "
                  f"elements={len(index['summary']['elements_covered'])}/"
                  f"{index['summary']['elements_total']}")
            print("[coverage] verified=" + ",".join(
                coverage["summary"]["verified_elements"]))
        except phase_pack.PhasePackError as exc:
            print(f"[index] FAILED: {exc}", file=sys.stderr)
            failures += 1

    report = {
        "schema_version": 1,
        "generated_by": "tools/cif_crawler.py",
        "online": bool(args.online),
        "dry_run": bool(args.dry_run),
        "pack_root": _rel(pack_root),
        "cache_root": _rel(cache_dir),
        "targets": results,
        "summary": {
            "selected": len(selected),
            "imported": sum(1 for r in results.values()
                            if r["status"] == "imported"),
            "already_present": sum(
                1 for r in results.values()
                if r["status"] == "already_present"),
            "failed": sum(1 for r in results.values()
                          if r["status"] not in (
                              "imported", "already_present", "verified",
                              "cached")),
        },
    }
    if not args.dry_run or args.report:
        _write_json(report_path, report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
