#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cif_crawler.py - Automated crystal structure (CIF) and XAS standard-spectrum fetcher.

Key features:
1. Multi-source fallback chain: Local Cache -> COD (experimental) -> MP-API / AFLOW (theoretical fallback).
2. Catalytic polymorph disambiguation: preferred space groups for common catalytic phases.
3. CIF quality verification: validates coordinates, cell parameters, and occupancies with gemmi.
4. Direct target fetching: ``--known-cod-id`` for exact phase ingestion.
5. T5 XAS standard loop: downloads metal-foil reference spectra (.dat / .xdi) from IIT Lytle / Larch sources.
"""

import os
import sys
import json
import re
import ssl
import math
import time
import shutil
import argparse
import logging
import statistics
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import requests
import urllib3
from requests.adapters import HTTPAdapter


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import xafs  # noqa: E402,F401


try:
    import gemmi
    HAS_GEMMI = True
except ImportError:
    HAS_GEMMI = False


try:
    from larch.xafs import standard_foil
    HAS_LARCH = True
except ImportError:
    HAS_LARCH = False


try:
    from structure_lib import import_cif as sl_import_cif, register as sl_register
    from structure_lib import XAFSConfigError, XAFSDataError
    import structure_lib as sl_mod
    HAS_STRUCTURE_LIB = True
except ImportError:
    HAS_STRUCTURE_LIB = False


try:
    from absorber import ABSORBERS
    HAS_ABSORBER = True
except ImportError:
    HAS_ABSORBER = False



BASE_DATA_DIR = ROOT_DIR / "data"
CIF_RAW_DIR = BASE_DATA_DIR / "cif_raw"
STANDARDS_DIR = BASE_DATA_DIR / "standards_raw"
STRUCTURE_LIB_DIR = ROOT_DIR / "_structure_lib"
STANDARDS_LIB_DIR = ROOT_DIR / "_standards_lib"
INDEX_FILE = BASE_DATA_DIR / "cif_crawler_index.json"


def _index_path(path: Path) -> str:
    """Prefer repository-relative paths in the index to avoid baking machine-specific absolute paths into the data contract."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return resolved.as_posix()

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Catalysis-CIF-Crawler/2.0"
}

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)








VERIFIED_TARGETS = {

    "Fe2O3":   {"tier": "T3", "phase": "hematite",     "absorber": "Fe", "elements": ["Fe", "O"],     "stoich": {"Fe": 2, "O": 3}, "cod_id": "1011240", "spg_nums": [167]},
    "Fe3O4":   {"tier": "T3", "phase": "magnetite",    "absorber": "Fe", "elements": ["Fe", "O"],     "stoich": {"Fe": 3, "O": 4}, "cod_id": "1010369", "spg_nums": [227], "absorber_fract": [0.625, 0.625, 0.625]},
    "CoO":     {"tier": "T3", "phase": "rocksalt",     "absorber": "Co", "elements": ["Co", "O"],     "stoich": {"Co": 1, "O": 1}, "cod_id": "1533087", "spg_nums": [225]},
    "Co3O4":   {"tier": "T3", "phase": "spinel",       "absorber": "Co", "elements": ["Co", "O"],     "stoich": {"Co": 3, "O": 4}, "cod_id": "9005888", "spg_nums": [227], "absorber_fract": [0.125, 0.125, 0.125]},
    "NiO":     {"tier": "T3", "phase": "bunsenite",    "absorber": "Ni", "elements": ["Ni", "O"],     "stoich": {"Ni": 1, "O": 1}, "cod_id": "1010093", "spg_nums": [225]},
    "Ni(OH)2": {"tier": "T3", "phase": "theophrastite","absorber": "Ni", "elements": ["Ni", "O", "H"], "stoich": {"Ni": 1, "O": 2, "H": 2}, "cod_id": "1548811", "spg_nums": [164]},
    "CuO":     {"tier": "T3", "phase": "tenorite",     "absorber": "Cu", "elements": ["Cu", "O"],     "stoich": {"Cu": 1, "O": 1}, "cod_id": "1011148", "spg_nums": [15]},
    "Cu2O":    {"tier": "T3", "phase": "cuprite",      "absorber": "Cu", "elements": ["Cu", "O"],     "stoich": {"Cu": 2, "O": 1}, "cod_id": "1010941", "spg_nums": [224]},
    "CeO2":    {"tier": "T3", "phase": "fluorite",     "absorber": "Ce", "elements": ["Ce", "O"],     "stoich": {"Ce": 1, "O": 2}, "cod_id": "1562989", "spg_nums": [225]},


    "Mn":      {"tier": "T4", "phase": "alpha-Mn",     "absorber": "Mn", "elements": ["Mn"],           "stoich": {"Mn": 1}, "cod_id": "9008589", "spg_nums": [217], "absorber_fract": [0.0, 0.0, 0.0]},
    "Ru":      {"tier": "T4", "phase": "hcp",          "absorber": "Ru", "elements": ["Ru"],           "stoich": {"Ru": 1}, "cod_id": "9008513", "spg_nums": [194]},
    "Rh":      {"tier": "T4", "phase": "fcc",          "absorber": "Rh", "elements": ["Rh"],           "stoich": {"Rh": 1}, "cod_id": "9008482", "spg_nums": [225]},
    "Pd":      {"tier": "T4", "phase": "fcc",          "absorber": "Pd", "elements": ["Pd"],           "stoich": {"Pd": 1}, "cod_id": "9008478", "spg_nums": [225]},
    "Ag":      {"tier": "T4", "phase": "fcc",          "absorber": "Ag", "elements": ["Ag"],           "stoich": {"Ag": 1}, "cod_id": "9008459", "spg_nums": [225]},
    "Ir":      {"tier": "T4", "phase": "fcc",          "absorber": "Ir", "elements": ["Ir"],           "stoich": {"Ir": 1}, "cod_id": "9008470", "spg_nums": [225]},
    "Ce":      {"tier": "T4", "phase": "fcc",          "absorber": "Ce", "elements": ["Ce"],           "stoich": {"Ce": 1}, "cod_id": "9010987", "spg_nums": [225]},
    "U":       {"tier": "T4", "phase": "alpha-U",      "absorber": "U",  "elements": ["U"],            "stoich": {"U": 1},  "cod_id": "1527120", "spg_nums": [63]},
}




LEGACY_ARTIFACTS = {
    "Fe2O3":   {"motif_ids": ["hematite_cod"],     "raw_cifs": []},
    "Fe3O4":   {"motif_ids": ["fefeo"],            "raw_cifs": []},
    "CoO":     {"motif_ids": ["coo_rocksalt"],     "raw_cifs": ["CoO_COD_1528838.cif", "CoO_cod1528838.cif"]},
    "Co3O4":   {"motif_ids": ["cocoo", "co3o4_tet"], "raw_cifs": ["Co3O4_COD_1526734.cif"]},
    "NiO":     {"motif_ids": ["nio_rocksalt"],     "raw_cifs": []},
    "Ni(OH)2": {"motif_ids": ["ninioh", "ni_oh2_brucite"], "raw_cifs": []},
    "CuO":     {"motif_ids": ["cuo_tenorite"],     "raw_cifs": []},
    "Cu2O":    {"motif_ids": ["cu2o_cuprite"],     "raw_cifs": ["Cu2O_COD_1000063.cif"]},
    "CeO2":    {"motif_ids": ["ceo2_fluorite"],    "raw_cifs": []},
    "Mn":      {"motif_ids": ["mnmn"],             "raw_cifs": ["Mn_COD_1534895.cif", "Mn_cod1534895.cif", "COD_1534895.cif"]},
    "Ru":      {"motif_ids": ["ruru"],             "raw_cifs": ["Ru_COD_1534914.cif", "COD_1534914.cif"]},
    "Rh":      {"motif_ids": ["rhrh"],             "raw_cifs": ["Rh_COD_1534917.cif", "COD_1534917.cif"]},
    "Pd":      {"motif_ids": ["pdpd"],             "raw_cifs": ["Pd_COD_1011104.cif", "COD_1011104.cif"]},
    "Ag":      {"motif_ids": ["agag"],             "raw_cifs": ["Ag_COD_1100136.cif"]},
    "Ir":      {"motif_ids": ["irir"],             "raw_cifs": ["Ir_COD_1534947.cif", "COD_1534947.cif"]},
    "Ce":      {"motif_ids": ["cece"],             "raw_cifs": ["Ce_COD_1533274.cif", "COD_1533274.cif"]},
    "U":       {"motif_ids": ["uu"],               "raw_cifs": []},
}


TARGETS_T5_ELEMENTS = [
    "Cr", "Mn", "Zn", "Mo", "Ru", "Rh",
    "Pd", "Ag", "Ir", "Au", "Ce", "U"
]



_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_formula(formula: str) -> dict[str, float]:
    """Parse a chemical formula string into an ``{element: count}`` dictionary.

        Supports forms such as ``Fe2O3``, ``Fe2 O3``, ``Al0.34 Ca0.6``, and parenthesized
        formulas like ``Ni(OH)2`` and ``Ca(OH)2``.
    """
    formula = formula.strip()
    if not formula or formula.lower() in ("?", "none", "n/a"):
        return {}

    out: dict[str, float] = {}

    def add_group(text: str, multiplier: float = 1.0) -> None:
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch == "(":
                depth, j = 1, i + 1
                while j < n and depth:
                    if text[j] == "(":
                        depth += 1
                    elif text[j] == ")":
                        depth -= 1
                    j += 1
                inner = text[i + 1:j - 1]
                m = re.match(r"\d*\.?\d*", text[j:])
                num = m.group(0) if m else ""
                add_group(inner, multiplier * (float(num) if num else 1.0))
                i = j + len(num)
            elif ch.isupper():
                m = _ELEMENT_RE.match(text, i)
                if not m:
                    i += 1
                    continue
                el = m.group(1).capitalize()
                num = m.group(2)
                out[el] = out.get(el, 0.0) + (float(num) if num else 1.0) * multiplier
                i = m.end()
            else:
                i += 1

    add_group(formula)
    return out


def formula_matches(target_formula: str, cif_formula: str) -> bool:
    """Check whether a CIF chemical formula matches the target formula (same elements and stoichiometry).
        For example, target ``"Fe2O3"`` matches CIF ``"Fe2 O3"`` but not ``"Fe3O4"``.
    """
    tf = parse_formula(target_formula)
    cf = parse_formula(cif_formula)
    if not tf or not cf:
        return False
    if set(tf.keys()) != set(cf.keys()):
        return False
    t_sum = sum(tf.values())
    c_sum = sum(cf.values())
    if t_sum == 0 or c_sum == 0:
        return False
    for k in tf:
        if abs(tf[k] / t_sum - cf[k] / c_sum) > 1e-6:
            return False
    return True



def _cif_text_value(raw: Optional[str]) -> str:
    """Strip outer lexical quotes from a CIF value while preserving internal double quotes.

        Example: ``'F m -3 m'`` -> ``F m -3 m``; ``'-P 3 2"'`` -> ``-P 3 2"``.
        Naive ``replace('"', '')`` would misclassify Hall symbol #164 as #162.
    """
    if raw is None:
        return ""
    if HAS_GEMMI:
        try:
            return gemmi.cif.as_string(raw).strip()
        except Exception:
            pass
    text = str(raw).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    return text.strip()


def get_spg_number(block) -> Optional[int]:
    """Parse the CIF space-group number (1-230).

        Precedence: IT number tag > Hermann-Mauguin symbol > Hall symbol lookup.
        Trailing/internal double quotes in Hall symbols are preserved; ``:R``/``:1``/``:2``
        extensions on H-M symbols are stripped prior to lookup.
    """
    if block is None or not HAS_GEMMI:
        return None


    for tag in ("_space_group_IT_number", "_symmetry_Int_Tables_number"):
        val = _cif_text_value(block.find_value(tag))
        if val.isdigit():
            num = int(val)
            if 1 <= num <= 230:
                return num


    for tag in ("_symmetry_space_group_name_H-M", "_space_group_name_H-M_alt"):
        hm = _cif_text_value(block.find_value(tag))
        if not hm:
            continue
        hm_core = re.sub(r"\s*:[A-Za-z0-9]+\s*$", "", hm).strip()
        for candidate in (hm, hm_core):
            if not candidate:
                continue
            try:
                spg = gemmi.SpaceGroup(candidate)
                if 1 <= spg.number <= 230:
                    return spg.number
            except Exception:
                pass


    for tag in ("_symmetry_space_group_name_Hall", "_space_group_name_Hall"):
        hall = _cif_text_value(block.find_value(tag))
        if not hall:
            continue
        try:
            spg = gemmi.SpaceGroup(hall)
            if 1 <= spg.number <= 230:
                return spg.number
        except Exception:
            pass
        for sg in gemmi.spacegroup_table():
            if sg.hall.strip() == hall:
                return sg.number

    return None


def verify_composition(block, expected_stoich: Dict[str, float],
                       rel_tol: float = 0.08) -> Tuple[bool, str]:
    """Strictly verify the CIF stoichiometry against the target formula to block wrong-phase entries.

        Uses ``_chemical_formula_sum`` first; if missing and ``gemmi`` is available, computes
        composition from the expanded full unit cell (never summing asymmetric-unit rows
        directly). Compares each element's atomic fraction with an 8% relative tolerance so
        phases such as FeO vs. Fe2O3 or CoO vs. Co3O4 cannot cross-pass.
    """
    if not expected_stoich:
        return True, "No stoichiometry expectation; skipped"

    formula_raw = block.find_value("_chemical_formula_sum") if block is not None else None
    actual: Dict[str, float] = {}
    source = "formula_sum"
    if formula_raw:
        actual = parse_formula(_cif_text_value(formula_raw))
    else:


        if not HAS_GEMMI or block is None:
            return False, "Cannot parse CIF composition (missing _chemical_formula_sum and gemmi unavailable)"
        try:
            st = gemmi.make_small_structure_from_block(block)
            all_sites = st.get_all_unit_cell_sites()
        except Exception as exc:
            return False, f"Cannot expand full-cell atom counts from CIF: {exc}"
        source = "expanded_cell"
        actual = {}
        for site in all_sites:
            sym = str(getattr(site, "type_symbol", "") or "").strip()
            m = re.match(r"([A-Z][a-z]?)", sym)
            if not m:
                continue
            el = m.group(1).capitalize()
            if el in ("H", "D"):
                continue
            occ = float(site.occ) if getattr(site, "occ", None) is not None else 1.0
            actual[el] = actual.get(el, 0.0) + occ

        if not actual:
            return False, "Cannot parse CIF composition (expanded_cell is empty)"

    if not actual:
        return False, f"Cannot parse CIF composition ({source} is empty)"

    expected_keys = set(expected_stoich)
    actual_keys = set(actual)
    if expected_keys != actual_keys:
        return False, f"Element sets differ: expected {sorted(expected_keys)}, actual {sorted(actual_keys)}"

    expected_total = sum(float(v) for v in expected_stoich.values())
    actual_total = sum(actual.values())
    if expected_total <= 0 or actual_total <= 0:
        return False, "Stoichiometry total is invalid"

    for el in sorted(expected_keys):
        expected_frac = float(expected_stoich[el]) / expected_total
        actual_frac = actual[el] / actual_total
        if abs(expected_frac - actual_frac) > rel_tol:
            return False, (f"{el} stoichiometry deviation too large: expected {expected_frac:.3f}, "
                           f"actual {actual_frac:.3f} (source {source})")

    return True, (f"Stoichiometry matches ({source}): actual {actual} ~= expected "
                  f"{dict(expected_stoich)}")


def generate_safe_motif_id(formula: str, phase: str, cod_id: str) -> str:
    """Generate a unique motif identifier, e.g., ``fe2o3_hematite_cod_1011240``."""
    f_clean = re.sub(r"[^A-Za-z0-9]", "", str(formula)).lower()
    p_clean = re.sub(r"[^A-Za-z0-9]+", "_", str(phase)).strip("_").lower()
    return f"{f_clean}_{p_clean}_cod_{cod_id}"


def upsert_index(index_file: Path, new_entry_key: str, new_entry_val: dict) -> dict:
    """Atomically merge a single index entry so ``--t5`` and ``--t3`` runs do not overwrite each other.

        Reloads the current on-disk index before updating one key and replaces the file
        atomically via ``os.replace``, preserving T5 standard entries during CIF jobs and vice versa.
    """
    index_file = Path(index_file)
    current: dict = {}
    if index_file.exists():
        try:
            loaded = json.loads(index_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                current = loaded
        except Exception:

            corrupt = index_file.with_name(
                f"{index_file.name}.corrupt.{int(time.time())}")
            try:
                os.replace(index_file, corrupt)
                logging.warning(f"[Index] Corrupt index backed up to {corrupt.name}")
            except OSError:
                pass
            current = {}

    current[new_entry_key] = new_entry_val
    index_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = index_file.with_name(
        f"{index_file.name}.tmp.{os.getpid()}")
    tmp_file.write_text(
        json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_file, index_file)
    return current



class CIFValidator:
    """Validate CIF integrity and catalytic suitability using gemmi or text-based rules."""

    @staticmethod
    def validate_and_parse(cif_text: str) -> Tuple[bool, Optional[str], Optional[dict]]:
        """Validate a CIF file for lattice parameters, occupancy conflicts, and structural corruption.
                Returns ``(is_valid, error_msg, metadata)``.
        """
        if "data_" not in cif_text or "_cell_length_a" not in cif_text:
            return False, "Missing basic crystallographic CIF tags", None

        metadata = {"spg": None, "formula": None, "cell": {}}
        if HAS_GEMMI:
            try:
                doc = gemmi.cif.read_string(cif_text)
                block = doc.sole_block()


                a = float(block.find_value('_cell_length_a').split('(')[0])
                b = float(block.find_value('_cell_length_b').split('(')[0])
                c = float(block.find_value('_cell_length_c').split('(')[0])
                if min(a, b, c) <= 0.5:
                    return False, f"Abnormal cell parameters: a={a}, b={b}, c={c}", None
                metadata["cell"] = {"a": a, "b": b, "c": c}


                spg = block.find_value('_symmetry_space_group_name_H-M') or \
                      block.find_value('_space_group_name_H-M_alt')
                if spg:
                    metadata["spg"] = _cif_text_value(spg)


                formula = block.find_value('_chemical_formula_sum')
                if formula:
                    metadata["formula"] = _cif_text_value(formula)


                sites_x = block.find_values('_atom_site_fract_x')
                if not sites_x:
                    return False, "Missing atomic fractional-coordinate list", None

                return True, None, metadata
            except Exception as e:
                return False, f"gemmi parse error: {str(e)}", None
        else:

            return True, None, metadata



class CODClient:
    """Crystallography Open Database (COD) search and download client."""
    SEARCH_URL = "https://www.crystallography.net/cod/result"
    DOWNLOAD_URL = "https://www.crystallography.net/cod/{cod_id}.cif"

    @classmethod
    def download_by_id(cls, cod_id: str, dest_dir: Path, final_name: Optional[str] = None,
                       expected_formula: Optional[str] = None) -> Optional[Path]:
        """Download a CIF directly by COD ID (``--known-cod-id`` mechanism).

                When ``expected_formula`` is provided, cross-checks ``_chemical_formula_sum`` to
                prevent a misassigned ``fixed_cod_id`` from polluting the structure library.
        """
        out_path = dest_dir / (final_name or f"COD_{cod_id}.cif")


        if out_path.exists():
            try:
                valid, err, meta = CIFValidator.validate_and_parse(
                    out_path.read_text(encoding="utf-8"))
                if valid and (
                        not expected_formula
                        or (meta and meta.get("formula")
                            and formula_matches(expected_formula, meta["formula"]))):
                    logging.info(f"[COD] Reusing local CIF -> {out_path.name}")
                    return out_path
                if valid and expected_formula and not (meta or {}).get("formula"):
                    logging.warning(
                        f"[COD:{cod_id}] Local file lacks formula tag; redownloading for validation")
            except Exception:
                pass

        url = cls.DOWNLOAD_URL.format(cod_id=cod_id)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200 and "data_" in resp.text:
                valid, err, meta = CIFValidator.validate_and_parse(resp.text)
                if not valid:
                    logging.warning(f"[COD:{cod_id}] Validation failed: {err}")
                    return None

                if expected_formula:
                    cif_formula = (meta or {}).get("formula")
                    if not cif_formula:
                        logging.warning(
                            f"[COD:{cod_id}] Import refused: CIF lacks _chemical_formula_sum; "
                            f"cannot validate target formula {expected_formula}")
                        return None
                    if not formula_matches(expected_formula, cif_formula):
                        logging.warning(
                            f"[COD:{cod_id}] Import refused: formula mismatch "
                            f"(target {expected_formula}, CIF {cif_formula})")
                        return None
                    logging.info(
                        f"[COD:{cod_id}] Formula check passed: {cif_formula} ~= {expected_formula}")


                out_path = dest_dir / (final_name or f"COD_{cod_id}.cif")
                out_path.write_text(resp.text, encoding="utf-8")
                logging.info(f"[COD] Direct download succeeded -> {out_path.name}")
                return out_path
        except Exception as e:
            logging.error(f"[COD:{cod_id}] Download interrupted: {e}")
        return None

    @classmethod
    def query_and_fetch(cls, formula: str, preferred_spg: Optional[List[str]], dest_dir: Path) -> Optional[Path]:
        """Search COD by chemical formula and score candidates using preferred catalytic space groups.

                Fast-then-complete strategy:
                  1. Query COD JSON by absorbing element alone (smaller payload), matching formula client-side.
                  2. If unmatched, query by all elements combined (larger payload), then match formula client-side.
        """
        clean_formula = formula.strip()
        elements = [ch for ch in re.findall(r'[A-Z][a-z]?', clean_formula)]
        if not elements:
            return None
        absorber = elements[0]


        try:
            local_files = sorted(
                dest_dir.glob(f"{formula}_COD_*.cif"),
                key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            local_files = []
        for path in local_files:
            try:
                valid, err, meta = CIFValidator.validate_and_parse(
                    path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (valid and meta and meta.get("formula")
                    and formula_matches(clean_formula, meta["formula"])):
                logging.info(f"[COD] Reusing local CIF -> {path.name}")
                return path

        seen_ids: set = set()


        for cand in cls._search_json_single(absorber):
            if cand["cod_id"] in seen_ids:
                continue
            if formula_matches(clean_formula, cand["formula"]):
                seen_ids.add(cand["cod_id"])
                return cls._download_and_name(cand["cod_id"], formula, dest_dir)


        for cand in cls._search_json_multi(elements):
            if cand["cod_id"] in seen_ids:
                continue
            if formula_matches(clean_formula, cand["formula"]):
                seen_ids.add(cand["cod_id"])
                return cls._download_and_name(cand["cod_id"], formula, dest_dir)

        return None

    @classmethod
    def _download_and_name(cls, cod_id: str, formula: str, dest_dir: Path) -> Optional[Path]:
        """Download a CIF and save it with a formula-prefixed filename."""
        final_name = f"{formula}_COD_{cod_id}.cif"
        return cls.download_by_id(cod_id, dest_dir, final_name=final_name,
                                 expected_formula=formula)

    @staticmethod
    def _search_json_single(element: str, limit: int = 500) -> list[dict]:
        """Query COD JSON search API for a single element."""
        try:
            resp = requests.get(
                CODClient.SEARCH_URL,
                params={"formula": element, "format": "json", "n": limit},
                headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException:
            return []
        return CODClient._parse_json(resp.text)

    @classmethod
    def _search_json_multi(cls, elements: List[str]) -> list[dict]:
        """Query COD JSON search API for a multi-element combination."""
        params: dict = {"format": "json"}
        for i, el in enumerate(elements, start=1):
            params[f"el{i}"] = el
        try:
            resp = requests.get(cls.SEARCH_URL, params=params,
                                headers=HEADERS, timeout=60)
            resp.raise_for_status()
        except requests.RequestException:
            return []
        return cls._parse_json(resp.text)

    @staticmethod
    def _parse_json(text: str) -> list[dict]:
        """Parse JSON results returned by COD search queries."""
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        out: list[dict] = []
        for d in data:
            if not isinstance(d, dict):
                continue
            cod_id = d.get("file") or d.get("cod_id")
            if not cod_id:
                continue
            out.append({
                "cod_id": str(cod_id),
                "formula": d.get("formula", "") or "",
                "name": (d.get("commonname") or d.get("mineral")
                         or d.get("chemname") or d.get("formula") or ""),
            })
        return out



class AFLOWClient:
    """AFLOW AFLUX REST API fallback client (no API key required)."""
    AFLUX_ENDPOINT = "http://aflowlib.org/API/aflux/?"

    @classmethod
    def query_and_fetch(cls, formula: str, dest_dir: Path) -> Optional[Path]:

        elements = [ch for ch in re.findall(r'[A-Z][a-z]?', formula)]
        if not elements:
            return None

        elem_str = ",".join(elements)
        query = f"species({elem_str}),nspecies({len(elements)}),paging(1,format(json))"
        try:
            resp = requests.get(cls.AFLUX_ENDPOINT + query, headers=HEADERS, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                if not data:
                    return None

                entry = data[0]
                aurl = entry.get("aurl")
                if aurl:

                    host, path = aurl.split(":")
                    poscar_url = f"http://{host}/{path}/CONTCAR.relax.vasp"
                    p_resp = requests.get(poscar_url, headers=HEADERS, timeout=15)
                    if p_resp.status_code == 200:
                        out_poscar = dest_dir / f"{formula}_AFLOW.poscar"
                        out_poscar.write_text(p_resp.text, encoding="utf-8")
                        logging.info(f"[AFLOW] Fallback structure fetched: {out_poscar.name}")
                        return out_poscar
        except Exception:
            pass
        return None



class LegacySSLAdapter(HTTPAdapter):
    """TLS adapter allowing legacy weak DH keys on the IIT-Lytle server (rejected by OpenSSL 3.0 default SECLEVEL=2)."""

    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.set_ciphers("DEFAULT:@SECLEVEL=1")
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


class XASStandardFetcher:
    """T5: Fetch experimental XAS standard spectra from the IIT-Lytle (Farrel Lytle) database.

        Data formats:
          - PROCESSED: header contains ``ABSORPTION EDGE ENERGY``; rows contain four groups of
            step/relative-energy/mu. Some legacy headers store template placeholder E0 values
            (e.g., 4966.4 eV for Ru/Mo), so ``ABSORBERS[el].e0_edge`` in ``absorber.py`` is
            always used as the absolute energy reference.
          - RAW: Cr/Ag convert monochromator steps to energy (``mu = ln(I0/I1)``); U provides
            eV in the first column after ``DATA START`` (``mu = fluorescence/I0``).
    """

    PROCESSED_BASE = "http://ixs.iit.edu/data/Farrel_Lytle_data/PROCESSED/"
    RAW_BASE = "http://ixs.iit.edu/data/Farrel_Lytle_data/RAW/"

    IIT_LYTLE_URL = "https://ixs.iit.edu/data/Lytle_data/{elem}.DAT"

    NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")
    PROCESSED_TRIPLE_RE = re.compile(
        r"(?<![\d.])(\d+)\s+"
        r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?)\s+"
        r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?)")

    # type: processed / raw_cr / raw_ag / raw_u
    SOURCES = {
        "Cr": {"type": "raw_cr", "files": ["Cr/crfl.314"],
               "note": "CR FOIL 5UM (RAW, transmission)"},
        "Mn": {"type": "processed", "files": ["m/mnfoil.a01", "m/mnfoil.f01"]},
        "Zn": {"type": "processed", "files": ["z/znfl.a03", "z/znfoil.a10"]},
        "Mo": {"type": "processed", "files": ["m/mofl.a47"]},
        "Ru": {"type": "processed", "files": ["r/ru.a01", "r/ru.a02", "r/ru.a03"]},
        "Rh": {"type": "raw_step", "files": ["Rh/rhfoil.003"],
               "note": "RH FOIL 1 MIL CALIB (RAW, transmission)"},
        "Pd": {"type": "raw_pd_nsls", "files": ["Pd/pdfl.404"],
               "note": "PD FOIL TO 2000 EV (RAW NSLS X11, transmission with offsets)"},
        "Ag": {"type": "raw_ag", "files": ["Ag/agfl.651"],
               "note": "AG FOIL (RAW, K-edge, transmission)"},
        "Ir": {"type": "raw_ir_step", "files": ["Ir/irfoil.146"],
               "note": "IR FOIL L3 EDGE AT RT (RAW, transmission col1/col3 with offsets)"},
        "Au": {"type": "processed", "files": ["a/aufl.a01"]},
        "Ce": {"type": "raw_ce_obs", "files": ["Ce/ceo2.004", "Ce/ceo2.003"],
               "note": "CeO2 L3 reference in Duco (RAW transmission, truncated <= 6160 eV before L2 edge)"},
        "U": {"type": "raw_step", "files": ["U/uo2.379", "U/uo2.378"],
              "note": "UO2 IN DUCO IN CRYOSTAT (RAW L3 transmission)"},
    }

    @classmethod
    def get_session(cls) -> requests.Session:
        session = requests.Session()
        session.mount("https://", LegacySSLAdapter())


        session.verify = False
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return session


    @staticmethod
    def _to_float(text) -> Optional[float]:
        try:
            return float(str(text).replace("D", "E").replace("d", "e"))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _numbers(cls, text: str) -> List[float]:
        out: List[float] = []
        for tok in cls.NUM_RE.findall(text):
            val = cls._to_float(tok)
            if val is not None:
                out.append(val)
        return out

    @classmethod
    def _parse_monochromator(cls, lines: List[str],
                             default_d: float = 1.92017,
                             default_stepdeg: float = 4000.0) -> Tuple[float, float]:
        """Parse d-spacing and steps-per-degree from RAW headers (supports single-line label and two-line table formats)."""
        dspace, stepdeg = default_d, default_stepdeg
        for i, line in enumerate(lines[:20]):
            up = line.upper()
            m = re.search(r"D[\s-]?SPACE\s*[:=]?\s*([0-9.]+)", up)
            if m:
                dspace = float(m.group(1))
            m = re.search(r"(?:STPDEG|STEP[_ ]?DEG|STEPS/DEGREE)\s*[:=]?\s*([0-9.]+)", up)
            if m:
                stepdeg = float(m.group(1))

            if "DSPACE" in up and "STPDEG" in up:
                nums = cls._numbers(line)
                if not nums and i + 1 < len(lines):
                    nums = cls._numbers(lines[i + 1])
                if len(nums) >= 6:
                    dspace, stepdeg = nums[4], nums[5]
        return dspace, stepdeg

    @classmethod
    def _parse_processed(cls, text: str) -> Tuple[Optional[float], List[Tuple[float, float]]]:
        """Parse a PROCESSED file; returns ``(header_E0, [(rel_energy, mu), ...])``."""
        m = re.search(r"ABSORPTION EDGE ENERGY\s*\(EV\)\s*:\s*([-+0-9.EeDd]+)", text)
        header_e0 = cls._to_float(m.group(1)) if m else None
        points: Dict[float, float] = {}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or not stripped[0].isdigit():
                continue
            for g in cls.PROCESSED_TRIPLE_RE.findall(stripped):
                rel = cls._to_float(g[1])
                mu = cls._to_float(g[2])
                if rel is None or mu is None:
                    continue
                if math.isfinite(rel) and math.isfinite(mu):
                    points[round(rel, 6)] = mu
        return header_e0, sorted(points.items())

    @classmethod
    def _parse_raw_step_scan(cls, text: str,
                             default_d: float = 1.92017,
                             default_stepdeg: float = 4000.0) -> List[Tuple[float, float]]:
        """Parse Cr/Ag RAW step scans: ``E = hc / (2*d*sin(theta))``, ``mu = ln(I0/I1)``."""
        lines = text.splitlines()
        dspace, stepdeg = cls._parse_monochromator(lines, default_d, default_stepdeg)
        points: List[Tuple[float, float]] = []
        for line in lines:

            if re.search(r"[A-Za-z]", cls.NUM_RE.sub(" ", line)):
                continue
            nums = cls._numbers(line)
            if len(nums) < 3:
                continue
            step = nums[0]
            if not (10000.0 <= step <= 1_000_000.0):
                continue
            if abs(step - round(step)) > 1e-3:
                continue
            i0, i1 = nums[1], nums[2]
            if i0 <= 0 or i1 <= 0:
                continue
            theta = math.radians(step / stepdeg)
            denom = 2.0 * dspace * math.sin(theta)
            if denom <= 0:
                continue
            energy = 12398.419843 / denom
            points.append((energy, math.log(i0 / i1)))
        return points

    @classmethod
    def _parse_raw_u(cls, text: str) -> List[Tuple[float, float]]:
        """Parse U RAW format: eV in column 0 after ``DATA START``, ``mu = fluorescence(col5) / I0(col3)``."""
        lines = text.splitlines()
        start = None
        for i, line in enumerate(lines):
            if "DATA START" in line.upper():
                start = i
                break
        if start is None:
            return []
        points: List[Tuple[float, float]] = []
        for line in lines[start + 1:]:
            nums = cls._numbers(line)
            if len(nums) < 6:
                continue
            energy, i0, fluo = nums[0], nums[3], nums[5]
            if not (1000.0 <= energy <= 100000.0) or i0 <= 0 or fluo < 0:
                continue
            points.append((energy, fluo / i0))
        return points

    @classmethod
    def _parse_raw_pd_nsls(cls, text: str) -> List[Tuple[float, float]]:
        """Parse NSLS X11 format (Pd/pdfl.404): col0=eV, col1=I0, col2=I.

                Detector backgrounds in the header ``OFFSETS`` line must be subtracted; otherwise
                the post-edge plateau drops and fails the S3 normalization gate (0.85-1.15).
        """
        lines = text.splitlines()
        off_i0, off_i1 = 0.0, 0.0
        for line in lines[:25]:
            if line.strip().upper().startswith("OFFSETS"):
                nums = cls._numbers(line)
                if len(nums) >= 2:
                    off_i0, off_i1 = nums[0], nums[1]
                break
        points: List[Tuple[float, float]] = []
        for line in lines:
            if re.search(r"[A-Za-z]", cls.NUM_RE.sub(" ", line)):
                continue
            nums = cls._numbers(line)
            if len(nums) == 5 and 23000.0 <= nums[0] <= 27000.0:
                i0 = nums[1] - off_i0
                i1 = nums[2] - off_i1
                if i0 > 0 and i1 > 0:
                    points.append((nums[0], math.log(i0 / i1)))
        return points

    @classmethod
    def _parse_raw_ir_step(cls, text: str,
                           default_d: float = 1.92017,
                           default_stepdeg: float = 4000.0
                           ) -> List[Tuple[float, float]]:
        """Parse Ir/irfoil.146 step scan: col0=step, col1=I0, col3=I1.

                The ``OFFSET:`` line gives I0 and I1 backgrounds; data column 2 is a constant dark
                channel and must not be used as transmission.
        """
        lines = text.splitlines()
        dspace, stepdeg = cls._parse_monochromator(lines, default_d,
                                                   default_stepdeg)
        off_i0, off_i1 = 0.0, 0.0
        for line in lines[:15]:
            if line.strip().upper().startswith("OFFSET"):
                nums = cls._numbers(line)
                if len(nums) >= 3:
                    off_i0, off_i1 = nums[0], nums[2]
                break
        points: List[Tuple[float, float]] = []
        for line in lines:
            if re.search(r"[A-Za-z]", cls.NUM_RE.sub(" ", line)):
                continue
            nums = cls._numbers(line)
            if len(nums) < 4:
                continue
            step = nums[0]
            if not (10000.0 <= step <= 1_000_000.0):
                continue
            if abs(step - round(step)) > 1e-3:
                continue
            i0 = nums[1] - off_i0
            i1 = nums[3] - off_i1
            if i0 <= 0 or i1 <= 0:
                continue
            theta = math.radians(step / stepdeg)
            denom = 2.0 * dspace * math.sin(theta)
            if denom <= 0:
                continue
            energy = 12398.419843 / denom



            points.append((energy, -math.log(i0 / i1)))
        return points

    @classmethod
    def _parse_raw_ce_obs(cls, text: str,
                          e_max_cutoff: float = 6160.0
                          ) -> List[Tuple[float, float]]:
        r"""Parse Ce/ceo2.004 (Obs\Chan table): col2=E(eV), col5=I0, col6=I1.

                The CeO2 L3 calibration spectrum must be truncated before the Ce L2 edge (6164 eV)
                to avoid contaminating EXAFS oscillations with the L2 step.
        """
        points: List[Tuple[float, float]] = []
        for line in text.splitlines():
            if re.search(r"[A-Za-z]", cls.NUM_RE.sub(" ", line)):
                continue
            nums = cls._numbers(line)
            if len(nums) >= 8 and 5400.0 <= nums[2] <= e_max_cutoff:
                i0, i1 = nums[5], nums[6]
                if i0 > 0 and i1 > 0:
                    points.append((nums[2], math.log(i0 / i1)))
        return points


    @staticmethod
    def _normalize(points: List[Tuple[float, float]],
                   e0: float) -> List[Tuple[float, float]]:
        """Subtract pre-edge baseline and normalize to the post-edge plateau so the edge step is ≈ 1."""
        clean: List[Tuple[float, float]] = []
        for e, mu in points:
            if e is None or mu is None:
                continue
            e, mu = float(e), float(mu)
            if math.isfinite(e) and math.isfinite(mu):
                clean.append((e, mu))
        if len(clean) < 10:
            return []

        clean.sort(key=lambda p: p[0])
        merged: List[Tuple[float, float, int]] = []
        for e, mu in clean:
            if merged and abs(e - merged[-1][0]) < 1e-6:
                prev_e, prev_mu, n = merged[-1]
                merged[-1] = (prev_e, (prev_mu * n + mu) / (n + 1), n + 1)
            else:
                merged.append((e, mu, 1))
        pts = [(e, mu) for e, mu, _ in merged]

        pre = [mu for e, mu in pts if e0 - 150.0 <= e <= e0 - 30.0]
        if len(pre) < 5:
            pre = [mu for _, mu in pts[:max(5, len(pts) // 10)]]
        post = [mu for e, mu in pts if e0 + 30.0 <= e <= e0 + 300.0]
        if len(post) < 5:
            post = [mu for _, mu in pts[-max(5, len(pts) // 10):]]
        if len(pre) < 3 or len(post) < 3:
            return []

        pre_level = statistics.median(pre)
        post_level = statistics.median(post)
        step = post_level - pre_level
        if abs(step) < 1e-8:
            step = max(mu for _, mu in pts) - min(mu for _, mu in pts)
        if abs(step) < 1e-12:
            return []
        return [(e, (mu - pre_level) / step) for e, mu in pts]

    @staticmethod
    def _has_edge_jump(points: List[Tuple[float, float]], e0: float) -> bool:
        pre = [mu for e, mu in points if e0 - 50.0 <= e <= e0 - 10.0]
        post = [mu for e, mu in points if e0 + 10.0 <= e <= e0 + 50.0]
        if len(pre) < 3 or len(post) < 3:
            return False
        return (statistics.median(post) - statistics.median(pre)) > 0.05

    @classmethod
    def fetch_foil(cls, element: str, dest_dir: Path) -> Optional[Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        element = element.capitalize()
        out_file = dest_dir / f"{element}_metal_foil.dat"

        cfg = ABSORBERS.get(element) if HAS_ABSORBER else None
        if cfg is None:
            logging.warning(f"[T5] Unknown absorber element {element}; skipping standard-spectrum fetch")
            return None
        e0 = cfg.e0_edge
        edge = cfg.edge


        if HAS_LARCH:
            try:
                foil_group = standard_foil(element)
                if foil_group and hasattr(foil_group, "energy") and hasattr(foil_group, "mu"):
                    with open(out_file, "w", encoding="utf-8") as f:
                        f.write(f"# XAS standard foil for {element} extracted via Larch\n")
                        f.write("# Energy(eV)\tmu\n")
                        for e_val, mu_val in zip(foil_group.energy, foil_group.mu):
                            f.write(f"{e_val:.4f}\t{mu_val:.6f}\n")
                    logging.info(f"[Larch] Exported built-in metal-foil standard: {out_file.name}")
                    return out_file
            except Exception:
                pass


        source = cls.SOURCES.get(element)
        if source:
            session = cls.get_session()
            for rel in source["files"]:
                base = cls.RAW_BASE if source["type"].startswith("raw") else cls.PROCESSED_BASE
                url = base + rel
                try:
                    resp = session.get(url, headers=HEADERS, timeout=60)
                    if resp.status_code != 200 or len(resp.content) < 200:
                        logging.warning(
                            f"[IIT-Lytle] {element} {rel} unavailable (HTTP {resp.status_code})")
                        continue

                    if source["type"] == "processed":
                        header_e0, rel_points = cls._parse_processed(resp.text)
                        if not rel_points:
                            logging.warning(f"[IIT-Lytle] {element} {rel} has no valid data rows")
                            continue
                        if header_e0 is None or abs(header_e0 - e0) > 100.0:
                            logging.info(
                                f"[IIT-Lytle] {element} {rel} header E0={header_e0} is a placeholder/offset value; "
                                f"rebuilding absolute energy from project E0={e0} eV")
                        raw_points = [(e0 + rel_e, mu) for rel_e, mu in rel_points]
                        origin = "PROCESSED (E0 + relative energy)"
                    elif source["type"] in ("raw_cr", "raw_ag", "raw_step"):
                        raw_points = cls._parse_raw_step_scan(resp.text)
                        origin = "RAW (monochromator steps -> energy)"
                    elif source["type"] == "raw_pd_nsls":
                        raw_points = cls._parse_raw_pd_nsls(resp.text)
                        origin = "RAW (NSLS energy-step transmission)"
                    elif source["type"] == "raw_ir_step":
                        raw_points = cls._parse_raw_ir_step(resp.text)
                        origin = "RAW (monochromator steps -> energy, I0=col1/I1=col3)"
                    elif source["type"] == "raw_ce_obs":
                        raw_points = cls._parse_raw_ce_obs(resp.text)
                        origin = "RAW (CeO2 transmission, E<=6160 eV)"
                    else:  # raw_u
                        raw_points = cls._parse_raw_u(resp.text)
                        origin = "RAW (fluorescence/I0)"

                    if len(raw_points) < 20:
                        logging.warning(
                            f"[IIT-Lytle] {element} {rel} parsed too few points: {len(raw_points)}")
                        continue
                    if not cls._has_edge_jump(raw_points, e0):
                        logging.warning(
                            f"[IIT-Lytle] {element} {rel} no absorption edge detected near E0={e0} eV; skipped")
                        continue

                    norm_points = cls._normalize(raw_points, e0)
                    if len(norm_points) < 20:
                        logging.warning(f"[IIT-Lytle] {element} {rel} too few points after normalization")
                        continue

                    note = source.get("note", "")
                    with open(out_file, "w", encoding="utf-8") as f:
                        f.write(f"# XAS standard reference for {element}\n")
                        f.write(f"# Source: IIT-Lytle Farrel Lytle database, {origin}\n")
                        f.write(f"# Source file: {rel}\n")
                        f.write(f"# Absorber: {element}, Edge: {edge}, E0 = {e0} eV\n")
                        if note:
                            f.write(f"# NOTE: {note}\n")
                        f.write(f"# Data points: {len(norm_points)}\n")
                        f.write(f"# Energy range: {norm_points[0][0]:.2f} - "
                                f"{norm_points[-1][0]:.2f} eV\n")
                        f.write("# Energy(eV)\tmu(normalized)\n")
                        for e_val, mu_val in norm_points:
                            f.write(f"{e_val:.4f}\t{mu_val:.8f}\n")
                    logging.info(
                        f"[IIT-Lytle] Real standard exported: {out_file.name} "
                        f"({len(norm_points)} points, "
                        f"{norm_points[0][0]:.0f}-{norm_points[-1][0]:.0f} eV, source {rel})")
                    return out_file
                except Exception as e:
                    logging.warning(
                        f"[IIT-Lytle] {element} {rel} fetch/parse failed: "
                        f"{type(e).__name__}: {e}")


        if out_file.exists():
            txt = out_file.read_text(encoding="utf-8", errors="replace")
            if "placeholder" not in txt.lower():
                logging.warning(f"[IIT-Lytle] {element} fetch failed; retaining existing real spectrum: {out_file.name}")
                return out_file

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(f"# XAS standard foil placeholder for {element}\n")
            f.write(f"# Absorber: {element}, Edge: {edge}, E0 ~ {e0} eV\n")
            f.write("# NOTE: placeholder file; IIT-Lytle real-data fetch failed; "
                    "replace with a standard metal-foil .xdi/.dat spectrum\n")
            f.write("# Format: Energy(eV)\tmu\n")
            f.write(f"{e0 - 50:.2f}\t0.000000\n")
            f.write(f"{e0:.2f}\t1.000000\n")
            f.write(f"{e0 + 50:.2f}\t0.500000\n")
        logging.warning(f"[Placeholder] Generated standard-foil placeholder: {out_file.name} (E0={e0} eV)")
        return out_file



class PipelineManager:
    """Convert fetched files into pipeline index entries and import them into ``_structure_lib``."""

    def __init__(self):
        CIF_RAW_DIR.mkdir(parents=True, exist_ok=True)
        STANDARDS_DIR.mkdir(parents=True, exist_ok=True)

        self.index: dict = self._load_index()

    @staticmethod
    def _load_index() -> dict:
        if not INDEX_FILE.exists():
            return {}
        try:
            data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logging.warning(f"[Index] Read failed; corrupt file will be backed up on write: {exc}")
        return {}

    def save_index(self):
        """Atomically write the full index table (retained for external callers; routine updates use ``upsert_index``)."""
        INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = INDEX_FILE.with_name(
            f"{INDEX_FILE.name}.tmp.{os.getpid()}")
        tmp_file.write_text(
            json.dumps(self.index, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, INDEX_FILE)

    def _upsert_entry(self, entry_key: str, entry: dict):
        upsert_index(INDEX_FILE, entry_key, entry)
        self.index[entry_key] = entry

    def _quarantine_motifs(self, absorber: str, motif_ids) -> Dict[Path, Path]:
        """Move conflicting or superseded motif JSON files into quarantine and return ``{original_path: backup_path}``."""
        backup: Dict[Path, Path] = {}
        if not HAS_STRUCTURE_LIB or not motif_ids:
            return backup
        lib_root = Path(sl_mod.LIB_ROOT)
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
        qdir = lib_root / ".quarantine" / stamp / absorber
        for motif_id in sorted(set(motif_ids)):
            src = lib_root / absorber / f"{motif_id}.json"
            if not src.exists():
                continue
            qdir.mkdir(parents=True, exist_ok=True)
            dst = qdir / src.name
            if dst.exists():
                dst = qdir / f"{src.stem}_{time.time_ns()}{src.suffix}"
            try:
                shutil.move(str(src), str(dst))
            except OSError as exc:
                logging.warning(f"[LibSync] Failed to quarantine old motif {src}: {exc}")
                continue
            backup[src] = dst
            logging.info(f"[LibSync] Old motif quarantined: {src.name}")
        return backup

    @staticmethod
    def _prune_quarantine_dirs(backup: Dict[Path, Path]):
        dirs = {saved.parent for saved in backup.values()}
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            for candidate in (d, d.parent, d.parent.parent):
                try:
                    candidate.rmdir()
                except OSError:
                    pass

    @staticmethod
    def _restore_quarantine(backup: Dict[Path, Path]):
        for original, saved in backup.items():
            try:
                original.parent.mkdir(parents=True, exist_ok=True)
                if original.exists():
                    original.unlink()
                if saved.exists():
                    shutil.move(str(saved), str(original))
                    logging.info(f"[LibSync] Registration failed; restored old motif: {original.name}")
            except Exception as exc:
                logging.error(f"[LibSync] Failed to restore old motif {original}: {exc}")
        PipelineManager._prune_quarantine_dirs(backup)

    @staticmethod
    def _purge_quarantine(backup: Dict[Path, Path]):
        for _original, saved in backup.items():
            try:
                if saved.exists():
                    saved.unlink()
            except Exception as exc:
                logging.warning(f"[LibSync] Failed to clean quarantined file {saved}: {exc}")
        PipelineManager._prune_quarantine_dirs(backup)

    def _cleanup_legacy_files(self, absorber: str, legacy_ids, raw_cifs):
        """Remove obsolete wrong-phase CIFs and legacy ``_cif`` cache files after a new phase is registered."""
        if HAS_STRUCTURE_LIB:
            lib_root = Path(sl_mod.LIB_ROOT)
            for old_id in set(legacy_ids or []):
                cache = lib_root / absorber / "_cif" / f"{old_id}.cif"
                try:
                    if cache.exists():
                        cache.unlink()
                        logging.info(f"[Cleanup] Removed old phase cache: {cache.name}")
                except OSError as exc:
                    logging.warning(f"[Cleanup] Failed to delete old phase cache {cache}: {exc}")
        else:
            lib_root = STRUCTURE_LIB_DIR.resolve()

        for name in set(raw_cifs or []):
            for path in (CIF_RAW_DIR / name, lib_root / absorber / name):
                try:
                    if path.exists():
                        path.unlink()
                        logging.info(f"[Cleanup] Removed old phase CIF: {path}")
                except OSError as exc:
                    logging.warning(f"[Cleanup] Failed to delete old phase CIF {path}: {exc}")

    def import_and_register_motif(self, cif_path: Path, absorber: str, safe_id: str,
                                  formula: str, phase: str, cod_id: str,
                                  legacy_ids=None, raw_cifs=None,
                                  quarantine_collisions: bool = True,
                                  absorber_fract=None) -> bool:
        """Import and register a motif via native ``structure_lib.import_cif`` and ``register``.

                Workflow:
                1. Build the Motif with gemmi, precompute fingerprints, and locate conflicting legacy motifs.
                2. Move legacy motifs to quarantine (reversible on failure).
                3. Call ``register(motif, overwrite=False)``.
                4. On success, remove quarantined backups and legacy CIFs; on failure, restore old motifs.
        """
        if not HAS_STRUCTURE_LIB:
            logging.warning("[LibSync] structure_lib not loaded; cannot generate motif JSON")
            return False

        try:
            motif = sl_import_cif(
                str(cif_path), safe_id, absorber,
                nuclearity="crystal",
                source={"type": "cif_crawler",
                        "source_db": "cod",
                        "formula": formula,
                        "phase": phase,
                        "cod_id": cod_id,
                        "file": _index_path(cif_path)},
                absorber_fract=absorber_fract)
        except Exception as exc:
            logging.error(f"[LibSync] CIF -> Motif failed ({safe_id}): {exc}")
            return False


        try:
            sites, occs = sl_mod.expand_full(motif, 6.0)
            motif.sites = [
                list(map(lambda v: round(v, 6) if isinstance(v, float) else v, s))
                for s in sites
            ]
            motif.shell_expect = [
                {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in s.items() if k != "n_occ" or occs is not None}
                for s in sl_mod.geometric_shells(motif.sites, occs=occs)
            ]
            collision_ids = {
                other.id for other in sl_mod.load_library(absorber)
                if other.id != safe_id and sl_mod._same_fingerprint(other, motif)
            }
        except Exception as exc:
            logging.error(f"[LibSync] Motif fingerprint calculation failed ({safe_id}): {exc}")
            return False

        lib_dir = Path(sl_mod.LIB_ROOT) / absorber
        targeted_ids = set(legacy_ids or [])
        if quarantine_collisions:
            targeted_ids |= collision_ids
        elif collision_ids:

            logging.error(
                f"[LibSync] {safe_id} duplicates existing motifs {sorted(collision_ids)}; "
                f"free-search path refuses automatic removal; index not updated")
            return False
        if (lib_dir / f"{safe_id}.json").exists():
            targeted_ids.add(safe_id)

        quarantine = self._quarantine_motifs(absorber, targeted_ids)
        try:
            sl_register(motif, overwrite=False)
        except (XAFSConfigError, XAFSDataError) as exc:
            self._restore_quarantine(quarantine)
            logging.error(f"[LibSync] Motif registration rejected ({safe_id}): {exc}")
            return False
        except Exception as exc:
            self._restore_quarantine(quarantine)
            logging.error(f"[LibSync] Motif registration error ({safe_id}): {exc}")
            return False


        self._purge_quarantine(quarantine)
        self._cleanup_legacy_files(absorber, legacy_ids, raw_cifs)
        logging.info(f"[LibSync] Motif registered -> _structure_lib/{absorber}/{safe_id}.json")
        return True

    def register_cif(self, formula: str, absorber: str, cif_path: Path, source: str,
                     import_lib: bool, phase: Optional[str] = None,
                     cod_id: Optional[str] = None, tier: Optional[str] = None,
                     spg_num: Optional[int] = None,
                     spg_nums: Optional[List[int]] = None,
                     elements: Optional[List[str]] = None,
                     stoich: Optional[Dict[str, float]] = None,
                     motif_id: Optional[str] = None,
                     legacy_ids=None, raw_cifs=None,
                     absorber_fract=None) -> bool:
        entry_key = f"{absorber}_{formula}"
        if motif_id is None:
            if phase and cod_id:
                motif_id = generate_safe_motif_id(formula, phase, cod_id)
            else:

                motif_id = f"{absorber}{re.sub(r'[^A-Za-z]', '', formula)}".lower()
                motif_id = motif_id or f"{absorber.lower()}_{formula.lower()}"

        if import_lib and HAS_STRUCTURE_LIB:
            if not self.import_and_register_motif(
                    cif_path, absorber, motif_id, formula,
                    phase or "auto", cod_id or "unknown",
                    legacy_ids=legacy_ids, raw_cifs=raw_cifs,
                    quarantine_collisions=legacy_ids is not None,
                    absorber_fract=absorber_fract):
                logging.error(f"[LibSync] {formula} was not imported; index not updated")
                return False
        elif import_lib and not HAS_STRUCTURE_LIB:

            target_dir = STRUCTURE_LIB_DIR / absorber
            target_dir.mkdir(parents=True, exist_ok=True)
            target_cif = target_dir / cif_path.name
            target_cif.write_text(cif_path.read_text(encoding="utf-8"), encoding="utf-8")
            logging.info(f"[LibSync] Structure CIF copied -> {target_cif} (structure_lib not loaded; motif JSON not generated)")

        entry = {
            "formula": formula,
            "absorber": absorber,
            "cif_file": _index_path(cif_path),
            "source": source,
            "motif_id": motif_id,
        }
        if tier is not None:
            entry["tier"] = tier
        if phase is not None:
            entry["phase"] = phase
        if cod_id is not None:
            entry["cod_id"] = str(cod_id)
        if spg_num is not None:
            entry["spg_num"] = spg_num
        if spg_nums is not None:
            entry["spg_nums"] = list(spg_nums)
        if elements is not None:
            entry["elements"] = list(elements)
        if stoich is not None:
            entry["stoich"] = {k: float(v) for k, v in stoich.items()}

        self._upsert_entry(entry_key, entry)
        return True

    def register_standard(self, element: str, std_path: Path, import_lib: bool):
        entry = {
            "element": element,
            "standard_file": _index_path(std_path),
            "type": "foil_spectrum"
        }
        self._upsert_entry(f"STD_{element}", entry)

        if import_lib:
            target_dir = STANDARDS_LIB_DIR / element
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / std_path.name
            target_file.write_text(std_path.read_text(encoding="utf-8"), encoding="utf-8")
            logging.info(f"[LibSync] XAS standard imported -> {target_file}")


def process_cif_target(name: str, meta: dict, pipeline: PipelineManager,
                       import_lib: bool) -> bool:
    """Fetch, physically verify, and register a single ``VERIFIED_TARGETS`` entry."""
    cod_id = str(meta["cod_id"])
    absorber = meta["absorber"]
    phase = meta["phase"]

    cif_path = CODClient.download_by_id(
        cod_id, CIF_RAW_DIR,
        final_name=f"{name}_COD_{cod_id}.cif",
        expected_formula=name)
    if not cif_path:
        logging.error(f"[{name}] COD {cod_id} download/formula pre-check failed")
        return False

    if not HAS_GEMMI:
        logging.error(f"[{name}] gemmi missing; cannot verify space group and stoichiometry")
        return False

    try:
        doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block()
    except Exception as exc:
        logging.error(f"[{name}] CIF parse failed: {exc}")
        return False

    actual_spg = get_spg_number(block)
    if actual_spg not in meta["spg_nums"]:
        logging.error(
            f"[{name}] Space-group mismatch: expected {meta['spg_nums']}, actual #{actual_spg} "
            f"({cif_path.name})")
        return False

    comp_ok, comp_msg = verify_composition(block, meta["stoich"])
    if not comp_ok:
        logging.error(f"[{name}] Chemical-composition check failed: {comp_msg}")
        return False
    logging.info(f"[{name}] Physical-phase validation passed: spg=#{actual_spg}, {comp_msg}")

    safe_id = generate_safe_motif_id(name, phase, cod_id)
    legacy = LEGACY_ARTIFACTS.get(name, {})
    return pipeline.register_cif(
        formula=name,
        absorber=absorber,
        cif_path=cif_path,
        source="COD_FIXED",
        import_lib=import_lib,
        phase=phase,
        cod_id=cod_id,
        tier=meta.get("tier"),
        spg_num=actual_spg,
        spg_nums=meta.get("spg_nums"),
        elements=meta.get("elements"),
        stoich=meta.get("stoich"),
        motif_id=safe_id,
        legacy_ids=legacy.get("motif_ids", []),
        raw_cifs=legacy.get("raw_cifs", []),
        absorber_fract=meta.get("absorber_fract"),
    )



def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-source CIF and XAS reference-data crawler")
    parser.add_argument("--all", action="store_true", help="Run all T3/T4/T5 tasks and clear blockers")
    parser.add_argument("--t3", action="store_true", help="Fetch real CIFs for T3 common catalytic oxides")
    parser.add_argument("--t4", action="store_true", help="Fetch T4 missing elemental reference CIFs")
    parser.add_argument("--t5", action="store_true", help="Fetch T5 metal-foil standards for uncalibrated elements")
    parser.add_argument("--formula", type=str, help="Fetch by specific formula, for example Fe2O3")
    parser.add_argument("--absorber", type=str, help="Specify absorber element, for example Fe")
    parser.add_argument("--known-cod-id", type=str, help="Download/import directly from a known COD ID")
    parser.add_argument("--import-lib", action="store_true", default=True, help="Automatically import into _structure_lib and _standards_lib")
    parser.add_argument("--no-import", dest="import_lib", action="store_false", help="Download to raw directories only; do not import")

    args = parser.parse_args()
    pipeline = PipelineManager()
    failures: List[str] = []


    if args.known_cod_id:
        cod_id = str(args.known_cod_id)
        cif_path = CODClient.download_by_id(cod_id, CIF_RAW_DIR)
        if cif_path:
            absorber = args.absorber or "Unknown"
            ok = pipeline.register_cif(
                "Custom", absorber, cif_path, "COD_DIRECT", args.import_lib,
                phase="custom", cod_id=cod_id)
            if not ok:
                failures.append(f"custom COD {cod_id}")
        else:
            failures.append(f"custom COD {cod_id}")
        if failures:
            logging.error("The following targets failed: %s", ", ".join(failures))
            return 1
        return 0


    if args.formula:
        absorber = args.absorber or "".join(re.findall(r'[A-Z][a-z]?', args.formula)[:1])
        cif_path = CODClient.query_and_fetch(args.formula, None, CIF_RAW_DIR)
        aflow_path = None
        if not cif_path:
            aflow_path = AFLOWClient.query_and_fetch(args.formula, CIF_RAW_DIR)
            cif_path = aflow_path

        if cif_path:

            if Path(cif_path).suffix.lower() == ".poscar":
                if HAS_GEMMI:
                    try:
                        st = gemmi.read_structure(str(cif_path))
                        st.setup_cell_images()
                        p1_cif = Path(cif_path).with_suffix(".cif")
                        doc = st.make_mmcif_document()
                        doc.write_file(str(p1_cif))
                        cif_path = p1_cif
                        logging.info(f"[AFLOW] POSCAR converted to P1 CIF: {p1_cif.name}")
                    except Exception as exc:
                        logging.error(f"[AFLOW] POSCAR cannot be converted to CIF; direct import forbidden: {exc}")
                        cif_path = None
                else:
                    logging.error("[AFLOW] Downloaded POSCAR but gemmi unavailable; cannot convert to P1 CIF and direct import is forbidden")
                    cif_path = None

        if cif_path:
            m = re.search(r"COD[_-]?(\d+)", cif_path.name, re.IGNORECASE)
            cod_id = m.group(1) if m else None
            ok = pipeline.register_cif(
                args.formula, absorber, cif_path, "AUTO_FALLBACK", args.import_lib,
                phase="auto" if cod_id else None, cod_id=cod_id)
            if not ok:
                failures.append(args.formula)
        else:
            failures.append(args.formula)
        if failures:
            logging.error("The following targets failed: %s", ", ".join(failures))
            return 1
        return 0


    run_all = args.all or (not args.t3 and not args.t4 and not args.t5)

    if run_all or args.t3:
        logging.info("========== Running T3: catalytic oxide real-CIF fetch ==========")
        for name, meta in VERIFIED_TARGETS.items():
            if meta.get("tier") != "T3":
                continue
            if not process_cif_target(name, meta, pipeline, args.import_lib):
                failures.append(name)

    if run_all or args.t4:
        logging.info("========== Running T4: missing elemental reference CIF fetch ==========")
        for name, meta in VERIFIED_TARGETS.items():
            if meta.get("tier") != "T4":
                continue
            if not process_cif_target(name, meta, pipeline, args.import_lib):
                failures.append(name)

    if run_all or args.t5:
        logging.info("========== Running T5: XAS metal-foil standard fetch ==========")
        for elem in TARGETS_T5_ELEMENTS:
            std_path = XASStandardFetcher.fetch_foil(elem, STANDARDS_DIR)
            if std_path:
                pipeline.register_standard(elem, std_path, args.import_lib)

    if failures:
        logging.error("The following CIF targets failed: %s", ", ".join(failures))
        return 1
    logging.info("All requested tasks finished; index written to data/cif_crawler_index.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
