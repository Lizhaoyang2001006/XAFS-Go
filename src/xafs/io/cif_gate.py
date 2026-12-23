# -*- coding: utf-8 -*-
"""cif_gate.py -- P2a CIF gate (structural source gate for formal CN)
================================================================
Performs item-by-item gate checks on a user- or phase-pack-resolved CIF
to decide whether it may serve as the N0 source for formal coordination
number (CN) reporting. Performs accept/reject decisions only; no fitting.

Design principles (aligned with REVIEW_AND_REVISED_PLAN.md Section 5.1):

- Reuse artemis.read_cif_sites / structure_lib.expand_full rather than
  reimplementing gemmi expansion.
- Require an _atom_site_* loop; record the source CIF path and SHA-256.
- Because artemis.read_cif_sites defaults missing occupancy to 1.0, it
  cannot detect missing tags; the gate inspects raw CIF text directly
  for _atom_site_occupancy.
- Require --absorber-site when multiple crystallographic sites share the
  same element; never auto-select a dominant site by occupancy * multiplicity.
- Computed structures cannot supply experimental N0; with --allow-computed
  they are downgraded to cn_hypothesis_only.
- First-shell CN normal range is 2-12; 12-16 emits a warning; >16 or <2
  requires --allow-unusual-coordination. fcc/hcp CN=12 passes normally.
- Return failure codes enumerated in Section 5.1.

Failure codes (Section 5.1):
    parse_failed, absorber_missing, absorber_site_ambiguous,
    polyhedron_not_closed, bond_length_implausible,
    occupancy_missing, occupancy_scale_failed, cocupancy_unresolved,
    cif_computed, cif_ambiguous, offline_miss, consistency_failed,
    n_not_identifiable, n_out_of_range, correlation_too_high,
    defect_model_missing, no_cif, legacy_unverified
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

import artemis
import structure_lib
from structure_lib import SHELL_TOL
from motif_provenance import is_generated_cif, sha256_file
from xafs_core import XAFSConfigError, XAFSDataError


COVALENT_RADIUS = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.66,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01,
    "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92, "Ho": 1.92,
    "Er": 1.89, "Tm": 1.90, "Yb": 1.90, "Lu": 1.88, "Hf": 1.85, "Ta": 1.80,
    "W": 1.80, "Re": 1.76, "Os": 1.76, "Ir": 1.76, "Pt": 1.76, "Au": 1.74,
    "Hg": 1.74, "Tl": 1.87, "Pb": 1.87, "Bi": 1.82, "Po": 1.82, "At": 1.82,
    "Rn": 1.82, "U": 1.70,
}


CN_NORMAL_LO, CN_NORMAL_HI = 2, 12
CN_WARN_LO, CN_WARN_HI = 12, 16
BOND_TOL = 0.25
OCCUPANCY_TOL = 0.08



PAIR_BOND_REF: dict[tuple[str, str], tuple[float, float]] = {
    ("Cr", "O"): (1.85, 2.15),
    ("Mn", "O"): (1.80, 2.30),
    ("Fe", "O"): (1.78, 2.25),
    ("Co", "O"): (1.80, 2.22),
    ("Ni", "O"): (1.90, 2.20),
    ("Cu", "O"): (1.78, 2.10),
    ("Zn", "O"): (1.88, 2.12),
    ("Mo", "O"): (1.65, 2.15),
    ("Ru", "O"): (1.88, 2.10),
    ("Rh", "O"): (1.92, 2.15),
    ("Pd", "O"): (1.92, 2.15),
    ("Ag", "O"): (1.95, 2.20),
    ("Ir", "O"): (1.90, 2.12),
    ("Pt", "O"): (1.90, 2.12),
    ("Au", "O"): (1.90, 2.15),
    ("Ce", "O"): (2.20, 2.50),
    ("U", "O"):  (1.75, 2.50),
}
PAIR_BOND_SLACK = 0.08


class CIFGateError(XAFSConfigError):
    """CIF gate rejection error carrying a structured failure code."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        self.detail = str(message)
        super().__init__("cif_gate", f"{self.code}: {self.detail}")


@dataclass
class CIFGateResult:
    """Structured result of a CIF gate evaluation."""

    ok: bool
    code: str | None = None
    reason: str = ""
    absorber: str = ""
    absorber_site: str | None = None
    occupancy_source: str = "unknown"  # explicit / implicit_1.0 / unknown
    structure_is_computed: bool = False
    cn_hypothesis_only: bool = False
    warnings: list[str] = field(default_factory=list)

    n0_shells: list[dict] = field(default_factory=list)
    first_shell_cn: float | None = None
    rayleigh_delta_r: float | None = None

    cif_path: str | None = None
    cif_sha256: str | None = None

    site_multiplicity: int | None = None
    site_occupancy: float | None = None
    site_weight: float | None = None


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _cif_text(cif_path: Path) -> str:
    return cif_path.read_text(encoding="utf-8", errors="ignore")


def _cif_has_occupancy_tag(cif_path: Path, block=None) -> bool:
    """Inspect raw CIF text directly to verify whether ``_atom_site_occupancy`` is present.

        ``artemis.read_cif_sites`` defaults missing occupancy to 1.0 and therefore
        cannot detect omitted tags; raw text inspection is required.

    """
    if block is not None:
        col = block.find_values("_atom_site_occupancy")
        return col is not None and len(col) > 0
    text = _cif_text(cif_path)
    return "_atom_site_occupancy" in text


def _symbol(site) -> str | None:
    m = re.match(r"[A-Za-z]+", str(site.type_symbol or "").strip())
    return m.group(0).capitalize() if m else None


def _cif_elements(st) -> set[str]:
    """Return all element symbols present in the CIF excluding H and D."""
    els = set()
    for site in st.get_all_unit_cell_sites():
        sym = _symbol(site)
        if sym and sym not in ("H", "D"):
            els.add(sym)
    return els


def _detect_cocupancy(st, cell) -> bool:
    """Detect co-occupancy where distinct elements occupy the same fractional
        coordinates (mod 1, within a 0.08 Å Cartesian tolerance).
    """
    all_sites = st.get_all_unit_cell_sites()
    groups: dict[tuple, list[str]] = {}
    for site in all_sites:
        f = np.array([site.fract.x, site.fract.y, site.fract.z], dtype=float)
        placed = False
        for key in groups:
            d = f - np.array(key, dtype=float)
            d -= np.round(d)
            p = cell.orthogonalize(gemmi.Fractional(*d))
            if np.linalg.norm([p.x, p.y, p.z]) < OCCUPANCY_TOL:
                groups[key].append(_symbol(site))
                placed = True
                break
        if not placed:
            groups[tuple(f.round(4))] = [_symbol(site)]
    for syms in groups.values():
        uniq = {s for s in syms if s}
        if len(uniq) > 1:
            return True
    return False


_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def _formula_matches_unit_cell(block, st) -> bool:
    """Check whether ``_chemical_formula_sum`` in the CIF matches unit-cell
        stoichiometry strictly assuming implicit ``occ=1.0``.

        Note: If the CIF omits ``_chemical_formula_sum`` (e.g., defective CIF test
        fixtures without a declared formula), return ``False`` so the gate keeps
        rejecting it as ``occupancy_missing``.

    """
    raw = block.find_value("_chemical_formula_sum")
    if not raw:
        return False
    text = str(raw).strip().strip("'").strip('"').strip()
    if not text or text in ("?", "."):
        return False
    declared: dict[str, float] = {}
    for el, num in _FORMULA_TOKEN_RE.findall(text):
        if el in ("H", "D"):
            continue
        val = float(num) if num else 1.0
        if val <= 0:
            return False
        declared[el] = declared.get(el, 0.0) + val
    if not declared:
        return False

    cell_counts: dict[str, float] = {}
    for site in st.get_all_unit_cell_sites():
        el = _symbol(site)
        if not el or el in ("H", "D"):
            continue
        occ = float(site.occ) if site.occ is not None else 1.0
        if abs(occ - 1.0) > 1e-3:
            return False
        cell_counts[el] = cell_counts.get(el, 0.0) + 1.0

    if set(declared.keys()) != set(cell_counts.keys()):
        return False
    d_sum = sum(declared.values())
    c_sum = sum(cell_counts.values())
    if d_sum <= 0 or c_sum <= 0:
        return False
    for el in declared:
        if abs(declared[el] / d_sum - cell_counts[el] / c_sum) > 0.01:
            return False
    return True


def _absorber_positions(st, cell, absorber: str) -> list:
    """Return representative absorber sites grouped by fractional coordinates mod 1."""
    all_sites = st.get_all_unit_cell_sites()
    cands = [s for s in all_sites if _symbol(s) == absorber]
    if not cands:
        return []

    groups: list[dict] = []
    for site in cands:
        f = np.array([site.fract.x, site.fract.y, site.fract.z], dtype=float)
        placed = False
        for g in groups:
            d = f - g["f"]
            d -= np.round(d)
            p = cell.orthogonalize(gemmi.Fractional(*d))
            if np.linalg.norm([p.x, p.y, p.z]) < OCCUPANCY_TOL:
                g["members"].append(site)
                placed = True
                break
        if not placed:
            groups.append({"f": f, "members": [site]})
    return groups


def _parse_absorber_site(site_label: str, cell) -> tuple[float, float, float] | None:
    """Parse ``--absorber-site`` as either a site label (``'Fe1'``) or fractional coordinates (``'frac:(x,y,z)'``)."""
    m = re.match(r"frac:\(([^,]+),([^,]+),([^)]+)\)", site_label.strip())
    if m:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return None


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _site_key(label, fx, fy, fz):
    return (str(label), round(float(fx), 4), round(float(fy), 4), round(float(fz), 4))


def list_inequivalent_absorber_sites(
        cif_path: str | Path, absorber: str) -> list[dict]:
    """Return multiplicity, occupancy, and stoichiometric weight for each absorber site in the asymmetric unit.

        Inequivalent occupancies are keyed by ``(label, round(x,4), round(y,4), round(z,4))``
        so distinct crystallographic sites sharing a label are not erroneously merged.
        The returned dicts still expose ``label`` for backward compatibility.

        Multiplicities are counted by assigning expanded full-cell absorber positions
        to their corresponding inequivalent site. Weights are normalized stoichiometrically
        as ``w_i = m_i * occ_i / Σ(m_j * occ_j)``. Never auto-selects a dominant site
        by weight; this helper is strictly for multi-site weighted aggregation.

    """
    cif_path = Path(cif_path)
    absorber = absorber.capitalize()
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block() if len(doc) == 1 else doc[0]
    st = gemmi.make_small_structure_from_block(block)


    asym_rows = []
    for site in st.sites:
        if _symbol(site) != absorber:
            continue
        asym_rows.append({
            "site": site,
            "label": str(site.label),
            "key": _site_key(site.label, site.fract.x, site.fract.y, site.fract.z),
            "fract": np.array([float(site.fract.x), float(site.fract.y), float(site.fract.z)], dtype=float),
        })

    counts = {tuple(r["key"]): 0 for r in asym_rows}

    for fsite in st.get_all_unit_cell_sites():
        if _symbol(fsite) != absorber:
            continue
        fkey = _site_key(fsite.label, fsite.fract.x, fsite.fract.y, fsite.fract.z)
        if fkey in counts:
            counts[fkey] += 1
            continue

        candidates = [r for r in asym_rows if r["label"] == str(fsite.label)]
        if not candidates:
            candidates = asym_rows
        if not candidates:
            continue
        ff = np.array([float(fsite.fract.x), float(fsite.fract.y), float(fsite.fract.z)], dtype=float)
        best = None
        best_d = 1e30
        for r in candidates:

            d = ff - r["fract"]
            d -= np.round(d)
            dist = float(np.dot(d, d))
            if dist < best_d:
                best_d = dist
                best = r
        if best is not None:
            counts[tuple(best["key"])] += 1

    rows: list[dict] = []
    for r in asym_rows:
        site = r["site"]
        multiplicity = int(counts.get(tuple(r["key"]), 0))
        occupancy = float(site.occ) if site.occ is not None else 1.0
        rows.append({
            "label": str(site.label),
            "multiplicity": multiplicity,
            "occupancy": occupancy,
            "raw_weight": float(multiplicity) * occupancy,
            "fract": [float(site.fract.x), float(site.fract.y),
                      float(site.fract.z)],
        })

    total = sum(r["raw_weight"] for r in rows)
    if rows and total > 0:
        for r in rows:
            r["weight"] = r["raw_weight"] / total
    elif rows:
        for r in rows:
            r["weight"] = 1.0 / len(rows)
    for r in rows:
        r.pop("raw_weight", None)
    return rows


def gate_cif_all_sites(
    cif_path: str | Path,
    absorber: str,
    **kwargs,
) -> list[CIFGateResult]:
    """P5-D: Run ``gate_cif`` independently on every inequivalent absorber site and attach stoichiometric weights.

        Any failing site returns ``ok=False`` for that site; callers must explicitly
        reject the entire formal CN output rather than accepting partial site success.

    """
    sites = list_inequivalent_absorber_sites(cif_path, absorber)
    if not sites:
        return [CIFGateResult(
            ok=False, code="absorber_missing",
            absorber=absorber.capitalize(),
            reason=f"No sites of element {absorber} found in {Path(cif_path).name}",
            cif_path=str(Path(cif_path).resolve()))]

    results: list[CIFGateResult] = []
    for info in sites:
        result = gate_cif(cif_path, absorber,
                          absorber_site=info["label"], **kwargs)
        result.site_multiplicity = info["multiplicity"]
        result.site_occupancy = info["occupancy"]
        result.site_weight = info["weight"]
        results.append(result)
    return results


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def _rayleigh_delta_r(kmin: float, kmax: float) -> float:
    return math.pi / (2.0 * (kmax - kmin))


def _group_shells_rayleigh(sites, occs, kmin: float, kmax: float) -> list[dict]:
    """Group neighbor shells by (element, Rayleigh distance tolerance) and compute N0 = Σ(degeneracy * occupancy).

        ΔR_Rayleigh = π / (2 * (kmax - kmin)); same-element subshells separated by
        less than ΔR are merged into a single CN group. Records ``n0_members``,
        ``sub_rayleigh_grouped``, and ``merge_reason``.

    """
    delta_r = _rayleigh_delta_r(kmin, kmax)
    rows = []
    for i, (x, y, z, el) in enumerate(sites):
        occ = float(occs[i]) if occs is not None else 1.0
        rows.append((el, float(np.linalg.norm([x, y, z])), occ))
    rows.sort(key=lambda t: (t[1], t[0]))

    shells: list[dict] = []
    for el, r, occ in rows:

        match = None
        for sh in shells:
            if sh["el"] == el and abs(r - sh["r"]) < delta_r:
                match = sh
                break
        if match is not None:
            n_old = match["n"]
            match["r"] = (match["r"] * n_old + r) / (n_old + 1)
            match["n"] += 1
            match["n0"] += 1.0 * occ
            match["n0_members"].append({
                "el": el, "r": r, "occ": occ,
                "merged": True, "merge_reason": f"sub-rayleigh Δr={abs(r - match['r']):.3f}Å < {delta_r:.3f}Å",
            })
            match["sub_rayleigh_grouped"] = True
        else:
            shells.append({
                "el": el, "r": r, "n": 1,
                "n0": 1.0 * occ,
                "n0_members": [{"el": el, "r": r, "occ": occ,
                                "merged": False, "merge_reason": "first member"}],
                "sub_rayleigh_grouped": False,
            })
    return shells, delta_r


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def gate_cif(
    cif_path: str | Path,
    absorber: str,
    *,
    absorber_site: str | None = None,
    kmin: float = 3.0,
    kmax: float = 12.0,
    rmax: float = 6.0,
    allow_computed: bool = False,
    allow_unusual_coordination: bool = False,
    is_computed: bool = False,
) -> CIFGateResult:
    """Run item-by-item gate checks on a single CIF and return a ``CIFGateResult``.

        Args:
            cif_path: Path to a genuine source CIF (must not be generated on the fly
                under ``_structure_lib/*/_cif/``).
            absorber: Absorbing element symbol.
            absorber_site: Absorber site label (``'Fe1'``) or fractional coordinates
                (``'frac:(0,0,0)'``).
            kmin/kmax: Wavevector bounds used for Rayleigh shell grouping.
            rmax: Cluster expansion radius (Å).
            allow_computed: Allow computed structures (downgraded to ``cn_hypothesis_only``).
            allow_unusual_coordination: Allow CN outside the normal range.
            is_computed: Whether the CIF is a computed structure (supplied by caller
                or phase-pack entry).

    """
    result = CIFGateResult(ok=False, absorber=absorber.capitalize())
    cif_path = Path(cif_path)


    if is_generated_cif(cif_path):
        return CIFGateResult(
            ok=False, code="legacy_unverified", absorber=absorber.capitalize(),
            reason="Source CIF is under _structure_lib/*/_cif/ or carries a generated marker; generated CIFs cannot be formal sources",
            cif_path=str(cif_path),
            cif_sha256=sha256_file(cif_path) if cif_path.is_file() else None)


    if not cif_path.is_file():
        return CIFGateResult(
            ok=False, code="parse_failed", absorber=absorber.capitalize(),
            reason=f"CIF does not exist: {cif_path}")
    text = _cif_text(cif_path)
    if "_atom_site_label" not in text or "_atom_site_fract_x" not in text:
        return CIFGateResult(
            ok=False, code="parse_failed", absorber=absorber.capitalize(),
            reason=f"CIF is missing _atom_site_* loops: {cif_path.name}")
    try:
        import gemmi
        doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block() if len(doc) == 1 else doc[0]
        st = gemmi.make_small_structure_from_block(block)
    except Exception as exc:
        return CIFGateResult(
            ok=False, code="parse_failed", absorber=absorber.capitalize(),
            reason=f"Failed to parse {cif_path.name}: {exc}")
    result.cif_path = str(cif_path.resolve())
    result.cif_sha256 = sha256_file(cif_path)

    absorber = absorber.capitalize()


    elements = _cif_elements(st)
    if absorber not in elements:
        return CIFGateResult(
            ok=False, code="absorber_missing", absorber=absorber,
            reason=f"Absorber {absorber} not found in {cif_path.name}; file contains only {sorted(elements)}",
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)


    if is_computed and not allow_computed:
        return CIFGateResult(
            ok=False, code="cif_computed", absorber=absorber,
            reason=f"{cif_path.name} is a computed structure and cannot serve as experimental N0; use --allow-computed to downgrade",
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)
    if is_computed and allow_computed:
        result.structure_is_computed = True
        result.cn_hypothesis_only = True
        result.warnings.append("Computed structure allowed (--allow-computed); CN is hypothesis_only")


    groups = _absorber_positions(st, st.cell, absorber)
    asym_abs_sites = [s for s in st.sites if _symbol(s) == absorber]
    if len(groups) == 0 or len(asym_abs_sites) == 0:
        return CIFGateResult(
            ok=False, code="absorber_missing", absorber=absorber,
            reason=f"No sites of element {absorber} found in {cif_path.name}",
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)

    def _asym_key(site):
        return _site_key(site.label, site.fract.x, site.fract.y, site.fract.z)

    unique_asym = {}
    for s in asym_abs_sites:
        unique_asym[_asym_key(s)] = s
    unique_asym_sites = list(unique_asym.values())

    if len(unique_asym_sites) > 1 and absorber_site is None:

        if len(elements) == 1:
            result.warnings.append(
                f"Element {absorber} in {cif_path.name} has {len(unique_asym_sites)} symmetry-equivalent sites; "
                f"automatically selecting {unique_asym_sites[0].label}")
            abs_site = unique_asym_sites[0]
            result.absorber_site = str(abs_site.label)
        else:
            site_labels = [str(s.label) for s in unique_asym_sites]
            return CIFGateResult(
                ok=False, code="absorber_site_ambiguous", absorber=absorber,
                reason=(f"Element {absorber} in {cif_path.name} has {len(unique_asym_sites)} sites "
                        f"{site_labels}; --absorber-site is required and automatic occ x multiplicity selection is forbidden"),
                cif_path=result.cif_path, cif_sha256=result.cif_sha256)


    if absorber_site is not None:
        site_frac = _parse_absorber_site(absorber_site, st.cell)
        if site_frac is not None:

            best = None
            best_d2 = float("inf")
            for g in groups:
                for site in g["members"]:
                    d = np.array([site.fract.x - site_frac[0],
                                  site.fract.y - site_frac[1],
                                  site.fract.z - site_frac[2]])
                    d -= np.round(d)
                    p = st.cell.orthogonalize(gemmi.Fractional(*d))
                    d2 = p.x ** 2 + p.y ** 2 + p.z ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best = site
            if best is None or best_d2 > (OCCUPANCY_TOL ** 2):
                return CIFGateResult(
                    ok=False, code="absorber_site_ambiguous", absorber=absorber,
                    reason=f"--absorber-site {absorber_site!r} matched no {absorber} site",
                    cif_path=result.cif_path, cif_sha256=result.cif_sha256)
            abs_site = best
            result.absorber_site = f"{absorber_site}@({site_frac[0]:.4f},{site_frac[1]:.4f},{site_frac[2]:.4f})"
        else:

            matches = [s for s in unique_asym_sites if str(s.label) == absorber_site]
            if len(matches) == 1:
                abs_site = matches[0]
                result.absorber_site = absorber_site
            elif len(matches) > 1:
                return CIFGateResult(
                    ok=False, code="absorber_site_ambiguous", absorber=absorber,
                    reason=f"--absorber-site {absorber_site!r} maps to multiple crystallographic occupancies in {cif_path.name}; disambiguate with fractional coordinates",
                    cif_path=result.cif_path, cif_sha256=result.cif_sha256)
            else:
                return CIFGateResult(
                    ok=False, code="absorber_site_ambiguous", absorber=absorber,
                    reason=f"--absorber-site {absorber_site!r} matched no {absorber} site",
                    cif_path=result.cif_path, cif_sha256=result.cif_sha256)
    else:

        abs_site = unique_asym_sites[0]
        result.absorber_site = str(abs_site.label)

    origin = np.array([abs_site.fract.x, abs_site.fract.y, abs_site.fract.z],
                      dtype=float)


    has_occ_tag = _cif_has_occupancy_tag(cif_path, block=block)
    cocupancy = _detect_cocupancy(st, st.cell)

    if not has_occ_tag:

        single_elem = len(elements) == 1
        ordered = not cocupancy
        formula_consistent = ordered and (
            single_elem or _formula_matches_unit_cell(block, st)
        )
        if ordered and formula_consistent:
            result.occupancy_source = "implicit_1.0"
            result.warnings.append(
                f"{cif_path.name} lacks _atom_site_occupancy but is an ordered stoichiometric structure; "
                f"implicit occupancy=1.0")
        else:
            return CIFGateResult(
                ok=False, code="occupancy_missing", absorber=absorber,
                reason=(f"{cif_path.name} lacks _atom_site_occupancy and is not ordered stoichiometric; "
                        f"disorder/shared occupancy/defect model/formula mismatch -> occupancy_missing"),
                cif_path=result.cif_path, cif_sha256=result.cif_sha256)
    else:

        result.occupancy_source = "explicit"
        if cocupancy:
            return CIFGateResult(
                ok=False, code="cocupancy_unresolved", absorber=absorber,
                reason=(f"{cif_path.name} has shared occupancy without element-specific branch splitting; "
                        f"cocupancy_unresolved; no formal CN emitted"),
                cif_path=result.cif_path, cif_sha256=result.cif_sha256)


        occ_col = block.find_values("_atom_site_occupancy")
        if occ_col is not None:
            for _i, _raw in enumerate(occ_col):
                _s = gemmi.cif.as_string(_raw).strip()
                if _s in ("", "?", "."):
                    return CIFGateResult(
                        ok=False, code="occupancy_scale_failed", absorber=absorber,
                        reason=(f"{cif_path.name} _atom_site_occupancy #{_i + 1} "
                                f"is unknown '{_s}'; explicit occupancy cannot be missing and is not silently treated as 1.0"),
                        cif_path=result.cif_path, cif_sha256=result.cif_sha256)
                try:
                    _occ = float(_s.split("(")[0])
                except ValueError:
                    return CIFGateResult(
                        ok=False, code="occupancy_scale_failed", absorber=absorber,
                        reason=(f"{cif_path.name} _atom_site_occupancy #{_i + 1} "
                                f"='{_s}' is non-numeric; occupancy must be a real number in [0,1]"),
                        cif_path=result.cif_path, cif_sha256=result.cif_sha256)
                if not math.isfinite(_occ) or _occ < 0.0 or _occ > 1.0:
                    return CIFGateResult(
                        ok=False, code="occupancy_scale_failed", absorber=absorber,
                        reason=(f"{cif_path.name} _atom_site_occupancy #{_i + 1} "
                                f"={_occ} is outside [0,1]; occupancy cannot exceed 1 and is not silently clamped"),
                        cif_path=result.cif_path, cif_sha256=result.cif_sha256)



    absorber_fract = None
    if absorber_site is not None:
        parsed = _parse_absorber_site(absorber_site, st.cell)
        if parsed is not None:
            absorber_fract = list(parsed)
        else:

            absorber_fract = [abs_site.fract.x, abs_site.fract.y, abs_site.fract.z]

    try:
        sites, occs = artemis.read_cif_sites(
            str(cif_path), absorber=absorber, rmax=rmax,
            absorber_fract=absorber_fract, with_occupancy=True)
    except XAFSDataError as exc:
        return CIFGateResult(
            ok=False, code="parse_failed", absorber=absorber,
            reason=str(exc),
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)

    if not sites:
        return CIFGateResult(
            ok=False, code="absorber_missing", absorber=absorber,
            reason=f"No neighbours around {absorber} within rmax={rmax} A in {cif_path.name}",
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)

    shells, delta_r = _group_shells_rayleigh(sites, occs, kmin, kmax)
    result.n0_shells = shells
    result.rayleigh_delta_r = delta_r


    first_shell = shells[0]
    first_cn = first_shell["n0"]
    result.first_shell_cn = first_cn

    if first_cn < CN_NORMAL_LO or first_cn > CN_WARN_HI:
        if not allow_unusual_coordination:
            return CIFGateResult(
                ok=False, code="n_out_of_range", absorber=absorber,
                reason=(f"First-shell CN={first_cn:.2f} is outside normal range [{CN_NORMAL_LO}-{CN_WARN_HI}]; "
                        f"--allow-unusual-coordination is required"),
                cif_path=result.cif_path, cif_sha256=result.cif_sha256)
        result.warnings.append(
            f"First-shell CN={first_cn:.2f} outside normal range; allowed by --allow-unusual-coordination")
    elif first_cn > CN_NORMAL_HI:
        result.warnings.append(
            f"First-shell CN={first_cn:.2f} is in warning range [{CN_NORMAL_LO}-{CN_WARN_HI}]")


    first_el = first_shell["el"]
    r_obs = first_shell["r"]
    if first_el != absorber:
        pair_ref = (PAIR_BOND_REF.get((absorber, first_el))
                    or PAIR_BOND_REF.get((first_el, absorber)))
        if pair_ref is not None:
            r_lo, r_hi = pair_ref
            if (r_obs < r_lo - PAIR_BOND_SLACK
                    or r_obs > r_hi + PAIR_BOND_SLACK):
                return CIFGateResult(
                    ok=False, code="bond_length_implausible", absorber=absorber,
                    reason=(f"First-shell {absorber}-{first_el} bond length {r_obs:.3f} A "
                            f"is outside experimental reference range [{r_lo:.2f}, {r_hi:.2f}] A "
                            f"(tolerance +/-{PAIR_BOND_SLACK} A)"),
                    cif_path=result.cif_path, cif_sha256=result.cif_sha256)
        elif COVALENT_RADIUS.get(absorber) and COVALENT_RADIUS.get(first_el):
            r_expected = COVALENT_RADIUS[absorber] + COVALENT_RADIUS[first_el]
            if abs(r_obs - r_expected) > BOND_TOL:
                return CIFGateResult(
                    ok=False, code="bond_length_implausible", absorber=absorber,
                    reason=(f"First-shell {absorber}-{first_el} bond length {r_obs:.3f} A "
                            f"deviates from covalent-radius sum {r_expected:.3f} A by > {BOND_TOL} A; "
                            f"provide a reference bond length for unknown element pairs"),
                    cif_path=result.cif_path, cif_sha256=result.cif_sha256)

    else:



        r_cov = COVALENT_RADIUS.get(absorber)
        r_lo = 1.5
        r_hi = (2.0 * r_cov + 0.8) if r_cov else 4.5
        if r_obs < r_lo or r_obs > r_hi:
            return CIFGateResult(
                ok=False, code="bond_length_implausible", absorber=absorber,
                reason=(f"First-shell {absorber}-{absorber} bond length {r_obs:.3f} A "
                        f"is outside elemental range [{r_lo:.2f}, {r_hi:.2f}] A; "
                        f"first metal-foil neighbours should be around 2.4-3.0 A"),
                cif_path=result.cif_path, cif_sha256=result.cif_sha256)



    if first_shell["n"] == 0:
        return CIFGateResult(
            ok=False, code="polyhedron_not_closed", absorber=absorber,
            reason=f"{cif_path.name} has no first-shell neighbours; polyhedron is open",
            cif_path=result.cif_path, cif_sha256=result.cif_sha256)


    result.ok = True
    result.code = None
    result.reason = "Gate passed; eligible as a formal-CN structural source"
    return result


# ---------------------------------------------------------------

# ---------------------------------------------------------------
def gate_structure_source(cif_path, absorber, **kwargs) -> CIFGateResult:
    """Public alias for ``gate_cif``."""
    return gate_cif(cif_path, absorber, **kwargs)
