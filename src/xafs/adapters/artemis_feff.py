# -*- coding: utf-8 -*-
"""artemis_feff.py -- #1 FEFF input generation (CIF reading, SAC/DAC clusters) and #2 FEFF execution/path loading (pure extraction from artemis.py).

Pure structural split: code blocks match the original artemis.py verbatim with no logic changes.
"""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

import athena
from xafs_core import (FitResult, PathFit, XAFSConfigError, XAFSDataError)


# ================================================================

# ================================================================
#









_ELEMENTS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
ATOMIC_NUMBER = {symbol: z for z, symbol in enumerate(_ELEMENTS, start=1)}
HOLE_INDEX = {"K": 1, "L1": 2, "L2": 3, "L3": 4}







COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Se": 1.20, "Br": 1.20,
    "I": 1.39,
    "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32,
    "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46,
    "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "La": 2.07, "Ce": 2.04, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51,
    "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32,
    "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "U": 1.96,
}



BVS_R0 = {
    "Fe-O": 1.759, "Fe-N": 1.90, "Fe-S": 2.20, "Fe-Cl": 2.29,
    "Co-O": 1.692, "Co-N": 1.85, "Co-S": 2.16,
    "Ni-O": 1.654, "Ni-N": 1.83, "Ni-S": 2.13,
    "Cu-O": 1.679, "Cu-N": 1.85, "Cu-S": 2.15, "Cu-Cl": 2.24,
    "Mn-O": 1.790, "Mn-N": 1.95, "Cr-O": 1.720, "Zn-O": 1.704,
    "Mo-O": 1.860, "Mo-S": 2.32, "Ru-O": 1.834, "Rh-O": 1.820,
    "Pd-O": 1.792, "Ag-O": 1.842, "Pt-Cl": 2.190, "Pt-O": 1.820,
    "Ir-O": 1.820, "Au-Cl": 2.220, "Ce-O": 2.340, "U-O": 2.300,
}


def expected_bond_length(absorber: str, ligand: str) -> float | None:
    """Estimate the initial M-L bond length as the sum of covalent radii; return None if either element lacks a radius."""
    ra = COVALENT_RADII.get(absorber)
    rl = COVALENT_RADII.get(ligand)
    if ra is None or rl is None:
        return None
    return ra + rl


def build_feff_input(sites, absorber: str | None = None, rmax: float = 6.0,
                     title: str = "auto", edge: str = "K") -> str:
    """Generate feff.inp text from an absorbing center and neighboring coordinates.

    Args:
        sites: Neighbor Cartesian coordinates [(x, y, z, element_symbol), ...] in Å, with the absorber fixed at the origin.
        absorber: Element symbol of the central absorbing atom.
        rmax: Cluster radius in Å used by FEFF for periodic expansion.
        edge: Absorption edge ("K", "L1", "L2", or "L3"), selecting the HOLE card.

    Returns:
        Complete feff.inp file content as a string.
    """
    if not absorber:
        raise XAFSConfigError("FEFF", "Absorber element not specified; required to generate FEFF input")
    if absorber not in ATOMIC_NUMBER:
        raise XAFSConfigError("FEFF", f"Unknown element {absorber}; add it to ATOMIC_NUMBER")
    if edge not in HOLE_INDEX:
        raise XAFSConfigError(
            "FEFF", f"Unknown absorption edge {edge!r}; choices {sorted(HOLE_INDEX)}")
    if not sites:
        raise XAFSConfigError("FEFF", "sites is empty")

    valid_sites = []
    for site in sorted(sites, key=lambda s: sum(v * v for v in s[:3])):
        x, y, z = site[0], site[1], site[2]
        distance = float(np.sqrt(x * x + y * y + z * z))
        if distance < 0.1 or distance > rmax:
            continue
        symbol = str(site[3]).strip().capitalize() if len(site) > 3 else absorber
        valid_sites.append((x, y, z, symbol, distance))
    if not valid_sites:
        raise XAFSConfigError("FEFF", f"No valid scattering atoms within 0.1 <= r <= {rmax} A")

    scatterers = []
    for _, _, _, symbol, _ in valid_sites:
        if symbol not in scatterers:
            scatterers.append(symbol)

    potential_lines = [f"     0    {ATOMIC_NUMBER[absorber]:3d}   {absorber}"]
    for index, symbol in enumerate(scatterers, start=1):
        if symbol not in ATOMIC_NUMBER:
            raise XAFSConfigError("FEFF", f"Unknown element {symbol}")
        potential_lines.append(f"    {index:3d}    {ATOMIC_NUMBER[symbol]:3d}   {symbol}")

    atom_lines = [f"   0.00000    0.00000    0.00000  0    {absorber:<4s}   0.00000"]
    for x, y, z, symbol, distance in valid_sites:
        ipot = scatterers.index(symbol) + 1
        atom_lines.append(
            f"  {x:9.5f}  {y:9.5f}  {z:9.5f}  {ipot}    {symbol:<4s}  {distance:9.5f}")

    return ("* feff.inp generated by artemis.py\n"
            f"TITLE {title}\n\n"
            f"HOLE {HOLE_INDEX[edge]}   1.0\n"
            "*         mphase,mpath,mfeff,mchi\n"
            "CONTROL   1      1     1     1\n"
            "PRINT     1      0     0     0\n\n"
            f"RMAX  {rmax:.1f}\n"
            "CORRECTIONS  0.0   0.0\n\n"
            "POTENTIALS\n"
            "*    ipot   Z  element\n"
            + "\n".join(potential_lines) + "\n\n"
            "ATOMS\n"
            "*   x          y          z      ipot  tag      distance\n"
            + "\n".join(atom_lines) + "\n")


def bcc_lattice_sites(a: float = 2.866, rmax: float = 6.0, symbol: str = "Fe"):
    """Return neighbor coordinates for a body-centered cubic (bcc) metal (e.g., Fe foil). For a = 2.866 Å, the first shell is 8 neighbors at 2.482 Å."""
    basis = [(0, 0, 0), (0.5, 0.5, 0.5)]
    n = int(rmax / a) + 2
    sites = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-n, n + 1):
                for b in basis:
                    p = ((i + b[0]) * a, (j + b[1]) * a, (k + b[2]) * a)
                    d = float(np.sqrt(sum(v * v for v in p)))
                    if 0.1 < d <= rmax:
                        sites.append((*p, symbol))
    return sites


def octahedron_sites(bond_length: float = 2.00, symbol: str = "O"):
    """Return coordinates for a single regular MO6 octahedron, used to build first-shell paths when no crystal structure is available."""
    sites = []
    for axis in range(3):
        for sign in (+1, -1):
            p = [0.0, 0.0, 0.0]
            p[axis] = sign * bond_length
            sites.append((p[0], p[1], p[2], symbol))
    return sites


def read_cif_sites(cif_path, absorber: str | None = None, rmax: float = 6.0,
                   ignore=("H", "D"), absorber_fract=None,
                   with_occupancy: bool = False,
                   return_occupancy: bool = False,
                   merge_cocupancy: bool = True) -> list:
    """Read a CIF crystal structure, expand symmetry-equivalent positions, and return neighbor coordinates centered on the absorber.

    Workflow:
        Asymmetric unit -> space-group expansion -> full unit cell
        -> fractional coordinates x lattice matrix -> Cartesian coordinates (Å)
        -> translate absorber to origin and apply periodic images within rmax.

    Args:
        cif_path: Path to the CIF file.
        absorber: Element symbol of the absorbing atom (defaults to the first matching site unless absorber_fract is given).
        rmax: Cluster radius in Å (keep consistent with build_feff_input).
        ignore: Elements to skip. H/D are ignored by default because hydrogen backscattering is negligible and powder-CIF H positions are often unreliable.
        with_occupancy: If True, return (sites, occs) with occs aligned to sites.
        return_occupancy: If True, return 5-tuples (x, y, z, symbol, occ). Defaults to False for backward-compatible 4-tuples.

    Partial occupancy and co-occupancy (B7-2):
        - Reads gemmi ``site.occ`` clamped to [0, 1].
        - Scatterers within 0.08 Å after expansion are merged as co-occupying one crystallographic site: the majority-occupancy element is kept and the effective occupancy is ``min(1, Σ occ)`` to prevent FEFF crashes from overlapping atoms.
        - When multiple inequivalent sites exist for the absorber and absorber_fract is omitted, the primary site is selected by ``occ x multiplicity``.

    Limitations:
        The default 4-tuple mode guarantees geometry only and treats N as full occupancy; occupancy-sensitive quantification requires with_occupancy or return_occupancy. Set ``merge_cocupancy=False`` to retain distinct heteronuclear branches on the same site (B11-1) instead of applying a single-element approximation.
    """
    import re

    import gemmi

    if not absorber:
        raise XAFSConfigError("CIF", "Absorber element not specified; required to select an absorber site")
    absorber = absorber.capitalize()
    ignored = {s.capitalize() for s in ignore}

    try:
        doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block() if len(doc) == 1 else doc[0]
        st = gemmi.make_small_structure_from_block(block)
        cell = st.cell
        all_sites = st.get_all_unit_cell_sites()
    except (RuntimeError, ValueError, IndexError) as exc:
        raise XAFSDataError(
            "CIF", f"Failed to parse {Path(cif_path).name}: {exc}. "
                   f"check cell parameters, space group, and _atom_site_* loops") from exc

    def _symbol(site):
        m = re.match(r"[A-Za-z]+", site.type_symbol.strip())
        return m.group(0).capitalize() if m else None

    def _occ(site):
        try:
            value = float(getattr(site, "occ", 1.0))
        except (TypeError, ValueError):
            return 1.0
        if not np.isfinite(value):
            return 1.0
        return float(min(1.0, max(0.0, value)))

    def _cart_site(site):
        p = cell.orthogonalize(site.fract)
        return np.array([p.x, p.y, p.z])


    abs_site = None
    if absorber_fract is None:
        cands = [s for s in all_sites if _symbol(s) == absorber]
        if cands:

            groups = []
            for s in cands:
                f = np.array([s.fract.x, s.fract.y, s.fract.z], dtype=float)
                placed = False
                for g in groups:
                    d = f - g["f"]
                    d -= np.round(d)
                    p = cell.orthogonalize(gemmi.Fractional(*d))
                    if np.linalg.norm([p.x, p.y, p.z]) < 0.08:
                        g["members"].append(s)
                        placed = True
                        break
                if not placed:
                    groups.append({"f": f, "members": [s]})
            if groups:
                def _group_weight(g):
                    mult = len(g["members"])
                    occ_sum = sum(_occ(s) for s in g["members"]) / mult
                    return occ_sum * mult
                abs_site = max(groups, key=_group_weight)["members"][0]
    else:
        fx, fy, fz = (float(v) for v in absorber_fract)
        cands = [s for s in all_sites if _symbol(s) == absorber]

        def _d2(site):
            d = np.array([site.fract.x - fx, site.fract.y - fy,
                          site.fract.z - fz])
            d -= np.round(d)
            p = cell.orthogonalize(gemmi.Fractional(*d))
            return p.x ** 2 + p.y ** 2 + p.z ** 2

        abs_site = min(cands, key=_d2) if cands else None
    if abs_site is None:
        found = sorted({sym for sym in map(_symbol, all_sites) if sym})
        raise XAFSDataError(
            "CIF", f"Element {absorber} not found in {Path(cif_path).name}; "
                   f"file contains only {found}")

    origin = _cart_site(abs_site)

    def _lattice_vec(fx, fy, fz):
        p = cell.orthogonalize(gemmi.Fractional(fx, fy, fz))
        return np.array([p.x, p.y, p.z])

    a_vec = _lattice_vec(1, 0, 0)
    b_vec = _lattice_vec(0, 1, 0)
    c_vec = _lattice_vec(0, 0, 1)


    ranges = []
    for vec in (a_vec, b_vec, c_vec):
        n = int(np.ceil(rmax / max(np.linalg.norm(vec), 1e-6))) + 1
        ranges.append(range(-n, n + 1))



    raw = []
    for site in all_sites:
        sym = _symbol(site)
        if sym is None or sym in ignored:
            continue
        base = _cart_site(site) - origin
        occ = _occ(site)
        for i, j, k in ((i, j, k) for i in ranges[0] for j in ranges[1]
                        for k in ranges[2]):
            pos = base + i * a_vec + j * b_vec + k * c_vec
            d = float(np.linalg.norm(pos))
            if 0.1 < d <= rmax:
                raw.append((pos, sym, occ, d))
    raw.sort(key=lambda item: (-item[2], item[1]))


    cell_size = 0.08
    buckets = {}
    merged = []      # [{"pos": ndarray, "sym": str, "occ": float, "d": float}]
    for pos, sym, occ, d in raw:
        key = tuple(int(v) for v in np.floor(pos / cell_size))
        match = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for m in buckets.get((key[0] + dx, key[1] + dy,
                                          key[2] + dz), ()):
                        if float(np.linalg.norm(pos - m["pos"])) < 0.08:
                            if merge_cocupancy or m["sym"] == sym:
                                match = m
                                break
                    if match is not None:
                        break
                if match is not None:
                    break
            if match is not None:
                break
        if match is None:
            item = {"pos": pos, "sym": sym, "occ": occ, "d": d}
            merged.append(item)
            buckets.setdefault(key, []).append(item)
        else:
            if merge_cocupancy:
                match["occ"] = float(min(1.0, match["occ"] + occ))
            else:

                match["occ"] = float(max(match["occ"], occ))
    merged.sort(key=lambda m: (m["d"], m["sym"]))

    sites = []
    occs = []
    for m in merged:
        sites.append((float(m["pos"][0]), float(m["pos"][1]),
                      float(m["pos"][2]), m["sym"]))
        occs.append(float(m["occ"]))
    if return_occupancy:
        return [(x, y, z, sym, occ)
                for (x, y, z, sym), occ in zip(sites, occs)]
    return (sites, occs) if with_occupancy else sites


def cif_hetero_cocupancy_branches(cif_path, absorber: str, rmax: float = 6.0,
                                  delta_z: int = 3,
                                  occ_min: float = 0.10) -> dict:
    """B11-1: Split heteronuclear co-occupied sites (e.g., Ti/Ru, Fe/Ni) into separate element branches.

    Standard ``read_cif_sites`` keeps only the majority-occupancy element for atoms within 0.08 Å, equivalent to a single-element approximation. Real co-occupied catalyst sites require separate branches so each element retains its own scattering amplitude and occupancy while sharing R and σ² (coupled via ``shared_bonds`` during fitting).

    Returns:
        Dict with keys:
            - ``single_element_approx`` (bool)
            - ``branches``: list of ``{"distance", "element", "occ", "degen", "shell", "n_geom"}``
            - ``shells``: list of ``{"distance", "n_geom", "branches"}``

    Degeneracy convention: geometric multiplicity N_geom is partitioned proportionally to occupancy such that ``Σ degen = N_geom``. Only heteronuclear branches satisfying |Z_a - Z_b| ≥ delta_z and occ ≥ occ_min are retained; homonuclear co-occupancy is treated as a single element.
    """
    sites5 = read_cif_sites(cif_path, absorber=absorber, rmax=rmax,
                            return_occupancy=True, merge_cocupancy=False)
    if not sites5:
        return {"single_element_approx": True, "branches": [], "shells": []}


    sites = []
    for (x, y, z, sym, occ) in sites5:
        pos = np.array([x, y, z], dtype=float)
        d = float(np.linalg.norm(pos))
        if d <= 0.1 or occ < float(occ_min):
            continue
        sites.append({"pos": pos, "element": str(sym), "occ": float(occ),
                      "distance": d})
    if not sites:
        return {"single_element_approx": True, "branches": [], "shells": []}
    sites.sort(key=lambda s: s["distance"])

    shells = []
    for s in sites:
        placed = False
        for sh in shells:



            if abs(sh["distance"] - s["distance"]) < 0.12:
                sh["members"].append(s)
                placed = True
                break
        if not placed:
            shells.append({"distance": s["distance"], "ref_pos": s["pos"],
                           "members": [s]})

    branches = []
    out_shells = []
    any_hetero = False
    for si, sh in enumerate(shells):



        unique_pos: list[np.ndarray] = []
        for m in sh["members"]:
            if not any(np.linalg.norm(m["pos"] - u) < 0.08
                       for u in unique_pos):
                unique_pos.append(m["pos"])
        n_geom = len(unique_pos)
        by_el: dict[str, dict] = {}
        for m in sh["members"]:
            el = m["element"]
            by_el.setdefault(el, {"occ_sum": 0.0, "count": 0})
            by_el[el]["occ_sum"] += m["occ"]
            by_el[el]["count"] += 1
        hetero = False
        if len(by_el) >= 2:
            zs = sorted(ATOMIC_NUMBER.get(el, 0) for el in by_el)
            hetero = (zs[-1] - zs[0]) >= int(delta_z)
        any_hetero = any_hetero or hetero
        shell_branches = []
        for el, agg in sorted(by_el.items()):
            degen_el = float(agg["occ_sum"])
            occ_shell = degen_el / max(n_geom, 1)
            branch = {
                "distance": float(sh["distance"]),
                "element": el,
                "occ": float(occ_shell),
                "degen": float(degen_el),
                "shell": int(si),
                "n_geom": int(n_geom),
            }
            shell_branches.append(branch)
            branches.append(branch)
        out_shells.append({
            "distance": float(sh["distance"]),
            "n_geom": int(n_geom),
            "single_element_approx": bool(not hetero),
            "branches": shell_branches,
        })

    return {"single_element_approx": bool(not any_hetero),
            "branches": branches, "shells": out_shells}







_PHASE_SOURCE_LOCK = threading.Lock()
_PHASE_SOURCE_LOCAL = threading.local()


def _set_phase_source(value: str, source_out: dict | None) -> None:
    _PHASE_SOURCE_LOCAL.value = value
    if source_out is not None:
        source_out["source"] = value
    with _PHASE_SOURCE_LOCK:
        path_total_phase.last_source = value


def phase_source_for_current_thread() -> str | None:
    """Return the source of the most recent ``path_total_phase`` call on the current thread (thread-safe)."""
    return getattr(_PHASE_SOURCE_LOCAL, "value", None)


def path_total_phase(datfile, k, source_out: dict | None = None):
    """B11-1: Return the total phase shift φ_tot(k) = 2δ_c + φ_s for a FEFF scattering path.

    Prefers the FEFF ``pha`` table (FeffDatFile.pha) linearly interpolated onto the requested k grid. For older or truncated files lacking ``pha``, falls back to Hilbert analytic-signal phase extraction from ``chi`` and records the source explicitly.

    Args:
        source_out: Optional dict populated with ``{"source": "feff_pha" | "hilbert_fallback"}``. Use this channel for concurrent calls; ``path_total_phase.last_source`` reflects only the last process-wide call and is intended solely for single-threaded diagnostics and regression assertions.

    Note:
        Phase is defined modulo 2π; since the FT depends only on e^{-iφ}, a constant phase offset does not shift peak positions.
    """
    from larch.xafs import feffpath

    k = np.asarray(k, dtype=float)
    p = feffpath(str(datfile))
    p.create_path_params()
    fd = getattr(p, "_feffdat", None)
    if fd is not None and hasattr(fd, "pha") and hasattr(fd, "k"):
        phi = np.interp(k, np.asarray(fd.k), np.asarray(fd.pha))
        _set_phase_source("feff_pha", source_out)
        return phi
    p._calc_chi()
    from scipy.signal import hilbert
    chi = np.asarray(p.chi, dtype=float)
    kp = np.asarray(p.k, dtype=float)
    z = hilbert(chi)
    arg = np.unwrap(np.angle(z))
    phi = np.interp(k, kp, arg - 2.0 * kp * float(p.reff))
    _set_phase_source("hilbert_fallback", source_out)
    return phi


path_total_phase.last_source = None


def cif_shell_occupancy_scale(cif_path, absorber: str,
                              rmax: float = 6.0,
                              absorber_fract=None) -> list:
    """Return ``(distance, element, occ)`` tuples for each CIF-expanded neighbor.

    Used by ``xafs_fit._ss_rows`` to match average shell occupancy by distance and element, scaling the FEFF geometric degeneracy to ``N_cryst = N_geom · mean(occ)``. Distances are geometric (matching FEFF Reff, without phase shift).
    """
    sites5 = read_cif_sites(cif_path, absorber=absorber,
                            absorber_fract=absorber_fract, rmax=rmax,
                            return_occupancy=True)
    return [(float(np.linalg.norm([x, y, z])), str(sym), float(occ))
            for (x, y, z, sym, occ) in sites5]


# ================================================================

# ================================================================

def run_feff6l(feffinp, workdir) -> list:
    """Invoke feff6l and return the generated list of feffNNNN.dat files.

    ``feffinp`` may be either raw feff.inp text or a path to an existing .inp file.
    """
    from larch.xafs import feff6l

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / "feff.inp"
    text = feffinp if "\n" in str(feffinp) else Path(feffinp).read_text()
    target.write_text(text, encoding="utf-8")

    feff6l(feffinp=str(target.resolve()), folder=str(workdir.resolve()), verbose=False)
    files = sorted(workdir.glob("feff0*.dat"))
    if not files:
        raise XAFSDataError("FEFF", f"{workdir} produced no feffNNNN.dat files; "
                                     f"check POTENTIALS / ATOMS sections of feff.inp")
    return files


def load_feff_path(datfile):
    """Load a single FEFF scattering path.

    Returns a FeffPathGroup whose parameters must be populated explicitly via ``set_path_parameters``.
    """
    from larch.xafs import feffpath

    path = feffpath(str(datfile))
    path.create_path_params()
    return path


def path_scatterer_symbol(path) -> str:
    """Extract the scattering element symbol directly from FEFF path geometry; never infer it from label text."""
    geom = getattr(path, "geom", None)
    if geom:
        try:
            symbol = str(geom[-1][0]).strip().capitalize()
        except (IndexError, TypeError):
            symbol = ""
        if symbol in ATOMIC_NUMBER:
            return symbol
    return ""


def describe_paths(datfiles, max_show: int = 6) -> list:
    """List (filename, Reff, degeneracy, nleg) for each FEFF path to assist shell selection."""
    from larch.xafs import feffpath

    summary = []
    for f in datfiles[:max_show]:
        p = feffpath(str(f))
        summary.append({"file": Path(f).name,
                        "reff": round(float(p.reff), 4),
                        "degeneracy": float(p.degen),
                        "legs": int(p.nleg)})
    return summary
