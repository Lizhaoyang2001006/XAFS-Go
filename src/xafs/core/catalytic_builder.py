#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""catalytic_builder.py -- Crystal-library-driven catalytic XAFS cluster modeling engine (v2.0).

Provides a fast three-stage pipeline without DFT relaxation: parent crystal extraction, geometric site finding, and parameterized physical distortion injection, exporting origin-aligned ``feff.inp`` files.

Capabilities:
    1. Slab cleaving and automatic Top/Bridge/Hollow anchoring.
    2. Bulk/framework doping with local radial relaxation.
    3. Parameterized perturbations (out-of-plane buckling, Gaussian static disorder, twist/Jahn-Teller distortion).
    4. Built-in support templates, local CIF parsing, and extensible database hooks.
"""

import argparse
import math
import sys
from pathlib import Path
import numpy as np

import xafs_writer


ATOMIC_INFO = {
    "H":  (1, 0.31),  "C":  (6, 0.76),  "N":  (7, 0.71),  "O":  (8, 0.66),
    "F":  (9, 0.57),  "Al": (13, 1.21), "Si": (14, 1.11), "P":  (15, 1.07),
    "S":  (16, 1.05), "Cl": (17, 1.02), "Ti": (22, 1.60), "V":  (23, 1.53),
    "Cr": (24, 1.39), "Mn": (25, 1.39), "Fe": (26, 1.32), "Co": (27, 1.26),
    "Ni": (28, 1.24), "Cu": (29, 1.32), "Zn": (30, 1.22), "Mo": (42, 1.54),
    "Ru": (44, 1.46), "Rh": (45, 1.42), "Pd": (46, 1.39), "Ag": (47, 1.45),
    "Ce": (58, 2.04), "Ir": (77, 1.41), "Pt": (78, 1.36), "Au": (79, 1.36)
}

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



CENTER_PROTECT_TOL_A = 1e-3
MIN_BOND_RATIO = 0.85
HARD_MIN_DISTANCE_A = 0.80
UNKNOWN_COVALENT_RADIUS_A = 1.0


def _covalent_radius(symbol: str) -> float:
    info = ATOMIC_INFO.get(str(symbol).capitalize())
    return float(info[1]) if info else UNKNOWN_COVALENT_RADIUS_A


def minimum_bond_distance(el_a: str, el_b: str,
                          min_ratio: float = MIN_BOND_RATIO) -> float:
    """Return the rigid-sphere lower bound: min_ratio x (covalent_radius_a + covalent_radius_b)."""
    return float(min_ratio) * (_covalent_radius(el_a) + _covalent_radius(el_b))


def check_collision_and_elevate(anchor_pos, anchor_el, surf_coords,
                                surf_elements, min_ratio: float = MIN_BOND_RATIO,
                                collision_info: dict | None = None):
    """P0.3: Elevate an adsorbed atom along +z using covalent-radius collision avoidance.

    Prevents unphysically short M-O distances (e.g., ~1.6 Å) that would introduce spurious high-frequency oscillations into sin(2kR + φ). Guarantees every M-X distance is at least ``min_ratio x (r_M + r_X)``. Optional ``collision_info`` records diagnostics without global mutable state.
    """
    pos = np.array(anchor_pos, dtype=float).reshape(-1).copy()
    if pos.size != 3:
        raise ValueError(f"anchor_pos must be a 3D coordinate; received {pos!r}")
    coords = np.asarray(surf_coords, dtype=float).reshape(-1, 3)
    elements = [str(e) for e in surf_elements]
    if coords.shape[0] != len(elements):
        raise ValueError("surf_coords and surf_elements lengths differ")

    info = {"elevated_A": 0.0, "n_violations": 0,
            "min_allowed_A": None, "nearest_before_A": None}
    if coords.shape[0]:
        allowed = np.array([minimum_bond_distance(anchor_el, el, min_ratio)
                            for el in elements], dtype=float)
        delta = pos[None, :] - coords
        current = np.linalg.norm(delta, axis=1)
        xy2 = delta[:, 0] ** 2 + delta[:, 1] ** 2
        violating = current < allowed
        info["n_violations"] = int(violating.sum())
        info["min_allowed_A"] = float(allowed.min())
        info["nearest_before_A"] = float(current.min())
        shift = 0.0
        for i in np.flatnonzero(violating):
            need2 = float(allowed[i] ** 2 - xy2[i])
            if need2 <= 0.0:

                continue
            needed_dz = math.sqrt(need2)
            actual_dz = float(pos[2] - coords[i, 2])
            shift = max(shift, needed_dz - actual_dz)
        if shift > 0.0:
            pos[2] += shift
            info["elevated_A"] = float(shift)
    if collision_info is not None:
        collision_info.update(info)
    return pos


def validate_cluster_distances(cluster_atoms, *, strict: bool = True):
    """P0.1: Validate pairwise minimum interatomic distances in a cluster.

    Raises an error for distances below ``HARD_MIN_DISTANCE_A`` (unphysical MT-sphere overlap that crashes FEFF) and warns below ``0.85·(r_a + r_b)`` (allowing legitimate short ionic bonds). Never clamps coordinates silently.
    """
    pts = np.asarray([[x, y, z] for el, x, y, z in cluster_atoms], dtype=float)
    els = [str(el) for el, x, y, z in cluster_atoms]
    n = len(els)
    if n < 2:
        return {"min_distance_A": None, "soft_violations": 0}
    hard_pairs, soft_pairs = [], []
    global_min = float("inf")
    for i in range(n - 1):
        d = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
        j_rel = int(np.argmin(d))
        j = i + 1 + j_rel
        dmin = float(d[j_rel])
        global_min = min(global_min, dmin)
        if dmin < HARD_MIN_DISTANCE_A:
            hard_pairs.append((i, j, dmin, els[i], els[j]))
        elif dmin < minimum_bond_distance(els[i], els[j]):
            soft_pairs.append((i, j, dmin, els[i], els[j]))
    if hard_pairs and strict:
        i, j, dmin, ea, eb = min(hard_pairs, key=lambda p: p[2])
        raise ValueError(
            f"Nonphysical cluster: {ea}(#{i})-{eb}(#{j}) distance {dmin:.3f} A < "
            f"{HARD_MIN_DISTANCE_A:.2f} A; FEFF Muffin-Tin spheres would overlap severely. "
            "A common cause is a ghost pair between the perturbed central absorber and an atom rewritten at the origin; "
            "check centre protection in inject_parameterized_distortions or cluster construction.")
    if soft_pairs:
        i, j, dmin, ea, eb = min(soft_pairs, key=lambda p: p[2])
        print(f"[WARN] Cluster has {len(soft_pairs)} bonds below the covalent-radius lower limit: "
              f"shortest {ea}-{eb} = {dmin:.3f} A; FEFF may report MT sphere overlap.")
    return {"min_distance_A": global_min,
            "soft_violations": len(soft_pairs),
            "hard_violations": len(hard_pairs)}



BUILTIN_PROTOTYPES = {
    "tio2_rutile": {
        "formula": "TiO2", "spacegroup": "P42/mnm",
        "cell": (4.594, 4.594, 2.959, 90.0, 90.0, 90.0),
        "atoms": [
            ("Ti", 0.0000, 0.0000, 0.0000),
            ("Ti", 0.5000, 0.5000, 0.5000),
            ("O",  0.3053, 0.3053, 0.0000),
            ("O",  0.6947, 0.6947, 0.0000),
            ("O",  0.8053, 0.1947, 0.5000),
            ("O",  0.1947, 0.8053, 0.5000),
        ]
    },
    "tio2_anatase": {
        "formula": "TiO2", "spacegroup": "I41/amd",
        "cell": (3.784, 3.784, 9.515, 90.0, 90.0, 90.0),
        "atoms": [
            ("Ti", 0.0, 0.0, 0.0),
            ("Ti", 0.0, 0.5, 0.25),
            ("Ti", 0.5, 0.5, 0.5),
            ("Ti", 0.5, 0.0, 0.75),
            ("O",  0.0, 0.0, 0.2081),
            ("O",  0.0, 0.0, 0.7919),
            ("O",  0.0, 0.5, 0.4581),
            ("O",  0.0, 0.5, 0.9581),
            ("O",  0.5, 0.5, 0.7081),
            ("O",  0.5, 0.5, 0.2919),
            ("O",  0.5, 0.0, 0.0419),
            ("O",  0.5, 0.0, 0.5419),
        ]
    },
    "ceo2": {
        "formula": "CeO2", "spacegroup": "Fm-3m",
        "cell": (5.411, 5.411, 5.411, 90.0, 90.0, 90.0),
        "atoms": [
            ("Ce", 0.0, 0.0, 0.0), ("Ce", 0.0, 0.5, 0.5),
            ("Ce", 0.5, 0.0, 0.5), ("Ce", 0.5, 0.5, 0.0),
            ("O",  0.25, 0.25, 0.25), ("O", 0.25, 0.25, 0.75),
            ("O",  0.25, 0.75, 0.25), ("O", 0.25, 0.75, 0.75),
            ("O",  0.75, 0.25, 0.25), ("O", 0.75, 0.25, 0.75),
            ("O",  0.75, 0.75, 0.25), ("O", 0.75, 0.75, 0.75),
        ]
    },
    "co3o4": {
        "formula": "Co3O4", "spacegroup": "F d -3 m :2",

        # Co2+ 8a(1/8,1/8,1/8) + Co3+ 16d(1/2,1/2,1/2) + O 32e(x,x,x).



        "expand": True,
        "cell": (8.084, 8.084, 8.084, 90.0, 90.0, 90.0),
        "atoms": [
            ("Co", 0.125, 0.125, 0.125),
            ("Co", 0.500, 0.500, 0.500),
            ("O",  0.263, 0.263, 0.263),
        ]
    },
    "zsm5_model": {
        "formula": "AlSiO4", "spacegroup": "Pnma",
        "cell": (20.07, 19.92, 13.42, 90.0, 90.0, 90.0),
        "atoms": [
            ("Si", 0.11, 0.06, 0.03), ("Si", 0.19, 0.17, 0.03),
            ("Al", 0.25, 0.12, 0.25), ("Si", 0.07, 0.12, 0.35),
            ("O",  0.15, 0.10, 0.00), ("O",  0.20, 0.12, 0.15),
            ("O",  0.25, 0.18, 0.25), ("O",  0.10, 0.05, 0.25),
        ]
    }
}


def _cell_matrix_from_params(a, b, c, alpha, beta, gamma):
    # alpha,beta,gamma in radians
    v = math.sqrt(1.0 - math.cos(alpha)**2 - math.cos(beta)**2 - math.cos(gamma)**2
                  + 2.0 * math.cos(alpha) * math.cos(beta) * math.cos(gamma))
    return np.array([
        [a, b * math.cos(gamma), c * math.cos(beta)],
        [0.0, b * math.sin(gamma), c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / math.sin(gamma)],
        [0.0, 0.0, c * v / math.sin(gamma)]
    ], dtype=float)


class CrystalModel:
    """Lightweight self-contained crystal and supercell model."""
    def __init__(self, cell_params, atoms, spacegroup="P1", prototype_id=None):
        # cell_params: (a, b, c, alpha, beta, gamma)
        self.a, self.b, self.c = cell_params[:3]
        self.alpha, self.beta, self.gamma = [math.radians(x) for x in cell_params[3:]]
        self.atoms = list(atoms)  # [(element, fx, fy, fz), ...]
        self.spacegroup = str(spacegroup or "P1")
        self.prototype_id = prototype_id
        self._init_cartesian_matrix()

    def _init_cartesian_matrix(self):

        self.m_frac2cart = _cell_matrix_from_params(
            self.a, self.b, self.c, self.alpha, self.beta, self.gamma)

    def to_cartesian(self, fx, fy, fz):
        return self.m_frac2cart @ np.array([fx, fy, fz])

    def _expanded_atoms(self):
        sg = (self.spacegroup or "P1").replace(" ", "")
        if sg in ("P1",):
            return list(self.atoms)
        try:
            import gemmi  # noqa: F401
            have_gemmi = True
        except Exception:
            have_gemmi = False
        if not have_gemmi:
            raise RuntimeError(
                f"Crystal space group is {self.spacegroup} (not P1); "
                f"gemmi must expand symmetry-equivalent sites before building a supercell; "
                f"gemmi is not installed; refusing to return incomplete atoms silently")




        try:
            import gemmi
            sgroup = gemmi.find_spacegroup_by_name(self.spacegroup)
            if sgroup is None:
                raise ValueError(f"gemmi cannot recognize space group {self.spacegroup!r}")
            out, seen = [], []
            for el, fx, fy, fz in self.atoms:
                for op in sgroup.operations():
                    x, y, z = op.apply_to_xyz([float(fx), float(fy), float(fz)])
                    f = np.array([x % 1.0, y % 1.0, z % 1.0], dtype=float)
                    dup = False
                    for g_el, g in seen:
                        if g_el != el:
                            continue
                        d = f - g
                        d -= np.round(d)
                        if float(np.linalg.norm(d)) < 1e-4:
                            dup = True
                            break
                    if dup:
                        continue
                    seen.append((el, f))
                    out.append((el, float(f[0]), float(f[1]), float(f[2])))
            return out if out else list(self.atoms)
        except Exception as exc:
            raise RuntimeError(
                f"Space group {self.spacegroup} requires gemmi symmetry expansion, which failed: {exc}"
            ) from exc

    def build_supercell(self, nx=3, ny=3, nz=3):
        """Construct a supercell to avoid periodic truncation artifacts."""
        base_atoms = self._expanded_atoms()
        new_atoms = []
        for ix in range(-nx, nx + 1):
            for iy in range(-ny, ny + 1):
                for iz in range(-nz, nz + 1):
                    for el, fx, fy, fz in base_atoms:
                        cx, cy, cz = self.to_cartesian(fx + ix, fy + iy, fz + iz)
                        new_atoms.append((el, cx, cy, cz))
        return new_atoms


def parse_cif_simple(cif_path: Path):
    """Expand a CIF into a full-unit-cell ``CrystalModel`` via gemmi symmetry expansion; raise explicitly on invalid, empty, or missing inputs."""
    import re

    import gemmi

    from xafs_core import XAFSDataError

    cif_path = Path(cif_path)
    if not cif_path.is_file():
        raise XAFSDataError("CIF", f"Explicit CIF input does not exist: {cif_path}")
    try:
        doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block() if len(doc) == 1 else doc[0]
        st = gemmi.make_small_structure_from_block(block)
        cell = st.cell
        all_sites = st.get_all_unit_cell_sites()
    except (RuntimeError, ValueError, IndexError) as exc:
        raise XAFSDataError(
            "CIF", f"Failed to parse {cif_path.name}: {exc}. "
                   f"check cell parameters, space group, and _atom_site_* loops") from exc

    atoms = []
    seen = []
    for site in all_sites:
        m = re.match(r"[A-Za-z]+", site.type_symbol.strip())
        if not m:
            continue
        el = m.group(0).capitalize()
        f = np.array([site.fract.x, site.fract.y, site.fract.z], dtype=float)

        dup = False
        for g_el, g in seen:
            if g_el != el:
                continue
            d = f - g
            d -= np.round(d)
            if float(np.linalg.norm(d)) < 1e-4:
                dup = True
                break
        if dup:
            continue
        seen.append((el, f))
        atoms.append((el, float(f[0]), float(f[1]), float(f[2])))

    if not atoms:
        raise XAFSDataError(
            "CIF", f"{cif_path.name} parsed to no atoms (empty cell / missing _atom_site_ loop); "
                   f"refusing silent fallback to a built-in prototype")
    return CrystalModel(
        (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma), atoms)


# =========================================================================

# =========================================================================

def _parse_miller(surface):
    if surface is None:
        return (0, 0, 1)
    if isinstance(surface, str):
        s = surface.strip().strip("()[]")
        if s.isdigit() and len(s) == 3:
            vals = [int(ch) for ch in s]
        else:
            parts = s.replace(",", " ").split()
            vals = [int(float(p)) for p in parts if p.strip()]
    else:
        vals = [int(v) for v in surface]
    if len(vals) != 3 or vals == [0, 0, 0]:
        raise ValueError(f"surface Miller indices must be three non-all-zero integers; received: {surface!r}")
    return tuple(vals)


def _rotation_align_to_z(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return np.eye(3)
    v = v / n
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(v, z))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    axis = np.cross(v, z)
    axis_n = np.linalg.norm(axis)
    if axis_n == 0:
        return np.eye(3)
    axis = axis / axis_n
    x, y, az = axis
    s = math.sqrt(max(0.0, 1.0 - c * c))
    C = 1.0 - c
    R = np.array([
        [c + x*x*C,     x*y*C - az*s, x*az*C + y*s],
        [y*x*C + az*s,  c + y*y*C,    y*az*C - x*s],
        [az*x*C - y*s,  az*y*C + x*s, c + az*az*C],
    ], dtype=float)
    return R


def cleave_miller_slab(model, hkl, nx: int = 2, ny: int = 2, nz: int = 2,
                       z_cleave: float | None = None):
    """Cleave a crystal along Miller plane (hkl) and return a flat slab oriented toward +z.

    Steps:
        1. Build a supercell (thickened automatically so half-thickness > 6 Å).
        2. Compute plane normal n_cart = h·b1 + k·b2 + l·b3 from reciprocal lattice vectors and rotate to +z.
        3. Cut at the largest interlayer gap near the slab center (z ≤ z_cut) to expose the target (hkl) surface.
        4. Translate the lateral center of the top terrace to (x=0, y=0) to avoid finite-supercell edges.
    """
    hkl_t = _parse_miller(hkl)
    M = model.m_frac2cart
    a1, a2, a3 = M[:, 0], M[:, 1], M[:, 2]
    vcell = float(np.dot(a1, np.cross(a2, a3)))
    if abs(vcell) < 1e-12:
        raise ValueError("Unit-cell volume is zero; cannot compute Miller-plane normal")
    b1 = np.cross(a2, a3) / vcell
    b2 = np.cross(a3, a1) / vcell
    b3 = np.cross(a1, a2) / vcell
    n_cart = hkl_t[0] * b1 + hkl_t[1] * b2 + hkl_t[2] * b3
    R = _rotation_align_to_z(n_cart)


    nx_e = max(int(nx), int(math.ceil(6.5 / max(float(np.linalg.norm(a1)), 1.0))))
    ny_e = max(int(ny), int(math.ceil(6.5 / max(float(np.linalg.norm(a2)), 1.0))))
    nz_e = max(int(nz), int(math.ceil(6.5 / max(float(np.linalg.norm(a3)), 1.0))))
    supercell = model.build_supercell(nx=nx_e, ny=ny_e, nz=nz_e)
    rot_atoms = [(el, *(R @ np.array([x, y, z], dtype=float)))
                 for el, x, y, z in supercell]
    coords = np.array([[x, y, z] for _, x, y, z in rot_atoms], dtype=float)
    zs = coords[:, 2]

    if z_cleave is None:
        z_med = float(np.median(zs))

        xy_med = np.median(coords[:, :2], axis=0)
        core_mask = np.linalg.norm(coords[:, :2] - xy_med[None, :], axis=1) <= 6.0
        z_core = np.sort(zs[core_mask]) if np.sum(core_mask) >= 12 else np.sort(zs)
        band = z_core[(z_core >= z_med - 2.0) & (z_core <= z_med + 2.0)]
        if band.size >= 4:
            gaps = np.diff(band)

            best_i = int(np.argmax(gaps))
            if gaps[best_i] > 0.35:
                z_cut = float(0.5 * (band[best_i] + band[best_i + 1]))
            else:
                z_cut = z_med
        else:
            z_cut = z_med
    else:
        z_cut = float(z_cleave)

    slab = [atom for atom in rot_atoms if atom[3] <= z_cut + 1e-6]
    if len(slab) < 4:
        raise ValueError(f"Miller plane {hkl_t} leaves too few atoms after z_cut={z_cut:.2f} A")


    slab_coords = np.array([[x, y, z] for _, x, y, z in slab], dtype=float)
    top_z = float(np.max(slab_coords[:, 2]))
    top_mask = slab_coords[:, 2] >= (top_z - 1.5)
    cx, cy = np.median(slab_coords[top_mask, :2], axis=0)
    return [(el, float(x - cx), float(y - cy), float(z))
            for el, x, y, z in slab]


def find_surface_anchoring_site(slab_atoms, site_type="top", anchor_atom="Pt",
                                target_bond=2.02, surface=None,
                                terrace_radius: float | None = None):
    """Automatically locate Top, Bridge, or Hollow adsorption sites on a slab surface. When ``terrace_radius`` is given, restrict the search to the central terrace region away from supercell edges."""
    coords = np.array([[x, y, z] for el, x, y, z in slab_atoms], dtype=float)
    elements = [el for el, x, y, z in slab_atoms]


    max_z = np.max(coords[:, 2])
    surf_mask = coords[:, 2] >= (max_z - 1.5)
    if terrace_radius is not None and terrace_radius > 0:
        xy_center = np.median(coords[surf_mask, :2], axis=0)
        in_terrace = np.linalg.norm(coords[:, :2] - xy_center[None, :], axis=1) <= float(terrace_radius)
        if np.any(surf_mask & in_terrace):
            surf_mask = surf_mask & in_terrace
    surf_indices = np.where(surf_mask)[0]
    surf_coords = coords[surf_indices]
    surf_elements = [elements[i] for i in surf_indices]


    center_idx = np.argmin(np.linalg.norm(surf_coords[:, :2], axis=1))
    c0 = surf_coords[center_idx]




    physical_target = minimum_bond_distance(
        anchor_atom, surf_elements[center_idx], min_ratio=1.0)
    target_bond = max(float(target_bond), physical_target)

    if site_type.lower() == "top":

        anchor_pos = c0 + np.array([0.0, 0.0, target_bond])
    elif site_type.lower() == "bridge":

        dists = np.linalg.norm(surf_coords - c0, axis=1)
        valid_pairs = np.where((dists > 1.5) & (dists < 3.5))[0]
        if len(valid_pairs) > 0:
            c1 = surf_coords[valid_pairs[0]]
            mid = 0.5 * (c0 + c1)
            half_d = 0.5 * np.linalg.norm(c0 - c1)
            h = math.sqrt(max(0.1, target_bond**2 - half_d**2))
            anchor_pos = mid + np.array([0.0, 0.0, h])
        else:
            anchor_pos = c0 + np.array([0.0, 0.0, target_bond])
    else:  # hollow

        dists = np.linalg.norm(surf_coords - c0, axis=1)
        sorted_idx = np.argsort(dists)
        if len(sorted_idx) >= 3:
            pts = surf_coords[sorted_idx[:3]]
            tri_center = np.mean(pts, axis=0)
            r_arm = np.mean(np.linalg.norm(pts[:, :2] - tri_center[:2], axis=1))
            h = math.sqrt(max(0.2, target_bond**2 - r_arm**2))
            anchor_pos = np.array([tri_center[0], tri_center[1], max_z + h])
        else:
            anchor_pos = c0 + np.array([0.0, 0.0, target_bond])

    collision = {}
    anchor_pos = check_collision_and_elevate(
        anchor_pos, anchor_atom, surf_coords, surf_elements,
        collision_info=collision)
    if collision.get("elevated_A", 0.0) > 0.05:
        print(f"[P0.3] Anchor site lifted by covalent-radius repulsion "
              f"{collision['elevated_A']:.3f} Å"
              f"(nearest bond {collision.get('nearest_before_A')} A -> lower limit "
              f"{collision.get('min_allowed_A')} Å)")
    return anchor_pos


def apply_bulk_doping(supercell_atoms, replace_el="Ti", dopant_el="Fe", relaxation=0.03):
    """Substitute a target lattice element and apply local radial relaxation to its first coordination shell."""
    replace_el = str(replace_el).strip().capitalize()
    dopant_el = str(dopant_el).strip().capitalize()
    dopant_idx = None

    center_dists = [math.sqrt(x**2 + y**2 + z**2) for el, x, y, z in supercell_atoms if el == replace_el]
    if not center_dists:
        present = sorted({el for el, *_ in supercell_atoms})
        raise ValueError(
            f"Substitution element {replace_el!r} not found in supercell (present: {present}); silent substitution of another element is forbidden")

    min_d = float("inf")
    for idx, (el, x, y, z) in enumerate(supercell_atoms):
        if el == replace_el:
            d = math.sqrt(x**2 + y**2 + z**2)
            if d < min_d:
                min_d = d
                dopant_idx = idx

    dopant_pos = np.array(supercell_atoms[dopant_idx][1:])
    new_atoms = []


    for idx, (el, x, y, z) in enumerate(supercell_atoms):
        pos = np.array([x, y, z])
        if idx == dopant_idx:
            new_atoms.append((dopant_el, x, y, z))
        else:
            r_vec = pos - dopant_pos
            dist = np.linalg.norm(r_vec)
            if dist < 2.8 and dist > 0.1:
                pos = dopant_pos + r_vec * (1.0 + relaxation)
            new_atoms.append((el, pos[0], pos[1], pos[2]))

    return new_atoms, dopant_pos


# =========================================================================

# =========================================================================

def inject_parameterized_distortions(cluster_atoms, center_pos, buckling_z=0.0,
                                     disorder_sigma=0.0, twist_angle=0.0):
    """Inject analytical geometric perturbations into a cluster:
        - ``buckling_z``: Out-of-plane polarization/stretch along z.
        - ``disorder_sigma``: 3D isotropic Gaussian static disorder N(0, sigma²).
        - ``twist_angle``: Rotation around z to emulate Jahn-Teller distortion.
    """
    distorted = []
    rad_twist = math.radians(twist_angle)

    for el, x, y, z in cluster_atoms:
        vec = np.array([x, y, z]) - center_pos
        dist = np.linalg.norm(vec)





        if dist <= CENTER_PROTECT_TOL_A:
            distorted.append((el, float(center_pos[0]),
                              float(center_pos[1]), float(center_pos[2])))
            continue


        if buckling_z != 0.0 and dist < 2.6:
            vec[2] += buckling_z


        if twist_angle != 0.0 and dist < 3.2:
            rot_z = np.array([
                [math.cos(rad_twist), -math.sin(rad_twist), 0.0],
                [math.sin(rad_twist),  math.cos(rad_twist), 0.0],
                [0.0,                  0.0,                 1.0]
            ])
            vec = rot_z @ vec


        if disorder_sigma > 0.0 and dist > 0.01:
            noise = np.random.normal(0.0, disorder_sigma, 3)
            vec += noise

        new_pos = center_pos + vec
        distorted.append((el, new_pos[0], new_pos[1], new_pos[2]))



    validate_cluster_distances(distorted, strict=True)
    return distorted


# =========================================================================

# =========================================================================

def export_cluster_feff(center_el, cluster_atoms, center_pos, rcut,
                        output_path: Path, edge: str | None = None):
    """Extract a local cluster within ``rcut``, align the absorber at the origin, and export ``feff.inp``.

    P1.2 single source of truth: delegates exclusively to ``artemis.build_feff_input`` so absorption edges use the proper FEFF ``HOLE`` card (K=1, L1=2, L2=3, L3=4), S₀² remains a fit-level parameter rather than hardcoded in FEFF input, and only the absorber receives ``ipot=0``. When ``edge`` is omitted, looks it up in ``absorber.ABSORBERS`` and raises explicitly for unknown elements.
    """
    from absorber import ABSORBERS


    from artemis import build_feff_input

    absorber = str(center_el).capitalize()
    if edge is None:
        cfg = ABSORBERS.get(absorber)
        if cfg is None:
            raise ValueError(
                f"Element {center_el!r} is not in absorber.ABSORBERS; cannot determine edge; "
                "pass edge= explicitly as 'K'/'L1'/'L2'/'L3'. "
                "Unknown elements never silently fall back to K (heavy-element L3 phase would be wrong).")
        edge = cfg.edge
    edge = str(edge).upper()
    if edge not in ("K", "L1", "L2", "L3"):
        raise ValueError(f"Unknown absorption edge {edge!r}; choices K / L1 / L2 / L3")


    validate_cluster_distances(cluster_atoms, strict=True)

    cx, cy, cz = (float(v) for v in center_pos)
    sites = []
    for el, x, y, z in cluster_atoms:
        r = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        if 0.001 < r <= float(rcut):
            sites.append((x - cx, y - cy, z - cz, str(el)))
    if not sites:
        raise ValueError(
            f"No scattering atoms within rcut={rcut} A; refusing to export empty feff.inp")

    text = build_feff_input(
        sites, absorber=absorber, edge=edge, rmax=float(rcut),
        title=(f"Catalytic algorithmic cluster: absorber {absorber}, "
               f"rcut={rcut} A, edge={edge}"))
    output_path = Path(output_path)
    xafs_writer.write_text(output_path, text, encoding="utf-8")
    print(f"[OK] Exported FEFF input (HOLE {edge}): {output_path} "
          f"({len(sites)} scattering atoms)")


def main():
    parser = argparse.ArgumentParser(description="Catalytic XAFS modeling tool v2.0 (crystal-library and algorithmic distortions)")
    parser.add_argument("--local-cif", default=None, help="Local CIF crystal-structure path")
    parser.add_argument("--db", choices=["cod", "matproj", "builtin"], default="builtin", help="Crystal database source")
    parser.add_argument("--formula", default="TiO2", help="Formula search keyword")
    parser.add_argument("--id", default=None, help="Database ID (for example COD number)")
    parser.add_argument("--surface", default=None, help="Surface Miller indices for cleavage, for example '1 1 1' or '1 1 0'")
    parser.add_argument("--anchor-atom", default=None, help="Metal atom anchored on the surface (for example Pt, Au)")
    parser.add_argument("--site-type", choices=["top", "bridge", "hollow"], default="bridge", help="Surface anchor site type")
    parser.add_argument("--replace", default=None, help="Host element replaced by bulk doping (for example Ti, Al)")
    parser.add_argument("--dopant", default=None, help="Bulk dopant element (for example Fe, Co)")
    parser.add_argument("--center", default=None, help="Specify central absorber element")


    parser.add_argument("--buckling-z", type=float, default=0.0, help="Out-of-plane buckling/stretch in A")
    parser.add_argument("--disorder-sigma", type=float, default=0.0, help="Gaussian static-disorder perturbation sigma in A")
    parser.add_argument("--twist-angle", type=float, default=0.0, help="Coordination bond-angle twist in degrees")
    parser.add_argument("--rcut", type=float, default=5.0, help="Local cluster cut-off radius in A")
    parser.add_argument("--edge", default=None, choices=["K", "L1", "L2", "L3"],
                        help="Absorption edge; defaults dynamically from absorber.py (Ce/Pt/Ir use L3). "
                             "Unlisted elements must be explicit and never silently fall back to K")
    parser.add_argument("-o", "--output", default="feff_cluster.inp", help="Exported FEFF filename")

    args = parser.parse_args()
    np.random.seed(42)


    if args.local_cif:
        model = parse_cif_simple(Path(args.local_cif))
    else:

        key = "tio2_rutile"
        f_low = str(args.formula).lower()
        if "zsm" in f_low:
            key = "zsm5_model"
        elif "co" in f_low or (args.center and args.center.lower() == "co"):
            key = "co3o4"
        elif "ceo2" in f_low:
            key = "ceo2"
        elif "anatase" in f_low:
            key = "tio2_anatase"
        proto = BUILTIN_PROTOTYPES.get(key, BUILTIN_PROTOTYPES["tio2_rutile"])


        sg = proto.get("spacegroup", "P1") if proto.get("expand") else "P1"
        model = CrystalModel(proto["cell"], proto["atoms"],
                             spacegroup=sg, prototype_id=key)


    if args.surface:
        hkl = _parse_miller(args.surface)
        supercell = cleave_miller_slab(model, hkl, nx=2, ny=2, nz=2)
    else:
        supercell = model.build_supercell(nx=2, ny=2, nz=2)


    if args.surface and args.anchor_atom:
        anchor_pos = find_surface_anchoring_site(
            supercell, site_type=args.site_type,
            anchor_atom=args.anchor_atom, surface=args.surface,
            terrace_radius=4.5)
        center_el = args.anchor_atom
        center_pos = anchor_pos
        cluster_atoms = supercell + [(args.anchor_atom, anchor_pos[0], anchor_pos[1], anchor_pos[2])]


    elif args.replace and args.dopant:
        doped_atoms, d_pos = apply_bulk_doping(supercell, replace_el=args.replace, dopant_el=args.dopant)
        center_el = args.dopant
        center_pos = d_pos
        cluster_atoms = doped_atoms


    else:
        center_el = args.center or model.atoms[0][0]

        c_candidates = [(math.sqrt(x**2+y**2+z**2), np.array([x, y, z])) for el, x, y, z in supercell if el == center_el]
        if not c_candidates:
            raise ValueError(f"Specified central atom {center_el!r} not found in supercell; cannot extract local cluster")
        c_candidates.sort(key=lambda item: item[0])
        center_pos = c_candidates[0][1]
        cluster_atoms = supercell


    distorted_atoms = inject_parameterized_distortions(
        cluster_atoms, center_pos, buckling_z=args.buckling_z,
        disorder_sigma=args.disorder_sigma, twist_angle=args.twist_angle
    )


    export_cluster_feff(center_el, distorted_atoms, center_pos, rcut=args.rcut,
                        output_path=Path(args.output), edge=args.edge)


if __name__ == "__main__":
    main()
