# -*- coding: utf-8 -*-
"""structure_lib.py -- motif registry (structural hypothesis library)
================================================================
Each motif represents one candidate local structure under a unified dual-source model:

    kind=crystal  Crystal skeleton: {cell, spacegroup, asym_sites} expanded
                  via gemmi (same engine as ``read_cif_sites``).
    kind=cluster  Cluster/molecule: Cartesian coordinates [(x, y, z, el), ...]
                  for SAC, DAC, DFT models, and non-periodic systems.

One-time registration workflow:
    skeleton/coordinates -> expand -> absorber-centered neighbor list
    -> geometric shell fingerprint ``shell_expect`` (for pre-screening)
    -> persist motif JSON to ``_structure_lib/<absorber>/<id>.json``
    -> deduplicate against existing entries within ``TOL_DUP``.

The library is curated manually; online lookup (e.g., COD API) only assists
registration and failures never affect existing entries. Motif JSON files
carry a ``version`` field recorded in ``meta.json`` for reproducibility.

Self-test: ``python structure_lib.py`` loads all motifs and prints fingerprints.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import artemis
from xafs_core import XAFSConfigError, XAFSDataError

from xafs.paths import FEFF_CACHE_ROOT as FEFF_CACHE, STRUCTURE_LIB_ROOT as LIB_ROOT


CACHE_ROOT = LIB_ROOT / "_wt_ref_cache"

DYNAMIC_CACHE = LIB_ROOT / "_dynamic_cache"

HETERO_CACHE = LIB_ROOT / "_hetero_cache"

SHELL_TOL = 0.08
TOL_DUP = 0.05
LIB_VERSION = 1


@dataclass
class Motif:
    """Single structural hypothesis; ``sites`` and ``shell_expect`` are generated on registration and persisted in JSON."""
    id: str
    absorber: str
    kind: str                          # "crystal" | "cluster" | "mixture"
    nuclearity: str                    # m1/m2/m3_6/cluster/np/crystal
    source: dict = field(default_factory=dict)
    cell: dict | None = None           # crystal: a,b,c,alpha,beta,gamma
    spacegroup: str | None = None
    asym_sites: list | None = None     # crystal: [{el,x,y,z,occ?,wyckoff?}]
    absorber_fract: list | None = None
    cif_path: str | None = None
    cache_dir: str | None = None

    sites: list | None = None
    shell_expect: list | None = None
    components: list | None = None     # kind=mixture: [{id, weight}, ...]
    size_model: dict | None = None
    notes: str = ""
    version: int = LIB_VERSION

    source_ref: str | None = None          # COD:xxxx / AMCSD:xxxx / user:...
    source_cif_sha256: str | None = None
    absorber_site: str | None = None
    occupancy_source: str | None = None    # explicit / implicit_1.0 / generated
    model_level: str | None = None         # crystal_cif / crystal_edited / prototype / cluster
    provenance_status: str | None = None   # verified_source_cif / source_ref_only / generated_only / constructed / unverified
    edits: list | None = None


    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @staticmethod
    def from_json(d: dict) -> "Motif":
        known = {f for f in Motif.__dataclass_fields__}
        return Motif(**{k: v for k, v in d.items() if k in known})


def geometric_shells(sites, absorber_tol: float = SHELL_TOL,
                     occs=None) -> list:
    """Compute the geometric shell fingerprint ``[{el, r, n}]`` sorted by ascending ``r`` from neighbor coordinates.

        Same-element neighbors separated by less than ``absorber_tol`` merge into one
        shell (``n`` = count, ``r`` = mean). When ``occs`` is provided, also records
        occupancy-weighted ``n_occ`` alongside unweighted geometric count ``n``.
        Because phase shifts are excluded, this fingerprint is strictly for
        FEFF-free pre-screening (exclusion, not confirmation).

    """
    rows = []
    for i, (x, y, z, el) in enumerate(sites):
        occ = float(occs[i]) if occs is not None else 1.0
        rows.append((el, float(np.linalg.norm([x, y, z])), occ))
    rows.sort(key=lambda t: (t[1], t[0]))
    shells = []
    for el, r, occ in rows:
        if shells and shells[-1]["el"] == el \
                and abs(r - shells[-1]["r"]) < absorber_tol:
            sh = shells[-1]
            sh["r"] = (sh["r"] * sh["n"] + r) / (sh["n"] + 1)
            sh["n"] += 1
            sh["n_occ"] += occ
        else:
            shells.append({"el": el, "r": r, "n": 1, "n_occ": occ})
    if occs is None:
        for sh in shells:
            del sh["n_occ"]
    return shells


def _cif_path(motif: Motif) -> Path:
    """Generate and persist a minimal CIF from a crystal skeleton for auditability and return its path.

        If ``motif.cif_path`` already points to an external CIF (e.g., experimental
        CIFs with partial or shared occupancy), return it directly without rebuilding.

    """
    if motif.cif_path:
        external = Path(motif.cif_path)
        if not external.is_file():
            raise XAFSDataError(
                "motif", f"{motif.id}: specified external cif_path does not exist: {external}; "
                         f"refusing silent fallback to asym_sites reconstruction")
        return external
    c = motif.cell or {}
    sg = motif.spacegroup
    if not c or not sg or not motif.asym_sites:
        raise XAFSDataError("motif", f"{motif.id}: crystal framework is missing cell/spacegroup/asym_sites")
    lines = [
        f"data_{motif.id}",



        "# generated_by: structure_lib._cif_path",
        f"# derived_from: motif={motif.id} absorber={motif.absorber} "
        f"spacegroup='{sg}' (asym_sites + symmetry expansion)",
        "# provenance: algorithm-generated minimal CIF; NOT an "
        "experimental/database source CIF — never a formal CN source",
        f"_cell_length_a {c['a']}",
        f"_cell_length_b {c.get('b', c['a'])}",
        f"_cell_length_c {c.get('c', c['a'])}",
        f"_cell_angle_alpha {c.get('alpha', 90)}",
        f"_cell_angle_beta {c.get('beta', 90)}",
        f"_cell_angle_gamma {c.get('gamma', 90)}",
        f"_symmetry_space_group_name_H-M '{sg}'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    for i, s in enumerate(motif.asym_sites, 1):
        lines.append(
            f"{s['el']}{i} {s['el']} {s['x']} {s['y']} {s['z']} "
            f"{s.get('occ', 1.0)}")
    cif_dir = LIB_ROOT / motif.absorber / "_cif"
    cif_dir.mkdir(parents=True, exist_ok=True)
    cif_path = cif_dir / f"{motif.id}.cif"
    cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cif_path


def expand_crystal(motif: Motif, rmax: float = 6.0) -> list:
    """Expand a crystal motif to a neighbor coordinate list by generating a minimal CIF and reusing ``artemis.read_cif_sites`` (single gemmi symmetry engine)."""
    return artemis.read_cif_sites(_cif_path(motif), motif.absorber, rmax=rmax,
                                  absorber_fract=motif.absorber_fract)


def expand_full(motif: Motif, rmax: float = 6.0):
    """Occupancy-preserving variant of ``expand`` returning ``(sites, occs | None)``; cluster motifs have no occupancy metadata."""
    if motif.kind == "crystal":
        return artemis.read_cif_sites(_cif_path(motif), motif.absorber,
                                      rmax=rmax,
                                      absorber_fract=motif.absorber_fract,
                                      with_occupancy=True)
    return expand(motif, rmax), None


def expand(motif: Motif, rmax: float = 6.0) -> list:
    """Unified dual-source entry point expanding any motif into a neighbor coordinate list."""
    if motif.kind == "mixture":
        raise XAFSDataError(
            "motif", f"{motif.id}: mixture has no independent coordinates; use "
                     f"the component motifs (chi is a weighted sum)")
    if motif.kind == "crystal":
        return expand_crystal(motif, rmax)
    if motif.kind == "cluster":
        if not motif.sites:
            raise XAFSDataError("motif", f"{motif.id}: cluster is missing sites")

        return [tuple(s) for s in motif.sites
                if float(np.linalg.norm(s[:3])) > 0.1]
    raise XAFSDataError("motif", f"{motif.id}: unknown kind={motif.kind!r}")


def register(motif: Motif, rmax: float = 6.0, overwrite: bool = False) -> Path:
    """Expand a motif, compute its fingerprint, deduplicate, and persist its JSON path.

        Rejects duplicates whose ``shell_expect`` matches an existing same-library
        motif within ``TOL_DUP`` with an identical element sequence.

        For ``kind="mixture"`` (multi-site absorbers), validates ``components``
        instead of expanding coordinates: referenced motifs must already exist in
        the same library, weights must be positive and sum to 1, and nested mixtures
        are disallowed.

    """
    lib_dir = LIB_ROOT / motif.absorber
    out = lib_dir / f"{motif.id}.json"
    if motif.kind == "mixture":
        _validate_components(motif, load_library(motif.absorber))
        motif.sites = None
        motif.shell_expect = None
    else:
        motif.sites, occs = expand_full(motif, rmax)
        motif.sites = [list(map(lambda v: round(v, 6) if isinstance(v, float) else v, s))
                       for s in motif.sites]
        motif.shell_expect = [
            {k: (round(v, 4) if isinstance(v, float) else v)
             for k, v in s.items() if k != "n_occ" or occs is not None}
            for s in geometric_shells(motif.sites, occs=occs)]
    if out.exists() and not overwrite:
        raise XAFSConfigError("motif", f"{motif.id} already exists (overwrite=False)")
    for other in load_library(motif.absorber):
        if other.id != motif.id and _same_fingerprint(other, motif):
            raise XAFSConfigError(
                "motif", f"{motif.id} duplicates the fingerprint of existing {other.id}; registration refused")
    lib_dir.mkdir(parents=True, exist_ok=True)


    from motif_provenance import PERSISTED_FIELDS, classify_motif
    fields = classify_motif(motif)
    for key in PERSISTED_FIELDS:
        value = fields.get(key)
        if key == "edits" and value is None:
            value = []
        setattr(motif, key, value)
    out.write_text(json.dumps(motif.to_json(), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return out


def _validate_components(motif: Motif, library: list) -> None:
    """Validate the ``components`` specification for ``mixture`` motifs during ``register``."""
    comps = motif.components
    if not comps:
        raise XAFSConfigError("motif", f"{motif.id}: mixture is missing components")
    ids, total = [], 0.0
    for comp in comps:
        try:
            cid, w = comp["id"], float(comp["weight"])
        except (KeyError, TypeError, ValueError):
            raise XAFSConfigError(
                "motif", f"{motif.id}: component entries must be {{\"id\", \"weight\"}}; "
                         f"received {comp!r}") from None
        if w <= 0:
            raise XAFSConfigError("motif", f"{motif.id}: weight must be >0; received {w}")
        total += w
        ids.append(cid)
        found = [m for m in library if m.id == cid]
        if not found:
            raise XAFSConfigError(
                "motif", f"{motif.id}: referenced {cid} is not in _structure_lib/"
                         f"{motif.absorber}; register component sites before the mixture")
        if found[0].components:
            raise XAFSConfigError("motif", f"{motif.id}: nested mixtures are not allowed")
    if abs(total - 1.0) > 1e-6:
        raise XAFSConfigError(
            "motif", f"{motif.id}: weights sum to {total}, expected 1")
    if len(set(ids)) != len(ids):
        raise XAFSConfigError("motif", f"{motif.id}: duplicate component references")


def _angular_signature(sites, bin_ang: float = 0.05) -> tuple:
    """Rotation- and translation-invariant angular topology fingerprint (review #19.5): sorted multiset of pairwise neighbor distances quantized by ``bin_ang``.

        Discriminates isomers sharing identical radial shells (e.g., square-planar
        MN4 vs. tetrahedral MN4 both have 4×N@1.96 Å, while N-N distances differ:
        ~2.77/3.92 Å vs. ~3.20 Å).

    """
    pts = [(float(s[0]), float(s[1]), float(s[2])) for s in (sites or [])]
    bins = []
    for i in range(len(pts)):
        xi, yi, zi = pts[i]
        for j in range(i + 1, len(pts)):
            xj, yj, zj = pts[j]
            dist = ((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2) ** 0.5
            bins.append(int(round(dist / bin_ang)))
    return tuple(sorted(bins))


def _same_fingerprint(a: Motif, b: Motif) -> bool:
    sa, sb = a.shell_expect or [], b.shell_expect or []
    if len(sa) != len(sb):
        return False

    if not all(x["el"] == y["el"] and abs(x["r"] - y["r"]) < TOL_DUP
               and x["n"] == y["n"] for x, y in zip(sa, sb)):
        return False

    return _angular_signature(a.sites) == _angular_signature(b.sites)


def load_library(absorber: str) -> list:
    """Load all motifs for an element sorted by ``id``."""
    lib_dir = LIB_ROOT / absorber
    if not lib_dir.is_dir():
        return []
    return [Motif.from_json(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(lib_dir.glob("*.json"))]






_FEFF_CACHE_VERSION = "feff6l-cards-v1"


def _feff_cache_key(inp: str, edge: str) -> str:
    """Hash the full normalized ``feff.inp`` text plus engine/card versions into a cache directory key (appending edge name for non-K edges).

        Any change in coordinates, ``RMAX``, absorption edge, or version constants
        invalidates the cache key automatically.

    """
    import hashlib
    key = hashlib.sha256(
        (_FEFF_CACHE_VERSION + "\n" + inp).encode("utf-8")).hexdigest()[:12]
    suffix = "" if edge == "K" else f"_{edge.lower()}"
    return f"{key}{suffix}"


def _feff_cache_complete(cache: Path, manifest: Path, inp_hash: str) -> bool:
    """Cache completeness check (review #19.5): verifies that the completion manifest exists, input hash/version match, and listed ``feff*.dat`` files are present with no stray leftovers.

        Incomplete caches from interrupted FEFF runs lack a manifest and trigger a
        clean rerun rather than reusing partial path sets.

    """
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if meta.get("input_sha256") != inp_hash:
        return False
    if meta.get("cache_version") != _FEFF_CACHE_VERSION:
        return False
    files = meta.get("files") or []
    if not files:
        return False
    actual = sorted(p.name for p in cache.glob("feff*.dat"))
    return actual == sorted(files)


def _write_feff_manifest(cache: Path, manifest: Path, inp_hash: str,
                         edge: str, rmax: float) -> None:
    """Atomically write the FEFF completion manifest (write ``.tmp``, then replace) after a successful run so interruptions never leave a partial manifest."""
    files = sorted(p.name for p in cache.glob("feff*.dat"))
    if not files:
        raise XAFSDataError(
            "FEFF", f"{cache}: FEFF generated no paths; refusing to write completion manifest")
    meta = {
        "cache_version": _FEFF_CACHE_VERSION,
        "input_sha256": inp_hash,
        "edge": edge,
        "rmax": rmax,
        "n_paths": len(files),
        "files": files,
    }
    tmp = manifest.with_name(manifest.name + ".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(manifest)


def ensure_feff(motif: Motif, rmax: float = 6.0, edge: str = "K") -> Path:
    """Ensure a complete FEFF cache exists for a motif and return the cache directory.

        Keyed by the hash of the full normalized ``feff.inp`` text and engine/card
        versions (plus edge name for non-K edges) so changes to coordinates, ``rmax``,
        edge, or version never reuse stale paths. Completeness is guarded by an
        atomically written ``_feff_complete.json`` manifest; partial caches are wiped
        and rerun. ``mixture`` motifs have no FEFF directory of their own; callers
        resolve paths from each component motif instead.

    """
    import hashlib
    import shutil
    if motif.kind == "mixture":
        raise XAFSDataError(
            "motif", f"{motif.id}: a mixture does not run FEFF itself; "
                     f"call ensure_feff for each referenced component site")
    inp = artemis.build_feff_input(motif.sites, absorber=motif.absorber,
                                   rmax=rmax, title=motif.id, edge=edge)
    inp_hash = hashlib.sha256(inp.encode("utf-8")).hexdigest()


    cache_root = Path(motif.cache_dir) if motif.cache_dir else FEFF_CACHE
    cache = cache_root / f"lib_{motif.id}_{_feff_cache_key(inp, edge)}"
    manifest = cache / "_feff_complete.json"
    if not _feff_cache_complete(cache, manifest, inp_hash):

        if cache.exists():
            shutil.rmtree(cache)
        artemis.run_feff6l(inp, cache)
        _write_feff_manifest(cache, manifest, inp_hash, edge, rmax)
    return cache


def import_cif(cif_path, motif_id: str, absorber: str,
               nuclearity: str = "crystal", source: dict | None = None,
               absorber_fract=None) -> Motif:
    """Import a full CIF via gemmi, extracting only the crystal skeleton (cell, space group, asymmetric unit) into a motif."""
    import gemmi
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block() if len(doc) == 1 else doc[0]
    st = gemmi.make_small_structure_from_block(block)
    cell = st.cell
    asym = []
    for site in st.sites:
        el = site.type_symbol.strip()
        import re
        m = re.match(r"[A-Za-z]+", el)
        if not m:
            continue
        asym.append({"el": m.group(0).capitalize(),
                     "x": round(float(site.fract.x), 5),
                     "y": round(float(site.fract.y), 5),
                     "z": round(float(site.fract.z), 5),
                     "occ": round(float(site.occ), 4),
                     "label": site.label})
    motif = Motif(
        id=motif_id, absorber=absorber, kind="crystal", nuclearity=nuclearity,
        source=source or {"type": "cif", "file": str(cif_path)},
        cell={"a": round(cell.a, 5), "b": round(cell.b, 5),
              "c": round(cell.c, 5), "alpha": round(cell.alpha, 3),
              "beta": round(cell.beta, 3), "gamma": round(cell.gamma, 3)},
        spacegroup=st.spacegroup_hm,
        asym_sites=asym, absorber_fract=absorber_fract)
    return motif


# ================================================================

# ================================================================



BOND_REF = {
    ("Fe", "O", "tet"): 1.86, ("Fe", "O", "oct"): 2.00,
    ("Co", "O", "tet"): 1.83, ("Co", "O", "oct"): 1.93,
    ("Ni", "O", "oct"): 2.05, ("Cu", "O", "oct"): 1.96,
    ("Si", "O", "tet"): 1.61, ("Al", "O", "tet"): 1.75,
    ("Fe", "N", None): 1.93, ("Co", "N", None): 1.90,
    ("Fe", "C", None): 1.99,
}


def substitute(host: Motif, host_el: str, dopant: str, site_fract,
               motif_id: str | None = None, relax_to: float | None = None,
               coord: str | None = None, rmax: float = 6.0) -> Motif:
    """Substitute a dopant at a specified host crystal site and return a cluster motif centered on the dopant.

        Applies isotropic radial scaling ``f = relax_to / d_min`` to the first shell
        (``d ≤ nearest * 1.25``) while preserving intra-shell splitting (e.g.,
        Jahn-Teller distortion); outer shells retain the host geometry. When
        ``relax_to`` is ``None``, looks up ``BOND_REF[(dopant, ligand, coord)]``
        and raises if missing rather than guessing.

    """
    if site_fract is None or len(site_fract) != 3:
        raise XAFSConfigError(
            "substitute", f"site_fract must be fractional coordinates of length 3; received {site_fract!r}; "
                          f"silent site selection is forbidden")
    host_el = host_el.capitalize()
    dopant = dopant.capitalize()
    sites = artemis.read_cif_sites(_cif_path(host), absorber=host_el,
                                   absorber_fract=site_fract, rmax=rmax)
    if not sites:
        raise XAFSDataError("substitute",
                            f"{host.id} {host_el}@{site_fract} expands to no sites")
    dists = [float(np.linalg.norm(s[:3])) for s in sites]
    d_min = min(dists)
    cutoff = d_min * 1.25
    ligands = {s[3] for s, d in zip(sites, dists) if d <= cutoff}
    if relax_to is None:
        if len(ligands) != 1:
            raise XAFSConfigError(
                "substitute", f"First shell contains multiple ligands {sorted(ligands)}; "
                              f"relax_to must be explicit")
        lig = next(iter(ligands))
        relax_to = BOND_REF.get((dopant, lig, coord)) \
            or BOND_REF.get((dopant, lig, None))
        if relax_to is None:
            raise XAFSConfigError(
                "substitute", f"BOND_REF has no ({dopant},{lig},{coord}); "
                              f"relax_to must be explicit")
    f = relax_to / d_min
    new_sites = [[x * f, y * f, z * f, el] if d <= cutoff else [x, y, z, el]
                 for (x, y, z, el), d in zip(sites, dists)]
    mid = motif_id or f"{host.id}__{dopant.lower()}_site"
    return Motif(
        id=mid, absorber=dopant, kind="cluster", nuclearity="m1",
        source={"type": "substitution", "host": host.id, "host_el": host_el,
                "site": [float(v) for v in site_fract],
                "relax_to": relax_to},
        sites=new_sites,
        notes=f"{host.id} {host_el} site substituted by {dopant}; first-shell scaling "
              f"{f:.3f} to {relax_to:.2f} A (in-layer splitting retained); long range keeps the host.")


def substitute_series(host: Motif, host_el: str, dopant: str,
                      relax_to: float | None = None, coord: str | None = None,
                      rmax: float = 6.0) -> list:
    """Substitute ``host_el`` at every crystallographically inequivalent site in the host crystal and return the candidate list; equivalent sites are deduplicated during ``register_series``."""
    targets = [s for s in (host.asym_sites or [])
               if s["el"] == host_el.capitalize()]
    if not targets:
        raise XAFSDataError("substitute",
                            f"{host_el} not found in {host.id} asym_sites")
    out = []
    for s in targets:
        label = str(s.get("wyckoff") or s.get("label")
                    or len(out) + 1).replace(" ", "")
        out.append(substitute(host, host_el, dopant,
                              [s["x"], s["y"], s["z"]],
                              motif_id=f"{host.id}__{dopant.lower()}_{label}",
                              relax_to=relax_to, coord=coord, rmax=rmax))
    return out


def register_series(motifs, rmax: float = 6.0):
    """Register motifs in batch, skipping and reporting fingerprint duplicates (equivalent sites) without aborting."""
    made, skipped = [], []
    for m in motifs:
        try:
            made.append(register(m, rmax=rmax))
        except XAFSConfigError as exc:
            skipped.append(f"{m.id}: {exc.message}")
    return made, skipped


# ================================================================

# ================================================================

def nanoparticle_model(host: Motif, size_nm: float,
                       rmax_shell: float = 4.0) -> dict:
    """Compute spherical-nanoparticle geometric coordination statistics by averaging shell neighbor counts relative to bulk as N-prior scaling factors.

        Adjusts N priors only without altering scattering physics (FEFF paths remain
        bulk); uses a hard-sphere cutoff without surface reconstruction or relaxation;
        below ~1 nm, statistical noise is high so outputs are priors only.

    """
    if not host.shell_expect:
        raise XAFSDataError("nanoparticle",
                            f"{host.id} is missing shell_expect; register it first")
    R = size_nm * 10.0 / 2.0
    sites = expand(host, rmax=R + rmax_shell + 1.0)
    origin = np.zeros(3)
    abs_el = host.absorber
    atoms = [(np.array(s[:3]), s[3]) for s in sites
             if np.linalg.norm(s[:3]) <= R]
    centers = [origin] + [p for p, el in atoms if el == abs_el]
    atoms_plus = atoms + [(origin, abs_el)]
    bulk = [sh for sh in host.shell_expect if sh["r"] <= rmax_shell]
    counts = np.zeros(len(bulk))
    for c in centers:
        for p, el in atoms_plus:
            d = float(np.linalg.norm(p - c))
            if d < 0.1 or d > rmax_shell:
                continue
            for j, sh in enumerate(bulk):
                if sh["el"] == el and abs(d - sh["r"]) < 0.15:
                    counts[j] += 1.0
                    break
    shells = []
    for sh, cnt in zip(bulk, counts):
        n_avg = float(cnt) / max(len(centers), 1)
        shells.append({"el": sh["el"], "r": sh["r"], "n_bulk": sh["n"],
                       "n_avg": round(n_avg, 3),
                       "scale": round(n_avg / sh["n"], 4) if sh["n"] else None})
    return {"size_nm": size_nm, "radius_A": R, "n_absorber": len(centers),
            "shells": shells}


def nanoparticle_motif(host: Motif, size_nm: float,
                       motif_id: str | None = None) -> Motif:
    """Attach a nanoparticle size model to a copy of a motif (``size_model`` field); caller handles registration."""
    model = nanoparticle_model(host, size_nm)
    data = host.to_json()
    data.update({"id": motif_id or f"{host.id}_np{size_nm:g}nm",
                 "nuclearity": "np", "size_model": model,
                 "notes": (host.notes or "")
                          + f"| {size_nm} nm spherical-particle geometric model, "
                            f"shell-N priors are in size_model"})
    return Motif.from_json(data)


# ================================================================

# ================================================================


_LIGAND_ELEMENTS = {"N", "O", "C", "S", "P", "F", "Cl", "Br", "I", "B", "Se"}
_CATALYTIC_DICT_KEYS = {
    "sac": {"type", "ligand", "n_coord", "bond_m_ligand", "axial",
            "axial_bond", "carbon_shell", "ring_radius"},
    "dac": {"type", "partner", "bond_length", "ligand", "n_coord",
            "ligand_bond"},
    "alloy": {"type", "partner", "x_partner", "r_aa", "r_ab",
              "n_total", "lattice"},
    "algo": {"type", "host", "surface", "anchor", "site", "replace",
             "dopant", "center", "buckling", "disorder", "twist", "rcut",
             "local_cif"},
}



_FCC12_DIRS = [
    (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0),
    (1.0, 0.0, 1.0), (1.0, 0.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, 0.0, -1.0),
    (0.0, 1.0, 1.0), (0.0, 1.0, -1.0), (0.0, -1.0, 1.0), (0.0, -1.0, -1.0),
]
_BCC8_DIRS = [
    (1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, -1.0, 1.0), (1.0, -1.0, -1.0),
    (-1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0),
    (-1.0, -1.0, -1.0),
]


def _dynamic_cache_dir(payload: dict) -> Path:
    """Return a deterministic, cross-process-stable cache directory for a dynamic motif keyed by structural parameter hash."""
    import hashlib
    key = hashlib.md5(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    out = DYNAMIC_CACHE / f"{payload.get('type', 'motif')}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _finalize_dynamic_motif(motif: Motif, payload: dict) -> Motif:
    """Compute the geometric fingerprint, persist ``motif.json``, and bind the FEFF cache directory."""
    import catalytic_builder as cb
    motif.sites = [[round(float(v), 6) if isinstance(v, float) else v
                    for v in s] for s in motif.sites]



    check_atoms = [(str(motif.absorber).capitalize(), 0.0, 0.0, 0.0)]
    check_atoms += [(str(s[3]), float(s[0]), float(s[1]), float(s[2]))
                    for s in motif.sites]
    try:
        cb.validate_cluster_distances(check_atoms, strict=True)
    except ValueError as exc:
        raise XAFSConfigError("motif", f"{motif.id} geometry is nonphysical: {exc}") from exc
    motif.shell_expect = geometric_shells(motif.sites)
    cache_dir = _dynamic_cache_dir(payload)
    motif.cache_dir = str(cache_dir)
    (cache_dir / "motif.json").write_text(
        json.dumps(motif.to_json(), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return motif


def build_algorithmic_catalytic_motif(absorber: str, spec: dict) -> Motif:
    """v2.0 crystal-library-driven and algorithmic-distortion catalytic motif builder (DFT-free millisecond generation)."""
    import catalytic_builder as cb
    import math
    import numpy as np

    sym = str(absorber).capitalize()
    host = str(spec.get("host", "TiO2"))
    local_cif = spec.get("local_cif")
    surface = spec.get("surface")
    anchor = spec.get("anchor", sym)
    site_type = str(spec.get("site", "bridge")).lower()
    replace_el = spec.get("replace")
    dopant_el = spec.get("dopant", sym)
    center_el = spec.get("center", sym)
    buckling_z = float(spec.get("buckling", 0.0))
    disorder_sigma = float(spec.get("disorder", 0.0))
    twist_angle = float(spec.get("twist", 0.0))
    rcut = float(spec.get("rcut", 5.0))



    cleave_hkl = None
    if surface:
        s_norm = str(surface).strip().lower()
        if s_norm.startswith(("cleave:", "slab:")):
            raw_hkl = str(surface).split(":", 1)[1].strip()
            try:
                cleave_hkl = cb._parse_miller(raw_hkl)
            except ValueError as exc:
                raise XAFSConfigError("motif", f"Invalid surface-cleavage Miller indices: {exc}") from exc
        elif s_norm not in ("generic", "top", "surface", "slab"):
            raise XAFSConfigError(
                "motif",
                f"Surface/facet {surface!r} does not explicitly enable planar cleavage: use "
                f"surface='cleave:{surface}' for real Miller-plane cleavage, "
                f"or surface='generic' (generic top-layer anchoring). A bare facet label "
                f"is not treated as an implemented geometry.")

    np.random.seed(42)


    if local_cif:
        model = cb.parse_cif_simple(Path(local_cif))
    else:
        f_low = host.strip().lower()
        if f_low in cb.BUILTIN_PROTOTYPES:
            key = f_low
        elif "zsm" in f_low:
            key = "zsm5_model"
        elif f_low in ("co3o4", "co_spinel"):
            key = "co3o4"
        elif "ceo2" in f_low:
            key = "ceo2"
        elif "anatase" in f_low:
            key = "tio2_anatase"
        elif f_low in ("tio2", "rutile", "tio2_rutile"):
            key = "tio2_rutile"
        else:
            raise XAFSConfigError(
                "motif", f"Unknown built-in host={host!r}; choices "
                         f"{sorted(cb.BUILTIN_PROTOTYPES)} or pass local_cif")
        proto = cb.BUILTIN_PROTOTYPES[key]




        sg = proto.get("spacegroup", "P1") if proto.get("expand") else "P1"
        model = cb.CrystalModel(proto["cell"], proto["atoms"],
                                spacegroup=sg, prototype_id=key)


    if cleave_hkl is not None:
        supercell = cb.cleave_miller_slab(model, cleave_hkl, nx=2, ny=2, nz=2)
    else:
        supercell = model.build_supercell(nx=2, ny=2, nz=2)


    if surface:
        anchor_pos = cb.find_surface_anchoring_site(
            supercell, site_type=site_type, anchor_atom=anchor,
            terrace_radius=(4.5 if cleave_hkl is not None else None))
        center_atom = anchor
        center_pos = anchor_pos
        cluster_atoms = supercell + [(anchor, anchor_pos[0], anchor_pos[1], anchor_pos[2])]
    elif replace_el:
        doped_atoms, d_pos = cb.apply_bulk_doping(supercell, replace_el=replace_el, dopant_el=dopant_el)
        center_atom = dopant_el
        center_pos = d_pos
        cluster_atoms = doped_atoms
    else:
        center_atom = center_el
        c_candidates = [(math.sqrt(x**2+y**2+z**2), np.array([x, y, z])) for el, x, y, z in supercell if el == center_atom]
        if not c_candidates:
            raise XAFSConfigError(
                "motif", f"Specified central atom {center_atom!r} not found in {host!r} supercell; "
                         f"refusing silent fallback to origin (0,0,0)")
        c_candidates.sort(key=lambda item: item[0])
        center_pos = c_candidates[0][1]
        cluster_atoms = supercell


    distorted = cb.inject_parameterized_distortions(cluster_atoms, center_pos, buckling_z=buckling_z,
                                                    disorder_sigma=disorder_sigma, twist_angle=twist_angle)


    sites = []
    for el, x, y, z in distorted:
        r = math.sqrt((x - center_pos[0])**2 + (y - center_pos[1])**2 + (z - center_pos[2])**2)
        if 0.001 < r <= rcut:
            sites.append([round(float(x - center_pos[0]), 5), round(float(y - center_pos[1]), 5), round(float(z - center_pos[2]), 5), el])

    sites.sort(key=lambda s: math.sqrt(s[0]**2 + s[1]**2 + s[2]**2))
    payload = {
        "type": "algo", "absorber": sym, "host": host,
        "local_cif": str(local_cif) if local_cif else None,
        "center": center_el, "surface": surface,
        "anchor": anchor, "site": site_type, "replace": replace_el,
        "dopant": dopant_el, "buckling": buckling_z, "disorder": disorder_sigma,
        "twist": twist_angle, "rcut": rcut
    }
    import re as _re
    motif_id = f"algo_{sym}_{host.replace(' ', '_')}"
    if surface:
        safe_surf = _re.sub(r"[^A-Za-z0-9_.-]+", "_", str(surface).strip()).strip("_")
        motif_id += f"_s{safe_surf}_{site_type}"
    if replace_el: motif_id += f"_rep{replace_el}"
    if buckling_z != 0.0: motif_id += f"_b{buckling_z:.2f}"
    if disorder_sigma != 0.0: motif_id += f"_d{disorder_sigma:.2f}"

    motif = Motif(
        id=motif_id, absorber=sym, kind="cluster", nuclearity="mononuclear",
        source={"type": "algorithmic_v2", "host": host, "surface": surface},
        sites=sites,
        notes=f"v2.0 algorithmic catalytic structure: host={host}, perturbations(buckling={buckling_z}, disorder={disorder_sigma})"
    )
    return _finalize_dynamic_motif(motif, payload)


def build_sac_motif(
    absorber: str,
    ligand: str = "N",
    n_coord: int = 4,
    bond_m_ligand: float = 2.00,
    axial: str | None = None,
    axial_bond: float = 2.10,
    carbon_shell: bool = True,
    ring_radius: float = 2.90,
) -> Motif:
    """B13-1: Build a dynamic single-atom catalyst (SAC) motif.

        Geometry is generated by ``artemis.sac_cluster_sites`` (absorber at origin)
        and cached under ``_structure_lib/_dynamic_cache/<hash>/`` without writing
        to ``_structure_lib/<absorber>/*.json`` so default identification rankings
        remain unaffected.

    """
    sym = str(absorber).capitalize()
    if sym not in artemis.ATOMIC_NUMBER:
        raise XAFSConfigError("SAC", f"Unknown absorber element {absorber!r}")
    lig = str(ligand).capitalize()
    sites = artemis.sac_cluster_sites(
        bond_m_ligand=float(bond_m_ligand), ligand=lig,
        n_coord=int(n_coord), axial=axial, axial_bond=float(axial_bond),
        carbon_shell=bool(carbon_shell), ring_radius=float(ring_radius))
    payload = {"type": "sac", "absorber": sym, "ligand": lig,
               "n_coord": int(n_coord), "bond_m_ligand": float(bond_m_ligand),
               "axial": (None if not axial else str(axial).capitalize()),
               "axial_bond": float(axial_bond),
               "carbon_shell": bool(carbon_shell),
               "ring_radius": float(ring_radius)}
    motif_id = f"sac_{sym}_{lig}{int(n_coord)}_{float(bond_m_ligand):.2f}"
    if axial:
        motif_id += f"_ax{payload['axial']}{float(axial_bond):.2f}"
    motif_id += (f"_C{float(ring_radius):.2f}" if carbon_shell else "_noC")
    motif = Motif(
        id=motif_id, absorber=sym, kind="cluster", nuclearity="mononuclear",
        source={"type": "constructed", "module": "B13-1",
                "ref": "SAC planar M-N4 plus optional axial ligand / carbon shell"},
        sites=[list(s) for s in sites],
        notes=(f"Dynamic SAC hypothesis: {sym}-{lig}{int(n_coord)}"
               f"@{float(bond_m_ligand):.2f} Å"
               + (f", axial {payload['axial']}@{float(axial_bond):.2f} A"
                  if axial else ", no axial ligand")
               + (", carbon support shell included" if carbon_shell else ", no carbon shell")
               + "; geometry is constructed and should be DFT-refined before quantitative use."))
    return _finalize_dynamic_motif(motif, payload)


def build_dac_motif(
    absorber: str,
    partner: str,
    bond_length: float = 2.50,
    ligand: str = "N",
    n_coord: int = 4,
    ligand_bond: float = 2.00,
) -> Motif:
    """B13-1: Build a dynamic dual-atom catalyst (DAC) motif including the M1-M2 metal-bond path."""
    sym = str(absorber).capitalize()
    par = str(partner).capitalize()
    for el in (sym, par):
        if el not in artemis.ATOMIC_NUMBER:
            raise XAFSConfigError("DAC", f"Unknown element {el!r}")
    if sym == par:
        raise XAFSConfigError("DAC", "absorber and partner cannot be identical (use SAC for homonuclear dimers)")
    lig = str(ligand).capitalize()
    sites = artemis.diatomic_m1m2_sites(
        m1=sym, m2=par, bond_length=float(bond_length), ligand=lig,
        n_coord=int(n_coord), ligand_bond=float(ligand_bond))
    payload = {"type": "dac", "absorber": sym, "partner": par,
               "bond_length": float(bond_length), "ligand": lig,
               "n_coord": int(n_coord), "ligand_bond": float(ligand_bond)}
    motif_id = (f"dac_{sym}_{par}_{float(bond_length):.2f}"
                f"_{lig}{int(n_coord)}_{float(ligand_bond):.2f}")
    motif = Motif(
        id=motif_id, absorber=sym, kind="cluster", nuclearity="binuclear",
        source={"type": "constructed", "module": "B13-1",
                "ref": "DAC direct M1-M2 metal bond plus planar ligands on both metals"},
        sites=[list(s) for s in sites],
        notes=(f"Dynamic DAC hypothesis: {sym}-{par} {float(bond_length):.2f} A"
               f" + {sym}-{lig}{int(n_coord)}@{float(ligand_bond):.2f} Å; "
               "M-M path existence must be judged by Hamilton F-test, not Rf alone."))
    return _finalize_dynamic_motif(motif, payload)


def build_alloy_motif(
    absorber: str,
    partner: str,
    x_partner: float = 0.5,
    r_aa: float | None = None,
    r_ab: float | None = None,
    n_total: int = 12,
    lattice: str = "fcc",
) -> Motif:
    """B17-2: Build a CIF-free dynamic bimetallic nanoalloy motif.

        Places first-shell neighbors along the 12 fcc cuboctahedral vectors (or 8
        bcc corner vectors), assigning the first ``n_ab`` positions to ``partner``
        and the rest to ``absorber`` to generate homonuclear A-A and heteronuclear
        A-B paths. Cached under ``_dynamic_cache/alloy_<hash>`` with zero impact on
        default library rankings.

    """
    sym = str(absorber).capitalize()
    par = str(partner).capitalize()
    lat = str(lattice).strip().lower()
    if sym not in artemis.ATOMIC_NUMBER:
        raise XAFSConfigError("ALLOY", f"Unknown absorber element {absorber!r}")
    if par not in artemis.ATOMIC_NUMBER:
        raise XAFSConfigError("ALLOY", f"Unknown partner element {partner!r}")
    if sym == par:
        raise XAFSConfigError(
            "ALLOY", "absorber and partner cannot be identical (use a crystal motif for homonuclear systems)")
    if lat not in ("fcc", "hcp", "bcc"):
        raise XAFSConfigError(
            "ALLOY", f"lattice={lattice!r} supports only 'fcc' / 'hcp' / 'bcc'")
    xb = float(x_partner)
    if not (np.isfinite(xb) and 0.0 < xb < 1.0):
        raise XAFSConfigError(
            "ALLOY", f"x_partner={x_partner!r} must be within (0, 1)")
    n_tot = int(n_total)
    if n_tot < 2:
        raise XAFSConfigError("ALLOY", f"n_total={n_total!r} must be >= 2")

    dirs = _BCC8_DIRS if lat == "bcc" else _FCC12_DIRS
    if n_tot > len(dirs):
        raise XAFSConfigError(
            "ALLOY", f"n_total={n_tot} exceeds the {lat} first-shell direction count {len(dirs)}")
    dirs = [np.asarray(d, dtype=float) / np.linalg.norm(d) for d in dirs[:n_tot]]

    r_cov_a = artemis.COVALENT_RADII.get(sym)
    r_cov_b = artemis.COVALENT_RADII.get(par)
    if r_cov_a is None or r_cov_b is None:
        raise XAFSConfigError(
            "ALLOY", f"Missing covalent radii: {sym}={r_cov_a!r}, {par}={r_cov_b!r}")
    raa = 2.0 * float(r_cov_a) if r_aa is None else float(r_aa)
    rab = (float(r_cov_a) + float(r_cov_b)
           if r_ab is None else float(r_ab))
    for name, val in (("r_aa", raa), ("r_ab", rab)):
        if not (np.isfinite(val) and val > 0.0):
            raise XAFSConfigError(
                "ALLOY", f"{name}={val!r} must be finite and positive")

    if abs(raa - rab) < 0.01:
        same = 0.5 * (raa + rab)
        raa = rab = same

    n_ab_raw = n_tot * xb
    n_ab_int = int(round(n_ab_raw))
    n_ab = max(1, min(n_tot - 1, n_ab_int))
    n_aa = n_tot - n_ab


    actual_x = n_ab / n_tot
    comp_note = ""
    if abs(actual_x - xb) > 1e-9:
        clamped = n_ab_int != n_ab
        comp_note = (
            f" WARNING composition discretization: requested x_{par}={xb:.4f}, discrete first shell n_total={n_tot} "
            f"models x={actual_x:.4f} ({n_ab}/{n_tot} {par} atoms)"
            + (f"; requested composition is outside representable range [1/{n_tot}, {n_tot - 1}/{n_tot}] and "
               f"was clamped; increase n_total or use an ensemble average for exact composition."
               if clamped else "; increase n_total for exact composition."))
    partner_indices = ({int(k * len(dirs) // n_ab) for k in range(n_ab)}
                       if n_ab > 0 else set())
    sites = []
    for i, u in enumerate(dirs):
        if i in partner_indices:
            sites.append([float(u[0] * rab), float(u[1] * rab),
                          float(u[2] * rab), par])
        else:
            sites.append([float(u[0] * raa), float(u[1] * raa),
                          float(u[2] * raa), sym])

    import hashlib

    payload = {"type": "alloy", "absorber": sym, "partner": par,
               "x_partner": xb, "r_aa": raa, "r_ab": rab,
               "n_total": n_tot, "lattice": lat}
    key = hashlib.md5(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    motif = Motif(
        id=f"alloy_{sym.lower()}_{par.lower()}_{key[:8]}",
        absorber=sym, kind="cluster", nuclearity="alloy",
        source={"type": "dynamic_alloy", "partner": par,
                "x_partner": xb, "x_partner_actual": actual_x,
                "r_aa": raa, "r_ab": rab,
                "n_total": n_tot, "lattice": lat},
        sites=sites,
        notes=(f"Dynamic bimetallic alloy hypothesis: {sym}-{sym} {raa:.3f} A x{n_aa}, "
               f"{sym}–{par} {rab:.3f} Å ×{n_ab} (x_{par}={xb:.3f}, "
               f"{lat} first shell with {n_tot} directions); "
               "disorder/order/segregation is judged by Cowley parameters." + comp_note))
    return _finalize_dynamic_motif(motif, payload)


def parse_catalytic_cluster_spec(absorber: str, spec) -> Motif:
    """B13-1: Normalize a ``str``, ``dict``, or existing ``Motif`` into a dynamic catalytic motif.

        Case-insensitive, comma-separated string syntax::

            SAC:   "sac:N4@2.00,axial=O@2.10,C@2.90"
                   "sac:N4@2.00,axial=O@2.10,C=none"
            DAC:   "dac:Co@2.50,N4@2.00"
            Alloy: "alloy:Co@2.64,Pt@2.76,x=0.25,n=12"
                   "alloy:partner=Co,r_ab=2.64,r_aa=2.76,x=0.25"

        Dict keys follow the parameter names of ``build_sac_motif``,
        ``build_dac_motif``, and ``build_alloy_motif``.

    """
    if isinstance(spec, Motif):
        if str(spec.absorber).capitalize() != str(absorber).capitalize():
            raise XAFSConfigError(
                "motif", f"Catalytic motif absorber {spec.absorber!r} and "
                         f"--absorber {absorber!r} are inconsistent")
        return spec
    if isinstance(spec, dict):
        return _catalytic_from_dict(absorber, spec)
    if isinstance(spec, str):
        return _catalytic_from_dict(
            absorber, _parse_catalytic_string(spec, absorber))
    raise XAFSConfigError(
        "motif", f"Cannot parse catalytic model {spec!r}; expected str / dict / Motif")


def _catalytic_from_dict(absorber: str, spec: dict) -> Motif:
    if not isinstance(spec, dict):
        raise XAFSConfigError("motif", f"Catalytic model must be a dictionary; received {type(spec).__name__}")
    kind = str(spec.get("type", "sac")).strip().lower()
    if kind not in ("sac", "dac", "alloy", "algo"):
        raise XAFSConfigError(
            "motif", f"Catalytic model type={kind!r} supports only sac / dac / alloy")
    unknown = set(spec) - _CATALYTIC_DICT_KEYS[kind]
    if unknown:
        raise XAFSConfigError(
            "motif", f"{kind} specification has unknown keys {sorted(unknown)}; "
                     f"allowed: {sorted(_CATALYTIC_DICT_KEYS[kind])}")
    if kind == "alloy":
        if spec.get("partner") is None:
            raise XAFSConfigError(
                "motif", "alloy specification requires partner (second metal element)")
        return build_alloy_motif(
            absorber, str(spec["partner"]),
            x_partner=float(spec.get("x_partner", 0.5)),
            r_aa=(None if spec.get("r_aa") is None else float(spec["r_aa"])),
            r_ab=(None if spec.get("r_ab") is None else float(spec["r_ab"])),
            n_total=int(spec.get("n_total", 12)),
            lattice=str(spec.get("lattice", "fcc")))
    if kind == "algo":
        return build_algorithmic_catalytic_motif(absorber, spec)
    if kind == "sac":
        axial = spec.get("axial")
        return build_sac_motif(
            absorber, ligand=spec.get("ligand", "N"),
            n_coord=int(spec.get("n_coord", 4)),
            bond_m_ligand=float(spec.get("bond_m_ligand", 2.00)),
            axial=(None if axial in (None, "", "none", "None") else str(axial)),
            axial_bond=float(spec.get("axial_bond", 2.10)),
            carbon_shell=bool(spec.get("carbon_shell", True)),
            ring_radius=float(spec.get("ring_radius", 2.90)))
    if spec.get("partner") is None:
        raise XAFSConfigError("motif", "dac specification requires partner (M2 element)")
    return build_dac_motif(
        absorber, str(spec["partner"]),
        bond_length=float(spec.get("bond_length", 2.50)),
        ligand=spec.get("ligand", "N"),
        n_coord=int(spec.get("n_coord", 4)),
        ligand_bond=float(spec.get("ligand_bond", 2.00)))


def _parse_catalytic_string(spec: str, absorber: str | None = None) -> dict:
    """Parse compact SAC/DAC/alloy specification strings without using ``eval`` or ``exec``."""
    import re

    text = str(spec).strip()
    low = text.lower()
    if low.startswith("sac:"):
        kind, body = "sac", text[4:]
    elif low.startswith("dac:"):
        kind, body = "dac", text[4:]
    elif low.startswith("alloy:"):
        return _parse_alloy_string(absorber, text[6:], spec)
    elif low.startswith("algo:"):
        out = {"type": "algo"}
        tokens = [t.strip() for t in text[5:].split(",") if t.strip()]
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                k = k.strip().lower()
                v = v.strip()
                if k in ("buckling", "buckling_z", "buckling-z"):
                    out["buckling"] = float(v)
                elif k in ("disorder", "disorder_sigma", "disorder-sigma"):
                    out["disorder"] = float(v)
                elif k in ("twist", "twist_angle", "twist-angle"):
                    out["twist"] = float(v)
                elif k in ("rcut", "r_cut"):
                    out["rcut"] = float(v)
                elif k == "host":
                    out["host"] = v
                elif k == "surface":
                    out["surface"] = v
                elif k == "anchor":
                    out["anchor"] = v.capitalize()
                elif k in ("site", "site_type", "site-type"):
                    out["site"] = v.lower()
                elif k == "replace":
                    out["replace"] = v.capitalize()
                elif k == "dopant":
                    out["dopant"] = v.capitalize()
                elif k == "center":
                    out["center"] = v.capitalize()
                elif k in ("local_cif", "cif"):
                    out["local_cif"] = v
        return out
    else:
        raise XAFSConfigError(
            "motif", "Catalytic-model string must start with 'sac:' / 'dac:' / 'alloy:' "
                     f"; received {spec!r}")
    out: dict = {"type": kind}
    tokens = [t.strip() for t in body.split(",") if t.strip()]
    if not tokens:
        raise XAFSConfigError("motif", f"Catalytic-model string is missing geometry: {spec!r}")

    for tok in tokens:
        m = re.fullmatch(r"axial\s*=\s*([A-Za-z]{1,2})\s*@\s*([0-9.]+)", tok, re.I)
        if m:
            out["axial"] = m.group(1).capitalize()
            out["axial_bond"] = float(m.group(2))
            continue
        m = re.fullmatch(r"C\s*=\s*(none|false|off|no)", tok, re.I)
        if m:
            out["carbon_shell"] = False
            continue
        m = re.fullmatch(r"C\s*@\s*([0-9.]+)", tok, re.I)
        if m:
            out["carbon_shell"] = True
            out["ring_radius"] = float(m.group(1))
            continue
        m = re.fullmatch(r"([A-Za-z]{1,2})(\d*)\s*@\s*([0-9.]+)", tok)
        if not m:
            raise XAFSConfigError(
                "motif", f"Cannot parse catalytic-model fragment {tok!r} (examples N4@2.00 / "
                         f"axial=O@2.10 / C@2.90 / C=none)")
        el = m.group(1).capitalize()
        n_coord = int(m.group(2)) if m.group(2) else None
        dist = float(m.group(3))
        if el not in artemis.ATOMIC_NUMBER:
            raise XAFSConfigError("motif", f"Unknown element {el!r} (fragment {tok!r})")
        if kind == "sac":
            if el in _LIGAND_ELEMENTS and "ligand" not in out:
                out["ligand"] = el
                if n_coord is not None:
                    out["n_coord"] = n_coord
                out["bond_m_ligand"] = dist
            elif el == "C":
                out["carbon_shell"] = True
                out["ring_radius"] = dist
            else:
                raise XAFSConfigError(
                    "motif", f"Cannot classify SAC fragment {tok!r}: ligand must be "
                             f"{sorted(_LIGAND_ELEMENTS)}; carbon shell uses C@R")
        else:
            if el in _LIGAND_ELEMENTS:
                out["ligand"] = el
                if n_coord is not None:
                    out["n_coord"] = n_coord
                out["ligand_bond"] = dist
            else:
                if "partner" in out and out["partner"] != el:
                    raise XAFSConfigError(
                        "motif", f"DAC supports only one metal partner; received "
                                 f"{out['partner']} and {el}")
                out["partner"] = el
                out["bond_length"] = dist
    if kind == "dac" and "partner" not in out:
        raise XAFSConfigError(
            "motif", f"DAC string is missing metal partner (example 'dac:Co@2.50,N4@2.00'): {spec!r}")
    return out


def _parse_alloy_string(absorber: str | None, body: str, original) -> dict:
    """Parse ``alloy:Co@2.64,Pt@2.76,x=0.25,n=12`` specifications without using ``eval`` or ``exec``."""
    import re

    out: dict = {"type": "alloy"}
    sym = (str(absorber).capitalize() if absorber is not None else None)
    tokens = [t.strip() for t in str(body).split(",") if t.strip()]
    if not tokens:
        raise XAFSConfigError(
            "motif", f"Alloy string is missing geometry: {original!r}")
    for tok in tokens:
        m = re.fullmatch(r"(?:x|x_partner)\s*=\s*([0-9.]+)", tok, re.I)
        if m:
            out["x_partner"] = float(m.group(1))
            continue
        m = re.fullmatch(r"(?:n|n_total)\s*=\s*(\d+)", tok, re.I)
        if m:
            out["n_total"] = int(m.group(1))
            continue
        m = re.fullmatch(r"partner\s*=\s*([A-Za-z]{1,2})", tok, re.I)
        if m:
            out["partner"] = m.group(1).capitalize()
            continue
        m = re.fullmatch(r"(r_aa|r_ab)\s*=\s*([0-9.]+)", tok, re.I)
        if m:
            out[m.group(1).lower()] = float(m.group(2))
            continue
        m = re.fullmatch(r"lattice\s*=\s*(fcc|hcp|bcc)", tok, re.I)
        if m:
            out["lattice"] = m.group(1).lower()
            continue
        m = re.fullmatch(r"([A-Za-z]{1,2})\s*@\s*([0-9.]+)", tok)
        if not m:
            raise XAFSConfigError(
                "motif", f"Cannot parse alloy fragment {tok!r} (example "
                         f"'alloy:Co@2.64,Pt@2.76,x=0.25,n=12')")
        el = m.group(1).capitalize()
        dist = float(m.group(2))
        if el not in artemis.ATOMIC_NUMBER:
            raise XAFSConfigError("motif", f"Unknown element {el!r} (fragment {tok!r})")
        if sym is not None and el == sym:
            out["r_aa"] = dist
            continue
        if "partner" in out and out["partner"] != el:
            raise XAFSConfigError(
                "motif", f"Alloy model supports only one partner; received "
                         f"{out['partner']} and {el}")
        out["partner"] = el
        out["r_ab"] = dist
    if "partner" not in out:
        raise XAFSConfigError(
            "motif", f"Alloy string is missing partner (example "
                     f"'alloy:Co@2.64,Pt@2.76,x=0.25,n=12'): {original!r}")
    return out


if __name__ == "__main__":
    for el_dir in sorted(LIB_ROOT.glob("*")):
        if not el_dir.is_dir() or el_dir.name.startswith("_"):
            continue
        for m in load_library(el_dir.name):
            fp = "  ".join(f"{s['el']}@{s['r']:.2f}x{s['n']}"
                           for s in (m.shell_expect or [])[:6])
            print(f"[{m.absorber}] {m.id:<22} {m.kind:<7} {m.nuclearity:<9} "
                  f"{len(m.sites or [])} sites | {fp}")


    print("\n== Tool self-test ==")
    _lib = {m.id: m for m in load_library("Fe")}



    sub = substitute(_lib["hematite"], "Fe", "Co", [0.0, 0.0, 0.3553],
                     coord="oct")
    sh = geometric_shells(sub.sites)
    assert abs(sh[0]["r"] - 1.93) < 0.03 and abs(sh[1]["r"] - 2.099) < 0.03, sh[:2]
    print(f"  Substitution: hematite->Co first shell {sh[0]['r']:.3f}/{sh[1]['r']:.3f} A"
          f"(expected 1.930/2.099; splitting retained)")


    model = nanoparticle_model(_lib["fe_bcc"], 2.0)
    s1 = model["shells"][0]["scale"]
    assert 0.3 < s1 < 1.0, model["shells"][:2]
    print(f"  Nanoparticle model: bcc 2 nm has {model['n_absorber']} absorber atoms, "
          f"shell scaling {[s['scale'] for s in model['shells'][:3]]}")


    _sites, _occs = expand_full(_lib["lepidocrocite"])
    sho = geometric_shells(_sites, occs=_occs)
    assert all(abs(x["n_occ"] - x["n"]) < 1e-6 for x in sho)
    print(f"  occupancy: full-occupancy sample n_occ==n passed ({len(_occs)} neighbours)")
    print("Self-test passed")
