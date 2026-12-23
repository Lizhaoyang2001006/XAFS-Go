# -*- coding: utf-8 -*-
"""fit_shell_plan.py -- #1 shell selection (``select_shell_paths``), SS/MS/heteronuclear row builders, P2b N0-shell mapping, information-budget wrapper, and shared constants/pure helpers extracted from ``xafs_fit.py``.

Pure structural split: function bodies match the original ``xafs_fit.py`` line for line with zero behavioral changes.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

import artemis
import cn_table
import structure_id
import structure_lib
import xafs_writer
from absorber import get_absorber
from structure_model import CNError, StructureModel, validate_formal
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError








CN_SYSTEMATIC_BUDGET = {
    "relative_1sigma": 0.30,
    "components": {
        "S02_transfer": 0.15,
        "representative_path_and_shell_merge": 0.25,
        "N_sigma2_e0_correlation": 0.15,
        "normalization": 0.10,
    },
    "note": ("n_err is formal uncertainty; systematic error in absolute CN is about +/-20-40%, "
             "so report the budget and do not treat formal error as absolute accuracy."),
}




SELF_ABSORPTION_HIGH_EDGE_STEP = 1.0
SELF_ABSORPTION_WARN_EDGE_STEP = 0.3

def _num(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None

def _t5_s02_hint(symbol: str) -> str:
    """Return a CLI hint suffix when a standalone T5 S0^2 calibration artifact already exists for the element."""
    t5_cal = (Path(__file__).resolve().parents[3] / "data"
              / "s02_calibration" / symbol / "calibration.json")
    return ("(an independent T5 calibration exists; add --s02-from-t5 or pass --s02 explicitly)"
            if t5_cal.is_file() else "")


def _find_motif(absorber: str, motif_id: str) -> structure_lib.Motif:
    matches = [motif for motif in structure_lib.load_library(absorber)
               if motif.id == motif_id]
    if len(matches) > 1:
        raise XAFSConfigError(
            "FIT", f"Duplicate motif id={motif_id!r} in {absorber} library ({len(matches)} entries)")
    if len(matches) == 1:
        return matches[0]
    raise XAFSConfigError(
        "FIT", f"Motif {motif_id!r} does not exist in {absorber} library")


def _ss_rows(motif: structure_lib.Motif, edge: str) -> list:
    """Return all single-scattering (SS) path summaries for a motif sorted by ``Reff``."""
    cache = structure_lib.ensure_feff(motif, edge=edge)
    rows = []
    for f in sorted(cache.glob("feff*.dat")):
        path = artemis.load_feff_path(f)
        if int(getattr(path, "nleg", 2)) != 2:
            continue
        geom = getattr(path, "geom", None) or []
        scatterer = geom[-1][0] if geom else "?"
        rows.append({"file": f, "reff": float(path.reff),
                     "degen": float(path.degen), "scatterer": scatterer})
    rows.sort(key=lambda r: r["reff"])



    needs_occ = (motif.kind == "crystal"
                 and (motif.cif_path is not None
                      or any(float(s.get("occ", 1.0)) < 0.999
                             for s in (motif.asym_sites or []))))
    if needs_occ:
        try:
            scale = artemis.cif_shell_occupancy_scale(
                structure_lib._cif_path(motif), motif.absorber, rmax=6.0)
        except XAFSError as exc:
            raise CNError(
                "occupancy_scale_failed",
                f"{motif.id}: cannot expand CIF occupancy; refusing to continue with full occupancy"
                f"({getattr(exc, 'message', str(exc))})") from exc
        if not scale:
            raise CNError(
                "occupancy_scale_failed",
                f"{motif.id}: CIF occupancy expansion is empty; refusing to continue with full occupancy")
        for r in rows:
            matches = [occ for (dist, el, occ) in scale
                       if el == r["scatterer"]
                       and abs(dist - float(r["reff"])) <= 0.05]
            if matches:
                occ_mean = float(np.mean(matches))
                if abs(occ_mean - 1.0) > 1e-12:
                    r["degen"] = float(r["degen"]) * occ_mean
                    r["occupancy_scale"] = occ_mean
    return rows


def _collinear_ms_rows(motif: structure_lib.Motif, edge: str,
                       rmax: float, min_abs_cos: float = 0.85,
                       min_reff_ratio: float = 1.5,
                       min_bridge_cos: float | None = None) -> list:
    """[Implements: EQ-07] Select near-collinear multiple-scattering (MS) paths with ``nleg in {3, 4}``, ``reff <= rmax``, and forward-focusing interior angles.

        Physical extensions (P-04):
          1. Distinguishes coherent four-leg round-trip paths on the same ligand
             (M -> L1 -> M -> L1 -> M, ``pts[1] == pts[3]`` and ``pts[2] == pts[0]``):
             thermal displacements are fully correlated, giving δR_eff = 2·δr1 and
             σ²_MS = 4·σ²_1 = (Reff / r1)² · σ²_1; heteroatomic symmetric chains
             (L1-M-L2) and three-leg paths retain linear scaling (Reff / r1) · σ²_1.
          2. Optional ``min_bridge_cos`` (e.g., 0.65 for bridge angle ≥ 130°):
             for ``nleg=3`` bridging forward-scattering paths (e.g., M1-O-M2),
             allows obtuse vertex angles at the bridging atom (cos ≤ -min_bridge_cos)
             while enforcing collinear focusing on the backscattering leg.

    """
    cache = structure_lib.ensure_feff(motif, edge=edge)
    rows = []
    for f in sorted(cache.glob("feff*.dat")):
        path = artemis.load_feff_path(f)
        nleg = int(getattr(path, "nleg", 2))
        if nleg not in (3, 4):
            continue
        reff = float(path.reff)
        if reff > rmax:
            continue
        geom = getattr(path, "geom", None) or []
        if len(geom) < nleg:
            continue
        try:
            pts = np.asarray([[float(g[4]), float(g[5]), float(g[6])]
                              for g in geom[:nleg]], dtype=float)
        except (TypeError, ValueError, IndexError):
            continue

        closed = np.vstack([pts, pts[0]])
        cosines = []
        for i in range(1, len(closed) - 1):
            v1 = closed[i - 1] - closed[i]
            v2 = closed[i + 1] - closed[i]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 <= 1e-8 or n2 <= 1e-8:
                cosines = []
                break
            cosines.append(float(np.dot(v1, v2) / (n1 * n2)))
        if not cosines:
            continue
        if nleg == 3 and min_bridge_cos is not None and len(cosines) == 2:


            if cosines[0] > -float(min_bridge_cos) or abs(cosines[1]) < min_abs_cos:
                continue
        elif min(abs(c) for c in cosines) < min_abs_cos:
            continue
        first_dist = float(np.linalg.norm(pts[1] - pts[0]))



        if first_dist <= 0 or reff < min_reff_ratio * first_dist:
            continue
        reff_ratio = float(reff / first_dist)
        coherent_rattle = bool(
            nleg == 4
            and float(np.linalg.norm(pts[2] - pts[0])) < 0.05
            and float(np.linalg.norm(pts[1] - pts[3])) < 0.05
        )
        sigma2_ratio = float(reff_ratio ** 2) if coherent_rattle else reff_ratio
        bridge_angle_deg = float(np.degrees(np.arccos(np.clip(cosines[0], -1.0, 1.0))))
        try:
            path_id = int(f.stem.replace("feff", ""))
        except ValueError:
            path_id = 0
        rows.append({
            "file": f, "reff": reff, "degen": float(path.degen),
            "nleg": nleg, "scatterer": str(geom[-1][0]),
            "first_el": str(geom[1][0]), "first_dist": first_dist,
            "sequence": "-".join(str(g[0]) for g in geom[:nleg]),
            "reff_ratio": reff_ratio,
            "sigma2_ratio": sigma2_ratio,
            "coherent_rattle": coherent_rattle,
            "bridge_angle_deg": round(bridge_angle_deg, 2),
            "path_id": path_id,
        })
    rows.sort(key=lambda r: (r["reff"], -r["degen"]))
    return rows


def _mixture_rows(motif: structure_lib.Motif, edge: str, merge_tol: float,
                  apply_weights: bool = True):
    """Expand SS paths; for ``mixture`` motifs, scale degeneracies by site weights and tighten the merge tolerance.

        Returns ``(rows, merge_tol_effective)``. Standard motifs pass through unchanged.
        For mixtures, total χ is the weight-averaged linear combination of component
        χ spectra, achieved at the path level by multiplying each component's ``degen``
        by its site weight and fitting in a single window.

        ``apply_weights=False`` supports weight fitting: preserves crystallographic
        degeneracies and tags each path with ``group`` (component index) and
        ``group_name`` so ``fit_r_space`` scales amplitudes dynamically by ``N_crystal * w``
        instead of pre-baking fixed weights.

    """
    if motif.kind != "mixture":
        return _ss_rows(motif, edge), merge_tol
    lib = {m.id: m for m in structure_lib.load_library(motif.absorber)}
    rows = []
    for ci, comp in enumerate(motif.components):
        w = float(comp["weight"])
        for r in _ss_rows(lib[comp["id"]], edge):
            d = dict(r)
            d["group"] = ci
            d["group_name"] = comp["id"]
            if apply_weights:
                d["degen"] = float(r["degen"]) * w
            rows.append(d)
    rows.sort(key=lambda r: r["reff"])



    return rows, min(merge_tol, 0.10)


def _hetero_branch_row(motif: structure_lib.Motif, edge: str,
                       element: str, distance: float) -> dict:
    """Generate a single-scattering FEFF path for one heteronuclear co-occupancy branch (cached in ``_hetero_cache``).

        Purifies the co-occupied site to a single neighbor atom of the branch element,
        runs FEFF once, and extracts the ``nleg == 2`` path at that distance; the
        caller overrides degeneracy from site occupancy.

    """
    element = str(element).capitalize()
    distance = float(distance)
    cache = (structure_lib.HETERO_CACHE
             / f"{motif.id}_{element}_{distance:.3f}")
    if not list(cache.glob("feff*.dat")):
        inp = artemis.build_feff_input(
            [(distance, 0.0, 0.0, element)], absorber=motif.absorber,
            rmax=distance + 0.8,
            title=f"{motif.id}_{element}_{distance:.2f}", edge=edge)
        artemis.run_feff6l(inp, cache)
    best = None
    for f in sorted(cache.glob("feff*.dat")):
        p = artemis.load_feff_path(f)
        if int(getattr(p, "nleg", 2)) != 2:
            continue
        if abs(float(p.reff) - distance) > 0.25:
            continue
        if best is None or (abs(float(p.reff) - distance)
                            < abs(float(best[0].reff) - distance)):
            best = (p, f)
    if best is None:
        raise XAFSDataError(
            "FIT", f"Heteronuclear branch {motif.absorber}-{element}@{distance:.2f} A "
                   f"has no SS path in FEFF cache {cache}")
    return {"file": best[1], "reff": float(best[0].reff),
            "degen": float(best[0].degen), "scatterer": element}


def _hetero_shells_in_window(motif: structure_lib.Motif,
                             rmin: float, rmax: float) -> list:
    """Return heteronuclear co-occupied shells inside the fit window requiring branch splitting (``single_element_approx=False``)."""
    if not motif.cif_path:
        raise XAFSConfigError(
            "FIT", f"{motif.id}: hetero_cocupancy requires motif.cif_path "
                   f"(a shared-occupancy CIF containing _atom_site_occupancy)")
    hetero = artemis.cif_hetero_cocupancy_branches(
        motif.cif_path, motif.absorber, rmax=max(4.0, rmax + 1.5))
    out = []
    for si, sh in enumerate(hetero.get("shells") or []):
        if sh.get("single_element_approx"):
            continue
        if not (rmin - 0.5 <= float(sh["distance"]) <= rmax + 0.5):
            continue
        item = dict(sh)
        item["shell_index"] = si
        out.append(item)
    return out


def _replace_hetero_rows(motif: structure_lib.Motif, edge: str,
                         rows: list, hetero_shells: list) -> list:
    """Replace single-element-approximation rows for co-occupied shells with per-branch FEFF paths."""
    out = list(rows)
    for sh in hetero_shells:
        distance = float(sh["distance"])
        if not math.isfinite(distance) or distance <= 0:
            raise XAFSDataError(
                "FIT", f"{motif.id}: heteronuclear shared-occupancy shell distance {distance!r} is nonphysical")
        els = {str(b["element"]).capitalize() for b in sh["branches"]}
        out = [r for r in out
               if not (str(r["scatterer"]).capitalize() in els
                       and abs(float(r["reff"]) - distance) <= 0.25)]
        for bi, branch in enumerate(sh["branches"]):
            degen_val = float(branch["degen"])
            if not math.isfinite(degen_val) or degen_val <= 0:
                raise XAFSDataError(
                    "FIT", f"{motif.id}: heteronuclear shared-occupancy branch {branch.get('element')} "
                           f"degeneracy {degen_val!r} is nonphysical")
            row = _hetero_branch_row(
                motif, edge, str(branch["element"]).capitalize(), distance)
            row["degen"] = degen_val
            row["hetero_group"] = int(sh["shell_index"])
            row["hetero_branch"] = int(bi)
            row["hetero_n_geom"] = int(sh["n_geom"])
            out.append(row)
    return out


def select_shell_paths(motif: structure_lib.Motif, edge: str = "K",
                       rmin: float | None = None, rmax: float | None = None,
                       merge_tol: float = 0.20, max_paths: int = 12,
                       kmin: float = 3.0, kmax: float = 12.0,
                       group_by_component: bool = False,
                       include_ms: bool = False, max_ms: int = 3,
                       isotropic_deltar: bool = False,
                       hetero_cocupancy: bool = False,
                       n_mode: str = "free",
                       min_bridge_cos: float | None = None) -> dict:
    """[Implements: EQ-04] [Implements: EQ-07] Group paths into shells by ``(scatterer, Reff)`` and return representative paths with summed degeneracy, static-disorder splitting (``sigma2_geom``), and Stern ``N_idp`` budget truncation.

        The default ``merge_tol = 0.20 Å`` remains below π / (2Δk) (~0.26 Å for Δk = 6 Å⁻¹),
        matching the physical indistinguishability criterion better than 0.15 Å:
        e.g., lepidocrocite/goethite Fe-O subshells at 1.95×3 + 2.10×3 (ΔR = 0.15 Å)
        merge into one N = 6 shell instead of two strongly correlated shells with
        inflated uncertainties. The representative path is the highest-degeneracy
        member, initialized with the summed shell degeneracy and ``sigma2_geom`` static
        splitting variance.

        Automatic selection obeys the Stern independent-points budget: each free path
        consumes 3 parameters (N, ΔR, σ²) plus 1 global ΔE0, so ``3n + 1 < N_idp``.
        Excess shells are truncated from the outermost shell inward (preserving
        high-SNR inner shells with lower correlation) and reported in ``truncated``
        to prevent silent overfitting.

        For ``kind="mixture"`` (multi-site absorbers), component SS paths are weight-
        scaled before grouping and ``merge_tol`` is tightened to ≤ 0.10 Å (e.g.,
        magnetite 8a/16d first shells at 1.886 and 2.060 Å differ by 0.17 Å and
        would be erroneously merged at 0.20 Å).

    """
    if group_by_component and motif.kind != "mixture":
        raise XAFSConfigError(
            "FIT", f"{motif.id} is not a mixture; group_by_component applies only to multi-site mixed phases")

    rows, merge_tol = _mixture_rows(
        motif, edge, merge_tol, apply_weights=not group_by_component)
    if not rows:
        raise XAFSDataError("FIT", f"{motif.id}: no usable single-scattering paths")
    if rmin is None:
        rmin = max(1.0, min(r["reff"] for r in rows) - 0.6)
    if rmax is None:



        rmax = min(3.5, max(r["reff"] for r in rows) + 0.3)


    hetero_shells = []
    if hetero_cocupancy:
        hetero_shells = _hetero_shells_in_window(
            motif, rmin=float(rmin), rmax=float(rmax))
        if hetero_shells:
            rows = _replace_hetero_rows(motif, edge, rows, hetero_shells)

    kept = [r for r in rows if rmin - 0.5 <= r["reff"] <= rmax + 0.5]
    if not kept:
        raise XAFSConfigError(
            "FIT", f"{motif.id}: no SS paths within R in [{rmin:.2f},{rmax:.2f}]")
    groups = []
    for row in kept:
        row_key = row.get("group") if group_by_component else None


        match = None
        for g in groups:
            if g["scatterer"] != row["scatterer"]:
                continue
            if group_by_component and g["group"] != row_key:
                continue
            if abs(row["reff"] - g["reff_mean"]) <= merge_tol:
                if (match is None
                        or abs(row["reff"] - g["reff_mean"])
                        < abs(row["reff"] - match["reff_mean"])):
                    match = g
        if match is not None:
            g = match
            old_n = g["degen"]
            new_n = old_n + row["degen"]
            g["reff_mean"] = ((g["reff_mean"] * old_n
                               + row["reff"] * row["degen"]) / new_n)
            g["degen"] = new_n
            g["members"].append(row)
            if row["degen"] > g["rep"]["degen"]:
                g["rep"] = row
            continue
        groups.append({"scatterer": row["scatterer"], "reff_mean": row["reff"],
                       "degen": row["degen"], "rep": row,
                       "members": [row],
                       "group": row_key,
                       "group_name": (row.get("group_name")
                                      if group_by_component else None)})

    groups.sort(key=lambda g: g["reff_mean"])


    groups = [g for g in groups
              if rmin - 0.20 <= g["reff_mean"] <= rmax + 0.15]
    if not groups:
        raise XAFSConfigError(
            "FIT", f"{motif.id}: no valid shells within R in [{rmin:.2f},{rmax:.2f}]")

    n_idp = artemis.independent_points(kmin, kmax, rmin, rmax)
    if isotropic_deltar:


        max_by_idp = max(1, int((n_idp - 2.0) // 2.0))
    elif n_mode == "fixed_n":
        max_by_idp = max(1, int((n_idp - 1.0) // 2.0))
    elif n_mode == "conditional":
        max_by_idp = max(1, int((n_idp - 2.0) // 2.0))
    else:
        max_by_idp = max(1, int((n_idp - 1.0) // 3.0))
    limit = min(max_paths, max_by_idp)
    truncated = groups[limit:]
    groups = groups[:limit]

    files, degens, labels, shells = [], [], [], []
    for g in groups:
        el = g["scatterer"]


        base = f"{motif.absorber}-{el}@{g['reff_mean']:.2f}"
        label = (f"{g['group_name']}:{base}" if group_by_component else base)
        files.append(g["rep"]["file"])
        degens.append(g["degen"])
        labels.append(label)

        members = g["members"]
        tot_w = sum(float(m["degen"]) for m in members)
        r_mean = float(g["reff_mean"])
        if tot_w > 0 and len(members) > 1:
            s2_geom = sum(float(m["degen"]) * (float(m["reff"]) - r_mean) ** 2
                          for m in members) / tot_w
            r_vals = [float(m["reff"]) for m in members]
            split_span = max(r_vals) - min(r_vals)
        else:
            s2_geom = 0.0
            split_span = 0.0
        rep_offset = float(g["rep"]["reff"]) - r_mean
        shells.append({"label": label, "scatterer": el,
                       "reff": round(g["rep"]["reff"], 4),
                       "reff_mean": round(r_mean, 4),
                       "degen": g["degen"], "n_members": len(members),
                       "sigma2_geom": round(float(s2_geom), 6),
                       "split_span_A": round(float(split_span), 4),
                       "rep_reff_offset_A": round(float(rep_offset), 4),
                       "group": (g["group_name"] if group_by_component
                                 else None)})




    path_groups = None
    group_names = None
    component_ids = None
    weight_degenerate_pairs = []
    if group_by_component:
        used = sorted({int(g["group"]) for g in groups})
        remap = {old: i for i, old in enumerate(used)}
        path_groups = [remap[int(g["group"])] for g in groups]
        component_ids = used
        group_names = []
        for old in used:
            name = next(g["group_name"] for g in groups
                        if int(g["group"]) == old)
            group_names.append(name)


        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                if (int(ga["group"]) != int(gb["group"])
                        and ga["scatterer"] == gb["scatterer"]
                        and abs(ga["reff_mean"] - gb["reff_mean"])
                        <= merge_tol):
                    weight_degenerate_pairs.append(
                        [f"{ga['group_name']}@{ga['reff_mean']:.2f}",
                         f"{gb['group_name']}@{gb['reff_mean']:.2f}"])


    ms_links = []
    if include_ms:
        for row in _collinear_ms_rows(motif, edge, rmax + 0.15,
                                      min_bridge_cos=min_bridge_cos):
            parent = None
            for gi, g in enumerate(groups):
                if g["scatterer"] != row["first_el"]:
                    continue
                if abs(g["reff_mean"] - row["first_dist"]) <= 0.05:
                    parent = gi
                    break
            if parent is None:
                continue
            idx = len(files)


            label = (f"{row.get('sequence', motif.absorber + '-' + row['scatterer'])}"
                     f"@{row['reff']:.2f}(MS{row['nleg']}"
                     f"#{row.get('path_id', 0)})")
            files.append(row["file"])
            degens.append(row["degen"])
            labels.append(label)
            reff_ratio = float(row["reff"] / groups[parent]["reff_mean"])
            s2_ratio = (float(reff_ratio ** 2)
                        if row.get("coherent_rattle") else reff_ratio)
            shells.append({"label": label, "scatterer": row["scatterer"],
                           "reff": round(row["reff"], 4),
                           "reff_mean": round(row["reff"], 4),
                           "degen": row["degen"], "n_members": 1,
                           "group": None, "kind": "ms",
                           "parent": labels[parent],
                           "coherent_rattle": bool(row.get("coherent_rattle")),
                           "bridge_angle_deg": row.get("bridge_angle_deg")})
            ms_links.append({
                "ms_path_index": idx,
                "parent_shell_index": parent,
                "reff_ratio": reff_ratio,
                "sigma2_ratio": s2_ratio,
                "degen_ratio": float(row["degen"]
                                     / groups[parent]["degen"]),
                "nleg": int(row["nleg"]),
                "coherent_rattle": bool(row.get("coherent_rattle")),
            })
            if len(ms_links) >= max_ms:
                break


    path_links = []
    if hetero_cocupancy and hetero_shells:
        by_group: dict[int, list[int]] = {}
        for gi, g in enumerate(groups):
            hg = g["rep"].get("hetero_group")
            if hg is None:
                continue
            by_group.setdefault(int(hg), []).append(gi)
        for _hg, idxs in sorted(by_group.items()):
            idxs.sort(key=lambda gi: int(
                groups[gi]["rep"].get("hetero_branch", 0)))
            src = idxs[0]
            for tgt in idxs[1:]:
                path_links.append({"target": int(tgt), "source": int(src),
                                   "share_deltar": True,
                                   "share_sigma2": True,
                                   "degen_ratio": None})

    return {"files": files, "degens": degens, "labels": labels,
            "shells": shells, "rmin": float(rmin), "rmax": float(rmax),
            "merge_tol": merge_tol, "n_independent": round(n_idp, 2),
            "max_paths_by_idp": max_by_idp, "ms_links": ms_links,
            "groups": path_groups, "group_names": group_names,
            "component_ids": component_ids,
            "weight_degenerate_pairs": weight_degenerate_pairs,
            "hetero_shells": [{"distance": float(sh["distance"]),
                               "n_geom": int(sh["n_geom"]),
                               "branches": [dict(b) for b in sh["branches"]]}
                              for sh in hetero_shells],
            "path_links": path_links,
            "truncated": [{"label": (f"{g['group_name']}:{motif.absorber}-"
                                     f"{g['scatterer']}@{g['reff_mean']:.2f}"
                                     if group_by_component else
                                     f"{motif.absorber}-{g['scatterer']}"
                                     f"@{g['reff_mean']:.2f}"),
                           "reff_mean": round(g["reff_mean"], 4),
                           "degen": g["degen"]} for g in truncated]}


def _normalize_c3_paths(vary_c3, n_path: int):
    """Normalize CLI/API ``vary_c3`` into the ``None`` / ``True`` / ``[idx, ...]`` form accepted by ``artemis``."""
    if vary_c3 is None or vary_c3 is False:
        return None
    if vary_c3 is True:
        return True
    if isinstance(vary_c3, str):
        key = vary_c3.strip().lower()
        if key in ("", "none", "false", "off"):
            return None
        if key == "first":
            return [0]
        if key == "all":
            return True
        raise XAFSConfigError(
            "FIT", f"vary_c3 string supports only 'first'/'all'; received {vary_c3!r}")
    if isinstance(vary_c3, (list, tuple, set)):
        idx = sorted({int(i) for i in vary_c3})
        for i in idx:
            if i < 0 or i >= n_path:
                raise XAFSConfigError(
                    "FIT", f"vary_c3 path index {i} outside range 0-{n_path - 1}")
        return idx or None
    raise XAFSConfigError(
        "FIT", f"vary_c3 must be bool or a list of path indices; received {vary_c3!r}")


def _s02_calibrated_flag(absorber, s02_source: str | None,
                         s02_evidence: dict | None = None) -> bool:
    """Formal provenance only; runtime AbsorberConfig.calibrated stays unchanged."""
    import hashlib
    import json
    from absorber import resolve_s02_spec
    source = "absorber.py" if s02_source is None else str(s02_source)
    value = getattr(absorber, "s02", None)
    if isinstance(value, bool) or _num(value) is None:
        return False
    if source == "absorber.py":
        original = get_absorber(absorber.symbol)
        return (original.calibrated and absorber.edge == original.edge
                and value == original.s02)
    if source.startswith("chemical_state:"):
        try:
            resolved, label = resolve_s02_spec(
                absorber.symbol, source[len("chemical_state:"):])
        except XAFSConfigError:
            return False
        return resolved is not None and value == resolved and source == label
    # Manual/config overrides cannot inherit another source's evidence.
    if source in ("--s02 runtime override", "config:s02"):
        return False
    evidence = (s02_evidence if s02_evidence is not None
                else getattr(s02_source, "s02_evidence", None))
    if not isinstance(evidence, dict) or not isinstance(evidence.get("payload"), dict):
        return False
    payload = evidence["payload"]
    try:
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        if hashlib.sha256(serialized).hexdigest() != evidence.get("payload_sha256"):
            return False
        if (payload.get("absorber") != absorber.symbol
                or payload.get("edge") != absorber.edge
                or isinstance(payload.get("s02"), bool)
                or _num(payload.get("s02")) is None or payload["s02"] != value):
            return False
        if "certificate_file" in evidence or "certificate_file_sha256" in evidence:
            path = Path(evidence["certificate_file"])
            raw = path.read_bytes()
            if (not path.is_absolute()
                    or hashlib.sha256(raw).hexdigest() != evidence.get("certificate_file_sha256")
                    or json.loads(raw.decode("utf-8")) != payload):
                return False
        # Displayed certificate hashes must describe this same evidence, not a prefix claim.
        for kind, claimed in re.findall(
                r"(?<![A-Za-z0-9_])(sha256|certificate_sha256|payload_sha256):([^;#]+)", source):
            expected = evidence.get("certificate_file_sha256" if kind == "sha256"
                                    else "payload_sha256")
            if (not isinstance(expected, str) or len(claimed) not in (12, 64)
                    or claimed != expected[:len(claimed)]):
                return False
    except (KeyError, TypeError, ValueError, OSError, UnicodeError):
        return False
    import calibrate_s02
    qualified, _reasons = calibrate_s02.certificate_qualifies(payload)
    return qualified


def map_n0_to_plan(plan: dict, n0_shells: list[dict],
                   kmin: float = 3.0, kmax: float = 12.0) -> dict:
    """Map ``CIFGateResult.n0_shells`` onto each FEFF path in ``plan["files"]``.

        Matches each path to the nearest ``n0_shells`` entry by ``(scatterer, reff)``
        within a 0.5 Å tolerance. When the CIF gate merges sub-Rayleigh subshells
        (ΔR < π / (2Δk)) into one N0 shell while FEFF keeps split paths, the total
        shell N0 is apportioned proportionally by crystallographic degeneracy
        (conserving Σn0_per_path = N0) and linked via ``path_links`` degeneracy
        ratios rather than duplicating the full N0 onto each subshell. MS paths
        inherit N0 from parent shells via ``ms_links``.

        Returns dict with keys:
            mapping_ok (bool): Whether every path mapped successfully.
            mapping_reason (str): Failure reason when ``mapping_ok`` is False.
            n0_per_path (list[float]): Per-path N0 values for ``path_degen``.
            path_links (list[dict]): ``degen_ratio`` constraints for grouped subshells.
            n_var_fixed_n (int): Variable count for fixed-N mode (2n + 1).
            n_var_free_n_first (int): Variable count for free first-shell N (2n + 2).
            n_paths (int): Total number of paths.

    """
    n_paths = len(plan["files"])
    plan_shells = plan.get("shells", [])
    if len(plan_shells) != n_paths:
        return {
            "mapping_ok": False,
            "mapping_reason": (f"plan shells({len(plan_shells)}) != "
                               f"files({n_paths}); cannot map one-to-one"),
        }

    plan_degens = plan.get("degens", [])
    n0_per_path = [0.0] * n_paths
    shell_idx_per_path = [-1] * n_paths


    ss_idxs = [pi for pi, sh in enumerate(plan_shells)
               if sh.get("kind") != "ms"]
    for pi in ss_idxs:
        sh = plan_shells[pi]
        scatterer = str(sh.get("scatterer", "")).capitalize()
        reff = float(sh.get("reff", sh.get("reff_mean", 0.0)))
        best_si = None
        best_dist = float("inf")
        for si, n0_sh in enumerate(n0_shells):
            if str(n0_sh.get("el", "")).capitalize() != scatterer:
                continue
            dist = abs(float(n0_sh.get("r", 0.0)) - reff)
            if dist < best_dist and dist < 0.5:
                best_dist = dist
                best_si = si
        if best_si is None:
            return {
                "mapping_ok": False,
                "mapping_reason": (f"Path {pi} ({scatterer}@{reff:.3f} A) "
                                   f"has no matching N0 shell"),
            }
        if float(n0_shells[best_si]["n0"]) < 0:
            return {
                "mapping_ok": False,
                "mapping_reason": (f"N0 shell {best_si} ({scatterer}) coordination number "
                                   f"{float(n0_shells[best_si]['n0'])} is negative and nonphysical"),
            }
        shell_idx_per_path[pi] = best_si


    groups_by_shell: dict[int, list[int]] = {}
    for pi in ss_idxs:
        groups_by_shell.setdefault(shell_idx_per_path[pi], []).append(pi)
    for si, idxs in groups_by_shell.items():
        shell_n0 = float(n0_shells[si]["n0"])
        if len(idxs) == 1:
            n0_per_path[idxs[0]] = shell_n0
            continue
        degen_sum = sum(float(plan_degens[pi]) for pi in idxs)
        if degen_sum <= 0:
            return {
                "mapping_ok": False,
                "mapping_reason": (f"Subshell degeneracy sum for N0 shell {si} "
                                   f"{degen_sum} <= 0; cannot distribute coordination number"),
            }
        for pi in idxs:
            n0_per_path[pi] = shell_n0 * float(plan_degens[pi]) / degen_sum


    ms_by_index = {int(m["ms_path_index"]): m
                   for m in plan.get("ms_links", [])}
    label_to_idx = {sh.get("label"): pi
                    for pi, sh in enumerate(plan_shells)}
    for pi, sh in enumerate(plan_shells):
        if sh.get("kind") != "ms":
            continue
        link = ms_by_index.get(pi)
        if link is not None:
            pj = int(link["parent_shell_index"])
            ratio = float(link["degen_ratio"])
        else:
            pj = label_to_idx.get(sh.get("parent"), -1)
            ratio = (float(plan_degens[pi]) / float(plan_degens[pj])
                     if 0 <= pj < n_paths and float(plan_degens[pj]) > 0
                     else 1.0)
        if not (0 <= pj < n_paths) or shell_idx_per_path[pj] < 0:
            return {
                "mapping_ok": False,
                "mapping_reason": f"Parent shell of MS path {pi} is unmapped; cannot inherit N0",
            }
        n0_per_path[pi] = n0_per_path[pj] * ratio
        shell_idx_per_path[pi] = shell_idx_per_path[pj]





    path_links: list[dict] = []
    for si, idxs in groups_by_shell.items():
        if len(idxs) <= 1:
            continue
        idxs.sort(key=lambda pi: float(plan_shells[pi].get("reff", 0.0)))
        ref = idxs[0]
        ref_n0 = n0_per_path[ref]
        for tgt in idxs[1:]:
            tgt_n0 = n0_per_path[tgt]
            ratio = (tgt_n0 / ref_n0) if ref_n0 > 0 else 1.0
            path_links.append({
                "target": int(tgt),
                "source": int(ref),
                "degen_ratio": round(ratio, 6),
                "share_deltar": False,
                "share_sigma2": False,
            })

    n_var_fixed_n = 2 * n_paths + 1
    n_var_free_n_first = 2 * n_paths + 2

    return {
        "mapping_ok": True,
        "mapping_reason": "",
        "n0_per_path": [round(v, 6) for v in n0_per_path],
        "path_links": path_links,
        "n_var_fixed_n": n_var_fixed_n,
        "n_var_free_n_first": n_var_free_n_first,
        "n_paths": n_paths,
    }


# ================================================================

# ================================================================
_orig_select_shell_paths = select_shell_paths


def select_shell_paths(motif, edge="K", rmin=None, rmax=None,
                       merge_tol=0.20, max_paths=12, kmin=3.0, kmax=12.0,
                       group_by_component=False, include_ms=False,
                       max_ms=3, isotropic_deltar=False,
                       hetero_cocupancy=False,
                       n_mode: str = "free",
                       min_bridge_cos: float | None = None):
    """[Implements: EQ-04] Wrapper around ``select_shell_paths`` enforcing P2b information-budget modes.

        ``n_mode``:
            ``"free"``        Diagnostic / free N (default): ``3n + 1 < N_idp``
            ``"fixed_n"``     Fixed N: ``2n + 1 < N_idp`` (ΔR + σ² per shell, plus ΔE0)
            ``"conditional"`` Conditional CN: ``2n + 2 < N_idp`` (free N on the first shell)

    """
    if n_mode not in ("free", "fixed_n", "conditional"):
        raise XAFSConfigError(
            "FIT", f"n_mode must be free/fixed_n/conditional; received {n_mode!r}")
    plan = _orig_select_shell_paths(
        motif, edge=edge, rmin=rmin, rmax=rmax, merge_tol=merge_tol,
        max_paths=max_paths, kmin=kmin, kmax=kmax,
        group_by_component=group_by_component, include_ms=include_ms,
        max_ms=max_ms, isotropic_deltar=isotropic_deltar,
        hetero_cocupancy=hetero_cocupancy, n_mode=n_mode,
        min_bridge_cos=min_bridge_cos)
    if n_mode == "free":
        return plan

    n_idp = plan["n_independent"]
    n_paths = len(plan["files"])
    if n_mode == "fixed_n":
        max_by_idp = max(1, int((n_idp - 1.0) // 2.0))
    else:  # conditional
        max_by_idp = max(1, int((n_idp - 2.0) // 2.0))
    limit = min(max_paths, max_by_idp)
    plan["n_paths_fixed_n"] = n_paths
    plan["n_var_fixed_n"] = 2 * n_paths + 1
    plan["n_var_conditional"] = 2 * n_paths + 2

    groups_count = len(plan["files"])
    if groups_count > limit:
        plan["truncated"] = plan.get("truncated", []) + [
            {"label": f"truncated_by_{n_mode}", "note":
             f"Information limit {n_mode}: {groups_count} > {limit}"}]
        plan["files"] = plan["files"][:limit]
        plan["degens"] = plan["degens"][:limit]
        plan["labels"] = plan["labels"][:limit]
        plan["shells"] = plan["shells"][:limit]
    return plan
