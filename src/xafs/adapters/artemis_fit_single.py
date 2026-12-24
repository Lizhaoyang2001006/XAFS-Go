# -*- coding: utf-8 -*-
"""artemis_fit_single.py -- #5 Single-spectrum R/q/WT least-squares fitting (pure extraction from artemis.py).

Pure structural split: code blocks match the original artemis.py verbatim with no logic changes.
"""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

import athena
from xafs_core import (FitResult, PathFit, XAFSConfigError, XAFSDataError)

from artemis_feff import load_feff_path, path_scatterer_symbol  # noqa: E402
from artemis_stats import (  # noqa: E402
    C3_LIMIT, C4_LIMIT, _parse_kweights, _path_ligand, bond_valence_sum,
    estimate_r_noise, exafs_model_k, independent_points,
    normalize_constraints, optimizer_snapshot, r_factor,
    set_path_parameters,
)


def fit_r_space(chi_k, ft, datfiles, rmin: float, rmax: float,
                kmin: float = 3.0, kmax: float = 12.0, kweight=2,
                s02: float | None = None, vary_delta_e0: bool = True,
                vary_n=False, vary_c3=False, vary_s02=False,
                vary_sigma2=True, sigma2_init: float = 0.005,
                deltar_lim: tuple = (-0.3, 0.3),
                path_degen: list | None = None,
                path_labels: list | None = None,
                path_groups: list | None = None,
                path_group_names: list | None = None,
                vary_weights: bool = False,
                weight_init: list | None = None,
                sigma2_groups: list | None = None,
                sigma2_group_names: list | None = None,
                ms_links: list | None = None,
                isotropic_deltar: bool = False,
                vary_c4=False,
                bvs_restraint: dict | None = None,
                path_links: list | None = None,
                constraints=None,
                fit_space: str = "r",
                wt_sigma: float = 1.5,
                wt_rmin: float | None = None,
                wt_rmax: float | None = None,
                wt_kmin: float | None = None,
                wt_kmax: float | None = None,
                path_scatterers: list | None = None):
    """Simultaneous least-squares fitting of Re[χ(R)] and Im[χ(R)] in R space (or q/WT space).

    Objective:
        min Σ_j [ (Re χ_data(R_j) - Re χ_th(R_j))² + (Im χ_data(R_j) - Im χ_th(R_j))² ]

    Variables include per-path ΔR and σ², a single global ΔE₀, and optional per-path coordination numbers N. Fitting |χ(R)| alone discards phase information, making ΔE₀ unidentifiable and yielding a singular Jacobian.

    Key arguments:
        vary_n: False/None fixes N to FEFF degeneracy; True varies all paths; a list of indices varies only selected paths.
        vary_c3: Same semantics as vary_n for the third cumulant C₃ (Å³) in skewed distributions (correlated with ΔR; leave off for standard systems).
        vary_sigma2: True, False, or list of indices. When False, σ² is fixed to sigma2_init (used by calibrate_s02 to avoid over-parameterization).
        sigma2_groups: Optional list of index lists sharing one σ² parameter (mutually exclusive with vary_sigma2).
        sigma2_init: Initial (or fixed) σ² values (default 0.005 Å²).
        deltar_lim: Bounds (lo, hi) on ΔR (default ±0.3 Å; tightened to ±0.02 Å during calibration).
        vary_s02: Calibration-only mode (N fixed, S₀² varied). Never enable in production fits because S₀²·N is strictly degenerate.
        path_degen: Optional per-path initial degeneracy overrides (e.g., total shell CN for merged SS paths).
        path_labels: Optional per-path labels stored in PathFit.label.
        path_scatterers: Optional per-path element symbols; otherwise read strictly from FEFF geometry (never guessed from labels).
        path_groups / path_group_names / vary_weights / weight_init: Softmax-parameterized mixture phase-fraction fitting (N_crystal · w_k, Σ w_k = 1). Cannot be combined with vary_n. Outputs FitResult.mixture_weights and effective degeneracy in PathFit.degeneracy.
        isotropic_deltar: If True, all single-scattering paths share one isotropic lattice-strain parameter α (ΔR_i = α·Reff_i, bounded ±0.08).
        vary_c4: Same semantics as vary_c3 for the fourth cumulant C₄ (±C4_LIMIT = ±2e-4 Å⁴).
        bvs_restraint: Optional B11-2 dict ``{"target", "sigma", "r0_table"}`` appending ``(BVS - target)/sigma`` as a restraint row without adding variables.
        fit_space: B11-3 fitting domain: "r" (default, bit-identical legacy), "q" (back-FT), or "wt" (2D complex wavelet). R-factors from different spaces are not directly comparable.

    Returns:
        FitResult instance.
    """
    from scipy.optimize import least_squares

    fit_space = str(fit_space or "r").strip().lower()
    if fit_space not in ("r", "q", "wt"):
        raise XAFSConfigError(
            "FIT", f"fit_space={fit_space!r} supports only 'r' / 'q' / 'wt'")

    if s02 is None and not vary_s02:
        raise XAFSConfigError(
            "FIT", "s02 not provided; S0^2 must be explicit (absorber.py calibration, "
                   "Fe=0.803 foil calibration); quantitative CN is refused for uncalibrated elements")
    kw_tuple = _parse_kweights(kweight)
    multi_kw = len(kw_tuple) > 1

    primary_kw = 2 if 2 in kw_tuple else kw_tuple[len(kw_tuple) // 2]
    paths = [load_feff_path(f) for f in datfiles]
    n_path = len(paths)
    if path_degen is not None:
        if len(path_degen) != n_path:
            raise XAFSConfigError(
                "FIT", f"path_degen length {len(path_degen)} != number of paths {n_path}")
        for path, degen0 in zip(paths, path_degen):
            path.degen = float(degen0)
    if path_labels is not None and len(path_labels) != n_path:
        raise XAFSConfigError(
            "FIT", f"path_labels length {len(path_labels)} != number of paths {n_path}")
    if path_scatterers is not None and len(path_scatterers) != n_path:
        raise XAFSConfigError(
            "FIT", f"path_scatterers length {len(path_scatterers)} != number of paths {n_path}")

    def _scatterer_for(i):
        if path_scatterers is not None:
            return str(path_scatterers[i] or "").strip().capitalize()
        return path_scatterer_symbol(paths[i])


    crystal_degen = np.asarray([float(p.degen) for p in paths], dtype=float)




    ms_by_path: dict[int, tuple] = {}
    if ms_links:
        for link in ms_links:
            idx = int(link["ms_path_index"])
            parent = int(link["parent_shell_index"])
            if not (0 <= idx < n_path and 0 <= parent < n_path):
                raise XAFSConfigError(
                    "FIT", f"ms_links index out of range: ms={idx}, parent={parent}")
            if idx == parent or idx in ms_by_path:
                raise XAFSConfigError(
                    "FIT", f"ms_links path {idx} is duplicated or self-referential")
            if parent in ms_by_path:
                raise XAFSConfigError(
                    "FIT", f"MS parent shell {parent} cannot itself be a constrained MS path")
            ms_by_path[idx] = (parent, float(link["reff_ratio"]),
                               float(link["degen_ratio"]),
                               float(link.get("sigma2_ratio", link["reff_ratio"])))
    ms_path_set = set(ms_by_path)


    sigma2_group_of_path = {}   # path_idx -> group_idx
    n_s2_group = 0
    if sigma2_groups and ms_path_set:


        filtered = []
        filtered_names = []
        for gi, group in enumerate(sigma2_groups):
            keep = [int(pi) for pi in group if int(pi) not in ms_path_set]
            if keep:
                filtered.append(keep)
                if sigma2_group_names is not None \
                        and gi < len(sigma2_group_names):
                    filtered_names.append(sigma2_group_names[gi])
        sigma2_groups = filtered
        if sigma2_group_names is not None:
            sigma2_group_names = filtered_names
    if sigma2_groups:
        n_s2_group = len(sigma2_groups)
        if sigma2_group_names is not None \
                and len(sigma2_group_names) != n_s2_group:
            raise XAFSConfigError(
                "FIT", f"sigma2_group_names length {len(sigma2_group_names)} "
                       f"!= number of groups {n_s2_group}")
        for gi, group in enumerate(sigma2_groups):
            for pi in group:
                pi = int(pi)
                if pi < 0 or pi >= n_path:
                    raise XAFSConfigError(
                        "FIT", f"sigma2_groups path index {pi} outside range 0-{n_path-1}")
                if pi in sigma2_group_of_path:
                    raise XAFSConfigError(
                        "FIT", f"Path {pi} appears in multiple sigma^2 sharing groups; "
                               f"each path may belong to only one group")
                sigma2_group_of_path[pi] = gi
    sigma2_group_names = (list(sigma2_group_names)
                          if sigma2_group_names is not None
                          else [f"s2grp{g}" for g in range(n_s2_group)])


    link_deltar: dict[int, int] = {}
    link_sigma2: dict[int, int] = {}
    link_n: dict[int, tuple[int, float]] = {}
    for li, link in enumerate(path_links or []):
        if not isinstance(link, dict):
            raise XAFSConfigError("FIT", f"path_links[{li}] must be a dictionary")
        try:
            tgt = int(link["target"])
            src = int(link["source"])
        except (KeyError, TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", f"path_links[{li}] requires integer target/source") from exc
        for val, what in ((tgt, "target"), (src, "source")):
            if val < 0 or val >= n_path:
                raise XAFSConfigError(
                    "FIT", f"path_links[{li}].{what}={val} is outside path range "
                           f"0–{n_path - 1}")
        if tgt == src:
            raise XAFSConfigError(
                "FIT", f"path_links[{li}] has target==source; self-binding is not a constraint")
        if tgt in ms_path_set or src in ms_path_set:
            raise XAFSConfigError(
                "FIT", f"path_links[{li}] cannot use a constrained MS path as target or source")
        if link.get("share_deltar", True):
            if tgt in link_deltar:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple share_deltar links")
            link_deltar[tgt] = src
        if link.get("share_sigma2", True):
            if tgt in link_sigma2:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple share_sigma2 links")
            link_sigma2[tgt] = src
        ratio = link.get("degen_ratio")
        if ratio is not None:
            ratio = float(ratio)
            if not np.isfinite(ratio) or ratio <= 0:
                raise XAFSConfigError(
                    "FIT", f"path_links[{li}].degen_ratio={ratio!r} must be > 0")
            if tgt in link_n:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple degen_ratio links")
            link_n[tgt] = (src, ratio)
    if link_deltar and isotropic_deltar:
        raise XAFSConfigError(
            "FIT", "path_links share_deltar and isotropic_deltar are mutually exclusive: "
                   "global alpha already binds all Delta R values together")
    if link_sigma2 and sigma2_groups:
        for tgt in link_sigma2:
            if tgt in sigma2_group_of_path:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is constrained by both share_sigma2 and a sigma^2 sharing group")


    fit_labels = [str(path_labels[i]) if path_labels is not None
                  else Path(datfiles[i]).name for i in range(n_path)]
    con_list = normalize_constraints(constraints, fit_labels)
    con_n: dict[int, dict] = {}
    con_dr: dict[int, dict] = {}
    for rec in con_list:
        if rec["kind"] in ("n_sum", "n_ratio"):
            con_n[int(rec["target_index"])] = rec
        elif rec["kind"] in ("deltar_offset", "deltar_ratio"):
            con_dr[int(rec["target_index"])] = rec
    if con_dr and isotropic_deltar:
        raise XAFSConfigError(
            "FIT", "deltar_offset / deltar_ratio constraints are mutually exclusive with isotropic_deltar "
            "(the latter reduces all Delta R to one global alpha and cannot be path-bound)")
    for tgt in set(con_n) & set(link_n):
        raise XAFSConfigError("FIT", f"N for path {tgt} is bound by both path_links and constraints")
    for tgt in set(con_dr) & set(link_deltar):
        raise XAFSConfigError("FIT", f"Delta R for path {tgt} is bound by both path_links and constraints")

    for rec in con_list:
        if rec["kind"] != "bounds" and (
                int(rec["target_index"]) in ms_path_set
                or int(rec["source_index"]) in ms_path_set):
            raise XAFSConfigError(
                "FIT", f"Constraint {rec['target']!r}<-{rec['source']!r} references a constrained MS path; "
                       f"its N/Delta R is driven by the parent shell and cannot enter stoichiometric constraints")


    if vary_n is True:
        n_paths = set(range(n_path))
    elif vary_n:
        n_paths = {int(i) for i in vary_n}
        bad = n_paths - set(range(n_path))
        if bad:
            raise XAFSConfigError(
                "FIT", f"vary_n indices {sorted(bad)} outside path range 0-{n_path - 1}")
    else:
        n_paths = set()

    n_paths -= ms_path_set

    n_paths -= set(link_n) | set(con_n)


    if vary_s02 and n_paths:
        raise XAFSConfigError(
            "FIT", "vary_s02 and free N cannot both be enabled: amplitude appears only as S0^2*N, "
                   "so freeing both is strictly degenerate and unidentifiable; "
                   "fix N for calibration and fix S0^2 for production CN")
    c3_paths = set(range(n_path)) if vary_c3 is True else \
        ({int(i) for i in vary_c3} if vary_c3 else set())
    c3_paths -= ms_path_set
    bad_c3 = c3_paths - set(range(n_path))
    if bad_c3:
        raise XAFSConfigError(
            "FIT", f"vary_c3 indices {sorted(bad_c3)} outside path range 0-{n_path - 1}")
    c4_paths = set(range(n_path)) if vary_c4 is True else \
        ({int(i) for i in vary_c4} if vary_c4 else set())
    c4_paths -= ms_path_set
    bad = c4_paths - set(range(n_path))
    if bad:
        raise XAFSConfigError(
            "FIT", f"vary_c4 indices {sorted(bad)} outside path range 0-{n_path - 1}")


    weight_slot_ids = []
    weight_groups = None
    weight_names = None
    n_group = 0
    w0 = None
    if vary_weights:
        if n_paths:
            raise XAFSConfigError(
                "FIT", "vary_weights and vary_n cannot both be enabled: amplitude appears only as "
                       "N*w, so freeing both is strictly degenerate")
        if path_groups is None:
            raise XAFSConfigError(
                "FIT", "vary_weights requires path_groups (component index for each path)")
        if len(path_groups) != n_path:
            raise XAFSConfigError(
                "FIT", f"path_groups length {len(path_groups)} != number of paths {n_path}")
        weight_groups = np.asarray([int(g) for g in path_groups], dtype=int)
        if weight_groups.min() < 0:
            raise XAFSConfigError("FIT", "path_groups cannot contain negative values")
        group_ids = sorted(set(weight_groups.tolist()))
        if group_ids != list(range(len(group_ids))):
            raise XAFSConfigError(
                "FIT", f"path_groups must be contiguous indices 0..K-1; received {group_ids}")
        n_group = len(group_ids)
        if n_group < 2:
            raise XAFSConfigError(
                "FIT", "vary_weights requires at least two components (one component has weight 1)")
        if weight_init is None:
            w0 = np.full(n_group, 1.0 / n_group)
        else:
            w0 = np.asarray(weight_init, dtype=float)
            if w0.shape != (n_group,):
                raise XAFSConfigError(
                    "FIT", f"weight_init length {len(w0)} != number of components {n_group}")
            if np.any(w0 <= 0) or abs(float(w0.sum()) - 1.0) > 1e-6:
                raise XAFSConfigError("FIT", "weight_init must be positive and sum to 1")
        weight_names = (list(path_group_names) if path_group_names is not None
                        else [f"group{k}" for k in range(n_group)])
        if len(weight_names) != n_group:
            raise XAFSConfigError(
                "FIT", f"path_group_names length {len(weight_names)} != number of components {n_group}")


    slots = []                       # [(path_idx, 'deltar'|'sigma2'|'n'|'c3'|'e0'), ...]
    x0, lower, upper = [], [], []
    if vary_sigma2 is True:
        s2_paths = set(range(n_path))
    else:
        s2_paths = ({int(i) for i in vary_sigma2} if vary_sigma2 else set())
        bad = s2_paths - set(range(n_path))
        if bad:
            raise XAFSConfigError(
                "FIT", f"vary_sigma2 indices {sorted(bad)} outside path range 0-{n_path - 1}")

    if sigma2_groups and vary_sigma2 is not True:
        raise XAFSConfigError(
            "FIT", "sigma2_groups and list-mode vary_sigma2 cannot be used together; "
                   "provide only sigma2_groups or only vary_sigma2")



    use_iso_deltar = bool(isotropic_deltar) and n_path > 1
    if use_iso_deltar:
        slots.append((-5, "alpha"))
        x0.append(0.0)
        lower.append(-0.08); upper.append(0.08)
    else:
        for i, path in enumerate(paths):
            if i in ms_path_set or i in link_deltar or i in con_dr:
                continue
            slots.append((i, "deltar"))
            x0.append(0.0); lower.append(deltar_lim[0]); upper.append(deltar_lim[1])


    s2_independent = set()
    if sigma2_groups:
        for gi, group in enumerate(sigma2_groups):
            slots.append((-4, gi))
            x0.append(float(sigma2_init)); lower.append(1e-4); upper.append(0.04)
    else:
        for i in sorted(s2_paths - ms_path_set - set(link_sigma2)):
            slots.append((i, "sigma2"))
            x0.append(float(sigma2_init)); lower.append(1e-4); upper.append(0.04)
            s2_independent.add(i)

    # 3) N
    for i in sorted(n_paths):



        degen = float(crystal_degen[i])


        if degen <= 0:
            raise XAFSConfigError(
                "FIT", f"Path {i} crystallographic degeneracy={degen} <= 0; cannot free its N "
                       f"for quantitative CN (zero/negative occupancy has no CN)")
        slots.append((i, "n"))
        x0.append(degen)
        lower.append(max(0.5, 0.1 * degen))
        upper.append(3.0 * degen)
    # 4) C3
    for i in sorted(c3_paths):
        slots.append((i, "c3"))
        x0.append(0.0); lower.append(-C3_LIMIT); upper.append(C3_LIMIT)
    # 4.5) C4(B7-3)
    for i in sorted(c4_paths):
        slots.append((i, "c4"))
        x0.append(0.0); lower.append(-C4_LIMIT); upper.append(C4_LIMIT)

    if vary_s02:
        slots.append((-2, "s02"))
        x0.append(1.0 if s02 is None else float(s02))
        lower.append(0.3); upper.append(1.3)

    if vary_weights:
        for k in range(n_group - 1):
            p0 = np.log(max(float(w0[k]), 1e-6) / max(float(w0[-1]), 1e-6))
            slots.append((-3, k))
            x0.append(float(np.clip(p0, -8.0, 8.0)))
            lower.append(-8.0); upper.append(8.0)
            weight_slot_ids.append(len(slots) - 1)

    if vary_delta_e0:
        slots.append((-1, "e0"))
        x0.append(0.0); lower.append(-15.0); upper.append(15.0)
    n_var = len(slots)
    x0 = np.asarray(x0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    slot_index = {s: idx for idx, s in enumerate(slots)}




    if not (np.isfinite(kmin) and np.isfinite(kmax) and kmin < kmax):
        raise XAFSConfigError("FIT", f"Invalid k window: [{kmin}, {kmax}]")
    if not (np.isfinite(rmin) and np.isfinite(rmax) and rmin < rmax):
        raise XAFSConfigError("FIT", f"Invalid R window: [{rmin}, {rmax}]")
    _k_data = np.asarray(chi_k.k, dtype=float)
    _k_lo = float(max(kmin, _k_data.min()))
    _k_hi = float(min(kmax, _k_data.max()))
    if _k_hi <= _k_lo:
        raise XAFSConfigError(
            "FIT", f"Effective k window is empty: requested [{kmin},{kmax}] does not overlap data support "
                   f"[{_k_data.min():.2f},{_k_data.max():.2f}]")
    n_idp_eff = independent_points(_k_lo, _k_hi, rmin, rmax)
    if n_var >= n_idp_eff:
        raise XAFSConfigError(
            "FIT", f"Number of free variables N_var={n_var} >= N_idp={n_idp_eff:.2f}"
                   f"(effective k in [{_k_lo:.2f},{_k_hi:.2f}], "
                   f"R in [{rmin},{rmax}]); violates the Stern rule, refusing to solve "
                   f"(reduce free parameters or enlarge the effective window)")


    for rec in con_list:
        if rec["kind"] != "bounds":
            continue
        key = (int(rec["path_index"]), rec["param"])
        if key not in slot_index:
            raise XAFSConfigError(
                "FIT", f"bounds target {rec['path']}:{rec['param']} is not a free variable "
                       f"(possibly constrained/fixed); cannot apply bounds")
        j = slot_index[key]
        lower[j] = max(float(lower[j]), float(rec["min"]))
        upper[j] = min(float(upper[j]), float(rec["max"]))
        if lower[j] >= upper[j]:
            raise XAFSConfigError(
                "FIT", f"bounds are incompatible with existing bounds: {rec['path']}:{rec['param']} "
                       f"[{lower[j]}, {upper[j]}]")
    for rec in con_list:
        if rec["kind"] != "n_sum":
            continue
        key = (int(rec["source_index"]), "n")
        if key not in slot_index:
            continue
        j = slot_index[key]
        ub = float(rec["total"]) / float(rec["coeff"])
        if ub <= float(lower[j]):
            raise XAFSConfigError(
                "FIT", f"n_sum constraint infeasible: total/coeff={ub:.3f} <= "
                       f"lower bound of N for {rec['source']} is {lower[j]:.3f}")
        upper[j] = min(float(upper[j]), ub)



    _kind_names = {"deltar": "ΔR", "sigma2": "σ²", "n": "N",
                   "c3": "C3", "c4": "C4", "s02": "S0²", "e0": "ΔE0",
                   "alpha": "lattice_alpha"}
    parameter_names = []
    for (pi, pkind) in slots:
        if pi == -4:
            parameter_names.append(f"s2grp:{sigma2_group_names[pkind]}")
        elif pi >= 0:
            plabel = (path_labels[pi] if path_labels is not None
                      else Path(datfiles[pi]).name)
            parameter_names.append(f"{plabel}:{_kind_names[pkind]}")
        elif pi == -3:
            parameter_names.append(f"w:{weight_names[pkind]}")
        else:
            parameter_names.append(_kind_names[pkind])

    def _link_root(mapping, key, what):
        """Follow the target -> source link chain to its root; raise an explicit error on cycles."""
        seen = set()
        k = int(key)
        while k in mapping:
            if k in seen:
                raise XAFSConfigError("FIT", f"{what} binding cycle at path {k}")
            seen.add(k)
            k = int(mapping[k])
        return k

    def _n_ratio_chain(key):
        """Resolve the multiplicative chain N_key = prod · N_root and return (root, prod)."""
        prod = 1.0
        k = int(key)
        seen = set()
        while k in link_n:
            if k in seen:
                raise XAFSConfigError("FIT", f"degen_ratio binding cycle at path {k}")
            seen.add(k)
            k, ratio = link_n[k]
            k = int(k)
            prod *= float(ratio)
        return k, prod

    def _n_constraint_chain(key):
        """Resolve the affine constraint chain N_key = const + coeff · N_root and return (root, coeff, const)."""
        if key in con_n:
            rec = con_n[key]
            root, coeff, const = _n_constraint_chain(int(rec["source_index"]))
            if rec["kind"] == "n_sum":
                return root, -float(rec["coeff"]) * coeff, \
                    float(rec["total"]) - float(rec["coeff"]) * const
            return root, float(rec["ratio"]) * coeff, float(rec["ratio"]) * const
        return int(key), 1.0, 0.0

    def _dr_constraint_chain(key):
        """Resolve the affine constraint chain ΔR_key = coeff · ΔR_root + const and return (root, coeff, const).

        Isomorphic to ``_n_constraint_chain``: deltar_offset adds to the constant term, while deltar_ratio multiplies both the coefficient and the accumulated constant.
        """
        coeff, const = 1.0, 0.0
        k = int(key)
        seen = set()
        while k in con_dr:
            if k in seen:
                raise XAFSConfigError("FIT", f"Delta R constraint cycle at path {k}")
            seen.add(k)
            rec = con_dr[k]
            if rec["kind"] == "deltar_ratio":
                ratio = float(rec["ratio"])
                coeff *= ratio
                const *= ratio
            else:
                const += float(rec["offset"])
            k = int(rec["source_index"])
        return k, coeff, const

    def _n_affine(key, seen=None):
        """Evaluate N_key = const + coeff · N_root by alternating link_n/con_n expansion (isomorphic to _n_of)."""
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"N constraint cycle at path {key}")
        seen = seen | {key}
        if key in link_n:
            src, ratio = link_n[key]
            r, c, b = _n_affine(int(src), seen)
            return r, float(ratio) * c, float(ratio) * b
        if key in con_n:
            rec = con_n[key]
            r, c, b = _n_affine(int(rec["source_index"]), seen)
            if rec["kind"] == "n_sum":
                return r, -float(rec["coeff"]) * c, \
                    float(rec["total"]) - float(rec["coeff"]) * b
            return r, float(rec["ratio"]) * c, float(rec["ratio"]) * b
        return int(key), 1.0, 0.0


    for _tgt in sorted(con_n):
        _root, _coeff, _const = _n_affine(_tgt)
        _rkey = (int(_root), "n")
        if _rkey in slot_index:
            _j = slot_index[_rkey]
            _lo, _hi = float(lower[_j]), float(upper[_j])
        else:
            _lo = _hi = float(crystal_degen[_root])
        _n_min = _const + _coeff * (_lo if _coeff >= 0 else _hi)
        if _n_min < -1e-9:
            raise XAFSConfigError(
                "FIT", f"Constraint feasibility check failed: minimum possible N for {fit_labels[_tgt]} "
                       f"={_n_min:.3f} < 0 (root {fit_labels[_root]} has "
                       f"N in [{_lo:.3f}, {_hi:.3f}]); negative CN is forbidden; "
                       f"fix the stoichiometric constraint or free the corresponding source N")

    def softmax_weights(x):
        """Convert current logits to normalized mixture weights (last component fixed as reference with logit = 0)."""
        p = np.asarray([x[slot_index[(-3, k)]] for k in range(n_group - 1)]
                       + [0.0], dtype=float)
        p = p - p.max()
        e = np.exp(p)
        return e / e.sum()


    ft_k = np.asarray(chi_k.k)
    data_r = ft.chi_r
    r_grid = ft.r
    mask = (r_grid >= rmin) & (r_grid <= rmax)
    if mask.sum() < 8:
        raise XAFSConfigError("FIT", f"Only {mask.sum()} points in R interval [{rmin},{rmax}]")






    data_r_by_kw: dict[int, np.ndarray] = {}
    scale_by_kw: dict[int, float] = {}
    for w in kw_tuple:
        if not multi_kw and w == int(getattr(ft, "kweight", primary_kw)):
            data_w = data_r
        else:
            data_w = athena.ft_to_r_space(
                ft_k, np.asarray(chi_k.chi), None, kmin, kmax, w, ft.dk).chi_r
        data_r_by_kw[w] = data_w
        if multi_kw:
            scale_by_kw[w] = float(np.sqrt(np.mean(np.abs(data_w[mask]) ** 2)))
            if not np.isfinite(scale_by_kw[w]) or scale_by_kw[w] <= 0:
                scale_by_kw[w] = 1.0
        else:
            scale_by_kw[w] = 1.0


    data_space_by_kw: dict = {}
    space_mask_by_kw: dict = {}
    space_scale_by_kw: dict = {}
    wt_r_window = None
    if fit_space == "q":
        for w in kw_tuple:
            bt = athena.back_ft_to_q_space(
                r_grid, data_r_by_kw[w], rmin=float(rmin), rmax=float(rmax),
                dr=float(getattr(ft, "dk", 0.1)))
            q = np.asarray(bt.q, dtype=float)
            mq = (q >= float(kmin)) & (q <= float(kmax))
            if int(mq.sum()) < 8:
                raise XAFSConfigError(
                    "FIT", f"Only {int(mq.sum())} points in q space [{kmin},{kmax}]")
            data_space_by_kw[w] = (q, np.asarray(bt.chi_q, dtype=complex))
            space_mask_by_kw[w] = mq
            s = float(np.sqrt(np.mean(np.abs(bt.chi_q[mq]) ** 2)))
            space_scale_by_kw[w] = s if np.isfinite(s) and s > 0 else 1.0
    elif fit_space == "wt":
        import larch_wt

        rlo = float(wt_rmin if wt_rmin is not None else rmin)
        rhi = float(wt_rmax if wt_rmax is not None else rmax)
        if rhi <= rlo:
            raise XAFSConfigError("FIT", f"Invalid WT R window: [{rlo},{rhi}]")
        wt_r_window = (rlo, rhi)
        wt_rmax_eff = max(rhi, float(rmax))
        for w in kw_tuple:
            wm = larch_wt.continuous_wavelet_transform(
                chi_k, sigma=float(wt_sigma), kmin=float(kmin),
                kmax=min(float(kmax), float(np.max(chi_k.k))),
                kweight=int(w), rmax=wt_rmax_eff, normalize=False)
            kc = np.asarray(wm.k_centers, dtype=float)
            klo = float(wt_kmin if wt_kmin is not None else kc.min())
            khi = float(wt_kmax if wt_kmax is not None else kc.max())
            mk = (kc >= klo) & (kc <= khi)
            mr = (np.asarray(wm.r) >= rlo) & (np.asarray(wm.r) <= rhi)
            if int(mk.sum()) < 3 or int(mr.sum()) < 3:
                raise XAFSConfigError(
                    "FIT", f"WT window too small: k={int(mk.sum())}, R={int(mr.sum())}")
            data_space_by_kw[w] = (kc, np.asarray(wm.r)[mr],
                                   np.asarray(wm.complex_map)[np.ix_(mk, mr)])
            space_mask_by_kw[w] = (mk, mr)
            block = data_space_by_kw[w][2]
            s = float(np.sqrt(np.mean(np.abs(block) ** 2)))
            space_scale_by_kw[w] = s if np.isfinite(s) and s > 0 else 1.0

    def _model_in_space(model_k, w):
        """Transform the model χ(k) onto the complex grid of the active fit_space."""
        if fit_space == "r":
            return _ft_model(model_k, w)
        if fit_space == "q":
            model_r = _ft_model(model_k, w)
            bt = athena.back_ft_to_q_space(
                r_grid, model_r, rmin=float(rmin), rmax=float(rmax),
                dr=float(getattr(ft, "dk", 0.1)))
            q_data = data_space_by_kw[w][0]
            return (np.interp(q_data, bt.q, np.asarray(bt.chi_q).real)
                    + 1j * np.interp(q_data, bt.q, np.asarray(bt.chi_q).imag))
        import larch_wt
        wm = larch_wt.continuous_wavelet_transform(
            _chi_k_like(model_k), sigma=float(wt_sigma), kmin=float(kmin),
            kmax=min(float(kmax), float(np.max(_chi_k_like(model_k).k))),
            kweight=int(w), rmax=max(wt_r_window[1], float(rmax)),
            normalize=False)
        return np.asarray(wm.complex_map)

    def _chi_k_like(model_k):
        from types import SimpleNamespace
        return SimpleNamespace(k=np.asarray(ft_k, dtype=float),
                               chi=np.asarray(model_k, dtype=float))


    def _dr_of(x, key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"Delta R binding cycle at path {key}")
        seen.add(key)
        if key in link_deltar:
            return _dr_of(x, int(link_deltar[key]), seen)
        if key in con_dr:
            rec = con_dr[key]
            src = _dr_of(x, int(rec["source_index"]), seen)
            if rec["kind"] == "deltar_ratio":
                return float(rec["ratio"]) * src
            return src + float(rec["offset"])
        sk = (int(key), "deltar")
        return float(x[slot_index[sk]]) if sk in slot_index else 0.0

    def _s2_of(x, key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"sigma^2 binding cycle at path {key}")
        seen.add(key)
        if key in link_sigma2:
            return _s2_of(x, int(link_sigma2[key]), seen)
        if key in sigma2_group_of_path:
            gi = sigma2_group_of_path[key]
            sk = (-4, gi)
            return float(x[slot_index[sk]]) if sk in slot_index \
                else float(sigma2_init)
        sk = (int(key), "sigma2")
        return float(x[slot_index[sk]]) if sk in slot_index \
            else float(sigma2_init)

    def _n_of(x, key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"N binding cycle at path {key}")
        seen.add(key)
        if key in link_n:
            src, ratio = link_n[key]
            return float(ratio) * _n_of(x, int(src), seen)
        if key in con_n:
            rec = con_n[key]
            src_val = _n_of(x, int(rec["source_index"]), seen)
            if rec["kind"] == "n_sum":
                return float(rec["total"]) - float(rec["coeff"]) * src_val
            return float(rec["ratio"]) * src_val
        sk = (int(key), "n")
        return (float(x[slot_index[sk]]) if sk in slot_index
                else float(crystal_degen[key]))

    def apply_params(x):
        """Write the parameter vector back to FEFF paths: ΔR/σ²/E0 via params and N via path.degen."""
        by_path = {}
        for (i, kind), v in zip(slots, x):
            v = float(v)
            if i == -4:

                for pi in sigma2_groups[kind]:
                    by_path.setdefault(pi, {})["sigma2"] = v
            elif i >= 0:
                by_path.setdefault(i, {})[kind] = v
            elif i == -2:
                by_path.setdefault(-2, {})["s02"] = v
            elif i == -1:
                by_path.setdefault(-1, {})["e0"] = v

        for tgt in set(link_deltar) | set(con_dr):
            by_path.setdefault(tgt, {})["deltar"] = _dr_of(x, tgt)
        for tgt in link_sigma2:
            by_path.setdefault(tgt, {})["sigma2"] = _s2_of(x, tgt)
        for tgt in set(link_n) | set(con_n):
            by_path.setdefault(tgt, {})["n"] = _n_of(x, tgt)
        s02_val = by_path.get(-2, {}).get("s02", s02)
        alpha_val = (float(x[slot_index[(-5, "alpha")]])
                     if use_iso_deltar else None)
        w = softmax_weights(x) if vary_weights else None
        for i, path in enumerate(paths):
            v = by_path.get(i, {})
            if w is not None:

                path.degen = float(crystal_degen[i]
                                   * w[int(weight_groups[i])])
            elif "n" in v:
                path.degen = v["n"]
            if alpha_val is not None and i not in ms_path_set:
                dr_value = alpha_val * float(path.reff)
            else:
                dr_value = v.get("deltar", 0.0)
            set_path_parameters(
                path, s02=s02_val,
                delta_r=dr_value,
                sigma2=v.get("sigma2", sigma2_init),
                delta_e0=by_path.get(-1, {}).get("e0", 0.0),
                third=v.get("c3"), fourth=v.get("c4"))

        for idx, (parent, reff_ratio, degen_ratio, s2_ratio) in ms_by_path.items():
            if use_iso_deltar:
                dr_p = float(alpha_val) * float(paths[parent].reff)
            else:
                dr_p = _dr_of(x, parent)
            if parent in sigma2_group_of_path:
                s2_key = (-4, sigma2_group_of_path[parent])
                s2_p = (float(x[slot_index[s2_key]])
                        if s2_key in slot_index else float(sigma2_init))
            elif (parent, "sigma2") in slot_index:
                s2_p = float(x[slot_index[(parent, "sigma2")]])
            else:
                s2_p = float(sigma2_init)
            if vary_weights:
                n_parent = float(crystal_degen[parent]
                                 * w[int(weight_groups[parent])])
            else:
                n_parent = _n_of(x, parent)
            paths[idx].degen = float(degen_ratio * n_parent)
            set_path_parameters(
                paths[idx], s02=s02_val, delta_r=dr_p * reff_ratio,
                sigma2=s2_p * s2_ratio,
                delta_e0=by_path.get(-1, {}).get("e0", 0.0), third=None)

    def _ft_model(model_k, w):
        """Fourier-transform the model χ(k) with k-weight w and interpolate onto the data R grid."""
        model_ft = athena.ft_to_r_space(ft_k, model_k, None, kmin, kmax,
                                        w, ft.dk)
        return np.interp(r_grid, model_ft.r, model_ft.chi_r.real) \
            + 1j * np.interp(r_grid, model_ft.r, model_ft.chi_r.imag)

    def model_chi_r(w=None):
        """Single-weight compatibility entry point returning the model χ(R) for the primary k-weight."""
        return _ft_model(exafs_model_k(paths, ft_k),
                         primary_kw if w is None else w)


    bvs_cfg = None
    if bvs_restraint is not None:
        if not isinstance(bvs_restraint, dict):
            raise XAFSConfigError("FIT", "bvs_restraint must be a dictionary")
        try:
            bvs_target_val = float(bvs_restraint["target"])
            bvs_sigma_val = float(bvs_restraint.get("sigma", 0.1))
        except (KeyError, TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", "bvs_restraint requires target and positive sigma") from exc
        if not np.isfinite(bvs_target_val):
            raise XAFSConfigError("FIT", "bvs_restraint.target is non-finite")
        if not np.isfinite(bvs_sigma_val) or bvs_sigma_val <= 0:
            raise XAFSConfigError("FIT", "bvs_restraint.sigma must be > 0")
        bvs_cfg = {
            "target": bvs_target_val,
            "sigma": bvs_sigma_val,
            "r0_table": bvs_restraint.get("r0_table"),
            "absorber": bvs_restraint.get("absorber"),
            "b": float(bvs_restraint.get("b", 0.37)),
        }

    def _current_bvs():
        rows = []
        for i, path in enumerate(paths):
            label = (path_labels[i] if path_labels is not None
                     else Path(datfiles[i]).name)



            try:
                dr_now = float(
                    path.params[path.pathpar_name("deltar")].value)
            except (AttributeError, KeyError):
                dr_now = float(getattr(path, "deltar", 0.0) or 0.0)
            rows.append({
                "label": label,
                "N": float(path.degen),
                "R": float(path.reff) + dr_now,
                "scatterer": _scatterer_for(i),
            })
        return bond_valence_sum(
            rows, r0_table=bvs_cfg["r0_table"], b=bvs_cfg["b"],
            absorber=bvs_cfg["absorber"])

    def residual(x):
        apply_params(x)
        model_k = exafs_model_k(paths, ft_k)
        parts = []
        for w in kw_tuple:
            if fit_space == "r":
                model_w = _ft_model(model_k, w)
                data_w = data_r_by_kw[w]
                dr = (model_w.real - data_w.real)[mask]
                di = (model_w.imag - data_w.imag)[mask]
                if multi_kw:
                    dr = dr / scale_by_kw[w]
                    di = di / scale_by_kw[w]
            elif fit_space == "q":
                model_w = _model_in_space(model_k, w)
                data_w = data_space_by_kw[w][1]
                mq = space_mask_by_kw[w]
                dr = (model_w.real - data_w.real)[mq] / space_scale_by_kw[w]
                di = (model_w.imag - data_w.imag)[mq] / space_scale_by_kw[w]
            else:
                mk, mr = space_mask_by_kw[w]
                model_full = _model_in_space(model_k, w)
                model_w = model_full[np.ix_(mk, mr)]
                data_w = data_space_by_kw[w][2]
                dr = ((model_w.real - data_w.real)
                      / space_scale_by_kw[w]).ravel()
                di = ((model_w.imag - data_w.imag)
                      / space_scale_by_kw[w]).ravel()
            parts.append(dr)
            parts.append(di)
        if bvs_cfg is not None:
            bvs_now = _current_bvs()
            parts.append(np.asarray(
                [(bvs_now - bvs_cfg["target"]) / bvs_cfg["sigma"]]))
        return np.concatenate(parts)

    solution = least_squares(residual, x0, bounds=(lower, upper))
    opt = optimizer_snapshot(solution)

    n_bvs = 1 if bvs_cfg is not None else 0
    n_data_fun = max(len(solution.fun) - n_bvs, 0)
    n_eff_grid = (n_data_fun // max(len(kw_tuple), 1)) + n_bvs
    dof = max(n_eff_grid - n_var, 1)

    jac = np.asarray(getattr(solution, "jac", np.empty((0, n_var))),
                     dtype=float)
    jac_usable = bool(jac.ndim == 2 and jac.shape[1] == n_var
                      and jac.size > 0 and np.all(np.isfinite(jac)))
    if jac_usable:
        _, s_jac, vt_jac = np.linalg.svd(jac, full_matrices=False)
        sv_tol = (float(s_jac.max()) * max(jac.shape)
                  * np.finfo(float).eps if s_jac.size else 0.0)
        keep_sv = s_jac > sv_tol
        cost_val = getattr(solution, "cost", float("nan"))
        try:
            cost_val = float(cost_val)
        except (TypeError, ValueError):
            cost_val = float("nan")
        if np.any(keep_sv):
            j_inv_t = vt_jac[keep_sv].T / s_jac[keep_sv]
            covariance = (j_inv_t @ j_inv_t.T) * (2 * cost_val / dof)
        else:
            covariance = np.zeros((n_var, n_var), dtype=float)
    else:
        keep_sv = np.zeros(0, dtype=bool)
        covariance = np.zeros((n_var, n_var), dtype=float)
    errors = np.sqrt(np.abs(np.diag(covariance)))


    denom = np.outer(errors, errors)
    correlation = np.divide(covariance, denom,
                            out=np.zeros_like(covariance), where=denom > 0)
    np.fill_diagonal(correlation, 1.0)



    jac_rank = int(np.sum(keep_sv))


    mixture_weights = None
    w_final = None
    w_err_final = None
    if vary_weights:
        w_final = softmax_weights(solution.x)
        cov_pp = covariance[np.ix_(weight_slot_ids, weight_slot_ids)]

        G = np.zeros((n_group, n_group - 1), dtype=float)
        for k in range(n_group):
            for j in range(n_group - 1):
                G[k, j] = w_final[k] * ((1.0 if k == j else 0.0) - w_final[j])
        cov_w = G @ cov_pp @ G.T
        w_err_final = np.sqrt(np.abs(np.diag(cov_w)))
        mixture_weights = [
            {"group": weight_names[k], "weight": float(w_final[k]),
             "weight_err": float(w_err_final[k])}
            for k in range(n_group)]


    s2_group_values = {}
    s2_group_errors = {}
    if sigma2_groups:
        for gi in range(n_s2_group):
            slot_key = (-4, gi)
            if slot_key in slot_index:
                s2_group_values[gi] = float(
                    solution.x[slot_index[slot_key]])
                s2_group_errors[gi] = float(
                    errors[slot_index[slot_key]])


    apply_params(solution.x)
    alpha_val = (float(solution.x[slot_index[(-5, "alpha")]])
                 if use_iso_deltar else None)
    alpha_err = (float(errors[slot_index[(-5, "alpha")]])
                 if use_iso_deltar else None)

    def _dr_err_of(key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"Delta R error chain cycle at path {key}")
        seen.add(key)
        if key in link_deltar:
            return _dr_err_of(int(link_deltar[key]), seen)
        if key in con_dr:
            rec = con_dr[key]
            src_err = _dr_err_of(int(rec["source_index"]), seen)
            if src_err is None:
                return None

            scale = (abs(float(rec["ratio"]))
                     if rec["kind"] == "deltar_ratio" else 1.0)
            return float(scale * src_err)
        sk = (int(key), "deltar")
        return float(errors[slot_index[sk]]) if sk in slot_index else None

    def _s2_err_of(key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"sigma^2 error chain cycle at path {key}")
        seen.add(key)
        if key in link_sigma2:
            return _s2_err_of(int(link_sigma2[key]), seen)
        if key in sigma2_group_of_path:
            gi = sigma2_group_of_path[key]
            return s2_group_errors.get(gi)
        sk = (int(key), "sigma2")
        return float(errors[slot_index[sk]]) if sk in slot_index else None

    def _n_err_of(key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise XAFSConfigError("FIT", f"N error chain cycle at path {key}")
        seen.add(key)
        if vary_weights:
            return float(crystal_degen[key]
                         * w_err_final[int(weight_groups[key])])
        if key in link_n:
            src, ratio = link_n[key]
            e = _n_err_of(int(src), seen)
            return None if e is None else float(ratio) * e
        if key in con_n:
            rec = con_n[key]
            e = _n_err_of(int(rec["source_index"]), seen)
            if e is None:
                return None
            coeff = (float(rec["coeff"]) if rec["kind"] == "n_sum"
                     else float(rec["ratio"]))
            return abs(coeff) * e
        sk = (int(key), "n")
        return float(errors[slot_index[sk]]) if sk in slot_index else None

    fit_paths_list = []
    for i, path in enumerate(paths):
        if i in ms_by_path:
            parent, reff_ratio, degen_ratio, s2_ratio = ms_by_path[i]
            if use_iso_deltar:
                dr_p = float(alpha_val) * float(paths[parent].reff)
                dr_err_p = float(alpha_err) * float(paths[parent].reff)
            else:
                dr_p = _dr_of(solution.x, parent)
                dr_err_p = _dr_err_of(parent)
            s2_p = _s2_of(solution.x, parent)
            s2_err_p = _s2_err_of(parent)
            n_err_p = _n_err_of(parent)
            fit_paths_list.append(PathFit(
                label=(path_labels[i] if path_labels is not None
                       else Path(datfiles[i]).name),
                reff=float(path.reff),
                degeneracy=float(path.degen),
                delta_r=float(dr_p * reff_ratio),
                delta_r_err=(0.0 if dr_err_p is None
                             else float(dr_err_p * reff_ratio)),
                sigma2=float(s2_p * s2_ratio),
                sigma2_err=(None if s2_err_p is None
                            else float(s2_err_p * s2_ratio)),
                n_err=(None if n_err_p is None
                       else float(n_err_p * degen_ratio)),
                sigma2_at_bound=bool(s2_p * s2_ratio <= 5e-4),
                nleg=int(getattr(path, "nleg", 2)),
                scatterer=_scatterer_for(i),
                ms_parent=(path_labels[parent]
                           if path_labels is not None else str(parent))))
            continue
        if i in sigma2_group_of_path or i in link_sigma2 \
                or (i, "sigma2") in slot_index:
            s2_val = _s2_of(solution.x, i)
            s2_err = _s2_err_of(i)
            s2_at_bound = s2_val <= 5e-4
        else:
            s2_val = float(sigma2_init)
            s2_err = None
            s2_at_bound = False
        c3_val = (float(solution.x[slot_index[(i, "c3")]])
                  if i in c3_paths else None)
        c3_err_val = (float(errors[slot_index[(i, "c3")]])
                      if i in c3_paths else None)
        c4_val = (float(solution.x[slot_index[(i, "c4")]])
                  if i in c4_paths else None)
        c4_err_val = (float(errors[slot_index[(i, "c4")]])
                      if i in c4_paths else None)
        if use_iso_deltar:
            dr_val = float(alpha_val) * float(paths[i].reff)
            dr_err_val = float(alpha_err) * float(paths[i].reff)
        else:
            dr_val = _dr_of(solution.x, i)
            dr_err_val = _dr_err_of(i)
        fit_paths_list.append(PathFit(
            label=(path_labels[i] if path_labels is not None
                   else Path(datfiles[i]).name),
            reff=float(path.reff),

            degeneracy=(float(crystal_degen[i] * w_final[int(weight_groups[i])])
                        if vary_weights else float(path.degen)),
            delta_r=dr_val,
            delta_r_err=dr_err_val,
            sigma2=float(s2_val),
            sigma2_err=s2_err,
            n_err=((float(crystal_degen[i]
                          * w_err_final[int(weight_groups[i])]))
                   if vary_weights else _n_err_of(i)),
            c3=c3_val,
            c3_err=c3_err_val,
            c3_at_bound=bool(c3_val is not None
                             and abs(c3_val) >= 0.8 * C3_LIMIT),
            c4=c4_val,
            c4_err=c4_err_val,
            c4_at_bound=bool(c4_val is not None
                             and abs(c4_val) >= 0.8 * C4_LIMIT),
            sigma2_at_bound=s2_at_bound,
            scatterer=_scatterer_for(i)))




    apply_params(solution.x)
    model_k_final = exafs_model_k(paths, ft_k)

    def _space_rfactor(w):
        if fit_space == "r":
            return float(r_factor(data_r_by_kw[w],
                                  _ft_model(model_k_final, w), mask))
        if fit_space == "q":
            mq = space_mask_by_kw[w]
            data_w = data_space_by_kw[w][1][mq]
            model_w = _model_in_space(model_k_final, w)[mq]
            ones = np.ones(mq.sum(), dtype=bool)
            return float(r_factor(data_w, model_w, ones))
        mk, mr = space_mask_by_kw[w]
        data_w = data_space_by_kw[w][2].ravel()
        model_w = _model_in_space(model_k_final, w)[np.ix_(mk, mr)].ravel()
        ones = np.ones(data_w.size, dtype=bool)
        return float(r_factor(data_w, model_w, ones))

    r_factors_by_kweight = {
        int(w): _space_rfactor(w) for w in kw_tuple}


    bvs_value = None
    bvs_target_out = None
    bvs_chi2_out = None
    if bvs_cfg is not None:
        bvs_value = float(_current_bvs())
        bvs_target_out = float(bvs_cfg["target"])
        bvs_chi2_out = float(
            ((bvs_value - bvs_target_out) / bvs_cfg["sigma"]) ** 2)


    data_fun = (solution.fun[:-1] if bvs_cfg is not None
                else solution.fun)
    rss = float(np.sum(data_fun ** 2))
    n_obs = int(data_fun.size)
    n_idp = n_idp_eff
    aic = bic = None
    if n_obs > 0 and rss > 0 and n_idp > 0:
        aic = float(n_idp * np.log(rss / n_obs) + 2.0 * n_var)
        bic = float(n_idp * np.log(rss / n_obs)
                    + n_var * np.log(max(n_idp, 1.0)))

    epsilon_r = None
    chi_square = None
    reduced_chi_square = None
    try:
        epsilon_r = estimate_r_noise(
            chi_k, kmin, kmax, kweight=int(primary_kw), dk=float(ft.dk))
    except XAFSConfigError:
        epsilon_r = None
    n_grid = int(mask.sum())
    if fit_space == "r" and not multi_kw:
        if epsilon_r is not None and epsilon_r > 0:
            data_main = data_r_by_kw[int(primary_kw)]
            model_main = _ft_model(model_k_final, int(primary_kw))
            diff2 = float(
                np.sum(np.abs(data_main[mask] - model_main[mask]) ** 2))
            chi_square = (n_idp * diff2
                          / (2.0 * max(n_grid, 1) * epsilon_r ** 2))
            reduced_chi_square = chi_square / max(n_idp - n_var, 1.0)
    elif n_obs > 0:
        snr2_terms = []
        for w in kw_tuple:
            try:
                eps_w = (epsilon_r if int(w) == int(primary_kw)
                         else estimate_r_noise(
                             chi_k, kmin, kmax, kweight=int(w),
                             dk=float(ft.dk)))
            except XAFSConfigError:
                eps_w = None
            if eps_w is not None and eps_w > 0:
                sr2_w = float(
                    np.mean(np.abs(data_r_by_kw[int(w)][mask]) ** 2))
                if np.isfinite(sr2_w) and sr2_w > 0:
                    snr2_terms.append(sr2_w / (eps_w ** 2))
        if snr2_terms:
            chi_square = float(
                n_idp * (rss / max(n_obs, 1)) * float(np.mean(snr2_terms)))
            reduced_chi_square = chi_square / max(n_idp - n_var, 1.0)

    nidp_scale_factor = float(np.sqrt(
        max(n_eff_grid - n_var, 1) / max(n_idp_eff - n_var, 1)))
    return FitResult(
        paths=fit_paths_list,
        s02=(float(solution.x[slot_index[(-2, "s02")]])
             if vary_s02 else float(s02)),
        s02_err=(float(errors[slot_index[(-2, "s02")]]) if vary_s02 else None),
        delta_e0=float(solution.x[slot_index[(-1, "e0")]]) if vary_delta_e0 else 0.0,
        delta_e0_err=float(errors[slot_index[(-1, "e0")]]) if vary_delta_e0 else 0.0,
        r_factor=r_factors_by_kweight[int(primary_kw)],
        n_independent=float(n_idp),
        n_variables=n_var,
        epsilon_r=epsilon_r,
        chi_square=chi_square,
        reduced_chi_square=reduced_chi_square,
        lattice_strain=alpha_val,
        lattice_strain_err=alpha_err,
        kmin=float(kmin), kmax=float(kmax),
        rmin=float(rmin), rmax=float(rmax),
        mixture_weights=mixture_weights,
        parameter_names=parameter_names,
        correlation=correlation,
        sigma2_groups=sigma2_groups,
        nidp_scale_factor=nidp_scale_factor,
        sigma2_group_names=sigma2_group_names,
        kweights=kw_tuple,
        r_factors_by_kweight=r_factors_by_kweight,
        model_r=np.asarray(r_grid, dtype=float),
        model_chi_r=np.asarray(
            _ft_model(model_k_final, primary_kw), dtype=complex),
        model_k=np.asarray(model_k_final, dtype=float),
        model_k_grid=np.asarray(ft_k, dtype=float),
        aic=aic, bic=bic,
        bvs=bvs_value, bvs_target=bvs_target_out,
        bvs_chi2=bvs_chi2_out,
        fit_space=fit_space,
        jac_rank=jac_rank, rank_deficient=(jac_rank < n_var),
        optimizer_success=opt["optimizer_success"],
        optimizer_status=opt["optimizer_status"],
        optimizer_message=opt["optimizer_message"],
        optimizer_nfev=opt["optimizer_nfev"])
