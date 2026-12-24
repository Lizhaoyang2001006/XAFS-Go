# -*- coding: utf-8 -*-
"""artemis_fit_multi.py -- #5b Global constrained multi-dataset co-refinement (pure extraction from artemis.py).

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
    HBAR2_OVER_2KB, correlated_debye_sigma2, einstein_sigma2,
    exafs_model_k, independent_points, optimizer_snapshot, r_factor,
    set_path_parameters,
)


def fit_multi_datasets(
    datasets: list[dict],
    shared_bonds: list[dict] | None = None,
    einstein_models: list[dict] | None = None,
    share_e0="auto",
    debye_models: list[dict] | None = None,
) -> dict:
    """Global constrained co-refinement across multiple EXAFS datasets.

    Supported scenarios:
        1. Bimetallic dual-edge fitting (e.g., Pt L3 + Co K): enforce R_A-B = R_B-A and σ²_A-B = σ²_B-A via ``shared_bonds``.
        2. Temperature-dependent series (e.g., 80 K + 350 K): drive σ²(T) with global (σ²_static, Θ_E) parameters via ``einstein_models``.
        3. Correlated Debye model (B14-3): drive distance-dependent σ²(T, R_eff) with global (σ²_static, Θ_D) via ``debye_models`` so nearby shells exhibit correlated-motion suppression.

    Objective function:
        Each dataset d is normalized by its experimental RMS norm s_d = sqrt(mean(|χ_data,d(R)|²)) inside mask_d before concatenation:
            min Σ_d ||(χ_model,d - χ_data,d) / s_d||²
        preventing high-amplitude (e.g., low-T) spectra from dominating the least-squares fit.

    Args:
        datasets: List of dicts containing ``name``, ``chi_k``, ``ft``, ``datfiles``, ``rmin``, ``rmax``, ``kmin``, ``kmax``, ``kweight``, ``s02``, ``vary_n``, ``path_degen``, ``path_labels``, and ``temperature_K``.
        shared_bonds: List of dicts ``{"target": (ds_b, path_b), "source": (ds_a, path_a), "share_deltar": bool, "share_sigma2": bool, "degen_ratio": float | None}``. Target paths reuse source ΔR/σ²/N slots (N scaled by degen_ratio when not None).
        einstein_models: List of dicts ``{"paths": [(ds, path), ...], "reduced_mass_amu": float, "theta_e_init": float = 350.0}``.
        debye_models: List of dicts ``{"paths": [(ds, path), ...], "mass_absorber": float, "mass_scatterer": float, "theta_d_init": float = 400.0, "k_debye": float | None}``. Mutually exclusive with einstein/share_sigma2 on the same path.

    Returns:
        Dict containing ``datasets`` (list of FitResult), ``n_independent_total``, ``n_variables_total``, ``global_r_factor``, ``einstein_results``, ``debye_results``, ``parameter_names``, and ``correlation``.

    Notes:
        ``share_e0`` controls ΔE₀ grouping (B12-1): True shares one ΔE₀ across all datasets; False assigns one per dataset; "auto" (default) groups by ``datasets[di]["edge_group"]``, falling back to ``edge``, then to a single shared group. Dual-edge fits should place distinct edges in separate groups.
    """
    from scipy.optimize import least_squares

    if not datasets:
        raise XAFSConfigError("FIT", "datasets cannot be empty")
    n_ds = len(datasets)
    required = ("chi_k", "ft", "datfiles", "rmin", "rmax",
                "kmin", "kmax", "kweight")
    for di, d in enumerate(datasets):
        for key in required:
            if d.get(key) is None:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} is missing field {key!r}")
        if not d["datfiles"]:
            raise XAFSConfigError("FIT", f"Dataset {di} has empty datfiles")
        if d.get("s02") is None:
            raise XAFSConfigError(
                "FIT", f"Dataset {di} did not provide s02; S0^2 must be explicit")


    ds_paths: list[list] = []
    crystal_degen: list[list[float]] = []
    for di, d in enumerate(datasets):
        paths = [load_feff_path(f) for f in d["datfiles"]]
        degs = d.get("path_degen")
        if degs is not None:
            if len(degs) != len(paths):
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} path_degen length {len(degs)} "
                           f"!= number of paths {len(paths)}")
            for p, deg in zip(paths, degs):
                p.degen = float(deg)
        labels = d.get("path_labels")
        if labels is not None and len(labels) != len(paths):
            raise XAFSConfigError(
                "FIT", f"Dataset {di} path_labels length {len(labels)} "
                       f"!= number of paths {len(paths)}")
        ds_paths.append(paths)
        crystal_degen.append([float(p.degen) for p in paths])

    def _check_path(di, pi, what):
        if di < 0 or di >= n_ds:
            raise XAFSConfigError(
                "FIT", f"{what} dataset index {di} outside 0-{n_ds - 1}")
        if pi < 0 or pi >= len(ds_paths[di]):
            raise XAFSConfigError(
                "FIT", f"{what} path index {pi} outside dataset {di} "
                       f"0–{len(ds_paths[di]) - 1}")


    bound_deltar: dict[tuple, tuple] = {}
    bound_sigma2: dict[tuple, tuple] = {}
    bound_n: dict[tuple, tuple] = {}
    for bi, bond in enumerate(shared_bonds or []):
        try:
            tgt = tuple(int(v) for v in bond["target"])
            src = tuple(int(v) for v in bond["source"])
        except (KeyError, TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", f"shared_bonds[{bi}] target/source must be "
                       f"(dataset index, path index)") from exc
        if len(tgt) != 2 or len(src) != 2:
            raise XAFSConfigError(
                "FIT", f"shared_bonds[{bi}] target/source must each contain two integers")
        _check_path(tgt[0], tgt[1], f"shared_bonds[{bi}].target")
        _check_path(src[0], src[1], f"shared_bonds[{bi}].source")
        if tgt == src:
            raise XAFSConfigError(
                "FIT", f"shared_bonds[{bi}] target and source are identical; "
                       f"self-binding creates no constraint")
        if bond.get("share_deltar"):
            if tgt in bound_deltar:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple share_deltar links")
            bound_deltar[tgt] = src
        if bond.get("share_sigma2"):
            if tgt in bound_sigma2:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple share_sigma2 links")
            bound_sigma2[tgt] = src
        ratio = bond.get("degen_ratio")
        if ratio is not None:
            ratio = float(ratio)
            if not np.isfinite(ratio) or ratio <= 0:
                raise XAFSConfigError(
                    "FIT", f"shared_bonds[{bi}].degen_ratio={ratio!r} "
                           f"must be positive")
            if tgt in bound_n:
                raise XAFSConfigError(
                    "FIT", f"Path {tgt} is bound by multiple degen_ratio links")
            bound_n[tgt] = (src, ratio)


    einstein_groups = list(einstein_models or [])
    einstein_of: dict[tuple, int] = {}
    for gi, model in enumerate(einstein_groups):
        try:
            mu = float(model["reduced_mass_amu"])
            plist = model["paths"]
        except (KeyError, TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", f"einstein_models[{gi}] is missing reduced_mass_amu/paths") from exc
        if not np.isfinite(mu) or mu <= 0:
            raise XAFSConfigError(
                "FIT", f"einstein_models[{gi}].reduced_mass_amu={mu!r} "
                       f"must be > 0")
        if not plist:
            raise XAFSConfigError(
                "FIT", f"einstein_models[{gi}].paths cannot be empty")
        for item in plist:
            if len(item) != 2:
                raise XAFSConfigError(
                    "FIT", f"einstein_models[{gi}].paths entries must be "
                           f"(dataset index, path index)")
            di, pi = int(item[0]), int(item[1])
            _check_path(di, pi, f"einstein_models[{gi}].paths")
            key = (di, pi)
            if key in einstein_of:
                raise XAFSConfigError(
                    "FIT", f"Path {key} appears in multiple Einstein groups")
            if key in bound_sigma2:
                raise XAFSConfigError(
                    "FIT", f"Path {key} is constrained by both share_sigma2 and an Einstein model")
            temp = datasets[di].get("temperature_K")
            if temp is None:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} uses an Einstein model but temperature_K is missing")
            if float(temp) <= 0:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} temperature_K={temp!r} must be > 0")
            einstein_of[key] = gi






    debye_groups = list(debye_models or [])
    debye_of: dict[tuple, int] = {}
    for gi, model in enumerate(debye_groups):
        try:
            m_abs = float(model["mass_absorber"])
            m_sc = float(model["mass_scatterer"])
            plist = model["paths"]
        except (KeyError, TypeError, ValueError) as exc:
            raise XAFSConfigError(
                "FIT", f"debye_models[{gi}] is missing "
                       f"mass_absorber/mass_scatterer/paths") from exc
        if not (np.isfinite(m_abs) and m_abs > 0):
            raise XAFSConfigError(
                "FIT", f"debye_models[{gi}].mass_absorber={m_abs!r} must be > 0")
        if not (np.isfinite(m_sc) and m_sc > 0):
            raise XAFSConfigError(
                "FIT", f"debye_models[{gi}].mass_scatterer={m_sc!r} must be > 0")
        if not plist:
            raise XAFSConfigError(
                "FIT", f"debye_models[{gi}].paths cannot be empty")
        for item in plist:
            if len(item) != 2:
                raise XAFSConfigError(
                    "FIT", f"debye_models[{gi}].paths entries must be "
                           f"(dataset index, path index)")
            di, pi = int(item[0]), int(item[1])
            _check_path(di, pi, f"debye_models[{gi}].paths")
            key = (di, pi)
            if key in debye_of:
                raise XAFSConfigError(
                    "FIT", f"Path {key} appears in multiple Debye groups")
            if key in einstein_of:
                raise XAFSConfigError(
                    "FIT", f"Path {key} is constrained by both Debye and Einstein models")
            if key in bound_sigma2:
                raise XAFSConfigError(
                    "FIT", f"Path {key} is constrained by both share_sigma2 and a Debye model")
            temp = datasets[di].get("temperature_K")
            if temp is None:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} uses a Debye model but temperature_K is missing")
            if float(temp) <= 0:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} temperature_K={temp!r} must be > 0")
            debye_of[key] = gi


    ds_n_paths: list[set[int]] = []
    for di, d in enumerate(datasets):
        vn = d.get("vary_n", False)
        n_path = len(ds_paths[di])
        if vn is True:
            nset = set(range(n_path))
        elif vn:
            nset = {int(i) for i in vn}
            bad = nset - set(range(n_path))
            if bad:
                raise XAFSConfigError(
                    "FIT", f"Dataset {di} vary_n indices {sorted(bad)} "
                           f"outside 0-{n_path - 1}")
        else:
            nset = set()
        ds_n_paths.append(nset)


    if share_e0 is True:
        e0_raw_groups = ["global"] * n_ds
    elif share_e0 is False:
        e0_raw_groups = [f"ds{di}" for di in range(n_ds)]
    elif str(share_e0).lower() == "auto":
        e0_raw_groups = []
        for di, d in enumerate(datasets):
            key = d.get("edge_group")
            if key is None:
                key = d.get("edge")
            e0_raw_groups.append("global" if key is None else str(key))
        if all(k == "global" for k in e0_raw_groups):
            e0_raw_groups = ["global"] * n_ds
    else:
        raise XAFSConfigError(
            "FIT", f"share_e0={share_e0!r} supports only True / False / 'auto'")
    e0_group_order = []
    for key in e0_raw_groups:
        if key not in e0_group_order:
            e0_group_order.append(key)
    e0_group_index = {key: gi for gi, key in enumerate(e0_group_order)}
    e0_group_of_ds = [e0_group_index[key] for key in e0_raw_groups]
    n_e0_groups = len(e0_group_order)

    def e0_slot_key(gi):

        return ("global", "e0") if n_e0_groups == 1 else ("e0grp", gi)


    slots: list[tuple] = []
    x0: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_slot(key, init, lo, hi):
        slots.append(key)
        x0.append(float(init))
        lower.append(float(lo))
        upper.append(float(hi))

    for di in range(n_ds):
        for pi in range(len(ds_paths[di])):
            key = (di, pi)
            if key not in bound_deltar:
                add_slot((di, pi, "deltar"), 0.0, -0.3, 0.3)
            if key not in bound_sigma2 and key not in einstein_of \
                    and key not in debye_of:
                add_slot((di, pi, "sigma2"), 0.005, 1e-4, 0.04)
            if pi in ds_n_paths[di] and key not in bound_n:
                deg = crystal_degen[di][pi]
                if deg <= 0:
                    raise XAFSConfigError(
                        "FIT", f"Dataset {di} path {pi} crystallographic degeneracy={deg} <= 0; "
                               f"cannot free its N for quantitative CN (zero/negative occupancy has no CN)")
                add_slot((di, pi, "n"), deg,
                         max(0.5, 0.1 * deg), 3.0 * deg)
    for gi, model in enumerate(einstein_groups):
        add_slot(("einstein", gi, "sigma2_static"), 0.001, 0.0, 0.015)
        te0 = float(model.get("theta_e_init", 350.0))
        if not np.isfinite(te0) or not (80.0 <= te0 <= 1200.0):
            raise XAFSConfigError(
                "FIT", f"einstein_models[{gi}].theta_e_init={te0!r} "
                       f"must be within [80.0, 1200.0] K")
        add_slot(("einstein", gi, "theta_e"), te0, 80.0, 1200.0)
    for gi, model in enumerate(debye_groups):
        add_slot(("debye", gi, "sigma2_static"), 0.001, 0.0, 0.015)
        td0 = float(model.get("theta_d_init", 400.0))
        if not np.isfinite(td0) or not (80.0 <= td0 <= 1200.0):
            raise XAFSConfigError(
                "FIT", f"debye_models[{gi}].theta_d_init={td0!r} "
                       f"must be within [80.0, 1200.0] K")
        add_slot(("debye", gi, "theta_d"), td0, 80.0, 1200.0)
    for gi in range(n_e0_groups):
        add_slot(e0_slot_key(gi), 0.0, -15.0, 15.0)

    x0_a = np.asarray(x0, dtype=float)
    lower_a = np.asarray(lower, dtype=float)
    upper_a = np.asarray(upper, dtype=float)
    slot_index = {s: i for i, s in enumerate(slots)}
    n_var = len(slots)


    _ds_n_idp_eff = []
    for di, d in enumerate(datasets):
        kmin_d, kmax_d = float(d["kmin"]), float(d["kmax"])
        rmin_d, rmax_d = float(d["rmin"]), float(d["rmax"])
        if not (np.isfinite(kmin_d) and np.isfinite(kmax_d) and kmin_d < kmax_d):
            raise XAFSConfigError("FIT", f"Dataset {di} has invalid k window: [{kmin_d}, {kmax_d}]")
        if not (np.isfinite(rmin_d) and np.isfinite(rmax_d) and rmin_d < rmax_d):
            raise XAFSConfigError("FIT", f"Dataset {di} has invalid R window: [{rmin_d}, {rmax_d}]")
        kw_d = d["kweight"]
        if isinstance(kw_d, (list, tuple, np.ndarray)) or int(kw_d) < 0:
            raise XAFSConfigError("FIT", f"Dataset {di} kweight={kw_d!r} must be a non-negative integer")
        _kd = np.asarray(d["chi_k"].k, dtype=float)
        _klo = float(max(float(d["kmin"]), _kd.min()))
        _khi = float(min(float(d["kmax"]), _kd.max()))
        if not (_khi > _klo):
            raise XAFSConfigError(
                "FIT", f"Dataset {di} effective k window is empty: requested "
                       f"[{d['kmin']},{d['kmax']}] does not overlap data support")
        _ds_n_idp_eff.append(independent_points(
            _klo, _khi, float(d["rmin"]), float(d["rmax"])))
    _n_idp_total_eff = float(sum(_ds_n_idp_eff))
    if n_var >= _n_idp_total_eff:
        raise XAFSConfigError(
            "FIT", f"Joint fit N_var={n_var} >= N_idp_total="
                   f"{_n_idp_total_eff:.2f}; violates Stern rule, refusing to solve")


    def _slot_value(x, key):
        return float(x[slot_index[key]])

    def resolved_dr(x, key):
        seen = set()
        k = key
        while k in bound_deltar:
            if k in seen:
                raise XAFSConfigError(
                    "FIT", f"share_deltar binding cycle at {k}")
            seen.add(k)
            k = bound_deltar[k]
        return _slot_value(x, (k[0], k[1], "deltar"))

    def resolved_sigma2(x, key):
        seen = set()
        k = key
        while True:
            if k in einstein_of:
                gi = einstein_of[k]
                T = float(datasets[k[0]]["temperature_K"])
                mu = float(einstein_groups[gi]["reduced_mass_amu"])
                return einstein_sigma2(
                    T, _slot_value(x, ("einstein", gi, "theta_e")), mu,
                    _slot_value(x, ("einstein", gi, "sigma2_static")))
            if k in debye_of:
                gi = debye_of[k]
                model = debye_groups[gi]
                T = float(datasets[k[0]]["temperature_K"])
                p_obj = ds_paths[k[0]][k[1]]
                reff = float(p_obj.reff)
                rnorm_b = getattr(
                    getattr(p_obj, "_feffdat", None), "rnorman", None)
                return correlated_debye_sigma2(
                    T, _slot_value(x, ("debye", gi, "theta_d")), reff,
                    float(model["mass_absorber"]),
                    float(model["mass_scatterer"]),
                    k_debye=model.get("k_debye"),
                    sigma2_static=_slot_value(
                        x, ("debye", gi, "sigma2_static")),
                    rnorman_bohr=rnorm_b)
            if k in bound_sigma2:
                if k in seen:
                    raise XAFSConfigError(
                        "FIT", f"share_sigma2 binding cycle at {k}")
                seen.add(k)
                k = bound_sigma2[k]
                continue
            return _slot_value(x, (k[0], k[1], "sigma2"))

    def resolved_n(x, key):
        seen = set()
        k = key
        factor = 1.0
        while k in bound_n:
            if k in seen:
                raise XAFSConfigError("FIT", f"degen_ratio binding cycle at {k}")
            seen.add(k)
            k, ratio = bound_n[k][0], bound_n[k][1]
            factor *= ratio
        slot = (k[0], k[1], "n")
        base = (_slot_value(x, slot) if slot in slot_index
                else crystal_degen[k[0]][k[1]])
        return factor * base

    def apply_params(x):
        for di, paths in enumerate(ds_paths):
            e0 = _slot_value(x, e0_slot_key(e0_group_of_ds[di]))
            s02 = float(datasets[di]["s02"])
            for pi, path in enumerate(paths):
                key = (di, pi)
                path.degen = resolved_n(x, key)
                set_path_parameters(
                    path, s02=s02,
                    delta_r=resolved_dr(x, key),
                    sigma2=resolved_sigma2(x, key),
                    delta_e0=e0, third=None)


    ds_ft_k = [np.asarray(d["chi_k"].k, dtype=float) for d in datasets]
    ds_data_r = [np.asarray(d["ft"].chi_r, dtype=complex) for d in datasets]
    ds_r_grid = [np.asarray(d["ft"].r, dtype=float) for d in datasets]
    ds_mask = []
    ds_scale = []
    for di, d in enumerate(datasets):
        m = (ds_r_grid[di] >= float(d["rmin"])) & \
            (ds_r_grid[di] <= float(d["rmax"]))
        if m.sum() < 8:
            raise XAFSConfigError(
                "FIT", f"Dataset {di} R interval "
                       f"[{d['rmin']},{d['rmax']}] contains only {m.sum()} points")
        s = float(np.sqrt(np.mean(np.abs(ds_data_r[di][m]) ** 2)))
        ds_mask.append(m)
        ds_scale.append(s if np.isfinite(s) and s > 0 else 1.0)

    def model_chi_r(di):
        d = datasets[di]
        model_k = exafs_model_k(ds_paths[di], ds_ft_k[di])
        model_ft = athena.ft_to_r_space(
            ds_ft_k[di], model_k, None,
            float(d["kmin"]), float(d["kmax"]),
            int(d["kweight"]), float(getattr(d["ft"], "dk", 1.0)))
        return (np.interp(ds_r_grid[di], model_ft.r, model_ft.chi_r.real)
                + 1j * np.interp(ds_r_grid[di], model_ft.r,
                                 model_ft.chi_r.imag))

    def residual(x):
        apply_params(x)
        parts = []
        for di in range(n_ds):
            model = model_chi_r(di)
            data = ds_data_r[di]
            m = ds_mask[di]
            s = ds_scale[di]
            parts.append((model.real - data.real)[m] / s)
            parts.append((model.imag - data.imag)[m] / s)
        return np.concatenate(parts)

    solution = least_squares(residual, x0_a, bounds=(lower_a, upper_a))
    opt = optimizer_snapshot(solution)

    dof = max(len(solution.fun) - n_var, 1)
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
    correlation = np.divide(
        covariance, denom, out=np.zeros_like(covariance), where=denom > 0)
    np.fill_diagonal(correlation, 1.0)

    jac_rank = int(np.sum(keep_sv))


    apply_params(solution.x)
    ds_rf = []
    for di in range(n_ds):
        model = model_chi_r(di)
        ds_rf.append(float(r_factor(ds_data_r[di], model, ds_mask[di])))
    scaled_res = residual(solution.x)
    den = 0.0
    for di in range(n_ds):
        m = ds_mask[di]
        den += float(np.sum(np.abs(ds_data_r[di][m]) ** 2)
                     / ds_scale[di] ** 2)
    global_rf = float(np.sum(scaled_res ** 2) / den) if den > 0 else np.inf


    def _slot_err(key):
        idx = slot_index.get(key)
        return None if idx is None else float(errors[idx])

    def resolved_dr_err(key):
        seen = set()
        k = key
        while k in bound_deltar:
            if k in seen:
                raise XAFSConfigError(
                    "FIT", f"share_deltar binding cycle at {k}")
            seen.add(k)
            k = bound_deltar[k]
        return _slot_err((k[0], k[1], "deltar"))

    def resolved_sigma2_err(key):
        seen = set()
        k = key
        while True:
            if k in einstein_of:
                gi = einstein_of[k]
                i_static = slot_index[("einstein", gi, "sigma2_static")]
                i_theta = slot_index[("einstein", gi, "theta_e")]
                T = float(datasets[k[0]]["temperature_K"])
                mu = float(einstein_groups[gi]["reduced_mass_amu"])
                theta = float(solution.x[i_theta])
                xval = theta / (2.0 * T)
                coth = 1.0 / np.tanh(xval)
                csch2 = (1.0 / np.sinh(xval) ** 2
                         if xval < 350.0 else 0.0)
                a = HBAR2_OVER_2KB / mu
                d_theta = -a / theta ** 2 * (coth + xval * csch2)
                var = (errors[i_static] ** 2
                       + (d_theta * errors[i_theta]) ** 2
                       + 2.0 * d_theta * covariance[i_static, i_theta])
                return float(np.sqrt(abs(var)))
            if k in debye_of:
                gi = debye_of[k]
                model = debye_groups[gi]
                i_static = slot_index[("debye", gi, "sigma2_static")]
                i_theta = slot_index[("debye", gi, "theta_d")]
                T = float(datasets[k[0]]["temperature_K"])
                p_obj = ds_paths[k[0]][k[1]]
                reff = float(p_obj.reff)
                rnorm_b = getattr(
                    getattr(p_obj, "_feffdat", None), "rnorman", None)
                m_abs = float(model["mass_absorber"])
                m_sc = float(model["mass_scatterer"])
                kd = model.get("k_debye")
                theta = float(solution.x[i_theta])
                static = float(solution.x[i_static])
                f0 = correlated_debye_sigma2(
                    T, theta, reff, m_abs, m_sc, k_debye=kd,
                    sigma2_static=static, rnorman_bohr=rnorm_b)

                d_s = 1e-4
                f_s = correlated_debye_sigma2(
                    T, theta, reff, m_abs, m_sc, k_debye=kd,
                    sigma2_static=static + d_s, rnorman_bohr=rnorm_b)
                d_static = (f_s - f0) / d_s
                d_t = 0.5
                f_t = correlated_debye_sigma2(
                    T, theta + d_t, reff, m_abs, m_sc, k_debye=kd,
                    sigma2_static=static, rnorman_bohr=rnorm_b)
                d_theta = (f_t - f0) / d_t
                var = (d_static ** 2 * errors[i_static] ** 2
                       + d_theta ** 2 * errors[i_theta] ** 2
                       + 2.0 * d_static * d_theta
                       * covariance[i_static, i_theta])
                return float(np.sqrt(abs(var)))
            if k in bound_sigma2:
                if k in seen:
                    raise XAFSConfigError(
                        "FIT", f"share_sigma2 binding cycle at {k}")
                seen.add(k)
                k = bound_sigma2[k]
                continue
            return _slot_err((k[0], k[1], "sigma2"))

    def resolved_n_err(key):
        seen = set()
        k = key
        factor = 1.0
        while k in bound_n:
            if k in seen:
                raise XAFSConfigError(
                    "FIT", f"degen_ratio binding cycle at {k}")
            seen.add(k)
            src, ratio = bound_n[k]
            k = src
            factor *= ratio
        e = _slot_err((k[0], k[1], "n"))
        return None if e is None else factor * e


    _kind_names = {"deltar": "ΔR", "sigma2": "σ²", "n": "N"}
    parameter_names = []
    for slot in slots:
        if slot[0] == "global":
            parameter_names.append("ΔE0")
        elif slot[0] == "e0grp":
            parameter_names.append(f"ΔE0:{e0_group_order[slot[1]]}")
        elif slot[0] == "einstein":
            parameter_names.append(
                f"einstein{slot[1]}:"
                + ("sigma2_static" if slot[2] == "sigma2_static"
                   else "theta_e"))
        elif slot[0] == "debye":
            parameter_names.append(
                f"debye{slot[1]}:"
                + ("sigma2_static" if slot[2] == "sigma2_static"
                   else "theta_d"))
        else:
            di, pi, kind = slot
            labels = datasets[di].get("path_labels")
            label = (labels[pi] if labels is not None
                     else Path(datasets[di]["datfiles"][pi]).name)
            name = datasets[di].get("name", f"ds{di}")
            parameter_names.append(f"{name}:{label}:{_kind_names[kind]}")

    def variables_for_dataset(di):
        """Count the global variables affecting this dataset (including linked source variables)."""
        keys = set()

        def root_dr(key):
            k, seen = key, set()
            while k in bound_deltar:
                if k in seen:
                    break
                seen.add(k)
                k = bound_deltar[k]
            keys.add((k[0], k[1], "deltar"))

        def root_s2(key):
            k, seen = key, set()
            while k in bound_sigma2:
                if k in seen:
                    break
                seen.add(k)
                k = bound_sigma2[k]
            if k in einstein_of:
                gi = einstein_of[k]
                keys.add(("einstein", gi, "sigma2_static"))
                keys.add(("einstein", gi, "theta_e"))
            elif k in debye_of:
                gi = debye_of[k]
                keys.add(("debye", gi, "sigma2_static"))
                keys.add(("debye", gi, "theta_d"))
            else:
                keys.add((k[0], k[1], "sigma2"))

        def root_n(key):
            k, seen = key, set()
            while k in bound_n:
                if k in seen:
                    break
                seen.add(k)
                k = bound_n[k][0]
            if (k[0], k[1], "n") in slot_index:
                keys.add((k[0], k[1], "n"))

        for pi in range(len(ds_paths[di])):
            root_dr((di, pi))
            root_s2((di, pi))
            root_n((di, pi))
        e0_key = e0_slot_key(e0_group_of_ds[di])
        if e0_key in slot_index:
            keys.add(e0_key)
        return len(keys)

    # ---- B12-1 AIC / BIC ----



    def _aic_bic(rss, n_obs, n_eff, k):
        if n_obs <= 0 or rss <= 0 or n_eff <= 0:
            return None, None
        base = n_eff * np.log(rss / n_obs)
        return float(base + 2.0 * k), float(base + k * np.log(max(n_eff, 1.0)))

    ds_aic, ds_bic = [], []
    for di in range(n_ds):
        model_d = model_chi_r(di)
        m = ds_mask[di]
        rss_d = float(np.sum(np.abs(ds_data_r[di][m] - model_d[m]) ** 2))
        n_d = 2 * int(m.sum())
        k_d = int(variables_for_dataset(di))
        a_d, b_d = _aic_bic(rss_d, n_d, float(_ds_n_idp_eff[di]), k_d)
        ds_aic.append(a_d)
        ds_bic.append(b_d)
    global_aic, global_bic = _aic_bic(
        float(np.sum(scaled_res ** 2)), int(scaled_res.size),
        float(_n_idp_total_eff), int(n_var))


    n_idp_total = 0.0
    fit_results = []
    for di, d in enumerate(datasets):
        paths = ds_paths[di]
        labels = d.get("path_labels")
        model_r = model_chi_r(di)
        model_k = exafs_model_k(paths, ds_ft_k[di])
        fit_paths = []
        for pi, path in enumerate(paths):
            key = (di, pi)
            dr = resolved_dr(solution.x, key)
            dr_err = resolved_dr_err(key)
            s2 = resolved_sigma2(solution.x, key)
            s2_err = resolved_sigma2_err(key)
            n_val = resolved_n(solution.x, key)
            n_err = resolved_n_err(key)
            fit_paths.append(PathFit(
                label=(labels[pi] if labels is not None
                       else Path(d["datfiles"][pi]).name),
                reff=float(path.reff),
                degeneracy=float(n_val),
                delta_r=float(dr),
                delta_r_err=float(dr_err if dr_err is not None else 0.0),
                sigma2=float(s2),
                sigma2_err=(None if s2_err is None else float(s2_err)),
                n_err=(None if n_err is None else float(n_err)),
                sigma2_at_bound=bool(s2 <= 5e-4),
                nleg=int(getattr(path, "nleg", 2)),
                scatterer=path_scatterer_symbol(path)))
        n_idp = _ds_n_idp_eff[di]
        n_idp_total += n_idp
        n_var_di = int(variables_for_dataset(di))
        nidp_sf_di = float(np.sqrt(
            max(len(solution.fun) - n_var, 1) /
            max(float(_n_idp_total_eff) - n_var, 1)))
        fit_results.append(FitResult(
            paths=fit_paths,
            s02=float(d["s02"]),
            delta_e0=float(solution.x[slot_index[e0_slot_key(
                e0_group_of_ds[di])]]),
            delta_e0_err=float(errors[slot_index[e0_slot_key(
                e0_group_of_ds[di])]]),
            r_factor=float(ds_rf[di]),
            n_independent=float(n_idp),
            n_variables=n_var_di,
            kmin=float(d["kmin"]), kmax=float(d["kmax"]),
            rmin=float(d["rmin"]), rmax=float(d["rmax"]),
            parameter_names=list(parameter_names),
            correlation=correlation,
            model_r=np.asarray(ds_r_grid[di], dtype=float),
            model_chi_r=np.asarray(model_r, dtype=complex),
            model_k=np.asarray(model_k, dtype=float),
            model_k_grid=np.asarray(ds_ft_k[di], dtype=float),
            aic=ds_aic[di], bic=ds_bic[di],
            jac_rank=jac_rank, rank_deficient=(jac_rank < n_var),
            nidp_scale_factor=nidp_sf_di,
            optimizer_success=opt["optimizer_success"],
            optimizer_status=opt["optimizer_status"],
            optimizer_message=opt["optimizer_message"],
            optimizer_nfev=opt["optimizer_nfev"]))


    einstein_results = []
    for gi in range(len(einstein_groups)):
        i_static = slot_index[("einstein", gi, "sigma2_static")]
        i_theta = slot_index[("einstein", gi, "theta_e")]
        einstein_results.append({
            "theta_e": float(solution.x[i_theta]),
            "theta_e_err": float(errors[i_theta]),
            "sigma2_static": float(solution.x[i_static]),
            "sigma2_static_err": float(errors[i_static])})


    debye_results = []
    for gi, model in enumerate(debye_groups):
        i_static = slot_index[("debye", gi, "sigma2_static")]
        i_theta = slot_index[("debye", gi, "theta_d")]
        debye_results.append({
            "theta_d": float(solution.x[i_theta]),
            "theta_d_err": float(errors[i_theta]),
            "sigma2_static": float(solution.x[i_static]),
            "sigma2_static_err": float(errors[i_static]),
            "paths": [(int(item[0]), int(item[1]))
                      for item in model["paths"]],
            "mass_absorber": float(model["mass_absorber"]),
            "mass_scatterer": float(model["mass_scatterer"]),
            "k_debye": model.get("k_debye"),
        })

    return {
        "datasets": fit_results,
        "n_independent_total": float(n_idp_total),
        "n_variables_total": int(n_var),
        "global_r_factor": global_rf,
        "einstein_results": einstein_results,
        "debye_results": debye_results,
        "parameter_names": parameter_names,
        "correlation": correlation,
        "aic": global_aic,
        "bic": global_bic,
        "global_aic": global_aic,
        "global_bic": global_bic,
        "e0_groups": [e0_group_order[gi] for gi in range(n_e0_groups)],
        "e0_group_of_dataset": list(e0_group_of_ds),
        "optimizer_success": opt["optimizer_success"],
        "optimizer_status": opt["optimizer_status"],
        "optimizer_message": opt["optimizer_message"],
        "optimizer_nfev": opt["optimizer_nfev"],
    }
