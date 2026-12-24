# -*- coding: utf-8 -*-
"""xafs_lcf.py -- XANES / χ(k) linear combination fitting (LCF) and PCA component analysis
=======================================================================================
Matches Athena's Linear Combination Fitting and PCA workflows to quantify phase
fractions in mechanically mixed multi-phase samples (distinct from single-crystal
multi-site ``--fit-weights``, which solves component weights on one absorber).

Dependencies: ``xafs_core`` and ``athena`` only; does not import fitting or
reporting layers to preserve strict unidirectional layering.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

import athena
import result_qualification
from xafs_core import XAFSConfigError



LCF_MAX_CONDITION_NUMBER = 1.0e4


# ================================================================

# ================================================================

def _as_xy(x, y, label: str):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise XAFSConfigError(
            "LCF", f"{label} x/y lengths differ: {x.shape} vs {y.shape}")
    if x.size < 3:
        raise XAFSConfigError("LCF", f"{label} has only {x.size} points; insufficient for LCF")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise XAFSConfigError("LCF", f"{label} contains non-finite values (NaN/Inf)")
    order = np.argsort(x)
    return x[order], y[order]


def _common_grid(target_x, target_y, standards: dict, xmin: float,
                 xmax: float):
    """Interpolate the target spectrum and all end-members onto their shared overlap grid (using target points inside the intersection)."""
    if not standards:
        raise XAFSConfigError("LCF", "At least one end-member spectrum is required")
    tx, ty = _as_xy(target_x, target_y, "target")
    lo, hi = float(xmin), float(xmax)
    lo = max(lo, float(tx.min()))
    hi = min(hi, float(tx.max()))
    prepared = {}
    for name, (sx, sy) in standards.items():
        sx, sy = _as_xy(sx, sy, f"standard {name!r}")
        lo = max(lo, float(sx.min()))
        hi = min(hi, float(sx.max()))
        prepared[name] = (sx, sy)
    if hi <= lo:
        raise XAFSConfigError(
            "LCF", f"Common energy/wavevector interval is empty: [{lo:.3f}, {hi:.3f}]")
    mask = (tx >= lo) & (tx <= hi)
    if int(mask.sum()) < 5:
        raise XAFSConfigError(
            "LCF", f"Only {int(mask.sum())} target points in common interval [{lo:.3f}, {hi:.3f}]")
    x = tx[mask]
    y = ty[mask]
    names = list(prepared)
    cols = [np.interp(x, prepared[n][0], prepared[n][1]) for n in names]
    return x, y, names, np.column_stack(cols)


def _fit_subset(x, y, S, names, sum_to_one: bool,
                allow_energy_shift: bool):
    """Perform non-negative least squares (optionally summing to 1) on an end-member subset and return weights, errors, and R-factor."""
    from scipy.optimize import minimize

    n, k = S.shape
    if k == 0:
        raise XAFSConfigError("LCF", "End-member subset is empty")

    shifts = np.zeros(k, dtype=float)
    optimizer_success = True
    optimizer_status = 0
    optimizer_message = "closed_form"
    if allow_energy_shift:
        def model(params):
            w = params[:k]
            sh = params[k:]
            shifted = np.column_stack([
                np.interp(x - sh[i], x, S[:, i]) for i in range(k)])
            return shifted @ w, shifted
        x0 = np.r_[np.full(k, 1.0 / k), np.zeros(k)]
        bounds = [(0.0, 1.0)] * k + [(-2.0, 2.0)] * k
        cons = ([{"type": "eq", "fun": lambda p: float(np.sum(p[:k]) - 1.0)}]
                if sum_to_one else [])
        res = minimize(lambda p: float(np.sum((y - model(p)[0]) ** 2)),
                       x0, method="SLSQP", bounds=bounds, constraints=cons)
        optimizer_success = bool(getattr(res, "success", False))
        optimizer_status = getattr(res, "status", None)
        optimizer_message = str(getattr(res, "message", ""))
        w = np.asarray(res.x[:k], dtype=float)
        shifts = np.asarray(res.x[k:], dtype=float)
        y_fit, S_fit = model(res.x)
    else:
        if sum_to_one and k == 1:
            w = np.array([1.0])
        elif sum_to_one:
            def obj(wp):
                w = np.r_[wp, 1.0 - float(np.sum(wp))]
                return float(np.sum((y - S @ w) ** 2))
            x0 = np.full(k - 1, 1.0 / k)
            bounds = [(0.0, 1.0)] * (k - 1)
            cons = [{"type": "ineq",
                     "fun": lambda wp: 1.0 - float(np.sum(wp))}]
            res = minimize(obj, x0, method="SLSQP", bounds=bounds,
                           constraints=cons)
            optimizer_success = bool(getattr(res, "success", False))
            optimizer_status = getattr(res, "status", None)
            optimizer_message = str(getattr(res, "message", ""))
            w = np.r_[np.asarray(res.x, dtype=float),
                      1.0 - float(np.sum(res.x))]
        else:
            def obj(w):
                return float(np.sum((y - S @ w) ** 2))
            res = minimize(obj, np.full(k, 1.0 / k), method="SLSQP",
                           bounds=[(0.0, 1.0)] * k)
            optimizer_success = bool(getattr(res, "success", False))
            optimizer_status = getattr(res, "status", None)
            optimizer_message = str(getattr(res, "message", ""))
            w = np.asarray(res.x, dtype=float)
        y_fit = S @ w
        S_fit = S

    if not (np.all(np.isfinite(np.asarray(w, dtype=float)))
            and np.all(np.isfinite(np.asarray(shifts, dtype=float)))
            and np.all(np.isfinite(np.asarray(y_fit, dtype=float)))):
        optimizer_success = False
        optimizer_status = "nonfinite"
        optimizer_message = ((optimizer_message + "; ")
                             if optimizer_message else "")
        optimizer_message += "optimizer returned non-finite weights/shifts/fit"


    resid = y - y_fit



    n_free_w = (k - 1) if (sum_to_one and k > 1) else k
    n_free = n_free_w + (k if allow_energy_shift else 0)
    sufficient_dof = bool(n > n_free)
    dof = max(n - n_free, 1)
    sigma2 = float(np.sum(resid ** 2) / dof)
    if sum_to_one and k > 1:
        Jp = S_fit[:, :-1] - S_fit[:, -1:]
        design, n_design_free = Jp, k - 1
    else:
        design, n_design_free = S_fit, k



    full_rank = bool(
        int(np.linalg.matrix_rank(S_fit)) >= k
        and int(np.linalg.matrix_rank(design)) >= n_design_free)
    endmembers_full_rank = full_rank


    singular = np.linalg.svd(S_fit, compute_uv=False)
    if singular.size < n_design_free or singular[-1] <= 0.0:
        matrix_condition = float("inf")
    else:
        matrix_condition = float(singular[0] / singular[-1])

    shift_err = np.zeros(k, dtype=float)
    active_shifts: list[int] = []
    J_aug = design
    if allow_energy_shift:


        dx_med = float(np.median(np.abs(np.diff(x)))) if n > 1 else 0.2
        h_shift = max(0.05, min(0.25, 0.25 * dx_med))
        shift_cols = []
        for i in range(k):
            if abs(float(w[i])) <= 1e-6:
                continue
            sp = np.interp(x - (shifts[i] + h_shift), x, S[:, i])
            sm = np.interp(x - (shifts[i] - h_shift), x, S[:, i])
            col = float(w[i]) * (sp - sm) / (2.0 * h_shift)
            shift_cols.append(col)
            active_shifts.append(i)
        if shift_cols:
            J_sh = np.column_stack(shift_cols)
            J_aug = np.column_stack([design, J_sh])
            n_aug_free = J_aug.shape[1]

            col_norms = np.linalg.norm(J_aug, axis=0)
            if np.any(col_norms <= 1e-12) or not np.all(np.isfinite(col_norms)):
                full_rank = False
                matrix_condition = float("inf")
            else:
                J_norm = J_aug / col_norms
                if int(np.linalg.matrix_rank(J_norm)) < n_aug_free:
                    full_rank = False
                s_aug = np.linalg.svd(J_norm, compute_uv=False)
                if s_aug.size < n_aug_free or s_aug[-1] <= 0.0:
                    matrix_condition = float("inf")
                else:
                    aug_cond = float(s_aug[0] / s_aug[-1])
                    matrix_condition = max(matrix_condition, aug_cond)

    well_conditioned = bool(
        np.isfinite(matrix_condition)
        and matrix_condition <= LCF_MAX_CONDITION_NUMBER)
    identifiable = bool(full_rank and well_conditioned and sufficient_dof)
    if not optimizer_success or not identifiable:
        w_err = np.full(k, np.inf)
        if allow_energy_shift:
            shift_err = np.full(k, np.inf)
    elif allow_energy_shift and active_shifts:
        cov_aug = sigma2 * np.linalg.pinv(J_aug.T @ J_aug)
        cov_w = cov_aug[:n_design_free, :n_design_free]
        if sum_to_one and k > 1:
            A = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
            cov = A @ cov_w @ A.T
            w_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        else:
            w_err = np.sqrt(np.maximum(np.diag(cov_w), 0.0))
        sh_var = np.maximum(np.diag(cov_aug[n_design_free:, n_design_free:]), 0.0)
        for pos, idx in enumerate(active_shifts):
            shift_err[idx] = float(np.sqrt(sh_var[pos]))
    elif sum_to_one and k > 1:
        cov_p = sigma2 * np.linalg.pinv(Jp.T @ Jp)
        A = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
        cov = A @ cov_p @ A.T
        w_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    else:
        cov = sigma2 * np.linalg.pinv(S_fit.T @ S_fit)
        w_err = np.sqrt(np.maximum(np.diag(cov), 0.0))

    denom = float(np.sum(y ** 2))
    r_factor = float(np.sum(resid ** 2) / denom) if denom > 0 else np.inf
    if not optimizer_success:
        lcf_status = "optimizer_failed"
        reject_reason = ("LCF optimization did not converge: "
                         + (optimizer_message or f"status={optimizer_status}"))
    elif not endmembers_full_rank:
        lcf_status = "not_identifiable"
        reject_reason = "End members are linearly dependent/identical; weights are unidentifiable"
    elif not sufficient_dof:
        lcf_status = "underdetermined"
        reject_reason = (f"Number of fitted points n={n} is not greater than free parameters {n_free}; "
                         "insufficient residual degrees of freedom; weights are unidentifiable")
    elif not full_rank:
        lcf_status = "not_identifiable"
        reject_reason = "End-member energy-shift Jacobian is rank-deficient (for example flat/constant end members); weights and shifts cannot be identified together"
    elif not well_conditioned:
        lcf_status = "not_identifiable"
        reject_reason = (f"End-member design-matrix condition number {matrix_condition:.3g} > "
                         f"{LCF_MAX_CONDITION_NUMBER:.0f}; weights are numerically unidentifiable")
    else:
        lcf_status = "ok"
        reject_reason = ""
    return {
        "names": list(names),
        "weights": {n: float(v) for n, v in zip(names, w)},
        "weight_err": {n: float(v) for n, v in zip(names, w_err)},
        "weight_vector": w,
        "r_factor": r_factor,
        "x": np.asarray(x, dtype=float),
        "y": np.asarray(y, dtype=float),
        "y_fit": np.asarray(y_fit, dtype=float),
        "shift": {n: float(v) for n, v in zip(names, shifts)},
        "shift_err": {n: float(v) for n, v in zip(names, shift_err)},
        "significant": bool(
            optimizer_success and identifiable
            and all(w[i] > 2.0 * w_err[i] for i in range(k))),
        "identifiable": bool(identifiable),
        "full_rank": bool(full_rank),
        "well_conditioned": bool(well_conditioned),
        "sufficient_dof": bool(sufficient_dof),
        "n_free": int(n_free),
        "matrix_condition": matrix_condition,
        "optimizer_success": bool(optimizer_success),
        "optimizer_status": optimizer_status,
        "optimizer_message": optimizer_message,
        "status": lcf_status,
        "reliable": bool(optimizer_success and identifiable),
        "reject_reason": reject_reason,
        "n_points": int(n),
    }


# ================================================================

# ================================================================

def _check_global_alignment(target_x, target_y, standards: dict,
                            xmin: float, xmax: float,
                            sum_to_one: bool, base_rf: float) -> dict | None:
    """Detect whether a global energy-axis offset exists between end-member standards and the target spectrum (e.g., an unapplied Athena ``eshift``)."""
    if base_rf < 0.01 or not standards:
        return None
    shifts = (-3.0, -2.5, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 2.5, 3.0)
    best_rf = float(base_rf)
    best_shift = 0.0
    for d in shifts:
        shifted = {
            k: (np.asarray(v[0], dtype=float) + d, np.asarray(v[1], dtype=float))
            for k, v in standards.items()
        }
        try:
            x, y, names, S = _common_grid(target_x, target_y, shifted, xmin, xmax)
            if len(names) <= 3:
                cand = _fit_subset(x, y, S, names, sum_to_one, False)
            else:

                cand = _fit_subset(x, y, S[:, :min(3, S.shape[1])], names[:min(3, len(names))], sum_to_one, False)
            rf_d = float(cand["r_factor"])
            if np.isfinite(rf_d) and rf_d < best_rf:
                best_rf = rf_d
                best_shift = float(d)
        except Exception:  # noqa: BLE001
            continue
    if abs(best_shift) >= 0.8 and best_rf <= 0.5 * base_rf:
        return {
            "recommended_shift_eV": best_shift,
            "base_r_factor": float(base_rf),
            "shifted_r_factor": best_rf,
            "warning": (
                f"Shifting standards globally by {best_shift:+.1f} eV changes LCF R-factor from {base_rf:.4f} "
                f"to {best_rf:.4f}; verify energy-zero alignment between standards and sample (for example Athena eshift)"
            ),
        }
    return None


def run_lcf(target_x, target_y, standards: dict, xmin: float, xmax: float,
            sum_to_one: bool = True, allow_energy_shift: bool = False) -> dict:
    """Run linear combination fitting (LCF).

        Args:
            target_x/target_y: Target spectrum (relative energy in eV for XANES; k in Å⁻¹ for EXAFS).
            standards: ``{name: (x, y)}`` end-member reference spectra.
            xmin/xmax: Fitting interval bounds.
            sum_to_one: Constrain weights to be non-negative and sum to 1 (default).
            allow_energy_shift: Allow each end-member to shift within ±2 eV (default False).

        Returns:
            Dict containing ``best`` and ``combinations`` (2-/3-component subsets when >3 standards exist),
            plus top-level ``weights``, ``weight_err``, and ``r_factor`` for reporting.

    """
    x, y, names, S = _common_grid(target_x, target_y, standards,
                                  xmin, xmax)
    k_total = len(names)
    combinations = []
    if k_total <= 3:
        best = _fit_subset(x, y, S, names, sum_to_one,
                           allow_energy_shift)
        combinations = [best]
    else:
        for size in (2, 3):
            if size > k_total:
                continue
            for idx in itertools.combinations(range(k_total), size):
                sub_names = [names[i] for i in idx]
                sub_S = S[:, list(idx)]
                fit = _fit_subset(x, y, sub_S, sub_names, sum_to_one,
                                  allow_energy_shift)
                combinations.append(fit)
        if not combinations:
            raise XAFSConfigError("LCF", "No 2/3-component combination is available to fit")

        combinations.sort(key=lambda f: (
            not f.get("optimizer_success", True),
            not f.get("identifiable", True),
            not f.get("significant", False),
            f["r_factor"]))
        best = combinations[0]

    align_info = None
    if not allow_energy_shift:
        if len(best["names"]) == len(names):
            align_stds = standards
        else:
            align_stds = {n: standards[n] for n in best["names"]}
        align_info = _check_global_alignment(
            target_x, target_y, align_stds, xmin, xmax, sum_to_one, float(best["r_factor"]))

    out = {
        "best": best,
        "combinations": combinations,
        "weights": best["weights"],
        "weight_err": best["weight_err"],
        "weight_vector": best["weight_vector"],
        "r_factor": best["r_factor"],
        "x": best["x"],
        "y": best["y"],
        "y_fit": best["y_fit"],
        "names": best["names"],
        "identifiable": best["identifiable"],
        "full_rank": best.get("full_rank"),
        "well_conditioned": best.get("well_conditioned"),
        "matrix_condition": best.get("matrix_condition"),
        "optimizer_success": best["optimizer_success"],
        "optimizer_status": best["optimizer_status"],
        "optimizer_message": best["optimizer_message"],
        "status": best["status"],
        "reliable": best["reliable"],
        "reject_reason": best["reject_reason"],
        "sum_to_one": bool(sum_to_one),
        "allow_energy_shift": bool(allow_energy_shift),
        "x_range": (float(best["x"][0]), float(best["x"][-1])),
    }
    if align_info is not None:
        out["alignment_check"] = align_info
        out["alignment_warning"] = align_info["warning"]
    return out


# ================================================================

# ================================================================

def run_pca(spectra: list, xmin: float, xmax: float) -> dict:
    """Perform uncentered Malinowski factor-analysis SVD on a set of spectra and report explained variance, Malinowski IND, and reconstruction metrics.

        ``spectra``: ``[(name, x, y), ...]``. All spectra are interpolated onto the
        common grid of the first spectrum; SVD is performed directly on the uncentered
        spectral matrix ``Y`` (Malinowski, *Anal. Chem.* 1977, 49, 612; Wasserman et al.,
        *J. Synchrotron Rad.* 1999, 6, 284) so closure-constrained mixtures of ``K``
        chemical end-members span a ``K``-dimensional subspace rather than collapsing
        to ``K - 1`` with a spurious zero eigenvalue.

    """
    if len(spectra) < 2:
        raise XAFSConfigError("PCA", "At least two spectra are required")
    xs = []
    prepared = []
    for name, sx, sy in spectra:
        sx, sy = _as_xy(sx, sy, f"spectrum {name!r}")
        xs.append(sx)
        prepared.append((str(name), sx, sy))
    lo = max(float(xmin), max(float(sx.min()) for sx in xs))
    hi = min(float(xmax), min(float(sx.max()) for sx in xs))
    if hi <= lo:
        raise XAFSConfigError(
            "PCA", f"Common interval is empty: [{lo:.3f}, {hi:.3f}]")
    grid = prepared[0][1]
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 5:
        raise XAFSConfigError("PCA", "Common grid has fewer than 5 points")
    Y = np.column_stack([np.interp(grid, sx, sy)
                         for _, sx, sy in prepared])
    mean = Y.mean(axis=1, keepdims=True)
    U, s_raw, Vt = np.linalg.svd(Y, full_matrices=False)
    n_energy, n_samples = Y.shape
    sv_tol = (float(s_raw[0]) * max(n_energy, n_samples)
              * np.finfo(float).eps if s_raw.size else 0.0)
    s = np.where(s_raw > sv_tol, s_raw, 0.0)
    evals = s ** 2
    total = float(np.sum(evals))
    evr = (evals / total) if total > 0 else np.zeros_like(evals)
    cumulative = np.cumsum(evr)

    # Malinowski factor indicator function (k = 1 .. min(n_samples, n_energy) - 1 retained factors):
    #   RE(k)  = sqrt(Σ_{i>=k} λ_i / (n_energy * (n_samples - k)))
    #   IND(k) = RE(k) / (n_samples - k)^2
    max_k = min(n_samples, n_energy)
    ind = []
    for k_keep in range(1, max_k):
        rem = float(np.sum(evals[k_keep:]))
        c_rem = n_samples - k_keep
        re_k = float(np.sqrt(rem / max(n_energy * c_rem, 1)))
        ind.append(float(re_k / (c_rem ** 2)))

    if ind and n_samples >= 3:
        n_ind = int(np.argmin(ind)) + 1
    else:
        n_ind = int(np.searchsorted(cumulative, 0.999) + 1)
        n_ind = max(1, min(n_ind, len(s)))

    if n_samples >= 3 and ind:
        n_comp = n_ind
    else:
        n_comp = int(np.searchsorted(cumulative, 0.999) + 1)
    n_comp = max(1, min(n_comp, len(s)))

    k = n_comp
    recon = U[:, :k] @ (U[:, :k].T @ Y)
    spoils = {}
    for i, (name, _, _) in enumerate(prepared):
        denom = float(np.sum(Y[:, i] ** 2))
        spoils[name] = (float(np.sqrt(np.sum((Y[:, i] - recon[:, i]) ** 2)
                                     / denom)) if denom > 0 else float("nan"))

    return {
        "x": grid,
        "singular_values": s.tolist(),
        "eigenvalues": evals.tolist(),
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance": cumulative.tolist(),
        "n_components": n_comp,
        "ind": ind,
        "n_components_ind": n_ind,
        "spoils": spoils,
        "mean": mean[:, 0].tolist(),
        "centered": False,
        "components": U.tolist(),
        "scores": (U * s).tolist(),
        "loadings": Vt.tolist(),
        "n_samples": n_samples,
        "n_energy": n_energy,
    }


def _grid_on_pca(pca: dict, x, y):
    """Interpolate a candidate spectrum onto the PCA grid (subtracting mean only for legacy centered PCA dicts)."""
    grid = np.asarray(pca["x"], dtype=float)
    x, y = _as_xy(x, y, "target_transform candidate")
    yg = np.interp(grid, x, y)
    if pca.get("centered", False) and "mean" in pca:
        return yg - np.asarray(pca["mean"], dtype=float)
    return yg


def target_transform(pca: dict, candidates, n_components: int | None = None,
                     spoil_good: float = 3.0,
                     spoil_poor: float = 6.0) -> dict:
    """B10-2: Malinowski Target Transformation (SPOIL criterion, Malinowski, *Anal. Chim. Acta* 1978, 103, 339).

        Projects a candidate spectrum ``c`` onto the top ``k`` abstract factors ``U_k``
        with transformation vector ``b = Y_k^+ c`` (``||b||₂ = ||Σ_k⁻¹ U_kᵀ c||₂``)::

            p   = U_kᵀ c,   r = U_k p
            AET = sqrt(Σ(c - r)² / (n_energy - k))
            RE  = sqrt(Σ_{i>=k} λ_i / (n_energy * (n_samples - k)))
            REP = RE * ||Σ_k⁻¹ p||₂
            RET = sqrt(max(AET² - REP², 0))
            SPOIL = RET / REP

        Lower SPOIL indicates stronger agreement with a true chemical end-member:
        ``<= spoil_good`` (3.0) good, ``<= spoil_poor`` (6.0) fair, ``<= 2*spoil_poor``
        poor, else unacceptable. Sets ``SPOIL = inf`` and flags ``degenerate`` when
        the candidate has zero projection onto ``U_k``.

    """
    grid = np.asarray(pca["x"], dtype=float)
    U = np.asarray(pca["components"], dtype=float)
    n = int(grid.size)
    c_cols = int(pca.get("n_samples") or U.shape[1])
    evals = np.asarray(pca.get("eigenvalues") or [], dtype=float)
    if "singular_values" in pca and pca["singular_values"] is not None:
        s_all = np.asarray(pca["singular_values"], dtype=float)
    elif evals.size:
        s_all = np.sqrt(np.maximum(evals, 0.0))
    else:
        s_all = np.ones(U.shape[1], dtype=float)

    k = int(n_components or pca.get("n_components") or 1)
    k = max(1, min(k, U.shape[1]))
    Uk = U[:, :k]
    sk = s_all[:k]
    rem_evals = float(np.sum(evals[k:])) if (evals.size > k and k < c_cols) else 0.0
    re_k = (float(np.sqrt(rem_evals / max(n * (c_cols - k), 1)))
            if (evals.size > k and k < c_cols) else 0.0)

    out = {}
    for item in candidates:
        if isinstance(item, dict):
            name = str(item.get("name", f"cand{len(out)}"))
            x, y = item["x"], item["y"]
        else:
            name, x, y = item
        c = _grid_on_pca(pca, x, y)
        p = Uk.T @ c
        r = Uk @ p
        dof = max(n - k, 1)
        aet = float(np.sqrt(np.sum((c - r) ** 2) / dof))
        r_rms = float(np.sqrt(np.sum(r ** 2) / max(n, 1)))
        c_rms = float(np.sqrt(np.sum(c ** 2) / max(n, 1)))
        valid_s = sk > 1e-14
        degenerate = bool(r_rms <= 1e-14 * max(c_rms, 1.0) or not np.any(valid_s))
        if degenerate:
            rep = 0.0
            ret = aet
            spoil = float("inf")
        else:
            b_norm = float(np.linalg.norm(p[valid_s] / sk[valid_s]))
            rep = float(re_k * b_norm)
            if rep <= 1e-15:
                ret = aet
                spoil = (0.0 if aet <= 1e-10 * max(c_rms, 1.0)
                         else float("inf"))
            else:
                ret = float(np.sqrt(max(aet ** 2 - rep ** 2, 0.0)))
                spoil = ret / rep
        if degenerate:
            rating = "unacceptable"
        elif spoil <= float(spoil_good):
            rating = "good"
        elif spoil <= float(spoil_poor):
            rating = "fair"
        elif spoil <= 2.0 * float(spoil_poor):
            rating = "poor"
        else:
            rating = "unacceptable"
        out[name] = {"spoils": spoil, "aet": aet, "ret": ret, "rep": rep,
                     "rating": rating, "degenerate": bool(degenerate),
                     "n_components": k}
    return out


def mcr_als(spectra: list, n_components: int, max_iter: int = 200,
            tol: float = 1e-6, nonneg: bool = True, closure: bool = False,
            seed: int = 0) -> dict:
    """B10-2: Blind spectral unmixing of operando/in-situ spectral series via MCR-ALS.

        Models ``Y ≈ S·C`` (Y: ``n_energy × n_samples``; S: ``n_energy × k`` component
        spectra; C: ``k × n_samples`` concentrations). Initialized deterministically
        by PCA/SVD and refined via alternating non-negative least squares::

            C <- argmin_{C ≥ 0} ||Y - S C||
            S <- argmin_{S ≥ 0} ||Y - S C||

        When ``closure=True``, normalizes each sample's concentrations to sum to 1
        each iteration. Returns ``concentrations``, ``components``, ``r_factor``,
        iteration count, and convergence flag. ``seed`` is reserved for API
        compatibility only (SVD initialization is deterministic).

    """
    if len(spectra) < 2:
        raise XAFSConfigError("MCR", "At least two spectra are required")
    if int(n_components) < 1:
        raise XAFSConfigError("MCR", f"n_components={n_components} must be >= 1")
    xs = []
    prepared = []
    for name, sx, sy in spectra:
        sx, sy = _as_xy(sx, sy, f"spectrum {name!r}")
        xs.append(sx)
        prepared.append((str(name), sx, sy))
    lo = max(float(sx.min()) for sx in xs)
    hi = min(float(sx.max()) for sx in xs)
    if hi <= lo:
        raise XAFSConfigError("MCR", f"Common interval is empty: [{lo:.3f}, {hi:.3f}]")
    grid = prepared[0][1]
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 5:
        raise XAFSConfigError("MCR", "Common grid has fewer than 5 points")
    Y = np.column_stack([np.interp(grid, sx, sy)
                         for _, sx, sy in prepared])
    n_energy, n_samples = Y.shape
    k = max(1, min(int(n_components), n_energy, n_samples))

    def _nnls_like(A, B):
        """Solve ``min ||A·X - B||`` column by column using exact NNLS when ``nonneg=True``."""
        if nonneg:
            from scipy.optimize import nnls
            X = np.column_stack([nnls(A, B[:, j])[0]
                                 for j in range(B.shape[1])])
            return X
        X, *_ = np.linalg.lstsq(A, B, rcond=None)
        return X


    if nonneg:


        purity = Y.std(axis=1) / (Y.mean(axis=1) + 1e-12)
        chosen: list[int] = []
        for _ in range(k):
            if chosen:
                dist = np.min(np.abs(np.arange(n_energy)[:, None]
                                     - np.asarray(chosen)[None, :]), axis=1)
                score = purity * dist / max(n_energy - 1, 1)
            else:
                score = purity
            idx = int(np.argmax(score))
            if idx in chosen:
                idx = int(np.argmax(np.where(np.isin(np.arange(n_energy),
                                                     chosen), -np.inf, purity)))
            chosen.append(idx)
        C = np.maximum(Y[chosen, :].copy(), 0.0)
        S = np.maximum(_nnls_like(C.T, Y.T).T, 0.0)
    else:
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        S = U[:, :k] * np.sqrt(np.maximum(s[:k], 0.0))[None, :]
        C = (np.sqrt(np.maximum(s[:k], 0.0))[:, None] * Vt[:k, :])

    converged = False
    iterations = 0
    prev_r = None
    for it in range(1, int(max_iter) + 1):
        iterations = it
        C = _nnls_like(S, Y)
        if closure:
            denom = np.sum(C, axis=0, keepdims=True)
            C = np.divide(C, denom, out=np.zeros_like(C), where=denom > 1e-14)
        S = _nnls_like(C.T, Y.T).T
        recon = S @ C
        rss = float(np.sum((Y - recon) ** 2))
        denom_y = float(np.sum(Y ** 2)) or 1.0
        rf = float(np.sqrt(rss / denom_y))
        if prev_r is not None and abs(prev_r - rf) <= float(tol):
            converged = True
            break
        prev_r = rf

    recon = S @ C
    rss = float(np.sum((Y - recon) ** 2))
    denom_y = float(np.sum(Y ** 2)) or 1.0


    scale = np.maximum(np.max(S, axis=0), 1e-14)
    S_out = S / scale[None, :]
    C_out = C * scale[:, None]
    return {
        "x": grid,
        "concentrations": C_out,
        "components": S_out,
        "component_scale": scale,
        "names": [name for name, _, _ in prepared],
        "r_factor": float(np.sqrt(rss / denom_y)),
        "iterations": int(iterations),
        "converged": bool(converged),
        "n_components": int(k),
    }


# ================================================================

# ================================================================

def _scan_xy(scan, mode: str, energy_scale: str = "relative_e0"):
    if mode == "xanes":
        if energy_scale not in ("relative_e0", "absolute"):
            raise XAFSConfigError(
                "LCF", f"Unknown energy_scale={energy_scale!r} (relative_e0 / absolute)")
        if not hasattr(scan, "energy") or not hasattr(scan, "e0"):
            raise XAFSConfigError("LCF", "XANES mode requires NormalizedScan")
        e_arr = np.asarray(scan.energy, dtype=float)
        x = e_arr if energy_scale == "absolute" else (e_arr - float(scan.e0))
        y = (np.asarray(scan.flattened, dtype=float)
             if getattr(scan, "flattened", None) is not None
             else np.asarray(scan.mu_norm, dtype=float))
        return x, y
    if mode == "exafs":
        if not hasattr(scan, "k") or not hasattr(scan, "chi"):
            raise XAFSConfigError("LCF", "EXAFS mode requires ChiK")
        return (np.asarray(scan.k, dtype=float),
                np.asarray(scan.chi, dtype=float))
    raise XAFSConfigError("LCF", f"Unknown LCF mode {mode!r} (xanes / exafs)")


def lcf_from_scans(target, standards: dict, mode: str = "xanes",
                   xmin: float | None = None, xmax: float | None = None,
                   sum_to_one: bool = True,
                   allow_energy_shift: bool = False,
                   energy_scale: str = "relative_e0") -> dict:
    """Run LCF directly on ``NormalizedScan`` (XANES) or ``ChiK`` (EXAFS) objects.

        ``energy_scale="absolute"`` preserves chemical-state edge shifts on a shared
        absolute photon-energy axis; ``"relative_e0"`` subtracts each scan's own
        ``e0`` (default for backward compatibility).

    """
    tx, ty = _scan_xy(target, mode, energy_scale=energy_scale)
    std_xy = {name: _scan_xy(scan, mode, energy_scale=energy_scale)
              for name, scan in standards.items()}
    if xmin is None:
        xmin = ((float(target.e0) - 20.0) if (mode == "xanes" and energy_scale == "absolute")
                else (-20.0 if mode == "xanes" else 3.0))
    if xmax is None:
        xmax = ((float(target.e0) + 60.0) if (mode == "xanes" and energy_scale == "absolute")
                else (60.0 if mode == "xanes" else 12.0))
    out = run_lcf(tx, ty, std_xy, float(xmin), float(xmax),
                  sum_to_one=sum_to_one,
                  allow_energy_shift=allow_energy_shift)
    out["energy_scale"] = energy_scale
    return out


def lcf_summary(result: dict) -> dict:
    """Compress a ``run_lcf`` result into a compact summary suitable for reports/JSON without full spectral arrays."""
    best = result.get("best") or {}
    optimizer_success = result.get(
        "optimizer_success", best.get("optimizer_success"))
    identifiable = result.get("identifiable", best.get("identifiable"))
    status = str(result.get("status") or best.get("status") or "")
    if status == "ok" and optimizer_success is not True:
        status = "optimizer_failed"
    elif status == "ok" and identifiable is not True:
        status = "not_identifiable"
    if not status:
        status = ("optimizer_failed" if optimizer_success is not True else
                  "not_identifiable" if identifiable is not True else "ok")
    reliable = bool(status == "ok" and optimizer_success is True
                    and identifiable is True)
    out = {
        "weights": best.get("weights"),
        "weight_err": best.get("weight_err"),
        "r_factor": best.get("r_factor"),
        "components": best.get("names"),
        "n_components": len(best.get("names") or []),
        "identifiable": best.get("identifiable"),
        "full_rank": best.get("full_rank"),
        "well_conditioned": best.get("well_conditioned"),
        "sufficient_dof": best.get("sufficient_dof"),
        "n_free": best.get("n_free"),
        "matrix_condition": (
            float(best["matrix_condition"])
            if best.get("matrix_condition") is not None
            and math.isfinite(float(best["matrix_condition"])) else None),
        "optimizer_success": bool(optimizer_success),
        "status": status,
        "reliable": reliable,
        "diagnostic_only": not reliable,
        "reject_reason": str(result.get("reject_reason")
                            or best.get("reject_reason") or ""),
        "energy_scale": result.get("energy_scale"),
        "x_range": result.get("x_range"),
        "sum_to_one": result.get("sum_to_one"),
        "combinations": [
            {"components": c.get("names"),
             "weights": c.get("weights"),
             "weight_err": c.get("weight_err"),
             "r_factor": c.get("r_factor"),
             "significant": c.get("significant"),
             "identifiable": c.get("identifiable"),
             "full_rank": c.get("full_rank"),
             "well_conditioned": c.get("well_conditioned"),
             "matrix_condition": c.get("matrix_condition"),
             "optimizer_success": c.get("optimizer_success"),
             "status": c.get("status"),
             "reject_reason": c.get("reject_reason", "")}
            for c in (result.get("combinations") or [])
        ],
    }
    if result.get("alignment_check") is not None:
        out["alignment_check"] = result["alignment_check"]
        out["alignment_warning"] = result.get("alignment_warning")
    return out


# ================================================================

# ================================================================

if __name__ == "__main__":

    rng = np.random.default_rng(0)
    x = np.linspace(-20, 60, 401)
    s1 = 1.0 / (1.0 + np.exp(-(x + 5) / 2.0))
    s2 = 1.0 / (1.0 + np.exp(-(x - 5) / 2.0))
    s3 = np.exp(-((x - 15) / 8.0) ** 2)
    y = 0.35 * s1 + 0.65 * s2 + rng.normal(0, 1e-3, x.size)
    res = run_lcf(x, y, {"a": (x, s1), "b": (x, s2), "c": (x, s3)},
                  -20, 60)
    print("LCF weights:", res["weights"], "Rf=", res["r_factor"])
    pca = run_pca([("m1", x, 0.2 * s1 + 0.8 * s2),
                   ("m2", x, 0.5 * s1 + 0.5 * s2),
                   ("m3", x, 0.8 * s1 + 0.2 * s2),
                   ("m4", x, 0.5 * s1 + 0.5 * s3),
                   ("m5", x, 0.5 * s2 + 0.5 * s3),
                   ("m6", x, 0.3 * s1 + 0.3 * s2 + 0.4 * s3)], -20, 60)
    print("PCA n_comp:", pca["n_components"],
          "cum3:", float(np.sum(pca["explained_variance_ratio"][:3])))
