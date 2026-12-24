# -*- coding: utf-8 -*-
"""artemis_stats.py -- #3 Parameter assignment and theoretical spectrum, #4 statistics/F-test, and #4b fine-structure inversion (pure extraction from artemis.py).

Pure structural split: code blocks match the original artemis.py verbatim with no logic changes.
"""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

import athena
from xafs_core import (FitResult, PathFit, XAFSConfigError, XAFSDataError)

from artemis_feff import ATOMIC_NUMBER, BVS_R0  # noqa: E402,F401


# ================================================================

# ================================================================



C3_LIMIT = 0.01




C4_LIMIT = 2e-4


def _finite_nonempty(value) -> bool:
    if value is None:
        return False
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(arr.size > 0 and np.all(np.isfinite(arr)))


def optimizer_snapshot(solution) -> dict:
    """Record solver convergence and reject non-finite solver outputs."""
    x_ok = _finite_nonempty(getattr(solution, "x", None))
    fun_ok = _finite_nonempty(getattr(solution, "fun", None))
    jac_ok = _finite_nonempty(getattr(solution, "jac", None))
    cost_raw = getattr(solution, "cost", None)
    try:
        cost_ok = bool(cost_raw is not None and np.isfinite(float(cost_raw)))
    except (TypeError, ValueError):
        cost_ok = False
    finite = bool(x_ok and fun_ok and jac_ok and cost_ok)
    success = bool(getattr(solution, "success", False) is True and finite)
    status = getattr(solution, "status", None)
    message = str(getattr(solution, "message", "") or "")
    if not finite:
        extra = "optimizer returned non-finite x/fun/jac/cost"
        message = (message + "; " + extra) if message else extra
    nfev = getattr(solution, "nfev", None)
    return {
        "optimizer_success": success,
        "optimizer_status": status,
        "optimizer_message": message,
        "optimizer_nfev": (None if nfev is None else int(nfev)),
    }


def fit_result_numeric_ok(fit) -> bool:
    """Every scalar/path value used by a quantitative gate must be finite."""
    if fit is None:
        return False
    for name in ("r_factor", "delta_e0", "delta_e0_err",
                 "n_independent", "n_variables", "s02"):
        value = getattr(fit, name, None)
        if value is None:
            return False
        try:
            if not np.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    for p in (getattr(fit, "paths", None) or []):
        for name in ("reff", "delta_r", "degeneracy", "sigma2"):
            value = getattr(p, name, None)
            if value is None:
                return False
            try:
                if not np.isfinite(float(value)):
                    return False
            except (TypeError, ValueError):
                return False
        for name in ("n_err", "delta_r_err", "sigma2_err",
                     "c3", "c3_err", "c4", "c4_err"):
            value = getattr(p, name, None)
            if value is not None:
                try:
                    if not np.isfinite(float(value)):
                        return False
                except (TypeError, ValueError):
                    return False
    for w in (getattr(fit, "mixture_weights", None) or []):
        try:
            if not (np.isfinite(float(w["weight"]))
                    and np.isfinite(float(w["weight_err"]))):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def set_path_parameters(path, s02=None, delta_r=None, sigma2=None,
                        delta_e0=None, third=None, fourth=None):
    """Write fitting parameters into path.params and recompute χ(k).

    Implementation note:
        larch's ``__path_params`` reads from ``self.params[parname]``, which decouples from ``self.deltar``/``self.sigma2`` after creation. Updates must therefore go through ``pathpar_name -> params[...].value -> _calc_chi()`` rather than mutating attributes or calling ``calc_chi_from_params()``.

    Args:
        third: Third cumulant C₃ (Å³), entering the phase as (4/3)·C₃·k³ for skewed distributions.
        fourth: Fourth cumulant C₄ (Å⁴), entering the amplitude as exp(+(2/3)·C₄·k⁴) for non-Gaussian broadening.
    """
    mapping = {"s02": s02, "deltar": delta_r, "sigma2": sigma2,
               "e0": delta_e0, "third": third, "fourth": fourth}
    for name, value in mapping.items():
        if value is None:
            continue
        key = path.pathpar_name(name)
        if key in path.params:
            path.params[key].value = float(value)
    path._calc_chi()


def exafs_model_k(paths, k) -> np.ndarray:
    """[Implements: EQ-02]
    Sum scattering paths to compute the theoretical EXAFS signal χ(k).

    Equation (standard EXAFS formula):
        χ(k) = Σ_j S₀² · N_j / (k · R_j²) · F_j(k) · exp(-2R_j / λ(k)) · exp(-2σ_j² k²) · sin(2kR_j + φ_j(k))

    where F_j, φ_j, and λ come from FEFF and R_j = Reff_j + ΔR_j.
    """
    k = np.asarray(k)
    total = np.zeros_like(k)
    for path in paths:
        total += np.interp(k, np.asarray(path.k), np.asarray(path.chi))
    return total


# ================================================================

# ================================================================

def independent_points(kmin: float, kmax: float, rmin: float, rmax: float) -> float:
    """[Implements: EQ-04]
    Compute the number of independent data points (Nyquist/Stern criterion).

    Equation:
        N_idp = 2 · Δk · ΔR / π

    Note:
        Do NOT add +2. That conservative textbook endpoint correction inflates degrees of freedom and permits overfitting; larch, Artemis, and IFEFFIT all use 2·Δk·ΔR/π without +2.
    """
    return float(2.0 * (kmax - kmin) * (rmax - rmin) / np.pi)


def _bond_key(absorber: str, ligand: str):
    return f"{str(absorber).capitalize()}-{str(ligand).capitalize()}"


def _path_ligand(path, absorber: str | None = None):
    """Read the explicit scatterer element field; never infer physical identity from labels via regex."""
    if isinstance(path, dict):
        for key in ("scatterer", "element", "ligand", "symbol"):
            if path.get(key):
                return str(path[key]).capitalize()
        return None
    for key in ("scatterer", "ligand", "element", "symbol"):
        val = getattr(path, key, None)
        if val:
            return str(val).capitalize()
    return None


def _path_n_r(path):
    if isinstance(path, dict):
        n = path.get("N", path.get("degeneracy", path.get("n")))
        r = path.get("R", path.get("r"))
        if r is None:
            r = float(path.get("reff", 0.0)) + float(path.get("delta_r", 0.0))
    else:
        n = getattr(path, "degeneracy", None)
        r = getattr(path, "r", None)
        if r is None:
            r = float(getattr(path, "reff", 0.0)) + float(
                getattr(path, "delta_r", 0.0))
    return float(n), float(r)


def bond_valence_sum(paths, r0_table=None, b: float = 0.37,
                     target: float | None = None,
                     sigma: float | None = None,
                     absorber: str | None = None) -> float:
    """B11-2: Compute the bond valence sum (BVS):

        BVS = Σ_i N_i · exp[(R₀,i - R_i) / b]

    Each entry in ``paths`` may be a ``PathFit`` or a dict containing N/degeneracy, R/r, and ligand/element. Reference lengths R₀ come from built-in ``BVS_R0`` and can be overridden via ``r0_table`` (keys formatted as "Fe-O" or ("Fe", "O")). Raises ``XAFSConfigError`` if a reference R₀ is missing rather than silently dropping a bond.

    Example: Fe-O with N = 6, R = 2.0 Å yields 6·exp((1.759 - 2.0)/0.37) ≈ 3.13 (consistent with Fe³⁺).
    """
    table = dict(BVS_R0)
    if r0_table:
        for key, val in r0_table.items():
            if isinstance(key, (tuple, list)) and len(key) == 2:
                table[_bond_key(key[0], key[1])] = float(val)
            else:
                table[str(key)] = float(val)
    if absorber is None:
        absorber = "Fe"
    if not np.isfinite(b) or b <= 0:
        raise XAFSConfigError("BVS", f"b={b!r} must be positive")
    total = 0.0
    for path in paths:
        n, r = _path_n_r(path)
        ligand = _path_ligand(path, absorber)
        if ligand is None:
            raise XAFSConfigError(
                "BVS", f"Cannot determine scatterer element for path {path!r}; supply "
                       f"an explicit scatterer/element field (guessing from labels is forbidden)")
        key = _bond_key(absorber, ligand)
        if key not in table:
            raise XAFSConfigError(
                "BVS", f"Missing reference bond length {key}; provide it explicitly in r0_table; "
                       f"uncalibrated R0 values are never guessed")
        r0 = float(table[key])
        if not np.isfinite(n) or n <= 0 or not np.isfinite(r) or r <= 0:
            raise XAFSConfigError(
                "BVS", f"Path N={n!r}, R={r!r} is nonphysical")
        total += n * np.exp((r0 - r) / float(b))
    return float(total)


def nidp_scaled_error(err, scale_factor):
    """[Implements: EQ-04] Convert a grid-normalized formal error into the IFEFFIT/Larch/Artemis convention.

    Covariances from the oversampled R-grid are normalized by ``N_grid - N_var``; IFEFFIT normalizes
    by ``N_idp - N_var``. Multiplying by ``nidp_scale_factor = sqrt((N_grid - N_var) / (N_idp - N_var))``
    (never below 1) yields the standard error used by all uncertainty gates.
    """
    if err is None:
        return None
    try:
        sf = float(scale_factor) if scale_factor is not None else 1.0
    except (TypeError, ValueError):
        sf = 1.0
    if not np.isfinite(sf):
        sf = 1.0
    return float(err) * max(sf, 1.0)


def correlated_debye_sigma2(temperature_K: float, theta_d: float, reff: float,
                            mass_absorber: float, mass_scatterer: float,
                            k_debye: float | None = None,
                            sigma2_static: float = 0.0,
                            *,
                            rnorman_bohr: float | None = None) -> float:
    """B11-2: Compute mean-square relative displacement σ²(T, R) using the Beni-Platzman / Rehr-Zabinsky (FEFF6) correlated Debye model.

    Uncorrelated Debye term:
        σ²_un = (3ħ² / (2 μ k_B Θ_D)) · ∫₀¹ u · coth(Θ_D u / (2 T)) du

    Wavevector-integrated pair correlation (matching FEFF6 ``sigms.f``):
        γ_m = 2 sqrt(m₁ m₂) / (m₁ + m₂)
        σ²_th = (3ħ² / (2 μ k_B Θ_D)) · ∫₀¹ u · coth(Θ_D u / (2 T)) · [1 - γ_m sin(k_D R u) / (k_D R u)] du
        C(R) = σ²_th / σ²_un,   σ² = σ²_static + σ²_th

    When ``k_debye`` is omitted, uses the FEFF Wigner-Seitz Norman sphere radius ``rnorman_bohr`` (``k_D = (9π/2)^(1/3) / (rnorman_bohr * a₀)``) when available, falling back to the condensed-matter Wigner-Seitz default ``k_D = 1.65 Å⁻¹`` (``r_WS ≈ 1.465 Å``).
    """
    from scipy.integrate import quad

    T = float(temperature_K)
    theta = float(theta_d)
    r = float(reff)
    m1 = float(mass_absorber)
    m2 = float(mass_scatterer)
    static = float(sigma2_static)
    if not np.isfinite(T) or T <= 0:
        raise XAFSConfigError("DEBYE", f"Temperature T={temperature_K!r} must be > 0 K")
    if not np.isfinite(theta) or theta <= 0:
        raise XAFSConfigError("DEBYE", f"Theta_D={theta_d!r} must be > 0 K")
    if not np.isfinite(r) or r <= 0:
        raise XAFSConfigError("DEBYE", f"Reff={reff!r} must be > 0 A")
    if not (np.isfinite(m1) and m1 > 0 and np.isfinite(m2) and m2 > 0):
        raise XAFSConfigError(
            "DEBYE", f"Masses must be positive: m1={mass_absorber!r}, m2={mass_scatterer!r}")
    if not np.isfinite(static) or static < 0:
        raise XAFSConfigError("DEBYE", f"sigma2_static={sigma2_static!r} cannot be negative")
    mu = m1 * m2 / (m1 + m2)
    gamma_m = 2.0 * float(np.sqrt(m1 * m2)) / (m1 + m2)

    if k_debye is not None:
        kd = float(k_debye)
        source = "user"
        if not np.isfinite(kd) or kd <= 0:
            raise XAFSConfigError("DEBYE", f"k_D={k_debye!r} must be > 0 A^-1")
    elif rnorman_bohr is not None and np.isfinite(float(rnorman_bohr)) and float(rnorman_bohr) > 0:
        bohr_a = 0.529177210903
        r_ws = float(rnorman_bohr) * bohr_a
        kd = float(((9.0 * np.pi / 2.0) ** (1.0 / 3.0)) / r_ws)
        source = "feff_rnorman"
    else:
        kd = 1.65
        source = "wigner_seitz_default_1.65A^-1"

    x_d = theta / T

    def _coth_half_u(u: float) -> float:
        if u <= 1e-12:
            return 2.0 / x_d if x_d > 0 else 0.0
        xu = x_d * u
        coth_val = 1.0 + (2.0 / float(np.expm1(xu)) if xu < 500.0 else 0.0)
        return u * coth_val

    def _cor_integrand(u: float) -> float:
        if u <= 1e-12:
            return 0.0
        kr = kd * r * u
        sinc = float(np.sin(kr) / kr) if abs(kr) > 1e-12 else 1.0
        return _coth_half_u(u) * (1.0 - gamma_m * sinc)

    int_un, _ = quad(_coth_half_u, 0.0, 1.0, limit=200)
    int_cor, _ = quad(_cor_integrand, 0.0, 1.0, limit=200)
    pref = 3.0 * HBAR2_OVER_2KB / (mu * theta)
    sigma2_un = pref * float(int_un)
    sigma2_th = pref * float(int_cor)
    corr = (sigma2_th / sigma2_un) if sigma2_un > 0 else 0.0
    sigma2 = static + sigma2_th
    correlated_debye_sigma2.last_details = {
        "reduced_mass_amu": float(mu),
        "mass_correlation_factor": float(gamma_m),
        "sigma2_un_correlated": float(sigma2_un),
        "correlation_factor": float(corr),
        "k_debye": float(kd),
        "k_debye_source": source,
        "integral": float(int_cor),
    }
    return float(sigma2)


correlated_debye_sigma2.last_details = None


def sac_cluster_sites(bond_m_ligand: float = 2.00, ligand: str = "N",
                      n_coord: int = 4, axial: str | None = None,
                      axial_bond: float = 2.10, carbon_shell: bool = True,
                      ring_radius: float = 2.90) -> list:
    """B12-2: Generate a planar M-N₄ single-atom catalyst (SAC) cluster.

    Returns ``[(x, y, z, element), ...]`` ready for ``build_feff_input`` (the central absorber at the origin is excluded).

    ``n_coord=4`` yields square-planar M-N₄; ``axial`` (e.g., "O", "Cl") adds axial ligands along ±z; ``carbon_shell=True`` adds 8 planar C atoms at R ≈ ring_radius to mimic a graphene or C-N support.
    """
    d = float(bond_m_ligand)
    n = int(n_coord)
    if n not in (2, 3, 4, 5, 6):
        raise XAFSConfigError(
            "SAC", f"n_coord={n_coord} supports only 2/3/4/5/6")
    if not np.isfinite(d) or d <= 0:
        raise XAFSConfigError("SAC", f"bond_m_ligand={bond_m_ligand!r} must be > 0")
    lig = str(ligand).capitalize()
    if lig not in ATOMIC_NUMBER:
        raise XAFSConfigError("SAC", f"Unknown ligand element {ligand!r}")

    sites = []
    if n == 2:
        sites += [(d, 0.0, 0.0, lig), (-d, 0.0, 0.0, lig)]
    elif n == 3:
        for k in range(3):
            ang = 2.0 * np.pi * k / 3.0
            sites.append((float(d * np.cos(ang)), float(d * np.sin(ang)), 0.0, lig))
    else:
        half = d / np.sqrt(2.0)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                sites.append((sx * half, sy * half, 0.0, lig))
        if n == 5:
            sites.append((0.0, 0.0, d, lig))
        elif n == 6:
            for sz in (-1.0, 1.0):
                sites.append((0.0, 0.0, sz * d, lig))

    if axial:
        if n == 6:
            raise XAFSConfigError("SAC", "n_coord=6 already includes +/-z axial ligands; axial cannot be added again")
        ax = str(axial).capitalize()
        if ax not in ATOMIC_NUMBER:
            raise XAFSConfigError("SAC", f"Unknown axial ligand element {axial!r}")
        if not np.isfinite(axial_bond) or axial_bond <= 0:
            raise XAFSConfigError("SAC", "axial_bond must be > 0 A")
        sites.append((0.0, 0.0, float(axial_bond), ax))
        sites.append((0.0, 0.0, -float(axial_bond), ax))

    if carbon_shell:
        if not np.isfinite(ring_radius) or ring_radius <= 0:
            raise XAFSConfigError("SAC", "ring_radius must be > 0 A")
        for k in range(8):
            ang = 2.0 * np.pi * k / 8.0 + np.pi / 8.0
            sites.append((float(ring_radius * np.cos(ang)),
                          float(ring_radius * np.sin(ang)), 0.0, "C"))
    return sites


def diatomic_m1m2_sites(m1: str = "Fe", m2: str = "Co",
                        bond_length: float = 2.50, ligand: str = "N",
                        n_coord: int = 4, ligand_bond: float = 2.00) -> list:
    """B12-2: Generate a diatomic catalyst (DAC) M₁-M₂ motif.

    Places M₁ at the origin (absorber) and M₂ along +z at ``bond_length``, each coordinated by ``n_coord`` planar ligands (default N₄). Returns ``[(x, y, z, element), ...]`` containing M₂ and all ligands (M₁ excluded).
    """
    m1 = str(m1).capitalize()
    m2 = str(m2).capitalize()
    lig = str(ligand).capitalize()
    for sym in (m1, m2, lig):
        if sym not in ATOMIC_NUMBER:
            raise XAFSConfigError("DAC", f"Unknown element {sym!r}")
    if not (np.isfinite(bond_length) and bond_length > 0):
        raise XAFSConfigError("DAC", "bond_length must be > 0 A")
    if not (np.isfinite(ligand_bond) and ligand_bond > 0):
        raise XAFSConfigError("DAC", "ligand_bond must be > 0 A")
    n = int(n_coord)
    if n not in (2, 3, 4, 5, 6):
        raise XAFSConfigError("DAC", "n_coord supports only 2/3/4/5/6")

    z2 = float(bond_length)
    sites = [(0.0, 0.0, z2, m2)]
    half = float(ligand_bond) / np.sqrt(2.0)

    def _add_ligands(z_center, is_upper: bool):
        if n == 2:
            pts = [(ligand_bond, 0.0), (-ligand_bond, 0.0)]
        elif n == 3:
            pts = [(float(ligand_bond * np.cos(2.0 * np.pi * k / 3.0)),
                    float(ligand_bond * np.sin(2.0 * np.pi * k / 3.0)))
                   for k in range(3)]
        else:
            pts = [(sx * half, sy * half)
                   for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
            if n in (5, 6):

                z_ax = (z_center + ligand_bond) if is_upper else (z_center - ligand_bond)
                sites.append((0.0, 0.0, float(z_ax), lig))
        for (x, y) in pts:
            sites.append((float(x), float(y), float(z_center), lig))

    _add_ligands(0.0, False)
    _add_ligands(z2, True)
    return sites


def reconstruct_pair_distribution(
        r_grid: np.ndarray,
        n: float,
        r0: float,
        sigma2: float,
        c3: float = 0.0,
        c4: float = 0.0,
        lambda_eff: float = 8.0,
) -> dict:
    """[Implements: EQ-07] Reconstruct the non-Gaussian pair distribution function g(R) from cumulants (pure math, no FEFF).

    Equations:
        z = (R - r0) / σ,   σ = sqrt(max(σ², 1e-6))
        γ1 = C3 / σ³,       γ2 = C4 / σ⁴
        g_raw(R) = N · φ(z) · max(0, 1 + (γ1/6)·H3(z) + (γ2/24)·H4(z))
        H3 = z³ - 3z,       H4 = z⁴ - 6z² + 3
    The distribution is renormalized to total area N via trapezoidal integration after non-negative clipping. Also reports the Bunker (1983) / Tranquada effective thermodynamic bond length:
        r_thermodynamic ≈ r0 + (2σ²/r0) · (1 + r0/λ_eff)

    Physics:
        C3 > 0 indicates right skewness (high-R tail), placing r_mode below r_mean; C4 captures excess kurtosis. Large |γ1| or |γ2| can trigger negative clipping or spurious lobes, flagged via ``gram_charlier_clipped`` and ``unimodal``. This utility visualizes g(R) for given cumulants and does not replace data-constrained fitting.

    Returns:
        Dict with ``r``, ``g_r``, ``r_mode``, ``r_mean``, ``r_thermodynamic``, ``cumulant_c1_shift_A``, ``skewness``, ``area``, ``gram_charlier_clipped``, and ``unimodal``.
    """
    r = np.asarray(r_grid, dtype=float)
    if r.ndim != 1 or r.size < 3:
        raise XAFSConfigError(
            "RDF", f"r_grid must be 1D with at least 3 points; received shape {r.shape}")
    if np.any(np.diff(r) <= 0):
        raise XAFSConfigError("RDF", "r_grid must be strictly increasing")
    if not np.isfinite(n) or n <= 0:
        raise XAFSConfigError("RDF", f"Coordination number N={n!r} must be positive")
    if not np.isfinite(sigma2) or float(sigma2) <= 0:
        raise XAFSConfigError("RDF", f"Debye-Waller factor sigma^2={sigma2!r} must be positive")
    if not np.isfinite(lambda_eff) or float(lambda_eff) <= 0:
        raise XAFSConfigError(
            "RDF", f"Effective mean free path lambda_eff={lambda_eff!r} must be positive and finite")
    sigma = float(np.sqrt(max(float(sigma2), 1e-6)))
    if not np.isfinite(r0):
        raise XAFSConfigError("RDF", f"r0={r0!r} is non-finite")
    gamma1 = float(c3) / sigma ** 3
    gamma2 = float(c4) / sigma ** 4
    z = (r - float(r0)) / sigma
    phi = np.exp(-0.5 * z ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
    h3 = z ** 3 - 3.0 * z
    h4 = z ** 4 - 6.0 * z ** 2 + 3.0
    raw_poly = 1.0 + gamma1 / 6.0 * h3 + gamma2 / 24.0 * h4
    gram_charlier_clipped = bool(np.any(raw_poly < 0.0))
    shape = np.maximum(0.0, raw_poly)
    g_raw = float(n) * phi * shape
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area_raw = float(trapz(g_raw, r))
    if area_raw <= 0 or not np.isfinite(area_raw):
        raise XAFSConfigError(
            "RDF", f"Cumulants cannot produce non-negative g(R) (clipped area={area_raw!r}); "
                   f"C3/C4 are too large relative to sigma")
    g_norm = g_raw * (float(n) / area_raw)
    area = float(trapz(g_norm, r))
    c1_shift = (
        (2.0 * float(sigma2) / float(r0)) * (1.0 + float(r0) / float(lambda_eff))
        if float(r0) > 0.0
        else 0.0
    )
    g_max = float(np.max(g_norm)) if g_norm.size else 0.0
    interior_peaks = (
        (g_norm[1:-1] > g_norm[:-2])
        & (g_norm[1:-1] >= g_norm[2:])
        & (g_norm[1:-1] > 1e-4 * g_max)
    )
    unimodal = bool(int(np.count_nonzero(interior_peaks)) <= 1)
    return {
        "r": r,
        "g_r": g_norm,
        "r_mode": float(r[int(np.argmax(g_norm))]),
        "r_mean": float(r0),
        "r_thermodynamic": float(float(r0) + c1_shift),
        "cumulant_c1_shift_A": float(c1_shift),
        "skewness": gamma1,
        "area": area,
        "gram_charlier_clipped": gram_charlier_clipped,
        "unimodal": unimodal,
    }


def estimate_r_noise(chi_k, kmin: float, kmax: float, kweight: int = 2,
                     dk: float = 1.0,
                     r_noise_range=(15.0, 25.0)) -> float:
    """Estimate high-R noise ε_R following the IFEFFIT epsilon_k / epsilon_r convention.

    Because physical EXAFS signals decay to the noise floor above R = 15 Å, the RMS of Re and Im of χ(R) over R ∈ [15, 25] Å isolates data noise and FT leakage:

        ε_R = sqrt( (1 / (2N)) · Σ_{R∈[15,25]} (Re² + Im²) )

    The FT must use the same k^w weighting as the fit; using unweighted χ(k) mis-scales ε_R by k^{2w} and biases χ².
    """
    lo, hi = float(r_noise_range[0]), float(r_noise_range[1])
    if hi <= lo:
        raise XAFSConfigError(
            "FIT", f"r_noise_range upper bound {hi} must exceed lower bound {lo}")


    ft_full = athena.ft_to_r_space(
        np.asarray(chi_k.k), np.asarray(chi_k.chi), None,
        kmin=float(kmin), kmax=float(kmax), kweight=int(kweight),
        dk=float(dk), rmax_out=hi)
    r = np.asarray(ft_full.r, dtype=float)
    chi_r = np.asarray(ft_full.chi_r, dtype=complex)
    mask = (r >= lo) & (r <= hi)
    n = int(mask.sum())
    if n < 8:
        raise XAFSConfigError(
            "FIT", f"Only {n} FT points in high-R noise region [{lo},{hi}] A "
                   f"(FT R-grid maximum {float(r.max()):.2f} A); "
                   f"cannot estimate epsilon_R")
    re = chi_r[mask].real
    im = chi_r[mask].imag
    eps = float(np.sqrt(np.mean(0.5 * (re ** 2 + im ** 2))))
    if not np.isfinite(eps) or eps < 0:
        raise XAFSConfigError("FIT", f"epsilon_R calculation produced invalid value {eps!r}")
    return eps


def shell_f_test(fit_simple, fit_complex) -> dict:
    """Perform a Hamilton / F-test comparing nested shell models (matching Artemis).

    The reduced model (p₁ variables) and extended model (p₂ > p₁ variables) must share identical data and R windows. Using the IFEFFIT definition:

        F = [(χ²₁ - χ²₂) / (p₂ - p₁)] / [χ²₂ / (N_idp - p₂)]

    Confidence equals the F-distribution CDF(F; dfn = p₂ - p₁, dfd = N_idp - p₂). By default, the extra shell is deemed significant only when ``confidence ≥ 0.95`` and ``dfd ≥ 1``; otherwise it is flagged as fitting noise.
    """
    from scipy.stats import f as f_dist

    p1 = int(getattr(fit_simple, "n_variables", 0))
    p2 = int(getattr(fit_complex, "n_variables", 0))
    n_idp = float(getattr(fit_complex, "n_independent",
                          getattr(fit_simple, "n_independent", 0.0)))
    dfn = p2 - p1
    dfd = float(n_idp - p2)

    out = {
        "F": 0.0, "dfn": int(dfn), "dfd": float(dfd),
        "confidence": 0.0, "significant": False, "valid": False,
        "p1": p1, "p2": p2, "n_independent": float(n_idp),
        "delta_chi_square": None, "method": None,
    }


    keys = ("kmin", "kmax", "rmin", "rmax", "fit_space", "kweights")
    for key in keys:
        v1 = getattr(fit_simple, key, None)
        v2 = getattr(fit_complex, key, None)
        if v1 is None or v2 is None:
            continue
        if isinstance(v1, (tuple, list)) or isinstance(v2, (tuple, list)):
            mismatch = tuple(v1) != tuple(v2)
        elif isinstance(v1, str) or isinstance(v2, str):
            mismatch = str(v1) != str(v2)
        else:
            try:
                mismatch = abs(float(v1) - float(v2)) > 1e-12
            except Exception:
                mismatch = v1 != v2
        if mismatch:
            out["note"] = f"F-test invalid: inconsistent {key} ({v1!r} vs {v2!r})"
            return out

    if p2 <= p1:
        out["note"] = "Multi-shell model did not increase parameters or is invalid (p2 <= p1); F-test not applicable"
        return out
    if dfn <= 0:
        out["note"] = "Multi-shell model did not increase parameters; F-test not applicable"
        return out
    if dfd < 1.0:
        out["note"] = f"dfd = N_idp - p2 = {dfd:.2f} < 1; no degrees of freedom"
        return out

    chi1 = getattr(fit_simple, "chi_square", None)
    chi2 = getattr(fit_complex, "chi_square", None)
    if chi1 is not None and chi2 is not None and chi2 > 0:
        delta = float(chi1 - chi2)
        F = (delta / dfn) / (float(chi2) / dfd)
        out["method"] = "chi_square"
        out["delta_chi_square"] = delta
    else:

        r1 = float(getattr(fit_simple, "r_factor", np.nan))
        r2 = float(getattr(fit_complex, "r_factor", np.nan))
        if not (np.isfinite(r1) and np.isfinite(r2) and r2 > 0):
            out["note"] = "Both models lack chi-square and R-factor is invalid"
            return out
        F = ((r1 - r2) / dfn) / (r2 / dfd)
        out["method"] = "r_factor"

    if not np.isfinite(F):
        out["note"] = "F is non-finite"
        return out
    out["F"] = float(F)
    out["valid"] = True
    if F > 0:
        conf = float(f_dist.cdf(F, dfn, dfd))
        out["confidence"] = conf
        out["significant"] = bool(conf >= 0.95 and dfd >= 1.0)
    else:
        out["note"] = "Multi-shell model did not reduce residual (F <= 0)"
    return out


def r_factor(data_chi_r, model_chi_r, mask) -> float:
    """Compute the absolute EXAFS goodness-of-fit R-factor.

    Equation:
        R-factor = Σ |χ_data(R) - χ_th(R)|² / Σ |χ_data(R)|²

    Guidelines: < 0.02 excellent, < 0.05 good, > 0.10 unusable model.
    """
    num = float(np.sum(np.abs(data_chi_r[mask] - model_chi_r[mask]) ** 2))
    den = float(np.sum(np.abs(data_chi_r[mask]) ** 2))
    return num / den if den > 0 else np.inf


# ================================================================

# ================================================================


_LATTICE_BULK = {
    "fcc": {"n1": 12.0, "n2": 6.0, "r2_over_r1": float(np.sqrt(2.0)),
            "eta": float(np.pi / (3.0 * np.sqrt(2.0)))},
    "hcp": {"n1": 12.0, "n2": 6.0, "r2_over_r1": float(np.sqrt(2.0)),
            "eta": float(np.pi / (3.0 * np.sqrt(2.0)))},
    "bcc": {"n1": 8.0, "n2": 6.0,
            "r2_over_r1": float(2.0 / np.sqrt(3.0)),
            "eta": float(np.sqrt(3.0) * np.pi / 8.0)},
}


def estimate_nanoparticle_size(
    n1: float,
    r1: float,
    n1_err: float | None = None,
    n2: float | None = None,
    lattice: str = "fcc",
    shape: str = "spherical",
) -> dict:
    """[Implements: EQ-06] B17-1: Invert first-shell metal coordination number to nanoparticle diameter, atom count, and dispersion.

    Spherical truncation model (Calvin / Beale):

        N(r, d) = N_bulk · [1 - 1.5·u + 0.5·u³],   u = r / d ∈ (0, 1]

    Solves for u from the fitted N₁ and returns d = r₁ / u (Å). When ``shape="hemispherical"``, the equivalent diameter is multiplied by 2^(1/3) for equal-volume hemispherical/raft particles.
    """
    lat = str(lattice).strip().lower()
    if lat not in _LATTICE_BULK:
        raise XAFSConfigError(
            "NP", f"lattice={lattice!r} supports only 'fcc' / 'hcp' / 'bcc'")
    shp = str(shape).strip().lower()
    if shp not in ("spherical", "hemispherical"):
        raise XAFSConfigError(
            "NP", f"shape={shape!r} supports only 'spherical' / 'hemispherical'")
    try:
        n1v = float(n1)
        r1v = float(r1)
    except (TypeError, ValueError) as exc:
        raise XAFSConfigError("NP", "n1 / r1 must be numeric") from exc
    if not np.isfinite(n1v) or n1v <= 0.0:
        raise XAFSConfigError("NP", f"n1={n1!r} must be finite and positive")
    if not np.isfinite(r1v) or r1v <= 0.0:
        raise XAFSConfigError("NP", f"r1={r1!r} must be finite and positive")
    err1 = None
    if n1_err is not None:
        err1 = float(n1_err)
        if not np.isfinite(err1) or err1 < 0.0:
            raise XAFSConfigError(
                "NP", f"n1_err={n1_err!r} must be finite and non-negative")

    bulk = _LATTICE_BULK[lat]
    n1_bulk = bulk["n1"]
    n2_bulk = bulk["n2"]
    r2 = bulk["r2_over_r1"] * r1v
    eta = bulk["eta"]
    scale = 2.0 ** (1.0 / 3.0) if shp == "hemispherical" else 1.0

    def _shape_hint(diameter_A: float, n2_sphere: float) -> str:
        if n2 is None:
            return "single_shell_only"
        if n2_sphere > 0.5 and float(n2) < 0.65 * n2_sphere:
            return "raft_or_flattened"
        return "spherical_consistent"


    if n1v >= 0.99 * n1_bulk:
        n2_sphere = float(n2_bulk)
        return {
            "diameter_nm": float("inf"),
            "diameter_A": float("inf"),
            "diameter_nm_err": None,
            "n_atoms": float("inf"),
            "dispersion": 0.0,
            "lattice": lat,
            "n1_bulk": float(n1_bulk),
            "n2_spherical_expected": n2_sphere,
            "shape_hint": _shape_hint(float("inf"), n2_sphere),
            "regime": "bulk_limit",
        }


    from scipy.optimize import brentq

    f = float(np.clip(n1v / n1_bulk, 0.05, 0.99))

    def _trunc(u):
        return 1.0 - 1.5 * u + 0.5 * u ** 3 - f

    u = float(brentq(_trunc, 1e-9, 1.0, xtol=1e-14, rtol=1e-14))
    d_A = float(r1v / u) * scale
    diameter_nm = d_A / 10.0


    dd_dn = (2.0 * r1v
             / (3.0 * u ** 2 * (1.0 - u ** 2) * n1_bulk)) * scale
    diameter_nm_err = None if err1 is None else abs(dd_dn) * err1 / 10.0

    n_atoms = max(2.0, float(eta * (d_A / r1v) ** 3))
    dispersion = float(np.clip(4.0 / n_atoms ** (1.0 / 3.0), 0.0, 1.0))


    if d_A <= r2:
        n2_sphere = 0.0
    else:
        v = r2 / d_A
        n2_sphere = float(n2_bulk * (1.0 - 1.5 * v + 0.5 * v ** 3))

    return {
        "diameter_nm": diameter_nm,
        "diameter_A": d_A,
        "diameter_nm_err": (None if diameter_nm_err is None
                            else float(diameter_nm_err)),
        "n_atoms": n_atoms,
        "dispersion": dispersion,
        "lattice": lat,
        "n1_bulk": float(n1_bulk),
        "n2_spherical_expected": n2_sphere,
        "shape_hint": _shape_hint(d_A, n2_sphere),
        "regime": "nanoparticle",
    }


def compute_cowley_sro(
    n_aa: float,
    n_ab: float,
    x_partner: float,
    n_aa_err: float | None = None,
    n_ab_err: float | None = None,
) -> dict:
    """B17-2: Compute the Cowley short-range order (SRO) parameter from homonuclear and heteronuclear coordination numbers.

        α_Cowley = 1 - p_AB / x_B,   p_AB = N_AB / (N_AA + N_AB)

    α ≈ 0 denotes a random solid solution; α < 0 heteronuclear ordering (intermetallic); α > 0 homonuclear clustering/segregation.
    """
    try:
        aa = float(n_aa)
        ab = float(n_ab)
        xb = float(x_partner)
    except (TypeError, ValueError) as exc:
        raise XAFSConfigError("SRO", "n_aa / n_ab / x_partner must be numeric") from exc
    if not (np.isfinite(xb) and 0.0 < xb < 1.0):
        raise XAFSConfigError(
            "SRO", f"x_partner={x_partner!r} must be within (0, 1)")
    if not (np.isfinite(aa) and np.isfinite(ab)) or aa < 0.0 or ab < 0.0:
        raise XAFSConfigError(
            "SRO", f"N_AA={n_aa!r} / N_AB={n_ab!r} must be finite and non-negative")
    total = aa + ab
    if total <= 0.0:
        raise XAFSConfigError("SRO", "N_AA + N_AB must be > 0")

    p_ab = ab / total
    alpha = 1.0 - p_ab / xb
    alloy_pct = p_ab / xb * 100.0

    alpha_err = None
    if n_aa_err is not None and n_ab_err is not None:
        ea = float(n_aa_err)
        eb = float(n_ab_err)
        if not (np.isfinite(ea) and np.isfinite(eb)
                and ea >= 0.0 and eb >= 0.0):
            raise XAFSConfigError(
                "SRO", "n_aa_err / n_ab_err must be finite and non-negative")
        alpha_err = float(
            np.sqrt((ab * ea) ** 2 + (aa * eb) ** 2)
            / (xb * total ** 2))

    if alpha < -0.15:
        tendency = "heteroatomic_ordering"
    elif alpha > 0.15:
        tendency = "homoatomic_clustering_or_segregation"
    else:
        tendency = "random_solid_solution"

    return {
        "n_aa": aa,
        "n_ab": ab,
        "n_total": float(total),
        "p_ab": float(p_ab),
        "x_partner": xb,
        "alpha_cowley": float(alpha),
        "alpha_err": alpha_err,
        "alloying_extent_pct": float(alloy_pct),
        "tendency": tendency,
    }


def check_shell_resolution_and_z_degeneracy(
    shells: list[dict],
    kmin: float = 3.0,
    kmax: float = 12.0,
) -> dict:
    """B18-1: Evaluate the Rayleigh radial resolution limit and light-element Z-degeneracy gate.

    Minimum resolvable shell spacing for a finite k window:

        ΔR_Rayleigh = π / (2 · (k_max - k_min))

    When two shells have ΔZ ≤ 2 (e.g., C/N/O with nearly indistinguishable phase/amplitude) and ΔR < ΔR_Rayleigh, refining N, ΔR, and σ² for both simultaneously causes destructive antiphase interference and unphysical coordination numbers. Diagnoses and advises without silently dropping shells.
    """
    try:
        lo = float(kmin)
        hi = float(kmax)
    except (TypeError, ValueError) as exc:
        raise XAFSConfigError("RES", "kmin / kmax must be numeric") from exc
    delta_k = max(hi - lo, 1e-6)
    rayleigh = float(np.pi / (2.0 * delta_k))

    rows = []
    for i, sh in enumerate(shells or []):
        label = str(sh.get("label") or f"shell{i}")
        el = str(sh.get("scatterer") or "").capitalize()
        if el not in ATOMIC_NUMBER:
            raise XAFSConfigError(
                "RES", f"{label}: unknown scatterer element {sh.get('scatterer')!r}")
        r_val = sh.get("r", sh.get("reff"))
        if r_val is None:
            raise XAFSConfigError("RES", f"{label}: missing r / reff")
        rv = float(r_val)
        if not np.isfinite(rv):
            raise XAFSConfigError("RES", f"{label}: r is non-finite")
        rows.append({"label": label, "el": el,
                     "z": int(ATOMIC_NUMBER[el]), "r": rv})

    warnings = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            dz = abs(a["z"] - b["z"])
            dr = abs(a["r"] - b["r"])
            if dz <= 2 and dr < rayleigh:
                warnings.append({
                    "path_a": a["label"],
                    "path_b": b["label"],
                    "scatterer_a": a["el"],
                    "scatterer_b": b["el"],
                    "delta_z": int(dz),
                    "delta_r": float(dr),
                    "rayleigh_limit_A": float(rayleigh),
                    "kind": ("light_element_z_degeneracy"
                             if max(a["z"], b["z"]) <= 10
                             else "sub_rayleigh_split"),
                })

    resolvable = len(warnings) == 0
    if resolvable:
        recommendation = ("All shell spacings are >= the Rayleigh limit or scatterer Z differences "
                          "are large enough for independent fitting.")
    else:
        recommendation = ("Sub-Rayleigh near-degenerate shells detected: bind "
                          "shared_sigma2/constraints or use BVS/stoichiometry "
                          "to disambiguate; do not free N/Delta R/sigma^2 of near-degenerate subshells together.")
    return {
        "rayleigh_limit_A": rayleigh,
        "delta_k": float(delta_k),
        "resolvable": resolvable,
        "pair_warnings": warnings,
        "recommendation": recommendation,
    }


# ================================================================

# ================================================================

def _parse_kweights(kweight) -> tuple:
    """Normalize a single integer k-weight or sequence into an order-preserving tuple of unique positive integers."""
    if isinstance(kweight, (int, np.integer)):
        vals = [int(kweight)]
    else:
        vals = [int(x) for x in kweight]
    if not vals:
        raise XAFSConfigError("FIT", "kweight cannot be empty")
    if any(v < 0 for v in vals):
        raise XAFSConfigError("FIT", f"kweight cannot be negative: {vals}")
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    return tuple(out)


def normalize_constraints(constraints, path_labels) -> list:
    """B14-1: Parse and validate catalytic stoichiometric coordination constraints (Mini-GDS) without using eval/exec.

    Supported equivalent input formats:
        1. List of structured dicts:
           - ``{"kind": "n_sum", "target": "Fe-Cl", "source": "Fe-O", "total": 6.0, "coeff": 1.0}`` -> N_target = total - coeff·N_source
           - ``{"kind": "n_ratio", "target": "Fe-Cl", "source": "Fe-O", "ratio": 1.5}`` -> N_target = ratio·N_source
           - ``{"kind": "deltar_offset", "target": "Fe-Cl", "source": "Fe-O", "offset": 0.02}`` -> ΔR_target = ΔR_source + offset
           - ``{"kind": "deltar_ratio", "target": "Fe-Cl", "source": "Fe-O", "ratio": 1.5}`` -> ΔR_target = 1.5·ΔR_source
           - ``{"kind": "bounds", "path": "Fe-O", "param": "sigma2", "min": 0.002, "max": 0.010}``
        2. Semicolon- or comma-separated string expressions:
           - ``"N(Fe-O)+N(Fe-Cl)=6.0"``
           - ``"N(Fe-Cl)=1.5*N(Fe-O)"``
           - ``"dR(Fe-Cl)=dR(Fe-O)+0.02"``
           - ``"dR(Fe-Cl)=1.5*dR(Fe-O)"``

    Returns normalized entries annotated with ``target_index`` and ``source_index``. Raises ``XAFSConfigError`` on unknown labels, duplicate targets, invalid numbers, or cyclic dependencies.
    """
    import re

    labels = [str(x) for x in (path_labels or [])]
    if constraints is None or constraints == "" or constraints == []:
        return []
    if not labels:
        raise XAFSConfigError(
            "FIT", "constraints require path_labels for binding by shell name")
    index_of: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        index_of.setdefault(lab, []).append(i)

    def _resolve(label, what):
        key = str(label).strip()
        hits = index_of.get(key) or []
        if not hits:
            raise XAFSConfigError(
                "FIT", f"Constraint {what} references unknown path label {key!r}; "
                       f"available: {labels}")
        if len(hits) > 1:
            raise XAFSConfigError(
                "FIT", f"Label {key!r} in constraint {what} is not unique among paths")
        return hits[0]

    if isinstance(constraints, str):
        raw = [c.strip() for c in re.split(r"[;,]", constraints)
               if c.strip()]
    elif isinstance(constraints, (list, tuple)):
        raw = list(constraints)
    else:
        raise XAFSConfigError(
            "FIT", f"constraints must be a string or list; received {type(constraints).__name__}")

    out: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            spec = _parse_constraint_expression(item)
        elif isinstance(item, dict):
            spec = dict(item)
        else:
            raise XAFSConfigError(
                "FIT", f"Constraint item must be a string or dictionary; received {item!r}")
        kind = str(spec.get("kind", "")).strip().lower()
        if kind == "bounds":
            try:
                path = str(spec["path"]).strip()
                param = str(spec.get("param", "sigma2")).strip().lower()
                lo = float(spec["min"])
                hi = float(spec["max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise XAFSConfigError(
                    "FIT", f"bounds constraint requires path/param/min/max: {spec!r}") from exc
            idx = _resolve(path, "bounds.path")
            if param not in ("n", "deltar", "sigma2"):
                raise XAFSConfigError(
                    "FIT", f"bounds.param={param!r} supports only n / deltar / sigma2")
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                raise XAFSConfigError(
                    "FIT", f"Invalid bounds interval: min={lo!r}, max={hi!r}")
            out.append({"kind": "bounds", "path": path, "path_index": idx,
                        "param": param, "min": lo, "max": hi})
            continue
        if kind not in ("n_sum", "n_ratio", "deltar_offset", "deltar_ratio"):
            raise XAFSConfigError(
                "FIT", f"Unknown constraint kind={kind!r}; supports only n_sum / n_ratio / "
                       f"deltar_offset / deltar_ratio / bounds")
        try:
            target = str(spec["target"]).strip()
            source = str(spec["source"]).strip()
        except (KeyError, TypeError) as exc:
            raise XAFSConfigError(
                "FIT", f"{kind} constraint requires target and source: {spec!r}") from exc
        ti = _resolve(target, f"{kind}.target")
        si = _resolve(source, f"{kind}.source")
        if ti == si:
            raise XAFSConfigError(
                "FIT", f"Constraint target and source are both {target!r}; self-constraint is meaningless")
        rec = {"kind": kind, "target": target, "source": source,
               "target_index": ti, "source_index": si}
        try:
            if kind == "n_sum":
                total = float(spec["total"])
                coeff = float(spec.get("coeff", 1.0))
                if not np.isfinite(total) or total <= 0:
                    raise XAFSConfigError(
                        "FIT", f"n_sum.total={total!r} must be > 0")
                if not np.isfinite(coeff) or coeff <= 0:
                    raise XAFSConfigError(
                        "FIT", f"n_sum.coeff={coeff!r} must be > 0")
                rec.update(total=total, coeff=coeff)
            elif kind == "n_ratio":
                ratio = float(spec["ratio"])
                if not np.isfinite(ratio) or ratio < 0:
                    raise XAFSConfigError(
                        "FIT", f"n_ratio.ratio={ratio!r} must be >= 0")
                rec.update(ratio=ratio)
            elif kind == "deltar_ratio":
                ratio = float(spec["ratio"])


                if not np.isfinite(ratio) or abs(ratio) < 1e-12:
                    raise XAFSConfigError(
                        "FIT", f"deltar_ratio.ratio={ratio!r} must be finite and non-zero")
                rec.update(ratio=ratio)
            else:
                offset = float(spec.get("offset", 0.0))
                if not np.isfinite(offset):
                    raise XAFSConfigError(
                        "FIT", f"deltar_offset.offset={offset!r} is non-finite")
                rec.update(offset=offset)
        except KeyError as exc:
            raise XAFSConfigError(
                "FIT", f"{kind} constraint is missing field {exc.args[0]!r}") from exc
        out.append(rec)


    seen_n: dict[int, int] = {}
    seen_dr: dict[int, int] = {}
    for rec in out:
        if rec["kind"] in ("n_sum", "n_ratio"):
            if rec["target_index"] in seen_n:
                raise XAFSConfigError(
                    "FIT", f"N for path {rec['target']!r} is bound by multiple constraints")
            seen_n[rec["target_index"]] = rec["source_index"]
        elif rec["kind"] in ("deltar_offset", "deltar_ratio"):
            if rec["target_index"] in seen_dr:
                raise XAFSConfigError(
                    "FIT", f"Delta R for path {rec['target']!r} is bound by multiple constraints")
            seen_dr[rec["target_index"]] = rec["source_index"]
    for mapping, what in ((seen_n, "N"), (seen_dr, "ΔR")):
        for start in mapping:
            seen = set()
            k = start
            while k in mapping:
                if k in seen:
                    raise XAFSConfigError(
                        "FIT", f"{what} constraint cycle (self-dependence); refusing to execute")
                seen.add(k)
                k = mapping[k]
    return out


def _parse_constraint_expression(text: str) -> dict:
    """Parse a single constraint string expression using regular expressions (never eval)."""
    import re

    s = str(text).strip()
    m = re.fullmatch(
        r"N\(\s*(?P<a>[^()]+?)\s*\)\s*\+\s*N\(\s*(?P<b>[^()]+?)\s*\)"
        r"\s*=\s*(?P<c>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", s)
    if m:
        return {"kind": "n_sum", "source": m.group("a"),
                "target": m.group("b"), "total": float(m.group("c")),
                "coeff": 1.0}
    m = re.fullmatch(
        r"N\(\s*(?P<t>[^()]+?)\s*\)\s*=\s*"
        r"(?P<r>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\*\s*"
        r"N\(\s*(?P<s>[^()]+?)\s*\)", s)
    if m:
        return {"kind": "n_ratio", "target": m.group("t"),
                "source": m.group("s"), "ratio": float(m.group("r"))}



    _num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    m = re.fullmatch(
        r"dR\(\s*(?P<t>[^()]+?)\s*\)\s*=\s*"
        rf"(?P<r>{_num})\s*\*\s*dR\(\s*(?P<s>[^()]+?)\s*\)", s, re.I)
    if m:
        return {"kind": "deltar_ratio", "target": m.group("t"),
                "source": m.group("s"), "ratio": float(m.group("r"))}
    m = re.fullmatch(
        r"dR\(\s*(?P<t>[^()]+?)\s*\)\s*=\s*"
        r"dR\(\s*(?P<s>[^()]+?)\s*\)\s*\*\s*"
        rf"(?P<r>{_num})", s, re.I)
    if m:
        return {"kind": "deltar_ratio", "target": m.group("t"),
                "source": m.group("s"), "ratio": float(m.group("r"))}
    m = re.fullmatch(
        r"dR\(\s*(?P<t>[^()]+?)\s*\)\s*=\s*dR\(\s*(?P<s>[^()]+?)\s*\)"
        r"(?:\s*(?P<sign>[+-])\s*(?P<off>(?:\d+\.?\d*|\.\d+)"
        r"(?:[eE][-+]?\d+)?))?", s, re.I)
    if m:
        off = float(m.group("off") or 0.0)
        if m.group("sign") == "-":
            off = -off
        return {"kind": "deltar_offset", "target": m.group("t"),
                "source": m.group("s"), "offset": off}
    raise XAFSConfigError(
        "FIT", f"Cannot parse constraint expression {text!r}; supported: "
               f"'N(A)+N(B)=C' / 'N(B)=r*N(A)' / 'dR(B)=dR(A)+off' / "
               f"'dR(B)=r*dR(A)'")



#   → 24.254316 amu·Å²·K
HBAR2_OVER_2KB = 24.254316


def einstein_sigma2(temperature_K: float, theta_e: float,
                    reduced_mass_amu: float,
                    sigma2_static: float = 0.0) -> float:
    """Exact quantum harmonic oscillator Einstein model for thermal disorder σ²(T).

    Equation:
        σ²(T) = σ²_static + (ħ² / (2 μ k_B Θ_E)) · coth(Θ_E / (2T))
        ħ² / (2 k_B) = 24.254316 amu·Å²·K

    As T -> 0, coth -> 1 preserves zero-point vibration; for T ≫ Θ_E, σ² approaches linear growth in T. The full coth dependence is required for temperature-dependent co-refinement.

    Args:
        temperature_K: Sample temperature (K), must be > 0.
        theta_e: Einstein temperature (K), must be > 0.
        reduced_mass_amu: Bond reduced mass (amu), must be > 0.
        sigma2_static: Static disorder (Å²), must be ≥ 0.

    Returns:
        Total MSRD σ²(T) in Å².
    """
    T = float(temperature_K)
    theta = float(theta_e)
    mu = float(reduced_mass_amu)
    static = float(sigma2_static)
    if not np.isfinite(T) or T <= 0:
        raise XAFSConfigError("FIT", f"Temperature T={temperature_K!r} must be > 0 K")
    if not np.isfinite(theta) or theta <= 0:
        raise XAFSConfigError(
            "FIT", f"Einstein temperature Theta_E={theta_e!r} must be > 0 K")
    if not np.isfinite(mu) or mu <= 0:
        raise XAFSConfigError(
            "FIT", f"Reduced mass mu={reduced_mass_amu!r} must be > 0 amu")
    if not np.isfinite(static) or static < 0:
        raise XAFSConfigError(
            "FIT", f"sigma2_static={sigma2_static!r} cannot be negative")
    x = theta / (2.0 * T)
    thermal = (HBAR2_OVER_2KB / (mu * theta)) / np.tanh(x)
    return float(static + thermal)


def profile_chi2_contour(fit_func, x_name: str, y_name: str,
                         x_values, y_values, fixed: dict | None = None,
                         sigma_levels=(2.30, 6.18, 11.83)) -> dict:
    """B12-1: Evaluate a 2D χ² profile scan for diagnostic contour plots.

    Calls ``fit_func(**params)`` over the ``x_name x y_name`` grid with remaining parameters held at ``fixed``. ``fit_func`` may return a scalar χ², a ``FitResult``, or a ``(chi2, ...)`` tuple. ``levels`` specifies Δχ² offsets relative to the minimum (2D 1σ/2σ/3σ ≈ 2.30 / 6.18 / 11.83).
    """
    xv = np.asarray(x_values, dtype=float)
    yv = np.asarray(y_values, dtype=float)
    if xv.ndim != 1 or yv.ndim != 1 or xv.size < 2 or yv.size < 2:
        raise XAFSConfigError("PROFILE", "x_values/y_values must be 1D with at least 2 points")
    fixed = dict(fixed or {})
    grid = np.full((yv.size, xv.size), np.nan, dtype=float)
    for iy, yv_i in enumerate(yv):
        for ix, xv_i in enumerate(xv):
            params = dict(fixed)
            params[x_name] = float(xv_i)
            params[y_name] = float(yv_i)
            try:
                res = fit_func(**params)
            except Exception:
                continue
            if hasattr(res, "chi_square"):
                val = res.chi_square
            elif isinstance(res, (tuple, list)):
                val = res[0]
            else:
                val = res
            try:
                grid[iy, ix] = float(val)
            except (TypeError, ValueError):
                grid[iy, ix] = np.nan
    finite = grid[np.isfinite(grid)]
    levels = ([float(np.min(finite) + d) for d in sigma_levels]
              if finite.size else [])
    return {"x": xv, "y": yv, "chi2_grid": grid,
            "min_chi2": float(np.min(finite)) if finite.size else None,
            "levels": levels, "delta_chi2": list(sigma_levels)}
