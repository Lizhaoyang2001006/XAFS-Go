# -*- coding: utf-8 -*-
"""xafs_core.py - Shared foundation layer.
=========================================
Contains only three things: physical constants, exception hierarchy, and immutable
inter-stage data structures. Contains zero computation and imports no business modules,
keeping ``athena``, ``artemis``, and ``larch_wt`` mutually independent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ================================================================

# ================================================================


#   k = sqrt(2 m_e (E - E0) / ħ²) = sqrt(K2 * (E - E0))
#   2 m_e / ħ² = 0.2624685 Å⁻² eV⁻¹
K2 = 0.2624685


K_COEFF = float(np.sqrt(K2))


EDGE_ENERGY = {
    ("Ti", "K"): 4966.0, ("V", "K"): 5465.0, ("Cr", "K"): 5989.0,
    ("Mn", "K"): 6539.0, ("Fe", "K"): 7112.0, ("Co", "K"): 7709.0,
    ("Ni", "K"): 8333.0, ("Cu", "K"): 8979.0, ("Zn", "K"): 9659.0,
    ("Mo", "K"): 20000.0, ("Pt", "L3"): 11564.0,
}


# ================================================================

# ================================================================

class XAFSError(Exception):
    """Base exception for expected processing errors; carries the failing stage name."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        self.message = message
        super().__init__(f"[{stage}] {message}")


class XAFSDataError(XAFSError):
    """Raised when input data are invalid (wrong column roles, tiny edge step, failed normalization, etc.)."""


class XAFSConfigError(XAFSError):
    """Raised when invocation parameters are invalid (unknown method, out-of-range manual values, etc.)."""


# ================================================================

# ================================================================
#



@dataclass
class RawScan:
    """S1 parser output: raw intensity measurements for a single scan."""
    energy: np.ndarray                 # eV
    i0: Optional[np.ndarray] = None
    it: Optional[np.ndarray] = None
    ifluor: Optional[np.ndarray] = None
    iref: Optional[np.ndarray] = None
    dtime: Optional[np.ndarray] = None
    mu: Optional[np.ndarray] = None
    sigma_mu: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)
    _measurement_identity: tuple | None = field(default=None, init=False,
                                               repr=False, compare=False)

    def __len__(self):
        return len(self.energy)


@dataclass
class NormalizedScan:
    """S3 normalization output."""
    energy: np.ndarray
    mu: np.ndarray
    mu_norm: np.ndarray
    pre_edge_line: np.ndarray
    edge_step: float
    plateau: float
    e0: float
    flattened: Optional[np.ndarray] = None


    engine: str = "larch"              # B10-1: larch / native / mback
    mback: Optional[dict] = None


@dataclass
class ChiK:
    """S4 background-subtraction output: k-space EXAFS oscillation signal.

        Length contract (common pitfall):
            ``k`` / ``chi``              k-space arrays of equal length;
            ``background`` / ``mu_norm`` remain on the **energy grid** (length equals S3
                                         ``NormalizedScan.energy``, not ``len(k)``).
        Downstream consumers needing μ(E) on the k axis must first resample onto E(k).
    """
    k: np.ndarray                      # Å⁻¹
    chi: np.ndarray
    background: np.ndarray
    mu_norm: np.ndarray
    rbkg: float
    chi_std_used: bool = False
    clamp_lo: Optional[float] = None
    clamp_hi: Optional[float] = None


@dataclass
class FourierTransform:
    """S5 Fourier transform output."""
    r: np.ndarray                      # Å
    chi_r: np.ndarray
    kmin: float
    kmax: float
    kweight: int
    dk: float

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.chi_r)

    @property
    def real(self) -> np.ndarray:
        return self.chi_r.real

    @property
    def imag(self) -> np.ndarray:
        return self.chi_r.imag


@dataclass
class BackFourierTransform:
    """S5b inverse Fourier transform output: R-window filtered spectrum transformed back to q space.

        Fields:
            q         : Å⁻¹, q grid from ``larch.xafs.xftr``
            chi_q     : complex χ(q) (chiq_re + 1j·chiq_im)
            rmin/rmax : filtering window (Å)
            dr        : Hanning transition width of the R window (Å)
            r_window  : window array aligned with the forward FT R grid (for diagnostics overlays)
    """
    q: np.ndarray
    chi_q: np.ndarray
    rmin: float
    rmax: float
    dr: float
    r_window: np.ndarray

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.chi_q)

    @property
    def real(self) -> np.ndarray:
        return self.chi_q.real

    @property
    def imag(self) -> np.ndarray:
        return self.chi_q.imag

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.chi_q)


@dataclass
class WaveletMap:
    """S6 wavelet transform output: 2D magnitude map plus optional complex matrix.

        ``complex_map`` has the exact same shape as ``magnitude``. When ``normalize=True``,
        both are scaled by the same peak so ``np.abs(complex_map) == magnitude`` pointwise.
        Storing magnitude alone would miss antiphase (π-shifted) model mismatches (see B5-1).
    """
    k_centers: np.ndarray
    r: np.ndarray                      # Å
    magnitude: np.ndarray
    sigma: float
    complex_map: np.ndarray | None = None

    @property
    def phase(self) -> np.ndarray | None:
        """Phase angle arg W(R, k) in radians; returns ``None`` when no complex matrix is stored."""
        return None if self.complex_map is None else np.angle(self.complex_map)


@dataclass
class PathFit:
    """Fitted parameters for a single scattering path."""
    label: str
    reff: float
    degeneracy: float
    delta_r: float
    delta_r_err: float
    sigma2: float                      # Å²
    sigma2_err: float
    n_err: Optional[float] = None
    c3: Optional[float] = None
    c3_err: Optional[float] = None
    c3_at_bound: bool = False

    c4: Optional[float] = None
    c4_err: Optional[float] = None
    c4_at_bound: bool = False

    sigma2_at_bound: bool = False


    nleg: int = 2
    ms_parent: str | None = None
    scatterer: str = ""

    @property
    def r(self) -> float:
        return self.reff + self.delta_r


@dataclass
class FitResult:
    """S7 fit summary."""
    paths: list
    s02: float
    delta_e0: float
    delta_e0_err: float
    r_factor: float
    n_independent: float               # N_idp
    n_variables: int
    kmin: float
    kmax: float
    rmin: float
    rmax: float
    s02_err: float | None = None
    mixture_weights: list | None = None
                                         # [{"group", "weight", "weight_err"}, ...]

    parameter_names: list | None = None
    correlation: np.ndarray | None = None

    sigma2_groups: list | None = None

    sigma2_group_names: list | None = None
    kweights: tuple | None = None

    r_factors_by_kweight: dict | None = None
    epsilon_r: float | None = None
    chi_square: float | None = None
    reduced_chi_square: float | None = None  # χ²_ν = χ² / max(N_idp − N_var, 1)
    lattice_strain: float | None = None

    lattice_strain_err: float | None = None
    model_r: np.ndarray | None = None
    model_chi_r: np.ndarray | None = None
    model_k: np.ndarray | None = None
    model_k_grid: np.ndarray | None = None
    aic: float | None = None
    bic: float | None = None
    bvs: float | None = None
    bvs_target: float | None = None
    bvs_chi2: float | None = None        # B11-2: ((BVS-target)/sigma)²
    fit_space: str = "r"                 # B11-3: r / q / wt
    jac_rank: int | None = None

    rank_deficient: bool = False

    nidp_scale_factor: float | None = None
    optimizer_success: bool = True
    optimizer_status: int | str | None = None
    optimizer_message: str = ""
    optimizer_nfev: int | None = None

    @property
    def overfit(self) -> bool:
        """[Implements: EQ-04] Return True if the fit is overfit (N_var ≥ N_idp, Stern rule N_idp = 2ΔkΔR/π without +2; strict constraint requires N_var < N_idp, equality is also rejected)."""
        return self.n_variables >= self.n_independent


@dataclass
class PipelineResult:
    """End-to-end output of ``run_xafs.process_sample``: S1-S6 stage objects plus key results.
        Replaces plain dicts so misspelled field accesses fail immediately at import/runtime.
    """
    scans: list
    merged: RawScan
    e0: dict
    norm: NormalizedScan
    rbkg: dict
    chi_k: ChiK
    ft: FourierTransform
    wt: WaveletMap
    r1: float
    r_wt: float
    k_wt: float
    absorber_symbol: Optional[str] = None
    outdir: Optional[Path] = None
    stem: str = ""
    rbkg_table: list = field(default_factory=list)
    self_absorption: Optional[dict] = None
    structure: Optional[dict] = None
    fit: Optional[dict] = None
    xanes_features: dict = field(default_factory=dict)
    snr: Optional[dict] = None
    xanes_cross_check: Optional[dict] = None
    chi_q: Optional[BackFourierTransform] = None
    data_sha256: str = ""
    kmax_clamp: Optional[dict] = None
    audit: Optional[dict] = None
    lcf: Optional[dict] = None
    alignment: Optional[dict] = None
