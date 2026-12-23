# -*- coding: utf-8 -*-
"""larch_wt.py -- Stage 6: Continuous wavelet transform (CWT) for EXAFS.

Implemented directly because ``larch.xafs`` provides no wavelet transform:

    W(R, k) = ∫ χ(k') · k'^n · g((k' - k)/σ) · e^{-2ik'R} dk'
    g(u) = (1/√σ) · exp(-u²/2)   (zero-carrier Gaussian envelope)

A zero-carrier envelope keeps the R axis strictly aligned with |χ(R)| (0.00 Å shift on synthetic signals), avoiding the mirrored R_wt = k₀/(2σ) - R₀ artifact of classic carrier-modulated Morlet wavelets. Use σ ≥ 1.5 Å⁻¹ to resolve adjacent shells; smaller σ merges neighbors at the cost of narrowing the usable k_c interval to [kmin + σ, kmax - σ].

Dependency order: core <- io <- athena <- larch_wt (does not import artemis).
"""
from __future__ import annotations

import numpy as np

from xafs_core import ChiK, WaveletMap, XAFSConfigError


def morlet_envelope(u, sigma: float):
    """Evaluate the zero-carrier Gaussian envelope g(u) = (1/√σ)·exp(-u²/2) with u = (k' - k)/σ."""
    return np.exp(-0.5 * u ** 2) / np.sqrt(sigma)


def continuous_wavelet_transform(chi_k: ChiK, sigma: float = 1.5,
                                 kmin: float = 3.0, kmax: float = 14.0,
                                 kweight: int = 2, rmax: float = 4.0,
                                 dk: float = 0.1,
                                 normalize: bool = True,
                                 phase_correct=None) -> WaveletMap:
    """Compute the 2D continuous wavelet transform magnitude |W(R, k)|.

    Args:
        chi_k: Output of ``athena.extract_chi_k``.
        sigma: Envelope width in Å⁻¹ (≥ 1.5 recommended to resolve neighboring shells).
        kmin / kmax: Wavelet analysis k limits (Å⁻¹).
        rmax: Upper limit of the R axis (Å).
        normalize: If True (default), normalize peak magnitude to 1 for display; set False to preserve raw amplitude for cross-map comparison across k-weights or σ values.
        phase_correct: Optional B11-1 total FEFF phase shift φ_tot(k) (matching chi_k.k length). Multiplies by e^{-iφ} before transformation so peaks shift from apparent R to true Reff; None preserves bit-identical legacy results.

    Returns:
        WaveletMap with ``magnitude`` shaped ``(len(k_centers), len(r))``.
    """
    k_arr = np.asarray(chi_k.k, dtype=float)
    chi_arr = np.asarray(chi_k.chi, dtype=float)
    if k_arr.ndim != 1 or chi_arr.shape != k_arr.shape or k_arr.size < 2:
        raise XAFSConfigError("WT", "chi_k k/chi must be equal-length 1D arrays (at least 2 points)")
    if not (np.all(np.isfinite(k_arr)) and np.all(np.isfinite(chi_arr))):
        raise XAFSConfigError("WT", "chi_k k or chi contains non-finite values (NaN/Inf)")
    if not np.isfinite(dk) or dk <= 0:
        raise XAFSConfigError("WT", f"dk={dk} must be finite and positive")
    if not np.isfinite(rmax) or rmax < 0:
        raise XAFSConfigError("WT", f"rmax={rmax} must be finite and non-negative")


    kmax = min(kmax, float(np.max(chi_k.k)))

    if sigma < 1.0:
        raise XAFSConfigError(
            "WT", f"sigma={sigma} is too small and adjacent shells merge; sigma >= 1.2 is recommended")



    target = np.arange(0.0, kmax + 1.5, dk)
    chi_resampled = np.zeros_like(target)
    inside = (target >= kmin) & (target <= kmax)
    chi_resampled[inside] = np.interp(target[inside], chi_k.k, chi_k.chi)



    if phase_correct is not None:
        phi = np.asarray(phase_correct, dtype=float)
        if phi.ndim != 1:
            raise XAFSConfigError("WT", "phase_correct must be a 1D array")
        if phi.size == np.asarray(chi_k.k).size:
            phi_t = np.interp(target, np.asarray(chi_k.k), phi)
        elif phi.size == target.size:
            phi_t = phi
        else:
            raise XAFSConfigError(
                "WT", f"phase_correct length {phi.size} does not match k grid "
                      f"{np.asarray(chi_k.k).size}")
        if not np.all(np.isfinite(phi_t)):
            raise XAFSConfigError("WT", "phase_correct contains non-finite values")
        chi_resampled = chi_resampled * np.exp(-1j * phi_t)

    ramp = max(int(1.0 / dk), 1)
    taper = np.ones_like(target)
    taper[:ramp] = 0.5 * (1 - np.cos(np.pi * np.arange(ramp) / ramp))
    taper[-ramp:] = taper[:ramp][::-1]
    weighted = chi_resampled * target ** kweight * taper


    k_centers = np.arange(kmin + sigma, kmax - sigma + 1e-9, dk)



    if k_centers.size == 0:
        raise XAFSConfigError(
            "WT", f"k window [{kmin:.2f}, {kmax:.2f}] A^-1 is narrower than 2 sigma="
                  f"{2 * sigma:.2f}; cannot place a complete sliding-window centre; "
                  "increase kmax, decrease kmin, or reduce sigma")
    r_grid = np.arange(0.0, rmax + 1e-9, 0.02)

    wave_map = np.zeros((len(k_centers), len(r_grid)))
    c_map = np.zeros((len(k_centers), len(r_grid)), dtype=complex)
    fourier_kernel = np.exp(-2j * np.outer(r_grid, target))
    for i, kc in enumerate(k_centers):
        u = (target - kc) / sigma
        envelope = morlet_envelope(u, sigma)
        transform = fourier_kernel @ (weighted * envelope)
        c_row = transform * dk
        c_map[i, :] = c_row
        wave_map[i, :] = np.abs(c_row)

    peak = wave_map.max()
    if normalize and peak > 0:


        wave_map = wave_map / peak
        c_map = c_map / peak

    return WaveletMap(k_centers=k_centers, r=r_grid,
                      magnitude=wave_map, sigma=float(sigma),
                      complex_map=c_map)


def locate_shell(wave_map: WaveletMap, r_lo: float, r_hi: float):
    """Find the strongest WT response inside the specified R window, returning (k, R, relative_intensity).

    When multiple shell branches fall in the same window (e.g., Fe-O near 1.4 Å and Fe-Fe near 2.7 Å in Fe₃O₄), argmax can jump between branches; prefer ``locate_shell_near`` anchored to an FT peak for cross-sample comparisons.
    """
    columns = (wave_map.r >= r_lo) & (wave_map.r <= r_hi)
    if not columns.any():
        raise XAFSConfigError("WT", f"No data points in R window [{r_lo},{r_hi}]")
    sub = wave_map.magnitude[:, columns]
    i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return (float(wave_map.k_centers[i]),
            float(wave_map.r[columns][j]),
            float(sub[i, j]))


def extract_k_profile(wave_map: WaveletMap, r_center: float,
                      half_width: float = 0.25) -> dict:
    """Extract the 1D wavelet envelope slice |W(k; R_i)| at a target shell distance R_i.

    Clarifies which photoelectron k range dominates a shell (e.g., M-O ≈ 4-5 Å⁻¹, 3d M-M ≈ 6.5-8.5 Å⁻¹, heavy M-M > 9 Å⁻¹) and detects bimodal overlap of distinct scatterers within one R window.

    Returns:
        Dict containing ``k``, ``ridge_profile``, ``slice_profile``, ``r_track`` (R of maximum magnitude at each k), ``k_peak``, ``r_peak``, ``slice_r``, and bimodal-interference flags (``bimodal``, ``k_secondary``, ``secondary_ratio``, ``peak_separation``; flagged when secondary ≥ 20% of primary and separation ≥ 1.5 Å⁻¹).
    """
    if not np.isfinite(r_center):
        raise XAFSConfigError("WT", f"r_center={r_center} is non-finite")
    if not np.isfinite(half_width) or half_width <= 0:
        raise XAFSConfigError("WT", f"half_width={half_width} must be > 0")

    r = np.asarray(wave_map.r, dtype=float)
    mag = np.asarray(wave_map.magnitude, dtype=float)
    k = np.asarray(wave_map.k_centers, dtype=float)
    if mag.shape != (len(k), len(r)):
        raise XAFSConfigError(
            "WT", f"magnitude shape {mag.shape} does not match k x R grid "
                  f"({len(k)}, {len(r)})")

    lo, hi = float(r_center) - float(half_width), float(r_center) + float(half_width)
    cols = np.flatnonzero((r >= lo) & (r <= hi))
    if cols.size == 0:
        raise XAFSConfigError(
            "WT", f"No WT grid points in R window [{lo:.2f}, {hi:.2f}] A")

    sub = mag[:, cols]
    ridge = sub.max(axis=1)
    ridge_cols = np.argmax(sub, axis=1)
    r_track = r[cols][ridge_cols]
    idx_center = int(np.argmin(np.abs(r - float(r_center))))




    complex_map = getattr(wave_map, "complex_map", None)
    if complex_map is not None:
        c_map = np.asarray(complex_map)
        phase_ridge = np.angle(c_map[np.arange(len(k)), cols[ridge_cols]])
        phase_slice = np.angle(c_map[:, idx_center]).copy()
    else:
        phase_ridge = None
        phase_slice = None

    i_peak = int(np.argmax(ridge))
    k_peak = float(k[i_peak])
    peak_amp = float(ridge[i_peak])



    bimodal = False
    k_secondary = None
    secondary_ratio = 0.0
    separation = 0.0
    beat_node_phase_jump = 0.0
    if peak_amp > 0 and len(ridge) >= 7:
        from scipy.signal import find_peaks

        try:
            from scipy.ndimage import gaussian_filter1d
            smooth = gaussian_filter1d(ridge, sigma=1.0)
        except Exception:
            smooth = ridge
        dk = float(np.median(np.diff(k))) if len(k) > 1 else 0.1
        peaks, props = find_peaks(
            smooth, prominence=max(0.03 * peak_amp, 1e-12),
            distance=max(1, int(round(1.0 / max(dk, 1e-6)))))
        if len(peaks) >= 2:
            order = sorted(peaks, key=lambda p: smooth[p], reverse=True)
            p_main, p_second = int(order[0]), int(order[1])
            h_main, h_second = float(smooth[p_main]), float(smooth[p_second])
            if h_second >= 0.20 * h_main:
                sep = abs(float(k[p_main]) - float(k[p_second]))
                if sep >= 1.5:
                    bimodal = True
                    k_secondary = float(k[p_second])
                    secondary_ratio = (h_second / h_main) if h_main > 0 else 0.0
                    separation = sep


                    if phase_ridge is not None:
                        lo_i, hi_i = sorted((p_main, p_second))
                        valley = lo_i + int(np.argmin(ridge[lo_i:hi_i + 1]))
                        a = max(0, valley - 2)
                        b = min(len(k), valley + 3)
                        if b - a >= 2:
                            ph = np.unwrap(phase_ridge[a:b])
                            beat_node_phase_jump = float(
                                np.max(np.abs(np.diff(ph))))

    return {
        "k": k,
        "r_center": float(r_center),
        "r_lo": lo,
        "r_hi": hi,
        "ridge_profile": ridge,
        "slice_profile": mag[:, idx_center].copy(),
        "phase_ridge": phase_ridge,
        "phase_slice": phase_slice,
        "r_track": r_track,
        "slice_r": float(r[idx_center]),
        "k_peak": k_peak,
        "k_peak_slice": float(k[int(np.argmax(mag[:, idx_center]))]),
        "r_peak": float(r_track[i_peak]),
        "peak_amplitude": peak_amp,
        "bimodal": bool(bimodal),
        "k_secondary": k_secondary,
        "secondary_ratio": float(secondary_ratio),
        "peak_separation": float(separation),
        "beat_node_phase_jump": float(beat_node_phase_jump),
    }


def compute_model_wt_residual(chi_k_data: ChiK, model_k: np.ndarray,
                              sigma: float = 1.5, kmin: float = 3.0,
                              kmax: float = 12.0, kweight: int = 2,
                              rmax: float = 4.0) -> dict:
    """Compute the 2D WT magnitude residual between experiment and model using identical transform parameters.

    Both maps use ``(sigma, kmin, kmax, kweight, rmax, normalize=False)``, are divided by ``wt_data.magnitude.max()``, and yield:
        R-factor_WT = Σ(|W_data| - |W_model|)² / Σ|W_data|²

    Returns:
        Dict with ``wt_data``, ``wt_model``, ``residual_map``, ``r_factor``, and ``scale``.
    """
    model_k = np.asarray(model_k, dtype=float)
    k_data = np.asarray(chi_k_data.k, dtype=float)
    if model_k.shape != k_data.shape:
        if model_k.size == k_data.size:
            model_k = model_k.reshape(k_data.shape)
        else:
            raise XAFSConfigError(
                "WT", f"model_k length {model_k.size} does not match data k grid "
                      f"{k_data.size}")
    if not np.all(np.isfinite(model_k)):
        raise XAFSConfigError("WT", "model_k contains non-finite values")

    model_ck = ChiK(
        k=k_data,
        chi=model_k,
        background=np.asarray(chi_k_data.background, dtype=float),
        mu_norm=np.asarray(chi_k_data.mu_norm, dtype=float),
        rbkg=float(getattr(chi_k_data, "rbkg", 0.0)),
    )

    wt_data = continuous_wavelet_transform(
        chi_k_data, sigma=float(sigma), kmin=float(kmin),
        kmax=float(kmax), kweight=int(kweight), rmax=float(rmax),
        normalize=False)
    wt_model = continuous_wavelet_transform(
        model_ck, sigma=float(sigma), kmin=float(kmin),
        kmax=float(kmax), kweight=int(kweight), rmax=float(rmax),
        normalize=False)

    scale = float(wt_data.magnitude.max())
    if not np.isfinite(scale) or scale <= 0:
        raise XAFSConfigError("WT", "Experimental WT peak is zero; cannot normalize residual")
    data_n = wt_data.magnitude / scale
    model_n = wt_model.magnitude / scale
    residual = data_n - model_n
    denom = float(np.sum(data_n ** 2))
    r_2d = (float(np.sum(residual ** 2) / denom) if denom > 0 else float("inf"))


    data_c = getattr(wt_data, "complex_map", None)
    model_c = getattr(wt_model, "complex_map", None)
    if data_c is not None and model_c is not None:
        diff_c = np.asarray(data_c) - np.asarray(model_c)
        complex_residual_map = np.abs(diff_c) / scale
        denom_c = float(np.sum(np.abs(data_c) ** 2))
        complex_r = (float(np.sum(np.abs(diff_c) ** 2) / denom_c)
                     if denom_c > 0 else float("inf"))
    else:
        complex_residual_map = None
        complex_r = None

    return {
        "wt_data": wt_data,
        "wt_model": wt_model,
        "residual_map": residual,
        "complex_residual_map": complex_residual_map,
        "normalized_data": data_n,
        "normalized_model": model_n,
        "scale": scale,
        "r_factor": r_2d,
        "complex_r_factor": complex_r,
        "sigma": float(sigma),
        "kmin": float(kmin),
        "kmax": float(kmax),
        "kweight": int(kweight),
        "rmax": float(rmax),
    }


def locate_shell_near(wave_map: WaveletMap, r_center: float,
                      half_width: float = 0.5, r_floor: float = 0.8):
    """Locate the WT maximum inside a narrow window r_center ± half_width anchored to an FT peak.

    Prevents argmax from jumping between competing shell branches when broad windows encompass similar-intensity peaks (e.g., Fe-O vs Fe-Fe in Fe₃O₄ after amplitude rescaling).

    Args:
        r_center: FT peak position (Å).
        half_width: Half-window width (Å, default 0.5 to cover σ = 1.5 resolution).
        r_floor: Lower R cutoff to avoid residual low-R background artifacts.
    """
    if not np.isfinite(r_center):
        raise XAFSConfigError("WT", f"r_center={r_center} is non-finite")
    if half_width <= 0:
        raise XAFSConfigError("WT", f"half_width={half_width} must be > 0")
    r_lo = max(float(r_floor), float(r_center) - float(half_width))
    r_hi = float(r_center) + float(half_width)
    return locate_shell(wave_map, r_lo, r_hi)


# ================================================================

# ================================================================

if __name__ == "__main__":
    import sys
    from pathlib import Path
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import athena
    from xafs_io import read_scan

    target = (Path(__file__).resolve().parents[3] / "data" / "tutorial_data" /
              "02_Fe_standards" / "Fe_lepidocrocite.000")
    scan = read_scan(target)
    e0 = athena.determine_e0(scan)["e0_sample"]
    norm = athena.normalize_absorption(scan, e0)
    chi_k = athena.extract_chi_k(norm, rbkg=1.20)

    wave_map = continuous_wavelet_transform(chi_k, sigma=1.5, kmax=14.0)
    k_o, r_o, amp_o = locate_shell(wave_map, 1.0, 2.0)
    k_f, r_f, amp_f = locate_shell(wave_map, 2.2, 3.3)
    print(f"WT grid       : {wave_map.magnitude.shape[0]} k x {wave_map.magnitude.shape[1]} R")
    print(f"First-shell max: k={k_o:.1f} A^-1, R={r_o:.2f} A, relative intensity={amp_o:.2f}")
    print(f"Second-shell max: k={k_f:.1f} A^-1, R={r_f:.2f} A, relative intensity={amp_f:.2f}")
