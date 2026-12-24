# PHYSICS_SPEC.md - White-Box Physical Models, Equations, and Units

> This file is the single source of truth for physical formulas, sign conventions, and units in XAFS-Go. Functions implementing these equations must carry an `[Implements: EQ-XX]` docstring anchor and remain consistent with [AGENTS.md](./AGENTS.md).

## 1. Units

Unless a specific equation says otherwise:

- Energy E and E0: eV;
- Photoelectron wavevector k: inverse angstrom (A^-1);
- Distances R and effective path length R_eff: angstrom (A);
- Nanoparticle input `diameter_nm`: nm; convert to angstrom before using dimensionless ratios: `d_A = 10 * d_nm`;
- Debye-Waller factors sigma^2: A^2;
- Third/fourth cumulants C3/C4: A^3/A^4;
- Geometric angles: degrees; scattering phase: radians.

## 2. Equations and implementation anchors

### [EQ-01] Photoelectron wavevector

```text
k = sqrt( (2 m_e / hbar^2) (E - E0) ) = sqrt( K2 (E - E0) )
K2 = 0.2624685 A^-2 eV^-1
```

A real positive k is defined only for E > E0. For E <= E0, return k = 0; never return a complex number or NaN.

Implementation: `src/xafs/domain/xafs_core.py::K2` and `src/xafs/adapters/athena_bkg_ft.py::wave_number`.

### [EQ-02] Standard multi-path EXAFS equation

```text
chi(k) = sum_j [ N_j S0^2 F_j(k) / (k R_j^2) ]
         * exp(-2 k^2 sigma_j^2)
         * exp(-2 R_j / lambda(k))
         * sin(2 k R_j + phi_j(k))
R_j = R_eff,j + Delta R_j
```

S0^2 and coordination number N_j are independent quantities and must not be silently merged. The Debye-Waller exponent is `-2 k^2 sigma_j^2`; the phase sign is `+sin(2 k R_j + phi_j(k))`.

Implementation: `src/xafs/adapters/artemis_stats.py::exafs_model_k`.

### [EQ-03] Forward Fourier transform and Hanning-window convention

```text
chi_tilde(R) = F{ k^w chi(k) * W_Hanning(k) * exp(-i phi_tot(k)) }
               using exp(-i 2 k R)
```

Normalization, uniform k-grid resampling (`Delta k_grid = 0.05 A^-1`), and endpoints follow `larch.xafs.xftf`. The phase factor contains `2`, not `2*pi`. Only apply phase correction when `phase_correct=phi_tot(k)` is explicitly available. Otherwise an |chi(R)| peak is an uncorrected apparent distance and is usually 0.3-0.5 A shorter than the fitted true bond length. Reports must not mix apparent FT peaks with fitted R.

Implementation: `src/xafs/adapters/athena_bkg_ft.py::ft_to_r_space`.

### [EQ-04] Stern / IFEFFIT independent points and overfitting gate

```text
N_idp = 2 (k_max - k_min) (R_max - R_min) / pi
```

Use the IFEFFIT/larch/Artemis convention with no additional +2. The hard rule is `N_var < N_idp`; if violated, reject or truncate higher shells. The redundancy warning is `N_var <= (2/3) N_idp`. Grid-oversampling corrections multiply formal uncertainties by `nidp_scale_factor = sqrt(max(N_grid - N_var, 1) / max(N_idp - N_var, 1))`; all displayed tables, reports, gates, and primary JSON uncertainty fields use IFEFFIT `N_idp`-scaled uncertainties (`nidp_scaled_error`), while raw grid uncertainties (`*_grid`) and `nidp_scale_factor` are preserved in JSON for auditability.

Implementation: `src/xafs/adapters/artemis_stats.py::independent_points`, `src/xafs/domain/xafs_core.py::FitResult.overfit`, and `src/xafs/core/fit_shell_plan.py::select_shell_paths`.

### [EQ-05] Booth fluorescence self-absorption and transmission optical-thickness gate

In fluorescence mode (Booth and Bridges, Physica Scripta 2005), uncorrected concentrated samples with `Delta mu >= 1.0` force `cn_gate=True` and `cn_reliable=False`. When formula, thickness, density, and angle are supplied explicitly, only the k-space amplitude is corrected; phase and mu(E) are unchanged. Transmission mode is not blocked by the fluorescence `cn_gate`, but edge-step optical thickness is classified as low (<1.5), moderate ([1.5, 2.5)), or high (>=2.5).

Implementation: `src/xafs/adapters/athena_selfabs.py::booth_self_absorption` and `src/xafs/core/fit_single.py::_self_absorption_diag`.

### [EQ-06] Spherical nanoparticle coordination-number model (Calvin / Beale)

```text
N(r1, d_eff) / N_bulk = 1 - 3u/2 + u^3/2
u = r1(A) / d_eff(A),  0 < u < 1
```

Distances must be in angstrom. For a hemispherical support (`shape="hemispherical"`), the equivalent sphere diameter uses `d_eff = d_A / 2^(1/3)`. If u >= 1, raise `XAFSConfigError`.

Implementation: `src/xafs/adapters/artemis_stats.py::estimate_nanoparticle_size` and `src/xafs/core/fit_conditional_cn.py::parse_defect_model`.

### [EQ-07] Constrained multiple scattering, static splitting, and non-Gaussian thermodynamic correction

1. For the four-leg same-atom coherent return path M -> L1 -> M -> L1 -> M, the thermal displacements are fully correlated: `sigma2_MS = (R_eff / r1)^2 sigma2_1 ~= 4 sigma2_1`. For heteroatom symmetric chains and three-leg focusing paths, use `sigma2_MS = (R_eff / r1) sigma2_1`.
2. For sub-shells merged within `0.20 A`:

```text
sigma2_geom = sum_m N_m (R_eff,m - mean(R_eff))^2 / sum_m N_m
```

3. The first-order non-Gaussian thermodynamic shift uses the Bunker effective-distribution approximation with `lambda_eff = 8.0 A`:

```text
Delta R_C1 = (2 sigma2 / r0) * (1 + r0 / lambda_eff)
r_thermodynamic = r0 + Delta R_C1
```

Check Gram-Charlier negative-tail clipping (`gram_charlier_clipped`) and unimodality (`unimodal`).

Implementation: `src/xafs/core/fit_shell_plan.py::_collinear_ms_rows`, `select_shell_paths`, and `src/xafs/adapters/artemis_stats.py::reconstruct_pair_distribution`.

## 3. Qualification and protocol consistency

1. Fit health, CN reliability, formal CN, motif weights, and LCF weights are separate decisions. Under `motif_weights`, `N_eff` is not a coordination number.
2. Formal CN must inherit the main fit's data, absorber/edge, k range, k weight, fit space, S0^2, MS settings, explicit R windows, and constraint state. Automatic model-dependent shell range must be disclosed. Any non-inheritable or inconsistent protocol field rejects formal CN.
3. L1 `cn_reliable` applies only to the synthetic first-shell fit. `coverage_ok=False` is a separate structure-coverage gate that blocks formal CN and full-structure claims. LCF end-member matrices must be full-rank with condition number no greater than `1e4`; otherwise weights are unidentifiable and rejected.
4. A sub-Rayleigh or light-element near-degeneracy may be released only when an explicit constraint actually connects that path pair and the system is full-rank. Irrelevant or empty constraints do not establish physical identifiability.
5. For dinuclear catalysts and library `m2` models, a metal-metal path must have a runnable, significant Hamilton F-test and `N_M-M` larger than formal error before a dinuclear CN interpretation is retained.
6. Disclosure precedes claims. Diagnostic/rejected values must remain marked diagnostic. Formal JSON, CSV, HTML, Markdown, main figures, and summaries must derive from the same read-only qualification result.

