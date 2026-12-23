# -*- coding: utf-8 -*-
"""regression_test.py - Lightweight contract regression suite for XAFS pipeline fixes.
================================================================================
Covers only contracts that previously failed and are prone to regression, rather
than full end-to-end performance benchmarks:

    1. ChiK length contract: k and chi have equal length; background and mu_norm stay on the energy grid.
    2. theory_chi nleg filter: multiple-scattering paths (nleg > 4) are excluded from fingerprint theory spectra.
    3. indistinguishable excludes the top-ranked candidate itself.
    4. WT matrix orientation: (len(k_centers), len(r)).
    5. strict gate: Fe foil plateau 0.79 -> rejected under strict, degraded under --no-strict.
    6. S7 motif path: lepidocrocite -> multi-shell Fe-O/Fe-Fe CN.
    7. S7 L1 path: goethite (out-of-library) -> first shell only without claiming full structure.
    8. Magnetite multi-site: magnetite_mixed joint model -> confident full coverage.
    9. Mixture shell selection: Fe-O@1.89 (1/3 x 4) and Fe-O@2.06 (2/3 x 6) remain unmerged.
    10. vary_s02 synthetic round-trip: fixed N with free S0^2 recovers ground truth (calibration prerequisite).
    11. L1 ligand-aware peak picking: Pt-Cl avoids low-R white-line artifact peaks (ligand=Cl).
    12. L1 long-bond window: Pt-Pt at 2.77 Å is not truncated by rmax=2.3 Å (previously caused Rf=1.0 false failure).
    13. Mixture phase-fraction recovery: magnetite tet/oct first-shell 0.25/0.75 synthetic spectrum.
    14. Fluorescence self-absorption gate: Δμ ≥ 1.0 disables CN without affecting transmission mode.
    15. Booth self-absorption inversion: Eq. 2 forward -> Eq. 4 recovery (thin/thick limits).
    16. Booth full-chain synthesis: experimental μ -> forward fluorescence -> normalization/autobk -> correction.
    17. WT localization anchored to FT peak: prevents jumping between shell branches before/after self-absorption correction.
    18. Shared σ² groups: multiple paths share one σ² variable (Artemis-style constraint).
    19. Dynamic CN systematic error budget scaled by fit conditions (no longer fixed at ±30%).
    20. HTML report: inline images with strong correlations and unreliable entries highlighted in red.
    21. Unknown config file extension raises a clean ValueError (p.suffix regression).
    22. Hanning window contract: 0 at endpoints, 1 on plateau, aligned between browser FT and pipeline.
    23. WT sweep: all 9 (σ, kweight) sets anchored within ±0.5 Å of the first FT peak; CSV/figure export succeeds.
    24. Interactive window HTML: embedded χ(k), complete sliders, recommended window within r1 ± 0.15 Å.
    25. Multi-k-weight joint fit: three-branch R-factor, stable first-shell bond length, unchanged N_idp.
    26. Back-FT: monotonic q axis, non-negative envelope, Re χ(q) in phase with k²χ.
    27. NiO collinear MS: nleg > 2 selected, variable count unchanged, ΔR scaled by reff_ratio.
    28. XANES flattened plateau ≈ 1; synthetic neck double-step detection and E0 jump risk.
    29. LCF three-endmember weight recovery; top 3 PCA components explain >99.9% variance.
    30. Dead-time paralyzable/non-paralyzable formulas; despike vs. deglitch on an 8-point-wide glitch.
    31. WT shell slices: Fe-Fe k_peak exceeds Fe-O by ≥0.8 Å⁻¹; model WT residual R < 0.15.
    32. Positive ε_R / χ²_ν; two-shell vs. single-shell F-test confidence > 0.95.
    33. C3 synthetic recovery: truth within ±5e-5; automatic downgrade without crash when N_idp is insufficient.

Phase II (B5-B8) added 9 contracts:
    - Complex wavelet: antiphase χ gives complex_r_factor=4.0 and magnitude residual=0.0.
    - Theoretical elemental k_peak ruler: O < Cl < Fe and shifts left with increasing σ².
    - Multi-scan merge: MAD outlier rejection, σ_μ propagation, bitwise compatibility with default mean.
    - XANES fluorescence self-absorption: Tröger inversion recovers white line/LCF with denominator explosion guard.
    - Pre-edge Pseudo-Voigt: doublet centroid error < 0.15 eV, synchronized with indicators table.
    - Isotropic lattice constraint: M ΔR values -> 1 α; experimental NiO honestly downgraded.
    - Partial-occupancy CIF: co-site merging and degeneracy scaled by occupancy (6 x 0.75 = 4.5).
    - C4 recovery + non-Gaussian g(R): area=N and positive-skew tail criterion.
    - Multi-dataset joint fit: 5 global variables, variable-temperature Einstein σ²(T) recovery.

Phase III (B9-B12) added 15 contracts:
    - 17-key config file activation; C4 N_idp downgrade and g(R) export.
    - σ_μ persistence/SNR gate; auto-attached WT elemental ruler and L3 white-line area.
    - .prj round-trip and MCA bad-channel rejection; MBACK short-window normalization.
    - AUTOBK chi_std/clamp; SPOIL + MCR-ALS blind spectral unmixing.
    - Phase-corrected FT/WT; heteronuclear co-site dual branch; correlated Debye; BVS soft restraint.
    - R/q/WT multi-space fitting; dual-edge ΔE0 grouping + AIC/BIC; SAC/DAC cluster builder.

P4+ additions:
    - T7 multi-element summary report: automatic per-element routing, side-by-side results, no Top-1 recommendation.
    - T8 XANES-EXAFS soft check: emits warnings only without altering cn_reliable.
    - P5-A T5 calibration artifact integrity / --only incremental merge / --s02-from-t5 provenance.
    - P5-B Mo two-shell bcc calibration / Ce σ²-at-bound and normalization-artifact rejection.
    - P5-C fixed COD IDs completing 18 common phases / gap-free coverage.
    - P5-prep standard-spectrum quarantine pool / 5 failed elements frozen under gate.

Currently covers 135 contract regressions (B1-1 through B20-1, plus P0a-P4
formal CN contracts, P4+ CIF crawler/conditional CN/T7/T8/P5-A/P5-B/P5-C/P5-prep
contracts, and Fe chemical-state S₀² multi-state contracts).

Run:
    python regression_test.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: E402,F401

from tests.test_io_config import IOConfigTests  # noqa: E402
from tests.test_preprocess import PreprocessTests  # noqa: E402
from tests.test_motifs_cif import MotifsCIFTests  # noqa: E402
from tests.test_fitting_cn import FittingCNTests  # noqa: E402
from tests.test_pipeline_report import PipelineReportTests  # noqa: E402


class RegressionTest(IOConfigTests, PreprocessTests, MotifsCIFTests, FittingCNTests, PipelineReportTests, unittest.TestCase):
    """Aggregated test runner: all test methods are provided by mixins under tests/ (199 tests total)."""


if __name__ == "__main__":


    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RegressionTest)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
