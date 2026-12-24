# -*- coding: utf-8 -*-
"""L0/L1/L2 analytical probe and physical invariant tests aligned with PHYSICS_SPEC.md and AGENTS.md.

Notes:
- [EQ-01], [EQ-04], [EQ-06], and [EQ-07] are pure NumPy/SciPy mathematical and gating contract tests.
- [EQ-03] `ft_to_r_space` requires real `larch.xafs.xftf` and is explicitly skipped when `larch` is unavailable (never stubbed).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import xafs  # noqa: E402,F401


def _ensure_optional_stubs() -> bool:
    """Inject minimal import placeholders only when larch/xraydb/gemmi are absent (never used to skip live probes)."""
    used_stub = False
    if "larch" not in sys.modules and importlib.util.find_spec("larch") is None:
        used_stub = True
        larch_mod = types.ModuleType("larch")
        larch_mod._is_xafs_test_stub = True
        larch_mod.Group = type("Group", (), {"__init__": lambda self, **kw: self.__dict__.update(kw)})
        larch_xafs = types.ModuleType("larch.xafs")
        larch_xafs.autobk = lambda *a, **kw: None
        larch_xafs.xftf = lambda *a, **kw: None
        larch_xafs.xftr = lambda *a, **kw: None
        larch_xafs.pre_edge = lambda *a, **kw: None
        larch_mod.xafs = larch_xafs
        sys.modules["larch"] = larch_mod
        sys.modules["larch.xafs"] = larch_xafs
    elif getattr(sys.modules.get("larch"), "_is_xafs_test_stub", False):
        used_stub = True
    if "xraydb" not in sys.modules and importlib.util.find_spec("xraydb") is None:
        used_stub = True
        xraydb_mod = types.ModuleType("xraydb")
        for fn in ("material_mu", "material_mu_components", "mu_elam", "xray_edge", "xray_line"):
            setattr(xraydb_mod, fn, lambda *a, **kw: 0.0)
        sys.modules["xraydb"] = xraydb_mod
    if "gemmi" not in sys.modules and importlib.util.find_spec("gemmi") is None:
        used_stub = True
        gemmi_mod = types.ModuleType("gemmi")
        gemmi_mod.cif = types.SimpleNamespace(read_file=lambda *a, **kw: None)
        sys.modules["gemmi"] = gemmi_mod
    return used_stub


_USED_STUBS = _ensure_optional_stubs()
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_xafs_test")

import artemis_stats  # noqa: E402
import athena_bkg_ft  # noqa: E402
import fit_conditional_cn  # noqa: E402
import fit_shell_plan  # noqa: E402
import structure_lib  # noqa: E402
from xafs_core import K2, FitResult, PathFit  # noqa: E402


class AnalyticalProbeTests(unittest.TestCase):
    """[PHYSICS_SPEC] Analytical probes and physical invariant checks."""

    def test_eq01_wave_number_analytical_and_below_edge_clamp(self):
        """[EQ-01] Clamp k to 0 for E <= E0; match sqrt(K2*(E-E0)) exactly for E > E0."""
        e0 = 7112.0
        energies = np.array([7090.0, 7112.0, 7112.0 + 100.0, 7112.0 + 400.0])
        k = athena_bkg_ft.wave_number(energies, e0=e0)
        self.assertTrue(np.all(np.isfinite(k)))
        self.assertEqual(float(k[0]), 0.0)
        self.assertEqual(float(k[1]), 0.0)
        self.assertAlmostEqual(float(k[2]), math.sqrt(K2 * 100.0), places=10)
        self.assertAlmostEqual(float(k[3]), math.sqrt(K2 * 400.0), places=10)

    def test_eq04_stern_nidp_exact_no_plus2_and_overfit_boundary(self):
        """[EQ-04] Compute N_idp strictly as 2*dk*dr/pi (no +2); enforce overfit rejection and shell truncation at the equality boundary."""
        nidp = artemis_stats.independent_points(kmin=3.0, kmax=13.0, rmin=1.0, rmax=3.0)
        self.assertAlmostEqual(nidp, 2.0 * 10.0 * 2.0 / math.pi, places=12)

        dummy_path = PathFit(
            label="Fe-O@2.00", reff=2.0, degeneracy=6.0,
            delta_r=0.0, delta_r_err=0.01, sigma2=0.005, sigma2_err=0.001,
        )

        fit_eq = FitResult(
            paths=[dummy_path], s02=0.803, delta_e0=0.0, delta_e0_err=0.5,
            r_factor=0.01, n_independent=10.0, n_variables=10,
            kmin=3.0, kmax=13.0, rmin=1.0, rmax=3.0,
        )
        self.assertTrue(fit_eq.overfit)


        p1 = SimpleNamespace(nleg=2, reff=2.00, degen=6.0,
                             geom=[["Fe", 0, 0, 0, 0, 0, 0], ["O", 1, 0, 0, 2.0, 0, 0]])
        p2 = SimpleNamespace(nleg=2, reff=2.85, degen=4.0,
                             geom=[["Fe", 0, 0, 0, 0, 0, 0], ["Fe", 2, 0, 0, 2.85, 0, 0]])
        p3 = SimpleNamespace(nleg=2, reff=3.40, degen=8.0,
                             geom=[["Fe", 0, 0, 0, 0, 0, 0], ["Fe", 2, 0, 0, 3.40, 0, 0]])
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            mapping = {}
            for idx, obj in enumerate((p1, p2, p3), start=1):
                fname = f"feff{idx:04d}.dat"
                (tdir / fname).write_text("", encoding="utf-8")
                mapping[fname] = obj
            motif = structure_lib.Motif(
                id="probe_nidp", absorber="Fe", kind="crystal", nuclearity="crystal",
            )
            # N_idp = 2*(8-3)*(3.6-1.5)/pi = 6.68 -> 3n+1 < 6.68 => n <= 1
            with patch("fit_shell_plan.structure_lib.ensure_feff", return_value=tdir), \
                 patch("fit_shell_plan.artemis.load_feff_path", side_effect=lambda f: mapping[Path(f).name]):
                plan = fit_shell_plan.select_shell_paths(
                    motif, edge="K", rmin=1.5, rmax=3.6, kmin=3.0, kmax=8.0,
                )
        self.assertLess(len(plan["shells"]) * 3 + 1, plan["n_independent"])
        self.assertGreaterEqual(len(plan["truncated"]), 1)

    def test_eq06_nanoparticle_forward_inverse_closure_invariant(self):
        """[EQ-06] Verify exact forward-inverse closure between coordination suppression and particle-size inversion for spheres and hemispheres."""
        r1 = 2.55
        for shape in ("spherical", "hemispherical"):
            for d_nm in (1.5, 2.5, 4.0):
                fwd = fit_conditional_cn.parse_defect_model({
                    "type": "nanoparticle",
                    "diameter_nm": d_nm,
                    "lattice": "fcc",
                    "shape": shape,
                    "r1_A": r1,
                })
                n1_meas = 12.0 * fwd["expected_n_ratio"]
                inv = artemis_stats.estimate_nanoparticle_size(
                    n1=n1_meas, r1=r1, lattice="fcc", shape=shape,
                )
                self.assertAlmostEqual(inv["diameter_nm"], d_nm, places=3)

    def test_eq07_rdf_area_conservation_and_grid_invariance(self):
        """[EQ-07] Verify non-Gaussian g(R) integrates strictly to N with grid-invariant thermodynamic mean and peak position."""
        r_coarse = np.linspace(1.70, 2.35, 300)
        r_fine = np.linspace(1.70, 2.35, 1200)
        out_c = artemis_stats.reconstruct_pair_distribution(
            r_coarse, n=6.0, r0=2.00, sigma2=0.005, c3=2.5e-5, c4=0.0,
        )
        out_f = artemis_stats.reconstruct_pair_distribution(
            r_fine, n=6.0, r0=2.00, sigma2=0.005, c3=2.5e-5, c4=0.0,
        )
        self.assertAlmostEqual(out_c["area"], 6.0, places=4)
        self.assertAlmostEqual(out_f["area"], 6.0, places=4)
        self.assertAlmostEqual(out_c["r_thermodynamic"], out_f["r_thermodynamic"], places=6)
        self.assertLess(out_f["r_mode"], out_f["r_mean"])
        self.assertGreater(out_f["r_thermodynamic"], out_f["r_mean"])

    @unittest.skipIf(_USED_STUBS, "Requires real xraylarch environment for ft_to_r_space analytical peak probe")
    def test_eq03_ft_analytical_single_shell_peak_position(self):
        """[EQ-03] Verify ideal zero-phase-shift single-shell chi(k) transformed via larch xftf peaks at R0=2.500 Å."""
        r_true = 2.500
        n_true = 6.0
        sigma2_true = 0.004
        k = np.arange(2.0, 16.0, 0.05)
        chi_k = (n_true / (k * r_true ** 2)) * np.exp(-2.0 * (k ** 2) * sigma2_true) * np.sin(2.0 * k * r_true)
        ft = athena_bkg_ft.ft_to_r_space(k, chi_k, kmin=3.0, kmax=15.0, kweight=2, dk=1.0)
        r_peak = float(ft.r[int(np.argmax(ft.magnitude))])
        self.assertLess(abs(r_peak - r_true), 0.02)

    def test_probe_p02_pca_uncentered_ind_and_spoil_rep(self):
        """[P0-2] Uncentered Malinowski PCA preserves rank K for closure mixtures, exact IND, and scale-invariant SPOIL=RET/REP."""
        import xafs_lcf

        x = np.linspace(0.0, 10.0, 200)
        e1 = np.exp(-0.5 * ((x - 2.0) / 0.4) ** 2)
        e2 = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
        e3 = np.exp(-0.5 * ((x - 8.0) / 0.45) ** 2)
        truth = np.vstack([e1, e2, e3])
        weights = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.6, 0.3, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.3, 0.6],
            [0.5, 0.25, 0.25],
            [0.25, 0.5, 0.25],
            [0.25, 0.25, 0.5],
            [0.4, 0.4, 0.2],
        ])
        rng = np.random.default_rng(7)
        specs = [(f"m{i}", x, weights[i] @ truth + rng.normal(0.0, 1e-3, x.size))
                 for i in range(weights.shape[0])]
        pca = xafs_lcf.run_pca(specs, 0.0, 10.0)
        self.assertIs(pca["centered"], False)
        self.assertEqual(pca["n_components_ind"], 3)
        self.assertEqual(pca["n_components"], 3)
        evals = np.asarray(pca["eigenvalues"], dtype=float)
        n_e, n_s = pca["n_energy"], pca["n_samples"]
        expected_ind = [
            math.sqrt(float(np.sum(evals[k:])) / (n_e * (n_s - k))) / ((n_s - k) ** 2)
            for k in range(1, min(n_s, n_e))
        ]
        self.assertEqual(len(pca["ind"]), len(expected_ind))
        for got_i, exp_i in zip(pca["ind"], expected_ind):
            self.assertAlmostEqual(got_i, exp_i, places=10)

        out_cand = np.exp(-0.5 * ((x - 3.6) / 0.25) ** 2)
        tt = xafs_lcf.target_transform(
            pca, [("e1", x, e1), ("e1_x10", x, 10.0 * e1), ("out", x, out_cand)],
            n_components=3)
        self.assertEqual(tt["e1"]["rating"], "good")
        U3 = np.asarray(pca["components"], dtype=float)[:, :3]
        s3 = np.asarray(pca["singular_values"], dtype=float)[:3]
        re_3 = math.sqrt(float(np.sum(evals[3:])) / (n_e * (n_s - 3)))
        expected_rep = re_3 * float(np.linalg.norm((U3.T @ e1) / s3))
        self.assertAlmostEqual(tt["e1"]["rep"], expected_rep, places=12)
        # Verify REP is prediction error (not reconstruction RMS).
        recon_rms = float(np.sqrt(np.mean((U3 @ (U3.T @ e1)) ** 2)))
        self.assertLess(tt["e1"]["rep"], 0.1 * recon_rms)
        # SPOIL is invariant to candidate amplitude scaling.
        self.assertAlmostEqual(tt["e1"]["spoils"], tt["e1_x10"]["spoils"], places=10)
        self.assertGreater(tt["out"]["spoils"], 6.0)
        self.assertEqual(tt["out"]["rating"], "unacceptable")

    def test_probe_p14_conditional_cn_split_first_shell_consistency(self):
        """[P1-4] Rayleigh-split first-shell subshells are both identified as first_shell, re-rooted acyclically, summed in N/N0, and exported consistently."""
        import fit_multisite_cn
        from absorber import get_absorber
        from structure_model import StructureModel

        plan = {
            "shells": [
                {"label": "Fe-O@1.90", "scatterer": "O", "reff": 1.90, "degen": 2.0, "n_members": 1},
                {"label": "Fe-O@2.06", "scatterer": "O", "reff": 2.06, "degen": 4.0, "n_members": 1},
                {"label": "Fe-Fe@3.05", "scatterer": "Fe", "reff": 3.05, "degen": 6.0, "n_members": 1},
            ],
            "rmin": 1.1, "rmax": 3.4,
        }
        n0_mapping = {
            "n0_per_path": [2.0, 4.0, 6.0],
            "path_links": [{"target": 1, "source": 0, "degen_ratio": 2.0,
                            "share_deltar": False, "share_sigma2": False}],
        }
        args = fit_conditional_cn.build_conditional_fit_args(plan, n0_mapping)
        self.assertEqual(args["first_shell_idxs"], [0, 1])
        self.assertEqual(args["ref_idx"], 1)
        self.assertAlmostEqual(args["n0_total"], 6.0, places=6)
        self.assertEqual(args["fit_args"]["vary_n"], [1])
        self.assertEqual(len(args["fit_args"]["path_links"]), 1)
        rewired = args["fit_args"]["path_links"][0]
        self.assertEqual((rewired["target"], rewired["source"]), (0, 1))
        self.assertAlmostEqual(rewired["degen_ratio"], 0.5, places=6)

        ratio_res = fit_conditional_cn.compute_n_ratio(
            {"paths": [SimpleNamespace(degen=1.8), SimpleNamespace(degen=3.6), SimpleNamespace(degen=6.0)],
             "shells": plan["shells"]},
            n0_mapping,
        )
        self.assertAlmostEqual(ratio_res["n_fit_total"], 5.4, places=6)
        self.assertAlmostEqual(ratio_res["n0_total"], 6.0, places=6)
        self.assertAlmostEqual(ratio_res["n_ratio"], 0.9, places=6)
        self.assertEqual(ratio_res["n_status"], "ok")

        model = StructureModel(
            model_id="COD:9999999", absorber="Fe", absorber_site="Fe1",
            model_level="crystal_cif", source_type="database_cif",
            source_ref="COD:9999999", source_cif="dummy.cif",
            source_cif_sha256="0" * 64,
            cell={"a": 4.0, "b": 4.0, "c": 4.0, "alpha": 90, "beta": 90, "gamma": 90},
            spacegroup="P1", provenance_status="verified_source_cif",
        )
        cond_fit = {"r_factor": 0.02, "delta_e0": 0.5, "n_variables": 7,
                    "n_independent": 12.0, "overfit": False}
        cond_paths = [
            {"label": "Fe-O@1.90", "reff": 1.90, "N": 1.8, "N_err": 0.3, "delta_r": 0.01, "sigma2": 0.005},
            {"label": "Fe-O@2.06", "reff": 2.06, "N": 3.6, "N_err": 0.6, "delta_r": 0.01, "sigma2": 0.005},
            {"label": "Fe-Fe@3.05", "reff": 3.05, "N": 6.0, "N_err": None, "delta_r": -0.01, "sigma2": 0.006},
        ]
        conditional = {
            "n_ratio": 0.9, "n_fit_total": 5.4, "n0_total": 6.0, "n_status": "ok",
            "ref_idx": 1, "first_shell_idxs": [0, 1],
            "kmin": 3.0, "kmax": 12.0, "kweight": 2,
            "fixed_n_fit": dict(cond_fit, n_variables=6),
            "conditional_n_fit": cond_fit,
            "fixed_n_paths": [dict(p, N_err=None) for p in cond_paths],
            "conditional_n_paths": cond_paths,
            "hamilton_f_test": {"valid": True, "significant": False, "p_value": 0.6},
            "consistency_passed": True,
        }
        block = fit_conditional_cn.build_formal_cn_block(
            conditional_cn=conditional, plan=plan, n0_mapping=n0_mapping,
            structure_model=model, absorber=get_absorber("Fe"),
            s02_source="absorber.py", data_sha256="a" * 64)
        self.assertEqual(block["status"], "ok")
        r0, r1, r2 = block["rows"]
        for r in (r0, r1):
            self.assertEqual(r["shell_group"], "first_shell")
            self.assertEqual(r["n_status"], "fitted")
            self.assertAlmostEqual(r["n_ratio"], 0.9, places=6)
            self.assertNotEqual(r["n_err_formal"], "")
        self.assertEqual(r2["shell_group"], "higher_shell")
        self.assertEqual(r2["n_status"], "fixed")
        self.assertEqual(r2["n_ratio"], 1.0)
        self.assertEqual(r2["n_err_formal"], "")

        # Verify multi-site helper reuses the exact same split-shell logic.
        self.assertIs(fit_multisite_cn._resolve_first_shell_idxs,
                      fit_conditional_cn._resolve_first_shell_idxs)
        self.assertIs(fit_multisite_cn._rewire_first_shell_links,
                      fit_conditional_cn._rewire_first_shell_links)

    def test_probe_p26_correlated_debye_default_k_and_rnorman(self):
        """[P2-6] Correlated Debye defaults to Wigner-Seitz k_D=1.65 Å⁻¹ (never 0.35), uses rnorman_bohr when provided, and matches docstring quad integral."""
        from scipy.integrate import quad

        kw = dict(temperature_K=300.0, theta_d=400.0, reff=2.0,
                  mass_absorber=55.845, mass_scatterer=15.999)
        artemis_stats.correlated_debye_sigma2(**kw)
        det_def = artemis_stats.correlated_debye_sigma2.last_details
        self.assertAlmostEqual(det_def["k_debye"], 1.65, places=12)
        self.assertEqual(det_def["k_debye_source"], "wigner_seitz_default_1.65A^-1")
        self.assertNotAlmostEqual(det_def["k_debye"], 0.35, places=6)

        rn_bohr = 2.3135
        s2_rn = artemis_stats.correlated_debye_sigma2(rnorman_bohr=rn_bohr, **kw)
        det_rn = artemis_stats.correlated_debye_sigma2.last_details
        expected_kd = ((9.0 * math.pi / 2.0) ** (1.0 / 3.0)) / (rn_bohr * 0.529177210903)
        self.assertAlmostEqual(det_rn["k_debye"], expected_kd, places=12)
        self.assertEqual(det_rn["k_debye_source"], "feff_rnorman")

        # Direct verification against docstring formula for both heteronuclear and homonuclear pairs.
        for m1, m2, kd, r in ((55.845, 15.999, expected_kd, 2.0), (55.845, 55.845, 1.65, 2.48)):
            got = artemis_stats.correlated_debye_sigma2(
                300.0, 400.0, r, m1, m2, k_debye=kd, sigma2_static=0.001)
            mu = m1 * m2 / (m1 + m2)
            gamma_m = 2.0 * math.sqrt(m1 * m2) / (m1 + m2)
            xd = 400.0 / 300.0
            def _integrand(u):
                if u <= 1e-12:
                    return 0.0
                coth_v = 1.0 + 2.0 / math.expm1(xd * u)
                kr = kd * r * u
                return u * coth_v * (1.0 - gamma_m * math.sin(kr) / kr)
            int_val, _ = quad(_integrand, 0.0, 1.0, limit=200)
            exp = 0.001 + (3.0 * artemis_stats.HBAR2_OVER_2KB / (mu * 400.0)) * int_val
            self.assertAlmostEqual(got, exp, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
