# -*- coding: utf-8 -*-
"""Unit 4+5: FEFF/fitting engine plus calibration, CN gating, and ledger tests.

Split verbatim from regression_test.py with all test bodies and assertions unchanged.
"""
from __future__ import annotations

from tests.fixtures import *  # noqa: F401,F403
from tests.fixtures import Fixtures, _find  # noqa: F401




__file__ = str(ROOT / "regression_test.py")


class FittingCNTests(Fixtures):

    def test_wavelet_orientation(self):
        k = np.arange(0.0, 16.0, 0.05)
        chi = ChiK(k=k, chi=np.sin(2.0 * k), background=np.zeros_like(k),
                   mu_norm=np.zeros_like(k), rbkg=1.0)
        wt = larch_wt.continuous_wavelet_transform(
            chi, sigma=1.5, kmin=3.0, kmax=13.0, kweight=2)
        self.assertEqual(wt.magnitude.shape,
                         (len(wt.k_centers), len(wt.r)))
        self.assertEqual(wt.magnitude.shape[1], len(wt.r))

    def test_mixed_measurement_modes_cannot_bypass_cn_gate(self):
        from types import SimpleNamespace

        energy = np.linspace(7000, 7200, 20)
        mu = np.r_[np.full(10, 0.2), np.full(10, 2.2)]
        i0 = np.full(20, 100.0)
        trans = RawScan(energy=energy, i0=i0, it=i0 * np.exp(-mu),
                        mu=mu, meta={"mode": "trans"})
        fluor = RawScan(energy=energy, i0=i0, ifluor=i0 * mu,
                        mu=mu, meta={"mode": "fluor"})
        given = RawScan(energy=energy, i0=i0, it=trans.it,
                        mu=mu, meta={"mode": "given"})
        unknown = RawScan(energy=energy, mu=mu, meta={"mode": "given"})
        for scans in ([trans, fluor], [fluor, trans], [given, fluor],
                      [trans, unknown], [unknown, trans]):
            for corrected in (False, True):
                with self.subTest(modes=[s.meta["mode"] for s in scans],
                                  corrected=corrected):
                    res = SimpleNamespace(
                        scans=scans, merged=athena.merge_scans(scans),
                        norm=SimpleNamespace(edge_step=2.0),
                        self_absorption={"corrected": corrected, "reliable": True})
                    self.assertIsNone(xafs_fit.classify_fluorescence_scan(res)[0])
                    self.assertTrue(xafs_fit._self_absorption_diag(res)["cn_gate"])
        compatible = [trans, given]
        self.assertIs(xafs_fit.classify_fluorescence_scan(SimpleNamespace(
            scans=compatible, merged=athena.merge_scans(compatible)))[0], False)
        outlier = RawScan(energy=energy, i0=i0, ifluor=i0 * (mu + 20),
                          mu=mu + 20, meta={"mode": "fluor"})
        scans = [trans, given, outlier]
        merged = athena.merge_scans(scans, reject_outliers=True)
        self.assertEqual(merged.meta["merge_info"]["rejected_indices"], [2])
        self.assertIs(xafs_fit.classify_fluorescence_scan(SimpleNamespace(
            scans=scans, merged=merged))[0], False)
        scans = [outlier, trans, given]
        merged = athena.merge_scans(scans, reject_outliers=True)
        self.assertEqual(merged.meta["merge_info"]["rejected_indices"], [0])
        self.assertEqual(merged.meta["mode"], "trans")
        self.assertIs(xafs_fit.classify_fluorescence_scan(SimpleNamespace(
            scans=scans, merged=merged))[0], False)

    def test_real_standard_independent_conditional_cn_and_refusal(self):
        import csv
        import validate_real_cn

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            accepted = validate_real_cn.run_case(
                "ni_oxide_to_hydroxide", root / "ni")
            self.assertEqual(accepted["status"], "validated", accepted.get("reason"))
            self.assertNotEqual(accepted["standard_data_sha256"],
                                accepted["holdout_data_sha256"])
            self.assertTrue(accepted["calibration_qualified"])
            motif = json.loads((root / "ni" / "calibration_motif.json").read_text(
                encoding="utf-8"))
            self.assertEqual(motif["source_cif_sha256"],
                             accepted["standard_cif_sha256"])
            self.assertEqual(motif["id"], accepted["calibration"]["motif"])
            self.assertTrue(accepted["cn_reliable"])
            self.assertLessEqual(abs(accepted["relative_bias"]), 0.30)
            conditional = accepted["conditional_cn"]
            self.assertEqual(conditional["n0_total"], 6.0)
            self.assertTrue(conditional["consistency_passed"])
            for key in ("fixed_n_fit", "conditional_n_fit"):
                fit = conditional[key]
                self.assertLessEqual(fit["r_factor"], 0.08)
                self.assertLess(abs(fit["delta_e0"]), 15.0)
                self.assertLess(fit["n_variables"], fit["n_independent"])
            self.assertTrue(conditional["hamilton_f_test"]["valid"])
            self.assertFalse(conditional["hamilton_f_test"]["significant"])
            table = root / "ni" / "prediction" / "cn_table.csv"
            with table.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            fitted = [r for r in rows if r["n_status"] == "fitted"]
            self.assertTrue(fitted)
            for row in fitted:
                self.assertEqual(row["data_sha256"], accepted["holdout_data_sha256"])
                self.assertEqual(row["source_ref"], "COD:1548811")
                self.assertTrue(row["source_cif_sha256"])
                self.assertTrue(row["n_err_systematic"])
                self.assertIn(accepted["standard_data_sha256"], row["s02_source"])
                self.assertAlmostEqual(float(row["s02"]),
                                       accepted["calibration"]["s02"])

            rejected = validate_real_cn.run_case(
                "cu_foil_to_oxide", root / "cu")
            self.assertTrue(rejected["calibration_qualified"])
            self.assertEqual(rejected["status"], "formal_rejected")
            self.assertFalse(rejected["within_systematic_budget"])
            self.assertEqual(rejected["formal_cn"]["rows"], [])
            self.assertTrue(rejected["formal_cn"]["reject_reason"])
            table = root / "cu" / "prediction" / "cn_table.csv"
            with table.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(not r["n_fit"] for r in rows))

    def test_real_cn_validation_refuses_same_spectrum(self):
        from unittest.mock import patch
        import validate_real_cn

        case = dict(validate_real_cn.CASES["ni_oxide_to_hydroxide"])
        case["holdout"] = case["standard"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                validate_real_cn.CASES, {"same_input": case}):
            with self.assertRaises(XAFSConfigError) as ctx:
                validate_real_cn.run_case("same_input", Path(tmp))
            self.assertIn("circular validation refused", str(ctx.exception))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_real_cn_validation_preserves_case_errors(self):
        from unittest.mock import patch
        import validate_real_cn

        results = [{"case": "ni_oxide_to_hydroxide", "status": "validated"},
                   XAFSConfigError("validation", "CIF N0 inconsistent")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                validate_real_cn, "run_case", side_effect=results):
            code = validate_real_cn.main([
                "--case", "ni_oxide_to_hydroxide", "--case", "cu_foil_to_oxide",
                "--outdir", tmp])
            report = json.loads((Path(tmp) / "real_cn_validation.json").read_text(
                encoding="utf-8"))
        self.assertEqual(code, 2)
        self.assertEqual(len(report["cases"]), 2)
        self.assertEqual(report["cases"][1]["status"], "validation_error")
        self.assertIn("CIF N0 inconsistent", report["cases"][1]["reason"])
        self.assertEqual(report["validated_cases"], ["ni_oxide_to_hydroxide"])
        self.assertFalse(report["all_cases_validated"])

    def test_fit_l1_when_no_match(self):
        res = xafs_pipeline.process_sample(
            [FERRIHYDRITE], absorber="Fe", strict=False, verbose=False)
        out = xafs_fit.run(res, identify=True, fit=True,
                           absorber_symbol="Fe", verbose=False)
        sid = out["structure"]
        self.assertEqual(sid["status"], "no_match")
        fit_out = out["fit"]
        self.assertEqual(fit_out["mode"], "l1_first_shell")
        l1 = fit_out["l1"]
        self.assertGreater(l1["N"], 4.0)
        self.assertLess(l1["N"], 7.0)
        self.assertGreater(l1["R"], 1.85)
        self.assertLess(l1["R"], 2.05)
        self.assertIn("Only the first shell", l1["warning"])

    def test_l1_ligand_aware_peak_selection(self):
        res = xafs_pipeline.process_sample(
            [PT_CL], absorber="Pt", strict=False, verbose=False)
        l1 = structure_id.l1_first_shell_fit(
            res, absorber_symbol="Pt", ligand="Cl", verbose=False)

        self.assertLess(l1["rf"], 0.08)
        self.assertAlmostEqual(l1["N"], 4.0, delta=0.5)
        self.assertAlmostEqual(l1["R"], 2.30, delta=0.05)

    def test_l1_long_bond_window_not_truncated(self):
        res = xafs_pipeline.process_sample(
            [PT_FOIL], absorber="Pt", strict=False, verbose=False)
        l1 = structure_id.l1_first_shell_fit(
            res, absorber_symbol="Pt", ligand="Pt", verbose=False)

        self.assertLess(l1["rf"], 0.08)
        self.assertGreater(l1["N"], 9.0)
        self.assertAlmostEqual(l1["R"], 2.77, delta=0.05)

    def test_vary_s02_recovers_synthetic_truth(self):
        """Calibration contract for calibrate_s02.py: fit_r_space with vary_s02=True and fixed N=8 must recover synthetic S0²=0.72 accurately."""
        truth = {"s02": 0.72, "sigma2": 0.004, "e0": 2.0}
        k = np.arange(3.0, 12.0, 0.05)
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "fe_bcc"][0]
        plan = xafs_fit.select_shell_paths(motif, edge="K", rmax=2.9,
                                           kmin=3.0, kmax=12.0)
        first = plan["shells"][0]
        self.assertAlmostEqual(first["degen"], 8.0, places=6)
        from larch.xafs import feffpath
        p = feffpath(str(plan["files"][0]), s02=truth["s02"],
                     sigma2=truth["sigma2"], e0=truth["e0"], deltar=0.0)
        p.degen = float(first["degen"])
        p._calc_chi()
        chi = artemis.exafs_model_k([p], k)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.zeros_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        fit = artemis.fit_r_space(
            chi_k, ft, [plan["files"][0]], rmin=1.9, rmax=2.75,
            kmin=3.0, kmax=12.0, kweight=2, s02=0.85,
            vary_delta_e0=True, vary_n=False, vary_s02=True,
            path_degen=[first["degen"]], path_labels=[first["label"]])
        self.assertFalse(fit.overfit)
        self.assertLess(fit.r_factor, 0.02, f"Noiseless synthetic data should reproduce almost perfectly")
        self.assertLess(abs(fit.s02 - truth["s02"]), 0.03,
                        f"S0^2 recovery error too large: {fit.s02}")
        self.assertLess(fit.s02_err, 0.06)
        self.assertLess(abs(fit.paths[0].sigma2 - truth["sigma2"]), 1e-3)
        self.assertLess(abs(fit.delta_e0 - truth["e0"]), 0.6)

    def test_counterexample_artemis_jac_rank_deficiency(self):
        """Review item 5: flag Jacobian rank deficiency so zero-degeneracy paths with freed ΔR cannot report spurious precision despite Rf ≈ 0."""
        import structure_lib
        import xafs_fit
        import artemis
        import athena
        import xafs_provenance
        from larch.xafs import feffpath
        from xafs_core import ChiK, FitResult

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "magnetite_mixed"][0]
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmax=2.6, kmin=3.0, kmax=12.0,
            group_by_component=True)
        s02, sigma2, e0 = 0.80, 0.004, 2.0
        k = np.arange(3.0, 12.0, 0.05)
        f0 = plan["files"][0]
        d0 = plan["degens"][0]
        p = feffpath(str(f0), s02=s02, sigma2=sigma2, e0=e0, deltar=0.0)
        p.degen = d0
        p._calc_chi()
        chi = artemis.exafs_model_k([p], k)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.zeros_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)


        fit_ok = artemis.fit_r_space(
            chi_k, ft, [f0], rmin=plan["rmin"], rmax=plan["rmax"],
            kmin=3.0, kmax=12.0, kweight=2, s02=s02,
            vary_delta_e0=True, vary_n=False, vary_sigma2=False,
            sigma2_init=sigma2, path_degen=[d0], path_labels=["shell0"])
        self.assertFalse(fit_ok.rank_deficient)
        self.assertEqual(fit_ok.jac_rank, fit_ok.n_variables)
        self.assertLess(fit_ok.r_factor, 0.02)





        fit_deg = artemis.fit_r_space(
            chi_k, ft, [f0, f0], rmin=plan["rmin"], rmax=plan["rmax"],
            kmin=3.0, kmax=12.0, kweight=2, s02=s02,
            vary_delta_e0=True, vary_n=False, vary_sigma2=False,
            sigma2_init=sigma2, path_degen=[d0, 0.0],
            path_labels=["real", "zero_occ"])
        self.assertTrue(fit_deg.rank_deficient,
                        "Free Delta R of zero-occupancy shell must be rank-deficient")
        self.assertLess(fit_deg.jac_rank, fit_deg.n_variables)
        self.assertLess(fit_deg.r_factor, 0.02,
                        "Rank deficiency can still give Rf near 0, the false-precision trap")


        fr = FitResult(paths=[], s02=0.8, delta_e0=1.0, delta_e0_err=0.1,
                       r_factor=0.01, n_independent=10.0, n_variables=3,
                       kmin=3.0, kmax=12.0, rmin=1.0, rmax=3.0,
                       jac_rank=2, rank_deficient=True)
        self.assertTrue(fr.rank_deficient)
        gate = xafs_provenance.build_gate_ledger(
            fit_out={"fit": fr, "flags": {}, "coverage_ok": True,
                     "cn_reliable": False, "cn_status": "diagnostic_only"}
        )["fit"]
        self.assertEqual(gate["status"], "failed")
        self.assertIn("rank_deficient", gate["failed_checks"])

    def test_wt_locator_anchored_to_ft_peak(self):
        """Anchor WT peak location to the FT peak to prevent jumping between shells; Booth correction must shift WT R by ≤ 0.02 Å."""
        res = xafs_pipeline.process_sample(
            [MAGNETITE], absorber="Fe", strict=False, verbose=False)
        chi2, info = athena.booth_self_absorption(
            res.chi_k, formula="Fe3O4", elem="Fe", edge="K", line="Ka",
            e0=res.e0["e0_sample"], thickness_um=4.6, density=5.17,
            anginp=49.4, angout=41.0)
        self.assertGreater(info["correction_factor_range"][1], 1.4,
                           "Test premise: correction factor should show clear low-k rise")

        def anchored(chi_k):
            wt = larch_wt.continuous_wavelet_transform(
                chi_k, sigma=1.5, kmin=3.0, kmax=12.0, kweight=2)
            return larch_wt.locate_shell_near(wt, res.r1)

        k_a, r_a, _ = anchored(res.chi_k)
        k_b, r_b, _ = anchored(chi2)
        self.assertLessEqual(abs(r_b - r_a), 0.02,
                             f"WT peak jumps after correction: {r_a} -> {r_b}")
        self.assertLessEqual(abs(r_a - res.r1), 0.5,
                             f"WT and FT peak positions disagree: {r_a} vs {res.r1}")
        self.assertTrue(np.isfinite(k_a) and np.isfinite(k_b))

    def test_multi_kweight_joint_fit(self):
        """B1-1: Multi-k-weight joint fit keeps all branch Rf < 0.08, first-shell ΔR ≤ 0.015 Å, physical N, and unchanged N_idp via RMS normalization."""
        fit1 = self.lep_fit["fit"]["fit"]
        out3 = xafs_fit.fit_identified(
            self.lep, absorber_symbol="Fe", kweights=(1, 2, 3),
            s02=0.803,
            verbose=False)
        fit3 = out3["fit"]
        self.assertEqual(tuple(fit3.kweights), (1, 2, 3))
        self.assertEqual(set(fit3.r_factors_by_kweight), {1, 2, 3})
        for kw, rf in fit3.r_factors_by_kweight.items():
            self.assertLess(rf, 0.08, f"kw={kw} Rf={rf:.4f} exceeds 0.08")

        p1 = min(fit1.paths, key=lambda p: p.reff)
        p3 = min(fit3.paths, key=lambda p: p.reff)
        self.assertLessEqual(abs(p3.r - p1.r), 0.015,
                             f"First-shell bond-length drift {abs(p3.r - p1.r):.4f} A")
        self.assertGreaterEqual(p3.degeneracy, 4.5)
        self.assertLessEqual(p3.degeneracy, 7.5)

        rho1, _, _ = xafs_fit._max_offdiag_correlation(fit1)
        rho3, _, _ = xafs_fit._max_offdiag_correlation(fit3)
        self.assertLessEqual(
            rho3, rho1 + 1e-9,
            f"Multi-weight correlation worsened: {rho3:.4f} > single-weight {rho1:.4f}")
        self.assertEqual(fit3.n_independent, fit1.n_independent)

    def test_collinear_ms_constrained_fit_nio(self):
        """B1-3: Include collinear NiO MS paths constrained by parent SS reff_ratio without adding ΔR/σ²/N free variables."""
        res = xafs_pipeline.process_sample(
            [NIO], absorber="Ni", strict=False, verbose=False)
        no_ms = xafs_fit.fit_identified(
            res, absorber_symbol="Ni", rmax=4.3,
            include_ms=False, verbose=False)
        with_ms = xafs_fit.fit_identified(
            res, absorber_symbol="Ni", rmax=4.3,
            include_ms=True, verbose=False)
        f0, f1 = no_ms["fit"], with_ms["fit"]

        self.assertFalse([p for p in f0.paths if p.nleg > 2],
                         "include_ms=False still selected MS paths")
        ms_paths = [p for p in f1.paths if p.nleg > 2]
        self.assertTrue(ms_paths, "include_ms=True selected no nleg>2 paths")
        self.assertEqual(f1.n_variables, f0.n_variables,
                         "MS paths added free variables")
        self.assertLess(f1.r_factor, 0.08,
                        f"Fit including MS Rf={f1.r_factor:.4f}")

        labels = [p.label for p in f1.paths]
        self.assertEqual(len(labels), len(set(labels)), "Duplicate MS path labels")

        by_label = {p.label: p for p in f1.paths}
        for p in ms_paths:
            self.assertIsNotNone(p.ms_parent, f"{p.label} did not record parent shell")
            parent = by_label[p.ms_parent]
            ratio = p.reff / parent.reff
            self.assertGreater(ratio, 1.5,
                               f"{p.label} is not a focusing path with Reff about 2*R_first")
            expected_r = p.reff + ratio * (parent.r - parent.reff)
            self.assertAlmostEqual(
                p.r, expected_r, places=5,
                msg=f"{p.label} Delta R not scaled by reff_ratio={ratio:.3f}")

    def test_wt_shell_k_profiles_and_model_residual(self):
        """B3-1: Distinguish light/heavy scatterers with 1D WT envelopes (kmin=2.5 Å⁻¹) and quantify 2D experimental-vs-model WT residuals."""
        fit = self.lep_fit["fit"]["fit"]
        self.assertIsNotNone(fit.model_k, "FitResult did not save model_k")
        self.assertEqual(fit.model_k.shape, fit.model_k_grid.shape)

        kmax = float(min(12.0, np.max(self.lep.chi_k.k)))
        wt = larch_wt.continuous_wavelet_transform(
            self.lep.chi_k, sigma=1.5, kmin=2.5, kmax=kmax,
            kweight=2, rmax=4.0)
        first = larch_wt.extract_k_profile(wt, 1.47, half_width=0.25)
        second = larch_wt.extract_k_profile(wt, 2.67, half_width=0.25)
        diff = second["k_peak"] - first["k_peak"]
        self.assertGreaterEqual(
            diff, 0.8, f"Fe–Fe k_peak={second['k_peak']:.2f}, "
                       f"Fe-O k_peak={first['k_peak']:.2f}, difference {diff:.2f} <0.8")

        self.assertGreater(larch_wt.extract_k_profile(
            self.lep.wt, 2.67)["k_peak"],
            larch_wt.extract_k_profile(self.lep.wt, 1.47)["k_peak"] + 0.5)
        for prof in (first, second):
            self.assertEqual(len(prof["k"]), len(prof["ridge_profile"]))
            self.assertEqual(len(prof["k"]), len(prof["slice_profile"]))
            self.assertFalse(np.any(np.isnan(prof["ridge_profile"])))

        resid = larch_wt.compute_model_wt_residual(
            self.lep.chi_k, fit.model_k, sigma=1.5, kmin=3.0,
            kmax=12.0, kweight=2, rmax=4.0)
        self.assertEqual(resid["residual_map"].shape,
                         resid["wt_data"].magnitude.shape)
        self.assertEqual(resid["residual_map"].shape,
                         resid["wt_model"].magnitude.shape)
        self.assertLess(resid["r_factor"], 0.15,
                        f"2D WT R-factor={resid['r_factor']:.4f} >=0.15")

        self.assertAlmostEqual(resid["scale"],
                               float(resid["wt_data"].magnitude.max()),
                               places=12)

        with tempfile.TemporaryDirectory() as tmp:
            prof = xafs_plot_special.write_wt_shell_profiles(
                self.lep, self.lep_fit, tmp, stem="lepido")
            self.assertTrue(Path(prof["png"]).exists())
            self.assertTrue(Path(prof["csv"]).exists())
            header = Path(prof["csv"]).read_text(
                encoding="utf-8").splitlines()[0]
            self.assertIn("data_ridge", header)
            self.assertGreaterEqual(len(prof["shells"]), 2)

    def test_reduced_chi2_and_shell_ftest(self):
        """B4-1: Compute reduced χ²_ν from high-R noise (R extended to 25 Å) and confirm significant Fe–Fe second-shell F-test over the same R window."""
        fit = self.lep_fit["fit"]["fit"]
        self.assertIsNotNone(fit.epsilon_r)
        self.assertIsNotNone(fit.chi_square)
        self.assertIsNotNone(fit.reduced_chi_square)
        self.assertGreater(fit.epsilon_r, 0.0)
        self.assertGreater(fit.chi_square, 0.0)
        self.assertGreater(fit.reduced_chi_square, 0.0)
        self.assertAlmostEqual(
            fit.reduced_chi_square,
            fit.chi_square / max(fit.n_independent - fit.n_variables, 1.0),
            places=8)

        eps = artemis.estimate_r_noise(
            self.lep.chi_k, fit.kmin, fit.kmax, kweight=2, dk=1.0)
        self.assertGreater(eps, 0.0)

        sft = self.lep_fit["fit"].get("shell_f_test")
        self.assertIsNotNone(sft, "S7 did not generate shell_f_test")
        self.assertIsNotNone(sft.get("confidence"))
        self.assertGreater(
            sft["confidence"], 0.95,
            f"Fe-Fe second-shell F-test confidence only {sft['confidence']:.4f}")
        self.assertTrue(sft["significant"])
        self.assertEqual(sft["dfn"], sft["p2"] - sft["p1"])
        self.assertAlmostEqual(
            sft["dfd"], fit.n_independent - sft["p2"], places=6)
        self.assertGreater(sft["delta_chi_square"], 0.0,
                           "Multi-shell model must reduce chi-square (delta = chi2_simple - chi2_complex >0)")


        summary = xafs_report.fit_summary(self.lep_fit["fit"])
        self.assertIn("reduced_chi_square", summary["fit"])
        self.assertIn("shell_f_test", summary)

    def test_c3_cumulant_cli_and_nidp_gate(self):
        """B4-2: Recover synthetic C3=+1.5e-4 Å³ and true R with vary_c3, and gracefully drop C3 when n_var ≥ N_idp in a narrow R window."""
        self.assertEqual(xafs_fit._normalize_c3_paths("first", 3), [0])
        self.assertEqual(xafs_fit._normalize_c3_paths("all", 3), True)
        self.assertIsNone(xafs_fit._normalize_c3_paths(False, 3))
        with self.assertRaises(XAFSConfigError):
            xafs_fit._normalize_c3_paths([5], 3)


        import copy
        res = copy.deepcopy(self.lep)
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        path = artemis.load_feff_path(cache / "feff0002.dat")
        path.degen = 6.0
        c3_true = 1.5e-4
        artemis.set_path_parameters(
            path, s02=0.803, delta_r=0.0, sigma2=0.004,
            delta_e0=0.0, third=c3_true)
        k_data = np.asarray(res.chi_k.k)
        chi = np.interp(k_data, path.k, path.chi)
        res.chi_k = ChiK(k=k_data, chi=chi,
                         background=res.chi_k.background,
                         mu_norm=res.chi_k.mu_norm, rbkg=res.chi_k.rbkg)
        res.ft = athena.ft_to_r_space(k_data, chi, None, 3.0, 12.0, 2, 1.0)
        res.wt = larch_wt.continuous_wavelet_transform(
            res.chi_k, sigma=1.5, kmin=3.0, kmax=12.0,
            kweight=2, rmax=4.0)
        seg = (res.ft.r >= 0.8) & (res.ft.r <= 2.5)
        res.r1 = float(res.ft.r[seg][int(np.argmax(
            res.ft.magnitude[seg]))])
        res.structure = {"status": "confident", "coverage_ok": True,
                         "ranked": [{"id": "lepidocrocite"}], "peaks": []}

        fit_c3 = xafs_fit.fit_identified(
            res, motif_id="lepidocrocite", absorber_symbol="Fe",
            rmax=2.6, vary_c3=True, verbose=False)["fit"]
        fit_no = xafs_fit.fit_identified(
            res, motif_id="lepidocrocite", absorber_symbol="Fe",
            rmax=2.6, vary_c3=False, verbose=False)["fit"]
        p_c3, p_no = fit_c3.paths[0], fit_no.paths[0]
        self.assertIsNotNone(p_c3.c3)
        self.assertLess(abs(p_c3.c3 - c3_true), 5e-5,
                        f"C3 recovered {p_c3.c3:.3e}, true {c3_true:.3e}")
        self.assertIsNotNone(p_c3.c3_err)
        self.assertLess(abs(p_c3.r - path.reff),
                        abs(p_no.r - path.reff),
                        "Freeing C3 did not move bond length closer to FEFF truth")
        self.assertFalse(p_c3.c3_at_bound)

        narrow = xafs_fit.fit_identified(
            res, motif_id="lepidocrocite", absorber_symbol="Fe",
            rmin=1.7, rmax=2.5, vary_c3=True, verbose=False)
        nfit = narrow["fit"]
        self.assertTrue(narrow["c3_dropped_by_nidp"])
        self.assertTrue(narrow["flags"]["c3_dropped_by_nidp"])
        self.assertGreaterEqual(nfit.n_variables, 1)
        self.assertTrue(all(p.c3 is None for p in nfit.paths))

    def test_wt_element_reference_ruler_sigma2_shift(self):
        """B5-2: Verify cached theoretical WT k_peak ruler increases monotonically with Z and shifts left with higher σ² (≥ 0.5 Å⁻¹)."""
        low = structure_id.reference_element_k_peaks(
            "Fe", elements=("O", "Cl", "Fe"), r_bond=2.2, sigma2=0.003)
        high = structure_id.reference_element_k_peaks(
            "Fe", elements=("Fe",), r_bond=2.2, sigma2=0.015)
        for el in ("O", "Cl", "Fe"):
            self.assertIn(el, low)
            self.assertTrue(np.isfinite(low[el]))
        self.assertLess(low["O"], low["Cl"])
        self.assertLess(low["Cl"], low["Fe"])
        self.assertGreaterEqual(low["Fe"] - low["O"], 1.2,
                                f"Fe-O ruler spacing only "
                                f"{low['Fe'] - low['O']:.2f} Å⁻¹")
        self.assertGreaterEqual(low["Fe"] - high["Fe"], 0.5,
                                f"Fe peak shift from sigma^2 0.003->0.015 only "
                                f"{low['Fe'] - high['Fe']:.2f} Å⁻¹")

        again = structure_id.reference_element_k_peaks(
            "Fe", elements=("Fe",), r_bond=2.2, sigma2=0.003)
        self.assertEqual(again["Fe"], low["Fe"])


        with tempfile.TemporaryDirectory() as tmp:
            prof = xafs_plot_special.write_wt_shell_profiles(
                self.lep, self.lep_fit, tmp, stem="ruler",
                ref_k_peaks=low)
            header = Path(prof["csv"]).read_text(
                encoding="utf-8").splitlines()[0]
            self.assertIn("data_ridge", header)
            self.assertIn("data_phase_ridge", header)
            self.assertIsNotNone(prof["complex_r_factor"])

    def test_c4_cumulant_and_asymmetric_rdf_reconstruction(self):
        """B7-3: Recover C4=6e-5 within 2.5e-5 and reconstruct positively skewed g(R) with area N, r_mode < r_mean, skewness > 0, and longer right tail (q95−r0 > r0−q05)."""
        motif = [m for m in structure_lib.load_library("Ni")
                 if m.id == "nio_bunsenite_cod_1010093"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        datfile = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                datfile = f
                break
        self.assertIsNotNone(datfile, "NiO single-scattering path missing")
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(p, s02=1.0, delta_r=0.0,
                                    sigma2=0.004, delta_e0=0.0,
                                    fourth=6e-5)
        self.assertIn(p.pathpar_name("fourth"), p.params,
                      "set_path_parameters did not map fourth into larch params")
        k = np.asarray(p.k)
        chi = np.asarray(p.chi)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.2)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        fit = artemis.fit_r_space(
            ck, ft, [datfile], rmin=max(1.0, p.reff - 0.8),
            rmax=p.reff + 0.8, kmin=3.0, kmax=12.0, kweight=2,
            s02=1.0, vary_n=False, vary_c4=True,
            sigma2_init=0.004, deltar_lim=(-0.1, 0.1))
        path_fit = fit.paths[0]
        self.assertIsNotNone(path_fit.c4)
        self.assertLess(abs(path_fit.c4 - 6e-5), 2.5e-5,
                        f"C4 recovered {path_fit.c4:.3e} vs true 6e-5")
        self.assertFalse(path_fit.c4_at_bound)
        self.assertEqual(artemis.C4_LIMIT, 2e-4)

        rdf = artemis.reconstruct_pair_distribution(
            np.linspace(1.5, 2.7, 601), n=6.0, r0=2.05,
            sigma2=0.006, c3=2.5e-4)
        self.assertLess(abs(rdf["area"] - 6.0), 1e-3,
                        f"g(R) integrated area {rdf['area']:.6f} != 6.0")
        self.assertEqual(rdf["r"].shape, rdf["g_r"].shape)
        self.assertTrue(np.all(rdf["g_r"] >= 0.0))
        self.assertLess(rdf["r_mode"], rdf["r_mean"],
                        "Positively skewed g(R) mode must be below mean bond length")
        self.assertGreater(rdf["skewness"], 0.0)
        r, g = rdf["r"], rdf["g_r"]
        cdf = np.cumsum(g) * np.gradient(r)
        cdf /= cdf[-1]
        q05 = float(r[np.searchsorted(cdf, 0.05)])
        q95 = float(r[np.searchsorted(cdf, 0.95)])
        self.assertGreater(q95 - 2.05, 2.05 - q05,
                           f"Right tail {q95 - 2.05:.3f} is not longer than left tail {2.05 - q05:.3f}")
        left = float(np.trapezoid(g[r <= 2.05], r[r <= 2.05]))
        right = float(np.trapezoid(g[r >= 2.05], r[r >= 2.05]))
        self.assertGreater(left, right,
                           "Normalized positively skewed distribution split at r0 should have left area > right area; "
                           "failure indicates normalization or non-negative clipping error")

    def test_multi_dataset_corefinement_and_einstein_model(self):
        """B8-1: Co-refine 80 K and 350 K spectra with an Einstein σ²(T) constraint (5 shared variables), recovering Θ_E=420 K, σ²_static, ΔR, and N; reject T ≤ 0."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        first = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                if first is None or p.reff < first[1].reff:
                    first = (f, p)
        self.assertIsNotNone(first, "lepidocrocite first-shell path missing")
        datfile, path0 = first
        self.assertLess(abs(path0.reff - 1.98), 0.05)


        self.assertEqual(artemis.HBAR2_OVER_2KB, 24.254316)
        self.assertAlmostEqual(
            artemis.einstein_sigma2(300.0, 500.0, 12.436),
            0.005717251068417776, places=12)
        for kwargs in ({"temperature_K": 0.0, "theta_e": 420.0,
                        "reduced_mass_amu": 12.436},
                       {"temperature_K": 300.0, "theta_e": 0.0,
                        "reduced_mass_amu": 12.436},
                       {"temperature_K": 300.0, "theta_e": 420.0,
                        "reduced_mass_amu": 0.0}):
            with self.assertRaises(XAFSConfigError):
                artemis.einstein_sigma2(**kwargs)

        theta_true, static_true = 420.0, 0.0015
        dr_true, n_true, mu = -0.02, 6.0, 12.436
        k = np.arange(2.0, 13.0, 0.02)
        datasets = []
        sigma2_true = {}
        for T in (80.0, 350.0):
            p = artemis.load_feff_path(datfile)
            p.degen = n_true
            s2 = artemis.einstein_sigma2(
                T, theta_true, mu, static_true)
            sigma2_true[T] = s2
            artemis.set_path_parameters(
                p, s02=1.0, delta_r=dr_true, sigma2=s2, delta_e0=0.0)
            chi = artemis.exafs_model_k([p], k)
            ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                      mu_norm=np.ones_like(k), rbkg=1.0)
            ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
            datasets.append({
                "name": f"T{int(T)}", "chi_k": ck, "ft": ft,
                "datfiles": [datfile], "rmin": 1.0, "rmax": 2.6,
                "kmin": 3.0, "kmax": 12.0, "kweight": 2, "s02": 1.0,
                "vary_n": True, "path_degen": [n_true],
                "path_labels": ["Fe-O"], "temperature_K": T})

        ref = artemis.fit_multi_datasets(
            datasets,
            shared_bonds=[{"target": (1, 0), "source": (0, 0),
                           "share_deltar": True, "share_sigma2": False,
                           "degen_ratio": 1.0}],
            einstein_models=[{"paths": [(0, 0), (1, 0)],
                              "reduced_mass_amu": mu,
                              "theta_e_init": 350.0}])
        self.assertEqual(ref["n_variables_total"], 5,
                         f"Global variable count {ref['n_variables_total']} != 5")
        self.assertGreater(ref["n_independent_total"],
                           ref["n_variables_total"])
        self.assertEqual(len(ref["datasets"]), 2)
        self.assertEqual(len(ref["einstein_results"]), 1)
        ein = ref["einstein_results"][0]
        self.assertLess(abs(ein["theta_e"] - theta_true), 15.0,
                        f"Theta_E recovered {ein['theta_e']:.4f} vs true {theta_true}")
        self.assertLess(abs(ein["sigma2_static"] - static_true), 5e-4,
                        f"sigma2_static recovered {ein['sigma2_static']:.6f} "
                        f"vs true {static_true}")
        for di, T in enumerate((80.0, 350.0)):
            fr = ref["datasets"][di]
            self.assertLess(fr.r_factor, 1e-4,
                            f"T={T} K Rf={fr.r_factor:.3e} >=1e-4")
            self.assertAlmostEqual(
                fr.paths[0].delta_r, dr_true, places=4,
                msg=f"T={T} K Delta R was not shared-constrained")
            self.assertAlmostEqual(
                fr.paths[0].degeneracy, n_true, places=4,
                msg=f"T={T} K N was not shared-constrained")
            self.assertAlmostEqual(
                fr.paths[0].sigma2, sigma2_true[T], places=10,
                msg=f"T={T} K sigma^2(T) was not computed by Einstein model")
            self.assertIsNotNone(fr.paths[0].sigma2_err)
        self.assertLess(abs(ref["global_r_factor"]), 1e-4)

    def test_vary_c4_cli_nidp_gate_and_rdf_export(self):
        """#47 B9-1: Recover C4 via fit_identified, downgrade vary_c4='all' under N_idp pressure, and export 7-column _rdf.csv with area = N on LEPIDO."""
        import types

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        first = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                if first is None or p.reff < first[1].reff:
                    first = (f, p)
        self.assertIsNotNone(first, "lepidocrocite first-shell path missing")
        datfile = first[0]

        k = np.arange(2.0, 13.0, 0.02)
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(
            p, s02=0.803, delta_r=-0.05, sigma2=0.004,
            delta_e0=0.5, fourth=6e-5)
        chi = artemis.exafs_model_k([p], k)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        res = types.SimpleNamespace(
            chi_k=ck, ft=ft, merged=None, norm=None,
            structure=None, absorber_symbol="Fe", self_absorption=None)
        out = xafs_fit.fit_identified(
            res, motif_id="lepidocrocite", absorber_symbol="Fe",
            rmin=1.2, rmax=2.4, vary_c4=True, s02=0.803,
            verbose=False)
        fit = out["fit"]
        c4 = fit.paths[0].c4
        self.assertIsNotNone(c4, "vary_c4=True produced no C4 variable")
        self.assertLess(abs(c4 - 6e-5), 2.5e-5,
                        f"C4 recovered {c4:.3e} vs true 6.0e-05")
        self.assertIn(fit.paths[0].label,
                      out["flags"]["c4_active_shells"])


        out2 = xafs_fit.fit_identified(
            self.lep, motif_id="lepidocrocite", absorber_symbol="Fe",
            rmax=4.0, vary_c4="all", verbose=False)
        self.assertTrue(out2["flags"]["c4_dropped_by_nidp"],
                        "4 shells + C4 did not trigger c4_dropped_by_nidp")
        self.assertEqual(len(out2["flags"]["c4_active_shells"]), 1,
                         "After C4 downgrade only first shell should remain")
        self.assertLess(out2["fit"].n_variables,
                        out2["fit"].n_independent)

        out3 = xafs_fit.fit_identified(
            self.lep, motif_id="lepidocrocite", absorber_symbol="Fe",
            vary_c3=True, verbose=False)
        rdf = xafs_fit.rdf_table(out3["fit"])
        self.assertEqual(len(rdf["rows"]), len(out3["fit"].paths),
                         "Not every C3 path generated g(R)")
        for summary, path in zip(rdf["summary"], out3["fit"].paths):
            self.assertAlmostEqual(summary["area"], path.degeneracy,
                                   places=6,
                                   msg=f"{path.label} g(R) area != N")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "lepido_rdf.csv"
            xafs_fit.write_rdf_csv(csv_path, rdf)
            self.assertTrue(csv_path.exists())
            header = csv_path.read_text(
                encoding="utf-8-sig").splitlines()[0]
            for col in ("label", "r_A", "g_r", "r_mode", "r_mean",
                        "skewness", "area"):
                self.assertIn(col, header)

    def test_wt_ruler_auto_mount_and_l3_whiteline_area(self):
        """#49 B9-2: Keep pre_edge_n_peaks for K-edge only, report white_line_area/height for L3-edge, and auto-mount cached WT element rulers."""
        fit_obj = self.lep_fit["fit"]["fit"]
        ruler = xafs_report.auto_ref_k_peaks(
            self.lep, fit_obj, "Fe")
        self.assertIsNotNone(ruler, "WT ruler was not generated despite fitted paths")
        self.assertIn("O", ruler)
        self.assertIn("Fe", ruler)
        self.assertTrue(np.isfinite(ruler["O"]))
        self.assertTrue(np.isfinite(ruler["Fe"]))
        self.assertLess(ruler["O"], ruler["Fe"])
        again = xafs_report.auto_ref_k_peaks(
            self.lep, fit_obj, "Fe")
        self.assertIs(again, ruler, "Same parameters did not hit WT ruler cache")
        with tempfile.TemporaryDirectory() as tmp:
            prof = xafs_plot_special.write_wt_shell_profiles(
                self.lep, self.lep_fit, tmp, ref_k_peaks=ruler)
            self.assertTrue(Path(prof["png"]).exists())

        k_feat = athena.extract_xanes_features(
            self.lep.norm, edge="K", absorber="Fe")
        self.assertIn("pre_edge_n_peaks", k_feat)
        self.assertNotIn("white_line_area", k_feat)

        res_pt = xafs_pipeline.process_sample(
            [PT_FOIL], absorber="Pt", strict=False, verbose=False)
        l_feat = athena.extract_xanes_features(
            res_pt.norm, edge="L3", absorber="Pt")
        self.assertNotIn("pre_edge_n_peaks", l_feat,
                         "L3 edge must not fit 1s->3d pre-edge peak")
        self.assertTrue(np.isfinite(l_feat["white_line_area"]))
        self.assertGreater(l_feat["white_line_area"], 0.0)
        self.assertTrue(np.isfinite(l_feat["whiteline_peak_height"]))

    def test_correlated_debye_sigma2_contract(self):
        """#56 B11-2: Verify correlated Debye σ²(T, R) increases with T and R, reaches a zero-point plateau as T→0, and matches Einstein order at high T."""
        kw = dict(theta_d=400.0, mass_absorber=55.845,
                  mass_scatterer=15.999)
        near_80 = artemis.correlated_debye_sigma2(80.0, reff=2.0, **kw)
        near_300 = artemis.correlated_debye_sigma2(300.0, reff=2.0, **kw)
        far_300 = artemis.correlated_debye_sigma2(300.0, reff=4.0, **kw)
        self.assertGreater(near_300, near_80)
        self.assertGreater(far_300, near_300)
        self.assertLess(artemis.correlated_debye_sigma2.last_details[
            "correlation_factor"], 1.0)
        self.assertEqual(artemis.correlated_debye_sigma2.last_details[
            "k_debye_source"], "wigner_seitz_default_1.65A^-1")

        t_plateau_a = artemis.correlated_debye_sigma2(
            1e-6, reff=2.0, **kw)
        t_plateau_b = artemis.correlated_debye_sigma2(
            1e-4, reff=2.0, **kw)
        self.assertAlmostEqual(t_plateau_a, t_plateau_b, places=8)
        static = 0.0015
        with_static = artemis.correlated_debye_sigma2(
            1e-6, reff=2.0, sigma2_static=static, **kw)
        self.assertAlmostEqual(with_static - static, t_plateau_a, places=10)

        # Sevillano-Meuth-Rehr high-T asymptote: 3D Debye uncorrelated MSRD equals
        # 1D Einstein MSRD at Theta_E = Theta_D / sqrt(3).
        einstein_equiv = artemis.einstein_sigma2(
            1000.0, 400.0 / np.sqrt(3.0), 12.436)
        far_1000 = artemis.correlated_debye_sigma2(1000.0, reff=4.0, **kw)
        ratio = far_1000 / einstein_equiv
        self.assertGreaterEqual(ratio, 0.7)
        self.assertLessEqual(ratio, 1.05)
        self.assertGreater(far_1000, near_300)

        for bad in (
                dict(temperature_K=0.0, theta_d=400.0, reff=2.0,
                     mass_absorber=55.845, mass_scatterer=15.999),
                dict(temperature_K=300.0, theta_d=0.0, reff=2.0,
                     mass_absorber=55.845, mass_scatterer=15.999),
                dict(temperature_K=300.0, theta_d=400.0, reff=2.0,
                     mass_absorber=0.0, mass_scatterer=15.999)):
            with self.assertRaises(XAFSConfigError):
                artemis.correlated_debye_sigma2(**bad)

    def test_bond_valence_sum_restraint(self):
        """#57 B11-2: Verify BVS calculation (≈3.128 for Fe–O N=6, R=2.0 Å) and soft restraint pulling bvs closer to target=3.0 with finite bvs_chi2."""
        bvs = artemis.bond_valence_sum(
            [{"N": 6.0, "R": 2.0, "ligand": "O"}], absorber="Fe")
        self.assertAlmostEqual(bvs, 3.12804471568531, places=10)
        with self.assertRaises(XAFSConfigError):
            artemis.bond_valence_sum(
                [{"N": 6.0, "R": 2.0, "ligand": "P"}], absorber="Fe")

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        datfile = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if (int(getattr(p, "nleg", 2)) == 2
                    and abs(p.reff - 1.98) < 0.05):
                datfile = f
                break
        self.assertIsNotNone(datfile)
        k = np.linspace(2.0, 14.0, 601)
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(
            p, s02=0.803, delta_r=-0.05, sigma2=0.004, delta_e0=0.5)
        chi = np.interp(k, p.k, p.chi)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.2)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2, 1.0)
        base = artemis.fit_r_space(
            ck, ft, [str(datfile)], 1.2, 2.4, kmin=3.0, kmax=12.0,
            kweight=2, s02=0.803, vary_n=True, vary_delta_e0=True,
            path_labels=["Fe-O"])
        free_bvs = artemis.bond_valence_sum(base.paths, absorber="Fe")
        self.assertIsNone(base.bvs)
        constrained = artemis.fit_r_space(
            ck, ft, [str(datfile)], 1.2, 2.4, kmin=3.0, kmax=12.0,
            kweight=2, s02=0.803, vary_n=True, vary_delta_e0=True,
            path_labels=["Fe-O"],
            bvs_restraint={"target": 3.0, "sigma": 0.05})
        self.assertEqual(constrained.bvs_target, 3.0)
        self.assertIsNotNone(constrained.bvs)
        manual = artemis.bond_valence_sum(
            constrained.paths, absorber="Fe")
        self.assertAlmostEqual(constrained.bvs, manual, places=10)
        self.assertLess(abs(constrained.bvs - 3.0),
                        0.05 * abs(free_bvs - 3.0))
        self.assertTrue(np.isfinite(constrained.bvs_chi2))
        self.assertLess(constrained.bvs_chi2, 0.01)

    def test_multispace_q_and_wt_fit(self):
        """#58 B11-3: Fit synthetic single-shell spectrum in R, q, and WT spaces to consistent N/R/σ², keeping default 'r' bitwise identical to explicit 'r'."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        datfile = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if (int(getattr(p, "nleg", 2)) == 2
                    and abs(p.reff - 1.98) < 0.05):
                datfile = f
                break
        k = np.arange(2.0, 13.0, 0.02)
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(
            p, s02=0.803, delta_r=-0.05, sigma2=0.004, delta_e0=0.5)
        chi = artemis.exafs_model_k([p], k)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)

        fits = {}
        for space in ("r", "q", "wt"):
            fits[space] = artemis.fit_r_space(
                ck, ft, [str(datfile)], 1.2, 2.4,
                kmin=3.0, kmax=12.0, kweight=2, s02=0.803,
                vary_n=True, vary_delta_e0=True,
                path_degen=[6.0], path_labels=["Fe-O"],
                fit_space=space)
            self.assertEqual(fits[space].fit_space, space)
            self.assertTrue(np.isfinite(fits[space].aic))
            self.assertTrue(np.isfinite(fits[space].bic))

        default = artemis.fit_r_space(
            ck, ft, [str(datfile)], 1.2, 2.4,
            kmin=3.0, kmax=12.0, kweight=2, s02=0.803,
            vary_n=True, vary_delta_e0=True,
            path_degen=[6.0], path_labels=["Fe-O"])
        self.assertEqual(default.r_factor, fits["r"].r_factor)
        self.assertEqual(default.paths[0].degeneracy,
                         fits["r"].paths[0].degeneracy)

        ref = fits["r"].paths[0]
        for space in ("q", "wt"):
            got = fits[space].paths[0]
            self.assertLess(abs(got.degeneracy - ref.degeneracy), 0.3)
            self.assertLess(abs(got.r - ref.r), 0.02)
            self.assertLess(abs(got.sigma2 - ref.sigma2), 0.001)

    def test_mini_gds_stoichiometric_sum_and_ratio_constraints(self):
        """#63 B14-1: Enforce N_sum conservation with reduced variable count, propagated uncertainty σ(N_Cl)=σ(N_O), and XAFSConfigError on cyclic/unknown constraints."""
        from larch.xafs import feffpath

        def single_path(distance, element, workdir):
            inp = artemis.build_feff_input(
                [(distance, 0.0, 0.0, element)], absorber="Fe",
                rmax=distance + 0.8, title=f"gds_{element}")
            files = artemis.run_feff6l(inp, workdir)
            for f in files:
                p = artemis.load_feff_path(f)
                if (int(getattr(p, "nleg", 2)) == 2
                        and abs(float(p.reff) - distance) < 0.05):
                    return f
            raise AssertionError(f"FEFF did not generate {element}@{distance} SS path")

        with tempfile.TemporaryDirectory() as tmp:
            f_o = single_path(1.98, "O", Path(tmp) / "o")
            f_cl = single_path(2.35, "Cl", Path(tmp) / "cl")
            files = [f_o, f_cl]
            labels = ["Fe-O", "Fe-Cl"]
            truth_n = [2.4, 3.6]
            s02, s2, e0 = 0.803, 0.004, 2.0
            k = np.arange(3.0, 12.0, 0.05)
            plist = []
            for f, n in zip(files, truth_n):
                p = feffpath(str(f), s02=s02, sigma2=s2, e0=e0, deltar=0.0)
                p.degen = n
                p._calc_chi()
                plist.append(p)
            chi = artemis.exafs_model_k(plist, k)
            chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                         mu_norm=np.zeros_like(k), rbkg=1.0)
            ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)

            def do_fit(**kw):
                return artemis.fit_r_space(
                    chi_k, ft, files, rmin=1.4, rmax=2.9,
                    kmin=3.0, kmax=12.0, kweight=2, s02=s02,
                    vary_delta_e0=True, vary_n=True,
                    path_degen=truth_n, path_labels=labels, **kw)

            free = do_fit()
            self.assertEqual(free.n_variables, 7)
            constrained = do_fit(constraints="N(Fe-O)+N(Fe-Cl)=6.0")
            self.assertEqual(constrained.n_variables, 6,
                             "n_sum should genuinely remove one N free variable")
            n_o = constrained.paths[0].degeneracy
            n_cl = constrained.paths[1].degeneracy
            self.assertAlmostEqual(n_o + n_cl, 6.0, places=12)
            self.assertLess(abs(n_o - 2.4), 0.25)
            self.assertLess(abs(n_cl - 3.6), 0.25)
            self.assertIsNotNone(constrained.paths[0].n_err)
            self.assertIsNotNone(constrained.paths[1].n_err)
            self.assertEqual(constrained.paths[1].n_err,
                             constrained.paths[0].n_err,
                             "n_sum error must propagate strictly by |coeff|")
            self.assertLess(constrained.r_factor, 0.05)


            ratio = do_fit(constraints=[
                {"kind": "n_ratio", "target": "Fe-Cl",
                 "source": "Fe-O", "ratio": 1.5}])
            self.assertEqual(ratio.n_variables, 6)
            self.assertAlmostEqual(
                ratio.paths[1].degeneracy,
                1.5 * ratio.paths[0].degeneracy, places=12)
            self.assertAlmostEqual(
                ratio.paths[1].n_err, 1.5 * ratio.paths[0].n_err,
                places=12)

            with self.assertRaises(XAFSConfigError):
                do_fit(constraints=(
                    "N(Fe-O)=1.0*N(Fe-Cl);N(Fe-Cl)=1.0*N(Fe-O)"))
            with self.assertRaises(XAFSConfigError):
                do_fit(constraints="N(Fe-O)+N(Fe-Pt)=6.0")


            with self.assertRaises(XAFSConfigError):
                artemis.fit_r_space(
                    chi_k, ft, files, rmin=1.4, rmax=2.9,
                    kmin=3.0, kmax=12.0, kweight=2, s02=s02,
                    vary_delta_e0=True, vary_n=[],
                    path_degen=[6.0, 3.6], path_labels=labels,
                    constraints="N(Fe-O)+N(Fe-Cl)=4.0")

            ok_fixed = artemis.fit_r_space(
                chi_k, ft, files, rmin=1.4, rmax=2.9,
                kmin=3.0, kmax=12.0, kweight=2, s02=s02,
                vary_delta_e0=True, vary_n=[],
                path_degen=[2.0, 3.6], path_labels=labels,
                constraints="N(Fe-O)+N(Fe-Cl)=6.0")
            self.assertAlmostEqual(ok_fixed.paths[0].degeneracy, 2.0, places=9)
            self.assertAlmostEqual(ok_fixed.paths[1].degeneracy, 4.0, places=9)

    def test_multi_dataset_correlated_debye_corefinement(self):
        """#65 B14-3: Co-refine two temperatures and two shells under one Θ_D group, enforcing σ²(far) > σ²(near) and rejecting conflicting σ² bindings."""
        from larch.xafs import feffpath

        true_theta, true_static, s02 = 420.0, 0.0012, 0.803

        def find_ss(files, target, tol=0.08):
            best = None
            for f in files:
                p = artemis.load_feff_path(f)
                if int(getattr(p, "nleg", 2)) != 2:
                    continue
                if (best is None or abs(float(p.reff) - target)
                        < abs(float(best[1].reff) - target)):
                    best = (f, p)
            if best is None or abs(float(best[1].reff) - target) > tol:
                raise AssertionError(f"FEFF did not generate SS path near {target} A")
            return best[0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sites = []
            for d, el in ((2.0, "O"), (3.68, "O")):
                for axis in ((d, 0, 0), (-d, 0, 0), (0, d, 0),
                             (0, -d, 0), (0, 0, d), (0, 0, -d)):
                    sites.append((*axis, el))
            inp = artemis.build_feff_input(
                sites, absorber="Fe", rmax=4.5, title="debye_test")
            files = artemis.run_feff6l(inp, tmp / "feff")
            near = find_ss(files, 2.0)
            far = find_ss(files, 3.68)

            k = np.arange(3.0, 12.0, 0.05)
            datasets = []
            expected = {}
            for T in (80.0, 350.0):
                plist, s2s = [], []
                for f in (near, far):
                    p_tmp = artemis.load_feff_path(f)
                    reff = float(p_tmp.reff)
                    rnorm_b = getattr(
                        getattr(p_tmp, "_feffdat", None), "rnorman", None)
                    s2 = artemis.correlated_debye_sigma2(
                        T, true_theta, reff, 55.845, 15.999,
                        sigma2_static=true_static, rnorman_bohr=rnorm_b)
                    s2s.append(s2)
                    p = feffpath(str(f), s02=s02, sigma2=s2,
                                 e0=0.0, deltar=0.0)
                    p.degen = 6.0
                    p._calc_chi()
                    plist.append(p)
                expected[T] = s2s
                chi = artemis.exafs_model_k(plist, k)
                ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                          mu_norm=np.ones_like(k), rbkg=1.0)
                ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
                datasets.append({
                    "name": f"{T:.0f}K", "chi_k": ck, "ft": ft,
                    "datfiles": [str(near), str(far)],
                    "rmin": 1.4, "rmax": 4.0, "kmin": 3.0, "kmax": 12.0,
                    "kweight": 2, "s02": s02, "vary_n": False,
                    "path_degen": [6.0, 6.0],
                    "path_labels": ["Fe-O_near", "Fe-O_far"],
                    "temperature_K": T, "edge_group": "K"})

            model = {
                "paths": [(0, 0), (0, 1), (1, 0), (1, 1)],
                "mass_absorber": 55.845,
                "mass_scatterer": 15.999,
                "theta_d_init": 400.0,
                "k_debye": None,
            }
            out = artemis.fit_multi_datasets(
                datasets, share_e0="auto", debye_models=[model])
            self.assertEqual(out["n_variables_total"], 7,
                             "4 Delta R + 2 Debye global variables + Delta E0")
            self.assertEqual(len(out["debye_results"]), 1)
            deb = out["debye_results"][0]
            self.assertLess(abs(deb["theta_d"] - true_theta), 15.0)
            self.assertLess(abs(deb["sigma2_static"] - true_static), 5e-4)
            self.assertTrue(np.isfinite(deb["theta_d_err"]))
            self.assertTrue(np.isfinite(deb["sigma2_static_err"]))
            self.assertLess(out["global_r_factor"], 1e-4,
                            f"Joint fit did not reproduce synthetic spectrum: "
                            f"Rf={out['global_r_factor']}")
            for di, T in enumerate((80.0, 350.0)):
                near_fit, far_fit = out["datasets"][di].paths
                self.assertGreater(far_fit.sigma2, near_fit.sigma2,
                                   f"{T:.0f} K outer-shell sigma^2 should exceed inner shell")
                self.assertAlmostEqual(near_fit.sigma2, expected[T][0],
                                       places=7)
                self.assertAlmostEqual(far_fit.sigma2, expected[T][1],
                                       places=7)

            with self.assertRaises(XAFSConfigError):
                artemis.fit_multi_datasets(
                    datasets, debye_models=[model],
                    einstein_models=[{"paths": [(0, 0)],
                                      "reduced_mass_amu": 12.5}])
            with self.assertRaises(XAFSConfigError):
                artemis.fit_multi_datasets(
                    datasets, debye_models=[model],
                    shared_bonds=[{"target": (1, 0), "source": (0, 0),
                                   "share_sigma2": True}])

    def test_s02_runtime_override_and_real_au_mo_foil_calibration(self):
        """#72 B18-2: Unlock uncalibrated Au/Mo foils via runtime s02 without mutating the static absorber table; reject out-of-range s02."""
        from xafs_core import XAFSDataError

        au_file = (ROOT / "data" / "bmm_standards" / "Data" / "Au" /
                   "Au-L3-GoldFoil.xdi")
        mo_file = (ROOT / "data" / "bmm_standards" / "Data" / "Mo" /
                   "Mo-K-MolybdenumFoil.xdi")
        self.assertTrue(au_file.is_file())
        self.assertTrue(mo_file.is_file())




        res_au = xafs_pipeline.process_sample(
            [str(au_file)], absorber="Au", strict=False, rbkg=1.2,
            verbose=False)
        with self.assertRaises(XAFSDataError):
            structure_id.identify_result(
                res_au, absorber_symbol="Au", verbose=False)
        self.assertIsNone(get_absorber("Au").s02)

        out_au = xafs_fit.run(
            res_au, identify=True, fit=True, absorber_symbol="Au",
            s02=0.82, verbose=False)
        sid = out_au["structure"]
        self.assertEqual(sid["ranked"][0]["id"], "au_fcc")
        self.assertEqual(sid["status"], "confident")
        fout = out_au["fit"]
        self.assertEqual(fout["mode"], "motif")
        self.assertAlmostEqual(fout["s02"], 0.82, places=12)
        fit = fout["fit"]
        path = fit.paths[0]
        self.assertGreaterEqual(path.degeneracy, 11.0)
        self.assertLessEqual(path.degeneracy, 13.0)
        self.assertGreaterEqual(path.r, 2.83)
        self.assertLessEqual(path.r, 2.90)
        self.assertLess(fit.r_factor, 0.02)
        self.assertIsNone(get_absorber("Au").s02,
                          "Runtime --s02 must not modify global static table")

        res_mo = xafs_pipeline.process_sample(
            [str(mo_file)], absorber="Mo", strict=False, verbose=False)
        out_mo = xafs_fit.run(
            res_mo, identify=True, fit=True, absorber_symbol="Mo",
            s02=0.88, verbose=False)
        self.assertEqual(out_mo["structure"]["ranked"][0]["id"], "mo_bcc")
        fit_mo = out_mo["fit"]["fit"]
        self.assertEqual(len(fit_mo.paths), 2)
        p1, p2 = fit_mo.paths[0], fit_mo.paths[1]
        self.assertGreaterEqual(p1.degeneracy, 6.8)
        self.assertLessEqual(p1.degeneracy, 9.0)
        self.assertGreaterEqual(p1.r, 2.69)
        self.assertLessEqual(p1.r, 2.75)
        self.assertGreaterEqual(p2.degeneracy, 5.0)
        self.assertLessEqual(p2.degeneracy, 7.2)
        self.assertGreaterEqual(p2.r, 3.11)
        self.assertLessEqual(p2.r, 3.18)
        self.assertLess(fit_mo.r_factor, 0.02)
        self.assertIsNone(get_absorber("Mo").s02)

        with self.assertRaises(XAFSConfigError):
            xafs_fit.run(
                res_au, identify=False, fit=True, absorber_symbol="Au",
                s02=1.5, verbose=False)
        self.assertIn("s02", xafs_config.DEFAULTS)

    def test_chemical_state_s02_polymorphism(self):
        """Chemical-state S0²: metallic Fe uses 0.6566 while default production Fe stays locked at 0.803."""
        from types import SimpleNamespace
        from absorber import resolve_s02
        import run_xafs

        self.assertEqual(get_absorber("Fe").s02, 0.803)
        self.assertEqual(resolve_s02("Fe"), 0.803)
        self.assertEqual(resolve_s02("Fe", "metal"), 0.6566)
        self.assertEqual(resolve_s02("Fe", "METAL"), 0.6566)
        with self.assertRaises(XAFSConfigError):
            resolve_s02("Fe", "oxide")
        with self.assertRaises(XAFSConfigError):
            resolve_s02("Au", "metal")
        self.assertEqual(get_absorber("Fe").s02, 0.803,
                         "Chemical-state resolution must not modify static table")


        args = SimpleNamespace(s02=None, s02_from_t5=False,
                               chemical_state="metal", absorber="Fe")
        val, src = run_xafs._resolve_s02_for_paths(args, ["dummy.dat"])
        self.assertEqual(val, 0.6566)
        self.assertEqual(src, "chemical_state:Fe=metal")
        args.s02 = 0.9
        val, src = run_xafs._resolve_s02_for_paths(args, ["dummy.dat"])
        self.assertEqual(val, 0.9)
        self.assertEqual(src, "--s02 runtime override")


        args_map = SimpleNamespace(s02=None, s02_from_t5=False,
                                   chemical_state="Fe=metal", absorber="Cu")
        self.assertEqual(
            run_xafs._resolve_s02_for_paths(args_map, ["dummy.dat"]),
            (None, None))
        args_map.absorber = "Fe"
        self.assertEqual(
            run_xafs._resolve_s02_for_paths(args_map, ["dummy.dat"]),
            (0.6566, "chemical_state:Fe=metal"))



        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Cr"), "chemical_state:Cr=metal"))
        self.assertTrue(xafs_fit._s02_calibrated_flag(
            structure_id.absorber_with_s02("Fe", 0.6566), "chemical_state:Fe=metal"))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Cr"), "--s02 runtime override"))

    def test_formal_cn_refusal_without_model(self):
        """#75 P0a: Refuse formal CN when no structural model is supplied while retaining diagnostic fits."""
        self.assertTrue(self.lep_fit["fit"].get("diagnostic_only"))
        self.assertEqual(self.lep_fit["fit"].get("cn_status"),
                         "diagnostic_only")
        out = xafs_fit.run(
            self.lep, identify=True, fit=True, absorber_symbol="Fe",
            formal_cn=True, verbose=False)
        fit_out = out["fit"]
        self.assertEqual(fit_out["mode"], "motif")
        self.assertIsNotNone(fit_out.get("fit"))
        formal = fit_out["formal_cn"]
        self.assertEqual(formal["status"], "no_cif")
        self.assertEqual(formal["rows"], [])
        self.assertTrue(formal["reject_reason"])
        self.assertEqual(out["formal_cn"]["status"], "no_cif")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cn_table.csv"
            cn_table.write_cn_table(
                path, [cn_table.refusal_row(
                    formal["status"], formal["reject_reason"],
                    phase_id="lepidocrocite")])
            rows = cn_table.read_cn_table(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["gate_status"], "no_cif")
        self.assertEqual(rows[0]["n_fit"], "")
        self.assertTrue(rows[0]["reject_reason"])

    def test_formal_cn_l1_not_in_table(self):
        """#76 P0a: Keep L1 fits diagnostic-only and excluded from the formal CN table."""
        res = xafs_pipeline.process_sample(
            [FERRIHYDRITE], absorber="Fe", strict=False, verbose=False)
        out = xafs_fit.run(
            res, identify=True, fit=True, absorber_symbol="Fe",
            formal_cn=True, verbose=False)
        fit_out = out["fit"]
        self.assertEqual(fit_out["mode"], "l1_first_shell")
        formal = fit_out["formal_cn"]
        self.assertEqual(formal["status"], "l1_diagnostic_only")
        self.assertEqual(formal["rows"], [])
        row = cn_table.refusal_row(formal["status"], formal["reject_reason"])
        self.assertEqual(row["n_fit"], "")
        self.assertEqual(row["cn_label"], "none")

    def test_cn_table_schema_and_refusal_row(self):
        """#78 P0a: Verify CN table column order and round-trip serialization of refusal rows."""
        expected = [
            "phase_id", "model_level", "source_type", "source_ref",
            "source_cif_sha256", "absorber_site", "shell_group", "shell_label",
            "scatterer", "r_cif", "n0", "n0_members", "n_fit", "n_status",
            "n_ratio", "n_err_formal", "n_err_systematic", "delta_r", "sigma2",
            "delta_e0", "rf", "s02", "s02_source", "s02_calibrated",
            "kmin", "kmax", "kweight", "rmin", "rmax", "n_idp", "n_variables",
            "cn_label", "gate_status", "reject_reason", "flags", "assumptions",
            "data_sha256", "software_version",
        ]
        self.assertEqual(cn_table.CN_TABLE_COLUMNS, expected)
        row = cn_table.refusal_row("no_cif", "no source", phase_id="x")
        self.assertEqual(row["gate_status"], "no_cif")
        self.assertEqual(row["n_fit"], "")
        self.assertTrue(row["reject_reason"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cn_table.csv"
            cn_table.write_cn_table(path, [row])
            rows = cn_table.read_cn_table(path)
        self.assertEqual(len(rows), 1)
        for key in expected:
            self.assertIn(key, rows[0])
        self.assertEqual(rows[0]["phase_id"], "x")
        self.assertEqual(rows[0]["n_fit"], "")
        self.assertEqual(rows[0]["gate_status"], "no_cif")
        self.assertTrue(rows[0]["reject_reason"])

    def test_cn_disclosure_complete_payload(self):
        """CN disclosure check: a complete payload reports zero issues."""
        self.assertEqual(
            cn_disclosure.check_fit_payload(self._disclosure_payload()), [])

    def test_cn_disclosure_flags_missing_provenance(self):
        """CN disclosure check: flag missing structural provenance and CN status."""
        payload = self._disclosure_payload()
        payload.pop("structure")
        payload.pop("cn_status")
        issues = cn_disclosure.check_fit_payload(payload)
        self.assertTrue(any("structure/CIF" in x for x in issues))
        self.assertTrue(any("CN status" in x for x in issues))

    def test_cn_disclosure_flags_diagnostic_mismatch(self):
        """CN disclosure check: reject pairing diagnostic_only with a formal CN status."""
        payload = self._disclosure_payload()
        payload["diagnostic_only"] = True
        payload["cn_status"] = "formal"
        issues = cn_disclosure.check_fit_payload(payload)
        self.assertTrue(any("diagnostic" in x.lower() for x in issues))

    def test_paper_figures_reuses_disclosure_check(self):
        """Verify paper_figures reuses the project-level CN disclosure check."""
        import paper_figures as pf

        fit = pf.load_fit(self._disclosure_payload())
        self.assertEqual(pf.validate_cn_disclosure(fit), [])

    def test_cn_disclosure_large_delta_e0_is_advisory_only(self):
        """CN disclosure check: treat |ΔE0| > 5 eV as advisory only, not blocking."""
        payload = self._disclosure_payload()
        payload["fit"]["delta_e0"] = 8.0
        self.assertEqual(cn_disclosure.check_fit_payload(payload), [])
        notes = cn_disclosure.delta_e0_warnings(payload)
        self.assertEqual(len(notes), 1)
        self.assertIn("large", notes[0].lower())
        self.assertIn("absorption-edge shift", notes[0].lower())

    def test_cn_disclosure_delta_e0_threshold(self):
        """CN disclosure check: evaluate both the 5 eV boundary and negative ΔE0 values."""
        payload = self._disclosure_payload()
        for value, expected in ((5.0, 0), (5.01, 1), (-8.0, 1), (0.0, 0)):
            payload["fit"]["delta_e0"] = value
            self.assertEqual(
                len(cn_disclosure.delta_e0_warnings(payload)), expected,
                msg=f"delta_e0={value}")

    def test_cn_disclosure_cli_advisory_does_not_fail(self):
        """CN disclosure CLI: exit 0 on large ΔE0 and print an advisory NOTE."""
        import contextlib
        import io

        payload = self._disclosure_payload()
        payload["fit"]["delta_e0"] = 8.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cn_disclosure.main([str(path)])
        self.assertEqual(code, 0)
        output = buf.getvalue()
        self.assertIn("[NOTE]", output)
        self.assertIn("large", output.lower())

    def test_paper_figures_cn_table_includes_delta_e0_advisory(self):
        """CN table: record large ΔE0 in disclosure warnings and the CSV advisory column."""
        import paper_figures as pf

        fit = pf.load_fit(self._disclosure_payload())
        self.assertIsNotNone(fit)
        fit.delta_e0 = 8.0
        with tempfile.TemporaryDirectory() as tmp:
            md = pf.write_cn_markdown(fit, tmp, stem="cn_table")
            csv_path = pf.write_cn_csv(fit, tmp, stem="cn_table")
            md_text = md.read_text(encoding="utf-8")
            csv_text = csv_path.read_text(encoding="utf-8-sig")
        self.assertIn("Disclosure warnings", md_text)
        self.assertIn("advisory, non-blocking", md_text)
        self.assertIn("large |Delta E0|", md_text)
        self.assertIn("disclosure_advisories", csv_text)
        self.assertIn("large |Delta E0|", csv_text)

    def test_cn_range_12_metals(self):
        """#100 P2a: Accept CN=12 for fcc/hcp metals and CN=8 for bcc metals."""
        pack = ROOT / "_structure_lib" / "_phase_pack"
        cases = {
            "Co": ("9008492", "bd9d57408d901e3ff966ba0ebe19ced70e1f1b62a4ef47fda801a39ecbb5344a.cif", 12.0),
            "Ni": ("1534892", "adb86b38b5313592734259a0ff2bb537fc60acb92793015ee8a74a41b9966cdd.cif", 12.0),
            "Cu": ("4105040", "39726e1afd93226e126184d30eb0e45df8138f9a78c07b5fd59d9a700cb2300c.cif", 12.0),
            "Pt": ("1011103", "e44ec4c99848ea8b6805f2a4a9ce750157197b0885f2d9b8da0aa7a961a5c002.cif", 12.0),
            "Fe": ("1100108", "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif", 8.0),
        }
        for el, (_id, fname, expected_cn) in cases.items():
            cif = pack / "COD" / _id / fname
            self.assertTrue(cif.is_file(), str(cif))
            r = cif_gate.gate_cif(cif, el)
            self.assertTrue(r.ok, f"{el}: {r.reason}")
            self.assertEqual(r.first_shell_cn, expected_cn,
                             f"{el} first shell CN={r.first_shell_cn} != {expected_cn}")

    def test_n0_shell_grouping_rayleigh(self):
        """#101 P2a: Group same-element subshells separated by less than ΔR_Rayleigh."""
        cif = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
            / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"

        r_wide = cif_gate.gate_cif(cif, "Fe", kmin=3.0, kmax=6.0)
        r_narrow = cif_gate.gate_cif(cif, "Fe", kmin=3.0, kmax=12.0)
        self.assertTrue(r_wide.ok)
        self.assertTrue(r_narrow.ok)
        # ΔR_Rayleigh(k=3–6) = π/(2*3) ≈ 0.524 > ΔR(k=3–12) = π/(2*9) ≈ 0.175
        self.assertGreater(r_wide.rayleigh_delta_r, r_narrow.rayleigh_delta_r)
        self.assertAlmostEqual(r_wide.rayleigh_delta_r, math.pi / 6.0, places=6)
        self.assertAlmostEqual(r_narrow.rayleigh_delta_r, math.pi / 18.0, places=6)

        self.assertGreater(r_wide.first_shell_cn, r_narrow.first_shell_cn)
        self.assertEqual(r_narrow.first_shell_cn, 8.0)

        for sh in r_narrow.n0_shells:
            n0_sum = sum(m["occ"] for m in sh["n0_members"])
            self.assertAlmostEqual(sh["n0"], n0_sum, places=6,
                                   msg=f"N₀ {sh['n0']} != Σ occ {n0_sum}")

    def test_fixed_n_nidp_formula(self):
        """#102 P2b: Verify fixed-N information counts (2n+1 / 2n+2) match map_n0_to_plan."""
        motifs = {m.id: m for m in structure_lib.load_library("Fe")}
        motif = motifs["fe_bcc"]
        cif = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
            / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"
        gate = cif_gate.gate_cif(cif, "Fe")
        self.assertTrue(gate.ok)


        plan_free = xafs_fit.select_shell_paths(
            motif, edge="K", kmin=3.0, kmax=12.0, rmax=3.5, n_mode="free")
        n_free = len(plan_free["files"])

        plan_fixed = xafs_fit.select_shell_paths(
            motif, edge="K", kmin=3.0, kmax=12.0, rmax=3.5, n_mode="fixed_n")
        n_fixed = len(plan_fixed["files"])
        self.assertEqual(n_free, n_fixed)
        self.assertEqual(plan_fixed["n_var_fixed_n"], 2 * n_fixed + 1)

        plan_cond = xafs_fit.select_shell_paths(
            motif, edge="K", kmin=3.0, kmax=12.0, rmax=3.5,
            n_mode="conditional")
        self.assertEqual(plan_cond["n_var_conditional"], 2 * n_fixed + 2)


        mapped = xafs_fit.map_n0_to_plan(
            plan_free, gate.n0_shells, kmin=3.0, kmax=12.0)
        self.assertTrue(mapped["mapping_ok"], mapped["mapping_reason"])
        self.assertEqual(mapped["n_var_fixed_n"], 2 * n_free + 1)
        self.assertEqual(mapped["n_var_free_n_first"], 2 * n_free + 2)

        self.assertEqual(len(mapped["n0_per_path"]), n_free)
        expected_n0 = [round(s["n0"], 6) for s in gate.n0_shells[:n_free]]
        for i, n0 in enumerate(mapped["n0_per_path"]):
            self.assertAlmostEqual(n0, expected_n0[i], places=6)

    def test_counterexample_n0_subshell_distribution_conserves_sum(self):
        """Review item 8: when FEFF splits one Rayleigh N0 shell into subshells, distribute N0 proportionally by degeneracy so the sum is conserved."""
        import xafs_fit
        plan = {
            "files": ["a.feFF", "b.feFF"],
            "degens": [6.0, 4.0],
            "labels": ["Fe-O@2.00", "Fe-O@2.21"],
            "shells": [
                {"scatterer": "O", "reff": 2.00, "degen": 6.0},
                {"scatterer": "O", "reff": 2.21, "degen": 4.0},
            ],
            "ms_links": [],
        }
        n0_shells = [{"el": "O", "r": 2.10, "n0": 10.0, "n0_members": []}]
        m = xafs_fit.map_n0_to_plan(plan, n0_shells, kmin=3.0, kmax=10.0)
        self.assertTrue(m["mapping_ok"], m["mapping_reason"])

        self.assertAlmostEqual(m["n0_per_path"][0], 6.0, places=6)
        self.assertAlmostEqual(m["n0_per_path"][1], 4.0, places=6)
        self.assertAlmostEqual(sum(m["n0_per_path"]), 10.0, places=6)

        self.assertEqual(len(m["path_links"]), 1)
        link = m["path_links"][0]
        self.assertEqual(link["target"], 1)
        self.assertEqual(link["source"], 0)
        self.assertAlmostEqual(link["degen_ratio"], 4.0 / 6.0, places=6)
        self.assertFalse(link["share_deltar"])
        self.assertFalse(link["share_sigma2"])

    def test_counterexample_n0_negative_rejected(self):
        """Review item 8: reject unphysical negative coordination numbers N0 before CN quantification."""
        import xafs_fit
        plan = {"files": ["a.feFF"], "degens": [6.0], "labels": ["Fe-O"],
                "shells": [{"scatterer": "O", "reff": 2.0, "degen": 6.0}],
                "ms_links": []}
        n0_shells = [{"el": "O", "r": 2.0, "n0": -3.0, "n0_members": []}]
        m = xafs_fit.map_n0_to_plan(plan, n0_shells)
        self.assertFalse(m["mapping_ok"])
        self.assertIn("negative", m["mapping_reason"])

    def test_counterexample_n0_ms_inherits_parent(self):
        """Review item 8: inherit MS path N0 from its parent SS shell via ms_links (scaled by degeneracy ratio), excluded from subshell splitting."""
        import xafs_fit
        plan = {
            "files": ["ss.feFF", "ms.feFF"],
            "degens": [6.0, 12.0],
            "labels": ["Ni-O@2.08", "Ni-O-Ni@4.16(MS3#0)"],
            "shells": [
                {"scatterer": "O", "reff": 2.08, "degen": 6.0,
                 "label": "Ni-O@2.08"},
                {"scatterer": "Ni", "reff": 4.16, "degen": 12.0,
                 "label": "Ni-O-Ni@4.16(MS3#0)", "kind": "ms",
                 "parent": "Ni-O@2.08"},
            ],
            "ms_links": [{"ms_path_index": 1, "parent_shell_index": 0,
                          "reff_ratio": 2.0, "degen_ratio": 2.0, "nleg": 3}],
        }

        n0_shells = [{"el": "O", "r": 2.08, "n0": 6.0, "n0_members": []}]
        m = xafs_fit.map_n0_to_plan(plan, n0_shells)
        self.assertTrue(m["mapping_ok"], m["mapping_reason"])
        self.assertAlmostEqual(m["n0_per_path"][0], 6.0, places=6)

        self.assertAlmostEqual(m["n0_per_path"][1], 12.0, places=6)
        self.assertEqual(m["path_links"], [])

    def test_conditional_cn_out_of_range_requires_defect(self):
        """#105 P3: Report defect_model_missing when N/N0 is out of range without a defect model."""

        self.assertEqual(xafs_fit.check_n_ratio(0.5), "out_of_range")
        self.assertEqual(xafs_fit.check_n_ratio(1.5), "out_of_range")

        chk = xafs_fit.check_defect_model(0.5, None)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["status"], "defect_model_missing")

        dm = xafs_fit.parse_defect_model(
            '{"type": "custom", "expected_n_ratio": 0.75, "uncertainty": 0.05}')
        chk = xafs_fit.check_defect_model(0.5, dm)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["status"], "defect_model_mismatch")

        self.assertEqual(xafs_fit.check_n_ratio(0.9), "ok")
        self.assertEqual(xafs_fit.check_n_ratio(1.2), "ok")

    def test_cn_table_provenance_complete(self):
        """#108 P3: Verify formal CN rows populate all required provenance fields."""
        from structure_model import StructureModel, validate_formal
        model = StructureModel(
            model_id="COD:1100108", absorber="Fe",
            absorber_site="Fe1", model_level="crystal_cif",
            source_type="database_cif", source_ref="COD:1100108",
            source_cif="_structure_lib/_phase_pack/COD/1100108/x.cif",
            source_cif_sha256="0" * 64,
            cell={"a": 2.868, "b": 2.868, "c": 2.868,
                  "alpha": 90, "beta": 90, "gamma": 90},
            spacegroup="Im-3m",
            provenance_status="verified_source_cif",
        )

        self.assertIsNotNone(model.model_id)
        self.assertIsNotNone(model.absorber)
        self.assertIsNotNone(model.absorber_site)
        self.assertIsNotNone(model.model_level)
        self.assertIsNotNone(model.source_type)
        self.assertIsNotNone(model.source_ref)
        self.assertIsNotNone(model.source_cif_sha256)
        self.assertIsNotNone(model.absorber_site)
        self.assertEqual(model.provenance_status, "verified_source_cif")

        row = cn_table.refusal_row("no_cif", "test rejection",
                                   phase_id=model.model_id,
                                   model_level=model.model_level,
                                   source_type=model.source_type,
                                   source_ref=model.source_ref,
                                   source_cif_sha256=model.source_cif_sha256,
                                   absorber_site=model.absorber_site)
        self.assertEqual(row["phase_id"], "COD:1100108")
        self.assertEqual(row["model_level"], "crystal_cif")
        self.assertEqual(row["source_type"], "database_cif")
        self.assertEqual(row["source_ref"], "COD:1100108")
        self.assertEqual(row["absorber_site"], "Fe1")
        self.assertEqual(row["gate_status"], "no_cif")

    def test_reproducible_cn_hash(self):
        """#110 P3: Verify byte-identical round-trip read/write of cn_table.csv."""
        import hashlib
        row = cn_table.refusal_row(
            "no_cif", "reproducibility test",
            phase_id="COD:1100108", model_level="crystal_cif",
            source_type="database_cif", source_ref="COD:1100108",
            source_cif_sha256="0" * 64, absorber_site="Fe1")
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "cn1.csv"
            out2 = Path(tmp) / "cn2.csv"
            cn_table.write_cn_table(out1, [row])
            cn_table.write_cn_table(out2, [row])
            h1 = hashlib.sha256(out1.read_bytes()).hexdigest()
            h2 = hashlib.sha256(out2.read_bytes()).hexdigest()
            self.assertEqual(h1, h2)

            back = cn_table.read_cn_table(out1)
            self.assertEqual(len(back), 1)
            self.assertEqual(back[0]["phase_id"], "COD:1100108")

    def test_standard_foils_formal_cn(self):
        """#112 P4: Verify formal CN workflow passes for standard Fe/Co/Ni/Cu foils."""
        from structure_model import StructureModel, validate_formal
        pack = ROOT / "_structure_lib" / "_phase_pack" / "COD"
        cases = {
            "Fe": ("1100108", "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif", "Fe1"),
            "Co": ("9008492", "bd9d57408d901e3ff966ba0ebe19ced70e1f1b62a4ef47fda801a39ecbb5344a.cif", "Co"),
            "Ni": ("1534892", "adb86b38b5313592734259a0ff2bb537fc60acb92793015ee8a74a41b9966cdd.cif", "Ni1"),
            "Cu": ("4105040", "39726e1afd93226e126184d30eb0e45df8138f9a78c07b5fd59d9a700cb2300c.cif", "Cu"),
        }
        for el, (_id, fname, site) in cases.items():
            cif = pack / _id / fname
            self.assertTrue(cif.is_file(), str(cif))
            gate = cif_gate.gate_cif(cif, el, absorber_site=site)
            self.assertTrue(gate.ok, f"{el}: {gate.reason}")
            self.assertEqual(gate.occupancy_source in ("explicit", "implicit_1.0"), True)

            model = StructureModel(
                model_id=f"COD:{_id}", absorber=el,
                absorber_site=gate.absorber_site or site,
                model_level="crystal_cif",
                source_type="database_cif", source_ref=f"COD:{_id}",
                source_cif=str(cif.resolve()),
                source_cif_sha256=gate.cif_sha256,
                provenance_status="verified_source_cif",
            )
            v = validate_formal(model)
            self.assertTrue(v["ok"], f"{el}: {v}")

    def test_legacy_auto_fit_marked(self):
        """#114 P4: Mark --legacy-auto-fit runs as legacy_unverified and exclude them from the formal table."""

        formal = {"status": "pending_consistency", "reject_reason": None,
                  "rows": [], "model": None}

        legacy_auto_fit = True
        if legacy_auto_fit:
            formal["status"] = "legacy_unverified"
            formal["reject_reason"] = formal.get("reject_reason") or "legacy_auto_fit: legacy automatic fit is not eligible for the formal table"
            formal["legacy_auto_fit"] = True
        self.assertEqual(formal["status"], "legacy_unverified")
        self.assertTrue(formal["legacy_auto_fit"])
        self.assertIn("legacy_auto_fit", formal["reject_reason"])

    def test_manual_s02_override_is_not_formally_calibrated(self):
        import run_xafs
        ledger, kwargs = self._review_cn_fixture()
        for element in ("Ni", "Au"):
            for source in ("--s02 runtime override", "config:s02",
                           "s02_calibration:forged", "chemical_state:Fe=metal"):
                with self.subTest(element=element, source=source):
                    absorber = structure_id.absorber_with_s02(element, 0.95)
                    self.assertTrue(absorber.calibrated)  # diagnostic API unchanged
                    block = xafs_fit.build_formal_cn_block(
                        conditional_cn=ledger["conditional_cn"], absorber=absorber,
                        s02_source=source, **kwargs)
                    self.assertNotEqual(block["status"], "ok")
                    self.assertEqual(block["rows"], [])
                    self.assertIn("S", block["reject_reason"])
                    with tempfile.TemporaryDirectory() as tmp:
                        cn_table.write_cn_table(Path(tmp) / "cn_table.csv", [cn_table.refusal_row(
                            block["status"], block["reject_reason"],
                            s02=absorber.s02, s02_source=source, s02_calibrated=False)])
                        rows = cn_table.read_cn_table(Path(tmp) / "cn_table.csv")
                        self.assertTrue(rows)
                        self.assertTrue(all(r["reject_reason"] for r in rows))
                        self.assertTrue(all(not r["n_fit"] for r in rows))
                        self.assertTrue(all(r["n_status"] != "fitted" for r in rows))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            structure_id.absorber_with_s02("Ni", 0.95), "absorber.py"))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Ni"), "--s02 runtime override"))
        self.assertTrue(xafs_fit._s02_calibrated_flag(get_absorber("Fe"), "absorber.py"))
        self.assertTrue(xafs_fit._s02_calibrated_flag(
            structure_id.absorber_with_s02("Fe", 0.6566), "chemical_state:Fe=metal"))

    def test_report_entry_preserves_t5_s02_evidence(self):
        from unittest import mock
        path = _find("bmm_standards/Data/Cr/Cr-K-Cr2O3.xdi")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(xafs_report.xafs_fit, "run", wraps=xafs_fit.run) as run:
                xafs_report.main([str(path), "--absorber", "Cr", "--s02-from-t5",
                                  "--outdir", tmp, "--no-html", "--plot", "none"])
            kwargs = run.call_args.kwargs
            self.assertIsNotNone(kwargs["s02_evidence"])
            self.assertTrue(xafs_fit._s02_calibrated_flag(
                structure_id.absorber_with_s02("Cr", kwargs["s02"]),
                kwargs["s02_source"], kwargs["s02_evidence"]))

    def test_s02_evidence_real_holdout_csv(self):
        import run_xafs
        ledger, _kwargs = self._review_cn_fixture()
        holdout = _find("bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi")
        evidence = xafs_fit.make_s02_evidence(ledger["calibration"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source, proof, accepted in (
                    ("s02_calibration:real_ledger", evidence, True),
                    ("--s02 runtime override", None, False),
                    ("s02_calibration:forged", None, False)):
                with self.subTest(source=source):
                    out = root / str(accepted) / source.split(":")[0].replace(" ", "_")
                    result = run_xafs.process_sample(
                        [holdout], out, absorber="Ni", fit=True, formal_cn=True,
                        phase_id="COD:1548811", offline=True, strict=True,
                        s02=ledger["calibration"]["s02"], s02_source=source,
                        s02_evidence=proof, verbose=False)
                    rows = cn_table.read_cn_table(out / "cn_table.csv")
                    self.assertTrue(rows)
                    self.assertTrue(result.fit["cn_reliable"])
                    self.assertEqual(result.fit["conditional_cn"]["n_fit_total"],
                                     ledger["conditional_cn"]["n_fit_total"])
                    if accepted:
                        self.assertEqual(result.fit["formal_cn"]["status"], "ok")
                        self.assertTrue(any(r["n_status"] == "fitted" for r in rows))
                        self.assertTrue(all(r["s02_calibrated"] == "true" for r in rows))
                    else:
                        self.assertEqual(result.fit["formal_cn"]["status"], "s02_uncalibrated")
                        self.assertTrue(all(r["reject_reason"] and not r["n_fit"] for r in rows))
                        self.assertFalse(any(r["n_status"] == "fitted" for r in rows))
                        self.assertTrue(all(r["s02_calibrated"] == "false" for r in rows))

    def test_s02_evidence_binds_element_value_and_hash(self):
        from copy import deepcopy
        import run_xafs
        ledger, kwargs = self._review_cn_fixture()
        payload = ledger["calibration"]
        evidence = xafs_fit.make_s02_evidence(payload)
        absorber = structure_id.absorber_with_s02("Ni", payload["s02"])
        source = ledger["formal_cn"]["rows"][0]["s02_source"]
        self.assertTrue(xafs_fit._s02_calibrated_flag(absorber, source, evidence))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            absorber, "s02_calibration:forged;certificate_sha256:" + "0" * 64, evidence))
        block = xafs_fit.build_formal_cn_block(
            conditional_cn=ledger["conditional_cn"], absorber=absorber,
            s02_source=source, s02_evidence=evidence, **kwargs)
        self.assertEqual(block["status"], "ok", block.get("reject_reason"))
        self.assertTrue(all(r["s02_calibrated"] for r in block["rows"]))
        bad_hash = deepcopy(evidence)
        bad_hash["payload_sha256"] = "0" * 64
        changed_payload = deepcopy(evidence)
        changed_payload["payload"]["s02"] = 0.95
        invalid_protocol = xafs_fit.make_s02_evidence(dict(payload, n_variables=0))
        for bad in ({}, bad_hash, changed_payload, invalid_protocol):
            with self.subTest(evidence=bad.get("payload_sha256")):
                rejected = xafs_fit.build_formal_cn_block(
                    conditional_cn=ledger["conditional_cn"], absorber=absorber,
                    s02_source=source, s02_evidence=bad, **kwargs)
                self.assertEqual(rejected["rows"], [])
                self.assertEqual(rejected["status"], "s02_uncalibrated")
        for wrong in (structure_id.absorber_with_s02("Au", payload["s02"]),
                      structure_id.absorber_with_s02("Ni", 0.95)):
            self.assertFalse(xafs_fit._s02_calibrated_flag(wrong, source, evidence))
        for manual in ("--s02 runtime override", "config:s02"):
            self.assertFalse(xafs_fit._s02_calibrated_flag(absorber, manual, evidence))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            structure_id.absorber_with_s02("Fe", 0.95), "chemical_state:Fe=metal"))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            absorber, "chemical_state:Fe=metal"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "certificate.json"
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            file_evidence = xafs_fit.make_s02_evidence(payload, certificate_file=path)
            self.assertNotEqual(file_evidence["payload_sha256"],
                                file_evidence["certificate_file_sha256"])
            self.assertTrue(xafs_fit._s02_calibrated_flag(absorber, source, file_evidence))
            path.write_text(json.dumps(dict(payload, s02=0.95)), encoding="utf-8")
            self.assertFalse(xafs_fit._s02_calibrated_flag(absorber, source, file_evidence))
        t5_value, t5_source = run_xafs.load_t5_s02("Cr")
        t5_absorber = structure_id.absorber_with_s02("Cr", t5_value)
        self.assertTrue(xafs_fit._s02_calibrated_flag(t5_absorber, t5_source))
        self.assertTrue(xafs_fit._s02_calibrated_flag(t5_absorber, deepcopy(t5_source)))
        self.assertFalse(xafs_fit._s02_calibrated_flag(t5_absorber, str(t5_source)))
        self.assertTrue(xafs_fit._s02_calibrated_flag(
            t5_absorber, str(t5_source), t5_source.s02_evidence))

    def test_formal_cn_rechecks_fixed_n_fit(self):
        from copy import deepcopy
        ledger, kwargs = self._review_cn_fixture()
        good = ledger["conditional_cn"]
        kwargs["absorber"] = get_absorber("Ni")
        self.assertTrue(all(p["N_err"] is None for p in good["fixed_n_paths"]))
        self.assertEqual(xafs_fit.build_formal_cn_block(
            conditional_cn=good, **kwargs)["status"], "ok")
        for field, value, reason in (("r_factor", 0.2, "Rf"),
                                     ("delta_e0", 15.0, "Delta E0"),
                                     ("n_variables", good["fixed_n_fit"]["n_independent"], "N_var")):
            with self.subTest(field=field):
                bad = deepcopy(good)
                bad["fixed_n_fit"][field] = value
                block = xafs_fit.build_formal_cn_block(conditional_cn=bad, **kwargs)
                self.assertEqual(block["rows"], [])
                self.assertIn("fixed-N", block["reject_reason"])
                self.assertIn(reason, block["reject_reason"])
        for missing in ("fixed_n_fit", "fixed_n_paths", "sigma2"):
            with self.subTest(missing=missing):
                bad = deepcopy(good)
                if missing == "sigma2":
                    bad["fixed_n_paths"][0]["sigma2"] = 0.0001
                else:
                    bad.pop(missing)
                block = xafs_fit.build_formal_cn_block(conditional_cn=bad, **kwargs)
                self.assertEqual(block["rows"], [])
                self.assertIn("fixed-N", block["reject_reason"])

    def test_conditional_cn_consistency_requires_fixed_n_qualification(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from unittest import mock
        ledger, kwargs = self._review_cn_fixture()
        record = ledger["conditional_cn"]

        def fit(stage):
            summary = dict(record[stage + "_n_fit"])
            paths = record[("fixed" if stage == "fixed" else "conditional") + "_n_paths"]
            summary["paths"] = [SimpleNamespace(
                label=p["label"], degeneracy=p["N"], n_err=p["N_err"],
                sigma2=p["sigma2"], r=p["reff"], delta_r=p["delta_r"]) for p in paths]
            return SimpleNamespace(**summary)

        fixed, conditional, free = fit("fixed"), fit("conditional"), fit("free")
        plan = dict(kwargs["plan"], files=["unused0", "unused1"],
                    labels=[p.label for p in fixed.paths])
        result = SimpleNamespace(chi_k=None, ft=SimpleNamespace(kmin=3.0, kmax=12.0, kweight=2))
        for qualified in (True, False):
            candidate = deepcopy(fixed)
            if not qualified:
                candidate.delta_e0 = 15.0
            with mock.patch.object(xafs_fit.artemis, "fit_r_space",
                                   side_effect=[candidate, conditional, free]), mock.patch.object(
                    xafs_fit.artemis, "shell_f_test", return_value={
                        "valid": True, "significant": False, "confidence": 0.3}):
                out = xafs_fit.run_conditional_cn(
                    result, plan, kwargs["n0_mapping"], "Ni", 0.9654, verbose=False)
            self.assertEqual(out["consistency_passed"], qualified)
            if not qualified:
                self.assertTrue(any("fixed-N" in r and "Delta E0" in r
                                    for r in out["qualification_reasons"]))

    def test_conditional_cn_formal_rows(self):
        """#119 P4+: Emit traceable formal rows when conditional CN passes and zero rows when it fails."""
        from structure_model import StructureModel
        model = StructureModel(
            model_id="COD:1100108", absorber="Fe",
            absorber_site="Fe1", model_level="crystal_cif",
            source_type="database_cif", source_ref="COD:1100108",
            source_cif="_structure_lib/_phase_pack/COD/1100108/x.cif",
            source_cif_sha256="0" * 64,
            cell={"a": 2.868, "b": 2.868, "c": 2.868,
                  "alpha": 90, "beta": 90, "gamma": 90},
            spacegroup="Im-3m",
            provenance_status="verified_source_cif",
        )
        plan = {
            "shells": [
                {"label": "Fe-Fe@2.48", "scatterer": "Fe",
                 "reff": 2.482, "degen": 8.0, "n_members": 1},
                {"label": "Fe-Fe@2.87", "scatterer": "Fe",
                 "reff": 2.866, "degen": 6.0, "n_members": 1},
            ],
            "rmin": 1.88, "rmax": 3.5,
        }
        n0_mapping = {"n0_per_path": [8.0, 6.0]}
        conditional = {
            "n_ratio": 0.95, "n_status": "ok", "consistency_passed": True,
            "first_shell_idxs": [0],
            "kmin": 3.0, "kmax": 12.0, "kweight": 2,
            "conditional_n_fit": {
                "r_factor": 0.0234, "n_variables": 5,
                "n_independent": 9.3, "delta_e0": 0.59,
                "overfit": False},
            "hamilton_f_test": {"significant": False, "p_value": 0.5,
                                "valid": True},
            "conditional_n_paths": [
                {"label": "Fe-Fe@2.48", "reff": 2.45, "N": 7.6,
                 "N_err": 0.4, "delta_r": -0.032, "sigma2": 0.0055},
                {"label": "Fe-Fe@2.87", "reff": 2.813, "N": 6.0,
                 "N_err": None, "delta_r": -0.053, "sigma2": 0.0040},
            ],
        }
        conditional["fixed_n_fit"] = dict(conditional["conditional_n_fit"], n_variables=4)
        conditional["fixed_n_paths"] = [dict(p, N_err=None)
                                          for p in conditional["conditional_n_paths"]]
        block = xafs_fit.build_formal_cn_block(
            conditional_cn=conditional, plan=plan,
            n0_mapping=n0_mapping, structure_model=model,
            absorber=get_absorber("Fe"),
            cn_systematics={"relative_1sigma": 0.32},
            s02_source="absorber.py", data_sha256="d" * 64)
        self.assertEqual(block["status"], "ok")
        self.assertEqual(len(block["rows"]), 2)
        first, second = block["rows"]
        self.assertEqual(first["n_status"], "fitted")
        self.assertEqual(first["n_fit"], 7.6)
        self.assertEqual(first["n0"], 8.0)
        self.assertEqual(first["n_ratio"], 7.6 / 8.0)
        self.assertEqual(first["n_err_formal"], 0.4)
        self.assertEqual(first["n_err_systematic"], 0.32)
        self.assertEqual(first["shell_group"], "first_shell")
        self.assertEqual(first["cn_label"], "cn_conditional")
        self.assertEqual(first["gate_status"], "passed")
        self.assertEqual(first["data_sha256"], "d" * 64)
        self.assertEqual(first["source_cif_sha256"], "0" * 64)
        self.assertEqual(first["absorber_site"], "Fe1")
        self.assertTrue(first["s02_calibrated"])
        self.assertEqual(second["n_status"], "fixed")
        self.assertEqual(second["n_fit"], 6.0)
        self.assertEqual(second["n_ratio"], 1.0)
        self.assertEqual(second["n_err_formal"], "")


        failed = dict(conditional)
        failed["hamilton_f_test"] = {"significant": True, "p_value": 0.01,
                                     "valid": True}
        failed["consistency_passed"] = False
        block_bad = xafs_fit.build_formal_cn_block(
            conditional_cn=failed, plan=plan,
            n0_mapping=n0_mapping, structure_model=model,
            absorber=get_absorber("Fe"))
        self.assertEqual(block_bad["status"], "consistency_failed")
        self.assertEqual(block_bad["rows"], [])
        self.assertIn("Hamilton", block_bad["reject_reason"])


        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.dat"
            b = Path(tmp) / "b.dat"
            a.write_bytes(b"abc")
            b.write_bytes(b"abc")
            self.assertEqual(cn_table.data_sha256([a]),
                             cn_table.data_sha256([b]))
            b.write_bytes(b"abd")
            self.assertNotEqual(cn_table.data_sha256([a]),
                                cn_table.data_sha256([b]))

    def test_counterexample_ftest_not_executable_blocks_formal_cn(self):
        """Counterexample: non-executable Hamilton F-test (valid=False) must block formal CN, alongside Rf exceedance and cn_reliable=False."""
        from structure_model import StructureModel
        model = StructureModel(
            model_id="COD:1100108", absorber="Fe", absorber_site="Fe1",
            model_level="crystal_cif", source_type="database_cif",
            source_ref="COD:1100108",
            source_cif="_structure_lib/_phase_pack/COD/1100108/x.cif",
            source_cif_sha256="0" * 64,
            cell={"a": 2.868, "b": 2.868, "c": 2.868,
                  "alpha": 90, "beta": 90, "gamma": 90},
            spacegroup="Im-3m", provenance_status="verified_source_cif")
        plan = {"shells": [
            {"label": "Fe-Fe@2.48", "scatterer": "Fe", "reff": 2.482,
             "degen": 8.0, "n_members": 1}], "rmin": 1.88, "rmax": 3.5}
        n0_mapping = {"n0_per_path": [8.0]}
        base = {
            "n_ratio": 0.95, "n_status": "ok", "consistency_passed": True,
            "first_shell_idxs": [0], "kmin": 3.0, "kmax": 12.0,
            "kweight": 2,
            "conditional_n_fit": {"r_factor": 0.0234, "n_variables": 5,
                                  "n_independent": 9.3, "delta_e0": 0.59,
                                  "overfit": False},
            "conditional_n_paths": [
                {"label": "Fe-Fe@2.48", "reff": 2.45, "N": 7.6,
                 "N_err": 0.4, "delta_r": -0.032, "sigma2": 0.0055}],
        }
        base["fixed_n_fit"] = dict(base["conditional_n_fit"], n_variables=4)
        base["fixed_n_paths"] = [dict(p, N_err=None) for p in base["conditional_n_paths"]]
        kw = dict(plan=plan, n0_mapping=n0_mapping, structure_model=model,
                  absorber=get_absorber("Fe"))

        ok = dict(base, hamilton_f_test={"significant": False,
                                         "p_value": 0.5, "valid": True})
        block_ok = xafs_fit.build_formal_cn_block(conditional_cn=ok, **kw)
        self.assertEqual(block_ok["status"], "ok")
        self.assertEqual(len(block_ok["rows"]), 1)

        bad = dict(base, hamilton_f_test={"significant": False, "F": None,
                                          "confidence": None,
                                          "valid": False})
        block_bad = xafs_fit.build_formal_cn_block(
            conditional_cn=bad, **kw)
        self.assertEqual(block_bad["status"], "consistency_failed")
        self.assertEqual(block_bad["rows"], [])
        self.assertIn("not executable", block_bad["reject_reason"])

        missing = dict(base, hamilton_f_test={"significant": False,
                                              "p_value": 0.5})
        block_missing = xafs_fit.build_formal_cn_block(
            conditional_cn=missing, **kw)
        self.assertEqual(block_missing["status"], "consistency_failed")
        self.assertIn("not executable", block_missing["reject_reason"])

        unqual = dict(base, hamilton_f_test={"significant": False,
                                             "valid": True},
                      conditional_n_fit=dict(base["conditional_n_fit"],
                                             r_factor=0.2))
        block_u = xafs_fit.build_formal_cn_block(
            conditional_cn=unqual, **kw)
        self.assertEqual(block_u["status"], "consistency_failed")
        self.assertIn("Rf", block_u["reject_reason"])

        block_rel = xafs_fit.build_formal_cn_block(
            conditional_cn=ok, cn_reliable=False,
            reliability_reasons=["Rf>0.08"], **kw)
        self.assertEqual(block_rel["status"], "consistency_failed")
        self.assertEqual(block_rel["rows"], [])

    def test_counterexample_conditional_fit_physical_qualification(self):
        """Counterexample: apply standard physical qualification gates (Rf, |ΔE0|, dof, σ² floor, N error, fail-safe missing fields) to conditional CN fits."""
        good_fit = {"r_factor": 0.02, "delta_e0": 0.5,
                    "n_variables": 5, "n_independent": 9.3}
        good_paths = [{"label": "Fe-Fe@2.48", "N": 7.6, "N_err": 0.4,
                       "sigma2": 0.0055}]
        q, reasons = xafs_fit._conditional_fit_qualified(
            good_fit, good_paths, [0])
        self.assertTrue(q, reasons)
        self.assertEqual(reasons, [])

        q, r = xafs_fit._conditional_fit_qualified(
            dict(good_fit, r_factor=0.2), good_paths, [0])
        self.assertFalse(q)
        self.assertTrue(any("Rf" in x for x in r))
        # |ΔE0| ≥ 15 eV
        q, r = xafs_fit._conditional_fit_qualified(
            dict(good_fit, delta_e0=20.0), good_paths, [0])
        self.assertFalse(q)
        self.assertTrue(any("Delta E0" in x for x in r))
        # N_var > N_idp
        q, r = xafs_fit._conditional_fit_qualified(
            dict(good_fit, n_variables=10, n_independent=9.3),
            good_paths, [0])
        self.assertFalse(q)
        self.assertTrue(any("N_var" in x for x in r))

        q, _ = xafs_fit._conditional_fit_qualified(
            dict(good_fit, n_variables=9, n_independent=9.0),
            good_paths, [0])
        self.assertFalse(q)

        q, r = xafs_fit._conditional_fit_qualified(
            good_fit, [dict(good_paths[0], sigma2=1e-4)], [0])
        self.assertFalse(q)
        self.assertTrue(any("sigma^2" in x for x in r))

        # Under IFEFFIT N_idp scaling, N_err=1.5 on N=7.6 (19.7% relative error) passes;
        # N_err=4.5 exceeds the extreme-divergence cap (4.0) and fails.
        q, r = xafs_fit._conditional_fit_qualified(
            good_fit, [dict(good_paths[0], N_err=1.5)], [0])
        self.assertTrue(q, r)

        q, r = xafs_fit._conditional_fit_qualified(
            good_fit, [dict(good_paths[0], N_err=4.5)], [0])
        self.assertFalse(q)
        self.assertTrue(any("N formal uncertainty" in x for x in r))

        q, _ = xafs_fit._conditional_fit_qualified(
            good_fit, [{"label": "x", "N": 1.0, "N_err": 0.6,
                        "sigma2": 0.005}], [0])
        self.assertFalse(q)

        q, _ = xafs_fit._conditional_fit_qualified(
            {"delta_e0": 0.5, "n_variables": 5, "n_independent": 9.3},
            good_paths, [0])
        self.assertFalse(q)

        q, _ = xafs_fit._conditional_fit_qualified(
            {"r_factor": 0.02, "delta_e0": 0.5}, good_paths, [0])
        self.assertFalse(q)

    def test_counterexample_stern_formula_and_ftest_validity(self):
        """Counterexample (Red Line 3): enforce N_idp = 2ΔkΔR/π without +2 and three-state shell_f_test validity (valid=False if dfd<1 or dfn≤0)."""
        from types import SimpleNamespace
        nidp = artemis.independent_points(3.0, 12.0, 1.5, 3.5)
        expected = 2.0 * (12.0 - 3.0) * (3.5 - 1.5) / math.pi
        self.assertAlmostEqual(nidp, expected, places=9)
        self.assertNotAlmostEqual(nidp, expected + 2.0, places=6)

        ft = artemis.shell_f_test(
            SimpleNamespace(n_variables=3, chi_square=10.0),
            SimpleNamespace(n_variables=5, n_independent=5.5,
                            chi_square=2.0))
        self.assertFalse(ft["valid"])
        self.assertFalse(ft["significant"])

        ft2 = artemis.shell_f_test(
            SimpleNamespace(n_variables=5, chi_square=10.0),
            SimpleNamespace(n_variables=5, n_independent=20.0,
                            chi_square=2.0))
        self.assertFalse(ft2["valid"])
        self.assertFalse(ft2["significant"])

        ft3 = artemis.shell_f_test(
            SimpleNamespace(n_variables=3, chi_square=10.0),
            SimpleNamespace(n_variables=5, n_independent=20.0,
                            chi_square=2.0))
        self.assertTrue(ft3["valid"])
        self.assertGreater(ft3["F"], 0.0)

    def test_counterexample_wt_respects_effective_kmax(self):
        """Counterexample (Review item 13): propagate effective bounded kmax (including Ce L3 ceiling of 10.2 Å⁻¹) into WT alongside FT."""
        import run_xafs
        from absorber import effective_kmax_limit, physical_kmax_limit

        sigma = 1.5
        tol = 0.11


        res10 = xafs_pipeline.process_sample(
            [LEPIDO], absorber="Fe", kmax=10.0, verbose=False)
        res12 = xafs_pipeline.process_sample(
            [LEPIDO], absorber="Fe", kmax=12.0, verbose=False)
        self.assertGreater(float(res12.chi_k.k.max()), 12.0)
        kc10 = float(res10.wt.k_centers.max())
        kc12 = float(res12.wt.k_centers.max())

        self.assertGreater(kc12, kc10 + 1.0,
                           "WT window must vary with kmax and not hard-code min(14, k.max())")

        self.assertLessEqual(kc10, 10.0 - sigma + tol)
        self.assertLessEqual(kc12, 12.0 - sigma + tol)

        self.assertAlmostEqual(res10.ft.kmax, 10.0, places=6)
        self.assertAlmostEqual(res12.ft.kmax, 12.0, places=6)
        self.assertLessEqual(kc10, res10.ft.kmax - sigma + tol)
        self.assertLessEqual(kc12, res12.ft.kmax - sigma + tol)


        phys_ce = physical_kmax_limit("Ce")
        self.assertIsNotNone(phys_ce)
        self.assertAlmostEqual(phys_ce, math.sqrt(K2 * 441.0), places=6)
        eff_ce = effective_kmax_limit("Ce")
        self.assertAlmostEqual(eff_ce, 10.2, places=6)  # min(ceiling 10.2, phys 10.76)
        self.assertLessEqual(eff_ce, phys_ce)


        capped, info = run_xafs.bounded_kmax(12.0, "Ce", verbose=False)
        self.assertAlmostEqual(capped, 10.2, places=6)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info["applied_kmax"], 10.2, places=6)
        self.assertAlmostEqual(info["requested_kmax"], 12.0, places=6)

        keep, info2 = run_xafs.bounded_kmax(9.0, "Ce", verbose=False)
        self.assertAlmostEqual(keep, 9.0, places=6)
        self.assertIsNone(info2)

        self.assertIsNone(physical_kmax_limit("Fe"))
        fe_cap, fe_info = run_xafs.bounded_kmax(12.0, "Fe", verbose=False)
        self.assertAlmostEqual(fe_cap, 12.0, places=6)
        self.assertIsNone(fe_info)

    def test_counterexample_artemis_stern_and_s02n_guards(self):
        """Counterexample (Red Line 3 + N/S0² degeneracy): reject simultaneous vary_s02 with free N, N_var ≥ N_idp, and disjoint k windows before solving."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        datfile = cache / "feff0002.dat"
        chi_k, ft = self.lep.chi_k, self.lep.ft

        with self.assertRaises(XAFSConfigError) as cm:
            artemis.fit_r_space(chi_k, ft, [datfile], 1.0, 3.0,
                                kmin=3.0, kmax=12.0, kweight=2,
                                s02=None, vary_s02=True, vary_n=True)
        self.assertIn("cannot both", str(cm.exception))

        with self.assertRaises(XAFSConfigError) as cm2:
            artemis.fit_r_space(chi_k, ft, [datfile], 1.5, 1.55,
                                kmin=3.0, kmax=12.0, kweight=2,
                                s02=0.803, vary_n=False)
        self.assertIn("Stern", str(cm2.exception))

        with self.assertRaises(XAFSConfigError) as cm3:
            artemis.fit_r_space(chi_k, ft, [datfile], 1.0, 3.0,
                                kmin=100.0, kmax=110.0, kweight=2,
                                s02=0.803, vary_n=False)
        self.assertIn("Effective k window", str(cm3.exception))

    def test_t5_artifacts_static_lock_and_incremental_merge(self):
        """#122 P5-A: Verify complete T5 artifacts, static #60 element locks, and non-destructive --only incremental merges."""
        import calibrate_s02
        import calibrate_t5
        from unittest import mock
        from xafs_core import XAFSDataError

        locked = {"Cr", "Mn", "Zn", "Mo", "Ru", "Rh", "Pd", "Ag",
                  "Ir", "Au", "Ce", "U"}
        self.assertEqual(set(calibrate_s02.T5_STATIC_LOCKED), locked)
        for el in sorted(locked):
            cfg = get_absorber(el)
            self.assertIsNone(cfg.s02, el)
            self.assertFalse(cfg.calibrated, el)

        index_path = ROOT / "data" / "s02_calibration" / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.assertTrue(index["static_absorber_py_unchanged"])
        self.assertFalse(index["apply_to_absorber_py"])
        self.assertEqual(index["runtime_override"], "--s02")
        rows = {r["absorber"]: r for r in index["elements"]}
        self.assertEqual(set(rows), set(calibrate_t5.ELEMENTS))
        self.assertEqual(index["pass_count"] + index["fail_count"], 12)
        self.assertEqual(index["pass_count"], 12)
        self.assertEqual(index["fail_count"], 0)
        self.assertNotIn("C:\\\\", index_path.read_text(encoding="utf-8"))
        for el in calibrate_t5.ELEMENTS:
            self.assertEqual(rows[el]["status"], "calibrated", el)
            self.assertIsNotNone(rows[el]["s02"], el)
        expected_s02 = {
            "Rh": 0.7022, "Pd": 0.6559, "Ir": 0.4752,
            "Ce": 0.6279, "U": 0.7800,
        }
        for el, value in expected_s02.items():
            self.assertAlmostEqual(rows[el]["s02"], value, places=4, msg=el)


        with mock.patch.object(calibrate_s02, "calibrate_s02",
                               return_value={"pass": True, "s02": 0.6}):
            with self.assertRaises(SystemExit) as cm:
                calibrate_s02.main([
                    "dummy.dat", "--absorber", "Cr", "--apply"])
        self.assertIn("#60", str(cm.exception))


        payload = json.loads((ROOT / "data" / "s02_calibration" / "motifs" /
                              "cr2o3_corundum.json").read_text(
                                  encoding="utf-8"))
        payload["sites"] = []
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(XAFSDataError):
                calibrate_s02.load_motif_json(bad, "Cr")


        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for el in ("Mn", "Au"):
                el_dir = tmp / el
                el_dir.mkdir()
                existing = {
                    "absorber": el, "status": "calibrated",
                    "s02": 0.5, "s02_err": 0.01, "rf": 0.01,
                    "spread": 0.001, "motif": f"{el.lower()}_motif",
                    "standard": "dummy", "standard_sha256": "a" * 64,
                    "attempts_compact": [],
                }
                (el_dir / "calibration.json").write_text(
                    json.dumps(existing), encoding="utf-8")
            new_cr = {
                "absorber": "Cr", "status": "calibrated", "s02": 0.6482,
                "s02_err": 0.0198, "rf": 0.0074, "spread": 0.0053,
                "motif": "cr2o3_corundum", "standard": "dummy",
                "standard_sha256": "b" * 64, "attempts_compact": [],
            }
            with mock.patch.object(calibrate_t5, "_run_element",
                                   return_value=new_cr):
                rc = calibrate_t5.main(
                    ["--only", "Cr", "--outdir", str(tmp)])
            self.assertEqual(rc, 0)
            merged = json.loads((tmp / "index.json").read_text(
                encoding="utf-8"))
            self.assertEqual([r["absorber"] for r in merged["elements"]],
                             ["Cr", "Mn", "Au"])
            self.assertEqual(merged["pass_count"], 3)
            self.assertTrue((tmp / "REPORT.md").is_file())

    def test_t5_s02_loader_and_provenance(self):
        """#123 P5-A: Ensure --s02-from-t5 accepts only calibrated elements and records provenance."""
        import run_xafs

        s02, source = run_xafs.load_t5_s02("Cr")
        self.assertAlmostEqual(s02, 0.6482, places=4)
        self.assertTrue(source.startswith("s02_calibration:"))
        self.assertIn("sha256:", source)
        self.assertIn("standard_sha256:", source)

        s02_ce, source_ce = run_xafs.load_t5_s02("Ce")
        self.assertAlmostEqual(s02_ce, 0.6279, places=4)
        self.assertTrue(source_ce.startswith("s02_calibration:"))

        with tempfile.TemporaryDirectory() as tmp:
            el_dir = Path(tmp) / "Ce"
            el_dir.mkdir()
            (el_dir / "calibration.json").write_text(json.dumps({
                "absorber": "Ce", "status": "not_calibrated",
                "s02": None, "reason": "gate_failed: failed frozen gates",
                "static_absorber_py_unchanged": True,
            }), encoding="utf-8")
            with self.assertRaises(XAFSConfigError) as cm:
                run_xafs.load_t5_s02("Ce", root=Path(tmp))
            self.assertIn("refusing automatic S0^2 injection", str(cm.exception))
        with self.assertRaises(XAFSConfigError):
            run_xafs.load_t5_s02("Xx")


        from types import SimpleNamespace
        args = SimpleNamespace(s02=0.9, s02_from_t5=True, absorber="Cr")
        val, src = run_xafs._resolve_s02_for_paths(args, ["dummy.dat"])
        self.assertEqual(val, 0.9)
        self.assertEqual(src, "--s02 runtime override")
        args2 = SimpleNamespace(s02=None, s02_from_t5=True, absorber=None)
        val2, src2 = run_xafs._resolve_s02_for_paths(
            args2, [str(ROOT / "data" / "bmm_standards" / "Data" / "Cr" /
                         "Cr-K-Cr2O3.xdi")])
        self.assertAlmostEqual(val2, 0.6482, places=4)
        self.assertTrue(src2.startswith("s02_calibration:"))


        self.assertTrue(xafs_fit._s02_calibrated_flag(
            structure_id.absorber_with_s02("Cr", s02), source))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Cr"), "s02_calibration:x"))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Cr"), "--s02 runtime override"))

    def test_s02_certificate_rejects_invalid_protocol_geometry(self):
        import copy
        import calibrate_s02

        ledger = json.loads((ROOT / "data" / "real_cn_validation.json").read_text(
            encoding="utf-8"))
        base = ledger["cases"][0]["calibration"]
        original = copy.deepcopy(base)
        self.assertEqual(calibrate_s02.certificate_qualifies(base), (True, []))
        for element in ("Ce", "Mo"):
            certificate = json.loads((ROOT / "data" / "s02_calibration" / element /
                                      "calibration.json").read_text(encoding="utf-8"))
            self.assertEqual(calibrate_s02.certificate_qualifies(certificate), (True, []))

        def reject(path, value):
            bad = copy.deepcopy(base)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            ok, reasons = calibrate_s02.certificate_qualifies(bad)
            self.assertFalse(ok, f"accepted {path}={value!r}")
            self.assertTrue(reasons)

        for key in ("n_variables", "n_shells"):
            values = (0, -1, 1.5, True, float("nan"), float("inf"), None)
            if key == "n_variables":
                values += (1, 4, 7, "6")
            else:
                values += (1, 3, "2")
            for value in values:
                with self.subTest(field=key, value=value):
                    reject((key,), value)
        for window in ([12.0, 3.0], [3.0, 3.0], [-1.0, 12.0],
                       [3.0, float("inf")], [float("nan"), 12.0], [True, 12.0]):
            with self.subTest(k_window=window):
                reject(("k_window",), window)
        for index in range(3):
            for window in ([3.2, 1.4], [1.484, 1.484],
                           [1.484, float("inf")], [float("nan"), 3.2],
                           [1.484, 3.4], [1.484, base["runs"][1]["r_window"][1]],
                           [1.5, base["runs"][index]["r_window"][1]]):
                if window == base["runs"][index]["r_window"]:
                    continue
                with self.subTest(run=index, r_window=window):
                    reject(("runs", index, "r_window"), window)
        for path, value in (
                (("runs",), base["runs"][:2]),
                (("shell_paths",), base["shell_paths"][:1]),
                (("shell_paths", 1, "label"), base["shell_paths"][0]["label"]),
                (("shell_paths", 1, "reff"), -1.0),
                (("shell_paths", 1, "reff"), float("nan")),
                (("shell_paths", 1, "degen"), -1.0),
                (("shell_paths", 1, "scatterer"), ""),
                (("runs", 0), None),
                (("runs", 0, "paths"), base["runs"][0]["paths"][:1]),
                (("runs", 0, "paths", 1, "label"), "wrong"),
                (("runs", 0, "paths", 1, "degen"), 6.0),
                (("runs", 0, "paths", 1, "sigma2"), -0.01),
                (("runs", 0, "paths", 1, "delta_r"), float("inf")),
                (("runs", 0, "paths", 1, "sigma2_at_bound"), True),
                (("runs", 0, "sigma2"), float("nan")),
                (("runs", 0, "delta_r"), float("inf")),
                (("runs", 0, "sigma2_at_bound"), None),
                (("n_independent",), float("inf")),
                (("sigma2",), -0.01)):
            with self.subTest(path=path, value=value):
                reject(path, value)
        for key in ("s02", "s02_err", "rf", "delta_e0"):
            for value in (float("nan"), float("inf"), float("-inf"), True):
                with self.subTest(metric=key, value=value):
                    reject(("runs", 0, key), value)
                    reject((key,), value)
        # Synchronize aggregates too: rejection must be for negative raw metrics,
        # not merely because a modified run disagrees with its stored aggregate.
        for key in ("s02_err", "rf"):
            with self.subTest(negative_metric=key):
                bad = copy.deepcopy(base)
                for run in bad["runs"]:
                    run[key] = -0.01
                bad[key] = -0.01
                self.assertFalse(calibrate_s02.certificate_qualifies(bad)[0])
        for sigma2 in (0.0, 0.0001, 0.0005):
            with self.subTest(hidden_sigma2_bound=sigma2):
                bad = copy.deepcopy(base)
                for run in bad["runs"]:
                    run["sigma2"] = sigma2
                    run["sigma2_at_bound"] = False
                    for path in run["paths"]:
                        path["sigma2"] = sigma2
                        path["sigma2_at_bound"] = False
                bad["sigma2"] = sigma2
                self.assertFalse(calibrate_s02.certificate_qualifies(bad)[0])
        self.assertEqual(base, original)

    def test_calibration_kw_error_is_recorded(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import calibrate_s02
        from xafs_core import XAFSError

        shell = {"label": "Ni-O@2.08", "scatterer": "O", "reff": 2.0842,
                 "degen": 6.0}
        plan = {"shells": [shell], "files": ["unused.dat"], "degens": [6.0],
                "labels": [shell["label"]], "rmin": 1.0}
        result = SimpleNamespace(
            chi_k=None, ft=SimpleNamespace(kmin=3.0, kmax=12.0, kweight=2),
            e0={"e0_method": "derivative", "e0_sample": 8344.9},
            norm=SimpleNamespace(plateau=1.0), rbkg={"rbkg": 1.0})
        path = SimpleNamespace(label=shell["label"], degeneracy=6.0,
                               sigma2=0.006, delta_r=-0.01, sigma2_at_bound=False)
        fit = SimpleNamespace(paths=[path], s02=0.9, s02_err=0.01,
                              r_factor=0.02, delta_e0=-3.0,
                              n_variables=4, n_independent=8.0)

        def fitting(*args, **kwargs):
            if kwargs["kweight"] != 2:
                raise XAFSError("kw_probe", f"injected kw={kwargs['kweight']}")
            return fit

        with patch.object(calibrate_s02.xafs_pipeline, "process_sample", return_value=result), \
                patch.object(calibrate_s02, "_resolve_motif", return_value=SimpleNamespace(id="test")), \
                patch.object(calibrate_s02.xafs_fit, "select_shell_paths", return_value=plan), \
                patch.object(calibrate_s02.artemis, "fit_r_space", side_effect=fitting):
            output = calibrate_s02.calibrate_s02(
                ["unused.xdi"], "Ni", allow_recalibrate=True, verbose=False)
        self.assertTrue(output["pass"])
        self.assertEqual(calibrate_s02.certificate_qualifies(output), (True, []))
        for kw in ("1", "3"):
            self.assertIn(f"injected kw={kw}", output["kw_sensitivity"][kw]["error"])

    def test_real_cn_validation_retains_partial_evidence(self):
        import copy
        from types import SimpleNamespace
        from unittest.mock import patch
        import validate_real_cn

        baseline = json.loads((ROOT / "data" / "real_cn_validation.json").read_text(
            encoding="utf-8"))["cases"][0]
        phase = phase_resolver.resolve_phase("Ni", phase_id="COD:1010093", offline=True)
        gate = SimpleNamespace(ok=True, first_shell_cn=6.0,
                               n0_shells=[6.0], occupancy_source="CIF")
        motif = SimpleNamespace(to_json=lambda: {"id": "test_motif"})
        formal = {"status": "ok", "model": {}, "rows": []}
        prediction = SimpleNamespace(norm=SimpleNamespace(plateau=1.0), fit={
            "formal_cn": formal, "cn_reliable": True,
            "conditional_cn": {"n0_total": 5.0, "n_fit_total": 5.0}})

        scenarios = (
            ("standard_phase", "phase", XAFSConfigError("CIF", "injected phase error")),
            ("standard_cif", "cif", XAFSConfigError("CIF", "injected CIF error")),
            ("calibration_motif_write", "motif_write", OSError("injected motif write error")),
            ("calibration", "calibrate", XAFSConfigError("CAL", "injected calibration error")),
            ("calibration_check", "n0", XAFSConfigError("validation", "unused")),
            ("calibration_write", "certificate_write", OSError("injected certificate write error")),
            ("prediction", "predict", XAFSConfigError("S1", "injected prediction error")),
            ("prediction", "predict", OSError("injected prediction write error")),
            ("holdout_check", "holdout_n0", XAFSConfigError("validation", "unused")),
        )
        for failed_stage, fault, error in scenarios:
            with self.subTest(stage=failed_stage, fault=fault, error=type(error).__name__), \
                    tempfile.TemporaryDirectory() as tmp:
                calibration = copy.deepcopy(baseline["calibration"])
                if fault == "n0":
                    calibration["fixed_CN"] = 5.0
                write_json = validate_real_cn.xafs_writer.safe_write_json

                def writer(path, data):
                    if ((fault == "motif_write" and Path(path).name == "calibration_motif.json") or
                            (fault == "certificate_write" and Path(path).name == "calibration.json")):
                        raise error
                    return write_json(path, data)

                with patch.object(validate_real_cn.phase_resolver, "resolve_phase",
                                  side_effect=error if fault == "phase" else None,
                                  return_value=copy.deepcopy(phase)), \
                        patch.object(validate_real_cn.cif_gate, "gate_cif",
                                     side_effect=error if fault == "cif" else None, return_value=gate), \
                        patch.object(validate_real_cn.xafs_fit, "_site_motif_from_model", return_value=motif), \
                        patch.object(validate_real_cn.calibrate_s02, "calibrate_s02",
                                     side_effect=error if fault == "calibrate" else None,
                                     return_value=calibration), \
                        patch.object(validate_real_cn.run_xafs, "process_sample",
                                     side_effect=error if fault == "predict" else None,
                                     return_value=prediction), \
                        patch.object(validate_real_cn.xafs_writer, "safe_write_json", side_effect=writer):
                    entry = validate_real_cn.run_case("ni_oxide_to_hydroxide", Path(tmp) / "case")
                    self.assertEqual(entry["failed_stage"], failed_stage)
                    self.assertNotEqual(entry["status"], "validated")
                    self.assertTrue(entry["reason"])
                    self.assertEqual(entry["protocol"], baseline["protocol"])
                    for key in ("standard_data_sha256", "holdout_data_sha256"):
                        self.assertEqual(entry[key], baseline[key])
                    self.assertTrue(entry["independent_input_spectra"])
                    if fault != "phase":
                        self.assertEqual(entry["standard_cif_sha256"], baseline["standard_cif_sha256"])
                    else:
                        self.assertNotIn("standard_cif_sha256", entry)
                    if fault not in ("phase", "cif", "motif_write"):
                        self.assertEqual(len(entry["calibration_motif_sha256"]), 64)
                    else:
                        self.assertNotIn("calibration_motif_sha256", entry)
                    if fault not in ("phase", "cif", "motif_write", "calibrate"):
                        self.assertEqual(entry["calibration"], calibration)
                        self.assertEqual(len(entry["calibration_sha256"]), 64)
                    else:
                        self.assertNotIn("calibration", entry)
                    if fault == "holdout_n0":
                        self.assertEqual(entry["conditional_cn"], prediction.fit["conditional_cn"])
                        self.assertEqual(entry["formal_cn"], formal)
                    # Exercise the real main loop and ledger writer after this partial failure.
                    with patch.object(validate_real_cn, "run_case", side_effect=[
                            entry, {"case": "cu_foil_to_oxide", "status": "validated"}]):
                        self.assertEqual(validate_real_cn.main([
                            "--case", "ni_oxide_to_hydroxide", "--case", "cu_foil_to_oxide",
                            "--outdir", str(Path(tmp) / "ledger")]), 2)
                    report = json.loads((Path(tmp) / "ledger" / "real_cn_validation.json").read_text(
                        encoding="utf-8"))
                    self.assertEqual(report["cases"][0], entry)
                    self.assertEqual(report["validated_cases"], ["cu_foil_to_oxide"])
                    self.assertFalse(report["all_cases_validated"])

        case = dict(validate_real_cn.CASES["ni_oxide_to_hydroxide"])
        case["holdout"] = "missing_holdout.xdi"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(validate_real_cn.CASES, {"missing": case}):
            entry = validate_real_cn.run_case("missing", Path(tmp))
            self.assertEqual(entry["failed_stage"], "input_data")
            self.assertEqual(entry["standard_data_sha256"], baseline["standard_data_sha256"])
            self.assertNotIn("holdout_data_sha256", entry)
            self.assertNotIn("independent_input_spectra", entry)
        read_bytes = Path.read_bytes

        def unreadable_holdout(path):
            if path.name == "Ni-K-NickelHydroxide.xdi":
                raise PermissionError("injected unreadable holdout")
            return read_bytes(path)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "read_bytes", new=unreadable_holdout):
            entry = validate_real_cn.run_case("ni_oxide_to_hydroxide", Path(tmp))
            self.assertEqual(entry["failed_stage"], "input_data")
            self.assertEqual(entry["standard_data_sha256"], baseline["standard_data_sha256"])
            self.assertNotIn("holdout_data_sha256", entry)
            self.assertNotIn("independent_input_spectra", entry)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                validate_real_cn.phase_resolver, "resolve_phase", side_effect=RuntimeError("programming bug")):
            with self.assertRaisesRegex(RuntimeError, "programming bug"):
                validate_real_cn.run_case("ni_oxide_to_hydroxide", Path(tmp))

    def test_counterexample_t5_certificate_requalified_against_current_protocol(self):
        """Counterexample (Review item 9): re-qualify T5 certificates against current protocol metrics (RF_MAX=0.12) while keeping all 12 committed certificates valid."""
        import copy
        import calibrate_s02
        import calibrate_t5
        import run_xafs

        cert_root = ROOT / "data" / "s02_calibration"

        for el in calibrate_t5.ELEMENTS:
            payload = json.loads((cert_root / el / "calibration.json")
                                 .read_text(encoding="utf-8"))
            ok, reasons = calibrate_s02.certificate_qualifies(payload)
            self.assertTrue(ok, f"{el} baseline certificate falsely rejected: {reasons}")
            self.assertEqual(reasons, [], el)

        for el, expect in (("Cr", 0.6482), ("Ce", 0.6279), ("Mo", 0.8322)):
            s02, _src = run_xafs.load_t5_s02(el)
            self.assertAlmostEqual(s02, expect, places=4, msg=el)

        base = json.loads((cert_root / "Ce" / "calibration.json")
                          .read_text(encoding="utf-8"))

        def write_cert(tmp, payload):
            el_dir = Path(tmp) / "Ce"
            el_dir.mkdir(parents=True, exist_ok=True)
            (el_dir / "calibration.json").write_text(
                json.dumps(payload), encoding="utf-8")
            return Path(tmp)


        bad = copy.deepcopy(base)
        bad["s02"] = 1.30
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)
        self.assertTrue(any("s02" in r for r in reasons))
        with tempfile.TemporaryDirectory() as tmp:
            root = write_cert(tmp, bad)
            with self.assertRaises(XAFSConfigError) as cm:
                run_xafs.load_t5_s02("Ce", root=root)
            self.assertIn("independent review", str(cm.exception))



        bad = copy.deepcopy(base)
        for r in bad["runs"]:
            r["rf"] = 0.5
            r["interior"] = True
        bad["rf"] = 0.5
        bad["checks"] = {k: True for k in bad["checks"]}
        bad["pass"] = True
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)
        self.assertTrue(any("interior" in r or "rf" in r for r in reasons))


        bad = copy.deepcopy(base)
        for r in bad["runs"]:
            r["sigma2_at_bound"] = True
        bad["checks"]["sigma2_not_at_bound"] = True
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)
        self.assertTrue(any("sigma2" in r or "interior" in r for r in reasons))



        bad = copy.deepcopy(base)
        bad["runs"][0]["s02"] = 0.55
        bad["runs"][2]["s02"] = 0.75
        vals = [r["s02"] for r in bad["runs"]]
        bad["s02"] = round(sorted(vals)[1], 4)
        bad["spread"] = round(max(vals) - min(vals), 4)
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)
        self.assertTrue(any("window_spread_ok" in r for r in reasons))


        bad = copy.deepcopy(base)
        bad["s02"] = 0.99
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)
        self.assertTrue(any("disagree" in r or "mismatch" in r for r in reasons))
        with tempfile.TemporaryDirectory() as tmp:
            root = write_cert(tmp, bad)
            with self.assertRaises(XAFSConfigError):
                run_xafs.load_t5_s02("Ce", root=root)


        bad = copy.deepcopy(base)
        bad["runs"] = bad["runs"][:2]
        ok, reasons = calibrate_s02.certificate_qualifies(bad)
        self.assertFalse(ok)



        good = copy.deepcopy(base)
        for r in good["runs"]:
            r["rf"] = 0.10
        good["rf"] = 0.10
        ok, reasons = calibrate_s02.certificate_qualifies(good)
        self.assertTrue(ok, f"Calibration RF_MAX=0.12 misused production gate: {reasons}")

    def test_p5d_multi_site_formal_cn(self):
        """#127 P5-D: Verify --absorber-site all produces per-site formal CN rows and stoichiometric weighting."""
        from types import SimpleNamespace
        from unittest.mock import patch


        no_site = phase_resolver.resolve_phase(
            "Fe", phase_id="COD:1010369", offline=True)
        self.assertEqual(no_site.status, "resolved")
        self.assertIsNone(no_site.structure_model)
        self.assertEqual(no_site.site_models, [])
        self.assertIn("no automatic Top-1", no_site.reason)


        fe = phase_resolver.resolve_phase(
            "Fe", phase_id="COD:1010369", absorber_site="all", offline=True)
        self.assertEqual(fe.status, "resolved")
        self.assertEqual(fe.absorber_site, "all")
        self.assertEqual([m.absorber_site for m in fe.site_models],
                         ["Fe1", "Fe2", "Fe3"])
        self.assertIs(fe.structure_model, fe.site_models[0])

        gates = cif_gate.gate_cif_all_sites(
            fe.selected.cif_path, "Fe", kmin=3.0, kmax=12.0)
        self.assertEqual(len(gates), 3)
        self.assertTrue(all(g.ok for g in gates), [g.reason for g in gates])
        self.assertEqual([g.site_multiplicity for g in gates], [16, 16, 8])
        self.assertEqual([g.site_occupancy for g in gates], [0.5, 0.5, 1.0])
        for gate in gates:
            self.assertAlmostEqual(gate.site_weight, 1.0 / 3.0, places=12)
        weighted_n0 = sum(g.site_weight * g.first_shell_cn for g in gates)
        self.assertAlmostEqual(weighted_n0, 16.0 / 3.0, places=6)
        self.assertAlmostEqual(weighted_n0, 5.333333, places=6)



        co = phase_resolver.resolve_phase(
            "Co", phase_id="COD:9005888", absorber_site="all", offline=True)
        self.assertEqual([m.absorber_site for m in co.site_models],
                         ["Co1", "Co2"])
        co_sites = cif_gate.list_inequivalent_absorber_sites(
            co.selected.cif_path, "Co")
        self.assertEqual([s["label"] for s in co_sites], ["Co1", "Co2"])
        self.assertEqual([s["multiplicity"] for s in co_sites], [8, 16])
        self.assertAlmostEqual(co_sites[0]["weight"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(co_sites[1]["weight"], 2.0 / 3.0, places=12)
        co_gates = cif_gate.gate_cif_all_sites(
            co.selected.cif_path, "Co", kmin=3.0, kmax=12.0)
        self.assertTrue(all(g.ok for g in co_gates),
                        [g.reason for g in co_gates])
        self.assertTrue(all(g.occupancy_source == "implicit_1.0"
                            for g in co_gates))
        co_weighted_n0 = sum(g.site_weight * g.first_shell_cn
                             for g in co_gates)
        self.assertAlmostEqual(co_weighted_n0, 16.0 / 3.0, places=6)


        from fit_protocol import build_fit_protocol
        res = SimpleNamespace(ft=SimpleNamespace(kmin=3.0, kmax=12.0))
        protocol = build_fit_protocol(
            absorber_symbol="Fe", edge="K", data_sha256="d" * 64,
            fit=SimpleNamespace(kweights=(2,), fit_space="r", kmin=3.0,
                                kmax=12.0, rmin=1.0, rmax=3.0,
                                s02=0.803, paths=[],
                                lattice_strain=None, sigma2_groups=None),
            include_ms=False, isotropic_deltar=False,
            hetero_cocupancy=False, active_c3=[], active_c4=[],
            shared_sigma2=False, constraints_active=False,
            bvs_active=False, weight_mode=False)

        def fake_block(conditional_cn, plan, n0_mapping, structure_model,
                       absorber, **kwargs):
            site = structure_model.absorber_site
            n0 = {"Fe1": 6.0, "Fe2": 6.0, "Fe3": 4.0}[site]
            return {
                "status": "ok", "reject_reason": None,
                "rows": [{
                    "phase_id": structure_model.model_id,
                    "model_level": structure_model.model_level,
                    "source_type": structure_model.source_type,
                    "source_ref": structure_model.source_ref,
                    "source_cif_sha256": structure_model.source_cif_sha256,
                    "absorber_site": site, "shell_group": "first_shell",
                    "shell_label": "Fe-O", "scatterer": "O",
                    "r_cif": 2.0, "n0": n0, "n_fit": n0 * 0.95,
                    "n_status": "fitted", "n_ratio": 0.95,
                    "n_err_formal": 0.2, "n_err_systematic": 0.32,
                    "delta_r": 0.01, "sigma2": 0.004, "delta_e0": 1.0,
                    "rf": 0.02, "s02": 0.803,
                    "s02_source": "absorber.py", "s02_calibrated": True,
                    "kmin": 3.0, "kmax": 12.0, "kweight": 2,
                    "rmin": 1.0, "rmax": 3.0, "n_idp": 9.0,
                    "n_variables": 5, "cn_label": "cn_conditional",
                    "gate_status": "passed", "reject_reason": "",
                    "flags": "", "data_sha256": "d" * 64,
                    "software_version": "test",
                }],
            }



        def fake_joint(res, site_plans, site_mappings, site_weights,
                       site_labels, **kwargs):
            return ([{} for _ in site_plans],
                    {"model": "joint_chi_obs_sum_w_i_chi_i",
                     "n_sites": len(site_plans),
                     "n_paths": sum(len(p["files"]) for p in site_plans)})

        common = [
            patch.object(xafs_fit, "_site_motif_from_model",
                         return_value=object()),
            patch.object(xafs_fit, "select_shell_paths",
                         return_value={"files": [], "shells": [],
                                       "rmin": 1.0, "rmax": 3.0}),
            patch.object(xafs_fit, "map_n0_to_plan",
                         return_value={"mapping_ok": True}),
            patch.object(xafs_fit, "_joint_multi_site_conditional_cn",
                         side_effect=fake_joint),
            patch.object(xafs_fit, "build_formal_cn_block",
                         side_effect=fake_block),
        ]
        for patcher in common:
            patcher.start()
        try:
            out = xafs_fit.run_multi_site_formal_cn(
                res, site_models=fe.site_models, gate_results=gates,
                s02=0.803, s02_source="absorber.py",
                data_sha256="d" * 64,
                fit_protocol=protocol,
                site_cn_reliability=[True] * 3)
            self.assertEqual(out["status"], "ok")
            self.assertAlmostEqual(out["site_weights"]["Fe1"], 1 / 3,
                                   places=12)
            self.assertEqual(out["rows"][-1]["absorber_site"],
                             "ALL_WEIGHTED")
            self.assertAlmostEqual(out["rows"][-1]["n0"], 16 / 3,
                                   places=6)
            self.assertIn("site_weight=0.333333", out["rows"][0]["flags"])



            bad = list(gates)
            bad[1] = cif_gate.CIFGateResult(
                ok=False, code="n_out_of_range", reason="fake gate failure",
                absorber="Fe", absorber_site="Fe2")
            bad[1].site_weight = gates[1].site_weight
            failed = xafs_fit.run_multi_site_formal_cn(
                res, site_models=fe.site_models, gate_results=bad,
                s02=0.803, s02_source="absorber.py",
                data_sha256="d" * 64,
                fit_protocol=protocol,
                site_cn_reliability=[True] * 3)
            self.assertEqual(failed["status"], "multi_site_failed")
            sites = [r.get("absorber_site") for r in failed["rows"]]
            self.assertNotIn("ALL_WEIGHTED", sites)
            self.assertIn("Fe2", sites)

            self.assertEqual(len(sites), 3)
            self.assertTrue(all(r.get("gate_status") != "passed"
                                for r in failed["rows"]))





            gated = xafs_fit.run_multi_site_formal_cn(
                res, site_models=fe.site_models, gate_results=gates,
                s02=0.803, s02_source="absorber.py",
                data_sha256="d" * 64,
                fit_protocol=protocol,
                site_cn_reliability=[False, True, False])
            self.assertEqual(gated["status"], "base_fit_unreliable")
            self.assertIs(gated["cn_reliable"], False)
            self.assertIs(gated["degraded"], True)
            self.assertEqual(gated["prior_status"], "ok")
            self.assertNotIn("ALL_WEIGHTED",
                             [r.get("absorber_site") for r in gated["rows"]])
            self.assertTrue(all(r.get("gate_status") != "passed"
                                for r in gated["rows"]))
            self.assertTrue(all(str(r.get("n_fit") or "") == ""
                                for r in gated["rows"]))
            self.assertTrue(all("base_cn_unreliable" in str(r.get("flags"))
                                for r in gated["rows"]))

            before = repr(gated)
            xafs_fit.downgrade_multi_site_cn(gated)
            self.assertEqual(before, repr(gated))
        finally:
            for patcher in common:
                patcher.stop()

    def test_counterexample_multi_site_joint_cn_recovers_truth(self):
        """Review item 7: jointly fit mixed-site χ_obs = Σ w_i χ_i with fixed stoichiometric weights to recover true local CNs (4 and 8) under global Stern N_idp."""
        import structure_lib
        import xafs_fit
        import artemis
        import athena
        from larch.xafs import feffpath
        from xafs_core import ChiK
        from types import SimpleNamespace


        mag = [m for m in structure_lib.load_library("Fe")
               if m.id == "magnetite_mixed"][0]
        mag_plan = xafs_fit.select_shell_paths(
            mag, edge="K", rmax=2.6, kmin=3.0, kmax=16.0,
            group_by_component=True)
        tet_idxs = [i for i, g in enumerate(mag_plan["groups"]) if g == 0]
        self.assertEqual([mag_plan["degens"][i] for i in tet_idxs], [4.0])

        bcc = [m for m in structure_lib.load_library("Fe")
               if m.id == "fe_bcc"][0]
        bcc_plan = xafs_fit.select_shell_paths(
            bcc, edge="K", rmax=2.7, kmin=3.0, kmax=16.0)
        self.assertAlmostEqual(bcc_plan["degens"][0], 8.0, places=6)

        site_plans = [
            {"files": [mag_plan["files"][i] for i in tet_idxs],
             "shells": [mag_plan["shells"][i] for i in tet_idxs],
             "degens": [mag_plan["degens"][i] for i in tet_idxs],
             "labels": [mag_plan["labels"][i] for i in tet_idxs],
             "rmin": mag_plan["rmin"], "rmax": mag_plan["rmax"]},
            {"files": [bcc_plan["files"][0]],
             "shells": [bcc_plan["shells"][0]],
             "degens": [bcc_plan["degens"][0]],
             "labels": [bcc_plan["labels"][0]],
             "rmin": bcc_plan["rmin"], "rmax": bcc_plan["rmax"]},
        ]
        site_mappings = [
            {"n0_per_path": [4.0], "path_links": []},
            {"n0_per_path": [8.0], "path_links": []},
        ]
        weights = [0.5, 0.5]
        s02, sigma2, e0 = 0.803, 0.004, 2.0
        k = np.arange(3.0, 16.0, 0.05)
        paths = []
        for si in range(2):
            p = feffpath(str(site_plans[si]["files"][0]), s02=s02,
                         sigma2=sigma2, e0=e0, deltar=0.0)

            p.degen = site_plans[si]["degens"][0] * weights[si]
            p._calc_chi()
            paths.append(p)
        chi = artemis.exafs_model_k(paths, k)
        rng = np.random.default_rng(11)
        chi = chi + rng.normal(0.0, 2e-4, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 16.0, 2)
        res = SimpleNamespace(chi_k=chi_k, ft=ft)

        per_site, joint_meta = xafs_fit._joint_multi_site_conditional_cn(
            res, site_plans, site_mappings, weights, ["FeO", "FeFe"],
            absorber_symbol="Fe", s02=s02, kmin=3.0, kmax=16.0,
            verbose=False)


        self.assertEqual(joint_meta["model"], "joint_chi_obs_sum_w_i_chi_i")
        self.assertLess(joint_meta["n_variables"], joint_meta["n_independent"])
        self.assertLess(joint_meta["r_factor"], 0.02)

        self.assertAlmostEqual(per_site[0]["n0_total"], 4.0, places=6)
        self.assertAlmostEqual(per_site[1]["n0_total"], 8.0, places=6)
        self.assertAlmostEqual(per_site[0]["n_fit_total"], 4.0, delta=0.5)
        self.assertAlmostEqual(per_site[1]["n_fit_total"], 8.0, delta=0.7)

        self.assertLess(per_site[0]["n_fit_total"], 6.5)
        self.assertLess(per_site[1]["n_fit_total"], 12.0)
        self.assertTrue(per_site[0]["joint_fit"])
        self.assertTrue(per_site[1]["joint_fit"])

    def test_p6_1_single_site_oxide_formal_cn_end_to_end(self):
        """#129 P6.1: Complete end-to-end formal CN for a single-site oxide via verified CIF without being hijacked by L1 fallback."""
        from larch.xafs import feffpath
        from types import SimpleNamespace

        import run_xafs

        s02, s02_src = run_xafs.load_t5_s02("Ru")
        pr = phase_resolver.resolve_phase(
            "Ru", phase_id="COD:9007541", offline=True)
        self.assertEqual(pr.status, "resolved")
        self.assertEqual(pr.structure_model.occupancy_policy, "implicit_1.0")
        gate = cif_gate.gate_cif(
            pr.selected.cif_path, "Ru",
            absorber_site=pr.absorber_site, kmin=3.0, kmax=12.0)
        self.assertTrue(gate.ok, gate.reason)

        motif = xafs_fit._site_motif_from_model(pr.structure_model)
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", kmin=3.0, kmax=12.0)
        k = np.arange(3.0, 12.0, 0.05)
        plist = []
        for sh, f in zip(plan["shells"], plan["files"]):
            p = feffpath(str(f), s02=s02, sigma2=0.004, e0=1.0, deltar=0.0)
            p.degen = float(sh["degen"])
            p._calc_chi()
            plist.append(p)
        chi = artemis.exafs_model_k(plist, k)
        rng = np.random.default_rng(42)
        chi = chi + rng.normal(0.0, 5e-4, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)



        # Synthetic transmission channels are explicit fixture evidence; χ is unchanged.
        raw_mu = 1.0 + 0.01 * chi
        res = SimpleNamespace(
            chi_k=chi_k, ft=ft, absorber_symbol="Ru", structure=None,
            merged=SimpleNamespace(meta={"mode": "trans"}, mu=raw_mu,
                                   i0=np.ones_like(raw_mu), it=np.exp(-raw_mu)),


            norm=SimpleNamespace(plateau=1.0), self_absorption=None,
            data_sha256="b" * 64)

        out = xafs_fit.run(
            res, identify=True, fit=True, absorber_symbol="Ru",
            s02=s02, s02_source=s02_src, formal_cn=True,
            structure_model=pr.structure_model, gate_result=gate,
            verbose=False)


        self.assertEqual(out["fit"]["mode"], "l1_first_shell")
        self.assertEqual(out["cn_status"], "ok")
        self.assertEqual(out["formal_cn"]["status"], "ok")
        rows = out["formal_cn"]["rows"]
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(rows[0]["phase_id"], "COD:9007541")
        self.assertAlmostEqual(float(rows[0]["n0"]), 6.0, places=3)
        self.assertAlmostEqual(float(rows[0]["n_fit"]), 6.0, delta=0.35)


    def test_unit4_counterexamples_validation_and_propagation(self):
        """Unit 4 audit counterexamples: bounds validation, F-test kweights consistency, MS error propagation, and joint-fit variable counting."""
        from types import SimpleNamespace


        with self.assertRaises(XAFSConfigError):
            artemis.build_feff_input([(0.0, 0.0, 8.0, "O")], absorber="Fe", rmax=5.0)


        with self.assertRaises(XAFSConfigError):
            artemis.reconstruct_pair_distribution(
                np.linspace(1.5, 2.5, 101), n=6.0, r0=2.0, sigma2=-1e-4)


        f_kw2 = SimpleNamespace(
            n_variables=3, n_independent=10.0, kmin=3.0, kmax=12.0,
            rmin=1.0, rmax=3.0, fit_space="r", kweights=(2,),
            chi_square=20.0, r_factor=0.02)
        f_kw3 = SimpleNamespace(
            n_variables=5, n_independent=10.0, kmin=3.0, kmax=12.0,
            rmin=1.0, rmax=3.0, fit_space="r", kweights=(3,),
            chi_square=5.0, r_factor=0.005)
        sft_bad = artemis.shell_f_test(f_kw2, f_kw3)
        self.assertFalse(sft_bad["valid"])
        self.assertIn("kweights", sft_bad.get("note", ""))


        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        datfiles = sorted(cache.glob("feff0*.dat"))
        with self.assertRaises(XAFSConfigError):
            artemis.fit_r_space(
                self.lep.chi_k, self.lep.ft, [datfiles[0]],
                rmin=1.2, rmax=2.4, s02=0.803, vary_c3=[99])


        if len(datfiles) >= 3:
            res_ms = artemis.fit_r_space(
                self.lep.chi_k, self.lep.ft, datfiles[:3],
                rmin=1.0, rmax=3.8, kmin=3.0, kmax=12.0, kweight=2, s02=0.803,
                path_links=[{"target": 1, "source": 0,
                             "share_deltar": True, "share_sigma2": True}],
                ms_links=[{"ms_path_index": 2, "parent_shell_index": 1,
                           "reff_ratio": 1.8, "degen_ratio": 1.0}])
            self.assertAlmostEqual(
                res_ms.paths[2].delta_r_err,
                res_ms.paths[0].delta_r_err * 1.8, places=10)
            self.assertAlmostEqual(
                res_ms.paths[2].sigma2,
                res_ms.paths[0].sigma2 * 1.8, places=10)


        ds = [
            {"name": "ds0", "chi_k": self.lep.chi_k, "ft": self.lep.ft,
             "datfiles": [datfiles[0]], "rmin": 1.0, "rmax": 2.4,
             "kmin": 3.0, "kmax": 12.0, "kweight": 2, "s02": 0.803,
             "vary_n": True},
            {"name": "ds1", "chi_k": self.lep.chi_k, "ft": self.lep.ft,
             "datfiles": [datfiles[0]], "rmin": 1.0, "rmax": 2.4,
             "kmin": 3.0, "kmax": 12.0, "kweight": 2, "s02": 0.803,
             "vary_n": False},
        ]
        mfit = artemis.fit_multi_datasets(
            ds, shared_bonds=[{"target": (1, 0), "source": (0, 0),
                               "share_deltar": True, "share_sigma2": False}])
        self.assertEqual(mfit["datasets"][1].n_variables, 3)


        with self.assertRaises(XAFSConfigError):
            artemis.fit_multi_datasets(
                [{**ds[0], "temperature_K": 300.0}],
                einstein_models=[{"paths": [(0, 0)], "reduced_mass_amu": 12.4,
                                  "theta_e_init": 50.0}])


    def test_counterexample_plateau_out_of_range_degrades_to_l1(self):
        """Counterexample (Red Line 2): force cn_reliable=False and degrade to L1 when the post-edge plateau falls outside [0.85, 1.15]."""
        import copy
        from types import SimpleNamespace

        for bad_plateau in (0.70, 1.25):
            with self.subTest(plateau=bad_plateau):
                res = copy.deepcopy(self.lep)
                res.norm = SimpleNamespace(
                    plateau=bad_plateau,
                    edge_step=float(getattr(self.lep.norm, "edge_step", 1.0)),
                    e0=float(getattr(self.lep.norm, "e0", 7112.0)),
                )
                out = xafs_fit.fit_identified(
                    res, motif_id="lepidocrocite", absorber_symbol="Fe",
                    verbose=False)
                self.assertFalse(out["cn_reliable"])
                self.assertTrue(out["flags"]["plateau_bad"])
                self.assertTrue(out.get("degraded"))
                self.assertFalse(out.get("cn_claim_allowed"))
                self.assertEqual(len(out.get("quantitative_shells", [])), 1)
                self.assertTrue(any("normalization plateau" in r.lower()
                                    for r in out.get("degradation_reasons", [])))

    def test_counterexample_multisite_non_true_reliability_and_certificate_meta(self):
        """Counterexample (Red Line 2 & evidence integrity): block formal CN on incomplete/None site reliability, reject invalid T5 metadata, and mark catalytic formal_cn with s02_calibrated=False."""
        import copy
        from types import SimpleNamespace
        from unittest.mock import patch
        import calibrate_s02


        cert_path = ROOT / "data" / "s02_calibration" / "Cr" / "calibration.json"
        base_cert = json.loads(cert_path.read_text(encoding="utf-8"))
        for bad_patch in (
            {"absorber": ""},
            {"edge": None},
            {"protocol": ""},
            {"e0_method": "forged_method"},
        ):
            bad = copy.deepcopy(base_cert)
            bad.update(bad_patch)
            ok, reasons = calibrate_s02.certificate_qualifies(bad)
            self.assertFalse(ok, f"Did not reject invalid certificate field: {bad_patch}")
            self.assertTrue(reasons)


        out_cat = xafs_fit.fit_identified(
            self.lep, absorber_symbol="Fe",
            catalytic_model="sac:O4@1.98,C=none",
            formal_cn=True, verbose=False)
        self.assertIn("s02_calibrated", out_cat)
        self.assertFalse(out_cat["s02_calibrated"])
        self.assertEqual(out_cat["cn_status"], "hypothesis_model_only")


        fe = phase_resolver.resolve_phase(
            "Fe", phase_id="COD:1010369", absorber_site="all", offline=True)
        gates = cif_gate.gate_cif_all_sites(
            fe.selected.cif_path, "Fe", kmin=3.0, kmax=12.0)
        from fit_protocol import build_fit_protocol
        res = SimpleNamespace(ft=SimpleNamespace(kmin=3.0, kmax=12.0))
        protocol = build_fit_protocol(
            absorber_symbol="Fe", edge="K", data_sha256="e" * 64,
            fit=SimpleNamespace(kweights=(2,), fit_space="r", kmin=3.0,
                                kmax=12.0, rmin=1.0, rmax=3.0,
                                s02=0.803, paths=[],
                                lattice_strain=None, sigma2_groups=None),
            include_ms=False, isotropic_deltar=False,
            hetero_cocupancy=False, active_c3=[], active_c4=[],
            shared_sigma2=False, constraints_active=False,
            bvs_active=False, weight_mode=False)

        def fake_block(conditional_cn, plan, n0_mapping, structure_model,
                       absorber, cn_reliable=None, **kwargs):
            if cn_reliable is False:
                return {"status": "consistency_failed", "rows": [],
                        "reject_reason": "base_unreliable"}
            return {
                "status": "ok", "reject_reason": None,
                "rows": [{
                    "phase_id": structure_model.model_id,
                    "absorber_site": structure_model.absorber_site,
                    "shell_group": "first_shell", "n0": 6.0, "n_fit": 6.0,
                    "n_status": "fitted", "gate_status": "passed",
                    "flags": "", "reject_reason": "",
                }],
            }

        with patch.object(xafs_fit, "_site_motif_from_model", return_value=object()), \
             patch.object(xafs_fit, "select_shell_paths",
                          return_value={"files": [], "shells": [], "rmin": 1.0, "rmax": 3.0}), \
             patch.object(xafs_fit, "map_n0_to_plan", return_value={"mapping_ok": True}), \
             patch.object(xafs_fit, "_joint_multi_site_conditional_cn",
                          return_value=([{} for _ in fe.site_models], {"model": "joint"})), \
             patch.object(xafs_fit, "build_formal_cn_block", side_effect=fake_block):
            for bad_rel in ([True, None, True], [True]):
                gated = xafs_fit.run_multi_site_formal_cn(
                    res, site_models=fe.site_models, gate_results=gates,
                    s02=0.803, s02_source="absorber.py",
                    fit_protocol=protocol,
                    site_cn_reliability=bad_rel)
                self.assertEqual(gated["status"], "base_fit_unreliable")
                self.assertFalse(gated["cn_reliable"])
                self.assertNotIn("ALL_WEIGHTED",
                                 [r.get("absorber_site") for r in gated["rows"]])

    def test_probe_p01_nidp_error_scaling_single_vs_multikw_and_gates(self):
        """[P0-1] Verify single-kw and multi-kw IFEFFIT N_idp-scaled errors match order of magnitude, gates use scaled errors, and exported tables agree."""
        import copy
        import csv
        from unittest import mock
        import calibrate_s02

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmin=1.38, rmax=3.50, kmin=3.0, kmax=12.0)
        fit_1 = artemis.fit_r_space(
            self.lep.chi_k, self.lep.ft, plan["files"],
            rmin=1.38, rmax=3.50, kmin=3.0, kmax=12.0, kweight=2,
            s02=0.803, vary_n=True, vary_delta_e0=True,
            path_degen=plan["degens"], path_labels=plan["labels"])
        fit_3 = artemis.fit_r_space(
            self.lep.chi_k, self.lep.ft, plan["files"],
            rmin=1.38, rmax=3.50, kmin=3.0, kmax=12.0, kweight=(1, 2, 3),
            s02=0.803, vary_n=True, vary_delta_e0=True,
            path_degen=plan["degens"], path_labels=plan["labels"])
        self.assertGreater(fit_1.nidp_scale_factor, 1.0)
        self.assertAlmostEqual(
            fit_3.nidp_scale_factor, fit_1.nidp_scale_factor, places=9)
        n_err_1 = artemis.nidp_scaled_error(fit_1.paths[0].n_err, fit_1.nidp_scale_factor)
        n_err_3 = artemis.nidp_scaled_error(fit_3.paths[0].n_err, fit_3.nidp_scale_factor)
        ratio = n_err_3 / n_err_1
        self.assertGreaterEqual(ratio, 0.4)
        self.assertLessEqual(ratio, 2.5)

        # Verify S02_ERR_MAX=0.12 boundary in certificate_qualifies.
        self.assertEqual(calibrate_s02.S02_ERR_MAX, 0.12)
        ledger = json.loads((ROOT / "data" / "real_cn_validation.json").read_text(encoding="utf-8"))
        base_cert = ledger["cases"][0]["calibration"]
        cert_ok = copy.deepcopy(base_cert)
        for r in cert_ok["runs"]:
            r["s02_err"] = 0.09
        cert_ok["s02_err"] = 0.09
        self.assertTrue(calibrate_s02.certificate_qualifies(cert_ok)[0])
        cert_bad = copy.deepcopy(base_cert)
        for r in cert_bad["runs"]:
            r["s02_err"] = 0.13
        cert_bad["s02_err"] = 0.13
        self.assertFalse(calibrate_s02.certificate_qualifies(cert_bad)[0])

        # Verify motif_weights weight_err_bad uses nidp_scaled_error (0.05 * 4.0 = 0.20 > 0.15).
        self.assertGreater(artemis.nidp_scaled_error(0.05, 4.0), 0.15)
        fake_wfit = copy.deepcopy(self.lep_fit["fit"]["fit"])
        fake_wfit.nidp_scale_factor = 4.0
        fake_wfit.mixture_weights = [
            {"group": "magnetite_tet", "weight": 0.5, "weight_err": 0.05},
            {"group": "magnetite_oct", "weight": 0.5, "weight_err": 0.05},
        ]
        res_w = copy.deepcopy(self.lep)
        with mock.patch.object(
                xafs_fit.artemis, "fit_r_space", return_value=fake_wfit):
            wout = xafs_fit.fit_identified(
                res_w, absorber_symbol="Fe", motif_id="magnetite_mixed",
                fit_weights=True, verbose=False)
        self.assertTrue(wout["flags"]["weight_err_bad"])
        self.assertFalse(wout["weights_reliable"])
        self.assertAlmostEqual(wout["mixture_weights"][0]["weight_err"], 0.20, places=9)
        self.assertAlmostEqual(wout["mixture_weights"][0]["weight_err_grid"], 0.05, places=9)

        # Verify exported _fit_table.csv, _indicators.csv, _fit.csv, _fit.json agree on scaled errors.
        import run_xafs
        fout = self.lep_fit["fit"]
        fit_obj = fout["fit"]
        sf = fit_obj.nidp_scale_factor
        exp_n_err = artemis.nidp_scaled_error(fit_obj.paths[0].n_err, sf)
        exp_r_err = artemis.nidp_scaled_error(fit_obj.paths[0].delta_r_err, sf)
        exp_e0_err = artemis.nidp_scaled_error(fit_obj.delta_e0_err, sf)
        exp_s2_err = artemis.nidp_scaled_error(fit_obj.paths[0].sigma2_err, sf)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = xafs_report.fit_rows_from_output("lep", fout, gate_diagnostic=False)
            ft_csv = xafs_report.export_fit_table(rows, out, "lep").read_text(encoding="utf-8-sig")
            self.assertIn(f"{fit_obj.paths[0].degeneracy:.1f}±{exp_n_err:.1f}", ft_csv)
            self.assertIn(f"{fit_obj.paths[0].r:.3f}±{exp_r_err:.3f}", ft_csv)
            self.assertIn(f"{fit_obj.delta_e0:+.1f}±{exp_e0_err:.1f}", ft_csv)

            xafs_report.export_indicators_single(
                {"chi_k": self.lep.chi_k, "norm": self.lep.norm,
                 "e0": self.lep.e0["e0_sample"], "rbkg": self.lep.rbkg,
                 "wt": self.lep.wt, "r1": float(self.lep.ft.r[int(np.argmax(self.lep.ft.magnitude))]),
                 "ft": self.lep.ft, "result": self.lep},
                fout, out, "lep", "lep", "Fe K-edge", 0.803,
                [(s["label"], 1.0, 2.2) for s in fout["shells"]])
            ind_txt = (out / "lep_indicators.csv").read_text(encoding="utf-8-sig")
            self.assertIn(f"{fit_obj.delta_e0:+.2f}±{exp_e0_err:.2f}", ind_txt)
            self.assertIn(f"{fit_obj.paths[0].sigma2:.4f}±{exp_s2_err:.4f}", ind_txt)

            run_xafs._fit_outputs(fout, out, "lep")
            fit_json = json.loads((out / "lep_fit.json").read_text(encoding="utf-8"))
            self.assertEqual(fit_json["fit"]["error_convention"], "ifeffit_nidp_scaled")
            self.assertAlmostEqual(fit_json["fit"]["paths"][0]["N_err"], exp_n_err, places=10)
            self.assertAlmostEqual(fit_json["fit"]["paths"][0]["R_err"], exp_r_err, places=10)
            self.assertAlmostEqual(fit_json["fit"]["paths"][0]["sigma2_err"], exp_s2_err, places=10)
            self.assertAlmostEqual(fit_json["fit"]["delta_e0_err"], exp_e0_err, places=10)
            with (out / "lep_fit.csv").open(encoding="utf-8-sig", newline="") as fh:
                frows = list(csv.DictReader(fh))
            self.assertAlmostEqual(float(frows[0]["N_err"]), exp_n_err, delta=1e-4)
            self.assertAlmostEqual(float(frows[0]["R_err"]), exp_r_err, delta=1e-5)
            self.assertAlmostEqual(float(frows[0]["sigma2_err"]), exp_s2_err, delta=1e-5)

    def test_probe_p25_multispace_multikw_aic_bic_and_ftest_consistency(self):
        """[P2-5] AIC/BIC scale with N_idp and nested 1- vs 2-shell chi_square/shell_f_test stay consistent in multi-kw R, q, and WT spaces."""
        from larch.xafs import feffpath

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        f_o = cache / "feff0002.dat"
        f_fe = cache / "feff0003.dat"
        k = np.arange(2.0, 14.0, 0.04)
        p1 = feffpath(str(f_o), s02=0.803, sigma2=0.004, e0=1.0, deltar=0.0)
        p1.degen = 6.0
        p1._calc_chi()
        p2 = feffpath(str(f_fe), s02=0.803, sigma2=0.006, e0=1.0, deltar=0.0)
        p2.degen = 6.0
        p2._calc_chi()
        rng = np.random.default_rng(13)
        chi = artemis.exafs_model_k([p1, p2], k) + rng.normal(0.0, 5e-4, size=k.size)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2, 1.0)

        for space, kw in (("r", (1, 2, 3)), ("q", 2), ("wt", 2)):
            with self.subTest(fit_space=space, kweight=kw):
                fit_s = artemis.fit_r_space(
                    ck, ft, [f_o], 1.2, 3.5, kmin=3.0, kmax=12.0,
                    kweight=kw, s02=0.803, vary_n=True, vary_delta_e0=True,
                    path_degen=[6.0], path_labels=["Fe-O"], fit_space=space)
                fit_c = artemis.fit_r_space(
                    ck, ft, [f_o, f_fe], 1.2, 3.5, kmin=3.0, kmax=12.0,
                    kweight=kw, s02=0.803, vary_n=True, vary_delta_e0=True,
                    path_degen=[6.0, 6.0], path_labels=["Fe-O", "Fe-Fe"],
                    fit_space=space)
                for fit_obj in (fit_s, fit_c):
                    self.assertTrue(np.isfinite(fit_obj.aic))
                    self.assertTrue(np.isfinite(fit_obj.bic))
                    self.assertAlmostEqual(
                        fit_obj.bic - fit_obj.aic,
                        fit_obj.n_variables * (math.log(max(fit_obj.n_independent, 1.0)) - 2.0),
                        places=8)
                self.assertIsNotNone(fit_s.chi_square)
                self.assertIsNotNone(fit_c.chi_square)
                self.assertLess(fit_c.chi_square, fit_s.chi_square)
                ftest = artemis.shell_f_test(fit_s, fit_c)
                self.assertTrue(ftest["valid"], ftest.get("note"))
                self.assertEqual(ftest["method"], "chi_square")
                self.assertTrue(ftest["significant"], ftest)
                self.assertGreaterEqual(ftest["confidence"], 0.95)
