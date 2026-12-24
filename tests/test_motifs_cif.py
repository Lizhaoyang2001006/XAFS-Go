# -*- coding: utf-8 -*-
"""Unit 3: Crystallography and motif modeling (CIF, structure ID, SAC/DAC, and phase resolution).

Split verbatim from regression_test.py with all test bodies and assertions unchanged.
"""
from __future__ import annotations

from tests.fixtures import *  # noqa: F401,F403
from tests.fixtures import Fixtures, _find  # noqa: F401




__file__ = str(ROOT / "regression_test.py")


class MotifsCIFTests(Fixtures):

    def test_feff_hole_card_for_l_edges(self):
        sites = [(0.0, 0.0, 0.0, "Pt"), (2.77, 0.0, 0.0, "Pt")]
        expected = {"K": 1, "L1": 2, "L2": 3, "L3": 4}
        for edge, idx in expected.items():
            inp = artemis.build_feff_input(
                sites, absorber="Pt", rmax=3.0, edge=edge)
            self.assertIn(f"HOLE {idx}   1.0", inp)
        with self.assertRaises(XAFSConfigError):
            artemis.build_feff_input(sites, absorber="Pt", edge="M5")

    def test_fit_motif_returns_shell_cn(self):
        fit_out = self.lep_fit["fit"]
        self.assertEqual(fit_out["mode"], "motif")
        self.assertEqual(fit_out["motif"], "lepidocrocite")
        self.assertTrue(fit_out["coverage_ok"])
        self.assertTrue(fit_out["cn_reliable"])
        fit = fit_out["fit"]
        self.assertFalse(fit.overfit)
        first = fit.paths[0]
        self.assertGreater(first.degeneracy, 4.5)
        self.assertLess(first.degeneracy, 8.0)
        self.assertGreater(first.r, 1.90)
        self.assertLess(first.r, 2.15)
        self.assertLess(fit.r_factor, 0.10)

    def test_goethite_motif_is_confident(self):
        res = xafs_pipeline.process_sample(
            [GOETHITE], absorber="Fe", strict=False, verbose=False)
        sid = structure_id.identify_result(
            res, absorber_symbol="Fe", verbose=False)
        self.assertEqual(sid["status"], "confident")
        self.assertEqual(sid["ranked"][0]["id"], "goethite")
        self.assertTrue(sid["coverage_ok"])
        self.assertEqual(sid["uncovered_peaks"], [])

    def test_magnetite_mixed_is_confident(self):
        """Magnetite multi-site ID: combining 8a tetrahedral and 16d octahedral sites resolves 1.35/2.608/3.712 Å peaks to achieve confident Top-1 matching."""
        res = xafs_pipeline.process_sample(
            [MAGNETITE], absorber="Fe", strict=False, verbose=False)
        sid = structure_id.identify_result(
            res, absorber_symbol="Fe", verbose=False)
        self.assertEqual(sid["status"], "confident")
        self.assertEqual(sid["ranked"][0]["id"], "magnetite_mixed")
        self.assertTrue(sid["coverage_ok"])
        self.assertEqual(sid["uncovered_peaks"], [])
        self.assertGreater(sid["confidence"]["margin"], 0.03)

    def test_leave_one_phase_out_no_false_confidence(self):
        """Phase 5 leave-one-phase-out blind test: removing the true phase must degrade to no_match with full ledger provenance rather than false confidence."""
        orig_load = structure_lib.load_library

        def identify_with(res, exclude):
            if not exclude:
                return structure_id.identify(
                    res.ft, res.chi_k.k, absorber_symbol="Fe",
                    kmin=res.ft.kmin, kmax=res.ft.kmax,
                    kweight=res.ft.kweight, verbose=False)

            def filtered(absorber):
                return [m for m in orig_load(absorber)
                        if m.id not in exclude]
            structure_lib.load_library = filtered
            try:
                return structure_id.identify(
                    res.ft, res.chi_k.k, absorber_symbol="Fe",
                    kmin=res.ft.kmin, kmax=res.ft.kmax,
                    kweight=res.ft.kweight, verbose=False)
            finally:
                structure_lib.load_library = orig_load

        mag_res = xafs_pipeline.process_sample(
            [MAGNETITE], absorber="Fe", strict=False, verbose=False)
        cases = [
            ("lepidocrocite", self.lep, {"lepidocrocite"}),
            ("magnetite_mixed", mag_res,
             {m.id for m in orig_load("Fe") if "magnetite" in m.id}),
        ]
        for true_id, res, exclude in cases:
            full = identify_with(res, set())
            self.assertEqual(full["status"], "confident",
                             f"{true_id} should be confident in full-library baseline")
            self.assertEqual(full["ranked"][0]["id"], true_id)
            self.assertEqual(full["uncovered_peaks"], [])

            loo = identify_with(res, exclude)
            ranked_ids = [d["id"] for d in loo["ranked"]]
            self.assertNotIn(true_id, ranked_ids,
                             "True phase was removed from library and must not reappear in candidates")
            self.assertNotEqual(loo["status"], "confident",
                                f"{true_id} still confident after removal = false authorization")
            self.assertEqual(loo["status"], "no_match")
            self.assertGreater(loo["confidence"]["best_score"],
                               structure_id.CONFIDENT_SCORE,
                               "After removal the best residual must exceed gate, yielding no_match")
            conf = loo["confidence"]
            for key in ("best_score", "second_score", "margin",
                        "score_limit", "margin_limit"):
                self.assertIn(key, conf)
            self.assertEqual(conf["score_limit"], structure_id.CONFIDENT_SCORE)
            self.assertEqual(conf["margin_limit"],
                             structure_id.CONFIDENT_MARGIN)
            self.assertTrue(loo["uncovered_peaks"],
                            f"{true_id} should have unexplained peaks after removal (incomplete hypothesis space)")
        self.assertIs(structure_lib.load_library, orig_load,
                      "monkeypatch must be restored without polluting later tests")

    def test_mixture_shell_selection(self):
        """Keep magnetite 8a/16d Fe–O subshells (1.886/2.060 Å) separate in mixture mode and scale degeneracies by site weights (1.33 and 4.0)."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "magnetite_mixed"][0]
        plan = xafs_fit.select_shell_paths(motif, rmax=3.5,
                                           kmin=3.0, kmax=12.0)
        first, second, third = plan["shells"][:3]
        self.assertEqual(first["label"], "Fe-O@1.89")
        self.assertAlmostEqual(first["degen"], 4.0 / 3.0, places=2)
        self.assertEqual(second["label"], "Fe-O@2.06")
        self.assertAlmostEqual(second["degen"], 4.0, places=2)
        self.assertEqual(third["label"], "Fe-Fe@2.97")
        self.assertAlmostEqual(third["degen"], 4.0, places=2)
        self.assertLessEqual(plan["merge_tol"], 0.10,
                             "Mixture must tighten merge tolerance or subshells are swallowed")

    def test_mixture_weight_recovery(self):
        """Verify --fit-weights recovers synthetic tet/oct phase fractions (0.25/0.75) with fixed crystallographic degeneracies and σ²."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "magnetite_mixed"][0]
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmax=2.6, kmin=3.0, kmax=12.0,
            group_by_component=True)
        self.assertEqual(plan["group_names"],
                         ["magnetite_tet", "magnetite_oct"])
        self.assertEqual(plan["groups"], [0, 1])
        self.assertEqual(plan["degens"], [4.0, 6.0],
                         "Weight mode must retain unweighted crystallographic degeneracy")
        self.assertEqual(plan["weight_degenerate_pairs"], [])

        true_w = np.array([0.25, 0.75])
        s02, sigma2, e0 = 0.80, 0.004, 2.0
        k = np.arange(3.0, 12.0, 0.05)
        from larch.xafs import feffpath
        paths = []
        for i, f in enumerate(plan["files"]):
            p = feffpath(str(f), s02=s02, sigma2=sigma2, e0=e0, deltar=0.0)
            p.degen = plan["degens"][i] * true_w[plan["groups"][i]]
            p._calc_chi()
            paths.append(p)
        chi = artemis.exafs_model_k(paths, k)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.zeros_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        fit = artemis.fit_r_space(
            chi_k, ft, plan["files"],
            rmin=plan["rmin"], rmax=plan["rmax"],
            kmin=3.0, kmax=12.0, kweight=2, s02=s02,
            vary_delta_e0=True, vary_n=False,
            vary_sigma2=False, sigma2_init=sigma2,
            path_degen=plan["degens"], path_labels=plan["labels"],
            path_groups=plan["groups"],
            path_group_names=plan["group_names"],
            vary_weights=True, weight_init=[0.5, 0.5])

        self.assertFalse(fit.overfit)
        self.assertLess(fit.r_factor, 0.02, "Noiseless synthetic data should reproduce almost perfectly")
        self.assertIsNotNone(fit.mixture_weights)
        got = [w["weight"] for w in fit.mixture_weights]
        self.assertAlmostEqual(sum(got), 1.0, places=9)
        for kk in range(2):
            self.assertLess(abs(got[kk] - true_w[kk]), 0.03,
                            f"Weight recovery error too large: {got}")
            err = fit.mixture_weights[kk]["weight_err"]
            self.assertTrue(np.isfinite(err))
            self.assertLess(err, 0.03)
            self.assertAlmostEqual(
                fit.paths[kk].degeneracy,
                plan["degens"][kk] * true_w[kk], places=4,
                msg="Effective degeneracy must equal N_crystal*w")
            self.assertIsNotNone(fit.paths[kk].n_err)
        self.assertLess(abs(fit.delta_e0 - e0), 0.6)
        self.assertEqual(len(fit.parameter_names), fit.n_variables)
        self.assertEqual(fit.correlation.shape,
                         (fit.n_variables, fit.n_variables))
        self.assertTrue(np.all(np.isfinite(fit.correlation)))
        self.assertTrue(np.allclose(fit.correlation, fit.correlation.T))
        self.assertTrue(np.allclose(np.diag(fit.correlation), 1.0))
        self.assertLessEqual(np.max(np.abs(fit.correlation
                                           - np.eye(fit.n_variables))), 1.0)

    def test_back_ft_q_space_phase_and_envelope(self):
        """B1-2: Verify back-FT q-space Re χ(q) stays in phase with input k²χ(k) (correlation > 0.95 over q ∈ [4, 10] Å⁻¹)."""
        k = np.arange(1.0, 14.0, 0.05)
        R0, sigma2 = 2.0, 0.004
        chi = np.sin(2.0 * k * R0) * np.exp(-2.0 * k**2 * sigma2) / k**2
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2, 1.0)
        bft = athena.back_ft_to_q_space(ft.r, ft.chi_r, 1.3, 2.5, 0.1)

        self.assertEqual(len(bft.q), len(bft.chi_q))
        self.assertTrue(np.all(np.diff(bft.q) > 0), "q axis is not strictly increasing")
        self.assertTrue(np.all(bft.magnitude >= 0))
        self.assertTrue(np.all(np.isfinite(bft.magnitude)))
        self.assertEqual(len(bft.r_window), len(ft.r))

        mask = (bft.q >= 4.0) & (bft.q <= 10.0)
        self.assertGreater(int(mask.sum()), 50)
        target = np.interp(bft.q[mask], k, k**2 * chi)
        corr = float(np.corrcoef(bft.real[mask], target)[0, 1])
        self.assertGreater(corr, 0.95,
                           f"Re chi(q) correlation with k^2 chi is only {corr:.4f} (sign/phase error?)")
        self.assertGreater(float(bft.magnitude[mask].max()), 0.0)

    def test_lcf_and_pca_synthetic_mixture(self):
        """B2-2: Recover weights of a 3-endmember synthetic mixture; confirm the first 3 PCA components explain > 99.9% variance."""
        import xafs_lcf

        goe = xafs_pipeline.process_sample(
            [GOETHITE], absorber="Fe", strict=False, verbose=False).norm
        mag = xafs_pipeline.process_sample(
            [MAGNETITE], absorber="Fe", strict=False, verbose=False).norm
        lep = self.lep.norm

        x = np.arange(-20.0, 60.0, 0.2)

        def flat(n):
            arr = n.flattened if n.flattened is not None else n.mu_norm
            return np.interp(x, n.energy - n.e0, arr)

        y_lep, y_goe, y_mag = flat(lep), flat(goe), flat(mag)
        rng = np.random.default_rng(42)
        y = 0.35 * y_lep + 0.65 * y_goe + rng.normal(0, 1e-3, x.size)
        target = NormalizedScan(
            energy=lep.e0 + x, mu=y, mu_norm=y,
            pre_edge_line=np.zeros_like(y), edge_step=1.0,
            plateau=1.0, e0=lep.e0, flattened=y.copy())
        res = xafs_lcf.lcf_from_scans(
            target, {"lepido": lep, "goethite": goe, "magnetite": mag},
            mode="xanes")
        self.assertLess(abs(res["weights"]["lepido"] - 0.35), 0.02)
        self.assertLess(abs(res["weights"]["goethite"] - 0.65), 0.02)
        self.assertLess(abs(res["weights"]["magnetite"]), 0.02)
        self.assertLess(res["r_factor"], 1e-3)

        specs = []
        for i, (a, b, c) in enumerate([
                (0.2, 0.8, 0.0), (0.5, 0.5, 0.0), (0.8, 0.2, 0.0),
                (0.4, 0.1, 0.5), (0.1, 0.4, 0.5), (0.3, 0.3, 0.4)]):
            yy = (a * y_lep + b * y_goe + c * y_mag
                  + rng.normal(0, 1e-4, x.size))
            specs.append((f"mix{i}", x, yy))
        pca = xafs_lcf.run_pca(specs, -20.0, 60.0)
        cum3 = float(np.sum(pca["explained_variance_ratio"][:3]))
        self.assertGreater(cum3, 0.999,
                           f"First 3 principal components explain only {cum3:.6f}")

    def test_wt_complex_residual_catches_phase_inversion(self):
        """B5-1: Confirm complex WT residual detects π phase inversion (R=4) while keeping the true S7 model below 0.25."""
        kmax = float(min(12.0, np.max(self.lep.chi_k.k)))
        inverted = larch_wt.compute_model_wt_residual(
            self.lep.chi_k, -np.asarray(self.lep.chi_k.chi),
            sigma=1.5, kmin=3.0, kmax=kmax, kweight=2, rmax=4.0)
        self.assertLess(inverted["r_factor"], 1e-12,
                        f"Inverted-model amplitude residual={inverted['r_factor']:.3e}; "
                        f"amplitude-only metric should fail completely")
        self.assertIsNotNone(inverted["complex_r_factor"])
        self.assertAlmostEqual(inverted["complex_r_factor"], 4.0, places=6)
        self.assertEqual(inverted["complex_residual_map"].shape,
                         inverted["wt_data"].magnitude.shape)

        wt = larch_wt.continuous_wavelet_transform(
            self.lep.chi_k, sigma=1.5, kmin=3.0, kmax=kmax,
            kweight=2, rmax=4.0, normalize=True)
        self.assertEqual(wt.complex_map.shape, wt.magnitude.shape)
        self.assertLess(float(np.max(np.abs(
            np.abs(wt.complex_map) - wt.magnitude))), 1e-12,
            "With normalize=True, |complex_map| and magnitude are not normalized together")
        self.assertIsNotNone(wt.phase)
        self.assertEqual(wt.phase.shape, wt.magnitude.shape)

        fit = self.lep_fit["fit"]["fit"]
        self.assertIsNotNone(fit.model_k)
        real = larch_wt.compute_model_wt_residual(
            self.lep.chi_k, fit.model_k, sigma=1.5, kmin=3.0,
            kmax=kmax, kweight=2, rmax=4.0)
        self.assertLess(real["complex_r_factor"], 0.25,
                        f"Real S7 model complex R-factor="
                        f"{real['complex_r_factor']:.4f} ≥0.25")

        prof = larch_wt.extract_k_profile(wt, 1.47, half_width=0.25)
        self.assertIsNotNone(prof["phase_ridge"])
        self.assertIsNotNone(prof["phase_slice"])
        self.assertEqual(len(prof["phase_ridge"]), len(prof["k"]))
        self.assertGreaterEqual(prof["beat_node_phase_jump"], 0.0)

    def test_isotropic_lattice_expansion_constraint(self):
        """B7-1: Compress M ΔR parameters into one global α on synthetic NiO (Rf < 1e-4, n_var 13→10); degrade real NiO honestly when uniform scaling fails."""
        from types import SimpleNamespace

        motif = [m for m in structure_lib.load_library("Ni")
                 if m.id == "nio_bunsenite_cod_1010093"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        paths = []
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                paths.append(p)
        paths.sort(key=lambda p: p.reff)
        paths = paths[:4]
        self.assertEqual(len(paths), 4, "NiO four-shell FEFF paths are incomplete")

        alpha_true = 0.004
        k = np.arange(2.0, 13.0, 0.02)
        for p in paths:
            artemis.set_path_parameters(
                p, s02=1.0, sigma2=0.004,
                delta_r=alpha_true * float(p.reff), delta_e0=0.0)
        chi = artemis.exafs_model_k(paths, k)
        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        synthetic = SimpleNamespace(
            chi_k=ck, ft=ft,
            structure={"status": "confident", "coverage_ok": True,
                       "ranked": [{"id": motif.id}]},
            merged=None, norm=None, self_absorption=None,
            absorber_symbol="Ni")
        free = xafs_fit.fit_identified(
            synthetic, absorber_symbol="Ni", rmax=4.3,
            verbose=False)["fit"]
        iso = xafs_fit.fit_identified(
            synthetic, absorber_symbol="Ni", rmax=4.3,
            isotropic_deltar=True, verbose=False)["fit"]
        self.assertEqual(free.n_variables, 13)
        self.assertEqual(iso.n_variables, 10,
                         f"Variable count after isotropic constraint {iso.n_variables} != 10")
        self.assertEqual(free.n_variables - iso.n_variables,
                         len(iso.paths) - 1)
        self.assertLess(iso.r_factor, 1e-4,
                        f"Synthetic isotropic NiO Rf={iso.r_factor:.3e} >= 1e-4")
        self.assertIsNotNone(iso.lattice_strain)
        self.assertIsNotNone(iso.lattice_strain_err)
        self.assertLess(abs(iso.lattice_strain - alpha_true), 1e-9,
                        f"alpha recovered {iso.lattice_strain:.12f} vs true {alpha_true}")
        for p in iso.paths:
            self.assertLess(
                abs(p.delta_r / p.reff - iso.lattice_strain), 1e-12,
                f"{p.label} Delta R/Reff disagrees with global alpha")

        exp = xafs_pipeline.process_sample(
            [NIO], absorber="Ni", strict=False, verbose=False)
        exp_iso = xafs_fit.fit_identified(
            exp, absorber_symbol="Ni", rmax=4.3,
            isotropic_deltar=True, verbose=False)
        self.assertGreater(exp_iso["fit"].r_factor, 0.08,
                           "Experimental NiO isotropic-alpha constraint unexpectedly reached Rf<0.08; "
                           "check for artificial compensation")
        self.assertFalse(exp_iso["cn_reliable"],
                         "Experimental NiO has Rf>0.08 but CN is still marked reliable")
        self.assertIn("isotropic lattice constraint", exp_iso["warning"])

    def test_cif_partial_occupancy_and_vacancy_scaling(self):
        """B7-2: Handle CIF partial occupancy, co-occupancy merging (≥ 0.08 Å spacing), and degeneracy scaling (6×0.75=4.5, 8×1.0=8.0) through FEFF6."""
        cif_text = """data_test_occ
_cell_length_a 4.10
_cell_length_b 4.10
_cell_length_c 4.10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'Pm-3m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
O1 O 0.5 0.0 0.0 0.75
Co1 Co 0.5 0.5 0.5 0.6
Ni1 Ni 0.5 0.5 0.5 0.4
"""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "occ.cif"
            cif.write_text(cif_text, encoding="utf-8")

            legacy = artemis.read_cif_sites(cif, absorber="Fe", rmax=6.0)
            self.assertGreater(len(legacy), 10)
            self.assertTrue(all(len(s) == 4 for s in legacy),
                            "Default mode is no longer a 4-tuple, breaking existing CIF calls")
            sites2, occs2 = artemis.read_cif_sites(
                cif, absorber="Fe", rmax=6.0, with_occupancy=True)
            self.assertEqual(len(sites2), len(occs2))
            five = artemis.read_cif_sites(
                cif, absorber="Fe", rmax=6.0, return_occupancy=True)
            self.assertEqual(len(five[0]), 5)
            self.assertEqual(five[0][3], "O")
            self.assertAlmostEqual(five[0][4], 0.75, places=12)

            pos = np.array([s[:3] for s in five])
            dmin = min(float(np.linalg.norm(pos[i] - pos[j]))
                       for i in range(len(pos))
                       for j in range(i + 1, len(pos)))
            self.assertGreaterEqual(dmin, 0.08,
                                    f"Shared-occupancy merge still has spacing {dmin:.4f} A < 0.08")
            co_sites = [s for s in five if s[3] == "Co"]
            self.assertGreaterEqual(len(co_sites), 8)
            self.assertTrue(all(abs(s[4] - 1.0) < 1e-12 for s in co_sites),
                            f"Co/Ni shared occupancy not clamped to occ=1.0: {co_sites[0][4]}")
            self.assertFalse(any(s[3] == "Ni" for s in five),
                             "Co/Ni shared occupancy was not merged into one site")
            self.assertAlmostEqual(
                float(np.linalg.norm(co_sites[0][:3])),
                2.05 * np.sqrt(3.0), places=6)


            feff_dir = Path(tmp) / "feff_occ"
            feff_inp = artemis.build_feff_input(
                legacy, absorber="Fe", rmax=4.2, edge="K", title="occ_test")
            datfiles = artemis.run_feff6l(feff_inp, feff_dir)
            self.assertGreaterEqual(len(datfiles), 2)

            scale = artemis.cif_shell_occupancy_scale(cif, "Fe", rmax=6.0)
            o_scale = [occ for (dist, el, occ) in scale
                       if el == "O" and abs(dist - 2.05) < 1e-6]
            self.assertEqual(len(o_scale), 6)
            self.assertTrue(all(abs(occ - 0.75) < 1e-12 for occ in o_scale),
                            f"First-shell O occupancy scaling error: {o_scale}")

            motif = structure_lib.Motif(
                id="occ_test", absorber="Fe", kind="crystal",
                nuclearity="crystal", cell={"a": 4.10},
                spacegroup="Pm-3m",
                asym_sites=[
                    {"el": "Fe", "x": 0.0, "y": 0.0, "z": 0.0},
                    {"el": "O", "x": 0.5, "y": 0.0, "z": 0.0, "occ": 0.75},
                    {"el": "Co", "x": 0.5, "y": 0.5, "z": 0.5,
                     "occ": 0.6},
                    {"el": "Ni", "x": 0.5, "y": 0.5, "z": 0.5,
                     "occ": 0.4}],
                cif_path=str(cif),
                sites=[(x, y, z, el) for (x, y, z, el) in legacy])
            plan = xafs_fit.select_shell_paths(
                motif, edge="K", rmax=3.8, kmin=3.0, kmax=12.0)
            self.assertEqual(plan["labels"][0], "Fe-O@2.05")
            self.assertAlmostEqual(plan["degens"][0], 4.5, places=12,
                                   msg=f"First-shell Fe-O degeneracy {plan['degens'][0]} != 6*0.75")
            co_idx = plan["labels"].index("Fe-Co@3.55")
            self.assertAlmostEqual(plan["degens"][co_idx], 8.0, places=12,
                                   msg=f"Second-shell Fe-Co degeneracy {plan['degens'][co_idx]} != 8*1.0")

    def test_phase_corrected_ft_and_wt(self):
        """#54 B11-1: Verify FEFF total phase-shift correction brings both FT and WT peak positions within 0.05 Å of Reff."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        first = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                if first is None or p.reff < first[1].reff:
                    first = (f, p)
        datfile, path0 = first
        reff = float(path0.reff)
        k = np.arange(2.0, 13.0, 0.02)
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(
            p, s02=1.0, delta_r=0.0, sigma2=0.004, delta_e0=0.0)
        chi = artemis.exafs_model_k([p], k)
        phi = artemis.path_total_phase(datfile, k)
        self.assertEqual(phi.shape, k.shape)
        self.assertTrue(np.all(np.isfinite(phi)))
        self.assertIn(artemis.path_total_phase.last_source,
                      ("feff_pha", "hilbert_fallback"))

        def ft_peak(phase_correct):
            ft = athena.ft_to_r_space(
                k, chi, None, 3.0, 12.0, 2, phase_correct=phase_correct)
            m = (ft.r >= 0.8) & (ft.r <= 2.8)
            return float(ft.r[m][np.argmax(np.abs(ft.chi_r[m]))])

        raw_peak = ft_peak(None)
        corrected_peak = ft_peak(phi)
        self.assertGreater(raw_peak, 1.3)
        self.assertLess(raw_peak, 1.7)
        self.assertLess(abs(corrected_peak - reff), 0.05,
                        f"Corrected FT peak {corrected_peak:.4f} vs Reff {reff:.4f}")

        ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                  mu_norm=np.ones_like(k), rbkg=1.0)

        def wt_peak(phase_correct):
            wt = larch_wt.continuous_wavelet_transform(
                ck, sigma=1.5, kmin=3.0, kmax=12.0, kweight=2,
                rmax=3.0, phase_correct=phase_correct)
            m = (wt.r >= 0.8) & (wt.r <= 2.8)
            mag = wt.magnitude[:, m]
            ij = np.unravel_index(int(np.argmax(mag)), mag.shape)
            return float(wt.r[m][ij[1]])

        wt_raw = wt_peak(None)
        wt_corrected = wt_peak(phi)
        self.assertLess(wt_raw, 1.7)
        self.assertLess(abs(wt_corrected - reff), 0.05,
                        f"Corrected WT peak {wt_corrected:.4f} vs Reff {reff:.4f}")

    def test_hetero_cocupancy_dual_branch_paths(self):
        """#55 B11-1: Split hetero-element co-occupied site Ti(0.7)/Ru(0.3) into dual branches with occupancy sum = 1 and degeneracy sum = 8."""
        cif_text = """data_test_hetero
_cell_length_a 4.10
_cell_length_b 4.10
_cell_length_c 4.10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'Pm-3m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
Ti1 Ti 0.5 0.5 0.5 0.7
Ru1 Ru 0.5 0.5 0.5 0.3
"""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "hetero.cif"
            cif.write_text(cif_text, encoding="utf-8")
            out = artemis.cif_hetero_cocupancy_branches(
                cif, "Fe", rmax=5.0, delta_z=3, occ_min=0.10)
        self.assertFalse(out["single_element_approx"],
                         "Ti/Ru shared occupancy was misclassified as single-element approximation")
        hetero_shells = [s for s in out["shells"]
                         if not s["single_element_approx"]]
        self.assertEqual(len(hetero_shells), 1)
        shell = hetero_shells[0]
        self.assertAlmostEqual(shell["distance"], 3.5507041555161982,
                               places=10)
        self.assertEqual(shell["n_geom"], 8)
        branches = {b["element"]: b for b in shell["branches"]}
        self.assertEqual(set(branches), {"Ti", "Ru"})
        self.assertAlmostEqual(branches["Ti"]["occ"], 0.7, places=12)
        self.assertAlmostEqual(branches["Ru"]["occ"], 0.3, places=12)
        self.assertAlmostEqual(
            branches["Ti"]["occ"] + branches["Ru"]["occ"], 1.0, places=12)
        self.assertAlmostEqual(
            branches["Ti"]["degen"] + branches["Ru"]["degen"],
            shell["n_geom"], places=12)
        self.assertAlmostEqual(branches["Ti"]["degen"], 5.6, places=12)
        self.assertAlmostEqual(branches["Ru"]["degen"], 2.4, places=12)

    def test_sac_dac_cluster_generator_and_element_expansion(self):
        """#60 B12-2: Verify SAC/DAC cluster geometry and feff6l execution, keeping 12 new elements uncalibrated and Fe/Co/Ni/Cu/Pt S0² unchanged."""
        sites = artemis.sac_cluster_sites(
            bond_m_ligand=2.0, ligand="N", n_coord=4,
            axial=None, carbon_shell=True, ring_radius=2.9)
        n_sites = [s for s in sites if s[3] == "N"]
        c_sites = [s for s in sites if s[3] == "C"]
        self.assertEqual(len(n_sites), 4)
        self.assertEqual(len(c_sites), 8)
        for s in n_sites:
            self.assertLess(abs(float(np.linalg.norm(s[:3])) - 2.0), 1e-9)
        for s in c_sites:
            self.assertLess(
                abs(float(np.linalg.norm(s[:3])) - 2.9), 0.2)
        inp = artemis.build_feff_input(
            sites, absorber="Fe", rmax=4.0, title="sac_test")
        with tempfile.TemporaryDirectory() as tmp:
            files = artemis.run_feff6l(inp, tmp)
            self.assertGreaterEqual(len(files), 1, "FEFF generated no path files")


            p0 = artemis.load_feff_path(files[0])
            self.assertGreater(p0.reff, 1.0)

        dac = artemis.diatomic_m1m2_sites(
            "Fe", "Co", bond_length=2.5, ligand="N",
            n_coord=4, ligand_bond=2.0)
        m2 = [s for s in dac if s[3] == "Co"]
        self.assertEqual(len(m2), 1)
        self.assertAlmostEqual(m2[0][2], 2.5, places=12)
        self.assertEqual(sum(1 for s in dac if s[3] == "N"), 8)

        new_elements = ("Cr", "Mn", "Zn", "Mo", "Ru", "Rh",
                        "Pd", "Ag", "Ir", "Au", "Ce", "U")
        for sym in new_elements:
            cfg = get_absorber(sym)
            self.assertFalse(cfg.calibrated, f"{sym} must not be marked calibrated")
            self.assertIsNone(cfg.s02, f"{sym} S0^2 must be None")
            self.assertTrue(np.isfinite(cfg.e0_edge))
            self.assertTrue(np.isfinite(cfg.kmax_ceiling))
            self.assertIn(sym, artemis.COVALENT_RADII)
        calibrated = {"Fe": 0.803, "Co": 0.7308, "Ni": 0.7795,
                      "Cu": 0.8670, "Pt": 0.8075}
        for sym, s02 in calibrated.items():
            self.assertEqual(get_absorber(sym).s02, s02,
                             f"{sym} calibrated S0^2 was modified")

    def test_dynamic_motif_collision_facet_alloy_guards(self):
        """#19③: Reject dynamic catalytic motif atomic collisions and unimplemented facets, and honestly disclose alloy compositions."""

        with self.assertRaises(XAFSConfigError):
            structure_lib.build_sac_motif("Fe", bond_m_ligand=0.3, carbon_shell=False)
        with self.assertRaises(XAFSConfigError):
            structure_lib.build_dac_motif("Fe", "Co", bond_length=0.3)
        with self.assertRaises(XAFSConfigError):
            structure_lib.build_alloy_motif("Pt", "Co", r_aa=0.3, r_ab=0.3)

        for facet in ("111", "100", "110"):
            with self.assertRaises(XAFSConfigError):
                structure_lib.build_algorithmic_catalytic_motif("Fe", {"surface": facet})

        al = structure_lib.build_alloy_motif("Pt", "Co", x_partner=0.01, n_total=12)
        self.assertAlmostEqual(al.source["x_partner_actual"], 1.0 / 12.0, places=9)
        self.assertIn("composition discretization", al.notes)

        al2 = structure_lib.build_alloy_motif("Pt", "Co", x_partner=0.25, n_total=12)
        self.assertAlmostEqual(al2.source["x_partner_actual"], 0.25, places=9)
        self.assertNotIn("composition discretization", al2.notes)

    def test_sac_axial_and_dac_mm_bond_ftest_pipeline(self):
        """#61 B13-1: Verify DAC M1–M2 F-test rejects pure Fe–N4 (p>0.05), confirms Fe–Co (p<0.01), and recovers axial O coordination on SAC."""
        from types import SimpleNamespace
        from larch.xafs import feffpath

        s02 = 0.803

        def synth(files, degens, noise=1e-3, seed=13):
            k = np.arange(3.0, 12.0, 0.05)
            plist = []
            for f, d in zip(files, degens):
                p = feffpath(str(f), s02=s02, sigma2=0.004, e0=2.0,
                             deltar=0.0)
                p.degen = float(d)
                p._calc_chi()
                plist.append(p)
            chi = artemis.exafs_model_k(plist, k)
            if noise:
                rng = np.random.default_rng(seed)
                chi = chi + rng.normal(0.0, noise, size=chi.shape)
            chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                         mu_norm=np.zeros_like(k), rbkg=1.0)
            ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
            return SimpleNamespace(
                chi_k=chi_k, ft=ft, absorber_symbol="Fe", structure=None,
                merged=None, norm=None, self_absorption=None)

        dac = structure_lib.parse_catalytic_cluster_spec(
            "Fe", "dac:Co@2.50,N4@2.00")
        self.assertEqual(dac.nuclearity, "binuclear")
        self.assertIn("_dynamic_cache", str(dac.cache_dir))
        plan = xafs_fit.select_shell_paths(
            dac, edge="K", rmin=1.0, rmax=2.6, kmin=3.0, kmax=12.0)
        self.assertEqual([s["scatterer"] for s in plan["shells"]],
                         ["N", "Co"])
        self.assertEqual(plan["degens"], [4.0, 1.0])


        res_sac = synth(plan["files"][:1], plan["degens"][:1])
        out_sac = xafs_fit.fit_identified(
            res_sac, absorber_symbol="Fe",
            catalytic_model="dac:Co@2.50,N4@2.00",
            rmin=1.0, rmax=2.6, s02=s02, verbose=False)
        self.assertEqual(out_sac["mode"], "motif")
        mm = out_sac["mm_bond_ftest"]
        self.assertIsNotNone(mm)
        self.assertEqual(mm["partner"], "Co")
        self.assertFalse(mm["significant"],
                         f"Pure SAC spectrum must not detect Fe-Co: {mm}")
        self.assertGreater(mm["p_value"], 0.05)


        res_dac = synth(plan["files"], plan["degens"])
        out_dac = xafs_fit.fit_identified(
            res_dac, absorber_symbol="Fe",
            catalytic_model="dac:Co@2.50,N4@2.00",
            rmin=1.0, rmax=2.6, s02=s02, verbose=False)
        self.assertEqual(out_dac["mode"], "motif")
        co = [p for p in out_dac["fit"].paths if "Co" in p.label]
        self.assertEqual(len(co), 1)
        self.assertGreaterEqual(co[0].r, 2.47)
        self.assertLessEqual(co[0].r, 2.53)
        self.assertGreaterEqual(co[0].degeneracy, 0.7)
        self.assertLessEqual(co[0].degeneracy, 1.3)
        mm_dac = out_dac["mm_bond_ftest"]
        self.assertTrue(mm_dac["significant"],
                        f"True DAC spectrum did not detect Fe-Co: {mm_dac}")
        self.assertLess(mm_dac["p_value"], 0.01)
        self.assertGreaterEqual(mm_dac["delta_r_factor"], 0.0)


        sac = structure_lib.parse_catalytic_cluster_spec(
            "Fe", "sac:N4@2.00,axial=O@2.10,C=none")
        self.assertEqual(sac.nuclearity, "mononuclear")
        self.assertIn("_dynamic_cache", str(sac.cache_dir))
        splan = xafs_fit.select_shell_paths(
            sac, edge="K", rmin=1.0, rmax=2.6, kmin=3.0, kmax=12.0)
        self.assertEqual([s["scatterer"] for s in splan["shells"]],
                         ["N", "O"])
        deg_axial = list(splan["degens"])
        for i, sh in enumerate(splan["shells"]):
            if sh["scatterer"] == "O":
                deg_axial[i] = 1.0
        res_ax = synth(splan["files"], deg_axial)
        out_ax = xafs_fit.fit_identified(
            res_ax, absorber_symbol="Fe",
            catalytic_model="sac:N4@2.00,axial=O@2.10,C=none",
            rmin=1.0, rmax=2.6, shared_sigma2="all", s02=s02,
            verbose=False)
        by_el = {("O" if "O" in p.label else "N"): p
                 for p in out_ax["fit"].paths}
        self.assertLess(abs(by_el["N"].degeneracy - 4.0), 0.5,
                        f"SAC N_N recovery failed: {by_el['N'].degeneracy}")
        self.assertLess(abs(by_el["O"].degeneracy - 1.0), 0.5,
                        f"SAC N_O recovery failed: {by_el['O'].degeneracy}")
        self.assertLess(by_el["N"].n_err, 0.5)
        self.assertLess(by_el["O"].n_err, 0.5)

    def test_hetero_cocupancy_end_to_end_dual_branch_fit(self):
        """#62 B13-2: Refine co-occupied Ti(0.7)/Ru(0.3) via shared ΔR/σ² path_links (7→5 vars), cutting Rf > 5× vs single-element approximation."""
        from larch.xafs import feffpath

        cif_text = """data_test_hetero
_cell_length_a 4.10
_cell_length_b 4.10
_cell_length_c 4.10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'Pm-3m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
Ti1 Ti 0.5 0.5 0.5 0.7
Ru1 Ru 0.5 0.5 0.5 0.3
"""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "hetero.cif"
            cif.write_text(cif_text, encoding="utf-8")
            motif = structure_lib.import_cif(cif, "test_hetero_b13", "Fe")
            motif.cif_path = str(cif)
            motif.sites = structure_lib.expand_crystal(motif, rmax=5.0)
            motif.shell_expect = structure_lib.geometric_shells(motif.sites)
            plan = xafs_fit.select_shell_paths(
                motif, edge="K", rmin=2.8, rmax=4.3,
                kmin=3.0, kmax=12.0, hetero_cocupancy=True)

        self.assertEqual(plan["hetero_shells"][0]["n_geom"], 8)
        branches = {b["element"]: b for b in
                    plan["hetero_shells"][0]["branches"]}
        self.assertAlmostEqual(branches["Ti"]["degen"], 5.6, places=10)
        self.assertAlmostEqual(branches["Ru"]["degen"], 2.4, places=10)
        self.assertEqual(len(plan["path_links"]), 1)
        link = plan["path_links"][0]
        self.assertTrue(link["share_deltar"] and link["share_sigma2"])
        self.assertIsNone(link["degen_ratio"])


        s02, dr_true, s2_true, e0_true = 0.803, -0.02, 0.004, 2.0
        k = np.arange(3.0, 12.0, 0.05)
        plist = []
        for f, d in zip(plan["files"], plan["degens"]):
            p = feffpath(str(f), s02=s02, sigma2=s2_true,
                         e0=e0_true, deltar=dr_true)
            p.degen = float(d)
            p._calc_chi()
            plist.append(p)
        chi = artemis.exafs_model_k(plist, k)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.zeros_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)

        def do_fit(files, labels, degens, links=None):
            return artemis.fit_r_space(
                chi_k, ft, files, rmin=plan["rmin"], rmax=plan["rmax"],
                kmin=3.0, kmax=12.0, kweight=2, s02=s02,
                vary_delta_e0=True, vary_n=True,
                path_degen=degens, path_labels=labels, path_links=links)

        fit = do_fit(plan["files"], plan["labels"], plan["degens"],
                     plan["path_links"])
        self.assertEqual(fit.n_variables, 5,
                         "Shared Delta R/sigma^2 should give 4 shell variables + Delta E0")
        free = do_fit(plan["files"], plan["labels"], plan["degens"])
        self.assertEqual(free.n_variables, 7,
                         "Without path_links, two branches should give 2*3+1=7 variables")

        by_el = {("Ti" if "Ti" in p.label else "Ru"): p
                 for p in fit.paths}
        ti, ru = by_el["Ti"], by_el["Ru"]
        self.assertGreaterEqual(ti.degeneracy, 5.2)
        self.assertLessEqual(ti.degeneracy, 6.0)
        self.assertGreaterEqual(ru.degeneracy, 2.0)
        self.assertLessEqual(ru.degeneracy, 2.8)
        self.assertAlmostEqual(ti.delta_r, ru.delta_r, places=12)
        self.assertAlmostEqual(ti.sigma2, ru.sigma2, places=12)
        self.assertAlmostEqual(ti.delta_r_err, ru.delta_r_err, places=12)
        self.assertAlmostEqual(ti.sigma2_err, ru.sigma2_err, places=12)
        self.assertLess(fit.r_factor, 1e-4,
                        f"Two-branch synthetic spectrum should reproduce almost perfectly: Rf={fit.r_factor}")

        ti_idx = [i for i, s in enumerate(plan["shells"])
                  if s["scatterer"] == "Ti"][0]
        single = do_fit([plan["files"][ti_idx]],
                        [plan["labels"][ti_idx]],
                        [plan["degens"][ti_idx]])
        self.assertGreater(single.r_factor, 5.0 * fit.r_factor,
                           "Single-element approximation should be significantly worse than shared two-branch fit")

    def test_cif_symmetry_expansion_and_no_silent_fallback(self):
        """#19①: Expand full CIF space-group symmetry (fcc Ag 12×2.889 Å) and raise XAFSDataError on malformed or missing CIFs without silent fallback."""
        import catalytic_builder as cb
        from xafs_core import XAFSDataError

        repo = Path(__file__).resolve().parent
        ag_cif = repo / "data" / "cif_raw" / "Ag_COD_9008459.cif"
        self.assertTrue(ag_cif.is_file(), f"Missing test fixture {ag_cif}")

        model = cb.parse_cif_simple(ag_cif)
        self.assertEqual(len(model.atoms), 4,
                         "Conventional fcc cell should contain 4 Ag (1 asymmetric x 4 F-centering)")
        self.assertAlmostEqual(model.a, 4.0862, places=3)
        supercell = model.build_supercell(nx=2, ny=2, nz=2)
        coords = np.array([[x, y, z] for el, x, y, z in supercell])
        center = coords[np.argmin(np.linalg.norm(coords, axis=1))]
        d = np.linalg.norm(coords - center, axis=1)
        d = d[d > 0.1]
        r1 = float(d.min())
        nn = int(np.sum(np.abs(d - r1) < 0.05))
        self.assertEqual(nn, 12, f"fcc first shell should have 12 neighbours; got {nn}@{r1:.3f}")
        self.assertAlmostEqual(r1, model.a / np.sqrt(2.0), places=2)
        self.assertLess(r1, model.a - 0.5,
                        "First shell must be a/sqrt(2) about 2.889, not old simple-cubic a=4.086")

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bad = tmp / "bad.cif"
            bad.write_text(
                "data_bad\n_cell_length_a 4.0\n_cell_length_b 4.0\n"
                "_cell_length_c 4.0\n_cell_angle_alpha 90\n"
                "_cell_angle_beta 90\n_cell_angle_gamma 90\n",
                encoding="utf-8")
            with self.assertRaises(XAFSDataError):
                cb.parse_cif_simple(bad)
            with self.assertRaises(XAFSDataError):
                cb.parse_cif_simple(tmp / "does_not_exist.cif")

    def test_phase_corrected_diagnostics_and_chi2_contour_report(self):
        """#64 B14-2: Verify phase-corrected FT peak vs fitted R (< 0.06 Å), 15×15 χ² contour grid/exports, and HTML report inline rendering."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pc = xafs_plot_special.write_phase_corrected_diagnostics(
                self.lep, self.lep_fit, tmp, stem="lepido")
            self.assertGreaterEqual(pc["r_peak_raw"], 1.4)
            self.assertLessEqual(pc["r_peak_raw"], 1.7)
            self.assertLess(abs(pc["r_peak_corrected"] - pc["r_fit"]), 0.06,
                            f"Phase correction did not return fitted bond length: {pc}")
            self.assertEqual(pc["phase_source"], "feff_pha")
            csv_path, png_path = Path(pc["csv"]), Path(pc["png"])
            self.assertTrue(csv_path.is_file()
                            and csv_path.stat().st_size > 0)
            self.assertTrue(png_path.is_file()
                            and png_path.stat().st_size > 0)
            header = csv_path.read_text(
                encoding="utf-8-sig").splitlines()[0]
            self.assertEqual(
                header, "R_A,mag_raw,real_raw,"
                        "mag_phase_corrected,real_phase_corrected")

            cc = xafs_plot_special.write_chi2_contour_diagnostics(
                self.lep, self.lep_fit, tmp, stem="lepido")
            self.assertIsNotNone(cc, "chi-square contour was not generated")
            self.assertTrue(np.isfinite(cc["min_chi2"]))
            self.assertEqual(cc["chi2_grid"].shape, (15, 15))
            self.assertEqual((cc["x_name"], cc["y_name"]), ("N", "sigma2"))
            for key in ("csv", "png"):
                p = Path(cc[key])
                self.assertTrue(p.is_file() and p.stat().st_size > 0)
            self.assertEqual(len(cc["levels"]), 3)
            self.assertAlmostEqual(cc["levels"][0] - cc["min_chi2"],
                                   2.30, places=6)
            self.assertLessEqual(cc["min_chi2"],
                                 np.nanmin(cc["chi2_grid"]) + 1e-9)

            report_dir = tmp / "report"
            xafs_report.main([
                str(LEPIDO), "--absorber", "Fe", "-o", str(report_dir),
                "--plot", "full", "--phase-correct", "--chi2-contour"])
            html_files = sorted(report_dir.glob("*_report.html"))
            self.assertEqual(len(html_files), 1)
            html_text = html_files[0].read_text(encoding="utf-8")
            self.assertIn("Phase-corrected true distance", html_text)
            self.assertIn("2D chi-square confidence ellipse", html_text)
            self.assertIn("data:image/png;base64,", html_text)

    def test_catalysis_library_motifs_for_co_ni_cu_pt(self):
        """#68 B16-2: Verify Co/Ni/Cu/Pt catalytic motifs build valid feff0001.dat files and real PtCl2 XDI matches ptcl4_square confidently."""
        expected = {
            "Co": [("con4_planar", "N", 1.96, 4, "C", 2.88)],
            "Ni": [("nin4_planar", "N", 1.92, 4, "C", 2.85)],
            "Cu": [("cun4_planar", "N", 1.95, 4, "C", 2.88),
                   ("cu2o_cuprite_cod_1010941", "O", 1.8446, 2,
                    "Cu", 3.0123)],
            "Pt": [("ptcl4_square", "Cl", 2.31, 4, "Cl", 3.45)],
        }
        for el, entries in expected.items():
            lib = {m.id: m for m in structure_lib.load_library(el)}
            edge = get_absorber(el).edge
            for mid, el1, r1, n1, el2, r2 in entries:
                self.assertIn(mid, lib, f"{el} library is missing {mid}")
                motif = lib[mid]
                shells = motif.shell_expect
                self.assertEqual(shells[0]["el"], el1)
                self.assertAlmostEqual(shells[0]["r"], r1, places=3)
                self.assertEqual(shells[0]["n"], n1)
                self.assertEqual(shells[1]["el"], el2)
                self.assertAlmostEqual(shells[1]["r"], r2, places=3)
                cache = structure_lib.ensure_feff(motif, edge=edge)
                self.assertTrue(
                    (cache / "feff0001.dat").is_file(),
                    f"{el}/{mid} did not generate feff0001.dat")

        res = xafs_pipeline.process_sample(
            [PT_CL], absorber="Pt", strict=False, verbose=False)
        out = xafs_fit.run(
            res, identify=True, fit=True, absorber_symbol="Pt",
            verbose=False)
        sid = out["structure"]
        self.assertEqual(sid["status"], "confident")
        self.assertEqual(sid["ranked"][0]["id"], "ptcl4_square")
        self.assertEqual(sid["uncovered_peaks"], [])
        fit = out["fit"]["fit"]
        self.assertEqual(out["fit"]["motif"], "ptcl4_square")
        path = fit.paths[0]
        self.assertTrue(path.label.startswith("Pt-Cl"))
        self.assertGreaterEqual(path.degeneracy, 3.5)
        self.assertLessEqual(path.degeneracy, 4.5)
        self.assertGreaterEqual(path.r, 2.26)
        self.assertLessEqual(path.r, 2.35)
        self.assertLess(fit.r_factor, 0.05)

    def test_nanoparticle_size_and_dispersion_inversion(self):
        """#69 B17-1: Invert Calvin spherical truncation equation for particle size/dispersion (N1=12 bulk limit) and flag low N2 as raft_or_flattened."""
        est = artemis.estimate_nanoparticle_size(
            n1=8.0, r1=2.774, n1_err=0.5, lattice="fcc")
        u = 2.774 / est["diameter_A"]
        residual = 12.0 * (1.0 - 1.5 * u + 0.5 * u ** 3) - 8.0
        self.assertLess(abs(residual), 1e-9,
                        f"Spherical-cutoff equation residual {residual:.3e}")
        self.assertGreaterEqual(est["diameter_nm"], 1.0)
        self.assertLessEqual(est["diameter_nm"], 1.5)
        self.assertGreater(est["diameter_nm_err"], 0.0)
        self.assertGreater(est["dispersion"], 0.3)
        self.assertLessEqual(est["dispersion"], 1.0)
        self.assertEqual(est["shape_hint"], "single_shell_only")

        diameters = [artemis.estimate_nanoparticle_size(
            n1=n, r1=2.774)["diameter_nm"] for n in (6.0, 9.0, 11.0)]
        self.assertLess(diameters[0], diameters[1])
        self.assertLess(diameters[1], diameters[2])
        dispersions = [artemis.estimate_nanoparticle_size(
            n1=n, r1=2.774)["dispersion"] for n in (6.0, 9.0, 11.0)]
        self.assertGreater(dispersions[0], dispersions[1])
        self.assertGreater(dispersions[1], dispersions[2])

        bulk = artemis.estimate_nanoparticle_size(n1=12.0, r1=2.774)
        self.assertEqual(bulk["regime"], "bulk_limit")
        self.assertEqual(bulk["dispersion"], 0.0)
        self.assertEqual(bulk["diameter_nm"], float("inf"))

        raft = artemis.estimate_nanoparticle_size(
            n1=8.0, r1=2.774, n2=1.0)
        self.assertGreater(raft["n2_spherical_expected"], 3.0)
        self.assertEqual(raft["shape_hint"], "raft_or_flattened")
        consistent = artemis.estimate_nanoparticle_size(
            n1=8.0, r1=2.774, n2=raft["n2_spherical_expected"])
        self.assertEqual(consistent["shape_hint"], "spherical_consistent")

        bcc = artemis.estimate_nanoparticle_size(
            n1=6.0, r1=2.48, lattice="bcc")
        self.assertEqual(bcc["n1_bulk"], 8.0)
        self.assertEqual(bcc["regime"], "nanoparticle")
        with self.assertRaises(XAFSConfigError):
            artemis.estimate_nanoparticle_size(8.0, 2.774, lattice="diamond")

    def test_bimetallic_alloy_motif_and_cowley_sro_pipeline(self):
        """#70 B17-2: Verify Cowley SRO α values (0 / 0.6 / −1) and end-to-end PtCo alloy S7 recovery of N, α, and nanoparticle size."""
        random_sro = artemis.compute_cowley_sro(9.0, 3.0, 0.25)
        self.assertAlmostEqual(random_sro["alpha_cowley"], 0.0, places=12)
        self.assertAlmostEqual(random_sro["alloying_extent_pct"], 100.0,
                               places=12)
        self.assertEqual(random_sro["tendency"], "random_solid_solution")

        segregated = artemis.compute_cowley_sro(8.0, 2.0, 0.50)
        self.assertAlmostEqual(segregated["alpha_cowley"], 0.60, places=12)
        self.assertEqual(segregated["tendency"],
                         "homoatomic_clustering_or_segregation")

        ordered = artemis.compute_cowley_sro(6.0, 6.0, 0.25)
        self.assertAlmostEqual(ordered["alpha_cowley"], -1.0, places=12)
        self.assertEqual(ordered["tendency"], "heteroatomic_ordering")

        sro_err = artemis.compute_cowley_sro(
            9.0, 3.0, 0.25, n_aa_err=0.5, n_ab_err=0.3)
        expected_err = float(np.hypot(3.0 * 0.5, 9.0 * 0.3)
                             / (0.25 * 12.0 ** 2))
        self.assertAlmostEqual(sro_err["alpha_err"], expected_err, places=12)

        alloy = structure_lib.parse_catalytic_cluster_spec(
            "Pt", "alloy:Co@2.64,Pt@2.76,x=0.25,n=12")
        self.assertEqual(alloy.nuclearity, "alloy")
        self.assertIn("_dynamic_cache", str(alloy.cache_dir))
        counts = {sh["el"]: sh["n"] for sh in alloy.shell_expect}
        self.assertEqual(counts.get("Co"), 3)
        self.assertEqual(counts.get("Pt"), 9)
        alloy_dict = structure_lib.parse_catalytic_cluster_spec(
            "Pt", {"type": "alloy", "partner": "Co", "r_ab": 2.64,
                   "r_aa": 2.76, "x_partner": 0.25, "n_total": 12})
        self.assertEqual(alloy_dict.id, alloy.id)

        from types import SimpleNamespace
        from larch.xafs import feffpath

        plan = xafs_fit.select_shell_paths(
            alloy, edge="L3", rmin=1.6, rmax=3.2,
            kmin=3.0, kmax=12.0)
        truth = {"Co": 2.0, "Pt": 6.0}
        k = np.arange(3.0, 12.0, 0.05)
        plist = []
        for sh, f in zip(plan["shells"], plan["files"]):
            p = feffpath(str(f), s02=0.8075, sigma2=0.004, e0=2.0,
                         deltar=0.0)
            p.degen = truth[sh["scatterer"]]
            p._calc_chi()
            plist.append(p)
        chi = artemis.exafs_model_k(plist, k)
        rng = np.random.default_rng(11)
        chi = chi + rng.normal(0.0, 1e-3, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        res = SimpleNamespace(
            chi_k=chi_k, ft=ft, absorber_symbol="Pt", structure=None,
            merged=None, norm=None, self_absorption=None)
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Pt",
            catalytic_model="alloy:Co@2.64,Pt@2.76,x=0.25,n=12",
            rmin=1.6, rmax=3.2, shared_sigma2="all", verbose=False)
        self.assertEqual(out["mode"], "motif")
        by_scatterer = {}
        for sh, p in zip(plan["shells"], out["fit"].paths):
            by_scatterer[sh["scatterer"]] = p
        self.assertLess(abs(by_scatterer["Pt"].degeneracy - 6.0), 0.5)
        self.assertLess(abs(by_scatterer["Co"].degeneracy - 2.0), 0.5)
        sro = out["alloy_sro"]
        self.assertIsNotNone(sro)
        self.assertEqual(sro["tendency"], "random_solid_solution")
        self.assertLess(abs(sro["alpha_cowley"]), 0.10)
        np_size = out["nanoparticle_size"]
        self.assertIsNotNone(np_size)
        self.assertGreaterEqual(np_size["diameter_nm"], 1.0)
        self.assertLessEqual(np_size["diameter_nm"], 1.5)

    def test_rayleigh_resolution_and_light_element_z_degeneracy_guard(self):
        """#71 B18-1: Enforce π/(2Δk) Rayleigh resolution gating and flag near-degenerate Fe–N/Fe–O SAC shells with light_element_z_degeneracy."""
        rayleigh = artemis.check_shell_resolution_and_z_degeneracy(
            [{"label": "Fe-O@1.98", "scatterer": "O", "r": 1.98}],
            kmin=3.0, kmax=12.0)
        self.assertAlmostEqual(rayleigh["rayleigh_limit_A"],
                               float(np.pi / 18.0), places=12)
        self.assertTrue(rayleigh["resolvable"])

        close = artemis.check_shell_resolution_and_z_degeneracy(
            [{"label": "Fe-N@1.98", "scatterer": "N", "r": 1.98},
             {"label": "Fe-O@2.06", "scatterer": "O", "r": 2.06}])
        self.assertFalse(close["resolvable"])
        self.assertEqual(len(close["pair_warnings"]), 1)
        warning = close["pair_warnings"][0]
        self.assertEqual(warning["kind"], "light_element_z_degeneracy")
        self.assertEqual(warning["delta_z"], 1)
        self.assertLess(warning["delta_r"], warning["rayleigh_limit_A"])

        far_z = artemis.check_shell_resolution_and_z_degeneracy(
            [{"label": "Fe-N@1.98", "scatterer": "N", "r": 1.98},
             {"label": "Fe-Co@2.50", "scatterer": "Co", "r": 2.50}])
        self.assertTrue(far_z["resolvable"])
        self.assertEqual(far_z["pair_warnings"], [])

        far_r = artemis.check_shell_resolution_and_z_degeneracy(
            [{"label": "Fe-O@1.98", "scatterer": "O", "r": 1.98},
             {"label": "Fe-O@2.25", "scatterer": "O", "r": 2.25}])
        self.assertTrue(far_r["resolvable"])
        self.assertEqual(far_r["pair_warnings"], [])

        from types import SimpleNamespace
        from larch.xafs import feffpath

        motif = structure_lib.parse_catalytic_cluster_spec(
            "Fe", "sac:N4@2.00,axial=O@2.10,C=none")
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmin=1.0, rmax=2.6, kmin=3.0, kmax=12.0)
        k = np.arange(3.0, 12.0, 0.05)
        plist = []
        for sh, f in zip(plan["shells"], plan["files"]):
            p = feffpath(str(f), s02=0.803, sigma2=0.004, e0=2.0,
                         deltar=0.0)
            p.degen = float(sh["degen"])
            p._calc_chi()
            plist.append(p)
        chi = artemis.exafs_model_k(plist, k)
        rng = np.random.default_rng(7)
        chi = chi + rng.normal(0.0, 1e-3, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        res = SimpleNamespace(
            chi_k=chi_k, ft=ft, absorber_symbol="Fe", structure=None,
            merged=None, norm=None, self_absorption=None)
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe",
            catalytic_model="sac:N4@2.00,axial=O@2.10,C=none",
            rmin=1.0, rmax=2.6, verbose=False)
        self.assertFalse(out["resolution_check"]["resolvable"])
        self.assertTrue(out["flags"]["sub_rayleigh_z_degeneracy"])
        self.assertIn("Rayleigh", out["warning"])

    def test_occupancy_scale_failure_hard_fail(self):
        """#77 P0a: Hard-fail when occupancy expansion fails instead of assuming full occupancy."""
        import dataclasses
        from unittest.mock import patch

        lep = [m for m in structure_lib.load_library("Fe")
               if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(lep, edge="K")
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "fake.cif"
            cif.write_text("data_fake\n", encoding="utf-8")
            motif = dataclasses.replace(
                lep, id="_p0a_occ_fail", cif_path=str(cif))
            with patch.object(structure_lib, "ensure_feff",
                              return_value=cache), \
                 patch.object(artemis, "cif_shell_occupancy_scale",
                              side_effect=XAFSError("FIT", "boom")):
                with self.assertRaises(structure_model.CNError) as ctx:
                    xafs_fit._ss_rows(motif, edge="K")
        self.assertEqual(ctx.exception.code, "occupancy_scale_failed")
        self.assertIn("occupancy_scale_failed", str(ctx.exception))

    def test_cn_disclosure_explicit_no_cif(self):
        """CN disclosure check: treat cif=None as explicit declaration without reporting a missing CIF."""
        issues = cn_disclosure.check_fit_payload(self._disclosure_payload())
        self.assertFalse(any("CIF status" in x for x in issues))

    def test_motif_provenance_schema(self):
        """#79 P0b: Verify all motifs load with complete provenance fields and valid status values."""
        allowed_status = set(motif_provenance.PROVENANCE_STATUSES)
        allowed_levels = set(motif_provenance.MODEL_LEVELS)
        allowed_occ = set(motif_provenance.OCCUPANCY_SOURCES)

        report_path = ROOT / "_structure_lib" / "provenance_report.json"
        self.assertTrue(report_path.exists(), "Missing provenance_report.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        entries = {(e["element"], e["id"]): e
                   for e in report["entries"]}

        total = 0
        for element_dir in sorted((ROOT / "_structure_lib").iterdir()):
            if not element_dir.is_dir() or element_dir.name.startswith("_"):
                continue
            for motif in structure_lib.load_library(element_dir.name):
                total += 1
                self.assertIn(motif.provenance_status, allowed_status,
                              motif.id)
                self.assertIn(motif.model_level, allowed_levels, motif.id)
                self.assertIn(motif.occupancy_source, allowed_occ, motif.id)
                if motif.kind == "crystal":
                    self.assertTrue(motif.absorber_site, motif.id)
                key = (element_dir.name, motif.id)
                self.assertIn(key, entries, motif.id)
                self.assertEqual(entries[key]["provenance_status"],
                                 motif.provenance_status)
                self.assertEqual(entries[key]["model_level"],
                                 motif.model_level)

        self.assertEqual(total, report["summary"]["motifs"])
        self.assertEqual(total, 43)
        self.assertEqual(report["summary"]["unclassified"], 0)

    def test_generated_cif_not_formal_source(self):
        """#80 P0b: Prevent on-the-fly generated CIFs from qualifying as formal provenance sources."""
        fe = next(m for m in structure_lib.load_library("Fe")
                  if m.id == "fe_bcc")
        self.assertEqual(fe.provenance_status, "generated_only")
        self.assertIsNone(fe.source_cif_sha256)
        self.assertIsNone(fe.cif_path)

        generated = structure_lib._cif_path(fe)
        self.assertTrue(generated.exists())
        self.assertTrue(motif_provenance.is_generated_cif(generated))

        model = structure_model.model_from_motif(fe)
        self.assertEqual(model.provenance_status, "generated_only")
        self.assertIsNone(model.source_cif)
        self.assertIsNone(model.source_cif_sha256)
        gate = structure_model.validate_formal(model)
        self.assertFalse(gate["ok"])
        self.assertIn(gate["code"], ("unverified_source", "no_cif"))

        lep = next(m for m in structure_lib.load_library("Fe")
                   if m.id == "lepidocrocite")
        self.assertIn(lep.provenance_status,
                      ("source_ref_only", "generated_only"))
        self.assertIsNone(lep.source_cif_sha256)
        self.assertEqual(lep.source_ref, "COD:9002763")
        lep_model = structure_model.model_from_motif(lep)
        self.assertIsNone(lep_model.source_cif)
        self.assertFalse(structure_model.validate_formal(lep_model)["ok"])


        fake = structure_model.StructureModel(
            model_id="fake_generated",
            absorber="Fe",
            absorber_site="Fe1@(0,0,0)",
            model_level="crystal_cif",
            source_type="user_cif",
            source_cif=str(generated),
            source_cif_sha256=structure_model.sha256_file(generated),
            provenance_status="verified_source_cif",
        )
        gate = structure_model.validate_formal(fake)
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["code"], "generated_cif_not_formal")




        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "laundered_fe_bcc.cif"
            copied.write_bytes(generated.read_bytes())
            self.assertTrue(
                motif_provenance.is_generated_cif(copied),
                "Generated CIF copied outside should be identified by persistent marker")
            fake_copy = structure_model.StructureModel(
                model_id="fake_generated_copy",
                absorber="Fe",
                absorber_site="Fe1@(0,0,0)",
                model_level="crystal_cif",
                source_type="user_cif",
                source_cif=str(copied),
                source_cif_sha256=structure_model.sha256_file(copied),
                provenance_status="verified_source_cif",
            )
            gate_copy = structure_model.validate_formal(fake_copy)
            self.assertFalse(gate_copy["ok"])
            self.assertEqual(gate_copy["code"], "generated_cif_not_formal")

    def test_user_cif_is_verified_source(self):
        """#81 P0b: Allow user-supplied real CIF with sha256 and absorber site to qualify as a formal source."""
        source = ROOT / "lepidocrocite.cif"
        self.assertTrue(source.exists())
        with tempfile.TemporaryDirectory() as tmp:
            user_cif = Path(tmp) / "user_lepidocrocite.cif"
            user_cif.write_bytes(source.read_bytes())
            motif = structure_lib.Motif(
                id="user_lep",
                absorber="Fe",
                kind="crystal",
                nuclearity="crystal",
                source={"type": "user_cif", "ref": "user:test"},
                cell={"a": 3.072, "b": 12.516, "c": 3.873,
                      "alpha": 90, "beta": 90, "gamma": 90},
                spacegroup="C m c m",
                asym_sites=[], absorber_fract=[0.5, 0.1778, 0.25],
                cif_path=str(user_cif),
                edits=[{"op": "complete_site", "site": "O1",
                        "reason": "Incomplete literature table; geometry completed"}],
            )
            fields = motif_provenance.classify_motif(motif)
            self.assertEqual(fields["provenance_status"],
                             "verified_source_cif")
            self.assertEqual(fields["model_level"], "crystal_edited")
            self.assertEqual(fields["source_cif_sha256"],
                             structure_model.sha256_file(user_cif))
            self.assertFalse(fields["_has_generated_cif"])

            model = structure_model.model_from_motif(motif)
            self.assertEqual(model.provenance_status, "verified_source_cif")
            self.assertEqual(model.model_level, "crystal_edited")
            self.assertEqual(model.source_cif, str(user_cif))
            self.assertTrue(model.absorber_site)
            gate = structure_model.validate_formal(model)
            self.assertTrue(gate["ok"], gate)

    def test_angular_dedup_distinguishes_planar_tetrahedral(self):
        """#19⑤: Use rotation-invariant angular fingerprints to distinguish planar vs tetrahedral MN4 with identical radial shells."""
        r = 1.96
        planar = [(r, 0, 0, "N"), (-r, 0, 0, "N"),
                  (0, r, 0, "N"), (0, -r, 0, "N")]
        t = r / np.sqrt(3.0)
        tetra = [(t, t, t, "N"), (t, -t, -t, "N"),
                 (-t, t, -t, "N"), (-t, -t, t, "N")]
        sh_p = structure_lib.geometric_shells(planar)
        sh_t = structure_lib.geometric_shells(tetra)
        self.assertEqual(sh_p[0]["el"], "N")
        self.assertEqual(sh_p[0]["n"], 4)
        self.assertAlmostEqual(sh_p[0]["r"], r, places=3)
        self.assertEqual(sh_t[0]["n"], 4)
        self.assertAlmostEqual(sh_t[0]["r"], r, places=3)
        mp = structure_lib.Motif(id="planar_probe", absorber="Fe",
                                 kind="cluster", nuclearity="m1",
                                 sites=planar, shell_expect=sh_p)
        mt = structure_lib.Motif(id="tetra_probe", absorber="Fe",
                                 kind="cluster", nuclearity="m1",
                                 sites=tetra, shell_expect=sh_t)
        self.assertFalse(
            structure_lib._same_fingerprint(mp, mt),
            "Planar/tetrahedral MN4 have same radial but different angular fingerprints; not duplicates")
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        rot = [(x * c - y * s, x * s + y * c, z, el)
               for (x, y, z, el) in planar]
        mr = structure_lib.Motif(
            id="planar_rot", absorber="Fe", kind="cluster", nuclearity="m1",
            sites=rot, shell_expect=structure_lib.geometric_shells(rot))
        self.assertTrue(
            structure_lib._same_fingerprint(mp, mr),
            "Rotated identical geometry should keep angular fingerprint and remain duplicate")

    def test_feff_cache_completion_manifest(self):
        """#19⑤: Treat partial FEFF caches, missing manifests, or mismatched input hashes as incomplete."""
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "lib_probe_key"
            cache.mkdir()
            manifest = cache / "_feff_complete.json"
            inp_hash = hashlib.sha256(b"probe-input").hexdigest()
            (cache / "feff0001.dat").write_text("x", encoding="utf-8")
            self.assertFalse(structure_lib._feff_cache_complete(
                cache, manifest, inp_hash))
            structure_lib._write_feff_manifest(
                cache, manifest, inp_hash, "K", 6.0)
            self.assertTrue(manifest.is_file())
            self.assertFalse((cache / "_feff_complete.json.tmp").exists())
            self.assertTrue(structure_lib._feff_cache_complete(
                cache, manifest, inp_hash))
            self.assertFalse(structure_lib._feff_cache_complete(
                cache, manifest, "deadbeef"))
            (cache / "feff0001.dat").unlink()
            self.assertFalse(structure_lib._feff_cache_complete(
                cache, manifest, inp_hash))

    def test_feff_cache_key_covers_rmax_edge_version(self):
        """#19⑤: Include rmax, absorption edge, and engine version in FEFF cache keys."""
        sites = [(2.0, 0, 0, "O"), (0, 2.0, 0, "O"),
                 (-2.0, 0, 0, "O"), (0, -2.0, 0, "O")]
        inp6 = artemis.build_feff_input(sites, absorber="Fe",
                                        rmax=6.0, edge="K")
        inp5 = artemis.build_feff_input(sites, absorber="Fe",
                                        rmax=5.0, edge="K")
        inp_l3 = artemis.build_feff_input(sites, absorber="Fe",
                                          rmax=6.0, edge="L3")
        k6 = structure_lib._feff_cache_key(inp6, "K")
        k5 = structure_lib._feff_cache_key(inp5, "K")
        k_l3 = structure_lib._feff_cache_key(inp_l3, "L3")
        self.assertNotEqual(k6, k5, "Changing rmax must change cache key")
        self.assertNotEqual(k6, k_l3, "Changing absorption edge must change cache key")
        orig = structure_lib._FEFF_CACHE_VERSION
        try:
            structure_lib._FEFF_CACHE_VERSION = orig + "-bump"
            self.assertNotEqual(
                k6, structure_lib._feff_cache_key(inp6, "K"),
                "Changing engine/card version must change cache key")
        finally:
            structure_lib._FEFF_CACHE_VERSION = orig

    def test_b20_motifs_not_degraded(self):
        """#82 P0b: Preserve B17-B20 motifs and fingerprints without upgrading constructed entries."""
        expected = {
            "Fe": {"fen4_planar", "fe2_mu_oxo", "fe2n6_dual"},
            "Co": {"co3o4_mixed", "co3o4_oct",
                   "co3o4_spinel_cod_9005888", "con4_planar"},
            "Ni": {"nin4_planar", "nioh2_theophrastite_cod_1548811"},
            "Cu": {"cun4_planar", "cuo_tenorite_cod_1011148"},
            "Pt": {"ptcl4_square", "pto2_beta"},
        }
        libraries = {}
        for element, ids in expected.items():
            lib = {m.id: m for m in structure_lib.load_library(element)}
            libraries[element] = lib
            for motif_id in ids:
                self.assertIn(motif_id, lib, f"{element}/{motif_id}")

        co_oct = libraries["Co"]["co3o4_oct"]
        co_tet = libraries["Co"]["co3o4_spinel_cod_9005888"]
        con4 = libraries["Co"]["con4_planar"]
        self.assertEqual(co_oct.shell_expect[0],
                         {"el": "O", "r": 1.9217, "n": 6, "n_occ": 6.0})
        self.assertEqual(co_tet.shell_expect[0],
                         {"el": "O", "r": 1.9353, "n": 4, "n_occ": 4.0})
        self.assertEqual(con4.shell_expect[0],
                         {"el": "N", "r": 1.96, "n": 4})

        for motif_id in ("co3o4_mixed", "con4_planar"):
            motif = libraries["Co"][motif_id]
            self.assertEqual(motif.provenance_status, "constructed")
            self.assertEqual(motif.model_level, "cluster")
            model = structure_model.model_from_motif(motif)
            self.assertEqual(model.provenance_status, "constructed")
            self.assertFalse(structure_model.validate_formal(model)["ok"])



        with tempfile.TemporaryDirectory() as tmp:
            original_root = structure_lib.LIB_ROOT
            try:
                structure_lib.LIB_ROOT = Path(tmp)
                motif = structure_lib.Motif(
                    id="persist_check", absorber="Fe", kind="cluster",
                    nuclearity="m1", source={"type": "constructed"},
                    sites=[[2.0, 0.0, 0.0, "N"]])
                saved_path = structure_lib.register(motif)
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
            finally:
                structure_lib.LIB_ROOT = original_root
        self.assertEqual(saved["provenance_status"], "constructed")
        self.assertEqual(saved["model_level"], "cluster")
        self.assertIn("edits", saved)

    def test_motif_coverage_audit(self):
        """#83 P1a: Verify motif coverage audit spans all 17/17 elements with no unclassified entries."""
        coverage = json.loads((ROOT / "_structure_lib" /
                               "motif_coverage.json")
                              .read_text(encoding="utf-8"))
        report = json.loads((ROOT / "_structure_lib" /
                             "provenance_report.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual(coverage["schema_version"], 1)
        self.assertEqual(set(coverage["absorber_elements"]),
                         set(phase_pack.ABSORBER_ELEMENTS))
        self.assertEqual(len(coverage["absorber_elements"]), 17)
        self.assertEqual(coverage["summary"]["elements_total"], 17)
        self.assertEqual(coverage["summary"]["elements_covered"], 17)
        self.assertEqual(coverage["summary"]["elements_missing"], 0)
        self.assertEqual(coverage["summary"]["motifs"], 43)
        self.assertEqual(set(coverage["missing_elements"]), set())
        self.assertEqual(set(coverage["covered_elements"]) |
                         set(coverage["missing_elements"]),
                         set(coverage["absorber_elements"]))
        self.assertFalse(set(coverage["covered_elements"]) &
                         set(coverage["missing_elements"]))
        self.assertEqual(sum(row["motifs"]
                             for row in coverage["elements"].values()), 43)
        self.assertEqual(coverage["summary"]["formal_cn_ready_elements"], [])
        self.assertEqual(report["summary"]["unclassified"], 0)
        self.assertEqual(report["summary"]["by_status"].get(
            "verified_source_cif", 0), 0)
        self.assertEqual(report["summary"]["motifs"], 43)

    def test_phase_pack_import_and_index(self):
        """#84 P1a: Validate and index all 44 phase-pack sources (5 metal seeds + 39 crawl targets)."""
        from tools import cif_crawler

        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        manifest = phase_pack.load_manifest(pack_root)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["pack_id"], "formal-cn-phase-pack")
        self.assertEqual(len(manifest["entries"]), 44)

        seeds = {
            "1100108": ("Fe", ["Fe1"]),
            "9008492": ("Co", ["Co"]),
            "1534892": ("Ni", ["Ni1"]),
            "4105040": ("Cu", ["Cu"]),
            "1011103": ("Pt", ["Pt1"]),
        }
        crawled = {
            "1011240": ("Fe", ["Fe1"]),
            "1010369": ("Fe", ["Fe1", "Fe2", "Fe3"]),
            "1533087": ("Co", ["Co1"]),
            "9005888": ("Co", ["Co1", "Co2"]),
            "1010093": ("Ni", ["Ni1"]),
            "1548811": ("Ni", ["Ni1"]),
            "1011148": ("Cu", ["Cu1"]),
            "1010941": ("Cu", ["Cu1"]),
            "1562989": ("Ce", ["Ce"]),
            "9008589": ("Mn", ["Mn1", "Mn2", "Mn3", "Mn4"]),
            "9008513": ("Ru", ["Ru"]),
            "9008482": ("Rh", ["Rh"]),
            "9008478": ("Pd", ["Pd"]),
            "9008459": ("Ag", ["Ag"]),
            "9008470": ("Ir", ["Ir"]),
            "9010987": ("Ce", ["Ce"]),
            "1527120": ("U", ["U1"]),
            "9008531": ("Cr", ["Cr"]),
            "9008522": ("Zn", ["Zn"]),
            "9008543": ("Mo", ["Mo"]),
            "9008463": ("Au", ["Au"]),
        }
        by_id = {}
        for entry in manifest["entries"]:
            result = phase_pack.validate_entry(pack_root, entry)
            self.assertTrue(result["ok"], (entry["id"], result))
            self.assertEqual(entry["source"], "COD")
            self.assertTrue(entry["experimental"])
            self.assertEqual(entry["model_level"], "crystal_cif")
            self.assertEqual(len(entry["absorber_elements"]), 1)
            by_id[entry["id"]] = entry
        for entry_id, (element, sites) in {**seeds, **crawled}.items():
            self.assertIn(entry_id, by_id)
            entry = by_id[entry_id]
            self.assertEqual(entry["absorber_elements"], [element])
            self.assertEqual(entry["absorber_sites"], sites)


        p5c_ids = {t["cod_id"] for t in cif_crawler.VERIFIED_TARGETS.values()
                   if t["tier"] == "P5C"}
        self.assertEqual(len(p5c_ids), 18)
        self.assertTrue(p5c_ids <= set(by_id), p5c_ids - set(by_id))

        index = json.loads((ROOT / "_structure_lib" /
                            "phase_index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["schema_version"], 1)
        self.assertEqual(index["pack_id"], manifest["pack_id"])
        self.assertEqual(len(index["entries"]), 44)
        self.assertEqual(set(index["summary"]["elements_covered"]), {
            "Fe", "Co", "Ni", "Cu", "Pt", "Cr", "Mn", "Zn", "Mo",
            "Ru", "Rh", "Pd", "Ag", "Ir", "Au", "Ce", "U"})
        indexed = {(e["source"], e["id"]): e for e in index["entries"]}
        for entry in manifest["entries"]:
            row = indexed[(entry["source"], entry["id"])]
            self.assertEqual(row["cif_sha256"], entry["cif_sha256"])
            self.assertEqual(row["pack_path"], entry["cif_path"])
            self.assertTrue((ROOT / row["cif_path"]).is_file())

        coverage = json.loads((ROOT / "_structure_lib" /
                               "phase_coverage.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(len(coverage["absorber_elements"]), 17)
        self.assertEqual(coverage["summary"]["elements_with_motif"], 17)
        self.assertEqual(coverage["summary"]["elements_without_motif"], 0)
        self.assertEqual(coverage["summary"]["without_motif_elements"], [])
        self.assertEqual(set(coverage["summary"]["verified_elements"]), {
            "Fe", "Co", "Ni", "Cu", "Pt", "Cr", "Mn", "Zn", "Mo",
            "Ru", "Rh", "Pd", "Ag", "Ir", "Au", "Ce", "U"})
        for element in {v[0] for v in {**seeds, **crawled}.values()}:
            row = coverage["elements"][element]
            self.assertTrue(row["formal_cn_ready"], element)
            self.assertEqual(row["coverage_status"], "verified")
            self.assertGreaterEqual(row["verified_cif"], 1)


        with tempfile.TemporaryDirectory() as tmp:
            tmp_pack = Path(tmp) / "pack"
            src = pack_root / by_id["1011240"]["cif_path"]
            first = phase_pack.import_cif(
                src, tmp_pack, source="user", id="seed_fe",
                tags=["metal"], meta={})
            manifest_1 = (tmp_pack / "manifest.json").read_text(
                encoding="utf-8")
            second = phase_pack.import_cif(
                src, tmp_pack, source="user", id="seed_fe",
                tags=["metal"], meta={})
            manifest_2 = (tmp_pack / "manifest.json").read_text(
                encoding="utf-8")
            self.assertEqual(first["cif_sha256"], second["cif_sha256"])
            self.assertEqual(manifest_1, manifest_2)
            target_dir = tmp_pack / "user" / "seed_fe"
            self.assertEqual(len(list(target_dir.glob("*.cif"))), 1)
            self.assertEqual(len(list(target_dir.glob("*.meta.json"))), 1)
            tmp_index = phase_pack.build_index(tmp_pack)
            self.assertEqual(tmp_index["summary"]["entries"], 1)
            tmp_cov = phase_pack.build_coverage(tmp_pack, index=tmp_index)
            self.assertTrue(tmp_cov["elements"]["Fe"]["formal_cn_ready"])

    def test_phase_pack_sha256_mismatch_rejected(self):
        """#85 P1a: Reject sha256 mismatches and handle duplicate-ID conflicts with explicit overwrite rules."""
        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        manifest = phase_pack.load_manifest(pack_root)
        fe = next(e for e in manifest["entries"]
                  if e["absorber_elements"] == ["Fe"])
        source = pack_root / fe["cif_path"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "COD-1100108.cif"
            src.write_bytes(source.read_bytes())
            meta_path = src.with_suffix(".meta.json")
            meta_path.write_text(json.dumps({
                "source": "COD", "id": "1100108",
                "cif_sha256": "0" * 64,
            }), encoding="utf-8")
            with self.assertRaises(phase_pack.PhasePackError) as ctx:
                phase_pack.import_cif(src, tmp / "pack")
            self.assertEqual(ctx.exception.code, "sha256_mismatch")
            meta_path.unlink()

            first = phase_pack.import_cif(
                src, tmp / "pack", source="user", id="conflict")
            old_cif = tmp / "pack" / first["cif_path"]
            self.assertTrue(old_cif.is_file())

            changed = tmp / "changed.cif"
            changed.write_bytes(source.read_bytes() + b"\n# changed\n")
            with self.assertRaises(phase_pack.PhasePackError) as ctx:
                phase_pack.import_cif(
                    changed, tmp / "pack", source="user", id="conflict")
            self.assertEqual(ctx.exception.code, "id_sha_conflict")

            replaced = phase_pack.import_cif(
                changed, tmp / "pack", source="user", id="conflict",
                replace=True)
            self.assertNotEqual(replaced["cif_sha256"],
                                first["cif_sha256"])
            rebuilt = phase_pack.load_manifest(tmp / "pack")
            self.assertEqual(len(rebuilt["entries"]), 1)
            self.assertEqual(rebuilt["entries"][0]["cif_sha256"],
                             replaced["cif_sha256"])
            self.assertFalse(old_cif.exists())

            tampered = dict(rebuilt["entries"][0])
            tampered["cif_sha256"] = "f" * 64
            result = phase_pack.validate_entry(tmp / "pack", tampered)
            self.assertFalse(result["ok"])
            self.assertEqual(result["code"], "sha256_mismatch")

    def test_uncovered_element_no_formal_cn(self):
        """#86 P1a: Block generated_only motifs from formal CN while confirming phase-pack covers 17/17 elements."""
        coverage = json.loads((ROOT / "_structure_lib" /
                               "phase_coverage.json")
                              .read_text(encoding="utf-8"))
        index = json.loads((ROOT / "_structure_lib" /
                            "phase_index.json").read_text(encoding="utf-8"))

        self.assertEqual(coverage["summary"]["elements_verified"], 17)
        self.assertEqual(coverage["summary"]["elements_not_covered"], 0)
        self.assertEqual(coverage["summary"]["not_covered_elements"], [])
        self.assertEqual(coverage["summary"]["elements_motif_only"], 0)
        for element in phase_pack.ABSORBER_ELEMENTS:
            self.assertTrue(
                coverage["elements"][element]["formal_cn_ready"], element)
            self.assertEqual(
                coverage["elements"][element]["coverage_status"], "verified")
            self.assertGreaterEqual(
                len(phase_pack.verified_entries(index, element)), 1, element)

        zn = next(m for m in structure_lib.load_library("Zn")
                  if m.id == "zn_hcp")
        self.assertEqual(zn.provenance_status, "generated_only")
        model = structure_model.model_from_motif(zn)
        gate = structure_model.validate_formal(model)
        self.assertFalse(gate["ok"])
        row = cn_table.refusal_row(
            "no_cif", gate["reason"], phase_id=model.model_id,
            source_type=model.source_type)
        self.assertEqual(row["gate_status"], "no_cif")
        self.assertEqual(row["n_fit"], "")
        self.assertEqual(row["cn_label"], "none")
        self.assertIn("refused", row["flags"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cn_table.csv"
            cn_table.write_cn_table(out, [row])
            back = cn_table.read_cn_table(out)
        self.assertEqual(len(back), 1)
        self.assertEqual(back[0]["gate_status"], "no_cif")
        self.assertEqual(back[0]["n_fit"], "")

    def test_phase_spec_parser_no_eval(self):
        """#87 P1b: Parse --phase SPEC strictly via string splitting without eval/exec."""

        spec = phase_resolver.parse_phase_spec(
            "name=fcc Fe;formula=Fe;spacegroup=Im-3m;"
            "cell=a=2.868,b=2.868,c=2.868,alpha=90,beta=90,gamma=90;"
            "source=COD;id=1100108")
        self.assertEqual(spec["name"], "fcc Fe")
        self.assertEqual(spec["formula"], "Fe")
        self.assertEqual(spec["spacegroup"], "Im-3m")
        self.assertEqual(spec["cell"]["a"], 2.868)
        self.assertEqual(spec["cell"]["gamma"], 90.0)
        self.assertEqual(spec["source"], "COD")
        self.assertEqual(spec["id"], "1100108")





        bad_key_or_format = [
            "evil=1",
            "novalue",
            "cell=1,2,3",
            "cell=1,2,3,4,5,6,7",
            "cell=a=1,b=2,c=3,d=4,e=5",
        ]
        for b in bad_key_or_format:
            with self.assertRaises(phase_resolver.PhaseResolutionError):
                phase_resolver.parse_phase_spec(b)


        harmless = [
            "name=__import__('os')",
            "formula=eval('1+1')",
            "spacegroup=open('/etc/passwd')",
        ]
        for h in harmless:
            spec = phase_resolver.parse_phase_spec(h)

    def test_phase_cif_user_source(self):
        """#88 P1b: Accept --phase-cif user CIF as a formal structural source."""
        cif = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
            / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"
        self.assertTrue(cif.is_file())


        res = phase_resolver.resolve_phase("Fe", phase_cif=[str(cif)])
        self.assertEqual(res.status, "resolved")
        self.assertIsNotNone(res.selected)
        self.assertEqual(res.selected.source, "user")
        self.assertTrue(res.selected.cif_path.endswith(".cif"))
        self.assertEqual(res.selected.cif_sha256,
                         "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe")
        self.assertIsNotNone(res.structure_model)
        self.assertEqual(res.structure_model.provenance_status,
                         "verified_source_cif")
        self.assertEqual(res.structure_model.source_type, "user_cif")
        self.assertTrue(res.structure_model.source_ref.startswith("user:"))

        from structure_model import validate_formal
        v = validate_formal(res.structure_model)
        self.assertTrue(v["ok"], v)

    def test_phase_id_cache_hit(self):
        """#89 P1b: Verify exact --phase-id lookup hits the local cache idempotently."""
        cache_root = ROOT / "_structure_lib" / "_phase_cache"

        import shutil
        fe_cache = cache_root / "COD" / "1100108"
        if fe_cache.exists():
            shutil.rmtree(fe_cache)

        res = phase_resolver.resolve_phase("Fe", phase_id="COD:1100108",
                                           absorber_site="Fe1")
        self.assertEqual(res.status, "resolved")
        self.assertIsNotNone(res.selected)
        self.assertEqual(res.selected.source, "COD")
        self.assertEqual(res.selected.id, "1100108")
        self.assertIsNotNone(res.structure_model)
        self.assertEqual(res.structure_model.provenance_status,
                         "verified_source_cif")


        meta_files = list(fe_cache.glob("*.meta.json")) if fe_cache.exists() else []
        self.assertGreaterEqual(len(meta_files), 1)


        res2 = phase_resolver.resolve_phase("Fe", phase_id="COD:1100108",
                                            absorber_site="Fe1")
        self.assertEqual(res2.status, "resolved")
        self.assertEqual(res2.selected.cif_sha256,
                         res.selected.cif_sha256)
        self.assertEqual(len(list(fe_cache.glob("*.cif"))), 1)


        shutil.rmtree(fe_cache)

    def test_phase_id_cache_miss_offline(self):
        """#90 P1b: Return offline_miss when --phase-id misses offline without falling back to a motif."""
        cache_root = ROOT / "_structure_lib" / "_phase_cache"
        import shutil

        weird_cache = cache_root / "COD" / "99999999"
        if weird_cache.exists():
            shutil.rmtree(weird_cache)

        res = phase_resolver.resolve_phase("Fe", phase_id="COD:99999999",
                                           offline=True)
        self.assertEqual(res.status, "offline_miss")
        self.assertIsNone(res.selected)
        self.assertIsNone(res.structure_model)
        self.assertIn("offline", res.reason)
        if weird_cache.exists():
            shutil.rmtree(weird_cache)

    def test_phase_name_ambiguous(self):
        """#91 P1b: Return ambiguous for multiple phase-name candidates without auto-selecting Top-1."""



        import shutil
        tmp = Path(tempfile.mkdtemp())
        try:
            tmp_pack = tmp / "pack"
            tmp_pack.mkdir()

            src = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
                / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"
            sha = phase_pack.sha256_file(src)
            d1 = tmp_pack / "COD" / "1100108"
            d1.mkdir(parents=True)
            shutil.copy2(src, d1 / f"{sha}.cif")
            meta1 = {"source": "COD", "id": "1100108", "formula": "Fe",
                     "spacegroup": "Im-3m", "cell": {"a": 2.868, "b": 2.868,
                     "c": 2.868, "alpha": 90, "beta": 90, "gamma": 90},
                     "absorber_sites": ["Fe1"], "absorber_elements": ["Fe"],
                     "cif_path": f"{sha}.cif", "cif_sha256": sha,
                     "experimental": True, "model_level": "crystal_cif"}
            (d1 / f"{sha}.meta.json").write_text(
                json.dumps(meta1, ensure_ascii=False, indent=2), encoding="utf-8")

            d2 = tmp_pack / "COD" / "1100109"
            d2.mkdir(parents=True)
            shutil.copy2(src, d2 / f"{sha}.cif")
            meta2 = dict(meta1, id="1100109")
            (d2 / f"{sha}.meta.json").write_text(
                json.dumps(meta2, ensure_ascii=False, indent=2), encoding="utf-8")
            phase_pack.rebuild_manifest(tmp_pack)

            res = phase_resolver.resolve_phase(
                "Fe", phase_index_path=str(tmp_pack / "manifest.json"),
                phase_pack_path=str(tmp_pack))
            self.assertEqual(res.status, "ambiguous")
            self.assertEqual(len(res.candidates), 2)
            self.assertIsNone(res.selected)
            self.assertIsNone(res.structure_model)
            self.assertIn("no automatic Top-1", res.reason)
        finally:
            shutil.rmtree(tmp)

    def test_phase_index_schema(self):
        """#92 P1b: Verify phase_index.json schema and required fields."""
        index = json.loads((ROOT / "_structure_lib" /
                            "phase_index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["schema_version"], 1)
        self.assertIn("pack_id", index)
        self.assertIn("pack_root", index)
        self.assertIn("manifest_sha256", index)
        self.assertIn("summary", index)
        self.assertEqual(index["summary"]["entries"], 44)
        self.assertEqual(index["summary"]["verified_cif"], 44)
        self.assertEqual(set(index["summary"]["elements_covered"]), {
            "Fe", "Co", "Ni", "Cu", "Pt", "Cr", "Mn", "Zn", "Mo",
            "Ru", "Rh", "Pd", "Ag", "Ir", "Au", "Ce", "U"})
        for row in index["entries"]:
            for key in ("source", "id", "formula", "spacegroup", "cell",
                        "absorber_sites", "absorber_elements", "cif_path",
                        "cif_sha256", "experimental", "model_level"):
                self.assertIn(key, row, row.get("id"))
            self.assertTrue(row["experimental"])
            self.assertIn(row["model_level"], ("crystal_cif", "crystal_edited"))

            cif = ROOT / row["cif_path"]
            self.assertTrue(cif.is_file(), row["cif_path"])

            actual = phase_pack.sha256_file(cif)
            self.assertEqual(actual, row["cif_sha256"])

    def test_cif_gate_parse_failed(self):
        """#94 P2a: Return parse_failed for CIFs missing the _atom_site_* loop."""
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.cif"
            bad.write_text(
                "data_test\n_cell_length_a 1.0\n_cell_length_b 1.0\n",
                encoding="utf-8")
            r = cif_gate.gate_cif(bad, "Fe")
            self.assertFalse(r.ok)
            self.assertEqual(r.code, "parse_failed")
            self.assertIn("_atom_site", r.reason)

    def test_cif_gate_absorber_missing(self):
        """#95 P2a: Return absorber_missing when the CIF lacks the absorber element."""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "oxygen.cif"
            cif.write_text("""data_test
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 3.0 _cell_length_b 3.0 _cell_length_c 3.0
_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90
loop_
_atom_site_label _atom_site_type_symbol _atom_site_fract_x _atom_site_fract_y _atom_site_fract_z _atom_site_occupancy
O1 O 0 0 0 1
""", encoding="utf-8")
            r = cif_gate.gate_cif(cif, "Fe")
            self.assertFalse(r.ok)
            self.assertEqual(r.code, "absorber_missing")

    def test_cif_gate_absorber_site_ambiguous(self):
        """#96 P2a: Return absorber_site_ambiguous when a multi-element CIF has multiple unspecified absorber sites."""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "two_fe.cif"
            cif.write_text("""data_test
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 4.0 _cell_length_b 4.0 _cell_length_c 4.0
_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90
loop_
_atom_site_label _atom_site_type_symbol _atom_site_fract_x _atom_site_fract_y _atom_site_fract_z _atom_site_occupancy
Fe1 Fe 0 0 0 1
Fe2 Fe 0.5 0.5 0.5 1
O1 O 0.25 0.25 0.25 1
""", encoding="utf-8")
            r = cif_gate.gate_cif(cif, "Fe")
            self.assertFalse(r.ok)
            self.assertEqual(r.code, "absorber_site_ambiguous")

            r2 = cif_gate.gate_cif(cif, "Fe", absorber_site="Fe1",
                                   allow_unusual_coordination=True)
            self.assertTrue(r2.ok, r2.reason)
            self.assertEqual(r2.absorber_site, "Fe1")

    def test_cif_gate_occupancy_implicit_ok(self):
        """#97 P2a: Allow missing occupancy as implicit_1.0 for ordered single-element CIFs (COD:9008492 Co)."""
        cif = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "9008492" \
            / "bd9d57408d901e3ff966ba0ebe19ced70e1f1b62a4ef47fda801a39ecbb5344a.cif"
        self.assertTrue(cif.is_file())
        r = cif_gate.gate_cif(cif, "Co")
        self.assertTrue(r.ok, r.reason)
        self.assertEqual(r.occupancy_source, "implicit_1.0")
        self.assertEqual(r.first_shell_cn, 12.0)

    def test_cif_gate_occupancy_disorder_rejected(self):
        """#98 P2a: Return occupancy_missing when a multi-element CIF omits occupancy."""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "disorder.cif"
            cif.write_text("""data_test
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 4.0 _cell_length_b 4.0 _cell_length_c 4.0
_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90
loop_
_atom_site_label _atom_site_type_symbol _atom_site_fract_x _atom_site_fract_y _atom_site_fract_z
Fe1 Fe 0 0 0
O1 O 0.5 0.5 0.5
""", encoding="utf-8")
            r = cif_gate.gate_cif(cif, "Fe")
            self.assertFalse(r.ok)
            self.assertEqual(r.code, "occupancy_missing")

    def test_cif_gate_cocupancy_unresolved(self):
        """#99 P2a: Return cocupancy_unresolved for unresolved multi-element co-occupancy at identical coordinates."""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "cocupancy.cif"
            cif.write_text("""data_test
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 4.0 _cell_length_b 4.0 _cell_length_c 4.0
_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90
loop_
_atom_site_label _atom_site_type_symbol _atom_site_fract_x _atom_site_fract_y _atom_site_fract_z _atom_site_occupancy
Fe1 Fe 0 0 0 0.5
O1 O 0 0 0 0.5
""", encoding="utf-8")
            r = cif_gate.gate_cif(cif, "Fe")
            self.assertFalse(r.ok)
            self.assertEqual(r.code, "cocupancy_unresolved")

    def test_cif_gate_occupancy_value_and_same_element_bond(self):
        """#19②: Reject invalid raw occupancy values (occupancy_scale_failed) and implausible same-element bonds while passing real metal foils."""
        pack = ROOT / "_structure_lib" / "_phase_pack" / "COD"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            for idx, bad_occ in enumerate(("?", ".", "1.5", "-0.2")):
                cif = tmp / f"fe_occ_{idx}.cif"
                cif.write_text(
                    "data_test\n_symmetry_space_group_name_H-M 'P 1'\n"
                    "_cell_length_a 4.0 _cell_length_b 4.0 _cell_length_c 4.0\n"
                    "_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90\n"
                    "loop_\n_atom_site_label _atom_site_type_symbol "
                    "_atom_site_fract_x _atom_site_fract_y _atom_site_fract_z "
                    "_atom_site_occupancy\n"
                    f"Fe1 Fe 0 0 0 {bad_occ}\n", encoding="utf-8")
                r = cif_gate.gate_cif(cif, "Fe")
                self.assertFalse(r.ok, f"occ={bad_occ} must not pass")
                self.assertEqual(r.code, "occupancy_scale_failed",
                                 f"occ={bad_occ}: {r.code} / {r.reason}")

            for a, tag in ((1.4, "short"), (5.0, "long")):
                cif = tmp / f"fe_sc_{tag}.cif"
                cif.write_text(
                    "data_test\n_symmetry_space_group_name_H-M 'P 1'\n"
                    f"_cell_length_a {a} _cell_length_b {a} _cell_length_c {a}\n"
                    "_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90\n"
                    "loop_\n_atom_site_label _atom_site_type_symbol "
                    "_atom_site_fract_x _atom_site_fract_y _atom_site_fract_z "
                    "_atom_site_occupancy\n"
                    "Fe1 Fe 0 0 0 1\n", encoding="utf-8")
                r = cif_gate.gate_cif(cif, "Fe")
                self.assertFalse(r.ok, f"a={a} absurd same-element bond length must not pass")
                self.assertEqual(r.code, "bond_length_implausible",
                                 f"a={a}: {r.code} / {r.reason}")

        co_cif = pack / "9008492" \
            / "bd9d57408d901e3ff966ba0ebe19ced70e1f1b62a4ef47fda801a39ecbb5344a.cif"
        self.assertTrue(co_cif.is_file())
        r = cif_gate.gate_cif(co_cif, "Co")
        self.assertTrue(r.ok, r.reason)
        self.assertEqual(r.first_shell_cn, 12.0)

    def test_wrong_phase_consistency_failed(self):
        """#103 P2b: Confirm wrong phases fail N0 mapping (0 CN) while the correct phase passes."""
        motifs = {m.id: m for m in structure_lib.load_library("Fe")}
        motif = motifs["fe_bcc"]


        cif = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
            / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"
        gate = cif_gate.gate_cif(cif, "Fe")
        self.assertTrue(gate.ok)
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", kmin=3.0, kmax=12.0, rmax=3.5, n_mode="free")
        mapped_ok = xafs_fit.map_n0_to_plan(plan, gate.n0_shells,
                                            kmin=3.0, kmax=12.0)
        self.assertTrue(mapped_ok["mapping_ok"], mapped_ok["mapping_reason"])
        self.assertGreater(len(mapped_ok["n0_per_path"]), 0)


        wrong_shells = [
            {"el": "Zn", "r": 2.484, "n0": 8.0, "n0_members": [],
             "sub_rayleigh_grouped": False},
            {"el": "Cu", "r": 2.868, "n0": 6.0, "n0_members": [],
             "sub_rayleigh_grouped": False},
        ]
        mapped_bad = xafs_fit.map_n0_to_plan(plan, wrong_shells,
                                             kmin=3.0, kmax=12.0)
        self.assertFalse(mapped_bad["mapping_ok"])
        self.assertIn("no matching N0 shell", mapped_bad["mapping_reason"])
        self.assertEqual(len(mapped_bad.get("n0_per_path", [])), 0)

    def test_conditional_cn_nanoparticle_model(self):
        """#106 P3: Verify nanoparticle defect model keeps N/N0 within expected uncertainty."""
        dm = xafs_fit.parse_defect_model(
            '{"type": "nanoparticle", "diameter_nm": 2.5, "lattice": "fcc"}')
        self.assertEqual(dm["type"], "nanoparticle")
        self.assertTrue(dm["model_dependent"])
        self.assertIn("expected_n_ratio", dm)
        self.assertIn("uncertainty", dm)

        ratio = dm["expected_n_ratio"]
        chk = xafs_fit.check_defect_model(ratio, dm)
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["status"], "defect_ok")

        chk = xafs_fit.check_defect_model(ratio + 3 * dm["uncertainty"], dm)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["status"], "defect_model_mismatch")

        with self.assertRaises(xafs_fit.XAFSConfigError):
            xafs_fit.parse_defect_model(
                '{"type": "nanoparticle", "diameter_nm": 2.5, "lattice": "diamond"}')

    def test_multiphase_no_auto_pick(self):
        """#107 P3: Return ambiguous for multi-phase candidates without auto-picking Top-1."""
        import shutil
        tmp = Path(tempfile.mkdtemp())
        try:
            tmp_pack = tmp / "pack"
            tmp_pack.mkdir()

            src = ROOT / "_structure_lib" / "_phase_pack" / "COD" / "1100108" \
                / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif"
            sha = phase_pack.sha256_file(src)
            for mid in ("1100108", "1100109"):
                d = tmp_pack / "COD" / mid
                d.mkdir(parents=True)
                shutil.copy2(src, d / f"{sha}.cif")
                meta = {"source": "COD", "id": mid, "formula": "Fe",
                        "spacegroup": "Im-3m",
                        "cell": {"a": 2.868, "b": 2.868, "c": 2.868,
                                 "alpha": 90, "beta": 90, "gamma": 90},
                        "absorber_sites": ["Fe1"], "absorber_elements": ["Fe"],
                        "cif_path": f"{sha}.cif", "cif_sha256": sha,
                        "experimental": True, "model_level": "crystal_cif"}
                (d / f"{sha}.meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2),
                    encoding="utf-8")
            phase_pack.rebuild_manifest(tmp_pack)
            res = phase_resolver.resolve_phase(
                "Fe", phase_index_path=str(tmp_pack / "manifest.json"),
                phase_pack_path=str(tmp_pack))
            self.assertEqual(res.status, "ambiguous")
            self.assertEqual(len(res.candidates), 2)
            self.assertIsNone(res.selected)
            self.assertIsNone(res.structure_model)
        finally:
            shutil.rmtree(tmp)

    def test_prototype_cluster_separate(self):
        """#109 P3: Exclude prototype/cluster models from the formal CN table."""
        from structure_model import StructureModel, validate_formal
        # prototype
        m1 = StructureModel(
            model_id="proto_test", absorber="Fe",
            model_level="prototype", source_type="none",
            provenance_status="source_ref_only",
        )
        self.assertFalse(validate_formal(m1)["ok"])
        # cluster
        m2 = StructureModel(
            model_id="cluster_test", absorber="Fe",
            model_level="cluster", source_type="constructed",
            provenance_status="constructed",
        )
        self.assertFalse(validate_formal(m2)["ok"])

    def test_no_cif_report_empty(self):
        """#113 P4: Emit a refusal row with empty n_fit and cn_label=none for samples without a CIF."""
        row = cn_table.refusal_row(
            "no_cif", "No qualified structural source",
            phase_id="", model_level="", source_type="",
            source_ref="", source_cif_sha256="", absorber_site="")
        self.assertEqual(row["gate_status"], "no_cif")
        self.assertEqual(row["n_fit"], "")
        self.assertEqual(row["cn_label"], "none")
        self.assertEqual(row["reject_reason"], "No qualified structural source")
        self.assertIn("refused", row["flags"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cn_empty.csv"
            cn_table.write_cn_table(out, [row])
            back = cn_table.read_cn_table(out)
        self.assertEqual(len(back), 1)
        self.assertEqual(back[0]["n_fit"], "")
        self.assertEqual(back[0]["cn_label"], "none")

    def test_cif_crawler_target_table(self):
        """#115 P4+: Verify all 39 crawl targets have unique IDs and consistent element/formula/space-group metadata."""
        from tools import cif_crawler
        self.assertEqual(len(cif_crawler.VERIFIED_TARGETS), 39)
        cod_ids = [t["cod_id"] for t in
                   cif_crawler.VERIFIED_TARGETS.values()]
        self.assertEqual(len(cod_ids), len(set(cod_ids)))
        seen_elements = set()
        for name, target in cif_crawler.VERIFIED_TARGETS.items():
            self.assertIn(target["tier"], ("T3", "T4", "P5C"), name)
            self.assertIn(target["absorber"],
                          phase_pack.ABSORBER_ELEMENTS, name)
            parsed = cif_crawler.parse_formula(target["formula"])
            self.assertEqual(parsed, {el: float(n) for el, n in
                                      target["stoich"].items()}, name)
            self.assertTrue(target["spg_nums"], name)
            self.assertTrue(all(isinstance(n, int) and n > 0
                                for n in target["spg_nums"]), name)
            self.assertTrue(target["tags"], name)
            seen_elements.add(target["absorber"])
        self.assertEqual(seen_elements, set(phase_pack.ABSORBER_ELEMENTS))

    def test_cif_crawler_offline_import(self):
        """#116 P4+: Verify offline cache → validation → phase-pack import with traceable sha256."""
        import shutil
        from tools import cif_crawler

        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        manifest = phase_pack.load_manifest(pack_root)
        fe2o3 = next(e for e in manifest["entries"] if e["id"] == "1011240")
        src = pack_root / fe2o3["cif_path"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cache = tmp / "cache"
            cache.mkdir()
            shutil.copy2(src, cache / "Fe2O3_COD_1011240.cif")
            tmp_pack = tmp / "pack"
            report_path = tmp / "report.json"
            rc = cif_crawler.main([
                "--target", "Fe2O3", "--offline",
                "--cache", str(cache), "--pack", str(tmp_pack),
                "--report", str(report_path), "--no-index",
            ])
            self.assertEqual(rc, 0)
            rebuilt = phase_pack.load_manifest(tmp_pack)
            self.assertEqual(len(rebuilt["entries"]), 1)
            entry = rebuilt["entries"][0]
            self.assertEqual(entry["source"], "COD")
            self.assertEqual(entry["id"], "1011240")
            self.assertEqual(entry["absorber_sites"], ["Fe1"])
            self.assertEqual(entry["cif_sha256"],
                             phase_pack.sha256_file(src))
            self.assertIn("source_url=", entry.get("notes", ""))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["targets"]["Fe2O3"]["status"],
                             "imported")
            self.assertEqual(report["summary"]["imported"], 1)

    def test_cif_crawler_offline_miss_and_wrong_cif(self):
        """#117 P4+: Return offline_miss when uncached offline and reject mismatched-phase CIF imports."""
        import shutil
        from tools import cif_crawler

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cache = tmp / "cache"
            cache.mkdir()
            tmp_pack = tmp / "pack"
            report_path = tmp / "report.json"
            rc = cif_crawler.main([
                "--target", "CeO2", "--offline",
                "--cache", str(cache), "--pack", str(tmp_pack),
                "--report", str(report_path), "--no-index",
            ])
            self.assertEqual(rc, 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["targets"]["CeO2"]["status"],
                             "offline_miss")
            self.assertFalse((tmp_pack / "manifest.json").exists())


            pack_root = ROOT / "_structure_lib" / "_phase_pack"
            manifest = phase_pack.load_manifest(pack_root)
            fe3o4 = next(e for e in manifest["entries"]
                         if e["id"] == "1010369")
            shutil.copy2(pack_root / fe3o4["cif_path"],
                         cache / "CeO2_COD_1562989.cif")
            rc = cif_crawler.main([
                "--target", "CeO2", "--offline",
                "--cache", str(cache), "--pack", str(tmp_pack),
                "--report", str(report_path), "--no-index",
            ])
            self.assertEqual(rc, 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            row = report["targets"]["CeO2"]
            self.assertEqual(row["status"], "cache_invalid")
            self.assertIn("composition_mismatch", row["reason"])
            self.assertFalse((tmp_pack / "manifest.json").exists())

    def test_multi_site_phase_requires_absorber_site(self):
        """#118 P4+: Require explicit --absorber-site for multi-site Fe3O4."""
        res = phase_resolver.resolve_phase("Fe", phase_id="COD:1010369")
        self.assertEqual(res.status, "resolved")
        self.assertIsNotNone(res.selected)
        self.assertEqual(res.selected.id, "1010369")
        self.assertEqual(len(res.selected.absorber_sites), 3)
        self.assertIsNone(res.structure_model)
        self.assertIn("multiple absorber sites", res.reason)
        self.assertIn("--absorber-site", res.reason)

        res_ok = phase_resolver.resolve_phase(
            "Fe", phase_id="COD:1010369", absorber_site="Fe1")
        self.assertIsNotNone(res_ok.structure_model)
        self.assertEqual(res_ok.structure_model.absorber_site, "Fe1")

        res_bad = phase_resolver.resolve_phase(
            "Fe", phase_id="COD:1010369", absorber_site="Fe9")
        self.assertIsNone(res_bad.structure_model)
        self.assertIn("no absorber site", res_bad.reason)

    def test_p5c_common_phase_coverage(self):
        """#125 P5-C: Verify 18 pinned COD IDs complete common-phase coverage with zero gaps."""
        from types import SimpleNamespace
        from tools import cif_crawler
        import phase_resolver

        expected = {
            ("Fe", "FeO"), ("Fe", "FeOOH"), ("Pt", "PtO2"),
            ("Cr", "Cr2O3"), ("Mn", "MnO"), ("Mn", "MnO2"),
            ("Mn", "Mn3O4"), ("Zn", "ZnO"), ("Mo", "MoO2"),
            ("Mo", "MoO3"), ("Ru", "RuO2"), ("Rh", "Rh2O3"),
            ("Pd", "PdO"), ("Ag", "Ag2O"), ("Ir", "IrO2"),
            ("Au", "Au2O3"), ("U", "UO2"), ("U", "U3O8"),
        }
        p5c = {name: target for name, target in
               cif_crawler.VERIFIED_TARGETS.items()
               if target["tier"] == "P5C"}
        self.assertEqual(len(p5c), 18)
        self.assertEqual({(t["absorber"], name) for name, t in p5c.items()},
                         expected)
        selected = cif_crawler._select_targets(SimpleNamespace(
            all=False, t3=False, t4=False, p5c=True, target=None))
        self.assertEqual(len(selected), 18)

        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        manifest = phase_pack.load_manifest(pack_root)
        by_id = {entry["id"]: entry for entry in manifest["entries"]}
        for name, target in p5c.items():
            self.assertIn(target["cod_id"], by_id, name)
            entry = by_id[target["cod_id"]]
            self.assertEqual(entry["formula"], target["formula"], name)
            self.assertEqual(entry["absorber_elements"],
                             [target["absorber"]], name)
            self.assertEqual(entry["model_level"], "crystal_cif", name)
            self.assertTrue(entry["experimental"], name)
            self.assertEqual(entry["source"], "COD", name)
            check = phase_pack.validate_entry(pack_root, entry)
            self.assertTrue(check["ok"], (name, check))

        coverage = json.loads((ROOT / "_structure_lib" /
                               "phase_coverage.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(coverage["summary"]["verified_cif"], 44)
        for element, row in coverage["elements"].items():
            self.assertEqual(row["missing_common_phases"], [], element)
            self.assertTrue(row["formal_cn_ready"], element)


        for element, phase_name in (("Mn", "Mn3O4"), ("U", "U3O8")):
            target = p5c[phase_name]
            entry = by_id[target["cod_id"]]
            self.assertGreaterEqual(len(entry["absorber_sites"]), 2,
                                    phase_name)
            res = phase_resolver.resolve_phase(
                element, phase_id=f"COD:{target['cod_id']}")
            self.assertEqual(res.status, "resolved", phase_name)
            self.assertIsNone(res.structure_model, phase_name)
            self.assertIn("multiple absorber sites", res.reason, phase_name)

    def test_p5_standard_source_isolation_pool(self):
        """#126 P5-prep/P5-S02: Verify 5-element reference-spectrum isolation pool closure and frozen gates."""
        from tools import build_source_pool

        pool = json.loads((ROOT / "data" / "s02_calibration" /
                           "source_pool" / "index.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(pool["schema_version"], 2)
        self.assertEqual(pool["pool_id"], "s02-standard-source-isolation")
        self.assertEqual(pool["elements_total"], 5)
        self.assertEqual(pool["pool_state_counts"], {"resolved": 5})

        import calibrate_s02

        # Live calibrate_s02.S02_ERR_MAX uses the IFEFFIT N_idp-scaled gate (0.12),
        # while the frozen T5 source pool retains the historical oversampled-grid
        # gate (0.06) under which those committed certificates were generated.
        self.assertEqual(calibrate_s02.S02_ERR_MAX, 0.12)
        self.assertEqual(build_source_pool.build_pool(), pool)

        rows = {row["element"]: row for row in pool["elements"]}
        self.assertEqual(set(rows), {"Rh", "Pd", "Ir", "Ce", "U"})
        expected_class = {
            "Rh": "short_spectrum_replace",
            "Pd": "short_spectrum_replace",
            "Ir": "short_spectrum_replace",
            "Ce": "oxide_baseline_reprocess",
            "U": "oxide_phase_verification",
        }
        expected_s02 = {
            "Rh": 0.7022, "Pd": 0.6559, "Ir": 0.4752,
            "Ce": 0.6279, "U": 0.7800,
        }
        for element, row in rows.items():
            self.assertEqual(row["classification"], expected_class[element])
            self.assertEqual(row["pool_state"], "resolved")
            self.assertTrue(row["usable_for_s02"])
            self.assertAlmostEqual(row["s02"], expected_s02[element],
                                   places=4, msg=element)
            self.assertEqual(row["last_status"], "calibrated")
            self.assertEqual(row["attempt_status"], "passed")
            self.assertEqual(row["gate_failures"], [])
            self.assertGreater(row["k_max_estimate"], 10.0, element)

            cfg = get_absorber(element)
            self.assertIsNone(cfg.s02, element)
            self.assertFalse(cfg.calibrated, element)

            legacy = row["quarantined_legacy_source"]
            self.assertEqual(legacy["attempt_status"], "gated_out")
            self.assertTrue(legacy["gate_failures"], element)
            self.assertEqual(len(legacy["source_sha256"]), 64, element)
            self.assertEqual(row["resolved_by"]["gate_failures"], [])
            self.assertEqual(row["resolved_by"]["standard"],
                             row["current_source"])


        for element in ("Rh", "Pd", "Ir"):
            self.assertLess(
                rows[element]["quarantined_legacy_source"]["k_max_estimate"],
                6.0, element)
        self.assertGreater(
            rows["Ce"]["quarantined_legacy_source"]["k_max_estimate"], 10.0)
        self.assertGreater(
            rows["U"]["quarantined_legacy_source"]["k_max_estimate"], 10.0)


        ir = rows["Ir"]
        self.assertFalse(ir["kmin_tuning_assessment"]
                         ["sufficient_with_current_source"])
        self.assertFalse(ir["kmin_tuning_assessment"]["may_relax_gates"])
        self.assertEqual(ir["resolved_by"]["kmin"], 3.0)


        self.assertFalse(rows["Ce"]["phase_switch_needed"])
        self.assertIn("Ce_metal_foil.dat", rows["Ce"]["current_source"])
        self.assertIn("CeO2", rows["Ce"]["phase_baseline"])
        self.assertFalse(rows["U"]["phase_switch_needed"])
        self.assertIn("UO2", rows["U"]["phase_baseline"])
        self.assertEqual(rows["U"]["resolved_by"]["motif"], "uo2_fluorite")


        policy = pool["policy"]
        self.assertEqual(policy["s02_pass_range"], [0.4, 1.15])
        self.assertEqual(policy["s02_err_max"], 0.06)
        self.assertEqual(policy["rf_max"], 0.12)
        self.assertEqual(policy["abs_delta_e0_max_ev"], 10.0)
        self.assertEqual(policy["window_fracs"], [0.12, 0.18, 0.26])
        self.assertEqual(policy["window_spread_max"], 0.05)
        self.assertEqual(policy["delta_r_limits"], [-0.03, 0.03])
        self.assertEqual(policy["gate_relaxation"], "forbidden")
        self.assertEqual(policy["manual_window_trimming"], "forbidden")
        self.assertEqual(policy["auto_top1_selection"], "forbidden")


        t5_index = json.loads((ROOT / "data" / "s02_calibration" /
                               "index.json").read_text(encoding="utf-8"))
        t5 = {row["absorber"]: row for row in t5_index["elements"]}
        for element in rows:
            self.assertEqual(t5[element]["status"], "calibrated", element)
            self.assertIsNotNone(t5[element]["s02"], element)

    def test_p6_all_phase_pack_entries_pass_cif_gate(self):
        """#128 P6: Verify all 44 phase_pack crystalline entries pass cif_gate 100%."""
        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        manifest = phase_pack.load_manifest(pack_root)
        self.assertEqual(len(manifest["entries"]), 44)

        single_count = 0
        multi_count = 0
        for entry in manifest["entries"]:
            el = entry["absorber_elements"][0]
            cif_path = pack_root / entry["cif_path"]
            sites = entry["absorber_sites"]
            is_comp = not entry.get("experimental", True)
            if len(sites) == 1:
                single_count += 1
                g = cif_gate.gate_cif(cif_path, el, absorber_site=None,
                                      is_computed=is_comp)
                self.assertTrue(
                    g.ok, f"{entry['id']} {entry['formula']} failed: "
                          f"{g.code} ({g.reason})")
                self.assertEqual(g.absorber_site, sites[0])
                self.assertGreaterEqual(g.first_shell_cn, 2.0)
                self.assertLessEqual(g.first_shell_cn, 16.0)
            else:
                multi_count += 1
                g_amb = cif_gate.gate_cif(cif_path, el, absorber_site=None,
                                          is_computed=is_comp)
                parsed = phase_pack.parse_cif(cif_path)
                if len(parsed["formula_elements"]) == 1:

                    self.assertTrue(g_amb.ok, g_amb.reason)
                else:

                    self.assertFalse(g_amb.ok)
                    self.assertEqual(g_amb.code, "absorber_site_ambiguous")
                gs = cif_gate.gate_cif_all_sites(
                    cif_path, el, is_computed=is_comp)
                self.assertEqual(len(gs), len(sites))
                self.assertTrue(
                    all(g.ok for g in gs),
                    f"{entry['id']} {entry['formula']} multi-site failed: "
                    f"{[(g.absorber_site, g.code, g.reason) for g in gs]}")
                self.assertAlmostEqual(
                    sum(g.site_weight for g in gs), 1.0, places=9)
        self.assertEqual(single_count, 39)
        self.assertEqual(multi_count, 5)


        from larch.xafs import feffpath
        from types import SimpleNamespace

        motif = structure_lib.parse_catalytic_cluster_spec(
            "Fe", "sac:N4@2.00,axial=O@2.10,C=none")
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmin=1.0, rmax=2.6, kmin=3.0, kmax=12.0)
        k = np.arange(3.0, 12.0, 0.05)
        plist = []
        for sh, f in zip(plan["shells"], plan["files"]):
            p = feffpath(str(f), s02=0.803, sigma2=0.004, e0=2.0,
                         deltar=0.0)
            p.degen = float(sh["degen"])
            p._calc_chi()
            plist.append(p)
        chi = artemis.exafs_model_k(plist, k)
        rng = np.random.default_rng(7)
        chi = chi + rng.normal(0.0, 1e-3, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        res = SimpleNamespace(
            chi_k=chi_k, ft=ft, absorber_symbol="Fe", structure=None,
            merged=None, norm=None, self_absorption=None)
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe",
            catalytic_model="sac:N4@2.00,axial=O@2.10,C=none",
            rmin=1.0, rmax=2.6, verbose=False, formal_cn=True)
        self.assertEqual(out["formal_cn"]["status"], "hypothesis_model_only")
        self.assertEqual(out["cn_status"], "hypothesis_model_only")

    def test_p6_3_entry_parity_and_guards(self):
        """#131 P6.3: Verify dual-entry config-key parity and S3 advisory hints."""
        import argparse
        import contextlib
        import io
        from unittest.mock import patch


        args = argparse.Namespace(
            s02_from_t5=False, xanes_cross_check=False, offline=False,
            phase_id=None, phase=None, phase_index=None, phase_pack=None,
            absorber_site=None, phase_cif=None, post_window=None)
        cfg = {
            "s02_from_t5": True, "xanes_cross_check": True, "offline": True,
            "phase_cif": "a.cif,b.cif", "phase_id": "COD:9007541",
            "phase": "name=rutile", "phase_index": "idx.json",
            "phase_pack": "pack", "absorber_site": "all",
            "post_window": [180, 650],
        }
        xafs_config.apply_p1b_config(args, cfg)
        self.assertTrue(args.s02_from_t5)
        self.assertTrue(args.xanes_cross_check)
        self.assertTrue(args.offline)
        self.assertEqual(args.phase_cif, ["a.cif", "b.cif"])
        self.assertEqual(args.phase_id, "COD:9007541")
        self.assertEqual(args.phase, "name=rutile")
        self.assertEqual(args.phase_index, "idx.json")
        self.assertEqual(args.phase_pack, "pack")
        self.assertEqual(args.absorber_site, "all")
        self.assertEqual(args.post_window, (180.0, 650.0))

        args2 = argparse.Namespace(
            s02_from_t5=True, xanes_cross_check=False, offline=False,
            phase_id="COD:1", phase=None, phase_index=None, phase_pack=None,
            absorber_site="Fe1", phase_cif=["explicit.cif"],
            post_window="140,620")
        xafs_config.apply_p1b_config(args2, cfg)
        self.assertEqual(args2.phase_id, "COD:1")
        self.assertEqual(args2.absorber_site, "Fe1")
        self.assertEqual(args2.phase_cif, ["explicit.cif"])
        self.assertEqual(args2.post_window, "140,620")


        import run_xafs
        for module, flag in (
                (run_xafs, "--allow-unusual-coordination"),
                (run_xafs, "--post-window"),
                (xafs_report, "--xanes-cross-check"),
                (xafs_report, "--allow-unusual-coordination"),
                (xafs_report, "--post-window"),
                (xafs_report, "--phase-id")):
            buf = io.StringIO()
            with patch.object(sys, "argv", ["prog", "--help"]), \
                    contextlib.redirect_stdout(buf), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main()
            self.assertIn(flag, buf.getvalue(), f"{module.__name__} is missing {flag}")


        with self.assertRaises(XAFSError) as ctx:
            xafs_pipeline.process_sample([FE_FOIL], absorber="Fe",
                                         strict=True, verbose=False)
        self.assertIn("Normalization failed", str(ctx.exception))
        self.assertIn("--no-strict", str(ctx.exception))


    def test_unit3a_anti_bypass_and_silent_fallback_guards(self):
        """Unit 3A audit counterexamples: block s02=None bypass for 12 locked elements, harden catalytic motif builder and Co3O4 expansion, preserve hetero co-occupancy in parse_cif_simple, keep cluster motifs unverified, and prevent rounding relaxation of structure_id thresholds."""
        import absorber as absorber_mod
        import catalytic_builder as cb
        from types import SimpleNamespace
        from unittest.mock import patch


        for sym in ("Cr", "Mn", "Zn", "Mo", "Ru", "Rh",
                    "Pd", "Ag", "Ir", "Au", "Ce", "U"):
            self.assertEqual(
                absorber_mod.resolve_s02_spec(sym, "Fe=metal"),
                (None, None))
            with self.assertRaises(XAFSConfigError):
                absorber_mod.resolve_s02(sym, "metal")
            dummy_res = SimpleNamespace(
                ft=self.lep.ft, r1=2.0, absorber_symbol=sym)
            with self.assertRaises(XAFSError):
                structure_id.l1_first_shell_fit(
                    dummy_res, absorber_symbol=sym, verbose=False)


        m_co = structure_lib.build_algorithmic_catalytic_motif(
            "Co", {"host": "Co3O4"})
        self.assertEqual(m_co.absorber, "Co")
        self.assertGreater(len(m_co.sites), 10)
        with self.assertRaises(XAFSConfigError):
            structure_lib.build_algorithmic_catalytic_motif(
                "Fe", {"host": "Zirconia"})
        with self.assertRaises(XAFSConfigError):
            structure_lib.build_algorithmic_catalytic_motif(
                "Fe", {"host": "TiO2", "center": "Pt"})
        with self.assertRaises(ValueError):
            cb.apply_bulk_doping(
                [("Ti", 0.0, 0.0, 0.0), ("O", 2.0, 0.0, 0.0)],
                replace_el="Zr", dopant_el="Fe")


        hetero_cif = """data_hetero_probe
_cell_length_a 4.10
_cell_length_b 4.10
_cell_length_c 4.10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'Pm-3m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
Ti1 Ti 0.5 0.5 0.5 0.7
Ru1 Ru 0.5 0.5 0.5 0.3
"""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "hetero.cif"
            cif.write_text(hetero_cif, encoding="utf-8")
            cm = cb.parse_cif_simple(cif)
            els = {a[0] for a in cm.atoms}
            self.assertEqual(els, {"Fe", "Ti", "Ru"})


            cl = structure_lib.Motif(
                id="cluster_with_cif", absorber="Fe", kind="cluster",
                nuclearity="m1", cif_path=str(cif),
                absorber_site="Fe1", sites=[[2.0, 0.0, 0.0, "O"]])
            sm = structure_model.model_from_motif(cl)
            self.assertNotEqual(sm.provenance_status, "verified_source_cif")
            self.assertFalse(structure_model.validate_formal(sm)["ok"])


        fake_lib = [
            structure_lib.Motif(
                id="m_a", absorber="Fe", kind="cluster", nuclearity="m1",
                sites=[[2.0, 0.0, 0.0, "O"]]),
            structure_lib.Motif(
                id="m_b", absorber="Fe", kind="cluster", nuclearity="m1",
                sites=[[2.1, 0.0, 0.0, "O"]]),
        ]
        k = self.lep.chi_k.k
        chi0 = np.sin(2.0 * 2.0 * k)
        with patch.object(structure_lib, "load_library", return_value=fake_lib), \
             patch.object(structure_id, "theory_chi", return_value=chi0), \
             patch.object(structure_id, "complex_score", side_effect=[0.16004] * 27 + [0.25] * 27):
            out = structure_id.identify(
                self.lep.ft, k, absorber_symbol="Fe",
                kmin=self.lep.ft.kmin, kmax=self.lep.ft.kmax,
                kweight=self.lep.ft.kweight, verbose=False)
            self.assertEqual(out["status"], "no_match")


    def test_unit3b_spec_cell_and_tamper_rejected(self):
        """Unit 3B: match --phase SPEC with cell= and reject tampered CIFs, hashes, or comment bypasses."""

        res = phase_resolver.resolve_phase(
            "Fe",
            phase_spec=(
                "name=Fe;formula=Fe;spacegroup=Im-3m;"
                "cell=a=2.868,b=2.868,c=2.868,alpha=90,beta=90,gamma=90;"
                "source=COD;id=1100108"
            ),
            absorber_site="Fe1",
        )
        self.assertEqual(res.status, "resolved", res.reason)
        self.assertIsNotNone(res.structure_model)
        self.assertEqual(res.selected.id, "1100108")


        pack_root = ROOT / "_structure_lib" / "_phase_pack"
        src = (pack_root / "COD" / "1100108"
               / "41085e65debf2bd82a772bcee9e7c0a43ef42b67666d2f233c8f2d822769b8fe.cif")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tmp_pack = tmp / "pack"
            entry = phase_pack.import_cif(
                src, tmp_pack, source="COD", id="1100108")
            tampered_cif = tmp_pack / entry["cif_path"]
            tampered_cif.write_bytes(tampered_cif.read_bytes() + b"\n# tampered\n")
            with self.assertRaises(phase_resolver.PhaseResolutionError) as ctx:
                phase_resolver.resolve_phase(
                    "Fe",
                    phase_index_path=str(tmp_pack / "manifest.json"),
                    phase_pack_path=str(tmp_pack),
                )
            self.assertEqual(ctx.exception.code, "sha256_mismatch")


            user_cif = tmp / "user_lep.cif"
            user_cif.write_bytes((ROOT / "lepidocrocite.cif").read_bytes())
            bad_motif = structure_lib.Motif(
                id="tampered_motif",
                absorber="Fe",
                kind="crystal",
                nuclearity="crystal",
                source={"type": "user_cif", "ref": "user:tamper"},
                cell={"a": 3.072, "b": 12.516, "c": 3.873,
                      "alpha": 90, "beta": 90, "gamma": 90},
                spacegroup="C m c m",
                asym_sites=[],
                absorber_fract=[0.5, 0.1778, 0.25],
                cif_path=str(user_cif),
                source_cif_sha256="0" * 64,
            )
            classified = motif_provenance.classify_motif(bad_motif)
            self.assertEqual(classified["provenance_status"], "unverified")
            self.assertIsNone(classified["source_cif_sha256"])


            comment_bypass = tmp / "comment_bypass.cif"
            comment_bypass.write_text(
                "data_test\n# _atom_site_occupancy\n"
                "_symmetry_space_group_name_H-M 'P 1'\n"
                "_cell_length_a 4.0 _cell_length_b 4.0 _cell_length_c 4.0\n"
                "_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90\n"
                "loop_\n_atom_site_label _atom_site_type_symbol "
                "_atom_site_fract_x _atom_site_fract_y _atom_site_fract_z\n"
                "Fe1 Fe 0 0 0\nO1 O 0.5 0.5 0.5\n",
                encoding="utf-8",
            )
            g = cif_gate.gate_cif(comment_bypass, "Fe")
            self.assertFalse(g.ok)
            self.assertEqual(g.code, "occupancy_missing")

    def test_probe_p13_hetero_cocupancy_nonuniform_cn_conservation(self):
        """[P1-3] Mixed pure + co-occupied sites in one shell preserve Σ degen == n_geom and Σ occ == 1."""
        # P1 cell with 6 neighbors around origin Fe near R ≈ 2.00-2.04 Å:
        # 4 pure O (occ=1.0) + 2 co-occupied Ti(0.6)/Ru(0.4).
        cif_text = """data_test_hetero_nonuniform
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
O1 O 0.200 0.0 0.0 1.0
O2 O -0.200 0.0 0.0 1.0
O3 O 0.0 0.200 0.0 1.0
O4 O 0.0 -0.200 0.0 1.0
Ti1 Ti 0.0 0.0 0.204 0.6
Ru1 Ru 0.0 0.0 0.204 0.4
Ti2 Ti 0.0 0.0 -0.204 0.6
Ru2 Ru 0.0 0.0 -0.204 0.4
"""
        with tempfile.TemporaryDirectory() as tmp:
            cif = Path(tmp) / "hetero_nonuniform.cif"
            cif.write_text(cif_text, encoding="utf-8")
            out = artemis.cif_hetero_cocupancy_branches(
                cif, "Fe", rmax=3.0, delta_z=3, occ_min=0.10)
        self.assertFalse(out["single_element_approx"])
        self.assertEqual(len(out["shells"]), 1)
        sh = out["shells"][0]
        self.assertEqual(sh["n_geom"], 6)
        by_el = {b["element"]: b for b in sh["branches"]}
        self.assertAlmostEqual(by_el["O"]["degen"], 4.0, places=12)
        self.assertAlmostEqual(by_el["Ti"]["degen"], 1.2, places=12)
        self.assertAlmostEqual(by_el["Ru"]["degen"], 0.8, places=12)
        self.assertAlmostEqual(
            sum(b["degen"] for b in sh["branches"]), 6.0, places=12)
        self.assertAlmostEqual(
            sum(b["occ"] for b in sh["branches"]), 1.0, places=12)
