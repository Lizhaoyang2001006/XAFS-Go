# -*- coding: utf-8 -*-
"""Unit 2: Preprocessing and spectral features (merge, normalization, background, FT, WT, and LCF).

Split verbatim from regression_test.py with all test bodies and assertions unchanged.
"""
from __future__ import annotations

from tests.fixtures import *  # noqa: F401,F403
from tests.fixtures import Fixtures, _find  # noqa: F401




__file__ = str(ROOT / "regression_test.py")


class PreprocessTests(Fixtures):

    def test_chik_length_contract(self):
        chi = self.lep.chi_k
        self.assertEqual(len(chi.k), len(chi.chi))
        self.assertEqual(len(chi.background), len(chi.mu_norm))
        self.assertEqual(len(chi.mu_norm), len(self.lep.norm.energy))
        self.assertNotEqual(len(chi.mu_norm), len(chi.k),
                            "mu_norm must not be mistaken for a k-grid array")

    def test_theory_chi_filters_ms(self):
        from larch.xafs import feffpath

        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        absorber = get_absorber("Fe")
        k = np.arange(1.0, 13.0, 0.05)

        def model(max_legs):
            paths = []
            for f in sorted(cache.glob("feff*.dat")):
                p = feffpath(str(f), s02=absorber.s02 or 1.0,
                             sigma2=0.003, e0=0.0, deltar=0.0)
                nleg = getattr(p, "nleg", getattr(p, "legs", 2))
                if nleg <= max_legs and p.degen >= 1 and p.reff <= 5.5:
                    p._calc_chi()
                    paths.append(p)
            return artemis.exafs_model_k(paths, k)

        filtered = model(4)
        unfiltered = model(99)
        actual = structure_id.theory_chi(motif, k, absorber, sigma2=0.003)
        np.testing.assert_allclose(actual, filtered, rtol=1e-10, atol=1e-12)
        self.assertFalse(np.allclose(actual, unfiltered, rtol=1e-6, atol=1e-9),
                         "MS paths are still included in theory_chi; nleg filter failed")

    def test_theory_chi_occupancy_weighting(self):
        """#19④: Weight theory_chi SS degeneracies by shell occupancy (N0 = Σ degen × occ); verify partial-occupancy hematite shifts while fully occupied structures remain bitwise identical."""
        absorber = get_absorber("Fe")
        k = np.arange(1.0, 13.0, 0.05)
        lib = {m.id: m for m in structure_lib.load_library("Fe")}

        orig_scale = artemis.cif_shell_occupancy_scale

        def forced_full_occ(*a, **kw):
            return [(d, e, 1.0) for (d, e, _o) in orig_scale(*a, **kw)]

        def chi_full(motif):
            artemis.cif_shell_occupancy_scale = forced_full_occ
            try:
                return structure_id.theory_chi(
                    motif, k, absorber, sigma2=0.003)
            finally:
                artemis.cif_shell_occupancy_scale = orig_scale

        hem = lib["fe2o3_hematite_cod_1011240"]
        scale = orig_scale(structure_lib._cif_path(hem), "Fe", rmax=6.0)
        self.assertTrue(any(o < 0.999 for (_d, _e, o) in scale),
                        "Hematite occupancy table should contain occ<1 neighbours (O occ=0.5)")

        actual = structure_id.theory_chi(hem, k, absorber, sigma2=0.003)
        self.assertFalse(
            np.allclose(actual, chi_full(hem), rtol=1e-6, atol=1e-9),
            "Hematite O occ=0.5 was not weighted; theory_chi occupancy scaling failed")

        for mid in ("lepidocrocite", "magnetite_tet", "magnetite_oct"):
            np.testing.assert_allclose(
                structure_id.theory_chi(lib[mid], k, absorber, sigma2=0.003),
                chi_full(lib[mid]), rtol=1e-10, atol=1e-12,
                err_msg=f"{mid} full-occupancy theory spectrum changed by occupancy scaling (baseline drift)")

    def test_self_absorption_entry_rejects_mixed_identity(self):
        from unittest.mock import patch
        import copy

        path = _find("bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi")
        trans = xafs_io.read_scan(path)
        fluor = copy.deepcopy(trans)
        fluor.meta["mode"] = "fluor"
        fluor.ifluor = fluor.i0 * fluor.mu
        for scans in ([trans, fluor], [fluor, trans]):
            with patch.object(xafs_io, "read_scans", return_value=copy.deepcopy(scans)):
                with self.assertRaises(XAFSError) as ctx:
                    xafs_pipeline.process_sample(
                        [path, path], absorber="Ni", strict=False,
                        self_absorption_formula="NiO", verbose=False)
                self.assertEqual(ctx.exception.stage, "S4.5")
                self.assertIn("incompatible", str(ctx.exception))

    def test_despike_preserves_verified_measurement_identity(self):
        from types import SimpleNamespace

        energy = np.arange(101, dtype=float)
        mu = np.linspace(0.3, 1.5, 101)
        spiky = mu.copy()
        spiky[50] += 2.0
        i0 = np.full(101, 100.0)
        scan = RawScan(energy=energy, i0=i0, it=i0 * np.exp(-spiky),
                       mu=spiky, meta={"mode": "given"})
        cleaned, info = athena.despike_scan(scan, kernel=5, threshold=3.0)
        self.assertGreater(info["n_spikes"], 0)
        self.assertFalse(np.allclose(cleaned.mu, np.log(cleaned.i0 / cleaned.it)))
        np.testing.assert_array_equal(cleaned.it, scan.it)
        self.assertIs(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=cleaned))[0], False)
        invalid = RawScan(energy=energy, i0=i0, it=i0 * np.exp(-mu),
                          mu=spiky, meta={"mode": "given", "verified": True})
        washed, _ = athena.despike_scan(invalid, kernel=5, threshold=3.0)
        self.assertIsNone(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=washed))[0])
        bad = SimpleNamespace(meta={"mode": "given", "verified": True},
                              i0=["BAD"], it=[1.0], mu=[0.0])
        self.assertIsNone(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=bad))[0])

    def test_fluorescence_self_absorption_gate(self):
        """Fluorescence self-absorption gate: reject quantification for Δμ ≥ 1.0, warn for 0.3–1.0, pass dilute < 0.3 and transmission/given modes, and block missing Δμ."""
        from types import SimpleNamespace

        def diag(edge, mode="fluor"):
            mu = np.linspace(0.2, 1.2, 20)
            res = SimpleNamespace(
                merged=SimpleNamespace(meta={"mode": mode}, mu=mu,
                                       i0=np.full(20, 100.0),
                                       it=100.0 * np.exp(-mu)),
                norm=SimpleNamespace(edge_step=edge))
            return xafs_fit._self_absorption_diag(res)

        high = diag(1.2)
        self.assertEqual(high["risk"], "high")
        self.assertTrue(high["cn_gate"])
        self.assertFalse(high["corrected"])
        warn = diag(0.5)
        self.assertEqual(warn["risk"], "possible")
        self.assertFalse(warn["cn_gate"])
        low = diag(0.05)
        self.assertEqual(low["risk"], "low")
        self.assertFalse(low["cn_gate"])
        trans = diag(1.2, mode="trans")
        self.assertEqual(trans["risk"], "none")
        self.assertFalse(trans["cn_gate"])
        unknown = diag(float("nan"))
        self.assertEqual(unknown["risk"], "unknown")
        self.assertTrue(unknown["cn_gate"])

    def test_booth_self_absorption_recovery(self):
        """Verify booth_self_absorption inverts the Booth forward model (Eq.2 → Eq.4) within max|Δχ| ≤ 0.01, remaining exact in the thin limit and finite in the thick limit."""
        k = np.arange(3.0, 12.01, 0.05)
        chi = 0.09 * np.sin(2 * 2.0 * k + 0.4) * np.exp(-2 * 0.004 * k**2)
        e0, d, rho = 7120.0, 4.6, 5.17
        anginp, angout = 49.4, 41.0
        mu_t, mu_a, mu_f, _, _ = athena._booth_mu_terms(
            "Fe3O4", "Fe", "K", "Ka", e0, k, rho)
        sin_phi = np.sin(np.deg2rad(anginp))
        g = sin_phi / np.sin(np.deg2rad(angout))
        alpha = mu_t + g * mu_f
        arg = alpha * d / sin_phi
        arg_true = (alpha + chi * mu_a) * d / sin_phi
        chi_exp = ((1 - np.exp(-arg_true)) / (1 - np.exp(-arg))
                   * alpha * (chi + 1.0) / (alpha + chi * mu_a) - 1.0)
        chi_in = ChiK(k=k, chi=chi_exp, background=np.zeros_like(k),
                      mu_norm=np.ones_like(k), rbkg=1.2)
        out, info = athena.booth_self_absorption(
            chi_in, formula="Fe3O4", elem="Fe", edge="K", line="Ka", e0=e0,
            thickness_um=d, density=rho, anginp=anginp, angout=angout)
        self.assertTrue(info["reliable"])
        self.assertLess(float(np.max(np.abs(out.chi - chi))), 0.01)
        self.assertGreater(info["correction_factor_median"], 1.0)

        thin, _ = athena.booth_self_absorption(
            chi_in, formula="Fe3O4", elem="Fe", edge="K", line="Ka", e0=e0,
            thickness_um=1e-6, density=rho, anginp=anginp, angout=angout)
        self.assertTrue(np.array_equal(thin.chi, chi_exp))

        thick, _ = athena.booth_self_absorption(
            chi_in, formula="Fe3O4", elem="Fe", edge="K", line="Ka", e0=e0,
            thickness_um=1e4, density=rho, anginp=anginp, angout=angout)
        self.assertTrue(np.all(np.isfinite(thick.chi)))


        normal, _ = athena.booth_self_absorption(
            chi_in, formula="Fe3O4", elem="Fe", edge="K", line="Ka", e0=e0,
            thickness_um=d, density=rho, anginp=90.0, angout=45.0)
        self.assertTrue(np.all(np.isfinite(normal.chi)))
        with self.assertRaises(XAFSConfigError):
            athena.booth_self_absorption(
                chi_in, formula="Fe3O4", elem="Fe", edge="K", line="Ka",
                e0=e0, thickness_um=d, density=rho, anginp=0.0, angout=45.0)

    def test_booth_end_to_end_synthetic(self):
        """End-to-end synthetic S4.5 contract: forward fluorescence μ through normalization/autobk/Booth must restore χ amplitude from < 0.85 back into [0.9, 1.2]."""
        import tempfile
        from xraydb import material_mu, material_mu_components, xray_line

        formula, elem, line, d, rho = "Fe3O4", "Fe", "Ka", 4.6, 5.17
        angin, angout = 49.4, 41.0
        scan = xafs_io.read_scan(MAGNETITE)
        E = np.asarray(scan.energy, dtype=float)
        e0 = athena.determine_e0(scan)["e0_sample"]
        norm = athena.normalize_absorption(scan, e0)
        chi_true = athena.extract_chi_k(norm, rbkg=1.10, kweight=2)

        comp = material_mu_components(formula, E, density=rho, kind="photo")
        mass = float(comp["mass"])
        mu_t = np.zeros_like(E)
        for el in comp["elements"]:
            stoich, amass, mu_mass = comp[el]
            mu_t += rho * float(stoich) * float(amass) * np.asarray(mu_mass) / mass
        mu_a = (rho * comp[elem][0] * comp[elem][1]
                * np.asarray(comp[elem][2]) / mass)
        comp_below = material_mu_components(
            formula, float(e0) - 200.0, density=rho, kind="photo")
        mu_a -= (rho * comp_below[elem][0] * comp_below[elem][1]
                 * float(comp_below[elem][2]) / float(comp_below["mass"]))
        mu_t *= 1e-4
        mu_a *= 1e-4
        mu_f = float(material_mu(formula, xray_line(elem, line).energy,
                                 density=rho, kind="total")) * 1e-4

        k_on_e = np.sqrt(np.maximum(K2 * (E - e0), 0.0))
        chi_on_e = np.interp(k_on_e, chi_true.k, chi_true.chi,
                             left=0.0, right=0.0)
        chi_on_e[E <= e0] = 0.0

        c_lo = material_mu_components(formula, e0 - 10.0, density=rho,
                                      kind="photo")
        c_hi = material_mu_components(formula, e0 + 10.0, density=rho,
                                      kind="photo")
        ma_lo = (rho * c_lo[elem][0] * c_lo[elem][1]
                 * float(c_lo[elem][2]) / float(c_lo["mass"])) * 1e-4
        ma_hi = (rho * c_hi[elem][0] * c_hi[elem][1]
                 * float(c_hi[elem][2]) / float(c_hi["mass"])) * 1e-4
        jump = float(ma_hi - ma_lo)
        mu_a_e = mu_a + jump * chi_on_e
        mu_t_e = mu_t + jump * chi_on_e
        sin_phi = np.sin(np.deg2rad(angin))
        g = sin_phi / np.sin(np.deg2rad(angout))
        arg = (mu_t_e / sin_phi + mu_f / np.sin(np.deg2rad(angout))) * d
        arg0 = (mu_t / sin_phi + mu_f / np.sin(np.deg2rad(angout))) * d
        ifluo = (mu_a_e / (mu_t_e + g * mu_f)
                 * (1.0 - np.exp(-arg)) / (1.0 - np.exp(-arg0)) + 0.35)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "forward.xdi"
            lines = ["# XDI/1.0 synthetic-forward", "# Element.symbol: Fe",
                     "# Element.edge: K", "# Column.1: energy eV",
                     "# Column.2: i0", "# Column.3: ifluor", "# -----------"]
            for e, f in zip(E, ifluo):
                lines.append(f"{e:.6f} 1000000.000000 {f * 1e6:.8f}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            common = dict(absorber="Fe", strict=False, rbkg=1.10,
                          kmin=3.0, kmax=12.0, kweight=2, verbose=False)
            raw = xafs_pipeline.process_sample([str(path)], **common)
            corr = xafs_pipeline.process_sample(
                [str(path)], self_absorption_formula=formula,
                self_absorption_thickness=d, self_absorption_density=rho,
                self_absorption_angles=(angin, angout), **common)

        kg = np.linspace(3.0, 12.0, 900)
        truth = np.interp(kg, chi_true.k, chi_true.chi)
        raw_amp = np.std(np.interp(kg, raw.chi_k.k, raw.chi_k.chi)) / np.std(truth)
        cor_amp = np.std(np.interp(kg, corr.chi_k.k, corr.chi_k.chi)) / np.std(truth)
        self.assertLess(raw_amp, 0.85, f"Forward spectrum was not suppressed: {raw_amp:.3f}")
        self.assertGreater(cor_amp, 0.90, f"Under-corrected: {cor_amp:.3f}")
        self.assertLess(cor_amp, 1.20, f"Over-corrected: {cor_amp:.3f}")

    def test_hann_window_contract(self):
        """Verify Hanning window matches the pipeline convention: zero endpoints and unit plateau."""
        k = np.linspace(0.0, 16.0, 1601)
        kmin, kmax, dk = 3.0, 12.0, 1.0
        w = xafs_plots.hann_window(k, kmin, kmax, dk)
        self.assertTrue(np.all(w >= -1e-12) and np.all(w <= 1 + 1e-12))

        self.assertTrue(np.allclose(w[k < kmin], 0.0))
        self.assertTrue(np.allclose(w[k > kmax], 0.0))

        plateau = (k > kmin + dk + 0.05) & (k < kmax - dk - 0.05)
        self.assertGreater(plateau.sum(), 100)
        self.assertTrue(np.allclose(w[plateau], 1.0))

        left = (k >= kmin) & (k <= kmin + dk)
        right = (k >= kmax - dk) & (k <= kmax)
        self.assertTrue(np.all(np.diff(w[left]) >= -1e-9))
        self.assertTrue(np.all(np.diff(w[right]) <= 1e-9))

        mid = int(np.argmin(np.abs(k - (kmin + dk / 2))))
        self.assertAlmostEqual(float(w[mid]), 0.5, places=3)

    def test_xanes_flatten_and_neck_features(self):
        """B2-1: Confirm flattened spectra plateau near 1 and synthetic double-step neck features are detected."""
        norm = self.lep.norm
        self.assertIsNotNone(norm.flattened)
        self.assertEqual(len(norm.flattened), len(norm.mu_norm))
        mm = (norm.energy >= norm.e0 + 100) & (norm.energy <= norm.e0 + 400)
        self.assertGreater(int(mm.sum()), 5)
        flat_mean = float(np.mean(norm.flattened[mm]))
        self.assertGreaterEqual(flat_mean, 0.97)
        self.assertLessEqual(flat_mean, 1.03)

        pre = norm.energy < norm.e0
        np.testing.assert_allclose(norm.flattened[pre], norm.mu_norm[pre])


        E = np.arange(7100.0, 7300.0, 0.05)
        e0 = 7150.0
        width = 0.8
        e1, e2 = e0 - 2.5, e0 + 2.5
        mu = (0.5 * (0.5 + np.arctan((E - e1) / width) / np.pi)
              + 0.5 * (0.5 + np.arctan((E - e2) / width) / np.pi))
        sn = NormalizedScan(
            energy=E, mu=mu, mu_norm=mu,
            pre_edge_line=np.zeros_like(E), edge_step=1.0,
            plateau=1.0, e0=e0, flattened=mu.copy())
        feat = athena.extract_xanes_features(sn)
        self.assertTrue(feat["neck_shoulder_present"])
        self.assertGreaterEqual(feat["derivative_split_eV"], 4.0)
        self.assertLessEqual(feat["derivative_split_eV"], 6.0)
        self.assertTrue(feat["e0_jump_risk"])

    def test_counterexample_lcf_identical_standards_not_false_precision(self):
        """Review item 5: treat identical LCF endmembers as unidentifiable (never 50% ± 0) and apply sum_to_one dof correction RSS/(n-(k-1))."""
        import xafs_lcf

        x = np.linspace(0.0, 10.0, 200)
        A = np.exp(-((x - 3.0) ** 2) / 0.5)
        B = np.exp(-((x - 7.0) ** 2) / 0.5)


        res_id = xafs_lcf.run_lcf(
            x, A.copy(), {"s1": (x, A), "s2": (x, A.copy())},
            0.0, 10.0, sum_to_one=True)
        best = res_id["best"]
        self.assertFalse(best["identifiable"], "Identical end members must be unidentifiable")
        self.assertFalse(best["significant"],
                         "significant must be False when unidentifiable")
        for nm in ("s1", "s2"):
            self.assertFalse(np.isfinite(best["weight_err"][nm]),
                             "Unidentifiable weight errors must be non-finite (no false +/-0 precision)")
        self.assertAlmostEqual(sum(best["weights"].values()), 1.0, places=9)
        self.assertFalse(res_id["identifiable"])


        rng = np.random.default_rng(0)
        y = 0.4 * A + 0.6 * B + rng.normal(0, 0.01, x.size)
        res = xafs_lcf.run_lcf(x, y, {"A": (x, A), "B": (x, B)},
                               0.0, 10.0, sum_to_one=True)
        b = res["best"]
        self.assertTrue(b["identifiable"])
        self.assertTrue(b["significant"])
        self.assertLess(abs(b["weights"]["A"] - 0.4), 0.03)
        self.assertLess(abs(b["weights"]["B"] - 0.6), 0.03)

        n = b["n_points"]
        k = 2
        S = np.column_stack([A, B])
        w = b["weight_vector"]
        resid = y - S @ w
        dof_correct = n - (k - 1)
        sigma2 = float(np.sum(resid ** 2) / dof_correct)
        Jp = S[:, :-1] - S[:, -1:]
        cov_p = sigma2 * np.linalg.pinv(Jp.T @ Jp)
        Amat = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
        cov = Amat @ cov_p @ Amat.T
        exp_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        for i, nm in enumerate(["A", "B"]):
            self.assertAlmostEqual(b["weight_err"][nm], float(exp_err[i]),
                                   places=9)

        sigma2_old = float(np.sum(resid ** 2) / (n - k))
        self.assertGreater(sigma2_old, sigma2)

    def test_deadtime_and_explicit_deglitch(self):
        """B2-3: Verify both multiplicative and fractional dead-time formulas plus exact removal of wide glitches."""

        E = np.arange(7000.0, 7200.0, 0.5)
        i0 = np.full_like(E, 1000.0)
        ifluor = np.full_like(E, 100.0)
        dt = np.where(np.arange(E.size) < E.size // 2, 2.0, 0.5)
        fs = RawScan(energy=E, i0=i0, ifluor=ifluor, mu=ifluor / i0,
                     dtime=dt, meta={"mode": "fluor"})
        out = athena.apply_deadtime_correction(fs)
        self.assertAlmostEqual(float(out.mu[0]), 0.2, places=12)
        self.assertAlmostEqual(float(out.mu[-1]), 0.2, places=12)
        self.assertAlmostEqual(float(fs.mu[0]), 0.1, places=12,
                               msg="Dead-time correction must not modify input scan in place")
        self.assertTrue(out.meta["deadtime_corrected"])


        g = xafs_io.read_scans([str(LEPIDO)])[0]
        mu2 = np.array(g.mu, dtype=float, copy=True)
        near = np.flatnonzero((g.energy >= 7280.0) & (g.energy <= 7295.0))
        start = int(near[0]) if near.size else int(
            np.argmin(np.abs(g.energy - 7280.0)))
        gi = np.arange(start, min(start + 8, len(g.energy)))
        mu2[gi] += 2.0
        glitched = RawScan(energy=np.array(g.energy, copy=True),
                           mu=mu2, meta=dict(g.meta))

        padded = np.pad(mu2, 2, mode="edge")
        med = np.array([np.median(padded[i:i + 5])
                        for i in range(len(mu2))])
        resid = np.abs(mu2 - med)
        mad = float(np.median(resid)) + 1e-12
        despiked = mu2.copy()
        mask = resid > 3.0 * mad
        despiked[mask] = med[mask]
        remain = float(np.max(np.abs(despiked[gi] - g.mu[gi])))
        self.assertGreater(remain, 1.0,
                           "Automatic despike must not remove an 8-point-wide square wave")
        lo, hi = float(g.energy[gi].min()), float(g.energy[gi].max())
        cleaned, info = athena.deglitch_ranges(glitched, [(lo, hi)])
        self.assertEqual(info["n_removed"], int(gi.size))
        self.assertFalse(np.any((cleaned.energy >= lo)
                                & (cleaned.energy <= hi)))
        with self.assertRaises(XAFSConfigError):
            athena.deglitch_ranges(glitched, [(7000.0, 8000.0)])

    def test_merge_scans_outlier_rejection_and_sigma(self):
        """B6-1: Keep reject_outliers=False bitwise identical to the legacy mean; reject distorted scans via RMS+MAD with ≥ 2-scan floor and propagate σ_μ."""
        files = [LEPIDO.parent / f"Fe_lepidocrocite.{ext}"
                 for ext in ("000", "100", "200")]
        if not all(f.exists() for f in files):
            self.skipTest("Missing lepidocrocite three-scan data")
        scans = xafs_io.read_scans([str(f) for f in files])
        self.assertEqual(len(scans), 3)

        clean = athena.merge_scans(scans)
        self.assertIsNotNone(clean.sigma_mu, "Multi-scan merge did not propagate sigma_mu")
        self.assertEqual(clean.sigma_mu.shape, clean.energy.shape)
        self.assertTrue(np.all(np.isfinite(clean.sigma_mu)))
        self.assertTrue(np.all(np.asarray(clean.sigma_mu) >= 0.0))
        legacy = np.array([s.mu for s in scans]).mean(axis=0)
        self.assertTrue(np.array_equal(clean.mu, legacy),
                        "reject_outliers=False changed default merge result")
        self.assertFalse(clean.meta["merge_info"]["reject_outliers"])
        self.assertEqual(clean.meta["merge_info"]["n_kept"], 3)
        self.assertEqual(clean.meta["merge_info"]["rejected_indices"], [])

        bad = xafs_io.read_scans([str(files[0])])[0]
        bad.mu = np.asarray(bad.mu, dtype=float) + 0.15
        merged = athena.merge_scans(scans + [bad], reject_outliers=True)
        info = merged.meta["merge_info"]
        self.assertEqual(info["rejected_indices"], [3],
                         f"Outlier scan was not rejected correctly: {info}")
        self.assertEqual(info["n_kept"], 3)
        self.assertTrue(np.array_equal(merged.mu, clean.mu),
                        "Merged spectrum after outlier rejection differs from clean three-scan merge")
        self.assertIsNotNone(merged.sigma_mu)
        self.assertTrue(np.all(np.asarray(merged.sigma_mu) >= 0.0))


        E = np.arange(7100.0, 7200.0, 0.2)

        def _mk(value):
            return RawScan(energy=E, mu=np.full_like(E, float(value)))

        floored = athena.merge_scans(
            [_mk(0.0), _mk(100.0), _mk(101.0)], reject_outliers=True)
        f_info = floored.meta["merge_info"]
        self.assertEqual(f_info["n_kept"], 2,
                         f"Fallback guard failed: {f_info}")
        self.assertEqual(f_info["rejected_indices"], [0])

    def test_xanes_fluo_self_absorption_restores_whiteline_and_lcf(self):
        """B6-2: Verify Tröger fluorescence self-absorption inversion restores white-line height (< 0.02 error) and LCF weights (0.50 ± 0.02), and clamps safely at grazing 45°/45° geometry."""
        import xafs_lcf

        goe = xafs_pipeline.process_sample(
            [GOETHITE], absorber="Fe", strict=False, verbose=False)
        x = np.asarray(self.lep.norm.energy, dtype=float)
        e0 = float(self.lep.norm.e0)
        y_lep = np.asarray(self.lep.norm.flattened, dtype=float)
        y_goe = np.interp(x, goe.norm.energy, goe.norm.flattened)
        y_true = 0.5 * y_lep + 0.5 * y_goe

        def _norm(y):
            return NormalizedScan(
                energy=np.array(x, copy=True), mu=np.asarray(y, dtype=float),
                mu_norm=np.asarray(y, dtype=float),
                pre_edge_line=np.zeros_like(x), edge_step=1.0,
                plateau=1.0, e0=e0, flattened=np.asarray(y, dtype=float))


        dummy = _norm(np.ones_like(x))
        _, info0 = athena.fluo_xanes_self_absorption(
            dummy, "Fe2O3", "Fe", "K", "Ka", 100.0, 5.24, 45.0, 20.0)
        alpha = float(info0["alpha"])
        self.assertGreater(alpha, 0.3)

        y_att = (alpha + 1.0) * y_true / (alpha + y_true)
        drop = 1.0 - float(np.max(y_att)) / float(np.max(y_true))
        self.assertGreater(drop, 0.15,
                           f"Forward white-line compression only {100 * drop:.1f}% (<15%); "
                           f"test did not cover concentrated self-absorption case")

        norm_att = _norm(y_att)
        corr, info = athena.fluo_xanes_self_absorption(
            norm_att, "Fe2O3", "Fe", "K", "Ka", 100.0, 5.24, 45.0, 20.0)
        self.assertTrue(info["reliable"], info.get("warning"))
        self.assertEqual(info["clamped_points"], 0)
        self.assertAlmostEqual(info["alpha"], alpha, places=9)
        wl_err = abs(float(np.max(corr.flattened)) - float(np.max(y_true)))
        self.assertLess(wl_err, 0.02,
                        f"White-line recovery error {wl_err:.4f} >=0.02")

        self.assertLess(float(np.max(np.abs(
            np.asarray(norm_att.flattened) - y_att))), 1e-12)

        xr = x - e0
        standards = {"lepido": (xr, y_lep), "goethite": (xr, y_goe)}
        r_att = xafs_lcf.run_lcf(xr, y_att, standards, -10.0, 60.0)
        r_cor = xafs_lcf.run_lcf(xr, corr.flattened, standards, -10.0, 60.0)
        for name in ("lepido", "goethite"):
            self.assertLess(abs(r_cor["weights"][name] - 0.5), 0.02,
                            f"Corrected {name} weight "
                            f"{r_cor['weights'][name]:.4f} deviates from 0.50 by more than 0.02")
        self.assertGreater(r_att["r_factor"], 10.0 * r_cor["r_factor"],
                           f"LCF R-factor did not drop by >10x: "
                           f"{r_att['r_factor']:.4g} → "
                           f"{r_cor['r_factor']:.4g}")


        _, info45 = athena.fluo_xanes_self_absorption(
            dummy, "Fe2O3", "Fe", "K", "Ka", 100.0, 5.24, 45.0, 45.0)
        alpha45 = float(info45["alpha"])
        y_att45 = (alpha45 + 1.0) * y_true / (alpha45 + y_true)
        corr45, guard = athena.fluo_xanes_self_absorption(
            _norm(y_att45), "Fe2O3", "Fe", "K", "Ka",
            100.0, 5.24, 45.0, 45.0)
        self.assertFalse(guard["reliable"],
                         "Denominator clamp at 45/45 degrees did not trigger reliable=False")
        self.assertGreater(guard["clamped_points"], 0)
        self.assertTrue(np.all(np.isfinite(corr45.flattened)))

    def test_pre_edge_voigt_deconvolution_and_centroid(self):
        """B6-3: Deconvolve dual Pseudo-Voigt pre-edge peaks over the main-edge tail (n_peaks=2, centroid error < 0.15 eV, centers < 0.20 eV) and export pre_edge_centroid."""
        E = np.linspace(7090.0, 7160.0, 701)
        E0 = 7125.0

        def _pv(energy, area, center, gamma, eta):

            xx = energy - center
            lor = (gamma / np.pi) / (xx ** 2 + gamma ** 2)
            gau = (np.sqrt(np.log(2.0)) / (gamma * np.sqrt(np.pi))
                   * np.exp(-np.log(2.0) * (xx / gamma) ** 2))
            return area * (eta * lor + (1.0 - eta) * gau)

        y = (0.02 + 1.5 / ((E - (E0 + 2.0)) ** 2 + 3.0 ** 2)
             + _pv(E, 0.08, 7113.0, 0.7, 0.5)
             + _pv(E, 0.16, 7114.6, 0.7, 0.5))
        norm = NormalizedScan(
            energy=E, mu=y, mu_norm=y, pre_edge_line=np.zeros_like(E),
            edge_step=1.0, plateau=1.0, e0=E0, flattened=y)
        res = athena.fit_pre_edge_peaks(norm)
        self.assertEqual(res["n_peaks"], 2,
                         f"Doublet not identified: n_peaks={res['n_peaks']}")
        centroid_true = (0.08 * 7113.0 + 0.16 * 7114.6) / 0.24
        self.assertLess(abs(res["centroid_energy"] - centroid_true), 0.15,
                        f"Centroid {res['centroid_energy']:.4f} vs true "
                        f"{centroid_true:.4f}")
        centers = sorted(p["center"] for p in res["peaks"])
        self.assertLess(abs(centers[0] - 7113.0), 0.20,
                        f"Subpeak 1 centre {centers[0]:.4f} vs 7113.0")
        self.assertLess(abs(centers[1] - 7114.6), 0.20,
                        f"Subpeak 2 centre {centers[1]:.4f} vs 7114.6")
        self.assertLess(res["r_factor"], 0.05)
        self.assertAlmostEqual(
            res["total_area"], sum(p["area"] for p in res["peaks"]),
            places=12)


        self.assertIn("pre_edge_centroid", self.lep.xanes_features)
        self.assertIn("pre_edge_n_peaks", self.lep.xanes_features)
        st = {"chi_k": self.lep.chi_k, "r1": self.lep.r1,
              "wt": self.lep.wt, "norm": self.lep.norm,
              "e0": self.lep.e0["e0_sample"], "rbkg": self.lep.rbkg,
              "xanes_features": self.lep.xanes_features}
        with tempfile.TemporaryDirectory() as tmp:
            rows = xafs_report.export_indicators_single(
                st, None, Path(tmp), "pe", "Fe2O3", "Fe K", 0.803, [])
            names = [r[0] for r in rows]
            self.assertIn("pre_edge_centroid", names)
            self.assertIn("pre_edge_n_peaks", names)

    def test_sigma_mu_export_and_high_k_snr_gate(self):
        """#48 B9-2: Export σ_μ as column 4 of _mu.dat, verify k_snr2 drops monotonically with noise, and return None with reason when σ_μ is absent."""
        import run_xafs

        files = [LEPIDO, LEPIDO.with_suffix(".100"),
                 LEPIDO.with_suffix(".200")]
        for f in files:
            self.assertTrue(f.is_file(), f"Missing test scan {f}")
        with tempfile.TemporaryDirectory() as tmp:
            res = run_xafs.process_sample(
                [str(f) for f in files], Path(tmp), absorber="Fe",
                strict=False, verbose=False)
            self.assertIsNotNone(res.merged.sigma_mu,
                                 "Three-scan merge did not retain sigma_mu")
            mu_path = Path(tmp) / f"{res.stem}_mu.dat"
            lines = mu_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("sigma_mu", lines[1])
            self.assertEqual(len(lines[2].split()), 4,
                             "_mu.dat is not four columns (E, mu, mu_norm, sigma_mu)")

        ck = res.chi_k
        edge = abs(float(res.norm.edge_step))
        k_snr2 = []
        for scale in (1e-3, 3e-3, 1e-2, 3e-2):
            out = athena.high_k_snr(
                ck, sigma_mu=np.full_like(ck.k, scale * edge),
                edge_step=res.norm.edge_step, kweight=2)
            self.assertIsNotNone(out["k_snr2"],
                                 f"Noise scale={scale} did not provide k_snr2")
            k_snr2.append(out["k_snr2"])
        for hi_noise, lo_noise in zip(k_snr2[1:], k_snr2[:-1]):
            self.assertLess(hi_noise, lo_noise - 0.2,
                            f"k_snr2 did not decrease monotonically with noise: {k_snr2}")
        none = athena.high_k_snr(ck)
        self.assertIsNone(none["k_snr2"])
        self.assertIn("sigma_mu", none["reason"])
        self.assertIsNotNone(res.snr["k_snr2"])

    def test_mback_short_window_normalization(self):
        """#51 B10-1: Recover Fe K edge_step within 3% on a short 60–150 eV post-edge window using MBACK where quadratic normalization fails; reject a ≤ 0 cleanly."""
        from xraydb import mu_elam

        energy = np.linspace(6900.0, 7280.0, 650)
        mu = (1.7 * mu_elam("Fe", energy)
              + 0.02 * (energy - 7112.0) + 0.3)
        scan = RawScan(energy=energy, mu=mu, meta={})
        truth = 1.7 * (mu_elam("Fe", 7162.0) - mu_elam("Fe", 7062.0))
        mback = athena.normalize_mback(
            scan, 7112.0, "Fe", post_window=(60.0, 150.0))
        rel = abs(mback.edge_step - truth) / truth
        self.assertLess(rel, 0.03,
                        f"MBACK edge_step relative error {rel:.3e} >=3%")
        self.assertAlmostEqual(mback.edge_step, truth, places=8)
        self.assertTrue(np.isfinite(mback.plateau))
        self.assertEqual(mback.engine, "mback")
        self.assertEqual(mback.mback["element"], "Fe")
        self.assertGreater(mback.mback["a"], 0.0)

        trad = athena.normalize_absorption(
            scan, 7112.0, post_window=(60.0, 150.0))
        trad_rel = abs(trad.edge_step - truth) / truth
        self.assertGreater(trad_rel, 0.01,
                           "Traditional short-window normalization should not be more accurate than MBACK")
        self.assertGreater(trad_rel, 5.0 * rel)
        self.assertFalse(np.isfinite(trad.plateau))

        negative = RawScan(
            energy=energy,
            mu=-1.7 * mu_elam("Fe", energy) + 0.02 * (energy - 7112.0) + 0.3,
            meta={})
        with self.assertRaises(XAFSError):
            athena.normalize_mback(
                negative, 7112.0, "Fe", post_window=(60.0, 150.0))

    def test_autobk_chi_std_prior_and_clamp(self):
        """#52 B10-1: Verify AUTOBK chi_std prior cuts low-R (< 1.2 Å) leakage by > 50% and raises XAFSConfigError on mismatched lengths."""
        motif = [m for m in structure_lib.load_library("Fe")
                 if m.id == "lepidocrocite"][0]
        cache = structure_lib.ensure_feff(motif, edge="K")
        first = None
        for f in sorted(cache.glob("feff*.dat")):
            p = artemis.load_feff_path(f)
            if int(getattr(p, "nleg", 2)) == 2:
                if first is None or p.reff < first[1].reff:
                    first = (f, p)
        datfile = first[0]
        k = np.arange(0.0, 15.0, 0.05)
        p = artemis.load_feff_path(datfile)
        p.degen = 6.0
        artemis.set_path_parameters(
            p, s02=0.803, delta_r=0.0, sigma2=0.004, delta_e0=0.0)
        true_chi = artemis.exafs_model_k([p], k)
        rng = np.random.default_rng(3)
        leak = 0.03 * np.sin(2.0 * 0.7 * k + 0.4)
        noise = rng.normal(0.0, 0.002, k.size)
        mu = 1.0 + true_chi + leak + noise
        energy = 7112.0 + k ** 2 / K2
        norm = NormalizedScan(
            energy=energy, mu=mu, mu_norm=mu,
            pre_edge_line=np.zeros_like(mu), edge_step=1.0,
            plateau=1.0, e0=7112.0, flattened=mu.copy())

        trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        ft_true = athena.ft_to_r_space(k, true_chi, None, 3.0, 12.0, 2)
        r_mask = (ft_true.r >= 0.2) & (ft_true.r < 1.2)

        def low_r_leak(chi_k):
            ft = athena.ft_to_r_space(
                chi_k.k, chi_k.chi, None, 3.0, 12.0, 2)
            re = np.interp(ft_true.r, ft.r, ft.chi_r.real)
            im = np.interp(ft_true.r, ft.r, ft.chi_r.imag)
            diff = (re + 1j * im) - ft_true.chi_r
            return float(trap(np.abs(diff[r_mask]), ft_true.r[r_mask]))

        plain = athena.extract_chi_k(norm, rbkg=1.2, kweight=2)
        with_std = athena.extract_chi_k(
            norm, rbkg=1.2, kweight=2, chi_std=true_chi, k_std=k)
        leak_plain = low_r_leak(plain)
        leak_std = low_r_leak(with_std)
        self.assertTrue(with_std.chi_std_used,
                        "chi_std was not recorded as used")
        self.assertLess(leak_std, 0.5 * leak_plain,
                        f"Low-R leakage did not decrease: plain={leak_plain:.4f}, "
                        f"std={leak_std:.4f}")

        clamped = athena.extract_chi_k(
            norm, rbkg=1.2, kweight=2, clamp_lo=0.1, clamp_hi=0.1)
        self.assertAlmostEqual(clamped.clamp_lo, 0.1)
        self.assertAlmostEqual(clamped.clamp_hi, 0.1)
        self.assertTrue(np.all(np.isfinite(clamped.chi)))
        self.assertFalse(np.array_equal(clamped.chi, plain.chi),
                         "clamp_lo/hi did not change AUTOBK solution")

        with self.assertRaises(XAFSConfigError):
            athena.extract_chi_k(
                norm, rbkg=1.2, chi_std=np.ones(10), k_std=np.arange(9.0))
        with self.assertRaises(XAFSConfigError):
            athena.extract_chi_k(
                norm, rbkg=1.2, chi_std=np.ones(20))

    def test_pca_target_transform_spoil_and_mcr_als(self):
        """#53 B10-2: Confirm SPOIL < 3 for true endmembers vs > 6 for random spectra, and MCR-ALS recovers component spectra (r > 0.99) and concentrations (RMSE < 0.02)."""
        import xafs_lcf

        x = np.linspace(0.0, 10.0, 400)

        def g(c, w):
            return np.exp(-0.5 * ((x - c) / w) ** 2)

        e1 = g(2.0, 0.35) + 0.10 * g(4.0, 0.6)
        e2 = g(5.0, 0.55) + 0.15 * g(7.5, 0.5)
        e3 = g(8.0, 0.40) + 0.20 * g(3.0, 0.4)
        truth = np.vstack([e1, e2, e3])
        weights = np.array([
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.3, 0.2, 0.5],
            [0.6, 0.1, 0.3], [0.15, 0.15, 0.7], [0.25, 0.55, 0.2]])
        rng = np.random.default_rng(11)
        scale = float(np.max(truth))
        specs = [(f"s{i}", x, weights[i] @ truth
                  + rng.normal(0.0, 0.005 * scale, x.size))
                 for i in range(len(weights))]
        pca = xafs_lcf.run_pca(specs, 0.0, 10.0)
        self.assertEqual(pca["x"].shape, x.shape)
        self.assertEqual(np.asarray(pca["components"]).shape,
                         (x.size, len(weights)))
        tt = xafs_lcf.target_transform(
            pca, [("true1", x, e1), ("true2", x, e2),
                  ("true3", x, e3),
                  ("rand", x, rng.normal(0.0, 1.0, x.size))],
            n_components=3)
        for name in ("true1", "true2", "true3"):
            self.assertLess(tt[name]["spoils"], 3.0,
                            f"{name} SPOIL={tt[name]['spoils']:.3f} ≥3")
            self.assertEqual(tt[name]["rating"], "good")
        self.assertGreater(tt["rand"]["spoils"], 6.0,
                           f"Random-spectrum SPOIL={tt['rand']['spoils']:.3f} <=6")

        mcr = xafs_lcf.mcr_als(
            specs, 3, max_iter=1500, tol=1e-10, closure=True)
        self.assertTrue(mcr["converged"], "MCR-ALS did not converge")
        self.assertLess(mcr["r_factor"], 0.03)
        comp = np.asarray(mcr["components"])
        conc = np.asarray(mcr["concentrations"])
        self.assertEqual(comp.shape, (x.size, 3))
        self.assertEqual(conc.shape, (3, len(weights)))

        perm = []
        for i in range(3):
            candidates = [j for j in range(3) if j not in perm]
            cors = [abs(np.corrcoef(comp[:, i], truth[j])[0, 1])
                    for j in candidates]
            perm.append(candidates[int(np.argmax(cors))])
        for i, j in enumerate(perm):
            corr = abs(np.corrcoef(comp[:, i], truth[j])[0, 1])
            self.assertGreater(corr, 0.99,
                               f"Component {i} correlation with truth {j} is {corr:.4f} <=0.99")
        rmse = float(np.sqrt(np.mean(
            (conc[perm, :] - weights.T) ** 2)))
        self.assertLess(rmse, 0.02, f"Concentration RMSE={rmse:.4f} >=0.02")

    def test_multi_edge_e0_groups_and_aic_bic(self):
        """#59 B12-1: Split K/L3 ΔE0 slots under share_e0='auto' (recovering within 0.5 eV) and verify BIC penalizes extra parameters more strongly than AIC."""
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
        datasets = []
        for group, e0_true in (("K", 2.0), ("L3", -6.0)):
            p = artemis.load_feff_path(datfile)
            p.degen = 6.0
            artemis.set_path_parameters(
                p, s02=1.0, delta_r=-0.02, sigma2=0.004,
                delta_e0=e0_true)
            chi = artemis.exafs_model_k([p], k)
            ck = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                      mu_norm=np.ones_like(k), rbkg=1.0)
            ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
            datasets.append({
                "name": group, "chi_k": ck, "ft": ft,
                "datfiles": [str(datfile)], "rmin": 1.2, "rmax": 2.4,
                "kmin": 3.0, "kmax": 12.0, "kweight": 2, "s02": 1.0,
                "vary_n": False, "path_degen": [6.0],
                "path_labels": ["Fe-O"], "edge_group": group})

        auto = artemis.fit_multi_datasets(datasets, share_e0="auto")
        shared = artemis.fit_multi_datasets(datasets, share_e0=True)
        self.assertEqual(auto["e0_groups"], ["K", "L3"])
        self.assertEqual(shared["e0_groups"], ["global"])
        self.assertEqual(auto["n_variables_total"],
                         shared["n_variables_total"] + 1)
        self.assertAlmostEqual(auto["datasets"][0].delta_e0, 2.0, places=6)
        self.assertAlmostEqual(auto["datasets"][1].delta_e0, -6.0, places=6)
        self.assertLess(abs(auto["datasets"][0].delta_e0 - 2.0), 0.5)
        self.assertLess(abs(auto["datasets"][1].delta_e0 + 6.0), 0.5)
        self.assertLess(auto["global_r_factor"], 1e-6)
        self.assertGreater(shared["global_r_factor"], 0.01)

        for key in ("aic", "bic", "global_aic", "global_bic"):
            self.assertTrue(np.isfinite(auto[key]), f"auto {key} is non-finite")
            self.assertTrue(np.isfinite(shared[key]),
                            f"shared {key} is non-finite")
        for fit in auto["datasets"] + shared["datasets"]:
            self.assertTrue(np.isfinite(fit.aic))
            self.assertTrue(np.isfinite(fit.bic))
            self.assertAlmostEqual(
                fit.bic - fit.aic,
                fit.n_variables * (np.log(max(fit.n_independent, 1.0)) - 2.0),
                places=8)
        self.assertGreater(auto["global_bic"], auto["global_aic"])
        self.assertGreater(shared["global_bic"], shared["global_aic"])

        aic_gain = shared["aic"] - auto["aic"]
        bic_gain = shared["bic"] - auto["bic"]
        self.assertGreater(aic_gain, bic_gain,
                           "BIC did not penalize multi-parameter model more heavily")

    def test_counterexample_xanes_self_absorption_thickness(self):
        """Counterexample (Review item 2): route XANES fluorescence self-absorption by real optical thickness τ = d·μ_a/sinφ (thin identity, intermediate numerical, thick Tröger)."""
        E = np.arange(7000.0, 7300.0, 1.0)
        e0 = 7123.0

        y_true = (0.5 * (1 + np.tanh((E - e0) / 3.0))
                  + 0.45 * np.exp(-((E - (e0 + 6)) / 10.0) ** 2))
        m = E >= e0 - 15.0
        args = ("Fe2O3", "Fe", "K", "Ka")
        geom = (45.0, 20.0)

        def _norm(y, es=1.0):
            return NormalizedScan(
                energy=np.array(E, copy=True), mu=np.asarray(y, float),
                mu_norm=np.asarray(y, float),
                pre_edge_line=np.zeros_like(E), edge_step=es,
                plateau=1.0, e0=e0, flattened=np.asarray(y, float))

        def _forward(y, th):


            _, ii = athena.fluo_xanes_self_absorption(
                _norm(np.ones_like(E)), *args, th, 5.24, *geom)
            a = ii["alpha"]
            tau = ii["optical_thickness_tau"]
            ya = ((a + 1.0) * y / (a + y)
                  * (-np.expm1(-tau * (a + y)))
                  / (-np.expm1(-tau * (a + 1.0))))
            return ya, ii


        y_att_thin, ii_thin = _forward(y_true, 1e-7)
        self.assertLess(float(np.max(np.abs(y_att_thin - y_true))), 1e-4)
        corr_thin, info_thin = athena.fluo_xanes_self_absorption(
            _norm(y_att_thin), *args, 1e-7, 5.24, *geom)
        self.assertEqual(info_thin["thickness_regime"], "thin")
        self.assertTrue(info_thin["thin_limit_no_correction"])
        self.assertTrue(np.array_equal(corr_thin.flattened, y_att_thin))


        y_att_01, _ = _forward(y_true, 0.01)
        corr_01, _ = athena.fluo_xanes_self_absorption(
            _norm(y_att_01), *args, 0.01, 5.24, *geom)
        self.assertLess(
            float(np.max(np.abs(corr_01.flattened - y_att_01))), 0.01)


        y_att_20, ii_20 = _forward(y_true, 20.0)
        self.assertEqual(ii_20["thickness_regime"], "mid")
        comp20 = 1.0 - float(np.max(y_att_20)) / float(np.max(y_true))
        self.assertGreater(comp20, 0.10)
        corr_20, info_20 = athena.fluo_xanes_self_absorption(
            _norm(y_att_20), *args, 20.0, 5.24, *geom)
        self.assertTrue(info_20["reliable"], info_20.get("warning"))
        self.assertEqual(info_20["clamped_points"], 0)
        self.assertLess(
            float(np.max(np.abs(corr_20.flattened[m] - y_true[m]))), 0.02)


        y_att_5, ii_5 = _forward(y_true, 5.0)
        y_att_40, ii_40 = _forward(y_true, 40.0)
        comp5 = 1.0 - float(np.max(y_att_5)) / float(np.max(y_true))
        comp40 = 1.0 - float(np.max(y_att_40)) / float(np.max(y_true))
        self.assertLess(comp5, comp20)
        self.assertLess(comp20, comp40)
        self.assertAlmostEqual(
            ii_40["optical_thickness_tau"] / ii_5["optical_thickness_tau"],
            8.0, places=6)
        _, ii_100 = athena.fluo_xanes_self_absorption(
            _norm(np.ones_like(E)), *args, 100.0, 5.24, *geom)
        self.assertEqual(ii_100["thickness_regime"], "thick")



        cA, _ = athena.fluo_xanes_self_absorption(
            _norm(y_att_20, 1.0), *args, 20.0, 5.24, *geom)
        cB, _ = athena.fluo_xanes_self_absorption(
            _norm(y_att_20, 2.5), *args, 20.0, 5.24, *geom)
        self.assertTrue(np.array_equal(cA.flattened, cB.flattened))

    def test_counterexample_merge_preserves_mode_and_channels(self):
        """Counterexample (Review item 12): preserve measurement mode and aligned channel provenance across merge_scans while averaging μ directly and clearing dtime."""
        E = np.arange(7000.0, 7300.0, 2.0)
        mu1 = 0.5 * (1 + np.tanh((E - 7125.0) / 4.0)) + 0.2
        mu2 = mu1 + 0.05
        i0_1 = 1e5 * np.ones_like(E)
        i0_2 = 0.9e5 * np.ones_like(E)
        if1 = i0_1 * mu1
        if2 = i0_2 * mu2
        s1 = RawScan(energy=E, i0=i0_1, ifluor=if1, mu=mu1,
                     meta={"mode": "fluor"})
        s2 = RawScan(energy=E, i0=i0_2, ifluor=if2, mu=mu2,
                     meta={"mode": "fluor"})
        merged = athena.merge_scans([s1, s2])


        legacy = np.array([mu1, mu2]).mean(axis=0)
        self.assertTrue(np.array_equal(merged.mu, legacy))

        self.assertEqual(merged.meta["mode"], "fluor")
        self.assertIsNotNone(merged.ifluor)
        self.assertTrue(np.allclose(merged.ifluor, (if1 + if2) / 2.0, rtol=1e-12))
        self.assertTrue(np.allclose(merged.i0, (i0_1 + i0_2) / 2.0, rtol=1e-12))

        mc = merged.meta["merge_channels"]
        self.assertTrue(mc["mode_consistent"])
        self.assertIn("ifluor", mc["averaged"])
        self.assertTrue(mc["mu_is_mean_of_per_scan_mu"])

        self.assertIsNone(merged.dtime)

        self.assertTrue(merged.ifluor is not None and merged.it is None)


        one = athena.merge_scans([s1])
        self.assertTrue(np.array_equal(one.ifluor, if1))
        self.assertTrue(np.array_equal(one.i0, i0_1))
        self.assertTrue(np.array_equal(one.mu, mu1))


        s3 = RawScan(energy=E, i0=i0_1, mu=mu1, meta={"mode": "fluor"})
        partial = athena.merge_scans([s1, s3])
        self.assertIsNone(partial.ifluor)
        self.assertIsNotNone(partial.i0)
        self.assertNotIn("ifluor", partial.meta["merge_channels"]["averaged"])


        bad = RawScan(energy=E, i0=i0_1, ifluor=if1 * 5.0, mu=mu1 + 0.5,
                      meta={"mode": "fluor"})
        rej = athena.merge_scans([s1, s2, bad], reject_outliers=True)
        self.assertEqual(rej.meta["merge_info"]["rejected_indices"], [2])
        self.assertTrue(np.allclose(rej.ifluor, (if1 + if2) / 2.0, rtol=1e-12))


        s_trans = RawScan(energy=E, i0=i0_1, it=i0_1 * np.exp(-mu1), mu=mu1,
                          meta={"mode": "trans"})
        het = athena.merge_scans([s1, s_trans])
        self.assertFalse(het.meta["merge_channels"]["mode_consistent"])
        self.assertIn("warning", het.meta["merge_channels"])

    def test_xanes_exafs_cross_check_warning_only(self):
        """#121 T8: Emit warnings on white-line, edge-step, or normalization anomalies without altering cn_reliable."""
        from types import SimpleNamespace

        norm = SimpleNamespace(plateau=0.70, edge_step=0.01, e0=7112.0)
        res = SimpleNamespace(
            norm=norm,
            xanes_features={"e0_jump_risk": True},
            absorber_symbol="Fe",
            fit=None)
        fit_out = {
            "mode": "l1_first_shell", "cn_reliable": True,
            "l1": {"N": 10.0, "R": 2.5},
            "self_absorption": {"risk": "high", "note": "thick fluorescence sample"}}
        wl = {"reliable": True, "white_line_area_norm": 0.2,
              "whiteline_peak_height": 0.1,
              "white_line_energy": 7125.0, "note": ""}
        cc = xafs_fit.xanes_exafs_cross_check(res, fit_out, white_line=wl)
        codes = {w["code"] for w in cc["warnings"]}
        self.assertIn("normalization_plateau_out_of_range", codes)
        self.assertIn("edge_step_weak", codes)
        self.assertIn("e0_jump_risk", codes)
        self.assertIn("high_cn_low_white_line", codes)
        self.assertIn("self_absorption_risk", codes)
        self.assertFalse(cc["affects_cn_reliable"])
        self.assertTrue(fit_out["cn_reliable"])


        clean_norm = SimpleNamespace(plateau=1.0, edge_step=1.0,
                                     e0=11564.0)
        clean_res = SimpleNamespace(
            norm=clean_norm, xanes_features={"e0_jump_risk": False},
            absorber_symbol="Pt", fit=None)
        clean_fit = {"mode": "l1_first_shell", "cn_reliable": True,
                     "l1": {"N": 10.0, "R": 2.5}}
        clean_wl = {"reliable": True, "white_line_area_norm": 0.2,
                    "whiteline_peak_height": 0.1,
                    "white_line_energy": 11570.0, "note": ""}
        cc2 = xafs_fit.xanes_exafs_cross_check(
            clean_res, clean_fit, white_line=clean_wl)
        self.assertEqual(cc2["warnings"], [])
        self.assertEqual(cc2["status"], "ok")
        self.assertEqual(
            cc2["checks"]["cn_white_line_contrast"]["status"],
            "unavailable")

    def test_p6_2_edge_entry_alignments(self):
        """#130 P6.2: Verify frac:(x,y,z) absorber site specs, P1b/P5 config-key mirroring, XDI element fallback, and report exception branches."""
        import json
        import run_xafs
        from xafs_core import XAFSConfigError


        pr = phase_resolver.resolve_phase(
            "Ru", phase_id="COD:9007541", absorber_site="frac:(0,0,0)",
            offline=True)
        self.assertEqual(pr.status, "resolved")
        self.assertIsNotNone(pr.structure_model)
        self.assertEqual(pr.structure_model.absorber_site, "frac:(0,0,0)")
        gate = cif_gate.gate_cif(
            pr.selected.cif_path, "Ru",
            absorber_site=pr.absorber_site, kmin=3.0, kmax=12.0)
        self.assertTrue(gate.ok, gate.reason)
        motif = xafs_fit._site_motif_from_model(pr.structure_model)
        self.assertGreaterEqual(len(motif.sites), 2)
        self.assertGreaterEqual(len(motif.shell_expect), 1)


        pr_bad = phase_resolver.resolve_phase(
            "Ru", phase_id="COD:9007541", absorber_site="frac:(a,b,c)",
            offline=True)
        self.assertIsNone(pr_bad.structure_model)
        self.assertIn("Invalid fractional coordinates", pr_bad.reason)


        for k in ("s02_from_t5", "xanes_cross_check", "phase_cif",
                  "phase_id", "phase", "phase_index", "phase_pack",
                  "absorber_site", "offline"):
            self.assertIn(k, xafs_config.DEFAULTS)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "p62.json"
            cfg_path.write_text(json.dumps({
                "s02_from_t5": True,
                "xanes_cross_check": True,
                "phase_cif": "a.cif,b.cif",
                "phase_id": "COD:9007541",
                "absorber_site": "all",
                "offline": True,
            }), encoding="utf-8")
            loaded = xafs_config.load_config(cfg_path)
            base_kw = {k: v for k, v in xafs_config.DEFAULTS.items()
                       if k not in ("self_absorption", "batch")}
            merged = xafs_config.apply_config_to_kwargs(loaded, base_kw)
        self.assertTrue(merged["s02_from_t5"])
        self.assertTrue(merged["xanes_cross_check"])
        self.assertEqual(merged["phase_cif"], ["a.cif", "b.cif"])
        self.assertEqual(merged["phase_id"], "COD:9007541")
        self.assertEqual(merged["absorber_site"], "all")
        self.assertTrue(merged["offline"])


        fe_xdi = ROOT / "data" / "bmm_standards" / "Data" / "Fe" / "Fe-Lepidocrocite.xdi"
        with tempfile.TemporaryDirectory() as tmp:
            res = run_xafs.process_sample(
                [str(fe_xdi)], tmp, absorber=None, strict=False,
                identify=True, fit=True, formal_cn=True,
                phase_id="COD:1011240", offline=True, verbose=False)
            self.assertEqual(res.absorber_symbol, "Fe")
            self.assertIsNotNone(res.fit.get("formal_cn"))
            self.assertNotEqual(res.fit["cn_status"], "no_cif")


    def test_unit2_counterexamples_edge_guards(self):
        """Unit 2 boundary counterexamples: small positive finite thickness, deglitch sigma_mu handling, NaN interception, and unsorted target-transform inputs."""
        import xafs_lcf


        E = np.arange(7000.0, 7200.0, 2.0)
        e0 = 7123.0
        y = np.where(E >= e0, 1.0, 1e-13)
        norm = NormalizedScan(
            energy=E, mu=y, mu_norm=y,
            pre_edge_line=np.zeros_like(E), edge_step=1.0,
            plateau=1.0, e0=e0, flattened=y.copy())
        corr, info = athena.fluo_xanes_self_absorption(
            norm, "Fe2O3", "Fe", "K", "Ka", 20.0, 5.24, 45.0, 20.0)
        self.assertEqual(info["thickness_regime"], "mid")
        self.assertTrue(np.all(np.isfinite(corr.flattened)))


        sig = np.full_like(E, 0.01)
        scan = RawScan(
            energy=E, mu=y, sigma_mu=sig, dtime=None,
            meta={"mode": "fluor", "deadtime_corrected": True})
        cleaned, _ = athena.deglitch_ranges(scan, [(7150.0, 7156.0)])
        self.assertEqual(cleaned.sigma_mu.shape, cleaned.energy.shape)
        dt_out = athena.apply_deadtime_correction(cleaned)
        self.assertTrue(dt_out.meta["deadtime_corrected"])


        k = np.arange(0.0, 14.0, 0.05)
        chi_bad = np.sin(2.0 * 1.5 * k)
        chi_bad[50] = np.nan
        with self.assertRaises(XAFSError):
            athena.ft_to_r_space(k, chi_bad, None, 3.0, 12.0, 2)
        ck_bad = ChiK(k=k, chi=chi_bad, background=np.zeros_like(k),
                      mu_norm=np.zeros_like(k), rbkg=1.2)
        with self.assertRaises(XAFSConfigError):
            larch_wt.continuous_wavelet_transform(ck_bad)


        x = np.linspace(0.0, 10.0, 200)
        e1 = np.exp(-0.5 * ((x - 3.0) / 0.5) ** 2)
        e2 = np.exp(-0.5 * ((x - 7.0) / 0.5) ** 2)
        specs = [(f"m{i}", x, w * e1 + (1.0 - w) * e2)
                 for i, w in enumerate(np.linspace(0.1, 0.9, 5))]
        pca = xafs_lcf.run_pca(specs, 0.0, 10.0)
        tt_asc = xafs_lcf.target_transform(pca, [("c", x, e1)], n_components=2)
        tt_rev = xafs_lcf.target_transform(
            pca, [("c", x[::-1], e1[::-1])], n_components=2)
        self.assertAlmostEqual(
            tt_asc["c"]["spoils"], tt_rev["c"]["spoils"], places=12)
