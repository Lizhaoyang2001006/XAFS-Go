# -*- coding: utf-8 -*-
"""Unit 1: IO and configuration foundation (parsing, writing, config, and input contracts).

Split verbatim from regression_test.py with all test bodies and assertions unchanged.
"""
from __future__ import annotations

from tests.fixtures import *  # noqa: F401,F403
from tests.fixtures import Fixtures, _find  # noqa: F401




__file__ = str(ROOT / "regression_test.py")


class IOConfigTests(Fixtures):

    def test_reference_transmission_requires_channel_roles(self):
        from types import SimpleNamespace

        path = _find("bmm_standards/Data/Au/Au-L3-GoldFoil.xdi")
        scan = xafs_io.read_scan(path)
        self.assertIs(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=scan))[0], False)
        raw = path.read_text(encoding="utf-8")
        no_roles = "\n".join(line for line in raw.splitlines()
                             if not line.startswith("# Scan.plot_hint:"))
        with tempfile.TemporaryDirectory() as tmp:
            unknown = Path(tmp) / "unknown_roles.xdi"
            unknown.write_text(no_roles, encoding="utf-8")
            ambiguous = xafs_io.read_scan(unknown)
        self.assertIsNone(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=ambiguous))[0])

    def test_xdac_rejects_corrupt_row_and_xdi_sparse_columns(self):
        from xafs_core import XAFSDataError
        import xafs_io

        # 1) read_xdac: corrupt/non-parseable/inconsistent-column/NaN-Inf numeric rows must raise S1 with file+line
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.060"
            base.write_text(
                "XDAC V1.2 Datafile V1\n"
                "Fe foil\n"
                "E0=7112\n"
                "----------------\n"
                "  7000.0  1000.0  500.0\n"
                "  7010.0  1000.0  480.0\n"
                "  7020.0  1000.0  460.0\n",
                encoding="latin-1",
            )
            # bad numeric token
            bad = Path(tmp) / "bad.060"
            bad.write_text(base.read_text(encoding="latin-1").replace("7010.0", "BAD"), encoding="latin-1")
            with self.assertRaises(XAFSDataError) as ctx:
                xafs_io.read_xdac(bad)
            self.assertIn("bad.060", str(ctx.exception))
            # inconsistent columns
            inc = Path(tmp) / "inc.060"
            inc.write_text(
                "XDAC V1.2 Datafile V1\n"
                "Fe foil\n"
                "E0=7112\n"
                "----------------\n"
                "  7000.0  1000.0  500.0\n"
                "  7010.0  1000.0\n",
                encoding="latin-1",
            )
            with self.assertRaises(XAFSDataError):
                xafs_io.read_xdac(inc)
            # NaN/Inf
            nanf = Path(tmp) / "nan.060"
            nanf.write_text(
                "XDAC V1.2 Datafile V1\n"
                "Fe foil\n"
                "E0=7112\n"
                "----------------\n"
                "  7000.0  1000.0  500.0\n"
                "  7010.0  NaN  480.0\n",
                encoding="latin-1",
            )
            with self.assertRaises(XAFSDataError):
                xafs_io.read_xdac(nanf)

            # normal 01_Fe_foil file still readable
            foil_dir = Path(__file__).resolve().parent / "data" / "tutorial_data" / "01_Fe_foil"
            foil = foil_dir / "fe.060"
            scan = xafs_io.read_xdac(foil)
            self.assertIsNotNone(scan.energy)
            self.assertGreater(len(scan.energy), 10)

        # 2) read_xdi: sparse Column.N positions and xmu+mca mode preservation
        with tempfile.TemporaryDirectory() as tmp:
            sparse = Path(tmp) / "sparse.xdi"
            sparse.write_text(
                "# XDI/1.0\n"
                "# Column.1: energy eV\n"
                "# Column.3: i0\n"
                "# Column.5: it\n"
                "# Column.7: xmu\n"
                "#-----------------\n"
                "7000  999  100  888  50  777  0.693147\n"
                "7010  999  110  888  55  777  0.693147\n"
                "7020  999  120  888  60  777  0.693147\n",
                encoding="utf-8",
            )
            sc = xafs_io.read_xdi(sparse)
            self.assertEqual(sc.meta.get("mode"), "given")
            self.assertTrue(np.allclose(sc.energy, [7000,7010,7020]))
            self.assertTrue(np.allclose(sc.i0, [100,110,120]))
            self.assertTrue(np.allclose(sc.it, [50,55,60]))
            self.assertTrue(np.allclose(sc.mu, [0.693147,0.693147,0.693147]))

            both = Path(tmp) / "both.xdi"
            both.write_text(
                "# XDI/1.0\n"
                "# Column.1: energy eV\n"
                "# Column.2: i0\n"
                "# Column.3: xmu\n"
                "# Column.4: mca1\n"
                "# Column.5: mca2\n"
                "#-----------------\n"
                "7000  100  0.5  10  20\n"
                "7010  100  0.6  11  21\n"
                "7020  100  0.7  12  22\n",
                encoding="utf-8",
            )
            sb = xafs_io.read_xdi(both)
            self.assertEqual(sb.meta.get("mode"), "given")
            self.assertIn("mca", sb.meta)
            self.assertTrue(np.allclose(sb.mu, [0.5,0.6,0.7]))

    def test_xdi_rejects_corrupt_numeric_rows(self):
        from xafs_core import XAFSDataError

        path = _find("bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi")
        lines = path.read_text(encoding="utf-8").splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.strip() and not line.lstrip().startswith("#"))
        original = lines[row_index].split()
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("BAD", "missing", "extra", "NaN"):
                with self.subTest(kind=kind):
                    values = original.copy()
                    if kind == "missing":
                        values.pop()
                    elif kind == "extra":
                        values.append("1")
                    else:
                        values[4] = kind
                    damaged = lines.copy()
                    damaged[row_index] = " ".join(values)
                    target = Path(tmp) / (kind + ".xdi")
                    target.write_text("\n".join(damaged), encoding="utf-8")
                    with self.assertRaises(XAFSDataError) as ctx:
                        xafs_io.read_scan(target)
                    self.assertIn(target.name, str(ctx.exception))
                    self.assertIn(str(row_index + 1), str(ctx.exception))
        valid = xafs_io.read_scan(path)
        self.assertEqual(len(valid), 393)

    def test_given_xmu_transmission_requires_channel_agreement(self):
        from types import SimpleNamespace

        i0 = np.linspace(100.0, 120.0, 20)
        it = i0 * np.exp(-np.linspace(0.3, 1.5, 20))
        mu = np.log(i0 / it)

        def classify(values, incident=i0, transmitted=it, fluor=None,
                     mode="given"):
            merged = SimpleNamespace(
                meta={"mode": mode}, i0=incident, it=transmitted,
                ifluor=fluor, mu=values)
            return xafs_fit.classify_fluorescence_scan(
                SimpleNamespace(merged=merged))[0]

        self.assertIs(classify(np.round(mu, 6)), False)
        self.assertIsNone(classify(mu + 0.01))
        self.assertIsNone(classify(mu, incident=None))
        self.assertIsNone(classify(mu, transmitted=None))
        self.assertIsNone(classify(mu, incident=-i0))
        self.assertIsNone(classify(mu[:-1]))
        self.assertIsNone(classify(np.full_like(mu, np.nan)))
        self.assertIs(classify(mu, mode="fluor"), True)
        self.assertIs(classify(mu, mode="trans"), False)
        self.assertIsNone(classify(mu, incident=None, mode="trans"))
        self.assertIsNone(classify(mu + 0.01, mode="trans"))
        self.assertIs(classify(mu, transmitted=None, fluor=i0 * mu), True)
        self.assertIsNone(classify(mu + 0.01, fluor=i0 * (mu + 0.01)))

        first = SimpleNamespace(meta={"mode": "given"}, i0=i0, it=it, mu=mu)
        second = SimpleNamespace(meta={"mode": "given"}, i0=2 * i0,
                                 it=2 * it * np.exp(-0.2), mu=mu + 0.2)
        merged = SimpleNamespace(meta={"mode": "given"}, i0=1.5 * i0,
                                 it=(it + second.it) / 2, mu=mu + 0.1,
                                 ifluor=None)
        self.assertIs(xafs_fit.classify_fluorescence_scan(SimpleNamespace(
            merged=merged, scans=[first, second]))[0], False)
        first.mu = mu - 0.1
        second.mu = mu + 0.1
        merged.i0, merged.it, merged.mu = i0, it, mu
        self.assertIsNone(xafs_fit.classify_fluorescence_scan(SimpleNamespace(
            merged=merged, scans=[first, second]))[0])

        scan = xafs_io.read_scan(_find(
            "bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi"))
        self.assertEqual(scan.meta["mode"], "given")
        self.assertIs(xafs_fit.classify_fluorescence_scan(
            SimpleNamespace(merged=scan))[0], False)

    def test_config_rejects_unknown_suffix(self):
        """Raise a clean ValueError for unsupported config file extensions."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.ini"
            p.write_text("kmin: 3.0\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                xafs_config.load_config(p)
            self.assertIn(".ini", str(ctx.exception))
            self.assertIn(".yaml", str(ctx.exception))

    def test_config_file_covers_all_cli_switches(self):
        """#46 B9-1: Verify all 17 Phase I-III config keys apply with CLI > config > default precedence and bvs_restraint in DEFAULTS."""
        import json

        cfg = {
            "deglitch": [[7000.0, 7010.0]],
            "deadtime": True,
            "reject_outlier_scans": True,
            "fit_kweights": "1,2,3",
            "include_ms": True,
            "vary_c3": "first",
            "vary_c4": "all",
            "isotropic_deltar": True,
            "lcf_standards": "a.xdi,b.xdi",
            "shared_sigma2": "all",
            "mback": True,
            "chi_std": "std.dat",
            "clamp_lo": 0.1,
            "clamp_hi": 0.2,
            "fit_space": "q",
            "target_transform": {"spoil_good": 3.0},
            "mcr_als": {"n_components": 3},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            loaded = xafs_config.load_config(path)
            kwargs = {k: (list(v) if isinstance(v, list) else v)
                      for k, v in xafs_config.DEFAULTS.items()}
            kwargs.pop("self_absorption", None)
            kwargs.pop("batch", None)
            merged = xafs_config.apply_config_to_kwargs(loaded, kwargs)

        self.assertEqual(merged["deglitch"], [(7000.0, 7010.0)])
        for key in ("deadtime", "reject_outlier_scans", "include_ms",
                    "isotropic_deltar", "mback"):
            self.assertIs(merged[key], True, f"{key} was not enabled by configuration")
        self.assertEqual(merged["fit_kweights"], (1, 2, 3))
        self.assertEqual(merged["vary_c3"], [0])
        self.assertIs(merged["vary_c4"], True)
        self.assertEqual(merged["lcf_standards"], ["a.xdi", "b.xdi"])
        self.assertEqual(merged["shared_sigma2"], "all")
        self.assertEqual(merged["chi_std"], "std.dat")
        self.assertAlmostEqual(merged["clamp_lo"], 0.1)
        self.assertAlmostEqual(merged["clamp_hi"], 0.2)
        self.assertEqual(merged["fit_space"], "q")
        self.assertEqual(merged["target_transform"], {"spoil_good": 3.0})
        self.assertEqual(merged["mcr_als"], {"n_components": 3})

        self.assertEqual(merged["kmin"], 3.0)
        self.assertEqual(merged["kmax"], 12.0)
        self.assertIs(merged["despike"], xafs_config.DEFAULTS["despike"],
                      "Unconfigured despike must not be overwritten by config merge")
        self.assertIs(merged["despike"], False)
        self.assertIn("bvs_restraint", xafs_config.DEFAULTS)


        merged2 = xafs_config.apply_config_to_kwargs(
            loaded, dict(kwargs, clamp_lo=0.9), explicit={"clamp_lo"})
        self.assertAlmostEqual(merged2["clamp_lo"], 0.9)

    def test_prj_roundtrip_and_multichannel_mca_merge(self):
        """#50 B9-3: Verify gzip-JSON project round-trip and MCA Bragg-spike rejection preserving ≥ 2 channels and exact weighted sum."""
        rng = np.random.default_rng(4)
        energy = np.linspace(7100.0, 7300.0, 201)
        mu = (1.0 + 0.5 / (1.0 + np.exp(-(energy - 7120.0) / 2.0))
              + 0.01 * np.sin(energy / 3.0))
        scan = RawScan(energy=energy, mu=mu, meta={"mode": "trans"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roundtrip.prj"
            xafs_io.write_prj(
                path, {"scans": [scan], "standards": {},
                       "meta": {"created": "test"}})
            self.assertEqual(path.read_bytes()[:2], b"\x1f\x8b",
                             ".prj did not use gzip container")
            out = xafs_io.read_prj(path, as_scans=True)
            got = out["scans"][0]
            self.assertTrue(np.array_equal(got.energy, scan.energy))
            self.assertTrue(np.array_equal(got.mu, scan.mu))
            self.assertEqual(out["meta"], {"created": "test"})


            import json
            plain = Path(tmp) / "plain.prj"
            plain.write_text(json.dumps({
                "xafs_prj": 1,
                "scans": [{"energy": energy.tolist(),
                           "mu": mu.tolist(), "meta": {}}],
                "meta": {}}), encoding="utf-8")
            out2 = xafs_io.read_prj(plain, as_scans=True)
            self.assertTrue(np.array_equal(out2["scans"][0].energy, energy))


            perl = Path(tmp) / "athena.prj"
            perl.write_text("$VAR1 = { 'x' => 1 };", encoding="utf-8")
            with self.assertRaises(XAFSConfigError):
                xafs_io.read_prj(perl)

        n = 600
        base = (1.0 + 0.6 / (1.0 + np.exp(-(np.arange(n) - 300.0) / 12.0))
                + 0.005 * np.sin(np.arange(n) / 9.0))
        channels = (np.tile(base[:, None], (1, 8))
                    + rng.normal(0.0, 0.002, (n, 8)))
        for idx in (2, 6):
            for j in (120, 121, 400):
                channels[j, idx] += 2.5
        summed, info = athena.merge_mca_channels(
            channels, z_threshold=3.5, min_channels=2)
        self.assertEqual(info["rejected"], [2, 6])
        self.assertEqual(info["n_kept"], 6)
        self.assertGreaterEqual(info["n_kept"], 2)
        clean = [i for i in range(8) if i not in info["rejected"]]
        weights = np.asarray(info["weights"], dtype=float)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        ref = np.sum(channels[:, clean] * weights[None, :], axis=1)
        np.testing.assert_allclose(summed, ref, rtol=1e-12, atol=1e-12)

    def test_read_real_athena_perl_prj_fe_standards(self):
        """#67 B16-1: Read repository Fe_standards.prj (4 primary scans by default, 10 with include_derived), match raw .100 points, and reject arbitrary Perl snippets."""
        prj = (ROOT / "data" / "tutorial_data" / "02_Fe_standards" /
               "Fe_standards.prj")
        out = xafs_io.read_prj(prj, as_scans=True)
        self.assertEqual(out["meta"]["source_format"], "athena_perl")
        self.assertEqual(len(out["scans"]), 4)
        labels = [s.meta["label"] for s in out["scans"]]
        for name in ("Fe_lepidocrocite.000", "Fe_lepidocrocite.100",
                     "Fe_lepidocrocite.200", "Fe_pyrite.000"):
            self.assertIn(name, labels)
        derived = xafs_io.read_prj(
            prj, as_scans=True, include_derived=True)
        self.assertEqual(len(derived["scans"]), 10)

        s_prj = [s for s in out["scans"]
                 if s.meta["label"] == "Fe_lepidocrocite.100"][0]
        s_raw = xafs_io.read_scan(
            ROOT / "data" / "tutorial_data" / "02_Fe_standards" /
            "Fe_lepidocrocite.100")
        self.assertEqual(len(s_prj.energy), len(s_raw.energy))
        self.assertEqual(len(s_prj.energy), 462)
        self.assertLess(
            float(np.max(np.abs(s_prj.energy - s_raw.energy))), 1e-4)
        self.assertGreater(
            float(np.corrcoef(s_prj.mu, s_raw.mu)[0, 1]), 0.999999)
        self.assertIsNotNone(s_prj.i0)
        self.assertIsNotNone(s_prj.it)

        with tempfile.TemporaryDirectory() as tmp:
            perl = Path(tmp) / "perl_only.prj"
            perl.write_text("$VAR1 = { 'x' => 1 };", encoding="utf-8")
            with self.assertRaises(XAFSConfigError):
                xafs_io.read_prj(perl)
            with self.assertRaises(XAFSConfigError):
                xafs_io.read_athena_perl_prj(perl, as_scans=True)

    def test_counterexample_config_merge_explicit_cli_precedence(self):
        """Counterexample: never let config values overwrite explicitly passed CLI flags even when the CLI value equals the default."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--kmax", type=float, default=12.0)
        parser.add_argument("--rbkg", type=float, default=1.0)
        parser.add_argument("-k", "--kweight", type=int, default=2)
        parser.add_argument("--strict", action="store_true", default=True)
        parser.add_argument("--absorber", default=None)
        dests = xafs_provenance._cli_dests(
            parser, ["--kmax=12.0", "--rbkg", "0.8", "-k", "3",
                     "--absorber", "Fe"])
        self.assertEqual(dests, {"kmax", "rbkg", "kweight", "absorber"})
        self.assertNotIn("strict", dests)
        self.assertEqual(xafs_provenance._cli_dests(parser, []), set())
        self.assertEqual(
            xafs_provenance._cli_dests(None, ["--kmax=1"]), set())
        self.assertEqual(
            xafs_provenance._cli_dests(parser, ["file.dat", "-"]), set())

    def test_counterexample_s02_config_below_explicit_cli(self):
        """Counterexample (Red Line 1): keep config-sourced s02 below CLI, chemical-state, and T5 overrides, and leave locked elements uncalibrated."""
        import run_xafs
        from types import SimpleNamespace

        args_cli = SimpleNamespace(s02=0.9, _s02_is_config=False,
                                   chemical_state=None, s02_from_t5=False,
                                   absorber="Fe")
        s02, src = run_xafs._resolve_s02_for_paths(args_cli, ["x.dat"])
        self.assertEqual(s02, 0.9)
        self.assertIn("--s02", src)

        args_cfg = SimpleNamespace(s02=0.85, _s02_is_config=True,
                                   chemical_state=None, s02_from_t5=False,
                                   absorber="Fe")
        s02, src = run_xafs._resolve_s02_for_paths(args_cfg, ["x.dat"])
        self.assertEqual(s02, 0.85)
        self.assertEqual(src, "config:s02")

        args_none = SimpleNamespace(s02=None, _s02_is_config=False,
                                    chemical_state=None, s02_from_t5=False,
                                    absorber="Fe")
        s02, src = run_xafs._resolve_s02_for_paths(args_none, ["x.dat"])
        self.assertIsNone(s02)
        self.assertIsNone(src)

        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Zn"), "config:s02"))
        self.assertFalse(get_absorber("Zn").calibrated)

        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Zn"), "chemical_state:Fe2+"))
        self.assertFalse(xafs_fit._s02_calibrated_flag(
            get_absorber("Zn"), "s02_calibration:Fe"))

    def test_counterexample_run_manifest_freshness(self):
        """Counterexample: list only newly written or updated artifacts in run_manifest, excluding stale files and .backup entries."""
        import os
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "old.txt").write_text("stale", encoding="utf-8")
            os.utime(d / "old.txt", (1000, 1000))
            base = xafs_provenance.snapshot_artifacts(d)
            self.assertIn("old.txt", base)
            (d / "new.txt").write_text("fresh", encoding="utf-8")
            (d / "sub").mkdir()
            (d / "sub" / "fig.png").write_text("x", encoding="utf-8")
            (d / ".backup").mkdir()
            (d / ".backup" / "old.txt").write_text("b", encoding="utf-8")
            m = xafs_provenance.build_run_manifest(
                d, base, meta_name="s_meta.json")
            arts = m["artifacts"]
            self.assertNotIn("old.txt", arts)
            self.assertIn("new.txt", arts)
            self.assertIn("sub/fig.png", arts)
            self.assertIn("s_meta.json", arts)
            self.assertFalse(any(".backup" in a for a in arts))
            self.assertIn("generated_at", m)

            os.utime(d / "old.txt", (2000, 2000))
            m2 = xafs_provenance.build_run_manifest(
                d, base, meta_name="s_meta.json")
            self.assertIn("old.txt", m2["artifacts"])

            m3 = xafs_provenance.build_run_manifest(
                d, xafs_provenance.snapshot_artifacts(d),
                meta_name="s_meta.json")
            self.assertEqual(m3["artifacts"], ["s_meta.json"])

    def test_counterexample_run_manifest_covers_late_figures(self):
        """Counterexample: build run_manifest after structure figures, HTML report, and summary tables are written to disk."""
        import xafs_report
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            xafs_report.main([
                str(LEPIDO), "--absorber", "Fe",
                "--fit-motif", "lepidocrocite",
                "--plot", "full", "--no-strict",
                "-o", str(out)])
            metas = list(out.glob("*_meta.json"))
            self.assertEqual(len(metas), 1, "Report did not produce exactly one meta.json")
            meta_path = metas[0]
            stem = meta_path.name[:-len("_meta.json")]
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rm = meta.get("run_manifest")
            self.assertIsNotNone(rm, "meta.json is missing run_manifest")
            arts = rm["artifacts"]
            for expected in (
                f"{stem}_report.html",
                f"{stem}_structure_main.png",
                f"{stem}_shell_dissection.png",
                f"{stem}_fit_table.png",
                f"{stem}_fit_table.md",
                f"{stem}_summary.csv",
                f"{stem}_meta.json",
            ):
                self.assertIn(expected, arts, f"run_manifest omitted late-written artefact {expected}")
            for a in arts:
                self.assertTrue((out / a).is_file(), f"Ledger lists non-existent {a}")
            self.assertFalse(any(".backup" in a for a in arts))
            sc = out / f"{stem}_summary.csv"
            self.assertGreater(
                len(sc.read_text(encoding="utf-8-sig").splitlines()), 5,
                "summary.csv is empty or incomplete")

    def test_counterexample_reference_channel_topology(self):
        """Counterexample (Review item 1): determine reference-channel independence from It/Ir topology and compute μ_ref = ln(It/Ir) to isolate the foil edge."""
        from xafs_core import XAFSDataError

        E = np.arange(7000.0, 7300.0, 1.0)
        mu_sample = 0.2 + 1.5 * 0.5 * (1 + np.tanh((E - 7125.0) / 3.0))
        mu_foil = 0.1 + 0.8 * 0.5 * (1 + np.tanh((E - 7112.0) / 3.0))
        i0 = 1e5 * (1 - 1e-4 * (E - 7000.0))
        it = i0 * np.exp(-mu_sample)
        ir = it * np.exp(-mu_foil)


        scan = RawScan(energy=E, i0=i0, it=it, iref=ir,
                       mu=np.log(i0 / it), meta={"mode": "trans"})
        info = athena.determine_e0(scan, guess=7112.0)
        self.assertAlmostEqual(info["e0_sample"], 7125.0, delta=1.0)
        self.assertAlmostEqual(
            info["e0_reference"], 7112.0, delta=1.0,
            msg="Reference edge contaminated by sample edge (legacy ln(I0/Ir) defect)")
        self.assertTrue(info["reference_independent"])
        self.assertEqual(info["reference_topology"], "series_3ch")

        e0_contaminated = athena.find_e0_derivative_max(
            E, np.log(i0 / ir), 7082.0, 7162.0)
        self.assertAlmostEqual(e0_contaminated, 7125.0, delta=1.0)


        ir_trans = i0 * np.exp(-mu_sample)
        two_ch = RawScan(energy=E, i0=i0, it=None, iref=ir_trans,
                         mu=np.log(i0 / ir_trans), meta={"mode": "trans"})
        info2 = athena.determine_e0(two_ch, guess=7112.0)
        self.assertFalse(info2["reference_independent"])
        self.assertEqual(info2["reference_topology"], "two_chamber_no_it")
        self.assertIsNone(info2["e0_reference"])


        degen = RawScan(energy=E, i0=i0, it=it, iref=0.5 * it,
                        mu=np.log(i0 / it), meta={"mode": "trans"})
        info3 = athena.determine_e0(degen, guess=7112.0)
        self.assertFalse(info3["reference_independent"])
        self.assertIsNone(info3["e0_reference"])


        scan_a = RawScan(energy=E + 3.0, i0=i0, it=it, iref=ir,
                         mu=np.log(i0 / it), meta={"mode": "trans"})
        scan_b = RawScan(energy=E - 2.0, i0=i0, it=it, iref=ir,
                         mu=np.log(i0 / it), meta={"mode": "trans"})
        aligned, ainfo = athena.align_by_reference([scan_a, scan_b], 7112.0)
        self.assertTrue(ainfo["ok"])
        self.assertLess(ainfo["residual_std_eV"], 0.2)
        for s in aligned:
            e0s = athena.determine_e0(s, guess=7112.0)["e0_sample"]
            self.assertAlmostEqual(e0s, 7125.0, delta=1.0)


        with self.assertRaises(XAFSDataError):
            athena.align_by_reference([two_ch, two_ch], 7112.0)

    def test_counterexample_input_contract_units_axis_dtime(self):
        """Counterexample (input contract): convert keV→eV, reject unknown units or non-monotonic energy axes, flip descending axes, and isolate true fluorescence dead time from integration time."""
        from xafs_core import XAFSDataError

        def _write(td, name, header, rows):
            p = Path(td) / name
            p.write_text(header + "\n" + "\n".join(
                "  ".join(f"{v:.6f}" for v in r) for r in rows) + "\n",
                encoding="utf-8")
            return p

        E = np.arange(7000.0, 7300.0, 5.0)
        mu = 0.5 * (1 + np.tanh((E - 7125.0) / 4.0)) + 0.2
        i0 = 1e5 * (1 - 1e-4 * (E - 7000.0))
        it = i0 * np.exp(-mu)
        rows = list(zip(E, i0, it))
        hdr_ev = ("# Column.1: energy eV\n# Column.2: I0 nA\n"
                  "# Column.3: It nA\n# energy I0 It")

        with tempfile.TemporaryDirectory() as td:

            s_ev = xafs_io.read_scan(_write(td, "ev.xdi", hdr_ev, rows))
            self.assertTrue(np.array_equal(s_ev.energy, E))
            self.assertEqual(s_ev.meta["energy_unit"], "eV")
            self.assertEqual(s_ev.meta["energy_unit_factor"], 1.0)
            self.assertNotIn("energy_axis_reversed", s_ev.meta)


            rows_kev = list(zip(E / 1000.0, i0, it))
            hdr_kev = ("# Column.1: energy keV\n# Column.2: I0 nA\n"
                       "# Column.3: It nA\n# energy I0 It")
            s_kev = xafs_io.read_scan(_write(td, "kev.xdi", hdr_kev, rows_kev))
            self.assertTrue(np.allclose(s_kev.energy, E, rtol=0, atol=1e-6))
            self.assertEqual(s_kev.meta["energy_unit"], "keV")
            self.assertEqual(s_kev.meta["energy_unit_factor"], 1000.0)
            self.assertTrue(np.allclose(s_kev.mu, s_ev.mu, rtol=1e-9, atol=1e-12))


            hdr_bad = ("# Column.1: energy MeV\n# Column.2: I0 nA\n"
                       "# Column.3: It nA\n# energy I0 It")
            with self.assertRaises(XAFSDataError):
                xafs_io.read_scan(_write(td, "bad_unit.xdi", hdr_bad, rows))


            rows_rev = list(zip(E[::-1], i0[::-1], it[::-1]))
            s_rev = xafs_io.read_scan(_write(td, "rev.xdi", hdr_ev, rows_rev))
            self.assertTrue(np.all(np.diff(s_rev.energy) > 0))
            self.assertTrue(np.array_equal(s_rev.energy, s_ev.energy))
            self.assertTrue(np.array_equal(s_rev.i0, s_ev.i0))
            self.assertTrue(np.array_equal(s_rev.it, s_ev.it))
            self.assertTrue(np.array_equal(s_rev.mu, s_ev.mu))
            self.assertTrue(s_rev.meta["energy_axis_reversed"])


            rows_dup = list(rows)
            rows_dup[10] = rows_dup[9]
            with self.assertRaises(XAFSDataError):
                xafs_io.read_scan(_write(td, "dup.xdi", hdr_ev, rows_dup))


            rows_shuf = list(rows)
            rows_shuf[5], rows_shuf[50] = rows_shuf[50], rows_shuf[5]
            with self.assertRaises(XAFSDataError):
                xafs_io.read_scan(_write(td, "shuf.xdi", hdr_ev, rows_shuf))


            ifl = i0 * mu * 0.1
            mt = np.full_like(E, 0.5)
            rows_fl = list(zip(E, i0, ifl, mt))
            hdr_fl = ("# Column.1: energy eV\n# Column.2: I0 nA\n"
                      "# Column.3: If nA\n# Column.4: measurement_time seconds\n"
                      "# energy I0 If measurement_time")
            s_fl = xafs_io.read_scan(_write(td, "fluor.xdi", hdr_fl, rows_fl))
            self.assertEqual(s_fl.meta["mode"], "fluor")
            self.assertIsNone(s_fl.dtime)
            self.assertAlmostEqual(s_fl.meta["integration_time_s"], 0.5)
            corr = athena.apply_deadtime_correction(s_fl)
            self.assertFalse(corr.meta["deadtime_corrected"])
            self.assertTrue(np.array_equal(corr.ifluor, s_fl.ifluor))


            dt = np.full_like(E, 0.2)
            rows_dt = list(zip(E, i0, ifl, dt))
            hdr_dt = ("# Column.1: energy eV\n# Column.2: I0 nA\n"
                      "# Column.3: If nA\n# Column.4: dtime\n"
                      "# energy I0 If dtime")
            s_dt = xafs_io.read_scan(_write(td, "fluor_dt.xdi", hdr_dt, rows_dt))
            self.assertEqual(s_dt.meta["mode"], "fluor")
            self.assertIsNotNone(s_dt.dtime)
            self.assertTrue(np.allclose(s_dt.dtime, 0.2))
            corr_dt = athena.apply_deadtime_correction(s_dt)
            self.assertTrue(corr_dt.meta["deadtime_corrected"])
            self.assertTrue(np.allclose(corr_dt.ifluor, s_dt.ifluor * 1.25,
                                        rtol=1e-9))
            self.assertAlmostEqual(
                corr_dt.meta["deadtime_factor_range"][0], 1.25, places=6)


            rows_tr = list(zip(E, i0, it, mt))
            hdr_tr = ("# Column.1: energy eV\n# Column.2: I0 nA\n"
                      "# Column.3: It nA\n# Column.4: dtime\n"
                      "# energy I0 It dtime")
            s_tr = xafs_io.read_scan(_write(td, "trans_dt.xdi", hdr_tr, rows_tr))
            self.assertEqual(s_tr.meta["mode"], "trans")
            self.assertIsNone(s_tr.dtime)
            corr_tr = athena.apply_deadtime_correction(s_tr)
            self.assertFalse(corr_tr.meta["deadtime_corrected"])

    def test_overwrite_protection_applies_in_temp(self):
        """E6: Verify overwrite protection for CSV/JSON/PNG/PDF outputs in temporary directories under explicit or global settings."""
        import csv
        import io
        import os
        from unittest import mock
        from matplotlib.figure import Figure
        import xafs_writer

        def write_version(path, version, **kw):
            if path.suffix == ".json":
                payload = {"version": version}
                expected = json.dumps(payload, indent=2, ensure_ascii=False)
                expected = expected.replace("\n", os.linesep).encode("utf-8")
                result = xafs_writer.safe_write_json(path, payload, **kw)
            elif path.suffix == ".csv":
                rows = [["sample", "Fe-O", version, 2.0, 0.003, 0.0, 0.02]]
                buf = io.StringIO(newline="")
                writer = csv.writer(buf)
                writer.writerow(xafs_writer.FIT_HEADER)
                writer.writerows(rows)
                expected = buf.getvalue().encode("utf-8-sig")
                result = xafs_writer.write_fit_table(
                    rows, path.parent, "sample", **kw)
                self.assertEqual(len(next(csv.reader(io.StringIO(
                    path.read_text(encoding="utf-8-sig"))))), 7)
            else:
                fig = Figure(figsize=(1, 1))
                fig.add_subplot().plot([0, 1], [0, version])
                fig_kw = {"dpi": 60}
                if path.suffix == ".pdf":
                    fig_kw["metadata"] = {"CreationDate": None, "ModDate": None}
                buf = io.BytesIO()
                fig.savefig(buf, format=path.suffix[1:], **fig_kw)
                expected = buf.getvalue()
                result = xafs_writer.safe_savefig(fig, path, **fig_kw, **kw)
            self.assertEqual(result, path)
            self.assertEqual(path.read_bytes(), expected)
            self.assertFalse(list(path.parent.glob(".*.tmp")))
            return expected

        modes = [("default", {}), ("none", {"protect": None}),
                 ("true", {"protect": True}), ("false", {"protect": False})]
        with tempfile.TemporaryDirectory() as td:
            for name in ("state.json", "sample_fit_table.csv", "plot.png", "plot.pdf"):
                for global_protect in (True, False):
                    for mode, kw in modes:
                        with self.subTest(format=name, global_protect=global_protect,
                                          protect=mode):
                            out = Path(td) / name / str(global_protect) / mode
                            path = out / name
                            with mock.patch.object(xafs_writer, "PROTECT_EXISTING",
                                                   global_protect):
                                first = write_version(path, 1, **kw)
                                self.assertFalse((out / ".backup").exists())
                                second = write_version(path, 2, **kw)
                                self.assertNotEqual(first, second)
                                backups = list((out / ".backup").glob(f"*/{name}"))
                                protected = kw.get("protect")
                                if protected is None:
                                    protected = global_protect
                                self.assertEqual(len(backups), int(protected))
                                if protected:
                                    self.assertEqual(backups[0].read_bytes(), first)
                                third = write_version(path, 3, protect=False)
                                self.assertNotEqual(second, third)
                                self.assertEqual(
                                    list((out / ".backup").glob(f"*/{name}")), backups)
                                if protected:
                                    self.assertEqual(backups[0].read_bytes(), first)

    def test_writer_atomic_failure_preserves_temp_output(self):
        """E6: Preserve existing bytes/backups and clean up temp files when atomic replacement fails."""
        from unittest import mock
        import xafs_writer

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"
            xafs_writer.safe_write_json(path, {"version": 1}, protect=True)
            first = path.read_bytes()
            with mock.patch.object(xafs_writer.os, "replace",
                                   side_effect=OSError("injected replace failure")):
                with self.assertRaisesRegex(OSError, "injected replace failure"):
                    xafs_writer.safe_write_json(path, {"version": 2}, protect=True)
            self.assertEqual(path.read_bytes(), first)
            backups = list((path.parent / ".backup").glob("*/state.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), first)
            self.assertFalse(list(path.parent.glob(".*.tmp")))

    def test_counterexample_savefig_overwrite_protection(self):
        """Counterexample (Review item 15, Red Line 5): safe_savefig backs up prior PNG/PDF files to .backup/<timestamp>/ before overwriting unless protect=False."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from unittest import mock
        import xafs_writer

        def _fig(path, slope, **kw):
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.plot([0, 1], [0, slope])
            xafs_writer.safe_savefig(fig, path, dpi=60, **kw)
            plt.close(fig)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            path = out / "cn_table.png"

            with mock.patch.object(xafs_writer, "PROTECT_EXISTING", True):
                _fig(path, 1.0)
                first = path.read_bytes()

                self.assertFalse((out / ".backup").exists())
                _fig(path, -1.0)
                second = path.read_bytes()
                self.assertNotEqual(first, second)
                backups = list((out / ".backup").glob(f"*/{path.name}"))
                self.assertEqual(len(backups), 1, "Old figure must be backed up exactly once")
                self.assertEqual(backups[0].read_bytes(), first)
                self.assertEqual(path.read_bytes(), second)

                _fig(path, 0.5, protect=False)
                self.assertEqual(
                    len(list((out / ".backup").glob(f"*/{path.name}"))), 1)

                pdf = out / "figure.pdf"
                _fig(pdf, 1.0)
                pdf_first = pdf.read_bytes()
                _fig(pdf, -1.0)
                pdf_backups = list((out / ".backup").glob("*/figure.pdf"))
                self.assertEqual(len(pdf_backups), 1)
                self.assertEqual(pdf_backups[0].read_bytes(), pdf_first)

            tpath = out / "temp_explicit_overwrite.png"
            _fig(tpath, 1.0)
            tfirst = tpath.read_bytes()
            _fig(tpath, -1.0, protect=False)
            self.assertNotEqual(tpath.read_bytes(), tfirst)
            self.assertEqual(
                len(list((out / ".backup").glob("*/temp_explicit_overwrite.png"))), 0)

    def test_counterexample_unit1_io_config_writer_hardening(self):
        """Unit 1 counterexamples: malformed XDI columns, zero fluorescence I0, empty CSV writes, invalid configs, and atomic figure writes."""
        from unittest import mock
        from matplotlib.figure import Figure
        from xafs_core import XAFSConfigError, XAFSDataError
        import xafs_writer

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)


            col0 = td / "col0.xdi"
            col0.write_text(
                "# XDI/1.0\n# Column.0: energy eV\n# Column.1: i0\n"
                "# Column.2: it\n7000  100  50\n7010  110  55\n",
                encoding="utf-8",
            )
            with self.assertRaises(XAFSDataError):
                xafs_io.read_xdi(col0)

            dup_col = td / "dup_col.xdi"
            dup_col.write_text(
                "# XDI/1.0\n# Column.1: energy eV\n# Column.2: i0\n"
                "# Column.2: it\n7000  100  50\n7010  110  55\n",
                encoding="utf-8",
            )
            with self.assertRaises(XAFSDataError):
                xafs_io.read_xdi(dup_col)


            fl_zero_i0 = td / "fl_zero_i0.xdi"
            fl_zero_i0.write_text(
                "# XDI/1.0\n# Column.1: energy eV\n# Column.2: i0\n"
                "# Column.3: if\n7000  0.0  10.0\n7010  100.0  12.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(XAFSDataError):
                xafs_io.read_xdi(fl_zero_i0)


            with self.assertRaises(XAFSConfigError):
                xafs_io.write_columns(td / "empty.dat", "# header", [], [])


            bad_list_cfg = td / "list.json"
            bad_list_cfg.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                xafs_config.load_config(bad_list_cfg)

            typo_cfg = td / "typo.json"
            typo_cfg.write_text('{"k_max": 14.0}', encoding="utf-8")
            with self.assertWarns(UserWarning) as wctx:
                cfg_loaded = xafs_config.load_config(typo_cfg)
            self.assertIn("k_max", str(wctx.warning))
            self.assertEqual(cfg_loaded.get("_unknown_keys"), ["k_max"])


            fig = Figure(figsize=(1, 1))
            fig.add_subplot().plot([0, 1], [0, 1])
            img_path = td / "atomic_fail.png"
            with mock.patch.object(fig, "savefig",
                                   side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    xafs_writer.safe_savefig(fig, img_path)
            self.assertFalse(img_path.exists())
            self.assertFalse(list(td.glob(".*.tmp")))


            import numpy as np
            from xafs_core import RawScan
            scan = RawScan(energy=np.array([7000.0, 7010.0, 7020.0]),
                           i0=np.array([1.0, 1.0]), it=np.array([0.5, 0.5, 0.4]))
            with self.assertRaises(XAFSDataError):
                xafs_io._order_energy_axis(scan, "bad_len.xdi")

    def test_read_simple_named_beamline_columns_and_prj_eshift_contract(self):
        """Read common beamline named-column text tables directly and verify Athena .prj bkg_eshift warning/application contracts."""
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fluo_txt = td / "beamline_fluo.dat"
            fluo_txt.write_text(
                "No.  energy  I0  I1  I1/I0\n"
                "1  11540.0  100000  200000  2.00\n"
                "2  11550.0  100000  210000  2.10\n"
                "3  11570.0  100000  260000  2.60\n",
                encoding="utf-8",
            )
            sc_f = xafs_io.read_scan(fluo_txt)
            self.assertEqual(sc_f.meta.get("format"), "SIMPLE_NAMED")
            self.assertEqual(sc_f.meta.get("mode"), "fluo")
            self.assertTrue(np.allclose(sc_f.energy, [11540.0, 11550.0, 11570.0]))
            self.assertTrue(np.allclose(sc_f.mu, [2.00, 2.10, 2.60]))
            self.assertIsNotNone(sc_f.ifluor)

            trans_txt = td / "beamline_trans.dat"
            trans_txt.write_text(
                "No.  energy  I0  I1  ln(I0/I1)\n"
                "1  11540.0  100000  40000  0.9163\n"
                "2  11570.0  100000  15000  1.8971\n",
                encoding="utf-8",
            )
            sc_t = xafs_io.read_scan(trans_txt)
            self.assertEqual(sc_t.meta.get("mode"), "trans")
            self.assertTrue(np.allclose(sc_t.mu, [0.9163, 1.8971]))


            prj = (ROOT / "data" / "tutorial_data" / "02_Fe_standards" / "Fe_standards.prj")
            raw_doc = xafs_io.read_prj(prj, as_scans=True, apply_eshift=False)
            shifted_doc = xafs_io.read_prj(prj, as_scans=True, apply_eshift=True)
            s_raw = [s for s in raw_doc["scans"] if s.meta["label"] == "Fe_lepidocrocite.100"][0]
            s_sh = [s for s in shifted_doc["scans"] if s.meta["label"] == "Fe_lepidocrocite.100"][0]
            self.assertAlmostEqual(float(s_raw.meta["eshift"]), -0.535, places=3)
            self.assertFalse(bool(s_raw.meta["eshift_applied"]))
            self.assertIn("eshift_unapplied_warning", s_raw.meta)
            self.assertTrue(bool(s_sh.meta["eshift_applied"]))
            self.assertNotIn("eshift_unapplied_warning", s_sh.meta)
            self.assertAlmostEqual(float(s_sh.energy[0] - s_raw.energy[0]), -0.535, places=4)

    def test_direct_prj_spec_eshift_hash_and_mode_identity(self):
        from types import SimpleNamespace
        import numpy as np
        import cn_table

        prj = ROOT / "data" / "tutorial_data" / "02_Fe_standards" / "Fe_standards.prj"
        spec = f"{prj}::Fe_lepidocrocite.100"
        sc_spec = xafs_io.read_scan(spec)
        sc_kw = xafs_io.read_scan(prj, prj_group="Fe_lepidocrocite.100")
        sc_sh = xafs_io.read_scan(spec, apply_eshift=True)

        self.assertEqual(len(sc_spec), len(sc_kw))
        self.assertEqual(sc_spec.meta.get("prj_group"), "Fe_lepidocrocite.100")
        self.assertEqual(sc_spec.meta.get("mode"), "trans")
        self.assertTrue(np.allclose(sc_kw.mu, sc_spec.mu))
        self.assertAlmostEqual(float(sc_sh.energy[0] - sc_spec.energy[0]), -0.535, places=4)
        self.assertEqual(
            xafs_io.scan_spec_label(spec),
            "Fe_lepidocrocite.100",
        )
        self.assertEqual(xafs_io.scan_spec_label(prj), "Fe_standards")
        stem = xafs_io.scan_spec_stem(spec)
        self.assertEqual(stem, "Fe_standards__Fe_lepidocrocite.100")
        self.assertEqual(cn_table.data_sha256([spec]), cn_table.data_sha256([prj]))

        self.assertIs(xafs_io.measurement_identity(sc_spec)[0], False)
        self.assertEqual(
            xafs_io.measurement_identity(SimpleNamespace(meta={"mode": "fluo"})),
            (True, "mode=fluo"),
        )
        self.assertEqual(
            xafs_io.measurement_identity(SimpleNamespace(meta={"mode": "fluor"})),
            (True, "mode=fluor"),
        )
        self.assertIn("prj_group", xafs_config.DEFAULTS)
        self.assertIn("apply_eshift", xafs_config.DEFAULTS)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "prj_cfg.json"
            cfg_p.write_text(
                '{"prj_group": "Fe_lepidocrocite.100", "apply_eshift": true}',
                encoding="utf-8",
            )
            loaded = xafs_config.load_config(cfg_p)
            self.assertNotIn("_unknown_keys", loaded)
            self.assertEqual(loaded["prj_group"], "Fe_lepidocrocite.100")
            self.assertIs(loaded["apply_eshift"], True)
