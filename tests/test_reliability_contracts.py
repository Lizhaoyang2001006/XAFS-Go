# -*- coding: utf-8 -*-
"""Fix 1: End-to-end contracts for result qualification, gate propagation, and physical identity consistency."""
from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.fixtures import FE_FOIL, Fixtures, _find

import artemis
import data_audit
import paper_figures
import result_qualification
import run_xafs
import xafs_fit
import xafs_lcf
import xafs_pipeline
import xafs_plot_special
import xafs_report
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError


class ReliabilityContractTests(Fixtures, unittest.TestCase):
    """Run real entry points and inspect artifacts in temporary directories using real fixtures."""

    def test_formal_cn_success_is_consistent_across_json_csv_html(self):
        ledger, _ = self._review_cn_fixture()
        holdout = _find("bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi")
        proof = xafs_fit.make_s02_evidence(ledger["calibration"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = run_xafs.process_sample(
                [holdout], out, absorber="Ni", fit=True, formal_cn=True,
                phase_id="COD:1548811", offline=True, strict=True,
                s02=ledger["calibration"]["s02"],
                s02_source="s02_calibration:real_ledger",
                s02_evidence=proof, verbose=False)
            fout = res.fit
            self.assertEqual(fout["formal_cn"]["status"], "ok")
            self.assertIs(fout["diagnostic_only"], False)
            self.assertEqual(
                fout["qualification"]["level"], "formal_cn_qualified")
            self.assertIs(fout["qualification"]["cn_claim_allowed"], True)
            formal = fout["formal_cn"]
            self.assertIs(formal["protocol_inherited"], True)
            self.assertEqual(formal["fit_protocol"]["kweights"], (2,))
            self.assertEqual(formal["conditional_protocol"]["kweights"], (2,))

            fit_json = json.loads(
                next(out.glob("*_fit.json")).read_text(encoding="utf-8"))
            self.assertEqual(
                fit_json["qualification"]["level"], "formal_cn_qualified")
            self.assertIs(fit_json["diagnostic_only"], False)
            self.assertEqual(fit_json["cn_status"], "ok")
            self.assertTrue(all(
                p.get("scatterer") for p in fit_json["fit"]["paths"]))

            with next(out.glob("*_fit.csv")).open(
                    encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertTrue(rows)
            self.assertEqual(rows[0]["qualification_level"],
                             "formal_cn_qualified")
            self.assertEqual(rows[0]["cn_claim_allowed"].lower(), "true")
            self.assertEqual(rows[0]["diagnostic_only"].lower(), "false")
            self.assertTrue(rows[0]["Scatterer"])
            self.assertEqual(rows[0]["quantity_role"], "formal_CN")

            html_path = xafs_report.export_html_report(
                out, "formal", sample="formal Ni", edge_label="Ni K-edge",
                indicator_rows=[], table_rows=[], fit_out=fout)
            doc = html_path.read_text(encoding="utf-8")
            self.assertIn(fout["qualification"]["summary"], doc)
            self.assertIn(
                '<div class="label">CN claim allowed</div>'
                '<div class="value">True</div>', doc)

    def test_diagnostic_and_rejected_cn_never_show_false_pass_in_html_or_csv(self):
        fout = copy.deepcopy(self.lep_fit["fit"])
        self.assertIs(fout["cn_reliable"], True)
        self.assertIs(fout["diagnostic_only"], True)
        self.assertEqual(
            fout["qualification"]["level"], "diagnostic_only")
        old_false_claim = "Coordination number is usable within formal and systematic uncertainty."

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            doc = xafs_report.export_html_report(
                out, "diagnostic", sample="diag", edge_label="Fe K-edge",
                indicator_rows=[], table_rows=[], fit_out=fout
            ).read_text(encoding="utf-8")
            self.assertNotIn(old_false_claim, doc)
            self.assertIn("Current result is a diagnostic fit only", doc)
            self.assertIn(
                '<div class="label">CN claim allowed</div>'
                '<div class="value">False</div>', doc)

            meta = run_xafs._fit_outputs(fout, out, "diagnostic")
            self.assertEqual(meta["qualification"]["level"],
                             "diagnostic_only")
            with (out / "diagnostic_fit.csv").open(
                    encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["qualification_level"], "diagnostic_only")
            self.assertEqual(rows[0]["diagnostic_only"].lower(), "true")
            self.assertEqual(rows[0]["cn_claim_allowed"].lower(), "false")

            rejected = copy.deepcopy(fout)
            rejected["formal_cn"] = {
                "status": "consistency_failed", "rows": [],
                "reject_reason": "N/N0 inconsistent (test)", "model": None}
            result_qualification.finalize_fit_qualification(rejected)
            self.assertIs(rejected["diagnostic_only"], True)
            self.assertEqual(
                rejected["qualification"]["level"], "formal_cn_rejected")
            doc_bad = xafs_report.export_html_report(
                out, "rejected", sample="rejected", edge_label="Fe K-edge",
                indicator_rows=[], table_rows=[], fit_out=rejected
            ).read_text(encoding="utf-8")
            self.assertNotIn(old_false_claim, doc_bad)
            self.assertIn("Formal CN was rejected", doc_bad)
            self.assertIn("N/N0 inconsistent (test)", doc_bad)
            self.assertIn(
                '<div class="label">CN claim allowed</div>'
                '<div class="value">False</div>', doc_bad)

    def test_alignment_failure_blocks_strict_and_degrades_qualified_fit(self):
        with patch.object(
                xafs_pipeline.athena, "align_by_reference",
                side_effect=XAFSDataError("S2", "No independent reference channel (test)")):
            with self.assertRaises(XAFSError):
                xafs_pipeline.process_sample(
                    [FE_FOIL], absorber="Fe", align=True,
                    strict=True, verbose=False)
            res = xafs_pipeline.process_sample(
                [FE_FOIL], absorber="Fe", align=True,
                strict=False, verbose=False)
        self.assertEqual(res.alignment["status"], "reference_unavailable")
        self.assertIs(res.alignment["ok"], False)
        self.assertEqual(res.merged.meta["alignment"]["status"],
                         "reference_unavailable")
        ids = {c["id"] for c in res.audit["checks"]}
        self.assertIn("alignment_unreliable", ids)
        self.assertEqual(res.audit["status"], "fail")

        fit_out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe", motif_id="fe_bcc", verbose=False)
        self.assertIs(fit_out["alignment_bad"], True)
        self.assertIs(fit_out["flags"]["alignment_bad"], True)
        self.assertIs(fit_out["cn_reliable"], False)
        self.assertIn("Requested energy alignment failed or was unstable",
                      "; ".join(fit_out["degradation_reasons"]))

    def test_nonfinite_plateau_is_unverifiable_and_blocks_cn(self):
        res = copy.deepcopy(self.lep)
        res.structure = copy.deepcopy(self.lep_fit["structure"])
        res.norm.plateau = float("nan")
        fit_out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe", motif_id="lepidocrocite",
            verbose=False)
        self.assertIs(fit_out["flags"]["plateau_bad"], True)
        self.assertIs(fit_out["flags"]["plateau_finite"], False)
        self.assertIs(fit_out["cn_reliable"], False)
        self.assertIs(fit_out["qualification"]["cn_claim_allowed"], False)
        self.assertIn("plateau", fit_out["warning"].lower())
        self.assertEqual(fit_out["qualification"]["level"],
                         "diagnostic_rejected")

        audit = data_audit.audit_preprocessing(res, kmax_used=res.ft.kmax)
        fails = [c for c in audit["checks"]
                 if c["id"] == "normalization_plateau"]
        self.assertTrue(fails)
        self.assertEqual(fails[0]["severity"], "fail")

    def test_outer_shell_ftest_must_be_valid_and_significant(self):
        for fvalue in (
                {"F": None, "confidence": None, "valid": False,
                 "significant": False, "error": "insufficient degrees of freedom"},
                {"F": 1.2, "confidence": 0.62, "valid": True,
                 "significant": False, "dfn": 3, "dfd": 7.0}):
            with self.subTest(valid=fvalue["valid"]):
                res = copy.deepcopy(self.lep)
                res.structure = copy.deepcopy(self.lep_fit["structure"])
                with patch.object(xafs_fit.artemis, "shell_f_test",
                                  return_value=dict(fvalue)):
                    out = xafs_fit.fit_identified(
                        res, absorber_symbol="Fe",
                        motif_id="lepidocrocite", verbose=False)
                self.assertIs(out["cn_reliable"], False)
                self.assertIs(out["flags"]["outer_shell_unsupported"], True)
                self.assertIs(out["flags"]["shell_f_test_significant"], False)
                self.assertFalse(out["cn_claim_allowed"])
                self.assertIn("Outer-shell Hamilton F-test",
                              "; ".join(out["degradation_reasons"]))

    def test_sub_rayleigh_degeneracy_requires_constraint_and_full_rank(self):
        labels = [sh["label"] for sh in self.lep_fit["fit"]["shells"]]
        self.assertGreaterEqual(len(labels), 2)
        fake_resolution = {
            "rayleigh_limit_A": 0.175, "delta_k": 9.0,
            "resolvable": False,
            "pair_warnings": [{
                "path_a": labels[0], "path_b": labels[1],
                "scatterer_a": "O", "scatterer_b": "N",
                "delta_z": 1, "delta_r": 0.04,
                "rayleigh_limit_A": 0.175, "kind": "light_element_z_degeneracy",
            }],
            "recommendation": "test",
        }
        with patch.object(
                xafs_fit.artemis,
                "check_shell_resolution_and_z_degeneracy",
                return_value=fake_resolution):
            res_free = copy.deepcopy(self.lep)
            res_free.structure = copy.deepcopy(self.lep_fit["structure"])
            out_free = xafs_fit.fit_identified(
                res_free, absorber_symbol="Fe",
                motif_id="lepidocrocite", verbose=False)
            self.assertIs(out_free["flags"]["resolution_bad"], True)
            self.assertIs(out_free["cn_reliable"], False)
            self.assertIn("Rayleigh", "; ".join(
                out_free["degradation_reasons"]))

            res_shared = copy.deepcopy(self.lep)
            res_shared.structure = copy.deepcopy(self.lep_fit["structure"])
            out_shared = xafs_fit.fit_identified(
                res_shared, absorber_symbol="Fe",
                motif_id="lepidocrocite", shared_sigma2="all",
                verbose=False)
        self.assertIs(out_shared["fit"].rank_deficient, False)
        self.assertIs(out_shared["flags"]["resolution_bad"], False)
        self.assertIn("resolved by explicit constraints and a full-rank", out_shared["warning"])

    def test_l1_rank_deficiency_is_recorded_and_blocks_l1_cn(self):
        res = copy.deepcopy(self.lep)
        res.structure = {
            "status": "no_match", "coverage_ok": False, "ranked": [],
            "indistinguishable": [], "uncovered_peaks": [],
            "l1_first_shell": {
                "geometry": "oct", "ligand": "O", "r0": 2.02,
                "rmin": 1.0, "rmax": 2.3, "N": 6.0, "N_err": 0.3,
                "R": 2.0, "R_err": 0.01, "sigma2": 0.004, "rf": 0.02,
                "delta_e0": 1.0, "n_paths": 1, "n_independent": 10.0,
                "n_variables": 4, "overfit": False,
                "rank_deficient": True, "rf_bad": False,
                "delta_e0_bad": False, "sigma2_at_bound": False,
                "n_err_bad": False, "c3_at_bound": False,
                "c3_dropped_by_nidp": False, "warning": "L1 test",
            },
        }
        res._l1_fit_artifacts = None
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe", formal_cn=False, verbose=False)
        self.assertEqual(out["mode"], "l1_first_shell")
        self.assertIs(out["cn_reliable"], False)
        self.assertIs(out["flags"]["rank_deficient"], True)
        self.assertIn("rank-deficient", out["warning"])
        self.assertEqual(out["qualification"]["level"], "diagnostic_rejected")

    def test_multisite_dynamic_systematic_budget_reaches_site_and_weighted_rows(self):
        class _Model:
            def __init__(self, site):
                self.model_id = "test_phase"
                self.absorber = "Fe"
                self.absorber_site = site
                self.model_level = "crystal_cif"
                self.source_type = "database_cif"
                self.source_ref = "COD:test"
                self.source_cif_sha256 = "a" * 64
                self.provenance_status = "verified_source_cif"

            def to_json(self):
                return {"model_id": self.model_id,
                        "absorber_site": self.absorber_site}

        models = [_Model("Fe1"), _Model("Fe2")]
        gates = [
            SimpleNamespace(ok=True, site_weight=0.5, site_multiplicity=1,
                            site_occupancy=1.0, n0_shells=[]),
            SimpleNamespace(ok=True, site_weight=0.5, site_multiplicity=1,
                            site_occupancy=1.0, n0_shells=[]),
        ]
        plan = {"files": ["feff0001.dat"], "shells": [{
            "label": "Fe-O@2.00", "scatterer": "O", "reff": 2.0,
            "degen": 6.0, "n_members": 1}], "rmin": 1.0, "rmax": 2.4}
        seen = []

        def fake_block(**kwargs):
            seen.append(kwargs)
            m = kwargs["structure_model"]
            return {"status": "ok", "reject_reason": None, "rows": [{
                "phase_id": m.model_id, "absorber_site": m.absorber_site,
                "shell_group": "first_shell", "shell_label": "Fe-O",
                "scatterer": "O", "r_cif": 2.0, "n0": 6.0,
                "n_fit": 5.7, "n_status": "fitted", "n_err_formal": 0.2,
                "delta_r": 0.01, "sigma2": 0.004, "delta_e0": 1.0,
                "rf": 0.02, "kmin": 3.0, "kmax": 12.0, "kweight": 2,
                "rmin": 1.0, "rmax": 2.4, "n_idp": 10.0,
                "n_variables": 5, "gate_status": "passed",
                "flags": "", "reject_reason": "",
            }]}

        from fit_protocol import build_fit_protocol
        res = SimpleNamespace(ft=SimpleNamespace(kmin=3.0, kmax=12.0))
        protocol = build_fit_protocol(
            absorber_symbol="Fe", edge="K", data_sha256="a" * 64,
            fit=SimpleNamespace(kweights=(2,), fit_space="r", kmin=3.0,
                                kmax=12.0, rmin=1.0, rmax=2.4,
                                s02=0.803, paths=[],
                                lattice_strain=None, sigma2_groups=None),
            include_ms=False, isotropic_deltar=False,
            hetero_cocupancy=False, active_c3=[], active_c4=[],
            shared_sigma2=False, constraints_active=False,
            bvs_active=False, weight_mode=False)
        with patch.object(xafs_fit, "_site_motif_from_model", return_value=object()), \
             patch.object(xafs_fit, "select_shell_paths", return_value=plan), \
             patch.object(xafs_fit, "map_n0_to_plan",
                          return_value={"mapping_ok": True}), \
             patch.object(xafs_fit, "_joint_multi_site_conditional_cn",
                          return_value=([{} for _ in models], {"model": "joint"})), \
             patch.object(xafs_fit, "build_formal_cn_block",
                          side_effect=fake_block):
            out = xafs_fit.run_multi_site_formal_cn(
                res, site_models=models, gate_results=gates,
                s02=0.803, s02_source="absorber.py",
                cn_systematics={"relative_1sigma": 0.47,
                                "components": {"base": 0.30}},
                fit_protocol=protocol,
                site_cn_reliability=[True, True])
        self.assertEqual(out["status"], "ok")
        self.assertTrue(all(kw.get("cn_systematics", {}).get("relative_1sigma")
                            == 0.47 for kw in seen))
        self.assertTrue(all(r.get("n_err_systematic") == 0.47
                            for r in out["rows"]
                            if r.get("shell_group") == "first_shell"))
        weighted = [r for r in out["rows"]
                    if r.get("absorber_site") == "ALL_WEIGHTED"]
        self.assertEqual(len(weighted), 1)
        self.assertAlmostEqual(weighted[0]["n_err_systematic"], 0.47)

    def test_scatterer_is_first_class_and_labels_never_decide_identity(self):
        fit_out = self.lep_fit["fit"]
        fit_obj = fit_out["fit"]
        shell_els = [sh["scatterer"] for sh in fit_out["shells"]]
        self.assertEqual([p.scatterer for p in fit_obj.paths], shell_els)
        self.assertTrue(all(shell_els))
        self.assertEqual(
            xafs_report.fit_summary(fit_out)["fit"]["paths"][0]["scatterer"],
            shell_els[0])
        self.assertEqual(
            run_xafs._serialize_fit_obj(fit_obj)["paths"][0]["scatterer"],
            shell_els[0])
        self.assertEqual(
            paper_figures._path_to_dict(fit_obj.paths[0])["scatterer"],
            shell_els[0])

        bvs = artemis.bond_valence_sum(
            [{"label": "Fe-Pt-spoof", "scatterer": "O", "N": 6.0, "R": 2.0}],
            absorber="Fe")
        self.assertAlmostEqual(bvs, 3.12804471568531, places=10)
        with self.assertRaises(XAFSConfigError):
            artemis.bond_valence_sum(
                [{"label": "Fe-O-spoof", "N": 6.0, "R": 2.0}],
                absorber="Fe")
        self.assertEqual(
            xafs_plot_special._scatterer_element_and_z("Pt-O", "Pt"),
            (None, None))
        self.assertEqual(
            xafs_plot_special._scatterer_element_and_z(
                "Pt-O", "Pt", scatterer="O"), ("O", 8))

    def test_lcf_failure_and_unidentifiability_are_structured_rejections(self):
        x = np.linspace(0.0, 10.0, 200)
        a = np.exp(-((x - 3.0) ** 2) / 0.5)
        b = np.exp(-((x - 7.0) ** 2) / 0.5)
        ident = xafs_lcf.run_lcf(
            x, a, {"s1": (x, a), "s2": (x, a)}, 0.0, 10.0)
        self.assertEqual(ident["status"], "not_identifiable")
        self.assertIs(ident["reliable"], False)
        self.assertFalse(ident["identifiable"])
        self.assertIn("unidentifiable", ident["reject_reason"])
        summ = xafs_lcf.lcf_summary(ident)
        self.assertEqual(summ["status"], "not_identifiable")
        self.assertIs(summ["diagnostic_only"], True)

        fake = SimpleNamespace(success=False, status=9,
                               message="forced failure",
                               x=np.array([0.5]))
        with patch("scipy.optimize.minimize", return_value=fake):
            failed = xafs_lcf.run_lcf(
                x, 0.4 * a + 0.6 * b,
                {"A": (x, a), "B": (x, b)}, 0.0, 10.0)
        self.assertEqual(failed["status"], "optimizer_failed")
        self.assertIs(failed["reliable"], False)
        self.assertIs(failed["optimizer_success"], False)
        self.assertIs(failed["best"]["significant"], False)
        self.assertTrue(all(not np.isfinite(v)
                            for v in failed["weight_err"].values()))
        self.assertIn("forced failure", failed["reject_reason"])

        res = copy.deepcopy(self.lep)
        res.lcf = ident
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sc = xafs_plot_special.write_summary_csv(
                out, "lcf_bad", res, self.lep_fit["fit"])
            txt = sc.read_text(encoding="utf-8-sig")
            self.assertIn("diagnostic only (not_identifiable)", txt)
            self.assertNotIn("s1=0.500", txt)

            from matplotlib.axes import Axes
            titles, texts = [], []
            orig_title, orig_text = Axes.set_title, Axes.text

            def cap_title(ax, label, *args, **kwargs):
                titles.append(str(label))
                return orig_title(ax, label, *args, **kwargs)

            def cap_text(ax, *args, **kwargs):
                if len(args) >= 3:
                    texts.append(str(args[2]))
                elif "s" in kwargs:
                    texts.append(str(kwargs["s"]))
                return orig_text(ax, *args, **kwargs)

            with patch.object(Axes, "set_title", new=cap_title), \
                 patch.object(Axes, "text", new=cap_text):
                imgs = xafs_plot_special.write_lcf_figure(
                    res, failed, out, "lcf_failed", formats=("png",))
            self.assertTrue(imgs and imgs[0].is_file())
            self.assertTrue(any("DIAGNOSTIC — NOT QUANTITATIVE" in t
                                for t in titles))
            joined = "\n".join(texts)
            self.assertIn("LCF REJECTED: optimizer_failed", joined)
            self.assertNotIn("A: 0.500", joined)


    def test_optimizer_nonconvergence_blocks_cn_and_all_report_tables(self):
        bad = copy.deepcopy(self.lep_fit["fit"]["fit"])
        bad.optimizer_success = False
        bad.optimizer_status = 3
        bad.optimizer_message = "forced max evaluations"
        res = copy.deepcopy(self.lep)
        res.structure = copy.deepcopy(self.lep_fit["structure"])
        with patch.object(xafs_fit.artemis, "fit_r_space", return_value=bad), \
             patch.object(xafs_fit.artemis, "shell_f_test",
                          return_value={"valid": True, "significant": True,
                                        "F": 20.0, "confidence": 0.99}):
            out = xafs_fit.fit_identified(
                res, absorber_symbol="Fe", motif_id="lepidocrocite",
                verbose=False)
        self.assertIs(out["optimizer_success"], False)
        self.assertIs(out["flags"]["optimizer_failed"], True)
        self.assertIs(out["cn_reliable"], False)
        self.assertEqual(out["qualification"]["level"],
                         "diagnostic_rejected")
        self.assertIs(out["qualification"]["cn_claim_allowed"], False)
        rows = xafs_report.fit_rows_from_output("probe", out)
        self.assertEqual(rows[0][2], "n/a (gated)")

        fd = paper_figures.load_fit(out)
        self.assertIs(fd.diagnostic_only, True)
        self.assertTrue(all(r["n"] is None and r["n_text"] == "gated"
                            for r in paper_figures.cn_rows(fd)))
        with tempfile.TemporaryDirectory() as tmp:
            path = paper_figures.write_cn_csv(fd, tmp, stem="cn_table")
            with path.open(encoding="utf-8-sig", newline="") as fh:
                row = next(csv.DictReader(fh))
        self.assertEqual(row["N"], "")

    def test_nonfinite_fit_metrics_fail_closed_instead_of_bypassing_thresholds(self):
        bad = copy.deepcopy(self.lep_fit["fit"]["fit"])
        bad.r_factor = float("nan")
        res = copy.deepcopy(self.lep)
        res.structure = copy.deepcopy(self.lep_fit["structure"])
        with patch.object(xafs_fit.artemis, "fit_r_space", return_value=bad), \
             patch.object(xafs_fit.artemis, "shell_f_test",
                          return_value={"valid": True, "significant": True,
                                        "F": 20.0, "confidence": 0.99}):
            out = xafs_fit.fit_identified(
                res, absorber_symbol="Fe", motif_id="lepidocrocite",
                verbose=False)
        self.assertIs(out["flags"]["nonfinite_parameters"], True)
        self.assertIs(out["cn_reliable"], False)
        self.assertIs(out["qualification"]["cn_claim_allowed"], False)
        self.assertEqual(out["qualification"]["level"],
                         "diagnostic_rejected")

    def test_lcf_underdetermined_and_missing_optimizer_status_are_rejected(self):
        from types import SimpleNamespace
        from unittest.mock import patch as _patch
        x = np.linspace(0.0, 4.0, 5)
        S = np.column_stack([np.ones(5), x, x ** 2])
        y = S @ np.array([0.2, 0.3, 0.5])
        fake = SimpleNamespace(
            success=True, status=0, message="forced success",
            x=np.array([1 / 3, 1 / 3, 1 / 3, 0.0, 0.0, 0.0]), nfev=1)
        with _patch("scipy.optimize.minimize", return_value=fake):
            out = xafs_lcf._fit_subset(
                x, y, S, ["a", "b", "c"], sum_to_one=True,
                allow_energy_shift=True)
        self.assertEqual(out["status"], "underdetermined")
        self.assertIs(out["sufficient_dof"], False)
        self.assertIs(out["identifiable"], False)
        self.assertIs(out["reliable"], False)

        unknown = {"status": "ok", "identifiable": True,
                   "weights": {"a": 1.0}, "weight_err": {"a": 0.0}}
        self.assertEqual(xafs_lcf.lcf_summary(unknown)["status"],
                         "optimizer_failed")
        self.assertIs(xafs_lcf.lcf_summary(unknown)["reliable"], False)
        q = result_qualification.assess_lcf_qualification(unknown)
        self.assertIs(q["reliable"], False)
        self.assertEqual(q["status"], "optimizer_failed")


if __name__ == "__main__":
    unittest.main()

