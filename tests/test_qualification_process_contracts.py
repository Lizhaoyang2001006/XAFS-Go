# -*- coding: utf-8 -*-
"""Regression contracts for result qualification tiering, protocol inheritance, physical identifiability, and display propagation."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.fixtures import Fixtures, _find

import result_qualification
import paper_figures
import run_xafs
import xafs_lcf
import xafs_fit
import xafs_plots
import xafs_provenance
import xafs_report


def _fake_fit(**extra):
    data = dict(paths=[], r_factor=0.02, delta_e0=1.0, overfit=False,
                rank_deficient=False, n_independent=10.0, n_variables=5,
                jac_rank=5)
    data.update(extra)
    return SimpleNamespace(**data)


class QualificationContractTests(unittest.TestCase):
    def test_motif_weights_qualification_is_independent_of_cn_reliability(self):
        good = result_qualification.assess_fit_qualification({
            "mode": "motif_weights", "weights_reliable": True,
            "cn_reliable": False, "flags": {},
        })
        self.assertEqual(good["level"], "motif_weights_qualified")
        self.assertIs(good["cn_applicable"], False)
        self.assertIs(good["cn_claim_allowed"], False)
        self.assertIs(good["weights_claim_allowed"], True)
        self.assertIs(good["diagnostic_only"], False)
        self.assertIs(good["cn"]["applicable"], False)
        self.assertIs(good["cn"]["reliable"], False)
        self.assertIs(good["weights"]["claim_allowed"], True)
        self.assertNotIn("cn_reliable=False", "; ".join(good["reasons"]))

        bad = result_qualification.assess_fit_qualification({
            "mode": "motif_weights", "weights_reliable": False,
            "cn_reliable": False, "flags": {"weight_at_bound": True},
        })
        self.assertEqual(bad["level"], "motif_weights_rejected")
        self.assertIs(bad["weights_claim_allowed"], False)
        self.assertIs(bad["diagnostic_only"], True)
        self.assertIn("weight", "; ".join(bad["reasons"]).lower())

        broken = result_qualification.assess_fit_qualification({
            "mode": "motif_weights", "weights_reliable": True,
            "cn_reliable": False, "flags": {"r_factor_bad": True},
        })
        self.assertIs(broken["fit_health"]["ok"], False)
        self.assertIs(broken["weights_claim_allowed"], False)
        self.assertEqual(broken["level"], "motif_weights_rejected")

    def test_report_rows_hide_unqualified_cn_but_keep_qualified_weights(self):
        fit = SimpleNamespace(
            paths=[SimpleNamespace(label="Fe-O", degeneracy=6.4, n_err=0.33,
                                   r=2.0, delta_r_err=0.01, sigma2=0.006,
                                   c3=None)],
            delta_e0=-2.5, delta_e0_err=0.3, r_factor=0.027)
        diag = {"mode": "motif", "cn_reliable": True,
                "diagnostic_only": True, "cn_status": "diagnostic_only",
                "shells": [{"label": "Fe-O"}], "fit": fit}
        rows = xafs_report.fit_rows_from_output(
            "probe", diag, gate_diagnostic=True)
        self.assertEqual(rows[0][2], "n/a (gated)")

        weights = dict(diag, mode="motif_weights", cn_reliable=False,
                       weights_reliable=True, diagnostic_only=False)
        wrows = xafs_report.fit_rows_from_output(
            "probe", weights, gate_diagnostic=True)
        self.assertEqual(wrows[0][2], "6.4±0.3")

        wbad = dict(weights, weights_reliable=False,
                    flags={"weight_degenerate": True})
        self.assertEqual(
            xafs_report.fit_rows_from_output(
                "probe", wbad, gate_diagnostic=True)[0][2],
            "n/a (gated)")

    def test_meta_fit_gate_discloses_claim_axes_separately(self):
        diag = {"mode": "motif", "fit": _fake_fit(), "flags": {},
                "coverage_ok": True, "cn_reliable": True,
                "cn_status": "diagnostic_only"}
        result_qualification.finalize_fit_qualification(diag)
        dg = xafs_provenance.build_gate_ledger(fit_out=diag)["fit"]
        self.assertEqual(dg["status"], "passed")
        self.assertEqual(dg["action"], "none")
        self.assertEqual(dg["claims"]["qualification_level"],
                         "diagnostic_only")
        self.assertIs(dg["claims"]["cn_claim_allowed"], False)

        good = {"mode": "motif_weights", "fit": _fake_fit(), "flags": {},
                "coverage_ok": True, "cn_reliable": False,
                "weights_reliable": True}
        result_qualification.finalize_fit_qualification(good)
        wg = xafs_provenance.build_gate_ledger(fit_out=good)["fit"]
        self.assertEqual(wg["status"], "passed")
        self.assertEqual(wg["action"], "none")
        self.assertIs(wg["claims"]["cn_applicable"], False)
        self.assertIs(wg["claims"]["weights_claim_allowed"], True)

        bad = dict(good, weights_reliable=False,
                   flags={"weight_at_bound": True})
        result_qualification.finalize_fit_qualification(bad)
        bg = xafs_provenance.build_gate_ledger(fit_out=bad)["fit"]
        self.assertEqual(bg["action"], "weight_quantification_blocked")

    def test_html_bool_flags_and_weights_cards_use_declared_semantics(self):
        fit = SimpleNamespace(
            r_factor=0.02, correlation=None, parameter_names=[], paths=[],
            n_variables=5, n_independent=10.0, delta_e0=1.0)
        payload = {
            "mode": "motif_weights", "status": "confident",
            "weights_reliable": True, "cn_reliable": False, "fit": fit,
            "flags": {"plateau_finite": True,
                      "outer_shell_supported": True,
                      "shell_f_test_valid": True,
                      "mm_bond_supported": True},
            "self_absorption": {"risk": "none"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            doc = xafs_report.export_html_report(
                Path(tmp), "weights", sample="weights",
                edge_label="Pt L3-edge", indicator_rows=[],
                table_rows=[], fit_out=payload).read_text(encoding="utf-8")
        self.assertIn("Weights claim allowed", doc)
        self.assertIn('<div class="label">Weights claim allowed</div>'
                      '<div class="value">True</div>', doc)
        self.assertIn("Not applicable (motif_weights)", doc)
        for key in ("plateau_finite", "outer_shell_supported",
                    "shell_f_test_valid", "mm_bond_supported"):
            self.assertIn(f"<tr class=''><td>{key}</td><td>Yes</td>", doc)

    def test_plot_fit_table_uses_ascii_qualification_note_without_missing_glyph(self):
        qual = result_qualification.assess_fit_qualification({
            "mode": "motif", "cn_reliable": True,
            "diagnostic_only": True, "flags": {},
        })
        note = qual.get("summary_en", "")
        self.assertTrue(note)
        self.assertTrue(note.isascii())
        rows = [["probe", "Fe-O", "6.0", "2.00", "0.004",
                 "0.0", "0.02"]]
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                xafs_report.plot_fit_table(
                    rows, Path(tmp), "probe", "Probe",
                    qualification_note=note)
            missing = [w for w in caught if "Glyph" in str(w.message)]
        self.assertFalse(missing)

    def test_fit_protocol_truth_table_and_mismatch_reasons(self):
        from fit_protocol import (build_fit_protocol,
                                  protocol_support_reasons)
        base = build_fit_protocol(
            absorber_symbol="Ni", edge="K", data_sha256="a" * 64,
            fit=_fake_fit(kweights=(2,), fit_space="r", kmin=3.0,
                          kmax=12.0, rmin=1.0, rmax=3.0, s02=0.7795),
            include_ms=False, isotropic_deltar=False,
            hetero_cocupancy=False, active_c3=[], active_c4=[],
            shared_sigma2=False, constraints_active=False,
            bvs_active=False, weight_mode=False)
        self.assertEqual(protocol_support_reasons(base), [])
        self.assertEqual(protocol_support_reasons(base, multi_site=True), [])
        self.assertTrue(protocol_support_reasons(
            dict(base, dataset_sha256="")))
        mutations = {
            "fit_space": "wt", "kweights": (),
            "active_c3": ["Ni-O"], "active_c4": ["Ni-O"],
            "shared_sigma2_mode": "groups", "constraints_active": True,
            "bvs_active": True, "weight_mode": True,
            "isotropic_deltar": True, "hetero_cocupancy": True,
        }
        for key, value in mutations.items():
            changed = dict(base, **{key: value})
            self.assertTrue(protocol_support_reasons(changed),
                            f"Did not reject protocol field {key}={value!r}")
        self.assertEqual(protocol_support_reasons(
            dict(base, kweights=(1, 2, 3))), [])
        self.assertEqual(protocol_support_reasons(
            dict(base, shared_sigma2=True, shared_sigma2_mode="all")), [])
        self.assertTrue(protocol_support_reasons(
            dict(base, kweights=(5,))))
        self.assertTrue(protocol_support_reasons(
            dict(base, include_ms=True)) == [])
        self.assertTrue(protocol_support_reasons(
            dict(base, isotropic_deltar=True), multi_site=True))
        from fit_protocol import protocol_mismatch_reasons
        mism = protocol_mismatch_reasons(
            dict(base, kweights=(3,)), base)
        self.assertTrue(any("kweights" in x for x in mism))
        auto_a = dict(base, rmin=1.0, rmax=2.3,
                      rmin_source="model_auto", rmax_source="model_auto")
        auto_b = dict(base, rmin=1.3, rmax=3.5,
                      rmin_source="model_auto", rmax_source="model_auto")
        self.assertEqual(protocol_mismatch_reasons(auto_a, auto_b), [])
        explicit_b = dict(auto_b, rmin_source="explicit",
                          rmax_source="explicit")
        self.assertTrue(protocol_mismatch_reasons(auto_a, explicit_b))

    def test_multisite_formal_cn_refuses_unsupported_protocol_without_rows(self):
        from fit_protocol import build_fit_protocol
        class _Model:
            absorber = "Fe"
            absorber_site = "Fe1"
            model_id = "test_phase"
            model_level = "crystal_cif"
            source_type = "database_cif"
            source_ref = "COD:test"
            source_cif_sha256 = "a" * 64

            def to_json(self):
                return {"model_id": self.model_id,
                        "absorber_site": self.absorber_site}

        protocol = build_fit_protocol(
            absorber_symbol="Fe", edge="K", data_sha256="b" * 64,
            fit=_fake_fit(kweights=(2,), fit_space="r", kmin=3.0,
                          kmax=12.0, rmin=1.0, rmax=3.0, s02=0.803),
            include_ms=False, isotropic_deltar=True,
            hetero_cocupancy=False, active_c3=[], active_c4=[],
            shared_sigma2=False, constraints_active=False,
            bvs_active=False, weight_mode=False)
        models = [_Model(), _Model()]
        models[1].absorber_site = "Fe2"
        gates = [SimpleNamespace(ok=True, site_weight=0.5)] * 2
        res = SimpleNamespace(data_sha256="b" * 64,
                              ft=SimpleNamespace(kmin=3.0, kmax=12.0,
                                                 kweight=2))
        out = xafs_fit.run_multi_site_formal_cn(
            res, site_models=models, gate_results=gates,
            s02=0.803, s02_source="absorber.py",
            fit_protocol=protocol)
        self.assertEqual(out["status"], "protocol_not_inherited")
        self.assertTrue(out["rows"])
        self.assertTrue(all(r.get("n_fit") == "" for r in out["rows"]))

    def test_lcf_near_degenerate_real_style_spectra_are_not_identifiable(self):
        x = np.linspace(11550.0, 11620.0, 140)
        edge = np.tanh((x - 11564.0) / 4.0)
        a = (edge + 1.0) / 2.0
        near = a * (1.0 + 2e-5) + 2e-5 * np.sin(x / 3.0)
        result = xafs_lcf._fit_subset(
            x, 0.45 * a + 0.55 * near,
            np.column_stack([a, near]), ["foil_A", "foil_B"],
            sum_to_one=True, allow_energy_shift=False)
        self.assertTrue(result["full_rank"])
        self.assertFalse(result["well_conditioned"])
        self.assertGreater(result["matrix_condition"],
                           xafs_lcf.LCF_MAX_CONDITION_NUMBER)
        self.assertFalse(result["identifiable"])
        self.assertFalse(result["reliable"])
        self.assertEqual(result["status"], "not_identifiable")
        self.assertIn("condition number", result["reject_reason"].lower())


    def test_paper_cn_table_gates_diagnostic_and_stale_qualification(self):
        import csv as _csv
        payload = {
            "mode": "motif", "cn_status": "diagnostic_only",
            "diagnostic_only": True, "cn_reliable": True,
            "cn_claim_allowed": False,
            "s02": 0.8, "cn_systematics": {"relative_1sigma": 0.30},
            "path_files": [__file__],
            "fit": {
                "delta_e0": 1.0, "r_factor": 0.02,
                "kmin": 3.0, "kmax": 12.0, "kweights": [2],
                "rmin": 1.0, "rmax": 2.2,
                "n_independent": 12.0, "n_variables": 5,
                "paths": [{"label": "M-O", "N": 4.0,
                           "R": 2.0, "sigma2": 0.003,
                           "path_file": __file__}],
            },
        }
        fd = paper_figures.load_fit(payload)
        self.assertIs(fd.diagnostic_only, True)
        rows = paper_figures.cn_rows(fd)
        self.assertIsNone(rows[0]["n"])
        self.assertEqual(rows[0]["n_text"], "gated")
        with tempfile.TemporaryDirectory() as tmp:
            path = paper_figures.write_cn_csv(fd, tmp, stem="cn_table")
            with path.open(encoding="utf-8-sig", newline="") as fh:
                row = next(_csv.DictReader(fh))
        self.assertEqual(row["N"], "")

        # A stale qualification claiming authorization cannot override raw
        # diagnostic facts when the source is an S7 fit payload.
        stale = dict(payload, qualification={
            "level": "formal_cn_qualified", "cn_claim_allowed": True,
            "diagnostic_only": False, "weights": {"applicable": False},
            "reasons": [],
        })
        fd_stale = paper_figures.load_fit(stale)
        self.assertIs(fd_stale.diagnostic_only, True)
        self.assertEqual(paper_figures.cn_rows(fd_stale)[0]["n_text"], "gated")

    def test_formal_cn_requires_protocol_inheritance_and_authorized_rows(self):
        base = {
            "mode": "motif", "cn_reliable": True, "flags": {},
            "formal_cn": {
                "status": "ok", "protocol_inherited": True,
                "rows": [{"gate_status": "passed", "n_fit": 5.5}],
            },
        }
        good = result_qualification.assess_fit_qualification(base)
        self.assertEqual(good["level"], "formal_cn_qualified")
        self.assertIs(good["cn_claim_allowed"], True)

        missing_proto = copy.deepcopy(base)
        missing_proto["formal_cn"].pop("protocol_inherited")
        q1 = result_qualification.assess_fit_qualification(missing_proto)
        self.assertEqual(q1["level"], "formal_cn_rejected")
        self.assertIs(q1["cn_claim_allowed"], False)

        bad_row = copy.deepcopy(base)
        bad_row["formal_cn"]["rows"][0]["gate_status"] = "no_cif"
        q2 = result_qualification.assess_fit_qualification(bad_row)
        self.assertEqual(q2["level"], "formal_cn_rejected")
        self.assertIs(q2["cn_claim_allowed"], False)

        from fit_protocol import protocol_mismatch_reasons
        mism = protocol_mismatch_reasons(
            {"rmin": 1.0, "rmax": 3.0},
            {"rmin": 2.0, "rmax": 3.0})
        self.assertTrue(any("rmin" in x for x in mism))

    def test_disclosure_checker_flags_optimizer_failure_and_stale_formal(self):
        from cn_disclosure import check_fit_payload
        from tests.fixtures import Fixtures
        bad = Fixtures._disclosure_payload()
        bad["flags"] = {"optimizer_failed": True,
                        "nonfinite_parameters": True}
        bad["qualification"] = {"fit_health": {"ok": False},
                                "cn_claim_allowed": True}
        issues = check_fit_payload(bad)
        joined = " | ".join(issues).lower()
        self.assertIn("optimizer", joined)
        self.assertIn("non-finite", joined)
        self.assertIn("conflicts with diagnostic", joined)
        stale = Fixtures._disclosure_payload()
        stale["formal_cn"] = {"status": "ok"}
        self.assertTrue(any("protocol_inherited" in x
                            for x in check_fit_payload(stale)))


class QualificationPhysicsContracts(Fixtures, unittest.TestCase):
    def test_paper_figure_data_marks_qualified_and_rejected_weights(self):
        actual = self.lep_fit["fit"]
        good = result_qualification.assess_fit_qualification({
            "mode": "motif_weights", "weights_reliable": True,
            "cn_reliable": False, "flags": {},
        })
        payload_good = paper_figures.fit_result_to_json(
            actual["fit"], path_files=actual["path_files"], sample="weights",
            cn_status=good["level"], diagnostic_only=False,
            qualification=good)
        fd = paper_figures.load_fit(payload_good)
        self.assertIs(fd.weights_mode, True)
        self.assertIs(fd.diagnostic_only, False)
        rows = paper_figures.cn_rows(fd)
        self.assertTrue(rows and rows[0]["n"] is not None)
        self.assertIn("N_eff", paper_figures._cn_footnote(fd))

        bad = result_qualification.assess_fit_qualification({
            "mode": "motif_weights", "weights_reliable": False,
            "cn_reliable": False, "flags": {"weight_at_bound": True},
        })
        payload_bad = paper_figures.fit_result_to_json(
            actual["fit"], path_files=actual["path_files"], sample="weights",
            cn_status=bad["level"], diagnostic_only=True,
            qualification=bad)
        fd_bad = paper_figures.load_fit(payload_bad)
        rows_bad = paper_figures.cn_rows(fd_bad)
        self.assertTrue(rows_bad)
        self.assertTrue(all(r["n"] is None and r["n_text"] == "gated"
                            for r in rows_bad))

    def test_main_figure_panel_f_never_prints_unqualified_raw_n(self):
        fout = copy.deepcopy(self.lep_fit["fit"])
        fout["diagnostic_only"] = True
        fout.pop("qualification", None)
        fout.pop("cn_claim_allowed", None)
        seen = []

        def capture(fig, *args, **kwargs):
            seen.extend(t.get_text() for ax in fig.axes for t in ax.texts)
            return []

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(xafs_plots, "_save_multi", side_effect=capture):
            xafs_plots.build_structure_main_figure(
                self.lep, fout, Path(tmp), "diag", sample="diag")
        panel = "\n".join(x for x in seen if "S₀²" in x or "Rf =" in x)
        self.assertIn("N=DIAGNOSTIC ONLY", panel)
        self.assertNotRegex(panel, r"N=\d")

        wout = copy.deepcopy(fout)
        wout.update(mode="motif_weights", weights_reliable=True,
                    cn_reliable=False, diagnostic_only=False)
        seen.clear()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(xafs_plots, "_save_multi", side_effect=capture):
            xafs_plots.build_structure_main_figure(
                self.lep, wout, Path(tmp), "weights", sample="weights")
        panel_w = "\n".join(x for x in seen if "S₀²" in x or "Rf =" in x)
        self.assertIn("N_eff=", panel_w)
        self.assertIn("WEIGHTS QUALIFIED", panel_w)
        self.assertNotIn("N=", panel_w.replace("N_eff=", ""))

    def test_sub_rayleigh_requires_pair_specific_real_constraint(self):
        from fit_single import _resolution_pair_is_constrained
        pair = {"path_a": "A", "path_b": "B"}
        labels = ["A", "B", "C"]
        self.assertFalse(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=None, path_links=[],
            ms_links=[], isotropic_deltar=False, constraints=[]))
        unrelated = [{"kind": "n_ratio", "target": "A",
                      "source": "C", "ratio": 1.5}]
        self.assertFalse(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=None, path_links=[],
            ms_links=[], isotropic_deltar=False,
            constraints=unrelated))
        self.assertTrue(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=None, path_links=[],
            ms_links=[], isotropic_deltar=False,
            constraints=[{"kind": "n_ratio", "target": "B",
                          "source": "A", "ratio": 1.5}]))
        self.assertTrue(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=[[0, 1]], path_links=[],
            ms_links=[], isotropic_deltar=False, constraints=[]))
        self.assertTrue(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=None,
            path_links=[{"target": 1, "source": 0,
                         "share_deltar": True}],
            ms_links=[], isotropic_deltar=False, constraints=[]))
        self.assertFalse(_resolution_pair_is_constrained(
            pair, labels, shared_sigma2=None,
            path_links=[{"target": 2, "source": 0,
                         "share_deltar": True}],
            ms_links=[], isotropic_deltar=False, constraints=[]))

    def test_sub_rayleigh_empty_constraint_no_longer_exempts_warning(self):
        labels = [sh["label"] for sh in self.lep_fit["fit"]["shells"]]
        fake_resolution = {
            "rayleigh_limit_A": 0.175, "delta_k": 9.0,
            "resolvable": False,
            "pair_warnings": [{
                "path_a": labels[0], "path_b": labels[1],
                "scatterer_a": "O", "scatterer_b": "N",
                "delta_z": 1, "delta_r": 0.04,
                "rayleigh_limit_A": 0.175,
                "kind": "light_element_z_degeneracy",
            }],
            "recommendation": "test",
        }
        with patch.object(
                xafs_fit.artemis,
                "check_shell_resolution_and_z_degeneracy",
                return_value=fake_resolution):
            res = copy.deepcopy(self.lep)
            res.structure = copy.deepcopy(self.lep_fit["structure"])
            out = xafs_fit.fit_identified(
                res, absorber_symbol="Fe", motif_id="lepidocrocite",
                constraints=[], verbose=False)
        self.assertIs(out["flags"]["resolution_bad"], True)
        self.assertIs(out["cn_reliable"], False)

    def test_library_m2_motif_cannot_bypass_metal_bond_ftest(self):
        from types import SimpleNamespace
        from larch.xafs import feffpath
        import athena
        import artemis
        from xafs_core import ChiK

        motif = xafs_fit._find_motif("Fe", "fe2n6_dual")
        plan = xafs_fit.select_shell_paths(
            motif, edge="K", rmin=1.0, rmax=3.4,
            kmin=3.0, kmax=12.0)
        k = np.arange(3.0, 12.0, 0.05)
        paths = []
        for sh, dat in zip(plan["shells"], plan["files"]):
            if sh.get("scatterer") == "Fe":
                continue
            p = feffpath(str(dat), s02=0.803, sigma2=0.004,
                         e0=1.0, deltar=0.0)
            p.degen = float(sh["degen"])
            p._calc_chi()
            paths.append(p)
        self.assertTrue(paths)
        chi = artemis.exafs_model_k(paths, k)
        rng = np.random.default_rng(19)
        chi = chi + rng.normal(0.0, 8e-4, size=chi.shape)
        chi_k = ChiK(k=k, chi=chi, background=np.zeros_like(k),
                     mu_norm=np.ones_like(k), rbkg=1.0)
        ft = athena.ft_to_r_space(k, chi, None, 3.0, 12.0, 2)
        mu = 1.0 + 0.01 * chi
        res = SimpleNamespace(
            chi_k=chi_k, ft=ft, absorber_symbol="Fe", structure=None,
            merged=SimpleNamespace(
                meta={"mode": "trans"}, mu=mu, i0=np.ones_like(mu),
                it=np.exp(-mu)),
            norm=SimpleNamespace(plateau=1.0), self_absorption=None,
            data_sha256="c" * 64)
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe", motif_id="fe2n6_dual",
            rmin=1.0, rmax=3.4, verbose=False)
        mm = out.get("mm_bond_ftest")
        self.assertIsInstance(mm, dict)
        self.assertEqual(mm.get("partner"), "Fe")
        self.assertIs(mm.get("significant"), False)
        self.assertIs(out["flags"]["mm_bond_unsupported"], True)
        self.assertIs(out["cn_reliable"], False)

    def test_l1_coverage_is_a_scope_gate_not_numeric_fit_failure(self):
        res = copy.deepcopy(self.lep)
        res.structure = {
            "status": "no_match", "coverage_ok": False, "ranked": [],
            "indistinguishable": [], "uncovered_peaks": [2.21],
            "l1_first_shell": {
                "geometry": "oct", "ligand": "O", "r0": 2.05,
                "rmin": 1.0, "rmax": 2.3, "N": 4.0, "N_err": 0.15,
                "R": 2.0, "R_err": 0.01, "sigma2": 0.004, "rf": 0.03,
                "delta_e0": 4.0, "n_paths": 1, "n_independent": 8.0,
                "n_variables": 4, "overfit": False,
                "rank_deficient": False, "rf_bad": False,
                "delta_e0_bad": False, "sigma2_at_bound": False,
                "n_err_bad": False, "c3_at_bound": False,
                "c3_dropped_by_nidp": False, "warning": "L1 test",
            },
        }
        res._l1_fit_artifacts = None
        out = xafs_fit.fit_identified(
            res, absorber_symbol="Fe", formal_cn=False, verbose=False)
        self.assertEqual(out["mode"], "l1_first_shell")
        self.assertIs(out["cn_reliable"], True)
        self.assertEqual(out["qualification"]["level"], "diagnostic_only")
        self.assertIs(out["qualification"]["fit_health"]["ok"], True)
        self.assertIs(out["qualification"]["cn_claim_allowed"], False)
        gate = xafs_provenance.build_gate_ledger(fit_out=out)["fit"]
        self.assertEqual(gate["status"], "failed")
        self.assertIn("coverage", gate["failed_checks"])
        self.assertEqual(gate["claims"]["qualification_level"],
                         "diagnostic_only")

    def test_formal_cn_inherits_multi_k_main_fit_on_real_ni_standard(self):
        ledger, _ = self._review_cn_fixture()
        holdout = _find("bmm_standards/Data/Ni/Ni-K-NickelHydroxide.xdi")
        proof = xafs_fit.make_s02_evidence(ledger["calibration"])
        with tempfile.TemporaryDirectory() as tmp:
            res = run_xafs.process_sample(
                [holdout], Path(tmp), absorber="Ni", fit=True,
                formal_cn=True, fit_kweights=(1, 2),
                phase_id="COD:1548811", offline=True, strict=True,
                s02=ledger["calibration"]["s02"],
                s02_source="s02_calibration:real_ledger",
                s02_evidence=proof, verbose=False)
        fout = res.fit
        self.assertEqual(fout["fit_protocol"]["kweights"], (1, 2))
        self.assertNotEqual(fout["formal_cn"]["status"],
                            "protocol_not_inherited")
        cond_proto = fout["formal_cn"].get("conditional_protocol") or {}
        self.assertEqual(cond_proto.get("kweights"), (1, 2))
        if fout["formal_cn"]["status"] == "ok":
            self.assertIs(fout["formal_cn"]["protocol_inherited"], True)
            self.assertEqual(fout["formal_cn"]["rows"][0]["kweight"], "1,2")
            self.assertEqual(fout["qualification"]["level"],
                             "formal_cn_qualified")
        else:
            self.assertIs(fout["qualification"]["cn_claim_allowed"], False)

    def test_external_ref_foil_calibration_and_guards(self):
        import athena
        import data_audit
        import xafs_pipeline
        from xafs_core import RawScan, XAFSDataError, XAFSError

        e = np.linspace(7050.0, 7450.0, 801)
        def _step_mu(e0_val):
            return 0.5 * (1.0 + np.tanh((e - e0_val) / 2.0)) + 0.05 * np.exp(-((e - (e0_val + 15.0)) / 10.0) ** 2)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Foil shifted +3.0 eV relative to Fe K edge 7112.0 eV -> expect shift = -3.0 eV
            foil_e0_true = 7115.0
            foil_path = tdir / "fe_foil_shifted.dat"
            foil_mu = _step_mu(foil_e0_true)
            np.savetxt(foil_path, np.column_stack([e, foil_mu]),
                       header="energy mu", comments="# ")
            samp_path = tdir / "fe_sample_shifted.dat"
            samp_mu = _step_mu(7117.0)  # +3.0 eV monochromator shift on sample edge 7114.0
            np.savetxt(samp_path, np.column_stack([e, samp_mu]),
                       header="energy mu", comments="# ")

            res = xafs_pipeline.process_sample(
                [samp_path], ref_foil=foil_path, absorber="Fe",
                strict=True, verbose=False)
            al = res.alignment
            self.assertIs(al["requested"], True)
            self.assertIs(al["performed"], True)
            self.assertIs(al["ok"], True)
            self.assertEqual(al["mode"], "external_ref_foil")
            self.assertIs(al["non_simultaneous_warning"], True)
            self.assertEqual(len(al["reference_sha256"]), 64)
            self.assertAlmostEqual(al["shift_eV"], -3.0, delta=0.6)
            self.assertAlmostEqual(res.e0["e0_sample"], 7114.0, delta=0.6)
            audit_ids = {c["id"] for c in data_audit.audit_preprocessing(res)["checks"]}
            self.assertIn("alignment_external_ref_foil", audit_ids)

            # Mutual exclusion: --align and --ref-foil together must fail.
            with self.assertRaises(XAFSDataError):
                xafs_pipeline.process_sample(
                    [samp_path], align=True, ref_foil=foil_path,
                    absorber="Fe", strict=True, verbose=False)

            # Excessive shift (> 50 eV) must be rejected.
            bad_foil = RawScan(energy=e + 120.0, mu=_step_mu(7112.0), meta={"mode": "trans"})
            samp_scan = RawScan(energy=e, mu=samp_mu, meta={"mode": "trans"})
            with self.assertRaises(XAFSDataError):
                athena.align_by_external_foil([samp_scan], bad_foil, 7112.0)

            # Missing foil under strict=True must raise XAFSError.
            with self.assertRaises(XAFSError):
                xafs_pipeline.process_sample(
                    [samp_path], ref_foil=tdir / "missing.dat",
                    absorber="Fe", strict=True, verbose=False)

    def test_lcf_shift_joint_jacobian_and_flat_rejection(self):
        import xafs_lcf

        x = np.linspace(-20.0, 60.0, 201)
        s1 = 0.5 * (1.0 + np.tanh((x + 4.0) / 2.5))
        s2 = 0.5 * (1.0 + np.tanh((x - 6.0) / 3.0))
        rng = np.random.default_rng(7)
        y = 0.4 * s1 + 0.6 * s2 + rng.normal(0.0, 1e-3, x.size)

        res_fix = xafs_lcf._fit_subset(
            x, y, np.column_stack([s1, s2]), ["a", "b"],
            sum_to_one=True, allow_energy_shift=False)
        res_sh = xafs_lcf._fit_subset(
            x, y, np.column_stack([s1, s2]), ["a", "b"],
            sum_to_one=True, allow_energy_shift=True)
        self.assertIs(res_sh["reliable"], True)
        self.assertIn("shift_err", res_sh)
        self.assertTrue(all(np.isfinite(res_sh["shift_err"][k]) and res_sh["shift_err"][k] > 0
                            for k in ("a", "b")))
        self.assertGreaterEqual(res_sh["weight_err"]["a"], res_fix["weight_err"]["a"] * 0.9)

        # Flat constant endmember makes shift Jacobian column zero -> not_identifiable.
        flat = np.ones_like(x)
        res_flat = xafs_lcf._fit_subset(
            x, 0.5 * s1 + 0.5 * flat, np.column_stack([s1, flat]), ["a", "flat"],
            sum_to_one=True, allow_energy_shift=True)
        self.assertIs(res_flat["identifiable"], False)
        self.assertEqual(res_flat["status"], "not_identifiable")


if __name__ == "__main__":
    unittest.main()
