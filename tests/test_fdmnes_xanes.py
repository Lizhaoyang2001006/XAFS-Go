# -*- coding: utf-8 -*-
"""Unit tests for the standalone optional scripts/fdmnes_xanes.py helper."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fdmnes_xanes.py"
_SPEC = importlib.util.spec_from_file_location("fdmnes_xanes", SCRIPT)
fdmnes_xanes = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(fdmnes_xanes)


class TestFdmnesXanes(unittest.TestCase):
    def test_pbc_cluster_drops_periodic_absorber_images(self):
        # Small 8 Å cubic cell with 1 Pt + 4 O: Radius=6.0 would catch Pt images at 8 Å?
        # Use 5 Å cell so periodic Pt images sit at 5.0 Å (< 6.0 Å radius).
        symbols = ["Pt", "O", "O"]
        coords = np.array([
            [0.1, 0.1, 0.1],
            [2.1, 0.1, 0.1],
            [4.9, 0.1, 0.1],  # wrapped image is only 0.2 Å away? Make 3.1 Å -> 2.0 Å away!
        ])
        coords[2] = [3.1, 0.1, 0.1]
        lat = fdmnes_xanes._lattice_vectors(5.0, 5.0, 5.0, 90.0, 90.0, 90.0)
        cluster, dropped = fdmnes_xanes.cut_pbc_cluster(
            symbols, coords, lat, absorber_index_1based=1, radius=5.5,
            drop_image_absorbers=True,
        )
        # Central Pt must be first at origin, and no periodic Pt images remain.
        self.assertEqual(cluster[0][0], "Pt")
        self.assertEqual(sum(1 for row in cluster if row[0] == "Pt"), 1)
        self.assertGreaterEqual(len(dropped), 6)
        # Both O neighbors must be included near 2.0 Å.
        o_dists = sorted(row[4] for row in cluster if row[0] == "O")
        self.assertAlmostEqual(o_dists[0], 2.0, places=4)
        self.assertAlmostEqual(o_dists[1], 2.0, places=4)

    def test_prepare_writes_lf_fdmnes_and_slurm_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            xyz = tdir / "pt_sac.xyz"
            xyz.write_text(
                "3\n"
                "Pt single atom test\n"
                "Pt 0.0 0.0 0.0\n"
                "O  2.0 0.0 0.0\n"
                "O  0.0 2.0 0.0\n",
                encoding="utf-8",
            )
            out = tdir / "job"
            rc = fdmnes_xanes.main([
                "prepare", str(xyz),
                "--cell", "5.0", "5.0", "5.0", "90", "90", "90",
                "--absorber-symbol", "Pt",
                "--edge", "L3",
                "--radius", "5.5",
                "--mode", "fdm",
                "--scf", "--relativism",
                "--scheduler", "slurm",
                "--fdmnes-bin", "/opt/fdmnes/fdmnes_linux",
                "--stem", "pt_site_a",
                "-o", str(out),
            ])
            self.assertEqual(rc, 0)
            fdmfile = (out / "fdmfile.txt").read_bytes()
            inp = (out / "pt_site_a.txt").read_bytes()
            slurm = (out / "pt_site_a.slurm").read_bytes()
            self.assertNotIn(b"\r\n", fdmfile)
            self.assertNotIn(b"\r\n", inp)
            self.assertNotIn(b"\r\n", slurm)
            inp_txt = inp.decode("utf-8")
            self.assertIn("Edge\n  L3", inp_txt)
            self.assertIn("SCF", inp_txt)
            self.assertIn("Relativism", inp_txt)
            self.assertIn("Convolution", inp_txt)
            self.assertIn("#SBATCH --job-name=pt_site_a", slurm.decode("utf-8"))
            man = json.loads((out / "pt_site_a_prepare_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["absorber_symbol"], "Pt")
            self.assertEqual(len(man["input_sha256"]), 64)
            self.assertGreater(len(man["dropped_image_absorbers"]), 0)
            self.assertEqual(man["fdmnes_software"]["name"], "FDMNES")
            self.assertEqual(man["fdmnes_software"]["inspected_reference_release"], "2026-11-05")
            self.assertEqual(man["fdmnes_software"]["official_url"], "https://fdmnes.neel.cnrs.fr")
            self.assertFalse(man["fdmnes_software"]["binary_bundled"])
            self.assertFalse(man["fdmnes_software"]["code_embedded_in_repository"])
            self.assertTrue(any("Bunau & Joly" in c for c in man["fdmnes_software"]["required_citations"]))

    def test_overlay_preserves_raw_columns_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            e = np.linspace(11540.0, 11620.0, 161)
            mu = 0.5 * (1.0 + np.tanh((e - 11564.0) / 3.0)) + 1.2 * np.exp(-((e - 11568.0) / 4.0) ** 2)
            exp_csv = tdir / "sample_xanes.csv"
            with exp_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["energy_eV", "mu", "pre_edge_line", "mu_norm", "mu_flat"])
                for xv, yv in zip(e, mu):
                    w.writerow([f"{xv:.4f}", f"{yv:.6f}", "0.0", f"{yv:.6f}", f"{yv:.6f}"])

            th_txt = tdir / "site_a_conv.txt"
            # Theory shifted by -5.0 eV and scaled by 2.0x.
            tx = e - 5.0
            ty = 2.0 * mu
            lines = ["  Energy    <xanes>"] + [f"  {xv:.4f}  {yv:.6e}" for xv, yv in zip(tx, ty)]
            th_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

            out = tdir / "ov"
            rc = fdmnes_xanes.main([
                "overlay",
                "--exp", str(exp_csv),
                "--theory", f"SiteA={th_txt}",
                "--norm", "post_edge",
                "-o", str(out),
            ])
            self.assertEqual(rc, 0)
            ov_csv = out / "sample_xanes_fdmnes_overlay.csv"
            self.assertTrue((out / "sample_xanes_fdmnes_overlay.png").is_file())
            with ov_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                fields = reader.fieldnames or []
                rows = list(reader)
            self.assertIn("exp_Raw", fields)
            self.assertIn("SiteA_Raw", fields)
            self.assertIn("SiteA_Plotted", fields)
            # Raw theory column preserves the unscaled 2.0x amplitude.
            self.assertAlmostEqual(
                float(rows[-1]["SiteA_Raw"]) / float(rows[-1]["exp_Raw"]),
                2.0, places=3,
            )
            man = json.loads((out / "sample_xanes_fdmnes_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(man["raw_columns_preserved"])
            self.assertEqual(man["fdmnes_software"]["inspected_reference_release"], "2026-11-05")
            self.assertAlmostEqual(man["theories"]["SiteA"]["shift_eV"], 5.0, places=2)
            self.assertLess(man["theories"]["SiteA"]["r_factor"], 1e-3)


if __name__ == "__main__":
    unittest.main()
