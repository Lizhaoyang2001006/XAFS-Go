# -*- coding: utf-8 -*-
"""
build_seed.py - generate the seed motif library (repeatable).
================================================================
Representative entries:
    crystal  lepidocrocite   gamma-FeOOH imported from the repository CIF
             hematite        alpha-Fe2O3 (R-3c, standard literature values)
             magnetite_oct   Fe3O4 (Fd-3m, 16d octahedral absorber, 2/3 of Fe)
             magnetite_tet   Fe3O4 (same framework, 8a tetrahedral absorber, 1/3)
             magnetite_mixed combined sites: chi=(1/3)chi_8a+(2/3)chi_16d
             wustite         ideal rock-salt FeO (Fm-3m)
             goethite        alpha-FeOOH (Pnma, single-crystal reference)
             fe_bcc          metallic Fe foil (Im-3m, S0^2 calibration source)
             pt_fcc          metallic Pt foil (Fm-3m, Pt L3 S0^2 source)
    cluster  fen4_planar     planar FeN4 (Fe-N-C single-site hypothesis)
             fe2_mu_oxo      dinuclear mu-oxo [Fe2O] (ZSM-5 active-site candidate)
             fe2n6_dual      Fe2N6 dual-atom site (constructed; DFT-refinable)

Usage: python _structure_lib/build_seed.py
Dependencies: repository modules (artemis/structure_lib); the script adds paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from structure_lib import Motif, import_cif, register  # noqa: E402


def main():
    made = []

    # ---- Crystal: lepidocrocite imported through the CIF importer ----
    m = import_cif(ROOT / "lepidocrocite.cif", "lepidocrocite", "Fe",
                   nuclearity="crystal",
                   source={"type": "cif", "file": "lepidocrocite.cif",
                           "ref": "COD-9002763 and related references"})
    m.notes = "gamma-FeOOH standard; pipeline baseline structure."
    made.append(register(m, overwrite=True))

    # ---- Crystal: bcc Fe (foil/particle reference) ----
    m = Motif(id="fe_bcc", absorber="Fe", kind="crystal", nuclearity="crystal",
              source={"type": "manual", "ref": "a=2.8664 Å, Im-3m (#229)"},
              cell={"a": 2.8664}, spacegroup="Im-3m",
              asym_sites=[{"el": "Fe", "x": 0.0, "y": 0.0, "z": 0.0,
                           "wyckoff": "2a"}],
              notes="Metallic Fe; S0^2 calibration source and bulk limit for alpha-Fe particles.")
    made.append(register(m, overwrite=True))

    # ---- Crystal: hematite alpha-Fe2O3 ----
    m = Motif(id="hematite", absorber="Fe", kind="crystal", nuclearity="crystal",
              source={"type": "manual", "ref": "R-3c (#167), a=5.0356 c=13.7489"},
              cell={"a": 5.0356, "c": 13.7489, "gamma": 120},
              spacegroup="R-3c",
              asym_sites=[
                  {"el": "Fe", "x": 0.0, "y": 0.0, "z": 0.3553,
                   "wyckoff": "12c"},
                  {"el": "O", "x": 0.3059, "y": 0.0, "z": 0.25,
                   "wyckoff": "18e"}],
              notes="α-Fe2O3. Fe-O 1.94x3/2.11x3, Fe-Fe 2.89/2.97/3.36.")
    made.append(register(m, overwrite=True))

    # ---- Crystal: magnetite Fe3O4 (16d octahedral absorber) ----
    m = Motif(id="magnetite_oct", absorber="Fe", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "Fd-3m (#227) origin-2, a=8.396"},
              cell={"a": 8.396}, spacegroup="F d -3 m:2",
              asym_sites=[
                  {"el": "Fe", "x": 0.125, "y": 0.125, "z": 0.125,
                   "wyckoff": "8a"},
                  {"el": "Fe", "x": 0.5, "y": 0.5, "z": 0.5,
                   "wyckoff": "16d"},
                  {"el": "O", "x": 0.2548, "y": 0.2548, "z": 0.2548,
                   "wyckoff": "32e"}],
              absorber_fract=[0.5, 0.5, 0.5],
              notes="Fe3O4 inverse spinel, absorber at the 16d octahedral site (2/3 occupancy); mixed-valence Fe2+/Fe3+, with XANES edge position below the nominal +2.67 valence. See magnetite_tet and magnetite_mixed for the full multi-site model.")
    made.append(register(m, overwrite=True))

    # ---- Crystal: magnetite 8a tetrahedral site (same framework as magnetite_oct) ----
    m = Motif(id="magnetite_tet", absorber="Fe", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "Fd-3m (#227) origin-2, a=8.396"},
              cell={"a": 8.396}, spacegroup="F d -3 m:2",
              asym_sites=[
                  {"el": "Fe", "x": 0.125, "y": 0.125, "z": 0.125,
                   "wyckoff": "8a"},
                  {"el": "Fe", "x": 0.5, "y": 0.5, "z": 0.5,
                   "wyckoff": "16d"},
                  {"el": "O", "x": 0.2548, "y": 0.2548, "z": 0.2548,
                   "wyckoff": "32e"}],
              absorber_fract=[0.125, 0.125, 0.125],
              notes="Fe3O4 inverse spinel, absorber at the 8a tetrahedral site (1/3 occupancy); first shell Fe-O 1.886 A x4. Shares the crystal framework with magnetite_oct and differs only by absorber site.")
    made.append(register(m, overwrite=True))

    # ---- Mixed sites: magnetite chi = (1/3) chi_8a + (2/3) chi_16d ----
    m = Motif(id="magnetite_mixed", absorber="Fe", kind="mixture",
              nuclearity="mixed-site",
              source={"type": "composite",
                      "ref": "Combined 8a (1/3) + 16d (2/3) sites; multi-site absorption weights equal site occupancy and match the stoichiometry."},
              components=[{"id": "magnetite_tet", "weight": 1.0 / 3.0},
                          {"id": "magnetite_oct", "weight": 2.0 / 3.0}],
              notes="Multi-site absorption: experimental chi(R) is a linear combination of chi from two absorber sites. The sites share S0^2/sigma^2/Delta E0 at fingerprint level; quantitative fitting assigns separate N values to Fe-O subshells at 1.886 and 2.060 A.")
    made.append(register(m, overwrite=True))

    # ---- Crystal: ideal stoichiometric rock-salt FeO ----
    m = Motif(id="wustite", absorber="Fe", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "FeO rock salt, Fm-3m (#225), a=4.310 Å"},
              cell={"a": 4.310}, spacegroup="Fm-3m",
              asym_sites=[
                  {"el": "Fe", "x": 0.0, "y": 0.0, "z": 0.0,
                   "wyckoff": "4a"},
                  {"el": "O", "x": 0.5, "y": 0.5, "z": 0.5,
                   "wyckoff": "4b"}],
              absorber_fract=[0.0, 0.0, 0.0],
              notes="Ideal rock-salt FeO (real material is often non-stoichiometric Fe(1-x)O); first shell Fe-O 2.155 A x6 and Fe-Fe 3.048 A x12.")
    made.append(register(m, overwrite=True))

    # ---- Crystal: goethite alpha-FeOOH (single-crystal reference) ----
    m = Motif(id="goethite", absorber="Fe", kind="crystal",
              nuclearity="crystal",
              source={"type": "cod", "id": "2211652",
                      "ref": "Yang et al. Acta Cryst E 62 (2006) i250; "
                             "Pnma, a=4.5979 b=9.9510 c=3.0178"},
              cell={"a": 4.5979, "b": 9.9510, "c": 3.0178},
              spacegroup="P b n m",
              asym_sites=[
                  {"el": "Fe", "x": 0.04893, "y": 0.853657, "z": 0.25,
                   "wyckoff": "4c"},
                  {"el": "O", "x": 0.7057, "y": 0.19914, "z": 0.25,
                   "wyckoff": "4c"},
                  {"el": "O", "x": 0.1987, "y": 0.05298, "z": 0.25,
                   "wyckoff": "4c"}],
              absorber_fract=[0.04893, 0.853657, 0.25],
              notes="alpha-FeOOH (goethite). First shell Fe-O 1.95 A x3 + 2.10 A x3; Fe-Fe 3.02 x2 / 3.31 x2 / 3.44 A x4. H coordinates are omitted (negligible backscattering and often unreliable in powder data).")
    made.append(register(m, overwrite=True))

    # ---- Cluster: planar FeN4 (Fe-N-C single-site hypothesis) ----
    # Convention: absorbing Fe is at the origin and omitted; sites contains neighbours only.
    n = 1.93
    sites = [(n, 0.0, 0.0, "N"), (-n, 0.0, 0.0, "N"),
             (0.0, n, 0.0, "N"), (0.0, -n, 0.0, "N")]
    for sx in (1, -1):
        for sy in (1, -1):
            sites.append((sx * 2.09, sy * 2.09, 0.0, "C"))  # second shell about 2.95 A
    m = Motif(id="fen4_planar", absorber="Fe", kind="cluster", nuclearity="m1",
              source={"type": "constructed",
                      "ref": "Typical FePc/DFT Fe-N distance about 1.93 A; replace with a DFT-refined geometry when available."},
              sites=[list(s) for s in sites],
              notes="Planar FeN4 plus four second-shell C atoms. Collinear N-Fe-N multiple-scattering paths are significant; fitting must allow legs != 2 (see structure_id header notes).")
    made.append(register(m, overwrite=True))

    # ---- Cluster: dinuclear mu-oxo [Fe2O] (ZSM-5 active-site candidate) ----
    # Fe1 at origin; Fe2 at +x 3.32 A; bridging O gives Fe-O=1.77 A and Fe-O-Fe about 139 degrees.
    fe2 = 3.32
    sites = [(fe2, 0.0, 0.0, "Fe"),
             (fe2 / 2, 0.62, 0.0, "O")]                     # bridging O at 1.77 A
    for dx, dy, dz in ((-1.0, 1.732, 0.0), (-1.0, -1.732, 0.0),
                       (-1.0, 0.0, 1.732)):                 # Fe1 terminal O at 2.0 A
        sites.append((dx, dy, dz, "O"))
    for dx, dy, dz in ((1.0, 1.732, 0.0), (1.0, -1.732, 0.0),
                       (1.0, 0.0, 1.732)):                  # Fe2 terminal O at 2.0 A
        sites.append((fe2 + dx, dy, dz, "O"))
    m = Motif(id="fe2_mu_oxo", absorber="Fe", kind="cluster", nuclearity="m2",
              source={"type": "constructed",
                      "ref": "Fe-O 1.77 A and angle 139 degrees taken as typical literature values for a dinuclear mu-oxo motif."},
              sites=[list(s) for s in sites],
              notes="Key assignment: Fe-Fe about 3.32 A with Fe-Fe CN=1; edge-sharing peaks of Fe2O3 particles occur nearby, so quantitative CN is needed to distinguish them.")
    made.append(register(m, overwrite=True))

    # ---- Cluster: Fe2N6 dual-atom site ----
    # Fe1 at origin, Fe2 at +x 2.45 A (direct Fe-Fe bond); each Fe has three terminal N at 1.9 A.
    fe2 = 2.45
    import math
    sites = [(fe2, 0.0, 0.0, "Fe")]
    for deg in (90.0, 210.0, 330.0):                        # Fe1 terminal N
        th = math.radians(deg)
        sites.append((1.9 * math.cos(th), 1.9 * math.sin(th), 0.0, "N"))
    for deg in (30.0, 90.0, 330.0):                         # Fe2 terminal N (outward)
        th = math.radians(deg)
        sites.append((fe2 + 1.9 * math.cos(th), 1.9 * math.sin(th), 0.0, "N"))
    m = Motif(id="fe2n6_dual", absorber="Fe", kind="cluster", nuclearity="m2",
              source={"type": "constructed",
                      "ref": "Direct Fe-Fe bond of about 2.45 A; N arrangement is approximate and requires DFT refinement."},
              sites=[list(s) for s in sites],
              notes="Fe-N-C dual-atom candidate. Fe-Fe about 2.45 A lies in the same range as alpha-Fe (2.48 A) and Fe5C2 (about 2.6 A), so misassignment risk is high; require second-shell and XANES cross-checks.")
    made.append(register(m, overwrite=True))

    # ---- B16-2: Co/Ni/Cu/Pt catalytic reference motifs ----
    # First shells lie at 1.85-2.31 A, separated from metal foils (2.49-2.77 A) and
    # the dominant NiO peak (2.95 A), preserving stress-test top-1 assignments.

    # Crystal: cuprite Cu2O (COD 1010941). Pn-3m requires explicit origin choice 1:
    # gemmi default choice 2 expands O(2a) into four O atoms, giving a wrong Cu-O x4 fingerprint.
    m = Motif(id="cu2o_cuprite_cod_1010941", absorber="Cu", kind="crystal",
              nuclearity="crystal",
              source={"type": "cod", "id": "1010941",
                      "ref": "Pn-3m (#224, origin choice 1), a=4.26 Å"},
              cell={"a": 4.26}, spacegroup="P n -3 m:1",
              asym_sites=[
                  {"el": "Cu", "x": 0.25, "y": 0.25, "z": 0.25,
                   "wyckoff": "4b"},
                  {"el": "O", "x": 0.0, "y": 0.0, "z": 0.0,
                   "wyckoff": "2a"}],
              absorber_fract=[0.25, 0.25, 0.25],
              notes="Cuprite Cu2O (COD 1010941). First shell Cu-O 2 x 1.845 A (linear two-coordinate); second shell Cu-Cu 12 x 3.012 A.")
    made.append(register(m, overwrite=True))

    # Cluster: planar M-N4 single-atom site plus carbon shell (M = Co/Ni/Cu).
    # Absorber at origin; sites contains neighbours only; C at (+/-c, +/-c, 0),
    # so the C-shell distance is sqrt(2)*c at the target value.
    for el, motif_id, r_m, r_c in (
            ("Co", "con4_planar", 1.96, 2.88),
            ("Ni", "nin4_planar", 1.92, 2.85),
            ("Cu", "cun4_planar", 1.95, 2.88)):
        c = r_c / math.sqrt(2.0)
        sites = [(r_m, 0.0, 0.0, "N"), (-r_m, 0.0, 0.0, "N"),
                 (0.0, r_m, 0.0, "N"), (0.0, -r_m, 0.0, "N")]
        for sx in (1, -1):
            for sy in (1, -1):
                sites.append((sx * c, sy * c, 0.0, "C"))
        m = Motif(id=motif_id, absorber=el, kind="cluster", nuclearity="m1",
                  source={"type": "constructed",
                          "ref": f"Planar {el}-N4 with M-N = {r_m} A and a carbon shell at {r_c} A; constructed geometry, refinable by DFT."},
                  sites=[list(s) for s in sites],
                  notes=f"M-N-C single-atom catalyst candidate: planar {el}N4 plus four second-shell C atoms. First-shell {el}-N = {r_m} A is separated from metallic scattering (>=2.49 A).")
        made.append(register(m, overwrite=True))

    # Cluster: square-planar [PtCl4]2- plus second-shell interchain Cl of alpha-PtCl2.
    # The real Pt-L3-PlatinumChloride.xdi standard has Sample.name PtCl2:
    # first shell Pt-Cl 4 x 2.31 A; |chi(R)| also has a significant 3.13 A apparent peak;
    # a second shell of 4 Cl at 3.45 A agrees with the freely fitted 3.44 A (Rf<0.01);
    # first-shell CN remains the primary conclusion.
    r2 = 3.45
    s2 = r2 / math.sqrt(3.0)
    ptcl_sites = [[2.31, 0.0, 0.0, "Cl"], [-2.31, 0.0, 0.0, "Cl"],
                  [0.0, 2.31, 0.0, "Cl"], [0.0, -2.31, 0.0, "Cl"]]
    for d in ((s2, s2, s2), (s2, -s2, -s2), (-s2, s2, -s2),
              (-s2, -s2, s2)):
        ptcl_sites.append([d[0], d[1], d[2], "Cl"])
    m = Motif(id="ptcl4_square", absorber="Pt", kind="cluster",
              nuclearity="m1",
              source={"type": "constructed",
                      "ref": "Square-planar [PtCl4]2-, Pt-Cl about 2.31 A; second-shell Cl about 3.45 A corresponds to interchain neighbours in alpha-PtCl2; matched to the Pt-L3-PlatinumChloride.xdi standard."},
              sites=ptcl_sites,
              notes="Square-planar Pt(II) chloride complex. First shell Pt-Cl 4 x 2.31 A; a second shell of 4 Cl at 3.45 A explains the observed 3.13 A apparent peak. Used to distinguish Pt foil (Pt-Pt 2.774 A) from the PtCl2 standard.")
    made.append(register(m, overwrite=True))

    # ---- Metallic fcc Pt (Pt L3 calibration source / particle reference) ----
    # Room-temperature Pt foil lattice constant; first shell
    # Pt-Pt = a/sqrt(2) = 2.774 A x12 (fcc coordination).
    m = Motif(id="pt_fcc", absorber="Pt", kind="crystal", nuclearity="crystal",
              source={"type": "manual",
                      "ref": "a=3.9231 A, Fm-3m (#225), room-temperature Pt foil"},
              cell={"a": 3.9231}, spacegroup="Fm-3m",
              asym_sites=[{"el": "Pt", "x": 0.0, "y": 0.0, "z": 0.0,
                           "wyckoff": "4a"}],
              notes="Metallic Pt; S0^2 calibration source at Pt L3 (11564 eV). First shell Pt-Pt 2.774 A x12; second shell 3.924 A x6.")
    made.append(register(m, overwrite=True))

    # ---- B18-2: Au/Mo/Cr/Zn metal-foil seeds for runtime --s02 calibration ----
    # Static absorber.py keeps s02=None (#60 contract); S0^2 is supplied only via --s02
    # at runtime, with the same calibration logic as Fe/Co/Ni/Cu/Pt.
    m = Motif(id="au_fcc", absorber="Au", kind="crystal", nuclearity="crystal",
              source={"type": "manual",
                      "ref": "a=4.0782 A, Fm-3m (#225), room-temperature Au foil"},
              cell={"a": 4.0782}, spacegroup="Fm-3m",
              asym_sites=[{"el": "Au", "x": 0.0, "y": 0.0, "z": 0.0,
                           "wyckoff": "4a"}],
              notes="Metallic Au. First shell Au-Au 2.8837 A x12; second shell 4.0782 A x6.")
    made.append(register(m, overwrite=True))

    m = Motif(id="mo_bcc", absorber="Mo", kind="crystal", nuclearity="crystal",
              source={"type": "manual",
                      "ref": "a=3.1470 A, Im-3m (#229), room-temperature Mo foil"},
              cell={"a": 3.1470}, spacegroup="Im-3m",
              asym_sites=[{"el": "Mo", "x": 0.0, "y": 0.0, "z": 0.0,
                           "wyckoff": "2a"}],
              notes="Metallic bcc Mo (N1=8). First shell Mo-Mo 2.7254 A x8; second shell 3.1470 A x6.")
    made.append(register(m, overwrite=True))

    m = Motif(id="cr_bcc", absorber="Cr", kind="crystal", nuclearity="crystal",
              source={"type": "manual",
                      "ref": "a=2.8846 A, Im-3m (#229), room-temperature Cr foil"},
              cell={"a": 2.8846}, spacegroup="Im-3m",
              asym_sites=[{"el": "Cr", "x": 0.0, "y": 0.0, "z": 0.0,
                           "wyckoff": "2a"}],
              notes="Metallic bcc Cr. First shell Cr-Cr 2.4981 A x8.")
    made.append(register(m, overwrite=True))

    m = Motif(id="zn_hcp", absorber="Zn", kind="crystal", nuclearity="crystal",
              source={"type": "manual",
                      "ref": "a=2.6649 A, c=4.9468 A, P63/mmc (#194), room-temperature Zn"},
              cell={"a": 2.6649, "b": 2.6649, "c": 4.9468,
                    "alpha": 90, "beta": 90, "gamma": 120},
              spacegroup="P 63/m m c",
              asym_sites=[{"el": "Zn", "x": 1.0 / 3.0, "y": 2.0 / 3.0,
                           "z": 0.25, "wyckoff": "2c"}],
              notes="Metallic hcp Zn. In-plane Zn-Zn 2.6649 A x6; out-of-plane 2.9131 A x6 (non-ideal c/a=1.856).")
    made.append(register(m, overwrite=True))

    # ---- B20-1: core electrocatalysis oxides/hydroxides ----
    # Crystallographic parameters pre-validated on real BMM standards; first shells lie at
    # 1.92-2.13 A, separated from metal foils (>=2.49 A) so metallic top-1 is not displaced.

    # Rock-salt CoO (Fm-3m): Co-O 6 x 2.1306 A, Co-Co 12 x 3.0131 A.
    m = Motif(id="coo_rocksalt", absorber="Co", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "Fm-3m (#225), a=4.2612 Å"},
              cell={"a": 4.2612}, spacegroup="Fm-3m",
              asym_sites=[
                  {"el": "Co", "x": 0.0, "y": 0.0, "z": 0.0,
                   "wyckoff": "4a"},
                  {"el": "O", "x": 0.5, "y": 0.5, "z": 0.5,
                   "wyckoff": "4b"}],
              notes="Rock-salt CoO. First shell Co-O 6 x 2.131 A; second shell Co-Co 12 x 3.013 A; reference phase for the Co-K-CoO standard.")
    made.append(register(m, overwrite=True))

    # Spinel Co3O4 two sites: 8a tetrahedral (1/3) + 16d octahedral (2/3).
    co3o4_asym = [
        {"el": "Co", "x": 0.125, "y": 0.125, "z": 0.125,
         "wyckoff": "8a"},
        {"el": "Co", "x": 0.5, "y": 0.5, "z": 0.5,
         "wyckoff": "16d"},
        {"el": "O", "x": 0.263, "y": 0.263, "z": 0.263,
         "wyckoff": "32e"}]
    m = Motif(id="co3o4_tet", absorber="Co", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "Fd-3m:2 (#227 origin 2), a=8.084 Å"},
              cell={"a": 8.084}, spacegroup="F d -3 m:2",
              asym_sites=co3o4_asym, absorber_fract=[0.125, 0.125, 0.125],
              notes="Co3O4 tetrahedral 8a site (1/3 of Co). First shell Co-O 4 x 1.932 A; combines with the octahedral site in the mixed spectrum.")
    made.append(register(m, overwrite=True))

    m = Motif(id="co3o4_oct", absorber="Co", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "Fd-3m:2 (#227 origin 2), a=8.084 Å"},
              cell={"a": 8.084}, spacegroup="F d -3 m:2",
              asym_sites=co3o4_asym, absorber_fract=[0.5, 0.5, 0.5],
              notes="Co3O4 octahedral 16d site (2/3 of Co). First shell Co-O 6 x 1.922 A; second shell Co-Co 6 x 2.858 A.")
    made.append(register(m, overwrite=True))

    m = Motif(id="co3o4_mixed", absorber="Co", kind="mixture",
              nuclearity="mixed-site",
              source={"type": "manual",
                      "ref": "Co3O4 spinel 8a:16d = 1:2 site weighting."},
              components=[{"id": "co3o4_tet", "weight": 1.0 / 3.0},
                          {"id": "co3o4_oct", "weight": 2.0 / 3.0}],
              notes="Combined Co3O4 sites: chi = (1/3) chi_tet + (2/3) chi_oct. Blind test on the real Co-K-Co3O4 standard ranks this motif top-1 (score about 0.025).")
    made.append(register(m, overwrite=True))

    # beta-Ni(OH)2 brucite (P-3m1): Ni-O 6 x 2.070 A, Ni-Ni 6 x 3.126 A.
    m = Motif(id="ni_oh2_brucite", absorber="Ni", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "P-3m1 (#164), a=3.126 c=4.605 Å"},
              cell={"a": 3.126, "b": 3.126, "c": 4.605,
                    "alpha": 90, "beta": 90, "gamma": 120},
              spacegroup="P -3 m 1",
              asym_sites=[
                  {"el": "Ni", "x": 0.0, "y": 0.0, "z": 0.0,
                   "wyckoff": "1a"},
                  {"el": "O", "x": 1.0 / 3.0, "y": 2.0 / 3.0, "z": 0.22,
                   "wyckoff": "2d"}],
              notes="Layered beta-Ni(OH)2 brucite. First shell Ni-O 6 x 2.070 A; second shell Ni-Ni 6 x 3.126 A; H omitted (negligible backscattering).")
    made.append(register(m, overwrite=True))

    # Monoclinic tenorite CuO (C2/c): Cu-O 4 x 1.956 A.
    m = Motif(id="cuo_tenorite", absorber="Cu", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "C2/c (#15), a=4.6837 b=3.4226 c=5.1288 Å, "
                             "beta=99.54°"},
              cell={"a": 4.6837, "b": 3.4226, "c": 5.1288,
                    "alpha": 90, "beta": 99.54, "gamma": 90},
              spacegroup="C 1 2/c 1",
              asym_sites=[
                  {"el": "Cu", "x": 0.25, "y": 0.25, "z": 0.0,
                   "wyckoff": "4c"},
                  {"el": "O", "x": 0.0, "y": 0.4184, "z": 0.25,
                   "wyckoff": "4e"}],
              absorber_fract=[0.25, 0.25, 0.0],
              notes="Tenorite CuO. First shell Cu-O 4 x 1.956 A (distorted square planar); Cu-Cu 2.900/3.083 A; reference phase for the Cu-CuO standard.")
    made.append(register(m, overwrite=True))

    # Layered hexagonal beta-PtO2 reference (P-3m1): Pt-O 6 x 2.047 A, Pt-Pt 6 x 3.100 A.
    m = Motif(id="pto2_beta", absorber="Pt", kind="crystal",
              nuclearity="crystal",
              source={"type": "manual",
                      "ref": "P-3m1 (#164), a=3.100 c=4.161 Å"},
              cell={"a": 3.100, "b": 3.100, "c": 4.161,
                    "alpha": 90, "beta": 90, "gamma": 120},
              spacegroup="P -3 m 1",
              asym_sites=[
                  {"el": "Pt", "x": 0.0, "y": 0.0, "z": 0.0,
                   "wyckoff": "1a"},
                  {"el": "O", "x": 1.0 / 3.0, "y": 2.0 / 3.0, "z": 0.24,
                   "wyckoff": "2d"}],
              notes="Layered hexagonal beta-PtO2 reference phase. First shell Pt-O 6 x 2.047 A; second shell Pt-Pt 6 x 3.100 A; used to distinguish Pt oxides/hydroxides.")
    made.append(register(m, overwrite=True))

    print("Registered motifs:")
    for p in made:
        try:
            label = p.relative_to(ROOT)
        except ValueError:
            label = p
        print(f"  {label}")


if __name__ == "__main__":
    main()
