# -*- coding: utf-8 -*-
"""artemis.py -- Stages 5-7: from FEFF scattering paths to structural parameters.

Covers the Artemis functional scope, with function names matching each term in the EXAFS equation:

    FEFF input         build_feff_input
    CIF reader         read_cif_sites (gemmi symmetry expansion to absorber-centered coordinates)
    Path calculation   run_feff6l -> load_feff_path
    Parameters         set_path_parameters (ΔR, σ², S₀², ΔE₀; N modifies path.degen directly)
    Theory spectrum    exafs_model_k (standard EXAFS equation summation)
    R-space fitting    fit_r_space (simultaneous least-squares on Re and Im of χ(R); optional N)
    Statistics         independent_points / r_factor

Dependency order: core <- io <- athena <- artemis (fitting requires FT from athena).
This module does not import larch_wt.
"""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

import athena
from xafs_core import (FitResult, PathFit, XAFSConfigError, XAFSDataError)

# ---- facade: artemis_feff.py ----
from artemis_feff import (
    expected_bond_length,
    build_feff_input,
    bcc_lattice_sites,
    octahedron_sites,
    read_cif_sites,
    cif_hetero_cocupancy_branches,
    _set_phase_source,
    phase_source_for_current_thread,
    path_total_phase,
    cif_shell_occupancy_scale,
    run_feff6l,
    load_feff_path,
    path_scatterer_symbol,
    describe_paths,
    _ELEMENTS,
    ATOMIC_NUMBER,
    HOLE_INDEX,
    COVALENT_RADII,
    BVS_R0,
    _PHASE_SOURCE_LOCK,
    _PHASE_SOURCE_LOCAL,
)

# ---- facade: artemis_stats.py ----
from artemis_stats import (
    set_path_parameters,
    exafs_model_k,
    independent_points,
    _bond_key,
    _path_ligand,
    _path_n_r,
    bond_valence_sum,
    correlated_debye_sigma2,
    nidp_scaled_error,
    sac_cluster_sites,
    diatomic_m1m2_sites,
    reconstruct_pair_distribution,
    estimate_r_noise,
    shell_f_test,
    r_factor,
    estimate_nanoparticle_size,
    compute_cowley_sro,
    check_shell_resolution_and_z_degeneracy,
    _parse_kweights,
    normalize_constraints,
    _parse_constraint_expression,
    einstein_sigma2,
    profile_chi2_contour,
    C3_LIMIT,
    C4_LIMIT,
    _LATTICE_BULK,
    HBAR2_OVER_2KB,
)

# ---- facade: artemis_fit_single.py ----
from artemis_fit_single import (
    fit_r_space,
)

# ---- facade: artemis_fit_multi.py ----
from artemis_fit_multi import (
    fit_multi_datasets,
)

# ================================================================

# ================================================================

if __name__ == "__main__":
    import sys
    import tempfile
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


    bcc_cif = "\n".join([
        "data_fe_bcc",
        "_cell_length_a 2.866",
        "_cell_length_b 2.866",
        "_cell_length_c 2.866",
        "_cell_angle_alpha 90",
        "_cell_angle_beta 90",
        "_cell_angle_gamma 90",
        "_symmetry_space_group_name_H-M 'I m -3 m'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "Fe1 Fe 0 0 0",
    ])
    with tempfile.TemporaryDirectory() as td:
        cif = Path(td) / "fe_bcc.cif"
        cif.write_text(bcc_cif, encoding="utf-8")
        sites_cif = read_cif_sites(cif, absorber="Fe", rmax=6.0)
    d_cif = sorted(round(float(np.sqrt(s[0]**2 + s[1]**2 + s[2]**2)), 4)
                   for s in sites_cif)
    d_ref = sorted(round(float(np.sqrt(s[0]**2 + s[1]**2 + s[2]**2)), 4)
                   for s in bcc_lattice_sites(2.866, 6.0))
    assert d_cif == d_ref, f"CIF expansion differs from built-in bcc: {d_cif[:8]} vs {d_ref[:8]}"
    print(f"CIF->sites check: {len(sites_cif)} neighbours agree with bcc_lattice_sites")

    workdir = Path("./_artemis_selftest")
    print("Generating feff.inp for bcc Fe foil ...")
    inp = build_feff_input(bcc_lattice_sites(2.866, 6.0), absorber="Fe", rmax=6.0,
                           title="Fe foil bcc")
    files = run_feff6l(inp, workdir)
    print(f"  Paths: {len(files)}")
    for row in describe_paths(files, 2):
        print(f"  {row['file']}: Reff={row['reff']:.3f} Å  "
              f"degeneracy={row['degeneracy']:.0f}  legs={row['legs']}")
