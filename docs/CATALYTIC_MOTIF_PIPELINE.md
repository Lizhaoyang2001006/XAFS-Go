# XAFS Modeling for Non-Ideal Catalytic Systems

This workflow covers single-atom catalysts (SACs), supported interfaces such as Pd/TiO2, lattice dopants/substitutional solid solutions, and strongly disordered or amorphous structures. One architecture handles all four archetypes while the same Stern independent-point and global-constraint gates remain in force.

## Quick commands

### Single-atom catalyst: M-N4 with an axial ligand

```bash
python run_xafs.py data/Fe_SAC.xdi --absorber Fe --fit \
  --catalytic-model "sac:N4@1.98,axial=O@2.12,C@2.88" \
  --fit-rmin 1.0 --fit-rmax 3.2 -o xafs_out/Fe_SAC
```

The central absorber is fixed at the origin. Four planar N atoms are placed in the xy plane, an optional axial ligand is placed on z, and eight carbon support atoms form the next-neighbour shell. All paths share one global Delta E0. Do not freely fit independent M-C, M-N, and M-O paths from the same first-shell distance region. Enforce physical upper bounds such as N(M-N)<=4.2 and N(M-O)<=2.1.

### Supported interface: Pd/TiO2(110)

```bash
python run_xafs.py data/Pd_TiO2.xdi --absorber Pd --fit \
  --phase-cif models/Pd_TiO2_interface.cif \
  --fit-kweights 1,2,3 --fit-rmin 1.2 --fit-rmax 3.6 \
  --constraints "dR(Pd-Ti@3.20)=1.60*dR(Pd-O@2.00)" -o xafs_out/Pd_TiO2
```

Build the cluster from the support surface (for example TiO2(110)), anchor Pd at a surface vacancy or step site, and cut all atoms within `rcut` (about 5 A). Typical shells are Pd-O around 2.00 A, subsurface Pd-Ti around 3.20 A, and Pd-Pd around 2.75 A when a metal phase is present. The geometric relation `Delta R(Pd-Ti)=1.60*Delta R(Pd-O)` uses support rigidity without spending an extra independent variable. Check that the 3.20 A WT maximum lies near the Ti signature (about 6.5 A^-1) rather than the Pd-Pd region (about 9.5 A^-1).

### Lattice doping: Fe in TiO2

```bash
python run_xafs.py data/Fe_TiO2.xdi --absorber Fe --fit \
  --phase-cif models/rutile_TiO2.cif \
  --isotropic-deltar --fit-rmax 3.2 -o xafs_out/Fe_TiO2
```

Substitute the dopant at the cation site and activate `--isotropic-deltar`. All bond-length changes scale through one strain parameter, `Delta R_j = alpha * R0_j`, with one global Delta E0 and a shared sigma^2 when appropriate. This reduces parameter correlation and protects the independent-point budget.

### Strong static disorder: amorphous or high-temperature hydrated oxide

```bash
python run_xafs.py data/amorphous_Co.xdi --absorber Co --fit \
  --fit-motif co3o4_oct --vary-c3 first \
  --fit-rmin 1.0 --fit-rmax 2.2 -o xafs_out/amorphous_Co
```

An asymmetric distance distribution adds a third cumulant to the EXAFS phase:

```text
chi(k) proportional to sin(2kR - (4/3) C3 k^3 + phase) exp(-2 sigma^2 k^2)
```

Allow C3 only for a well-supported first-shell model; typical physical first-shell anharmonicity is around `|C3| <= ~1.0e-3 A^3` (the optimizer search bound is `C3_LIMIT = 0.01 A^3`, flagging `c3_at_bound` and disabling CN at `>= 0.8 * C3_LIMIT = 0.008 A^3`). Report C3 and the distribution diagnostics; do not use it to hide a bad model.

## Reporting template

A paper table for the Pd/TiO2 example should state shell, scatterer, N, phase-corrected R, sigma^2, the shared global Delta E0, and R-factor. State that the cluster is constructed/non-periodic, give the source CIF and construction rule, k and R windows, k weights, N_idp and N_var, and S0^2 source. Do not present illustrative values here as results from a user's data. Report phase-corrected FEFF distances, never raw FT peak positions.

For any formal CN claim, follow [CN_REPORTING_STANDARD.md](./CN_REPORTING_STANDARD.md) and retain the provenance record produced by the pipeline. Constructed clusters are normally diagnostic unless an independent structural basis and all gates justify a stronger claim.

