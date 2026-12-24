# FDMNES Provenance, Version, and Integration Guide

Audit date: 2026-12-23  
Release version: `v2.1.1` (see `CITATION.cff` / GitHub Release for the tagged commit SHA)

## 1. What is and is not embedded in this repository

The repository contains **project-authored helper code** for an optional external FDMNES workflow:

- `scripts/fdmnes_xanes.py`: reads a `.cif` or `.xyz` periodic structure, cuts a spherical cluster around a selected absorber, writes FDMNES text input and `fdmfile.txt`, optionally writes a Slurm/PBS script, and overlays FDMNES `*_conv.txt` spectra with experimental XANES.
- `tests/test_fdmnes_xanes.py`: unit tests for cluster cutting, input rendering, scheduler rendering, and overlay output.
- Documentation references in `README.md` and this guide.

The repository does **not** contain the FDMNES program itself: there is no FDMNES Fortran source, compiled `fdmnes_linux` binary, official `Sim/Test_stand` examples, or official FDMNES manual in Git. The helper imports only Python standard-library modules, NumPy, optional gemmi, and optional matplotlib. It generates FDMNES input keywords; it does not copy or link FDMNES executable code.

The helper is therefore an input/output adapter and workflow template, not a bundled copy of FDMNES. Its source is covered by XAFS-Go's MIT licence. FDMNES itself remains the property of its upstream authors and is not relicensed by XAFS-Go.

## 2. Upstream source and citation requirements

The official FDMNES User's Guide supplied in the inspected package (October 2026, Yves Joly, Institut Neel/CNRS) states that the program can be freely downloaded from:

> https://fdmnes.neel.cnrs.fr

The official site was not reachable from the audit environment on 2026-12-23, but the address is printed in the local official manual. Download FDMNES only from the official site or an authorised upstream mirror, and follow the terms supplied with the package you obtain. The inspected package contains no file named `LICENSE`; free availability of the package does not by itself authorise redistribution of its binary.

Required citation stated in the manual for any publication using FDMNES:

> O. Bunau and Y. Joly, *Self-consistent aspects of x-ray absorption calculations*, Journal of Physics: Condensed Matter **21**, 345501 (2009), DOI: 10.1088/0953-8984/21/34/345501.

The manual additionally requests citations for the MUMPS sparse solver used by the default finite-difference method:

- S. A. Guda et al., *Optimized Finite Difference Method for the Full-Potential XANES Simulations: Application to Molecular Adsorption Geometries in MOFs and Metal-Ligand Intersystem Crossing Transients*, J. Chem. Theory Comput. **11**, 4512-4521 (2015), DOI: 10.1021/acs.jctc.5b00327.
- P. R. Amestoy et al., *Hybrid scheduling for the parallel solution of linear systems*, Parallel Computing **32**, 136-156 (2006), DOI: 10.1016/j.parco.2005.07.004.

See [CITATIONS.md](../CITATIONS.md) for BibTeX entries.

## 3. Reference FDMNES release verified for adapter compatibility

No FDMNES binary, example dataset, or calculation output is tracked or bundled in this repository. Adapter input keywords and convolution defaults were checked against the following official Linux package release:

| Item | Observed value |
|---|---|
| Archive | `fdmnes_Linux_2026_11_05.zip` |
| Archive SHA-256 | `7763384b858c53a1b0b4c75a643e10362f7dafbd96eb261deedf23573587a720` |
| Executable | `fdmnes_linux` (external installation; not bundled) |
| Executable SHA-256 | `5406612d677ae1740a41796744fb69959effd48c11869e0ff7aa2f47758d2fa3` |
| Executable format | ELF 64-bit LSB executable, x86-64, GNU/Linux, statically linked, with debug information, not stripped |
| Release date/version label | **2026-11-05** (archive name and first entry in `Doc/FDMNES_Modifications.txt`) |
| English manual | `Doc/Manual_Eng.pdf`, dated October 2026; SHA-256 `92c1a26d8f48044368b5802887f31bc8e1689d83c151f840920d4e1b389b694a` |

Package contents observed in the archive:

- `fdmnes_linux`: compiled Linux executable (no source code);
- `Doc/Manual_Eng.pdf`, `Doc/Manuel.pdf`, `Doc/Manual_RIXS.pdf`;
- `Doc/FDMNES_Modifications.txt`, `Doc/readme.txt`;
- `fdmfile.txt` and `run_fdmnes.command`;
- `Sim/Test_stand/in/`: upstream example inputs and auxiliary files.

The package lists no licence file. Its `Doc/readme.txt` describes the executable, example inputs, manuals, and compilation/run notes. The top of `FDMNES_Modifications.txt` is dated November 5, 2026 and labels the release as the second, less-buggy RIXS version. The same change log records reproducibility-relevant default changes on March 10, 2026: PBE96 became the default exchange-correlation potential, `Full_atom` became the default, and the default `Gamma_max` changed from 15 eV to 10 eV. Use the same FDMNES release, input keywords, convolution, and energy alignment when comparing candidates.

Status: the repository provides the helper and local installation evidence, but there is no tracked FDMNES calculation output in this commit and no evidence that a production FDMNES simulation was executed. Do not describe a structure as validated by FDMNES until actual completed outputs and their manifests are archived.

## 4. What the helper generates

`scripts/fdmnes_xanes.py` emits Unix-LF input using keywords documented in the October 2026 manual:

- `Filout`, `Range`, `Radius`;
- `Green` for multiple-scattering Green-function mode, or no `Green` for the project's `fdm` label (finite-difference default);
- `SCF`, `Relativism`, `Quadrupole` when requested;
- `Edge` for `L1`, `L2`, or `L3`; K is the FDMNES default and is omitted;
- `Absorber` with the selected one-based site index;
- `Molecule` with coordinates centered on the absorber;
- `Convolution`, `Estart`, and final `End`.

The script records a `*_prepare_manifest.json` with input hash, absorber index/symbol, edge, radius, cluster atom count, dropped periodic absorber images, options, and generated filenames. The overlay command records input hashes, explicit or automatic peak alignment, optional post-edge normalization, overlap window, R-factor, and raw plotted columns.

The helper does not choose a physically correct absorber site when several equivalent or inequivalent sites exist: if `--absorber-symbol` matches multiple atoms it uses the first and prints a warning. For a multi-site catalyst, run separate jobs with explicit `--absorber-index` values and treat each as a separate candidate.

## 5. How to install and use it with this repository

### 5.1 Keep FDMNES outside Git

Download the official package from https://fdmnes.neel.cnrs.fr and extract it outside the repository, for example:

```bash
mkdir -p "$HOME/software"
# Download fdmnes_Linux_<release>.zip from the official site into that directory.
unzip "$HOME/software/fdmnes_Linux_<release>.zip" -d "$HOME/software"
chmod +x "$HOME/software/fdmnes_Linux/fdmnes_linux"
```

Do not copy `fdmnes_linux`, FDMNES examples, manuals, or result caches into the XAFS-Go Git tree. Add local work directories to your job environment or keep them outside the checkout. The repository's `.gitignore` already excludes common caches and output directories, but external binaries should remain outside the checkout regardless.

### 5.2 Install XAFS-Go Python dependencies

```bash
python -m pip install -r requirements.txt
```

`gemmi` is required for CIF input; matplotlib is required for `overlay`.

### 5.3 Prepare a job from a DFT-relaxed structure

Start from the actual optimized structure you intend to test (CIF or XYZ). A periodic XYZ needs either a `--cell` or an extended-XYZ `Lattice="..."` header.

```bash
python scripts/fdmnes_xanes.py prepare model.cif \
  --absorber-index 1 \
  --edge L3 \
  --radius 6.0 \
  --mode fdm --scf --relativism \
  --scheduler slurm \
  --fdmnes-bin /opt/fdmnes/fdmnes_linux \
  -o fdmnes_jobs/site_a
```

The `prepare` command writes:

- `fdmfile.txt`: the FDMNES job list (`1` followed by the input filename);
- `<stem>.txt`: the calculation input;
- `<stem>.slurm` or `<stem>.pbs`: optional batch script;
- `<stem>_prepare_manifest.json`: provenance of the prepared job.

Run from the generated job directory so that `fdmfile.txt` and the referenced input are together. If your cluster requires the executable and `fdmfile.txt` in the same working directory, submit from that directory or adjust the site-local scheduler template; do not commit the adjusted absolute paths.

### 5.4 Execute FDMNES

On a workstation, run the binary in the job directory:

```bash
cd fdmnes_jobs/site_a
/opt/fdmnes/fdmnes_linux
```

On Slurm/PBS, submit the generated `<stem>.slurm` or `<stem>.pbs` after checking partition, memory, walltime, and the absolute `--fdmnes-bin` path. FDMNES writes its raw and convoluted spectra in the job directory. Archive the convoluted spectrum, log, FDMNES release label, binary hash, and completed manifest together.

### 5.5 Overlay theory and experiment

The `overlay` command accepts XAFS-Go `<stem>_xanes.csv` or a two-column spectrum for the experiment and one or more FDMNES `*_conv.txt` files:

```bash
python scripts/fdmnes_xanes.py overlay \
  --exp xafs_out/sample/sample_xanes.csv \
  --theory SiteA=fdmnes_jobs/site_a/site_a_conv.txt \
  --theory SiteB=fdmnes_jobs/site_b/site_b_conv.txt \
  --norm post_edge \
  --window 11520,11620 \
  --shift SiteA=-3.2 --shift SiteB=+1.4 \
  -o fdmnes_overlay/sample
```

Without `--shift`, each theory curve is rigidly aligned by its maximum to the experimental maximum and the manifest labels this `auto_peak_align`. Explicit shifts are preferable for publication. The overlay writes CSV columns with raw and plotted values, a PNG, and a manifest. The R-factor here is a descriptive shape metric after alignment/normalization; it is not an EXAFS fit, does not modify XAFS-Go qualification gates, and does not by itself prove a unique interface site.

## 6. Reproducibility checklist for an FDMNES result

1. Record the FDMNES release label (`2026-11-05` for the inspected package), executable SHA-256, and manual date.
2. Record the exact input structure file and SHA-256; state whether it came from CP2K, VASP, another DFT code, or an experimental CIF.
3. Record absorber index/symbol and why that site was selected; do not silently use the first matching atom for a multi-site model.
4. Record edge, radius, mode (`fdm`/`green`), SCF/relativism/quadrupole settings, energy range, Estart, convolution defaults, and any site-local edits.
5. Archive raw and convoluted outputs plus FDMNES standard output/error logs.
6. State normalization and energy-shift procedure explicitly; retain raw columns.
7. Cite Bunau & Joly (2009), and Guda et al. (2015) / Amestoy et al. (2006) for the default FDM/MUMPS path.
8. Keep FDMNES binaries and official examples outside the XAFS-Go archive.
