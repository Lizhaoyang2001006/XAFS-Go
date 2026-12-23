# Citing XAFS-Go and Its Dependencies

XAFS-Go version 2.1.0 is the tagged release prepared for Zenodo archival deposition (see [CITATION.cff](./CITATION.cff) and the GitHub Release for the exact tagged commit SHA). A Zenodo DOI has not yet been assigned; add the DOI to `CITATION.cff` and here after the first deposition.

## 1. Citing the software

Suggested software citation before a Zenodo DOI exists:

> Li, Zhaoyang (Lizhaoyang2001006). (2026). *XAFS-Go: Physics-gated automated XAFS/EXAFS processing, structure identification, and quantitative CN fitting pipeline* (Version 2.1.0) [Computer software]. National Engineering Research Center For Fine Petrochemical Intermediates, State Key Laboratory of Low Carbon Catalysis and Carbon Dioxide Utilization, Lanzhou Institute of Chemical Physics, Chinese Academy of Sciences, Lanzhou, China; University of Chinese Academy of Sciences, Beijing, China. https://github.com/Lizhaoyang2001006/XAFS-Go

After a Zenodo DOI is assigned, cite the archived version and include the DOI.

## 2. Data and third-party research resources

### NIST BMM XAS reference collection

```bibtex
@dataset{ravel2025bmm,
  author       = {Ravel, Bruce},
  title        = {A collection of X-ray Absorption Spectroscopy data of metals, stable oxides, and other common compounds measured at NIST's Beamline for Materials Measurement},
  publisher    = {National Institute of Standards and Technology},
  year         = {2025},
  version      = {1.0.0},
  doi          = {10.18434/mds2-4032},
  url          = {https://doi.org/10.18434/mds2-4032}
}
```

The upstream dataset README supplied with the repository says version 1.0.0; the DOI metadata reported version 1.0.1 on 2026-12-23. State the exact version you downloaded when citing.

### Crystallography Open Database

```bibtex
@article{grazulis2009cod,
  author  = {Grazulis, Saulius and Chateigner, Daniel and Downs, Robert T. and Yokochi, A. F. T. and Quiros, Miguel and Lutterotti, Luca and Manakova, Elena and Butkus, Jonas and Moeck, Peter and Le Bail, Armel},
  title   = {Crystallography Open Database -- an open-access collection of crystal structures},
  journal = {Journal of Applied Crystallography},
  year    = {2009},
  volume  = {42},
  pages   = {726--729},
  doi     = {10.1107/S0021889809016690}
}
```

Cite the original structure paper recorded in each deposited CIF when using a specific phase. The 44 entries present in this repository are listed in [docs/COD_ENTRIES.md](./docs/COD_ENTRIES.md).

### Demeter / Athena tutorial data

```bibtex
@article{ravel2005athena,
  author  = {Ravel, Bruce and Newville, Matthew},
  title   = {ATHENA and ARTEMIS: Interactive Graphical Data Analysis using IFEFFIT},
  journal = {Physica Scripta},
  year    = {2005},
  volume  = {T115},
  pages   = {1007},
  doi     = {10.1238/Physica.Topical.115a01007}
}
```

### Lepidocrocite and goethite structure sources

- A. S. Zhukhlistov, *Crystal structure of lepidocrocite FeO(OH) from the electron-diffractometry data*, Crystallography Reports **46**, 730-733 (2001), DOI: 10.1134/1.1405857.
- A. L. Yang, Y. Lu, R. T. Downs, and G. Costin, *Goethite, alpha-FeO(OH), from single-crystal data*, Acta Crystallographica E **62**, i250-i252 (2006), DOI: 10.1107/S1600536806047258.

The primary experimental crystal-structure reference for `lepidocrocite.cif` is Zhukhlistov (2001), DOI `10.1134/1.1405857`. The legacy header comment `"Guo & Barnard, PCCP 14 (2012) 3306"` does not match a verified article (cf. H. Guo and A. S. Barnard, *Phys. Chem. Chem. Phys.* **13**, 17864-17869 (2011), DOI: `10.1039/c1cp22508a`) and should not be cited in place of Zhukhlistov (2001).

### IIT-Lytle Farrel Lytle Memorial Database

Raw IIT-Lytle spectra are not redistributed in this repository. The public data root used for the calibration records is:

> Farrel Lytle Memorial Database, International X-ray Absorption Society / Illinois Institute of Technology, http://ixs.iit.edu/data/Farrel_Lytle_data/

No explicit licence statement was found on the directory pages or `AAAREADME` at audit time. If a publication uses the derived calibration values for Rh, Pd, Ag, Ir, Ce, or U, disclose the source filenames and note that raw spectra are available from the IIT-Lytle database.

## 3. Software and method citations

### FDMNES

The required primary citation stated in the FDMNES October 2026 manual is:

```bibtex
@article{bunau2009fdmnes,
  author  = {Bunau, Oana and Joly, Yves},
  title   = {Self-consistent aspects of x-ray absorption calculations},
  journal = {Journal of Physics: Condensed Matter},
  year    = {2009},
  volume  = {21},
  pages   = {345501},
  doi     = {10.1088/0953-8984/21/34/345501}
}
```

For the default finite-difference method, which uses the MUMPS sparse solver, the manual also asks users to cite:

```bibtex
@article{guda2015fdm,
  author  = {Guda, Sergey A. and Guda, Alexander A. and Soldatov, Mikhail A. and Lomachenko, Kirill A. and Bugaev, Aram L. and Lamberti, Carlo and Gawelda, Wojciech and Bressler, Christian and Smolentsev, Grigory and Soldatov, Alexander V. and Joly, Yves},
  title   = {Optimized Finite Difference Method for the Full-Potential XANES Simulations: Application to Molecular Adsorption Geometries in MOFs and Metal--Ligand Intersystem Crossing Transients},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2015},
  volume  = {11},
  pages   = {4512--4521},
  doi     = {10.1021/acs.jctc.5b00327}
}

@article{amestoy2006mumps,
  author  = {Amestoy, Patrick R. and Guermouche, Abdou and L'Excellent, Jean-Yves and Pralet, Stephane},
  title   = {Hybrid scheduling for the parallel solution of linear systems},
  journal = {Parallel Computing},
  year    = {2006},
  volume  = {32},
  number  = {2},
  pages   = {136--156},
  doi     = {10.1016/j.parco.2005.07.004}
}
```

The finite-difference method is also described in Y. Joly, Phys. Rev. B **63**, 125120 (2001), DOI: 10.1103/PhysRevB.63.125120.

### xraylarch and FEFF

```bibtex
@article{newville2013larch,
  author  = {Newville, Matthew},
  title   = {Larch: An Analysis Package for XAFS and Related Spectroscopies},
  journal = {Journal of Physics: Conference Series},
  year    = {2013},
  volume  = {430},
  pages   = {012007},
  doi     = {10.1088/1742-6596/430/1/012007}
}
```

When FEFF paths or `feff6l` are used through xraylarch, retain the FEFF citation and licence information supplied by the xraylarch/FEFF distributions.

## 4. Minimum citation block for a paper

At minimum, a paper using this repository should cite: (1) XAFS-Go and its archived DOI; (2) NIST BMM DOI `10.18434/mds2-4032` if any bundled reference spectra or calibration artefacts were used; (3) the original papers for each COD phase used in a fit, plus the COD database paper; (4) Demeter/Athena and the relevant original experiment papers if tutorial data were used; and (5) FDMNES citations from above if FDMNES calculations are reported.
