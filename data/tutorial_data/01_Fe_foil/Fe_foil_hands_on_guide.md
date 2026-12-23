# Fe Foil Three-Scan Hands-On Guide

Directory: `data/tutorial_data/01_Fe_foil/`

Goal: use three real scans to practise calibration, alignment, normalization, background removal, Fourier transform, and first-shell fitting, then obtain S0^2 and sigma^2 at three temperatures.

## 1. Source files

| Item | Content |
|---|---|
| Files | `fe.060`, `fe.150`, `fe.300` (about 22 KB each) |
| Source | NSLS X-11A, ring energy 2.58 GeV, collected 2002-10-03/04 |
| Content | Transmission spectra of the same Fe foil at 60 K, 150 K, and 300 K |
| Format | XDAC V1.2: header, separator, then three columns |
| Columns | Energy (eV), I0, It; transmission mu = ln(I0/It) |
| Sampling | 511 points, 6912-8963 eV |
| Edge step | ln(I0/It) is about 2.9 because the foil is thick; this is normal |

The monochromator was deliberately mis-calibrated for teaching. An apparent E0 near 7105-7106 eV before calibration is intentional. Athena/Demeter can have trouble with non-ASCII paths; copy the folder to an ASCII-only path such as `C:\EXAFS\fe_foil\` before practising.

## 2. Athena steps and checkpoints

1. **Import fe.060:** map column 1 to Energy, column 2 (I0) to Numerator, column 3 (It) to Denominator, and select the natural log. Check: an absorption edge and mu(E) data type appear.
2. **Calibrate:** choose the first derivative peak and set it to 7112 eV. Check: energy shift is about +6 to +7 eV and E0 becomes 7112.0 eV.
3. **Import fe.150 and fe.300:** use the same column mapping. Check: all three display as mu(E).
4. **Align:** align each later scan to fe.060 using energy shift only, then manually set E0 of the aligned scans to 7112 eV. Check: the scans also overlap in k^2 chi(k), not only in E space.
5. **Normalize:** choose pre-edge points around E0-150 and E0-30 eV and post-edge points around E0+150 and E0+700 eV; use normalization order 2 (order 1 if the post-edge is straight). Check: pre-edge approaches zero, post-edge oscillates around one, and edge steps are consistent within about 1%.
6. **Background removal:** Rbkg near 1.0 A, spline from E0 to Emax; inspect k weights 1, 2, and 3. Check: k^2 chi(k) shows no systematic curvature across k=2-15 A^-1 and |FT| has no large artifact below R=1 A.
7. **Forward FT:** starting values kmin=2.5, kmax=12 A^-1 (up to 15 for high-quality data), Hanning window with sill width `dk=1.0 A^-1` (resampling k-grid spacing is `0.05 A^-1`), R=0-6 A. Check: apparent first-shell peak near R=2.2 A; true Fe-Fe is about 2.48 A after phase correction.
8. **Build FEFF paths:** bcc Fe with a=2.866 A; select the first-shell Fe-Fe single-scattering path near 2.48 A.
9. **Calibrate S0^2 on the foil:** fix bcc first-shell N=8 and fit S0^2, R, sigma^2, Delta E0 over R=1.8-3.0 A. Ideal thin Fe foils typically yield S0^2 about 0.75-0.90 (R about 2.46-2.50 A, R-factor <0.02); note that this thick teaching foil (`Delta mu ~ 2.9`) exhibits thickness-suppressed amplitude (yielding `0.6566` in XAFS-Go's locked internal cross-check). Remember that this is a tutorial example, not calibration for an unknown real sample; a real measurement needs its own same-beamline standard.
10. **Fit the other temperatures:** fix S0^2 from the calibration and fit R, sigma^2, and Delta E0 for 150 K and 300 K. Check: sigma^2 increases with temperature.
11. **Export:** normalized mu(E), k^2 chi(k), and chi(R) as CSV. For publication figures, redraw with journal/author formatting rather than using Athena screenshots.

## 3. Self-check table

| Checkpoint | Expected | What a failure suggests |
|---|---|---|
| Pre-calibration E0 | 7105-7106 eV | Wrong column or data not the intentionally shifted scan |
| Energy shift | about +6 to +7 eV | Wrong derivative peak |
| Post-calibration E0 | 7112.0 eV | Calibration not applied |
| Edge step | about 2.8-3.0 and consistent | Normalization issue |
| Usable kmax | >=15 A^-1 available; reduce for noise | Excessive high-k noise |
| Apparent |FT| first peak | about 2.2 A | Background leakage or edge selection |
| Peak-height trend | 60 K > 150 K > 300 K | Temperature labels or processing error |
| S0^2 | about 0.75-0.90 for ideal thin foils (this thick foil yields ~0.66 due to thickness suppression) | Wrong N, background, thickness effect, or amplitude model |
| True R(Fe-Fe) | about 2.46-2.50 A | Wrong path/model |
| sigma^2 | roughly 0.004-0.010 A^2, increasing with T | Suspect model/data problem for <=300 K bcc Fe if >0.02 A^2 |
| R-factor | <0.02 tutorial target | Window/path problem if >0.05 |

## 4. Possible practice figures/results

Calibration overlay with 7112 eV line; normalized mu(E) at three temperatures; k^2 chi(k) with analysis window; |FT|(R) comparison; R-space data/fit/residual; sigma^2 versus temperature for a Debye-model exercise. A paper-style table should report temperature, fixed/fitted S0^2, N, phase-corrected R, sigma^2, Delta E0, and R-factor.

## 5. Common mistakes

- Using a Chinese/non-ASCII path in legacy Windows tools can break import.
- Trusting the header E0=7112 without calibrating.
- Aligning in E space without resetting E0, which misaligns k space.
- Merging the three temperatures; merge only repeated scans of the same state.
- Treating the thick-foil edge step near 2.9 as an error.

After this exercise, apply the same workflow to a real sample, but fit N rather than fixing it and calibrate S0^2 on that sample's own beamline standard. For XANES LCF practice, see `02_Fe_standards/Fe_standards.prj`, which contains alpha-FeOOH, gamma-FeOOH, Fe foil, alpha-Fe2O3, and FeS2 examples.

> Provenance: the underlying spectra and Athena example files are third-party Athena/Demeter tutorial material. This hands-on text is an English project-authored tutorial. See `data/tutorial_data/PROVENANCE.md`.

