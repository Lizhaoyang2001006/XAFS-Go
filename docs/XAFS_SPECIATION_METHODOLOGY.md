# XAFS Speciation and Local-Structure Identification Methodology

> **Core principle:** a small R-factor does not prove a structure. Parameter correlations (N with sigma^2, Delta E0 with R) and outer-shell "sponge" effects require data-identity checks, XANES fingerprints, multi-k FT behavior, WT scatterer identification, and strict nested Hamilton F-tests.

Notation: M is the absorbing metal, L a first-shell light ligand, M-M a metal scatterer path, and S a support cation or second metal.

## Step 0: measurement mode, self-absorption, and S0^2 provenance

- Transmission `mu(E)=ln(I0/It)` directly reflects optical thickness through the edge step Delta mu.
- Concentrated or thick fluorescence samples suffer self-absorption, suppressing white-line/EXAFS amplitudes and biasing N low. Record formula, thickness, density, and geometry or use the Booth correction.
- S0^2 and N multiply in the EXAFS amplitude. Calibrate S0^2 on a standard with known crystallographic N before quantitatively interpreting sample N.

## Step 1: XANES fingerprint and LCF

Before constructing an EXAFS model:

1. **Edge position and pre-edge:** a shift to higher E generally indicates higher oxidation state; pre-edge intensity reflects symmetry breaking (tetrahedral/distorted sites versus centrosymmetric octahedra).
2. **White line and area:** compare with a metal foil and a high-valence oxide to distinguish oxidized sites, intermediate valence, or mixed metal/oxide character.
3. **LCF warning:** fit sample XANES over roughly [E0-20, E0+60] eV with pure standards. A non-negligible foil fraction (for example >10-15%) requires a metal-metal path in the subsequent structural hypotheses; do not force a single-site M-L model.

## Step 2: FT window checks and k-weight comparison

Uncorrected |chi(R)| peaks are apparent distances, typically 0.30-0.50 A shorter than true bond lengths: light M-L at true 1.9-2.1 A often appears near 1.5-1.65 A; M-M at true 2.5-2.8 A near 2.15-2.50 A; M-S at true 3.0-3.3 A near 2.60-3.05 A.

- Set rmin at the valley left of the first main peak, normally about 1.00-1.15 A and above low-R background leakage. Do not cut through the first peak.
- Set rmax to cover only target shells, often 3.1-3.3 A for two shells in catalysts. Avoid dragging noisy distant shells into the fit.
- Compare k1, k2, and k3 weights. Light backscatterers (C/N/O) dominate at low k; heavy metals/support cations persist and grow at higher k. A real heavy outer shell should not shrink monotonically from k1 to k3.

## Step 3: Morlet wavelet transform

When 1D FT peaks overlap around 2.1-3.0 A, WT separates (R,k):

- low-k maxima around 4-6 A^-1 correspond to light scatterers;
- high-k maxima around 7.5-12 A^-1 correspond to heavy M-M or M-S scatterers.

Different Z values have different backscattering phase slopes/curvatures. Fitting a heavy high-k signal with a light C/N/O phase curve can force Delta E0 toward its limit. A sudden large Delta E0 is a warning that Z or the model may be wrong. WT peaks are qualitative: boundary truncation and high-disorder Ramsauer-Townsend shifts must be checked, and a heavy outer-shell k_peak not clearly above the light first-shell ridge cannot confirm a heavy shell.

## Step 4: degrees of freedom, physical vetoes, and nested F-tests

Use `N_idp=2 Delta k Delta R/pi` with no +2, `N_var<N_idp`, advisory `N_var<=(2/3)N_idp`, and one global Delta E0.

Build a strictly nested sequence with identical k/R windows and weights:

- **M1:** first shell M-L only.
- **M2:** M-L + M-M if a high-R/high-k residual indicates metal scattering; compare `shell_f_test(M1,M2)`.
- **M3:** add M-S if M2 is preferred, or compare M-L with M-L+M-S if M-M is unnecessary; require a runnable F-test with confidence >=95%.

Physical vetoes, even when R-factor is small:

- delta R beyond about 0.15 A from an independently expected distance;
- sigma^2 pinned at the lower bound or negative;
- sigma^2 >0.015-0.020 A^2 together with an unrealistically large N (noise/outer-shell sponge);
- Delta E0 near the 15 eV bound;
- parameter uncertainty larger than the parameter's useful range.

## Step 5: typical local structures

| Species | XANES | FT/WT | Nested EXAFS expectation |
|---|---|---|---|
| Isolated single atom M-Lx-S | Strong white line/high valence; no foil LCF fraction | M-L first shell; optional high-k M-S | No essential M-M path; adding M-S is significant with physical Delta R/sigma^2 |
| Pure metal nanoparticle | Edge/white line near foil | M-M apparent peak and high-k WT lobe | M-M alone explains spectrum; no essential M-L shell |
| Mixed oxide plus metal clusters | White line between foil and oxide; LCF detects both | Low-R M-L plus high-k M-M | Both M-L and M-M are required; omitting one worsens residual or drives bounds |
| Bulk oxide M-O-M | Matches oxide standard | M-O and longer M-M paths | M-M distance follows the oxide CIF, not the metal foil |

## Step 6: closing qualitative and quantitative evidence

Formal quantitative CN requires all four: (1) XANES oxidation state agrees with the EXAFS path assignment; (2) WT positions agree with the chosen scatterer Z; (3) every retained outer shell has a significant, executable nested F-test (>=95%) and no physical veto; (4) measurement mode, self-absorption, and S0^2 provenance pass the gates. If any condition fails, retain only a clearly labelled semi-quantitative/diagnostic trend.

