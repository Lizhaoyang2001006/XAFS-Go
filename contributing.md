# Contributing to XAFS-Go

Thank you for contributing to this XAFS processing and quantitative-analysis pipeline. XAFS-Go is intended for reproducible research and publication-grade workflows. Read [AGENTS.md](./AGENTS.md) before changing code.

## Core scientific rules

1. **Physical validity comes before fit residuals.** Never relax physical gates to make an R-factor look better, and do not add free variables until the fit becomes overparameterized.
2. **Degrade honestly on anomalies.** When parameters leave physically defensible ranges, return the L1 first-shell result or mark the result unreliable. Do not conceal a failed fit.
3. **Follow the architecture constitution in AGENTS.md**
   - Keep the twelve locked elements (Cr, Mn, Zn, Mo, Ru, Rh, Pd, Ag, Ir, Au, Ce, U) at `s02=None, calibrated=False`. The Fe oxide production value 0.803 is locked.
   - Enforce the Stern independent-point rule without adding 2. Higher shells beyond the variable budget are truncated.
   - Use one global Delta E0 for all paths in a multi-shell fit.
   - Refuse quantitative CN when concentrated-sample fluorescence self-absorption is uncorrected (`cn_reliable=False`).

## Local development

```bash
git clone https://github.com/Lizhaoyang2001006/XAFS-Go.git
cd XAFS-Go
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The verified environment is Python 3.13.5 with the pins in `requirements-lock.txt`. Core numerical work uses NumPy and SciPy; full processing and FEFF paths use xraylarch. The repository does not redistribute FEFF or FDMNES binaries. FDMNES integration is documented in [docs/FDMNES.md](./docs/FDMNES.md).

## Extension rules

### Catalytic motifs and `catalytic_builder.py`

- Put the absorbing atom at the Cartesian origin (0, 0, 0).
- Any stochastic Gaussian disorder must use a fixed seed (default 42) so results and tests are reproducible.
- Keep dynamically generated structures and FEFF work in `_dynamic_cache/<hash>/`; do not mutate the static motif index.

### Reports and figures

- Bond lengths in CSV, Markdown, PNG, and HTML outputs are FEFF phase-corrected fitted values.
- Raw |chi(R)| peak positions are apparent distances and must remain labelled "apparent / not phase-corrected"; compare them with the phase-corrected panel in `*_shell_dissection.png`.
- Preserve the output schema and the seven-column `_fit_table.csv` baseline unless a reviewed change explicitly updates contracts and tests.

## Pull requests and checks

Run before opening a pull request:

```bash
python run_ci.py
python regression_test.py
```

Confirm in the PR description that:

- [ ] No R-factor, Delta E0, structure-score, or self-absorption gate was relaxed.
- [ ] The twelve locked absorber constants were not changed.
- [ ] `run_ci.py` and `regression_test.py` pass locally.
- [ ] New behavior has tests or a reproducible validation script.
- [ ] Relevant documentation was updated.
- [ ] Third-party provenance and citations were updated if data or external tools were added.

## Issues

Include the absorber and measurement mode (transmission/fluorescence), the exact CLI command, the terminal traceback, and relevant `*_indicators.csv` / `*_meta.json` records. Do not upload confidential raw beamtime data to a public issue.

