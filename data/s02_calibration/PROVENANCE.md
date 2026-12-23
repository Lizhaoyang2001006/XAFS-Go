# S0^2 Calibration Self-Test Artefacts

The files in this directory are project-generated calibration outputs and gate records, not experimental calibration certificates for users' samples. They were produced from NIST BMM spectra, IIT-Lytle Farrel Lytle Memorial Database spectra, and project-built calibration motifs.

- NIST BMM sources are committed under `data/bmm_standards/` and governed by the NIST licence there.
- Raw IIT-Lytle spectra for Rh, Pd, Ag, Ir, Ce, and U are not committed. The IIT-Lytle public root is http://ixs.iit.edu/data/Farrel_Lytle_data/; no explicit redistribution licence was found on its directory pages or AAAREADME.
- `Ru/corrected_standard.dat` is derived from the committed NIST BMM RuO2 spectrum by negating the xmu sign; its first line is the modification notice.

Raw IIT-Lytle spectra are omitted from this release archive; only derived self-test JSON summaries recording source filenames and SHA-256 hashes are included for software gate verification. See [data/PROVENANCE.md](../PROVENANCE.md) and [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

