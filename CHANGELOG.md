# Changelog

## 2026-12-04 — Final manuscript documentation alignment

- Clarify that the public evaluation release reproduces the frozen scores, all 16 empirical tables (109 data rows), and empirical figures. Restricted artifacts are needed for additional trace, provenance and narrative checks.
- Clarify descriptive architecture labels: the generalist and coordinator receive the shared frozen ML prediction; specialists receive only their authorized domain observations.
- Retain the original public evaluation release at [cec36b92fbdf9fb176201062414f39a38e1b3cb6](https://github.com/arwa17/Hajj-risk-project/tree/cec36b92fbdf9fb176201062414f39a38e1b3cb6).

This documentation revision does not change the experimental implementation, saved decisions, data, prompts, scoring or statistical computations. No new inference or training is part of this revision. For empirical reproduction, use the commands in [report_rebuild/README.md](report_rebuild/README.md). The final manuscript's Fig. 1 remains the authoritative rendering of the descriptive architecture.
