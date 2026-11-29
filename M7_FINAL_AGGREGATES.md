> **Current M7 public evaluation release:** The screened cases, proxy labels, source dataset, split and reduced saved-run records are now included in [`evaluation_release/`](evaluation_release/README.md). Run `python3 -I -B evaluation_release/reproduce.py` and `python3 -I -B evaluation_release/verify_source_split.py`. Historical statements below about restricted data describe the previous release; raw HTTP journals, provider credentials, private checkpoints and complete private report evidence remain excluded. Instructor access to the full private package is separate.

# M7 — Final exploratory aggregate results

Forty previously used Validation cases, three seeds (11, 42, 77), ten matrix arms and six removal arms: 1,920 decisions. The frozen M6 Test outcomes are unchanged. A = `gemini-3.5-flash-lite`; B = `gemini-3.1-flash-lite`. In M-XY, X is the specialist model and Y the coordinator model. A1 replaces the coordinator with ordinal median and union of flags; A2 disables verification. Removal arms retain upstream saved evidence and re-execute the downstream path; if verification selects the removed domain, the system abstains. These are matched interventions, not independent end-to-end replications.

| Arm | Correct | Over | Under | Abstain | Coverage | Selective error | Proxy-HIGH under |
|---|---:|---:|---:|---:|---:|---:|---:|
| S-A | 44 | 62 | 0 | 14 | 88.33% | 58.49% | 0 |
| S-B | 45 | 66 | 0 | 9 | 92.50% | 59.46% | 0 |
| M-AA | 41 | 71 | 0 | 8 | 93.33% | 63.39% | 0 |
| M-BB | 39 | 69 | 0 | 12 | 90.00% | 63.89% | 0 |
| M-AB | 41 | 70 | 0 | 9 | 92.50% | 63.06% | 0 |
| M-BA | 39 | 69 | 0 | 12 | 90.00% | 63.89% | 0 |
| A1-A | 68 | 26 | 18 | 8 | 93.33% | 39.29% | 15 |
| A1-B | 54 | 21 | 33 | 12 | 90.00% | 50.00% | 27 |
| A2-A | 32 | 57 | 0 | 31 | 74.17% | 64.04% | 0 |
| A2-B | 24 | 57 | 0 | 39 | 67.50% | 70.37% | 0 |
| A-minus-crowd | 53 | 67 | 0 | 0 | 100.00% | 55.83% | 0 |
| A-minus-health | 52 | 45 | 18 | 5 | 95.83% | 54.78% | 18 |
| A-minus-environment | 45 | 70 | 0 | 5 | 95.83% | 60.87% | 0 |
| B-minus-crowd | 57 | 52 | 0 | 11 | 90.83% | 47.71% | 0 |
| B-minus-health | 45 | 33 | 33 | 9 | 92.50% | 59.46% | 30 |
| B-minus-environment | 42 | 66 | 3 | 9 | 92.50% | 62.16% | 3 |

Lower selective error alone is not evidence of safer decisions. Removing Health introduced proxy-HIGH under-escalations in both models. All labels are formula-derived proxies; independent human adjudication was not performed.

## Seed probe

| Agreement | A | B |
|---|---:|---:|
| Same-seed full report | 6/6 | 5/6 |
| Same-seed risk and flags | 6/6 | 5/6 |
| Same-seed risk | 6/6 | 6/6 |
| Cross-seed full report | 0/12 | 10/12 |
| Cross-seed risk and flags | 6/12 | 10/12 |
| Cross-seed risk | 12/12 | 12/12 |

Two Validation cases, two repetitions per seed/model, 24 saved reports, 25 reserved requests. Small-sample evidence, not provider determinism.

## Offline review

The restricted evidence archive is `CPCS683_FINAL_INSTRUCTOR_RECHECK_V7_PRIVATE.zip`. The private report package provides `verify_consolidated.py`; run `python3 -I -B verify_consolidated.py --v7 /path/to/authorized/V7.zip` with Python and matplotlib. The frozen source remains `df94ca581e9b1de2217ca2f5d264d684ae7aa881`. Review replay passed in the assistant working environment, not yet on the team machine for V7. Instructor access and redistribution authorization are pending. Do not publish the archive, per-case evidence, private labels, logs or credentials. This is saved-response replay, not fresh inference.
