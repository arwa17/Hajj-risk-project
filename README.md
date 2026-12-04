# CPCS683 — HajjGuard-MAS (Group 8)

**Course:** Advanced Artificial Intelligence · **Scope:** M5–M7, controlled synthetic crowd-risk evaluation. This is a research prototype, not a real operational safety system.

## Reproduce the evaluation directly from GitHub

The original public evaluation release is permanently identified by commit [`cec36b92fbdf9fb176201062414f39a38e1b3cb6`](https://github.com/arwa17/Hajj-risk-project/tree/cec36b92fbdf9fb176201062414f39a38e1b3cb6). Subsequent documentation-only changes do not alter the frozen experiments or their evaluation inputs. For the historical snapshot, check out that exact commit after cloning. See [CHANGELOG.md](CHANGELOG.md) for the final report alignment.

```bash
git clone https://github.com/arwa17/Hajj-risk-project.git
cd Hajj-risk-project
python3 -I -B evaluation_release/reproduce.py
python3 -I -B evaluation_release/verify_source_split.py
```

The first command for reproduction recomputes the original M6 scores (1,303 sealed fields), M7 outcomes and per-seed/per-role usage (1,920 decisions), 24 seed-probe reports, 61 matched original-settings reruns and 90 deterministic median-gate comparisons. The second verifies the exact source CSV, original split and 70 case/label/observation links. These use Python's standard library and require **no API key, no Gemini requests**. Expected markers: `PUBLIC_REPLAY: PASS` and `SOURCE_SPLIT_REPLAY: PASS`.

- [Evaluation release and data documentation](evaluation_release/README.md)
- [Frozen Test cases and proxy labels](evaluation_release/cases/test/)
- [Frozen Validation cases and proxy labels](evaluation_release/cases/validation/)
- [Source dataset](evaluation_release/source_dataset.csv) and [original row split](evaluation_release/row_splits.csv)
- [M5/M6 results](RESULTS_SUMMARY.md) · [Final M7 aggregate results](M7_FINAL_AGGREGATES.md)

The data folder includes the exact frozen 10,000-row synthetic source, 30 Test cases, 40 Validation cases, 21 clean-reference inputs, 234 reduced M6 runs and 1,920 projected M7 decisions. The source is [Hajj and Umrah Crowd Management Dataset](https://www.kaggle.com/datasets/ziya07/hajj-and-umrah-crowd-management-dataset), ziya07, Kaggle. The team confirms CC0 1.0 as shown on the source's license page; the deed permits redistribution subject to other applicable rights. Dataset-specific license metadata was not independently retrieved in the review environment. All source and release hashes are retained. Raw HTTP bodies, request headers, keys, private journals and model binaries remain excluded. The labels are formula-derived proxies, not independent human ground truth; public data must never be added to inference prompts.

## Working system: offline demo and tests

The frozen implementation is unchanged (`df94ca581e9b1de2217ca2f5d264d684ae7aa881`). Use Python 3.12 and the pinned dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B -m examples.offline_demo
mkdir -p "$HOME/.hajj-risk-test-tmp"
chmod 700 "$HOME/.hajj-risk-test-tmp"
TMPDIR="$HOME/.hajj-risk-test-tmp" \
  env -u GEMINI_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY \
  python -B -m unittest discover -s tests/study -p 'test_*.py' -t tests/study
```

The scripted demo exercises ISSUE, VERIFY → ISSUE and VERIFY → ABSTAIN with no live provider calls. The private-fixture test may be skipped; it is not evidence of full raw-data provenance. A clean extracted frozen-source snapshot passed 178 tests (one skipped, zero failures/errors) and all demo assertions in the review environment with the pinned dependencies. The public replay checks the released saved results, not fresh model inference. Never run live G5/G6/G7 commands merely to reproduce scores.

## Research question and design

Does splitting a simulated crowd-risk task across specialist agents improve proxy agreement under missing, noisy or conflicting observations, compared with one generalist? Both primary conditions use the same 30 held-out cases, three seeds (11, 42, 77), shared frozen ML predictions, Gemini 3.5 Flash-Lite, gate threshold k=7 and at most one verification domain. The Multi-Agent treatment has Crowd, Health and Environment specialists plus a coordinator. Single-Agent uses one generalist. The gate issues, requests one verification or abstains; technical failure is not a safe abstention.

| Primary M6 metric (mean ± sample SD across three seeds) | Single | Multi |
|---|---:|---:|
| Coverage | 75.56% ± 1.92 pp | 78.89% ± 1.92 pp |
| Selective error | 38.27% ± 3.15 pp | 54.89% ± 3.14 pp |
| Safe completion | 71.11% ± 1.92 pp | 56.67% ± 3.33 pp |
| Recorded USD equivalent/task | 0.00067940 ± 0.00008561 | 0.00189698 ± 0.00006455 |
| Wall time/task (s) | 11.90 ± 1.20 | 43.56 ± 3.41 |

The directional reliability hypothesis was not supported. M7 uses 40 previously used Validation cases rather than fresh Test cases; ten main arms and six removal variants, 120 decisions per arm. Lower selective error does not establish safer performance: health-specialist removal introduced proxy-HIGH under-escalations in both models. See the saved-result tables and limitations. The M6 API project and retry policy changed during collection; a 61-run original-settings rerun did not eliminate over-escalation, and cannot isolate provider/time effects. Cost is recorded-token equivalent, not a bill.

## Code map

| Module | Role |
|---|---|
| `hajj_study/generalist.py`, `prompts.py`, `schemas.py` | Single-Agent, structured output contract |
| `hajj_study/specialists.py`, `coordinator.py`, `multi_agent.py` | Multi-Agent roles and message flow |
| `hajj_study/gate.py`, `verify.py` | Evidence gate and bounded verification |
| `hajj_study/audit_data.py`, `proxy.py`, `split_data.py`, `train_model.py`, `cases.py` | Dataset audit, proxy, split, ML, case generation |
| `hajj_study/score_runs.py`, `m6_results.py`, `diagnose_m5.py` | Automated scoring and diagnosis |
| `examples/offline_demo.py`, `tests/study/` | Offline demo and source tests |
| `evaluation_release/` | Published data and saved numerical replay |

Earlier detailed milestone documentation remains available at [the preceding M7 documentation commit](https://github.com/arwa17/Hajj-risk-project/tree/72bb69da0b61418408ca5eba59201ca0377aa499). That snapshot describes the older restricted-data policy; this public release supersedes it only for the explicitly screened evaluation files. The pinned public evaluation release reproduces the frozen scores, empirical tables and figures. The complete V7 private evidence and report reconciliation package are available through authorized instructor review for additional trace, provenance and manuscript-narrative checks; public replay does not replace the full private audit. No independent human labels, exact invoice, or exhaustive provider-attempt provenance are claimed. Do not use this prototype to direct real crowds.

Research foundation: N. Samrgandi (2026), DOI [10.14569/IJACSA.2026.0170738](https://doi.org/10.14569/IJACSA.2026.0170738). Data attribution does not imply endorsement by the source authors.

## Reproduce all empirical report tables

```bash
python3 -I -B report_rebuild/run_all.py --out /path/to/new-table-output
```

The one-command workflow verifies the public source/split and saved evaluation, then rebuilds all 16 empirical LaTeX tables (109 data rows) from reduced records. The literature, controls and metric-definition tables are descriptive rather than measured outcomes. The public full rebuild below also generates the empirical figures. The separate restricted audit remains available for extended trace, provenance and narrative checks. The team reports zero API payments using free quotas across days; Standard-rate estimates are hypothetical, not independently verified invoices. Qualified independent annotators were unavailable; proxy-label agreement is not human validation. No API key or paid inference is required. See [report rebuild instructions](report_rebuild/README.md).

## Rebuild empirical tables and figures together

Install matplotlib 3.10.8 in a separate Python environment, then run from the repository root:

```sh
python -m pip install matplotlib==3.10.8
python -I -B report_rebuild/run_full.py --out new-report-output
```

The output directory must not exist. This runs the existing public source/split and 16-table replay, then generates four supplementary PNGs and the main quantitative TikZ plot coordinates/source, along with the descriptive architecture TikZ source. Native TikZ figures render when compiling the IEEE manuscript. The three descriptive tables are authored, not numerical experimental outputs. Figure inputs are checked against a sealed digest. All four PNGs matched the manuscript images byte-for-byte in the review environment; raster bytes may differ across platforms or plotting/font versions. No new LLM inference. Restricted trace/provenance checks remain separate. The earlier `run_all.py` remains available for standard-library-only table replay. The descriptive architecture labels in the original pinned release predate the final manuscript revision; the documentation-aligned version explicitly shows that only the generalist and coordinator receive the shared ML prediction. The architecture is descriptive, not an empirical figure.
