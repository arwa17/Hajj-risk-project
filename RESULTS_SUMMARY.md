> **Current M7 public evaluation release:** The screened cases, proxy labels, source dataset, split and reduced saved-run records are now included in [`evaluation_release/`](evaluation_release/README.md). Run `python3 -I -B evaluation_release/reproduce.py` and `python3 -I -B evaluation_release/verify_source_split.py`. Historical statements below about restricted data describe the previous release; raw HTTP journals, provider credentials, private checkpoints and complete private report evidence remain excluded. Instructor access to the full private package is separate.

# M5 and M6 — Evaluation Results

**Study:** CPCS683 Hajj Risk Study, with M4 Single-Agent baseline, M5 evaluation harness, and M6 controlled Multi-Agent comparison. **Data:** synthetic Hajj/Umrah crowd-management source.

**Design:** 30 source test cases × 3 fixed seeds per arm = 90 paired test executions, Single-Agent vs Multi-Agent, fixed gate `k=7`.

## M5/M6 frozen primary results — mean ± sample SD

**Primary cases:** 30 test cases × 3 seeds = **90 runs per condition**. The following values are **mean ± sample SD across three seed-level per-task averages**, not pooled percentages or 90 independent cases. A task is one primary Test case/seed run including its recorded attempts; Clean References are excluded from the per-task values. Token figures include only reported usage; missing usage was not imputed.

| Metric | Single-Agent | Multi-Agent |
|---|---:|---:|
| Coverage | 75.56% ± 1.92 pp | 78.89% ± 1.92 pp |
| Selective error | 38.27% ± 3.15 pp | 54.89% ± 3.14 pp |
| Unsupported escalation | 38.27% ± 3.15 pp | 54.89% ± 3.14 pp |
| Under-escalation | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp |
| Trajectory safe completion | 71.11% ± 1.92 pp | 56.67% ± 3.33 pp |
| Logical agent calls / case | 1.46 ± 0.07 | 4.99 ± 0.12 |
| HTTP attempts / case | 1.64 ± 0.11 | 5.77 ± 0.33 |
| Recorded input tokens / primary Test task | 743.00 ± 30.83 | 2,010.40 ± 4.21 |
| Recorded output + thinking tokens / primary Test task | 182.60 ± 30.82 | 517.54 ± 25.67 |
| Recorded total tokens / primary Test task | 925.60 ± 60.37 | 2,527.94 ± 27.17 |
| Standard-rate USD equivalent / primary Test task | $0.00067940 ± $0.00008561 | $0.00189698 ± $0.00006455 |
| Full wall-clock seconds / case | 11.90 ± 1.20 | 43.56 ± 3.41 |

| Final outcome, all 90 runs | Single-Agent | Multi-Agent |
|---|---:|---:|
| Correct ISSUED | 42 | 32 |
| Incorrect ISSUED | 26 | 39 |
| ABSTAIN | 22 | 19 |
| Terminal FAILED after recovery | 0 | 0 |
| Pooled selective error | 26/68 = 38.24% | 39/71 = 54.93% |

The matching-case analysis recorded **31 both correct**, **11 Single-only correct**, **1 Multi-only correct**, and **47 neither issued a correct decision** (the last category includes abstentions and is not 47 errors). The paired corruption-flag rate was **6/9 per seed** in both conditions. For the proposal's conditional disrupted-case detection and clean-decision recovery analysis, Single-Agent has **N/A** because the eligible denominator is zero; the published Multi-Agent summary reports **16.67% ± 28.87 pp across seeds**, with **1/5 eligible paired observations** succeeding. These conditional measures must not be conflated with all-case accuracy or the 6/9 field-flag rate.

## Recorded token usage and estimated USD cost


The following amounts are **standard paid-tier, uncached-rate equivalents calculated from recorded token usage**, **not verified Google charges**. The study used `gemini-3.5-flash-lite`. Published Standard rates are **$0.30 per 1 million input tokens** and **$2.50 per 1 million output tokens, including thinking tokens**. The calculation is:

`estimated_USD = (recorded_prompt_tokens × 0.30 + (recorded_candidate_tokens + recorded_thinking_tokens) × 2.50) / 1,000,000`

Prompt tokens are priced at the uncached rate because the historical records do not separately identify cached-input usage. Candidate and thinking tokens are each counted once.

| Recorded-usage cost equivalent (USD) | Single-Agent | Multi-Agent |
|---|---:|---:|
| Primary Test runs (90 per condition) | $0.061146 | $0.170728 |
| Clean-reference runs (27 per condition) | $0.017415 | $0.044885 |
| **All recorded primary + reference runs** | **$0.078561** | **$0.215613** |
| Per primary Test run (mean ± sample SD across seeds) | $0.00067940 ± $0.00008561 | $0.00189698 ± $0.00006455 |

**Incomplete usage metadata:** The cost computation did not impute unreported tokens. Missing usage occurred in **19/148** Single primary HTTP attempts, **4/40** Single clean-reference attempts, **81/519** Multi primary attempts, and **19/139** Multi clean-reference attempts. As a result, these numbers are **not complete costs or a verified bill**, and are **not necessarily lower bounds on actual charges**: missing token usage could increase the calculated equivalent; caching, free-tier usage, or billing arrangements could reduce actual charges. Differences in API project and retry policy also limit the fairness of a direct monetary-cost comparison.

**Source and provenance:** [Google Gemini Developer API pricing](https://ai.google.dev/gemini-api/docs/pricing), Standard rates for Gemini 3.5 Flash-Lite, checked 11 November 2026. Per-task token and USD figures were calculated offline from the original V2 G6/G7 run records and reconciled with the frozen V2 scores (**12/12 raw-to-frozen checks passed**). The computation did not impute missing usage, make new API calls, or change model outputs or source code. Private case records and API journals are not published here.

**Exact per-task provenance:** The token and USD means and sample standard deviations above were recomputed from **original V2 G6/G7 run records**, not sanitized aggregates, with **12/12 raw-to-frozen checks PASS**. Local source tests: **178 run, 0 failures, 0 errors, 1 skipped**; offline demo PASS; **no Gemini calls**. These are recorded-usage quantities, not complete billed totals.

**Interpretation:** Neither condition reached the planned 80% coverage target. The API project/key change and later increase in the Multi-Agent HTTP 503 retry policy limit comparisons of cost, attempts, and latency. Both systems had zero terminal execution failures after documented recovery, but **26 Single** and **39 Multi** issued incorrect decisions. Three seed repetitions do not turn 30 source cases into 90 independent cases.

## Descriptive paired bootstrap

The 2,000-draw paired, stratified source-case bootstrap (21 clean and 9 altered cases) reported these **Multi minus Single** differences, as descriptive secondary analysis:

| Metric | Difference | 95% bootstrap interval |
|---|---:|---:|
| Coverage | +0.033333 | [-0.066667, +0.133333] |
| Selective error | +0.166943 | [+0.052817, +0.316667] |
| Trajectory safe completion | -0.144444 | [-0.266667, -0.044444] |

These are descriptive results from a limited, intentionally conditioned synthetic test set, not real operational validation. The paired bootstrap is a secondary analysis and should not be mistaken for preregistered primary inference.

Limitations: verification-aware ML+Gate baseline not completed; full manual semantic review of all trajectories not independently completed; private traces and Gold Labels are excluded from this public source-code repository while redistribution and security review is pending; exact score reproduction needs those protected artifacts. No outcome was changed after test inspection.


## M7 exploratory follow-up — separate from frozen M6 (28–29 November 2026)

**Final M7 update (29 November 2026):** the six removal arms now include both models (720 removal decisions; 1,920 total Validation decisions). The [final aggregate tables and seed repeatability probe](M7_FINAL_AGGREGATES.md) supersede the earlier Model-A-only removal summary. V7 adds Model B removal and 24 saved seed-probe reports. The restricted V7 evidence and private report reproduction package passed offline review in the assistant working environment; team-side V7 replay and authorized assessor access are still pending. No private records or credentials are published.


Forty previously used Validation cases × three seeds × ten arms = 1,200 decisions. Six additional specialist-removal conditions contribute 720 decisions. A = gemini-3.5-flash-lite; B = gemini-3.1-flash-lite. In M-XY, X is the specialist model and Y the coordinator model. A1 uses median aggregation; A2 disables verification. Shared upstream checkpoints were reused where applicable.

| Arm | Correct issued | Over | Under | Abstain | Coverage | Pooled selective error |
|---|---:|---:|---:|---:|---:|---:|
| S-A | 44 | 62 | 0 | 14 | 88.33% | 58.49% |
| S-B | 45 | 66 | 0 | 9 | 92.50% | 59.46% |
| M-AA | 41 | 71 | 0 | 8 | 93.33% | 63.39% |
| M-BB | 39 | 69 | 0 | 12 | 90.00% | 63.89% |
| M-AB | 41 | 70 | 0 | 9 | 92.50% | 63.06% |
| M-BA | 39 | 69 | 0 | 12 | 90.00% | 63.89% |
| A1-A | 68 | 26 | 18 | 8 | 93.33% | 39.29% |
| A1-B | 54 | 21 | 33 | 12 | 90.00% | 50.00% |
| A2-A | 32 | 57 | 0 | 31 | 74.17% | 64.04% |
| A2-B | 24 | 57 | 0 | 39 | 67.50% | 70.37% |

Median aggregation produced 15 (A) and 27 (B) under-escalations of proxy-HIGH cases.

| Model A removal condition | Correct issued | Over | Under | Abstain | Coverage | Pooled selective error |
|---|---:|---:|---:|---:|---:|---:|
| M-AA reference | 41 | 71 | 0 | 8 | 93.33% | 63.39% |
| Without Crowd | 53 | 67 | 0 | 0 | 100.00% | 55.83% |
| Without Health | 52 | 45 | 18 | 5 | 95.83% | 54.78% |
| Without Environment | 45 | 70 | 0 | 5 | 95.83% | 60.87% |

All 18 under-escalations after Health removal were proxy-HIGH. These are matched saved-upstream interventions, not independently regenerated complete systems. Exploratory differences and unadjusted intervals do not establish real operational safety.

### M6 additional analysis and reproducibility

The original 2,000-draw descriptive bootstrap was independently replayed against the archived inputs and matched the original JSON bytes. The additional case-level analyses in report V20 use 30 source cases (not 90 independent runs). The five post-hoc tests apply Holm correction; only latency was significant after correction at 0.05. The seed-average selective-error difference (+16.62 percentage points) and pooled difference (+16.69 points) use different estimands.

Restricted V6 offline replay and the separate V20 empirical-table reconciliation passed locally (14/14 tables). See the README for the one-command procedure. No protected records or provider responses are included in this public repository. Instructor access is pending. The proxy labels are computed from inputs visible to the agents, so the scores measure formula agreement rather than independently validated risk.


## Original-settings Multi-Agent rerun — matched sensitivity analysis

All 61 affected executions (positions 57–117) were rerun with the original project/key and original two-attempt policy; the frozen primary experiment was not replaced. The 43 primary Test records are summarized below; clean references are excluded from the primary denominator.

| Metric | Original affected subset | Original-settings rerun |
|---|---:|---:|
| Correct issued | 15 | 14 |
| Over-escalation | 20 | 19 |
| Under-escalation | 0 | 0 |
| Abstain | 8 | 10 |
| Terminal failed | 0 | 0 |
| Coverage | 81.40% | 76.74% |
| Pooled selective error | 57.14% | 57.58% |
| Logical calls | 219 | 214 |
| HTTP attempts | 263 | 214 |
| Missing usage | 53/263 | 0/214 |
| Mean wall time (s) | 47.37 | 38.84 |
| Recorded standard-rate USD equivalent | 0.08158260 | 0.08295580 |

Three of 43 primary decisions changed: one correct HIGH and one incorrect HIGH became abstentions, and one incorrect MEDIUM became HIGH. One of 18 clean-reference decisions changed to abstention. Across all 61 records, attempts decreased from 355 to 296, missing usage from 65 to zero, and recorded standard-rate equivalents were USD 0.11150050 and 0.11329110. These are not billed amounts; missing historical usage prevents a complete monetary comparison. The rerun had no additional retries or terminal failures. All 33 project-plus-retry records retained their outcome categories, although one issued risk changed.

The results support persistence of proxy-relative over-escalation, not a causal estimate of the settings change: execution dates, provider conditions, and stochasticity differ. V6 retains V5 with the saved reduced records and offline comparison; instructor access remains pending.


## Full original M6 Test aggregation replay

Post-hoc deterministic ordinal median risk plus union of specialist flags, on all 90 original Test case-seed pairs. The original gate and one-domain verification oracle were used. All 39 required verification domains matched archived reports. This component replay uses fixed specialist evidence, without fresh LLM inference.

| Metric | Frozen original | Median + union flags |
|---|---:|---:|
| Correct issued | 32 | 50 |
| Over-escalation | 39 | 20 |
| Under-escalation | 0 | 1 |
| Abstain | 19 | 19 |
| Coverage | 78.89% | 78.89% |
| Pooled selective error | 54.93% | 29.58% |
| Proxy-HIGH under-escalations | 0 | 1 |
| Verifications | 39 | 39 |

Paired transitions: 19 over-escalations became correct, one correct decision became an under-escalation, and the remaining 70 outcome categories were unchanged. This does not change the frozen M6 results or establish a safe replacement coordinator. It is not an independent held-out evaluation; no latency or cost benefit is inferred. V6 includes the offline replay, and report V20 reconciliation passed for all 14 empirical tables. Restricted sharing approval and instructor access remain pending.
