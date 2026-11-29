# CPCS683 — Group 8 public evaluation release (M5–M7)

This folder contains the exact saved synthetic Test and Validation case inputs, proxy labels, clean-reference inputs, reduced M6 structured reports, projected M7 per-decision/per-call records, the 24-report seed probe (report equality represented by hashes), reduced matched settings-rerun records, and offline replay code. It is separated from live inference code and private provider journals. The source and frozen implementation are attributed in `provenance.json`.

## Reproduce saved results (no API key)

From a clean clone, run:

```bash
python3 -I -B evaluation_release/reproduce.py
```

The command independently reruns the original M6 scorer and checks 1,303 original score fields, computes M7 outcome, per-seed, risk-class and role/cost summaries from all 1,920 saved decisions, recomputes the seed probe, compares all 61 settings reruns, and replays the median coordinator intervention on all 90 M6 Test decisions. Python standard library only. It does not call Gemini. Values are saved-response evidence, not new inference, and proxy labels are not independent expert labels.

When the exact frozen source CSV, split and validation metadata have been included, run `python3 -I -B evaluation_release/verify_source_split.py` to validate their SHA-256 hashes and 70 source-case links. The complete source has 10,000 synthetic rows; the test and validation suites contain 30 and 40 cases respectively. The original source is [Hajj and Umrah Crowd Management Dataset](https://www.kaggle.com/datasets/ziya07/hajj-and-umrah-crowd-management-dataset), ziya07. The team confirmed the source was marked CC0 1.0; the supplied CC0 deed permits redistribution, subject to other applicable rights. Dataset-specific license metadata was not independently accessible in the review environment. Attribution is not endorsement.

The public release does not include raw provider HTTP bodies, request headers, API keys, attempt journals, original model binaries or private trace/checkpoint linkage. The full private V7 report replay remains available to an authorized assessor and is the appropriate source for complete figure/table/trace checks. Saved results do not establish real-world crowd safety. No independent human annotations were collected.
