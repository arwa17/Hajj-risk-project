# Rebuild the report's empirical tables

From the root of a checkout containing `evaluation_release/` and `report_rebuild/`:

```sh
python3 -I -B report_rebuild/run_all.py --out /path/to/new-table-output
```

Requires Python 3 only, no provider calls or credentials. Output directory must not already exist. The command first runs the existing public replay and exact source/split checks, then recomputes the 16 empirical LaTeX tables (109 data rows) from the saved reduced records. `expected_rows/` and `reference_tables.tex` are comparison targets, not the source of measured outcomes. `scaffolds/` supplies non-data layout and header text. The script runs the original M6 scorer and reconstructs the original 2,000-draw paired bootstrap, the case-level exact tests, token/cost estimates and M7 removal results. It compares the rounded computed rows to the final manuscript's frozen table rows. No paid inference or archived raw HTTP journals are needed. The three descriptive tables (literature, controls and metric definitions) are authored descriptions, not empirical outputs; literature claims require source review. The public full rebuild below also generates the empirical figures. Broader trace, provenance and narrative checks remain in the separate restricted reproduction package. Actual billing and human ground truth are not established by replay. Retain the original frozen public evaluation files unchanged.

## Rebuild empirical tables and figures together

Install matplotlib 3.10.8 in a separate Python environment, then run from the repository root:

```sh
python -m pip install matplotlib==3.10.8
python -I -B report_rebuild/run_full.py --out new-report-output
```

The output directory must not exist. This runs the existing public source/split and 16-table replay, then generates four supplementary PNGs and the main quantitative TikZ plot coordinates/source, along with the descriptive architecture TikZ source. Native TikZ figures render when compiling the IEEE manuscript. The three descriptive tables are authored, not numerical experimental outputs. Figure inputs are checked against a sealed digest. All four PNGs matched the manuscript images byte-for-byte in the review environment; raster bytes may differ across platforms or plotting/font versions. No new LLM inference. Restricted trace/provenance checks remain separate. The earlier `run_all.py` remains available for standard-library-only table replay. The architecture source is descriptive: its final report-aligned labels clarify that specialists receive domain observations only, while the generalist and coordinator receive the shared ML prediction. The original diagram and results remain preserved at commit `cec36b92fbdf9fb176201062414f39a38e1b3cb6`.
