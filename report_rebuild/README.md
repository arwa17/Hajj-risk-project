# Rebuild the report's empirical tables

From the root of a checkout containing `evaluation_release/` and `report_rebuild/`:

```sh
python3 -I -B report_rebuild/run_all.py --out /path/to/new-table-output
```

Requires Python 3 only, no provider calls or credentials. Output directory must not already exist. The command first runs the existing public replay and exact source/split checks, then recomputes the 16 empirical LaTeX tables (109 data rows) from the saved reduced records. `expected_rows/` and `reference_tables.tex` are comparison targets, not the source of measured outcomes. `scaffolds/` supplies non-data layout and header text. The script runs the original M6 scorer and reconstructs the original 2,000-draw paired bootstrap, the case-level exact tests, token/cost estimates and M7 removal results. It compares the rounded computed rows to the final manuscript's frozen table rows. No paid inference or archived raw HTTP journals are needed. The three descriptive tables (literature, controls and metric definitions) are authored descriptions, not empirical outputs; literature claims require source review. Figures and broader trace/narrative audit remain in the separate restricted reproduction package. Actual billing and human ground truth are not established by replay. Retain the original frozen public evaluation files unchanged.
