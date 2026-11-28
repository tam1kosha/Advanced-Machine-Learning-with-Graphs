# CLAUDE.md — guidance for Claude Code in this repo

Project: "Skilled or Lucky?" — early trader typing on Polymarket trading graphs (HKUST COMP 5222).
The project is finished: `README.md` (question, answer, reproduce), `report/report.tex` (final report),
`docs/RESULTS.md` (every figure), `NOTES.md` (lab notebook, newest entry last), `proposal.pdf`.

## Run
```bash
uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev]"
python -m pytest -q tests
python scripts/18_overview_figures.py        # overview figures from outputs/tables only (no data/)
python scripts/16_gate_report.py train       # Gate B/C table and forest plot, from outputs/tables only
python scripts/17_server_tables.py           # period-2 tables from the committed server logs
bash run_mvp.sh train                        # download (~3 GB) -> full period-1 pipeline
bash run_server.sh                           # GPU-server stages (both periods; grid, asof)
```
DuckDB runs with 2 threads by default (`PMGRAPH_THREADS`); more threads under the 5 GB cap spill tens of GB.
On macOS xgboost and torch segfault in one process: keep XGBoost in `pmgraph.tabular` (subprocess).
Data lives in `data/` (git-ignored; re-create with `scripts/download.py`). Numbered scripts are the pipeline;
library code is in `src/pmgraph/`. Settings in `configs/mvp.yaml`. `train` = period 1, `test` = period 2.

## Invariants (do not break)
- **No leakage.** Features/graph use only fills with `ts < cutoff`. Anything using outcomes (`w`) before the
  cutoff must be restricted to markets with `close_time < cutoff` (see `bets(..., closed_before=)`).
  Labels use only fills in `[cutoff, label_end)`. Never use `user_features.parquet` / `user_pnl_summary.parquet`
  as model inputs: they are lifetime aggregates.
- **UTC.** Always get DuckDB connections from `pmgraph.prep.connect()` (pins `TimeZone='UTC'`; the machine is HKT).
- **Reference token.** Fills are signed positions on the market's outcome-0 token (`price`, `taker_long`, `w`).
- **Bet = (wallet, market)**, |net direction| >= 0.1. Calibration is market-weighted, isotonic, pre-cutoff markets only.
- Memory: DuckDB for anything over fills (30M rows/6 months); pull only integer ids / aggregates into pandas.

## Conventions
- Report mean ± sd over seeds or pooled CV with bootstrap CIs; break results down by new / existing wallets and k.
- Do not rewrite committed result tables of earlier experiments; a new analysis gets a new script and table.
- Keep `tests/` passing; add a test that simulates the null for any new statistical procedure.
- Figures: use `pmgraph.plotstyle` (method names and colours).
