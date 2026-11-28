# Skilled or Lucky? Early trader typing on Polymarket trading graphs

COMP 5222 Advanced Graph Machine Learning, HKUST, Fall 2026 · Temirlan Mukhanov, Zikang Lin, Kaan Bayraktar

| Read | for |
|---|---|
| this page | the question, the answer, how to reproduce |
| [`report/report.tex`](report/report.tex) | the final report (LaTeX source; figures come from `outputs/figures/`) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | every figure in order, how to read it, what it changed |
| [`NOTES.md`](NOTES.md) | the lab notebook: exact numbers, caveats and run times per iteration |
| [`proposal.pdf`](proposal.pdf) | what we set out to do |

## In one minute

**Question.** On Polymarket every trade is public and every market resolves to 0 or 1, so we can score
how well each wallet bets. From a wallet's **first few trades**, can we predict how well it will bet
later? And does the **trading graph** (who trades with whom, in which markets, who moves first) help
beyond the wallet's own trades, especially for **new wallets** that have no history?

**Answer.**
1. **Betting quality is a real, repeatable trait, mostly on the losing side.** Wallets that lose keep
   losing; wallets that win mostly do not keep winning.
2. **It can be predicted from one trade, if the model learns the right target.** A gradient-boosted
   tree on the wallet's own first trade ranks new wallets by their later result with correlation
   0.22 (period 1) and 0.26 (period 2). The same model trained on the proposal's "skilled or not"
   label ranks them backwards.
3. **The graph adds nothing.** Two GraphSAGE models, five GNN settings and extra market nodes all stay
   within ±0.02 of the tree; in the second period the GNNs are measurably worse. The pre-registered
   success rule for the graph fails every time it was tested.

![The three findings, both periods](outputs/figures/overview_results.png)

*A: new wallets sorted by their result on the earlier half of their bets, and what they did on the
later half. B: the same XGBoost model on the same inputs, trained on two different targets, against
an untrained baseline. C: each graph model minus XGBoost on the same wallets, with paired 95%
intervals; zero means "no better than a model that ignores the graph".*

## Results at a glance

New wallets (no trade before the cutoff), weighted correlation between a model's score and the
wallet's realised edge on held-out bets. Period 1: cutoff 1 Jan 2025; period 2: cutoff 1 Jul 2025.

| | k = 1 trade seen | k = 10 trades seen |
|---|---|---|
| history-only (no training) | 0.01 / 0.01 | 0.07 / 0.13 |
| XGBoost trained on "z > 2" (the proposal's label) | −0.11 / −0.10 | −0.13 / −0.03 |
| **XGBoost trained on the edge, own trades** | **0.22 / 0.26** | **0.28 / 0.32** |
| hetero GraphSAGE minus XGBoost (paired 95% CI) | −0.005 [−.012, .003] / −0.009 [−.014, −.004] | −0.004 [−.015, .007] / −0.015 [−.019, −.011] |
| GraphSAGE minus XGBoost (paired 95% CI) | −0.014 [−.022, −.006] / −0.013 [−.017, −.008] | −0.001 [−.010, .007] / −0.015 [−.019, −.011] |

Each cell is period 1 / period 2. Sources: `outputs/tables/exp4_{train,test}_{targets,graph,graph_paired}.csv`.

## What we did

| Term | Meaning here |
|---|---|
| wallet | one trader account; a **node** of the graph |
| market | a yes/no question that resolves to 1 or 0; a node of the wallet–market graph |
| fill | one trade between a taker and a maker; a counterparty **edge** |
| bet | a wallet's net position in one market (many fills, one outcome) |
| edge (of a bet) | outcome minus the calibrated price, in cents per share; positive = a good deal |
| z | a wallet's average edge divided by what luck alone would produce |
| cutoff | the date that separates what a model may see from what it must predict |
| k | how many of a wallet's first post-cutoff trades the model may read (1, 3, 5, 10, 20, 50) |
| new / existing | no trade in the six months before the cutoff / has a history and a node in the graph |

![What a model sees and what it must predict](outputs/figures/overview_setup.png)

- **Data.** `vgregoire/polymarket-users` (Hugging Face, CC-BY 4.0). Period 1: graph Jul–Dec 2024
  (30.4M trades, 633k wallets), labels Jan–Jun 2025 (31.0M trades, 863k wallets). Period 2: graph
  Jan–Jun 2025, labels Jul–Dec 2025, a window two to three times larger (about twice as many
  labelled wallets).
- **Labels from market resolution.** Each bet's edge is outcome minus a favourite–longshot-calibrated
  price; a wallet's skill test compares its mean edge with the luck-only null (analytic z-test,
  Benjamini–Hochberg). Only wallets with ≥ 30 resolved bets after their first k trades get a label.
- **Graph frozen at the cutoff.** 633k wallets and 13k markets with three relations: counterparty
  (wallet–wallet), held a position (wallet–market) and *moved first* (wallet *u* bet the same way
  shortly before *v*). A scored wallet enters as a **query node** through its first k trades only:
  it receives messages and sends none, so nothing after the cutoff leaks in.
- **Methods**, each seeing strictly more than the one above: history-only test → XGBoost on the
  wallet's own features → XGBoost + neighbour averages → GraphSAGE on counterparties → **hetero
  GraphSAGE** on the wallet–market graph with moved-first edges (our model). Iteration 1 also ran
  label propagation and a spectral embedding.
- **Evaluation.** Same wallets and folds for every method (5-fold CV, every wallet scored once);
  targets built from bets in even weeks, judged on bets in odd weeks; 500-draw wallet bootstrap and
  paired intervals for "graph model minus XGBoost".
- **Pass rule, fixed before the runs** (proposal §5): the graph claim holds only if a graph model
  beats both baselines on new wallets at every k ≤ 10, with the paired 95% interval above zero.

## How the project changed on the way

| Iteration | Question | Finding | Consequence |
|---|---|---|---|
| 1 | Does the pipeline work? Are there skilled wallets? | 37k labelled wallets; strict "skilled winner" is 0.23%, so we used z > 2 (2%). GraphSAGE best, but only for wallets with long histories | need a test on **new** wallets |
| 2 | Does the graph help new wallets from their first k trades? | No method clears the 2% base rate by much at k ≤ 10; error bars as large as effects | need statistical power |
| 3 | Is that a real null? (5-fold CV, bootstrap) | Yes: graph adds < 0.007 AUPRC. But every trained model ranks new wallets **backwards** on z | **deviation 1: the target is wrong** |
| 4 | What does the label measure; what should models learn? | Edge repeats between halves of a wallet's bets (mostly losers). Trained on edge, one trade gives 0.22; graph ties XGBoost | predict the edge, not "z > 2" |
| 5 | Is the graph null an artefact of tuning or market coverage? | 4 more GNN settings and as-of market nodes: 0 of 14 combinations pass | **deviation 2: a careful null for the graph** |
| server | Does it hold in a second period? | Edge target 0.26–0.39; z > 2 still backwards; GNNs 0.01–0.015 *below* XGBoost | final answer above |

Every step with its figure: [`docs/RESULTS.md`](docs/RESULTS.md).

## What differs from the proposal

| Proposal | Delivered |
|---|---|
| four trader types, macro-F1 | types built (`03_labels.py`), but "skilled winner" is 86 wallets (0.23%): too rare to learn. Replaced by the continuous edge (iteration 4); no macro-F1 |
| GraphSAGE, HGT, TGN, DyGFormer, self-supervised pretraining | GraphSAGE and a heterogeneous GraphSAGE with edge attributes (in place of HGT). Temporal models and pretraining were dropped once the tuned GNNs tied XGBoost |
| node2vec, Leiden communities, ARI/NMI | spectral embedding as the CPU stand-in for node2vec; no community analysis |
| second cutoff as an out-of-time test | the second period was analysed on its own (replication), not as transfer from period 1 |
| profit net of fees, wash-trade filter | self-trades dropped; no fee adjustment, no community-level wash-trade filter |

## Reproduce

### Setup and checks (no data needed, 2 minutes)

```bash
uv venv --python 3.11 && source .venv/bin/activate   # Python 3.10-3.12; plain venv + pip works too
uv pip install -e ".[dev]"
python -m pytest -q tests                             # 45 tests: simulated nulls, planted effects, leakage
python scripts/18_overview_figures.py                 # re-draws the two overview figures from outputs/tables/
```

Result tables (`outputs/tables/`) and figures (`outputs/figures/`) are committed, so every number in
the report can be checked without the data. On macOS install OpenMP for XGBoost (`brew install libomp`).

### Full pipeline (period 1 on a laptop)

```bash
bash run_mvp.sh train      # download (3 GB) -> steps 01-14 and 18; the GNN steps take about 2 hours on CPU
```

| Step | Script | What it does | Outputs |
|---|---|---|---|
| 0 | `download.py` | Hugging Face tables and day-partitioned trades | `data/raw/` |
| 1 | `01_prepare.py` | raw trades → fills signed on each market's outcome-0 token | `data/interim/{split}_{graph,label}_fills.parquet` |
| 2 | `02_eda.py` | sanity checks, price calibration plot | `eda_*` |
| 3 | `03_labels.py` | calibration (pre-cutoff markets), bets, skill test, four types | `labels_*`, `{split}_labels.parquet` |
| 4 | `04_build_graph.py` | wallet features and counterparty graph as of the cutoff | `{split}_features.parquet`, `{split}_adj.npz` |
| 5–6 | `05_experiments.py`, `06_plot_results.py` | iteration 1: wallets with a history, 5 seeds | `exp1_*` |
| 7 | `07_first_k.py` | first-k populations and labels, leakage asserts per k | `{split}_fk_*.parquet` |
| 8 | `08_hetero_graph.py` | frozen wallet–market graph with moved-first edges | `{split}_hetero.pt` |
| 9–10 | `09_first_k_experiments.py`, `10_first_k_report.py` | iteration 2: detection curve over k, 5 seeds | `exp2_*` |
| 9 cv, 11 | `09 … cv`, `11_rank_report.py` | iteration 3: 5-fold CV, pooled metrics, bootstrap CIs | `exp3_*` |
| 12 | `12_label_diagnostics.py` | iteration 4: split halves, persistence, role and price effects | `exp4_*_{reliability,persistence,…}`, `*_fk_halves.parquet` |
| 13 | `13_target_bakeoff.py` | iteration 4: which training target (XGBoost only) | `exp4_*_targets.csv` |
| 9 edge, 14 | `09 … cv edge`, `14_graph_on_edge.py` | iteration 4: every method on the edge target, pass rule | `exp4_*_graph{,_paired}.csv` |
| 15 | `15_asof_markets.py` | iteration 5, Gate C: as-of nodes for markets created after the cutoff | `{split}_fk_asof_mkt*.parquet` |
| 16 | `16_gate_report.py` | iteration 5: GNN settings (Gate B) and as-of markets (Gate C) side by side | `exp5_*_gates.*` |
| 17 | `17_server_tables.py` | period-2 tables rebuilt from the committed server logs | `exp4_test_*.csv` |
| 18 | `18_overview_figures.py` | the two overview figures, from `outputs/tables/` only | `overview_*.png` |

`data/` holds the outputs of steps 0–9 (about 6 GB per period, git-ignored). Iteration-5 settings:
`PMGRAPH_TAG=<name> PMGRAPH_GNN='<json>' python scripts/09_first_k_experiments.py train hist,xgb_own,sage,hgnn 1,3,5,10 cv edge`,
with the four settings listed in `run_server.sh grid`, then `14_graph_on_edge.py train 500 <name>`.

### GPU server (period 2 and the GNN grid)

`run_server.sh` runs the heavy stages with one job per GPU: `check` and `smoke` (environment, no
data), `data`, `prep`, `diag` (12, 13), `edge` (09 cv edge + 14), `grid` (Gate B settings) and
`asof` (Gate C). Both periods were run on 8 × RTX 4090 with `bash run_server.sh data prep diag edge` (period 1
reproduced the laptop results within 0.003); the logs are in `outputs/logs/` and step 17 turns the
period-2 ones into tables.

Notes: DuckDB runs with 2 threads under a 5 GB cap (`PMGRAPH_THREADS`); on macOS XGBoost and torch
cannot share a process, so XGBoost runs in a subprocess (`pmgraph/tabular.py`). Settings live in
`configs/mvp.yaml`.

## Repository layout

```
configs/mvp.yaml          windows, label and cleaning settings, graph and GNN settings, seeds
src/pmgraph/prep.py       raw trades -> canonical fills (one signed position on the reference token)
src/pmgraph/labels.py     calibration, bets, skill test, Benjamini-Hochberg, four types
src/pmgraph/features.py   wallet features + counterparty graph (pre-cutoff only)
src/pmgraph/models.py     iteration 1: XGBoost, LR, spectral embedding, label propagation, GraphSAGE
src/pmgraph/firstk.py     first-k populations: observed fills, later labels, leakage asserts
src/pmgraph/hetero.py     frozen wallet-market graph, query-node sampler, hetero GraphSAGE, trainer
src/pmgraph/asof_markets.py  iteration 5: as-of market nodes for markets without a frozen node
src/pmgraph/tabular.py    torch-free XGBoost worker (subprocess)
src/pmgraph/rank_eval.py  pooled ranking metrics, bootstrap CIs (iteration 3)
src/pmgraph/label_diag.py split halves, persistence, edge metrics, edge target (iteration 4)
src/pmgraph/runinfo.py    restartable jobs: a run is skipped only if code, settings and inputs match
src/pmgraph/plotstyle.py  one name and one colour per method
scripts/                  numbered pipeline steps (table above); server_check.py = GPU preflight
tests/                    simulated nulls and planted effects for every statistical procedure
outputs/tables, figures   every result reported (small CSV / JSON / PNG)
outputs/logs              period-2 server logs (source of exp4_test_*.csv)
report/                   the final report
run_mvp.sh, run_server.sh laptop pipeline / GPU-server stages
```

## Design decisions

- **No leakage.** Features and graph use only fills before the cutoff plus the k observed fills;
  outcomes before the cutoff come only from markets that closed before it; labels use only bets
  after the k-th fill, in markets the wallet had not yet traded. The dataset's lifetime user tables
  (`user_features`, `user_pnl_summary`) are never model inputs. The code asserts this for every k.
- **Reference token.** Every fill is mapped to the market's outcome-0 token: buying token 1 at *p* =
  selling token 0 at 1 − *p*. Only binary markets (> 99.99% of tokens).
- **Bet = (wallet, market) position**, not a fill: fills in one market share one outcome, so counting
  them separately would inflate significance. Round trips (|net direction| < 0.1) are dropped.
- **Calibration** (favourite–longshot) is fitted on markets that closed before the cutoff, with every
  market weighted equally; a per-fill fit is dominated by the 2024 election.
- **UTC everywhere**: DuckDB connections come from `pmgraph.prep.connect()`, which pins the time zone.

## Limitations

All results are within-period: models are fitted and judged inside one six-month label window (the
odd/even-week split keeps judged outcomes out of training). The planned out-of-time transfer from
period 1 to period 2 was not run. Bootstrap intervals resample wallets and ignore that wallets share
markets, so they are somewhat too narrow. No fees in profit. Several wallets can belong to one person.
Details in the report, Section 6.
