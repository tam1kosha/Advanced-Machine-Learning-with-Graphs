# What happened, figure by figure

A reading guide to the project for someone who was not there. Each section is one step: the question
we asked, the figure that answers it, how to read that figure, and what it changed. Exact numbers,
caveats and run times are in [`NOTES.md`](../NOTES.md); the formal write-up is the
[report](../report/report.tex). Sections 1–6 use period 1 (cutoff 1 Jan 2025, files named `train`);
section 7 repeats the key steps on period 2 (cutoff 1 Jul 2025, files named `test`). Words like
*edge*, *z* and *k* are defined in the [README](../README.md#what-we-did).

Method names used in the figures of iterations 1–4 (they predate the shared colour scheme, so colours
differ between those figures; the overview and gate figures use one colour per method):

| In figures | Meaning |
|---|---|
| `hist` | history-only: the wallet's own past results, nothing learned |
| `xgb_own` | XGBoost (gradient-boosted trees) on numbers describing the wallet's own trades |
| `xgb_nbr` | the same, plus averages over the wallet's counterparties and markets |
| `spectral_lr`, `labelprop` | classic graph methods that use only who traded with whom |
| `sage` | GraphSAGE, a graph neural network on the wallet–wallet counterparty graph |
| `hgnn` | our model: GraphSAGE on a wallet–market graph with "moved-first" edges |

## 0. The task

![What a model sees and what it must predict](../outputs/figures/overview_setup.png)

**A.** Everything before the cutoff is frozen into one graph. After the cutoff a model may also read a
wallet's first *k* trades. It must predict how well the wallet bets **afterwards**, in markets it has
not touched yet. An *existing* wallet has a history and a place in the graph; a *new* wallet has
neither, which is the case the proposal cares about.

**B.** Why this is hard: of 863k wallets, 37k place enough bets to be judged at all, 741 look better
than luck, and 86 survive a strict multiple-testing check. A model that hunts for "skilled" wallets
is hunting for 2%.

The graph the models read:

```mermaid
flowchart LR
    subgraph F["Frozen graph: all trades before the cutoff"]
        W1((wallet)) -- "traded with · 13M wallet pairs" --- W2((wallet))
        W1 -- "held a position · 7.5M" --> M[market]
        W2 -- "held a position" --> M
        W1 -. "moved first: bet the same way shortly before · 13.3M" .-> W2
    end
    Q(("new wallet<br/>(query node)")) -- "its first k trades" --> M
    Q -- "its first k trades" --- W2
```

633k wallets and 13.3k markets. A scored wallet is a *query node*: it receives messages from the
frozen graph through its observed trades and sends none, so nothing after the cutoff leaks in.

## 1. Data and labels (iteration 1)

*Question: does the pipeline work, and are there skilled wallets at all?*

![Calibration and bets per wallet](../outputs/figures/eda_train.png)

Left: if prices were perfect probabilities the blue line would sit on the dashed diagonal. The bumps
are the 2024 election, where a few huge markets dominate the trades. That is why the fair price is
fitted with every market counting equally (next figure), not every trade. Right: most wallets place a
handful of bets; only those right of the red line (30 resolved bets) get a label.

![Calibration fit and the four trader types](../outputs/figures/labels_train.png)

Left: the fair price we use, fitted on markets that closed before the cutoff. Right: every labelled
wallet by skill score (x) and profit (y). The four types of the proposal are the four colours. Blue
(skilled winner) is 86 wallets, 0.2%, far too few to train on, so iterations 1–3 used the looser
"z > 2" (2%).

![Iteration 1 results](../outputs/figures/exp1_train_detection.png)

How to read: x is how active the wallet was before the cutoff; higher is better; the grey band
(left) is what guessing achieves. Left panel: GraphSAGE (blue) is best at finding z > 2 wallets, but
only for wallets with more than 50 trades. Right panel: for plain profitability, XGBoost wins.

**What it changed.** The graph helped only where a wallet already had a long history. The proposal's
claim is about *new* wallets, so we needed a setting that tests exactly that.

## 2. New wallets from their first k trades (iteration 2)

*Question: does the graph help classify a new wallet from its first k trades?*

![Iteration 2 detection curve](../outputs/figures/exp2_train_detection.png)

How to read: x is k, the number of trades seen; the top row is new wallets, the bottom row existing
ones. Top left is the proposal's claim: all coloured lines sit just above the grey base-rate band and
on top of each other until k = 20. Bottom left: with a history, the GNNs (green, blue) are above the
baselines.

**What it changed.** No method does much for new wallets, but with about 70 positive wallets per test
fold the error bars were as large as the effects. We could not tell "no effect" from "too noisy".

## 3. Is the null real? (iteration 3)

*Question: with every wallet scored once (5-fold cross-validation) and confidence intervals, does the
graph help new wallets?*

![Iteration 3 pooled metrics](../outputs/figures/exp3_train_detection.png)

How to read: same axes, four metrics. The first column (AUPRC) repeats iteration 2 with tight
intervals: for new wallets the graph adds at most about 0.007. The third and fourth columns are the
surprise. They ask "does a higher model score mean a higher skill score?" and for new wallets every
trained model is **below zero** until k = 50: they rank wallets backwards. Only the untrained history
baseline (grey) is positive.

**What it changed.** The null for the graph is real. More important, the target was wrong: a model
trained to find "z > 2" learns to find wallets with *wild* results, in both directions, because those
cross the threshold most often. First deviation from the proposal.

## 4. What the label measures, and what to predict instead (iteration 4)

*Question: is there a stable trait behind the skill score, and which target lets a model learn it?*

![Label diagnostics](../outputs/figures/exp4_train_label_diag.png)

- **A.** Average result of takers by the price they bought at. Mostly small; one price band paid and
  one lost in this window.
- **B.** Split each wallet's bets in two halves in four different ways. The halves always agree to the
  same degree, so a wallet's result is a property of the wallet, not an accident of which bets
  landed together.
- **C.** Sort wallets by their earlier half, look at the later half. The worst tenth keeps losing 6–8
  cents per bet. The best tenth ends up at about zero.
- **D.** Models trained on "z > 2", judged on realised result: below zero for new wallets until
  k = 50. This is the backwards ranking of iteration 3, measured in cents.

![Graph models vs baselines on the edge target](../outputs/figures/exp4_train_graph.png)

How to read: every model is now trained to predict the edge itself and judged on bets it never saw.
y is the correlation between the model's score and the wallet's later result. All four trained models
lie on one line, well above the untrained baseline.

**What it changed.** Predict the edge, not "z > 2". On that target a new wallet can be ranked from a
single trade, and the graph adds nothing. Second deviation: the likely ending is a careful null for
the graph.

## 5. The three findings

![The three findings, both periods](../outputs/figures/overview_results.png)

- **A.** There is something real to predict, mostly on the losing side, in both periods.
- **B.** It can be predicted early. Same model, same inputs, only the training target differs: blue
  learns the edge, red learns "z > 2" and ranks new wallets backwards. Solid = period 1, dashed =
  period 2.
- **C.** Each dot is a graph model minus XGBoost on the same wallets, with a 95% interval (filled =
  period 1, open = period 2). Everything is within about ±0.02 of zero; in period 2 the two GNNs sit
  below zero.

## 6. The graph's best chance (iteration 5)

![Gates B and C](../outputs/figures/exp5_train_gates.png)

Two excuses remained for the graph null: the GNNs were never tuned, and most of a new wallet's first
trades are in markets that did not exist before the cutoff, so the market half of the graph never
reached it. Both were tested with a pass rule fixed beforehand: a graph model must beat both
baselines on new wallets at **every** k ≤ 10, paired 95% interval above zero.

**How to read it.** One panel per k. Each row is one setting; each line is one graph model minus
XGBoost on the wallet's own trades, on the same wallets, with a 95% interval. Right of zero means the
graph helped. Rows 1–5 are GNN settings (Gate B), row 6 gives every first trade a market node built
only from what was known at that moment (Gate C), and the last row is period 2 at default settings.

**What it showed.** Nothing clears zero at every k ≤ 10, in any setting. Larger, wider or slower GNNs
move the result by under ±0.005; as-of market nodes move it by under +0.003. The hetero GNN clears
zero at k = 5 in two settings, which is about what chance gives across this many intervals. The pass
rule fails 14 out of 14 times in period 1, and in period 2 both GNNs are below XGBoost at every k.

**What it changed.** The question about the graph is settled: early trades predict who keeps losing;
the network adds nothing.

## 7. Does it hold in a second period? (GPU server)

*Question: do the target result and the graph null repeat with a new cutoff (1 Jul 2025), new
wallets and a larger label window?*

The server ran steps 12, 13 and 14 on period 2 (k = 1–50 for 12 and 13, k = 1–10 for 14); step 17
rebuilds their tables from the logs. The overview figure above already shows period 2 next to
period 1. In numbers (new wallets, weighted correlation with later edge):

| | k = 1 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| XGBoost, edge target | 0.256 | 0.283 | 0.296 | 0.319 | 0.341 | 0.392 |
| XGBoost, "z > 2" target | −0.104 | −0.068 | −0.060 | −0.030 | 0.042 | 0.154 |
| history-only | 0.007 | 0.087 | 0.106 | 0.133 | 0.173 | 0.247 |
| hetero GraphSAGE − XGBoost | −0.009 | −0.009 | −0.010 | −0.015 | | |
| GraphSAGE − XGBoost | −0.013 | −0.010 | −0.010 | −0.015 | | |

Every GNN interval in the last two rows is below zero; XGBoost + neighbour averages ties XGBoost
(−0.002 to +0.001). The halves of a wallet's bets agree more than in period 1 (correlation 0.45
against 0.25 at k = 1, time split), because a labelled wallet has 177 label bets on average in period 2
against 74 in period 1; the worst tenth of new wallets loses 15 cents per bet on its later half, the best tenth
about 0.3.

**What it changed.** Nothing in the conclusions, which now rest on two periods. What remains untested
is transfer *across* periods: a model fitted on period 1 and scored on period 2.

## Re-drawing the figures

| Figure | Script | Needs `data/`? |
|---|---|---|
| `overview_setup.png`, `overview_results.png` | `scripts/18_overview_figures.py` | no, reads `outputs/tables/` |
| `exp5_train_gates.png` | `scripts/16_gate_report.py` | no, reads `outputs/tables/exp4_*_graph*.csv` |
| `exp1_train_detection.png` | `scripts/06_plot_results.py` | no |
| `exp2_train_detection.png` | `scripts/10_first_k_report.py` | no |
| `eda_train.png`, `labels_train*.png` | `scripts/02_eda.py`, `scripts/03_labels.py` | yes |
| `exp3_train_detection.png` | `scripts/11_rank_report.py` | yes (saved scores) |
| `exp4_train_label_diag.png`, `exp4_train_graph.png` | `scripts/12_label_diagnostics.py`, `scripts/14_graph_on_edge.py` | yes |
