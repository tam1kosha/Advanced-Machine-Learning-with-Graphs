"""Step 17: period-2 (`test` split, cutoff 1 Jul 2025) result tables, rebuilt from the GPU-server logs.

The server run of 12, 13 and 14 on the test split (run_server.sh stages diag and edge) wrote its CSV
tables on the server; only the logs came back. This script reads the tables printed in those logs
(rounded to 3 decimals, as printed) and writes them in the format and units of the period-1 tables
(top_minus_bottom is printed in cents and stored in dollars per share, as in exp4_train_*.csv):
  exp4_test_reliability.csv   12 part B: variance shared by two halves of the label (all bet counts)
  exp4_test_persistence.csv   12 part B: later-half edge by decile of earlier-half z (k = 1 only)
  exp4_test_targets.csv       13: target bake-off (wcorr_edge, top_minus_bottom, auprc_hi; k = 1-50)
  exp4_test_graph.csv         14: every method on the held-out half (k = 1-10)
  exp4_test_graph_paired.csv  14: graph model minus XGBoost own, paired 95% CI (wcorr_edge, k = 1-10)
Inputs: outputs/logs/12_test.log, 13_test.log, 14_test_server_early.log (committed). No data/ needed.
usage: python scripts/17_server_tables.py
"""
import io
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmgraph import ROOT  # noqa: E402

LOGS, T = ROOT / "outputs/logs", ROOT / "outputs/tables"
CELL = re.compile(r"(-?\d+(?:\.\d+)?) \[(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\]")


def blocks(path: Path, title: re.Pattern):
    """Yield (title match, rows) for every printed `metric x k` table whose title line matches.
    rows: (row name, k, est, lo, hi); a table ends at the first line that is not a row of cells."""
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        m = title.search(line)
        if not m:
            continue
        ks = [int(v) for v in lines[i + 1].split()[1:]]
        rows = []
        for row in lines[i + 3:]:
            cells = CELL.findall(row)
            if len(cells) != len(ks):
                break
            rows += [(row.split()[0], k, *map(float, c)) for k, c in zip(ks, cells)]
        yield m, rows


def section(path: Path, start: str, stop: str = r"^\[") -> pd.DataFrame:
    """A whitespace-separated table printed right after the line containing `start`."""
    lines = path.read_text().splitlines()
    i = next(j for j, s in enumerate(lines) if start in s) + 1
    end = next((j for j in range(i + 1, len(lines)) if re.match(stop, lines[j])), len(lines))
    return pd.read_csv(io.StringIO("\n".join(lines[i:end])), sep=r"\s+")


def cents_to_dollars(d: pd.DataFrame) -> pd.DataFrame:
    tmb = d.metric == "top_minus_bottom"
    d.loc[tmb, ["est", "lo", "hi"]] = d.loc[tmb, ["est", "lo", "hi"]] / 100
    return d


# 12: reliability and persistence of the edge label
log12 = LOGS / "12_test.log"
rel = section(log12, "B: variance shared by the two halves").assign(bets="all")
rel.to_csv(T / "exp4_test_reliability.csv", index=False)
section(log12, "B: later-half outcome by decile").to_csv(T / "exp4_test_persistence.csv", index=False)

# 13: target bake-off (n per population from the table printed before the metrics)
log13 = LOGS / "13_test.log"
lines = log13.read_text().splitlines()
i = next(j for j, s in enumerate(lines) if s.split()[:3] == ["k", "pop", "n"])
end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("["))
n13 = pd.read_csv(io.StringIO("\n".join(lines[i:end])), sep=r"\s+")
rows = []
for m, rs in blocks(log13, re.compile(r"\] (\w+)(?: \(cents\))?, (\w+) wallets, half B$")):
    rows += [dict(k=k, scheme="week", pop=m[2], target=t, metric=m[1], est=e, lo=lo, hi=hi) for t, k, e, lo, hi in rs]
tg = cents_to_dollars(pd.DataFrame(rows)).merge(n13, on=["k", "pop"], how="left")
tg[["k", "scheme", "pop", "target", "metric", "n", "est", "lo", "hi"]].to_csv(T / "exp4_test_targets.csv", index=False)

# 14: graph models against the baselines on the edge target
log14 = LOGS / "14_test_server_early.log"
rows = []
for m, rs in blocks(log14, re.compile(r"^(\w+)(?: \(cents\))?, (\w+) wallets, held-out half$")):
    rows += [dict(k=k, pop=m[2], method=meth, metric=m[1], est=e, lo=lo, hi=hi) for meth, k, e, lo, hi in rs]
cents_to_dollars(pd.DataFrame(rows)).to_csv(T / "exp4_test_graph.csv", index=False)
rows = []
for m, rs in blocks(log14, re.compile(r"^weighted edge correlation, graph model minus XGBoost own, (\w+) wallets")):
    rows += [dict(k=k, pop=m[1], method=meth, vs="xgb_own", metric="wcorr_edge", diff=e, lo=lo, hi=hi)
             for meth, k, e, lo, hi in rs]
pd.DataFrame(rows).to_csv(T / "exp4_test_graph_paired.csv", index=False)

for name in ["reliability", "persistence", "targets", "graph", "graph_paired"]:
    d = pd.read_csv(T / f"exp4_test_{name}.csv")
    print(f"exp4_test_{name}.csv: {len(d)} rows")
