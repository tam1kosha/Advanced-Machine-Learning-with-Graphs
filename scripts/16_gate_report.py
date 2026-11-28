"""Step 16 (iteration 5): Gates B and C side by side, from 14's per-tag tables.

Gate B: GNN settings (README; `grid` stage of run_server.sh) — every setting is reported, none is picked.
Gate C: as-of nodes for markets without a pre-cutoff node (15, tag `asof`, default GNN settings).
Pass rule (README, fixed before the run): a graph model beats both baselines (history-only, XGBoost own)
on new wallets at every k <= 10: paired 95% CI of the weighted edge correlation above 0 against each.
(The README asks for both periods; this is the train period only.)
Inputs: outputs/tables/exp4_{split}_graph{,_paired}_{tag}.csv; for the figure also exp4_test_graph_paired.csv
(period 2 at default settings, 17) when present. Outputs: outputs/tables/exp5_{split}_gates.csv,
outputs/figures/exp5_{split}_gates.png.
usage: python scripts/16_gate_report.py [split] [tags, comma (default repro,wide,fan,widefan,slow,asof)]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmgraph.plotstyle import METHOD_COLOR, METHOD_LABEL, apply_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
split = sys.argv[1] if len(sys.argv) > 1 else "train"
tags = sys.argv[2].split(",") if len(sys.argv) > 2 else ["repro", "wide", "fan", "widefan", "slow", "asof"]
T = ROOT / "outputs/tables"
GATE = {"repro": "B (default settings, = iteration 4)", "wide": "B", "fan": "B", "widefan": "B", "slow": "B",
        "asof": "C (as-of market nodes)"}

rows = []
for tag in tags:
    f, fp = T / f"exp4_{split}_graph_{tag}.csv", T / f"exp4_{split}_graph_paired_{tag}.csv"
    if not f.exists():
        print("missing", f.name)
        continue
    R, Q = pd.read_csv(f), pd.read_csv(fp)
    R = R[(R.metric == "wcorr_edge") & (R.k <= 10)]
    Q = Q[(Q.metric == "wcorr_edge") & (Q.k <= 10)]
    for (pop, k, m), q in Q.groupby(["pop", "k", "method"]):
        x = q[q.vs == "xgb_own"].iloc[0]
        est = R[(R["pop"] == pop) & (R.k == k) & (R.method == m)].iloc[0]
        ref = R[(R["pop"] == pop) & (R.k == k) & (R.method == "xgb_own")].iloc[0]
        rows.append(dict(tag=tag, gate=GATE.get(tag, "?"), pop=pop, k=k, method=m, wcorr=est.est, xgb_own=ref.est,
                         d_xgb=x["diff"], lo_xgb=x.lo, hi_xgb=x.hi, beats_both=bool((q.lo > 0).all())))
D = pd.DataFrame(rows).round(4)
D.to_csv(T / f"exp5_{split}_gates.csv", index=False)

with pd.option_context("display.width", 200, "display.max_rows", 200):
    for pop in ("new", "existing"):
        d = D[D["pop"] == pop]
        cell = d.d_xgb.map("{:+.3f}".format) + " [" + d.lo_xgb.map("{:+.3f}".format) + ", " + d.hi_xgb.map("{:+.3f}".format) + "]"
        print(f"\n{pop} wallets: weighted edge correlation, graph model minus XGBoost own (paired 95% CI)")
        print(d.assign(c=cell).pivot_table(index=["tag", "method"], columns="k", values="c", aggfunc="first")
              .reindex(tags, level=0).to_string())
    n = D[D["pop"] == "new"]
    verdict = n.groupby(["tag", "method"]).beats_both.all()
    print("\npass rule (new wallets, every k <= 10, CI > 0 vs both baselines):")
    for (tag, m), ok in verdict.items():
        print(f"  {tag:8s} {m:8s} {'PASS' if ok else 'fail'}  (k passing: "
              f"{list(n[(n.tag == tag) & (n.method == m) & n.beats_both].k)})")
    print("->", "a graph model PASSES on the train period" if verdict.any() else "NO graph model passes (train period)")

# Figure: a forest plot of the pass rule. New wallets, one panel per k, one row per setting; the period-2
# run at default settings (17, exp4_test_graph_paired.csv) is added as the last row when present.
SETTING = {"repro": "default: hidden 64, fan-out 10/5", "wide": "wider: hidden 128, batch 2048",
           "fan": "more neighbours: fan-out 20/10", "widefan": "wider + more neighbours, 60 epochs",
           "slow": "slower: lr 0.001, 80 epochs", "asof": "as-of market nodes (default GNN)"}
new = D[D["pop"] == "new"][["tag", "k", "method", "d_xgb", "lo_xgb", "hi_xgb"]]
rows = [(t, SETTING.get(t, t)) for t in tags if t in set(new.tag)]
p2 = T / "exp4_test_graph_paired.csv"
if split == "train" and p2.exists():
    q = pd.read_csv(p2).query("pop == 'new' and metric == 'wcorr_edge' and vs == 'xgb_own' and k <= 10")
    new = pd.concat([new, q.rename(columns={"diff": "d_xgb", "lo": "lo_xgb", "hi": "hi_xgb"})
                     .assign(tag="period2")[new.columns]])
    rows.append(("period2", "period 2: default settings"))
gate_of = {"asof": "C", "period2": "B"}
ks = sorted(new.k.unique())
apply_style()
fig, axes = plt.subplots(1, len(ks), figsize=(12.5, 0.48 * len(rows) + 1.6), sharey=True, sharex=True,
                         gridspec_kw=dict(wspace=0.08))
off = {"hgnn": -0.22, "sage": 0.0, "xgb_nbr": 0.22}
for a, k in zip(axes, ks):
    for i, (t, _) in enumerate(rows):
        for m, dy in off.items():
            q = new[(new.tag == t) & (new.k == k) & (new.method == m)]
            if not len(q):
                continue
            q = q.iloc[0]
            a.plot([q.lo_xgb, q.hi_xgb], [i + dy] * 2, color=METHOD_COLOR[m], lw=1.6, solid_capstyle="butt")
            a.plot(q.d_xgb, i + dy, "o", color=METHOD_COLOR[m], ms=5,
                   label=METHOD_LABEL[m] if (k == ks[0] and i == 0) else None)
    for y in [i - 0.5 for i, (t, _) in enumerate(rows) if i and gate_of.get(t) != gate_of.get(rows[i - 1][0])]:
        a.axhline(y, color="#c9c8c3", lw=0.8)
    a.axvline(0, color="#0b0b0b", lw=1)
    a.set_title(f"k = {k}", loc="center", fontsize=10)
    a.grid(axis="y", visible=False)
    a.set_xlim(-0.032, 0.032)
    a.set_xticks([-0.02, 0, 0.02], ["−.02", "0", "+.02"])
axes[0].set_yticks(range(len(rows)), [r for _, r in rows], fontsize=8.5)
axes[0].set_ylim(len(rows) - 0.45, -0.55)
for i, (t, _) in enumerate(rows):
    axes[-1].text(0.035, i, f"Gate {gate_of.get(t, 'B')}", va="center", fontsize=8, color="#52514e")
fig.supxlabel("new wallets: graph model − XGBoost on own trades, weighted edge correlation, paired 95% CI (right of 0 = the graph helps)",
              fontsize=9.5, color="#52514e", y=0.0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
fig.savefig(ROOT / f"outputs/figures/exp5_{split}_gates.png", bbox_inches="tight")
