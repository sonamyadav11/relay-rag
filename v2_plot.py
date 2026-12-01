"""One picture of the v2 comparisons: success % with 95% confidence intervals, from results_v2.csv.
    python v2_plot.py      ->  v2_results.png
Bars whose whiskers overlap are not distinguishable at this sample size."""
import csv
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v2_report import LABELS, SECTIONS, wilson

rows = collections.defaultdict(list)
for r in csv.DictReader(open("results_v2.csv", newline="", encoding="utf-8")):
    rows[r["scenario"]].append(r)

SHORT = ["Fixed pacing (v1) vs adaptive limiter\n(provider halves its limit)",
         "Incident burst, 70% repeated questions",
         "Control: 20 different questions\n(nothing to share)",
         "Repetition sweep: share asking a hot question"]
fig, axes = plt.subplots(len(SECTIONS), 1, figsize=(9, 11), gridspec_kw={"height_ratios": [2, 5, 3, 6]})
V1 = {"lh_v1", "bi_v1", "u20_v1", "h30_v1", "h90_v1"}
for ax, (title, names), short in zip(axes, SECTIONS, SHORT):
    names = [n for n in names if rows.get(n)]
    ys = range(len(names))[::-1]
    for y, n in zip(ys, names):
        rs = rows[n]
        k = sum(1 for r in rs if r["status"] == "ok")
        lo, hi = wilson(k, len(rs))
        p = k / len(rs) * 100
        base = n in V1 or n.endswith("_v1")
        ax.barh(y, p, color="#9aa5b1" if base else "#2b6cb0", height=0.6)
        ax.errorbar(p, y, xerr=[[max(0, p - lo)], [max(0, hi - p)]], color="black", capsize=3, lw=1)
        ax.text(1.5, y, f"{p:.0f}%", va="center", fontsize=9, fontweight="bold", color="black" if base else "white")
    ax.set_yticks(list(ys)); ax.set_yticklabels([LABELS.get(n, n) for n in names], fontsize=9)
    ax.set_xlim(0, 105); ax.set_title(short, fontsize=10, loc="left"); ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Requests answered (%), 95% confidence interval; grey = v1 baseline")
fig.suptitle("v2 load-handling vs v1 (stand-in service, 3 random seeds per bar)", fontsize=12)
fig.tight_layout()
fig.savefig("v2_results.png", dpi=150)
print("saved v2_results.png")
