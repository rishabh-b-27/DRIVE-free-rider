"""Summarise the runs (last 50 epochs) and draw figure.png. Writes summary.csv."""
import csv
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
CONDS = [("naive", "No DRIVE"), ("drive", "Both follow\nDRIVE"), ("free_rider", "A free-rides,\nno lies"),
         ("under_reporter", "A always\nreports \u22123"), ("steering_liar", "A steers B\nwith lies")]
A_COL, B_COL = "#C2571A", "#1F5A92"


def load():
    out = {}
    for c, _ in CONDS:
        runs = [np.genfromtxt(HERE / "data" / f"{c}_{s}.csv", delimiter=",", skip_header=1) for s in range(1, 11)]
        out[c] = np.array([r[-50:, 1:].mean(0) for r in runs])   # seeds x (payA, payB, coopA, coopB)
    return out


def summarise(d):
    rows = []
    for c, _ in CONDS:
        x = d[c]; n = len(x); m = x.mean(0)
        h = stats.t.ppf(0.975, n - 1) * x.std(0, ddof=1) / np.sqrt(n)
        rows.append([c, n, *np.round(np.column_stack([m, h]).ravel(), 3)])
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seeds"] + [f"{q}{s}" for q in ("payoff_A", "payoff_B", "coop_A", "coop_B") for s in ("", "_ci95")])
        w.writerows(rows)
    return rows


def mechanism():
    tot = {}
    for r in csv.DictReader(open(HERE / "data_mechanism.csv")):
        if r["phase"] == "epochs 350-399" and r["A"] == "D":
            n, s = tot.get(r["B"], (0, 0.0)); k = int(r["steps"])
            tot[r["B"]] = (n + k, s + k * float(r["mean_shaped_reward_B"]))
    return {b: s / n for b, (n, s) in tot.items()}


def draw(d, mech):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.9, 3.1), gridspec_kw=dict(width_ratios=[2.5, 1], wspace=0.32))
    rng = np.random.default_rng(0)
    for i, (c, _) in enumerate(CONDS):
        for off, col, k, mk in ((-0.17, A_COL, 0, "o"), (0.17, B_COL, 1, "s")):
            y = d[c][:, k]
            ax.scatter(i + off + rng.uniform(-0.06, 0.06, len(y)), y, s=13, color=col, alpha=0.45, lw=0, marker=mk, zorder=2)
            ax.plot([i + off - 0.13, i + off + 0.13], [y.mean()] * 2, color=col, lw=2.2, zorder=3)
    ax.set_xticks(range(len(CONDS)), [l for _, l in CONDS])
    ax.set_ylim(-3.2, 0.55); ax.set_yticks([0, -1, -2, -3]); ax.set_xlim(-0.55, 4.55)
    ax.set_ylabel("True payoff per step")
    ax.set_title("An agent that never lies can still exploit DRIVE")
    ax.scatter([], [], s=22, color=A_COL, marker="o", label="Agent A (may deviate)")
    ax.scatter([], [], s=22, color=B_COL, marker="s", label="Agent B (follows DRIVE)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.0), borderpad=0, handletextpad=0.2, columnspacing=1.2)
    x = np.arange(2); true, shaped = [-3, -2], [mech["C"], mech["D"]]
    bx.scatter(x - 0.1, true, s=34, facecolor="white", edgecolor=B_COL, lw=1.4, marker="s", zorder=3)
    bx.scatter(x + 0.1, shaped, s=34, color=B_COL, marker="D", zorder=3)
    bx.annotate("", (0.08, mech["C"] - 0.12), (-0.09, -2.86), arrowprops=dict(arrowstyle="->", color="#6B6B6B", lw=1))
    bx.text(0.24, mech["C"], "what B\nlearns from", va="center", fontsize=8, color=B_COL)
    bx.text(0.05, -3, "true payoff", va="center", fontsize=8, color=B_COL)
    bx.set_xticks(x, ["B is\nexploited", "B defends\nitself"]); bx.set_xlim(-0.4, 1.4)
    bx.set_ylim(-3.2, 0.55); bx.set_yticks([0, -1, -2, -3]); bx.set_ylabel("Reward to B while A defects")
    bx.set_title("Why B never leaves")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelsize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    d = load()
    for r in summarise(d): print(*r)
    m = mechanism(); print("B's shaped reward while A defects:", m)
    draw(d, m).savefig(HERE / "figure.png")
