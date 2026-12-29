"""
Draw the README charts from the full dataset.

    python charts.py [--data data_2025_2026] [--out figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

from model import fit, load

BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MIN_GAMES = 80
LABELS = {
    "l_cancel_rate": "L-cancel success rate", "button_presses_per_min": "Button presses per minute",
    "rolls_per_min": "Rolls per minute", "spotdodges_per_min": "Spot dodges per minute",
    "missed_tech_share": "Missed-tech share", "grab_success": "Grab success rate",
    "wavedashes_per_min": "Wavedashes per minute",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def wilson(wins, n):
    p, z2 = wins / n, 1.96 ** 2
    mid, half = p + z2 / (2 * n), 1.96 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (mid - half) / (1 + z2 / n), (mid + half) / (1 + z2 / n)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def dots(ax, y, x, lo, hi):
    ax.hlines(y, lo, hi, color=BLUE, lw=2)
    ax.plot(x, y, "o", color=BLUE, ms=8, mec="white", mew=1.5)


def habits_chart(df, out):
    res, table, used = fit(df)
    t = table.sort_values("odds_ratio")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvline(1, color=MUTED, lw=1)
    dots(ax, y, t.odds_ratio, t.ci_low, t.ci_high)
    for yi, r in zip(y, t.itertuples()):
        left = r.ci_high < 1                    # keep the label clear of the line at 1
        ax.text(r.ci_low / 1.015 if left else r.ci_high * 1.015, yi, f"{r.odds_ratio:.2f}",
                va="center", ha="right" if left else "left")
    ax.set_xscale("log")
    ax.set_xlim(0.76, 2.25)
    ax.xaxis.set_major_locator(FixedLocator([0.8, 1, 1.25, 1.5, 2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, [LABELS[i] for i in t.index])
    ax.set_xlabel("Odds ratio of winning per 1 standard deviation (95% CI). 1 = no link.")
    style(ax)
    fig.suptitle(f"Habits linked to winning, {len(used):,} games", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "habits.png", dpi=160)


def matchups_chart(df, out):
    d = df[df.match_mode == "unranked"]
    groups = {}
    for me in ("Marth", "Falco"):
        a = d[d.character == me].groupby("opp_character").won.agg(["sum", "count"])
        groups[me] = a[a["count"] >= MIN_GAMES].assign(rate=lambda x: x["sum"] / x["count"]).sort_values("rate")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True,
                             gridspec_kw={"height_ratios": [len(a) for a in groups.values()]})
    for ax, (me, a) in zip(axes, groups.items()):
        lo, hi = wilson(a["sum"], a["count"])
        y = np.arange(len(a))
        dots(ax, y, a.rate, lo, hi)
        for yi, h, r in zip(y, hi, a.rate):
            ax.text(h + 0.008, yi, f"{r:.0%}", va="center")
        ax.set_yticks(y, [f"{c}  (n={n})" for c, n in a["count"].items()])
        ax.set_ylim(-0.6, len(a) - 0.4)
        ax.set_title(f"Playing {me} against", loc="left", fontsize=10, color=MUTED)
        ax.set_xlim(0.5, 1.03)
        ax.xaxis.set_major_locator(FixedLocator([0.5, 0.6, 0.7, 0.8, 0.9, 1]))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        style(ax)
    axes[-1].set_xlabel(f"Win rate with 95% Wilson interval; matchups with {MIN_GAMES}+ games")
    fig.suptitle("Unranked win rate by matchup", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "matchups.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_2025_2026")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    df = load(args.data)
    habits_chart(df, out)
    matchups_chart(df, out)
    print(f"Charts written to {out}/")
