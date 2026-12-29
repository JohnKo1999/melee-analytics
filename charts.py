"""
Draw the README charts from the full dataset, plus versions split by opponent rank
(unranked mode only) when ranks.py has been run.

    python charts.py [--data data_2025_2026] [--out figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

from statsmodels.stats.multitest import multipletests

from habits import (BAND_NAMES, MIN_OPPONENTS, habit_links, load_habits, option_table, throw_table)
from matchups import openings_table, wilson
from model import RANKS, fit, load
from moves import MIN_LINK_LOSSES, MIN_USES, SIDE_B_MOVE, SIDE_B_ORDER, load_moves, win_links

LIGHT_BLUE = "#a9cdf5"
BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MIN_GAMES = 80
MATCHUP_LOSSES = 30     # to get its own habits chart
MIN_GAMES_RANK = 20     # per matchup and rank group, where samples are smaller
# single ranks have too few losses to model, so ranks are grouped to have 65+ losses each
RANK_GROUPS = {"Silver to Platinum": ["Bronze", "Silver", "Gold", "Platinum"],
               "Diamond and Master": ["Diamond", "Master"], "Grandmaster": ["Grandmaster"]}
LABELS = {
    "l_cancel_rate": "L-cancel success rate", "button_presses_per_min": "Button presses per minute",
    "rolls_per_min": "Rolls per minute", "spotdodges_per_min": "Spot dodges per minute",
    "missed_tech_share": "Missed-tech share", "grab_success": "Grab success rate",
    "wavedashes_per_min": "Wavedashes per minute",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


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
    ax.set_xlim(0.72, 2.6)
    ax.xaxis.set_major_locator(FixedLocator([0.8, 1, 1.25, 1.5, 2, 2.5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, [LABELS[i] for i in t.index])
    ax.set_xlabel("Odds ratio of winning per 1 standard deviation (95% CI). 1 = no link.")
    style(ax)
    fig.suptitle(f"Habits linked to winning as Marth, {len(used):,} games", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "habits.png", dpi=160)


def matchups_chart(df, out):
    groups = {}
    for mode in ("unranked", "direct"):
        a = df[df.match_mode == mode].groupby("opp_character").won.agg(["sum", "count"])
        groups[mode] = a[a["count"] >= MIN_GAMES].assign(rate=lambda x: x["sum"] / x["count"]).sort_values("rate")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True,
                             gridspec_kw={"height_ratios": [len(a) for a in groups.values()]})
    for ax, (mode, a) in zip(axes, groups.items()):
        lo, hi = wilson(a["sum"], a["count"])
        y = np.arange(len(a))
        dots(ax, y, a.rate, lo, hi)
        for yi, h, r in zip(y, hi, a.rate):
            ax.text(h + 0.008, yi, f"{r:.0%}", va="center")
        ax.set_yticks(y, [f"{c}  (n={n})" for c, n in a["count"].items()])
        ax.set_ylim(-0.6, len(a) - 0.4)
        ax.set_title(f"{mode.capitalize()}, against", loc="left", fontsize=10, color=MUTED)
        ax.set_xlim(0.35, 1.03)
        ax.xaxis.set_major_locator(FixedLocator([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        style(ax)
    axes[-1].set_xlabel(f"Win rate with 95% Wilson interval; matchups with {MIN_GAMES}+ games")
    fig.suptitle("Marth win rate by matchup, unranked vs. direct", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "matchups.png", dpi=160)


def ranks_chart(df, out):
    """Unranked-mode win rate by the opponent's latest rank."""
    t = df[df.match_mode == "unranked"].groupby("opp_rank").won.agg(["sum", "count"])
    t = t.loc[[k for k in reversed(RANKS) if k in t.index]]
    lo, hi = wilson(t["sum"], t["count"])
    y, rate = np.arange(len(t)), t["sum"] / t["count"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    dots(ax, y, rate, lo, hi)
    for yi, h, v in zip(y, hi, rate):
        ax.text(h + 0.004, yi, f"{v:.0%}", va="center")
    ax.set_yticks(y, [f"{k}  (n={n})" for k, n in t["count"].items()])
    ax.set_xlim(0.7, 1.0)
    ax.xaxis.set_major_locator(FixedLocator([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1]))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Win rate with 95% Wilson interval; n = games. Axis starts at 70%.")
    style(ax)
    fig.suptitle("Marth unranked win rate by opponent's latest rank", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "ranks.png", dpi=160)


def habits_by_rank_chart(df, out):
    d = df[df.match_mode == "unranked"]
    fits = {name: fit(d[d.opp_rank.isin(ranks)])[1:] for name, ranks in RANK_GROUPS.items()}
    order = fit(d)[1].sort_values("odds_ratio").index       # same row order in every panel
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, (name, (table, used)) in zip(axes, fits.items()):
        t = table.loc[order]
        ax.axvline(1, color=MUTED, lw=1)
        dots(ax, y, t.odds_ratio, t.ci_low, t.ci_high)
        for yi, r in zip(y, t.itertuples()):
            ax.text(r.ci_high * 1.03, yi, f"{r.odds_ratio:.2f}", va="center")
        ax.set_xscale("log")
        ax.set_xlim(0.53, 3.5)
        ax.xaxis.set_major_locator(FixedLocator([0.6, 1, 1.5, 2, 3]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_yticks(y, [LABELS[i] for i in order])
        ax.set_title(f"{name}\n{len(used):,} games, {int((1 - used.won).sum())} losses",
                     loc="left", fontsize=10, color=MUTED)
        style(ax)
    axes[1].set_xlabel("Odds ratio of winning per 1 standard deviation (95% CI). 1 = no link.")
    fig.suptitle("Habits linked to winning as Marth, by opponent's latest rank (unranked)",
                 x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "habits_by_rank.png", dpi=160)


def matchups_by_rank_chart(df, out):
    d = df[df.match_mode == "unranked"]
    groups = {}
    for name, ranks in RANK_GROUPS.items():
        a = d[d.opp_rank.isin(ranks)].groupby("opp_character").won.agg(["sum", "count"])
        groups[name] = a[a["count"] >= MIN_GAMES_RANK]
    shown = set().union(*(a.index for a in groups.values()))
    counts = d.opp_character.value_counts()
    order = sorted(shown, key=lambda c: counts[c])          # most-played matchup on top
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.4), sharex=True, sharey=True)
    for ax, (name, a) in zip(axes, groups.items()):
        lo, hi = wilson(a["sum"], a["count"])
        for c in a.index:
            yi, rate = order.index(c), a["sum"][c] / a["count"][c]
            dots(ax, yi, rate, lo[c], hi[c])
            ax.text(1.03, yi, f"{rate:.0%}", va="center")
            ax.text(1.32, yi, f"n={a['count'][c]}", va="center", ha="right", color=MUTED, fontsize=9)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0.3, 1.33)
        ax.xaxis.set_major_locator(FixedLocator([0.4, 0.6, 0.8, 1]))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(name, loc="left", fontsize=10, color=MUTED)
        style(ax)
    axes[1].set_xlabel(f"Win rate with 95% Wilson interval. Blank = under {MIN_GAMES_RANK} games.")
    fig.suptitle("Marth unranked win rate by matchup and opponent's latest rank",
                 x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "matchups_by_rank.png", dpi=160)


def matchups_by_rank_year_chart(df, out, years=("2025", "2026")):
    """matchups_by_rank, comparing two years within each row."""
    d = df[(df.match_mode == "unranked") & df.year.isin(years)]
    looks = {years[0]: dict(color="#8a8a8a", mfc="white", mec="#8a8a8a", dy=0.17),    # hollow gray
             years[1]: dict(color=BLUE, mfc=BLUE, mec=BLUE, dy=-0.17)}                 # solid blue
    groups, rows = {}, set()
    for name, ranks in RANK_GROUPS.items():
        x = d[d.opp_rank.isin(ranks)]
        x = pd.concat([x, x.assign(opp_character="All matchups")])
        a = x.groupby(["opp_character", "year"]).won.agg(["sum", "count"])
        groups[name] = a = a[a["count"] >= MIN_GAMES_RANK]
        both = a.groupby(level=0).size()
        rows |= set(both[both == 2].index)              # comparable in at least one panel
    counts = d.opp_character.value_counts()
    order = sorted(rows, key=lambda c: counts.get(c, np.inf))
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.8), sharex=True, sharey=True)
    for ax, (name, a) in zip(axes, groups.items()):
        for (c, year), r in a.iterrows():
            if c not in rows:
                continue
            k, rate = looks[year], r["sum"] / r["count"]
            yi = order.index(c) + k["dy"]
            lo, hi = wilson(r["sum"], r["count"])
            ax.hlines(yi, lo, hi, color=k["color"], lw=2)
            ax.plot(rate, yi, "o", ms=7, mfc=k["mfc"], mec=k["mec"], mew=1.5)
            ax.text(1.03, yi, f"{rate:.0%}", va="center", fontsize=9)
            ax.text(1.32, yi, f"n={int(r['count'])}", va="center", ha="right", color=MUTED, fontsize=8)
        ax.axhline(len(order) - 1.5, color=AXIS, lw=0.8)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0.45, 1.33)
        ax.xaxis.set_major_locator(FixedLocator([0.6, 0.8, 1]))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(name, loc="left", fontsize=10, color=MUTED)
        style(ax)
    axes[1].set_xlabel(f"Win rate with 95% Wilson interval. Missing = under {MIN_GAMES_RANK} games that year.")
    handles = [plt.Line2D([], [], color=k["color"], lw=2, marker="o", ms=7, mfc=k["mfc"], mec=k["mec"],
                          mew=1.5, label=year) for year, k in looks.items()]
    fig.suptitle(f"Marth unranked win rate by matchup and opponent's latest rank, {years[0]} vs. {years[1]}",
                 x=0.02, ha="left", weight="bold")
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "matchups_by_rank_2025_vs_2026.png", dpi=160)


def openings_chart(df, out):
    """Openings per kill, mine vs. theirs, by matchup in each mode and by opponent rank."""
    un, di = df[df.match_mode == "unranked"], df[df.match_mode == "direct"]
    panels = [("Unranked, against", openings_table(un, "opp_character", MIN_GAMES)),
              ("Direct, against", openings_table(di, "opp_character", MIN_GAMES))]
    if "opp_rank" in df:
        t = openings_table(un, "opp_rank", MIN_GAMES)
        panels.append(("Unranked, by opponent's latest rank", t.drop(index=["All", "Unknown"], errors="ignore")))
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 9.4), sharex=True,
                             gridspec_kw={"height_ratios": [len(t) + 1 for _, t in panels]})
    for ax, (title, t) in zip(axes, panels):
        t = t.iloc[::-1]
        y = np.arange(len(t))
        ax.hlines(y, t.mine, t.theirs, color=GRID, lw=3)
        ax.plot(t.theirs, y, "o", ms=8, mfc="white", mec="#8a8a8a", mew=1.5, label="Opponents")
        ax.plot(t.mine, y, "o", ms=8, color=BLUE, label="Me")
        for yi, r in zip(y, t.itertuples()):
            left = r.mine <= r.theirs
            ax.text(r.mine + (-0.25 if left else 0.25), yi, f"{r.mine:.1f}", va="center", ha="right" if left else "left")
            ax.text(r.theirs + (0.25 if left else -0.25), yi, f"{r.theirs:.1f}", va="center",
                    ha="left" if left else "right", color=MUTED)
        ax.set_yticks(y, [f"{'All matchups' if k == 'All' else k}  (n={n})" for k, n in t.games.items()])
        ax.set_ylim(-0.6, len(t) - 0.4)
        ax.set_xlim(4, 15)
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        style(ax)
    axes[-1].set_xlabel(f"Openings per kill (lower is better). n = games; groups with {MIN_GAMES}+ games.")
    fig.suptitle("Openings per kill as Marth, me vs. opponents", x=0.02, ha="left", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "openings_per_kill.png", dpi=160)


def moves_chart(df, data, out):
    """Share of uses that landed or hit shield, for every move and both grabs."""
    t = load_moves(data, df).iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 7.6))
    ax.barh(y, t.success, height=0.62, color=BLUE, label="Landed")
    ax.barh(y, t.on_shield, left=t.success + 0.002, height=0.62, color=LIGHT_BLUE, label="Hit shield")
    for yi, r in zip(y, t.itertuples()):
        ax.text(r.success + r.on_shield + 0.01, yi, f"{r.success:.0%}", va="center")
    ax.set_yticks(y, [f"{k}  (n={n:,})" for k, n in t.uses.items()])
    for tick in ax.get_yticklabels():
        if "grab" in tick.get_text().lower():
            tick.set_fontweight("bold")
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of uses. Label = landed. n = times used. The rest missed or were cut short.")
    style(ax)
    fig.suptitle(f"How often my Marth's moves land, {len(df):,} games", x=0.02, ha="left", weight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "moves.png", dpi=160)


def moves_winning_chart(df, data, out):
    """How using, and landing, each move is linked to winning."""
    links = win_links(data, df)
    order = links[links["what"] == "land"].sort_values("points").move.tolist()
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharex=True, sharey=True)
    for ax, what, title in ((axes[0], "land", f"Landing it more often\n(games with {MIN_USES}+ uses)"),
                            (axes[1], "use", "Using it more\n(as a share of all my moves)")):
        t = links[links["what"] == what].set_index("move").reindex(order)
        ax.axvline(0, color=MUTED, lw=1)
        dots(ax, y, t.points, t.lo, t.hi)
        for yi, r in zip(y, t.itertuples()):
            left = r.hi < 0
            ax.text(r.lo - 0.3 if left else r.hi + 0.3, yi, f"{r.points:+.1f}", va="center",
                    ha="right" if left else "left")
        ax.set_yticks(y, order)
        ax.set_xlim(-11, 12.5)
        ax.xaxis.set_major_locator(FixedLocator([-10, -5, 0, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}" if v else "0"))
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        style(ax)
    fig.supxlabel("Change in win rate, in percentage points, per 1 standard deviation more (95% CI). 0 = no link.",
                  fontsize=10, color=MUTED)
    fig.suptitle(f"How my Marth's moves are linked to winning, {len(df):,} games", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "moves_winning.png", dpi=160)


MATCHUP_COLUMNS = [None, "Fox", "Falco", "Captain Falcon", "Marth", "Sheik"]     # None = all


def moves_winning_by_matchup_chart(df, data, out):
    """Grid of moves.win_links for each matchup and rank group with enough losses (unranked)."""
    d = df[df.match_mode == "unranked"]
    cells, columns = [], []
    for who in MATCHUP_COLUMNS:
        for rank, ranks in {"All ranks": RANKS, **RANK_GROUPS}.items():
            x = d[d.opp_rank.isin(ranks) & ((d.opp_character == who) | (who is None))]
            t = win_links(data, x)
            if t.empty:
                continue
            columns.append((who or "All matchups", rank, len(x), int((1 - x.won).sum())))
            swings = win_links(data, x, side_b=True) if (Path(data) / "side_b.csv").exists() else None
            cells.append(pd.concat([t, swings]).assign(col=len(columns) - 1))
    t = pd.concat(cells)
    rare = set(SIDE_B_ORDER) - set(t.move[t.col == 0])      # swings too rare even over all games
    t = t[~t.move.isin(rare)].copy()
    # many comparisons at once: keep the share of false alarms among coloured cells near 5%
    t["clear"] = multipletests(t.p, alpha=0.05, method="fdr_bh")[0]
    first = t[(t.col == 0) & (t["what"] == "land") & ~t.move.isin(SIDE_B_ORDER)].sort_values("points", ascending=False).move.tolist()
    order = first + [m for m in t.move.unique() if m not in first and m not in SIDE_B_ORDER]
    at = order.index(SIDE_B_MOVE) + 1               # its separate swings go right below it
    order[at:at] = [m for m in SIDE_B_ORDER if m in set(t.move)]
    cmap = LinearSegmentedColormap.from_list("rb", ["#d9534f", "#f3f3f3", BLUE])
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 13.8))
    for ax, what, title in ((axes[0], "land", f"Landing it more often (games with {MIN_USES}+ uses)"),
                            (axes[1], "use", "Using it more (as a share of all my moves)")):
        for r in t[t["what"] == what].itertuples():
            y = order.index(r.move)
            if r.clear:
                ax.add_patch(plt.Rectangle((r.col - 0.48, y - 0.46), 0.96, 0.92, lw=0,
                                           color=cmap(0.5 + np.clip(r.points, -15, 15) / 30)))
            dark = r.clear and abs(r.points) > 9
            ax.text(r.col, y, f"{r.points:+.1f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK if r.clear else "#9a9a9a", weight="bold" if r.clear else "normal")
        ax.set_xlim(-0.5, len(columns) - 0.5)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(range(len(order)), [m.replace("Side B ", "") if m in SIDE_B_ORDER else m for m in order])
        for m, tick in zip(order, ax.get_yticklabels()):
            if m in SIDE_B_ORDER:
                tick.set(color=MUTED, fontsize=9, style="italic")
        ax.set_xticks(range(len(columns)), [f"{r.replace(' to ', ' to' + chr(10)).replace(' and ', ' and' + chr(10))}"
                                            + f"\n{n:,} games\n{l} losses" for _, r, n, l in columns], fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        names = [c[0] for c in columns]
        for who in dict.fromkeys(names):
            at = [i for i, k in enumerate(names) if k == who]
            ax.annotate(who, (np.mean(at), 1), xycoords=("data", "axes fraction"), xytext=(0, 55),
                        textcoords="offset points", ha="center", weight="bold", fontsize=9)
            if at[0]:
                ax.axvline(at[0] - 0.5, color=AXIS, lw=0.8)
        ax.set_title(title, loc="left", fontsize=11, color=MUTED, pad=74)
    fig.suptitle("How my Marth's moves are linked to winning, by matchup and opponent's latest rank (unranked)",
                 x=0.02, ha="left", weight="bold")
    fig.supxlabel("Change in win rate, in percentage points, per 1 standard deviation more. "
                  "Blue = clear link to winning, red = to losing, gray number = no clear link.\n"
                  f"Blank = under {MIN_LINK_LOSSES} losses, or a move I rarely use there. Other matchup and rank combinations have too few losses to show.",
                  fontsize=9, color=MUTED)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out / "moves_winning_by_matchup.png", dpi=150)


def habits_all_chart(df, data, path, against=""):
    """Every measured habit by area: my rate and its link to winning."""
    d = load_habits(data, df)
    t = habit_links(d).dropna(subset=["points"])
    fig, ax = plt.subplots(figsize=(11, 15))
    ax.axvline(0, color=MUTED, lw=1)
    y, ticks, last = 0, [], None
    for r in t.itertuples():
        if r.area != last:
            y -= 0.6 if last is None else 1.5
            ax.text(-0.64, y + 0.05, r.area.rstrip("*") + (" (partly the scoreboard)" if "*" in r.area else ""),
                    transform=ax.get_yaxis_transform(), weight="bold", va="center")
            last = r.area
        y -= 1
        clear = r.lo > 0 or r.hi < 0
        ax.hlines(y, r.lo, r.hi, color=BLUE if clear else "#b0b0b0", lw=2)
        ax.plot(r.points, y, "o", ms=8, color=BLUE if clear else "#b0b0b0", mec="white", mew=1.5)
        left = r.hi < 0
        ax.text(r.lo - 0.25 if left else r.hi + 0.25, y, f"{r.points:+.1f}", va="center",
                ha="right" if left else "left", color=INK if clear else MUTED)
        ax.text(-0.02, y, r.mine, transform=ax.get_yaxis_transform(), va="center", ha="right", color=MUTED)
        ax.text(-0.62, y, r.habit, transform=ax.get_yaxis_transform(), va="center")
    ax.text(-0.02, 0.4, "My rate", transform=ax.get_yaxis_transform(), ha="right", color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(y - 0.8, 0.9)
    low, high = min(-7.6, t.lo.min() - 2.6), max(13.6, t.hi.max() + 2.6)
    ax.set_xlim(low, high)
    step = 5 if high - low < 30 else 10
    ax.xaxis.set_major_locator(FixedLocator(np.arange(np.ceil(low / step) * step, high, step)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}" if v else "0"))
    ax.set_xlabel("Win-rate points per 1 standard deviation more (95% CI). Gray = no clear link.")
    style(ax)
    fig.suptitle(f"All measured habits as Marth{against} and their link to winning, {len(d):,} games",
                 x=0.02, ha="left", weight="bold")
    fig.subplots_adjust(left=0.41, right=0.97, top=0.95, bottom=0.05)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def habits_by_matchup_charts(df, data, out):
    """One habits_all chart per opponent character I have enough losses against."""
    folder = out / "habits_by_matchup"
    folder.mkdir(exist_ok=True)
    for who, x in df.groupby("opp_character"):
        lost = x[x.won == 0]
        if len(lost) >= MATCHUP_LOSSES and lost.opponent_id.nunique() >= MIN_OPPONENTS:
            habits_all_chart(x, data, folder / f"{who.lower().replace(' ', '_')}.png", f" vs. {who}")


def throws_options_chart(df, data, out):
    """What each throw leads to by percent, and which options I pick."""
    th, o = throw_table(data, df), option_table(data, df)
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f7fd", BLUE])
    fig = plt.figure(figsize=(11, 8.6))
    grid = fig.add_gridspec(2, 1, hspace=0.42, left=0.11, right=0.98, top=0.86, bottom=0.05)
    top, low = grid[0].subgridspec(1, 2, wspace=0.28), grid[1].subgridspec(1, 4, wspace=0.75)
    throws = ["Up throw", "Forward throw", "Down throw", "Back throw"]
    for k, (col, title, f) in enumerate((("damage", "Average damage after the throw", "{:.0f}"),
                                         ("kills", "How often it led to a kill", "{:.0%}"))):
        ax = fig.add_subplot(top[k])
        v, n = th[col].unstack().loc[throws, BAND_NAMES], th.n.unstack().loc[throws, BAND_NAMES]
        peak = np.nanmax(v.to_numpy())
        for i in range(len(throws)):
            for j in range(len(BAND_NAMES)):
                z = v.iat[i, j]
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, lw=0, color=cmap(0.85 * z / peak)))
                ink = "white" if z / peak > 0.75 else INK
                ax.text(j, i - 0.08, f.format(z), ha="center", va="center", weight="bold", color=ink)
                ax.text(j, i + 0.27, f"n={n.iat[i, j]:,}", ha="center", va="center", fontsize=7.5, color=ink)
        ax.set_xlim(-0.5, len(BAND_NAMES) - 0.5)
        ax.set_ylim(len(throws) - 0.5, -0.5)
        ax.set_xticks(range(len(BAND_NAMES)), BAND_NAMES, fontsize=9)
        ax.set_yticks(range(len(throws)), throws)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{title}, by their percent", loc="left", fontsize=10, color=MUTED, pad=8)
    for k, (kind, title) in enumerate((("Out of shield", "Out of shield"), ("Tech", "When I could tech"),
                                       ("Getup", "After a missed tech"), ("Ledge", "From the ledge"))):
        ax = fig.add_subplot(low[k])
        s = o.loc[kind].share.iloc[::-1]
        ax.barh(range(len(s)), s, height=0.6, color=BLUE)
        for i, z in enumerate(s):
            ax.text(z + 0.02, i, f"{z:.0%}", va="center", fontsize=9)
        ax.set_yticks(range(len(s)), s.index, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{title}\n(n={int(o.loc[kind].n.sum()):,})", loc="left", fontsize=10, color=MUTED)
    fig.suptitle(f"What my Marth's throws lead to, and which options I pick, {len(df):,} games",
                 x=0.02, y=0.98, ha="left", weight="bold")
    fig.savefig(out / "throws_and_options.png", dpi=150)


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
    openings_chart(df, out)
    if (Path(args.data) / "moves.csv").exists():
        moves_chart(df, args.data, out)
        moves_winning_chart(df, args.data, out)
        if "opp_rank" in df:
            moves_winning_by_matchup_chart(df, args.data, out)
    else:
        print("No moves.csv in the data folder, so the moves charts were skipped (run moves.py first).")
    if (Path(args.data) / "habits.csv").exists():
        habits_all_chart(df, args.data, out / "habits_all.png")
        habits_by_matchup_charts(df, args.data, out)
        throws_options_chart(df, args.data, out)
    else:
        print("No habits.csv in the data folder, so those charts were skipped (run habits.py first).")
    if "opp_rank" in df:
        ranks_chart(df, out)
        habits_by_rank_chart(df, out)
        matchups_by_rank_chart(df, out)
        matchups_by_rank_year_chart(df, out)
    else:
        print("No ranks.csv in the data folder, so the by-rank charts were skipped (run ranks.py first).")
    print(f"Charts written to {out}/")
