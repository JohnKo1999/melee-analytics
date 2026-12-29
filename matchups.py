"""
Win rate by matchup, unranked vs. direct, with optional filters.

    python matchups.py                                  # unranked and direct side by side
    python matchups.py --mode direct                    # one mode only
    python matchups.py --ranks                          # unranked games by opponent's latest rank
    python matchups.py --rank Diamond Master            # matchups against those ranks only
    python matchups.py --openings                       # openings per kill, mine vs. theirs
    python matchups.py --openings --ranks               # same, by opponent's latest rank
    python matchups.py --opponents                      # who I play in direct, with their IDs
    python matchups.py --opponent opp_xxxxxxxx          # my record against one person
    python matchups.py --opponent "ABCD#123"            # same, by connect code
    python matchups.py --mode unranked --matchup Fox

Only games where I play a character in model.MY_CHARACTERS (Marth) are counted.
Ranges are 95% Wilson intervals.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from model import RANKS, add_filters, apply_filters, load


def wilson(wins, n):
    p, z2 = wins / n, 1.96 ** 2
    mid, half = p + z2 / (2 * n), 1.96 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (mid - half) / (1 + z2 / n), (mid + half) / (1 + z2 / n)


def record(df: pd.DataFrame, by: str, min_games: int) -> pd.DataFrame:
    """Games, win rate and interval for each value of `by`, one column group per match mode."""
    parts = {}
    for mode in sorted(df.match_mode.dropna().unique(), reverse=True):   # unranked, then direct
        t = df[df.match_mode == mode].groupby(by).won.agg(["sum", "count"])
        t = t[t["count"] >= min_games]
        if t.empty:
            continue
        lo, hi = wilson(t["sum"], t["count"])
        parts[mode] = pd.DataFrame({
            "games": t["count"].astype(str),
            "win rate": (t["sum"] / t["count"]).map("{:.0%}".format),
            "95% range": lo.map("{:.0%}".format) + "-" + hi.map("{:.0%}".format),
        })
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    order = df[by].value_counts()
    return out.loc[sorted(out.index, key=lambda k: -order[k])].fillna("-").rename_axis(None)


def rank_table(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate by the opponent's latest rank; every rank is shown, however few games."""
    t = df.groupby("opp_rank").agg(opponents=("opponent_id", "nunique"), games=("won", "size"),
                                   wins=("won", "sum"))
    t = t.loc[[r for r in RANKS if r in t.index]]
    lo, hi = wilson(t.wins, t.games)
    t["win rate"] = (t.wins / t.games).map("{:.1%}".format)
    t["95% range"] = lo.map("{:.0%}".format) + "-" + hi.map("{:.0%}".format)
    return t.rename_axis(None)


def openings_table(df: pd.DataFrame, by: str, min_games: int) -> pd.DataFrame:
    """Openings per kill = total openings / total kills (lower is better). Totals, not an average
    of per-game ratios, so games with no kills still count."""
    def summary(d):
        s = d[["openings", "kills", "opp_openings", "opp_kills"]].sum()
        return pd.Series({"games": len(d), "mine": s.openings / s.kills if s.kills else np.nan,
                          "theirs": s.opp_openings / s.opp_kills if s.opp_kills else np.nan})
    rows = {"All": summary(df)}
    keys = ([r for r in RANKS if r in set(df[by])] if by == "opp_rank" else df[by].value_counts().index)
    for k in keys:
        d = df[df[by] == k]
        if len(d) >= min_games:
            rows[k] = summary(d)
    t = pd.DataFrame(rows).T
    return t.assign(games=t.games.astype(int)).round(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_2025_2026")
    ap.add_argument("--min-games", type=int, default=10, help="hide smaller groups (default 10)")
    ap.add_argument("--opponents", action="store_true",
                    help="list opponents instead of characters (direct only unless --mode is given)")
    ap.add_argument("--ranks", action="store_true",
                    help="unranked win rate by opponent's latest rank (run ranks.py first)")
    ap.add_argument("--openings", action="store_true",
                    help="show openings per kill instead of win rate (lower is better)")
    add_filters(ap)
    args = ap.parse_args()
    if args.opponents and not args.mode:
        args.mode = "direct"
    if args.ranks:
        args.mode = "unranked"

    df = apply_filters(load(args.data), args)
    if df.empty:
        sys.exit("No games match those filters.")
    print(f"{len(df):,} games, {df.won.mean():.1%} won\n")
    if args.ranks:
        if "opp_rank" not in df:
            sys.exit("No ranks.csv in the data folder yet: run ranks.py first.")
    by = "opp_rank" if args.ranks else "opponent_id" if args.opponents else "opp_character"
    if args.openings:
        print("Openings per kill (lower is better)")
        print(openings_table(df, by, args.min_games).to_string())
        return
    if args.ranks:
        print(rank_table(df).to_string())
        return
    table = record(df, by, args.min_games)
    print(table.to_string() if len(table) else
          f"No group has {args.min_games}+ games; try a lower --min-games.")


if __name__ == "__main__":
    main()
