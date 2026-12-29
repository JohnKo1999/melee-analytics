"""
Which controllable habits are linked to winning, after accounting for matchup and stage?

    python model.py [--data data/] [--matchup Jigglypuff] [--mode unranked|direct]
                    [--opponent opp_xxxxxxxx]

Fits a logistic regression of win/loss on standardised habit features, with both characters,
the stage and the match mode as controls. Standard errors are clustered by opponent. Prints odds ratios: an odds ratio of 1.30 for
l_cancel_rate means one standard deviation more L-cancelling goes with 30% higher odds
of winning, holding the other features fixed. This is an association, not proof of cause.

Outcome-style stats (neutral win ratio, damage per opening, openings per kill) are left
out on purpose: they are part of how a game is won, so they would "explain" winning
trivially and hide the habits you can actually change.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from build_dataset import anon

HABITS = ["l_cancel_rate", "button_presses_per_min", "rolls_per_min", "spotdodges_per_min",
          "missed_tech_share", "grab_success", "wavedashes_per_min"]
MIN_GAMES = 60          # below this, coefficients are mostly noise
MIN_PER_OUTCOME = 15    # need enough wins AND losses
MY_CHARACTERS = {"Marth"}   # only games where I play these are used, everywhere
MIN_CATEGORY = 30       # characters, stages, etc. seen less often are grouped as "Other"

RANKS = ["Bronze", "Silver", "Gold", "Platinum", "Diamond", "Master", "Grandmaster",
         "Unranked", "Unknown"]     # opponent's latest rank, from ranks.py


def load(data_dir: str) -> pd.DataFrame:
    g = pd.read_csv(f"{data_dir}/games.csv")
    p = pd.read_csv(f"{data_dir}/player_games.csv")
    df = p[p.is_me].merge(g[g.is_valid][["game_id", "stage", "duration_s", "match_mode", "start_at"]], on="game_id")
    opp = p[~p.is_me][["game_id", "openings", "kills", "button_presses_per_min"]]
    df = df.merge(opp.rename(columns={"openings": "opp_openings", "kills": "opp_kills",
                                  "button_presses_per_min": "opp_presses_per_min"}),
                  on="game_id", how="left", validate="one_to_one")
    df = df[df.won.notna() & df.character.isin(MY_CHARACTERS)].copy()
    df["year"] = df.start_at.astype(str).str[:4]
    mins = df.duration_s / 60
    df["won"] = df.won.astype(bool).astype(int)
    df["rolls_per_min"] = df.rolls / mins
    df["spotdodges_per_min"] = df.spotdodges / mins
    df["wavedashes_per_min"] = df.wavedashes / mins
    knockdowns = df.missed_techs + df.techs_in_place + df.tech_rolls + df.wall_techs
    df["missed_tech_share"] = df.missed_techs / knockdowns.replace(0, np.nan)
    df["grab_success"] = df.grabs_landed / df.grab_attempts.replace(0, np.nan)
    ranks = Path(data_dir) / "ranks.csv"
    if ranks.exists():
        df = df.merge(pd.read_csv(ranks), on="opponent_id", how="left")
    return df


def add_filters(ap: argparse.ArgumentParser):
    """Command-line filters shared by model.py and matchups.py."""
    ap.add_argument("--mode", choices=["unranked", "direct", "ranked"], help="limit to one match mode")
    ap.add_argument("--opponent", nargs="+", metavar="ID",
                    help="limit to these people: opp_xxxxxxxx IDs or connect codes like ABCD#123")
    ap.add_argument("--matchup", help="limit to one opponent character, e.g. Jigglypuff")
    ap.add_argument("--rank", nargs="+", type=str.capitalize, choices=RANKS,
                    help="limit to opponents whose latest rank is one of these (unranked mode; run ranks.py first)")


def apply_filters(df: pd.DataFrame, args) -> pd.DataFrame:
    if args.mode:
        df = df[df.match_mode == args.mode]
    if args.opponent:
        # connect codes are stored hashed, so hash what was typed the same way
        ids = [anon(o.upper()) if "#" in o else o for o in args.opponent]
        df = df[df.opponent_id.isin(ids)]
    if args.matchup:
        df = df[df.opp_character.str.lower() == args.matchup.lower()]
    if args.rank:
        if "opp_rank" not in df:
            sys.exit("No ranks.csv in the data folder yet: run ranks.py first.")
        # ranks were only looked up for unranked-mode opponents
        df = df[(df.match_mode == "unranked") & df.opp_rank.isin(args.rank)]
    return df


def pool_rare(s: pd.Series, won: pd.Series) -> pd.Series:
    """Group categories that are rare, or were only ever won (or lost): those break the fit."""
    by = won.groupby(s)
    keep = (by.transform("size") >= MIN_CATEGORY) & (by.transform("nunique") > 1)
    out = s.where(keep, "Other")
    # a leftover "Other" that is itself all wins (or all losses) joins the most common group
    if keep.any() and won[~keep].nunique() == 1:
        out = s.where(keep, s[keep].mode()[0])
    return out


CONTROLS = ["opp_character", "character", "stage", "match_mode"]
FEW_CONTROLS = ["opp_character", "match_mode"]      # for samples too small to support them all


def fit(df: pd.DataFrame, features=HABITS, control_for=CONTROLS):
    """Return (fitted model, odds-ratio table, games used)."""
    df = df.dropna(subset=features).copy()
    # standardise so odds ratios are "per 1 standard deviation"
    for c in features:
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    controls = []
    for c in control_for:
        df[c] = pool_rare(df[c], df.won)
        if df[c].nunique() > 1:
            controls.append(f"C({c})")
    formula = "won ~ " + " + ".join(list(features) + controls)
    # games against the same opponent are related, so standard errors are clustered on them
    # (impossible with a single opponent, where plain robust errors are used instead)
    groups = pd.factorize(df.opponent_id)[0]
    cov = ({"cov_type": "cluster", "cov_kwds": {"groups": groups}} if groups.max() > 0
           else {"cov_type": "HC1"})
    model = smf.logit(formula, data=df).fit(disp=False, maxiter=200, **cov)
    if not model.mle_retvals.get("converged", True):
        print("WARNING: the model did not converge. Usually two features carry the same "
              "information, or one perfectly predicts wins. Try --matchup, or drop a feature.")
    ci = np.exp(model.conf_int())
    table = pd.DataFrame({
        "odds_ratio": np.exp(model.params),
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": model.pvalues,
    }).loc[list(features)].round(3).sort_values("odds_ratio", ascending=False)
    return model, table, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    add_filters(ap)
    args = ap.parse_args()

    df = apply_filters(load(args.data), args)
    df = df.dropna(subset=HABITS)

    wins, losses = int(df.won.sum()), int((1 - df.won).sum())
    print(f"{len(df)} games ({wins} wins, {losses} losses)")
    if len(df) < MIN_GAMES or min(wins, losses) < MIN_PER_OUTCOME:
        sys.exit(f"Not enough data to model yet: need at least {MIN_GAMES} games with "
                 f"{MIN_PER_OUTCOME}+ wins and {MIN_PER_OUTCOME}+ losses.")

    model, out, _ = fit(df)
    formula = model.model.formula
    print(f"\nLogistic regression: {formula}\n")
    print(out.to_string())
    n_opp = df.opponent_id.nunique()
    if n_opp < 30:
        print(f"\nNOTE: only {n_opp} opponent(s) here, so treat the intervals as rough: they are "
              "probably too narrow, and say little about anyone else.")
    print(f"\nPseudo R-squared: {model.prsquared:.3f}")
    print("Odds ratio > 1: more of this habit goes with winning. A CI that crosses 1 is not "
          "distinguishable from no effect.")


if __name__ == "__main__":
    main()
