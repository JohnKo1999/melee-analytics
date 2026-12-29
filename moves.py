"""
How often each of my moves (and grabs) connects, read from the original replays.

    python moves.py "/path/to/Slippi replays"       # parse replays -> data folder/moves.csv
    python moves.py                                 # print the table
    python moves.py --mode direct --matchup Fox     # same filters as matchups.py
    python moves.py --wins                          # how each move is linked to winning
    python moves.py --side-b                        # side B split by hit and direction (also with --wins)

One use = one time the move was started, so a multi-hit move counts once.
  landed    the opponent took damage from that move before it ended (grabs: they were grabbed)
  shielded  it didn't land, but the opponent's shield was hit while it was out
  missed    neither. Includes moves cut short by landing or being hit, or thrown out on purpose.
Throws and pummels are left out: they only happen after a grab has landed. Counter "lands" when it
is triggered. The special-move states are Marth's, so this only covers my Marth games.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import FIRST_PLAYABLE_FRAME, anon
from model import CONTROLS, FEW_CONTROLS, add_filters, apply_filters, fit, load
from slp import EV_GAME_START, EV_PAYLOADS, EV_POST_FRAME, EV_PRE_FRAME, _fixed_str

# move -> (action states, states that can start a new use, "last attack landed" ID)
MOVES = {
    "Jab": ({44, 45, 46}, {44}, {2, 3, 4}),
    "Dash attack": ({50}, {50}, {6}),
    "Forward tilt": (set(range(51, 56)),) * 2 + ({7},),
    "Up tilt": ({56}, {56}, {8}),
    "Down tilt": ({57}, {57}, {9}),
    "Forward smash": (set(range(58, 63)),) * 2 + ({10},),
    "Up smash": ({63}, {63}, {11}),
    "Down smash": ({64}, {64}, {12}),
    "Neutral air": ({65}, {65}, {13}),
    "Forward air": ({66}, {66}, {14}),
    "Back air": ({67}, {67}, {15}),
    "Up air": ({68}, {68}, {16}),
    "Down air": ({69}, {69}, {17}),
    "Shield Breaker (B)": (set(range(341, 349)), {341, 345}, {18}),
    "Dancing Blade (side B)": (set(range(349, 367)), {349, 358}, {19}),
    "Dolphin Slash (up B)": ({367, 368}, {367, 368}, {20}),
    "Counter (down B)": (set(range(369, 373)), {369, 371}, {21}),
    "Getup attack": ({187, 195}, {187, 195}, {50, 51}),
    "Ledge attack": ({256, 257}, {256, 257}, {61, 62}),
    "Grab": ({212, 213}, {212}, None),
    "Dash grab": ({214, 215}, {214}, None),
}
# each Dancing Blade swing: grounded and airborne versions of a state are 9 apart
SIDE_B_MOVE = "Dancing Blade (side B)"
SIDE_B = {"Side B 1st hit": {349, 358},             # saved as "..., ground" or "..., air"
          "Side B 2nd hit, up": {350, 359}, "Side B 2nd hit, side": {351, 360},
          "Side B 3rd hit, up": {352, 361}, "Side B 3rd hit, side": {353, 362},
          "Side B 3rd hit, down": {354, 363}, "Side B 4th hit, up": {355, 364},
          "Side B 4th hit, side": {356, 365}, "Side B 4th hit, down": {357, 366}}
SIDE_B_ORDER = ["Side B 1st hit, ground", "Side B 1st hit, air", *list(SIDE_B)[1:]]
GRAB_PULL = {213, 215}          # I enter these only when the grab connects
COUNTER_HIT = {370, 372}
SHIELD_HIT = 181                # opponent's shield-stun state
MARTH = 9                       # external character ID


def read_post_frames(path: str, trigger: bool = False):
    """(players, columns) from the post-frame events only: far quicker than slp.read_slp.
    trigger=True adds how far L/R was pressed (0 to 1), from the pre-frame events."""
    buf = Path(path).read_bytes()
    assert buf[:11] == b"{U\x03raw[$U#l", "unexpected .slp header"
    pos, end = 15, 15 + int.from_bytes(buf[11:15], "big")
    assert buf[pos] == EV_PAYLOADS
    n = buf[pos + 1]
    sizes = {buf[i]: int.from_bytes(buf[i + 1:i + 3], "big") + 1 for i in range(pos + 2, pos + 1 + n, 3)}
    pos += 1 + n
    offsets, before, players = [], [], {}
    while pos < end:
        cmd = buf[pos]
        if cmd == EV_POST_FRAME:
            offsets.append(pos)
        elif cmd == EV_PRE_FRAME:
            before.append(pos)
        elif cmd == EV_GAME_START:
            for port in range(4):
                if buf[pos + 0x66 + 0x24 * port] == 0:          # human
                    at = pos + 0x221 + 0xA * port
                    players[port] = (_fixed_str(buf[at:at + 10]), buf[pos + 0x65 + 0x24 * port])
        pos += sizes[cmd]
    raw, at = np.frombuffer(buf, np.uint8), np.array(offsets)

    def col(offset, dtype, at=at):
        width = np.dtype(dtype).itemsize
        return raw[at[:, None] + np.arange(offset, offset + width)].copy().view(dtype).ravel()
    df = pd.DataFrame({
        "frame": col(0x1, ">i4").astype(int), "port": col(0x5, "u1"), "follower": col(0x6, "u1"),
        "state": col(0x8, ">u2").astype(int), "pct": col(0x16, ">f4").astype(float),
        "last": col(0x1E, "u1"), "stocks": col(0x21, "u1").astype(int),
        "age": col(0x22, ">f4").astype(float), "x": col(0xA, ">f4").astype(float),
        "y": col(0xE, ">f4").astype(float), "facing": col(0x12, ">f4").astype(float)})
    if trigger:
        pre = np.array(before)
        t = pd.DataFrame({"frame": col(0x1, ">i4", pre).astype(int), "port": col(0x5, "u1", pre),
                          "follower": col(0x6, "u1", pre), "trigger": col(0x29, ">f4", pre).astype(float)})
        keys = ["frame", "port", "follower"]
        df = (df.drop_duplicates(keys, keep="last")
              .merge(t.drop_duplicates(keys, keep="last"), on=keys, how="left"))
    return players, df


def my_frames(path: str, opponent_id: str, trigger: bool = False):
    """(my frames, opponent's frames), one row per frame with rollbacks removed."""
    players, df = read_post_frames(path, trigger)
    opp = [p for p, (code, _) in players.items() if anon(code) == opponent_id]
    me = [p for p in players if p not in opp]
    assert len(opp) == len(me) == 1, "could not tell the players apart"
    assert players[me[0]][1] == MARTH, "I am not Marth here"
    df = df[df.follower == 0].drop_duplicates(["frame", "port"], keep="last")
    frames = np.arange(FIRST_PLAYABLE_FRAME, df.frame.max() + 1)
    return tuple(df[df.port == p].set_index("frame").reindex(frames).ffill().bfill()
                 for p in (me[0], opp[0]))


def count_moves(job):
    """Rows of (game_id, move, uses, landed, shielded) for one replay, or an error string."""
    path, game_id, opponent_id = job
    try:
        m, o = my_frames(path, opponent_id)
    except Exception as e:
        return f"{game_id}: {e!r}"

    st, age, last = m.state.to_numpy(int), m.age.to_numpy(), m["last"].to_numpy(int)
    changed = np.r_[True, st[1:] != st[:-1]]
    # the same state again with its timer reset is a new use (e.g. two forward airs in one jump)
    again = np.r_[False, (st[1:] == st[:-1]) & (age[1:] < age[:-1])]
    hurt = (np.diff(o.pct, prepend=o.pct.iloc[0]) > 0) & (np.diff(o.stocks, prepend=o.stocks.iloc[0]) == 0)
    o_st = o.state.to_numpy(int)
    shield = (o_st == SHIELD_HIT) & np.r_[True, o_st[1:] != o_st[:-1]]

    rows = []
    for move, (states, starts, ids) in MOVES.items():
        inside = np.isin(st, list(states))
        entered = inside & ~np.r_[False, inside[:-1]]
        begin = np.flatnonzero(entered | (np.isin(st, list(starts)) & again))
        leave = np.flatnonzero(~inside)
        uses = landed = blocked = 0
        for k, b in enumerate(begin):
            i = np.searchsorted(leave, b)
            e = leave[i] if i < len(leave) else len(st)          # first frame after the move
            if k + 1 < len(begin):
                e = min(e, begin[k + 1])
            if move == "Dash attack" and e < len(st) and st[e] == 214:
                continue                                         # boost grab: counted as a dash grab
            uses += 1
            if ids is None:
                ok = np.isin(st[b:e], list(GRAB_PULL)).any()
            elif move.startswith("Counter"):
                ok = np.isin(st[b:e], list(COUNTER_HIT)).any()
            else:
                # one frame past the end: in a trade I am already in hitstun when my hit registers
                ok = (hurt[b:e + 1] & np.isin(last[b:e + 1], list(ids))).any()
            landed += bool(ok)
            blocked += bool(not ok and ids is not None and shield[b:e].any())
        if uses:
            rows.append((game_id, move, uses, landed, blocked))

    for name, states in SIDE_B.items():
        inside = np.isin(st, list(states))
        # moving between ground and air keeps the timer running, so that is still the same swing
        for b in np.flatnonzero(inside & (~np.r_[False, inside[:-1]] | again)):
            stop = np.flatnonzero(~inside[b:] | np.r_[False, again[b + 1:]])
            e = b + stop[0] if len(stop) else len(st)
            label = name if name != "Side B 1st hit" else f"{name}, {'ground' if st[b] == 349 else 'air'}"
            ok = (hurt[b:e + 1] & (last[b:e + 1] == 19)).any()
            rows.append((game_id, label, 1, int(ok), int(not ok and shield[b:e].any())))
    return rows


def parse(folder: str, data: str, limit: int | None = None) -> pd.DataFrame:
    d = load(data).merge(pd.read_csv(f"{data}/games.csv")[["game_id", "file_name"]], on="game_id")
    d = d[d.character == "Marth"]
    if limit:
        d = d.sample(limit, random_state=0)
    where = {p.name: str(p) for p in Path(folder).rglob("*.slp")}
    jobs = [(where.get(f, f), g, o) for f, g, o in zip(d.file_name, d.game_id, d.opponent_id)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        results = list(pool.map(count_moves, jobs, chunksize=25))
    errors = [r for r in results if isinstance(r, str)]
    print(f"Read {len(jobs) - len(errors):,} of {len(jobs):,} games", *errors[:5], sep="\n")
    return pd.DataFrame([row for r in results if not isinstance(r, str) for row in r],
                        columns=["game_id", "move", "uses", "landed", "shielded"])


def load_moves(data: str, games: pd.DataFrame, file: str = "moves") -> pd.DataFrame:
    """Totals per move over `games`, best success rate first. file="side_b" for the swings."""
    m = pd.read_csv(f"{data}/{file}.csv")
    t = m[m.game_id.isin(games.game_id)].groupby("move")[["uses", "landed", "shielded"]].sum()
    t["success"] = t.landed / t.uses
    t["on_shield"] = t.shielded / t.uses
    return t.sort_values("success", ascending=False)


MIN_USES = 3            # a game counts towards "landing it" only with this many uses
MIN_LINK_LOSSES, MIN_LINK_OPPONENTS = 15, 10    # losses needed, and from how many people
FULL_CONTROL_LOSSES = 60                        # below this, only matchup and mode are controlled for


def win_links(data: str, games: pd.DataFrame, side_b: bool = False) -> pd.DataFrame:
    """Per move: change in win probability (points) for one standard deviation more of
    `use` (the move's share of all my moves that game) and `land` (its success rate that game).
    Each is a separate logistic regression with model.fit's controls and clustered errors; `land`
    also holds `use` fixed. Small samples can't support every control, so under
    FULL_CONTROL_LOSSES losses only the opponent's character and match mode are. Only moves I use at least once a game on average.
    side_b=True gives the separate Dancing Blade swings instead (at least once every 10 games)."""
    m = pd.read_csv(f"{data}/moves.csv")
    m = m[m.game_id.isin(games.game_id)]
    uses = m.pivot(index="game_id", columns="move", values="uses").fillna(0)
    lands = m.pivot(index="game_id", columns="move", values="landed").fillna(0)
    total, least = uses.sum(axis=1), 1
    if side_b:
        m = pd.read_csv(f"{data}/side_b.csv")
        uses, lands = (m[m.game_id.isin(total.index)].pivot(index="game_id", columns="move", values=v)
                       .reindex(total.index).fillna(0) for v in ("uses", "landed"))
        least = 0.1
    share = uses.div(total, axis=0)
    base, rows = games.set_index("game_id"), []
    for move in uses.columns[uses.mean() >= least]:
        d = base.join(pd.DataFrame({"use": share[move], "land": lands[move] / uses[move].replace(0, np.nan),
                                    "n_uses": uses[move]}), how="inner")
        enough = d[d.n_uses >= MIN_USES]
        for what, x, features in (("use", d, ["use"]), ("land", enough, ["land", "use"])):
            lost = x[x.won == 0]
            if len(lost) < MIN_LINK_LOSSES or lost.opponent_id.nunique() < MIN_LINK_OPPONENTS:
                continue
            res, _, used = fit(x, features, CONTROLS if len(lost) >= FULL_CONTROL_LOSSES else FEW_CONTROLS)
            if not res.mle_retvals["converged"]:
                continue
            e = res.get_margeff().summary_frame().loc[what]
            third = pd.qcut(x[what].rank(method="first"), 3, labels=False)
            rows.append({"move": move, "what": what, "games": len(used), "losses": len(lost), "points": 100 * e["dy/dx"],
                         "lo": 100 * (e["dy/dx"] - 1.96 * e["Std. Err."]),
                         "hi": 100 * (e["dy/dx"] + 1.96 * e["Std. Err."]), "p": e["Pr(>|z|)"],
                         "sd": 100 * x[what].std(), "won_low": x.won[third == 0].mean(),
                         "won_high": x.won[third == 2].mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="replay folder; leave out to use the saved moves.csv")
    ap.add_argument("--data", default="data_2025_2026")
    ap.add_argument("--wins", action="store_true", help="show how each move is linked to winning")
    ap.add_argument("--side-b", action="store_true", help="split Dancing Blade by hit and direction")
    add_filters(ap)
    args = ap.parse_args()
    out = Path(args.data) / "moves.csv"
    if args.folder:
        t = parse(args.folder, args.data)
        swing = t.move.isin(SIDE_B_ORDER)
        t[~swing].to_csv(out, index=False)
        t[swing].groupby(["game_id", "move"], as_index=False).sum().to_csv(out.with_name("side_b.csv"), index=False)
    if not out.exists():
        sys.exit("No moves.csv yet: run python moves.py with your replay folder first.")
    games = apply_filters(load(args.data), args)
    if args.side_b and not out.with_name("side_b.csv").exists():
        sys.exit("No side_b.csv yet: run python moves.py with your replay folder first.")
    t = load_moves(args.data, games, "side_b" if args.side_b else "moves")
    if args.side_b:
        t = t.reindex([k for k in SIDE_B_ORDER if k in t.index])
    if t.empty:
        sys.exit("No games match those filters.")
    print(f"{len(games):,} games\n")
    if args.wins:
        links = win_links(args.data, games, args.side_b)
        if links.empty:
            sys.exit(f"Not enough data: need {MIN_LINK_LOSSES}+ losses, from {MIN_LINK_OPPONENTS}+ opponents.")
        for what, title in (("use", "USING it more (share of all my moves)"),
                            ("land", f"LANDING it more often (games with {MIN_USES}+ uses)")):
            t = links[links["what"] == what].sort_values("points", ascending=False).set_index("move")
            print(f"{title}: win-rate points per 1 standard deviation (SD), after controls")
            print(pd.DataFrame({"points": t.points.map("{:+.1f}".format),
                                "95% range": t.lo.map("{:+.1f}".format) + " to " + t.hi.map("{:+.1f}".format),
                                "p": t.p.map("{:.4f}".format), "1 SD": t.sd.map("{:.1f}%".format),
                                "won, lowest third": t.won_low.map("{:.0%}".format),
                                "won, highest third": t.won_high.map("{:.0%}".format), "games": t.games, "losses": t.losses,
                                }).rename_axis(None).to_string(), "\n")
        print("The two 'won' columns are plain win rates with no controls. Links are not proof of cause.")
        if links.losses.min() < FULL_CONTROL_LOSSES:
            print(f"NOTE: rows with under {FULL_CONTROL_LOSSES} losses are rough, and don't control for stage.")
        return
    print(pd.DataFrame({"uses": t.uses.map("{:,}".format), "landed": t.success.map("{:.1%}".format),
                        "shielded": t.on_shield.map("{:.1%}".format),
                        "missed": (1 - t.success - t.on_shield).map("{:.1%}".format)}
                       ).rename_axis(None).to_string())


if __name__ == "__main__":
    main()
