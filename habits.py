"""
More habits from the original replays: movement, positioning, defense, punishes, edgeguarding,
predictability and reactions. Covers my Marth games.

    python habits.py "/path/to/Slippi replays"      # parse replays -> habits, throws, options, knockdowns .csv
    python habits.py                                # print the results
    python habits.py --mode direct --matchup Fox    # same filters as matchups.py

habits.csv holds counts per game, so rates over many games are total / total.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import (AIRDODGE, CONVERSION_RESET_FRAMES, GRABBED, JUMPSQUAT,
                           KILL_CREDIT_FRAMES, LANDING_SPECIAL, MISSED_TECHS,
                           UNDER_CONTROL, entries)
from model import CONTROLS, FEW_CONTROLS, add_filters, apply_filters, fit, load
from moves import my_frames

# x position of the ledge on each stage
EDGE = {"Fountain of Dreams": 63.35, "Pokémon Stadium": 87.75, "Yoshi's Story": 56.0,
        "Dream Land": 77.27, "Battlefield": 68.4, "Final Destination": 85.57}
CORNER = 0.75               # "corner" = the outer quarter on either side
WAIT, TURN, DASH = 14, 18, 20
GONE = range(0, 14)         # dying, dead or respawning
HITSTUN = set(range(75, 92)) | set(range(239, 244))
SHIELD = range(178, 183)
HELD_SHIELD = [178, 179, 181]   # shield up (raising, holding, being hit), not letting go
HARD_PRESS = 0.999          # trigger pressed all the way; anything less, or Z, is a light shield
LEDGE = range(252, 264)
DASH_DANCE_FRAMES = 20      # a dash back the other way within this many frames
THROWS = {219: "Forward throw", 220: "Back throw", 221: "Up throw", 222: "Down throw"}
OUT_OF_SHIELD = {24: "Jump", 212: "Grab", 233: "Roll", 234: "Roll", 235: "Spot dodge", 244: "Shield drop"}
LEDGE_OPTIONS = {254: "Stand", 255: "Stand", 256: "Attack", 257: "Attack", 258: "Roll", 259: "Roll",
                 260: "Jump", 261: "Jump", 262: "Jump", 263: "Jump"}
GETUPS = {186: "Stand", 194: "Stand", 187: "Attack", 195: "Attack", 188: "Roll forward",
          196: "Roll forward", 189: "Roll back", 197: "Roll back"}
TECHS = {183: "Missed", 191: "Missed", 199: "In place", 200: "Roll forward", 201: "Roll back"}
MIN_OFFSTAGE_FRAMES = 20
KNOCKDOWN_WINDOW = 60       # frames after a knockdown to hit or grab them again (1 second)
WHIFF_RANGE, WHIFF_EXTRA = 40, 15   # their miss counts if I was this close; time to punish after it
HIGH_PERCENT = 100


def runs(mask):
    """(first, one past last) for every unbroken stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def punish_end(i, breaks, deaths, n):
    """Where a punish that is running at frame i ends: they get free, die, or the game ends."""
    b, d = np.searchsorted(breaks, i, "right"), np.searchsorted(deaths, i, "right")
    return min(breaks[b] if b < len(breaks) else n, deaths[d] if d < len(deaths) else n)


def punish(i, hits, dmg, breaks, deaths, n):
    """(end, damage, killed) of the punish running at frame i, including the hit on i."""
    end = punish_end(i, breaks, deaths, n)
    mine = hits[(hits >= i) & (hits <= end)]
    last = mine[-1] if len(mine) else None
    killed = False
    if last is not None:
        d = np.searchsorted(deaths, last, "right")
        if d < len(deaths) and deaths[d] - last <= KILL_CREDIT_FRAMES:
            killed = not ((hits > last) & (hits < deaths[d])).any()
    return end, dmg[i:end + 1].sum(), killed


def offstage_trips(p, st, edge):
    """Recovery attempts: (start, died) each time the player is knocked offstage and gets out of
    hitstun there. Reaching the stage or ledge counts as making it back."""
    x, y = np.abs(p.x.to_numpy()), p.y.to_numpy()
    dead = np.isin(st, range(0, 11))
    off = ((x > edge + 2) | (y < -5)) & ~np.isin(st, LEDGE) & ~np.isin(st, GONE)
    out = []
    for a, b in runs(off):
        s = st[a:b]
        stun = np.isin(s, list(HITSTUN))
        if b - a < MIN_OFFSTAGE_FRAMES or not stun.any() or b >= len(st):
            continue                                    # went out by choice, or the game ended
        if (~stun[np.argmax(stun):]).any():             # was able to act before the outcome
            out.append((a, bool(dead[b])))
    return out


def measure(job):
    """(habit counts, throws, options) for one replay, or an error string."""
    path, gid, opponent_id, stage = job
    try:
        m, o = my_frames(path, opponent_id, trigger=True)
    except Exception as e:
        return f"{gid}: {e!r}"
    n, edge = len(m), EDGE[stage]
    a, b = m.state.to_numpy(int), o.state.to_numpy(int)
    mx, ox = m.x.to_numpy(), o.x.to_numpy()
    r = {"game_id": gid, "frames": n}

    def damage(p):
        d = np.diff(p.pct.to_numpy(), prepend=p.pct.iloc[0])
        lost = np.diff(p.stocks.to_numpy(), prepend=p.stocks.iloc[0]) < 0
        return np.where((d > 0) & ~lost, d, 0.0), np.flatnonzero(lost)
    dealt, opp_deaths = damage(o)
    taken, _ = damage(m)
    hits = np.flatnonzero(dealt)
    grabs = entries(b, GRABBED)

    # movement
    dash = np.flatnonzero(entries(a, DASH) | ((a == DASH) & np.r_[False, np.diff(m.age.to_numpy()) < 0]))
    face = m.facing.to_numpy()
    r["dash_dances"] = int(((np.diff(dash) <= DASH_DANCE_FRAMES) & (face[dash[1:]] != face[dash[:-1]])).sum())
    r["still_frames"] = int((a == WAIT).sum())

    # positioning in neutral only: both on stage and neither being punished. Otherwise combos and
    # edgeguards would count as "holding center", which is just already winning
    both = np.ones(n, bool)
    for p, s in ((m, a), (o, b)):
        both &= ~np.isin(s, [*GONE, *LEDGE, *UNDER_CONTROL])
        both &= (np.abs(p.x.to_numpy()) <= edge + 2) & (p.y.to_numpy() >= -5)
    r["both_frames"] = int(both.sum())
    r["center_frames"] = int((both & (np.abs(mx) < np.abs(ox))).sum())
    r["corner_frames"] = int((both & (np.abs(mx) > CORNER * edge) & (np.abs(mx) <= edge)).sum())
    r["distance_sum"] = float(np.abs(mx - ox)[both].sum())

    # defense
    shield = np.isin(a, SHIELD)
    r["shield_frames"] = int(shield.sum())
    got_grabbed = entries(a, GRABBED)
    r["times_grabbed"] = int(got_grabbed.sum())
    r["grabbed_in_shield"] = int((got_grabbed & np.r_[False, shield[:-1]]).sum())
    # hard or light: which one I held for most of that shield
    press = np.nan_to_num(m.trigger.to_numpy())
    held = np.isin(a, HELD_SHIELD) & (press > 0)
    hard, light = held & (press >= HARD_PRESS), held & (press < HARD_PRESS)
    r["hard_frames"], r["light_frames"], r["held_frames"] = int(hard.sum()), int(light.sum()), int(held.sum())
    for key in ("hard", "light"):
        r[f"{key}_shields"] = r[f"{key}_grabbed"] = r[f"{key}_hit"] = 0
    for s, e in runs(shield):
        if not held[s:e].any():
            continue
        key = "light" if light[s:e].sum() > hard[s:e].sum() else "hard"
        r[f"{key}_shields"] += 1
        r[f"{key}_grabbed"] += bool(e < n and got_grabbed[e])
        r[f"{key}_hit"] += bool(e < n and a[e] in HITSTUN)       # poked, or hit as I let go
    options = []
    for _, e in runs(shield):
        if e < n and a[e] not in HITSTUN and a[e] not in GRABBED and a[e] not in GONE:
            options.append(("Out of shield", OUT_OF_SHIELD.get(a[e], "Let go")))
    # wavedash out of shield: shield -> jumpsquat -> airdodge (<=8f) -> special landing (<=10f),
    # the same timing build_dataset.py uses for wavedashes
    airdodge, land = (np.flatnonzero(entries(a, s)) for s in (AIRDODGE, LANDING_SPECIAL))
    r["shield_wavedashes"] = 0
    for _, e in runs(shield):
        if e < n and a[e] == JUMPSQUAT:
            ad = airdodge[(airdodge > e) & (airdodge <= e + 8)]
            r["shield_wavedashes"] += bool(len(ad) and ((land > ad[0]) & (land <= ad[0] + 10)).any())
    r["shields"] = len(runs(shield))
    r["shield_grabs"] = sum(k == ("Out of shield", "Grab") for k in options)
    r["shield_jumps"] = sum(k == ("Out of shield", "Jump") for k in options)

    # punishes
    busy = np.isin(b, list(UNDER_CONTROL)) | (dealt > 0)
    idx = np.arange(n)
    free_for = idx - np.maximum.accumulate(np.where(busy, idx, -10**6))
    breaks = np.flatnonzero(free_for == CONVERSION_RESET_FRAMES + 1)
    pct = o.pct.to_numpy()
    r["openings"] = r["high_openings"] = r["high_kills"] = 0
    end = -1
    for h in hits:
        if h <= end:
            continue
        end, _, killed = punish(h, hits, dealt, breaks, opp_deaths, n)
        r["openings"] += 1
        if h and pct[h - 1] >= HIGH_PERCENT:
            r["high_openings"] += 1
            r["high_kills"] += killed
    throws, end = [], -1
    grab_at = np.flatnonzero(grabs)
    r["grabs"], r["grab_punishes"], r["grab_damage"], r["grab_kills"] = len(grab_at), 0, 0.0, 0
    for k, g in enumerate(grab_at):
        stop, dmg, killed = punish(g, hits, dealt, breaks, opp_deaths, n)
        limit = min(stop + 1, grab_at[k + 1] if k + 1 < len(grab_at) else n)
        t = np.flatnonzero(np.isin(a[g:limit], list(THROWS)))
        throws.append((gid, THROWS[a[g + t[0]]] if len(t) else "No throw", float(pct[g]),
                       round(float(dmg), 1), bool(killed)))
        if g > end:                                     # first grab of this punish
            r["grab_punishes"] += 1
            r["grab_damage"] += float(dmg)
            r["grab_kills"] += killed
            end = stop

    # edgeguarding and recovery
    theirs, mine = offstage_trips(o, b, edge), offstage_trips(m, a, edge)
    r["edgeguards"], r["edgeguard_kills"] = len(theirs), sum(d for _, d in theirs)
    r["recoveries"], r["recovered"] = len(mine), sum(not d for _, d in mine)

    # predictability: the same option twice in a row
    ledge = [(e, LEDGE_OPTIONS.get(a[e], "Drop")) for _, e in runs(np.isin(a, [252, 253]))
             if e < n and a[e] not in HITSTUN and a[e] not in GONE]
    getup = [(i, GETUPS[a[i]]) for i in np.flatnonzero(entries_any(a, GETUPS))]
    tech = [(i, TECHS[a[i]]) for i in np.flatnonzero(entries_any(a, TECHS))]
    r["repeats"] = r["repeat_chances"] = 0
    for kind, seq in (("Ledge", ledge), ("Getup", getup), ("Tech", tech)):
        names = [k for _, k in seq]
        options += [(kind, k) for k in names]
        names = [k for k in names if k != "Missed"]     # a missed tech isn't a choice
        same = [x == y for x, y in zip(names, names[1:])]
        r[f"{kind.lower()}_repeats"], r[f"{kind.lower()}_chances"] = sum(same), len(same)
        r["repeats"] += sum(same)
        r["repeat_chances"] += len(same)
    r["missed_techs"] = sum(k == "Missed" for _, k in tech)

    # reactions
    mine_landed = (dealt > 0) | grabs

    # knockdowns: they land from tumble and miss the tech, tech in place or tech roll
    downs = []
    for i in np.flatnonzero(entries_any(b, TECHS)):
        again = np.flatnonzero(mine_landed[i + 1:i + 1 + KNOCKDOWN_WINDOW])
        dmg, killed = 0.0, False
        if len(again):
            _, dmg, killed = punish(i + 1 + again[0], hits, dealt, breaks, opp_deaths, n)
        downs.append((gid, "me", TECHS[b[i]], bool(len(again)), round(float(dmg), 1), bool(killed)))
    their_landed = (taken > 0) | got_grabbed
    for i in np.flatnonzero(entries_any(a, TECHS)):
        downs.append((gid, "opponent", TECHS[a[i]],
                      bool(their_landed[i + 1:i + 1 + KNOCKDOWN_WINDOW].any()), np.nan, False))
    mine_down = [d for d in downs if d[1] == "me"]
    for key, kinds in (("knockdowns_caused", set(TECHS.values())), ("their_missed_techs", {"Missed"}),
                       ("their_techs_in_place", {"In place"}), ("their_tech_rolls", {"Roll forward", "Roll back"})):
        these = [d for d in mine_down if d[2] in kinds]
        r[key], r[f"{key}_converted"] = len(these), sum(d[3] for d in these)
    r["knockdown_damage"] = sum(d[4] for d in mine_down)
    r["knockdown_kills"] = sum(d[5] for d in mine_down)
    r["times_knocked_down"] = len(downs) - len(mine_down)
    r["knocked_down_converted"] = sum(d[3] for d in downs if d[1] == "opponent")
    r["whiffs"] = r["whiffs_punished"] = 0
    attack = np.isin(b, range(44, 75)) | np.isin(b, [212, 214])
    dist = np.hypot(mx - ox, m.y.to_numpy() - o.y.to_numpy())
    for s, e in runs(attack):
        # their attack missed: I was close, able to act, and neither hit, grabbed nor blocking
        if (dist[s:e].min() > WHIFF_RANGE or taken[s:e + 1].any() or got_grabbed[s:e + 1].any()
                or np.isin(a[s:e], [181, *HITSTUN, *GONE]).any()):
            continue
        r["whiffs"] += 1
        r["whiffs_punished"] += bool(mine_landed[s:e + WHIFF_EXTRA].any())
    counts = pd.Series(options, dtype=object).value_counts()
    return r, throws, [(gid, kind, option, int(c)) for (kind, option), c in counts.items()], downs


def entries_any(states, options):
    """True on the first frame of each state in `options` (moving between two of them counts)."""
    return np.isin(states, list(options)) & np.r_[True, states[1:] != states[:-1]]


def parse(folder: str, data: str, limit: int | None = None):
    d = load(data).merge(pd.read_csv(f"{data}/games.csv")[["game_id", "file_name"]], on="game_id")
    d = d[d.character == "Marth"]
    if limit:
        d = d.sample(limit, random_state=1)
    where = {p.name: str(p) for p in Path(folder).rglob("*.slp")}
    jobs = [(where.get(f, f), g, o, s) for f, g, o, s in zip(d.file_name, d.game_id, d.opponent_id, d.stage)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        results = list(pool.map(measure, jobs, chunksize=25))
    good = [r for r in results if not isinstance(r, str)]
    print(f"Read {len(good):,} of {len(jobs):,} games", *[r for r in results if isinstance(r, str)][:5], sep="\n")
    return (pd.DataFrame([r[0] for r in good]),
            pd.DataFrame([t for r in good for t in r[1]], columns=["game_id", "throw", "percent", "damage", "killed"]),
            pd.DataFrame([t for r in good for t in r[2]], columns=["game_id", "kind", "option", "n"]),
            pd.DataFrame([t for r in good for t in r[3]],
                         columns=["game_id", "attacker", "response", "converted", "damage", "killed"]))


# (area, label, numerator, denominator, smallest denominator for one game to count, format)
MINUTE, PCT, PLAIN = "{:.1f}/min", "{:.0%}", "{:.1f}"
RATES = [
    ("Movement", "Dash dances", "dash_dances", "minutes", 0, MINUTE),
    ("Movement", "Wavedashes", "wavedashes", "minutes", 0, MINUTE),
    ("Movement", "Wavelands", "wavelands", "minutes", 0, MINUTE),
    ("Movement", "Standing still", "still_frames", "frames", 0, "{:.1%}"),
    ("Movement", "Button presses", "presses", "minutes", 0, "{:.0f}/min"),
    ("Movement", "Button presses minus opponent's", "press_gap", "minutes", 0, "{:+.0f}/min"),
    ("Movement", "L-cancel success", "l_cancel_success", "l_cancels", 5, PCT),
    ("Positioning", "Closer to center, in neutral", "center_frames", "both_frames", 0, PCT),
    ("Positioning", "In the corner, in neutral", "corner_frames", "both_frames", 0, PCT),
    ("Positioning", "Distance from opponent, in neutral", "distance_sum", "both_frames", 0, "{:.0f} units"),
    ("Defense", "Time in shield", "shield_frames", "frames", 0, "{:.1%}"),
    ("Defense", "Hard shielding", "hard_frames", "frames", 0, "{:.1%}"),
    ("Defense", "Light shielding", "light_frames", "frames", 0, "{:.1%}"),
    ("Defense", "Light share of shielding", "light_frames", "held_frames", 60, PCT),
    ("Defense", "Shield, then grab", "shield_grabs", "shields", 5, PCT),
    ("Defense", "Shield, then jump", "shield_jumps", "shields", 5, PCT),
    ("Defense", "Wavedash out of shield", "shield_wavedashes", "shields", 5, "{:.1%}"),
    ("Defense", "Grabbed while shielding", "grabbed_in_shield", "shields", 5, "{:.1%}"),
    ("Defense", "Grabbed out of a hard shield", "hard_grabbed", "hard_shields", 5, "{:.1%}"),
    ("Defense", "Grabbed out of a light shield", "light_grabbed", "light_shields", 5, "{:.1%}"),
    ("Defense", "Hit out of a hard shield", "hard_hit", "hard_shields", 5, "{:.1%}"),
    ("Defense", "Hit out of a light shield", "light_hit", "light_shields", 5, "{:.1%}"),
    ("Defense", "Rolls", "rolls", "minutes", 0, MINUTE),
    ("Defense", "Spot dodges", "spotdodges", "minutes", 0, MINUTE),
    ("Defense", "Air dodges (not wavedashes)", "plain_airdodges", "minutes", 0, MINUTE),
    ("Defense", "Ledge grabs", "ledge_grabs", "minutes", 0, MINUTE),
    ("Defense", "Missed techs", "missed_techs", "knockdowns", 2, PCT),
    ("Defense", "Tech rolls (vs. in place)", "tech_rolls", "ground_techs", 2, PCT),
    ("Predictability", "Same ledge, getup or tech option twice", "repeats", "repeat_chances", 3, PCT),
    ("Knockdowns*", "Knockdowns I cause", "knockdowns_caused", "minutes", 0, MINUTE),
    ("Knockdowns*", "Knockdowns I convert", "knockdowns_caused_converted", "knockdowns_caused", 3, PCT),
    ("Knockdowns*", "Damage per conversion", "knockdown_damage", "knockdowns_caused_converted", 2, PLAIN),
    ("Knockdowns*", "They convert when I'm knocked down", "knocked_down_converted", "times_knocked_down", 3, PCT),
    ("Reactions", "Punished their whiff", "whiffs_punished", "whiffs", 5, PCT),
    ("Punishes*", "Grab success", "grabs_landed", "grab_attempts", 3, PCT),
    ("Punishes*", "Damage per grab", "grab_damage", "grab_punishes", 2, PLAIN),
    ("Punishes*", "Kills per grab", "grab_kills", "grab_punishes", 2, PCT),
    ("Punishes*", f"Kills per opening at {HIGH_PERCENT}%+", "high_kills", "high_openings", 2, PCT),
    ("Edgeguarding*", "Kills when they are offstage", "edgeguard_kills", "edgeguards", 2, PCT),
    ("Edgeguarding*", "Making it back when I am offstage", "recovered", "recoveries", 2, PCT),
]       # * = close to the scoreboard: taking and keeping stocks is how games are won
MIN_LOSSES, MIN_OPPONENTS, FULL_CONTROL_LOSSES = 15, 10, 60


# games nobody really played (idle, or waiting for a quit): a few of these swamp the averages
IDLE_STILL, IDLE_PRESSES = 0.20, 40     # standing still over 20% of it, or under 40 presses/min


def load_habits(data: str, games: pd.DataFrame) -> pd.DataFrame:
    h = pd.read_csv(f"{data}/habits.csv").drop(columns=["missed_techs"])    # already in games
    d = games.merge(h, on="game_id", validate="one_to_one")
    idle = ((d.still_frames / d.frames > IDLE_STILL) | (d.button_presses_per_min < IDLE_PRESSES)
            | (d.opp_presses_per_min < IDLE_PRESSES))
    d = d[~idle].copy()
    d["minutes"] = d.frames / 3600
    d["presses"] = d.button_presses_per_min * d.minutes
    d["press_gap"] = (d.button_presses_per_min - d.opp_presses_per_min) * d.minutes
    d["l_cancels"] = d.l_cancel_success + d.l_cancel_fail
    d["plain_airdodges"] = (d.airdodges - d.wavedashes - d.wavelands).clip(lower=0)
    d["ground_techs"] = d.techs_in_place + d.tech_rolls
    d["knockdowns"] = d.missed_techs + d.ground_techs + d.wall_techs
    return d


def habit_links(d: pd.DataFrame) -> pd.DataFrame:
    """My overall rate for each habit, and the change in win rate (points) for one standard
    deviation more of it. Each habit is tested on its own, with model.fit's controls."""
    rows = []
    for area, label, top, bottom, least, fmt in RATES:
        row = {"area": area, "habit": label, "mine": fmt.format(d[top].sum() / max(d[bottom].sum(), 1e-9))}
        x = d[d[bottom] >= max(least, 1e-9)].copy()
        x["value"] = x[top] / x[bottom]
        lost = x[x.won == 0]
        if len(lost) >= MIN_LOSSES and lost.opponent_id.nunique() >= MIN_OPPONENTS and x.value.std() > 0:
            res, _, used = fit(x, ["value"], CONTROLS if len(lost) >= FULL_CONTROL_LOSSES else FEW_CONTROLS)
            if res.mle_retvals["converged"]:
                e = res.get_margeff().summary_frame().loc["value"]
                scale = 1 if "%" not in fmt else 100
                row |= {"points": 100 * e["dy/dx"], "lo": 100 * (e["dy/dx"] - 1.96 * e["Std. Err."]),
                        "hi": 100 * (e["dy/dx"] + 1.96 * e["Std. Err."]), "p": e["Pr(>|z|)"],
                        "sd": scale * x.value.std(), "games": len(used)}
        rows.append(row)
    return pd.DataFrame(rows, columns=["area", "habit", "mine", "points", "lo", "hi", "p", "sd", "games"])


PERCENT_BANDS = [0, 30, 60, 90, 120, 1000]
BAND_NAMES = ["0-29%", "30-59%", "60-89%", "90-119%", "120%+"]


def throw_table(data: str, games: pd.DataFrame) -> pd.DataFrame:
    """Per throw and percent band: times used, average damage and kill rate of the punish from
    that grab onward (so a chain grab's damage also counts for the throw that set it up)."""
    t = pd.read_csv(f"{data}/throws.csv")
    t = t[t.game_id.isin(games.game_id) & (t.throw != "No throw")]
    band = pd.cut(t.percent, PERCENT_BANDS, labels=BAND_NAMES, right=False)
    return t.groupby(["throw", band], observed=False).agg(
        n=("damage", "size"), damage=("damage", "mean"), kills=("killed", "mean"))


def option_table(data: str, games: pd.DataFrame) -> pd.DataFrame:
    o = pd.read_csv(f"{data}/options.csv")
    t = o[o.game_id.isin(games.game_id)].groupby(["kind", "option"]).n.sum().to_frame("n")
    t["share"] = t.n / t.groupby(level=0).n.transform("sum")
    return t.sort_values(["kind", "n"], ascending=[True, False])


def knockdown_table(data: str, games: pd.DataFrame) -> pd.DataFrame:
    """After each knockdown: what the player on the ground did, and how often it was converted."""
    k = pd.read_csv(f"{data}/knockdowns.csv")
    k = k[k.game_id.isin(games.game_id)]
    k = pd.concat([k.assign(response="Any"), k])
    t = k.groupby(["attacker", "response"]).agg(n=("converted", "size"), converted=("converted", "mean"),
                                                killed=("killed", "sum"), hit=("converted", "sum"))
    t["damage"] = k[k.converted].groupby(["attacker", "response"]).damage.mean()
    t["kills"] = t.killed / t.hit
    return t


def repeat_table(d: pd.DataFrame, options: pd.DataFrame) -> pd.DataFrame:
    """How often I pick the same option twice in a row, next to what my mix alone would give."""
    rows = {}
    for kind in ("Ledge", "Getup", "Tech"):
        n = options.loc[kind].n.drop("Missed", errors="ignore")
        k = kind.lower()
        rows[kind] = {"repeated": d[f"{k}_repeats"].sum() / d[f"{k}_chances"].sum(),
                      "expected from my mix": ((n / n.sum()) ** 2).sum(), "chances": d[f"{k}_chances"].sum()}
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="replay folder; leave out to use the saved files")
    ap.add_argument("--data", default="data_2025_2026")
    add_filters(ap)
    args = ap.parse_args()
    out = Path(args.data)
    if args.folder:
        for name, df in zip(("habits", "throws", "options", "knockdowns"), parse(args.folder, args.data)):
            df.to_csv(out / f"{name}.csv", index=False)
    if not (out / "habits.csv").exists():
        sys.exit("No habits.csv yet: run python habits.py with your replay folder first.")
    d = load_habits(args.data, apply_filters(load(args.data), args))
    if d.empty:
        sys.exit("No games match those filters.")
    print(f"{len(d):,} games, {d.won.mean():.1%} won (idle games left out)\n")

    t = habit_links(d)
    show = lambda c, f: t[c].map(lambda v: "-" if pd.isna(v) else f.format(v))
    print("HABITS: my rate, and win-rate points per 1 standard deviation (SD) more")
    print(pd.DataFrame({"area": t.area, "habit": t.habit, "mine": t.mine, "points": show("points", "{:+.1f}"),
                        "95% range": show("lo", "{:+.1f}") + " to " + show("hi", "{:+.1f}"),
                        "p": show("p", "{:.4f}"), "1 SD": show("sd", "{:.1f}"),
                        "games": show("games", "{:.0f}")}).to_string(index=False))
    print("* close to the scoreboard. Each habit is tested on its own; links are not proof of cause.\n")

    th = throw_table(args.data, d)
    print("THROWS: average damage / kill rate (times used), by their percent when grabbed")
    print((th.damage.map("{:.0f}".format) + " / " + th.kills.map("{:.0%}".format) + " ("
           + th.n.map("{:,}".format) + ")").where(th.n > 0, "-").unstack().rename_axis(None).to_string(), "\n")

    o = option_table(args.data, d)
    print("OPTIONS I CHOOSE")
    for kind, g in o.groupby(level=0):
        print(f"  {kind}: " + ", ".join(f"{k} {r.share:.0%}" for k, r in g.droplevel(0).iterrows()))
    k = knockdown_table(args.data, d)
    print(f"\nKNOCKDOWNS: converted = hit or grabbed again within {KNOCKDOWN_WINDOW} frames")
    names = {"Any": "Any", "Missed": "Missed tech", "In place": "Tech in place",
             "Roll forward": "Tech roll forward", "Roll back": "Tech roll back"}
    rows = {names[x]: {"by me": f"{k.converted['me', x]:.0%} of {k.n['me', x]:,}",
                       "damage each": f"{k.damage['me', x]:.0f}", "led to a kill": f"{k.kills['me', x]:.0%}",
                       "by opponents": f"{k.converted['opponent', x]:.0%} of {k.n['opponent', x]:,}"}
            for x in names if ("me", x) in k.index and ("opponent", x) in k.index}
    print(pd.DataFrame(rows).T.to_string())
    print("\nSAME OPTION TWICE IN A ROW")
    for kind, r in repeat_table(d, o).iterrows():
        print(f"  {kind}: {r.iloc[0]:.0%} (my mix alone would give {r.iloc[1]:.0%}; {r.chances:,.0f} chances)")


if __name__ == "__main__":
    main()
