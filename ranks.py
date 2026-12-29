"""
Look up the latest Slippi rank of my unranked opponents, for matchups.py --ranks.

    python ranks.py "/path/to/Slippi replays" [--data data_2025_2026] [--limit 5]

Connect codes are read from the replays and sent to Slippi's servers, one request per second.
Only anonymous opp_ IDs are saved, in the data folder: ranks_raw.jsonl (every season, so an
interrupted run picks up where it stopped) and ranks.csv (the latest rank). Delete
ranks_raw.jsonl to refresh. This uses an undocumented Slippi API that may change.

Latest rank = the most recent season with PLACEMENT_SETS+ ranked sets. No such season means
"Unranked"; a connect code Slippi no longer recognises means "Unknown".
"""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from build_dataset import anon
from model import load
from slp import read_slp

URL = "https://internal.slippi.gg/graphql"
FIELDS = "ratingOrdinal ratingUpdateCount dailyGlobalPlacement dailyRegionalPlacement season { id startedAt }"
QUERY = ("query Rank($cc: String) { getUser(connectCode: $cc) { rankedNetplayProfile { %s } "
         "rankedNetplayProfileHistory { %s } } }" % (FIELDS, FIELDS))
PLACEMENT_SETS = 5      # Slippi shows no rank until this many sets; the rating is a placeholder
SECONDS_PER_REQUEST = 1.05
# lowest rating of each tier (cutoffs from the slpRank app)
TIERS = [(2192, "Master"), (2004, "Diamond"), (1752, "Platinum"), (1436, "Gold"),
         (1055, "Silver"), (float("-inf"), "Bronze")]


def codes_in(path: str) -> list[str]:
    try:
        return [p["connect_code"] for p in read_slp(path, skip_frames=True).players if p["connect_code"]]
    except Exception:
        return []


def find_codes(folder: str, data: str) -> dict[str, str]:
    """opponent_id -> connect code, read from each unranked opponent's newest replay."""
    g = pd.read_csv(f"{data}/games.csv")[["game_id", "file_name", "start_at"]]
    d = load(data).merge(g, on="game_id")
    newest = d[d.match_mode == "unranked"].sort_values("start_at").groupby("opponent_id").file_name.last()
    where = {p.name: str(p) for p in Path(folder).rglob("*.slp")}
    paths = [where.get(n, "") for n in newest]
    with ProcessPoolExecutor(4) as pool:
        found = pool.map(codes_in, paths, chunksize=20)
        out = {opp: c for opp, cs in zip(newest.index, found) for c in cs if anon(c) == opp}
    print(f"Found connect codes for {len(out)} of {len(newest)} unranked opponents", flush=True)
    return out


def fetch(code: str) -> list[dict] | None:
    """Every ranked season for a code, or None if Slippi doesn't know it."""
    body = json.dumps({"query": QUERY, "variables": {"cc": code}}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "melee-stats-script/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        reply = json.load(r)
    if reply.get("errors"):
        raise RuntimeError(reply["errors"][0].get("message"))
    user = reply["data"]["getUser"]
    if user is None:
        return None
    return [s for s in [user["rankedNetplayProfile"], *(user["rankedNetplayProfileHistory"] or [])] if s]


def latest_rank(seasons: list[dict] | None) -> dict:
    if seasons is None:
        return {"opp_rank": "Unknown"}
    done = [s for s in seasons if (s["ratingUpdateCount"] or 0) >= PLACEMENT_SETS and s["season"]]
    if not done:
        return {"opp_rank": "Unranked"}
    s = max(done, key=lambda s: s["season"]["startedAt"])
    rating = s["ratingOrdinal"]
    rank = next(name for low, name in TIERS if rating >= low)
    if rank == "Master" and ((s["dailyGlobalPlacement"] or 9999) <= 300
                             or (s["dailyRegionalPlacement"] or 9999) <= 100):
        rank = "Grandmaster"
    return {"opp_rank": rank, "opp_rating": round(rating, 1), "rank_season": s["season"]["id"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the original .slp replays")
    ap.add_argument("--data", default="data_2025_2026")
    ap.add_argument("--limit", type=int, help="look up at most this many new opponents")
    args = ap.parse_args()

    raw = Path(args.data) / "ranks_raw.jsonl"
    done = {}
    if raw.exists():
        done = {r["opponent_id"]: r["seasons"] for r in map(json.loads, raw.open(encoding="utf-8"))}
    todo = [(o, c) for o, c in find_codes(args.folder, args.data).items() if o not in done][:args.limit]
    print(f"{len(done)} already saved, looking up {len(todo)}", flush=True)

    failed = 0
    with raw.open("a", encoding="utf-8") as f:
        for i, (opp, code) in enumerate(todo, 1):
            start = time.time()
            try:
                done[opp] = fetch(code)
                f.write(json.dumps({"opponent_id": opp, "seasons": done[opp]}) + "\n")
                f.flush()
                failed = 0
            except Exception as e:      # not saved, so the next run retries it
                failed += 1
                print(f"{opp}: {e!r}"[:200], flush=True)
                if failed == 3 or getattr(e, "code", None) in (401, 403, 429):
                    print("Stopping: Slippi is refusing or failing requests. Run again later.")
                    break
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)
            time.sleep(max(0, SECONDS_PER_REQUEST - (time.time() - start)))

    if not done:
        sys.exit("No ranks found.")
    t = pd.DataFrame([{"opponent_id": o, **latest_rank(s)} for o, s in done.items()],
                     columns=["opponent_id", "opp_rank", "opp_rating", "rank_season"])
    t.to_csv(Path(args.data) / "ranks.csv", index=False)
    print(t.opp_rank.value_counts().to_string())


if __name__ == "__main__":
    main()
