# Melee Performance Analytics: what actually moves my win rate?

An end-to-end analysis of my own Super Smash Bros. Melee netplay games, built from Slippi
replay files (`.slp`). The question: **which parts of my play (matchup, stage, session
length, technical execution, defensive habits) are linked to winning, and which are just
the scoreboard?**

## Results

From 9,328 replays (January 2025 to December 2026), **6,420 valid 1v1 games** against 1,273
opponents survived cleaning. The results below cover only the games where I played Marth:
**4,283 games** against 880 opponents. I won 79.4% of them: 90.3% in unranked and 56.2% in direct
matches.

![Odds ratios for seven habits](figures/habits.png)

- **Grab success, input speed and wavedashing have the strongest links to winning.** One
  standard deviation more goes with 2.21x, 1.67x and 1.32x the odds of winning, after controlling
  for the opponent's character, stage and match mode.
- **More spot dodges go with losing** (0.89x).
- **L-cancelling, rolls and missed techs show no clear link**: their intervals include 1.
- **Little sign of session fatigue:** in unranked I won 91.5% of first games in a session and
  88.7% from the tenth game on. In direct, the first game stands out (78.8% of 66 games), but my
  win rate then stays level at 54-56%.
- **The first stock matters:** I won 89% of games when I took it and 58% when I lost it.

These are associations, not proof of cause (see [Limits](#limits)). The model uses the 3,903 games
where every habit could be measured.

![Marth win rate by matchup, unranked vs. direct](figures/matchups.png)

```
.slp replays ──► slp.py (parser) ──► build_dataset.py ──► CSVs ──► PostgreSQL ──► analysis.sql
                                         │  cleaning +                         └─► model.py
                                         │  validation log                         (logistic regression)
                                         ▼
                                   data/*.csv  ──► charts.py (README charts)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Parse every replay under a folder (subfolders included)
python build_dataset.py "/path/to/Slippi" --out data          # auto-detects your connect code
python build_dataset.py "/path/to/Slippi" --me "ABCD#123"           # or set it explicitly
python build_dataset.py "/path/to/Slippi" --me "ABCD#123" "EFGH#456"  # several codes, all counted as me

# 2. Load into PostgreSQL and run the analysis
createdb melee
psql -d melee -f sql/schema.sql
psql -d melee -v min_games=10 -f sql/analysis.sql

# 3. Model habits vs. winning (needs 60+ games with 15+ wins and 15+ losses)
python model.py --data data
python model.py --data data --mode direct --matchup Fox

# 4. Win rate by matchup, unranked vs. direct
python matchups.py --data data
python matchups.py --data data --openings                   # openings per kill, mine vs. theirs
python matchups.py --data data --opponents                  # direct opponents and their IDs
python matchups.py --data data --opponent opp_xxxxxxxx      # one person (ID or connect code)

# Optional: unranked win rate by opponent's latest Slippi rank
python ranks.py "/path/to/Slippi" --data data_2025_2026     # looks ranks up online, 1 per second
python matchups.py --data data_2025_2026 --ranks
python matchups.py --data data_2025_2026 --rank Diamond Master

# Optional: how often each move and grab lands (same filters as matchups.py)
python moves.py "/path/to/Slippi" --data data_2025_2026     # reads every replay once
python moves.py --data data_2025_2026 --mode direct
python moves.py --data data_2025_2026 --wins                # how each move is linked to winning
python moves.py --data data_2025_2026 --side-b              # Dancing Blade split by hit and direction

# Optional: more habits (movement, positioning, defense, punishes, edgeguarding, reactions)
python habits.py "/path/to/Slippi" --data data_2025_2026    # reads every replay once
python habits.py --data data_2025_2026 --matchup Fox --rank Grandmaster

# 5. Redraw the README charts
python charts.py --data data
```

`model.py` and `matchups.py` share the filters `--mode`, `--opponent`, `--matchup` (their
character) and `--rank` (their latest rank, not their rank when we played). Only games where I play Marth are used: change `MY_CHARACTERS` in `model.py`, and the
matching line in `sql/schema.sql`, to alter that.

Slippi Launcher usually saves replays in `Documents/Slippi/`, in monthly subfolders.

## Data model

| Table | Grain | Key columns |
|---|---|---|
| `games` | one replay | stage, duration, match mode (ranked/unranked/direct), end method, quit-outs, `is_valid`, `invalid_reason` |
| `player_games` | player × game | character, result, neutral/punish stats, L-cancels, tech skill and defensive options |
| `stocks` | one stock lost | percent at death, stock duration, kill move, self-destruct vs. opponent kill |
| `validation_log` | rule × game | every cleaning rule that excluded or flagged a replay |
| `my_games` (view) | one valid game, my perspective | my stats plus the opponent's, ready for analysis |

Opponents' connect codes are replaced with hashed IDs (`opp_xxxxxxxx`), consistent across games so repeat opponents can still be grouped.

## Cleaning rules

| Rule | Why it matters |
|---|---|
| **Rollback frames removed** | Netplay re-sends frames during rollback. Only the last (final) copy of each frame is kept, or damage and inputs get double-counted. |
| **Ice Climbers' Nana dropped** | Nana writes her own "follower" frames; stats use Popo only. |
| **Not a 1v1 between two humans** → excluded | Doubles, CPU games, and empty ports. |
| **None of my codes in the game** → excluded | Other people's games, or offline replays with no connect codes. |
| **Both players use my codes** → excluded | There is no opponent to compare against. |
| **Non-tournament stage** → excluded | Only the six standard tournament stages are kept. |
| **Under 30 seconds** → excluded | Handwarmers and instant quits. |
| **No game-end event** → excluded | Crashes, disconnects, or a replay still being written. |
| **Duplicate** → excluded | Identical file bytes, or the same match + game number saved twice. |
| **Quit-out (LRAS)** → kept, flagged | The player who quits loses. `quitter_stock_lead` records whether they quit while behind or ahead, so ambiguous quits can be filtered out. |
| **Parse error** → excluded, logged | A corrupt file is logged and skipped; the run continues. |

## Stat definitions

These follow Slippi's own concepts but are my own implementation, so they won't match
Slippi Launcher to the decimal. Spot-check a few games against the Launcher's stats page.

- **Opening / conversion:** starts when a player takes damage and no punish is already
  running on them. It ends after they spend 45 frames outside hitstun, tumble, knockdown,
  grabbed, or thrown states without being hit again, or when they lose a stock.
- **Opening type:** *neutral win* (neither player was being punished), *counter hit* (the
  attacker was being punished and reversed it), *trade* (both took damage on the same frame).
- **Neutral win ratio:** my neutral wins ÷ (mine + opponent's).
- **Kill:** an opponent stock lost within 4 seconds of my last hit. Otherwise it counts as a
  self-destruct.
- **Kill move:** the attacker's last landed move at the final hit before the death.
- **L-cancel rate:** successful ÷ attempted, using the game's own L-cancel flag.
- **Button presses / min:** new presses of A, B, X, Y, Z, L, R (D-pad and Start excluded).
  This is narrower than Slippi's "inputs per minute", which also counts stick movements.
- **Wavedash:** jumpsquat → airdodge within 8 frames → special landing within 10 frames.
  Airdodge → special landing without a jumpsquat counts as a **waveland**.
- **Missed tech:** entering a knockdown-bounce state instead of a tech.
- **Self-damage caveat:** damage is detected from percent increases, so a character hurting
  themselves (e.g. Link's bombs) is credited to the opponent. This is negligible for most
  matchups.

## Analysis (sql/analysis.sql)

1. Data quality summary: what survived cleaning and why
2. Win rate by matchup with **95% Wilson confidence intervals**
3. Matchup × stage win rates
4. **Session fatigue:** win rate by game number within a session (window functions: `LAG`, running `SUM`, `ROW_NUMBER`)
5. Win rate after taking vs. losing the first stock
6. Controllable habits in wins vs. losses, within each matchup
7. L-cancel rate split into thirds (`NTILE`) within each matchup → win rate
8. How I die: kill moves against me and average percent
9. How I kill: my kill moves and average percent
10. Record against repeat opponents

`min_games` hides groups too small to trust. Win rates always come with a game count
and a confidence interval.

## Method notes

- **Causes vs. scoreboard:** neutral win ratio, damage per opening, and openings per kill
  describe *how* a game was won; they nearly define winning. `model.py` leaves them out and
  tests only habits I can change (L-cancelling, rolls, spot dodges, tech choices, grab
  success, wavedash frequency, input speed), with the opponent's character, stage and match
  mode as controls (plus mine, if more than one is included). Categories with under 30 games are grouped as "Other".
- **Confounding:** a strong opponent can make my execution worse *and* beat me, so a habit
  can look harmful when it's really a sign of a hard opponent. Comparing within a matchup,
  and against repeat opponents, reduces (but doesn't remove) this.
- **Independence:** games against the same person aren't independent, so the model's standard
  errors are clustered by opponent (plain robust errors when filtered to one person). The simple win-rate intervals don't adjust for this.

## Limits

- The habit model is observational. Opponent skill isn't measured, so faster inputs or better
  grabs may partly reflect weaker opponents.
- "Grab success" and "button presses" can also be affected by how a game is going.
- Quit-outs count as a loss for whoever quit. Leaving them out doesn't change which habits stand out.
- Replays with no connect codes (such as offline sets) are excluded, because the parser can't
  tell which player is me.

## Data and privacy

The full dataset isn't in this repo: file names can include other players' tags, and a hashed
connect code can be matched back to a known code. `data/` holds a 5-game sample with replaced
IDs, file names and dates, enough to try the schema and queries but too small to model.

## Status

Done: parser, cleaning, full 9,328-replay run, habit model and charts. The SQL queries are
written for PostgreSQL but haven't been run on the full dataset yet. Next: that run, then an
interactive dashboard.
