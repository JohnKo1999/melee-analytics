-- Melee replay analytics: PostgreSQL schema + load
-- Run from the project root:  psql -d melee -f sql/schema.sql

DROP VIEW  IF EXISTS my_games;
DROP TABLE IF EXISTS stocks, player_games, validation_log, games;

CREATE TABLE games (
    game_id            text PRIMARY KEY,         -- first 12 hex chars of the file's SHA-1
    file_name          text NOT NULL,
    start_at           timestamptz,
    stage              text,
    duration_s         numeric(6,1),
    match_mode         text,                     -- ranked / unranked / direct
    game_number        int,                      -- game within the Slippi match (set)
    replay_version     text,
    rollback_frames    int,                      -- duplicate netplay frames removed
    end_method         text,                     -- game / time / no_contest
    ended_by_quit      boolean,
    quitter            text,                     -- 'me' / 'opp' when someone pressed LRAS
    quitter_stock_lead int,                      -- quitter's stocks minus opponent's at the quit
    is_valid           boolean NOT NULL,
    invalid_reason     text
);

CREATE TABLE player_games (
    game_id                text REFERENCES games,
    is_me                  boolean NOT NULL,
    player_id              text NOT NULL,        -- 'me' or anonymised opp_xxxxxxxx
    opponent_id            text NOT NULL,
    character              text,
    opp_character          text,
    won                    boolean,
    stocks_remaining       int,
    stocks_taken           int,
    kills                  int,                  -- opponent deaths within 4 s of my hit
    opp_self_destructs     int,
    took_first_stock       boolean,
    damage_dealt           numeric(7,1),
    openings               int,                  -- conversions started
    neutral_wins           int,
    counter_hits           int,
    trades                 int,
    neutral_win_ratio      numeric(4,3),
    damage_per_opening     numeric(6,1),
    openings_per_kill      numeric(6,2),
    l_cancel_success       int,
    l_cancel_fail          int,
    l_cancel_rate          numeric(4,3),
    button_presses_per_min numeric(6,1),
    wavedashes             int,
    wavelands              int,
    airdodges              int,
    rolls                  int,
    spotdodges             int,
    ledge_grabs            int,
    techs_in_place         int,
    tech_rolls             int,
    wall_techs             int,
    missed_techs           int,
    grab_attempts          int,
    grabs_landed           int,
    PRIMARY KEY (game_id, player_id)
);

CREATE TABLE stocks (
    game_id           text REFERENCES games,
    victim_is_me      boolean,
    stock_number      int,                       -- stock that was lost (4 = first stock)
    death_frame       int,
    percent_at_death  numeric(6,1),
    stock_duration_s  numeric(6,1),
    killed_by         text,                      -- opponent / self_destruct
    kill_move         text,
    PRIMARY KEY (game_id, death_frame, victim_is_me)
);

CREATE TABLE validation_log (
    game_id   text,
    file_name text,
    rule      text,
    detail    text
);

\copy games          FROM 'data/games.csv'          WITH (FORMAT csv, HEADER true)
\copy player_games   FROM 'data/player_games.csv'   WITH (FORMAT csv, HEADER true)
\copy stocks         FROM 'data/stocks.csv'         WITH (FORMAT csv, HEADER true)
\copy validation_log FROM 'data/validation_log.csv' WITH (FORMAT csv, HEADER true)

-- One row per valid game from my point of view, with the opponent's stats alongside.
CREATE VIEW my_games AS
SELECT g.game_id, g.start_at, g.stage, g.duration_s, g.match_mode, g.ended_by_quit, g.quitter,
       me.character        AS my_char,
       me.opp_character    AS opp_char,
       me.opponent_id,
       me.won,
       me.stocks_remaining,
       me.took_first_stock,
       me.openings, me.neutral_wins, me.counter_hits, me.trades,
       me.neutral_win_ratio, me.damage_per_opening, me.openings_per_kill,
       me.l_cancel_rate, me.button_presses_per_min,
       me.wavedashes, me.rolls, me.spotdodges, me.ledge_grabs,
       me.techs_in_place, me.tech_rolls, me.missed_techs,
       me.grab_attempts, me.grabs_landed,
       op.damage_per_opening AS opp_damage_per_opening,
       op.openings_per_kill  AS opp_openings_per_kill,
       op.l_cancel_rate      AS opp_l_cancel_rate
FROM games g
JOIN player_games me ON me.game_id = g.game_id AND me.is_me
JOIN player_games op ON op.game_id = g.game_id AND NOT op.is_me
WHERE g.is_valid AND me.won IS NOT NULL
  AND me.character = 'Marth';           -- same rule as MY_CHARACTERS in model.py

SELECT 'games' AS tbl, COUNT(*) FROM games
UNION ALL SELECT 'player_games', COUNT(*) FROM player_games
UNION ALL SELECT 'stocks', COUNT(*) FROM stocks
UNION ALL SELECT 'my_games (valid)', COUNT(*) FROM my_games;
