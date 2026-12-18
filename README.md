# afl-fantasy

Matt's AFL fantasy data and projections, the AFL counterpart to Rugby Per Minute. Personal use for now.
Games played: Classic (fantasy.afl.com.au), WAFL (draft league), Shiva (keeperfantasy.com). All three use the standard AFL Fantasy scoring.

## Rebuild

```
python3 scripts/build.py   # data/raw + data/sources + data/reference -> data/clean
python3 scripts/dfs.py     # DFS Australia pre-season sheets -> dfs_preseason, dfs_other_leagues
python3 scripts/drafts.py   # draft history 2005-2026 -> drafts
python3 scripts/check.py   # integrity checks
python3 scripts/check_identities.py   # player identity sense checks -> reports/identity_checks.csv
python3 scripts/check_junior_data.py  # state-league / U18 data coverage for the 2027 young-player pool -> reports/junior_data_2027.csv
python3 models/project_2027.py        # 2027 projections -> models/output/projections_2027.csv
python3 models/classic_mock_2027.py   # mock Classic starting team from the projections + prices -> models/output/classic_mock_2027.csv
python3 models/classic_board_2027.py  # Classic price v projection board -> models/output/classic_board_2027.html + .csv (run classic_mock_2027.py first for the M flags)
python3 models/draft_board_2027.py    # WAFL + Shiva draft boards -> models/output/{wafl,shiva}_draft_2027.html (open in a browser) + .csv
```

`classic_board_2027.py` (template `views/classic_board.html`) sets each player's price against our projection: implied average (price / magic number), $ per point, % and $ gap, breakeven (pre-season = implied; in season 3 x price / magic number − last 2 scores, via `LAST2`), points above BE and the price change if he scores our projection (magic number x margin / 12). It shares the projection columns with the draft boards (`draft_board_2027.player_table`). On the page, a watchlist keeps players Matt might trade in during the season (no cap or squad tally).

`draft_board_2027.py` turns the projections into the WAFL (10 teams) and Shiva (12 teams) draft boards (page template `views/draft_board.html`; league settings in `LEAGUES` at the top). Shiva adds Loop: games on a Wed / Thu / Fri, before the Saturday lockout (R1-16 until the rest of the fixture is dated). League-specific positions go in `data/reference/positions_<league>_2027.csv` (`displayName,position`) and override the AFL Fantasy ones. It applies `data/reference/preseason_adjustments_2027.csv` (avg % and games missed, from Matt's preseason adjustments sheet), adds age at the first 2027 game, bye round, ceiling / floor (90th / 10th percentile game), chance of 100+ / 120+ in a game (normal around the projected average; spread from his 2024-26 games plus projection error, calibrated on 2026), 2026 TOG%, 2025 CBA% and VBD (points above replacement over expected games; replacement = next player after every team in the league fills 5 DEF / 6 MID / 1 RUC / 5 FWD + 1 FLX). A second VBD (the page's "VBD injury depth" switch) fills each line with starters / 0.85, since players play about 85% of games. Best 23 comes from `data/reference/best23_2027.csv` when it exists (`displayName,best23`). On the page, picks are saved in that browser; Export / Import copies the draft state as text.

`classic_mock_2027.py` picks the 30 that maximise projected on-field points under the $18.4m cap with Matt's Classic rules at the top of the file: on-field shape per line (DEF 4 guns / 1 value / 1 rookie; MID 5 / 1 / 2; RUC 2 guns; FWD 1-2 value, 1-2 rookies, guns for the rest, a forward counting as a gun from $850k), must-haves forced in (Tom Green, Nic Martin, Dougie Cochrane), premiums by projected average with injury-prone ones (under 17 expected games) left out, rookies by job security (expected games x projected average), captain counted twice, at most 3 per club. 2027 has no early byes (Opening Round scrapped), so the bye rule is off; mid-season byes (R11-R15) are left to trades.

Never edit `data/clean` by hand; fix the inputs or the build and rerun.

## Layout

| Folder | What's in it |
|---|---|
| `data/raw/` | Matt's master exports as of end of 2026, untouched |
| `data/sources/` | Outside data: `wikipedia/` draft history 2005–25; `afl_drafts_2026.txt` 2026 mid-season, national and rookie drafts (same format); `dfs/` DFS Australia AFL Fantasy spreadsheets 2023–26; AFL Tables via the [AFL-Data-Analysis](https://github.com/akareen/AFL-Data-Analysis) scrape, AFL Tables 2026 Opening Round pages, `afltables_scores_2023_2026.csv` AFL Tables season pages 2023–26 (scores, attendance, and kick-off date/time/venue where Matt's export had placeholders), Zero Hanger 2027 fixture); `afl_fantasy_positions_2027.xlsx` official AFL Fantasy 2027 positions (from Matt, 28 Nov 2026); `footywire_dob_2027.csv` dates of birth for 76 players new to the 2027 lists (FootyWire club lists, 11 Dec 2026; the rest are in `data/reference/dob_2027_manual.csv`); `afl_fantasy_prices_2027.txt` AFL Fantasy Classic 2027 prices and positions for all 788 players (AFL.com.au, 7 Dec 2026, one block per club); `podcasts/` tidied transcripts of fantasy podcasts used for the preseason adjustments (`source` column), e.g. The Traders, 17 Dec 2026 |
| `data/reference/` | Hand-maintained lookups: `venues.csv` (canonical venue names, sponsor aliases, timezones), `list_changes_2027.csv`, `list_additions_2027.csv` (category B rookies, SSP / rookie signings and other additions; `newPlayer` = True forces a new player when an old one shares the name), `fantasy_name_links_2027.csv` (AFL Fantasy spelling → database name; Matt keeps the database spelling), `preseason_adjustments_2027.csv` (role / injury adjustments: avg %, games missed, reason; `nameConfirmed` False = name still to confirm; this CSV is the master, copied from Matt's Dec 2026 sheet), `dob_2027_manual.csv` (dates of birth Matt looked up for players FootyWire doesn't have), `draft_links.csv` (hand-checked draft pick → playerId corrections; blank = not an AFL player), `drop_rows.csv` (hand-checked bad stat rows removed by the build) |
| `data/clean/` | The tables to use |

## Clean tables

- **games** — every regular-season game 2005–2027. `gameId` = `YYYYRrrgg`. `startTime` is venue-local. 2027 rounds 17–24 have no date/time yet (TBC when read). No finals. Scores for every game 2005–2026; attendance from 2007 (2005–06 only for the AFL Tables back-filled games).
- **stats** — one row per player per game, regular season, 2005–2026. Full league for every season. `subs` is On/Off (2011–15 and 2021–25). In 2023–25 Matt also marked "Off" for players who left injured and didn't return (about 70 a season), so treat Off as "didn't finish". 2020 is scaled up from 16-minute quarters.
- **validGames** — stats filtered by: no sub on/off, `pctPlayed >= VALID_MIN_TOG` (25, set in `build.py`). All players, including retired. To become per game version (Classic / WAFL / Shiva) once 2027 rules are set.
- **validGames_legacy** — Matt's original validGames for comparison (mostly current players, mixed historical rules).
- **players** — every player in stats plus undebuted squad players (blank `playerId`). Matt's columns kept; adds `firstSeason`, `lastSeason`, `team2027`, `status2027`, `active2027`, `position2027` (official AFL Fantasy 2027 position, e.g. `DEF/MID`; RUCK written RUC as in DFS), `price2027` (Classic starting price, $) and `pricedAt2027` (the average the price is set at). Prices are for Classic only (salary cap $18.4m); WAFL and Shiva are drafts and ignore them. The Nov 2026 draftees and category B rookies are on the 2027 lists (`status2027` e.g. `national draft pick 7`); re-drafted players keep their ID. Every player in AFL Fantasy 2027 (788 priced, 7 Dec 2026) is on a 2027 list; the price list's positions must agree with the 28 Nov positions sheet; the build stops on any new name mismatch so it can be confirmed first. Listed but not in the game: Finnbarr Roarty, Oliver Purcell (category B).
- **player_id_aliases** — old IDs that now point to another ID.
- **dfs_preseason** — DFS Australia AFL Fantasy pre-season sheets 2023–2026: one row per player per season with starting price, ownership, position, Champion Data ID, and the previous AFL season (games incl. finals, average, regular-season average, CBA%, PPM). DFS excludes games under 50% TOG. Matched to playerId for every player with AFL games (regular-season averages agree with stats 99.96%).
- **drafts** — every national, rookie, pre-season, mid-season and mini-draft pick 2005–2026 (Wikipedia; 2026 from SEN / Zero Hanger / AFL.com.au, AFL.com.au spellings), with club, pick, league drafted from (junior / state league / re-listed AFL), `firstSeason`, `ageAtDraft` (players who debuted), `playerId` where the player has played AFL, and `isFirstDraft` (false for re-listings and later re-drafts). A few 2008 rookie picks were unreadable on Wikipedia and are missing.
- **dfs_other_leagues** — previous-season averages in VFL, WAFL, SANFL, SANFL Reserves/U18s and NAB/Coates Talent League (2022–2025), one row per player per league per year.

## Conventions

- Fantasy score = 3×kicks + 2×handballs + 3×marks + 4×tackles + frees for − 3×frees against + hit-outs + 6×goals + behinds. Holds on every row.
- New player IDs follow Matt's format: debut `YYYY RR GG PP` (year, round, game, nth debutant in that game). Older IDs from a previous source are kept as-is.
- Venue names follow Matt's historic (AFL Tables) names, e.g. Docklands not Marvel Stadium. New sponsor names go in `data/reference/venues.csv` as aliases.
- Team names: Brisbane (not Brisbane Lions), Greater Western Sydney, Western Bulldogs.

## Data fixes made on import (Nov 2026)

- 2005–2011 back-filled for the whole league from AFL Tables (≈52k rows, 564 new player IDs). Overlap with Matt's rows agreed on 2,166 of 2,172 scores.
- 39 phantom Michael Hibberd rows (2009–11, copies of Michael Hurley's games) dropped.
- 2011 sub flags taken from AFL Tables markers (agree with every real flag Matt had).
- 2026 Opening Round (5 games) added from AFL Tables; matches Matt's validGames on 226/228 rows (McCartin, McInerney differ by 2).
- IDs merged: Angus Litherland→Dewar, Fergus Greene, Sam Skinner (two IDs each); Malakai Champion 11-digit typo; Bodie Ryan is 2026090101.
- Rows reassigned: Tom Lynch (Richmond) 2022 games were under the other Tom Lynch; Aaron Black (West Coast, 2022) is a different player from Aaron Black (North/Geelong), new ID 2022020704.
- 2025–26 dates in games were ISO; now all dates are ISO `YYYY-MM-DD`.

- Nov 2026 (positions import): Will Graham (Gold Coast) had been marked delisted in place of Caleb Graham; list-change matching now checks first name before active status. Added 16 players found on the AFL Fantasy 2027 list but missing from the 2027 lists (Essendon's Banfield / Sellers / Kreuger, Cunningham to Adelaide, Mirkov and Bell to GWS, Bedendo to Fremantle, Keeler to Port, Liam Jones (ex-Bulldogs) to Gold Coast, plus 7 new players with no AFL games).
- AFL Fantasy's 2027 sheet looks wrong for two players' 2026 lines: Nick Madden (GWS) shows 0 games (we have 9), and Sydney's Maximus King carries St Kilda Max King's 2026 average. Only the positions are used.

- Dec 2026 (scores import): 2023–2026 team scores and attendance from AFL Tables (2023–24 scores agree with the AFL-Data-Analysis scrape on all 414 games; every team score agrees with its players' goals and behinds plus 0–9 rushed behinds). Matt's export had placeholder dates and 00:00 kick-offs for 2025 R24 and 2026 R16–R24 (89 games); those now have the real date and venue-local time.
- Dec 2026 (scores import, cont.): 2025 R02 stats for Fremantle v Sydney and North Melbourne v Melbourne were filed under each other's gameId; swapped to match games. `opposition` and `homeaway` in stats are now always taken from games. Michael Hibberd's six remaining 2011 rows (R6, R12–R16) copied Michael Hurley's line in the same game; replaced with his real AFL Tables rows. Team scores now agree with the players' goals and behinds for every game 2005–2026. 2005–06 attendance left blank (not needed for fantasy).
- Dec 2026 (prices import): 3 players new to the AFL Fantasy list added as category B rookies: Kobe Williams (Adelaide), Joshua Edwards (Brisbane), Evan Boyle (Richmond). The game writes St Kilda's Gustavo Teixeira as Gus; the database keeps Gustavo (Matt 7 Dec 2026).

## Still to do

- Supplemental (SSP) and further category B signings to March. Re-run the AFL Fantasy positions and prices when the game updates its list (new players come in at $230k). How 8 of the Nov 2026 additions joined their club isn't checked yet (marked `listed`). Swap in Wikipedia's 2026 draft tables once filled (league for the two father-son picks is a guess).
- 2026 state-league / Talent League averages for draftees: come with DFS Australia's 2027 pre-season sheet. When adding it, join undebuted players by name/CD ID too (young_players.py joins on playerId only).
- 2027 rounds 17–24 dates/times once confirmed.
- Per-game-version valid rules (Classic / WAFL / Shiva).
- A consistent injury / didn't-finish flag for projections, separate from subs.
- Weekly 2027 updates from DFS Australia downloads (adds centre bounce attendances and kick-ins), cross-checked against AFL Tables.
