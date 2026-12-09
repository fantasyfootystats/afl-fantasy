"""Integrity checks on data/clean. Run after build:  python3 scripts/check.py"""
from pathlib import Path

import pandas as pd

C = Path(__file__).resolve().parents[1] / "data/clean"
g = pd.read_csv(C / "games.csv")
s = pd.read_csv(C / "stats.csv", low_memory=False)
p = pd.read_csv(C / "players.csv", low_memory=False)
v = pd.read_csv(C / "validGames.csv")

# team score minus the players' goals and behinds = rushed behinds (0-12), per team-game
_pts = s.assign(pts=s.goals.fillna(0) * 6 + s.behinds.fillna(0)).groupby(["gameId", "team"]).pts.sum()
_tg = pd.concat([g[g.year.between(2005, 2026)][["gameId", t, f"{t}Score"]].set_axis(["gameId", "team", "score"], axis=1)
                 for t in ("homeTeam", "awayTeam")]).set_index(["gameId", "team"])
_rushed = (_tg.score - _pts).dropna()

W = {"kicks": 3, "handballs": 2, "marks": 3, "tackles": 4, "freesFor": 1, "freesAgainst": -3, "hitOuts": 1, "goals": 6, "behinds": 1}
checks = {
    "fantasy score = standard AF formula on every row": (sum(s[c].fillna(0) * w for c, w in W.items()).round() == s.fantasyScore).all(),
    "kicks + handballs = disposals": (s.kicks.fillna(0) + s.handballs.fillna(0) == s.disposals.fillna(0)).all(),
    "one row per player per game": not s.duplicated(["gameId", "playerId"]).any(),
    "gameIds unique": g.gameId.is_unique,
    "every stats game is in games": s.gameId.isin(g.gameId).all(),
    "every 2005-2026 game has stats": g[g.year <= 2026].gameId.isin(s.gameId).all(),
    "every stats player is in players": s.playerId.isin(p.playerId).all(),
    "playerIds unique": p.playerId.dropna().is_unique,
    "22-23 players per team-game": s.groupby(["gameId", "team"]).size().between(22, 23).all(),
    # 2025R2410 (Gold Coast v Essendon) is a postponed game played in R24 week, so both clubs appear twice there
    "each team plays once per round": not pd.concat([g[g.gameId != "2025R2410"][["year", "round", c]].set_axis(["y", "r", "t"], axis=1)
                                                     for c in ("homeTeam", "awayTeam")]).duplicated().any(),
    "2027 fixture: 207 games, 23 per team": len(g[g.year == 2027]) == 207 and
        pd.concat([g[g.year == 2027].homeTeam, g[g.year == 2027].awayTeam]).value_counts().eq(23).all(),
    "every 2027-listed player has a valid 2027 position or is a known exception (not in AFL Fantasy)":
        p[p.active2027 == True].position2027.dropna().str.fullmatch(r"(DEF|MID|RUC|FWD)(/(DEF|MID|RUC|FWD))?").all() and  # noqa: E712
        set(p[(p.active2027 == True) & p.position2027.isna()].displayName) <= {"Roarty, Finnbarr", "Purcell, Oliver"},  # noqa: E712
    "every 2027 position is priced (Classic $230k-$1.3m), 788 players, unpriced only the known exceptions":
        p.price2027.notna().sum() == 788 and p.price2027.dropna().between(230_000, 1_300_000).all() and
        set(p[(p.active2027 == True) & p.price2027.isna()].displayName) <= {"Roarty, Finnbarr", "Purcell, Oliver"} and  # noqa: E712
        (p.position2027.notna() == p.price2027.notna()).all(),
    "every 2005-2026 game has scores and kick-off time; attendance from 2007": g[g.year <= 2026][["homeTeamScore", "awayTeamScore"]].notna().all().all()
        and (g[g.year <= 2026].startTime != "00:00").all() and g[g.year.between(2007, 2026)].attendance.notna().all(),
    "team scores agree with players' goals and behinds, 2005-26 (0-12 rushed)": _rushed.between(0, 12).all() and len(_rushed) == 2 * len(g[g.year <= 2026]),
    "validGames has no subs and TOG >= 25": v.gameId.isin(s.gameId).all() and (v.pctPlayed >= 25).all(),
}
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
print(f"\ngames {len(g)} ({g.year.min()}-{g.year.max()}), stats rows {len(s)}, validGames {len(v)}, players {len(p)}")
raise SystemExit(0 if all(checks.values()) else 1)
