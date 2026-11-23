"""Junior / state-league data coverage for the 2027 young-player projections.

The young-player model (models/young_players.py) blends in each draftee's previous-season average in the
VFL, SANFL, WAFL or Talent League, taken from DFS Australia's pre-season sheet (data/clean/dfs_other_leagues.csv).
For 2027 that means 2026 averages, which DFS publishes with its 2027 pre-season sheet.

For every player on a 2027 list with fewer than 5 valid AFL games, this reports whether we have:
  ol2026  - a 2026 other-league row (what the 2027 projection needs)
  latest  - the most recent other-league row of any year
Matching is by playerId, or by name for players who haven't debuted (no playerId yet).

Run after build.py, dfs.py and drafts.py:  python3 scripts/check_junior_data.py
Output: reports/junior_data_2027.csv
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C, REP = ROOT / "data/clean", ROOT / "reports"
NEED_YEAR = 2026
MODEL_LEAGUES = {"VFL", "SANFL", "WAFL", "Coates Talent League"}   # leagues young_players.py uses


def norm(x):
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", x)


def main():
    p = pd.read_csv(C / "players.csv", low_memory=False)
    v = pd.read_csv(C / "validGames.csv", usecols=["playerId"])
    o = pd.read_csv(C / "dfs_other_leagues.csv")
    d = pd.read_csv(C / "drafts.csv")

    games = v.playerId.value_counts()
    pool = p[(p.active2027 == True) & (p.playerId.map(games).fillna(0) < 5)].copy()  # noqa: E712
    sp = pool.displayName.str.split(", ", n=1)
    pool["key"] = sp.str[1].fillna("").map(norm) + sp.str[0].map(norm)
    pool["validGames"] = pool.playerId.map(games).fillna(0).astype(int)

    # most recent draft pick for each pooled player (by playerId, else by name + club)
    d["key"] = d.player.map(lambda n: norm(n.split(" ", 1)[0]) + norm(n.split(" ", 1)[-1]))
    last_pick = d.sort_values("draftYear").drop_duplicates("key", keep="last").set_index("key")
    pool["draft"] = pool.key.map(last_pick.draftYear.astype(str) + " " + last_pick.draftType + " "
                                 + last_pick.pick.astype(str))
    pool["draftedFrom"] = pool.key.map(last_pick.draftedFrom)

    o["key"] = o.dfsName.map(norm)
    o = o[o.league.isin(MODEL_LEAGUES)]

    def rows_for(r):
        hit = o[(o.playerId == r.playerId)] if pd.notna(r.playerId) else o.iloc[0:0]
        return hit if len(hit) else o[o.key == r.key]

    out = []
    for r in pool.itertuples():
        h = rows_for(r)
        need = h[h.statYear == NEED_YEAR].sort_values("games")
        lat = h.sort_values(["statYear", "games"]).tail(1)
        out.append({"ol2026": f"{need.league.iloc[-1]} {need.games.iloc[-1]}g {need.avg.iloc[-1]}" if len(need) else "",
                    "latest": f"{lat.statYear.iloc[0]} {lat.league.iloc[0]} {lat.games.iloc[0]}g {lat.avg.iloc[0]}"
                    if len(lat) else ""})
    pool = pd.concat([pool.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    cols = ["displayName", "playerId", "team2027", "status2027", "validGames", "draft", "draftedFrom", "ol2026", "latest"]
    REP.mkdir(exist_ok=True)
    pool[cols].sort_values(["team2027", "displayName"]).to_csv(REP / "junior_data_2027.csv", index=False)

    new = pool.draft.fillna("").str.startswith("2026") & ~pool.status2027.fillna("").str.contains("mid-season")
    print(f"2027 young-player pool: {len(pool)} listed players with < 5 valid games")
    print(f"  with a {NEED_YEAR} other-league average (needed for 2027): {(pool.ol2026 != '').sum()}")
    print(f"  with any other-league average:                   {(pool.latest != '').sum()}")
    print(f"  Nov 2026 draftees / category B: {new.sum()}, with {NEED_YEAR} data: {(pool[new].ol2026 != '').sum()}")
    print(f"-> {REP / 'junior_data_2027.csv'}")


if __name__ == "__main__":
    main()
