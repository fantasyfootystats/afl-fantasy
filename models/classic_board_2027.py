"""AFL Fantasy Classic 2027 board: price v projection for every listed player, in a self-contained HTML page.

Shared columns (projection, adjustments, bye, loop, 100+ / 120+, ...) come from draft_board_2027.player_table().

Price columns
  price      Classic starting price (players.price2027)
  implied    the average the price is set at = price / magic number (players.pricedAt2027, AFL.com.au)
  proj       our projected average (preseason adjustments applied)
  perPt      price / our projected average ($ per point)
  diffPct    our projection v the implied average, %
  valueGap   (our projection - implied) x magic number: what his price would move by over the season if he
             averages our projection
  be         breakeven: the score that keeps his price where it is.
             Price after a round = 0.75 x price + 0.25 x magic number x average of his last 3 scores, so
             BE = 3 x price / magic number - (sum of his last 2 scores). Pre-season there are no scores yet,
             so BE = implied; LAST2 below takes the last two scores once the season starts.
  beMargin   our projection - BE (points)
  nextChange price change after the next round if he scores our projection = magic number x beMargin / 12.
             Works when BE is negative, where a % of BE doesn't.
  tier       rookie <= $400k, premium >= $950k ($850k for forwards), value in between (classic_mock_2027.py)
  mock       in the mock starting 30 (models/output/classic_mock_2027.csv, if built)

Run:  python3 models/classic_board_2027.py  ->  models/output/classic_board_2027.html (+ .csv)
"""
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_board_2027 as DB                               # noqa: E402

ROOT = DB.ROOT
OUT = DB.OUT
TEMPLATE = ROOT / "views" / "classic_board.html"
SALARY_CAP = 18_400_000
SQUAD = {"DEF": 8, "MID": 10, "RUC": 3, "FWD": 8, "UTIL": 1}   # 6/8/2/6 on field + 2/2/1/2 bench + 1 utility
ROOKIE_MAX, PREMIUM_MIN, FWD_PREMIUM_MIN = 400_000, 950_000, 850_000
CLUB_MAX = 3
LAST2 = {}   # in season: {displayName: (score, score)} from the weekly update -> breakevens


def build():
    df = DB.player_table()
    players = pd.read_csv(DB.CLEAN / "players.csv")
    key = players.displayName + "|" + players.team2027.fillna("")
    price = dict(zip(key, players.price2027))
    implied = dict(zip(key, players.pricedAt2027))
    k = df.name + "|" + df.team
    df["price"] = k.map(price)
    df["implied"] = k.map(implied)
    mn = (df.price / df.implied).median()                       # magic number (~10,625 in 2027)
    df["proj"] = df.avg
    df["perPt"] = df.price / df.proj
    df["diffPct"] = (df.proj / df.implied - 1) * 100
    df["valueGap"] = (df.proj - df.implied) * mn
    last2 = df.name.map(lambda n: sum(LAST2[n]) if n in LAST2 else np.nan)
    df["be"] = np.where(last2.notna(), 3 * df.price / mn - last2, df.implied)
    df["beMargin"] = df.proj - df.be
    df["nextChange"] = mn * df.beMargin / 12
    fwd_only = df.position.fillna("") == "FWD"
    df["tier"] = np.select([df.price <= ROOKIE_MAX,
                            df.price >= np.where(fwd_only, FWD_PREMIUM_MIN, PREMIUM_MIN)],
                           ["Rookie", "Premium"], "Value")
    mock_path = OUT / "classic_mock_2027.csv"
    mock = set(pd.read_csv(mock_path).displayName) if mock_path.exists() else set()
    df["mock"] = df.name.isin(mock)
    df = df[df.price.notna()].sort_values("valueGap", ascending=False).reset_index(drop=True)

    cols = ["playerId", "name", "club", "position", "age", "best23", "bye", "loop", "adjPct", "miss", "note",
            "price", "implied", "proj", "games", "perPt", "diffPct", "valueGap", "be", "beMargin", "nextChange",
            "p100", "p120", "ceil", "tog", "cba", "prev", "tier", "mock", "group"]
    out = df[cols].copy()
    out["playerId"] = out.playerId.astype("Int64").astype(str).replace("<NA>", "")
    out = out.round({"proj": 1, "games": 1, "perPt": 0, "diffPct": 1, "valueGap": -3, "be": 0, "beMargin": 1,
                     "nextChange": -2, "p100": 3, "p120": 3, "ceil": 0, "tog": 0, "cba": 0, "prev": 1})
    out.to_csv(OUT / "classic_board_2027.csv", index=False)

    meta = {"season": DB.SEASON, "cap": SALARY_CAP, "squad": SQUAD, "clubMax": CLUB_MAX, "magic": round(mn),
            "preseason": not LAST2, "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(json.loads(out.to_json(orient="records")), separators=(",", ":")))
    html = html.replace("/*__META__*/null", json.dumps(meta))
    (OUT / "classic_board_2027.html").write_text(html, encoding="utf-8")
    print(f"{len(out)} priced players; magic number {mn:,.0f}; mock team players found: {out.mock.sum()}")
    print(out.head(15)[["name", "position", "tier", "price", "implied", "proj", "diffPct", "valueGap", "nextChange"]]
          .to_string(index=False))


if __name__ == "__main__":
    build()
