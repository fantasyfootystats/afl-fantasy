"""2027 draft boards for the WAFL (10 teams) and Shiva (12 teams) draft leagues: one row per listed player,
written into a self-contained HTML page per league.

Inputs
  models/output/projections_2027.csv          (python3 models/project_2027.py; run here if missing)
  data/reference/preseason_adjustments_2027.csv  role / injury adjustments (avg % and games missed)
  data/reference/best23_2027.csv              optional: playerId or displayName, best23 (Y/blank)
  data/clean/{players,games,validGames,dfs_preseason}.csv

Columns
  age        years at the first 2027 game (R1, 17 Mar 2027), 2 dp
  bye        2027 bye round
  loop       (Shiva) games he plays on a Wednesday, Thursday or Friday, i.e. before the Saturday lockout, so his
             score can be looped off the bench. Rounds 17-24 have no dates yet, so this counts R1-R16 for now.
  avg        projected average x (1 + avg adj %)
  games      expected games x (23 - games missed) / 23
  total      avg x games
  floor/ceil 10th / 90th percentile game score
  p100/p120  chance of a 100+ / 120+ score in a game he plays
             game score ~ Normal(avg, sqrt(game sd^2 + projection error^2)); game sd from his
             2024-26 valid games shrunk to the league line sd = 11.5 + 0.106 x avg (15 games' weight);
             projection error 10 (established, backtest RMSE) or 15 (young). Calibrated on 2026.
  tog        2026 average TOG% in valid games
  cba        2025 CBA% (DFS Australia 2026 pre-season sheet; 2026 CBA% comes with the 2027 sheet)
  vbd        value over replacement: (avg - replacement avg at his best position) x games.
             Replacement = the next player after every team in the league (WAFL 10, Shiva 12) fills
             5 DEF / 6 MID / 1 RUC / 5 FWD + 1 FLX by projected total. Dual-position players count at the position where
             they're worth most.
  vbd (injury depth)  the same, but each team fills its lines / AVAILABILITY (0.85): players play
             about 85% of games, so over a season a team uses ~6 DEF / 7 MID / 1.2 RUC / 6 FWD + 1.2 FLX
             (59 / 71 / 12 / 59 + 12 across the league). The page switches between the two.

Positions: official AFL Fantasy 2027 positions, unless data/reference/positions_<league>_2027.csv exists
(displayName, position), which overrides them for that league (Shiva's keeperfantasy positions, when announced).

Run:  python3 models/draft_board_2027.py          ->  models/output/{wafl,shiva}_draft_2027.html (+ .csv)
      python3 models/draft_board_2027.py shiva    ->  one league only
"""
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
REF = ROOT / "data" / "reference"
OUT = ROOT / "models" / "output"
TEMPLATE = ROOT / "views" / "draft_board.html"

SEASON = 2027
ROUNDS = 23
SLOTS = {"DEF": 5, "MID": 6, "RUC": 1, "FWD": 5}
FLX = 1
AVAILABILITY = 0.85               # injury-depth VBD: starters needed over a season = slots / 0.85
PROJ_ERR = {"established": 10.0, "young": 15.0}
SD_LINE = (0.106, 11.5)          # league game-score sd = a x avg + b (2024-25 fit)
SD_SHRINK = 15
LEAGUES = {
    "wafl": {"title": "WAFL Draft Board", "teams": ["BullPhinRoos", "Suns", "Roosters", "Giants", "Zebras",
                                                     "Scorpions", "Hot Rods", "Magic", "Wombats", "Bulldogs"],
             "myTeam": "Suns", "squad": {"DEF": 6, "MID": 7, "RUC": 2, "FWD": 6, "FLX": 2},
             "squadNote": "Squad guide 6/7/2/6 + 2 flex (constitution)", "loop": False},
    # Shiva: 12 teams; division / draft order and team names come closer to the draft (edit on the page)
    "shiva": {"title": "Shiva Draft Board", "teams": [f"Team {i}" for i in range(1, 13)],
              "myTeam": "Team 1", "squad": {"DEF": 6, "MID": 7, "RUC": 2, "FWD": 6, "FLX": 2},
              "squadNote": "Squad guide 6/7/2/6 + 2 flex (as WAFL; check Shiva's bench)", "loop": True},
}
TEAM_ABBR = {"Adelaide": "ADE", "Brisbane": "BRL", "Carlton": "CAR", "Collingwood": "COL", "Essendon": "ESS",
             "Fremantle": "FRE", "Geelong": "GEE", "Gold Coast": "GCS", "Greater Western Sydney": "GWS",
             "Hawthorn": "HAW", "Melbourne": "MEL", "North Melbourne": "NTH", "Port Adelaide": "PTA",
             "Richmond": "RIC", "St Kilda": "STK", "Sydney": "SYD", "West Coast": "WCE",
             "Western Bulldogs": "WBD"}


def projections():
    path = OUT / "projections_2027.csv"
    if not path.exists():
        sys.path.insert(0, str(ROOT / "models"))
        import project_2027
        project_2027.main()
    return pd.read_csv(path)


def first_game_and_byes():
    g = pd.read_csv(CLEAN / "games.csv")
    g = g[g.year == SEASON]
    first = pd.Timestamp(g.date.dropna().min())
    teams = sorted(set(g.homeTeam) | set(g.awayTeam))
    bye = {}
    for r, gr in g.groupby("round"):
        playing = set(gr.homeTeam) | set(gr.awayTeam)
        for t in set(teams) - playing:
            bye.setdefault(t, []).append(int(r[1:]))
    return first, {t: "/".join(f"R{x}" for x in sorted(v)) for t, v in bye.items()}


def game_sd(df):
    v = pd.read_csv(CLEAN / "validGames.csv", usecols=["playerId", "year", "fantasyScore", "pctPlayed"])
    tog = v[v.year == SEASON - 1].groupby("playerId").pctPlayed.mean()
    h = v[v.year.between(SEASON - 3, SEASON - 1)].copy()
    h["res"] = h.fantasyScore - h.groupby(["playerId", "year"]).fantasyScore.transform("mean")
    st = h.groupby("playerId").res.agg(n="size", sd="std")
    pid = df.playerId
    n = pid.map(st.n).fillna(0)
    sd_own = pid.map(st.sd).fillna(0)
    sd_line = SD_LINE[0] * df.avg + SD_LINE[1]
    sd_game = (n * sd_own + SD_SHRINK * sd_line) / (n + SD_SHRINK)
    return sd_game, pid.map(tog)


def adjustments():
    a = pd.read_csv(REF / "preseason_adjustments_2027.csv")
    a["note"] = a.category + ": " + a.reason + " (" + a.confidence + ", " + a.added + ")"
    a.loc[~a.nameConfirmed, "note"] += " [name to confirm]"
    return a.groupby("displayName").agg(avgAdjPct=("avgAdjPct", "sum"), gamesMissed=("gamesMissed", "max"),
                                        note=("note", " | ".join))


def best23():
    path = REF / "best23_2027.csv"
    if not path.exists():
        return {}
    b = pd.read_csv(path)
    b = b[b.best23.astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])]
    return set(b.displayName)


def loop_games():
    """Games per club on a Wednesday / Thursday / Friday (venue-local date), before the Saturday lockout."""
    g = pd.read_csv(CLEAN / "games.csv")
    g = g[(g.year == SEASON) & g.date.notna()].copy()
    g = g[pd.to_datetime(g.date).dt.dayofweek.isin([2, 3, 4])]
    return pd.concat([g.homeTeam, g.awayTeam]).value_counts()


def vbd(df, teams, depth=1.0):
    """Replacement level per position: fill 10 teams' starting lines + FLX (x depth) by projected total.
    Returns (vbd, position counted at, replacement averages)."""
    df = df.copy()
    n = {p: round(k * teams * depth) for p, k in SLOTS.items()}
    n_flx = round(FLX * teams * depth)
    elig = df.position.fillna("").str.split("/")
    repl = {p: 60.0 for p in SLOTS}
    for _ in range(15):
        best = elig.map(lambda ps: max((p for p in ps if p in SLOTS), key=lambda p: -repl[p], default=None))
        df["vbd_pos"] = best
        taken = set()
        for p, k in SLOTS.items():
            pool = df[df.vbd_pos == p].sort_values("total", ascending=False)
            taken |= set(pool.index[:n[p]])
        rest = df[~df.index.isin(taken) & df.vbd_pos.notna()].sort_values("total", ascending=False)
        taken |= set(rest.index[:n_flx])
        new = {}
        for p in SLOTS:
            left = df[~df.index.isin(taken) & elig.map(lambda ps: p in ps)].sort_values("total", ascending=False)
            new[p] = left.avg.head(3).mean()
        if all(abs(new[p] - repl[p]) < 0.05 for p in SLOTS):
            break
        repl = new
    v = [(r.avg - repl[r.vbd_pos]) * r.games if isinstance(r.vbd_pos, str) else np.nan for r in df.itertuples()]
    return pd.Series(v, index=df.index), df.vbd_pos, repl


def player_table(league=None):
    """Every 2027-listed player with the shared columns (also used by classic_board_2027.py).
    league: positions from data/reference/positions_<league>_2027.csv override the AFL Fantasy ones."""
    pr = projections()
    players = pd.read_csv(CLEAN / "players.csv", parse_dates=["dob"])
    first, byes = first_game_and_byes()
    adj = adjustments()
    b23 = best23()

    df = pr.rename(columns={"displayName": "name", "team2027": "team", "proj_avg": "avg0", "exp_games": "games0"})
    dob = players.dropna(subset=["playerId"]).drop_duplicates("playerId").set_index("playerId").dob
    dob_new = players[players.playerId.isna()].drop_duplicates("displayName").set_index("displayName").dob
    df["dob"] = df.playerId.map(dob).fillna(df.name.map(dob_new))
    df["age"] = ((first - df.dob).dt.days / 365.25).round(2)
    df["bye"] = df.team.map(byes)
    df["loop"] = df.team.map(loop_games()).fillna(0).astype(int)
    pos_path = REF / f"positions_{league}_2027.csv"
    if league and pos_path.exists():
        pos = pd.read_csv(pos_path).set_index("displayName").position
        df["position"] = df.name.map(pos).fillna(df.position)
    df["adjPct"] = df.name.map(adj.avgAdjPct).fillna(0)
    df["miss"] = df.name.map(adj.gamesMissed)
    df["note"] = df.name.map(adj.note)
    df["avg"] = df.avg0 * (1 + df.adjPct)
    df["games"] = df.games0 * (ROUNDS - df.miss.fillna(0)).clip(lower=0) / ROUNDS
    df["total"] = df.avg * df.games
    sd_game, tog = game_sd(df)
    sd = np.sqrt(sd_game ** 2 + df.group.map(PROJ_ERR) ** 2)
    df["floor"] = df.avg - 1.2816 * sd
    df["ceil"] = df.avg + 1.2816 * sd
    df["p100"] = 1 - norm.cdf((99.5 - df.avg) / sd)
    df["p120"] = 1 - norm.cdf((119.5 - df.avg) / sd)
    df["tog"] = tog
    dfs = pd.read_csv(CLEAN / "dfs_preseason.csv")
    dfs = dfs[(dfs.season == SEASON - 1) & dfs.playerId.notna()].drop_duplicates("playerId").set_index("playerId")
    df["cba"] = df.playerId.map(dfs.prev_cbaPct) * 100
    df["prev"] = df.prev1_avg
    df["best23"] = df.name.isin(b23)
    df["club"] = df.team.map(TEAM_ABBR)
    return df


def build(league):
    cfg = LEAGUES[league]
    teams = len(cfg["teams"])
    first, _ = first_game_and_byes()
    df = player_table(league)
    df["vbd"], df["vbd_pos"], repl = vbd(df, teams)
    df["vbdInj"], df["vbd_posInj"], repl_inj = vbd(df, teams, 1 / AVAILABILITY)
    df["rankInj"] = df.vbdInj.rank(ascending=False, method="first")
    df["posRankInj"] = df.groupby("vbd_posInj").vbdInj.rank(ascending=False, method="first")
    df = df.sort_values("vbd", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["posRank"] = df.groupby("vbd_pos").vbd.rank(ascending=False, method="first")

    cols = ["playerId", "name", "club", "position", "vbd_pos", "age", "best23", "bye", "loop", "total", "avg", "ceil", "floor",
            "p100", "p120", "tog", "cba", "miss", "games", "vbd", "rank", "posRank",
            "vbdInj", "vbd_posInj", "rankInj", "posRankInj", "prev", "group", "note"]
    out = df[cols].copy()
    out["playerId"] = out.playerId.astype("Int64").astype(str).replace("<NA>", "")
    out = out.round({"total": 0, "avg": 1, "ceil": 0, "floor": 0, "p100": 3, "p120": 3, "tog": 0, "cba": 0,
                     "games": 1, "vbd": 0, "vbdInj": 0, "prev": 1})
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / f"{league}_draft_2027.csv", index=False)

    rows = json.loads(out.to_json(orient="records"))
    meta = {"season": SEASON, "league": league, "title": cfg["title"], "teams": cfg["teams"],
            "myTeam": cfg["myTeam"], "rounds": sum(cfg["squad"].values()), "squad": cfg["squad"],
            "squadNote": cfg["squadNote"], "loop": cfg["loop"],
            "repl": {k: round(v, 1) for k, v in repl.items()},
            "replInj": {k: round(v, 1) for k, v in repl_inj.items()}, "availability": AVAILABILITY,
            "firstGame": str(first.date()), "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(rows, separators=(",", ":")))
    html = html.replace("/*__META__*/null", json.dumps(meta))
    html = html.replace("<title>WAFL Draft Board 2027</title>", f"<title>{cfg['title']} {SEASON}</title>")
    (OUT / f"{league}_draft_2027.html").write_text(html, encoding="utf-8")

    print(f"{league}: {len(out)} players; replacement averages: starters {meta['repl']}, injury depth {meta['replInj']}")
    print(out.head(30)[["rank", "name", "club", "position", "vbd_pos", "avg", "games", "total", "vbd",
                        "p100", "p120"]].to_string(index=False))
    unmatched = set(adjustments().index) - set(df.name)
    if unmatched:
        print("adjustments not matched to a projected player:", sorted(unmatched))


if __name__ == "__main__":
    for lg in (sys.argv[1:] or list(LEAGUES)):
        build(lg)
