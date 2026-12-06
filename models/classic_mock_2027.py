"""Mock AFL Fantasy Classic 2027 starting team (salary cap game only; WAFL and Shiva are drafts and ignore prices).

Matt's selection logic (7 Dec 2026):
- Structure: mostly guns and rookies, with a few underpriced value picks.
- Premiums ranked by projected 2027 average; injury-prone premiums avoided. Value picks (mid-priced) ranked by
  projected average too, scaled down if the model expects them to miss games.
- Rookies ranked by job security: expected games x projected average, so a cheap player only counts for the
  games the model expects him to play.
- Must-haves forced in (Tom Green and Nic Martin at their discounted prices; Dougie Cochrane, pick 1, for minutes).
- On-field shape per line (FIELD_MIX): DEF 4 guns / 1 value / 1 rookie; MID 5 guns / 1 value / 2 rookies;
  RUC 2 guns (set and forget); FWD 1-2 value and 1-2 rookies, guns for the rest. Defence is where the points
  are, so it gets its guns even at the expense of other lines. Forward guns are scarcer, so a forward counts
  as a gun from FWD_PREMIUM_MIN.
- Cap players per club. Byes: 2027 has no early byes, and mid-season byes are left to trades (rule switched off).
- The captain scores double, so the best on-field player counts twice (this is what pays for a top gun).

The team is the squad that maximises projected on-field points (rookies discounted by job security, bench a small
weight) under the rules below, solved as an integer programme (scipy / HiGHS).

Needs: data/clean/players.csv (price2027, position2027) and models/output/projections_2027.csv.
Run:   python3 models/classic_mock_2027.py  ->  models/output/classic_mock_2027.csv
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "output"

# ---- Classic 2027 rules ----
SALARY_CAP = 18_400_000
FIELD = {"DEF": 6, "MID": 8, "RUC": 2, "FWD": 6}
BENCH = {"DEF": 2, "MID": 2, "RUC": 1, "FWD": 2}
UTILITY = 1                                   # one bench utility, any position

# ---- Matt's selection rules (change and rerun) ----
ROOKIE_MAX = 400_000          # at or below: a rookie / cash cow, judged on job security
PREMIUM_MIN = 950_000         # at or above: a premium (the guns)
FWD_PREMIUM_MIN = 850_000     # forwards: a gun from this price (few forwards are priced over $950k)
VALUE_PICKS_MAX = 4           # players priced between ROOKIE_MAX and PREMIUM_MIN
PREMIUM_MIN_EXP_GAMES = 17.0  # injury-prone premiums (fewer expected games) left out
VALUE_FULL_GAMES = 18.0       # a value pick counts in full only if expected to play this many games
CLUB_MAX = 3                  # most players from one club across the 30
BYE_FIELD_MAX = None          # most of the 22 on-field players sharing a bye round (None = off). 2027 has no
BYE_SQUAD_MAX = None          # early byes (Opening Round scrapped); mid-season byes R11-R15 are left to trades
MUST_HAVE = ["Green, Tom", "Martin, Nic", "Cochrane, Dougie"]   # forced in (database spellings)
FIELD_MIX = {                 # on-field (min, max) of each tier per line; Matt 7 Dec 2026
    "DEF": {"premium": (4, 4), "value": (1, 1), "rookie": (1, 1)},
    "MID": {"premium": (5, 5), "value": (1, 1), "rookie": (2, 2)},
    "RUC": {"premium": (2, 2)},
    "FWD": {"value": (1, 2), "rookie": (1, 2)},  # the rest guns
}
BENCH_WEIGHT = 0.2            # bench players count this much of their expected points
ROOKIE_WEIGHT = 1.0           # >1 weights rookies above their expected points (cash generation for upgrades);
                              # 1.5-2 buys better rookies but costs Sheezel
GAMES = 23


def load():
    pr = pd.read_csv(OUT / "projections_2027.csv")
    pl = pd.read_csv(ROOT / "data/clean/players.csv", low_memory=False)
    pl = pl[pl.active2027 == True]  # noqa: E712
    d = pr.merge(pl[["displayName", "team2027", "price2027", "pricedAt2027", "position2027"]],
                 on=["displayName", "team2027"], how="inner")
    d = d.dropna(subset=["price2027", "proj_avg", "position2027"]).reset_index(drop=True)
    d["exp_games"] = d.exp_games.fillna(0)
    d["security"] = (d.exp_games / GAMES).clip(0, 1)
    rookie = d.price2027 <= ROOKIE_MAX
    value = (d.price2027 > ROOKIE_MAX) & (d.price2027 < PREMIUM_MIN)
    d["field_value"] = np.select([rookie, value],
                                 [ROOKIE_WEIGHT * d.proj_avg * d.security,
                                  d.proj_avg * (d.exp_games / VALUE_FULL_GAMES).clip(0, 1)],
                                 d.proj_avg)
    d["bench_value"] = BENCH_WEIGHT * np.where(rookie, ROOKIE_WEIGHT, 1) * d.proj_avg * d.security
    d["tier"] = np.select([rookie, d.price2027 >= PREMIUM_MIN], ["rookie", "premium"], "value")
    d["fwd_tier"] = np.where((d.tier == "value") & (d.price2027 >= FWD_PREMIUM_MIN), "premium", d.tier)
    injury_prone = (d.fwd_tier == "premium") & (d.exp_games < PREMIUM_MIN_EXP_GAMES) & \
        ~d.displayName.isin(MUST_HAVE)
    return d[~injury_prone].reset_index(drop=True), d[injury_prone]


def bye_rounds():
    g = pd.read_csv(ROOT / "data/clean/games.csv")
    g = g[g.year == 2027]
    teams = set(g.homeTeam) | set(g.awayTeam)
    byes = {}
    for r, x in g.groupby("round"):
        off = teams - set(x.homeTeam) - set(x.awayTeam)
        if off:
            byes[r] = off
    return byes


def solve(d):
    # one variable per (player, slot); slots: (line, 'field'|'bench') where eligible, plus ('UTL', 'bench')
    var = []
    for i, r in d.iterrows():
        lines = r.position2027.split("/")
        for ln in lines:
            var += [(i, ln, "field"), (i, ln, "bench")]
        var.append((i, "UTL", "bench"))
    for i in d.index:                                        # captain: one on-field player scores double
        var.append((i, "CAPTAIN", "captain"))
    n = len(var)
    pi = np.array([v[0] for v in var])
    c = np.array([-(d.field_value[v[0]] if v[2] in ("field", "captain") else d.bench_value[v[0]]) for v in var])
    c -= 1e-9 * d.price2027.values[pi]                     # tie-break: keep spare cash
    A, lo, hi = [], [], []

    def add(mask, low, high):
        A.append(mask.astype(float)); lo.append(low); hi.append(high)

    slot_line = np.array([v[1] for v in var]); slot_kind = np.array([v[2] for v in var])
    squad = slot_kind != "captain"
    for i in d.index:                                        # each player once; captain must be on field
        add((pi == i) & squad, 0, 1)
        A.append(((pi == i) & (slot_kind == "captain")).astype(float) - ((pi == i) & (slot_kind == "field")))
        lo.append(-1); hi.append(0)
    add(slot_kind == "captain", 1, 1)
    for ln, k in FIELD.items():
        add((slot_line == ln) & (slot_kind == "field"), k, k)
    for ln, k in BENCH.items():
        add((slot_line == ln) & (slot_kind == "bench"), k, k)
    add(slot_line == "UTL", UTILITY, UTILITY)
    A.append(d.price2027.values[pi] * squad); lo.append(0); hi.append(SALARY_CAP)
    # tier as it counts in each slot: forwards are guns from FWD_PREMIUM_MIN
    slot_tier = np.where(np.array([v[1] for v in var]) == "FWD", d.fwd_tier.values[pi], d.tier.values[pi])
    add((slot_tier == "value") & squad, 0, VALUE_PICKS_MAX)
    for club in d.team2027.unique():
        add((d.team2027.values[pi] == club) & squad, 0, CLUB_MAX)
    for rnd, off in bye_rounds().items():
        on_bye = d.team2027.isin(off).values[pi]
        if BYE_FIELD_MAX is not None:
            add(on_bye & (slot_kind == "field"), 0, BYE_FIELD_MAX)
        if BYE_SQUAD_MAX is not None:
            add(on_bye & squad, 0, BYE_SQUAD_MAX)
    for name in MUST_HAVE:
        hit = d.displayName.values[pi] == name
        assert hit.any(), f"must-have player not found (or left out as injury-prone): {name}"
        add(hit & squad, 1, 1)
    for ln, mix in FIELD_MIX.items():
        on = (slot_line == ln) & (slot_kind == "field")
        for tier, (a, b) in mix.items():
            add(on & (slot_tier == tier), a, b)

    res = milp(c, constraints=LinearConstraint(np.vstack(A), lo, hi), integrality=np.ones(n),
               bounds=Bounds(0, 1), options={"time_limit": 120})
    if res.x is None:
        sys.exit(f"no feasible team: {res.message}")
    chosen = [var[j] for j in np.flatnonzero(res.x > 0.5)]
    pick = [p for p in chosen if p[2] != "captain"]
    captain = [p[0] for p in chosen if p[2] == "captain"][0]
    t = d.loc[[p[0] for p in pick]].copy()
    t["captain"] = t.index == captain
    t["line"] = [p[1] for p in pick]
    t["slot"] = [p[2] for p in pick]
    t["tier"] = np.where(t.line == "FWD", t.fwd_tier, t.tier)
    return t


def main():
    d, dropped = load()
    t = solve(d)
    byes = bye_rounds()
    t["bye"] = t.team2027.map({tm: r for r, off in byes.items() for tm in off})
    order = {"DEF": 0, "MID": 1, "RUC": 2, "FWD": 3, "UTL": 4}
    t = t.sort_values(["slot", "line", "price2027"], key=lambda s: s.map(order) if s.name == "line" else s,
                      ascending=[False, True, False])
    cols = ["slot", "line", "captain", "displayName", "team2027", "position2027", "tier", "price2027", "pricedAt2027",
            "prev1_avg", "proj_avg", "exp_games", "bye"]
    OUT.mkdir(parents=True, exist_ok=True)
    t[cols].to_csv(OUT / "classic_mock_2027.csv", index=False)

    pd.set_option("display.width", 200)
    print(t[cols].to_string(index=False))
    f = t[t.slot == "field"]
    print(f"\nspent ${t.price2027.sum():,.0f} of ${SALARY_CAP:,} (left ${SALARY_CAP - t.price2027.sum():,.0f})")
    print(f"on-field projected average total {f.proj_avg.sum():.0f} (rookies at full avg; "
          f"job-security weighted {f.field_value.sum():.0f})")
    print("tiers:", t.tier.value_counts().to_dict())
    print("bye rounds (field / squad):",
          {r: (int((f.bye == r).sum()), int((t.bye == r).sum())) for r in byes})
    print("most per club:", t.team2027.value_counts().head(4).to_dict())
    print("left out as injury-prone premiums:",
          ", ".join(f"{r.displayName} ({r.exp_games:.1f} games)" for r in dropped.itertuples()))


if __name__ == "__main__":
    main()
