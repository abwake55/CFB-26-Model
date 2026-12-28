"""Bowl total line movement test (weekly pass, 2026-12-28).

Question, fixed before any 2024-25 score: in FBS bowl / CFP games, does the
move from the opening total to the closing total leave anything at the
closing total? Direction is pre-specified as FOLLOW the move: if the total
dropped from open to close, bet the under at the close; if it rose, bet the
over at the close. It is not flipped if dev loses. This is the totals
analogue of the bowl spread line-move rule, but there is no historical
midweek total, so the bet is at the close and CLV is 0 by construction.

Universe: FBS vs FBS postseason games with a score, a CFBD opening total and
a closing total. CFBD has no bowl opening totals for 2019-20, so the dev
window is 2021-2023 only (disclosed). Close = consensus over_under, else the
provider median. Open = median over_under_open across providers.

Cutoffs tried on 2021-2023 only: |move| >= 1, 2, 3, 4 points (4). A cutoff
needs dev n >= 30. The highest dev ROI at the close among eligible cutoffs
is the chosen rule. 2024-2025 is scored once, at that cutoff only, and only
if the chosen cutoff has dev ROI > 0 and dev win % > 52.4. Otherwise the
idea fails on dev and the holdout is still scored once for the record.

Flat -110. ROI = (w - 1.1 l) / (1.1 (w + l)).

    python3 scripts/research/bowl_total_move.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "research"
sys.path.insert(0, str(ROOT / "scripts" / "research"))

DEV = {2021, 2022, 2023}
HOLD = {2024, 2025}
THRESHOLDS = (1.0, 2.0, 3.0, 4.0)
MIN_DEV_N = 30
SHIP_HOLDOUT_MIN_N = 20
SHIP_WIN_PCT = 52.4


def historical() -> pd.DataFrame:
    import bowl_high_total_under as b
    df = b.build()
    df = df[df.open_total.notna()].copy()
    df["move"] = df.close_total - df.open_total
    return df


def live_2026() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data/processed/master_games.csv", low_memory=False)
    g = g[(g.season == 2026) & (g.season_type == "postseason")].copy()
    led = pd.read_csv(ROOT / "outputs/predictions/ledger_2026_bowls.csv")
    g = g[g.game_id.isin(led.game_id)].dropna(subset=["home_points", "away_points"])
    m = pd.read_csv(ROOT / "data/processed/master_lines.csv", low_memory=False)
    m = m[m.game_id.isin(g.game_id)]
    cons = m[m.provider == "consensus"].groupby("game_id").over_under.median()
    med = m.groupby("game_id").over_under.median()
    close = cons.reindex(med.index).fillna(med)
    opn = m.groupby("game_id").over_under_open.median()
    t = pd.DataFrame({"close_total": close, "open_total": opn}).reset_index()
    df = g.merge(t, on="game_id", how="inner").dropna(subset=["close_total", "open_total"])
    df["points"] = df.home_points + df.away_points
    df["move"] = df.close_total - df.open_total
    return df


def bets(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    x = df[(df.move.abs() >= thr) & (df.move != 0)].copy()
    x["under"] = x.move < 0  # follow the move
    d = x.points - x.close_total
    x["res"] = np.where(d == 0, "P", np.where((d < 0) == x.under, "W", "L"))
    return x


def summ(x: pd.DataFrame) -> dict:
    w = int((x.res == "W").sum()); l = int((x.res == "L").sum()); p = int((x.res == "P").sum())
    return {"n": int(len(x)), "w": w, "l": l, "p": p,
            "win_pct": round(100 * w / (w + l), 2) if w + l else None,
            "roi_pct": round(100 * (w - 1.1 * l) / (1.1 * (w + l)), 2) if w + l else None,
            "n_drops_under": int((x.move < 0).sum()), "n_rises_over": int((x.move > 0).sum()),
            "clv_pts": 0.0 if len(x) else None, "clv_note": "bet at the close; CLV 0 by construction"}


def main() -> None:
    hist = historical()
    dev = hist[hist.season.isin(DEV)]
    grid = []
    for t in THRESHOLDS:
        s = summ(bets(dev, t)); s["cutoff"] = t; s["eligible"] = s["n"] >= MIN_DEV_N
        grid.append(s)
    elig = [r for r in grid if r["eligible"]]
    chosen = max(elig, key=lambda r: (r["roi_pct"], -r["cutoff"])) if elig else None
    out = {"dev_seasons": sorted(DEV), "dev_games_with_open": int(len(dev)),
           "direction": "follow", "cutoffs_tried": list(THRESHOLDS), "dev_grid": grid,
           "chosen_cutoff": chosen["cutoff"] if chosen else None}
    if chosen:
        c = chosen["cutoff"]
        dev_pass = chosen["roi_pct"] > 0 and chosen["win_pct"] > SHIP_WIN_PCT
        out["dev_passes_bar"] = bool(dev_pass)
        hold = hist[hist.season.isin(HOLD)]
        out["holdout"] = summ(bets(hold, c))
        out["by_season"] = {int(s): summ(bets(hist[hist.season == s], c)) for s in sorted(DEV | HOLD)}
        live = live_2026()
        out["live_2026"] = summ(bets(live, c))
        out["live_2026_games_with_open_and_close"] = int(len(live))
        h = out["holdout"]
        out["ships"] = bool(dev_pass and h["n"] >= SHIP_HOLDOUT_MIN_N and (h["win_pct"] or 0) > SHIP_WIN_PCT and (h["roi_pct"] or 0) > 0)
        rows = []
        for label, part in (("dev", dev), ("holdout", hold), ("live2026", live)):
            x = bets(part, c)
            for _, r in x.iterrows():
                rows.append({"period": label, "season": int(r.season), "game_id": int(r.game_id),
                             "home_team": r.home_team, "away_team": r.away_team,
                             "open_total": r.open_total, "close_total": r.close_total, "move": r.move,
                             "bet": "under" if r.under else "over", "points": r.points, "result": r.res})
        pd.DataFrame(rows).to_csv(OUT / "bowl_total_move_games.csv", index=False)
    pd.DataFrame(grid).to_csv(OUT / "bowl_total_move_dev_grid.csv", index=False)
    (OUT / "bowl_total_move_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
