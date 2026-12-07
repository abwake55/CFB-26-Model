"""Bowl high-total under test (weekly pass, 2026-12-07).

Question (fixed before any 2024-25 score): does the adopted regular-season
high-total under rule (first total >= 60, src/high_total_under.py) carry over
to FBS bowl / CFP games? The betting rule left it untested and paper in bowls.

No new cutoff search. The threshold 60 is inherited from the regular-season
dev fit (2019-23). One extra rule is reported as context only: every bowl
under (no threshold). That is two rules total, both disclosed.

Decision line = first total we see: median CFBD over_under_open across
providers if present, else the close (CFBD has no bowl openers for 2019-20).
Close = consensus over_under, else provider median. Grade at the decision
line against the final score. Under CLV = decision line - close.
ROI at flat -110: (w - 1.1 l) / (1.1 (w + l)).

    python scripts/research/bowl_high_total_under.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "research"
DEV = {2019, 2020, 2021, 2022, 2023}
HOLD = {2024, 2025}
THRESHOLD = 60.0  # inherited from src/high_total_under.py; not re-fit here
SHIP_HOLDOUT_MIN_N = 20
SHIP_WIN_PCT = 52.4


def build() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data/research/cfbd_postseason_games.csv", low_memory=False)
    g = g[(g.home_classification == "fbs") & (g.away_classification == "fbs")]
    g = g.dropna(subset=["home_points", "away_points"]).copy()
    g["game_id"] = g.game_id.astype(np.int64)
    g["points"] = g.home_points + g.away_points
    lines = pd.read_csv(ROOT / "data/research/cfbd_lines_by_provider.csv", low_memory=False)
    lines = lines[lines.season_type == "postseason"].copy()
    lines["game_id"] = pd.to_numeric(lines.game_id, errors="coerce")
    lines = lines.dropna(subset=["game_id"])
    lines["game_id"] = lines.game_id.astype(np.int64)
    cons = lines[lines.provider == "consensus"].groupby("game_id").over_under.median()
    med = lines.groupby("game_id").over_under.median()
    close = cons.reindex(med.index).fillna(med)
    opn = lines.groupby("game_id").over_under_open.median()
    tot = pd.DataFrame({"close_total": close, "open_total": opn}).reset_index()
    df = g.merge(tot, on="game_id", how="inner").dropna(subset=["close_total"])
    df["decision_line"] = df.open_total.where(df.open_total.notna(), df.close_total)
    df["line_src"] = np.where(df.open_total.notna(), "open", "close")
    return df[df.season.between(2019, 2025)].reset_index(drop=True)


def grade(df: pd.DataFrame, line_col: str) -> dict:
    if df.empty:
        return {"n": 0}
    d = df.points - df[line_col]
    w, l, p = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
    out = {"n": int(len(df)), "w": w, "l": l, "p": p,
           "win_pct": round(100 * w / (w + l), 2) if w + l else None,
           "roi_pct": round(100 * (w - 1.1 * l) / (1.1 * (w + l)), 2) if w + l else None}
    has_open = df.open_total.notna()
    if line_col == "decision_line" and has_open.any():
        clv = (df.loc[has_open, "open_total"] - df.loc[has_open, "close_total"])
        out["clv_pts"] = round(float(clv.mean()), 3)
        out["clv_pos_pct"] = round(100 * float((clv > 0).mean()), 1)
        out["clv_n"] = int(has_open.sum())
    out["mean_points_minus_line"] = round(float(d.mean()), 2)
    return out


def score(df: pd.DataFrame, seasons: set) -> dict:
    s = df[df.season.isin(seasons)]
    flag = s[s.decision_line >= THRESHOLD]
    opn = s[s.open_total.notna()]
    return {
        "rule_first_total_ge_60": grade(flag, "decision_line"),
        "rule_at_open_only": grade(opn[opn.open_total >= THRESHOLD], "decision_line"),
        "rule_close_ge_60_graded_close": grade(s[s.close_total >= THRESHOLD], "close_total"),
        "context_all_bowl_unders_first_total": grade(s, "decision_line"),
        "games": int(len(s)), "games_with_open": int(len(opn)),
    }


def main() -> dict:
    df = build()
    res = {"threshold": THRESHOLD, "rules_tested": 2,
           "dev_2019_23": score(df, DEV), "holdout_2024_25": score(df, HOLD),
           "by_season": {int(y): grade(df[(df.season == y) & (df.decision_line >= THRESHOLD)],
                                       "decision_line") for y in sorted(df.season.unique())}}
    h = res["holdout_2024_25"]["rule_first_total_ge_60"]
    res["ships"] = bool(h.get("n", 0) >= SHIP_HOLDOUT_MIN_N and (h.get("win_pct") or 0) > SHIP_WIN_PCT
                        and (h.get("clv_pts") or 0) >= 0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bowl_high_total_under_summary.json").write_text(json.dumps(res, indent=2))
    df.to_csv(OUT / "bowl_high_total_under_games.csv", index=False)
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
