"""Bowl spread line-movement test (weekly pass, 2026-12-14).

Question, fixed before any 2024-25 score: in FBS bowl / CFP games, does the
move from the opening spread to Prediction Tracker's midweek spread leave
a price at that midweek number? The bowl module found that opener-to-close
moves point the same way as QB and coaching news, and that the close still
does not fully price that news. This test bets WITH that move. It is not
the regular-season "line moved toward the model" filter, and it does not
use the bowl-adjustment features.

Direction is pre-specified as follow. It is not flipped if dev loses.
Cutoffs tried on dev 2019-2023 only: 1, 2, 3, 4 points (4). A cutoff needs
dev n >= 30. The highest dev ROI at the midweek line is the chosen rule.
2024-2025 is scored once, at that cutoff only.

Decision line = PT midweek. Move = PT open - PT midweek, in the repo's
home-spread convention (negative = home favored). Follow means the side
the midweek number moved toward. Close for CLV and for the same-ticket
close grade = CFBD consensus spread, else the provider median, else PT's
updated line. CLV = side * (midweek - close). ROI at flat -110.

    python scripts/research/bowl_line_move.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "research"
DEV = {2019, 2020, 2021, 2022, 2023}
HOLD = {2024, 2025}
THRESHOLDS = (1.0, 2.0, 3.0, 4.0)  # four cutoffs, declared before holdout
MIN_DEV_N = 30
SHIP_HOLDOUT_MIN_N = 20
SHIP_WIN_PCT = 52.4


def postseason_fbs() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data" / "research" / "cfbd_postseason_games.csv", low_memory=False)
    g = g[(g.home_classification == "fbs") & (g.away_classification == "fbs")].copy()
    g["game_id"] = pd.to_numeric(g["game_id"], errors="coerce")
    g = g.dropna(subset=["game_id", "home_points", "away_points"])
    g["game_id"] = g["game_id"].astype(np.int64)
    g["actual"] = g.home_points - g.away_points
    g["season"] = g.season.astype(int)
    return g


def cfbd_close() -> pd.DataFrame:
    lines = pd.read_csv(ROOT / "data" / "research" / "cfbd_lines_by_provider.csv", low_memory=False)
    lines = lines[lines.season_type == "postseason"].copy()
    lines["game_id"] = pd.to_numeric(lines["game_id"], errors="coerce")
    lines = lines.dropna(subset=["game_id"])
    lines["game_id"] = lines["game_id"].astype(np.int64)
    cons = lines[lines.provider == "consensus"].groupby("game_id")["spread"].median()
    med = lines.groupby("game_id")["spread"].median()
    close = cons.reindex(med.index).fillna(med)
    return pd.DataFrame({"cfbd_close": close}).reset_index()


def build() -> pd.DataFrame:
    bowls = postseason_fbs()
    pt = pd.read_csv(ROOT / "data" / "processed" / "pt_lines.csv", low_memory=False)
    pt["game_id"] = pd.to_numeric(pt["game_id"], errors="coerce")
    pt = pt.dropna(subset=["game_id"]).drop_duplicates("game_id")
    pt["game_id"] = pt["game_id"].astype(np.int64)
    df = bowls.merge(pt[["game_id", "pt_open", "pt_midweek", "pt_updated"]], on="game_id", how="left")
    df = df.merge(cfbd_close(), on="game_id", how="left")
    lines = pd.read_csv(ROOT / "data" / "research" / "cfbd_lines_by_provider.csv", low_memory=False)
    lines = lines[lines.season_type == "postseason"].copy()
    lines["game_id"] = pd.to_numeric(lines["game_id"], errors="coerce").astype("Int64")
    opens = lines.groupby("game_id")[["spread_open", "over_under"]].median().reset_index()
    opens["game_id"] = opens["game_id"].astype(np.int64)
    df = df.merge(opens, on="game_id", how="left")
    # Same guard as the live flag: drop PT "spreads" that are really a total
    # or a stray value (src/bowl_line_move.py). No 2019-2025 bowl is affected.
    # Load by path: this script has the same module name.
    spec = importlib.util.spec_from_file_location(
        "live_bowl_line_move", ROOT / "src" / "bowl_line_move.py")
    live_rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live_rule)
    cleaned = live_rule.clean_market_lines(df)
    df["pt_open"] = cleaned["pt_open"]
    df["pt_midweek"] = cleaned["pt_midweek"]
    df["close_line"] = df["cfbd_close"].where(df["cfbd_close"].notna(), df["pt_updated"])
    df["close_src"] = np.where(df["cfbd_close"].notna(), "cfbd",
                               np.where(df["pt_updated"].notna(), "pt_updated", None))
    df["move"] = df["pt_open"] - df["pt_midweek"]  # >0: midweek moved toward home
    return df


def _record(cover: np.ndarray, clv: np.ndarray) -> dict:
    w = int((cover > 0).sum())
    l = int((cover < 0).sum())
    p = int((cover == 0).sum())
    decided = w + l
    units = w - 1.1 * l
    return {
        "n": int(len(cover)),
        "w": w,
        "l": l,
        "p": p,
        "win_pct": round(100.0 * w / decided, 2) if decided else None,
        "roi_pct": round(100.0 * units / (1.1 * decided), 2) if decided else None,
        "mean_cover_pts": round(float(cover.mean()), 3) if len(cover) else None,
        "median_cover_pts": round(float(np.median(cover)), 3) if len(cover) else None,
        "clv": round(float(np.mean(clv)), 3) if len(clv) else None,
        "median_clv": round(float(np.median(clv)), 3) if len(clv) else None,
        "clv_pos_pct": round(100.0 * float(np.mean(clv > 0)), 1) if len(clv) else None,
        "units": round(float(units), 2),
    }


def grade(df: pd.DataFrame, thr: float) -> dict:
    """Follow the open-to-midweek move. Tickets need both PT lines and a close.
    The bet is graded at the midweek number. CLV uses the close. The same
    tickets graded at the close are returned under 'at_close' and are not a
    second rule.
    """
    m = (df["move"].abs() >= thr) & df["pt_midweek"].notna() & df["close_line"].notna() & df["actual"].notna()
    sub = df.loc[m]
    if sub.empty:
        empty = _record(np.array([]), np.array([]))
        empty["thr"] = thr
        empty["at_close"] = empty.copy()
        return empty
    side = np.sign(sub["move"].to_numpy())
    cover = side * (sub["actual"].to_numpy() + sub["pt_midweek"].to_numpy())
    clv = side * (sub["pt_midweek"].to_numpy() - sub["close_line"].to_numpy())
    out = _record(cover, clv)
    out["thr"] = thr
    close_cover = side * (sub["actual"].to_numpy() + sub["close_line"].to_numpy())
    out["at_close"] = _record(close_cover, clv)
    out["at_close"]["thr"] = thr
    return out


def select_threshold(dev: pd.DataFrame) -> dict:
    rows = []
    for t in THRESHOLDS:
        r = grade(dev, t)
        r["eligible"] = r["n"] >= MIN_DEV_N
        rows.append(r)
    eligible = [r for r in rows if r["eligible"]]
    chosen = None
    if eligible:
        eligible.sort(key=lambda r: (r["roi_pct"], r["n"], -r["thr"]), reverse=True)
        chosen = eligible[0]["thr"]
    return {"grid": rows, "chosen_thr": chosen, "n_cutoffs": len(THRESHOLDS), "min_dev_n": MIN_DEV_N}


def ships(dev: dict | None, hold: dict | None) -> bool:
    """Paper only, and only if both windows clear the bar. Dev CLV must be
    strictly positive. Holdout CLV must be strictly positive too: a close
    bet with structural CLV of 0 is not this rule. Four cutoffs were tried,
    so a pass is still paper, never 0.25u.
    """
    if not dev or not hold:
        return False
    return bool(
        dev["n"] >= MIN_DEV_N
        and (dev["win_pct"] or 0) > SHIP_WIN_PCT
        and (dev["roi_pct"] or 0) > 0
        and (dev["clv"] or 0) > 0
        and hold["n"] >= SHIP_HOLDOUT_MIN_N
        and (hold["win_pct"] or 0) > SHIP_WIN_PCT
        and (hold["roi_pct"] or 0) > 0
        and (hold["clv"] or 0) > 0
    )


def by_season(df: pd.DataFrame, thr: float) -> list[dict]:
    rows = []
    for season, sub in df.groupby("season"):
        r = grade(sub, thr)
        r["season"] = int(season)
        rows.append(r)
    return rows


def sign_check(df: pd.DataFrame) -> dict:
    """2019 Peach Bowl: LSU home vs Oklahoma, a large home favorite. A
    positive close, open, or midweek would mean the spread sign is backwards.
    """
    row = df[(df.season == 2019) & (df.home_team == "LSU") & (df.away_team == "Oklahoma")]
    if row.empty:
        return {"ok": False, "reason": "2019 Peach Bowl missing"}
    r = row.iloc[0]
    close = None if pd.isna(r.close_line) else float(r.close_line)
    opened = None if pd.isna(r.pt_open) else float(r.pt_open)
    mid = None if pd.isna(r.pt_midweek) else float(r.pt_midweek)
    ok = close is not None and close < 0 and opened is not None and opened < 0 and mid is not None and mid < 0
    return {"lsu_oklahoma_2019_close": close, "pt_open": opened, "pt_midweek": mid, "ok": bool(ok)}


def _public_row(r: dict) -> dict:
    """Drop the nested close grade from the grid print, keep it one level down."""
    keep = ("season", "thr", "n", "w", "l", "p", "win_pct", "roi_pct", "clv", "median_clv",
            "clv_pos_pct", "mean_cover_pts", "median_cover_pts", "units", "eligible")
    out = {k: r[k] for k in keep if k in r}
    if "at_close" in r and isinstance(r["at_close"], dict):
        out["at_close"] = {k: r["at_close"][k] for k in
                           ("n", "w", "l", "p", "win_pct", "roi_pct", "clv", "median_clv",
                            "mean_cover_pts", "median_cover_pts")
                           if k in r["at_close"]}
    return out


def main() -> None:
    df = build()
    check = sign_check(df)
    if not check["ok"]:
        raise SystemExit(f"spread sign check failed: {check}")
    dev = df[df.season.isin(DEV)].copy()
    hold = df[df.season.isin(HOLD)].copy()
    lined = dev[dev.pt_open.notna() & dev.pt_midweek.notna() & dev.close_line.notna()]
    move = lined["move"]
    sel = select_threshold(dev)
    chosen = sel["chosen_thr"]
    chosen_row = next((r for r in sel["grid"] if r["thr"] == chosen), None)
    holdout = None
    dev_ex_2020 = None
    seasons = None
    mirror_dev = None
    if chosen is not None:
        # One holdout score. No other threshold is graded on 2024-25.
        hold_row = grade(hold, chosen)
        holdout = {
            "midweek": _public_row(hold_row),
            "same_tickets_at_close": hold_row["at_close"],
            "by_season": [_public_row(r) for r in by_season(hold, chosen)],
        }
        dev_ex_2020 = _public_row(grade(dev[dev.season != 2020], chosen))
        seasons = [_public_row(r) for r in by_season(dev, chosen)]
        # Mirror (fade the move) on dev only. Not a candidate. Not scored
        # on the holdout as its own rule; it is the complement of the
        # pre-specified side.
        flipped = dev.copy()
        flipped["move"] = -flipped["move"]
        mirror_dev = _public_row(grade(flipped, chosen))
    bowl_path = ROOT / "outputs" / "predictions" / "ledger_2026_bowls.csv"
    live_note = {"completed_2026_bowls": 0, "graded": False,
                 "reason": "no 2026 bowl has a final score, so this rule has no live check"}
    if bowl_path.exists():
        bowls = pd.read_csv(bowl_path, low_memory=False)
        if "home_points" in bowls.columns:
            done = bowls.dropna(subset=["home_points", "away_points"])
            live_note["completed_2026_bowls"] = int(len(done))
            live_note["rows_on_board"] = int(len(bowls))
    summary = {
        "idea": "bowl spread line movement: follow the PT open-to-midweek move when |move| >= T, bet at the midweek line",
        "direction": "with the move, not flipped after seeing dev",
        "n_cutoffs": len(THRESHOLDS),
        "thresholds_tried": list(THRESHOLDS),
        "min_dev_n": MIN_DEV_N,
        "dev_seasons": sorted(DEV),
        "holdout_seasons": sorted(HOLD),
        "sign_check": check,
        "coverage": {
            "fbs_bowls": int(len(df)),
            "dev_with_open_midweek_close": int(len(lined)),
            "hold_with_open_midweek_close": int((hold.pt_open.notna() & hold.pt_midweek.notna() & hold.close_line.notna()).sum()),
            "dev_abs_move": {
                "median": None if move.empty else round(float(move.abs().median()), 2),
                "p75": None if move.empty else round(float(move.abs().quantile(0.75)), 2),
                "share_zero": None if move.empty else round(float((move == 0).mean()), 3),
            },
            "close_source_dev": lined["close_src"].value_counts().to_dict() if len(lined) else {},
        },
        "dev_grid_midweek": [_public_row(r) for r in sel["grid"]],
        "chosen_thr": chosen,
        "dev_at_chosen": None if chosen_row is None else _public_row(chosen_row),
        "dev_by_season_at_chosen": seasons,
        "dev_excluding_2020_not_used_for_selection": dev_ex_2020,
        "mirror_fade_dev_not_a_rule": mirror_dev,
        "holdout_once": holdout,
        "live_2026": live_note,
        "ships": ships(chosen_row, None if holdout is None else grade(hold, chosen)),
        "stake_if_shipped": "paper (0u), never 0.25u from this search",
        "roi_definition": "(wins - 1.1*losses) / (1.1*(wins+losses)), pushes out of the denominator",
        "clv_definition": "side * (pt_midweek - close), points; positive means the midweek number beat the close",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bowl_line_move_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(summary["dev_grid_midweek"]).to_csv(OUT / "bowl_line_move_dev_grid.csv", index=False)
    print(json.dumps({k: summary[k] for k in (
        "sign_check", "coverage", "chosen_thr", "dev_at_chosen", "holdout_once",
        "dev_excluding_2020_not_used_for_selection", "mirror_fade_dev_not_a_rule",
        "ships", "live_2026")}, indent=2))
    print("--- dev grid ---")
    print(json.dumps(summary["dev_grid_midweek"], indent=2))


if __name__ == "__main__":
    main()
