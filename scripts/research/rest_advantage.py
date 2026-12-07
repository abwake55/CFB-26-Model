"""Bowl rest-advantage test.

Hypothesis (fixed before any 2024-25 score): in FBS bowl / CFP games the
closing line does not fully price calendar rest. Bet the team with more days
since its previous game when the gap is at least T. Rest is public once the
schedule is set, so the decision line is the opener. Direction is
pre-specified as the more-rested side (not flipped if dev is negative).

Thresholds tried on dev 2019-2023 only: 7, 10, 14, 21 days (4 cutoffs).
Eligible if dev n >= 30. Pick the highest dev opener ROI. 2024-2025 is scored
once, for that threshold only.

    python scripts/research/rest_advantage.py

Writes outputs/research/rest_advantage_summary.json and the dev grid.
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
THRESHOLDS = (7, 10, 14, 21)  # four cutoffs, declared before holdout
MIN_DEV_N = 30
# Ship bar is applied by the caller of this file's summary, not by shopping
# holdout. Recorded here so the script and the write-up name the same rule.
SHIP_HOLDOUT_MIN_N = 20
SHIP_WIN_PCT = 52.4


def load_schedule() -> pd.DataFrame:
    """Every game we have a date for. Rest uses the previous kickoff, so FCS
    and regular-season games have to be in the schedule even though we only
    bet FBS bowls."""
    frames = []
    master = ROOT / "data" / "processed" / "master_games.csv"
    if master.exists():
        frames.append(pd.read_csv(master, low_memory=False))
    for path in sorted((ROOT / "data" / "raw").glob("games_*.csv")):
        frames.append(pd.read_csv(path, low_memory=False))
    g = pd.concat(frames, ignore_index=True)
    g["game_id"] = pd.to_numeric(g["game_id"], errors="coerce")
    g = g.dropna(subset=["game_id", "home_team", "away_team", "start_date"])
    g["game_id"] = g["game_id"].astype(np.int64)
    g["start_date"] = pd.to_datetime(g["start_date"], utc=True, errors="coerce")
    g = g.dropna(subset=["start_date"])
    g = g.sort_values("start_date").drop_duplicates("game_id", keep="last")
    return g


def rest_by_team_game(schedule: pd.DataFrame) -> pd.DataFrame:
    """Uncapped days since the team's previous game in the same season.
    Season openers are NaN (no previous kickoff). The production feature caps
    this at 21; this test does not, because bowl layoffs are longer than that.
    """
    home = schedule[["game_id", "season", "home_team", "start_date"]].rename(
        columns={"home_team": "team"})
    away = schedule[["game_id", "season", "away_team", "start_date"]].rename(
        columns={"away_team": "team"})
    flat = pd.concat([home, away], ignore_index=True)
    flat = flat.sort_values(["team", "season", "start_date", "game_id"])
    flat["prev"] = flat.groupby(["team", "season"], sort=False)["start_date"].shift(1)
    flat["rest_days"] = (flat["start_date"] - flat["prev"]).dt.days
    flat.loc[flat["rest_days"] < 0, "rest_days"] = np.nan
    return flat[["game_id", "team", "rest_days"]]


def postseason_fbs() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data" / "research" / "cfbd_postseason_games.csv", low_memory=False)
    g = g[(g.home_classification == "fbs") & (g.away_classification == "fbs")].copy()
    g["game_id"] = pd.to_numeric(g["game_id"], errors="coerce").astype("Int64")
    g = g.dropna(subset=["game_id", "home_points", "away_points"])
    g["game_id"] = g["game_id"].astype(np.int64)
    g["actual"] = g.home_points - g.away_points
    g["season"] = g.season.astype(int)
    return g


def closing_and_openers() -> pd.DataFrame:
    lines = pd.read_csv(ROOT / "data" / "research" / "cfbd_lines_by_provider.csv", low_memory=False)
    lines = lines[lines.season_type == "postseason"].copy()
    lines["game_id"] = pd.to_numeric(lines["game_id"], errors="coerce")
    lines = lines.dropna(subset=["game_id"])
    lines["game_id"] = lines["game_id"].astype(np.int64)
    cons = (lines[lines.provider == "consensus"].groupby("game_id")["spread"].median())
    med = lines.groupby("game_id")["spread"].median()
    close = cons.reindex(med.index).fillna(med)
    opener = lines.groupby("game_id")["spread_open"].median()
    out = pd.DataFrame({"close_line": close, "cfbd_open": opener}).reset_index()

    pt_path = ROOT / "data" / "processed" / "pt_lines.csv"
    if pt_path.exists():
        pt = pd.read_csv(pt_path, low_memory=False)
        pt["game_id"] = pd.to_numeric(pt["game_id"], errors="coerce")
        pt = pt.dropna(subset=["game_id"]).drop_duplicates("game_id")
        pt["game_id"] = pt["game_id"].astype(np.int64)
        out = out.merge(pt[["game_id", "pt_open"]], on="game_id", how="left")
    else:
        out["pt_open"] = np.nan
    # PT market columns are already in the repo's home-spread convention.
    out["open_line"] = out["cfbd_open"].where(out["cfbd_open"].notna(), out["pt_open"])
    out["open_src"] = np.where(out["cfbd_open"].notna(), "cfbd",
                               np.where(out["pt_open"].notna(), "pt", None))
    return out


def build() -> pd.DataFrame:
    bowls = postseason_fbs()
    rest = rest_by_team_game(load_schedule())
    home = rest.rename(columns={"team": "home_team", "rest_days": "home_rest"})
    away = rest.rename(columns={"team": "away_team", "rest_days": "away_rest"})
    df = bowls.merge(home, on=["game_id", "home_team"], how="left")
    df = df.merge(away, on=["game_id", "away_team"], how="left")
    df = df.merge(closing_and_openers(), on="game_id", how="left")
    df["rest_diff"] = df["home_rest"] - df["away_rest"]  # >0 home more rested
    return df


def grade(df: pd.DataFrame, thr: float, line: str) -> dict:
    """Flat -110. line is 'open' or 'close'. Tickets are games with |rest| >= thr
    and both an opener and a close, so opener and close records are the same bets.
    ROI = (w - 1.1*l) / (1.1*(w+l)), pushes excluded from the denominator.
    CLV = side * (opener - close), in points. Positive means the opener beat the close.
    """
    m = (df["rest_diff"].abs() >= thr) & df["open_line"].notna() & df["close_line"].notna() & df["actual"].notna()
    sub = df.loc[m]
    side = np.sign(sub["rest_diff"].to_numpy())
    bet = sub["open_line"] if line == "open" else sub["close_line"]
    cover = side * (sub["actual"].to_numpy() + bet.to_numpy())
    w = int((cover > 0).sum())
    l = int((cover < 0).sum())
    p = int((cover == 0).sum())
    decided = w + l
    units = w - 1.1 * l
    clv = side * (sub["open_line"].to_numpy() - sub["close_line"].to_numpy())
    return {
        "thr": thr,
        "bet_at": line,
        "n": int(m.sum()),
        "w": w,
        "l": l,
        "p": p,
        "win_pct": round(100.0 * w / decided, 2) if decided else None,
        "roi_pct": round(100.0 * units / (1.1 * decided), 2) if decided else None,
        "mean_cover_pts": round(float(cover.mean()), 3) if len(cover) else None,
        "clv": round(float(np.mean(clv)), 3) if len(clv) else None,
        "clv_pos_pct": round(100.0 * float(np.mean(clv > 0)), 1) if len(clv) else None,
        "units": round(float(units), 2),
    }


def select_threshold(dev: pd.DataFrame) -> dict:
    rows = []
    for t in THRESHOLDS:
        r = grade(dev, t, "open")
        r["close"] = grade(dev, t, "close")
        r["eligible"] = r["n"] >= MIN_DEV_N
        rows.append(r)
    eligible = [r for r in rows if r["eligible"]]
    chosen = None
    if eligible:
        # Highest dev opener ROI. Ties: larger sample, then the smaller gap.
        eligible.sort(key=lambda r: (r["roi_pct"], r["n"], -r["thr"]), reverse=True)
        chosen = eligible[0]["thr"]
    return {"grid": rows, "chosen_thr": chosen, "n_cutoffs": len(THRESHOLDS), "min_dev_n": MIN_DEV_N}


def by_season(df: pd.DataFrame, thr: float) -> list[dict]:
    rows = []
    for season, sub in df.groupby("season"):
        r = grade(sub, thr, "open")
        r["season"] = int(season)
        rows.append(r)
    return rows


def championship_rest_gaps(schedule: pd.DataFrame) -> dict:
    """December conference games are championship week. Descriptive only:
    no ATS, so it cannot change the bowl rule."""
    g = schedule[(schedule.season_type == "regular")].copy()
    g = g[g.start_date.dt.month == 12]
    if "conference_game" in g.columns:
        flag = g["conference_game"]
        if flag.dtype != bool:
            flag = flag.astype(str).str.lower().isin(["true", "1", "1.0"])
        g = g[flag]
    # same conference when both are known
    if "home_conference" in g.columns:
        g = g[g.home_conference.notna() & (g.home_conference == g.away_conference)]
    rest = rest_by_team_game(schedule)
    home = rest.rename(columns={"team": "home_team", "rest_days": "home_rest"})
    away = rest.rename(columns={"team": "away_team", "rest_days": "away_rest"})
    g = g.merge(home, on=["game_id", "home_team"], how="left").merge(away, on=["game_id", "away_team"], how="left")
    g["abs_gap"] = (g.home_rest - g.away_rest).abs()
    known = g.dropna(subset=["abs_gap"])
    return {
        "n_december_conference_games": int(len(g)),
        "n_with_rest": int(len(known)),
        "median_abs_rest_gap": None if known.empty else round(float(known.abs_gap.median()), 2),
        "n_gap_ge_7": int((known.abs_gap >= 7).sum()),
        "by_season": {str(int(s)): int((sub.abs_gap >= 7).sum())
                      for s, sub in known.groupby("season")},
    }


def _grade_close_frame(known: pd.DataFrame) -> dict:
    """ATS at the closing spread for an already-filtered ticket frame."""
    if known.empty:
        return {"n": 0, "w": 0, "l": 0, "p": 0, "win_pct": None, "roi_pct": None,
                "clv_vs_close_where_opener_exists": None, "n_with_opener": 0}
    side = np.sign(known["rest_diff"].to_numpy())
    cover = side * (known["actual"].to_numpy() + known["close_line"].to_numpy())
    w, l = int((cover > 0).sum()), int((cover < 0).sum())
    p = int((cover == 0).sum())
    decided = w + l
    units = w - 1.1 * l
    both = known[known["open_line"].notna()]
    clv = None
    if len(both):
        s2 = np.sign(both["rest_diff"].to_numpy())
        clv = round(float(np.mean(s2 * (both["open_line"].to_numpy() - both["close_line"].to_numpy()))), 3)
    return {
        "n": int(len(known)), "w": w, "l": l, "p": p,
        "win_pct": round(100.0 * w / decided, 2) if decided else None,
        "roi_pct": round(100.0 * units / (1.1 * decided), 2) if decided else None,
        "clv_vs_close_where_opener_exists": clv,
        "n_with_opener": int(len(both)),
    }


def live_2026_regular(schedule: pd.DataFrame, thr: float) -> dict:
    """Same cutoff on the 2026 regular-season ledger. Different population
    from bowls. Not used to choose the threshold or to ship. The live slice
    matches the ledger summary (recorded before kickoff)."""
    path = ROOT / "outputs" / "predictions" / "ledger_2026.csv"
    if thr is None or not path.exists():
        return {"n": 0, "note": "no threshold or no ledger"}
    led = pd.read_csv(path, low_memory=False)
    led = led[led["completed"].astype(str).str.lower().isin(["true", "1"])].copy()
    led["game_id"] = pd.to_numeric(led["game_id"], errors="coerce")
    led = led.dropna(subset=["game_id", "actual_margin", "closing_spread"])
    led["game_id"] = led["game_id"].astype(np.int64)
    rest = rest_by_team_game(schedule)
    home = rest.rename(columns={"team": "home_team", "rest_days": "home_rest"})
    away = rest.rename(columns={"team": "away_team", "rest_days": "away_rest"})
    df = led.merge(home, on=["game_id", "home_team"], how="left").merge(
        away, on=["game_id", "away_team"], how="left")
    df["rest_diff"] = df["home_rest"] - df["away_rest"]
    df["actual"] = pd.to_numeric(df["actual_margin"], errors="coerce")
    df["close_line"] = pd.to_numeric(df["closing_spread"], errors="coerce")
    df["open_line"] = pd.to_numeric(df["spread_open"], errors="coerce")
    m = (df["rest_diff"].abs() >= thr) & df["close_line"].notna() & df["actual"].notna()
    known = df.loc[m]
    live = known[known["provenance"] == "live"]
    sp_path = ROOT / "data" / "processed" / "master_sp_ratings.csv"
    fbs = set(pd.read_csv(sp_path)["team"]) if sp_path.exists() else set()
    both = live[live["home_team"].isin(fbs) & live["away_team"].isin(fbs)]
    return {
        "thr": thr,
        "population": "2026 regular-season ledger, |rest gap| >= chosen bowl cutoff. Not bowls.",
        "used_for_selection": False,
        "live_only": _grade_close_frame(live),
        "live_both_teams_in_sp_ratings": _grade_close_frame(both),
        "all_completed_including_replay_and_backfill": _grade_close_frame(known),
    }


def sign_check(df: pd.DataFrame) -> dict:
    """LSU was a large home favorite in the 2019 Peach Bowl. A positive close
    would mean the spread sign is backwards and every ATS number is wrong."""
    row = df[(df.season == 2019) & (df.home_team == "LSU") & (df.away_team == "Oklahoma")]
    close = None if row.empty else (None if pd.isna(row.iloc[0].close_line) else float(row.iloc[0].close_line))
    both = df[df.cfbd_open.notna() & df.pt_open.notna()]
    corr = None
    if len(both) >= 20:
        corr = round(float(both.cfbd_open.corr(both.pt_open)), 3)
    ok = close is not None and close < 0 and (corr is None or corr > 0.5)
    return {"lsu_oklahoma_2019_close": close, "pt_cfbd_open_corr": corr,
            "n_both_openers": int(len(both)), "ok": ok}


def main() -> None:
    df = build()
    check = sign_check(df)
    if not check["ok"]:
        raise SystemExit(f"spread sign check failed: {check}")
    dev = df[df.season.isin(DEV) & df.rest_diff.notna()].copy()
    hold = df[df.season.isin(HOLD) & df.rest_diff.notna()].copy()
    lined = dev[dev.open_line.notna() & dev.close_line.notna()]
    gap = lined["rest_diff"].abs()
    sel = select_threshold(dev)
    chosen = sel["chosen_thr"]
    holdout = None
    dev_ex_2020 = None
    seasons = None
    if chosen is not None:
        # One holdout score. No other threshold is graded on 2024-25.
        holdout = {"open": grade(hold, chosen, "open"), "close": grade(hold, chosen, "close"),
                   "by_season": by_season(hold, chosen)}
        dev_ex_2020 = grade(dev[dev.season != 2020], chosen, "open")
        seasons = by_season(dev, chosen)
    sched = load_schedule()
    summary = {
        "idea": "bowl rest advantage: bet the more-rested side when |home_rest - away_rest| >= T",
        "direction": "more rested side, not flipped after seeing dev",
        "dev_seasons": sorted(DEV),
        "holdout_seasons": sorted(HOLD),
        "thresholds_tried": list(THRESHOLDS),
        "n_cutoffs": len(THRESHOLDS),
        "min_dev_n": MIN_DEV_N,
        "sign_check": check,
        "coverage": {
            "fbs_bowls_with_scores": int(len(df)),
            "dev_with_rest": int(len(dev)),
            "dev_with_rest_open_close": int(len(lined)),
            "hold_with_rest": int(len(hold)),
            "hold_with_rest_open_close": int((hold.open_line.notna() & hold.close_line.notna()).sum()),
            "dev_missing_home_or_away_rest": int(df[df.season.isin(DEV)][["home_rest", "away_rest"]].isna().any(axis=1).sum()),
            "dev_abs_rest_gap": {
                "median": round(float(gap.median()), 2),
                "p75": round(float(gap.quantile(0.75)), 2),
                "max": round(float(gap.max()), 2),
                "n_ge_7": int((gap >= 7).sum()),
                "n_eq_7": int((gap == 7).sum()),
            },
        },
        "dev_grid_opener": sel["grid"],
        "chosen_thr": chosen,
        "dev_by_season_at_chosen": seasons,
        "dev_excluding_2020_not_used_for_selection": dev_ex_2020,
        "holdout_once": holdout,
        "championship_week_rest_gaps_descriptive": championship_rest_gaps(sched),
        "live_2026_regular_season_extra": live_2026_regular(sched, chosen),
        "roi_definition": "(wins - 1.1*losses) / (1.1*(wins+losses)), pushes out of the denominator",
        "clv_definition": "side * (opener - close), points; positive means the opener number was better",
    }
    # Dev promise flag, used by the write-up. Holdout is not consulted here.
    chosen_row = next((r for r in sel["grid"] if r["thr"] == chosen), None)
    summary["dev_opener_roi_positive"] = bool(
        chosen_row and chosen_row["roi_pct"] is not None and chosen_row["roi_pct"] > 0
        and chosen_row["clv"] is not None and chosen_row["clv"] > 0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rest_advantage_summary.json").write_text(json.dumps(summary, indent=2))
    grid_rows = []
    for r in sel["grid"]:
        grid_rows.append({k: r[k] for k in ("thr", "n", "w", "l", "p", "win_pct", "roi_pct", "clv", "mean_cover_pts", "eligible")})
    pd.DataFrame(grid_rows).to_csv(OUT / "rest_advantage_dev_grid.csv", index=False)
    print(json.dumps({k: summary[k] for k in (
        "sign_check", "coverage", "chosen_thr", "dev_opener_roi_positive", "holdout_once",
        "dev_excluding_2020_not_used_for_selection", "championship_week_rest_gaps_descriptive",
        "live_2026_regular_season_extra")}, indent=2))
    print("--- dev grid ---")
    print(json.dumps(sel["grid"], indent=2))


if __name__ == "__main__":
    main()
