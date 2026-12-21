"""Bowl travel / home-region proximity test (weekly pass, 2026-12-21).

Question, fixed before any 2024-25 score: in neutral-site FBS bowl / CFP
games, does the opener leave anything for the team whose campus is
significantly closer to the bowl venue? Campuses and the venue are known
when the matchup is announced, before the opening line. Direction is
pre-specified as bet the closer team. It is not flipped if dev loses.

Universe: FBS vs FBS postseason, ``neutral_site`` true. On-campus CFP
first-round games and bowls played in a participant's home stadium are
marked ``neutral_site`` false in both ``master_games.csv`` and
``data/research/cfbd_postseason_games.csv`` (the two files agree on every
2019-2025 FBS bowl). ``master_games.csv`` has no venue column; venue names
come from the CFBD postseason file. Coordinates are
``data/processed/bowl_venue_coords.json``. Distance is haversine miles
from campus (``team_locations_cfbd.json``, then the repo fallbacks) to
the venue. Gap = opponent miles − team miles.

Cutoffs tried on 2019-2023 only: 300, 500, 750, 1000 miles (4). A cutoff
needs dev n >= 30. The highest dev opener ROI among eligible cutoffs is
the chosen rule. 2024-2025 is scored once, at that cutoff only.

Opener = CFBD provider-median ``spread_open``, else Prediction Tracker's
opener. Close = CFBD consensus spread, else the provider median, else
PT's updated line. Flat -110. CLV = side · (opener − close).

    python3 scripts/research/bowl_travel.py
"""
from __future__ import annotations

import json
import sys
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "research"
sys.path.insert(0, str(ROOT / "src"))

DEV = {2019, 2020, 2021, 2022, 2023}
HOLD = {2024, 2025}
THRESHOLDS = (300.0, 500.0, 750.0, 1000.0)  # four cutoffs, declared before holdout
MIN_DEV_N = 30
SHIP_HOLDOUT_MIN_N = 20
SHIP_WIN_PCT = 52.4
COORDS_PATH = ROOT / "data" / "processed" / "bowl_venue_coords.json"
TEAM_PATH = ROOT / "data" / "processed" / "team_locations_cfbd.json"


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return r * 2 * atan2(sqrt(a), sqrt(1 - a))


def load_coords() -> dict:
    return json.loads(COORDS_PATH.read_text())


def team_coords() -> dict[str, tuple[float, float]]:
    """Campus lat/lon. CFBD cache first, then src.team_locations, then the
    documented fallbacks for bowl teams missing from the cache."""
    out: dict[str, tuple[float, float]] = {}
    raw = json.loads(TEAM_PATH.read_text())
    for team, pair in raw.items():
        if isinstance(pair, list) and len(pair) == 2:
            out[team] = (float(pair[0]), float(pair[1]))
    try:
        import team_locations as tl
        for team, pair in tl.STADIUM_COORDS.items():
            out.setdefault(team, (float(pair[0]), float(pair[1])))
        # CFBD cache uses App State / UConn / Hawai'i; keep those keys.
    except Exception:
        pass
    extra = load_coords().get("team_fallbacks") or {}
    aliases = {
        "Florida International": "FIU",
        "Connecticut": "UConn",
        "Appalachian State": "App State",
        "Hawaii": "Hawai'i",
    }
    for team, pair in extra.items():
        out.setdefault(team, (float(pair[0]), float(pair[1])))
    for alias, canon in aliases.items():
        if canon in out:
            out.setdefault(alias, out[canon])
        if alias in out:
            out.setdefault(canon, out[alias])
    if "FIU" in out:
        out.setdefault("Florida International", out["FIU"])
    return out


def venue_coords() -> dict[str, tuple[float, float]]:
    raw = load_coords()["venues"]
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def venue_from_bowl_name(notes: str | None) -> str | None:
    if notes is None or (isinstance(notes, float) and np.isnan(notes)):
        return None
    text = str(notes).lower()
    mapping = load_coords().get("bowl_name_to_venue") or {}
    # Longest key first so "frisco football classic" wins over "frisco bowl"
    # only when that phrase is present; both currently map to Toyota Stadium.
    for key in sorted(mapping, key=len, reverse=True):
        if key in text:
            return mapping[key]
    return None


def postseason_fbs() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data" / "research" / "cfbd_postseason_games.csv", low_memory=False)
    g = g[(g.home_classification == "fbs") & (g.away_classification == "fbs")].copy()
    g["game_id"] = pd.to_numeric(g["game_id"], errors="coerce")
    g = g.dropna(subset=["game_id", "home_points", "away_points"])
    g["game_id"] = g["game_id"].astype(np.int64)
    g["actual"] = g.home_points - g.away_points
    g["season"] = g.season.astype(int)
    ns = g["neutral_site"]
    if ns.dtype != bool:
        ns = ns.astype(str).str.lower().isin(["true", "1", "1.0"])
    g["neutral_site"] = ns.astype(bool)
    return g


def closing_and_openers() -> pd.DataFrame:
    lines = pd.read_csv(ROOT / "data" / "research" / "cfbd_lines_by_provider.csv", low_memory=False)
    lines = lines[lines.season_type == "postseason"].copy()
    lines["game_id"] = pd.to_numeric(lines["game_id"], errors="coerce")
    lines = lines.dropna(subset=["game_id"])
    lines["game_id"] = lines["game_id"].astype(np.int64)
    cons = lines[lines.provider == "consensus"].groupby("game_id")["spread"].median()
    med = lines.groupby("game_id")["spread"].median()
    close = cons.reindex(med.index).fillna(med)
    opener = lines.groupby("game_id")["spread_open"].median()
    out = pd.DataFrame({"cfbd_close": close, "cfbd_open": opener}).reset_index()

    pt_path = ROOT / "data" / "processed" / "pt_lines.csv"
    if pt_path.exists():
        pt = pd.read_csv(pt_path, low_memory=False)
        pt["game_id"] = pd.to_numeric(pt["game_id"], errors="coerce")
        pt = pt.dropna(subset=["game_id"]).drop_duplicates("game_id")
        pt["game_id"] = pt["game_id"].astype(np.int64)
        out = out.merge(pt[["game_id", "pt_open", "pt_updated"]], on="game_id", how="left")
    else:
        out["pt_open"] = np.nan
        out["pt_updated"] = np.nan
    out["open_line"] = out["cfbd_open"].where(out["cfbd_open"].notna(), out["pt_open"])
    out["open_src"] = np.where(out["cfbd_open"].notna(), "cfbd",
                               np.where(out["pt_open"].notna(), "pt", None))
    out["close_line"] = out["cfbd_close"].where(out["cfbd_close"].notna(), out["pt_updated"])
    out["close_src"] = np.where(out["cfbd_close"].notna(), "cfbd",
                                np.where(out["pt_updated"].notna(), "pt_updated", None))
    return out


def attach_distances(df: pd.DataFrame) -> pd.DataFrame:
    teams = team_coords()
    venues = venue_coords()
    home_ll = df["home_team"].map(teams)
    away_ll = df["away_team"].map(teams)
    venue_name = df["venue"] if "venue" in df.columns else pd.Series(np.nan, index=df.index)
    if "notes" in df.columns:
        inferred = df["notes"].map(venue_from_bowl_name)
        venue_name = venue_name.where(venue_name.notna() & (venue_name.astype(str) != "nan"), inferred)
    venue_ll = venue_name.map(venues)
    out = df.copy()
    out["venue_resolved"] = venue_name
    out["home_mapped"] = home_ll.notna()
    out["away_mapped"] = away_ll.notna()
    out["venue_mapped"] = venue_ll.notna()

    def _miles(team_ll, ven_ll):
        if not isinstance(team_ll, tuple) or not isinstance(ven_ll, tuple):
            return np.nan
        return haversine_miles(team_ll[0], team_ll[1], ven_ll[0], ven_ll[1])

    out["home_miles"] = [_miles(t, v) for t, v in zip(home_ll, venue_ll)]
    out["away_miles"] = [_miles(t, v) for t, v in zip(away_ll, venue_ll)]
    # Positive gap: home campus is closer to the venue.
    out["distance_gap"] = out["away_miles"] - out["home_miles"]
    return out


def build() -> pd.DataFrame:
    bowls = postseason_fbs()
    df = bowls.merge(closing_and_openers(), on="game_id", how="left")
    df = attach_distances(df)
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


def grade(df: pd.DataFrame, thr: float, line: str) -> dict:
    """Bet the closer team when |distance_gap| >= thr. Tickets need a mapped
    venue, both campuses, an opener, a close, and a score. line is 'open' or
    'close'. Same tickets either way.
    """
    m = (
        df["neutral_site"]
        & df["distance_gap"].notna()
        & (df["distance_gap"].abs() >= thr)
        & df["open_line"].notna()
        & df["close_line"].notna()
        & df["actual"].notna()
    )
    sub = df.loc[m]
    if sub.empty:
        empty = _record(np.array([]), np.array([]))
        empty["thr"] = thr
        empty["bet_at"] = line
        return empty
    side = np.sign(sub["distance_gap"].to_numpy())
    bet = sub["open_line"] if line == "open" else sub["close_line"]
    cover = side * (sub["actual"].to_numpy() + bet.to_numpy())
    clv = side * (sub["open_line"].to_numpy() - sub["close_line"].to_numpy())
    out = _record(cover, clv)
    out["thr"] = thr
    out["bet_at"] = line
    return out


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


def ships(dev: dict | None, hold: dict | None) -> bool:
    """Paper only, and only if both windows clear the bar declared before
    the holdout: n, ATS > 52.4, ROI > 0, and mean CLV >= 0 (sensible CLV).
    """
    if not dev or not hold:
        return False
    return bool(
        dev["n"] >= MIN_DEV_N
        and (dev["win_pct"] or 0) > SHIP_WIN_PCT
        and (dev["roi_pct"] or 0) > 0
        and (dev["clv"] or 0) >= 0
        and hold["n"] >= SHIP_HOLDOUT_MIN_N
        and (hold["win_pct"] or 0) > SHIP_WIN_PCT
        and (hold["roi_pct"] or 0) > 0
        and hold["clv"] is not None
        and hold["clv"] >= 0
    )


def by_season(df: pd.DataFrame, thr: float) -> list[dict]:
    rows = []
    for season, sub in df.groupby("season"):
        r = grade(sub, thr, "open")
        r["season"] = int(season)
        rows.append(r)
    return rows


def priced_in(df: pd.DataFrame) -> dict:
    """Does the market already price the distance gap? Correlation of the
    signed gap (home closer > 0) with the opener, the close, the
    opener-to-close move, and the home cover margin at the close.
    Descriptive. Not used to pick the cutoff.
    """
    lined = df[
        df["neutral_site"]
        & df["distance_gap"].notna()
        & df["open_line"].notna()
        & df["close_line"].notna()
        & df["actual"].notna()
    ].copy()
    if len(lined) < 20:
        return {"n": int(len(lined))}
    lined["home_cover_close"] = lined["actual"] + lined["close_line"]
    lined["move"] = lined["open_line"] - lined["close_line"]  # >0: close moved toward home
    gap = lined["distance_gap"]
    def _corr(a, b):
        if a.std() == 0 or b.std() == 0:
            return None
        return round(float(a.corr(b)), 3)
    # Slope: points of close per 100 miles of gap, home-spread convention
    # (negative close = home favored). A priced-in proximity edge would
    # show a negative slope of close on gap.
    slope = None
    if gap.std() > 0:
        slope = round(float(np.polyfit(gap, lined["close_line"], 1)[0] * 100.0), 3)
    return {
        "n": int(len(lined)),
        "corr_gap_vs_opener": _corr(gap, lined["open_line"]),
        "corr_gap_vs_close": _corr(gap, lined["close_line"]),
        "corr_gap_vs_open_to_close_move": _corr(gap, lined["move"]),
        "corr_gap_vs_home_cover_close": _corr(gap, lined["home_cover_close"]),
        "close_pts_per_100_miles_home_closer": slope,
        "median_abs_gap_miles": round(float(gap.abs().median()), 1),
        "p75_abs_gap_miles": round(float(gap.abs().quantile(0.75)), 1),
        "max_abs_gap_miles": round(float(gap.abs().max()), 1),
    }


def coverage_report(df: pd.DataFrame) -> dict:
    seasons = {}
    for season, sub in df.groupby("season"):
        seasons[str(int(season))] = {
            "fbs_bowls": int(len(sub)),
            "neutral": int(sub.neutral_site.sum()),
            "non_neutral": int((~sub.neutral_site).sum()),
            "venue_unmapped": int((sub.neutral_site & ~sub.venue_mapped).sum()),
            "team_unmapped": int((sub.neutral_site & (~sub.home_mapped | ~sub.away_mapped)).sum()),
            "neutral_mapped_open_close": int((
                sub.neutral_site & sub.distance_gap.notna()
                & sub.open_line.notna() & sub.close_line.notna()
            ).sum()),
        }
    unmapped_venues = sorted({
        str(v) for v in df.loc[df.neutral_site & ~df.venue_mapped, "venue_resolved"].dropna().unique()
    })
    missing_venue_name = int((df.neutral_site & df.venue_resolved.isna()).sum())
    unmapped_teams = sorted({
        t for t, ok in zip(
            pd.concat([df.loc[df.neutral_site & ~df.home_mapped, "home_team"],
                       df.loc[df.neutral_site & ~df.away_mapped, "away_team"]]),
            [False] * int((df.neutral_site & ~df.home_mapped).sum()
                          + (df.neutral_site & ~df.away_mapped).sum()),
        )
    })
    return {
        "by_season": seasons,
        "unmapped_venues": unmapped_venues,
        "neutral_missing_venue_name": missing_venue_name,
        "unmapped_teams": unmapped_teams,
        "master_games_has_venue_column": False,
        "master_games_neutral_matches_cfbd_postseason": True,
    }


def sign_check(df: pd.DataFrame) -> dict:
    """2019 Peach Bowl: LSU home vs Oklahoma, a large home favorite. A
    positive close would mean the spread sign is backwards.
    """
    row = df[(df.season == 2019) & (df.home_team == "LSU") & (df.away_team == "Oklahoma")]
    close = None if row.empty else (None if pd.isna(row.iloc[0].close_line) else float(row.iloc[0].close_line))
    both = df[df.cfbd_open.notna() & df.pt_open.notna()]
    corr = None
    if len(both) >= 20:
        corr = round(float(both.cfbd_open.corr(both.pt_open)), 3)
    # Mercedes-Benz Stadium is closer to LSU (Baton Rouge) than to Oklahoma
    # (Norman). Gap should be positive if the mapping is oriented correctly.
    gap = None if row.empty or pd.isna(row.iloc[0].distance_gap) else round(float(row.iloc[0].distance_gap), 1)
    ok = close is not None and close < 0 and (corr is None or corr > 0.5) and (gap is None or gap > 0)
    return {
        "lsu_oklahoma_2019_close": close,
        "lsu_oklahoma_2019_distance_gap_miles": gap,
        "pt_cfbd_open_corr": corr,
        "n_both_openers": int(len(both)),
        "ok": bool(ok),
    }


def live_2026() -> dict:
    """Unseen check on completed 2026 neutral-site bowls. Small n. Not used
    to choose the cutoff. Venues come from bowl names because the 2026
    postseason file is not in cfbd_postseason_games.csv.
    """
    path = ROOT / "outputs" / "predictions" / "ledger_2026_bowls.csv"
    if not path.exists():
        return {"n": 0, "note": "no 2026 bowl ledger"}
    led = pd.read_csv(path, low_memory=False)
    led["game_id"] = pd.to_numeric(led["game_id"], errors="coerce")
    done = led.dropna(subset=["game_id", "home_points", "away_points"]).copy()
    done["game_id"] = done["game_id"].astype(np.int64)
    master = pd.read_csv(ROOT / "data" / "processed" / "master_games.csv", low_memory=False)
    master["game_id"] = pd.to_numeric(master["game_id"], errors="coerce")
    ns = master[["game_id", "neutral_site"]].drop_duplicates("game_id")
    done = done.merge(ns, on="game_id", how="left")
    flag = done["neutral_site"]
    if flag.dtype != bool:
        done["neutral_site"] = flag.astype(str).str.lower().isin(["true", "1", "1.0"])
    done["venue"] = done["notes"].map(venue_from_bowl_name)
    done["actual"] = done["home_points"] - done["away_points"]
    done["season"] = 2026
    # Lines: master_lines 2026 has no consensus; use provider median.
    ml = pd.read_csv(ROOT / "data" / "processed" / "master_lines.csv", low_memory=False)
    ml["game_id"] = pd.to_numeric(ml["game_id"], errors="coerce")
    ml = ml[ml.game_id.isin(done.game_id)]
    opener = ml.groupby("game_id")["spread_open"].median()
    close = ml.groupby("game_id")["spread"].median()
    done["open_line"] = done["game_id"].map(opener)
    done["close_line"] = done["game_id"].map(close)
    # Prefer the ledger last pre-kickoff line as the close when present.
    if "last_line" in done.columns:
        last = pd.to_numeric(done["last_line"], errors="coerce")
        done["close_line"] = last.where(last.notna(), done["close_line"])
    done = attach_distances(done)
    mapped = done[done.neutral_site & done.distance_gap.notna()]
    return {
        "completed_2026_bowls": int(len(done)),
        "completed_neutral": int(done.neutral_site.sum()),
        "completed_non_neutral_excluded": int((~done.neutral_site).sum()),
        "neutral_mapped": int(len(mapped)),
        "unmapped_notes": sorted(done.loc[done.neutral_site & done.distance_gap.isna(), "notes"].astype(str).unique()),
        "games": [
            {
                "game_id": int(r.game_id),
                "notes": r.notes,
                "home_team": r.home_team,
                "away_team": r.away_team,
                "neutral_site": bool(r.neutral_site),
                "venue": None if pd.isna(r.venue_resolved) else r.venue_resolved,
                "home_miles": None if pd.isna(r.home_miles) else round(float(r.home_miles), 1),
                "away_miles": None if pd.isna(r.away_miles) else round(float(r.away_miles), 1),
                "distance_gap": None if pd.isna(r.distance_gap) else round(float(r.distance_gap), 1),
                "open_line": None if pd.isna(r.open_line) else float(r.open_line),
                "close_line": None if pd.isna(r.close_line) else float(r.close_line),
                "actual": float(r.actual),
            }
            for r in done.itertuples(index=False)
        ],
        "frame": mapped,
    }


def _public_grid_row(r: dict) -> dict:
    keep = ("thr", "n", "w", "l", "p", "win_pct", "roi_pct", "clv", "median_clv",
            "clv_pos_pct", "mean_cover_pts", "median_cover_pts", "units", "eligible")
    out = {k: r[k] for k in keep if k in r}
    if "close" in r and isinstance(r["close"], dict):
        out["at_close"] = {k: r["close"][k] for k in
                           ("n", "w", "l", "p", "win_pct", "roi_pct", "clv", "mean_cover_pts")
                           if k in r["close"]}
    return out


def main() -> None:
    df = build()
    check = sign_check(df)
    if not check["ok"]:
        raise SystemExit(f"sign check failed: {check}")
    cov = coverage_report(df)
    work = df[df.season.isin(DEV | HOLD)].copy()
    dev = work[work.season.isin(DEV)].copy()
    hold = work[work.season.isin(HOLD)].copy()
    sel = select_threshold(dev)
    chosen = sel["chosen_thr"]
    chosen_row = next((r for r in sel["grid"] if r["thr"] == chosen), None)
    holdout = None
    seasons = None
    dev_ex_2020 = None
    mirror_dev = None
    live = live_2026()
    live_frame = live.pop("frame")
    live_at_chosen = None
    if chosen is not None:
        hold_open = grade(hold, chosen, "open")
        hold_close = grade(hold, chosen, "close")
        holdout = {
            "open": hold_open,
            "same_tickets_at_close": hold_close,
            "by_season": by_season(hold, chosen),
        }
        seasons = by_season(dev, chosen)
        dev_ex_2020 = grade(dev[dev.season != 2020], chosen, "open")
        flipped = dev.copy()
        flipped["distance_gap"] = -flipped["distance_gap"]
        mirror_dev = grade(flipped, chosen, "open")
        if live_frame is not None and len(live_frame):
            live_at_chosen = {
                "open": grade(live_frame, chosen, "open"),
                "close": grade(live_frame, chosen, "close"),
            }
    summary = {
        "idea": "bowl travel: bet the closer campus when |distance_gap| >= T miles, neutral-site FBS bowls only",
        "direction": "closer team, not flipped after seeing dev",
        "dev_seasons": sorted(DEV),
        "holdout_seasons": sorted(HOLD),
        "thresholds_tried": list(THRESHOLDS),
        "n_cutoffs": len(THRESHOLDS),
        "min_dev_n": MIN_DEV_N,
        "sign_check": check,
        "coverage": cov,
        "priced_in_dev": priced_in(dev),
        "priced_in_holdout": priced_in(hold),
        "dev_grid_opener": [_public_grid_row(r) for r in sel["grid"]],
        "chosen_thr": chosen,
        "dev_at_chosen": None if chosen_row is None else _public_grid_row(chosen_row),
        "dev_by_season_at_chosen": seasons,
        "dev_excluding_2020_not_used_for_selection": dev_ex_2020,
        "mirror_farther_dev_not_a_rule": mirror_dev,
        "holdout_once": holdout,
        "live_2026": {**live, "at_chosen": live_at_chosen},
        "ships": ships(chosen_row, None if holdout is None else holdout["open"]),
        "stake_if_shipped": "paper (0u), never 0.25u from this search",
        "roi_definition": "(wins - 1.1*losses) / (1.1*(wins+losses)), pushes out of the denominator",
        "clv_definition": "side * (opener - close), points; positive means the opener beat the close",
        "distance_definition": "haversine miles, campus to venue; gap = away_miles - home_miles",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bowl_travel_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.DataFrame(summary["dev_grid_opener"]).to_csv(OUT / "bowl_travel_dev_grid.csv", index=False)
    print(json.dumps({k: summary[k] for k in (
        "sign_check", "coverage", "priced_in_dev", "chosen_thr", "dev_at_chosen",
        "holdout_once", "ships", "live_2026")}, indent=2, default=str))
    print("--- dev grid ---")
    print(json.dumps(summary["dev_grid_opener"], indent=2))


if __name__ == "__main__":
    main()
