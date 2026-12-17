"""Paper bowl signal: follow a 2-point opener-to-midweek spread move.

The threshold is frozen in models/bowl_line_move.json. It was chosen on
2019-2023 only; 2024-2025 was scored once. Stake is 0. The backtest is
scripts/research/bowl_line_move.py.

Prediction Tracker's market columns sometimes hold something that is not a
spread: the game total (2026 San Juan Bowl, lineopen 54.5) or a stray value
(2026 Pinstripe Bowl, linemidweek -42). ``clean_market_lines`` rejects those
before the move is computed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULE_PATH = ROOT / "models" / "bowl_line_move.json"

# A PT market "spread" at least this big is checked against the total and the
# other lines. Real spreads this large exist (mismatch games), so size alone
# does not reject a value.
SUSPECT_SPREAD = 30.0
# ...and it sits within this many points of the game total.
TOTAL_TOLERANCE = 5.0
# ...and it is at least this far from every reference spread.
FAR_FROM_REFERENCE = 15.0
# A spread this large is not real, whatever the total says.
MAX_SPREAD = 60.0
# An opener-to-midweek spread move this large is impossible.
MAX_MOVE = 30.0

REF_COLS = ("spread", "spread_open", "close_line", "pt_updated", "pt_sys_median")


def load_rule() -> dict:
    return json.loads(RULE_PATH.read_text())


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def is_bad_spread(value: pd.Series, total: pd.Series, refs: list[pd.Series]) -> pd.Series:
    """True where a PT market value cannot be a spread.

    Rejected when |value| > MAX_SPREAD, or when |value| >= SUSPECT_SPREAD and
    it is close to the game total (or the total is unknown) while far from
    every available reference spread (current spread, spread opener, close,
    PT updated line, PT system median). A genuine 35-point favorite is kept
    because the other lines agree with it.
    """
    v = pd.to_numeric(value, errors="coerce")
    big = v.abs() >= SUSPECT_SPREAD
    impossible = v.abs() > MAX_SPREAD
    near_total = total.isna() | ((v.abs() - total).abs() <= TOTAL_TOLERANCE)
    far = pd.Series(True, index=v.index)
    have_ref = pd.Series(False, index=v.index)
    for r in refs:
        ok = r.notna() & (r.abs() < SUSPECT_SPREAD)
        have_ref |= ok
        far &= ~ok | ((v - r).abs() >= FAR_FROM_REFERENCE)
    suspect = big & near_total & far & (have_ref | total.notna())
    return (v.notna() & (impossible | suspect)).astype(bool)


def clean_market_lines(df: pd.DataFrame) -> pd.DataFrame:
    """Return pt_open / pt_midweek with non-spread values removed.

    A rejected PT opener falls back to ``spread_open`` (the CFBD opening
    spread, same home-spread convention) when that is present and itself a
    plausible spread. A rejected midweek line is blanked: the midweek number
    is the bet line, so there is no substitute for it.
    """
    out = df.copy()
    total = _num(out, "over_under")
    opn = _num(out, "pt_open")
    mid = _num(out, "pt_midweek")
    so = _num(out, "spread_open")
    base_refs = [_num(out, c) for c in REF_COLS]
    bad_open = is_bad_spread(opn, total, base_refs + [mid])
    bad_mid = is_bad_spread(mid, total, base_refs + [opn])
    so_ok = so.notna() & ~is_bad_spread(so, total, base_refs)
    fixed_open = opn.mask(bad_open, np.nan)
    fixed_open = fixed_open.where(~(bad_open & so_ok), so)
    out["pt_open"] = fixed_open
    out["pt_midweek"] = mid.mask(bad_mid, np.nan)
    out["pt_open_rejected"] = bad_open
    out["pt_midweek_rejected"] = bad_mid
    return out


def attach(df: pd.DataFrame) -> pd.DataFrame:
    """Add flag_line_move, line_move_side and line_move_line.

    Move = pt_open - pt_midweek in the home-spread convention (negative means
    home is favored). A positive move means the midweek number moved toward
    home, and the bet is home at pt_midweek. Both PT columns have to be
    present. The bet line is the midweek number, not the current spread.
    PT values that are not spreads (a total, a stray number) are removed
    first; see ``clean_market_lines``. A move of MAX_MOVE or more never flags.
    """
    out = clean_market_lines(df)
    out = out.drop(columns=["pt_open_rejected", "pt_midweek_rejected"])
    # keep the caller's raw PT columns; the cleaned ones only drive the flag
    raw_open = _num(df, "pt_open")
    raw_mid = _num(df, "pt_midweek")
    thr = float(load_rule()["threshold"])
    opn = pd.to_numeric(out["pt_open"], errors="coerce")
    mid = pd.to_numeric(out["pt_midweek"], errors="coerce")
    move = opn - mid
    move = move.where(move.abs() < MAX_MOVE, np.nan)
    flag = (move.abs() >= thr) & move.notna()
    for col, raw in (("pt_open", raw_open), ("pt_midweek", raw_mid)):
        if col in df.columns:
            out[col] = raw
        else:
            out = out.drop(columns=[col])
    out["line_move"] = move
    out["flag_line_move"] = flag.fillna(False).astype(bool)
    side = pd.Series(pd.NA, index=out.index, dtype="object")
    side = side.mask(move > 0, "home").mask(move < 0, "away")
    out["line_move_side"] = side.where(out["flag_line_move"])
    out["line_move_line"] = mid.where(out["flag_line_move"])
    return out
