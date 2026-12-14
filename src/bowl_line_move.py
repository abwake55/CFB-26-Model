"""Paper bowl signal: follow a 2-point opener-to-midweek spread move.

The threshold is frozen in models/bowl_line_move.json. It was chosen on
2019-2023 only; 2024-2025 was scored once. Stake is 0. The backtest is
scripts/research/bowl_line_move.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULE_PATH = ROOT / "models" / "bowl_line_move.json"


def load_rule() -> dict:
    return json.loads(RULE_PATH.read_text())


def attach(df: pd.DataFrame) -> pd.DataFrame:
    """Add flag_line_move, line_move_side and line_move_line.

    Move = pt_open - pt_midweek in the home-spread convention (negative means
    home is favored). A positive move means the midweek number moved toward
    home, and the bet is home at pt_midweek. Both PT columns have to be
    present. The bet line is the midweek number, not the current spread.
    """
    out = df.copy()
    thr = float(load_rule()["threshold"])
    opn = pd.to_numeric(out["pt_open"], errors="coerce") if "pt_open" in out.columns else pd.Series(np.nan, index=out.index)
    mid = pd.to_numeric(out["pt_midweek"], errors="coerce") if "pt_midweek" in out.columns else pd.Series(np.nan, index=out.index)
    move = opn - mid
    flag = (move.abs() >= thr) & move.notna()
    out["line_move"] = move
    out["flag_line_move"] = flag.fillna(False).astype(bool)
    side = pd.Series(pd.NA, index=out.index, dtype="object")
    side = side.mask(move > 0, "home").mask(move < 0, "away")
    out["line_move_side"] = side.where(out["flag_line_move"])
    out["line_move_line"] = mid.where(out["flag_line_move"])
    return out
