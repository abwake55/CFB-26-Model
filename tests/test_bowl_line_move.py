"""Pins the bowl line-move grader: follow the move, -110 ROI, midweek CLV.

Loaded by path so it does not collide with src/bowl_line_move.py, which is
the live paper flag.
"""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "bowl_line_move_research", ROOT / "scripts" / "research" / "bowl_line_move.py")
bl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bl)


class TestGrade(unittest.TestCase):
    def test_follow_the_move_roi_and_clv(self):
        # Home: open -3 to midweek -6 (moved toward home). Home wins by 10.
        # Close -8, so the -6 was two points better. CLV +2. Win.
        # Away: open -7 to midweek -3 (moved toward away). Home wins by 20
        # against -3, so the away side loses. Close -6, CLV = -1 * (-3 - -6) = -3.
        # A 0.5-point move is under the cutoff and must not count.
        df = pd.DataFrame({
            "move": [3.0, -4.0, 0.5],
            "pt_midweek": [-6.0, -3.0, -2.0],
            "close_line": [-8.0, -6.0, -2.0],
            "actual": [10.0, 20.0, 2.0],
        })
        r = bl.grade(df, 2.0)
        self.assertEqual(r["n"], 2)
        self.assertEqual((r["w"], r["l"], r["p"]), (1, 1, 0))
        self.assertEqual(r["roi_pct"], round(100 * (1 - 1.1) / 2.2, 2))
        self.assertEqual(r["clv"], -0.5)  # (+2 + -3) / 2
        self.assertEqual(r["win_pct"], 50.0)
        # Same tickets at the close: home 10-8 covers, away 20-6 does not.
        self.assertEqual((r["at_close"]["w"], r["at_close"]["l"], r["at_close"]["p"]), (1, 1, 0))

    def test_clv_matches_ledger_sign(self):
        # Home bet at -6, close -8: +2, the ledger's spread_clv sign.
        df = pd.DataFrame({
            "move": [2.0],
            "pt_midweek": [-6.0],
            "close_line": [-8.0],
            "actual": [0.0],
        })
        self.assertEqual(bl.grade(df, 1.0)["clv"], 2.0)

    def test_thresholds_and_ship_bar_are_declared(self):
        self.assertEqual(bl.THRESHOLDS, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(bl.MIN_DEV_N, 30)
        self.assertEqual(bl.DEV, {2019, 2020, 2021, 2022, 2023})
        self.assertEqual(bl.HOLD, {2024, 2025})
        dev = {"n": 40, "win_pct": 55.0, "roi_pct": 5.0, "clv": 0.4}
        hold = {"n": 25, "win_pct": 54.0, "roi_pct": 3.0, "clv": 0.2}
        self.assertTrue(bl.ships(dev, hold))
        hold["clv"] = 0.0
        self.assertFalse(bl.ships(dev, hold))
        hold["clv"] = 0.2
        hold["n"] = 19
        self.assertFalse(bl.ships(dev, hold))

    def test_shipped_threshold_matches_the_one_holdout_score(self):
        summary = json.loads((ROOT / "outputs" / "research" / "bowl_line_move_summary.json").read_text())
        rule = json.loads((ROOT / "models" / "bowl_line_move.json").read_text())
        self.assertEqual(summary["n_cutoffs"], 4)
        self.assertEqual(summary["chosen_thr"], 2.0)
        self.assertEqual(rule["threshold"], summary["chosen_thr"])
        self.assertTrue(summary["ships"])
        self.assertEqual(rule["stake_units"], 0)
        self.assertEqual(rule["status"], "paper")


if __name__ == "__main__":
    unittest.main()
