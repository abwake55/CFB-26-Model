"""Pins the bowl-travel grader: closer side, -110 ROI, and opener CLV."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "bowl_travel_research", ROOT / "scripts" / "research" / "bowl_travel.py")
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


class TestGrade(unittest.TestCase):
    def test_closer_side_roi_and_clv(self):
        # Home is 600 miles closer: home wins by 10 against -3, close -6,
        # so CLV is +3. Away is 800 miles closer: home wins by 7 against
        # -7, a push, CLV 0. A 200-mile gap is under the cutoff.
        df = pd.DataFrame({
            "neutral_site": [True, True, True],
            "distance_gap": [600.0, -800.0, 200.0],
            "open_line": [-3.0, -7.0, -1.0],
            "close_line": [-6.0, -7.0, -1.0],
            "actual": [10.0, 7.0, 5.0],
        })
        r = bt.grade(df, 500, "open")
        self.assertEqual(r["n"], 2)
        self.assertEqual((r["w"], r["l"], r["p"]), (1, 0, 1))
        self.assertEqual(r["roi_pct"], round(100 * 1 / 1.1, 2))
        self.assertEqual(r["clv"], 1.5)
        self.assertEqual(r["win_pct"], 100.0)

    def test_non_neutral_games_are_excluded(self):
        df = pd.DataFrame({
            "neutral_site": [False],
            "distance_gap": [900.0],
            "open_line": [-3.0],
            "close_line": [-3.0],
            "actual": [10.0],
        })
        self.assertEqual(bt.grade(df, 500, "open")["n"], 0)

    def test_thresholds_are_the_declared_grid(self):
        self.assertEqual(bt.THRESHOLDS, (300.0, 500.0, 750.0, 1000.0))
        self.assertEqual(bt.MIN_DEV_N, 30)
        self.assertEqual(bt.DEV, {2019, 2020, 2021, 2022, 2023})
        self.assertEqual(bt.HOLD, {2024, 2025})
        self.assertEqual(bt.SHIP_HOLDOUT_MIN_N, 20)

    def test_holdout_failed_and_nothing_was_shipped(self):
        summary = json.loads((ROOT / "outputs" / "research" / "bowl_travel_summary.json").read_text())
        self.assertEqual(summary["n_cutoffs"], 4)
        self.assertEqual(summary["chosen_thr"], 500.0)
        self.assertFalse(summary["ships"])
        hold = summary["holdout_once"]["open"]
        self.assertEqual((hold["w"], hold["l"], hold["p"]), (10, 24, 1))
        self.assertLess(hold["roi_pct"], 0)
        self.assertFalse((ROOT / "models" / "bowl_travel.json").exists())


if __name__ == "__main__":
    unittest.main()
