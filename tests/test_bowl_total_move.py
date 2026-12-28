"""Pins the bowl total-move grader: follow direction, -110 ROI, dev failure."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "bowl_total_move_research", ROOT / "scripts" / "research" / "bowl_total_move.py")
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


class TestBets(unittest.TestCase):
    def test_follow_direction_and_roi(self):
        df = pd.DataFrame({
            # drop of 4: bet under at 50; 45 points is an under win
            # rise of 3: bet over at 60; 55 points is an over loss
            # drop of 3: bet under at 48; 48 points is a push
            # move of 1: under the cutoff
            "open_total": [54.0, 57.0, 51.0, 50.0],
            "close_total": [50.0, 60.0, 48.0, 51.0],
            "points": [45.0, 55.0, 48.0, 40.0],
        })
        df["move"] = df.close_total - df.open_total
        x = bt.bets(df, 3.0)
        self.assertEqual(list(x.res), ["W", "L", "P"])
        self.assertEqual(list(x.under), [True, False, True])
        s = bt.summ(x)
        self.assertEqual((s["w"], s["l"], s["p"]), (1, 1, 1))
        self.assertEqual(s["roi_pct"], round(100 * (1 - 1.1) / 2.2, 2))

    def test_protocol_constants(self):
        self.assertEqual(bt.THRESHOLDS, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(bt.DEV, {2021, 2022, 2023})
        self.assertEqual(bt.HOLD, {2024, 2025})
        self.assertEqual(bt.MIN_DEV_N, 30)

    def test_failed_on_dev_and_nothing_shipped(self):
        summary = json.loads((ROOT / "outputs" / "research" / "bowl_total_move_summary.json").read_text())
        self.assertEqual(summary["chosen_cutoff"], 3.0)
        self.assertFalse(summary["dev_passes_bar"])
        self.assertFalse(summary["ships"])
        self.assertTrue(all(r["roi_pct"] < 0 for r in summary["dev_grid"]))
        h = summary["holdout"]
        self.assertEqual((h["w"], h["l"], h["p"]), (14, 11, 0))


if __name__ == "__main__":
    unittest.main()
