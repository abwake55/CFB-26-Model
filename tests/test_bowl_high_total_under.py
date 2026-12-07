"""Pins the bowl high-total under grader and the 0u bowl stake for the signal."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "src"))

import bowl_high_total_under as bh  # noqa: E402
import paper_bankroll as pb  # noqa: E402


class TestGrade(unittest.TestCase):
    def test_under_record_roi_and_clv(self):
        # Under 61 with 55 pts wins (CLV 61-59=+2); under 62 with 70 loses
        # (CLV 0); under 60 at the close (no opener) with 60 pts pushes.
        df = pd.DataFrame({
            "points": [55, 70, 60],
            "open_total": [61.0, 62.0, np.nan],
            "close_total": [59.0, 62.0, 60.0],
        })
        df["decision_line"] = df.open_total.where(df.open_total.notna(), df.close_total)
        r = bh.grade(df, "decision_line")
        self.assertEqual((r["w"], r["l"], r["p"]), (1, 1, 1))
        self.assertAlmostEqual(r["roi_pct"], round(100 * (1 - 1.1) / 2.2, 2))
        self.assertEqual(r["clv_n"], 2)
        self.assertAlmostEqual(r["clv_pts"], 1.0)

    def test_threshold_is_inherited_not_refit(self):
        import high_total_under as htu
        self.assertEqual(bh.THRESHOLD, htu.THRESHOLD)


class TestBowlStake(unittest.TestCase):
    def test_high_total_under_is_paper_in_bowls(self):
        units, _ = pb.stake_for("high_total_under", None, is_bowl=True)
        self.assertEqual(units, 0.0)
        units, _ = pb.stake_for("high_total_under", None, is_bowl=False)
        self.assertEqual(units, 0.25)


if __name__ == "__main__":
    unittest.main()
