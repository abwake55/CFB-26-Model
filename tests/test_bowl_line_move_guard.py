"""Regression: a PT spread must never be confused with a total or a stray value.

2026 San Juan Bowl: PT lineopen was 54.5 (the total), read as pt_open +54.5
against pt_midweek -4.5, a 59-point "move". 2026 Pinstripe Bowl: PT
linemidweek was -42, read as pt_midweek +42.0.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import bowl_line_move as lm  # noqa: E402


def board(rows):
    cols = ["pt_open", "pt_midweek", "spread", "spread_open", "over_under"]
    return pd.DataFrame(rows, columns=cols)


class TestSpreadTotalGuard(unittest.TestCase):
    def test_san_juan_total_in_opener_falls_back_to_spread_open(self):
        df = board([[54.5, -4.5, -3.0, -6.0, 56.5]])
        out = lm.attach(df)
        self.assertEqual(out.at[0, "line_move"], -1.5)
        self.assertFalse(bool(out.at[0, "flag_line_move"]))
        self.assertTrue(pd.isna(out.at[0, "line_move_side"]))
        # raw PT column is left as recorded
        self.assertEqual(out.at[0, "pt_open"], 54.5)

    def test_san_juan_without_spread_open_does_not_flag(self):
        out = lm.attach(board([[54.5, -4.5, -3.0, None, 56.5]]))
        self.assertFalse(bool(out.at[0, "flag_line_move"]))
        self.assertTrue(pd.isna(out.at[0, "line_move"]))

    def test_pinstripe_stray_midweek_does_not_flag(self):
        out = lm.attach(board([[1.0, 42.0, -1.0, None, 42.5]]))
        self.assertFalse(bool(out.at[0, "flag_line_move"]))
        self.assertTrue(pd.isna(out.at[0, "line_move_line"]))

    def test_negative_total_in_pt_orientation_is_rejected(self):
        # PT lists the other team as home, so the total shows up negated.
        c = lm.clean_market_lines(board([[-54.5, -4.5, -3.0, -6.0, 55.5]]))
        self.assertTrue(bool(c.at[0, "pt_open_rejected"]))

    def test_move_of_60_or_more_never_flags(self):
        out = lm.attach(board([[-3.0, 57.0, -3.0, -3.0, None],
                               [70.0, -2.0, -2.0, -2.0, None]]))
        self.assertFalse(out["flag_line_move"].any())

    def test_real_blowout_spread_is_kept(self):
        # A genuine 35-point favorite: the other lines agree, so keep it.
        out = lm.attach(board([[-35.0, -38.0, -37.5, -34.5, 56.0]]))
        self.assertEqual(out.at[0, "line_move"], 3.0)
        self.assertTrue(bool(out.at[0, "flag_line_move"]))
        self.assertEqual(out.at[0, "line_move_side"], "home")

    def test_normal_rows_unchanged(self):
        out = lm.attach(board([[6.5, 3.0, 2.0, 3.5, 68.0],
                               [-15.5, -13.5, -16.0, None, 54.5],
                               [-4.5, -5.0, -6.0, None, 50.0]]))
        self.assertEqual(out["line_move"].tolist(), [3.5, -2.0, 0.5])
        self.assertEqual(out["flag_line_move"].tolist(), [True, True, False])
        self.assertEqual(out.at[0, "line_move_line"], 3.0)

    def test_cached_live_file_2026_bowls(self):
        path = ROOT / "data" / "external" / "prediction_tracker" / "ncaapredictions_latest.csv"
        if not path.exists():
            self.skipTest("no cached PT live file")
        raw = pd.read_csv(path)
        teams = raw["road"].astype(str) + "/" + raw["home"].astype(str)
        if not teams.str.contains("Fresno").any():
            self.skipTest("cached PT live file is not the bowl slate")
        sys.path.insert(0, str(ROOT / "src"))
        import prediction_tracker as pt
        f = pt.to_features(raw)
        sj = f[f.pt_home.str.contains("South Alabama") & f.pt_away.str.contains("Fresno")]
        self.assertEqual(len(sj), 1)
        # PT itself published the total as the opener; the guard must catch it.
        df = pd.DataFrame({"pt_open": [-float(sj.pt_open.iloc[0])],
                           "pt_midweek": [-float(sj.pt_midweek.iloc[0])],
                           "spread": [-3.0], "spread_open": [-6.0], "over_under": [56.5]})
        c = lm.clean_market_lines(df)
        self.assertTrue(bool(c.at[0, "pt_open_rejected"]))
        self.assertFalse(bool(lm.attach(df).at[0, "flag_line_move"]))


if __name__ == "__main__":
    unittest.main()
