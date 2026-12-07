# Bowl high-total under — December 7, 2026 (fail)

**Question.** The regular-season high-total under (first total ≥ 60, 0.25u)
had never been tested on bowls, and the betting rule called it "paper in
bowls" for that reason. Does it carry over to FBS bowl / CFP games?

**Rules tested: two, both fixed before any 2024–25 score.**
1. The adopted rule as-is: under when the first total ≥ 60. The threshold
   comes from the regular-season dev fit (`src/high_total_under.py`). It was
   **not** re-fit on bowls, so no new cutoffs were searched.
2. Context only: every bowl under, with no threshold.

**Data.** `data/research/cfbd_postseason_games.csv` (FBS vs FBS) and
`data/research/cfbd_lines_by_provider.csv` (postseason). Close = consensus
total, else the provider median. Decision line = the median CFBD opening
total, else the close. CFBD has no bowl opening totals for 2019–20, so those
seasons are graded at the close (no CLV). ROI at flat −110. Under CLV =
decision line − close. Script: `scripts/research/bowl_high_total_under.py`.
Output: `outputs/research/bowl_high_total_under_summary.json`.

## Results

Rule 1, first total ≥ 60:

| Period | n | W-L-P | Win % | ROI | CLV (n with opener) |
|---|---|---|---|---|---|
| dev 2019–23 | 57 | 24-33-0 | 42.11 | −19.62% | +1.03 (34) |
| holdout 2024–25 | 8 | 4-4-0 | 50.00 | −4.55% | +0.41 (8) |

Same rule, only games with a real opener: dev 15-19 (44.12%, −15.78%),
holdout 4-4. Selected and graded at the close ≥ 60: dev 22-29 (−17.65%),
holdout 5-5 (−4.55%).

Rule 2, every bowl under (context): dev 89-98-1 (47.59%, −9.14%, CLV
+0.24, n=188); holdout 49-43 (53.26%, +1.68%, CLV +0.34, n=92). The holdout
is positive and the dev is not, so this is not a signal.

By season (rule 1): 2019 4-6, 2020 5-8, 2021 3-5, 2022 9-10, 2023 3-4,
2024 2-4, 2025 2-0.

## Read

High bowl totals go **over** the number in dev (mean points − line +0.9).
The opener-to-close CLV is positive (+1.03 in dev), meaning the total drops
before kickoff — likely opt-out news that the market prices by the close —
and the under still loses at the opener. The ship bar (holdout n ≥ 20, win %
> 52.4, CLV ≥ 0) fails on n and win % alone, and the dev result fails before
the holdout is looked at.

**Not shipped.** The high-total under stays **0u in bowls / CFP**. That was
already enforced in code (`BOWL_PAPER_SIGNALS` in `src/paper_bankroll.py`) and
is now pinned by `tests/test_bowl_high_total_under.py`. The regular-season
rule is unchanged.

**Live check.** No 2026 bowl has been played (as of Dec 7, 2026), so there is
no unseen live slice yet. The bowl rows the paper bankroll logs at 0u will be
the first one.
