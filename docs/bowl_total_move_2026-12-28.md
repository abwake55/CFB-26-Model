# Bowl total line movement — December 28, 2026 (fail)

**Result: not shipped.** The pre-specified rule loses on dev, so it fails
before the holdout matters. `docs/betting_rule_2026-11-24.md` is unchanged.

Question, fixed before any 2024–25 score: in FBS bowl / CFP games, does the
move from the opening total to the closing total leave anything at the
closing total? This is the totals analogue of the bowl spread line-move
rule (Dec 14). There is no historical midweek total (Prediction Tracker
carries only one `total` column, and CFBD has only open and close), so the
bet is at the close and CLV is 0 by construction.

## Protocol

- Universe: FBS vs FBS postseason games with a score, a CFBD opening total
  and a closing total. Close = consensus `over_under`, else the provider
  median. Open = median `over_under_open` across providers. Same builder as
  the Dec 7 bowl high-total test (`scripts/research/bowl_high_total_under.py`).
- **Dev is 2021–2023 only.** CFBD has no bowl opening totals for 2019–20, so
  those two dev seasons cannot be used. 122 dev games have both lines.
- Direction, fixed before the holdout: **follow** the move. Move = close −
  open. A drop means bet the under at the close; a rise means bet the over
  at the close. Not flipped.
- Cutoffs tried on dev only: |move| ≥ 1, 2, 3, 4 (**4 cutoffs**). A cutoff
  needed dev n ≥ 30. The highest dev ROI among eligible cutoffs was chosen.
- Flat −110. ROI = `(w − 1.1·l) / (1.1·(w+l))`.
- Reproduce: `python3 scripts/research/bowl_total_move.py`. Numbers below are
  from `outputs/research/bowl_total_move_summary.json`.

## Dev grid (2021–2023, at the close)

| \|move\| | n | W-L-P | Win % | ROI | Eligible |
|---|---:|---|---:|---:|---|
| ≥1 | 95 | 46-48-1 | 48.94 | −6.58% | yes |
| ≥2 | 75 | 37-37-1 | 50.00 | −4.55% | yes |
| **≥3** | **57** | **29-28-0** | **50.88** | **−2.87%** | **yes, chosen** |
| ≥4 | 37 | 16-21-0 | 43.24 | −17.44% | yes |

Every cutoff loses on dev. The chosen cutoff is **3**, the least-bad dev ROI.
By season at ≥3: 2021 6-8 (−18.18%, n=14), 2022 15-7 (+30.17%, n=22),
2023 8-13 (−27.27%, n=21).

The follow rule splits into drops (bet under) and rises (bet over). This
split was looked at on dev only, after the grid, and is not a candidate
rule: unders after a drop of ≥3 went 15-17; overs after a rise of ≥3 went
14-11 (n=25, under the n ≥ 30 floor).

## Holdout 2024–2025, scored once at ≥3

| n | W-L-P | Win % | ROI | CLV |
|---:|---|---:|---:|---|
| 25 | 14-11-0 | 56.00 | +6.91% | 0 (bet at close) |

By season: 2024 7-5 (+11.36%, n=12); 2025 7-6 (+2.80%, n=13).

The holdout is mildly positive, but the rule failed on dev, and 14-11 on 25
games is well inside noise. A holdout win cannot rescue a dev loss; picking
the rule because the holdout won would be selecting on the holdout. Not
shipped.

## Live 2026 check

25 completed 2026 bowl-ledger games have an opening and a closing total in
`data/processed/master_lines.csv` (provider median of DraftKings and Bovada;
no consensus rows for 2026). At ≥3, 8 qualify: **2-5-1**, 28.57%, −45.45%
ROI. Small n, and it points the same way as dev.

Games: Boca Raton over 69 L, Myrtle Beach under 49.5 L, Idaho Potato over
59.5 W, Frisco over 45.5 W, Pinstripe over 46.5 L, Fenway under 48 P,
Duke's Mayo under 45.25 L, 68 Ventures under 43 L.

## Live ledger (regular season)

Recomputed from `outputs/predictions/ledger_2026_summary.json`. No
small-stake signal has 30 graded bets, so nothing is demoted.

| Signal | Live n | W-L-P | CLV | Sharp CLV |
|---|---:|---|---:|---:|
| CORE unders | 1 | 0-1-0 | +0.50 | — |
| PT FPI ≥7, at the bet line | 14 | 9-5-0 | −1.46 | −1.50 (n=13) |
| PT FPI ≥7, at the opener | 14 | 10-4-0 | +0.50 | +0.62 (n=13) |
| Opener-gap | 25 | 14-10-1 | +1.12 | +1.70 (n=15) |
| High-total under | 13 | 4-9-0 | −0.23 | +0.25 (n=6) |

These are unchanged since Dec 21: the regular season is over and no new
regular-season bets were graded. Opener-gap is five bets short of 30.

Bowl ledger, paper only: bowl adjustment flags 7-5, mean CLV +1.79 (n=12);
bowl line-move flags 10-7, mean CLV −0.12 (n=17). Neither is near 30.

## Decision

Not shipped. No flag, no stake change.
