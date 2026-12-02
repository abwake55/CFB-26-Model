# Bowl rest advantage — November 30, 2026

**Result: fail. Not shipped.** No betting-rule change.

Question: in FBS bowl and CFP games, does the opener leave anything for the
team with more days since its previous game? Rest is public as soon as the
schedule is set. The production feature caps rest at 21 days
(`src/features.py`), which hides bowl layoffs, so this test uses uncapped
calendar days and does not change the model.

## Protocol

- Universe: FBS vs FBS postseason games with a score, an opener, and a close.
  Opener is the CFBD provider median, else Prediction Tracker's opener (already
  in the home-spread convention). Sign check: 2019 Peach Bowl, LSU home vs
  Oklahoma, close −12.5. PT and CFBD openers correlate 0.942 on 208 games.
- Direction, fixed before the holdout: bet the **more-rested** side. It was
  not flipped when dev was flat.
- Cutoffs tried on 2019–2023 only: 7, 10, 14, 21 days (4). A cutoff needed
  dev n ≥ 30. The highest dev opener ROI among those won. 2024–2025 was
  scored once, at that cutoff only.
- Flat −110. ROI = `(wins − 1.1·losses) / (1.1·(wins+losses))`. CLV =
  `side · (opener − close)` in points. Positive CLV means the opener beat
  the close.
- Reproduce: `python3 scripts/research/rest_advantage.py`. Numbers below are
  from `outputs/research/rest_advantage_summary.json`.

Most bowls do not have a rest gap. On dev games with both lines (n=183) the
median absolute gap is 1 day, the 75th percentile is 6, and the max is 15.
27 of the 42 dev bets at the chosen cutoff are a gap of exactly 7 days.

## Dev grid (opener)

| Gap | n | W-L-P | Win % | ROI | CLV | Eligible |
|---|---:|---|---:|---:|---:|---|
| ≥7 | 42 | 21-21-0 | 50.00 | −4.55% | −0.988 | yes |
| ≥10 | 7 | 3-4-0 | 42.86 | −18.18% | −0.214 | no (n<30) |
| ≥14 | 5 | 3-2-0 | 60.00 | +14.55% | −0.400 | no (n<30) |
| ≥21 | 0 | — | — | — | — | no |

Chosen cutoff: **7 days**. It is the only eligible row. Dev opener ROI is
not positive, and CLV is negative, so the pre-set ship bar was already missed
before the holdout.

Same 42 dev tickets at the close: 22-18-2, 55.00%, +5.00% ROI. Mean cover
margin +3.29 points. The line moved against the more-rested side (CLV
−0.99), so the close record is better than the opener record on dev. That
did not survive the holdout.

Dropping 2020, which was not used to choose the cutoff: 18-17-0, 51.43%,
−1.82% ROI, CLV −0.814, n=35.

## Holdout 2024–2025, scored once at ≥7

| Line | n | W-L-P | Win % | ROI | CLV | Mean cover |
|---|---:|---|---:|---:|---:|---:|
| Opener | 22 | 6-16-0 | 27.27 | −47.93% | −1.136 | −5.69 |
| Close | 22 | 6-15-1 | 28.57 | −45.45% | −1.136 | −4.56 |

By season at the opener: 2024 2-7 (−57.58%, CLV −0.97); 2025 4-9 (−41.26%,
CLV −1.25). Several of these are CFP games where the more-rested side is the
team that had a first-round bye (about 24 days) against a team that played
about 10–12 days earlier.

The short-rest side is the mirror of these bets. On dev the opener was
21-21, so the mirror is the same 50% and the same −4.55% after juice. It was
not a second rule and it was not selected. The holdout mirror (16-6) is not
a passed test.

## What this does not say

Conference championship week is not a rest spot. December conference games
have a median absolute rest gap of 1 day. Games with a gap of 7+ days: 2023
0, 2024 1, 2025 0. The 2020 count (39) is the COVID calendar. This rule
would not flag the 2026 championship games.

2026 bowls have not been played, so there is no bowl row in the live ledger.
The same 7-day cutoff on **2026 regular-season** live rows (a different
population, graded at the close, not used to choose anything):

| Slice | n | W-L-P | Win % | ROI | CLV | Opener n |
|---|---:|---|---:|---:|---:|---:|
| All live rows with a close | 83 | 48-33-2 | 59.26 | +13.13% | +0.071 | 7 |
| Both teams in the SP+ file | 38 | 21-15-2 | 58.33 | +11.36% | −0.083 | 6 |

That 2026 slice has been looked at. It cannot be reused as an unseen check
for a 7-day rest rule. It is not a bowl result, CLV is ~0, and it does not
meet the promotion rule. A later regular-season rest test still has to pick
its cutoff on 2019–2023 and score 2024–2025 once.

## Demotions

None. Recomputed from `outputs/predictions/ledger_2026.csv` (live rows,
completed games). Week 14 championship games are on the ledger and not
final.

| Signal | Live n | CLV | Sharp CLV |
|---|---:|---:|---:|
| CORE unders | 1 | +0.50 | — |
| PT FPI ≥7 | 6 | +0.33 | +0.30 (n=5) |
| Opener-gap | 17 | 0.00 | −0.04 (n=13) |
| High-total under | 8 | +0.44 | +0.40 (n=5) |

Demote only after 30 live bets with CLV ≤ 0. Opener-gap is the one to watch.
It is at 17 bets with CLV of 0.
