# Bowl travel / home-region proximity — December 21, 2026 (fail)

**Result: fail. Not shipped.** No betting-rule change. No paper flag on
the bowl board.

Question, fixed before any 2024–25 score: in neutral-site FBS bowl and
CFP games, does the opener leave anything for the team whose campus is
significantly closer to the bowl venue? Campuses and the venue are known
when the matchup is announced, so the decision line is the opener. The
direction is **bet the closer team**. It was not flipped.

## Data

- `master_games.csv` marks `neutral_site` and has no venue column. On
  every 2019–2025 FBS bowl its `neutral_site` matches
  `data/research/cfbd_postseason_games.csv`.
- Venue names come from that CFBD postseason file. Coordinates are
  `data/processed/bowl_venue_coords.json` (stadium lat/lon). Campus
  coordinates are `data/processed/team_locations_cfbd.json`, then the
  repo's `src/team_locations.py` fallbacks, then five documented
  fallbacks for bowl teams missing from the CFBD cache (Delaware,
  Florida International, Missouri State, North Dakota State,
  Northwestern).
- Distance is haversine miles. Gap = away miles − home miles. A positive
  gap means the home campus is closer.
- Universe: FBS vs FBS postseason, `neutral_site` true. On-campus CFP
  first-round games and bowls in a participant's stadium (Boca Raton at
  FAU, the 2025 Hawaiʻi Bowl, and similar) are out.
- Coverage: every 2019–2025 neutral FBS bowl mapped to a venue and both
  campuses (0 unmapped). Dev neutral games with an opener and a close:
  180. Holdout: 82.
- Opener = CFBD provider-median `spread_open`, else Prediction Tracker's
  opener. 2019–20 have no CFBD bowl openers, so those seasons use PT.
  Close = CFBD consensus, else the provider median, else PT updated.
  Sign check: 2019 Peach Bowl, LSU home vs Oklahoma, close −12.5. LSU is
  290 miles closer to Mercedes-Benz Stadium than Oklahoma is. PT and
  CFBD openers correlate 0.942 on 208 games.

## Protocol

- Cutoffs tried on 2019–2023 only: 300, 500, 750, 1000 miles (**4**).
  Direction fixed as the closer team.
- Eligible if dev n ≥ 30. Highest dev opener ROI wins. 2024–2025 scored
  once, at that cutoff only.
- Flat −110. ROI = `(wins − 1.1·losses) / (1.1·(wins+losses))`. CLV =
  `side · (opener − close)`.
- Ship bar, declared before the holdout: dev and holdout ATS > 52.4%,
  ROI > 0, mean CLV ≥ 0, holdout n ≥ 20. A pass would still have been
  paper, 0u.
- Reproduce: `python3 scripts/research/bowl_travel.py`. Numbers below
  are from `outputs/research/bowl_travel_summary.json`.

On the 180 lined dev games the median absolute gap is 443 miles, the
75th percentile is 808, and the max is 3,531 (Hawaiʻi trips).

## Dev grid (opener)

| Gap | n | W-L-P | Win % | ROI | CLV | Eligible |
|---|---:|---|---:|---:|---:|---|
| ≥300 | 120 | 62-56-2 | 52.54 | +0.31% | +0.483 | yes |
| **≥500** | **85** | **47-37-1** | **55.95** | **+6.82%** | **+0.553** | **yes, chosen** |
| ≥750 | 53 | 28-24-1 | 53.85 | +2.80% | +0.618 | yes |
| ≥1000 | 28 | 14-13-1 | 51.85 | −1.01% | +0.812 | no (n<30) |

Chosen cutoff: **500 miles**. Same 85 tickets at the close: 47-37-1,
+6.82% ROI. Median CLV is 0. Only 49.4% of the bets beat the close.

By season at ≥500, not used to pick the cutoff: 2019 9-6-0 (CLV −0.13,
n=15), 2020 5-3-0 (CLV −0.50, n=8), 2021 12-5-1 (CLV +0.75, n=18),
2022 8-15-0 (CLV +0.17, n=23), 2023 13-8-0 (CLV +1.69, n=21). Dropping
2020: 42-34-1, 55.26%, +5.50% ROI, CLV +0.662, n=77. 2022 already lost
on the development sample.

The mirror (bet the farther team) on these same dev tickets is 37-47-1,
−15.91%, CLV −0.553. It was not a candidate.

## Holdout 2024–2025, scored once at ≥500

| Line | n | W-L-P | Win % | ROI | CLV | Median cover |
|---|---:|---|---:|---:|---:|---:|
| Opener (the bet) | 35 | 10-24-1 | 29.41 | −43.85% | −0.607 | −4.0 |
| Same tickets at the close | 35 | 10-23-2 | 30.30 | −42.15% | −0.607 | −1.5 |

By season at the opener: 2024 3-17-0 (−71.36%, CLV −0.91, n=20);
2025 7-7-1 (−4.55%, CLV −0.20, n=15). The holdout misses every ship
hurdle: ATS, ROI, and CLV.

Do not promote the mirror off this run. The holdout mirror is 24-10-1
only because the pre-specified side failed.

## Is the gap already priced?

On the 180 lined dev games the signed gap (home closer > 0) correlates
−0.137 with the opener and −0.153 with the close. The close moves about
0.14 points toward the closer team per 100 miles. Correlation of the gap
with the home cover margin at the close is +0.036, and with the
opener-to-close move is +0.060. Proximity is only weakly in the number,
and it does not predict the cover.

On the 82 lined holdout games the close correlation flips sign (+0.125),
the cover correlation is −0.080, and the opener-to-close move correlation
is −0.211. The weak dev association did not carry forward.

## Live 2026 check

Nine 2026 bowls have a final score. Five are not neutral (Boca Raton at
FAU, and the four CFP first-round games) and are excluded. Four
neutral-site games mapped. At the chosen 500-mile cutoff two qualify:

- Frisco Football Classic: North Texas 19 miles from Toyota Stadium,
  Buffalo 1,191. Gap 1,172. Closer side North Texas. Home won by 9
  against an opener of −11.5. Loss.
- San Juan Bowl: South Alabama 1,616 miles from Hiram Bithorn Stadium,
  Fresno State 3,473. Gap 1,858 toward the away side. Fresno State won
  by 31 against an opener of −6. Loss.

Live unseen: **0-2-0**, n=2. Too small to change the holdout read.

The paper bowl line-move rule, graded on the same ledger, is 3-1 with
mean CLV −1.25 (Boca Raton L, Gasparilla W, BYU–Indiana W, Tennessee–Iowa
W). That is a live note, not this test.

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

Opener-gap is five bets short of 30. PT and the high-total under are
still at 14 and 13. Re-check when each reaches 30.

## Decision

Not shipped. `docs/betting_rule_2026-11-24.md` is unchanged. The bowl
board does not flag travel.
