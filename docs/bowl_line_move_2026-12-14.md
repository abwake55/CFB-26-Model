# Bowl spread line movement — December 14, 2026 (shipped, paper)

**Result: shipped at 0 units.** Not a 0.25u bet. No stake was raised.

Question, fixed before any 2024–25 score: in FBS bowl and CFP games, does a
move from the opening spread to Prediction Tracker's midweek spread leave
anything at that midweek number? The bowl module found that opener-to-close
moves point the same way as QB and coaching news, and that the close still
does not fully price that news. This test bets **with** the move. It is not
the regular-season filter that required the line to move toward the model,
and it does not use the bowl-adjustment features.

## Protocol

- Universe: FBS vs FBS postseason games with a score, a PT opener, a PT
  midweek line, and a close. Close = CFBD consensus spread, else the
  provider median, else PT's updated line. On the dev sample every close
  was CFBD (177 of 177).
- Direction, fixed before the holdout: **follow** the move. It was not
  flipped. Move = PT open − PT midweek, home-spread convention (negative =
  home favored). A positive move means the midweek number moved toward the
  home side; the bet is home at the midweek number.
- Cutoffs tried on 2019–2023 only: 1, 2, 3, 4 points (**4**). A cutoff
  needed dev n ≥ 30. The highest dev ROI at the midweek line won.
  2024–2025 was scored once, at that cutoff only.
- Flat −110. ROI = `(wins − 1.1·losses) / (1.1·(wins+losses))`. CLV =
  `side · (midweek − close)` in points. Positive CLV means the midweek
  number beat the close.
- Sign check: 2019 Peach Bowl, LSU home vs Oklahoma, close −12.5, PT open
  −10, PT midweek −13.5. The line moved toward LSU.
- Reproduce: `python3 scripts/research/bowl_line_move.py`. Numbers below are
  from `outputs/research/bowl_line_move_summary.json`.

On dev games with both PT lines and a close (n=177) the median absolute
move is 1.5 points, the 75th percentile is 2.5, and 15.3% of games did not
move.

## Dev grid (midweek)

| Move | n | W-L-P | Win % | ROI | CLV | Eligible |
|---|---:|---|---:|---:|---:|---|
| ≥1 | 120 | 60-58-2 | 50.85 | −2.93% | +0.177 | yes |
| **≥2** | **70** | **40-29-1** | **57.97** | **+10.67%** | **+0.136** | **yes, chosen** |
| ≥3 | 39 | 20-18-1 | 52.63 | +0.48% | +0.353 | yes |
| ≥4 | 20 | 11-8-1 | 57.89 | +10.53% | +0.388 | no (n<30) |

Chosen cutoff: **2 points**. One-point moves lose. The same 70 tickets at
the close: 39-30-1, 56.52%, +7.91% ROI, mean cover +3.74. Median cover at
the midweek number is +3.0. Median CLV is 0. Only 47.1% of the bets beat
the close, so the mean CLV is a few larger moves, not a steam rule.

By season at ≥2, not used to pick the cutoff: 2019 7-1-0 (CLV −0.81, n=8),
2020 7-4-0 (CLV +0.50, n=11), 2021 8-5-1 (CLV +0.93, n=14), 2022 5-7-0
(CLV −0.67, n=12), 2023 13-12-0 (CLV +0.22, n=25). Dropping 2020, which
was not used to choose the cutoff: 33-25-1, 56.90%, +8.62% ROI, CLV
+0.068, n=59.

The fade (bet against the move) on these same dev tickets is 29-40-1,
−19.76%, CLV −0.136. It was not a candidate and it was not scored on the
holdout as its own rule.

## Holdout 2024–2025, scored once at ≥2

| Line | n | W-L-P | Win % | ROI | CLV | Median cover |
|---|---:|---|---:|---:|---:|---:|
| Midweek (the bet) | 35 | 23-10-2 | 69.70 | +33.06% | +0.536 | +3.0 |
| Same tickets at the close | 35 | 21-13-1 | 61.76 | +17.91% | +0.536 | +3.25 |

By season at the midweek number: 2024 13-4-1 (+45.99%, CLV +1.58, n=18);
2025 10-6-1 (+19.32%, CLV −0.57, n=17). Median CLV on the pooled holdout
is 0, and only 42.9% of bets beat the close. 2025's CLV is negative. The
69.70% win rate is 23 wins in 33 decided games. That rate will not hold.

## Why it ships, and why the stake is 0

The ship bar was set before the holdout: dev n ≥ 30, dev win % > 52.4,
dev ROI > 0, dev CLV > 0, and the same on the holdout with n ≥ 20. Both
windows clear it. The same tickets still win at the close, in dev and in
the holdout, so this is not only "you got an earlier number." A 1-point
move does not work, which is what a noise threshold should look like.

It does not go to 0.25u. Four cutoffs were tried. Mean CLV is small,
median CLV is 0, and two of the five dev seasons (2022, 2023) are not
above the 52.4% break-even. The bowl adjustment, with a similar holdout
shape, stayed paper for the same kind of reason. Promotion to 1u still
requires 50+ live bets, mean CLV > 0 against both the consensus close and
the sharp close, and ATS ≥ 52.4%. There is no historical sharp close in
this file.

## Live rule

`models/bowl_line_move.json` freezes the threshold at 2. `src/bowl_line_move.py`
flags a bowl when `|pt_open − pt_midweek| ≥ 2` and records the side the
midweek number moved toward, at that midweek number. `scripts/bowl_board.py`
reads the cached Prediction Tracker file (the line-snapshot job already
refreshes it). It does not add an Odds API call. The bowl ledger
(`outputs/predictions/ledger_2026_bowls.csv`) stores `line_move_side`,
`line_move_line`, and `line_move_ts`, refreshes them until kickoff, then
grades cover and CLV against the last pre-kickoff spread. Stake is 0 in
`src/paper_bankroll.py`, in bowls and out of them. This signal is bowls only.

**Live check.** No 2026 bowl has a final score (40 games are on the board,
0 graded). There is no unseen live record yet. The next daily bowl-board
run records the paper flags. It does not send the newsletter.

## Demotions

None. Recomputed from `outputs/predictions/ledger_2026_summary.json` (live
rows, bets graded at the line that was logged). No small-stake signal has
30 graded bets.

| Signal | Live n | W-L-P | CLV | Sharp CLV |
|---|---:|---|---:|---:|
| CORE unders | 1 | 0-1-0 | +0.50 | — |
| PT FPI ≥7, at the bet line | 14 | 9-5-0 | −1.46 | −1.50 (n=13) |
| PT FPI ≥7, at the opener | 14 | 10-4-0 | +0.50 | +0.62 (n=13) |
| Opener-gap | 25 | 14-10-1 | +1.12 | +1.70 (n=15) |
| High-total under | 13 | 4-9-0 | −0.23 | +0.25 (n=6) |

PT's bet-line CLV is negative while the same bets at the opener are
positive. That is a price problem, not a 30-bet demotion. High-total
unders are 4-9 with consensus CLV −0.23 and sharp CLV still positive on
6 games. Demote only after 30 live bets with CLV ≤ 0. Re-check both when
they get there.

## Correction, December 16, 2026: bad PT lines on the live board

Prediction Tracker's live file carried values that are not spreads for two
2026 bowls. For the San Juan Bowl (Fresno State vs South Alabama) `lineopen`
was 54.5, the game total, so the board read pt_open 54.5 and a move of 59.0
and flagged Fresno State -4.5. For the Pinstripe Bowl (Northwestern vs
Virginia) `linemidweek` was -42, so the board read pt_midweek 42.0 and a move
of -41.0 and listed "Virginia -42.0". `src/bowl_line_move.py` now rejects a
PT market value that cannot be a spread: over 60 points, or at least 30
points, within 5 of the game total (or with no total known) and at least 15
points from every other line. A rejected opener falls back to the CFBD
`spread_open`; a rejected midweek line is blanked, since it is the bet line.
A move of 30 or more never flags. With the fix, San Juan is -6 to -4.5, a
move of -1.5 toward South Alabama, and does not flag. Pinstripe has no
midweek line and does not flag. Both were removed from the bowl ledger and
`outputs/picks/bowls_2026.json`. Stake stays 0.

The backtest reads the season files (`data/processed/pt_lines.csv`), not the
live file. No 2019-2025 bowl has a PT opener or midweek line of 30 or more
(the largest is 22.5), and the largest move is 13.5. The research script now
applies the same guard, and rerunning it leaves every result unchanged:
dev at 2 points 40-29-1, 57.97%, +10.67% ROI, CLV +0.136; holdout 23-10-2,
69.70%, +33.06% ROI, CLV +0.536. The cutoff stays 2 and the rule stays paper.
