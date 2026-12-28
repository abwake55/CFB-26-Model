# Improvement backlog

One idea per pass. Choose cutoffs on 2019–2023 only. Score 2024–2025 once.
Promote a signal to 1u only after 50+ live bets with mean CLV > 0 against
both the consensus close and the sharp close, and ATS ≥ 52.4%. Demote to
paper if live CLV is ≤ 0 after 30 bets. New signals start as paper or 0.25u.
Do not redo a row in the tested list unless the data definition changed.

## Tested — do not redo

| Idea | Result | Where |
|---|---|---|
| Same-season final SP+ as a feature | Leak. Fixed by shifting to prior-season SP+. Main-model spreads at edge ≥3 are 51.8% / −1.2% ROI (2019–25) and stay paper. | `docs/leak_fix_2026-11-24.md` |
| Closing spread as a feature; observed game-day weather in training | Removed. | same |
| LightGBM `num_leaves` 63 vs 15 vs 7 | 7 won on out-of-sample MAE. | same |
| Platt and isotonic on win probability | Neither cleared the ship bar. Probabilities left as-is. | `docs/calibration_2026-11-24.md` |
| Key-number margin pricer as a bet filter | Holdout cover Brier does not beat a coin flip. Do not size or filter by the pricer's EV. | `docs/key_number_pricing.md` |
| Main model at the close, edge ≥2–6 | Dev and the dev-chosen rule lose to −110. Paper only. | `docs/spread_research_2026-11-24.md` |
| Main model at the opener, edge ≥4 | Dev +4.52%. Holdout 26-33, −15.87%, CLV −0.08. | same |
| Opener-anchored residual | Holdout −5.63% ROI. | same |
| Market-free margin vs opener, gap ≥11 | Small-n holdout positive. Superseded by the gap ≥5 flag below. | same |
| Blend of main and opener-anchored, edge ≥3 | Holdout 124-124, −4.55%. | same |
| In-season ratings as residual features (18 settings) | Every setting worsened dev residual MAE. Not adopted. | same |
| In-season ratings inside the market-free margin (pr 0.8, λ 2) | Adopted as the opener-gap model. Flag at \|gap\| ≥ 5. Holdout ROI still negative (−0.99%, CLV +0.42). Paper or 0.25u. | `src/opener_gap.py` |
| Pre-kickoff QB stability features | Did not lower holdout error enough to adopt. | spread research |
| Confirmed starter as a feature | Lowers error but the starter is not known at the opener. Game-day check only. | `docs/bowl_module_2026-11-24.md` |
| Regular-season "primary QB out" as a bet | Close already prices it. Dev cover vs close +0.28 ± 0.54. Not a signal. | same |
| Segment rules on main-model edge ≥3 (weeks, home, P4, dogs, conference) | A few dev-and-holdout positives. None beats 52.4% after the ~32 tests. Leads, not rules. | `outputs/research/segments.csv` |
| Bet only when the line moves toward the model | Did not hold. The against-the-move slice was one of ~20 filters. Not a rule. | spread research §5 |
| Sharp vs soft, 2026 archive only | \|gap\| ≥ 0.5: 58-48-2, +4.46%, p=0.35. Not significant. Needs a paid sharp history to extend backward. | same |
| Prediction Tracker: consensus gap, Massey, Sagarin, low-disagreement filters | Weaker than FPI or failed the holdout. | `docs/prediction_tracker_signals_2026-11-24.md` |
| PT FPI − opener gap ≥ 7 | Adopted at 0.25–0.5u. Dev 133-88-4, +14.89%, CLV +2.71. Holdout 50-39-2, +7.25%, CLV +0.80. Live 2026 still n=6. | `models/pt_rule.json` |
| High-total under, close ≥ 65 | Best dev ROI, holdout 23-26, −10.39%. Not used. | `docs/high_total_under_2026-11-24.md` |
| High-total under, first total ≥ 60 | Adopted at 0.25u. Holdout at the opener 118-90-1, +8.30%, CLV +0.70. | `src/high_total_under.py` |
| Lookahead and sandwich spots | The old lift was the SP+ leak. With prior-season SP+ they add no demonstrated out-of-sample spread value. | `src/situational.py`, leak-fix doc |
| Bowl adjustment (QB change, coach, portal), 27 variants, \|adj\| ≥ 2 | Holdout 29-18-1, +17.4%, but p≈0.06 after the search. Paper only. CLV is 0 at the close. | `docs/bowl_module_2026-11-24.md` |
| Bowl portal counts | Slope on the cover margin ≈ 0. | same |
| Draft rounds 1–3 as an opt-out proxy | Post-hoc. Research only. Never a live rule. | same |
| Opener-gap and PT FPI inside bowls | Holdout opener-gap 13-22. PT 1-5. Paper only in bowls. | same |
| Bowl underdogs, and underdogs of 7+ | Negative in dev and holdout. | same |
| Bowl rest: bet the more-rested side, gap ≥ 7 days | **Fail.** See the 2026-11-30 entry below. | `docs/rest_advantage_2026-11-30.md` |
| High-total under (first total ≥ 60) inside bowls / CFP | **Fail.** Dev 24-33, −19.62%. Holdout 4-4, n=8. Stays 0u in bowls. See the 2026-12-07 entry. | `docs/bowl_high_total_under_2026-12-07.md` |
| Every bowl under (no threshold) | Context only. Dev 89-98-1, −9.14%; holdout 49-43, +1.68%. Not a signal. | same |
| Bowl spread line move: follow PT open→midweek, 4 cutoffs, \|move\| ≥ 2 | **Ship, paper, 0u.** Dev 40-29-1, +10.67%, CLV +0.14, n=70. Holdout 23-10-2, +33.06%, CLV +0.54, n=35. Not 0.25u. See the 2026-12-14 entry. | `docs/bowl_line_move_2026-12-14.md` |
| Bowl travel: bet the closer campus, 4 cutoffs, gap ≥ 500 miles | **Fail.** Dev 47-37-1, +6.82%, CLV +0.55, n=85. Holdout 10-24-1, −43.85%, CLV −0.61, n=35. Not shipped. See the 2026-12-21 entry. | `docs/bowl_travel_2026-12-21.md` |
| Bowl total line move: follow the open-to-close total move at the close, 4 cutoffs, \|move\| ≥ 3 | **Fail.** Dev 2021–23 (no 2019–20 bowl openers) 29-28, −2.87%, n=57; every cutoff lost on dev. Holdout 14-11, +6.91%, n=25. Live 2026 2-5-1. Not shipped. See the 2026-12-28 entry. |  `docs/bowl_total_move_2026-12-28.md` |

## 2026-11-30 — bowl rest advantage (fail)

Bet the more-rested team in FBS bowls when the uncapped rest gap is at least
T days. Four cutoffs on 2019–2023 (7, 10, 14, 21). Only ≥7 had n ≥ 30, so it
was the chosen rule. Dev opener 21-21-0, 50.00%, −4.55% ROI, CLV −0.988,
n=42. Holdout 2024–25 scored once: opener 6-16-0, 27.27%, −47.93% ROI, CLV
−1.136, n=22. Same tickets at the close: dev 22-18-2 (+5.00%), holdout
6-15-1 (−45.45%). Not shipped.

Do not promote the mirror (bet the shorter-rested side) off this run. Dev
opener was 21-21, so the mirror is the same losing price. The holdout mirror
is 16-6 only because the pre-specified side failed.

## 2026-12-07 — high-total under in bowls (fail)

The adopted regular-season rule (first total ≥ 60) applied to FBS bowl / CFP
games, threshold inherited and not re-fit (one rule plus an all-unders
context row; two rules total). Dev 2019–23: 24-33-0, 42.11%, −19.62% ROI,
CLV +1.03 on the 34 games with an opener (2019–20 have no CFBD bowl
opening totals and were graded at the close), n=57. Holdout 2024–25 scored
once: 4-4-0, 50.00%, −4.55%, CLV +0.41, n=8. Not shipped. High bowl totals
drop before kickoff (opt-out pricing) yet still go over the opener. No 2026
bowls have been played, so there is no live check yet.

Live ledger read on the same day (no demotions — no small-stake signal has
30 graded bets): high-total under n=11, 3-8, CLV −0.09 consensus / +0.25
sharp (6); opener-gap n=24, 13-10-1, CLV +1.08 / +1.70; PT FPI n=14, 9-5,
CLV −1.46 / −1.50 at the bet line (+0.50 / +0.62 at the opener). Re-check
the high-total under and PT CLV when each reaches 30.

## 2026-12-14 — bowl spread line movement (shipped, paper, 0u)

Follow the Prediction Tracker open-to-midweek spread move in FBS bowls
when the move is at least T points. Bet that side at the midweek number.
Four cutoffs on 2019–2023 (1, 2, 3, 4). Direction was follow, not flipped.
Chosen cutoff: **2**, the highest dev ROI among the three eligible
cutoffs. ≥4 had n=20 and was ineligible. Dev at the midweek line: 40-29-1,
57.97%, +10.67% ROI, CLV +0.136, n=70. Holdout 2024–25 scored once:
23-10-2, 69.70%, +33.06% ROI, CLV +0.536, n=35. Same tickets at the close:
dev 39-30-1 (+7.91%), holdout 21-13-1 (+17.91%). Median CLV is 0 in both
windows. Shipped as paper, stake 0, in `models/bowl_line_move.json` and
the bowl ledger. Not raised to 0.25u: four cutoffs, median CLV 0, and
2022–23 dev seasons are not above 52.4%.

No 2026 bowl has a final score (40 on the board, 0 graded), so there is
no live check. The 1-point cutoff lost on dev (−2.93%) and was not the
rule. Do not promote the fade: those same dev tickets are 29-40-1.

Live ledger read the same day (no demotions — nothing has 30 graded bets):
high-total under n=13, 4-9, CLV −0.23 consensus / +0.25 sharp (6);
opener-gap n=25, 14-10-1, CLV +1.12 / +1.70; PT FPI n=14, 9-5, CLV −1.46
/ −1.50 at the bet line (+0.50 / +0.62 at the opener). Re-check PT and
the high-total under when each reaches 30.

## 2026-12-21 — bowl travel / proximity (fail)

Bet the team whose campus is closer to a neutral-site FBS bowl venue when
the distance gap is at least T miles. Four cutoffs on 2019–2023 (300, 500,
750, 1000). Direction was the closer team, not flipped. On-campus CFP
first-round games and other `neutral_site` false bowls were excluded.
Chosen cutoff: **500**, the highest dev ROI among the three eligible
cutoffs. ≥1000 had n=28 and was ineligible. Dev opener 47-37-1, 55.95%,
+6.82% ROI, CLV +0.553, n=85. Holdout 2024–25 scored once: opener
10-24-1, 29.41%, −43.85% ROI, CLV −0.607, n=35. Same tickets at the
close: holdout 10-23-2 (−42.15%). Not shipped.

Do not promote the mirror (bet the farther team) off this run. The
holdout mirror is 24-10-1 only because the pre-specified side failed.

2026 unseen: 4 completed neutral-site bowls, 2 flagged at 500 miles,
0-2. Small n. The paper line-move rule on the same bowl ledger is 3-1,
mean CLV −1.25.

Live ledger read the same day (no demotions — nothing has 30 graded bets):
high-total under n=13, 4-9, CLV −0.23 consensus / +0.25 sharp (6);
opener-gap n=25, 14-10-1, CLV +1.12 / +1.70; PT FPI n=14, 9-5, CLV −1.46
/ −1.50 at the bet line (+0.50 / +0.62 at the opener). Re-check
opener-gap, PT, and the high-total under when each reaches 30.

## 2026-12-28 — bowl total line movement (fail)

Follow the open-to-close total move in FBS bowls at the closing total: a
drop means under, a rise means over. Four cutoffs on dev (1, 2, 3, 4).
Direction was follow, not flipped. Dev is 2021–2023 only, because CFBD has
no bowl opening totals for 2019–20. All four cutoffs lost on dev. Chosen
cutoff: **3**, the highest (least negative) dev ROI. Dev 29-28-0, 50.88%,
−2.87% ROI, n=57. CLV is 0 by construction because the bet is at the close.
Holdout 2024–25 scored once: 14-11-0, 56.00%, +6.91% ROI, n=25. Live 2026:
2-5-1, n=8. Not shipped. The holdout is mildly positive but cannot rescue a
dev loss, and 14-11 is noise.

Do not promote the fade (bet against the total move) off this run. The dev
fade is the mirror of a losing dev rule, and it was not scored on the
holdout as its own rule.

Live ledger read the same day (no demotions — nothing has 30 graded bets):
high-total under n=13, 4-9, CLV −0.23 consensus / +0.25 sharp (6);
opener-gap n=25, 14-10-1, CLV +1.12 / +1.70; PT FPI n=14, 9-5, CLV −1.46
/ −1.50 at the bet line (+0.50 / +0.62 at the opener). Unchanged since
Dec 21. Bowl paper: adjustment 7-5 (CLV +1.79, n=12), line move 10-7
(CLV −0.12, n=17).

## Open — not yet a pre-specified test

- Regular-season rest or bye weeks, as their own rule. Thresholds on
  2019–2023, one score on 2024–2025. The 7-day cutoff has already been
  applied to the 2026 regular-season ledger (live, both teams in the SP+
  file: 21-15-2, +11.36% ROI at the close, CLV −0.083 on 6 openers). That
  slice is spoiled as an unseen check. It is not evidence.
- Pre-kickoff opt-outs. CFBD has no opt-out feed. The draft proxy is already
  marked research-only because the draft happens after the bowl.
- A real injury or depth-chart feed, if one is licensed. The game-day QB
  check is still "likely," not confirmed. SportsDataIO's college injury
  endpoint exists and does not publish a price (quote only). Do not buy it
  from this note.
- Historical Pinnacle / sharp closes, for the promotion rule's sharp-CLV
  leg. The Odds API historical endpoint is paid. On 2026-11-30 the public
  plans were $30/month (20,000 credits), $59 (100,000), $119 (5 million),
  $249 (15 million). A historical snapshot costs 10 credits per region per
  market, and Pinnacle is in the EU region, not `us`. This rest test did
  not need it. The free credit budget was not spent.
- Departing head coach who still coaches the bowl (lame duck), as opposed to an interim. CFBD coach rows do not say who coached the bowl when the successor was hired before kickoff, and next-season coach rows include later interims, so the label is not reliable yet.
