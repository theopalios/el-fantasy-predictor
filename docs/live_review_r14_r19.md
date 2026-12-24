# Live review: Rounds 14–19 (2026-27)

Written 24 Dec 2026 after Round 19 was scored. "Your squad" = the line-up actually followed
(Round 14 replay, then `my_squad` from md15 `0516Z`, md16 `0343Z`, md17, md18, md19).
Per-player detail is in `recommendations/2026-27/tracking.md`.

## Results

| Round | Expected | Actual | Hindsight best | % of best | Fresh best 11 (no trade limit) | Coach exp → actual | Captain exp → actual |
|------:|---------:|-------:|---------------:|----------:|-------------------------------:|:-------------------|:---------------------|
| 14 | 149.7 |  94.0 | 306.1 | 30.7 |  94.0 | Navarro 11.5 → −20 | Vezenkov 23.7 → 25.3 |
| 15 | 149.6 | 122.3 | 282.5 | 43.3 | 172.5 | Bartzokas 17.9 → +20 | Vezenkov 24.6 → 16.5 |
| 16 | 140.8 | 142.8 | 288.9 | 49.4 | 154.8 | Itoudis 12.1 → +25 | Bryant 21.3 → 15.4 |
| 17 | 142.8 | 161.4 | 284.8 | 56.7 | 177.1 | Martinez 14.0 → −5 | Maledon 19.6 → 39.0 |
| 18 | 146.3 | 128.1 | 296.9 | 43.1 | 109.6 | Jasikevicius 14.8 → +20 | Bryant 20.0 → 29.0 |
| 19 | 144.5 | 126.8 | 297.2 | 42.7 | 125.8 | Navarro 10.6 → +10 | Vezenkov 23.0 → 23.1 |
| **Avg** | **145.6** | **129.2** | 292.7 | **44.3** | **139.0** (47.8%) | 13.5 → 8.3 | 22.0 → 24.7 |

Backtest reference for this season (best 11, no injury news): 145.1 points, 49.7% over rounds
1–13; 143.6 points, 49.2% over rounds 2–19 in the 24 Dec re-run.
The fresh best 11 (139.0, 47.8%) is in line with that. The trade-limited squad trails it by about
10 points a round. Round 19 was an unlimited window and the two were level (126.8 vs 125.8).

## Where the expected points went (actual − expected, per round)

| Part | Gap |
|:-----|----:|
| 6 full-score players | −9.3 |
| Bench (×0.5) | −4.6 |
| Coach | −5.1 |
| Captain bonus | +2.7 |
| **Total** | **−16.4** |

## Findings

1. **The forecasts are about 11% too optimistic this season, and the real prices explain it.**
   The backtest re-run with the same optimizer shows that in historical seasons the picked players
   scored about what was forecast: gaps per round (players only) of −1.3, +6.6 and −3.2 for
   2023–2025. In 2026-27 the gap is −16.1 (rounds 1–13). The difference is that 2026-27 is the
   only season with real prices; earlier seasons use synthetic prices fitted on the same stats.
   With real prices the optimizer hunts players the model rates above their price, and the price
   knows something the model doesn't:
   - The regression actual = −0.81 + 0.75·model + 0.28·price has t = 3.1 on price.
   - Players in the top quintile of "model > price" under-deliver by 1.34 points each. The bottom
     quintile slightly over-delivers.
   - Scoring is also about 2% lower this season: 8.77 points per appearance vs 8.98 in 2025-26.
2. **Captaincy is the best-calibrated decision** (+2.7 a round above forecast). It is a top-end
   call where the model and the price agree.
3. **The bench leaks the most relative to its size.** It delivered about 35% below forecast, and
   4 of the 6 did-not-plays were bench players.
4. **The coach is a coin flip with a 45-point range.** It went 4 wins and 2 losses, in line with
   the forecast win rate, but the two losses (−20, −5) cost more than any player decision. The
   expected-value differences between coaches (3–5 points) are small next to that range.
5. **Availability is roughly calibrated. The did-not-plays were mostly bad luck.** 6 of 60 picks
   didn't play against 3.3 expected; the one-sided chance of 6 or more is about 0.12. Base rates
   from the deadline snapshots, rounds 14–19:

   | App status (player played the previous round) | Played |
   |:----------------------------------------------|-------:|
   | projected starter | 96% (n=586) |
   | projected bench | 87% (n=714) |
   | doubtful (0.5) | 29% (n=54); the DOUBTFUL override of 0.30 matches |
   | out (0) | 8% (n=216) |

   The model's probabilities for the players who didn't play (0.79–0.98) match these rates.
6. **Re-running on injury news is the most valuable manual step.** In Round 16 it was worth +23
   points: 142.8 vs 119.8.
7. **Trades:** players and coaches traded in scored 321.7 raw points against 121.5 for those
   traded out (+200 over 5 rounds).
   - Most of the gain came in rounds 15–17, largely from selling injured players.
   - The discretionary trades in rounds 18–19 broke even: 54.6 vs 54.3 and 60.8 vs 62.2.
8. **The hindsight best is driven by cheap players having a big night.** In Round 19:
   - Dainja: 8.2 credits, 39.6 points.
   - Baldwin: 6.6 credits, 29.7 points.
   - Procida: 5.8 credits, 28.0 points.

   45–50% of hindsight is the realistic target. The backtest ceiling for any forecast is about 50–56%.
9. **Ops: GitHub's scheduled runs fire up to 3 hours late.** The last snapshot before each
   deadline was 1–21 hours old; for Round 19 it was 21 hours.

## Changes worth making (in order)

Items 1 and 2 were built and tested on 24 Dec; see "Follow-up" below.

1. **Blend the price into the forecast.** Shrink expected points toward what the price implies,
   so the expected totals stop overshooting. Then test on 19 rounds whether it also improves the
   picks: in the 13-round backtest it did not add points (140.6 vs 142.2).
2. **Bench:** apply a reliability haircut, or prefer players with steady minutes.
3. **Use the app's projected starter/bench flag in P(plays)** (96% vs 87%), calibrated on the
   snapshots as they accumulate.
4. **Add a snapshot run closer to each deadline** to absorb the cron delay.
5. **Score a naive baseline live** (season-average squad) in `tracking.md`, so "does the model
   beat simple" is measured live and not only in the backtest.
6. **Multi-round lookahead for trades** (from the design doc's backlog).

## Follow-up (24 Dec): what the two fixes did

Both fixes are in `src/elfantasy/models/calibration.py` and were tested four ways on 2026-27.
Numbers are points per round against the uncalibrated model; ± is the standard error of the
paired difference.

| | Full backtest R2–19 | Players only R2–13 | Players only R14–19 | Live replays R14–19 |
|---|---:|---:|---:|---:|
| Falling-minutes haircut, every role | −4.0 | +13.4 ± 6.4 | +4.3 ± 4.4 | +17.2 ± 9.2 |
| Price blend | 0.0 | +2.5 ± 3.9 | −4.8 ± 2.0 | −6.1 ± 6.8 |
| Blend + haircut vs haircut alone | +3.3 | −4.0 | +5.4 | −4.5 |
| Haircut, bench only | −4.3 | | | −10.2 ± 6.8 |

- **Full backtest:** `docs/backtest_models.md`, with coaches and real coach prices.
- **Players only:** the same predictions with the coach left out.
- **Live replays:** each round replayed from its last pre-deadline snapshot, including the
  app's availability flags.

Calibration (actual − expected per round, 2026-27):

| | Players only R2–13 | Players only R14–19 | Live replays R14–19 |
|---|---:|---:|---:|
| Uncalibrated | −19.8 | −18.2 | −1.6 |
| Haircut | −1.4 | −8.3 | +20.7 |
| Blend | −3.5 | −8.6 | +5.7 |
| Blend + haircut | +7.5 | +10.8 | +28.9 |

**Decision.** The haircut (every role) is on by default. It was positive in three of four tests
this season and neutral in 2023–25 (+1.9, −1.1, −0.3), and it also removes most of the
over-optimism. Its ramp was read off the same picks, so part of this is in-sample; keep
watching it in `tracking.md`.

The price blend stays available (`price_blend=True`, `--price-blend`, notebook `PRICE_BLEND`)
but is off: it adds no points, and on top of the haircut it double-corrects the expected totals.

The bench-only haircut was worse in every test. It pushes falling-minutes players into the
starting five, where their over-forecast counts double. It remains an option (`haircut="bench"`).

