# The reading scripts, as they were run

These scripts read the result files that came back from the GPU. They train nothing. Their code is kept as it was
run, so that every number of the report can be traced; only comments and usage lines were tidied afterwards. Paths
are given as arguments.

| Script | What it reads | What it gave |
|---|---|---|
| `check_zip.py` | the results of the 18 generators | checks of the files: all runs complete, settings stored in the generators, tables consistent |
| `readings.py` | the same | the readings R1 to R4, F1, F2, L1 of `SCORING.md` over all three seeds; the key numbers recomputed from the saved lines |
| `ranges.py`, `counts66.py` | the same | ranges over markets and seeds; how many of the 66 market-seed cases are clearly better or worse than replayed history |
| `chance_share.py` | the same | share of the final training loss that is its chance part (31 to 39%) |
| `check_by_period.py` | `by_period.csv` against `tomorrow.csv` | proof that the split by period reproduces the earlier table (966 numbers, no difference) |
| `show_cfg.py` | saved generators | the settings stored inside them |
| `memo_offline.py` | the saved lines of the 18 generators | how much the middle and the width of tomorrow's futures move from day to day |
| `memo_totals.py` | the six seed-0 generators | first run of the by-heart test |
| `memo_totals_v2.py`, `memo_totals_v3.py` | all 18 generators; the generators of rounds 1 and 2 | the by-heart test as later moved to `src/by_heart.py` (same numbers) |
| `memo_summary.py` | the tables of the by-heart test | agreement of the three seeds and the placebo check (now `src/by_heart_summary.py`) |
| `round1_check.py`, `round1_read.py` | the zip of round 1 | checks of the 8 runs; breaks by day, tomorrow's line by period, the course of day 1 during training, the extra score against an honest forecaster |
| `round2_read.py` | the zip of round 2 | the same for round 2, with the judging years left unread |
| `round3_choose.py` | the zip of round 3 | the written rule of round 3 applied: which setting of the narrow start is chosen |
| `final_read.py` | the zip of the final round | the statements F1 to F4 of `SCORING.md` |

Two notes for a reader of these scripts:

- In `round1_read.py` and `round2_read.py`, two columns of the block that recomputes day 1 (`upper`, `lower_silent10`)
  use two axes of the saved lines in the wrong order. They were never shown or used. The column that was used (`lower`)
  is right, and `final_read.py` uses the right order (checked against the table from the GPU run).
- `round1_read.py` also printed test-year and judging-year numbers of the four versions of round 1. None of those
  versions was a candidate for the final version.
