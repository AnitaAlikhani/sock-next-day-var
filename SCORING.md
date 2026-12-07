# How the generators are scored

Training gives one generator per data set and seed. A generator can write possible futures, and nothing more.
The scoring code asks every generator the question of this project and writes the answers into tables.
It trains nothing and changes no generator.

**The question:** shown 5 real days, how good is the generator's 5% loss line for the next days, and is the first
generated day as reliable as the later ones?

Words used here: a **loss line** is the level that the return should fall below on only 5% of days (in risk
management: the Value-at-Risk forecast). A **break** is a day on which the return falls below the line; 5% of days is
right. The **quantile score** is the standard score for such a line; smaller is better. **Frozen** means that every
number of a method comes from the training years (2009 to 2016) and is never updated.

## The eight checks

| # | Check | What is asked | For | File |
|---|---|---|---|---|
| 1 | Tomorrow's line | Is day 1 of the futures a good 5% line for tomorrow? Compared with six reference methods | every market of every set | `score.py` |
| 2 | By day of the path | The same count for day 1, 2, 3, 5, 10 and 20 of the futures | every market of every set | `score.py` |
| 3 | The first memory | How far is the generator's memory at the start from the memories it uses later in a path? | every generator | `score.py` |
| 4 | What the 5 days fix | How much of the spread of the 1-day return and of the 64-day total is decided by the 5 known days? | every market of every set | `score.py` |
| 5 | Ten silent days | Let the generator run 10 days first, throw them away, then read tomorrow's line. No retraining | every market of every set | `score.py` |
| 6 | Realism | The three scores of the public SOCK code on 69-day paths | every generator | `score.py` |
| 7 | Fitting start | Start from memories the generator reached by itself and that fit the 5 known days | every market of every set | `fitting_start.py` |
| 8 | Training-loss test | Does the training loss notice whether the first generated days are right? | every generator | `loss_test.py` |

## The reference methods (`baselines.py`)

| Name | What it is |
|---|---|
| Replayed history, training years | The 5% point of all training returns. One fixed line. **0% on the scale** |
| Replayed history, last 250 days | The 5% point of the 250 returns before the day |
| GARCH | GARCH(1,1) fitted on the training years, with the training years' own standardised returns. **100% on the scale** |
| CAViaR | The asymmetric-slope model of Engle and Manganelli (2004), fitted on the training years |
| Linear model on the 5 days | Linear quantile regression on the same 5 days of every market that the generator is shown |
| Small network on the 5 days | A network with two layers of 32 units on the same inputs, mean of 5 seeds |

The **place on the scale** of a method is how much of the way from replayed history (0%) to GARCH (100%) its quantile
score covers. It is only reported where GARCH is better than replayed history beyond the bootstrap interval.
The column `better_than_history_pct` is always reported.

## Settings, fixed before any of the new generators was scored

- Lines at 5% (lower) and 95% (upper). 1,000 futures per day. Days of the path: 1, 2, 3, 5, 10, 20. Silent days: 10.
- Training years end on 2016-12-31. Test years: 2017 to 2024.
- Intervals: moving-block bootstrap over days, blocks of 20 days, 2,000 draws.
- Check 4: every training day, 96 runs of 64 days. Check 3: the memories of 400 of these days. Check 6: 5 repetitions.
- Check 7: 8 paths per training day, memories of day 25 to 64, 50 nearest memories, 20 draws each.
- Check 8: all training paths, 6 draws, one draw of the random kernels.
- CAViaR: 20,000 random starting points, the best 10 polished. Network: at most 3,000 rounds, 5 seeds.

One setting was changed against an earlier trial: check 4 used 400 training days then. Repeated
draws of 400 days differed by up to 0.1 for the same generator, so every training day is used now. This was decided
on earlier trial generators, before any generator of this project was scored.

## How the numbers will be read (written before the new generators were scored)

A band of 3.5% to 6.5% counts as "the count is right" (5% is expected).

- **R1** "The first day lies outside the band" for a market if the breaks of day 1 on test years lie outside the band in every seed.
- **R2** "The difference sits at the start" for a market if, on training years, day 1 is outside the band and day 10 and
  day 20 are inside, in every seed.
- **R3** "Ten silent days bring the count into the band" for a market if the breaks on training years are inside the band in every seed.
- **R4** "The generator carries usable information about tomorrow" for a market if its place on the scale on test
  years is above 30% in every seed (as trained, and separately with 10 silent days).
- **F1** "A fitting start brings the count into the band" if its breaks on training years are inside the band in every seed.
- **F2** "The core of the generator carries usable information" if the place of the fitting start on test years is
  above 30% in every seed and the control (random memories) stays below 15%.
- **L1** "The training loss does not see the difference at the start" if true days help the loss no more at days 1 to 3
  than at days 30 to 32, in every seed.

Anything else is reported as it is: which markets and which seeds. A data set where a statement does not hold is
reported as plainly as one where it holds.

## How to run it

```bash
python src/score_all.py --quick      # small size, a few minutes: only to see that everything works
python src/score_all.py              # full size, every data set that has finished generators in runs/
```

A GPU is not required but makes it much faster. Single parts can be run alone, for example
`python src/score.py --returns data/fx_returns.csv --ckpt "runs/fx_seed*/generator_final.pt"`.

## What comes out (folder `results/<set>/`, and joined over all sets as `results/all_<table>.csv`)

| Table | One row per | Main columns |
|---|---|---|
| `tomorrow.csv` | market, line, period, method (and seed) | breaks, quantile score, better than history, place on the scale, intervals |
| `by_day.csv` | market, line, period, generator, day of the path | breaks, width and movement of the middle of the futures |
| `memory.csv` | generator, day of the path | share of the memory fixed by the 5 known days, distance to the memories of day 40 |
| `fixed_share.csv` | generator, market, with or without silent days | share of the spread fixed by the 5 known days (1 day, 64 days) |
| `realism.csv` | generator, period, with or without silent days | the three realism scores |
| `fitting_start.csv` | market, line, period, generator, kind of start | as in `tomorrow.csv` |
| `loss_test.csv`, `loss_test_summary.csv` | generator (and set of paths) | training loss of each set of paths; benefit of true days |
| `reference_lines.npz`, `sock_lines.npz` | | the day-by-day lines, so that every table can be recomputed |
| `summary.txt` | | a plain-text reading with the statements R1 to R4 |

## How this code was tested (on a CPU)

The code was run on five earlier trial generators (trained with different training code, S&P 500,
VIX and a stand-in gold series). They served as known cases: the code had to give the
numbers already known for them. The trial generators are not part of the results of this project.

| What | Known value | This code |
|---|---|---|
| Reference methods, S&P 500, test years: replayed history / GARCH (quantile score) | 16.69 / 13.36 | 16.69 / 13.36 |
| Training-loss test, one generator, same settings (eight losses) | stored values | equal to all printed digits |
| S&P 500, day 1 breaks on test years, five generators | 13.0 to 15.7% | 12.3 to 16.6% (every third day, 500 futures) |
| S&P 500, one generator at full size, breaks on training years for day 1 / 2 / 3 / 5 / 10 / 20 | 12.6 / 10.3 / 5.2 / 5.9 / 5.2 / 5.6% | 12.5 / 10.1 / 5.2 / 5.7 / 5.0 / 5.4% |
| The same generator with 10 silent days, test years: breaks / place on the scale | 6.3% / 46% | 6.2% / 47% |
| S&P 500, memory at the start: share fixed / distance | 96 to 99% / 8.2 to 11.6 | 95 to 99% / 9.0 to 11.3 |
| S&P 500, fitting start on test years, one generator: breaks / place | 7.5 to 8.2% / 35 to 45% | 7.8% / 48% (every fourth day) |

Also tested: a data set with four markets, and `score_all.py --quick` from start to end on two data sets.

Not tested: anything on a GPU, and the six new data sets.

Later the code ran on a GPU (NVIDIA RTX PRO 4500) for all six data sets and 18 generators. Checks 7
and 8 were run for every data set, not only for IDX. The tables were recomputed from the saved day-by-day lines
(2,016 numbers, largest difference 0.0002 points), and the three generators scored on both days gave identical numbers.

## Changed versions of the training: the rule and round 1

Written after the 18 generators were scored and before any changed version was trained.

**Where this starts.** With the method of the paper the first generated day lies outside the band in 22 of 22 markets (R1). A second
look at the saved lines showed how: on day 1 the middle of the futures moves from day to day by 0.3 to 1.6 times the size
of real daily moves, but hardly follows the real return (correlation 0.06 on training days, 0.02 on test days), and the
futures are 35 to 81% as wide as a fixed normal line. The training loss compares averages pooled over all starting days,
so it cannot tell spread that is random from spread that is tied to the 5 known days. And 31 to 39% of the final loss is
the part that comes from chance alone (variance of the paired differences / batch size); that part is smaller for a
generator that is over-confident for each starting day. This is a reading, not a result. Round 1 tests it.

**The rule for choosing.** The test years are cut in two (`by_period.py`):

| Period | Years | Use |
|---|---|---|
| Choosing years | 2017 and 2018 | every choice between versions |
| Judging years | 2019 to 2024 | looked at once, at the end, for the version that was chosen |

For the unchanged method the years 2017 to 2024 have already been seen as a whole. For every changed version the judging
years are untouched.

**The pass mark.** The first day is *right* in a market if its breaks of the 5% line on training years lie inside
3.5% to 6.5% for every generator of the version (the same band as R1 to R3). Versions are ranked by the number of markets
where it is right. Ties are broken by "better than history" of tomorrow's line on the choosing years, averaged over the markets;
GARCH is shown next to it. A version is said to *get the start right* if the first day is right in at least 5 of the 7
markets of round 1.

**Round 1: what is run.** Four versions, each on IDX and FI (the banks), seed 0, everything else as for the 18 generators:

| Version | What is changed |
|---|---|
| `plain` | nothing (the method of the paper, trained again on the machine of round 1) |
| `corr` | the option `bias_correction` of the public script is on: the chance part of the loss is subtracted |
| `score3` | the first 3 generated days are also scored against the 3 days that really followed (energy score, weight 0.01) |
| `corr_score3` | both |

The four versions are the four combinations of two changes, so each change can be read alone and together with the other.
Every run keeps a copy of its generator every 5,000 steps; `steps_check.py` repeats a light form of check 2 on every
copy, to see how day 1 develops during training. All eight checks are run on the final generators (`score_versions.py`).

**What round 1 can and cannot show.** One seed per version shows whether a change clearly brings the first day into the band (the
difference is 9 to 32% against 5%; seeds differ by far less). It cannot rank versions that are close. A statement "in every seed"
needs three seeds and is left to the final round, which also adds FX, a data set that is not used for choosing.

## Round 2: versions against learning by heart (written after round 1 and before any run of round 2)

**What round 1 showed.** No version passed the pass mark at the end of training (0 of 7 markets each). The authors'
correction (`corr`) left the first day as it was. The extra score (`score3`) made the generator learn the training days
by heart: in the by-heart test the middle of its day-1 futures follows the real return with a correlation of 0.69 to 0.93
in the training years and of about 0 in the test years (plain: 0.00 to 0.11), and its day-1 breaks on the test years rose
to 17 to 28%. The copies saved during training (light check on training days) showed the first day inside the band in
7 of 7 markets at step 10,000 and in 0 to 2 markets from step 30,000 on.

**Round 2: what is run.** Four versions, each on IDX and FI (the banks), seed 0, 100,000 steps, a copy every 5,000 steps.
The extra score is the one of round 1 (energy score of the first 3 days, weight 0.01). All new settings are first
guesses and were not tuned.

| Version | Extra score | The change | Setting |
|---|---|---|---|
| `pull` | no | the first memory has to stay inside the range of normal memories (those of generated days 25 to 40); only the part outside is punished | weight 0.01, limit 2 (a normal memory has about 1) |
| `score3_pull` | yes | the same | the same |
| `score3_narrow` | yes | the start network does not see the 5 known days, only 2 numbers made from them, with noise | each number between -1 and 1, noise 0.25 |
| `score3_blur` | yes | the start network sees the 5 known days with noise added | noise of size 1 (the data have size 1) |

`narrow` and `blur` act in training and in use, so every check uses the generator exactly as it was trained. `pull`
changes only the training. `pull` without the extra score shows whether the extra score is needed at all.

**The pass mark of round 2.** Read at the end of training (step 100,000). A version passes if both hold:

1. *Right:* as in round 1. The first day is right in a market if its breaks of the 5% line on training years lie
   inside 3.5% to 6.5%; the version gets the start right if this holds in at least 5 of the 7 markets.
2. *Not by heart:* in the by-heart test (the middle of 48 futures against the real return, 1 day ahead) the correlation
   in the training years is at most 0.20 in every market. Round 1 gave 0.00 to 0.11 for plain and 0.69 to 0.93 with the
   extra score, so 0.20 separates the two cleanly.

Versions that pass are ranked by the number of markets where day 1 is right; ties are broken by "better than history" of tomorrow's
line on the choosing years 2017 to 2018, averaged over the 7 markets. The best one goes into the final round (3 seeds,
100,000 steps). The judging years 2019 to 2024 are looked at once, for the final version only.

**If no version passes.** The final version is `score3` stopped early. Its stopping step is chosen from the saved copies
of round 1: the step with the most markets where day 1 is right on training years at full size (every day, 1,000 futures); ties are
broken by "better than history" on 2017 to 2018, averaged over the 7 markets. Nothing of 2019 to 2024 is computed for
the copies.

**What round 2 can and cannot show.** One seed, two data sets and untuned settings. A change that fails here has failed
with this setting; that is not proof that it cannot work. A change that passes has to pass again with three seeds.

## The final round (written after round 2 and before any run of the final round)

**What round 2 gave, read with its pass mark** (step 100,000; training years; 7 markets; seed 0):

| Version | Markets with day 1 right | Day-1 breaks, % | By-heart correlation, 1 day | Passes |
|---|---|---|---|---|
| `score3_narrow` | 7 of 7 | 4.7 to 5.9 | 0.02 to 0.13 | yes |
| `score3_blur` | 6 of 7 | 4.4 to 6.6 | 0.35 to 0.78 | no (by heart) |
| `score3_pull` | 2 of 7 | 4.9 to 10.1 | 0.47 to 0.79 | no |
| `pull` | 0 of 7 | 7.0 to 11.6 | 0.03 to 0.12 | no (day 1 not right) |

Only training years and the years 2017 to 2018 were read for these four versions. `score3_narrow` is the only version
that passes, so it is the final version. Nothing about it is changed for the final round.

**What is run.** `score3_narrow` with seeds 0, 1 and 2, 100,000 steps, a copy every 5,000 steps, on IDX, FX and FI (the
small final round) or on all six data sets (the full final round); which of the two is decided when the round is started and does not
change how the result is read. The two runs of round 2 (IDX and FI, seed 0) are kept and not trained again. FX, IT, PH
and ST were not used for any choice.

**How the final round is read** (every statement per market; it holds only if all three seeds agree):

- F1, *day 1 right:* day-1 breaks of the 5% line on training years inside 3.5% to 6.5%.
- F2, *not by heart:* by-heart correlation at 1 day in the training years at most 0.20.
- F3, *right on new years:* day-1 breaks of the 5% line on the judging years 2019 to 2024 inside 3.5% to 6.5%.
- F4, *useful on new years:* on the judging years tomorrow's 5% line is clearly better than replayed history (training
  years), clearly worse, or neither. "Clearly" as in check 1: the interval of a moving-block bootstrap over days (blocks
  of 20 days, 2,000 draws) lies on one side of zero.

The same four statements are read for the unchanged method (the 18 generators of the paper's method) and, for F3 and F4, for
GARCH and CAViaR on the same days, and for the fitting start of check 7 on the test years as a whole (that check has no
split by period). The judging years of the final version are looked at once, after the final round, and no setting is
changed afterwards.

**What is still open after the final round.** The parts of the adaptation were not separated: there is no run with the narrow
start and without the extra score. The two settings of the narrow start (2 numbers, noise 0.25) were a first guess and
were not varied.

## Round 3: how wide the narrow start should be (written before any run of round 3)

**Why this round, and what it changes in the section above.** No run of the final round has been made and no number of
the judging years 2019 to 2024 has been looked at for any version of round 2. It was decided to put one more round
before the final round. The sentence above, "Nothing about it is changed for the final round", no longer holds: the
final round will use the setting that this round chooses. How the final round is read (F1 to F4) stays as written.

**The reason.** `score3_narrow` is right but not sharp. On 2017 to 2018 its line is 10.5% (banks) and 6.1% (IDX) better
than replayed history, against 14.2% and 17.5% for GARCH. Its start network gets only 2 noisy numbers about the 5 known
days. With all 5 days (`score3`, round 1) the generator learned the training days by heart. Somewhere in between there
may be a setting that lets more useful information through and still does not learn by heart.

**What is run.** Four settings, each on IDX and FI, seed 0, 100,000 steps, a copy every 5,000 steps. Only the number of
numbers changes; the noise on them stays 0.25 and everything else is `score3_narrow`.

| Version | Numbers the start network gets about the 5 known days |
|---|---|
| `score3_narrow` (round 2, not trained again) | 2 |
| `score3_narrow3` | 3 |
| `score3_narrow4` | 4 |
| `score3_narrow6` | 6 |
| `score3_narrow8` | 8 |

**How the setting is chosen** (all five settings above are candidates; training years and 2017 to 2018 only):

1. A setting *passes* as in round 2: day-1 breaks of the 5% line on training years inside 3.5% to 6.5% in at least 5 of
   the 7 markets, and by-heart correlation at 1 day in the training years at most 0.20 in every market.
2. Among the settings that pass, those with the most markets where day 1 is right stay.
3. Among those, "better than history" of tomorrow's line on 2017 to 2018, averaged over the 7 markets, is compared. The
   setting with the FEWEST numbers that lies within 1.0 percentage point of the best one is chosen. So a wider opening
   has to earn its place by more than one point.

`score3_narrow` (2 numbers) passes already, so there is always a choice. The chosen setting goes into the final round
with three seeds. The judging years are looked at once, for that setting only.

**What round 3 can and cannot show.** One seed and two data sets: the choice between neighbouring settings is uncertain,
which is why step 3 prefers the smaller one. The noise (0.25) is not varied.