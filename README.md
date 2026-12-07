# Next-day Value-at-Risk with SOCK

Course project, AI in Finance (7,765), University of St. Gallen, autumn 2026.

## The question

SOCK is a way to train a generator of financial time series by matching random convolutional features (K. J. Mueller,
N. Zozoulenko, B. Wood, T. Cass and L. Gonon, "Generating Financial Time Series by Matching Random Convolutional
Features", arXiv:2606.05138). It is built to produce realistic paths. Its generator continues the last 5 days of a
market, which makes a further use possible that the method was not designed for: reading tomorrow's 5% loss line (the
next-day Value-at-Risk) off 1,000 generated futures. This project tests how well that works, whether the first
generated day is as reliable as the later ones, and what it takes to make it so.

The public code of the authors is used unchanged, at one fixed version (see `third_party/README.md`).

## What is in this folder

| Path | What it is |
|---|---|
| `REPORT.pdf` | The written report (typeset with LaTeX) |
| `REPORT.ipynb` | Computes every figure and table of the report from the tables in `results/` and `results_versions/`. It trains nothing |
| `report/` | The LaTeX source of the report and its five figures |
| `SCORING.md` | How everything is scored: the eight checks, the reference methods, all settings, and the rules and pass marks of every round. Each part was written before the runs it judges. |
| `notebooks/01_train_on_gpu.ipynb` | Launcher: data download, two-minute test, the 18 runs of the paper's method |
| `notebooks/02_score_on_gpu.ipynb` | Launcher: the eight checks for the 18 generators |
| `notebooks/03_round1_on_gpu.ipynb` | Launcher: round 1, four versions of the training |
| `notebooks/04_round2_on_gpu.ipynb` | Launcher: round 2, four versions against learning by heart |
| `notebooks/06_round3_on_gpu.ipynb` | Launcher: round 3, how wide the narrow start should be |
| `notebooks/07_final_round_on_gpu.ipynb` | Launcher: the final version with three seeds |
| `src/get_data.py` | Downloads daily prices from Yahoo Finance and writes daily log returns, one file per data set |
| `src/train.py` | Trains one generator. Copies the loop of the authors' script; the changed versions are options (`--variant`) |
| `src/sock_variants.py` | The generator class: the public generator, with optional changes to how a path starts |
| `src/run_all.py` | Starts many runs and spreads them over the GPUs; continues interrupted runs |
| `src/baselines.py`, `src/risk_tools.py` | The six reference methods (replayed history, GARCH, CAViaR, linear model, small network) and the scoring tools |
| `src/score.py` | Checks 1 to 6 for the generators of one data set |
| `src/fitting_start.py` | Check 7: paths started from the generator's own later memories |
| `src/loss_test.py` | Check 8: what the training loss can and cannot see |
| `src/score_all.py` | Runs all checks for the 18 generators |
| `src/score_versions.py` | Runs all checks for the changed versions and puts them next to the unchanged method |
| `src/by_period.py` | Tomorrow's line by period: training years, 2017 to 2018, 2019 to 2024 |
| `src/steps_check.py` | A light check of every copy saved during training (how does day 1 develop during training?) |
| `src/by_heart.py`, `src/by_heart_summary.py` | The by-heart test: has a generator stored what followed the training days? |
| `src/jt_common.py` | Helpers: loading a generator, rolling it out with its memories |
| `analysis/` | The reading scripts, as they were run on the result files (see `analysis/README.md`) |
| `LLM_DECLARATION.md` | Declaration of the use of an LLM |
| `third_party/` | Place for the authors' public code |
| `data/` | Not in the repository. `src/get_data.py` downloads the prices and writes the returns here |
| `runs/`, `results/` | The 18 generators of the paper's method and their tables |
| `runs_versions/`, `results_versions/` | The generators of the changed versions (rounds 1 to 3, final round) and their tables |

## Data

Daily log returns from Yahoo Finance (`auto_adjust=True`), 2009 to 2024, tickers as in the SOCK paper. The data files are
not stored in this repository; `python src/get_data.py idx fx it fi ph st` downloads them again. The project used the
download of 5 December 2026. Yahoo revises adjusted prices over time, so a later download can differ slightly. The
returns of every scored day are also kept inside the result files (`results/<set>/sock_lines.npz`), so every table
can be recomputed without a new download.

| Name | Markets | Yahoo tickers |
|---|---|---|
| `idx` | S&P 500, VIX, gold futures | `^GSPC`, `^VIX`, `GC=F` |
| `fx` | euro, yen, pound against the US dollar | `EURUSD=X`, `JPYUSD=X`, `GBPUSD=X` |
| `it` | Microsoft, Alphabet, Nvidia, Apple | `MSFT`, `GOOGL`, `NVDA`, `AAPL` |
| `fi` | JPMorgan, Deutsche Bank, UBS, HSBC | `JPM`, `DB`, `UBS`, `HSBC` |
| `ph` | Pfizer, Johnson & Johnson, AstraZeneca, Novartis | `PFE`, `JNJ`, `AZN`, `NVS` |
| `st` | Procter & Gamble, Nestle, Coca-Cola, Unilever | `PG`, `NSRGY`, `KO`, `UL` |

| Period | Years | Use |
|---|---|---|
| Training years | 2009 to 2016 | training of every generator and fitting of every reference method |
| Choosing years | 2017 and 2018 | every choice between changed versions |
| Judging years | 2019 to 2024 | looked at once, for the final version |

For the paper's method the years 2017 to 2024 were scored as one test period before any version was changed.

## The order of the work

| Step | What | Machine |
|---|---|---|
| The paper's method | 18 generators: 6 data sets x 3 seeds, 100,000 steps each | 3 x RTX PRO 4500, 97 minutes per run |
| Scoring | the eight checks for the 18 generators | 3 x RTX PRO 4500, 10 minutes |
| Round 1 | `plain`, `corr`, `score3`, `corr_score3` on IDX and FI, seed 0 | 8 x H100 SXM, 44 to 46 minutes per run |
| Round 2 | `pull`, `score3_pull`, `score3_narrow`, `score3_blur` on IDX and FI, seed 0 | 8 x H100 SXM, 46 to 55 minutes per run |
| Round 3 | the narrow start with 3, 4, 6 and 8 numbers on IDX and FI, seed 0 | 8 x H100 SXM |
| Final round | the setting chosen in round 3 (`score3_narrow`), seeds 0 to 2, on IDX, FX and FI | H100 SXM (NVIDIA H100 80GB HBM3, as recorded in the result files), 33 minutes per run (seed 0 of IDX and FI from round 2) |

The rule and the pass mark of each round are in `SCORING.md` and were written before its runs. After the last round the
wording of six sentences of that file was changed (how earlier trial generators are named); no rule, setting or number
was changed. Six of the 18 first runs
were interrupted (the pod was stopped or ran out of credit) and continued from their saved states.

## The versions of the training (`train.py --variant`)

| Name | What is changed against the paper's method |
|---|---|
| `base`, `plain` | nothing |
| `corr` | the option `bias_correction` of the public script is on |
| `score3` | the first 3 generated days are also scored against the 3 days that really followed (energy score, weight 0.01) |
| `corr_score3` | both |
| `pull` | the first memory has to stay inside the range of the memories of generated days 25 to 40 |
| `score3_pull` | `score3` and `pull` |
| `score3_narrow` | `score3`, and the start network sees only 2 numbers made from the 5 known days, with noise 0.25 |
| `score3_blur` | `score3`, and the start network sees the 5 known days with noise of size 1 |
| `score3_narrow3`, `4`, `6`, `8` | as `score3_narrow`, with 3, 4, 6 or 8 numbers instead of 2 |

`settle10`, `biascorr`, `jscore` and `noise32` are names from an earlier draft of the code. No result uses them.

## How to run it

```bash
git clone https://github.com/konmue/sock third_party/sock
git -C third_party/sock checkout 6459b1cc572e42e2a1973c5f02b3ce882263fbca
pip install numpy pandas yfinance scipy statsmodels arch        # PyTorch 2 or newer must already be installed

python src/get_data.py idx fx it fi ph st                       # the data
python src/run_all.py --test                                    # two-minute test
python src/run_all.py --sets idx fx it fi ph st --seeds 0 1 2   # the 18 generators of the paper's method
python src/score_all.py --deep idx fx it fi ph st               # the eight checks, tables in results/

# a changed version, here the final one, and its scoring next to the paper's method
python src/run_all.py --sets idx fx fi --seeds 0 1 2 --variants score3_narrow --runs-dir runs_versions --keep-every 5000 --per-gpu 1
python src/score_versions.py                                    # tables in results_versions/
python src/steps_check.py --versions score3_narrow              # the copies saved during training
python src/by_heart.py --runs-dir runs_versions --out results_versions/by_heart.csv idx_score3_narrow_seed0   # the by-heart test
```

The launcher notebooks in `notebooks/` do the same from a browser (Jupyter Lab on a GPU). They are kept as they
were run, with their output. To run one again, copy it into this folder first. There is no notebook 05: it was prepared
for the final round, never run, and replaced by 07 when round 3 was put before the final round. Every script has
`--quick` or small-size options for a look on a CPU.

**The report.** `REPORT.ipynb` needs only pandas, numpy and matplotlib and no GPU. Open it from this folder and run all
cells: it reads the tables in `results/` and `results_versions/`, trains nothing and takes under a minute. `REPORT.pdf`
is typeset from `report/REPORT.tex` (pdfLaTeX, run twice). Its tables, its figures and the results quoted in its
sentences are written into that file by a script, from the same code as the notebook.

## How the code was checked

- **Same training as the authors' script.** With the same seed and data, `src/train.py` and `scripts/train.py` of the
  public code give the same training loss: 5.61932230 at step 0, 0.27132586 at step 100, 0.10220376 at step 200 (CPU,
  public example data `idxtest`, seed 7, batch 64). This was repeated after every change of `train.py` and
  `sock_variants.py`.
- **Every result file that came back from the GPU was checked before it was read:** the rules file is the one written
  before the runs (same checksum), every run reached 100,000 steps, and the key numbers were recomputed from the saved
  day-by-day lines.
- **The by-heart test gives the same numbers when repeated** (fixed random numbers).
- **The report.** Every table, every figure and every result quoted in a sentence of `REPORT.pdf` is written by a script
  from the tables that `REPORT.ipynb` computes. Settings, such as the 100,000 training steps, are typed.
- **What was not tested before use:** anything on a GPU. Each notebook therefore begins with a short test run on the GPU.

## Use of an LLM

`LLM_DECLARATION.md`