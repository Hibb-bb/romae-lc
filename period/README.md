# period/ : classical period-finding baselines and the shared scoring

Our model proposes a few candidate periods for a light curve. Classical tools then refine them.
This folder holds the **classical baselines** and the **scoring**. The scoring reads a file, so
the candidates of our own model are scored later by the same code.

The baseline tools:

- **cuPeriod** (<https://cuperiod.readthedocs.io>): GLS, BLS, MHAOV, PDM, conditional entropy,
  string length, SuperSmoother (and TLS, which is not used here). CPU and GPU. Multi-band.
- **nifty-ls**: a fast Lomb-Scargle. Single band. It needs an evenly spaced frequency grid.

## The files

| file | what it does |
| --- | --- |
| `data.py` | reads stars from the arrow files with pyarrow, one star at a time |
| `grid.py` | the trial-frequency grid of a star |
| `peaks.py` | the shared peak picker (numpy only) |
| `methods.py` | one wrapper per baseline |
| `metrics.py` | matching, recall at k, phase dispersion (numpy only) |
| `io.py` | the candidates file (parquet) |
| `run_baselines.py` | the command that runs the baselines |
| `score.py` | the command that prints the tables |
| `check_gpu.py` | checks that the GPU backends run |
| `jobs/baselines.sh` | the Slurm job |
| `points.py` | reads the points file of the sparse test |
| `reference.py` | the reference methods (`ls_offset`, `ls_double`, `prior`, `prior_class`) and the detection limit (numpy; `ls_offset` uses finufft for speed) |
| `run_points.py` | the command that runs the methods on a points file |
| `jobs/points.sh` | the Slurm job of the sparse test |
| `setup_env.sh`, `requirements.txt` | the Python environment |
| `tests/` | the tests |

## The environment

`period/` has **its own Python environment**, `period/.venv`. The main `.venv` (torch) needs other
numpy and CUDA versions than these tools, so the two stay apart:

- Code in `period/` does not import `src/` or `experiments/`. It has no torch and no `datasets`.
- Results go from one side to the other as files (see "The candidates file").

Build it again with:

```bash
bash period/setup_env.sh        # removes period/.venv and builds it again from requirements.txt
```

Things to know on this machine:

- It is **aarch64**. nifty-ls has no ready wheel for it and is **compiled from source**.
- The compile needs the Python headers. The system Python has none. So the environment uses a
  Python that uv manages: `uv venv --python-preference only-managed --python 3.12 period/.venv`.
- `UV_LINK_MODE=copy`, because the uv cache is on another file system.
- Add a package with `UV_LINK_MODE=copy uv pip install --python period/.venv/bin/python PKG`, then
  add it to `requirements.txt`.
- Always set `OPENBLAS_NUM_THREADS` (for example 8). Without it OpenBLAS crashes at exit on the
  login node, which has more than 100 cores.

## The data

`period.data.iter_stars(root, split, surveys=None, max_stars=None)` yields one star at a time:
the Gaia id, the catalogue period, the class names, and per band the arrays `(mjd, mag, err)`.
It reads the arrow files directly and one record batch at a time, so it needs little memory.
Whole light curves, no windows. Times are MJD in days. Values are **magnitudes**.

The cleaning is the same as in `src/data.py` (`load_pc`): a point with `clean == False` or with a
non-finite time or magnitude is dropped. An error that is missing or not positive becomes the
median error of the star. A star without a positive catalogue period is skipped. `surveys` keeps
only the bands of the named surveys (`ZTF`, `ATLAS`, `ASASSN`).

## The grid

Every method of a star searches the **same grid** (`period.grid.frequency_grid`):

- period range `[p_min, p_max]`, default **0.02 d to 500 d** (the range of our model);
- evenly spaced in frequency, from `1 / p_max` to `1 / p_min`;
- step `1 / (oversample x baseline)`, default oversample 5. The baseline is the time from the
  first to the last point of the star, over the bands that are used;
- at most `max_freq` frequencies, default 2,000,000. If the rule asks for more, the step grows.
  The run then says so in capital letters, with the resolution that resulted, and the rows have
  `grid_capped = True`. With the defaults the cap is hit only when the baseline is longer than
  8,000 days.

For a ZTF star (baseline about 2,650 days) this gives about 660,000 frequencies. With all three
surveys (about 4,700 days) it gives about 1,200,000.

**How fine the grid is in period.** The grid is even in frequency, so its step in period grows
with the period squared. A grid point is up to half a step from the true peak. As a relative
period error that is `P x step / 2`, which is `P / (10 x baseline)` with the defaults. For a
ZTF star (2,650 days) this is 0.0004 % at 0.1 d, 0.1 % at 27 d and 1 % at 265 d. On the test
split, half a step is more than 0.1 % for 95 stars (all 61 LPV, 31 of 242 ROT, 3 of 19 CEP)
and more than 1 % for 20 stars (10 LPV, 10 ROT). So candidates on grid points would fail the
tight tolerances for long periods because of the grid, not because of the method.

For this reason **every candidate is refined**: it is moved to the top of the parabola through
the peak sample and its two neighbours (`period.peaks.refine_peaks`). This costs nothing and
moves a candidate by at most half a step. On clean test sines (4-year baseline, periods 120 to
320 d) the median error fell from 0.6 % to 0.04 % for Lomb-Scargle (nifty-ls, GLS) and PDM, and
the share within 0.1 % rose from about 10 % to 76 - 93 %. The gain is smaller for conditional
entropy, string length, SuperSmoother, MHAOV and BLS (median error 0.2 to 0.6 %): their
statistic is not smooth near the peak. So for the long-period stars, read the 0.1 % column with
care. `score` prints a "Grid limit" table: for each tolerance, the period above which half a
step is more than the tolerance, and how many stars of the file have such a period.
`--no-refine` keeps the candidates on the grid. A finer grid (`--oversample 10`) also helps and
costs twice the time.

**Why not the default grid of cuPeriod.** For survey cadence it stops near 1 cycle per day. On a
test sine with a period of 0.537 d its top peak was an alias at 1.088 d. Many of our stars have
periods below one day, so every method gets the explicit grid.

**Which methods take the common grid.** All of them. No method needed another grid.

- nifty-ls takes it as (lowest frequency, highest frequency, number of frequencies).
- The cuPeriod methods take it as a `GridSpec`. cuPeriod's BLS splits the grid into period
  segments by itself and picks the box durations for each segment; the periods it tries are the
  ones of the common grid. Its own default grid covers only 0.2 d to 100 d and stops at half
  the baseline; the common grid goes from 0.02 d to 500 d also for a shorter light curve.
- `period.grid.log_period_grid` gives a grid with a constant ratio between periods. The cuPeriod
  wrappers take it too. nifty-ls cannot (it needs even spacing in frequency) and says so.

## The methods

Names as used in files and on the command line (`period/methods.py`):

| name | tool | what | bands |
| --- | --- | --- | --- |
| `nifty_ls` | nifty-ls | Lomb-Scargle | best band |
| `nifty_ls_mb` | nifty-ls | Lomb-Scargle per band, weighted sum of the powers | all |
| `nifty_ls_n2`, `nifty_ls_n3` | nifty-ls | Lomb-Scargle with 2 or 3 Fourier terms (chi2 backend) | best band |
| `gls` | cuPeriod | generalised Lomb-Scargle | best band |
| `gls_mb` | cuPeriod | multi-band GLS: one sinusoid, one offset per band | all |
| `mhaov` | cuPeriod | multi-harmonic analysis of variance | best band |
| `pdm` | cuPeriod | phase dispersion minimisation (low is good) | best band |
| `ce` | cuPeriod | conditional entropy (low is good) | best band |
| `stringlength` | cuPeriod | string length (low is good) | best band |
| `supersmoother` | cuPeriod | SuperSmoother | best band |
| `bls` | cuPeriod | box least squares | best band |
| `mhaov_mb`, `pdm_mb`, `ce_mb`, `stringlength_mb`, `supersmoother_mb`, `bls_mb` | cuPeriod | the multi-band form of the same methods | all |

`--methods fast` is `nifty_ls, nifty_ls_mb, gls, gls_mb, pdm, ce, mhaov`. `--methods all` is every
name.

- **Best band**: the band with the most points.
- **All**: every band with at least 10 points. With one such band, the single-band method runs.
- **The multi-band rule of nifty-ls** (`nifty_ls_mb`): one periodogram per band on the common
  grid, then the sum of the band powers, each weighted by the chi2 of the band around its mean.
  This is the multi-phase rule of VanderPlas & Ivezic (2015). nifty-ls has no multi-band model of
  its own.
- **Magnitudes**: the wrappers tell cuPeriod that the values are magnitudes. BLS turns them into
  flux itself, so an eclipse is a dip. The other methods do not care.
- **Scores** are the raw statistic of the tool. For `pdm`, `ce` and `stringlength` a low value is
  good. The candidates are always ordered best first. The score is the value at the grid point
  of the peak; the period is the refined one (see "How fine the grid is in period").
- **A method that fails** on a star (for example too few points) writes a row with the error text
  and no candidates, and the run goes on. Such a star counts as a miss.
- **Seconds** are the periodogram, the peak picking and the refinement for one star. Before the stars, each
  method runs once on a small made-up star, so the start-up cost (compiling, plans) is not in
  them. The warm-up seconds are kept in the notes of the file and shown in the timing table.

**Distinct peaks.** An oversampled grid has several samples on each peak, so the top-k samples
would be k samples of one peak. The wrappers return k different peaks:

- cuPeriod methods use cuPeriod's own picker (`best_periods`): local maxima that are at least
  3 Rayleigh widths (`3 / baseline`) apart.
- nifty-ls has no picker. It uses `period.peaks.pick_peaks`: local maxima, highest first, where
  two peaks must be at least 0.1 % apart in frequency, and at least 3 Rayleigh widths.

The two rules differ at high frequency. cuPeriod's rule keeps the yearly side peaks of a strong
peak (they are `1/365` cycles per day away) as separate candidates. The shared picker merges
them when they are closer than 0.1 %. So a nifty-ls list can hold more different periods in its
first k than a cuPeriod GLS list from the same periodogram.

**GPU.** `--backend gpu` is passed to cuPeriod (cufinufft for GLS, cupy for the others).
`--nifty-backend gpu` makes nifty-ls use cufinufft. The login node has no GPU, so this path was
written from the source of the tools. The job tests it first on a tiny
example (`python -m period.check_gpu`) and falls back to the CPU with a clear message. The
fall-back is **per part**: cuPeriod, nifty-ls with one Fourier term (`nifty_ls`, `nifty_ls_mb`),
and nifty-ls with two or three terms (`nifty_ls_n2`, `nifty_ls_n3`). On the first GPU run the
two-term check failed (`ValueError: a must have (..., M, M) shape`) and the one-term check
passed. So now only the two- and three-term methods go to the CPU
(`--nifty-chi2-backend cpu`), and `nifty_ls` keeps the GPU.

## The metrics

`period/metrics.py` uses numpy only. It does not import cuPeriod or nifty-ls.

- `match(p_pred, p_true, tol)`: the relative error is at most `tol`. The standard tolerances are
  10 %, 1 % and 0.1 %.
- `match_alias(p_pred, p_true, tol, ratios=...)`: also says **which relation** fits. `relation` is
  `"P"`, `"2P"`, `"P/2"`, `"3P"`, `"P/3"`, `"3P/2"` or `"2P/3"` (the list of ratios is a
  parameter), or None. `day_alias` is a separate flag for the one-day sampling aliases
  `f_pred = |f_true +- k|` cycles per day with k = 1, 2: `"f+1"`, `"|f-1|"`, `"f+2"`, `"|f-2|"`.
  Both the solar day and the sidereal day are tried.
- `recall_at_k(cands, p_true, classes, ks=(1, 3, 5, 10))`: is the true period among the first k
  candidates. Overall and per class, with the number of stars. Three levels:
  - `strict@k`: a candidate is within the tolerance of the true period;
  - `ratio@k`: also right when a candidate is the true period times one of the ratios;
  - `day@k`: also right when a candidate is a one-day alias.
- `chance_recall(p_true, classes, p_min, p_max)`: the **chance level** of the same numbers. Each
  star gets k random periods, even in log period over the searched range, scored by the same
  rules. `score` prints it as the row `(random)` at the end of every recall block.
  **Read `ratio@k` and `day@k` against this row.** They accept many periods (6 ratios and 8
  one-day aliases, each with its own tolerance band), so at a loose tolerance random guesses
  score high. For 5,000 true periods between 0.1 and 300 d and 10 random candidates between
  0.02 and 500 d:

  | tolerance | strict@10 | ratio@1 | ratio@10 | day@1 | day@10 |
  |---|---|---|---|---|---|
  | 10 %  | 0.18 | 0.14 | 0.77 | 0.19 | 0.87 |
  | 1 %   | 0.02 | 0.01 | 0.13 | 0.02 | 0.20 |
  | 0.1 % | 0.002 | 0.002 | 0.01 | 0.003 | 0.03 |

  So `ratio@10 = 1.00` at 10 % says almost nothing. Use 1 % or 0.1 %, or small k, for claims.
- `pdm_theta(t, y, period, n_bins=10)`: the PDM statistic of Stellingwerf (1978) for one band:
  the pooled variance inside the phase bins over the variance of all points. Near 1 at a wrong
  period, well below 1 at the right one; lower is tighter. Bins have equal width. A bin that is
  empty or holds one point is left out (it has no variance). No errors are used.
- `phase_dispersion(bands, period)`: theta per band and for all bands together. Each band is
  binned by itself and compared with its own mean, so an offset between bands is not scatter.
- `fold_report(bands, p_pred, p_true)`: the combined theta at the predicted period, at twice and
  at half of it, and the same for the catalogue period. A fold at 2P is tight too. Note that
  with a fixed number of bins a fold at 2P has half as many bins per cycle, so its theta is a
  little higher for a curve with sharp features (use more bins to see less of this).
- `score_file(paths)`: reads candidates files and prints one recall table.

## The candidates file

**This is the format for candidate periods in this project.** The baselines write it, and our
model will write the same file later, so `period.score` can score any method. One parquet file,
one row per (star, method):

| column | type | meaning |
| --- | --- | --- |
| `gaia_id` | string | the Gaia DR3 source id (**needed**) |
| `method` | string | the name of the method, any name (**needed**) |
| `period_true` | float64 | the catalogue period in days (**needed**) |
| `periods` | list of float64 | candidate periods in days, best first (**needed**) |
| `scores` | list of float64 | the score of each candidate, same length |
| `class_str` | string | the fine class |
| `superclass_str` | string | the class |
| `seconds` | float64 | seconds spent on this star by this method |
| `n_points` | int64 | points of the light curve that were used |
| `n_freq` | int64 | trial frequencies |
| `band` | string | the band(s) used, joined with `+` |
| `backend` | string | the backend that ran |
| `grid_capped` | bool | True when the frequency cap was hit |
| `error` | string | the error text; empty when the method ran |
| `n_obs` | string | the sparse test only: the N of the row (`16`, ..., `all`); empty for a whole light curve |

Only the first four columns are needed for scoring. Notes about the whole file (the command, the
settings, the warm-up seconds) are in the parquet metadata under the key `period_meta`, as JSON.

**Pieces of a long run.** `run_baselines` does not keep the rows in memory until the end. It
writes numbered piece files into the folder `<out>.parts/` (`part-00000.parquet`, ...), one
after every 100 stars or 10 minutes (`--part-stars`, `--part-minutes`). Each piece is a
complete candidates file. When the run ends, the pieces are joined into `<out>` and the folder
is removed. If the run is killed:

- the pieces stay, and at most the last 10 minutes are lost;
- `python -m period.score <out>.parts` scores what is there (a folder stands for its files);
- the same command with the same `--out` goes on after the last piece (it prints `RESUME`).
  The settings must be the same; if not, the run stops and says which differ. `--fresh` throws
  the old pieces away.

To write such a file from other code (pyarrow and numpy are enough):

```python
from period.io import make_row, write_candidates
rows = [make_row(gaia_id, "our_model", period_true, periods, scores=scores,
                 class_str=..., superclass_str=..., seconds=...)]
write_candidates("period/results/our_model_test_ZTF.parquet", rows)
```

## How to run

Run everything from the repo root.

**On the login node** (CPU only, a few stars):

```bash
cd /projects/bfrf/hibb/romae-lc
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8

# the tests (about 10 seconds)
period/.venv/bin/python -m pytest period/tests -q

# 20 test stars, ZTF, the fast methods (under a minute)
period/.venv/bin/python -m period.run_baselines --surveys ZTF --methods fast --max-stars 20 \
    --out period/results/try.parquet
period/.venv/bin/python -m period.score period/results/try.parquet
```

`run_baselines` flags: `--root`, `--split` (default test), `--surveys`, `--methods`, `--k`
(default 10), `--p-min`, `--p-max`, `--oversample`, `--max-freq`, `--max-stars`, `--backend`,
`--nifty-backend`, `--nifty-chi2-backend`, `--shard I/N`, `--out`, `--no-refine`, `--part-stars`, `--part-minutes`,
`--fresh`. The run prints the hours that are left at the current rate. The default root is the three-survey data
`/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2`.

`score` takes one or more files and prints: recall at k per method (one block per tolerance, each
with the chance row `(random)`), the
same per class, how the first candidate relates to the true period, the timing (median and
mean seconds per star, stars per second), and the grid limit. `--fold` adds the fold table (it reads the light
curves again). `--out FILE.json` writes all tables.

**As a job** (one GPU):

```bash
mkdir -p period/logs
sbatch period/jobs/baselines.sh                               # fast methods, every band, test split
SURVEYS="ZTF" sbatch period/jobs/baselines.sh
METHODS=all sbatch --array=0-7 period/jobs/baselines.sh       # all methods; 8 jobs, one eighth of the stars each
# after a job array, score the shards together:
period/.venv/bin/python -m period.score period/results/baselines_test_all_shard*of8.parquet
```

The job first checks the GPU for both tools, then runs `run_baselines`, then `score`. Settings
are environment variables: `SURVEYS`, `METHODS`, `MAX_STARS`, `BACKEND`, `SHARD` (and `SPLIT`,
`ROOT`, `K`, `OUT`, `RUN_ARGS`, `SCORE_ARGS`; see the top of the script). Logs go to
`period/logs/`, results to `period/results/`. Both folders are not in git.

**A job that hits the time limit** (12 hours) keeps its rows in `<out>.parts/`. Submit the same
job again and it goes on from there.

**The default job is the fast methods**, because all methods on the CPU do not fit in one job:
about 29 s per star with 16 threads and every band, so about **41 hours** for the 5,133 test
stars. The fast methods need about 2 s per star on ZTF bands (about 3 hours for the test split).
If the cuPeriod methods run on the CPU (`BACKEND=cpu`, or the GPU check failed) and `METHODS`
has slow methods, the job **stops at once** and says what to do, unless it is an array job, or
`SHARD` or `MAX_STARS` is set, or `FORCE=1`. The speed on the GPU is not known yet, so for the
first GPU run with `METHODS=all` use an array too, or look at the "h left" line in the log.

**Cost on the CPU** (8 threads, ZTF stars, about 600 points in the best band, 660,000
frequencies): nifty-ls 0.04 s per star, GLS 0.08 s, PDM and conditional entropy 0.15 s, BLS 0.3 s,
string length 0.5 s, MHAOV 0.8 s, SuperSmoother 3 s. All 18 methods together take about 15 to
20 seconds per star on ZTF bands, and about 29 seconds with every band and 16 threads.

## Sparse test

**The question.** Does our model still find the period when a window has few observations,
where the classical tools fail?

**The like-for-like rule.** Both sides get exactly the same points. The main environment picks
them and writes them to a file. Our model and the classical tools read that file and nothing
else.

- One window of 250 days per star: the window of the evaluation grid with the most points (the
  earliest on a tie). The choice does not depend on a checkpoint.
- For each N of 16, 24, 32, 48, 64, 96, 128: N points of the window, drawn at random. The draws
  are nested: the points of a smaller N are among the points of a larger N. `all` is the whole
  window, at most 256 points (what the model takes).
- A star whose window has fewer than N points has no row for that N. So each N has its own set
  of stars, and its own chance row.
- The same period range for all: 0.02 d to 500 d.

**The points file** (`experiments/results/period_windows/points_SPLIT_SURVEYS.parquet`, written
by `experiments.eval.period_windows`, read by `period.points.read_points`): one row per
(star, N) with `gaia_id`, `class_str`, `superclass_str`, `period_true`, `survey`, `n_obs`,
`n_points`, `n_window` (points in the window before the draw), `window_start` (MJD), and the
lists `mjd`, `mag`, `mag_err`, `band` in raw units. The times are the ones the model sees
(float32 from the first point of the star, a step of about 10 seconds at 2,600 days).

**The classical side** (`python -m period.run_points --points FILE`):

- The grid is the usual one, built from the baseline of the row (at most 250 days): about
  62,000 frequencies.
- `--bands merge` (default): each band minus its own weighted mean, all bands joined into one
  series. So a single-band method uses all N points, as the model does. This assumes the same
  shape and amplitude in every band. `--bands split` keeps the bands apart (then a single-band
  method sees only its best band, about half of the points).
- **`ls_offset`: the Lomb-Scargle to quote at small N.** Taking the band means off first costs
  signal when a band has few points. With about 8 points the mean of a band is noisy, and it
  holds part of the signal, because 8 points do not cover the cycle evenly. `ls_offset` does
  not do that. At every trial frequency it fits one sinusoid for all bands **and one free
  offset per band**, together (weighted least squares; the shared model of VanderPlas & Ivezic
  2015 in its simplest form). Its power is the share of the chi2 around the band means that the
  sinusoid takes away. It always gets the bands apart, whatever `--bands` says. It has no
  smallest number of points per band (`gls_mb` is the same model in cuPeriod, but our wrapper
  drops a band with fewer than 10 points, so it cannot run at N = 16). The row needs 3 points
  more than it has bands. The peaks are picked and refined as for `nifty_ls`.
  On made-up sines in two bands (250 days, periods 0.1 to 10 d, first candidate within 1 %):

  | points | amplitude / noise | `nifty_ls`, bands merged | `ls_offset` | offsets known |
  | --- | --- | --- | --- | --- |
  | 8 + 8 | 10 | 0.85 | 1.00 | 1.00 |
  | 8 + 8 | 5 | 0.74 | 0.90 | 0.93 |
  | 5 + 11 | 5 | 0.72 | 0.88 | 0.96 |
  | 12 + 12 | 5 | 0.99 | 1.00 | 1.00 |

  So the two differ at N = 16 and are the same from N = 24 on. **Compare the model with
  `ls_offset` (and `ls_offset_double`), not with the merged `nifty_ls`, at N = 16.**
- A method that needs more points than the row has fails on that row, and the row counts as a
  miss. The column `failed` shows how many. cuPeriod's PDM needs 20 points; nifty-ls needs 10
  here.
- The candidates file has the column `n_obs`. The model writes the same file with the method
  name `model:RUN`.

**The same rule for "the first k candidates".** Two candidates of one row must be different
peaks. The classical picker (`period/peaks.py`) asks for a distance in frequency of at least
`max(0.1 % of f, 3 / baseline)`; the second term is about 0.012 cycles per day for 250 days.
The model's picker (`experiments.eval.period_windows.top_peaks`) asks for
`max(0.5 % of f, 3 / baseline)`, with the baseline of the same row (`--min-sep`,
`--min-rayleigh`). So the model's rule is never the looser one. This matters for long periods:
above about 60 to 80 days a list has room for one candidate only, on both sides. Before the
floor `3 / baseline` was added to the model (commit bd32659 and earlier), the model could hold
up to ten candidates there and recall at k = 3, 5, 10 favoured it for long-period stars. The
first candidate was never affected. After refining its peaks the model checks the classical rule
(`max(0.1 % of f, 3 / baseline)`) once more and drops a peak that fails, because refining can
move two peaks towards each other. Measured on 20 ZTF test stars (enc_o3_ph, N = 16, 32, 64,
all; 80 rows): without the floor 10 rows had a pair of model candidates closer than the
classical rule allows, with it none. At 1 % and 0.1 % no recall changed. At 10 %, over all
rows, strict@3 went from 0.800 to 0.787, strict@5 from 0.863 to 0.838, strict@10 from 0.887 to
0.863 and ratio@10 from 1.000 to 0.975. That sample has only 2 long-period stars; expect more
for long-period classes. `score` prints a NOTE for a model file made without the
floor (no `min_rayleigh` in its notes); make such a file again.

**The check that all files are from the same points.** `experiments.eval.period_windows` and
`period.run_points` put `points_id` in the notes of the files they write: a hash of the stars,
the N labels and every time, magnitude, error and band of the points file. `score --points
FILE` works out the hash of FILE and compares.

- A candidates file with another `points_id`, with rows for a (star, N) that FILE does not
  have, or with another catalogue period, is from **other points**. `score` prints
  `WARNING: OTHER POINTS`, makes no table and ends with exit 2 (`--mismatch stop`, the
  default). `--mismatch skip` leaves the file out, makes the tables of the others and ends
  with exit 3. `--mismatch keep` scores it anyway and says that the comparison is not like for
  like. The job `period/jobs/points.sh` uses `skip` (`MISMATCH`), so one stale model file does
  not cost the whole job; look for the warning in its log and for exit 3.
- Every method should have a row for every (star, N) of FILE. If not (for example a classical
  run with `--max-stars`), `score` prints `WARNING: NOT LIKE FOR LIKE` with the rows each
  method has and misses, and the first table gets the number of stars per method and N.
  `--common` scores only the rows that every method has.
- The figure writes the number of stars under each N, as a range when the methods differ.
- A file without `points_id` (an older file, or another tool) is treated as a file from other
  points: the same stars with another draw of the points would look the same, so nothing shows
  that it is like for like. `--allow-no-id` accepts it with a NOTE; then only its stars, N
  labels and catalogue periods are compared.

**The references** (`period/reference.py`). They show what a score is worth.

- `ls_double`: the fair classical first candidate. Lomb-Scargle puts half the period first for
  an eclipsing binary. Astronomers fix this with a fold test, and this is that test. Take the
  first Lomb-Scargle candidate P0. Fold the points at 2 x P0. The first half of the double
  cycle is "odd", the second "even". Cut the phase inside P0 into bins (one per 8 points,
  between 2 and 10). In each bin compare the weighted mean of the odd points with that of the
  even points. If the largest difference is more than **3.5 times its error**
  (`--double-threshold`), the first candidate becomes 2 x P0, and the others follow. The errors
  are made larger when the points scatter more around their own cell means than the reported
  errors say. The test is skipped when 2 x P0 is above 500 d or does not fit twice into the
  time span of the points. On made-up data the rule doubles a sine in about 2 % of the cases.
  It finds two dips of depths 0.5 and 0.3 mag (noise 0.03 mag) in 20 % of the cases with 32
  points, 70 % with 64, and 99 % with 128.
- `ls_offset_double`: `ls_offset`, then the same fold test (on all points as one series, each
  band minus its mean). At small N this is the fair classical first candidate.
- `prior`: no light curve at all. The candidates are the k most common periods of the TRAIN
  split of the same data root, the same list for every star. They come from a histogram of
  log10(period) with bins of 0.02 dex: the fullest bin first, then the fullest bin that is not
  a neighbour of one already taken; a candidate is the median period of its bin.
- `prior_class`: the same per class (`--prior-class-field`, default `superclass_str`). It uses
  the class label, which no other method gets. It is an upper reference for "just guessing
  from the population".
- `(random)`: the chance row, as in every table.

Our model was trained with the catalogue period as a target, on stars of the same population.
So part of its score at small N can be population knowledge. `prior` and `prior_class` show
how much that can be.

**The classical detection limit.** For every (star, N) row, `score --points FILE` works out
how many points Lomb-Scargle would need:

    N_min = 4 ln(M / FAP) (sigma / A)^2

- `A`: the amplitude of the star's signal. A sinusoid with one offset per band is fitted at the
  catalogue period and at half of it (an eclipsing binary has its sinusoid at P / 2). The
  larger amplitude counts. The part that noise alone would give (4 sigma^2 / N) is taken off.
- `sigma`: the noise. It is worked out in two ways, and every limit table is printed for both:
  1. **the median reported error** of the points (`mag_err`). This is the main one: quote it.
  2. the robust scatter of the residuals of the sinusoid fit. A star that is not a sinusoid
     (an eclipsing binary, a sawtooth) leaves signal in the residuals. Then this sigma is too
     large, N_min is too large, and more rows count as "below the limit". That would make a
     method that does well below the limit look better than it is. On the other hand, it is
     the right value where the reported errors are too small. So (2) is a second line that
     shows how much the choice matters, not the headline.
  `score` also prints the ratio of the two (residual scatter / reported error) over the stars.
  On 20 ZTF test stars it was between 1.2 and 11 (median 1.9). There, 0 and 5 of 80 rows were
  below the limit with the reported error (first and second form), 6 and 14 with the residual
  scatter.
- A and both sigmas are measured once per star, on its largest row (`all`), and used for every N.
- `M`: the number of independent frequencies, baseline x frequency range. About 12,500 for 250
  days and periods from 0.02 d. `FAP = 0.01` (`--fap`). So `4 ln(M / FAP)` is about 56.

Where it comes from: in white noise the Lomb-Scargle power, in units of the noise variance,
follows exp(-z). The highest of M noise peaks is above `z0 = ln(M / FAP)` with probability FAP.
A sinusoid of amplitude A seen N times gives a peak of height `N A^2 / (4 sigma^2)`. The peak
stands out when it is above z0.

This shortcut treats the noise level as known. With few points it is not known: it is measured
from the same points, and a noise peak can then explain most of the variance by luck. The
form without the shortcut is

    N_min = 3 + 2 ln(M / FAP) / ln(1 + A^2 / (2 sigma^2))

For a weak signal the two agree. For a strong one the second is larger: with A = 4 sigma the
first says 4 points and the second says 16. `score` prints both forms, each for both sigmas
(four blocks): per N how many rows are below the limit, and the recall of every method on the
rows with N < N_min and with N >= N_min. In the JSON they are `detection_limit.n_min`,
`.n_min_finite` (reported error) and `.n_min_resid`, `.n_min_finite_resid` (residual scatter).

What both assume: a sinusoid, white noise of one size, no strong aliases. A real star breaks
all three a little, and a sharp eclipse has less sinusoid power than its depth suggests. **It
is a guide, not a hard bound.** A model that scores well on the rows below the limit does
something Lomb-Scargle cannot do with those points; whether that is the light curve or the
population, the `prior` rows help to tell.

**The tables** (`python -m period.score CLASSICAL.parquet MODEL.parquet --points POINTS.parquet
--out X.json`). When the rows carry an N, the tables are grouped by N:

- first candidate against N, one row per method, each cell `strict@1 / ratio@1`;
- recall at k = 1, 3, 5, 10, strict and with ratios, per N and method, at 10 %, 1 %, 0.1 %;
- the first table again for the 6 classes with the most stars (`--top-classes`);
- the detection limit (with `--points`);
- how the first candidate relates to the true period, per N; the timing.

`X.json` has every table. `X.png` is the figure: first candidate against N, one line per
method, strict on the left and with ratios on the right, the chance row dashed (`--fig`).
A file without N is scored as before.

**How to run.** Two jobs, in this order:

```bash
# 1. main environment, one GPU: the points file, and the model's candidates for each run
sbatch experiments/jobs/period_windows.sh enc_o3_ph enc_j1 enc_le1 enc_le2
# 2. period environment, after job 1: the classical tools on the same points, then the tables
mkdir -p period/logs
sbatch period/jobs/points.sh
```

Both take `SURVEYS` (default `ZTF`), `SPLIT` (default `test`), `MAX_STARS` and `LABEL`; these
give the file names, so use the same values for both. Job 1 reads a points file that is there
and does not make it again. It **stops** when that file was made with other settings (another
data root, N list, window, seed): the file name does not hold these. Give such a run its own
files with `LABEL` (for example `LABEL=min2` with `DATA=.../ZTF-ATLAS-ASASSN-min2`), or make
the points again with `ARGS="--fresh"` and then run every model and job 2 again (job 2 with
`RUN_ARGS="--fresh"`). Job 2 scores every
`experiments/results/period_windows/model_*_SPLIT_SURVEYS.parquet` that is there and was made
from this points file (see the check above; a file from other points is left out with a
warning, and the job ends with exit 3), and writes
`period/results/classical_SPLIT_SURVEYS.parquet` and `period/results/sparse_SPLIT_SURVEYS.json`
and `.png`. More settings are at the top of the two scripts.

A small try on the login node (20 stars, a minute):

```bash
D=/tmp/sparse_try
CUDA_VISIBLE_DEVICES= .venv/bin/python -m experiments.eval.period_windows \
    --ckpts experiments/runs/enc_o3_ph/mae.pt --max-stars 20 --ns 16 32 64 all --out-dir $D
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
period/.venv/bin/python -m period.run_points --points $D/points_test_all.parquet \
    --methods nifty_ls,ls_offset,pdm,ls_double,ls_offset_double,prior --out $D/classical.parquet
period/.venv/bin/python -m period.score $D/classical.parquet $D/model_enc_o3_ph_test_all.parquet \
    --points $D/points_test_all.parquet --out $D/sparse.json
```
