# Plan: the period-finding paper (astro journal)

Written 2026-11-24. This is one of two submissions. The other is the cross-survey JEPA world model
for ICML (`docs/PLAN.md`). Both share the encoder and its spectral layer. Status words: **done**,
**running**, **next**, **open** (not decided).

## The paper in one paragraph

A learned front end for period search. An encoder with a spectral layer (`src/spectral.py`) reads a
light curve from any survey and gives a short list of candidate periods in one pass. A classical tool
then refines them. The claim is not "a new periodogram that replaces Lomb-Scargle". The claims are:

1. It puts the right peak first, where classical tools put an alias or half the period first.
2. It keeps working with few observations, below the point where a blind classical search fails.
3. One model serves several surveys, also one it never saw.
4. It is a tool people can install, with trained weights and a known false-alarm rate.

Venue: an astronomy journal (PASP, AJ or similar; **open**). The paper covers period finding only.
Classification, forecasting and the JEPA loss belong to the ICML paper.

## What the model is

- The spectral layer sits after encoder layer 2. For every observation it takes a learned vector and
  computes a Fourier sum at the real observation times, on about 20,000 trial frequencies (log grid,
  periods 0.02 to 500 d). One channel starts as the raw brightness, so it starts as a Lomb-Scargle-like
  periodogram. A small convolution along frequency gives one score per frequency; it also sees the power
  at twice and half each frequency.
- The scores are trained with a period target (cross-entropy on the bin of the catalogue period). So
  the method is supervised by periods. Pretraining shapes the features; it does not give the scores.
- The encoder reads 250-day windows of at most 256 points today.

## Evidence so far

All on ZTF. Numbers are the share of stars whose period is matched.

**Our layer** (validation stars, 250-day windows, peak of the layer, `card_period`):

| run | within 10 % | within 1 % | within 0.01 % | with aliases, 10 % |
|---|---|---|---|---|
| enc_o3_ph (EMA + recon + phase rope) | 0.851 | 0.835 | 0.747 | 0.892 |
| enc_j1 (EMA + recon) | 0.849 | 0.833 | 0.742 | 0.891 |
| enc_le2 (LeJEPA, dense global views) | 0.845 | | | 0.885 |
| enc_ls1 (LeJEPA + star term) | 0.832 | 0.817 | 0.673 | 0.874 |
| enc_le1 (LeJEPA, 16-point views) | 0.828 | 0.813 | 0.705 | 0.875 |

The peak barely depends on the self-supervised loss. It depends more on how dense the views are that
the layer trains on. MLP or attention probes on the pooled latent are worse (0.65 to 0.75 within 10 %),
so the paper reads the spectrum, not a probe.

**Classical tools** (5,058 ZTF test stars of the min2 set, whole light curves, about 676,000
frequencies, 1 % tolerance, job 3672855, `period/results/baselines_test_ZTF.*`):

| method | top-1 | top-3 | top-10 | top-1 with half / double allowed | stars per second |
|---|---|---|---|---|---|
| Lomb-Scargle, nifty-ls (CPU) | 0.19 | 0.21 | 0.30 | 0.87 | 28 |
| Lomb-Scargle, cuPeriod (GPU) | 0.19 | 0.21 | 0.27 | 0.87 | 44 |
| multi-band Lomb-Scargle, cuPeriod (GPU) | 0.19 | 0.21 | 0.28 | 0.88 | 83 |
| phase dispersion (GPU) | 0.28 | 0.78 | 0.92 | 0.88 | 39 |
| conditional entropy (GPU) | 0.25 | 0.76 | 0.88 | 0.84 | 46 |
| multi-harmonic AOV (GPU) | 0.32 | 0.80 | 0.92 | 0.88 | 5 |
| random candidates | 0.002 | 0.006 | 0.02 | 0.014 | |

Lomb-Scargle puts half the period first for 3,424 of the 5,058 stars (eclipsing binaries).

**What this does and does not show.**

- The two tables are not comparable yet: different stars (validation / test), windows against whole
  light curves, different grids.
- Most of the top-1 gap is one effect: the catalogue lists the orbital period of an eclipsing binary
  and Lomb-Scargle finds half of it. Our model was trained on catalogue periods, so it learned the
  convention. Astronomers fix this with a doubling check. With half and double allowed we are level
  with the classical tools (about 0.87).
- So on dense ZTF data the honest claim is "as good as classical tools, and it picks the right peak
  itself". The paper needs claims 2 and 3 to be strong.
- Speed: on a proper grid the classical tools run at 5 to 83 stars per second on our GPU. Our full
  encoder ran at about 65 stars per second (38 windows per star, coarser grid; `enc_ls1` cache job).
  Same range. Speed is not a claim until both run on the same stars and grid.
- A hint for the sparse case: in `enc_le1` training the views had about 16 points in 250 days and the
  peak was still within 10 % for 0.43 of them. No classical number for so few points yet.

**The sparse test, like for like (11-25, jobs 3675189 and 3676421).** 5,430 ZTF test stars, one 250-day
window each, thinned to N points; the model and the classical tools get the same points. 1 % tolerance,
first candidate, strict / with half or double allowed. Files: `period/results/sparse_test_ZTF.*`.

| N | enc_o3_ph | Lomb-Scargle | LS with offsets + doubling rule | multi-harmonic AOV |
|---|---|---|---|---|
| 16 | 0.18 / 0.22 | 0.06 / 0.29 | 0.09 / 0.37 | fails (needs 20 points) |
| 32 | 0.51 / 0.57 | 0.14 / 0.64 | 0.19 / 0.67 | 0.24 / 0.66 |
| 64 | 0.71 / 0.75 | 0.17 / 0.78 | 0.33 / 0.80 | 0.31 / 0.83 |
| all (227) | 0.77 / 0.82 | 0.18 / 0.81 | 0.50 / 0.82 | 0.34 / 0.84 |

- Strict: the model is far ahead at every N. With half or double allowed the classical tools are AHEAD at
  few points and level with all points. Claim 2 (few observations) is not supported today.
- Top 10 at N = 16: strict 0.61 against 0.18; with ratios 0.73 against 0.72.
- Per class the strict lead is the eclipsing binaries. On RR Lyrae, rotators, delta Scuti and Cepheids the
  classical tools tie or win, most at few points. LPVs: nobody above 0.11.
- The population guess scores 0.03, so the model does not guess from the population.
- enc_j1, enc_le2 and enc_o3_ph agree within 0.02; enc_le1 is up to 0.05 lower.
- The detection-limit formula with reported errors gives N_min of 1 to 2, so it splits nothing. Use the
  curve against N.
- What the model has: it picks the right one of P, P/2, 2P. It does not yet find the signal in sparse data
  better than Lomb-Scargle. It never trained on thinned windows; that is the first thing to try.

## Baselines and tools

Code in `period/` (own environment `period/.venv`; it must not import `src/` or `experiments/`; both
sides exchange candidate files, format in `period/README.md`).

- nifty-ls: fast Lomb-Scargle by NUFFT. Evenly spaced grid only, single band.
- cuPeriod 1.3: Lomb-Scargle, box least squares, transit least squares, multi-harmonic AOV, phase
  dispersion, conditional entropy, string length, SuperSmoother. Its default grid stops near one cycle
  per day for survey cadence, so every method gets our own grid (0.02 to 500 d).
- Fast Periodicity Weighting (Finkbeiner, Prince & Whitebook 2025, PASP 137, 054504): a phase-binning
  periodogram for any wave shape. Its test design on synthetic waves is the model for ours. Only the
  first part of the paper was read; its full comparison is promised for a second paper and the GPU
  code seems to be on request. **open**: read sections 3.2 onward and decide whether we can run it.
- Reference rules that a referee will ask for: Lomb-Scargle plus the doubling check for eclipsing
  binaries; guessing from the population of periods (with and without the class).

## Scores

- Is the true period among the top 1, 3, 5, 10 candidates. Strict; with integer ratios allowed (half,
  double, ...); with one-day aliases allowed. Tolerances 10 %, 1 %, 0.1 %.
- Claims use 1 % or 0.1 %, or small k: at 10 % with ratios allowed, ten random guesses already hit 0.76.
  Every table has a chance row.
- Phase dispersion (Stellingwerf's theta) of the fold at the predicted period against the fold at the
  catalogue period. It does not need the catalogue to be right. It cannot tell a period from its double.
- Per class and per survey. Seconds per star, with what the time includes.
- False-alarm rate: on stars with no periodic signal, how often the model reports a confident period.
  Needs a confidence score (peak probability, entropy of the scores) and stars without a period.

## How astronomers score period finders (read 2026-11-30)

Read through ar5iv / the publisher page by helper agents; figures were not seen, and parts of VanderPlas
2018 (sections 4.2 to 6.2) and of the FPW appendices were not read.

- Graham et al. 2013 (MNRAS 434, 3423), the standard comparison of 11 methods on ASAS, CRTS, MACHO:
  one period per method (top 1). Correct when `|P_found - P_true| / P_true <= dphi * P_true / T`, with T
  the time span of the star. That is a tolerance in FREQUENCY, `dphi / T`: the fold may drift by at most
  dphi cycles over the whole light curve. Cut-offs 1e-5, 1e-4, 1e-3 per day for a 10-year span (dphi =
  1/27, 10/27, 100/27). Harmonics: integer multiples and sub-multiples count, same tolerance. Both "exact"
  and "with harmonics" are shown. No credit for one-day aliases. Results against magnitude, number of
  observations, period, class, scatter; accuracy against run time. Their headline: at best about 50 %
  exact, about 70 % with harmonics. Lomb-Scargle on eclipsing binaries: about 4 %, about 50 % after
  doubling for stars classified as eclipsing (the accepted fix, after Dubath et al. 2011).
- VanderPlas & Ivezic 2015 (multiband periodogram, RR Lyrae, LSST simulation): report top 1 AND top 5
  ("the true period is among the top five peaks"). Sparse test: 11 points per band. Misses are sorted by
  kind (beat alias with one day, multiplicative alias), not counted as right.
- Chen et al. 2020 (ZTF periodic catalogue): Lomb-Scargle, FAP < 0.001, at least 20 detections, a 4th-order
  Fourier refit; says Lomb-Scargle gives half periods for most eclipsing binaries; accuracy = agreement
  with other catalogues per class (about 99 % except LPVs and delta Scuti).
- VanderPlas 2018: the highest peak is the true period in under half of his simulated cases; check the
  peaks at f/2, f/3 and at f +- n per day, then fit a fuller model to the top few candidates; measure
  detection efficiency by injecting signals; the FAP does not say that the period is right.
- FPW (Finkbeiner, Prince & Whitebook 2025): no recovery study. Predicted significance against
  Lomb-Scargle for sine and box shapes, two ZTF examples, and timing against astropy's fast
  Lomb-Scargle on one CPU. The comparison with other methods is left to their paper II. CPU code:
  github.com/Sewhitebook/FPW (MIT); GPU code on request.

What we change in our scoring:

1. Add Graham's tolerance (frequency tolerance `dphi / T`, three cut-offs) next to the relative ones. A
   relative 1 % is loose for short periods: 0.3 d over 250 d is 8 cycles of drift. On whole light curves
   our 0.1 % grid cannot meet it, so there the pipeline (our candidates, then a classical refine) is needed.
2. Headline: top 1, exact and with integer harmonics, side by side. Top 5 next to it (precedent:
   VanderPlas & Ivezic 2015). One-day aliases: a breakdown of the misses, not a score.
3. The strongest baseline for eclipsing binaries: Lomb-Scargle doubled for stars of the eclipsing class
   (class known), next to our blind doubling rule.
4. Curves against number of points, magnitude, period, amplitude and class; the found-against-true plot.
5. Note in the sparse test that catalogues ask for at least 20 detections.

## Steps

1. **Baselines installed and run on ZTF** — done (commits b0e380e, d6957a2, 82eb5e7; job 3672855).
   Left: ATLAS and ASAS-SN; the nifty-ls GPU check (it fell back to the CPU for the whole job because
   only the two-term self-test failed).
2. **The sparse test, like for like** — done (results above). One 250-day window per
   test star, thinned to 16, 24, 32, 48, 64, 96, 128 points and unthinned. Our model and the classical
   tools get exactly the same points and are scored by the same code. References: the doubling rule and
   the population guess. Per star the classical detection limit,
   `N_min = 4 ln(M / FAP) (sigma / A)^2` (sine, white noise; M independent frequencies; FAP 0.01), and
   the scores split into below and above it. This is the experiment that decides how strong the paper is.
3. **Standardise the pretraining** — next. Encoder with only the period target, against the same with
   the simplest self-supervised loss. If they tie, the paper's recipe is the simple one and pretraining
   is a short ablation. Also: how much does the layer do alone (0, 1, 2 transformer layers before it).
   The user prefers a recipe without EMA and without a reconstruction head; `enc_j1` (0.849) is the safe
   fallback. Runs in the queue with the fixed token loss: `enc_lt1` (3672487), `enc_lts1` (3672488),
   `enc_lt2` (3672489, dense global views).
4. **Other surveys with no new training** — next. The ZTF model on ATLAS, ASAS-SN and the rest. Shows how
   far per-band normalisation alone goes. The loader has `--surveys` (commit f1a0d4e, not yet reviewed).
5. **One model for all surveys** — after 3 and 4. Train on several surveys, hold one or two out (ATLAS
   first). Data in `/projects/bfrf/data/PC_matches`: ZTF, ASAS-SN, ATLAS, TESS, LINEAR, CSS, Gaia epochs,
   PGIR, PS1, PTF, and joint sets (`ZTF-ATLAS-ASASSN-min2`: 41,340 / 5,204 / 5,133 stars;
   `ZTF-ATLAS-ASASSN-isect`; a six-survey set). The band table has every band.
6. **Synthetic data** — after 5. Simulated signals with exact periods placed on real observation times
   and real noise. Two roles: more training data, and the test of generality (sweeps over wave shape,
   noise, number of points and period as in the FPW paper; some wave shapes held out of training).
7. **False alarms** — with 6. Stars with no period (real non-variables and simulated noise).
8. **The pipeline numbers** — last. Our candidates, then a classical tool on narrow ranges; final
   accuracy and total time against a full-grid search.
9. **The tool** — a small installable package with trained weights.

## Improving the recipe (added 2026-11-24)

Nothing in the recipe is fixed. Every number so far comes from a recipe tuned for the JEPA work, not for
period finding. Order agreed with the user: first the model and the training on ZTF, then training on
several surveys. One thing is NOT put off: testing the ZTF model on other surveys with no new training
(step 4). It is cheap, and it tells which choices here matter for other surveys.

All choices are made on VALIDATION stars. Test stars are scored once.

Expected large gains, in the order to try them:

1. Read the errors first: the sparse test gives scores per class and per number of points.
2. Train on few points: thin the windows during training. The model was trained on full windows and is
   tested on 16 or 32 points.
3. Longer windows. Long-period variables have periods of hundreds of days and the window is 250 days, so
   synthetic LPVs do not help before this. PS1, Gaia and Rubin-like data need it too. Choose the window
   rule with the other surveys in mind (one TESS sector is a month).
4. Synthetic stars for rare classes (test split: 3,880 eclipsing binaries, 61 LPVs, 26 delta Scuti, 19
   Cepheids), with exact periods.
5. The spectral layer: number of channels (8 now), a third harmonic next to f, 2f and f/2, a loss that
   treats an alias as less wrong than a random miss, and how the windows of one star are combined.

Expected small gains, one ablation table near the end: normalisation (RMSNorm), activation, and similar
small parts of the transformer.

### Recipe tests on the new base (started 2026-12-02)

What the per-class numbers said (whole light curves, ZTF test stars, first candidate, exact / with half
or double; `period/breakdown.py`):

| Class | Stars | Our model (`enc_o3_ph`) | Best classical tool |
|---|---|---|---|
| Eclipsing | 4,023 | 0.86 / 0.89 | 0.67 / 0.90 (LS + doubling) |
| RR Lyrae | 1,034 | 0.85 / 0.89 | 0.90 / 0.90 (phase dispersion) |
| Rotators | 243 | 0.50 / 0.58 | 0.34 / 0.60 |
| LPV | 63 | 0.08 / 0.11 | 0.44 / 0.51 |
| Delta Scuti | 26 | 0.46 / 0.62 | 0.77 / 0.81 |
| Cepheids | 19 | 0.68 / 0.79 | 0.84 / 0.95 |

Two different problems. Cepheids, RR Lyrae and delta Scuti stars: the true period is among our
candidates (Cepheids top 5: 1.00, RR Lyrae top 5: 0.96, delta Scuti top 10: 0.88) but ranked wrong.
LPVs: the first candidate is near the true period (median ratio 1.08) but almost never within 1 %,
because a 250-day window cannot pin down a 200-day period.

The base run is `enc_ln2` (no EMA, no reconstruction head, brightness-only target, standardised targets):
class F1 0.575, period peak within 10 % 0.849, forecast 0.65 / 0.71 / 0.49 (Fourier fit 0.59 / 0.66 / 0.44).
It keeps the error as an input: the twin without it (`enc_ln2x`) is lower everywhere (forecast 0.57 /
0.67 / 0.46, period peak 0.838, class F1 0.557).

One change at a time, then the winners together:

| Run | Change against `enc_ln2` | Question |
|---|---|---|
| `enc_ln2x` | no error input (done) | does the error matter? Yes. |
| `enc_ln2b` | `period_balance = 20`: every range of log period drawn about equally often | delta Scuti stars and Cepheids, without hurting the rest? RR Lyrae get half the draws: watch them. |
| `enc_ln2c` | `windows = [250, 500, 1000, 2000]` days, 256 points at most, time encoding up to 4,000 days | LPVs and sparse stars? |
| `enc_ln2d` | a quarter of the draws are synthetic stars with exact periods, 0.03 to 500 days, 13 shapes | rare shapes? |
| E | everything that helped | do the gains add up? |

How to judge: VALIDATION stars, whole light curves, first candidate, per class; single windows with 16
to 64 points; speed. The rare classes are tiny (about 25 delta Scuti stars and 20 Cepheids), so decide
on the three rare classes pooled (about 110 stars) and on a synthetic test set of rare shapes. A change
wins when the pooled rare classes gain at least 0.10 exact and eclipsing binaries, RR Lyrae and the
overall number lose at most 0.01.

Parked by the user (2026-12-02): re-ranking the top 5 by the energy test (it costs run time), and Chen
stars with periods verified by a classical search (it is distillation from the classical tools; only
if the rare classes are still behind after B, C and D).

The runs train on a second machine (branch `quest-jobs-and-nan-guard` holds its job settings). A step
with a non-finite loss or gradient is skipped (`train_step`); the cause of those steps is not known yet.
It hit every run with the brightness-only target at a fixed step (12,900 to 13,000 with batch 256,
32,000 to 32,100 with batch 160).

## Where the paper stands (review of 2026-12-13)

All numbers: old split, 1 % tolerance, first candidate, exact / with the integer ratios of
`period.metrics` allowed (half, double, third, triple, 3/2, 2/3). Files in `period/results/`.

**ZTF, whole light curves** (5,430 test stars, `sparse_test_ZTF_whole_ln2.json`, `..._whole_fpw.json`):

| Method | Exact | With ratios | In the top 5, exact |
|---|---|---|---|
| Our model (`enc_ln2`, ZTF only) | 0.82 | 0.86 | 0.93 |
| Lomb-Scargle + doubling rule | 0.67 | 0.88 | 0.73 |
| FPW (CPU, 1.25 s per star) | 0.37 | 0.88 | 0.88 |
| Multi-harmonic AOV | 0.34 | 0.89 | 0.88 |
| Lomb-Scargle | 0.20 | 0.87 | 0.24 |

The model takes about 18 ms per star end to end; Lomb-Scargle on the GPU about 16 ms.

**Few points, ZTF** (one 250-day window, `sparse_test_ZTF_ln2.json`): `enc_ln2` 0.20 / 0.24 at 16 points,
0.52 / 0.57 at 32, 0.70 / 0.75 at 64. Best classical tool: 0.09 / 0.37, 0.26 / 0.69, 0.33 / 0.83.

**Other surveys, model trained on ZTF only** (`enc_j1`, `sparse_test_ASASSN.json`, `sparse_test_CSS.json`):

| Survey | Points | Model | Best classical |
|---|---|---|---|
| ASAS-SN | 32 | 0.37 / 0.45 | 0.16 / 0.40 |
| ASAS-SN | all | 0.61 / 0.72 | 0.29 / 0.70 |
| CSS | 32 | 0.16 / 0.20 | 0.14 / 0.41 |
| CSS | all | 0.22 / 0.26 | 0.15 / 0.44 |

ATLAS: the classical run failed (job 3708231), so there is no table.

**Synthetic stars with exact periods** (8,500 stars, 17 shapes, whole light curves): classical tools 0.53
to 0.62 exact. `enc_j1` and `enc_o3_ph` 0.23 (test set). On the validation set: `enc_ln2` 0.22, `enc_ln2c`
0.25, `enc_ln2d` (a quarter of the draws synthetic) 0.50. Dips at clock times with jitter (GMPDA models,
1,500 stars): the model 0.02, classical 0.42 to 0.49. So a model trained on catalogue stars learned what
catalogue stars look like; synthetic training repairs most of it but not all.

**Recipe tests B, C, D** (validation stars, whole light curves, exact; `breakdown_validation_ZTF_whole_recipes.json`):

| Class | Stars | `enc_ln2` | B: period balance | C: long windows | D: synthetic |
|---|---|---|---|---|---|
| Eclipsing | 3,990 | 0.857 | 0.863 | 0.863 | 0.857 |
| RR Lyrae | 1,020 | 0.881 | 0.844 | 0.878 | 0.879 |
| Rotators | 260 | 0.53 | 0.55 | 0.54 | 0.57 |
| LPV | 64 | 0.08 | 0.19 | 0.27 | 0.20 |
| Delta Scuti | 28 | 0.43 | 0.71 | 0.32 | 0.64 |
| Cepheids | 28 | 0.68 | 0.75 | 0.71 | 0.68 |

B costs RR Lyrae 4 points, so it is out. E = `enc_ln3cd` (C and D on `enc_ln3`): rare classes pooled 0.54
against 0.46 for `enc_ln2`, the best so far. Class balance (`enc_ln2k`): 0.52, eclipsing binaries -0.02.

**Cepheids**: 1,705 Cepheids with a ZTF light curve, searched again with `period.fine`; 1,610 agree with
the catalogue, 24 double, 19 half, 3 triple, 49 other (`experiments/results/cepheids/`).

**The tool**: the package `ezperiod` is built (`/projects/bfrf/hibb/ezp`); version 0.0.2 is not uploaded yet.

**The four claims today**

| Claim | Status |
|---|---|
| 1. Right peak first | Holds on ZTF and ASAS-SN. |
| 2. Few observations | Not on ZTF or CSS once ratios are allowed. Holds on ASAS-SN. |
| 3. Several surveys | ASAS-SN yes, CSS no, with a ZTF-only model. No model trained on several surveys yet. |
| 4. A tool with a known false-alarm rate | The package exists. No false-alarm rate. |

**Next, in this order**

1. `enc_ln3cd` on every test, on validation stars, next to `enc_ln2` and `enc_ln3`
   (`experiments/jobs/period_recipe.sh`): synthetic stars, few points on ZTF, ASAS-SN and CSS.
2. The pipeline numbers (`period/pipeline.py`, `period/jobs/pipeline.sh`): the model's first 5 candidates,
   then the fine search, against the classical tools treated the same way. With the Graham tolerance.
3. ATLAS: run the classical side again.
4. Thinned windows in training (never run).
5. False alarms: stars without a period and a confidence score.
6. A model trained on several surveys: waits for the union run of the base recipe (shared with `PLAN.md`).

### Results of 2026-12-13 and 12-14

All on VALIDATION stars, old split, 1 % tolerance, first candidate, exact / with ratios.

**Long windows (c) and synthetic stars (d), each alone and together** (jobs 3777252, 3783792; the same
points for every run; `sparse_validation_*_enc_ln2_enc_ln2c_enc_ln2d_enc_ln3cd.json`):

| Test | `enc_ln2` | c: `enc_ln2c` | d: `enc_ln2d` | c + d: `enc_ln3cd` |
|---|---|---|---|---|
| Synthetic stars, whole light curves | 0.22 / 0.37 | 0.25 / 0.41 | 0.50 / 0.64 | 0.55 / 0.70 |
| ZTF, 32 points | 0.53 / 0.57 | 0.51 / 0.56 | 0.51 / 0.57 | 0.49 / 0.54 |
| ZTF, full window | 0.79 / 0.83 | 0.77 / 0.82 | 0.78 / 0.83 | 0.76 / 0.81 |
| ASAS-SN, 32 points | 0.35 / 0.42 | 0.37 / 0.44 | 0.33 / 0.41 | 0.34 / 0.42 |
| ASAS-SN, full window | 0.61 / 0.73 | 0.63 / 0.73 | 0.60 / 0.72 | 0.52 / 0.74 |
| CSS, 32 points | 0.19 / 0.23 | 0.15 / 0.19 | 0.12 / 0.18 | 0.09 / 0.15 |
| CSS, full window | 0.24 / 0.29 | 0.18 / 0.22 | 0.15 / 0.23 | 0.11 / 0.19 |

- d gives the gain on synthetic stars; c adds a little.
- On ZTF single windows each costs about 1 point, together 3.
- ASAS-SN: c helps a little, d costs a little; the drop of the exact score of `enc_ln3cd` (0.52) is not in
  either alone, and the score with ratios is unchanged: it reports half or double more often.
- CSS: both cost, d more than c (0.24 -> 0.18 and 0.15), together 0.11. CSS is the survey where the
  scatter is mostly noise (see the scaling check), so both changes make the model worse on noisy windows.

**Whole light curves by class, with class balance** (`breakdown_validation_ZTF_whole_k.json`): rare three
pooled (120 stars) `enc_ln3` 0.32, `enc_ln3k` 0.43, `enc_ln3cd` 0.50; eclipsing 0.858 / 0.838 / 0.860;
all stars 0.833 / 0.826 / 0.841.

**The pipeline** (job 3777305, 5,414 stars, whole light curves, `pipeline_validation_ZTF_whole_enc_ln2_enc_ln3cd.json`).
"Tight" = Graham's tolerance with dphi = 1/27 against the catalogue period after the same fine search.

| Method | Step | Exact, 1 % | Ratios, 1 % | Exact, tight | Ratios, tight |
|---|---|---|---|---|---|
| `enc_ln3cd` | first candidate | 0.841 | 0.887 | 0.165 | 0.177 |
| `enc_ln3cd` | first + fine search | 0.841 | 0.888 | 0.842 | 0.883 |
| `enc_ln3cd` | best fit of the top 5 | 0.707 | 0.906 | 0.708 | 0.900 |
| `enc_ln2` | first + fine search | 0.831 | 0.871 | 0.830 | 0.867 |
| Lomb-Scargle + doubling | first + fine search | 0.678 | 0.888 | 0.680 | 0.880 |
| Phase dispersion | best fit of the top 5 | 0.591 | 0.903 | 0.592 | 0.895 |
| Multi-harmonic AOV | best fit of the top 5 | 0.589 | 0.903 | 0.590 | 0.895 |

The model's grid is too coarse for the tight tolerance; one fine search around its first candidate (about
9 ms per star) repairs that. Letting the Fourier fit choose among the top 5 costs the model 13 points of
exact score, because the fit cannot tell a period from its double: the model's own order picks, the fine
search only sharpens.

**The input scaling, without a model** (`period/scaling_check.py`; `scaling_check_data.json`, all stars;
`scaling_check_ls800.json`, 800 stars per N):

| Check | Standard | asinh | Error units | Plain magnitudes |
|---|---|---|---|---|
| Lomb-Scargle on the scaled values, 16 points (ratios) | 0.22 | 0.32 | 0.32 | 0.32 |
| the same, 64 points | 0.77 | 0.81 | 0.78 | 0.78 |
| Same star, ZTF and CSS: folded size within a factor 1.5 | 0.69 | 0.90 | 0.01 | 0.81 |
| Same star, ZTF and ASAS-SN | 0.61 | 0.84 | 0.18 | 0.80 |
| Stars with a scaled point beyond 10 (ZTF) | 8.5 % | 0 % | 82 % | |

The scatter the standard scaling divides by, over the typical error: ZTF 6.8, ASAS-SN 3.6, CSS 1.3 (59 %
of CSS stars below 1.5). Error units are out. asinh does not hurt a plain Fourier sum. The open question
is the forecast of `enc_ln4ka` (asinh), which is lower than that of `enc_ln4k`; see `PLAN.md`.

## Open questions and risks

- Window length. The model reads 250-day windows. One TESS sector is a month; PS1 and Gaia have a few
  dozen points over years, so a 250-day window holds almost nothing. A model for all surveys needs
  flexible or longer windows (the 512-day views of the ICML plan point the same way). Rubin-like data
  cannot be tested honestly before that.
- With very few points the model may only guess the usual period of the class. The population-guess
  reference is there to show this.
- Splits. ZTF, ATLAS and ASAS-SN share the split by Gaia id (checked 2026-11-03). The other surveys are
  not checked. A star must not be in train in one survey and in test in another.
- TESS is the largest set and could dominate training.
- The model learns the catalogue's periods, mistakes included. Synthetic training (step 6) is the answer.
- Whole light curves. The classical tools use all years; our model uses windows. The paper must say how
  a star's windows are combined, or the model must read longer windows.
- Is the paper's model the small period finder (two layers and the spectral layer) or the full encoder?
  Step 3 decides.
