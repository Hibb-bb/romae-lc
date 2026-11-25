# Code

Self-supervised encoders for light curves of variable stars (ZTF).
Every observation is one token with a real time and a real wavelength. Nothing is binned.
The encoder is trained as a token-level JEPA: it predicts the latents of hidden observations.

This page tells you these things:

- [What goes in src/ and what goes in experiments/](#what-goes-in-src-and-what-goes-in-experiments): the rule for new code.
- [After merging](#after-merging): two commands to run once in the main checkout.
- [Examples](#examples): four small scripts to start from. The first one runs in 2 to 3 minutes on a CPU.

1. [Where is what](#1-where-is-what): one line per file.
2. [How train / validation / test work](#2-how-train--validation--test-work): which step uses which split.
3. [How to train a run and how to test it](#3-how-to-train-a-run-and-how-to-test-it).
4. [Open items](#4-open-items): known problems that the clean-up did not fix.

More detail:

- `docs/CODE-MAP.md`: the main functions of every file, and old file name -> new file name.
- `docs/LIBRARY.md`: how to use the `src` library on its own.
- `docs/PLAN.md`: the research plan and the results so far.
- `legacy/README.md`: the old code that is no longer used.

## Set-up

```bash
uv sync --all-extras          # makes .venv with torch, datasets, matplotlib, wandb, scikit-learn
source .venv/bin/activate
python -m pytest experiments/tests tests -q     # CPU, a few minutes
```

Run every script from the repo root as a module: `python -m experiments.train ...`.
Do not run `python experiments/train.py`. The imports only work with `python -m`.
The files in `examples/` are the one exception: they are run by path, for example `python examples/01_toy_train_and_test.py`.

The data is the ZTFxPC set at `/projects/bfrf/data/PC_matches/ZTFxPC`. `--data sim` uses a small
simulator instead and needs no files.

## What goes in src/ and what goes in experiments/

There are two packages. `src/` was called `romae_lc/` and `experiments/` was called `project/`.

- **`src/` is the toolbox.** It holds the tokens, the time encoding, the transformer, the spectral
  layer, the encoder, data reading, windows and the wavelength analysis.
  It knows nothing about runs, recipes, splits or metrics.
  It never imports `experiments/`.
- **`experiments/` is the paper's experiment.** It holds what the model sees, the JEPA method,
  training, recipes, evaluation, jobs and tests.

How to choose for new code: if another project could use it as it is, it goes in `src/`. If it
names a run, a recipe, a split or a score, it goes in `experiments/`.

`tests/test_layering.py` fails when a file under `src/` imports `experiments` or `legacy`.
`legacy/` is frozen and still uses the old names (`romae_lc`, `project`).

## After merging

Run these two commands once in the main checkout, after this branch is merged there.
Do it when no job is running or queued from that checkout.

```bash
# 1. move the run outputs into the renamed folder (they are not in git)
mkdir -p experiments && mv project/runs project/results project/logs experiments/
# 2. install the package again, so that `import src` works from any folder
uv pip install -e .        # or: pip install -e .
```

- Old checkpoints are not edited. They store `out="project/runs/<run>"` and
  `jepa_init="project/runs/enc_j1/mae.pt"`. `experiments.utils.resolve_old_path` reads a path that
  starts with `project/` from `experiments/` when the `project/` path does not exist. Training
  (`--out`, `--jepa-init`), the checkpoint loaders, the test card (`--ckpt`) and the latent caches use it.
- Other scripts take paths as they are given. Give them `experiments/...` paths.
- `mv` fails if a folder of the same name is already in `experiments/`. Then move its content by hand.
- The golden check reads the trained runs from `experiments/runs` of the main checkout when that
  folder exists, else from `project/runs`.

## Examples

`examples/` holds four small scripts. They only call code from `src/` and `experiments/`.
Start with the first one. It needs no GPU and no data files.

```bash
python examples/01_toy_train_and_test.py     # train a tiny model on simulated stars, run the test card (2 to 3 minutes, CPU)
bash   examples/02_train_real_run.sh         # a real run on ZTFxPC with Slurm, step by step (prints the steps)
python examples/03_use_trained_encoder.py    # load a checkpoint, get features and the encoder's period estimate
python examples/04_forecast_demo.py          # hide the end of a window, plot the forecast
```

- Examples 3 and 4 use the toy checkpoint of example 1 unless you give `--ckpt`.
- Outputs go to `examples/out/` (not in git).
- A toy model's numbers and plots mean nothing. They only show that the code runs.
- `examples/README.md` says more about each one.

## 1. Where is what

The order follows the data: records, windows, masks, model, training, checkpoints, evaluation.

### The library, `src/`

| file | what it holds |
|---|---|
| `src/data.py` | `Record` (one star: times, values, errors, bands, class, period), `load_pc` (reads ZTFxPC), `simulate` (toy stars), `normalize` |
| `src/frames.py` | cutting a record into time windows: `FrameConfig`, `FrameDataset`, `frame_grid` |
| `src/tokenize.py` | observations -> tokens with (time, wavelength) positions: `tokenize`, `Tokens` |
| `src/rope.py` | the rotary position encoding for real-valued positions |
| `src/transformer.py` | the transformer blocks |
| `src/spectral.py` | the spectral layer (a learned periodogram inside the encoder) and its loss against a period |
| `src/model.py` | the encoder `RoMAE` and the masked autoencoder `RoMAEForPreTraining` |
| `src/analysis.py` | helpers to choose the time scales of the rotary encoding |

### The experiment code, `experiments/`

| step | file | what it holds |
|---|---|---|
| data | `experiments/data.py` | `load_data`: the records of each split, the class names, the data flags |
| windows | `experiments/windows.py` | records -> windows -> tokens: `TokenSpec`, the error channel, the window loaders, `WindowDataset` |
| masks | `experiments/masks.py` | which tokens are hidden: random, block, blockplus, phase band, forecast tail |
| views | `experiments/views.py` | global and local views of a window (`make_views`), for the no-EMA recipe |
| model | `experiments/backbone.py` | the encoder sizes (`--size`) and the rotary time ladder |
| model | `experiments/jepa.py` | the model: `TokenJEPA` (EMA and no-EMA), the predictor, `forward_views`, `sigreg` |
| model | `experiments/star.py` | the star-level LeJEPA term (`--star-weight`): the star projector, its SIGReg, `star_loss` |
| training | `experiments/recipe.py` | reads a recipe file (TOML) and turns it into training flags |
| training | `experiments/recipes/` | one recipe file per run (`enc_j1`, `enc_o2_*`, `enc_o3_*`, `enc_le1`, `enc_ls1`, `enc_le2`, `enc_lt1`, `enc_lts1`); `base.toml` and `from_j1.toml` are shared parts |
| training | `experiments/train.py` | the training script: flags, loop, validation every few steps, checkpoints |
| training | `experiments/probes.py` | the small probes that run during training (linear class probe, log-period ridge, shuffle score, hand-feature baseline) |
| training | `experiments/tracking.py` | wandb logging and step timers |
| training | `experiments/utils.py` | small helpers: learning-rate schedule, seeds, device, JSON logs, `resolve_old_path` (old `project/` paths) |
| checkpoints | `experiments/checkpoint.py` | save and load: `mae_state`, `jepa_state`, `load_mae`, `load_encoder`, `EncoderMeta` |
| evaluation | `experiments/eval/encode.py` | encodes every window once and saves the latents (`latents.pt`, `latents_test.pt`) |
| evaluation | `experiments/eval/card_class.py` | test card 1: class macro F1 with the star probe |
| evaluation | `experiments/eval/card_period.py` | test card 2: log-period probe, and the hit rate of the spectral peak |
| evaluation | `experiments/eval/card_phase.py` | test card 3: phase R2 per token |
| evaluation | `experiments/eval/card_forecast.py` | test card 4: fill in hidden points (last days, random gaps, a phase gap) |
| evaluation | `experiments/eval/test_card.py` | runs the four cards for one run and writes one JSON file |
| evaluation | `experiments/eval/summary.py` | one table over the JSON files of many runs |
| evaluation | `experiments/eval/classify_rf.py` | the random-forest reference for the class task |
| evaluation | `experiments/eval/card_xsurvey.py` | the cross-survey card: fit a probe on one survey, score it on another; retrieval and the survey probe |
| evaluation | `experiments/eval/period_windows.py` | the sparse period test: the same few points of one window for the model and for the classical tools; writes the points file and the model's candidate periods. See [Sparse test](#sparse-test) |
| evaluation | `experiments/eval/rf_xsurvey.py` | cross-survey baseline 0: hand-made features and a random forest, no encoder |
| evaluation | `experiments/eval/card_demo.py` | forecast example plots (figures only, no score) |
| evaluation | `experiments/eval/common_eval.py` | helpers the cards share (no command line) |
| evaluation | `experiments/eval/style.py` | plot colours |
| evaluation, extra | `experiments/period_probe.py` | many period read-outs from the latents next to Lomb-Scargle, on validation. Not part of the test card |
| evaluation, extra | `experiments/phase_probe.py` | phase of a window's start from the window latent, on validation. Not part of the test card. The phase card uses its `reference_phase` |
| evaluation, extra | `experiments/fold.py` | the phase-fold test of a period. Only `period_probe.py` uses it |

### Jobs, tests, the rest

| path | what it holds |
|---|---|
| `experiments/jobs/train.sh` | Slurm job: trains one recipe, in several linked jobs if needed, then runs the test card |
| `experiments/jobs/test_card.sh` | Slurm job: the test card of one or more runs |
| `experiments/jobs/xsurvey.sh` | Slurm job: the cross-survey evaluation of one or more runs. See [Cross-survey evaluation](#cross-survey-evaluation) |
| `experiments/jobs/period_windows.sh` | Slurm job: the sparse period test, model side. Then `period/jobs/points.sh`. See [Sparse test](#sparse-test) |
| `experiments/jobs/demo.sh` | Slurm job: the forecast example plots |
| `experiments/jobs/after_done.sh` | waits for a file, then submits a job |
| `experiments/jobs/in_session.sh` | runs a command inside a running Slurm session named `debug` |
| `examples/` | four small example scripts and the toy recipe `toy.toml`. See [Examples](#examples) |
| `experiments/tests/` | tests of `experiments/`. `golden.py` is the before/after check of the clean-up |
| `tests/` | tests of the library. `test_layering.py` checks that `src/` does not import `experiments/` or `legacy/` |
| `experiments/runs/NAME/` | one folder per run (not in git): `args.json`, `log.jsonl`, `last.pt`, `mae.pt`, `DONE`, the latent caches |
| `experiments/results/` | evaluation results (not in git). The test cards are in `experiments/results/test_card/` |
| `legacy/` | old code, frozen. Nothing imports it. See `legacy/README.md` |
| `docs/` | the plan, the notes, the audits of the clean-up |

## 2. How train / validation / test work

### Where the splits come from

- ZTFxPC has three fixed splits made upstream: 43,497 train, 5,472 validation and 5,464 test stars.
  No star is in two splits.
- `experiments.data.load_data` loads `train` and `validation` unless a script asks for `test` by name.
- Stars with fewer than 8 good points are dropped (`--min-points`). That leaves 43,191 train and
  5,414 validation stars.
- Every star is scaled per band with the median and the scatter of its whole light curve.
- Training needs stars long enough for a sequence of windows. With 8 windows of 250 days that leaves
  40,309 train stars. `enc_le1` uses one window per sample, so it keeps more.
- `--data sim` makes its own split: 60 % train, 20 % validation, 20 % test.

### The rule

- **Train**: the encoder learns from it. Probes are fitted on it.
- **Validation**: watching a run while it trains, picking a probe's epoch or read-out, fitting the
  forecast decoder, demo plots, and comparing runs.
- **Test**: final numbers only.
- **Catalogue period**: it is a training target on train stars (the spectral aux loss, the
  phase-band mask). At evaluation it is only a target, a mask for a test, or a baseline.
  It is never an input of the encoder.

Today's scripts do not follow this rule everywhere. Section 4 lists where.

### Which step uses which split

Training (`experiments/train.py`):

| step | split | for what | where in the code |
|---|---|---|---|
| gradient steps | train | the encoder loss | `build_loaders`, `train_step` |
| rotary time ladder | train (128 stars, `--ladder-curves`) | the time scales of the position encoding; no labels | `build_tokens` -> `backbone.get_ladder` |
| error-channel statistics | train | scaling the error channel of the tokens | `build_tokens` -> `windows.err_stats` |
| catalogue period as a target | train | the spectral aux loss (`--spectral-aux 0.5`, every run); the `phaseband` mask (`enc_o3_fcph_pband`); period-hit logging of the views (`enc_le1`) | `Run.train_periods`, `window_loss`, `views_loss`, `jepa.forward_views` |
| validation loss | validation: 1,000 stars (`--val-objects`), 931 of them long enough | the loss with random points hidden and with stretches hidden; no aux loss | `validation_losses` |
| probes during training | fit: 4,000 train stars (`--probe-train`). Score: the validation-loss stars, so at most 931 (`--probe-val 2000` cannot give more) | linear class probe (13 classes) and ridge on log period | `evaluate` -> `probes.probe` |
| hand-feature baseline | the same stars as the probes | the bar the encoder has to clear | `baseline` |
| shuffle score | validation (512 of the validation-loss stars) | does the encoder use the order in time | `evaluate` -> `probes.shuffle_score` |
| the final checkpoint | none | `mae.pt` is the last step. No step is picked on validation | `finish` |

Evaluation (`experiments/eval/`), as `test_card.py` runs it:

| step | fit on | picked on | scored on | notes |
|---|---|---|---|---|
| `encode.py` | - | - | - | `latents.pt` holds train + validation, `latents_test.pt` holds test. Every window of every star, stride 0.25 window |
| class card (`card_class.py`) | train | validation (best epoch, macro F1) | **test** | 13 classes, 40 epochs, seeds 42 / 100 / 200 |
| period card, log-period probe (`card_period.py`) | train | validation (best epoch, R2) | **test** | the same probe with one output |
| period card, spectral peak (`card_period.py`) | nothing is fitted | - | **validation**, all stars with a period | the encoder's own period estimate against the catalogue period |
| phase card (`card_phase.py`) | 70 % of 600 validation stars | - | the other 30 % of the **validation** stars | the split is by star |
| forecast card (`card_forecast.py`) | decoder on 1,000 validation stars | - | **test**, all stars with 64 points or more | windows do not overlap (stride 1.0). Three modes: last 10 days, 30 % random gaps, a 0.2-cycle phase gap |
| random forest (`classify_rf.py`, only with `--rf`) | train + validation | fixed parameters, no search | **test** | 16 classes, 3 seeds |

Outside the test card:

| step | fit on | scored on | notes |
|---|---|---|---|
| `card_forecast.py` run by hand with its defaults | 70 % of 600 validation stars | the other 30 % | stride 0.25. This is the protocol of the forecast numbers in `docs/PLAN.md` |
| `experiments/period_probe.py` | train | validation | 13 read-outs; the best one is picked on validation and reported on validation. It never scores test |
| `experiments/phase_probe.py` | train windows | validation windows | |
| `card_demo.py` | - | - | validation stars; figures only |

### Where the catalogue period is used

- As a training target, on train stars only: the spectral aux loss in every run, the `phaseband` mask
  in `enc_o3_fcph_pband`, and the period-hit numbers that `forward_views` logs.
- As an encoder input: never. The phase rope of the predictor uses the spectral layer's own estimate.
- At evaluation: it is the target of the period probes and of the spectral-peak test. The phase card
  builds its phase target from it. The forecast card uses it for the phase-gap mask and for one
  Fourier baseline. The demo uses it to pick stars and to fold the plots.

## 3. How to train a run and how to test it

### Recipes

A recipe is a TOML file in `experiments/recipes/`. Its keys are the flags of `experiments/train.py`
(`--mask-ratio` is `mask_ratio`).

- The defaults live in the parser of `experiments/train.py`. A recipe sets some of them.
- `extends = "other.toml"` takes another recipe first. `enc_o3_fcph.toml` extends `enc_o3_ph.toml`,
  which extends `from_j1.toml`, and so on down to `base.toml`.
- A flag on the command line beats the recipe.
- A key that is not a flag stops the run. So does a wrong value.
- Run settings are not recipe keys. Give them on the command line: `--out`, `--workers`,
  `--pin-memory`, `--eval-every`, `--ckpt-every`, `--time-budget`, `--wandb`, `--device`.
- The checkpoint stores all flags (`args`) and the text of the recipe files (`recipe`).

`python -m experiments.train --help` lists every flag.

### The star-level term (`enc_ls1`)

`enc_ls1` is `enc_le1` plus one more loss term, after hchen38's LeJEPA code. The token-level loss stays as it is.

- Each view gives one vector per star: the mean of its token latents. A projector (`--star-proj`,
  default 2048 2048 512) maps it. Every view is pulled to the mean of the global views, and SIGReg
  (`--star-slices`, default 1024) keeps the projected vectors Gaussian over the stars of the batch.
- The loss is the token-level loss plus `--star-weight` x (invariance + `--star-lambda` x SIGReg).
  `--star-weight 0` is the default and means off. The term needs `--jepa-no-ema`.
- The projector is used in training only. The probes and the test card read the encoder's token
  latents, which is the vector before the projector.
- The log has `star_inv`, `star_sig`, `star_z_std`, `star_pool_std` and `star_view_tokens`. A `star_z_std`
  or `star_pool_std` that falls towards 0 means the stars collapse to one point.
- The code is in `experiments/star.py`. Its SIGReg has another scale than the token-level one: it is multiplied by the number of stars.

### Tied target (`enc_lt1`, `enc_lts1`)

`--target-tied` changes what the token-level loss predicts. It is off by default and needs `--jepa-no-ema`.

- Why. In `enc_le1` the target of a point is the encoder's own output at that point. We measured the
  result with `experiments/eval/token_spread.py`: `enc_le1` and `enc_ls1` give every point of a star the
  same 16 numbers, and `enc_le2` gives numbers that vary inside a window but hold no brightness. The
  prediction loss is then small for free, and the forecast test fails.
- What. The target of a point is a small network (`model.tied`) on the point's own values: magnitude and
  error. It reads no time, no band, no other point and no encoder output. So the predictor can only be
  right when it knows the brightness at that time.
- SIGReg is on these targets, over all real points of the window. It keeps them from collapsing, so there
  is no EMA and the targets are not detached. SIGReg is no longer on the encoder tokens.
- The prediction loss counts only the points that the predicting view did not keep. A kept point's value
  is in the view's input, so predicting it would be a copy.
- The views, the predictor, the phase rope, the spectral aux loss and the star-level term are unchanged.
- `enc_lt1` is `enc_le1` with the tied target and `jepa_proj = 2`. The target reads two numbers, so a
  2-number Gaussian target can be reached exactly; 16 numbers could not. `enc_lts1` is `enc_lt1` plus the
  star-level term of `enc_ls1`.
- The log has `lejepa_tied_std` (spread of the targets, SIGReg wants 1), `lejepa_pred_std`,
  `lejepa_hidden_share` (share of the view and point pairs that count) and `lejepa_pred_r2`. Watch
  `lejepa_pred_r2`: it is 1 - prediction error / target variance, so 0 means the predictor gives the mean.
  `lejepa_z_std` is not logged for these runs.
- The forecast card needs no change: for a tied model its "target latent" is the target network on the
  hidden point's own values. `token_spread.py` also reports the target network, as `t`.
- A checkpoint stores `target_tied` only when it is on. A run from before the flag resumes with it off.

### Dense, local and thin views, and the CLS as the star vector (`enc_le2`)

`enc_le2` is `enc_le1` with other views and with a star-level term on the CLS token. Every option below is
off by default, so `enc_le1` and `enc_ls1` compute what they did before.

- Global views are dense: `--view-keep-global 0.8` keeps 80 % of the window's points. They give the targets.
  Without the flag the global views use `--view-keep`, like the local views.
- Local views are a 60 to 200 day stretch with about half of the window's points (`--local-span 60 200`,
  `--view-keep 0.5`). With `--views-predict local` only they predict the targets. From a dense global view
  the prediction would be a copy. The prediction loss is a mean over the views that predict. The token
  SIGReg still reads the tokens of the global and the local views.
- Thin views (`--views-thin 4`, `--view-keep-thin 0.12`) are the whole window with few points. The encoder
  encodes them, and they only add rows to the star-level term. They are not targets, the predictor never
  sees them, and their tokens are not in the token SIGReg. They need `--star-weight`.
- `--star-pool cls`: the star vector of a view is the encoder's CLS output, not the mean of its token
  latents. It goes through the star projector and has its own SIGReg there. It never enters the 16-number
  token projection or the token SIGReg. The encoder has a CLS token in every run, so no flag turns it on.
  The probes and the test card read this CLS output as the window vector.
- The log also has `lejepa_view_tokens_thin`. `star_z_std` and `star_pool_std` still describe the global
  views. `star_view_tokens` is the mean over all views of the star-level term, the thin ones included.
- A checkpoint stores `star_pool` only when it is `cls`. A run from before these flags resumes with them off.
- GPU memory grows with the number of view rows (views x stars per step), not with the tokens. The spectral
  reader needs about 55 MB per row. `enc_ls1` has 6 x 256 = 1,536 rows and fills the 95 GB card. `enc_le2` has
  8 views, and 8 x 256 = 2,048 rows ran out of memory. So `enc_le2` has 160 stars per step (1,280 rows) and
  53,600 steps, which is the same 200 epochs.

### Train on the cluster

Submit from the repo root. The script trains, and then runs the test card.

```bash
sbatch --job-name=enc_o3_ph experiments/jobs/train.sh enc_o3_ph
# a long run as two linked jobs:
sbatch --job-name=enc_le1 --time=24:00:00 --export=ALL,MAX_LINKS=2,BUDGET=84000 experiments/jobs/train.sh enc_le1
```

- The first argument is a recipe name or the path of a `.toml` file. More arguments go to
  `experiments.train` and beat the recipe.
- The run folder is `experiments/runs/<recipe name>`. Set `OUT` for another folder.
- `BUDGET` is the training time of one job in seconds. `MAX_LINKS` is how many jobs the run may take.
  A later job resumes from `last.pt`.
- `EVAL=0` trains only.
- The script uses `.venv` in the repo root. Set `VENV` for another one. A checkout without a `.venv`
  folder uses `/projects/bfrf/hibb/romae-lc/.venv`.
- The `enc_o2_*` and `enc_o3_*` recipes start from `experiments/runs/enc_j1/mae.pt`. That file has to exist.
- `enc_j1` itself was trained by older code. Its recipe gives the same flags, not the same code.
  Keep its `mae.pt`. Training it again will not give the same weights.

### Train by hand

```bash
python -m experiments.train --recipe experiments/recipes/enc_o3_ph.toml --out experiments/runs/NAME --wandb
```

A small run on simulated stars, on the CPU (about 2 minutes with 4 threads). It uses the `enc_le1` recipe and makes
everything small on the command line:

```bash
python -m experiments.train --recipe experiments/recipes/enc_le1.toml --data sim --n-sim 300 \
    --width 24 --depth 2 --heads 2 --dec-width 48 --dec-heads 2 --dec-depth 1 \
    --window 100 --min-tokens 4 --max-tokens 64 --batch-size 8 --steps 20 --eval-every 10 \
    --probe-train 64 --probe-val 32 --shuffle-objects 16 --ladder-curves 8 \
    --local-span 10 30 --view-keep 0.3 --sig-slices 64 --workers 0 --device cpu \
    --out /tmp/toy_le1
```

On a busy login node, put `OMP_NUM_THREADS=4` in front. Without it the run can be many times slower.
The same flags work with `enc_ls1.toml`. Add `--star-proj 64 64 32 --star-slices 64` to make the star projector small too.

What a run folder holds:

- `args.json`: every flag of the run. `ladder.json`: the time ladder.
- `log.jsonl`: one row per log step and per validation.
- `last.pt`: the newest checkpoint, with the optimizer. A run started again with the same `--out`
  resumes from it. Model and data flags then come from the checkpoint, not from the command line.
- `mae.pt` and `DONE`: written when `--steps` is reached. `mae.pt` is what the evaluation loads.

### The test card

```bash
sbatch experiments/jobs/test_card.sh enc_o3_ph enc_o3_fcph       # on the cluster
python -m experiments.eval.test_card --run enc_o3_ph             # by hand
python -m experiments.eval.summary                               # one table over all runs
```

- `--run NAME` reads `experiments/runs/NAME/mae.pt`. `--ckpt PATH` takes any checkpoint.
- It first makes `latents.pt` and `latents_test.pt` next to the checkpoint, if they are missing.
- It then runs the class, period, phase and forecast cards and writes
  `experiments/results/test_card/NAME.json`. The file is written after every card.
- A card that is already in the file is skipped. So a job that ran out of time can be submitted again.
  `--force` runs everything again. `--cards class period` runs only some cards.
- `--rf` (or `RF=1` for the job) adds the random-forest reference.
- `PERIOD_PROBE=1` for the job also runs `experiments.period_probe` (validation read-outs).
- `experiments.eval.summary` prints the table. The line under the table says which split each column is
  scored on.

The test card of the small run from above (5 to 10 minutes on the CPU):

```bash
python -m experiments.eval.test_card --ckpt /tmp/toy_le1/mae.pt --data sim --results /tmp/toy_le1/results \
    --epochs 2 --workers 0 --min-context 4
python -m experiments.eval.summary --dir /tmp/toy_le1/results/test_card
```

Each card also runs alone, for example `python -m experiments.eval.card_forecast --help`.
The forecast example plots: `sbatch experiments/jobs/demo.sh enc_o3_fcph_pband`.

### Cross-survey evaluation

The question: does an encoder that learned from one survey work on another survey?
The plan is to train on ZTF and ASAS-SN and to test on ATLAS. This section is the evaluation only.

**The dataset.** `/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2` has one row per star that at least
two of the three surveys saw: 41,340 train, 5,204 validation and 5,133 test stars. Each row holds seven
bands: `g_ZTF`, `r_ZTF`, `i_ZTF`, `c_ATLAS`, `o_ATLAS`, `g_ASASSN`, `V_ASASSN`. A band the star lacks is empty.
Every row has the star's Gaia id.

**`--surveys`.** A data flag of `experiments.train` and `experiments.eval.encode`.

- `--surveys ZTF` keeps only the points of the ZTF bands. The names are `ZTF`, `ATLAS` and `ASASSN`; give
  one or more.
- Not set, or `--surveys all`: every band of the dataset, as before.
- Band numbers do not change. `c_ATLAS` is band 3 with or without the flag, so the band table of a model
  and old checkpoints stay valid.
- A star with fewer than `--min-points` points left is dropped.
- A checkpoint stores `surveys` only when the run set it. An old checkpoint means "not set".
- Every record keeps the Gaia id (`record.meta["id"]`) and the survey list (`record.meta["surveys"]`).

**Caches per survey.** `encode --surveys ATLAS --data .../ZTF-ATLAS-ASASSN-min2` encodes the ATLAS points
only. A cache now also stores each star's Gaia id and class name, and the data root and the surveys in
its meta. Old caches still load in the old scripts; the cross-survey card needs new ones.
`encode` prints how many stars of each split have at least one valid window (a window with the
checkpoint's `min_tokens` points or more). Read this line for ATLAS: it has a few hundred points per star, far fewer than ZTF,
and the ZTF encoders use 250-day windows. A star with no valid window is not scored.

**The card.** `experiments/eval/card_xsurvey.py` reads caches only. It needs no GPU.

```bash
R=experiments/runs/enc_le1
python -m experiments.eval.card_xsurvey --fit $R/latents_min2_ZTF.pt $R/latents_min2_ASASSN.pt \
    --score $R/latents_min2_ATLAS_test.pt --pair-cache $R/latents_min2_ZTF_test.pt \
    --score-fit $R/latents_min2_ATLAS.pt --epochs 40
```

- `--fit`: one or more caches with train and validation. Two surveys give one row per star and survey.
- `--score`: the cache with the test stars. They are only scored (the rule of section 2).
- `--pair-cache`: a test cache of another survey, for retrieval and the survey probe.
- `--score-fit`, `--pair-fit`: the train caches of the score survey and of the pair survey, for the survey
  probe. The card finds them on its own when they are among the `--fit` caches.
- `--test-ids-from`: test caches of other surveys. Only the test stars that all of them have are scored,
  so two surveys can be compared on the same stars.
- Stars are matched by Gaia id. A fit star that is also a test star is dropped.
- Labels are compared by class name, never by number. The classes scored are the ones that the fit train
  stars and the test stars both have, without the three anomaly classes. Other stars are dropped.
  The printed lines and `n` in the JSON say how many stars each step drops.
- The result is `experiments/results/xsurvey/RUN_FIT_to_SCORE.json`.

What the numbers mean (all on test stars):

| key | what it is |
|---|---|
| `class` `macro_f1`, `acc` | fine-class macro F1 and accuracy of the "mean" star probe of the class card. Fitted on the fit caches' train stars, epoch picked on their validation stars. Mean and std of 3 seeds |
| `logp` `r2`, `rec10` | the log-period probe: R2, and the share of stars whose period is right within 10 % |
| `retrieval` `top1`, `top5`, `median_rank` | each test star's vector in one survey is compared with all test star vectors of the other survey (cosine similarity). `top1` is the share of stars whose own vector comes first. Both directions. `n` is the number of stars in both caches, and `chance_top1` is 1 / n. `raw` uses the vectors as they are; `standardised` first removes the mean and the scatter of the fit train stars |
| `survey_probe` `balanced_accuracy` | a logistic regression tells the two surveys apart from the star vector. Fitted on train stars, scored on test stars, the same stars in both surveys. 0.5 = the surveys cannot be told apart, 1.0 = fully apart |

The star vector is the mean of the encoder's window vectors of the star.

**Baseline 0.** `experiments/eval/rf_xsurvey.py` uses hand-made features and a random forest, with no encoder.
It reads the records, one survey at a time, and follows the protocol of `classify_rf` (grid search on train
with validation held out, then train + validation, three seeds, test once). The 34 features do not name a
band, so a forest fitted on ZTF can read ATLAS: 4 numbers of the whole record, 10 statistics of all points
together, and the same 10 of the two bands with the most points. It also reports a log-period forest (`logp`).

```bash
python -m experiments.eval.rf_xsurvey --fit-surveys ZTF --score-survey ZTF
python -m experiments.eval.rf_xsurvey --fit-surveys ZTF ASASSN --score-survey ATLAS
```

**The job.**

```bash
sbatch experiments/jobs/xsurvey.sh enc_le1 enc_ls1                       # caches and cards for each run
sbatch --export=ALL,HAND=1 experiments/jobs/xsurvey.sh                   # baseline 0 only
sbatch --export=ALL,MAX_ROWS=300,HAND=1 experiments/jobs/xsurvey.sh enc_le1    # a quick smoke run
```

- For each run it writes `latents_min2_ZTF.pt`, `latents_min2_ASASSN.pt`, `latents_min2_ATLAS.pt` (train +
  validation) and the three `..._test.pt` caches into the run folder. A cache that exists is not made again.
- Then it runs the card for: fit ZTF -> score ZTF, ASASSN, ATLAS; fit ASASSN -> score ASASSN; fit ATLAS ->
  score ATLAS; fit ZTF + ASASSN -> score ATLAS. The pairs for retrieval and the survey probe are ZTF with
  ATLAS, ZTF with ASASSN and ASASSN with ATLAS.
- `HAND=1` adds baseline 0 for ZTF, ASASSN and ATLAS on their own, and for ZTF + ASASSN -> ATLAS. The
  results go to `experiments/results/xsurvey_hand/`.
- `MAX_ROWS=N` reads only the first N rows of each split. Caches and results then carry `_rowsN` in their
  names, so they never mix with the full ones.

Limits to keep in mind:

- The test vector is the encoder output. A shared-space vector for ATLAS (from the predictor) is not built yet.
- The runs so far were trained on ZTFxPC. Their token scaling (the error channel) was measured on ZTF.
- The test sets differ from survey to survey, because a star needs points and a valid window in the survey.
  Use `--test-ids-from` for a comparison on the same stars.

### Tests and the golden check

```bash
python -m pytest experiments/tests tests -q
CUDA_VISIBLE_DEVICES= python -m experiments.tests.golden check --strict
```

The golden check compares today's code with files recorded before the clean-up (in `.golden/`, not
in git): the flags of the 10 runs, the outputs of the 9 trained checkpoints on a fixed batch, and
5 short training runs. It reads the checkpoints from the main checkout (`/projects/bfrf/hibb/romae-lc`):
from `experiments/runs` when that folder exists, else from `project/runs`.

## 4. Open items

The clean-up moved and renamed code. It did not change what any evaluation computes.
These known problems are still there.

### Split protocol

1. **Test numbers are used to compare runs.** The results table in `docs/PLAN.md` ("Option 3
   results") compares runs by class F1 on test, and decisions were drawn from it. The validation
   score of the same probe is saved (`val_best` in the card, `class_f1_attn_val` in its headline).
   `summary.py` still prints the test number.
2. **The PLAN table mixes splits without saying so.** Forecast columns are validation numbers,
   class F1 is a test number, and "period within 10 %" is the best of 13 read-outs on validation.
3. **`period_probe.py` never scores test.** Its best read-out is picked on validation and reported
   on validation, so the number is too good.
4. **The peak and phase cards score validation, not test.** By the rule, final numbers belong on test.
5. **Each probe fits on a different set.** The class and period probes fit on train. The random
   forest fits on train + validation. The forecast decoder fits on validation stars. The phase probe
   fits on 70 % of 600 validation stars.
6. **The same metric has more than one protocol.** Forecast by hand: 600 validation stars, stride
   0.25. Forecast in the test card: all test stars, stride 1.0. Class probe: 13 classes. Random
   forest: 16 classes. Probe during training: linear, 13 classes.
7. **The probe during training is smaller than its flag says.** `--probe-val 2000` draws from the
   validation-loss stars (`--val-objects 1000`, 931 after the length filter). It also only sees
   stars long enough for 8 windows.
8. **Every run trains with the catalogue period as a target** (`--spectral-aux 0.5`, train stars).
   This is not a leak between splits. But the period and phase numbers are not label-free, and
   `docs/PLAN.md` only states the rule for inference.
9. **Scaling uses the whole light curve.** The median and scatter of a star include the points that
   the forecast and gap tests hide. `--norm-days` exists; no run uses it.
10. **The forecast masks are not seeded.** `card_forecast.py` draws them with `torch.rand` and nothing
    seeds it. The gap and phase-gap numbers move a little from run to run. `--seed` only fixes the stars.
11. **The random-forest parameters have no known source.** `test_card.py` uses fixed values
    (`RF_PARAMS`) taken from the old job script. Nobody knows which data they were tuned on.
12. **The peak, phase and forecast cards read `--data`, not the checkpoint's data.** The default is
    ZTFxPC. The class and period probes use the data path stored in the checkpoint.

### Other

- **No test card files exist yet for the trained runs.** Their results are in the old folders of the
  main checkout (`experiments/results/attn_probe_<run>`, `experiments/results/jepa_forecast`, and others,
  once the folders are moved as in "After merging"), written by the old scripts. Run `experiments/jobs/test_card.sh` on a run to get its
  `test_card/NAME.json`.
- **`enc_le1` is not trained yet.** The golden check covers its flags but not its checkpoint.
- **`enc_j1` cannot be rebuilt as it was** (see section 3).
- **`experiments/period_probe.py` (1,177 lines) and `experiments/fold.py` were not reworked.** They were only
  trimmed.
- **Do not merge this branch into `main` while a training chain is queued there.** A queued job runs
  the code of the checkout it was submitted from, and its old job script is gone on this branch.
- **The Python environment belongs to the main checkout.** Its editable install points there. From
  another checkout, `python -m ...` from that checkout's root imports the right code. A script run
  by its path does not. Until the package is installed again ("After merging"), the environment still
  exposes the old name `romae_lc` and not `src`.
- **`pytest` without a path runs only `tests/`** (`pyproject.toml`). Give both folders, as above.
- **Older notes in `docs/` use old file and folder names** (`romae_lc/`, `project/`; `EXPERIMENTS.md`, `ROPE.md`, `SPECTRAL-LAYER.md`, the
  session notes, the design doc). `docs/CODE-MAP.md` has the table old name -> new name.
- **A checkpoint trained with a removed option cannot be loaded or resumed here.** The scripts say so
  and name the git tag `pre-cleanup`, which holds the full old tree.

## Period-finding baselines (`period/`)

The folder `period/` holds the classical period-finding baselines (cuPeriod, nifty-ls) and the
shared scoring of candidate periods. It has its own Python environment (`period/.venv`) and does
not import `src/` or `experiments/`. See [`period/README.md`](period/README.md).

### Sparse test

Does the spectral layer still find the period when a window has few observations, where the
classical tools fail?

- **What is compared.** Our model (`model:RUN`: the top 10 peaks of the spectral layer's logits)
  and the classical tools (Lomb-Scargle, PDM and others), on one 250-day window per star, cut
  down to N = 16, 24, 32, 48, 64, 96, 128 points and `all` (the window, at most 256 points).
- **Like for like.** Both sides get exactly the same points. `experiments.eval.period_windows`
  picks them (no checkpoint is needed for that), writes them to a points file in raw units, and
  runs each encoder on the points of that file. The classical tools read the same file.
  The model may only use these points, so they are standardised with their own median and
  scatter per band (`--norm points`), not with those of the whole light curve as in training.
  `--norm pooled` uses one scale for all bands; it is steadier with few points per band.
  Two more things keep it fair. Two candidates of one row must be different peaks by the same
  rule on both sides (at least 3 / baseline apart in frequency), so "the first k" means the
  same. And every candidates file carries a hash of the points it was made from
  (`points_id`); `period.score --points` stops (or leaves the file out, in the job) when a
  file was made from other points, and warns when the methods do not have the same stars.
- **The classical Lomb-Scargle at small N.** `ls_offset` fits one sinusoid and one free offset
  per band together, at every trial frequency. Taking the band means off first (`nifty_ls`
  with merged bands) loses signal when a band has about 8 points, so at N = 16 compare the
  model with `ls_offset`. From N = 24 on the two agree.
- **The references.** `ls_double` and `ls_offset_double` (Lomb-Scargle plus the usual fold test
  for twice the period: the fair classical first candidate), `prior` and `prior_class` (the most common periods of
  the train split, no light curve: what population knowledge alone gives), and the chance row.
- **The detection limit.** For each row, the number of points Lomb-Scargle needs to see a
  sinusoid of the star's amplitude above the noise: `N_min = 4 ln(M / FAP) (sigma / A)^2`. The
  tables give the recall of every method below and above it. It is a guide, not a hard bound.
  The noise `sigma` is the median reported error (the main tables). A second set of tables
  uses the scatter around the fitted sinusoid; it is larger for eclipsing binaries and puts
  more rows below the limit, so do not quote it alone.
- **How to run.** Two jobs, in this order (the second needs the files of the first):

```bash
sbatch experiments/jobs/period_windows.sh enc_o3_ph enc_j1 enc_le1 enc_le2   # main environment
sbatch period/jobs/points.sh                                                  # period environment
```

The first writes `experiments/results/period_windows/points_test_ZTF.parquet` and one
`model_RUN_test_ZTF.parquet` per run. The second writes `period/results/classical_test_ZTF.parquet`
and the tables and the figure `period/results/sparse_test_ZTF.json` and `.png`. For another
survey set `SURVEYS` (and `DATA`) for both jobs. The first job stops when the points file with
that name was made with other settings (another data root, N list, seed); set `LABEL` for both
jobs to give such a run its own files. The details, the formulas and a small try on
the login node are in [`period/README.md`](period/README.md), section "Sparse test".

## Credits

RoMAE: Zivanovic et al. 2025, [arXiv:2505.20535](https://arxiv.org/abs/2505.20535).
LeJEPA (SIGReg, views): Balestriero and LeCun 2025, [arXiv:2511.08544](https://arxiv.org/abs/2511.08544).
The full list is at the end of `docs/LIBRARY.md`. MIT license.
