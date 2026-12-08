# How to run the class-balanced runs on the second machine

Written 2026-12-08 on Delta, for the agent on the second machine (Quest). Read all of it before you start.

## What to run

Two training runs. Both are in `experiments/recipes/`.

| Run | What it is | Differs from its base in |
|---|---|---|
| `enc_ln2k` | `enc_ln2` with the training stars drawn balanced by class | `class_balance = 20` |
| `enc_ln3k` | `enc_ln3` with the training stars drawn balanced by class | `class_balance = 20` |

The two bases:

- `enc_ln2` is the base run you trained before (no EMA, no reconstruction head, tied target on the
  brightness, standardised targets). Its SIGReg pools the targets of all points of a batch.
- `enc_ln3` is `enc_ln2` with SIGReg inside every window (`sig_group = "window"`): the statistic is
  computed over the points of one star's window, each window by itself, then averaged. It is training on
  Delta (job 3748105). You do not need to train it, unless the user asks.

Together they give a 2 x 2 table: SIGReg over the batch or inside a window, with or without the balance.

## Why

On the rare classes the classical period tools beat our model. First candidate within 1 %, whole light
curves, ZTF test stars: long-period variables 0.05 (PDM 0.44), delta Scuti 0.46 (PDM 0.77), Cepheids 0.63
(PDM 0.84). 74 % of the training stars are eclipsing binaries.

## What the balance does

`--class-balance CAP` (`experiments/windows.py`, `class_weights`): a star is drawn with a weight of
1 / the number of training stars of its class, so every class gets the same share of the draws. The
weights are cut so that no star is drawn more than `CAP` times as often as the least drawn one. Draws are
with replacement. An epoch keeps its length (as many draws as there are training stars).

With the cap of 20, on the ZTF training split:

| Class | Stars | Share of the stars | Share of the draws | Drawn x as often as an ECL star |
|---|---|---|---|---|
| ECL | 32,110 | 73.8 % | 27.2 % | 1.0 |
| RR | 8,440 | 19.4 % | 27.2 % | 3.8 |
| ROT | 1,863 | 4.3 % | 27.2 % | 17.2 |
| LPV | 478 | 1.1 % | 8.1 % | 20.0 |
| CEP | 214 | 0.5 % | 3.6 % | 20.0 |
| DSCT | 203 | 0.5 % | 3.4 % | 20.0 |
| ELL | 124 | 0.3 % | 2.1 % | 20.0 |
| PCEB | 65 | 0.1 % | 1.1 % | 20.0 |

**The labels only choose which stars are drawn. The model never gets a label.** But a run with this flag is
not label-free in the strict sense. Do not describe it as label-free.

The flag cannot be on together with `--period-balance` (the same idea with periods in place of classes,
which needs no labels; run `enc_ln2b`, queued on Delta).

## Get the code

Everything is on `main` of `github.com/Hibb-bb/romae-lc`. Your branch `quest-jobs-and-nan-guard` has the
job-script settings for Quest (commit 6d01167). Keep that branch and merge `main` into it:

```bash
git fetch origin
git checkout quest-jobs-and-nan-guard
git merge origin/main
```

`main` did not change `experiments/jobs/train.sh` since your branch started, so the merge should be clean.
The guard commit (f972196) is already on `main` as bd63191; git will see the same change twice and merge
it without a conflict. If there is a conflict, stop and tell the user. Do not push to `main`.

What is new on `main` that these runs need:

| Commit | What |
|---|---|
| f1e3e3f | **The cause of the NaN at step 32,100 and its fix.** SIGReg scaled each random direction to length 1. With a target that is 1 wide, a direction is one random number, and a float32 normal draw is exactly 0 about once in 11 million. 0 / 0 gave a NaN direction and a NaN loss. Such a direction is now replaced. The guard stays as a safety net and should not fire for this reason any more. |
| 3bb3d49 | `--sig-group window` and the recipe `enc_ln3` |
| this commit | `--class-balance` and the recipes `enc_ln2k`, `enc_ln3k` |

After the merge, check that the tests pass (CPU, about 2 minutes):

```bash
CUDA_VISIBLE_DEVICES= python -m pytest experiments/tests/test_tied.py experiments/tests/test_recipe.py -q
```

Expected: all pass (38 in `test_tied.py`).

## Start the runs

Use the same settings that worked for `enc_ln2` and `enc_ln2x` on Quest: account `p32593`, partition
`gengpu`, `--gres=gpu:h100:1`, the data under `PC_MATCHES=/projects/b1094/StarEmbed/data/PC_matches`, one
job per run with no chain of follow-up jobs.

```bash
sbatch --job-name=enc_ln2k --time=48:00:00 --export=ALL,BUDGET=160000 experiments/jobs/train.sh enc_ln2k
sbatch --job-name=enc_ln3k --time=48:00:00 --export=ALL,BUDGET=160000 experiments/jobs/train.sh enc_ln3k
```

Each run has 53,600 steps with 160 stars per step. `enc_ln2` took about 0.37 s per step and about 45 GB
of GPU memory on an H100, so about 6 hours. The new SIGReg and the balance add almost nothing to that.

## What to check in the first minutes

Read the job's `.out` file.

1. Both runs print, before the first step:
   `class balance cap 20: share of the stars -> share of the draws: ECL 73.8% -> 27.2%, RR 19.4% -> 27.2%, ...`
   and then `weighted draws (...)`. The numbers will differ a little from the table above, because stars
   too short for a window are left out. If the line is missing, the flag did not arrive: stop the run.
2. `args.json` in the run folder has `"class_balance": 20.0`. For `enc_ln3k` it also has
   `"sig_group": "window"`; for `enc_ln2k` it has `"sig_group": "batch"`.
3. The loss is finite and the step time is near 0.37 s.

## What to watch in the log

These are in `log.jsonl` and in wandb (group `period_recipe`).

| Number | `enc_ln2` at the end | What it means |
|---|---|---|
| `lejepa_pred_r2` | 0.80 | How well the hidden points' targets are predicted. Must go well above 0. |
| `lejepa_tied_within` | 0.95 | Share of the target's variation inside a window. Near 0 = one code per star, the shortcut. |
| `lejepa_period_hit10_global` | 0.69 | Share of dense views with the period peak within 10 % |
| `lejepa_sig` | 0.13 | The SIGReg value. **In `enc_ln3k` it will be higher**: one function of the brightness cannot make every star's brightness bell-shaped. That is expected. |
| `grad_norm` | about 2.6 to 2.9 | No spikes |
| skipped steps | 6 (before the fix) | Should now be 0. If the guard skips a step, keep the line of the `.out` file that names the step. |

The validation numbers of these two runs are **not** like for like with `enc_ln2` in one way: with the
balance, the training loss is an average over other stars. Compare the validation and test numbers, not
the training loss.

Stop a run and tell the user if `lejepa_tied_within` falls below 0.5, if `lejepa_pred_r2` stays below 0
after 5,000 steps, or if the guard skips more than a handful of steps.

## When a run is done

1. `train.sh` runs the evaluation at the end. Check that the run folder has `mae.pt`, `args.json`,
   `log.jsonl`, `ladder.json`, `latents.json`, `latents_test.json` and `test_card.json`. If the test card
   is missing: `sbatch experiments/jobs/test_card.sh enc_ln2k` (and the same for `enc_ln3k`).
2. Upload each run folder to the private Hugging Face repo `hibb/romae-lc-runs`, under the run's name, the
   same way as `enc_ln2` and `enc_ln2x`. **Add the job's `.out` file this time** (as `slurm.out`): it holds
   the class-balance line and any skipped steps.
3. Tell the user the runs are up. The period benchmark (whole light curves, by class) is run on Delta, on
   the same test stars and points as every other run. Do not run it on Quest.

## How the runs are judged

The numbers that decide are the first-candidate period hit rates by class on whole light curves
(`period.breakdown`), on validation stars for the decision and on test stars once at the end.

- A win: the rare classes together (ROT, LPV, DSCT, CEP) gain 0.10 or more on the exact period.
- The price that is allowed: ECL, RR and the overall number lose at most 0.01.

Numbers to beat, `enc_ln2`, whole light curves, ZTF test stars, first candidate within 1 %
(exact / with half and double):

| Class | Stars | `enc_ln2` | Best classical tool |
|---|---|---|---|
| ECL | 4,023 | 0.85 / 0.88 | 0.67 / 0.90 (LS + doubling) |
| RR | 1,034 | 0.85 / 0.89 | 0.90 / 0.90 (PDM) |
| ROT | 243 | 0.50 / 0.56 | 0.34 / 0.61 |
| LPV | 63 | 0.05 / 0.11 | 0.44 / 0.49 (PDM) |
| DSCT | 26 | 0.46 / 0.62 | 0.77 / 0.81 (PDM) |
| CEP | 19 | 0.63 / 0.74 | 0.84 / 0.95 (PDM) |
| All | 5,430 | 0.822 | 0.673 |

The rare classes have few test stars, so a change of 0.1 on DSCT or CEP is two or three stars. Report the
counts with the rates.

## Rules that hold on both machines

- The catalogue period never enters the encoder at inference. It is used in training (the spectral
  layer's loss) and in evaluation only.
- No EMA, no reconstruction head, no learned survey ID.
- Nothing is deleted without listing it and getting the user's approval.
- Do not push to `main`. Commit on your branch and tell the user.
- Commit messages are plain English, short sentences.
