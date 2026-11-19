# Examples

Four small scripts, in the order to read them. Run them from the repo root.
They only call code from `src/` and `experiments/`. Outputs go to `examples/out/` (not in git).

```bash
python examples/01_toy_train_and_test.py
bash   examples/02_train_real_run.sh
python examples/03_use_trained_encoder.py
python examples/04_forecast_demo.py
```

Every file starts with a note: what it shows, how to run it, how long it takes, what it writes.
`--help` prints that note.

## 1. `01_toy_train_and_test.py`: train a tiny model and test it

Run this first. It trains a very small model on simulated stars from the recipe `toy.toml`, runs
the test card on it, and prints the summary table. These are the same three programs a real run
uses: `experiments.train`, `experiments.eval.test_card` and `experiments.eval.summary`. It takes
2 to 3 minutes on a CPU with 4 threads and needs no data files. The run lands in
`examples/out/toy/` and the card in `examples/out/results/test_card/toy.json`. The numbers mean
nothing: the model has 0.2 million weights and trains for 200 steps. `--steps`, `--n-sim` and
`--cards` make it smaller still.

## 2. `02_train_real_run.sh`: a real run on the cluster

A walk-through for a real run on ZTFxPC with Slurm, with the recipe `enc_o3_ph`. Without an
argument it prints its steps and runs nothing. The steps are `check` (is everything there),
`train` (submit `experiments/jobs/train.sh`, which trains and then runs the test card), `status`
(queue, log, run folder), `card` (submit `experiments/jobs/test_card.sh` again) and `table`
(`experiments.eval.summary`). The comments in the file say what the job chain does (`BUDGET`,
`MAX_LINKS`), and where the logs, the run folder and the card land. The account and the partition
are the ones in the job scripts. `RUN=<recipe name>` picks another recipe.

## 3. `03_use_trained_encoder.py`: use a checkpoint in your own code

It loads a checkpoint, cuts a few stars into windows, and encodes them. It prints the shape of the
window features, of the token latents and of the star features. Then it prints one row per star
with the true period next to the period that the encoder's spectral layer found. The default
checkpoint is the toy one of example 1, which takes a few seconds. `--ckpt` takes any `mae.pt`.
The stars come from the checkpoint's own data unless you give `--data`.

## 4. `04_forecast_demo.py`: plot a forecast

It hides the last 30 days of a window and plots what the model fills in, next to the hidden
points and a Fourier fit. One star per class. It calls `experiments/eval/card_demo.py` and adds no
plotting code. The figure goes to `examples/out/forecast_demo.png`. On the toy checkpoint it takes
about 10 seconds, and **the forecast is not meaningful**: the toy model draws a flat line. The toy
run only shows that the code works. For a real picture give a real checkpoint, for example
`--ckpt experiments/runs/enc_o3_ph/mae.pt`. The checkpoint needs a reconstruction head, so
`enc_le1` does not work here. For a checkpoint trained on simulated stars the example sets the
simulator's class names and lower limits on the number of points (`--min-seen`, `--min-hidden`).
For any other checkpoint the demo's own defaults apply.

## The toy recipe

`toy.toml` is the `enc_j1` recipe with the phase rope of `enc_o3_ph`, made small: 32 wide, 2 blocks,
windows of 200 days, 300 simulated stars, 200 steps. It also uses a coarse period grid for the
spectral layer. The grid of the real runs has about 20,000 bins and is slow on a CPU.
