"""Example 1: train a tiny model on simulated stars, then run the test card on it.

What it shows
    The whole path of a run in three calls: train from a recipe, run the test card, print the table.
    These are the same three programs a real run uses. Only the recipe is small.

How to run it (from the repo root)
    python examples/01_toy_train_and_test.py
    python examples/01_toy_train_and_test.py --steps 20 --cards period     # even smaller

How long it takes
    2 to 3 minutes on a CPU with 4 threads (about half of it training, half the test card).
    No GPU and no data files are needed.

What it writes
    examples/out/toy/                      the run folder: args.json, log.jsonl, last.pt, mae.pt, DONE,
                                           and the latent caches latents.pt and latents_test.pt
    examples/out/results/test_card/toy.json   the result of the four cards
    It ends by printing one table row for the run "toy".

The numbers mean nothing. The model is tiny and trains for 200 steps on 180 simulated stars.
A run that is already finished is not trained again. Delete examples/out/ to start again.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Keep the CPU threads low. On a shared machine, many threads make a small model much slower.
os.environ.setdefault("OMP_NUM_THREADS", "4")

# The repo root goes first on the import path, so that "experiments" and "src" are this checkout's.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import train  # noqa: E402
from experiments.eval import summary, test_card  # noqa: E402
from experiments.eval.test_card import CARDS  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", default=str(HERE / "toy.toml"), help="the recipe file")
    p.add_argument("--out", default=str(HERE / "out"), help="output folder")
    p.add_argument("--steps", type=int, default=None, help="training steps (default: the recipe's 200)")
    p.add_argument("--n-sim", type=int, default=None, help="simulated stars (default: the recipe's 300)")
    p.add_argument("--cards", nargs="+", default=list(CARDS), choices=CARDS, help="which test cards to run")
    a = p.parse_args(argv)
    run, results = Path(a.out) / "toy", Path(a.out) / "results"
    t0 = time.time()

    # ---- 1. Train.
    # The recipe holds what the model learns from: data, model size, loss, masks, steps.
    # The run settings are given here: where to write, how often to validate, which device.
    # A flag on the command line beats the recipe, so --steps and --n-sim work as overrides.
    flags = ["--recipe", a.recipe, "--out", str(run), "--device", "cpu", "--workers", "0", "--eval-every", "30", "--ckpt-every", "30"]
    if a.steps is not None:
        flags += ["--steps", str(a.steps), "--eval-every", str(max(1, a.steps // 2)), "--ckpt-every", str(max(1, a.steps // 2))]
    if a.n_sim is not None:
        flags += ["--n-sim", str(a.n_sim)]
    if (run / "DONE").exists():
        print(f"[example] {run} is already trained, not training again")
    else:
        train.main(flags)
    t1 = time.time()

    # ---- 2. The test card.
    # It encodes every window once (latents.pt, latents_test.pt), then runs the four cards:
    # class, period, phase and forecast. Every card adds its result to one JSON file.
    # --data sim: three of the cards read the data from this flag and not from the checkpoint.
    # --epochs 2 and --min-context 4 are toy sizes. A real run uses the defaults (40 and 16).
    test_card.main(["--ckpt", str(run / "mae.pt"), "--data", "sim", "--results", str(results),
                    "--epochs", "2", "--min-context", "4", "--workers", "0", "--cards", *a.cards])  # fmt: skip
    t2 = time.time()

    # ---- 3. The summary table: one row per run, from the JSON files.
    print()
    rows = summary.main(["--dir", str(results / "test_card")])
    print(f"\n[example] training {t1 - t0:.0f} s, test card {t2 - t1:.0f} s. The run is in {run}")
    return rows


if __name__ == "__main__":
    main()
