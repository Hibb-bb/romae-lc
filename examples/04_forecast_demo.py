"""Example 4: hide the end of a window and plot the model's forecast against the hidden points.

What it shows
    The forecast plots of ``experiments/eval/card_demo.py``, on a checkpoint of your choice.
    For one validation star per class, the last ``--hide`` days of a window are hidden. The predictor
    fills them in. The figure shows the seen points, the hidden points (the truth), the model's
    curve, and a Fourier fit as a simple baseline. Nothing is scored.
    This file adds no plotting code. It only picks flags and calls the demo.

How to run it (from the repo root)
    python examples/04_forecast_demo.py                            # the toy run of example 1

A toy model's forecast is NOT meaningful. The toy model is tiny and trained for seconds, so its
curve is close to a flat line. The toy run only checks that the code path works.
For a real picture, point it at a real checkpoint:

    python examples/04_forecast_demo.py --ckpt experiments/runs/enc_o3_ph/mae.pt
    sbatch experiments/jobs/demo.sh enc_o3_ph                      # the same as a Slurm job

The checkpoint needs a reconstruction head (``jepa_recon_weight`` above 0), as ``enc_j1`` and the
runs that start from it have. ``enc_le1`` has none, so the demo cannot draw it.

How long it takes
    About 10 seconds on a CPU for the toy checkpoint. A real checkpoint loads the ZTFxPC validation
    split first (a few minutes) and is best run on a GPU node.

What it writes
    examples/out/forecast_demo.png and .pdf (``--out`` without the ending picks another place).

Toy checkpoints and real checkpoints need different star filters. The demo's own defaults are for
real ZTF windows: ZTF class names, and at least 80 seen points. A checkpoint trained on ``--data sim``
gets the simulator's class names and lower limits here. For any other checkpoint this example passes
nothing extra, so the demo's defaults apply. More flags after the known ones go to the demo as they
are (see ``python -m experiments.eval.card_demo --help``).
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.eval import card_demo  # noqa: E402
from experiments.utils import resolve_old_path  # noqa: E402
from src import CLASSES as SIM_CLASSES  # noqa: E402  (the class names of the simulator)

HERE = Path(__file__).resolve().parent

#: What the demo needs to find stars in toy windows (200 days, about 120 points).
TOY_FLAGS = ["--data", "sim", "--classes", ",".join(SIM_CLASSES), "--min-seen", "40", "--min-hidden", "16", "--grid", "200"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(HERE / "out" / "toy" / "mae.pt"), help="a mae.pt (default: the toy run of example 1)")
    p.add_argument("--out", default=str(HERE / "out" / "forecast_demo"), help="the figure path, without .png")
    p.add_argument("--hide", type=float, default=30.0, help="days hidden at the end of the window")
    a, extra = p.parse_known_args(argv)
    if not Path(resolve_old_path(a.ckpt)).exists():
        sys.exit(f"no checkpoint {a.ckpt}. Run examples/01_toy_train_and_test.py first, or give --ckpt.")

    # The checkpoint stores its training flags. They say whether it is a toy run on simulated stars.
    train_args = torch.load(resolve_old_path(a.ckpt), map_location="cpu", weights_only=False)["args"]
    toy = train_args.get("data") == "sim"
    if not train_args.get("jepa_recon_weight"):
        sys.exit("this checkpoint has no reconstruction head, so the demo cannot draw its forecast")

    flags = ["--ckpt", a.ckpt, "--out", a.out, "--hide", str(a.hide)] + (TOY_FLAGS if toy else []) + extra
    print("[example] python -m experiments.eval.card_demo " + " ".join(flags), flush=True)
    card_demo.main(flags)

    png = Path(a.out + ".png")
    print(f"[example] figure: {png} ({png.stat().st_size / 1000:.0f} kB)")
    if toy:
        print("[example] this is a toy model: the forecast in the figure is not meaningful")
    return png


if __name__ == "__main__":
    main()
