"""Example 3: load a trained encoder, encode a few light curves, read its own period estimate.

What it shows
    How to use a checkpoint in your own code:
    1. load it (``load_encoder``): the frozen encoder plus what the checkpoint knows about its tokens;
    2. cut stars into windows and turn the windows into tokens, the same way training did;
    3. get one feature vector per window, and one latent per observation;
    4. read the period that the spectral layer inside the encoder found, next to the true period.

How to run it (from the repo root)
    python examples/03_use_trained_encoder.py                      # the toy run of example 1
    python examples/03_use_trained_encoder.py --ckpt experiments/runs/enc_o3_ph/mae.pt --n 20

How long it takes
    A few seconds on a CPU for the toy checkpoint. A real checkpoint first loads the ZTFxPC
    validation split, which takes a few minutes.

What it prints
    The feature shapes, then one row per star: class, windows, true period, estimated period.
    It writes nothing.

The stars come from the data the checkpoint was trained on (its validation split). ``--data``
picks another data root, or ``sim`` for simulated stars. The true period is only printed next to
the estimate. The encoder never sees it.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.checkpoint import load_encoder  # noqa: E402
from experiments.data import data_args_from, load_data  # noqa: E402
from experiments.eval.common_eval import eval_device, spectral_layers, window_dataset, window_loader  # noqa: E402
from src.model import spectral_frequency  # noqa: E402

TOY = Path(__file__).resolve().parent / "out" / "toy" / "mae.pt"


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(TOY), help="a mae.pt (default: the toy run of example 1)")
    p.add_argument("--data", default=None, help="data root, or 'sim' (default: the checkpoint's own data)")
    p.add_argument("--n", type=int, default=8, help="stars to encode")
    a = p.parse_args(argv)
    if not Path(a.ckpt).exists():
        sys.exit(f"no checkpoint {a.ckpt}. Run examples/01_toy_train_and_test.py first, or give --ckpt.")

    # ---- 1. Load. enc is frozen and in eval mode. meta holds the window length (meta.cfg), how
    # observations become tokens (meta.spec) and the training flags (meta.args).
    dev = eval_device()
    enc, meta = load_encoder(a.ckpt, dev)
    print(f"checkpoint {a.ckpt}: step {meta.step}, feature width {enc.dim}, window {meta.cfg.window:g} days, device {dev}")

    # ---- 2. Data. The stars are loaded and scaled with the checkpoint's own data flags.
    dargs = data_args_from(meta.args)
    if a.data:
        dargs.data = a.data
    stars = load_data(dargs, splits=("validation",))["validation"][: a.n]
    # Every star is cut into windows of meta.cfg.window days that do not overlap (stride 1.0).
    windows = window_dataset("validation", stars, meta.cfg, 1.0)
    loader = window_loader(windows, meta.spec, batch_size=64)

    # ---- 3. Encode. One batch is a padded set of windows as tokens (values, positions, pad_mask).
    feats, freqs, star_of = [], [], []
    layer = None
    for batch in loader:
        tok = batch["tokens"].to(dev)
        z = enc.encode([tok])[:, 0]  # [windows, width]: one feature vector per window
        # The spectral layer ran inside that call. Its peak is the encoder's own frequency, in cycles per day.
        layer = spectral_layers(enc, ran=True)
        f = spectral_frequency(layer[0], None, "local") if layer else torch.full((len(z),), float("nan"))
        feats.append(z.cpu())
        freqs.append(f.float().cpu())
        star_of.append(batch["obj"])
    feats, freqs, star_of = torch.cat(feats), torch.cat(freqs).numpy(), torch.cat(star_of).numpy()

    # One latent per observation, for the last batch: [windows, tokens (+ 1 summary token), width].
    tokens, _ = enc.model.encode(tok.values, tok.positions, tok.pad_mask)
    print(f"window features: {tuple(feats.shape)}  (windows, width)")
    print(f"token latents of one batch: {tuple(tokens.shape)}  (windows, tokens, width)")
    # A simple feature per star: the mean over its windows.
    per_star = torch.stack([feats[star_of == i].mean(0) for i in range(len(stars))])
    print(f"star features: {tuple(per_star.shape)}  (stars, width)")
    if not layer:
        print("this checkpoint has no spectral layer, so there is no period estimate")
        return per_star

    # ---- 4. The period estimate of a star: the median over its windows of 1 / frequency.
    print(f"\n{'star':>4}  {'class':<12}{'windows':>7}  {'true P (d)':>10}  {'est. P (d)':>10}  {'off by':>8}")
    for i, r in enumerate(stars):
        est = float(np.median(1.0 / freqs[star_of == i]))
        true = float(r.period) if r.period is not None else float("nan")
        cls = str(r.meta.get("class_str", r.label))
        print(f"{i:>4}  {cls:<12}{int((star_of == i).sum()):>7}  {true:>10.4f}  {est:>10.4f}  {abs(est / true - 1):>8.1%}")
    print("\nA toy checkpoint finds few periods. Half or double the true period is a common miss (an alias).")
    return per_star


if __name__ == "__main__":
    main()
