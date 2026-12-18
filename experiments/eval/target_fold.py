"""Does the learned target of a point still tell its brightness?

The target of a hidden point (tied target) is a learned function of the point's scaled brightness alone, ``jepa_proj``
numbers wide. Nothing in the loss makes that function one-to-one. When it folds (rises, then comes back), two
brightnesses share one target and no decoder can tell them apart: the forecast is capped.

Per checkpoint, on the points of the validation stars of its data (scaled as in training):

- ``turns``: for each target number, the brightness values where it changes direction;
- ``wrong at noise s``: the target of every point gets Gaussian noise of size ``s`` (the targets have spread 1; a good
  prediction misses by about 0.3 to 0.7), and is decoded to the brightness of the nearest point of the target curve.
  The share of points decoded more than ``--tol`` away (in magnitudes for the asinh and center scalings, else in the
  model's unit). A one-to-one target: near 0 at small noise. A fold: stays high however small the noise;
- ``miss``: the mean absolute error of that decoding over that of one constant (the median).

    python -m experiments.eval.target_fold --ckpts experiments/runs/enc_ln4pat/mae.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.checkpoint import load_mae
from experiments.data import data_args_from, load_data, norm_kwargs
from experiments.eval.common_eval import run_name, write_json


def turning_points(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The ``x`` where ``t(x)`` changes direction (``x`` increasing)."""
    d = np.diff(t)
    nz = np.abs(d) > 1e-9
    s, xs = np.sign(d[nz]), x[1:][nz]
    return xs[1:][s[1:] != s[:-1]]


def decode_share(grid_x: np.ndarray, grid_t: np.ndarray, y: np.ndarray, t_y: np.ndarray, noise: float, tol, to_unit, rng) -> dict:
    """Noise of size ``noise`` on the targets ``t_y [n, d]`` of the points ``y``, decoded to the ``grid_x`` of the
    nearest ``grid_t [m, d]``. ``to_unit`` maps a brightness to the unit of ``tol``."""
    _, j = cKDTree(grid_t).query(t_y + noise * rng.standard_normal(t_y.shape))
    err = np.abs(to_unit(grid_x[j]) - to_unit(y))
    base = np.abs(to_unit(y) - np.median(to_unit(y))).mean()
    return dict(wrong=float(np.mean(err > tol)), miss=float(err.mean() / max(base, 1e-12)))


def fold_numbers(model, y: np.ndarray, n_channels: int, nk: dict, noises=(0.02, 0.1, 0.3), tol=None, rng=None) -> dict:
    """The fold check of ``model`` on the scaled brightness values ``y`` (``nk``: the scaling, as ``norm_kwargs``
    gives it). Uses its own random numbers and no gradient, so it can run inside training."""
    rng = rng if rng is not None else np.random.default_rng(0)
    y = np.asarray(y, dtype=np.float32)
    soft = nk.get("soft", 0.05)
    to_unit = {"asinh": lambda v: soft * np.sinh(v), "center": lambda v: soft * v}.get(nk.get("scale"), lambda v: v)
    unit = "mag" if nk.get("scale") in ("asinh", "center") else "the star's own spread"
    tol = tol if tol is not None else (0.05 if unit == "mag" else 0.5)
    dev = next(model.parameters()).device

    def target(v):
        x = torch.zeros(len(v), n_channels, device=dev)
        x[:, 0] = torch.as_tensor(v, device=dev)
        with torch.no_grad():
            return model.tied_target(x).float().cpu().numpy()

    grid = np.linspace(np.percentile(y, 0.05), np.percentile(y, 99.95), 20001).astype(np.float32)
    gt, ty = target(grid), target(y)
    out = dict(proj=int(gt.shape[1]), scaling=nk or {"scale": "standard"}, unit=unit, tol=tol, n_points=int(len(y)),
               turns=[turning_points(grid, gt[:, k]).round(3).tolist() for k in range(gt.shape[1])])
    out["turns_in_unit"] = [[round(float(to_unit(np.float64(q))), 3) for q in tk] for tk in out["turns"]]
    for s in noises:
        out[f"noise {s:g}"] = decode_share(grid, gt, y, ty, s, tol, to_unit, rng)
    return out


def run(ckpt, data=None, split="validation", max_points=400000, noises=(0.02, 0.1, 0.3), tol=None, seed=0):
    rng = np.random.default_rng(seed)
    model, meta = load_mae(ckpt, "cpu")
    if not getattr(model, "target_tied", False):
        raise SystemExit(f"{ckpt}: no tied target")
    ns = data_args_from(meta.args, argparse.Namespace(data=data, max_rows=None, surveys=None))
    y = np.concatenate([r.y for r in load_data(ns, splits=(split,))[split]]).astype(np.float32)
    y = y[rng.permutation(len(y))[:max_points]]
    out = fold_numbers(model, y, meta.spec.n_channels, norm_kwargs(ns), noises, tol, rng)
    unit, tol = out["unit"], out["tol"]
    print(f"[{run_name(ckpt)}] target {out['proj']} wide, scaling {out['scaling']}; turns ({unit}): {out['turns_in_unit']}\n   "
          + " | ".join(f"noise {s:g}: wrong by more than {tol:g} {out[f'noise {s:g}']['wrong']:.1%}, miss {out[f'noise {s:g}']['miss']:.3f}" for s in noises), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default=None, help="default: the checkpoint's data")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--max-points", type=int, default=400000)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.02, 0.1, 0.3])
    ap.add_argument("--tol", type=float, default=None, help="a decoding counts as wrong beyond this (default 0.05 mag; 0.5 for the standard scaling)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = {run_name(c): run(c, a.data, a.split, a.max_points, tuple(a.noise), a.tol) for c in a.ckpts}
    if a.out:
        write_json(a.out, res)
    return res


if __name__ == "__main__":
    main()
