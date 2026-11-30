"""Energy test: does the world model predict hidden points better at the true period?

The predictor of a JEPA checkpoint with the phase rope takes a frequency: the phase ``f * t`` of every
point is one of its position axes. In training ``f`` is the encoder's own frequency. Here we GIVE it a
frequency and measure how well the hidden points of a window are predicted. This is the "energy" of a
candidate period:

    explained(f) = 1 - mean squared error of the hidden points / variance of the hidden points

1 = the hidden brightness is predicted exactly, 0 = no better than their mean. For a checkpoint with a
reconstruction head the prediction is the brightness itself; for one without (tied target) it is the
target of the loss.

Rows: the windows of a points file (:mod:`experiments.eval.period_windows`), one N label (default "all").
Each window is run with ``--repeats`` random masks that hide ``--hide`` of its points; every condition gets
the same masks. Conditions (the frequency given to the predictor):

  own      the encoder's own frequency (what the model does by itself)
  true     1 / catalogue period
  half     the period P / 2          double   the period 2 P
  random   a random period (log-uniform over the range of the spectral layer)

and the same five on a SHUFFLED copy of the window: the values (brightness and error together) are permuted
among the points, the times and bands stay. A shuffled window has no period, so its scores show what the
model gives on noise with the real sampling. The catalogue period is used here for evaluation only.

It prints: the median score per condition; how often the true period scores higher than half, double and
random; and how well "own" tells real from shuffled windows (AUC, and the share of real windows above the
level that 1 % of the shuffled ones reach).

    python -m experiments.eval.period_energy --ckpts experiments/runs/enc_o3_ph/mae.pt
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.checkpoint import load_encoder
from experiments.eval.common_eval import run_name, write_json
from experiments.eval.period_windows import OUT_DIR, frame_of, read_parquet
from experiments.utils import add_device_arg, get_device
from src.model import gen_mask

CONDITIONS = ("own", "true", "half", "double", "random")


def explained(model, values, positions, pad, mask, freq) -> torch.Tensor:
    """``[B]``: the share of the variance of the hidden points that the prediction explains."""
    out = model(values, positions, pad, mask=mask, freq=freq)
    b = values.shape[0]
    hid_pad = pad[mask].reshape(b, -1)
    if getattr(model, "recon_head", None) is not None:
        pred, target = model.last_recon.float(), values[..., :1][mask].reshape(b, -1, 1).float()
    else:
        pred, target = out.pred.float(), out.target.float()
    real = (~hid_pad).float()[..., None]
    n = real.sum((1, 2)).clamp(min=1)
    mean = (target * real).sum(1, keepdim=True) / n[:, None, None]
    var = (((target - mean) ** 2) * real).sum((1, 2))
    err = (((pred - target) ** 2) * real).sum((1, 2))
    return 1.0 - err / var.clamp(min=1e-12)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """The chance that a value of ``pos`` is above a value of ``neg`` (ties count half)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="stable")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv[np.isin(allv, allv[np.r_[False, np.diff(np.sort(allv)) == 0]])]) if len(allv) < 200000 else []:
        ranks[allv == v] = ranks[allv == v].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def run(ckpt, rows, hide: float, repeats: int, batch_size: int, seed: int, dev) -> dict:
    enc, meta = load_encoder(ckpt, dev)
    model, spec = enc.model, meta.spec
    if not getattr(model, "phase_rope", 0):
        raise ValueError(f"{ckpt}: the predictor has no phase rope, so it takes no frequency")
    model.eval()
    layer = model.context.spectral
    lo, hi = math.log(layer.p_min), math.log(layer.p_max)
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = {(kind, c): np.zeros(len(rows)) for kind in ("real", "shuffled") for c in CONDITIONS}
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n_points"])
    for b0 in range(0, len(order), batch_size):
        ids = order[b0 : b0 + batch_size]
        tok = spec.tokens([frame_of(rows[i]) for i in ids])
        values, positions, pad = tok.values, tok.positions, tok.pad_mask
        shuffled = values.clone()
        for j in range(len(ids)):  # permute the value rows among the real points of the window
            real = (~pad[j]).nonzero()[:, 0]
            shuffled[j, real] = values[j, real[torch.randperm(len(real), generator=g)]]
        p_true = torch.tensor([rows[i]["period_true"] for i in ids], dtype=torch.float64)
        freqs = dict(own=None, true=1 / p_true, half=2 / p_true, double=0.5 / p_true)
        for _ in range(repeats):
            mask = gen_mask(hide, pad, generator=g)
            freqs["random"] = 1 / torch.exp(lo + (hi - lo) * torch.rand(len(ids), generator=g, dtype=torch.float64))
            for kind, v in (("real", values), ("shuffled", shuffled)):
                for c in CONDITIONS:
                    f = freqs[c]
                    e = explained(model, v.to(dev), positions.to(dev), pad.to(dev), mask.to(dev), None if f is None else f.float().to(dev))
                    scores[(kind, c)][ids] += e.double().cpu().numpy() / repeats
    return scores


def report(rows, scores, name: str) -> dict:
    cls = np.array([r["superclass_str"] for r in rows])
    res = {"n": len(rows), "median": {}, "true_beats": {}, "by_class": {}}
    print(f"\n{name}: {len(rows)} windows. Median share of the hidden brightness that is explained")
    print(f"  {'':9s}" + "".join(f"{c:>9s}" for c in CONDITIONS))
    for kind in ("real", "shuffled"):
        med = {c: float(np.median(scores[(kind, c)])) for c in CONDITIONS}
        res["median"][kind] = med
        print(f"  {kind:9s}" + "".join(f"{med[c]:9.3f}" for c in CONDITIONS))
    t = scores[("real", "true")]
    print("  how often the true period scores higher than (real windows; 0.5 = the predictor ignores the frequency):")
    for c in ("half", "double", "random", "own"):
        res["true_beats"][c] = float((t > scores[("real", c)]).mean())
        print(f"    {c:7s} {res['true_beats'][c]:.3f}   median gain {float(np.median(t - scores[('real', c)])):+.3f}")
    pos, neg = scores[("real", "own")], scores[("shuffled", "own")]
    level = float(np.quantile(neg, 0.99))
    res["detect"] = dict(auc=auc(pos, neg), level_1pct=level, real_above=float((pos > level).mean()))
    print(f"  real against shuffled with the model's own frequency: AUC {res['detect']['auc']:.3f}; "
          f"1 % of the shuffled windows score above {level:.3f}, and {res['detect']['real_above']:.3f} of the real ones do")
    print("  by class (median explained with own / true; true beats half, double, random; real above the 1 % level)")
    for c in sorted(set(cls), key=lambda c: -(cls == c).sum())[:6]:
        k = cls == c
        row = dict(n=int(k.sum()), own=float(np.median(pos[k])), true=float(np.median(t[k])),
                   **{f"beats_{x}": float((t[k] > scores[("real", x)][k]).mean()) for x in ("half", "double", "random")},
                   real_above=float((pos[k] > level).mean()))  # fmt: skip
        res["by_class"][c] = row
        print(f"    {c:6s} n {row['n']:5d}  {row['own']:.3f} / {row['true']:.3f}   {row['beats_half']:.2f} {row['beats_double']:.2f} {row['beats_random']:.2f}   {row['real_above']:.3f}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--points", default=f"{OUT_DIR}/points_test_ZTF.parquet")
    p.add_argument("--n-obs", default="all", help="the N label of the rows to use")
    p.add_argument("--max-stars", type=int, default=None)
    p.add_argument("--hide", type=float, default=0.3, help="share of a window's points that is hidden")
    p.add_argument("--repeats", type=int, default=4, help="random masks per window")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/results/period_energy.json")
    add_device_arg(p)
    a = p.parse_args(argv)
    dev = get_device(a)
    rows = [r for r in read_parquet(a.points)[0] if r["n_obs"] == a.n_obs and r["n_points"] >= 16]
    rows = rows[: a.max_stars] if a.max_stars else rows
    results = {}
    for ck in a.ckpts:
        scores = run(ck, rows, a.hide, a.repeats, a.batch_size, a.seed, dev)
        results[run_name(ck)] = dict(report(rows, scores, run_name(ck)), hide=a.hide, repeats=a.repeats, n_obs=a.n_obs, points=a.points)
        np.savez(Path(a.out).with_name(f"period_energy_{run_name(ck)}_{a.n_obs}.npz"), gaia_id=np.array([r["gaia_id"] for r in rows]),
                 **{f"{k}_{c}": v for (k, c), v in scores.items()})  # fmt: skip
    write_json(a.out, results)


if __name__ == "__main__":
    main()
