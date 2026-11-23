"""Diagnostic: do the token latents of a window differ from each other, and do they hold the brightness?

SIGReg in the token-level LeJEPA runs is computed on all tokens of a batch pooled together. That tests the
spread ACROSS stars. It does not test the spread across the tokens of one star: a model that gives every
token of a window the same vector (one code per star) passes it, and its prediction loss is zero.
This script measures how close each checkpoint is to that state.

For every checkpoint, on the same validation stars, for the encoder token output ``h`` and for its
projection ``z = proj(h)`` (the space of the loss):

  within share   the share of the token variance that is inside a window
                 (1 - variance of the window means / total variance). 0 = one code per window.
  R2 zmag        ridge read-out of the token's own magnitude, standardised inside its window.
                 Fit on 70 % of the stars, scored on the others.
  std            mean per-dimension standard deviation (SIGReg wants 1 for z).

For a model with the tied target (``--target-tied``) the same three numbers are also given for the target
network ``t = tied(values)``, the target of the loss. SIGReg wants a std of 1 for ``t`` there, not for ``z``.

``--keep 0.15`` also encodes thinned windows (a random 15 % of the points, as in the training views).

    python -m experiments.eval.token_spread --ckpts experiments/runs/enc_le1/mae.pt --out experiments/results/token_spread.json
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.checkpoint import load_encoder
from experiments.eval.card_phase import pick_stars, pick_windows
from experiments.eval.common_eval import eval_device, window_dataset, write_json
from experiments.windows import make_collate


@torch.no_grad()
def embed(model, ds, spec, min_tokens, n_stars, wins_per_star, keep, seed, dev):
    """Per real (kept) token: h, z (or None), the tied target t (or None), the standardised magnitude, the star
    and the window."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(Subset(ds, pick_windows(ds, n_stars, wins_per_star, rng)), 128, shuffle=False, num_workers=0, collate_fn=make_collate(spec))
    proj = getattr(model, "proj", None)
    tied = getattr(model, "tied", None)  # the target network of a tied-target model
    H, Z, T, M, STAR, WIN = [], [], [], [], [], []
    n_win = 0
    for b in loader:
        tok = b["tokens"]
        pad_in = tok.pad_mask.clone()
        if keep < 1.0:
            pad_in |= torch.rand(pad_in.shape, generator=g) > keep
        x, pad = model.encode(tok.values.to(dev), tok.positions.to(dev), pad_in.to(dev))
        x = x.float()[:, 1:]
        real = ~pad[:, 1:] & (b["n_tokens"].to(dev) >= min_tokens)[:, None]
        real &= real.sum(1, keepdim=True) >= 8  # a window needs a few tokens for its own mean and std
        mag = tok.values[..., 0].to(dev).float()
        rf = real.float()
        n = rf.sum(1, keepdim=True).clamp(min=1)
        mean = (mag * rf).sum(1, keepdim=True) / n
        std = (((mag - mean) ** 2 * rf).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-6)
        widx = (torch.arange(x.shape[0], device=dev) + n_win)[:, None].expand_as(mag)
        n_win += x.shape[0]
        H.append(x[real].cpu())
        if proj is not None:
            Z.append(proj(x).float()[real].cpu())
        if tied is not None:
            T.append(model.tied_target(tok.values.to(dev))[real].cpu())
        M.append(((mag - mean) / std)[real].cpu())
        STAR.append(torch.as_tensor(b["obj"].numpy(), device=dev)[:, None].expand_as(mag)[real].cpu())
        WIN.append(widx[real].cpu())
    cat = lambda v: torch.cat(v).numpy()
    return cat(H), (cat(Z) if Z else None), (cat(T) if T else None), cat(M), cat(STAR), cat(WIN)


def within_share(x, win):
    """Share of the total variance (summed over dimensions) that is inside a window."""
    x = x.astype(np.float64)
    _, inv, cnt = np.unique(win, return_inverse=True, return_counts=True)
    means = np.zeros((len(cnt), x.shape[1]))
    np.add.at(means, inv, x)
    means /= cnt[:, None]
    return float(((x - means[inv]) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())


def r2_mag(x, m, star, train):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    tr = train[star]
    sc = StandardScaler().fit(x[tr])
    p = RidgeCV(alphas=np.logspace(-2, 4, 7)).fit(sc.transform(x[tr]), m[tr]).predict(sc.transform(x[~tr]))
    y = m[~tr]
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n-stars", type=int, default=600)
    ap.add_argument("--wins-per-star", type=int, default=4)
    ap.add_argument("--keep", type=float, nargs="+", default=[1.0, 0.15], help="share of a window's points the encoder sees")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    dev = eval_device()
    stars = pick_stars(args.ckpts[0], None, args.n_stars, np.random.default_rng(args.seed), "validation")
    results = {}
    for ck in args.ckpts:
        enc, meta = load_encoder(ck, dev)
        ds = window_dataset("validation", stars.recs, meta.cfg, 0.25)
        for keep in args.keep:
            h, z, t, m, star, win = embed(enc.backbone.model, ds, meta.spec, meta.cfg.min_tokens, len(stars.recs), args.wins_per_star, keep, args.seed, dev)
            res = {"n_tokens": int(len(m)), "n_windows": int(len(np.unique(win)))}
            for name, x in (("h", h), ("z", z), ("t", t)):
                if x is None:
                    continue
                res[name] = {"dim": int(x.shape[1]), "within_share": within_share(x, win), "r2_zmag": r2_mag(x, m, star, stars.train),
                             "std": float(x.std(0).mean())}
            results[f"{ck} keep={keep}"] = res
            print(f"{ck} keep={keep}: {res}", flush=True)
    if args.out:
        write_json(args.out, results)


if __name__ == "__main__":
    main()
