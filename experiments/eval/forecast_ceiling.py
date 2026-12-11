"""How well can a strictly periodic model forecast the hidden tail of the forecast card? No neural model here.

The points scored are those of the test card's tail mode (:mod:`experiments.eval.card_forecast`): the last
``--tail`` days of every 250-day grid window, 0.5 to 10 days after the last visible point. (The card caps a
window at 256 points; here no cap, so the set of points differs a little.)

A Fourier series at the CATALOGUE period (evaluation only) is fitted to a context and read at the hidden
times. What varies:

- the context: the window itself (240 days), the past 500 / 1000 / 2000 days, the whole past, or the whole
  light curve on both sides without the hidden tail ("whole": what a periodic model could know at best);
- the number of harmonics K. K = 4 without a penalty is the card's row. The larger K have a smoothness
  penalty (lambda x k^4 on harmonic k), lambda chosen for every fit by generalised cross-validation on the
  context, so 128 harmonics are used only as far as the data carry them;
- the period: the catalogue value, or refined on the context (a scan of +-2 / span around it). A long
  context needs this: a catalogue period that is off by 1e-5 loses the phase over 2000 days.

Per row: share of hidden points within 1 and 2 errors, the median |z|, the mean z, the share of stars with
at least 80 % of their hidden points within 2 errors. Also: by how much the errors would have to grow for
95 % within 2 (``err_factor_95``), and the scatter of the context points around the fit itself in errors
(``in_sample_rms_z``; 1 = the errors explain the scatter).

    python -m experiments.eval.forecast_ceiling --n-stars 1500 --out experiments/results/forecast_ceiling/validation.json
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CONTEXTS = ("window", "past500", "past1000", "past2000", "past_all", "whole")
KS = (4, 16, 128)
WINDOW = 250.0


def design(t, band, bands, f, K):
    cols = [(band == b).astype(np.float64) for b in bands]
    ph = 2 * np.pi * f * t
    for k in range(1, K + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    return np.stack(cols, 1)


def refine(t, y, w, band, bands, f0):
    """The frequency near f0 with the smallest weighted residual of a 4-harmonic fit."""
    span = max(float(t.max() - t.min()), 1.0)
    best, bf = np.inf, f0
    for f in f0 + np.arange(-40, 41) * (0.05 / span):
        if f <= 0:
            continue
        A = design(t, band, bands, f, 4) * w[:, None]
        c, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        r = float(((A @ c - y * w) ** 2).sum())
        if r < best:
            best, bf = r, f
    return bf


def fit(t, y, sig, band, f, K, t_new, band_new, penal):
    """Weighted fit; with ``penal`` a k^4 smoothness penalty, its weight by GCV. Returns (prediction, in-sample rms z)."""
    bands = np.unique(band)
    w = 1.0 / np.clip(sig, 1e-6, None)
    A = design(t, band, bands, f, K) * w[:, None]
    yw = y * w
    An = design(t_new, band_new, bands, f, K)
    if not penal:
        c, *_ = np.linalg.lstsq(A, yw, rcond=None)
        return An @ c, float(np.sqrt(np.mean((A @ c - yw) ** 2)))
    n = len(t)
    d = np.concatenate([np.full(len(bands), 1e-9), np.repeat(np.arange(1, K + 1, dtype=np.float64) ** 4, 2)])
    G, b = A.T @ A, A.T @ yw
    best = (np.inf, None, None)
    for lam in n * 10.0 ** np.arange(-12.0, 1.0, 2.0):
        M = G + lam * np.diag(d)
        try:
            c = np.linalg.solve(M, b)
            dof = float(np.trace(np.linalg.solve(M, G)))
        except np.linalg.LinAlgError:
            continue
        rss = float(((A @ c - yw) ** 2).sum())
        gcv = n * rss / max(n - dof, 1e-3) ** 2
        if gcv < best[0]:
            best = (gcv, c, rss)
    if best[1] is None:
        return np.full(len(t_new), np.nan), float("nan")
    return An @ best[1], float(np.sqrt(best[2] / n))


def one_star(job):
    i, t, y, err, band, period, cls, tail, dt_lo, dt_hi, min_ctx = job
    out = []
    if not (np.isfinite(period) and period > 0):
        return out
    f0 = 1.0 / period
    t = t.astype(np.float64)
    start = t.min()
    n_win = max(1, int(np.floor((t.max() - start - WINDOW) / WINDOW)) + 1)
    for k in range(n_win):
        s = start + k * WINDOW
        in_win = (t >= s) & (t <= s + WINDOW)
        hid = in_win & (t > s + WINDOW - tail)
        vis = in_win & ~hid
        if vis.sum() < min_ctx or hid.sum() == 0:
            continue
        dt = t - t[vis].max()
        score = hid & (dt >= dt_lo) & (dt <= dt_hi)
        if score.sum() == 0:
            continue
        cut = s + WINDOW - tail
        ctxs = dict(window=vis, past500=(t <= cut) & (t > cut - 500), past1000=(t <= cut) & (t > cut - 1000),
                    past2000=(t <= cut) & (t > cut - 2000), past_all=t <= cut, whole=~hid)
        res = dict(star=i, cls=cls, m=y[score], sig=err[score], n_ctx={c: int(m_.sum()) for c, m_ in ctxs.items()}, pred={}, rms={})
        # a hidden point of a band that the context does not hold gets the mean of the context's offsets
        for cname, m_ in ctxs.items():
            tb, yb, eb, bb = t[m_], y[m_], err[m_], band[m_]
            bn = np.where(np.isin(band[score], bb), band[score], bb[0])
            w = 1.0 / np.clip(eb, 1e-6, None)
            fr = refine(tb, yb, w, bb, np.unique(bb), f0)
            if cname == "window":
                p, r = fit(tb, yb, eb, bb, f0, 4, t[score], bn, False)
                res["pred"]["window K4 catalogue f (the card's row)"], res["rms"]["window K4 catalogue f (the card's row)"] = p, r
            for K in KS:
                p, r = fit(tb, yb, eb, bb, fr, K, t[score], bn, K > 4)
                res["pred"][f"{cname} K{K}"], res["rms"][f"{cname} K{K}"] = p, r
        out.append(res)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="/projects/bfrf/data/PC_matches/ZTFxPC")
    p.add_argument("--split", default="validation")
    p.add_argument("--n-stars", type=int, default=1500, help="0 = all")
    p.add_argument("--tail", type=float, default=10.0)
    p.add_argument("--dt", type=float, nargs=2, default=(0.5, 10.0))
    p.add_argument("--min-context", type=int, default=16)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/results/forecast_ceiling/validation.json")
    a = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    from experiments.data import load_data

    ns = argparse.Namespace(data=a.data, classes=None, surveys=None, max_rows=None, min_points=8, norm_days=None, n_sim=0, seed=0)
    data = load_data(ns, splits=(a.split,))
    recs = (data.splits if hasattr(data, "splits") else data[0])[a.split]
    classes = data.classes if hasattr(data, "classes") else data[1]
    idx = np.arange(len(recs))
    if a.n_stars and a.n_stars < len(recs):
        idx = np.sort(np.random.default_rng(a.seed).permutation(len(recs))[: a.n_stars])
    jobs = [(int(i), recs[i].t, recs[i].y, recs[i].err, recs[i].band, float(recs[i].period or np.nan), classes[recs[i].label],
             a.tail, a.dt[0], a.dt[1], a.min_context) for i in idx]
    with Pool(a.procs) as pool:
        wins = [w for ws in pool.imap_unordered(one_star, jobs, chunksize=8) for w in ws]
    print(f"{len(idx)} stars, {len(wins)} windows, {sum(len(w['m']) for w in wins)} hidden points")
    star = np.concatenate([np.full(len(w["m"]), w["star"]) for w in wins])
    cls = np.concatenate([np.full(len(w["m"]), w["cls"]) for w in wins])
    m = np.concatenate([w["m"] for w in wins])
    sig = np.clip(np.concatenate([w["sig"] for w in wins]), 1e-6, None)
    rows = {}
    for name in wins[0]["pred"]:
        z = (np.concatenate([w["pred"][name] for w in wins]) - m) / sig
        ok = np.isfinite(z)
        az = np.abs(z[ok])
        per_star = {}
        for s_, a_ in zip(star[ok], az):
            per_star.setdefault(int(s_), []).append(a_ < 2)
        ctx = name.split(" ")[0]
        rows[name] = dict(
            n=int(ok.sum()), within_1=float(np.mean(az < 1)), within_2=float(np.mean(az < 2)), median_abs_z=float(np.median(az)),
            mean_z=float(np.mean(z[ok])), stars=len(per_star), stars_80=float(np.mean([np.mean(v) >= 0.8 for v in per_star.values()])),
            err_factor_95=float(np.quantile(az, 0.95) / 2.0), in_sample_rms_z=float(np.nanmedian([w["rms"][name] for w in wins])),
            context_points_median=float(np.median([w["n_ctx"][ctx] for w in wins])),
            by_class={c: float(np.mean(az[cls[ok] == c] < 2)) for c in np.unique(cls) if (cls[ok] == c).sum() >= 200},
        )
        r = rows[name]
        print(f"{name:42s} ctx {r['context_points_median']:6.0f}  within2 {r['within_2']:.3f}  within1 {r['within_1']:.3f}  med|z| {r['median_abs_z']:.2f}  "
              f"mean z {r['mean_z']:+.2f}  stars80 {r['stars_80']:.3f}  err x{r['err_factor_95']:.2f}  in-sample {r['in_sample_rms_z']:.2f}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(a), rows=rows), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
