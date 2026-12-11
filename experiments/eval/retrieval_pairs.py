"""The fair cross-survey table: is a gap between two surveys due to the survey, or to the wavelength?

A star looks different at different wavelengths (an RR Lyrae swings more in blue than in red). So two
latents of one star from two surveys should differ somewhat, and that is physics, not a fault. This card
puts each pair of caches next to pairs where only one thing changes:

  same band, same survey      odd points against even points     the ceiling that noise and sampling allow
  other band, same survey     ZTF g against ZTF r                the cost of the wavelength alone
  same band, other survey     ZTF g against ASAS-SN g            the cost of the survey alone
  other band, other survey    ZTF g against ATLAS o              both

It reads latent caches of ONE split (``experiments.eval.encode --bands ... [--half odd|even]``), needs no
encoder and no labels, and runs on a CPU.

    python -m experiments.eval.retrieval_pairs --name RUN \\
        --pair ceiling_ZTF_g A_odd.pt A_even.pt --pair wavelength A_g.pt A_r.pt --pair survey A_g.pt B_g.pt

Rules:

- Stars are matched by Gaia id. EVERY row uses the same stars: the stars that have a valid window in all
  caches given. Retrieval gets harder with more stars, so rows on different stars would not compare.
  ``--own-stars`` turns this off (each pair then uses the stars its two caches share).
- The star vector is the mean of the star's valid window latents.
- ``raw``: the vectors as they are. ``centred``: each side minus its own mean, divided by its own spread,
  over the stars of the row. That takes off a constant shift between the two sides. No labels are used.
- ``side_probe``: a logistic regression that tells the two sides apart from the star vector, 5 folds over
  the stars (both vectors of a star are in the same fold). 0.5 = the sides cannot be told apart.

How to read it: the survey gap is the ``survey`` row against the ``ceiling`` rows. The ceiling rows see
half the points per side, so they are a low estimate of the ceiling. What is lost between two bands of one
survey is physics and should not be trained away.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.eval.card_xsurvey import load_cache, match, retrieval, star_table
from experiments.utils import dump_json


def centred(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def side_probe(a: np.ndarray, b: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    """Balanced accuracy of telling side a from side b. Row i of both is the same star; a star's two
    vectors are always in the same fold."""
    from sklearn.linear_model import LogisticRegression

    n = len(a)
    if n < 2 * folds:
        return float("nan")
    fold = np.random.default_rng(seed).permutation(n) % folds
    hit = 0
    for f in range(folds):
        tr, te = fold != f, fold == f
        x = np.concatenate([a[tr], b[tr]]).astype(np.float64)
        y = np.concatenate([np.zeros(tr.sum(), int), np.ones(tr.sum(), int)])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        model = LogisticRegression(max_iter=2000, random_state=seed).fit((x - mu) / sd, y)
        xt = np.concatenate([a[te], b[te]]).astype(np.float64)
        yt = np.concatenate([np.zeros(te.sum(), int), np.ones(te.sum(), int)])
        hit += int((model.predict((xt - mu) / sd) == yt).sum())
    return hit / (2 * n)


def pair_row(a: np.ndarray, b: np.ndarray) -> dict:
    """The numbers of one pair. Row i of ``a`` and of ``b`` are the same star."""
    out = dict(n=int(len(a)), chance_top1=1.0 / max(len(a), 1))
    for kind, (x, y) in {"raw": (a, b), "centred": (centred(a), centred(b))}.items():
        ab, ba = retrieval(x, y), retrieval(y, x)
        out[kind] = dict(a_to_b=ab, b_to_a=ba, top1=(ab["top1"] + ba["top1"]) / 2, top5=(ab["top5"] + ba["top5"]) / 2,
                         median_rank=(ab["median_rank"] + ba["median_rank"]) / 2)
    out["side_probe"] = side_probe(a, b)
    return out


def run(pairs: list[tuple[str, str, str]], split: str = "test", own_stars: bool = False) -> dict:
    paths = sorted({p for _, a, b in pairs for p in (a, b)})
    tabs = {p: star_table(load_cache(p), split) for p in paths}
    common = None
    if not own_stars:
        common = set(tabs[paths[0]]["ids"])
        for p in paths[1:]:
            common &= set(tabs[p]["ids"])
    rows = {}
    for name, pa, pb in pairs:
        ta, tb = tabs[pa], tabs[pb]
        ia, ib = match(ta["ids"], tb["ids"])
        if common is not None:
            ok = np.array([ta["ids"][i] in common for i in ia], dtype=bool)
            ia, ib = ia[ok], ib[ok]
        rows[name] = dict(a=pa, b=pb, stars_a=int(len(ta["ids"])), stars_b=int(len(tb["ids"])), **pair_row(ta["mean"][ia], tb["mean"][ib]))
    return dict(split=split, same_stars=not own_stars, n_common=None if common is None else len(common), pairs=rows)


def table(result: dict) -> str:
    lines = [f"{'pair':<22}{'stars':>7}{'top-1 raw':>11}{'top-1 centred':>15}{'top-5 centred':>15}{'median rank':>13}{'side probe':>12}"]
    for name, r in result["pairs"].items():
        lines.append(f"{name:<22}{r['n']:>7}{r['raw']['top1']:>11.3f}{r['centred']['top1']:>15.3f}{r['centred']['top5']:>15.3f}"
                     f"{r['centred']['median_rank']:>13.1f}{r['side_probe']:>12.3f}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "CACHE_A", "CACHE_B"))
    p.add_argument("--split", default="test")
    p.add_argument("--own-stars", action="store_true", help="each pair on the stars its two caches share (rows then do not compare)")
    p.add_argument("--name", default="pairs")
    p.add_argument("--out", default="experiments/results/xsurvey")
    args = p.parse_args(argv)
    result = run([tuple(x) for x in args.pair], args.split, args.own_stars)
    print(f"split {args.split}; " + (f"{result['n_common']} stars in every cache" if result["same_stars"] else "each pair on its own stars"))
    print(table(result))
    out = Path(args.out) / f"{args.name}_pairs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_json(result, out)
    print(f"wrote {out}")
    return result


if __name__ == "__main__":
    main()
