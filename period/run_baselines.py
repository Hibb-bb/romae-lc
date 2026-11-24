"""Run the classical baselines on the stars of one split.

    python -m period.run_baselines --surveys ZTF --methods fast --max-stars 20

Writes one parquet file with one row per (star, method): the candidates file
of ``period/io.py``. Then ``python -m period.score FILE`` prints the tables.

Every method of a star gets the same grid (``period/grid.py``), built from
the baseline of the star over the chosen bands. Each method is run once on a
small made-up star first, so that the start-up cost (compiling, plans) is
not in the seconds per star; the warm-up seconds are kept in the file notes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from period import grid as grid_mod
from period.data import iter_stars
from period.io import CandidateWriter, make_row
from period.methods import METHODS, parse_methods, run_method

DEFAULT_ROOT = "/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2"


def parse_shard(text: str | None) -> tuple[int, int]:
    """``"I/N"`` -> (I, N): this run takes the stars whose index is I modulo N."""
    if not text:
        return 0, 1
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like I/N (for example 0/8), got {text!r}") from None
    if not 0 <= i < n:
        raise ValueError(f"--shard I/N needs 0 <= I < N, got {text!r}")
    return i, n


def warm_up(methods: list[str], backend: str, k: int) -> dict[str, float]:
    """Run each method once on a small made-up star; return the seconds."""
    rng = np.random.default_rng(0)
    bands = {}
    for name in ("a_WARM", "b_WARM"):
        t = np.sort(rng.uniform(0.0, 1000.0, 400))
        y = 15.0 + 0.3 * np.sin(2 * np.pi * t / 1.7) + 0.02 * rng.normal(size=t.size)
        bands[name] = (t, y, np.full(t.size, 0.02))
    # About 100,000 frequencies: large enough that a tool takes the same code
    # path as on a real star (some switch to another routine on a small grid).
    grid = grid_mod.frequency_grid(1000.0, p_min=0.05, p_max=500.0)
    out = {}
    for m in methods:
        res = run_method(m, bands, grid, k, backend)
        out[m] = res.seconds
        note = f"  FAILED: {res.error}" if res.error else f"  ({res.backend})"
        print(f"warm-up {m:18s} {res.seconds:7.2f} s{note}", flush=True)
    return out


def default_out(split: str, surveys, shard: tuple[int, int]) -> Path:
    name = f"baselines_{split}_{'-'.join(surveys) if surveys else 'all'}"
    if shard[1] > 1:
        name += f"_shard{shard[0]}of{shard[1]}"
    return Path("period/results") / f"{name}.parquet"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT, help="the dataset folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--surveys", nargs="*", default=None,
                    help="ZTF ATLAS ASASSN (several allowed); not given = every band")
    ap.add_argument("--methods", default="fast",
                    help=f"comma list, or 'fast', or 'all'. Methods: {', '.join(METHODS)}")
    ap.add_argument("--k", type=int, default=10, help="candidates per star and method")
    ap.add_argument("--p-min", type=float, default=grid_mod.P_MIN, help="shortest period, days")
    ap.add_argument("--p-max", type=float, default=grid_mod.P_MAX, help="longest period, days")
    ap.add_argument("--oversample", type=float, default=grid_mod.OVERSAMPLE,
                    help="grid points per peak width 1/baseline")
    ap.add_argument("--max-freq", type=int, default=grid_mod.MAX_FREQ,
                    help="cap on the number of trial frequencies")
    ap.add_argument("--max-stars", type=int, default=None, help="use only the first stars")
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"),
                    help="backend of the cuPeriod methods")
    ap.add_argument("--nifty-backend", default=None, choices=("cpu", "gpu"),
                    help="backend of the nifty-ls methods (default: the same as --backend)")
    ap.add_argument("--shard", default=None,
                    help="I/N: take the stars whose index is I modulo N (after --max-stars)")
    ap.add_argument("--out", default=None, help="the parquet file to write")
    ap.add_argument("--no-warm-up", action="store_true")
    args = ap.parse_args(argv)

    methods = parse_methods(args.methods)
    shard = parse_shard(args.shard)
    surveys = args.surveys or None
    out = Path(args.out) if args.out else default_out(args.split, surveys, shard)
    nifty_backend = args.nifty_backend or args.backend

    def backend_of(m: str) -> str:
        return nifty_backend if m.startswith("nifty") else args.backend

    print(f"data     {args.root} [{args.split}], surveys {surveys or 'all'}")
    print(f"methods  {', '.join(methods)}")
    print(f"backend  cuPeriod {args.backend}, nifty-ls {nifty_backend}")
    print(f"grid     periods {args.p_min:g} to {args.p_max:g} d, {args.oversample:g} points per peak, "
          f"at most {args.max_freq:,} frequencies")
    print(f"shard    {shard[0]}/{shard[1]}    out {out}", flush=True)

    warm = {}
    if not args.no_warm_up:
        warm = {m: s for b in ("cpu", "gpu") for m, s in
                warm_up([m for m in methods if backend_of(m) == b], b, args.k).items()}

    meta = {
        "root": str(args.root), "split": args.split, "surveys": surveys, "methods": methods,
        "k": args.k, "p_min": args.p_min, "p_max": args.p_max, "oversample": args.oversample,
        "max_freq": args.max_freq, "max_stars": args.max_stars, "backend": args.backend,
        "nifty_backend": nifty_backend, "shard": f"{shard[0]}/{shard[1]}",
        "warmup_seconds": warm, "command": " ".join(sys.argv),
    }
    writer = CandidateWriter(out, meta)
    n_stars = n_capped = n_errors = 0
    worst_oversample = np.inf
    start = time.perf_counter()
    stars = iter_stars(args.root, args.split, surveys, args.max_stars)
    for index, star in enumerate(stars):
        if index % shard[1] != shard[0]:
            continue
        common = dict(class_str=star.class_str, superclass_str=star.superclass_str)
        try:
            grid = grid_mod.frequency_grid(
                star.baseline, args.p_min, args.p_max, args.oversample, args.max_freq
            )
        except ValueError as exc:  # all points at the same time
            for m in methods:
                writer.add(make_row(star.gaia_id, m, star.period, [], n_points=star.n_points,
                                    error=f"grid: {exc}", **common))
            n_stars += 1
            n_errors += len(methods)
            continue
        if grid.capped:
            n_capped += 1
            worst_oversample = min(worst_oversample, grid.oversample_eff)
            if n_capped <= 5:
                print(f"star {star.gaia_id}: {grid.describe()}", flush=True)
        for m in methods:
            res = run_method(m, star.bands, grid, args.k, backend_of(m))
            n_errors += bool(res.error)
            writer.add(make_row(
                star.gaia_id, m, star.period, res.periods, scores=res.scores,
                seconds=res.seconds, n_points=res.n_points, n_freq=res.n_freq, band=res.band,
                backend=res.backend, grid_capped=grid.capped, error=res.error, **common,
            ))
        n_stars += 1
        if n_stars == 1:
            print(f"first grid: {grid.describe()}", flush=True)
        if n_stars % 50 == 0:
            rate = n_stars / (time.perf_counter() - start)
            print(f"{n_stars} stars, {rate:.2f} stars/s, {n_errors} errors", flush=True)
    total = time.perf_counter() - start
    writer.close({"n_stars": n_stars, "n_capped": n_capped, "total_seconds": total})

    print(f"done: {n_stars} stars, {writer.n_rows} rows, {total:.1f} s, {n_errors} rows with an error")
    if n_capped:
        print(f"FREQUENCY CAP HIT for {n_capped} stars: their grid has fewer than "
              f"{args.oversample:g} points per peak (the lowest: {worst_oversample:.2f}). "
              f"Raise --max-freq to avoid this.")
    else:
        print("the frequency cap was not hit")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
