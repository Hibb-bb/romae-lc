"""Run the classical baselines on the stars of one split.

    python -m period.run_baselines --surveys ZTF --methods fast --max-stars 20

Writes one parquet file with one row per (star, method): the candidates file
of ``period/io.py``. Then ``python -m period.score FILE`` prints the tables.

Every method of a star gets the same grid (``period/grid.py``), built from
the baseline of the star over the chosen bands. Each method is run once on a
small made-up star first, so that the start-up cost (compiling, plans) is
not in the seconds per star; the warm-up seconds are kept in the file notes.

A long run is safe to kill. The rows go to piece files in ``<out>.parts/``
as the run goes (every ``--part-stars`` stars or ``--part-minutes`` minutes).
Run the same command again and it goes on after the last piece. At the end
the pieces are joined into ``<out>``. ``--fresh`` throws old pieces away.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

from period import grid as grid_mod
from period.data import count_rows, iter_stars
from period.io import PartWriter, make_row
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


class Stopped(BaseException):
    """The run got a signal to stop (the time limit of a job, or ``kill``).

    Not an ``Exception``: a method wrapper records every ``Exception`` as the
    error of that star and goes on, and a stop must not end like that.
    """


def _stop(signum, frame):
    raise Stopped(signal.Signals(signum).name)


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
    ap.add_argument("--nifty-chi2-backend", default=None, choices=("cpu", "gpu"),
                    help="backend of the nifty-ls methods with 2 or 3 Fourier terms (nifty_ls_n2, "
                         "nifty_ls_n3; default: the same as --nifty-backend)")
    ap.add_argument("--shard", default=None,
                    help="I/N: take the stars whose index is I modulo N (after --max-stars)")
    ap.add_argument("--out", default=None, help="the parquet file to write")
    ap.add_argument("--no-warm-up", action="store_true")
    ap.add_argument("--no-refine", action="store_true",
                    help="keep the candidates on the grid (no parabola through the peak)")
    ap.add_argument("--part-stars", type=int, default=100,
                    help="write a piece file after this many stars")
    ap.add_argument("--part-minutes", type=float, default=10.0,
                    help="or after this many minutes, whichever comes first")
    ap.add_argument("--fresh", action="store_true",
                    help="throw away the pieces of an earlier run with the same --out")
    args = ap.parse_args(argv)

    methods = parse_methods(args.methods)
    shard = parse_shard(args.shard)
    surveys = args.surveys or None
    out = Path(args.out) if args.out else default_out(args.split, surveys, shard)
    nifty_backend = args.nifty_backend or args.backend

    chi2_backend = args.nifty_chi2_backend or nifty_backend

    def backend_of(m: str) -> str:
        if m in ("nifty_ls_n2", "nifty_ls_n3"):
            return chi2_backend
        return nifty_backend if m.startswith("nifty") else args.backend

    print(f"data     {args.root} [{args.split}], surveys {surveys or 'all'}")
    print(f"methods  {', '.join(methods)}")
    print(f"backend  cuPeriod {args.backend}, nifty-ls {nifty_backend}"
          + (f" (2 and 3 terms: {chi2_backend})" if chi2_backend != nifty_backend else ""))
    print(f"grid     periods {args.p_min:g} to {args.p_max:g} d, {args.oversample:g} points per peak, "
          f"at most {args.max_freq:,} frequencies")
    print(f"shard    {shard[0]}/{shard[1]}    out {out}", flush=True)

    meta = {
        "root": str(args.root), "split": args.split, "surveys": surveys, "methods": methods,
        "k": args.k, "p_min": args.p_min, "p_max": args.p_max, "oversample": args.oversample,
        "max_freq": args.max_freq, "max_stars": args.max_stars, "backend": args.backend,
        "nifty_backend": nifty_backend, "shard": f"{shard[0]}/{shard[1]}",
        "refine": not args.no_refine, "command": " ".join(sys.argv),
    }
    if chi2_backend != nifty_backend:  # only then: the notes of older runs stay the same
        meta["nifty_chi2_backend"] = chi2_backend
    # Open the pieces first: wrong settings must stop the run before the warm-up.
    try:
        writer = PartWriter(out, meta, args.part_stars, 60.0 * args.part_minutes,
                            resume=not args.fresh)
    except ValueError as exc:  # pieces of a run with other settings
        print(f"ERROR: {exc}", flush=True)
        return 2
    skip = writer.stars_done
    if skip:
        print(f"RESUME: {skip} stars are already in {writer.dir} ({len(writer.parts)} pieces). "
              f"They are skipped. Use --fresh to start again.", flush=True)

    n_todo = count_rows(args.root, args.split)
    if args.max_stars is not None:
        n_todo = min(n_todo, args.max_stars)
    n_todo = len(range(shard[0], n_todo, shard[1]))  # the stars of this shard (at most)

    warm = {}
    if not args.no_warm_up:
        warm = {m: s for b in ("cpu", "gpu") for m, s in
                warm_up([m for m in methods if backend_of(m) == b], b, args.k).items()}
    writer.meta["warmup_seconds"] = warm

    def progress(n_new: int, seconds: float) -> str:
        rate = n_new / seconds
        left = max(n_todo - skip - n_new, 0)
        return (f"{skip + n_new} of about {n_todo} stars, {rate:.2f} stars/s, "
                f"about {left / rate / 3600:.1f} h left at this rate")

    n_new = 0
    start = time.perf_counter()
    try:
        old_handler = signal.signal(signal.SIGTERM, _stop)
    except ValueError:  # not in the main thread: no handler; the pieces still protect the run
        old_handler = None
    try:
        stars = iter_stars(args.root, args.split, surveys, args.max_stars)
        n_seen = 0  # stars of this shard, in the order of the run
        for index, star in enumerate(stars):
            if index % shard[1] != shard[0]:
                continue
            n_seen += 1
            if n_seen <= skip:
                continue
            if n_new == 0:
                start = time.perf_counter()  # the skipped stars are not in the rate
            common = dict(class_str=star.class_str, superclass_str=star.superclass_str)
            try:
                grid = grid_mod.frequency_grid(
                    star.baseline, args.p_min, args.p_max, args.oversample, args.max_freq
                )
            except ValueError as exc:  # all points at the same time
                writer.add_star([
                    make_row(star.gaia_id, m, star.period, [], n_points=star.n_points,
                             error=f"grid: {exc}", **common) for m in methods])
                n_new += 1
                continue
            if grid.capped and writer.done["n_capped"] + writer.pending["n_capped"] < 5:
                print(f"star {star.gaia_id}: {grid.describe()}", flush=True)
            rows = []
            for m in methods:
                res = run_method(m, star.bands, grid, args.k, backend_of(m),
                                 refine=not args.no_refine)
                rows.append(make_row(
                    star.gaia_id, m, star.period, res.periods, scores=res.scores,
                    seconds=res.seconds, n_points=res.n_points, n_freq=res.n_freq, band=res.band,
                    backend=res.backend, grid_capped=grid.capped, error=res.error, **common,
                ))
            writer.add_star(rows, grid.capped, grid.oversample_eff)
            n_new += 1
            if n_new == 1:
                print(f"first grid: {grid.describe()}", flush=True)
            if n_new in (5, 20) or n_new % 50 == 0:
                errors = writer.done["n_errors"] + writer.pending["n_errors"]
                print(f"{progress(n_new, time.perf_counter() - start)}, {errors} rows with an error",
                      flush=True)
    except (Stopped, KeyboardInterrupt) as exc:
        # The star that was running is lost; every star before it is kept.
        writer.checkpoint()
        print(f"STOPPED ({type(exc).__name__} {exc}): {writer.done['n_stars']} stars are safe in "
              f"{writer.dir}. Run the same command again to go on, or score the pieces now: "
              f"python -m period.score {writer.dir}", flush=True)
        return 130
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
    total = time.perf_counter() - start
    writer.close()
    done = writer.done

    print(f"done: {done['n_stars']} stars, {done['n_rows']} rows, {total:.1f} s, "
          f"{done['n_errors']} rows with an error")
    if done["n_capped"]:
        print(f"FREQUENCY CAP HIT for {done['n_capped']} stars: their grid has fewer than "
              f"{args.oversample:g} points per peak (the lowest: {writer.worst_oversample:.2f}). "
              f"Raise --max-freq to avoid this.")
    else:
        print("the frequency cap was not hit")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
