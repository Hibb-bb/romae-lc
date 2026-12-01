"""Run the classical tools on the POINTS file of the sparse test.

    python -m period.run_points --points experiments/results/period_windows/points_test_ZTF.parquet

The points file (``period/points.py``) has one row per (star, N): the N
points of one 250-day window that our model also got. This command runs the
chosen methods on every row and writes the candidates file of
``period/io.py``, with the column ``n_obs`` (the N of the row). Then
``python -m period.score`` prints the tables by N.

Like for like:

* The period range is the model's: 0.02 d to 500 d.
* The grid is the usual one (``period/grid.py``), built from the baseline of
  the row itself (at most 250 days: about 62,000 frequencies).
* ``--bands merge`` (default): every band minus its own weighted mean, all
  joined into one series. So a single-band method uses all N points, as the
  model does. ``--bands split`` keeps the bands apart: a single-band method
  then uses only the band with the most points, and a ``_mb`` method every
  band with at least 10 points.

Methods: every name of ``period/methods.py``, and five reference methods
(``period/reference.py``):

    ls_offset    Lomb-Scargle with one free offset per band, fitted together
                 with the sinusoid. It always gets the bands apart, whatever
                 ``--bands`` says, and has no smallest number of points per
                 band. This is the fair Lomb-Scargle for few points in two or
                 more bands: taking the band means off first (``--bands
                 merge``) loses signal when a band has about 8 points.
    ls_double    nifty_ls, then the fold test for twice the first period
    ls_offset_double   ls_offset, then the same fold test
    prior        the most common periods of the TRAIN split; no light curve
    prior_class  the same per class (uses the class label)

The notes of the file carry ``points_id``, a hash of the points file
(``period.points.points_id``). ``period.score --points`` checks it. Pieces of
an earlier run on other points stop the run ("other settings"); use ``--fresh``.

A long run is written in pieces and can be started again, as
``period.run_baselines`` does (``--part-stars``, ``--part-minutes``, ``--fresh``).
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

from period import grid as grid_mod
from period import reference
from period.io import PartWriter, make_row
from period.methods import METHODS, Result, best_band, parse_methods, run_method
from period.peaks import pick_peaks, refine_peaks
from period.points import merge_bands, points_id, read_points
from period.run_baselines import Stopped, _stop, warm_up

REFERENCE = ("ls_offset", "ls_double", "ls_offset_double", "prior", "prior_class", "fpw", "fpw5")
#: Phase bins of the two FPW methods (Finkbeiner, Prince & Whitebook 2025). More bins suit eclipses, fewer suit sines.
FPW_BINS = {"fpw": 20, "fpw5": 5}
DEFAULT = "nifty_ls,ls_offset,nifty_ls_n2,mhaov,pdm,ce,bls,ls_double,ls_offset_double,prior,prior_class"


def parse_point_methods(text: str) -> list[str]:
    """Method names from a comma list; the reference methods are allowed too."""
    out: list[str] = []
    for part in text.replace(" ", ",").split(","):
        part = part.strip().lower()
        if not part:
            continue
        for name in ([part] if part in REFERENCE else parse_methods(part)):
            if name not in out:
                out.append(name)
    return out


def run_ls_offset(bands: dict, grid, k: int, refine: bool = True) -> Result:
    """Lomb-Scargle with one free offset per band (:func:`period.reference.offset_ls_power`).

    ``bands`` are the bands of the row, apart. The peaks are picked and
    refined as for nifty_ls (``period/peaks.py``). A failure is recorded, not
    raised. The seconds are the periodogram (on the CPU), the peak picking
    and the refinement.
    """
    n = int(sum(v[0].size for v in bands.values()))
    start = time.perf_counter()
    try:
        freq = grid.frequency
        power = reference.offset_ls_power(bands, grid)
        idx = pick_peaks(freq, power, k, baseline=grid.baseline)
        peak_f = refine_peaks(freq, power, idx) if refine else freq[idx]
    except Exception as exc:  # the run goes on with the next row
        return Result(method="ls_offset", seconds=time.perf_counter() - start, n_points=n, n_freq=grid.n,
                      error=f"{type(exc).__name__}: {exc}"[:500])
    return Result(method="ls_offset", periods=1.0 / peak_f, scores=power[idx], seconds=time.perf_counter() - start,
                  band="+".join(b for b in bands if bands[b][0].size), n_points=n, n_freq=grid.n, backend="finufft")


def run_fpw(bands: dict, grid, k: int, refine: bool = True, method: str = "fpw") -> Result:
    """Fast Periodicity Weighting (Finkbeiner, Prince & Whitebook 2025, PASP 137, 054504), the authors' public
    CPU code (package ``fpwperiodic``, built from github.com/Sewhitebook/FPW). ``bands``: the merged bands
    (all points as one series, each band minus its mean). ``fpw`` uses 20 phase bins, ``fpw5`` uses 5. The
    peaks are picked and refined as for nifty_ls. The seconds are the periodogram, the peak picking and the
    refinement, on one CPU core. A failure is recorded, not raised."""
    t, y, e = bands[best_band(bands)]
    n = int(t.size)
    start = time.perf_counter()
    try:
        import fpw

        freq = grid.frequency
        power = np.asarray(fpw.run_fpw(np.ascontiguousarray(t - t.min(), dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64),
                                       np.ascontiguousarray(e, dtype=np.float64), np.ascontiguousarray(freq, dtype=np.float64),
                                       FPW_BINS[method]), dtype=np.float64)
        power = np.where(np.isfinite(power), power, -np.inf)
        idx = pick_peaks(freq, power, k, baseline=grid.baseline)
        peak_f = refine_peaks(freq, power, idx) if refine else freq[idx]
    except Exception as exc:  # the run goes on with the next row
        return Result(method=method, seconds=time.perf_counter() - start, n_points=n, n_freq=grid.n,
                      error=f"{type(exc).__name__}: {exc}"[:500])
    return Result(method=method, periods=1.0 / peak_f, scores=power[idx], seconds=time.perf_counter() - start,
                  band="+".join(b for b in bands if bands[b][0].size), n_points=n, n_freq=grid.n, backend="fpw-cpu")


def run_ls_double(bands: dict, grid, k: int, backend: str, refine: bool, threshold: float,
                  ls: Result | None = None, method: str = "ls_double") -> Result:
    """Lomb-Scargle and then the fold test (:func:`period.reference.ls_double`).

    ``ls`` is the Lomb-Scargle result of the same row when it was run already
    (nifty_ls for ``ls_double``, ls_offset for ``ls_offset_double``; without
    it nifty_ls is run). The test uses the points of the largest series in
    ``bands`` (with merged bands that is all points, each band minus its
    mean).
    """
    ls = ls if ls is not None else run_method("nifty_ls", bands, grid, k, backend, refine=refine)
    out = Result(method=method, periods=ls.periods, scores=ls.scores, seconds=ls.seconds,
                 band=ls.band, n_points=ls.n_points, n_freq=ls.n_freq, backend=ls.backend, error=ls.error)
    if ls.error or not ls.periods.size:
        return out
    start = time.perf_counter()
    t, y, e = bands[best_band(bands)]
    out.periods, out.scores, _ = reference.ls_double(ls.periods, ls.scores, t, y, e, threshold, p_max=grid.p_max)
    out.seconds = ls.seconds + (time.perf_counter() - start)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--points", required=True, help="the points file (parquet)")
    ap.add_argument("--methods", default=DEFAULT,
                    help=f"comma list. Methods: {', '.join(METHODS + REFERENCE)}; also 'fast', 'all'")
    ap.add_argument("--bands", default="merge", choices=("merge", "split"),
                    help="merge: all bands as one series (default); split: bands kept apart")
    ap.add_argument("--k", type=int, default=10, help="candidates per row and method")
    ap.add_argument("--p-min", type=float, default=grid_mod.P_MIN, help="shortest period, days")
    ap.add_argument("--p-max", type=float, default=grid_mod.P_MAX, help="longest period, days")
    ap.add_argument("--oversample", type=float, default=grid_mod.OVERSAMPLE)
    ap.add_argument("--max-freq", type=int, default=grid_mod.MAX_FREQ)
    ap.add_argument("--double-threshold", type=float, default=reference.DOUBLE_THRESHOLD,
                    help="ls_double: the two halves differ above this many sigma")
    ap.add_argument("--prior-root", default=None,
                    help="data root of the priors (default: the data root in the notes of the points file)")
    ap.add_argument("--prior-split", default="train")
    ap.add_argument("--prior-class-field", default="superclass_str", choices=("superclass_str", "class_str"))
    ap.add_argument("--max-stars", type=int, default=None, help="use only the first stars of the file")
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"), help="backend of the cuPeriod methods")
    ap.add_argument("--nifty-backend", default=None, choices=("cpu", "gpu"))
    ap.add_argument("--out", default=None, help="the parquet file to write (default: period/results/points_<name>.parquet)")
    ap.add_argument("--no-warm-up", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--part-stars", type=int, default=200)
    ap.add_argument("--part-minutes", type=float, default=10.0)
    ap.add_argument("--fresh", action="store_true", help="throw away the pieces of an earlier run with the same --out")
    args = ap.parse_args(argv)

    methods = parse_point_methods(args.methods)
    nifty_backend = args.nifty_backend or args.backend
    rows, pmeta = read_points(args.points)
    stem = Path(args.points).stem
    out = Path(args.out) if args.out else Path("period/results") / f"classical_{stem.removeprefix('points_')}.parquet"

    def backend_of(m: str) -> str:
        return nifty_backend if m.startswith("nifty") or m == "ls_double" else args.backend

    # the rows of one star stay together (they are next to each other in the file)
    stars: list[list] = []
    for row in rows:
        if stars and stars[-1][0].gaia_id == row.gaia_id:
            stars[-1].append(row)
        else:
            stars.append([row])
    if args.max_stars is not None:
        stars = stars[: args.max_stars]
    print(f"points   {args.points}: {sum(map(len, stars))} rows, {len(stars)} stars")
    print(f"methods  {', '.join(methods)}    bands {args.bands}")
    print(f"backend  cuPeriod {args.backend}, nifty-ls {nifty_backend}")
    print(f"grid     periods {args.p_min:g} to {args.p_max:g} d, {args.oversample:g} points per peak\n"
          f"out      {out}", flush=True)

    prior = None
    prior_root = args.prior_root or pmeta.get("data")
    if any(m.startswith("prior") for m in methods):
        if not prior_root:
            ap.error("the prior methods need --prior-root (the points file has no note of its data root)")
        prior = reference.Prior.from_root(prior_root, args.prior_split, k=args.k, p_min=args.p_min,
                                          p_max=args.p_max, class_field=args.prior_class_field)
        print(f"prior    {prior.n_train} {args.prior_split} stars of {prior_root}; the most common periods: "
              + ", ".join(f"{p:.3g}" for p in prior.all) + " d", flush=True)

    meta = {
        "points": str(args.points), "points_id": points_id(args.points), "methods": methods, "bands": args.bands, "k": args.k,
        "p_min": args.p_min, "p_max": args.p_max, "oversample": args.oversample, "max_freq": args.max_freq,
        "max_stars": args.max_stars, "backend": args.backend, "nifty_backend": nifty_backend,
        "refine": not args.no_refine, "double_threshold": args.double_threshold,
        "prior_root": prior_root if prior is not None else None, "prior_split": args.prior_split,
        "prior_class_field": args.prior_class_field, "command": " ".join(sys.argv),
    }
    try:
        writer = PartWriter(out, meta, args.part_stars, 60.0 * args.part_minutes, resume=not args.fresh)
    except ValueError as exc:
        print(f"ERROR: {exc}", flush=True)
        return 2
    skip = writer.stars_done
    if skip:
        print(f"RESUME: {skip} stars are already in {writer.dir}. They are skipped. Use --fresh to start again.",
              flush=True)

    tools = [m for m in methods if m in METHODS]
    if not args.no_warm_up:
        need = tools + (["nifty_ls"] if "ls_double" in methods and "nifty_ls" not in tools else [])
        writer.meta["warmup_seconds"] = {m: s for b in ("cpu", "gpu") for m, s in
                                         warm_up([m for m in need if backend_of(m) == b], b, args.k).items()}

    start = time.perf_counter()
    try:
        old_handler = signal.signal(signal.SIGTERM, _stop)
    except ValueError:
        old_handler = None
    n_new = 0
    try:
        for star_rows in stars[skip:]:
            out_rows = []
            for row in star_rows:
                common = dict(class_str=row.class_str, superclass_str=row.superclass_str, n_obs=row.n_obs)
                bands = merge_bands(row.bands) if args.bands == "merge" else row.bands
                try:
                    grid = grid_mod.frequency_grid(row.baseline, args.p_min, args.p_max, args.oversample,
                                                   args.max_freq)
                except ValueError as exc:
                    grid, grid_error = None, f"grid: {exc}"
                done: dict = {}
                for m in methods:
                    if m.startswith("prior"):
                        cls = getattr(row, args.prior_class_field) if m == "prior_class" else None
                        cand = prior.candidates(cls)[: args.k]
                        out_rows.append(make_row(row.gaia_id, m, row.period, cand, seconds=0.0,
                                                 backend="none", **common))
                        continue
                    if grid is None:
                        out_rows.append(make_row(row.gaia_id, m, row.period, [], n_points=row.n_points,
                                                 error=grid_error, **common))
                        continue
                    if m in FPW_BINS:
                        res = run_fpw(merge_bands(row.bands), grid, args.k, not args.no_refine, m)
                    elif m == "ls_offset":
                        res = done[m] = run_ls_offset(row.bands, grid, args.k, not args.no_refine)
                    elif m == "ls_offset_double":
                        if "ls_offset" not in done:
                            done["ls_offset"] = run_ls_offset(row.bands, grid, args.k, not args.no_refine)
                        # the fold test always gets all points as one series
                        res = run_ls_double(merge_bands(row.bands), grid, args.k, "cpu", not args.no_refine,
                                            args.double_threshold, done["ls_offset"], method=m)
                    elif m == "ls_double":
                        res = run_ls_double(bands, grid, args.k, backend_of(m), not args.no_refine,
                                            args.double_threshold, done.get("nifty_ls"))
                    else:
                        res = done[m] = run_method(m, bands, grid, args.k, backend_of(m),
                                                   refine=not args.no_refine)
                    out_rows.append(make_row(
                        row.gaia_id, m, row.period, res.periods, scores=res.scores, seconds=res.seconds,
                        n_points=res.n_points, n_freq=res.n_freq, band=res.band, backend=res.backend,
                        grid_capped=grid.capped, error=res.error, **common,
                    ))
            writer.add_star(out_rows)
            n_new += 1
            if n_new in (5, 20) or n_new % 100 == 0:
                rate = n_new / (time.perf_counter() - start)
                left = len(stars) - skip - n_new
                errors = writer.done["n_errors"] + writer.pending["n_errors"]
                print(f"{skip + n_new} of {len(stars)} stars, {rate:.2f} stars/s, about "
                      f"{left / rate / 3600:.2f} h left, {errors} rows with an error", flush=True)
    except (Stopped, KeyboardInterrupt) as exc:
        writer.checkpoint()
        print(f"STOPPED ({type(exc).__name__} {exc}): {writer.done['n_stars']} stars are safe in {writer.dir}. "
              f"Run the same command again to go on.", flush=True)
        return 130
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
    writer.close()
    done = writer.done
    print(f"done: {done['n_stars']} stars, {done['n_rows']} rows, {time.perf_counter() - start:.1f} s, "
          f"{done['n_errors']} rows with an error")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
