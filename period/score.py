"""Print the recall tables and the timing table of candidates files.

    python -m period.score period/results/baselines_test_ZTF.parquet
    python -m period.score period/results/*.parquet --out period/results/summary.json

It reads any file in the format of ``period/io.py``: the baselines, and later
the candidates of our own model. Several files (for example the shards of a
job array, or a baselines file and a model file) are scored together. A
folder stands for the parquet files in it, so the pieces of a run that was
killed are scored with ``python -m period.score OUT.parquet.parts``.

Tables:
  1. recall at k per method, one block per tolerance
       strict@k  the true period is among the first k candidates
       ratio@k   also right when a candidate is the true period times a
                 small integer ratio (1/2, 2, 1/3, 3, 3/2, 2/3)
       day@k     also right when a candidate is a one-day sampling alias
     The last row of each block, "(random)", is the chance level: random
     candidates for the same stars, even in log period over the searched
     range. ratio@k and day@k accept many periods, so at the loose
     tolerances random guesses score high there (about 0.8 for ratio@10 at
     10 %). Read every number against this row.
  2. the same per class, at one tolerance
  3. how the first candidate relates to the true period (counts)
  4. timing: median and mean seconds per star, stars per second
  5. the grid limit: from which period on half a grid step is more than
     each tolerance, and how many stars have such a period
  6. (with --fold) how tight the fold at the first candidate is, compared
     with the fold at the catalogue period; this reads the light curves
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from period import metrics
from period.io import read_candidates


def _methods(table) -> list[str]:
    return list(dict.fromkeys(table["method"]))


def recall_blocks(table, tols, ks) -> dict:
    return {f"{tol:g}": metrics.recall_table(table, tol=tol, ks=ks) for tol in tols}


def class_rows(table, tol: float, ks, field: str) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    cands = metrics.pad_candidates(table["periods"], max(ks))
    classes = np.asarray(table[field], dtype=object)
    rows = []
    for m in _methods(table):
        sel = methods == m
        for r in metrics.recall_at_k(cands[sel], table["period_true"][sel], classes[sel],
                                     ks=ks, tols=(tol,)):
            if r["group"] == "all":
                continue
            row = {"method": m, "class": r["group"] or "(none)", "n": r["n"]}
            row.update({key: r[key] for key in r if "@" in key})
            rows.append(row)
    # the chance level of each class: random candidates for the same stars
    stars = metrics.unique_stars(table)
    lo, hi = metrics.period_range(table)
    for r in metrics.chance_recall(table["period_true"][stars], classes[stars], ks=ks,
                                   tols=(tol,), p_min=lo, p_max=hi):
        if r["group"] == "all":
            continue
        row = {"method": metrics.RANDOM, "class": r["group"] or "(none)", "n": r["n"]}
        row.update({key: r[key] for key in r if "@" in key})
        rows.append(row)
    return rows


def relation_rows(table, tol: float) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    cands = metrics.pad_candidates(table["periods"], 1)
    rows = []
    for m in _methods(table):
        sel = methods == m
        rows.append({"method": m, **metrics.top1_relations(cands[sel], table["period_true"][sel], tol)})
    return rows


def timing_rows(table) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    seconds = table["seconds"]
    n_freq = np.asarray(table["n_freq"], dtype=np.float64)
    n_points = np.asarray(table["n_points"], dtype=np.float64)
    failed = np.array([bool(e) for e in table["error"]])
    warm: dict = {}
    for meta in table["file_meta"]:
        for m, s in (meta.get("warmup_seconds") or {}).items():
            warm.setdefault(m, []).append(s)
    rows = []
    for m in _methods(table):
        sel = (methods == m) & np.isfinite(seconds)
        s = seconds[sel]
        backends = sorted({b for b, keep in zip(table["backend"], sel) if keep and b})
        rows.append({
            "method": m,
            "backend": "/".join(backends) or "-",
            "stars": int(sel.sum()),
            "failed": int(failed[methods == m].sum()),
            "median_s": float(np.median(s)) if s.size else float("nan"),
            "mean_s": float(s.mean()) if s.size else float("nan"),
            "stars_per_s": float(s.size / s.sum()) if s.size and s.sum() > 0 else float("nan"),
            "warm_up_s": float(np.mean(warm[m])) if m in warm else float("nan"),
            "median_points": float(np.median(n_points[sel])) if s.size else float("nan"),
            "median_freq": float(np.median(n_freq[sel])) if s.size else float("nan"),
        })
    return rows


def grid_limit(table, tols) -> dict | None:
    """How coarse the grid is in period, compared with the tolerances.

    The grid is even in frequency with the step df. A candidate on the grid
    is then up to half a step from the true peak: a relative period error of
    ``P * df / 2``, which grows with the period. For each tolerance this
    gives the period above which half a step is more than the tolerance, and
    the number of stars with a longer catalogue period. The step of a row is
    worked out from its number of frequencies and the period range in the
    notes of the file. None when the files do not have these.
    """
    metas = [m for m in table["file_meta"] if m.get("p_min") and m.get("p_max")]
    n_freq = np.asarray(table["n_freq"], dtype=np.float64)
    if not metas or not (n_freq > 1).any():
        return None
    span = 1.0 / metas[0]["p_min"] - 1.0 / metas[0]["p_max"]
    refined = [m.get("refine") for m in metas]
    # one row per star: the first row of the star that has a grid
    seen, keep = set(), []
    for i, gid in enumerate(table["gaia_id"]):
        if gid not in seen and n_freq[i] > 1:
            seen.add(gid)
            keep.append(i)
    keep = np.asarray(keep)
    df = span / (n_freq[keep] - 1.0)
    half = table["period_true"][keep] * df / 2.0  # relative period error of half a step
    out = {"stars": int(keep.size), "median_step_cpd": float(np.median(df)),
           "refined": "yes" if all(refined) else "no" if not any(refined) else "some files",
           "rows": []}
    for tol in tols:
        out["rows"].append({"tolerance": f"{tol:.1%}",
                            "period_above_d": float(2.0 * tol / np.median(df)),
                            "stars_above": int(np.sum(half > tol))})
    return out


def fold_rows(table, root: str, split: str, surveys, n_bins: int = 10) -> list[dict]:
    """theta of the fold at the first candidate against theta at the catalogue period."""
    from period.data import iter_stars

    first: dict = {}
    for gid, m, periods in zip(table["gaia_id"], table["method"], table["periods"]):
        if periods:
            first.setdefault(gid, {})[m] = periods[0]
    per_method: dict = {m: [] for m in _methods(table)}
    for star in iter_stars(root, split, surveys):
        preds = first.get(star.gaia_id)
        if not preds:
            continue
        theta_true = metrics.phase_dispersion(star.bands, star.period, n_bins)["combined"]
        for m, p in preds.items():
            rep = metrics.fold_report(star.bands, p, n_bins=n_bins)
            per_method[m].append((rep["pred"], rep["pred_x2"], rep["pred_half"], theta_true))
    rows = []
    for m, values in per_method.items():
        v = np.asarray(values, dtype=np.float64).reshape(-1, 4)
        v = v[np.isfinite(v).all(axis=1)]
        if not v.size:
            continue
        rows.append({
            "method": m, "n": int(v.shape[0]),
            "theta_pred": float(np.median(v[:, 0])),
            "theta_pred_x2": float(np.median(v[:, 1])),
            "theta_pred_half": float(np.median(v[:, 2])),
            "theta_true": float(np.median(v[:, 3])),
            "as_tight": float(np.mean(v[:, 0] <= 1.05 * v[:, 3])),
        })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="candidates files (parquet)")
    ap.add_argument("--tols", type=float, nargs="*", default=list(metrics.TOLERANCES),
                    help="relative tolerances")
    ap.add_argument("--ks", type=int, nargs="*", default=list(metrics.KS))
    ap.add_argument("--class-field", default="superclass_str",
                    choices=("superclass_str", "class_str"))
    ap.add_argument("--class-tol", type=float, default=0.01,
                    help="tolerance of the per-class table and of the relation table")
    ap.add_argument("--no-classes", action="store_true", help="skip the per-class table")
    ap.add_argument("--fold", action="store_true",
                    help="also the fold table (reads the light curves: give --root)")
    ap.add_argument("--fold-bins", type=int, default=10, help="phase bins of the fold table")
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--surveys", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="write all tables to this JSON file")
    args = ap.parse_args(argv)

    table = read_candidates(args.files)
    n_stars = len(set(table["gaia_id"]))
    print(f"{len(args.files)} file(s), {len(table['method'])} rows, {n_stars} stars, "
          f"{len(_methods(table))} methods")
    result: dict = {"files": [str(f) for f in args.files]}

    result["recall"] = recall_blocks(table, args.tols, args.ks)
    for tol, rows in result["recall"].items():
        print(f"\nRecall at k, tolerance {float(tol):.1%} (share of stars)")
        print(metrics.format_table(rows))
    lo, hi = metrics.period_range(table)
    print("\n" + metrics.CHANCE_NOTE.format(k=max(args.ks), lo=lo, hi=hi))

    if not args.no_classes:
        result["recall_per_class"] = class_rows(table, args.class_tol, args.ks, args.class_field)
        print(f"\nRecall at k per class ({args.class_field}), tolerance {args.class_tol:.1%}")
        print(metrics.format_table(result["recall_per_class"]))

    result["top1_relation"] = relation_rows(table, args.class_tol)
    print(f"\nFirst candidate against the true period, tolerance {args.class_tol:.1%} (number of stars)")
    print(metrics.format_table(result["top1_relation"]))

    result["timing"] = timing_rows(table)
    print("\nTiming (seconds per star; the warm-up is not in them)")
    print(metrics.format_table(result["timing"]))

    limit = grid_limit(table, args.tols)
    if limit:
        result["grid_limit"] = limit
        print(f"\nGrid limit ({limit['stars']} stars, median step {limit['median_step_cpd']:.3g} c/d). "
              "The grid is even in frequency, so half a grid step is a relative period error of "
              "P x step / 2. period_above_d: above this period half a step is more than the "
              "tolerance. stars_above: stars with such a catalogue period.")
        print(metrics.format_table(limit["rows"]))
        if limit["refined"] == "yes":
            print("The candidates were refined (a parabola through each peak), so they are not "
                  "tied to the grid: the error is usually a small part of a step (about 1/20 for "
                  "Lomb-Scargle and PDM, less gain for the other methods). For the stars counted "
                  "above, a strict miss at that tolerance can still be the grid.")
        else:
            print(f"Refined candidates: {limit['refined']}. Candidates that are NOT refined sit on "
                  "grid points: for these stars a strict miss can be the grid, not the method.")

    if args.fold:
        meta = table["file_meta"][0] if table["file_meta"] else {}
        root = args.root or meta.get("root")
        split = args.split or meta.get("split") or "test"
        surveys = args.surveys or meta.get("surveys")
        if not root:
            ap.error("--fold needs --root (the file has no note of it)")
        result["fold"] = fold_rows(table, root, split, surveys, args.fold_bins)
        print("\nFold tightness: median PDM theta (lower is tighter) at the first candidate, at "
              "twice and half of it, and at the catalogue period; as_tight = share of stars "
              "whose fold at the candidate is as tight as at the catalogue period (within 5 %)")
        print(metrics.format_table(result["fold"]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
