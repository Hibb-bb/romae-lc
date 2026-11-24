"""Print the recall tables and the timing table of candidates files.

    python -m period.score period/results/baselines_test_ZTF.parquet
    python -m period.score period/results/*.parquet --out period/results/summary.json

It reads any file in the format of ``period/io.py``: the baselines, and later
the candidates of our own model. Several files (for example the shards of a
job array, or a baselines file and a model file) are scored together.

Tables:
  1. recall at k per method, one block per tolerance
       strict@k  the true period is among the first k candidates
       ratio@k   also right when a candidate is the true period times a
                 small integer ratio (1/2, 2, 1/3, 3, 3/2, 2/3)
       day@k     also right when a candidate is a one-day sampling alias
  2. the same per class, at one tolerance
  3. how the first candidate relates to the true period (counts)
  4. timing: median and mean seconds per star, stars per second
  5. (with --fold) how tight the fold at the first candidate is, compared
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
