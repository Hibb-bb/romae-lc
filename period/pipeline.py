"""The pipeline numbers: a short list of candidates, then a fine search on the light curve.

    python -m period.pipeline CANDIDATES.parquet [MORE.parquet ...] --points POINTS.parquet --out OUT.json

For every method of the candidates files (our model and the classical tools), and for every star:

- ``first``         the first candidate as it is (no fine search): the number of the earlier tables.
- ``first+fine``    the first candidate after the fine search around it (period.fine.fine_search).
- ``top-k+fit``     the first ``--top`` candidates, each after the fine search; the one whose Fourier fit
                    explains the most variance.
- ``top-k+fit/short`` the same, but a candidate at 1/2 or 1/3 of the winner that fits within ``--margin``
                    of it replaces it (the rule of period.fine.choose).

The catalogue period gives no seed here: this is what a user without a catalogue gets. It is searched
too, but only as a reference (``period_catalogue_refined``: the catalogue period moved to the nearest
best fit on this light curve).

Scores, each exact and with the integer ratios of period.metrics allowed:

- relative tolerances (``--tols``, default 1 % and 0.1 %) against the catalogue period;
- the tolerance of Graham et al. 2013, ``|P - P_ref| / P_ref <= dphi * P_ref / T`` with T the length of
  the light curve (the fold drifts by at most dphi cycles), for ``--dphi`` (default 100/27, 10/27, 1/27),
  against the REFINED catalogue period. The catalogue period itself is not that exact.

The time is the seconds of the fine search per star, by the number of seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from period.fine import choose, fine_search
from period.io import read_candidates
from period.metrics import RATIOS, ratio_match
from period.points import read_points

VARIANTS = ("first", "first+fine", "top-k+fit", "top-k+fit/short")


def unique_seeds(periods, k: int) -> list[float]:
    """The first ``k`` usable candidates, without near-copies (0.3 %)."""
    out: list[float] = []
    for p in periods:
        p = float(p)
        if not (np.isfinite(p) and p > 0) or any(abs(p / q - 1) < 0.003 for q in out):
            continue
        out.append(p)
        if len(out) == k:
            break
    return out


def graham_match(p, p_ref, span, dphi: float, ratios=()) -> np.ndarray:
    """``|p - r * p_ref| / (r * p_ref) <= dphi * r * p_ref / span`` for r = 1, or for r = 1 and every ratio."""
    p, p_ref, span = (np.asarray(x, dtype=np.float64) for x in (p, p_ref, span))
    ok = np.zeros(np.broadcast(p, p_ref).shape, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for num, den in ((1, 1), *ratios):
            q = p_ref * (num / den)
            ok |= np.abs(p - q) / q <= dphi * q / span
    return ok & np.isfinite(p) & np.isfinite(p_ref) & (span > 0)


def score_rows(found: dict, p_cat, p_ref, span, tols, dphis, classes=None) -> list[dict]:
    """One row per (method, variant): the share of stars matched under every tolerance."""
    rows = []
    for (method, variant), p in found.items():
        p = np.asarray(p, dtype=np.float64)
        row = {"method": method, "variant": variant, "n": int(len(p)), "found": int(np.isfinite(p).sum())}
        for tol in tols:
            code = ratio_match(p, p_cat, tol)
            row[f"exact@{tol:g}"] = float(np.mean(code == 1))
            row[f"ratio@{tol:g}"] = float(np.mean(code > 0))
        for d in dphis:
            row[f"exact@dphi{d:.3g}"] = float(np.mean(graham_match(p, p_ref, span, d)))
            row[f"ratio@dphi{d:.3g}"] = float(np.mean(graham_match(p, p_ref, span, d, RATIOS)))
        if classes is not None:
            for c in sorted(set(classes)):
                m = np.asarray(classes) == c
                row[f"class:{c}"] = [int(m.sum()), float(np.mean(ratio_match(p[m], np.asarray(p_cat)[m], tols[0]) == 1))]
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True, help="the JSON file to write (a CSV with one row per star is written next to it)")
    ap.add_argument("--n-obs", default=None)
    ap.add_argument("--methods", default=None, help="comma list of the methods to use (default: all but --skip)")
    ap.add_argument("--skip", default="prior,prior_class")
    ap.add_argument("--top", type=int, default=5, help="candidates per method that get a fine search")
    ap.add_argument("--tols", type=float, nargs="+", default=[0.01, 0.001])
    ap.add_argument("--dphi", type=float, nargs="+", default=[100 / 27, 10 / 27, 1 / 27])
    ap.add_argument("--width", type=float, default=0.01)
    ap.add_argument("--oversample", type=float, default=20.0)
    ap.add_argument("--harmonics", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--max-trials", type=int, default=8001)
    ap.add_argument("--max-stars", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows, _ = read_points(a.points)
    labels = sorted({r.n_obs for r in rows})
    n_obs = a.n_obs or ("whole" if "whole" in labels else labels[-1])
    seen: set[str] = set()
    rows = [r for r in rows if r.n_obs == n_obs and not (r.gaia_id in seen or seen.add(r.gaia_id))][: a.max_stars]
    table = read_candidates(a.candidates)
    skip = set(a.skip.split(","))
    want = set(a.methods.split(",")) if a.methods else None
    by_star: dict[str, dict] = {}
    for g, m, lab, per in zip(table["gaia_id"], table["method"], table["n_obs"], table["periods"]):
        if lab == n_obs and m not in skip and (want is None or m in want):
            by_star.setdefault(str(g), {})[m] = [float(p) for p in per]
    methods = sorted({m for c in by_star.values() for m in c})
    print(f"{len(rows)} stars, N = {n_obs}, methods {methods}, top {a.top}, device {device}", flush=True)

    def search(r, p):
        return fine_search(r.bands, p, r.baseline, a.width, a.oversample, a.harmonics, a.max_trials, device)

    nan = float("nan")
    found = {(m, v): [] for m in methods for v in VARIANTS}
    p_ref, seconds, n_seeds, out = [], {m: 0.0 for m in methods}, {m: 0 for m in methods}, []
    for i, r in enumerate(rows):
        ref = search(r, r.period) if np.isfinite(r.period) and r.period > 0 else {}
        p_ref.append(ref.get("period", nan))
        rec = {"gaia": r.gaia_id, "class_str": r.class_str, "n_points": r.n_points, "span_days": round(r.baseline, 2),
               "period_catalogue": r.period, "period_catalogue_refined": p_ref[-1], "score_catalogue": ref.get("score", nan)}  # fmt: skip
        for m in methods:
            seeds = unique_seeds(by_star.get(r.gaia_id, {}).get(m, []), a.top)
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = [dict(search(r, p), seed=p) for p in seeds]
            if device != "cpu":
                torch.cuda.synchronize()
            seconds[m] += time.perf_counter() - t0
            n_seeds[m] += len(seeds)
            ok = [f for f in res if np.isfinite(f["score"])]
            vals = {
                "first": seeds[0] if seeds else nan,
                "first+fine": res[0]["period"] if res else nan,
                "top-k+fit": max(ok, key=lambda f: f["score"])["period"] if ok else nan,
                "top-k+fit/short": choose(res, a.margin).get("period", nan),
            }
            for v in VARIANTS:
                found[(m, v)].append(vals[v])
                rec[f"{m}|{v}"] = vals[v]
        out.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} / {len(rows)}", flush=True)

    p_cat = np.array([r.period for r in rows], dtype=np.float64)
    span = np.array([r.baseline for r in rows], dtype=np.float64)
    classes = [r.class_str for r in rows]
    table_rows = score_rows(found, p_cat, np.array(p_ref), span, a.tols, a.dphi, classes)
    n = max(len(rows), 1)
    timing = [{"method": m, "fine_s_per_star": seconds[m] / n, "seeds_per_star": n_seeds[m] / n,
               "fine_s_per_seed": seconds[m] / max(n_seeds[m], 1)} for m in methods]  # fmt: skip
    keys = [k for k in table_rows[0] if not k.startswith("class:") and k not in ("method", "variant", "n", "found")]
    print(f"{'method':<24}{'variant':<18}" + "".join(f"{k:>16}" for k in keys))
    for row in table_rows:
        print(f"{row['method']:<24}{row['variant']:<18}" + "".join(f"{row[k]:>16.3f}" for k in keys))
    for t in timing:
        print(f"time  {t['method']:<24} fine search {t['fine_s_per_star'] * 1e3:.1f} ms per star ({t['seeds_per_star']:.1f} seeds)")
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    note = dict(command=" ".join(sys.argv), points=a.points, candidates=a.candidates, n_obs=n_obs, stars=len(rows), methods=methods,
                device=device, settings={k: getattr(a, k) for k in ("top", "tols", "dphi", "width", "oversample", "harmonics", "margin", "max_trials")},
                catalogue_refined_same=float(np.mean(ratio_match(np.array(p_ref), p_cat, 0.01) == 1)),
                rows=table_rows, timing=timing)  # fmt: skip
    path.write_text(json.dumps(note, indent=1))
    with open(path.with_suffix(".csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f"wrote {path} and {path.with_suffix('.csv')}: {len(rows)} stars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
