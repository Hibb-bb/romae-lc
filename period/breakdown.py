"""First-candidate recall against the properties of the star, after Graham et al. 2013 (MNRAS 434, 3423).

    python -m period.breakdown CANDIDATES.parquet [MORE.parquet ...] --points POINTS.parquet [--n-obs all]

For the rows of one N label it prints, per method, the share of stars whose first candidate is right
(strict / with integer ratios such as half and double), in bins of

  magnitude    the median magnitude of the row's points (bright to faint)
  period       the catalogue period
  amplitude    the robust scatter of the magnitudes, 1.4826 x MAD, median over the bands
  S/N          amplitude / median reported error
  points       the number of points of the row

and by class: the hit rates per class, the rank correlation of S/N with a right first candidate (all stars
and per class), and the hit rates in the low, middle and high third of S/N inside every class with at
least 90 stars.

The bins hold equal numbers of stars. It also prints where the first candidate lands (the true period,
half, double, another ratio, a one-day alias, nothing), which is the histogram of found / true period in
words. No new periodograms are run: only the candidates files and the points file are read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from period import metrics
from period.io import read_candidates
from period.points import n_obs_key, read_points

PROPS = ("magnitude", "period", "amplitude", "S/N", "points")


def star_properties(row) -> dict:
    """The properties of one row of the points file."""
    mags, amps, errs = [], [], []
    for t, mag, err in row.bands.values():
        if len(mag) == 0:
            continue
        mags.append(np.asarray(mag, dtype=np.float64))
        errs.append(np.asarray(err, dtype=np.float64))
        if len(mag) >= 5:
            amps.append(1.4826 * float(np.median(np.abs(mag - np.median(mag)))))
    mag_all = np.concatenate(mags) if mags else np.array([np.nan])
    err_med = float(np.median(np.concatenate(errs))) if errs else float("nan")
    amp = float(np.median(amps)) if amps else float("nan")
    return {"magnitude": float(np.median(mag_all)), "period": float(row.period), "amplitude": amp,
            "S/N": amp / err_med if err_med > 0 else float("nan"), "points": float(row.n_points)}  # fmt: skip


def bin_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Edges of ``n_bins`` bins with equal numbers of the finite values (fewer when values repeat)."""
    x = x[np.isfinite(x)]
    return np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties get their mean rank."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(1, len(x) + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, r)
    return (sums / counts)[inv]


def spearman(x: np.ndarray, hit: np.ndarray) -> float:
    """Rank correlation of a property with being right (1 or 0). NaN with fewer than 10 stars or no spread."""
    ok = np.isfinite(x)
    x, hit = x[ok], hit[ok].astype(np.float64)
    if len(x) < 10 or hit.min() == hit.max() or x.min() == x.max():
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(hit))[0, 1])


def label(lo: float, hi: float) -> str:
    return f"{lo:.3g}-{hi:.3g}"


def breakdown(table: dict, props: dict, n_obs: str, tol: float, n_bins: int, methods=None, min_class: int = 30) -> dict:
    """``{property: [{"bin", "n", method: (strict, ratio), ...}]}`` and the relations of the first candidate."""
    method = np.asarray(table["method"], dtype=object)
    lab = np.asarray(table["n_obs"], dtype=object)
    gid = np.asarray(table["gaia_id"], dtype=object)
    p_true = np.asarray(table["period_true"], dtype=np.float64)
    first = np.array([p[0] if len(p) else np.nan for p in table["periods"]], dtype=np.float64)
    use = lab == n_obs
    names = [m for m in dict.fromkeys(method[use]) if methods is None or m in methods]
    code = metrics.ratio_match(first, p_true, tol)
    strict, ratio = code == 1, code >= 1
    out: dict = {"bins": {}, "relations": []}
    for prop in PROPS:
        x = np.array([props.get(g, {}).get(prop, np.nan) for g in gid], dtype=np.float64)
        edges = bin_edges(x[use], n_bins)
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inb = use & (x >= lo) & ((x < hi) if hi < edges[-1] else (x <= hi))
            row = {"bin": label(lo, hi), "n": int(len(set(gid[inb])))}
            for m in names:
                k = inb & (method == m)
                row[m] = (float(strict[k].mean()), float(ratio[k].mean())) if k.any() else (float("nan"), float("nan"))
            rows.append(row)
        out["bins"][prop] = rows
    for m in names:
        k = use & (method == m)
        rel = metrics.top1_relations([table["periods"][i] for i in np.flatnonzero(k)], p_true[k], tol)
        n = max(1, sum(rel.values()))
        other = sum(v for key, v in rel.items() if key not in ("P", "P/2", "2P", "day", "none", "missing"))
        out["relations"].append({"method": m, "true": rel.get("P", 0) / n, "half": rel.get("P/2", 0) / n, "double": rel.get("2P", 0) / n,
                                 "other ratio": other / n, "one-day alias": rel.get("day", 0) / n,
                                 "nothing": (rel.get("none", 0) + rel.get("missing", 0)) / n})  # fmt: skip
    # per class: the hit rates, and the rank correlation of S/N with a right first candidate
    cls = np.asarray(table["superclass_str"], dtype=object)
    snr = np.array([props.get(g, {}).get("S/N", np.nan) for g in gid], dtype=np.float64)
    out["classes"], out["snr_corr"], out["snr_by_class"] = [], [], {}
    order = [c for c, _ in sorted(((c, int((use & (cls == c)).sum())) for c in set(cls[use])), key=lambda cn: -cn[1])]
    for c in ["all"] + order:
        inc = use if c == "all" else use & (cls == c)
        row = {"class": c, "n": int(len(set(gid[inc])))}
        cor = {"class": c, "n": row["n"], "median S/N": float(np.nanmedian(snr[inc])) if inc.any() else float("nan")}
        for m in names:
            k = inc & (method == m)
            row[m] = (float(strict[k].mean()), float(ratio[k].mean())) if k.any() else (float("nan"), float("nan"))
            cor[m] = spearman(snr[k], strict[k])
        if c != "all":
            out["classes"].append(row)
        out["snr_corr"].append(cor)
        if c != "all" and row["n"] >= 3 * min_class:  # low, middle and high S/N inside the class
            edges, rows = bin_edges(snr[inc], 3), []
            for lo, hi in zip(edges[:-1], edges[1:]):
                inb = inc & (snr >= lo) & ((snr < hi) if hi < edges[-1] else (snr <= hi))
                r3 = {"bin": label(lo, hi), "n": int(len(set(gid[inb])))}
                for m in names:
                    k = inb & (method == m)
                    r3[m] = (float(strict[k].mean()), float(ratio[k].mean())) if k.any() else (float("nan"), float("nan"))
                rows.append(r3)
            out["snr_by_class"][c] = rows
    out["methods"] = names
    return out


def show(res: dict, tol: float, n_obs: str) -> None:
    names = res["methods"]
    width = max(9, *(len(m) for m in names)) + 2
    for prop, rows in res["bins"].items():
        print(f"\nFirst candidate against {prop} (N = {n_obs}, tolerance {tol:.1%}): strict / with ratios")
        print(f"{'bin':16s}{'stars':>7s}" + "".join(f"{m:>{width}s}" for m in names))
        for r in rows:
            print(f"{r['bin']:16s}{r['n']:7d}" + "".join(f"{f'{r[m][0]:.2f}/{r[m][1]:.2f}':>{width}s}" for m in names))
    cell = lambda v: f"{v[0]:.2f}/{v[1]:.2f}"  # noqa: E731
    print(f"\nFirst candidate by class (N = {n_obs}, tolerance {tol:.1%}): strict / with ratios")
    print(f"{'class':16s}{'stars':>7s}" + "".join(f"{m:>{width}s}" for m in names))
    for r in res["classes"]:
        print(f"{r['class']:16s}{r['n']:7d}" + "".join(f"{cell(r[m]):>{width}s}" for m in names))
    print(f"\nRank correlation of S/N with a right first candidate (strict; + = brighter signal, more often right)")
    print(f"{'class':10s}{'stars':>7s}{'med S/N':>9s}" + "".join(f"{m:>{width}s}" for m in names))
    for r in res["snr_corr"]:
        print(f"{r['class']:10s}{r['n']:7d}{r['median S/N']:9.1f}" + "".join(f"{r[m]:>{width}.2f}" for m in names))
    for c, rows in res["snr_by_class"].items():
        print(f"\n{c}: first candidate against S/N (low, middle, high third): strict / with ratios")
        print(f"{'bin':16s}{'stars':>7s}" + "".join(f"{m:>{width}s}" for m in names))
        for r in rows:
            print(f"{r['bin']:16s}{r['n']:7d}" + "".join(f"{cell(r[m]):>{width}s}" for m in names))
    print(f"\nWhere the first candidate lands (N = {n_obs}, tolerance {tol:.1%}; shares of the stars)")
    print(metrics.format_table(res["relations"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--points", required=True)
    ap.add_argument("--n-obs", default=None, help="the N label to use (default: the last one of the points file, 'all' or 'whole')")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--methods", default=None, help="comma list of the methods to show (default: all)")
    ap.add_argument("--out", default=None, help="write the numbers to this JSON file")
    a = ap.parse_args(argv)
    rows, _ = read_points(a.points)
    labels = sorted({r.n_obs for r in rows}, key=n_obs_key)
    n_obs = a.n_obs or labels[-1]
    if n_obs not in labels:
        ap.error(f"--n-obs {n_obs!r} is not in the points file (it has {labels})")
    props = {r.gaia_id: star_properties(r) for r in rows if r.n_obs == n_obs}
    table = read_candidates(a.candidates)
    res = breakdown(table, props, n_obs, a.tol, a.bins, None if a.methods is None else a.methods.split(","))
    show(res, a.tol, n_obs)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(res, n_obs=n_obs, tol=a.tol, points=a.points, command=" ".join(sys.argv)), indent=1))
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
