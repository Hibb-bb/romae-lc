"""What the input scaling does to the data, without any model (docs/PLAN.md, the scaling question).

    python -m period.scaling_check --dir experiments/results/period_windows --out period/results/scaling_check.json

It reads the points files of the sparse test (raw magnitudes; one 250-day window per star, thinned to N
points) and scales every band of a row in three ways, as ``src.data.normalize`` does or could:

- ``standard``  (y - median) / (1.4826 MAD): the scaling of the recipes. The amplitude is gone.
- ``asinh``     asinh((y - median) / 0.05 mag): --norm asinh.
- ``error``     (y - median) / median(reported error): one unit = one noise sigma. Not in the code yet.
- ``mag``       y - median: the reference with nothing lost and nothing bent.

Four checks:

1. ``periodogram``: the same Lomb-Scargle (no weights, so a plain Fourier sum as in the period layer; and
   with the scaled errors as weights) on the scaled values of each row. Hit rates of the first candidate
   by N. A scaling that bends the values costs hits here.
2. ``surveys``: stars with a light curve in two surveys. Each is folded at the catalogue period and the
   size of the folded curve (the spread of the phase-bin means) is taken in scaled units. The log ratio
   of the two sizes should be 0 with small scatter if the same star looks the same in both surveys.
3. ``noise share``: the scatter the standard scaling divides by, over the typical reported error. Near 1
   means the star's scatter is noise, and the scaling blows the noise up to size 1.
4. ``tails``: how large the scaled values get (share of points beyond 5 and 10, the 99.9th percentile).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from period.metrics import ratio_match
from period.points import merge_bands, read_points

SCALINGS = ("standard", "asinh", "error", "mag")
SOFT = 0.05


def scale_band(y, err, kind: str, soft: float = SOFT):
    """One band scaled: the values and the errors in the new unit."""
    y, err = np.asarray(y, dtype=np.float64), np.asarray(err, dtype=np.float64)
    d = y - np.median(y)
    if kind == "mag":
        return d, err
    if kind == "asinh":
        x = d / soft
        return np.arcsinh(x), err / (soft * np.sqrt(1.0 + x * x))
    if kind == "standard":
        width = 1.4826 * float(np.median(np.abs(d)))
        if width <= 1e-6:
            width = float(y.std())
        if width <= 1e-6:
            width = 1.0
    elif kind == "error":
        width = float(np.median(err))
        if not width > 1e-6:
            width = 1.0
    else:
        raise ValueError(kind)
    return d / width, err / width


def scale_row(bands: dict, kind: str) -> dict:
    return {b: (t, *scale_band(y, e, kind)) for b, (t, y, e) in bands.items() if len(t)}


def main_band(bands: dict) -> str:
    return max(bands, key=lambda b: len(bands[b][0]))


def spread(v) -> float:
    """A robust size: the 95th minus the 5th percentile."""
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if len(v) else float("nan")


# ---------------------------------------------------------------- 1. the periodogram on the scaled values
def periodogram_check(rows, ns, max_rows=None, backend="cpu") -> list[dict]:
    from period.grid import frequency_grid
    from period.methods import run_method

    out = []
    for n in ns:
        sel = [r for r in rows if r.n_obs == n][:max_rows]
        if not sel:
            continue
        p_true = np.array([r.period for r in sel])
        amp = np.array([spread(r.bands[main_band(r.bands)][1]) for r in sel])
        cut = np.nanpercentile(amp, [100 / 3, 200 / 3])
        third = np.digitize(amp, cut)  # 0 small, 1 middle, 2 large amplitude
        for kind in SCALINGS:
            for weights in ("none", "errors"):
                first = np.full(len(sel), np.nan)
                for i, r in enumerate(sel):
                    b = scale_row(r.bands, kind)
                    if weights == "none":  # the same weight for every point: a plain Fourier sum
                        b = {k: (t, y, np.ones_like(y)) for k, (t, y, _) in b.items()}
                    b = merge_bands(b)
                    if r.baseline <= 0:
                        continue
                    res = run_method("nifty_ls", b, frequency_grid(r.baseline), k=1, backend=backend)
                    if res.ok and len(res.periods):
                        first[i] = res.periods[0]
                code = ratio_match(first, p_true, 0.01)
                row = {"N": n, "scaling": kind, "weights": weights, "n": len(sel), "exact": float(np.mean(code == 1)),
                       "ratio": float(np.mean(code > 0))}  # fmt: skip
                for j, name in enumerate(("small", "middle", "large")):
                    row[f"ratio_{name}_amp"] = float(np.mean(code[third == j] > 0))
                out.append(row)
                print(f"  LS N={n:>4} {kind:<9} weights={weights:<6} exact {row['exact']:.3f} ratio {row['ratio']:.3f}  "
                      f"by amplitude {row['ratio_small_amp']:.3f} {row['ratio_middle_amp']:.3f} {row['ratio_large_amp']:.3f}", flush=True)  # fmt: skip
    return out


# ---------------------------------------------------------------- 2. the same star in two surveys
def folded_size(t, v, period: float, bins: int = 8, min_per_bin: int = 3) -> float:
    """The spread of the phase-bin means: the size of the periodic part, with most of the noise averaged out."""
    ph = (np.asarray(t, dtype=np.float64) / period) % 1.0
    idx = np.minimum((ph * bins).astype(int), bins - 1)
    means = [v[idx == k].mean() for k in range(bins) if (idx == k).sum() >= min_per_bin]
    return float(np.max(means) - np.min(means)) if len(means) >= bins - 2 else float("nan")


def survey_check(by_survey: dict, min_points: int = 40, p_max: float = 50.0) -> list[dict]:
    out = []
    names = list(by_survey)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ra, rb = by_survey[a], by_survey[b]
            ids = sorted(set(ra) & set(rb))
            sizes = {k: [] for k in SCALINGS}
            noise = []
            for g in ids:
                x, y = ra[g], rb[g]
                bx, by = main_band(x.bands), main_band(y.bands)
                (tx, vx, ex), (ty, vy, ey) = x.bands[bx], y.bands[by]
                if min(len(tx), len(ty)) < min_points or not 0 < x.period < p_max:
                    continue
                pair = {}
                for k in SCALINGS:
                    sx = folded_size(tx, scale_band(vx, ex, k)[0], x.period)
                    sy = folded_size(ty, scale_band(vy, ey, k)[0], x.period)
                    pair[k] = (sx, sy)
                if all(np.isfinite(v).all() and min(v) > 0 for v in pair.values()):
                    for k in SCALINGS:
                        sizes[k].append(pair[k])
                    noise.append(np.median(ey) / np.median(ex))
            row = {"pair": f"{a} / {b}", "stars_shared": len(ids), "stars_used": len(noise),
                   "median_noise_ratio": float(np.median(noise)) if noise else float("nan")}  # fmt: skip
            for k in SCALINGS:
                s = np.array(sizes[k]).reshape(-1, 2)
                lr = np.log2(s[:, 1] / s[:, 0]) if len(s) else np.array([np.nan])
                row[f"{k}_median_log2_ratio"] = float(np.median(lr))
                row[f"{k}_scatter_log2_ratio"] = float(1.4826 * np.median(np.abs(lr - np.median(lr))))
                row[f"{k}_share_within_factor_1.5"] = float(np.mean(np.abs(lr) < np.log2(1.5)))
            out.append(row)
    return out


# ---------------------------------------------------------------- 3 and 4. the noise share and the tails
def noise_and_tails(rows, survey: str) -> tuple[list[dict], list[dict]]:
    by_class: dict[str, list] = {}
    for r in rows:
        by_class.setdefault(r.superclass_str or r.class_str or "?", []).append(r)
    by_class = {"all": rows, **{c: v for c, v in sorted(by_class.items(), key=lambda kv: -len(kv[1])) if len(v) >= 20}}
    noise, tails = [], []
    for c, sel in by_class.items():
        ratio = []
        vals = {k: [] for k in SCALINGS if k != "mag"}
        for r in sel:
            t, y, e = r.bands[main_band(r.bands)]
            if len(t) < 8:
                continue
            d = y - np.median(y)
            ratio.append(1.4826 * np.median(np.abs(d)) / max(float(np.median(e)), 1e-6))
            for k in vals:
                vals[k].append(np.abs(scale_band(y, e, k)[0]))
        ratio = np.array(ratio)
        noise.append({"survey": survey, "class": c, "stars": int(len(ratio)), "median_scatter_over_error": float(np.median(ratio)),
                      "share_below_1.5": float(np.mean(ratio < 1.5)), "share_below_3": float(np.mean(ratio < 3)),
                      "share_above_10": float(np.mean(ratio > 10))})  # fmt: skip
        for k, v in vals.items():
            v = np.concatenate(v)
            star_max = np.array([x.max() for x in vals[k]])
            tails.append({"survey": survey, "class": c, "scaling": k, "p99.9": float(np.percentile(v, 99.9)), "max": float(v.max()),
                          "share_points_above_5": float(np.mean(v > 5)), "share_points_above_10": float(np.mean(v > 10)),
                          "share_stars_with_a_point_above_10": float(np.mean(star_max > 10))})  # fmt: skip
    return noise, tails


def show(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    if not rows:
        return
    keys = list(rows[0])
    print("  ".join(f"{k[:28]:>12}" if not isinstance(rows[0][k], str) else f"{k:<16}" for k in keys))
    for r in rows:
        print("  ".join(f"{r[k]:<16}" if isinstance(r[k], str) else f"{r[k]:>12.3f}" if isinstance(r[k], float) else f"{r[k]:>12}" for k in keys))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="experiments/results/period_windows")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--surveys", nargs="+", default=["ZTF", "ASASSN", "CSS"])
    ap.add_argument("--ns", nargs="+", default=["16", "32", "64", "all"], help="the N of the periodogram check")
    ap.add_argument("--ls-survey", default="ZTF")
    ap.add_argument("--max-rows", type=int, default=None, help="rows per N in the periodogram check (a quick try)")
    ap.add_argument("--skip-ls", action="store_true", help="only the checks that need no periodogram")
    ap.add_argument("--out", default="period/results/scaling_check.json")
    a = ap.parse_args(argv)
    result: dict = {"command": " ".join(sys.argv), "scalings": list(SCALINGS), "soft": SOFT, "noise_share": [], "tails": []}
    whole, every = {}, {}
    for s in a.surveys:
        path = Path(a.dir) / f"points_{a.split}_{s}.parquet"
        rows, _ = read_points(path)
        every[s] = rows
        whole[s] = {r.gaia_id: r for r in rows if r.n_obs == "all" and r.bands}
        print(f"{s}: {len(rows)} rows, {len(whole[s])} stars ({path})", flush=True)
        n, t = noise_and_tails(list(whole[s].values()), s)
        result["noise_share"] += n
        result["tails"] += t
    result["surveys"] = survey_check(whole)
    show("2. the same star in two surveys: log2 of (size in the second survey / size in the first), folded curve", result["surveys"])
    show("3. the scatter the standard scaling divides by, over the typical reported error", result["noise_share"])
    show("4. tails of the scaled values (main band, absolute values)", result["tails"])
    if not a.skip_ls:
        print("\n1. Lomb-Scargle on the scaled values (1 % tolerance, first candidate)", flush=True)
        result["periodogram"] = periodogram_check(every[a.ls_survey], a.ns, a.max_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
