"""A fine period search around candidates: the best period of each star, checked against the catalogue.

    python -m period.fine CANDIDATES.parquet [MORE.parquet ...] --points POINTS.parquet --out OUT.csv

The candidates files come from the classical tools (period.run_points) and from our model (its latent
spectrum, experiments.eval.period_whole). A candidate is only as fine as the grid it came from. Here
every candidate is searched again on the light curve itself:

1. Seeds of a star: the catalogue period, its half and its double, the first ``--top`` candidates of
   every classical method and the first ``--top-model`` of the model. Seeds within 0.3 % are one seed.
2. Fine search of a seed: frequencies within ``--width`` (1 %) of it, with a step of 1 / (``--oversample``
   x the length of the light curve), so the true peak cannot fall between two trials.
3. The score of a frequency: a Fourier series with ``--harmonics`` terms is fitted to every band on its
   own (the bands share the period, not the shape), weighted by the reported errors. The score is the
   share of the weighted variance the fit explains, 1 - chi2 / chi2 of a constant per band.
4. The best frequency of a seed is moved off the grid with a parabola through three trials.
5. The star's period: the seed with the highest score. A multiple of the true period fits as well as
   the true period, so if a seed at 1/2 or 1/3 of the best one scores within ``--margin`` of it, the
   shorter one is taken.

The output has one row per star: the fine period and its score, the catalogue period searched the same
way, how the two relate (same, half, double, other), an error of the period from the width of the peak,
and how many methods have a first candidate within 1 % of the fine period (or of its half or double).

The period that enters the fit is never the catalogue period alone: when the catalogue is wrong, a seed
of a classical tool or of the model wins, and ``relation`` says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from period.io import read_candidates
from period.points import read_points


def chi2_curve(bands: dict, freq: np.ndarray, harmonics: int, device="cpu", chunk: int = 512) -> tuple[np.ndarray, float, int]:
    """chi2 of the per-band Fourier fit at every frequency, the chi2 of a constant per band, and the points used.

    A band with fewer than 2 x harmonics + 4 points only gets a constant (it adds the same to both).
    """
    import torch

    f = torch.as_tensor(freq, dtype=torch.float64, device=device)
    total = torch.zeros(len(freq), dtype=torch.float64, device=device)
    chi0, n_used = 0.0, 0
    t_ref = min(float(b[0][0]) for b in bands.values() if len(b[0]))
    k = torch.arange(1, harmonics + 1, dtype=torch.float64, device=device)
    eye = torch.eye(2 * harmonics + 1, dtype=torch.float64, device=device) * 1e-9
    for t, mag, err in bands.values():
        if len(t) < 2:
            continue
        w_np = 1.0 / np.maximum(np.asarray(err, dtype=np.float64), 1e-4) ** 2
        y_np = np.asarray(mag, dtype=np.float64)
        y_np = y_np - np.sum(w_np * y_np) / np.sum(w_np)
        c0 = float(np.sum(w_np * y_np * y_np))
        chi0 += c0
        n_used += len(t)
        if len(t) < 2 * harmonics + 4:
            total += c0
            continue
        tt = torch.as_tensor(np.asarray(t, dtype=np.float64) - t_ref, device=device)
        w, y = torch.as_tensor(w_np, device=device), torch.as_tensor(y_np, device=device)
        for a in range(0, len(freq), chunk):
            ph = 2 * np.pi * f[a : a + chunk, None, None] * tt[None, :, None] * k[None, None, :]  # [F, n, K]
            X = torch.cat([torch.ones_like(ph[..., :1]), ph.cos(), ph.sin()], dim=-1)  # [F, n, 2K+1]
            Xw = X * w[None, :, None]
            A = Xw.transpose(1, 2) @ X
            b = Xw.transpose(1, 2) @ y[None, :, None]
            scale = A.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None]
            x = torch.linalg.solve(A + eye * scale, b)
            total[a : a + chunk] += c0 - (b * x).sum((1, 2))
    return total.cpu().numpy(), chi0, n_used


def fine_search(bands: dict, period: float, span: float, width: float, oversample: float, harmonics: int, max_trials: int, device="cpu") -> dict:
    """The best period near ``period``: its score, the period moved off the grid, and its error."""
    f0 = 1.0 / period
    step = 1.0 / (oversample * max(span, 1.0))
    half = max(int(np.ceil(width * f0 / step)), 3)
    if 2 * half + 1 > max_trials:  # keep the width, make the step coarser (very short periods)
        half = max_trials // 2
        step = width * f0 / half
    freq = f0 + step * np.arange(-half, half + 1)
    freq = freq[freq > 0]
    chi2, chi0, n = chi2_curve(bands, freq, harmonics, device)
    i = int(np.argmin(chi2))
    f_best, c_best = float(freq[i]), float(chi2[i])
    sigma_f = float("nan")
    if 0 < i < len(freq) - 1:
        y0, y1, y2 = chi2[i - 1], chi2[i], chi2[i + 1]
        curv = (y0 - 2 * y1 + y2) / step**2
        if curv > 0:
            f_best = float(freq[i] - (y2 - y0) / (2 * step) / curv)
            c_best = float(y1 - (y2 - y0) ** 2 / (8 * (y0 - 2 * y1 + y2)))
            dof = max(n - (2 * harmonics + 1) * len(bands), 1)
            # chi2 rises by (reduced chi2) at one sigma: the reported errors are rescaled to the scatter
            sigma_f = float(np.sqrt(2 * max(c_best, 1e-12) / dof / curv))
    return {"period": 1.0 / f_best, "score": 1.0 - c_best / chi0 if chi0 > 0 else float("nan"), "period_err": sigma_f / f_best**2,
            "at_edge": bool(i == 0 or i == len(freq) - 1)}  # fmt: skip


def relation(p: float, p_ref: float, tol: float = 0.01) -> str:
    """How ``p`` relates to ``p_ref``: same, half, double, third, triple or other."""
    if not (np.isfinite(p) and np.isfinite(p_ref) and p > 0 and p_ref > 0):
        return "none"
    r = p / p_ref
    for name, v in (("same", 1.0), ("half", 0.5), ("double", 2.0), ("third", 1 / 3), ("triple", 3.0)):
        if abs(r / v - 1) < tol:
            return name
    return "other"


def choose(found: list[dict], margin: float) -> dict:
    """The seed with the highest score; a seed at 1/2 or 1/3 of it that scores within ``margin`` replaces it."""
    ok = [f for f in found if np.isfinite(f["score"])]
    if not ok:
        return {}
    best = max(ok, key=lambda f: f["score"])
    changed = True
    while changed:
        changed = False
        for f in ok:
            if relation(f["period"], best["period"]) in ("half", "third") and f["score"] >= best["score"] - margin:
                best, changed = f, True
                break
    return best


def star_seeds(p_cat: float, cands: dict, top: int, top_model: int) -> list[tuple[float, str]]:
    """(period, where it came from), without near-copies (0.3 %). The catalogue seeds come first."""
    seeds = [(p_cat, "catalogue"), (p_cat / 2, "catalogue/2"), (p_cat * 2, "catalogue*2")]
    for method, periods in cands.items():
        n = top_model if method.startswith("model") else top
        seeds += [(float(p), method) for p in periods[:n]]
    out: list[tuple[float, str]] = []
    for p, src in seeds:
        if not (np.isfinite(p) and p > 0):
            continue
        if any(abs(p / q - 1) < 0.003 for q, _ in out):
            continue
        out.append((p, src))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True, help="the CSV file to write (a JSON file with the settings is written next to it)")
    ap.add_argument("--n-obs", default=None, help="the N label of the points file to use (default: its only one, or 'whole')")
    ap.add_argument("--top", type=int, default=3, help="seeds per classical method")
    ap.add_argument("--top-model", type=int, default=5, help="seeds from each model file")
    ap.add_argument("--skip", default="prior,prior_class", help="methods that give no seeds (comma list)")
    ap.add_argument("--width", type=float, default=0.01, help="half width of the fine search, as a share of the frequency")
    ap.add_argument("--oversample", type=float, default=20.0)
    ap.add_argument("--harmonics", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.02, help="a shorter seed (1/2, 1/3) wins when its score is within this of the best")
    ap.add_argument("--max-trials", type=int, default=8001)
    ap.add_argument("--max-stars", type=int, default=None)
    ap.add_argument("--extra", default=None, help="a CSV with a column 'gaia' and more columns to copy into the output (for example source)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows, _ = read_points(a.points)
    labels = sorted({r.n_obs for r in rows})
    n_obs = a.n_obs or ("whole" if "whole" in labels else labels[-1])
    seen: set[str] = set()
    rows = [r for r in rows if r.n_obs == n_obs and not (r.gaia_id in seen or seen.add(r.gaia_id))][: a.max_stars]  # one row per star
    table = read_candidates(a.candidates)
    skip = set(a.skip.split(","))
    by_star: dict[str, dict] = {}
    for g, m, lab, per in zip(table["gaia_id"], table["method"], table["n_obs"], table["periods"]):
        if lab == n_obs and m not in skip:
            by_star.setdefault(str(g), {})[m] = [float(p) for p in per]
    methods = sorted({m for c in by_star.values() for m in c})
    extra, extra_cols = {}, []
    if a.extra:
        import csv

        with open(a.extra) as fh:
            for rec in csv.DictReader(fh):
                extra[str(rec["gaia"])] = rec
        extra_cols = [c for c in ("source", "split", "surveys", "gaia_dr3_ra", "gaia_dr3_dec") if extra and c in next(iter(extra.values()))]
    print(f"{len(rows)} stars, N = {n_obs}, methods {methods}, device {device}", flush=True)
    out = []
    for i, r in enumerate(rows):
        cands = by_star.get(r.gaia_id, {})
        seeds = star_seeds(r.period, cands, a.top, a.top_model)
        span = r.baseline
        found = []
        for p, src in seeds:
            res = fine_search(r.bands, p, span, a.width, a.oversample, a.harmonics, a.max_trials, device)
            found.append(dict(res, seed=p, seed_from=src))
        best = choose(found, a.margin)
        cat = found[0] if found and found[0]["seed_from"] == "catalogue" else {}
        firsts = {m: (c[0] if c else float("nan")) for m, c in cands.items()}
        p_fine = best.get("period", float("nan"))
        agree = [m for m, p in firsts.items() if relation(p, p_fine) == "same"]
        agree_h = [m for m, p in firsts.items() if relation(p, p_fine) in ("same", "half", "double")]
        alts = sorted((f for f in found if f is not best and np.isfinite(f["score"])), key=lambda f: -f["score"])[:3]
        row = {
            "gaia": r.gaia_id, "class_str": r.class_str, "n_points": r.n_points, "span_days": round(span, 2),
            "bands": "+".join(sorted(r.bands)), "period_catalogue": r.period, "period_fine": p_fine,
            "period_fine_err": best.get("period_err", float("nan")), "score_fine": best.get("score", float("nan")),
            "seed_from": best.get("seed_from", ""), "at_edge": best.get("at_edge", False),
            "relation_to_catalogue": relation(p_fine, r.period, 0.01),
            "fine_over_catalogue": p_fine / r.period if r.period > 0 else float("nan"),
            "period_catalogue_refined": cat.get("period", float("nan")), "score_catalogue": cat.get("score", float("nan")),
            "n_methods": len(firsts), "n_agree": len(agree), "n_agree_with_half_double": len(agree_h), "methods_agree": ",".join(agree),
        }  # fmt: skip
        for m in methods:
            row[f"first_{m}"] = firsts.get(m, float("nan"))
        for j in range(3):
            row[f"alt{j + 1}_period"] = alts[j]["period"] if j < len(alts) else float("nan")
            row[f"alt{j + 1}_score"] = alts[j]["score"] if j < len(alts) else float("nan")
        for c in extra_cols:
            row[c] = extra.get(r.gaia_id, {}).get(c, "")
        out.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} / {len(rows)}", flush=True)
    import csv

    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    rel = {}
    for row in out:
        rel[row["relation_to_catalogue"]] = rel.get(row["relation_to_catalogue"], 0) + 1
    note = dict(command=" ".join(sys.argv), points=a.points, candidates=a.candidates, n_obs=n_obs, stars=len(out), methods=methods,
                settings={k: getattr(a, k) for k in ("top", "top_model", "width", "oversample", "harmonics", "margin", "max_trials")},
                relation_to_catalogue=rel)  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps(note, indent=1))
    print(f"wrote {path}: {len(out)} stars; fine period against the catalogue: {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
