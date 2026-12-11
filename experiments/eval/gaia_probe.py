"""What does the latent of a star know? Linear reads against the Gaia DR3 variability tables.

The star vector is the mean of the star's valid window latents (``latents.pt`` of
:mod:`experiments.eval.encode`). For every Gaia quantity a ridge regression is fitted on the TRAIN
stars that have it and scored on the VALIDATION stars (R^2). Three reads per quantity:

- ``latent``: the star vector;
- ``period+class``: log10 of the catalogue period, its square, and the class as one-hot. The reference:
  what somebody knows who has only the catalogue row;
- ``both``: the two together. ``both`` above ``period+class`` = the latent holds something that the
  period and the class do not give.

A phase difference (phi21, phi31) is an angle: its cosine and sine are read and the mean R^2 is given.
A category (the pulsation mode) is read with a logistic regression and scored by balanced accuracy.
The Gaia tables are labels for this evaluation only. Nothing of them enters a model.

    python -m experiments.eval.gaia_probe --latents /work/hdd/bfrf/hibb/latents/enc_ln2.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from experiments.period_probe import pool_latents

GAIA = Path("/work/hdd/bfrf/hibb/gaia_vari")
ALPHAS = np.logspace(-2, 4, 13)

#: (table, name, column or function of the table, kind): kind is "real", "angle" or "class"
TARGETS = [
    ("vari_rrlyrae", "RR: amplitude in G", "peak_to_peak_g", "real"),
    ("vari_rrlyrae", "RR: R21", "r21_g", "real"),
    ("vari_rrlyrae", "RR: R31", "r31_g", "real"),
    ("vari_rrlyrae", "RR: phi21", "phi21_g", "angle"),
    ("vari_rrlyrae", "RR: phi31", "phi31_g", "angle"),
    ("vari_rrlyrae", "RR: metallicity (Gaia, from P and phi31)", "metallicity", "real"),
    ("vari_rrlyrae", "RR: mode (RRab, RRc, RRd)", "best_classification", "class"),
    ("vari_cepheid", "Cep: amplitude in G", "peak_to_peak_g", "real"),
    ("vari_cepheid", "Cep: R21", "r21_g", "real"),
    ("vari_cepheid", "Cep: phi21", "phi21_g", "angle"),
    ("vari_cepheid", "Cep: type (DCEP, T2CEP, ACEP)", "type_best_classification", "class"),
    ("vari_cepheid", "Cep: mode", "mode_best_classification", "class"),
    ("vari_eclipsing_binary", "ECL: depth of the deeper eclipse", "derived_primary_ecl_depth", "real"),
    ("vari_eclipsing_binary", "ECL: depth of the other eclipse", "derived_secondary_ecl_depth", "real"),
    ("vari_eclipsing_binary", "ECL: depth ratio", lambda d: d.derived_secondary_ecl_depth / d.derived_primary_ecl_depth, "real"),
    ("vari_eclipsing_binary", "ECL: width of the deeper eclipse (phase)", "derived_primary_ecl_duration", "real"),
    ("vari_eclipsing_binary", "ECL: phase gap between the eclipses", lambda d: (d.derived_secondary_ecl_phase - d.derived_primary_ecl_phase) % 1.0 * 2 * np.pi, "angle"),
    ("vari_summary", "all: range in G", "range_mag_g_fov", "real"),
    ("vari_summary", "all: scatter in G", "std_dev_mag_g_fov", "real"),
    ("vari_summary", "all: skewness in G", "skewness_mag_g_fov", "real"),
    ("gaia_source", "all: colour BP-RP", "bp_rp", "real"),
    ("gaia_source", "all: mean G brightness", "phot_g_mean_mag", "real"),
    ("gaia_source", "all: true brightness M_G (parallax better than 20 %)", "abs_g", "real"),
    ("gaia_source", "all: temperature (Gaia)", "teff_gspphot", "real"),
    ("gaia_source", "all: surface gravity (Gaia)", "logg_gspphot", "real"),
    ("gaia_source", "all: metallicity (Gaia, from the spectrum)", "mh_gspphot", "real"),
]


def star_table(cache: dict, split: str, min_tokens: int) -> tuple[np.ndarray, pd.DataFrame]:
    pooled = pool_latents(cache, split, min_tokens)
    obj = cache["objects"][split]
    keep = pooled["keep"]
    df = pd.DataFrame(
        dict(
            source_id=np.array([int(g) for g in obj["gaia_id"]], dtype=np.int64)[keep],
            period=np.asarray(obj["period"], dtype=np.float64)[keep],
            fine=np.asarray(obj["fine"])[keep],
        )
    )
    return pooled["mean"].astype(np.float64), df


def reference(df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    lp = np.log10(np.clip(df.period.to_numpy(), 1e-3, None))
    lp = np.where(np.isfinite(lp), lp, 0.0)
    onehot = (df.fine.to_numpy()[:, None] == np.array(classes)[None]).astype(np.float64)
    return np.column_stack([lp, lp**2, onehot])


def fit_real(xa, ya, xb, yb) -> float:
    sc = StandardScaler().fit(xa)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(xa), ya)
    return float(r2_score(yb, m.predict(sc.transform(xb))))


def fit_class(xa, ya, xb, yb) -> float:
    sc = StandardScaler().fit(xa)
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(xa), ya)
    return float(balanced_accuracy_score(yb, m.predict(sc.transform(xb))))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True)
    p.add_argument("--out", default=None, help="default experiments/results/gaia_probe/<name>.json")
    p.add_argument("--min-stars", type=int, default=40, help="skip a quantity with fewer validation stars")
    args = p.parse_args()
    cache = torch.load(args.latents, map_location="cpu", weights_only=False)
    min_tokens = int(cache["meta"]["min_tokens"])
    za, da = star_table(cache, "train", min_tokens)
    zb, db = star_table(cache, "validation", min_tokens)
    classes = sorted(set(da.fine) | set(db.fine))
    ra, rb = reference(da, classes), reference(db, classes)
    print(f"{len(da)} train and {len(db)} validation stars, latent width {za.shape[1]}")
    tables = {}
    rows = []
    for table, name, col, kind in TARGETS:
        if table not in tables:
            t = pd.read_parquet(GAIA / f"{table}.parquet").drop_duplicates("source_id")
            if table == "gaia_source":
                good = (t.parallax > 0) & (t.parallax_error / t.parallax < 0.2)
                t["abs_g"] = np.where(good, t.phot_g_mean_mag + 5 * np.log10(t.parallax.clip(lower=1e-6) / 100.0), np.nan)
            tables[table] = t.set_index("source_id")
        t = tables[table]
        y_all = col(t) if callable(col) else t[col]
        ya, yb = y_all.reindex(da.source_id).to_numpy(), y_all.reindex(db.source_id).to_numpy()
        if kind == "class":
            oka, okb = pd.notna(ya), pd.notna(yb)
            common = [c for c in set(ya[oka]) if (ya[oka] == c).sum() >= 10 and (yb[okb] == c).sum() >= 3]
            oka &= np.isin(ya, common)
            okb &= np.isin(yb, common)
        else:
            ya, yb = ya.astype(np.float64), yb.astype(np.float64)
            oka, okb = np.isfinite(ya), np.isfinite(yb)
        if okb.sum() < args.min_stars or oka.sum() < 5 * args.min_stars:
            print(f"skip {name}: {int(oka.sum())} train, {int(okb.sum())} validation stars")
            continue
        feats = {"latent": (za, zb), "period+class": (ra, rb), "both": (np.hstack([za, ra]), np.hstack([zb, rb]))}
        row = dict(quantity=name, kind=kind, n_train=int(oka.sum()), n_val=int(okb.sum()))
        for key, (xa, xb) in feats.items():
            if kind == "class":
                row[key] = fit_class(xa[oka], ya[oka], xb[okb], yb[okb])
                row["chance"] = 1.0 / len(common)
            elif kind == "angle":
                row[key] = float(np.mean([fit_real(xa[oka], f(ya[oka]), xb[okb], f(yb[okb])) for f in (np.cos, np.sin)]))
            else:
                lo, hi = np.percentile(ya[oka], [0.5, 99.5])  # a few wild catalogue values would set the scale
                ia, ib = oka & (ya >= lo) & (ya <= hi), okb & (yb >= lo) & (yb <= hi)
                row[key] = fit_real(xa[ia], ya[ia], xb[ib], yb[ib])
        rows.append(row)
        print(f"{name:58s} n={row['n_val']:5d}  latent {row['latent']:6.3f}  period+class {row['period+class']:6.3f}  both {row['both']:6.3f}")
    out = Path(args.out or f"experiments/results/gaia_probe/{Path(args.latents).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(latents=args.latents, rows=rows), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
