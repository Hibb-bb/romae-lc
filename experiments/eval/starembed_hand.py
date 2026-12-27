"""The hand-made feature row of the per-survey table, with the StarEmbed pipeline (arXiv 2510.06200).

The features are computed by the StarEmbed code itself: this script imports
``src/model/handcrafted_features/extract_feats.py`` from a checkout of its repository (``--starembed``) and
calls its ``calc_FATS_features`` and ``calc_LC_features`` on every band of every star (36 FATS numbers and the
numbers of its ``light_curve`` extractor per band; a band without points gets -1 and a failed band -2, as there).
It needs the packages ``FATS`` (the Python 3 fork named in that file) and ``light_curve``.

The classifier is the random forest of its ``src/benchmark/classification/rf_hpo.py``, through
``experiments.eval.classify_rf.fit_and_score`` (the same grid, chosen by macro F1 on validation after a fit on
train; then one forest per seed, 42, 100 and 200, on train + validation; scored once on test).

Our part is only the data: the stars, the splits and the points are those of our models (``src.load_pc`` on the
new-split sets: clean points only, at least ``--min-points``), and the classes are those of the class cards
(the classes the fit and the test stars both have, without the anomaly classes).

Two steps:

    # 1. the features of one survey and one split (slow: 2 to 4 s per band of a star; it can be run again and
    #    goes on from the parts it has) -> OUT/feats/ZTF_train.npz
    python -m experiments.eval.starembed_hand extract --set ZTF --split train --workers 60
    # 2. the forest on one set -> OUT/ZTF/results.json
    python -m experiments.eval.starembed_hand fit --set ZTF
    python -m experiments.eval.starembed_hand fit --set ZTF+ASASSN+CSS

The features are named by band, so a forest fitted on one survey cannot read another survey. Every cell is
therefore fitted and scored on the same set. ``A+B+C`` is the joined set: one row per star of any of the
surveys, with the features of all their bands side by side (a survey the star is not in: -1, a missing band).

Where a feature is not a finite number it is set to -2 (the StarEmbed code drops such stars of its own data by
their row numbers, which do not exist for ours; the count is in the result).
"""

from __future__ import annotations

import argparse
import importlib.util
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np

SHARED = "/work/hdd/bfrf/StarEmbed-shared/data/PC_matches"
STAREMBED = "/projects/bfrf/hchen38/StarEmbed"
OUT = "experiments/results/starembed_hand"
_EF = None


def starembed_module(root: str):
    """``extract_feats.py`` of the StarEmbed checkout, imported once per process."""
    global _EF
    if _EF is None:
        path = Path(root) / "src/model/handcrafted_features/extract_feats.py"
        spec = importlib.util.spec_from_file_location("starembed_extract_feats", path)
        _EF = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_EF)
    return _EF


def star_features(job) -> np.ndarray:
    """The features of one star: for every band of the set, the FATS numbers and then the light_curve numbers,
    in StarEmbed's column order per group (all FATS columns of all bands first, then all light_curve columns)."""
    root, curves = job
    ef = starembed_module(root)
    warnings.filterwarnings("ignore")
    fats, lcs = [], []
    for lc in curves:
        try:
            f = np.asarray(ef.calc_FATS_features(lc), dtype=np.float64)
        except ValueError:
            f = np.full(len(ef.FATS_feature_names), -2.0)
        try:
            c = np.asarray(ef.calc_LC_features(lc), dtype=np.float64)
        except ValueError:
            c = np.full(len(ef.LC_extractor.names), -2.0)
        fats.append(f)
        lcs.append(c)
    return np.concatenate(fats + lcs)


def band_curves(record, band_ids) -> list:
    """One StarEmbed light curve per band of the set (None for a band without points): magnitudes, MJD and
    errors, sorted by time. ``load_pc`` stores minus the magnitude; the sign is turned back."""
    mjd = np.asarray(record.meta["mjd"], dtype=np.float64)
    out = []
    for b in band_ids:
        m = np.flatnonzero(record.band == b)
        if m.size == 0:
            out.append(None)
            continue
        m = m[np.argsort(mjd[m], kind="stable")]
        out.append(dict(target=(-record.y[m]).astype(np.float64), mjd=mjd[m], past_feat_dynamic_real=record.err[m].astype(np.float64)))
    return out


def extract(args) -> Path:
    from datasets import load_from_disk

    from experiments.data import LABEL_FIELD, class_vocabulary, fine_class
    from src import PC_BANDS, load_pc

    root = str(Path(args.data_dir) / f"{args.set}xPC")
    ef = starembed_module(args.starembed)
    tag = f"_rows{args.max_rows}" if args.max_rows else ""
    out_dir = Path(args.out) / "feats"
    parts_dir = out_dir / "parts" / f"{args.set}_{args.split}{tag}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{args.set}_{args.split}{tag}.npz"
    if final.is_file() and not args.force:
        print(f"{final} exists: skipped")
        return final
    bands = list(load_from_disk(root)[args.split].features["lightcurve"].keys())
    band_ids = [PC_BANDS.index(b) for b in bands]
    recs = load_pc(root, args.split, label_field=LABEL_FIELD, classes=class_vocabulary(root), max_rows=args.max_rows, min_points=args.min_points, keep_mjd=True)
    columns = [f"{b}_{n}" for b in bands for n in ef.FATS_feature_names] + [f"{b}_{n}" for b in bands for n in ef.LC_extractor.names]
    print(f"[{args.set} {args.split}] {len(recs)} stars, bands {bands}, {len(columns)} features, {args.workers} workers", flush=True)
    t0 = time.time()
    xs = []
    with mp.Pool(args.workers) as pool:
        for start in range(0, len(recs), args.part):
            part = parts_dir / f"{start:07d}.npy"
            if part.is_file() and not args.force:
                xs.append(np.load(part))
                continue
            jobs = [(args.starembed, band_curves(r, band_ids)) for r in recs[start : start + args.part]]
            x = np.stack(pool.map(star_features, jobs, chunksize=4))
            np.save(part, x)
            xs.append(x)
            print(f"[{args.set} {args.split}] {min(start + args.part, len(recs))} / {len(recs)} stars  ({time.time() - t0:.0f}s)", flush=True)
    x = np.concatenate(xs) if xs else np.zeros((0, len(columns)))
    assert x.shape == (len(recs), len(columns)), x.shape
    np.savez(final, x=x, ids=np.array([str(r.meta.get("id")) for r in recs], dtype=str), fine=np.array([fine_class(r) for r in recs], dtype=str),
             columns=np.array(columns, dtype=str), bands=np.array(bands, dtype=str))  # fmt: skip
    print(f"wrote {final}  ({time.time() - t0:.0f}s)")
    return final


def load_set(out: str, name: str, split: str, tag: str = "") -> dict:
    """The feature table of a set and split. ``A+B``: the joined set, one row per star of any part (in the order
    of first appearance), the columns of the parts side by side, -1 where the star is not in a part."""
    tabs = []
    for part in name.split("+"):
        f = Path(out) / "feats" / f"{part}_{split}{tag}.npz"
        if not f.is_file():
            raise SystemExit(f"no {f}: run the extract step for {part} {split} first")
        tabs.append(dict(np.load(f, allow_pickle=False)))
    if len(tabs) == 1:
        t = tabs[0]
        return dict(x=t["x"], ids=t["ids"], fine=t["fine"], columns=list(t["columns"]))
    row: dict = {}
    fine = []
    for t in tabs:
        for i, c in zip(t["ids"], t["fine"]):
            if i not in row:
                row[i] = len(row)
                fine.append(c)
    x = np.full((len(row), sum(t["x"].shape[1] for t in tabs)), -1.0)
    col = 0
    for t in tabs:
        x[[row[i] for i in t["ids"]], col : col + t["x"].shape[1]] = t["x"]
        col += t["x"].shape[1]
    return dict(x=x, ids=np.array(list(row), dtype=str), fine=np.array(fine, dtype=str), columns=[c for t in tabs for c in t["columns"]])


def fit(args) -> dict:
    from experiments.eval import classify_rf
    from experiments.eval.card_xsurvey import class_list
    from experiments.eval.common_eval import git_commit
    from experiments.utils import dump_json

    tag = f"_rows{args.max_rows}" if args.max_rows else ""
    tabs = {s: load_set(args.out, args.set, s, tag) for s in ("train", "validation", "test")}
    n = {f"{s}_stars": int(len(t["ids"])) for s, t in tabs.items()}
    test_ids = set(tabs["test"]["ids"].tolist())
    for s in ("train", "validation"):  # a fit star must not be a test star
        keep = np.array([i not in test_ids for i in tabs[s]["ids"]], dtype=bool)
        n[f"{s}_dropped_is_test_star"] = int((~keep).sum())
        tabs[s] = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in tabs[s].items()}
    labels, class_info = class_list(tabs["train"]["fine"], tabs["test"]["fine"])
    lab = {c: i for i, c in enumerate(labels)}

    def xy(split):
        t = tabs[split]
        sel = np.isin(t["fine"], labels)
        x = t["x"][sel].astype(np.float64)
        bad = ~np.isfinite(x)
        n[f"{split}_stars_scored"], n[f"{split}_not_finite_values"], n[f"{split}_stars_with_not_finite"] = int(sel.sum()), int(bad.sum()), int(bad.any(1).sum())
        x[bad] = -2.0
        return np.clip(x, -1e30, 1e30).astype(np.float32), np.array([lab[c] for c in t["fine"][sel]], dtype=np.int64)

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = xy("train"), xy("validation"), xy("test")
    out = Path(args.out) / f"{args.set}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{args.set}] {n}; {len(labels)} classes: {labels}; {x_tr.shape[1]} features", flush=True)
    seeds = classify_rf.seed_list(args.seed, args.n_seeds)
    result = classify_rf.fit_and_score("hand", x_tr, y_tr, x_va, y_va, x_te, y_te, labels, seeds, classify_rf.PARAM_GRID, args, out)
    summary = dict(set=args.set, starembed=args.starembed, labels=labels, classes=class_info, n=n, columns=tabs["train"]["columns"], seeds=seeds,
                   grid=classify_rf.PARAM_GRID, commit=git_commit(), results={"hand": result})  # fmt: skip
    dump_json(summary, out / "results.json")
    print(f"[{args.set}] TEST class: macro F1 {result['f1_mean']:.4f} ± {result['f1_std']:.4f}, accuracy {result['accuracy_mean']:.4f} ± "
          f"{result['accuracy_std']:.4f}  ({len(y_te)} test stars)\nwrote {out / 'results.json'}", flush=True)  # fmt: skip
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for name in ("extract", "fit"):
        q = sub.add_parser(name)
        q.add_argument("--set", required=True, help="a survey (its folder is <data-dir>/<SET>xPC); for fit also A+B+C, the joined set")
        q.add_argument("--out", default=OUT, help="the folder of the features (feats/) and the results")
        q.add_argument("--max-rows", type=int, default=None, help="rows per split, for a quick run (files get the tag _rowsN)")
        if name == "extract":
            q.add_argument("--split", required=True, choices=("train", "validation", "test"))
            q.add_argument("--data-dir", default=SHARED, help="the folder with ZTFxPC, ASASSNxPC, ...")
            q.add_argument("--starembed", default=STAREMBED, help="a checkout of the StarEmbed repository")
            q.add_argument("--min-points", type=int, default=8, help="drop stars with fewer clean points (as rf_xsurvey)")
            q.add_argument("--workers", type=int, default=15)
            q.add_argument("--part", type=int, default=1000, help="stars per saved part (the step goes on from the parts it finds)")
            q.add_argument("--force", action="store_true")
        else:
            q.add_argument("--starembed", default=STAREMBED, help="written into the result only")
            q.add_argument("--seed", type=int, default=42)
            q.add_argument("--n-seeds", type=int, default=3)
            q.add_argument("--skip-hpo", action="store_true", help="no grid search: --best-params, or 200 trees of depth 20")
            q.add_argument("--best-params", default=None, help="JSON, with --skip-hpo")
            q.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args(argv)
    return extract(args) if args.step == "extract" else fit(args)


if __name__ == "__main__":
    main()
