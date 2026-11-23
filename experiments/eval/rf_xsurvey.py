"""Baseline 0 of the cross-survey evaluation: hand-made features and a random forest. No encoder.

It reads the records of one data root (default: the ZTF-ATLAS-ASASSN-min2 set), once per survey
(``--surveys`` of ``experiments.data``), and builds the hand features of every star from the points of
that survey alone. Then it runs the protocol of ``experiments.eval.classify_rf``: a grid search on train
with validation as the held-out fold, then one forest per seed on train + validation, scored once on test.

    python -m experiments.eval.rf_xsurvey --fit-surveys ZTF --score-survey ZTF
    python -m experiments.eval.rf_xsurvey --fit-surveys ZTF ASASSN --score-survey ATLAS

- With two fit surveys there is one row per star and survey.
- Labels are class names. The classes scored are the ones the fit train stars and the test stars both
  have, without the anomaly classes (the same rule as ``card_xsurvey``).
- A fit star whose Gaia id is among the test stars is dropped.

The features (``--layout slots``, the default) do not depend on which survey a band belongs to, so a
forest fitted on one survey can read another:

- 4 numbers of the whole record: log points, time span, median cadence, number of bands;
- 10 statistics of all points together (every band is standardised on its own first);
- the same 10 statistics of the band with the most points, and of the band with the second most.

``--layout band`` gives the features of ``classify_rf --features hand``: 10 statistics per band of the
survey. It only works when the fit survey and the score survey are the same.

It also fits a random-forest regressor on log10 of the period with fixed parameters (``logp`` in the
result: R2 and the share within 10 %). ``--no-period`` skips it.

The result goes to ``experiments/results/xsurvey_hand/FIT_to_SCORE/results.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.data import MIN2_ROOT, fine_class, load_data, survey_list
from experiments.eval import classify_rf
from experiments.eval.card_class import scores
from experiments.eval.card_xsurvey import class_list
from experiments.eval.common_eval import git_commit
from experiments.probes import hand_features
from experiments.utils import dump_json
from src import PC_BANDS


def slot_features(record) -> np.ndarray:
    """34 numbers that do not name a band: see the text at the top of this file."""
    ids, counts = np.unique(record.band, return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    slot = np.full(record.n, 2, dtype=np.int64)
    for k, b in enumerate(order[:2]):
        slot[record.band == b] = k
    whole = hand_features(record, [])
    pooled = hand_features(replace(record, band=np.zeros(record.n, dtype=np.int64)), [0])[4:]
    slots = hand_features(replace(record, band=slot), [0, 1])[4:]
    return np.concatenate([whole, pooled, slots])


def survey_bands(survey: str) -> list[int]:
    """The band ids (positions in ``PC_BANDS``) of one survey."""
    return [i for i, b in enumerate(PC_BANDS) if b.rsplit("_", 1)[-1] == survey]


def table(records, layout: str, survey: str) -> dict:
    """Features, class names, log10 periods and Gaia ids of a list of records."""
    if layout == "band":
        bands = survey_bands(survey)
        x = [hand_features(r, bands) for r in records]
    else:
        x = [slot_features(r) for r in records]
    width = len(x[0]) if x else 0
    return dict(
        x=np.asarray(x, dtype=np.float32).reshape(len(records), width),
        fine=np.array([fine_class(r) for r in records], dtype=str),
        logp=np.array([np.log10(r.period) if r.period and r.period > 0 else np.nan for r in records], dtype=np.float64),
        ids=np.array([str(r.meta.get("id")) for r in records], dtype=object),
    )


def join(tabs: list[dict]) -> dict:
    return {k: np.concatenate([t[k] for t in tabs]) for k in ("x", "fine", "logp", "ids")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=MIN2_ROOT, help="data root with the bands of every survey")
    p.add_argument("--fit-surveys", nargs="+", required=True, help="the surveys the forest is fitted on (train and validation stars), each loaded on its own")
    p.add_argument("--score-survey", required=True, help="the survey of the test stars")
    p.add_argument("--layout", choices=("slots", "band"), default="slots")
    p.add_argument("--max-rows", type=int, default=None, help="cap rows per split, for a quick run")
    p.add_argument("--min-points", type=int, default=8, help="drop stars with fewer points in the survey")
    p.add_argument("--out", default=None, help="folder (default experiments/results/xsurvey_hand/FIT_to_SCORE)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--skip-hpo", action="store_true", help="no grid search: --best-params, or 200 trees of depth 20")
    p.add_argument("--best-params", default=None, help="JSON, with --skip-hpo")
    p.add_argument("--grid", default=None, help="JSON parameter grid (default: the grid of classify_rf)")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--no-period", action="store_true", help="skip the log-period regressor")
    return p.parse_args(argv)


def run(args) -> dict:
    t0 = time.time()
    fit_surveys = [s[0] for s in map(survey_list, [[s] for s in args.fit_surveys])]  # checks the names
    score_survey = survey_list([args.score_survey])[0]
    if args.layout == "band" and set(fit_surveys) != {score_survey}:
        raise SystemExit("--layout band needs the same survey for fitting and scoring; use --layout slots")
    name = f"{'+'.join(fit_surveys)}_to_{score_survey}"
    out = Path(args.out or f"experiments/results/xsurvey_hand/{name}")
    out.mkdir(parents=True, exist_ok=True)

    def load(survey, splits):
        ns = argparse.Namespace(data=args.data, classes=None, max_rows=args.max_rows, min_points=args.min_points, norm_days=None, surveys=[survey], n_sim=None, seed=0)
        data = load_data(ns, splits=splits)
        print(f"[{name}] {survey}: " + ", ".join(f"{s} {len(data[s])} stars" for s in splits) + f"  ({time.time() - t0:.0f}s)", flush=True)
        return {s: table(data[s], args.layout, survey) for s in splits}

    parts = {"train": [], "validation": []}
    test = None
    for survey in fit_surveys:
        splits = ("train", "validation") + (("test",) if survey == score_survey else ())
        tabs = load(survey, splits)
        parts["train"].append(tabs["train"])
        parts["validation"].append(tabs["validation"])
        test = tabs.get("test", test)
    if test is None:
        test = load(score_survey, ("test",))["test"]
    tabs = {"train": join(parts["train"]), "validation": join(parts["validation"]), "test": test}

    n = {f"{s}_rows": int(len(t["ids"])) for s, t in tabs.items()}
    test_ids = set(tabs["test"]["ids"].tolist())
    for s in ("train", "validation"):
        keep = np.array([i not in test_ids for i in tabs[s]["ids"]], dtype=bool)
        n[f"{s}_dropped_is_test_star"] = int((~keep).sum())
        tabs[s] = {k: v[keep] for k, v in tabs[s].items()}
    labels, class_info = class_list(tabs["train"]["fine"], tabs["test"]["fine"])
    lab = {c: i for i, c in enumerate(labels)}
    for s, t in tabs.items():
        n[f"{s}_class_not_scored"] = int((~np.isin(t["fine"], labels)).sum())
    print(f"[{name}] rows {n}", flush=True)
    print(f"[{name}] {len(labels)} classes scored: {labels}; only in the fit stars: {class_info['only_in_fit']}; only in the test stars: {class_info['only_in_score']}", flush=True)

    def xy(split):
        t = tabs[split]
        sel = np.isin(t["fine"], labels)
        return t["x"][sel], np.array([lab[c] for c in t["fine"][sel]], dtype=np.int64)

    seeds = classify_rf.seed_list(args.seed, args.n_seeds)
    grid = json.loads(args.grid) if args.grid else classify_rf.PARAM_GRID
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = xy("train"), xy("validation"), xy("test")
    result = classify_rf.fit_and_score("hand", x_tr, y_tr, x_va, y_va, x_te, y_te, labels, seeds, grid, args, out)
    summary = dict(name=name, data=args.data, fit_surveys=fit_surveys, score_survey=score_survey, layout=args.layout, labels=labels, classes=class_info,
                   n=n, grid=grid, seeds=seeds, commit=git_commit(), results={"hand": result})

    if not args.no_period:
        from sklearn.ensemble import RandomForestRegressor

        def xp(split):
            t = tabs[split]
            sel = np.isfinite(t["logp"])
            return t["x"][sel], t["logp"][sel]

        (xa, ya), (xb, yb), (xt, yt) = xp("train"), xp("validation"), xp("test")
        x_full, y_full = np.concatenate([xa, xb]), np.concatenate([ya, yb])
        per_seed = []
        for s in seeds:
            model = RandomForestRegressor(random_state=s, n_jobs=args.n_jobs, **classify_rf.DEFAULT_PARAMS).fit(x_full, y_full)
            sc = scores("logp", model.predict(xt)[:, None], yt)
            per_seed.append(dict(seed=s, **sc))
        summary["logp"] = dict(params=classify_rf.DEFAULT_PARAMS, n_test=int(len(yt)), seeds=per_seed,
                               mean_std={k: [float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed]))] for k in ("r2", "rec10", "med_dex")})
        ms = summary["logp"]["mean_std"]
        print(f"[{name}] TEST log period: R2 {ms['r2'][0]:.4f} ± {ms['r2'][1]:.4f}, within 10 % {ms['rec10'][0]:.4f} ± {ms['rec10'][1]:.4f}  ({len(yt)} test stars)", flush=True)

    summary["seconds"] = time.time() - t0
    dump_json(summary, out / "results.json")
    print(f"[{name}] TEST class: macro F1 {result['f1_mean']:.4f} ± {result['f1_std']:.4f}, accuracy {result['accuracy_mean']:.4f} ± {result['accuracy_std']:.4f}  ({len(y_te)} test stars)", flush=True)
    print(f"wrote {out / 'results.json'} in {summary['seconds']:.0f}s", flush=True)
    return summary


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
