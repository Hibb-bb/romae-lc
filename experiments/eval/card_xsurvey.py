"""The cross-survey card: fit a probe on the stars of one survey, score it on the stars of another.

It reads latent caches only (``experiments.eval.encode --surveys ...``). It needs no encoder and no data
files, so a CPU is enough.

Inputs:

- ``--fit``: one or more caches with the train and validation splits. Two caches of two surveys give one
  row per star and survey.
- ``--score``: one cache with the test split. It may be another survey and another data root.
- ``--pair-cache`` (optional): a test cache of ANOTHER survey with the same stars. It turns on the
  retrieval test and the survey probe.

Rules:

- Stars are matched by their Gaia id. A fit star whose Gaia id is among the test stars is dropped.
- Labels are compared by class NAME. The integer label of a cache is never used: two data roots can
  number the classes differently.
- The classes scored are the classes that the fit train stars AND the test stars have, without the
  anomaly classes. Stars of other classes are dropped. The output says how many stars each step drops.
- The star vector is the mean of the star's valid window latents. A star with no valid window is dropped.
- Test stars are only scored. The probe is fitted on train and its epoch is picked on validation.

What it reports, on the test stars of the score cache:

1. ``class``: macro F1 and accuracy over the fine classes (the "mean" probe of ``card_class``, 3 seeds).
2. ``logp``: the log-period probe: R2 and the share of stars within 10 % of the period.
3. ``retrieval`` (with ``--pair-cache``): for each test star in both caches, rank the other survey's
   star vectors by cosine similarity. Top-1, top-5 and the median rank of the same star, both directions.
   ``raw`` uses the vectors as they are. ``standardised`` first subtracts the mean and divides by the
   scatter of the fit train stars, the same numbers for both surveys.
4. ``survey_probe`` (with ``--pair-cache``): a logistic regression that tells the two surveys apart from
   the star vector. Fitted on the train stars both surveys have, scored on the test stars both have.
   Balanced accuracy 0.5 means the surveys cannot be told apart. 1.0 means they are fully apart.
   The train vectors come from ``--score-fit`` and ``--pair-fit``. Without these flags the card takes
   the score (pair) cache itself when it holds a train split, else a ``--fit`` cache of the same survey
   and data root. If it finds none, the survey probe is skipped and a line says so.

    python -m experiments.eval.card_xsurvey --fit R/latents_min2_ZTF.pt R/latents_min2_ASASSN.pt \\
        --score R/latents_min2_ATLAS_test.pt --pair-cache R/latents_min2_ZTF_test.pt \\
        --score-fit R/latents_min2_ATLAS.pt --epochs 40

The result goes to ``experiments/results/xsurvey/NAME.json``.

``--score-split validation`` scores the VALIDATION stars of the score cache and leaves the test stars alone
(for choices made before the final test). The pair cache and ``--test-ids-from`` then use their validation
split too. The validation stars of the fit caches are then not used: the epoch is picked on a fixed tenth of
the fit train stars (by the Gaia id, so all rows of a star are on one side), and the probe is fitted on the
rest. In the output the scored stars keep the key ``test``; ``score_split`` says which split they are.

``--align`` moves the latents of the score survey before the probe reads them. It uses the TRAIN stars of the
score cache, without their labels (so the score cache needs a train split):

- ``none`` (default): the score latents are standardised with the mean and scatter of the fit stars, as before.
- ``centre``: the mean of the score survey's own train windows is subtracted, then the fit scatter divides.
- ``spread``: the score survey's own mean and its own scatter.
- ``rotation``: ``spread``, then a rotation (orthogonal Procrustes) fitted on the train stars that the score
  survey and the pair survey both have (``--pair-cache`` / ``--pair-fit``; matched by Gaia id). This row uses
  the cross-match of N stars: it is not label-free in that sense. N is in the output (``align.n_matched``).

With ``--align`` and a pair cache, the retrieval block gets a third kind, ``aligned``.

``--save-pred FILE.npz`` also writes what the probes say for every scored star (``experiments.eval.matched``
reads it): ``ids`` (Gaia id), ``fine`` (true class name), ``logp`` (true log10 period), ``labels`` (the class
names scored), ``class_pred`` [seeds, stars] (index into ``labels``; -1 for a star whose class is not scored)
and ``logp_pred`` [seeds, stars] (NaN for a star without a period). The scores are the same with and without it.

``--probe linear`` replaces the star probe by ONE linear layer on the star vector (the mean of the star's valid
window latents, standardised with the fit train stars): logistic regression with balanced class weights for the
class, ridge regression for log10 of the period. The L2 strength is picked on the validation stars. The fit has no
randomness, so there is one "seed" and the +- is 0. The result keys are ``class/linear`` and ``logp/linear``.
"""
from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from experiments.data import ANOMALY_CLASSES
from experiments.eval import card_class
from experiments.eval.common_eval import eval_device, git_commit, run_name, write_json
from experiments.period_probe import pool_latents

# ------------------------------------------------------------------------------------------- caches


def load_cache(path) -> dict:
    """A latent cache with the Gaia ids and the class names. An old cache has neither: it stops here."""
    cache = torch.load(path, map_location="cpu", weights_only=False)
    cache["path"] = str(path)
    for split, objs in cache["objects"].items():
        if "gaia_id" not in objs or "fine" not in objs:
            raise SystemExit(f"{path}: this cache has no Gaia ids or class names. Make it again with experiments.eval.encode")
        if any(i is None for i in objs["gaia_id"]):
            raise SystemExit(f"{path}: some {split} stars have no Gaia id (the simulator has none). The card matches stars by Gaia id")
    return cache


def survey_name(cache: dict) -> str:
    """``ZTF``, ``ZTF+ASASSN``, or ``all`` for a cache with every band."""
    s = cache["meta"].get("surveys")
    return "+".join(s) if s else "all"


def describe(cache: dict) -> dict:
    m = cache["meta"]
    # window, stride and step are labels of the numbers (experiments.eval.collect reads them from the card)
    return dict(path=cache["path"], surveys=survey_name(cache), data=m.get("data"), ckpt=m.get("ckpt"), splits=list(cache["splits"]),
                window=m.get("window"), stride=m.get("stride"), step=(m.get("created") or {}).get("encoder_step"))


def star_table(cache: dict, split: str) -> dict:
    """One row per star of ``split`` that has a valid window: Gaia id, class name, log10 period (NaN
    without one), the mean of its valid window latents, and its valid rows in ``cache["z"]``."""
    if split not in cache["splits"]:
        raise SystemExit(f"{cache['path']}: no {split} split in this cache (it has {list(cache['splits'])})")
    pooled = pool_latents(cache, split, int(cache["meta"]["min_tokens"]))
    keep = pooled["keep"]
    objs = cache["objects"][split]
    period = objs["period"].numpy().astype(np.float64)[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        logp = np.where(period > 0, np.log10(period), np.nan)
    return dict(
        ids=np.array([str(i) for i in objs["gaia_id"]], dtype=object)[keep],
        fine=np.array(objs["fine"], dtype=object)[keep].astype(str),
        logp=logp,
        mean=pooled["mean"],
        rows=pooled["rows"],
        n_all=int(len(keep)),
        n_no_window=int((~keep).sum()),
    )


def take(tab: dict, sel) -> dict:
    """The rows ``sel`` (a boolean mask or an index array) of a star table."""
    idx = np.flatnonzero(sel) if np.asarray(sel).dtype == bool else np.asarray(sel)
    out = dict(tab)
    for k in ("ids", "fine", "logp", "mean"):
        out[k] = tab[k][idx]
    out["rows"] = [tab["rows"][i] for i in idx]
    return out


def stack(tabs: list[dict], offsets: list[int]) -> dict:
    """Several star tables as one. ``offsets``: where each table's cache starts in the joined latents."""
    return dict(
        ids=np.concatenate([t["ids"] for t in tabs]),
        fine=np.concatenate([t["fine"] for t in tabs]),
        logp=np.concatenate([t["logp"] for t in tabs]),
        mean=np.concatenate([t["mean"] for t in tabs]),
        rows=[np.asarray(r) + off for t, off in zip(tabs, offsets) for r in t["rows"]],
    )


def class_list(fit_names, test_names, fixed=None) -> tuple[list[str], dict]:
    """The classes that are scored: in the fit train stars and in the test stars, without the anomaly
    classes. ``fixed`` gives the list by hand. Also returns the classes that only one side has."""
    fit = set(map(str, fit_names)) - set(ANOMALY_CLASSES)
    test = set(map(str, test_names)) - set(ANOMALY_CLASSES)
    labels = sorted(fit & test) if not fixed else sorted(set(fixed) & fit & test)
    info = dict(only_in_fit=sorted(fit - test), only_in_score=sorted(test - fit))
    if fixed:
        info["asked_but_missing"] = sorted(set(fixed) - set(labels))
    return labels, info


# ------------------------------------------------------------------------------ retrieval, survey probe


def match(ids_a, ids_b) -> tuple[np.ndarray, np.ndarray]:
    """Rows of a and rows of b with the same Gaia id (the first row of an id that is there twice)."""
    where = {}
    for j, i in enumerate(ids_b):
        where.setdefault(i, j)
    seen, ia, ib = set(), [], []
    for k, i in enumerate(ids_a):
        if i in where and i not in seen:
            seen.add(i)
            ia.append(k)
            ib.append(where[i])
    return np.array(ia, dtype=np.int64), np.array(ib, dtype=np.int64)


def retrieval(a: np.ndarray, b: np.ndarray) -> dict:
    """Row i of ``a`` and row i of ``b`` are the same star. For every row of ``a``, the rank of its own
    star among all rows of ``b`` by cosine similarity (1 = the best)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    rank = np.empty(len(a), dtype=np.int64)
    for lo in range(0, len(a), 1024):
        sim = a[lo : lo + 1024] @ b.T
        own = np.einsum("ij,ij->i", a[lo : lo + 1024], b[lo : lo + 1024])
        rank[lo : lo + 1024] = 1 + (sim > own[:, None] + 1e-12).sum(1)
    return dict(top1=float(np.mean(rank <= 1)), top5=float(np.mean(rank <= 5)), median_rank=float(np.median(rank)), mean_rank=float(np.mean(rank)))


def retrieval_both(a: np.ndarray, b: np.ndarray, mu=None, sd=None) -> dict:
    """Both directions, on the raw vectors and on the standardised ones (when ``mu`` and ``sd`` are given)."""
    out = dict(n=int(len(a)), chance_top1=1.0 / max(len(a), 1))
    kinds = {"raw": (a, b)}
    if mu is not None:
        kinds["standardised"] = ((a - mu) / sd, (b - mu) / sd)
    for kind, (x, y) in kinds.items():
        out[kind] = dict(score_to_pair=retrieval(x, y), pair_to_score=retrieval(y, x))
    return out


def survey_probe(tr_a, tr_b, te_a, te_b, seed: int = 0) -> dict:
    """A logistic regression that tells survey a (label 0) from survey b (label 1) from the star vector.
    Fitted on the train rows, scored on the test rows. Each survey has the same number of rows, so 0.5 is chance."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    x_tr = np.concatenate([tr_a, tr_b]).astype(np.float64)
    y_tr = np.concatenate([np.zeros(len(tr_a), int), np.ones(len(tr_b), int)])
    x_te = np.concatenate([te_a, te_b]).astype(np.float64)
    y_te = np.concatenate([np.zeros(len(te_a), int), np.ones(len(te_b), int)])
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    model = LogisticRegression(max_iter=2000, random_state=seed).fit((x_tr - mu) / sd, y_tr)
    pred = model.predict((x_te - mu) / sd)
    return dict(balanced_accuracy=float(balanced_accuracy_score(y_te, pred)), n_train_stars=int(len(tr_a)), n_test_stars=int(len(te_a)))


def find_train(given, own: dict, fits: list[dict]):
    """The cache that holds the train stars of the survey of ``own``: the one given by hand, else ``own``
    itself when it has a train split, else a fit cache of the same survey and data root."""
    if given:
        return load_cache(given)
    if "train" in own["splits"]:
        return own
    for f in fits:
        if survey_name(f) == survey_name(own) and f["meta"].get("data") == own["meta"].get("data"):
            return f
    return None


def make_align(args, score, pair, fits, mu, sd, test_ids):
    """The move of ``--align``. ``mu`` and ``sd``: the mean and scatter of the fit train windows. Returns a
    function on numpy vectors of the score survey (window latents or star means) and a dict for the output."""
    tr = star_table(score, "train")
    z = score["z"].float()[np.concatenate([np.asarray(r) for r in tr["rows"]])]
    mu_s = z.mean(0).numpy()
    sd_s = sd.numpy() if args.align == "centre" else (z.std(0) + 1e-6).numpy()
    info = dict(kind=args.align, n_train_stars=int(len(tr["ids"])))
    rot = None
    if args.align == "rotation":
        pfit = find_train(args.pair_fit, pair, fits) if pair is not None else None
        if pfit is None:
            raise SystemExit("--align rotation needs --pair-cache (or --pair-fit): the cache with the train stars of the pair survey")
        tb = star_table(pfit, "train")
        ja, jb = match(tr["ids"], tb["ids"])
        ok = np.array([i not in test_ids for i in tr["ids"][ja]], dtype=bool)
        ja, jb = ja[ok], jb[ok]
        if len(ja) < z.shape[1]:
            raise SystemExit(f"--align rotation: only {len(ja)} train stars are in both surveys, fewer than the latent width {z.shape[1]}")
        A = (tr["mean"][ja].astype(np.float64) - mu_s) / sd_s
        B = (tb["mean"][jb].astype(np.float64) - mu.numpy()) / sd.numpy()
        u, _, vt = np.linalg.svd(A.T @ B)
        rot = u @ vt
        info.update(n_matched=int(len(ja)), pair_fit=pfit["path"], fit_error_before=float(np.mean((A - B) ** 2)), fit_error_after=float(np.mean((A @ rot - B) ** 2)))

    def move(x):
        out = (np.asarray(x, dtype=np.float32) - mu_s) / sd_s
        return (out @ rot.astype(np.float32)) if rot is not None else out

    return move, info


# ---------------------------------------------------------------------------------------------- main


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", nargs="+", required=True, help="caches with the train and validation splits; the probe is fitted on them")
    p.add_argument("--score", required=True, help="the cache with the test split; its stars are only scored")
    p.add_argument("--pair-cache", default=None, help="a test cache of another survey with the same stars: turns on retrieval and the survey probe")
    p.add_argument("--score-fit", default=None, help="survey probe: the cache with the TRAIN stars of the score survey (default: see the text above)")
    p.add_argument("--pair-fit", default=None, help="survey probe: the cache with the TRAIN stars of the pair survey (default: see the text above)")
    p.add_argument("--test-ids-from", nargs="*", default=[], help="test caches; score only the test stars that every one of them also has (same stars for every survey)")
    p.add_argument("--classes", nargs="*", default=None, help="score these class names only (default: the classes both sides have, no anomaly classes)")
    p.add_argument("--tasks", nargs="+", default=["class", "logp"], choices=["class", "logp"])
    p.add_argument("--score-split", default="test", choices=["test", "validation"],
                   help="the split of the score cache that is scored. validation: the test stars stay untouched, and the epoch is picked on a tenth of the fit train stars")
    p.add_argument("--align", default="none", choices=["none", "centre", "spread", "rotation"],
                   help="move the score latents with the score survey's own train stars before the probe (see the text above)")
    p.add_argument("--probe", default="mlp", choices=["mlp", "linear"],
                   help="mlp (default): the star probe of card_class. linear: one linear layer on the mean window latent of the star (card_class.linear_probe)")
    p.add_argument("--save-pred", default=None, help="npz with the probes' answer for every scored star (see the text above)")
    p.add_argument("--name", default=None, help="name of the JSON file (default: RUN_FIT_to_SCORE)")
    p.add_argument("--out", default="experiments/results/xsurvey", help="folder of the JSON file")
    card_class.add_probe_args(p)
    p.set_defaults(pools=["mean"])
    return p.parse_args(argv)


def run(args) -> dict:
    t0 = time.time()
    dev = eval_device()
    fits = [load_cache(f) for f in args.fit]
    score = load_cache(args.score)
    pair = load_cache(args.pair_cache) if args.pair_cache else None
    for c in fits + [score] + ([pair] if pair else []):
        if c["z"].shape[1] != score["z"].shape[1]:
            raise SystemExit(f"{c['path']}: latent width {c['z'].shape[1]}, but {score['path']} has {score['z'].shape[1]}")
        if c["meta"].get("ckpt") != score["meta"].get("ckpt"):
            print(f"WARNING: {c['path']} was made with {c['meta'].get('ckpt')}, the score cache with {score['meta'].get('ckpt')}. Caches of two encoders cannot be compared.", flush=True)
    fit_name = "+".join(survey_name(c) for c in fits)
    name = args.name or f"{run_name(score['meta'].get('ckpt') or 'run/x')}_{fit_name}_to_{survey_name(score)}"
    print(f"[{name}] fit on {fit_name} ({', '.join(c['path'] for c in fits)}), score on {survey_name(score)} ({score['path']}); device {dev}", flush=True)

    # ---- the star tables, and how many stars each step drops
    n = {}
    offsets = np.concatenate([[0], np.cumsum([c["z"].shape[0] for c in fits])])[:-1].tolist()
    held = args.score_split == "validation"  # the scored stars are validation stars: pick the epoch on a part of train
    parts = {s: [star_table(c, s) for c in fits] for s in (("train",) if held else ("train", "validation"))}
    if held:
        parts["validation"] = [take(t, np.zeros(len(t["ids"]), dtype=bool)) | dict(n_all=0, n_no_window=0) for t in parts["train"]]
    test = star_table(score, args.score_split)
    for s in ("train", "validation"):
        n[f"{s}_stars"] = sum(t["n_all"] for t in parts[s])
        n[f"{s}_no_valid_window"] = sum(t["n_no_window"] for t in parts[s])
    n["test_stars"], n["test_no_valid_window"] = test["n_all"], test["n_no_window"]
    tabs = {s: stack(parts[s], offsets) for s in ("train", "validation")}
    tabs["test"] = test
    # same test stars for every survey, when asked
    for path in args.test_ids_from:
        other = set(star_table(load_cache(path), args.score_split)["ids"].tolist())
        keep = np.array([i in other for i in tabs["test"]["ids"]], dtype=bool)
        n[f"test_not_in:{path}"] = int((~keep).sum())
        tabs["test"] = take(tabs["test"], keep)
    # the split rule: a star that is scored is never used to fit or to pick
    test_ids = set(tabs["test"]["ids"].tolist())
    for s in ("train", "validation"):
        keep = np.array([i not in test_ids for i in tabs[s]["ids"]], dtype=bool)
        n[f"{s}_dropped_is_test_star"] = int((~keep).sum())
        tabs[s] = take(tabs[s], keep)
    if held:
        pick = np.array([zlib.crc32(str(i).encode()) % 10 == 0 for i in tabs["train"]["ids"]], dtype=bool)
        tabs["validation"], tabs["train"] = take(tabs["train"], pick), take(tabs["train"], ~pick)
        n["train_held_out_to_pick_the_epoch"] = int(pick.sum())
    train_ids = set(tabs["train"]["ids"].tolist())
    keep = np.array([i not in train_ids for i in tabs["validation"]["ids"]], dtype=bool)
    n["validation_dropped_is_train_star"] = int((~keep).sum())
    tabs["validation"] = take(tabs["validation"], keep)
    # classes by name
    labels, class_info = class_list(tabs["train"]["fine"], tabs["test"]["fine"], args.classes)
    for s in ("train", "validation", "test"):
        n[f"{s}_used"] = int(len(tabs[s]["ids"]))
        n[f"{s}_class_not_scored"] = int((~np.isin(tabs[s]["fine"], labels)).sum())
        n[f"{s}_no_period"] = int((~np.isfinite(tabs[s]["logp"])).sum())
    # stars each probe has: the class probe needs a scored class, the period probe needs a period
    n_task = {"class": {s: n[f"{s}_used"] - n[f"{s}_class_not_scored"] for s in tabs}, "logp": {s: n[f"{s}_used"] - n[f"{s}_no_period"] for s in tabs}}
    n["probe_stars"] = n_task
    print(f"[{name}] stars: " + "; ".join(
        f"{s} {n[f'{s}_stars']} in the cache, {n[f'{s}_no_valid_window']} without a valid window, {n[f'{s}_used']} used" for s in ("train", "validation", "test")), flush=True)
    print(f"[{name}] dropped because the star is a test star: train {n['train_dropped_is_test_star']}, validation {n['validation_dropped_is_test_star']}; "
          f"validation stars that are also train stars: {n['validation_dropped_is_train_star']}", flush=True)
    print(f"[{name}] {len(labels)} classes scored: {labels}", flush=True)
    print(f"[{name}] classes only in the fit stars: {class_info['only_in_fit']}; only in the test stars: {class_info['only_in_score']}; "
          f"stars left out of the class probe for their class: " + ", ".join(f"{s} {n[f'{s}_class_not_scored']}" for s in ("train", "validation", "test")), flush=True)

    results = dict(name=name, fit=[describe(c) for c in fits], score=describe(score), pair=describe(pair) if pair else None, commit=git_commit(),
                   labels=labels, classes=class_info, n=n, score_split=args.score_split, probe=dict(pools=args.pools, seeds=args.seeds, epochs=args.epochs))

    # ---- 1 and 2: the class probe and the log-period probe
    tasks = [t for t in args.tasks if min(n_task[t].values()) > 0 and (t != "class" or labels)]
    preds = {} if args.save_pred else None
    aligned = None  # with --align: a function that moves score-survey vectors [n, D] (numpy) into the fit frame
    for t in args.tasks:
        if t not in tasks:
            print(f"[{name}] the {t} probe is skipped: a split has no star for it ({n_task[t]})", flush=True)
    if tasks and args.probe == "linear":
        if args.align != "none":
            raise SystemExit("--probe linear does not take --align")
        results["probe"] = dict(kind="linear", l2=list(card_class.LINEAR_L2))
        for task in tasks:
            res = card_class.linear_probe(task, tabs, labels, dev, t0, preds=preds)
            results[task] = {key.split("/", 1)[1]: val for key, val in res.items()}
    elif tasks:
        zfit = torch.cat([c["z"].float() for c in fits])
        tr_rows = np.concatenate([np.asarray(r) for r in tabs["train"]["rows"]])
        mu, sd = zfit[tr_rows].mean(0), zfit[tr_rows].std(0) + 1e-6
        Z = {"train": (zfit - mu) / sd, "test": (score["z"].float() - mu) / sd}
        Z["validation"] = Z["train"]
        del zfit
        if args.align != "none":
            aligned, results["align"] = make_align(args, score, pair, fits, mu, sd, test_ids)
            Z["test"] = torch.from_numpy(aligned(score["z"].float().numpy())).float()
            print(f"[{name}] align {args.align}: {results['align']}", flush=True)
        for task in tasks:
            res = card_class.star_probe(task, tabs, Z, labels, args, dev, t0, preds=preds)
            results[task] = {key.split("/", 1)[1]: val for key, val in res.items()}
        del Z

    # ---- 3 and 4: retrieval and the survey probe
    if pair is not None:
        ptest = star_table(pair, args.score_split)
        ia, ib = match(tabs["test"]["ids"], ptest["ids"])
        fit_mu, fit_sd = tabs["train"]["mean"].mean(0), tabs["train"]["mean"].std(0) + 1e-6
        if len(ia) < 2:
            print(f"[{name}] fewer than two test stars are in both caches: retrieval and the survey probe are skipped", flush=True)
        else:
            a, b = tabs["test"]["mean"][ia], ptest["mean"][ib]
            results["retrieval"] = r = retrieval_both(a, b, fit_mu, fit_sd)
            r.update(score_survey=survey_name(score), pair_survey=survey_name(pair), score_test_stars=int(len(tabs["test"]["ids"])), pair_test_stars=int(len(ptest["ids"])))
            if aligned is not None:
                x, y = aligned(a), (b - mu.numpy()) / sd.numpy()
                r["aligned"] = dict(score_to_pair=retrieval(x, y), pair_to_score=retrieval(y, x))
            for kind in [k for k in ("raw", "standardised", "aligned") if k in r]:
                for way, q, g in (("score_to_pair", survey_name(score), survey_name(pair)), ("pair_to_score", survey_name(pair), survey_name(score))):
                    v = r[kind][way]
                    print(f"[{name}] retrieval ({kind}) {q} -> {g}: top-1 {v['top1']:.4f}  top-5 {v['top5']:.4f}  median rank {v['median_rank']:.0f}  of {r['n']} stars", flush=True)
            sfit, pfit = find_train(args.score_fit, score, fits), find_train(args.pair_fit, pair, fits)
            if sfit is None or pfit is None:
                miss = [w for w, c in (("--score-fit", sfit), ("--pair-fit", pfit)) if c is None]
                print(f"[{name}] survey probe skipped: no cache with the train stars. Give {' and '.join(miss)}", flush=True)
            else:
                ta, tb = star_table(sfit, "train"), star_table(pfit, "train")
                ja, jb = match(ta["ids"], tb["ids"])
                not_test = np.array([i not in test_ids for i in ta["ids"][ja]], dtype=bool)
                ja, jb = ja[not_test], jb[not_test]
                if len(ja) < 2:
                    print(f"[{name}] survey probe skipped: fewer than two train stars are in both caches", flush=True)
                else:
                    results["survey_probe"] = sp = survey_probe(ta["mean"][ja], tb["mean"][jb], a, b)
                    sp.update(surveys=[survey_name(score), survey_name(pair)], score_fit=sfit["path"], pair_fit=pfit["path"])
                    print(f"[{name}] survey probe {survey_name(score)} against {survey_name(pair)}: balanced accuracy {sp['balanced_accuracy']:.4f} "
                          f"(0.5 = cannot be told apart); {sp['n_train_stars']} train stars, {sp['n_test_stars']} test stars", flush=True)

    if args.save_pred:
        n_te = len(tabs["test"]["ids"])
        saved = dict(ids=tabs["test"]["ids"].astype(str), fine=tabs["test"]["fine"].astype(str), logp=tabs["test"]["logp"], labels=np.array(labels, dtype=str))
        for task, fill, dtype in (("class", -1, np.int64), ("logp", np.nan, np.float64)):
            slot = (preds or {}).get(f"{task}/{'linear' if args.probe == 'linear' else args.pools[0]}")
            if slot is None:
                continue
            full = np.full((len(slot["pred"]), n_te), fill, dtype=dtype)
            full[:, slot["sel"]] = np.stack(slot["pred"])
            saved[f"{task}_pred"] = full
        Path(args.save_pred).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_pred, **saved)
        print(f"[{name}] wrote {args.save_pred}", flush=True)

    # ---- the short summary
    for task, keys in (("class", ("macro_f1", "acc")), ("logp", ("r2", "rec10"))):
        for pool, res in results.get(task, {}).items():
            ms = res["mean_std"]
            print(f"[{name}] {args.score_split.upper()} {task}/{pool}: " + "  ".join(f"{k} {ms[k][0]:.4f} ± {ms[k][1]:.4f}" for k in keys) + f"  ({n_task[task]['test']} test stars)", flush=True)
    results["seconds"] = time.time() - t0
    out = Path(args.out) / f"{name}.json"
    write_json(out, results)
    print(f"wrote {out} in {results['seconds']:.0f}s", flush=True)
    return results


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
