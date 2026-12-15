"""Classification with few labels on frozen features: how many labelled stars does a readout need?

For n = 1, 2, 5, ... labelled stars per class, drawn from the pool split (train), fit a readout without
any setting to tune and score macro F1 on the whole test split. ``--draws`` random draws for every n; the
mean and the spread over the draws are reported. ``n = 0`` stands for all labels of the pool (one fit).

Readouts (nothing is tuned: with five labels per class there is no labelled set to tune on):
  centroid   the nearest class mean (it works with one label per class)
  logistic   logistic regression, C = 1, balanced class weights

The features are standardised with the statistics of the whole pool. That uses no label.

The draws depend on the labels and the seed alone, so every feature set gets the same labelled stars and
the rows of one table are paired.

Two sources of features:
  caches      ``--latents`` and ``--test-latents`` (``experiments.eval.encode``): the feature sets of the star
              table, ``mean`` (the mean window latent) and ``hand`` (the hand features), plus ``--extra-features``
              as in ``classify_rf``. The class is the fine class without the anomaly classes.
  files       ``--sets NAME=DIR``: DIR holds ``train.npz`` and ``test.npz`` with ``ids``, ``labels`` and
              ``features``. For stars from another data set (StarEmbed, ELAsTiCC). All sets must hold the
              same stars; they are matched by id.

Guards:
  --class-map FILE    JSON, class -> new class. A class that is not in the map is dropped (e.g. the seven
                      StarEmbed classes).
  --exclude-ids FILE  one star id per line. These stars are removed from the TEST split (a star the encoder
                      was trained on must not be scored). The result says how many were removed.
  --natural           draw n x (number of classes) stars at random, not n per class: what a random labelled
                      sample looks like. A class without a drawn star cannot be predicted.

A class with fewer than n stars in the pool is used in full; the result lists these classes per n.

    python -m experiments.eval.few_label --latents R/latents.pt --test-latents R/latents_test.pt --out experiments/results/few_label/R
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np

from experiments.eval.common_eval import write_json

NS = (1, 2, 5, 10, 20, 50, 100, 0)
METHODS = ("centroid", "logistic")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", default=None, help="cache with the train split (experiments.eval.encode)")
    p.add_argument("--test-latents", default=None, help="cache with the test split")
    p.add_argument("--features", nargs="+", default=["mean", "hand"], help="feature sets of the star table (with the caches)")
    p.add_argument("--extra-features", nargs="*", default=[], help="NAME=folder with <split>.npz (ids, features), as in classify_rf")
    p.add_argument("--sets", nargs="*", default=[], help="NAME=DIR with train.npz and test.npz (ids, labels, features); instead of the caches")
    p.add_argument("--out", required=True, help="folder; results.json and tables.md are written there")
    p.add_argument("--ns", type=int, nargs="+", default=list(NS), help="labels per class; 0 = all labels of the pool")
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--class-map", default=None, help="JSON file: class -> new class; other classes are dropped")
    p.add_argument("--exclude-ids", default=None, help="file with one star id per line, removed from the test split")
    p.add_argument("--natural", action="store_true", help="random draws of n x classes stars, not n per class")
    p.add_argument("--data", default=None)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--n-sim", type=int, default=None)
    return p.parse_args(argv)


def draw_labels(y, n, rng, natural=False):
    """The rows of the labelled stars: ``n`` per class (a smaller class in full), or with ``natural``
    ``n`` x classes rows at random. ``n = 0``: every row."""
    if n == 0:
        return np.arange(len(y))
    classes = np.unique(y)
    if natural:
        return np.sort(rng.choice(len(y), min(len(y), n * len(classes)), replace=False))
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(n, int((y == c).sum())), replace=False) for c in classes]))


def centroid_predict(x_lab, y_lab, x_test):
    """The class whose mean over the labelled stars is nearest (Euclidean)."""
    classes = np.unique(y_lab)
    means = np.stack([x_lab[y_lab == c].mean(0) for c in classes])
    d = (x_test**2).sum(1, keepdims=True) - 2 * x_test @ means.T + (means**2).sum(1)[None]
    return classes[d.argmin(1)]


def logistic_predict(x_lab, y_lab, x_test):
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y_lab)) < 2:
        return np.full(len(x_test), y_lab[0])
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(x_lab, y_lab).predict(x_test)


PREDICT = {"centroid": centroid_predict, "logistic": logistic_predict}


def standardise(x_pool, x_test):
    """Both splits with the mean and spread of the pool (no label is used)."""
    mu, sd = x_pool.mean(0), x_pool.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((x_pool - mu) / sd).astype(np.float32), ((x_test - mu) / sd).astype(np.float32)


def few_label(x_pool, y_pool, x_test, y_test, n_classes, ns=NS, draws=30, methods=METHODS, seed=42, natural=False):
    """Macro F1 and accuracy on the test stars for every n and method. ``y_*`` are class indices below
    ``n_classes``. Returns ``{method: {str(n): dict(f1_mean, f1_std, accuracy_mean, n_labels, f1)}}``."""
    from sklearn.metrics import accuracy_score, f1_score

    x_pool, x_test = standardise(np.asarray(x_pool, np.float32), np.asarray(x_test, np.float32))
    out = {m: {} for m in methods}
    for n in ns:
        reps = 1 if n == 0 else draws
        f1 = {m: [] for m in methods}
        acc = {m: [] for m in methods}
        n_lab = []
        for d in range(reps):
            rows = draw_labels(y_pool, n, np.random.default_rng([seed, n, d]), natural)
            n_lab.append(len(rows))
            for m in methods:
                pred = PREDICT[m](x_pool[rows], y_pool[rows], x_test)
                f1[m].append(float(f1_score(y_test, pred, labels=list(range(n_classes)), average="macro", zero_division=0)))
                acc[m].append(float(accuracy_score(y_test, pred)))
        for m in methods:
            out[m][str(n)] = dict(f1_mean=float(np.mean(f1[m])), f1_std=float(np.std(f1[m])), accuracy_mean=float(np.mean(acc[m])),
                                  n_labels=float(np.mean(n_lab)), draws=reps, f1=f1[m])
    return out


def read_ids(path) -> set:
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def from_caches(args):
    """``{split: (ids, classes, {feature: array})}`` for the pool (train) and test splits of the caches."""
    from experiments.data import ANOMALY_CLASSES
    from experiments.eval.common_eval import star_tables

    over = argparse.Namespace(data=args.data, max_rows=args.max_rows, n_sim=args.n_sim)
    _, _, tables = star_tables(args.latents, args.test_latents, over)
    for item in args.extra_features:
        name, folder = item.split("=", 1)
        for s in ("train", "test"):
            z = np.load(Path(folder) / f"{s}.npz", allow_pickle=True)
            by_id = {str(i): k for k, i in enumerate(z["ids"])}
            rows = np.array([by_id.get(str(i), -1) for i in tables[s]["ids"]])
            f = np.where(rows[:, None] >= 0, z["features"][np.clip(rows, 0, None)], -1.0).astype(np.float32)
            tables[s]["features"][name] = np.nan_to_num(f, nan=-3.0, posinf=1e6, neginf=-1e6)
            print(f"[{name}] {s}: {int((rows >= 0).sum())} of {len(rows)} stars matched", flush=True)
    out = {}
    for s in ("train", "test"):
        tab = tables[s]
        keep = ~np.isin(tab["fine"], ANOMALY_CLASSES)
        out[s] = (np.asarray(tab["ids"], dtype=str)[keep], tab["fine"][keep], {f: np.asarray(tab["features"][f])[keep] for f in args.features + [i.split("=", 1)[0] for i in args.extra_features]})
    return out


def from_files(sets):
    """The same from ``NAME=DIR`` folders. The stars of the first set, in its order; every other set must
    hold all of them."""
    out = {}
    for s in ("train", "test"):
        ids = labels = None
        feats = {}
        for item in sets:
            name, folder = item.split("=", 1)
            z = np.load(Path(folder) / f"{s}.npz", allow_pickle=True)
            z_ids = np.asarray(z["ids"]).astype(str)
            if ids is None:
                ids, labels = z_ids, np.asarray(z["labels"]).astype(str)
                rows = np.arange(len(ids))
            else:
                by_id = {i: k for k, i in enumerate(z_ids)}
                missing = [i for i in ids if i not in by_id]
                if missing:
                    raise SystemExit(f"{name} ({s}): {len(missing)} stars of the first set are missing, e.g. {missing[:3]}")
                rows = np.array([by_id[i] for i in ids])
            feats[name] = np.nan_to_num(np.asarray(z["features"], np.float32)[rows], nan=0.0, posinf=1e6, neginf=-1e6)
        out[s] = (ids, labels, feats)
    return out


def run(args):
    t0 = time.time()
    if bool(args.sets) == bool(args.latents):
        raise SystemExit("give either --sets, or --latents with --test-latents")
    if args.latents and not args.test_latents:
        raise SystemExit("--latents needs --test-latents")
    splits = from_files(args.sets) if args.sets else from_caches(args)
    cmap = json.loads(Path(args.class_map).read_text()) if args.class_map else None
    excluded = read_ids(args.exclude_ids) if args.exclude_ids else set()
    counts = {}
    for s in ("train", "test"):
        ids, cls, feats = splits[s]
        keep = np.ones(len(ids), dtype=bool)
        if cmap is not None:
            keep &= np.isin(cls, list(cmap))
        n_map = int((~keep).sum())
        if s == "test" and excluded:
            keep &= ~np.isin(ids, list(excluded))
        counts[s] = dict(stars=int(keep.sum()), dropped_by_class_map=n_map, dropped_by_exclude_ids=int(len(ids) - n_map - keep.sum()))
        cls = cls[keep] if cmap is None else np.array([cmap[c] for c in cls[keep]], dtype=str)
        splits[s] = (ids[keep], cls, {f: x[keep] for f, x in feats.items()})
    labels = sorted(set(splits["train"][1].tolist()))
    index = {c: i for i, c in enumerate(labels)}
    unknown = ~np.isin(splits["test"][1], labels)
    if unknown.any():  # a test class without a pool star cannot be learned
        ids, cls, feats = splits["test"]
        counts["test"]["dropped_class_not_in_pool"] = int(unknown.sum())
        counts["test"]["stars"] -= int(unknown.sum())
        splits["test"] = (ids[~unknown], cls[~unknown], {f: x[~unknown] for f, x in feats.items()})
    y_pool = np.array([index[c] for c in splits["train"][1]])
    y_test = np.array([index[c] for c in splits["test"][1]])
    pool_n = {c: int((y_pool == i).sum()) for c, i in index.items()}
    test_n = {c: int((y_test == i).sum()) for c, i in index.items()}
    capped = {str(n): [c for c in labels if pool_n[c] < n] for n in args.ns if n}
    print(f"{len(labels)} classes; pool {len(y_pool)} stars, test {len(y_test)} stars; {counts}; loaded in {time.time() - t0:.0f}s", flush=True)
    results = {}
    for feat in splits["train"][2]:
        t1 = time.time()
        results[feat] = few_label(splits["train"][2][feat], y_pool, splits["test"][2][feat], y_test, len(labels), args.ns, args.draws, args.methods, args.seed, args.natural)
        print(f"[{feat}] dim {splits['train'][2][feat].shape[1]}, {time.time() - t1:.0f}s: " + "  ".join(f"{m} " + " ".join(f"{n}:{results[feat][m][str(n)]['f1_mean']:.3f}" for n in args.ns) for m in args.methods), flush=True)
    summary = dict(latents=args.latents, test_latents=args.test_latents, sets=args.sets, labels=labels, pool_per_class=pool_n, test_per_class=test_n,
                   counts=counts, classes_smaller_than_n=capped, ns=args.ns, draws=args.draws, methods=args.methods, seed=args.seed, natural=args.natural,
                   class_map=args.class_map, exclude_ids=args.exclude_ids, results=results, seconds=time.time() - t0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "results.json", summary)
    head = " | ".join("all" if n == 0 else str(n) for n in args.ns)
    md = [f"# Macro F1 with few labels ({len(labels)} classes, {counts['test']['stars']} test stars, {args.draws} draws; mean ± spread over the draws)\n",
          f"Labels per class{' (random draws of n x classes stars)' if args.natural else ''}.\n", f"| features | readout | {head} |", "|---|---|" + "---|" * len(args.ns)]
    for feat, r in results.items():
        for m in args.methods:
            md.append(f"| {feat} | {m} | " + " | ".join(f"{r[m][str(n)]['f1_mean']:.3f}" + ("" if n == 0 else f" ± {r[m][str(n)]['f1_std']:.3f}") for n in args.ns) + " |")
    if any(capped.values()):
        md.append("\nClasses with fewer pool stars than n (used in full): " + "; ".join(f"n = {n}: {', '.join(c)}" for n, c in capped.items() if c))
    for s, c in counts.items():
        md.append(f"\n{s}: {c}")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out} in {time.time() - t0:.0f}s")
    return summary


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
