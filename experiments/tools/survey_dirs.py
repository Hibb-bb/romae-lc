"""The cheap check: take the directions that separate the surveys out of the states, then transfer.

Fit a class probe on one survey and score it on another, as experiments.eval.card_xsurvey does, but
first try to take the survey apart from the star:

- ``raw``      the vectors as the card uses them (this reproduces the card's number).
- ``center``   subtract each survey's OWN mean token, measured on its train stars.
- ``zscore``   subtract the mean and divide by the scatter, per survey, per dimension.
- ``meandiff`` project out the ONE direction the two surveys' mean tokens differ along.
- ``projK``    project out the top K directions a logistic regression uses to tell the surveys apart
               (deflated K times so they are orthogonal). Kept as the FAILED-REMOVAL CONTROL: the
               discriminative direction is about inv(cov) @ delta-mu, which in an anisotropic
               covariance is nearly orthogonal to the offset itself, so the survey readout barely
               moves. A variant whose readout stays high has removed nothing, and a flat transfer
               number under it says nothing about the states.

``center`` and ``zscore`` use the survey label of a star when they are applied. ``meandiff`` and
``projK`` are ONE linear map applied to every vector and never look at which survey a star came from,
so they claim the stronger thing.

Two survey readouts are reported for every variant, on held-out stars:

- ``linear``: a logistic regression. After ``meandiff`` it must fall to chance BY CONSTRUCTION -- the
  offset it keys on is gone -- so on its own it proves nothing.
- ``mlp``: one hidden layer. This is the one that says whether the survey is still in the state.

Chance is 0.5 (the two surveys contribute the same number of stars).

The means, the directions and both readouts are measured on TRAIN stars only. No class label is read to
build them. The output says how many stars of each survey went into them.

    python -m experiments.tools.survey_dirs --fit RUN/latents_min2_ZTF.pt \
        --score RUN/latents_min2_ASASSN_test.pt --target-fit RUN/latents_min2_ASASSN.pt \
        --dir-b RUN/latents_min2_ASASSN.pt --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.eval import card_class
from experiments.eval.card_xsurvey import class_list, load_cache, match, star_table, survey_name, take
from experiments.eval.common_eval import eval_device, git_commit

CAP = 200_000  # tokens per survey for the direction fit; more does not move the mean


# ------------------------------------------------------------------ the directions and the readouts


def mean_direction(a, b):
    """The one direction the two surveys' mean tokens differ along, normalised. ``[1, d]``."""
    d = a.mean(0) - b.mean(0)
    n = float(np.linalg.norm(d))
    return (d / n)[None, :] if n > 1e-9 else np.zeros((0, a.shape[1]))


def discriminative_directions(a, b, k, seed=0, cap=50_000):
    """``k`` orthonormal directions a logistic regression uses to tell the rows apart (deflated).

    ``cap`` rows per survey: k fits of lbfgs on every token would cost hours and the direction is
    settled long before that."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    if len(a) > cap:
        a = a[rng.choice(len(a), cap, replace=False)]
    if len(b) > cap:
        b = b[rng.choice(len(b), cap, replace=False)]
    x = np.concatenate([a, b]).astype(np.float64)
    y = np.concatenate([np.zeros(len(a), int), np.ones(len(b), int)])
    W = np.zeros((0, x.shape[1]))
    for _ in range(k):
        xp = x - (x @ W.T) @ W if len(W) else x
        w = LogisticRegression(max_iter=1000, random_state=seed).fit(xp, y).coef_[0]
        if len(W):
            w = w - W.T @ (W @ w)
        n = float(np.linalg.norm(w))
        if n < 1e-9:
            break
        W = np.vstack([W, w / n])
    return W


def survey_readouts(a, b, seed=0):
    """Can the survey still be read off the star vector? Fitted on half the stars, scored on the other
    half. ``linear``: logistic regression. ``mlp``: one hidden layer -- the one that matters after a
    variant that removes an offset. 0.5 is chance; both surveys bring the same number of stars."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.neural_network import MLPClassifier

    n = min(len(a), len(b))
    if n < 20:
        return {"note": f"only {n} stars in both surveys: the readouts are skipped"}
    h = n // 2
    x_tr = np.concatenate([a[:h], b[:h]]).astype(np.float64)
    y_tr = np.concatenate([np.zeros(h, int), np.ones(h, int)])
    x_te = np.concatenate([a[h:n], b[h:n]]).astype(np.float64)
    y_te = np.concatenate([np.zeros(n - h, int), np.ones(n - h, int)])
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    out = {"n_train_stars": int(h), "n_test_stars": int(n - h), "chance": 0.5}
    lin = LogisticRegression(max_iter=2000, random_state=seed).fit(x_tr, y_tr)
    out["linear"] = float(balanced_accuracy_score(y_te, lin.predict(x_te)))
    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=seed, early_stopping=True).fit(x_tr, y_tr)
    out["mlp"] = float(balanced_accuracy_score(y_te, mlp.predict(x_te)))
    return out


# ------------------------------------------------------------- the class probe, keeping predictions


def probe_with_preds(task, tabs, Z, labels, args, dev, t0, truth):
    """``card_class.star_probe`` unchanged, plus the test predictions of every seed.

    The probe itself is not reimplemented here: ``card_class.scores`` is wrapped so the arrays it is
    handed are recorded, and the calls whose truth is the TEST truth are kept (validation is scored
    every epoch with a different truth array). That keeps this identical to the card's probe."""
    seen = []
    real = card_class.scores

    def spy(t, pred, y, lab=None):
        if truth is not None:
            seen.append((np.asarray(pred), np.asarray(y)))
        return real(t, pred, y, lab)

    card_class.scores = spy
    try:
        res = card_class.star_probe(task, tabs, Z, labels, args, dev, t0)
    finally:
        card_class.scores = real
    preds = [] if truth is None else [p for p, y in seen if y.shape == truth.shape and np.array_equal(y, truth)]
    return {k.split("/", 1)[1]: v for k, v in res.items()}, preds


def confusion(pred, truth, labels):
    """Rows: the true class. Columns: the predicted class. Counts, and the row-normalised share."""
    y = np.asarray(pred)
    y = y.argmax(1) if y.ndim > 1 else y
    m = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(truth, y):
        if 0 <= t < len(labels) and 0 <= p < len(labels):
            m[t, p] += 1
    row = m.sum(1, keepdims=True)
    return dict(labels=list(labels), counts=m.tolist(),
                share=np.divide(m, np.maximum(row, 1)).round(4).tolist())


def print_confusion(title, m):
    labels = m["labels"]
    w = max(8, max(len(l) for l in labels) + 1)
    print(f"  {title}")
    print("    " + "true\\pred".ljust(w) + "".join(l.rjust(w) for l in labels) + "   n")
    for i, l in enumerate(labels):
        row = m["counts"][i]
        print("    " + l.ljust(w) + "".join(f"{v:>{w}d}" for v in row) + f"   {sum(row)}")


# ------------------------------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", required=True, help="cache with the train and validation splits of the fit survey")
    p.add_argument("--score", required=True, help="test cache of the survey the probe is scored on")
    p.add_argument("--target-fit", required=True, help="cache with the TRAIN stars of the score survey (inputs only, no labels)")
    p.add_argument("--dir-b", default=None,
                   help="the OTHER end of the survey axis for meandiff/projK and the readouts "
                        "(default: --target-fit). A within-survey control passes the axis of the "
                        "transfer it is a control for, else the difference is zero and nothing is removed")
    p.add_argument("--proj-cap", type=int, default=50_000, help="projK: tokens per survey for each logistic fit")
    p.add_argument("--ks", type=int, nargs="*", default=[16], help="projK: how many discriminative directions (the failed-removal control)")
    p.add_argument("--variants", nargs="*", default=None, help="only these variants (default: all)")
    p.add_argument("--tasks", nargs="+", default=["class"], choices=["class", "logp"])
    p.add_argument("--confusion", nargs="*", default=["raw", "meandiff"], help="variants whose confusion matrix is printed and stored")
    p.add_argument("--out", required=True)
    card_class.add_probe_args(p)
    p.set_defaults(pools=["mean"])
    args = p.parse_args(argv)

    t0 = time.time()
    dev = eval_device()
    rng = np.random.default_rng(0)
    paths = {}

    def cache(path):
        if path not in paths:
            paths[path] = load_cache(path)
        return paths[path]

    fit, score, tgt = cache(args.fit), cache(args.score), cache(args.target_fit)
    dirb = cache(args.dir_b) if args.dir_b else tgt
    name = f"{survey_name(fit)}_to_{survey_name(score)}"
    axis = f"{survey_name(fit)} vs {survey_name(dirb)}"
    print(f"[{name}] fit {args.fit}; score {args.score}; survey axis {axis} ({args.dir_b or args.target_fit}); device {dev}", flush=True)

    # ---- star tables and the card's split rules (a scored star never fits or picks)
    tabs = {s: star_table(fit, s) for s in ("train", "validation")}
    tabs["test"] = star_table(score, "test")
    test_ids = set(tabs["test"]["ids"].tolist())
    for s in ("train", "validation"):
        tabs[s] = take(tabs[s], np.array([i not in test_ids for i in tabs[s]["ids"]], dtype=bool))
    train_ids = set(tabs["train"]["ids"].tolist())
    tabs["validation"] = take(tabs["validation"], np.array([i not in train_ids for i in tabs["validation"]["ids"]], dtype=bool))
    labels, class_info = class_list(tabs["train"]["fine"], tabs["test"]["fine"])
    n = {f"{s}_stars_used": int(len(tabs[s]["ids"])) for s in tabs}
    print(f"[{name}] {len(labels)} classes: {labels}", flush=True)
    print(f"[{name}] stars: " + ", ".join(f"{s} {n[f'{s}_stars_used']}" for s in ("train", "validation", "test")), flush=True)

    # ---- the card's feature space: standardised by the fit train tokens
    zfit = fit["z"].float()
    tr_rows = np.concatenate([np.asarray(r) for r in tabs["train"]["rows"]])
    mu, sd = zfit[tr_rows].mean(0), zfit[tr_rows].std(0) + 1e-6
    munp, sdnp = mu.numpy(), sd.numpy()
    Zfit = ((zfit - mu) / sd).numpy()
    del zfit
    Ztest = ((score["z"].float() - mu) / sd).numpy()
    Ztgt = Zfit if args.target_fit == args.fit else ((tgt["z"].float() - mu) / sd).numpy()
    Zb = Ztgt if (args.dir_b or args.target_fit) == args.target_fit else ((dirb["z"].float() - mu) / sd).numpy()

    # ---- TRAIN tokens of each side of the axis; no class label is read to build these
    def train_rows(c, Z):
        tab = star_table(c, "train")
        return tab, np.concatenate([np.asarray(r) for r in tab["rows"]])

    tgt_tab, tgt_rows = train_rows(tgt, Ztgt)
    b_tab, b_rows = (tgt_tab, tgt_rows) if Zb is Ztgt else train_rows(dirb, Zb)

    def cap(rows):
        return rows if len(rows) <= CAP else rng.choice(rows, size=CAP, replace=False)

    A_rows, B_rows = cap(tr_rows), cap(b_rows)
    A, B = Zfit[A_rows], Zb[B_rows]
    n["direction_fit_survey"] = survey_name(fit)
    n["direction_other_survey"] = survey_name(dirb)
    n["direction_stars_fit_survey"] = int(len(tabs["train"]["ids"]))
    n["direction_stars_other_survey"] = int(len(b_tab["ids"]))
    n["direction_tokens_fit_survey"] = int(len(A_rows))
    n["direction_tokens_other_survey"] = int(len(B_rows))
    print(f"[{name}] survey axis from TRAIN stars only, no class labels: "
          f"{survey_name(fit)} {n['direction_stars_fit_survey']} stars / {len(A_rows)} tokens; "
          f"{survey_name(dirb)} {n['direction_stars_other_survey']} stars / {len(B_rows)} tokens", flush=True)

    # ---- the readouts need the SAME stars in both surveys, as star vectors
    ja, jb = match(tabs["train"]["ids"], b_tab["ids"])
    ro_rows_a = [np.asarray(tabs["train"]["rows"][i]) for i in ja]
    ro_rows_b = [np.asarray(b_tab["rows"][i]) for i in jb]
    n["readout_stars_in_both"] = int(len(ro_rows_a))
    print(f"[{name}] survey readouts on {len(ro_rows_a)} stars present in both surveys", flush=True)

    def star_means(Z, rows):
        return np.stack([Z[r].mean(0) for r in rows]) if len(rows) else np.zeros((0, Z.shape[1]), np.float32)

    # ---- the test truth, for the confusion matrices
    lab = {l: i for i, l in enumerate(labels)}
    keep_te = np.isin(tabs["test"]["fine"], labels)
    truth = np.array([lab.get(c, -1) for c in tabs["test"]["fine"]])[np.flatnonzero(keep_te)]

    variants = {"raw": None, "center": "center", "zscore": "zscore", "meandiff": "meandiff",
                **{f"proj{k}": ("proj", k) for k in args.ks}}
    if args.variants:
        variants = {k: v for k, v in variants.items() if k in args.variants}

    out = dict(name=name, axis=axis, fit=args.fit, score=args.score, target_fit=args.target_fit,
               dir_b=args.dir_b or args.target_fit, commit=git_commit(), labels=labels, classes=class_info,
               n=n, probe=dict(pools=args.pools, seeds=args.seeds, epochs=args.epochs), variants={})

    for vname, spec in variants.items():
        tv = time.time()
        if spec is None:
            Zf, Zt, Za, Zbb = Zfit, Ztest, Zfit, Zb
        elif spec in ("center", "zscore"):
            amu, bmu = A.mean(0), B.mean(0)
            tmu = Ztgt[cap(tgt_rows)].mean(0)
            if spec == "center":
                Zf, Zt, Za, Zbb = Zfit - amu, Ztest - tmu, Zfit - amu, Zb - bmu
            else:
                asd = A.std(0) + 1e-6
                bsd = B.std(0) + 1e-6
                tsd = Ztgt[cap(tgt_rows)].std(0) + 1e-6
                Zf, Zt, Za, Zbb = (Zfit - amu) / asd, (Ztest - tmu) / tsd, (Zfit - amu) / asd, (Zb - bmu) / bsd
        else:
            W = mean_direction(A, B) if spec == "meandiff" else discriminative_directions(A, B, spec[1], cap=args.proj_cap)
            print(f"[{name}] {vname}: {len(W)} direction(s) removed", flush=True)
            cut = lambda X: X - (X @ W.T) @ W if len(W) else X
            Zf, Zt, Za, Zbb = cut(Zfit), cut(Ztest), cut(Zfit), cut(Zb)

        Z = {"train": torch.from_numpy(np.ascontiguousarray(Zf)).float(),
             "test": torch.from_numpy(np.ascontiguousarray(Zt)).float()}
        Z["validation"] = Z["train"]
        rec = {}
        for task in args.tasks:
            res, preds = probe_with_preds(task, tabs, Z, labels, args, dev, t0, truth if task == "class" else None)
            rec[task] = res
            if task == "class" and preds and vname in args.confusion:
                rec["confusion"] = confusion(preds[-1], truth, labels)
                rec["confusion"]["seed"] = args.seeds[-1]
        rec["survey_readout"] = survey_readouts(star_means(Za, ro_rows_a), star_means(Zbb, ro_rows_b))
        rec["seconds"] = time.time() - tv
        out["variants"][vname] = rec
        f1 = rec["class"]["mean"]["mean_std"]["macro_f1"] if "class" in rec else [float("nan")] * 2
        ac = rec["class"]["mean"]["mean_std"]["acc"] if "class" in rec else [float("nan")] * 2
        ro = rec["survey_readout"]
        print(f"[{name}] {vname:9s} macro_f1 {f1[0]:.4f} ± {f1[1]:.4f}   acc {ac[0]:.4f} ± {ac[1]:.4f}   "
              f"survey linear {ro.get('linear', float('nan')):.4f}  mlp {ro.get('mlp', float('nan')):.4f}   ({rec['seconds']:.0f}s)", flush=True)
        if "confusion" in rec:
            print_confusion(f"[{name}] {vname}: confusion (seed {rec['confusion']['seed']})", rec["confusion"])
        del Z, Zf, Zt, Za, Zbb

    out["seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out} in {out['seconds']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
