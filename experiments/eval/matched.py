"""The same stars in two surveys: is a star hard, or is the survey hard?

Two surveys A and B hold the same star (matched by the Gaia id). The star is the same, so every difference
between what a frozen encoder gives for A and for B comes from the survey: its cadence, noise, bands and
length. Two commands.

``errors`` reads the per-star answers of the readouts (``card_xsurvey --save-pred``), all on the SAME stars:

- ``--a``: the readout fitted on A's own train stars, scored on A;
- ``--b``: the readout fitted on B's own train stars, scored on B;
- ``--b-strict`` (optional): a readout fitted without B (on the surveys the encoder was trained on), scored on B;
- ``--a-strict`` (optional): a readout fitted without A, scored on A.

It reports, for the class (macro F1, accuracy) and for the period (share within 10 %):

1. ``scores``: every readout on the matched stars.
2. ``costs``: ``data`` = A own minus B own (the star is the same and each readout knows its survey, so this is
   what the data of B lose); ``shift`` = B own minus B strict (the information is in B's features, but a
   readout from other surveys does not find it). With a 95 % interval from resampling stars (paired).
3. ``agreement``: the four shares both right / only A right / only B right / both wrong of the two own
   readouts; the share expected if the errors were independent; phi (0 = independent, 1 = the same stars
   fail); P(B wrong | A wrong) next to P(B wrong | A right); and, of the stars both get wrong, the share
   where both name the SAME wrong class (the star looks like that class in both surveys).
4. ``per_class``: recall of every class for each readout.
5. ``by_points`` (with ``--cache-a`` and ``--cache-b``): the stars A gets right, in four groups by the
   number of points B has per window: the share B gets wrong in each group.

Seeds are paired (seed i of A with seed i of B) and the numbers are the mean over seeds.

``period`` runs the encoder's period layer on the matched stars of A and of B and compares the two
frequencies. It needs no readout and no label: the period is a fact about the star, so the two must agree.
It reports the hit rate of each survey against the catalogue, the share of stars where A and B agree with each
other (within 10 % and 1 %, also allowing the double and the half), and of the stars where both miss the
catalogue the share where they still agree with each other. The catalogue period is used for scoring only.

    python -m experiments.eval.matched errors --a own_ZTF.npz --b own_ATLAS.npz --b-strict seen_ATLAS.npz \\
        --names ZTF ATLAS --out experiments/results/matched/RUN_ZTF_ATLAS_errors.json
    python -m experiments.eval.matched period --ckpt R/mae.pt --data-a D/ZTFxPC --data-b D/ATLASxPC \\
        --names ZTF ATLAS --out experiments/results/matched/RUN_ZTF_ATLAS_period.json
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments.eval.common_eval import git_commit, period_hits, write_json

# ----------------------------------------------------------------------------------------------- scores


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro F1 over the classes 0..k-1 (a class with no star and no prediction counts as 0, as in sklearn
    with ``zero_division=0``)."""
    conf = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(np.float64)
    tp = np.diag(conf)
    denom = conf.sum(0) + conf.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def four_way(a: np.ndarray, b: np.ndarray) -> dict:
    """``a`` and ``b``: is the star right in A, in B (boolean). The four shares and what they say."""
    a, b = a.astype(bool), b.astype(bool)
    ra, rb = float(a.mean()), float(b.mean())
    both_wrong = float((~a & ~b).mean())
    sd = np.sqrt(ra * (1 - ra) * rb * (1 - rb))
    out = dict(
        n=int(len(a)),
        both_right=float((a & b).mean()), only_a_right=float((a & ~b).mean()), only_b_right=float((~a & b).mean()), both_wrong=both_wrong,
        both_wrong_if_independent=float((1 - ra) * (1 - rb)),
        phi=float((float((a & b).mean()) - ra * rb) / sd) if sd > 0 else float("nan"),
        b_wrong_given_a_wrong=float((~b[~a]).mean()) if (~a).any() else float("nan"),
        b_wrong_given_a_right=float((~b[a]).mean()) if a.any() else float("nan"),
        a_wrong_given_b_wrong=float((~a[~b]).mean()) if (~b).any() else float("nan"),
        a_wrong_given_b_right=float((~a[b]).mean()) if b.any() else float("nan"),
    )
    return out


def mean_dicts(ds: list[dict]) -> dict:
    """The mean of each number over a list of dicts with the same keys (the seeds)."""
    return {k: (ds[0][k] if isinstance(ds[0][k], int) else float(np.nanmean([d[k] for d in ds]))) for k in ds[0]}


def interval(vals) -> list[float]:
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ------------------------------------------------------------------------------------------ errors


def load_pred(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def align(preds: dict) -> tuple[dict, np.ndarray]:
    """The readouts cut down to the stars every one of them has, in the same order. Returns the cut
    readouts and the ids."""
    ids = None
    for p in preds.values():
        s = set(p["ids"].tolist())
        ids = s if ids is None else ids & s
    order = np.array(sorted(ids))
    out = {}
    for name, p in preds.items():
        where = {i: k for k, i in enumerate(p["ids"].tolist())}
        rows = np.array([where[i] for i in order], dtype=np.int64)
        out[name] = {k: (v[:, rows] if k.endswith("_pred") else v[rows] if k != "labels" else v) for k, v in p.items()}
    return out, order


def class_block(preds: dict, boot: int, rng) -> dict:
    """Everything about the class for the aligned readouts ``a``, ``b`` and, when there, the strict ones."""
    labels = sorted(set.intersection(*[set(p["labels"].tolist()) for p in preds.values()]))
    lab = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    fine = preds["a"]["fine"]
    y_all = np.array([lab.get(c, -1) for c in fine.tolist()])
    seeds = min(p["class_pred"].shape[0] for p in preds.values())
    # a star is scored when its class is in the list and every readout gave it an answer in the list
    pidx = {}
    ok = y_all >= 0
    for name, p in preds.items():
        to_common = np.array([lab.get(c, -1) for c in p["labels"].tolist()] + [-1])  # the last entry: no answer (-1)
        pidx[name] = to_common[p["class_pred"][:seeds]]
        ok &= (pidx[name] >= 0).all(0)
    y = y_all[ok]
    pidx = {name: v[:, ok] for name, v in pidx.items()}
    n = int(ok.sum())
    out = dict(labels=labels, n_stars=n, n_dropped=int((~ok).sum()), seeds=int(seeds))
    f1 = lambda name, rows=slice(None): float(np.mean([macro_f1(y[rows], pidx[name][s][rows], k) for s in range(seeds)]))
    acc = lambda name: float(np.mean([(pidx[name][s] == y).mean() for s in range(seeds)]))
    out["scores"] = {name: dict(macro_f1=f1(name), acc=acc(name)) for name in preds}
    pairs = dict(data=("a", "b"))
    if "b_strict" in preds:
        pairs["shift"] = ("b", "b_strict")
    if "a_strict" in preds:
        pairs["shift_on_a"] = ("a", "a_strict")
    draws = [rng.integers(0, n, n) for _ in range(boot)]
    out["costs"] = {}
    for cost, (hi, lo) in pairs.items():
        d = [f1(hi, r) - f1(lo, r) for r in draws]
        out["costs"][cost] = dict(of=f"{hi} minus {lo}", macro_f1=f1(hi) - f1(lo), macro_f1_95=interval(d) if d else None,
                                  acc=acc(hi) - acc(lo))  # fmt: skip
    right = {name: pidx[name] == y for name in preds}
    out["agreement"] = mean_dicts([four_way(right["a"][s], right["b"][s]) for s in range(seeds)])
    same = []
    for s in range(seeds):
        bw = ~right["a"][s] & ~right["b"][s]
        same.append(float((pidx["a"][s][bw] == pidx["b"][s][bw]).mean()) if bw.any() else float("nan"))
    out["agreement"]["both_wrong_same_class"] = float(np.nanmean(same))
    if "b_strict" in preds:
        out["agreement_own_b_vs_strict_b"] = mean_dicts([four_way(right["b"][s], right["b_strict"][s]) for s in range(seeds)])
    out["per_class"] = {
        c: dict(n=int((y == i).sum()), **{name: float(np.mean([right[name][s][y == i].mean() for s in range(seeds)])) if (y == i).any() else float("nan") for name in preds})
        for i, c in enumerate(labels)
    }
    return out, ok, right


def period_block(preds: dict, boot: int, rng, tol: float = 0.1) -> dict:
    """The same for the period readout: a star is right when the readout is within ``tol`` of its period."""
    if not all("logp_pred" in p for p in preds.values()):
        return None
    seeds = min(p["logp_pred"].shape[0] for p in preds.values())
    y = preds["a"]["logp"]
    ok = np.isfinite(y)
    for p in preds.values():
        ok &= np.isfinite(p["logp_pred"][:seeds]).all(0)
    y = y[ok]
    right = {name: np.abs(10 ** (p["logp_pred"][:seeds][:, ok] - y) - 1) < tol for name, p in preds.items()}
    resid = {name: p["logp_pred"][:seeds][:, ok] - y for name, p in preds.items()}
    n = int(ok.sum())
    hit = lambda name, rows=slice(None): float(right[name][:, rows].mean())
    out = dict(n_stars=n, tolerance=tol, seeds=int(seeds))
    out["scores"] = {name: dict(within=hit(name), r2=float(np.mean([1 - np.mean(resid[name][s] ** 2) / np.var(y) for s in range(seeds)]))) for name in preds}
    pairs = dict(data=("a", "b"))
    if "b_strict" in preds:
        pairs["shift"] = ("b", "b_strict")
    if "a_strict" in preds:
        pairs["shift_on_a"] = ("a", "a_strict")
    draws = [rng.integers(0, n, n) for _ in range(boot)]
    out["costs"] = {c: dict(of=f"{hi} minus {lo}", within=hit(hi) - hit(lo), within_95=interval([hit(hi, r) - hit(lo, r) for r in draws]) if draws else None)
                    for c, (hi, lo) in pairs.items()}  # fmt: skip
    out["agreement"] = mean_dicts([four_way(right["a"][s], right["b"][s]) for s in range(seeds)])
    return out


def points_per_star(cache_path, split: str) -> dict:
    """``{gaia id: (valid windows, mean points per valid window)}`` of a latent cache."""
    from experiments.eval.card_xsurvey import load_cache, star_table

    cache = load_cache(cache_path)
    tab = star_table(cache, split)
    nt = cache["n_tokens"].numpy().astype(np.float64)
    return {i: (len(r), float(nt[np.asarray(r)].mean())) for i, r in zip(tab["ids"].tolist(), tab["rows"])}


def by_points(ids, right_a, right_b, pts_b: dict, groups: int = 4) -> list[dict]:
    """The stars A gets right, in ``groups`` equal groups by B's points per window: the share B gets wrong."""
    x = np.array([pts_b.get(i, (0, np.nan))[1] for i in ids.tolist()])
    w = np.array([pts_b.get(i, (0, np.nan))[0] for i in ids.tolist()], dtype=np.float64)
    edges = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, groups + 1))
    rows = []
    for g in range(groups):
        m = (x >= edges[g]) & ((x < edges[g + 1]) if g < groups - 1 else (x <= edges[g + 1]))
        a, b = right_a[:, m], right_b[:, m]
        rows.append(dict(
            points_per_window=[float(edges[g]), float(edges[g + 1])], n=int(m.sum()), windows_median=float(np.median(w[m])) if m.any() else float("nan"),
            a_right=float(a.mean()) if m.any() else float("nan"), b_right=float(b.mean()) if m.any() else float("nan"),
            b_wrong_given_a_right=float((~b[a]).mean()) if a.any() else float("nan"),
        ))  # fmt: skip
    return rows


def run_errors(a) -> dict:
    preds = dict(a=load_pred(a.a), b=load_pred(a.b))
    if a.b_strict:
        preds["b_strict"] = load_pred(a.b_strict)
    if a.a_strict:
        preds["a_strict"] = load_pred(a.a_strict)
    n_in = {k: int(len(p["ids"])) for k, p in preds.items()}
    for k, p in preds.items():
        if "class_pred" not in p:
            raise SystemExit(f"{getattr(a, k)}: no class answers in this file (the card scored no star: {n_in[k]} stars)")
    preds, ids = align(preds)
    rng = np.random.default_rng(a.seed)
    name_a, name_b = a.names
    res = dict(a=name_a, b=name_b, files={k: getattr(a, k) for k in ("a", "b", "b_strict", "a_strict")}, n_stars_in={**n_in, "in_all": int(len(ids))},
               commit=git_commit(), what=dict(a=f"{name_a}, readout fitted on {name_a}", b=f"{name_b}, readout fitted on {name_b}",
                                              b_strict=f"{name_b}, readout fitted without {name_b}", a_strict=f"{name_a}, readout fitted without {name_a}"))  # fmt: skip
    res["class"], ok, right = class_block(preds, a.boot, rng)
    res["period"] = period_block(preds, a.boot, rng)
    if a.cache_b:
        res["class"]["by_points_of_b"] = by_points(ids[ok], right["a"], right["b"], points_per_star(a.cache_b, a.split))
    if a.cache_a:
        res["class"]["by_points_of_a"] = by_points(ids[ok], right["b"], right["a"], points_per_star(a.cache_a, a.split))
    c = res["class"]
    print(f"[{name_a} / {name_b}] {c['n_stars']} matched stars, {len(c['labels'])} classes, {c['seeds']} seeds")
    for k, v in c["scores"].items():
        print(f"  class {k:9s} macro F1 {v['macro_f1']:.3f}  acc {v['acc']:.3f}")
    for k, v in c["costs"].items():
        print(f"  cost {k:11s} ({v['of']}): macro F1 {v['macro_f1']:+.3f}  95 % {v['macro_f1_95']}")
    g = c["agreement"]
    print(f"  both right {g['both_right']:.3f}  only {name_a} {g['only_a_right']:.3f}  only {name_b} {g['only_b_right']:.3f}  both wrong {g['both_wrong']:.3f} "
          f"(if independent {g['both_wrong_if_independent']:.3f})  phi {g['phi']:.3f}")  # fmt: skip
    print(f"  P({name_b} wrong | {name_a} wrong) {g['b_wrong_given_a_wrong']:.3f}   P({name_b} wrong | {name_a} right) {g['b_wrong_given_a_right']:.3f}   "
          f"both wrong with the same class {g['both_wrong_same_class']:.3f}")  # fmt: skip
    if res["period"]:
        p = res["period"]
        print("  period within 10 %: " + "  ".join(f"{k} {v['within']:.3f}" for k, v in p["scores"].items()) + f"  ({p['n_stars']} stars); phi {p['agreement']['phi']:.3f}")
    write_json(a.out, res)
    print("wrote", a.out)
    return res


# ------------------------------------------------------------------------------------------ period


def agree(p_a: np.ndarray, p_b: np.ndarray, p: np.ndarray, tols=(0.1, 0.01)) -> dict:
    """``p_a`` and ``p_b``: the period each survey's curve gives for the same star (NaN = none); ``p``: the catalogue."""
    both = np.isfinite(p_a) & np.isfinite(p_b) & np.isfinite(p) & (p > 0)
    out = dict(n_stars=int(len(p)), n_a=int(np.isfinite(p_a).sum()), n_b=int(np.isfinite(p_b).sum()), n_both=int(both.sum()), tolerances=list(tols))
    if not both.any():
        return out
    a, b, t = p_a[both], p_b[both], p[both]
    _, sa, aa = period_hits(a, t, tols)
    _, sb, ab = period_hits(b, t, tols)
    _, sab, aab = period_hits(a, b, tols)
    out.update(a_vs_catalogue=dict(strict=sa, alias=aa), b_vs_catalogue=dict(strict=sb, alias=ab), a_vs_b=dict(strict=sab, alias=aab))
    hit_a, hit_b = np.abs(a / t - 1) < tols[0], np.abs(b / t - 1) < tols[0]
    out["hits_10"] = four_way(hit_a, hit_b)
    miss = ~hit_a & ~hit_b
    out["both_miss_but_agree_10"] = float((np.abs(a[miss] / b[miss] - 1) < tols[0]).mean()) if miss.any() else float("nan")
    return out


def run_period(a) -> dict:
    import torch  # noqa: F401
    from experiments.checkpoint import load_encoder
    from experiments.data import data_args_from, load_data
    from experiments.eval.card_period import peak_periods
    from experiments.eval.common_eval import eval_device, spectral_layers

    dev = eval_device()
    enc, meta = load_encoder(a.ckpt, "cpu")
    name_a, name_b = a.names
    res = dict(a=name_a, b=name_b, ckpt=a.ckpt, step=meta.step, split=a.split, data=dict(a=a.data_a, b=a.data_b), commit=git_commit())
    if not spectral_layers(enc):
        res["skipped"] = "this encoder has no period layer"
        print(f"{a.ckpt}: no period layer, nothing to compare")
        write_json(a.out, res)
        return res
    del enc
    recs = {}
    for key, root in (("a", a.data_a), ("b", a.data_b)):
        ns = data_args_from(meta.args, argparse.Namespace(data=root, max_rows=a.max_rows, surveys=["all"]))
        recs[key] = load_data(ns, splits=(a.split,))[a.split]
    where = {key: {str(r.meta["id"]): i for i, r in enumerate(rs) if r.meta.get("id") is not None and r.period is not None and np.isfinite(r.period)}
             for key, rs in recs.items()}  # fmt: skip
    ids = sorted(set(where["a"]) & set(where["b"]))
    if a.n and len(ids) > a.n:
        ids = sorted(np.random.default_rng(0).choice(np.array(ids, dtype=object), a.n, replace=False).tolist())
    print(f"{len(ids)} {a.split} stars with a period are in {name_a} and in {name_b}; device {dev}", flush=True)
    p_hat = {}
    for key, name in (("a", name_a), ("b", name_b)):
        idx = [where[key][i] for i in ids]
        p_hat[key], _ = peak_periods(a.ckpt, [recs[key][i] for i in idx], idx, a.split, dev, name)
    p = np.array([float(recs["a"][where["a"][i]].period) for i in ids])
    res["all"] = agree(p_hat["a"], p_hat["b"], p)
    fine = np.array([str(recs["a"][where["a"][i]].meta.get("superclass_str", "?")) for i in ids])
    res["by_superclass"] = {c: agree(p_hat["a"][fine == c], p_hat["b"][fine == c], p[fine == c]) for c in sorted(set(fine.tolist()))}
    r = res["all"]
    if "a_vs_b" in r:
        f = lambda v: "/".join(f"{x:.3f}" for x in v)
        print(f"[{name_a} / {name_b}] {r['n_both']} of {r['n_stars']} stars have a period from both curves ({name_a} {r['n_a']}, {name_b} {r['n_b']})")
        print(f"  against the catalogue, within 10 / 1 %: {name_a} {f(r['a_vs_catalogue']['strict'])}   {name_b} {f(r['b_vs_catalogue']['strict'])}")
        print(f"  {name_a} against {name_b}: {f(r['a_vs_b']['strict'])}  (double and half allowed: {f(r['a_vs_b']['alias'])})")
        h = r["hits_10"]
        print(f"  both hit {h['both_right']:.3f}  only {name_a} {h['only_a_right']:.3f}  only {name_b} {h['only_b_right']:.3f}  both miss {h['both_wrong']:.3f}  "
              f"phi {h['phi']:.3f}; both miss but agree with each other {r['both_miss_but_agree_10']:.3f}")  # fmt: skip
    if a.save:
        np.savez(a.save, ids=np.array(ids, dtype=str), p=p, p_a=p_hat["a"], p_b=p_hat["b"], superclass=fine)
    write_json(a.out, res)
    print("wrote", a.out)
    return res


# -------------------------------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("errors", help="the readouts' answers on the same stars of two surveys")
    e.add_argument("--a", required=True, help="npz of card_xsurvey --save-pred: readout fitted on A, scored on A")
    e.add_argument("--b", required=True, help="readout fitted on B, scored on B")
    e.add_argument("--b-strict", default=None, help="readout fitted without B, scored on B")
    e.add_argument("--a-strict", default=None, help="readout fitted without A, scored on A")
    e.add_argument("--cache-a", default=None, help="latent cache of A (for the table by points)")
    e.add_argument("--cache-b", default=None, help="latent cache of B (for the table by points)")
    e.add_argument("--split", default="validation", help="the split of the caches that was scored")
    e.add_argument("--boot", type=int, default=1000, help="resamples of the stars for the 95 % intervals")
    e.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("period", help="the period layer's frequency on the same stars of two surveys")
    q.add_argument("--ckpt", required=True)
    q.add_argument("--data-a", required=True, help="data folder of A (.../ZTFxPC)")
    q.add_argument("--data-b", required=True)
    q.add_argument("--split", default="validation")
    q.add_argument("--n", type=int, default=0, help="at most this many matched stars (0 = all)")
    q.add_argument("--max-rows", type=int, default=None)
    q.add_argument("--save", default=None, help="npz with every star's id, catalogue period and the two estimates")
    for s in (e, q):
        s.add_argument("--names", nargs=2, default=["A", "B"], help="the names of the two surveys in the output")
        s.add_argument("--out", required=True, help="the JSON file")
    a = p.parse_args(argv)
    return run_errors(a) if a.cmd == "errors" else run_period(a)


if __name__ == "__main__":
    main()
