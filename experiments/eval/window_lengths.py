"""A quick read of one encoder at several window lengths (the evaluation rule of docs/PLAN.md: 100, 250 and
1,000 days). For every latent cache (one per length, splits train and validation, written by
``experiments.eval.encode --window DAYS``): the state of a star is the mean of its window latents; a
logistic regression reads the class (macro F1) and a ridge reads log10 of the period (R2), both fitted on
the training stars and scored on the validation stars. Also the two numbers of the table header: the median
number of points per window, and the share of stars that have a window at all.

    python -m experiments.eval.window_lengths --latents NAME_w100.pt NAME_w250.pt NAME_w1000.pt --out OUT.json

CPU only. Nothing is tuned. The catalogue period is used as the answer only."""

import argparse
import json

import numpy as np
import torch


def star_states(d, split):
    """Mean state, number of windows, class label and period of every star of a split."""
    ptr = d["ptr"][split].numpy()
    o = d["objects"][split]
    n = len(o["gaia_id"])
    z = d["z"]
    mu, nw = np.zeros((n, z.shape[1]), np.float32), np.zeros(n, int)
    for i in range(min(n, len(ptr) - 1)):
        a, b = int(ptr[i]), int(ptr[i + 1])
        if b > a:
            mu[i], nw[i] = z[a:b].float().mean(0).numpy(), b - a
    return mu, nw, o["label"].numpy(), o["period"].numpy().astype(float), np.array(o["fine"]), (int(ptr[0]), int(ptr[min(n, len(ptr) - 1)]))


def read(path, slow=100.0):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import f1_score, r2_score
    from sklearn.preprocessing import StandardScaler

    d = torch.load(path, map_location="cpu", weights_only=False)
    (xt, nt, yt, pt, _, _), (xv, nv, yv, pv, fv, (a, b)) = star_states(d, "train"), star_states(d, "validation")
    kt, kv = nt > 0, nv > 0
    sc = StandardScaler().fit(xt[kt])
    Xt, Xv = sc.transform(xt[kt]), sc.transform(xv[kv])
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xt, yt[kt])
    pred = clf.predict(Xv)
    names = d["meta"]["classes"]
    per_class = {names[c]: float(f1_score(yv[kv] == c, pred == c)) for c in np.unique(yv[kv])}
    ok_t, ok_v = np.isfinite(pt[kt]) & (pt[kt] > 0), np.isfinite(pv[kv]) & (pv[kv] > 0)
    lp = Ridge(alpha=10.0).fit(Xt[ok_t], np.log10(pt[kt][ok_t])).predict(Xv[ok_v])
    truth = np.log10(pv[kv][ok_v])
    sl = truth > np.log10(slow)
    tok = d["n_tokens"][a:b].numpy()
    return dict(window=float(d["meta"]["window"]), points_per_window=float(np.median(tok)) if len(tok) else float("nan"),
                windows_per_star=float(np.median(nv[kv])) if kv.any() else 0.0,
                stars_with_a_window=float(kv.mean()), n_validation=int(kv.sum()), n_train=int(kt.sum()),
                class_macro_f1=float(f1_score(yv[kv], pred, average="macro")), class_accuracy=float((pred == yv[kv]).mean()), class_f1=per_class,
                period_r2=float(r2_score(truth, lp)), period_within_10pct=float(np.mean(np.abs(lp - truth) < np.log10(1.1))),
                slow=dict(n=int(sl.sum()), share_with_a_window=float(kv[np.isfinite(pv) & (pv > slow)].mean()) if (pv > slow).any() else float("nan"),
                          median_abs_dex=float(np.median(np.abs(lp - truth)[sl])) if sl.any() else float("nan"),
                          within_30pct=float(np.mean(np.abs(lp - truth)[sl] < np.log10(1.3))) if sl.any() else float("nan")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--slow", type=float, default=100.0, help="stars with a longer catalogue period (days) are also scored alone")
    a = ap.parse_args(argv)
    res = {}
    for path in a.latents:
        r = res[path] = read(path, a.slow)
        print(f"{path.split('/')[-1]:28s} window {r['window']:6g} d | points per window {r['points_per_window']:5.0f}  windows per star {r['windows_per_star']:4.0f}  "
              f"stars with a window {r['stars_with_a_window']:.3f} | class macro F1 {r['class_macro_f1']:.3f}  acc {r['class_accuracy']:.3f} | "
              f"log P R2 {r['period_r2']:.3f} | P > {a.slow:g} d: n {r['slow']['n']}, with a window {r['slow']['share_with_a_window']:.2f}, "
              f"median error {r['slow']['median_abs_dex']:.2f} dex, within 30 % {r['slow']['within_30pct']:.2f}", flush=True)
        print("     class F1: " + "  ".join(f"{k} {v:.2f}" for k, v in r["class_f1"].items()), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)
    return res


if __name__ == "__main__":
    main()
