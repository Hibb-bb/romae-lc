"""Pictures of the embedding: does the frozen encoder lay the stars out by something physical?

Reads latent caches (``experiments.eval.encode``), one per survey, of ONE run. A star's vector in a survey is
the mean of its valid windows. Stars of the ``--split`` (default validation; the test stars are not touched).

    python -m experiments.eval.fig_embed --name RUN \\
        --caches ZTF=experiments/runs/RUN/latents_v2_ZTF.pt ASASSN=.../latents_v2_ASASSN.pt CSS=.../latents_v2_CSS.pt

Figures (``--figs``, default all but ``neighbours``), written to ``--out`` (PNG and PDF):

- ``gradient``: one figure per class (``--classes``; default every class with ``--min-stars`` stars in the
  first survey). Columns: the first survey alone, then with the second added, then the third (the order of
  ``--caches``). Every column is a new 2-D map of that class's stars in those surveys. Top row: coloured by
  log period. Bottom row: coloured by survey. The question: is there a period gradient, and is it still ONE
  gradient when a second and a third survey are added (a shared layout), or does each survey bring its own
  island with its own gradient?
  Every panel also prints two numbers computed in the full latent space, NOT in the 2-D map (a map can show
  structure that is not there): the R2 of log period predicted from the ``--k`` nearest stars, once with any
  neighbour ("all") and once with neighbours from the OTHER surveys only ("across"). The same star is never
  its own neighbour. "across" close to "all": the surveys share the layout. All numbers also go to
  ``NAME_gradient.json``.
- ``class``: one map of every star of every survey; one panel per class, that class in colour on grey.
- ``survey``: the same map coloured by survey, and next to it lines that join the same star in two surveys
  (a random ``--n-lines`` of them). Short lines: the same star lands in the same place.
- ``nuisance``: the same map coloured by the mean number of points per window and by log period. A strong
  gradient in the number of points means the layout follows the data quality.
- ``neighbours`` (needs the light curves, so the data folders the caches were made from): per class one
  query star and the folded light curves of its nearest stars, in its own survey and in another survey.
  The query star is picked by a fixed rule (the star at the median distance from its class centre), not by eye.

``--method``: ``umap`` (needs the package umap-learn), ``tsne`` or ``pca``; ``auto`` (default) takes umap when
it is installed, else tsne, and the figure says which. ``--centre``: subtract each survey's own mean before
anything else (the "centre" move of card_xsurvey), to see the layout without the offset between surveys.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib

import numpy as np
import torch

from experiments.eval.style import AXIS, GRID, INK, INK2, MUTED, plt

# Scatter plots compare every pair of colours, so only the first three slots of the reference palette are
# used (they are validated for all pairs). More groups than three: small panels, one group in colour each.
SLOTS = ("#257de0", "#f47230", "#00b894")
GREY = "#d9d9d6"
RAMP = ("#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e")  # one hue, light to dark (steps 250 to 700)


def ramp():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue_ramp", RAMP)


def load_stars(path: str, split: str, survey: str) -> dict:
    """One row per star of ``split``: the mean latent of its valid windows, and what the cache knows of it."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    if split not in c["objects"]:
        raise SystemExit(f"{path} has no split {split!r} (it has {list(c['objects'])})")
    o, ptr = c["objects"][split], c["ptr"][split].numpy()
    z, nt = c["z"].float().numpy(), c["n_tokens"].numpy()
    ok = nt >= int(c["meta"]["min_tokens"])
    rows, keep = [], []
    for i in range(len(ptr) - 1):
        m = ok[ptr[i] : ptr[i + 1]]
        if m.any():
            rows.append((z[ptr[i] : ptr[i + 1]][m].mean(0), nt[ptr[i] : ptr[i + 1]][m].mean(), int(m.sum())))
            keep.append(i)
    if not rows:
        raise SystemExit(f"{path}: no star of {split} has a valid window")
    period = o["period"].numpy()[keep].astype(np.float64)
    gaia = o.get("gaia_id") or [None] * len(o["label"])
    return dict(
        z=np.stack([r[0] for r in rows]),
        n_points=np.array([r[1] for r in rows]),
        n_windows=np.array([r[2] for r in rows]),
        logp=np.where(period > 0, np.log10(np.clip(period, 1e-9, None)), np.nan),
        fine=np.array([o["fine"][i] for i in keep]),
        gaia=np.array([str(gaia[i]) if gaia[i] is not None else f"{survey}:{i}" for i in keep]),
        index=o["index"].numpy()[keep],
        survey=np.array([survey] * len(keep)),
        data=c["meta"].get("data"),
    )


def stack(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ("z", "n_points", "n_windows", "logp", "fine", "gaia", "index", "survey")}


def subset(s: dict, mask) -> dict:
    return {k: v[mask] for k, v in s.items()}


def features(s: dict, centre: bool, dims: int = 50) -> np.ndarray:
    """The vectors the maps and the neighbour numbers use: scaled per dimension over all rows, then PCA."""
    from sklearn.decomposition import PCA

    x = s["z"].astype(np.float64)
    if centre:
        x = x.copy()
        for name in np.unique(s["survey"]):
            m = s["survey"] == name
            x[m] -= x[m].mean(0)
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    d = min(dims, x.shape[1], max(2, x.shape[0] - 1))
    return PCA(n_components=d, random_state=0).fit_transform(x).astype(np.float32)


def pick_method(method: str) -> str:
    if method != "auto":
        return method
    try:
        import umap  # noqa: F401

        return "umap"
    except ImportError:
        print("umap-learn is not installed: the maps use t-SNE (pip install umap-learn for UMAP)")
        return "tsne"


def embed2d(x: np.ndarray, method: str, seed: int) -> np.ndarray:
    if method == "pca" or len(x) < 10:
        return x[:, :2]
    if method == "umap":
        import umap

        return umap.UMAP(n_neighbors=min(15, len(x) - 1), min_dist=0.1, random_state=seed).fit_transform(x)
    from sklearn.manifold import TSNE

    return TSNE(n_components=2, perplexity=min(30.0, max(2.0, (len(x) - 1) / 3)), init="pca", random_state=seed).fit_transform(x)


def knn_r2(x, y, gaia, survey, k: int, across: bool):
    """R2 of ``y`` predicted as the mean over the ``k`` nearest rows in ``x``. The same star (any survey) is
    never a neighbour. ``across``: neighbours come only from surveys other than the row's own. None when
    it cannot be computed (no other survey, too few rows)."""
    from sklearn.neighbors import NearestNeighbors

    good = np.isfinite(y)
    x, y, gaia, survey = x[good], y[good], gaia[good], survey[good]
    names = np.unique(survey)
    if len(y) < k + 5 or (across and len(names) < 2):
        return None
    pred = np.full(len(y), np.nan)
    groups = [(survey == s, survey != s) for s in names] if across else [(np.ones(len(y), bool), np.ones(len(y), bool))]
    extra = len(names) + 1  # the star itself and its copies in the other surveys
    for q, pool in groups:
        if pool.sum() < k + extra:
            continue
        nn = NearestNeighbors(n_neighbors=k + extra).fit(x[pool])
        idx = np.flatnonzero(pool)[nn.kneighbors(x[q], return_distance=False)]
        for row, cand in zip(np.flatnonzero(q), idx):
            cand = cand[gaia[cand] != gaia[row]][:k]
            if len(cand):
                pred[row] = y[cand].mean()
    m = np.isfinite(pred)
    if m.sum() < 5:
        return None
    return float(1.0 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum())


def bare(ax):
    """A map has no meaningful axes: no ticks, a light frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.8)


def dot_size(n: int) -> float:
    return float(np.clip(4000.0 / max(n, 1), 1.5, 14.0))


def save(fig, out: str, name: str):
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{out}/{name}.png")


def survey_legend(ax, names, colours):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker="o", linestyle="", markersize=5, color=colours[n], label=n) for n in names]
    ax.legend(handles=h, frameon=False, fontsize=8, labelcolor=INK2, loc="best", handletextpad=0.2)


def fig_gradient(stars: dict, order, colours, cls: str, args, method: str) -> list[dict]:
    """The period gradient of one class as surveys are added. Returns the numbers of every column."""
    s = subset(stars, (stars["fine"] == cls) & np.isfinite(stars["logp"]))
    cols, numbers = [order[: i + 1] for i in range(len(order))], []
    lo, hi = np.percentile(s["logp"], [2, 98])
    fig, axes = plt.subplots(2, len(cols), figsize=(3.4 * len(cols), 6.6), squeeze=False)
    sc = None
    for j, names in enumerate(cols):
        c = subset(s, np.isin(s["survey"], names))
        x = features(c, args.centre)
        xy = embed2d(x, method, args.seed)
        r_all = knn_r2(x, c["logp"], c["gaia"], c["survey"], args.k, across=False)
        r_x = knn_r2(x, c["logp"], c["gaia"], c["survey"], args.k, across=True)
        numbers.append(dict(surveys=list(names), n_rows=int(len(x)), n_stars=int(len(np.unique(c["gaia"]))), r2_all=r_all, r2_across=r_x))
        size = dot_size(len(x))
        ax = axes[0, j]
        perm = np.random.default_rng(args.seed).permutation(len(x))  # no survey is always drawn on top
        sc = ax.scatter(xy[perm, 0], xy[perm, 1], c=c["logp"][perm], cmap=ramp(), vmin=lo, vmax=hi, s=size, linewidths=0)
        note = f"period from neighbours: R\u00b2 {r_all:.2f}" if r_all is not None else "too few stars for R\u00b2"
        if r_x is not None:
            note += f"\nfrom other surveys only: R\u00b2 {r_x:.2f}"
        ax.set_title(" + ".join(names) + f"  ({len(x):,} rows)", fontsize=9.5)
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))  # fmt: skip
        bare(ax)
        ax = axes[1, j]
        ax.scatter(xy[perm, 0], xy[perm, 1], c=[colours[n] for n in c["survey"][perm]], s=size, linewidths=0)
        if j == len(cols) - 1 or len(cols) == 1:
            survey_legend(ax, names, colours)
        bare(ax)
    axes[0, 0].set_ylabel("coloured by period", color=INK2)
    axes[1, 0].set_ylabel("coloured by survey", color=INK2)
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, shrink=0.45, anchor=(0.0, 1.0))
    cb.set_label("log10 period (days)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle(f"{cls}: the map of the embedding as surveys are added ({method.upper()}{', surveys centred' if args.centre else ''}) \u2014 {args.name}",
                 x=0.01, y=0.96, ha="left", fontsize=11, color=INK)  # fmt: skip
    save(fig, args.out, f"{args.name}_gradient_{cls.replace('/', '-')}{args.tag}")
    return numbers


def fig_joint(stars: dict, order, colours, args, method: str, figs):
    """The figures that share one map of every star of every survey: class, survey, nuisance."""
    s = stars
    if args.max_rows and len(s["gaia"]) > args.max_rows:  # a fixed share of the stars, the same in every survey
        share = max(1, int(round(len(s["gaia"]) / args.max_rows)))
        s = subset(s, np.array([zlib.crc32(g.encode()) % share == 0 for g in s["gaia"]]))
        print(f"joint map: every {share}th star kept ({len(s['gaia']):,} rows)")
    x = features(s, args.centre)
    xy = embed2d(x, method, args.seed)
    size = dot_size(len(x))
    perm = np.random.default_rng(args.seed).permutation(len(x))
    tail = f"({method.upper()}{', surveys centred' if args.centre else ''}) \u2014 {args.name}"
    if "class" in figs:
        names, counts = np.unique(s["fine"], return_counts=True)
        names = [n for n, c in sorted(zip(names, counts), key=lambda t: -t[1]) if c >= args.min_stars][:12]
        ncol = min(4, max(1, len(names)))
        nrow = int(np.ceil(len(names) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.9 * nrow), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, n in zip(axes.ravel(), names):
            ax.axis("on")
            m = s["fine"] == n
            ax.scatter(xy[~m, 0], xy[~m, 1], c=GREY, s=size * 0.6, linewidths=0)
            ax.scatter(xy[m, 0], xy[m, 1], c=SLOTS[0], s=size, linewidths=0)
            ax.set_title(f"{n}  ({int(m.sum()):,})", fontsize=9.5)
            bare(ax)
        fig.suptitle(f"Where each class sits in the map of all stars and surveys {tail}", x=0.01, ha="left", fontsize=11, color=INK)
        save(fig, args.out, f"{args.name}_class{args.tag}")
    if "survey" in figs:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
        axes[0].scatter(xy[perm, 0], xy[perm, 1], c=[colours[n] for n in s["survey"][perm]], s=size, linewidths=0)
        survey_legend(axes[0], order, colours)
        axes[0].set_title("coloured by survey", fontsize=9.5)
        axes[1].scatter(xy[:, 0], xy[:, 1], c=GREY, s=size * 0.6, linewidths=0)
        first = {}
        pairs = []
        for i, (g, sv) in enumerate(zip(s["gaia"], s["survey"])):
            if g in first and first[g][1] != sv:
                pairs.append((first[g][0], i))
            first.setdefault(g, (i, sv))
        rng = np.random.default_rng(args.seed)
        chosen = [pairs[i] for i in rng.permutation(len(pairs))[: args.n_lines]]
        for a, b in chosen:
            axes[1].plot(xy[[a, b], 0], xy[[a, b], 1], color=INK2, linewidth=0.5, alpha=0.6)
        if pairs:
            d = np.array([np.linalg.norm(xy[a] - xy[b]) for a, b in pairs])
            r = np.random.default_rng(args.seed + 1)
            rand = np.array([np.linalg.norm(xy[a] - xy[r.integers(len(xy))]) for a, _ in pairs])
            axes[1].set_title(f"the same star in two surveys ({len(chosen)} of {len(pairs):,} pairs)\n"
                              f"median distance {np.median(d):.1f}; to a random star {np.median(rand):.1f} (map units)", fontsize=9.5)  # fmt: skip
        else:
            axes[1].set_title("no star is in two of the surveys", fontsize=9.5)
        for ax in axes:
            bare(ax)
        fig.suptitle(f"The surveys in one map {tail}", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
        save(fig, args.out, f"{args.name}_survey{args.tag}")
    if "nuisance" in figs:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))
        for ax, key, label in ((axes[0], "n_points", "mean points per window"), (axes[1], "logp", "log10 period (days)")):
            v = s[key]
            good = np.isfinite(v)
            lo, hi = np.percentile(v[good], [2, 98])
            p = perm[good[perm]]
            sc = ax.scatter(xy[p, 0], xy[p, 1], c=v[p], cmap=ramp(), vmin=lo, vmax=hi, s=size, linewidths=0)
            cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01)
            cb.set_label(label, color=INK2)
            cb.outline.set_visible(False)
            r = knn_r2(x, v, s["gaia"], s["survey"], args.k, across=False)
            ax.set_title(f"coloured by {label}" + (f"  (from neighbours: R\u00b2 {r:.2f})" if r is not None else ""), fontsize=9.5)
            bare(ax)
        fig.suptitle(f"Does the layout follow the data quality or the star? {tail}", x=0.01, y=1.0, ha="left", fontsize=11, color=INK)
        save(fig, args.out, f"{args.name}_nuisance{args.tag}")


def fig_neighbours(parts: dict, order, classes, args):
    """Folded light curves of a query star and its nearest stars, in its own survey and in another one."""
    from src.data import PC_BANDS, load_pc

    home, other = order[0], (order[1] if len(order) > 1 else None)
    records = {}
    for name in (home, other):
        if name is None:
            continue
        if not parts[name]["data"]:
            raise SystemExit(f"the cache of {name} does not say which data folder it was made from")
        recs = load_pc(parts[name]["data"], args.split, surveys=None)
        records[name] = {str(r.meta.get("id")): r for r in recs}
    both = stack([parts[n] for n in order])
    x = features(both, args.centre)
    for cls in classes:
        hm = (both["survey"] == home) & (both["fine"] == cls)
        if hm.sum() < 3:
            continue
        d = np.linalg.norm(x[hm] - x[hm].mean(0), axis=1)
        q = np.flatnonzero(hm)[np.argsort(d)[len(d) // 2]]  # the star at the median distance from the class centre
        rows = [(home, "nearest in " + home)] + ([(other, "nearest in " + other)] if other else [])
        fig, axes = plt.subplots(len(rows), args.n_near + 1, figsize=(2.3 * (args.n_near + 1), 2.2 * len(rows)), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for i, (name, label) in enumerate(rows):
            pool = np.flatnonzero((both["survey"] == name) & (both["gaia"] != both["gaia"][q]))
            near = pool[np.argsort(np.linalg.norm(x[pool] - x[q], axis=1))[: args.n_near]]
            for j, row in enumerate([q] + list(near)):
                rec = records[both["survey"][row]].get(both["gaia"][row])
                ax = axes[i, j]
                ax.axis("on")
                if rec is None:
                    ax.text(0.5, 0.5, "light curve not found", transform=ax.transAxes, ha="center", fontsize=7, color=MUTED)
                else:
                    ph = (rec.t / rec.period) % 1.0
                    for b_i, b in enumerate(np.unique(rec.band)[:3]):
                        m = rec.band == b
                        y = rec.y[m] - np.median(rec.y[m])
                        ax.scatter(np.concatenate([ph[m], ph[m] + 1]), np.concatenate([y, y]), s=2.5, c=SLOTS[b_i], linewidths=0,
                                   label=PC_BANDS[int(b)] if j <= 1 else None)  # fmt: skip
                    if j <= 1:  # the query and the first neighbour name their bands (the colours are per survey)
                        ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                                  ncol=3, markerscale=2, handletextpad=0.1, columnspacing=0.6)  # fmt: skip
                head = "query" if j == 0 else (label if j == 1 else "")
                ax.set_title(f"{head}\n{both['fine'][row]}, P = {10 ** both['logp'][row]:.3g} d", fontsize=7.5, loc="left")
                ax.set_xticks([0, 1, 2])
                ax.set_yticks([])
                ax.tick_params(length=0, labelsize=7)
                ax.grid(True, axis="x", color=GRID, linewidth=0.6)
                for sp in ("top", "right", "left"):
                    ax.spines[sp].set_visible(False)
        fig.suptitle(f"{cls}: a star and its nearest stars in the embedding (brightness against phase) \u2014 {args.name}",
                     x=0.01, ha="left", fontsize=10.5, color=INK)  # fmt: skip
        fig.tight_layout()
        save(fig, args.out, f"{args.name}_neighbours_{cls.replace('/', '-')}{args.tag}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caches", nargs="+", required=True, metavar="SURVEY=PATH", help="latent caches of one run, at most three; the order is the order in which surveys are added")
    p.add_argument("--name", required=True, help="the run's name, for the titles and the file names")
    p.add_argument("--split", default="validation")
    p.add_argument("--figs", nargs="+", default=["gradient", "class", "survey", "nuisance"], choices=["gradient", "class", "survey", "nuisance", "neighbours"])
    p.add_argument("--classes", nargs="*", default=None, help="gradient and neighbours: these classes (default: every class with --min-stars stars in the first survey)")
    p.add_argument("--min-stars", type=int, default=200)
    p.add_argument("--method", default="auto", choices=["auto", "umap", "tsne", "pca"])
    p.add_argument("--centre", action="store_true", help="subtract each survey's own mean first; the files get the tag _centred")
    p.add_argument("--k", type=int, default=10, help="neighbours of the R2 numbers")
    p.add_argument("--max-rows", type=int, default=30000, help="the joint map keeps a fixed share of the stars when there are more rows")
    p.add_argument("--n-lines", type=int, default=150)
    p.add_argument("--n-near", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/results/figures/embed")
    args = p.parse_args(argv)
    if len(args.caches) > len(SLOTS):
        raise SystemExit(f"at most {len(SLOTS)} surveys in one figure (colours that can be told apart in a scatter plot)")
    args.tag = "_centred" if args.centre else ""
    parts, order = {}, []
    for item in args.caches:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--caches takes SURVEY=PATH, got {item!r}")
        parts[name] = load_stars(path, args.split, name)
        order.append(name)
        print(f"{name}: {len(parts[name]['gaia']):,} stars of {args.split} with a valid window")
    colours = {n: SLOTS[i] for i, n in enumerate(order)}
    stars = stack([parts[n] for n in order])
    method = pick_method(args.method)
    first = parts[order[0]]
    names, counts = np.unique(first["fine"][np.isfinite(first["logp"])], return_counts=True)
    classes = args.classes or [n for n, c in sorted(zip(names, counts), key=lambda t: -t[1]) if c >= args.min_stars]
    if "gradient" in args.figs:
        numbers = {}
        for cls in classes:
            if ((stars["fine"] == cls) & np.isfinite(stars["logp"])).sum() < 10:
                print(f"gradient: {cls} has too few stars, skipped")
                continue
            numbers[cls] = fig_gradient(stars, order, colours, cls, args, method)
            for row in numbers[cls]:
                f = lambda v: "  n/a" if v is None else f"{v:5.2f}"  # noqa: E731
                print(f"  {cls:8s} {'+'.join(row['surveys']):22s} rows {row['n_rows']:6,}  R2 all {f(row['r2_all'])}  across {f(row['r2_across'])}")
        os.makedirs(args.out, exist_ok=True)
        path = f"{args.out}/{args.name}_gradient{args.tag}.json"
        with open(path, "w") as fh:
            json.dump(dict(name=args.name, split=args.split, method=method, centre=args.centre, k=args.k, caches=args.caches, classes=numbers), fh, indent=1)
        print("wrote", path)
    if {"class", "survey", "nuisance"} & set(args.figs):
        fig_joint(stars, order, colours, args, method, args.figs)
    if "neighbours" in args.figs:
        fig_neighbours(parts, order, classes, args)


if __name__ == "__main__":
    main()
